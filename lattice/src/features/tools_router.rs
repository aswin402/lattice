use crate::error::Result;
use crate::store::{CatalogEntry, FtsIndex};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Progressive disclosure level for Skills (`SKILL.md` / agentskills.io 3-level model).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisclosureLevel {
    /// L1: Lightweight name + 1-line summary (loaded in catalog index only, ~0 baseline tokens).
    IndexOnly,
    /// L2: Activated tool schema or skill instructions injected cleanly at the tail.
    ActivatedSchema,
    /// L3: Deep reference appendices/examples loaded on explicit demand.
    FullReference,
}

/// Zero-Baseline-Token Progressive Tool & Skill Router.
/// Eliminates LongFuncEval tool-catalog collapse (95% -> 65% at 20+ tools) and Bug B4
/// (mid-session MCP tool hot-swapping busting prefix KV cache) by freezing the root
/// Zone 0 tool list and dynamically activating discovered schemas at the tail via BM25.
pub struct ToolSkillRouter {
    /// Core Zone 0 tools frozen at session init (canonical sorted order, never mutated!).
    frozen_core_tools: BTreeSet<String>,
    /// Lazily activated extension tool/skill IDs for the current task (injected at tail).
    activated_ids: BTreeSet<String>,
    /// Maximum concurrently active extension schemas (prevents tool confusion).
    max_active_extensions: usize,
}

impl Default for ToolSkillRouter {
    fn default() -> Self {
        Self::new(
            ["read_file", "edit_file", "run_command", "discover_tools", "fetch_artifact", "search_session"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            8,
        )
    }
}

impl ToolSkillRouter {
    pub fn new(core_tools: BTreeSet<String>, max_active_extensions: usize) -> Self {
        Self {
            frozen_core_tools: core_tools,
            activated_ids: BTreeSet::new(),
            max_active_extensions: max_active_extensions.max(2),
        }
    }

    pub fn frozen_core_tools(&self) -> &BTreeSet<String> {
        &self.frozen_core_tools
    }

    pub fn activated_ids(&self) -> &BTreeSet<String> {
        &self.activated_ids
    }

    /// Registers an MCP tool, skill, or workflow into the SQLite FTS5 catalog (0 baseline prompt tokens).
    pub fn register(&self, fts: &FtsIndex, entry: &CatalogEntry) -> Result<()> {
        fts.register_catalog_entry(entry)
    }

    /// Discovers top-k relevant tools/skills via <1ms SQLite FTS5 BM25 and optionally activates them.
    pub fn discover(
        &mut self,
        fts: &FtsIndex,
        query: &str,
        category: Option<&str>,
        limit: usize,
        auto_activate: bool,
    ) -> Result<Vec<(CatalogEntry, f64)>> {
        let hits = fts.discover_catalog(query, category, limit)?;
        if auto_activate {
            for (entry, _) in &hits {
                if self.activated_ids.len() < self.max_active_extensions {
                    self.activated_ids.insert(entry.id.clone());
                }
            }
        }
        Ok(hits)
    }

    /// Deactivates dynamic extensions cleanly upon a verified JSD task phase shift.
    pub fn clear_extensions(&mut self) {
        self.activated_ids.clear();
    }

    /// Renders activated tail tool/skill block (deterministic sorted order, zero Zone 0 mutation).
    pub fn render_activated_tail(&self, fts: &FtsIndex) -> Result<String> {
        if self.activated_ids.is_empty() {
            return Ok(String::new());
        }
        let mut lines = vec!["[ACTIVATED_TOOLS_AND_SKILLS]".to_string()];
        for id in &self.activated_ids {
            if let Some(entry) = fts.get_catalog_entry(id)? {
                lines.push(format!(
                    "- {} [{}]: {} | schema={}",
                    entry.name, entry.category, entry.description, entry.schema_json
                ));
            }
        }
        Ok(lines.join("\n"))
    }
}
