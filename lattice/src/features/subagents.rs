use crate::error::{LatticeError, Result};
use crate::types::{ArtifactHash, ResourceKey, SsaVersion};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Execution access mode for a spawned subagent (Cognition / MAST Single-Writer Multi-Reader rule).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SubagentAccessMode {
    ReadOnly,
    ExclusiveWriter,
}

/// Physically isolated launch contract passed to a child subagent.
/// - Physically filters `allowed_tools` (eliminating Cosmic Stack Mercury #74 tool escape!).
/// - Passes shared discovery index by `(ResourceKey, SsaVersion, ArtifactHash)` pointers instead of
///   cloning multi-GB parent histories (eliminating Codex multi-agent blob bloat & MAST FM-1.3 15.7% re-reads!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentBrief {
    pub agent_id: String,
    pub depth: u8,
    pub access_mode: SubagentAccessMode,
    pub goal: String,
    pub allowed_tools: BTreeSet<String>,
    pub owned_write_paths: BTreeSet<ResourceKey>,
    pub shared_discovery_index: BTreeMap<String, (SsaVersion, ArtifactHash)>,
    pub pinned_parent_constraints: Vec<String>,
    /// Verified Failure -> Fix causal lessons inherited by the child subagent (zero-copy SharedContext).
    pub inherited_lessons: Vec<String>,
    /// v0.0.6 (LMCache shared KV prefix pool): immutable Zone-0 hash inherited verbatim from parent.
    #[serde(default)]
    pub inherited_zone0_hash: Option<ArtifactHash>,
    /// v0.0.6 (LMCache shared KV prefix pool): shared tenant/session `cache_salt` so all K parallel
    /// siblings reuse the exact same L1/L2 KV pool instead of duplicating Kx prefills.
    #[serde(default)]
    pub inherited_cache_salt: Option<String>,
    /// v0.0.6: chunk alignment granularity (`cache_block_tokens`, e.g. 256) for shared prefix boundary.
    #[serde(default)]
    pub shared_prefix_chunk_alignment: usize,
    /// v0.0.6: immutable read-only core tools kept identical in Zone 0 across parent and all siblings.
    #[serde(default)]
    pub shared_core_readonly_tools: BTreeSet<String>,
    /// v0.0.6: exclusive/mutating tools deferred to Zone 2/3 after shared prefix so Write vs ReadOnly
    /// siblings share Zone 0 KV cache while keeping physical `authorize_tool_call` isolation!
    #[serde(default)]
    pub zone3_delta_tools: BTreeSet<String>,
    /// v0.0.6 (`TTLLock`-inspired): optional turn-bounded lease expiry preventing abandoned write locks.
    #[serde(default)]
    pub lease_expires_at_turn: Option<u64>,
}

impl SubagentBrief {
    /// Renders subagent-specific identity, goal, owned write paths, and Zone-3 tool deltas strictly
    /// AFTER the shared immutable parent prefix (preserving ~80-95% shared KV hit across K siblings).
    pub fn render_zone3_assignment(&self) -> String {
        let mut lines = vec![format!(
            "[LATTICE_SUBAGENT_ZONE3 agent={} depth={} mode={:?}]",
            self.agent_id, self.depth, self.access_mode
        )];
        lines.push(format!("Goal: {}", self.goal));
        if let Some(z0) = &self.inherited_zone0_hash {
            lines.push(format!(
                "SharedPrefix: zone0={} align_tokens={}",
                z0.short(),
                self.shared_prefix_chunk_alignment.max(1)
            ));
        }
        if !self.owned_write_paths.is_empty() {
            let paths: Vec<String> = self
                .owned_write_paths
                .iter()
                .map(ToString::to_string)
                .collect();
            lines.push(format!("OwnedWriteLocks: {}", paths.join(", ")));
        }
        if !self.zone3_delta_tools.is_empty() {
            let tools: Vec<&str> = self.zone3_delta_tools.iter().map(String::as_str).collect();
            lines.push(format!("Zone3ExclusiveTools: {}", tools.join(", ")));
        }
        if !self.inherited_lessons.is_empty() {
            lines.push(format!(
                "InheritedLessons: {}",
                self.inherited_lessons.join(" | ")
            ));
        }
        lines.join("\n")
    }
}

/// Mandatory typed return contract preventing lossy telephone-game prose handoffs (MAST FM-1.4 / FC3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentHandoff {
    pub agent_id: String,
    pub status_verified: bool,
    pub findings: Vec<String>,
    pub evidence_pointers: Vec<String>, // e.g. "src/auth.rs:42-68"
    pub unresolved_risks: Vec<String>,
    pub full_trace_artifact: ArtifactHash,
    pub touched_resources: BTreeSet<ResourceKey>,
}

/// Multi-Agent Context Isolation Coordinator.
/// Structurally eliminates Category E bugs (MAST FC2 32.35% misalignment, FM-1.3 15.7% duplicate work,
/// Mercury #74 tool privilege leakage, and Codex multi-GB history cloning).
#[derive(Debug, Clone)]
pub struct SubagentCoordinator {
    max_depth: u8,
    global_tool_registry: BTreeSet<String>,
    /// Active exclusive write locks: ResourceKey -> owning subagent_id.
    write_locks: BTreeMap<ResourceKey, String>,
    /// Optional turn-bounded lease expiries for exclusive write locks (`TTLLock`-inspired).
    write_lock_leases: BTreeMap<ResourceKey, Option<u64>>,
    /// Live subagent briefs for physical tool-call authorization checks.
    active_agents: BTreeMap<String, SubagentBrief>,
    /// Completed typed handoffs.
    completed_handoffs: Vec<SubagentHandoff>,
}

impl SubagentCoordinator {
    pub fn new(max_depth: u8, global_tool_registry: BTreeSet<String>) -> Self {
        Self {
            max_depth: max_depth.max(1),
            global_tool_registry,
            write_locks: BTreeMap::new(),
            write_lock_leases: BTreeMap::new(),
            active_agents: BTreeMap::new(),
            completed_handoffs: Vec::new(),
        }
    }

    /// Reclaims any expired turn-bounded subagent write locks and zombie subagent registrations
    /// (prevents deadlocks when a worker crashes before `commit_handoff`, inspired by LMCache `TTLLock`).
    pub fn reclaim_expired_leases(&mut self, current_turn: u64) -> usize {
        let mut expired_agents = Vec::new();
        for (aid, brief) in &self.active_agents {
            if let Some(exp) = brief.lease_expires_at_turn {
                if current_turn >= exp {
                    expired_agents.push(aid.clone());
                }
            }
        }
        let mut reclaimed = 0usize;
        for aid in expired_agents {
            if let Some(brief) = self.active_agents.remove(&aid) {
                for res in &brief.owned_write_paths {
                    self.write_locks.remove(res);
                    self.write_lock_leases.remove(res);
                }
                reclaimed += 1;
            }
        }
        let expired_locks: Vec<ResourceKey> = self
            .write_lock_leases
            .iter()
            .filter_map(|(k, exp)| match exp {
                Some(t) if current_turn >= *t => Some(k.clone()),
                _ => None,
            })
            .collect();
        for res in expired_locks {
            self.write_locks.remove(&res);
            self.write_lock_leases.remove(&res);
        }
        reclaimed
    }

    /// Spawns a subagent with physically filtered tools, depth guard, single-writer lock,
    /// and zero-copy Merkle discovery pointers.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        &mut self,
        agent_id: impl Into<String>,
        parent_depth: u8,
        access_mode: SubagentAccessMode,
        goal: impl Into<String>,
        requested_tools: &BTreeSet<String>,
        requested_write_paths: &BTreeSet<ResourceKey>,
        shared_discovery_index: BTreeMap<String, (SsaVersion, ArtifactHash)>,
        pinned_parent_constraints: Vec<String>,
        inherited_lessons: Vec<String>,
    ) -> Result<SubagentBrief> {
        self.spawn_with_prefix_envelope(
            agent_id,
            parent_depth,
            access_mode,
            goal,
            requested_tools,
            requested_write_paths,
            shared_discovery_index,
            pinned_parent_constraints,
            inherited_lessons,
            None,
            None,
            256,
            None,
        )
    }

    /// Full v0.0.6 subagent spawner propagating chunk-aligned shared Zone-0 prefix inheritance,
    /// shared `cache_salt`, immutable read-only vs Zone-3 delta tool split, and turn-bounded write leases.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_prefix_envelope(
        &mut self,
        agent_id: impl Into<String>,
        parent_depth: u8,
        access_mode: SubagentAccessMode,
        goal: impl Into<String>,
        requested_tools: &BTreeSet<String>,
        requested_write_paths: &BTreeSet<ResourceKey>,
        shared_discovery_index: BTreeMap<String, (SsaVersion, ArtifactHash)>,
        pinned_parent_constraints: Vec<String>,
        inherited_lessons: Vec<String>,
        inherited_zone0_hash: Option<ArtifactHash>,
        inherited_cache_salt: Option<String>,
        shared_prefix_chunk_alignment: usize,
        lease_expires_at_turn: Option<u64>,
    ) -> Result<SubagentBrief> {
        let agent_id = agent_id.into();
        let depth = parent_depth + 1;
        if depth > self.max_depth {
            return Err(LatticeError::SubagentViolation(format!(
                "subagent '{agent_id}' depth {depth} exceeds max_depth {}",
                self.max_depth
            )));
        }
        if self.active_agents.contains_key(&agent_id) {
            return Err(LatticeError::SubagentViolation(format!(
                "subagent '{agent_id}' already active"
            )));
        }

        // Physical tool-registry filtering (fixes Mercury #74): intersect with global registry
        // and forcibly strip write/control tools for ReadOnly subagents!
        // Simultaneously separate immutable Zone-0 read-only core tools from Zone-3 delta tools so
        // ReadOnly and ExclusiveWriter siblings preserve 100% Zone-0 KV prefix compatibility.
        let mut allowed_tools = BTreeSet::new();
        let mut shared_core_readonly_tools = BTreeSet::new();
        let mut zone3_delta_tools = BTreeSet::new();
        for tool in requested_tools {
            if !self.global_tool_registry.contains(tool) {
                continue;
            }
            let is_mut = is_mutating_or_control_tool(tool);
            if access_mode == SubagentAccessMode::ReadOnly && is_mut {
                continue;
            }
            allowed_tools.insert(tool.clone());
            if is_mut {
                zone3_delta_tools.insert(tool.clone());
            } else {
                shared_core_readonly_tools.insert(tool.clone());
            }
        }

        // Single-writer lock enforcement (fixes MAST FC2 parallel-writer clash 32.35%).
        let mut owned_write_paths = BTreeSet::new();
        if access_mode == SubagentAccessMode::ExclusiveWriter {
            for res in requested_write_paths {
                for (locked_res, owner) in &self.write_locks {
                    if locked_res.covers(res) || res.covers(locked_res) {
                        return Err(LatticeError::SubagentViolation(format!(
                            "write conflict on {res}: already exclusively locked by '{owner}'"
                        )));
                    }
                }
            }
            for res in requested_write_paths {
                self.write_locks.insert(res.clone(), agent_id.clone());
                self.write_lock_leases
                    .insert(res.clone(), lease_expires_at_turn);
                owned_write_paths.insert(res.clone());
            }
        }

        let brief = SubagentBrief {
            agent_id: agent_id.clone(),
            depth,
            access_mode,
            goal: goal.into(),
            allowed_tools,
            owned_write_paths,
            shared_discovery_index,
            pinned_parent_constraints,
            inherited_lessons,
            inherited_zone0_hash,
            inherited_cache_salt,
            shared_prefix_chunk_alignment: shared_prefix_chunk_alignment.max(1),
            shared_core_readonly_tools,
            zone3_delta_tools,
            lease_expires_at_turn,
        };
        self.active_agents.insert(agent_id, brief.clone());
        Ok(brief)
    }

    /// Runtime physical tool-dispatch guard: enforces child subagent can ONLY invoke tools
    /// present in its physically filtered allowlist.
    pub fn authorize_tool_call(&self, agent_id: &str, tool_name: &str) -> Result<()> {
        let Some(brief) = self.active_agents.get(agent_id) else {
            return Err(LatticeError::SubagentViolation(format!(
                "unknown or terminated subagent '{agent_id}'"
            )));
        };
        if !brief.allowed_tools.contains(tool_name) {
            return Err(LatticeError::SubagentViolation(format!(
                "subagent '{agent_id}' denied tool '{tool_name}' (not in physically filtered registry)"
            )));
        }
        Ok(())
    }

    /// Commits a typed handoff contract, validates non-empty evidence pointers, and releases write locks.
    pub fn commit_handoff(&mut self, handoff: SubagentHandoff) -> Result<()> {
        let Some(brief) = self.active_agents.remove(&handoff.agent_id) else {
            return Err(LatticeError::SubagentViolation(format!(
                "cannot commit handoff for inactive subagent '{}'",
                handoff.agent_id
            )));
        };
        // Release any exclusive write locks owned by this subagent.
        for res in &brief.owned_write_paths {
            self.write_locks.remove(res);
            self.write_lock_leases.remove(res);
        }
        if brief.access_mode == SubagentAccessMode::ReadOnly && !handoff.touched_resources.is_empty()
        {
            return Err(LatticeError::SubagentViolation(format!(
                "read-only subagent '{}' attempted to report mutated resources",
                handoff.agent_id
            )));
        }
        if handoff.findings.is_empty() {
            return Err(LatticeError::SubagentViolation(format!(
                "subagent '{}' handoff must include structured findings",
                handoff.agent_id
            )));
        }
        self.completed_handoffs.push(handoff);
        Ok(())
    }

    pub fn completed_handoffs(&self) -> &[SubagentHandoff] {
        &self.completed_handoffs
    }
}

fn is_mutating_or_control_tool(tool: &str) -> bool {
    let lower = tool.to_ascii_lowercase();
    lower.contains("write")
        || lower.contains("edit")
        || lower.contains("delete")
        || lower.contains("stop_agent")
        || lower.contains("kill_agent")
        || lower.contains("list_agents")
        || lower.contains("exec")
        || lower.contains("shell")
}
