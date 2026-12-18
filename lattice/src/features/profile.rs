//! Layer 6e: Cache-Optimal Dual-Timescale Static vs. Dynamic Profile Compiler.
//!
//! Solves Supermemory's core static/dynamic profile separation WITHOUT busting provider KV caches:
//! - **Static Profile (`StaticProfileEntry`):** Durable project/user invariants promoted ONLY from:
//!   1. Explicit Root DOX contracts or pinned user constraints (`TrustTier::Verified`), OR
//!   2. High-durability ARC `T2` anchors surviving `>= 2` JSD task-phase shifts with `ssa_kills == 0`
//!      and `trust >= Corroborated`.
//!
//!   Entries buffer in `pending_entries` and flush canonically sorted **ONLY** at `LazySweep`
//!   or `ModelSwitch` boundaries — guaranteeing **0 Zone-0/Zone-1 KV-cache busts** between sweeps!
//! - **Dynamic Profile (`DynamicProfileSummary`):** Live Zone-3 delta rendered inside
//!   `[LATTICE_STATE_ANCHOR]` without mutating frozen prefixes.

use crate::features::trust::TrustTier;
use crate::store::MerkleStore;
use crate::types::NodeId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A single durable trait/invariant promoted into the cache-frozen Static Profile.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StaticProfileEntry {
    pub category: String,
    pub key_hash: String,
    pub text: String,
    pub source_node: Option<NodeId>,
    pub trust: TrustTier,
}

/// Snapshot of both timescales for inspection & MCP/CLI diagnostics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProfileSnapshot {
    pub static_entries: Vec<StaticProfileEntry>,
    pub pending_static_promotions: usize,
    pub phase_epoch: u64,
    pub frozen_static_hash: String,
    pub dynamic_notes: Vec<String>,
}

/// Layer 6e Dual-Timescale Profile Compiler.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct DualTimescaleProfile {
    /// Currently frozen canonical static entries (mutated ONLY on initial seed or LazySweep flush).
    frozen_static: BTreeMap<String, StaticProfileEntry>,
    /// Newly discovered durable entries buffered until the next LazySweep boundary (0 prefix bust!).
    pending_static: BTreeMap<String, StaticProfileEntry>,
    /// Tracks how many JSD phase epochs each candidate node/resource has survived cleanly.
    phase_survival_counts: BTreeMap<String, (u64, String, Option<NodeId>, TrustTier)>,
    phase_epoch: u64,
    /// Dynamic session-level operational facts rendered in Zone 3.
    dynamic_notes: Vec<String>,
    total_static_promotions: u64,
}

impl DualTimescaleProfile {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn phase_epoch(&self) -> u64 {
        self.phase_epoch
    }

    pub fn static_entry_count(&self) -> usize {
        self.frozen_static.len()
    }

    pub fn pending_count(&self) -> usize {
        self.pending_static.len()
    }

    pub fn total_static_promotions(&self) -> u64 {
        self.total_static_promotions
    }

    /// Buffers a verified explicit invariant/contract for static profile promotion.
    /// If the profile has not yet been frozen (`frozen_static.is_empty()` and `turn <= 2`),
    /// admits immediately so turn-1 constraints enter Zone 1 cleanly; otherwise buffers until LazySweep!
    pub fn register_explicit_static(
        &mut self,
        category: &str,
        text: &str,
        source_node: Option<NodeId>,
        trust: TrustTier,
        immediate_seed: bool,
    ) {
        if trust < TrustTier::Corroborated || text.trim().is_empty() {
            return;
        }
        let clean = text.trim().to_string();
        let key_hash = MerkleStore::hash_bytes(format!("{category}:{clean}").as_bytes())
            .short()
            .to_string();
        if self.frozen_static.contains_key(&key_hash) {
            return;
        }
        let entry = StaticProfileEntry {
            category: category.to_string(),
            key_hash: key_hash.clone(),
            text: clean,
            source_node,
            trust,
        };
        if immediate_seed {
            self.frozen_static.insert(key_hash, entry);
            self.total_static_promotions += 1;
        } else {
            self.pending_static.insert(key_hash, entry);
        }
    }

    /// Observes a JSD phase shift: increments `phase_survival_counts` for every currently
    /// surviving ARC-T2 non-killed resource/fact; items surviving `>= 2` phase shifts with
    /// `trust >= Corroborated` automatically promote into `pending_static`!
    pub fn on_phase_shift(
        &mut self,
        surviving_anchors: &[(String, String, Option<NodeId>, TrustTier)],
    ) {
        self.phase_epoch += 1;
        let active_keys: BTreeSet<&str> = surviving_anchors
            .iter()
            .map(|(k, _, _, _)| k.as_str())
            .collect();
        self.phase_survival_counts
            .retain(|k, _| active_keys.contains(k.as_str()));

        for (key, summary, nid, trust) in surviving_anchors {
            if *trust < TrustTier::Corroborated {
                continue;
            }
            let entry = self
                .phase_survival_counts
                .entry(key.clone())
                .or_insert_with(|| (0, summary.clone(), *nid, *trust));
            entry.0 += 1;
            entry.1 = summary.clone();
            entry.2 = *nid;
            entry.3 = *trust;

            if entry.0 >= 2 {
                let kh = MerkleStore::hash_bytes(format!("durable:{key}").as_bytes())
                    .short()
                    .to_string();
                if !self.frozen_static.contains_key(&kh) {
                    self.pending_static.insert(
                        kh.clone(),
                        StaticProfileEntry {
                            category: "durable_anchor".to_string(),
                            key_hash: kh,
                            text: summary.clone(),
                            source_node: *nid,
                            trust: *trust,
                        },
                    );
                }
            }
        }
    }

    /// Flushes buffered static promotions atomically at a `LazySweep` or `ModelSwitch` boundary
    /// so historical KV prefixes are NEVER mutated mid-window.
    pub fn flush_pending_on_sweep(&mut self) -> usize {
        if self.pending_static.is_empty() {
            return 0;
        }
        let pending = std::mem::take(&mut self.pending_static);
        let mut added = 0usize;
        for (k, v) in pending {
            if self.frozen_static.insert(k, v).is_none() {
                added += 1;
                self.total_static_promotions += 1;
            }
        }
        added
    }

    /// Retracts any static entry whose `source_node` was invalidated by DRed TMS or erased!
    pub fn retract_by_node(&mut self, id: NodeId) {
        self.frozen_static.retain(|_, v| v.source_node != Some(id));
        self.pending_static.retain(|_, v| v.source_node != Some(id));
        self.phase_survival_counts.retain(|_, (_, _, nid, _)| *nid != Some(id));
    }

    /// Updates bounded dynamic Zone-3 profile notes.
    pub fn set_dynamic_notes(&mut self, notes: Vec<String>) {
        self.dynamic_notes = notes.into_iter().take(6).collect();
    }

    /// Returns all `NodeId`s promoted (or buffered for promotion) as durable multi-phase static
    /// anchors so Layer 5b Goldilocks protects them from phase-boundary thrashing.
    pub fn durable_anchor_nodes(&self) -> std::collections::HashSet<NodeId> {
        let mut out = std::collections::HashSet::new();
        for e in self
            .frozen_static
            .values()
            .chain(self.pending_static.values())
        {
            if e.category == "durable_anchor" {
                if let Some(nid) = e.source_node {
                    out.insert(nid);
                }
            }
        }
        out
    }

    /// Renders canonical byte-stable Static Profile text (suitable for Zone 1/3 cache-safe anchor).
    pub fn render_static_block(&self) -> Option<String> {
        self.render_static_block_dedup(&std::collections::HashSet::new())
    }

    /// Renders canonical byte-stable Static Profile text while skipping entries whose text is
    /// already emitted in `already_rendered` (e.g. `active_constraints` or `dox_contracts_block`),
    /// eliminating redundant prompt token overhead while keeping durable ARC-T2 anchors intact.
    pub fn render_static_block_dedup(
        &self,
        already_rendered: &std::collections::HashSet<String>,
    ) -> Option<String> {
        if self.frozen_static.is_empty() {
            return None;
        }
        let mut items: Vec<&StaticProfileEntry> = self
            .frozen_static
            .values()
            .filter(|e| !already_rendered.contains(&e.text))
            .collect();
        if items.is_empty() {
            return None;
        }
        items.sort();
        let parts: Vec<String> = items
            .into_iter()
            .take(12)
            .map(|e| format!("[{}] {}", e.category, e.text))
            .collect();
        Some(format!("StaticProfile({}): {}", parts.len(), parts.join(" ; ")))
    }

    /// Renders compact Dynamic Profile notes for Zone 3.
    pub fn render_dynamic_block(&self) -> Option<String> {
        if self.dynamic_notes.is_empty() {
            return None;
        }
        Some(format!("DynamicProfile: {}", self.dynamic_notes.join(" | ")))
    }

    pub fn snapshot(&self) -> ProfileSnapshot {
        let mut entries: Vec<StaticProfileEntry> = self.frozen_static.values().cloned().collect();
        entries.sort();
        let rendered = self.render_static_block().unwrap_or_default();
        ProfileSnapshot {
            static_entries: entries,
            pending_static_promotions: self.pending_static.len(),
            phase_epoch: self.phase_epoch,
            frozen_static_hash: MerkleStore::hash_bytes(rendered.as_bytes())
                .short()
                .to_string(),
            dynamic_notes: self.dynamic_notes.clone(),
        }
    }
}
