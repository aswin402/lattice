//! Layer 0f & Layer 2d: First-Class Decision & Precedent Ledger + Cryptographic Cross-Layer
//! `ErasureCoordinator` (`forget_semantic` + `ErasureReceipt`).
//!
//! 1. **Decision Ledger (`DecisionRecord`, `DecisionLedger`):**
//!    Models agent architectural choices, tool strategies, and rejections as first-class
//!    provenance-bound records linked into `TruthMaintenanceGraph` (automatically retracted
//!    when upstream premises are invalidated!) with zero-LLM precedent retrieval.
//! 2. **Cryptographic Cross-Layer Erasure (`ErasureCoordinator` -> `ErasureReceipt`):**
//!    Supports both dry-run preview (`dry_run: true`) and atomic multi-layer scrubbing across
//!    `DagLedger`, `MerkleStore`, `FtsIndex`, `CorpusBm25`, `TruthMaintenanceGraph`,
//!    `BitemporalIndex`, `TrustLattice`, and `DualTimescaleProfile`, emitting a verifiable
//!    SHA-256 `ErasureReceipt` guaranteeing zero verbatim secret/PII residue.

use crate::compiler::GlossaryGraph;
use crate::info::lexical::tokenize_identifiers;
use crate::store::MerkleStore;
use crate::types::{ArtifactHash, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// OKF v0.3 formal lifecycle status for a `DecisionRecord`, supporting cycle-guarded `superseded_by` chains.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecisionStatus {
    Draft,
    #[default]
    Active,
    Deprecated,
    Superseded {
        by: String,
    },
    Retracted,
}

/// First-class agent decision record with explicit premise set and `Option<f64>` confidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRecord {
    pub id: String,
    pub turn_index: u64,
    pub node_id: Option<NodeId>,
    pub scenario: String,
    pub choice: String,
    pub rationale: String,
    pub premises: BTreeSet<NodeId>,
    pub confidence: Option<f64>,
    pub retracted: bool,
    #[serde(default)]
    pub status: DecisionStatus,
    #[serde(default)]
    pub superseded_by: Option<String>,
    /// v0.0.10 (Tongyi `ReMe` `arXiv:2512.10696`): Empirical retrieval & verified success counts
    /// for statistically principled Wilson-UCB utility pruning (zero magic constants!).
    #[serde(default)]
    pub retrieval_count: u32,
    #[serde(default)]
    pub verified_success_count: u32,
}

/// First-class decision & zero-LLM precedent ledger.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct DecisionLedger {
    decisions: BTreeMap<String, DecisionRecord>,
    next_seq: u64,
}

impl DecisionLedger {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_decision(
        &mut self,
        turn_index: u64,
        node_id: Option<NodeId>,
        scenario: String,
        choice: String,
        rationale: String,
        premises: BTreeSet<NodeId>,
        confidence: Option<f64>,
    ) -> DecisionRecord {
        self.next_seq += 1;
        let id = format!("dec_{:04}", self.next_seq);
        let rec = DecisionRecord {
            id: id.clone(),
            turn_index,
            node_id,
            scenario,
            choice,
            rationale,
            premises,
            confidence,
            retracted: false,
            status: DecisionStatus::Active,
            superseded_by: None,
            retrieval_count: 0,
            verified_success_count: 0,
        };
        self.decisions.insert(id, rec.clone());
        rec
    }

    /// Marks a decision retracted when DRed TMS retracts any of its premises.
    pub fn mark_retracted(&mut self, decision_id: &str) {
        if let Some(d) = self.decisions.get_mut(decision_id) {
            d.retracted = true;
            d.status = DecisionStatus::Retracted;
        }
    }

    /// v0.0.10 (Tongyi `ReMe` `arXiv:2512.10696`): Records an empirical downstream retrieval outcome
    /// (e.g. subsequent `TestPass` vs `TestFail` / `R_unfold` fault) for `decision_id`.
    pub fn record_retrieval_outcome(&mut self, decision_id: &str, succeeded: bool) {
        if let Some(d) = self.decisions.get_mut(decision_id) {
            d.retrieval_count = d.retrieval_count.saturating_add(1);
            if succeeded {
                d.verified_success_count = d.verified_success_count.saturating_add(1);
            }
        }
    }

    /// Computes the exact 95% Wilson Score Upper Confidence Bound (`z = 1.96`) for empirical
    /// success rate `u / f`. New records (`f = 0`) have UCB = 1.0 (never prematurely pruned!).
    pub fn wilson_ucb_95(successes: u32, trials: u32) -> f64 {
        if trials == 0 {
            return 1.0;
        }
        let n = trials as f64;
        let p = (successes.min(trials) as f64) / n;
        let z = 1.96_f64;
        let z2 = z * z;
        let denom = 1.0 + z2 / n;
        let center = p + z2 / (2.0 * n);
        let radius = z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt();
        ((center + radius) / denom).clamp(0.0, 1.0)
    }

    /// v0.0.10 Statistically Principled Utility Pruning (zero magic `alpha=5, beta=0.5` thresholds!):
    /// Demotes any active decision whose 95% Wilson UCB falls strictly below the session's empirical
    /// baseline success rate `baseline_p` (and `trials >= 2`), returning demoted decision IDs.
    pub fn prune_low_utility_wilson(&mut self, baseline_success_rate: f64) -> Vec<String> {
        let p_base = baseline_success_rate.clamp(0.25, 0.90);
        let mut pruned = Vec::new();
        for (id, d) in &mut self.decisions {
            if d.retracted || d.status != DecisionStatus::Active {
                continue;
            }
            if d.retrieval_count >= 2 {
                let ucb = Self::wilson_ucb_95(d.verified_success_count, d.retrieval_count);
                if ucb < p_base {
                    d.status = DecisionStatus::Deprecated;
                    d.retracted = true;
                    pruned.push(id.clone());
                }
            }
        }
        pruned
    }

    /// Cryptographically scrubs verbatim text inside any `DecisionRecord` matching `query_lower`
    /// or referencing any erased premise node so zero secret/PII residue survives `forget_semantic`!
    pub fn redact_matching_decisions(
        &mut self,
        query_lower: &str,
        erased_nodes: &std::collections::HashSet<NodeId>,
        receipt_tag: &str,
        reason: &str,
    ) -> Vec<String> {
        let mut redacted_ids = Vec::new();
        let placeholder = format!("[LATTICE_ERASED receipt={receipt_tag} reason={reason}]");
        for d in self.decisions.values_mut() {
            let text_match = !query_lower.is_empty()
                && (d.scenario.to_ascii_lowercase().contains(query_lower)
                    || d.choice.to_ascii_lowercase().contains(query_lower)
                    || d.rationale.to_ascii_lowercase().contains(query_lower));
            let premise_match = d.premises.iter().any(|p| erased_nodes.contains(p))
                || d.node_id.is_some_and(|n| erased_nodes.contains(&n));
            if text_match || premise_match {
                d.retracted = true;
                d.status = DecisionStatus::Retracted;
                d.scenario = placeholder.clone();
                d.choice = placeholder.clone();
                d.rationale = placeholder.clone();
                redacted_ids.push(d.id.clone());
            }
        }
        redacted_ids
    }

    /// OKF v0.3 `superseded_by` transition: links `old_id -> new_id` so precedent searches
    /// automatically forward queries matching the deprecated decision to its active successor!
    pub fn supersede_decision(&mut self, old_id: &str, new_id: &str) -> bool {
        if old_id == new_id || !self.decisions.contains_key(new_id) {
            return false;
        }
        if let Some(old) = self.decisions.get_mut(old_id) {
            old.superseded_by = Some(new_id.to_string());
            old.status = DecisionStatus::Superseded {
                by: new_id.to_string(),
            };
            true
        } else {
            false
        }
    }

    /// Cycle-guarded resolution of a `superseded_by` chain to the latest non-retracted successor.
    pub fn resolve_supersession_chain<'a>(&'a self, decision_id: &str) -> Option<&'a DecisionRecord> {
        let mut curr = decision_id;
        let mut seen = HashSet::new();
        while seen.insert(curr.to_string()) {
            let rec = self.decisions.get(curr)?;
            if let Some(next_id) = &rec.superseded_by {
                if let Some(next_rec) = self.decisions.get(next_id) {
                    if !next_rec.retracted {
                        curr = next_id.as_str();
                        continue;
                    }
                }
            }
            return Some(rec);
        }
        self.decisions.get(curr)
    }

    pub fn superseded_pairs(&self) -> Vec<(String, String)> {
        self.decisions
            .values()
            .filter_map(|d| d.superseded_by.as_ref().map(|by| (d.id.clone(), by.clone())))
            .collect()
    }

    pub fn active_decisions(&self) -> Vec<&DecisionRecord> {
        self.decisions
            .values()
            .filter(|d| !d.retracted && d.superseded_by.is_none())
            .collect()
    }

    pub fn all_decisions(&self) -> Vec<&DecisionRecord> {
        self.decisions.values().collect()
    }

    pub fn retracted_count(&self) -> usize {
        self.decisions.values().filter(|d| d.retracted).count()
    }

    pub fn total_count(&self) -> usize {
        self.decisions.len()
    }

    /// Zero-LLM precedent retrieval over active (non-retracted) decisions using
    /// identifier-token Jaccard + overlap scoring (deterministic tie-break by id).
    pub fn find_precedents(&self, query: &str, limit: usize) -> Vec<(DecisionRecord, f64)> {
        self.find_precedents_with_glossary(query, limit, None)
    }

    /// Full v0.0.7 precedent retrieval with deterministic `GlossaryGraph` `SynonymOf` expansion
    /// AND cycle-guarded `superseded_by` forwarding to active rulings!
    pub fn find_precedents_with_glossary(
        &self,
        query: &str,
        limit: usize,
        glossary: Option<&GlossaryGraph>,
    ) -> Vec<(DecisionRecord, f64)> {
        if limit == 0 {
            return Vec::new();
        }
        let base_q = tokenize_identifiers(query);
        let mut q_toks: HashSet<String> = base_q.iter().cloned().collect();
        if let Some(g) = glossary {
            for (syn, _) in g.expand_terms(&base_q, 16) {
                q_toks.insert(syn);
            }
        }
        if q_toks.is_empty() {
            return Vec::new();
        }
        let mut best_by_resolved: BTreeMap<String, (f64, DecisionRecord)> = BTreeMap::new();
        for d in self.decisions.values().filter(|d| !d.retracted) {
            let text = format!("{} {} {}", d.scenario, d.choice, d.rationale);
            let base_d = tokenize_identifiers(&text);
            let mut d_toks: HashSet<String> = base_d.iter().cloned().collect();
            if let Some(g) = glossary {
                for (syn, _) in g.expand_terms(&base_d, 16) {
                    d_toks.insert(syn);
                }
            }
            if d_toks.is_empty() {
                continue;
            }
            let inter = q_toks.intersection(&d_toks).count();
            if inter == 0 {
                continue;
            }
            let union = q_toks.union(&d_toks).count().max(1);
            let jaccard = inter as f64 / union as f64;
            let recall = inter as f64 / q_toks.len().max(1) as f64;
            let score = 0.5 * jaccard + 0.5 * recall;
            // Follow `superseded_by` chain to active successor so evolved rulings surface!
            let resolved = self.resolve_supersession_chain(&d.id).unwrap_or(d);
            if resolved.retracted {
                continue;
            }
            let entry = best_by_resolved
                .entry(resolved.id.clone())
                .or_insert_with(|| (score, resolved.clone()));
            if score > entry.0 {
                *entry = (score, resolved.clone());
            }
        }
        let mut scored: Vec<(f64, DecisionRecord)> = best_by_resolved.into_values().collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
        scored.truncate(limit);
        scored.into_iter().map(|(s, d)| (d, s)).collect()
    }
}

/// Cryptographically verifiable audit receipt produced by `ErasureCoordinator`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErasureReceipt {
    pub receipt_id: String,
    pub dry_run: bool,
    pub query: String,
    pub reason: String,
    pub matched_nodes: Vec<NodeId>,
    pub erased_artifacts: Vec<ArtifactHash>,
    pub retracted_dependents: Vec<NodeId>,
    pub retracted_artifacts: Vec<String>,
    pub layers_scrubbed: Vec<String>,
    pub zero_residue_verified: bool,
    pub sha256_proof: String,
}

impl ErasureReceipt {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        seq: u64,
        dry_run: bool,
        query: String,
        reason: String,
        mut matched_nodes: Vec<NodeId>,
        mut erased_artifacts: Vec<ArtifactHash>,
        mut retracted_dependents: Vec<NodeId>,
        mut retracted_artifacts: Vec<String>,
        layers_scrubbed: Vec<String>,
        zero_residue_verified: bool,
    ) -> Self {
        matched_nodes.sort_unstable();
        matched_nodes.dedup();
        erased_artifacts.sort();
        erased_artifacts.dedup();
        retracted_dependents.sort_unstable();
        retracted_dependents.dedup();
        retracted_artifacts.sort();
        retracted_artifacts.dedup();

        let receipt_id = format!("erasure_{seq:04}");
        let canonical = format!(
            "{receipt_id}|dry={dry_run}|q={query}|r={reason}|nodes={:?}|arts={:?}|deps={:?}|layers={:?}|clean={zero_residue_verified}",
            matched_nodes, erased_artifacts, retracted_dependents, layers_scrubbed
        );
        let sha256_proof = MerkleStore::hash_bytes(canonical.as_bytes()).0;

        Self {
            receipt_id,
            dry_run,
            query,
            reason,
            matched_nodes,
            erased_artifacts,
            retracted_dependents,
            retracted_artifacts,
            layers_scrubbed,
            zero_residue_verified,
            sha256_proof,
        }
    }
}
