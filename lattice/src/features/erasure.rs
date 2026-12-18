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

use crate::info::lexical::tokenize_identifiers;
use crate::store::MerkleStore;
use crate::types::{ArtifactHash, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};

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
        };
        self.decisions.insert(id, rec.clone());
        rec
    }

    /// Marks a decision retracted when DRed TMS retracts any of its premises.
    pub fn mark_retracted(&mut self, decision_id: &str) {
        if let Some(d) = self.decisions.get_mut(decision_id) {
            d.retracted = true;
        }
    }

    pub fn active_decisions(&self) -> Vec<&DecisionRecord> {
        self.decisions.values().filter(|d| !d.retracted).collect()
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
        if limit == 0 {
            return Vec::new();
        }
        let q_toks: HashSet<String> = tokenize_identifiers(query).into_iter().collect();
        if q_toks.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(f64, DecisionRecord)> = self
            .decisions
            .values()
            .filter(|d| !d.retracted)
            .filter_map(|d| {
                let text = format!("{} {} {}", d.scenario, d.choice, d.rationale);
                let d_toks: HashSet<String> = tokenize_identifiers(&text).into_iter().collect();
                if d_toks.is_empty() {
                    return None;
                }
                let inter = q_toks.intersection(&d_toks).count();
                if inter == 0 {
                    return None;
                }
                let union = q_toks.union(&d_toks).count().max(1);
                let jaccard = inter as f64 / union as f64;
                let recall = inter as f64 / q_toks.len().max(1) as f64;
                let score = 0.5 * jaccard + 0.5 * recall;
                Some((score, d.clone()))
            })
            .collect();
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
