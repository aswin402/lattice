use crate::compiler::GlossaryLink;
use crate::features::erasure::{DecisionRecord, ErasureReceipt};
use crate::features::okf::{OkfExportReport, OkfIngestReport, OkfValidationReport};
use crate::features::profile::ProfileSnapshot;
use crate::features::subagents::{SubagentAccessMode, SubagentBrief, SubagentHandoff};
use crate::store::{CatalogEntry, SessionSearchHit};
use crate::types::{ArtifactHash, NodeId, ResourceKey};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Complete set of context-management tools exposed by LATTICE to the host agent harness.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HarnessToolCall {
    /// Lossless O(1) recovery of any stubbed/spilled/folded payload from MerkleStore M (`R_unfold`).
    FetchArtifact {
        hash: ArtifactHash,
        start_line: Option<usize>,
        end_line: Option<usize>,
    },
    /// Zero-embedding SQLite FTS5 BM25 cold recall across full session history.
    SearchSession {
        query: String,
        limit: usize,
    },
    /// Zero-baseline-token progressive discovery of MCP tools, skills, or rules.
    DiscoverTools {
        query: String,
        category: Option<String>,
        limit: usize,
        auto_activate: bool,
    },
    /// Live mathematical telemetry & state snapshot of the LATTICE controller.
    InspectContextState,
    /// Explicitly pin or unpin an invariant node into S_pin.
    PinInvariant {
        node_id: NodeId,
    },
    UnpinInvariant {
        node_id: NodeId,
    },
    /// Git-like immutable DAG session navigation (`/branch`, `/switch`, `/rewind`).
    BranchContext {
        branch_name: String,
        from_node: Option<NodeId>,
    },
    SwitchBranch {
        branch_name: String,
    },
    RewindContext {
        target_node: NodeId,
    },
    /// Zero-LLM Personalized PageRank + binary-search Repository Map (Aider pattern).
    GenerateRepoMap {
        files: BTreeMap<String, String>,
        active_files: HashSet<String>,
        active_symbols: HashSet<String>,
        token_budget: usize,
    },
    /// Isolated multi-agent subagent spawn & typed handoff commit.
    SpawnSubagent {
        agent_id: String,
        parent_depth: u8,
        access_mode: SubagentAccessMode,
        goal: String,
        requested_tools: BTreeSet<String>,
        write_paths: BTreeSet<ResourceKey>,
    },
    CommitSubagentHandoff {
        handoff: SubagentHandoff,
    },
    /// Registers or refreshes a hierarchical DOX `AGENTS.md` contract for a directory scope.
    RegisterContract {
        scope_path: String,
        markdown: String,
    },
    /// Returns active DOX scoped contract rules & dirty contract drift flags.
    InspectDoxContracts,
    /// v0.0.4: Records a provenance-bound architectural/tool decision in the DRed TMS graph.
    RecordDecision {
        scenario: String,
        choice: String,
        rationale: String,
        premises: BTreeSet<NodeId>,
        confidence: Option<f64>,
    },
    /// v0.0.4: Zero-LLM precedent retrieval over active (non-retracted) decisions.
    FindPrecedents {
        query: String,
        limit: usize,
    },
    /// v0.0.4: Exact bitemporal state slice `as_of(valid_at, known_at)`.
    QueryBitemporal {
        valid_at: u64,
        known_at: u64,
    },
    /// v0.0.4: Cryptographic cross-layer semantic erasure (`dry_run` preview supported).
    ForgetSemantic {
        query: String,
        reason: String,
        dry_run: bool,
    },
    /// v0.0.4: Inspects dual-timescale Static vs. Dynamic Profile state.
    InspectProfile,
    /// v0.0.7: Registers deterministic `GlossaryGraph` links (`SynonymOf`, `Defines`, `RelatedTo`)
    /// for zero-LLM NoLiMa lexical-gap canonicalization.
    RegisterGlossaryLinks {
        links: Vec<GlossaryLink>,
    },
    /// v0.0.7: Validates and ingests a local OKF v0.3 knowledge bundle (`index.md`, `concepts/`,
    /// contracts, footnotes, glossary synonyms) with strict symlink containment.
    IngestOkfBundle {
        bundle_dir: String,
        at_date: Option<String>,
    },
    /// v0.0.7: Deterministically validates an OKF v0.3 bundle (hard errors vs soft staleness warnings).
    ValidateOkfBundle {
        bundle_dir: String,
        at_date: Option<String>,
    },
    /// v0.0.7: Exports LATTICE contracts, decisions, glossary concepts, and lessons into a Git-diffable OKF v0.3 bundle.
    ExportOkfBundle {
        output_dir: String,
    },
}

/// Typed tool execution results returned to the agent harness.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HarnessToolOutput {
    ArtifactContent {
        hash: ArtifactHash,
        content: String,
    },
    SessionHits(Vec<SessionSearchHit>),
    DiscoveredCatalog(Vec<(CatalogEntry, f64)>),
    ContextDiagnostics(ContextStateSnapshot),
    RepoMap(String),
    SubagentBrief(SubagentBrief),
    DecisionRecorded(DecisionRecord),
    Precedents(Vec<(DecisionRecord, f64)>),
    BitemporalSlice(Vec<NodeId>),
    ErasureReceipt(ErasureReceipt),
    ProfileSnapshot(ProfileSnapshot),
    OkfIngestReport(OkfIngestReport),
    OkfValidationReport(OkfValidationReport),
    OkfExportReport(OkfExportReport),
    Ack(String),
}

/// Live human- and machine-readable snapshot of all mathematical controller variables.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextStateSnapshot {
    pub active_branch: String,
    pub total_dag_nodes: usize,
    pub active_lineage_nodes: usize,
    pub full_tool_spans: usize,
    pub crushed_tool_spans: usize,
    pub tokens_saved_by_crushing: u64,
    pub merkle_objects: usize,
    pub merkle_dedup_hits: u64,
    pub active_tokens: usize,
    pub endogenous_budget_b_star: usize,
    pub effective_window: usize,
    pub usable_window: usize,
    pub soft_envelope: usize,
    pub lambda_t: f64,
    pub arc_recency_ratio_p: f64,
    pub denning_knee_delta: usize,
    pub exp3_weights: [f64; 5],
    pub total_sweeps: u64,
    pub total_folds: u64,
    pub total_ssa_kills: u64,
    pub total_ssa_page_faults: u64,
    pub total_external_refreshes: u64,
    pub cumulative_kv_hit_ratio: f64,
    pub zone0_prefix_busts: u64,
    pub volatile_prefix_hoists: u64,
    pub frozen_prefix_violations: u64,
    pub active_dox_scopes: usize,
    pub dirty_dox_contracts: usize,
    pub resolved_failure_lessons: usize,
    pub calibrated_bytes_per_token: f64,
    pub tms_retractions: u64,
    pub quarantined_nodes: u64,
    pub conflicts_resolved: u64,
    pub static_profile_entries: usize,
    pub active_decisions: usize,
    pub erasure_receipts: usize,
    #[serde(default)]
    pub temporal_conflicts: usize,
    #[serde(default)]
    pub chunk_boundary_bleed_tokens: u64,
    #[serde(default)]
    pub ward_tree_closed_blocks: usize,
    #[serde(default)]
    pub ward_tree_buckets_scored: usize,
    #[serde(default)]
    pub ward_tree_beam_width: usize,
    #[serde(default)]
    pub ucb_spread_z: f64,
    #[serde(default)]
    pub fold_variance_unfolds: u64,
    #[serde(default)]
    pub active_pin_leases: usize,
    #[serde(default)]
    pub ward_tree_b4_buckets: usize,
    #[serde(default)]
    pub ward_tree_b2_buckets: usize,
    #[serde(default)]
    pub ward_tree_quant_bytes: usize,
    #[serde(default)]
    pub ward_tree_bitplane_skips: usize,
    #[serde(default)]
    pub ward_tree_cofetched_buckets: usize,
    #[serde(default)]
    pub glossary_links: usize,
    #[serde(default)]
    pub stale_nodes_count: usize,
    #[serde(default)]
    pub unverified_after_edit_count: usize,
}
