use crate::compiler::{GlossaryLink, ResolvedLesson};
use crate::features::erasure::{DecisionRecord, ErasureReceipt};
use crate::features::okf::{OkfExportReport, OkfIngestReport, OkfValidationReport};
use crate::features::profile::ProfileSnapshot;
use crate::features::subagents::{SubagentAccessMode, SubagentBrief, SubagentHandoff};
use crate::invariants::PinLease;
use crate::store::{CatalogEntry, SessionSearchHit};
use crate::types::{ArtifactHash, NodeId, ResourceKey, SsaVersion};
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
    /// v0.0.9: Claude Code `/context`-style exact per-category & top-node token attribution.
    ExplainTokenAttribution,
    /// v0.0.9: Predictive budget runway & dry-run LazySweep forecast (zero mutation).
    ForecastContextBudget,
    /// v0.0.9: Explicit focus-directed compaction (`/compact <focus>`), preserving nodes matching
    /// `focus_query` or `preserve_nodes` while sweeping cold non-pinned spans immediately.
    CompactWithFocus {
        focus_query: String,
        preserve_nodes: BTreeSet<NodeId>,
    },
    /// v0.0.9: Amp `/handoff` + Factory Artifact Trail deterministic cross-session handoff packet.
    ExportHandoffPacket,
    /// v0.0.9: Serena-style polyglot symbol outline over any Merkle artifact (zero-regex lexical FSM).
    ListSymbols {
        hash: ArtifactHash,
    },
    /// v0.0.9: Serena-style bounded symbol body extraction over any Merkle artifact (zero-regex lexical FSM).
    ReadSymbol {
        hash: ArtifactHash,
        symbol_name: String,
    },
    /// v0.0.9: Pins `node_id` with a turn-bounded `TTLLock` lease (`ttl_turns` turns).
    PinWithLease {
        node_id: NodeId,
        ttl_turns: u64,
    },
    /// v0.0.9: Lists all manual pin leases, pinned constraints, and active invariants.
    ListPins,
    /// v0.0.9: OpenViking-style L0/L1/L2 progressive context tree inspection (`depth`: 0, 1, or 2).
    BrowseContextTree {
        depth: u8,
    },
    /// v0.0.9: Merges a completed subagent/speculative branch into the active branch via DAG LCA
    /// + explicit SSA `record_phi_merge` version reconciliation!
    MergeSubagentBranch {
        branch_name: String,
    },
    /// v0.0.10 (MiniMax `mcode-stack` `subagent-split-check`): Quantitative pre-split admission gate
    /// comparing context-isolation benefit against briefing, prefix re-prefill, and coordination tax.
    EvaluateSubagentSplit {
        access_mode: SubagentAccessMode,
        requested_write_paths: BTreeSet<ResourceKey>,
        estimated_trace_tokens: usize,
        estimated_handoff_tokens: usize,
        estimated_brief_tokens: usize,
    },
    /// v0.0.10 (Tongyi `IterResearch` + DeepSeek-V3.2 BrowseComp): Explicit zero-LLM deterministic
    /// Markovian Horizon Reset compiling a lossless SSA/Decision/Backstop State Capsule and flushing stale spans.
    TriggerMarkovReset {
        keep_recent_tail: usize,
    },
    /// v0.0.10: Inspects 3-tier loop/marathon-thinking guard state, `Agent-R` clean rewind ancestor,
    /// deterministic Host Backstops (pending/completed asks, plan, live subagents), and `clear_thinking` break-even.
    InspectLoopAndBackstops,
    /// v0.0.11 (MiniMax MFlashKV + MSA2 + PureLRU): Inspects prefill/phase warmup seeds, 2-step Markov
    /// lookahead prefetch & eviction-shield telemetry, 2-tier HBM+SSD state, and 4 KiB packfile stats.
    InspectStorageAndPrefetch,
}

/// Typed tool execution results returned to the agent harness.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(clippy::large_enum_variant)]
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
    TokenAttribution(TokenAttributionReport),
    BudgetForecast(BudgetForecastReport),
    FocusedCompaction(FocusedCompactionReport),
    HandoffPacket(HandoffPacket),
    SymbolListing(SymbolListingReport),
    SymbolBody(SymbolBodyReport),
    PinInventory(PinInventoryReport),
    ContextTree(ContextTreeReport),
    BranchMerge(BranchMergeReport),
    SubagentSplit(crate::features::subagents::SubagentSplitDecision),
    MarkovReset(MarkovResetReport),
    LoopAndBackstops(LoopAndBackstopsReport),
    StorageAndPrefetch(StorageAndPrefetchReport),
    Ack(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeAttributionEntry {
    pub node_id: NodeId,
    pub turn_index: u64,
    pub category: String,
    pub tokens: usize,
    pub is_pinned: bool,
    pub is_marked_dead: bool,
    pub primary_resource: Option<String>,
}

/// v0.0.9 exact token budget breakdown by semantic category + heaviest nodes (`/context`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenAttributionReport {
    pub total_active_tokens: usize,
    pub projected_wire_tokens: usize,
    pub effective_window: usize,
    pub usable_window: usize,
    pub soft_envelope: usize,
    pub headroom_to_effective: isize,
    pub headroom_to_usable: isize,
    pub by_category: BTreeMap<String, usize>,
    pub top_nodes: Vec<NodeAttributionEntry>,
}

/// v0.0.9 non-mutating runway & LazySweep projection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetForecastReport {
    pub current_tokens: usize,
    pub projected_wire_tokens: usize,
    pub avg_tokens_per_turn: f64,
    pub turns_to_effective_window: Option<usize>,
    pub turns_to_usable_ceiling: Option<usize>,
    pub reclaimable_dead_tokens: usize,
    pub accumulated_rent: f64,
    pub would_sweep_now: bool,
    pub next_sweep_cut_index: usize,
    pub estimated_post_sweep_tokens: usize,
}

/// v0.0.9 result of explicit focus-directed compaction (`/compact <focus>`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FocusedCompactionReport {
    pub focus_query: String,
    pub preserved_nodes: Vec<NodeId>,
    pub stubs_created: usize,
    pub tokens_before: usize,
    pub tokens_after: usize,
    pub tokens_reclaimed: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactTrailEntry {
    pub resource: String,
    pub ssa_version: SsaVersion,
    pub modified_in_session: bool,
    pub node_id: NodeId,
    pub content_hash: ArtifactHash,
}

/// v0.0.9 deterministic cross-session / subagent handoff packet (`/handoff`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandoffPacket {
    pub active_branch: String,
    pub turn_index: u64,
    pub active_goal: Option<String>,
    pub pinned_constraints: Vec<String>,
    pub artifact_trail: Vec<ArtifactTrailEntry>,
    pub active_decisions: Vec<DecisionRecord>,
    pub unresolved_errors: Vec<String>,
    pub resolved_lessons: Vec<ResolvedLesson>,
    pub pinned_nodes: Vec<NodeId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolEntry {
    pub name: String,
    pub kind: String,
    pub start_line: usize,
    pub end_line: usize,
    pub signature: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolListingReport {
    pub hash: ArtifactHash,
    pub grammar: String,
    pub symbols: Vec<SymbolEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolBodyReport {
    pub hash: ArtifactHash,
    pub symbol_name: String,
    pub found: bool,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
    pub body: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PinLeaseEntry {
    pub node_id: NodeId,
    pub lease: PinLease,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PinInventoryReport {
    pub current_turn: u64,
    pub manual_leases: Vec<PinLeaseEntry>,
    pub active_invariant_pins: Vec<NodeId>,
    pub active_constraints: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextTreeEntry {
    pub level: u8,
    pub label: String,
    pub node_ids: Vec<NodeId>,
    pub total_tokens: usize,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextTreeReport {
    pub depth: u8,
    pub active_branch: String,
    pub total_nodes: usize,
    pub total_tokens: usize,
    pub entries: Vec<ContextTreeEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhiMergeEntry {
    pub resource: String,
    pub active_version: SsaVersion,
    pub incoming_version: SsaVersion,
    pub merged_version: SsaVersion,
    pub conflict_detected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchMergeReport {
    pub target_branch: String,
    pub source_branch: String,
    pub lca_node: Option<NodeId>,
    pub source_only_nodes: usize,
    pub phi_merges: Vec<PhiMergeEntry>,
    pub conflicts: Vec<String>,
}

/// v0.0.10 result of a zero-LLM deterministic Markovian Horizon Reset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarkovResetReport {
    pub state_capsule: String,
    pub flushed_spans: usize,
    pub tokens_before: usize,
    pub tokens_after: usize,
    pub tokens_reclaimed: usize,
}

/// v0.0.10 consolidated telemetry for loop guards, `Agent-R` rewind advisor & Host Backstops.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopAndBackstopsReport {
    pub last_loop_report: crate::control::LoopGuardReport,
    pub lowest_clean_ancestor: Option<NodeId>,
    pub pending_user_asks: Vec<String>,
    pub completed_user_asks: Vec<String>,
    pub active_plan_items: Vec<String>,
    pub live_subagents: Vec<String>,
    pub recommended_clear_thinking: Option<bool>,
    pub heavy_path_order_len: usize,
}

/// v0.0.11 consolidated telemetry for MiniMax MFlashKV / MSA2 / PureLRU prefetch, warmup,
/// 2-tier HBM+SSD economics, and 4 KiB page-aligned cold packfile storage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageAndPrefetchReport {
    pub warmup_seeds_total: u64,
    pub lookahead_edges: usize,
    pub lookahead_observations: u64,
    pub lookahead_shields: u64,
    pub lookahead_prefetches: u64,
    pub lookahead_hits: u64,
    pub lookahead_hit_rate: f64,
    pub supports_ssd_kv_tier: bool,
    pub hbm_hot_pool_tokens: usize,
    pub active_hbm_tokens_est: usize,
    pub active_ssd_tokens_est: usize,
    pub cache_block_tokens: usize,
    pub packfile_enabled: bool,
    pub packfile_pages_written: u64,
    pub packfile_live_objects: usize,
    pub merkle_objects_total: usize,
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
    #[serde(default)]
    pub engram_phrase_hits: u64,
    #[serde(default)]
    pub engram_boilerplate_bytes_saved: u64,
    #[serde(default)]
    pub csa2_reuse_hits: u64,
    #[serde(default)]
    pub dsa_kl_updates: u64,
    #[serde(default)]
    pub markov_resets: u64,
    #[serde(default)]
    pub loop_cycles_caught: u64,
    #[serde(default)]
    pub pending_user_asks_count: usize,
    #[serde(default)]
    pub tito_frozen_turns: usize,
    #[serde(default)]
    pub warmup_seeds: u64,
    #[serde(default)]
    pub lookahead_prefetches: u64,
    #[serde(default)]
    pub lookahead_hits: u64,
    #[serde(default)]
    pub packfile_pages_written: u64,
}
