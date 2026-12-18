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
}
