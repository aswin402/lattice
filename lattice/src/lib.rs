//! **LATTICE** — *Liveness-Aware, Theory-Tuned, Invariant-Certified Context Engine*
//!
//! A universal, non-hardcoded, zero-separate-LLM context management architecture for AI agent harnesses.

pub mod bench;
pub mod cache;
pub mod compiler;
pub mod control;
pub mod engine;
pub mod error;
pub mod features;
pub mod graph;
pub mod info;
pub mod ingress;
pub mod invariants;
pub mod optimizer;
pub mod rewrite;
pub mod server;
pub mod store;
pub mod transform;
pub mod types;

pub use bench::{mcnemar_exact_p, McNemarReport};
pub use cache::{PureLruPool, PureLruStats, TransitionLookaheadTable};
pub use compiler::{
    extract_markdown_footnote_ids, AllenRelation, BitemporalIndex, BitemporalRecord,
    GlossaryGraph, GlossaryLink, GlossaryLinkKind, RelationKind, TimeInterval,
    TruthMaintenanceGraph, ValidityPolicy,
};
pub use engine::{CompressedPayloadReport, LatticeEngine, TurnStepOutcome};
pub use error::{LatticeError, Result};
pub use features::{
    compute_rolling_chunk_chain, decorate_tool_schema_with_defer, diff_rolling_chunk_chains,
    export_okf_bundle, extract_wikilinks, format_qwen_xml_tool_call, hmac_sha256_hex,
    parse_okf_bundle, parse_okf_frontmatter, resolve_okf_link, select_reasoning_with_policy,
    validate_okf_bundle, ActorKind, ActorStamp, ArtifactTrailEntry, AttestationReceipt,
    AttestationVerdict, AttestedCheck, BranchMergeReport, BudgetForecastReport, ChunkChainReport,
    ConflictResolution, ContextStateSnapshot, ContextTreeEntry, ContextTreeReport, ContractLattice,
    DecisionLedger, DecisionRecord, DecisionStatus, DualTimescaleProfile, ErasureReceipt,
    FocusedCompactionReport, HandoffPacket, HarnessToolCall, HarnessToolOutput,
    LoopAndBackstopsReport, MarkovResetReport, MaterializedPrompt, NodeAttributionEntry,
    OkfConceptDoc, OkfExportReport, OkfFrontmatter, OkfIngestReport, OkfTrustTier,
    OkfValidationIssue, OkfValidationReport, PhiMergeEntry, PinInventoryReport, PinLeaseEntry,
    PrefixCacheAligner, ProfileSnapshot, ScopedContract, SourceRef, StorageAndPrefetchReport,
    SubagentAccessMode, SubagentBrief, SubagentHandoff, SubagentSplitDecision, SymbolBodyReport,
    SymbolEntry, SymbolListingReport, TokenAttributionReport, ToolTelemetryMatrix, TrustLattice,
    TrustTier, LMCACHE_BLEND_SEPARATOR,
};
pub use graph::{ClosedBlockWardTree, TreeRetrievalReport};
pub use info::{
    canonicalize_surjective, compute_beta_lloyd_max, fwht_inplace_orthonormal,
    project_sparse_to_dense, spherical_cap_noise_floor, BitPlaneQuantizedVec,
    EngramBoilerplateTable, EngramPhraseIndex, FeatureInterner, InternedSparseVec, QuantBits,
    TurboVecCodebook, ZeroFnBitSignature,
};
pub use invariants::PinLease;
pub use server::{LatticeProxy, McpServer, ProxyConfig, ProxyStats};
pub use transform::ContentKind;
pub use types::{
    AblationConfig, ApiUsageReport, ArtifactHash, DagNode, FoldScale, MediaAttachment, ModelSpec,
    NodeId, ProviderKind, ProviderPricing, ReasoningEffort, ResourceKey, RetrievalMode,
    SsaVersion, ThinkingRetentionPolicy, ToolEffect, TurnEvent,
};
