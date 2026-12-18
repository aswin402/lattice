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

pub use compiler::{
    AllenRelation, BitemporalIndex, BitemporalRecord, RelationKind, TimeInterval,
    TruthMaintenanceGraph, ValidityPolicy,
};
pub use engine::{CompressedPayloadReport, LatticeEngine, TurnStepOutcome};
pub use error::{LatticeError, Result};
pub use features::{
    ConflictResolution, ContextStateSnapshot, ContractLattice, DecisionLedger, DecisionRecord,
    DualTimescaleProfile, ErasureReceipt, HarnessToolCall, HarnessToolOutput, MaterializedPrompt,
    PrefixCacheAligner, ProfileSnapshot, ScopedContract, SubagentAccessMode, SubagentBrief,
    SubagentHandoff, ToolTelemetryMatrix, TrustLattice, TrustTier,
};
pub use server::{LatticeProxy, McpServer, ProxyConfig, ProxyStats};
pub use transform::ContentKind;
pub use types::{
    AblationConfig, ApiUsageReport, ArtifactHash, DagNode, ModelSpec, NodeId, ProviderKind,
    ProviderPricing, ResourceKey, SsaVersion, ToolEffect, TurnEvent,
};
