use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Monotonic node identifier inside the immutable trajectory DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub u64);

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n{}", self.0)
    }
}

/// SHA-256 content-addressed hash for the Merkle artifact store.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ArtifactHash(pub String);

impl ArtifactHash {
    pub fn short(&self) -> &str {
        self.0.get(..12).unwrap_or(&self.0)
    }
}

impl fmt::Display for ArtifactHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "artifact://{}", self.short())
    }
}

/// Monotonic Static Single Assignment (SSA) version counter per resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SsaVersion(pub u64);

impl fmt::Display for SsaVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// Canonical typed resource identifier for compiler-style SSA liveness tracking.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ResourceKey {
    File {
        path: String,
        symbol: Option<String>,
    },
    EnvVar(String),
    TestTarget(String),
    GitRef(String),
    Url(String),
    Artifact(String),
    Custom(String),
}

impl ResourceKey {
    pub fn file(path: impl Into<String>) -> Self {
        Self::File {
            path: path.into(),
            symbol: None,
        }
    }

    pub fn file_symbol(path: impl Into<String>, symbol: impl Into<String>) -> Self {
        Self::File {
            path: path.into(),
            symbol: Some(symbol.into()),
        }
    }

    /// Returns true if `self` encompasses `other` (e.g. a whole-file write kills a symbol read in that file).
    pub fn covers(&self, other: &Self) -> bool {
        if self == other {
            return true;
        }
        match (self, other) {
            (
                Self::File {
                    path: p1,
                    symbol: None,
                },
                Self::File {
                    path: p2,
                    symbol: Some(_),
                },
            ) => p1 == p2,
            _ => false,
        }
    }

    /// Parent container key if this key is symbol-scoped inside a file.
    pub fn file_container(&self) -> Option<Self> {
        match self {
            Self::File {
                path,
                symbol: Some(_),
            } => Some(Self::File {
                path: path.clone(),
                symbol: None,
            }),
            _ => None,
        }
    }
}

impl fmt::Display for ResourceKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File {
                path,
                symbol: Some(sym),
            } => write!(f, "file:{path}::{sym}"),
            Self::File { path, symbol: None } => write!(f, "file:{path}"),
            Self::EnvVar(k) => write!(f, "env:{k}"),
            Self::TestTarget(t) => write!(f, "test:{t}"),
            Self::GitRef(r) => write!(f, "git:{r}"),
            Self::Url(u) => write!(f, "url:{u}"),
            Self::Artifact(a) => write!(f, "art:{a}"),
            Self::Custom(c) => write!(f, "res:{c}"),
        }
    }
}

/// Deterministic abstract state effect attached to a tool span or environment event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolEffect {
    Read {
        key: ResourceKey,
        content_hash: ArtifactHash,
    },
    Write {
        key: ResourceKey,
        content_hash: ArtifactHash,
    },
    TestFail {
        target: String,
        signature: String,
    },
    TestPass {
        target: String,
    },
    ErrorSignal {
        signature: String,
        target: Option<ResourceKey>,
    },
    Command {
        command: String,
        read_only: bool,
    },
    NoOp,
}

/// Lifecycle state of an offloaded or killed payload stub.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StubStatus {
    Offloaded,
    IngressSpilled,
    SupersededBy {
        resource: String,
        version: SsaVersion,
    },
    Folded {
        region_id: u64,
    },
    /// v0.0.8 KV-Preserving SSA Read-Alias: byte-identical re-read of a resource already live
    /// verbatim at `live_node` in the frozen KV prefix (zero prefix kill, zero duplicate rot!).
    LiveAlias {
        live_node: NodeId,
    },
}

/// Deterministic structural metadata preserved inside a compact pointer stub.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StubMeta {
    pub kind: String,
    pub resource: Option<String>,
    pub ssa_version: Option<SsaVersion>,
    pub raw_bytes: usize,
    pub line_count: usize,
    pub density_rho: f64,
    pub extracted_symbols: Vec<String>,
    pub extracted_errors: Vec<String>,
    pub preview_head: String,
    pub preview_tail: String,
}

impl StubMeta {
    /// Renders a guaranteed non-empty, compact, canonical deterministic stub representation.
    pub fn render(&self, hash: &ArtifactHash, status: &StubStatus) -> String {
        let status_tag = match status {
            StubStatus::Offloaded => "OFFLOADED".to_string(),
            StubStatus::IngressSpilled => "INGRESS_SPILLED".to_string(),
            StubStatus::SupersededBy { resource, version } => {
                format!("SUPERSEDED({resource}@{version})")
            }
            StubStatus::Folded { region_id } => format!("FOLDED(region={region_id})"),
            StubStatus::LiveAlias { live_node } => format!("LIVE_ALIAS(node#{})", live_node.0),
        };
        let mut out = format!(
            "[LATTICE_STUB status={status_tag} ref={hash} kind={} bytes={} lines={} rho={:.2}",
            self.kind, self.raw_bytes, self.line_count, self.density_rho
        );
        if let Some(res) = &self.resource {
            out.push_str(&format!(" res={res}"));
        }
        if let Some(ver) = self.ssa_version {
            out.push_str(&format!(" ssa={ver}"));
        }
        out.push(']');
        if let StubStatus::LiveAlias { live_node } = status {
            out.push_str(&format!(
                "\nUnchanged: verbatim content already live in prefix at node#{}.\nRecover: fetch_artifact(\"{}\")",
                live_node.0, hash.0
            ));
            return out;
        }
        if !self.extracted_errors.is_empty() {
            out.push_str("\nErrors: ");
            out.push_str(&self.extracted_errors.join(" | "));
        }
        if !self.extracted_symbols.is_empty() {
            out.push_str("\nSymbols: ");
            out.push_str(&self.extracted_symbols.join(", "));
        }
        if !self.preview_head.is_empty() {
            out.push_str("\nHead: ");
            out.push_str(&self.preview_head);
        }
        if !self.preview_tail.is_empty() {
            out.push_str("\nTail: ");
            out.push_str(&self.preview_tail);
        }
        out.push_str(&format!("\nRecover: fetch_artifact(\"{}\")", hash.0));
        out
    }
}

/// Materialized, structurally crushed, or stubbed outcome inside a session-typed `ToolSpan`.
/// Implements the 4-tier Multi-Resolution Ladder (with `FoldNode`):
///   Tier 0 (`Full`, rank 2) -> Tier 1 (`Crushed`, rank 1) -> Tier 2 (`Stub`, rank 0) -> Tier 3 (`Fold`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Outcome {
    Full {
        hash: ArtifactHash,
        body: String,
        ssa_version: Option<SsaVersion>,
        raw_bytes: usize,
        token_count: usize,
    },
    Crushed {
        hash: ArtifactHash,
        body: String,
        content_kind: crate::transform::ContentKind,
        ssa_version: Option<SsaVersion>,
        raw_bytes: usize,
        original_tokens: usize,
        token_count: usize,
        preserved_signals: usize,
        lossless: bool,
    },
    Stub {
        hash: ArtifactHash,
        meta: StubMeta,
        status: StubStatus,
        token_count: usize,
    },
}

impl Outcome {
    pub fn hash(&self) -> &ArtifactHash {
        match self {
            Self::Full { hash, .. } | Self::Crushed { hash, .. } | Self::Stub { hash, .. } => hash,
        }
    }

    pub fn token_count(&self) -> usize {
        match self {
            Self::Full { token_count, .. }
            | Self::Crushed { token_count, .. }
            | Self::Stub { token_count, .. } => *token_count,
        }
    }

    /// True if payload content is inline/materialized (`Full` or `Crushed`) rather than collapsed to a tiny `Stub`.
    pub fn is_full(&self) -> bool {
        matches!(self, Self::Full { .. } | Self::Crushed { .. })
    }

    pub fn is_raw_full(&self) -> bool {
        matches!(self, Self::Full { .. })
    }

    pub fn is_crushed(&self) -> bool {
        matches!(self, Self::Crushed { .. })
    }

    /// Well-founded ordinal rank for Theorem 6.2 Strong Normalization (`Full=2 > Crushed=1 > Stub=0`).
    pub fn resolution_rank(&self) -> usize {
        match self {
            Self::Full { .. } => 2,
            Self::Crushed { .. } => 1,
            Self::Stub { .. } => 0,
        }
    }

    pub fn ssa_version(&self) -> Option<SsaVersion> {
        match self {
            Self::Full { ssa_version, .. } | Self::Crushed { ssa_version, .. } => *ssa_version,
            Self::Stub { meta, .. } => meta.ssa_version,
        }
    }

    pub fn render_text(&self) -> String {
        match self {
            Self::Full { body, .. } | Self::Crushed { body, .. } => {
                if body.is_empty() {
                    "[empty tool output]".to_string()
                } else {
                    body.clone()
                }
            }
            Self::Stub {
                hash, meta, status, ..
            } => meta.render(hash, status),
        }
    }
}

/// Provider-signed or turn-scoped reasoning block treated as an opaque immutable blob.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReasoningBlock {
    pub content: String,
    pub signature: Option<String>,
    pub opaque_encrypted: bool,
    pub user_turn_epoch: u64,
    pub token_count: usize,
}

/// Session-typed atomic product node pairing `tool_use` and `tool_result` indivisibly.
/// Guarantees `Call(id) in S <=> Result(id) in S` by Rust's type system.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpan {
    pub call_id: String,
    pub tool_name: String,
    pub canonical_args_json: String,
    pub args_hash: ArtifactHash,
    pub args_spilled: bool,
    pub args_token_count: usize,
    pub outcome: Outcome,
    pub effects: Vec<ToolEffect>,
    pub is_error: bool,
    pub error_signature: Option<String>,
    pub reasoning: Option<ReasoningBlock>,
}

impl ToolSpan {
    pub fn total_tokens(&self) -> usize {
        self.args_token_count
            + self.outcome.token_count()
            + self.reasoning.as_ref().map_or(0, |r| r.token_count)
            + 12
    }

    pub fn is_full(&self) -> bool {
        self.outcome.is_full()
    }
}

/// Deterministic folded sub-task node created by SESE dominators or Leiden conductance folding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoldNode {
    pub region_id: u64,
    pub entry_node: NodeId,
    pub exit_node: NodeId,
    pub folded_nodes: Vec<NodeId>,
    pub merkle_refs: Vec<ArtifactHash>,
    pub live_state_delta: BTreeMap<String, SsaVersion>,
    pub resolved_targets: Vec<String>,
    pub summary_line: String,
    pub token_count: usize,
    /// v0.0.6 (N-LSA variance-aware folding): within-fold dispersion sigma^2(C) in [0, 1].
    #[serde(default)]
    pub intra_dispersion: f64,
    /// v0.0.6: compact sparse L2-normalized centroid signature `(term, weight)` for zero-LLM
    /// query-conditioned expansion error scoring (`E_hat(C | q_t)`).
    #[serde(default)]
    pub centroid_terms: Vec<(String, f64)>,
    /// v0.0.6: total original tokens before folding (used in `ln(1 + L(C))` error scaling).
    #[serde(default)]
    pub original_tokens: usize,
}

impl FoldNode {
    pub fn render_text(&self) -> String {
        let mut out = format!(
            "[LATTICE_FOLD region={} nodes={} entry={} exit={}] {}",
            self.region_id,
            self.folded_nodes.len(),
            self.entry_node,
            self.exit_node,
            self.summary_line
        );
        if !self.live_state_delta.is_empty() {
            out.push_str("\nLiveDelta: ");
            let parts: Vec<String> = self
                .live_state_delta
                .iter()
                .map(|(k, v)| format!("{k}@{v}"))
                .collect();
            out.push_str(&parts.join(", "));
        }
        if !self.resolved_targets.is_empty() {
            out.push_str("\nResolved: ");
            out.push_str(&self.resolved_targets.join(", "));
        }
        if !self.merkle_refs.is_empty() {
            let refs: Vec<&str> = self.merkle_refs.iter().take(6).map(|h| h.short()).collect();
            out.push_str(&format!(
                "\nMerkleRefs({}): {}",
                self.merkle_refs.len(),
                refs.join(", ")
            ));
        }
        out
    }
}

/// Algebraic node variants in the trajectory DAG.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum NodeKind {
    System(String),
    User {
        text: String,
        constraints: Vec<String>,
        is_pinned_constraint: bool,
    },
    Assistant {
        text: String,
        reasoning: Option<ReasoningBlock>,
        is_hypothesis: bool,
    },
    ToolSpan(ToolSpan),
    Fold(FoldNode),
}

/// Stratified prefix stability zone (Zone 0 immutable -> Zone 2 volatile).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StabilityZone {
    Zone0Immutable = 0,
    Zone1Stable = 1,
    Zone2Volatile = 2,
}

/// Node stored inside the immutable trajectory DAG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagNode {
    pub id: NodeId,
    pub parent_id: Option<NodeId>,
    pub branch_id: String,
    pub turn_index: u64,
    pub user_turn_epoch: u64,
    pub kind: NodeKind,
    pub token_count: usize,
    pub raw_bytes: usize,
    pub density_rho: f64,
    pub causal_parents: Vec<NodeId>,
    pub pinned_override: bool,
    pub stability_zone: StabilityZone,
    pub extracted_symbols: BTreeSet<String>,
    pub referenced_resources: BTreeSet<ResourceKey>,
    pub marked_dead: bool,
}

impl DagNode {
    pub fn searchable_text(&self) -> String {
        match &self.kind {
            NodeKind::System(s) => s.clone(),
            NodeKind::User {
                text, constraints, ..
            } => {
                if constraints.is_empty() {
                    text.clone()
                } else {
                    format!("{text}\n{}", constraints.join("\n"))
                }
            }
            NodeKind::Assistant { text, .. } => text.clone(),
            NodeKind::ToolSpan(ts) => {
                format!(
                    "{} {} {}",
                    ts.tool_name,
                    ts.canonical_args_json,
                    ts.outcome.render_text()
                )
            }
            NodeKind::Fold(f) => f.render_text(),
        }
    }

    /// Bounded zero-waste prefix extractor returning up to `max_bytes` of `searchable_text()`
    /// WITHOUT cloning 10-100 KiB `Outcome::Full` bodies just to slice the first 1.5 KiB!
    pub fn searchable_prefix_bytes(&self, max_bytes: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(max_bytes.min(2048));
        let push_capped = |buf: &mut Vec<u8>, bytes: &[u8], cap: usize| {
            let rem = cap.saturating_sub(buf.len());
            if rem > 0 {
                let take = bytes.len().min(rem);
                buf.extend_from_slice(&bytes[..take]);
            }
        };
        match &self.kind {
            NodeKind::System(s) => push_capped(&mut out, s.as_bytes(), max_bytes),
            NodeKind::User {
                text, constraints, ..
            } => {
                push_capped(&mut out, text.as_bytes(), max_bytes);
                for c in constraints {
                    if out.len() >= max_bytes {
                        break;
                    }
                    push_capped(&mut out, b"\n", max_bytes);
                    push_capped(&mut out, c.as_bytes(), max_bytes);
                }
            }
            NodeKind::Assistant { text, .. } => push_capped(&mut out, text.as_bytes(), max_bytes),
            NodeKind::ToolSpan(ts) => {
                push_capped(&mut out, ts.tool_name.as_bytes(), max_bytes);
                push_capped(&mut out, b" ", max_bytes);
                push_capped(&mut out, ts.canonical_args_json.as_bytes(), max_bytes);
                push_capped(&mut out, b" ", max_bytes);
                if out.len() < max_bytes {
                    match &ts.outcome {
                        Outcome::Full { body, .. } | Outcome::Crushed { body, .. } => {
                            push_capped(&mut out, body.as_bytes(), max_bytes);
                        }
                        Outcome::Stub { hash, meta, status, .. } => {
                            let rendered = meta.render(hash, status);
                            push_capped(&mut out, rendered.as_bytes(), max_bytes);
                        }
                    }
                }
            }
            NodeKind::Fold(f) => {
                let rendered = f.render_text();
                push_capped(&mut out, rendered.as_bytes(), max_bytes);
            }
        }
        out
    }

    pub fn active_token_count(&self) -> usize {
        match &self.kind {
            NodeKind::ToolSpan(ts) => ts.total_tokens(),
            NodeKind::Fold(f) => f.token_count,
            _ => self.token_count,
        }
    }

    pub fn is_full_tool_span(&self) -> bool {
        matches!(&self.kind, NodeKind::ToolSpan(ts) if ts.is_full())
    }
}

/// Target LLM provider family for exact protocol adaptation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProviderKind {
    Anthropic,
    OpenAiResponses,
    OpenAiChat,
    DeepSeekV32,
    PortalNative,
    /// LMCache / vLLM / SGLang chunked strict prefix cache (default 256-token rolling chain).
    LmCachePrefix,
    /// LMCache CacheBlend non-prefix segment reuse with HKVD selective recomputation fraction r.
    LmCacheBlend,
    /// BasinKV bounded-VRAM local/RAM/NVMe sparse KV serving (`OKVP1`/`OKVS1`, 16-token blocks).
    BasinKVLocal,
    /// v0.0.10: MiniMax M4/M3/M3.1-Flash (mandatory Interleaved Thinking, 16/128-tok MSA/MSA2 blocks, up to 93.75% cache discount).
    MiniMax,
    /// v0.0.10: Zhipu AI / Z.ai GLM-4.7..GLM-5.4 (Preserved/Interleaved `clear_thinking`, forced thinking, `reasoning_effort`, 64-tok blocks).
    ZaiGlm,
    /// v0.0.10: Alibaba Model Studio / DashScope (up to 4 explicit `cache_control` breakpoints, 1024-tok floor, Qwen3/3.5/3.6 `<think>` hygiene).
    QwenDashScope,
    /// v0.0.10: Qwen3-Next / Qwen3.5 / Qwen3.6 3:1 Hybrid Gated DeltaNet (75% recurrent state + 25% full attention; checkpoint-aligned suffix replay).
    QwenHybridLinear,
    /// v0.0.11: MiniMax MFlashKV + MSA2 GPU-direct NVMe SSD 2-tier KV serving (16-tok = 4 KiB NVMe page, HBM hot pool + SSD cold tier).
    MFlashKv,
    Generic,
}

/// v0.0.10 (GLM-5.3/5.4 & MiniMax): Structured reasoning-effort level for forced-thinking models.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReasoningEffort {
    Low,
    #[default]
    High,
    Max,
}

/// v0.0.10 (GLM-4.7..5.4 / MiniMax / Qwen3.6): Governs historical `reasoning_content` retention across turns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThinkingRetentionPolicy {
    /// Preserve all historical reasoning verbatim (`clear_thinking: false`, max KV prefix reuse).
    PreserveAll,
    /// Preserve reasoning only inside active `user_turn_epoch` (`clear_thinking: true`, DeepSeek-V3.2 style).
    ActiveTurnEpochOnly,
    /// Analytical Ski-Rental break-even: preserve while `R_old <= ((1 - rho) / (rho * H_rem)) * S_suffix`, else clear.
    #[default]
    SkiRentalAdaptive,
}

/// v0.0.10 (DeepSeek-V4.1-Flash CSA2): Cross-turn retrieval execution mode driven by BOCPD/JSD drift.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RetrievalMode {
    /// Full WardTree + PPR + CELF recomputation (phase shift, epoch close, or sweep).
    #[default]
    Full,
    /// Reuse cached closed-block sketches, re-score only against new query.
    Reindex,
    /// Reuse prior structural selection verbatim and append only fresh open-window turns (sub-ms + 100% prefix stability).
    Reuse,
}

/// v0.0.10 (Tongyi AgentFold): Dual-granularity deterministic folding scale.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FoldScale {
    /// Single-step granular condensation preserving local code/log/diff anchors.
    #[default]
    Granular,
    /// Multi-step deep consolidation collapsing a resolved SESE/Leiden sub-task into one typed capsule.
    Deep,
}

/// v0.0.10 (Cache-Safe Multimodal Frame Tiering, generalizing Open-AutoGLM without per-turn KV busts):
/// Content-addressed media metadata stored once in `MerkleStore` (exact SHA-256 dedup across unchanged frames).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaAttachment {
    pub hash: ArtifactHash,
    pub media_type: String,
    pub width: u32,
    pub height: u32,
    pub est_tokens: usize,
}

/// Exact provider / serving-engine pricing and KV-cache physics (not heuristics).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProviderPricing {
    /// Cost per 1M uncached input tokens (USD or normalized FLOP units).
    pub prefill_per_mtok: f64,
    /// Cost per 1M cache-write input tokens.
    pub cache_write_per_mtok: f64,
    /// Cost per 1M cached prefix read tokens.
    pub cache_read_per_mtok: f64,
    /// Whether server-side prefix KV caching is active.
    pub supports_prefix_cache: bool,
    /// Whether engine supports PORTAL token-level visibility masks (P_buy -> 0).
    pub supports_portal_visibility: bool,
    /// Whether engine supports LMCache CacheBlend non-prefix segment KV reuse.
    #[serde(default)]
    pub supports_cache_blend: bool,
    /// Selective HKVD recomputation fraction r in [0, 1] (`0.0` PORTAL, `~0.15` CacheBlend, `1.0` strict prefix).
    #[serde(default = "default_blend_recompute_ratio")]
    pub blend_recompute_ratio: f64,
    /// Minimum chunk size in tokens eligible for CacheBlend framing (prevents tiny-chunk BPE/sink drift).
    #[serde(default)]
    pub blend_min_tokens: usize,
    /// Block granularity in tokens (e.g. 256 for LMCache, 128 for OpenAI, 64 for DeepSeek/GLM, 16 for BasinKV/MSA2/PORTAL).
    pub cache_block_tokens: usize,
    /// Minimum prefix length before caching activates.
    pub min_cache_prefix_tokens: usize,
    /// Cache TTL in seconds (used for active cache-warming telemetry).
    pub cache_ttl_secs: u64,
    /// v0.0.10 (GLM-5.3/5.4): True if API rejects `thinking.type = "disabled"` with HTTP 400 (must use `reasoning_effort`).
    #[serde(default)]
    pub requires_forced_thinking: bool,
    /// v0.0.10 (DeepSeek-V4.1-Flash / Anthropic / MiniMax / Qwen): Native `defer_loading: true` tool schema deferral.
    #[serde(default)]
    pub supports_defer_loading: bool,
    /// v0.0.10 (Qwen3-Next / 3.5 / 3.6 Gated DeltaNet 3:1): Fraction of linear-recurrent state layers in `[0.0, 1.0]`.
    /// Non-zero recurrent ratio forces checkpoint-aligned suffix replay on prefix edits (disables CacheBlend/PORTAL).
    #[serde(default)]
    pub hybrid_recurrent_ratio: f64,
    /// v0.0.10 (MiniMax / GLM-5.4 / Anthropic / Qwen3.6): Default interleaved thinking retention across tool loops.
    #[serde(default)]
    pub interleaved_thinking_default: bool,
    /// v0.0.11 (MiniMax MFlashKV + MSA2): True when serving engine tiers KV blocks across HBM hot pool + direct NVMe SSD pages.
    #[serde(default)]
    pub supports_ssd_kv_tier: bool,
    /// v0.0.11 (MiniMax MFlashKV): Effective per-session hot HBM token pool before prefix overflow spills to 4 KiB NVMe SSD pages.
    #[serde(default)]
    pub hbm_hot_pool_tokens: usize,
    /// v0.0.11 (MiniMax MFlashKV): Effective cost per 1M cached prefix tokens read from NVMe SSD tier (`c_cache < c_ssd < c_write`).
    #[serde(default)]
    pub ssd_cache_read_per_mtok: f64,
}

fn default_blend_recompute_ratio() -> f64 {
    1.0
}

impl ProviderPricing {
    pub fn anthropic_sonnet() -> Self {
        Self {
            prefill_per_mtok: 3.0,
            cache_write_per_mtok: 3.75,
            cache_read_per_mtok: 0.30,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 1,
            min_cache_prefix_tokens: 1024,
            cache_ttl_secs: 300,
            requires_forced_thinking: false,
            supports_defer_loading: true,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: true,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    pub fn openai_codex() -> Self {
        Self {
            prefill_per_mtok: 2.50,
            cache_write_per_mtok: 2.50,
            cache_read_per_mtok: 0.25,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 128,
            min_cache_prefix_tokens: 1024,
            cache_ttl_secs: 600,
            requires_forced_thinking: false,
            supports_defer_loading: false,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: true,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    pub fn deepseek_v32() -> Self {
        Self {
            prefill_per_mtok: 0.28,
            cache_write_per_mtok: 0.28,
            cache_read_per_mtok: 0.028,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 64,
            min_cache_prefix_tokens: 64,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: false,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: false,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// DeepSeek-V4-Pro (2026, 1M ctx, 30:1 off-peak cache discount `$0.66 / $0.022`, CSA+HCA).
    pub fn deepseek_v4_pro() -> Self {
        Self {
            prefill_per_mtok: 0.66,
            cache_write_per_mtok: 0.66,
            cache_read_per_mtok: 0.022,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 64,
            min_cache_prefix_tokens: 64,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: true,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: false,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// DeepSeek-V4.1-Flash (`deepseek-flash`, Dec 2026, 1M ctx, **50:1** off-peak discount `$0.15 / $0.003`, CSA2 + `defer_loading: true`).
    pub fn deepseek_v41_flash() -> Self {
        Self {
            prefill_per_mtok: 0.15,
            cache_write_per_mtok: 0.15,
            cache_read_per_mtok: 0.003,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 64,
            min_cache_prefix_tokens: 64,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: true,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: false,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// MiniMax-M4 (Dec 2026, 1M ctx / 400K workbench, **16:1** cache discount `$0.80 / $0.05`, 16-tok MSA2 NVMe blocks).
    pub fn minimax_m4() -> Self {
        Self {
            prefill_per_mtok: 0.80,
            cache_write_per_mtok: 0.80,
            cache_read_per_mtok: 0.05,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 16,
            min_cache_prefix_tokens: 64,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: true,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: true,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// MiniMax-M3 (2026, 1M ctx / 400K workbench, 5:1 cache discount `$0.30 / $0.06`, 128-tok MSA blocks).
    pub fn minimax_m3() -> Self {
        Self {
            prefill_per_mtok: 0.30,
            cache_write_per_mtok: 0.30,
            cache_read_per_mtok: 0.06,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 128,
            min_cache_prefix_tokens: 128,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: true,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: true,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// MiniMax-M3.1-Flash (Oct 2026, 1M ctx / 512K workbench, 10:1 cache discount `$0.15 / $0.015`).
    pub fn minimax_m31_flash() -> Self {
        Self {
            prefill_per_mtok: 0.15,
            cache_write_per_mtok: 0.15,
            cache_read_per_mtok: 0.015,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 128,
            min_cache_prefix_tokens: 128,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: true,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: true,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// Z.ai / Zhipu GLM-4.7 (Dec 2025, 200K ctx, `$0.60 / $0.11`, 64-tok blocks, Preserved/Interleaved thinking).
    pub fn zai_glm_47() -> Self {
        Self {
            prefill_per_mtok: 0.60,
            cache_write_per_mtok: 0.60,
            cache_read_per_mtok: 0.11,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 64,
            min_cache_prefix_tokens: 64,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: false,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: true,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// Z.ai / Zhipu GLM-5 (Feb 2026, 200K ctx, DSA, `$1.00 / $0.20`, 64-tok blocks).
    pub fn zai_glm_5() -> Self {
        Self {
            prefill_per_mtok: 1.00,
            cache_write_per_mtok: 1.00,
            cache_read_per_mtok: 0.20,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 64,
            min_cache_prefix_tokens: 64,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: false,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: true,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// Z.ai / Zhipu GLM-5.4 (Nov 2026, 1M ctx, Loop Transformer, forced thinking + `clear_thinking: false` default, `$1.40 / $0.26`).
    pub fn zai_glm_54() -> Self {
        Self {
            prefill_per_mtok: 1.40,
            cache_write_per_mtok: 1.40,
            cache_read_per_mtok: 0.26,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 64,
            min_cache_prefix_tokens: 64,
            cache_ttl_secs: 3600,
            requires_forced_thinking: true,
            supports_defer_loading: false,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: true,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// Alibaba Qwen DashScope explicit Context Cache (`1.25x` write / `0.10x` read, 1024-tok floor, up to 4 breakpoints).
    pub fn qwen_dashscope() -> Self {
        Self {
            prefill_per_mtok: 0.50,
            cache_write_per_mtok: 0.625,
            cache_read_per_mtok: 0.05,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 64,
            min_cache_prefix_tokens: 1024,
            cache_ttl_secs: 300,
            requires_forced_thinking: false,
            supports_defer_loading: true,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: true,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// Qwen3-Next / Qwen3.5 / Qwen3.6 3:1 Gated DeltaNet Hybrid Linear Attention (75% recurrent state $S_t$ + 25% Gated Attention).
    pub fn qwen_hybrid_linear() -> Self {
        Self {
            prefill_per_mtok: 0.25,
            cache_write_per_mtok: 0.25,
            cache_read_per_mtok: 0.05,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 64,
            min_cache_prefix_tokens: 256,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: true,
            hybrid_recurrent_ratio: 0.75,
            interleaved_thinking_default: true,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    pub fn uncached_api() -> Self {
        Self {
            prefill_per_mtok: 2.0,
            cache_write_per_mtok: 2.0,
            cache_read_per_mtok: 2.0,
            supports_prefix_cache: false,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 1,
            min_cache_prefix_tokens: 0,
            cache_ttl_secs: 0,
            requires_forced_thinking: false,
            supports_defer_loading: false,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: false,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    pub fn portal_sglang() -> Self {
        Self {
            prefill_per_mtok: 1.0,
            cache_write_per_mtok: 1.0,
            cache_read_per_mtok: 0.05,
            supports_prefix_cache: true,
            supports_portal_visibility: true,
            supports_cache_blend: false,
            blend_recompute_ratio: 0.0,
            blend_min_tokens: 0,
            cache_block_tokens: 16,
            min_cache_prefix_tokens: 16,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: false,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: false,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// vLLM + LMCache chunked prefix tiering (256-token rolling chain chunks, CPU/NVMe offload).
    pub fn lmcache_prefix() -> Self {
        Self {
            prefill_per_mtok: 1.0,
            cache_write_per_mtok: 1.0,
            cache_read_per_mtok: 0.08,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 256,
            min_cache_prefix_tokens: 256,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: false,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: false,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// vLLM + LMCache CacheBlend (EuroSys 2025): non-prefix segment KV reuse paying r = 0.15 HKVD recompute.
    pub fn lmcache_blend() -> Self {
        Self {
            prefill_per_mtok: 1.0,
            cache_write_per_mtok: 1.0,
            cache_read_per_mtok: 0.08,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: true,
            blend_recompute_ratio: 0.15,
            blend_min_tokens: 256,
            cache_block_tokens: 256,
            min_cache_prefix_tokens: 256,
            cache_ttl_secs: 3600,
            requires_forced_thinking: false,
            supports_defer_loading: false,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: false,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// BasinKV bounded-VRAM local serving (`llama.cpp` / SGLang / vLLM Mode-1/2, 16-token OKVP1/OKVS1 blocks).
    pub fn basinkv_local() -> Self {
        Self {
            prefill_per_mtok: 0.40,
            cache_write_per_mtok: 0.40,
            cache_read_per_mtok: 0.032,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 16,
            min_cache_prefix_tokens: 64,
            cache_ttl_secs: 7200,
            requires_forced_thinking: false,
            supports_defer_loading: false,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: false,
            supports_ssd_kv_tier: false,
            hbm_hot_pool_tokens: 0,
            ssd_cache_read_per_mtok: 0.0,
        }
    }

    /// MiniMax MFlashKV + MSA2 2-tier HBM + direct NVMe SSD serving (`$0.80` prefill, `$0.05` HBM hit, `$0.14` 4 KiB SSD page hit, 16-tok blocks).
    pub fn mflashkv_ssd() -> Self {
        Self {
            prefill_per_mtok: 0.80,
            cache_write_per_mtok: 0.80,
            cache_read_per_mtok: 0.05,
            supports_prefix_cache: true,
            supports_portal_visibility: false,
            supports_cache_blend: false,
            blend_recompute_ratio: 1.0,
            blend_min_tokens: 0,
            cache_block_tokens: 16,
            min_cache_prefix_tokens: 64,
            cache_ttl_secs: 7200,
            requires_forced_thinking: false,
            supports_defer_loading: true,
            hybrid_recurrent_ratio: 0.0,
            interleaved_thinking_default: true,
            supports_ssd_kv_tier: true,
            // Calibrated to MiniMax MFlashKV DeepSWE benchmark (5.45M HBM / ~665-768 concurrent sessions = 512 x 16-tok pages)
            hbm_hot_pool_tokens: 8_192,
            ssd_cache_read_per_mtok: 0.14,
        }
    }

    /// Cost per single token for prefill, cache write, HBM cache read, and SSD-tier cache read.
    pub fn c_prefill(&self) -> f64 {
        self.prefill_per_mtok / 1_000_000.0
    }

    pub fn c_write(&self) -> f64 {
        self.cache_write_per_mtok / 1_000_000.0
    }

    pub fn c_cache(&self) -> f64 {
        if self.supports_prefix_cache {
            self.cache_read_per_mtok / 1_000_000.0
        } else {
            self.c_prefill()
        }
    }

    /// v0.0.11: Cost per single cached token fetched from the NVMe SSD overflow tier (falls back to `c_cache()` when 2-tier is inactive).
    pub fn c_ssd_cache(&self) -> f64 {
        if self.supports_ssd_kv_tier && self.ssd_cache_read_per_mtok > 0.0 {
            self.ssd_cache_read_per_mtok / 1_000_000.0
        } else {
            self.c_cache()
        }
    }

    /// Exact symmetric physical turn input billing across all 5 serving regimes:
    /// - Standard / Prefix / CacheBlend / PORTAL: `shared * c_cache + uncached * c_write`
    /// - 2-Tier HBM + NVMe SSD (`supports_ssd_kv_tier`): cached prefix tokens up to `hbm_hot_pool_tokens`
    ///   hit HBM (`c_cache`), overflow cached prefix tokens read from 4 KiB NVMe SSD pages (`c_ssd_cache`),
    ///   and uncached tokens pay `c_write`.
    pub fn turn_input_cost(&self, shared_toks: usize, uncached_toks: usize) -> f64 {
        if !self.supports_prefix_cache {
            return ((shared_toks + uncached_toks) as f64) * self.c_prefill();
        }
        if self.supports_ssd_kv_tier && self.hbm_hot_pool_tokens > 0 {
            let hbm_shared = shared_toks.min(self.hbm_hot_pool_tokens);
            let ssd_shared = shared_toks.saturating_sub(hbm_shared);
            (hbm_shared as f64) * self.c_cache()
                + (ssd_shared as f64) * self.c_ssd_cache()
                + (uncached_toks as f64) * self.c_write()
        } else {
            (shared_toks as f64) * self.c_cache() + (uncached_toks as f64) * self.c_write()
        }
    }

    /// Discount ratio rho = c_cache / c_prefill in (0, 1].
    pub fn discount_ratio(&self) -> f64 {
        if !self.supports_prefix_cache || self.prefill_per_mtok <= 0.0 {
            1.0
        } else {
            (self.cache_read_per_mtok / self.prefill_per_mtok).clamp(0.001, 1.0)
        }
    }
}

/// Complete capability specification for the active primary model.
/// Recomputed atomically on `/model` switch (eliminates Hermes #23767 and Codex #40095).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub model_id: String,
    pub provider: ProviderKind,
    pub nominal_window: usize,
    pub max_output_tokens: usize,
    /// Empirically calibrated effective attention envelope (L_eff << L_max, per RULER/NoLiMa).
    pub effective_window: usize,
    pub pricing: ProviderPricing,
}

impl ModelSpec {
    pub fn anthropic_200k() -> Self {
        Self {
            model_id: "claude-sonnet-4".to_string(),
            provider: ProviderKind::Anthropic,
            nominal_window: 200_000,
            max_output_tokens: 16_384,
            effective_window: 32_768,
            pricing: ProviderPricing::anthropic_sonnet(),
        }
    }

    pub fn openai_200k() -> Self {
        Self {
            model_id: "gpt-5-codex".to_string(),
            provider: ProviderKind::OpenAiResponses,
            nominal_window: 200_000,
            max_output_tokens: 16_384,
            effective_window: 32_768,
            pricing: ProviderPricing::openai_codex(),
        }
    }

    pub fn deepseek_128k() -> Self {
        Self {
            model_id: "deepseek-v3.2".to_string(),
            provider: ProviderKind::DeepSeekV32,
            nominal_window: 128_000,
            max_output_tokens: 8_192,
            effective_window: 24_576,
            pricing: ProviderPricing::deepseek_v32(),
        }
    }

    pub fn tight_32k_uncached() -> Self {
        Self {
            model_id: "local-32k".to_string(),
            provider: ProviderKind::Generic,
            nominal_window: 32_768,
            max_output_tokens: 4_096,
            effective_window: 12_288,
            pricing: ProviderPricing::uncached_api(),
        }
    }

    pub fn portal_128k() -> Self {
        Self {
            model_id: "sglang-portal-128k".to_string(),
            provider: ProviderKind::PortalNative,
            nominal_window: 128_000,
            max_output_tokens: 8_192,
            effective_window: 24_576,
            pricing: ProviderPricing::portal_sglang(),
        }
    }

    pub fn lmcache_prefix_128k() -> Self {
        Self {
            model_id: "vllm-lmcache-prefix-128k".to_string(),
            provider: ProviderKind::LmCachePrefix,
            nominal_window: 128_000,
            max_output_tokens: 8_192,
            effective_window: 24_576,
            pricing: ProviderPricing::lmcache_prefix(),
        }
    }

    pub fn lmcache_blend_128k() -> Self {
        Self {
            model_id: "vllm-lmcache-blend-128k".to_string(),
            provider: ProviderKind::LmCacheBlend,
            nominal_window: 128_000,
            max_output_tokens: 8_192,
            effective_window: 24_576,
            pricing: ProviderPricing::lmcache_blend(),
        }
    }

    /// BasinKV bounded-VRAM 256K local serving profile (`OKVP1`/`OKVS1` 16-token blocks).
    pub fn basinkv_256k() -> Self {
        Self {
            model_id: "basinkv-local-256k".to_string(),
            provider: ProviderKind::BasinKVLocal,
            nominal_window: 256_000,
            max_output_tokens: 8_192,
            effective_window: 32_768,
            pricing: ProviderPricing::basinkv_local(),
        }
    }

    /// DeepSeek-V4-Pro (1M nominal, 30:1 cache discount, CSA+HCA).
    pub fn deepseek_v4_pro() -> Self {
        Self {
            model_id: "deepseek-v4-pro".to_string(),
            provider: ProviderKind::DeepSeekV32,
            nominal_window: 1_000_000,
            max_output_tokens: 32_768,
            effective_window: 48_000,
            pricing: ProviderPricing::deepseek_v4_pro(),
        }
    }

    /// DeepSeek-V4.1-Flash (`deepseek-flash`, 1M nominal, **50:1** cache discount, CSA2 + `defer_loading`).
    pub fn deepseek_v41_flash() -> Self {
        Self {
            model_id: "deepseek-v4.1-flash".to_string(),
            provider: ProviderKind::DeepSeekV32,
            nominal_window: 1_000_000,
            max_output_tokens: 32_768,
            effective_window: 32_768,
            pricing: ProviderPricing::deepseek_v41_flash(),
        }
    }

    /// MiniMax-M4 (1M Warehouse / 400K Workbench, 16:1 cache discount, 16-tok MSA2 NVMe blocks, Interleaved Thinking).
    pub fn minimax_m4() -> Self {
        Self {
            model_id: "minimax-m4".to_string(),
            provider: ProviderKind::MiniMax,
            nominal_window: 1_000_000,
            max_output_tokens: 32_768,
            effective_window: 40_000,
            pricing: ProviderPricing::minimax_m4(),
        }
    }

    /// MiniMax-M3 (1M nominal, 5:1 cache discount, 128-tok MSA blocks).
    pub fn minimax_m3() -> Self {
        Self {
            model_id: "minimax-m3".to_string(),
            provider: ProviderKind::MiniMax,
            nominal_window: 1_000_000,
            max_output_tokens: 16_384,
            effective_window: 36_000,
            pricing: ProviderPricing::minimax_m3(),
        }
    }

    /// MiniMax-M3.1-Flash (1M nominal, 10:1 cache discount, 128-tok MSA blocks).
    pub fn minimax_m31_flash() -> Self {
        Self {
            model_id: "minimax-m3.1-flash".to_string(),
            provider: ProviderKind::MiniMax,
            nominal_window: 1_000_000,
            max_output_tokens: 16_384,
            effective_window: 36_000,
            pricing: ProviderPricing::minimax_m31_flash(),
        }
    }

    /// Z.ai GLM-4.7 (200K ctx, Preserved/Interleaved Thinking).
    pub fn glm_47_200k() -> Self {
        Self {
            model_id: "glm-4.7".to_string(),
            provider: ProviderKind::ZaiGlm,
            nominal_window: 200_000,
            max_output_tokens: 16_384,
            effective_window: 32_768,
            pricing: ProviderPricing::zai_glm_47(),
        }
    }

    /// Z.ai GLM-5 (200K ctx, DSA, TITO).
    pub fn glm_5_200k() -> Self {
        Self {
            model_id: "glm-5".to_string(),
            provider: ProviderKind::ZaiGlm,
            nominal_window: 200_000,
            max_output_tokens: 16_384,
            effective_window: 32_768,
            pricing: ProviderPricing::zai_glm_5(),
        }
    }

    /// Z.ai GLM-5.4 (1M ctx, Loop Transformer, forced thinking + `clear_thinking: false` default).
    pub fn glm_54_1m() -> Self {
        Self {
            model_id: "glm-5.4".to_string(),
            provider: ProviderKind::ZaiGlm,
            nominal_window: 1_000_000,
            max_output_tokens: 32_768,
            effective_window: 36_000,
            pricing: ProviderPricing::zai_glm_54(),
        }
    }

    /// Alibaba Qwen DashScope (256K ctx, up to 4 explicit `cache_control` breakpoints, 1024-tok floor).
    pub fn qwen_dashscope_256k() -> Self {
        Self {
            model_id: "qwen3.5-plus".to_string(),
            provider: ProviderKind::QwenDashScope,
            nominal_window: 262_144,
            max_output_tokens: 16_384,
            effective_window: 32_768,
            pricing: ProviderPricing::qwen_dashscope(),
        }
    }

    /// Qwen3-Next / Qwen3.6 3:1 Hybrid Gated DeltaNet (256K ctx, 75% recurrent state checkpointing).
    pub fn qwen_hybrid_linear_256k() -> Self {
        Self {
            model_id: "qwen3.6-35b-a3b".to_string(),
            provider: ProviderKind::QwenHybridLinear,
            nominal_window: 262_144,
            max_output_tokens: 16_384,
            effective_window: 32_768,
            pricing: ProviderPricing::qwen_hybrid_linear(),
        }
    }

    /// v0.0.11: MiniMax-M4 + MFlashKV 2-tier HBM + 4 KiB NVMe SSD KV-cache serving (1M ctx, 16-tok NVMe pages).
    pub fn mflashkv_1m() -> Self {
        Self {
            model_id: "minimax-m4-mflashkv".to_string(),
            provider: ProviderKind::MFlashKv,
            nominal_window: 1_000_000,
            max_output_tokens: 32_768,
            effective_window: 40_000,
            pricing: ProviderPricing::mflashkv_ssd(),
        }
    }

    /// Strict usable input token ceiling: W_model - R_output - R_safety(2% of usable).
    /// Prevents raw-vs-usable deadlock (Codex #40095).
    pub fn usable_window(&self) -> usize {
        let base = self.nominal_window.saturating_sub(self.max_output_tokens);
        let safety = (base / 50).max(256);
        base.saturating_sub(safety).max(1024)
    }
}

/// Authoritative provider token usage returned after an API call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiUsageReport {
    pub input_tokens: usize,
    pub cache_read_tokens: usize,
    pub cache_creation_tokens: usize,
    pub output_tokens: usize,
}

/// Input event stream fed by any host agent harness into `LatticeEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TurnEvent {
    UserMessage {
        text: String,
        constraints: Vec<String>,
        pin: bool,
    },
    AssistantMessage {
        text: String,
        reasoning: Option<ReasoningBlock>,
        is_hypothesis: bool,
    },
    ToolExecution {
        call_id: String,
        tool_name: String,
        args_json: serde_json::Value,
        raw_output: String,
        effects: Vec<ToolEffect>,
        is_error: bool,
        error_signature: Option<String>,
        reasoning: Option<ReasoningBlock>,
    },
    ExternalFileMutation {
        key: ResourceKey,
        new_content: String,
    },
    ModelSwitch {
        new_spec: ModelSpec,
    },
    /// Host harness re-rendered the Zone-0 system prompt (possibly containing volatile timestamps/UUIDs/nonces).
    SystemPromptRefresh {
        new_system_prompt: String,
    },
    /// Registers or updates a hierarchical DOX `AGENTS.md` contract for `scope_path`.
    RegisterContract {
        scope_path: String,
        markdown: String,
    },
    PinNode {
        node_id: NodeId,
    },
    UnpinNode {
        node_id: NodeId,
    },
    /// v0.0.4: Records a first-class provenance-bound decision linked into DRed TMS.
    RecordDecision {
        scenario: String,
        choice: String,
        rationale: String,
        premises: BTreeSet<NodeId>,
        confidence: Option<f64>,
    },
    /// v0.0.4: Cryptographic semantic erasure / soft-forget across all LATTICE layers.
    ForgetSemantic {
        query: String,
        reason: String,
        dry_run: bool,
    },
    /// v0.0.10 (Cache-Safe Multimodal Frame Tiering): Content-addressed visual frame observation
    /// stored once in `MerkleStore` and rendered in Zone 3 / swept at LazySweep break-even (0 per-turn KV busts!).
    MediaFrame {
        description: String,
        media_type: String,
        width: u32,
        height: u32,
        raw_payload: String,
    },
}

/// Controlled scientific ablation toggles for verifying each architectural layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AblationConfig {
    pub enable_ingress_spill: bool,
    pub enable_ssa_kill: bool,
    pub enable_pdg_slice: bool,
    pub enable_ppr_graph: bool,
    pub enable_zstd_info: bool,
    pub enable_submodular_goldilocks: bool,
    pub enable_arc_s3fifo: bool,
    pub enable_lazysweep: bool,
    pub enable_leiden_fold: bool,
    pub enable_online_control: bool,
    pub randomized_ski_rental: bool,
    /// v0.0.2 Layer 0e: Live-zone ContentRouter + zero-LLM structural compressors (JSON/Log/Diff/Tabular/Code).
    pub enable_structural_crushing: bool,
    /// v0.0.2 Layer 6c: PrefixCacheAligner volatile Zone-0 hoisting + byte-faithful frozen-prefix proof.
    pub enable_prefix_aligner: bool,
    /// v0.0.2 Layer 2b: Formal DOX hierarchical `AGENTS.md` contract semilattice & drift tracking.
    pub enable_contract_lattice: bool,
    /// v0.0.2 Layer 7b: Online Bayesian TOIN per-tool fidelity feedback & forward-reference weighting.
    pub enable_tool_telemetry: bool,
    /// v0.0.3 Layer 4c: Zero-LLM Character 3-gram IDF + Online Corpus PPMI semantic query expansion.
    pub enable_ppmi_subword: bool,
    /// v0.0.4 Layer 1d/1e: SCC-Safe DRed Truth Maintenance + Bitemporal Allen's 13 Interval Algebra.
    pub enable_dred_tms: bool,
    /// v0.0.4 Layer 2c: Epistemic Corroboration Trust Lattice + Prompt-Injection Quarantine + Conflict Resolution.
    pub enable_trust_lattice: bool,
    /// v0.0.4 Layer 6e: Cache-Optimal Dual-Timescale Static vs. Dynamic Profile Compiler.
    pub enable_dual_profile: bool,
    /// v0.0.4 Layer 3d: Zero-LLM Adamic-Adar / Resource Allocation Link Prediction & Multiplicative Path Confidence.
    pub enable_link_prediction: bool,
    /// v0.0.6 Layer 6a/6c (LMCache): Chunk-boundary bleed Ski-Rental, block-floored rolling prefix hashing & CacheBlend r-scaling.
    pub enable_chunk_alignment: bool,
    /// v0.0.6 Layer 3e (LSA): Closed-block causal epoch partitioning + bounded Ward Context Tree O(log |V|) prefilter.
    pub enable_ward_tree: bool,
    /// v0.0.6 Layer 3e (LSA): Rank-r anisotropic bucket spread sketch S_b + Layer-7 online z_t UCB scoring.
    pub enable_ucb_spread: bool,
    /// v0.0.6 Layer 3e (LSA): Shannon-entropy effective-support dynamic beam width ceil(exp(H(p))).
    pub enable_entropy_beam: bool,
    /// v0.0.6 Layer 3c/6b (N-LSA): Within-fold dispersion sigma^2(C), query-conditioned error R_unfold & SESE/PDG causal micro-pools.
    pub enable_fold_variance: bool,
    /// v0.0.7 Layer 3e (TurboVec/TurboQuant): Interned TermId(u32) CSR + b4/b2 bit-plane sketches + zero-FN [u64;4] signatures + Beta spherical floor.
    pub enable_turbovec_b4_b2: bool,
    /// v0.0.7 Layer 3e/5b (BasinKV): Orthogonal structural/lexical SphereIndex radii + zero-param f64::next_down causal boundary co-fetch + incumbent hysteresis.
    pub enable_subspace_cofetch: bool,
    /// v0.0.7 Layer 1d/4b (Knowledge Catalog EntryLink): Deterministic union-find SynonymOf glossary canonicalization across BM25/FTS5/WardTree/DecisionLedger.
    pub enable_glossary_synonyms: bool,
    /// v0.0.7 Layer 2b/2c/1d (OKF v0.3): Monotone `verified >= generated` auto-demotion, `superseded_by` chains, soft `stale_after` warnings, `AttestedCheck` & `[^id]` footnote DRed grounding.
    pub enable_okf_epistemic: bool,
    /// v0.0.8 Layer 5a: True dataflow-only ARC/S3-FIFO/LIRS/Denning priors (eliminates chronological `prev` T2 scan pollution).
    pub enable_causal_arc_prior: bool,
    /// v0.0.8 Layer 5a/7: Proactive Denning working-set stack-distance knee floor & cyclic loop detector.
    pub enable_denning_proactive_ws: bool,
    /// v0.0.8 Layer 1a/6a: KV-Preserving SSA Read-Alias Elision (byte-identical re-reads of
    /// verbatim live prefix files emit a compact tail alias instead of killing the frozen prefix!).
    pub enable_ssa_read_alias: bool,
    /// v0.0.8 Layer 0d: Information-theoretic intrinsic-density-adaptive Drain log template budget.
    pub enable_density_log_budget: bool,
    /// v0.0.8 Performance Layer: Fast-mode zero-alloc scratch zstd novelty, u32 CSR BM25, bit-parallel POPCNT b4/b2 & low-pressure fast path.
    pub enable_fast_kernels: bool,
    /// v0.0.9 Layer 0/2c/6c (CaMeL/FIDES/Reverse-CAPTCHA): 2D Product IFC taint lattice, invisible Unicode/UTS#39 sanitizer,
    /// zero-regex token-window injection guard + prefix-trie/entropy secret scanner, and zero-regex diff/DFA PrefixCacheAligner.
    pub enable_ifc_unicode_security: bool,
    /// v0.0.9 Layer 0d/1c/4a (FastCDC + Lexical FSM): Zero-regex single-pass polyglot lexical FSM, structure-first ContentRouter,
    /// JSONL/YAML/TOML/RFC-4180 CSV/embedded-MD-table compressors, MDL Drain, schema-key TOIN & Gear-hash FastCDC partial aliasing.
    pub enable_lexical_fsm_and_cdc: bool,
    /// v0.0.9 Layer 5b/6a/7: Unified convex Phi/Phi' barrier, monotone CELF bound, physical-utilization control & prefix-rot deep-cut LazySweep.
    pub enable_deep_cut_lazysweep: bool,
    /// v0.0.9 Layer 5a/2a/6e (W-TinyLFU + ACT-R/FSRS + FOREVER): Phase-aware cold T2/write-pin hygiene, bounded 4-bit Count-Min Sketch,
    /// Empirical-Bayes cache hit prior & ACT-R/FSRS Activity-Time stability.
    pub enable_phase_actr_memory: bool,
    /// v0.0.9 Layer 4c/5b/7 (BOCPD + Conformal E-Detector + DtACI + AdaGReS): Conjugate NIG BOCPD + conformal e-detector phase shifts,
    /// closed-loop fault-driven DtACI conformal recall, AdaGReS pool-adaptive beta* & RLS wire/stub estimator.
    pub enable_bocpd_dtaci_adagres: bool,
    /// v0.0.10 Layer 4d/0e (DeepSeek Engram + ReMe): Surjective canonicalizer P, O(1) K-head prime-modulo N-gram conditional memory,
    /// Beta-centered cosine collision gate alpha_t, static boilerplate offloading & bidirectional `[[wikilink]]` graph edges.
    pub enable_engram_phrase_memory: bool,
    /// v0.0.10 Layer 3e/5b (DeepSeek CSA2 + V4 HCA + DSA + NSA + MiniMax MSA2): 3-mode cross-turn retrieval (`Full`/`Reindex`/`Reuse`),
    /// ReLU noise-rectified multi-subspace scorer + online detached KL calibration, HCA global epoch backbone & NSA half-stride shadow sketches.
    pub enable_csa2_dsa_hierarchy: bool,
    /// v0.0.10 Layer 6a/6c (MiniMax M4 + GLM-5.4 + Qwen3.6 + DeepSeek-V4.1-Flash): Frontier adapters, TITO wire freeze,
    /// analytical Ski-Rental `clear_thinking` break-even controller, hybrid-linear suffix replay & cache-safe multimodal frame tiering.
    pub enable_frontier_adapters_and_thinking: bool,
    /// v0.0.10 Layer 2a/6b (Tongyi IterResearch + AgentFold + MiniMax Code + Tree-MSA): Deterministic Host Backstops (pending/completed asks,
    /// active plan, live subagents), two-scale `Granular`/`Deep` folding, Markovian State Reset, S1-S5 safety ladder, HLD linearization & split gate.
    pub enable_markov_twoscale_and_host_backstops: bool,
    /// v0.0.10 Layer 1d/5b/7 (Tongyi ReMe + Zhipu CompactionRL/SAO + Twilight + Agent-R + qwen-code/M1/GLM-5.4): Wilson-UCB/E-Value memory
    /// utility pruning, cross-segment blame + EXP3-IX, Skip-Observation BOCPD, Twilight Top-p nucleus cap & 3-tier cycle/marathon-thinking guards.
    pub enable_utility_credit_and_loop_guards: bool,
    /// v0.0.11 Layer 5a/6b (MiniMax MFlashKV PureLRU Prefill Warmup + MSA2 2-Layer Lookahead):
    /// Anchor prefill/phase/reset warmup & 2-step empirical Markov transition lookahead eviction shielding + break-even pre-paging.
    pub enable_prefill_warmup_and_lookahead: bool,
    /// v0.0.11 Layer 6a/6c (MiniMax MFlashKV + MSA2): 5th serving regime modeling 2-tier HBM hot pool + 4 KiB NVMe SSD page overflow in LazySweep.
    pub enable_mflashkv_two_tier_sweep: bool,
    /// v0.0.11 Layer 0a/Server (MiniMax PureLRU + 4 KiB NVMe Page Geometry): Bounded O(1) exact-LRU multi-tenant pool & 4 KiB page-aligned cold packfile.
    pub enable_pure_lru_pool_and_packfile: bool,
}

impl Default for AblationConfig {
    fn default() -> Self {
        Self {
            enable_ingress_spill: true,
            enable_ssa_kill: true,
            enable_pdg_slice: true,
            enable_ppr_graph: true,
            enable_zstd_info: true,
            enable_submodular_goldilocks: true,
            enable_arc_s3fifo: true,
            enable_lazysweep: true,
            enable_leiden_fold: true,
            enable_online_control: true,
            randomized_ski_rental: false,
            enable_structural_crushing: true,
            enable_prefix_aligner: true,
            enable_contract_lattice: true,
            enable_tool_telemetry: true,
            enable_ppmi_subword: true,
            enable_dred_tms: true,
            enable_trust_lattice: true,
            enable_dual_profile: true,
            enable_link_prediction: true,
            enable_chunk_alignment: true,
            enable_ward_tree: true,
            enable_ucb_spread: true,
            enable_entropy_beam: true,
            enable_fold_variance: true,
            enable_turbovec_b4_b2: true,
            enable_subspace_cofetch: true,
            enable_glossary_synonyms: true,
            enable_okf_epistemic: true,
            enable_causal_arc_prior: true,
            enable_denning_proactive_ws: true,
            enable_ssa_read_alias: true,
            enable_density_log_budget: true,
            enable_fast_kernels: true,
            enable_ifc_unicode_security: true,
            enable_lexical_fsm_and_cdc: true,
            enable_deep_cut_lazysweep: true,
            enable_phase_actr_memory: true,
            enable_bocpd_dtaci_adagres: true,
            enable_engram_phrase_memory: true,
            enable_csa2_dsa_hierarchy: true,
            enable_frontier_adapters_and_thinking: true,
            enable_markov_twoscale_and_host_backstops: true,
            enable_utility_credit_and_loop_guards: true,
            enable_prefill_warmup_and_lookahead: true,
            enable_mflashkv_two_tier_sweep: true,
            enable_pure_lru_pool_and_packfile: true,
        }
    }
}

impl AblationConfig {
    /// Frozen `LATTICE v0.0.1` reference configuration (all v0.0.2–v0.0.10 layers disabled).
    pub fn v0_0_1_reference() -> Self {
        Self {
            enable_structural_crushing: false,
            enable_prefix_aligner: false,
            enable_contract_lattice: false,
            enable_tool_telemetry: false,
            enable_ppmi_subword: false,
            enable_dred_tms: false,
            enable_trust_lattice: false,
            enable_dual_profile: false,
            enable_link_prediction: false,
            enable_chunk_alignment: false,
            enable_ward_tree: false,
            enable_ucb_spread: false,
            enable_entropy_beam: false,
            enable_fold_variance: false,
            enable_turbovec_b4_b2: false,
            enable_subspace_cofetch: false,
            enable_glossary_synonyms: false,
            enable_okf_epistemic: false,
            enable_causal_arc_prior: false,
            enable_denning_proactive_ws: false,
            enable_ssa_read_alias: false,
            enable_density_log_budget: false,
            enable_fast_kernels: false,
            enable_ifc_unicode_security: false,
            enable_lexical_fsm_and_cdc: false,
            enable_deep_cut_lazysweep: false,
            enable_phase_actr_memory: false,
            enable_bocpd_dtaci_adagres: false,
            enable_engram_phrase_memory: false,
            enable_csa2_dsa_hierarchy: false,
            enable_frontier_adapters_and_thinking: false,
            enable_markov_twoscale_and_host_backstops: false,
            enable_utility_credit_and_loop_guards: false,
            enable_prefill_warmup_and_lookahead: false,
            enable_mflashkv_two_tier_sweep: false,
            enable_pure_lru_pool_and_packfile: false,
            ..Self::default()
        }
    }

    /// Frozen `LATTICE v0.0.2` reference configuration (v0.0.3–v0.0.10 layers disabled).
    pub fn v0_0_2_reference() -> Self {
        Self {
            enable_ppmi_subword: false,
            enable_dred_tms: false,
            enable_trust_lattice: false,
            enable_dual_profile: false,
            enable_link_prediction: false,
            enable_chunk_alignment: false,
            enable_ward_tree: false,
            enable_ucb_spread: false,
            enable_entropy_beam: false,
            enable_fold_variance: false,
            enable_turbovec_b4_b2: false,
            enable_subspace_cofetch: false,
            enable_glossary_synonyms: false,
            enable_okf_epistemic: false,
            enable_causal_arc_prior: false,
            enable_denning_proactive_ws: false,
            enable_ssa_read_alias: false,
            enable_density_log_budget: false,
            enable_fast_kernels: false,
            enable_ifc_unicode_security: false,
            enable_lexical_fsm_and_cdc: false,
            enable_deep_cut_lazysweep: false,
            enable_phase_actr_memory: false,
            enable_bocpd_dtaci_adagres: false,
            enable_engram_phrase_memory: false,
            enable_csa2_dsa_hierarchy: false,
            enable_frontier_adapters_and_thinking: false,
            enable_markov_twoscale_and_host_backstops: false,
            enable_utility_credit_and_loop_guards: false,
            enable_prefill_warmup_and_lookahead: false,
            enable_mflashkv_two_tier_sweep: false,
            enable_pure_lru_pool_and_packfile: false,
            ..Self::default()
        }
    }

    /// Frozen `LATTICE v0.0.3` reference configuration (v0.0.4–v0.0.10 layers disabled).
    pub fn v0_0_3_reference() -> Self {
        Self {
            enable_dred_tms: false,
            enable_trust_lattice: false,
            enable_dual_profile: false,
            enable_link_prediction: false,
            enable_chunk_alignment: false,
            enable_ward_tree: false,
            enable_ucb_spread: false,
            enable_entropy_beam: false,
            enable_fold_variance: false,
            enable_turbovec_b4_b2: false,
            enable_subspace_cofetch: false,
            enable_glossary_synonyms: false,
            enable_okf_epistemic: false,
            enable_causal_arc_prior: false,
            enable_denning_proactive_ws: false,
            enable_ssa_read_alias: false,
            enable_density_log_budget: false,
            enable_fast_kernels: false,
            enable_ifc_unicode_security: false,
            enable_lexical_fsm_and_cdc: false,
            enable_deep_cut_lazysweep: false,
            enable_phase_actr_memory: false,
            enable_bocpd_dtaci_adagres: false,
            enable_engram_phrase_memory: false,
            enable_csa2_dsa_hierarchy: false,
            enable_frontier_adapters_and_thinking: false,
            enable_markov_twoscale_and_host_backstops: false,
            enable_utility_credit_and_loop_guards: false,
            enable_prefill_warmup_and_lookahead: false,
            enable_mflashkv_two_tier_sweep: false,
            enable_pure_lru_pool_and_packfile: false,
            ..Self::default()
        }
    }

    /// Frozen `LATTICE v0.0.5` reference configuration (v0.0.6–v0.0.10 layers disabled).
    pub fn v0_0_5_reference() -> Self {
        Self {
            enable_chunk_alignment: false,
            enable_ward_tree: false,
            enable_ucb_spread: false,
            enable_entropy_beam: false,
            enable_fold_variance: false,
            enable_turbovec_b4_b2: false,
            enable_subspace_cofetch: false,
            enable_glossary_synonyms: false,
            enable_okf_epistemic: false,
            enable_causal_arc_prior: false,
            enable_denning_proactive_ws: false,
            enable_ssa_read_alias: false,
            enable_density_log_budget: false,
            enable_fast_kernels: false,
            enable_ifc_unicode_security: false,
            enable_lexical_fsm_and_cdc: false,
            enable_deep_cut_lazysweep: false,
            enable_phase_actr_memory: false,
            enable_bocpd_dtaci_adagres: false,
            enable_engram_phrase_memory: false,
            enable_csa2_dsa_hierarchy: false,
            enable_frontier_adapters_and_thinking: false,
            enable_markov_twoscale_and_host_backstops: false,
            enable_utility_credit_and_loop_guards: false,
            enable_prefill_warmup_and_lookahead: false,
            enable_mflashkv_two_tier_sweep: false,
            enable_pure_lru_pool_and_packfile: false,
            ..Self::default()
        }
    }

    /// Frozen `LATTICE v0.0.6` reference configuration (v0.0.7–v0.0.10 layers disabled).
    pub fn v0_0_6_reference() -> Self {
        Self {
            enable_turbovec_b4_b2: false,
            enable_subspace_cofetch: false,
            enable_glossary_synonyms: false,
            enable_okf_epistemic: false,
            enable_causal_arc_prior: false,
            enable_denning_proactive_ws: false,
            enable_ssa_read_alias: false,
            enable_density_log_budget: false,
            enable_fast_kernels: false,
            enable_ifc_unicode_security: false,
            enable_lexical_fsm_and_cdc: false,
            enable_deep_cut_lazysweep: false,
            enable_phase_actr_memory: false,
            enable_bocpd_dtaci_adagres: false,
            enable_engram_phrase_memory: false,
            enable_csa2_dsa_hierarchy: false,
            enable_frontier_adapters_and_thinking: false,
            enable_markov_twoscale_and_host_backstops: false,
            enable_utility_credit_and_loop_guards: false,
            enable_prefill_warmup_and_lookahead: false,
            enable_mflashkv_two_tier_sweep: false,
            enable_pure_lru_pool_and_packfile: false,
            ..Self::default()
        }
    }

    /// Frozen `LATTICE v0.0.7` reference configuration (v0.0.8–v0.0.10 layers disabled).
    pub fn v0_0_7_reference() -> Self {
        Self {
            enable_causal_arc_prior: false,
            enable_denning_proactive_ws: false,
            enable_ssa_read_alias: false,
            enable_density_log_budget: false,
            enable_fast_kernels: false,
            enable_ifc_unicode_security: false,
            enable_lexical_fsm_and_cdc: false,
            enable_deep_cut_lazysweep: false,
            enable_phase_actr_memory: false,
            enable_bocpd_dtaci_adagres: false,
            enable_engram_phrase_memory: false,
            enable_csa2_dsa_hierarchy: false,
            enable_frontier_adapters_and_thinking: false,
            enable_markov_twoscale_and_host_backstops: false,
            enable_utility_credit_and_loop_guards: false,
            enable_prefill_warmup_and_lookahead: false,
            enable_mflashkv_two_tier_sweep: false,
            enable_pure_lru_pool_and_packfile: false,
            ..Self::default()
        }
    }

    /// Frozen `LATTICE v0.0.8` reference configuration (v0.0.9–v0.0.10 layers disabled).
    pub fn v0_0_8_reference() -> Self {
        Self {
            enable_ifc_unicode_security: false,
            enable_lexical_fsm_and_cdc: false,
            enable_deep_cut_lazysweep: false,
            enable_phase_actr_memory: false,
            enable_bocpd_dtaci_adagres: false,
            enable_engram_phrase_memory: false,
            enable_csa2_dsa_hierarchy: false,
            enable_frontier_adapters_and_thinking: false,
            enable_markov_twoscale_and_host_backstops: false,
            enable_utility_credit_and_loop_guards: false,
            enable_prefill_warmup_and_lookahead: false,
            enable_mflashkv_two_tier_sweep: false,
            enable_pure_lru_pool_and_packfile: false,
            ..Self::default()
        }
    }

    /// Frozen `LATTICE v0.0.9` reference configuration (v0.0.10–v0.0.11 layers disabled).
    pub fn v0_0_9_reference() -> Self {
        Self {
            enable_engram_phrase_memory: false,
            enable_csa2_dsa_hierarchy: false,
            enable_frontier_adapters_and_thinking: false,
            enable_markov_twoscale_and_host_backstops: false,
            enable_utility_credit_and_loop_guards: false,
            enable_prefill_warmup_and_lookahead: false,
            enable_mflashkv_two_tier_sweep: false,
            enable_pure_lru_pool_and_packfile: false,
            ..Self::default()
        }
    }

    /// Frozen `LATTICE v0.0.10` reference configuration (v0.0.11 MFlashKV/MSA2/PureLRU layers disabled).
    pub fn v0_0_10_reference() -> Self {
        Self {
            enable_prefill_warmup_and_lookahead: false,
            enable_mflashkv_two_tier_sweep: false,
            enable_pure_lru_pool_and_packfile: false,
            ..Self::default()
        }
    }
}

/// Capability-typed security descriptor for harness tools (default-deny for ReadOnly subagents).
/// Replaces brittle hardcoded substring lists (`"read_file"`, `"edit_file"`, `"run_command"`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolCapabilities {
    pub reads_workspace: bool,
    pub writes_workspace: bool,
    pub exec_shell: bool,
    pub network_untrusted: bool,
    pub agent_control: bool,
}

impl ToolCapabilities {
    /// Deterministic capability classification derived from canonical action semantics and
    /// explicit `ToolEffect` observations (with strict fail-closed classification for shell/network/control).
    pub fn classify(tool_name: &str, effects: &[ToolEffect]) -> Self {
        let lower = tool_name.trim().to_ascii_lowercase();
        let tokens: Vec<&str> = lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty())
            .collect();
        let has_tok = |targets: &[&str]| tokens.iter().any(|t| targets.contains(t));

        let effect_read = effects
            .iter()
            .any(|e| matches!(e, ToolEffect::Read { .. }));
        let effect_write = effects
            .iter()
            .any(|e| matches!(e, ToolEffect::Write { .. }));

        let agent_control = has_tok(&["spawn", "kill", "stop", "abort", "subagent", "agent", "agents"])
            && !has_tok(&["agentsmd"]);
        let exec_shell = has_tok(&[
            "command", "cmd", "exec", "shell", "bash", "sh", "zsh", "terminal", "run",
            "deploy", "publish", "eval", "python", "node", "script",
        ]) && !has_tok(&["test", "tests", "check", "lint", "clippy", "verify"]);
        let is_test_runner = has_tok(&["test", "tests", "pytest", "jest", "vitest", "cargo", "forge", "verify", "check", "lint"]);
        let network_untrusted = has_tok(&[
            "web", "url", "http", "https", "fetch", "scrape", "browser", "curl", "wget",
            "external", "rss", "email", "mail", "slack", "discord", "jira", "github",
            "tavily", "playwright", "untrusted", "search",
        ]) && !has_tok(&["artifact", "session", "grep", "ripgrep", "rg", "glob", "file", "symbol", "repo", "codebase", "workspace"]);
        let writes_workspace = effect_write
            || has_tok(&[
                "write", "edit", "patch", "apply", "delete", "remove", "rm", "mv",
                "rename", "create", "mkdir", "touch", "format", "fmt", "commit", "push",
                "merge", "checkout", "reset", "install", "update", "replace", "insert",
            ]);
        let reads_workspace = effect_read
            || (!writes_workspace
                && !exec_shell
                && !network_untrusted
                && !agent_control
                && (has_tok(&[
                    "read", "view", "cat", "open", "get", "list", "ls", "find", "glob",
                    "grep", "rg", "ripgrep", "diff", "status", "log", "blame", "symbol",
                    "symbols", "outline", "inspect", "discover", "fetch", "repo", "map",
                    "stat", "head", "tail", "tree", "browse", "precedents", "bitemporal",
                    "profile", "dox", "okf", "validate", "attribution", "forecast",
                ]) || is_test_runner));

        Self {
            reads_workspace,
            writes_workspace,
            exec_shell,
            network_untrusted,
            agent_control,
        }
    }

    /// Strict default-deny check for `SubagentAccessMode::ReadOnly`:
    /// ONLY tools positively classified as read-only workspace/analysis tools with zero write,
    /// shell execution, untrusted network, or agent-control capability are permitted!
    pub fn is_readonly_safe(self) -> bool {
        self.reads_workspace
            && !self.writes_workspace
            && !self.exec_shell
            && !self.agent_control
    }

    /// True when the tool operates directly on trusted local workspace files/tests (not untrusted external feeds).
    pub fn is_trusted_local_workspace(self) -> bool {
        (self.reads_workspace || self.writes_workspace)
            && !self.network_untrusted
            && !self.exec_shell
    }
}

/// Confidentiality axis of the 2D FIDES/CaMeL Product IFC Security Lattice (`Public <= Internal <= Secret`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ConfidentialityTier {
    #[default]
    Public = 0,
    Internal = 1,
    Secret = 2,
}

impl ConfidentialityTier {
    pub fn join(self, other: Self) -> Self {
        if self >= other { self } else { other }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Internal => "internal",
            Self::Secret => "secret",
        }
    }
}

/// Canonical deterministic JSON serialization with recursively sorted object keys.
/// Structurally eliminates prefix cache misses caused by non-deterministic map order (Bug B3).
pub fn canonical_json_string(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => "null".to_string(),
        serde_json::Value::Bool(b) => b.to_string(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into()),
        serde_json::Value::Array(arr) => {
            let items: Vec<String> = arr.iter().map(canonical_json_string).collect();
            format!("[{}]", items.join(","))
        }
        serde_json::Value::Object(map) => {
            let mut sorted: BTreeMap<&str, &serde_json::Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.as_str(), v);
            }
            let pairs: Vec<String> = sorted
                .into_iter()
                .map(|(k, v)| {
                    let ks = serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into());
                    format!("{ks}:{}", canonical_json_string(v))
                })
                .collect();
            format!("{{{}}}", pairs.join(","))
        }
    }
}
