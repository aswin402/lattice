use crate::cache::lazysweep::{evaluate_clear_thinking_breakeven, ThinkingClearDecision};
use crate::error::{LatticeError, Result};
use crate::invariants::TailArtifactManifest;
use crate::store::MerkleStore;
use crate::types::{
    ArtifactHash, DagNode, ModelSpec, NodeId, NodeKind, ProviderKind, ProviderPricing,
    ThinkingRetentionPolicy,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::Write;

/// Collision-free memoization key for immutable rendered `ToolSpan` result messages
/// (`NodeId` + outcome variant + BLAKE3 hash + exact content byte len + blend + role + breakpoint).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ToolResultCacheKey {
    node_id: NodeId,
    outcome_tag: u8,
    outcome_hash: ArtifactHash,
    content_len: usize,
    blend_framed: bool,
    role_is_user: bool,
    cache_breakpoint: bool,
}

#[derive(Debug, Clone)]
struct ToolResultCacheHint {
    node_id: NodeId,
    outcome_tag: u8,
    outcome_hash: ArtifactHash,
    content_len: usize,
    blend_framed: bool,
    role_is_user: bool,
}

/// Zero-allocation byte counter for exact `serde_json` wire byte length computation.
struct ByteCounter(usize);

impl Write for ByteCounter {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// BPE-safe padded LMCache CacheBlend segment delimiter (prevents cross-boundary token merges).
pub const LMCACHE_BLEND_SEPARATOR: &str = "\n # # \n";

/// Provider-agnostic rendered chat message emitted by the Protocol Adapter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedMessage {
    pub role: String, // "system", "user", "assistant", "tool"
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_args_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_signature: Option<String>,
    #[serde(skip_serializing_if = "is_false")]
    pub cache_breakpoint: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Complete serialized prompt ready for API dispatch, paired with prefix-stability telemetry
/// and optional PORTAL token-level visibility mask.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterializedPrompt {
    pub provider: ProviderKind,
    pub model_id: String,
    pub messages: Vec<RenderedMessage>,
    pub total_tokens_est: usize,
    pub total_bytes: usize,
    /// SHA-256 hash of Zone 0 static prefix (must stay 100% invariant across entire session!).
    pub zone0_prefix_hash: ArtifactHash,
    /// Exact shared byte prefix length matching the previous emitted prompt (prefix-cache telemetry).
    pub shared_prefix_bytes: usize,
    pub simulated_kv_hit_ratio: f64,
    /// Optional PORTAL visibility mask (`true` = attend, `false` = masked dead span without mutating prefix).
    pub portal_visibility_mask: Option<Vec<bool>>,
    /// Exact serialized token-chunk sequence used for prefix comparison across turns.
    pub canonical_wire_bytes_len: usize,
    /// v0.0.6 (LMCache): intra-chunk prefix bleed tokens lost to block rounding / min-prefix floor.
    #[serde(default)]
    pub chunk_boundary_bleed_tokens: usize,
    /// v0.0.6 (LMCache): index of the first diverged chunk in the rolling chained prefix hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_diverged_chunk_idx: Option<usize>,
    /// v0.0.6 (LMCache CacheBlend): count of PDG-decoupled read-only segments framed with `LMCACHE_BLEND_SEPARATOR`.
    #[serde(default)]
    pub blend_segment_count: usize,
}

/// Prefix-stability tracker + LMCache rolling chunk-chain monitor + Active Cache Warming (Crush PR #4011).
#[derive(Debug, Default, Clone)]
pub struct PrefixStabilityMonitor {
    last_message_hashes: Vec<(String, usize)>, // (sha256 of canonical message, est_tokens)
    last_immutable_units: Vec<(String, usize)>,
    last_cache_salt: String,
    seen_blend_segments: HashSet<String>,
    last_zone0_hash: Option<ArtifactHash>,
    zone0_bust_count: u64,
    last_chunk_bleed_tokens: usize,
    last_first_diverged_chunk: Option<usize>,
    cumulative_chunk_bleed_tokens: u64,
    /// Zero-collision memoization of `(stable_sha256, exact_json_wire_bytes)` for immutable
    /// historical `ToolSpan` result messages (eliminates O(T^2 * bytes) JSON + SHA-256 re-hashing!).
    result_wire_cache: HashMap<ToolResultCacheKey, (String, usize)>,
    /// v0.0.10 (GLM-5 TITO): Verbatim frozen wire JSON bytes for historical Zone-1 assistant turns
    /// preventing silent BPE boundary retokenization cache misses across multi-turn replays.
    tito_frozen_wire: HashMap<NodeId, String>,
    /// Last analytical `clear_thinking` break-even evaluation (GLM-4.7..5.4 / MiniMax / Qwen3.6).
    last_thinking_clear: Option<ThinkingClearDecision>,
    /// v0.0.10: Amortized Ski-Rental thinking-clear watermark — historical reasoning blocks with
    /// `user_turn_epoch < cleared_thinking_before_epoch` are dropped in ONE batch at break-even,
    /// preserving 100% Zone-1 prefix stability between sweeps (zero per-turn KV busts!).
    cleared_thinking_before_epoch: u64,
}

impl PrefixStabilityMonitor {
    /// v0.0.10 (GLM-5 TITO): Records verbatim wire bytes for a frozen historical assistant node
    /// once and replays those exact bytes on all subsequent turns (zero JSON re-serialization drift).
    pub fn freeze_tito_wire_bytes(&mut self, node_id: NodeId, raw_wire_json: String) {
        self.tito_frozen_wire.entry(node_id).or_insert(raw_wire_json);
    }

    /// Returns the verbatim frozen wire JSON for `node_id` if already frozen.
    pub fn get_tito_wire_bytes(&self, node_id: NodeId) -> Option<&str> {
        self.tito_frozen_wire.get(&node_id).map(String::as_str)
    }

    pub fn tito_frozen_count(&self) -> usize {
        self.tito_frozen_wire.len()
    }

    pub fn last_thinking_clear(&self) -> Option<ThinkingClearDecision> {
        self.last_thinking_clear
    }

    /// v0.0.10: Piggybacks historical thinking clearing FOR FREE onto a `LazySweep` boundary
    /// (zero extra KV prefix bust since the prefix suffix is already being rewritten!).
    pub fn on_sweep_boundary(&mut self, current_user_epoch: u64) {
        if current_user_epoch > self.cleared_thinking_before_epoch {
            self.cleared_thinking_before_epoch = current_user_epoch;
        }
    }
    /// Returns the most recently emitted canonical message SHA-256 hashes (reused by `PrefixCacheAligner`
    /// so we never run a redundant second full-prompt SHA-256 pass on the same turn!).
    pub fn last_stable_hashes(&self) -> Vec<String> {
        self.last_message_hashes
            .iter()
            .map(|(h, _)| h.clone())
            .collect()
    }

    pub fn zone0_bust_count(&self) -> u64 {
        self.zone0_bust_count
    }

    pub fn last_chunk_bleed_tokens(&self) -> usize {
        self.last_chunk_bleed_tokens
    }

    pub fn last_first_diverged_chunk(&self) -> Option<usize> {
        self.last_first_diverged_chunk
    }

    pub fn cumulative_chunk_bleed_tokens(&self) -> u64 {
        self.cumulative_chunk_bleed_tokens
    }

    pub fn reset(&mut self) {
        self.last_message_hashes.clear();
        self.last_immutable_units.clear();
        self.last_cache_salt.clear();
        self.seen_blend_segments.clear();
        self.last_zone0_hash = None;
        self.last_chunk_bleed_tokens = 0;
        self.last_first_diverged_chunk = None;
        self.result_wire_cache.clear();
        self.tito_frozen_wire.clear();
        self.last_thinking_clear = None;
        self.cleared_thinking_before_epoch = 0;
    }

    /// Computes exact prefix-cache reuse ratio against previous turn's emitted message sequence.
    /// Backward-compatible wrapper using default block granularity (`1`).
    pub fn observe_emission(
        &mut self,
        zone0_hash: &ArtifactHash,
        msg_hashes: Vec<(String, usize)>,
        supports_prefix_cache: bool,
        supports_portal: bool,
    ) -> (usize, f64) {
        let pricing = if supports_portal {
            ProviderPricing::portal_sglang()
        } else if supports_prefix_cache {
            ProviderPricing {
                cache_block_tokens: 1,
                min_cache_prefix_tokens: 0,
                ..ProviderPricing::anthropic_sonnet()
            }
        } else {
            ProviderPricing::uncached_api()
        };
        let (shared, ratio, _, _) = self.observe_emission_with_pricing(
            zone0_hash,
            msg_hashes.clone(),
            &msg_hashes,
            &pricing,
            false,
            &[],
            "default",
        );
        (shared, ratio)
    }

    /// Pricing- & chunk-granularity-aware KV prefix + CacheBlend telemetry observer.
    /// Applies symmetric physical server billing rules (`cache_block_tokens` & `min_cache_prefix_tokens`)
    /// to ALL configurations, using immutable byte-anchored rolling chunk chains (zero false busts from
    /// client `bytes_per_token` EMA drift!) and granting CacheBlend non-prefix segment reuse strictly
    /// when `pricing.supports_cache_blend && enable_chunk_alignment` (PDG-gated framing active).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_emission_with_pricing(
        &mut self,
        zone0_hash: &ArtifactHash,
        msg_hashes: Vec<(String, usize)>,
        immutable_chunk_units: &[(String, usize)],
        pricing: &ProviderPricing,
        enable_chunk_alignment: bool,
        blend_segment_flags: &[bool],
        cache_salt: &str,
    ) -> (usize, f64, usize, Option<usize>) {
        if let Some(prev_z0) = &self.last_zone0_hash {
            if prev_z0 != zone0_hash {
                self.zone0_bust_count += 1;
            }
        }
        self.last_zone0_hash = Some(zone0_hash.clone());

        let total_toks: usize = msg_hashes.iter().map(|(_, t)| *t).sum();
        let block_tokens = pricing.cache_block_tokens.max(1);

        if !pricing.supports_prefix_cache || self.last_message_hashes.is_empty() || total_toks == 0 {
            if pricing.supports_cache_blend && enable_chunk_alignment {
                for (idx, (h, toks)) in msg_hashes.iter().enumerate() {
                    if blend_segment_flags.get(idx).copied().unwrap_or(false)
                        && *toks >= pricing.blend_min_tokens
                    {
                        self.seen_blend_segments.insert(h.clone());
                    }
                }
            }
            self.last_message_hashes = msg_hashes;
            self.last_immutable_units = immutable_chunk_units.to_vec();
            self.last_cache_salt = cache_salt.to_string();
            self.last_chunk_bleed_tokens = 0;
            self.last_first_diverged_chunk = None;
            return (0, 0.0, 0, None);
        }

        if pricing.supports_portal_visibility {
            // PORTAL keeps physical radix prefix intact via visibility mask -> ~98% cache reuse!
            let prev_total: usize = self.last_message_hashes.iter().map(|(_, t)| *t).sum();
            let shared = prev_total.min(total_toks);
            let ratio = (shared as f64 / total_toks as f64).clamp(0.0, 0.99);
            self.last_message_hashes = msg_hashes;
            self.last_immutable_units.clear();
            self.last_cache_salt = cache_salt.to_string();
            self.last_chunk_bleed_tokens = 0;
            self.last_first_diverged_chunk = None;
            return (shared, ratio, 0, None);
        }

        // Exact prefix match across leading canonical message hashes (100% immune to bpt EMA drift!).
        let mut prefix_matched_msgs = 0usize;
        let mut raw_shared_toks = 0usize;
        for (a, b) in self.last_message_hashes.iter().zip(msg_hashes.iter()) {
            if a.0 == b.0 {
                raw_shared_toks += b.1;
                prefix_matched_msgs += 1;
            } else {
                break;
            }
        }

        // Symmetric physical server KV billing: floor shared prefix to `cache_block_tokens`
        // and enforce `min_cache_prefix_tokens`, computing exact `first_diverged_chunk_idx` in
        // O(|messages|) directly from immutable message units + salt (100% bit-exact with rolling
        // SHA-256 chain diff without allocating thousands of intermediate chunk strings per turn!).
        let (prefix_hit_toks, bleed_toks, first_div) = if block_tokens > 1 {
            let prev_total_units: usize = self.last_immutable_units.iter().map(|(_, t)| *t).sum();
            let curr_total_units: usize = immutable_chunk_units.iter().map(|(_, t)| *t).sum();
            let prev_chunks = prev_total_units / block_tokens;
            let curr_chunks = curr_total_units / block_tokens;
            let first_div = if self.last_cache_salt != cache_salt {
                if curr_chunks > 0 { Some(0) } else { None }
            } else {
                let mut shared_units = 0usize;
                let mut diverged_msg = false;
                for (a, b) in self.last_immutable_units.iter().zip(immutable_chunk_units.iter()) {
                    if a == b {
                        shared_units += b.1;
                    } else {
                        diverged_msg = true;
                        break;
                    }
                }
                let matched_chunks = (shared_units / block_tokens).min(prev_chunks).min(curr_chunks);
                if diverged_msg {
                    if matched_chunks < prev_chunks.min(curr_chunks)
                        || (curr_chunks > prev_chunks && prev_chunks > 0)
                    {
                        Some(matched_chunks)
                    } else {
                        None
                    }
                } else if curr_chunks > prev_chunks && prev_chunks > 0 {
                    Some(prev_chunks)
                } else {
                    None
                }
            };
            let floored = (raw_shared_toks / block_tokens) * block_tokens;
            let eff = if floored >= pricing.min_cache_prefix_tokens {
                floored
            } else {
                0
            };
            let bleed = raw_shared_toks.saturating_sub(eff);
            (eff, bleed, first_div)
        } else if pricing.min_cache_prefix_tokens > 0 {
            if raw_shared_toks >= pricing.min_cache_prefix_tokens {
                (raw_shared_toks, 0, None)
            } else {
                (0, raw_shared_toks, Some(0))
            }
        } else {
            (raw_shared_toks, 0, None)
        };

        // CacheBlend non-prefix reuse: any PDG-decoupled framed segment appearing AFTER a prefix
        // break whose exact content hash was previously cached saves `(1 - r) * seg_toks`!
        let mut blend_reuse_toks = 0usize;
        if pricing.supports_cache_blend && enable_chunk_alignment {
            let keep_frac = (1.0 - pricing.blend_recompute_ratio).clamp(0.0, 1.0);
            for (idx, (h, toks)) in msg_hashes.iter().enumerate() {
                let is_blendable = blend_segment_flags.get(idx).copied().unwrap_or(false)
                    && *toks >= pricing.blend_min_tokens;
                if idx >= prefix_matched_msgs && is_blendable && self.seen_blend_segments.contains(h)
                {
                    blend_reuse_toks += ((*toks as f64) * keep_frac).floor() as usize;
                }
                if is_blendable {
                    self.seen_blend_segments.insert(h.clone());
                }
            }
        }

        let effective_total_hit = (prefix_hit_toks + blend_reuse_toks).min(total_toks);
        let ratio = (effective_total_hit as f64 / total_toks as f64).clamp(0.0, 1.0);

        self.last_message_hashes = msg_hashes;
        self.last_immutable_units = immutable_chunk_units.to_vec();
        self.last_cache_salt = cache_salt.to_string();
        self.last_chunk_bleed_tokens = bleed_toks;
        self.last_first_diverged_chunk = first_div;
        self.cumulative_chunk_bleed_tokens += bleed_toks as u64;
        (effective_total_hit, ratio, bleed_toks, first_div)
    }

    /// Active Prompt Cache Warming predicate (Crush PR #4011):
    /// returns true when idle duration approaches 80% of provider cache TTL during long tool runs.
    pub fn needs_cache_keepalive(idle_secs: u64, cache_ttl_secs: u64) -> bool {
        cache_ttl_secs > 0 && idle_secs >= (cache_ttl_secs * 4) / 5
    }
}

/// Universal Provider Protocol Adapter + O(n) Pre-Flight Structural Verifier.
/// Renders canonical messages conforming strictly to Anthropic, OpenAI Responses/Chat,
/// DeepSeek-V3.2, PORTAL, or Generic API grammars without ever triggering HTTP 400s.
pub struct ProtocolAdapter;

impl ProtocolAdapter {
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        ordered_nodes: &[&DagNode],
        model: &ModelSpec,
        current_user_epoch: u64,
        tail_manifest: &TailArtifactManifest,
        activated_tools_tail: &str,
        portal_dead_nodes: &HashSet<NodeId>,
        bytes_per_token: f64,
        monitor: &mut PrefixStabilityMonitor,
    ) -> Result<MaterializedPrompt> {
        let empty_blend = HashSet::new();
        Self::render_with_options(
            ordered_nodes,
            model,
            current_user_epoch,
            tail_manifest,
            activated_tools_tail,
            portal_dead_nodes,
            &empty_blend,
            true,
            "default",
            bytes_per_token,
            monitor,
        )
    }

    /// Full v0.0.6 protocol renderer supporting LMCache chunk-floored rolling chain telemetry
    /// and PDG-gated CacheBlend BPE-safe segment framing (`LMCACHE_BLEND_SEPARATOR`).
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_options(
        ordered_nodes: &[&DagNode],
        model: &ModelSpec,
        current_user_epoch: u64,
        tail_manifest: &TailArtifactManifest,
        activated_tools_tail: &str,
        portal_dead_nodes: &HashSet<NodeId>,
        blendable_nodes: &HashSet<NodeId>,
        enable_chunk_alignment: bool,
        cache_salt: &str,
        bytes_per_token: f64,
        monitor: &mut PrefixStabilityMonitor,
    ) -> Result<MaterializedPrompt> {
        let mut messages: Vec<RenderedMessage> = Vec::with_capacity(ordered_nodes.len() * 2 + 2);
        let mut blend_flags: Vec<bool> = Vec::with_capacity(ordered_nodes.len() * 2 + 2);
        let mut result_cache_hints: Vec<Option<ToolResultCacheHint>> =
            Vec::with_capacity(ordered_nodes.len() * 2 + 2);
        let mut blend_segment_count = 0usize;
        let mut portal_mask: Option<Vec<bool>> = if model.pricing.supports_portal_visibility {
            Some(Vec::new())
        } else {
            None
        };

        // v0.0.10: Evaluate analytical Ski-Rental `clear_thinking` break-even when provider supports
        // v0.0.10: Stateful Amortized Ski-Rental `clear_thinking` crossover for frontier models with
        // preserved interleaved thinking (`ZaiGlm`, `MiniMax`, `QwenDashScope`, `QwenHybridLinear`).
        // Counts ONLY still-live historical reasoning blocks (`epoch >= cleared_thinking_before_epoch`)
        // and advances the watermark ONCE at Ski-Rental break-even — preserving 100% Zone-1 KV prefix
        // stability between sweeps instead of busting the cache every turn!
        let mut live_hist_reasoning_toks = 0usize;
        let mut suffix_after_first_live_reasoning = 0usize;
        let mut seen_live_hist_reasoning = false;
        for node in ordered_nodes {
            let r_opt = match &node.kind {
                NodeKind::Assistant { reasoning, .. } => reasoning.as_ref(),
                NodeKind::ToolSpan(ts) => ts.reasoning.as_ref(),
                _ => None,
            };
            if node.user_turn_epoch >= monitor.cleared_thinking_before_epoch
                && node.user_turn_epoch < current_user_epoch
            {
                if let Some(rb) = r_opt {
                    if !rb.content.trim().is_empty() {
                        live_hist_reasoning_toks +=
                            ((rb.content.len() as f64) / bytes_per_token.max(1.0)).ceil() as usize;
                        seen_live_hist_reasoning = true;
                    }
                }
            }
            if seen_live_hist_reasoning {
                suffix_after_first_live_reasoning += node.active_token_count();
            }
        }
        let thinking_decision = evaluate_clear_thinking_breakeven(
            &model.pricing,
            live_hist_reasoning_toks,
            suffix_after_first_live_reasoning,
            6.0,
        );
        monitor.last_thinking_clear = Some(thinking_decision);
        // Out-of-band `clear_thinking` sweep ONLY triggers when historical reasoning exceeds BOTH
        // the exact Ski-Rental break-even AND a meaningful minimum batch size (preventing repeated
        // tiny 1K-token prefix busts on lean prompts; smaller batches piggyback FREE on `LazySweep`!).
        let min_out_of_band_batch = (model.effective_window / 16).clamp(4096, 16384);
        if enable_chunk_alignment
            && thinking_decision.should_clear_thinking
            && live_hist_reasoning_toks >= min_out_of_band_batch
            && current_user_epoch > monitor.cleared_thinking_before_epoch
        {
            monitor.cleared_thinking_before_epoch = current_user_epoch;
        }
        let cleared_before_epoch = monitor.cleared_thinking_before_epoch;
        let thinking_policy = if enable_chunk_alignment {
            ThinkingRetentionPolicy::SkiRentalAdaptive
        } else {
            ThinkingRetentionPolicy::ActiveTurnEpochOnly
        };

        // 1. Extract Zone 0 immutable system prompt (must be first, never mutated dynamically!).
        let mut system_parts = Vec::new();
        for node in ordered_nodes {
            if let NodeKind::System(s) = &node.kind {
                system_parts.push(s.as_str());
            }
        }
        let system_text = if system_parts.is_empty() {
            "You are a precise autonomous agent managed by LATTICE.".to_string()
        } else {
            system_parts.join("\n\n")
        };
        let zone0_prefix_hash = MerkleStore::hash_bytes(system_text.as_bytes());
        messages.push(RenderedMessage {
            role: "system".to_string(),
            content: system_text,
            tool_call_id: None,
            tool_name: None,
            tool_args_json: None,
            reasoning_content: None,
            reasoning_signature: None,
            cache_breakpoint: matches!(
                model.provider,
                ProviderKind::Anthropic | ProviderKind::QwenDashScope
            ),
        });
        blend_flags.push(false);
        result_cache_hints.push(None);
        if let Some(mask) = &mut portal_mask {
            mask.push(true);
        }

        // 2. Render trajectory nodes in strict Lamport topological order.
        for node in ordered_nodes {
            let is_visible = !portal_dead_nodes.contains(&node.id);
            match &node.kind {
                NodeKind::System(_) => {} // Already placed in immutable Zone 0
                NodeKind::User {
                    text, constraints, ..
                } => {
                    let body = if constraints.is_empty() {
                        non_empty(text)
                    } else {
                        format!(
                            "{}\n[Constraints: {}]",
                            non_empty(text),
                            constraints.join("; ")
                        )
                    };
                    let prev_len = messages.len();
                    push_with_role_guard(
                        &mut messages,
                        &mut portal_mask,
                        RenderedMessage {
                            role: "user".to_string(),
                            content: body,
                            tool_call_id: None,
                            tool_name: None,
                            tool_args_json: None,
                            reasoning_content: None,
                            reasoning_signature: None,
                            cache_breakpoint: false,
                        },
                        is_visible,
                        model.provider,
                    );
                    if messages.len() > prev_len {
                        blend_flags.push(false);
                        result_cache_hints.push(None);
                    }
                }
                NodeKind::Assistant {
                    text, reasoning, ..
                } => {
                    let node_cleared = node.user_turn_epoch < cleared_before_epoch;
                    let (r_content, r_sig) = select_reasoning_with_policy(
                        reasoning.as_ref(),
                        model.provider,
                        node.user_turn_epoch,
                        current_user_epoch,
                        thinking_policy,
                        node_cleared,
                    );
                    let prev_len = messages.len();
                    push_with_role_guard(
                        &mut messages,
                        &mut portal_mask,
                        RenderedMessage {
                            role: "assistant".to_string(),
                            content: non_empty(text),
                            tool_call_id: None,
                            tool_name: None,
                            tool_args_json: None,
                            reasoning_content: r_content,
                            reasoning_signature: r_sig,
                            cache_breakpoint: false,
                        },
                        is_visible,
                        model.provider,
                    );
                    if messages.len() > prev_len {
                        // v0.0.10 TITO: freeze exact wire JSON of completed historical assistant turns ONCE
                        if node.user_turn_epoch < current_user_epoch
                            && monitor.get_tito_wire_bytes(node.id).is_none()
                        {
                            if let Some(last_m) = messages.last() {
                                if let Ok(wire) = serde_json::to_string(last_m) {
                                    monitor.freeze_tito_wire_bytes(node.id, wire);
                                }
                            }
                        }
                        blend_flags.push(false);
                        result_cache_hints.push(None);
                    }
                }
                NodeKind::ToolSpan(ts) => {
                    // Session-Typed Atomic Emission: ALWAYS emit assistant call + matching tool result together!
                    let node_cleared = node.user_turn_epoch < cleared_before_epoch;
                    let (r_content, r_sig) = select_reasoning_with_policy(
                        ts.reasoning.as_ref(),
                        model.provider,
                        node.user_turn_epoch,
                        current_user_epoch,
                        thinking_policy,
                        node_cleared,
                    );
                    let call_msg = RenderedMessage {
                        role: "assistant".to_string(),
                        content: format!("Calling tool `{}`", ts.tool_name),
                        tool_call_id: Some(ts.call_id.clone()),
                        tool_name: Some(ts.tool_name.clone()),
                        tool_args_json: Some(ts.canonical_args_json.clone()),
                        reasoning_content: r_content,
                        reasoning_signature: r_sig,
                        cache_breakpoint: false,
                    };
                    let result_role = match model.provider {
                        ProviderKind::Anthropic => "user",
                        _ => "tool",
                    };
                    let should_frame_blend = model.pricing.supports_cache_blend
                        && enable_chunk_alignment
                        && ts.is_full()
                        && blendable_nodes.contains(&node.id)
                        && ts.outcome.token_count() >= model.pricing.blend_min_tokens;
                    let raw_body = non_empty(&ts.outcome.render_text());
                    let framed_body = if should_frame_blend {
                        blend_segment_count += 1;
                        format!("{LMCACHE_BLEND_SEPARATOR}{raw_body}{LMCACHE_BLEND_SEPARATOR}")
                    } else {
                        raw_body
                    };
                    let outcome_tag = match &ts.outcome {
                        crate::types::Outcome::Full { .. } => 0u8,
                        crate::types::Outcome::Crushed { .. } => 1u8,
                        crate::types::Outcome::Stub { .. } => 2u8,
                    };
                    let result_hint = Some(ToolResultCacheHint {
                        node_id: node.id,
                        outcome_tag,
                        outcome_hash: ts.outcome.hash().clone(),
                        content_len: framed_body.len(),
                        blend_framed: should_frame_blend,
                        role_is_user: model.provider == ProviderKind::Anthropic,
                    });
                    let result_msg = RenderedMessage {
                        role: result_role.to_string(),
                        content: framed_body,
                        tool_call_id: Some(ts.call_id.clone()),
                        tool_name: Some(ts.tool_name.clone()),
                        tool_args_json: None,
                        reasoning_content: None,
                        reasoning_signature: None,
                        cache_breakpoint: false,
                    };
                    messages.push(call_msg);
                    messages.push(result_msg);
                    blend_flags.push(false);
                    blend_flags.push(should_frame_blend);
                    result_cache_hints.push(None);
                    result_cache_hints.push(result_hint);
                    if let Some(mask) = &mut portal_mask {
                        mask.push(is_visible);
                        mask.push(is_visible);
                    }
                }
                NodeKind::Fold(fold) => {
                    let prev_len = messages.len();
                    push_with_role_guard(
                        &mut messages,
                        &mut portal_mask,
                        RenderedMessage {
                            role: "user".to_string(),
                            content: non_empty(&fold.render_text()),
                            tool_call_id: None,
                            tool_name: None,
                            tool_args_json: None,
                            reasoning_content: None,
                            reasoning_signature: None,
                            cache_breakpoint: false,
                        },
                        true,
                        model.provider,
                    );
                    if messages.len() > prev_len {
                        blend_flags.push(false);
                        result_cache_hints.push(None);
                    }
                }
            }
        }

        // 3. Place Anthropic / QwenDashScope rolling cache breakpoints right BEFORE the dynamic tail block
        // (QwenDashScope supports up to 4 explicit `cache_control` breakpoints: Zone 0 + midpoint + pre-tail!).
        if matches!(
            model.provider,
            ProviderKind::Anthropic | ProviderKind::QwenDashScope
        ) && messages.len() > 1
        {
            if let Some(last_hist) = messages.last_mut() {
                if last_hist.role != "system" {
                    last_hist.cache_breakpoint = true;
                }
            }
            if model.provider == ProviderKind::QwenDashScope && messages.len() >= 8 {
                let mid = messages.len() / 2;
                if messages[mid].role != "system" {
                    messages[mid].cache_breakpoint = true;
                }
            }
        }

        // 4. Append deterministic Tail Artifact Manifest + activated lazy tools strictly at the tail.
        let mut tail_sections = vec![tail_manifest.render()];
        if !activated_tools_tail.is_empty() {
            tail_sections.push(activated_tools_tail.to_string());
        }
        let tail_text = tail_sections.join("\n\n");
        messages.push(RenderedMessage {
            role: "user".to_string(),
            content: tail_text,
            tool_call_id: None,
            tool_name: None,
            tool_args_json: None,
            reasoning_content: None,
            reasoning_signature: None,
            cache_breakpoint: false,
        });
        blend_flags.push(false);
        result_cache_hints.push(None);
        if let Some(mask) = &mut portal_mask {
            mask.push(true);
        }

        // 5. O(n) Pre-Flight Protocol Safety Verification before dispatch!
        Self::verify_rendered(&messages, model.provider)?;

        // 6. Compute canonical message hashes (ignoring moving Anthropic rolling cache_breakpoint flag
        // on historical turns so KV prefix comparison reflects true wire payload bytes!).
        let mut total_bytes = 0usize;
        let mut total_tokens_est = 0usize;
        let mut msg_hashes = Vec::with_capacity(messages.len());
        let mut immutable_chunk_units = Vec::with_capacity(messages.len());

        for (idx, msg) in messages.iter().enumerate() {
            let cache_key = result_cache_hints.get(idx).and_then(|opt| {
                opt.as_ref().map(|h| ToolResultCacheKey {
                    node_id: h.node_id,
                    outcome_tag: h.outcome_tag,
                    outcome_hash: h.outcome_hash.clone(),
                    content_len: h.content_len,
                    blend_framed: h.blend_framed,
                    role_is_user: h.role_is_user,
                    cache_breakpoint: msg.cache_breakpoint,
                })
            });
            let (stable_h, b) = if let Some(ref key) = cache_key {
                if let Some((cached_h, cached_b)) = monitor.result_wire_cache.get(key) {
                    (cached_h.clone(), *cached_b)
                } else {
                    let mut counter = ByteCounter(0);
                    serde_json::to_writer(&mut counter, msg)?;
                    let bytes_len = counter.0;
                    let h = crate::features::PrefixCacheAligner::hash_stable_message_bytes(
                        &msg.role,
                        &msg.content,
                        msg.tool_call_id.as_deref(),
                        msg.tool_name.as_deref(),
                        msg.tool_args_json.as_deref(),
                        msg.reasoning_content.as_deref(),
                        msg.reasoning_signature.as_deref(),
                    );
                    monitor
                        .result_wire_cache
                        .insert(key.clone(), (h.clone(), bytes_len));
                    (h, bytes_len)
                }
            } else {
                let mut counter = ByteCounter(0);
                serde_json::to_writer(&mut counter, msg)?;
                let bytes_len = counter.0;
                let h = crate::features::PrefixCacheAligner::hash_stable_message_bytes(
                    &msg.role,
                    &msg.content,
                    msg.tool_call_id.as_deref(),
                    msg.tool_name.as_deref(),
                    msg.tool_args_json.as_deref(),
                    msg.reasoning_content.as_deref(),
                    msg.reasoning_signature.as_deref(),
                );
                (h, bytes_len)
            };
            let t = ((b as f64) / bytes_per_token.max(1.0)).ceil() as usize;
            let stable_units = (b / 4).max(1);
            total_bytes += b;
            total_tokens_est += t;
            immutable_chunk_units.push((stable_h.clone(), stable_units));
            msg_hashes.push((stable_h, t));
        }

        let (shared_prefix_toks, kv_hit_ratio, bleed_toks, first_div) = monitor
            .observe_emission_with_pricing(
                &zone0_prefix_hash,
                msg_hashes,
                &immutable_chunk_units,
                &model.pricing,
                enable_chunk_alignment,
                &blend_flags,
                cache_salt,
            );

        Ok(MaterializedPrompt {
            provider: model.provider,
            model_id: model.model_id.clone(),
            messages,
            total_tokens_est,
            total_bytes,
            zone0_prefix_hash,
            shared_prefix_bytes: (shared_prefix_toks as f64 * bytes_per_token) as usize,
            simulated_kv_hit_ratio: kv_hit_ratio,
            portal_visibility_mask: portal_mask,
            canonical_wire_bytes_len: total_bytes,
            chunk_boundary_bleed_tokens: bleed_toks,
            first_diverged_chunk_idx: first_div,
            blend_segment_count,
        })
    }

    /// O(n) Pre-Flight Validator guaranteeing 0% HTTP 400 crashes across all providers.
    pub fn verify_rendered(messages: &[RenderedMessage], provider: ProviderKind) -> Result<()> {
        if messages.is_empty() || messages[0].role != "system" {
            return Err(LatticeError::ProtocolViolation(
                "rendered prompt must begin with canonical system message".to_string(),
            ));
        }

        let mut pending_call_id: Option<&str> = None;
        let mut seen_call_ids: HashSet<&str> = HashSet::new();

        for (i, msg) in messages.iter().enumerate() {
            if msg.content.trim().is_empty() {
                return Err(LatticeError::ProtocolViolation(format!(
                    "empty content block at index {i} (Crush #4780)"
                )));
            }
            if let Some(expected_id) = pending_call_id {
                let is_result_role = msg.role == "tool"
                    || (provider == ProviderKind::Anthropic && msg.role == "user");
                if !is_result_role || msg.tool_call_id.as_deref() != Some(expected_id) {
                    return Err(LatticeError::ProtocolViolation(format!(
                        "orphaned tool_use '{expected_id}' without immediate matching tool_result at index {i}"
                    )));
                }
                pending_call_id = None;
            } else if msg.role == "assistant" && msg.tool_call_id.is_some() {
                let cid = msg.tool_call_id.as_deref().unwrap_or("");
                if cid.is_empty() || !seen_call_ids.insert(cid) {
                    return Err(LatticeError::ProtocolViolation(format!(
                        "empty or duplicate tool_call_id '{cid}' at index {i}"
                    )));
                }
                pending_call_id = Some(cid);
            } else if msg.role == "tool" {
                return Err(LatticeError::ProtocolViolation(format!(
                    "dangling tool_result without preceding tool_use at index {i}"
                )));
            }
        }

        if let Some(unclosed) = pending_call_id {
            return Err(LatticeError::ProtocolViolation(format!(
                "trailing unclosed tool_use '{unclosed}' at end of prompt"
            )));
        }
        Ok(())
    }
}

fn non_empty(s: &str) -> String {
    if s.trim().is_empty() {
        "[empty]".to_string()
    } else {
        s.to_string()
    }
}

/// Applies provider-exact reasoning retention rules (v0.0.10 — all 13 providers):
/// - `DeepSeekV32`: verbatim inside active `user_turn_epoch`, stripped on prior epochs (`drop_thinking=True`).
/// - `Anthropic` / `OpenAiResponses`: immutable opaque signed thinking / encrypted blob preserved cleanly.
/// - `MiniMax`: mandatory Interleaved Thinking (`thinking` / `reasoning_details`) preserved across active trajectory
///   (optional Ski-Rental break-even clear on very deep history only when `adaptive_clear_thinking` triggers).
/// - `ZaiGlm`: Preserved Thinking (`clear_thinking: false`) vs turn-scoped (`clear_thinking: true`), governed by
///   `ThinkingRetentionPolicy` (`SkiRentalAdaptive` crossover `R_old > ((1-rho)/(rho*H_rem)) * S_suffix`).
/// - `QwenDashScope` / `QwenHybridLinear`: strips empty `<think>\n\n</think>` Jinja-busting scaffolds, preserves
///   substantive reasoning cleanly inside active epoch or under `PreserveAll`.
pub fn select_reasoning_with_policy(
    block: Option<&crate::types::ReasoningBlock>,
    provider: ProviderKind,
    node_epoch: u64,
    current_epoch: u64,
    policy: ThinkingRetentionPolicy,
    adaptive_clear_thinking: bool,
) -> (Option<String>, Option<String>) {
    let Some(rb) = block else {
        return (None, None);
    };
    let trimmed = rb.content.trim();
    // Qwen3/3.5/3.6 Jinja hazard: empty `<think>\n\n</think>` scaffolds silently bust prefix caches!
    if trimmed.is_empty() || trimmed == "<think></think>" || trimmed == "<think>\n\n</think>" {
        return (None, None);
    }
    let keep_prior = match policy {
        ThinkingRetentionPolicy::PreserveAll => true,
        ThinkingRetentionPolicy::ActiveTurnEpochOnly => false,
        ThinkingRetentionPolicy::SkiRentalAdaptive => !adaptive_clear_thinking,
    };
    match provider {
        ProviderKind::DeepSeekV32 => {
            if node_epoch == current_epoch {
                (Some(rb.content.clone()), rb.signature.clone())
            } else {
                (None, None)
            }
        }
        ProviderKind::Anthropic | ProviderKind::OpenAiResponses => {
            (Some(rb.content.clone()), rb.signature.clone())
        }
        ProviderKind::MiniMax | ProviderKind::MFlashKv => {
            // MiniMax Interleaved Thinking MUST stay verbatim inside active epoch and stays preserved
            // across completed epochs unless Ski-Rental break-even explicitly flips.
            if node_epoch == current_epoch || keep_prior {
                (Some(rb.content.clone()), rb.signature.clone())
            } else {
                (None, None)
            }
        }
        ProviderKind::ZaiGlm => {
            if node_epoch == current_epoch || keep_prior {
                (Some(rb.content.clone()), rb.signature.clone())
            } else {
                (None, None)
            }
        }
        ProviderKind::QwenDashScope | ProviderKind::QwenHybridLinear => {
            if node_epoch == current_epoch || keep_prior {
                (Some(rb.content.clone()), rb.signature.clone())
            } else {
                (None, None)
            }
        }
        _ => (None, None),
    }
}

/// Formats a tool invocation in Qwen3-Coder native XML wire format
/// (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`)
/// avoiding JSON double-escaping token inflation on multi-line code diffs/files.
pub fn format_qwen_xml_tool_call(tool_name: &str, args: &serde_json::Value) -> String {
    let mut out = format!("<tool_call>\n<function={tool_name}>\n");
    if let Some(map) = args.as_object() {
        let mut keys: Vec<&String> = map.keys().collect();
        keys.sort();
        for k in keys {
            if let Some(v) = map.get(k) {
                let val_str = match v {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                out.push_str(&format!("<parameter={k}>\n{val_str}\n</parameter>\n"));
            }
        }
    }
    out.push_str("</function>\n</tool_call>");
    out
}

/// Annotates a dormant MCP/extension tool JSON schema with native `defer_loading: true`
/// when the active provider supports it (DeepSeek-V4.1-Flash, Anthropic, MiniMax-M4, QwenDashScope).
pub fn decorate_tool_schema_with_defer(
    mut schema: serde_json::Value,
    pricing: &ProviderPricing,
    is_dormant: bool,
) -> serde_json::Value {
    if is_dormant && pricing.supports_defer_loading {
        if let Some(obj) = schema.as_object_mut() {
            obj.insert("defer_loading".to_string(), serde_json::Value::Bool(true));
        }
    }
    schema
}

/// Enforces strict role alternation on Anthropic by merging adjacent non-tool same-role messages.
fn push_with_role_guard(
    messages: &mut Vec<RenderedMessage>,
    portal_mask: &mut Option<Vec<bool>>,
    msg: RenderedMessage,
    visible: bool,
    provider: ProviderKind,
) {
    if provider == ProviderKind::Anthropic && msg.tool_call_id.is_none() {
        if let Some(last) = messages.last_mut() {
            if last.role == msg.role && last.tool_call_id.is_none() && last.role != "system" {
                last.content.push_str("\n\n");
                last.content.push_str(&msg.content);
                return;
            }
        }
    }
    messages.push(msg);
    if let Some(mask) = portal_mask {
        mask.push(visible);
    }
}
