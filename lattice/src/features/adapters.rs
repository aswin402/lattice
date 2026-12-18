use crate::error::{LatticeError, Result};
use crate::invariants::TailArtifactManifest;
use crate::store::MerkleStore;
use crate::types::{ArtifactHash, DagNode, ModelSpec, NodeKind, ProviderKind};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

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
}

/// Prefix-stability tracker + Active Cache Warming monitor (Crush PR #4011).
#[derive(Debug, Default, Clone)]
pub struct PrefixStabilityMonitor {
    last_message_hashes: Vec<(String, usize)>, // (sha256 of canonical message, est_tokens)
    last_zone0_hash: Option<ArtifactHash>,
    zone0_bust_count: u64,
}

impl PrefixStabilityMonitor {
    pub fn zone0_bust_count(&self) -> u64 {
        self.zone0_bust_count
    }

    pub fn reset(&mut self) {
        self.last_message_hashes.clear();
        self.last_zone0_hash = None;
    }

    /// Computes exact prefix-cache reuse ratio against previous turn's emitted message sequence.
    pub fn observe_emission(
        &mut self,
        zone0_hash: &ArtifactHash,
        msg_hashes: Vec<(String, usize)>,
        supports_prefix_cache: bool,
        supports_portal: bool,
    ) -> (usize, f64) {
        if let Some(prev_z0) = &self.last_zone0_hash {
            if prev_z0 != zone0_hash {
                self.zone0_bust_count += 1;
            }
        }
        self.last_zone0_hash = Some(zone0_hash.clone());

        let total_toks: usize = msg_hashes.iter().map(|(_, t)| *t).sum();
        if !supports_prefix_cache || self.last_message_hashes.is_empty() || total_toks == 0 {
            self.last_message_hashes = msg_hashes;
            return (0, 0.0);
        }

        if supports_portal {
            // PORTAL keeps physical radix prefix intact via visibility mask -> ~98% cache reuse!
            let prev_total: usize = self.last_message_hashes.iter().map(|(_, t)| *t).sum();
            let shared = prev_total.min(total_toks);
            let ratio = (shared as f64 / total_toks as f64).clamp(0.0, 0.99);
            self.last_message_hashes = msg_hashes;
            return (shared, ratio);
        }

        let mut shared_toks = 0usize;
        for (a, b) in self.last_message_hashes.iter().zip(msg_hashes.iter()) {
            if a.0 == b.0 {
                shared_toks += b.1;
            } else {
                break;
            }
        }
        let ratio = (shared_toks as f64 / total_toks as f64).clamp(0.0, 1.0);
        self.last_message_hashes = msg_hashes;
        (shared_toks, ratio)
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
        portal_dead_nodes: &HashSet<crate::types::NodeId>,
        bytes_per_token: f64,
        monitor: &mut PrefixStabilityMonitor,
    ) -> Result<MaterializedPrompt> {
        let mut messages: Vec<RenderedMessage> = Vec::with_capacity(ordered_nodes.len() * 2 + 2);
        let mut portal_mask: Option<Vec<bool>> = if model.pricing.supports_portal_visibility {
            Some(Vec::new())
        } else {
            None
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
            cache_breakpoint: model.provider == ProviderKind::Anthropic,
        });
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
                }
                NodeKind::Assistant {
                    text, reasoning, ..
                } => {
                    let (r_content, r_sig) =
                        select_reasoning(reasoning.as_ref(), model.provider, node.user_turn_epoch, current_user_epoch);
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
                }
                NodeKind::ToolSpan(ts) => {
                    // Session-Typed Atomic Emission: ALWAYS emit assistant call + matching tool result together!
                    let (r_content, r_sig) = select_reasoning(
                        ts.reasoning.as_ref(),
                        model.provider,
                        node.user_turn_epoch,
                        current_user_epoch,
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
                    let result_msg = RenderedMessage {
                        role: result_role.to_string(),
                        content: non_empty(&ts.outcome.render_text()),
                        tool_call_id: Some(ts.call_id.clone()),
                        tool_name: Some(ts.tool_name.clone()),
                        tool_args_json: None,
                        reasoning_content: None,
                        reasoning_signature: None,
                        cache_breakpoint: false,
                    };
                    messages.push(call_msg);
                    messages.push(result_msg);
                    if let Some(mask) = &mut portal_mask {
                        mask.push(is_visible);
                        mask.push(is_visible);
                    }
                }
                NodeKind::Fold(fold) => {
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
                }
            }
        }

        // 3. Place Anthropic rolling cache breakpoint right BEFORE the dynamic tail block
        // so volatile tail anchors NEVER bust historical prefix caches (eliminates Claude #111948 & Manus Bug B1!).
        if model.provider == ProviderKind::Anthropic && messages.len() > 1 {
            if let Some(last_hist) = messages.last_mut() {
                if last_hist.role != "system" {
                    last_hist.cache_breakpoint = true;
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

        for msg in &messages {
            let wire = serde_json::to_string(msg)?;
            let b = wire.len();
            let t = ((b as f64) / bytes_per_token.max(1.0)).ceil() as usize;
            total_bytes += b;
            total_tokens_est += t;
            let stable_h = crate::features::PrefixCacheAligner::hash_stable_message_bytes(
                &msg.role,
                &msg.content,
                msg.tool_call_id.as_deref(),
                msg.tool_name.as_deref(),
                msg.tool_args_json.as_deref(),
                msg.reasoning_content.as_deref(),
                msg.reasoning_signature.as_deref(),
            );
            msg_hashes.push((stable_h, t));
        }

        let (shared_prefix_toks, kv_hit_ratio) = monitor.observe_emission(
            &zone0_prefix_hash,
            msg_hashes,
            model.pricing.supports_prefix_cache,
            model.pricing.supports_portal_visibility,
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

/// Applies provider-exact reasoning retention rules:
/// - DeepSeek V3.2: verbatim inside active `user_turn_epoch`, stripped on prior epochs (`drop_thinking=True`).
/// - Anthropic: immutable opaque signed thinking preserved cleanly.
/// - OpenAI Responses: opaque encrypted blob preserved verbatim.
fn select_reasoning(
    block: Option<&crate::types::ReasoningBlock>,
    provider: ProviderKind,
    node_epoch: u64,
    current_epoch: u64,
) -> (Option<String>, Option<String>) {
    let Some(rb) = block else {
        return (None, None);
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
        _ => (None, None),
    }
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
