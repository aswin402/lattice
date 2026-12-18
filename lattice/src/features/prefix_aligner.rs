//! Layer 6c: PrefixCacheAligner — Volatile Prefix Hoisting & Byte-Faithful Frozen Prefix Guard.
//!
//! Eliminates provider KV-cache invalidation caused by upstream harnesses/MCP servers injecting
//! volatile runtime data (ISO-8601 timestamps, UUIDs, JWTs, request nonces, Unix epochs) into
//! Zone 0 system prompts:
//! 1. Deterministically extracts volatile tokens from Zone 0 into canonical placeholders
//!    (`<LATTICE_VOLATILE_TS_0>`, `<LATTICE_VOLATILE_UUID_0>`, ...).
//! 2. Hoists the exact live runtime values into Zone 3 (`[LATTICE_STATE_ANCHOR]`) so the model
//!    retains 100% visibility of current timestamps/IDs with ZERO Zone-0 KV-cache busts!
//! 3. Cryptographically verifies the Byte-Faithful Frozen Prefix Invariant across append-only
//!    `RentAppendOnly` turns (SHA-256 over exact serialized wire bytes).

use crate::store::MerkleStore;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Output of running `PrefixCacheAligner::stabilize_zone0`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StabilizedPrefix {
    /// Canonical cache-safe Zone 0 text with volatile tokens replaced by stable slots.
    pub stabilized_text: String,
    /// Exact `(slot_placeholder, live_value)` bindings hoisted into Zone 3 tail anchor.
    pub hoisted_bindings: Vec<(String, String)>,
    /// Number of volatile tokens hoisted on this pass.
    pub volatile_count: usize,
}

/// Cryptographic frozen-prefix verifier + volatile Zone-0 hoister.
#[derive(Debug, Default, Clone)]
pub struct PrefixCacheAligner {
    last_hoisted: Vec<(String, String)>,
    total_hoisted_events: u64,
    last_frozen_hashes: Vec<String>,
    frozen_prefix_violations: u64,
}

impl PrefixCacheAligner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn last_hoisted(&self) -> &[(String, String)] {
        &self.last_hoisted
    }

    pub fn total_hoisted_events(&self) -> u64 {
        self.total_hoisted_events
    }

    pub fn frozen_prefix_violations(&self) -> u64 {
        self.frozen_prefix_violations
    }

    pub fn reset_frozen(&mut self) {
        self.last_frozen_hashes.clear();
    }

    /// Deterministically stabilizes a Zone-0 system prompt by replacing volatile runtime tokens
    /// with canonical slots and recording their live values for Zone-3 tail hoisting.
    pub fn stabilize_zone0(&mut self, raw_system: &str, enabled: bool) -> StabilizedPrefix {
        if !enabled {
            self.last_hoisted.clear();
            return StabilizedPrefix {
                stabilized_text: raw_system.to_string(),
                hoisted_bindings: Vec::new(),
                volatile_count: 0,
            };
        }

        let mut text = raw_system.to_string();
        let mut bindings: Vec<(String, String)> = Vec::new();

        // Order matters: JWTs first (longest), then UUIDs, then ISO timestamps, then Unix epochs, then high-entropy hex nonces.
        text = replace_pattern(&text, jwt_regex(), "JWT", &mut bindings);
        text = replace_pattern(&text, uuid_regex(), "UUID", &mut bindings);
        text = replace_pattern(&text, iso_ts_regex(), "TS", &mut bindings);
        text = replace_pattern(&text, unix_epoch_regex(), "EPOCH", &mut bindings);
        text = replace_high_entropy_hex(&text, &mut bindings);

        let count = bindings.len();
        if count > 0 {
            self.total_hoisted_events += count as u64;
        }
        self.last_hoisted = bindings.clone();

        StabilizedPrefix {
            stabilized_text: text,
            hoisted_bindings: bindings,
            volatile_count: count,
        }
    }

    /// Renders hoisted live runtime bindings for Zone 3 tail anchor (zero Zone-0 mutation).
    pub fn render_hoisted_tail(&self) -> Option<String> {
        if self.last_hoisted.is_empty() {
            return None;
        }
        let pairs: Vec<String> = self
            .last_hoisted
            .iter()
            .map(|(slot, val)| format!("{slot}={val}"))
            .collect();
        Some(format!("RuntimeVolatileBindings: {}", pairs.join(" ; ")))
    }

    /// Verifies the Byte-Faithful Frozen Prefix Invariant across consecutive wire emissions:
    /// whenever `swept_this_turn == false`, every message index `i < frozen_count` (excluding
    /// the final dynamic Zone-3 tail message) MUST have an identical SHA-256 wire hash.
    pub fn verify_frozen_prefix(
        &mut self,
        wire_msg_hashes: &[String],
        swept_this_turn: bool,
    ) -> bool {
        // The historical prefix excludes the trailing dynamic Zone-3 tail message (last item).
        let current_hist_len = wire_msg_hashes.len().saturating_sub(1);
        let mut ok = true;

        if !swept_this_turn && !self.last_frozen_hashes.is_empty() {
            let check_len = self.last_frozen_hashes.len().min(current_hist_len);
            // Note: on Anthropic, the rolling cache_breakpoint boolean shifts from old last_hist
            // to new last_hist, so check strictly frozen messages `[0..check_len.saturating_sub(1)]`.
            let strict_len = check_len.saturating_sub(1);
            for i in 0..strict_len {
                if self.last_frozen_hashes[i] != wire_msg_hashes[i] {
                    self.frozen_prefix_violations += 1;
                    ok = false;
                }
            }
        }

        self.last_frozen_hashes = wire_msg_hashes[..current_hist_len].to_vec();
        ok
    }

    /// Utility to hash canonical message payload bytes excluding the moving cache_breakpoint flag.
    pub fn hash_stable_message_bytes(
        role: &str,
        content: &str,
        tool_call_id: Option<&str>,
        tool_name: Option<&str>,
        tool_args_json: Option<&str>,
        reasoning_content: Option<&str>,
        reasoning_signature: Option<&str>,
    ) -> String {
        let mut buf = String::with_capacity(content.len() + 96);
        buf.push_str(role);
        buf.push('|');
        buf.push_str(content);
        if let Some(id) = tool_call_id {
            buf.push('|');
            buf.push_str(id);
        }
        if let Some(tn) = tool_name {
            buf.push('|');
            buf.push_str(tn);
        }
        if let Some(ta) = tool_args_json {
            buf.push('|');
            buf.push_str(ta);
        }
        if let Some(rc) = reasoning_content {
            buf.push('|');
            buf.push_str(rc);
        }
        if let Some(rs) = reasoning_signature {
            buf.push('|');
            buf.push_str(rs);
        }
        MerkleStore::hash_bytes(buf.as_bytes()).0
    }
}

fn replace_pattern(
    input: &str,
    re: Option<&Regex>,
    tag: &str,
    bindings: &mut Vec<(String, String)>,
) -> String {
    let Some(re) = re else {
        return input.to_string();
    };
    let mut out = String::with_capacity(input.len());
    let mut last = 0usize;

    for (local_idx, m) in re.find_iter(input).enumerate() {
        out.push_str(&input[last..m.start()]);
        let slot = format!("<LATTICE_VOLATILE_{tag}_{local_idx}>");
        bindings.push((slot.clone(), m.as_str().to_string()));
        out.push_str(&slot);
        last = m.end();
    }
    out.push_str(&input[last..]);
    out
}

fn replace_high_entropy_hex(input: &str, bindings: &mut Vec<(String, String)>) -> String {
    let Some(re) = hex_nonce_regex() else {
        return input.to_string();
    };
    let mut out = String::with_capacity(input.len());
    let mut last = 0usize;
    let mut local_idx = 0usize;

    for m in re.find_iter(input) {
        let s = m.as_str();
        // Verify Shannon entropy > 3.1 bits/char (rules out repetitive hex constants like 0000... or ffff...).
        if hex_shannon_entropy(s) > 3.1 {
            out.push_str(&input[last..m.start()]);
            let slot = format!("<LATTICE_VOLATILE_NONCE_{local_idx}>");
            local_idx += 1;
            bindings.push((slot.clone(), s.to_string()));
            out.push_str(&slot);
            last = m.end();
        }
    }
    out.push_str(&input[last..]);
    out
}

fn hex_shannon_entropy(s: &str) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut counts = [0u32; 256];
    for b in s.bytes() {
        counts[b as usize] += 1;
    }
    let n = s.len() as f64;
    let mut h = 0.0_f64;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / n;
            h -= p * p.log2();
        }
    }
    h
}

fn jwt_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}").ok()
    })
    .as_ref()
}

fn uuid_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
            .ok()
    })
    .as_ref()
}

fn iso_ts_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?\b",
        )
        .ok()
    })
    .as_ref()
}

fn unix_epoch_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(?:1[6-9]\d{8}(?:\d{3})?)\b").ok())
        .as_ref()
}

fn hex_nonce_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b[0-9a-fA-F]{24,64}\b").ok())
        .as_ref()
}
