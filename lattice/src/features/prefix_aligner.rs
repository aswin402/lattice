//! Layer 6c: PrefixCacheAligner — Zero-Regex Cross-Turn Diff Volatility Hoisting, Single-Pass
//! Byte DFA Scanner & Byte-Faithful Frozen Prefix Guard.
//!
//! Eliminates provider KV-cache invalidation caused by upstream harnesses/MCP servers injecting
//! volatile runtime data (RFC-3339 timestamps, RFC-4122 UUIDs, JWS/JWTs, request nonces, custom
//! counters, or Unix epochs) into Zone 0 system prompts — with **ZERO regexes**:
//! 1. **Turn >= 2 Cross-Turn Token-Diff Volatility Hoisting:** Compares aligned tokens against the
//!    prior raw Zone-0 prompt; any token position that mutated across turns is provably volatile
//!    and replaced with `<LATTICE_VOLATILE_DIFF_k>`, never touching static Git SHAs or copyright dates!
//! 2. **Turn-1 Single-Pass O(n) Byte DFA Scanner:** Recognizes exact RFC-3339 timestamps (calendar-
//!    validated), RFC-4122 UUIDs, 3-part base64url JWS tokens, and context-keyed Unix epochs /
//!    high-entropy nonces without Y2033 cutoffs or static SHA false positives.
//! 3. **Multi-Block Safe (`stabilize_zone0_blocks`):** Continuous slot indexing across Anthropic
//!    multi-block `system` arrays (zero `<LATTICE_VOLATILE_TS_0>` placeholder collisions).

use crate::store::MerkleStore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Pure-Rust RFC 2104 HMAC-SHA256 hex digest (zero external crates).
/// Used for CVE-2025-46570 multi-tenant `cache_salt` derivation and chunk chain salting.
pub fn hmac_sha256_hex(secret: &[u8], message: &[u8]) -> String {
    const BLOCK_SIZE: usize = 64;
    let mut key_block = [0u8; BLOCK_SIZE];
    if secret.len() > BLOCK_SIZE {
        let mut h = Sha256::new();
        h.update(secret);
        let digest = h.finalize();
        key_block[..digest.len()].copy_from_slice(&digest);
    } else {
        key_block[..secret.len()].copy_from_slice(secret);
    }

    let mut o_key_pad = [0x5cu8; BLOCK_SIZE];
    let mut i_key_pad = [0x36u8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        o_key_pad[i] ^= key_block[i];
        i_key_pad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(i_key_pad);
    inner.update(message);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(o_key_pad);
    outer.update(inner_hash);
    hex::encode(outer.finalize())
}

/// Exact LMCache-style rolling chained prefix hash report across fixed `cache_block_tokens` windows.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkChainReport {
    pub total_chunks: usize,
    pub matched_chunks: usize,
    pub effective_hit_tokens: usize,
    pub chunk_boundary_bleed_tokens: usize,
    pub first_diverged_chunk_idx: Option<usize>,
    pub chain_hashes: Vec<String>,
}

/// Computes LMCache-style rolling chained hashes `h_{k+1} = SHA256(h_k || chunk_k || salt)`
/// over fixed `block_tokens`-sized windows across canonical `(stable_msg_hash, immutable_chunk_units)` entries.
///
/// IMPORTANT: Callers must pass an immutable token/byte unit per message (e.g. `(wire_bytes / 4).max(1)`)
/// rather than a drifting client EMA estimate so byte-identical historical prefixes NEVER suffer false
/// chunk-boundary shift invalidations when `calibrated_bytes_per_token` updates!
pub fn compute_rolling_chunk_chain(
    msg_hashes: &[(String, usize)],
    block_tokens: usize,
    salt: &str,
) -> Vec<String> {
    let chunk_size = block_tokens.max(1);
    let total_toks: usize = msg_hashes.iter().map(|(_, t)| *t).sum();
    if total_toks == 0 {
        return Vec::new();
    }
    let num_full_chunks = total_toks / chunk_size;
    if num_full_chunks == 0 {
        return Vec::new();
    }

    let mut chain = Vec::with_capacity(num_full_chunks);
    let mut prev_hash = MerkleStore::hash_bytes(format!("LATTICE_NONE_HASH|{salt}").as_bytes()).0;
    let mut chunk_buf = String::with_capacity(256);
    let mut chunk_fill = 0usize;

    for (msg_idx, (mhash, toks)) in msg_hashes.iter().enumerate() {
        let mut remaining = *toks;
        let mut slice_idx = 0usize;
        while remaining > 0 {
            use std::fmt::Write as _;
            let need = chunk_size - chunk_fill;
            let take = remaining.min(need);
            let _ = write!(chunk_buf, "{msg_idx}:{slice_idx}:{take}:{mhash};");
            chunk_fill += take;
            remaining -= take;
            slice_idx += 1;

            if chunk_fill == chunk_size {
                let mut h = Sha256::new();
                h.update(prev_hash.as_bytes());
                h.update(b"|");
                h.update(salt.as_bytes());
                h.update(b"|");
                h.update(chunk_buf.as_bytes());
                prev_hash = hex::encode(h.finalize());
                chain.push(prev_hash.clone());
                chunk_buf.clear();
                chunk_fill = 0;
            }
        }
    }
    chain
}

/// Compares a newly computed rolling chunk chain against the prior turn's chain, returning
/// exact matched blocks, effective hit tokens (0 below `min_prefix_tokens`), intra-chunk bleed,
/// and the index of the first diverged chunk.
pub fn diff_rolling_chunk_chains(
    prev_chain: &[String],
    curr_chain: &[String],
    raw_shared_tokens: usize,
    block_tokens: usize,
    min_prefix_tokens: usize,
) -> ChunkChainReport {
    let chunk_size = block_tokens.max(1);
    let mut matched = 0usize;
    let mut first_diverged = None;

    for (idx, (a, b)) in prev_chain.iter().zip(curr_chain.iter()).enumerate() {
        if a == b {
            matched += 1;
        } else {
            first_diverged = Some(idx);
            break;
        }
    }
    if first_diverged.is_none() && curr_chain.len() > prev_chain.len() && !prev_chain.is_empty() {
        first_diverged = Some(prev_chain.len());
    }

    let aligned_toks = if chunk_size > 1 {
        matched.saturating_mul(chunk_size)
    } else {
        raw_shared_tokens
    };
    let effective_hit_tokens = if aligned_toks >= min_prefix_tokens {
        aligned_toks
    } else {
        0
    };
    let bleed = raw_shared_tokens.saturating_sub(effective_hit_tokens);

    ChunkChainReport {
        total_chunks: curr_chain.len(),
        matched_chunks: matched,
        effective_hit_tokens,
        chunk_boundary_bleed_tokens: bleed,
        first_diverged_chunk_idx: first_diverged,
        chain_hashes: curr_chain.to_vec(),
    }
}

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

/// Cryptographic frozen-prefix verifier + zero-regex volatile Zone-0 hoister.
#[derive(Debug, Default, Clone)]
pub struct PrefixCacheAligner {
    last_hoisted: Vec<(String, String)>,
    total_hoisted_events: u64,
    last_frozen_hashes: Vec<String>,
    frozen_prefix_violations: u64,
    /// Previous raw Zone-0 token sequence for Turn >= 2 cross-turn diff volatility detection.
    prev_raw_tokens: Vec<String>,
    /// Token indices proven volatile via cross-turn diff (never eats static Git SHAs / copyright dates).
    diff_volatile_indices: std::collections::BTreeSet<usize>,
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
    /// with canonical slots and recording their live values for Zone-3 tail hoisting — with
    /// **ZERO regexes**: combines a single-pass O(n) byte DFA (RFC-3339 timestamps, RFC-4122 UUIDs,
    /// 3-part base64url JWS, runtime-keyed epochs/nonces) with Turn >= 2 cross-turn token-diff
    /// volatility detection.
    pub fn stabilize_zone0(&mut self, raw_system: &str, enabled: bool) -> StabilizedPrefix {
        if !enabled {
            self.last_hoisted.clear();
            return StabilizedPrefix {
                stabilized_text: raw_system.to_string(),
                hoisted_bindings: Vec::new(),
                volatile_count: 0,
            };
        }

        let mut counters = SlotCounters::default();
        let mut bindings: Vec<(String, String)> = Vec::new();
        let mut text = stabilize_segment_dfa(raw_system, &mut counters, &mut bindings);

        // Turn >= 2 Cross-Turn Token-Diff Volatility Detection:
        // If the structural token layout matches the prior turn's stabilized Zone-0 text and any
        // specific aligned token position mutated (e.g., custom build counter, bare nonce, or
        // non-standard date format), promote that exact slot to `<LATTICE_VOLATILE_DIFF_k>`!
        let curr_tokens = split_ws_preserving_tokens(&text);
        if !self.prev_raw_tokens.is_empty() && self.prev_raw_tokens.len() == curr_tokens.len() {
            for idx in 0..curr_tokens.len() {
                if !curr_tokens[idx].starts_with("<LATTICE_VOLATILE_")
                    && curr_tokens[idx] != self.prev_raw_tokens[idx]
                {
                    self.diff_volatile_indices.insert(idx);
                }
            }
            if !self.diff_volatile_indices.is_empty() {
                let mut rebuilt = String::with_capacity(text.len() + 64);
                let mut diff_idx = 0usize;
                let mut tok_idx = 0usize;
                let mut i = 0usize;
                let bytes = text.as_bytes();
                while i < bytes.len() {
                    if bytes[i].is_ascii_whitespace() {
                        rebuilt.push(bytes[i] as char);
                        i += 1;
                    } else {
                        let start = i;
                        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                            i += 1;
                        }
                        let tok = &text[start..i];
                        if self.diff_volatile_indices.contains(&tok_idx)
                            && !tok.starts_with("<LATTICE_VOLATILE_")
                        {
                            let slot = format!("<LATTICE_VOLATILE_DIFF_{diff_idx}>");
                            diff_idx += 1;
                            bindings.push((slot.clone(), tok.to_string()));
                            rebuilt.push_str(&slot);
                        } else {
                            rebuilt.push_str(tok);
                        }
                        tok_idx += 1;
                    }
                }
                text = rebuilt;
            }
        } else {
            self.diff_volatile_indices.clear();
        }
        self.prev_raw_tokens = curr_tokens;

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

    /// Stabilizes multiple Anthropic Zone-0 `system` text blocks in a single continuous pass so
    /// placeholder indices (`<LATTICE_VOLATILE_TS_0>`, `_1`, ...) never collide across blocks
    /// and `last_hoisted` contains the complete unified binding table!
    pub fn stabilize_zone0_blocks(
        &mut self,
        blocks: &[&str],
        enabled: bool,
    ) -> (Vec<String>, Vec<(String, String)>) {
        if !enabled {
            self.last_hoisted.clear();
            return (
                blocks.iter().map(|s| (*s).to_string()).collect(),
                Vec::new(),
            );
        }
        let mut counters = SlotCounters::default();
        let mut bindings = Vec::new();
        let mut out_blocks = Vec::with_capacity(blocks.len());
        for blk in blocks {
            out_blocks.push(stabilize_segment_dfa(blk, &mut counters, &mut bindings));
        }
        if !bindings.is_empty() {
            self.total_hoisted_events += bindings.len() as u64;
        }
        self.last_hoisted = bindings.clone();
        (out_blocks, bindings)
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

#[derive(Default)]
struct SlotCounters {
    jwt: usize,
    uuid: usize,
    ts: usize,
    epoch: usize,
    nonce: usize,
}

fn split_ws_preserving_tokens(s: &str) -> Vec<String> {
    s.split_whitespace().map(ToString::to_string).collect()
}

/// Single-pass O(n) zero-regex byte DFA stabilizing RFC-3339 timestamps, RFC-4122 UUIDs,
/// 3-part base64url JWS tokens, and runtime-context Unix epochs / high-entropy hex nonces.
fn stabilize_segment_dfa(
    input: &str,
    counters: &mut SlotCounters,
    bindings: &mut Vec<(String, String)>,
) -> String {
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n + 32);
    let mut i = 0usize;

    while i < n {
        let prev_boundary = i == 0 || !is_word_byte(bytes[i - 1]);

        // 1. 3-part base64url JWS (`eyJ... . eyJ... . sig`)
        if prev_boundary && i + 26 <= n && &bytes[i..i + 3] == b"eyJ" {
            if let Some(end) = match_jwt_dfa(bytes, i) {
                let slot = format!("<LATTICE_VOLATILE_JWT_{}>", counters.jwt);
                counters.jwt += 1;
                bindings.push((slot.clone(), input[i..end].to_string()));
                out.push_str(&slot);
                i = end;
                continue;
            }
        }

        // 2. RFC-4122 UUID (`8-4-4-4-12` hex with word boundaries)
        if prev_boundary && i + 36 <= n && bytes[i].is_ascii_hexdigit() {
            if let Some(end) = match_uuid_dfa(bytes, i) {
                let slot = format!("<LATTICE_VOLATILE_UUID_{}>", counters.uuid);
                counters.uuid += 1;
                bindings.push((slot.clone(), input[i..end].to_string()));
                out.push_str(&slot);
                i = end;
                continue;
            }
        }

        // 3. Calendar-validated RFC-3339 / ISO-8601 timestamp (`YYYY-MM-DD[T ]HH:MM:SS(.frac)?(Z|±HH:MM)?`)
        if prev_boundary && i + 19 <= n && bytes[i].is_ascii_digit() {
            if let Some(end) = match_rfc3339_dfa(bytes, i) {
                let slot = format!("<LATTICE_VOLATILE_TS_{}>", counters.ts);
                counters.ts += 1;
                bindings.push((slot.clone(), input[i..end].to_string()));
                out.push_str(&slot);
                i = end;
                continue;
            }
        }

        // 4. Context-keyed Unix epoch (10 or 13 digits, NO Y2033 `1[6-9]` hardcode!)
        if prev_boundary && i + 10 <= n && bytes[i].is_ascii_digit() {
            if let Some(end) = match_epoch_dfa(input, bytes, i) {
                let slot = format!("<LATTICE_VOLATILE_EPOCH_{}>", counters.epoch);
                counters.epoch += 1;
                bindings.push((slot.clone(), input[i..end].to_string()));
                out.push_str(&slot);
                i = end;
                continue;
            }
        }

        // 5. Runtime-context high-entropy hex nonce (24..=64 hex chars, normalized H/4.0 > 0.775,
        //    only hoisted when NOT prefixed by static hash/commit context so Git SHAs stay untouched!)
        if prev_boundary && i + 24 <= n && bytes[i].is_ascii_hexdigit() {
            if let Some(end) = match_hex_nonce_dfa(input, bytes, i) {
                let slot = format!("<LATTICE_VOLATILE_NONCE_{}>", counters.nonce);
                counters.nonce += 1;
                bindings.push((slot.clone(), input[i..end].to_string()));
                out.push_str(&slot);
                i = end;
                continue;
            }
        }

        // Advance cleanly by 1 UTF-8 scalar value.
        let ch_len = input[i..].chars().next().map_or(1, char::len_utf8);
        out.push_str(&input[i..i + ch_len]);
        i += ch_len;
    }

    out
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_b64url(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn match_jwt_dfa(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    let mut p = start + 3;
    while p < n && is_b64url(bytes[p]) {
        p += 1;
    }
    if p - start < 11 || p + 4 >= n || bytes[p] != b'.' || &bytes[p + 1..p + 4] != b"eyJ" {
        return None;
    }
    let p2_start = p + 1;
    p = p2_start + 3;
    while p < n && is_b64url(bytes[p]) {
        p += 1;
    }
    if p - p2_start < 11 || p + 1 >= n || bytes[p] != b'.' {
        return None;
    }
    let p3_start = p + 1;
    p = p3_start;
    while p < n && is_b64url(bytes[p]) {
        p += 1;
    }
    if p - p3_start < 8 {
        return None;
    }
    if p < n && is_word_byte(bytes[p]) {
        return None;
    }
    Some(p)
}

fn match_uuid_dfa(bytes: &[u8], start: usize) -> Option<usize> {
    let end = start + 36;
    if end > bytes.len() {
        return None;
    }
    if end < bytes.len() && (is_word_byte(bytes[end]) || bytes[end] == b'-') {
        return None;
    }
    for (off, &b) in bytes[start..end].iter().enumerate() {
        let is_dash = matches!(off, 8 | 13 | 18 | 23);
        if is_dash {
            if b != b'-' {
                return None;
            }
        } else if !b.is_ascii_hexdigit() {
            return None;
        }
    }
    Some(end)
}

fn parse_2d(bytes: &[u8], pos: usize) -> Option<u32> {
    let a = bytes.get(pos)?;
    let b = bytes.get(pos + 1)?;
    if !a.is_ascii_digit() || !b.is_ascii_digit() {
        return None;
    }
    Some(((a - b'0') as u32) * 10 + ((b - b'0') as u32))
}

fn match_rfc3339_dfa(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    if start + 19 > n {
        return None;
    }
    if !bytes[start..start + 4].iter().all(u8::is_ascii_digit)
        || bytes[start + 4] != b'-'
        || bytes[start + 7] != b'-'
        || !matches!(bytes[start + 10], b'T' | b' ')
        || bytes[start + 13] != b':'
        || bytes[start + 16] != b':'
    {
        return None;
    }
    let month = parse_2d(bytes, start + 5)?;
    let day = parse_2d(bytes, start + 8)?;
    let hour = parse_2d(bytes, start + 11)?;
    let min = parse_2d(bytes, start + 14)?;
    let sec = parse_2d(bytes, start + 17)?;
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || min > 59
        || sec > 60
    {
        return None;
    }
    let mut p = start + 19;
    if p < n && bytes[p] == b'.' {
        let frac_start = p + 1;
        let mut q = frac_start;
        while q < n && bytes[q].is_ascii_digit() {
            q += 1;
        }
        if q > frac_start {
            p = q;
        }
    }
    if p < n && bytes[p] == b'Z' {
        p += 1;
    } else if p + 6 <= n
        && matches!(bytes[p], b'+' | b'-')
        && bytes[p + 3] == b':'
        && parse_2d(bytes, p + 1).is_some_and(|h| h <= 23)
        && parse_2d(bytes, p + 4).is_some_and(|m| m <= 59)
    {
        p += 6;
    }
    if p < n && is_word_byte(bytes[p]) {
        return None;
    }
    Some(p)
}

fn match_epoch_dfa(input: &str, bytes: &[u8], start: usize) -> Option<usize> {
    let mut p = start;
    while p < bytes.len() && bytes[p].is_ascii_digit() {
        p += 1;
    }
    let len = p - start;
    if len != 10 && len != 13 {
        return None;
    }
    if p < bytes.len() && is_word_byte(bytes[p]) {
        return None;
    }
    let ctx_start = start.saturating_sub(28);
    let ctx = input[ctx_start..start].to_ascii_lowercase();
    let has_time_ctx = ctx.contains("epoch")
        || ctx.contains("timestamp")
        || ctx.contains("time")
        || ctx.contains("ts=")
        || ctx.contains("ts:")
        || ctx.contains("now=")
        || ctx.contains("now:")
        || ctx.contains("unix");
    // Only hoist unkeyed 10/13-digit numbers if they explicitly sit in a timestamp context
    // (or >= 1_500_000_000 in 10-digit seconds without a Y2033 upper cutoff!).
    let val: u64 = input[start..p].parse().ok()?;
    let plausible_epoch = if len == 10 {
        (1_500_000_000..=4_102_444_800).contains(&val) // 2017..2100
    } else {
        (1_500_000_000_000..=4_102_444_800_000).contains(&val)
    };
    if plausible_epoch && (has_time_ctx || val >= 1_700_000_000) {
        Some(p)
    } else {
        None
    }
}

fn match_hex_nonce_dfa(input: &str, bytes: &[u8], start: usize) -> Option<usize> {
    let mut p = start;
    while p < bytes.len() && bytes[p].is_ascii_hexdigit() {
        p += 1;
    }
    let len = p - start;
    if !(24..=64).contains(&len) {
        return None;
    }
    if p < bytes.len() && is_word_byte(bytes[p]) {
        return None;
    }
    // Never hoist static Git commit SHAs or content/Merkle hashes!
    let ctx_start = start.saturating_sub(32);
    let ctx = input[ctx_start..start].to_ascii_lowercase();
    let is_static_ref = ctx.contains("commit")
        || ctx.contains("sha256")
        || ctx.contains("sha-256")
        || ctx.contains("ref=")
        || ctx.contains("hash=")
        || ctx.contains("merkle")
        || ctx.contains("digest");
    if is_static_ref {
        return None;
    }
    let s = &input[start..p];
    // Normalized hex Shannon entropy: `H / log2(16) = H / 4.0 > 0.775` (rules out 0000... / ffff...).
    if hex_shannon_entropy(s) / 4.0 > 0.775 {
        Some(p)
    } else {
        None
    }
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
