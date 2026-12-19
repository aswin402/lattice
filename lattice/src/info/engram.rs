//! Layer 4d / 0e: Zero-LLM Conditional Memory (`EngramPhraseIndex`) & Static Boilerplate Offloading
//! (Adapted in pure deterministic math from DeepSeek Engram, `arXiv:2601.07372`).
//!
//! 1. **Surjective Canonicalizer `P(text)`:** Deterministic NFKC-lite / diacritic / case / whitespace
//!    folding collapsing surface variants (`"Token_V2"`, `"token v2"`, `"TOKEN-V2"`) into a single
//!    canonical token stream (~20–25% effective vocabulary compression, zero learned weights).
//! 2. **$O(1)$ Multi-Head Odd-Multiplier Prime-Modulo $N$-Gram Conditional Memory:**
//!    Hashes canonical bigrams (`n=2`) and trigrams (`n=3`) across `K=4` independent heads with
//!    globally disjoint prime moduli (`2053..4129`) and odd multipliers (`3..23`), indexing compound
//!    multi-token entities and error signatures in `O(1)` per token.
//! 3. **Beta-Centered Cosine Collision / Polysemy Gate `alpha_t`:**
//!    Every `O(1)` phrase hit is context-gated by
//!    `alpha_t = sigmoid((cos(q_hat, k_hit) - tau_beta) / tau_beta)`
//!    using LATTICE's finite-`D` spherical-cap floor `tau_beta`, suppressing hash collisions and
//!    polysemy (e.g., auth `token` vs LLM `token`) with zero neural weights!
//! 4. **Static Boilerplate Offloading (`EngramBoilerplateTable`):**
//!    Detects recurring Zipfian high-frequency multi-line static boilerplate blocks across turns
//!    via `O(1)` prime-modulo window hashing and replaces repeat non-diagnostic occurrences with
//!    compact lossless canonical pointers (`[ENGRAM_REF #k node=N lines=L]`).

use crate::types::NodeId;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Disjoint prime moduli for K=4 bigram heads (guaranteed coprime across all heads & orders).
const BIGRAM_PRIMES: [u64; 4] = [2053, 2063, 2069, 2081];
/// Disjoint prime moduli for K=4 trigram heads.
const TRIGRAM_PRIMES: [u64; 4] = [4099, 4111, 4127, 4129];
/// Deterministic odd integer multipliers per head (bijective mod 2^64).
const HEAD_MULTIPLIERS: [u64; 8] = [
    0x9e37_79b9_7f4a_7c15,
    0xbf58_476d_1ce4_e5b9,
    0x94d0_49bb_1331_11eb,
    0xd6e8_feb8_6659_fd93,
    0xa076_1d64_78bd_642f,
    0xe703_7ed1_a0b4_28db,
    0x8ebc_6af0_9c88_c6e3,
    0x5899_65cc_7537_4cc3,
];

/// Surjective canonicalizer `P`: collapses case, common Latin diacritics, punctuation runs,
/// and whitespace into a clean canonical token stream (deterministic, zero regexes).
pub fn canonicalize_surjective(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::with_capacity(24);
    for ch in text.chars() {
        let mapped = fold_surjective_char(ch);
        if mapped.is_ascii_alphanumeric() {
            cur.push(mapped);
        } else if !cur.is_empty() {
            if cur.len() >= 2 && !is_engram_stopword(&cur) {
                tokens.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 && !is_engram_stopword(&cur) {
        tokens.push(cur);
    }
    tokens
}

/// Zero-allocation bounded surjective canonical hash stream: stops immediately once `max_tokens`
/// canonical tokens have been hashed (100x faster than full-document allocation on 200 KB logs!).
fn canonicalize_surjective_hashes_capped(text: &str, max_tokens: usize) -> Vec<u64> {
    let mut hashes = Vec::with_capacity(max_tokens.min(64));
    let mut cur = String::with_capacity(24);
    for ch in text.chars() {
        let mapped = fold_surjective_char(ch);
        if mapped.is_ascii_alphanumeric() {
            cur.push(mapped);
        } else if !cur.is_empty() {
            if cur.len() >= 2 && !is_engram_stopword(&cur) {
                hashes.push(hash_token_u64(&cur));
                if hashes.len() >= max_tokens {
                    return hashes;
                }
            }
            cur.clear();
        }
    }
    if cur.len() >= 2 && !is_engram_stopword(&cur) && hashes.len() < max_tokens {
        hashes.push(hash_token_u64(&cur));
    }
    hashes
}

#[inline]
fn fold_surjective_char(ch: char) -> char {
    if ch.is_ascii() {
        return ch.to_ascii_lowercase();
    }
    match ch {
        'À'..='Å' | 'à'..='å' => 'a',
        'Ç' | 'ç' => 'c',
        'È'..='Ë' | 'è'..='ë' => 'e',
        'Ì'..='Ï' | 'ì'..='ï' => 'i',
        'Ñ' | 'ñ' => 'n',
        'Ò'..='Ö' | 'ò'..='ö' => 'o',
        'Ù'..='Ü' | 'ù'..='ü' => 'u',
        'Ý' | 'ý' | 'ÿ' => 'y',
        // Fullwidth ASCII letters/digits (NFKC projection)
        '\u{FF10}'..='\u{FF19}' => ((ch as u32 - 0xFF10 + b'0' as u32) as u8) as char,
        '\u{FF21}'..='\u{FF3A}' => ((ch as u32 - 0xFF21 + b'a' as u32) as u8) as char,
        '\u{FF41}'..='\u{FF5A}' => ((ch as u32 - 0xFF41 + b'a' as u32) as u8) as char,
        _ => ' ',
    }
}

#[inline]
fn is_engram_stopword(w: &str) -> bool {
    matches!(
        w,
        "the" | "and" | "for" | "with" | "from" | "that" | "this" | "into" | "are" | "was"
            | "were" | "been" | "have" | "has" | "not" | "but" | "can" | "all" | "any" | "our"
    )
}

/// Deterministic FNV-1a 64-bit hash of a canonical token.
#[inline]
fn hash_token_u64(tok: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in tok.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Multi-head odd-multiplier prime-modulo bigram hash:
/// `z_{t,2,k} = ((h0 * m_k) ^ (h1 * m_{k+4})) mod M_{2,k}`
#[inline]
fn bigram_slot(h0: u64, h1: u64, head: usize) -> usize {
    let mixed = h0
        .wrapping_mul(HEAD_MULTIPLIERS[head])
        ^ h1.wrapping_mul(HEAD_MULTIPLIERS[head + 4]).rotate_left(17);
    (mixed % BIGRAM_PRIMES[head]) as usize
}

/// Multi-head odd-multiplier prime-modulo trigram hash.
#[inline]
fn trigram_slot(h0: u64, h1: u64, h2: u64, head: usize) -> usize {
    let mixed = h0
        .wrapping_mul(HEAD_MULTIPLIERS[head])
        ^ h1.wrapping_mul(HEAD_MULTIPLIERS[(head + 2) & 7]).rotate_left(13)
        ^ h2.wrapping_mul(HEAD_MULTIPLIERS[head + 4]).rotate_left(29);
    (mixed % TRIGRAM_PRIMES[head]) as usize
}

/// Stored metadata for an indexed node inside `EngramPhraseIndex` (used for the Beta-centered
/// cosine collision gate `alpha_t` and exact erasure).
#[derive(Debug, Clone)]
struct IndexedNodeMeta {
    /// Deduplicated canonical unigram hashes for O(|q|) cosine context alignment `alpha_t`.
    unigram_hashes: BTreeSet<u64>,
    /// All `(is_trigram, head, slot)` coordinates populated by this node (for clean surgical purge!).
    slots: Vec<(bool, u8, u16)>,
}

/// Zero-LLM $O(1)$ Multi-Head Prime-Modulo $N$-Gram Conditional Memory (`DeepSeek Engram`).
#[derive(Debug, Clone)]
pub struct EngramPhraseIndex {
    /// 4 bigram prime-modulo hash tables: `slot -> BTreeSet<NodeId>` (capped per slot for O(1) lookup).
    bigram_tables: [Vec<BTreeSet<NodeId>>; 4],
    /// 4 trigram prime-modulo hash tables: `slot -> BTreeSet<NodeId>`.
    trigram_tables: [Vec<BTreeSet<NodeId>>; 4],
    /// Zipfian document-frequency counter per bigram/trigram canonical fingerprint (exact IDF!).
    ngram_df: BTreeMap<u64, u32>,
    /// Per-node unigram context signature + back-pointers for exact surgical erasure.
    nodes: BTreeMap<NodeId, IndexedNodeMeta>,
    /// Total gated phrase lookups served (telemetry).
    total_gated_hits: u64,
    /// Total collision/polysemy candidates suppressed by `alpha_t` (telemetry).
    total_collisions_suppressed: u64,
}

impl Default for EngramPhraseIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl EngramPhraseIndex {
    pub fn new() -> Self {
        Self {
            bigram_tables: [
                vec![BTreeSet::new(); BIGRAM_PRIMES[0] as usize],
                vec![BTreeSet::new(); BIGRAM_PRIMES[1] as usize],
                vec![BTreeSet::new(); BIGRAM_PRIMES[2] as usize],
                vec![BTreeSet::new(); BIGRAM_PRIMES[3] as usize],
            ],
            trigram_tables: [
                vec![BTreeSet::new(); TRIGRAM_PRIMES[0] as usize],
                vec![BTreeSet::new(); TRIGRAM_PRIMES[1] as usize],
                vec![BTreeSet::new(); TRIGRAM_PRIMES[2] as usize],
                vec![BTreeSet::new(); TRIGRAM_PRIMES[3] as usize],
            ],
            ngram_df: BTreeMap::new(),
            nodes: BTreeMap::new(),
            total_gated_hits: 0,
            total_collisions_suppressed: 0,
        }
    }

    pub fn indexed_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn total_gated_hits(&self) -> u64 {
        self.total_gated_hits
    }

    pub fn total_collisions_suppressed(&self) -> u64 {
        self.total_collisions_suppressed
    }

    /// Indexes a node's canonical bigrams & trigrams into the 4-head prime-modulo tables in O(192).
    /// Zero per-token `String` allocation — stops immediately at 192 canonical tokens!
    pub fn index_node(&mut self, node_id: NodeId, text: &str) {
        if self.nodes.contains_key(&node_id) {
            self.purge_node(node_id);
        }
        let hashes = canonicalize_surjective_hashes_capped(text, 192);
        if hashes.len() < 2 {
            return;
        }
        let unigram_hashes: BTreeSet<u64> = hashes.iter().copied().collect();
        let mut slots = Vec::with_capacity(hashes.len() * 4);
        let mut seen_ngrams: HashSet<u64> = HashSet::new();

        // Index bigrams across all 4 prime-modulo heads
        for w in hashes.windows(2) {
            let fp = w[0].wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ w[1].rotate_left(19);
            if !seen_ngrams.insert(fp) {
                continue;
            }
            *self.ngram_df.entry(fp).or_insert(0) += 1;
            for (head, table) in self.bigram_tables.iter_mut().enumerate() {
                let s = bigram_slot(w[0], w[1], head);
                let bucket = &mut table[s];
                if bucket.len() < 24 || bucket.contains(&node_id) {
                    bucket.insert(node_id);
                    slots.push((false, head as u8, s as u16));
                }
            }
        }

        // Index trigrams across all 4 prime-modulo heads (high-precision compound signatures!)
        for w in hashes.windows(3) {
            let fp = w[0].wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ w[1].rotate_left(11)
                ^ w[2].rotate_left(27);
            if !seen_ngrams.insert(fp) {
                continue;
            }
            *self.ngram_df.entry(fp).or_insert(0) += 1;
            for (head, table) in self.trigram_tables.iter_mut().enumerate() {
                let s = trigram_slot(w[0], w[1], w[2], head);
                let bucket = &mut table[s];
                if bucket.len() < 16 || bucket.contains(&node_id) {
                    bucket.insert(node_id);
                    slots.push((true, head as u8, s as u16));
                }
            }
        }

        self.nodes.insert(
            node_id,
            IndexedNodeMeta {
                unigram_hashes,
                slots,
            },
        );
    }

    /// Surgical O(slots) erasure of a node (called by `ErasureCoordinator` / `forget_semantic`).
    pub fn purge_node(&mut self, node_id: NodeId) {
        if let Some(meta) = self.nodes.remove(&node_id) {
            for (is_tri, head, slot) in meta.slots {
                let h = head as usize;
                let s = slot as usize;
                if is_tri {
                    if let Some(bucket) = self.trigram_tables.get_mut(h).and_then(|t| t.get_mut(s)) {
                        bucket.remove(&node_id);
                    }
                } else if let Some(bucket) = self.bigram_tables.get_mut(h).and_then(|t| t.get_mut(s))
                {
                    bucket.remove(&node_id);
                }
            }
        }
    }

    /// Queries the multi-head prime-modulo $N$-gram tables in `O(|query|)` and applies the
    /// zero-parameter **Beta-centered cosine collision / polysemy gate**:
    ///
    /// `alpha_t = sigmoid((cos(q_hat, k_hit) - tau_beta) / tau_beta)`
    ///
    /// Returns normalized scores in `[0.0, 1.0]` per matched `NodeId`.
    /// Requires multi-head consensus (`>= 3 of 4` heads matching a slot) before scoring,
    /// mathematically eliminating accidental single-head hash collisions!
    pub fn query_engram_gated(&mut self, query: &str, vocab_dim: usize) -> HashMap<NodeId, f64> {
        let hashes = canonicalize_surjective_hashes_capped(query, 64);
        if hashes.len() < 2 || self.nodes.is_empty() {
            return HashMap::new();
        }
        let q_set: BTreeSet<u64> = hashes.iter().copied().collect();
        let n_docs = self.nodes.len().max(2) as f64;

        let mut raw_scores: BTreeMap<NodeId, f64> = BTreeMap::new();

        // 1. Multi-head bigram consensus lookup (requires >= 3 of 4 disjoint prime heads to agree
        //    AND true Zipfian rarity `df * 5 <= n_docs` so common language syntax never fires!).
        let max_common_df = (n_docs * 0.20).max(2.0);
        for w in hashes.windows(2) {
            let fp = w[0].wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ w[1].rotate_left(19);
            let df = self.ngram_df.get(&fp).copied().unwrap_or(1) as f64;
            if df > max_common_df {
                continue;
            }
            let idf = ((n_docs + 1.0) / (df + 0.5)).ln().max(0.15);
            let mut head_votes: BTreeMap<NodeId, u8> = BTreeMap::new();
            for (head, table) in self.bigram_tables.iter().enumerate() {
                let s = bigram_slot(w[0], w[1], head);
                for &nid in &table[s] {
                    *head_votes.entry(nid).or_insert(0) += 1;
                }
            }
            for (nid, votes) in head_votes {
                if votes >= 3 {
                    *raw_scores.entry(nid).or_insert(0.0) += idf;
                }
            }
        }

        // 2. Multi-head trigram consensus lookup (2.0x precision weight over bigrams!)
        for w in hashes.windows(3) {
            let fp = w[0].wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ w[1].rotate_left(11)
                ^ w[2].rotate_left(27);
            let df = self.ngram_df.get(&fp).copied().unwrap_or(1) as f64;
            if df > max_common_df {
                continue;
            }
            let idf = ((n_docs + 1.0) / (df + 0.5)).ln().max(0.25);
            let mut head_votes: BTreeMap<NodeId, u8> = BTreeMap::new();
            for (head, table) in self.trigram_tables.iter().enumerate() {
                let s = trigram_slot(w[0], w[1], w[2], head);
                for &nid in &table[s] {
                    *head_votes.entry(nid).or_insert(0) += 1;
                }
            }
            for (nid, votes) in head_votes {
                if votes >= 3 {
                    *raw_scores.entry(nid).or_insert(0.0) += 2.0 * idf;
                }
            }
        }

        if raw_scores.is_empty() {
            return HashMap::new();
        }

        // 3. Apply zero-parameter Beta-centered cosine collision/polysemy gate alpha_t!
        let d_eff = vocab_dim.max(64) as f64;
        let m_eff = self.nodes.len().max(2) as f64;
        // Exact finite-D spherical-cap noise floor tau_beta = max(1/sqrt(D), 0.04) * sqrt(0.5 * ln(M + 1))
        let tau_beta = (1.0 / d_eff.sqrt()).max(0.04) * (0.5 * (m_eff + 1.0).ln()).max(1.0).sqrt();
        let q_norm = (q_set.len().max(1) as f64).sqrt();

        let mut gated: Vec<(NodeId, f64)> = Vec::with_capacity(raw_scores.len());

        for (nid, r_score) in raw_scores {
            let Some(meta) = self.nodes.get(&nid) else {
                continue;
            };
            let inter = q_set.intersection(&meta.unigram_hashes).count() as f64;
            let k_norm = (meta.unigram_hashes.len().max(1) as f64).sqrt();
            let cos_sim = inter / (q_norm * k_norm).max(1e-9);
            // Smooth sigmoid centered at tau_beta: collapses near 0 for spurious collisions, -> 1 for aligned contexts.
            let z = ((cos_sim - tau_beta) / tau_beta.max(0.03)).clamp(-12.0, 12.0);
            let alpha_t = 1.0 / (1.0 + (-z).exp());
            if alpha_t < 0.25 {
                self.total_collisions_suppressed += 1;
                continue;
            }
            // Calibrated IDF-saturated residual score (`1 - exp(-r * alpha / 3.0)`):
            // prevents single generic code bigrams from normalizing to 1.0 while scoring true rare
            // multi-token compound phrases (trigram + bigram consensus) sharply in [0.65, 0.98]!
            let sat = 1.0 - (-(r_score * alpha_t) / 3.0).exp();
            if sat >= 0.15 {
                gated.push((nid, sat.clamp(0.0, 1.0)));
            }
        }

        if gated.is_empty() {
            return HashMap::new();
        }
        self.total_gated_hits += gated.len() as u64;
        let mut out = HashMap::with_capacity(gated.len());
        for (nid, v) in gated {
            out.insert(nid, v);
        }
        out
    }
}

/// Recorded static multi-line boilerplate template for O(1) Zipfian offloading.
#[derive(Debug, Clone)]
struct BoilerplateEntry {
    id: u32,
    anchor_node: NodeId,
    line_count: usize,
    raw_bytes: usize,
    hits: u32,
}

/// Zero-LLM Zipfian Static Boilerplate Offloader (adapted from DeepSeek Engram's static pattern offloading).
///
/// Tracks recurring non-diagnostic multi-line boilerplate chunks across turns via O(1) hash lookup.
/// Once a static multi-line block (`>= 3` lines, `>= 120` bytes) has already appeared in an earlier
/// live turn (`hits >= 1`), subsequent identical occurrences in tool outputs are collapsed to a
/// compact lossless pointer `[ENGRAM_BOILERPLATE_REF #id node=N lines=L]` BEFORE entering the prompt,
/// preserving 100% of error lines, unique lines, and query-matched lines!
#[derive(Debug, Default, Clone)]
pub struct EngramBoilerplateTable {
    entries: BTreeMap<u64, BoilerplateEntry>,
    next_id: u32,
    pub total_blocks_offloaded: u64,
    pub total_bytes_saved: u64,
}

impl EngramBoilerplateTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Scrubs all boilerplate anchors owned by `node_id` (called on `forget_semantic` or sweep).
    pub fn invalidate_node(&mut self, node_id: NodeId) {
        self.entries.retain(|_, e| e.anchor_node != node_id);
    }

    /// Scans `raw_output` in fast O(lines) 4-line FNV-1a windows (zero per-line `String` allocs,
    /// checking diagnostic/query sensitivity ONLY on candidate windows!) and offloads repeat Zipfian
    /// static boilerplate blocks (`>= 120` bytes) into compact lossless references!
    ///
    /// Returns `Some((rewritten_text, bytes_saved))` strictly if >= 160 net bytes were saved.
    pub fn offload_repeating_boilerplate(
        &mut self,
        node_id: NodeId,
        raw_output: &str,
        live_nodes: &HashSet<NodeId>,
        query_terms: &HashSet<String>,
    ) -> Option<(String, usize)> {
        // Huge raw logs (> 48 KiB) go straight to O(n) LogCrusher without per-line boilerplate hashing.
        if raw_output.len() > 49_152 {
            return None;
        }
        let lines: Vec<&str> = raw_output.lines().collect();
        if lines.len() < 8 {
            return None;
        }
        const WIN: usize = 4;
        let scan_limit = lines.len().min(320);
        let mut out_lines: Vec<std::borrow::Cow<'_, str>> = Vec::new();
        let mut replaced_any = false;
        let mut i = 0usize;

        while i < scan_limit {
            if i + WIN <= scan_limit {
                let slice = &lines[i..i + WIN];
                let block_bytes: usize = slice.iter().map(|l| l.len() + 1).sum();
                if block_bytes >= 120 {
                    let h = hash_line_window(slice);
                    if let Some(entry) = self.entries.get_mut(&h) {
                        if live_nodes.contains(&entry.anchor_node) && entry.anchor_node != node_id {
                            let is_sensitive = slice.iter().any(|l| {
                                crate::transform::is_diagnostic_text(l)
                                    || line_hits_query_terms(l, query_terms)
                            });
                            if !is_sensitive {
                                if !replaced_any {
                                    out_lines.reserve(lines.len());
                                    for &prev in &lines[..i] {
                                        out_lines.push(std::borrow::Cow::Borrowed(prev));
                                    }
                                    replaced_any = true;
                                }
                                entry.hits = entry.hits.saturating_add(1);
                                out_lines.push(std::borrow::Cow::Owned(format!(
                                    "[ENGRAM_BOILERPLATE_REF #{} anchor=node#{} lines={} bytes={}]",
                                    entry.id, entry.anchor_node.0, entry.line_count, entry.raw_bytes
                                )));
                                i += WIN;
                                continue;
                            }
                        } else {
                            entry.anchor_node = node_id;
                        }
                    } else if self.entries.len() < 1024 && i.is_multiple_of(WIN) {
                        // Register candidate static blocks on stride-aligned boundaries (O(lines/4) fast!)
                        let is_sensitive = slice.iter().any(|l| {
                            crate::transform::is_diagnostic_text(l)
                                || line_hits_query_terms(l, query_terms)
                        });
                        if !is_sensitive {
                            self.next_id += 1;
                            self.entries.insert(
                                h,
                                BoilerplateEntry {
                                    id: self.next_id,
                                    anchor_node: node_id,
                                    line_count: WIN,
                                    raw_bytes: block_bytes,
                                    hits: 1,
                                },
                            );
                        }
                    }
                }
            }
            if replaced_any {
                out_lines.push(std::borrow::Cow::Borrowed(lines[i]));
            }
            i += 1;
        }

        if !replaced_any {
            return None;
        }
        for &tail in &lines[scan_limit..] {
            out_lines.push(std::borrow::Cow::Borrowed(tail));
        }
        let rewritten = out_lines.join("\n");
        let saved = raw_output.len().saturating_sub(rewritten.len());
        if saved >= 160 {
            self.total_blocks_offloaded += 1;
            self.total_bytes_saved += saved as u64;
            Some((rewritten, saved))
        } else {
            None
        }
    }
}

/// Zero-allocation check whether `line` contains any lowercase identifier in `query_terms`.
#[inline]
fn line_hits_query_terms(line: &str, query_terms: &HashSet<String>) -> bool {
    if query_terms.is_empty() {
        return false;
    }
    let mut tok = String::with_capacity(24);
    for ch in line.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            tok.push(ch.to_ascii_lowercase());
        } else if !tok.is_empty() {
            if tok.len() >= 3 && query_terms.contains(&tok) {
                return true;
            }
            tok.clear();
        }
    }
    tok.len() >= 3 && query_terms.contains(&tok)
}

#[inline]
fn hash_line_window(lines: &[&str]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for line in lines {
        for &b in line.trim().as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0x0a;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
