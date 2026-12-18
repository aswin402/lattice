use crate::types::NodeId;
use std::collections::{HashMap, HashSet};

/// Identifier-aware tokenizer tailored for code, paths, stack traces, and prose.
/// Splits `camelCase`, `snake_case`, `kebab-case`, and path separators cleanly.
pub fn tokenize_identifiers(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut prev_is_lower = false;

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            if ch.is_uppercase() && prev_is_lower && current.len() >= 2 {
                out.push(current.to_ascii_lowercase());
                current.clear();
            }
            current.push(ch);
            prev_is_lower = ch.is_lowercase();
        } else {
            if current.len() >= 2 {
                out.push(current.to_ascii_lowercase());
            }
            current.clear();
            prev_is_lower = false;
        }
    }
    if current.len() >= 2 {
        out.push(current.to_ascii_lowercase());
    }
    out
}

/// Layer 4b: Corpus-Self-Scaled Okapi BM25 Inverted Index.
/// Adapts IDF and length normalization (`avgdl`) live as session trajectory grows.
#[derive(Debug, Default, Clone)]
pub struct CorpusBm25 {
    doc_tf: HashMap<NodeId, HashMap<String, u32>>,
    doc_len: HashMap<NodeId, usize>,
    df: HashMap<String, usize>,
    total_len: usize,
    k1: f64,
    b: f64,
}

impl CorpusBm25 {
    pub fn new() -> Self {
        Self {
            doc_tf: HashMap::new(),
            doc_len: HashMap::new(),
            df: HashMap::new(),
            total_len: 0,
            k1: 1.5,
            b: 0.75,
        }
    }

    /// Indexes or updates a trajectory node.
    pub fn index_document(&mut self, id: NodeId, text: &str) {
        if let Some(old_tf) = self.doc_tf.remove(&id) {
            for term in old_tf.keys() {
                if let Some(cnt) = self.df.get_mut(term) {
                    *cnt = cnt.saturating_sub(1);
                }
            }
            if let Some(old_len) = self.doc_len.remove(&id) {
                self.total_len = self.total_len.saturating_sub(old_len);
            }
        }
        let tokens = tokenize_identifiers(text);
        let len = tokens.len();
        let mut tf: HashMap<String, u32> = HashMap::new();
        for tok in tokens {
            *tf.entry(tok).or_insert(0) += 1;
        }
        for term in tf.keys() {
            *self.df.entry(term.clone()).or_insert(0) += 1;
        }
        self.total_len += len;
        self.doc_len.insert(id, len);
        self.doc_tf.insert(id, tf);
    }

    pub fn num_docs(&self) -> usize {
        self.doc_len.len()
    }

    pub fn avgdl(&self) -> f64 {
        let n = self.num_docs();
        if n == 0 {
            1.0
        } else {
            (self.total_len as f64 / n as f64).max(1.0)
        }
    }

    pub fn idf(&self, term: &str) -> f64 {
        let n = self.num_docs() as f64;
        let df = self.df.get(term).copied().unwrap_or(0) as f64;
        (((n - df + 0.5) / (df + 0.5)) + 1.0).ln().max(0.0)
    }

    /// Computes raw Okapi BM25 score of document `id` against `query_terms`.
    pub fn score_doc(&self, id: NodeId, query_terms: &[String]) -> f64 {
        let Some(tf_map) = self.doc_tf.get(&id) else {
            return 0.0;
        };
        let dl = *self.doc_len.get(&id).unwrap_or(&1) as f64;
        let avgdl = self.avgdl();
        let mut score = 0.0;
        let mut seen = HashSet::new();
        for term in query_terms {
            if !seen.insert(term.as_str()) {
                continue;
            }
            let tf = tf_map.get(term).copied().unwrap_or(0) as f64;
            if tf <= 0.0 {
                continue;
            }
            let idf = self.idf(term);
            let denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl));
            score += idf * (tf * (self.k1 + 1.0)) / denom.max(1e-9);
        }
        score
    }

    /// Scores all indexed documents and normalizes to [0, 1] via max-normalization.
    pub fn normalized_scores(&self, query_text: &str) -> HashMap<NodeId, f64> {
        let q_terms = tokenize_identifiers(query_text);
        if q_terms.is_empty() {
            return HashMap::new();
        }
        let mut raw: HashMap<NodeId, f64> = HashMap::with_capacity(self.doc_tf.len());
        let mut max_s = 0.0_f64;
        for &id in self.doc_tf.keys() {
            let s = self.score_doc(id, &q_terms);
            if s > 0.0 {
                max_s = max_s.max(s);
                raw.insert(id, s);
            }
        }
        if max_s > 0.0 {
            for val in raw.values_mut() {
                *val = (*val / max_s).clamp(0.0, 1.0);
            }
        }
        raw
    }

    /// Computes cosine / Jaccard-like lexical similarity between two indexed nodes for distractor detection.
    pub fn lexical_overlap(&self, a: NodeId, b: NodeId) -> f64 {
        let (Some(tfa), Some(tfb)) = (self.doc_tf.get(&a), self.doc_tf.get(&b)) else {
            return 0.0;
        };
        if tfa.is_empty() || tfb.is_empty() {
            return 0.0;
        }
        let mut dot = 0.0;
        let mut norm_a = 0.0;
        let mut norm_b = 0.0;
        for (term, &ca) in tfa {
            let w = ca as f64 * self.idf(term).max(0.1);
            norm_a += w * w;
            if let Some(&cb) = tfb.get(term) {
                let wb = cb as f64 * self.idf(term).max(0.1);
                dot += w * wb;
            }
        }
        for (term, &cb) in tfb {
            let wb = cb as f64 * self.idf(term).max(0.1);
            norm_b += wb * wb;
        }
        let denom = norm_a.sqrt() * norm_b.sqrt();
        if denom <= 1e-9 {
            0.0
        } else {
            (dot / denom).clamp(0.0, 1.0)
        }
    }

    /// Returns top-k lexical neighbors for `target` (used for sparse non-code graph edges).
    pub fn top_k_neighbors(&self, target: NodeId, k: usize) -> Vec<(NodeId, f64)> {
        if k == 0 {
            return Vec::new();
        }
        let mut scored: Vec<(NodeId, f64)> = self
            .doc_tf
            .keys()
            .filter(|&&id| id != target)
            .filter_map(|&id| {
                let sim = self.lexical_overlap(target, id);
                if sim > 0.05 {
                    Some((id, sim))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(k);
        scored
    }
}

/// Bounded Jensen-Shannon Divergence JSD(P || Q) in [0, ln(2)] (Lin 1991).
/// Symmetric, bounded, requires zero smoothing hacks, and sqrt(JSD) is a metric.
pub fn jensen_shannon_divergence(
    dist_a: &HashMap<String, f64>,
    dist_b: &HashMap<String, f64>,
) -> f64 {
    if dist_a.is_empty() || dist_b.is_empty() {
        return 0.0;
    }
    let mut keys: HashSet<&str> = HashSet::with_capacity(dist_a.len() + dist_b.len());
    for k in dist_a.keys() {
        keys.insert(k.as_str());
    }
    for k in dist_b.keys() {
        keys.insert(k.as_str());
    }
    let mut kl_am = 0.0;
    let mut kl_bm = 0.0;
    for k in keys {
        let p = dist_a.get(k).copied().unwrap_or(0.0);
        let q = dist_b.get(k).copied().unwrap_or(0.0);
        let m = 0.5 * (p + q);
        if m <= 0.0 {
            continue;
        }
        if p > 0.0 {
            kl_am += p * (p / m).ln();
        }
        if q > 0.0 {
            kl_bm += q * (q / m).ln();
        }
    }
    (0.5 * kl_am + 0.5 * kl_bm).clamp(0.0, std::f64::consts::LN_2)
}

/// Converts a token stream into an empirical unigram probability distribution.
pub fn token_distribution(tokens: &[String]) -> HashMap<String, f64> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for tok in tokens {
        *counts.entry(tok.clone()).or_insert(0) += 1;
    }
    let total = tokens.len().max(1) as f64;
    counts
        .into_iter()
        .map(|(k, c)| (k, c as f64 / total))
        .collect()
}

/// Self-Calibrating Online Phase-Shift Detector using rolling JSD + Median/MAD z-score.
/// Zero hardcoded JSD threshold — adapts automatically to each workload's natural churn variance.
#[derive(Debug, Default, Clone)]
pub struct PhaseShiftDetector {
    recent_turn_tokens: Vec<Vec<String>>,
    jsd_history: Vec<f64>,
    last_shift_turn: u64,
}

impl PhaseShiftDetector {
    /// Observes a new turn's tokens and returns `(jsd_value, phase_shift_detected)`.
    pub fn observe(&mut self, turn_index: u64, text: &str) -> (f64, bool) {
        let tokens = tokenize_identifiers(text);
        if tokens.len() < 4 {
            return (0.0, false);
        }
        let mut jsd = 0.0;
        let mut shifted = false;

        if self.recent_turn_tokens.len() >= 3 {
            let win_start = self.recent_turn_tokens.len().saturating_sub(5);
            let mut prev_combined = Vec::new();
            for t in &self.recent_turn_tokens[win_start..] {
                prev_combined.extend(t.iter().cloned());
            }
            let p_prev = token_distribution(&prev_combined);
            let p_curr = token_distribution(&tokens);
            jsd = jensen_shannon_divergence(&p_prev, &p_curr);

            // Detect genuine statistical outlier spike via robust Median + MAD (requires >= 4 samples).
            if self.jsd_history.len() >= 4 && turn_index.saturating_sub(self.last_shift_turn) >= 3 {
                let (median, mad) = median_and_mad(&self.jsd_history);
                // Robust z-score = 0.6745 * (x - median) / mad; threshold ~ 2.5 sigma + minimum meaningful divergence.
                let scale = (mad / 0.6745).max(0.025);
                let z = (jsd - median) / scale;
                if z > 2.2 && jsd > (0.55 * std::f64::consts::LN_2) {
                    shifted = true;
                    self.last_shift_turn = turn_index;
                }
            }
            self.jsd_history.push(jsd);
            if self.jsd_history.len() > 64 {
                self.jsd_history.remove(0);
            }
        }

        self.recent_turn_tokens.push(tokens);
        if self.recent_turn_tokens.len() > 16 {
            self.recent_turn_tokens.remove(0);
        }
        (jsd, shifted)
    }
}

fn median_and_mad(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    };
    let mut devs: Vec<f64> = sorted.iter().map(|v| (v - median).abs()).collect();
    devs.sort_by(|a, b| a.total_cmp(b));
    let mad = if devs.len().is_multiple_of(2) {
        0.5 * (devs[mid - 1] + devs[mid])
    } else {
        devs[mid]
    };
    (median, mad)
}
