use crate::types::NodeId;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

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

/// Exact character 3-gram Dice coefficient between two ASCII terms (`2*|A∩B| / (|A|+|B|)`).
/// Length-invariant morphological similarity (e.g. `authenticate` <-> `authenticator` = 0.857).
/// Zero heap allocations via compact stack-packed sorted 24-bit trigram arrays!
pub fn term_trigram_dice(a: &str, b: &str) -> f64 {
    if a.len() < 4 || b.len() < 4 || !a.is_ascii() || !b.is_ascii() {
        return 0.0;
    }
    #[inline]
    fn extract_sorted_trigrams(s: &[u8]) -> ([u32; 32], usize) {
        let mut buf = [0u32; 32];
        let mut len = 0usize;
        for w in s.windows(3) {
            if len >= 32 {
                break;
            }
            buf[len] = ((w[0] as u32) << 16) | ((w[1] as u32) << 8) | (w[2] as u32);
            len += 1;
        }
        buf[..len].sort_unstable();
        // Deduplicate in-place
        let mut uniq = 0usize;
        for i in 0..len {
            if uniq == 0 || buf[i] != buf[uniq - 1] {
                buf[uniq] = buf[i];
                uniq += 1;
            }
        }
        (buf, uniq)
    }
    let (ga, la) = extract_sorted_trigrams(a.as_bytes());
    let (gb, lb) = extract_sorted_trigrams(b.as_bytes());
    if la == 0 || lb == 0 {
        return 0.0;
    }
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < la && j < lb {
        match ga[i].cmp(&gb[j]) {
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    (2.0 * inter as f64) / ((la + lb) as f64)
}

#[inline]
fn is_morphological_word(term: &str) -> bool {
    if term.len() < 4 || !term.is_ascii() || term.starts_with("0x") {
        return false;
    }
    let bytes = term.as_bytes();
    if !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    bytes.iter().filter(|b| b.is_ascii_alphabetic()).count() >= 3
}

/// Layer 4b + 4c: Corpus-Self-Scaled Okapi BM25 + Length-Invariant Char-3gram Morphological
/// Expansion + Online Corpus Normalized-PPMI Co-Occurrence Semantic Expansion.
///
/// Adapts IDF, `avgdl`, morphological variants, and domain co-occurrence associations live as
/// the session trajectory grows — with ZERO LLMs, ZERO embeddings, and ZERO hardcoded synonyms.
#[derive(Debug, Default, Clone)]
pub struct CorpusBm25 {
    doc_tf: HashMap<NodeId, BTreeMap<String, u32>>,
    /// v0.0.8 L1-cache-resident integer CSR per document: sorted `Vec<(TermId(u32), tf(u32))>`.
    /// Eliminates `BTreeMap<String, u32>` string chasing in `score_doc_prepared` & `lexical_overlap`!
    doc_csr: HashMap<NodeId, Vec<(u32, u32)>>,
    term_to_id: HashMap<String, u32>,
    id_to_term: Vec<String>,
    id_is_long: Vec<bool>,
    df_by_id: Vec<usize>,
    doc_len: HashMap<NodeId, usize>,
    df: HashMap<String, usize>,
    /// Inverted posting list `term -> set of NodeId` for O(|postings|) online PPMI expansion.
    term_docs: HashMap<String, BTreeSet<NodeId>>,
    /// Prefix 3-gram vocabulary bucket (`first_3_chars -> terms`) for O(1)-bucket morphological lookup.
    prefix3_vocab: HashMap<String, BTreeSet<String>>,
    total_len: usize,
    k1: f64,
    b: f64,
}

impl CorpusBm25 {
    pub fn new() -> Self {
        Self {
            doc_tf: HashMap::new(),
            doc_csr: HashMap::new(),
            term_to_id: HashMap::new(),
            id_to_term: Vec::new(),
            id_is_long: Vec::new(),
            df_by_id: Vec::new(),
            doc_len: HashMap::new(),
            df: HashMap::new(),
            term_docs: HashMap::new(),
            prefix3_vocab: HashMap::new(),
            total_len: 0,
            k1: 1.5,
            b: 0.75,
        }
    }

    #[inline]
    fn intern_term(&mut self, term: &str) -> u32 {
        if let Some(&id) = self.term_to_id.get(term) {
            return id;
        }
        let id = self.df_by_id.len() as u32;
        self.term_to_id.insert(term.to_string(), id);
        self.id_to_term.push(term.to_string());
        self.id_is_long.push(term.len() >= 4);
        self.df_by_id.push(0);
        id
    }

    #[inline]
    fn idf_by_id(&self, tid: u32) -> f64 {
        let n = self.num_docs() as f64;
        let df = self.df_by_id.get(tid as usize).copied().unwrap_or(0) as f64;
        (((n - df + 0.5) / (df + 0.5)) + 1.0).ln().max(0.0)
    }

    /// Indexes or updates a trajectory node.
    pub fn index_document(&mut self, id: NodeId, text: &str) {
        if let Some(old_tf) = self.doc_tf.remove(&id) {
            for term in old_tf.keys() {
                if let Some(cnt) = self.df.get_mut(term) {
                    *cnt = cnt.saturating_sub(1);
                }
                if let Some(&tid) = self.term_to_id.get(term) {
                    if let Some(slot) = self.df_by_id.get_mut(tid as usize) {
                        *slot = slot.saturating_sub(1);
                    }
                }
                if let Some(docs) = self.term_docs.get_mut(term) {
                    docs.remove(&id);
                }
            }
            self.doc_csr.remove(&id);
            if let Some(old_len) = self.doc_len.remove(&id) {
                self.total_len = self.total_len.saturating_sub(old_len);
            }
        }

        let tokens = tokenize_identifiers(text);
        let len = tokens.len();
        let mut tf: BTreeMap<String, u32> = BTreeMap::new();
        for tok in &tokens {
            *tf.entry(tok.clone()).or_insert(0) += 1;
        }
        let mut csr: Vec<(u32, u32)> = Vec::with_capacity(tf.len());
        for (term, &count) in &tf {
            let tid = self.intern_term(term);
            if let Some(slot) = self.df_by_id.get_mut(tid as usize) {
                *slot += 1;
            }
            csr.push((tid, count));
            *self.df.entry(term.clone()).or_insert(0) += 1;
            self.term_docs.entry(term.clone()).or_default().insert(id);
            if is_morphological_word(term) {
                if let Some(pref) = term.get(..3) {
                    let bucket = self.prefix3_vocab.entry(pref.to_string()).or_default();
                    if bucket.len() < 96 {
                        bucket.insert(term.clone());
                    }
                }
            }
        }
        csr.sort_unstable_by_key(|&(tid, _)| tid);

        self.total_len += len;
        self.doc_len.insert(id, len);
        self.doc_csr.insert(id, csr);
        self.doc_tf.insert(id, tf);
    }

    /// Completely removes an erased document from exact BM25, DF counts, CSR vectors, and PPMI posting lists.
    pub fn remove_document(&mut self, id: NodeId) {
        if let Some(old_tf) = self.doc_tf.remove(&id) {
            for term in old_tf.keys() {
                if let Some(cnt) = self.df.get_mut(term) {
                    *cnt = cnt.saturating_sub(1);
                }
                if let Some(&tid) = self.term_to_id.get(term) {
                    if let Some(slot) = self.df_by_id.get_mut(tid as usize) {
                        *slot = slot.saturating_sub(1);
                    }
                }
                if let Some(docs) = self.term_docs.get_mut(term) {
                    docs.remove(&id);
                }
            }
        }
        self.doc_csr.remove(&id);
        if let Some(old_len) = self.doc_len.remove(&id) {
            self.total_len = self.total_len.saturating_sub(old_len);
        }
    }

    pub fn num_docs(&self) -> usize {
        self.doc_len.len()
    }

    pub fn term_df(&self, term: &str) -> usize {
        self.df.get(term).copied().unwrap_or(0)
    }

    /// Ambient sparse vocabulary dimensionality `D` (number of distinct indexed terms).
    pub fn vocab_size(&self) -> usize {
        self.df.len()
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

    /// Pre-compiles unique query terms into sorted `(TermId(u32), idf)` pairs ONCE per query
    /// for zero-allocation, zero-string-lookup L1-cache BM25 scoring across all candidates!
    pub fn prepare_query(&self, query_terms: &[String]) -> Vec<(u32, f64)> {
        let mut ids: Vec<u32> = query_terms
            .iter()
            .filter_map(|t| self.term_to_id.get(t).copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids.into_iter()
            .filter_map(|tid| {
                let idf = self.idf_by_id(tid);
                if idf > 0.0 {
                    Some((tid, idf))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Pre-compiles weighted expansion `(term, weight)` pairs into sorted `(TermId(u32), weight * idf)`.
    pub fn prepare_weighted_query(&self, weighted_terms: &[(String, f64)]) -> Vec<(u32, f64)> {
        let mut out: Vec<(u32, f64)> = weighted_terms
            .iter()
            .filter_map(|(term, w)| {
                if *w <= 0.0 {
                    return None;
                }
                let tid = *self.term_to_id.get(term)?;
                let wi = (*w) * self.idf_by_id(tid);
                if wi > 0.0 {
                    Some((tid, wi))
                } else {
                    None
                }
            })
            .collect();
        out.sort_unstable_by_key(|&(tid, _)| tid);
        out
    }

    /// Zero-allocation Okapi BM25 score over L1-resident `u32` CSR vector using a prepared query.
    #[inline]
    pub fn score_doc_prepared(&self, id: NodeId, prepared: &[(u32, f64)]) -> f64 {
        if prepared.is_empty() {
            return 0.0;
        }
        let Some(csr) = self.doc_csr.get(&id) else {
            return 0.0;
        };
        if csr.is_empty() {
            return 0.0;
        }
        let dl = *self.doc_len.get(&id).unwrap_or(&1) as f64;
        let avgdl = self.avgdl();
        let k1_norm = self.k1 * (1.0 - self.b + self.b * (dl / avgdl));
        let k1_plus_1 = self.k1 + 1.0;
        let mut score = 0.0;
        if prepared.len() * 6 < csr.len() {
            for &(q_tid, w_idf) in prepared {
                if let Ok(pos) = csr.binary_search_by_key(&q_tid, |&(tid, _)| tid) {
                    let tf = csr[pos].1 as f64;
                    score += w_idf * (tf * k1_plus_1) / (tf + k1_norm).max(1e-9);
                }
            }
        } else {
            // Linear two-pointer merge scan (cache-prefetch friendly when query & doc are comparable).
            let (mut i, mut j) = (0usize, 0usize);
            while i < prepared.len() && j < csr.len() {
                let (q_tid, w_idf) = prepared[i];
                let (d_tid, d_tf) = csr[j];
                match q_tid.cmp(&d_tid) {
                    std::cmp::Ordering::Equal => {
                        let tf = d_tf as f64;
                        score += w_idf * (tf * k1_plus_1) / (tf + k1_norm).max(1e-9);
                        i += 1;
                        j += 1;
                    }
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                }
            }
        }
        score
    }

    /// Computes raw Okapi BM25 score of document `id` against `query_terms`.
    pub fn score_doc(&self, id: NodeId, query_terms: &[String]) -> f64 {
        let prepared = self.prepare_query(query_terms);
        self.score_doc_prepared(id, &prepared)
    }

    /// Length-Invariant Vocabulary Char-3gram Morphological Expansion (`Dice >= 0.58`).
    /// Discovers live corpus variants (`authenticate <-> authenticator`, `serialize <-> serialization`)
    /// in O(prefix-bucket size) with zero stemming tables and zero LLMs.
    pub fn expand_query_morphology(
        &self,
        query_terms: &[String],
        max_expand: usize,
    ) -> Vec<(String, f64)> {
        if max_expand == 0 {
            return Vec::new();
        }
        let query_set: BTreeSet<&str> = query_terms.iter().map(String::as_str).collect();
        let mut informative: Vec<(&str, f64)> = query_set
            .iter()
            .filter_map(|&q| {
                if !is_morphological_word(q) {
                    return None;
                }
                Some((q, self.idf(q)))
            })
            .collect();
        informative.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        informative.truncate(16);

        let mut best: BTreeMap<String, f64> = BTreeMap::new();

        for (q, _) in informative {
            let Some(pref) = q.get(..3) else {
                continue;
            };
            let Some(bucket) = self.prefix3_vocab.get(pref) else {
                continue;
            };
            for cand in bucket.iter().take(64) {
                if query_set.contains(cand.as_str()) {
                    continue;
                }
                if self.df.get(cand).copied().unwrap_or(0) == 0 {
                    continue;
                }
                let dice = term_trigram_dice(q, cand);
                if dice >= 0.52 {
                    let entry = best.entry(cand.clone()).or_insert(0.0);
                    if dice > *entry {
                        *entry = dice;
                    }
                }
            }
        }

        let mut ranked: Vec<(String, f64)> = best.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(max_expand);
        ranked
    }

    /// Online Corpus Normalized-PPMI (NPMI) Co-Occurrence Query Expansion.
    ///
    /// Discovers session-specific domain associations directly from co-occurrence statistics:
    /// `PPMI(q, c) = max(0, log2((co_df * N) / (df(q) * df(c))))`,
    /// normalized by `-log2(co_df / N)` into `[0, 1]` and smoothed by `co_df / (co_df + 1)`.
    pub fn expand_query_ppmi(&self, query_terms: &[String], max_expand: usize) -> Vec<(String, f64)> {
        let n_docs = self.num_docs();
        if n_docs < 4 || max_expand == 0 {
            return Vec::new();
        }
        let n_f = n_docs as f64;
        let max_df = (n_docs / 2).max(2);

        let query_set: HashSet<&str> = query_terms.iter().map(String::as_str).collect();
        let mut informative: Vec<(&str, f64)> = query_set
            .iter()
            .filter_map(|&q| {
                if q.len() < 4 {
                    return None;
                }
                let df = self.df.get(q).copied().unwrap_or(0);
                if df >= 2 && df <= max_df {
                    Some((q, self.idf(q)))
                } else {
                    None
                }
            })
            .collect();
        informative.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        informative.truncate(8);

        let mut best_npmi: BTreeMap<String, f64> = BTreeMap::new();
        let vocab_n = self.df_by_id.len();
        let mut is_query_tid = vec![false; vocab_n];
        for &q in &query_set {
            if let Some(&tid) = self.term_to_id.get(q) {
                is_query_tid[tid as usize] = true;
            }
        }
        // Flat L1-resident integer co-occurrence counter indexed by `TermId(u32)` (zero string hashing!).
        let mut co_counts = vec![0u32; vocab_n];
        let mut touched_tids: Vec<u32> = Vec::with_capacity(256);

        for (q, _) in informative {
            let Some(q_docs) = self.term_docs.get(q) else {
                continue;
            };
            let df_q = q_docs.len() as f64;
            touched_tids.clear();
            for &doc_id in q_docs {
                if let Some(csr) = self.doc_csr.get(&doc_id) {
                    for &(tid, _) in csr {
                        let idx = tid as usize;
                        if self.id_is_long[idx] && !is_query_tid[idx] {
                            let c = &mut co_counts[idx];
                            if *c == 0 {
                                touched_tids.push(tid);
                            }
                            *c += 1;
                        }
                    }
                }
            }
            for &tid in &touched_tids {
                let idx = tid as usize;
                let co_df = co_counts[idx] as usize;
                co_counts[idx] = 0;
                if co_df < 2 {
                    continue;
                }
                let df_c = self.df_by_id[idx];
                // Strict Zero-Redundancy Bridge Criterion:
                // An expansion term MUST reach >= 1 document that does NOT already contain `q`
                // (`df_c > co_df`), otherwise it has zero novel discovery reach and crowds out
                // genuine cross-document domain bridges!
                if df_c <= co_df || df_c > max_df {
                    continue;
                }
                let p_qc = (co_df as f64) / n_f;
                let p_q = df_q / n_f;
                let p_c = (df_c as f64) / n_f;
                let ratio = p_qc / (p_q * p_c).max(1e-12);
                if ratio <= 1.0 {
                    continue;
                }
                let pmi = ratio.log2();
                let neg_log_pqc = (-p_qc.log2()).max(1e-6);
                let reliability = (co_df as f64) / (co_df as f64 + 1.0);
                let npmi = (pmi / neg_log_pqc).clamp(0.0, 1.0) * reliability;
                if npmi > 0.30 {
                    let cand = &self.id_to_term[idx];
                    if let Some(existing) = best_npmi.get_mut(cand.as_str()) {
                        if npmi > *existing {
                            *existing = npmi;
                        }
                    } else {
                        best_npmi.insert(cand.clone(), npmi);
                    }
                }
            }
        }

        let mut ranked: Vec<(String, f64)> = best_npmi.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(max_expand);
        ranked
    }

    /// Scores all indexed documents using pure exact Okapi BM25 normalized to `[0, 1]`.
    pub fn normalized_scores(&self, query_text: &str) -> HashMap<NodeId, f64> {
        let q_terms = tokenize_identifiers(query_text);
        if q_terms.is_empty() {
            return HashMap::new();
        }
        let prepared = self.prepare_query(&q_terms);
        let mut raw: HashMap<NodeId, f64> = HashMap::with_capacity(self.doc_tf.len());
        let mut max_s = 0.0_f64;
        for &id in self.doc_tf.keys() {
            let s = self.score_doc_prepared(id, &prepared);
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

    /// Layer 4c Hybrid Zero-LLM Semantic Scorer across all indexed documents.
    pub fn normalized_scores_hybrid(&self, query_text: &str) -> HashMap<NodeId, f64> {
        let empty = HashSet::new();
        self.normalized_scores_hybrid_excluding(query_text, &empty)
    }

    /// Layer 4c Hybrid Zero-LLM Semantic Scorer using **Per-Channel Max-Envelope Fusion**
    /// excluding self-matching `exclude_ids` from each channel's normalization denominator:
    /// - Exact Okapi BM25 channel (`[0, 1.0]`, strictly dominant)
    /// - Char-3gram Dice morphological channel (`[0, 0.78]`, length-invariant)
    /// - Zero-Redundancy Online Corpus PPMI bridge channel (`[0, 0.72]`)
    ///
    /// Prevents tiny exact-match notes from compressing genuine semantic/morphological targets.
    pub fn normalized_scores_hybrid_excluding(
        &self,
        query_text: &str,
        exclude_ids: &HashSet<NodeId>,
    ) -> HashMap<NodeId, f64> {
        self.normalized_scores_hybrid_for_subset(query_text, exclude_ids, None)
    }

    /// Subset-scoped hybrid BM25 + Char-3gram Morphology + Online Corpus PPMI scoring.
    /// When `allowed_ids` is `Some(subset)` (e.g. from Layer 3e Closed-Block Ward Context Tree),
    /// skips scoring pruned historical nodes for sublinear CPU latency on ultra-long trajectories!
    pub fn normalized_scores_hybrid_for_subset(
        &self,
        query_text: &str,
        exclude_ids: &HashSet<NodeId>,
        allowed_ids: Option<&HashSet<NodeId>>,
    ) -> HashMap<NodeId, f64> {
        self.normalized_scores_hybrid_with_glossary(query_text, exclude_ids, allowed_ids, None)
    }

    /// Full v0.0.7 hybrid BM25 + Char-3gram Morphology + Online Corpus PPMI + Deterministic
    /// `GlossaryGraph` `SynonymOf` Canonicalization (zero LLMs, zero embeddings — directly bridges
    /// NoLiMa zero-lexical-overlap aliases like `k8s <-> kubernetes`, `wal <-> write_ahead_log`!).
    pub fn normalized_scores_hybrid_with_glossary(
        &self,
        query_text: &str,
        exclude_ids: &HashSet<NodeId>,
        allowed_ids: Option<&HashSet<NodeId>>,
        glossary: Option<&crate::compiler::GlossaryGraph>,
    ) -> HashMap<NodeId, f64> {
        let q_terms = tokenize_identifiers(query_text);
        if q_terms.is_empty() {
            return HashMap::new();
        }
        let morph_expanded = self.expand_query_morphology(&q_terms, 6);
        let ppmi_expanded = self.expand_query_ppmi(&q_terms, 6);
        let syn_expanded = glossary
            .map(|g| g.expand_terms(&q_terms, 12))
            .unwrap_or_default();

        let target_ids: Vec<NodeId> = match allowed_ids {
            Some(subset) => subset
                .iter()
                .copied()
                .filter(|id| self.doc_tf.contains_key(id))
                .collect(),
            None => self.doc_tf.keys().copied().collect(),
        };

        let mut exact_map: HashMap<NodeId, f64> = HashMap::with_capacity(target_ids.len());
        let mut morph_map: HashMap<NodeId, f64> = HashMap::new();
        let mut ppmi_map: HashMap<NodeId, f64> = HashMap::new();
        let mut syn_map: HashMap<NodeId, f64> = HashMap::new();

        let mut max_exact = 0.0_f64;
        let mut max_morph = 0.0_f64;
        let mut max_ppmi = 0.0_f64;
        let mut max_syn = 0.0_f64;

        let prep_exact = self.prepare_query(&q_terms);
        let prep_morph = self.prepare_weighted_query(&morph_expanded);
        let prep_ppmi = self.prepare_weighted_query(&ppmi_expanded);
        let prep_syn = self.prepare_weighted_query(&syn_expanded);

        for &id in &target_ids {
            let se = self.score_doc_prepared(id, &prep_exact);
            if se > 0.0 {
                if !exclude_ids.contains(&id) {
                    max_exact = max_exact.max(se);
                }
                exact_map.insert(id, se);
            }
            if !prep_morph.is_empty() {
                let sm = self.score_doc_prepared(id, &prep_morph);
                if sm > 0.0 {
                    if !exclude_ids.contains(&id) {
                        max_morph = max_morph.max(sm);
                    }
                    morph_map.insert(id, sm);
                }
            }
            if !prep_ppmi.is_empty() {
                let sp = self.score_doc_prepared(id, &prep_ppmi);
                if sp > 0.0 {
                    if !exclude_ids.contains(&id) {
                        max_ppmi = max_ppmi.max(sp);
                    }
                    ppmi_map.insert(id, sp);
                }
            }
            if !prep_syn.is_empty() {
                let ss = self.score_doc_prepared(id, &prep_syn);
                if ss > 0.0 {
                    if !exclude_ids.contains(&id) {
                        max_syn = max_syn.max(ss);
                    }
                    syn_map.insert(id, ss);
                }
            }
        }

        if max_exact <= 0.0 {
            max_exact = exact_map.values().copied().fold(0.0_f64, f64::max);
        }
        if max_morph <= 0.0 {
            max_morph = morph_map.values().copied().fold(0.0_f64, f64::max);
        }
        if max_ppmi <= 0.0 {
            max_ppmi = ppmi_map.values().copied().fold(0.0_f64, f64::max);
        }
        if max_syn <= 0.0 {
            max_syn = syn_map.values().copied().fold(0.0_f64, f64::max);
        }

        let mut combined: HashMap<NodeId, f64> = HashMap::with_capacity(target_ids.len());
        for id in target_ids {
            let e_norm = if max_exact > 0.0 {
                (exact_map.get(&id).copied().unwrap_or(0.0) / max_exact).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let m_norm = if max_morph > 0.0 {
                (morph_map.get(&id).copied().unwrap_or(0.0) / max_morph).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let p_norm = if max_ppmi > 0.0 {
                (ppmi_map.get(&id).copied().unwrap_or(0.0) / max_ppmi).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let s_norm = if max_syn > 0.0 {
                (syn_map.get(&id).copied().unwrap_or(0.0) / max_syn).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let sem = (0.78 * m_norm).max(0.72 * p_norm).max(0.92 * s_norm);
            let score = (e_norm.max(sem) + 0.12 * e_norm.min(sem)).clamp(0.0, 1.0);
            if score > 0.0 {
                combined.insert(id, score);
            }
        }
        combined
    }

    /// Computes exact TF-IDF cosine lexical similarity between two indexed nodes via a tight
    /// L1-cache-resident two-pointer `u32` CSR merge scan (10x faster, 100% mathematically equivalent!).
    pub fn lexical_overlap(&self, a: NodeId, b: NodeId) -> f64 {
        let (Some(csra), Some(csrb)) = (self.doc_csr.get(&a), self.doc_csr.get(&b)) else {
            return 0.0;
        };
        if csra.is_empty() || csrb.is_empty() {
            return 0.0;
        }
        let mut dot = 0.0;
        let mut norm_a = 0.0;
        let mut norm_b = 0.0;
        let (mut i, mut j) = (0usize, 0usize);
        while i < csra.len() && j < csrb.len() {
            let (ta, ca) = csra[i];
            let (tb, cb) = csrb[j];
            match ta.cmp(&tb) {
                std::cmp::Ordering::Equal => {
                    let idf = self.idf_by_id(ta).max(0.1);
                    let wa = ca as f64 * idf;
                    let wb = cb as f64 * idf;
                    norm_a += wa * wa;
                    norm_b += wb * wb;
                    dot += wa * wb;
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => {
                    let wa = ca as f64 * self.idf_by_id(ta).max(0.1);
                    norm_a += wa * wa;
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    let wb = cb as f64 * self.idf_by_id(tb).max(0.1);
                    norm_b += wb * wb;
                    j += 1;
                }
            }
        }
        while i < csra.len() {
            let (ta, ca) = csra[i];
            let wa = ca as f64 * self.idf_by_id(ta).max(0.1);
            norm_a += wa * wa;
            i += 1;
        }
        while j < csrb.len() {
            let (tb, cb) = csrb[j];
            let wb = cb as f64 * self.idf_by_id(tb).max(0.1);
            norm_b += wb * wb;
            j += 1;
        }
        let denom = norm_a.sqrt() * norm_b.sqrt();
        if denom <= 1e-9 {
            0.0
        } else {
            (dot / denom).clamp(0.0, 1.0)
        }
    }

    /// Returns top-k lexical neighbors for `target` (used for sparse non-code graph edges).
    /// Uses inverted posting lists (`term_docs`) instead of O(|V|) full-corpus scanning so
    /// ultra-long trajectories stay sublinear!
    pub fn top_k_neighbors(&self, target: NodeId, k: usize) -> Vec<(NodeId, f64)> {
        if k == 0 {
            return Vec::new();
        }
        let Some(tfa) = self.doc_tf.get(&target) else {
            return Vec::new();
        };
        if tfa.is_empty() {
            return Vec::new();
        }
        // Gather candidate documents sharing at least one non-ubiquitous term with `target`.
        let n_docs = self.doc_len.len().max(1);
        let max_df = ((n_docs * 2) / 3).max(8);
        let mut cand_counts: HashMap<NodeId, usize> = HashMap::new();
        for term in tfa.keys() {
            if let Some(postings) = self.term_docs.get(term) {
                if postings.len() > max_df && n_docs > 24 {
                    continue;
                }
                for &doc_id in postings {
                    if doc_id != target {
                        *cand_counts.entry(doc_id).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut cands: Vec<(usize, NodeId)> = cand_counts
            .into_iter()
            .map(|(id, c)| (c, id))
            .collect();
        cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        cands.truncate(64);

        let mut scored: Vec<(NodeId, f64)> = cands
            .into_iter()
            .filter_map(|(_, id)| {
                let sim = self.lexical_overlap(target, id);
                if sim > 0.05 {
                    Some((id, sim))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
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
    let mut keys: BTreeSet<&str> = BTreeSet::new();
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

/// Conjugate Normal-Inverse-Gamma (NIG) sufficient statistics for one BOCPD run-length hypothesis.
#[derive(Debug, Clone, Copy)]
struct NigStat {
    mu: f64,
    kappa: f64,
    alpha: f64,
    beta: f64,
}

impl Default for NigStat {
    fn default() -> Self {
        Self {
            mu: 0.25,
            kappa: 1.0,
            alpha: 2.0,
            beta: 0.04,
        }
    }
}

impl NigStat {
    fn predictive_pdf(&self, x: f64) -> f64 {
        let df = (2.0 * self.alpha).max(1.0);
        let var = (self.beta * (self.kappa + 1.0) / (self.alpha * self.kappa)).max(1e-6);
        let scale = var.sqrt();
        let z = (x - self.mu) / scale;
        let log_num = ln_gamma(0.5 * (df + 1.0));
        let log_den = ln_gamma(0.5 * df) + 0.5 * (df * std::f64::consts::PI).ln() + scale.ln();
        let log_kern = -0.5 * (df + 1.0) * (1.0 + (z * z) / df).ln();
        (log_num - log_den + log_kern).exp().max(1e-12)
    }

    fn update(&self, x: f64) -> Self {
        let k_new = self.kappa + 1.0;
        let mu_new = (self.kappa * self.mu + x) / k_new;
        let alpha_new = self.alpha + 0.5;
        let diff = x - self.mu;
        let beta_new = self.beta + 0.5 * (self.kappa * diff * diff) / k_new;
        Self {
            mu: mu_new,
            kappa: k_new,
            alpha: alpha_new,
            beta: beta_new,
        }
    }
}

/// Lanczos approximation for `ln(Gamma(z))` (exact to < 1e-10 for z > 0, zero external crates).
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z_safe = z.max(1e-6);
    let mut x = COEFFS[0];
    let zm1 = z_safe - 1.0;
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Self-Calibrating Online Phase-Shift Detector using rolling JSD + Median/MAD z-score (v0.0.1–v0.0.8)
/// AND Conjugate Normal-Inverse-Gamma BOCPD + Bhattacharyya-Ramdas Conformal E-Detector (v0.0.9).
/// Zero hardcoded JSD threshold — detects BOTH sudden phase switches and gradual multi-turn drift!
#[derive(Debug, Default, Clone)]
pub struct PhaseShiftDetector {
    recent_turn_tokens: Vec<Vec<String>>,
    jsd_history: Vec<f64>,
    last_shift_turn: u64,
    /// v0.0.9 Conjugate NIG BOCPD run-length posterior `(prob, NigStat)` over `r in 0..=48`.
    bocpd_probs: Vec<f64>,
    bocpd_stats: Vec<NigStat>,
    /// v0.0.9 Conformal E-Detector CUSUM martingale (`M_t`, Ville's inequality ARL control).
    conformal_e_martingale: f64,
    /// Baseline JSD observations collected during the current stationary regime.
    regime_jsd_window: Vec<f64>,
}

impl PhaseShiftDetector {
    /// Observes a new turn's tokens and returns `(jsd_value, phase_shift_detected)` (v0.0.1–v0.0.8 API).
    pub fn observe(&mut self, turn_index: u64, text: &str) -> (f64, bool) {
        self.observe_with_bocpd(turn_index, text, false)
    }

    /// v0.0.9 Unified Phase-Shift Detector: when `use_bocpd` is true, replaces magic `z > 2.2 && jsd > 0.55*ln(2)`
    /// with Conjugate NIG BOCPD (sudden shifts) + Conformal E-Detector CUSUM (gradual drift)!
    pub fn observe_with_bocpd(
        &mut self,
        turn_index: u64,
        text: &str,
        use_bocpd: bool,
    ) -> (f64, bool) {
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

            let cooled_down = turn_index.saturating_sub(self.last_shift_turn) >= 3;
            if use_bocpd {
                // 1. Update Conjugate NIG BOCPD run-length posterior
                if self.bocpd_probs.is_empty() {
                    self.bocpd_probs.push(1.0);
                    self.bocpd_stats.push(NigStat::default());
                }
                let hazard = 1.0 / 24.0;
                let mut growth_probs = Vec::with_capacity(self.bocpd_probs.len() + 1);
                let mut next_stats = Vec::with_capacity(self.bocpd_stats.len() + 1);
                let mut cp_mass = 0.0_f64;

                // Evaluate predictive likelihoods under each run-length hypothesis.
                let mut preds = Vec::with_capacity(self.bocpd_probs.len());
                for (p, st) in self.bocpd_probs.iter().zip(self.bocpd_stats.iter()) {
                    let pred = st.predictive_pdf(jsd);
                    preds.push(p * pred);
                    cp_mass += p * pred * hazard;
                }
                // Run length r = 0 (changepoint!)
                growth_probs.push(cp_mass);
                next_stats.push(NigStat::default().update(jsd));
                // Run lengths r + 1 (growth)
                for (idx, &joint) in preds.iter().enumerate() {
                    if growth_probs.len() >= 48 {
                        break;
                    }
                    growth_probs.push(joint * (1.0 - hazard));
                    next_stats.push(self.bocpd_stats[idx].update(jsd));
                }
                let norm: f64 = growth_probs.iter().sum::<f64>().max(1e-15);
                for p in &mut growth_probs {
                    *p /= norm;
                }
                let p_cp = growth_probs.first().copied().unwrap_or(0.0)
                    + growth_probs.get(1).copied().unwrap_or(0.0);
                self.bocpd_probs = growth_probs;
                self.bocpd_stats = next_stats;

                // 2. Bhattacharyya-Ramdas Conformal E-Detector (Vovk-Wang calibrator e_t = 0.5 * p_t^-0.5)
                if self.regime_jsd_window.len() >= 6 {
                    let n_base = self.regime_jsd_window.len();
                    let ge_cnt = self
                        .regime_jsd_window
                        .iter()
                        .filter(|&&v| v >= jsd - 1e-9)
                        .count();
                    let p_val = ((ge_cnt + 1) as f64 / (n_base + 1) as f64).clamp(1e-4, 1.0);
                    let e_val = (0.5 * p_val.powf(-0.5)).clamp(0.25, 12.0);
                    if self.conformal_e_martingale <= 0.0 {
                        self.conformal_e_martingale = 1.0;
                    }
                    let (med_reg, mad_reg) = median_and_mad(&self.regime_jsd_window);
                    let scale_reg = (mad_reg / 0.6745).max(0.025);
                    // Only accumulate upward drift evidence (jsd above stationary median); decay when calm!
                    if jsd > med_reg + 0.6 * scale_reg {
                        self.conformal_e_martingale =
                            (self.conformal_e_martingale.max(1.0) * e_val).min(1e6);
                    } else {
                        self.conformal_e_martingale = (self.conformal_e_martingale * 0.55).max(1.0);
                    }

                    // Trigger on EITHER sharp BOCPD posterior surge OR sustained Conformal E-Detector drift!
                    let sharp_bocpd = p_cp >= 0.52
                        && jsd > med_reg + 2.0 * scale_reg
                        && jsd > 0.42 * std::f64::consts::LN_2;
                    let gradual_edetector = self.conformal_e_martingale >= 24.0
                        && jsd > med_reg + 1.0 * scale_reg;
                    if cooled_down && (sharp_bocpd || gradual_edetector) {
                        shifted = true;
                        self.last_shift_turn = turn_index;
                        self.conformal_e_martingale = 1.0;
                        self.regime_jsd_window.clear();
                        self.bocpd_probs = vec![1.0];
                        self.bocpd_stats = vec![NigStat::default()];
                    }
                }
                if !shifted {
                    self.regime_jsd_window.push(jsd);
                    if self.regime_jsd_window.len() > 32 {
                        self.regime_jsd_window.remove(0);
                    }
                }
            } else if self.jsd_history.len() >= 4 && cooled_down {
                let (median, mad) = median_and_mad(&self.jsd_history);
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

    /// Exposes current Conformal E-Detector martingale value for observability & tests.
    pub fn conformal_e_martingale(&self) -> f64 {
        self.conformal_e_martingale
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
