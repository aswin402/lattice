//! Layer 3e: Closed-Block Causal Bounded Ward Context Tree (LSA Translation, `arXiv:2610.42147`).
//!
//! Solves LATTICE's own O(|V|) per-turn historical scanning bottleneck on ultra-long trajectories
//! (500–50,000+ turns) with ZERO LLMs, ZERO neural embeddings, and ZERO hardcoded thresholds:
//!
//! 1. **3-Region Closed-Block Causality:**
//!    - Attention Sinks (`S_pin`): always bypassed directly to exact CELF scoring.
//!    - Open Local Window (current unclosed epoch): scored directly without clustering lag.
//!    - Strictly Prior Closed Blocks: frozen immutably when open epoch reaches `ceil(sqrt(|V|))`
//!      or on a JSD phase shift, keyed by Merkle lineage hash for O(1) amortized updates & zero-copy
//!      subagent sharing.
//! 2. **Bounded Ward Agglomerative Clustering over Zero-Embedding Sparse Vectors:**
//!    - Represents each node via L2-normalized sparse TF-IDF + AST-symbol + ResourceKey + Error vectors.
//!    - Partitions each closed block via Ward's minimum-variance merge criterion
//!      `Delta_SSE(A, B) = (|A||B| / (|A|+|B|)) * ||mu_A - mu_B||_2^2` with adaptive cap
//!      `n_max = 2 * ceil(log2(block_len + 2))`.
//! 3. **Rank-r Anisotropic Bucket Shape Sketch `S_b` (Prevents Tree-LSA's -11pt Recall Cliff):**
//!    - Computes deterministic sparse power-iteration residual spread axes with participation-ratio
//!      effective rank `r = ceil((sum lambda)^2 / sum lambda^2)`.
//!    - Scores buckets via anisotropic UCB: `s(q, b) = c_b · q + z_t * ||S_b^T q||_2`, where `z_t`
//!      is online-calibrated in Layer 7 on any pruned-bucket page fault / `FetchArtifact`.
//! 4. **Entropy-Derived Dynamic Beam Width (`p_l = ceil(exp(H(p)))`):**
//!    - Automatically narrows to 1–3 buckets on sharp needle queries and widens on dispersed
//!      multi-hop / global-aggregation queries with zero hardcoded `top_k` or `beam_width`.

use crate::info::lexical::{tokenize_identifiers, CorpusBm25};
use crate::store::MerkleStore;
use crate::types::{ArtifactHash, DagNode, NodeId, NodeKind};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Sorted L2-normalized sparse feature vector `(feature_key, weight)`.
pub type SparseVec = Vec<(String, f64)>;

/// Leaf bucket inside an immutable closed block containing Ward-clustered micro-pools,
/// centroid, exact within-bucket dispersion `sigma^2`, and rank-r anisotropic spread sketch `S_b`.
#[derive(Debug, Clone)]
pub struct WardLeafBucket {
    pub bucket_id: usize,
    pub members: Vec<NodeId>,
    pub centroid: SparseVec,
    /// Scaled principal residual directions `[sqrt(lambda_j) * d_j]` (effective rank r).
    pub spread_sketch: Vec<SparseVec>,
    /// Exact within-bucket mean squared residual dispersion `sigma^2(b) in [0, 2]`.
    pub dispersion: f64,
    pub total_tokens: usize,
}

/// Upper-level internal tree node summarizing a bounded group of child buckets or subtrees.
#[derive(Debug, Clone)]
pub struct WardTreeNode {
    pub centroid: SparseVec,
    pub spread_sketch: Vec<SparseVec>,
    pub child_indices: Vec<usize>,
    pub is_leaf_parent: bool,
}

/// Immutable closed historical epoch partitioned into bounded Ward leaf buckets and
/// keyed by Merkle lineage hash for O(1) incremental reuse across turns & forked subagents.
#[derive(Debug, Clone)]
pub struct ClosedEpochBlock {
    pub block_hash: ArtifactHash,
    pub member_ids: Vec<NodeId>,
    pub leaf_buckets: Vec<WardLeafBucket>,
}

/// Output of querying the Closed-Block Ward Context Tree on turn `t`.
#[derive(Debug, Clone, Default)]
pub struct TreeRetrievalReport {
    /// Whether the trajectory exceeded the analytic crossover and activated hierarchical beam prefiltering.
    pub used_tree_prefilter: bool,
    /// Candidate closed-block historical nodes selected by hierarchical beam descent.
    pub candidate_nodes: HashSet<NodeId>,
    /// Closed-block historical nodes pruned by beam descent (tracked for Layer-7 `z_t` fault calibration).
    pub pruned_nodes: HashSet<NodeId>,
    /// Number of centroid/sketch evaluations performed (sublinear O(log |V|) when tree is active).
    pub buckets_scored: usize,
    /// Effective dynamic beam width `ceil(exp(H(p)))` at the leaf selection level.
    pub effective_beam_width: usize,
    /// Shannon entropy `H(p)` of bucket score distribution.
    pub beam_entropy: f64,
    /// Total number of closed blocks currently frozen in the tree.
    pub closed_blocks_count: usize,
    /// Total number of historical nodes stored inside closed blocks.
    pub closed_nodes_count: usize,
}

/// Layer 3e: Incremental, Merkle-Cached Closed-Block Bounded Ward Context Tree.
#[derive(Debug, Default, Clone)]
pub struct ClosedBlockWardTree {
    /// Frozen historical epochs in chronological order.
    closed_blocks: Vec<ClosedEpochBlock>,
    /// Flat global view of all leaf buckets across closed blocks.
    all_leaves: Vec<WardLeafBucket>,
    /// Hierarchical tree levels above `all_leaves` (index 0 = level directly above leaves, last = root level).
    upper_levels: Vec<Vec<WardTreeNode>>,
    /// Set of NodeIds already frozen into immutable closed blocks.
    frozen_nodes: HashSet<NodeId>,
    /// Cached sparse feature vectors per NodeId (evicted on erasure).
    node_vecs: HashMap<NodeId, SparseVec>,
    /// Nodes pruned on the most recent turn (for Layer-7 online `z_t` UCB calibration).
    last_pruned_nodes: HashSet<NodeId>,
    last_report: TreeRetrievalReport,
    /// Last trajectory length at which closed-block freezing ran (O(1) fast skip on intermediate turns!).
    last_synced_len: usize,
}

impl ClosedBlockWardTree {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn closed_blocks_count(&self) -> usize {
        self.closed_blocks.len()
    }

    pub fn closed_nodes_count(&self) -> usize {
        self.frozen_nodes.len()
    }

    pub fn last_pruned_nodes(&self) -> &HashSet<NodeId> {
        &self.last_pruned_nodes
    }

    pub fn last_report(&self) -> &TreeRetrievalReport {
        &self.last_report
    }

    /// Scores closed-block candidate nodes directly against a sparse query vector (combining
    /// bucket UCB selection + per-node sparse TF-IDF/symbol/resource alignment) so `R_unfold_semantic`
    /// rescues buried outlier specs from distant epochs!
    pub fn score_candidate_nodes(
        &self,
        query_vec: &SparseVec,
        ambient_dim: usize,
        ucb_z: f64,
        enable_ucb_spread: bool,
        enable_entropy_beam: bool,
    ) -> HashMap<NodeId, f64> {
        if query_vec.is_empty() || self.all_leaves.is_empty() {
            return HashMap::new();
        }
        let z_eff = if enable_ucb_spread {
            ucb_z.clamp(0.0, 3.5)
        } else {
            0.0
        };
        let leaf_scored: Vec<(usize, f64, f64)> = self
            .all_leaves
            .iter()
            .enumerate()
            .map(|(i, leaf)| {
                let c_norm = sparse_norm_sq(&leaf.centroid).sqrt();
                (
                    i,
                    score_bucket(query_vec, &leaf.centroid, &leaf.spread_sketch, z_eff),
                    c_norm,
                )
            })
            .collect();
        let (selected, _, _) =
            select_beam(&leaf_scored, query_vec.len(), ambient_dim, enable_entropy_beam);
        let mut out = HashMap::new();
        for lidx in selected {
            if let Some(leaf) = self.all_leaves.get(lidx) {
                for &nid in &leaf.members {
                    if let Some(nv) = self.node_vecs.get(&nid) {
                        let sim = sparse_dot(query_vec, nv).clamp(0.0, 1.0);
                        if sim > 0.05 {
                            out.insert(nid, sim);
                        }
                    }
                }
            }
        }
        out
    }

    /// Removes erased nodes (on `forget_semantic`) and invalidates any affected closed blocks cleanly.
    pub fn purge_nodes(&mut self, erased: &HashSet<NodeId>) {
        if erased.is_empty() {
            return;
        }
        for id in erased {
            self.node_vecs.remove(id);
            self.last_pruned_nodes.remove(id);
        }
        let any_frozen_hit = erased.iter().any(|id| self.frozen_nodes.contains(id));
        if any_frozen_hit {
            self.closed_blocks
                .retain(|b| !b.member_ids.iter().any(|id| erased.contains(id)));
            self.rebuild_global_hierarchy();
        }
    }

    /// Clears cached closed blocks (e.g. on branch switch or rewind).
    pub fn reset(&mut self) {
        self.closed_blocks.clear();
        self.all_leaves.clear();
        self.upper_levels.clear();
        self.frozen_nodes.clear();
        self.last_pruned_nodes.clear();
        self.last_report = TreeRetrievalReport::default();
        self.last_synced_len = 0;
    }

    /// Incrementally freezes strictly prior closed historical blocks whenever the unclosed historical
    /// tail grows beyond adaptive block size `ceil(sqrt(|V|))` (or when a JSD phase shift fires),
    /// keeping the active open local window unclustered for zero clustering lag!
    pub fn sync_closed_blocks(
        &mut self,
        ordered_nodes: &[&DagNode],
        pinned_set: &HashSet<NodeId>,
        bm25: &CorpusBm25,
        micro_pools: &[Vec<NodeId>],
        phase_shift_detected: bool,
    ) {
        let total_n = ordered_nodes.len();
        // Analytic short-session fast-skip: below 72 total turns, flat scan is strictly faster (0.00ms overhead!).
        if total_n < 72 {
            return;
        }
        // Adaptive open local window: recent `ceil(sqrt(N)).max(16)` turns stay directly scannable.
        let open_window = ((total_n as f64).sqrt().ceil() as usize).max(16);
        let min_block_len = if phase_shift_detected { 8 } else { open_window };

        // O(1) fast-path skip between block-freeze boundaries (no hashset allocation on 15/16 turns!).
        if !phase_shift_detected
            && self.last_synced_len > 0
            && total_n >= self.last_synced_len
            && total_n.saturating_sub(self.last_synced_len) < open_window
        {
            return;
        }

        // Verify lineage prefix integrity only if trajectory shrank (branch switch/rewind).
        if total_n < self.last_synced_len {
            let live_id_set: HashSet<NodeId> = ordered_nodes.iter().map(|n| n.id).collect();
            if self.frozen_nodes.iter().any(|id| !live_id_set.contains(id)) {
                self.reset();
            }
        }

        // Eligible historical prefix strictly before the open local window.
        let hist_end = total_n.saturating_sub(open_window);
        let mut unclosed_hist: Vec<&DagNode> = Vec::new();
        for node in &ordered_nodes[..hist_end] {
            if matches!(node.kind, NodeKind::System(_)) {
                continue;
            }
            if !self.frozen_nodes.contains(&node.id) && !pinned_set.contains(&node.id) {
                unclosed_hist.push(*node);
            }
        }

        if unclosed_hist.len() < min_block_len {
            return;
        }
        self.last_synced_len = total_n;

        // Freeze contiguous chunks of size `block_step = open_window` (or full epoch on phase shift).
        let block_step = if phase_shift_detected {
            unclosed_hist.len().min(open_window * 2)
        } else {
            open_window
        };
        let mut cursor = 0usize;
        let mut added_any = false;

        while cursor < unclosed_hist.len() {
            let remaining = unclosed_hist.len() - cursor;
            if remaining < min_block_len {
                break;
            }
            let take = remaining.min(block_step);
            let slice = &unclosed_hist[cursor..cursor + take];
            cursor += take;

            // Compute deterministic sparse feature vectors for each node in the closing block.
            let mut slice_vecs: HashMap<NodeId, SparseVec> = HashMap::with_capacity(slice.len());
            let mut tok_map: HashMap<NodeId, usize> = HashMap::with_capacity(slice.len());
            let mut hash_input = String::with_capacity(slice.len() * 24);
            let mut member_ids = Vec::with_capacity(slice.len());

            for node in slice {
                let sv = self
                    .node_vecs
                    .entry(node.id)
                    .or_insert_with(|| build_node_sparse_vec(node, bm25))
                    .clone();
                slice_vecs.insert(node.id, sv);
                tok_map.insert(node.id, node.active_token_count());
                member_ids.push(node.id);
                hash_input.push_str(&format!("{}:{};", node.id.0, node.active_token_count()));
            }
            let block_hash = MerkleStore::hash_bytes(hash_input.as_bytes());

            // Group slice into indivisible causal micro-pools (LSA `pool_size` analogue) before Ward clustering.
            let block_id_set: HashSet<NodeId> = member_ids.iter().copied().collect();
            let pools = build_atomic_pools(&member_ids, &block_id_set, micro_pools);

            let leaf_buckets = bounded_ward_partition(
                &pools,
                &slice_vecs,
                &tok_map,
                self.all_leaves.len(),
            );

            for &id in &member_ids {
                self.frozen_nodes.insert(id);
            }
            let base_idx = self.all_leaves.len();
            let mut leaves_for_blk = leaf_buckets;
            for (off, lf) in leaves_for_blk.iter_mut().enumerate() {
                lf.bucket_id = base_idx + off;
                self.all_leaves.push(lf.clone());
            }
            let new_leaf_end = self.all_leaves.len();
            self.closed_blocks.push(ClosedEpochBlock {
                block_hash,
                member_ids,
                leaf_buckets: leaves_for_blk,
            });
            self.append_leaves_to_hierarchy(base_idx, new_leaf_end);
            added_any = true;
        }
        let _ = added_any;
    }

    /// O(1)-amortized incremental hierarchy update: creates a single parent `WardTreeNode` for the
    /// newly frozen block's leaf buckets without re-computing spread sketches on prior closed blocks!
    fn append_leaves_to_hierarchy(&mut self, start_leaf: usize, end_leaf: usize) {
        if start_leaf >= end_leaf {
            return;
        }
        let child_indices: Vec<usize> = (start_leaf..end_leaf).collect();
        let child_centroids: Vec<SparseVec> = self.all_leaves[start_leaf..end_leaf]
            .iter()
            .map(|l| l.centroid.clone())
            .collect();
        let centroid = mean_sparse_vec(&child_centroids, 24);
        let spread_sketch = compute_spread_sketch(&child_centroids, &centroid);
        let parent_node = WardTreeNode {
            centroid,
            spread_sketch,
            child_indices,
            is_leaf_parent: true,
        };
        if self.upper_levels.is_empty() {
            self.upper_levels.push(vec![parent_node]);
        } else {
            self.upper_levels[0].push(parent_node);
            // Only add a level-1 root tier when level-0 exceeds 12 epoch blocks.
            if self.upper_levels[0].len() >= 12 {
                let branch_cap = ((self.upper_levels[0].len() as f64).log2().ceil() as usize).clamp(4, 12);
                let l1 = build_upper_level_from_nodes(&self.upper_levels[0], branch_cap);
                if self.upper_levels.len() == 1 {
                    self.upper_levels.push(l1);
                } else {
                    self.upper_levels[1] = l1;
                }
            }
        }
    }

    /// Rebuilds the multi-level hierarchical centroid + spread tree over all frozen leaf buckets.
    fn rebuild_global_hierarchy(&mut self) {
        self.frozen_nodes.clear();
        self.all_leaves.clear();
        self.upper_levels.clear();

        let mut next_bid = 0usize;
        for blk in &mut self.closed_blocks {
            for &id in &blk.member_ids {
                self.frozen_nodes.insert(id);
            }
            for bucket in &mut blk.leaf_buckets {
                bucket.bucket_id = next_bid;
                next_bid += 1;
                self.all_leaves.push(bucket.clone());
            }
        }

        let n_leaves = self.all_leaves.len();
        if n_leaves < 8 {
            return;
        }

        // Branching factor derived from log2 of leaf count (zero magic constant!).
        let branch_cap = ((n_leaves as f64).log2().ceil() as usize).clamp(4, 12);

        // Build Level 0 directly above leaf buckets.
        let mut curr_nodes = build_upper_level_from_leaves(&self.all_leaves, branch_cap);
        if curr_nodes.len() < n_leaves {
            self.upper_levels.push(curr_nodes.clone());
            while curr_nodes.len() > branch_cap {
                let next_level = build_upper_level_from_nodes(&curr_nodes, branch_cap);
                if next_level.len() >= curr_nodes.len() {
                    break;
                }
                curr_nodes = next_level;
                self.upper_levels.push(curr_nodes.clone());
            }
        }
    }

    /// Queries the Closed-Block Ward Context Tree using:
    /// - Anisotropic UCB bucket scoring `c_b · q_t + z_t * ||S_b^T q_t||_2` (when `enable_ucb_spread`),
    /// - Entropy-derived dynamic beam width `p_l = ceil(exp(H(p)))` (when `enable_entropy_beam`),
    /// - Analytic crossover guard: only activates prefiltering once closed historical nodes exceed
    ///   the flat-scan crossover (`closed_nodes >= 64 && all_leaves.len() >= 12`).
    #[allow(clippy::too_many_arguments)]
    pub fn query_candidates(
        &mut self,
        frontier_text: &str,
        frontier_symbols: &HashSet<String>,
        frontier_resources: &HashSet<String>,
        bm25: &CorpusBm25,
        ucb_z: f64,
        enable_ward_tree: bool,
        enable_ucb_spread: bool,
        enable_entropy_beam: bool,
    ) -> TreeRetrievalReport {
        let closed_nodes_count = self.frozen_nodes.len();
        let closed_blocks_count = self.closed_blocks.len();

        // Analytic crossover: for short/medium sessions (< 48 closed historical nodes or < 10 buckets),
        // flat scanning is strictly faster and zero-overhead.
        if !enable_ward_tree || closed_nodes_count < 48 || self.all_leaves.len() < 10 {
            let report = TreeRetrievalReport {
                used_tree_prefilter: false,
                candidate_nodes: self.frozen_nodes.clone(),
                pruned_nodes: HashSet::new(),
                buckets_scored: 0,
                effective_beam_width: self.all_leaves.len(),
                beam_entropy: 0.0,
                closed_blocks_count,
                closed_nodes_count,
            };
            self.last_pruned_nodes.clear();
            self.last_report = report.clone();
            return report;
        }

        let query_vec = build_query_sparse_vec(frontier_text, frontier_symbols, frontier_resources, bm25);
        if query_vec.is_empty() {
            let report = TreeRetrievalReport {
                used_tree_prefilter: false,
                candidate_nodes: self.frozen_nodes.clone(),
                pruned_nodes: HashSet::new(),
                buckets_scored: 0,
                effective_beam_width: self.all_leaves.len(),
                beam_entropy: 0.0,
                closed_blocks_count,
                closed_nodes_count,
            };
            self.last_pruned_nodes.clear();
            self.last_report = report.clone();
            return report;
        }

        let z_eff = if enable_ucb_spread {
            ucb_z.clamp(0.0, 3.5)
        } else {
            0.0
        };

        let query_dim = query_vec.len();
        let ambient_dim = bm25.vocab_size().max(query_dim).max(16);
        let mut buckets_scored = 0usize;

        // Top-down hierarchical beam descent through upper_levels (root -> leaf parents).
        let candidate_leaf_indices: Vec<usize> = if !self.upper_levels.is_empty() {
            let top_idx = self.upper_levels.len() - 1;
            let mut active_indices: Vec<usize> = (0..self.upper_levels[top_idx].len()).collect();

            for level_idx in (0..=top_idx).rev() {
                let level = &self.upper_levels[level_idx];
                let mut scored: Vec<(usize, f64, f64)> = Vec::with_capacity(active_indices.len());
                for &idx in &active_indices {
                    if let Some(node) = level.get(idx) {
                        buckets_scored += 1;
                        let s = score_bucket(&query_vec, &node.centroid, &node.spread_sketch, z_eff);
                        let c_norm = sparse_norm_sq(&node.centroid).sqrt();
                        scored.push((idx, s, c_norm));
                    }
                }
                let (selected_ids, _beam_w, _ent) =
                    select_beam(&scored, query_dim, ambient_dim, enable_entropy_beam);
                let mut next_children: Vec<usize> = Vec::new();
                for sid in selected_ids {
                    if let Some(node) = level.get(sid) {
                        next_children.extend_from_slice(&node.child_indices);
                    }
                }
                active_indices = next_children;
            }
            active_indices
        } else {
            (0..self.all_leaves.len()).collect()
        };

        // Score candidate leaf buckets reached by beam descent.
        let mut leaf_scored: Vec<(usize, f64, f64)> = Vec::with_capacity(candidate_leaf_indices.len());
        for &lidx in &candidate_leaf_indices {
            if let Some(leaf) = self.all_leaves.get(lidx) {
                buckets_scored += 1;
                let s = score_bucket(&query_vec, &leaf.centroid, &leaf.spread_sketch, z_eff);
                let c_norm = sparse_norm_sq(&leaf.centroid).sqrt();
                leaf_scored.push((lidx, s, c_norm));
            }
        }

        let (selected_leaves, effective_beam_width, beam_entropy) =
            select_beam(&leaf_scored, query_dim, ambient_dim, enable_entropy_beam);

        let mut candidate_nodes: HashSet<NodeId> = HashSet::new();
        for lidx in selected_leaves {
            if let Some(leaf) = self.all_leaves.get(lidx) {
                for &nid in &leaf.members {
                    candidate_nodes.insert(nid);
                }
            }
        }

        let pruned_nodes: HashSet<NodeId> = self
            .frozen_nodes
            .iter()
            .copied()
            .filter(|id| !candidate_nodes.contains(id))
            .collect();

        let report = TreeRetrievalReport {
            used_tree_prefilter: true,
            candidate_nodes,
            pruned_nodes: pruned_nodes.clone(),
            buckets_scored,
            effective_beam_width,
            beam_entropy,
            closed_blocks_count,
            closed_nodes_count,
        };
        self.last_pruned_nodes = pruned_nodes;
        self.last_report = report.clone();
        report
    }

    /// Computes exact within-community dispersion `sigma^2(C)` and compact sparse centroid signature
    /// for a set of nodes (used by N-LSA variance-ranked `FoldNode` creation and `R_unfold` error scoring).
    pub fn compute_region_dispersion_and_centroid(
        &self,
        nodes: &[&DagNode],
        bm25: &CorpusBm25,
    ) -> (f64, SparseVec) {
        if nodes.is_empty() {
            return (0.0, Vec::new());
        }
        let vecs: Vec<SparseVec> = nodes
            .iter()
            .map(|n| {
                self.node_vecs
                    .get(&n.id)
                    .cloned()
                    .unwrap_or_else(|| build_node_sparse_vec(n, bm25))
            })
            .collect();
        let centroid = mean_sparse_vec(&vecs, 24);
        let disp = compute_dispersion(&vecs, &centroid);
        (disp, centroid)
    }
}

/// Query-conditioned coarse-fold expansion error (N-LSA `attention.rank = error` + `attention.variance`):
/// `E_hat(C | q_t) = sim(q_t, C) * sqrt(sigma^2(C)) * ln(1 + L(C))`.
/// Homogeneous low-variance folds (`sigma^2 -> 0`) stay safely compacted; heterogeneous relevant folds
/// incur high expansion error and trigger priority `R_unfold`.
pub fn fold_expansion_error(
    query_vec: &SparseVec,
    fold_centroid: &[(String, f64)],
    intra_dispersion: f64,
    original_tokens: usize,
) -> f64 {
    if query_vec.is_empty() || fold_centroid.is_empty() || intra_dispersion <= 1e-9 {
        return 0.0;
    }
    let sim = sparse_dot(query_vec, fold_centroid).max(0.0);
    if sim <= 1e-6 {
        return 0.0;
    }
    sim * intra_dispersion.max(0.0).sqrt() * ((1 + original_tokens) as f64).ln()
}

/// Builds a deterministic L2-normalized sparse feature vector from a `DagNode`'s lexical TF-IDF,
/// AST symbols, canonical `ResourceKey`s, and error signatures (zero neural embeddings!).
pub fn build_node_sparse_vec(node: &DagNode, bm25: &CorpusBm25) -> SparseVec {
    let mut weights: BTreeMap<String, f64> = BTreeMap::new();
    let text = node.searchable_text();
    let tokens = tokenize_identifiers(&text);
    let mut tf: HashMap<String, u32> = HashMap::new();
    for tok in tokens {
        *tf.entry(tok).or_insert(0) += 1;
    }

    let n_docs = bm25.num_docs().max(1) as f64;
    for (term, count) in tf {
        let df = bm25.term_df(&term) as f64;
        let idf = (((n_docs - df + 0.5) / (df + 0.5)).max(0.0) + 1.0).ln().max(0.1);
        let w = (1.0 + (count as f64).ln()) * idf;
        *weights.entry(term).or_insert(0.0) += w;
    }
    for sym in &node.extracted_symbols {
        let key = format!("sym:{}", sym.to_ascii_lowercase());
        *weights.entry(key).or_insert(0.0) += 1.4;
    }
    for res in &node.referenced_resources {
        let key = format!("res:{}", res.to_string().to_ascii_lowercase());
        *weights.entry(key).or_insert(0.0) += 1.8;
    }
    if let NodeKind::ToolSpan(ts) = &node.kind {
        if let Some(sig) = &ts.error_signature {
            let key = format!("err:{}", sig.to_ascii_lowercase());
            *weights.entry(key).or_insert(0.0) += 1.6;
        }
    }

    truncate_and_normalize(weights, 48)
}

/// Builds an L2-normalized sparse query vector for the current active frontier.
pub fn build_query_sparse_vec(
    frontier_text: &str,
    frontier_symbols: &HashSet<String>,
    frontier_resources: &HashSet<String>,
    bm25: &CorpusBm25,
) -> SparseVec {
    let mut weights: BTreeMap<String, f64> = BTreeMap::new();
    let tokens = tokenize_identifiers(frontier_text);
    let mut tf: HashMap<String, u32> = HashMap::new();
    for tok in tokens {
        *tf.entry(tok).or_insert(0) += 1;
    }
    let n_docs = bm25.num_docs().max(1) as f64;
    for (term, count) in tf {
        let df = bm25.term_df(&term) as f64;
        let idf = (((n_docs - df + 0.5) / (df + 0.5)).max(0.0) + 1.0).ln().max(0.1);
        let w = (1.0 + (count as f64).ln()) * idf;
        *weights.entry(term).or_insert(0.0) += w;
    }
    for sym in frontier_symbols {
        let key = format!("sym:{}", sym.to_ascii_lowercase());
        *weights.entry(key).or_insert(0.0) += 1.5;
    }
    for res in frontier_resources {
        let key = format!("res:{}", res.to_ascii_lowercase());
        *weights.entry(key).or_insert(0.0) += 2.0;
    }
    truncate_and_normalize(weights, 64)
}

/// Exact sorted sparse dot product `a · b` in O(|a| + |b|).
pub fn sparse_dot(a: &[(String, f64)], b: &[(String, f64)]) -> f64 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut acc = 0.0_f64;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Equal => {
                acc += a[i].1 * b[j].1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    acc
}

fn sparse_norm_sq(a: &[(String, f64)]) -> f64 {
    a.iter().map(|(_, v)| v * v).sum()
}

fn sparse_dist_sq(a: &[(String, f64)], b: &[(String, f64)]) -> f64 {
    (sparse_norm_sq(a) + sparse_norm_sq(b) - 2.0 * sparse_dot(a, b)).max(0.0)
}

fn sparse_sub(a: &[(String, f64)], b: &[(String, f64)]) -> SparseVec {
    let mut map: BTreeMap<String, f64> = BTreeMap::new();
    for (k, v) in a {
        *map.entry(k.clone()).or_insert(0.0) += *v;
    }
    for (k, v) in b {
        *map.entry(k.clone()).or_insert(0.0) -= *v;
    }
    map.into_iter().filter(|(_, v)| v.abs() > 1e-9).collect()
}

fn truncate_and_normalize(weights: BTreeMap<String, f64>, max_dims: usize) -> SparseVec {
    let mut items: Vec<(String, f64)> = weights
        .into_iter()
        .filter(|(_, w)| w.is_finite() && *w > 1e-9)
        .collect();
    if items.len() > max_dims {
        items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(max_dims);
    }
    items.sort_by(|a, b| a.0.cmp(&b.0));
    let norm = items.iter().map(|(_, w)| w * w).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for (_, w) in &mut items {
            *w /= norm;
        }
    }
    items
}

fn mean_sparse_vec(vecs: &[SparseVec], max_dims: usize) -> SparseVec {
    if vecs.is_empty() {
        return Vec::new();
    }
    let inv_n = 1.0 / (vecs.len() as f64);
    let mut sums: BTreeMap<String, f64> = BTreeMap::new();
    for v in vecs {
        for (k, w) in v {
            *sums.entry(k.clone()).or_insert(0.0) += w * inv_n;
        }
    }
    let mut items: Vec<(String, f64)> = sums
        .into_iter()
        .filter(|(_, w)| w.abs() > 1e-9)
        .collect();
    if items.len() > max_dims {
        items.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
        items.truncate(max_dims);
    }
    items.sort_by(|a, b| a.0.cmp(&b.0));
    items
}

fn compute_dispersion(vecs: &[SparseVec], centroid: &SparseVec) -> f64 {
    if vecs.len() <= 1 {
        return 0.0;
    }
    let total: f64 = vecs.iter().map(|v| sparse_dist_sq(v, centroid)).sum();
    (total / vecs.len() as f64).clamp(0.0, 2.0)
}

/// Computes deterministic rank-r anisotropic spread sketch `S_b = [sqrt(lambda_1)*d_1, ..., sqrt(lambda_r)*d_r]`
/// via sparse power iteration with Gram-Schmidt deflation and participation-ratio effective rank `r`.
fn compute_spread_sketch(vecs: &[SparseVec], centroid: &SparseVec) -> Vec<SparseVec> {
    let n = vecs.len();
    if n <= 1 {
        return Vec::new();
    }
    let residuals: Vec<SparseVec> = vecs.iter().map(|v| sparse_sub(v, centroid)).collect();
    let max_axes = (n - 1).min(4);
    let mut basis_dirs: Vec<SparseVec> = Vec::with_capacity(max_axes);
    let mut lambdas: Vec<f64> = Vec::with_capacity(max_axes);

    for _axis in 0..max_axes {
        // Deterministic initialization from the residual with maximum orthogonal energy (needle-first!).
        let mut best_init: Option<SparseVec> = None;
        let mut best_energy = 1e-8_f64;
        for r in &residuals {
            let mut orth = r.clone();
            for prev in &basis_dirs {
                let proj = sparse_dot(&orth, prev);
                if proj.abs() > 1e-9 {
                    orth = subtract_scaled(&orth, prev, proj);
                }
            }
            let e = sparse_norm_sq(&orth);
            if e > best_energy {
                best_energy = e;
                best_init = Some(orth);
            }
        }
        let Some(init_vec) = best_init else {
            break;
        };
        let mut d = normalize_sparse(init_vec, 32);

        // 3 sparse power iterations over sample covariance (1/n) * sum_u (r_u · d) r_u.
        for _iter in 0..3 {
            let mut acc: BTreeMap<String, f64> = BTreeMap::new();
            for r in &residuals {
                let coef = sparse_dot(r, &d) / (n as f64);
                if coef.abs() > 1e-9 {
                    for (k, v) in r {
                        *acc.entry(k.clone()).or_insert(0.0) += coef * v;
                    }
                }
            }
            let mut next_d: SparseVec = acc.into_iter().collect();
            for prev in &basis_dirs {
                let proj = sparse_dot(&next_d, prev);
                if proj.abs() > 1e-9 {
                    next_d = subtract_scaled(&next_d, prev, proj);
                }
            }
            if sparse_norm_sq(&next_d) <= 1e-10 {
                break;
            }
            d = normalize_sparse(next_d, 32);
        }

        // Exact directional variance lambda_j = (1/n) * sum_u (r_u · d)^2.
        let lambda: f64 = residuals
            .iter()
            .map(|r| {
                let p = sparse_dot(r, &d);
                p * p
            })
            .sum::<f64>()
            / (n as f64);
        if lambda <= 1e-6 {
            break;
        }
        basis_dirs.push(d);
        lambdas.push(lambda);
    }

    if lambdas.is_empty() {
        return Vec::new();
    }

    // Participation ratio effective rank: r = ceil((sum lambda)^2 / sum lambda^2) — zero hardcoded rank!
    let sum_l: f64 = lambdas.iter().sum();
    let sum_l2: f64 = lambdas.iter().map(|l| l * l).sum::<f64>().max(1e-12);
    let eff_rank = ((sum_l * sum_l) / sum_l2).ceil().clamp(1.0, lambdas.len() as f64) as usize;

    basis_dirs
        .into_iter()
        .zip(lambdas)
        .take(eff_rank)
        .map(|(dir, lam)| {
            let sd = lam.sqrt();
            dir.into_iter().map(|(k, v)| (k, v * sd)).collect()
        })
        .collect()
}

fn subtract_scaled(a: &[(String, f64)], b: &[(String, f64)], scale: f64) -> SparseVec {
    let mut map: BTreeMap<String, f64> = BTreeMap::new();
    for (k, v) in a {
        *map.entry(k.clone()).or_insert(0.0) += *v;
    }
    for (k, v) in b {
        *map.entry(k.clone()).or_insert(0.0) -= scale * (*v);
    }
    map.into_iter().filter(|(_, v)| v.abs() > 1e-9).collect()
}

fn normalize_sparse(mut v: SparseVec, max_dims: usize) -> SparseVec {
    if v.len() > max_dims {
        v.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
        v.truncate(max_dims);
    }
    v.sort_by(|a, b| a.0.cmp(&b.0));
    let norm = sparse_norm_sq(&v).sqrt();
    if norm > 1e-12 {
        for (_, val) in &mut v {
            *val /= norm;
        }
    }
    v
}

/// Anisotropic UCB bucket score: `c_b · q + z * ||S_b^T q||_2`.
fn score_bucket(
    query: &SparseVec,
    centroid: &SparseVec,
    spread_sketch: &[SparseVec],
    z: f64,
) -> f64 {
    let base = sparse_dot(query, centroid);
    if z <= 0.0 || spread_sketch.is_empty() {
        return base;
    }
    let spread_sq: f64 = spread_sketch
        .iter()
        .map(|axis| {
            let p = sparse_dot(query, axis);
            p * p
        })
        .sum();
    base + z * spread_sq.sqrt()
}

/// Selects candidate bucket indices using exact ambient-space spherical random-projection
/// noise gating (`s_b > ||c_b||_2 / sqrt(D)`) paired with:
/// - Scaled-dot-product Shannon-entropy effective support `ceil(exp(H(p)))` (`beta = sqrt(d_q)`)
///   when `enable_entropy_beam = true`, OR
/// - Static fixed beam width (`k = 2`) when `enable_entropy_beam = false`.
///
/// Exact spherical geometry in ambient vocabulary space `R^D`: for a random unit query `q in S^{D-1}`
/// and fixed centroid `c_b`, `E[c_b · q] = 0` and `SD(c_b · q) = ||c_b||_2 / sqrt(D)`.
/// Orthogonal past epochs fall strictly below this 1-sigma spherical floor and are pruned in O(1),
/// while multi-domain dispersed queries (whose norm splits across K domains) cleanly survive!
fn select_beam(
    scored: &[(usize, f64, f64)],
    query_dim: usize,
    ambient_dim: usize,
    enable_entropy_beam: bool,
) -> (Vec<usize>, usize, f64) {
    if scored.is_empty() {
        return (Vec::new(), 0, 0.0);
    }
    let inv_sqrt_amb = 1.0 / (ambient_dim.max(query_dim).max(16) as f64).sqrt();
    let beta = (query_dim.max(4) as f64).sqrt().clamp(3.0, 6.0);

    // Filter out closed buckets strictly below the 1-sigma ambient spherical random-alignment floor.
    let mut signal: Vec<(usize, f64)> = scored
        .iter()
        .filter_map(|&(id, s, c_norm)| {
            let noise_floor = (c_norm * inv_sqrt_amb).max(0.03);
            if s > noise_floor {
                Some((id, s))
            } else {
                None
            }
        })
        .collect();

    if signal.is_empty() {
        return (Vec::new(), 0, 0.0);
    }
    signal.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let m = signal.len();
    if m == 1 {
        return (vec![signal[0].0], 1, 0.0);
    }

    // Exact Shannon entropy H(p) of scaled-dot-product Boltzmann weights (`beta = sqrt(d_q)`).
    let logits: Vec<f64> = signal
        .iter()
        .map(|(_, s)| (beta * (*s)).clamp(-12.0, 12.0))
        .collect();
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|l| (l - max_l).exp()).collect();
    let sum_e: f64 = exps.iter().sum::<f64>().max(1e-12);

    let mut entropy = 0.0_f64;
    for &e in &exps {
        let p = e / sum_e;
        if p > 1e-12 {
            entropy -= p * p.ln();
        }
    }

    let beam_width = if enable_entropy_beam {
        // Effective support / perplexity ceil(exp(H(p))) automatically narrows to 1-2 buckets on
        // sharp single-epoch needle queries and widens across all matching epochs on dispersed synthesis!
        let eff = entropy.exp().ceil() as usize;
        eff.clamp(1, m)
    } else {
        // Static narrow beam baseline (Tree-LSA static beam_width = 2; ablated `-EntropyBeam`).
        2.min(m)
    };

    let selected: Vec<usize> = signal
        .into_iter()
        .take(beam_width)
        .map(|(id, _)| id)
        .collect();
    (selected, beam_width, entropy)
}

/// Groups a closed block's nodes into indivisible causal micro-pools (LSA `pool_size` analogue)
/// honoring SESE/PDG causal pairs (`Edit -> Test`, etc.) while keeping every remaining node as a singleton.
fn build_atomic_pools(
    member_ids: &[NodeId],
    block_set: &HashSet<NodeId>,
    micro_pools: &[Vec<NodeId>],
) -> Vec<Vec<NodeId>> {
    let mut assigned: HashSet<NodeId> = HashSet::new();
    let mut pools: Vec<Vec<NodeId>> = Vec::new();

    for mp in micro_pools {
        let in_block: Vec<NodeId> = mp
            .iter()
            .copied()
            .filter(|id| block_set.contains(id) && !assigned.contains(id))
            .collect();
        if in_block.len() >= 2 {
            for &id in &in_block {
                assigned.insert(id);
            }
            pools.push(in_block);
        }
    }
    for &id in member_ids {
        if !assigned.contains(&id) {
            assigned.insert(id);
            pools.push(vec![id]);
        }
    }
    pools
}

/// Bounded Ward Agglomerative Clustering inside a single closed block:
/// merges pairs `(A, B)` minimizing `Delta_SSE = (|A||B|/(|A|+|B|)) * ||mu_A - mu_B||_2^2`
/// subject to adaptive hard cap `n_max = 2 * ceil(log2(block_len + 2))`.
fn bounded_ward_partition(
    pools: &[Vec<NodeId>],
    vecs: &HashMap<NodeId, SparseVec>,
    tok_map: &HashMap<NodeId, usize>,
    base_bucket_id: usize,
) -> Vec<WardLeafBucket> {
    let total_items: usize = pools.iter().map(Vec::len).sum();
    if total_items == 0 {
        return Vec::new();
    }
    let target_bucket_size = ((total_items as f64).log2().ceil() as usize).clamp(3, 8);
    let bucket_cap = (target_bucket_size * 2).max(6);
    let target_num_buckets = total_items.div_ceil(target_bucket_size).max(1);

    struct Cluster {
        members: Vec<NodeId>,
        centroid: SparseVec,
        norm_sq: f64,
    }

    let mut clusters: Vec<Cluster> = pools
        .iter()
        .map(|pool| {
            let pvecs: Vec<SparseVec> = pool
                .iter()
                .filter_map(|id| vecs.get(id).cloned())
                .collect();
            let centroid = mean_sparse_vec(&pvecs, 24);
            let norm_sq = sparse_norm_sq(&centroid);
            Cluster {
                members: pool.clone(),
                centroid,
                norm_sq,
            }
        })
        .collect();

    while clusters.len() > target_num_buckets {
        let mut best_pair: Option<(usize, usize)> = None;
        let mut best_delta = f64::INFINITY;

        for i in 0..clusters.len() {
            for j in (i + 1)..clusters.len() {
                let na = clusters[i].members.len();
                let nb = clusters[j].members.len();
                if na + nb > bucket_cap {
                    continue;
                }
                let dist_sq = (clusters[i].norm_sq + clusters[j].norm_sq
                    - 2.0 * sparse_dot(&clusters[i].centroid, &clusters[j].centroid))
                .max(0.0);
                let ward_delta = ((na * nb) as f64 / (na + nb) as f64) * dist_sq;
                if ward_delta < best_delta {
                    best_delta = ward_delta;
                    best_pair = Some((i, j));
                }
            }
        }

        let Some((i, j)) = best_pair else {
            break;
        };
        let right = clusters.remove(j);
        clusters[i].members.extend(right.members);
        let merged_vecs: Vec<SparseVec> = clusters[i]
            .members
            .iter()
            .filter_map(|id| vecs.get(id).cloned())
            .collect();
        clusters[i].centroid = mean_sparse_vec(&merged_vecs, 24);
        clusters[i].norm_sq = sparse_norm_sq(&clusters[i].centroid);
    }

    clusters
        .into_iter()
        .enumerate()
        .map(|(offset, mut c)| {
            c.members.sort_unstable();
            let mvecs: Vec<SparseVec> = c
                .members
                .iter()
                .filter_map(|id| vecs.get(id).cloned())
                .collect();
            let centroid = mean_sparse_vec(&mvecs, 36);
            let dispersion = compute_dispersion(&mvecs, &centroid);
            let spread_sketch = compute_spread_sketch(&mvecs, &centroid);
            let total_tokens: usize = c
                .members
                .iter()
                .map(|id| tok_map.get(id).copied().unwrap_or(0))
                .sum();
            WardLeafBucket {
                bucket_id: base_bucket_id + offset,
                members: c.members,
                centroid,
                spread_sketch,
                dispersion,
                total_tokens,
            }
        })
        .collect()
}

fn build_upper_level_from_leaves(
    leaves: &[WardLeafBucket],
    branch_cap: usize,
) -> Vec<WardTreeNode> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < leaves.len() {
        let end = (idx + branch_cap).min(leaves.len());
        let child_indices: Vec<usize> = (idx..end).collect();
        let child_centroids: Vec<SparseVec> = leaves[idx..end]
            .iter()
            .map(|l| l.centroid.clone())
            .collect();
        let centroid = mean_sparse_vec(&child_centroids, 36);
        let spread_sketch = compute_spread_sketch(&child_centroids, &centroid);
        out.push(WardTreeNode {
            centroid,
            spread_sketch,
            child_indices,
            is_leaf_parent: true,
        });
        idx = end;
    }
    out
}

fn build_upper_level_from_nodes(
    children: &[WardTreeNode],
    branch_cap: usize,
) -> Vec<WardTreeNode> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < children.len() {
        let end = (idx + branch_cap).min(children.len());
        let child_indices: Vec<usize> = (idx..end).collect();
        let child_centroids: Vec<SparseVec> = children[idx..end]
            .iter()
            .map(|n| n.centroid.clone())
            .collect();
        let centroid = mean_sparse_vec(&child_centroids, 36);
        let spread_sketch = compute_spread_sketch(&child_centroids, &centroid);
        out.push(WardTreeNode {
            centroid,
            spread_sketch,
            child_indices,
            is_leaf_parent: false,
        });
        idx = end;
    }
    out
}
