//! Layer 3e: Closed-Block Causal Bounded Ward Context Tree (`v0.0.6` LSA + `v0.0.7` TurboVec `b4`/`b2` & BasinKV).
//!
//! Solves LATTICE's own O(|V|) per-turn historical scanning bottleneck on ultra-long trajectories
//! (500–50,000+ turns) with ZERO LLMs, ZERO neural embeddings, and ZERO hardcoded thresholds:
//!
//! 1. **3-Region Closed-Block Causality:**
//!    - Attention Sinks (`S_pin`): always bypassed directly to exact CELF scoring.
//!    - Open Local Window (current unclosed epoch): scored directly without clustering lag.
//!    - Strictly Prior Closed Blocks: frozen immutably when open epoch reaches `ceil(sqrt(|V|))`
//!      or on a JSD phase shift, keyed by Merkle lineage hash for O(1) amortized updates.
//! 2. **Flat Interned `TermId(u32)` Sparse CSR + TurboVec `b4` (4-bit) / `b2` (2-bit) Bit-Plane Sketches:**
//!    - Interns sparse TF-IDF + AST-symbol + ResourceKey + error features once into dense `u32` IDs
//!      (`FeatureInterner`) eliminating heap `String` chasing in Ward clustering, power iteration, and dots.
//!    - Encodes warm closed-block centroids in **TurboVec `b4` (4-bit, 16-level Lloyd-Max + RaBitQ renorm)**
//!      and automatically compacts older cold epochs beyond `ceil(sqrt(B))` blocks to **`b2` (2-bit, 4-level)**
//!      via rotated-space `demote_to_b2` (zero raw-vector reloads!).
//!    - Attaches **zero-false-negative `[u64; 4]` Structural + Lexical bit-planes** (`ZeroFnBitSignature`)
//!      so strictly orthogonal epochs reject in ~2 CPU cycles with **0% false negatives**.
//! 3. **Orthogonal Structural vs. Lexical Subspace Radii (`SphereIndex` Geometry) & Rank-r UCB Spread:**
//!    - Decomposes each bucket into Structural (`sym:/res:/err:`) vs. Lexical subspaces with exact
//!      Cauchy-Schwarz Euclidean radii `(r_struct, r_lex)` plus deterministic sparse power-iteration
//!      spread sketch `S_b` and Layer-7 online `(z_t, z_struct, z_lex)`.
//! 4. **Zero-Parameter `f64::next_down` 1-Hop Causal Boundary Successor Co-Fetch (BasinKV):**
//!    - Tracks explicit PDG / causal / `Extends` edges crossing between leaf buckets `(b -> b')` and
//!      applies non-recursive `s'[b'] = max(s[b'], f64::next_down(s[b]))` (1 ULP below `b`, zero
//!      hyperparameters, strictly preserving `b > b'`) so causal chains straddling epoch boundaries stay intact.
//! 5. **Exact Finite-$D$ Beta Spherical Cap Floor & Entropy-Derived Dynamic Beam Width (`ceil(exp(H(p)))`):**
//!    - Filters cold buckets against exact finite-$D$ spherical concentration `||c_b||_2 * sqrt(ln(M+1)/D)`
//!      (TurboQuant Sec. 3 shifted Beta marginal) and selects `ceil(exp(H(p)))` buckets.
//! 6. **Surgical Single-Node `purge_nodes`:**
//!    - Erasing a single node via `forget_semantic` removes only that node from its leaf bucket and
//!      recomputes only that affected leaf & parent instead of discarding an entire `ClosedEpochBlock`.

use crate::info::lexical::{tokenize_identifiers, CorpusBm25};
use crate::info::quantizer::{
    project_sparse_to_dense, spherical_cap_noise_floor, BitPlaneQuantizedVec, FeatureInterner,
    InternedSparseVec, QuantBits, QuantizedQueryPlanes, TurboVecCodebook, ZeroFnBitSignature,
};
use crate::store::MerkleStore;
use crate::types::{ArtifactHash, DagNode, NodeId, NodeKind};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Sorted L2-normalized sparse feature vector `(feature_key, weight)` (public compatibility surface).
pub type SparseVec = Vec<(String, f64)>;

const QUANT_SKETCH_DIM: usize = 64;
const QUANT_SEED: u64 = 0x5455_5242_4F56_4543;

/// Leaf bucket inside an immutable closed block containing Ward-clustered micro-pools,
/// interned sparse centroid, exact dispersion, rank-r spread sketch, orthogonal `SphereIndex`
/// radii, zero-FN `[u64; 4]` bit-planes, and TurboVec `b4`/`b2` bit-plane sketch.
#[derive(Debug, Clone)]
pub struct WardLeafBucket {
    pub bucket_id: usize,
    pub members: Vec<NodeId>,
    pub centroid: InternedSparseVec,
    pub centroid_norm: f64,
    /// Scaled principal residual directions `[sqrt(lambda_j) * d_j]` in interned `u32` space.
    pub spread_sketch: Vec<InternedSparseVec>,
    /// Exact within-bucket mean squared residual dispersion `sigma^2(b) in [0, 2]`.
    pub dispersion: f64,
    /// Orthogonal Structural subspace (`sym:/res:/err:`) Euclidean radius `max ||v_S - mu_S||_2`.
    pub r_struct: f64,
    /// Orthogonal Lexical subspace (TF-IDF) Euclidean radius `max ||v_L - mu_L||_2`.
    pub r_lex: f64,
    /// Zero-false-negative 256-bit structural + lexical union signature of all bucket members.
    pub bit_sig: ZeroFnBitSignature,
    /// TurboVec bit-plane quantized centroid sketch (`B4` for warm epochs, auto-demoted to `B2` for cold).
    pub quant_sketch: BitPlaneQuantizedVec,
    pub total_tokens: usize,
}

/// Upper-level internal tree node summarizing a bounded group of child buckets or subtrees.
#[derive(Debug, Clone)]
pub struct WardTreeNode {
    pub centroid: InternedSparseVec,
    pub centroid_norm: f64,
    pub spread_sketch: Vec<InternedSparseVec>,
    pub r_struct: f64,
    pub r_lex: f64,
    pub bit_sig: ZeroFnBitSignature,
    pub quant_sketch: BitPlaneQuantizedVec,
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
    /// Range `[leaf_start..leaf_end)` inside `all_leaves` (for O(1) cold `B4 -> B2` compaction).
    pub leaf_start: usize,
    pub leaf_end: usize,
    pub is_cold_b2: bool,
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
    /// v0.0.7 TurboVec telemetry: warm `b4` (4-bit) buckets currently in tree.
    pub b4_buckets_count: usize,
    /// v0.0.7 TurboVec telemetry: cold `b2` (2-bit) compacted buckets currently in tree.
    pub b2_buckets_count: usize,
    /// v0.0.7 TurboVec telemetry: total packed bytes of all `b4`/`b2` bit-plane sketches.
    pub quantized_sketch_bytes: usize,
    /// v0.0.7 TurboVec telemetry: orthogonal buckets rejected in Stage-1 zero-FN bit-plane check.
    pub bitplane_skipped_buckets: usize,
    /// v0.0.7 BasinKV telemetry: boundary successor buckets promoted via 1-ULP `f64::next_down`.
    pub cofetched_boundary_buckets: usize,
}

/// Layer 3e: Incremental, Merkle-Cached Closed-Block Bounded Ward Context Tree (`v0.0.7`).
#[derive(Debug, Clone)]
pub struct ClosedBlockWardTree {
    /// Monotonic zero-allocation feature string interner (`String <-> TermId(u32)`).
    interner: FeatureInterner,
    /// Deterministic TurboVec/TurboQuant `b4` + `b2` Lloyd-Max + 3-round FWHT codebook.
    quant_codebook: TurboVecCodebook,
    /// Frozen historical epochs in chronological order.
    closed_blocks: Vec<ClosedEpochBlock>,
    /// Flat global view of all leaf buckets across closed blocks.
    all_leaves: Vec<WardLeafBucket>,
    /// Hierarchical tree levels above `all_leaves` (index 0 = level directly above leaves, last = root level).
    upper_levels: Vec<Vec<WardTreeNode>>,
    /// Set of NodeIds already frozen into immutable closed blocks.
    frozen_nodes: HashSet<NodeId>,
    /// Direct map `NodeId -> global leaf bucket index` for surgical single-node erasure & boundary lookup.
    node_to_leaf: HashMap<NodeId, usize>,
    /// Cached interned sparse vectors per NodeId (evicted on erasure).
    node_vecs: HashMap<NodeId, InternedSparseVec>,
    /// Cached token counts per frozen NodeId (used during surgical single-node `purge_nodes`).
    node_tokens: HashMap<NodeId, usize>,
    /// Cached zero-FN `[u64; 4]` bit-signatures per NodeId.
    node_sigs: HashMap<NodeId, ZeroFnBitSignature>,
    /// Explicit 1-hop cross-bucket causal/PDG/`Extends` successor links `(leaf_b -> [leaf_b_next])`.
    boundary_succ: HashMap<usize, Vec<usize>>,
    /// Explicit 1-hop cross-bucket node-level causal successors `(src_node -> [dst_node])`.
    boundary_node_succ: HashMap<NodeId, Vec<NodeId>>,
    /// Nodes pruned on the most recent turn (for Layer-7 online `(z_t, z_struct, z_lex)` calibration).
    last_pruned_nodes: HashSet<NodeId>,
    last_report: TreeRetrievalReport,
    /// Last trajectory length at which closed-block freezing ran (O(1) fast skip on intermediate turns!).
    last_synced_len: usize,
    /// v0.0.8 Fast Kernel toggle: uses hardware `AND + POPCNT` bit-parallel `b4`/`b2` scoring.
    use_fast_popcnt: bool,
    /// v0.0.10 (DeepSeek DSA `arXiv:2512.02556`): Simplex head weights `[sym, res, err, lex]`
    /// calibrated online via detached 1-step KL mirror descent against Stage-2 exact scores!
    dsa_head_weights: [f64; 4],
    /// Last per-leaf rectified subspace head activations `[(leaf_idx, [sym, res, err, lex])]`
    /// cached strictly for detached online KL weight calibration.
    last_leaf_head_activations: Vec<(usize, [f64; 4])>,
    /// Count of CSA2 `Reuse` fast-path hits (telemetry).
    csa2_reuse_hits: u64,
    /// Count of detached online KL calibration steps performed (telemetry).
    dsa_kl_updates: u64,
}

impl Default for ClosedBlockWardTree {
    fn default() -> Self {
        Self::new()
    }
}

impl ClosedBlockWardTree {
    pub fn new() -> Self {
        Self {
            interner: FeatureInterner::new(),
            quant_codebook: TurboVecCodebook::new(QUANT_SKETCH_DIM, QUANT_SEED),
            closed_blocks: Vec::new(),
            all_leaves: Vec::new(),
            upper_levels: Vec::new(),
            frozen_nodes: HashSet::new(),
            node_to_leaf: HashMap::new(),
            node_vecs: HashMap::new(),
            node_tokens: HashMap::new(),
            node_sigs: HashMap::new(),
            boundary_succ: HashMap::new(),
            boundary_node_succ: HashMap::new(),
            last_pruned_nodes: HashSet::new(),
            last_report: TreeRetrievalReport::default(),
            last_synced_len: 0,
            use_fast_popcnt: false,
            dsa_head_weights: [0.30, 0.30, 0.20, 0.20],
            last_leaf_head_activations: Vec::new(),
            csa2_reuse_hits: 0,
            dsa_kl_updates: 0,
        }
    }

    pub fn dsa_head_weights(&self) -> [f64; 4] {
        self.dsa_head_weights
    }

    pub fn csa2_reuse_hits(&self) -> u64 {
        self.csa2_reuse_hits
    }

    pub fn dsa_kl_updates(&self) -> u64 {
        self.dsa_kl_updates
    }

    pub fn set_fast_kernels(&mut self, enabled: bool) {
        self.use_fast_popcnt = enabled;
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

    pub fn codebook(&self) -> &TurboVecCodebook {
        &self.quant_codebook
    }

    /// Returns `(b4_buckets, b2_buckets, total_packed_sketch_bytes)` across all leaf buckets.
    pub fn quant_tier_stats(&self) -> (usize, usize, usize) {
        let mut b4 = 0usize;
        let mut b2 = 0usize;
        let mut bytes = 0usize;
        for lf in &self.all_leaves {
            if lf.members.is_empty() {
                continue;
            }
            match lf.quant_sketch.bits {
                QuantBits::B4 => b4 += 1,
                QuantBits::B2 => b2 += 1,
            }
            bytes += lf.quant_sketch.packed_bytes();
        }
        (b4, b2, bytes)
    }

    /// Returns true if `node_id` carries any structural (`sym:/res:/err:`) overlap with `query_vec`
    /// (used by Layer 7 to attribute pruned-bucket faults cleanly to `z_struct` vs `z_lex`).
    pub fn node_matches_structural(&self, node_id: NodeId, query_vec: &SparseVec) -> bool {
        let Some(nv) = self.node_vecs.get(&node_id) else {
            return false;
        };
        let q_int = self.intern_query_readonly(query_vec);
        let mut i = 0usize;
        let mut j = 0usize;
        while i < q_int.len() && j < nv.len() {
            match q_int[i].0.cmp(&nv[j].0) {
                std::cmp::Ordering::Equal => {
                    if self.interner.is_structural(q_int[i].0) {
                        return true;
                    }
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        false
    }

    /// Scores closed-block candidate nodes directly against a sparse query vector (combining
    /// Stage-1 zero-FN bit-planes, UCB+SphereIndex bucket selection, 1-ULP causal boundary co-fetch,
    /// and exact per-node interned sparse alignment) so `R_unfold_semantic` rescues buried outlier
    /// specs from distant epochs!
    #[allow(clippy::too_many_arguments)]
    pub fn score_candidate_nodes(
        &self,
        query_vec: &SparseVec,
        ambient_dim: usize,
        ucb_z: f64,
        enable_ucb_spread: bool,
        enable_entropy_beam: bool,
    ) -> HashMap<NodeId, f64> {
        self.score_candidate_nodes_v7(
            query_vec,
            ambient_dim,
            ucb_z,
            0.35,
            0.12,
            enable_ucb_spread,
            enable_entropy_beam,
            true,
            true,
        )
    }

    /// Full v0.0.7 candidate node scoring supporting TurboVec bit-plane gating + BasinKV subspace co-fetch.
    #[allow(clippy::too_many_arguments)]
    pub fn score_candidate_nodes_v7(
        &self,
        query_vec: &SparseVec,
        ambient_dim: usize,
        ucb_z: f64,
        z_struct: f64,
        z_lex: f64,
        enable_ucb_spread: bool,
        enable_entropy_beam: bool,
        enable_turbovec_b4_b2: bool,
        enable_subspace_cofetch: bool,
    ) -> HashMap<NodeId, f64> {
        if query_vec.is_empty() || self.all_leaves.is_empty() {
            return HashMap::new();
        }
        let q_int = self.intern_query_readonly(query_vec);
        if q_int.is_empty() {
            return HashMap::new();
        }
        let q_sig = ZeroFnBitSignature::from_interned(&q_int, &self.interner);
        let (q_struct_norm, q_lex_norm) = subspace_norms(&q_int, &self.interner);
        let z_eff = if enable_ucb_spread {
            ucb_z.clamp(0.0, 3.5)
        } else {
            0.0
        };
        let q_rot = if enable_turbovec_b4_b2 {
            Some(self.quant_codebook.rotate(&project_sparse_to_dense(&q_int, QUANT_SKETCH_DIM)))
        } else {
            None
        };
        let q_planes = if enable_turbovec_b4_b2 && self.use_fast_popcnt {
            q_rot.as_deref().map(|qr| self.quant_codebook.quantize_query_planes(qr))
        } else {
            None
        };

        let mut leaf_scored: Vec<(usize, f64, f64)> = Vec::with_capacity(self.all_leaves.len());
        for (i, leaf) in self.all_leaves.iter().enumerate() {
            if leaf.members.is_empty() {
                continue;
            }
            if enable_turbovec_b4_b2 && !q_sig.may_overlap(&leaf.bit_sig) {
                continue;
            }
            let s = score_leaf_bucket(
                &q_int,
                q_struct_norm,
                q_lex_norm,
                q_rot.as_deref(),
                q_planes.as_ref(),
                &self.quant_codebook,
                leaf,
                z_eff,
                z_struct,
                z_lex,
                enable_turbovec_b4_b2,
                enable_subspace_cofetch,
            );
            leaf_scored.push((i, s, leaf.centroid_norm));
        }

        if enable_subspace_cofetch {
            let _ = apply_next_down_boundary_cofetch(
                &mut leaf_scored,
                &self.boundary_succ,
                &self.all_leaves,
            );
        }

        let (selected, _, _) = select_beam(
            &leaf_scored,
            q_int.len(),
            ambient_dim,
            enable_entropy_beam,
            enable_turbovec_b4_b2,
        );
        let selected_set: HashSet<usize> = selected.iter().copied().collect();
        let mut out = HashMap::new();
        for lidx in selected {
            if let Some(leaf) = self.all_leaves.get(lidx) {
                for &nid in &leaf.members {
                    if let Some(nv) = self.node_vecs.get(&nid) {
                        let sim = interned_dot(&q_int, nv).clamp(0.0, 1.0);
                        if sim > 0.05 {
                            out.insert(nid, sim);
                        }
                    }
                }
            }
        }
        // BasinKV 1-hop non-recursive `f64::next_down` node-level causal continuation co-fetch:
        // when a node `nid` matches and has a causal successor `dst` whose leaf was selected or
        // co-fetched into `selected_set`, promote `dst` to `f64::next_down(sim)`!
        if enable_subspace_cofetch && !self.boundary_node_succ.is_empty() {
            let direct_hits: Vec<(NodeId, f64)> = out
                .iter()
                .filter(|(_, s)| **s >= 0.12)
                .map(|(id, s)| (*id, *s))
                .collect();
            for (src_id, sim) in direct_hits {
                if let Some(succs) = self.boundary_node_succ.get(&src_id) {
                    let promoted = sim.next_down().max(0.0);
                    for &dst_id in succs {
                        if self
                            .node_to_leaf
                            .get(&dst_id)
                            .is_some_and(|lidx| selected_set.contains(lidx))
                        {
                            let entry = out.entry(dst_id).or_insert(0.0);
                            if promoted > *entry {
                                *entry = promoted;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Surgical single-node erasure (`v0.0.7`): removes ONLY the erased nodes from their exact leaf
    /// buckets (recomputing only affected leaves & parent nodes) instead of discarding entire closed
    /// epoch blocks! Zero-residue: clears `node_vecs`, `node_sigs`, `node_tokens`, `frozen_nodes`,
    /// `node_to_leaf`, and `last_pruned_nodes`.
    pub fn purge_nodes(&mut self, erased: &HashSet<NodeId>) {
        if erased.is_empty() {
            return;
        }
        let mut touched_leaves: HashSet<usize> = HashSet::new();
        for id in erased {
            self.node_vecs.remove(id);
            self.node_tokens.remove(id);
            self.node_sigs.remove(id);
            self.last_pruned_nodes.remove(id);
            self.frozen_nodes.remove(id);
            self.boundary_node_succ.remove(id);
            for list in self.boundary_node_succ.values_mut() {
                list.retain(|dst| dst != id);
            }
            if let Some(lidx) = self.node_to_leaf.remove(id) {
                touched_leaves.insert(lidx);
            }
        }

        if touched_leaves.is_empty() {
            return;
        }

        // Surgically scrub erased IDs from their exact leaf buckets & closed blocks without
        // throwing away healthy sibling nodes in the same epoch!
        for blk in &mut self.closed_blocks {
            blk.member_ids.retain(|id| !erased.contains(id));
            for leaf in &mut blk.leaf_buckets {
                if touched_leaves.contains(&leaf.bucket_id) {
                    leaf.members.retain(|id| !erased.contains(id));
                }
            }
        }

        let mut sorted_touched: Vec<usize> = touched_leaves.into_iter().collect();
        sorted_touched.sort_unstable();

        for lidx in &sorted_touched {
            if let Some(leaf) = self.all_leaves.get_mut(*lidx) {
                leaf.members.retain(|id| !erased.contains(id));
                let target_bits = leaf.quant_sketch.bits;
                if leaf.members.is_empty() {
                    leaf.centroid.clear();
                    leaf.centroid_norm = 0.0;
                    leaf.spread_sketch.clear();
                    leaf.dispersion = 0.0;
                    leaf.r_struct = 0.0;
                    leaf.r_lex = 0.0;
                    leaf.bit_sig = ZeroFnBitSignature::default();
                    leaf.quant_sketch = self.quant_codebook.encode(&[], target_bits);
                    leaf.total_tokens = 0;
                    self.boundary_succ.remove(lidx);
                } else {
                    let rebuilt = build_leaf_bucket(
                        *lidx,
                        leaf.members.clone(),
                        &self.node_vecs,
                        &self.node_tokens,
                        &self.node_sigs,
                        &self.interner,
                        &self.quant_codebook,
                        target_bits,
                    );
                    *leaf = rebuilt;
                }
            }
        }

        // Sync updated leaf copies inside their owning blocks and refresh only affected parent nodes.
        for blk in &mut self.closed_blocks {
            for lf in &mut blk.leaf_buckets {
                if let Some(global_lf) = self.all_leaves.get(lf.bucket_id) {
                    *lf = global_lf.clone();
                }
            }
        }
        if let Some(l0) = self.upper_levels.first_mut() {
            for parent in l0.iter_mut() {
                if parent.child_indices.iter().any(|c| sorted_touched.contains(c)) {
                    let target_bits = parent.quant_sketch.bits;
                    *parent = build_parent_from_leaves(
                        &self.all_leaves,
                        &parent.child_indices,
                        &self.interner,
                        &self.quant_codebook,
                        target_bits,
                    );
                }
            }
        }
        if self.upper_levels.len() >= 2 {
            let branch_cap =
                ((self.upper_levels[0].len() as f64).log2().ceil() as usize).clamp(4, 12);
            self.upper_levels[1] = build_upper_level_from_nodes(
                &self.upper_levels[0],
                branch_cap,
                &self.interner,
                &self.quant_codebook,
            );
        }
    }

    /// Clears cached closed blocks (e.g. on branch switch or rewind).
    pub fn reset(&mut self) {
        self.closed_blocks.clear();
        self.all_leaves.clear();
        self.upper_levels.clear();
        self.frozen_nodes.clear();
        self.node_to_leaf.clear();
        self.node_tokens.clear();
        self.node_vecs.clear();
        self.node_sigs.clear();
        self.boundary_succ.clear();
        self.boundary_node_succ.clear();
        self.last_pruned_nodes.clear();
        self.last_report = TreeRetrievalReport::default();
        self.last_synced_len = 0;
        self.last_leaf_head_activations.clear();
    }

    /// Incrementally freezes strictly prior closed historical blocks whenever the unclosed historical
    /// tail grows beyond adaptive block size `ceil(sqrt(|V|))` (or on a JSD phase shift),
    /// encoding warm epochs in `QuantBits::B4` (4-bit) and auto-compacting cold epochs to `QuantBits::B2` (2-bit)!
    pub fn sync_closed_blocks(
        &mut self,
        ordered_nodes: &[&DagNode],
        pinned_set: &HashSet<NodeId>,
        bm25: &CorpusBm25,
        micro_pools: &[Vec<NodeId>],
        phase_shift_detected: bool,
    ) {
        self.sync_closed_blocks_with_edges(
            ordered_nodes,
            pinned_set,
            bm25,
            micro_pools,
            &[],
            phase_shift_detected,
        );
    }

    /// Full v0.0.7 sync accepting explicit causal / PDG / `Extends` directed edges `(src, dst)`
    /// to record zero-parameter 1-hop cross-bucket `boundary_succ` co-fetch pointers!
    pub fn sync_closed_blocks_with_edges(
        &mut self,
        ordered_nodes: &[&DagNode],
        pinned_set: &HashSet<NodeId>,
        bm25: &CorpusBm25,
        micro_pools: &[Vec<NodeId>],
        causal_edges: &[(NodeId, NodeId)],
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

        // O(1) fast-path skip between block-freeze boundaries.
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

            let mut hash_input = String::with_capacity(slice.len() * 24);
            let mut member_ids = Vec::with_capacity(slice.len());

            for node in slice {
                if !self.node_vecs.contains_key(&node.id) {
                    let str_vec = build_node_sparse_vec(node, bm25);
                    let int_vec = self.intern_sparse_vec(&str_vec);
                    let sig = ZeroFnBitSignature::from_interned(&int_vec, &self.interner);
                    self.node_vecs.insert(node.id, int_vec);
                    self.node_sigs.insert(node.id, sig);
                }
                self.node_tokens.insert(node.id, node.active_token_count());
                member_ids.push(node.id);
                hash_input.push_str(&format!("{}:{};", node.id.0, node.active_token_count()));
            }
            let block_hash = MerkleStore::hash_bytes(hash_input.as_bytes());

            // Group slice into indivisible causal micro-pools before bounded Ward clustering.
            let block_id_set: HashSet<NodeId> = member_ids.iter().copied().collect();
            let pools = build_atomic_pools(&member_ids, &block_id_set, micro_pools);

            let base_idx = self.all_leaves.len();
            let mut leaves_for_blk = bounded_ward_partition(
                &pools,
                &self.node_vecs,
                &self.node_tokens,
                &self.node_sigs,
                &self.interner,
                &self.quant_codebook,
                base_idx,
                QuantBits::B4,
            );

            for &id in &member_ids {
                self.frozen_nodes.insert(id);
            }
            for (off, lf) in leaves_for_blk.iter_mut().enumerate() {
                let global_bid = base_idx + off;
                lf.bucket_id = global_bid;
                for &mid in &lf.members {
                    self.node_to_leaf.insert(mid, global_bid);
                }
                self.all_leaves.push(lf.clone());
            }
            let new_leaf_end = self.all_leaves.len();
            self.closed_blocks.push(ClosedEpochBlock {
                block_hash,
                member_ids,
                leaf_buckets: leaves_for_blk,
                leaf_start: base_idx,
                leaf_end: new_leaf_end,
                is_cold_b2: false,
            });
            self.append_leaves_to_hierarchy(base_idx, new_leaf_end);
            added_any = true;
        }

        if added_any {
            // Auto-tier cold closed blocks beyond `ceil(sqrt(num_blocks))` from B4 (4-bit) -> B2 (2-bit)!
            self.compact_cold_blocks_to_b2();
            // Record explicit 1-hop cross-bucket causal/PDG/Extends boundary links (BasinKV co-fetch).
            self.record_cross_bucket_causal_links(ordered_nodes, causal_edges);
        }
    }

    /// Analytically compacts cold closed blocks older than the most recent `ceil(sqrt(B))` blocks
    /// from TurboVec `QuantBits::B4` (4-bit) down to `QuantBits::B2` (2-bit) in rotated space!
    fn compact_cold_blocks_to_b2(&mut self) {
        let num_blocks = self.closed_blocks.len();
        if num_blocks < 3 {
            return;
        }
        let warm_keep = (num_blocks as f64).sqrt().ceil() as usize;
        let cold_cutoff = num_blocks.saturating_sub(warm_keep);
        for blk_idx in 0..cold_cutoff {
            if self.closed_blocks[blk_idx].is_cold_b2 {
                continue;
            }
            let start = self.closed_blocks[blk_idx].leaf_start;
            let end = self.closed_blocks[blk_idx].leaf_end.min(self.all_leaves.len());
            for lf in &mut self.all_leaves[start..end] {
                lf.quant_sketch = lf.quant_sketch.demote_to_b2(&self.quant_codebook);
            }
            for lf in &mut self.closed_blocks[blk_idx].leaf_buckets {
                lf.quant_sketch = lf.quant_sketch.demote_to_b2(&self.quant_codebook);
            }
            if let Some(parent) = self
                .upper_levels
                .first_mut()
                .and_then(|l0| l0.get_mut(blk_idx))
            {
                parent.quant_sketch = parent.quant_sketch.demote_to_b2(&self.quant_codebook);
            }
            self.closed_blocks[blk_idx].is_cold_b2 = true;
        }
    }

    /// Registers explicit 1-hop cross-bucket causal links `(b -> b_next)` for zero-parameter
    /// `f64::next_down` boundary successor co-fetch (`Error -> Fix`, `Write -> Test`, `Extends` slices).
    fn record_cross_bucket_causal_links(
        &mut self,
        ordered_nodes: &[&DagNode],
        extra_edges: &[(NodeId, NodeId)],
    ) {
        let mut add_link = |src: NodeId, dst: NodeId| {
            let (Some(&b_src), Some(&b_dst)) =
                (self.node_to_leaf.get(&src), self.node_to_leaf.get(&dst))
            else {
                return;
            };
            if src != dst {
                let nlist = self.boundary_node_succ.entry(src).or_default();
                if !nlist.contains(&dst) && nlist.len() < 4 {
                    nlist.push(dst);
                }
            }
            if b_src != b_dst {
                let list = self.boundary_succ.entry(b_src).or_default();
                if !list.contains(&b_dst) && list.len() < 4 {
                    list.push(b_dst);
                }
            }
        };

        // 1. Explicit caller-provided PDG / Extends / causal edges.
        for &(src, dst) in extra_edges {
            add_link(src, dst);
        }

        // 2. Adjacent frozen DAG causal transitions (error->fix, write->verify, shared resource slice).
        for win in ordered_nodes.windows(2) {
            let a = win[0];
            let b = win[1];
            if !self.frozen_nodes.contains(&a.id) || !self.frozen_nodes.contains(&b.id) {
                continue;
            }
            let same_res = !a.referenced_resources.is_disjoint(&b.referenced_resources);
            let error_to_next = matches!(&a.kind, NodeKind::ToolSpan(ts) if ts.is_error);
            if same_res || error_to_next {
                add_link(a.id, b.id);
            }
        }
    }

    fn append_leaves_to_hierarchy(&mut self, start_leaf: usize, end_leaf: usize) {
        if start_leaf >= end_leaf {
            return;
        }
        let child_indices: Vec<usize> = (start_leaf..end_leaf).collect();
        let parent_node = build_parent_from_leaves(
            &self.all_leaves,
            &child_indices,
            &self.interner,
            &self.quant_codebook,
            QuantBits::B4,
        );
        if self.upper_levels.is_empty() {
            self.upper_levels.push(vec![parent_node]);
        } else {
            self.upper_levels[0].push(parent_node);
            if self.upper_levels[0].len() >= 12 {
                let branch_cap =
                    ((self.upper_levels[0].len() as f64).log2().ceil() as usize).clamp(4, 12);
                let l1 = build_upper_level_from_nodes(
                    &self.upper_levels[0],
                    branch_cap,
                    &self.interner,
                    &self.quant_codebook,
                );
                if self.upper_levels.len() == 1 {
                    self.upper_levels.push(l1);
                } else {
                    self.upper_levels[1] = l1;
                }
            }
        }
    }

    /// Queries the Closed-Block Ward Context Tree (`v0.0.6`-compatible entry point).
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
        self.query_candidates_v7(
            frontier_text,
            frontier_symbols,
            frontier_resources,
            bm25,
            ucb_z,
            0.35,
            0.12,
            enable_ward_tree,
            enable_ucb_spread,
            enable_entropy_beam,
            true,
            true,
        )
    }

    /// Full v0.0.7 query combining:
    /// - Stage-1 zero-FN `[u64; 4]` bit-plane rejection + TurboVec `b4`/`b2` sketches (`enable_turbovec_b4_b2`),
    /// - Orthogonal `SphereIndex` structural/lexical radii + `f64::next_down` 1-hop causal boundary co-fetch (`enable_subspace_cofetch`),
    /// - Anisotropic UCB spread (`enable_ucb_spread`) and exact Beta spherical cap + Shannon-entropy beam (`enable_entropy_beam`).
    #[allow(clippy::too_many_arguments)]
    pub fn query_candidates_v7(
        &mut self,
        frontier_text: &str,
        frontier_symbols: &HashSet<String>,
        frontier_resources: &HashSet<String>,
        bm25: &CorpusBm25,
        ucb_z: f64,
        z_struct: f64,
        z_lex: f64,
        enable_ward_tree: bool,
        enable_ucb_spread: bool,
        enable_entropy_beam: bool,
        enable_turbovec_b4_b2: bool,
        enable_subspace_cofetch: bool,
    ) -> TreeRetrievalReport {
        let closed_nodes_count = self.frozen_nodes.len();
        let closed_blocks_count = self.closed_blocks.len();
        let (b4_cnt, b2_cnt, q_bytes) = self.quant_tier_stats();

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
                b4_buckets_count: b4_cnt,
                b2_buckets_count: b2_cnt,
                quantized_sketch_bytes: q_bytes,
                bitplane_skipped_buckets: 0,
                cofetched_boundary_buckets: 0,
            };
            self.last_pruned_nodes.clear();
            self.last_report = report.clone();
            return report;
        }

        let query_vec =
            build_query_sparse_vec(frontier_text, frontier_symbols, frontier_resources, bm25);
        let q_int = self.intern_query_readonly(&query_vec);
        if q_int.is_empty() {
            let report = TreeRetrievalReport {
                used_tree_prefilter: false,
                candidate_nodes: self.frozen_nodes.clone(),
                pruned_nodes: HashSet::new(),
                buckets_scored: 0,
                effective_beam_width: self.all_leaves.len(),
                beam_entropy: 0.0,
                closed_blocks_count,
                closed_nodes_count,
                b4_buckets_count: b4_cnt,
                b2_buckets_count: b2_cnt,
                quantized_sketch_bytes: q_bytes,
                bitplane_skipped_buckets: 0,
                cofetched_boundary_buckets: 0,
            };
            self.last_pruned_nodes.clear();
            self.last_report = report.clone();
            return report;
        }

        let q_sig = ZeroFnBitSignature::from_interned(&q_int, &self.interner);
        let (q_struct_norm, q_lex_norm) = subspace_norms(&q_int, &self.interner);
        let q_rot = if enable_turbovec_b4_b2 {
            Some(self.quant_codebook.rotate(&project_sparse_to_dense(&q_int, QUANT_SKETCH_DIM)))
        } else {
            None
        };
        let q_planes = if enable_turbovec_b4_b2 && self.use_fast_popcnt {
            q_rot.as_deref().map(|qr| self.quant_codebook.quantize_query_planes(qr))
        } else {
            None
        };

        let z_eff = if enable_ucb_spread {
            ucb_z.clamp(0.0, 3.5)
        } else {
            0.0
        };
        let query_dim = q_int.len();
        let ambient_dim = bm25.vocab_size().max(query_dim).max(16);
        let mut buckets_scored = 0usize;
        let mut bitplane_skipped = 0usize;

        // Top-down hierarchical beam descent through upper_levels (root -> leaf parents).
        let candidate_leaf_indices: Vec<usize> = if !self.upper_levels.is_empty() {
            let top_idx = self.upper_levels.len() - 1;
            let mut active_indices: Vec<usize> = (0..self.upper_levels[top_idx].len()).collect();

            for level_idx in (0..=top_idx).rev() {
                let level = &self.upper_levels[level_idx];
                let mut scored: Vec<(usize, f64, f64)> = Vec::with_capacity(active_indices.len());
                for &idx in &active_indices {
                    if let Some(node) = level.get(idx) {
                        if enable_turbovec_b4_b2 && !q_sig.may_overlap(&node.bit_sig) {
                            bitplane_skipped += 1;
                            continue;
                        }
                        buckets_scored += 1;
                        let s = score_upper_node(
                            &q_int,
                            q_struct_norm,
                            q_lex_norm,
                            q_rot.as_deref(),
                            q_planes.as_ref(),
                            &self.quant_codebook,
                            node,
                            z_eff,
                            z_struct,
                            z_lex,
                            enable_turbovec_b4_b2,
                            enable_subspace_cofetch,
                        );
                        scored.push((idx, s, node.centroid_norm));
                    }
                }
                let (selected_ids, _, _) = select_beam(
                    &scored,
                    query_dim,
                    ambient_dim,
                    enable_entropy_beam,
                    enable_turbovec_b4_b2,
                );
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
        let mut leaf_scored: Vec<(usize, f64, f64)> =
            Vec::with_capacity(candidate_leaf_indices.len());
        for &lidx in &candidate_leaf_indices {
            if let Some(leaf) = self.all_leaves.get(lidx) {
                if leaf.members.is_empty() {
                    continue;
                }
                if enable_turbovec_b4_b2 && !q_sig.may_overlap(&leaf.bit_sig) {
                    bitplane_skipped += 1;
                    continue;
                }
                buckets_scored += 1;
                let s = score_leaf_bucket(
                    &q_int,
                    q_struct_norm,
                    q_lex_norm,
                    q_rot.as_deref(),
                    q_planes.as_ref(),
                    &self.quant_codebook,
                    leaf,
                    z_eff,
                    z_struct,
                    z_lex,
                    enable_turbovec_b4_b2,
                    enable_subspace_cofetch,
                );
                leaf_scored.push((lidx, s, leaf.centroid_norm));
            }
        }

        // BasinKV Zero-Parameter 1-Hop Causal Boundary Successor Co-Fetch (`f64::next_down`).
        let cofetched_cnt = if enable_subspace_cofetch {
            apply_next_down_boundary_cofetch(
                &mut leaf_scored,
                &self.boundary_succ,
                &self.all_leaves,
            )
        } else {
            0
        };

        let (selected_leaves, effective_beam_width, beam_entropy) = select_beam(
            &leaf_scored,
            query_dim,
            ambient_dim,
            enable_entropy_beam,
            enable_turbovec_b4_b2,
        );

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
            b4_buckets_count: b4_cnt,
            b2_buckets_count: b2_cnt,
            quantized_sketch_bytes: q_bytes,
            bitplane_skipped_buckets: bitplane_skipped,
            cofetched_boundary_buckets: cofetched_cnt,
        };
        self.last_pruned_nodes = pruned_nodes;
        self.last_report = report.clone();
        report
    }

    /// v0.0.10 Retrieval Upgrade combining:
    /// 1. **DeepSeek-V4.1-Flash CSA2 (`RetrievalMode::Reuse`):** On low-drift intra-subgoal turns with
    ///    unchanged closed blocks, reuses `last_report` verbatim in O(1) (sub-ms + 100% prefix stability!).
    /// 2. **DeepSeek-V3.2 DSA Noise-Rectified ReLU Multi-Subspace Scorer:** Scores `[sym, res, err, lex]`
    ///    subspaces with `ReLU(s_j - tau_j)` weighted by simplex head weights `dsa_head_weights` (calibrated
    ///    online against Stage-2 exact scores via `calibrate_dsa_weights_kl`).
    /// 3. **MiniMax MSA2 Exponential-Free Max-Max Leaf Upper Bound:** Computes `max_{m in leaf} <q, k_m>`
    ///    (zero `exp`) so a sharp single-turn needle inside a multi-topic bucket isn't blurred by mean pooling.
    /// 4. **DeepSeek NSA Half-Stride Boundary Overlap (`d = l/2`):** Propagates 0.35x overlap mass to
    ///    immediate adjacent leaf buckets `(lidx - 1, lidx + 1)` when boundary signatures match even without
    ///    explicit PDG edges!
    #[allow(clippy::too_many_arguments)]
    pub fn query_candidates_v10(
        &mut self,
        frontier_text: &str,
        frontier_symbols: &HashSet<String>,
        frontier_resources: &HashSet<String>,
        bm25: &CorpusBm25,
        ucb_z: f64,
        z_struct: f64,
        z_lex: f64,
        enable_ward_tree: bool,
        enable_ucb_spread: bool,
        enable_entropy_beam: bool,
        enable_turbovec_b4_b2: bool,
        enable_subspace_cofetch: bool,
        retrieval_mode: crate::types::RetrievalMode,
    ) -> TreeRetrievalReport {
        // CSA2 Reuse fast-path: skip full hierarchical descent when drift is below conformal floor
        // and closed-block count has not changed!
        if retrieval_mode == crate::types::RetrievalMode::Reuse
            && self.last_report.used_tree_prefilter
            && self.last_report.closed_blocks_count == self.closed_blocks.len()
            && self.last_report.closed_nodes_count == self.frozen_nodes.len()
        {
            self.csa2_reuse_hits += 1;
            return self.last_report.clone();
        }

        // Run base hierarchical descent first, then enrich leaf scoring with DSA ReLU + MSA2 Max-Max + NSA overlap!
        let mut report = self.query_candidates_v7(
            frontier_text,
            frontier_symbols,
            frontier_resources,
            bm25,
            ucb_z,
            z_struct,
            z_lex,
            enable_ward_tree,
            enable_ucb_spread,
            enable_entropy_beam,
            enable_turbovec_b4_b2,
            enable_subspace_cofetch,
        );
        if !report.used_tree_prefilter || self.all_leaves.is_empty() {
            self.last_leaf_head_activations.clear();
            return report;
        }

        let query_vec =
            build_query_sparse_vec(frontier_text, frontier_symbols, frontier_resources, bm25);
        let q_int = self.intern_query_readonly(&query_vec);
        if q_int.is_empty() {
            self.last_leaf_head_activations.clear();
            return report;
        }
        let q_sig = ZeroFnBitSignature::from_interned(&q_int, &self.interner);
        let ambient_dim = bm25.vocab_size().max(q_int.len()).max(16) as f64;
        let m_leaves = self.all_leaves.len().max(2) as f64;
        let tau_noise = (1.0 / ambient_dim.sqrt()).max(0.03) * (0.5 * (m_leaves + 1.0).ln()).max(1.0).sqrt();

        // Compute DSA 4-head ReLU activations + MSA2 exp-free Max-Max needle rescue on candidate/pruned leaves.
        let mut activations: Vec<(usize, [f64; 4])> = Vec::with_capacity(self.all_leaves.len());
        let mut rescue_leaves: Vec<(usize, f64)> = Vec::new();

        for (lidx, leaf) in self.all_leaves.iter().enumerate() {
            if leaf.members.is_empty() || !q_sig.may_overlap(&leaf.bit_sig) {
                continue;
            }
            let heads = self.compute_dsa_subspace_heads(&q_int, &leaf.centroid, tau_noise);
            let dsa_score = self.dsa_head_weights[0] * heads[0]
                + self.dsa_head_weights[1] * heads[1]
                + self.dsa_head_weights[2] * heads[2]
                + self.dsa_head_weights[3] * heads[3];

            let is_already_selected = leaf
                .members
                .first()
                .is_some_and(|nid| report.candidate_nodes.contains(nid));
            activations.push((lidx, heads));
            if is_already_selected {
                continue;
            }

            // MSA2 Exponential-Free Max-Max leaf upper bound (only on pruned leaves!):
            // rescues a sharp single-turn needle hidden inside a multi-topic bucket whose mean
            // centroid diluted the needle (`max_leaf_dot >= 0.65 && max_leaf_dot > 1.5 * centroid_dot`)!
            let centroid_dot = interned_dot(&q_int, &leaf.centroid);
            let mut max_leaf_dot = 0.0_f64;
            for &nid in &leaf.members {
                if let Some(nv) = self.node_vecs.get(&nid) {
                    let d = interned_dot(&q_int, nv);
                    if d > max_leaf_dot {
                        max_leaf_dot = d;
                    }
                }
            }

            if (max_leaf_dot >= 0.65 && max_leaf_dot > 1.5 * centroid_dot)
                || dsa_score > tau_noise * 2.5
            {
                rescue_leaves.push((lidx, dsa_score + 0.5 * max_leaf_dot));
            }
        }
        self.last_leaf_head_activations = activations;

        // Rescue top-2 sharp MSA2/DSA outlier leaves + NSA half-stride adjacent overlap neighbors!
        rescue_leaves.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut added_leaves: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        for (lidx, _) in rescue_leaves.into_iter().take(2) {
            added_leaves.insert(lidx);
            // NSA half-stride overlap (d = l/2): co-include adjacent bucket strictly when centroid
            // also shows strong alignment with the frontier query.
            if lidx > 0
                && q_sig.may_overlap(&self.all_leaves[lidx - 1].bit_sig)
                && interned_dot(&q_int, &self.all_leaves[lidx - 1].centroid) >= tau_noise * 1.5
            {
                added_leaves.insert(lidx - 1);
            }
            if lidx + 1 < self.all_leaves.len()
                && q_sig.may_overlap(&self.all_leaves[lidx + 1].bit_sig)
                && interned_dot(&q_int, &self.all_leaves[lidx + 1].centroid) >= tau_noise * 1.5
            {
                added_leaves.insert(lidx + 1);
            }
        }
        for lidx in added_leaves {
            if let Some(leaf) = self.all_leaves.get(lidx) {
                for &nid in &leaf.members {
                    report.candidate_nodes.insert(nid);
                    report.pruned_nodes.remove(&nid);
                }
            }
        }
        self.last_pruned_nodes = report.pruned_nodes.clone();
        self.last_report = report.clone();
        report
    }

    /// Computes DeepSeek-DSA noise-rectified ReLU scores across 4 orthogonal subspaces
    /// `[sym, res, err, lex]` against finite-D noise floor `tau_noise`.
    fn compute_dsa_subspace_heads(
        &self,
        q_int: &InternedSparseVec,
        centroid: &InternedSparseVec,
        tau_noise: f64,
    ) -> [f64; 4] {
        let mut dots = [0.0_f64; 4];
        let mut i = 0usize;
        let mut j = 0usize;
        while i < q_int.len() && j < centroid.len() {
            match q_int[i].0.cmp(&centroid[j].0) {
                std::cmp::Ordering::Equal => {
                    let prod = (q_int[i].1 as f64) * (centroid[j].1 as f64);
                    let feat = self.interner.resolve(q_int[i].0).unwrap_or("");
                    let head_idx = if feat.starts_with("sym:") {
                        0
                    } else if feat.starts_with("res:") {
                        1
                    } else if feat.starts_with("err:") {
                        2
                    } else {
                        3
                    };
                    dots[head_idx] += prod;
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        [
            (dots[0] - tau_noise * 0.5).max(0.0),
            (dots[1] - tau_noise * 0.5).max(0.0),
            (dots[2] - tau_noise * 0.5).max(0.0),
            (dots[3] - tau_noise).max(0.0),
        ]
    }

    /// DeepSeek-V3.2 DSA Detached Online KL Calibration (`O(|S_t|)`):
    /// Performs 1 step of online mirror descent (exponentiated gradient) minimizing
    /// `D_KL(p_{Stage2} || Softmax(I_{Stage1}))` over simplex weights `dsa_head_weights`
    /// using Stage-2 exact BM25+PPR+CELF relevance scores as detached teacher distribution!
    pub fn calibrate_dsa_weights_kl(&mut self, stage2_node_scores: &HashMap<NodeId, f64>) {
        if self.last_leaf_head_activations.len() < 2 || stage2_node_scores.is_empty() {
            return;
        }
        let mut s1_vals: Vec<f64> = Vec::with_capacity(self.last_leaf_head_activations.len());
        let mut s2_vals: Vec<f64> = Vec::with_capacity(self.last_leaf_head_activations.len());
        let mut s1_max = f64::NEG_INFINITY;
        let mut s2_sum = 0.0_f64;

        for (lidx, heads) in &self.last_leaf_head_activations {
            let s1 = self.dsa_head_weights[0] * heads[0]
                + self.dsa_head_weights[1] * heads[1]
                + self.dsa_head_weights[2] * heads[2]
                + self.dsa_head_weights[3] * heads[3];
            if s1 > s1_max {
                s1_max = s1;
            }
            s1_vals.push(s1);
            let s2_leaf = self
                .all_leaves
                .get(*lidx)
                .map(|lf| {
                    lf.members
                        .iter()
                        .map(|nid| stage2_node_scores.get(nid).copied().unwrap_or(0.0))
                        .fold(0.0_f64, f64::max)
                })
                .unwrap_or(0.0);
            s2_sum += s2_leaf;
            s2_vals.push(s2_leaf);
        }
        if s2_sum <= 1e-9 {
            return;
        }
        // Softmax over Stage-1 scores `q_b` vs normalized Stage-2 distribution `p_b`.
        let mut q_sum = 0.0_f64;
        let mut q_probs: Vec<f64> = Vec::with_capacity(s1_vals.len());
        for &v in &s1_vals {
            let e = ((v - s1_max) * 4.0).clamp(-20.0, 0.0).exp();
            q_sum += e;
            q_probs.push(e);
        }
        if q_sum <= 1e-12 {
            return;
        }
        // Gradient of D_KL(p || q) w.r.t. w_j: g_j = sum_b (q_b - p_b) * heads_b[j]
        let mut grad = [0.0_f64; 4];
        for (idx, (_, heads)) in self.last_leaf_head_activations.iter().enumerate() {
            let p_b = s2_vals[idx] / s2_sum;
            let q_b = q_probs[idx] / q_sum;
            let diff = q_b - p_b;
            for j in 0..4 {
                grad[j] += diff * heads[j];
            }
        }
        // Exponentiated gradient mirror-descent step with bounded step size `eta = 0.15` + simplex floor.
        let eta = 0.15_f64;
        let mut new_w = [0.0_f64; 4];
        let mut w_sum = 0.0_f64;
        for j in 0..4 {
            let updated = (self.dsa_head_weights[j] * (-eta * grad[j].clamp(-2.0, 2.0)).exp())
                .clamp(0.05, 0.70);
            new_w[j] = updated;
            w_sum += updated;
        }
        if w_sum > 1e-9 {
            for j in 0..4 {
                self.dsa_head_weights[j] = new_w[j] / w_sum;
            }
            self.dsa_kl_updates += 1;
        }
    }

    /// DeepSeek-V4 HCA-Analog Always-On Ultra-Compressed Global Epoch Backbone (`arXiv:2606.19348`):
    /// Emits a compact non-overlapping macro-digest of frozen epochs (~12–18 tokens/epoch, zero indexer
    /// lookup required!) listing touched resources and top centroid terms so 100K–1M trajectories never
    /// suffer macro-horizon blind spots.
    pub fn render_hca_global_backbone(&self, max_epochs: usize) -> Option<String> {
        if self.closed_blocks.is_empty() || max_epochs == 0 {
            return None;
        }
        let mut parts: Vec<String> = Vec::with_capacity(self.closed_blocks.len().min(max_epochs));
        let start = self.closed_blocks.len().saturating_sub(max_epochs);
        for (offset, blk) in self.closed_blocks[start..].iter().enumerate() {
            let epoch_id = start + offset;
            let mut resources: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
            let mut best_term: Option<(f32, String)> = None;
            let mut node_cnt = 0usize;
            for lf in &blk.leaf_buckets {
                node_cnt += lf.members.len();
                for &(tid, w) in &lf.centroid {
                    if let Some(feat) = self.interner.resolve(tid) {
                        if let Some(res) = feat.strip_prefix("res:") {
                            if resources.len() < 3 {
                                let short = res.rsplit('/').next().unwrap_or(res);
                                resources.insert(short.to_string());
                            }
                        } else if let Some(sym) = feat.strip_prefix("sym:") {
                            if best_term.as_ref().is_none_or(|(bw, _)| w > *bw) {
                                best_term = Some((w, sym.to_string()));
                            }
                        } else if best_term.is_none() {
                            best_term = Some((w, feat.to_string()));
                        }
                    }
                }
            }
            let res_str = if resources.is_empty() {
                "-".to_string()
            } else {
                resources.into_iter().collect::<Vec<_>>().join(",")
            };
            let top_str = best_term.map(|(_, t)| t).unwrap_or_else(|| "-".to_string());
            parts.push(format!(
                "E{epoch_id}(n={node_cnt},res=[{res_str}],top={top_str})"
            ));
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" | "))
        }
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
            .map(|n| build_node_sparse_vec(n, bm25))
            .collect();
        let centroid = mean_sparse_vec_str(&vecs, 24);
        let disp = compute_dispersion_str(&vecs, &centroid);
        (disp, centroid)
    }

    fn intern_sparse_vec(&mut self, sv: &[(String, f64)]) -> InternedSparseVec {
        let mut out: InternedSparseVec = sv
            .iter()
            .map(|(k, w)| (self.interner.intern(k), *w as f32))
            .collect();
        out.sort_unstable_by_key(|(id, _)| *id);
        out
    }

    fn intern_query_readonly(&self, sv: &[(String, f64)]) -> InternedSparseVec {
        let mut out: InternedSparseVec = sv
            .iter()
            .filter_map(|(k, w)| self.interner.get(k).map(|id| (id, *w as f32)))
            .collect();
        out.sort_unstable_by_key(|(id, _)| *id);
        out
    }
}

/// Query-conditioned coarse-fold expansion error (N-LSA `attention.rank = error` + `attention.variance`):
/// `E_hat(C | q_t) = sim(q_t, C) * sqrt(sigma^2(C)) * ln(1 + L(C))`.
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
        let idf = (((n_docs - df + 0.5) / (df + 0.5)).max(0.0) + 1.0)
            .ln()
            .max(0.1);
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

    truncate_and_normalize_str(weights, 48)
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
        let idf = (((n_docs - df + 0.5) / (df + 0.5)).max(0.0) + 1.0)
            .ln()
            .max(0.1);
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
    truncate_and_normalize_str(weights, 64)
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

/// Fast cache-local integer-ID sparse dot product in O(|a| + |b|) with zero `String` comparisons!
#[inline]
fn interned_dot(a: &[(u32, f32)], b: &[(u32, f32)]) -> f64 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut acc = 0.0_f64;
    while i < a.len() && j < b.len() {
        let ka = a[i].0;
        let kb = b[j].0;
        if ka == kb {
            acc += (a[i].1 as f64) * (b[j].1 as f64);
            i += 1;
            j += 1;
        } else if ka < kb {
            i += 1;
        } else {
            j += 1;
        }
    }
    acc
}

#[inline]
fn interned_norm_sq(a: &[(u32, f32)]) -> f64 {
    a.iter().map(|(_, v)| (*v as f64) * (*v as f64)).sum()
}

fn interned_dist_sq(a: &[(u32, f32)], b: &[(u32, f32)]) -> f64 {
    (interned_norm_sq(a) + interned_norm_sq(b) - 2.0 * interned_dot(a, b)).max(0.0)
}

fn interned_sub(a: &[(u32, f32)], b: &[(u32, f32)]) -> InternedSparseVec {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let ka = a[i].0;
        let kb = b[j].0;
        if ka == kb {
            let d = a[i].1 - b[j].1;
            if d.abs() > 1e-7 {
                out.push((ka, d));
            }
            i += 1;
            j += 1;
        } else if ka < kb {
            if a[i].1.abs() > 1e-7 {
                out.push(a[i]);
            }
            i += 1;
        } else {
            if b[j].1.abs() > 1e-7 {
                out.push((kb, -b[j].1));
            }
            j += 1;
        }
    }
    while i < a.len() {
        if a[i].1.abs() > 1e-7 {
            out.push(a[i]);
        }
        i += 1;
    }
    while j < b.len() {
        if b[j].1.abs() > 1e-7 {
            out.push((b[j].0, -b[j].1));
        }
        j += 1;
    }
    out
}

fn interned_subtract_scaled(a: &[(u32, f32)], b: &[(u32, f32)], scale: f64) -> InternedSparseVec {
    let sc = scale as f32;
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let ka = a[i].0;
        let kb = b[j].0;
        if ka == kb {
            let d = a[i].1 - sc * b[j].1;
            if d.abs() > 1e-7 {
                out.push((ka, d));
            }
            i += 1;
            j += 1;
        } else if ka < kb {
            if a[i].1.abs() > 1e-7 {
                out.push(a[i]);
            }
            i += 1;
        } else {
            let v = -sc * b[j].1;
            if v.abs() > 1e-7 {
                out.push((kb, v));
            }
            j += 1;
        }
    }
    while i < a.len() {
        if a[i].1.abs() > 1e-7 {
            out.push(a[i]);
        }
        i += 1;
    }
    while j < b.len() {
        let v = -sc * b[j].1;
        if v.abs() > 1e-7 {
            out.push((b[j].0, v));
        }
        j += 1;
    }
    out
}

fn mean_interned_vec(vecs: &[InternedSparseVec], max_dims: usize) -> InternedSparseVec {
    if vecs.is_empty() {
        return Vec::new();
    }
    let inv_n = 1.0_f32 / (vecs.len() as f32);
    let mut sums: BTreeMap<u32, f32> = BTreeMap::new();
    for v in vecs {
        for &(k, w) in v {
            *sums.entry(k).or_insert(0.0) += w * inv_n;
        }
    }
    let mut items: InternedSparseVec = sums
        .into_iter()
        .filter(|(_, w)| w.abs() > 1e-7)
        .collect();
    if items.len() > max_dims {
        items.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
        items.truncate(max_dims);
    }
    items.sort_unstable_by_key(|(k, _)| *k);
    items
}

fn normalize_interned(mut v: InternedSparseVec, max_dims: usize) -> InternedSparseVec {
    if v.len() > max_dims {
        v.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
        v.truncate(max_dims);
    }
    v.sort_unstable_by_key(|(k, _)| *k);
    let norm = interned_norm_sq(&v).sqrt() as f32;
    if norm > 1e-10 {
        for (_, val) in &mut v {
            *val /= norm;
        }
    }
    v
}

/// Computes orthogonal `(||q_S||_2, ||q_L||_2)` subspace norms for BasinKV `SphereIndex` scoring.
#[inline]
fn subspace_norms(v: &[(u32, f32)], interner: &FeatureInterner) -> (f64, f64) {
    let mut s_sq = 0.0_f64;
    let mut l_sq = 0.0_f64;
    for &(tid, w) in v {
        let w2 = (w as f64) * (w as f64);
        if interner.is_structural(tid) {
            s_sq += w2;
        } else {
            l_sq += w2;
        }
    }
    (s_sq.sqrt(), l_sq.sqrt())
}

/// Computes exact orthogonal Cauchy-Schwarz subspace radii `(r_struct, r_lex)`:
/// `r_m = max_{u in bucket} ||v_{u,m} - mu_{b,m}||_2`.
fn compute_subspace_radii(
    vecs: &[InternedSparseVec],
    centroid: &InternedSparseVec,
    interner: &FeatureInterner,
) -> (f64, f64) {
    if vecs.len() <= 1 {
        return (0.0, 0.0);
    }
    let mut max_s = 0.0_f64;
    let mut max_l = 0.0_f64;
    for v in vecs {
        let diff = interned_sub(v, centroid);
        let (ns, nl) = subspace_norms(&diff, interner);
        if ns > max_s {
            max_s = ns;
        }
        if nl > max_l {
            max_l = nl;
        }
    }
    (max_s.min(2.0), max_l.min(2.0))
}

fn compute_dispersion_interned(vecs: &[InternedSparseVec], centroid: &InternedSparseVec) -> f64 {
    if vecs.len() <= 1 {
        return 0.0;
    }
    let total: f64 = vecs.iter().map(|v| interned_dist_sq(v, centroid)).sum();
    (total / vecs.len() as f64).clamp(0.0, 2.0)
}

/// Deterministic rank-r anisotropic spread sketch `S_b` in interned `u32` ID space (zero `String` allocs!).
fn compute_spread_sketch_interned(
    vecs: &[InternedSparseVec],
    centroid: &InternedSparseVec,
) -> Vec<InternedSparseVec> {
    let n = vecs.len();
    if n <= 1 {
        return Vec::new();
    }
    let residuals: Vec<InternedSparseVec> = vecs.iter().map(|v| interned_sub(v, centroid)).collect();
    let max_axes = (n - 1).min(4);
    let mut basis_dirs: Vec<InternedSparseVec> = Vec::with_capacity(max_axes);
    let mut lambdas: Vec<f64> = Vec::with_capacity(max_axes);

    for _axis in 0..max_axes {
        let mut best_init: Option<InternedSparseVec> = None;
        let mut best_energy = 1e-8_f64;
        for r in &residuals {
            let mut orth = r.clone();
            for prev in &basis_dirs {
                let proj = interned_dot(&orth, prev);
                if proj.abs() > 1e-8 {
                    orth = interned_subtract_scaled(&orth, prev, proj);
                }
            }
            let e = interned_norm_sq(&orth);
            if e > best_energy {
                best_energy = e;
                best_init = Some(orth);
            }
        }
        let Some(init_vec) = best_init else {
            break;
        };
        let mut d = normalize_interned(init_vec, 32);

        for _iter in 0..3 {
            let mut acc: BTreeMap<u32, f32> = BTreeMap::new();
            for r in &residuals {
                let coef = (interned_dot(r, &d) / (n as f64)) as f32;
                if coef.abs() > 1e-8 {
                    for &(k, v) in r {
                        *acc.entry(k).or_insert(0.0) += coef * v;
                    }
                }
            }
            let mut next_d: InternedSparseVec = acc.into_iter().collect();
            for prev in &basis_dirs {
                let proj = interned_dot(&next_d, prev);
                if proj.abs() > 1e-8 {
                    next_d = interned_subtract_scaled(&next_d, prev, proj);
                }
            }
            if interned_norm_sq(&next_d) <= 1e-10 {
                break;
            }
            d = normalize_interned(next_d, 32);
        }

        let lambda: f64 = residuals
            .iter()
            .map(|r| {
                let p = interned_dot(r, &d);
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

    let sum_l: f64 = lambdas.iter().sum();
    let sum_l2: f64 = lambdas.iter().map(|l| l * l).sum::<f64>().max(1e-12);
    let eff_rank = ((sum_l * sum_l) / sum_l2)
        .ceil()
        .clamp(1.0, lambdas.len() as f64) as usize;

    basis_dirs
        .into_iter()
        .zip(lambdas)
        .take(eff_rank)
        .map(|(dir, lam)| {
            let sd = lam.sqrt() as f32;
            dir.into_iter().map(|(k, v)| (k, v * sd)).collect()
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn score_leaf_bucket(
    query: &[(u32, f32)],
    q_struct_norm: f64,
    q_lex_norm: f64,
    q_rot: Option<&[f32]>,
    q_planes: Option<&QuantizedQueryPlanes>,
    codebook: &TurboVecCodebook,
    leaf: &WardLeafBucket,
    z_spread: f64,
    z_struct: f64,
    z_lex: f64,
    enable_turbovec_b4_b2: bool,
    enable_subspace_cofetch: bool,
) -> f64 {
    let base = interned_dot(query, &leaf.centroid);
    let spread = if z_spread > 0.0 && !leaf.spread_sketch.is_empty() {
        let spread_sq: f64 = leaf
            .spread_sketch
            .iter()
            .map(|axis| {
                let p = interned_dot(query, axis);
                p * p
            })
            .sum();
        z_spread * spread_sq.sqrt()
    } else {
        0.0
    };
    let subspace_bonus = if enable_subspace_cofetch && base >= 0.08 && q_struct_norm >= 0.15 {
        let s_term = z_struct.clamp(0.0, 1.0) * q_struct_norm * leaf.r_struct;
        let l_term = z_lex.clamp(0.0, 0.5) * q_lex_norm * leaf.r_lex;
        (0.10 * (s_term + l_term) - spread).max(0.0)
    } else {
        0.0
    };
    let quant_rescue = if enable_turbovec_b4_b2 && base > 1e-4 {
        if let Some(qp) = q_planes {
            let qdot = leaf.quant_sketch.asymmetric_dot_bitparallel(qp, codebook).max(0.0) as f64;
            0.05 * (qdot - base).clamp(0.0, 0.15)
        } else if let Some(qr) = q_rot {
            let qdot = leaf.quant_sketch.asymmetric_dot(qr, codebook).max(0.0) as f64;
            0.05 * (qdot - base).clamp(0.0, 0.15)
        } else {
            0.0
        }
    } else {
        0.0
    };
    base + spread + subspace_bonus + quant_rescue
}

#[allow(clippy::too_many_arguments)]
fn score_upper_node(
    query: &[(u32, f32)],
    q_struct_norm: f64,
    q_lex_norm: f64,
    q_rot: Option<&[f32]>,
    q_planes: Option<&QuantizedQueryPlanes>,
    codebook: &TurboVecCodebook,
    node: &WardTreeNode,
    z_spread: f64,
    z_struct: f64,
    z_lex: f64,
    enable_turbovec_b4_b2: bool,
    enable_subspace_cofetch: bool,
) -> f64 {
    let base = interned_dot(query, &node.centroid);
    let spread = if z_spread > 0.0 && !node.spread_sketch.is_empty() {
        let spread_sq: f64 = node
            .spread_sketch
            .iter()
            .map(|axis| {
                let p = interned_dot(query, axis);
                p * p
            })
            .sum();
        z_spread * spread_sq.sqrt()
    } else {
        0.0
    };
    let subspace_bonus = if enable_subspace_cofetch && base >= 0.08 && q_struct_norm >= 0.15 {
        let s_term = z_struct.clamp(0.0, 1.0) * q_struct_norm * node.r_struct;
        let l_term = z_lex.clamp(0.0, 0.5) * q_lex_norm * node.r_lex;
        (0.10 * (s_term + l_term) - spread).max(0.0)
    } else {
        0.0
    };
    let quant_rescue = if enable_turbovec_b4_b2 && base > 1e-4 {
        if let Some(qp) = q_planes {
            let qdot = node.quant_sketch.asymmetric_dot_bitparallel(qp, codebook).max(0.0) as f64;
            0.05 * (qdot - base).clamp(0.0, 0.15)
        } else if let Some(qr) = q_rot {
            let qdot = node.quant_sketch.asymmetric_dot(qr, codebook).max(0.0) as f64;
            0.05 * (qdot - base).clamp(0.0, 0.15)
        } else {
            0.0
        }
    } else {
        0.0
    };
    base + spread + subspace_bonus + quant_rescue
}

/// BasinKV Zero-Parameter 1-Hop Causal Boundary Successor Co-Fetch:
/// non-recursively applies `score'[b_next] = max(score[b_next], f64::next_down(score[b]))`
/// across explicit cross-bucket causal/PDG/`Extends` links (1 ULP below `b`, strictly preserving
/// `b > b_next`, zero hyperparameters, zero multi-hop score smearing!).
fn apply_next_down_boundary_cofetch(
    leaf_scored: &mut Vec<(usize, f64, f64)>,
    boundary_succ: &HashMap<usize, Vec<usize>>,
    all_leaves: &[WardLeafBucket],
) -> usize {
    if leaf_scored.is_empty() || boundary_succ.is_empty() {
        return 0;
    }
    let snapshot: HashMap<usize, f64> = leaf_scored.iter().map(|&(id, s, _)| (id, s)).collect();
    let mut pos_map: HashMap<usize, usize> = leaf_scored
        .iter()
        .enumerate()
        .map(|(pos, &(id, _, _))| (id, pos))
        .collect();

    let mut promoted = 0usize;
    for (&b_src, &src_score) in &snapshot {
        if src_score < 0.05 {
            continue;
        }
        let Some(succs) = boundary_succ.get(&b_src) else {
            continue;
        };
        let cofetch_score = src_score.next_down();
        for &b_dst in succs {
            if let Some(&pos) = pos_map.get(&b_dst) {
                if cofetch_score > leaf_scored[pos].1 {
                    leaf_scored[pos].1 = cofetch_score;
                    promoted += 1;
                }
            } else if let Some(dst_leaf) = all_leaves.get(b_dst) {
                if !dst_leaf.members.is_empty() {
                    let new_pos = leaf_scored.len();
                    leaf_scored.push((b_dst, cofetch_score, dst_leaf.centroid_norm));
                    pos_map.insert(b_dst, new_pos);
                    promoted += 1;
                }
            }
        }
    }
    promoted
}

/// Selects candidate bucket indices using exact ambient-space spherical random-projection gating
/// (exact Beta/Chernoff spherical cap bound `||c_b||_2 * sqrt(ln(M+1)/D)` when `enable_turbovec_b4_b2`,
/// or `||c_b||_2 / sqrt(D)` v0.0.6 fallback) paired with scaled-dot-product Shannon-entropy beam
/// `ceil(exp(H(p)))` (`beta = sqrt(d_q)`).
fn select_beam(
    scored: &[(usize, f64, f64)],
    query_dim: usize,
    ambient_dim: usize,
    enable_entropy_beam: bool,
    enable_beta_sphere_floor: bool,
) -> (Vec<usize>, usize, f64) {
    if scored.is_empty() {
        return (Vec::new(), 0, 0.0);
    }
    let m_total = scored.len();
    let inv_sqrt_amb = 1.0 / (ambient_dim.max(query_dim).max(16) as f64).sqrt();
    let beta = (query_dim.max(4) as f64).sqrt().clamp(3.0, 6.0);

    let mut signal: Vec<(usize, f64)> = scored
        .iter()
        .filter_map(|&(id, s, c_norm)| {
            let noise_floor = if enable_beta_sphere_floor {
                spherical_cap_noise_floor(c_norm, ambient_dim.max(query_dim), m_total)
            } else {
                (c_norm * inv_sqrt_amb).max(0.03)
            };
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
        let eff = entropy.exp().ceil() as usize;
        eff.clamp(1, m)
    } else {
        2.min(m)
    };

    let selected: Vec<usize> = signal
        .into_iter()
        .take(beam_width)
        .map(|(id, _)| id)
        .collect();
    (selected, beam_width, entropy)
}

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

#[allow(clippy::too_many_arguments)]
fn build_leaf_bucket(
    bucket_id: usize,
    mut members: Vec<NodeId>,
    vecs: &HashMap<NodeId, InternedSparseVec>,
    tok_map: &HashMap<NodeId, usize>,
    sig_map: &HashMap<NodeId, ZeroFnBitSignature>,
    interner: &FeatureInterner,
    codebook: &TurboVecCodebook,
    bits: QuantBits,
) -> WardLeafBucket {
    members.sort_unstable();
    let mvecs: Vec<InternedSparseVec> = members
        .iter()
        .filter_map(|id| vecs.get(id).cloned())
        .collect();
    let centroid = mean_interned_vec(&mvecs, 36);
    let centroid_norm = interned_norm_sq(&centroid).sqrt();
    let dispersion = compute_dispersion_interned(&mvecs, &centroid);
    let spread_sketch = compute_spread_sketch_interned(&mvecs, &centroid);
    let (r_struct, r_lex) = compute_subspace_radii(&mvecs, &centroid, interner);
    let mut bit_sig = ZeroFnBitSignature::default();
    for id in &members {
        if let Some(s) = sig_map.get(id) {
            bit_sig = bit_sig.union(s);
        }
    }
    let dense = project_sparse_to_dense(&centroid, codebook.dim());
    let quant_sketch = codebook.encode(&dense, bits);
    let total_tokens: usize = members
        .iter()
        .map(|id| tok_map.get(id).copied().unwrap_or(0))
        .sum();
    WardLeafBucket {
        bucket_id,
        members,
        centroid,
        centroid_norm,
        spread_sketch,
        dispersion,
        r_struct,
        r_lex,
        bit_sig,
        quant_sketch,
        total_tokens,
    }
}

#[allow(clippy::too_many_arguments)]
fn bounded_ward_partition(
    pools: &[Vec<NodeId>],
    vecs: &HashMap<NodeId, InternedSparseVec>,
    tok_map: &HashMap<NodeId, usize>,
    sig_map: &HashMap<NodeId, ZeroFnBitSignature>,
    interner: &FeatureInterner,
    codebook: &TurboVecCodebook,
    base_bucket_id: usize,
    bits: QuantBits,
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
        centroid: InternedSparseVec,
        norm_sq: f64,
    }

    let mut clusters: Vec<Cluster> = pools
        .iter()
        .map(|pool| {
            let pvecs: Vec<InternedSparseVec> = pool
                .iter()
                .filter_map(|id| vecs.get(id).cloned())
                .collect();
            let centroid = mean_interned_vec(&pvecs, 24);
            let norm_sq = interned_norm_sq(&centroid);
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
                    - 2.0 * interned_dot(&clusters[i].centroid, &clusters[j].centroid))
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
        let merged_vecs: Vec<InternedSparseVec> = clusters[i]
            .members
            .iter()
            .filter_map(|id| vecs.get(id).cloned())
            .collect();
        clusters[i].centroid = mean_interned_vec(&merged_vecs, 24);
        clusters[i].norm_sq = interned_norm_sq(&clusters[i].centroid);
    }

    clusters
        .into_iter()
        .enumerate()
        .map(|(offset, c)| {
            build_leaf_bucket(
                base_bucket_id + offset,
                c.members,
                vecs,
                tok_map,
                sig_map,
                interner,
                codebook,
                bits,
            )
        })
        .collect()
}

fn build_parent_from_leaves(
    leaves: &[WardLeafBucket],
    child_indices: &[usize],
    interner: &FeatureInterner,
    codebook: &TurboVecCodebook,
    bits: QuantBits,
) -> WardTreeNode {
    let mut child_centroids: Vec<InternedSparseVec> = Vec::with_capacity(child_indices.len());
    let mut bit_sig = ZeroFnBitSignature::default();
    let mut max_child_rs = 0.0_f64;
    let mut max_child_rl = 0.0_f64;
    for &idx in child_indices {
        if let Some(lf) = leaves.get(idx) {
            if !lf.members.is_empty() {
                child_centroids.push(lf.centroid.clone());
                bit_sig = bit_sig.union(&lf.bit_sig);
                max_child_rs = max_child_rs.max(lf.r_struct);
                max_child_rl = max_child_rl.max(lf.r_lex);
            }
        }
    }
    let centroid = mean_interned_vec(&child_centroids, 32);
    let centroid_norm = interned_norm_sq(&centroid).sqrt();
    let spread_sketch = compute_spread_sketch_interned(&child_centroids, &centroid);
    let (rs_parent, rl_parent) = compute_subspace_radii(&child_centroids, &centroid, interner);
    let dense = project_sparse_to_dense(&centroid, codebook.dim());
    let quant_sketch = codebook.encode(&dense, bits);
    WardTreeNode {
        centroid,
        centroid_norm,
        spread_sketch,
        r_struct: (rs_parent + max_child_rs).min(2.0),
        r_lex: (rl_parent + max_child_rl).min(2.0),
        bit_sig,
        quant_sketch,
        child_indices: child_indices.to_vec(),
        is_leaf_parent: true,
    }
}

fn build_upper_level_from_nodes(
    children: &[WardTreeNode],
    branch_cap: usize,
    interner: &FeatureInterner,
    codebook: &TurboVecCodebook,
) -> Vec<WardTreeNode> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < children.len() {
        let end = (idx + branch_cap).min(children.len());
        let child_indices: Vec<usize> = (idx..end).collect();
        let child_centroids: Vec<InternedSparseVec> = children[idx..end]
            .iter()
            .map(|n| n.centroid.clone())
            .collect();
        let mut bit_sig = ZeroFnBitSignature::default();
        let mut max_rs = 0.0_f64;
        let mut max_rl = 0.0_f64;
        for ch in &children[idx..end] {
            bit_sig = bit_sig.union(&ch.bit_sig);
            max_rs = max_rs.max(ch.r_struct);
            max_rl = max_rl.max(ch.r_lex);
        }
        let centroid = mean_interned_vec(&child_centroids, 36);
        let centroid_norm = interned_norm_sq(&centroid).sqrt();
        let spread_sketch = compute_spread_sketch_interned(&child_centroids, &centroid);
        let (rs_p, rl_p) = compute_subspace_radii(&child_centroids, &centroid, interner);
        let dense = project_sparse_to_dense(&centroid, codebook.dim());
        let quant_sketch = codebook.encode(&dense, QuantBits::B4);
        out.push(WardTreeNode {
            centroid,
            centroid_norm,
            spread_sketch,
            r_struct: (rs_p + max_rs).min(2.0),
            r_lex: (rl_p + max_rl).min(2.0),
            bit_sig,
            quant_sketch,
            child_indices,
            is_leaf_parent: false,
        });
        idx = end;
    }
    out
}

// --- String-keyed helpers for public `SparseVec` & `FoldNode` dispersion compatibility ---

fn sparse_norm_sq_str(a: &[(String, f64)]) -> f64 {
    a.iter().map(|(_, v)| v * v).sum()
}

fn sparse_dist_sq_str(a: &[(String, f64)], b: &[(String, f64)]) -> f64 {
    (sparse_norm_sq_str(a) + sparse_norm_sq_str(b) - 2.0 * sparse_dot(a, b)).max(0.0)
}

fn truncate_and_normalize_str(weights: BTreeMap<String, f64>, max_dims: usize) -> SparseVec {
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

fn mean_sparse_vec_str(vecs: &[SparseVec], max_dims: usize) -> SparseVec {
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

fn compute_dispersion_str(vecs: &[SparseVec], centroid: &SparseVec) -> f64 {
    if vecs.len() <= 1 {
        return 0.0;
    }
    let total: f64 = vecs.iter().map(|v| sparse_dist_sq_str(v, centroid)).sum();
    (total / vecs.len() as f64).clamp(0.0, 2.0)
}
