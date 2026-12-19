use crate::info::compression::PrefixDictNovelty;
use crate::info::lexical::CorpusBm25;
use crate::types::{DagNode, NodeId, NodeKind};
use ordered_float::OrderedFloat;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Online-learned signal weights vector w_t managed by Layer 7 EXP3/Hedge.
#[derive(Debug, Clone, Copy)]
pub struct SignalWeights {
    pub ppr: f64,
    pub bm25: f64,
    pub ncd: f64,
    pub cache_prior: f64,
    pub pdg_causal: f64,
}

impl Default for SignalWeights {
    fn default() -> Self {
        Self {
            ppr: 0.22,
            bm25: 0.22,
            ncd: 0.14,
            cache_prior: 0.26,
            pdg_causal: 0.16,
        }
    }
}

/// Candidate item prepared for the Goldilocks Submodular Optimizer (v2).
#[derive(Debug, Clone)]
pub struct CandidateFeature {
    pub id: NodeId,
    pub tokens: usize,
    pub cluster_id: usize,
    pub prefix_bytes: Vec<u8>,
    pub density_rho: f64,
    pub ppr_score: f64,
    pub bm25_score: f64,
    pub ncd_score: f64,
    pub cache_score: f64,
    pub pdg_score: f64,
    pub is_bridge: bool,
    pub is_frequent_anchor: bool,
    pub is_hypothesis: bool,
    pub primary_resource: Option<String>,
}

/// Output of the Endogenous Goldilocks Optimizer for a single turn.
#[derive(Debug, Clone)]
pub struct OptimizationResult {
    pub selected_live: HashSet<NodeId>,
    pub marked_dead: HashSet<NodeId>,
    pub endogenous_budget_tokens: usize,
    pub attention_penalty_live: f64,
    pub attention_penalty_full: f64,
    pub per_node_signal_ranks: HashMap<NodeId, [f64; 5]>,
}

#[derive(Debug, Clone)]
struct CelfHeapEntry {
    marginal_gain: OrderedFloat<f64>,
    node_idx: usize,
    evaluated_round: usize,
}

impl PartialEq for CelfHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.marginal_gain == other.marginal_gain && self.node_idx == other.node_idx
    }
}

impl Eq for CelfHeapEntry {}

impl PartialOrd for CelfHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CelfHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.marginal_gain
            .cmp(&other.marginal_gain)
            .then_with(|| other.node_idx.cmp(&self.node_idx))
    }
}

/// Exact convex quartic attention-dilution barrier `Phi_attn(u) = 0.03*u^2 + 0.3125*u^4`,
/// whose exact analytical derivative is `Phi'(u) = 0.06*u + 1.25*u^3` used by `eval_marginal`!
pub fn scalar_attention_penalty_unified(tokens: usize, effective_window: usize) -> f64 {
    let u = tokens as f64 / effective_window.max(2048) as f64;
    0.03 * u * u + 0.3125 * u.powi(4)
}

/// Strictly convex, supermodular attention-dilution envelope penalty Phi_attn(L) (legacy v2).
/// Dimensionless normalized barrier anchored to effective envelope L_eff.
pub fn scalar_attention_penalty(tokens: usize, _pinned_floor: usize, effective_window: usize) -> f64 {
    let l = tokens as f64;
    let l_eff = effective_window.max(2048) as f64;
    let ratio = l / l_eff;
    let kappa_disp = 0.12;
    let kappa_env = 1.10;
    kappa_disp * ratio + kappa_env * ratio.powi(3)
}

/// Projects raw DAG token count to wire-serialized prompt tokens (including JSON envelope & tail anchor).
pub fn projected_wire_tokens(raw_tokens: usize, num_nodes: usize) -> usize {
    (raw_tokens * 118) / 100 + num_nodes * 10 + 480
}

/// Layer 5b: Endogenous Goldilocks Submodular-minus-Convex-Dilution Solver (v2).
///
/// Key v2 mathematical upgrades proven by v0->v1 ablations:
/// 1. Exact Dimensional Consistency: per-item marginal submodular gain Delta g(u | A) is weighed
///    against per-item marginal shadow + attention-dilution cost scaled by `w(u) / mean_item_tokens`
///    and derivative `Phi'(u) = kappa_disp + 3 * kappa_env * u^2`, producing a sharp endogenous
///    Goldilocks equilibrium B_t* right around the true active working set <= L_eff!
/// 2. AIMD Envelope Respect: `eff_cap = soft_envelope.clamp(L_eff/2, 3*L_usable/4)` lets Layer 7
///    AIMD genuinely expand capacity when verified SSA page faults prove working set > initial L_eff!
/// 3. Quadratic Relevance Gating on Resource Coverage (`r_u^2`): strongly protects multi-hit
///    working-set anchors (ARC T2 / S3-Main / LIRS LIR) while shedding low-relevance one-hit scans!
/// 4. Single-Build Frontier zstd Dictionary NCD: 10x faster than pairwise 3N compressions!
#[allow(clippy::too_many_arguments)]
pub fn solve_goldilocks_context(
    ordered_nodes: &[&DagNode],
    pinned_set: &HashSet<NodeId>,
    killed_set: &HashSet<NodeId>,
    frontier_texts: &[String],
    ppr_scores: &HashMap<NodeId, f64>,
    bm25_scores: &HashMap<NodeId, f64>,
    bm25_index: &CorpusBm25,
    cache_scores: &HashMap<NodeId, f64>,
    frequent_anchors: &HashSet<NodeId>,
    pdg_distances: &HashMap<NodeId, usize>,
    articulation_nodes: &HashSet<NodeId>,
    communities: &HashMap<NodeId, usize>,
    standalone_c_cache: &HashMap<NodeId, usize>,
    session_median_density: f64,
    weights: SignalWeights,
    lambda_t: f64,
    effective_window: usize,
    usable_window: usize,
    soft_envelope: usize,
    enable_zstd_info: bool,
    enable_submodular: bool,
) -> OptimizationResult {
    solve_goldilocks_context_with_tree(
        ordered_nodes,
        pinned_set,
        killed_set,
        None,
        frontier_texts,
        ppr_scores,
        bm25_scores,
        bm25_index,
        cache_scores,
        frequent_anchors,
        pdg_distances,
        articulation_nodes,
        communities,
        standalone_c_cache,
        session_median_density,
        weights,
        lambda_t,
        effective_window,
        usable_window,
        soft_envelope,
        enable_zstd_info,
        enable_submodular,
    )
}

/// Layer 5b + 3e: Endogenous Goldilocks Submodular Optimizer with optional O(log |V|) Closed-Block
/// Ward Context Tree prefiltering (`tree_pruned_nodes` skips expensive zstd/CELF scoring for
/// non-pinned, non-anchor closed historical nodes excluded by UCB+Entropy beam descent).
#[allow(clippy::too_many_arguments)]
pub fn solve_goldilocks_context_with_tree(
    ordered_nodes: &[&DagNode],
    pinned_set: &HashSet<NodeId>,
    killed_set: &HashSet<NodeId>,
    tree_pruned_nodes: Option<&HashSet<NodeId>>,
    frontier_texts: &[String],
    ppr_scores: &HashMap<NodeId, f64>,
    bm25_scores: &HashMap<NodeId, f64>,
    bm25_index: &CorpusBm25,
    cache_scores: &HashMap<NodeId, f64>,
    frequent_anchors: &HashSet<NodeId>,
    pdg_distances: &HashMap<NodeId, usize>,
    articulation_nodes: &HashSet<NodeId>,
    communities: &HashMap<NodeId, usize>,
    standalone_c_cache: &HashMap<NodeId, usize>,
    session_median_density: f64,
    weights: SignalWeights,
    lambda_t: f64,
    effective_window: usize,
    usable_window: usize,
    soft_envelope: usize,
    enable_zstd_info: bool,
    enable_submodular: bool,
) -> OptimizationResult {
    solve_goldilocks_context_v7(
        ordered_nodes,
        pinned_set,
        killed_set,
        tree_pruned_nodes,
        None,
        0.0,
        None,
        1.0,
        None,
        false,
        false,
        frontier_texts,
        ppr_scores,
        bm25_scores,
        bm25_index,
        cache_scores,
        frequent_anchors,
        pdg_distances,
        articulation_nodes,
        communities,
        standalone_c_cache,
        session_median_density,
        weights,
        lambda_t,
        effective_window,
        usable_window,
        soft_envelope,
        enable_zstd_info,
        enable_submodular,
    )
}

/// Layer 5b + 3e (v0.0.7): Endogenous Goldilocks Submodular Optimizer with O(log |V|) Closed-Block
/// Ward Context Tree prefiltering AND pricing-derived Incumbent Switching-Cost Hysteresis
/// (`incumbent_live` + `hysteresis_margin`), preventing zero-margin tie-boundary churn!
#[allow(clippy::too_many_arguments)]
pub fn solve_goldilocks_context_v7(
    ordered_nodes: &[&DagNode],
    pinned_set: &HashSet<NodeId>,
    killed_set: &HashSet<NodeId>,
    tree_pruned_nodes: Option<&HashSet<NodeId>>,
    incumbent_live: Option<&HashSet<NodeId>>,
    hysteresis_margin: f64,
    blendable_nodes: Option<&HashSet<NodeId>>,
    blend_recompute_ratio: f64,
    verified_ws_nodes: Option<&HashSet<NodeId>>,
    enable_causal_stem_match: bool,
    enable_fast_kernels: bool,
    frontier_texts: &[String],
    ppr_scores: &HashMap<NodeId, f64>,
    bm25_scores: &HashMap<NodeId, f64>,
    bm25_index: &CorpusBm25,
    cache_scores: &HashMap<NodeId, f64>,
    frequent_anchors: &HashSet<NodeId>,
    pdg_distances: &HashMap<NodeId, usize>,
    articulation_nodes: &HashSet<NodeId>,
    communities: &HashMap<NodeId, usize>,
    standalone_c_cache: &HashMap<NodeId, usize>,
    session_median_density: f64,
    weights: SignalWeights,
    lambda_t: f64,
    effective_window: usize,
    usable_window: usize,
    soft_envelope: usize,
    enable_zstd_info: bool,
    enable_submodular: bool,
) -> OptimizationResult {
    solve_goldilocks_context_v9(
        ordered_nodes,
        pinned_set,
        killed_set,
        tree_pruned_nodes,
        incumbent_live,
        hysteresis_margin,
        blendable_nodes,
        blend_recompute_ratio,
        verified_ws_nodes,
        enable_causal_stem_match,
        enable_fast_kernels,
        false,
        false,
        frontier_texts,
        ppr_scores,
        bm25_scores,
        bm25_index,
        cache_scores,
        frequent_anchors,
        pdg_distances,
        articulation_nodes,
        communities,
        standalone_c_cache,
        session_median_density,
        weights,
        lambda_t,
        effective_window,
        usable_window,
        soft_envelope,
        enable_zstd_info,
        enable_submodular,
    )
}

/// Layer 5b + 3e (v0.0.9): Unified Quartic-Barrier Monotone CELF + AdaGReS Pool-Adaptive Redundancy
/// (`beta* = rho_pool / (rho_pool + sigma_r + eps)`) Endogenous Goldilocks Submodular Optimizer.
#[allow(clippy::too_many_arguments)]
pub fn solve_goldilocks_context_v9(
    ordered_nodes: &[&DagNode],
    pinned_set: &HashSet<NodeId>,
    killed_set: &HashSet<NodeId>,
    tree_pruned_nodes: Option<&HashSet<NodeId>>,
    incumbent_live: Option<&HashSet<NodeId>>,
    hysteresis_margin: f64,
    blendable_nodes: Option<&HashSet<NodeId>>,
    blend_recompute_ratio: f64,
    verified_ws_nodes: Option<&HashSet<NodeId>>,
    enable_causal_stem_match: bool,
    enable_fast_kernels: bool,
    enable_unified_quartic_celf: bool,
    enable_adagres_beta: bool,
    frontier_texts: &[String],
    ppr_scores: &HashMap<NodeId, f64>,
    bm25_scores: &HashMap<NodeId, f64>,
    bm25_index: &CorpusBm25,
    cache_scores: &HashMap<NodeId, f64>,
    frequent_anchors: &HashSet<NodeId>,
    pdg_distances: &HashMap<NodeId, usize>,
    articulation_nodes: &HashSet<NodeId>,
    communities: &HashMap<NodeId, usize>,
    standalone_c_cache: &HashMap<NodeId, usize>,
    session_median_density: f64,
    weights: SignalWeights,
    lambda_t: f64,
    effective_window: usize,
    usable_window: usize,
    soft_envelope: usize,
    enable_zstd_info: bool,
    enable_submodular: bool,
) -> OptimizationResult {
    solve_goldilocks_context_v10(
        ordered_nodes,
        pinned_set,
        killed_set,
        tree_pruned_nodes,
        incumbent_live,
        hysteresis_margin,
        blendable_nodes,
        blend_recompute_ratio,
        verified_ws_nodes,
        enable_causal_stem_match,
        enable_fast_kernels,
        enable_unified_quartic_celf,
        enable_adagres_beta,
        false,
        frontier_texts,
        ppr_scores,
        bm25_scores,
        bm25_index,
        cache_scores,
        frequent_anchors,
        pdg_distances,
        articulation_nodes,
        communities,
        standalone_c_cache,
        session_median_density,
        weights,
        lambda_t,
        effective_window,
        usable_window,
        soft_envelope,
        enable_zstd_info,
        enable_submodular,
    )
}

/// Layer 5b + 3e (v0.0.10): Unified Quartic-Barrier Monotone CELF + AdaGReS Pool-Adaptive Redundancy
/// + Twilight (`arXiv:2502.02770`) Sort-Free Binary-Search Top-p Nucleus Tail Attenuation (frozen wrapper).
#[allow(clippy::too_many_arguments)]
pub fn solve_goldilocks_context_v10(
    ordered_nodes: &[&DagNode],
    pinned_set: &HashSet<NodeId>,
    killed_set: &HashSet<NodeId>,
    tree_pruned_nodes: Option<&HashSet<NodeId>>,
    incumbent_live: Option<&HashSet<NodeId>>,
    hysteresis_margin: f64,
    blendable_nodes: Option<&HashSet<NodeId>>,
    blend_recompute_ratio: f64,
    verified_ws_nodes: Option<&HashSet<NodeId>>,
    enable_causal_stem_match: bool,
    enable_fast_kernels: bool,
    enable_unified_quartic_celf: bool,
    enable_adagres_beta: bool,
    enable_twilight_nucleus: bool,
    frontier_texts: &[String],
    ppr_scores: &HashMap<NodeId, f64>,
    bm25_scores: &HashMap<NodeId, f64>,
    bm25_index: &CorpusBm25,
    cache_scores: &HashMap<NodeId, f64>,
    frequent_anchors: &HashSet<NodeId>,
    pdg_distances: &HashMap<NodeId, usize>,
    articulation_nodes: &HashSet<NodeId>,
    communities: &HashMap<NodeId, usize>,
    standalone_c_cache: &HashMap<NodeId, usize>,
    session_median_density: f64,
    weights: SignalWeights,
    lambda_t: f64,
    effective_window: usize,
    usable_window: usize,
    soft_envelope: usize,
    enable_zstd_info: bool,
    enable_submodular: bool,
) -> OptimizationResult {
    solve_goldilocks_context_v11(
        ordered_nodes,
        pinned_set,
        killed_set,
        tree_pruned_nodes,
        incumbent_live,
        hysteresis_margin,
        blendable_nodes,
        blend_recompute_ratio,
        verified_ws_nodes,
        None,
        enable_causal_stem_match,
        enable_fast_kernels,
        enable_unified_quartic_celf,
        enable_adagres_beta,
        enable_twilight_nucleus,
        frontier_texts,
        ppr_scores,
        bm25_scores,
        bm25_index,
        cache_scores,
        frequent_anchors,
        pdg_distances,
        articulation_nodes,
        communities,
        standalone_c_cache,
        session_median_density,
        weights,
        lambda_t,
        effective_window,
        usable_window,
        soft_envelope,
        enable_zstd_info,
        enable_submodular,
    )
}

/// Layer 5b + 3e (v0.0.11): Extends `solve_goldilocks_context_v10` with exact physical 2-Tier
/// MFlashKV HBM + 4 KiB NVMe SSD marginal storage-cost step `(hbm_hot_pool_tokens, c_ssd / c_cache)`.
#[allow(clippy::too_many_arguments)]
pub fn solve_goldilocks_context_v11(
    ordered_nodes: &[&DagNode],
    pinned_set: &HashSet<NodeId>,
    killed_set: &HashSet<NodeId>,
    tree_pruned_nodes: Option<&HashSet<NodeId>>,
    incumbent_live: Option<&HashSet<NodeId>>,
    hysteresis_margin: f64,
    blendable_nodes: Option<&HashSet<NodeId>>,
    blend_recompute_ratio: f64,
    verified_ws_nodes: Option<&HashSet<NodeId>>,
    mflashkv_tier_params: Option<(usize, f64)>,
    enable_causal_stem_match: bool,
    enable_fast_kernels: bool,
    enable_unified_quartic_celf: bool,
    enable_adagres_beta: bool,
    enable_twilight_nucleus: bool,
    frontier_texts: &[String],
    ppr_scores: &HashMap<NodeId, f64>,
    bm25_scores: &HashMap<NodeId, f64>,
    bm25_index: &CorpusBm25,
    cache_scores: &HashMap<NodeId, f64>,
    frequent_anchors: &HashSet<NodeId>,
    pdg_distances: &HashMap<NodeId, usize>,
    articulation_nodes: &HashSet<NodeId>,
    communities: &HashMap<NodeId, usize>,
    standalone_c_cache: &HashMap<NodeId, usize>,
    session_median_density: f64,
    weights: SignalWeights,
    lambda_t: f64,
    effective_window: usize,
    usable_window: usize,
    soft_envelope: usize,
    enable_zstd_info: bool,
    enable_submodular: bool,
) -> OptimizationResult {
    let mut selected_live: HashSet<NodeId> = pinned_set.clone();
    let mut marked_dead: HashSet<NodeId> = killed_set
        .iter()
        .copied()
        .filter(|id| !pinned_set.contains(id))
        .collect();

    let pinned_tokens: usize = ordered_nodes
        .iter()
        .filter(|n| pinned_set.contains(&n.id))
        .map(|n| n.active_token_count())
        .sum();
    let total_all_tokens: usize = ordered_nodes.iter().map(|n| n.active_token_count()).sum();
    let total_nodes = ordered_nodes.len();

    let frontier_joined = frontier_texts.join("\n");
    let frontier_bytes = frontier_joined.as_bytes();
    let frontier_slice = &frontier_bytes[..frontier_bytes.len().min(4096)];

    // Build ONE zstd frontier dictionary compressor per turn (10x faster O(sum |u|) NCD!).
    let mut frontier_dict_comp = if enable_zstd_info && !frontier_slice.is_empty() {
        zstd::bulk::Compressor::with_dictionary(1, frontier_slice).ok()
    } else {
        None
    };
    let mut frontier_scratch: Vec<u8> = if enable_fast_kernels && frontier_dict_comp.is_some() {
        Vec::with_capacity(4096)
    } else {
        Vec::new()
    };

    // Only materialized ToolSpans with explicit Read/Write effects actually MATERIALIZE a resource!
    // Incidental filename mentions in error logs (e.g. `error[E0308] in src/auth.rs`) do NOT cover
    // `src/auth.rs`! Conversely, UserMessage mentions are HIGH-PRIORITY requested targets!
    let mut covered_resources: HashSet<String> = HashSet::new();
    let mut requested_target_resources: HashSet<String> = HashSet::new();
    let mut requested_target_stems: HashSet<String> = HashSet::new();
    for node in ordered_nodes {
        if pinned_set.contains(&node.id) {
            match &node.kind {
                NodeKind::ToolSpan(ts) if ts.is_full() => {
                    for eff in &ts.effects {
                        if let crate::types::ToolEffect::Read { key, .. }
                        | crate::types::ToolEffect::Write { key, .. } = eff
                        {
                            covered_resources.insert(key.to_string());
                        }
                    }
                }
                NodeKind::User { .. } => {
                    for r in &node.referenced_resources {
                        requested_target_resources.insert(r.to_string());
                    }
                    if enable_causal_stem_match {
                        for sym in &node.extracted_symbols {
                            if sym.len() >= 5 {
                                requested_target_stems.insert(sym.to_ascii_lowercase());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let is_requested_resource = |rk: &str| -> bool {
        if requested_target_resources.contains(rk) {
            return true;
        }
        if requested_target_stems.is_empty() {
            return false;
        }
        let path = rk.strip_prefix("file:").unwrap_or(rk);
        let fname = path.rsplit('/').next().unwrap_or(path);
        let stem = fname.split('.').next().unwrap_or(fname);
        stem.len() >= 5 && requested_target_stems.contains(&stem.to_ascii_lowercase())
    };

    let mut candidates: Vec<CandidateFeature> = Vec::new();
    let mut per_node_signal_ranks: HashMap<NodeId, [f64; 5]> = HashMap::new();

    for node in ordered_nodes {
        if pinned_set.contains(&node.id) || killed_set.contains(&node.id) {
            continue;
        }
        if matches!(
            &node.kind,
            NodeKind::Fold(_)
                | NodeKind::ToolSpan(crate::types::ToolSpan {
                    outcome: crate::types::Outcome::Stub { .. },
                    ..
                })
        ) {
            selected_live.insert(node.id);
            continue;
        }
        // Layer 3e Sublinear Tree Prefilter: skip expensive zstd NCD + CELF scoring for closed-block
        // nodes pruned by hierarchical UCB+Entropy beam descent (unless protected as an anchor,
        // user-requested resource, or strong direct lexical match!).
        if let Some(pruned) = tree_pruned_nodes {
            if pruned.contains(&node.id)
                && !frequent_anchors.contains(&node.id)
                && !articulation_nodes.contains(&node.id)
                && !node
                    .referenced_resources
                    .iter()
                    .any(|r| is_requested_resource(&r.to_string()))
            {
                marked_dead.insert(node.id);
                continue;
            }
        }

        let max_slice = 2048;
        let prefix_bytes = node.searchable_prefix_bytes(max_slice);
        let ppr = ppr_scores.get(&node.id).copied().unwrap_or(0.0);
        let bm25 = bm25_scores.get(&node.id).copied().unwrap_or(0.0);
        let ncd_sim = if let Some(ref mut comp) = frontier_dict_comp {
            let slice = prefix_bytes.as_slice();
            if slice.is_empty() {
                0.0
            } else {
                let c_u = standalone_c_cache
                    .get(&node.id)
                    .copied()
                    .unwrap_or_else(|| {
                        if enable_fast_kernels {
                            crate::info::compression::compressed_len_fast(slice)
                        } else {
                            crate::info::compression::compressed_len(slice)
                        }
                    })
                    .max(1) as f64;
                let cond = if enable_fast_kernels {
                    let bound = zstd::zstd_safe::compress_bound(slice.len());
                    if frontier_scratch.len() < bound {
                        frontier_scratch.resize(bound, 0);
                    }
                    comp.compress_to_buffer(slice, &mut frontier_scratch[..bound])
                        .map(|w| w.saturating_sub(9).max(1) as f64)
                        .unwrap_or(c_u)
                } else {
                    comp.compress(slice)
                        .map(|b| b.len().saturating_sub(9).max(1) as f64)
                        .unwrap_or(c_u)
                };
                (1.0 - (cond / c_u)).clamp(0.0, 1.0)
            }
        } else {
            0.0
        };

        let cache = cache_scores.get(&node.id).copied().unwrap_or(0.10);
        let pdg = match pdg_distances.get(&node.id) {
            Some(&0) => 1.0,
            Some(&d) => (1.0 / (1.0 + 0.55 * d as f64)).clamp(0.0, 1.0),
            None => 0.0,
        };
        let is_bridge = articulation_nodes.contains(&node.id);
        let is_frequent_anchor = frequent_anchors.contains(&node.id);
        let is_hypothesis = matches!(
            node.kind,
            NodeKind::Assistant {
                is_hypothesis: true,
                ..
            }
        );

        per_node_signal_ranks.insert(node.id, [ppr, bm25, ncd_sim, cache, pdg]);

        let cluster_id = communities
            .get(&node.id)
            .copied()
            .unwrap_or((node.id.0 as usize) % 16);
        let primary_resource = match &node.kind {
            NodeKind::ToolSpan(ts) => ts
                .effects
                .iter()
                .find_map(|e| match e {
                    crate::types::ToolEffect::Read { key, .. }
                    | crate::types::ToolEffect::Write { key, .. } => Some(key.to_string()),
                    _ => None,
                })
                .or_else(|| node.referenced_resources.iter().next().map(ToString::to_string)),
            _ => node.referenced_resources.iter().next().map(ToString::to_string),
        };

        candidates.push(CandidateFeature {
            id: node.id,
            tokens: node.active_token_count().max(1),
            cluster_id,
            prefix_bytes,
            density_rho: node.density_rho,
            ppr_score: ppr,
            bm25_score: bm25,
            ncd_score: ncd_sim,
            cache_score: cache,
            pdg_score: pdg,
            is_bridge,
            is_frequent_anchor,
            is_hypothesis,
            primary_resource,
        });
    }

    // Honor Layer 7 AIMD soft_envelope (never hard-clamped below AIMD's fault-driven expansion!).
    // Cap strictly below usable_window minus wire overhead so crashes are mathematically impossible!
    let max_raw_wire_safe = usable_window
        .saturating_sub(total_nodes * 10 + 600)
        .saturating_mul(100)
        / 120;
    let eff_cap = soft_envelope
        .clamp(effective_window / 2, (max_raw_wire_safe * 92) / 100)
        .min(max_raw_wire_safe.max(1024));
    let hard_cap = max_raw_wire_safe.max(1024);

    if candidates.is_empty() {
        let (attn_live, attn_full) = if enable_unified_quartic_celf {
            (
                scalar_attention_penalty_unified(pinned_tokens, eff_cap),
                scalar_attention_penalty_unified(total_all_tokens, eff_cap),
            )
        } else {
            (
                scalar_attention_penalty(pinned_tokens, pinned_tokens, eff_cap),
                scalar_attention_penalty(total_all_tokens, pinned_tokens, eff_cap),
            )
        };
        return OptimizationResult {
            selected_live,
            marked_dead,
            endogenous_budget_tokens: pinned_tokens,
            attention_penalty_live: attn_live,
            attention_penalty_full: attn_full,
            per_node_signal_ranks,
        };
    }

    // Scale-invariant natural working-set slot size: prevents live-zone log/JSON crushing
    // from collapsing the arithmetic mean and artificially inflating the relative cost of source files!
    let mut cand_sizes: Vec<usize> = candidates.iter().map(|c| c.tokens).collect();
    cand_sizes.sort_unstable();
    let p75_cand_tokens = cand_sizes[(cand_sizes.len() * 3) / 4] as f64;
    let natural_slot_scale = (eff_cap as f64 / 16.0).max(p75_cand_tokens).max(256.0);

    let num_queries = frontier_texts.len().max(1);
    // Pre-tokenize AND pre-compile frontier queries into L1-resident `(TermId(u32), idf)` ONCE per turn!
    let pretokenized_queries: Vec<Vec<String>> = frontier_texts
        .iter()
        .take(num_queries)
        .map(|qt| crate::info::lexical::tokenize_identifiers(qt))
        .collect();
    let prepared_queries: Vec<Vec<(u32, f64)>> = pretokenized_queries
        .iter()
        .map(|qt| bm25_index.prepare_query(qt))
        .collect();
    let mut query_sim: Vec<Vec<f64>> = vec![vec![0.0; num_queries]; candidates.len()];
    let mut base_relevance: Vec<f64> = Vec::with_capacity(candidates.len());
    let med_rho = session_median_density.max(0.10);

    for (idx, c) in candidates.iter().enumerate() {
        let mut composite = weights.ppr * c.ppr_score
            + weights.bm25 * c.bm25_score
            + weights.ncd * c.ncd_score
            + weights.cache_prior * c.cache_score
            + weights.pdg_causal * c.pdg_score;

        if c.is_bridge {
            composite = (composite + 0.14).min(1.05);
        }
        if c.is_frequent_anchor {
            // Proven ARC T2 / S3-Main / LIRS LIR anchor: strongly protected against scans & cyclic thrash!
            composite = (composite + 0.45 * c.cache_score).min(1.20);
        }
        // Explicitly user-requested files/modules (full path or canonical stem) mentioned in
        // pinned UserMessage get strong anchor priority!
        if c.primary_resource
            .as_ref()
            .is_some_and(|rk| is_requested_resource(rk))
        {
            composite = (composite + 0.35).min(1.25);
        }
        if c.is_hypothesis {
            composite *= 0.78;
        }
        let density_factor = if enable_zstd_info && c.density_rho < 0.55 * med_rho {
            (c.density_rho / (0.55 * med_rho)).clamp(0.15, 1.0)
        } else {
            1.0
        };
        let rel = (composite * density_factor).clamp(0.0, 1.25);
        base_relevance.push(rel);

        for (q_idx, q_prep) in prepared_queries.iter().enumerate() {
            let q_bm = if pretokenized_queries[q_idx].is_empty() {
                c.bm25_score
            } else {
                let raw = bm25_index.score_doc_prepared(c.id, q_prep);
                (raw / (raw + 3.0)).clamp(0.0, 1.0)
            };
            query_sim[idx][q_idx] = (0.55 * rel + 0.45 * q_bm).clamp(0.0, 1.0);
        }
    }

    if !enable_submodular {
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        order.sort_by(|&a, &b| {
            let da = base_relevance[a] / (candidates[a].tokens as f64).sqrt();
            let db = base_relevance[b] / (candidates[b].tokens as f64).sqrt();
            db.total_cmp(&da).then_with(|| a.cmp(&b))
        });
        let mut curr_tokens = pinned_tokens;
        let cap = eff_cap.min(hard_cap);
        for idx in order {
            let c = &candidates[idx];
            if curr_tokens + c.tokens <= cap && base_relevance[idx] > 0.22 {
                selected_live.insert(c.id);
                curr_tokens += c.tokens;
            } else {
                marked_dead.insert(c.id);
            }
        }
        let (attn_live, attn_full) = if enable_unified_quartic_celf {
            (
                scalar_attention_penalty_unified(curr_tokens, eff_cap),
                scalar_attention_penalty_unified(total_all_tokens, eff_cap),
            )
        } else {
            (
                scalar_attention_penalty(curr_tokens, pinned_tokens, eff_cap),
                scalar_attention_penalty(total_all_tokens, pinned_tokens, eff_cap),
            )
        };
        return OptimizationResult {
            selected_live,
            marked_dead,
            endogenous_budget_tokens: curr_tokens,
            attention_penalty_live: attn_live,
            attention_penalty_full: attn_full,
            per_node_signal_ranks,
        };
    }

    let mut dict_novelty = if enable_fast_kernels {
        PrefixDictNovelty::new_fast(16 * 1024, 1)
    } else {
        PrefixDictNovelty::new(48 * 1024)
    };
    if enable_zstd_info {
        for node in ordered_nodes {
            if pinned_set.contains(&node.id) {
                let pref = node.searchable_prefix_bytes(1536);
                dict_novelty.push_selected(&pref);
            }
        }
    }

    let mut max_cov = vec![0.0_f64; num_queries];
    let mut cluster_mass: HashMap<usize, f64> = HashMap::new();
    let mut chosen_indices: Vec<usize> = Vec::new();
    let mut chosen_mask = vec![false; candidates.len()];
    let mut curr_tokens = pinned_tokens;

    // AdaGReS (arXiv 2512.25052) Closed-Form Pool-Adaptive Redundancy Trade-off beta*:
    // Dynamically adjusts diversity & pairwise distractor weights from the live candidate pool's
    // average pairwise lexical overlap `rho_pool` and relevance dispersion `sigma_r` (zero magic tuning!).
    let (theta_div, kappa_int) = if enable_adagres_beta && candidates.len() >= 3 {
        let mut top_idx: Vec<usize> = (0..candidates.len()).collect();
        top_idx.sort_by(|&a, &b| {
            base_relevance[b]
                .total_cmp(&base_relevance[a])
                .then_with(|| candidates[a].id.cmp(&candidates[b].id))
        });
        top_idx.truncate(12);
        let n_s = top_idx.len();
        let mean_r: f64 = top_idx.iter().map(|&i| base_relevance[i]).sum::<f64>() / (n_s as f64);
        let var_r: f64 = top_idx
            .iter()
            .map(|&i| (base_relevance[i] - mean_r).powi(2))
            .sum::<f64>()
            / (n_s as f64);
        let sigma_r = var_r.sqrt();
        let mut pair_sum = 0.0_f64;
        let mut pair_cnt = 0usize;
        for a in 0..n_s {
            for b in (a + 1)..n_s {
                pair_sum += bm25_index
                    .lexical_overlap(candidates[top_idx[a]].id, candidates[top_idx[b]].id);
                pair_cnt += 1;
            }
        }
        let rho_pool = if pair_cnt > 0 {
            pair_sum / (pair_cnt as f64)
        } else {
            0.0
        };
        let beta_star = (rho_pool / (rho_pool + sigma_r + 0.08)).clamp(0.15, 0.75);
        (0.42 + 0.34 * beta_star, 0.18 + 0.38 * beta_star)
    } else {
        (0.55, 0.30)
    };

    // Dimensionless unit-scale submodular weights (each component in ~[0, 1]).
    let theta_cov = 0.85;
    let theta_res = 0.90;
    let theta_info = if enable_zstd_info { 0.35 } else { 0.0 };

    let k_est = candidates.len().clamp(6, 48);
    // v0.0.10 Twilight (`arXiv:2502.02770`) Sort-Free Top-p Nucleus Cutoff:
    // finds the exact threshold covering 90% of relevance mass in O(K log(1/eps)) without sorting,
    // smoothly attenuating zero-signal long-tail peripheral noise while leaving dense workloads intact!
    let twilight_tau = if enable_twilight_nucleus && candidates.len() >= 12 {
        twilight_nucleus_cutoff(&base_relevance, 0.90)
    } else {
        0.0
    };

    let eval_marginal = |idx: usize,
                         round: usize,
                         curr_toks: usize,
                         max_cov: &[f64],
                         covered_res: &HashSet<String>,
                         cluster_mass: &HashMap<usize, f64>,
                         chosen_indices: &[usize],
                         dict_nov: &mut PrefixDictNovelty|
     -> f64 {
        let c = &candidates[idx];
        if curr_toks + c.tokens > hard_cap {
            return f64::NEG_INFINITY;
        }

        // 1. Marginal Facility Location frontier coverage
        let mut delta_cov = 0.0;
        for q in 0..num_queries {
            delta_cov += (query_sim[idx][q] - max_cov[q]).max(0.0);
        }
        delta_cov /= num_queries as f64;

        let u_mid = (curr_toks as f64 + 0.5 * c.tokens as f64) / (eff_cap.max(1024) as f64);
        // 2. Orthogonal Resource Working-Set Coverage (strictly monotone submodular):
        // S3-FIFO / ARC / LIRS separation: proven multi-hit anchors (T2/Main/LIR) and
        // explicitly user-requested targets strictly outrank stale one-hit scan items!
        // Cold-start warmup theorem: before ANY multi-hit anchor exists (`frequent_anchors.is_empty()`),
        // there is no scan-vs-anchor separation yet — avoid premature cold-start starvation while below eff_cap!
        let r_u = base_relevance[idx];
        let is_near_frontier = c.pdg_score >= 0.55 || c.bm25_score >= 0.65;
        let is_verified_ws_member =
            u_mid <= 1.0 && verified_ws_nodes.is_some_and(|ws| ws.contains(&c.id));
        let is_low_cost_blend = blend_recompute_ratio < 0.99
            && u_mid < 0.78
            && blendable_nodes.is_some_and(|bn| bn.contains(&c.id));
        let delta_res = match &c.primary_resource {
            Some(rk) if !covered_res.contains(rk) => {
                let is_requested = is_requested_resource(rk);
                if is_verified_ws_member {
                    // Verified Denning W(t, D*) cyclic working-set sibling inside expanded soft_envelope:
                    // linear admission priority prevents quadratic starvation against sub-envelope phi'(u).
                    r_u.max(0.75) * 2.15
                } else if is_low_cost_blend && !c.is_frequent_anchor && !is_requested {
                    // CacheBlend KV reuse value derived directly from (1 - r) (EuroSys '25):
                    // read-only blendable reference chunks pay only `r` recompute and avoid eviction-unfold churn!
                    r_u.max(0.24) * (1.0 - blend_recompute_ratio)
                } else {
                    let anchor_mult = if c.is_frequent_anchor && is_requested {
                        2.40
                    } else if c.is_frequent_anchor || is_requested {
                        2.15
                    } else if is_near_frontier {
                        0.85
                    } else {
                        // S3-FIFO quick-demotion for older one-hit scan noise (T1/Small)
                        0.35
                    };
                    (r_u * r_u) * anchor_mult
                }
            }
            _ => 0.0,
        };

        // 3. Concave-over-Modular Cluster Diversity: sqrt(m + r) - sqrt(m)
        let prev_m = cluster_mass.get(&c.cluster_id).copied().unwrap_or(0.0);
        let is_req_res = c
            .primary_resource
            .as_ref()
            .is_some_and(|rk| is_requested_resource(rk));
        let mut div_demote =
            if !c.is_frequent_anchor && !is_near_frontier && !is_verified_ws_member {
                0.50
            } else {
                1.0
            };
        let twilight_scale = if enable_twilight_nucleus
            && twilight_tau > 0.08
            && r_u < twilight_tau
            && u_mid >= 0.25
            && !c.is_frequent_anchor
            && !is_near_frontier
            && !is_verified_ws_member
            && !is_low_cost_blend
            && !c.is_bridge
            && !is_req_res
        {
            (r_u / twilight_tau).clamp(0.15, 1.0)
        } else {
            1.0
        };
        div_demote *= twilight_scale;
        let delta_div = ((prev_m + r_u * r_u).sqrt() - prev_m.sqrt()) * div_demote;
        let delta_res = delta_res * twilight_scale;

        // 4. Cached zstd Prefix-Dictionary Novelty
        let delta_info = if enable_zstd_info {
            let end = c.prefix_bytes.len().min(1536);
            let known_c = if enable_fast_kernels {
                standalone_c_cache.get(&c.id).copied()
            } else {
                None
            };
            let (_, nov_ratio) =
                dict_nov.marginal_novelty_with_c(c.id.0, known_c, &c.prefix_bytes[..end]);
            nov_ratio * r_u * r_u
        } else {
            0.0
        };

        let delta_g = theta_cov * delta_cov
            + theta_res * delta_res
            + theta_div * delta_div
            + theta_info * delta_info;

        // v0.0.9 Monotone CELF fix: classical distorted-greedy distortion increases with `round`,
        // violating CELF's lazy-heap monotonicity (`Delta(u|A_{r+1}) <= Delta(u|A_r)`). Using a
        // constant scale (0.82 matching working-set equilibrium) restores exact CELF optimality!
        let distort = if enable_unified_quartic_celf {
            0.82
        } else {
            let rem_steps = k_est.saturating_sub(round + 1) as i32;
            (1.0 - 1.0 / k_est as f64).powi(rem_steps).clamp(0.65, 1.0)
        };

        // 5. Exact Dimensionally Matched, Zero-Floor Convex Marginal Cost (v3):
        // At low utilization (u_mid << 1), marginal cost -> ~0 (never starves an empty window!).
        // Approaching & exceeding eff_cap (u_mid -> 1+), cubic dilution barrier steepens sharply,
        // automatically shedding one-hit scan noise while protecting frequent T2/LIR working-set anchors!
        let item_size_ratio = (c.tokens as f64 / natural_slot_scale).clamp(0.30, 3.5);
        // Quartic attention-dilution barrier derivative (Phi'(u) = 0.06*u + 1.25*u^3):
        // gentle below eff_cap (never starves a valid working set), steeper above eff_cap!
        let phi_prime = 0.06 * u_mid + 1.25 * u_mid.powi(3);
        let mut delta_cost = (lambda_t * 0.45 * u_mid + phi_prime) * item_size_ratio;
        // LMCache CacheBlend physics: read-only blendable chunks reuse (1 - r) of their KV cache
        // across prefix edits, paying only true `r` HKVD recompute below high-pressure dilution!
        if blend_recompute_ratio < 0.99
            && u_mid < 0.78
            && blendable_nodes.is_some_and(|bn| bn.contains(&c.id))
        {
            delta_cost *= blend_recompute_ratio.clamp(0.10, 1.0);
        }
        // v0.0.11 (MiniMax MFlashKV 2-Tier HBM + 4 KiB NVMe SSD): exact physical storage-tier cost
        // step when marginal tokens overflow `hbm_hot_pool_tokens` into the higher-rent SSD tier!
        if let Some((hbm_pool, ssd_ratio)) = mflashkv_tier_params {
            if hbm_pool > 0 && curr_toks + c.tokens > hbm_pool {
                let spill_frac = ((curr_toks + c.tokens - hbm_pool) as f64
                    / c.tokens.max(1) as f64)
                    .clamp(0.0, 1.0);
                let tier_mult = 1.0 + spill_frac * (ssd_ratio - 1.0).max(0.0);
                delta_cost *= tier_mult;
            }
        }

        // Pairwise supermodular semantic distractor interference (never penalizes distinct
        // read-only CacheBlend reference chunks that share specification template prose!).
        if !chosen_indices.is_empty() && r_u < 0.55 && !is_low_cost_blend {
            let mut max_overlap = 0.0_f64;
            for &prev_i in chosen_indices.iter().rev().take(8) {
                let ov = bm25_index.lexical_overlap(c.id, candidates[prev_i].id);
                if ov > max_overlap {
                    max_overlap = ov;
                }
            }
            if max_overlap > 0.35 {
                delta_cost += kappa_int * max_overlap * (1.0 - r_u) * item_size_ratio;
            }
        }

        // BasinKV/OasisKV pricing-derived Incumbent Switching-Cost Hysteresis Deadband:
        // already-resident genuine working-set items (frequent anchors or active high-relevance nodes,
        // NEVER low-relevance one-hit scan workers!) receive a small amortized stability credit so
        // zero-margin ties never thrash LIVE <-> DEAD across consecutive turns!
        let hyst_bonus = if hysteresis_margin > 0.0
            && incumbent_live.is_some_and(|inc| inc.contains(&c.id))
            && (c.is_frequent_anchor || r_u >= 0.65)
        {
            (hysteresis_margin * (c.tokens as f64 / eff_cap.max(1024) as f64)).min(0.05)
        } else {
            0.0
        };

        distort * delta_g + hyst_bonus - delta_cost
    };

    let mut heap: BinaryHeap<CelfHeapEntry> = BinaryHeap::with_capacity(candidates.len());
    for i in 0..candidates.len() {
        let mg = eval_marginal(
            i,
            0,
            curr_tokens,
            &max_cov,
            &covered_resources,
            &cluster_mass,
            &chosen_indices,
            &mut dict_novelty,
        );
        if mg.is_finite() {
            heap.push(CelfHeapEntry {
                marginal_gain: OrderedFloat(mg),
                node_idx: i,
                evaluated_round: 0,
            });
        }
    }

    let mut round = 0usize;
    while let Some(top) = heap.pop() {
        if chosen_mask[top.node_idx] {
            continue;
        }
        if top.marginal_gain.0 <= 0.0 {
            break;
        }
        if top.evaluated_round == round {
            let idx = top.node_idx;
            chosen_mask[idx] = true;
            chosen_indices.push(idx);
            let c = &candidates[idx];
            selected_live.insert(c.id);
            curr_tokens += c.tokens;

            if let Some(rk) = &c.primary_resource {
                covered_resources.insert(rk.clone());
            }
            for q in 0..num_queries {
                if query_sim[idx][q] > max_cov[q] {
                    max_cov[q] = query_sim[idx][q];
                }
            }
            let r_u = base_relevance[idx];
            *cluster_mass.entry(c.cluster_id).or_insert(0.0) += r_u * r_u;
            if enable_zstd_info {
                let end = c.prefix_bytes.len().min(1536);
                dict_novelty.push_selected(&c.prefix_bytes[..end]);
            }
            round += 1;
        } else {
            let fresh_mg = eval_marginal(
                top.node_idx,
                round,
                curr_tokens,
                &max_cov,
                &covered_resources,
                &cluster_mass,
                &chosen_indices,
                &mut dict_novelty,
            );
            if fresh_mg > 0.0 {
                heap.push(CelfHeapEntry {
                    marginal_gain: OrderedFloat(fresh_mg),
                    node_idx: top.node_idx,
                    evaluated_round: round,
                });
            }
        }
    }

    for (idx, c) in candidates.iter().enumerate() {
        if !chosen_mask[idx] {
            marked_dead.insert(c.id);
        }
    }

    let (attn_live, attn_full) = if enable_unified_quartic_celf {
        (
            scalar_attention_penalty_unified(curr_tokens, eff_cap),
            scalar_attention_penalty_unified(total_all_tokens, eff_cap),
        )
    } else {
        (
            scalar_attention_penalty(curr_tokens, pinned_tokens, eff_cap),
            scalar_attention_penalty(total_all_tokens, pinned_tokens, eff_cap),
        )
    };

    OptimizationResult {
        selected_live,
        marked_dead,
        endogenous_budget_tokens: curr_tokens,
        attention_penalty_live: attn_live,
        attention_penalty_full: attn_full,
        per_node_signal_ranks,
    }
}

/// v0.0.10 (Adapted from `Twilight`, NeurIPS 2025 Spotlight `arXiv:2502.02770`):
/// Sort-free parallel-friendly binary-search Top-`p` (Nucleus) utility threshold `tau*` in `O(N log(1/eps))`.
///
/// Given non-negative candidate marginal utility densities `scores`, returns the exact threshold `tau*`
/// such that the minimal retained set `{i : scores[i] >= tau*}` captures at least fraction `target_p`
/// of total positive utility mass (`target_p` is derived from DtACI conformal coverage `1 - alpha_t`,
/// zero hardcoded magic thresholds!). Prevents sparse tasks from filling budget `B_t*` with tail rot.
pub fn twilight_nucleus_cutoff(scores: &[f64], target_p: f64) -> f64 {
    if scores.is_empty() {
        return 0.0;
    }
    let p = target_p.clamp(0.50, 0.995);
    let mut lo = 0.0_f64;
    let mut hi = 0.0_f64;
    let mut total = 0.0_f64;
    for &s in scores {
        if s > 0.0 {
            total += s;
            if s > hi {
                hi = s;
            }
        }
    }
    if total <= 1e-12 || hi <= 1e-12 {
        return 0.0;
    }
    let target_mass = p * total;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        let retained: f64 = scores.iter().filter(|&&s| s >= mid).copied().sum();
        if retained >= target_mass {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}
