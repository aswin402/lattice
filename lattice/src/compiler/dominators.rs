use crate::types::{DagNode, NodeId, NodeKind, ToolEffect};
use petgraph::algo::dominators;
use petgraph::graph::{DiGraph, NodeIndex};
use std::collections::{HashMap, HashSet};

/// Verified Single-Entry Single-Exit (SESE) sub-task region candidate for deterministic folding.
#[derive(Debug, Clone)]
pub struct SeseFoldCandidate {
    pub entry_node: NodeId,
    pub exit_node: NodeId,
    pub interior_nodes: Vec<NodeId>,
    pub resolved_targets: Vec<String>,
    pub total_tokens: usize,
}

/// Layer 1c: Cooper-Harvey-Kennedy Fast Dominance & SESE Sub-Task Folding Detector.
/// Finds completed exploration/debug hammocks terminating at a verification post-dominator
/// (e.g., `TestPass`), strictly disjoint from pinned invariants and unresolved errors.
pub fn find_sese_fold_candidates(
    ordered_nodes: &[&DagNode],
    pinned_set: &HashSet<NodeId>,
    unresolved_errors: &HashSet<NodeId>,
    live_reaching_nodes: &HashSet<NodeId>,
) -> Vec<SeseFoldCandidate> {
    if ordered_nodes.len() < 6 {
        return Vec::new();
    }

    // Build execution CFG along the active trajectory lineage plus causal jump edges.
    let mut cfg: DiGraph<NodeId, ()> = DiGraph::new();
    let mut idx_map: HashMap<NodeId, NodeIndex> = HashMap::with_capacity(ordered_nodes.len());
    let mut pos_map: HashMap<NodeId, usize> = HashMap::with_capacity(ordered_nodes.len());

    for (pos, node) in ordered_nodes.iter().enumerate() {
        let idx = cfg.add_node(node.id);
        idx_map.insert(node.id, idx);
        pos_map.insert(node.id, pos);
    }
    for win in ordered_nodes.windows(2) {
        if let (Some(&u), Some(&v)) = (idx_map.get(&win[0].id), idx_map.get(&win[1].id)) {
            cfg.add_edge(u, v, ());
        }
    }
    // Add causal edges forward in time so non-linear data escapes break false SESE regions.
    for node in ordered_nodes {
        let Some(&to_pos) = pos_map.get(&node.id) else {
            continue;
        };
        let Some(&to_idx) = idx_map.get(&node.id) else {
            continue;
        };
        for &cp in &node.causal_parents {
            if let (Some(&from_pos), Some(&from_idx)) = (pos_map.get(&cp), idx_map.get(&cp)) {
                if from_pos < to_pos {
                    cfg.add_edge(from_idx, to_idx, ());
                }
            }
        }
    }

    let root_idx = idx_map[&ordered_nodes[0].id];
    let doms = dominators::simple_fast(&cfg, root_idx);

    let mut candidates = Vec::new();
    let mut claimed: HashSet<NodeId> = HashSet::new();

    // Scan for verification post-dominators (TestPass milestones) that close a non-trivial region.
    for (exit_pos, node) in ordered_nodes.iter().enumerate() {
        let NodeKind::ToolSpan(ts) = &node.kind else {
            continue;
        };
        let passed_targets: Vec<String> = ts
            .effects
            .iter()
            .filter_map(|e| match e {
                ToolEffect::TestPass { target } => Some(target.clone()),
                _ => None,
            })
            .collect();
        if passed_targets.is_empty() || exit_pos < 4 {
            continue;
        }
        // Must not be at the immediate active tail (keep the very latest verification untouched).
        if exit_pos + 2 >= ordered_nodes.len() {
            continue;
        }

        // Walk backward to find the corresponding earlier TestFail or turn start dominating this exit.
        let mut entry_pos = None;
        for j in (1..exit_pos).rev() {
            let prev = ordered_nodes[j];
            let matches_fail = match &prev.kind {
                NodeKind::ToolSpan(prev_ts) => prev_ts.effects.iter().any(|e| match e {
                    ToolEffect::TestFail { target, .. } => passed_targets.contains(target),
                    _ => false,
                }),
                _ => false,
            };
            if matches_fail {
                entry_pos = Some(j);
                break;
            }
        }

        let Some(start_pos) = entry_pos else {
            continue;
        };
        if exit_pos <= start_pos + 2 {
            continue;
        }

        // Verify Cooper-Harvey-Kennedy dominance: entry dominates exit.
        let entry_id = ordered_nodes[start_pos].id;
        let exit_id = node.id;
        let (Some(&entry_idx), Some(&exit_idx)) = (idx_map.get(&entry_id), idx_map.get(&exit_id))
        else {
            continue;
        };
        let entry_dominates_exit = doms
            .dominators(exit_idx)
            .is_some_and(|mut it| it.any(|d| d == entry_idx));
        if !entry_dominates_exit {
            continue;
        }

        // Collect interior nodes strictly between entry and exit; preserve live-out boundary
        // definitions (OUT_reach) intact so folding NEVER evicts the latest live snapshot of an active file!
        let mut interior = Vec::new();
        let mut total_tokens = 0usize;
        let mut valid_region = true;
        for mid in &ordered_nodes[start_pos..exit_pos] {
            if pinned_set.contains(&mid.id)
                || unresolved_errors.contains(&mid.id)
                || claimed.contains(&mid.id)
            {
                valid_region = false;
                break;
            }
            if matches!(mid.kind, NodeKind::Fold(_)) {
                valid_region = false;
                break;
            }
            // Live-out boundary definitions escape the region -> skip folding them while folding dead interior!
            if live_reaching_nodes.contains(&mid.id) {
                continue;
            }
            total_tokens += mid.active_token_count();
            interior.push(mid.id);
        }

        // MDL gain check: folding must strictly reduce token count (FoldNode overhead ~45 tokens).
        if valid_region && interior.len() >= 2 && total_tokens > 90 {
            for &id in &interior {
                claimed.insert(id);
            }
            candidates.push(SeseFoldCandidate {
                entry_node: entry_id,
                exit_node: exit_id,
                interior_nodes: interior,
                resolved_targets: passed_targets,
                total_tokens,
            });
        }
    }

    candidates
}

/// Extracts indivisible causal micro-pools (LSA `pool_size` generalized to compiler SESE/PDG chains):
/// groups tightly coupled `Write -> Verify/Test` and `TestFail -> FixWrite` pairs within a 2-step
/// horizon so Ward clustering and rewrites never split immediate cause-and-effect pairs.
pub fn extract_causal_micro_pools(ordered_nodes: &[&DagNode]) -> Vec<Vec<NodeId>> {
    let mut pools: Vec<Vec<NodeId>> = Vec::new();
    let mut claimed: HashSet<NodeId> = HashSet::new();

    for i in 0..ordered_nodes.len() {
        let a = ordered_nodes[i];
        if claimed.contains(&a.id) {
            continue;
        }
        let NodeKind::ToolSpan(ts_a) = &a.kind else {
            continue;
        };
        let a_is_write = ts_a
            .effects
            .iter()
            .any(|e| matches!(e, ToolEffect::Write { .. }));
        let a_is_fail = ts_a
            .effects
            .iter()
            .any(|e| matches!(e, ToolEffect::TestFail { .. }));
        if !a_is_write && !a_is_fail {
            continue;
        }

        let max_j = (i + 3).min(ordered_nodes.len());
        for b in &ordered_nodes[(i + 1)..max_j] {
            if claimed.contains(&b.id) {
                continue;
            }
            let NodeKind::ToolSpan(ts_b) = &b.kind else {
                continue;
            };
            let b_is_verify = ts_b
                .effects
                .iter()
                .any(|e| matches!(e, ToolEffect::TestPass { .. } | ToolEffect::TestFail { .. } | ToolEffect::Command { .. }));
            let b_is_write = ts_b
                .effects
                .iter()
                .any(|e| matches!(e, ToolEffect::Write { .. }));

            let coupled = (a_is_write && b_is_verify) || (a_is_fail && b_is_write);
            if coupled {
                claimed.insert(a.id);
                claimed.insert(b.id);
                pools.push(vec![a.id, b.id]);
                break;
            }
        }
    }
    pools
}
