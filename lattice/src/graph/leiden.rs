use crate::types::NodeId;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

/// Historical sub-task community detected by Leiden + Conductance phi(C).
#[derive(Debug, Clone)]
pub struct CommunityFoldCandidate {
    pub community_id: usize,
    pub members: Vec<NodeId>,
    pub conductance: f64,
    pub baseline_conductance: f64,
    pub total_tokens: usize,
}

/// Layer 3c: Leiden-style Community Detection (Local Moving + Connectedness Refinement)
/// & Parameter-Free Conductance phi(C) Folding Filter (Traag, Waltman, & van Eck 2019).
/// Guarantees every detected community is internally well-connected before proposing R_fold.
pub fn detect_leiden_communities(
    turn_adj: &BTreeMap<NodeId, BTreeMap<NodeId, f64>>,
) -> HashMap<NodeId, usize> {
    let nodes: Vec<NodeId> = turn_adj.keys().copied().collect();
    if nodes.is_empty() {
        return HashMap::new();
    }

    let mut total_weight = 0.0_f64;
    let mut deg: HashMap<NodeId, f64> = HashMap::with_capacity(nodes.len());
    for (&u, nbrs) in turn_adj {
        let d: f64 = nbrs.values().sum();
        deg.insert(u, d);
        total_weight += d;
    }
    let two_m = total_weight.max(1e-9);

    // Phase 1: Local Moving (Modularity gain maximization).
    let mut comm: HashMap<NodeId, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let mut comm_vol: HashMap<usize, f64> = nodes
        .iter()
        .enumerate()
        .map(|(i, &id)| (i, deg.get(&id).copied().unwrap_or(0.0)))
        .collect();

    for _iter in 0..12 {
        let mut moved = false;
        for &u in &nodes {
            let curr_c = comm[&u];
            let k_u = deg.get(&u).copied().unwrap_or(0.0);
            if k_u <= 0.0 {
                continue;
            }
            let mut nbr_comm_w: BTreeMap<usize, f64> = BTreeMap::new();
            if let Some(nbrs) = turn_adj.get(&u) {
                for (&v, &w) in nbrs {
                    *nbr_comm_w.entry(comm[&v]).or_insert(0.0) += w;
                }
            }

            // Temporarily remove u from curr_c.
            let old_vol = comm_vol.get(&curr_c).copied().unwrap_or(0.0) - k_u;
            let k_u_in_curr = nbr_comm_w.get(&curr_c).copied().unwrap_or(0.0);
            let remove_loss = k_u_in_curr - (k_u * old_vol) / two_m;

            let mut best_c = curr_c;
            let mut best_gain = 1e-9;
            for (&cand_c, &k_u_in_cand) in &nbr_comm_w {
                if cand_c == curr_c {
                    continue;
                }
                let cand_vol = comm_vol.get(&cand_c).copied().unwrap_or(0.0);
                let add_gain = k_u_in_cand - (k_u * cand_vol) / two_m;
                let net = add_gain - remove_loss;
                if net > best_gain {
                    best_gain = net;
                    best_c = cand_c;
                }
            }

            if best_c != curr_c {
                *comm_vol.entry(curr_c).or_insert(0.0) -= k_u;
                *comm_vol.entry(best_c).or_insert(0.0) += k_u;
                comm.insert(u, best_c);
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }

    // Phase 2: Leiden Refinement — split any accidentally disconnected community into
    // strictly connected components so every final community is guaranteed well-connected!
    let mut grouped: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
    for (&u, &c) in &comm {
        grouped.entry(c).or_default().push(u);
    }

    let mut refined: HashMap<NodeId, usize> = HashMap::with_capacity(nodes.len());
    let mut next_cid = 0usize;
    for mut members in grouped.into_values() {
        members.sort_unstable();
        let member_set: HashSet<NodeId> = members.iter().copied().collect();
        let mut visited: HashSet<NodeId> = HashSet::new();
        for &start in &members {
            if !visited.insert(start) {
                continue;
            }
            let cid = next_cid;
            next_cid += 1;
            let mut q = VecDeque::new();
            q.push_back(start);
            while let Some(curr) = q.pop_front() {
                refined.insert(curr, cid);
                if let Some(nbrs) = turn_adj.get(&curr) {
                    for (&v, &w) in nbrs {
                        if w > 0.0 && member_set.contains(&v) && visited.insert(v) {
                            q.push_back(v);
                        }
                    }
                }
            }
        }
    }
    refined
}

/// Computes exact Graph Conductance phi(C) = cut(C, V\C) / min(vol(C), vol(V\C)).
pub fn community_conductance(
    members: &HashSet<NodeId>,
    turn_adj: &BTreeMap<NodeId, BTreeMap<NodeId, f64>>,
    total_vol: f64,
) -> f64 {
    let mut vol_c = 0.0_f64;
    let mut cut_c = 0.0_f64;
    for &u in members {
        if let Some(nbrs) = turn_adj.get(&u) {
            for (&v, &w) in nbrs {
                vol_c += w;
                if !members.contains(&v) {
                    cut_c += w;
                }
            }
        }
    }
    let denom = vol_c.min((total_vol - vol_c).max(0.0));
    if denom <= 1e-9 {
        1.0
    } else {
        (cut_c / denom).clamp(0.0, 1.0)
    }
}

/// Evaluates all Leiden communities against the 3 parameter-free folding axioms:
/// (1) Closure: C cap S_pin = empty and disjoint from frontier;
/// (2) Isolation: phi(C) < graph baseline phi_bar;
/// (3) MDL Compression Gain: L(FoldNode) < L(C).
pub fn find_leiden_fold_candidates(
    turn_adj: &BTreeMap<NodeId, BTreeMap<NodeId, f64>>,
    communities: &HashMap<NodeId, usize>,
    pinned_set: &HashSet<NodeId>,
    frontier_set: &HashSet<NodeId>,
    token_sizes: &HashMap<NodeId, usize>,
) -> Vec<CommunityFoldCandidate> {
    let total_vol: f64 = turn_adj
        .values()
        .flat_map(|m| m.values())
        .sum::<f64>()
        .max(1e-9);

    let mut groups: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
    for (&u, &cid) in communities {
        groups.entry(cid).or_default().push(u);
    }

    // Compute empirical mean conductance across multi-node communities as adaptive baseline phi_bar.
    let mut cond_map: HashMap<usize, f64> = HashMap::new();
    let mut cond_sum = 0.0;
    let mut cond_cnt = 0usize;
    for (&cid, members) in &groups {
        if members.len() >= 3 {
            let mset: HashSet<NodeId> = members.iter().copied().collect();
            let phi = community_conductance(&mset, turn_adj, total_vol);
            cond_map.insert(cid, phi);
            cond_sum += phi;
            cond_cnt += 1;
        }
    }
    if cond_cnt == 0 {
        return Vec::new();
    }
    let phi_bar = (cond_sum / cond_cnt as f64).min(0.65);

    let mut out = Vec::new();
    for (cid, mut members) in groups {
        if members.len() < 3 {
            continue;
        }
        let touches_pin_or_frontier = members
            .iter()
            .any(|id| pinned_set.contains(id) || frontier_set.contains(id));
        if touches_pin_or_frontier {
            continue;
        }
        let phi = cond_map.get(&cid).copied().unwrap_or(1.0);
        let total_tokens: usize = members
            .iter()
            .map(|id| token_sizes.get(id).copied().unwrap_or(0))
            .sum();

        // MDL strict compression check: FoldNode compact interface costs ~55 tokens.
        if phi <= phi_bar && total_tokens > 110 {
            members.sort_unstable();
            out.push(CommunityFoldCandidate {
                community_id: cid,
                members,
                conductance: phi,
                baseline_conductance: phi_bar,
                total_tokens,
            });
        }
    }
    out.sort_by(|a, b| {
        a.conductance
            .total_cmp(&b.conductance)
            .then_with(|| a.community_id.cmp(&b.community_id))
    });
    out
}
