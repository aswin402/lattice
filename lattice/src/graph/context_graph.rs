use crate::types::{NodeId, ResourceKey};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

/// Typed vertex inside the Heterogeneous Agent Context Graph G_t.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GraphEntity {
    Turn(NodeId),
    Resource(String),
    Symbol(String),
    Error(String),
}

/// Layer 3b: Sublinear Heterogeneous Context Graph (G_t).
/// Unifies AST symbols, files, diagnostics, trajectory provenance, and sparse lexical neighbors.
/// Runs Andersen-Chung-Lang (FOCS 2006) Local Push ApproxPageRank in O(1 / (alpha_t * eps)),
/// completely independent of total repo/history size, with topology-derived alpha_t = 1/(1+r_eff).
#[derive(Debug, Default)]
pub struct HeterogeneousContextGraph {
    adj: BTreeMap<GraphEntity, BTreeMap<GraphEntity, f64>>,
    degree_sum: HashMap<GraphEntity, f64>,
    turn_entities: HashSet<NodeId>,
}

impl HeterogeneousContextGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_undirected_edge(&mut self, a: GraphEntity, b: GraphEntity, weight: f64) {
        if a == b || weight <= 0.0 || !weight.is_finite() {
            return;
        }
        if let GraphEntity::Turn(id) = a {
            self.turn_entities.insert(id);
        }
        if let GraphEntity::Turn(id) = b {
            self.turn_entities.insert(id);
        }
        let e1 = self.adj.entry(a.clone()).or_default();
        let prev1 = e1.get(&b).copied().unwrap_or(0.0);
        if weight > prev1 {
            e1.insert(b.clone(), weight);
            *self.degree_sum.entry(a.clone()).or_insert(0.0) += weight - prev1;
        }
        let e2 = self.adj.entry(b.clone()).or_default();
        let prev2 = e2.get(&a).copied().unwrap_or(0.0);
        if weight > prev2 {
            e2.insert(a, weight);
            *self.degree_sum.entry(b).or_insert(0.0) += weight - prev2;
        }
    }

    /// Links a trajectory turn to its accessed resources, extracted AST symbols, errors, and causal parents.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_turn_links(
        &mut self,
        node_id: NodeId,
        resources: &[ResourceKey],
        is_write: bool,
        symbols: &[String],
        error_sig: Option<&str>,
        causal_parents: &[NodeId],
        lexical_neighbors: &[(NodeId, f64)],
    ) {
        let turn_v = GraphEntity::Turn(node_id);
        self.turn_entities.insert(node_id);

        // Access-weighted provenance edges: Write (3.0) > Error-Hit (2.5) > Read (1.5).
        let res_w = if is_write {
            3.0
        } else if error_sig.is_some() {
            2.5
        } else {
            1.5
        };
        for r in resources {
            let rv = GraphEntity::Resource(r.to_string());
            self.add_undirected_edge(turn_v.clone(), rv.clone(), res_w);
            for sym in symbols.iter().take(24) {
                self.add_undirected_edge(rv.clone(), GraphEntity::Symbol(sym.clone()), 1.0);
            }
        }
        for sym in symbols.iter().take(24) {
            self.add_undirected_edge(turn_v.clone(), GraphEntity::Symbol(sym.clone()), 1.2);
        }
        if let Some(sig) = error_sig {
            let ev = GraphEntity::Error(sig.to_string());
            self.add_undirected_edge(turn_v.clone(), ev.clone(), 2.8);
            for r in resources {
                self.add_undirected_edge(ev.clone(), GraphEntity::Resource(r.to_string()), 2.0);
            }
        }
        for &cp in causal_parents {
            self.add_undirected_edge(turn_v.clone(), GraphEntity::Turn(cp), 2.0);
        }
        // Sparse similarity edges with adaptive degree k = ceil(log2(|V|)) for non-code connectivity.
        let k = ((self.turn_entities.len().max(2) as f64).log2().ceil() as usize).clamp(1, 8);
        for &(nbr, sim) in lexical_neighbors.iter().take(k) {
            self.add_undirected_edge(turn_v.clone(), GraphEntity::Turn(nbr), sim.clamp(0.1, 1.5));
        }
    }

    /// Computes topology-derived teleportation rate alpha_t = 1 / (1 + r_eff)
    /// (zero arbitrary 0.15/0.85 magic constant!).
    pub fn derive_alpha(median_causal_radius: f64) -> f64 {
        let r_eff = median_causal_radius.clamp(1.0, 6.0);
        1.0 / (1.0 + r_eff)
    }

    /// Andersen-Chung-Lang (FOCS 2006) Local Push ApproxPageRank (`acl_local_ppr`).
    /// Runs in O(1 / (alpha * eps)) time, completely independent of total graph size |V|.
    /// Returns normalized PPR scores over trajectory `NodeId`s in [0, 1].
    pub fn local_push_ppr(
        &self,
        seed_turns: &[NodeId],
        median_causal_radius: f64,
        epsilon: f64,
    ) -> HashMap<NodeId, f64> {
        if seed_turns.is_empty() || self.adj.is_empty() {
            return HashMap::new();
        }
        let alpha = Self::derive_alpha(median_causal_radius);
        let eps = epsilon.clamp(1e-5, 1e-2);

        // Borrow `&GraphEntity` keys directly from `self.adj` — ZERO String heap clones in push loop!
        let mut p: HashMap<&GraphEntity, f64> = HashMap::with_capacity(64);
        let mut r: HashMap<&GraphEntity, f64> = HashMap::with_capacity(128);
        let mut queue: VecDeque<&GraphEntity> = VecDeque::with_capacity(64);
        let mut in_queue: HashSet<&GraphEntity> = HashSet::with_capacity(64);

        let seed_mass = 1.0 / seed_turns.len() as f64;
        for &sid in seed_turns {
            let lookup = GraphEntity::Turn(sid);
            if let Some((ent_ref, _)) = self.adj.get_key_value(&lookup) {
                *r.entry(ent_ref).or_insert(0.0) += seed_mass;
                if in_queue.insert(ent_ref) {
                    queue.push_back(ent_ref);
                }
            }
        }

        // Bounded push loop guaranteeing sublinear runtime even on pathological hubs.
        let max_pushes = ((8.0 / (alpha * eps)) as usize).min(20_000);
        let mut pushes = 0usize;

        while let Some(u) = queue.pop_front() {
            in_queue.remove(u);
            let ru = r.get(u).copied().unwrap_or(0.0);
            let du = self.degree_sum.get(u).copied().unwrap_or(1.0).max(1e-9);
            if ru / du <= eps {
                continue;
            }
            // Push operation (ACL lazy random walk: 0.5 stay + 0.5 distribute to neighbors).
            *p.entry(u).or_insert(0.0) += alpha * ru;
            let rem = (1.0 - alpha) * ru;
            let stay = 0.5 * rem;
            r.insert(u, stay);

            if let Some(nbrs) = self.adj.get(u) {
                let scale = stay / du;
                for (v, &w) in nbrs {
                    let delta = scale * w;
                    let rv = r.entry(v).or_insert(0.0);
                    *rv += delta;
                    let dv = self.degree_sum.get(v).copied().unwrap_or(1.0).max(1e-9);
                    if *rv / dv > eps && in_queue.insert(v) {
                        queue.push_back(v);
                    }
                }
            }
            if stay / du > eps && in_queue.insert(u) {
                queue.push_back(u);
            }
            pushes += 1;
            if pushes >= max_pushes {
                break;
            }
        }

        // Extract and normalize Turn-node PPR scores to [0, 1].
        let mut out: HashMap<NodeId, f64> = HashMap::new();
        let mut max_val = 0.0_f64;
        for (ent, val) in p {
            if let GraphEntity::Turn(id) = *ent {
                if val > 0.0 {
                    max_val = max_val.max(val);
                    out.insert(id, val);
                }
            }
        }
        if max_val > 0.0 {
            for val in out.values_mut() {
                *val = (*val / max_val).clamp(0.0, 1.0);
            }
        }
        out
    }

    /// Projects the heterogeneous graph onto an undirected Turn-to-Turn weighted adjacency map
    /// (2-hop shared resource/symbol/error connections + direct turn links) for Leiden & Tarjan.
    pub fn turn_projection(&self, active_turns: &HashSet<NodeId>) -> BTreeMap<NodeId, BTreeMap<NodeId, f64>> {
        let mut proj: BTreeMap<NodeId, BTreeMap<NodeId, f64>> = BTreeMap::new();
        for &id in active_turns {
            proj.entry(id).or_default();
        }
        for &u in active_turns {
            let ent_u = GraphEntity::Turn(u);
            let Some(nbrs) = self.adj.get(&ent_u) else {
                continue;
            };
            for (mid, &w1) in nbrs {
                match mid {
                    GraphEntity::Turn(v) if *v != u && active_turns.contains(v) => {
                        *proj.entry(u).or_default().entry(*v).or_insert(0.0) += w1;
                    }
                    GraphEntity::Resource(_) | GraphEntity::Symbol(_) | GraphEntity::Error(_) => {
                        if let Some(mid_nbrs) = self.adj.get(mid) {
                            let deg = mid_nbrs.len().max(1) as f64;
                            for (dst, &w2) in mid_nbrs {
                                if let GraphEntity::Turn(v) = dst {
                                    if *v != u && active_turns.contains(v) {
                                        let shared_w = (w1 * w2).sqrt() / deg;
                                        *proj.entry(u).or_default().entry(*v).or_insert(0.0) +=
                                            shared_w;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        proj
    }

    /// Tarjan's O(|V| + |E|) Articulation-Point (Cut-Vertex) Finder on the active turn graph.
    /// Protects single-point bridge turns whose eviction would fracture causal coherence.
    pub fn find_articulation_turns(&self, active_turns: &HashSet<NodeId>) -> HashSet<NodeId> {
        let proj = self.turn_projection(active_turns);
        Self::find_articulation_turns_from_proj(&proj)
    }

    /// Reuses a precomputed `turn_projection` (avoids computing the O(|V|*d^2) projection twice!).
    pub fn find_articulation_turns_from_proj(
        proj: &BTreeMap<NodeId, BTreeMap<NodeId, f64>>,
    ) -> HashSet<NodeId> {
        let nodes: Vec<NodeId> = proj.keys().copied().collect();
        let mut disc: HashMap<NodeId, usize> = HashMap::new();
        let mut low: HashMap<NodeId, usize> = HashMap::new();
        let mut parent: HashMap<NodeId, Option<NodeId>> = HashMap::new();
        let mut articulation: HashSet<NodeId> = HashSet::new();
        let mut timer = 0usize;

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            u: NodeId,
            proj: &BTreeMap<NodeId, BTreeMap<NodeId, f64>>,
            disc: &mut HashMap<NodeId, usize>,
            low: &mut HashMap<NodeId, usize>,
            parent: &mut HashMap<NodeId, Option<NodeId>>,
            articulation: &mut HashSet<NodeId>,
            timer: &mut usize,
        ) {
            *timer += 1;
            disc.insert(u, *timer);
            low.insert(u, *timer);
            let mut children = 0usize;

            if let Some(nbrs) = proj.get(&u) {
                for (&v, &w) in nbrs {
                    if w < 0.25 {
                        continue;
                    }
                    if !disc.contains_key(&v) {
                        children += 1;
                        parent.insert(v, Some(u));
                        dfs(v, proj, disc, low, parent, articulation, timer);
                        let low_v = low[&v];
                        let low_u = low[&u];
                        low.insert(u, low_u.min(low_v));
                        let is_root = parent.get(&u).copied().flatten().is_none();
                        if is_root && children > 1 {
                            articulation.insert(u);
                        }
                        if !is_root && low_v >= disc[&u] {
                            articulation.insert(u);
                        }
                    } else if parent.get(&u).copied().flatten() != Some(v) {
                        let disc_v = disc[&v];
                        let low_u = low[&u];
                        low.insert(u, low_u.min(disc_v));
                    }
                }
            }
        }

        for u in nodes {
            if !disc.contains_key(&u) {
                parent.insert(u, None);
                dfs(
                    u,
                    proj,
                    &mut disc,
                    &mut low,
                    &mut parent,
                    &mut articulation,
                    &mut timer,
                );
            }
        }
        articulation
    }

    /// Layer 3d: Zero-LLM Adamic-Adar 2-hop structural link prediction score between two turns:
    /// `AA(u, v) = sum_{z in N(u) ∩ N(v)} 1 / ln(max(2, |N(z)|))`.
    /// Rare shared symbols/resources/errors carry far more weight than high-degree hubs.
    pub fn adamic_adar_score(&self, u: NodeId, v: NodeId) -> f64 {
        if u == v {
            return 0.0;
        }
        let ent_u = GraphEntity::Turn(u);
        let ent_v = GraphEntity::Turn(v);
        let (Some(nu), Some(nv)) = (self.adj.get(&ent_u), self.adj.get(&ent_v)) else {
            return 0.0;
        };
        let mut score = 0.0_f64;
        for shared in nu.keys() {
            if nv.contains_key(shared) {
                let deg = self.adj.get(shared).map_or(2, BTreeMap::len).max(2) as f64;
                score += 1.0 / deg.ln().max(0.5);
            }
        }
        score
    }

    /// Layer 3d: Zero-LLM Resource Allocation index between two turns:
    /// `RA(u, v) = sum_{z in N(u) ∩ N(v)} 1 / max(1, |N(z)|)`.
    pub fn resource_allocation_score(&self, u: NodeId, v: NodeId) -> f64 {
        if u == v {
            return 0.0;
        }
        let ent_u = GraphEntity::Turn(u);
        let ent_v = GraphEntity::Turn(v);
        let (Some(nu), Some(nv)) = (self.adj.get(&ent_u), self.adj.get(&ent_v)) else {
            return 0.0;
        };
        let mut score = 0.0_f64;
        for shared in nu.keys() {
            if nv.contains_key(shared) {
                let deg = self.adj.get(shared).map_or(1, BTreeMap::len).max(1) as f64;
                score += 1.0 / deg;
            }
        }
        score
    }

    /// Computes bounded 2-hop Shannon-IDF-weighted Adamic-Adar + Resource Allocation structural
    /// affinity from `seed_turns` to all active turns in `[0, 1)` (zero embeddings, zero LLMs).
    ///
    /// Ubiquitous bridge entities appearing in `>= 50%` of active turns have zero Shannon
    /// self-information (`ln(N/d) <= ln(2)`) and are automatically filtered out so generic tool
    /// names or boilerplate types never dilute structural link prediction. Bounded via smooth
    /// Michaelis-Menten saturation `val / (val + 1.0)` rather than `val / max`, preventing single
    /// weak links from inflating to `1.0`.
    pub fn structural_link_affinity(
        &self,
        seed_turns: &[NodeId],
        active_turns: &HashSet<NodeId>,
    ) -> HashMap<NodeId, f64> {
        let mut raw: BTreeMap<NodeId, f64> = BTreeMap::new();
        let n_active = active_turns.len().max(4) as f64;
        let ln_n = n_active.ln().max(1.0);
        let max_informative_deg = ((n_active * 0.45).floor() as usize).max(3);

        for &seed in seed_turns {
            let ent_s = GraphEntity::Turn(seed);
            let Some(ns) = self.adj.get(&ent_s) else {
                continue;
            };
            for mid in ns.keys() {
                // Traverse ONLY semantic bridge entities (Resource, Symbol, ErrorSig) — never direct Turn links.
                if matches!(mid, GraphEntity::Turn(_)) {
                    continue;
                }
                if let Some(mid_nbrs) = self.adj.get(mid) {
                    let deg_usize = mid_nbrs.len();
                    if deg_usize < 2 || deg_usize > max_informative_deg {
                        continue;
                    }
                    let deg = deg_usize as f64;
                    let shannon_idf = ((n_active / deg).ln().max(0.0) / ln_n).clamp(0.0, 1.0);
                    let aa_contrib = 1.0 / deg.ln().max(0.5);
                    let ra_contrib = 1.0 / deg;
                    let w = shannon_idf * (0.65 * aa_contrib + 0.35 * ra_contrib);
                    for dst in mid_nbrs.keys() {
                        if let GraphEntity::Turn(cand) = dst {
                            if *cand != seed && active_turns.contains(cand) {
                                *raw.entry(*cand).or_insert(0.0) += w;
                            }
                        }
                    }
                }
            }
        }

        let mut out = HashMap::with_capacity(raw.len());
        for (id, val) in raw {
            if val > 0.0 {
                let sat = (val / (val + 1.0)).clamp(0.0, 1.0);
                out.insert(id, sat);
            }
        }
        out
    }

    /// Layer 3d Distance Intelligence: Dijkstra multiplicative path confidence decay (`prod w_i`)
    /// from `seed_turns`, bounded by `max_hops`.
    /// Each edge confidence is mapped cleanly into `(0, 1]` via `edge_hop_decay * w/(w+1)`,
    /// returning highest-confidence path score in `[0, 1]` per reachable turn.
    pub fn multiplicative_path_confidence(
        &self,
        seed_turns: &[NodeId],
        edge_hop_decay: f64,
        max_hops: usize,
    ) -> HashMap<NodeId, f64> {
        use ordered_float::OrderedFloat;
        use std::collections::BinaryHeap;

        let decay = edge_hop_decay.clamp(0.3, 0.98);
        // Borrow `&GraphEntity` directly from `self.adj` (zero String clones!) and skip non-Turn
        // entities + heap pushes on the final hop (`hops + 1 == max_hops`, 100% bit-exact!).
        let mut best_ent: HashMap<&GraphEntity, f64> = HashMap::with_capacity(64);
        let mut best_turns: HashMap<NodeId, f64> = HashMap::with_capacity(64);
        let mut heap: BinaryHeap<(OrderedFloat<f64>, usize, &GraphEntity)> = BinaryHeap::new();

        for &sid in seed_turns {
            best_turns.insert(sid, 1.0);
            let lookup = GraphEntity::Turn(sid);
            if let Some((ent_ref, _)) = self.adj.get_key_value(&lookup) {
                best_ent.insert(ent_ref, 1.0);
                if max_hops > 0 {
                    heap.push((OrderedFloat(1.0), 0, ent_ref));
                }
            }
        }

        while let Some((OrderedFloat(conf), hops, u)) = heap.pop() {
            if conf < best_ent.get(u).copied().unwrap_or(0.0) - 1e-12 {
                continue;
            }
            if hops >= max_hops {
                continue;
            }
            let next_hops = hops + 1;
            let is_final_hop = next_hops >= max_hops;
            if let Some(nbrs) = self.adj.get(u) {
                for (v, &w) in nbrs {
                    if is_final_hop {
                        if let GraphEntity::Turn(tid) = *v {
                            let step_conf = decay * (w / (w + 1.0)).clamp(0.25, 1.0);
                            let next_conf = conf * step_conf;
                            let entry = best_turns.entry(tid).or_insert(0.0);
                            if next_conf > *entry {
                                *entry = next_conf;
                            }
                        }
                        continue;
                    }
                    let step_conf = decay * (w / (w + 1.0)).clamp(0.25, 1.0);
                    let next_conf = conf * step_conf;
                    if next_conf > best_ent.get(v).copied().unwrap_or(0.0) + 1e-6 {
                        best_ent.insert(v, next_conf);
                        if let GraphEntity::Turn(tid) = *v {
                            let entry = best_turns.entry(tid).or_insert(0.0);
                            if next_conf > *entry {
                                *entry = next_conf;
                            }
                        }
                        heap.push((OrderedFloat(next_conf), next_hops, v));
                    }
                }
            }
        }

        for val in best_turns.values_mut() {
            *val = val.clamp(0.0, 1.0);
        }
        best_turns
    }

    /// Removes an erased turn node and its incident edges cleanly (called by `ErasureCoordinator`).
    pub fn remove_turn_node(&mut self, id: NodeId) {
        let ent = GraphEntity::Turn(id);
        self.turn_entities.remove(&id);
        if let Some(nbrs) = self.adj.remove(&ent) {
            for (other, w) in nbrs {
                if let Some(other_map) = self.adj.get_mut(&other) {
                    other_map.remove(&ent);
                }
                if let Some(ds) = self.degree_sum.get_mut(&other) {
                    *ds = (*ds - w).max(0.0);
                }
            }
        }
        self.degree_sum.remove(&ent);
    }
}
