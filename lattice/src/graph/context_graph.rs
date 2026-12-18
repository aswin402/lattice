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

        let mut p: HashMap<GraphEntity, f64> = HashMap::new();
        let mut r: HashMap<GraphEntity, f64> = HashMap::new();
        let mut queue: VecDeque<GraphEntity> = VecDeque::new();
        let mut in_queue: HashSet<GraphEntity> = HashSet::new();

        let seed_mass = 1.0 / seed_turns.len() as f64;
        for &sid in seed_turns {
            let ent = GraphEntity::Turn(sid);
            *r.entry(ent.clone()).or_insert(0.0) += seed_mass;
            if in_queue.insert(ent.clone()) {
                queue.push_back(ent);
            }
        }

        // Bounded push loop guaranteeing sublinear runtime even on pathological hubs.
        let max_pushes = ((8.0 / (alpha * eps)) as usize).min(20_000);
        let mut pushes = 0usize;

        while let Some(u) = queue.pop_front() {
            in_queue.remove(&u);
            let ru = r.get(&u).copied().unwrap_or(0.0);
            let du = self.degree_sum.get(&u).copied().unwrap_or(1.0).max(1e-9);
            if ru / du <= eps {
                continue;
            }
            // Push operation (ACL lazy random walk: 0.5 stay + 0.5 distribute to neighbors).
            *p.entry(u.clone()).or_insert(0.0) += alpha * ru;
            let rem = (1.0 - alpha) * ru;
            r.insert(u.clone(), 0.5 * rem);

            if let Some(nbrs) = self.adj.get(&u) {
                for (v, &w) in nbrs {
                    let delta = 0.5 * rem * (w / du);
                    let rv = r.entry(v.clone()).or_insert(0.0);
                    *rv += delta;
                    let dv = self.degree_sum.get(v).copied().unwrap_or(1.0).max(1e-9);
                    if *rv / dv > eps && in_queue.insert(v.clone()) {
                        queue.push_back(v.clone());
                    }
                }
            }
            if r.get(&u).copied().unwrap_or(0.0) / du > eps && in_queue.insert(u.clone()) {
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
            if let GraphEntity::Turn(id) = ent {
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
                    &proj,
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
}
