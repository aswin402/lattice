use crate::types::NodeId;
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::Direction;
use std::collections::{HashMap, HashSet, VecDeque};

/// Edge types inside the Agent Program Dependence Graph (PDG).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdgEdgeKind {
    DataDep,
    ControlDep,
}

/// Layer 1b: Agent Program Dependence Graph (Weiser 1981; Ferrante et al. 1987).
/// Supports O(|V| + |E|) Backward Causal Slicing from the active frontier C_t
/// and shortest causal distance computation.
#[derive(Debug, Default)]
pub struct ProgramDependenceGraph {
    graph: DiGraph<NodeId, PdgEdgeKind>,
    index_map: HashMap<NodeId, NodeIndex>,
}

impl ProgramDependenceGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn ensure_node(&mut self, id: NodeId) -> NodeIndex {
        if let Some(&idx) = self.index_map.get(&id) {
            return idx;
        }
        let idx = self.graph.add_node(id);
        self.index_map.insert(id, idx);
        idx
    }

    /// Adds a directed causal edge `from -> to` (`from` produced state or control triggering `to`).
    pub fn add_edge(&mut self, from: NodeId, to: NodeId, kind: PdgEdgeKind) {
        if from == to {
            return;
        }
        let u = self.ensure_node(from);
        let v = self.ensure_node(to);
        if !self.graph.edges_connecting(u, v).any(|e| *e.weight() == kind) {
            self.graph.add_edge(u, v, kind);
        }
    }

    /// Backward Causal Slice: exact reverse reachability closure Slice(C_t) in O(|V| + |E|).
    /// Nodes outside this set are causally disconnected from active goals, errors, and edits.
    pub fn backward_slice(&self, frontier: &[NodeId]) -> HashSet<NodeId> {
        self.causal_distances(frontier).into_keys().collect()
    }

    /// Computes exact shortest backward causal hop distance from any frontier seed in C_t.
    pub fn causal_distances(&self, frontier: &[NodeId]) -> HashMap<NodeId, usize> {
        let mut dist: HashMap<NodeId, usize> = HashMap::new();
        let mut queue: VecDeque<(NodeIndex, usize)> = VecDeque::new();

        for &seed in frontier {
            if let Some(&idx) = self.index_map.get(&seed) {
                if dist.insert(seed, 0).is_none() {
                    queue.push_back((idx, 0));
                }
            }
        }

        while let Some((curr, d)) = queue.pop_front() {
            for pred in self.graph.neighbors_directed(curr, Direction::Incoming) {
                let pred_id = self.graph[pred];
                if let std::collections::hash_map::Entry::Vacant(e) = dist.entry(pred_id) {
                    e.insert(d + 1);
                    queue.push_back((pred, d + 1));
                }
            }
        }
        dist
    }

    /// Computes median causal hop radius among reachable non-seed nodes (for topology-derived PPR alpha_t).
    pub fn median_causal_radius(&self, frontier: &[NodeId]) -> f64 {
        let dists = self.causal_distances(frontier);
        let mut non_zero: Vec<usize> = dists.into_values().filter(|&d| d > 0).collect();
        if non_zero.is_empty() {
            return 2.0;
        }
        non_zero.sort_unstable();
        let mid = non_zero.len() / 2;
        if non_zero.len().is_multiple_of(2) {
            0.5 * (non_zero[mid - 1] + non_zero[mid]) as f64
        } else {
            non_zero[mid] as f64
        }
    }
}
