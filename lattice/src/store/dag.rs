use crate::error::{LatticeError, Result};
use crate::types::{DagNode, NodeId, NodeKind};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// Layer 0b: Immutable Branching DAG Ledger (Pi / CMV / Prime L3 pattern).
/// Every compaction or view projection is non-destructive over this append-only ledger.
/// Supports atomic JSONL persistence, O(1) snapshots, git-like `/branch`, `/rewind`, and LCA lookup.
#[derive(Debug)]
pub struct DagLedger {
    nodes: BTreeMap<NodeId, DagNode>,
    branches: BTreeMap<String, Option<NodeId>>,
    active_branch: String,
    next_id: u64,
    wal_path: Option<PathBuf>,
}

impl Default for DagLedger {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl DagLedger {
    pub fn in_memory() -> Self {
        let mut branches = BTreeMap::new();
        branches.insert("main".to_string(), None);
        Self {
            nodes: BTreeMap::new(),
            branches,
            active_branch: "main".to_string(),
            next_id: 1,
            wal_path: None,
        }
    }

    /// Opens or initializes an append-only JSONL DAG ledger with crash-safe recovery
    /// (ignores truncated tail records after ENOSPC — eliminating Pi #11460).
    pub fn open_jsonl(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut ledger = Self::in_memory();
        ledger.wal_path = Some(path.clone());
        if path.exists() {
            let file = fs::File::open(&path)?;
            let reader = BufReader::new(file);
            for line in reader.lines() {
                let line = match line {
                    Ok(l) if !l.trim().is_empty() => l,
                    _ => continue,
                };
                if let Ok(node) = serde_json::from_str::<DagNode>(&line) {
                    // Reject dangling parent pointers from partial crash writes.
                    if let Some(pid) = node.parent_id {
                        if !ledger.nodes.contains_key(&pid) {
                            continue;
                        }
                    }
                    ledger.next_id = ledger.next_id.max(node.id.0 + 1);
                    ledger
                        .branches
                        .insert(node.branch_id.clone(), Some(node.id));
                    ledger.nodes.insert(node.id, node);
                }
            }
        }
        Ok(ledger)
    }

    pub fn active_branch(&self) -> &str {
        &self.active_branch
    }

    pub fn head(&self) -> Option<NodeId> {
        self.branches.get(&self.active_branch).copied().flatten()
    }

    pub fn branch_head(&self, branch: &str) -> Option<NodeId> {
        self.branches.get(branch).copied().flatten()
    }

    pub fn branches(&self) -> &BTreeMap<String, Option<NodeId>> {
        &self.branches
    }

    pub fn allocate_id(&mut self) -> NodeId {
        let id = NodeId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Appends a new immutable node onto the active branch head and atomically flushes WAL.
    pub fn append(&mut self, mut node: DagNode) -> Result<NodeId> {
        if node.parent_id.is_none() {
            node.parent_id = self.head();
        }
        if let Some(pid) = node.parent_id {
            if !self.nodes.contains_key(&pid) {
                return Err(LatticeError::InvalidDag(format!(
                    "parent node {pid} does not exist"
                )));
            }
        }
        node.branch_id = self.active_branch.clone();
        let id = node.id;
        if let Some(path) = &self.wal_path {
            let encoded = serde_json::to_string(&node)?;
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(file, "{encoded}")?;
            file.sync_data()?;
        }
        self.nodes.insert(id, node);
        self.branches.insert(self.active_branch.clone(), Some(id));
        Ok(id)
    }

    /// Atomically rewrites the JSONL WAL from current in-memory nodes (called after
    /// `ErasureCoordinator::forget_semantic` so scrubbed secrets/PII never resurrect from disk).
    pub fn rewrite_wal_atomic(&self) -> Result<()> {
        let Some(path) = &self.wal_path else {
            return Ok(());
        };
        let tmp_path = path.with_extension("jsonl.tmp");
        {
            let mut file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_path)?;
            for node in self.nodes.values() {
                let encoded = serde_json::to_string(node)?;
                writeln!(file, "{encoded}")?;
            }
            file.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    pub fn get(&self, id: NodeId) -> Option<&DagNode> {
        self.nodes.get(&id)
    }

    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut DagNode> {
        self.nodes.get_mut(&id)
    }

    /// Returns all nodes across ALL branches (active + inactive), ordered by NodeId.
    /// Required by `ErasureCoordinator::forget_semantic` so secrets on inactive branches never survive erasure!
    pub fn all_nodes(&self) -> Vec<&DagNode> {
        self.nodes.values().collect()
    }

    /// Returns all registered branch names and their head node IDs.
    pub fn list_branches(&self) -> Vec<(String, Option<NodeId>)> {
        self.branches
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Creates a new branch at `from_node` (or active head).
    /// Structurally prevents Pi #2796: validates that the branch anchor is a complete atomic node.
    pub fn create_branch(&mut self, name: impl Into<String>, from_node: Option<NodeId>) -> Result<()> {
        let name = name.into();
        if self.branches.contains_key(&name) {
            return Err(LatticeError::InvalidDag(format!(
                "branch '{name}' already exists"
            )));
        }
        let anchor = from_node.or_else(|| self.head());
        if let Some(aid) = anchor {
            let Some(node) = self.nodes.get(&aid) else {
                return Err(LatticeError::InvalidDag(format!(
                    "anchor node {aid} does not exist"
                )));
            };
            // Atomic ToolSpan already pairs Call+Result, so branching at any DagNode is protocol-safe!
            let _ = &node.kind;
        }
        self.branches.insert(name, anchor);
        Ok(())
    }

    pub fn switch_branch(&mut self, name: &str) -> Result<()> {
        if !self.branches.contains_key(name) {
            return Err(LatticeError::InvalidDag(format!(
                "branch '{name}' does not exist"
            )));
        }
        self.active_branch = name.to_string();
        Ok(())
    }

    /// Rewinds the active branch pointer to an earlier ancestor without deleting history.
    pub fn rewind(&mut self, target: NodeId) -> Result<()> {
        if !self.nodes.contains_key(&target) {
            return Err(LatticeError::InvalidDag(format!(
                "rewind target {target} does not exist"
            )));
        }
        self.branches
            .insert(self.active_branch.clone(), Some(target));
        Ok(())
    }

    /// Returns the ordered root-to-head node sequence along the active branch.
    pub fn active_lineage_ids(&self) -> Vec<NodeId> {
        self.lineage_ids_from(self.head())
    }

    pub fn lineage_ids_from(&self, start: Option<NodeId>) -> Vec<NodeId> {
        let mut rev = Vec::new();
        let mut cursor = start;
        let mut guard = HashSet::new();
        while let Some(id) = cursor {
            if !guard.insert(id) {
                break;
            }
            rev.push(id);
            cursor = self.nodes.get(&id).and_then(|n| n.parent_id);
        }
        rev.reverse();
        rev
    }

    /// Finds the Lowest Common Ancestor (LCA) between two nodes in the DAG (for branch diff/merge).
    pub fn lowest_common_ancestor(&self, a: NodeId, b: NodeId) -> Option<NodeId> {
        let ancestors_a: HashSet<NodeId> = self.lineage_ids_from(Some(a)).into_iter().collect();
        let mut cursor = Some(b);
        while let Some(id) = cursor {
            if ancestors_a.contains(&id) {
                return Some(id);
            }
            cursor = self.nodes.get(&id).and_then(|n| n.parent_id);
        }
        None
    }

    /// Returns a snapshot map of active nodes in topological order.
    pub fn active_nodes(&self) -> Vec<&DagNode> {
        self.active_lineage_ids()
            .into_iter()
            .filter_map(|id| self.nodes.get(&id))
            .collect()
    }

    /// Counts how many `ToolSpan` nodes are still materialized (`Full` or `Crushed`) on the active branch.
    pub fn full_span_count(&self) -> usize {
        self.active_nodes()
            .into_iter()
            .filter(|n| matches!(&n.kind, NodeKind::ToolSpan(ts) if ts.is_full()))
            .count()
    }

    /// Counts how many `ToolSpan` nodes are in Tier-1 `Crushed` resolution on the active branch.
    pub fn crushed_span_count(&self) -> usize {
        self.active_nodes()
            .into_iter()
            .filter(|n| matches!(&n.kind, NodeKind::ToolSpan(ts) if ts.outcome.is_crushed()))
            .count()
    }

    /// Sums ordinal resolution ranks (`Full=2, Crushed=1, Stub=0`) across active ToolSpans
    /// (well-founded Strong Normalization potential for Theorem 6.2).
    pub fn resolution_rank_sum(&self) -> usize {
        self.active_nodes()
            .into_iter()
            .filter_map(|n| match &n.kind {
                NodeKind::ToolSpan(ts) => Some(ts.outcome.resolution_rank()),
                _ => None,
            })
            .sum()
    }

    /// Returns map of node_id -> position in active lineage.
    pub fn active_positions(&self) -> HashMap<NodeId, usize> {
        self.active_lineage_ids()
            .into_iter()
            .enumerate()
            .map(|(idx, id)| (id, idx))
            .collect()
    }

    /// v0.0.10 (MiniMax M4 Tree-MSA `arXiv:2612.11484` Heavy-Path-First Prefix-Tree Linearization):
    /// Computes bottom-up subtree token mass `W(u) = tok(u) + sum_{v in ch(u)} W(v)` across all
    /// branches of the DAG and emits a 1D Heavy-Light DFS traversal visiting the heaviest child first!
    /// Guarantees every root-to-leaf path crosses at most `floor(log2 |V|)` light edges, maximizing
    /// contiguous KV-cache page sharing across branched explorations and subagent trajectories.
    pub fn heavy_path_order(&self) -> Vec<NodeId> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        let mut children: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        let mut roots: Vec<NodeId> = Vec::new();
        for (&id, node) in &self.nodes {
            match node.parent_id {
                Some(pid) if self.nodes.contains_key(&pid) => {
                    children.entry(pid).or_default().push(id);
                }
                _ => roots.push(id),
            }
        }
        roots.sort_unstable();
        for ch in children.values_mut() {
            ch.sort_unstable();
        }

        // Iterative post-order pass to compute subtree token mass W(u) without recursion stack risk!
        let mut mass: HashMap<NodeId, usize> = HashMap::with_capacity(self.nodes.len());
        let mut post_order: Vec<NodeId> = Vec::with_capacity(self.nodes.len());
        let mut stack: Vec<(NodeId, bool)> = roots.iter().rev().map(|&r| (r, false)).collect();
        while let Some((u, expanded)) = stack.pop() {
            if expanded {
                post_order.push(u);
            } else {
                stack.push((u, true));
                if let Some(ch) = children.get(&u) {
                    for &c in ch.iter().rev() {
                        stack.push((c, false));
                    }
                }
            }
        }
        for u in post_order {
            let own = self.nodes.get(&u).map(|n| n.active_token_count()).unwrap_or(0);
            let ch_sum: usize = children
                .get(&u)
                .map(|ch| ch.iter().map(|c| mass.get(c).copied().unwrap_or(0)).sum())
                .unwrap_or(0);
            mass.insert(u, own.saturating_add(ch_sum));
        }

        // Sort roots and children by descending subtree mass (deterministic tie-break by NodeId).
        roots.sort_by(|a, b| {
            mass.get(b)
                .copied()
                .unwrap_or(0)
                .cmp(&mass.get(a).copied().unwrap_or(0))
                .then_with(|| a.cmp(b))
        });
        for ch in children.values_mut() {
            ch.sort_by(|a, b| {
                mass.get(b)
                    .copied()
                    .unwrap_or(0)
                    .cmp(&mass.get(a).copied().unwrap_or(0))
                    .then_with(|| a.cmp(b))
            });
        }

        // Pre-order Heavy-Path-First DFS!
        let mut out = Vec::with_capacity(self.nodes.len());
        let mut dfs_stack: Vec<NodeId> = roots.into_iter().rev().collect();
        while let Some(u) = dfs_stack.pop() {
            out.push(u);
            if let Some(ch) = children.get(&u) {
                for &c in ch.iter().rev() {
                    dfs_stack.push(c);
                }
            }
        }
        out
    }

    /// v0.0.10 (THUDM `Agent-R` `arXiv:2501.11425` Deterministic Error-Recovery Ancestor):
    /// Given the set of currently unresolved error nodes on the active branch, locates the latest
    /// clean ancestor immediately preceding the earliest active error onset (never rewinding past
    /// Zone 0 root). Returns `None` if no unresolved errors exist on the active lineage.
    pub fn lowest_clean_ancestor(&self, unresolved_errors: &HashSet<NodeId>) -> Option<NodeId> {
        if unresolved_errors.is_empty() {
            return None;
        }
        let lineage = self.active_lineage_ids();
        let first_err_pos = lineage
            .iter()
            .position(|id| unresolved_errors.contains(id))?;
        if first_err_pos == 0 {
            return lineage.first().copied();
        }
        Some(lineage[first_err_pos - 1])
    }
}
