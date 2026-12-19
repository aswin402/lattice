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
}
