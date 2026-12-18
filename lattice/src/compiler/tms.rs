//! Layer 1d: Typed Relation Graph (`Updates` / `Extends` / `Derives`) & SCC-Safe DRed
//! (Delete-and-Rederive) Justification-Based Truth Maintenance System (TMS).
//!
//! Upgrades both Supermemory's typed memory graph (`updates`/`extends`/`derives`) and
//! Semantica's non-recursive `TruthMaintenanceSession`:
//! - `Updates`: exact SSA supersession (`R_kill`)
//! - `Extends`: compatible disjoint AST symbol/line-interval enrichment (does NOT kill predecessor)
//! - `Derives`: strictly provenance-bound derived artifacts/lessons/folds carrying explicit premise sets
//! - **Well-Founded DRed Fixpoint (Gupta, Mumick, Subrahmanian SIGMOD 1993):**
//!   Transitively retracts derived items when any upstream premise is SSA-killed, TTL-expired,
//!   or erased, while soundly rejecting cyclic self-supporting ghost loops (`A <-> B`) once
//!   their external grounded base fact is gone!

use crate::types::NodeId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

/// Typed epistemic/structural relation between trajectory nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RelationKind {
    /// New state contradicts/supersedes predecessor (triggers SSA `R_kill` + DRed retraction).
    Updates,
    /// Compatible non-contradictory enrichment (disjoint AST symbol/line interval or extra detail; no kill).
    Extends,
    /// Provenance-bound derivation (e.g. `FoldNode`, `ResolvedLesson`, `DecisionRecord`, PPMI bridge).
    Derives,
    /// OKF v0.3 explicit supersession pointer (`superseded_by`) linking deprecated items to replacements.
    SupersededBy,
}

/// Knowledge Catalog `EntryLink`-inspired deterministic glossary relation kind (zero LLM, local only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GlossaryLinkKind {
    /// Symmetric equivalence class (`k8s <-> kubernetes`, `wal <-> write_ahead_log`) via union-find.
    SynonymOf,
    /// Directed definitional link (`concept -> definition`).
    Defines,
    /// Directed weak association (`concept -> related_concept`).
    RelatedTo,
}

/// Deterministic local glossary edge bridging zero-overlap domain aliases (attacks NoLiMa gap!).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GlossaryLink {
    pub source: String,
    pub target: String,
    pub kind: GlossaryLinkKind,
}

/// Deterministic Union-Find Glossary Graph for zero-LLM, zero-embedding synonym canonicalization.
/// Bridges zero-lexical-overlap aliases (`k8s <-> kubernetes`, `jwt <-> bearer_token`) inside
/// `CorpusBm25`, `FtsIndex`, `ClosedBlockWardTree`, and `DecisionLedger::find_precedents`.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct GlossaryGraph {
    links: BTreeSet<GlossaryLink>,
    /// Union-find parent table for `SynonymOf` equivalence classes (rebuilt cleanly on load/scrub).
    #[serde(skip)]
    syn_parent: BTreeMap<String, String>,
    /// Canonical representative -> sorted member terms in the synonym equivalence class.
    #[serde(skip)]
    syn_classes: BTreeMap<String, BTreeSet<String>>,
    /// Directed `Defines` / `RelatedTo` neighbors (normalized lowercase terms).
    #[serde(skip)]
    assoc: BTreeMap<String, BTreeSet<String>>,
}

impl GlossaryGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.links.len()
    }

    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }

    pub fn links(&self) -> &BTreeSet<GlossaryLink> {
        &self.links
    }

    /// Registers one glossary link (`SynonymOf`, `Defines`, or `RelatedTo`) and rebuilds indices.
    pub fn register_link(
        &mut self,
        source: impl Into<String>,
        target: impl Into<String>,
        kind: GlossaryLinkKind,
    ) -> bool {
        let s = normalize_glossary_term(&source.into());
        let t = normalize_glossary_term(&target.into());
        if s.is_empty() || t.is_empty() || s == t {
            return false;
        }
        let inserted = self.links.insert(GlossaryLink {
            source: s,
            target: t,
            kind,
        });
        if inserted {
            self.rebuild_indices();
        }
        inserted
    }

    /// Registers a batch of glossary links atomically, returning count inserted.
    pub fn register_links(&mut self, batch: Vec<GlossaryLink>) -> usize {
        let mut added = 0usize;
        for link in batch {
            let s = normalize_glossary_term(&link.source);
            let t = normalize_glossary_term(&link.target);
            if !s.is_empty()
                && !t.is_empty()
                && s != t
                && self.links.insert(GlossaryLink {
                    source: s,
                    target: t,
                    kind: link.kind,
                })
            {
                added += 1;
            }
        }
        if added > 0 {
            self.rebuild_indices();
        }
        added
    }

    /// Rebuilds union-find `SynonymOf` equivalence classes and `Defines`/`RelatedTo` adjacency.
    pub fn rebuild_indices(&mut self) {
        self.syn_parent.clear();
        self.syn_classes.clear();
        self.assoc.clear();

        let snapshot: Vec<GlossaryLink> = self.links.iter().cloned().collect();
        for link in &snapshot {
            match link.kind {
                GlossaryLinkKind::SynonymOf => {
                    self.uf_union(&link.source, &link.target);
                }
                GlossaryLinkKind::Defines | GlossaryLinkKind::RelatedTo => {
                    self.assoc
                        .entry(link.source.clone())
                        .or_default()
                        .insert(link.target.clone());
                    self.assoc
                        .entry(link.target.clone())
                        .or_default()
                        .insert(link.source.clone());
                }
            }
        }

        let all_keys: Vec<String> = self.syn_parent.keys().cloned().collect();
        for k in all_keys {
            let root = self.uf_find(&k);
            self.syn_classes.entry(root).or_default().insert(k);
        }
    }

    /// Returns the deterministic canonical representative of `term` if present in a `SynonymOf` class.
    pub fn canonical_term(&self, term: &str) -> String {
        let norm = normalize_glossary_term(term);
        if !self.syn_parent.contains_key(&norm) {
            return norm;
        }
        let mut curr = norm;
        let mut steps = 0usize;
        while let Some(p) = self.syn_parent.get(&curr) {
            if p == &curr || steps > 64 {
                break;
            }
            curr = p.clone();
            steps += 1;
        }
        curr
    }

    /// Expands query tokens via exact `SynonymOf` equivalence classes (weight `0.90`) and 1-hop
    /// `Defines`/`RelatedTo` terms (weight `0.55`), returning only newly added alias terms!
    pub fn expand_terms(&self, query_terms: &[String], max_expand: usize) -> Vec<(String, f64)> {
        if self.links.is_empty() || query_terms.is_empty() || max_expand == 0 {
            return Vec::new();
        }
        let orig_set: HashSet<String> = query_terms
            .iter()
            .map(|t| normalize_glossary_term(t))
            .collect();
        let mut out: BTreeMap<String, f64> = BTreeMap::new();

        for q in &orig_set {
            // 1. Exact SynonymOf equivalence class members (including multi-token split sub-identifiers!).
            if self.syn_parent.contains_key(q) {
                let root = self.canonical_term(q);
                if let Some(members) = self.syn_classes.get(&root) {
                    for m in members {
                        if !orig_set.contains(m) {
                            let entry = out.entry(m.clone()).or_insert(0.0);
                            if 0.90 > *entry {
                                *entry = 0.90;
                            }
                            // Also expose underscore-split parts (`write_ahead_log` -> `write`, `ahead`, `log`)
                            for sub in m.split('_').filter(|s| s.len() >= 2) {
                                if !orig_set.contains(sub) {
                                    let se = out.entry(sub.to_string()).or_insert(0.0);
                                    if 0.72 > *se {
                                        *se = 0.72;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // 2. 1-hop Defines / RelatedTo terms.
            if let Some(rel) = self.assoc.get(q) {
                for r in rel {
                    if !orig_set.contains(r) {
                        let entry = out.entry(r.clone()).or_insert(0.0);
                        if 0.55 > *entry {
                            *entry = 0.55;
                        }
                    }
                }
            }
        }

        let mut ranked: Vec<(String, f64)> = out.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(max_expand);
        ranked
    }

    /// Expands a raw query string by appending deterministic synonym aliases (for FTS5 / WardTree).
    pub fn expand_query_string(&self, query: &str, max_expand: usize) -> String {
        if self.links.is_empty() {
            return query.to_string();
        }
        let toks = crate::info::lexical::tokenize_identifiers(query);
        let expanded = self.expand_terms(&toks, max_expand);
        if expanded.is_empty() {
            return query.to_string();
        }
        let extra: Vec<&str> = expanded.iter().map(|(t, _)| t.as_str()).collect();
        format!("{query} {}", extra.join(" "))
    }

    /// Scrubs any glossary link mentioning `needle` (called by `ErasureCoordinator`).
    pub fn remove_matching(&mut self, needle: &str) -> usize {
        let q = needle.to_ascii_lowercase();
        if q.is_empty() {
            return 0;
        }
        let before = self.links.len();
        self.links
            .retain(|l| !l.source.contains(&q) && !l.target.contains(&q));
        let removed = before.saturating_sub(self.links.len());
        if removed > 0 {
            self.rebuild_indices();
        }
        removed
    }

    fn uf_find(&mut self, x: &str) -> String {
        if !self.syn_parent.contains_key(x) {
            self.syn_parent.insert(x.to_string(), x.to_string());
            return x.to_string();
        }
        let mut root = x.to_string();
        let mut steps = 0usize;
        while let Some(p) = self.syn_parent.get(&root) {
            if p == &root || steps > 64 {
                break;
            }
            root = p.clone();
            steps += 1;
        }
        // Path compression
        let mut curr = x.to_string();
        steps = 0;
        while let Some(p) = self.syn_parent.get(&curr).cloned() {
            if p == root || steps > 64 {
                break;
            }
            self.syn_parent.insert(curr, root.clone());
            curr = p;
            steps += 1;
        }
        root
    }

    fn uf_union(&mut self, a: &str, b: &str) {
        let ra = self.uf_find(a);
        let rb = self.uf_find(b);
        if ra != rb {
            // Deterministic lexicographically smallest canonical representative.
            if ra < rb {
                self.syn_parent.insert(rb, ra);
            } else {
                self.syn_parent.insert(ra, rb);
            }
        }
    }
}

fn normalize_glossary_term(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
        .trim_matches('_')
        .to_string()
}

/// Deterministically extracts OKF/CommonMark footnote reference IDs (`[^id]`) from Markdown text
/// (excluding footnote definitions `[^id]:` at line start) for DRed TMS premise grounding!
pub fn extract_markdown_footnote_ids(markdown: &str) -> Vec<String> {
    let mut ids = BTreeSet::new();
    for line in markdown.lines() {
        let trimmed = line.trim_start();
        let scan = if trimmed.starts_with("[^") && trimmed.contains("]:") {
            // Skip the definition header itself so only body citations count, or scan after `]:`
            match trimmed.split_once("]:") {
                Some((_, rest)) => rest,
                None => continue,
            }
        } else {
            line
        };
        let bytes = scan.as_bytes();
        let mut i = 0usize;
        while i + 3 < bytes.len() {
            if bytes[i] == b'[' && bytes[i + 1] == b'^' {
                if let Some(rel_end) = scan[i + 2..].find(']') {
                    let candidate = &scan[i + 2..i + 2 + rel_end];
                    if !candidate.is_empty()
                        && candidate.len() <= 64
                        && candidate
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                    {
                        ids.insert(candidate.to_string());
                    }
                    i += 2 + rel_end + 1;
                    continue;
                }
            }
            i += 1;
        }
    }
    ids.into_iter().collect()
}

/// Typed directed edge inside the Truth Maintenance Graph.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TypedRelationEdge {
    pub from: NodeId,
    pub to: NodeId,
    pub kind: RelationKind,
}

/// Policy controlling when a grounded derived artifact remains valid for prompt assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ValidityPolicy {
    /// Valid as long as at least one justification clause has all premises currently grounded.
    Dependencies,
    /// Valid only when the exact snapshot revision matches.
    Snapshot { required_revision: u64 },
}

/// Derived artifact registered in the Truth Maintenance Graph (e.g. lesson, fold, decision, summary).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DerivedArtifact {
    pub id: String,
    pub node_id: Option<NodeId>,
    pub kind: String,
    /// Disjunctive Normal Form (OR-of-ANDs) of support clauses:
    /// derived item is grounded iff there exists a clause where EVERY premise is well-founded grounded.
    pub justifications: Vec<BTreeSet<NodeId>>,
    pub policy: ValidityPolicy,
    pub grounded: bool,
    pub grounding_depth: Option<usize>,
}

/// Optional AST line/symbol interval used to distinguish `Extends` (disjoint) vs `Updates` (overlapping).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineSpan {
    pub start_line: usize,
    pub end_line: usize,
}

impl LineSpan {
    pub fn overlaps(&self, other: &Self) -> bool {
        self.start_line <= other.end_line && other.start_line <= self.end_line
    }
}

/// Deterministically classifies whether a new read/observation on the same file `Extends`
/// (disjoint line/symbol interval) or `Updates` (overlapping/whole-file) an earlier node.
pub fn classify_span_relation(
    prev_span: Option<&LineSpan>,
    new_span: Option<&LineSpan>,
) -> RelationKind {
    match (prev_span, new_span) {
        (Some(a), Some(b)) if !a.overlaps(b) => RelationKind::Extends,
        _ => RelationKind::Updates,
    }
}

/// Layer 1d SCC-Safe DRed Justification-Based Truth Maintenance Engine.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct TruthMaintenanceGraph {
    /// Monotonic state revision incremented on every base retraction or registration.
    revision: u64,
    /// Base facts (raw observations/reads/writes/user inputs) -> active (`true`) or retracted (`false`).
    base_facts: BTreeMap<NodeId, bool>,
    /// Derived nodes (`NodeId` -> OR-of-ANDs justification clauses).
    derived_nodes: BTreeMap<NodeId, Vec<BTreeSet<NodeId>>>,
    /// Currently well-founded grounded nodes (both active base facts and grounded derived nodes).
    grounded_nodes: BTreeSet<NodeId>,
    /// Named derived artifacts (lessons, folds, decisions, context packs) tracked for assembly gating.
    artifacts: BTreeMap<String, DerivedArtifact>,
    /// Typed relation edges (`Updates`, `Extends`, `Derives`) for provenance & blast-radius traversal.
    edges: BTreeSet<TypedRelationEdge>,
    /// Reverse dependency adjacency: `premise -> dependent derived NodeIds`.
    dependents: BTreeMap<NodeId, BTreeSet<NodeId>>,
    /// Total transitive retractions executed across the session.
    total_retractions: u64,
}

impl TruthMaintenanceGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn total_retractions(&self) -> u64 {
        self.total_retractions
    }

    pub fn edges(&self) -> &BTreeSet<TypedRelationEdge> {
        &self.edges
    }

    pub fn is_grounded(&self, id: NodeId) -> bool {
        self.grounded_nodes.contains(&id)
    }

    pub fn contains_artifact(&self, artifact_id: &str) -> bool {
        self.artifacts.contains_key(artifact_id)
    }

    pub fn is_artifact_grounded(&self, artifact_id: &str) -> bool {
        self.artifacts
            .get(artifact_id)
            .is_some_and(|a| match a.policy {
                ValidityPolicy::Dependencies => a.grounded,
                ValidityPolicy::Snapshot { required_revision } => {
                    a.grounded && required_revision == self.revision
                }
            })
    }

    pub fn retracted_artifact_count(&self) -> usize {
        self.artifacts
            .values()
            .filter(|a| !self.is_artifact_grounded(&a.id))
            .count()
    }

    pub fn grounded_derived_nodes(&self) -> &BTreeSet<NodeId> {
        &self.grounded_nodes
    }

    /// Registers an active base fact node (`depth = 0`).
    pub fn register_base_fact(&mut self, id: NodeId) {
        self.base_facts.insert(id, true);
        self.grounded_nodes.insert(id);
    }

    /// Records an explicit typed relation (`Updates`, `Extends`, or `Derives`).
    pub fn record_relation(&mut self, from: NodeId, to: NodeId, kind: RelationKind) {
        self.edges.insert(TypedRelationEdge { from, to, kind });
    }

    /// Registers a derived node with a conjunctive premise clause (multiple calls add alternative OR-clauses).
    /// Automatically computes whether the derived node is well-founded grounded.
    pub fn add_derivation(&mut self, derived: NodeId, premises: BTreeSet<NodeId>) {
        if premises.is_empty() {
            return;
        }
        for &p in &premises {
            self.dependents.entry(p).or_default().insert(derived);
            self.edges.insert(TypedRelationEdge {
                from: p,
                to: derived,
                kind: RelationKind::Derives,
            });
        }
        self.derived_nodes.entry(derived).or_default().push(premises);
        self.recompute_well_founded_grounding();
    }

    /// Registers a named derived artifact (e.g., `ResolvedLesson`, `FoldNode`, `DecisionRecord`)
    /// so prompt assembly can gate it automatically whenever upstream supports are retracted.
    pub fn register_derived_artifact(
        &mut self,
        id: impl Into<String>,
        node_id: Option<NodeId>,
        kind: impl Into<String>,
        premises: BTreeSet<NodeId>,
        policy: ValidityPolicy,
    ) {
        let aid = id.into();
        let entry = self
            .artifacts
            .entry(aid.clone())
            .or_insert_with(|| DerivedArtifact {
                id: aid,
                node_id,
                kind: kind.into(),
                justifications: Vec::new(),
                policy,
                grounded: false,
                grounding_depth: None,
            });
        if !premises.is_empty() {
            entry.justifications.push(premises);
        }
        self.recompute_well_founded_grounding();
    }

    /// Retracts a base fact (on SSA `R_kill`, TTL expiry, or `ErasureCoordinator` purge) and runs
    /// **SCC-safe DRed (Delete-and-Rederive)** least-fixpoint grounding.
    /// Returns the list of derived `NodeId`s and artifact IDs newly retracted!
    pub fn retract_base_fact(&mut self, id: NodeId) -> (Vec<NodeId>, Vec<String>) {
        self.revision += 1;
        let prev_grounded_nodes = self.grounded_nodes.clone();
        let prev_grounded_artifacts: HashSet<String> = self
            .artifacts
            .values()
            .filter(|a| a.grounded)
            .map(|a| a.id.clone())
            .collect();

        self.base_facts.insert(id, false);
        self.grounded_nodes.remove(&id);

        // Phase 1 (Delete): collect transitively affected derived nodes (BFS over forward dependents).
        let mut affected: HashSet<NodeId> = HashSet::new();
        let mut queue: VecDeque<NodeId> = VecDeque::new();
        queue.push_back(id);
        while let Some(u) = queue.pop_front() {
            if let Some(deps) = self.dependents.get(&u) {
                for &d in deps {
                    if affected.insert(d) {
                        queue.push_back(d);
                    }
                }
            }
        }
        for &d in &affected {
            self.grounded_nodes.remove(&d);
        }

        // Phase 2 (Rederive — Well-Founded Least Fixpoint):
        // Only derived nodes with an acyclic justification tree rooted in active base facts
        // can be re-derived. Any cyclic self-supporting loop {A <-> B} whose base fact was
        // retracted will NEVER be re-derived and stays soundly retracted!
        self.recompute_well_founded_grounding();

        let mut retracted_nodes: Vec<NodeId> = prev_grounded_nodes
            .into_iter()
            .filter(|nid| *nid != id && !self.grounded_nodes.contains(nid))
            .collect();
        retracted_nodes.sort_unstable();

        let mut retracted_artifacts: Vec<String> = prev_grounded_artifacts
            .into_iter()
            .filter(|aid| !self.is_artifact_grounded(aid))
            .collect();
        retracted_artifacts.sort();

        self.total_retractions += (retracted_nodes.len() + retracted_artifacts.len()) as u64;
        (retracted_nodes, retracted_artifacts)
    }

    /// Inductive least-fixpoint well-founded grounding over all base facts + derived nodes + artifacts.
    fn recompute_well_founded_grounding(&mut self) {
        let mut grounded: BTreeSet<NodeId> = self
            .base_facts
            .iter()
            .filter_map(|(&nid, &active)| if active { Some(nid) } else { None })
            .collect();

        let mut depths: BTreeMap<NodeId, usize> =
            grounded.iter().map(|&nid| (nid, 0usize)).collect();

        // Stratified inductive expansion: a derived node is grounded at depth `d + 1` iff
        // it has a justification clause whose every premise is already in `grounded`.
        loop {
            let mut changed = false;
            for (&d_node, clauses) in &self.derived_nodes {
                if grounded.contains(&d_node) {
                    continue;
                }
                for clause in clauses {
                    if !clause.is_empty() && clause.iter().all(|p| grounded.contains(p)) {
                        let max_p_depth = clause
                            .iter()
                            .filter_map(|p| depths.get(p).copied())
                            .max()
                            .unwrap_or(0);
                        grounded.insert(d_node);
                        depths.insert(d_node, max_p_depth + 1);
                        changed = true;
                        break;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        self.grounded_nodes = grounded;

        // Re-evaluate all registered derived artifacts against well-founded grounded set.
        for art in self.artifacts.values_mut() {
            let mut ok = false;
            let mut best_depth: Option<usize> = None;
            for clause in &art.justifications {
                if !clause.is_empty() && clause.iter().all(|p| self.grounded_nodes.contains(p)) {
                    ok = true;
                    let d = clause
                        .iter()
                        .filter_map(|p| depths.get(p).copied())
                        .max()
                        .unwrap_or(0)
                        + 1;
                    best_depth = Some(best_depth.map_or(d, |cur| cur.min(d)));
                }
            }
            art.grounded = ok;
            art.grounding_depth = best_depth;
        }
    }

    /// Returns all nodes causally downstream of `root` via `Derives`/`Updates`/`Extends` edges.
    pub fn blast_radius(&self, root: NodeId) -> Vec<NodeId> {
        let mut visited: BTreeSet<NodeId> = BTreeSet::new();
        let mut queue: VecDeque<NodeId> = VecDeque::new();
        queue.push_back(root);
        while let Some(u) = queue.pop_front() {
            for edge in &self.edges {
                if edge.from == u && visited.insert(edge.to) {
                    queue.push_back(edge.to);
                }
            }
        }
        visited.into_iter().collect()
    }
}
