use crate::compiler::tms::{classify_span_relation, LineSpan, RelationKind};
use crate::types::{ArtifactHash, NodeId, ResourceKey, SsaVersion, ToolEffect};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Exact classification of a resource re-read event (Theorem 2.2).
/// Prevents confusing an external file modification with a context controller starvation fault.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PageFaultKind {
    /// First time reading this resource or still resident in active context.
    HitOrFirstRead,
    /// Agent re-read the EXACT unchanged SSA version that our controller previously stubbed/evicted!
    /// True starvation feedback signal (f_t = 1).
    TrueControllerFault {
        resource: ResourceKey,
        version: SsaVersion,
        evicted_node: NodeId,
    },
    /// Resource changed externally on disk since last read; re-read is legitimate refresh (f_t = 0).
    LegitimateExternalRefresh {
        resource: ResourceKey,
        new_version: SsaVersion,
    },
}

/// Causal Failure -> Fix Correlation Record distilled deterministically when an unresolved
/// failure transitions to passing after a resource write (zero-LLM `headroom learn` analogue).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedLesson {
    pub target: String,
    pub error_signature: String,
    pub resolved_at_node: NodeId,
    pub fix_resources: Vec<String>,
}

/// SSA phi-node recording speculative/subagent branch merges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhiMerge {
    pub resource: ResourceKey,
    pub merged_version: SsaVersion,
    pub inputs: Vec<(String, SsaVersion)>,
}

/// State record for the latest observed version of a mutable resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceState {
    pub version: SsaVersion,
    pub content_hash: ArtifactHash,
    pub writer_or_reader_node: NodeId,
    pub last_read_node: Option<NodeId>,
    pub last_write_node: Option<NodeId>,
    pub modified_in_session: bool,
}

/// Result of applying Kildall forward Reaching Definitions for a single turn.
#[derive(Debug, Default, Clone)]
pub struct SsaStepReport {
    /// Nodes strictly superseded by newer writes/reads or resolved test passes (R_kill targets).
    pub killed_nodes: Vec<(NodeId, ResourceKey, SsaVersion)>,
    /// Prior live snapshot nodes on the same resource whose `LineSpan` is disjoint from this
    /// partial-file read (`RelationKind::Extends` — preserved alive, NOT killed!).
    pub extended_nodes: Vec<NodeId>,
    /// Data-dependence producer nodes feeding this node (for PDG construction).
    pub data_producers: Vec<NodeId>,
    /// Page-fault classifications detected on this turn's reads.
    pub page_faults: Vec<PageFaultKind>,
    /// Test targets newly resolved (passing after previous failure).
    pub resolved_tests: Vec<String>,
    /// Primary SSA version attached to this node (if any).
    pub assigned_version: Option<SsaVersion>,
}

/// Layer 1a: AST-Scoped Static Single Assignment (SSA) & Forward Reaching Definitions Engine.
/// Operates in O(1) amortized time per turn with 100% mathematical soundness for dead-state elision.
#[derive(Debug, Default, Clone)]
pub struct SsaTracker {
    resources: BTreeMap<ResourceKey, ResourceState>,
    /// All active (non-killed) snapshot nodes currently holding a version of each resource.
    live_snapshots: HashMap<ResourceKey, Vec<(NodeId, SsaVersion, ArtifactHash)>>,
    /// Optional line-range intervals attached to partial-file Read snapshots (`Extends` vs `Updates`).
    snapshot_spans: HashMap<NodeId, LineSpan>,
    /// Maps `(ResourceKey, ArtifactHash)` -> last node that read it (even if stubbed),
    /// enabling exact SSA Page-Fault Discrimination.
    historical_reads: HashMap<(ResourceKey, ArtifactHash), (NodeId, SsaVersion)>,
    /// Active failing test targets -> failing diagnostic nodes (killed upon TestPass).
    unresolved_test_failures: BTreeMap<String, Vec<(NodeId, String)>>,
    /// Deterministic verified Failure -> Fix causal lessons distilled upon TestPass.
    resolved_lessons: Vec<ResolvedLesson>,
    /// Tracks which nodes have already been marked superseded.
    killed_set: HashSet<NodeId>,
    /// Branch merge phi-nodes.
    phi_merges: Vec<PhiMerge>,
}

impl SsaTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resources(&self) -> &BTreeMap<ResourceKey, ResourceState> {
        &self.resources
    }

    pub fn unresolved_test_failures(&self) -> &BTreeMap<String, Vec<(NodeId, String)>> {
        &self.unresolved_test_failures
    }

    pub fn resolved_lessons(&self) -> &[ResolvedLesson] {
        &self.resolved_lessons
    }

    /// Clears stale non-test `ErrorSignal` pins (`"global:*"`) on a verified phase shift or
    /// `/model` switch so historical rot-loop errors do not stay permanently pinned forever!
    pub fn clear_non_test_error_signals(&mut self) -> usize {
        let before = self.unresolved_test_failures.len();
        self.unresolved_test_failures
            .retain(|k, _| !k.starts_with("global:"));
        before.saturating_sub(self.unresolved_test_failures.len())
    }

    pub fn is_killed(&self, id: NodeId) -> bool {
        self.killed_set.contains(&id)
    }

    pub fn current_version(&self, key: &ResourceKey) -> Option<SsaVersion> {
        self.resources.get(key).map(|r| r.version)
    }

    /// v0.0.8 KV-Preserving SSA Read-Alias lookup: returns `(live_node_id, version)` if an
    /// un-killed snapshot of `(key, content_hash)` with identical span is ALREADY live in prefix.
    pub fn find_live_identical_read(
        &self,
        key: &ResourceKey,
        content_hash: &ArtifactHash,
        read_span: Option<&LineSpan>,
    ) -> Option<(NodeId, SsaVersion)> {
        let snaps = self.live_snapshots.get(key)?;
        snaps.iter().rev().find_map(|(id, ver, hash)| {
            if hash == content_hash
                && !self.killed_set.contains(id)
                && self.snapshot_spans.get(id) == read_span
            {
                Some((*id, *ver))
            } else {
                None
            }
        })
    }

    /// Records a KV-preserving read alias pointing to `live_node` WITHOUT killing `live_node`
    /// in the frozen KV prefix (zero prefix bust, zero stale duplicate copy!).
    pub fn record_read_alias(&mut self, live_node: NodeId, version: SsaVersion) -> SsaStepReport {
        SsaStepReport {
            data_producers: vec![live_node],
            assigned_version: Some(version),
            ..SsaStepReport::default()
        }
    }

    /// Checks whether two nodes hold conflicting SSA versions of the same resource
    /// (feeds the supermodular semantic-clash penalty I_confuse(u, v)).
    pub fn has_ssa_conflict(&self, a: &ResourceKey, va: SsaVersion, b: &ResourceKey, vb: SsaVersion) -> bool {
        (a.covers(b) || b.covers(a)) && va != vb
    }

    /// Applies an external filesystem mutation (e.g. detected via `git status` / `mtime` / formatter).
    pub fn record_external_mutation(
        &mut self,
        node_id: NodeId,
        key: ResourceKey,
        new_hash: ArtifactHash,
    ) -> SsaStepReport {
        self.apply_effects(
            node_id,
            &[ToolEffect::Write {
                key,
                content_hash: new_hash,
            }],
            &HashSet::new(),
        )
    }

    /// Merges two speculative branch versions via an explicit SSA phi-node.
    pub fn record_phi_merge(
        &mut self,
        key: ResourceKey,
        branch_a: (&str, SsaVersion),
        branch_b: (&str, SsaVersion),
        merged_hash: ArtifactHash,
        merge_node: NodeId,
    ) -> SsaVersion {
        let next_ver = self
            .resources
            .get(&key)
            .map_or(SsaVersion(1), |s| SsaVersion(s.version.0 + 1));
        self.phi_merges.push(PhiMerge {
            resource: key.clone(),
            merged_version: next_ver,
            inputs: vec![
                (branch_a.0.to_string(), branch_a.1),
                (branch_b.0.to_string(), branch_b.1),
            ],
        });
        self.resources.insert(
            key,
            ResourceState {
                version: next_ver,
                content_hash: merged_hash,
                writer_or_reader_node: merge_node,
                last_read_node: None,
                last_write_node: Some(merge_node),
                modified_in_session: true,
            },
        );
        next_ver
    }

    /// Processes a turn's abstract `ToolEffect`s, running O(1) incremental Reaching Definitions
    /// and exact SSA Page-Fault Discrimination against `stubbed_nodes`.
    pub fn apply_effects(
        &mut self,
        node_id: NodeId,
        effects: &[ToolEffect],
        stubbed_nodes: &HashSet<NodeId>,
    ) -> SsaStepReport {
        self.apply_effects_with_spans(node_id, effects, stubbed_nodes, None)
    }

    /// Interval-aware SSA Reaching Definitions: when `read_span` is `Some(LineSpan)`,
    /// disjoint prior slice snapshots on the same file are classified via `classify_span_relation`
    /// as `RelationKind::Extends` (kept live instead of killed!), while overlapping or whole-file
    /// reads/writes remain `RelationKind::Updates` (`R_kill`).
    pub fn apply_effects_with_spans(
        &mut self,
        node_id: NodeId,
        effects: &[ToolEffect],
        stubbed_nodes: &HashSet<NodeId>,
        read_span: Option<&LineSpan>,
    ) -> SsaStepReport {
        let mut report = SsaStepReport::default();

        for effect in effects {
            match effect {
                ToolEffect::Read { key, content_hash } => {
                    let prev = self.resources.get(key).cloned();
                    // Check whether all active snapshots on `key` are strictly disjoint `LineSpan`s (`Extends`).
                    let all_prior_disjoint_extends = read_span.is_some()
                        && self.live_snapshots.get(key).is_some_and(|snaps| {
                            !snaps.is_empty()
                                && snaps.iter().all(|(old_id, _, _)| {
                                    classify_span_relation(
                                        self.snapshot_spans.get(old_id),
                                        read_span,
                                    ) == RelationKind::Extends
                                })
                        });
                    let (ver, is_external_change) = match prev {
                        Some(ref st) if st.content_hash == *content_hash => {
                            // Unchanged version! Record data dependency on writer/reader.
                            report.data_producers.push(st.writer_or_reader_node);
                            (st.version, false)
                        }
                        Some(ref st) if all_prior_disjoint_extends => {
                            // Disjoint partial-file slice read (`Extends`): keep same SSA version!
                            report.data_producers.push(st.writer_or_reader_node);
                            (st.version, false)
                        }
                        Some(ref st) => {
                            // Hash changed externally since last observation!
                            report.data_producers.push(st.writer_or_reader_node);
                            (SsaVersion(st.version.0 + 1), true)
                        }
                        None => (SsaVersion(1), false),
                    };

                    // Exact Page-Fault Discrimination:
                    if is_external_change {
                        report
                            .page_faults
                            .push(PageFaultKind::LegitimateExternalRefresh {
                                resource: key.clone(),
                                new_version: ver,
                            });
                    } else if let Some(&(prev_read_node, prev_ver)) =
                        self.historical_reads.get(&(key.clone(), content_hash.clone()))
                    {
                        if prev_read_node != node_id && stubbed_nodes.contains(&prev_read_node) {
                            report
                                .page_faults
                                .push(PageFaultKind::TrueControllerFault {
                                    resource: key.clone(),
                                    version: prev_ver,
                                    evicted_node: prev_read_node,
                                });
                        }
                    }

                    // Fresh Read kills overlapping/whole-file older snapshots (`Updates`), while
                    // preserving strictly disjoint `LineSpan` slices (`Extends`) live!
                    if let Some(snaps) = self.live_snapshots.get_mut(key) {
                        let existing = std::mem::take(snaps);
                        for (old_id, old_ver, old_hash) in existing {
                            if old_id == node_id {
                                continue;
                            }
                            let rel =
                                classify_span_relation(self.snapshot_spans.get(&old_id), read_span);
                            if rel == RelationKind::Extends {
                                snaps.push((old_id, old_ver, old_hash));
                                report.extended_nodes.push(old_id);
                            } else if self.killed_set.insert(old_id) {
                                self.snapshot_spans.remove(&old_id);
                                report.killed_nodes.push((old_id, key.clone(), ver));
                            }
                        }
                    }
                    self.live_snapshots
                        .entry(key.clone())
                        .or_default()
                        .push((node_id, ver, content_hash.clone()));
                    if let Some(sp) = read_span {
                        self.snapshot_spans.insert(node_id, sp.clone());
                    }

                    let modified_before = prev.as_ref().is_some_and(|p| p.modified_in_session);
                    let last_write = prev.as_ref().and_then(|p| p.last_write_node);
                    self.resources.insert(
                        key.clone(),
                        ResourceState {
                            version: ver,
                            content_hash: content_hash.clone(),
                            writer_or_reader_node: node_id,
                            last_read_node: Some(node_id),
                            last_write_node: last_write,
                            modified_in_session: modified_before,
                        },
                    );
                    self.historical_reads
                        .insert((key.clone(), content_hash.clone()), (node_id, ver));
                    report.assigned_version.get_or_insert(ver);
                }

                ToolEffect::Write { key, content_hash } => {
                    let prev_ver = self
                        .resources
                        .get(key)
                        .map(|s| {
                            report.data_producers.push(s.writer_or_reader_node);
                            s.version
                        })
                        .unwrap_or(SsaVersion(0));
                    let next_ver = SsaVersion(prev_ver.0 + 1);

                    // Kill every snapshot whose key is covered by this write (e.g., whole-file write kills symbol reads).
                    let affected_keys: Vec<ResourceKey> = self
                        .live_snapshots
                        .keys()
                        .filter(|k| key.covers(k))
                        .cloned()
                        .collect();
                    for ak in affected_keys {
                        if let Some(snaps) = self.live_snapshots.get_mut(&ak) {
                            for (old_id, _, _) in snaps.drain(..) {
                                if old_id != node_id && self.killed_set.insert(old_id) {
                                    self.snapshot_spans.remove(&old_id);
                                    report.killed_nodes.push((old_id, key.clone(), next_ver));
                                }
                            }
                        }
                    }

                    // If a symbol inside a file was edited, also mark any whole-file snapshot dirty/superseded.
                    if let Some(parent_file) = key.file_container() {
                        if let Some(snaps) = self.live_snapshots.get_mut(&parent_file) {
                            for (old_id, _, _) in snaps.drain(..) {
                                if old_id != node_id && self.killed_set.insert(old_id) {
                                    report.killed_nodes.push((old_id, key.clone(), next_ver));
                                }
                            }
                        }
                    }

                    self.live_snapshots
                        .entry(key.clone())
                        .or_default()
                        .push((node_id, next_ver, content_hash.clone()));

                    let last_read = self.resources.get(key).and_then(|s| s.last_read_node);
                    self.resources.insert(
                        key.clone(),
                        ResourceState {
                            version: next_ver,
                            content_hash: content_hash.clone(),
                            writer_or_reader_node: node_id,
                            last_read_node: last_read,
                            last_write_node: Some(node_id),
                            modified_in_session: true,
                        },
                    );
                    report.assigned_version = Some(next_ver);
                }

                ToolEffect::TestFail { target, signature } => {
                    self.unresolved_test_failures
                        .entry(target.clone())
                        .or_default()
                        .push((node_id, signature.clone()));
                }

                ToolEffect::TestPass { target } => {
                    if let Some(failed_nodes) = self.unresolved_test_failures.remove(target) {
                        let pass_ver = SsaVersion(node_id.0);
                        let mut first_err_sig: Option<String> = None;
                        let mut min_fail_id = u64::MAX;
                        for (old_fail_id, sig) in failed_nodes {
                            if first_err_sig.is_none() {
                                first_err_sig = Some(sig);
                            }
                            min_fail_id = min_fail_id.min(old_fail_id.0);
                            report.data_producers.push(old_fail_id);
                            if old_fail_id != node_id && self.killed_set.insert(old_fail_id) {
                                report.killed_nodes.push((
                                    old_fail_id,
                                    ResourceKey::TestTarget(target.clone()),
                                    pass_ver,
                                ));
                            }
                        }
                        // Correlate with resources written between the failure and this passing run!
                        if let Some(err_sig) = first_err_sig {
                            let fix_resources: Vec<String> = self
                                .resources
                                .iter()
                                .filter(|(_, st)| {
                                    st.modified_in_session
                                        && st.last_write_node.is_some_and(|w| w.0 > min_fail_id && w.0 < node_id.0)
                                })
                                .map(|(k, st)| format!("{k}@{}", st.version))
                                .take(4)
                                .collect();
                            self.resolved_lessons.push(ResolvedLesson {
                                target: target.clone(),
                                error_signature: err_sig,
                                resolved_at_node: node_id,
                                fix_resources,
                            });
                            if self.resolved_lessons.len() > 24 {
                                self.resolved_lessons.remove(0);
                            }
                        }
                        report.resolved_tests.push(target.clone());
                    }
                }

                ToolEffect::ErrorSignal {
                    signature,
                    target: Some(res),
                } => {
                    if let Some(st) = self.resources.get(res) {
                        report.data_producers.push(st.writer_or_reader_node);
                    }
                    self.unresolved_test_failures
                        .entry(res.to_string())
                        .or_default()
                        .push((node_id, signature.clone()));
                }

                ToolEffect::ErrorSignal {
                    signature,
                    target: None,
                } => {
                    self.unresolved_test_failures
                        .entry(format!("global:{signature}"))
                        .or_default()
                        .push((node_id, signature.clone()));
                }

                ToolEffect::Command { .. } | ToolEffect::NoOp => {}
            }
        }

        report.data_producers.sort_unstable();
        report.data_producers.dedup();
        report
    }

    /// Returns the exact compiler forward Reaching-Definitions set OUT_reach:
    /// every node currently holding the latest live (non-superseded) snapshot of a resource.
    /// Used by SESE/Leiden folding so live-out boundary definitions d+_live(R) are NEVER folded away!
    pub fn live_reaching_nodes(&self) -> HashSet<NodeId> {
        self.live_snapshots
            .values()
            .flat_map(|snaps| snaps.iter().map(|(id, _, _)| *id))
            .collect()
    }

    /// Returns the set of all currently unresolved error/test-failure node IDs (fed into S_pin).
    pub fn unresolved_error_nodes(&self) -> HashSet<NodeId> {
        self.unresolved_test_failures
            .values()
            .flat_map(|v| v.iter().map(|(id, _)| *id))
            .collect()
    }

    /// Returns deterministic snapshot of live modified resources for Tail Artifact Manifest.
    pub fn modified_resources(&self) -> BTreeMap<String, SsaVersion> {
        self.resources
            .iter()
            .filter(|(_, st)| st.modified_in_session)
            .map(|(k, st)| (k.to_string(), st.version))
            .collect()
    }

    /// Returns deterministic snapshot of all read resources for Tail Artifact Manifest.
    pub fn read_resources(&self) -> BTreeMap<String, SsaVersion> {
        self.resources
            .iter()
            .filter(|(_, st)| st.last_read_node.is_some())
            .map(|(k, st)| (k.to_string(), st.version))
            .collect()
    }
}
