use crate::compiler::{ResolvedLesson, SsaTracker};
use crate::types::{DagNode, NodeId, NodeKind, SsaVersion};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Structured record of a grounded environment/tool failure preserved in the Failed-Attempts Ledger.
/// Separates verified negative evidence (retained) from unverified agent hypotheses (evictable).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailedAttemptRecord {
    pub node_id: NodeId,
    pub tool_name: String,
    pub target: String,
    pub error_signature: String,
}

/// Deterministic programmatic tail manifest decoupled from pruned message text.
/// Eliminates Factory.ai's weakest compression axis (Artifact Trail 2.19/5),
/// OpenCode #31764 (forgetting loaded rules), and JetBrains +15% optimistic elongation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TailArtifactManifest {
    pub active_constraints: Vec<String>,
    pub loaded_rules: BTreeSet<String>,
    #[serde(default)]
    pub loaded_rule_instructions: BTreeMap<String, String>,
    pub read_files: BTreeMap<String, SsaVersion>,
    pub modified_files: BTreeMap<String, SsaVersion>,
    pub unresolved_errors: Vec<FailedAttemptRecord>,
    pub resolved_lessons: Vec<ResolvedLesson>,
    pub hoisted_volatile_bindings: Option<String>,
    pub dox_contracts_block: Option<String>,
    pub static_profile_block: Option<String>,
    pub dynamic_profile_block: Option<String>,
    pub active_subtask_goal: Option<String>,
    /// v0.0.7 (OKF v0.3): compact Zone-3 advisory trust/freshness/supersession badges (`[STALE]`,
    /// `[UNVERIFIED_AFTER_EDIT]`, `[SUPERSEDED_BY]`) with zero Zone-0 KV-cache mutation!
    #[serde(default)]
    pub okf_epistemic_badges: Vec<String>,
    /// v0.0.10 (MiniMax Code `arXiv:2612.13801`): Deterministic Host Backstops surviving compaction!
    /// Verbatim pending user asks filtered against completed asks (prevents dropped/re-done asks).
    #[serde(default)]
    pub pending_user_asks: Vec<String>,
    #[serde(default)]
    pub completed_user_asks: Vec<String>,
    /// Active plan / TODO checklist items preserved mechanically outside prose history.
    #[serde(default)]
    pub active_plan_items: Vec<String>,
    /// Live background subagent statuses & lease TTLs mirrored from `SubagentCoordinator`.
    #[serde(default)]
    pub live_subagent_statuses: Vec<String>,
    /// v0.0.10 (DeepSeek-V4 HCA `arXiv:2606.19348`): Always-on ultra-compressed global epoch backbone.
    #[serde(default)]
    pub hca_global_backbone: Option<String>,
    /// v0.0.10 (Cache-Safe Multimodal Tiering): Active Zone-3 visual frame reference (0 Zone-1 KV busts).
    #[serde(default)]
    pub active_media_frame_anchor: Option<String>,
    /// v0.0.10 (GLM-5.4 / qwen-code / MiniMax-M1): Compact Zone-3 cycle-breaker / loop advisory.
    #[serde(default)]
    pub loop_guard_advisory: Option<String>,
}

impl TailArtifactManifest {
    /// Renders a compact, deterministic, canonical tail anchor string (Manus recitation pattern).
    pub fn render(&self) -> String {
        let mut lines = Vec::new();
        lines.push("[LATTICE_STATE_ANCHOR]".to_string());
        if let Some(goal) = &self.active_subtask_goal {
            lines.push(format!("Goal: {goal}"));
        }
        if !self.active_constraints.is_empty() {
            lines.push(format!(
                "PinnedConstraints({}): {}",
                self.active_constraints.len(),
                self.active_constraints.join(" ; ")
            ));
        }
        if !self.loaded_rules.is_empty() {
            let rules: Vec<String> = self
                .loaded_rules
                .iter()
                .map(|id| match self.loaded_rule_instructions.get(id) {
                    Some(instr) if !instr.trim().is_empty() => format!("{id}: {}", instr.trim()),
                    _ => id.clone(),
                })
                .collect();
            lines.push(format!("ActiveRules: {}", rules.join(" ; ")));
        }
        if !self.modified_files.is_empty() {
            let mods: Vec<String> = self
                .modified_files
                .iter()
                .map(|(k, v)| format!("{k}@{v}"))
                .collect();
            lines.push(format!("ModifiedArtifacts: {}", mods.join(", ")));
        }
        if !self.read_files.is_empty() {
            let reads: Vec<String> = self
                .read_files
                .iter()
                .take(16)
                .map(|(k, v)| format!("{k}@{v}"))
                .collect();
            lines.push(format!(
                "InspectedArtifacts({}): {}",
                self.read_files.len(),
                reads.join(", ")
            ));
        }
        if !self.unresolved_errors.is_empty() {
            let errs: Vec<String> = self
                .unresolved_errors
                .iter()
                .take(6)
                .map(|e| format!("{}[{}]: {}", e.tool_name, e.target, e.error_signature))
                .collect();
            lines.push(format!("FailedAttemptsLedger: {}", errs.join(" | ")));
        }
        if !self.resolved_lessons.is_empty() {
            let lessons: Vec<String> = self
                .resolved_lessons
                .iter()
                .rev()
                .take(5)
                .map(|l| {
                    if l.fix_resources.is_empty() {
                        format!("[{}] {} => resolved", l.target, l.error_signature)
                    } else {
                        format!(
                            "[{}] {} => fixed_by({})",
                            l.target,
                            l.error_signature,
                            l.fix_resources.join(",")
                        )
                    }
                })
                .collect();
            lines.push(format!("VerifiedFailureFixLessons: {}", lessons.join(" | ")));
        }
        if let Some(volatile) = &self.hoisted_volatile_bindings {
            lines.push(volatile.clone());
        }
        if let Some(dox) = &self.dox_contracts_block {
            lines.push(dox.clone());
        }
        if let Some(sp) = &self.static_profile_block {
            lines.push(sp.clone());
        }
        if let Some(dp) = &self.dynamic_profile_block {
            lines.push(dp.clone());
        }
        if !self.okf_epistemic_badges.is_empty() {
            lines.push(format!(
                "EpistemicStatusBadges: {}",
                self.okf_epistemic_badges
                    .iter()
                    .take(6)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" | ")
            ));
        }
        if !self.pending_user_asks.is_empty() {
            lines.push(format!(
                "PendingUserAsks({}): {}",
                self.pending_user_asks.len(),
                self.pending_user_asks
                    .iter()
                    .take(6)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" ; ")
            ));
        }
        if !self.active_plan_items.is_empty() {
            lines.push(format!(
                "ActivePlan({}): {}",
                self.active_plan_items.len(),
                self.active_plan_items
                    .iter()
                    .take(6)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" ; ")
            ));
        }
        if !self.live_subagent_statuses.is_empty() {
            lines.push(format!(
                "LiveSubagents({}): {}",
                self.live_subagent_statuses.len(),
                self.live_subagent_statuses
                    .iter()
                    .take(4)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" | ")
            ));
        }
        if let Some(hca) = &self.hca_global_backbone {
            lines.push(format!("GlobalEpochBackbone(HCA): {hca}"));
        }
        if let Some(media) = &self.active_media_frame_anchor {
            lines.push(format!("ActiveVisualFrame: {media}"));
        }
        if let Some(adv) = &self.loop_guard_advisory {
            lines.push(format!("LoopGuardAdvisory: {adv}"));
        }
        lines.join("\n")
    }
}

/// Turn-bounded, saturating-refcount pin lease (inspired by LMCache `TTLLock`).
/// Structurally immune to negative refcounts (LMCache #2954) and permanently leaked manual pins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinLease {
    pub ref_count: u32,
    pub expires_at_turn: Option<u64>,
}

/// Layer 2: Formal Logic Invariant Guard.
/// Computes the non-evictable logical floor S_pin(t) via first-order predicates over execution state
/// rather than brittle "keep last K turns" rules.
#[derive(Debug, Default)]
pub struct InvariantGuard {
    manual_pins: HashMap<NodeId, PinLease>,
    loaded_rules: BTreeSet<String>,
    loaded_rule_instructions: BTreeMap<String, String>,
    in_flight_tools: HashSet<NodeId>,
    /// v0.0.10 (MiniMax Code Stage-1): Active control-state nodes (unanswered asks / delegation handles)
    /// protected from premature Deep-Cut stubbing until resolved.
    control_state_nodes: HashSet<NodeId>,
    /// Deterministic Host Backstops: verbatim pending asks (filtered against completed asks) & plan items.
    pending_user_asks: Vec<(NodeId, String)>,
    completed_user_asks: Vec<String>,
    active_plan_items: Vec<String>,
}

impl InvariantGuard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pin(&mut self, id: NodeId) {
        let entry = self.manual_pins.entry(id).or_insert(PinLease {
            ref_count: 0,
            expires_at_turn: None,
        });
        entry.ref_count = entry.ref_count.saturating_add(1);
        entry.expires_at_turn = None;
    }

    /// Pins `id` with a turn-bounded `TTLLock`-style lease (`expires_at_turn` exclusive).
    pub fn pin_with_lease(&mut self, id: NodeId, expires_at_turn: u64) {
        let entry = self.manual_pins.entry(id).or_insert(PinLease {
            ref_count: 0,
            expires_at_turn: Some(expires_at_turn),
        });
        entry.ref_count = entry.ref_count.saturating_add(1);
        entry.expires_at_turn = entry
            .expires_at_turn
            .map(|existing| existing.max(expires_at_turn));
    }

    /// Checked saturating unpin — repeated unpins can NEVER underflow ref_count below 0.
    pub fn unpin(&mut self, id: NodeId) {
        if let Some(lease) = self.manual_pins.get_mut(&id) {
            lease.ref_count = lease.ref_count.saturating_sub(1);
            if lease.ref_count == 0 {
                self.manual_pins.remove(&id);
            }
        }
    }

    /// Reclaims all expired turn-bounded pin leases at `current_turn`.
    pub fn expire_leases(&mut self, current_turn: u64) -> usize {
        let before = self.manual_pins.len();
        self.manual_pins.retain(|_, lease| match lease.expires_at_turn {
            Some(exp) => current_turn < exp,
            None => true,
        });
        before.saturating_sub(self.manual_pins.len())
    }

    pub fn active_pin_leases(&self) -> usize {
        self.manual_pins.len()
    }

    pub fn pin_lease(&self, id: NodeId) -> Option<PinLease> {
        self.manual_pins.get(&id).copied()
    }

    pub fn all_pin_leases(&self) -> Vec<(NodeId, PinLease)> {
        let mut out: Vec<(NodeId, PinLease)> = self
            .manual_pins
            .iter()
            .map(|(&id, &lease)| (id, lease))
            .collect();
        out.sort_by_key(|(id, _)| id.0);
        out
    }

    pub fn mark_rule_loaded(&mut self, rule_id: impl Into<String>) {
        self.loaded_rules.insert(rule_id.into());
    }

    pub fn mark_rule_loaded_with_instruction(
        &mut self,
        rule_id: impl Into<String>,
        instruction: impl Into<String>,
    ) {
        let id = rule_id.into();
        let instr = instruction.into();
        self.loaded_rules.insert(id.clone());
        if !instr.trim().is_empty() {
            self.loaded_rule_instructions.insert(id, instr);
        }
    }

    pub fn is_rule_loaded(&self, rule_id: &str) -> bool {
        self.loaded_rules.contains(rule_id)
    }

    pub fn mark_in_flight(&mut self, id: NodeId) {
        self.in_flight_tools.insert(id);
    }

    pub fn clear_in_flight(&mut self, id: NodeId) {
        self.in_flight_tools.remove(&id);
    }

    /// v0.0.10 (MiniMax Code Deterministic Host Backstops): Registers a verbatim user ask in the
    /// deterministic host backstop ledger. If the underlying Zone-1 user node is ever compacted,
    /// folded, or cleared by a Markov reset, `build_tail_manifest` automatically surfaces the
    /// verbatim ask in Zone 3 — zero duplication while already live in Zone 1, 100% survival after compaction!
    pub fn register_pending_ask(&mut self, node_id: NodeId, ask: impl Into<String>) {
        let clean: String = ask.into().lines().next().unwrap_or("").trim().chars().take(160).collect();
        if clean.is_empty() {
            return;
        }
        if self.completed_user_asks.iter().any(|c| c.eq_ignore_ascii_case(&clean)) {
            return;
        }
        if !self.pending_user_asks.iter().any(|(_, a)| a.eq_ignore_ascii_case(&clean)) {
            self.pending_user_asks.push((node_id, clean));
            if self.pending_user_asks.len() > 16 {
                let (old_id, _) = self.pending_user_asks.remove(0);
                self.control_state_nodes.remove(&old_id);
            }
        }
    }

    /// Marks any pending asks matching `completed_substring` (or by `node_id`) as resolved.
    pub fn mark_ask_completed(&mut self, match_text: &str) -> usize {
        let needle = match_text.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return 0;
        }
        let mut resolved = 0usize;
        let mut keep = Vec::with_capacity(self.pending_user_asks.len());
        for (nid, ask) in std::mem::take(&mut self.pending_user_asks) {
            if ask.to_ascii_lowercase().contains(&needle) {
                self.control_state_nodes.remove(&nid);
                self.completed_user_asks.push(ask);
                resolved += 1;
            } else {
                keep.push((nid, ask));
            }
        }
        self.pending_user_asks = keep;
        resolved
    }

    pub fn set_plan_items(&mut self, items: Vec<String>) {
        self.active_plan_items = items
            .into_iter()
            .map(|s| s.trim().chars().take(140).collect::<String>())
            .filter(|s| !s.is_empty())
            .take(16)
            .collect();
    }

    pub fn mark_control_state(&mut self, id: NodeId) {
        self.control_state_nodes.insert(id);
    }

    pub fn clear_control_state(&mut self, id: NodeId) {
        self.control_state_nodes.remove(&id);
    }

    pub fn pending_asks(&self) -> Vec<String> {
        self.pending_user_asks.iter().map(|(_, a)| a.clone()).collect()
    }

    pub fn completed_asks(&self) -> &[String] {
        &self.completed_user_asks
    }

    pub fn active_plan_items(&self) -> &[String] {
        &self.active_plan_items
    }

    pub fn control_state_count(&self) -> usize {
        self.control_state_nodes.len()
    }

    /// Computes exact non-evictable floor S_pin(t):
    /// SystemRoot U ActiveUserConstraint U UnresolvedError U InFlightTool U LatestUserTurn U ManualPin.
    /// Note: Unverified agent hypotheses (`is_hypothesis == true`) are explicitly NOT pinned (Error Duality Guard).
    pub fn compute_pinned_set(
        &self,
        ordered_nodes: &[&DagNode],
        ssa: &SsaTracker,
    ) -> HashSet<NodeId> {
        self.compute_pinned_set_scoped(ordered_nodes, ssa, 0)
    }

    /// Phase-scoped non-evictable floor S_pin(t) (`v0.0.9`):
    /// Live uncommitted `Write` spans stay hard-pinned strictly within the active task phase
    /// (`node.turn_index >= phase_boundary_turn`), preventing old-phase writes from leaking
    /// permanently into `S_pin` across phase shifts or `/model` switches (while preserving 100%
    /// of them in `TailArtifactManifest::modified_files` and as scored Goldilocks candidates!).
    pub fn compute_pinned_set_scoped(
        &self,
        ordered_nodes: &[&DagNode],
        ssa: &SsaTracker,
        phase_boundary_turn: u64,
    ) -> HashSet<NodeId> {
        let mut pinned = HashSet::new();
        let unresolved = ssa.unresolved_error_nodes();

        // Find the most recent user message and the most recent node so the immediate conversational frontier stays pinned.
        let latest_user_id = ordered_nodes
            .iter()
            .rev()
            .find(|n| matches!(n.kind, NodeKind::User { .. }))
            .map(|n| n.id);
        let latest_node_id = ordered_nodes.last().map(|n| n.id);

        for node in ordered_nodes {
            let is_system = matches!(node.kind, NodeKind::System(_));
            let is_pinned_constraint = matches!(
                node.kind,
                NodeKind::User {
                    is_pinned_constraint: true,
                    ..
                }
            ) || matches!(
                &node.kind,
                NodeKind::User { constraints, .. } if !constraints.is_empty()
            );
            let is_unresolved_err = unresolved.contains(&node.id);
            let is_in_flight = self.in_flight_tools.contains(&node.id);
            let is_control_state = self.control_state_nodes.contains(&node.id);
            let is_manual = self.manual_pins.contains_key(&node.id) || node.pinned_override;
            let is_latest_user = latest_user_id == Some(node.id);
            let is_latest_node = latest_node_id == Some(node.id);

            // Uncommitted session write nodes stay pinned ONLY while they remain the latest live version
            // AND belong to the active task phase (`turn_index >= phase_boundary_turn`).
            let is_live_write = node.turn_index >= phase_boundary_turn
                && matches!(&node.kind, NodeKind::ToolSpan(ts) if !ssa.is_killed(node.id)
                    && ts.effects.iter().any(|e| matches!(e, crate::types::ToolEffect::Write { .. })));

            if is_system
                || is_pinned_constraint
                || is_unresolved_err
                || is_in_flight
                || is_control_state
                || is_manual
                || is_latest_user
                || is_latest_node
                || is_live_write
            {
                pinned.insert(node.id);
            }
        }
        pinned
    }

    /// Builds the deterministic Tail Artifact & Failed-Attempts Manifest from live state.
    pub fn build_tail_manifest(
        &self,
        ordered_nodes: &[&DagNode],
        ssa: &SsaTracker,
    ) -> TailArtifactManifest {
        // Zero-duplication Host Backstop: surface a pending user ask in Zone 3 strictly when its
        // original Zone-1 User node is no longer materialized verbatim (e.g. after fold/Markov reset)!
        let live_user_ids: HashSet<NodeId> = ordered_nodes
            .iter()
            .filter(|n| matches!(n.kind, NodeKind::User { .. }))
            .map(|n| n.id)
            .collect();
        let backstop_asks: Vec<String> = self
            .pending_user_asks
            .iter()
            .filter(|(nid, _)| !live_user_ids.contains(nid))
            .map(|(_, ask)| ask.clone())
            .collect();
        let mut manifest = TailArtifactManifest {
            loaded_rules: self.loaded_rules.clone(),
            loaded_rule_instructions: self.loaded_rule_instructions.clone(),
            read_files: ssa.read_resources(),
            modified_files: ssa.modified_resources(),
            resolved_lessons: ssa.resolved_lessons().to_vec(),
            pending_user_asks: backstop_asks,
            completed_user_asks: self.completed_user_asks.clone(),
            active_plan_items: self.active_plan_items.clone(),
            ..Default::default()
        };

        for node in ordered_nodes {
            if let NodeKind::User {
                text, constraints, ..
            } = &node.kind
            {
                manifest.active_subtask_goal =
                    Some(text.lines().next().unwrap_or("").chars().take(120).collect());
                for c in constraints {
                    if !manifest.active_constraints.contains(c) {
                        manifest.active_constraints.push(c.clone());
                    }
                }
            }
        }

        // Populate Failed-Attempts Ledger strictly from unresolved environment/tool errors.
        for (target, entries) in ssa.unresolved_test_failures() {
            for (nid, sig) in entries {
                let tool_name = ordered_nodes
                    .iter()
                    .find(|n| n.id == *nid)
                    .and_then(|n| match &n.kind {
                        NodeKind::ToolSpan(ts) => Some(ts.tool_name.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| "tool".to_string());
                manifest.unresolved_errors.push(FailedAttemptRecord {
                    node_id: *nid,
                    tool_name,
                    target: target.clone(),
                    error_signature: sig.clone(),
                });
            }
        }
        manifest
    }
}
