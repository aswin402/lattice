use crate::cache::{
    AdaptiveCachePrior, CacheKey, LazySweepScheduler, SweepDecision, TransitionLookaheadTable,
};
use crate::compiler::{
    extract_causal_micro_pools, extract_markdown_footnote_ids, find_sese_fold_candidates,
    BitemporalIndex, GlossaryGraph, GlossaryLink, LineSpan, PageFaultKind, PdgEdgeKind,
    ProgramDependenceGraph, RelationKind, SsaTracker, TruthMaintenanceGraph, ValidityPolicy,
};
use crate::control::{LoopGuardEngine, LoopGuardReport, OnlineController, TurnTelemetry};
use crate::error::Result;
use crate::features::{
    export_okf_bundle, hmac_sha256_hex, parse_okf_bundle, validate_okf_bundle, ActorKind,
    ActorStamp, ArtifactTrailEntry, AttestationReceipt, AttestationVerdict, BranchMergeReport,
    BudgetForecastReport, ContextStateSnapshot, ContextTreeEntry, ContextTreeReport,
    ContractLattice, DecisionLedger, DecisionRecord, DualTimescaleProfile, ErasureReceipt,
    FocusedCompactionReport, HandoffPacket, HarnessToolCall, HarnessToolOutput,
    LoopAndBackstopsReport, MarkovResetReport, MaterializedPrompt, NodeAttributionEntry,
    OkfIngestReport, OkfTrustTier, PhiMergeEntry, PinInventoryReport, PinLeaseEntry,
    PrefixCacheAligner, PrefixStabilityMonitor, ProtocolAdapter, ScopedContract,
    StorageAndPrefetchReport, SubagentCoordinator, SymbolBodyReport, SymbolEntry,
    SymbolListingReport, TokenAttributionReport, ToolSkillRouter, ToolTelemetryMatrix,
    TrustLattice, TrustLatticeSnapshot, TrustTier, TtsrEngine,
};
use crate::graph::{
    build_contextualized_ast_header, build_query_sparse_vec, build_repo_map,
    detect_leiden_communities, find_leiden_fold_candidates, fold_expansion_error,
    ClosedBlockWardTree, HeterogeneousContextGraph, SymbolExtractor, UniversalSymbolExtractor,
};
use crate::info::{
    intrinsic_density, CorpusBm25, EngramBoilerplateTable, EngramPhraseIndex, PhaseShiftDetector,
};
use crate::ingress::IngressGate;
use crate::invariants::InvariantGuard;
use crate::optimizer::{solve_goldilocks_context_v11, OptimizationResult};
use crate::rewrite::{RewriteAudit, RewriteEngine};
use crate::store::{CatalogEntry, DagLedger, FtsIndex, MerkleStore};
use crate::types::{
    canonical_json_string, AblationConfig, ApiUsageReport, ArtifactHash, DagNode, FoldNode,
    MediaAttachment, ModelSpec, NodeId, NodeKind, ResourceKey, SsaVersion, StabilityZone,
    ToolEffect, ToolSpan, TurnEvent,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Crash-safe JSON persistence envelope for `v0.0.4+` epistemic state (`epistemic_state.json`).
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct EpistemicStateDisk {
    tms: TruthMaintenanceGraph,
    bitemporal: BitemporalIndex,
    trust: TrustLatticeSnapshot,
    profile: DualTimescaleProfile,
    decisions: DecisionLedger,
    #[serde(default)]
    glossary: GlossaryGraph,
    erasure_seq: u64,
    erasure_receipts: Vec<ErasureReceipt>,
}

/// Result returned by `LatticeEngine::compress_payload` for direct MCP/Proxy live-zone crushing.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CompressedPayloadReport {
    pub artifact_hash: ArtifactHash,
    pub content_kind: crate::transform::ContentKind,
    pub was_crushed: bool,
    pub lossless: bool,
    pub original_tokens: usize,
    pub output_tokens: usize,
    pub tokens_saved: usize,
    pub preserved_signals: usize,
    pub output_text: String,
}

/// Report produced after ingesting a single `TurnEvent` through all 7 LATTICE layers.
#[derive(Debug, Clone)]
pub struct TurnStepOutcome {
    pub node_id: Option<NodeId>,
    pub ssa_kills_marked: usize,
    pub ssa_page_faults: usize,
    pub external_refreshes: usize,
    pub phase_shift_detected: bool,
    pub endogenous_budget_b_star: usize,
    pub sweep_decision: SweepDecision,
    pub rewrite_audit: Option<RewriteAudit>,
    pub folds_created: usize,
    pub telemetry: TurnTelemetry,
}

/// The Unified LATTICE Universal Context Management Engine.
/// Orchestrates Layers 0-7 + all tools, features, protocol adapters, and multi-agent isolation
/// with ZERO separate LLMs/SLMs and ZERO hardcoded magic thresholds.
pub struct LatticeEngine {
    model: ModelSpec,
    ablation: AblationConfig,
    turn_counter: u64,
    user_turn_epoch: u64,
    next_region_id: u64,

    // Layer 0: Immutable Storage & Ingress
    state_dir: Option<PathBuf>,
    merkle: MerkleStore,
    ledger: DagLedger,
    fts: FtsIndex,
    ingress: IngressGate,

    // Layer 1: Compiler IR, Dataflow, DRed Truth Maintenance, Glossary & Bitemporal Allen Algebra
    ssa: SsaTracker,
    pdg: ProgramDependenceGraph,
    tms: TruthMaintenanceGraph,
    glossary: GlossaryGraph,
    bitemporal: BitemporalIndex,
    killed_registry: BTreeMap<NodeId, (ResourceKey, SsaVersion)>,
    causal_boundary_edges: Vec<(NodeId, NodeId)>,
    last_frontier_query_vec: Vec<(String, f64)>,

    // Layer 2: Formal Logic Invariants, DOX ContractLattice, Epistemic Trust Lattice & Decisions
    invariants: InvariantGuard,
    contract_lattice: ContractLattice,
    trust: TrustLattice,
    decisions: DecisionLedger,
    erasure_seq: u64,
    erasure_receipts: Vec<ErasureReceipt>,

    // Layer 3: Heterogeneous Graph, Closed-Block Ward Context Tree & Progressive Disclosure
    symbol_extractor: UniversalSymbolExtractor,
    context_graph: HeterogeneousContextGraph,
    ward_tree: ClosedBlockWardTree,
    tool_router: ToolSkillRouter,
    ttsr: TtsrEngine,

    // Layer 4: Information Theory
    bm25: CorpusBm25,
    phase_detector: PhaseShiftDetector,
    standalone_c_cache: HashMap<NodeId, usize>,
    cached_communities: HashMap<NodeId, usize>,
    cached_articulation: HashSet<NodeId>,
    last_graph_topology_turn: u64,

    // Layer 5 & 6: Adaptive Caching, Goldilocks Optimization, LazySweep & Rewrites
    cache_prior: AdaptiveCachePrior,
    lazysweep: LazySweepScheduler,
    last_optimization: Option<OptimizationResult>,
    last_signal_ranks: HashMap<NodeId, [f64; 5]>,
    active_folds: Vec<FoldNode>,
    total_folds: u64,
    fold_variance_unfolds: u64,
    total_ssa_kills: u64,
    total_ssa_page_faults: u64,
    total_external_refreshes: u64,
    last_blendable_nodes: HashSet<NodeId>,
    session_cache_salt: String,

    // Layer 7: Closed-Loop Online Controller, Prefix Aligner, Dual Profile, Bayesian TOIN & Adapters
    controller: OnlineController,
    prefix_monitor: PrefixStabilityMonitor,
    prefix_aligner: PrefixCacheAligner,
    profile: DualTimescaleProfile,
    tool_telemetry: ToolTelemetryMatrix,
    subagents: SubagentCoordinator,
    latest_user_query_terms: HashSet<String>,
    last_turn_swept: bool,
    /// v0.0.9: Turn index of the most recent detected phase boundary (scopes `is_live_write` pinning).
    last_phase_boundary_turn: u64,
    /// v0.0.9: Most recent JSD novelty observation (drives ACT-R/FSRS activity-time clock).
    last_jsd: f64,
    /// v0.0.9: Online EMA of real rendered stub token count (replaces static `48` assumption in LazySweep).
    observed_stub_tokens_ema: f64,
    /// v0.0.10 (DeepSeek Engram): O(1) multi-head prime-modulo N-gram phrase memory + boilerplate offloader.
    engram_index: EngramPhraseIndex,
    engram_boilerplate: EngramBoilerplateTable,
    /// v0.0.10 (Zhipu SAO): Skip-Observation parallel BOCPD strictly over user/assistant actions.
    action_phase_detector: PhaseShiftDetector,
    /// v0.0.10 (qwen-code / MiniMax-M1 / GLM-5.4): 3-tier cycle, collapse & marathon-thinking guard.
    loop_guard: LoopGuardEngine,
    last_loop_report: LoopGuardReport,
    /// v0.0.10 (Cache-Safe Multimodal Tiering): Latest active visual frame rendered cleanly in Zone 3.
    active_media_frame: Option<(MediaAttachment, String)>,
    /// v0.0.10: Count of Markovian Horizon Resets & turn index of most recent sweep (for CompactionRL blame).
    markov_resets: u64,
    last_sweep_turn: u64,
    last_turn_was_user: bool,
    last_closed_blocks_count: usize,
    /// v0.0.11 (MiniMax MFlashKV PureLRU Prefill Warmup + MSA2 2-Layer Lookahead):
    lookahead: TransitionLookaheadTable,
    pending_lookahead_resources: BTreeSet<ResourceKey>,
    warmup_seeds_total: u64,
    lookahead_shields_total: u64,
    lookahead_prefetches_total: u64,
    lookahead_hits_total: u64,
}

impl LatticeEngine {
    /// Creates an in-memory LATTICE engine initialized with a system prompt and model specification.
    pub fn new(
        system_prompt: impl Into<String>,
        model: ModelSpec,
        ablation: AblationConfig,
    ) -> Result<Self> {
        let merkle = MerkleStore::in_memory();
        let ledger = DagLedger::in_memory();
        let fts = FtsIndex::in_memory()?;
        Self::build_with_stores(
            system_prompt.into(),
            model,
            ablation,
            None,
            merkle,
            ledger,
            fts,
        )
    }

    /// Creates a disk-backed crash-safe LATTICE engine (atomic Merkle store, JSONL WAL, SQLite FTS5,
    /// and atomic `epistemic_state.json` persisting DRed TMS, BitemporalIndex, TrustLattice,
    /// DualTimescaleProfile, DecisionLedger, and ErasureReceipts across restarts).
    pub fn open_persistent(
        state_dir: impl AsRef<Path>,
        system_prompt: impl Into<String>,
        model: ModelSpec,
        ablation: AblationConfig,
    ) -> Result<Self> {
        let dir = state_dir.as_ref();
        fs::create_dir_all(dir)?;
        let merkle = if ablation.enable_pure_lru_pool_and_packfile {
            MerkleStore::open_disk_packfile(dir.join("merkle"))?
        } else {
            MerkleStore::open_disk(dir.join("merkle"))?
        };
        let ledger = DagLedger::open_jsonl(dir.join("trajectory.jsonl"))?;
        let fts = FtsIndex::open_disk(dir.join("index.db"))?;
        Self::build_with_stores(
            system_prompt.into(),
            model,
            ablation,
            Some(dir.to_path_buf()),
            merkle,
            ledger,
            fts,
        )
    }

    fn build_with_stores(
        system_prompt: String,
        model: ModelSpec,
        ablation: AblationConfig,
        state_dir: Option<PathBuf>,
        mut merkle: MerkleStore,
        mut ledger: DagLedger,
        fts: FtsIndex,
    ) -> Result<Self> {
        let usable = model.usable_window();
        let eff = model.effective_window.min(usable);
        let ingress = IngressGate::default();
        let mut bm25 = CorpusBm25::new();
        let mut pdg = ProgramDependenceGraph::new();
        let mut context_graph = HeterogeneousContextGraph::new();
        let tool_router = ToolSkillRouter::default();
        let global_tools = tool_router.frozen_core_tools().clone();
        let mut prefix_aligner = PrefixCacheAligner::new();

        // Append Zone 0 immutable System root if ledger is empty.
        if ledger.is_empty() {
            let sys_raw = IngressGate::sanitize_utf8(&system_prompt);
            let stabilized =
                prefix_aligner.stabilize_zone0(&sys_raw, ablation.enable_prefix_aligner);
            let sys_clean = stabilized.stabilized_text;
            let sys_hash = merkle.put(&sys_clean)?;
            let sys_toks = ingress.estimate_tokens(&sys_clean);
            let sys_id = ledger.allocate_id();
            let node = DagNode {
                id: sys_id,
                parent_id: None,
                branch_id: "main".to_string(),
                turn_index: 0,
                user_turn_epoch: 0,
                kind: NodeKind::System(sys_clean.clone()),
                token_count: sys_toks,
                raw_bytes: sys_clean.len(),
                density_rho: intrinsic_density(sys_clean.as_bytes()),
                causal_parents: Vec::new(),
                pinned_override: true,
                stability_zone: StabilityZone::Zone0Immutable,
                extracted_symbols: BTreeSet::new(),
                referenced_resources: BTreeSet::new(),
                marked_dead: false,
            };
            ledger.append(node)?;
            bm25.index_document(sys_id, &sys_clean);
            pdg.ensure_node(sys_id);
            context_graph.ingest_turn_links(sys_id, &[], false, &[], None, &[], &[]);
            fts.index_node(sys_id, 0, "system", Some(&sys_hash), "", &sys_clean)?;
        }

        // Fail-open load of persisted epistemic state (`epistemic_state.json`) when disk-backed.
        let mut persisted_epistemic = state_dir
            .as_ref()
            .and_then(|d| {
                let p = d.join("epistemic_state.json");
                if p.exists() {
                    fs::read_to_string(p)
                        .ok()
                        .and_then(|raw| serde_json::from_str::<EpistemicStateDisk>(&raw).ok())
                } else {
                    None
                }
            })
            .unwrap_or_default();
        persisted_epistemic.bitemporal.rebuild_indices();
        persisted_epistemic.glossary.rebuild_indices();
        let restored_trust = TrustLattice::from_snapshot(persisted_epistemic.trust);

        let session_cache_salt = hmac_sha256_hex(
            b"lattice-engine-session-salt",
            format!("{}|{}", model.model_id, ledger.active_branch()).as_bytes(),
        );

        let mut controller = OnlineController::new(eff, usable);
        if ablation.enable_bocpd_dtaci_adagres {
            controller.align_v9_signal_prior();
        }
        Ok(Self {
            model,
            ablation,
            turn_counter: if state_dir.is_some() {
                ledger.len().saturating_sub(1) as u64
            } else {
                0
            },
            user_turn_epoch: 0,
            next_region_id: 1,
            state_dir,
            merkle,
            ledger,
            fts,
            ingress,
            ssa: SsaTracker::new(),
            pdg,
            tms: persisted_epistemic.tms,
            glossary: persisted_epistemic.glossary,
            bitemporal: persisted_epistemic.bitemporal,
            killed_registry: BTreeMap::new(),
            causal_boundary_edges: Vec::new(),
            last_frontier_query_vec: Vec::new(),
            invariants: InvariantGuard::new(),
            contract_lattice: ContractLattice::new(),
            trust: restored_trust,
            decisions: persisted_epistemic.decisions,
            erasure_seq: persisted_epistemic.erasure_seq,
            erasure_receipts: persisted_epistemic.erasure_receipts,
            symbol_extractor: UniversalSymbolExtractor,
            context_graph,
            ward_tree: ClosedBlockWardTree::new(),
            tool_router,
            ttsr: TtsrEngine::new(),
            bm25,
            phase_detector: PhaseShiftDetector::default(),
            standalone_c_cache: HashMap::new(),
            cached_communities: HashMap::new(),
            cached_articulation: HashSet::new(),
            last_graph_topology_turn: 0,
            cache_prior: AdaptiveCachePrior::new(eff),
            lazysweep: LazySweepScheduler::new(ablation.randomized_ski_rental, 0x51A7_71CE),
            last_optimization: None,
            last_signal_ranks: HashMap::new(),
            active_folds: Vec::new(),
            total_folds: 0,
            fold_variance_unfolds: 0,
            total_ssa_kills: 0,
            total_ssa_page_faults: 0,
            total_external_refreshes: 0,
            last_blendable_nodes: HashSet::new(),
            session_cache_salt,
            controller,
            prefix_monitor: PrefixStabilityMonitor::default(),
            prefix_aligner,
            profile: persisted_epistemic.profile,
            tool_telemetry: ToolTelemetryMatrix::new(),
            subagents: SubagentCoordinator::new(2, global_tools),
            latest_user_query_terms: HashSet::new(),
            last_turn_swept: false,
            last_phase_boundary_turn: 0,
            last_jsd: 0.0,
            observed_stub_tokens_ema: 48.0,
            engram_index: EngramPhraseIndex::new(),
            engram_boilerplate: EngramBoilerplateTable::new(),
            action_phase_detector: PhaseShiftDetector::default(),
            loop_guard: LoopGuardEngine::new(),
            last_loop_report: LoopGuardReport::default(),
            active_media_frame: None,
            markov_resets: 0,
            last_sweep_turn: 0,
            last_turn_was_user: false,
            last_closed_blocks_count: 0,
            lookahead: TransitionLookaheadTable::new(),
            pending_lookahead_resources: BTreeSet::new(),
            warmup_seeds_total: 0,
            lookahead_shields_total: 0,
            lookahead_prefetches_total: 0,
            lookahead_hits_total: 0,
        })
    }

    /// Atomically persists DRed TMS, BitemporalIndex, TrustLattice, DualTimescaleProfile,
    /// DecisionLedger, and ErasureReceipts to `<state_dir>/epistemic_state.json` when disk-backed.
    pub fn persist_epistemic_state(&self) -> Result<()> {
        let Some(dir) = &self.state_dir else {
            return Ok(());
        };
        let envelope = EpistemicStateDisk {
            tms: self.tms.clone(),
            bitemporal: self.bitemporal.clone(),
            trust: self.trust.export_snapshot(),
            profile: self.profile.clone(),
            decisions: self.decisions.clone(),
            glossary: self.glossary.clone(),
            erasure_seq: self.erasure_seq,
            erasure_receipts: self.erasure_receipts.clone(),
        };
        let encoded = serde_json::to_string(&envelope)?;
        let final_path = dir.join("epistemic_state.json");
        let tmp_path = dir.join("epistemic_state.json.tmp");
        {
            let mut file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_path)?;
            file.write_all(encoded.as_bytes())?;
            file.sync_all()?;
        }
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    }

    pub fn model(&self) -> &ModelSpec {
        &self.model
    }

    pub fn merkle(&self) -> &MerkleStore {
        &self.merkle
    }

    pub fn ledger(&self) -> &DagLedger {
        &self.ledger
    }

    pub fn ttsr_mut(&mut self) -> &mut TtsrEngine {
        &mut self.ttsr
    }

    pub fn register_catalog_entry(&self, entry: &CatalogEntry) -> Result<()> {
        self.tool_router.register(&self.fts, entry)
    }

    /// Feeds authoritative API token usage back into Layer 7 for live bytes/token calibration.
    pub fn report_api_usage(&mut self, sent_bytes: usize, usage: ApiUsageReport) {
        self.controller.ingest_api_usage(sent_bytes, usage);
        self.ingress
            .update_bytes_per_token(self.controller.calibrated_bytes_per_token());
    }

    /// Core per-turn control loop unifying Layers 0-7 in <5-15ms CPU with zero LLM calls.
    pub fn ingest(&mut self, event: TurnEvent) -> Result<TurnStepOutcome> {
        match event {
            TurnEvent::ModelSwitch { new_spec } => {
                let usable = new_spec.usable_window();
                let eff = new_spec.effective_window.min(usable);
                self.model = new_spec;
                self.controller.on_model_switch(eff, usable);
                self.cache_prior.set_capacity(eff);
                self.lazysweep.reset_on_model_switch();
                self.prefix_monitor.reset();
                self.prefix_aligner.reset_frozen();
                return self.recompute_control_plane(None, 0, Vec::new(), 0, 0, false, false);
            }
            TurnEvent::SystemPromptRefresh { new_system_prompt } => {
                let clean = IngressGate::sanitize_utf8(&new_system_prompt);
                let stabilized = self
                    .prefix_aligner
                    .stabilize_zone0(&clean, self.ablation.enable_prefix_aligner);
                // Only mutate Zone 0 if the static text ACTUALLY changed (not merely volatile TS/UUID/nonce!).
                let root_sys_id = self
                    .ledger
                    .active_nodes()
                    .into_iter()
                    .find(|n| matches!(n.kind, NodeKind::System(_)))
                    .map(|n| n.id);
                if let Some(sys_id) = root_sys_id {
                    let unchanged = self.ledger.get(sys_id).is_some_and(|n| {
                        matches!(&n.kind, NodeKind::System(s) if *s == stabilized.stabilized_text)
                    });
                    if !unchanged {
                        let new_toks = self.ingress.estimate_tokens(&stabilized.stabilized_text);
                        let new_bytes = stabilized.stabilized_text.len();
                        if let Some(node) = self.ledger.get_mut(sys_id) {
                            node.kind = NodeKind::System(stabilized.stabilized_text);
                            node.token_count = new_toks;
                            node.raw_bytes = new_bytes;
                        }
                    }
                }
                return self.recompute_control_plane(None, 0, Vec::new(), 0, 0, false, false);
            }
            TurnEvent::RegisterContract {
                scope_path,
                markdown,
            } => {
                if self.ablation.enable_contract_lattice {
                    let parsed = ScopedContract::parse_dox_markdown(scope_path.clone(), &markdown);
                    if self.ablation.enable_dual_profile && scope_path.trim().is_empty() {
                        for rule in &parsed.non_weakening_rules {
                            self.profile.register_explicit_static(
                                "dox_root",
                                rule,
                                None,
                                TrustTier::Verified,
                                self.turn_counter <= 2,
                            );
                        }
                    }
                    self.contract_lattice
                        .register_contract(parsed, self.turn_counter);
                }
                return self.recompute_control_plane(None, 0, Vec::new(), 0, 0, false, false);
            }
            TurnEvent::PinNode { node_id } => {
                self.invariants.pin(node_id);
                return self.recompute_control_plane(None, 0, Vec::new(), 0, 0, false, false);
            }
            TurnEvent::UnpinNode { node_id } => {
                self.invariants.unpin(node_id);
                if let Some(n) = self.ledger.get_mut(node_id) {
                    n.pinned_override = false;
                }
                return self.recompute_control_plane(None, 0, Vec::new(), 0, 0, false, false);
            }
            TurnEvent::RecordDecision {
                scenario,
                choice,
                rationale,
                premises,
                confidence,
            } => {
                let rec = self.decisions.record_decision(
                    self.turn_counter,
                    self.ledger.head(),
                    scenario,
                    choice,
                    rationale,
                    premises.clone(),
                    confidence,
                );
                if self.ablation.enable_dred_tms {
                    self.tms.register_derived_artifact(
                        rec.id,
                        rec.node_id,
                        "decision",
                        premises,
                        ValidityPolicy::Dependencies,
                    );
                }
                return self.recompute_control_plane(None, 0, Vec::new(), 0, 0, false, false);
            }
            TurnEvent::ForgetSemantic {
                query,
                reason,
                dry_run,
            } => {
                let _ = self.forget_semantic(&query, &reason, dry_run)?;
                return self.recompute_control_plane(None, 0, Vec::new(), 0, 0, false, false);
            }
            TurnEvent::ExternalFileMutation { key, new_content } => {
                let clean = IngressGate::sanitize_utf8(&new_content);
                let hash = self.merkle.put(&clean)?;
                // Use synthetic external sentinel NodeId(0) so even the immediately preceding
                // head read node is cleanly killed when modified externally on disk.
                let ssa_rep = self.ssa.record_external_mutation(NodeId(0), key, hash);
                let kills = ssa_rep.killed_nodes.len();
                for (kid, rk, ver) in ssa_rep.killed_nodes {
                    self.killed_registry.insert(kid, (rk, ver));
                    self.total_ssa_kills += 1;
                    self.retract_killed_node_dependents(kid);
                }
                return self.recompute_control_plane(None, kills, Vec::new(), 1, 0, false, false);
            }
            _ => {}
        }

        self.turn_counter += 1;
        let turn_idx = self.turn_counter;
        let node_id = self.ledger.allocate_id();
        let current_tokens = self.active_token_count();

        let mut ssa_kills = 0usize;
        let mut faulted_nodes: Vec<(NodeId, usize)> = Vec::new();
        let mut external_refreshes = 0usize;
        let mut missing_ctx_errors = 0usize;
        let mut rot_loop = false;
        let mut phase_shift = false;

        match event {
            TurnEvent::UserMessage {
                text,
                constraints,
                pin,
            } => {
                self.user_turn_epoch += 1;
                let clean = IngressGate::sanitize_utf8(&text);
                let mut q_terms = crate::transform::extract_query_terms(&clean);
                if self.ablation.enable_glossary_synonyms && !self.glossary.is_empty() {
                    let raw_toks: Vec<String> = q_terms.iter().cloned().collect();
                    for (syn, _) in self.glossary.expand_terms(&raw_toks, 10) {
                        q_terms.insert(syn);
                    }
                }
                self.latest_user_query_terms = q_terms;
                let hash = self.merkle.put(&clean)?;
                let ex = self.symbol_extractor.extract(&clean);
                let syms: BTreeSet<String> = ex
                    .definitions
                    .into_iter()
                    .map(|(s, _)| s)
                    .chain(ex.references)
                    .collect();
                let resources: BTreeSet<ResourceKey> =
                    ex.file_paths.into_iter().map(ResourceKey::file).collect();
                let density = intrinsic_density(clean.as_bytes());
                let toks = self.ingress.estimate_tokens(&clean);

                let (jsd_val, shifted) = self.phase_detector.observe_with_bocpd(
                    turn_idx,
                    &clean,
                    self.ablation.enable_bocpd_dtaci_adagres,
                );
                // v0.0.10 (Zhipu SAO Skip-Observation BOCPD): Observe strictly user/assistant action stream
                // cleanly isolated from noisy stdout/DOM tool dumps!
                let (_, action_shifted) = if self.ablation.enable_utility_credit_and_loop_guards {
                    self.action_phase_detector.observe_with_bocpd(turn_idx, &clean, true)
                } else {
                    (0.0, false)
                };
                self.last_jsd = jsd_val;
                self.last_turn_was_user = true;
                phase_shift = shifted || action_shifted;
                if self.ablation.enable_markov_twoscale_and_host_backstops {
                    self.invariants.register_pending_ask(node_id, &clean);
                }
                if phase_shift {
                    self.last_phase_boundary_turn = turn_idx;
                    self.controller.on_jsd_phase_shift();
                    self.tool_router.clear_extensions();
                    if self.ablation.enable_dual_profile {
                        self.record_profile_phase_survivals();
                    }
                }

                if self.ablation.enable_dual_profile && pin {
                    for c in &constraints {
                        self.profile.register_explicit_static(
                            "constraint",
                            c,
                            Some(node_id),
                            TrustTier::Verified,
                            turn_idx <= 2,
                        );
                    }
                }
                if self.ablation.enable_dred_tms {
                    self.tms.register_base_fact(node_id);
                    self.bitemporal.record_node(node_id, None, turn_idx, turn_idx, None);
                }
                let _ = self.trust.classify_and_register(
                    node_id,
                    "user",
                    &clean,
                    turn_idx,
                    None,
                    Some(hash.clone()),
                    true,
                    self.ablation.enable_trust_lattice,
                );

                let causal_parents: Vec<NodeId> = self.ledger.head().into_iter().collect();
                let node = DagNode {
                    id: node_id,
                    parent_id: self.ledger.head(),
                    branch_id: self.ledger.active_branch().to_string(),
                    turn_index: turn_idx,
                    user_turn_epoch: self.user_turn_epoch,
                    kind: NodeKind::User {
                        text: clean.clone(),
                        constraints,
                        is_pinned_constraint: pin,
                    },
                    token_count: toks,
                    raw_bytes: clean.len(),
                    density_rho: density,
                    causal_parents: causal_parents.clone(),
                    pinned_override: pin,
                    stability_zone: if pin {
                        StabilityZone::Zone1Stable
                    } else {
                        StabilityZone::Zone2Volatile
                    },
                    extracted_symbols: syms.clone(),
                    referenced_resources: resources.clone(),
                    marked_dead: false,
                };
                self.ledger.append(node)?;
                self.index_ingested_node(
                    node_id,
                    turn_idx,
                    "user",
                    Some(&hash),
                    &clean,
                    &clean,
                    &syms,
                    &resources,
                    false,
                    false,
                    None,
                    &causal_parents,
                    &[],
                    &HashSet::new(),
                    toks,
                )?;
            }

            TurnEvent::AssistantMessage {
                text,
                reasoning,
                is_hypothesis,
            } => {
                let clean = IngressGate::sanitize_utf8(&text);
                if self.ablation.enable_tool_telemetry {
                    self.tool_telemetry.observe_forward_references(&clean);
                }
                // TTSR zero-baseline stream rule check (wires actual instruction body into Zone 3!).
                if let Some(interrupt) = self.ttsr.inspect_stream(&clean) {
                    self.invariants.mark_rule_loaded_with_instruction(
                        interrupt.rule_id,
                        interrupt.injected_instruction,
                    );
                }
                let hash = self.merkle.put(&clean)?;
                let ex = self.symbol_extractor.extract(&clean);
                let syms: BTreeSet<String> = ex
                    .definitions
                    .into_iter()
                    .map(|(s, _)| s)
                    .chain(ex.references)
                    .collect();
                let resources: BTreeSet<ResourceKey> =
                    ex.file_paths.into_iter().map(ResourceKey::file).collect();
                let density = intrinsic_density(clean.as_bytes());
                // v0.0.10 Tier-2/3 Loop Guard: Losslessly offload degenerate repeating marathon-thinking
                // streams (GLM-5.4 / MiniMax-M1 LZ77 collapse) into MerkleStore BEFORE entering Zone 1!
                let reasoning = if self.ablation.enable_utility_credit_and_loop_guards {
                    match reasoning {
                        Some(mut rb)
                            if rb.content.len() >= 600
                                && crate::control::LoopGuardEngine::detect_stream_repetition_collapse(
                                    &rb.content,
                                ) =>
                        {
                            let r_hash = self.merkle.put(&rb.content)?;
                            let orig_toks = rb.token_count.max(rb.content.len() / 4);
                            let stub_r = format!(
                                "[LATTICE_DEGEN_THINKING_OFFLOADED ref=artifact://{} orig_toks={}]",
                                r_hash.short(),
                                orig_toks
                            );
                            rb.token_count = self.ingress.estimate_tokens(&stub_r);
                            rb.content = stub_r;
                            self.loop_guard.total_marathon_throttles += 1;
                            self.last_loop_report.stream_collapse_detected = true;
                            self.last_loop_report.marathon_thinking_detected = true;
                            self.last_loop_report.recommended_reasoning_effort =
                                crate::types::ReasoningEffort::Low;
                            self.last_loop_report.advisory_message = Some(
                                "Degenerate marathon thinking offloaded losslessly: throttle reasoning_effort=low and take direct action.".to_string(),
                            );
                            Some(rb)
                        }
                        other => other,
                    }
                } else {
                    reasoning
                };
                let r_toks = reasoning.as_ref().map_or(0, |r| r.token_count);
                let toks = self.ingress.estimate_tokens(&clean) + r_toks;
                let causal_parents: Vec<NodeId> = self.ledger.head().into_iter().collect();

                let node = DagNode {
                    id: node_id,
                    parent_id: self.ledger.head(),
                    branch_id: self.ledger.active_branch().to_string(),
                    turn_index: turn_idx,
                    user_turn_epoch: self.user_turn_epoch,
                    kind: NodeKind::Assistant {
                        text: clean.clone(),
                        reasoning,
                        is_hypothesis,
                    },
                    token_count: toks,
                    raw_bytes: clean.len(),
                    density_rho: density,
                    causal_parents: causal_parents.clone(),
                    pinned_override: false,
                    stability_zone: StabilityZone::Zone2Volatile,
                    extracted_symbols: syms.clone(),
                    referenced_resources: resources.clone(),
                    marked_dead: false,
                };
                self.ledger.append(node)?;
                self.index_ingested_node(
                    node_id,
                    turn_idx,
                    "assistant",
                    Some(&hash),
                    &clean,
                    &clean,
                    &syms,
                    &resources,
                    false,
                    false,
                    None,
                    &causal_parents,
                    &[],
                    &HashSet::new(),
                    toks,
                )?;
            }

            TurnEvent::ToolExecution {
                call_id,
                tool_name,
                args_json,
                raw_output,
                effects,
                is_error,
                error_signature,
                reasoning,
            } => {
                // Canonical sorted JSON args (eliminates Bug B3); spill massive tool inputs (fixes OpenCode #64279!).
                let raw_args = canonical_json_string(&args_json);
                let args_hash = self.merkle.put(&raw_args)?;
                let args_est = self.ingress.estimate_tokens(&raw_args);
                let max_inline_args = (self.model.effective_window / 8).max(512);
                let (canonical_args_json, args_spilled, args_token_count) =
                    if self.ablation.enable_ingress_spill && args_est > max_inline_args {
                        let stub_arg = format!(
                            "{{\"_spilled_args\":\"{}\",\"bytes\":{}}}",
                            args_hash.0,
                            raw_args.len()
                        );
                        let st_toks = self.ingress.estimate_tokens(&stub_arg);
                        (stub_arg, true, st_toks)
                    } else {
                        (raw_args, false, args_est)
                    };

                // TTSR check on tool args + deterministic rot-loop check + TOIN forward references.
                if self.ablation.enable_tool_telemetry {
                    self.tool_telemetry
                        .observe_forward_references(&canonical_args_json);
                }
                if let Some(interrupt) = self.ttsr.inspect_stream(&canonical_args_json) {
                    self.invariants.mark_rule_loaded_with_instruction(
                        interrupt.rule_id,
                        interrupt.injected_instruction,
                    );
                }
                if is_error {
                    rot_loop = self.controller.check_action_rot_loop(
                        &tool_name,
                        &args_hash,
                        error_signature.as_deref(),
                    );
                    if let Some(sig) = &error_signature {
                        let lower = sig.to_ascii_lowercase();
                        if lower.contains("not found")
                            || lower.contains("mismatch")
                            || lower.contains("unknown symbol")
                            || lower.contains("invalid")
                        {
                            missing_ctx_errors += 1;
                        }
                    }
                }

                // Store full lossless raw output into MerkleStore M FIRST (Theorem 6.3).
                let sanitized_out = IngressGate::sanitize_utf8(&raw_output);
                let out_hash = self.merkle.put(&sanitized_out)?;

                // Extract AST symbols & referenced paths deterministically.
                let ex = self.symbol_extractor.extract(&sanitized_out);
                let mut syms: BTreeSet<String> = ex
                    .definitions
                    .into_iter()
                    .map(|(s, _)| s)
                    .chain(ex.references)
                    .collect();
                let mut resources: BTreeSet<ResourceKey> =
                    ex.file_paths.into_iter().map(ResourceKey::file).collect();
                let mut is_write = false;
                for eff in &effects {
                    match eff {
                        ToolEffect::Read { key, .. } => {
                            resources.insert(key.clone());
                            if self.ablation.enable_contract_lattice {
                                if let ResourceKey::File { path, .. } = key {
                                    if crate::features::contracts::is_contract_filename(path.trim()) {
                                        let parsed =
                                            ScopedContract::parse_dox_markdown(path, &sanitized_out);
                                        self.contract_lattice.register_contract(parsed, turn_idx);
                                    }
                                    self.contract_lattice.activate_for_path(path, turn_idx);
                                }
                            }
                        }
                        ToolEffect::Write { key, .. } => {
                            resources.insert(key.clone());
                            is_write = true;
                            if self.ablation.enable_contract_lattice {
                                if let ResourceKey::File { path, .. } = key {
                                    self.contract_lattice
                                        .on_file_write(path, &sanitized_out, turn_idx);
                                }
                            }
                        }
                        ToolEffect::TestPass { target } => {
                            if self.ablation.enable_contract_lattice {
                                self.contract_lattice.on_verification_passed(target);
                            }
                        }
                        ToolEffect::Command { command, .. } => {
                            if !is_error && self.ablation.enable_contract_lattice {
                                self.contract_lattice.on_verification_passed(command);
                            }
                        }
                        ToolEffect::ErrorSignal {
                            target: Some(key), ..
                        } => {
                            resources.insert(key.clone());
                        }
                        _ => {}
                    }
                }
                if self.ablation.enable_contract_lattice {
                    self.contract_lattice
                        .expire_cold_scopes(turn_idx, self.cache_prior.denning_knee_horizon());
                }

                // Collect currently stubbed nodes for exact SSA Page-Fault Discrimination.
                let stubbed_set: HashSet<NodeId> = self
                    .ledger
                    .active_nodes()
                    .into_iter()
                    .filter(|n| {
                        matches!(
                            &n.kind,
                            NodeKind::ToolSpan(ts) if !ts.is_full()
                        )
                    })
                    .map(|n| n.id)
                    .collect();

                // Extract optional partial-file `LineSpan` (`start_line..=end_line`) for interval-aware
                // SSA `Extends` (disjoint slices kept live) vs `Updates` (overlapping/whole-file `R_kill`).
                let read_span = args_json
                    .get("start_line")
                    .and_then(serde_json::Value::as_u64)
                    .zip(args_json.get("end_line").and_then(serde_json::Value::as_u64))
                    .filter(|(s, e)| *s >= 1 && *s <= *e)
                    .map(|(s, e)| LineSpan {
                        start_line: s as usize,
                        end_line: e as usize,
                    });

                // Layer 1a: Run O(1) Interval-Aware SSA Reaching Definitions & Exact Page-Fault Discrimination.
                // v0.0.8 KV-Preserving SSA Read-Alias Elision: if a pure read returns the EXACT byte-for-byte
                // content_hash already live verbatim (`Outcome::Full`) in the frozen KV prefix, keep the
                // prefix node alive (0 KV bust, 0 duplicate rot!) and emit a compact tail `LiveAlias` stub!
                let pre_unresolved_errs: BTreeSet<NodeId> =
                    self.ssa.unresolved_error_nodes().into_iter().collect();
                let prev_lessons_len = self.ssa.resolved_lessons().len();
                let effective_read_span = if self.ablation.enable_dred_tms {
                    read_span.as_ref()
                } else {
                    None
                };
                let live_alias_target: Option<(NodeId, SsaVersion, usize)> = if self
                    .ablation
                    .enable_ssa_read_alias
                    && self.ablation.enable_ssa_kill
                    && !is_error
                    && args_json.get("extends_interval").is_none()
                    && sanitized_out.len() >= 256
                    && effects.len() == 1
                {
                    if let ToolEffect::Read { key, content_hash } = &effects[0] {
                        self.ssa
                            .find_live_identical_read(key, content_hash, effective_read_span)
                            .and_then(|(live_id, live_ver)| {
                                if self.killed_registry.contains_key(&live_id)
                                    || !self.trust.is_allowed_for_assembly(live_id)
                                {
                                    return None;
                                }
                                self.ledger.get(live_id).and_then(|n| match &n.kind {
                                    NodeKind::ToolSpan(ts)
                                        if matches!(ts.outcome, crate::types::Outcome::Full { .. }) =>
                                    {
                                        Some((live_id, live_ver, n.active_token_count()))
                                    }
                                    _ => None,
                                })
                            })
                    } else {
                        None
                    }
                } else {
                    None
                };
                let ssa_rep = if let Some((live_id, live_ver, _)) = live_alias_target {
                    if let Some(live_node) = self.ledger.get_mut(live_id) {
                        live_node.marked_dead = false;
                    }
                    self.ssa.record_read_alias(live_id, live_ver)
                } else {
                    self.ssa.apply_effects_with_spans(
                        node_id,
                        &effects,
                        &stubbed_set,
                        effective_read_span,
                    )
                };
                if self.ablation.enable_ssa_kill {
                    ssa_kills = ssa_rep.killed_nodes.len();
                    for (kid, rk, ver) in ssa_rep.killed_nodes {
                        self.killed_registry.insert(kid, (rk, ver));
                        self.total_ssa_kills += 1;
                        if self.ablation.enable_dred_tms {
                            self.tms.record_relation(node_id, kid, RelationKind::Updates);
                        }
                        self.retract_killed_node_dependents(kid);
                    }
                }

                // Layer 1d/1e: Register base fact in DRed TMS + Bitemporal Index (with optional `ttl_turns`
                // and orthogonal soft `review_after_turns` / OKF `stale_after`) & expire elapsed TTLs.
                let primary_res_key = resources.iter().next().cloned();
                let ttl_turn = args_json
                    .get("ttl_turns")
                    .and_then(serde_json::Value::as_u64)
                    .map(|dt| turn_idx.saturating_add(dt));
                let review_after_turn = args_json
                    .get("review_after_turns")
                    .and_then(serde_json::Value::as_u64)
                    .map(|dt| turn_idx.saturating_add(dt));
                let is_extends_slice = !ssa_rep.extended_nodes.is_empty()
                    || args_json.get("extends_interval").is_some();
                // Record explicit causal boundary edges for BasinKV `f64::next_down` 1-hop co-fetch!
                for &ext_id in &ssa_rep.extended_nodes {
                    self.causal_boundary_edges.push((ext_id, node_id));
                }
                for &dp_id in &ssa_rep.data_producers {
                    self.causal_boundary_edges.push((dp_id, node_id));
                }
                if is_write && !pre_unresolved_errs.is_empty() {
                    for &err_id in &pre_unresolved_errs {
                        self.causal_boundary_edges.push((err_id, node_id));
                    }
                }
                if let Some(prev_head) = self.ledger.head() {
                    let prev_was_err = self.ledger.get(prev_head).is_some_and(|n| {
                        matches!(&n.kind, NodeKind::ToolSpan(ts) if ts.is_error)
                    });
                    if prev_was_err && (is_write || !is_error) {
                        self.causal_boundary_edges.push((prev_head, node_id));
                    }
                }
                if self.ablation.enable_dred_tms {
                    self.tms.register_base_fact(node_id);
                    for ext_id in &ssa_rep.extended_nodes {
                        self.tms
                            .record_relation(node_id, *ext_id, RelationKind::Extends);
                    }
                    if is_extends_slice && ssa_rep.extended_nodes.is_empty() {
                        if let Some(prev_id) = ssa_rep.data_producers.first().copied() {
                            self.tms.record_relation(node_id, prev_id, RelationKind::Extends);
                        }
                    }
                    // OKF v0.3 footnote citation premise grounding (`[^id]` -> DRed TMS DerivedArtifact):
                    // When an upstream premise node is overwritten/killed, footnote-backed claims retract!
                    if self.ablation.enable_okf_epistemic {
                        let fn_ids = extract_markdown_footnote_ids(&sanitized_out);
                        if !fn_ids.is_empty() {
                            let explicit_map = args_json
                                .get("footnote_premises")
                                .and_then(serde_json::Value::as_object);
                            for fid in fn_ids {
                                let mut premises: BTreeSet<NodeId> = BTreeSet::new();
                                if let Some(obj) = explicit_map {
                                    if let Some(val) = obj.get(&fid) {
                                        if let Some(id_u64) = val.as_u64() {
                                            premises.insert(NodeId(id_u64));
                                        } else if let Some(arr) = val.as_array() {
                                            for elem in arr {
                                                if let Some(id_u64) = elem.as_u64() {
                                                    premises.insert(NodeId(id_u64));
                                                }
                                            }
                                        }
                                    }
                                }
                                if premises.is_empty() {
                                    // Match footnote label against live SSA resources by stem/path containment.
                                    let fid_low = fid.to_ascii_lowercase();
                                    for (rk, st) in self.ssa.resources() {
                                        if rk.to_string().to_ascii_lowercase().contains(&fid_low) {
                                            premises.insert(
                                                st.last_write_node.unwrap_or(st.writer_or_reader_node),
                                            );
                                        }
                                    }
                                }
                                if !premises.is_empty() {
                                    let art_id = format!("footnote:{}:{fid}", node_id.0);
                                    self.tms.register_derived_artifact(
                                        art_id,
                                        Some(node_id),
                                        "okf_footnote",
                                        premises,
                                        ValidityPolicy::Dependencies,
                                    );
                                }
                            }
                        }
                    }
                    // Register any newly distilled ResolvedLessons as DRed-tracked derived artifacts
                    // backed by their fixing write nodes so later overwrites retract stale lessons!
                    let new_lessons: Vec<_> = self
                        .ssa
                        .resolved_lessons()
                        .iter()
                        .skip(prev_lessons_len)
                        .cloned()
                        .collect();
                    for lesson in new_lessons {
                        let mut premises: BTreeSet<NodeId> = self
                            .ssa
                            .resources()
                            .iter()
                            .filter(|(rk, _)| {
                                let rk_str = rk.to_string();
                                let prefix = format!("{rk_str}@");
                                lesson
                                    .fix_resources
                                    .iter()
                                    .any(|fr| fr == &rk_str || fr.starts_with(&prefix))
                            })
                            .map(|(_, st)| st.last_write_node.unwrap_or(st.writer_or_reader_node))
                            .collect();
                        if premises.is_empty() {
                            premises.insert(lesson.resolved_at_node);
                        }
                        let art_id = format!("lesson:{}@{}", lesson.target, lesson.error_signature);
                        self.tms.register_derived_artifact(
                            art_id,
                            Some(lesson.resolved_at_node),
                            "resolved_lesson",
                            premises,
                            ValidityPolicy::Dependencies,
                        );
                    }
                    self.bitemporal.record_node_with_review(
                        node_id,
                        primary_res_key.clone(),
                        turn_idx,
                        turn_idx,
                        ttl_turn,
                        review_after_turn,
                    );
                    let expired_ids = self.bitemporal.expire_ttls(turn_idx);
                    for exp_id in expired_ids {
                        self.retract_killed_node_dependents(exp_id);
                    }
                }

                // Layer 2c: Epistemic Corroboration Trust Lattice + Prompt-Injection Screening + Conflict Resolution!
                // Only actual Read/Write content observations register as epistemic claimants on a ResourceKey
                // (never ErrorSignal mentions inside compiler/test logs!).
                let trust_claim = effects.iter().find_map(|e| match e {
                    ToolEffect::Read { key, content_hash }
                    | ToolEffect::Write { key, content_hash } => {
                        Some((key.clone(), content_hash.clone()))
                    }
                    _ => None,
                });
                let (trust_res_key, trust_hash) = match trust_claim {
                    Some((k, h)) => (Some(k), Some(h)),
                    None => (None, Some(out_hash.clone())),
                };
                let tool_caps = crate::types::ToolCapabilities::classify(&tool_name, &effects);
                let is_verified_ground = !is_error
                    && (tool_caps.is_trusted_local_workspace()
                        || effects.iter().any(|e| matches!(e, ToolEffect::TestPass { .. })));
                let (trust_rec, conflict_res) = self.trust.classify_and_register_v9(
                    node_id,
                    &tool_name,
                    &sanitized_out,
                    turn_idx,
                    trust_res_key,
                    trust_hash,
                    is_verified_ground,
                    self.ablation.enable_trust_lattice,
                    self.ablation.enable_ifc_unicode_security,
                );
                if let Some(conf) = conflict_res {
                    for loser_id in conf.losers {
                        if loser_id != node_id {
                            self.killed_registry.insert(
                                loser_id,
                                (conf.resource.clone(), SsaVersion(turn_idx)),
                            );
                            self.retract_killed_node_dependents(loser_id);
                        }
                    }
                }
                // OKF v0.3 structured authorship / verification stamps via tool args (`verified.at >= generated.at`).
                if self.ablation.enable_okf_epistemic {
                    if let Some(gen_by) = args_json
                        .get("okf_generated_by")
                        .and_then(serde_json::Value::as_str)
                    {
                        let (ak, aid) = ActorKind::parse_prefixed(gen_by);
                        self.trust.record_generation(
                            node_id,
                            ActorStamp {
                                actor_kind: ak,
                                actor_id: aid,
                                at_turn: turn_idx,
                                at_iso: args_json
                                    .get("okf_generated_at")
                                    .and_then(serde_json::Value::as_str)
                                    .map(ToString::to_string),
                            },
                        );
                    }
                    if let Some(ver_by) = args_json
                        .get("okf_verified_by")
                        .and_then(serde_json::Value::as_str)
                    {
                        let (ak, aid) = ActorKind::parse_prefixed(ver_by);
                        self.trust.record_verification(
                            node_id,
                            ActorStamp {
                                actor_kind: ak,
                                actor_id: aid,
                                at_turn: turn_idx,
                                at_iso: args_json
                                    .get("okf_verified_at")
                                    .and_then(serde_json::Value::as_str)
                                    .map(ToString::to_string),
                            },
                        );
                    }
                    if let Some(edited_target) = args_json
                        .get("okf_edits_node")
                        .and_then(serde_json::Value::as_u64)
                    {
                        self.trust.record_generation(
                            NodeId(edited_target),
                            ActorStamp {
                                actor_kind: ActorKind::Agent,
                                actor_id: tool_name.clone(),
                                at_turn: turn_idx,
                                at_iso: None,
                            },
                        );
                    }
                }

                let mut faulted_resources: HashSet<ResourceKey> = HashSet::new();
                for pf in ssa_rep.page_faults {
                    match pf {
                        PageFaultKind::TrueControllerFault {
                            resource,
                            evicted_node,
                            ..
                        } => {
                            let ev_toks = self
                                .ledger
                                .get(evicted_node)
                                .map_or(256, |n| n.raw_bytes / 4)
                                .max(64);
                            faulted_nodes.push((evicted_node, ev_toks));
                            self.total_ssa_page_faults += 1;
                            if self.ablation.enable_arc_s3fifo {
                                faulted_resources.insert(resource.clone());
                                self.cache_prior
                                    .record_page_fault(CacheKey::Resource(resource), ev_toks);
                            }
                        }
                        PageFaultKind::LegitimateExternalRefresh { .. } => {
                            external_refreshes += 1;
                            self.total_external_refreshes += 1;
                        }
                        PageFaultKind::HitOrFirstRead => {}
                    }
                }

                let primary_res_label = resources.iter().next().map(ToString::to_string);
                let sym_vec: Vec<String> = syms.iter().cloned().collect();
                let is_direct_resource_read = !is_error
                    && tool_caps.is_trusted_local_workspace()
                    && effects
                        .iter()
                        .any(|e| matches!(e, ToolEffect::Read { .. } | ToolEffect::Write { .. }))
                    && !resources.is_empty();

                // Gather task-frontier symbols (latest user message + unresolved error nodes + latest Write),
                // avoiding cross-contamination from unrelated peripheral file reads!
                let mut active_symbols: HashSet<String> = HashSet::new();
                let unresolved_errs = self.ssa.unresolved_error_nodes();
                let ordered_now = self.ledger.active_nodes();
                if let Some(last_user) = ordered_now
                    .iter()
                    .rev()
                    .find(|n| matches!(n.kind, NodeKind::User { .. }))
                {
                    active_symbols.extend(last_user.extracted_symbols.iter().cloned());
                }
                for err_id in &unresolved_errs {
                    if let Some(en) = self.ledger.get(*err_id) {
                        active_symbols.extend(en.extracted_symbols.iter().cloned());
                    }
                }
                if let Some(last_write) = ordered_now.iter().rev().find(|n| {
                    matches!(
                        &n.kind,
                        NodeKind::ToolSpan(ts) if ts.effects.iter().any(|e| matches!(e, ToolEffect::Write { .. }))
                    )
                }) {
                    active_symbols.extend(last_write.extracted_symbols.iter().cloned());
                }
                let sanitized_for_ingress = sanitized_out.clone();
                if self.ablation.enable_utility_credit_and_loop_guards {
                    let lg = self.loop_guard.observe_tool_step(
                        &tool_name,
                        &canonical_args_json,
                        is_error,
                        reasoning.as_ref().map(|r| r.content.as_str()),
                    );
                    if lg.tool_cycle_detected || lg.stream_collapse_detected {
                        rot_loop = true;
                    }
                    self.last_loop_report = lg;
                    if effects.iter().any(|e| matches!(e, ToolEffect::TestPass { .. })) {
                        let dec_ids: Vec<String> = self
                            .decisions
                            .active_decisions()
                            .iter()
                            .take(4)
                            .map(|d| d.id.clone())
                            .collect();
                        for did in dec_ids {
                            self.decisions.record_retrieval_outcome(&did, true);
                        }
                        let _ = self.decisions.prune_low_utility_wilson(0.45);
                    }
                }
                self.last_turn_was_user = false;
                let detected_kind =
                    crate::transform::classify_content(&tool_name, &sanitized_for_ingress);
                // Schema-Key-Intersection TOIN (v0.0.9): extract exact field names from structured
                // JSON/Tabular payloads so forward-reference tracking never uses hardcoded field lists!
                if self.ablation.enable_tool_telemetry
                    && matches!(
                        detected_kind,
                        crate::transform::ContentKind::Json | crate::transform::ContentKind::Tabular
                    )
                {
                    if detected_kind == crate::transform::ContentKind::Json {
                        let first_obj_line = sanitized_out
                            .lines()
                            .find(|l| l.trim().starts_with('{'))
                            .unwrap_or(&sanitized_out);
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(first_obj_line) {
                            if let Some(map) = val.as_object() {
                                self.tool_telemetry.record_schema_keys(map.keys());
                            }
                        } else if let Ok(serde_json::Value::Array(arr)) =
                            serde_json::from_str::<serde_json::Value>(&sanitized_out)
                        {
                            if let Some(map) = arr.first().and_then(serde_json::Value::as_object) {
                                self.tool_telemetry.record_schema_keys(map.keys());
                            }
                        }
                    } else if let Some(hdr) = sanitized_out.lines().find(|l| !l.trim().is_empty()) {
                        let cols: Vec<&str> = hdr
                            .trim_matches('|')
                            .split([',', '\t', '|'])
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .collect();
                        self.tool_telemetry.record_schema_keys(cols);
                    }
                }
                let (toin_fidelity, toin_forward_refs) = if self.ablation.enable_tool_telemetry {
                    (
                        self.tool_telemetry
                            .fidelity_multiplier(&tool_name, detected_kind),
                        self.tool_telemetry
                            .forward_ref_keys(&tool_name, detected_kind),
                    )
                } else {
                    (1.0, HashMap::new())
                };

                // Layer 0d + 0e: Live-Zone Structural ContentRouter + Online-Knapsack Ingress Gate.
                // Layer 2c Security Gate: Quarantined prompt-injection payloads NEVER enter live context!
                let mut is_quarantined_span = false;
                let (outcome, density_rho, raw_bytes) =
                    if self.ablation.enable_trust_lattice && trust_rec.tier == TrustTier::Quarantined {
                        is_quarantined_span = true;
                        // Security invariant: NEVER leak attacker symbols or resources from a quarantined
                        // injection payload into StubMeta, BM25, or ContextGraph!
                        syms.clear();
                        if self.ablation.enable_dred_tms {
                            let _ = self.tms.retract_base_fact(node_id);
                            self.bitemporal.close_validity(node_id, turn_idx);
                        }
                        let q_body = format!(
                            "[LATTICE_QUARANTINED ref={} tool={} signals={}] External payload blocked by zero-LLM prompt-injection guard. Forensics: fetch_artifact(\"{}\")",
                            out_hash,
                            tool_name,
                            trust_rec.screening.matched_signals.join(","),
                            out_hash.0
                        );
                        let q_toks = self.ingress.estimate_tokens(&q_body);
                        (
                            crate::types::Outcome::Full {
                                hash: out_hash.clone(),
                                body: q_body,
                                ssa_version: ssa_rep.assigned_version,
                                raw_bytes: sanitized_out.len(),
                                token_count: q_toks,
                            },
                            intrinsic_density(sanitized_out.as_bytes()),
                            sanitized_out.len(),
                        )
                    } else if let Some((live_id, live_ver, _)) = live_alias_target {
                        let d_rho = intrinsic_density(sanitized_out.as_bytes());
                        let status = crate::types::StubStatus::LiveAlias { live_node: live_id };
                        let meta = crate::types::StubMeta {
                            kind: tool_name.clone(),
                            resource: primary_res_label,
                            ssa_version: Some(live_ver),
                            raw_bytes: sanitized_out.len(),
                            line_count: sanitized_out.lines().count(),
                            density_rho: d_rho,
                            extracted_symbols: sym_vec.into_iter().take(12).collect(),
                            extracted_errors: Vec::new(),
                            preview_head: String::new(),
                            preview_tail: String::new(),
                        };
                        let rendered = meta.render(&out_hash, &status);
                        let alias_toks = self.ingress.estimate_tokens(&rendered);
                        self.observed_stub_tokens_ema =
                            0.85 * self.observed_stub_tokens_ema + 0.15 * (alias_toks as f64);
                        (
                            crate::types::Outcome::Stub {
                                hash: out_hash.clone(),
                                meta,
                                status,
                                token_count: alias_toks,
                            },
                            d_rho,
                            sanitized_out.len(),
                        )
                    } else if self.ablation.enable_lexical_fsm_and_cdc
                        && self.ablation.enable_ssa_read_alias
                        && self.ablation.enable_ssa_kill
                        && is_direct_resource_read
                        && !is_error
                        && sanitized_out.len() >= 2048
                        && effects.len() == 1
                        && matches!(effects[0], ToolEffect::Read { .. })
                    {
                        // v0.0.9 FastCDC-2020 Partial/Sibling Chunk-Delta Aliasing:
                        // Applies strictly to direct verbatim reads (`read_file`) when a live, non-killed
                        // sibling in the same directory with matching file stem prefix (e.g. `server.go`
                        // <-> `server_replica.go`) shares >= 50% newline-aligned Gear rolling chunks!
                        let res_lbl = primary_res_label.as_deref().unwrap_or(&tool_name);
                        let new_path_str = res_lbl.strip_prefix("file:").unwrap_or(res_lbl);
                        let (new_dir, new_fname) = new_path_str
                            .rsplit_once('/')
                            .unwrap_or(("", new_path_str));
                        let new_stem = new_fname.split('.').next().unwrap_or(new_fname);
                        let cdc_delta = self
                            .ledger
                            .active_nodes()
                            .into_iter()
                            .rev()
                            .filter(|n| {
                                if self.killed_registry.contains_key(&n.id)
                                    || !self.trust.is_allowed_for_assembly(n.id)
                                    || n.raw_bytes * 5 < sanitized_out.len() * 2
                                    || n.raw_bytes * 2 > sanitized_out.len() * 5
                                {
                                    return false;
                                }
                                n.referenced_resources.iter().any(|rk| {
                                    let rstr = rk.to_string();
                                    let p = rstr.strip_prefix("file:").unwrap_or(&rstr);
                                    let (d, f) = p.rsplit_once('/').unwrap_or(("", p));
                                    let stem = f.split('.').next().unwrap_or(f);
                                    d == new_dir
                                        && !stem.is_empty()
                                        && !new_stem.is_empty()
                                        && (new_stem.starts_with(stem) || stem.starts_with(new_stem))
                                })
                            })
                            .take(12)
                            .find_map(|n| match &n.kind {
                                NodeKind::ToolSpan(ts) => match &ts.outcome {
                                    crate::types::Outcome::Full { body, .. } => {
                                        crate::store::merkle::render_fastcdc_partial_alias(
                                            res_lbl,
                                            n.id.0,
                                            body,
                                            &sanitized_out,
                                            &out_hash,
                                        )
                                    }
                                    _ => None,
                                },
                                _ => None,
                            });
                        if let Some((delta_body, _reused_chunks, _total_chunks)) = cdc_delta {
                            let d_rho = intrinsic_density(sanitized_out.as_bytes());
                            let orig_toks = self.ingress.estimate_tokens(&sanitized_out);
                            let delta_toks = self.ingress.estimate_tokens(&delta_body);
                            (
                                crate::types::Outcome::Crushed {
                                    hash: out_hash.clone(),
                                    body: delta_body,
                                    content_kind: detected_kind,
                                    ssa_version: ssa_rep.assigned_version,
                                    raw_bytes: sanitized_out.len(),
                                    original_tokens: orig_toks,
                                    token_count: delta_toks,
                                    preserved_signals: 1,
                                    lossless: false,
                                },
                                d_rho,
                                sanitized_out.len(),
                            )
                        } else {
                            self.ingress.evaluate_ingress(
                                out_hash.clone(),
                                &tool_name,
                                primary_res_label,
                                ssa_rep.assigned_version,
                                &sanitized_for_ingress,
                                sym_vec,
                                current_tokens + args_token_count,
                                self.model.effective_window,
                                self.model.usable_window(),
                                is_direct_resource_read,
                                self.ablation.enable_ingress_spill,
                                self.ablation.enable_structural_crushing,
                                self.ablation.enable_density_log_budget,
                                self.ablation.enable_fast_kernels,
                                &self.latest_user_query_terms,
                                &active_symbols,
                                &toin_forward_refs,
                                toin_fidelity,
                            )
                        }
                    } else {
                        self.ingress.evaluate_ingress(
                            out_hash.clone(),
                            &tool_name,
                            primary_res_label,
                            ssa_rep.assigned_version,
                            &sanitized_for_ingress,
                            sym_vec,
                            current_tokens + args_token_count,
                            self.model.effective_window,
                            self.model.usable_window(),
                            is_direct_resource_read,
                            self.ablation.enable_ingress_spill,
                            self.ablation.enable_structural_crushing,
                            self.ablation.enable_density_log_budget,
                            self.ablation.enable_fast_kernels,
                            &self.latest_user_query_terms,
                            &active_symbols,
                            &toin_forward_refs,
                            toin_fidelity,
                        )
                    };

                // v0.0.10 DeepSeek Engram Zipfian Static Boilerplate Offloading:
                // Runs strictly AFTER structured crushers (`JsonCrusher`/`DiffCrusher`/`LogCrusher`)
                // on uncrushed `Outcome::Full` non-direct-read tool envelopes (zero interference with
                // LogCrusher & zero latency overhead on already-crushed logs/diffs!).
                let outcome = if self.ablation.enable_engram_phrase_memory
                    && !is_direct_resource_read
                    && trust_rec.tier != TrustTier::Quarantined
                    && live_alias_target.is_none()
                {
                    match outcome {
                        crate::types::Outcome::Full {
                            hash,
                            body,
                            ssa_version,
                            token_count,
                            raw_bytes: orig_raw_bytes,
                        } => {
                            let live_ids: HashSet<NodeId> = self
                                .ledger
                                .active_nodes()
                                .into_iter()
                                .filter(|n| n.is_full_tool_span())
                                .map(|n| n.id)
                                .collect();
                            if let Some((rewritten, _saved)) = self
                                .engram_boilerplate
                                .offload_repeating_boilerplate(
                                    node_id,
                                    &body,
                                    &live_ids,
                                    &self.latest_user_query_terms,
                                )
                            {
                                let new_toks = self.ingress.estimate_tokens(&rewritten);
                                crate::types::Outcome::Full {
                                    hash,
                                    body: rewritten,
                                    ssa_version,
                                    token_count: new_toks,
                                    raw_bytes: orig_raw_bytes,
                                }
                            } else {
                                crate::types::Outcome::Full {
                                    hash,
                                    body,
                                    ssa_version,
                                    token_count,
                                    raw_bytes: orig_raw_bytes,
                                }
                            }
                        }
                        other => other,
                    }
                } else {
                    outcome
                };

                if let crate::types::Outcome::Crushed {
                    content_kind,
                    original_tokens,
                    token_count,
                    ..
                } = &outcome
                {
                    if self.ablation.enable_tool_telemetry {
                        self.tool_telemetry.record_crush(
                            &tool_name,
                            *content_kind,
                            out_hash.clone(),
                            *original_tokens,
                            *token_count,
                        );
                    }
                }

                // Phase shift check on tool output text (for massive Drain-crushed logs in fast-kernel
                // mode, observe the crushed summary preserving 100% unique templates + diagnostics!).
                let is_massive_crushed_log = self.ablation.enable_fast_kernels
                    && sanitized_out.len() > 16_384
                    && matches!(
                        &outcome,
                        crate::types::Outcome::Crushed {
                            content_kind: crate::transform::ContentKind::LogTrace,
                            ..
                        }
                    );
                let phase_obs_text: &str = match &outcome {
                    crate::types::Outcome::Crushed { body, .. } if is_massive_crushed_log => {
                        body.as_str()
                    }
                    _ => sanitized_out.as_str(),
                };
                let (jsd_val, shifted) = self.phase_detector.observe_with_bocpd(
                    turn_idx,
                    phase_obs_text,
                    self.ablation.enable_bocpd_dtaci_adagres,
                );
                self.last_jsd = jsd_val;
                phase_shift = shifted;
                if phase_shift {
                    self.last_phase_boundary_turn = turn_idx;
                    self.controller.on_jsd_phase_shift();
                    if self.ablation.enable_dual_profile {
                        self.record_profile_phase_survivals();
                    }
                }

                // Causal parents = SSA data producers + immediate predecessor on active branch.
                let ssa_data_producers = ssa_rep.data_producers;
                let mut causal_parents = ssa_data_producers.clone();
                if let Some(prev) = self.ledger.head() {
                    if !causal_parents.contains(&prev) {
                        causal_parents.push(prev);
                    }
                }
                if self.ablation.enable_trust_lattice && self.ablation.enable_ifc_unicode_security {
                    self.trust.propagate_ifc(node_id, &ssa_data_producers);
                }

                let span = ToolSpan {
                    call_id,
                    tool_name: tool_name.clone(),
                    canonical_args_json,
                    args_hash,
                    args_spilled,
                    args_token_count,
                    outcome,
                    effects,
                    is_error,
                    error_signature: error_signature.clone(),
                    reasoning,
                };
                let toks = span.total_tokens();
                // Add tool name as a searchable symbol too.
                syms.insert(tool_name.clone());

                let node = DagNode {
                    id: node_id,
                    parent_id: self.ledger.head(),
                    branch_id: self.ledger.active_branch().to_string(),
                    turn_index: turn_idx,
                    user_turn_epoch: self.user_turn_epoch,
                    kind: NodeKind::ToolSpan(span),
                    token_count: toks,
                    raw_bytes,
                    density_rho,
                    causal_parents: causal_parents.clone(),
                    pinned_override: false,
                    stability_zone: StabilityZone::Zone2Volatile,
                    extracted_symbols: syms.clone(),
                    referenced_resources: resources.clone(),
                    marked_dead: false,
                };
                let active_text_for_c = node.searchable_text();
                self.ledger.append(node)?;
                let is_disjoint_extends = !ssa_rep.extended_nodes.is_empty();
                let cache_toks = live_alias_target.map_or(toks, |(_, _, lt)| lt);
                let index_full_text = if is_massive_crushed_log || is_quarantined_span {
                    active_text_for_c.as_str()
                } else {
                    sanitized_out.as_str()
                };
                self.index_ingested_node(
                    node_id,
                    turn_idx,
                    &tool_name,
                    Some(&out_hash),
                    index_full_text,
                    &active_text_for_c,
                    &syms,
                    &resources,
                    is_write,
                    is_disjoint_extends,
                    error_signature.as_deref(),
                    &causal_parents,
                    &ssa_data_producers,
                    &faulted_resources,
                    cache_toks,
                )?;
            }

            TurnEvent::MediaFrame {
                description,
                media_type,
                width,
                height,
                raw_payload,
            } => {
                // v0.0.10 Cache-Safe Multimodal Frame Tiering (fixes Open-AutoGLM 100% per-turn KV bust!):
                // Raw Base64 frame is deduplicated once in `MerkleStore`; Zone-1 receives only a compact
                // lossless `[LATTICE_MEDIA_STUB]` text turn while the active visual frame renders in Zone 3!
                self.user_turn_epoch += 1;
                self.last_turn_was_user = true;
                let frame_hash = self.merkle.put(&raw_payload)?;
                let est_media_toks = self.ingress.estimate_tokens(&raw_payload);
                let att = MediaAttachment {
                    hash: frame_hash.clone(),
                    media_type: media_type.clone(),
                    width,
                    height,
                    est_tokens: est_media_toks,
                };
                let stub_text = if self.ablation.enable_frontier_adapters_and_thinking {
                    self.active_media_frame = Some((att, description.clone()));
                    format!(
                        "[LATTICE_MEDIA_STUB type={media_type} dims={width}x{height} ref=artifact://{}]: {description}",
                        frame_hash.short()
                    )
                } else {
                    format!("[MEDIA_FRAME type={media_type}] {description}\n{raw_payload}")
                };
                let toks = self.ingress.estimate_tokens(&stub_text);
                let causal_parents: Vec<NodeId> = self.ledger.head().into_iter().collect();
                let node = DagNode {
                    id: node_id,
                    parent_id: self.ledger.head(),
                    branch_id: self.ledger.active_branch().to_string(),
                    turn_index: turn_idx,
                    user_turn_epoch: self.user_turn_epoch,
                    kind: NodeKind::User {
                        text: stub_text.clone(),
                        constraints: Vec::new(),
                        is_pinned_constraint: false,
                    },
                    token_count: toks,
                    raw_bytes: stub_text.len(),
                    density_rho: intrinsic_density(stub_text.as_bytes()),
                    causal_parents: causal_parents.clone(),
                    pinned_override: false,
                    stability_zone: StabilityZone::Zone1Stable,
                    extracted_symbols: BTreeSet::new(),
                    referenced_resources: BTreeSet::new(),
                    marked_dead: false,
                };
                self.ledger.append(node)?;
                let empty_syms = BTreeSet::new();
                let empty_res = BTreeSet::new();
                let empty_faults = HashSet::new();
                self.index_ingested_node(
                    node_id,
                    turn_idx,
                    "media_frame",
                    Some(&frame_hash),
                    &stub_text,
                    &stub_text,
                    &empty_syms,
                    &empty_res,
                    false,
                    false,
                    None,
                    &causal_parents,
                    &[],
                    &empty_faults,
                    toks,
                )?;
            }

            TurnEvent::ExternalFileMutation { .. }
            | TurnEvent::ModelSwitch { .. }
            | TurnEvent::SystemPromptRefresh { .. }
            | TurnEvent::RegisterContract { .. }
            | TurnEvent::PinNode { .. }
            | TurnEvent::UnpinNode { .. }
            | TurnEvent::RecordDecision { .. }
            | TurnEvent::ForgetSemantic { .. } => {}
        }

        self.recompute_control_plane(
            Some(node_id),
            ssa_kills,
            faulted_nodes,
            external_refreshes,
            missing_ctx_errors,
            rot_loop,
            phase_shift,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn index_ingested_node(
        &mut self,
        node_id: NodeId,
        turn_idx: u64,
        kind: &str,
        artifact_hash: Option<&ArtifactHash>,
        full_text: &str,
        active_text: &str,
        syms: &BTreeSet<String>,
        resources: &BTreeSet<ResourceKey>,
        is_write: bool,
        is_disjoint_extends: bool,
        error_sig: Option<&str>,
        causal_parents: &[NodeId],
        ssa_data_producers: &[NodeId],
        already_faulted_resources: &HashSet<ResourceKey>,
        tokens: usize,
    ) -> Result<()> {
        // Cache standalone zstd length on the ACTIVE materialized text (exact for Full & Crushed spans),
        // while indexing the FULL raw text in SQLite FTS5 for lossless cold recall!
        let c_slice = &active_text.as_bytes()[..active_text.len().min(2048)];
        let c_val = if self.ablation.enable_fast_kernels {
            crate::info::compression::compressed_len_fast(c_slice)
        } else {
            crate::info::compression::compressed_len(c_slice)
        };
        self.standalone_c_cache.insert(node_id, c_val);
        self.bm25.index_document(node_id, full_text);
        if self.ablation.enable_engram_phrase_memory
            && !full_text.starts_with("[LATTICE_QUARANTINED ")
        {
            self.engram_index.index_node(node_id, full_text);
        }
        let sym_str: String = syms.iter().cloned().collect::<Vec<_>>().join(" ");
        // Prepend deterministic contextualized AST scope breadcrumb (`code-chunk` zero-LLM pattern)
        // into SQLite FTS5 indexing body so cold recall matches exact file/scope/import context.
        let primary_path = resources.iter().find_map(|r| match r {
            ResourceKey::File { path, .. } => Some(path.as_str()),
            _ => None,
        });
        let ast_hdr = build_contextualized_ast_header(primary_path, full_text);
        let fts_body = if ast_hdr.is_empty() {
            full_text.to_string()
        } else {
            format!("{ast_hdr}\n{full_text}")
        };
        self.fts
            .index_node(node_id, turn_idx, kind, artifact_hash, &sym_str, &fts_body)?;

        // Update PDG data/control edges.
        self.pdg.ensure_node(node_id);
        for &cp in causal_parents {
            let ek = if error_sig.is_some() {
                PdgEdgeKind::ControlDep
            } else {
                PdgEdgeKind::DataDep
            };
            self.pdg.add_edge(cp, node_id, ek);
        }

        // Update Heterogeneous Context Graph G_t.
        let res_vec: Vec<ResourceKey> = resources.iter().cloned().collect();
        let sym_vec: Vec<String> = syms.iter().cloned().collect();
        let lex_nbrs = self.bm25.top_k_neighbors(node_id, 4);
        self.context_graph.ingest_turn_links(
            node_id,
            &res_vec,
            is_write,
            &sym_vec,
            error_sig,
            causal_parents,
            &lex_nbrs,
        );

        // v0.0.11 (MiniMax MSA2 2-Step Empirical Markov Lookahead): Track resource transitions
        // and score exact hit-rate whenever an accessed resource was proactively shielded/pre-paged.
        if self.ablation.enable_prefill_warmup_and_lookahead
            && kind != "system"
            && !resources.is_empty()
        {
            for rk in resources {
                if self.pending_lookahead_resources.remove(rk) {
                    self.lookahead_hits_total += 1;
                }
                self.lookahead.record_resource(rk);
            }
        }

        // Update Resource-Aware OS cache prior (ARC + S3-FIFO + LIRS + Denning stack).
        // v0.0.8 (`enable_causal_arc_prior`): Eliminate chronological `prev` T2 scan pollution!
        // Only record accesses for this turn's own resources (all explicitly mentioned resources on
        // User/Assistant turns) plus TRUE SSA `data_producers` — NEVER blind chronological `prev`,
        // which previously gave every 1-hit scan worker a fake 2nd hit and defeated S3-FIFO/ARC/LIRS/Denning!
        if self.ablation.enable_arc_s3fifo {
            if self.ablation.enable_causal_arc_prior {
                if is_disjoint_extends {
                    self.cache_prior.record_access(CacheKey::Node(node_id), tokens);
                } else if kind == "user" || kind == "assistant" {
                    if resources.is_empty() {
                        self.cache_prior.record_access(CacheKey::Node(node_id), tokens);
                    } else {
                        for rk in resources {
                            self.cache_prior
                                .record_access(CacheKey::Resource(rk.clone()), tokens);
                        }
                    }
                } else {
                    let primary_res = resources.iter().next();
                    let already_recorded = primary_res
                        .is_some_and(|rk| already_faulted_resources.contains(rk));
                    if !already_recorded {
                        let ckey = primary_res
                            .cloned()
                            .map(CacheKey::Resource)
                            .unwrap_or(CacheKey::Node(node_id));
                        self.cache_prior.record_access(ckey, tokens);
                    }
                    for &dp in ssa_data_producers {
                        if let Some(pn) = self.ledger.get(dp) {
                            let pkey = pn
                                .referenced_resources
                                .iter()
                                .next()
                                .cloned()
                                .map(CacheKey::Resource)
                                .unwrap_or(CacheKey::Node(dp));
                            // Only touch producer if it represents a distinct resource dependency
                            // (same-resource reads/writes already updated `ckey` above!).
                            if resources.iter().next().map(|r| CacheKey::Resource(r.clone()))
                                != Some(pkey.clone())
                            {
                                self.cache_prior
                                    .record_access(pkey, pn.active_token_count());
                            }
                        }
                    }
                }
            } else {
                // Legacy v0.0.1–v0.0.7 reference path.
                let ckey = if is_disjoint_extends {
                    CacheKey::Node(node_id)
                } else {
                    resources
                        .iter()
                        .next()
                        .cloned()
                        .map(CacheKey::Resource)
                        .unwrap_or(CacheKey::Node(node_id))
                };
                self.cache_prior.record_access(ckey, tokens);
                if !is_disjoint_extends {
                    for &cp in causal_parents {
                        if let Some(pn) = self.ledger.get(cp) {
                            let pkey = pn
                                .referenced_resources
                                .iter()
                                .next()
                                .cloned()
                                .map(CacheKey::Resource)
                                .unwrap_or(CacheKey::Node(cp));
                            self.cache_prior
                                .record_access(pkey, pn.active_token_count());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn recompute_control_plane(
        &mut self,
        new_node: Option<NodeId>,
        ssa_kills: usize,
        faulted_nodes: Vec<(NodeId, usize)>,
        external_refreshes: usize,
        missing_ctx_errors: usize,
        rot_loop: bool,
        phase_shift: bool,
    ) -> Result<TurnStepOutcome> {
        // Layer 2 + Multi-Agent Lease Hygiene (`TTLLock`-inspired): reclaim expired pin leases
        // and abandoned subagent exclusive write locks automatically every turn.
        let _ = self.invariants.expire_leases(self.turn_counter);
        let _ = self.subagents.reclaim_expired_leases(self.turn_counter);

        let killed_set: HashSet<NodeId> = if self.ablation.enable_ssa_kill {
            self.killed_registry.keys().copied().collect()
        } else {
            HashSet::new()
        };

        // Layer 6d + N-LSA Variance-Ranked Coarse Fold Unfolding:
        // On a new UserMessage turn, check if any high-variance heterogeneous `FoldNode` incurs
        // significant query-conditioned expansion error `E_hat(C | q_t) = sim(q, C)*sqrt(sigma^2)*ln(1+L(C))`
        // and selectively unfold up to 2 matching folded members while leaving homogeneous folds compact!
        let mut variance_unfolded = false;
        let mut variance_recalled_ids: HashSet<NodeId> = HashSet::new();
        if self.ablation.enable_fold_variance && !self.active_folds.is_empty() {
            if let Some(nid) = new_node {
                let user_info = self.ledger.get(nid).and_then(|n| match &n.kind {
                    NodeKind::User { text, .. } => Some((
                        text.clone(),
                        n.extracted_symbols.iter().cloned().collect::<HashSet<_>>(),
                        n.referenced_resources
                            .iter()
                            .map(ToString::to_string)
                            .collect::<HashSet<_>>(),
                    )),
                    _ => None,
                });
                if let Some((utext, usyms, ures)) = user_info {
                    let qvec = build_query_sparse_vec(&utext, &usyms, &ures, &self.bm25);
                    let mut fold_errs: Vec<(f64, usize)> = self
                        .active_folds
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, fold)| {
                            let err = fold_expansion_error(
                                &qvec,
                                &fold.centroid_terms,
                                fold.intra_dispersion,
                                fold.original_tokens,
                            );
                            if err >= 0.35 {
                                Some((err, idx))
                            } else {
                                None
                            }
                        })
                        .collect();
                    fold_errs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let mut unfold_targets: Vec<NodeId> = Vec::new();
                    for (_, fidx) in fold_errs.into_iter().take(2) {
                        if let Some(fold) = self.active_folds.get(fidx) {
                            for &fid in &fold.folded_nodes {
                                if !killed_set.contains(&fid) && !unfold_targets.contains(&fid) {
                                    let is_stub = self
                                        .ledger
                                        .get(fid)
                                        .is_some_and(|n| matches!(&n.kind, NodeKind::ToolSpan(ts) if !ts.is_full()));
                                    if is_stub {
                                        unfold_targets.push(fid);
                                        if unfold_targets.len() >= 2 {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let usable_cap = self.model.usable_window();
                    let mut cur_tok = self.active_token_count();
                    for tid in unfold_targets {
                        if cur_tok + 1024 < usable_cap
                            && RewriteEngine::apply_unfold(
                                &mut self.ledger,
                                &mut self.merkle,
                                &self.ingress,
                                tid,
                            )
                            .unwrap_or(false)
                        {
                            cur_tok = self.active_token_count();
                            variance_unfolded = true;
                            variance_recalled_ids.insert(tid);
                            self.fold_variance_unfolds += 1;
                        }
                    }
                }
            }
        }

        // Layer 6d (Pre-Optimizer): Zero-LLM Semantic Proactive Recall (`R_unfold_semantic`)!
        // On a new UserMessage turn, check if any non-killed evicted Stub strongly matches the
        // user's query via hybrid BM25 + Online Corpus PPMI + Char-3gram Morphology (excluding
        // self-match on the UserMessage itself!). Unfold up to 2 matches into compact Tier-1
        // Crushed skeletons BEFORE Layer 5b so the Goldilocks optimizer retains them over cold noise!
        let mut semantic_unfolded = false;
        let mut semantic_recalled_ids: HashSet<NodeId> = HashSet::new();
        if self.ablation.enable_ppmi_subword {
            if let Some(nid) = new_node {
                let user_text_opt = self.ledger.get(nid).and_then(|n| match &n.kind {
                    NodeKind::User { text, .. } => Some(text.clone()),
                    _ => None,
                });
                if let Some(user_text) = user_text_opt {
                    // Exclude the UserMessage itself AND already-live Full/Crushed nodes from the
                    // normalization denominator so a big live file (e.g. `src/router.rs`) can never
                    // suppress recall of an evicted stub (`docs/rfc_cache_4.md` or distant epoch spec)!
                    let mut exclude_denom: HashSet<NodeId> = [nid].into_iter().collect();
                    for n in self.ledger.active_nodes() {
                        if matches!(&n.kind, NodeKind::ToolSpan(ts) if ts.is_full()) {
                            exclude_denom.insert(n.id);
                        }
                    }
                    let glossary_opt = if self.ablation.enable_glossary_synonyms
                        && !self.glossary.is_empty()
                    {
                        Some(&self.glossary)
                    } else {
                        None
                    };
                    let user_hybrid = self.bm25.normalized_scores_hybrid_with_glossary(
                        &user_text,
                        &exclude_denom,
                        None,
                        glossary_opt,
                    );
                    // Layer 3e + 6d synergy: when Closed-Block Ward Tree is populated, also score
                    // evicted stubs inside UCB+SphereIndex+Entropy-selected closed blocks so outlier specs
                    // buried in distant epochs (and boundary causal successors) are rescued cleanly!
                    let ward_recall_scores = if self.ablation.enable_ward_tree
                        && self.ward_tree.closed_blocks_count() >= 1
                    {
                        let user_syms: HashSet<String> = self
                            .ledger
                            .get(nid)
                            .map(|n| n.extracted_symbols.iter().cloned().collect())
                            .unwrap_or_default();
                        let user_res: HashSet<String> = self
                            .ledger
                            .get(nid)
                            .map(|n| n.referenced_resources.iter().map(ToString::to_string).collect())
                            .unwrap_or_default();
                        let expanded_user = glossary_opt
                            .map(|g| g.expand_query_string(&user_text, 8))
                            .unwrap_or_else(|| user_text.clone());
                        let qv = build_query_sparse_vec(
                            &expanded_user,
                            &user_syms,
                            &user_res,
                            &self.bm25,
                        );
                        self.ward_tree.score_candidate_nodes_v7(
                            &qv,
                            self.bm25.vocab_size(),
                            self.controller.ucb_spread_z(),
                            self.controller.ucb_struct_z(),
                            self.controller.ucb_lex_z(),
                            self.ablation.enable_ucb_spread,
                            self.ablation.enable_entropy_beam,
                            self.ablation.enable_turbovec_b4_b2,
                            self.ablation.enable_subspace_cofetch,
                        )
                    } else {
                        HashMap::new()
                    };
                    let all_active_ids: HashSet<NodeId> = self
                        .ledger
                        .active_nodes()
                        .into_iter()
                        .map(|n| n.id)
                        .collect();
                    // Layer 3d + 6d synergy: also compute Shannon-IDF Adamic-Adar 2-hop structural
                    // affinity from the user query + its strongest directly matched anchor nodes!
                    let struct_aff = if self.ablation.enable_link_prediction
                        && self.ablation.enable_ppr_graph
                    {
                        let mut seeds = vec![nid];
                        let mut top_anchors: Vec<(f64, NodeId)> = user_hybrid
                            .iter()
                            .filter(|(id, sc)| {
                                **sc >= 0.30
                                    && !killed_set.contains(id)
                                    && self
                                        .ledger
                                        .get(**id)
                                        .is_some_and(|n| matches!(n.kind, NodeKind::ToolSpan(_)))
                            })
                            .map(|(id, sc)| (*sc, *id))
                            .collect();
                        top_anchors.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        for (_, aid) in top_anchors.into_iter().take(3) {
                            seeds.push(aid);
                        }
                        self.context_graph
                            .structural_link_affinity(&seeds, &all_active_ids)
                    } else {
                        HashMap::new()
                    };
                    let live_res_now = self.materialized_live_resources();
                    let mut direct_anchor_hits: HashMap<NodeId, f64> = HashMap::new();
                    let mut recall_map: HashMap<NodeId, f64> = HashMap::new();
                    for n in self.ledger.active_nodes() {
                        if killed_set.contains(&n.id) {
                            continue;
                        }
                        let NodeKind::ToolSpan(ts) = &n.kind else {
                            continue;
                        };
                        let lex_score = user_hybrid.get(&n.id).copied().unwrap_or(0.0);
                        let aa_score = struct_aff.get(&n.id).copied().unwrap_or(0.0);
                        let ward_score = ward_recall_scores.get(&n.id).copied().unwrap_or(0.0);
                        // Exact path/resource mention in user prompt breaks ties across numbered
                        // sibling docs (e.g. `docs/rfc_cache_4.md`, `crates/storage/src/spec_core.rs`)!
                        let exact_path_hit = ts.effects.iter().any(|e| match e {
                            ToolEffect::Read { key, .. } | ToolEffect::Write { key, .. } => {
                                let raw_key = key.to_string();
                                let path_only =
                                    raw_key.strip_prefix("file:").unwrap_or(&raw_key);
                                path_only.len() >= 4 && user_text.contains(path_only)
                            }
                            _ => false,
                        });
                        let mut score = if aa_score >= 0.45 {
                            lex_score.max(aa_score)
                        } else {
                            lex_score
                        };
                        if ward_score >= 0.22 {
                            // Rescues high-specificity outlier specs inside UCB+Entropy closed buckets!
                            score = score.max((0.55 + ward_score).min(1.15));
                        }
                        if exact_path_hit {
                            score = (score + 0.65).min(1.50);
                        }
                        if score >= 0.30 {
                            direct_anchor_hits.insert(n.id, score);
                        }
                        if ts.is_full() {
                            continue;
                        }
                        let has_missing_res = ts.effects.iter().any(|e| match e {
                            ToolEffect::Read { key, .. } | ToolEffect::Write { key, .. } => {
                                !live_res_now.contains(key)
                            }
                            _ => false,
                        });
                        if has_missing_res && score >= 0.30 {
                            recall_map.insert(n.id, score);
                        }
                    }

                    // BasinKV Zero-Parameter 1-Hop Causal Boundary Continuation Co-Fetch (`f64::next_down`):
                    // non-recursively promotes any evicted `Extends` / `TestFail -> FixWrite` causal
                    // successor of a directly matched anchor to `f64::next_down(anchor_score)`!
                    if self.ablation.enable_subspace_cofetch
                        && !self.causal_boundary_edges.is_empty()
                        && !direct_anchor_hits.is_empty()
                    {
                        for &(src, dst) in &self.causal_boundary_edges {
                            let Some(&anchor_score) = direct_anchor_hits.get(&src) else {
                                continue;
                            };
                            if killed_set.contains(&dst) {
                                continue;
                            }
                            let Some(dst_node) = self.ledger.get(dst) else {
                                continue;
                            };
                            let NodeKind::ToolSpan(ts) = &dst_node.kind else {
                                continue;
                            };
                            if ts.is_full() {
                                continue;
                            }
                            let has_missing_res = ts.effects.iter().any(|e| match e {
                                ToolEffect::Read { key, .. } | ToolEffect::Write { key, .. } => {
                                    !live_res_now.contains(key)
                                }
                                _ => false,
                            });
                            if has_missing_res {
                                let cofetch = anchor_score.next_down().max(0.30);
                                let entry = recall_map.entry(dst).or_insert(0.0);
                                if cofetch > *entry {
                                    *entry = cofetch;
                                }
                            }
                        }
                    }

                    let mut recall_cands: Vec<(f64, NodeId)> =
                        recall_map.into_iter().map(|(id, sc)| (sc, id)).collect();
                    recall_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    // When the Closed-Block Ward Tree is active, allow unfolding up to the entropy-
                    // adapted recall cap (up to 4-5 distant epoch specs + causal boundary continuations!).
                    let unfold_cap = if self.ablation.enable_ward_tree
                        && self.ablation.enable_entropy_beam
                        && self.ward_tree.closed_blocks_count() >= 2
                    {
                        if self.ablation.enable_subspace_cofetch {
                            self.ward_tree.last_report().effective_beam_width.clamp(4, 5)
                        } else {
                            self.ward_tree.last_report().effective_beam_width.clamp(3, 4)
                        }
                    } else {
                        3
                    };
                    recall_cands.truncate(unfold_cap);

                    let usable_cap = self.model.usable_window();
                    let mut cur_tok = self.active_token_count();
                    let active_syms: HashSet<String> = self
                        .ledger
                        .get(nid)
                        .map(|n| n.extracted_symbols.iter().cloned().collect())
                        .unwrap_or_default();

                    for (_, cand_id) in recall_cands {
                        let meta_info = self.ledger.get(cand_id).and_then(|n| match &n.kind {
                            NodeKind::ToolSpan(ts) => match &ts.outcome {
                                crate::types::Outcome::Stub {
                                    hash,
                                    meta,
                                    token_count,
                                    ..
                                } => Some((
                                    ts.tool_name.clone(),
                                    hash.clone(),
                                    meta.ssa_version,
                                    *token_count,
                                )),
                                _ => None,
                            },
                            _ => None,
                        });
                        if let Some((tname, hash, ssa_ver, old_stub_tok)) = meta_info {
                            if let Ok(raw_body) = self.merkle.get(&hash) {
                                let raw_toks = self.ingress.estimate_tokens(&raw_body);
                                let empty_frefs = HashMap::new();
                                let ctx = crate::transform::CrushContext {
                                    hash: &hash,
                                    tool_name: &tname,
                                    query_terms: &self.latest_user_query_terms,
                                    active_symbols: &active_syms,
                                    forward_ref_keys: &empty_frefs,
                                    bytes_per_token: self.ingress.bytes_per_token(),
                                    target_tokens: (self.model.effective_window / 8).clamp(256, 2048),
                                    fidelity_multiplier: 1.0,
                                    is_direct_resource_read: false,
                                    density_rho: if self.ablation.enable_density_log_budget {
                                        Some(intrinsic_density(raw_body.as_bytes()))
                                    } else {
                                        None
                                    },
                                };
                                let new_outcome = if self.ablation.enable_structural_crushing {
                                    if let Some(crushed) =
                                        crate::transform::route_and_crush(&raw_body, &ctx)
                                    {
                                        crate::types::Outcome::Crushed {
                                            hash: hash.clone(),
                                            body: crushed.body,
                                            content_kind: crushed.kind,
                                            ssa_version: ssa_ver,
                                            raw_bytes: raw_body.len(),
                                            original_tokens: raw_toks,
                                            token_count: crushed.crushed_tokens,
                                            preserved_signals: crushed.preserved_signals,
                                            lossless: crushed.lossless,
                                        }
                                    } else {
                                        crate::types::Outcome::Full {
                                            hash: hash.clone(),
                                            body: raw_body.clone(),
                                            ssa_version: ssa_ver,
                                            raw_bytes: raw_body.len(),
                                            token_count: raw_toks,
                                        }
                                    }
                                } else {
                                    crate::types::Outcome::Full {
                                        hash: hash.clone(),
                                        body: raw_body.clone(),
                                        ssa_version: ssa_ver,
                                        raw_bytes: raw_body.len(),
                                        token_count: raw_toks,
                                    }
                                };
                                let added = new_outcome.token_count().saturating_sub(old_stub_tok);
                                if cur_tok + added < usable_cap {
                                    let mut unfolded_ckey = None;
                                    let mut unfolded_toks = 0usize;
                                    if let Some(node) = self.ledger.get_mut(cand_id) {
                                        if let NodeKind::ToolSpan(ts) = &mut node.kind {
                                            ts.outcome = new_outcome;
                                            node.token_count = ts.total_tokens();
                                            node.marked_dead = false;
                                            unfolded_toks = node.token_count;
                                            unfolded_ckey = node
                                                .referenced_resources
                                                .iter()
                                                .next()
                                                .cloned()
                                                .map(CacheKey::Resource)
                                                .or(Some(CacheKey::Node(cand_id)));
                                            cur_tok += added;
                                            semantic_unfolded = true;
                                            semantic_recalled_ids.insert(cand_id);
                                        }
                                    }
                                    if self.ablation.enable_arc_s3fifo {
                                        if let Some(ckey) = unfolded_ckey {
                                            // A semantic recall of an evicted stub is a verified
                                            // ghost-cache hit: promote directly into ARC T2 / S3-Main
                                            // so the next tool turn does not thrash-evict it.
                                            self.cache_prior.record_access(ckey.clone(), unfolded_toks);
                                            self.cache_prior.record_access(ckey, unfolded_toks);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Zero-lag closed-loop fault reaction + v0.0.8 Denning (1968) Working-Set Swap-In (Pre-Paging):
        // When a verified Layer-1a SSA page fault occurs, immediately expand AIMD soft_envelope &
        // Denning working-set envelope BEFORE building `ordered_refs`, and proactively swap in any
        // offloaded cyclic siblings inside W(t, D*) from the lossless Merkle store so subsequent
        // cyclic turns hit verbatim in-place (zero cascading cold-lap page faults!).
        let mut prepaged_ws_unfolded = false;
        let mut prepaged_ws_ids: HashSet<NodeId> = HashSet::new();
        if !faulted_nodes.is_empty() {
            self.controller
                .on_verified_page_faults(&faulted_nodes, self.ablation.enable_online_control);
            if self.ablation.enable_denning_proactive_ws && self.ablation.enable_arc_s3fifo {
                if let Some(ws_tokens) = self.cache_prior.proactive_cyclic_working_set_tokens() {
                    self.controller.on_denning_working_set(
                        ws_tokens,
                        !self.model.pricing.supports_prefix_cache,
                        self.ablation.enable_online_control,
                    );
                }
                self.cache_prior
                    .set_capacity(self.controller.soft_envelope());
                let ws_resources = self.cache_prior.verified_working_set_resources();
                if !ws_resources.is_empty() {
                    let mut live_res_now = self.materialized_live_resources();
                    let total_n = self.ledger.active_lineage_ids().len();
                    let usable_cap = self.model.usable_window();
                    let env_cap = self.controller.soft_envelope();
                    let mut cur_raw = self.active_token_count();
                    let bpt = self.ingress.bytes_per_token().max(1.0);
                    for rk in ws_resources {
                        if live_res_now.contains(&rk) {
                            continue;
                        }
                        let cand_opt = self
                            .ledger
                            .active_nodes()
                            .into_iter()
                            .rev()
                            .find_map(|n| {
                                if killed_set.contains(&n.id) {
                                    return None;
                                }
                                let NodeKind::ToolSpan(ts) = &n.kind else {
                                    return None;
                                };
                                let crate::types::Outcome::Stub {
                                    meta,
                                    status: crate::types::StubStatus::Offloaded,
                                    token_count,
                                    ..
                                } = &ts.outcome
                                else {
                                    return None;
                                };
                                let matches_rk = ts.effects.iter().any(|e| match e {
                                    ToolEffect::Read { key, .. }
                                    | ToolEffect::Write { key, .. } => key == &rk,
                                    _ => false,
                                });
                                if matches_rk {
                                    let est_full = (meta.raw_bytes as f64 / bpt).ceil() as usize;
                                    let est_added = est_full.saturating_sub(*token_count);
                                    Some((n.id, est_added))
                                } else {
                                    None
                                }
                            });
                        if let Some((cand_id, est_added)) = cand_opt {
                            if cur_raw + est_added <= env_cap
                                && crate::optimizer::projected_wire_tokens(
                                    cur_raw + est_added,
                                    total_n,
                                ) <= usable_cap
                                && RewriteEngine::apply_unfold(
                                    &mut self.ledger,
                                    &mut self.merkle,
                                    &self.ingress,
                                    cand_id,
                                )
                                .unwrap_or(false)
                            {
                                cur_raw = self.active_token_count();
                                live_res_now.insert(rk);
                                prepaged_ws_unfolded = true;
                                prepaged_ws_ids.insert(cand_id);
                            }
                        }
                    }
                }
            }
        }

        // v0.0.11 Pillar 1 & 2 (MiniMax MFlashKV PureLRU Prefill Warmup + MSA2 2-Step Lookahead):
        // (a) Turn-1 prefill anchor warmup,
        // (b) Soft priority boosting for already-live Markov successors (NEVER hard-pinning them into
        //     `pinned_set`, preserving exact Goldilocks `B*`!),
        // (c) Ski-Rental break-even active pre-paging of cold `StubStatus::Offloaded` successors from
        //     `MerkleStore` + zero-KV-bust (`P_buy == 0`) MSA2 lookahead demand paging!
        let mut lookahead_prefetched_ids: HashSet<NodeId> = HashSet::new();
        let mut lookahead_boosted_ids: HashMap<NodeId, f64> = HashMap::new();
        let mut lookahead_current_live_ids: HashSet<NodeId> = HashSet::new();
        let mut lookahead_demand_paging_active = false;
        if self.ablation.enable_prefill_warmup_and_lookahead && self.ablation.enable_arc_s3fifo {
            if self.turn_counter == 1 {
                if let Some(nid) = new_node {
                    self.warmup_anchors_from_node(nid);
                }
            }
            if !phase_shift {
                if let Some(nid) = new_node {
                    let touched_res: Vec<ResourceKey> = self
                        .ledger
                        .get(nid)
                        .map(|n| n.referenced_resources.iter().cloned().collect())
                        .unwrap_or_default();
                    if !touched_res.is_empty() {
                        // Record authoritative live SSA nodes for this turn's touched resources
                        // (so `LiveAlias` reads keep their underlying verbatim prefix node protected!).
                        for rk in &touched_res {
                            if let Some(st) = self.ssa.resources().get(rk) {
                                lookahead_current_live_ids.insert(st.writer_or_reader_node);
                            }
                        }
                        let mut merged_preds: BTreeMap<ResourceKey, f64> = BTreeMap::new();
                        for rk in &touched_res {
                            for (pred_rk, conf) in
                                self.lookahead.predict_from_chain(rk, 0.55, 2, 2)
                            {
                                if !touched_res.contains(&pred_rk) {
                                    let e = merged_preds.entry(pred_rk).or_insert(0.0);
                                    if conf > *e {
                                        *e = conf;
                                    }
                                }
                            }
                        }
                        let mut ranked_preds: Vec<(ResourceKey, f64)> =
                            merged_preds.into_iter().collect();
                        ranked_preds
                            .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        ranked_preds.truncate(2);

                        if !ranked_preds.is_empty() {
                            // High-confidence Markov predictability on an uncached (`P_buy == 0`) API
                            // under real working-set pressure enables MSA2-style demand paging:
                            // pre-page imminent successor on time while letting non-imminent cyclic
                            // files rest cold in `MerkleStore`!
                            if !self.model.pricing.supports_prefix_cache
                                && ranked_preds[0].1 >= 0.55
                                && (self.cache_prior.verified_ws_horizon() >= 2
                                    || self.active_token_count() > self.model.effective_window)
                            {
                                lookahead_demand_paging_active = true;
                            }
                            let mut live_res_now = self.materialized_live_resources();
                            let total_n = self.ledger.active_lineage_ids().len();
                            let usable_cap = self.model.usable_window();
                            let env_cap = if lookahead_demand_paging_active {
                                usable_cap
                            } else {
                                self.controller.soft_envelope()
                            };
                            let mut cur_raw = self.active_token_count();
                            let bpt = self.ingress.bytes_per_token().max(1.0);
                            let c_write = self.model.pricing.c_write();
                            let c_cache = self.model.pricing.c_cache();
                            let write_minus_cache = (c_write - c_cache).max(0.0);
                            let already_mutating = semantic_unfolded || prepaged_ws_unfolded;

                            for (pred_idx, (pred_rk, conf)) in ranked_preds.into_iter().enumerate() {
                                if self.pending_lookahead_resources.len() >= 8 {
                                    if let Some(first_k) =
                                        self.pending_lookahead_resources.iter().next().cloned()
                                    {
                                        self.pending_lookahead_resources.remove(&first_k);
                                    }
                                }
                                self.pending_lookahead_resources.insert(pred_rk.clone());

                                // Check authoritative SSA snapshot first so `find_live_identical_read`
                                // and `SsaTracker::apply_effects_with_spans` see the exact restored node!
                                let ssa_auth_id = self
                                    .ssa
                                    .resources()
                                    .get(&pred_rk)
                                    .map(|st| st.writer_or_reader_node);
                                let ssa_auth_is_live = ssa_auth_id.is_some_and(|aid| {
                                    !killed_set.contains(&aid)
                                        && self.ledger.get(aid).is_some_and(|n| {
                                            matches!(&n.kind, NodeKind::ToolSpan(ts) if ts.is_full())
                                        })
                                });

                                if ssa_auth_is_live {
                                    if let Some(live_id) = ssa_auth_id {
                                        lookahead_boosted_ids.insert(live_id, conf);
                                        // Under active uncached demand paging, shield the exact imminent
                                        // 1-step successor so the optimizer never drops it before turn t+1!
                                        if lookahead_demand_paging_active && pred_idx == 0 {
                                            lookahead_prefetched_ids.insert(live_id);
                                        }
                                        self.lookahead_shields_total += 1;
                                    }
                                } else if live_res_now.contains(&pred_rk) && ssa_auth_id.is_none() {
                                    let live_id_opt = self
                                        .ledger
                                        .active_nodes()
                                        .into_iter()
                                        .rev()
                                        .find_map(|n| {
                                            if killed_set.contains(&n.id) {
                                                return None;
                                            }
                                            let NodeKind::ToolSpan(ts) = &n.kind else {
                                                return None;
                                            };
                                            if !ts.is_full() {
                                                return None;
                                            }
                                            let hit = ts.effects.iter().any(|e| match e {
                                                ToolEffect::Read { key, .. }
                                                | ToolEffect::Write { key, .. } => key == &pred_rk,
                                                _ => false,
                                            });
                                            if hit {
                                                Some(n.id)
                                            } else {
                                                None
                                            }
                                        });
                                    if let Some(live_id) = live_id_opt {
                                        lookahead_boosted_ids.insert(live_id, conf);
                                        if lookahead_demand_paging_active && pred_idx == 0 {
                                            lookahead_prefetched_ids.insert(live_id);
                                        }
                                        self.lookahead_shields_total += 1;
                                    }
                                } else {
                                    // Cold offloaded successor: ALWAYS target the authoritative SSA snapshot
                                    // node first (eliminating false SSA page faults on LiveAlias histories!),
                                    // then fall back to the newest Offloaded node matching `pred_rk`.
                                    let active_snapshot = self.ledger.active_nodes();
                                    let mut cand_found: Option<(NodeId, usize, usize, usize)> =
                                        None;
                                    let mut suffix_toks_after = 0usize;
                                    for n in active_snapshot.iter().rev() {
                                        let is_target = if let Some(aid) = ssa_auth_id {
                                            n.id == aid && !killed_set.contains(&n.id)
                                        } else {
                                            !killed_set.contains(&n.id)
                                        };
                                        if is_target {
                                            if let NodeKind::ToolSpan(ts) = &n.kind {
                                                if let crate::types::Outcome::Stub {
                                                    meta,
                                                    status: crate::types::StubStatus::Offloaded,
                                                    token_count,
                                                    ..
                                                } = &ts.outcome
                                                {
                                                    let hit = ssa_auth_id == Some(n.id)
                                                        || ts.effects.iter().any(|e| match e {
                                                            ToolEffect::Read { key, .. }
                                                            | ToolEffect::Write { key, .. } => {
                                                                key == &pred_rk
                                                            }
                                                            _ => false,
                                                        });
                                                    if hit {
                                                        let est_full = (meta.raw_bytes as f64 / bpt)
                                                            .ceil()
                                                            as usize;
                                                        let est_added =
                                                            est_full.saturating_sub(*token_count);
                                                        cand_found = Some((
                                                            n.id,
                                                            est_full,
                                                            est_added,
                                                            suffix_toks_after,
                                                        ));
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        suffix_toks_after += n.active_token_count();
                                    }

                                    if let Some((cand_id, est_full, est_added, suffix_after)) =
                                        cand_found
                                    {
                                        let prefix_bust_free = !self
                                            .model
                                            .pricing
                                            .supports_prefix_cache
                                            || self.model.pricing.supports_portal_visibility
                                            || already_mutating;
                                        let break_even_ok = prefix_bust_free
                                            || (write_minus_cache * (suffix_after as f64)
                                                <= c_write * (est_full as f64) * conf);
                                        let fits_budget = cur_raw + est_added <= env_cap
                                            && crate::optimizer::projected_wire_tokens(
                                                cur_raw + est_added,
                                                total_n,
                                            ) <= usable_cap;
                                        if break_even_ok
                                            && fits_budget
                                            && RewriteEngine::apply_unfold(
                                                &mut self.ledger,
                                                &mut self.merkle,
                                                &self.ingress,
                                                cand_id,
                                            )
                                            .unwrap_or(false)
                                        {
                                            cur_raw = self.active_token_count();
                                            live_res_now.insert(pred_rk.clone());
                                            lookahead_prefetched_ids.insert(cand_id);
                                            lookahead_boosted_ids.insert(cand_id, conf);
                                            self.lookahead_prefetches_total += 1;
                                            let unfolded_toks = self
                                                .ledger
                                                .get(cand_id)
                                                .map(|n| n.active_token_count())
                                                .unwrap_or(est_full);
                                            self.cache_prior.record_access(
                                                CacheKey::Resource(pred_rk),
                                                unfolded_toks,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let ordered_refs = self.ledger.active_nodes();
        let active_set: HashSet<NodeId> = ordered_refs.iter().map(|n| n.id).collect();
        // v0.0.9 Phase-Aware ACT-R/FSRS Activity-Time Clock & T2/S3-Main Demotion + Stale Error Hygiene:
        if self.ablation.enable_phase_actr_memory && self.ablation.enable_arc_s3fifo {
            self.cache_prior.advance_activity_time(self.last_jsd);
        }
        if phase_shift {
            if self.ablation.enable_phase_actr_memory {
                let mut protected_keys: HashSet<CacheKey> = HashSet::new();
                if let Some(nid) = new_node {
                    if let Some(nn) = self.ledger.get(nid) {
                        for rk in &nn.referenced_resources {
                            protected_keys.insert(CacheKey::Resource(rk.clone()));
                        }
                        protected_keys.insert(CacheKey::Node(nid));
                    }
                }
                for n in &ordered_refs {
                    if matches!(
                        n.kind,
                        NodeKind::User {
                            is_pinned_constraint: true,
                            ..
                        }
                    ) || n.pinned_override
                    {
                        for rk in &n.referenced_resources {
                            protected_keys.insert(CacheKey::Resource(rk.clone()));
                        }
                    }
                }
                if self.ablation.enable_dual_profile {
                    for aid in self.profile.durable_anchor_nodes() {
                        if let Some(an) = self.ledger.get(aid) {
                            for rk in &an.referenced_resources {
                                protected_keys.insert(CacheKey::Resource(rk.clone()));
                            }
                        }
                    }
                }
                for &rid in semantic_recalled_ids
                    .iter()
                    .chain(variance_recalled_ids.iter())
                    .chain(prepaged_ws_ids.iter())
                {
                    if let Some(rn) = self.ledger.get(rid) {
                        for rk in &rn.referenced_resources {
                            protected_keys.insert(CacheKey::Resource(rk.clone()));
                        }
                        protected_keys.insert(CacheKey::Node(rid));
                    }
                }
                self.cache_prior.on_phase_shift_demote(&protected_keys);
                self.ssa.clear_non_test_error_signals();
            } else {
                self.cache_prior.on_phase_shift();
            }
            if self.ablation.enable_prefill_warmup_and_lookahead {
                self.lookahead.on_phase_shift();
                self.pending_lookahead_resources.clear();
                if self.ablation.enable_arc_s3fifo {
                    if let Some(nid) = new_node {
                        // Warm ONLY the new phase's explicitly cited resources (never `causal_parents`
                        // from the abandoned old phase that `on_phase_shift_demote` just demoted!).
                        let mut anchors: Vec<CacheKey> = Vec::new();
                        if let Some(node) = self.ledger.get(nid) {
                            for rk in &node.referenced_resources {
                                anchors.push(CacheKey::Resource(rk.clone()));
                            }
                        }
                        if !anchors.is_empty() {
                            let n = self.cache_prior.warmup_from_anchors(&anchors, 512);
                            self.warmup_seeds_total += n as u64;
                        }
                    }
                }
            }
        }
        let mut pinned_set = if self.ablation.enable_phase_actr_memory {
            self.invariants.compute_pinned_set_scoped(
                &ordered_refs,
                &self.ssa,
                self.last_phase_boundary_turn,
            )
        } else {
            self.invariants.compute_pinned_set(&ordered_refs, &self.ssa)
        };
        pinned_set.extend(semantic_recalled_ids.iter().copied());
        pinned_set.extend(variance_recalled_ids.iter().copied());
        pinned_set.extend(prepaged_ws_ids.iter().copied());
        pinned_set.extend(lookahead_prefetched_ids.iter().copied());
        if lookahead_demand_paging_active {
            pinned_set.extend(lookahead_current_live_ids.iter().copied());
        }
        if self.ablation.enable_trust_lattice {
            pinned_set.retain(|id| self.trust.is_allowed_for_assembly(*id));
        }

        // Build active task frontier C_t = latest user goal + unresolved errors + most recent 2 turns.
        let mut frontier_ids: Vec<NodeId> = self.ssa.unresolved_error_nodes().into_iter().collect();
        if let Some(last_user) = ordered_refs
            .iter()
            .rev()
            .find(|n| matches!(n.kind, NodeKind::User { .. }))
        {
            frontier_ids.push(last_user.id);
        }
        for n in ordered_refs.iter().rev().take(2) {
            frontier_ids.push(n.id);
        }
        frontier_ids.sort_unstable();
        frontier_ids.dedup();
        let frontier_set: HashSet<NodeId> = frontier_ids.iter().copied().collect();

        let frontier_texts: Vec<String> = frontier_ids
            .iter()
            .filter_map(|id| self.ledger.get(*id).map(|n| n.searchable_text()))
            .collect();
        let frontier_query = frontier_texts.join("\n");

        // Layer 1b: Backward PDG causal distances & median causal radius.
        let pdg_distances = if self.ablation.enable_pdg_slice {
            self.pdg.causal_distances(&frontier_ids)
        } else {
            HashMap::new()
        };
        let median_radius = if self.ablation.enable_pdg_slice {
            self.pdg.median_causal_radius(&frontier_ids)
        } else {
            2.0
        };

        // Layer 3e (Early Sublinear Prefilter): Sync Closed-Block Ward Context Tree BEFORE expensive
        // O(|V|) graph link prediction, Tarjan bridges, and zstd/CELF scoring!
        // Only engages once closed historical nodes exceed the analytic crossover (>= 48), giving
        // zero overhead on short sessions and real CPU p95 savings on 100–50,000-turn trajectories!
        let micro_pools = if self.ablation.enable_fold_variance {
            extract_causal_micro_pools(&ordered_refs)
        } else {
            Vec::new()
        };
        if self.ablation.enable_ward_tree {
            self.ward_tree
                .set_fast_kernels(self.ablation.enable_fast_kernels);
            self.ward_tree.sync_closed_blocks_with_edges(
                &ordered_refs,
                &pinned_set,
                &self.bm25,
                &micro_pools,
                &self.causal_boundary_edges,
                phase_shift,
            );
        }
        let frontier_syms: HashSet<String> = frontier_ids
            .iter()
            .filter_map(|id| self.ledger.get(*id))
            .flat_map(|n| n.extracted_symbols.iter().cloned())
            .collect();
        let frontier_res: HashSet<String> = frontier_ids
            .iter()
            .filter_map(|id| self.ledger.get(*id))
            .flat_map(|n| n.referenced_resources.iter().map(ToString::to_string))
            .collect();
        let glossary_opt = if self.ablation.enable_glossary_synonyms && !self.glossary.is_empty() {
            Some(&self.glossary)
        } else {
            None
        };
        let ward_frontier_query = glossary_opt
            .map(|g| g.expand_query_string(&frontier_query, 10))
            .unwrap_or_else(|| frontier_query.clone());
        let closed_blocks_changed =
            self.ward_tree.closed_blocks_count() != self.last_closed_blocks_count;
        self.last_closed_blocks_count = self.ward_tree.closed_blocks_count();
        let retrieval_mode = if self.ablation.enable_csa2_dsa_hierarchy {
            self.controller.classify_csa2_retrieval_mode(
                self.last_jsd,
                phase_shift,
                closed_blocks_changed,
                !faulted_nodes.is_empty(),
                self.last_turn_was_user,
            )
        } else {
            crate::types::RetrievalMode::Full
        };
        let tree_report = if self.ablation.enable_csa2_dsa_hierarchy {
            self.ward_tree.query_candidates_v10(
                &ward_frontier_query,
                &frontier_syms,
                &frontier_res,
                &self.bm25,
                self.controller.ucb_spread_z(),
                self.controller.ucb_struct_z(),
                self.controller.ucb_lex_z(),
                self.ablation.enable_ward_tree,
                self.ablation.enable_ucb_spread,
                self.ablation.enable_entropy_beam,
                self.ablation.enable_turbovec_b4_b2,
                self.ablation.enable_subspace_cofetch,
                retrieval_mode,
            )
        } else {
            self.ward_tree.query_candidates_v7(
                &ward_frontier_query,
                &frontier_syms,
                &frontier_res,
                &self.bm25,
                self.controller.ucb_spread_z(),
                self.controller.ucb_struct_z(),
                self.controller.ucb_lex_z(),
                self.ablation.enable_ward_tree,
                self.ablation.enable_ucb_spread,
                self.ablation.enable_entropy_beam,
                self.ablation.enable_turbovec_b4_b2,
                self.ablation.enable_subspace_cofetch,
            )
        };
        if tree_report.used_tree_prefilter {
            self.last_frontier_query_vec = build_query_sparse_vec(
                &ward_frontier_query,
                &frontier_syms,
                &frontier_res,
                &self.bm25,
            );
        }
        let tree_pruned_ref = if tree_report.used_tree_prefilter {
            Some(&tree_report.pruned_nodes)
        } else {
            None
        };
        let active_eval_set: HashSet<NodeId> = if let Some(pruned) = tree_pruned_ref {
            active_set
                .iter()
                .copied()
                .filter(|id| !pruned.contains(id) || pinned_set.contains(id))
                .collect()
        } else {
            active_set.clone()
        };

        // Layer 3b + 3d: Sublinear ACL Local Push PPR + Adamic-Adar/Resource Allocation Link Prediction
        // + amortized Tarjan bridges & Leiden communities (scoped to active_eval_set when tree prefilters!).
        let mut ppr_scores = if self.ablation.enable_ppr_graph {
            self.context_graph
                .local_push_ppr(&frontier_ids, median_radius, 2e-3)
        } else {
            HashMap::new()
        };
        if self.ablation.enable_link_prediction && self.ablation.enable_ppr_graph {
            let link_aff = self
                .context_graph
                .structural_link_affinity(&frontier_ids, &active_eval_set);
            for (nid, aff) in link_aff {
                // Only elevate genuine multi-symbol / high-specificity 2-hop structural bridges!
                if aff >= 0.40 {
                    let boost = 0.55 * aff;
                    let entry = ppr_scores.entry(nid).or_insert(0.0);
                    if boost > *entry {
                        *entry = boost;
                    }
                }
            }
            // Layer 3d Distance Intelligence: reinforce only high-confidence 2-hop multiplicative
            // Dijkstra paths (`prod w_i >= 0.62`) without inflating generic 1-hop chronological noise!
            let path_conf = self
                .context_graph
                .multiplicative_path_confidence(&frontier_ids, 0.85, 2);
            for (nid, conf) in path_conf {
                if active_eval_set.contains(&nid) && !frontier_set.contains(&nid) && conf >= 0.62 {
                    let boost = 0.50 * conf;
                    let entry = ppr_scores.entry(nid).or_insert(0.0);
                    if boost > *entry {
                        *entry = boost;
                    }
                }
            }
        }
        // Adaptive topology refresh cadence: keeps classic 5-turn cadence on short/medium sessions
        // (zero drift on W1-W13) and scales smoothly with sqrt(|V|) when WardTree prefilter activates!
        let topo_interval = if tree_report.used_tree_prefilter {
            ((active_set.len() as f64).sqrt().ceil() as u64).max(8)
        } else {
            5
        };
        let refresh_graph_struct = phase_shift
            || self.cached_communities.is_empty()
            || self.turn_counter.saturating_sub(self.last_graph_topology_turn) >= topo_interval;
        let turn_proj_opt = if refresh_graph_struct {
            let tp = self.context_graph.turn_projection(&active_eval_set);
            self.cached_communities = detect_leiden_communities(&tp);
            self.cached_articulation = if self.ablation.enable_ppr_graph {
                crate::graph::HeterogeneousContextGraph::find_articulation_turns_from_proj(&tp)
            } else {
                HashSet::new()
            };
            self.last_graph_topology_turn = self.turn_counter;
            Some(tp)
        } else {
            None
        };
        let articulation_nodes = &self.cached_articulation;
        let communities = &self.cached_communities;

        // Layer 4b + 4c + 4d: Corpus-scaled BM25 (+ zero-LLM PPMI + char 3-gram + GlossaryGraph synonyms
        // + v0.0.10 Engram O(1) gated multi-token phrase memory!), scoped to `active_eval_set` when WardTree prefilters.
        let mut bm25_scores = if self.ablation.enable_ppmi_subword {
            self.bm25.normalized_scores_hybrid_with_glossary(
                &frontier_query,
                &frontier_set,
                if tree_report.used_tree_prefilter {
                    Some(&active_eval_set)
                } else {
                    None
                },
                glossary_opt,
            )
        } else {
            self.bm25.normalized_scores(&frontier_query)
        };
        if self.ablation.enable_engram_phrase_memory {
            // Query Engram conditional memory strictly on active user + unresolved-error query text
            // (never on 500-line code bodies of recently read files!), rescuing rare surface-variant
            // compound entities (`"Token-Guard-V2"` <-> `"token guard v2"`) with zero peripheral noise!
            let mut engram_query_parts: Vec<String> = Vec::new();
            for &fid in &frontier_ids {
                if let Some(n) = self.ledger.get(fid) {
                    match &n.kind {
                        NodeKind::User { text, .. } => engram_query_parts.push(text.clone()),
                        NodeKind::ToolSpan(ts) if ts.is_error => {
                            if let Some(sig) = &ts.error_signature {
                                engram_query_parts.push(sig.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !engram_query_parts.is_empty() {
                let engram_q = engram_query_parts.join(" ");
                let engram_hits = self
                    .engram_index
                    .query_engram_gated(&engram_q, self.bm25.vocab_size());
                for (nid, escore) in engram_hits {
                    if escore >= 0.45
                        && active_eval_set.contains(&nid)
                        && !frontier_set.contains(&nid)
                    {
                        let entry = bm25_scores.entry(nid).or_insert(0.0);
                        let fused = if *entry < 0.30 {
                            entry.max(0.75 * escore)
                        } else {
                            (*entry + 0.12 * escore).min(1.0)
                        };
                        *entry = fused;
                    }
                }
            }
        }
        // v0.0.10 (DeepSeek DSA): Detached 1-step online KL calibration aligning Stage-1 WardTree
        // subspace head weights directly to Stage-2 exact BM25+PPR relevance!
        if self.ablation.enable_csa2_dsa_hierarchy && tree_report.used_tree_prefilter {
            let mut stage2_teacher: HashMap<NodeId, f64> = HashMap::with_capacity(bm25_scores.len());
            for (&nid, &b) in &bm25_scores {
                let p = ppr_scores.get(&nid).copied().unwrap_or(0.0);
                stage2_teacher.insert(nid, 0.55 * b + 0.45 * p);
            }
            self.ward_tree.calibrate_dsa_weights_kl(&stage2_teacher);
        }

        // Layer 5a + 6e: Resource-Aware OS cache priors (ARC + S3-FIFO + LIRS + ACT-R/TinyLFU)
        // + Durable Static Profile anchors.
        let mut cache_scores = HashMap::with_capacity(ordered_refs.len());
        let mut frequent_anchors = HashSet::new();
        let mut verified_ws_nodes = HashSet::new();
        if self.ablation.enable_arc_s3fifo {
            for n in &ordered_refs {
                let ckey = n
                    .referenced_resources
                    .iter()
                    .next()
                    .cloned()
                    .map(CacheKey::Resource)
                    .unwrap_or(CacheKey::Node(n.id));
                let mut c_score = if self.ablation.enable_phase_actr_memory {
                    self.cache_prior.retention_prior_v9(&ckey)
                } else {
                    self.cache_prior.retention_prior(&ckey)
                };
                let mut is_anchor = self.cache_prior.is_frequent_anchor(&ckey);
                if self.ablation.enable_denning_proactive_ws
                    && self.cache_prior.is_in_verified_working_set(&ckey)
                {
                    let keep_in_ws = !lookahead_demand_paging_active
                        || new_node == Some(n.id)
                        || lookahead_current_live_ids.contains(&n.id)
                        || lookahead_boosted_ids.contains_key(&n.id);
                    if keep_in_ws {
                        is_anchor = true;
                        verified_ws_nodes.insert(n.id);
                        if c_score < 0.92 {
                            c_score = 0.92;
                        }
                    } else {
                        // Under proven MSA2 Markov lookahead demand paging on uncached (`P_buy == 0`) APIs,
                        // non-imminent cyclic siblings can safely rest cold in `MerkleStore` until pre-paged!
                        is_anchor = false;
                        c_score *= 0.25;
                    }
                }
                if let Some(&conf) = lookahead_boosted_ids.get(&n.id) {
                    c_score = (c_score + 0.30 * conf).min(1.0);
                    is_anchor = true;
                    if lookahead_demand_paging_active {
                        verified_ws_nodes.insert(n.id);
                    }
                }
                cache_scores.insert(n.id, c_score);
                if is_anchor {
                    frequent_anchors.insert(n.id);
                }
            }
        }
        if self.ablation.enable_dual_profile {
            for anchor_id in self.profile.durable_anchor_nodes() {
                if active_set.contains(&anchor_id) {
                    frequent_anchors.insert(anchor_id);
                    let entry = cache_scores.entry(anchor_id).or_insert(0.0);
                    if *entry < 0.85 {
                        *entry = 0.85;
                    }
                }
            }
        }

        // Calibrate Ward-Tree orthogonal subspace UCB radii on pruned-bucket faults + keep
        // `cache_prior` synced with `soft_envelope` on non-fault turns as well!
        if !faulted_nodes.is_empty() {
            if self.ablation.enable_utility_credit_and_loop_guards && self.last_sweep_turn > 0 {
                let seg_age =
                    self.turn_counter.saturating_sub(self.last_sweep_turn).min(8) as usize;
                for &(fid, _) in &faulted_nodes {
                    self.controller.record_cross_segment_blame(
                        fid,
                        seg_age,
                        &self.last_signal_ranks,
                    );
                }
            }
            let mut struct_faults = 0usize;
            let mut lex_faults = 0usize;
            for (nid, _) in &faulted_nodes {
                if self.ward_tree.last_pruned_nodes().contains(nid) {
                    if self
                        .ward_tree
                        .node_matches_structural(*nid, &self.last_frontier_query_vec)
                    {
                        struct_faults += 1;
                    } else {
                        lex_faults += 1;
                    }
                }
            }
            if struct_faults > 0 || lex_faults > 0 {
                self.controller.update_subspace_ucb_z(
                    struct_faults,
                    lex_faults,
                    rot_loop,
                    self.ablation.enable_online_control,
                );
            }
        } else if rot_loop {
            self.controller
                .update_subspace_ucb_z(0, 0, true, self.ablation.enable_online_control);
        }
        if self.ablation.enable_denning_proactive_ws && self.ablation.enable_arc_s3fifo {
            if let Some(ws_tokens) = self.cache_prior.proactive_cyclic_working_set_tokens() {
                self.controller.on_denning_working_set(
                    ws_tokens,
                    !self.model.pricing.supports_prefix_cache,
                    self.ablation.enable_online_control,
                );
            }
            self.cache_prior
                .set_capacity(self.controller.soft_envelope());
        }

        // Layer 1 SSA/PDG-Gated Safe CacheBlend Identification (computed before Layer 5b so
        // CacheBlend-capable models can price read-only blendable chunks at their true `r` reuse cost!):
        // A ToolSpan is safely blendable (independent non-prefix KV segment) iff:
        // (1) it is materialized (`Full` or `Crushed`) and read-only (no `Write` effect, not `is_error`),
        // (2) its outcome tokens >= `blend_min_tokens` (avoids tiny-chunk BPE/sink drift),
        // (3) none of its read resources has been mutated by a `Write` effect (true dataflow-decoupled
        //     reference/RAG/doc chunk, never part of an order-sensitive edit/test chain!).
        let mut blendable_nodes: HashSet<NodeId> = HashSet::new();
        let mut blendable_per_pos: Vec<bool> = Vec::with_capacity(ordered_refs.len());
        let min_blend_toks = self.model.pricing.blend_min_tokens.max(128);
        let modified_res = self.ssa.modified_resources();
        let unresolved_err_set = self.ssa.unresolved_error_nodes();
        for node in &ordered_refs {
            let is_blendable = if self.model.pricing.supports_cache_blend
                && self.ablation.enable_chunk_alignment
            {
                match &node.kind {
                    NodeKind::ToolSpan(ts)
                        if ts.is_full()
                            && !ts.is_error
                            && !unresolved_err_set.contains(&node.id)
                            && ts.outcome.token_count() >= min_blend_toks
                            && !ts
                                .effects
                                .iter()
                                .any(|e| matches!(e, ToolEffect::Write { .. }))
                            && !node
                                .referenced_resources
                                .iter()
                                .any(|r| modified_res.contains_key(&r.to_string())) =>
                    {
                        blendable_nodes.insert(node.id);
                        true
                    }
                    _ => false,
                }
            } else {
                false
            };
            blendable_per_pos.push(is_blendable);
        }

        // Layer 5b: Endogenous Goldilocks Submodular Optimizer with O(log |V|) tree prefilter,
        // pricing-derived incumbent switching-cost hysteresis deadband, and CacheBlend r-costing!
        let cache_discount = (1.0
            - self.model.pricing.cache_read_per_mtok / self.model.pricing.prefill_per_mtok.max(1e-9))
        .clamp(0.0, 0.95);
        let denning_h = self.cache_prior.denning_knee_horizon().max(4) as f64;
        let hysteresis_margin = if self.ablation.enable_subspace_cofetch
            && !self.model.pricing.supports_portal_visibility
        {
            (cache_discount / (4.0 * denning_h)).clamp(0.0, 0.04)
        } else {
            0.0
        };
        let incumbent_live = self.last_optimization.as_ref().map(|o| &o.selected_live);
        let (blend_opt, blend_r) = if self.ablation.enable_causal_arc_prior
            && self.model.pricing.supports_cache_blend
            && !blendable_nodes.is_empty()
        {
            (
                Some(&blendable_nodes),
                self.model.pricing.blend_recompute_ratio.clamp(0.05, 1.0),
            )
        } else {
            (None, 1.0)
        };
        let mflashkv_tier_params = if self.ablation.enable_mflashkv_two_tier_sweep
            && self.model.pricing.supports_ssd_kv_tier
            && self.model.pricing.hbm_hot_pool_tokens > 0
        {
            let ratio = (self.model.pricing.c_ssd_cache()
                / self.model.pricing.c_cache().max(1e-12))
            .max(1.0);
            Some((self.model.pricing.hbm_hot_pool_tokens, ratio))
        } else {
            None
        };
        let eff_soft_envelope = if lookahead_demand_paging_active {
            self.controller
                .soft_envelope()
                .min(self.model.effective_window)
        } else {
            self.controller.soft_envelope()
        };
        let opt = solve_goldilocks_context_v11(
            &ordered_refs,
            &pinned_set,
            &killed_set,
            tree_pruned_ref,
            incumbent_live,
            hysteresis_margin,
            blend_opt,
            blend_r,
            if self.ablation.enable_denning_proactive_ws && !verified_ws_nodes.is_empty() {
                Some(&verified_ws_nodes)
            } else {
                None
            },
            mflashkv_tier_params,
            self.ablation.enable_causal_arc_prior,
            self.ablation.enable_fast_kernels,
            self.ablation.enable_deep_cut_lazysweep,
            self.ablation.enable_bocpd_dtaci_adagres,
            self.ablation.enable_csa2_dsa_hierarchy,
            &frontier_texts,
            &ppr_scores,
            &bm25_scores,
            &self.bm25,
            &cache_scores,
            &frequent_anchors,
            &pdg_distances,
            articulation_nodes,
            communities,
            &self.standalone_c_cache,
            self.ingress.median_density(),
            self.controller.signal_weights(),
            self.controller.lambda(),
            self.model.effective_window,
            self.model.usable_window(),
            eff_soft_envelope,
            self.ablation.enable_zstd_info,
            self.ablation.enable_submodular_goldilocks,
        );

        let rot_rent_delta = (opt.attention_penalty_full - opt.attention_penalty_live).max(0.0);
        let current_tokens = self.active_token_count();
        self.last_blendable_nodes = blendable_nodes;

        // Layer 6a: Unified 5-Regime Online Ski-Rental / LazySweep Scheduler
        // (Uncached, Strict Prefix with chunk-boundary bleed, LMCache CacheBlend r-scaled, PORTAL,
        //  + v0.0.9 Deep-Cut + v0.0.10 50:1/DeltaNet/clash + v0.0.11 MFlashKV 2-tier HBM+SSD!).
        let sweep_decision = self.lazysweep.evaluate_v11(
            &ordered_refs,
            &opt.marked_dead,
            &killed_set,
            &self.model.pricing,
            current_tokens,
            self.model.effective_window,
            self.model.usable_window(),
            rot_rent_delta,
            self.ablation.enable_lazysweep,
            self.ablation.enable_chunk_alignment,
            Some(&blendable_per_pos),
            self.ablation.enable_causal_arc_prior,
            self.ablation.enable_deep_cut_lazysweep,
            self.ablation.enable_frontier_adapters_and_thinking,
            self.ablation.enable_mflashkv_two_tier_sweep,
            self.controller.lambda(),
            self.observed_stub_tokens_ema.round() as usize,
        );

        let mut rewrite_audit = None;
        let mut folds_created = 0usize;

        // Layer 6b: Execute certified confluent rewrites ONLY when LazySweep buys (or PORTAL/hard ceiling).
        if sweep_decision.should_sweep {
            if !self.model.pricing.supports_portal_visibility {
                let audit = RewriteEngine::apply_sweep_rewrites_v9(
                    &mut self.ledger,
                    &self.merkle,
                    &self.ingress,
                    sweep_decision.cut_index,
                    &pinned_set,
                    &self.killed_registry,
                    &opt.marked_dead,
                    self.ablation.enable_deep_cut_lazysweep,
                )?;
                if self.ablation.enable_arc_s3fifo {
                    let lineage = self.ledger.active_lineage_ids();
                    if sweep_decision.cut_index < lineage.len() {
                        for &id in &lineage[sweep_decision.cut_index..] {
                            if opt.marked_dead.contains(&id)
                                && !pinned_set.contains(&id)
                                && !killed_set.contains(&id)
                            {
                                let ckey = self
                                    .ledger
                                    .get(id)
                                    .and_then(|n| n.referenced_resources.iter().next().cloned())
                                    .map(CacheKey::Resource)
                                    .unwrap_or(CacheKey::Node(id));
                                self.cache_prior.notify_evicted(&ckey);
                            }
                        }
                    }
                }
                if audit.r_kill_applied + audit.r_stub_applied > 0 {
                    let lineage = self.ledger.active_lineage_ids();
                    if sweep_decision.cut_index < lineage.len() {
                        for &id in &lineage[sweep_decision.cut_index..] {
                            if let Some(n) = self.ledger.get(id) {
                                if let NodeKind::ToolSpan(ts) = &n.kind {
                                    if let crate::types::Outcome::Stub { token_count, .. } =
                                        &ts.outcome
                                    {
                                        self.observed_stub_tokens_ema = 0.85
                                            * self.observed_stub_tokens_ema
                                            + 0.15 * (*token_count as f64);
                                    }
                                }
                            }
                        }
                    }
                }
                rewrite_audit = Some(audit);
                if self.ablation.enable_frontier_adapters_and_thinking {
                    self.prefix_monitor.on_sweep_boundary(self.user_turn_epoch);
                }
            }

            if self.ablation.enable_leiden_fold {
                let comms = self.cached_communities.clone();
                folds_created = self.try_deterministic_folding(
                    &pinned_set,
                    &frontier_ids,
                    turn_proj_opt.as_ref(),
                    &active_set,
                    &comms,
                    phase_shift,
                )?;
            }
        }

        // Guaranteed wire-budget safety guard: if projected wire tokens STILL exceed usable_window
        // (e.g., immediately after /model switch 200K -> 32K, tight window burst, OR physical KV cap on PORTAL),
        // sweep oldest non-pinned materialized spans until strictly inside usable_window (0 crashes!).
        let mut emergency_swept = false;
        {
            let mut cur_raw = self.active_token_count();
            let num_n = self.ledger.active_lineage_ids().len();
            if crate::optimizer::projected_wire_tokens(cur_raw, num_n) > self.model.usable_window() {
                emergency_swept = true;
                let mut emergency_dead = opt.marked_dead.clone();
                // Add oldest non-pinned materialized spans until projected wire tokens fit cleanly.
                let mut cands: Vec<(usize, NodeId)> = self
                    .ledger
                    .active_nodes()
                    .into_iter()
                    .filter(|n| !pinned_set.contains(&n.id) && n.is_full_tool_span())
                    .map(|n| (n.active_token_count(), n.id))
                    .collect();
                cands.reverse();
                while crate::optimizer::projected_wire_tokens(cur_raw, num_n)
                    > self.model.usable_window()
                {
                    let Some((tok, cid)) = cands.pop() else {
                        break;
                    };
                    if emergency_dead.insert(cid) {
                        cur_raw = cur_raw.saturating_sub(tok.saturating_sub(56));
                    }
                }
                let _ = RewriteEngine::apply_sweep_rewrites_v9(
                    &mut self.ledger,
                    &self.merkle,
                    &self.ingress,
                    1,
                    &pinned_set,
                    &self.killed_registry,
                    &emergency_dead,
                    self.ablation.enable_deep_cut_lazysweep,
                )?;
            }
        }

        if self.ablation.enable_dual_profile && (sweep_decision.should_sweep || emergency_swept) {
            // Flush buffered durable Static Profile promotions ONLY on LazySweep boundaries (0 prefix bust!).
            let _ = self.profile.flush_pending_on_sweep();
        }
        // Dangling-alias guard: if any swept node was pointed to by a downstream `StubStatus::LiveAlias`,
        // downgrade the alias pointer cleanly to `StubStatus::Offloaded` so no dangling node# ref is emitted!
        if sweep_decision.should_sweep || emergency_swept {
            self.last_sweep_turn = self.turn_counter;
            self.repair_dangling_live_aliases();
        }
        self.last_turn_swept = sweep_decision.should_sweep
            || emergency_swept
            || semantic_unfolded
            || variance_unfolded
            || prepaged_ws_unfolded;

        // Layer 7: Closed-loop online control update (v0.0.9 adds physical bloat feedback & DtACI!).
        let b_star = opt.endogenous_budget_tokens;
        let post_sweep_physical = self.active_token_count();
        let telemetry = self.controller.update_turn_v9(
            self.turn_counter,
            b_star,
            post_sweep_physical,
            faulted_nodes.len(),
            &faulted_nodes,
            external_refreshes,
            missing_ctx_errors,
            rot_loop,
            self.controller.cumulative_cache_hit_ratio(),
            &self.last_signal_ranks,
            self.ablation.enable_online_control,
            self.ablation.enable_deep_cut_lazysweep,
            self.ablation.enable_bocpd_dtaci_adagres,
        );

        self.last_signal_ranks = opt.per_node_signal_ranks.clone();
        self.last_optimization = Some(opt);
        if self.state_dir.is_some() {
            let _ = self.persist_epistemic_state();
        }

        Ok(TurnStepOutcome {
            node_id: new_node,
            ssa_kills_marked: ssa_kills,
            ssa_page_faults: faulted_nodes.len(),
            external_refreshes,
            phase_shift_detected: phase_shift,
            endogenous_budget_b_star: b_star,
            sweep_decision,
            rewrite_audit,
            folds_created,
            telemetry,
        })
    }

    /// Ensures no `StubStatus::LiveAlias { live_node }` points at a node that has since been
    /// stubbed/evicted during a sweep. Any dangling alias transitions cleanly to `StubStatus::Offloaded`.
    fn repair_dangling_live_aliases(&mut self) {
        let lineage = self.ledger.active_lineage_ids();
        let mut to_fix: Vec<NodeId> = Vec::new();
        for &id in &lineage {
            if let Some(node) = self.ledger.get(id) {
                if let NodeKind::ToolSpan(ts) = &node.kind {
                    if let crate::types::Outcome::Stub {
                        status: crate::types::StubStatus::LiveAlias { live_node },
                        ..
                    } = &ts.outcome
                    {
                        let target_still_live = self
                            .ledger
                            .get(*live_node)
                            .is_some_and(DagNode::is_full_tool_span);
                        if !target_still_live {
                            to_fix.push(id);
                        }
                    }
                }
            }
        }
        for id in to_fix {
            if let Some(node) = self.ledger.get_mut(id) {
                if let NodeKind::ToolSpan(ts) = &mut node.kind {
                    if let crate::types::Outcome::Stub {
                        status,
                        meta,
                        token_count,
                        hash,
                        ..
                    } = &mut ts.outcome
                    {
                        *status = crate::types::StubStatus::Offloaded;
                        meta.preview_head = format!(
                            "Offloaded artifact (prior prefix alias swept). Recover via fetch_artifact(\"{}\").",
                            hash.0
                        );
                        *token_count = self.ingress.estimate_tokens(&meta.preview_head) + 24;
                        node.token_count = ts.total_tokens();
                    }
                }
            }
        }
    }

    fn try_deterministic_folding(
        &mut self,
        pinned_set: &HashSet<NodeId>,
        frontier_ids: &[NodeId],
        turn_proj_opt: Option<&BTreeMap<NodeId, BTreeMap<NodeId, f64>>>,
        active_set: &HashSet<NodeId>,
        communities: &HashMap<NodeId, usize>,
        phase_shift: bool,
    ) -> Result<usize> {
        let mut created = 0usize;
        let unresolved = self.ssa.unresolved_error_nodes();
        let live_reaching = self.ssa.live_reaching_nodes();

        // 1. SESE Verified Sub-Task Dominator Folding (preserves live-out OUT_reach intact!).
        let sese_cands = {
            let ordered = self.ledger.active_nodes();
            find_sese_fold_candidates(&ordered, pinned_set, &unresolved, &live_reaching)
        };
        for cand in sese_cands {
            let region_id = self.next_region_id;
            self.next_region_id += 1;
            let live_delta = self.ssa.modified_resources();
            let (disp, centroid) = if self.ablation.enable_fold_variance {
                let region_nodes: Vec<&DagNode> = cand
                    .interior_nodes
                    .iter()
                    .filter_map(|id| self.ledger.get(*id))
                    .collect();
                self.ward_tree
                    .compute_region_dispersion_and_centroid(&region_nodes, &self.bm25)
            } else {
                (0.0, Vec::new())
            };
            if let Some((fold_node, _reclaimed)) = RewriteEngine::apply_region_fold_with_stats(
                &mut self.ledger,
                &self.merkle,
                &self.ingress,
                region_id,
                &cand.interior_nodes,
                cand.resolved_targets,
                live_delta,
                pinned_set,
                disp,
                centroid,
            )? {
                self.active_folds.push(fold_node);
                self.total_folds += 1;
                created += 1;
            }
        }

        // 2. Leiden Low-Conductance Community Folding (preserves live-out OUT_reach intact!).
        if phase_shift || self.active_token_count() > self.model.effective_window {
            let owned_tp;
            let turn_proj = match turn_proj_opt {
                Some(tp) => tp,
                None => {
                    owned_tp = self.context_graph.turn_projection(active_set);
                    &owned_tp
                }
            };
            let mut protected_frontier: HashSet<NodeId> = frontier_ids.iter().copied().collect();
            protected_frontier.extend(live_reaching.iter().copied());
            let token_sizes: HashMap<NodeId, usize> = self
                .ledger
                .active_nodes()
                .into_iter()
                .map(|n| (n.id, n.active_token_count()))
                .collect();
            let comm_cands = find_leiden_fold_candidates(
                turn_proj,
                communities,
                pinned_set,
                &protected_frontier,
                &token_sizes,
            );
            for cand in comm_cands.into_iter().take(2) {
                let region_id = self.next_region_id;
                self.next_region_id += 1;
                let live_delta = self.ssa.modified_resources();
                let (disp, centroid) = if self.ablation.enable_fold_variance {
                    let region_nodes: Vec<&DagNode> = cand
                        .members
                        .iter()
                        .filter_map(|id| self.ledger.get(*id))
                        .collect();
                    self.ward_tree
                        .compute_region_dispersion_and_centroid(&region_nodes, &self.bm25)
                } else {
                    (0.0, Vec::new())
                };
                if let Some((fold_node, _reclaimed)) = RewriteEngine::apply_region_fold_with_stats(
                    &mut self.ledger,
                    &self.merkle,
                    &self.ingress,
                    region_id,
                    &cand.members,
                    Vec::new(),
                    live_delta,
                    pinned_set,
                    disp,
                    centroid,
                )? {
                    self.active_folds.push(fold_node);
                    self.total_folds += 1;
                    created += 1;
                }
            }
        }
        Ok(created)
    }

    /// Materializes a protocol-verified canonical prompt ready for any target LLM provider.
    pub fn materialize_prompt(&mut self) -> Result<MaterializedPrompt> {
        let ordered = self.ledger.active_nodes();
        RewriteEngine::verify_protocol_invariants(&ordered)?;

        let mut tail_manifest = self.invariants.build_tail_manifest(&ordered, &self.ssa);
        if self.ablation.enable_dred_tms {
            tail_manifest.resolved_lessons.retain(|l| {
                let art_id = format!("lesson:{}@{}", l.target, l.error_signature);
                !self.tms.contains_artifact(&art_id) || self.tms.is_artifact_grounded(&art_id)
            });
        }
        tail_manifest.hoisted_volatile_bindings = self.prefix_aligner.render_hoisted_tail();
        tail_manifest.dox_contracts_block = if self.ablation.enable_contract_lattice {
            self.contract_lattice.render_zone3_block()
        } else {
            None
        };
        if self.ablation.enable_okf_epistemic {
            let mut badges = Vec::new();
            for stale_id in self.bitemporal.stale_nodes_at(self.turn_counter).into_iter().take(4) {
                badges.push(format!("[STALE] Node {stale_id} crossed review_after horizon"));
            }
            for demoted_id in self.trust.unverified_after_edit_nodes().into_iter().take(4) {
                badges.push(format!(
                    "[UNVERIFIED_AFTER_EDIT] Node {demoted_id} edited after prior review (re-verify)"
                ));
            }
            for (old_id, new_id) in self.decisions.superseded_pairs().into_iter().take(4) {
                badges.push(format!("[SUPERSEDED_BY] Decision {old_id} -> {new_id}"));
            }
            tail_manifest.okf_epistemic_badges = badges;
        }
        // v0.0.10 Zone-3 Deterministic Host Backstops, HCA Global Epoch Backbone, Media Anchor & Loop Advisory:
        if self.ablation.enable_markov_twoscale_and_host_backstops {
            tail_manifest.live_subagent_statuses = self.subagents.active_status_summaries();
        }
        if self.ablation.enable_csa2_dsa_hierarchy
            && self.ablation.enable_ward_tree
            && (self.total_folds > 0 || self.ward_tree.closed_blocks_count() >= 10)
        {
            tail_manifest.hca_global_backbone = self.ward_tree.render_hca_global_backbone(6);
        }
        if self.ablation.enable_frontier_adapters_and_thinking {
            if let Some((ref att, _)) = self.active_media_frame {
                tail_manifest.active_media_frame_anchor = Some(format!(
                    "{} {}x{} ref=artifact://{}",
                    att.media_type,
                    att.width,
                    att.height,
                    att.hash.short(),
                ));
            }
        }
        if self.ablation.enable_utility_credit_and_loop_guards {
            tail_manifest.loop_guard_advisory = self.last_loop_report.advisory_message.clone();
        }
        if self.ablation.enable_dual_profile {
            let mut already_rendered: HashSet<String> =
                tail_manifest.active_constraints.iter().cloned().collect();
            if self.ablation.enable_contract_lattice {
                for rule in self.contract_lattice.active_rules() {
                    already_rendered.insert(rule);
                }
            }
            for rk in self.materialized_live_resources() {
                already_rendered.insert(format!("durable_resource:{rk}"));
            }
            tail_manifest.static_profile_block =
                self.profile.render_static_block_dedup(&already_rendered);
            let mut dyn_notes = Vec::new();
            if self.decisions.total_count() > 0 {
                dyn_notes.push(format!(
                    "decisions={}(retracted={})",
                    self.decisions.active_decisions().len(),
                    self.decisions.retracted_count()
                ));
            }
            if self.trust.total_quarantined() > 0 {
                dyn_notes.push(format!("quarantined={}", self.trust.total_quarantined()));
            }
            self.profile.set_dynamic_notes(dyn_notes);
            tail_manifest.dynamic_profile_block = self.profile.render_dynamic_block();
        }
        let activated_tail = self.tool_router.render_activated_tail(&self.fts)?;
        let portal_dead = self
            .last_optimization
            .as_ref()
            .map(|o| o.marked_dead.clone())
            .unwrap_or_default();

        let prompt = ProtocolAdapter::render_with_options(
            &ordered,
            &self.model,
            self.user_turn_epoch,
            &tail_manifest,
            &activated_tail,
            &portal_dead,
            &self.last_blendable_nodes,
            self.ablation.enable_chunk_alignment,
            &self.session_cache_salt,
            self.ingress.bytes_per_token(),
            &mut self.prefix_monitor,
        )?;

        // Cryptographically verify Byte-Faithful Frozen Prefix Invariant across RentAppendOnly turns,
        // reusing the exact SHA-256 message hashes already computed by `ProtocolAdapter` (zero redundant hashing!).
        if self.ablation.enable_prefix_aligner {
            let stable_hashes = self.prefix_monitor.last_stable_hashes();
            self.prefix_aligner
                .verify_frozen_prefix(&stable_hashes, self.last_turn_swept);
        }

        Ok(prompt)
    }

    /// Executes any exposed LATTICE context tool (fetch_artifact, search_session, discover_tools,
    /// branch/rewind, repo_map, subagent spawn/handoff, inspect_context_state).
    pub fn execute_tool(&mut self, call: HarnessToolCall) -> Result<HarnessToolOutput> {
        match call {
            HarnessToolCall::FetchArtifact {
                hash,
                start_line,
                end_line,
            } => {
                if self.ablation.enable_tool_telemetry {
                    self.tool_telemetry.record_artifact_unfold(&hash);
                }
                // If the fetched artifact belongs to a node pruned by the Ward Context Tree,
                // calibrate Layer-7 decoupled `(z_t, z_struct, z_lex)` immediately!
                let hit_pruned_node = self.ledger.active_nodes().into_iter().find_map(|n| {
                    if self.ward_tree.last_pruned_nodes().contains(&n.id)
                        && matches!(&n.kind, NodeKind::ToolSpan(ts) if ts.outcome.hash() == &hash)
                    {
                        Some(n.id)
                    } else {
                        None
                    }
                });
                if let Some(pid) = hit_pruned_node {
                    if self
                        .ward_tree
                        .node_matches_structural(pid, &self.last_frontier_query_vec)
                    {
                        self.controller.update_subspace_ucb_z(
                            1,
                            0,
                            false,
                            self.ablation.enable_online_control,
                        );
                    } else {
                        self.controller.update_subspace_ucb_z(
                            0,
                            1,
                            false,
                            self.ablation.enable_online_control,
                        );
                    }
                }
                let content = match (start_line, end_line) {
                    (Some(s), Some(e)) => self.merkle.get_line_slice(&hash, s, e)?,
                    _ => self.merkle.get(&hash)?,
                };
                Ok(HarnessToolOutput::ArtifactContent { hash, content })
            }
            HarnessToolCall::SearchSession { query, limit } => {
                let effective_q = if self.ablation.enable_glossary_synonyms && !self.glossary.is_empty()
                {
                    self.glossary.expand_query_string(&query, 8)
                } else {
                    query
                };
                let hits = self.fts.search_session(&effective_q, limit)?;
                Ok(HarnessToolOutput::SessionHits(hits))
            }
            HarnessToolCall::DiscoverTools {
                query,
                category,
                limit,
                auto_activate,
            } => {
                let found = self.tool_router.discover(
                    &self.fts,
                    &query,
                    category.as_deref(),
                    limit,
                    auto_activate,
                )?;
                Ok(HarnessToolOutput::DiscoveredCatalog(found))
            }
            HarnessToolCall::InspectContextState => {
                Ok(HarnessToolOutput::ContextDiagnostics(self.diagnostics()))
            }
            HarnessToolCall::PinInvariant { node_id } => {
                self.invariants.pin(node_id);
                Ok(HarnessToolOutput::Ack(format!("pinned {node_id}")))
            }
            HarnessToolCall::UnpinInvariant { node_id } => {
                self.invariants.unpin(node_id);
                if let Some(n) = self.ledger.get_mut(node_id) {
                    n.pinned_override = false;
                }
                Ok(HarnessToolOutput::Ack(format!("unpinned {node_id}")))
            }
            HarnessToolCall::BranchContext {
                branch_name,
                from_node,
            } => {
                self.ledger.create_branch(branch_name.clone(), from_node)?;
                Ok(HarnessToolOutput::Ack(format!(
                    "created branch '{branch_name}'"
                )))
            }
            HarnessToolCall::SwitchBranch { branch_name } => {
                self.ledger.switch_branch(&branch_name)?;
                self.ward_tree.reset();
                if self.ablation.enable_prefill_warmup_and_lookahead {
                    self.lookahead.clear_recent_chain();
                    self.pending_lookahead_resources.clear();
                    if self.ablation.enable_arc_s3fifo {
                        self.warmup_anchors_from_active_lineage();
                    }
                }
                Ok(HarnessToolOutput::Ack(format!(
                    "switched to branch '{branch_name}'"
                )))
            }
            HarnessToolCall::RewindContext { target_node } => {
                self.ledger.rewind(target_node)?;
                self.ttsr.reset_fired();
                self.ward_tree.reset();
                if self.ablation.enable_prefill_warmup_and_lookahead {
                    self.lookahead.clear_recent_chain();
                    self.pending_lookahead_resources.clear();
                }
                Ok(HarnessToolOutput::Ack(format!(
                    "rewound branch '{}' to {target_node}",
                    self.ledger.active_branch()
                )))
            }
            HarnessToolCall::GenerateRepoMap {
                files,
                active_files,
                active_symbols,
                token_budget,
            } => {
                let map = build_repo_map(
                    &files,
                    &active_files,
                    &active_symbols,
                    token_budget,
                    self.ingress.bytes_per_token(),
                );
                Ok(HarnessToolOutput::RepoMap(map))
            }
            HarnessToolCall::SpawnSubagent {
                agent_id,
                parent_depth,
                access_mode,
                goal,
                requested_tools,
                write_paths,
            } => {
                // Build zero-copy shared discovery index from SSA resources -> Merkle hashes.
                let shared_idx: BTreeMap<String, (SsaVersion, ArtifactHash)> = self
                    .ssa
                    .resources()
                    .iter()
                    .map(|(k, st)| (k.to_string(), (st.version, st.content_hash.clone())))
                    .collect();
                let ordered = self.ledger.active_nodes();
                let manifest = self.invariants.build_tail_manifest(&ordered, &self.ssa);
                let inherited_lessons: Vec<String> = manifest
                    .resolved_lessons
                    .iter()
                    .rev()
                    .take(5)
                    .map(|l| format!("[{}] {} => fixed_by({})", l.target, l.error_signature, l.fix_resources.join(",")))
                    .collect();
                let parent_zone0_hash = ordered.iter().find_map(|n| match &n.kind {
                    NodeKind::System(s) => Some(MerkleStore::hash_bytes(s.as_bytes())),
                    _ => None,
                });
                let brief = self.subagents.spawn_with_prefix_envelope(
                    agent_id,
                    parent_depth,
                    access_mode,
                    goal,
                    &requested_tools,
                    &write_paths,
                    shared_idx,
                    manifest.active_constraints,
                    inherited_lessons,
                    parent_zone0_hash,
                    Some(self.session_cache_salt.clone()),
                    self.model.pricing.cache_block_tokens.max(1),
                    None,
                )?;
                Ok(HarnessToolOutput::SubagentBrief(brief))
            }
            HarnessToolCall::CommitSubagentHandoff { handoff } => {
                let aid = handoff.agent_id.clone();
                self.subagents.commit_handoff(handoff)?;
                Ok(HarnessToolOutput::Ack(format!(
                    "committed verified handoff for subagent '{aid}'"
                )))
            }
            HarnessToolCall::RegisterContract {
                scope_path,
                markdown,
            } => {
                let parsed = ScopedContract::parse_dox_markdown(scope_path.clone(), &markdown);
                self.contract_lattice
                    .register_contract(parsed, self.turn_counter);
                Ok(HarnessToolOutput::Ack(format!(
                    "registered DOX contract for scope '{scope_path}'"
                )))
            }
            HarnessToolCall::InspectDoxContracts => {
                let summary = self
                    .contract_lattice
                    .render_zone3_block()
                    .unwrap_or_else(|| "[LATTICE_DOX_CONTRACTS] (none registered)".to_string());
                Ok(HarnessToolOutput::Ack(summary))
            }
            HarnessToolCall::RecordDecision {
                scenario,
                choice,
                rationale,
                premises,
                confidence,
            } => {
                let rec = self.decisions.record_decision(
                    self.turn_counter,
                    self.ledger.head(),
                    scenario,
                    choice,
                    rationale,
                    premises.clone(),
                    confidence,
                );
                if self.ablation.enable_dred_tms {
                    self.tms.register_derived_artifact(
                        rec.id.clone(),
                        rec.node_id,
                        "decision",
                        premises,
                        ValidityPolicy::Dependencies,
                    );
                }
                if self.state_dir.is_some() {
                    let _ = self.persist_epistemic_state();
                }
                Ok(HarnessToolOutput::DecisionRecorded(rec))
            }
            HarnessToolCall::FindPrecedents { query, limit } => {
                let glossary_opt =
                    if self.ablation.enable_glossary_synonyms && !self.glossary.is_empty() {
                        Some(&self.glossary)
                    } else {
                        None
                    };
                let hits = self
                    .decisions
                    .find_precedents_with_glossary(&query, limit, glossary_opt);
                Ok(HarnessToolOutput::Precedents(hits))
            }
            HarnessToolCall::QueryBitemporal { valid_at, known_at } => {
                let slice = self.bitemporal.as_of(valid_at, known_at);
                Ok(HarnessToolOutput::BitemporalSlice(slice))
            }
            HarnessToolCall::ForgetSemantic {
                query,
                reason,
                dry_run,
            } => {
                let receipt = self.forget_semantic(&query, &reason, dry_run)?;
                Ok(HarnessToolOutput::ErasureReceipt(receipt))
            }
            HarnessToolCall::InspectProfile => {
                Ok(HarnessToolOutput::ProfileSnapshot(self.profile.snapshot()))
            }
            HarnessToolCall::RegisterGlossaryLinks { links } => {
                let count = links.len();
                self.register_glossary_links(links);
                if self.state_dir.is_some() {
                    let _ = self.persist_epistemic_state();
                }
                Ok(HarnessToolOutput::Ack(format!(
                    "registered {count} glossary links (total={})",
                    self.glossary.len()
                )))
            }
            HarnessToolCall::ValidateOkfBundle {
                bundle_dir,
                at_date,
            } => {
                let report = validate_okf_bundle(Path::new(&bundle_dir), at_date.as_deref())?;
                Ok(HarnessToolOutput::OkfValidationReport(report))
            }
            HarnessToolCall::IngestOkfBundle {
                bundle_dir,
                at_date,
            } => {
                let report = self.ingest_okf_bundle(Path::new(&bundle_dir), at_date.as_deref())?;
                Ok(HarnessToolOutput::OkfIngestReport(report))
            }
            HarnessToolCall::ExportOkfBundle { output_dir } => {
                let contracts = self.contract_lattice.all_contracts();
                let decisions = self.decisions.all_decisions();
                let lessons = self.ssa.resolved_lessons();
                let report = export_okf_bundle(
                    Path::new(&output_dir),
                    &contracts,
                    &decisions,
                    &self.glossary,
                    lessons,
                )?;
                Ok(HarnessToolOutput::OkfExportReport(report))
            }
            HarnessToolCall::ExplainTokenAttribution => {
                let ordered = self.ledger.active_nodes();
                let pinned = if self.ablation.enable_phase_actr_memory {
                    self.invariants.compute_pinned_set_scoped(
                        &ordered,
                        &self.ssa,
                        self.last_phase_boundary_turn,
                    )
                } else {
                    self.invariants.compute_pinned_set(&ordered, &self.ssa)
                };
                let mut by_category: BTreeMap<String, usize> = BTreeMap::new();
                let mut entries: Vec<NodeAttributionEntry> = Vec::with_capacity(ordered.len());
                let mut total_active = 0usize;
                for n in &ordered {
                    let toks = n.active_token_count();
                    total_active += toks;
                    let (cat, reason_toks) = match &n.kind {
                        NodeKind::System(_) => ("system", 0usize),
                        NodeKind::User {
                            is_pinned_constraint: true,
                            ..
                        } => ("pinned_constraints", 0),
                        NodeKind::User { .. } => ("user_messages", 0),
                        NodeKind::Assistant { reasoning, .. } => (
                            "assistant_messages",
                            reasoning.as_ref().map_or(0, |r| r.token_count),
                        ),
                        NodeKind::Fold(_) => ("folds", 0),
                        NodeKind::ToolSpan(ts) => {
                            let r_toks = ts.reasoning.as_ref().map_or(0, |r| r.token_count);
                            let c = match &ts.outcome {
                                crate::types::Outcome::Stub { .. } => "stubs",
                                crate::types::Outcome::Crushed { .. } => "crushed_spans",
                                crate::types::Outcome::Full { .. } => {
                                    if ts
                                        .effects
                                        .iter()
                                        .any(|e| matches!(e, ToolEffect::Write { .. }))
                                    {
                                        "live_writes"
                                    } else {
                                        "live_reads"
                                    }
                                }
                            };
                            (c, r_toks)
                        }
                    };
                    let non_reason = toks.saturating_sub(reason_toks);
                    *by_category.entry(cat.to_string()).or_insert(0) += non_reason;
                    if reason_toks > 0 {
                        *by_category.entry("reasoning".to_string()).or_insert(0) += reason_toks;
                    }
                    entries.push(NodeAttributionEntry {
                        node_id: n.id,
                        turn_index: n.turn_index,
                        category: cat.to_string(),
                        tokens: toks,
                        is_pinned: pinned.contains(&n.id),
                        is_marked_dead: n.marked_dead,
                        primary_resource: n
                            .referenced_resources
                            .iter()
                            .next()
                            .map(ToString::to_string),
                    });
                }
                if let Some(dox_block) = self.contract_lattice.render_zone3_block() {
                    *by_category.entry("dox_contracts_est".to_string()).or_insert(0) +=
                        self.ingress.estimate_tokens(&dox_block);
                }
                entries.sort_by(|a, b| {
                    b.tokens
                        .cmp(&a.tokens)
                        .then_with(|| a.node_id.cmp(&b.node_id))
                });
                entries.truncate(16);
                let proj_wire = crate::optimizer::projected_wire_tokens(total_active, ordered.len());
                let eff = self.model.effective_window;
                let usable = self.model.usable_window();
                Ok(HarnessToolOutput::TokenAttribution(TokenAttributionReport {
                    total_active_tokens: total_active,
                    projected_wire_tokens: proj_wire,
                    effective_window: eff,
                    usable_window: usable,
                    soft_envelope: self.controller.soft_envelope(),
                    headroom_to_effective: eff as isize - total_active as isize,
                    headroom_to_usable: usable as isize - proj_wire as isize,
                    by_category,
                    top_nodes: entries,
                }))
            }
            HarnessToolCall::ForecastContextBudget => {
                let ordered = self.ledger.active_nodes();
                let current_tokens: usize = ordered.iter().map(|n| n.active_token_count()).sum();
                let proj_wire = crate::optimizer::projected_wire_tokens(current_tokens, ordered.len());
                let turns = self.turn_counter.max(1) as f64;
                let avg_per_turn = (current_tokens as f64 / turns).max(1.0);
                let turns_to_eff = if current_tokens >= self.model.effective_window {
                    Some(0)
                } else {
                    Some(
                        ((self.model.effective_window - current_tokens) as f64 / avg_per_turn)
                            .ceil() as usize,
                    )
                };
                let usable = self.model.usable_window();
                let turns_to_usable = if proj_wire >= usable {
                    Some(0)
                } else {
                    Some(((usable - proj_wire) as f64 / (avg_per_turn * 1.18)).ceil() as usize)
                };
                let dead_set: HashSet<NodeId> = self
                    .last_optimization
                    .as_ref()
                    .map(|o| o.marked_dead.clone())
                    .unwrap_or_default();
                let killed_set: HashSet<NodeId> = self.killed_registry.keys().copied().collect();
                let rot_delta = self
                    .last_optimization
                    .as_ref()
                    .map(|o| (o.attention_penalty_full - o.attention_penalty_live).max(0.0))
                    .unwrap_or(0.0);
                // Dry-run clone of LazySweepScheduler (zero mutation of live scheduler!).
                let mut sim_sweep = self.lazysweep.clone();
                let sim_dec = sim_sweep.evaluate_v9(
                    &ordered,
                    &dead_set,
                    &killed_set,
                    &self.model.pricing,
                    current_tokens,
                    self.model.effective_window,
                    usable,
                    rot_delta,
                    self.ablation.enable_lazysweep,
                    self.ablation.enable_chunk_alignment,
                    None,
                    self.ablation.enable_causal_arc_prior,
                    self.ablation.enable_deep_cut_lazysweep,
                    self.controller.lambda(),
                    self.observed_stub_tokens_ema.round() as usize,
                );
                let est_post = current_tokens.saturating_sub(sim_dec.dead_tokens_reclaimable);
                Ok(HarnessToolOutput::BudgetForecast(BudgetForecastReport {
                    current_tokens,
                    projected_wire_tokens: proj_wire,
                    avg_tokens_per_turn: avg_per_turn,
                    turns_to_effective_window: turns_to_eff,
                    turns_to_usable_ceiling: turns_to_usable,
                    reclaimable_dead_tokens: sim_dec.dead_tokens_reclaimable,
                    accumulated_rent: self.lazysweep.accumulated_rent(),
                    would_sweep_now: sim_dec.should_sweep,
                    next_sweep_cut_index: sim_dec.cut_index,
                    estimated_post_sweep_tokens: est_post,
                }))
            }
            HarnessToolCall::CompactWithFocus {
                focus_query,
                preserve_nodes,
            } => {
                let ordered = self.ledger.active_nodes();
                let tokens_before: usize = ordered.iter().map(|n| n.active_token_count()).sum();
                let mut keep_set = if self.ablation.enable_phase_actr_memory {
                    self.invariants.compute_pinned_set_scoped(
                        &ordered,
                        &self.ssa,
                        self.last_phase_boundary_turn,
                    )
                } else {
                    self.invariants.compute_pinned_set(&ordered, &self.ssa)
                };
                keep_set.extend(preserve_nodes.iter().copied());
                let focus_trimmed = focus_query.trim();
                if !focus_trimmed.is_empty() {
                    let glossary_opt =
                        if self.ablation.enable_glossary_synonyms && !self.glossary.is_empty() {
                            Some(&self.glossary)
                        } else {
                            None
                        };
                    let scores = self.bm25.normalized_scores_hybrid_with_glossary(
                        focus_trimmed,
                        &HashSet::new(),
                        None,
                        glossary_opt,
                    );
                    let mut ranked: Vec<(f64, NodeId)> = scores
                        .into_iter()
                        .filter(|(_, sc)| *sc >= 0.35)
                        .map(|(id, sc)| (sc, id))
                        .collect();
                    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for (_, id) in ranked.into_iter().take(6) {
                        keep_set.insert(id);
                    }
                    // Also keep exact path/symbol mentions in focus_query
                    for n in &ordered {
                        if n.referenced_resources.iter().any(|r| {
                            let s = r.to_string();
                            let p = s.strip_prefix("file:").unwrap_or(&s);
                            p.len() >= 4 && focus_trimmed.contains(p)
                        }) {
                            keep_set.insert(n.id);
                        }
                    }
                }
                let dead_targets: HashSet<NodeId> = ordered
                    .iter()
                    .filter(|n| !keep_set.contains(&n.id) && n.is_full_tool_span())
                    .map(|n| n.id)
                    .collect();
                let audit = RewriteEngine::apply_sweep_rewrites_v9(
                    &mut self.ledger,
                    &self.merkle,
                    &self.ingress,
                    1,
                    &keep_set,
                    &self.killed_registry,
                    &dead_targets,
                    self.ablation.enable_deep_cut_lazysweep,
                )?;
                self.repair_dangling_live_aliases();
                let tokens_after = self.active_token_count();
                let mut preserved_vec: Vec<NodeId> = keep_set.into_iter().collect();
                preserved_vec.sort_unstable();
                Ok(HarnessToolOutput::FocusedCompaction(FocusedCompactionReport {
                    focus_query,
                    preserved_nodes: preserved_vec,
                    stubs_created: audit.r_kill_applied + audit.r_stub_applied,
                    tokens_before,
                    tokens_after,
                    tokens_reclaimed: tokens_before.saturating_sub(tokens_after),
                }))
            }
            HarnessToolCall::ExportHandoffPacket => {
                let ordered = self.ledger.active_nodes();
                let manifest = self.invariants.build_tail_manifest(&ordered, &self.ssa);
                let pinned = self.invariants.compute_pinned_set(&ordered, &self.ssa);
                let mut pinned_nodes: Vec<NodeId> = pinned.into_iter().collect();
                pinned_nodes.sort_unstable();
                let artifact_trail: Vec<ArtifactTrailEntry> = self
                    .ssa
                    .resources()
                    .iter()
                    .map(|(rk, st)| ArtifactTrailEntry {
                        resource: rk.to_string(),
                        ssa_version: st.version,
                        modified_in_session: st.modified_in_session,
                        node_id: st.last_write_node.unwrap_or(st.writer_or_reader_node),
                        content_hash: st.content_hash.clone(),
                    })
                    .collect();
                let active_decisions: Vec<DecisionRecord> = self
                    .decisions
                    .all_decisions()
                    .into_iter()
                    .filter(|d| d.status == crate::features::DecisionStatus::Active)
                    .cloned()
                    .collect();
                let unresolved_errors: Vec<String> = manifest
                    .unresolved_errors
                    .iter()
                    .map(|e| format!("{}[{}]: {}", e.tool_name, e.target, e.error_signature))
                    .collect();
                Ok(HarnessToolOutput::HandoffPacket(HandoffPacket {
                    active_branch: self.ledger.active_branch().to_string(),
                    turn_index: self.turn_counter,
                    active_goal: manifest.active_subtask_goal,
                    pinned_constraints: manifest.active_constraints,
                    artifact_trail,
                    active_decisions,
                    unresolved_errors,
                    resolved_lessons: manifest.resolved_lessons,
                    pinned_nodes,
                }))
            }
            HarnessToolCall::ListSymbols { hash } => {
                let raw = self.merkle.get(&hash)?;
                let grammar = crate::transform::lexer::detect_lexical_grammar(&raw);
                let lines: Vec<&str> = raw.lines().collect();
                let symbols: Vec<SymbolEntry> =
                    crate::transform::lexer::extract_symbol_spans(&raw)
                        .into_iter()
                        .map(|sp| {
                            let sig = lines
                                .get(sp.start_line.saturating_sub(1))
                                .copied()
                                .unwrap_or("")
                                .trim()
                                .to_string();
                            SymbolEntry {
                                name: sp.name,
                                kind: sp.kind,
                                start_line: sp.start_line,
                                end_line: sp.end_line,
                                signature: sig,
                            }
                        })
                        .collect();
                Ok(HarnessToolOutput::SymbolListing(SymbolListingReport {
                    hash,
                    grammar: format!("{grammar:?}"),
                    symbols,
                }))
            }
            HarnessToolCall::ReadSymbol { hash, symbol_name } => {
                let raw = self.merkle.get(&hash)?;
                match crate::transform::lexer::read_symbol_body(&raw, &symbol_name) {
                    Some((span, body)) => Ok(HarnessToolOutput::SymbolBody(SymbolBodyReport {
                        hash,
                        symbol_name: span.name,
                        found: true,
                        start_line: Some(span.start_line),
                        end_line: Some(span.end_line),
                        body: Some(body),
                    })),
                    None => Ok(HarnessToolOutput::SymbolBody(SymbolBodyReport {
                        hash,
                        symbol_name,
                        found: false,
                        start_line: None,
                        end_line: None,
                        body: None,
                    })),
                }
            }
            HarnessToolCall::PinWithLease { node_id, ttl_turns } => {
                let expires = self.turn_counter.saturating_add(ttl_turns.max(1));
                self.invariants.pin_with_lease(node_id, expires);
                Ok(HarnessToolOutput::Ack(format!(
                    "pinned {node_id} with TTL lease expiring at turn {expires}"
                )))
            }
            HarnessToolCall::ListPins => {
                let ordered = self.ledger.active_nodes();
                let manifest = self.invariants.build_tail_manifest(&ordered, &self.ssa);
                let mut inv_pins: Vec<NodeId> = self
                    .invariants
                    .compute_pinned_set(&ordered, &self.ssa)
                    .into_iter()
                    .collect();
                inv_pins.sort_unstable();
                let manual_leases: Vec<PinLeaseEntry> = self
                    .invariants
                    .all_pin_leases()
                    .into_iter()
                    .map(|(node_id, lease)| PinLeaseEntry { node_id, lease })
                    .collect();
                Ok(HarnessToolOutput::PinInventory(PinInventoryReport {
                    current_turn: self.turn_counter,
                    manual_leases,
                    active_invariant_pins: inv_pins,
                    active_constraints: manifest.active_constraints,
                }))
            }
            HarnessToolCall::BrowseContextTree { depth } => {
                let ordered = self.ledger.active_nodes();
                let total_tokens: usize = ordered.iter().map(|n| n.active_token_count()).sum();
                let mut entries: Vec<ContextTreeEntry> = Vec::new();
                // L0: Branch & high-level trajectory summary
                entries.push(ContextTreeEntry {
                    level: 0,
                    label: format!("branch:{}", self.ledger.active_branch()),
                    node_ids: ordered.iter().map(|n| n.id).collect(),
                    total_tokens,
                    summary: format!(
                        "{} active nodes, {} tokens, {} SSA resources, {} active folds",
                        ordered.len(),
                        total_tokens,
                        self.ssa.resources().len(),
                        self.active_folds.len()
                    ),
                });
                if depth >= 1 {
                    // L1: Grouped by primary resource / community
                    let mut groups: BTreeMap<String, (Vec<NodeId>, usize)> = BTreeMap::new();
                    for n in &ordered {
                        let key = n
                            .referenced_resources
                            .iter()
                            .next()
                            .map(ToString::to_string)
                            .unwrap_or_else(|| match &n.kind {
                                NodeKind::System(_) => "zone0:system".to_string(),
                                NodeKind::User { .. } => "dialogue:user".to_string(),
                                NodeKind::Assistant { .. } => "dialogue:assistant".to_string(),
                                NodeKind::Fold(f) => format!("fold:{}", f.region_id),
                                NodeKind::ToolSpan(ts) => format!("tool:{}", ts.tool_name),
                            });
                        let ent = groups.entry(key).or_insert_with(|| (Vec::new(), 0));
                        ent.0.push(n.id);
                        ent.1 += n.active_token_count();
                    }
                    for (label, (nids, toks)) in groups {
                        entries.push(ContextTreeEntry {
                            level: 1,
                            label,
                            summary: format!("{} node(s), {} tokens", nids.len(), toks),
                            node_ids: nids,
                            total_tokens: toks,
                        });
                    }
                }
                if depth >= 2 {
                    // L2: Individual node descriptors
                    for n in &ordered {
                        let preview = n
                            .searchable_text()
                            .lines()
                            .next()
                            .unwrap_or("")
                            .chars()
                            .take(100)
                            .collect::<String>();
                        entries.push(ContextTreeEntry {
                            level: 2,
                            label: format!("node#{}@t{}", n.id.0, n.turn_index),
                            node_ids: vec![n.id],
                            total_tokens: n.active_token_count(),
                            summary: preview,
                        });
                    }
                }
                Ok(HarnessToolOutput::ContextTree(ContextTreeReport {
                    depth,
                    active_branch: self.ledger.active_branch().to_string(),
                    total_nodes: ordered.len(),
                    total_tokens,
                    entries,
                }))
            }
            HarnessToolCall::MergeSubagentBranch { branch_name } => {
                let target_branch = self.ledger.active_branch().to_string();
                if branch_name == target_branch {
                    return Err(crate::error::LatticeError::InvalidDag(
                        "cannot merge active branch into itself".to_string(),
                    ));
                }
                let branches = self.ledger.list_branches();
                let source_head = branches
                    .iter()
                    .find(|(name, _)| name == &branch_name)
                    .map(|(_, h)| *h)
                    .ok_or_else(|| {
                        crate::error::LatticeError::InvalidDag(format!(
                            "source branch '{branch_name}' does not exist"
                        ))
                    })?;
                let target_head = self.ledger.head();
                let lca = match (target_head, source_head) {
                    (Some(a), Some(b)) => self.ledger.lowest_common_ancestor(a, b),
                    _ => None,
                };
                let target_lineage: HashSet<NodeId> =
                    self.ledger.lineage_ids_from(target_head).into_iter().collect();
                let source_lineage = self.ledger.lineage_ids_from(source_head);
                let source_only: Vec<NodeId> = source_lineage
                    .into_iter()
                    .filter(|id| !target_lineage.contains(id))
                    .collect();

                // Collect latest writes/reads per resource on target (post-LCA) vs source (post-LCA).
                let target_post_lca: Vec<NodeId> = self
                    .ledger
                    .lineage_ids_from(target_head)
                    .into_iter()
                    .skip_while(|id| lca.is_some_and(|l| *id != l))
                    .skip(usize::from(lca.is_some()))
                    .collect();
                let mut target_writes: BTreeMap<ResourceKey, (NodeId, ArtifactHash)> =
                    BTreeMap::new();
                for nid in target_post_lca {
                    if let Some(n) = self.ledger.get(nid) {
                        if let NodeKind::ToolSpan(ts) = &n.kind {
                            for eff in &ts.effects {
                                if let ToolEffect::Write { key, content_hash } = eff {
                                    target_writes.insert(key.clone(), (nid, content_hash.clone()));
                                }
                            }
                        }
                    }
                }
                let mut source_writes: BTreeMap<ResourceKey, (NodeId, ArtifactHash)> =
                    BTreeMap::new();
                for &nid in &source_only {
                    if let Some(n) = self.ledger.get(nid) {
                        if let NodeKind::ToolSpan(ts) = &n.kind {
                            for eff in &ts.effects {
                                if let ToolEffect::Write { key, content_hash } = eff {
                                    source_writes.insert(key.clone(), (nid, content_hash.clone()));
                                }
                            }
                        }
                    }
                }

                let merge_anchor = target_head.or(source_head).unwrap_or(NodeId(1));
                let mut phi_merges = Vec::new();
                let mut conflicts = Vec::new();
                for (rk, (src_node, src_hash)) in source_writes {
                    let active_ver = self
                        .ssa
                        .resources()
                        .get(&rk)
                        .map_or(SsaVersion(0), |s| s.version);
                    let incoming_ver = SsaVersion(active_ver.0 + 1);
                    let conflict = target_writes
                        .get(&rk)
                        .is_some_and(|(_, th)| th != &src_hash);
                    if conflict {
                        conflicts.push(format!(
                            "concurrent write conflict on {rk} between '{target_branch}' and '{branch_name}'"
                        ));
                    }
                    let merged_ver = self.ssa.record_phi_merge(
                        rk.clone(),
                        (&target_branch, active_ver),
                        (&branch_name, incoming_ver),
                        src_hash,
                        src_node.max(merge_anchor),
                    );
                    phi_merges.push(PhiMergeEntry {
                        resource: rk.to_string(),
                        active_version: active_ver,
                        incoming_version: incoming_ver,
                        merged_version: merged_ver,
                        conflict_detected: conflict,
                    });
                }

                Ok(HarnessToolOutput::BranchMerge(BranchMergeReport {
                    target_branch,
                    source_branch: branch_name,
                    lca_node: lca,
                    source_only_nodes: source_only.len(),
                    phi_merges,
                    conflicts,
                }))
            }
            HarnessToolCall::EvaluateSubagentSplit {
                access_mode,
                requested_write_paths,
                estimated_trace_tokens,
                estimated_handoff_tokens,
                estimated_brief_tokens,
            } => {
                let decision = self.subagents.evaluate_split_gate(
                    access_mode,
                    &requested_write_paths,
                    estimated_trace_tokens,
                    estimated_handoff_tokens,
                    estimated_brief_tokens,
                    self.active_token_count(),
                    self.model.effective_window,
                    self.controller.cumulative_cache_hit_ratio(),
                );
                Ok(HarnessToolOutput::SubagentSplit(decision))
            }
            HarnessToolCall::TriggerMarkovReset { keep_recent_tail } => {
                let ordered = self.ledger.active_nodes();
                let tokens_before = self.active_token_count();
                let pinned = self.invariants.compute_pinned_set_scoped(
                    &ordered,
                    &self.ssa,
                    self.last_phase_boundary_turn,
                );
                let manifest = self.invariants.build_tail_manifest(&ordered, &self.ssa);
                let goal = manifest
                    .active_subtask_goal
                    .as_deref()
                    .unwrap_or("Active agent objective");
                let grounded_decs: Vec<String> = self
                    .decisions
                    .active_decisions()
                    .iter()
                    .map(|d| format!("{}: {} -> {}", d.id, d.scenario, d.choice))
                    .collect();
                let pending_asks = self.invariants.pending_asks();
                let live_files = self.ssa.read_resources();
                let (capsule, audit) = RewriteEngine::apply_markov_horizon_reset(
                    &mut self.ledger,
                    &self.merkle,
                    &self.ingress,
                    &pinned,
                    &self.killed_registry,
                    keep_recent_tail,
                    goal,
                    &live_files,
                    &grounded_decs,
                    &pending_asks,
                )?;
                self.repair_dangling_live_aliases();
                self.markov_resets += 1;
                self.last_sweep_turn = self.turn_counter;
                if self.ablation.enable_prefill_warmup_and_lookahead {
                    self.lookahead.clear_recent_chain();
                    self.pending_lookahead_resources.clear();
                    if self.ablation.enable_arc_s3fifo {
                        self.warmup_anchors_from_active_lineage();
                    }
                }
                let tokens_after = self.active_token_count();
                Ok(HarnessToolOutput::MarkovReset(MarkovResetReport {
                    state_capsule: capsule,
                    flushed_spans: audit.r_kill_applied + audit.r_stub_applied,
                    tokens_before,
                    tokens_after,
                    tokens_reclaimed: tokens_before.saturating_sub(tokens_after),
                }))
            }
            HarnessToolCall::InspectLoopAndBackstops => {
                let unresolved = self.ssa.unresolved_error_nodes();
                let lca = self.ledger.lowest_clean_ancestor(&unresolved);
                let hp_len = self.ledger.heavy_path_order().len();
                Ok(HarnessToolOutput::LoopAndBackstops(LoopAndBackstopsReport {
                    last_loop_report: self.last_loop_report.clone(),
                    lowest_clean_ancestor: lca,
                    pending_user_asks: self.invariants.pending_asks(),
                    completed_user_asks: self.invariants.completed_asks().to_vec(),
                    active_plan_items: self.invariants.active_plan_items().to_vec(),
                    live_subagents: self.subagents.active_status_summaries(),
                    recommended_clear_thinking: self
                        .prefix_monitor
                        .last_thinking_clear()
                        .map(|d| d.should_clear_thinking),
                    heavy_path_order_len: hp_len,
                }))
            }
            HarnessToolCall::InspectStorageAndPrefetch => {
                let active_toks = self.active_token_count();
                let (hbm_est, ssd_est) = if self.model.pricing.supports_ssd_kv_tier
                    && self.model.pricing.hbm_hot_pool_tokens > 0
                {
                    let h = active_toks.min(self.model.pricing.hbm_hot_pool_tokens);
                    (h, active_toks.saturating_sub(h))
                } else {
                    (active_toks, 0)
                };
                let total_actions = self.lookahead_shields_total + self.lookahead_prefetches_total;
                let hit_rate = if total_actions > 0 {
                    (self.lookahead_hits_total as f64 / total_actions as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                Ok(HarnessToolOutput::StorageAndPrefetch(
                    StorageAndPrefetchReport {
                        warmup_seeds_total: self.warmup_seeds_total,
                        lookahead_edges: self.lookahead.transition_edge_count(),
                        lookahead_observations: self.lookahead.total_observations(),
                        lookahead_shields: self.lookahead_shields_total,
                        lookahead_prefetches: self.lookahead_prefetches_total,
                        lookahead_hits: self.lookahead_hits_total,
                        lookahead_hit_rate: hit_rate,
                        supports_ssd_kv_tier: self.model.pricing.supports_ssd_kv_tier,
                        hbm_hot_pool_tokens: self.model.pricing.hbm_hot_pool_tokens,
                        active_hbm_tokens_est: hbm_est,
                        active_ssd_tokens_est: ssd_est,
                        cache_block_tokens: self.model.pricing.cache_block_tokens,
                        packfile_enabled: self.merkle.packfile_enabled(),
                        packfile_pages_written: self.merkle.packfile_pages_written(),
                        packfile_live_objects: self.merkle.packfile_live_objects(),
                        merkle_objects_total: self.merkle.len(),
                    },
                ))
            }
        }
    }

    /// v0.0.11 (MiniMax MFlashKV PureLRU Prefill Warmup):
    /// Seeds `AdaptiveCachePrior` (`TinyLFU`, `FSRS`, `T1/S3-Small`) from structurally reachable
    /// anchors of `node_id` (mentioned resources + 1-hop PDG/SSA neighbors) without faking `T2`.
    fn warmup_anchors_from_node(&mut self, node_id: NodeId) {
        let mut anchors: Vec<CacheKey> = Vec::new();
        if let Some(node) = self.ledger.get(node_id) {
            for rk in &node.referenced_resources {
                anchors.push(CacheKey::Resource(rk.clone()));
            }
            for &cp in &node.causal_parents {
                if let Some(pn) = self.ledger.get(cp) {
                    for rk in &pn.referenced_resources {
                        anchors.push(CacheKey::Resource(rk.clone()));
                    }
                }
            }
        }
        if !anchors.is_empty() {
            let n = self.cache_prior.warmup_from_anchors(&anchors, 512);
            self.warmup_seeds_total += n as u64;
        }
    }

    /// v0.0.11: Warms `AdaptiveCachePrior` from live SSA resources & recent lineage anchors
    /// immediately after a `TriggerMarkovReset` or `SwitchBranch`.
    fn warmup_anchors_from_active_lineage(&mut self) {
        let mut anchors: Vec<CacheKey> = Vec::new();
        for rk in self.ssa.resources().keys().take(12) {
            anchors.push(CacheKey::Resource(rk.clone()));
        }
        for n in self.ledger.active_nodes().into_iter().rev().take(6) {
            for rk in &n.referenced_resources {
                anchors.push(CacheKey::Resource(rk.clone()));
            }
        }
        if !anchors.is_empty() {
            let n = self.cache_prior.warmup_from_anchors(&anchors, 512);
            self.warmup_seeds_total += n as u64;
        }
    }

    /// Exact O(1) unfold of a stubbed node back into Full payload inside the active DAG.
    pub fn unfold_node(&mut self, node_id: NodeId) -> Result<bool> {
        RewriteEngine::apply_unfold(&mut self.ledger, &mut self.merkle, &self.ingress, node_id)
    }

    pub fn authorize_subagent_tool(&self, agent_id: &str, tool_name: &str) -> Result<()> {
        self.subagents.authorize_tool_call(agent_id, tool_name)
    }

    pub fn active_token_count(&self) -> usize {
        self.ledger
            .active_nodes()
            .into_iter()
            .map(|n| n.active_token_count())
            .sum()
    }

    /// Returns set of resource keys currently materialized in Full (non-stubbed) form in active context.
    pub fn materialized_live_resources(&self) -> HashSet<ResourceKey> {
        let mut out = HashSet::new();
        let portal_dead = self
            .last_optimization
            .as_ref()
            .map(|o| &o.marked_dead);
        for node in self.ledger.active_nodes() {
            if self.model.pricing.supports_portal_visibility
                && portal_dead.is_some_and(|d| d.contains(&node.id))
            {
                continue;
            }
            if let NodeKind::ToolSpan(ts) = &node.kind {
                if ts.is_full() {
                    let mut had_explicit = false;
                    for eff in &ts.effects {
                        if let ToolEffect::Read { key, .. } | ToolEffect::Write { key, .. } = eff {
                            out.insert(key.clone());
                            had_explicit = true;
                        }
                    }
                    if !had_explicit {
                        for r in &node.referenced_resources {
                            out.insert(r.clone());
                        }
                    }
                }
            }
        }
        out
    }

    /// Returns set of pinned constraint texts (including active DOX scoped rules) preserved in context.
    pub fn active_constraints_preserved(&self) -> HashSet<String> {
        let ordered = self.ledger.active_nodes();
        let manifest = self.invariants.build_tail_manifest(&ordered, &self.ssa);
        let mut set: HashSet<String> = manifest.active_constraints.into_iter().collect();
        if self.ablation.enable_contract_lattice {
            for rule in self.contract_lattice.active_rules() {
                set.insert(rule);
            }
        }
        set
    }

    pub fn contract_lattice(&self) -> &ContractLattice {
        &self.contract_lattice
    }

    pub fn contract_lattice_mut(&mut self) -> &mut ContractLattice {
        &mut self.contract_lattice
    }

    pub fn glossary(&self) -> &GlossaryGraph {
        &self.glossary
    }

    pub fn glossary_mut(&mut self) -> &mut GlossaryGraph {
        &mut self.glossary
    }

    /// Registers deterministic `GlossaryGraph` synonym/definition links for zero-LLM NoLiMa bridging.
    pub fn register_glossary_links(&mut self, links: Vec<GlossaryLink>) {
        let _ = self.glossary.register_links(links);
    }

    /// Records a new OKF v0.3 authorship/edit stamp on `node_id` (auto-demotes prior reviews when newer!).
    pub fn record_node_edit_generation(
        &mut self,
        node_id: NodeId,
        stamp: ActorStamp,
    ) -> OkfTrustTier {
        self.trust.record_generation(node_id, stamp)
    }

    /// Records an OKF v0.3 `human:*` / `process:*` verification stamp on `node_id`.
    pub fn record_node_verification(
        &mut self,
        node_id: NodeId,
        stamp: ActorStamp,
    ) -> OkfTrustTier {
        self.trust.record_verification(node_id, stamp)
    }

    /// Links `old_id -> new_id` via OKF v0.3 `superseded_by` so precedent searches forward cleanly.
    pub fn supersede_decision(&mut self, old_id: &str, new_id: &str) -> bool {
        self.decisions.supersede_decision(old_id, new_id)
    }

    /// Verifies a runtime `AttestationReceipt` against a registered contract's `AttestedCheck`.
    pub fn verify_contract_receipt(&mut self, receipt: &AttestationReceipt) -> AttestationVerdict {
        self.contract_lattice.verify_attested_receipt(receipt)
    }

    /// Validates and ingests a local OKF v0.3 knowledge bundle directory into LATTICE's
    /// MerkleStore, FTS5, BM25, ContractLattice, GlossaryGraph, TrustLattice, and DRed TMS.
    pub fn ingest_okf_bundle(
        &mut self,
        bundle_dir: &Path,
        at_date: Option<&str>,
    ) -> Result<OkfIngestReport> {
        let (docs, validation) = parse_okf_bundle(bundle_dir, at_date)?;
        let mut concepts_loaded = 0usize;
        let mut contracts_registered = 0usize;
        let mut footnote_premises_linked = 0usize;
        let mut glossary_links_added = 0usize;

        for doc in docs {
            if !doc.glossary_links.is_empty() {
                glossary_links_added += doc.glossary_links.len();
                let _ = self.glossary.register_links(doc.glossary_links.clone());
            }

            if doc.frontmatter.doc_type.eq_ignore_ascii_case("contract") {
                let scope = doc
                    .frontmatter
                    .resource
                    .clone()
                    .unwrap_or_else(|| doc.rel_path.clone());
                let mut raw_md = String::from("---\n");
                raw_md.push_str(&format!("type: {}\n", doc.frontmatter.doc_type));
                if let Some(st) = &doc.frontmatter.status {
                    raw_md.push_str(&format!("status: {st}\n"));
                }
                if let Some(sup) = &doc.frontmatter.superseded_by {
                    raw_md.push_str(&format!("superseded_by: {sup}\n"));
                }
                if let Some(sa) = &doc.frontmatter.stale_after {
                    raw_md.push_str(&format!("stale_after: {sa}\n"));
                }
                for (xk, xv) in &doc.frontmatter.extensions_x {
                    raw_md.push_str(&format!("{xk}: {xv}\n"));
                }
                raw_md.push_str("---\n");
                raw_md.push_str(&doc.body);
                let parsed = ScopedContract::parse_dox_markdown(scope, &raw_md);
                self.contract_lattice
                    .register_contract(parsed, self.turn_counter);
                contracts_registered += 1;
                continue;
            }

            // Index concept/index/log/decision documents into MerkleStore + FTS5 + BM25 + Trust/TMS.
            let combined = format!(
                "{}\n{}",
                doc.frontmatter.title.as_deref().unwrap_or(&doc.rel_path),
                doc.body
            );
            let hash = self.merkle.put(&combined)?;
            self.turn_counter += 1;
            let turn_idx = self.turn_counter;
            let idx_node = NodeId(turn_idx + 2_000_000);
            let sym_str = doc.frontmatter.tags.join(" ");
            self.fts.index_node(
                idx_node,
                turn_idx,
                &format!("okf:{}", doc.frontmatter.doc_type),
                Some(&hash),
                &sym_str,
                &combined,
            )?;
            self.bm25.index_document(idx_node, &combined);
            let _ = self.trust.classify_and_register(
                idx_node,
                "okf_ingest",
                &combined,
                turn_idx,
                Some(ResourceKey::file(doc.rel_path.clone())),
                Some(hash),
                false,
                self.ablation.enable_trust_lattice,
            );
            if let Some(gen) = doc.frontmatter.generated.clone() {
                let mut stamped = gen;
                stamped.at_turn = turn_idx;
                self.trust.record_generation(idx_node, stamped);
            }
            for ver in &doc.frontmatter.verified {
                let mut stamped = ver.clone();
                // Preserve relative ordering against generated ISO timestamps when available.
                let iso_after = match (
                    doc.frontmatter
                        .generated
                        .as_ref()
                        .and_then(|g| g.at_iso.as_deref()),
                    ver.at_iso.as_deref(),
                ) {
                    (Some(g), Some(v)) => v >= g,
                    _ => true,
                };
                stamped.at_turn = if iso_after {
                    turn_idx
                } else {
                    turn_idx.saturating_sub(1)
                };
                self.trust.record_verification(idx_node, stamped);
            }
            if !doc.frontmatter.sources.is_empty() {
                self.trust
                    .attach_sources(idx_node, doc.frontmatter.sources.clone());
            }
            if self.ablation.enable_dred_tms {
                self.tms.register_base_fact(idx_node);
                if !doc.footnote_ids.is_empty() {
                    let mut premises = BTreeSet::new();
                    premises.insert(idx_node);
                    for fid in &doc.footnote_ids {
                        let art_id = format!("okf_fn:{}:{fid}", doc.rel_path);
                        self.tms.register_derived_artifact(
                            art_id,
                            Some(idx_node),
                            "okf_footnote",
                            premises.clone(),
                            ValidityPolicy::Dependencies,
                        );
                        footnote_premises_linked += 1;
                    }
                }
            }
            concepts_loaded += 1;
        }

        if self.state_dir.is_some() {
            let _ = self.persist_epistemic_state();
        }

        Ok(OkfIngestReport {
            concepts_loaded,
            contracts_registered,
            footnote_premises_linked,
            glossary_links_added,
            skipped_untyped: validation.skipped_untyped,
            validation,
        })
    }

    pub fn tool_telemetry(&self) -> &ToolTelemetryMatrix {
        &self.tool_telemetry
    }

    pub fn tms(&self) -> &TruthMaintenanceGraph {
        &self.tms
    }

    pub fn tms_mut(&mut self) -> &mut TruthMaintenanceGraph {
        &mut self.tms
    }

    pub fn bitemporal(&self) -> &BitemporalIndex {
        &self.bitemporal
    }

    pub fn trust_lattice(&self) -> &TrustLattice {
        &self.trust
    }

    pub fn trust_lattice_mut(&mut self) -> &mut TrustLattice {
        &mut self.trust
    }

    pub fn profile(&self) -> &DualTimescaleProfile {
        &self.profile
    }

    pub fn decisions(&self) -> &DecisionLedger {
        &self.decisions
    }

    pub fn decisions_mut(&mut self) -> &mut DecisionLedger {
        &mut self.decisions
    }

    pub fn context_graph(&self) -> &HeterogeneousContextGraph {
        &self.context_graph
    }

    pub fn ward_tree(&self) -> &ClosedBlockWardTree {
        &self.ward_tree
    }

    /// Pins a node with a turn-bounded `TTLLock`-inspired lease (automatically reclaimed at `expires_at_turn`).
    pub fn pin_with_lease(&mut self, node_id: NodeId, expires_at_turn: u64) {
        self.invariants.pin_with_lease(node_id, expires_at_turn);
    }

    /// Exposes the parent's `SubagentCoordinator` for lease-bounded spawning & reclamation.
    pub fn subagents_mut(&mut self) -> &mut SubagentCoordinator {
        &mut self.subagents
    }

    pub fn erasure_receipts(&self) -> &[ErasureReceipt] {
        &self.erasure_receipts
    }

    /// Retracts a killed/expired/erased node across Bitemporal, DRed TMS, DecisionLedger, and Static Profile.
    fn retract_killed_node_dependents(&mut self, kid: NodeId) {
        if self.ablation.enable_dred_tms {
            self.bitemporal.close_validity(kid, self.turn_counter);
            let (_, retracted_arts) = self.tms.retract_base_fact(kid);
            for aid in retracted_arts {
                if aid.starts_with("dec_") {
                    self.decisions.mark_retracted(&aid);
                }
            }
        }
        if self.ablation.enable_dual_profile {
            self.profile.retract_by_node(kid);
        }
    }

    /// Records durable ARC-T2 non-killed resource anchors surviving across a JSD phase shift.
    fn record_profile_phase_survivals(&mut self) {
        let mut survivors = Vec::new();
        for n in self.ledger.active_nodes() {
            if self.killed_registry.contains_key(&n.id) || !n.is_full_tool_span() {
                continue;
            }
            let tier = self.trust.tier_of(n.id);
            if tier < TrustTier::Corroborated {
                continue;
            }
            if let Some(rk) = n.referenced_resources.iter().next() {
                let ckey = CacheKey::Resource(rk.clone());
                if self.cache_prior.is_frequent_anchor(&ckey) {
                    survivors.push((
                        rk.to_string(),
                        format!("durable_resource:{rk}"),
                        Some(n.id),
                        tier,
                    ));
                }
            }
        }
        self.profile.on_phase_shift(&survivors);
    }

    /// Layer 0f Cryptographic Cross-Layer Semantic Erasure (`ErasureCoordinator`).
    /// Matches non-system trajectory nodes by exact substring, FTS5 BM25, or hybrid PPMI/3-gram,
    /// previews cleanly when `dry_run == true`, or atomically scrubs across DAG, MerkleStore,
    /// FTS5, BM25/PPMI, HeterogeneousContextGraph, DRed TMS, Bitemporal, TrustLattice, and
    /// DualTimescaleProfile when `dry_run == false`, emitting a verifiable SHA-256 `ErasureReceipt`.
    pub fn forget_semantic(
        &mut self,
        query: &str,
        reason: &str,
        dry_run: bool,
    ) -> Result<ErasureReceipt> {
        let q_lower = query.trim().to_ascii_lowercase();
        let mut matched: BTreeSet<NodeId> = BTreeSet::new();
        let mut standalone_hashes: BTreeSet<ArtifactHash> = BTreeSet::new();
        let mut standalone_fts_ids: BTreeSet<NodeId> = BTreeSet::new();

        if !q_lower.is_empty() {
            // 1. Exact substring match across ALL DAG nodes (active + inactive branches, incl. tool
            //    `canonical_args_json`) AND standalone Merkle blobs (MCP/Proxy) so zero secret/PII
            //    residue can ever survive on an inactive branch or inside tool arguments!
            for n in self.ledger.all_nodes() {
                if matches!(n.kind, NodeKind::System(_)) {
                    continue;
                }
                let args_hit = match &n.kind {
                    NodeKind::ToolSpan(ts) => {
                        ts.canonical_args_json.to_ascii_lowercase().contains(&q_lower)
                    }
                    _ => false,
                };
                if args_hit || n.searchable_text().to_ascii_lowercase().contains(&q_lower) {
                    matched.insert(n.id);
                }
            }
            for h in self.merkle.find_hashes_matching(&q_lower) {
                standalone_hashes.insert(h);
            }
            if let Ok(hits) = self.fts.search_session(query, 32) {
                for h in hits {
                    if let Some(n) = self.ledger.get(h.node_id) {
                        if !matches!(n.kind, NodeKind::System(_)) {
                            matched.insert(h.node_id);
                        }
                    } else {
                        // Standalone FTS5 entry (e.g. from `compress_payload` via MCP or HTTP Proxy)
                        standalone_fts_ids.insert(h.node_id);
                        if let Some(ah) = h.artifact_hash {
                            standalone_hashes.insert(ah);
                        }
                    }
                }
            }
            // 2. Hybrid zero-LLM BM25 + PPMI + Char-3gram semantic match.
            let hybrid = self.bm25.normalized_scores_hybrid(query);
            for (nid, score) in hybrid {
                if score >= 0.45 {
                    if let Some(n) = self.ledger.get(nid) {
                        if !matches!(n.kind, NodeKind::System(_)) {
                            matched.insert(nid);
                        }
                    }
                }
            }
        }

        self.erasure_seq += 1;
        let seq = self.erasure_seq;
        let matched_vec: Vec<NodeId> = matched.iter().copied().collect();

        if dry_run {
            let mut preview_arts: Vec<ArtifactHash> = standalone_hashes.into_iter().collect();
            for &nid in &matched_vec {
                if let Some(n) = self.ledger.get(nid) {
                    if let NodeKind::ToolSpan(ts) = &n.kind {
                        preview_arts.push(ts.outcome.hash().clone());
                    }
                }
            }
            let receipt = ErasureReceipt::build(
                seq,
                true,
                query.to_string(),
                reason.to_string(),
                matched_vec,
                preview_arts,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                false,
            );
            return Ok(receipt);
        }

        let mut erased_artifacts: Vec<ArtifactHash> = Vec::new();
        let mut retracted_deps: Vec<NodeId> = Vec::new();
        let mut retracted_arts: Vec<String> = Vec::new();
        let receipt_tag = format!("erasure_{seq:04}");

        // First scrub standalone MCP/Proxy Merkle blobs & FTS5 rows not attached to DAG nodes.
        for h in standalone_hashes {
            if self.merkle.purge(&h)? {
                erased_artifacts.push(h);
            }
        }
        for fid in standalone_fts_ids {
            self.fts.delete_node(fid)?;
        }

        for &nid in &matched_vec {
            let mut hashes_to_purge: Vec<ArtifactHash> = Vec::new();
            if let Some(node) = self.ledger.get_mut(nid) {
                match &mut node.kind {
                    NodeKind::User {
                        text, constraints, ..
                    } => {
                        hashes_to_purge.push(MerkleStore::hash_bytes(text.as_bytes()));
                        *text = format!("[LATTICE_ERASED receipt={receipt_tag} reason={reason}]");
                        constraints.clear();
                    }
                    NodeKind::Assistant { text, .. } => {
                        hashes_to_purge.push(MerkleStore::hash_bytes(text.as_bytes()));
                        *text = format!("[LATTICE_ERASED receipt={receipt_tag} reason={reason}]");
                    }
                    NodeKind::ToolSpan(ts) => {
                        hashes_to_purge.push(ts.outcome.hash().clone());
                        hashes_to_purge.push(ts.args_hash.clone());
                        let erased_body =
                            format!("[LATTICE_ERASED receipt={receipt_tag} reason={reason}]");
                        let erased_args = format!(
                            "{{\"_erased\":\"{receipt_tag}\",\"reason\":\"{reason}\"}}"
                        );
                        let toks = self.ingress.estimate_tokens(&erased_body);
                        ts.args_hash = MerkleStore::hash_bytes(erased_args.as_bytes());
                        ts.args_token_count = self.ingress.estimate_tokens(&erased_args);
                        ts.canonical_args_json = erased_args;
                        ts.outcome = crate::types::Outcome::Full {
                            hash: MerkleStore::hash_bytes(erased_body.as_bytes()),
                            body: erased_body,
                            ssa_version: ts.outcome.ssa_version(),
                            raw_bytes: 0,
                            token_count: toks,
                        };
                        node.token_count = ts.total_tokens();
                    }
                    NodeKind::Fold(f) => {
                        for h in &f.merkle_refs {
                            hashes_to_purge.push(h.clone());
                        }
                        f.summary_line =
                            format!("[LATTICE_ERASED receipt={receipt_tag} reason={reason}]");
                        f.merkle_refs.clear();
                    }
                    NodeKind::System(_) => {}
                }
                node.extracted_symbols.clear();
                node.marked_dead = true;
            }

            // Purge raw bytes from MerkleStore, FTS5, BM25/PPMI, Graph, Trust, Bitemporal, Profile & DRed TMS!
            for h in hashes_to_purge {
                if self.merkle.purge(&h)? {
                    erased_artifacts.push(h);
                }
            }
            self.fts.delete_node(nid)?;
            self.bm25.remove_document(nid);
            self.context_graph.remove_turn_node(nid);
            self.trust.remove_node(nid);
            self.bitemporal.close_validity(nid, self.turn_counter);
            self.profile.retract_by_node(nid);
            let (rd, ra) = self.tms.retract_base_fact(nid);
            for aid in &ra {
                if aid.starts_with("dec_") {
                    self.decisions.mark_retracted(aid);
                }
            }
            retracted_deps.extend(rd);
            retracted_arts.extend(ra);
        }
        let matched_set: HashSet<NodeId> = matched.iter().copied().collect();
        self.ward_tree.purge_nodes(&matched_set);
        for &nid in &matched_set {
            self.engram_index.purge_node(nid);
            self.engram_boilerplate.invalidate_node(nid);
        }
        let redacted_decs =
            self.decisions
                .redact_matching_decisions(&q_lower, &matched_set, &receipt_tag, reason);
        for did in redacted_decs {
            if !retracted_arts.contains(&did) {
                retracted_arts.push(did);
            }
        }
        // Scrub any active folds referencing erased nodes or containing the erased substring.
        self.active_folds.retain(|f| {
            let refs_erased = f.folded_nodes.iter().any(|n| matched_set.contains(n));
            let text_hit = !q_lower.is_empty()
                && f.summary_line.to_ascii_lowercase().contains(&q_lower);
            !refs_erased && !text_hit
        });
        let _ = self.glossary.remove_matching(&q_lower);

        // Verify zero verbatim residue across MerkleStore, FTS5, and active DAG!
        let merkle_clean = erased_artifacts.iter().all(|h| !self.merkle.contains(h))
            && (q_lower.is_empty() || self.merkle.find_hashes_matching(&q_lower).is_empty());
        let fts_clean = q_lower.is_empty()
            || self
                .fts
                .search_session(query, 4)
                .map(|hits| {
                    hits.iter()
                        .all(|h| !matched.contains(&h.node_id))
                })
                .unwrap_or(true);
        let dag_clean = q_lower.is_empty()
            || matched_vec.iter().all(|nid| {
                self.ledger
                    .get(*nid)
                    .is_none_or(|n| !n.searchable_text().to_ascii_lowercase().contains(&q_lower))
            });
        let zero_residue = merkle_clean && fts_clean && dag_clean;

        let layers = vec![
            "DagLedger".to_string(),
            "MerkleStore".to_string(),
            "SqliteFts5".to_string(),
            "CorpusBm25Ppmi".to_string(),
            "ContextGraph".to_string(),
            "DredTms".to_string(),
            "BitemporalIndex".to_string(),
            "TrustLattice".to_string(),
            "DualProfile".to_string(),
            "GlossaryGraph".to_string(),
            "WardContextTree".to_string(),
        ];

        let receipt = ErasureReceipt::build(
            seq,
            false,
            query.to_string(),
            reason.to_string(),
            matched_vec,
            erased_artifacts,
            retracted_deps,
            retracted_arts,
            layers,
            zero_residue,
        );
        self.erasure_receipts.push(receipt.clone());
        self.last_turn_swept = true;
        // Rewrite JSONL WAL + epistemic snapshot atomically so erased data never resurrects on restart!
        self.ledger.rewrite_wal_atomic()?;
        self.persist_epistemic_state()?;
        Ok(receipt)
    }

    pub fn prefix_aligner_mut(&mut self) -> &mut PrefixCacheAligner {
        &mut self.prefix_aligner
    }

    pub fn bytes_per_token(&self) -> f64 {
        self.ingress.bytes_per_token()
    }

    /// Losslessly archives a raw payload into `MerkleStore` (used by `LatticeProxy` quarantine forensics).
    pub fn archive_raw_payload(&mut self, raw: &str) -> Result<ArtifactHash> {
        self.merkle.put(raw)
    }

    /// Direct live-zone compression entrypoint used by `lattice mcp` and `lattice proxy`.
    /// Archives exact lossless raw bytes into `MerkleStore` + FTS5 first, then applies
    /// LATTICE's fail-open structural `ContentRouter` with live Bayesian TOIN fidelity priors.
    pub fn compress_payload(
        &mut self,
        tool_name: &str,
        raw_output: &str,
        query_hint: Option<&str>,
        is_direct_resource_read: bool,
    ) -> Result<CompressedPayloadReport> {
        let sanitized = IngressGate::sanitize_utf8(raw_output);
        let hash = self.merkle.put(&sanitized)?;
        let original_tokens = self.ingress.estimate_tokens(&sanitized);
        let detected_kind = crate::transform::classify_content(tool_name, &sanitized);

        // Index full raw text into FTS5 so cold search can always recover exact tokens.
        self.turn_counter += 1;
        let idx_node = NodeId(self.turn_counter + 1_000_000);
        let ex = self.symbol_extractor.extract(&sanitized);
        let sym_str = ex
            .definitions
            .iter()
            .map(|(s, _)| s.as_str())
            .chain(ex.references.iter().map(String::as_str))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = self
            .fts
            .index_node(idx_node, self.turn_counter, tool_name, Some(&hash), &sym_str, &sanitized);

        let mut query_terms = self.latest_user_query_terms.clone();
        if let Some(q) = query_hint {
            query_terms.extend(crate::transform::extract_query_terms(q));
        }
        let active_symbols: HashSet<String> = self
            .ledger
            .active_nodes()
            .into_iter()
            .rev()
            .take(4)
            .flat_map(|n| n.extracted_symbols.iter().cloned())
            .collect();
        let (fidelity_multiplier, forward_ref_keys) = if self.ablation.enable_tool_telemetry {
            (
                self.tool_telemetry
                    .fidelity_multiplier(tool_name, detected_kind),
                self.tool_telemetry
                    .forward_ref_keys(tool_name, detected_kind),
            )
        } else {
            (1.0, HashMap::new())
        };

        let target_tokens = (self.model.effective_window / 16).max(256);
        let ctx = crate::transform::CrushContext {
            hash: &hash,
            tool_name,
            query_terms: &query_terms,
            active_symbols: &active_symbols,
            forward_ref_keys: &forward_ref_keys,
            bytes_per_token: self.ingress.bytes_per_token(),
            target_tokens,
            fidelity_multiplier,
            is_direct_resource_read,
            density_rho: if self.ablation.enable_density_log_budget {
                Some(intrinsic_density(sanitized.as_bytes()))
            } else {
                None
            },
        };

        if self.ablation.enable_structural_crushing {
            if let Some(crushed) = crate::transform::route_and_crush(&sanitized, &ctx) {
                let saved = original_tokens.saturating_sub(crushed.crushed_tokens);
                if self.ablation.enable_tool_telemetry {
                    self.tool_telemetry.record_crush(
                        tool_name,
                        crushed.kind,
                        hash.clone(),
                        original_tokens,
                        crushed.crushed_tokens,
                    );
                }
                return Ok(CompressedPayloadReport {
                    artifact_hash: hash,
                    content_kind: crushed.kind,
                    was_crushed: true,
                    lossless: crushed.lossless,
                    original_tokens,
                    output_tokens: crushed.crushed_tokens,
                    tokens_saved: saved,
                    preserved_signals: crushed.preserved_signals,
                    output_text: crushed.body,
                });
            }
        }

        Ok(CompressedPayloadReport {
            artifact_hash: hash,
            content_kind: detected_kind,
            was_crushed: false,
            lossless: true,
            original_tokens,
            output_tokens: original_tokens,
            tokens_saved: 0,
            preserved_signals: 0,
            output_text: sanitized,
        })
    }

    /// Returns full live diagnostics snapshot.
    pub fn diagnostics(&self) -> ContextStateSnapshot {
        let w = self.controller.signal_weights();
        ContextStateSnapshot {
            active_branch: self.ledger.active_branch().to_string(),
            total_dag_nodes: self.ledger.len(),
            active_lineage_nodes: self.ledger.active_lineage_ids().len(),
            full_tool_spans: self.ledger.full_span_count(),
            crushed_tool_spans: self.ledger.crushed_span_count(),
            tokens_saved_by_crushing: self.tool_telemetry.total_tokens_saved_by_crushing(),
            merkle_objects: self.merkle.len(),
            merkle_dedup_hits: self.merkle.dedup_hits(),
            active_tokens: self.active_token_count(),
            endogenous_budget_b_star: self
                .last_optimization
                .as_ref()
                .map_or(self.active_token_count(), |o| o.endogenous_budget_tokens),
            effective_window: self.model.effective_window,
            usable_window: self.model.usable_window(),
            soft_envelope: self.controller.soft_envelope(),
            lambda_t: self.controller.lambda(),
            arc_recency_ratio_p: self.cache_prior.arc_recency_ratio(),
            denning_knee_delta: self.cache_prior.denning_knee_horizon(),
            exp3_weights: [w.ppr, w.bm25, w.ncd, w.cache_prior, w.pdg_causal],
            total_sweeps: self.lazysweep.total_sweeps(),
            total_folds: self.total_folds,
            total_ssa_kills: self.total_ssa_kills,
            total_ssa_page_faults: self.total_ssa_page_faults,
            total_external_refreshes: self.total_external_refreshes,
            cumulative_kv_hit_ratio: self.controller.cumulative_cache_hit_ratio(),
            zone0_prefix_busts: self.prefix_monitor.zone0_bust_count(),
            volatile_prefix_hoists: self.prefix_aligner.total_hoisted_events(),
            frozen_prefix_violations: self.prefix_aligner.frozen_prefix_violations(),
            active_dox_scopes: self.contract_lattice.active_scope_count(),
            dirty_dox_contracts: self.contract_lattice.dirty_contracts().len(),
            resolved_failure_lessons: self.ssa.resolved_lessons().len(),
            calibrated_bytes_per_token: self.controller.calibrated_bytes_per_token(),
            tms_retractions: self.tms.total_retractions(),
            quarantined_nodes: self.trust.total_quarantined(),
            conflicts_resolved: self.trust.total_conflicts_resolved(),
            static_profile_entries: self.profile.static_entry_count(),
            active_decisions: self.decisions.active_decisions().len(),
            erasure_receipts: self.erasure_receipts.len(),
            temporal_conflicts: self.bitemporal.total_temporal_conflicts(),
            chunk_boundary_bleed_tokens: self.prefix_monitor.cumulative_chunk_bleed_tokens(),
            ward_tree_closed_blocks: self.ward_tree.closed_blocks_count(),
            ward_tree_buckets_scored: self.ward_tree.last_report().buckets_scored,
            ward_tree_beam_width: self.ward_tree.last_report().effective_beam_width,
            ucb_spread_z: self.controller.ucb_spread_z(),
            fold_variance_unfolds: self.fold_variance_unfolds,
            active_pin_leases: self.invariants.active_pin_leases(),
            ward_tree_b4_buckets: self.ward_tree.quant_tier_stats().0,
            ward_tree_b2_buckets: self.ward_tree.quant_tier_stats().1,
            ward_tree_quant_bytes: self.ward_tree.quant_tier_stats().2,
            ward_tree_bitplane_skips: self.ward_tree.last_report().bitplane_skipped_buckets,
            ward_tree_cofetched_buckets: self.ward_tree.last_report().cofetched_boundary_buckets,
            glossary_links: self.glossary.len(),
            stale_nodes_count: self.bitemporal.stale_nodes_at(self.turn_counter).len(),
            unverified_after_edit_count: self.trust.unverified_after_edit_nodes().len(),
            engram_phrase_hits: self.engram_index.total_gated_hits(),
            engram_boilerplate_bytes_saved: self.engram_boilerplate.total_bytes_saved,
            csa2_reuse_hits: self.ward_tree.csa2_reuse_hits(),
            dsa_kl_updates: self.ward_tree.dsa_kl_updates(),
            markov_resets: self.markov_resets,
            loop_cycles_caught: self.loop_guard.total_cycles_caught,
            pending_user_asks_count: self.invariants.pending_asks().len(),
            tito_frozen_turns: self.prefix_monitor.tito_frozen_count(),
            warmup_seeds: self.warmup_seeds_total,
            lookahead_prefetches: self.lookahead_prefetches_total,
            lookahead_hits: self.lookahead_hits_total,
            packfile_pages_written: self.merkle.packfile_pages_written(),
        }
    }
}
