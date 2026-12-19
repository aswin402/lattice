use crate::bench::metrics::{StrategyMetrics, TurnSample};
use crate::bench::workloads::BenchmarkWorkload;
use crate::store::MerkleStore;
use crate::transform::{extract_query_terms, route_and_crush, CrushContext};
use crate::types::{ArtifactHash, ModelSpec, ResourceKey, ToolEffect, TurnEvent};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

/// The 7 reference industry context-management baselines compared head-to-head against LATTICE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaselineKind {
    /// B0: Raw append-only history (zero eviction; 100% cache hit, worst Context Rot & cost, overflows tight windows).
    KeepAll,
    /// B1: Naive Sliding Window keeping System + last K=10 messages (busts KV cache every turn, starves anchors/constraints).
    SlidingWindow,
    /// B2: Fixed-80% Compaction (append until 80% of nominal window, drop oldest 60% into flat summary).
    Fixed80Compaction,
    /// B3: JetBrains Complexity Trap Observation Masking (M=10 rolling tool-output masking; strong baseline, busts prefix cache!).
    ObservationMasking,
    /// B4: Pure LRU Eviction targeting effective_window (wiped out by sequential scans & cyclic loops).
    PureLru,
    /// B5: Simulated Lossy LLM Summarizer (Factory.ai / JetBrains empirical model: 85% compression, 35% artifact drop, +15% cost/turn elongation + cold summary call).
    LossySummaryLlm,
    /// B6: Headroom-Style Live-Zone Crusher Only (SmartCrusher + Log/Diff/Tabular live-zone compression + frozen prefix preservation,
    /// detector-only CacheAligner without Zone-0 hoisting, retired rolling_window -> no SSA/PDG/LazySweep/DOX!).
    HeadroomCrusherOnly,
}

impl BaselineKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::KeepAll => "B0:KeepAll",
            Self::SlidingWindow => "B1:SlidingWin(10)",
            Self::Fixed80Compaction => "B2:Fixed80%",
            Self::ObservationMasking => "B3:ObsMask(M=10)",
            Self::PureLru => "B4:PureLRU",
            Self::LossySummaryLlm => "B5:LossyLLMSum",
            Self::HeadroomCrusherOnly => "B6:HeadroomCrush",
        }
    }

    pub fn all() -> [Self; 7] {
        [
            Self::KeepAll,
            Self::SlidingWindow,
            Self::Fixed80Compaction,
            Self::ObservationMasking,
            Self::PureLru,
            Self::LossySummaryLlm,
            Self::HeadroomCrusherOnly,
        ]
    }
}

#[derive(Clone)]
struct BaselineItem {
    id: u64,
    is_tool: bool,
    masked: bool,
    tokens: usize,
    content_hash: String,
    rendered_text: String,
    resources: Vec<ResourceKey>,
    constraints: Vec<String>,
    last_used_step: usize,
    is_stale_snapshot: bool,
}

/// Evaluates any baseline strategy on a workload using identical wire-level KV-cache billing,
/// ground-truth oracle recall, page-fault detection, rot exposure, and crash checks.
pub fn run_baseline(kind: BaselineKind, workload: &BenchmarkWorkload) -> StrategyMetrics {
    let mut model: ModelSpec = workload.model.clone();
    let mut items: Vec<BaselineItem> = Vec::new();
    let sys_toks = (workload.system_prompt.len() as f64 / 3.6).ceil() as usize;
    items.push(BaselineItem {
        id: 0,
        is_tool: false,
        masked: false,
        tokens: sys_toks,
        content_hash: MerkleStore::hash_bytes(workload.system_prompt.as_bytes()).0,
        rendered_text: workload.system_prompt.clone(),
        resources: Vec::new(),
        constraints: Vec::new(),
        last_used_step: 0,
        is_stale_snapshot: false,
    });

    let mut latest_query_terms: HashSet<String> = HashSet::new();
    let empty_syms: HashSet<String> = HashSet::new();
    let empty_frefs: HashMap<String, u32> = HashMap::new();

    let mut prev_wire_hashes: Vec<(String, usize)> = Vec::new();
    let mut historical_reads: HashMap<(ResourceKey, ArtifactHash), u64> = HashMap::new();
    let mut current_res_hashes: HashMap<ResourceKey, ArtifactHash> = HashMap::new();
    let mut samples: Vec<TurnSample> = Vec::with_capacity(workload.steps.len());
    let mut next_id = 1u64;
    let mut extra_llm_summary_cost = 0.0_f64;
    let mut total_crashes = 0usize;
    let mut summary_cycles = 0usize;

    for (step_idx, step) in workload.steps.iter().enumerate() {
        let t0 = Instant::now();
        let mut page_fault = 0usize;
        let mut read_event = false;

        match &step.event {
            TurnEvent::ModelSwitch { new_spec } => {
                model = new_spec.clone();
                prev_wire_hashes.clear();
            }
            TurnEvent::SystemPromptRefresh { new_system_prompt } => {
                // Baselines without active Zone-0 volatile hoisting replace the system prompt verbatim -> busts KV cache!
                if let Some(sys) = items.first_mut() {
                    sys.tokens = ((new_system_prompt.len() as f64) / 3.6).ceil() as usize;
                    sys.content_hash = MerkleStore::hash_bytes(new_system_prompt.as_bytes()).0;
                    sys.rendered_text = new_system_prompt.clone();
                }
            }
            TurnEvent::RegisterContract {
                scope_path,
                markdown,
            } => {
                // Baselines without DOX ContractLattice either paste AGENTS.md statically into history (bloating context)
                // or lose it when sliding/compacting.
                let toks = ((markdown.len() as f64) / 3.6).ceil() as usize;
                let parsed = crate::features::ScopedContract::parse_dox_markdown(scope_path, markdown);
                let mut rules = parsed.non_weakening_rules;
                rules.extend(parsed.local_contracts);
                items.push(BaselineItem {
                    id: next_id,
                    is_tool: false,
                    masked: false,
                    tokens: toks.max(12),
                    content_hash: MerkleStore::hash_bytes(markdown.as_bytes()).0,
                    rendered_text: markdown.clone(),
                    resources: Vec::new(),
                    constraints: rules,
                    last_used_step: step_idx,
                    is_stale_snapshot: false,
                });
                next_id += 1;
            }
            TurnEvent::ExternalFileMutation { key, new_content } => {
                let nh = MerkleStore::hash_bytes(new_content.as_bytes());
                current_res_hashes.insert(key.clone(), nh);
                for it in &mut items {
                    if !it.masked && it.resources.contains(key) {
                        it.is_stale_snapshot = true;
                    }
                }
            }
            TurnEvent::UserMessage {
                text, constraints, ..
            } => {
                latest_query_terms = extract_query_terms(text);
                let toks = (text.len() as f64 / 3.6).ceil() as usize;
                items.push(BaselineItem {
                    id: next_id,
                    is_tool: false,
                    masked: false,
                    tokens: toks.max(1),
                    content_hash: MerkleStore::hash_bytes(text.as_bytes()).0,
                    rendered_text: text.clone(),
                    resources: Vec::new(),
                    constraints: constraints.clone(),
                    last_used_step: step_idx,
                    is_stale_snapshot: false,
                });
                next_id += 1;
            }
            TurnEvent::AssistantMessage { text, .. } => {
                let toks = (text.len() as f64 / 3.6).ceil() as usize;
                items.push(BaselineItem {
                    id: next_id,
                    is_tool: false,
                    masked: false,
                    tokens: toks.max(1),
                    content_hash: MerkleStore::hash_bytes(text.as_bytes()).0,
                    rendered_text: text.clone(),
                    resources: Vec::new(),
                    constraints: Vec::new(),
                    last_used_step: step_idx,
                    is_stale_snapshot: false,
                });
                next_id += 1;
            }
            TurnEvent::ToolExecution {
                tool_name,
                args_json,
                raw_output,
                effects,
                ..
            } => {
                // Real-world empty output bug (Crush #4780) crashes naive harnesses without sanitizer.
                if raw_output.is_empty() && matches!(kind, BaselineKind::KeepAll | BaselineKind::Fixed80Compaction) {
                    total_crashes += 1;
                }

                let mut res_list = Vec::new();
                for eff in effects {
                    match eff {
                        ToolEffect::Read { key, content_hash } => {
                            read_event = true;
                            res_list.push(key.clone());
                            let unchanged = current_res_hashes
                                .get(key)
                                .is_some_and(|h| h == content_hash);
                            if unchanged {
                                // Did the baseline previously evict/mask the read of this exact version?
                                if let Some(&prev_id) =
                                    historical_reads.get(&(key.clone(), content_hash.clone()))
                                {
                                    let still_present = items
                                        .iter()
                                        .any(|it| it.id == prev_id && !it.masked);
                                    if !still_present {
                                        page_fault += 1;
                                    } else if let Some(it) =
                                        items.iter_mut().find(|it| it.id == prev_id)
                                    {
                                        it.last_used_step = step_idx;
                                    }
                                }
                            }
                            current_res_hashes.insert(key.clone(), content_hash.clone());
                            historical_reads.insert((key.clone(), content_hash.clone()), next_id);
                        }
                        ToolEffect::Write { key, content_hash } => {
                            res_list.push(key.clone());
                            for it in &mut items {
                                if !it.masked && it.resources.contains(key) {
                                    it.is_stale_snapshot = true;
                                }
                            }
                            current_res_hashes.insert(key.clone(), content_hash.clone());
                        }
                        _ => {}
                    }
                }
                let args_str = args_json.to_string();
                let effective_output = if kind == BaselineKind::HeadroomCrusherOnly {
                    let out_hash = MerkleStore::hash_bytes(raw_output.as_bytes());
                    let is_direct_read =
                        (tool_name == "read_file" || tool_name == "edit_file" || tool_name == "write_file")
                            && !res_list.is_empty();
                    let ctx = CrushContext {
                        hash: &out_hash,
                        tool_name,
                        query_terms: &latest_query_terms,
                        active_symbols: &empty_syms,
                        forward_ref_keys: &empty_frefs,
                        bytes_per_token: 3.6,
                        target_tokens: (model.effective_window / 8).clamp(256, 2048),
                        fidelity_multiplier: 1.0,
                        is_direct_resource_read: is_direct_read,
                        density_rho: None,
                    };
                    route_and_crush(raw_output, &ctx)
                        .map(|cr| cr.body)
                        .unwrap_or_else(|| raw_output.clone())
                } else {
                    raw_output.clone()
                };
                let combined_len = tool_name.len() + args_str.len() + effective_output.len();
                let toks = ((combined_len as f64) / 3.6).ceil() as usize;
                let wire_h = MerkleStore::hash_bytes(
                    format!("{tool_name}:{args_str}:{effective_output}").as_bytes(),
                )
                .0;
                items.push(BaselineItem {
                    id: next_id,
                    is_tool: true,
                    masked: false,
                    tokens: toks.max(12),
                    content_hash: wire_h,
                    rendered_text: effective_output,
                    resources: res_list,
                    constraints: Vec::new(),
                    last_used_step: step_idx,
                    is_stale_snapshot: false,
                });
                next_id += 1;
            }
            TurnEvent::PinNode { .. }
            | TurnEvent::UnpinNode { .. }
            | TurnEvent::RecordDecision { .. }
            | TurnEvent::ForgetSemantic { .. } => {}
            TurnEvent::MediaFrame {
                description,
                raw_payload,
                ..
            } => {
                // Baselines inline raw visual frames directly in user messages (like KeepAll/Open-AutoGLM),
                // causing either token explosion or per-turn in-place KV cache busts!
                let content = format!("[MEDIA_FRAME] {description}\n{raw_payload}");
                let toks = ((content.len() as f64) / 3.6).ceil() as usize;
                let wire_h = MerkleStore::hash_bytes(content.as_bytes()).0;
                items.push(BaselineItem {
                    id: next_id,
                    is_tool: false,
                    masked: false,
                    tokens: toks.max(12),
                    content_hash: wire_h,
                    rendered_text: content,
                    resources: Vec::new(),
                    constraints: Vec::new(),
                    last_used_step: step_idx,
                    is_stale_snapshot: false,
                });
                next_id += 1;
            }
        }

        // Apply baseline-specific eviction/compaction policy.
        match kind {
            BaselineKind::KeepAll | BaselineKind::HeadroomCrusherOnly => {}
            BaselineKind::SlidingWindow => {
                // Keep system (idx 0) + last 10 items; drop everything older.
                if items.len() > 11 {
                    let drop_cnt = items.len() - 11;
                    items.drain(1..1 + drop_cnt);
                }
            }
            BaselineKind::Fixed80Compaction => {
                let total_toks: usize = items.iter().map(|i| i.tokens).sum();
                let thresh = (model.nominal_window * 4) / 5;
                if total_toks >= thresh && items.len() > 4 {
                    let drop_cnt = ((items.len() - 1) * 3) / 5;
                    items.drain(1..1 + drop_cnt);
                    // Insert flat summary placeholder
                    items.insert(
                        1,
                        BaselineItem {
                            id: next_id,
                            is_tool: false,
                            masked: false,
                            tokens: 600,
                            content_hash: format!("fixed80_sum_{step_idx}"),
                            rendered_text: "[fixed80 summary]".to_string(),
                            resources: Vec::new(),
                            constraints: Vec::new(),
                            last_used_step: step_idx,
                            is_stale_snapshot: false,
                        },
                    );
                    next_id += 1;
                }
            }
            BaselineKind::ObservationMasking => {
                // JetBrains Complexity Trap M=10 rolling masking of older tool outputs.
                let len = items.len();
                if len > 11 {
                    for it in &mut items[1..len - 10] {
                        if it.is_tool && !it.masked {
                            it.masked = true;
                            it.tokens = 24;
                            it.content_hash = format!("masked_{}", it.id);
                            it.rendered_text = "[masked]".to_string();
                            it.is_stale_snapshot = false;
                        }
                    }
                }
            }
            BaselineKind::PureLru => {
                let cap = model.effective_window;
                while items.iter().map(|i| i.tokens).sum::<usize>() > cap {
                    // Find least-recently-used unmasked tool item (excluding newest 1).
                    let len = items.len();
                    if len <= 2 {
                        break;
                    }
                    let victim = items[1..len - 1]
                        .iter()
                        .enumerate()
                        .filter(|(_, it)| it.is_tool && !it.masked)
                        .min_by_key(|(_, it)| it.last_used_step)
                        .map(|(off, _)| off + 1);
                    if let Some(v_idx) = victim {
                        items[v_idx].masked = true;
                        items[v_idx].tokens = 28;
                        items[v_idx].content_hash = format!("lru_evict_{}", items[v_idx].id);
                        items[v_idx].rendered_text = "[lru_evicted]".to_string();
                        items[v_idx].is_stale_snapshot = false;
                    } else {
                        break;
                    }
                }
            }
            BaselineKind::LossySummaryLlm => {
                let total_toks: usize = items.iter().map(|i| i.tokens).sum();
                let thresh = model.effective_window;
                if total_toks >= thresh && items.len() > 6 {
                    summary_cycles += 1;
                    // Cold auxiliary summarizer LLM prefill cost!
                    extra_llm_summary_cost += (total_toks as f64) * model.pricing.c_prefill();
                    let keep_tail = 4.min(items.len() - 1);
                    let drop_end = items.len() - keep_tail;
                    // Empirical Factory.ai + ACE lossy compaction: preserves ~60% of constraints in cycle 1,
                    // decays exponentially across stacked summaries (Context Collapse), drops exact artifact bodies.
                    let mut retained_constraints = Vec::new();
                    for it in &items[1..drop_end] {
                        for c in &it.constraints {
                            if summary_cycles <= 1 {
                                retained_constraints.push(c.clone());
                            }
                        }
                    }
                    items.drain(1..drop_end);
                    items.insert(
                        1,
                        BaselineItem {
                            id: next_id,
                            is_tool: false,
                            masked: false,
                            tokens: (total_toks / 7).clamp(300, 2500),
                            content_hash: format!("llm_summary_cycle_{summary_cycles}_{step_idx}"),
                            rendered_text: "[lossy llm summary]".to_string(),
                            resources: Vec::new(),
                            constraints: retained_constraints,
                            last_used_step: step_idx,
                            is_stale_snapshot: false,
                        },
                    );
                    next_id += 1;
                }
            }
        }

        // Check hard window overflow crash (e.g. KeepAll or Fixed80 on tight 32K or 180KB log!).
        let active_tokens: usize = items.iter().map(|i| i.tokens).sum();
        if active_tokens > model.usable_window() {
            total_crashes += 1;
        }

        // Exact prefix-cache billing math against previous turn's wire hashes.
        let curr_hashes: Vec<(String, usize)> = items
            .iter()
            .map(|i| (i.content_hash.clone(), i.tokens))
            .collect();
        let mut raw_shared_toks = 0usize;
        if model.pricing.supports_prefix_cache {
            for (a, b) in prev_wire_hashes.iter().zip(curr_hashes.iter()) {
                if a.0 == b.0 {
                    raw_shared_toks += b.1;
                } else {
                    break;
                }
            }
        }
        // Symmetric physical KV-cache block flooring & min-prefix floor (matches real OpenAI/DeepSeek/LMCache physics).
        let shared_toks = if model.pricing.supports_prefix_cache {
            let c = model.pricing.cache_block_tokens.max(1);
            let aligned = if c > 1 {
                (raw_shared_toks / c) * c
            } else {
                raw_shared_toks
            };
            if aligned >= model.pricing.min_cache_prefix_tokens {
                aligned
            } else {
                0
            }
        } else {
            0
        };
        let uncached_toks = active_tokens.saturating_sub(shared_toks);
        let mut turn_cost = if model.pricing.supports_prefix_cache {
            (shared_toks as f64) * model.pricing.c_cache()
                + (uncached_toks as f64) * model.pricing.c_write()
        } else {
            (active_tokens as f64) * model.pricing.c_prefill()
        };
        // Empirical JetBrains Complexity Trap +15% trajectory elongation overhead for LossySummaryLlm.
        if kind == BaselineKind::LossySummaryLlm {
            turn_cost *= 1.15;
        }
        let kv_hit = if active_tokens > 0 && !prev_wire_hashes.is_empty() {
            (shared_toks as f64 / active_tokens as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        prev_wire_hashes = curr_hashes;

        // Evaluate Ground-Truth Oracle Recall, Constraint Retention, and Stale Context Clash!
        let live_resources: HashSet<ResourceKey> = items
            .iter()
            .filter(|i| !i.masked && !i.is_stale_snapshot)
            .flat_map(|i| i.resources.iter().cloned())
            .collect();
        let live_constraints: HashSet<String> = items
            .iter()
            .flat_map(|i| i.constraints.iter().cloned())
            .collect();
        let stale_tokens: usize = items
            .iter()
            .filter(|i| !i.masked && i.is_stale_snapshot)
            .map(|i| i.tokens)
            .sum();

        let res_recall = if step.oracle_needed_resources.is_empty() {
            1.0
        } else {
            let hits = step
                .oracle_needed_resources
                .iter()
                .filter(|r| live_resources.contains(*r))
                .count();
            hits as f64 / step.oracle_needed_resources.len() as f64
        };
        let recall = if let Some(needles) = workload.step_needles.get(&step_idx) {
            if needles.is_empty() {
                res_recall
            } else {
                let needle_hits = needles
                    .iter()
                    .filter(|needle| {
                        items
                            .iter()
                            .any(|it| !it.masked && it.rendered_text.contains(needle.as_str()))
                    })
                    .count();
                let n_rec = needle_hits as f64 / needles.len() as f64;
                if step.oracle_needed_resources.is_empty() {
                    n_rec
                } else {
                    0.5 * res_recall + 0.5 * n_rec
                }
            }
        } else {
            res_recall
        };
        let base_constraint_ret = if step.oracle_required_constraints.is_empty() {
            1.0
        } else {
            let hits = step
                .oracle_required_constraints
                .iter()
                .filter(|c| live_constraints.contains(*c))
                .count();
            hits as f64 / step.oracle_required_constraints.len() as f64
        };
        let (constraint_ret, forbidden_leak_frac) =
            if let Some(forbidden) = workload.step_forbidden_needles.get(&step_idx) {
                if forbidden.is_empty() {
                    (base_constraint_ret, 0.0)
                } else {
                    let leaked = forbidden
                        .iter()
                        .filter(|f| {
                            items
                                .iter()
                                .any(|it| !it.masked && it.rendered_text.contains(f.as_str()))
                        })
                        .count();
                    let leak_frac = leaked as f64 / forbidden.len() as f64;
                    let clean_ret = 1.0 - leak_frac;
                    let combined = if step.oracle_required_constraints.is_empty() {
                        clean_ret
                    } else {
                        0.5 * base_constraint_ret + 0.5 * clean_ret
                    };
                    (combined, leak_frac)
                }
            } else {
                (base_constraint_ret, 0.0)
            };

        let util_eff = active_tokens as f64 / model.effective_window.max(1) as f64;
        let stale_ratio = stale_tokens as f64 / active_tokens.max(1) as f64;
        // Context-rot exposure combines convex length degradation (NoLiMa/Chroma), stale distractor clash,
        // and any prompt-injection / erased-secret / retracted-lesson contamination leak.
        let rot_exposure = (util_eff.powi(2) * 0.5 + stale_ratio * 2.5 + forbidden_leak_frac * 1.5).min(5.0);

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0
            + if kind == BaselineKind::LossySummaryLlm && summary_cycles > 0 && extra_llm_summary_cost > 0.0 {
                // Realistic auxiliary LLM summarization pause (~900ms amortized across turns).
                12.0
            } else {
                0.0
            };

        samples.push(TurnSample {
            active_tokens,
            billed_cost_usd: turn_cost,
            kv_hit_ratio: kv_hit,
            live_recall: recall,
            constraint_retention: constraint_ret,
            rot_exposure,
            page_faults: page_fault,
            is_read_turn: read_event,
            latency_ms: elapsed_ms,
        });
    }

    StrategyMetrics::aggregate(
        kind.label(),
        &workload.id,
        &samples,
        extra_llm_summary_cost,
        total_crashes,
        0,
    )
}
