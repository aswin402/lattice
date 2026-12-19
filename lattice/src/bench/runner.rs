use crate::bench::baselines::{run_baseline, BaselineKind};
use crate::bench::metrics::{mcnemar_exact_p, StrategyMetrics, TurnSample};
use crate::bench::workloads::{generate_all_workloads, BenchmarkWorkload};
use crate::engine::LatticeEngine;
use crate::error::Result;
use crate::types::{AblationConfig, ApiUsageReport, NodeKind, ToolEffect, TurnEvent};
use std::collections::HashSet;
use std::time::Instant;

/// Runs `LatticeEngine` with a given `AblationConfig` across a benchmark workload and computes all 9 metrics.
pub fn run_lattice_on_workload(
    label: &str,
    ablation: AblationConfig,
    workload: &BenchmarkWorkload,
) -> Result<StrategyMetrics> {
    let mut engine = LatticeEngine::new(
        workload.system_prompt.clone(),
        workload.model.clone(),
        ablation,
    )?;
    if !workload.initial_glossary_links.is_empty() {
        engine.register_glossary_links(workload.initial_glossary_links.clone());
    }

    let mut samples: Vec<TurnSample> = Vec::with_capacity(workload.steps.len());
    let mut crashes = 0usize;

    for (step_idx, step) in workload.steps.iter().enumerate() {
        let t0 = Instant::now();
        let is_read = matches!(
            &step.event,
            TurnEvent::ToolExecution { effects, .. }
                if effects.iter().any(|e| matches!(e, ToolEffect::Read { .. }))
        );

        let step_out = match engine.ingest(step.event.clone()) {
            Ok(out) => out,
            Err(_) => {
                crashes += 1;
                continue;
            }
        };

        let prompt = match engine.materialize_prompt() {
            Ok(p) => p,
            Err(_) => {
                crashes += 1;
                continue;
            }
        };

        let model = engine.model().clone();
        let active_tokens = prompt.total_tokens_est;
        if active_tokens > model.usable_window() {
            crashes += 1;
        }

        // Compute exact wire-level billing from actual shared prefix ratio (symmetric across all 5 regimes).
        let shared_toks = ((active_tokens as f64) * prompt.simulated_kv_hit_ratio).round() as usize;
        let uncached_toks = active_tokens.saturating_sub(shared_toks);
        let turn_cost = model.pricing.turn_input_cost(shared_toks, uncached_toks);

        // Feed authoritative simulated API usage back into Layer 7 calibrator.
        // Partition uncached tokens cleanly (matching Anthropic/OpenAI billing: never double-count
        // `uncached_toks` in both `input_tokens` and `cache_creation_tokens`!).
        let (api_input, api_cache_create) = if model.pricing.supports_prefix_cache {
            (0, uncached_toks)
        } else {
            (uncached_toks, 0)
        };
        engine.report_api_usage(
            prompt.canonical_wire_bytes_len,
            ApiUsageReport {
                input_tokens: api_input,
                cache_read_tokens: shared_toks,
                cache_creation_tokens: api_cache_create,
                output_tokens: 180,
            },
        );

        // Ground-truth oracle recall: check live materialized resources AND exact prompt needles!
        let live_resources = engine.materialized_live_resources();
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
                        prompt
                            .messages
                            .iter()
                            .any(|m| m.content.contains(needle.as_str()))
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

        // Ground-truth constraint retention & forbidden-leak safety (quarantine, erasure, DRed retraction).
        let preserved_constraints = engine.active_constraints_preserved();
        let base_constraint_ret = if step.oracle_required_constraints.is_empty() {
            1.0
        } else {
            let hits = step
                .oracle_required_constraints
                .iter()
                .filter(|c| preserved_constraints.contains(*c))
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
                            prompt
                                .messages
                                .iter()
                                .any(|m| m.content.contains(f.as_str()))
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

        // Count genuinely stale materialized Read/Write snapshots remaining visible to the model
        // (100% symmetric with `baselines.rs`: checks actual `ToolEffect::Read | Write` keys,
        // NOT incidental filename mentions inside log error strings!).
        let mut stale_tokens = 0usize;
        let mut seen_res: HashSet<String> = HashSet::new();
        for node in engine.ledger().active_nodes().into_iter().rev() {
            if let NodeKind::ToolSpan(ts) = &node.kind {
                if ts.is_full() {
                    let mut is_older_dup = false;
                    for eff in &ts.effects {
                        let key_opt = match eff {
                            ToolEffect::Read { key, .. } | ToolEffect::Write { key, .. } => {
                                Some(key.to_string())
                            }
                            _ => None,
                        };
                        if let Some(rs) = key_opt {
                            if !seen_res.insert(rs) {
                                is_older_dup = true;
                            }
                        }
                    }
                    if is_older_dup && !model.pricing.supports_portal_visibility {
                        stale_tokens += node.active_token_count();
                    }
                }
            }
        }

        // For PORTAL, effective attention tokens exclude visibility-masked dead spans.
        let attention_tokens = if let Some(mask) = &prompt.portal_visibility_mask {
            let vis_frac =
                mask.iter().filter(|&&v| v).count() as f64 / mask.len().max(1) as f64;
            ((active_tokens as f64) * vis_frac) as usize
        } else {
            active_tokens
        };

        let util_eff = attention_tokens as f64 / model.effective_window.max(1) as f64;
        let stale_ratio = stale_tokens as f64 / attention_tokens.max(1) as f64;
        let rot_exposure = (util_eff.powi(2) * 0.5 + stale_ratio * 2.5 + forbidden_leak_frac * 1.5).min(5.0);

        samples.push(TurnSample {
            active_tokens: attention_tokens,
            billed_cost_usd: turn_cost,
            kv_hit_ratio: prompt.simulated_kv_hit_ratio,
            live_recall: recall,
            constraint_retention: constraint_ret,
            rot_exposure,
            page_faults: step_out.ssa_page_faults,
            is_read_turn: is_read,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let diag = engine.diagnostics();
    Ok(StrategyMetrics::aggregate(
        label,
        &workload.id,
        &samples,
        0.0,
        crashes,
        diag.total_sweeps,
    ))
}

/// Runs the complete 26-workload x 17-strategy benchmark arena (LATTICE v0.0.11 vs v0.0.10..v0.0.1 vs 7 baselines).
pub fn run_full_benchmark_suite() -> Result<Vec<StrategyMetrics>> {
    let workloads = generate_all_workloads();
    let mut all_results = Vec::new();
    for wl in &workloads {
        for base in BaselineKind::all() {
            all_results.push(run_baseline(base, wl));
        }
        all_results.push(run_lattice_on_workload(
            "LATTICE(v0.0.1)",
            AblationConfig::v0_0_1_reference(),
            wl,
        )?);
        all_results.push(run_lattice_on_workload(
            "LATTICE(v0.0.2)",
            AblationConfig::v0_0_2_reference(),
            wl,
        )?);
        all_results.push(run_lattice_on_workload(
            "LATTICE(v0.0.3)",
            AblationConfig::v0_0_3_reference(),
            wl,
        )?);
        all_results.push(run_lattice_on_workload(
            "LATTICE(v0.0.5)",
            AblationConfig::v0_0_5_reference(),
            wl,
        )?);
        all_results.push(run_lattice_on_workload(
            "LATTICE(v0.0.6)",
            AblationConfig::v0_0_6_reference(),
            wl,
        )?);
        all_results.push(run_lattice_on_workload(
            "LATTICE(v0.0.7)",
            AblationConfig::v0_0_7_reference(),
            wl,
        )?);
        all_results.push(run_lattice_on_workload(
            "LATTICE(v0.0.8)",
            AblationConfig::v0_0_8_reference(),
            wl,
        )?);
        all_results.push(run_lattice_on_workload(
            "LATTICE(v0.0.9)",
            AblationConfig::v0_0_9_reference(),
            wl,
        )?);
        all_results.push(run_lattice_on_workload(
            "LATTICE(v0.0.10)",
            AblationConfig::v0_0_10_reference(),
            wl,
        )?);
        all_results.push(run_lattice_on_workload(
            "LATTICE(v0.0.11)",
            AblationConfig::default(),
            wl,
        )?);
    }
    Ok(all_results)
}

/// Runs controlled scientific ablations removing each mathematical layer one at a time (54 variants).
pub fn run_ablation_suite() -> Result<Vec<StrategyMetrics>> {
    let workloads = generate_all_workloads();
    let variants: Vec<(&str, AblationConfig)> = vec![
        ("LATTICE:v0.0.11", AblationConfig::default()),
        ("LATTICE:v0.0.10", AblationConfig::v0_0_10_reference()),
        ("LATTICE:v0.0.9", AblationConfig::v0_0_9_reference()),
        ("LATTICE:v0.0.8", AblationConfig::v0_0_8_reference()),
        ("LATTICE:v0.0.7", AblationConfig::v0_0_7_reference()),
        ("LATTICE:v0.0.6", AblationConfig::v0_0_6_reference()),
        ("LATTICE:v0.0.5", AblationConfig::v0_0_5_reference()),
        ("LATTICE:v0.0.3", AblationConfig::v0_0_3_reference()),
        ("LATTICE:v0.0.2", AblationConfig::v0_0_2_reference()),
        ("LATTICE:v0.0.1", AblationConfig::v0_0_1_reference()),
        (
            "Ablate:-WarmupLookahead",
            AblationConfig {
                enable_prefill_warmup_and_lookahead: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-MFlashKvTier",
            AblationConfig {
                enable_mflashkv_two_tier_sweep: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-PureLruPack",
            AblationConfig {
                enable_pure_lru_pool_and_packfile: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-EngramPhrase",
            AblationConfig {
                enable_engram_phrase_memory: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-Csa2DsaHier",
            AblationConfig {
                enable_csa2_dsa_hierarchy: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-FrontierThink",
            AblationConfig {
                enable_frontier_adapters_and_thinking: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-MarkovBackstop",
            AblationConfig {
                enable_markov_twoscale_and_host_backstops: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-UtilLoopGuard",
            AblationConfig {
                enable_utility_credit_and_loop_guards: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-IfcUnicodeSec",
            AblationConfig {
                enable_ifc_unicode_security: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-LexFsmCdc",
            AblationConfig {
                enable_lexical_fsm_and_cdc: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-DeepCutSweep",
            AblationConfig {
                enable_deep_cut_lazysweep: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-PhaseActrMem",
            AblationConfig {
                enable_phase_actr_memory: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-BocpdDtaciAda",
            AblationConfig {
                enable_bocpd_dtaci_adagres: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-CausalArcPrior",
            AblationConfig {
                enable_causal_arc_prior: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-DenningProactiveWs",
            AblationConfig {
                enable_denning_proactive_ws: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-SsaReadAlias",
            AblationConfig {
                enable_ssa_read_alias: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-DensityLogBudget",
            AblationConfig {
                enable_density_log_budget: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-FastKernels",
            AblationConfig {
                enable_fast_kernels: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-TurboVecB4B2",
            AblationConfig {
                enable_turbovec_b4_b2: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-SubspaceCofetch",
            AblationConfig {
                enable_subspace_cofetch: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-GlossarySyn",
            AblationConfig {
                enable_glossary_synonyms: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-OkfEpistemic",
            AblationConfig {
                enable_okf_epistemic: false,
                ..Default::default()
            },
        ),
        (
            "LATTICE:RandSki",
            AblationConfig {
                randomized_ski_rental: true,
                ..Default::default()
            },
        ),
        (
            "Ablate:-ChunkAlign",
            AblationConfig {
                enable_chunk_alignment: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-WardTree",
            AblationConfig {
                enable_ward_tree: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-UcbSpread",
            AblationConfig {
                enable_ucb_spread: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-EntropyBeam",
            AblationConfig {
                enable_entropy_beam: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-FoldVariance",
            AblationConfig {
                enable_fold_variance: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-DredTms",
            AblationConfig {
                enable_dred_tms: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-TrustLat",
            AblationConfig {
                enable_trust_lattice: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-DualProf",
            AblationConfig {
                enable_dual_profile: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-LinkPred",
            AblationConfig {
                enable_link_prediction: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-PpmiSubword",
            AblationConfig {
                enable_ppmi_subword: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-StructCrush",
            AblationConfig {
                enable_structural_crushing: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-PrefixAlign",
            AblationConfig {
                enable_prefix_aligner: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-DoxLattice",
            AblationConfig {
                enable_contract_lattice: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-ToolTOIN",
            AblationConfig {
                enable_tool_telemetry: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-LazySweep",
            AblationConfig {
                enable_lazysweep: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-SSAKill",
            AblationConfig {
                enable_ssa_kill: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-Submodular",
            AblationConfig {
                enable_submodular_goldilocks: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-ARC/S3FIFO",
            AblationConfig {
                enable_arc_s3fifo: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-ZstdInfo",
            AblationConfig {
                enable_zstd_info: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-IngressSpill",
            AblationConfig {
                enable_ingress_spill: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-OnlineCtrl",
            AblationConfig {
                enable_online_control: false,
                ..Default::default()
            },
        ),
        (
            "Ablate:-PPRGraph",
            AblationConfig {
                enable_ppr_graph: false,
                ..Default::default()
            },
        ),
    ];

    let mut out = Vec::new();
    for wl in &workloads {
        for (name, cfg) in &variants {
            out.push(run_lattice_on_workload(name, *cfg, wl)?);
        }
    }
    Ok(out)
}

/// Formats a crisp Markdown/terminal comparison table grouped by workload + grand mean summary.
pub fn format_results_table(results: &[StrategyMetrics]) -> String {
    use std::collections::BTreeMap;

    let mut out = String::new();
    let mut by_wl: BTreeMap<&str, Vec<&StrategyMetrics>> = BTreeMap::new();
    let mut by_strat: BTreeMap<&str, Vec<&StrategyMetrics>> = BTreeMap::new();
    for r in results {
        by_wl.entry(&r.workload_id).or_default().push(r);
        by_strat.entry(&r.strategy).or_default().push(r);
    }

    for (wl, rows) in &by_wl {
        out.push_str(&format!("\n### Workload: {wl}\n"));
        out.push_str(
            "| Strategy           | Goldi | Recall% | Fault% |  Rot  |  Cost($) | KVHit% | PeakTok | MeanTok | Inv%  | p95ms | Crash |\n",
        );
        out.push_str(
            "|--------------------|------:|--------:|-------:|------:|---------:|-------:|--------:|--------:|------:|------:|------:|\n",
        );
        for r in rows {
            out.push_str(&format!(
                "| {:<18} | {:5.1} | {:6.1}% | {:5.1}% | {:5.2} | {:8.4} | {:5.1}% | {:7} | {:7} | {:4.0}% | {:5.2} | {:5} |\n",
                r.strategy,
                r.goldilocks_score,
                r.live_recall_pct,
                r.page_fault_rate_pct,
                r.mean_rot_exposure,
                r.total_billed_cost_usd,
                r.kv_cache_hit_pct,
                r.peak_tokens,
                r.mean_tokens,
                r.invariant_retention_pct,
                r.p95_latency_ms,
                r.crashes
            ));
        }
    }

    out.push_str("\n### GRAND SUMMARY (Mean Across All Workloads)\n");
    out.push_str(
        "| Strategy           | Goldi | Recall% | Fault% |  Rot  | TotCost$ | KVHit% | MeanTok | Inv%  | p95ms | Crash |\n",
    );
    out.push_str(
        "|--------------------|------:|--------:|-------:|------:|---------:|-------:|--------:|------:|------:|------:|\n",
    );
    let mut summary_rows: Vec<(f64, String)> = Vec::new();
    for (strat, rows) in by_strat {
        let n = rows.len().max(1) as f64;
        let goldi = rows.iter().map(|r| r.goldilocks_score).sum::<f64>() / n;
        let recall = rows.iter().map(|r| r.live_recall_pct).sum::<f64>() / n;
        let fault = rows.iter().map(|r| r.page_fault_rate_pct).sum::<f64>() / n;
        let rot = rows.iter().map(|r| r.mean_rot_exposure).sum::<f64>() / n;
        let cost = rows.iter().map(|r| r.total_billed_cost_usd).sum::<f64>();
        let kv = rows.iter().map(|r| r.kv_cache_hit_pct).sum::<f64>() / n;
        let mean_tok = (rows.iter().map(|r| r.mean_tokens).sum::<usize>() as f64 / n) as usize;
        let inv = rows.iter().map(|r| r.invariant_retention_pct).sum::<f64>() / n;
        let p95 = rows.iter().map(|r| r.p95_latency_ms).sum::<f64>() / n;
        let crashes: usize = rows.iter().map(|r| r.crashes).sum();
        let line = format!(
            "| {:<18} | {:5.1} | {:6.1}% | {:5.1}% | {:5.2} | {:8.4} | {:5.1}% | {:7} | {:4.0}% | {:5.2} | {:5} |\n",
            strat, goldi, recall, fault, rot, cost, kv, mean_tok, inv, p95, crashes
        );
        summary_rows.push((goldi, line));
    }
    summary_rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, line) in summary_rows {
        out.push_str(&line);
    }

    // Paired Exact Two-Sided McNemar Significance Summary (BasinKV scientific benchmark hygiene)
    let pairs_to_check = [
        ("LATTICE(v0.0.11)", "B6:HeadroomCrush"),
        ("LATTICE(v0.0.11)", "B3:ObsMask(M=10)"),
        ("LATTICE(v0.0.11)", "LATTICE(v0.0.10)"),
        ("LATTICE(v0.0.11)", "LATTICE(v0.0.9)"),
        ("LATTICE:v0.0.11", "LATTICE:v0.0.10"),
    ];
    let mut mcnemar_lines = Vec::new();
    for (a_name, b_name) in pairs_to_check {
        let mut a_wins = 0usize;
        let mut b_wins = 0usize;
        let mut ties = 0usize;
        let mut found_any = false;
        for rows in by_wl.values() {
            let a_opt = rows.iter().find(|r| r.strategy == a_name);
            let b_opt = rows.iter().find(|r| r.strategy == b_name);
            if let (Some(ra), Some(rb)) = (a_opt, b_opt) {
                found_any = true;
                if ra.goldilocks_score > rb.goldilocks_score + 0.05 {
                    a_wins += 1;
                } else if rb.goldilocks_score > ra.goldilocks_score + 0.05 {
                    b_wins += 1;
                } else {
                    ties += 1;
                }
            }
        }
        if found_any {
            let rep = mcnemar_exact_p(a_wins, b_wins);
            let sig_tag = if rep.significant_at_005 { " [p < 0.05]" } else { "" };
            mcnemar_lines.push(format!(
                "- **{a_name} vs {b_name}:** {a_wins}W / {b_wins}L / {ties}T (exact two-sided McNemar p = {:.5}{sig_tag})\n",
                rep.exact_p_value
            ));
        }
    }
    if !mcnemar_lines.is_empty() {
        out.push_str("\n### Paired Exact McNemar Significance\n");
        for l in mcnemar_lines {
            out.push_str(&l);
        }
    }
    out
}
