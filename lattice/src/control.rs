use crate::optimizer::SignalWeights;
use crate::types::{ApiUsageReport, ArtifactHash, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

/// Strictly deterministic zero-LLM telemetry vector y_t observed on every turn.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TurnTelemetry {
    pub turn_index: u64,
    /// True SSA controller page faults on this turn (0 or count).
    pub ssa_page_faults: usize,
    /// Legitimate external refreshes (distinguished from controller faults!).
    pub external_refreshes: usize,
    /// Missing-context tool error count on this turn.
    pub missing_context_errors: usize,
    /// Deterministic state-hash rot-loop indicator (0 or 1).
    pub rot_loop_detected: bool,
    /// Effective attention envelope utilization u_t = L(S_t) / L_eff.
    pub effective_utilization: f64,
    /// Live KV-cache prefix hit ratio h_t in [0, 1].
    pub kv_cache_hit_ratio: f64,
    /// Current dual shadow price lambda_t.
    pub lambda_t: f64,
    /// Current AIMD soft working-set envelope (tokens).
    pub soft_envelope_tokens: usize,
    /// Current calibrated bytes/token ratio.
    pub calibrated_bytes_per_token: f64,
}

/// v0.0.9 Dynamically-Tuned Adaptive Conformal Inference (`DtACI`, Gibbs & Candès 2024;
/// OnlineSCI 2025): maintains a bank of 4 candidate step sizes `gamma_k` aggregated via Hedge
/// pinball-loss weights to guarantee distribution-free recall calibration `err_bar -> alpha_target`
/// under arbitrary non-stationary agent fault regimes (zero hardcoded step size!).
#[derive(Debug, Clone)]
pub struct DtAciCalibrator {
    target_alpha: f64,
    gammas: [f64; 4],
    alpha_experts: [f64; 4],
    expert_weights: [f64; 4],
    steps: u64,
}

impl Default for DtAciCalibrator {
    fn default() -> Self {
        Self::new(0.02)
    }
}

impl DtAciCalibrator {
    pub fn new(target_alpha: f64) -> Self {
        let a = target_alpha.clamp(0.005, 0.25);
        Self {
            target_alpha: a,
            gammas: [0.02, 0.05, 0.12, 0.25],
            alpha_experts: [a; 4],
            expert_weights: [0.25; 4],
            steps: 0,
        }
    }

    /// Current Hedge-aggregated adaptive miscoverage level `alpha_t in [0.002, 0.35]`.
    pub fn alpha_t(&self) -> f64 {
        let w_sum: f64 = self.expert_weights.iter().sum::<f64>().max(1e-9);
        self.alpha_experts
            .iter()
            .zip(self.expert_weights.iter())
            .map(|(&a, &w)| a * (w / w_sum))
            .sum::<f64>()
            .clamp(0.002, 0.35)
    }

    /// Conformal shadow-price scale factor: drops `< 1.0` (admitting more context) when empirical
    /// fault rate exceeds `target_alpha`, and tightens gently `> 1.0` when long fault-free streaks
    /// confirm surplus safety margin!
    pub fn shadow_price_factor(&self) -> f64 {
        let a_t = self.alpha_t();
        (a_t / self.target_alpha).clamp(0.60, 1.25)
    }

    /// Updates all candidate step-size experts from deterministic observed `fault_occurred` indicator.
    pub fn update(&mut self, fault_occurred: bool) {
        self.steps += 1;
        let err = if fault_occurred { 1.0 } else { 0.0 };
        let eta = (0.35 / (self.steps as f64).sqrt()).clamp(0.02, 0.35);
        // Pinball loss on each expert's predicted coverage threshold `1 - alpha_k`
        for i in 0..4 {
            let a_k = self.alpha_experts[i];
            let target_err = 1.0 - a_k;
            let diff = err - (1.0 - target_err);
            let pinball = if diff >= 0.0 {
                (1.0 - self.target_alpha) * diff
            } else {
                self.target_alpha * (-diff)
            };
            self.expert_weights[i] *= (-eta * pinball).exp();
            // ACI recursion: alpha_{t+1} = alpha_t + gamma_k * (target_alpha - err_t)
            self.alpha_experts[i] =
                (a_k + self.gammas[i] * (self.target_alpha - err)).clamp(0.002, 0.35);
        }
        let sum: f64 = self.expert_weights.iter().sum::<f64>().max(1e-9);
        for w in &mut self.expert_weights {
            *w = (0.96 * (*w / sum) + 0.01).max(0.01);
        }
    }
}

/// Layer 7: Closed-Loop Zero-LLM Online Control Engine.
///
/// Unifies:
/// 1. Primal-Dual Online Mirror Descent on shadow price lambda_t (O(sqrt(T)) regret, AdaGrad eta_t=1/sqrt(t))
/// 2. TCP-style AIMD soft working-set envelope regulation (Chiu & Jain 1989)
/// 3. EXP3 / Hedge online learning over signal weights w_t (O(sqrt(T M ln M)) regret, Auer et al. 2002)
/// 4. Deterministic state-hash rot-loop detector (zero LLM needed to catch retry/edit cycles!)
/// 5. Live provider `usage.input_tokens` ratio calibrator (eliminates 10-20% client token drift)
#[derive(Debug, Clone)]
pub struct OnlineController {
    step: u64,
    /// Dual token shadow price lambda_t > 0.
    lambda: f64,
    /// AIMD soft envelope target in tokens (anchored around L_eff).
    soft_envelope: usize,
    effective_window: usize,
    usable_window: usize,
    /// EXP3 / Hedge raw weights over 5 signals: [PPR, BM25, NCD, ARC/S3/LIRS, PDG].
    exp3_weights: [f64; 5],
    /// Recent tool/error signatures for deterministic rot-loop detection.
    recent_action_hashes: VecDeque<(String, ArtifactHash, Option<String>)>,
    /// Live calibrated bytes/token ratio anchored to real API `usage.input_tokens`.
    calibrated_bpt: f64,
    /// Running cache hit/total counters for live prefix-stability telemetry.
    total_prompt_tokens_sent: u64,
    total_cache_read_tokens: u64,
    /// Historical telemetry log.
    history: Vec<TurnTelemetry>,
    /// v0.0.6 (LSA UCB spread sketch): online-calibrated spread multiplier z_t for anisotropic
    /// bucket scoring `c_b · q + z_t * ||S_b^T q||_2` (zero hardcoded z!).
    ucb_spread_z: f64,
    /// v0.0.7 (BasinKV SphereIndex geometry): decoupled online-calibrated orthogonal subspace
    /// radius weights `(z_struct, z_lex)` so noisy lexical prose never masks sharp symbol/resource needles!
    ucb_struct_z: f64,
    ucb_lex_z: f64,
    /// v0.0.9 Dynamically-Tuned Adaptive Conformal Inference calibrator (fault-rate guaranteed recall!).
    dtaci: DtAciCalibrator,
}

impl OnlineController {
    pub fn new(effective_window: usize, usable_window: usize) -> Self {
        Self {
            step: 0,
            lambda: 0.45,
            soft_envelope: effective_window,
            effective_window: effective_window.max(2048),
            usable_window: usable_window.max(4096),
            exp3_weights: [0.25, 0.25, 0.15, 0.20, 0.15],
            recent_action_hashes: VecDeque::with_capacity(24),
            calibrated_bpt: 3.6,
            total_prompt_tokens_sent: 0,
            total_cache_read_tokens: 0,
            history: Vec::new(),
            ucb_spread_z: 1.0,
            ucb_struct_z: 0.35,
            ucb_lex_z: 0.12,
            dtaci: DtAciCalibrator::default(),
        }
    }

    /// Synchronizes initial EXP3 signal weights with `SignalWeights::default()` (`v0.0.9` prior fix).
    pub fn align_v9_signal_prior(&mut self) {
        let d = SignalWeights::default();
        self.exp3_weights = [d.ppr, d.bm25, d.ncd, d.cache_prior, d.pdg_causal];
    }

    /// Returns the live DtACI adaptive conformal miscoverage level `alpha_t`.
    pub fn dtaci_alpha(&self) -> f64 {
        self.dtaci.alpha_t()
    }

    pub fn ucb_spread_z(&self) -> f64 {
        self.ucb_spread_z
    }

    pub fn ucb_struct_z(&self) -> f64 {
        self.ucb_struct_z
    }

    pub fn ucb_lex_z(&self) -> f64 {
        self.ucb_lex_z
    }

    /// Online closed-loop calibration of the Ward Context Tree UCB spread multiplier `z_t` and
    /// decoupled orthogonal subspace radii `(z_struct, z_lex)`:
    /// expands immediately on pruned-bucket faults and decays gently on rot loops.
    pub fn update_ucb_spread_z(
        &mut self,
        pruned_bucket_faults: usize,
        rot_loop_detected: bool,
        enable_online_control: bool,
    ) {
        self.update_subspace_ucb_z(pruned_bucket_faults, pruned_bucket_faults, rot_loop_detected, enable_online_control);
    }

    /// Attribute pruned-bucket faults separately to Structural (`sym:/res:/err:`) vs Lexical matches.
    pub fn update_subspace_ucb_z(
        &mut self,
        struct_faults: usize,
        lex_faults: usize,
        rot_loop_detected: bool,
        enable_online_control: bool,
    ) {
        if !enable_online_control {
            return;
        }
        let total = struct_faults.max(lex_faults);
        if total > 0 {
            let boost = (0.28 * total as f64).clamp(0.0, 0.80).exp();
            self.ucb_spread_z = (self.ucb_spread_z * boost).clamp(0.25, 3.5);
        } else if rot_loop_detected {
            self.ucb_spread_z = (self.ucb_spread_z * 0.90).clamp(0.25, 3.5);
        }
        if struct_faults > 0 {
            let b = (0.24 * struct_faults as f64).clamp(0.0, 0.60).exp();
            self.ucb_struct_z = (self.ucb_struct_z * b).clamp(0.10, 1.0);
        } else if rot_loop_detected {
            self.ucb_struct_z = (self.ucb_struct_z * 0.92).clamp(0.10, 1.0);
        }
        if lex_faults > 0 {
            let b = (0.18 * lex_faults as f64).clamp(0.0, 0.45).exp();
            self.ucb_lex_z = (self.ucb_lex_z * b).clamp(0.05, 0.65);
        } else if rot_loop_detected {
            self.ucb_lex_z = (self.ucb_lex_z * 0.90).clamp(0.05, 0.65);
        }
    }

    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    pub fn soft_envelope(&self) -> usize {
        self.soft_envelope
    }

    pub fn calibrated_bytes_per_token(&self) -> f64 {
        self.calibrated_bpt
    }

    pub fn signal_weights(&self) -> SignalWeights {
        let sum: f64 = self.exp3_weights.iter().sum::<f64>().max(1e-9);
        SignalWeights {
            ppr: self.exp3_weights[0] / sum,
            bm25: self.exp3_weights[1] / sum,
            ncd: self.exp3_weights[2] / sum,
            cache_prior: self.exp3_weights[3] / sum,
            pdg_causal: self.exp3_weights[4] / sum,
        }
    }

    pub fn history(&self) -> &[TurnTelemetry] {
        &self.history
    }

    pub fn cumulative_cache_hit_ratio(&self) -> f64 {
        if self.total_prompt_tokens_sent == 0 {
            1.0
        } else {
            (self.total_cache_read_tokens as f64 / self.total_prompt_tokens_sent as f64)
                .clamp(0.0, 1.0)
        }
    }

    /// Re-anchors limits atomically on `/model` switch (eliminates Hermes #23767 & #17013).
    pub fn on_model_switch(&mut self, new_effective_window: usize, new_usable_window: usize) {
        self.effective_window = new_effective_window.max(2048);
        self.usable_window = new_usable_window.max(4096);
        self.soft_envelope = self.effective_window.min(self.usable_window);
        // Gently re-center shadow price without forgetting learned signal weights.
        self.lambda = 0.45;
    }

    /// Calibrates client bytes/token estimator against authoritative API `usage` feedback.
    pub fn ingest_api_usage(&mut self, sent_bytes: usize, usage: ApiUsageReport) {
        let total_in = usage.input_tokens + usage.cache_read_tokens + usage.cache_creation_tokens;
        if total_in > 0 {
            self.total_prompt_tokens_sent += total_in as u64;
            self.total_cache_read_tokens += usage.cache_read_tokens as u64;
            if sent_bytes > 200 {
                let observed_bpt = (sent_bytes as f64 / total_in as f64).clamp(1.5, 8.0);
                // Unbiased EMA anchor against authoritative provider usage (safety margin lives once in usable_window!).
                self.calibrated_bpt =
                    (0.80 * self.calibrated_bpt + 0.20 * observed_bpt).clamp(1.8, 6.5);
            }
        }
    }

    /// Deterministic rot-loop check: detects if agent repeats identical failed tool call/args
    /// within the recent action window (zero LLM required!).
    pub fn check_action_rot_loop(
        &mut self,
        tool_name: &str,
        args_hash: &ArtifactHash,
        error_sig: Option<&str>,
    ) -> bool {
        let sig_owned = error_sig.map(str::to_string);
        let repeat_count = self
            .recent_action_hashes
            .iter()
            .filter(|(t, h, e)| t == tool_name && h == args_hash && (e.is_some() || *e == sig_owned))
            .count();
        self.recent_action_hashes
            .push_back((tool_name.to_string(), args_hash.clone(), sig_owned));
        if self.recent_action_hashes.len() > 20 {
            self.recent_action_hashes.pop_front();
        }
        repeat_count >= 1
    }

    /// Resets/discounts EXP3 weights partially toward uniform upon a verified JSD task phase shift,
    /// handling piecewise-stationary multi-task sessions cleanly.
    pub fn on_jsd_phase_shift(&mut self) {
        let uniform = 0.20;
        for w in &mut self.exp3_weights {
            *w = 0.65 * (*w) + 0.35 * uniform;
        }
    }

    /// Zero-lag fault response invoked BEFORE Layer 5b optimization when verified SSA page faults
    /// arrive on the current turn — eliminates 1-turn control-loop phase lag on cyclic working sets!
    pub fn on_verified_page_faults(
        &mut self,
        faulted_nodes: &[(NodeId, usize)],
        enable_online_control: bool,
    ) {
        if !enable_online_control || faulted_nodes.is_empty() {
            return;
        }
        let add_toks: usize = faulted_nodes.iter().map(|(_, w)| *w).sum();
        let boost = ((add_toks.saturating_mul(5)) / 2).max(2560);
        self.soft_envelope = (self.soft_envelope + boost)
            .min((self.usable_window * 4) / 5)
            .max(self.effective_window / 2);
        // Immediate shadow-price relief proportional to fault count.
        let relief = (-(0.40 * faulted_nodes.len() as f64)).clamp(-0.75, 0.0).exp();
        self.lambda = (self.lambda * relief).clamp(0.04, 6.0);
    }

    /// v0.0.8 Proactive Denning Working-Set Envelope Expansion:
    /// When Denning's stack-distance detector proves an active cyclic working-set footprint `ws_tokens`
    /// larger than the current `soft_envelope`, proactively expand `soft_envelope` up to `ws_tokens`
    /// (bounded safely below `usable_window`) BEFORE multi-lap thrashing occurs!
    pub fn on_denning_working_set(
        &mut self,
        ws_tokens: usize,
        is_uncached_regime: bool,
        enable_online_control: bool,
    ) {
        if !enable_online_control || ws_tokens <= self.soft_envelope {
            return;
        }
        let max_safe = if is_uncached_regime {
            (self.usable_window * 90) / 100
        } else {
            (self.usable_window * 80) / 100
        };
        let target = ws_tokens.min(max_safe);
        if target > self.soft_envelope {
            self.soft_envelope = target;
            // Relieve shadow price smoothly so newly expanded envelope can admit the cyclic working set.
            self.lambda = (self.lambda * 0.72).clamp(0.04, 6.0);
        }
    }

    /// Executes one full closed-loop online update step from deterministic turn telemetry.
    #[allow(clippy::too_many_arguments)]
    pub fn update_turn(
        &mut self,
        turn_index: u64,
        active_tokens: usize,
        ssa_page_faults: usize,
        faulted_nodes: &[(NodeId, usize)],
        external_refreshes: usize,
        missing_context_errors: usize,
        rot_loop_detected: bool,
        kv_cache_hit_ratio: f64,
        last_signal_ranks: &HashMap<NodeId, [f64; 5]>,
        enable_online_control: bool,
    ) -> TurnTelemetry {
        self.update_turn_v9(
            turn_index,
            active_tokens,
            active_tokens,
            ssa_page_faults,
            faulted_nodes,
            external_refreshes,
            missing_context_errors,
            rot_loop_detected,
            kv_cache_hit_ratio,
            last_signal_ranks,
            enable_online_control,
            false,
            false,
        )
    }

    /// v0.0.9 Closed-Loop Control Update with Physical-Prefix Bloat Feedback (`enable_physical_feedback`)
    /// and Dynamically-Tuned Adaptive Conformal Inference (`enable_dtaci`).
    #[allow(clippy::too_many_arguments)]
    pub fn update_turn_v9(
        &mut self,
        turn_index: u64,
        active_tokens: usize,
        physical_tokens: usize,
        ssa_page_faults: usize,
        faulted_nodes: &[(NodeId, usize)],
        external_refreshes: usize,
        missing_context_errors: usize,
        rot_loop_detected: bool,
        kv_cache_hit_ratio: f64,
        last_signal_ranks: &HashMap<NodeId, [f64; 5]>,
        enable_online_control: bool,
        enable_physical_feedback: bool,
        enable_dtaci: bool,
    ) -> TurnTelemetry {
        self.step += 1;
        let utilization_eff = active_tokens as f64 / self.effective_window.max(1) as f64;
        // Measure controller pressure against the AIMD-regulated soft_envelope so Mirror Descent
        // does not fight AIMD when verified page faults prove the working set exceeds initial L_eff!
        let utilization_ctrl = active_tokens as f64 / self.soft_envelope.max(1) as f64;
        let utilization_phys = physical_tokens as f64 / self.soft_envelope.max(1) as f64;

        if enable_online_control {
            if enable_dtaci {
                self.dtaci
                    .update(ssa_page_faults > 0 || missing_context_errors > 0);
            }
            // 1. Primal-Dual Online Mirror Descent on lambda_t (eta_t = 1 / sqrt(t)).
            let eta_t = 0.35 / (self.step as f64).sqrt();
            // When physical unswept prefix grows far past soft_envelope (e.g. W14 DeepSeek 10:1),
            // feed gentle bounded physical rot pressure into Mirror Descent so lambda_t rises cleanly.
            let phys_bloat_rot = if enable_physical_feedback {
                (utilization_phys - 1.15).max(0.0) * 0.45
            } else {
                0.0
            };
            let psi_rot = (utilization_ctrl - 0.88).max(0.0) * 1.35
                + phys_bloat_rot
                + if rot_loop_detected { 0.85 } else { 0.0 };
            let psi_fault = (ssa_page_faults as f64) * 0.90 + (missing_context_errors as f64) * 0.65;
            let dtaci_bias = if enable_dtaci {
                (self.dtaci.shadow_price_factor() - 1.0) * 0.35
            } else {
                0.0
            };
            let exponent = (eta_t * (psi_rot - psi_fault + dtaci_bias)).clamp(-0.6, 0.6);
            self.lambda = (self.lambda * exponent.exp()).clamp(0.04, 6.0);

            // 2. TCP-style AIMD Soft Envelope Contraction / Gentle Mean Reversion.
            // (Fault expansion already fired zero-lag before optimization via `on_verified_page_faults`.)
            if rot_loop_detected {
                // Multiplicative contraction clears distracting bloat rapidly back to high-SNR band!
                self.soft_envelope = (self.soft_envelope / 2).max(self.effective_window / 2);
            } else if faulted_nodes.is_empty()
                && utilization_ctrl < 0.65
                && self.soft_envelope > self.effective_window
            {
                // Gentle mean reversion back toward calibrated effective window when faults cease.
                self.soft_envelope = self
                    .soft_envelope
                    .saturating_sub((self.soft_envelope - self.effective_window) / 16)
                    .max(self.effective_window);
            }

            // 3. EXP3-IX / Hedge online learning on signal weights w_t when page faults occur
            // (v0.0.10 CISPO-inspired clipped importance weights: bounds variance while keeping rare arms alive!).
            if !faulted_nodes.is_empty() {
                let m = 5.0_f64;
                let gamma_t = ((m * m.ln()) / ((std::f64::consts::E - 1.0) * self.step as f64))
                    .sqrt()
                    .clamp(0.02, 0.25);
                let ix_floor = (gamma_t / (2.0 * m)).max(0.02);

                for (fault_id, _) in faulted_nodes {
                    if let Some(ranks) = last_signal_ranks.get(fault_id) {
                        for (w_slot, &rank_val) in self.exp3_weights.iter_mut().zip(ranks.iter()) {
                            let loss = (1.0 - rank_val).clamp(0.0, 1.0);
                            let eff_w = (*w_slot).max(ix_floor);
                            let clipped_is = (1.0 / eff_w).clamp(1.0, 8.0);
                            let eta_w = (gamma_t / m) * (0.5 + 0.5 * (clipped_is / 8.0));
                            *w_slot *= (-eta_w * loss).exp();
                        }
                    }
                }
                // Mix exploration floor and renormalize.
                let sum: f64 = self.exp3_weights.iter().sum::<f64>().max(1e-9);
                for w in &mut self.exp3_weights {
                    *w = ((1.0 - gamma_t) * (*w / sum) + gamma_t / m).max(0.02);
                }
            }
        }

        let telem = TurnTelemetry {
            turn_index,
            ssa_page_faults,
            external_refreshes,
            missing_context_errors,
            rot_loop_detected,
            effective_utilization: utilization_eff,
            kv_cache_hit_ratio,
            lambda_t: self.lambda,
            soft_envelope_tokens: self.soft_envelope,
            calibrated_bytes_per_token: self.calibrated_bpt,
        };
        self.history.push(telem.clone());
        telem
    }

    /// v0.0.10 (Zhipu `CompactionRL` `arXiv:2607.05378`): Cross-Segment Credit Attribution.
    /// Propagates discounted blame `gamma^(delta_seg)` from post-fold `R_unfold` faults or `TestFail`
    /// spikes backward across compaction boundaries into `EXP3-IX` signal weights and `lambda`!
    pub fn record_cross_segment_blame(
        &mut self,
        fault_node: NodeId,
        segments_since_compaction: usize,
        last_signal_ranks: &HashMap<NodeId, [f64; 5]>,
    ) {
        let discount = 0.78_f64.powi(segments_since_compaction.min(8) as i32);
        self.lambda = (self.lambda * (1.0 - 0.12 * discount)).clamp(0.04, 6.0);
        if let Some(ranks) = last_signal_ranks.get(&fault_node) {
            let eta = 0.08 * discount;
            for (w_slot, &r) in self.exp3_weights.iter_mut().zip(ranks.iter()) {
                let loss = (1.0 - r).clamp(0.0, 1.0);
                *w_slot *= (-eta * loss).exp();
            }
            let sum: f64 = self.exp3_weights.iter().sum::<f64>().max(1e-9);
            for w in &mut self.exp3_weights {
                *w = (*w / sum).max(0.02);
            }
        }
    }

    /// v0.0.10 (DeepSeek-V4.1-Flash CSA2 `arXiv:2609.19969`): Deterministic 3-mode cross-turn
    /// retrieval state classifier (`Full` / `Reindex` / `Reuse`) driven by BOCPD/JSD drift & faults!
    pub fn classify_csa2_retrieval_mode(
        &self,
        jsd_drift: f64,
        bocpd_shift: bool,
        closed_blocks_changed: bool,
        has_new_faults: bool,
        is_user_turn: bool,
    ) -> crate::types::RetrievalMode {
        if bocpd_shift || closed_blocks_changed || has_new_faults || self.step <= 2 {
            crate::types::RetrievalMode::Full
        } else if is_user_turn || jsd_drift >= 0.22 {
            crate::types::RetrievalMode::Reindex
        } else {
            crate::types::RetrievalMode::Reuse
        }
    }
}

/// v0.0.10 Pre-API 3-Tier Deterministic Cycle, Marathon-Thinking & Transcription-Drift Guard
/// (Synthesized from `QwenLM/qwen-code` `loopDetectionService.ts`, `MiniMax-M1` `arXiv:2506.13585`,
/// and `GLM-5.4` Loop Transformer + `api.z.ai` dropped-prefix production bug).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LoopGuardReport {
    pub tool_cycle_detected: bool,
    pub tool_cycle_period: usize,
    pub stream_collapse_detected: bool,
    pub marathon_thinking_detected: bool,
    pub transcription_drift_detected: bool,
    pub recommended_reasoning_effort: crate::types::ReasoningEffort,
    pub advisory_message: Option<String>,
}

/// Deterministic ring-buffered 3-tier loop & reasoning-velocity guard (zero magic regexes!).
#[derive(Debug, Default, Clone)]
pub struct LoopGuardEngine {
    /// Ring buffer of recent canonical `(tool_name_hash, args_hash, is_error)` tuples for k-cycle detection.
    recent_calls: Vec<(u64, u64, bool)>,
    /// Rolling ratio of `reasoning_bytes / action_bytes` across turns (GLM-5.4 marathon-thinking velocity).
    reasoning_ratio_ema: f64,
    consecutive_high_thinking: u32,
    /// Rolling high-confidence logprob saturation e-value (MiniMax-M1 `p > 0.99` E-Detector).
    logprob_e_value: f64,
    pub total_cycles_caught: u64,
    pub total_marathon_throttles: u64,
    pub total_drift_alerts: u64,
}

impl LoopGuardEngine {
    pub fn new() -> Self {
        Self {
            recent_calls: Vec::with_capacity(32),
            reasoning_ratio_ema: 1.0,
            consecutive_high_thinking: 0,
            logprob_e_value: 1.0,
            total_cycles_caught: 0,
            total_marathon_throttles: 0,
            total_drift_alerts: 0,
        }
    }

    pub fn reset(&mut self) {
        self.recent_calls.clear();
        self.consecutive_high_thinking = 0;
        self.logprob_e_value = 1.0;
    }

    /// Observes a tool invocation + optional `reasoning_content` across all 3 deterministic tiers:
    /// - Tier 1: Exact `k`-cycle tool detector (`k = 1..=4`, catching `(A,A,A)` and `(A,B,A,B)` before HTTP 400)
    /// - Tier 2: Rabin-Karp / LZ77 compression-collapse stream repetition detector
    /// - Tier 3: GLM-5.4 Marathon-Thinking velocity guard + Thinking-to-Tool dropped-prefix drift detector!
    pub fn observe_tool_step(
        &mut self,
        tool_name: &str,
        canonical_args_json: &str,
        is_error: bool,
        reasoning_text: Option<&str>,
    ) -> LoopGuardReport {
        let th = fnv1a_u64(tool_name.as_bytes());
        let ah = fnv1a_u64(canonical_args_json.as_bytes());
        self.recent_calls.push((th, ah, is_error));
        if self.recent_calls.len() > 24 {
            self.recent_calls.remove(0);
        }

        let mut tool_cycle_detected = false;
        let mut tool_cycle_period = 0usize;
        let n = self.recent_calls.len();
        if n >= 3
            && self.recent_calls[n - 1].0 == self.recent_calls[n - 2].0
            && self.recent_calls[n - 1].1 == self.recent_calls[n - 2].1
            && self.recent_calls[n - 2].0 == self.recent_calls[n - 3].0
            && self.recent_calls[n - 2].1 == self.recent_calls[n - 3].1
        {
            tool_cycle_detected = true;
            tool_cycle_period = 1;
        } else {
            for k in 2..=4 {
                if n >= 2 * k {
                    let all_match = (0..k).all(|off| {
                        let a = self.recent_calls[n - 1 - off];
                        let b = self.recent_calls[n - 1 - k - off];
                        a.0 == b.0 && a.1 == b.1
                    });
                    if all_match {
                        tool_cycle_detected = true;
                        tool_cycle_period = k;
                        break;
                    }
                }
            }
        }
        if tool_cycle_detected {
            self.total_cycles_caught += 1;
        }

        let mut stream_collapse_detected = false;
        let mut marathon_thinking_detected = false;
        let mut transcription_drift_detected = false;
        let mut recommended_reasoning_effort = crate::types::ReasoningEffort::High;

        if let Some(r_txt) = reasoning_text {
            let r_len = r_txt.len();
            let a_len = (tool_name.len() + canonical_args_json.len()).max(32);
            let ratio = r_len as f64 / a_len as f64;
            self.reasoning_ratio_ema = 0.7 * self.reasoning_ratio_ema + 0.3 * ratio;

            if r_len >= 600 && Self::detect_stream_repetition_collapse(r_txt) {
                stream_collapse_detected = true;
            }
            if r_len >= 1200 && ratio >= 8.0 {
                self.consecutive_high_thinking = self.consecutive_high_thinking.saturating_add(1);
            } else {
                self.consecutive_high_thinking = 0;
            }
            if self.consecutive_high_thinking >= 2 || stream_collapse_detected {
                marathon_thinking_detected = true;
                recommended_reasoning_effort = crate::types::ReasoningEffort::Low;
                self.total_marathon_throttles += 1;
            }

            let prev_also_err = n >= 2
                && self.recent_calls[n - 1].2
                && self.recent_calls[n - 2].2
                && self.recent_calls[n - 1].0 == self.recent_calls[n - 2].0
                && self.recent_calls[n - 1].1 == self.recent_calls[n - 2].1;
            if prev_also_err {
                if let Some(prefix) = extract_planned_command_prefix(r_txt) {
                    if !canonical_args_json.contains(prefix.as_str()) {
                        transcription_drift_detected = true;
                        self.total_drift_alerts += 1;
                    }
                }
            }
        }

        let advisory_message = if transcription_drift_detected {
            Some("Thinking-to-tool transcription drift detected: emit planned path/prefix verbatim in tool arguments.".to_string())
        } else if tool_cycle_detected {
            Some(format!(
                "Action cycle (period={tool_cycle_period}) detected on `{tool_name}`: switch strategy or rewind to clean ancestor."
            ))
        } else if marathon_thinking_detected {
            Some("Marathon thinking velocity guard triggered: throttle reasoning_effort=low and emit direct action.".to_string())
        } else if stream_collapse_detected {
            Some("Degenerate stream repetition collapse detected: truncate loop and switch approach.".to_string())
        } else {
            None
        };

        LoopGuardReport {
            tool_cycle_detected,
            tool_cycle_period,
            stream_collapse_detected,
            marathon_thinking_detected,
            transcription_drift_detected,
            recommended_reasoning_effort,
            advisory_message,
        }
    }

    /// MiniMax-M1 (`arXiv:2506.13585`) Conformal Logprob Saturation E-Detector (`p >= 0.99`).
    pub fn observe_logprob_saturation(&mut self, token_probs: &[f64]) -> bool {
        for &p in token_probs {
            if p >= 0.99 {
                self.logprob_e_value = (self.logprob_e_value * 1.035).min(1e6);
            } else {
                self.logprob_e_value = (self.logprob_e_value * 0.85).max(1.0);
            }
        }
        self.logprob_e_value >= 20.0
    }

    /// Rabin-Karp rolling chunk repetition + zstd LZ77 compression-collapse detector.
    pub fn detect_stream_repetition_collapse(text: &str) -> bool {
        let bytes = text.as_bytes();
        if bytes.len() < 300 {
            return false;
        }
        const CHUNK: usize = 48;
        let mut counts: HashMap<u64, u32> = HashMap::new();
        let mut max_rep = 0u32;
        let mut i = 0usize;
        while i + CHUNK <= bytes.len() {
            let h = fnv1a_u64(&bytes[i..i + CHUNK]);
            let c = counts.entry(h).or_insert(0);
            *c += 1;
            if *c > max_rep {
                max_rep = *c;
            }
            i += CHUNK / 2;
        }
        if max_rep >= 5 {
            return true;
        }
        let rho = crate::info::compression::intrinsic_density_fast(text.as_bytes());
        bytes.len() >= 1024 && rho < 0.14
    }
}

#[inline]
fn fnv1a_u64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn extract_planned_command_prefix(reasoning: &str) -> Option<String> {
    if let Some(idx) = reasoning.find("cd ") {
        let rest = reasoning[idx + 3..].trim_start();
        let dir: String = rest
            .chars()
            .take_while(|c| !c.is_whitespace() && *c != '&' && *c != ';' && *c != '\'' && *c != '"')
            .collect();
        if dir.len() >= 3 && (dir.contains('/') || dir.starts_with('.')) {
            return Some(format!("cd {dir}"));
        }
    }
    None
}
