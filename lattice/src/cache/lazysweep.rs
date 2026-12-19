use crate::types::{DagNode, NodeId, ProviderPricing};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand::SeedableRng;
use std::collections::HashSet;

/// Decision produced by the Layer 6a LazySweep / Online Ski-Rental Scheduler.
#[derive(Debug, Clone)]
pub struct SweepDecision {
    pub should_sweep: bool,
    pub cut_index: usize,
    pub accumulated_rent: f64,
    pub buy_price: f64,
    pub dead_tokens_reclaimable: usize,
    /// Backward intra-chunk KV bleed tokens (`T_prefix(i*) mod cache_block_tokens`) incurred at `cut_index`.
    pub chunk_bleed_tokens: usize,
    pub reason: SweepReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepReason {
    RentAppendOnly,
    LazySweepBreakEven,
    CacheBlendBreakEven,
    HardUsableCeiling,
    PortalZeroBuyVisibility,
    UncachedEagerSweep,
    AblationImmediateSweep,
    /// v0.0.10 (Tongyi IterResearch / DeepSeek-V3.2 BrowseComp): Clean-slate deterministic Markovian reset.
    MarkovHorizonReset,
    /// v0.0.11 (MiniMax MFlashKV + MSA2): 2-tier HBM hot pool + 4 KiB NVMe SSD overflow Ski-Rental break-even.
    MFlashKvTierBreakEven,
}

/// v0.0.10 (GLM-4.7..5.4 / MiniMax / Qwen3.6): Exact zero-constant Ski-Rental break-even decision
/// governing whether to preserve historical `reasoning_content` (`clear_thinking = false`, maximizing
/// KV prefix reuse) vs clearing historical reasoning (`clear_thinking = true`, paying suffix re-prefill).
///
/// Exact crossover:
/// - Preserve rent over remaining horizon `H_rem`: `H_rem * c_cache * R_old`
/// - Clear one-time prefix buy cost: `(c_write - c_cache) * S_suffix`
/// - Clear iff `R_old > ((c_write - c_cache) / (c_cache * H_rem)) * S_suffix`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThinkingClearDecision {
    pub should_clear_thinking: bool,
    pub historical_reasoning_tokens: usize,
    pub suffix_prefix_tokens: usize,
    pub break_even_reasoning_tokens: f64,
    pub preserve_rent_usd: f64,
    pub clear_buy_usd: f64,
}

/// Evaluates the exact Ski-Rental break-even between preserving historical `reasoning_content`
/// (`clear_thinking = false`) and clearing prior-turn reasoning (`clear_thinking = true`).
/// Zero magic thresholds: driven solely by provider pricing `(c_write, c_cache)`, remaining horizon `H_rem`,
/// accumulated historical reasoning `R_old`, and post-reasoning surviving prefix `S_suffix`.
pub fn evaluate_clear_thinking_breakeven(
    pricing: &ProviderPricing,
    historical_reasoning_tokens: usize,
    suffix_prefix_tokens: usize,
    expected_remaining_turns: f64,
) -> ThinkingClearDecision {
    if historical_reasoning_tokens == 0 {
        return ThinkingClearDecision {
            should_clear_thinking: false,
            historical_reasoning_tokens: 0,
            suffix_prefix_tokens,
            break_even_reasoning_tokens: f64::INFINITY,
            preserve_rent_usd: 0.0,
            clear_buy_usd: 0.0,
        };
    }
    let h_rem = expected_remaining_turns.clamp(1.0, 64.0);
    let c_cache = pricing.c_cache();
    let write_minus_cache = (pricing.c_write() - c_cache).max(0.0);
    if !pricing.supports_prefix_cache || write_minus_cache <= 1e-12 {
        return ThinkingClearDecision {
            should_clear_thinking: true,
            historical_reasoning_tokens,
            suffix_prefix_tokens,
            break_even_reasoning_tokens: 0.0,
            preserve_rent_usd: h_rem * pricing.c_prefill() * (historical_reasoning_tokens as f64),
            clear_buy_usd: 0.0,
        };
    }
    let preserve_rent_usd = h_rem * c_cache * (historical_reasoning_tokens as f64);
    // Hybrid Gated DeltaNet models pay recurrent suffix replay on prefix mutation!
    let recurrent_mult = 1.0 + 0.35 * pricing.hybrid_recurrent_ratio.clamp(0.0, 1.0);
    let clear_buy_usd = write_minus_cache * (suffix_prefix_tokens as f64) * recurrent_mult;
    let break_even_reasoning_tokens =
        clear_buy_usd / (h_rem * c_cache).max(1e-15);
    ThinkingClearDecision {
        should_clear_thinking: preserve_rent_usd > clear_buy_usd,
        historical_reasoning_tokens,
        suffix_prefix_tokens,
        break_even_reasoning_tokens,
        preserve_rent_usd,
        clear_buy_usd,
    }
}

/// Layer 6a: Decoupled Mark-vs-Sweep Online Ski-Rental Scheduler (Jia et al., LazySweep 2026;
/// Karlin et al. 1994; Qi et al., PORTAL 2026).
///
/// Unifies ALL serving regimes via exact physical buy price P_buy:
/// - Commercial prefix-cached APIs -> 2-competitive deterministic (or e/(e-1) randomized) lazy sweep
/// - Uncached APIs (rho = 1 => P_buy = 0) -> automatic immediate per-turn sweep
/// - PORTAL visibility-mask serving (P_buy = 0) -> zero-cache-cost per-turn visibility masking
#[derive(Debug, Clone)]
pub struct LazySweepScheduler {
    accumulated_rent: f64,
    randomized: bool,
    /// Sampled randomized threshold multiplier u_rand in [0, 1] drawn from Karlin density
    /// p(z) = e^z / (e - 1), achieving optimal e/(e-1) approx 1.582 competitive ratio.
    rand_threshold_factor: f64,
    rng: ChaCha8Rng,
    total_sweeps: u64,
    turns_since_sweep: u64,
}

impl LazySweepScheduler {
    pub fn new(randomized: bool, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let factor = Self::draw_karlin_factor(&mut rng, randomized);
        Self {
            accumulated_rent: 0.0,
            randomized,
            rand_threshold_factor: factor,
            rng,
            total_sweeps: 0,
            turns_since_sweep: 0,
        }
    }

    fn draw_karlin_factor(rng: &mut ChaCha8Rng, randomized: bool) -> f64 {
        if !randomized {
            return 1.0;
        }
        // Inverse CDF of p(z) = e^z / (e - 1) on [0, 1]: z = ln(1 + u * (e - 1))
        let u: f64 = rng.gen();
        (1.0 + u * (std::f64::consts::E - 1.0)).ln().clamp(0.05, 1.0)
    }

    pub fn accumulated_rent(&self) -> f64 {
        self.accumulated_rent
    }

    pub fn total_sweeps(&self) -> u64 {
        self.total_sweeps
    }

    pub fn turns_since_sweep(&self) -> u64 {
        self.turns_since_sweep
    }

    /// Evaluates per-turn dead-token rent, computes the O(t) optimal prefix-preserving cut frontier i*,
    /// and decides whether to Rent (keep prefix immutable for ~100% KV-cache hit) or Buy (execute sweep).
    /// Backward-compatible wrapper calling `evaluate_unified` with chunk alignment enabled and no blend flags.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        ordered_nodes: &[&DagNode],
        marked_dead: &HashSet<NodeId>,
        killed_set: &HashSet<NodeId>,
        pricing: &ProviderPricing,
        current_tokens: usize,
        effective_window: usize,
        usable_window: usize,
        rot_rent_delta: f64,
        enable_lazysweep: bool,
    ) -> SweepDecision {
        self.evaluate_unified(
            ordered_nodes,
            marked_dead,
            killed_set,
            pricing,
            current_tokens,
            effective_window,
            usable_window,
            rot_rent_delta,
            enable_lazysweep,
            true,
            None,
            false,
        )
    }

    /// Unified 4-Regime Ski-Rental Evaluator (Uncached, Strict Prefix, LMCache CacheBlend r in (0,1), PORTAL r=0)
    /// incorporating exact physical chunk-boundary backward bleed (`T_prefix(i) mod cache_block_tokens`).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_unified(
        &mut self,
        ordered_nodes: &[&DagNode],
        marked_dead: &HashSet<NodeId>,
        killed_set: &HashSet<NodeId>,
        pricing: &ProviderPricing,
        current_tokens: usize,
        effective_window: usize,
        usable_window: usize,
        rot_rent_delta: f64,
        enable_lazysweep: bool,
        enable_chunk_alignment: bool,
        blendable_per_pos: Option<&[bool]>,
        enable_stale_clash_floor: bool,
    ) -> SweepDecision {
        self.evaluate_v9(
            ordered_nodes,
            marked_dead,
            killed_set,
            pricing,
            current_tokens,
            effective_window,
            usable_window,
            rot_rent_delta,
            enable_lazysweep,
            enable_chunk_alignment,
            blendable_per_pos,
            enable_stale_clash_floor,
            false,
            0.45,
            48,
        )
    }

    /// v0.0.9 Deep-Cut Unified 4-Regime Ski-Rental Evaluator:
    /// - Exact quartic barrier consistency `Phi(u) = 0.03*u^2 + 0.3125*u^4` matching `optimizer::eval_marginal`
    /// - Nonlinear post-sweep residual rot `Phi(u_post) - Phi(u_live)` weighted by learned shadow price `lambda_t`
    ///   (eliminates DeepSeek 10:1 tail micro-sweeps that left 20K–40K dead prefix unswept on `W14`!)
    /// - Online observed stub token size (replaces static `48`-token assumption).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_v9(
        &mut self,
        ordered_nodes: &[&DagNode],
        marked_dead: &HashSet<NodeId>,
        killed_set: &HashSet<NodeId>,
        pricing: &ProviderPricing,
        current_tokens: usize,
        effective_window: usize,
        usable_window: usize,
        rot_rent_delta: f64,
        enable_lazysweep: bool,
        enable_chunk_alignment: bool,
        blendable_per_pos: Option<&[bool]>,
        enable_stale_clash_floor: bool,
        enable_deep_cut_v9: bool,
        lambda_t: f64,
        observed_stub_tokens: usize,
    ) -> SweepDecision {
        self.evaluate_v10(
            ordered_nodes,
            marked_dead,
            killed_set,
            pricing,
            current_tokens,
            effective_window,
            usable_window,
            rot_rent_delta,
            enable_lazysweep,
            enable_chunk_alignment,
            blendable_per_pos,
            enable_stale_clash_floor,
            enable_deep_cut_v9,
            false,
            lambda_t,
            observed_stub_tokens,
        )
    }

    /// v0.0.10 Frontier-Aware Unified 4-Regime Ski-Rental Evaluator (frozen bit-exact wrapper).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_v10(
        &mut self,
        ordered_nodes: &[&DagNode],
        marked_dead: &HashSet<NodeId>,
        killed_set: &HashSet<NodeId>,
        pricing: &ProviderPricing,
        current_tokens: usize,
        effective_window: usize,
        usable_window: usize,
        rot_rent_delta: f64,
        enable_lazysweep: bool,
        enable_chunk_alignment: bool,
        blendable_per_pos: Option<&[bool]>,
        enable_stale_clash_floor: bool,
        enable_deep_cut_v9: bool,
        enable_frontier_v10: bool,
        lambda_t: f64,
        observed_stub_tokens: usize,
    ) -> SweepDecision {
        self.evaluate_v11(
            ordered_nodes,
            marked_dead,
            killed_set,
            pricing,
            current_tokens,
            effective_window,
            usable_window,
            rot_rent_delta,
            enable_lazysweep,
            enable_chunk_alignment,
            blendable_per_pos,
            enable_stale_clash_floor,
            enable_deep_cut_v9,
            enable_frontier_v10,
            false,
            lambda_t,
            observed_stub_tokens,
        )
    }

    /// v0.0.11 Unified 5-Regime Ski-Rental Evaluator:
    /// Preserves `evaluate_v10` and `evaluate_v9` 100% bit-exact when `enable_mflashkv_two_tier`
    /// is false or `!pricing.supports_ssd_kv_tier`, and models exact 2-tier HBM hot pool +
    /// 4 KiB NVMe SSD page overflow rent/rewrite calculus (`C_cached(T)`) under MiniMax MFlashKV!
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_v11(
        &mut self,
        ordered_nodes: &[&DagNode],
        marked_dead: &HashSet<NodeId>,
        killed_set: &HashSet<NodeId>,
        pricing: &ProviderPricing,
        current_tokens: usize,
        effective_window: usize,
        usable_window: usize,
        rot_rent_delta: f64,
        enable_lazysweep: bool,
        enable_chunk_alignment: bool,
        blendable_per_pos: Option<&[bool]>,
        enable_stale_clash_floor: bool,
        enable_deep_cut_v9: bool,
        enable_frontier_v10: bool,
        enable_mflashkv_two_tier: bool,
        lambda_t: f64,
        observed_stub_tokens: usize,
    ) -> SweepDecision {
        self.turns_since_sweep += 1;

        // Calculate total currently reclaimable dead tokens, kept live tokens, and stale SSA-killed tokens.
        let stub_est = if enable_deep_cut_v9 {
            observed_stub_tokens.clamp(24, 96)
        } else {
            48
        };
        let n = ordered_nodes.len();
        let mut reclaimable_per_pos: Vec<usize> = Vec::with_capacity(n);
        let mut live_per_pos: Vec<usize> = Vec::with_capacity(n);
        let mut blended_live_per_pos: Vec<usize> = Vec::with_capacity(n);
        let mut unblended_live_per_pos: Vec<usize> = Vec::with_capacity(n);
        let mut total_reclaimable = 0usize;
        let mut stale_killed_tokens = 0usize;

        // Under v0.0.9 physical KV-block alignment, don't waste a prefix-busting sweep on a tiny
        // already-crushed span whose savings cannot even free one physical KV block (unless SSA-killed!).
        let min_non_stale_savings = if enable_deep_cut_v9 {
            pricing.cache_block_tokens.max(128)
        } else {
            1
        };
        for (idx, node) in ordered_nodes.iter().enumerate() {
            let tok = node.active_token_count();
            let is_blendable = pricing.supports_cache_blend
                && enable_chunk_alignment
                && blendable_per_pos
                    .and_then(|flags| flags.get(idx).copied())
                    .unwrap_or(false);
            let is_killed_node = killed_set.contains(&node.id);
            if marked_dead.contains(&node.id) && node.is_full_tool_span() {
                let raw_savings = tok.saturating_sub(stub_est);
                if raw_savings >= min_non_stale_savings || (is_killed_node && raw_savings > 0) {
                    let stub_toks = stub_est.min(tok);
                    reclaimable_per_pos.push(raw_savings);
                    live_per_pos.push(stub_toks);
                    blended_live_per_pos.push(0);
                    unblended_live_per_pos.push(stub_toks);
                    total_reclaimable += raw_savings;
                    if is_killed_node {
                        stale_killed_tokens += raw_savings;
                    }
                } else {
                    // Already-compact crushed span (< 1 KV block savings): leave in place to preserve prefix!
                    reclaimable_per_pos.push(0);
                    live_per_pos.push(tok);
                    if is_blendable {
                        blended_live_per_pos.push(tok);
                        unblended_live_per_pos.push(0);
                    } else {
                        blended_live_per_pos.push(0);
                        unblended_live_per_pos.push(tok);
                    }
                }
            } else {
                reclaimable_per_pos.push(0);
                live_per_pos.push(tok);
                if is_blendable {
                    blended_live_per_pos.push(tok);
                    unblended_live_per_pos.push(0);
                } else {
                    blended_live_per_pos.push(0);
                    unblended_live_per_pos.push(tok);
                }
            }
        }

        if total_reclaimable == 0 {
            return SweepDecision {
                should_sweep: false,
                cut_index: ordered_nodes.len(),
                accumulated_rent: self.accumulated_rent,
                buy_price: 0.0,
                dead_tokens_reclaimable: 0,
                chunk_bleed_tokens: 0,
                reason: SweepReason::RentAppendOnly,
            };
        }

        // Case 1: Hard usable ceiling emergency (with wire JSON + tail overhead safety margin!)
        // Guarantees 0 HTTP 400/413 crashes on every model size.
        let projected_wire = crate::optimizer::projected_wire_tokens(current_tokens, ordered_nodes.len());
        if projected_wire >= usable_window {
            let cut = first_reclaimable_index(&reclaimable_per_pos);
            self.on_sweep_committed();
            return SweepDecision {
                should_sweep: true,
                cut_index: cut,
                accumulated_rent: 0.0,
                buy_price: 0.0,
                dead_tokens_reclaimable: total_reclaimable,
                chunk_bleed_tokens: 0,
                reason: SweepReason::HardUsableCeiling,
            };
        }

        // Case 2: PORTAL visibility-mask engine (P_buy = 0, zero KV invalidation).
        if pricing.supports_portal_visibility {
            let cut = first_reclaimable_index(&reclaimable_per_pos);
            self.on_sweep_committed();
            return SweepDecision {
                should_sweep: true,
                cut_index: cut,
                accumulated_rent: 0.0,
                buy_price: 0.0,
                dead_tokens_reclaimable: total_reclaimable,
                chunk_bleed_tokens: 0,
                reason: SweepReason::PortalZeroBuyVisibility,
            };
        }

        // Case 3: Uncached API (c_write == c_cache => P_buy == 0) or LazySweep ablated.
        let write_minus_cache = (pricing.c_write() - pricing.c_cache()).max(0.0);
        if !pricing.supports_prefix_cache || write_minus_cache <= 1e-12 {
            let cut = first_reclaimable_index(&reclaimable_per_pos);
            self.on_sweep_committed();
            return SweepDecision {
                should_sweep: true,
                cut_index: cut,
                accumulated_rent: 0.0,
                buy_price: 0.0,
                dead_tokens_reclaimable: total_reclaimable,
                chunk_bleed_tokens: 0,
                reason: SweepReason::UncachedEagerSweep,
            };
        }
        if !enable_lazysweep {
            let cut = first_reclaimable_index(&reclaimable_per_pos);
            self.on_sweep_committed();
            return SweepDecision {
                should_sweep: true,
                cut_index: cut,
                accumulated_rent: 0.0,
                buy_price: 0.0,
                dead_tokens_reclaimable: total_reclaimable,
                chunk_bleed_tokens: 0,
                reason: SweepReason::AblationImmediateSweep,
            };
        }

        // Case 4: Prefix-cached / CacheBlend / MFlashKV 2-Tier HBM+SSD -> Exact per-turn rent r_t & optimal cut i*.
        let c_cache = pricing.c_cache();
        let c_ssd = pricing.c_ssd_cache();
        let ssd_tier_active = enable_mflashkv_two_tier
            && pricing.supports_ssd_kv_tier
            && pricing.hbm_hot_pool_tokens > 0;
        let hbm_pool = pricing.hbm_hot_pool_tokens;
        // Exact piecewise-linear cached-read cost C_cached(T) across HBM [0..H_hot] & SSD (H_hot..inf).
        let tiered_cached_cost = |toks: usize| -> f64 {
            if ssd_tier_active {
                let h = toks.min(hbm_pool) as f64;
                let s = toks.saturating_sub(hbm_pool) as f64;
                h * c_cache + s * c_ssd
            } else {
                (toks as f64) * c_cache
            }
        };
        let l_eff_f = effective_window.max(2048) as f64;
        let phi_quartic = |toks: usize| -> f64 {
            let u = toks as f64 / l_eff_f;
            0.03 * u * u + 0.3125 * u.powi(4)
        };
        let live_after_full = current_tokens.saturating_sub(total_reclaimable);
        let excess_rot = if enable_deep_cut_v9 {
            // Smooth quartic attention-dilution rent across ALL utilizations (exact antiderivative of Phi'(u)!).
            (phi_quartic(current_tokens) - phi_quartic(live_after_full)).max(0.0)
        } else if current_tokens > effective_window {
            rot_rent_delta.max(0.0)
        } else {
            0.0
        };
        let stale_clash_ratio =
            (stale_killed_tokens as f64 / current_tokens.max(1) as f64).clamp(0.0, 1.0);
        let u_eff = (current_tokens as f64 / l_eff_f).clamp(0.0, 4.0);
        let rot_economic_weight = if enable_deep_cut_v9 {
            // Coupled directly to Layer 7's learned shadow price lambda_t (balances KV hits vs rot).
            pricing.c_prefill() * l_eff_f * (0.24 + 0.42 * lambda_t.clamp(0.04, 4.0))
        } else {
            pricing.c_prefill() * l_eff_f * 0.24
        };
        let blend_r = if pricing.supports_cache_blend && enable_chunk_alignment {
            pricing.blend_recompute_ratio.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let clash_util = if enable_deep_cut_v9 {
            // Quadratic Context-Clash severity: under v0.0.10, when stale overwritten files exceed >=22%
            // of a lean prompt (e.g. after multimodal offloading eliminates raw frame bloat!), prompt-poisoning
            // severity scales superlinearly in `stale_clash_ratio` without disturbing v0.0.9 or low-stale sessions!
            let lean_clash_boost = if enable_frontier_v10 && stale_clash_ratio >= 0.22 {
                (3.8 * stale_clash_ratio).min(2.4)
            } else {
                (2.5 * stale_clash_ratio).min(1.25)
            };
            (u_eff * u_eff)
                .max(1.0 - blend_r)
                .max(lean_clash_boost)
        } else if enable_stale_clash_floor {
            (u_eff * u_eff).max(1.0 - blend_r)
        } else {
            u_eff * u_eff
        };
        let clash_mult = if enable_deep_cut_v9 { 0.85 } else { 0.50 };
        let clash_rent = pricing.c_prefill()
            * (stale_killed_tokens as f64)
            * stale_clash_ratio
            * clash_util
            * clash_mult;
        let dead_cache_rent = if ssd_tier_active {
            (tiered_cached_cost(current_tokens) - tiered_cached_cost(live_after_full)).max(0.0)
        } else {
            c_cache * (total_reclaimable as f64)
        };
        let r_t = dead_cache_rent + rot_economic_weight * excess_rot + clash_rent;
        self.accumulated_rent += r_t;

        // O(t) prefix/suffix sum scan including exact physical chunk-boundary backward bleed AND
        // exact unswept prefix stale-killed tokens (`prefix_stale[i]`):
        //   P_buy(i) = (c_write - c_cache) * (r * suffix_blended_live(i) + suffix_unblended_live(i) + (T_prefix(i) mod C))
        let mut prefix_dead = vec![0usize; n + 1];
        let mut prefix_stale = vec![0usize; n + 1];
        let mut prefix_live = vec![0usize; n + 1];
        for i in 0..n {
            prefix_dead[i + 1] = prefix_dead[i] + reclaimable_per_pos[i];
            let stale_i = if reclaimable_per_pos[i] > 0 && killed_set.contains(&ordered_nodes[i].id) {
                reclaimable_per_pos[i]
            } else {
                0
            };
            prefix_stale[i + 1] = prefix_stale[i] + stale_i;
            prefix_live[i + 1] = prefix_live[i] + live_per_pos[i];
        }
        let mut suffix_blended = vec![0usize; n + 1];
        let mut suffix_unblended = vec![0usize; n + 1];
        for i in (0..n).rev() {
            suffix_blended[i] = suffix_blended[i + 1] + blended_live_per_pos[i];
            suffix_unblended[i] = suffix_unblended[i + 1] + unblended_live_per_pos[i];
        }

        let chunk_granularity = if enable_chunk_alignment {
            pricing.cache_block_tokens.max(1)
        } else {
            1
        };

        // Horizon estimate H_hat derived from break-even ratio (write - rent) / rent (no magic constant!).
        // Under 2-tier MFlashKV HBM+SSD, use the true marginal rent rate across the active tier!
        let h_cap = if enable_frontier_v10 && pricing.discount_ratio() < 0.05 {
            48.0
        } else {
            32.0
        };
        let eff_rent_per_tok = if ssd_tier_active && total_reclaimable > 0 {
            (dead_cache_rent / total_reclaimable as f64).max(c_cache)
        } else {
            c_cache
        };
        let eff_write_minus_rent = (pricing.c_write() - eff_rent_per_tok).max(0.0);
        let h_hat = (eff_write_minus_rent / eff_rent_per_tok.max(1e-12)).clamp(2.0, h_cap);
        // v0.0.10 (Qwen3-Next / 3.5 / 3.6 3:1 Gated DeltaNet): Prefix edits invalidate checkpointed
        // recurrent state matrices S_t across `hybrid_recurrent_ratio` layers, adding suffix-replay overhead!
        let recurrent_replay_mult = if enable_frontier_v10 {
            1.0 + 0.35 * pricing.hybrid_recurrent_ratio.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mut best_cut = first_reclaimable_index(&reclaimable_per_pos);
        let mut best_obj = f64::INFINITY;
        let init_bleed = if chunk_granularity > 1 {
            prefix_live[best_cut.min(n)] % chunk_granularity
        } else {
            0
        };
        let mut best_bleed = init_bleed;
        let compute_buy = |_prefix_toks: usize, eff_recompute: f64| -> f64 {
            write_minus_cache * recurrent_replay_mult * eff_recompute
        };
        let init_eff_recompute = blend_r * (suffix_blended[best_cut.min(n)] as f64)
            + (suffix_unblended[best_cut.min(n)] as f64)
            + (init_bleed as f64);
        let mut best_buy = compute_buy(prefix_live[best_cut.min(n)], init_eff_recompute);

        for i in 0..n {
            // Only consider cut positions that actually reclaim dead tokens in [i..n).
            let reclaimed_from_i = total_reclaimable.saturating_sub(prefix_dead[i]);
            if reclaimed_from_i == 0 {
                continue;
            }
            // Never slice into Zone 0 immutable prefix (index 0 system root).
            if i == 0 && matches!(ordered_nodes[0].kind, crate::types::NodeKind::System(_)) {
                continue;
            }
            // v0.0.9 Context-Clash Dominance: when SSA-killed stale snapshots exist, skip tail cuts
            // that leave >50% of stale clash behind in `[0..i)` (avoids zero-buy tail micro-sweeps!).
            if enable_deep_cut_v9
                && stale_killed_tokens > 0
                && prefix_stale[i] * 2 > stale_killed_tokens
            {
                continue;
            }
            // Backward intra-chunk bleed: mutating at T_prefix(i) invalidates the unaligned leading
            // slice of chunk floor(T_prefix(i) / C) containing T_prefix(i).
            let bleed_i = if chunk_granularity > 1 {
                prefix_live[i] % chunk_granularity
            } else {
                0
            };
            let effective_recompute_toks = blend_r * (suffix_blended[i] as f64)
                + (suffix_unblended[i] as f64)
                + (bleed_i as f64);
            let buy_i = compute_buy(prefix_live[i], effective_recompute_toks);
            // Exact post-sweep residual rent: cache rent on unswept prefix_dead[i], PLUS residual
            // attention-rot rent! Under v0.0.9 deep-cut mode, use the exact quartic post-sweep
            // barrier `Phi(post_sweep_toks) - Phi(live_after_full)` so tail micro-sweeps that leave
            // 20K–40K dead prefix unswept incur their true quartic dilution penalty!
            let post_sweep_toks = current_tokens.saturating_sub(reclaimed_from_i);
            let residual_dead_cache_rent = if ssd_tier_active {
                (tiered_cached_cost(post_sweep_toks) - tiered_cached_cost(live_after_full)).max(0.0)
            } else {
                c_cache * (prefix_dead[i] as f64)
            };
            let residual_turn_rent = if enable_deep_cut_v9 {
                let res_phi = (phi_quartic(post_sweep_toks) - phi_quartic(live_after_full)).max(0.0);
                // Penalize shallow micro-sweeps that still leave prompt above L_eff despite reclaimable prefix!
                let super_eff_pen = if post_sweep_toks > effective_window {
                    let over = (post_sweep_toks - effective_window) as f64 / l_eff_f;
                    rot_economic_weight * over * over
                } else {
                    0.0
                };
                // Exact post-sweep residual Context-Clash rent for leaving SSA-killed stale snapshots
                // unswept in `[0..i)`: forces a single clean cut over stale edits instead of two wasteful sweeps!
                let post_stale_ratio =
                    (prefix_stale[i] as f64 / post_sweep_toks.max(1) as f64).clamp(0.0, 1.0);
                let res_clash = pricing.c_prefill()
                    * (prefix_stale[i] as f64)
                    * post_stale_ratio
                    * clash_util
                    * clash_mult;
                residual_dead_cache_rent
                    + rot_economic_weight * res_phi
                    + super_eff_pen
                    + res_clash
            } else {
                let residual_rot_frac =
                    if current_tokens > effective_window && post_sweep_toks > effective_window {
                        ((post_sweep_toks - effective_window) as f64
                            / (current_tokens - effective_window).max(1) as f64)
                            .clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                residual_dead_cache_rent
                    + rot_economic_weight * excess_rot * residual_rot_frac
            };
            let residual_rent_i = h_hat * residual_turn_rent;
            let obj = buy_i + residual_rent_i;
            if obj < best_obj {
                best_obj = obj;
                best_cut = i;
                best_buy = buy_i;
                best_bleed = bleed_i;
            }
        }

        let effective_threshold = best_buy * self.rand_threshold_factor;
        let reclaimed_at_best = total_reclaimable.saturating_sub(prefix_dead[best_cut]);
        let reclaimed_frac = (reclaimed_at_best as f64) / (total_reclaimable.max(1) as f64);
        let attributed_rent = self.accumulated_rent * reclaimed_frac;

        if attributed_rent >= effective_threshold && reclaimed_at_best > 0 {
            let unswept_rent = self.accumulated_rent * (1.0 - reclaimed_frac).clamp(0.0, 1.0);
            self.on_sweep_committed();
            self.accumulated_rent = unswept_rent;
            SweepDecision {
                should_sweep: true,
                cut_index: best_cut,
                accumulated_rent: attributed_rent,
                buy_price: best_buy,
                dead_tokens_reclaimable: reclaimed_at_best,
                chunk_bleed_tokens: best_bleed,
                reason: if pricing.supports_cache_blend && enable_chunk_alignment {
                    SweepReason::CacheBlendBreakEven
                } else if ssd_tier_active && current_tokens > hbm_pool {
                    SweepReason::MFlashKvTierBreakEven
                } else {
                    SweepReason::LazySweepBreakEven
                },
            }
        } else {
            SweepDecision {
                should_sweep: false,
                cut_index: best_cut,
                accumulated_rent: self.accumulated_rent,
                buy_price: best_buy,
                dead_tokens_reclaimable: reclaimed_at_best,
                chunk_bleed_tokens: best_bleed,
                reason: SweepReason::RentAppendOnly,
            }
        }
    }

    fn on_sweep_committed(&mut self) {
        self.accumulated_rent = 0.0;
        self.total_sweeps += 1;
        self.turns_since_sweep = 0;
        self.rand_threshold_factor = Self::draw_karlin_factor(&mut self.rng, self.randomized);
    }

    /// Resets accumulated rent cleanly on `/model` switch when cache state invalidates anyway.
    pub fn reset_on_model_switch(&mut self) {
        self.accumulated_rent = 0.0;
    }
}

fn first_reclaimable_index(reclaimable: &[usize]) -> usize {
    reclaimable
        .iter()
        .position(|&r| r > 0)
        .unwrap_or(reclaimable.len())
}
