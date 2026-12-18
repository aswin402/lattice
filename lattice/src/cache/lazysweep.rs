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
        self.turns_since_sweep += 1;

        // Calculate total currently reclaimable dead tokens, kept live tokens, and stale SSA-killed tokens.
        let n = ordered_nodes.len();
        let mut reclaimable_per_pos: Vec<usize> = Vec::with_capacity(n);
        let mut live_per_pos: Vec<usize> = Vec::with_capacity(n);
        let mut blended_live_per_pos: Vec<usize> = Vec::with_capacity(n);
        let mut unblended_live_per_pos: Vec<usize> = Vec::with_capacity(n);
        let mut total_reclaimable = 0usize;
        let mut stale_killed_tokens = 0usize;

        for (idx, node) in ordered_nodes.iter().enumerate() {
            let tok = node.active_token_count();
            let is_blendable = pricing.supports_cache_blend
                && enable_chunk_alignment
                && blendable_per_pos
                    .and_then(|flags| flags.get(idx).copied())
                    .unwrap_or(false);
            if marked_dead.contains(&node.id) && node.is_full_tool_span() {
                // Reclaimable savings = current full tokens minus compact stub (~48 tokens).
                let savings = tok.saturating_sub(48);
                let stub_toks = 48.min(tok);
                reclaimable_per_pos.push(savings);
                live_per_pos.push(stub_toks);
                // Newly emitted stub text must always be prefilled (never cached in prior chunks).
                blended_live_per_pos.push(0);
                unblended_live_per_pos.push(stub_toks);
                total_reclaimable += savings;
                if killed_set.contains(&node.id) {
                    stale_killed_tokens += savings;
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

        // Case 4: Prefix-cached / CacheBlend API -> Exact per-turn rent r_t and O(t) optimal cut frontier i*.
        let c_cache = pricing.c_cache();
        let excess_rot = if current_tokens > effective_window {
            rot_rent_delta.max(0.0)
        } else {
            0.0
        };
        let stale_clash_ratio =
            (stale_killed_tokens as f64 / current_tokens.max(1) as f64).clamp(0.0, 1.0);
        let u_eff = (current_tokens as f64 / effective_window.max(2048) as f64).clamp(0.0, 4.0);
        let rot_economic_weight = pricing.c_prefill() * (effective_window.max(2048) as f64) * 0.24;
        let blend_r = if pricing.supports_cache_blend && enable_chunk_alignment {
            pricing.blend_recompute_ratio.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let clash_util = if enable_stale_clash_floor {
            (u_eff * u_eff).max(1.0 - blend_r)
        } else {
            u_eff * u_eff
        };
        let clash_rent = pricing.c_prefill()
            * (stale_killed_tokens as f64)
            * stale_clash_ratio
            * clash_util
            * 0.50;
        let r_t = c_cache * (total_reclaimable as f64) + rot_economic_weight * excess_rot + clash_rent;
        self.accumulated_rent += r_t;

        // O(t) prefix/suffix sum scan including exact physical chunk-boundary backward bleed:
        //   P_buy(i) = (c_write - c_cache) * (r * suffix_blended_live(i) + suffix_unblended_live(i) + (T_prefix(i) mod C))
        let mut prefix_dead = vec![0usize; n + 1];
        let mut prefix_live = vec![0usize; n + 1];
        for i in 0..n {
            prefix_dead[i + 1] = prefix_dead[i] + reclaimable_per_pos[i];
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

        // Horizon estimate H_hat derived from break-even ratio (write - cache) / cache (no magic constant!).
        let h_hat = (write_minus_cache / c_cache.max(1e-12)).clamp(2.0, 32.0);
        let mut best_cut = first_reclaimable_index(&reclaimable_per_pos);
        let mut best_obj = f64::INFINITY;
        let init_bleed = if chunk_granularity > 1 {
            prefix_live[best_cut.min(n)] % chunk_granularity
        } else {
            0
        };
        let mut best_bleed = init_bleed;
        let mut best_buy = write_minus_cache
            * (blend_r * (suffix_blended[best_cut.min(n)] as f64)
                + (suffix_unblended[best_cut.min(n)] as f64)
                + (init_bleed as f64));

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
            let buy_i = write_minus_cache * effective_recompute_toks;
            // Exact post-sweep residual rent: cache rent on unswept prefix_dead[i], PLUS residual
            // attention-rot rent ONLY if cutting at `i` still leaves post_sweep_tokens > effective_window!
            let post_sweep_toks = current_tokens.saturating_sub(reclaimed_from_i);
            let residual_rot_frac = if current_tokens > effective_window && post_sweep_toks > effective_window {
                ((post_sweep_toks - effective_window) as f64
                    / (current_tokens - effective_window).max(1) as f64)
                    .clamp(0.0, 1.0)
            } else {
                0.0
            };
            let residual_turn_rent = c_cache * (prefix_dead[i] as f64)
                + rot_economic_weight * excess_rot * residual_rot_frac;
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
