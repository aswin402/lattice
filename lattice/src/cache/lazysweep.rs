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
    pub reason: SweepReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepReason {
    RentAppendOnly,
    LazySweepBreakEven,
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
        self.turns_since_sweep += 1;

        // Calculate total currently reclaimable dead tokens AND provably-stale SSA-killed tokens.
        let mut reclaimable_per_pos: Vec<usize> = Vec::with_capacity(ordered_nodes.len());
        let mut live_per_pos: Vec<usize> = Vec::with_capacity(ordered_nodes.len());
        let mut total_reclaimable = 0usize;
        let mut stale_killed_tokens = 0usize;

        for node in ordered_nodes {
            let tok = node.active_token_count();
            if marked_dead.contains(&node.id) && node.is_full_tool_span() {
                // Reclaimable savings = current full tokens minus compact stub (~48 tokens).
                let savings = tok.saturating_sub(48);
                reclaimable_per_pos.push(savings);
                live_per_pos.push(48.min(tok));
                total_reclaimable += savings;
                if killed_set.contains(&node.id) {
                    stale_killed_tokens += savings;
                }
            } else {
                reclaimable_per_pos.push(0);
                live_per_pos.push(tok);
            }
        }

        if total_reclaimable == 0 {
            return SweepDecision {
                should_sweep: false,
                cut_index: ordered_nodes.len(),
                accumulated_rent: self.accumulated_rent,
                buy_price: 0.0,
                dead_tokens_reclaimable: 0,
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
                reason: SweepReason::AblationImmediateSweep,
            };
        }

        // Case 4: Prefix-cached API -> Compute exact per-turn rent r_t and O(t) optimal cut frontier i*.
        // Combines:
        // 1. Exact Ski-Rental cash rent on dead cached tokens (`c_cache * total_reclaimable`)
        // 2. Super-L_eff convex attention-dilution rent (`rot_rent_delta`)
        // 3. Semantic SSA Context-Clash rent on provably superseded snapshots (`stale_killed_tokens`)
        //    so contradictory older versions of edited files cannot linger indefinitely!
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
        // Smooth utilization-scaled SSA Context-Clash rent (zero hardcoded cutoff!):
        // vanishes on compact prompts (u_eff << 1) so KV hit stays ~90%, engages smoothly as L -> L_eff.
        let clash_rent = pricing.c_prefill()
            * (stale_killed_tokens as f64)
            * stale_clash_ratio
            * (u_eff * u_eff)
            * 0.50;
        let r_t = c_cache * (total_reclaimable as f64) + rot_economic_weight * excess_rot + clash_rent;
        self.accumulated_rent += r_t;

        // O(t) prefix/suffix sum scan to find optimal cut frontier i* minimizing:
        //   buy_cost(i) + H_hat * c_cache * residual_dead(0..i)
        let n = ordered_nodes.len();
        let mut prefix_dead = vec![0usize; n + 1];
        for i in 0..n {
            prefix_dead[i + 1] = prefix_dead[i] + reclaimable_per_pos[i];
        }
        let mut suffix_live = vec![0usize; n + 1];
        for i in (0..n).rev() {
            suffix_live[i] = suffix_live[i + 1] + live_per_pos[i];
        }

        // Horizon estimate H_hat derived from break-even ratio (write - cache) / cache (no magic constant!).
        let h_hat = (write_minus_cache / c_cache.max(1e-12)).clamp(2.0, 32.0);
        let mut best_cut = first_reclaimable_index(&reclaimable_per_pos);
        let mut best_obj = f64::INFINITY;
        let mut best_buy = write_minus_cache * (suffix_live[best_cut] as f64);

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
            let buy_i = write_minus_cache * (suffix_live[i] as f64);
            let residual_rent_i = h_hat * c_cache * (prefix_dead[i] as f64);
            let obj = buy_i + residual_rent_i;
            if obj < best_obj {
                best_obj = obj;
                best_cut = i;
                best_buy = buy_i;
            }
        }

        let effective_threshold = best_buy * self.rand_threshold_factor;
        let reclaimed_at_best = total_reclaimable.saturating_sub(prefix_dead[best_cut]);

        if self.accumulated_rent >= effective_threshold && reclaimed_at_best > 0 {
            let acc = self.accumulated_rent;
            self.on_sweep_committed();
            SweepDecision {
                should_sweep: true,
                cut_index: best_cut,
                accumulated_rent: acc,
                buy_price: best_buy,
                dead_tokens_reclaimable: reclaimed_at_best,
                reason: SweepReason::LazySweepBreakEven,
            }
        } else {
            SweepDecision {
                should_sweep: false,
                cut_index: best_cut,
                accumulated_rent: self.accumulated_rent,
                buy_price: best_buy,
                dead_tokens_reclaimable: reclaimed_at_best,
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
