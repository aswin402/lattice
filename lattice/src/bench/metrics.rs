use serde::{Deserialize, Serialize};

/// Per-turn measured sample across all 9 quantitative evaluation dimensions.
#[derive(Debug, Clone)]
pub struct TurnSample {
    pub active_tokens: usize,
    pub billed_cost_usd: f64,
    pub kv_hit_ratio: f64,
    pub live_recall: f64,
    pub constraint_retention: f64,
    pub rot_exposure: f64,
    pub page_faults: usize,
    pub is_read_turn: bool,
    pub latency_ms: f64,
}

/// Complete 9-metric quantitative report for one strategy on one workload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyMetrics {
    pub strategy: String,
    pub workload_id: String,
    pub turns: usize,
    /// Metric 1: Ground-truth live dependency recall (%).
    pub live_recall_pct: f64,
    /// Metric 2: SSA Page-Fault / Starvation rate (% of read turns).
    pub page_fault_rate_pct: f64,
    pub total_page_faults: usize,
    /// Metric 3: Context-Rot exposure index (convex L/L_eff^2 + stale-clash; lower is better).
    pub mean_rot_exposure: f64,
    /// Metric 4: Total wire-level billed USD (prefill + cache write + cache read + aux LLM).
    pub total_billed_cost_usd: f64,
    /// Metric 5: True prefix KV-cache hit rate (%).
    pub kv_cache_hit_pct: f64,
    /// Metric 6: Peak and mean active context tokens.
    pub peak_tokens: usize,
    pub mean_tokens: usize,
    /// Metric 7: Multi-cycle pinned constraint & artifact retention (%).
    pub invariant_retention_pct: f64,
    /// Metric 8: Real measured p95 CPU latency (ms/turn).
    pub p95_latency_ms: f64,
    /// Metric 9: Zero-crash protocol & window integrity (%).
    pub zero_crash_pct: f64,
    pub crashes: usize,
    pub sweeps: u64,
    /// Unified Goldilocks Efficiency Index (0..100): rewards recall, invariants, cache reuse, zero crashes;
    /// penalizes page faults, Context Rot, and excess cost!
    pub goldilocks_score: f64,
}

impl StrategyMetrics {
    pub fn aggregate(
        strategy: &str,
        workload_id: &str,
        samples: &[TurnSample],
        extra_cost_usd: f64,
        crashes: usize,
        sweeps: u64,
    ) -> Self {
        let turns = samples.len().max(1);
        let mean_recall = samples.iter().map(|s| s.live_recall).sum::<f64>() / turns as f64;
        let mean_inv =
            samples.iter().map(|s| s.constraint_retention).sum::<f64>() / turns as f64;
        let mean_rot = samples.iter().map(|s| s.rot_exposure).sum::<f64>() / turns as f64;
        let total_cost =
            samples.iter().map(|s| s.billed_cost_usd).sum::<f64>() + extra_cost_usd;

        let kv_samples: Vec<f64> = samples.iter().skip(1).map(|s| s.kv_hit_ratio).collect();
        let mean_kv = if kv_samples.is_empty() {
            0.0
        } else {
            kv_samples.iter().sum::<f64>() / kv_samples.len() as f64
        };

        let total_reads = samples.iter().filter(|s| s.is_read_turn).count().max(1);
        let total_faults: usize = samples.iter().map(|s| s.page_faults).sum();
        let fault_rate = (total_faults as f64 / total_reads as f64).clamp(0.0, 1.0);

        let peak_tokens = samples.iter().map(|s| s.active_tokens).max().unwrap_or(0);
        let mean_tokens = samples.iter().map(|s| s.active_tokens).sum::<usize>() / turns;

        let mut lats: Vec<f64> = samples.iter().map(|s| s.latency_ms).collect();
        lats.sort_by(|a, b| a.total_cmp(b));
        let p95_idx = ((lats.len() as f64) * 0.95).floor() as usize;
        let p95_latency_ms = lats
            .get(p95_idx.min(lats.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0.0);

        let crash_free = 1.0 - (crashes as f64 / turns as f64).clamp(0.0, 1.0);

        // Unified Goldilocks Score (0..100):
        // Balances BOTH sides of the inverted-U curve + real economics + protocol safety:
        //   30% Live Recall + 20% Invariant Retention + 15% Starvation-Free (1 - fault_rate)
        // + 15% Low-Rot (1 / (1 + rot)) + 10% KV Cache Hit + 10% Zero-Crash Integrity
        // with a sharp crash penalty if any HTTP 400 / window overflow occurred.
        let rot_health = 1.0 / (1.0 + mean_rot);
        let raw_score = 30.0 * mean_recall
            + 20.0 * mean_inv
            + 15.0 * (1.0 - fault_rate)
            + 15.0 * rot_health
            + 10.0 * mean_kv
            + 10.0 * crash_free;
        let crash_mult = if crashes == 0 { 1.0 } else { 0.65_f64.powi(crashes.min(5) as i32) };
        let goldilocks_score = (raw_score * crash_mult).clamp(0.0, 100.0);

        Self {
            strategy: strategy.to_string(),
            workload_id: workload_id.to_string(),
            turns,
            live_recall_pct: mean_recall * 100.0,
            page_fault_rate_pct: fault_rate * 100.0,
            total_page_faults: total_faults,
            mean_rot_exposure: mean_rot,
            total_billed_cost_usd: total_cost,
            kv_cache_hit_pct: mean_kv * 100.0,
            peak_tokens,
            mean_tokens,
            invariant_retention_pct: mean_inv * 100.0,
            p95_latency_ms,
            zero_crash_pct: crash_free * 100.0,
            crashes,
            sweeps,
            goldilocks_score,
        }
    }
}
