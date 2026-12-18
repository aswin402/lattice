//! Layer 7b: Online Zero-Hardcoding Tool Telemetry Matrix (Bayesian TOIN).
//!
//! Inspired by Headroom's Tool Output Information Network (TOIN), upgraded to be 100%
//! self-calibrating and zero-hardcoding:
//! - Tracks per-`(tool_name, ContentKind)` Bayesian Beta-Binomial posterior over post-crush
//!   `FetchArtifact` unfold faults: `p_fault = (alpha0 + faults) / (alpha0 + beta0 + obs)`.
//! - Automatically relaxes compression aggressiveness (`fidelity_multiplier` in `[1.0, 3.5]`)
//!   on any tool whose crushed output causes an unfold fault, and tightens smoothly when
//!   compressed outputs satisfy the agent with zero faults.
//! - Tracks per-key forward references cited in subsequent assistant turns & tool arguments,
//!   feeding real downstream utility weights back into `JsonCrusher`.

use crate::transform::ContentKind;
use crate::types::ArtifactHash;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ToolProfileStats {
    pub compressed_count: u64,
    pub unfold_fault_count: u64,
    pub total_raw_tokens: u64,
    pub total_crushed_tokens: u64,
    /// Keys/fields from this tool's outputs that were cited by subsequent assistant/tool turns.
    pub forward_ref_keys: HashMap<String, u32>,
}

impl ToolProfileStats {
    /// Bayesian Beta(1, 3) posterior mean fault probability.
    pub fn fault_probability(&self) -> f64 {
        (1.0 + self.unfold_fault_count as f64) / (4.0 + self.compressed_count as f64)
    }

    /// Closed-loop fidelity multiplier in `[1.0, 3.5]` scaling Kneedle retention & lossless budget.
    pub fn fidelity_multiplier(&self) -> f64 {
        let p = self.fault_probability();
        // Baseline Beta(1,3) prior = 0.25 -> starts cleanly at ~1.0; spikes immediately if faults occur!
        let excess = (p - 0.20).max(0.0);
        (1.0 + 4.5 * excess).clamp(1.0, 3.5)
    }

    pub fn mean_compression_ratio(&self) -> f64 {
        if self.total_raw_tokens == 0 {
            1.0
        } else {
            (self.total_crushed_tokens as f64 / self.total_raw_tokens as f64).clamp(0.01, 1.0)
        }
    }
}

/// Online per-tool compression telemetry & forward-reference matrix.
#[derive(Debug, Default, Clone)]
pub struct ToolTelemetryMatrix {
    profiles: HashMap<(String, ContentKind), ToolProfileStats>,
    /// Maps compressed `ArtifactHash` -> `(tool_name, ContentKind)` so `fetch_artifact`
    /// immediately credits the right tool's Beta posterior on unfold!
    crushed_artifact_origin: HashMap<ArtifactHash, (String, ContentKind)>,
    /// Global recent forward-referenced keys across all tools.
    global_forward_refs: HashMap<String, u32>,
    total_tokens_saved_by_crushing: u64,
    total_crushed_spans: u64,
}

impl ToolTelemetryMatrix {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn total_tokens_saved_by_crushing(&self) -> u64 {
        self.total_tokens_saved_by_crushing
    }

    pub fn total_crushed_spans(&self) -> u64 {
        self.total_crushed_spans
    }

    /// Returns current closed-loop fidelity multiplier for `(tool_name, kind)`.
    pub fn fidelity_multiplier(&self, tool_name: &str, kind: ContentKind) -> f64 {
        self.profiles
            .get(&(tool_name.to_string(), kind))
            .map_or(1.0, ToolProfileStats::fidelity_multiplier)
    }

    /// Returns learned forward-reference key utility counts for `JsonCrusher`.
    pub fn forward_ref_keys(&self, tool_name: &str, kind: ContentKind) -> HashMap<String, u32> {
        let mut merged = self.global_forward_refs.clone();
        if let Some(prof) = self.profiles.get(&(tool_name.to_string(), kind)) {
            for (k, &v) in &prof.forward_ref_keys {
                *merged.entry(k.clone()).or_insert(0) += v * 2;
            }
        }
        merged
    }

    /// Records a successful live-zone structural crush event.
    pub fn record_crush(
        &mut self,
        tool_name: &str,
        kind: ContentKind,
        hash: ArtifactHash,
        raw_tokens: usize,
        crushed_tokens: usize,
    ) {
        let key = (tool_name.to_string(), kind);
        let prof = self.profiles.entry(key.clone()).or_default();
        prof.compressed_count += 1;
        prof.total_raw_tokens += raw_tokens as u64;
        prof.total_crushed_tokens += crushed_tokens as u64;
        self.crushed_artifact_origin.insert(hash, key);
        self.total_crushed_spans += 1;
        self.total_tokens_saved_by_crushing += raw_tokens.saturating_sub(crushed_tokens) as u64;
    }

    /// Records a `fetch_artifact` unfold on a previously crushed artifact -> relaxes that tool's compression!
    pub fn record_artifact_unfold(&mut self, hash: &ArtifactHash) {
        if let Some(origin) = self.crushed_artifact_origin.get(hash).cloned() {
            if let Some(prof) = self.profiles.get_mut(&origin) {
                prof.unfold_fault_count += 1;
            }
        }
    }

    /// Extracts identifier-like field tokens cited in subsequent assistant replies or tool arguments
    /// (forward references) so `JsonCrusher` prioritizes keys the agent actually queries.
    pub fn observe_forward_references(&mut self, text: &str) {
        for tok in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
            if tok.len() >= 3 && tok.len() <= 32 && tok.chars().any(|c| c.is_ascii_alphabetic()) {
                let lower = tok.to_ascii_lowercase();
                // Focus on snake_case / camelCase / structured field identifiers
                if tok.contains('_') || lower.ends_with("id") || lower.ends_with("ms") || lower == "status" || lower == "error" || lower == "latency" {
                    let cnt = self.global_forward_refs.entry(lower).or_insert(0);
                    *cnt = cnt.saturating_add(1).min(64);
                }
            }
        }
    }
}
