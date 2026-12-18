use crate::info::compression::{intrinsic_density, intrinsic_density_fast};
use crate::transform::{route_and_crush, CrushContext};
use crate::types::{ArtifactHash, Outcome, SsaVersion, StubMeta, StubStatus};
use std::collections::{HashMap, HashSet};
use unicode_segmentation::UnicodeSegmentation;

/// Layer 0d: Grapheme-Safe Sanitizer + Online-Knapsack Ingress Spill Gate (v1).
/// Eliminates Bug A4 (UTF-8/surrogate slicing crashes) and Bug C4 (single-turn Catch-22 overflow)
/// WITHOUT falsely spilling normal source-code file reads on arrival.
#[derive(Debug, Clone)]
pub struct IngressGate {
    /// Dynamic empirically calibrated bytes/token ratio updated from live API usage.
    bytes_per_token: f64,
    /// Running empirical distribution of payload information densities for self-scaling.
    observed_densities: Vec<f64>,
}

impl Default for IngressGate {
    fn default() -> Self {
        Self {
            bytes_per_token: 3.6,
            observed_densities: Vec::with_capacity(64),
        }
    }
}

impl IngressGate {
    pub fn bytes_per_token(&self) -> f64 {
        self.bytes_per_token
    }

    pub fn update_bytes_per_token(&mut self, calibrated: f64) {
        if calibrated.is_finite() && calibrated > 0.5 && calibrated < 12.0 {
            self.bytes_per_token = calibrated;
        }
    }

    /// Estimates token count using the live calibrated ratio (never static chars/4).
    pub fn estimate_tokens(&self, text: &str) -> usize {
        if text.is_empty() {
            return 1;
        }
        ((text.len() as f64) / self.bytes_per_token).ceil() as usize
    }

    /// Strips control-character hazards while preserving valid multi-byte UTF-8.
    /// Fast-paths clean UTF-8 without control bytes via a tight SIMD-friendly byte check!
    pub fn sanitize_utf8(raw: &str) -> String {
        if raw
            .bytes()
            .all(|b| b >= 0x20 || b == b'\n' || b == b'\r' || b == b'\t')
        {
            return raw.to_string();
        }
        raw.chars()
            .filter(|&c| c == '\n' || c == '\r' || c == '\t' || !c.is_control())
            .collect()
    }

    /// Grapheme-cluster-safe head+tail preview extraction. Never splits emoji or CJK scalars.
    pub fn grapheme_head_tail(
        text: &str,
        head_graphemes: usize,
        tail_graphemes: usize,
    ) -> (String, String) {
        let graphemes: Vec<&str> = text.graphemes(true).collect();
        if graphemes.len() <= head_graphemes + tail_graphemes {
            return (text.to_string(), String::new());
        }
        let head = graphemes[..head_graphemes].concat();
        let tail = graphemes[graphemes.len() - tail_graphemes..].concat();
        (head, tail)
    }

    /// Deterministically extracts buried mid-log compiler errors, stack traces, and assertions
    /// so spilling massive CI logs NEVER loses the critical error needle.
    pub fn extract_diagnostic_lines(text: &str, max_lines: usize) -> Vec<String> {
        let mut found = Vec::new();
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            let is_diag = lower.contains("error[")
                || lower.starts_with("error:")
                || lower.contains("panicked at")
                || lower.contains("traceback (most recent")
                || lower.contains("exception:")
                || lower.contains("failed:")
                || lower.contains("assertion failed")
                || lower.contains("syntaxerror")
                || lower.contains("typeerror")
                || lower.contains("exit code:")
                || lower.contains("undefined reference");
            if is_diag {
                let (head, _) = Self::grapheme_head_tail(trimmed, 160, 0);
                found.push(format!("L{}: {head}", idx + 1));
                if found.len() >= max_lines {
                    break;
                }
            }
        }
        found
    }

    /// Builds compact lossless stub metadata anchored to MerkleStore hash.
    pub fn build_stub_meta(
        &self,
        kind: &str,
        resource: Option<String>,
        ssa_version: Option<SsaVersion>,
        sanitized: &str,
        density_rho: f64,
        extracted_symbols: Vec<String>,
    ) -> StubMeta {
        let line_count = sanitized.lines().count();
        let extracted_errors = Self::extract_diagnostic_lines(sanitized, 6);
        let (preview_head, preview_tail) = Self::grapheme_head_tail(sanitized, 180, 140);
        StubMeta {
            kind: kind.to_string(),
            resource,
            ssa_version,
            raw_bytes: sanitized.len(),
            line_count,
            density_rho,
            extracted_symbols: extracted_symbols.into_iter().take(12).collect(),
            extracted_errors,
            preview_head,
            preview_tail,
        }
    }

    /// Empirical median payload density across the current session (self-calibrating baseline).
    pub fn median_density(&self) -> f64 {
        if self.observed_densities.is_empty() {
            return 0.25;
        }
        let mut s = self.observed_densities.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        s[s.len() / 2]
    }

    /// Evaluates whether a newly arriving payload should enter active context `Full`,
    /// live-zone `Crushed` (Tier 1: JSON/Log/Diff/Tabular/Code), or `IngressSpilled` `Stub` (Tier 2):
    /// 1. Live-zone structural crushing (`ContentRouter` — runs BEFORE prefix freezes, 0 KV bust!)
    /// 2. Hard Catch-22 guard: single payload > half of remaining usable window OR > 40% of L_eff
    /// 3. Extreme low-entropy boilerplate dump guard relative to empirical session median density.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_ingress(
        &mut self,
        hash: ArtifactHash,
        kind: &str,
        resource: Option<String>,
        ssa_version: Option<SsaVersion>,
        raw_text: &str,
        extracted_symbols: Vec<String>,
        current_tokens: usize,
        effective_window: usize,
        usable_window: usize,
        is_direct_resource_read: bool,
        enable_spill: bool,
        enable_structural_crushing: bool,
        enable_density_log_budget: bool,
        enable_fast_kernels: bool,
        query_terms: &HashSet<String>,
        active_symbols: &HashSet<String>,
        forward_ref_keys: &HashMap<String, u32>,
        fidelity_multiplier: f64,
    ) -> (Outcome, f64, usize) {
        let sanitized = Self::sanitize_utf8(raw_text);
        let raw_bytes = sanitized.len();
        let density_rho = if enable_fast_kernels {
            intrinsic_density_fast(sanitized.as_bytes())
        } else {
            intrinsic_density(sanitized.as_bytes())
        };
        let token_count = self.estimate_tokens(&sanitized);

        let med_rho = self.median_density();
        if raw_bytes >= 128 {
            self.observed_densities.push(density_rho);
            if self.observed_densities.len() > 64 {
                self.observed_densities.remove(0);
            }
        }

        // 1. Hard physical safety cap against single-turn Catch-22 window detonation.
        let remaining_usable = usable_window.saturating_sub(current_tokens);
        let hard_single_turn_cap = (remaining_usable / 2).max(512);
        let eff_single_cap = (effective_window * 2) / 5; // 40% of effective window in one shot

        // 2. Live-Zone Structural Crushing (Tier 1: runs BEFORE turn enters frozen KV prefix!).
        if enable_structural_crushing {
            let endogenous_target = (effective_window / 8).clamp(256, 2048);
            let crush_ctx = CrushContext {
                hash: &hash,
                tool_name: kind,
                query_terms,
                active_symbols,
                forward_ref_keys,
                bytes_per_token: self.bytes_per_token,
                target_tokens: endogenous_target,
                fidelity_multiplier,
                is_direct_resource_read,
                density_rho: if enable_density_log_budget {
                    Some(density_rho)
                } else {
                    None
                },
            };
            if let Some(crushed) = route_and_crush(&sanitized, &crush_ctx) {
                if !enable_spill
                    || (crushed.crushed_tokens <= hard_single_turn_cap
                        && crushed.crushed_tokens <= eff_single_cap)
                {
                    return (
                        Outcome::Crushed {
                            hash,
                            body: crushed.body,
                            content_kind: crushed.kind,
                            ssa_version,
                            raw_bytes,
                            original_tokens: token_count,
                            token_count: crushed.crushed_tokens,
                            preserved_signals: crushed.preserved_signals,
                            lossless: crushed.lossless,
                        },
                        density_rho,
                        raw_bytes,
                    );
                }
            }
        }

        if !enable_spill {
            return (
                Outcome::Full {
                    hash,
                    body: sanitized,
                    ssa_version,
                    raw_bytes,
                    token_count,
                },
                density_rho,
                raw_bytes,
            );
        }

        // 3. Boilerplate flood detector: huge non-source payload (e.g., CI build log, unicode dump, grep flood)
        // that is BOTH oversized (> 16% of effective window) AND much more repetitive than normal code/text.
        let size_frac_eff = token_count as f64 / effective_window.max(1) as f64;
        let is_repetitive_dump =
            density_rho < (med_rho * 0.60).clamp(0.04, 0.14) && sanitized.lines().count() >= 80;

        let should_spill = token_count > hard_single_turn_cap
            || token_count > eff_single_cap
            || (!is_direct_resource_read && size_frac_eff > 0.16 && is_repetitive_dump)
            || (is_direct_resource_read && size_frac_eff > 0.35 && is_repetitive_dump);

        if should_spill {
            let meta = self.build_stub_meta(
                kind,
                resource,
                ssa_version,
                &sanitized,
                density_rho,
                extracted_symbols,
            );
            let rendered = meta.render(&hash, &StubStatus::IngressSpilled);
            let stub_tokens = self.estimate_tokens(&rendered);
            (
                Outcome::Stub {
                    hash,
                    meta,
                    status: StubStatus::IngressSpilled,
                    token_count: stub_tokens,
                },
                density_rho,
                raw_bytes,
            )
        } else {
            (
                Outcome::Full {
                    hash,
                    body: sanitized,
                    ssa_version,
                    raw_bytes,
                    token_count,
                },
                density_rho,
                raw_bytes,
            )
        }
    }
}
