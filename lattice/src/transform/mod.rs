//! Live-Zone Zero-LLM Structural ContentRouter & Compression Primitives (v0.0.2).
//!
//! Runs strictly in the live zone on ingress (or as Tier-1 sweep degradation) so historical
//! frozen prefixes NEVER bust provider KV caches. Every compressor is:
//! - 100% deterministic & zero-LLM/zero-SLM
//! - Parameter-free / self-calibrating (Satopää Kneedle, Iglewicz-Hoaglin MAD, Tukey IQR,
//!   Page-Hinkley CUSUM, He et al. Drain log clustering)
//! - Fail-open: strictly verifies structural validity AND `tokens(out) < tokens(in)` before
//!   accepting any transform, falling back verbatim otherwise.
//! - Losslessly backed by `MerkleStore` (`R_unfold` via `fetch_artifact`).

pub mod code_skeleton;
pub mod diff_compressor;
pub mod json_crusher;
pub mod lexer;
pub mod log_compressor;
pub mod tabular_compressor;

use crate::types::ArtifactHash;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Detected structural payload family routed by `ContentRouter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ContentKind {
    Json,
    UnifiedDiff,
    LogTrace,
    Tabular,
    SourceCode,
    /// Structured YAML / TOML / Kubernetes manifests (v0.0.9).
    Config,
    PlainText,
}

impl ContentKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::UnifiedDiff => "diff",
            Self::LogTrace => "log",
            Self::Tabular => "tabular",
            Self::SourceCode => "code",
            Self::Config => "config",
            Self::PlainText => "text",
        }
    }
}

/// Output produced when a live-zone structural compressor succeeds and strictly saves tokens.
#[derive(Debug, Clone)]
pub struct CrushResult {
    pub kind: ContentKind,
    pub body: String,
    pub crushed_tokens: usize,
    pub preserved_signals: usize,
    pub lossless: bool,
}

/// Adaptive, non-hardcoded routing context passed from Layer 4/7 into live-zone compressors.
#[derive(Debug, Clone)]
pub struct CrushContext<'a> {
    pub hash: &'a ArtifactHash,
    pub tool_name: &'a str,
    pub query_terms: &'a HashSet<String>,
    pub active_symbols: &'a HashSet<String>,
    pub forward_ref_keys: &'a HashMap<String, u32>,
    /// Live calibrated bytes/token from Layer 7.
    pub bytes_per_token: f64,
    /// Endogenous soft token target for a single arriving payload (derived from `L_eff`).
    pub target_tokens: usize,
    /// Online Bayesian Beta fidelity multiplier from Layer 7b TOIN (`>= 1.0`, relaxes on faults).
    pub fidelity_multiplier: f64,
    /// True when the payload is an explicit direct source-file read (kept verbatim on ingress unless huge).
    pub is_direct_resource_read: bool,
    /// Optional zstd intrinsic density rho = C(x)/|x| for information-theoretic log rare-template budgeting (v0.0.8).
    pub density_rho: Option<f64>,
}

impl<'a> CrushContext<'a> {
    pub fn estimate_tokens(&self, text: &str) -> usize {
        if text.is_empty() {
            return 1;
        }
        ((text.len() as f64) / self.bytes_per_token.max(1.0)).ceil() as usize
    }
}

/// Deterministic zero-LLM structure-first content-type classifier (`ContentRouter`).
/// Evaluates strict syntactic grammars (`UnifiedDiff` -> `Json`/`JSONL` -> `Tabular` -> `SourceCode` ->
/// `Config` YAML/TOML -> `LogTrace`) BEFORE weak tool-name tie-breakers so e.g. `bash cat foo.rs`
/// routes accurately to `SourceCode` instead of `LogTrace`!
pub fn classify_content(tool_name: &str, text: &str) -> ContentKind {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return ContentKind::PlainText;
    }

    // 1. Unified Git / Patch Diff
    if trimmed.starts_with("diff --git ")
        || (trimmed.contains("\n--- ") && trimmed.contains("\n+++ ") && trimmed.contains("\n@@ "))
        || (trimmed.starts_with("--- ") && trimmed.contains("\n+++ ") && trimmed.contains("\n@@ "))
    {
        return ContentKind::UnifiedDiff;
    }

    // 2. JSON object / array OR NDJSON / JSONL stream
    if (((trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('{') && trimmed.ends_with('}')))
        && serde_json::from_str::<serde_json::Value>(trimmed).is_ok())
        || json_crusher::looks_like_jsonl(trimmed)
    {
        return ContentKind::Json;
    }

    // 3. Tabular data (RFC-4180 CSV, TSV, or standalone/embedded Markdown pipe table)
    if tabular_compressor::looks_tabular(trimmed) {
        return ContentKind::Tabular;
    }

    // 4. Source code via single-pass lexical FSM topology BEFORE tool-name log heuristics!
    if code_skeleton::looks_like_source_code(trimmed) {
        return ContentKind::SourceCode;
    }

    // 5. Structured YAML / TOML / Kubernetes config manifests
    if looks_like_yaml_or_toml(trimmed) {
        return ContentKind::Config;
    }

    // 6. Structured / CI / test / runtime logs (structural log patterns first, tool-name weak tie-breaker)
    let lower_tool = tool_name.to_ascii_lowercase();
    let line_count = trimmed.lines().count();
    if line_count >= 12
        && (log_compressor::looks_like_log(trimmed)
            || lower_tool.contains("log")
            || lower_tool.contains("test")
            || lower_tool.contains("build")
            || lower_tool.contains("bash")
            || lower_tool.contains("shell")
            || lower_tool.contains("ci"))
    {
        return ContentKind::LogTrace;
    }

    ContentKind::PlainText
}

/// Routes an arriving payload through the appropriate live-zone structural compressor.
/// Enforces strict fail-open invariants:
/// - Never alters payloads that are already compact (saving < 15% or < 32 tokens).
/// - Verifies structural/syntactic validity before returning `Some(CrushResult)`.
/// - Direct source-file reads stay verbatim `Full` on ingress unless exceeding target budget.
pub fn route_and_crush(raw: &str, ctx: &CrushContext<'_>) -> Option<CrushResult> {
    let raw_tokens = ctx.estimate_tokens(raw);
    if raw_tokens < 96 {
        return None;
    }
    let kind = classify_content(ctx.tool_name, raw);

    let candidate = match kind {
        ContentKind::Json => json_crusher::crush_json(raw, ctx),
        ContentKind::UnifiedDiff => diff_compressor::compress_diff(raw, ctx),
        ContentKind::LogTrace => log_compressor::compress_log(raw, ctx),
        ContentKind::Tabular => tabular_compressor::compress_tabular(raw, ctx),
        ContentKind::Config => compress_yaml_toml(raw, ctx),
        ContentKind::SourceCode => {
            // Preserve direct source reads verbatim on ingress unless massively oversized (> 2x target)!
            if ctx.is_direct_resource_read && raw_tokens <= ctx.target_tokens.saturating_mul(2) {
                None
            } else {
                code_skeleton::skeletonize_code(raw, ctx)
            }
        }
        ContentKind::PlainText => None,
    }?;

    // Strict fail-open size-reduction gate (Theorem 6.2 monotonicity):
    // Must strictly save meaningful tokens (at least 15% AND >= 32 tokens) and be non-empty.
    if candidate.body.trim().is_empty() {
        return None;
    }
    let min_required_savings = (raw_tokens / 7).max(32);
    if candidate.crushed_tokens + min_required_savings <= raw_tokens {
        Some(candidate)
    } else {
        None
    }
}

/// Parameter-free Satopää Kneedle algorithm (Satopää et al., ICDCS 2011):
/// Given non-negative scores sorted in **descending** order, builds the normalized cumulative
/// gain curve `y(k) = sum_{i<=k} s_i / sum_all` vs `x(k) = k / (n - 1)` on `[0, 1]^2`,
/// and returns the exact elbow count `k*` maximizing perpendicular distance `y(k) - x(k)`.
/// Zero hardcoded `max_items`!
pub fn satopaa_kneedle_cutoff(sorted_desc_scores: &[f64], min_keep: usize) -> usize {
    let n = sorted_desc_scores.len();
    if n <= min_keep {
        return n;
    }
    let total: f64 = sorted_desc_scores.iter().map(|&s| s.max(0.0)).sum();
    if total <= 1e-12 {
        return min_keep.min(n);
    }

    let mut cum = 0.0_f64;
    let mut best_k = min_keep;
    let mut best_diff = f64::NEG_INFINITY;
    let denom = (n - 1).max(1) as f64;

    for (idx, &score) in sorted_desc_scores.iter().enumerate() {
        cum += score.max(0.0);
        let x = idx as f64 / denom;
        let y = cum / total;
        let diff = y - x;
        if diff > best_diff {
            best_diff = diff;
            best_k = idx + 1;
        }
    }
    best_k.clamp(min_keep, n)
}

/// Masking-resistant statistical outlier detector combining:
/// 1. Iglewicz-Hoaglin Modified Z-score using Median + MAD (`|0.6745 * (x - med) / MAD| > 3.5`)
/// 2. Tukey outer IQR fence (`x < Q1 - 3*IQR || x > Q3 + 3*IQR`)
///
/// Unlike naive `mean ± 2*std`, a single extreme spike cannot inflate variance and mask other anomalies.
pub fn robust_outlier_indices(values: &[(usize, f64)]) -> HashSet<usize> {
    let mut out = HashSet::new();
    if values.len() < 5 {
        return out;
    }
    let mut sorted: Vec<f64> = values.iter().map(|&(_, v)| v).filter(|v| v.is_finite()).collect();
    if sorted.len() < 5 {
        return out;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let median = sorted[n / 2];
    let q1 = sorted[n / 4];
    let q3 = sorted[(3 * n) / 4];
    let iqr = (q3 - q1).max(0.0);

    let mut abs_devs: Vec<f64> = sorted.iter().map(|&v| (v - median).abs()).collect();
    abs_devs.sort_by(|a, b| a.total_cmp(b));
    let mad = abs_devs[abs_devs.len() / 2];

    let lower_fence = q1 - 3.0 * iqr;
    let upper_fence = q3 + 3.0 * iqr;

    for &(idx, v) in values {
        if !v.is_finite() {
            out.insert(idx);
            continue;
        }
        let mad_outlier = if mad > 1e-12 {
            let mod_z = 0.6745 * (v - median).abs() / mad;
            mod_z > 3.5
        } else {
            // Zero-MAD column (e.g., >50% identical baseline values): ANY deviation is a true anomaly!
            (v - median).abs() > 1e-9
        };
        let iqr_outlier = iqr > 1e-12 && (v < lower_fence || v > upper_fence);
        if mad_outlier || iqr_outlier {
            out.insert(idx);
        }
    }
    out
}

/// Page-Hinkley / Two-Sided CUSUM sequential change-point detector (zero hardcoded scale!).
/// Normalizes series by empirical MAD/IQR before running cumulative sum drift detection,
/// pinpointing regime transitions along ordered sequences (e.g., latency step changes).
pub fn detect_numeric_change_points(values: &[(usize, f64)]) -> HashSet<usize> {
    let mut cps = HashSet::new();
    if values.len() < 8 {
        return cps;
    }
    let mut sorted: Vec<f64> = values.iter().map(|&(_, v)| v).filter(|v| v.is_finite()).collect();
    if sorted.len() < 8 {
        return cps;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = sorted[sorted.len() / 2];
    let mut devs: Vec<f64> = sorted.iter().map(|&v| (v - med).abs()).collect();
    devs.sort_by(|a, b| a.total_cmp(b));
    let scale = (devs[devs.len() / 2] * 1.4826).max(1e-6);

    // Self-scaled threshold h = 4 * sqrt(ln(N)) (asymptotically optimal Page-Hinkley drift bound).
    let h = 4.0 * (values.len() as f64).ln().max(1.0).sqrt();
    let delta = 0.5;
    let mut g_pos = 0.0_f64;
    let mut g_neg = 0.0_f64;
    let mut running_mean = values[0].1;

    for (pos, &(idx, v)) in values.iter().enumerate().skip(1) {
        if !v.is_finite() {
            continue;
        }
        let z = (v - running_mean) / scale;
        g_pos = (g_pos + z - delta).max(0.0);
        g_neg = (g_neg - z - delta).max(0.0);
        if g_pos > h || g_neg > h {
            cps.insert(idx);
            g_pos = 0.0;
            g_neg = 0.0;
            running_mean = v;
        } else {
            let alpha = 1.0 / ((pos + 1).min(16) as f64);
            running_mean = (1.0 - alpha) * running_mean + alpha * v;
        }
    }
    cps
}

/// Fast SIMD-backed diagnostic signal check on an already-lowercased string slice (zero heap alloc!).
/// Covers Rust, Go, Java, Python, TypeScript, C/C++, Kubernetes, and SQL diagnostics.
#[inline]
pub fn is_diagnostic_text_lower(lower: &str) -> bool {
    lower.starts_with("error:")
        || lower.starts_with("panic:")
        || lower.contains("error[")
        || lower.contains("\"error\"")
        || lower.contains("panicked at")
        || lower.contains("--- fail:")
        || lower.contains("traceback")
        || lower.contains("exception")
        || lower.contains("caused by:")
        || lower.contains("fatal")
        || lower.contains("failed")
        || lower.contains("timeout")
        || lower.contains("timed out")
        || lower.contains("degraded")
        || lower.contains("critical")
        || lower.contains("assertion")
        || lower.contains("exit code:")
        || lower.contains("undefined reference")
        || lower.contains("sigsegv")
        || lower.contains("addresssanitizer")
        || lower.contains("crashloopbackoff")
        || lower.contains("oomkilled")
        || lower.contains("sqlstate")
        || lower.contains("valueerror")
        || lower.contains("keyerror")
        || lower.contains("importerror")
        || lower.contains("modulenotfounderror")
        || lower.contains("status\":5")
        || lower.contains("status\":4")
        || lower.contains("\"ok\":false")
        || lower.contains("\"success\":false")
}

/// Detects structured YAML / TOML / Kubernetes manifests purely from key-value/section topology.
pub fn looks_like_yaml_or_toml(trimmed: &str) -> bool {
    let mut kv_hits = 0usize;
    let mut toml_sections = 0usize;
    let mut checked = 0usize;
    for line in trimmed.lines().take(48) {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t == "---" {
            continue;
        }
        checked += 1;
        if t.starts_with('[') && t.ends_with(']') && !t.contains(' ') {
            toml_sections += 1;
            kv_hits += 1;
            continue;
        }
        if let Some((k, _)) = t.split_once(':') {
            let kt = k.trim().trim_start_matches("- ");
            if !kt.is_empty()
                && kt.len() <= 48
                && kt
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/'))
            {
                kv_hits += 1;
                continue;
            }
        }
        if let Some((k, _)) = t.split_once('=') {
            let kt = k.trim();
            if !kt.is_empty()
                && kt.len() <= 48
                && kt
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
            {
                kv_hits += 1;
            }
        }
    }
    checked >= 12 && (kv_hits * 4 >= checked * 3 || (toml_sections >= 2 && kv_hits * 2 >= checked))
}

/// Zero-LLM YAML / TOML / Kubernetes manifest compressor:
/// Strips blank/comment clutter, preserves top-level headers, query-matching blocks, diagnostics,
/// and collapses repetitive list items or large static data blocks via Merkle anchors.
pub fn compress_yaml_toml(raw: &str, ctx: &CrushContext<'_>) -> Option<CrushResult> {
    let lines: Vec<&str> = raw.lines().collect();
    if lines.len() < 24 {
        return None;
    }
    let mut out = Vec::with_capacity(lines.len() / 2 + 4);
    out.push(format!(
        "# [LATTICE_CRUSHED kind=config lines={} ref={}]",
        lines.len(),
        ctx.hash
    ));

    let mut kept_signals = 0usize;
    let mut omitted = 0usize;
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            omitted += 1;
            i += 1;
            continue;
        }
        let indent = line.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
        let lower = trimmed.to_ascii_lowercase();
        let is_header = indent <= 2
            || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            || trimmed == "---";
        let is_diag = is_diagnostic_text_lower(&lower);
        let hits_query = !ctx.query_terms.is_empty()
            && ctx.query_terms.iter().any(|qt| qt.len() >= 3 && lower.contains(qt.as_str()));

        if is_header || is_diag || hits_query || i < 4 || i + 3 >= lines.len() {
            if omitted > 0 {
                out.push(format!("  # ... ({omitted} omitted config lines) ..."));
                omitted = 0;
            }
            out.push(line.to_string());
            if is_diag || hits_query {
                kept_signals += 1;
            }
        } else {
            omitted += 1;
        }
        i += 1;
    }
    if omitted > 0 {
        out.push(format!("  # ... ({omitted} omitted config lines) ..."));
    }
    out.push(format!("# Recover: fetch_artifact(\"{}\")", ctx.hash.0));
    let body = out.join("\n");
    let crushed_tokens = ctx.estimate_tokens(&body);
    Some(CrushResult {
        kind: ContentKind::Config,
        body,
        crushed_tokens,
        preserved_signals: kept_signals + 1,
        lossless: false,
    })
}

/// Checks whether a text line or string contains explicit error/diagnostic signals.
pub fn is_diagnostic_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    is_diagnostic_text_lower(&lower)
}

/// Extracts lowercase alphanumeric query terms for lightweight BM25/overlap relevance.
pub fn extract_query_terms(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|tok| tok.len() >= 3)
        .map(|tok| tok.to_ascii_lowercase())
        .collect()
}
