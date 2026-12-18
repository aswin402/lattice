//! Zero-LLM Drain Online Log-Template Clustering Compressor (He et al., ICWS 2017).
//!
//! Collapses repetitive CI/build/test/runtime logs by parameterizing variable tokens into `<*>`,
//! clustering lines into structural log templates, collapsing repeated runs with exact counts
//! and line ranges (`[x384 L12..L395]`), while preserving:
//! - Boundary framing (first 2 & last 3 lines)
//! - 100% of error / panic / assertion / warning / stack-trace lines + +/-1 context anchors
//! - Rare templates below the Satopää Kneedle inverse-frequency elbow
//! - First occurrences / state transitions between templates.

use crate::transform::{is_diagnostic_text, satopaa_kneedle_cutoff, ContentKind, CrushContext, CrushResult};
use std::collections::{BTreeSet, HashMap};

/// Fast structural heuristic identifying verbose multi-line log / terminal traces.
pub fn looks_like_log(text: &str) -> bool {
    let mut hits = 0usize;
    let mut checked = 0usize;
    for line in text.lines().take(40) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        checked += 1;
        let l = t.to_ascii_lowercase();
        if l.starts_with('[')
            || l.contains(" info ")
            || l.contains(" warn ")
            || l.contains(" debug ")
            || l.contains(" error")
            || l.contains("compiling ")
            || l.contains("running ")
            || l.contains("test ")
            || l.contains(" ... ok")
            || l.contains(" ... failed")
            || l.starts_with("202")
        {
            hits += 1;
        }
    }
    checked >= 8 && hits * 3 >= checked
}

#[derive(Debug, Clone)]
struct DrainTemplate {
    tokens: Vec<String>,
    line_indices: Vec<usize>,
}

pub fn compress_log(raw: &str, ctx: &CrushContext<'_>) -> Option<CrushResult> {
    let lines: Vec<&str> = raw.lines().collect();
    let n = lines.len();
    if n < 12 {
        return None;
    }

    // 1. Online Drain template clustering keyed by `(token_len, first_token)`.
    let mut templates: Vec<DrainTemplate> = Vec::new();
    let mut buckets: HashMap<(usize, String), Vec<usize>> = HashMap::new();
    let mut line_to_tpl: Vec<usize> = Vec::with_capacity(n);

    for (idx, &line) in lines.iter().enumerate() {
        let norm_tokens = tokenize_and_mask(line);
        let key = (
            norm_tokens.len(),
            norm_tokens.first().cloned().unwrap_or_default(),
        );
        let bucket = buckets.entry(key).or_default();

        let mut matched: Option<usize> = None;
        for &tid in bucket.iter() {
            if template_similarity(&templates[tid].tokens, &norm_tokens) >= 0.55 {
                matched = Some(tid);
                break;
            }
        }

        let tid = if let Some(tid) = matched {
            // Merge differing token positions into `<*>`.
            let tpl = &mut templates[tid];
            for (t_tok, n_tok) in tpl.tokens.iter_mut().zip(norm_tokens.iter()) {
                if t_tok != n_tok {
                    *t_tok = "<*>".to_string();
                }
            }
            tpl.line_indices.push(idx);
            tid
        } else {
            let tid = templates.len();
            templates.push(DrainTemplate {
                tokens: norm_tokens,
                line_indices: vec![idx],
            });
            bucket.push(tid);
            tid
        };
        line_to_tpl.push(tid);
    }

    // If almost every line is unique (no repeating templates), skip lossy log compression.
    let repeated_lines: usize = templates
        .iter()
        .filter(|t| t.line_indices.len() >= 3)
        .map(|t| t.line_indices.len())
        .sum();
    if repeated_lines * 3 < n {
        return None;
    }

    // 2. Compute non-evictable high-signal line set.
    let mut keep_verbatim: BTreeSet<usize> = BTreeSet::new();
    // Boundary framing: first 2 and last 3 lines.
    for i in 0..2.min(n) {
        keep_verbatim.insert(i);
    }
    for i in n.saturating_sub(3)..n {
        keep_verbatim.insert(i);
    }

    // 100% diagnostic/error/stack-trace lines + +/-1 neighbor context lines.
    let mut diag_count = 0usize;
    for (idx, &line) in lines.iter().enumerate() {
        let is_stack_frame = line.trim_start().starts_with("-->")
            || line.trim_start().starts_with("at ")
            || line.trim_start().starts_with("File \"")
            || line.trim_start().starts_with("caused by:");
        if is_diagnostic_text(line) || is_stack_frame {
            diag_count += 1;
            keep_verbatim.insert(idx);
            if idx > 0 {
                keep_verbatim.insert(idx - 1);
            }
            if idx + 1 < n {
                keep_verbatim.insert(idx + 1);
            }
        } else if !ctx.query_terms.is_empty() {
            let lower = line.to_ascii_lowercase();
            let hits = ctx
                .query_terms
                .iter()
                .filter(|q| lower.contains(q.as_str()))
                .count();
            if hits >= 2 {
                keep_verbatim.insert(idx);
            }
        }
    }

    // 3. Identify rare templates via inverse-frequency Satopää Kneedle (no hardcoded frequency cutoff!).
    let mut tpl_rarity: Vec<(usize, f64)> = templates
        .iter()
        .enumerate()
        .map(|(tid, t)| (tid, 1.0 / (t.line_indices.len().max(1) as f64)))
        .collect();
    tpl_rarity.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let rarity_scores: Vec<f64> = tpl_rarity.iter().map(|&(_, r)| r).collect();
    let rare_k = satopaa_kneedle_cutoff(&rarity_scores, 1.min(rarity_scores.len()));
    let rare_limit = ((rare_k as f64) * ctx.fidelity_multiplier).round() as usize;

    for &(tid, _) in tpl_rarity.iter().take(rare_limit) {
        if templates[tid].line_indices.len() <= 2 {
            for &lidx in &templates[tid].line_indices {
                keep_verbatim.insert(lidx);
            }
        }
    }

    // 4. Emit ordered log stream: verbatim pinned lines + collapsed contiguous template runs.
    let mut out_lines: Vec<String> = Vec::new();
    out_lines.push(format!(
        "[LATTICE_CRUSHED kind=log lines={n} templates={} diagnostics={} ref={}]",
        templates.len(),
        diag_count,
        ctx.hash
    ));

    let mut i = 0usize;
    while i < n {
        if keep_verbatim.contains(&i) {
            out_lines.push(format!("L{}: {}", i + 1, lines[i]));
            i += 1;
            continue;
        }
        // Collapse run of non-pinned lines sharing templates (or same repetitive cluster).
        let run_start = i;
        let start_tpl = line_to_tpl[i];
        let mut run_tpl_counts: HashMap<usize, usize> = HashMap::new();
        while i < n && !keep_verbatim.contains(&i) {
            let tid = line_to_tpl[i];
            if templates[tid].line_indices.len() < 3 && tid != start_tpl {
                break;
            }
            *run_tpl_counts.entry(tid).or_insert(0) += 1;
            i += 1;
        }
        let run_len = i - run_start;
        if run_len == 1 {
            out_lines.push(format!("L{}: {}", run_start + 1, lines[run_start]));
        } else {
            // Find dominant template in this collapsed run.
            let dom_tid = run_tpl_counts
                .iter()
                .max_by_key(|(_, &c)| c)
                .map(|(&tid, _)| tid)
                .unwrap_or(start_tpl);
            let tpl_preview = templates[dom_tid].tokens.join(" ");
            let truncated = if tpl_preview.len() > 120 {
                format!("{}...", &tpl_preview[..120])
            } else {
                tpl_preview
            };
            out_lines.push(format!(
                "[x{run_len} L{}..L{}] {truncated}",
                run_start + 1,
                i
            ));
        }
    }
    out_lines.push(format!("Recover: fetch_artifact(\"{}\")", ctx.hash.0));

    let body = out_lines.join("\n");
    let crushed_tokens = ctx.estimate_tokens(&body);
    Some(CrushResult {
        kind: ContentKind::LogTrace,
        body,
        crushed_tokens,
        preserved_signals: diag_count + keep_verbatim.len(),
        lossless: false,
    })
}

fn tokenize_and_mask(line: &str) -> Vec<String> {
    line.split_whitespace()
        .map(|tok| {
            let clean = tok.trim_matches(|c: char| c == ',' || c == ';' || c == '(' || c == ')');
            if is_variable_token(clean) {
                "<*>".to_string()
            } else {
                tok.to_string()
            }
        })
        .collect()
}

fn is_variable_token(tok: &str) -> bool {
    if tok.is_empty() {
        return false;
    }
    // Pure numeric / durations / percentages / decimals
    if tok
        .chars()
        .all(|c| c.is_ascii_digit() || c == '.' || c == '-' || c == ':' || c == '+' || c == 's' || c == 'm' || c == '%')
        && tok.chars().any(|c| c.is_ascii_digit())
    {
        return true;
    }
    // Hex addresses / SHA prefixes
    if let Some(hex) = tok.strip_prefix("0x") {
        if !hex.is_empty() && hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return true;
        }
    }
    if tok.len() >= 8 && tok.chars().all(|c| c.is_ascii_hexdigit()) && tok.chars().any(|c| c.is_ascii_digit()) {
        return true;
    }
    // ISO timestamp / bracketed timestamp
    if (tok.contains('T') || tok.contains(':'))
        && tok.chars().filter(|c| c.is_ascii_digit()).count() >= 4
        && (tok.starts_with('[') || tok.starts_with("20"))
    {
        return true;
    }
    false
}

fn template_similarity(a: &[String], b: &[String]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let matches = a
        .iter()
        .zip(b.iter())
        .filter(|(x, y)| x == y || x.as_str() == "<*>" || y.as_str() == "<*>")
        .count();
    matches as f64 / a.len() as f64
}
