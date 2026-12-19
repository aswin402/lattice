//! Zero-LLM Tabular (CSV / TSV / Markdown Pipe Table) Schema & Anomaly Compressor.
//!
//! Strips alignment padding, hoists constant columns (`const={...}`), preserves header +
//! boundaries + diagnostic/MAD-outlier/CUSUM-change-point rows + Satopää Kneedle-selected rows.

use crate::transform::{
    detect_numeric_change_points, is_diagnostic_text, robust_outlier_indices,
    satopaa_kneedle_cutoff, ContentKind, CrushContext, CrushResult,
};
use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TableFormat {
    MarkdownPipe,
    Csv,
    Tsv,
}

pub fn looks_tabular(text: &str) -> bool {
    detect_format(text).is_some()
}

fn detect_format(text: &str) -> Option<TableFormat> {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).take(16).collect();
    if lines.len() < 4 {
        return None;
    }
    // Markdown pipe table check (standalone OR embedded below a Markdown heading!)
    for w in lines.windows(2) {
        if w[0].contains('|')
            && w[1].contains('|')
            && w[1].contains('-')
            && w[1]
                .chars()
                .all(|c| c == '|' || c == '-' || c == ':' || c.is_whitespace())
        {
            return Some(TableFormat::MarkdownPipe);
        }
    }
    // TSV check
    let tab_cols = lines[0].matches('\t').count();
    if tab_cols >= 2 && lines[1..].iter().all(|l| l.matches('\t').count() == tab_cols) {
        return Some(TableFormat::Tsv);
    }
    // RFC-4180 quote-aware CSV check (handles quoted fields containing commas!)
    if !lines[0].contains('{') && !lines[0].contains(';') {
        let csv_cols = split_csv_rfc4180(lines[0]).len();
        if csv_cols >= 3 && lines[1..].iter().all(|l| split_csv_rfc4180(l).len() == csv_cols) {
            return Some(TableFormat::Csv);
        }
    }
    None
}

/// RFC-4180 quote-aware CSV row parser (`"a,b",c,"d""e"` -> `["a,b", "c", "d\"e"]`).
fn split_csv_rfc4180(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ',' if !in_quotes => {
                fields.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

fn split_row(line: &str, fmt: TableFormat) -> Vec<String> {
    match fmt {
        TableFormat::MarkdownPipe => {
            let trimmed = line.trim().trim_matches('|');
            trimmed.split('|').map(|c| c.trim().to_string()).collect()
        }
        TableFormat::Csv => split_csv_rfc4180(line),
        TableFormat::Tsv => line.split('\t').map(|c| c.trim().to_string()).collect(),
    }
}

pub fn compress_tabular(raw: &str, ctx: &CrushContext<'_>) -> Option<CrushResult> {
    let fmt = detect_format(raw)?;
    let non_empty: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    if non_empty.len() < 4 {
        return None;
    }

    // Locate the start of an embedded Markdown table if preceded by headings/prose.
    let (table_start, prefix_lines) = if fmt == TableFormat::MarkdownPipe {
        let pos = non_empty.windows(2).position(|w| {
            w[0].contains('|')
                && w[1].contains('|')
                && w[1].contains('-')
                && w[1]
                    .chars()
                    .all(|c| c == '|' || c == '-' || c == ':' || c.is_whitespace())
        })?;
        (pos, &non_empty[..pos])
    } else {
        (0usize, &[][..])
    };
    let table_slice = &non_empty[table_start..];
    if table_slice.len() < 4 {
        return None;
    }

    let headers = split_row(table_slice[0], fmt);
    let data_start = if fmt == TableFormat::MarkdownPipe { 2 } else { 1 };
    let rows: Vec<Vec<String>> = table_slice[data_start..]
        .iter()
        .take_while(|l| fmt != TableFormat::MarkdownPipe || l.contains('|'))
        .map(|l| split_row(l, fmt))
        .filter(|r| !r.is_empty())
        .collect();
    let _ = prefix_lines;

    let n = rows.len();
    let num_cols = headers.len();
    if n < 3 || num_cols == 0 {
        return None;
    }

    let mut distinct: Vec<HashSet<String>> = vec![HashSet::new(); num_cols];
    let mut val_counts: Vec<HashMap<String, usize>> = vec![HashMap::new(); num_cols];
    let mut numeric_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_cols];

    for (ridx, row) in rows.iter().enumerate() {
        for ci in 0..num_cols {
            let cell = row.get(ci).cloned().unwrap_or_default();
            distinct[ci].insert(cell.clone());
            *val_counts[ci].entry(cell.clone()).or_insert(0) += 1;
            if let Ok(v) = cell.parse::<f64>() {
                if v.is_finite() {
                    numeric_cols[ci].push((ridx, v));
                }
            }
        }
    }

    let mut const_cols = Vec::new();
    let mut var_cols = Vec::new();
    for ci in 0..num_cols {
        if distinct[ci].len() <= 1 {
            if let Some(only) = distinct[ci].iter().next() {
                if !only.is_empty() {
                    const_cols.push((headers[ci].clone(), only.clone()));
                }
            }
        } else {
            var_cols.push(ci);
        }
    }

    // Stage 1: Lossless compact table (padding & constant columns stripped).
    let lossless = render_table(&headers, &var_cols, &const_cols, &rows, &(0..n).collect::<Vec<_>>(), ctx, true);
    let lossless_toks = ctx.estimate_tokens(&lossless);
    let soft_cap = ((ctx.target_tokens as f64) * ctx.fidelity_multiplier).round().max(128.0) as usize;
    if lossless_toks <= soft_cap && lossless_toks < ctx.estimate_tokens(raw) {
        return Some(CrushResult {
            kind: ContentKind::Tabular,
            body: lossless,
            crushed_tokens: lossless_toks,
            preserved_signals: n,
            lossless: true,
        });
    }

    // Stage 2: MAD + Tukey + CUSUM + diagnostics + Kneedle row selection.
    let mut pinned: BTreeSet<usize> = BTreeSet::new();
    pinned.insert(0);
    if n > 1 {
        pinned.insert(n - 1);
    }
    for (ridx, row) in rows.iter().enumerate() {
        let joined = row.join(" ");
        if is_diagnostic_text(&joined) {
            pinned.insert(ridx);
        }
    }
    for &ci in &var_cols {
        if numeric_cols[ci].len() >= 5 {
            for idx in robust_outlier_indices(&numeric_cols[ci]) {
                pinned.insert(idx);
            }
            for idx in detect_numeric_change_points(&numeric_cols[ci]) {
                pinned.insert(idx);
            }
        }
    }

    let mut candidates: Vec<(usize, f64)> = Vec::new();
    let nf = n as f64;
    for (ridx, row) in rows.iter().enumerate() {
        if pinned.contains(&ridx) {
            continue;
        }
        let mut score = 0.0_f64;
        for &ci in &var_cols {
            let cell = row.get(ci).map(String::as_str).unwrap_or("");
            let freq = val_counts[ci].get(cell).copied().unwrap_or(1) as f64;
            score += (nf / freq).log2() * 0.25;
            if !ctx.query_terms.is_empty() {
                let lc = cell.to_ascii_lowercase();
                let qh = ctx.query_terms.iter().filter(|q| lc.contains(q.as_str())).count();
                score += (qh as f64) * 2.5;
            }
        }
        candidates.push((ridx, score));
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let scores: Vec<f64> = candidates.iter().map(|&(_, s)| s).collect();
    let min_keep = (n as f64).ln().ceil() as usize;
    let k = satopaa_kneedle_cutoff(&scores, min_keep.min(scores.len()));
    let keep_extra = (((k as f64) * ctx.fidelity_multiplier).round() as usize)
        .min((n / 5).max(min_keep))
        .min(candidates.len());

    let mut selected = pinned.clone();
    for &(idx, _) in candidates.iter().take(keep_extra) {
        selected.insert(idx);
    }
    let ordered: Vec<usize> = selected.into_iter().collect();
    let body = render_table(&headers, &var_cols, &const_cols, &rows, &ordered, ctx, ordered.len() == n);
    let toks = ctx.estimate_tokens(&body);

    Some(CrushResult {
        kind: ContentKind::Tabular,
        body,
        crushed_tokens: toks,
        preserved_signals: pinned.len(),
        lossless: ordered.len() == n,
    })
}

fn render_table(
    headers: &[String],
    var_cols: &[usize],
    const_cols: &[(String, String)],
    rows: &[Vec<String>],
    selected: &[usize],
    ctx: &CrushContext<'_>,
    is_lossless: bool,
) -> String {
    let mode = if is_lossless { "lossless_compact" } else { "smart_crushed" };
    let mut out = format!(
        "[LATTICE_CRUSHED kind=tabular mode={mode} rows={}/{} ref={}]",
        selected.len(),
        rows.len(),
        ctx.hash
    );
    if !const_cols.is_empty() {
        let cs: Vec<String> = const_cols.iter().map(|(k, v)| format!("{k}={v}")).collect();
        out.push_str(&format!("\nconst={{{}}}", cs.join(", ")));
    }
    let hdr: Vec<&str> = var_cols.iter().map(|&ci| headers[ci].as_str()).collect();
    out.push_str(&format!("\n#row|{}", hdr.join("|")));
    let mut prev: Option<usize> = None;
    for &idx in selected {
        if let Some(p) = prev {
            if idx > p + 1 {
                out.push_str(&format!("\n... ({} rows omitted) ...", idx - p - 1));
            }
        }
        let cells: Vec<&str> = var_cols
            .iter()
            .map(|&ci| rows[idx].get(ci).map(String::as_str).unwrap_or(""))
            .collect();
        out.push_str(&format!("\n{idx}|{}", cells.join("|")));
        prev = Some(idx);
    }
    if !is_lossless {
        out.push_str(&format!("\nRecover: fetch_artifact(\"{}\")", ctx.hash.0));
    }
    out
}
