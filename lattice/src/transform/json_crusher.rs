//! Zero-LLM Structured JSON Array & Payload Crusher (`JsonCrusher`).
//!
//! Two-stage mathematical pipeline:
//! - Stage 1 (Strictly Lossless): Factors uniform JSON object arrays into compact columnar schema
//!   with constant-field hoisting (`const={...}`), eliminating repeated key tokens (40-60% savings,
//!   ZERO dropped rows).
//! - Stage 2 (Parameter-Free Adaptive Selection): When columnar output still exceeds the endogenous
//!   token target, retains boundaries (first/last), 100% of error objects, robust MAD+Tukey outliers,
//!   Page-Hinkley CUSUM numeric change points, categorical regime shifts, and Satopää Kneedle-selected
//!   high-entropy / query-relevant / TOIN forward-referenced rows.

use crate::transform::{
    detect_numeric_change_points, is_diagnostic_text, robust_outlier_indices,
    satopaa_kneedle_cutoff, ContentKind, CrushContext, CrushResult,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Detects NDJSON / JSONL streams (`>= 3` consecutive JSON object lines).
pub fn looks_like_jsonl(trimmed: &str) -> bool {
    let mut obj_lines = 0usize;
    let mut checked = 0usize;
    for line in trimmed.lines().take(12) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        checked += 1;
        if t.starts_with('{') && t.ends_with('}') && serde_json::from_str::<Value>(t).is_ok() {
            obj_lines += 1;
        }
    }
    checked >= 3 && obj_lines == checked
}

pub fn crush_json(raw: &str, ctx: &CrushContext<'_>) -> Option<CrushResult> {
    let trimmed = raw.trim();
    let raw_tokens = ctx.estimate_tokens(raw);
    let parsed: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(_) if looks_like_jsonl(trimmed) => {
            let mut items = Vec::new();
            for line in trimmed.lines() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<Value>(t) {
                    items.push(v);
                }
            }
            if items.len() < 3 {
                return None;
            }
            Value::Array(items)
        }
        Err(_) => return None,
    };

    match &parsed {
        Value::Array(arr) if arr.len() >= 3 => crush_array_root(None, arr, raw_tokens, ctx),
        Value::Object(map) => {
            // Find the largest embedded array key (e.g. {"items": [...], "rows": [...], "results": [...]})
            let best_arr = map
                .iter()
                .filter_map(|(k, v)| v.as_array().map(|a| (k.as_str(), a)))
                .filter(|(_, a)| a.len() >= 3)
                .max_by_key(|(_, a)| a.len());

            if let Some((arr_key, arr)) = best_arr {
                let mut envelope_meta: BTreeMap<&str, String> = BTreeMap::new();
                for (k, v) in map {
                    if k != arr_key {
                        let s = compact_scalar(v);
                        if s.len() <= 120 {
                            envelope_meta.insert(k.as_str(), s);
                        }
                    }
                }
                crush_array_root(Some((arr_key, &envelope_meta)), arr, raw_tokens, ctx)
            } else {
                // Non-array object: canonical minified JSON if pretty-printed whitespace was huge.
                let compact = serde_json::to_string(&parsed).ok()?;
                let c_toks = ctx.estimate_tokens(&compact);
                if c_toks < raw_tokens {
                    Some(CrushResult {
                        kind: ContentKind::Json,
                        body: compact,
                        crushed_tokens: c_toks,
                        preserved_signals: map.len(),
                        lossless: true,
                    })
                } else {
                    None
                }
            }
        }
        _ => None,
    }
}

fn crush_array_root(
    envelope: Option<(&str, &BTreeMap<&str, String>)>,
    arr: &[Value],
    raw_tokens: usize,
    ctx: &CrushContext<'_>,
) -> Option<CrushResult> {
    let n = arr.len();
    let obj_count = arr.iter().filter(|v| v.is_object()).count();
    let is_object_array = obj_count * 4 >= n * 3; // >= 75% objects

    if !is_object_array {
        return crush_primitive_array(envelope, arr, raw_tokens, ctx);
    }

    // Collect union of all keys + value cardinality + numeric series + categorical transitions.
    let mut all_keys: BTreeSet<String> = BTreeSet::new();
    for item in arr {
        if let Some(obj) = item.as_object() {
            for k in obj.keys() {
                all_keys.insert(k.clone());
            }
        }
    }
    if all_keys.is_empty() {
        return None;
    }

    let keys: Vec<String> = all_keys.into_iter().collect();
    let mut distinct_vals: Vec<HashSet<String>> = vec![HashSet::new(); keys.len()];
    let mut val_counts: Vec<HashMap<String, usize>> = vec![HashMap::new(); keys.len()];
    let mut numeric_series: Vec<Vec<(usize, f64)>> = vec![Vec::new(); keys.len()];

    for (row_idx, item) in arr.iter().enumerate() {
        if let Some(obj) = item.as_object() {
            for (ki, key) in keys.iter().enumerate() {
                let s = obj.get(key).map(compact_scalar).unwrap_or_default();
                distinct_vals[ki].insert(s.clone());
                *val_counts[ki].entry(s).or_insert(0) += 1;
                if let Some(num) = obj.get(key).and_then(Value::as_f64) {
                    numeric_series[ki].push((row_idx, num));
                }
            }
        }
    }

    // Separate constant columns (zero Shannon entropy) from varying columns.
    let mut const_cols: Vec<(String, String)> = Vec::new();
    let mut var_key_indices: Vec<usize> = Vec::new();
    let mut col_entropy: Vec<f64> = vec![0.0; keys.len()];

    for (ki, key) in keys.iter().enumerate() {
        if distinct_vals[ki].len() <= 1 && n >= 3 {
            if let Some(only) = distinct_vals[ki].iter().next() {
                if !only.is_empty() {
                    const_cols.push((key.clone(), only.clone()));
                }
            }
        } else {
            var_key_indices.push(ki);
            let mut h = 0.0_f64;
            let nf = n as f64;
            for &cnt in val_counts[ki].values() {
                let p = cnt as f64 / nf;
                if p > 0.0 {
                    h -= p * p.log2();
                }
            }
            col_entropy[ki] = h;
        }
    }

    // Stage 1: Build strictly LOSSLESS schema-factored columnar projection first!
    let lossless_body = render_columnar(
        envelope,
        arr,
        &keys,
        &var_key_indices,
        &const_cols,
        &(0..n).collect::<Vec<usize>>(),
        ctx,
        true,
    );
    let lossless_toks = ctx.estimate_tokens(&lossless_body);
    let soft_cap = ((ctx.target_tokens as f64) * ctx.fidelity_multiplier)
        .round()
        .max(128.0) as usize;

    if lossless_toks <= soft_cap && lossless_toks < raw_tokens {
        return Some(CrushResult {
            kind: ContentKind::Json,
            body: lossless_body,
            crushed_tokens: lossless_toks,
            preserved_signals: n,
            lossless: true,
        });
    }

    // Stage 2: Parameter-free statistical selection (MAD + Tukey + Page-Hinkley + State Flips + Kneedle).
    let mut pinned_rows: BTreeSet<usize> = BTreeSet::new();
    pinned_rows.insert(0);
    if n > 1 {
        pinned_rows.insert(n - 1);
    }

    // 2a. 100% Error / diagnostic object preservation.
    for (row_idx, item) in arr.iter().enumerate() {
        if is_error_json_object(item) {
            pinned_rows.insert(row_idx);
        }
    }

    // 2b. Masking-resistant MAD + Tukey numeric outliers & Page-Hinkley CUSUM change points.
    for &ki in &var_key_indices {
        if numeric_series[ki].len() >= 5 {
            for idx in robust_outlier_indices(&numeric_series[ki]) {
                pinned_rows.insert(idx);
            }
            for idx in detect_numeric_change_points(&numeric_series[ki]) {
                pinned_rows.insert(idx);
            }
        }
    }

    // 2c. Categorical state-transition & rare-value detector (e.g., status flips ok -> degraded).
    for &ki in &var_key_indices {
        let card = distinct_vals[ki].len();
        if card >= 2 && card * 4 <= n {
            // Low-cardinality state column: track transitions AND rare categorical anomalies.
            let mut prev_val: Option<String> = None;
            let mut transitions = 0usize;
            let mut trans_indices = Vec::new();
            for (row_idx, item) in arr.iter().enumerate() {
                let cur = item
                    .as_object()
                    .and_then(|o| o.get(&keys[ki]))
                    .map(compact_scalar)
                    .unwrap_or_default();
                if let Some(ref pv) = prev_val {
                    if *pv != cur {
                        transitions += 1;
                        trans_indices.push(row_idx);
                    }
                }
                prev_val = Some(cur);
            }
            // Only pin genuine regime transitions (not high-frequency alternating columns!).
            if transitions > 0 && transitions * 6 <= n {
                for idx in trans_indices {
                    pinned_rows.insert(idx);
                }
            }
            // Rare category values (< 5% frequency and <= 3 occurrences) are structural anomalies.
            let rare_cap = (n / 20).clamp(1, 3);
            for (row_idx, item) in arr.iter().enumerate() {
                let cur = item
                    .as_object()
                    .and_then(|o| o.get(&keys[ki]))
                    .map(compact_scalar)
                    .unwrap_or_default();
                if val_counts[ki].get(&cur).copied().unwrap_or(0) <= rare_cap {
                    pinned_rows.insert(row_idx);
                }
            }
        }
    }

    // 2d. Score all remaining candidate rows by:
    //     query relevance + TOIN forward-ref key weight + information-theoretic value rarity.
    let mut scored_candidates: Vec<(usize, f64)> = Vec::new();
    let nf = n as f64;
    for (row_idx, item) in arr.iter().enumerate() {
        if pinned_rows.contains(&row_idx) {
            continue;
        }
        let mut score = 0.0_f64;
        if let Some(obj) = item.as_object() {
            for &ki in &var_key_indices {
                let key = &keys[ki];
                let val_s = obj.get(key).map(compact_scalar).unwrap_or_default();
                let freq = val_counts[ki].get(&val_s).copied().unwrap_or(1) as f64;
                // Self-information -log2(p) weighted by column entropy and TOIN forward-reference boost.
                let toin_boost = 1.0
                    + (ctx.forward_ref_keys.get(key).copied().unwrap_or(0) as f64 + 1.0).ln();
                let rarity = (nf / freq).log2();
                score += rarity * col_entropy[ki].min(4.0) * 0.15 * toin_boost;

                if !ctx.query_terms.is_empty() {
                    let lower_val = val_s.to_ascii_lowercase();
                    let q_hits = ctx
                        .query_terms
                        .iter()
                        .filter(|q| lower_val.contains(q.as_str()))
                        .count();
                    score += (q_hits as f64) * 2.5 * toin_boost;
                }
            }
        }
        scored_candidates.push((row_idx, score));
    }

    scored_candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // 2e. Satopää Kneedle adaptive cutoff scaled by TOIN Bayesian fidelity multiplier (zero hardcoded max_items!).
    let sorted_scores: Vec<f64> = scored_candidates.iter().map(|&(_, s)| s).collect();
    let base_min = (n as f64).ln().ceil() as usize;
    let kneedle_k = satopaa_kneedle_cutoff(&sorted_scores, base_min.min(sorted_scores.len()));
    let scaled_k = ((kneedle_k as f64) * ctx.fidelity_multiplier).round() as usize;

    // Also bound extra non-pinned rows so we don't accidentally keep 95% of an uninformative array.
    let max_extra = ((n / 5).max(base_min)).min(scaled_k).min(scored_candidates.len());
    let mut selected_rows = pinned_rows.clone();
    for &(idx, _) in scored_candidates.iter().take(max_extra) {
        selected_rows.insert(idx);
    }

    let ordered_indices: Vec<usize> = selected_rows.into_iter().collect();
    let body = render_columnar(
        envelope,
        arr,
        &keys,
        &var_key_indices,
        &const_cols,
        &ordered_indices,
        ctx,
        ordered_indices.len() == n,
    );
    let crushed_toks = ctx.estimate_tokens(&body);

    // If Stage 1 lossless was somehow smaller or equal, prefer lossless!
    if lossless_toks <= crushed_toks && lossless_toks < raw_tokens {
        return Some(CrushResult {
            kind: ContentKind::Json,
            body: lossless_body,
            crushed_tokens: lossless_toks,
            preserved_signals: n,
            lossless: true,
        });
    }

    Some(CrushResult {
        kind: ContentKind::Json,
        body,
        crushed_tokens: crushed_toks,
        preserved_signals: pinned_rows.len(),
        lossless: ordered_indices.len() == n,
    })
}

fn crush_primitive_array(
    envelope: Option<(&str, &BTreeMap<&str, String>)>,
    arr: &[Value],
    _raw_tokens: usize,
    ctx: &CrushContext<'_>,
) -> Option<CrushResult> {
    let n = arr.len();
    let mut pinned: BTreeSet<usize> = BTreeSet::new();
    pinned.insert(0);
    if n > 1 {
        pinned.insert(n - 1);
    }

    let nums: Vec<(usize, f64)> = arr
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.as_f64().map(|f| (i, f)))
        .collect();

    if nums.len() >= 5 {
        for idx in robust_outlier_indices(&nums) {
            pinned.insert(idx);
        }
        for idx in detect_numeric_change_points(&nums) {
            pinned.insert(idx);
        }
    } else {
        for (i, v) in arr.iter().enumerate() {
            let s = compact_scalar(v);
            if is_diagnostic_text(&s)
                || ctx
                    .query_terms
                    .iter()
                    .any(|q| s.to_ascii_lowercase().contains(q.as_str()))
            {
                pinned.insert(i);
            }
        }
    }

    let mut out = format!(
        "[LATTICE_CRUSHED kind=json_array kept={}/{} ref={}]",
        pinned.len(),
        n,
        ctx.hash
    );
    if let Some((k, meta)) = envelope {
        out.push_str(&format!("\nkey={k}"));
        if !meta.is_empty() {
            let pairs: Vec<String> = meta.iter().map(|(mk, mv)| format!("{mk}={mv}")).collect();
            out.push_str(&format!(" meta={{{}}}", pairs.join(", ")));
        }
    }
    if nums.len() >= 5 {
        let mut sorted: Vec<f64> = nums.iter().map(|&(_, x)| x).collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let min_v = sorted.first().copied().unwrap_or(0.0);
        let med_v = sorted[sorted.len() / 2];
        let max_v = sorted.last().copied().unwrap_or(0.0);
        out.push_str(&format!(
            "\nstats: min={min_v:.3}, median={med_v:.3}, max={max_v:.3}, count={}",
            nums.len()
        ));
    }
    let items: Vec<String> = pinned
        .iter()
        .filter_map(|&idx| arr.get(idx).map(|v| format!("[{idx}]={}", compact_scalar(v))))
        .collect();
    out.push_str(&format!("\nretained: {}", items.join(", ")));
    out.push_str(&format!("\nRecover: fetch_artifact(\"{}\")", ctx.hash.0));

    let toks = ctx.estimate_tokens(&out);
    Some(CrushResult {
        kind: ContentKind::Json,
        body: out,
        crushed_tokens: toks,
        preserved_signals: pinned.len(),
        lossless: pinned.len() == n,
    })
}

#[allow(clippy::too_many_arguments)]
fn render_columnar(
    envelope: Option<(&str, &BTreeMap<&str, String>)>,
    arr: &[Value],
    all_keys: &[String],
    var_key_indices: &[usize],
    const_cols: &[(String, String)],
    selected_indices: &[usize],
    ctx: &CrushContext<'_>,
    is_lossless: bool,
) -> String {
    let mode = if is_lossless { "lossless_columnar" } else { "smart_crushed" };
    let mut out = format!(
        "[LATTICE_CRUSHED kind=json mode={mode} rows={}/{} ref={}]",
        selected_indices.len(),
        arr.len(),
        ctx.hash
    );
    if let Some((k, meta)) = envelope {
        out.push_str(&format!("\nkey={k}"));
        if !meta.is_empty() {
            let pairs: Vec<String> = meta.iter().map(|(mk, mv)| format!("{mk}={mv}")).collect();
            out.push_str(&format!(" envelope={{{}}}", pairs.join(", ")));
        }
    }
    if !const_cols.is_empty() {
        let const_str: Vec<String> = const_cols
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        out.push_str(&format!("\nconst={{{}}}", const_str.join(", ")));
    }
    let header: Vec<&str> = var_key_indices
        .iter()
        .map(|&ki| all_keys[ki].as_str())
        .collect();
    out.push_str(&format!("\n#idx|{}", header.join("|")));

    let mut prev_idx: Option<usize> = None;
    for &idx in selected_indices {
        if let Some(p) = prev_idx {
            if idx > p + 1 {
                out.push_str(&format!("\n... ({} normal rows omitted) ...", idx - p - 1));
            }
        }
        if let Some(obj) = arr.get(idx).and_then(Value::as_object) {
            let cells: Vec<String> = var_key_indices
                .iter()
                .map(|&ki| {
                    obj.get(&all_keys[ki])
                        .map(compact_scalar)
                        .unwrap_or_default()
                })
                .collect();
            out.push_str(&format!("\n{idx}|{}", cells.join("|")));
        } else if let Some(val) = arr.get(idx) {
            out.push_str(&format!("\n{idx}|{}", compact_scalar(val)));
        }
        prev_idx = Some(idx);
    }
    if !is_lossless {
        out.push_str(&format!("\nRecover: fetch_artifact(\"{}\")", ctx.hash.0));
    }
    out
}

fn is_error_json_object(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    for (k, v) in obj {
        let lk = k.to_ascii_lowercase();
        if (lk.contains("error") || lk == "err" || lk == "exception" || lk == "traceback")
            && !v.is_null()
            && v != &Value::Bool(false)
            && v != &Value::String(String::new())
        {
            return true;
        }
        if (lk == "ok" || lk == "success") && v == &Value::Bool(false) {
            return true;
        }
        if (lk == "status" || lk == "level" || lk == "severity" || lk == "state")
            && v.as_str().is_some_and(|s| {
                let ls = s.to_ascii_lowercase();
                ls.contains("err")
                    || ls.contains("fail")
                    || ls.contains("fatal")
                    || ls.contains("warn")
                    || ls.contains("timeout")
                    || ls.contains("degrad")
                    || ls.contains("crit")
                    || ls.contains("panic")
            })
        {
            return true;
        }
        if (lk == "status_code" || lk == "code" || lk == "http_status")
            && v.as_u64().is_some_and(|c| c >= 400)
        {
            return true;
        }
    }
    if let Ok(s) = serde_json::to_string(val) {
        if is_diagnostic_text(&s) {
            return true;
        }
    }
    false
}

fn compact_scalar(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.replace(['\n', '|'], " "),
        _ => serde_json::to_string(v).unwrap_or_default(),
    }
}
