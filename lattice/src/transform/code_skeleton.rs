//! Zero-LLM Structural Source-Code Skeletonizer with 1-Hop Dependency Closure & Syntax Verification.
//!
//! Serves as Tier-1 resolution degradation (`Full -> Crushed(CodeSkeleton) -> Stub`) for
//! large reference source files: preserves imports, type/struct/trait/class definitions,
//! function signatures, doc comments, error lines, AND full bodies of functions referencing
//! active working-set symbols, while folding cold bodies into Merkle-backed anchors.
//! Runs a fail-open delimiter-balance verifier (`{}`, `()`, `[]`) before accepting.

use crate::transform::{is_diagnostic_text, ContentKind, CrushContext, CrushResult};

pub fn looks_like_source_code(text: &str) -> bool {
    let mut score = 0usize;
    for line in text.lines().take(60) {
        let t = line.trim();
        if t.starts_with("pub fn ")
            || t.starts_with("fn ")
            || t.starts_with("async fn ")
            || t.starts_with("pub struct ")
            || t.starts_with("struct ")
            || t.starts_with("impl ")
            || t.starts_with("use ")
            || t.starts_with("import ")
            || t.starts_with("export ")
            || t.starts_with("function ")
            || t.starts_with("def ")
            || t.starts_with("class ")
            || t.starts_with("func ")
            || t.starts_with("package ")
        {
            score += 1;
        }
    }
    score >= 3
}

/// Folds cold brace-delimited function bodies while preserving signatures, types, imports,
/// and 1-hop active-symbol bodies. Fails open if delimiter verification fails.
pub fn skeletonize_code(raw: &str, ctx: &CrushContext<'_>) -> Option<CrushResult> {
    let lines: Vec<&str> = raw.lines().collect();
    let n = lines.len();
    if n < 24 {
        return None;
    }

    let mut out: Vec<String> = Vec::with_capacity(n / 2 + 8);
    out.push(format!(
        "// [LATTICE_SKELETON lines={n} ref={}]",
        ctx.hash
    ));

    let mut i = 0usize;
    let mut kept_bodies = 0usize;
    let mut folded_bodies = 0usize;

    while i < n {
        let line = lines[i];
        let trimmed = line.trim();

        // Detect start of a brace-delimited function/method block (Rust, TS/JS, Go, Java, C/C++).
        if is_function_header(trimmed) && line.contains('{') && !line.trim_end().ends_with('}') {
            // Find matching closing brace line.
            if let Some(end_idx) = find_matching_brace_line(&lines, i) {
                let body_len = end_idx.saturating_sub(i);
                if body_len >= 4 {
                    let block_text = lines[i..=end_idx].join("\n");
                    let touches_active = block_references_active(&block_text, ctx);
                    let has_error = is_diagnostic_text(&block_text);

                    if touches_active || has_error {
                        // 1-hop dependency closure: keep relevant function body verbatim!
                        for &bl in &lines[i..=end_idx] {
                            out.push(bl.to_string());
                        }
                        kept_bodies += 1;
                    } else {
                        // Fold cold function body cleanly preserving exact signature & brace balance!
                        let sig_prefix = line.trim_end();
                        out.push(format!(
                            "{sig_prefix} /* ... L{}..L{} ({body_len} lines) fetch_artifact(\"{}\") */ }}",
                            i + 1,
                            end_idx + 1,
                            ctx.hash.short()
                        ));
                        folded_bodies += 1;
                    }
                    i = end_idx + 1;
                    continue;
                }
            }
        }

        out.push(line.to_string());
        i += 1;
    }

    if folded_bodies == 0 {
        return None;
    }

    let body = out.join("\n");
    // Fail-open syntax sanity gate: verify balanced delimiters before accepting!
    if !verify_delimiter_balance(&body) {
        return None;
    }

    let crushed_tokens = ctx.estimate_tokens(&body);
    Some(CrushResult {
        kind: ContentKind::SourceCode,
        body,
        crushed_tokens,
        preserved_signals: kept_bodies + folded_bodies,
        lossless: false,
    })
}

fn is_function_header(trimmed: &str) -> bool {
    trimmed.starts_with("pub fn ")
        || trimmed.starts_with("pub(crate) fn ")
        || trimmed.starts_with("pub async fn ")
        || trimmed.starts_with("async fn ")
        || trimmed.starts_with("fn ")
        || trimmed.starts_with("func ")
        || trimmed.starts_with("function ")
        || trimmed.starts_with("export function ")
        || trimmed.starts_with("export async function ")
        || trimmed.starts_with("async function ")
}

fn find_matching_brace_line(lines: &[&str], start: usize) -> Option<usize> {
    let mut depth = 0i32;
    let mut saw_open = false;
    for (idx, &line) in lines.iter().enumerate().skip(start) {
        let mut in_str: Option<char> = None;
        let mut escaped = false;
        let bytes: Vec<char> = line.chars().collect();
        let mut c_idx = 0usize;
        while c_idx < bytes.len() {
            let ch = bytes[c_idx];
            if let Some(q) = in_str {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == q {
                    in_str = None;
                }
            } else {
                if ch == '/' && c_idx + 1 < bytes.len() && bytes[c_idx + 1] == '/' {
                    break; // line comment
                }
                if ch == '"' || ch == '\'' {
                    in_str = Some(ch);
                } else if ch == '{' {
                    depth += 1;
                    saw_open = true;
                } else if ch == '}' {
                    depth -= 1;
                    if saw_open && depth == 0 {
                        return Some(idx);
                    }
                }
            }
            c_idx += 1;
        }
    }
    None
}

fn block_references_active(block: &str, ctx: &CrushContext<'_>) -> bool {
    if !ctx.active_symbols.is_empty() {
        for sym in ctx.active_symbols {
            if sym.len() >= 4 && block.contains(sym.as_str()) {
                return true;
            }
        }
    }
    if !ctx.query_terms.is_empty() {
        let lower = block.to_ascii_lowercase();
        let hits = ctx
            .query_terms
            .iter()
            .filter(|q| q.len() >= 4 && lower.contains(q.as_str()))
            .count();
        if hits >= 2 {
            return true;
        }
    }
    false
}

/// Fail-open syntax balance checker ignoring strings and comments.
pub fn verify_delimiter_balance(code: &str) -> bool {
    let mut brace = 0i32;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut in_block_comment = false;

    for line in code.lines() {
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0usize;
        let mut in_str: Option<char> = None;
        let mut escaped = false;

        while i < chars.len() {
            let ch = chars[i];
            if in_block_comment {
                if ch == '*' && i + 1 < chars.len() && chars[i + 1] == '/' {
                    in_block_comment = false;
                    i += 2;
                    continue;
                }
                i += 1;
                continue;
            }
            if let Some(q) = in_str {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == q {
                    in_str = None;
                }
                i += 1;
                continue;
            }
            if ch == '/' && i + 1 < chars.len() {
                if chars[i + 1] == '/' {
                    break;
                }
                if chars[i + 1] == '*' {
                    in_block_comment = true;
                    i += 2;
                    continue;
                }
            }
            match ch {
                '"' => in_str = Some('"'),
                '{' => brace += 1,
                '}' => {
                    brace -= 1;
                    if brace < 0 {
                        return false;
                    }
                }
                '(' => paren += 1,
                ')' => {
                    paren -= 1;
                    if paren < 0 {
                        return false;
                    }
                }
                '[' => bracket += 1,
                ']' => {
                    bracket -= 1;
                    if bracket < 0 {
                        return false;
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    brace == 0 && paren == 0 && bracket == 0 && !in_block_comment
}
