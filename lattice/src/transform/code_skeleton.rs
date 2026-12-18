//! Zero-LLM Polyglot Structural Source-Code Skeletonizer with 1-Hop Dependency Closure & Syntax Verification.
//!
//! Serves as Tier-1 resolution degradation (`Full -> Crushed(CodeSkeleton) -> Stub`) for
//! large reference source files across three structural grammar families:
//! 1. **Brace-scoped languages** (Rust, TypeScript/JavaScript, Go, Java, C/C++, C#, Swift, Kotlin)
//! 2. **Indentation-scoped languages** (Python: `def`/`async def`/`class`, decorators, multi-line
//!    signatures, opening docstrings, triple-quote/bracket continuation awareness)
//! 3. **Keyword-end languages** (Ruby: `def`/`class`/`module` .. `end` with exact block-depth balance)
//!
//! Every family preserves imports, type/class definitions, function signatures, diagnostics, AND
//! full bodies of functions referencing active working-set symbols (1-hop closure), while folding
//! cold bodies into Merkle-backed anchors. Strictly fail-open: verifies language-specific syntax
//! balance before accepting any transform.

use crate::transform::{is_diagnostic_text, ContentKind, CrushContext, CrushResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeFamily {
    Brace,
    PythonIndent,
    RubyEnd,
}

pub fn looks_like_source_code(text: &str) -> bool {
    let mut score = 0usize;
    for line in text.lines().take(80) {
        let t = line.trim();
        if t.starts_with("pub fn ")
            || t.starts_with("pub(crate) fn ")
            || t.starts_with("pub async fn ")
            || t.starts_with("fn ")
            || t.starts_with("async fn ")
            || t.starts_with("pub struct ")
            || t.starts_with("struct ")
            || t.starts_with("impl ")
            || t.starts_with("use ")
            || t.starts_with("import ")
            || t.starts_with("from ")
            || t.starts_with("export ")
            || t.starts_with("function ")
            || t.starts_with("async function ")
            || t.starts_with("def ")
            || t.starts_with("async def ")
            || t.starts_with("class ")
            || t.starts_with("module ")
            || t.starts_with("func ")
            || t.starts_with("package ")
            || t.starts_with("require ")
            || t.starts_with("require_relative ")
            || t.starts_with("@dataclass")
            || t.starts_with("@router.")
            || t.starts_with("@app.")
        {
            score += 1;
        }
    }
    score >= 3
}

/// Deterministically classifies the source language grammar family without hardcoded file extensions.
pub fn detect_code_family(raw: &str) -> CodeFamily {
    let mut py_signals = 0usize;
    let mut rb_signals = 0usize;
    let mut brace_signals = 0usize;

    for line in raw.lines().take(120) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("async def ")
            || (t.starts_with("def ") && t.ends_with(':'))
            || (t.starts_with("class ") && t.ends_with(':'))
            || (t.starts_with("from ") && t.contains(" import "))
            || t.starts_with("elif ")
            || t.starts_with("if __name__")
            || t.starts_with("@dataclass")
            || t.starts_with("@router.")
            || t.starts_with("@app.")
        {
            py_signals += 2;
        } else if t.starts_with("def ") && !t.contains('{') && !t.ends_with(':') {
            // Could be multi-line Python def OR Ruby def; inspect further.
            if t.contains('(') && !t.contains(')') {
                py_signals += 1;
            } else {
                rb_signals += 2;
            }
        } else if t == "end"
            || t.starts_with("module ")
            || t.starts_with("require_relative ")
            || t.starts_with("attr_reader ")
            || t.starts_with("attr_accessor ")
            || (t.starts_with("class ") && !t.contains('{') && !t.ends_with(':'))
        {
            rb_signals += 2;
        } else if t.starts_with("pub fn ")
            || t.starts_with("fn ")
            || t.starts_with("async fn ")
            || t.starts_with("func ")
            || t.starts_with("function ")
            || t.starts_with("export ")
            || t.starts_with("impl ")
            || t.starts_with("struct ")
            || t.ends_with('{')
        {
            brace_signals += 1;
        }
    }

    if py_signals >= 2 && py_signals >= rb_signals && py_signals >= brace_signals {
        CodeFamily::PythonIndent
    } else if rb_signals >= 3 && rb_signals > py_signals && rb_signals > brace_signals {
        CodeFamily::RubyEnd
    } else {
        CodeFamily::Brace
    }
}

/// Folds cold function/method bodies across brace, Python-indentation, and Ruby-end grammars
/// while preserving imports, classes/types, signatures, docstrings, diagnostics, and 1-hop active
/// symbol bodies. Strictly fails open if syntax verification fails.
pub fn skeletonize_code(raw: &str, ctx: &CrushContext<'_>) -> Option<CrushResult> {
    let lines: Vec<&str> = raw.lines().collect();
    if lines.len() < 24 {
        return None;
    }

    match detect_code_family(raw) {
        CodeFamily::PythonIndent => skeletonize_python(&lines, ctx),
        CodeFamily::RubyEnd => skeletonize_ruby(&lines, ctx),
        CodeFamily::Brace => skeletonize_brace(&lines, ctx),
    }
}

fn skeletonize_brace(lines: &[&str], ctx: &CrushContext<'_>) -> Option<CrushResult> {
    let n = lines.len();
    let mut out: Vec<String> = Vec::with_capacity(n / 2 + 8);
    out.push(format!(
        "// [LATTICE_SKELETON lang=brace lines={n} ref={}]",
        ctx.hash
    ));

    // Compute intra-file symbol specificity (IDF gate): ignore ubiquitous parameter/context
    // types (e.g. `AuditContext`, `Session`, `Result`) that appear in >1/3 of functions!
    let mut fn_spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut scan = 0usize;
    while scan < n {
        if is_brace_function_header(lines[scan].trim()) {
            if let Some(open_line) = find_header_open_brace_line(lines, scan) {
                let single_line_closed = open_line == scan && lines[scan].trim_end().ends_with('}');
                if !single_line_closed {
                    if let Some(end_idx) = find_matching_brace_line(lines, open_line) {
                        if end_idx.saturating_sub(open_line) >= 4 {
                            fn_spans.push((scan, open_line, end_idx));
                            scan = end_idx + 1;
                            continue;
                        }
                    }
                }
            }
        }
        scan += 1;
    }
    let distinctive_syms = filter_distinctive_symbols(
        lines,
        &fn_spans.iter().map(|&(s, _, e)| (s, e)).collect::<Vec<_>>(),
        ctx.active_symbols,
    );

    let mut i = 0usize;
    let mut kept_bodies = 0usize;
    let mut folded_bodies = 0usize;

    while i < n {
        let line = lines[i];
        let trimmed = line.trim();

        // Detect single-line or multi-line brace-delimited function/method header.
        if is_brace_function_header(trimmed) {
            if let Some(open_line) = find_header_open_brace_line(lines, i) {
                let single_line_closed = open_line == i && line.trim_end().ends_with('}');
                if !single_line_closed {
                    if let Some(end_idx) = find_matching_brace_line(lines, open_line) {
                        let body_len = end_idx.saturating_sub(open_line);
                        if body_len >= 4 {
                            let block_text = lines[i..=end_idx].join("\n");
                            let touches_active =
                                block_references_active(&block_text, &distinctive_syms, ctx);
                            let has_error = is_diagnostic_text(&block_text);

                            if touches_active || has_error {
                                for &bl in &lines[i..=end_idx] {
                                    out.push(bl.to_string());
                                }
                                kept_bodies += 1;
                            } else {
                                // Emit full multi-line signature verbatim up to the opening `{` line.
                                for &sl in &lines[i..open_line] {
                                    out.push(sl.to_string());
                                }
                                let sig_prefix = lines[open_line].trim_end();
                                out.push(format!(
                                    "{sig_prefix} /* ... L{}..L{} */ }}",
                                    open_line + 1,
                                    end_idx + 1,
                                ));
                                folded_bodies += 1;
                            }
                            i = end_idx + 1;
                            continue;
                        }
                    }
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

/// Indentation-scoped Python AST Skeletonizer.
/// Handles multi-line `def`/`async def` signatures, decorators, opening docstrings,
/// nested functions, triple-quoted strings, and 1-hop active-symbol body retention.
fn skeletonize_python(lines: &[&str], ctx: &CrushContext<'_>) -> Option<CrushResult> {
    let n = lines.len();
    let mut out: Vec<String> = Vec::with_capacity(n / 2 + 8);
    out.push(format!(
        "# [LATTICE_SKELETON lang=python lines={n} ref={}]",
        ctx.hash
    ));

    // Pre-scan Python function blocks for intra-file symbol specificity filtering.
    let mut py_spans: Vec<(usize, usize)> = Vec::new();
    let mut scan = 0usize;
    while scan < n {
        let trimmed = lines[scan].trim();
        if trimmed.starts_with("def ") || trimmed.starts_with("async def ") {
            let def_indent = leading_indent(lines[scan]);
            if let Some(sig_end) = find_python_sig_end(lines, scan) {
                if let Some((body_start, block_end, _)) =
                    find_python_block_bounds(lines, sig_end, def_indent)
                {
                    if block_end.saturating_sub(body_start) + 1 >= 4 {
                        py_spans.push((scan, block_end));
                        scan = block_end + 1;
                        continue;
                    }
                }
            }
        }
        scan += 1;
    }
    let distinctive_syms = filter_distinctive_symbols(lines, &py_spans, ctx.active_symbols);

    let mut i = 0usize;
    let mut kept_bodies = 0usize;
    let mut folded_bodies = 0usize;

    while i < n {
        let line = lines[i];
        let trimmed = line.trim();

        if trimmed.starts_with("def ") || trimmed.starts_with("async def ") {
            let def_indent = leading_indent(line);
            if let Some(sig_end) = find_python_sig_end(lines, i) {
                if let Some((body_start, block_end, body_indent)) =
                    find_python_block_bounds(lines, sig_end, def_indent)
                {
                    let body_len = block_end.saturating_sub(body_start) + 1;
                    if body_len >= 4 {
                        let block_text = lines[i..=block_end].join("\n");
                        let touches_active =
                            block_references_active(&block_text, &distinctive_syms, ctx);
                        let has_error = is_diagnostic_text(&block_text);

                        if touches_active || has_error {
                            for &bl in &lines[i..=block_end] {
                                out.push(bl.to_string());
                            }
                            kept_bodies += 1;
                        } else {
                            // Preserve exact signature lines verbatim.
                            for &sl in &lines[i..=sig_end] {
                                out.push(sl.to_string());
                            }
                            // Preserve concise opening docstring (1-3 lines) if present.
                            let doc_end = detect_short_python_docstring(lines, body_start, block_end);
                            let fold_start = if let Some(de) = doc_end {
                                for &dl in &lines[body_start..=de] {
                                    out.push(dl.to_string());
                                }
                                de + 1
                            } else {
                                body_start
                            };
                            let indent_str = " ".repeat(body_indent);
                            if fold_start <= block_end {
                                out.push(format!(
                                    "{indent_str}pass  # ... L{}..L{}",
                                    fold_start + 1,
                                    block_end + 1,
                                ));
                                folded_bodies += 1;
                            }
                        }
                        i = block_end + 1;
                        continue;
                    }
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
    if !verify_python_syntax(&body) {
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

/// Keyword-`end` Ruby AST Skeletonizer.
fn skeletonize_ruby(lines: &[&str], ctx: &CrushContext<'_>) -> Option<CrushResult> {
    let n = lines.len();
    let mut out: Vec<String> = Vec::with_capacity(n / 2 + 8);
    out.push(format!(
        "# [LATTICE_SKELETON lang=ruby lines={n} ref={}]",
        ctx.hash
    ));

    let mut rb_spans: Vec<(usize, usize)> = Vec::new();
    let mut scan = 0usize;
    while scan < n {
        let trimmed = lines[scan].trim();
        if trimmed.starts_with("def ") && !trimmed.ends_with(" end") {
            if let Some(end_idx) = find_ruby_matching_end(lines, scan) {
                if end_idx.saturating_sub(scan + 1) >= 4 {
                    rb_spans.push((scan, end_idx));
                    scan = end_idx + 1;
                    continue;
                }
            }
        }
        scan += 1;
    }
    let distinctive_syms = filter_distinctive_symbols(lines, &rb_spans, ctx.active_symbols);

    let mut i = 0usize;
    let mut kept_bodies = 0usize;
    let mut folded_bodies = 0usize;

    while i < n {
        let line = lines[i];
        let trimmed = line.trim();

        if trimmed.starts_with("def ") && !trimmed.ends_with(" end") {
            if let Some(end_idx) = find_ruby_matching_end(lines, i) {
                let body_len = end_idx.saturating_sub(i + 1);
                if body_len >= 4 {
                    let block_text = lines[i..=end_idx].join("\n");
                    let touches_active =
                        block_references_active(&block_text, &distinctive_syms, ctx);
                    let has_error = is_diagnostic_text(&block_text);

                    if touches_active || has_error {
                        for &bl in &lines[i..=end_idx] {
                            out.push(bl.to_string());
                        }
                        kept_bodies += 1;
                    } else {
                        let indent_str = " ".repeat(leading_indent(line));
                        out.push(line.to_string());
                        out.push(format!(
                            "{indent_str}  # ... L{}..L{}",
                            i + 2,
                            end_idx,
                        ));
                        out.push(lines[end_idx].to_string());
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
    if !verify_ruby_balance(&body) {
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

fn leading_indent(line: &str) -> usize {
    let mut count = 0usize;
    for ch in line.chars() {
        match ch {
            ' ' => count += 1,
            '\t' => count += 4,
            _ => break,
        }
    }
    count
}

fn strip_hash_comment(line: &str) -> &str {
    let mut in_str: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if let Some(q) = in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_str = None;
            }
        } else if ch == '"' || ch == '\'' {
            in_str = Some(ch);
        } else if ch == '#' {
            return &line[..idx];
        }
    }
    line
}

/// Finds the line where a Python `def`/`async def` signature ends with `:` at paren depth 0.
fn find_python_sig_end(lines: &[&str], start: usize) -> Option<usize> {
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let max_sig_lines = (start + 16).min(lines.len());
    for (idx, &line) in lines.iter().enumerate().take(max_sig_lines).skip(start) {
        let code = strip_hash_comment(line).trim_end();
        let mut in_str: Option<char> = None;
        let mut escaped = false;
        for ch in code.chars() {
            if let Some(q) = in_str {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == q {
                    in_str = None;
                }
            } else {
                match ch {
                    '"' | '\'' => in_str = Some(ch),
                    '(' => paren += 1,
                    ')' => paren -= 1,
                    '[' => bracket += 1,
                    ']' => bracket -= 1,
                    _ => {}
                }
            }
        }
        if paren <= 0 && bracket <= 0 && code.ends_with(':') {
            return Some(idx);
        }
    }
    None
}

/// Finds `(first_body_line, last_body_line, body_indent)` for a Python indented suite,
/// safely handling blank lines, `#` comments, triple-quoted strings, and bracket continuations.
fn find_python_block_bounds(
    lines: &[&str],
    sig_end: usize,
    def_indent: usize,
) -> Option<(usize, usize, usize)> {
    let mut idx = sig_end + 1;
    // Skip leading blank lines or comments before first body statement.
    while idx < lines.len() {
        let t = lines[idx].trim();
        if t.is_empty() || t.starts_with('#') {
            idx += 1;
        } else {
            break;
        }
    }
    if idx >= lines.len() {
        return None;
    }
    let body_indent = leading_indent(lines[idx]);
    if body_indent <= def_indent {
        return None;
    }

    let body_start = idx;
    let mut last_non_empty = idx;
    let mut in_triple: Option<&str> = None;
    let mut delim_depth = 0i32;

    while idx < lines.len() {
        let line = lines[idx];
        let trimmed = line.trim();

        if in_triple.is_none() && delim_depth == 0 {
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                let ind = leading_indent(line);
                if ind <= def_indent {
                    break;
                }
                last_non_empty = idx;
            }
        } else if !trimmed.is_empty() {
            last_non_empty = idx;
        }

        // Track triple-quoted string & bracket continuation state across lines.
        update_python_multiline_state(line, &mut in_triple, &mut delim_depth);
        idx += 1;
    }

    if in_triple.is_some() || delim_depth != 0 {
        return None;
    }
    Some((body_start, last_non_empty, body_indent))
}

fn update_python_multiline_state(line: &str, in_triple: &mut Option<&'static str>, depth: &mut i32) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_single: Option<u8> = None;
    let mut escaped = false;

    while i < bytes.len() {
        if let Some(tq) = *in_triple {
            let tqb = tq.as_bytes();
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if i + 3 <= bytes.len() && &bytes[i..i + 3] == tqb {
                *in_triple = None;
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }

        if let Some(sq) = in_single {
            if escaped {
                escaped = false;
            } else if bytes[i] == b'\\' {
                escaped = true;
            } else if bytes[i] == sq {
                in_single = None;
            }
            i += 1;
            continue;
        }

        if bytes[i] == b'#' {
            break;
        }
        if i + 3 <= bytes.len() && &bytes[i..i + 3] == b"\"\"\"" {
            *in_triple = Some("\"\"\"");
            i += 3;
            continue;
        }
        if i + 3 <= bytes.len() && &bytes[i..i + 3] == b"'''" {
            *in_triple = Some("'''");
            i += 3;
            continue;
        }
        match bytes[i] {
            b'"' | b'\'' => in_single = Some(bytes[i]),
            b'(' | b'[' | b'{' => *depth += 1,
            b')' | b']' | b'}' => *depth -= 1,
            _ => {}
        }
        i += 1;
    }
}

fn detect_short_python_docstring(
    lines: &[&str],
    body_start: usize,
    block_end: usize,
) -> Option<usize> {
    let first = lines[body_start].trim();
    let delim = if first.starts_with("\"\"\"") {
        "\"\"\""
    } else if first.starts_with("'''") {
        "'''"
    } else {
        return None;
    };
    if first.len() >= 6 && first[3..].contains(delim) {
        return Some(body_start);
    }
    let max_doc = (body_start + 2).min(block_end);
    for (idx, &line) in lines
        .iter()
        .enumerate()
        .take(max_doc + 1)
        .skip(body_start + 1)
    {
        if line.contains(delim) {
            return Some(idx);
        }
    }
    None
}

/// Fail-open Python syntax sanity checker:
/// 1. Balanced `()`, `[]`, `{}` and triple-quoted strings outside `#` comments.
/// 2. Every `def`/`async def`/`class` suite header is followed by a strictly more-indented line.
pub fn verify_python_syntax(code: &str) -> bool {
    let lines: Vec<&str> = code.lines().collect();
    let mut in_triple: Option<&'static str> = None;
    let mut delim_depth = 0i32;

    for line in &lines {
        update_python_multiline_state(line, &mut in_triple, &mut delim_depth);
        if delim_depth < 0 {
            return false;
        }
    }
    if in_triple.is_some() || delim_depth != 0 {
        return false;
    }

    for (idx, &line) in lines.iter().enumerate() {
        let t = line.trim();
        if (t.starts_with("def ") || t.starts_with("async def ") || t.starts_with("class "))
            && strip_hash_comment(t).trim_end().ends_with(':')
        {
            let hdr_indent = leading_indent(line);
            let mut found_body = false;
            for &next_line in lines.iter().skip(idx + 1) {
                let nt = next_line.trim();
                if nt.is_empty() || nt.starts_with('#') {
                    continue;
                }
                if leading_indent(next_line) > hdr_indent {
                    found_body = true;
                }
                break;
            }
            if !found_body {
                return false;
            }
        }
    }
    true
}

fn ruby_block_delta(line: &str) -> i32 {
    let code = strip_hash_comment(line).trim();
    if code.is_empty() {
        return 0;
    }
    let mut delta = 0i32;
    let first_word = code.split_whitespace().next().unwrap_or("");
    if matches!(
        first_word,
        "def" | "class" | "module" | "if" | "unless" | "case" | "while" | "until" | "for" | "begin"
    ) {
        delta += 1;
    }
    if code.ends_with(" do") || code.contains(" do |") || code.contains(" do|") {
        delta += 1;
    }
    if first_word == "end" || code.ends_with(" end") {
        delta -= 1;
    }
    delta
}

fn find_ruby_matching_end(lines: &[&str], start: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (idx, &line) in lines.iter().enumerate().skip(start) {
        depth += ruby_block_delta(line);
        if idx > start && depth == 0 {
            return Some(idx);
        }
        if depth < 0 {
            return None;
        }
    }
    None
}

/// Fail-open Ruby syntax sanity verifier: balanced delimiters AND exact block-depth balance.
pub fn verify_ruby_balance(code: &str) -> bool {
    let mut depth = 0i32;
    for line in code.lines() {
        depth += ruby_block_delta(line);
        if depth < 0 {
            return false;
        }
    }
    depth == 0 && verify_delimiter_balance(code)
}

fn is_brace_function_header(trimmed: &str) -> bool {
    trimmed.starts_with("pub fn ")
        || trimmed.starts_with("pub(crate) fn ")
        || trimmed.starts_with("pub(super) fn ")
        || trimmed.starts_with("pub async fn ")
        || trimmed.starts_with("async fn ")
        || trimmed.starts_with("fn ")
        || trimmed.starts_with("func ")
        || trimmed.starts_with("function ")
        || trimmed.starts_with("export function ")
        || trimmed.starts_with("export async function ")
        || trimmed.starts_with("async function ")
        || trimmed.starts_with("public async ")
        || trimmed.starts_with("private async ")
        || trimmed.starts_with("protected async ")
}

fn find_header_open_brace_line(lines: &[&str], start: usize) -> Option<usize> {
    let limit = (start + 10).min(lines.len());
    for (idx, &line) in lines.iter().enumerate().take(limit).skip(start) {
        if line.contains('{') {
            return Some(idx);
        }
        if line.trim_end().ends_with(';') {
            return None; // trait/extern declaration without body
        }
    }
    None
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
                    break;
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

/// Information-theoretic intra-file symbol specificity filter:
/// Drops ubiquitous file-wide parameter/context types (appearing in >1/3 of functions when
/// a file has >= 5 functions) so 1-hop closure never degenerates into keeping 100% of a file.
fn filter_distinctive_symbols<'a>(
    lines: &[&str],
    spans: &[(usize, usize)],
    active_symbols: &'a std::collections::HashSet<String>,
) -> Vec<&'a str> {
    if active_symbols.is_empty() {
        return Vec::new();
    }
    if spans.len() < 5 {
        return active_symbols
            .iter()
            .filter(|s| s.len() >= 4)
            .map(String::as_str)
            .collect();
    }
    let max_allowed_hits = (spans.len() / 3).max(2);
    let block_texts: Vec<String> = spans.iter().map(|&(s, e)| lines[s..=e].join("\n")).collect();
    active_symbols
        .iter()
        .filter(|sym| {
            if sym.len() < 4 {
                return false;
            }
            let count = block_texts
                .iter()
                .filter(|blk| blk.contains(sym.as_str()))
                .count();
            count > 0 && count <= max_allowed_hits
        })
        .map(String::as_str)
        .collect()
}

fn block_references_active(
    block: &str,
    distinctive_syms: &[&str],
    ctx: &CrushContext<'_>,
) -> bool {
    for &sym in distinctive_syms {
        if block.contains(sym) {
            return true;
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
            if ch == '#' && chars.first().copied() != Some('/') {
                // Skip `#` line comments in Ruby/Python/shell contexts (ignore Rust `#[attr]`).
                let next_is_bracket = i + 1 < chars.len() && chars[i + 1] == '[';
                if !next_is_bracket {
                    break;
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
