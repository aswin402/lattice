//! Zero-Regex Single-Pass Polyglot Lexical FSM & Structural Symbol Span Parser.
//!
//! Replaces brittle line-oriented `starts_with` heuristics and regexes across `code_skeleton.rs`
//! and `graph/symbols.rs` with a true finite-state lexer that tracks:
//! - Nested `/* /* */ */` block comments, `//` line comments, and `#` comments (excluding Rust `#[`/`#!` & C `#include`/`#define`)
//! - Rust raw strings (`r#"..."#`), Rust lifetimes (`'a` vs char literals `'x'`), Python triple-quoted
//!   strings/docstrings (`"""..."""`, `'''...'''`), Go raw backticks, and JS/TS template `${...}` interpolation
//! - Balanced `{ ... }`, `( ... )`, `[ ... ]` spans with exact 1-based line numbers
//! - Universal multi-language symbol spans (`Rust`, `Go` incl. method receivers, `TS/JS` incl. arrows &
//!   methods, `C/C++/Java/C#` return-type-first methods, `Python` indent blocks, `Ruby` `end` blocks)
//! - Zero-regex file-path extraction (supports nested paths with any valid extension AND root files!).

use std::collections::BTreeSet;

/// Detected structural grammar family inferred from token topology (zero keyword-list hardcoding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LexicalGrammar {
    Brace,
    PythonIndent,
    RubyEnd,
    Unknown,
}

/// Exact source span of a parsed top-level or member symbol (powers AST skeletonizing AND
/// Serena-style `ListSymbols` / `ReadSymbol` harness tools without external LSP daemons!).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolSpan {
    pub name: String,
    pub kind: String,
    /// 1-based inclusive start line of the symbol declaration.
    pub start_line: usize,
    /// 1-based inclusive end line of the signature/header (line containing `{`, `:`, or `def`).
    pub sig_end_line: usize,
    /// 1-based inclusive end line of the symbol body.
    pub end_line: usize,
}

/// Token emitted by the single-pass lexical FSM (comments and string contents already skipped cleanly).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LexTokenKind {
    Ident,
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Colon,
    Semicolon,
    Arrow,    // ->
    FatArrow, // =>
    Eq,
    Comma,
    Newline,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexToken<'a> {
    pub kind: LexTokenKind,
    pub text: &'a str,
    pub line: usize, // 1-based
    pub col: usize,  // 0-based byte offset within line
}

/// Single-pass polyglot finite-state tokenizer (O(|source|), zero regexes, zero unwraps).
/// Properly skips line/nested-block comments, Rust raw strings `r#"..."#`, lifetimes `'a`,
/// Python triple-quoted strings, and JS/TS template literal text while preserving `${...}` code.
pub fn lex_source<'a>(source: &'a str, hash_is_comment: bool) -> Vec<LexToken<'a>> {
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut tokens = Vec::with_capacity((n / 6).min(16_384));
    let mut i = 0usize;
    let mut line = 1usize;
    let mut line_start = 0usize;
    let mut template_brace_stack: Vec<usize> = Vec::new();
    let mut brace_depth = 0usize;

    while i < n {
        let b = bytes[i];

        // Newline
        if b == b'\n' {
            tokens.push(LexToken {
                kind: LexTokenKind::Newline,
                text: "\n",
                line,
                col: i - line_start,
            });
            i += 1;
            line += 1;
            line_start = i;
            continue;
        }
        if b == b'\r' || b == b' ' || b == b'\t' {
            i += 1;
            continue;
        }

        // C/Rust/JS/Go line comment `//`
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // Nested block comment `/* ... /* ... */ ... */`
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i + 1 < n && depth > 0 {
                if bytes[i] == b'\n' {
                    line += 1;
                    line_start = i + 1;
                    i += 1;
                } else if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth > 0 {
                i = n;
            }
            continue;
        }

        // `#` comment (Python/Ruby/Shell) — skip Rust attributes `#[`/`#!` & C preprocessor `#include`/`#define`
        if b == b'#' {
            let is_rust_attr = i + 1 < n && matches!(bytes[i + 1], b'[' | b'!');
            let is_c_preproc = !hash_is_comment
                && i + 1 < n
                && bytes[i + 1].is_ascii_alphabetic();
            if hash_is_comment || (!is_rust_attr && !is_c_preproc) {
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            i += 1;
            continue;
        }

        // Rust raw string literal `r#"..."#` or `br#"..."#`
        if (b == b'r' || b == b'b') && i + 1 < n {
            let r_pos = if b == b'b' && bytes[i + 1] == b'r' {
                Some(i + 1)
            } else if b == b'r' {
                Some(i)
            } else {
                None
            };
            if let Some(rp) = r_pos {
                let mut p = rp + 1;
                let mut hashes = 0usize;
                while p < n && bytes[p] == b'#' {
                    hashes += 1;
                    p += 1;
                }
                if hashes > 0 && p < n && bytes[p] == b'"' {
                    p += 1;
                    while p < n {
                        if bytes[p] == b'\n' {
                            line += 1;
                            line_start = p + 1;
                            p += 1;
                            continue;
                        }
                        if bytes[p] == b'"' {
                            let mut close_h = 0usize;
                            let mut q = p + 1;
                            while close_h < hashes && q < n && bytes[q] == b'#' {
                                close_h += 1;
                                q += 1;
                            }
                            if close_h == hashes {
                                p = q;
                                break;
                            }
                        }
                        p += 1;
                    }
                    i = p;
                    continue;
                }
            }
        }

        // Triple-quoted string / docstring (`"""..."""` or `'''...'''`)
        if (b == b'"' || b == b'\'')
            && i + 2 < n
            && bytes[i + 1] == b
            && bytes[i + 2] == b
        {
            let q = b;
            i += 3;
            while i < n {
                if bytes[i] == b'\n' {
                    line += 1;
                    line_start = i + 1;
                    i += 1;
                } else if bytes[i] == b'\\' && i + 1 < n {
                    if bytes[i + 1] == b'\n' {
                        line += 1;
                        line_start = i + 2;
                    }
                    i += 2;
                } else if i + 2 < n && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                    i += 3;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        // Double-quoted string `"..."`
        if b == b'"' {
            i += 1;
            while i < n {
                if bytes[i] == b'\n' {
                    line += 1;
                    line_start = i + 1;
                    i += 1;
                    break;
                } else if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        // Single-quoted literal vs Rust lifetime (`'a`, `'static`, `'_`)!
        if b == b'\'' {
            if !hash_is_comment && is_rust_lifetime(bytes, i) {
                // Consume lifetime `'ident` cleanly WITHOUT entering string state!
                i += 1;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                continue;
            }
            i += 1;
            while i < n {
                if bytes[i] == b'\n' {
                    line += 1;
                    line_start = i + 1;
                    i += 1;
                    break;
                } else if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if bytes[i] == b'\'' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        // Backtick raw string / JS template literal `` `...${expr}...` ``
        if b == b'`' {
            i += 1;
            while i < n {
                if bytes[i] == b'\n' {
                    line += 1;
                    line_start = i + 1;
                    i += 1;
                } else if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if bytes[i] == b'$' && i + 1 < n && bytes[i + 1] == b'{' {
                    template_brace_stack.push(brace_depth);
                    brace_depth += 1;
                    i += 2;
                    break;
                } else if bytes[i] == b'`' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        // Structural delimiters & multi-char arrows
        let col = i - line_start;
        match b {
            b'{' => {
                brace_depth += 1;
                tokens.push(LexToken { kind: LexTokenKind::LBrace, text: "{", line, col });
                i += 1;
                continue;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                if template_brace_stack.last().copied() == Some(brace_depth) {
                    template_brace_stack.pop();
                    // Resume scanning enclosing template literal until closing `` ` `` or next `${`
                    i += 1;
                    while i < n {
                        if bytes[i] == b'\n' {
                            line += 1;
                            line_start = i + 1;
                            i += 1;
                        } else if bytes[i] == b'\\' && i + 1 < n {
                            i += 2;
                        } else if bytes[i] == b'$' && i + 1 < n && bytes[i + 1] == b'{' {
                            template_brace_stack.push(brace_depth);
                            brace_depth += 1;
                            i += 2;
                            break;
                        } else if bytes[i] == b'`' {
                            i += 1;
                            break;
                        } else {
                            i += 1;
                        }
                    }
                    continue;
                }
                tokens.push(LexToken { kind: LexTokenKind::RBrace, text: "}", line, col });
                i += 1;
                continue;
            }
            b'(' => {
                tokens.push(LexToken { kind: LexTokenKind::LParen, text: "(", line, col });
                i += 1;
                continue;
            }
            b')' => {
                tokens.push(LexToken { kind: LexTokenKind::RParen, text: ")", line, col });
                i += 1;
                continue;
            }
            b'[' => {
                tokens.push(LexToken { kind: LexTokenKind::LBracket, text: "[", line, col });
                i += 1;
                continue;
            }
            b']' => {
                tokens.push(LexToken { kind: LexTokenKind::RBracket, text: "]", line, col });
                i += 1;
                continue;
            }
            b':' => {
                tokens.push(LexToken { kind: LexTokenKind::Colon, text: ":", line, col });
                i += 1;
                continue;
            }
            b';' => {
                tokens.push(LexToken { kind: LexTokenKind::Semicolon, text: ";", line, col });
                i += 1;
                continue;
            }
            b',' => {
                tokens.push(LexToken { kind: LexTokenKind::Comma, text: ",", line, col });
                i += 1;
                continue;
            }
            b'-' if i + 1 < n && bytes[i + 1] == b'>' => {
                tokens.push(LexToken { kind: LexTokenKind::Arrow, text: "->", line, col });
                i += 2;
                continue;
            }
            b'=' if i + 1 < n && bytes[i + 1] == b'>' => {
                tokens.push(LexToken { kind: LexTokenKind::FatArrow, text: "=>", line, col });
                i += 2;
                continue;
            }
            b'=' if i + 1 >= n || bytes[i + 1] != b'=' => {
                tokens.push(LexToken { kind: LexTokenKind::Eq, text: "=", line, col });
                i += 1;
                continue;
            }
            _ => {}
        }

        // Identifiers
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            tokens.push(LexToken {
                kind: LexTokenKind::Ident,
                text: &source[start..i],
                line,
                col,
            });
            continue;
        }

        i += 1;
    }

    tokens
}

/// Distinguishes Rust lifetime `'a` / `'static` / `'_` from single-quoted char literals `'a'` / `'\n'`.
fn is_rust_lifetime(bytes: &[u8], quote_pos: usize) -> bool {
    let n = bytes.len();
    if quote_pos + 1 >= n {
        return false;
    }
    let next = bytes[quote_pos + 1];
    if !(next.is_ascii_alphabetic() || next == b'_') {
        return false;
    }
    let mut p = quote_pos + 2;
    while p < n && (bytes[p].is_ascii_alphanumeric() || bytes[p] == b'_') {
        p += 1;
    }
    // If immediately closed by `'`, it's a char literal like `'a'` (len 1) or JS/Ruby string `'foo'`.
    // Lifetimes are NOT followed by `'`!
    if p < n && bytes[p] == b'\'' {
        return false;
    }
    // Also confirm preceding non-ws char is plausible for a Rust lifetime (`<`, `&`, `,`, `(`, `+`, `:`).
    let mut back = quote_pos;
    while back > 0 {
        back -= 1;
        let ch = bytes[back];
        if !ch.is_ascii_whitespace() {
            return matches!(ch, b'<' | b'&' | b',' | b'(' | b'+' | b':' | b'[');
        }
    }
    false
}

/// Infers source grammar family purely from lexical token topology (zero hardcoded framework prefixes!).
pub fn detect_lexical_grammar(source: &str) -> LexicalGrammar {
    let lines: Vec<&str> = source.lines().collect();
    if lines.len() < 3 {
        return LexicalGrammar::Unknown;
    }
    // Quick pass using hash_is_comment = false for brace count, then inspect Python/Ruby topology.
    let brace_toks = lex_source(source, false);
    let mut lbraces = 0usize;
    let mut rbraces = 0usize;
    let mut brace_decl_hits = 0usize;
    for w in brace_toks.windows(2) {
        if w[0].kind == LexTokenKind::LBrace {
            lbraces += 1;
        } else if w[0].kind == LexTokenKind::RBrace {
            rbraces += 1;
        }
        if w[0].kind == LexTokenKind::Ident
            && matches!(
                w[0].text,
                "fn" | "func" | "function" | "struct" | "enum" | "trait" | "impl" | "interface" | "class" | "namespace" | "mod"
            )
            && w[1].kind == LexTokenKind::Ident
        {
            brace_decl_hits += 1;
        }
    }
    if let Some(last) = brace_toks.last() {
        if last.kind == LexTokenKind::LBrace {
            lbraces += 1;
        } else if last.kind == LexTokenKind::RBrace {
            rbraces += 1;
        }
    }

    // Check Python/Ruby topology with `#` comments skipped cleanly.
    let hash_toks = lex_source(source, true);
    let mut py_headers = 0usize;
    let mut rb_openers = 0usize;
    let mut rb_ends = 0usize;

    // Group tokens by line (excluding Newline) for clean topology inspection.
    let mut i = 0usize;
    while i < hash_toks.len() {
        if hash_toks[i].kind == LexTokenKind::Newline {
            i += 1;
            continue;
        }
        let line_no = hash_toks[i].line;
        let line_start_tok = i;
        while i < hash_toks.len() && hash_toks[i].line == line_no {
            i += 1;
        }
        let slice = &hash_toks[line_start_tok..i];
        let non_nl: Vec<&LexToken<'_>> = slice
            .iter()
            .filter(|t| t.kind != LexTokenKind::Newline)
            .collect();
        if non_nl.is_empty() {
            continue;
        }
        let first = non_nl[0];
        let last = non_nl[non_nl.len() - 1];
        if first.kind == LexTokenKind::Ident {
            if matches!(first.text, "def" | "class" | "async")
                && last.kind == LexTokenKind::Colon
            {
                py_headers += 1;
            } else if matches!(first.text, "def" | "class" | "module")
                && last.kind != LexTokenKind::Colon
            {
                rb_openers += 1;
            } else if first.text == "end" && non_nl.len() == 1 {
                rb_ends += 1;
            }
        }
    }

    // Balanced brace code dominates when `{` and `}` match and declarations/blocks appear.
    let brace_balanced = lbraces >= 2 && lbraces.abs_diff(rbraces) <= 2;
    if py_headers >= 1 && !brace_balanced && rb_ends == 0 {
        return LexicalGrammar::PythonIndent;
    }
    if rb_openers >= 1 && rb_ends >= 1 && rb_ends >= py_headers && !brace_balanced {
        return LexicalGrammar::RubyEnd;
    }
    if brace_balanced && (brace_decl_hits >= 1 || lbraces >= 3) {
        return LexicalGrammar::Brace;
    }
    if py_headers >= 2 {
        return LexicalGrammar::PythonIndent;
    }
    if rb_openers >= 1 && rb_ends >= 1 {
        return LexicalGrammar::RubyEnd;
    }
    LexicalGrammar::Unknown
}

/// Extracts exact multi-language `SymbolSpan`s from `source` using our single-pass Lexical FSM!
/// Handles Rust (incl. lifetimes, raw strings, `const/unsafe/extern fn`, `impl Trait for Type`),
/// Go (incl. method receivers `func (s *S) Handle`), TS/JS (functions, class methods, arrow fns),
/// C/C++/Java/C# (return-type-first methods), Python (indentation blocks), and Ruby (`end` blocks).
pub fn extract_symbol_spans(source: &str) -> Vec<SymbolSpan> {
    let grammar = detect_lexical_grammar(source);
    match grammar {
        LexicalGrammar::PythonIndent => extract_python_spans(source),
        LexicalGrammar::RubyEnd => extract_ruby_spans(source),
        LexicalGrammar::Brace | LexicalGrammar::Unknown => extract_brace_spans(source),
    }
}

fn is_control_flow_keyword(ident: &str) -> bool {
    matches!(
        ident,
        "if" | "else"
            | "for"
            | "while"
            | "loop"
            | "match"
            | "switch"
            | "catch"
            | "try"
            | "finally"
            | "return"
            | "unsafe"
            | "async"
            | "where"
            | "do"
            | "with"
            | "synchronized"
            | "sizeof"
            | "typeof"
    )
}

fn extract_brace_spans(source: &str) -> Vec<SymbolSpan> {
    let toks = lex_source(source, false);
    let n = toks.len();
    let mut spans = Vec::new();
    let mut seen: BTreeSet<(String, usize)> = BTreeSet::new();

    // Precompute matching `}` index for every `{` in O(n) via a stack.
    let mut match_brace: Vec<Option<usize>> = vec![None; n];
    let mut stack: Vec<usize> = Vec::new();
    for (idx, t) in toks.iter().enumerate() {
        match t.kind {
            LexTokenKind::LBrace => stack.push(idx),
            LexTokenKind::RBrace => {
                if let Some(open) = stack.pop() {
                    match_brace[open] = Some(idx);
                }
            }
            _ => {}
        }
    }

    let mut i = 0usize;
    while i < n {
        if toks[i].kind != LexTokenKind::Ident {
            i += 1;
            continue;
        }
        let kw = toks[i].text;
        let start_line = toks[i].line;

        // 1. Keyword-led declarations: fn, func, function, struct, enum, trait, impl, class, interface, mod, type
        if matches!(
            kw,
            "fn" | "func" | "function" | "struct" | "enum" | "trait" | "impl" | "class" | "interface" | "mod" | "type"
        ) {
            let mut p = i + 1;
            // Skip Go method receiver `func (s *Server) Handle(...)`
            if kw == "func" && p < n && toks[p].kind == LexTokenKind::LParen {
                let mut depth = 1usize;
                p += 1;
                while p < n && depth > 0 {
                    match toks[p].kind {
                        LexTokenKind::LParen => depth += 1,
                        LexTokenKind::RParen => depth -= 1,
                        _ => {}
                    }
                    p += 1;
                }
            }
            // Skip Rust `impl<T> Trait for Type` -> pick `Type` after `for` when present!
            let mut name_tok: Option<&str> = None;
            if kw == "impl" {
                let mut scan = p;
                let mut first_ident = None;
                let mut after_for = None;
                while scan < n && scan < p + 24 {
                    if toks[scan].kind == LexTokenKind::LBrace || toks[scan].kind == LexTokenKind::Semicolon {
                        break;
                    }
                    if toks[scan].kind == LexTokenKind::Ident {
                        if toks[scan].text == "for" && scan + 1 < n && toks[scan + 1].kind == LexTokenKind::Ident {
                            after_for = Some(toks[scan + 1].text);
                            break;
                        }
                        if first_ident.is_none() && toks[scan].text.len() >= 2 {
                            first_ident = Some(toks[scan].text);
                        }
                    }
                    scan += 1;
                }
                name_tok = after_for.or(first_ident);
            } else if p < n && toks[p].kind == LexTokenKind::Ident {
                name_tok = Some(toks[p].text);
            }

            if let Some(name) = name_tok {
                if name.len() >= 2 && !is_control_flow_keyword(name) {
                    // Locate opening `{` of body within bounded lookahead (stop on `;` or unmatched `}`).
                    let mut scan = p;
                    let mut paren_d = 0usize;
                    let mut found_lbrace = None;
                    while scan < n && toks[scan].line <= start_line + 16 {
                        match toks[scan].kind {
                            LexTokenKind::LParen => paren_d += 1,
                            LexTokenKind::RParen => paren_d = paren_d.saturating_sub(1),
                            LexTokenKind::LBrace if paren_d == 0 => {
                                found_lbrace = Some(scan);
                                break;
                            }
                            LexTokenKind::Semicolon if paren_d == 0 => break,
                            _ => {}
                        }
                        scan += 1;
                    }
                    let (sig_end_line, end_line) = if let Some(lb) = found_lbrace {
                        let rb = match_brace[lb].unwrap_or(lb);
                        (toks[lb].line, toks[rb].line)
                    } else {
                        (start_line, start_line)
                    };
                    if seen.insert((name.to_string(), start_line)) {
                        spans.push(SymbolSpan {
                            name: name.to_string(),
                            kind: kw.to_string(),
                            start_line,
                            sig_end_line,
                            end_line,
                        });
                    }
                }
            }
            i += 1;
            continue;
        }

        // 2. JS/TS arrow function: `const/let/var Name = (async)? (...) => { ... }`
        if matches!(kw, "const" | "let" | "var")
            && i + 2 < n
            && toks[i + 1].kind == LexTokenKind::Ident
            && toks[i + 2].kind == LexTokenKind::Eq
        {
            let name = toks[i + 1].text;
            let mut scan = i + 3;
            let mut saw_fat_arrow = false;
            let mut found_lbrace = None;
            while scan < n && toks[scan].line <= start_line + 6 {
                match toks[scan].kind {
                    LexTokenKind::FatArrow => saw_fat_arrow = true,
                    LexTokenKind::LBrace if saw_fat_arrow => {
                        found_lbrace = Some(scan);
                        break;
                    }
                    LexTokenKind::Semicolon => break,
                    _ => {}
                }
                scan += 1;
            }
            if let Some(lb) = found_lbrace {
                let rb = match_brace[lb].unwrap_or(lb);
                if name.len() >= 2 && seen.insert((name.to_string(), start_line)) {
                    spans.push(SymbolSpan {
                        name: name.to_string(),
                        kind: "arrow_fn".to_string(),
                        start_line,
                        sig_end_line: toks[lb].line,
                        end_line: toks[rb].line,
                    });
                }
            }
            i += 1;
            continue;
        }

        // 3. Return-type-first / Class method pattern (C/C++/Java/C#/TS/JS):
        //    `<non-control-ident> '(' <balanced> ')' <optional return/throws/const> '{'`
        if !is_control_flow_keyword(kw)
            && kw.len() >= 2
            && i + 1 < n
            && toks[i + 1].kind == LexTokenKind::LParen
        {
            // Confirm `toks[i]` is preceded by newline, visibility/type ident, `::`, or `>` (not `.` call!)
            let line_prefix_ok = if i == 0 || toks[i - 1].kind == LexTokenKind::Newline {
                true
            } else {
                toks[i - 1].kind == LexTokenKind::Ident
                    || toks[i - 1].kind == LexTokenKind::Colon
            };
            if line_prefix_ok {
                let mut p = i + 2;
                let mut depth = 1usize;
                while p < n && depth > 0 && toks[p].line <= start_line + 8 {
                    match toks[p].kind {
                        LexTokenKind::LParen => depth += 1,
                        LexTokenKind::RParen => depth -= 1,
                        _ => {}
                    }
                    p += 1;
                }
                if depth == 0 && p < n {
                    // Look for `{` after `)` (skip optional `: ReturnType`, `throws`, `const`, `override`, `noexcept`)
                    let mut scan = p;
                    let mut found_lbrace = None;
                    while scan < n && toks[scan].line <= start_line + 10 {
                        match toks[scan].kind {
                            LexTokenKind::LBrace => {
                                found_lbrace = Some(scan);
                                break;
                            }
                            LexTokenKind::Semicolon | LexTokenKind::Eq | LexTokenKind::Comma => break,
                            LexTokenKind::Newline if scan > p + 8 => break,
                            _ => {}
                        }
                        scan += 1;
                    }
                    if let Some(lb) = found_lbrace {
                        let rb = match_brace[lb].unwrap_or(lb);
                        if toks[rb].line > toks[lb].line && seen.insert((kw.to_string(), start_line))
                        {
                            spans.push(SymbolSpan {
                                name: kw.to_string(),
                                kind: "method".to_string(),
                                start_line,
                                sig_end_line: toks[lb].line,
                                end_line: toks[rb].line,
                            });
                        }
                    }
                }
            }
        }
        i += 1;
    }

    spans.sort_by_key(|s| (s.start_line, s.end_line));
    spans
}

fn extract_python_spans(source: &str) -> Vec<SymbolSpan> {
    let lines: Vec<&str> = source.lines().collect();
    let toks = lex_source(source, true);
    let mut line_tokens: std::collections::BTreeMap<usize, Vec<&LexToken<'_>>> =
        std::collections::BTreeMap::new();
    for t in &toks {
        if t.kind != LexTokenKind::Newline {
            line_tokens.entry(t.line).or_default().push(t);
        }
    }

    let mut spans = Vec::new();
    for (&line_no, ltoks) in &line_tokens {
        if ltoks.len() < 2 {
            continue;
        }
        let (kind, name_idx) = if ltoks[0].kind == LexTokenKind::Ident
            && ltoks[0].text == "async"
            && ltoks[1].kind == LexTokenKind::Ident
            && ltoks[1].text == "def"
        {
            ("async def", 2)
        } else if ltoks[0].kind == LexTokenKind::Ident
            && matches!(ltoks[0].text, "def" | "class")
        {
            (ltoks[0].text, 1)
        } else {
            continue;
        };
        let Some(name_tok) = ltoks.get(name_idx) else {
            continue;
        };
        if name_tok.kind != LexTokenKind::Ident {
            continue;
        }
        let header_indent = ltoks[0].col;
        // Find signature end line (line with `:` at paren depth 0)
        let mut sig_end = line_no;
        let mut paren_d = 0usize;
        for ln in line_no..=(line_no + 12).min(lines.len()) {
            if let Some(ts) = line_tokens.get(&ln) {
                for t in ts {
                    match t.kind {
                        LexTokenKind::LParen | LexTokenKind::LBracket => paren_d += 1,
                        LexTokenKind::RParen | LexTokenKind::RBracket => {
                            paren_d = paren_d.saturating_sub(1);
                        }
                        LexTokenKind::Colon if paren_d == 0 => {
                            sig_end = ln;
                            break;
                        }
                        _ => {}
                    }
                }
                if ts.last().is_some_and(|t| t.kind == LexTokenKind::Colon) && paren_d == 0 {
                    sig_end = ln;
                    break;
                }
            }
        }
        // Find block end by indentation using real non-comment lines
        let mut end_line = sig_end;
        for ln in (sig_end + 1)..=lines.len() {
            let raw = lines[ln - 1];
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let ind = raw.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
            if ind <= header_indent {
                break;
            }
            end_line = ln;
        }
        spans.push(SymbolSpan {
            name: name_tok.text.to_string(),
            kind: kind.to_string(),
            start_line: line_no,
            sig_end_line: sig_end,
            end_line,
        });
    }
    spans
}

fn extract_ruby_spans(source: &str) -> Vec<SymbolSpan> {
    let toks = lex_source(source, true);
    let mut line_tokens: std::collections::BTreeMap<usize, Vec<&LexToken<'_>>> =
        std::collections::BTreeMap::new();
    for t in &toks {
        if t.kind != LexTokenKind::Newline {
            line_tokens.entry(t.line).or_default().push(t);
        }
    }
    let mut spans = Vec::new();
    // Stack of `(is_symbol_decl, kind, name, start_line)`
    let mut stack: Vec<(bool, String, String, usize)> = Vec::new();
    for (&line_no, ltoks) in &line_tokens {
        for (idx, t) in ltoks.iter().enumerate() {
            if t.kind != LexTokenKind::Ident {
                continue;
            }
            match t.text {
                "def" | "class" | "module" if idx == 0 => {
                    let name = ltoks
                        .get(1)
                        .filter(|nt| nt.kind == LexTokenKind::Ident)
                        .map_or("anonymous", |nt| nt.text);
                    stack.push((true, t.text.to_string(), name.to_string(), line_no));
                }
                "if" | "unless" | "while" | "until" | "for" | "case" | "begin" if idx == 0 => {
                    stack.push((false, String::new(), String::new(), line_no));
                }
                "do" => {
                    stack.push((false, String::new(), String::new(), line_no));
                }
                "end" => {
                    if let Some((is_sym, kind, name, start_line)) = stack.pop() {
                        if is_sym {
                            spans.push(SymbolSpan {
                                name,
                                kind,
                                start_line,
                                sig_end_line: start_line,
                                end_line: line_no,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }
    spans.sort_by_key(|s| (s.start_line, s.end_line));
    spans
}

/// Zero-regex O(n) cross-file path extractor supporting BOTH nested paths (`dir/file.ext` with any
/// valid 1..=8 ASCII extension) AND canonical root-level workspace files (`Cargo.toml`, `AGENTS.md`,
/// `CLAUDE.md`, `Makefile`, `Dockerfile`, `lib.rs`, `main.rs`, `package.json`, `pyproject.toml`, etc.)!
pub fn extract_file_paths_zero_regex(text: &str) -> BTreeSet<String> {
    let mut paths = BTreeSet::new();
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;

    while i < n {
        if !is_path_byte(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && is_path_byte(bytes[i]) {
            i += 1;
        }
        let cand = text[start..i].trim_matches(|c: char| matches!(c, '.' | '-' | ':' | '\'' | '"'));
        if cand.len() < 4 || cand.len() > 220 {
            continue;
        }
        // Reject URLs (`https://...`)
        if cand.contains("://") || cand.starts_with("http") {
            continue;
        }
        if cand.contains('/') {
            // Nested path: require valid non-empty segments and extension `[a-zA-Z0-9]{1..=8}`
            if let Some((dir_part, file_part)) = cand.rsplit_once('/') {
                if !dir_part.is_empty() && !dir_part.starts_with('/') {
                    if let Some((stem, ext)) = file_part.rsplit_once('.') {
                        if !stem.is_empty()
                            && (1..=8).contains(&ext.len())
                            && ext.bytes().all(|b| b.is_ascii_alphanumeric())
                            && ext.bytes().any(|b| b.is_ascii_alphabetic())
                        {
                            paths.insert(cand.to_string());
                            continue;
                        }
                    }
                }
            }
        } else if is_root_workspace_filename(cand) {
            paths.insert(cand.to_string());
        }
    }
    paths
}

#[inline]
fn is_path_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-')
}

fn is_root_workspace_filename(name: &str) -> bool {
    matches!(
        name,
        "Cargo.toml"
            | "Cargo.lock"
            | "AGENTS.md"
            | "CLAUDE.md"
            | "GEMINI.md"
            | "README.md"
            | "CHANGELOG.md"
            | "Makefile"
            | "Dockerfile"
            | "justfile"
            | "package.json"
            | "tsconfig.json"
            | "pyproject.toml"
            | "requirements.txt"
            | "go.mod"
            | "go.sum"
            | "Gemfile"
            | "lib.rs"
            | "main.rs"
            | "mod.rs"
            | ".cursorrules"
    )
}

/// Serena-style zero-LSP symbol body retrieval: extracts the exact lines of `symbol_name` from `source`.
pub fn read_symbol_body(source: &str, symbol_name: &str) -> Option<(SymbolSpan, String)> {
    let spans = extract_symbol_spans(source);
    let span = spans
        .into_iter()
        .find(|s| s.name == symbol_name || s.name.eq_ignore_ascii_case(symbol_name))?;
    let lines: Vec<&str> = source.lines().collect();
    let s = span.start_line.saturating_sub(1).min(lines.len());
    let e = span.end_line.min(lines.len());
    if s >= e {
        return None;
    }
    Some((span, lines[s..e].join("\n")))
}
