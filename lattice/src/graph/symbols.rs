use crate::transform::lexer::{extract_file_paths_zero_regex, extract_symbol_spans};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Extracted symbol definition or reference inside a source file or tool output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedSymbols {
    pub definitions: Vec<(String, usize)>, // (symbol_name, 1-based line)
    pub references: BTreeSet<String>,
    pub file_paths: BTreeSet<String>,
}

/// Pluggable trait so any host harness can swap in Tree-sitter or LSP extractors.
pub trait SymbolExtractor: Send + Sync {
    fn extract(&self, text: &str) -> ExtractedSymbols;
}

/// Layer 3a: Zero-regex, zero-dependency universal polyglot symbol & reference extractor.
/// Powered by our single-pass Lexical FSM (`transform/lexer.rs`): handles Rust (incl. lifetimes,
/// raw strings, `impl Trait for Type`), Go (incl. method receivers), TS/JS (incl. arrow functions),
/// Python, Ruby, C/C++, Java, C#, and nested + root workspace paths with ZERO regexes!
#[derive(Debug, Default, Clone)]
pub struct UniversalSymbolExtractor;

impl SymbolExtractor for UniversalSymbolExtractor {
    fn extract(&self, text: &str) -> ExtractedSymbols {
        let mut definitions = Vec::new();
        let mut def_names = HashSet::new();
        let mut references = BTreeSet::new();

        // 1. Single-pass Lexical FSM symbol definitions (zero regexes, comment/string/lifetime safe!).
        for sp in extract_symbol_spans(text) {
            if sp.name.len() >= 2 && !is_keyword(&sp.name) {
                def_names.insert(sp.name.clone());
                definitions.push((sp.name, sp.start_line));
            }
        }

        // 2. Zero-regex path extractor (nested paths with ANY valid extension + canonical root files).
        let file_paths = extract_file_paths_zero_regex(text);

        // 3. Zero-regex cross-file import reference scanner (Python/JS/TS/Rust/Go/Ruby).
        if text.contains("import") || text.contains("use ") {
            for line in text.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("from ") {
                    if let Some((_, imported)) = rest.split_once(" import ") {
                        for part in imported.trim_matches(|c| c == '(' || c == ')').split(',') {
                            let name = part.split_whitespace().next().unwrap_or("").trim();
                            if name.len() >= 3 && !def_names.contains(name) && !is_keyword(name) {
                                references.insert(name.to_string());
                            }
                        }
                    }
                }
            }
        }

        // 4. Direct ASCII byte-scanner for high-signal identifiers (CamelCase or snake_case, len >= 4).
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        let mut emitted = 0usize;
        while i < n && emitted < 512 {
            let b = bytes[i];
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                let mut has_underscore = b == b'_';
                let mut has_upper = b.is_ascii_uppercase();
                let mut has_lower = b.is_ascii_lowercase();
                i += 1;
                while i < n {
                    let c = bytes[i];
                    if c.is_ascii_alphanumeric() || c == b'_' {
                        has_underscore |= c == b'_';
                        has_upper |= c.is_ascii_uppercase();
                        has_lower |= c.is_ascii_lowercase();
                        i += 1;
                    } else {
                        break;
                    }
                }
                if i - start >= 4 {
                    emitted += 1;
                    if has_underscore || (has_upper && has_lower) {
                        let s = &text[start..i];
                        if !def_names.contains(s) && !is_keyword(s) {
                            references.insert(s.to_string());
                        }
                    }
                }
            } else {
                i += 1;
            }
        }

        ExtractedSymbols {
            definitions,
            references,
            file_paths,
        }
    }
}

fn is_keyword(s: &str) -> bool {
    matches!(
        s,
        "self"
            | "Self"
            | "true"
            | "false"
            | "None"
            | "Some"
            | "Result"
            | "Option"
            | "String"
            | "return"
            | "import"
            | "export"
            | "from"
            | "async"
            | "await"
            | "const"
            | "static"
            | "public"
            | "private"
            | "class"
            | "struct"
            | "function"
            | "interface"
            | "default"
            | "where"
            | "match"
            | "while"
    )
}

/// Aider-inspired Zero-LLM Repository Map:
/// Builds cross-file symbol reference graph -> Personalized PageRank (10x boost on active files/symbols)
/// -> Exact binary-search token packing into `token_budget`.
pub fn build_repo_map(
    files: &BTreeMap<String, String>,
    active_files: &HashSet<String>,
    active_symbols: &HashSet<String>,
    token_budget: usize,
    bytes_per_token: f64,
) -> String {
    if files.is_empty() || token_budget < 32 {
        return String::new();
    }
    let extractor = UniversalSymbolExtractor;
    let mut file_defs: BTreeMap<String, Vec<(String, usize)>> = BTreeMap::new();
    let mut symbol_definers: HashMap<String, Vec<String>> = HashMap::new();
    let mut file_refs: HashMap<String, BTreeSet<String>> = HashMap::new();

    for (path, content) in files {
        let ex = extractor.extract(content);
        for (sym, _) in &ex.definitions {
            symbol_definers
                .entry(sym.clone())
                .or_default()
                .push(path.clone());
        }
        file_defs.insert(path.clone(), ex.definitions);
        file_refs.insert(path.clone(), ex.references);
    }

    // Build weighted directed file->file reference graph (referencing file votes for defining file).
    let file_list: Vec<String> = files.keys().cloned().collect();
    let n = file_list.len();
    let idx_of: HashMap<&str, usize> = file_list
        .iter()
        .enumerate()
        .map(|(i, p)| (p.as_str(), i))
        .collect();

    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (u, path) in file_list.iter().enumerate() {
        let mut weights: HashMap<usize, f64> = HashMap::new();
        if let Some(refs) = file_refs.get(path) {
            for sym in refs {
                if let Some(definers) = symbol_definers.get(sym) {
                    let boost = if active_symbols.contains(sym) { 10.0 } else { 1.0 };
                    let share = boost / definers.len().max(1) as f64;
                    for def_file in definers {
                        if let Some(&v) = idx_of.get(def_file.as_str()) {
                            if u != v {
                                *weights.entry(v).or_insert(0.0) += share;
                            }
                        }
                    }
                }
            }
        }
        adj[u] = weights.into_iter().collect();
    }

    // Personalization vector (10x weight on active files).
    let mut seed = vec![1.0_f64; n];
    for (i, path) in file_list.iter().enumerate() {
        if active_files.contains(path) {
            seed[i] = 10.0;
        }
    }
    let seed_sum: f64 = seed.iter().sum::<f64>().max(1.0);
    for s in &mut seed {
        *s /= seed_sum;
    }

    // Power-iteration Personalized PageRank over repository files.
    let alpha = 0.15;
    let mut pr = seed.clone();
    for _ in 0..24 {
        let mut next: Vec<f64> = seed.iter().map(|s| alpha * s).collect();
        let mut dangling = 0.0;
        for (u, edges) in adj.iter().enumerate() {
            let out_w: f64 = edges.iter().map(|(_, w)| *w).sum();
            if out_w <= 0.0 {
                dangling += pr[u];
            } else {
                for &(v, w) in edges {
                    next[v] += (1.0 - alpha) * pr[u] * (w / out_w);
                }
            }
        }
        for (i, s) in seed.iter().enumerate() {
            next[i] += (1.0 - alpha) * dangling * s;
        }
        pr = next;
    }

    // Rank all (file, symbol, line) entries by file PPR * symbol mention boost.
    let mut ranked: Vec<(f64, &str, &str, usize)> = Vec::new();
    for (i, path) in file_list.iter().enumerate() {
        if let Some(defs) = file_defs.get(path) {
            for (sym, line) in defs {
                let sym_boost = if active_symbols.contains(sym) { 5.0 } else { 1.0 };
                ranked.push((pr[i] * sym_boost, path.as_str(), sym.as_str(), *line));
            }
        }
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));

    // Binary search for exact maximum number of ranked definitions fitting in `token_budget`.
    let render_k = |k: usize| -> String {
        let mut by_file: BTreeMap<&str, Vec<(&str, usize)>> = BTreeMap::new();
        for &(_, file, sym, line) in ranked.iter().take(k) {
            by_file.entry(file).or_default().push((sym, line));
        }
        let mut out = String::from("[REPO_MAP]\n");
        for (file, mut syms) in by_file {
            syms.sort_by_key(|(_, l)| *l);
            out.push_str(file);
            out.push_str(": ");
            let parts: Vec<String> = syms.into_iter().map(|(s, l)| format!("{s}:L{l}")).collect();
            out.push_str(&parts.join(", "));
            out.push('\n');
        }
        out
    };

    let mut lo = 0usize;
    let mut hi = ranked.len();
    let mut best = String::new();
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let candidate = render_k(mid);
        let est_tokens = ((candidate.len() as f64) / bytes_per_token.max(1.0)).ceil() as usize;
        if est_tokens <= token_budget {
            best = candidate;
            lo = mid + 1;
        } else if mid == 0 {
            break;
        } else {
            hi = mid - 1;
        }
    }
    best
}

/// Zero-LLM Contextualized AST Scope Header (`code-chunk` pattern):
/// Builds a deterministic single-line structural breadcrumb (`file > scopes + imports`)
/// prepended into SQLite FTS5 indexing so symbol/import cold search matches exact code scope
/// without any embeddings or LLM calls.
pub fn build_contextualized_ast_header(file_path: Option<&str>, text: &str) -> String {
    let ex = UniversalSymbolExtractor.extract(text);
    let mut imports: Vec<String> = Vec::new();
    for line in text.lines().take(40) {
        let t = line.trim();
        if t.starts_with("use ")
            || t.starts_with("import ")
            || t.starts_with("from ")
            || t.starts_with("require ")
            || t.starts_with("require_relative ")
        {
            let compact: String = t.chars().take(64).collect();
            imports.push(compact);
            if imports.len() >= 6 {
                break;
            }
        }
    }
    let defs: Vec<String> = ex
        .definitions
        .iter()
        .take(10)
        .map(|(s, l)| format!("{s}:L{l}"))
        .collect();
    if file_path.is_none() && imports.is_empty() && defs.is_empty() {
        return String::new();
    }
    let mut parts = Vec::new();
    if let Some(fp) = file_path {
        parts.push(format!("file={fp}"));
    }
    if !defs.is_empty() {
        parts.push(format!("scopes=[{}]", defs.join(", ")));
    }
    if !imports.is_empty() {
        parts.push(format!("imports=[{}]", imports.join("; ")));
    }
    format!("[AST_CONTEXT {}]", parts.join(" "))
}
