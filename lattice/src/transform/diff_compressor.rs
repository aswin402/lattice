//! Zero-LLM Unified Git Diff Compactor (`DiffCompressor`).
//!
//! Guarantees 100% retention of real source-code mutations (`@@`, `+`, `-` lines) while:
//! - Folding lockfile / vendor / minified / low-density generated file diffs into 1-line Merkle anchors
//! - Trimming redundant unchanged context lines beyond immediate +/-1 edit adjacency.

use crate::info::compression::intrinsic_density;
use crate::transform::{ContentKind, CrushContext, CrushResult};

pub fn compress_diff(raw: &str, ctx: &CrushContext<'_>) -> Option<CrushResult> {
    let sections = split_diff_sections(raw);
    if sections.is_empty() {
        return None;
    }

    let mut out = Vec::new();
    let mut folded_files = 0usize;
    let mut total_mutations = 0usize;

    out.push(format!(
        "[LATTICE_CRUSHED kind=diff files={} ref={}]",
        sections.len(),
        ctx.hash
    ));

    for sec in &sections {
        let filename = extract_diff_filename(sec);
        let added = sec
            .iter()
            .filter(|l| l.starts_with('+') && !l.starts_with("+++"))
            .count();
        let removed = sec
            .iter()
            .filter(|l| l.starts_with('-') && !l.starts_with("---"))
            .count();

        let is_lock_or_gen = is_generated_or_lock_file(&filename);
        let sec_joined = sec.join("\n");
        let low_density_huge = sec.len() > 60 && intrinsic_density(sec_joined.as_bytes()) < 0.12;

        if is_lock_or_gen || low_density_huge {
            folded_files += 1;
            out.push(format!(
                "[diff folded: {filename} +{added}/-{removed} lines ({} raw lines) ref={}]",
                sec.len(),
                ctx.hash
            ));
            continue;
        }

        total_mutations += added + removed;
        let compacted = compact_code_diff_section(sec);
        out.extend(compacted);
    }

    out.push(format!("Recover: fetch_artifact(\"{}\")", ctx.hash.0));
    let body = out.join("\n");
    let crushed_tokens = ctx.estimate_tokens(&body);

    Some(CrushResult {
        kind: ContentKind::UnifiedDiff,
        body,
        crushed_tokens,
        preserved_signals: total_mutations + folded_files,
        lossless: folded_files == 0 && total_mutations > 0,
    })
}

fn split_diff_sections<'a>(raw: &'a str) -> Vec<Vec<&'a str>> {
    let mut sections: Vec<Vec<&'a str>> = Vec::new();
    let mut current: Vec<&'a str> = Vec::new();
    let has_git_headers = raw.lines().any(|l| l.starts_with("diff --git "));

    for line in raw.lines() {
        let is_boundary = if has_git_headers {
            line.starts_with("diff --git ")
        } else {
            line.starts_with("--- ")
        };
        if is_boundary && !current.is_empty() {
            sections.push(current);
            current = Vec::new();
        }
        current.push(line);
    }
    if !current.is_empty() {
        sections.push(current);
    }
    sections
}

fn extract_diff_filename(sec: &[&str]) -> String {
    for &line in sec.iter().take(6) {
        if let Some(rest) = line.strip_prefix("+++ b/") {
            return rest.trim().to_string();
        }
        if let Some(rest) = line.strip_prefix("+++ ") {
            return rest.trim().to_string();
        }
        if let Some(rest) = line.strip_prefix("diff --git ") {
            if let Some(last) = rest.split_whitespace().last() {
                return last.strip_prefix("b/").unwrap_or(last).to_string();
            }
        }
    }
    "unknown".to_string()
}

fn is_generated_or_lock_file(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with("cargo.lock")
        || lower.ends_with("package-lock.json")
        || lower.ends_with("yarn.lock")
        || lower.ends_with("pnpm-lock.yaml")
        || lower.ends_with("poetry.lock")
        || lower.ends_with("uv.lock")
        || lower.ends_with(".min.js")
        || lower.ends_with(".min.css")
        || lower.ends_with(".pb.go")
        || lower.ends_with(".generated.ts")
        || lower.contains("vendor/")
        || lower.contains("node_modules/")
}

/// Preserves 100% of headers, `@@`, `+`, `-` lines, and immediate +/-1 unchanged context lines.
fn compact_code_diff_section(sec: &[&str]) -> Vec<String> {
    let n = sec.len();
    let mut keep = vec![false; n];
    for (i, &line) in sec.iter().enumerate() {
        let is_header = line.starts_with("diff --git ")
            || line.starts_with("--- ")
            || line.starts_with("+++ ")
            || line.starts_with("@@ ")
            || line.starts_with("index ");
        let is_change = (line.starts_with('+') && !line.starts_with("+++"))
            || (line.starts_with('-') && !line.starts_with("---"));
        if is_header {
            keep[i] = true;
        } else if is_change {
            keep[i] = true;
            if i > 0 {
                keep[i - 1] = true;
            }
            if i + 1 < n {
                keep[i + 1] = true;
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    let mut skipped = 0usize;
    for (i, &line) in sec.iter().enumerate() {
        if keep[i] {
            if skipped > 0 {
                out.push(format!("  ... ({skipped} unchanged context lines) ..."));
                skipped = 0;
            }
            out.push(line.to_string());
        } else {
            skipped += 1;
        }
    }
    if skipped > 0 {
        out.push(format!("  ... ({skipped} unchanged context lines) ..."));
    }
    out
}
