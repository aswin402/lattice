//! OKF v0.3 (Open Knowledge Format) Deterministic Knowledge Bundle Parser, Validator,
//! Safe §6.2 Relative Link & Symlink Containment Resolver, and Git-Diffable Bundle Exporter.
//!
//! Pure Rust, zero external YAML crates, zero LLMs, panic-free error propagation:
//! - **Safe Coexistence:** `.md` files without a non-empty `type:` YAML frontmatter key (e.g.
//!   `README.md`, plain notes, untyped `AGENTS.md`) are skipped cleanly without errors.
//! - **OKF §6.2 Path Resolution & Symlink Containment:** Bare relative paths resolve from the
//!   containing file's directory; leading `/` paths resolve from bundle root; every target and
//!   symlink is canonicalized and verified to stay strictly inside the canonical bundle root.
//! - **Monotone Epistemic Semantics:** Enforces `verified.at >= generated.at`, emits soft
//!   non-blocking warnings for `stale_after` / `deprecated` / `unverified_after_edit`, flags
//!   hard errors for broken links, symlink escapes, malformed frontmatter, and `superseded_by`
//!   cycles, and preserves arbitrary `x-*` extension metadata losslessly.

use crate::compiler::{extract_markdown_footnote_ids, GlossaryGraph, GlossaryLink, GlossaryLinkKind, ResolvedLesson};
use crate::error::{LatticeError, Result};
use crate::features::contracts::ScopedContract;
use crate::features::erasure::{DecisionRecord, DecisionStatus};
use crate::features::trust::{ActorKind, ActorStamp, OkfTrustTier, SourceRef};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Parsed OKF v0.3 YAML frontmatter envelope (preserves all unknown `x-*` extension keys).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OkfFrontmatter {
    pub doc_type: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub resource: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub stale_after: Option<String>,
    #[serde(default)]
    pub superseded_by: Option<String>,
    #[serde(default)]
    pub generated: Option<ActorStamp>,
    #[serde(default)]
    pub verified: Vec<ActorStamp>,
    #[serde(default)]
    pub sources: Vec<SourceRef>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub synonyms: Vec<String>,
    #[serde(default)]
    pub okf_version: Option<String>,
    #[serde(default)]
    pub extensions_x: BTreeMap<String, String>,
}

impl OkfFrontmatter {
    /// Evaluates OKF v0.3 monotone trust tier strictly from `verified.at >= generated.at`.
    pub fn derive_trust_tier(&self) -> OkfTrustTier {
        let gen_iso = self.generated.as_ref().and_then(|g| g.at_iso.as_deref());
        let mut best = OkfTrustTier::Unverified;
        for v in &self.verified {
            let iso_ok = match (gen_iso, v.at_iso.as_deref()) {
                (Some(g), Some(vt)) => vt >= g,
                _ => true,
            };
            if iso_ok {
                let tier = match v.actor_kind {
                    ActorKind::Human => OkfTrustTier::HumanReviewed,
                    ActorKind::Process | ActorKind::Agent => OkfTrustTier::MachineConfirmed,
                };
                if tier > best {
                    best = tier;
                }
            }
        }
        best
    }

    /// True if a newer `generated.at` timestamp invalidated one or more prior `verified[]` stamps.
    pub fn is_unverified_after_edit(&self) -> bool {
        !self.verified.is_empty() && self.derive_trust_tier() == OkfTrustTier::Unverified
    }
}

/// One typed OKF v0.3 document loaded from a local knowledge bundle directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OkfConceptDoc {
    /// Bundle-root-relative forward-slash path (e.g. `"concepts/wal.md"`).
    pub rel_path: String,
    pub frontmatter: OkfFrontmatter,
    pub body: String,
    pub footnote_ids: Vec<String>,
    pub markdown_links: Vec<String>,
    pub glossary_links: Vec<GlossaryLink>,
}

/// Single validation error or soft advisory warning from `validate_okf_bundle`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OkfValidationIssue {
    pub path: String,
    pub code: String,
    pub message: String,
    pub is_error: bool,
}

/// Structured validation result separating hard errors (blocking) from soft warnings (non-blocking).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OkfValidationReport {
    pub valid: bool,
    pub checked_files: usize,
    pub skipped_untyped: usize,
    pub errors: Vec<OkfValidationIssue>,
    pub warnings: Vec<OkfValidationIssue>,
}

/// Report returned by `HarnessToolCall::IngestOkfBundle`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OkfIngestReport {
    pub concepts_loaded: usize,
    pub contracts_registered: usize,
    pub footnote_premises_linked: usize,
    pub glossary_links_added: usize,
    pub skipped_untyped: usize,
    pub validation: OkfValidationReport,
}

/// Report returned by `HarnessToolCall::ExportOkfBundle`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OkfExportReport {
    pub output_dir: String,
    pub files_written: usize,
    pub concepts_exported: usize,
    pub decisions_exported: usize,
    pub contracts_exported: usize,
}

/// Parses optional OKF v0.3 YAML frontmatter cleanly without external crates.
/// - Returns `Ok(None)` when the file lacks YAML frontmatter OR lacks a non-empty `type:` key
///   (safe coexistence with `README.md`, untyped `AGENTS.md`, etc.).
/// - Returns `Err(msg)` on malformed/unterminated frontmatter.
pub fn parse_okf_frontmatter(markdown: &str) -> std::result::Result<Option<(OkfFrontmatter, String)>, String> {
    let rest = if let Some(r) = markdown.strip_prefix("---\n") {
        r
    } else if let Some(r) = markdown.strip_prefix("---\r\n") {
        r
    } else {
        return Ok(None);
    };

    let (fm_block, body) = if let Some(idx) = rest.find("\n---") {
        let fm = &rest[..idx];
        let after = &rest[idx + 4..];
        let body = after
            .strip_prefix("\r\n")
            .or_else(|| after.strip_prefix('\n'))
            .unwrap_or(after);
        (fm, body)
    } else {
        return Err("unterminated YAML frontmatter block (missing closing '---')".to_string());
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Top,
        Generated,
        Verified,
        Sources,
        Tags,
        Synonyms,
    }

    let mut fm = OkfFrontmatter::default();
    let mut section = Section::Top;
    let mut gen_by: Option<String> = None;
    let mut gen_at: Option<String> = None;
    let mut cur_ver_by: Option<String> = None;
    let mut cur_ver_at: Option<String> = None;
    let mut cur_src: Option<SourceRef> = None;

    let flush_verified = |by: &mut Option<String>, at: &mut Option<String>, out: &mut Vec<ActorStamp>| {
        if let Some(actor_raw) = by.take() {
            let (kind, id) = ActorKind::parse_prefixed(&actor_raw);
            out.push(ActorStamp {
                actor_kind: kind,
                actor_id: id,
                at_turn: 0,
                at_iso: at.take(),
            });
        } else {
            *at = None;
        }
    };

    let flush_source = |src: &mut Option<SourceRef>, out: &mut Vec<SourceRef>| {
        if let Some(s) = src.take() {
            if !s.id.is_empty() || !s.resource.is_empty() {
                out.push(s);
            }
        }
    };

    for raw_line in fm_block.lines() {
        let line_no_cr = raw_line.trim_end_matches('\r');
        let trimmed = line_no_cr.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line_no_cr.len() - line_no_cr.trim_start().len();

        if indent == 0 {
            // Leaving nested section -> flush pending objects.
            flush_verified(&mut cur_ver_by, &mut cur_ver_at, &mut fm.verified);
            flush_source(&mut cur_src, &mut fm.sources);
            section = Section::Top;

            let Some((k, v_raw)) = trimmed.split_once(':') else {
                return Err(format!("invalid frontmatter line (expected key: value): '{trimmed}'"));
            };
            let key = k.trim();
            let val = unquote_yaml(v_raw.trim());

            match key {
                "type" => fm.doc_type = val,
                "title" if !val.is_empty() => fm.title = Some(val),
                "description" if !val.is_empty() => fm.description = Some(val),
                "resource" if !val.is_empty() => fm.resource = Some(val),
                "status" if !val.is_empty() => fm.status = Some(val.to_ascii_lowercase()),
                "stale_after" if !val.is_empty() => fm.stale_after = Some(val),
                "superseded_by" if !val.is_empty() => fm.superseded_by = Some(val),
                "okf_version" if !val.is_empty() => fm.okf_version = Some(val),
                "generated" => {
                    if val.is_empty() {
                        section = Section::Generated;
                    } else {
                        let (ak, aid) = ActorKind::parse_prefixed(&val);
                        fm.generated = Some(ActorStamp {
                            actor_kind: ak,
                            actor_id: aid,
                            at_turn: 0,
                            at_iso: None,
                        });
                    }
                }
                "verified" => {
                    if val.is_empty() {
                        section = Section::Verified;
                    }
                }
                "sources" => {
                    if val.is_empty() {
                        section = Section::Sources;
                    }
                }
                "tags" => {
                    if val.is_empty() {
                        section = Section::Tags;
                    } else {
                        fm.tags.extend(parse_inline_yaml_list(&val));
                    }
                }
                "synonyms" | "aliases" => {
                    if val.is_empty() {
                        section = Section::Synonyms;
                    } else {
                        fm.synonyms.extend(parse_inline_yaml_list(&val));
                    }
                }
                other if other.starts_with("x-") => {
                    fm.extensions_x.insert(other.to_string(), val);
                }
                _ => {}
            }
            continue;
        }

        // Indented nested line
        match section {
            Section::Generated => {
                if let Some((k, v)) = trimmed.split_once(':') {
                    let key = k.trim();
                    let val = unquote_yaml(v.trim());
                    match key {
                        "by" if !val.is_empty() => gen_by = Some(val),
                        "at" if !val.is_empty() => gen_at = Some(val),
                        _ => {}
                    }
                }
            }
            Section::Verified => {
                if let Some(item) = trimmed.strip_prefix('-') {
                    flush_verified(&mut cur_ver_by, &mut cur_ver_at, &mut fm.verified);
                    let rest_item = item.trim();
                    if let Some((k, v)) = rest_item.split_once(':') {
                        let key = k.trim();
                        let val = unquote_yaml(v.trim());
                        match key {
                            "by" => cur_ver_by = Some(val),
                            "at" => cur_ver_at = Some(val),
                            _ => {}
                        }
                    } else if !rest_item.is_empty() {
                        cur_ver_by = Some(unquote_yaml(rest_item));
                    }
                } else if let Some((k, v)) = trimmed.split_once(':') {
                    let key = k.trim();
                    let val = unquote_yaml(v.trim());
                    match key {
                        "by" => cur_ver_by = Some(val),
                        "at" => cur_ver_at = Some(val),
                        _ => {}
                    }
                }
            }
            Section::Sources => {
                if let Some(item) = trimmed.strip_prefix('-') {
                    flush_source(&mut cur_src, &mut fm.sources);
                    let mut s = SourceRef {
                        id: String::new(),
                        resource: String::new(),
                        title: None,
                        last_modified: None,
                    };
                    let rest_item = item.trim();
                    if let Some((k, v)) = rest_item.split_once(':') {
                        apply_source_field(&mut s, k.trim(), unquote_yaml(v.trim()));
                    }
                    cur_src = Some(s);
                } else if let Some((k, v)) = trimmed.split_once(':') {
                    let s = cur_src.get_or_insert_with(|| SourceRef {
                        id: String::new(),
                        resource: String::new(),
                        title: None,
                        last_modified: None,
                    });
                    apply_source_field(s, k.trim(), unquote_yaml(v.trim()));
                }
            }
            Section::Tags => {
                if let Some(item) = trimmed.strip_prefix('-') {
                    let v = unquote_yaml(item.trim());
                    if !v.is_empty() {
                        fm.tags.push(v);
                    }
                }
            }
            Section::Synonyms => {
                if let Some(item) = trimmed.strip_prefix('-') {
                    let v = unquote_yaml(item.trim());
                    if !v.is_empty() {
                        fm.synonyms.push(v);
                    }
                }
            }
            Section::Top => {}
        }
    }

    flush_verified(&mut cur_ver_by, &mut cur_ver_at, &mut fm.verified);
    flush_source(&mut cur_src, &mut fm.sources);
    if gen_by.is_some() || gen_at.is_some() {
        let raw_by = gen_by.unwrap_or_else(|| "agent:unknown".to_string());
        let (ak, aid) = ActorKind::parse_prefixed(&raw_by);
        fm.generated = Some(ActorStamp {
            actor_kind: ak,
            actor_id: aid,
            at_turn: 0,
            at_iso: gen_at,
        });
    }

    // Safe coexistence gate: non-empty `type:` is mandatory for OKF participation.
    if fm.doc_type.trim().is_empty() {
        return Ok(None);
    }

    Ok(Some((fm, body.to_string())))
}

/// Safe OKF v0.3 §6.2 link resolver with strict canonical symlink containment inside `bundle_root_canon`.
/// - External URLs (`http://`, `https://`, `mailto:`) and `#anchor` links return `Ok(None)`.
/// - Leading `/` resolves from `bundle_root_canon`; bare relative paths resolve from `doc_dir`.
/// - Any lexical traversal or symlink escaping `bundle_root_canon` returns `Err(("symlink_escape", msg))`.
/// - Missing target inside bundle returns `Err(("broken_link", msg))`.
pub fn resolve_okf_link(
    bundle_root_canon: &Path,
    doc_dir: &Path,
    raw_link: &str,
) -> std::result::Result<Option<PathBuf>, (&'static str, String)> {
    let trimmed = raw_link.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('#')
        || trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("mailto:")
    {
        return Ok(None);
    }
    let path_part = trimmed
        .split('#')
        .next()
        .unwrap_or(trimmed)
        .split('?')
        .next()
        .unwrap_or(trimmed)
        .trim();
    if path_part.is_empty() {
        return Ok(None);
    }

    let candidate = if let Some(stripped) = path_part.strip_prefix('/') {
        bundle_root_canon.join(stripped)
    } else {
        doc_dir.join(path_part)
    };

    // Lexical normalization check BEFORE filesystem access to catch `../../etc/passwd` cleanly.
    let norm_cand = normalize_lexical_path(&candidate);
    if !norm_cand.starts_with(bundle_root_canon) {
        return Err((
            "symlink_escape",
            format!("link '{raw_link}' escapes OKF bundle root"),
        ));
    }

    // Check symlink target / real canonical path containment.
    match fs::canonicalize(&candidate) {
        Ok(canon) => {
            if !canon.starts_with(bundle_root_canon) {
                return Err((
                    "symlink_escape",
                    format!(
                        "link '{raw_link}' resolves outside OKF bundle root via symlink ({})",
                        canon.display()
                    ),
                ));
            }
            Ok(Some(canon))
        }
        Err(_) => {
            // If a dangling symlink itself exists and points outside, flag symlink_escape; otherwise broken_link.
            if let Ok(meta) = fs::symlink_metadata(&candidate) {
                if meta.file_type().is_symlink() {
                    return Err((
                        "symlink_escape",
                        format!("link '{raw_link}' points to an invalid or out-of-bundle symlink"),
                    ));
                }
            }
            Err((
                "broken_link",
                format!("target '{raw_link}' does not exist inside OKF bundle"),
            ))
        }
    }
}

/// Validates an OKF v0.3 knowledge bundle directory deterministically (hard errors vs soft warnings).
pub fn validate_okf_bundle(bundle_dir: &Path, at_date: Option<&str>) -> Result<OkfValidationReport> {
    let (_, report) = parse_okf_bundle(bundle_dir, at_date)?;
    Ok(report)
}

/// Parses and validates an entire OKF v0.3 bundle directory safely with strict symlink containment.
pub fn parse_okf_bundle(
    bundle_dir: &Path,
    at_date: Option<&str>,
) -> Result<(Vec<OkfConceptDoc>, OkfValidationReport)> {
    if !bundle_dir.exists() || !bundle_dir.is_dir() {
        return Err(LatticeError::InvalidConfig(format!(
            "OKF bundle directory does not exist: {}",
            bundle_dir.display()
        )));
    }
    let root_canon = fs::canonicalize(bundle_dir)?;
    let mut report = OkfValidationReport {
        valid: true,
        checked_files: 0,
        skipped_untyped: 0,
        errors: Vec::new(),
        warnings: Vec::new(),
    };
    let mut docs: Vec<OkfConceptDoc> = Vec::new();
    let mut md_files: Vec<PathBuf> = Vec::new();
    collect_markdown_files_contained(&root_canon, &root_canon, &mut md_files, &mut report)?;
    md_files.sort();

    // Map rel_path -> superseded_by target rel_path for cycle detection.
    let mut superseded_edges: BTreeMap<String, String> = BTreeMap::new();

    for abs_path in md_files {
        // Strict canonical containment check on every discovered file (catches symlinked .md escaping root!).
        let rel_display = abs_path
            .strip_prefix(&root_canon)
            .map(path_to_forward_slash)
            .unwrap_or_else(|_| abs_path.display().to_string());

        let canon_file = match fs::canonicalize(&abs_path) {
            Ok(c) => c,
            Err(err) => {
                report.errors.push(OkfValidationIssue {
                    path: rel_display,
                    code: "symlink_escape".to_string(),
                    message: format!("unresolvable file or broken symlink: {err}"),
                    is_error: true,
                });
                continue;
            }
        };
        if !canon_file.starts_with(&root_canon) {
            report.errors.push(OkfValidationIssue {
                path: rel_display,
                code: "symlink_escape".to_string(),
                message: format!(
                    "file symlink resolves outside bundle root: {}",
                    canon_file.display()
                ),
                is_error: true,
            });
            continue;
        }

        let raw = fs::read_to_string(&canon_file)?;
        let parsed = match parse_okf_frontmatter(&raw) {
            Ok(Some(pair)) => pair,
            Ok(None) => {
                report.skipped_untyped += 1;
                continue;
            }
            Err(err) => {
                report.checked_files += 1;
                report.errors.push(OkfValidationIssue {
                    path: rel_display,
                    code: "malformed_frontmatter".to_string(),
                    message: err,
                    is_error: true,
                });
                continue;
            }
        };

        let (fm, body) = parsed;
        report.checked_files += 1;
        let doc_dir = abs_path.parent().unwrap_or(&root_canon);

        // Validate §6.2 Markdown relative links inside body.
        let md_links = extract_markdown_links(&body);
        for link in &md_links {
            if let Err((code, msg)) = resolve_okf_link(&root_canon, doc_dir, link) {
                report.errors.push(OkfValidationIssue {
                    path: rel_display.clone(),
                    code: code.to_string(),
                    message: msg,
                    is_error: true,
                });
            }
        }

        // Validate `superseded_by` target if present.
        if let Some(sup_target) = &fm.superseded_by {
            match resolve_okf_link(&root_canon, doc_dir, sup_target) {
                Ok(Some(target_canon)) => {
                    if let Ok(target_rel) = target_canon.strip_prefix(&root_canon) {
                        superseded_edges.insert(
                            rel_display.clone(),
                            path_to_forward_slash(target_rel),
                        );
                    }
                }
                Ok(None) => {}
                Err((code, msg)) => {
                    report.errors.push(OkfValidationIssue {
                        path: rel_display.clone(),
                        code: code.to_string(),
                        message: format!("superseded_by {msg}"),
                        is_error: true,
                    });
                }
            }
        }

        // Soft non-blocking warnings (NEVER mark `valid = false`).
        if let (Some(stale), Some(today)) = (fm.stale_after.as_deref(), at_date) {
            if stale < today {
                report.warnings.push(OkfValidationIssue {
                    path: rel_display.clone(),
                    code: "stale_document".to_string(),
                    message: format!("document stale_after ({stale}) is earlier than {today}"),
                    is_error: false,
                });
            }
        }
        if fm.status.as_deref() == Some("deprecated") {
            report.warnings.push(OkfValidationIssue {
                path: rel_display.clone(),
                code: "deprecated_document".to_string(),
                message: "document status is deprecated".to_string(),
                is_error: false,
            });
        }
        if fm.is_unverified_after_edit() {
            report.warnings.push(OkfValidationIssue {
                path: rel_display.clone(),
                code: "unverified_after_edit".to_string(),
                message: "generated.at is newer than all verified[] stamps (auto-demoted to Unverified)".to_string(),
                is_error: false,
            });
        }

        let footnote_ids = extract_markdown_footnote_ids(&body);
        let mut glossary_links = Vec::new();
        let canonical_term = fm
            .title
            .clone()
            .or_else(|| {
                Path::new(&rel_display)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(ToString::to_string)
            })
            .unwrap_or_default();
        if !canonical_term.is_empty() {
            for syn in &fm.synonyms {
                glossary_links.push(GlossaryLink {
                    source: syn.clone(),
                    target: canonical_term.clone(),
                    kind: GlossaryLinkKind::SynonymOf,
                });
            }
            // v0.0.10 (Tongyi ReMe `[[wikilink]]`): bidirectional bounded graph edges into GlossaryGraph
            for wiki_target in extract_wikilinks(&body) {
                if !wiki_target.eq_ignore_ascii_case(&canonical_term) {
                    glossary_links.push(GlossaryLink {
                        source: canonical_term.clone(),
                        target: wiki_target.clone(),
                        kind: GlossaryLinkKind::RelatedTo,
                    });
                    glossary_links.push(GlossaryLink {
                        source: wiki_target,
                        target: canonical_term.clone(),
                        kind: GlossaryLinkKind::RelatedTo,
                    });
                }
            }
        }

        docs.push(OkfConceptDoc {
            rel_path: rel_display,
            frontmatter: fm,
            body,
            footnote_ids,
            markdown_links: md_links,
            glossary_links,
        });
    }

    // Cycle detection across `superseded_by` links (hard error).
    for start in superseded_edges.keys() {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut cur: &str = start.as_str();
        while let Some(next) = superseded_edges.get(cur) {
            if !seen.insert(cur) {
                report.errors.push(OkfValidationIssue {
                    path: start.clone(),
                    code: "superseded_cycle".to_string(),
                    message: format!("cyclic superseded_by chain detected involving '{cur}'"),
                    is_error: true,
                });
                break;
            }
            cur = next.as_str();
        }
    }

    report.valid = report.errors.is_empty();
    Ok((docs, report))
}

/// Exports LATTICE's contracts, grounded decisions, glossary synonyms, and resolved lessons
/// into a clean, deterministic, Git-diffable OKF v0.3 Markdown bundle (`index.md`, `log.md`,
/// `concepts/`, `decisions/`, `contracts/`) that passes `validate_okf_bundle` cleanly!
pub fn export_okf_bundle(
    output_dir: &Path,
    contracts: &[&ScopedContract],
    decisions: &[&DecisionRecord],
    glossary: &GlossaryGraph,
    lessons: &[ResolvedLesson],
) -> Result<OkfExportReport> {
    fs::create_dir_all(output_dir)?;
    let concepts_dir = output_dir.join("concepts");
    let decisions_dir = output_dir.join("decisions");
    let contracts_dir = output_dir.join("contracts");
    fs::create_dir_all(&concepts_dir)?;
    fs::create_dir_all(&decisions_dir)?;
    fs::create_dir_all(&contracts_dir)?;

    let mut index_entries: Vec<String> = Vec::new();
    let mut files_written = 0usize;
    let mut concepts_exported = 0usize;
    let mut decisions_exported = 0usize;
    let mut contracts_exported = 0usize;

    // 1. Export glossary equivalence classes & resolved lessons under `concepts/`.
    let mut grouped_syns: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for link in glossary.links() {
        if link.kind == GlossaryLinkKind::SynonymOf {
            let root = glossary.canonical_term(&link.source);
            let set = grouped_syns.entry(root.clone()).or_default();
            if link.source != root {
                set.insert(link.source.clone());
            }
            if link.target != root {
                set.insert(link.target.clone());
            }
        }
    }
    for (canonical, aliases) in &grouped_syns {
        let slug = sanitize_slug(canonical);
        let rel = format!("concepts/{slug}.md");
        let alias_list: Vec<String> = aliases.iter().cloned().collect();
        let content = format!(
            "---\ntype: concept\nokf_version: \"0.3\"\ntitle: \"{canonical}\"\nstatus: active\nsynonyms: [{}]\n---\n\n# {canonical}\n\nDeterministic LATTICE glossary concept with canonical synonyms: {}.\n",
            alias_list.join(", "),
            if alias_list.is_empty() {
                "none".to_string()
            } else {
                alias_list.join(", ")
            }
        );
        fs::write(output_dir.join(&rel), content)?;
        index_entries.push(format!("- [{canonical}]({rel})"));
        files_written += 1;
        concepts_exported += 1;
    }

    for (idx, lesson) in lessons.iter().enumerate() {
        let slug = format!("lesson_{:03}_{}", idx + 1, sanitize_slug(&lesson.target));
        let rel = format!("concepts/{slug}.md");
        let content = format!(
            "---\ntype: concept\nokf_version: \"0.3\"\ntitle: \"Lesson: {}\"\nstatus: active\ntags: [resolved_lesson]\n---\n\n# Resolved Failure Lesson ({})\n\n- Error Signature: `{}`\n- Fixed Resources: {}\n",
            escape_yaml(&lesson.target),
            lesson.target,
            lesson.error_signature,
            lesson.fix_resources.join(", ")
        );
        fs::write(output_dir.join(&rel), content)?;
        index_entries.push(format!("- [Lesson: {}]({rel})", lesson.target));
        files_written += 1;
        concepts_exported += 1;
    }

    // 2. Export decisions under `decisions/`.
    for dec in decisions {
        let slug = sanitize_slug(&dec.id);
        let rel = format!("decisions/{slug}.md");
        let status_str = match &dec.status {
            DecisionStatus::Draft => "draft",
            DecisionStatus::Active => "active",
            DecisionStatus::Deprecated => "deprecated",
            DecisionStatus::Superseded { .. } => "superseded",
            DecisionStatus::Retracted => "deprecated",
        };
        let mut fm_lines = vec![
            "---".to_string(),
            "type: decision".to_string(),
            "okf_version: \"0.3\"".to_string(),
            format!("title: \"{}\"", escape_yaml(&dec.choice)),
            format!("status: {status_str}"),
        ];
        if let Some(sup) = &dec.superseded_by {
            let sup_slug = sanitize_slug(sup);
            fm_lines.push(format!("superseded_by: {sup_slug}.md"));
        }
        fm_lines.push("---".to_string());
        let content = format!(
            "{}\n\n# Decision {}: {}\n\n- **Scenario:** {}\n- **Rationale:** {}\n",
            fm_lines.join("\n"),
            dec.id,
            dec.choice,
            dec.scenario,
            dec.rationale
        );
        fs::write(output_dir.join(&rel), content)?;
        index_entries.push(format!("- [Decision {}]({rel})", dec.id));
        files_written += 1;
        decisions_exported += 1;
    }

    // 3. Export DOX/OKF contracts under `contracts/`.
    for (idx, contract) in contracts.iter().enumerate() {
        let label = if contract.scope_path.is_empty() {
            "root".to_string()
        } else {
            sanitize_slug(&contract.scope_path)
        };
        let rel = format!("contracts/{:02}_{label}.md", idx + 1);
        let mut fm_lines = vec![
            "---".to_string(),
            "type: contract".to_string(),
            "okf_version: \"0.3\"".to_string(),
            format!(
                "title: \"Contract: {}\"",
                if contract.scope_path.is_empty() {
                    "root"
                } else {
                    contract.scope_path.as_str()
                }
            ),
            format!(
                "status: {}",
                contract.status.as_deref().unwrap_or("active")
            ),
        ];
        if let Some(sa) = &contract.stale_after {
            fm_lines.push(format!("stale_after: \"{sa}\""));
        }
        for (xk, xv) in &contract.extensions_x {
            fm_lines.push(format!("{xk}: \"{}\"", escape_yaml(xv)));
        }
        fm_lines.push("---".to_string());

        let mut body = format!(
            "{}\n\n## Purpose\n{}\n\n## Local Contracts\n",
            fm_lines.join("\n"),
            if contract.purpose.is_empty() {
                "Scoped LATTICE contract".to_string()
            } else {
                contract.purpose.clone()
            }
        );
        for r in &contract.local_contracts {
            body.push_str(&format!("- {r}\n"));
        }
        body.push_str("\n## Non-Weakening Rules\n");
        for r in &contract.non_weakening_rules {
            body.push_str(&format!("- {r}\n"));
        }
        if let Some(cmd) = &contract.verification_cmd {
            body.push_str(&format!("\n## Verification\n- `{cmd}`\n"));
        }
        fs::write(output_dir.join(&rel), body)?;
        index_entries.push(format!("- [Contract: {label}]({rel})"));
        files_written += 1;
        contracts_exported += 1;
    }

    // 4. Write deterministic `index.md` and append-only `log.md`.
    let index_md = format!(
        "---\ntype: index\nokf_version: \"0.3\"\ntitle: \"LATTICE Knowledge Bundle Index\"\nstatus: active\n---\n\n# LATTICE OKF v0.3 Knowledge Bundle\n\n{}\n",
        if index_entries.is_empty() {
            "- (empty bundle)".to_string()
        } else {
            index_entries.join("\n")
        }
    );
    fs::write(output_dir.join("index.md"), index_md)?;
    files_written += 1;

    let log_md = format!(
        "---\ntype: log\nokf_version: \"0.3\"\ntitle: \"LATTICE Knowledge Bundle Log\"\nstatus: active\n---\n\n# Export Log\n\n- Exported {concepts_exported} concepts, {decisions_exported} decisions, {contracts_exported} contracts.\n"
    );
    fs::write(output_dir.join("log.md"), log_md)?;
    files_written += 1;

    Ok(OkfExportReport {
        output_dir: output_dir.display().to_string(),
        files_written,
        concepts_exported,
        decisions_exported,
        contracts_exported,
    })
}

fn collect_markdown_files_contained(
    root_canon: &Path,
    dir: &Path,
    out: &mut Vec<PathBuf>,
    report: &mut OkfValidationReport,
) -> Result<()> {
    let mut entries: Vec<PathBuf> = Vec::new();
    for entry_res in fs::read_dir(dir)? {
        let entry = entry_res?;
        entries.push(entry.path());
    }
    entries.sort();

    for path in entries {
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            // Symlink check: canonicalize and block escapes immediately!
            let rel_disp = path
                .strip_prefix(root_canon)
                .map(path_to_forward_slash)
                .unwrap_or_else(|_| path.display().to_string());
            match fs::canonicalize(&path) {
                Ok(target) => {
                    if !target.starts_with(root_canon) {
                        report.errors.push(OkfValidationIssue {
                            path: rel_disp,
                            code: "symlink_escape".to_string(),
                            message: format!(
                                "symlink resolves outside OKF bundle root ({})",
                                target.display()
                            ),
                            is_error: true,
                        });
                        continue;
                    }
                    if target.is_dir() {
                        // Do not recurse symlinked dirs to avoid symlink cycles.
                        continue;
                    }
                    if path.extension().and_then(|e| e.to_str()) == Some("md") {
                        out.push(path);
                    }
                }
                Err(_) => {
                    report.errors.push(OkfValidationIssue {
                        path: rel_disp,
                        code: "symlink_escape".to_string(),
                        message: "dangling or unreadable symlink inside OKF bundle".to_string(),
                        is_error: true,
                    });
                }
            }
        } else if meta.is_dir() {
            collect_markdown_files_contained(root_canon, &path, out, report)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("md") {
            out.push(path);
        }
    }
    Ok(())
}

/// v0.0.10 (Tongyi `ReMe` `agentscope-ai/ReMe`): Extracts `[[target]]` and `[[target|alias]]`
/// wikilinks from Markdown knowledge notes for bounded bidirectional graph expansion (zero regexes).
pub fn extract_wikilinks(markdown: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let bytes = markdown.as_bytes();
    let mut i = 0usize;
    while i + 3 < bytes.len() {
        if bytes[i] == b'[' && bytes[i + 1] == b'[' {
            let start = i + 2;
            if let Some(rel_end) = markdown[start..].find("]]") {
                let raw = markdown[start..start + rel_end].trim();
                let target = raw.split('|').next().unwrap_or(raw).trim();
                if !target.is_empty() && target.len() <= 96 && !target.contains('\n') {
                    let norm = target.to_string();
                    if seen.insert(norm.to_ascii_lowercase()) {
                        out.push(norm);
                    }
                }
                i = start + rel_end + 2;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn extract_markdown_links(markdown: &str) -> Vec<String> {
    let mut links = Vec::new();
    let bytes = markdown.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            // Skip footnote markers `[^id]`
            if i + 1 < bytes.len() && bytes[i + 1] == b'^' {
                i += 2;
                continue;
            }
            if let Some(close_br) = markdown[i + 1..].find(']') {
                let after_br = i + 1 + close_br + 1;
                if after_br < bytes.len() && bytes[after_br] == b'(' {
                    if let Some(close_par) = markdown[after_br + 1..].find(')') {
                        let raw_target = markdown[after_br + 1..after_br + 1 + close_par].trim();
                        // Strip optional title `[label](path "title")`
                        let target = raw_target
                            .split_whitespace()
                            .next()
                            .unwrap_or(raw_target)
                            .trim_matches(|c| c == '<' || c == '>');
                        if !target.is_empty() {
                            links.push(target.to_string());
                        }
                        i = after_br + 1 + close_par + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    links
}

fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(s) => out.push(s),
        }
    }
    out
}

fn path_to_forward_slash(p: &Path) -> String {
    p.components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn unquote_yaml(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn parse_inline_yaml_list(val: &str) -> Vec<String> {
    let inner = val
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    if inner.is_empty() {
        return Vec::new();
    }
    inner
        .split(',')
        .map(|part| unquote_yaml(part.trim()))
        .filter(|s| !s.is_empty())
        .collect()
}

fn apply_source_field(src: &mut SourceRef, key: &str, val: String) {
    match key {
        "id" => src.id = val,
        "resource" => src.resource = val,
        "title" if !val.is_empty() => src.title = Some(val),
        "last_modified" if !val.is_empty() => src.last_modified = Some(val),
        _ => {}
    }
}

fn sanitize_slug(raw: &str) -> String {
    let s: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "item".to_string()
    } else {
        trimmed.chars().take(48).collect()
    }
}

fn escape_yaml(raw: &str) -> String {
    raw.replace('\\', "\\\\").replace('"', "\\\"")
}
