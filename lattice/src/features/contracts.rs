//! Layer 2b: Formal DOX Hierarchical Contract Semilattice (`ContractLattice`).
//!
//! Elevates the `agent0ai/dox` hierarchical `AGENTS.md` discipline from advisory natural language
//! into a deterministic, KV-cache-safe mathematical runtime module:
//! - Trie-indexed directory-scoped contracts (`root AGENTS.md -> child AGENTS.md -> ...`)
//! - Automatic root-to-leaf path walk on every file Read/Write into **Zone 3** (never mutating Zone 0!)
//! - Monotone non-weakening safety semilattice: child scopes refine local contracts while
//!   ancestor `non_weakening` invariants are unioned monotonically into `S_pin(t)`.
//! - SSA-coupled Dirty Contract Drift Detector: writes inside subtree `D` automatically flag
//!   the owning contract as dirty alongside its `verification_cmd` until verified or updated.
//! - Automatic Denning-knee scope expiry: cold directory contracts drop cleanly when the agent
//!   moves to another subsystem (preventing permanent monorepo rule bloat).

use crate::store::MerkleStore;
use crate::types::ArtifactHash;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// OKF v0.3 structured Attested Computation check bound to a scoped contract.
/// Cleanly separates static doc-level verification from per-call runtime attestation receipts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttestedCheck {
    pub runtime: String,
    pub command: String,
    pub expected_exit_code: i32,
    #[serde(default)]
    pub required_receipt_fields: Vec<String>,
}

/// Ephemeral runtime attestation receipt emitted by an executor and verified deterministically
/// for both provenance (exact sanctioned command/scope ran) and fidelity (exit code + fields).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttestationReceipt {
    pub scope_path: String,
    pub command: String,
    pub exit_code: i32,
    #[serde(default)]
    pub fields: BTreeMap<String, String>,
    pub verified_at_turn: u64,
}

/// Result of deterministic runtime receipt verification against a registered `AttestedCheck`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttestationVerdict {
    pub provenance_ok: bool,
    pub fidelity_ok: bool,
    pub passed: bool,
    pub reason: String,
}

/// Structured representation of one directory-scoped DOX / OKF contract (`AGENTS.md`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopedContract {
    /// Normalized directory scope prefix (`""` for repo root, `"crates/auth"` for `crates/auth/AGENTS.md`).
    pub scope_path: String,
    pub purpose: String,
    pub local_contracts: Vec<String>,
    /// Hard invariants that NO child scope may weaken (monotonically inherited downward).
    pub non_weakening_rules: Vec<String>,
    /// Concrete verification command for this subtree (e.g. `just test -- auth`).
    pub verification_cmd: Option<String>,
    /// Declared immediate child scopes (DOX Child Index).
    pub child_index: BTreeSet<String>,
    pub content_hash: ArtifactHash,
    /// Optional OKF v0.3 YAML frontmatter fields (preserved cleanly; unknown `x-*` retained!).
    #[serde(default)]
    pub okf_type: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub superseded_by: Option<String>,
    #[serde(default)]
    pub stale_after: Option<String>,
    #[serde(default)]
    pub attested_check: Option<AttestedCheck>,
    #[serde(default)]
    pub extensions_x: BTreeMap<String, String>,
}

impl ScopedContract {
    /// Parses a DOX-formatted `AGENTS.md` (with optional OKF v0.3 YAML frontmatter) deterministically
    /// without any LLM, preserving unknown `x-*` extension keys.
    pub fn parse_dox_markdown(scope_path: impl Into<String>, markdown: &str) -> Self {
        let norm_scope = normalize_scope_dir(&scope_path.into());
        let content_hash = MerkleStore::hash_bytes(markdown.as_bytes());
        let mut purpose = String::new();
        let mut local_contracts = Vec::new();
        let mut non_weakening_rules = Vec::new();
        let mut verification_cmd = None;
        let mut child_index = BTreeSet::new();
        let mut okf_type = None;
        let mut status = None;
        let mut superseded_by = None;
        let mut stale_after = None;
        let mut attested_runtime: Option<String> = None;
        let mut attested_fields: Vec<String> = Vec::new();
        let mut extensions_x: BTreeMap<String, String> = BTreeMap::new();

        // Parse optional leading YAML frontmatter (`---\n...\n---`) cleanly.
        let body = if let Some(rest) = markdown.strip_prefix("---\n").or_else(|| markdown.strip_prefix("---\r\n")) {
            if let Some(end_idx) = rest.find("\n---") {
                let fm = &rest[..end_idx];
                for raw in fm.lines() {
                    let line = raw.trim();
                    if line.is_empty() || line.starts_with('#') {
                        continue;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        let key = k.trim();
                        let val = v.trim().trim_matches(|c| c == '"' || c == '\'');
                        match key {
                            "type" if !val.is_empty() => okf_type = Some(val.to_string()),
                            "status" if !val.is_empty() => status = Some(val.to_string()),
                            "superseded_by" if !val.is_empty() => {
                                superseded_by = Some(normalize_scope_dir(val));
                            }
                            "stale_after" if !val.is_empty() => stale_after = Some(val.to_string()),
                            "runtime" if !val.is_empty() => {
                                attested_runtime = Some(val.to_string());
                            }
                            "receipt" if val.starts_with('[') && val.ends_with(']') => {
                                attested_fields = val[1..val.len() - 1]
                                    .split(',')
                                    .map(|s| s.trim().trim_matches(|c| c == '"' || c == '\'').to_string())
                                    .filter(|s| !s.is_empty())
                                    .collect();
                            }
                            _ if key.starts_with("x-") => {
                                extensions_x.insert(key.to_string(), val.to_string());
                            }
                            _ => {}
                        }
                    }
                }
                &rest[end_idx + 4..]
            } else {
                markdown
            }
        } else {
            markdown
        };

        #[derive(Clone, Copy)]
        enum Section {
            None,
            Purpose,
            LocalContracts,
            NonWeakening,
            Verification,
            ChildIndex,
        }
        let mut sec = Section::None;

        for raw_line in body.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('#') {
                let heading = line.trim_start_matches('#').trim().to_ascii_lowercase();
                sec = if heading.contains("purpose") {
                    Section::Purpose
                } else if heading.contains("core contract")
                    || heading.contains("invariant")
                    || heading.contains("non-weakening")
                    || heading.contains("safety")
                {
                    Section::NonWeakening
                } else if heading.contains("local contract")
                    || heading.contains("work guidance")
                    || heading.contains("rule")
                {
                    Section::LocalContracts
                } else if heading.contains("verification") || heading.contains("verify") {
                    Section::Verification
                } else if heading.contains("child") && heading.contains("index") {
                    Section::ChildIndex
                } else {
                    Section::None
                };
                continue;
            }

            let bullet = line
                .strip_prefix("- ")
                .or_else(|| line.strip_prefix("* "))
                .unwrap_or(line)
                .trim();

            match sec {
                Section::Purpose => {
                    if purpose.is_empty() {
                        purpose = bullet.to_string();
                    }
                }
                Section::LocalContracts => {
                    if !bullet.is_empty() {
                        local_contracts.push(bullet.to_string());
                    }
                }
                Section::NonWeakening => {
                    if !bullet.is_empty() {
                        non_weakening_rules.push(bullet.to_string());
                    }
                }
                Section::Verification => {
                    if verification_cmd.is_none() && !bullet.is_empty() {
                        verification_cmd = Some(bullet.trim_matches('`').to_string());
                    }
                }
                Section::ChildIndex => {
                    if let Some(path_tok) = bullet.split_whitespace().next() {
                        let cleaned = path_tok.trim_matches(|c: char| c == '`' || c == ':' || c == '-');
                        if !cleaned.is_empty() {
                            child_index.insert(normalize_scope_dir(cleaned));
                        }
                    }
                }
                Section::None => {}
            }
        }

        let attested_check = match (&attested_runtime, &verification_cmd) {
            (Some(rt), Some(cmd)) => Some(AttestedCheck {
                runtime: rt.clone(),
                command: cmd.clone(),
                expected_exit_code: 0,
                required_receipt_fields: attested_fields,
            }),
            _ => None,
        };

        Self {
            scope_path: norm_scope,
            purpose,
            local_contracts,
            non_weakening_rules,
            verification_cmd,
            child_index,
            content_hash,
            okf_type,
            status,
            superseded_by,
            stale_after,
            attested_check,
            extensions_x,
        }
    }
}

/// Record tracking a scope whose source files were mutated since its last DOX verification pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirtyContractState {
    pub scope_path: String,
    pub mutated_files: BTreeSet<String>,
    pub verification_cmd: Option<String>,
}

/// Formal DOX Hierarchical Contract Semilattice.
#[derive(Debug, Default, Clone)]
pub struct ContractLattice {
    /// Registered scoped contracts keyed by normalized directory path (`""` = root).
    contracts: BTreeMap<String, ScopedContract>,
    /// Currently active working scopes -> last turn touched.
    active_scopes: BTreeMap<String, u64>,
    /// Scopes whose code was mutated and await a DOX verification or contract update pass.
    dirty_scopes: BTreeMap<String, DirtyContractState>,
    total_activations: u64,
    total_drift_flags: u64,
}

impl ContractLattice {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.contracts.is_empty()
    }

    pub fn contract_count(&self) -> usize {
        self.contracts.len()
    }

    pub fn active_scope_count(&self) -> usize {
        self.active_scopes.len()
    }

    pub fn dirty_contracts(&self) -> &BTreeMap<String, DirtyContractState> {
        &self.dirty_scopes
    }

    pub fn total_drift_flags(&self) -> u64 {
        self.total_drift_flags
    }

    /// Registers or updates a scoped contract (e.g. `AGENTS.md`).
    /// Updating a contract clears any pending dirty flag for that exact scope!
    pub fn register_contract(&mut self, contract: ScopedContract, turn_idx: u64) {
        let scope = normalize_scope_dir(&contract.scope_path);
        let mut c = contract;
        c.scope_path = scope.clone();
        self.contracts.insert(scope.clone(), c);
        self.dirty_scopes.remove(&scope);
        // Root rail is always active once registered.
        if scope.is_empty() {
            self.active_scopes.insert(scope, turn_idx);
        }
    }

    /// Walks `root -> ... -> target_file` along directory prefixes, activating every matching
    /// scoped contract in root-to-leaf precedence order without mutating Zone 0!
    pub fn activate_for_path(&mut self, file_path: &str, turn_idx: u64) -> Vec<&ScopedContract> {
        let chain = ancestor_dirs(file_path);
        let mut matched_scopes = Vec::new();
        for dir in chain {
            if self.contracts.contains_key(&dir) {
                self.active_scopes.insert(dir.clone(), turn_idx);
                matched_scopes.push(dir);
                self.total_activations += 1;
            }
        }
        matched_scopes
            .into_iter()
            .filter_map(|s| self.contracts.get(&s))
            .collect()
    }

    /// Records a file mutation under `file_path`:
    /// - If the file itself is a contract file (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.cursorrules`,
    ///   `copilot-instructions.md`), parses and refreshes it (clearing drift).
    /// - Otherwise finds the nearest owning `ScopedContract` and flags it dirty until verified!
    pub fn on_file_write(&mut self, file_path: &str, new_content: &str, turn_idx: u64) {
        let clean_path = file_path.trim().trim_start_matches("./");
        if is_contract_filename(clean_path) {
            let dir = parent_dir_of_file(clean_path);
            let parsed = ScopedContract::parse_dox_markdown(dir, new_content);
            self.register_contract(parsed, turn_idx);
            return;
        }

        // Activate ancestor contracts and locate the nearest owning scope.
        let chain = ancestor_dirs(clean_path);
        let mut nearest_owner: Option<String> = None;
        for dir in chain {
            if self.contracts.contains_key(&dir) {
                self.active_scopes.insert(dir.clone(), turn_idx);
                nearest_owner = Some(dir);
            }
        }

        if let Some(owner) = nearest_owner {
            let ver_cmd = self
                .contracts
                .get(&owner)
                .and_then(|c| c.verification_cmd.clone());
            let entry = self
                .dirty_scopes
                .entry(owner.clone())
                .or_insert_with(|| DirtyContractState {
                    scope_path: owner,
                    mutated_files: BTreeSet::new(),
                    verification_cmd: ver_cmd,
                });
            if entry.mutated_files.insert(clean_path.to_string()) {
                self.total_drift_flags += 1;
            }
        }
    }

    /// Clears matching dirty contract flags when a verification command or test target passes!
    /// Uses exact path-component matching or argv-tokenized command-prefix matching (never
    /// reverse substring `.contains()` where a 1-word signal could clear unrelated dirty contracts!).
    pub fn on_verification_passed(&mut self, signal: &str) {
        let sig_clean = signal.trim().trim_start_matches("./");
        if sig_clean.is_empty() {
            return;
        }
        let sig_argv = tokenize_command_argv(sig_clean);
        let to_clear: Vec<String> = self
            .dirty_scopes
            .iter()
            .filter(|(scope, state)| {
                let scope_match = !scope.is_empty()
                    && (path_has_scope_prefix(sig_clean, scope)
                        || sig_argv.iter().any(|tok| {
                            let tc = tok.trim_start_matches("./");
                            path_has_scope_prefix(tc, scope)
                        }));
                let cmd_match = state
                    .verification_cmd
                    .as_ref()
                    .is_some_and(|cmd| argv_matches_expected_command(&sig_argv, cmd));
                scope_match || cmd_match
            })
            .map(|(k, _)| k.clone())
            .collect();
        for k in to_clear {
            self.dirty_scopes.remove(&k);
        }
    }

    /// Expires cold non-root, non-dirty scopes untouched beyond Denning working-set horizon `delta`.
    pub fn expire_cold_scopes(&mut self, current_turn: u64, denning_delta: usize) {
        let horizon = (denning_delta as u64).max(6);
        self.active_scopes.retain(|scope, &mut last_turn| {
            scope.is_empty()
                || self.dirty_scopes.contains_key(scope)
                || current_turn.saturating_sub(last_turn) <= horizon
        });
    }

    /// Returns all currently active contract rules (monotone union of root non-weakening rules
    /// plus active scoped local contracts) for invariant checks and oracle auditing.
    pub fn active_rules(&self) -> Vec<String> {
        let mut out = Vec::new();
        for scope in self.active_scopes.keys() {
            if let Some(c) = self.contracts.get(scope) {
                for r in &c.non_weakening_rules {
                    if !out.contains(r) {
                        out.push(r.clone());
                    }
                }
                for r in &c.local_contracts {
                    if !out.contains(r) {
                        out.push(r.clone());
                    }
                }
            }
        }
        out
    }

    /// Renders compact active DOX contracts + dirty drift reminders strictly into Zone 3 tail
    /// (preserving 100% Zone-0 KV cache stability across directory hops!).
    pub fn render_zone3_block(&self) -> Option<String> {
        if self.active_scopes.is_empty() && self.dirty_scopes.is_empty() {
            return None;
        }
        let mut lines = Vec::new();
        lines.push("[LATTICE_DOX_CONTRACTS]".to_string());

        for scope in self.active_scopes.keys() {
            if let Some(c) = self.contracts.get(scope) {
                let label = if scope.is_empty() {
                    "ROOT/AGENTS.md".to_string()
                } else {
                    format!("{scope}/AGENTS.md")
                };
                let mut parts = Vec::new();
                if !c.non_weakening_rules.is_empty() {
                    parts.push(format!("Invariants: {}", c.non_weakening_rules.join(" ; ")));
                }
                if !c.local_contracts.is_empty() {
                    parts.push(format!("Local: {}", c.local_contracts.join(" ; ")));
                }
                if let Some(cmd) = &c.verification_cmd {
                    parts.push(format!("Verify: `{cmd}`"));
                }
                if !parts.is_empty() {
                    lines.push(format!("- [{label}] {}", parts.join(" | ")));
                }
            }
        }

        if !self.dirty_scopes.is_empty() {
            let dirty_items: Vec<String> = self
                .dirty_scopes
                .values()
                .map(|d| {
                    let lbl = if d.scope_path.is_empty() {
                        "AGENTS.md".to_string()
                    } else {
                        format!("{}/AGENTS.md", d.scope_path)
                    };
                    let files: Vec<&str> = d.mutated_files.iter().take(4).map(String::as_str).collect();
                    match &d.verification_cmd {
                        Some(cmd) => format!("{lbl}(edited: {}, verify: `{cmd}`)", files.join(",")),
                        None => format!("{lbl}(edited: {})", files.join(",")),
                    }
                })
                .collect();
            lines.push(format!("DirtyContractsNeedDoxPass: {}", dirty_items.join(" ; ")));
        }

        if lines.len() == 1 {
            None
        } else {
            Some(lines.join("\n"))
        }
    }

    /// Cycle-guarded resolution of a scope contract following OKF v0.3 `superseded_by` forward pointers.
    pub fn resolve_active_contract(&self, scope_path: &str) -> Option<&ScopedContract> {
        let mut curr = normalize_scope_dir(scope_path);
        let mut visited = BTreeSet::new();
        while visited.insert(curr.clone()) {
            let contract = self.contracts.get(&curr)?;
            if let Some(next_scope) = &contract.superseded_by {
                if self.contracts.contains_key(next_scope) {
                    curr = next_scope.clone();
                    continue;
                }
            }
            return Some(contract);
        }
        self.contracts.get(&curr)
    }

    /// Deterministically validates an ephemeral runtime `AttestationReceipt` against a registered
    /// scoped contract's `AttestedCheck` (or `verification_cmd`), checking BOTH provenance
    /// (sanctioned command executed) and fidelity (expected exit code + required receipt fields),
    /// clearing dirty contract state only when both pass!
    pub fn verify_attested_receipt(&mut self, receipt: &AttestationReceipt) -> AttestationVerdict {
        let norm_scope = normalize_scope_dir(&receipt.scope_path);
        let Some(contract) = self.contracts.get(&norm_scope).cloned() else {
            return AttestationVerdict {
                provenance_ok: false,
                fidelity_ok: false,
                passed: false,
                reason: format!("no registered contract for scope '{norm_scope}'"),
            };
        };

        let (expected_cmd, expected_exit, req_fields) = match &contract.attested_check {
            Some(ac) => (
                ac.command.as_str(),
                ac.expected_exit_code,
                ac.required_receipt_fields.as_slice(),
            ),
            None => (
                contract.verification_cmd.as_deref().unwrap_or(""),
                0,
                &[][..],
            ),
        };

        let receipt_argv = tokenize_command_argv(&receipt.command);
        let provenance_ok = !expected_cmd.is_empty()
            && !contains_shell_chaining(&receipt.command)
            && argv_matches_expected_command(&receipt_argv, expected_cmd);
        let missing_fields: Vec<&str> = req_fields
            .iter()
            .filter(|f| {
                receipt
                    .fields
                    .get(f.as_str())
                    .is_none_or(|v| v.trim().is_empty())
            })
            .map(String::as_str)
            .collect();
        let fidelity_ok = receipt.exit_code == expected_exit && missing_fields.is_empty();
        let passed = provenance_ok && fidelity_ok;

        if passed {
            self.dirty_scopes.remove(&norm_scope);
        }
        let reason = if passed {
            format!("attested_ok(scope={norm_scope}, turn={})", receipt.verified_at_turn)
        } else if !provenance_ok {
            format!(
                "provenance_mismatch(expected='{}', got='{}')",
                expected_cmd, receipt.command
            )
        } else {
            format!(
                "fidelity_mismatch(exit={}, expected_exit={}, missing_fields={:?})",
                receipt.exit_code, expected_exit, missing_fields
            )
        };

        AttestationVerdict {
            provenance_ok,
            fidelity_ok,
            passed,
            reason,
        }
    }

    /// Returns all registered contracts (used by OKF v0.3 bundle export).
    pub fn all_contracts(&self) -> Vec<&ScopedContract> {
        self.contracts.values().collect()
    }
}

/// Normalizes a directory scope path (`"./crates/auth/"` -> `"crates/auth"`, `"."` / `""` -> `""`).
pub fn normalize_scope_dir(path: &str) -> String {
    let mut trimmed = path
        .trim()
        .trim_start_matches("./")
        .trim_start_matches('/');
    for fname in [
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        ".cursorrules",
        "copilot-instructions.md",
    ] {
        trimmed = trimmed.trim_end_matches(fname);
    }
    let trimmed = trimmed.trim_end_matches('/');
    if trimmed == "." {
        String::new()
    } else {
        trimmed.to_string()
    }
}

/// True when `path` refers to any recognized hierarchical contract / instruction file.
pub fn is_contract_filename(path: &str) -> bool {
    let base = path.rsplit('/').next().unwrap_or(path);
    matches!(
        base,
        "AGENTS.md"
            | "CLAUDE.md"
            | "GEMINI.md"
            | "QWEN.md"
            | ".cursorrules"
            | "copilot-instructions.md"
    )
}

fn path_has_scope_prefix(path: &str, scope: &str) -> bool {
    let p = path.trim_start_matches("./").trim_start_matches('/').to_ascii_lowercase();
    let s = scope.trim_start_matches("./").trim_start_matches('/').trim_end_matches('/').to_ascii_lowercase();
    if s.is_empty() {
        return false;
    }
    if p == s {
        return true;
    }
    if let Some(rest) = p.strip_prefix(&s) {
        return rest.starts_with('/') || rest.starts_with(':');
    }
    // Also match crate/package basename token when running package-scoped test targets (e.g. `crates/auth` vs `auth`).
    if let Some(crate_leaf) = s.rsplit('/').next() {
        if crate_leaf.len() >= 3 && (p == crate_leaf || p.starts_with(&format!("{crate_leaf}::"))) {
            return true;
        }
    }
    false
}

fn contains_shell_chaining(cmd: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let bytes = cmd.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\'' if !in_double => in_single = !in_single,
            b'"' if !in_single => in_double = !in_double,
            b'\\' if in_double && i + 1 < bytes.len() => i += 1,
            b';' | b'|' | b'`' | b'\n' if !in_single && !in_double => return true,
            b'&' if !in_single && !in_double => return true,
            b'$' if !in_single && i + 1 < bytes.len() && bytes[i + 1] == b'(' => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

fn tokenize_command_argv(cmd: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = cmd.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '\\' if in_double => {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            }
            c if c.is_whitespace() && !in_single && !in_double => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Checks whether executed `sig_argv` strictly matches `expected_cmd` as an exact argv prefix
/// (allowing additional trailing test flags like `--nocapture` or `--offline`, while rejecting
/// single-word substrings and shell-chained spoofs).
fn argv_matches_expected_command(sig_argv: &[String], expected_cmd: &str) -> bool {
    let exp_argv = tokenize_command_argv(expected_cmd);
    if exp_argv.is_empty() || sig_argv.len() < exp_argv.len() {
        return false;
    }
    exp_argv
        .iter()
        .zip(sig_argv.iter())
        .all(|(e, s)| e.eq_ignore_ascii_case(s))
}

fn parent_dir_of_file(file_path: &str) -> String {
    let clean = file_path.trim().trim_start_matches("./").trim_start_matches('/');
    match clean.rsplit_once('/') {
        Some((dir, _)) => normalize_scope_dir(dir),
        None => String::new(),
    }
}

/// Returns ancestor directory prefixes from root `""` down to the parent directory of `file_path`.
pub fn ancestor_dirs(file_path: &str) -> Vec<String> {
    let mut dirs = vec![String::new()];
    let clean = file_path.trim().trim_start_matches("./").trim_start_matches('/');
    let parent = match clean.rsplit_once('/') {
        Some((dir, _)) => dir,
        None => return dirs,
    };
    let mut acc = String::new();
    for seg in parent.split('/').filter(|s| !s.is_empty() && *s != ".") {
        if !acc.is_empty() {
            acc.push('/');
        }
        acc.push_str(seg);
        dirs.push(acc.clone());
    }
    dirs
}
