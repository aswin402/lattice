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

/// Structured representation of one directory-scoped DOX contract (`AGENTS.md`).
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
}

impl ScopedContract {
    /// Parses a DOX-formatted `AGENTS.md` document deterministically without any LLM.
    pub fn parse_dox_markdown(scope_path: impl Into<String>, markdown: &str) -> Self {
        let norm_scope = normalize_scope_dir(&scope_path.into());
        let content_hash = MerkleStore::hash_bytes(markdown.as_bytes());
        let mut purpose = String::new();
        let mut local_contracts = Vec::new();
        let mut non_weakening_rules = Vec::new();
        let mut verification_cmd = None;
        let mut child_index = BTreeSet::new();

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

        for raw_line in markdown.lines() {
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

        Self {
            scope_path: norm_scope,
            purpose,
            local_contracts,
            non_weakening_rules,
            verification_cmd,
            child_index,
            content_hash,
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
    /// - If the file itself is an `AGENTS.md` contract, parses and refreshes it (clearing drift).
    /// - Otherwise finds the nearest owning `ScopedContract` and flags it dirty until verified!
    pub fn on_file_write(&mut self, file_path: &str, new_content: &str, turn_idx: u64) {
        let clean_path = file_path.trim().trim_start_matches("./");
        if clean_path.ends_with("AGENTS.md") {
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
    pub fn on_verification_passed(&mut self, signal: &str) {
        let lower_sig = signal.to_ascii_lowercase();
        let to_clear: Vec<String> = self
            .dirty_scopes
            .iter()
            .filter(|(scope, state)| {
                let scope_match = !scope.is_empty() && lower_sig.contains(&scope.to_ascii_lowercase());
                let cmd_match = state
                    .verification_cmd
                    .as_ref()
                    .is_some_and(|cmd| {
                        let lc = cmd.to_ascii_lowercase();
                        lower_sig.contains(&lc) || lc.contains(&lower_sig)
                    });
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
}

/// Normalizes a directory scope path (`"./crates/auth/"` -> `"crates/auth"`, `"."` / `""` -> `""`).
pub fn normalize_scope_dir(path: &str) -> String {
    let trimmed = path
        .trim()
        .trim_start_matches("./")
        .trim_start_matches('/')
        .trim_end_matches("AGENTS.md")
        .trim_end_matches('/');
    if trimmed == "." {
        String::new()
    } else {
        trimmed.to_string()
    }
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
