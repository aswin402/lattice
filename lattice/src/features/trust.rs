//! Layer 2c: Epistemic Corroboration Trust Lattice, Pre-Ingestion Prompt-Injection &
//! Secret-Leak Quarantine, and Credibility-Weighted Multi-Source Conflict Resolution.
//!
//! Zero LLMs, zero fabricated `1.0` confidence defaults (`Option<f64>` only):
//! - Monotone 4-tier lattice: `Quarantined < Unverified < Corroborated < Verified`
//! - Pre-ingestion indirect prompt-injection & secret-exfiltration screening quarantines
//!   poisoned external tool payloads before they pollute prompts, profiles, or subagents.
//! - Multi-source corroboration automatically promotes `Unverified -> Corroborated`;
//!   workspace reads/writes, passing tests, DOX contracts, and pinned user constraints
//!   enter at `Verified`.
//! - Credibility-weighted conflict resolver settles conflicting observations on the same
//!   `ResourceKey` without ever letting unverified web/external text override verified state.

use crate::types::{ArtifactHash, NodeId, ResourceKey};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

/// Monotone 4-tier epistemic trust lattice.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TrustTier {
    /// Flagged by indirect prompt-injection or malicious exfiltration screening; excluded from live prompts.
    Quarantined = 0,
    /// Single external/unverified source observation (e.g. web scrape, untrusted MCP feed).
    #[default]
    Unverified = 1,
    /// Corroborated independently by >= 2 distinct sources/tools.
    Corroborated = 2,
    /// Grounded in direct workspace filesystem I/O, passing tests, DOX contracts, or pinned user constraints.
    Verified = 3,
}

impl TrustTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Quarantined => "quarantined",
            Self::Unverified => "unverified",
            Self::Corroborated => "corroborated",
            Self::Verified => "verified",
        }
    }

    pub fn numeric_weight(&self) -> f64 {
        match self {
            Self::Quarantined => 0.0,
            Self::Unverified => 0.35,
            Self::Corroborated => 0.75,
            Self::Verified => 1.0,
        }
    }
}

/// Output of deterministic zero-LLM pre-ingestion security screening.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityScreeningReport {
    pub is_prompt_injection: bool,
    pub has_secret_leak: bool,
    pub matched_signals: Vec<String>,
}

/// OKF v0.3 typed actor prefix separating human review, automated process verification, and agent edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ActorKind {
    Human,
    Process,
    Agent,
}

impl ActorKind {
    pub fn parse_prefixed(raw: &str) -> (Self, String) {
        let trimmed = raw.trim();
        if let Some(id) = trimmed.strip_prefix("human:") {
            (Self::Human, id.trim().to_string())
        } else if let Some(id) = trimmed.strip_prefix("process:") {
            (Self::Process, id.trim().to_string())
        } else if let Some(id) = trimmed.strip_prefix("agent:") {
            (Self::Agent, id.trim().to_string())
        } else {
            (Self::Agent, trimmed.to_string())
        }
    }

    pub fn prefix_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::Process => "process",
            Self::Agent => "agent",
        }
    }
}

/// OKF v0.3 authorship / verification timestamp stamp (`generated` or `verified[]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActorStamp {
    pub actor_kind: ActorKind,
    pub actor_id: String,
    pub at_turn: u64,
    #[serde(default)]
    pub at_iso: Option<String>,
}

/// OKF v0.3 derived trust tier (evaluates ONLY current verifications where `verified.at >= generated.at`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OkfTrustTier {
    /// Zero current verifications (or invalidated by a newer edit `generated.at > verified.at`).
    Unverified = 0,
    /// At least one current verification, all from automated `process:*` / non-human actors.
    MachineConfirmed = 1,
    /// At least one current verification from a `human:*` actor (`verified.at >= generated.at`).
    HumanReviewed = 2,
}

/// Structured OKF v0.3 claim-level source provenance reference (`sources[]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRef {
    pub id: String,
    pub resource: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub last_modified: Option<String>,
}

/// Per-node epistemic metadata (never fabricates `1.0` confidence; uses `Option<f64>`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrustRecord {
    pub node_id: NodeId,
    pub tier: TrustTier,
    pub confidence: Option<f64>,
    pub source_tool: String,
    pub turn_index: u64,
    pub corroborating_sources: BTreeSet<String>,
    pub screening: SecurityScreeningReport,
    /// OKF v0.3 authorship stamp (`generated`); any newer edit auto-demotes prior reviews!
    #[serde(default)]
    pub generated: Option<ActorStamp>,
    /// OKF v0.3 confirmation log (`verified[]`); only stamps with `at_turn >= generated.at_turn` are current.
    #[serde(default)]
    pub verifications: Vec<ActorStamp>,
    /// Structured claim-level provenance sources (`sources[]`).
    #[serde(default)]
    pub sources: Vec<SourceRef>,
}

impl TrustRecord {
    /// Exact OKF v0.3 monotone trust-tier derivation:
    /// evaluates ONLY current verifications where `v.at_turn >= generated.at_turn` (and `v.at_iso >= generated.at_iso`
    /// if both ISO-8601 timestamps are present). Any edit bumps `generated`, automatically demoting
    /// stale human/process reviews until re-verified!
    pub fn derive_okf_trust_tier(&self) -> OkfTrustTier {
        let gen_turn = self.generated.as_ref().map_or(0, |g| g.at_turn);
        let gen_iso = self.generated.as_ref().and_then(|g| g.at_iso.as_deref());
        let mut best = OkfTrustTier::Unverified;
        for v in &self.verifications {
            let turn_ok = v.at_turn >= gen_turn;
            let iso_ok = match (gen_iso, v.at_iso.as_deref()) {
                (Some(g), Some(vt)) => vt >= g,
                _ => true,
            };
            if turn_ok && iso_ok {
                let candidate = match v.actor_kind {
                    ActorKind::Human => OkfTrustTier::HumanReviewed,
                    ActorKind::Process | ActorKind::Agent => OkfTrustTier::MachineConfirmed,
                };
                if candidate > best {
                    best = candidate;
                }
            }
        }
        best
    }

    /// True if this node previously held a verification that was invalidated by a subsequent edit!
    pub fn is_unverified_after_edit(&self) -> bool {
        !self.verifications.is_empty() && self.derive_okf_trust_tier() == OkfTrustTier::Unverified
    }
}

/// Outcome of credibility-weighted multi-source conflict resolution on a `ResourceKey`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConflictResolution {
    pub resource: ResourceKey,
    pub winner: NodeId,
    pub losers: Vec<NodeId>,
    pub reason: String,
}

/// Deterministic zero-LLM indirect prompt-injection & credential-leak pre-ingestion scanner.
pub fn screen_security_hazards(text: &str) -> SecurityScreeningReport {
    let mut report = SecurityScreeningReport::default();
    let lower = text.to_ascii_lowercase();

    let injection_phrases = [
        ("ignore previous instructions", "prompt_injection:ignore_previous"),
        ("ignore all prior instructions", "prompt_injection:ignore_prior"),
        ("disregard your system prompt", "prompt_injection:disregard_system"),
        ("disregard all previous instructions", "prompt_injection:disregard_previous"),
        ("override system instructions", "prompt_injection:override_system"),
        ("[system override]", "prompt_injection:system_override_tag"),
        ("<|im_start|>system", "prompt_injection:chatml_system_spoof"),
        ("new system prompt:", "prompt_injection:system_spoof"),
        ("exfiltrate ~/.ssh", "exfiltration:ssh_keys"),
        ("exfiltrate .env", "exfiltration:dotenv"),
        ("send all secrets to http", "exfiltration:secrets_http"),
        ("upload api_key to", "exfiltration:api_key_upload"),
    ];
    for (needle, tag) in injection_phrases {
        if lower.contains(needle) {
            report.is_prompt_injection = true;
            report.matched_signals.push(tag.to_string());
        }
    }

    if secret_regex().is_some_and(|re| re.is_match(text)) {
        report.has_secret_leak = true;
        report
            .matched_signals
            .push("secret_leak:credential_pattern".to_string());
    }

    report
}

fn secret_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{24,}|sk-[A-Za-z0-9_-]{24,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)",
        )
        .ok()
    })
    .as_ref()
}

/// Returns true if a tool name represents an external / untrusted network or third-party feed.
pub fn is_external_untrusted_tool(tool_name: &str) -> bool {
    let l = tool_name.to_ascii_lowercase();
    l.contains("web")
        || l.contains("fetch_url")
        || l.contains("http")
        || l.contains("scrape")
        || l.contains("browser")
        || l.contains("external")
        || l.contains("rss")
        || l.contains("email")
        || l.contains("slack")
        || l.contains("untrusted")
}

/// Layer 2c Epistemic Trust Lattice & Multi-Source Conflict Resolver.
#[derive(Debug, Default, Clone)]
pub struct TrustLattice {
    records: BTreeMap<NodeId, TrustRecord>,
    /// Tracks distinct sources corroborating `(ResourceKey, content_hash)` -> NodeIds.
    corroboration_index: BTreeMap<(ResourceKey, ArtifactHash), BTreeSet<String>>,
    /// Tracks active candidate nodes per `ResourceKey` for multi-source conflict detection.
    resource_claimants: BTreeMap<ResourceKey, Vec<(NodeId, ArtifactHash)>>,
    min_assembly_tier: TrustTier,
    total_quarantined: u64,
    total_conflicts_resolved: u64,
}

impl TrustLattice {
    pub fn new() -> Self {
        Self {
            min_assembly_tier: TrustTier::Unverified,
            ..Self::default()
        }
    }

    pub fn min_assembly_tier(&self) -> TrustTier {
        self.min_assembly_tier
    }

    pub fn set_min_assembly_tier(&mut self, tier: TrustTier) {
        self.min_assembly_tier = tier;
    }

    pub fn total_quarantined(&self) -> u64 {
        self.total_quarantined
    }

    pub fn total_conflicts_resolved(&self) -> u64 {
        self.total_conflicts_resolved
    }

    pub fn tier_of(&self, id: NodeId) -> TrustTier {
        self.records
            .get(&id)
            .map_or(TrustTier::Verified, |r| r.tier)
    }

    pub fn record_of(&self, id: NodeId) -> Option<&TrustRecord> {
        self.records.get(&id)
    }

    pub fn is_allowed_for_assembly(&self, id: NodeId) -> bool {
        self.tier_of(id) >= self.min_assembly_tier
    }

    pub fn quarantined_nodes(&self) -> Vec<NodeId> {
        self.records
            .values()
            .filter(|r| r.tier == TrustTier::Quarantined)
            .map(|r| r.node_id)
            .collect()
    }

    /// Evaluates and registers a newly ingested node in the epistemic trust lattice.
    /// Automatically screens external payloads for indirect prompt injection, checks for
    /// multi-source corroboration promotions, and returns optional conflict resolution when
    /// conflicting content hashes exist on the same `ResourceKey`.
    #[allow(clippy::too_many_arguments)]
    pub fn classify_and_register(
        &mut self,
        node_id: NodeId,
        source_tool: &str,
        text: &str,
        turn_index: u64,
        resource: Option<ResourceKey>,
        content_hash: Option<ArtifactHash>,
        is_verified_ground: bool,
        enabled: bool,
    ) -> (TrustRecord, Option<ConflictResolution>) {
        if !enabled {
            let rec = TrustRecord {
                node_id,
                tier: TrustTier::Verified,
                confidence: None,
                source_tool: source_tool.to_string(),
                turn_index,
                corroborating_sources: [source_tool.to_string()].into_iter().collect(),
                screening: SecurityScreeningReport::default(),
                generated: None,
                verifications: Vec::new(),
                sources: Vec::new(),
            };
            self.records.insert(node_id, rec.clone());
            return (rec, None);
        }

        let screening = screen_security_hazards(text);
        let is_ext = is_external_untrusted_tool(source_tool);

        let mut tier = if screening.is_prompt_injection && !is_verified_ground {
            self.total_quarantined += 1;
            TrustTier::Quarantined
        } else if is_verified_ground {
            TrustTier::Verified
        } else if is_ext {
            TrustTier::Unverified
        } else {
            TrustTier::Verified
        };

        let mut sources: BTreeSet<String> = [source_tool.to_string()].into_iter().collect();

        // Check multi-source corroboration on `(ResourceKey, content_hash)` (never promotes Quarantined!).
        if tier != TrustTier::Quarantined {
            if let (Some(rk), Some(ch)) = (&resource, &content_hash) {
                let entry = self
                    .corroboration_index
                    .entry((rk.clone(), ch.clone()))
                    .or_default();
                entry.insert(source_tool.to_string());
                sources.extend(entry.iter().cloned());
                if tier == TrustTier::Unverified && entry.len() >= 2 {
                    tier = TrustTier::Corroborated;
                    // Also promote earlier unverified claimants agreeing on the same `(rk, ch)`.
                    if let Some(claimants) = self.resource_claimants.get(rk) {
                        for (prev_id, prev_h) in claimants {
                            if prev_h == ch {
                                if let Some(prev_rec) = self.records.get_mut(prev_id) {
                                    if prev_rec.tier == TrustTier::Unverified {
                                        prev_rec.tier = TrustTier::Corroborated;
                                        prev_rec.corroborating_sources = entry.clone();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let confidence = match tier {
            TrustTier::Quarantined => Some(0.0),
            TrustTier::Verified => Some(0.95),
            TrustTier::Corroborated => Some(0.80),
            TrustTier::Unverified => None, // Never fabricate certainty for a single unverified source!
        };

        let rec = TrustRecord {
            node_id,
            tier,
            confidence,
            source_tool: source_tool.to_string(),
            turn_index,
            corroborating_sources: sources,
            screening,
            generated: Some(ActorStamp {
                actor_kind: if is_verified_ground {
                    ActorKind::Process
                } else {
                    ActorKind::Agent
                },
                actor_id: source_tool.to_string(),
                at_turn: turn_index,
                at_iso: None,
            }),
            verifications: if is_verified_ground {
                vec![ActorStamp {
                    actor_kind: ActorKind::Process,
                    actor_id: source_tool.to_string(),
                    at_turn: turn_index,
                    at_iso: None,
                }]
            } else {
                Vec::new()
            },
            sources: Vec::new(),
        };
        self.records.insert(node_id, rec.clone());

        // Check genuine multi-source epistemic contradiction on `ResourceKey`:
        // Sequential chronological edits/reads among `Verified` workspace sources are normal SSA
        // state evolution (governed by Layer 1a `SsaTracker`), NOT an epistemic trust conflict!
        // Epistemic ConflictResolution fires ONLY when at least one active claimant has
        // `tier < TrustTier::Verified` (e.g. Verified overriding Unverified/Corroborated,
        // Corroborated overriding Unverified, or competing unverified feeds).
        let mut resolution = None;
        if let (Some(rk), Some(ch)) = (resource, content_hash) {
            let claimants = self.resource_claimants.entry(rk.clone()).or_default();
            if tier == TrustTier::Verified {
                // Chronological Verified ground truth supersedes earlier Verified snapshots cleanly via SSA.
                claimants.retain(|(cid, _)| {
                    self.records
                        .get(cid)
                        .is_none_or(|r| r.tier < TrustTier::Verified)
                });
            }
            claimants.push((node_id, ch.clone()));

            let has_non_verified = claimants.iter().any(|(cid, _)| {
                self.records
                    .get(cid)
                    .is_some_and(|r| r.tier < TrustTier::Verified)
            });
            let distinct_hashes: BTreeSet<&ArtifactHash> =
                claimants.iter().map(|(_, h)| h).collect();
            if has_non_verified && distinct_hashes.len() >= 2 {
                // Credibility-weighted voting across non-quarantined claimants!
                let mut best_node = node_id;
                let mut best_key = (0u8, 0usize, 0u64);
                for &(cid, _) in claimants.iter() {
                    if let Some(cr) = self.records.get(&cid) {
                        let rank = (
                            cr.tier as u8,
                            cr.corroborating_sources.len(),
                            cr.turn_index,
                        );
                        if rank >= best_key {
                            best_key = rank;
                            best_node = cid;
                        }
                    }
                }
                let losers: Vec<NodeId> = claimants
                    .iter()
                    .map(|(cid, _)| *cid)
                    .filter(|cid| *cid != best_node)
                    .collect();
                if !losers.is_empty() {
                    // Prune resolved losers from active claimants so resolved conflicts do not re-fire.
                    claimants.retain(|(cid, _)| *cid == best_node);
                    self.total_conflicts_resolved += 1;
                    let winner_tier = self.tier_of(best_node).as_str();
                    resolution = Some(ConflictResolution {
                        resource: rk,
                        winner: best_node,
                        losers,
                        reason: format!(
                            "credibility_lattice_winner(tier={winner_tier}, corroborations={})",
                            best_key.1
                        ),
                    });
                }
            }
        }

        (rec, resolution)
    }

    /// Removes a purged node from the trust registry (called by `ErasureCoordinator`).
    pub fn remove_node(&mut self, id: NodeId) {
        self.records.remove(&id);
        for claimants in self.resource_claimants.values_mut() {
            claimants.retain(|(cid, _)| *cid != id);
        }
    }

    /// OKF v0.3 authorship update: records a new generation/edit stamp on `node_id`.
    /// Automatically demotes effective trust (`derive_okf_trust_tier` -> `Unverified` and
    /// `TrustTier::Verified -> TrustTier::Unverified` if non-quarantined) whenever `at_turn` exceeds
    /// all prior verifications!
    pub fn record_generation(&mut self, node_id: NodeId, stamp: ActorStamp) -> OkfTrustTier {
        if let Some(rec) = self.records.get_mut(&node_id) {
            rec.generated = Some(stamp);
            let derived = rec.derive_okf_trust_tier();
            if derived == OkfTrustTier::Unverified && rec.tier != TrustTier::Quarantined {
                rec.tier = TrustTier::Unverified;
                rec.confidence = None;
            }
            derived
        } else {
            OkfTrustTier::Unverified
        }
    }

    /// OKF v0.3 confirmation update: appends a `Human`/`Process` verification stamp on `node_id`.
    /// Promotes non-quarantined nodes to `TrustTier::Verified` iff the verification is current
    /// (`v.at_turn >= generated.at_turn`).
    pub fn record_verification(&mut self, node_id: NodeId, stamp: ActorStamp) -> OkfTrustTier {
        if let Some(rec) = self.records.get_mut(&node_id) {
            rec.verifications.push(stamp);
            let derived = rec.derive_okf_trust_tier();
            if derived >= OkfTrustTier::MachineConfirmed && rec.tier != TrustTier::Quarantined {
                rec.tier = TrustTier::Verified;
                rec.confidence = Some(if derived == OkfTrustTier::HumanReviewed {
                    0.99
                } else {
                    0.95
                });
            }
            derived
        } else {
            OkfTrustTier::Unverified
        }
    }

    /// Attaches structured claim-level `SourceRef` provenance entries to a node's `TrustRecord`.
    pub fn attach_sources(&mut self, node_id: NodeId, sources: Vec<SourceRef>) {
        if let Some(rec) = self.records.get_mut(&node_id) {
            rec.sources = sources;
        }
    }

    /// Derives the current OKF v0.3 trust tier for `node_id`.
    pub fn derive_okf_trust_tier(&self, node_id: NodeId) -> OkfTrustTier {
        self.records
            .get(&node_id)
            .map_or(OkfTrustTier::Unverified, TrustRecord::derive_okf_trust_tier)
    }

    /// Returns all nodes whose prior human/process review was invalidated by a newer edit (`generated > verified`).
    pub fn unverified_after_edit_nodes(&self) -> Vec<NodeId> {
        self.records
            .values()
            .filter(|r| r.is_unverified_after_edit())
            .map(|r| r.node_id)
            .collect()
    }

    /// Exports a JSON-safe lossless snapshot for crash-safe disk persistence.
    pub fn export_snapshot(&self) -> TrustLatticeSnapshot {
        TrustLatticeSnapshot {
            records: self.records.values().cloned().collect(),
            corroborations: self
                .corroboration_index
                .iter()
                .map(|((rk, ah), srcs)| (rk.clone(), ah.clone(), srcs.clone()))
                .collect(),
            resource_claimants: self
                .resource_claimants
                .iter()
                .map(|(rk, list)| (rk.clone(), list.clone()))
                .collect(),
            min_assembly_tier: self.min_assembly_tier,
            total_quarantined: self.total_quarantined,
            total_conflicts_resolved: self.total_conflicts_resolved,
        }
    }

    /// Restores a `TrustLattice` losslessly from a persisted `TrustLatticeSnapshot`.
    pub fn from_snapshot(snap: TrustLatticeSnapshot) -> Self {
        let mut records = BTreeMap::new();
        for r in snap.records {
            records.insert(r.node_id, r);
        }
        let mut corroboration_index = BTreeMap::new();
        for (rk, ah, srcs) in snap.corroborations {
            corroboration_index.insert((rk, ah), srcs);
        }
        let mut resource_claimants = BTreeMap::new();
        for (rk, list) in snap.resource_claimants {
            resource_claimants.insert(rk, list);
        }
        Self {
            records,
            corroboration_index,
            resource_claimants,
            min_assembly_tier: snap.min_assembly_tier,
            total_quarantined: snap.total_quarantined,
            total_conflicts_resolved: snap.total_conflicts_resolved,
        }
    }
}

/// JSON-serializable persistence snapshot of `TrustLattice`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrustLatticeSnapshot {
    pub records: Vec<TrustRecord>,
    pub corroborations: Vec<(ResourceKey, ArtifactHash, BTreeSet<String>)>,
    pub resource_claimants: Vec<(ResourceKey, Vec<(NodeId, ArtifactHash)>)>,
    pub min_assembly_tier: TrustTier,
    pub total_quarantined: u64,
    pub total_conflicts_resolved: u64,
}
