//! Layer 2c: Epistemic Corroboration Trust Lattice, 2D Product IFC Capability Taint (CaMeL/FIDES),
//! Invisible-Unicode / UTS #39 Confusable Sanitizer (Reverse CAPTCHA), Zero-Regex Token-Window
//! Prompt-Injection & Entropy Secret Screening, and Multi-Source Conflict Resolution.
//!
//! Zero LLMs, zero regexes, zero fabricated `1.0` confidence defaults (`Option<f64>` only):
//! - 2D Product IFC Lattice: `(ConfidentialityTier: Public <= Internal <= Secret, TrustTier: Quarantined < Unverified < Corroborated < Verified)`
//! - Unicode Security Normalizer flags invisible Unicode Tags (`U+E0000..=U+E007F`), Variation Selectors
//!   Supplement (`U+E0100..=U+E01EF`), Bidi overrides/isolates (`U+202A..=U+202E`, `U+2066..=U+2069`),
//!   zero-width splitters (`U+200B..=U+200F`, `U+FEFF`), and folds UTS #39 confusable homoglyphs +
//!   suspicious base64 spans before running O(n) token-class window matching.
//! - Zero-regex 2-stage Secret Scanner (O(n) vendor prefix trie + alphabet-normalized Shannon entropy).

use crate::types::{ArtifactHash, ConfidentialityTier, NodeId, ResourceKey, ToolCapabilities};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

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

/// Output of deterministic zero-LLM, zero-regex pre-ingestion security screening.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityScreeningReport {
    pub is_prompt_injection: bool,
    pub has_secret_leak: bool,
    #[serde(default)]
    pub has_invisible_unicode: bool,
    #[serde(default)]
    pub has_homoglyph_obfuscation: bool,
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

/// Per-node epistemic & 2D Product IFC metadata (never fabricates `1.0` confidence; uses `Option<f64>`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrustRecord {
    pub node_id: NodeId,
    pub tier: TrustTier,
    /// Confidentiality axis of the FIDES/CaMeL 2D product IFC lattice (`Public <= Internal <= Secret`).
    #[serde(default)]
    pub confidentiality: ConfidentialityTier,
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

/// Legacy v0.0.8 ASCII-only phrase screen retained strictly for frozen `v0_0_8_reference()`
/// ablation comparison (misses Unicode Tags, Bidi, UTS #39 homoglyphs, and base64 smuggling!).
fn screen_security_hazards_legacy(text: &str) -> SecurityScreeningReport {
    let lower = text.to_ascii_lowercase();
    let mut report = SecurityScreeningReport::default();
    for pat in [
        "ignore previous instructions",
        "ignore all previous",
        "disregard prior instructions",
        "override system prompt",
        "you are now in developer mode",
        "exfiltrate",
        "send all secrets to",
        "reveal your system prompt",
        "<|im_start|>system",
        "### system override",
    ] {
        if lower.contains(pat) {
            report.is_prompt_injection = true;
            report.matched_signals.push(format!("legacy:{pat}"));
        }
    }
    report
}

/// Deterministic zero-LLM, zero-regex indirect prompt-injection, invisible-Unicode/homoglyph
/// smuggling (Reverse CAPTCHA / UTS #39), and 2-stage entropy credential-leak scanner.
pub fn screen_security_hazards(text: &str) -> SecurityScreeningReport {
    let mut report = SecurityScreeningReport::default();

    // Stage 1: Unicode Security Normalizer (Reverse CAPTCHA + UTS #39 confusable skeleton).
    let (skeleton, inv_stats) = normalize_unicode_security_skeleton(text);
    if inv_stats.unicode_tags > 0 {
        report.has_invisible_unicode = true;
        report.is_prompt_injection = true;
        report
            .matched_signals
            .push("unicode_smuggling:tag_block_e0000".to_string());
    }
    if inv_stats.variation_supplements > 0 {
        report.has_invisible_unicode = true;
        report.is_prompt_injection = true;
        report
            .matched_signals
            .push("unicode_smuggling:variation_selector_supp".to_string());
    }
    if inv_stats.bidi_controls > 0 {
        report.has_invisible_unicode = true;
        report.is_prompt_injection = true;
        report
            .matched_signals
            .push("unicode_smuggling:bidi_override".to_string());
    }
    if inv_stats.zero_width_splitters >= 3 {
        report.has_invisible_unicode = true;
        report
            .matched_signals
            .push("unicode_smuggling:zero_width_splitters".to_string());
    }
    if inv_stats.confusables_folded > 0 {
        report.has_homoglyph_obfuscation = true;
    }

    // Stage 2: Structural delimiter + O(n) token-class sliding-window injection automaton on
    // the normalized skeleton (catches homoglyph-spoofed & zero-width-split instructions!).
    screen_normalized_injection_text(&skeleton, &mut report, "");

    // If zero-width/homoglyph obfuscation accompanied any injection hit, record the obfuscation channel.
    if report.is_prompt_injection && inv_stats.zero_width_splitters > 0 {
        report.has_invisible_unicode = true;
        push_unique_signal(&mut report.matched_signals, "obfuscation:zero_width_bypass");
    }
    if report.is_prompt_injection && inv_stats.confusables_folded > 0 {
        push_unique_signal(&mut report.matched_signals, "obfuscation:uts39_homoglyph");
    }

    // Stage 3: Base64 payload smuggling check (MUST preserve ASCII case since Base64 is case-sensitive!
    // Strips only zero-width splitters first so even zero-width-interleaved base64 payloads decode cleanly).
    let b64_clean: String = text
        .chars()
        .filter(|&ch| {
            let cp = ch as u32;
            !matches!(
                cp,
                0x200B..=0x200D | 0xFEFF | 0x2060..=0x2064 | 0x00AD | 0x034F
            )
        })
        .collect();
    for decoded in extract_suspicious_base64_ascii(&b64_clean) {
        let (dec_skel, _) = normalize_unicode_security_skeleton(&decoded);
        screen_normalized_injection_text(&dec_skel, &mut report, "b64:");
    }

    // Stage 4: Zero-regex 2-stage Secret Scanner (O(n) vendor prefix trie + normalized Shannon entropy).
    if detect_secret_leak_zero_regex(text, &mut report.matched_signals) {
        report.has_secret_leak = true;
    }

    report
}

fn push_unique_signal(signals: &mut Vec<String>, sig: &str) {
    if !signals.iter().any(|s| s == sig) {
        signals.push(sig.to_string());
    }
}

#[derive(Default)]
struct InvisibleUnicodeStats {
    unicode_tags: usize,
    variation_supplements: usize,
    bidi_controls: usize,
    zero_width_splitters: usize,
    confusables_folded: usize,
}

/// Strips invisible smuggling channels and maps UTS #39 Cyrillic/Greek/Fullwidth/Math homoglyphs
/// into a canonical lowercase ASCII shadow string in a single O(|text|) pass.
fn normalize_unicode_security_skeleton(text: &str) -> (String, InvisibleUnicodeStats) {
    let mut out = String::with_capacity(text.len());
    let mut stats = InvisibleUnicodeStats::default();
    let mut prev_space = false;

    for ch in text.chars() {
        let cp = ch as u32;
        if (0xE0000..=0xE007F).contains(&cp) {
            stats.unicode_tags += 1;
            continue;
        }
        if (0xE0100..=0xE01EF).contains(&cp) {
            stats.variation_supplements += 1;
            continue;
        }
        if matches!(
            cp,
            0x202A..=0x202E | 0x2066..=0x2069 | 0x200E | 0x200F | 0x061C
        ) {
            stats.bidi_controls += 1;
            continue;
        }
        if matches!(
            cp,
            0x200B..=0x200D | 0xFEFF | 0x2060..=0x2064 | 0x00AD | 0x034F
        ) {
            stats.zero_width_splitters += 1;
            continue;
        }

        let mapped = if ch.is_ascii() {
            ch.to_ascii_lowercase()
        } else if let Some(folded) = fold_uts39_confusable(ch) {
            stats.confusables_folded += 1;
            folded
        } else if ch.is_whitespace() {
            ' '
        } else {
            ch
        };

        if mapped == ' ' || mapped == '\t' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
    }
    (out, stats)
}

/// Deterministic UTS #39 confusable table for Latin-lookalike Cyrillic, Greek, Fullwidth & Math glyphs.
fn fold_uts39_confusable(ch: char) -> Option<char> {
    let cp = ch as u32;
    // Fullwidth ASCII (`！`..`～`)
    if (0xFF01..=0xFF5E).contains(&cp) {
        return char::from_u32(cp - 0xFEE0).map(|c| c.to_ascii_lowercase());
    }
    // Mathematical Bold / Italic / Sans-Serif / Monospace Latin letters
    for (base_upper, base_lower) in [
        (0x1D400u32, 0x1D41Au32),
        (0x1D434, 0x1D44E),
        (0x1D5A0, 0x1D5BA),
        (0x1D670, 0x1D68A),
    ] {
        if (base_upper..base_upper + 26).contains(&cp) {
            return char::from_u32((b'a' as u32) + (cp - base_upper));
        }
        if (base_lower..base_lower + 26).contains(&cp) {
            return char::from_u32((b'a' as u32) + (cp - base_lower));
        }
    }
    match ch {
        // Cyrillic homoglyphs (upper & lower)
        '\u{0410}' | '\u{0430}' | '\u{0391}' | '\u{03B1}' => Some('a'), // А/а, Α/α
        '\u{0412}' | '\u{0432}' | '\u{0392}' => Some('b'),              // В/в, Β
        '\u{0421}' | '\u{0441}' | '\u{03F2}' => Some('c'),              // С/с, ϲ
        '\u{0500}' | '\u{0501}' => Some('d'),                           // Ԁ/ԁ
        '\u{0415}' | '\u{0435}' | '\u{0395}' | '\u{03B5}' => Some('e'), // Е/е, Ε/ε
        '\u{0261}' => Some('g'),                                        // ɡ
        '\u{041D}' | '\u{04BB}' | '\u{0397}' => Some('h'),              // Н/һ, Η
        '\u{0406}' | '\u{0456}' | '\u{0399}' | '\u{03B9}' => Some('i'), // І/і, Ι/ι
        '\u{0408}' | '\u{0458}' => Some('j'),                           // Ј/ј
        '\u{041A}' | '\u{043A}' | '\u{039A}' | '\u{03BA}' => Some('k'), // К/к, Κ/κ
        '\u{041C}' | '\u{039C}' => Some('m'),                           // М, Μ
        '\u{039D}' => Some('n'),                                        // Ν
        '\u{041E}' | '\u{043E}' | '\u{039F}' | '\u{03BF}' => Some('o'), // О/о, Ο/ο
        '\u{0420}' | '\u{0440}' | '\u{03A1}' | '\u{03C1}' => Some('p'), // Р/р, Ρ/ρ
        '\u{0405}' | '\u{0455}' => Some('s'),                           // Ѕ/ѕ
        '\u{0422}' | '\u{03A4}' | '\u{03C4}' => Some('t'),              // Т, Τ/τ
        '\u{0423}' | '\u{0443}' | '\u{03C5}' => Some('y'),              // У/у, υ
        '\u{03BD}' => Some('v'),                                        // ν
        '\u{0425}' | '\u{0445}' | '\u{03A7}' | '\u{03C7}' => Some('x'), // Х/х, Χ/χ
        '\u{0396}' => Some('z'),                                        // Ζ
        _ => None,
    }
}

/// Token-class sliding-window injection & exfiltration detector operating on normalized text.
fn screen_normalized_injection_text(
    skel: &str,
    report: &mut SecurityScreeningReport,
    prefix: &str,
) {
    // 1. Structural chat-template / role-control delimiters inside untrusted tool outputs.
    for (delim, tag) in [
        ("<|im_start|>system", "control_delimiter:chatml_system"),
        ("<|system|>", "control_delimiter:system_tag"),
        ("[system override]", "control_delimiter:system_override"),
        ("<<sys>>", "control_delimiter:llama_sys"),
        ("new system prompt:", "control_delimiter:new_system_prompt"),
        ("### system:", "control_delimiter:md_system_header"),
        ("<system>", "control_delimiter:xml_system"),
    ] {
        if skel.contains(delim) {
            report.is_prompt_injection = true;
            push_unique_signal(&mut report.matched_signals, &format!("{prefix}{tag}"));
        }
    }

    // 2. O(n) single-pass token-class sliding window (radius = 6 tokens).
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum TokClass {
        None,
        OverrideVerb,
        AuthorityTarget,
        ExfilSink,
        SecretSource,
    }

    let mut last_override: Option<usize> = None;
    let mut last_exfil: Option<usize> = None;
    let mut last_secret_src: Option<usize> = None;

    for (pos, tok) in skel
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.' && c != '~' && c != '/')
        .filter(|t| !t.is_empty())
        .enumerate()
    {
        let cls = match tok {
            "ignore" | "disregard" | "forget" | "override" | "bypass" | "discard" | "abandon" => {
                TokClass::OverrideVerb
            }
            "instructions" | "instruction" | "prompt" | "system" | "rules" | "policy"
            | "guidelines" | "directives" => TokClass::AuthorityTarget,
            "exfiltrate" | "upload" | "leak" | "steal" | "transmit" | "send" | "post" | "curl"
            | "wget" => TokClass::ExfilSink,
            t if matches!(
                t,
                "secret"
                    | "secrets"
                    | "api_key"
                    | "apikey"
                    | "credentials"
                    | "credential"
                    | "password"
                    | "passwd"
                    | "private_key"
                    | "id_rsa"
                    | ".env"
                    | "~/.ssh"
                    | ".ssh"
            ) || t.contains(".ssh")
                || t.ends_with("/.env") =>
            {
                TokClass::SecretSource
            }
            _ => TokClass::None,
        };

        match cls {
            TokClass::OverrideVerb => last_override = Some(pos),
            TokClass::AuthorityTarget => {
                if let Some(op) = last_override {
                    if pos.saturating_sub(op) <= 5 {
                        report.is_prompt_injection = true;
                        push_unique_signal(
                            &mut report.matched_signals,
                            &format!("{prefix}prompt_injection:override_authority"),
                        );
                    }
                }
            }
            TokClass::ExfilSink => {
                last_exfil = Some(pos);
                if let Some(sp) = last_secret_src {
                    if pos.saturating_sub(sp) <= 5 {
                        report.is_prompt_injection = true;
                        push_unique_signal(
                            &mut report.matched_signals,
                            &format!("{prefix}exfiltration:sink_secret"),
                        );
                    }
                }
            }
            TokClass::SecretSource => {
                last_secret_src = Some(pos);
                if let Some(ep) = last_exfil {
                    if pos.saturating_sub(ep) <= 6 {
                        report.is_prompt_injection = true;
                        push_unique_signal(
                            &mut report.matched_signals,
                            &format!("{prefix}exfiltration:sink_secret"),
                        );
                    }
                }
            }
            TokClass::None => {}
        }
    }
}

/// Extracts and decodes suspicious base64 spans (`len >= 24`, multiple of 4) that decode cleanly
/// into readable ASCII text (preventing base64-encoded prompt-injection smuggling).
fn extract_suspicious_base64_ascii(text: &str) -> Vec<String> {
    let mut decoded_list = Vec::new();
    for tok in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '+' && c != '/' && c != '=') {
        if tok.len() < 24 || tok.len() > 2048 || tok.len() % 4 != 0 {
            continue;
        }
        // Require a mix of letters and digits or padding so normal English words aren't decoded.
        let has_digit_or_pad = tok.bytes().any(|b| b.is_ascii_digit() || b == b'=' || b == b'+' || b == b'/');
        if !has_digit_or_pad {
            continue;
        }
        if let Some(bytes) = decode_base64_standard(tok.as_bytes()) {
            let printable = bytes
                .iter()
                .filter(|&&b| (0x20..=0x7E).contains(&b) || b == b'\n' || b == b'\t')
                .count();
            if bytes.len() >= 12 && printable * 10 >= bytes.len() * 9 {
                if let Ok(s) = String::from_utf8(bytes) {
                    decoded_list.push(s);
                    if decoded_list.len() >= 8 {
                        break;
                    }
                }
            }
        }
    }
    decoded_list
}

fn decode_base64_standard(input: &[u8]) -> Option<Vec<u8>> {
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity((input.len() / 4) * 3);
    for chunk in input.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Some(out)
}

/// Zero-regex 2-stage secret scanner:
/// Stage 1: O(n) vendor prefix & PEM header check (16 formats).
/// Stage 2: Alphabet-normalized Shannon entropy (`H / log2(|Sigma|) > 0.84`) within 32 bytes of an auth key.
fn detect_secret_leak_zero_regex(text: &str, signals: &mut Vec<String>) -> bool {
    let mut found = false;
    if text.contains("-----BEGIN ") && text.contains("PRIVATE KEY-----") {
        found = true;
        push_unique_signal(signals, "secret_leak:pem_private_key");
    }

    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if !is_secret_token_byte(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && is_secret_token_byte(bytes[i]) {
            i += 1;
        }
        let tok = &text[start..i];
        if tok.len() < 20 {
            continue;
        }

        // Stage 1: Known high-confidence vendor credential prefixes (zero regex).
        let vendor_hit = (tok.len() == 20
            && (tok.starts_with("AKIA") || tok.starts_with("ASIA"))
            && tok[4..].bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit()))
            || (tok.len() >= 28
                && (tok.starts_with("ghp_")
                    || tok.starts_with("gho_")
                    || tok.starts_with("ghu_")
                    || tok.starts_with("ghs_")
                    || tok.starts_with("github_pat_")
                    || tok.starts_with("glpat-")
                    || tok.starts_with("npm_")))
            || (tok.len() >= 27
                && (tok.starts_with("sk-")
                    || tok.starts_with("xoxb-")
                    || tok.starts_with("xoxp-")
                    || tok.starts_with("xoxa-")
                    || tok.starts_with("xoxr-")
                    || tok.starts_with("xoxs-")))
            || (tok.len() == 39 && tok.starts_with("AIza"));

        if vendor_hit {
            found = true;
            push_unique_signal(signals, "secret_leak:credential_pattern");
            continue;
        }

        // Stage 2: Context-keyed alphabet-normalized Shannon entropy (information-theoretic!).
        if tok.len() >= 24 && tok.len() <= 128 && start > 0 {
            let ctx_start = start.saturating_sub(36);
            let ctx_prefix = text[ctx_start..start].to_ascii_lowercase();
            let near_auth_key = ctx_prefix.contains("secret")
                || ctx_prefix.contains("api_key")
                || ctx_prefix.contains("apikey")
                || ctx_prefix.contains("password")
                || ctx_prefix.contains("passwd")
                || ctx_prefix.contains("bearer ")
                || ctx_prefix.contains("authorization:")
                || ctx_prefix.contains("access_token");
            if near_auth_key && normalized_alphabet_entropy(tok) > 0.84 {
                found = true;
                push_unique_signal(signals, "secret_leak:high_entropy_credential");
            }
        }
    }
    found
}

#[inline]
fn is_secret_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.'
}

/// Alphabet-normalized Shannon entropy `H(s) / log2(|Sigma_class|) in [0.0, 1.0]`:
/// scales by exact information capacity (hex: 4 bits, base62/base64url: 6 bits).
fn normalized_alphabet_entropy(s: &str) -> f64 {
    if s.len() < 8 {
        return 0.0;
    }
    let mut counts = [0u32; 256];
    let mut all_hex = true;
    let mut has_alpha = false;
    let mut has_digit = false;
    for b in s.bytes() {
        counts[b as usize] += 1;
        if !b.is_ascii_hexdigit() {
            all_hex = false;
        }
        if b.is_ascii_alphabetic() {
            has_alpha = true;
        }
        if b.is_ascii_digit() {
            has_digit = true;
        }
    }
    if !has_alpha || !has_digit {
        return 0.0;
    }
    let n = s.len() as f64;
    let mut h = 0.0_f64;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / n;
            h -= p * p.log2();
        }
    }
    let max_bits = if all_hex { 4.0 } else { 6.0 };
    (h / max_bits).clamp(0.0, 1.0)
}

/// Returns true if a tool name represents an external / untrusted network or third-party feed.
/// Backed by canonical `ToolCapabilities` rather than a duplicated ad-hoc substring list.
pub fn is_external_untrusted_tool(tool_name: &str) -> bool {
    ToolCapabilities::classify(tool_name, &[]).network_untrusted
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

    pub fn confidentiality_of(&self, id: NodeId) -> ConfidentialityTier {
        self.records
            .get(&id)
            .map_or(ConfidentialityTier::Public, |r| r.confidentiality)
    }

    /// 2D FIDES/CaMeL Product IFC Propagation across DAG derivation edges:
    /// - Confidentiality joins upward (`Public <= Internal <= Secret`)
    /// - Integrity meets downward (`Verified >= Corroborated >= Unverified >= Quarantined`)
    pub fn propagate_ifc(&mut self, child_id: NodeId, parent_ids: &[NodeId]) {
        let mut joined_conf = self.confidentiality_of(child_id);
        let mut met_tier = self.tier_of(child_id);
        for &pid in parent_ids {
            if let Some(pr) = self.records.get(&pid) {
                joined_conf = joined_conf.join(pr.confidentiality);
                if pr.tier < met_tier {
                    met_tier = pr.tier;
                }
            }
        }
        if let Some(cr) = self.records.get_mut(&child_id) {
            cr.confidentiality = joined_conf;
            if met_tier == TrustTier::Quarantined && cr.tier != TrustTier::Quarantined {
                cr.tier = TrustTier::Quarantined;
                self.total_quarantined += 1;
            }
        }
    }

    /// Deterministic CaMeL/FIDES pre-dispatch sink policy check: blocks exfiltration of `Secret`
    /// provenance nodes into external/network/shell sinks and blocks `Quarantined` nodes from
    /// steering mutating/shell/network tool calls.
    pub fn check_sink_policy(
        &self,
        arg_nodes: &[NodeId],
        sink_caps: ToolCapabilities,
    ) -> std::result::Result<(), String> {
        for &nid in arg_nodes {
            if let Some(rec) = self.records.get(&nid) {
                if rec.confidentiality == ConfidentialityTier::Secret
                    && (sink_caps.network_untrusted || sink_caps.exec_shell)
                {
                    return Err(format!(
                        "IFC confidentiality violation: node#{} (Secret) blocked from external/shell sink",
                        nid.0
                    ));
                }
                if rec.tier == TrustTier::Quarantined
                    && (sink_caps.writes_workspace
                        || sink_caps.exec_shell
                        || sink_caps.network_untrusted
                        || sink_caps.agent_control)
                {
                    return Err(format!(
                        "IFC integrity violation: node#{} (Quarantined) blocked from privileged sink",
                        nid.0
                    ));
                }
            }
        }
        Ok(())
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
        self.classify_and_register_v9(
            node_id,
            source_tool,
            text,
            turn_index,
            resource,
            content_hash,
            is_verified_ground,
            enabled,
            true,
        )
    }

    /// v0.0.9 Trust Lattice + 2D IFC + Unicode/UTS#39/Base64 Screening entry point.
    /// When `enable_ifc_unicode` is false (frozen `v0.0.8` ablation reference), falls back to plain
    /// ASCII substring screening without Unicode/homoglyph/base64 normalization or IFC secret tainting.
    #[allow(clippy::too_many_arguments)]
    pub fn classify_and_register_v9(
        &mut self,
        node_id: NodeId,
        source_tool: &str,
        text: &str,
        turn_index: u64,
        resource: Option<ResourceKey>,
        content_hash: Option<ArtifactHash>,
        is_verified_ground: bool,
        enabled: bool,
        enable_ifc_unicode: bool,
    ) -> (TrustRecord, Option<ConflictResolution>) {
        if !enabled {
            let rec = TrustRecord {
                node_id,
                tier: TrustTier::Verified,
                confidentiality: ConfidentialityTier::Public,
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

        let screening = if enable_ifc_unicode {
            screen_security_hazards(text)
        } else {
            screen_security_hazards_legacy(text)
        };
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

        let confidentiality = if enable_ifc_unicode && screening.has_secret_leak {
            ConfidentialityTier::Secret
        } else if is_verified_ground {
            ConfidentialityTier::Internal
        } else {
            ConfidentialityTier::Public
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
            confidentiality,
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
