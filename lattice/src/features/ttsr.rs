use crate::error::Result;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// A dormant conditional rule occupying **0 baseline prompt tokens** until triggered mid-stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamRuleSpec {
    pub id: String,
    pub pattern: String,
    pub instruction: String,
    pub priority: u8,
}

/// Interrupt action produced when TTSR matches a dormant rule in a model output stream or tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrInterrupt {
    pub rule_id: String,
    pub matched_fragment: String,
    pub injected_instruction: String,
    pub should_rollback_and_retry: bool,
}

/// Time-Traveling Stream Rules (TTSR, inspired by Oh My Pi).
/// Rules cost 0 tokens at session start; regex monitors live output/tool streams and fires
/// an interrupt + one-time tail injection only when a rule is actually relevant.
/// Tracks fired rule IDs independently from pruned chat history (immune to OpenCode #31764).
#[derive(Debug, Default)]
pub struct TtsrEngine {
    rules: Vec<(StreamRuleSpec, Regex)>,
    fired_rules: HashSet<String>,
}

impl TtsrEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_rule(&mut self, spec: StreamRuleSpec) -> Result<()> {
        let compiled = Regex::new(&spec.pattern)?;
        self.rules.push((spec, compiled));
        self.rules.sort_by_key(|a| std::cmp::Reverse(a.0.priority));
        Ok(())
    }

    pub fn fired_rules(&self) -> &HashSet<String> {
        &self.fired_rules
    }

    pub fn total_rules(&self) -> usize {
        self.rules.len()
    }

    /// Scans incoming assistant stream chunk or tool arguments.
    /// Returns the highest-priority un-fired matching rule as a `TtsrInterrupt`.
    pub fn inspect_stream(&mut self, stream_text: &str) -> Option<TtsrInterrupt> {
        for (spec, re) in &self.rules {
            if self.fired_rules.contains(&spec.id) {
                continue;
            }
            if let Some(m) = re.find(stream_text) {
                self.fired_rules.insert(spec.id.clone());
                return Some(TtsrInterrupt {
                    rule_id: spec.id.clone(),
                    matched_fragment: m.as_str().to_string(),
                    injected_instruction: spec.instruction.clone(),
                    should_rollback_and_retry: true,
                });
            }
        }
        None
    }

    /// Resets fired state (e.g., on explicit session branch rewind).
    pub fn reset_fired(&mut self) {
        self.fired_rules.clear();
    }
}
