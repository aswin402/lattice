//! Real-Trace JSONL Replay & Live-Endpoint Evaluator (`lattice eval`).
//!
//! Feeds real recorded Anthropic/OpenAI/SWE-bench-style JSONL conversation transcripts
//! turn-by-turn through:
//! 1. **Raw Passthrough** (unmodified baseline wire tokens & invoice)
//! 2. **Headroom-Style Stateless Crush** (live-zone crushing without frozen-prefix alignment or SSA/LazySweep)
//! 3. **LATTICE (v0.0.10)** (4-frontier-lab synthesis: Engram conditional memory, CSA2/DSA/NSA/MSA2/HCA, Twilight Top-p, Markovian reset & Host Backstops, Skip-Obs BOCPD, 3-Tier Loop Guards, TITO & multimodal tiering)
//!    skeletonizer + JSON/Log/Diff/Tabular crushing + Closed-Block Ward Tree + SSA/PDG/Goldilocks/LazySweep)
//!
//! Also supports optional `--live-url <http://...>` probing against a live proxy or local LLM endpoint.

use crate::engine::LatticeEngine;
use crate::error::Result;
use crate::store::MerkleStore;
use crate::transform::{route_and_crush, CrushContext};
use crate::types::{
    AblationConfig, ModelSpec, ProviderPricing, ResourceKey, ToolEffect, TurnEvent,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::{Duration, Instant};

/// Normalized turn parsed from a real JSONL transcript.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayTurn {
    pub role: String,
    pub content: String,
    pub tool_name: Option<String>,
    pub file_path: Option<String>,
    pub is_error: bool,
    pub needles: Vec<String>,
}

/// Summary row for one evaluated strategy on a recorded JSONL trace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceEvalSummary {
    pub strategy: String,
    pub turns: usize,
    pub total_wire_tokens: usize,
    pub token_reduction_pct: f64,
    pub avg_kv_hit_pct: f64,
    pub needle_retention_pct: f64,
    pub cost_anthropic_usd: f64,
    pub cost_openai_usd: f64,
    pub cost_deepseek_usd: f64,
    pub crashes: usize,
    pub p95_latency_ms: f64,
}

/// Full output returned by `evaluate_trace_jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceEvalReport {
    pub trace_name: String,
    pub parsed_turns: usize,
    pub summaries: Vec<TraceEvalSummary>,
}

/// Loads a JSONL trace file from disk and evaluates all three strategies.
pub fn evaluate_trace_file(path: &Path, model: ModelSpec) -> Result<TraceEvalReport> {
    let raw = fs::read_to_string(path)?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("trace.jsonl")
        .to_string();
    evaluate_trace_jsonl(&name, &raw, model)
}

/// Evaluates an in-memory JSONL transcript string (supports both turn-per-line JSONL
/// and recorded OpenAI/Anthropic API request-log JSONL).
pub fn evaluate_trace_jsonl(
    trace_name: &str,
    jsonl: &str,
    model: ModelSpec,
) -> Result<TraceEvalReport> {
    let (system_prompt, turns) = parse_jsonl_trace(jsonl);
    let raw_sum = eval_raw_passthrough(&system_prompt, &turns, &model);
    let headroom_sum = eval_headroom_stateless(&system_prompt, &turns, &model, raw_sum.total_wire_tokens);
    let lattice_sum = eval_lattice_v003(&system_prompt, &turns, model, raw_sum.total_wire_tokens)?;

    Ok(TraceEvalReport {
        trace_name: trace_name.to_string(),
        parsed_turns: turns.len(),
        summaries: vec![raw_sum, headroom_sum, lattice_sum],
    })
}

/// Parses flexible JSONL formats:
/// - Turn-per-line: `{"role":"user"|"assistant"|"tool"|"system","content":"...","tool_name":...}`
/// - API request log: `{"system":"...","messages":[...]}` (extracts the final full trajectory).
pub fn parse_jsonl_trace(jsonl: &str) -> (String, Vec<ReplayTurn>) {
    let mut system_prompts: Vec<String> = Vec::new();
    let mut turns: Vec<ReplayTurn> = Vec::new();
    let mut last_api_snapshot: Option<(String, Vec<ReplayTurn>)> = None;

    for line in jsonl.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        // Case A: Full API request object `{"messages": [...]}`
        if let Some(msgs) = val.get("messages").and_then(Value::as_array) {
            let mut sys = val
                .get("system")
                .and_then(extract_text_from_value)
                .unwrap_or_default();
            let mut snap_turns = Vec::new();
            for m in msgs {
                let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
                let text = m
                    .get("content")
                    .and_then(extract_text_from_value)
                    .unwrap_or_default();
                if role == "system" || role == "developer" {
                    sys = text;
                } else {
                    snap_turns.push(ReplayTurn {
                        role: role.to_string(),
                        content: text,
                        tool_name: m.get("name").and_then(Value::as_str).map(ToString::to_string),
                        file_path: m.get("file_path").and_then(Value::as_str).map(ToString::to_string),
                        is_error: m.get("is_error").and_then(Value::as_bool).unwrap_or(false),
                        needles: extract_string_array(m.get("needles")),
                    });
                }
            }
            last_api_snapshot = Some((sys, snap_turns));
            continue;
        }

        // Case B: Turn-per-line transcript record
        let role = val
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .to_string();
        let content = val
            .get("content")
            .and_then(extract_text_from_value)
            .unwrap_or_default();
        if role == "system" || role == "developer" {
            system_prompts.push(content);
            continue;
        }
        turns.push(ReplayTurn {
            role,
            content,
            tool_name: val
                .get("tool_name")
                .or_else(|| val.get("name"))
                .and_then(Value::as_str)
                .map(ToString::to_string),
            file_path: val
                .get("file_path")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            is_error: val
                .get("is_error")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            needles: extract_string_array(val.get("needles")),
        });
    }

    if turns.is_empty() {
        if let Some((sys, snap)) = last_api_snapshot {
            let sys_final = if sys.is_empty() {
                "You are a universal coding agent.".to_string()
            } else {
                sys
            };
            return (sys_final, snap);
        }
    }

    let sys = system_prompts
        .last()
        .cloned()
        .unwrap_or_else(|| "You are a universal coding agent.".to_string());
    (sys, turns)
}

fn extract_text_from_value(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Array(arr) => {
            let parts: Vec<String> = arr
                .iter()
                .filter_map(|item| {
                    item.get("text")
                        .or_else(|| item.get("content"))
                        .and_then(extract_text_from_value)
                })
                .collect();
            Some(parts.join("\n"))
        }
        _ => None,
    }
}

fn extract_string_array(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn eval_raw_passthrough(
    system_prompt: &str,
    turns: &[ReplayTurn],
    model: &ModelSpec,
) -> TraceEvalSummary {
    let mut history: Vec<String> = vec![system_prompt.to_string()];
    let mut prev_hashes: Vec<String> = Vec::new();
    let mut total_toks = 0usize;
    let mut kv_hits = Vec::new();
    let mut needle_hits = 0usize;
    let mut needle_total = 0usize;
    let mut crashes = 0usize;
    let mut costs = [0.0_f64; 3];
    let pricings = [
        ProviderPricing::anthropic_sonnet(),
        ProviderPricing::openai_codex(),
        ProviderPricing::deepseek_v32(),
    ];

    let mut active_needles: Vec<String> = Vec::new();

    for turn in turns {
        if !turn.needles.is_empty() {
            active_needles.extend(turn.needles.iter().cloned());
        }
        history.push(turn.content.clone());
        let cur_hashes: Vec<String> = history
            .iter()
            .map(|m| MerkleStore::hash_bytes(m.as_bytes()).0)
            .collect();
        let kv = prefix_hit_ratio(&prev_hashes, &cur_hashes);
        prev_hashes = cur_hashes;

        let wire_toks: usize = history
            .iter()
            .map(|m| ((m.len() as f64) / 3.6).ceil() as usize + 6)
            .sum();
        if wire_toks > model.usable_window() {
            crashes += 1;
        }
        total_toks += wire_toks;
        kv_hits.push(kv);
        add_turn_costs(&mut costs, &pricings, wire_toks, kv);

        if !active_needles.is_empty() {
            needle_total += active_needles.len();
            needle_hits += active_needles
                .iter()
                .filter(|n| history.iter().any(|h| h.contains(n.as_str())))
                .count();
        }
    }

    build_summary(
        "RawPassthrough",
        turns.len(),
        total_toks,
        total_toks,
        &kv_hits,
        needle_hits,
        needle_total,
        costs,
        crashes,
        &[0.01],
    )
}

fn eval_headroom_stateless(
    system_prompt: &str,
    turns: &[ReplayTurn],
    model: &ModelSpec,
    raw_baseline_tokens: usize,
) -> TraceEvalSummary {
    let mut history: Vec<String> = vec![system_prompt.to_string()];
    let mut prev_hashes: Vec<String> = Vec::new();
    let mut total_toks = 0usize;
    let mut kv_hits = Vec::new();
    let mut needle_hits = 0usize;
    let mut needle_total = 0usize;
    let mut crashes = 0usize;
    let mut latencies = Vec::new();
    let mut costs = [0.0_f64; 3];
    let pricings = [
        ProviderPricing::anthropic_sonnet(),
        ProviderPricing::openai_codex(),
        ProviderPricing::deepseek_v32(),
    ];

    let mut query_terms: HashSet<String> = HashSet::new();
    let empty_syms = HashSet::new();
    let empty_frefs = HashMap::new();
    let mut active_needles: Vec<String> = Vec::new();

    for turn in turns {
        let t0 = Instant::now();
        if !turn.needles.is_empty() {
            active_needles.extend(turn.needles.iter().cloned());
        }
        if turn.role == "user" {
            query_terms = crate::transform::extract_query_terms(&turn.content);
        }
        let body = if turn.role == "tool" {
            let h = MerkleStore::hash_bytes(turn.content.as_bytes());
            let ctx = CrushContext {
                hash: &h,
                tool_name: turn.tool_name.as_deref().unwrap_or("tool"),
                query_terms: &query_terms,
                active_symbols: &empty_syms,
                forward_ref_keys: &empty_frefs,
                bytes_per_token: 3.6,
                target_tokens: (model.effective_window / 16).max(256),
                fidelity_multiplier: 1.0,
                is_direct_resource_read: false,
                density_rho: None,
            };
            route_and_crush(&turn.content, &ctx)
                .map(|r| r.body)
                .unwrap_or_else(|| turn.content.clone())
        } else {
            turn.content.clone()
        };
        history.push(body);

        let cur_hashes: Vec<String> = history
            .iter()
            .map(|m| MerkleStore::hash_bytes(m.as_bytes()).0)
            .collect();
        let kv = prefix_hit_ratio(&prev_hashes, &cur_hashes);
        prev_hashes = cur_hashes;

        let wire_toks: usize = history
            .iter()
            .map(|m| ((m.len() as f64) / 3.6).ceil() as usize + 6)
            .sum();
        if wire_toks > model.usable_window() {
            crashes += 1;
        }
        total_toks += wire_toks;
        kv_hits.push(kv);
        add_turn_costs(&mut costs, &pricings, wire_toks, kv);

        if !active_needles.is_empty() {
            needle_total += active_needles.len();
            needle_hits += active_needles
                .iter()
                .filter(|n| history.iter().any(|h| h.contains(n.as_str())))
                .count();
        }
        latencies.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    build_summary(
        "HeadroomLiveCrush",
        turns.len(),
        total_toks,
        raw_baseline_tokens,
        &kv_hits,
        needle_hits,
        needle_total,
        costs,
        crashes,
        &latencies,
    )
}

fn eval_lattice_v003(
    system_prompt: &str,
    turns: &[ReplayTurn],
    model: ModelSpec,
    raw_baseline_tokens: usize,
) -> Result<TraceEvalSummary> {
    let mut engine = LatticeEngine::new(system_prompt, model.clone(), AblationConfig::default())?;
    let mut total_toks = 0usize;
    let mut kv_hits = Vec::new();
    let mut needle_hits = 0usize;
    let mut needle_total = 0usize;
    let mut crashes = 0usize;
    let mut latencies = Vec::new();
    let mut costs = [0.0_f64; 3];
    let pricings = [
        ProviderPricing::anthropic_sonnet(),
        ProviderPricing::openai_codex(),
        ProviderPricing::deepseek_v32(),
    ];

    let mut active_needles: Vec<String> = Vec::new();

    for (idx, turn) in turns.iter().enumerate() {
        let t0 = Instant::now();
        if !turn.needles.is_empty() {
            active_needles.extend(turn.needles.iter().cloned());
        }

        let event = match turn.role.as_str() {
            "user" => TurnEvent::UserMessage {
                text: turn.content.clone(),
                constraints: Vec::new(),
                pin: idx == 0,
            },
            "assistant" => TurnEvent::AssistantMessage {
                text: turn.content.clone(),
                reasoning: None,
                is_hypothesis: false,
            },
            _ => {
                let h = MerkleStore::hash_bytes(turn.content.as_bytes());
                let effects = if let Some(fp) = &turn.file_path {
                    vec![ToolEffect::Read {
                        key: ResourceKey::file(fp.clone()),
                        content_hash: h,
                    }]
                } else if turn.is_error {
                    vec![ToolEffect::ErrorSignal {
                        signature: turn
                            .content
                            .lines()
                            .find(|l| crate::transform::is_diagnostic_text(l))
                            .unwrap_or("runtime_error")
                            .chars()
                            .take(80)
                            .collect(),
                        target: None,
                    }]
                } else {
                    vec![ToolEffect::NoOp]
                };
                TurnEvent::ToolExecution {
                    call_id: format!("trace_call_{idx}"),
                    tool_name: turn
                        .tool_name
                        .clone()
                        .unwrap_or_else(|| "tool_result".to_string()),
                    args_json: json!({
                        "turn": idx,
                        "path": turn.file_path
                    }),
                    raw_output: turn.content.clone(),
                    effects,
                    is_error: turn.is_error,
                    error_signature: if turn.is_error {
                        Some("trace_error".to_string())
                    } else {
                        None
                    },
                    reasoning: None,
                }
            }
        };

        if engine.ingest(event).is_err() {
            crashes += 1;
            continue;
        }
        let Ok(prompt) = engine.materialize_prompt() else {
            crashes += 1;
            continue;
        };

        let wire_toks = prompt.total_tokens_est;
        if wire_toks > engine.model().usable_window() {
            crashes += 1;
        }
        total_toks += wire_toks;
        kv_hits.push(prompt.simulated_kv_hit_ratio);
        add_turn_costs(&mut costs, &pricings, wire_toks, prompt.simulated_kv_hit_ratio);

        if !active_needles.is_empty() {
            needle_total += active_needles.len();
            needle_hits += active_needles
                .iter()
                .filter(|n| {
                    prompt
                        .messages
                        .iter()
                        .any(|m| m.content.contains(n.as_str()))
                })
                .count();
        }
        latencies.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    Ok(build_summary(
        "LATTICE(v0.0.10)",
        turns.len(),
        total_toks,
        raw_baseline_tokens,
        &kv_hits,
        needle_hits,
        needle_total,
        costs,
        crashes,
        &latencies,
    ))
}

fn prefix_hit_ratio(prev: &[String], curr: &[String]) -> f64 {
    if prev.is_empty() || curr.is_empty() {
        return 0.0;
    }
    let mut matched = 0usize;
    for (a, b) in prev.iter().zip(curr.iter()) {
        if a == b {
            matched += 1;
        } else {
            break;
        }
    }
    matched as f64 / curr.len() as f64
}

fn add_turn_costs(costs: &mut [f64; 3], pricings: &[ProviderPricing; 3], wire_toks: usize, kv: f64) {
    let shared = ((wire_toks as f64) * kv).round() as usize;
    let uncached = wire_toks.saturating_sub(shared);
    for i in 0..3 {
        costs[i] +=
            (shared as f64) * pricings[i].c_cache() + (uncached as f64) * pricings[i].c_write();
    }
}

#[allow(clippy::too_many_arguments)]
fn build_summary(
    strategy: &str,
    turns: usize,
    total_toks: usize,
    raw_baseline: usize,
    kv_hits: &[f64],
    needle_hits: usize,
    needle_total: usize,
    costs: [f64; 3],
    crashes: usize,
    latencies: &[f64],
) -> TraceEvalSummary {
    let reduction = if raw_baseline > 0 {
        (1.0 - (total_toks as f64 / raw_baseline as f64)) * 100.0
    } else {
        0.0
    };
    let avg_kv = if kv_hits.is_empty() {
        0.0
    } else {
        kv_hits.iter().sum::<f64>() / kv_hits.len() as f64 * 100.0
    };
    let needle_pct = if needle_total == 0 {
        100.0
    } else {
        (needle_hits as f64 / needle_total as f64) * 100.0
    };
    let mut sorted_lat = latencies.to_vec();
    sorted_lat.sort_by(|a, b| a.total_cmp(b));
    let p95 = if sorted_lat.is_empty() {
        0.0
    } else {
        sorted_lat[(sorted_lat.len() * 95 / 100).min(sorted_lat.len() - 1)]
    };

    TraceEvalSummary {
        strategy: strategy.to_string(),
        turns,
        total_wire_tokens: total_toks,
        token_reduction_pct: reduction,
        avg_kv_hit_pct: avg_kv,
        needle_retention_pct: needle_pct,
        cost_anthropic_usd: costs[0],
        cost_openai_usd: costs[1],
        cost_deepseek_usd: costs[2],
        crashes,
        p95_latency_ms: p95,
    }
}

/// Formats a clean ASCII comparison table for `lattice eval`.
pub fn format_trace_eval_report(report: &TraceEvalReport) -> String {
    let mut out = format!(
        "=== LATTICE Real-Trace Replay Evaluation: {} ({} turns) ===\n",
        report.trace_name, report.parsed_turns
    );
    out.push_str(&format!(
        "{:<20} {:>10} {:>8} {:>7} {:>8} {:>9} {:>9} {:>9} {:>7} {:>7}\n",
        "Strategy",
        "WireToks",
        "Saved%",
        "KVHit%",
        "Needle%",
        "Anthr($)",
        "OpenAI($)",
        "DeepSk($)",
        "p95ms",
        "Crash"
    ));
    out.push_str(&"-".repeat(104));
    out.push('\n');
    for s in &report.summaries {
        out.push_str(&format!(
            "{:<20} {:>10} {:>7.1}% {:>6.1}% {:>7.1}% {:>9.4} {:>9.4} {:>9.4} {:>7.2} {:>7}\n",
            s.strategy,
            s.total_wire_tokens,
            s.token_reduction_pct,
            s.avg_kv_hit_pct,
            s.needle_retention_pct,
            s.cost_anthropic_usd,
            s.cost_openai_usd,
            s.cost_deepseek_usd,
            s.p95_latency_ms,
            s.crashes
        ));
    }
    out
}

/// Generates a realistic SWE-bench-style polyglot JSONL sample trace (Python FastAPI + JSON
/// telemetry + CI logs + unified diff with lockfile noise) so `just eval` runs offline out of the box.
pub fn built_in_sample_trace_jsonl() -> String {
    let mut rows = Vec::new();
    for i in 0..140 {
        let (status, latency, err) = if i == 97 {
            (503, 4920, Some("upstream_pool_exhausted: shard_07"))
        } else {
            (200, 14 + (i % 6), None)
        };
        rows.push(json!({
            "req_id": format!("req_{i:04}"),
            "service": "checkout-api",
            "status": status,
            "latency_ms": latency,
            "error": err,
            "region": "us-east-1"
        }));
    }
    let json_payload = serde_json::to_string(&rows).unwrap_or_default();

    let mut py_src = String::from(
        "from fastapi import APIRouter, HTTPException\nfrom services.ledger import commit_ledger_entry\n\nrouter = APIRouter()\n\n",
    );
    for idx in 0..10 {
        py_src.push_str(&format!(
            "def helper_transform_{idx}(payload: dict) -> dict:\n    \"\"\"Transforms auxiliary metric batch {idx}.\"\"\"\n    acc = payload.get('count', 0)\n    step1 = acc + {idx}\n    step2 = step1 * 2\n    step3 = step2 - {idx}\n    return {{'id': {idx}, 'val': step3}}\n\n"
        ));
    }
    py_src.push_str(
        "@router.post('/checkout')\nasync def process_checkout_shard(order_id: str, shard: str) -> dict:\n    \"\"\"Handles checkout commit with shard_07 circuit breaker.\"\"\"\n    if shard == 'shard_07':\n        raise HTTPException(status_code=503, detail='upstream_pool_exhausted: shard_07')\n    return await commit_ledger_entry(order_id, shard)\n",
    );

    let mut ci_log = String::new();
    for i in 0..160 {
        ci_log.push_str(&format!(
            "2026-12-18T12:00:{:02}Z INFO worker={} health_check ok latency=12ms\n",
            i % 60,
            i % 8
        ));
    }
    ci_log.push_str("2026-12-18T12:03:11Z ERROR pytest::test_checkout_shard AssertionError: expected 200 got 503 (upstream_pool_exhausted: shard_07)\n");

    let mut diff_txt = String::from(
        "diff --git a/Cargo.lock b/Cargo.lock\n--- a/Cargo.lock\n+++ b/Cargo.lock\n@@ -1,60 +1,60 @@\n",
    );
    for i in 0..60 {
        diff_txt.push_str(&format!("-checksum = \"oldhash{i:04}\"\n+checksum = \"newhash{i:04}\"\n"));
    }
    diff_txt.push_str("diff --git a/services/checkout.py b/services/checkout.py\n--- a/services/checkout.py\n+++ b/services/checkout.py\n@@ -42,4 +42,6 @@\n-    pool_limit = 8\n+    pool_limit = 64\n+    retry_backoff_ms = 50\n");

    let events = vec![
        json!({
            "role": "system",
            "content": "You are a backend reliability engineer. RequestTime: 2026-12-18T19:00:00Z Session: 123e4567-e89b-12d3-a456-426614174000"
        }),
        json!({
            "role": "user",
            "content": "Diagnose the 503 checkout failures on shard_07 and check pool_limit in services/checkout.py."
        }),
        json!({
            "role": "tool",
            "tool_name": "query_telemetry_api",
            "content": json_payload,
            "needles": ["upstream_pool_exhausted: shard_07", "4920"]
        }),
        json!({
            "role": "assistant",
            "content": "Telemetry shows req_0097 hit 503 (4920ms) on shard_07. Reading services/checkout.py next."
        }),
        json!({
            "role": "tool",
            "tool_name": "read_file",
            "file_path": "services/checkout.py",
            "content": py_src,
            "needles": ["process_checkout_shard"]
        }),
        json!({
            "role": "tool",
            "tool_name": "run_pytest",
            "is_error": true,
            "content": ci_log,
            "needles": ["test_checkout_shard"]
        }),
        json!({
            "role": "tool",
            "tool_name": "git_diff",
            "content": diff_txt,
            "needles": ["pool_limit = 64"]
        }),
        json!({
            "role": "assistant",
            "content": "Raising pool_limit to 64 with retry_backoff_ms=50 fixes shard_07 exhaustion."
        }),
    ];

    events
        .into_iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Optional live-endpoint HTTP probe (`lattice eval --live-url http://127.0.0.1:8787/v1/chat/completions`).
pub fn probe_live_http_endpoint(
    live_url: &str,
    model_name: &str,
    jsonl: &str,
) -> Result<Value> {
    let Some(rest) = live_url.strip_prefix("http://") else {
        return Err(crate::error::LatticeError::ProtocolViolation(
            "live probe currently requires an http:// endpoint (e.g., local lattice proxy or Ollama/vLLM)"
                .to_string(),
        ));
    };
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/v1/chat/completions"),
    };
    let (system_prompt, turns) = parse_jsonl_trace(jsonl);
    let mut messages = vec![json!({"role": "system", "content": system_prompt})];
    for t in &turns {
        messages.push(json!({
            "role": if t.role == "tool" { "tool" } else if t.role == "assistant" { "assistant" } else { "user" },
            "content": t.content
        }));
    }
    let payload = json!({
        "model": model_name,
        "messages": messages,
        "max_tokens": 64
    })
    .to_string();

    let t0 = Instant::now();
    let mut stream = TcpStream::connect(host_port)?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status = String::new();
    let _ = reader.read_line(&mut status);
    let mut content_len = None;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().ok();
            }
        }
    }
    let mut body = Vec::new();
    if let Some(cl) = content_len {
        body.resize(cl, 0);
        reader.read_exact(&mut body)?;
    } else {
        reader.read_to_end(&mut body)?;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let resp_json: Value = serde_json::from_slice(&body).unwrap_or_else(|_| {
        json!({"raw_body": String::from_utf8_lossy(&body).to_string()})
    });

    Ok(json!({
        "endpoint": live_url,
        "status": status.trim(),
        "latency_ms": elapsed_ms,
        "sent_bytes": payload.len(),
        "usage": resp_json.get("usage").cloned().unwrap_or(Value::Null)
    }))
}
