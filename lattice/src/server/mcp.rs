//! Drop-in Model Context Protocol (MCP) JSON-RPC 2.0 Stdio Server (`lattice mcp`).
//!
//! Connects any MCP-compatible AI coding harness (Claude Code, Codex, Cursor, OpenCode,
//! Hermes, Crush, Windsurf) directly to LATTICE's lossless Merkle store, live-zone structural
//! compressors, SQLite FTS5 cold search, progressive BM25 tool catalog, DOX `ContractLattice`,
//! and Personalized PageRank Repo Map.

use crate::cache::{PureLruPool, PureLruStats};
use crate::compiler::{GlossaryLink, GlossaryLinkKind};
use crate::engine::LatticeEngine;
use crate::error::Result;
use crate::features::{
    HarnessToolCall, HarnessToolOutput, SubagentAccessMode, SubagentHandoff,
};
use crate::store::CatalogEntry;
use crate::types::{AblationConfig, ArtifactHash, ModelSpec, NodeId, ResourceKey};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Stateful MCP JSON-RPC 2.0 server wrapping a default `LatticeEngine` plus
/// bounded exact-LRU (`PureLruPool`) isolated multi-tenant namespace engines (`namespace` tool argument).
pub struct McpServer {
    engine: LatticeEngine,
    namespaces: PureLruPool<String, LatticeEngine>,
    state_dir: Option<PathBuf>,
    model: ModelSpec,
    initialized: bool,
    requests_handled: u64,
}

impl McpServer {
    /// Creates an in-memory MCP server instance (default bounded `PureLruPool` capacity = 256 namespaces).
    pub fn in_memory(model: ModelSpec) -> Result<Self> {
        let engine = LatticeEngine::new(
            "LATTICE MCP Context Server",
            model.clone(),
            AblationConfig::default(),
        )?;
        Ok(Self {
            engine,
            namespaces: PureLruPool::new(256),
            state_dir: None,
            model,
            initialized: false,
            requests_handled: 0,
        })
    }

    /// Creates a crash-safe disk-backed MCP server instance storing Merkle objects,
    /// DAG WAL, and SQLite FTS5 index inside `state_dir`.
    pub fn open_persistent(state_dir: impl AsRef<Path>, model: ModelSpec) -> Result<Self> {
        let dir_buf = state_dir.as_ref().to_path_buf();
        let engine = LatticeEngine::open_persistent(
            &dir_buf,
            "LATTICE MCP Context Server",
            model.clone(),
            AblationConfig::default(),
        )?;
        Ok(Self {
            engine,
            namespaces: PureLruPool::new(256),
            state_dir: Some(dir_buf),
            model,
            initialized: false,
            requests_handled: 0,
        })
    }

    /// v0.0.11 (MiniMax `PureLRU` multi-tenant pool): Configures maximum non-default namespaces
    /// held hot in RAM before exact-LRU eviction transparently persists idle tenant state to disk.
    pub fn with_max_namespaces(mut self, max_namespaces: usize) -> Self {
        let cap = max_namespaces.max(1);
        let mut new_pool = PureLruPool::new(cap);
        for key in self.namespaces.keys_mru_to_lru().into_iter().rev() {
            if let Some(eng) = self.namespaces.remove(&key) {
                if let Some((_ev_k, ev_eng)) = new_pool.insert(key, eng) {
                    let _ = ev_eng.persist_epistemic_state();
                }
            }
        }
        self.namespaces = new_pool;
        self
    }

    pub fn engine(&self) -> &LatticeEngine {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut LatticeEngine {
        &mut self.engine
    }

    pub fn namespace_count(&self) -> usize {
        1 + self.namespaces.len()
    }

    pub fn namespace_pool_stats(&self) -> PureLruStats {
        self.namespaces.stats()
    }

    fn engine_for_args_mut(
        &mut self,
        args: &Value,
    ) -> std::result::Result<&mut LatticeEngine, String> {
        let raw_ns = args
            .get("namespace")
            .and_then(Value::as_str)
            .unwrap_or("default");
        let ns = sanitize_namespace(raw_ns);
        if ns == "default" {
            return Ok(&mut self.engine);
        }
        if !self.namespaces.contains_key(&ns) {
            let eng = match &self.state_dir {
                Some(base) => LatticeEngine::open_persistent(
                    base.join(format!("ns_{ns}")),
                    format!("LATTICE MCP Context Server [{ns}]"),
                    self.model.clone(),
                    AblationConfig::default(),
                ),
                None => LatticeEngine::new(
                    format!("LATTICE MCP Context Server [{ns}]"),
                    self.model.clone(),
                    AblationConfig::default(),
                ),
            }
            .map_err(|e| format!("failed to initialize namespace '{ns}': {e}"))?;
            if let Some((_evicted_ns, evicted_eng)) = self.namespaces.insert(ns.clone(), eng) {
                let _ = evicted_eng.persist_epistemic_state();
            }
        }
        self.namespaces
            .get_mut(&ns)
            .ok_or_else(|| format!("namespace '{ns}' unavailable"))
    }

    pub fn requests_handled(&self) -> u64 {
        self.requests_handled
    }

    /// Runs the blocking stdio JSON-RPC 2.0 loop until EOF.
    pub fn run_stdio(&mut self) -> Result<()> {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut out = stdout.lock();

        for line_res in stdin.lock().lines() {
            let line = match line_res {
                Ok(l) => l,
                Err(_) => break,
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(reply) = self.handle_line(trimmed) {
                if writeln!(out, "{reply}").is_err() || out.flush().is_err() {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Processes a single newline-delimited JSON-RPC 2.0 message.
    /// Returns `None` for notifications (requests without `"id"`).
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(err) => {
                return Some(
                    json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": {
                            "code": -32700,
                            "message": format!("Parse error: {err}")
                        }
                    })
                    .to_string(),
                );
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // JSON-RPC 2.0 notifications carry no `id` and MUST NOT emit a response.
        if id.is_none() {
            if method == "notifications/initialized" {
                self.initialized = true;
            }
            return None;
        }
        let req_id = id.unwrap_or(Value::Null);
        self.requests_handled += 1;

        let response = match method {
            "initialize" => {
                self.initialized = true;
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {
                            "tools": { "listChanged": false }
                        },
                        "serverInfo": {
                            "name": "lattice",
                            "version": env!("CARGO_PKG_VERSION")
                        }
                    }
                })
            }
            "ping" => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {}
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": tool_definitions()
                }
            }),
            "tools/call" => {
                let name = params
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                match self.dispatch_tool(name, &args) {
                    Ok(payload) => {
                        let text = serde_json::to_string_pretty(&payload)
                            .unwrap_or_else(|_| payload.to_string());
                        json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{ "type": "text", "text": text }],
                                "structuredContent": payload,
                                "isError": false
                            }
                        })
                    }
                    Err(msg) => json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{ "type": "text", "text": msg }],
                            "isError": true
                        }
                    }),
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": format!("Method not found: {method}")
                }
            }),
        };

        Some(response.to_string())
    }

    fn dispatch_tool(&mut self, name: &str, args: &Value) -> std::result::Result<Value, String> {
        if name == "lattice_inspect_storage_and_prefetch" {
            let pool_stats = self.namespaces.stats();
            let engine = self.engine_for_args_mut(args)?;
            let out = engine
                .execute_tool(HarnessToolCall::InspectStorageAndPrefetch)
                .map_err(|e| format!("inspect_storage_and_prefetch failed: {e}"))?;
            return match out {
                HarnessToolOutput::StorageAndPrefetch(rep) => {
                    let mut val = serde_json::to_value(&rep)
                        .map_err(|e| format!("serialization error: {e}"))?;
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "namespace_pool".to_string(),
                            serde_json::to_value(pool_stats).unwrap_or_else(|_| json!({})),
                        );
                    }
                    Ok(val)
                }
                _ => Err("unexpected tool output variant".to_string()),
            };
        }
        let engine = self.engine_for_args_mut(args)?;
        match name {
            "lattice_compress" => {
                let tool_name = args
                    .get("tool_name")
                    .and_then(Value::as_str)
                    .unwrap_or("tool_output");
                let raw_output = args
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'content'".to_string())?;
                let query_hint = args.get("query_hint").and_then(Value::as_str);
                let is_direct_read = args
                    .get("is_direct_resource_read")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);

                let report = engine
                    .compress_payload(tool_name, raw_output, query_hint, is_direct_read)
                    .map_err(|e| format!("compression failed: {e}"))?;

                let mut resp = serde_json::to_value(&report)
                    .map_err(|e| format!("serialization error: {e}"))?;

                // Optional Zone-0 system prompt volatile stabilization in the same call.
                if let Some(sys_prompt) = args.get("system_prompt").and_then(Value::as_str) {
                    let stab = engine
                        .prefix_aligner_mut()
                        .stabilize_zone0(sys_prompt, true);
                    if let Some(obj) = resp.as_object_mut() {
                        obj.insert(
                            "stabilized_system_prompt".to_string(),
                            json!(stab.stabilized_text),
                        );
                        obj.insert(
                            "hoisted_volatile_bindings".to_string(),
                            json!(stab.hoisted_bindings),
                        );
                    }
                }
                Ok(resp)
            }

            "lattice_fetch_artifact" => {
                let hash_str = args
                    .get("hash")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'hash'".to_string())?;
                let start_line = args
                    .get("start_line")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize);
                let end_line = args
                    .get("end_line")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize);

                let out = engine
                    .execute_tool(HarnessToolCall::FetchArtifact {
                        hash: ArtifactHash(hash_str.to_string()),
                        start_line,
                        end_line,
                    })
                    .map_err(|e| format!("fetch_artifact failed: {e}"))?;

                match out {
                    HarnessToolOutput::ArtifactContent { hash, content } => Ok(json!({
                        "hash": hash.0,
                        "content": content,
                        "bytes": content.len()
                    })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_search_session" => {
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'query'".to_string())?;
                let limit = args
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(5)
                    .clamp(1, 50) as usize;

                let out = engine
                    .execute_tool(HarnessToolCall::SearchSession {
                        query: query.to_string(),
                        limit,
                    })
                    .map_err(|e| format!("search_session failed: {e}"))?;

                match out {
                    HarnessToolOutput::SessionHits(hits) => Ok(json!({ "hits": hits })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_discover_tools" => {
                if let Some(entries) = args.get("register").and_then(Value::as_array) {
                    for entry_val in entries {
                        let entry: CatalogEntry = serde_json::from_value(entry_val.clone())
                            .map_err(|e| format!("invalid catalog entry: {e}"))?;
                        engine
                            .register_catalog_entry(&entry)
                            .map_err(|e| format!("register catalog entry failed: {e}"))?;
                    }
                }
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let category = args
                    .get("category")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let limit = args
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(5)
                    .clamp(1, 32) as usize;
                let auto_activate = args
                    .get("auto_activate")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);

                let out = engine
                    .execute_tool(HarnessToolCall::DiscoverTools {
                        query: query.to_string(),
                        category,
                        limit,
                        auto_activate,
                    })
                    .map_err(|e| format!("discover_tools failed: {e}"))?;

                match out {
                    HarnessToolOutput::DiscoveredCatalog(items) => Ok(json!({ "tools": items })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_register_contract" => {
                let scope_path = args
                    .get("scope_path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'scope_path'".to_string())?;
                let markdown = args
                    .get("markdown")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'markdown'".to_string())?;

                let out = engine
                    .execute_tool(HarnessToolCall::RegisterContract {
                        scope_path: scope_path.to_string(),
                        markdown: markdown.to_string(),
                    })
                    .map_err(|e| format!("register_contract failed: {e}"))?;

                match out {
                    HarnessToolOutput::Ack(msg) => Ok(json!({ "status": "ok", "message": msg })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_inspect_dox" => {
                let out = engine
                    .execute_tool(HarnessToolCall::InspectDoxContracts)
                    .map_err(|e| format!("inspect_dox failed: {e}"))?;
                match out {
                    HarnessToolOutput::Ack(summary) => Ok(json!({
                        "summary": summary,
                        "active_scopes": engine.contract_lattice().active_scope_count(),
                        "dirty_contracts": engine.contract_lattice().dirty_contracts()
                    })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_repo_map" => {
                let files_obj = args
                    .get("files")
                    .and_then(Value::as_object)
                    .ok_or_else(|| "missing required object parameter 'files'".to_string())?;
                let mut files: BTreeMap<String, String> = BTreeMap::new();
                for (path, val) in files_obj {
                    if let Some(src) = val.as_str() {
                        files.insert(path.clone(), src.to_string());
                    }
                }
                let active_files: HashSet<String> = args
                    .get("active_files")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let active_symbols: HashSet<String> = args
                    .get("active_symbols")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let token_budget = args
                    .get("token_budget")
                    .and_then(Value::as_u64)
                    .unwrap_or(512)
                    .clamp(32, 16_384) as usize;

                let out = engine
                    .execute_tool(HarnessToolCall::GenerateRepoMap {
                        files,
                        active_files,
                        active_symbols,
                        token_budget,
                    })
                    .map_err(|e| format!("repo_map failed: {e}"))?;

                match out {
                    HarnessToolOutput::RepoMap(map) => Ok(json!({ "repo_map": map })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_inspect_state" => {
                let snap = engine.diagnostics();
                serde_json::to_value(&snap).map_err(|e| format!("serialization error: {e}"))
            }

            "lattice_record_decision" => {
                let scenario = args
                    .get("scenario")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'scenario'".to_string())?;
                let choice = args
                    .get("choice")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'choice'".to_string())?;
                let rationale = args
                    .get("rationale")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let premises: BTreeSet<NodeId> = args
                    .get("premises")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_u64)
                            .map(NodeId)
                            .collect()
                    })
                    .unwrap_or_default();
                let confidence = args.get("confidence").and_then(Value::as_f64);

                let out = engine
                    .execute_tool(HarnessToolCall::RecordDecision {
                        scenario: scenario.to_string(),
                        choice: choice.to_string(),
                        rationale: rationale.to_string(),
                        premises,
                        confidence,
                    })
                    .map_err(|e| format!("record_decision failed: {e}"))?;

                match out {
                    HarnessToolOutput::DecisionRecorded(rec) => {
                        serde_json::to_value(&rec).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_find_precedents" => {
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'query'".to_string())?;
                let limit = args
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(5)
                    .clamp(1, 32) as usize;

                let out = engine
                    .execute_tool(HarnessToolCall::FindPrecedents {
                        query: query.to_string(),
                        limit,
                    })
                    .map_err(|e| format!("find_precedents failed: {e}"))?;

                match out {
                    HarnessToolOutput::Precedents(items) => {
                        Ok(json!({ "precedents": items }))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_forget_semantic" => {
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'query'".to_string())?;
                let reason = args
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("mcp_semantic_erasure");
                let dry_run = args
                    .get("dry_run")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);

                let out = engine
                    .execute_tool(HarnessToolCall::ForgetSemantic {
                        query: query.to_string(),
                        reason: reason.to_string(),
                        dry_run,
                    })
                    .map_err(|e| format!("forget_semantic failed: {e}"))?;

                match out {
                    HarnessToolOutput::ErasureReceipt(receipt) => serde_json::to_value(&receipt)
                        .map_err(|e| format!("serialization error: {e}")),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_inspect_profile" => {
                let out = engine
                    .execute_tool(HarnessToolCall::InspectProfile)
                    .map_err(|e| format!("inspect_profile failed: {e}"))?;

                match out {
                    HarnessToolOutput::ProfileSnapshot(snap) => {
                        serde_json::to_value(&snap).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_query_bitemporal" => {
                let valid_at = args
                    .get("valid_at")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "missing required integer parameter 'valid_at'".to_string())?;
                let known_at = args
                    .get("known_at")
                    .and_then(Value::as_u64)
                    .unwrap_or(valid_at);
                let include_conflicts = args
                    .get("include_conflicts")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);

                let out = engine
                    .execute_tool(HarnessToolCall::QueryBitemporal { valid_at, known_at })
                    .map_err(|e| format!("query_bitemporal failed: {e}"))?;

                match out {
                    HarnessToolOutput::BitemporalSlice(nodes) => {
                        let conflicts: Vec<Value> = if include_conflicts {
                            engine
                                .bitemporal()
                                .all_temporal_conflicts()
                                .into_iter()
                                .map(|(rk, a, b, rel)| {
                                    json!({
                                        "resource": rk.to_string(),
                                        "node_a": a.0,
                                        "node_b": b.0,
                                        "allen_relation": format!("{rel:?}")
                                    })
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };
                        Ok(json!({
                            "valid_at": valid_at,
                            "known_at": known_at,
                            "node_ids": nodes.into_iter().map(|n| n.0).collect::<Vec<_>>(),
                            "temporal_conflicts": conflicts
                        }))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_register_glossary_links" => {
                let raw_links = args
                    .get("links")
                    .and_then(Value::as_array)
                    .ok_or_else(|| "missing required array parameter 'links'".to_string())?;
                let mut links = Vec::with_capacity(raw_links.len());
                for item in raw_links {
                    let source = item
                        .get("source")
                        .and_then(Value::as_str)
                        .ok_or_else(|| "each link requires string 'source'".to_string())?;
                    let target = item
                        .get("target")
                        .and_then(Value::as_str)
                        .ok_or_else(|| "each link requires string 'target'".to_string())?;
                    let kind = match item
                        .get("kind")
                        .and_then(Value::as_str)
                        .unwrap_or("synonym_of")
                        .to_ascii_lowercase()
                        .as_str()
                    {
                        "defines" => GlossaryLinkKind::Defines,
                        "related_to" | "related" => GlossaryLinkKind::RelatedTo,
                        _ => GlossaryLinkKind::SynonymOf,
                    };
                    links.push(GlossaryLink {
                        source: source.to_string(),
                        target: target.to_string(),
                        kind,
                    });
                }
                let out = engine
                    .execute_tool(HarnessToolCall::RegisterGlossaryLinks { links })
                    .map_err(|e| format!("register_glossary_links failed: {e}"))?;
                match out {
                    HarnessToolOutput::Ack(msg) => Ok(json!({
                        "status": "ok",
                        "message": msg,
                        "total_glossary_links": engine.glossary().len()
                    })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_validate_okf_bundle" => {
                let bundle_dir = args
                    .get("bundle_dir")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'bundle_dir'".to_string())?;
                let at_date = args
                    .get("at_date")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let out = engine
                    .execute_tool(HarnessToolCall::ValidateOkfBundle {
                        bundle_dir: bundle_dir.to_string(),
                        at_date,
                    })
                    .map_err(|e| format!("validate_okf_bundle failed: {e}"))?;
                match out {
                    HarnessToolOutput::OkfValidationReport(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_ingest_okf_bundle" => {
                let bundle_dir = args
                    .get("bundle_dir")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'bundle_dir'".to_string())?;
                let at_date = args
                    .get("at_date")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let out = engine
                    .execute_tool(HarnessToolCall::IngestOkfBundle {
                        bundle_dir: bundle_dir.to_string(),
                        at_date,
                    })
                    .map_err(|e| format!("ingest_okf_bundle failed: {e}"))?;
                match out {
                    HarnessToolOutput::OkfIngestReport(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_export_okf_bundle" => {
                let output_dir = args
                    .get("output_dir")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'output_dir'".to_string())?;
                let out = engine
                    .execute_tool(HarnessToolCall::ExportOkfBundle {
                        output_dir: output_dir.to_string(),
                    })
                    .map_err(|e| format!("export_okf_bundle failed: {e}"))?;
                match out {
                    HarnessToolOutput::OkfExportReport(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            // Previously SDK-only tools now exposed at 100% MCP parity:
            "lattice_pin_invariant" => {
                let node_id = args
                    .get("node_id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "missing required integer parameter 'node_id'".to_string())?;
                let out = engine
                    .execute_tool(HarnessToolCall::PinInvariant {
                        node_id: NodeId(node_id),
                    })
                    .map_err(|e| format!("pin_invariant failed: {e}"))?;
                match out {
                    HarnessToolOutput::Ack(msg) => Ok(json!({ "status": "ok", "message": msg })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_unpin_invariant" => {
                let node_id = args
                    .get("node_id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "missing required integer parameter 'node_id'".to_string())?;
                let out = engine
                    .execute_tool(HarnessToolCall::UnpinInvariant {
                        node_id: NodeId(node_id),
                    })
                    .map_err(|e| format!("unpin_invariant failed: {e}"))?;
                match out {
                    HarnessToolOutput::Ack(msg) => Ok(json!({ "status": "ok", "message": msg })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_branch_context" => {
                let branch_name = args
                    .get("branch_name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'branch_name'".to_string())?;
                let from_node = args.get("from_node").and_then(Value::as_u64).map(NodeId);
                let out = engine
                    .execute_tool(HarnessToolCall::BranchContext {
                        branch_name: branch_name.to_string(),
                        from_node,
                    })
                    .map_err(|e| format!("branch_context failed: {e}"))?;
                match out {
                    HarnessToolOutput::Ack(msg) => Ok(json!({ "status": "ok", "message": msg })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_switch_branch" => {
                let branch_name = args
                    .get("branch_name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'branch_name'".to_string())?;
                let out = engine
                    .execute_tool(HarnessToolCall::SwitchBranch {
                        branch_name: branch_name.to_string(),
                    })
                    .map_err(|e| format!("switch_branch failed: {e}"))?;
                match out {
                    HarnessToolOutput::Ack(msg) => Ok(json!({ "status": "ok", "message": msg })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_rewind_context" => {
                let target_node = args
                    .get("target_node")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "missing required integer parameter 'target_node'".to_string())?;
                let out = engine
                    .execute_tool(HarnessToolCall::RewindContext {
                        target_node: NodeId(target_node),
                    })
                    .map_err(|e| format!("rewind_context failed: {e}"))?;
                match out {
                    HarnessToolOutput::Ack(msg) => Ok(json!({ "status": "ok", "message": msg })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_spawn_subagent" => {
                let agent_id = args
                    .get("agent_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'agent_id'".to_string())?;
                let goal = args
                    .get("goal")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'goal'".to_string())?;
                let parent_depth = args
                    .get("parent_depth")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    .min(16) as u8;
                let access_mode = match args
                    .get("access_mode")
                    .and_then(Value::as_str)
                    .unwrap_or("read_only")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "exclusive_writer" | "read_write" | "readwrite" => {
                        SubagentAccessMode::ExclusiveWriter
                    }
                    _ => SubagentAccessMode::ReadOnly,
                };
                let requested_tools: BTreeSet<String> = args
                    .get("requested_tools")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let write_paths: BTreeSet<ResourceKey> = args
                    .get("write_paths")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ResourceKey::file)
                            .collect()
                    })
                    .unwrap_or_default();
                let out = engine
                    .execute_tool(HarnessToolCall::SpawnSubagent {
                        agent_id: agent_id.to_string(),
                        parent_depth,
                        access_mode,
                        goal: goal.to_string(),
                        requested_tools,
                        write_paths,
                    })
                    .map_err(|e| format!("spawn_subagent failed: {e}"))?;
                match out {
                    HarnessToolOutput::SubagentBrief(brief) => {
                        serde_json::to_value(&brief).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_commit_subagent_handoff" => {
                let handoff_val = args
                    .get("handoff")
                    .cloned()
                    .unwrap_or_else(|| args.clone());
                let handoff: SubagentHandoff = serde_json::from_value(handoff_val)
                    .map_err(|e| format!("invalid handoff payload: {e}"))?;
                let out = engine
                    .execute_tool(HarnessToolCall::CommitSubagentHandoff { handoff })
                    .map_err(|e| format!("commit_subagent_handoff failed: {e}"))?;
                match out {
                    HarnessToolOutput::Ack(msg) => Ok(json!({ "status": "ok", "message": msg })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            // v0.0.9 10 New Context-Management Harness Tools:
            "lattice_explain_attribution" => {
                let out = engine
                    .execute_tool(HarnessToolCall::ExplainTokenAttribution)
                    .map_err(|e| format!("explain_attribution failed: {e}"))?;
                match out {
                    HarnessToolOutput::TokenAttribution(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_forecast_budget" => {
                let out = engine
                    .execute_tool(HarnessToolCall::ForecastContextBudget)
                    .map_err(|e| format!("forecast_budget failed: {e}"))?;
                match out {
                    HarnessToolOutput::BudgetForecast(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_compact_focus" => {
                let focus_query = args
                    .get("focus_query")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let preserve_nodes: BTreeSet<NodeId> = args
                    .get("preserve_nodes")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_u64)
                            .map(NodeId)
                            .collect()
                    })
                    .unwrap_or_default();
                let out = engine
                    .execute_tool(HarnessToolCall::CompactWithFocus {
                        focus_query,
                        preserve_nodes,
                    })
                    .map_err(|e| format!("compact_focus failed: {e}"))?;
                match out {
                    HarnessToolOutput::FocusedCompaction(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_export_handoff" => {
                let out = engine
                    .execute_tool(HarnessToolCall::ExportHandoffPacket)
                    .map_err(|e| format!("export_handoff failed: {e}"))?;
                match out {
                    HarnessToolOutput::HandoffPacket(pkt) => {
                        serde_json::to_value(&pkt).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_list_symbols" => {
                let hash_str = args
                    .get("hash")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'hash'".to_string())?;
                let out = engine
                    .execute_tool(HarnessToolCall::ListSymbols {
                        hash: ArtifactHash(hash_str.to_string()),
                    })
                    .map_err(|e| format!("list_symbols failed: {e}"))?;
                match out {
                    HarnessToolOutput::SymbolListing(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_read_symbol" => {
                let hash_str = args
                    .get("hash")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'hash'".to_string())?;
                let symbol_name = args
                    .get("symbol_name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'symbol_name'".to_string())?;
                let out = engine
                    .execute_tool(HarnessToolCall::ReadSymbol {
                        hash: ArtifactHash(hash_str.to_string()),
                        symbol_name: symbol_name.to_string(),
                    })
                    .map_err(|e| format!("read_symbol failed: {e}"))?;
                match out {
                    HarnessToolOutput::SymbolBody(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_pin_with_lease" => {
                let node_id = args
                    .get("node_id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "missing required integer parameter 'node_id'".to_string())?;
                let ttl_turns = args
                    .get("ttl_turns")
                    .and_then(Value::as_u64)
                    .unwrap_or(10)
                    .max(1);
                let out = engine
                    .execute_tool(HarnessToolCall::PinWithLease {
                        node_id: NodeId(node_id),
                        ttl_turns,
                    })
                    .map_err(|e| format!("pin_with_lease failed: {e}"))?;
                match out {
                    HarnessToolOutput::Ack(msg) => Ok(json!({ "status": "ok", "message": msg })),
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_list_pins" => {
                let out = engine
                    .execute_tool(HarnessToolCall::ListPins)
                    .map_err(|e| format!("list_pins failed: {e}"))?;
                match out {
                    HarnessToolOutput::PinInventory(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_browse_tree" => {
                let depth = args
                    .get("depth")
                    .and_then(Value::as_u64)
                    .unwrap_or(1)
                    .min(2) as u8;
                let out = engine
                    .execute_tool(HarnessToolCall::BrowseContextTree { depth })
                    .map_err(|e| format!("browse_tree failed: {e}"))?;
                match out {
                    HarnessToolOutput::ContextTree(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_merge_branch" => {
                let branch_name = args
                    .get("branch_name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "missing required string parameter 'branch_name'".to_string())?;
                let out = engine
                    .execute_tool(HarnessToolCall::MergeSubagentBranch {
                        branch_name: branch_name.to_string(),
                    })
                    .map_err(|e| format!("merge_branch failed: {e}"))?;
                match out {
                    HarnessToolOutput::BranchMerge(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            // v0.0.10 3 New Frontier-Lab Harness Tools (37 total universal-namespace MCP tools):
            "lattice_evaluate_subagent_split" => {
                let mode_str = args
                    .get("access_mode")
                    .and_then(Value::as_str)
                    .unwrap_or("read_only");
                let access_mode = if mode_str.eq_ignore_ascii_case("exclusive_writer") {
                    crate::features::SubagentAccessMode::ExclusiveWriter
                } else {
                    crate::features::SubagentAccessMode::ReadOnly
                };
                let requested_write_paths: BTreeSet<crate::types::ResourceKey> = args
                    .get("requested_write_paths")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(|s| crate::types::ResourceKey::file(s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                let estimated_trace_tokens = args
                    .get("estimated_trace_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(8000) as usize;
                let estimated_handoff_tokens = args
                    .get("estimated_handoff_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(600) as usize;
                let estimated_brief_tokens = args
                    .get("estimated_brief_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(500) as usize;
                let out = engine
                    .execute_tool(HarnessToolCall::EvaluateSubagentSplit {
                        access_mode,
                        requested_write_paths,
                        estimated_trace_tokens,
                        estimated_handoff_tokens,
                        estimated_brief_tokens,
                    })
                    .map_err(|e| format!("evaluate_subagent_split failed: {e}"))?;
                match out {
                    HarnessToolOutput::SubagentSplit(dec) => {
                        serde_json::to_value(&dec).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_trigger_markov_reset" => {
                let keep_recent_tail = args
                    .get("keep_recent_tail")
                    .and_then(Value::as_u64)
                    .unwrap_or(4) as usize;
                let out = engine
                    .execute_tool(HarnessToolCall::TriggerMarkovReset { keep_recent_tail })
                    .map_err(|e| format!("trigger_markov_reset failed: {e}"))?;
                match out {
                    HarnessToolOutput::MarkovReset(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            "lattice_inspect_loop_and_backstops" => {
                let out = engine
                    .execute_tool(HarnessToolCall::InspectLoopAndBackstops)
                    .map_err(|e| format!("inspect_loop_and_backstops failed: {e}"))?;
                match out {
                    HarnessToolOutput::LoopAndBackstops(rep) => {
                        serde_json::to_value(&rep).map_err(|e| format!("serialization error: {e}"))
                    }
                    _ => Err("unexpected tool output variant".to_string()),
                }
            }

            other => Err(format!("unknown LATTICE MCP tool: '{other}'")),
        }
    }
}

fn tool_definitions() -> Vec<Value> {
    let mut defs = vec![
        json!({
            "name": "lattice_compress",
            "description": "Archives raw tool output losslessly in LATTICE's Merkle store and applies zero-LLM structural compression (JSON columnar/outlier crushing, Drain log clustering, lockfile diff folding, tabular compression, polyglot AST skeletonization) plus optional Zone-0 volatile prefix hoisting.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tool_name": { "type": "string", "description": "Originating tool name (e.g. bash, read_file, query_api)" },
                    "content": { "type": "string", "description": "Raw payload text to archive and structurally compress" },
                    "query_hint": { "type": "string", "description": "Optional current user goal/query for signal preservation" },
                    "is_direct_resource_read": { "type": "boolean", "description": "Keep source files verbatim unless oversized" },
                    "system_prompt": { "type": "string", "description": "Optional Zone-0 system prompt to hoist volatile timestamps/UUIDs/JWTs from" }
                },
                "required": ["content"]
            }
        }),
        json!({
            "name": "lattice_fetch_artifact",
            "description": "Losslessly recovers an exact raw payload (or line slice) from LATTICE's content-addressed SHA-256 Merkle store and records Bayesian TOIN fault feedback.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hash": { "type": "string", "description": "Full SHA-256 artifact hash returned by LATTICE" },
                    "start_line": { "type": "integer", "minimum": 1, "description": "Optional 1-based start line" },
                    "end_line": { "type": "integer", "minimum": 1, "description": "Optional 1-based end line (inclusive)" }
                },
                "required": ["hash"]
            }
        }),
        json!({
            "name": "lattice_search_session",
            "description": "Zero-embedding SQLite FTS5 BM25 search across all archived session turns and compressed raw payloads.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "FTS5 search terms" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 5 }
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "lattice_discover_tools",
            "description": "Zero-baseline progressive BM25 discovery over dormant MCP tools/skills, with optional dynamic catalog registration.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Natural-language or keyword tool query" },
                    "category": { "type": "string", "description": "Optional category filter (e.g. mcp_tool, skill)" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 32, "default": 5 },
                    "auto_activate": { "type": "boolean", "default": false },
                    "register": { "type": "array", "description": "Optional CatalogEntry objects to index before searching" }
                }
            }
        }),
        json!({
            "name": "lattice_register_contract",
            "description": "Registers a scoped hierarchical DOX AGENTS.md contract into LATTICE's non-weakening ContractLattice (Zone 3 injection, zero Zone-0 cache bust).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope_path": { "type": "string", "description": "Directory or AGENTS.md path scope" },
                    "markdown": { "type": "string", "description": "DOX/AGENTS.md contract content" }
                },
                "required": ["scope_path", "markdown"]
            }
        }),
        json!({
            "name": "lattice_inspect_dox",
            "description": "Inspects active Zone-3 DOX contracts and SSA-coupled dirty contract drift warnings.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "lattice_repo_map",
            "description": "Generates a zero-LLM Personalized PageRank repository map packed by binary search into an exact token budget.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "files": { "type": "object", "additionalProperties": { "type": "string" }, "description": "Map of file path -> source text" },
                    "active_files": { "type": "array", "items": { "type": "string" } },
                    "active_symbols": { "type": "array", "items": { "type": "string" } },
                    "token_budget": { "type": "integer", "minimum": 32, "maximum": 16384, "default": 512 }
                },
                "required": ["files"]
            }
        }),
        json!({
            "name": "lattice_inspect_state",
            "description": "Returns full LATTICE telemetry diagnostics (active tokens, B*, soft envelope, lambda_t, EXP3 weights, compression savings, volatile hoists, frozen prefix violations, DRed TMS retractions, trust quarantine, dual profile).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string", "description": "Optional multi-tenant namespace isolation slug (default: 'default')" }
                }
            }
        }),
        json!({
            "name": "lattice_record_decision",
            "description": "Records a provenance-bound architectural/debugging decision into LATTICE's DecisionLedger and DRed TMS so stale decisions auto-retract if upstream premises are overwritten or erased.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scenario": { "type": "string", "description": "Problem/context scenario for future precedent matching" },
                    "choice": { "type": "string", "description": "Decision taken" },
                    "rationale": { "type": "string", "description": "Reasoning and tradeoffs" },
                    "premises": { "type": "array", "items": { "type": "integer", "minimum": 0 }, "description": "Optional supporting DAG NodeIds for DRed truth maintenance" },
                    "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Optional explicit confidence (never fabricated)" },
                    "namespace": { "type": "string", "description": "Optional tenant namespace slug" }
                },
                "required": ["scenario", "choice"]
            }
        }),
        json!({
            "name": "lattice_find_precedents",
            "description": "Zero-LLM precedent lookup over grounded (non-retracted) architectural decisions ranked by Jaccard + token overlap.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Scenario or architectural keyword query" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 32, "default": 5 },
                    "namespace": { "type": "string", "description": "Optional tenant namespace slug" }
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "lattice_forget_semantic",
            "description": "Atomic 9-layer Cryptographic Erasure Coordinator (MerkleStore, FTS5, BM25/PPMI, DAG, ContextGraph, Bitemporal, TrustLattice, DRed TMS, DecisionLedger) with dry_run preview and verifiable SHA-256 ErasureReceipt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Secret, PII, or semantic target query to erase" },
                    "reason": { "type": "string", "description": "Audit reason recorded in ErasureReceipt" },
                    "dry_run": { "type": "boolean", "default": false, "description": "Preview matching targets without mutating state" },
                    "namespace": { "type": "string", "description": "Optional tenant namespace slug" }
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "lattice_inspect_profile",
            "description": "Inspects LATTICE's cache-optimal Dual-Timescale Static vs Dynamic Profile (durable phase-surviving entries flushed only on LazySweep boundaries).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string", "description": "Optional tenant namespace slug" }
                }
            }
        }),
        json!({
            "name": "lattice_query_bitemporal",
            "description": "Executes a bitemporal as_of(valid_at, known_at) slice query over LATTICE's Allen-13 BitemporalIndex and optionally reports overlapping temporal interval conflicts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "valid_at": { "type": "integer", "minimum": 0, "description": "World-time turn index to query validity at" },
                    "known_at": { "type": "integer", "minimum": 0, "description": "Knowledge-time turn index (defaults to valid_at)" },
                    "include_conflicts": { "type": "boolean", "default": true, "description": "Include Allen-13 overlapping temporal conflicts" },
                    "namespace": { "type": "string", "description": "Optional tenant namespace slug" }
                },
                "required": ["valid_at"]
            }
        }),
        json!({
            "name": "lattice_register_glossary_links",
            "description": "Registers deterministic GlossaryGraph links (synonym_of, defines, related_to) for zero-LLM NoLiMa lexical-gap canonicalization across BM25, FTS5, WardTree, and DecisionLedger.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "links": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "source": { "type": "string" },
                                "target": { "type": "string" },
                                "kind": { "type": "string", "enum": ["synonym_of", "defines", "related_to"], "default": "synonym_of" }
                            },
                            "required": ["source", "target"]
                        }
                    },
                    "namespace": { "type": "string", "description": "Optional tenant namespace slug" }
                },
                "required": ["links"]
            }
        }),
        json!({
            "name": "lattice_validate_okf_bundle",
            "description": "Deterministically validates a local OKF v0.3 knowledge bundle (hard errors for symlink escapes, broken §6.2 links, malformed frontmatter, superseded_by cycles; soft warnings for stale_after, deprecated, unverified_after_edit; skips untyped Markdown).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bundle_dir": { "type": "string", "description": "Path to OKF v0.3 bundle directory" },
                    "at_date": { "type": "string", "description": "Optional ISO date YYYY-MM-DD for soft stale_after warning evaluation" },
                    "namespace": { "type": "string", "description": "Optional tenant namespace slug" }
                },
                "required": ["bundle_dir"]
            }
        }),
        json!({
            "name": "lattice_ingest_okf_bundle",
            "description": "Validates and ingests a local OKF v0.3 bundle into LATTICE's MerkleStore, FTS5, BM25, ContractLattice, GlossaryGraph, TrustLattice (verified.at >= generated.at), and DRed TMS footnotes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bundle_dir": { "type": "string", "description": "Path to OKF v0.3 bundle directory" },
                    "at_date": { "type": "string", "description": "Optional ISO date YYYY-MM-DD for staleness checks" },
                    "namespace": { "type": "string", "description": "Optional tenant namespace slug" }
                },
                "required": ["bundle_dir"]
            }
        }),
        json!({
            "name": "lattice_export_okf_bundle",
            "description": "Exports LATTICE contracts, decisions, glossary synonyms, and resolved failure lessons into a Git-diffable OKF v0.3 Markdown bundle (index.md, log.md, concepts/, decisions/, contracts/).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "output_dir": { "type": "string", "description": "Target directory for the exported OKF v0.3 bundle" }
                },
                "required": ["output_dir"]
            }
        }),
        json!({
            "name": "lattice_pin_invariant",
            "description": "Manually pins a DAG node into S_pin so it cannot be evicted during LazySweep.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": { "type": "integer", "minimum": 1, "description": "DAG NodeId to pin" }
                },
                "required": ["node_id"]
            }
        }),
        json!({
            "name": "lattice_unpin_invariant",
            "description": "Unpins a manually pinned DAG node (saturating refcount + clears pinned_override).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": { "type": "integer", "minimum": 1, "description": "DAG NodeId to unpin" }
                },
                "required": ["node_id"]
            }
        }),
        json!({
            "name": "lattice_branch_context",
            "description": "Creates a new immutable DAG context branch from an optional anchor NodeId (or active head).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "branch_name": { "type": "string", "description": "New branch name" },
                    "from_node": { "type": "integer", "minimum": 1, "description": "Optional anchor NodeId" }
                },
                "required": ["branch_name"]
            }
        }),
        json!({
            "name": "lattice_switch_branch",
            "description": "Switches the active DAG trajectory branch and resets WardTree index cleanly.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "branch_name": { "type": "string", "description": "Existing branch name" }
                },
                "required": ["branch_name"]
            }
        }),
        json!({
            "name": "lattice_rewind_context",
            "description": "Rewinds the active branch head to an earlier ancestor NodeId without deleting history.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target_node": { "type": "integer", "minimum": 1, "description": "Ancestor NodeId" }
                },
                "required": ["target_node"]
            }
        }),
        json!({
            "name": "lattice_spawn_subagent",
            "description": "Spawns an isolated subagent with default-deny ReadOnly capability enforcement, single-writer locks, and KV prefix envelope.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent_id": { "type": "string" },
                    "goal": { "type": "string" },
                    "parent_depth": { "type": "integer", "minimum": 0, "default": 0 },
                    "access_mode": { "type": "string", "enum": ["read_only", "exclusive_writer"], "default": "read_only" },
                    "requested_tools": { "type": "array", "items": { "type": "string" } },
                    "write_paths": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["agent_id", "goal"]
            }
        }),
        json!({
            "name": "lattice_commit_subagent_handoff",
            "description": "Commits a typed subagent handoff summary and releases its exclusive write locks.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "handoff": { "type": "object", "description": "SubagentHandoff JSON payload" }
                },
                "required": ["handoff"]
            }
        }),
        json!({
            "name": "lattice_explain_attribution",
            "description": "Returns Claude Code /context-style exact token breakdown by category (system, pins, live reads/writes, crushed, stubs, folds, reasoning) and heaviest nodes.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "lattice_forecast_budget",
            "description": "Projects turns remaining to L_eff and usable_window plus a zero-mutation dry-run LazySweep forecast.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "lattice_compact_focus",
            "description": "Executes explicit focus-directed compaction (/compact <focus>), preserving focus-matching and pinned nodes while sweeping cold spans.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "focus_query": { "type": "string", "description": "Topic, symbols, or file paths to prioritize retaining" },
                    "preserve_nodes": { "type": "array", "items": { "type": "integer", "minimum": 1 }, "description": "Explicit NodeIds to keep verbatim" }
                }
            }
        }),
        json!({
            "name": "lattice_export_handoff",
            "description": "Exports a deterministic Amp /handoff + Factory Artifact Trail packet (goal, constraints, SSA artifact trail, active decisions, errors, lessons).",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "lattice_list_symbols",
            "description": "Serena-style zero-LSP, zero-regex polyglot symbol outline over any archived Merkle artifact.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hash": { "type": "string", "description": "64-char SHA-256 Merkle artifact hash" }
                },
                "required": ["hash"]
            }
        }),
        json!({
            "name": "lattice_read_symbol",
            "description": "Serena-style zero-LSP bounded symbol body retrieval over any archived Merkle artifact.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hash": { "type": "string", "description": "64-char SHA-256 Merkle artifact hash" },
                    "symbol_name": { "type": "string", "description": "Exact symbol name to extract" }
                },
                "required": ["hash", "symbol_name"]
            }
        }),
        json!({
            "name": "lattice_pin_with_lease",
            "description": "Pins a DAG node with a turn-bounded TTLLock lease that auto-expires after ttl_turns.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node_id": { "type": "integer", "minimum": 1 },
                    "ttl_turns": { "type": "integer", "minimum": 1, "default": 10 }
                },
                "required": ["node_id"]
            }
        }),
        json!({
            "name": "lattice_list_pins",
            "description": "Lists all active manual pin leases, invariant pins, and pinned constraints.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "lattice_browse_tree",
            "description": "OpenViking-style progressive L0/L1/L2 context hierarchy inspection (depth 0=branch, 1=resources, 2=nodes).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "depth": { "type": "integer", "minimum": 0, "maximum": 2, "default": 1 }
                }
            }
        }),
        json!({
            "name": "lattice_merge_branch",
            "description": "Merges a completed speculative/subagent branch into the active branch via DAG LCA + explicit SSA Phi-node version reconciliation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "branch_name": { "type": "string", "description": "Source branch name to merge into active branch" }
                },
                "required": ["branch_name"]
            }
        }),
        json!({
            "name": "lattice_evaluate_subagent_split",
            "description": "Quantitative pre-split subagent admission gate (Context First, Parallelize Second): compares isolation benefit against briefing, uncached prefix rebuild, coordination tax, and write-lock conflicts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "access_mode": { "type": "string", "enum": ["read_only", "exclusive_writer"], "default": "read_only" },
                    "requested_write_paths": { "type": "array", "items": { "type": "string" } },
                    "estimated_trace_tokens": { "type": "integer", "default": 8000 },
                    "estimated_handoff_tokens": { "type": "integer", "default": 600 },
                    "estimated_brief_tokens": { "type": "integer", "default": 500 }
                }
            }
        }),
        json!({
            "name": "lattice_trigger_markov_reset",
            "description": "Executes a zero-LLM deterministic Markovian Horizon Reset: flushes non-pinned historical spans into lossless Merkle stubs and returns a structured SSA/Decision/Backstop State Capsule.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "keep_recent_tail": { "type": "integer", "minimum": 1, "default": 4 }
                }
            }
        }),
        json!({
            "name": "lattice_inspect_loop_and_backstops",
            "description": "Returns 3-tier cycle/marathon-thinking/drift guard diagnostics, Agent-R lowest_clean_ancestor rewind target, Deterministic Host Backstops (pending/completed asks, plan, live subagents), and Ski-Rental clear_thinking verdict.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "lattice_inspect_storage_and_prefetch",
            "description": "Inspects v0.0.11 MFlashKV/MSA2/PureLRU storage & prefetch telemetry: prefill/phase warmup seeds, 2-step Markov lookahead hit rate, 2-tier HBM+SSD split, 4 KiB page-aligned Merkle packfile pages, and multi-tenant PureLRU pool stats.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
    ];
    // Guarantee every single MCP tool advertises multi-tenant `"namespace"` isolation uniformly!
    for def in &mut defs {
        if let Some(props) = def
            .get_mut("inputSchema")
            .and_then(|s| s.get_mut("properties"))
            .and_then(Value::as_object_mut)
        {
            props.entry("namespace".to_string()).or_insert_with(|| {
                json!({
                    "type": "string",
                    "description": "Optional isolated tenant/session namespace slug (default: 'default')"
                })
            });
        }
    }
    defs
}

fn sanitize_namespace(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(64)
        .collect();
    if cleaned.is_empty() {
        "default".to_string()
    } else {
        cleaned.to_ascii_lowercase()
    }
}
