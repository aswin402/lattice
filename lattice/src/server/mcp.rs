//! Drop-in Model Context Protocol (MCP) JSON-RPC 2.0 Stdio Server (`lattice mcp`).
//!
//! Connects any MCP-compatible AI coding harness (Claude Code, Codex, Cursor, OpenCode,
//! Hermes, Crush, Windsurf) directly to LATTICE's lossless Merkle store, live-zone structural
//! compressors, SQLite FTS5 cold search, progressive BM25 tool catalog, DOX `ContractLattice`,
//! and Personalized PageRank Repo Map.

use crate::engine::LatticeEngine;
use crate::error::Result;
use crate::features::{HarnessToolCall, HarnessToolOutput};
use crate::store::CatalogEntry;
use crate::types::{AblationConfig, ArtifactHash, ModelSpec};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::io::{self, BufRead, Write};
use std::path::Path;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Stateful MCP JSON-RPC 2.0 server wrapping a `LatticeEngine`.
pub struct McpServer {
    engine: LatticeEngine,
    initialized: bool,
    requests_handled: u64,
}

impl McpServer {
    /// Creates an in-memory MCP server instance.
    pub fn in_memory(model: ModelSpec) -> Result<Self> {
        let engine = LatticeEngine::new(
            "LATTICE MCP Context Server",
            model,
            AblationConfig::default(),
        )?;
        Ok(Self {
            engine,
            initialized: false,
            requests_handled: 0,
        })
    }

    /// Creates a crash-safe disk-backed MCP server instance storing Merkle objects,
    /// DAG WAL, and SQLite FTS5 index inside `state_dir`.
    pub fn open_persistent(state_dir: impl AsRef<Path>, model: ModelSpec) -> Result<Self> {
        let engine = LatticeEngine::open_persistent(
            state_dir,
            "LATTICE MCP Context Server",
            model,
            AblationConfig::default(),
        )?;
        Ok(Self {
            engine,
            initialized: false,
            requests_handled: 0,
        })
    }

    pub fn engine(&self) -> &LatticeEngine {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut LatticeEngine {
        &mut self.engine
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

                let report = self
                    .engine
                    .compress_payload(tool_name, raw_output, query_hint, is_direct_read)
                    .map_err(|e| format!("compression failed: {e}"))?;

                let mut resp = serde_json::to_value(&report)
                    .map_err(|e| format!("serialization error: {e}"))?;

                // Optional Zone-0 system prompt volatile stabilization in the same call.
                if let Some(sys_prompt) = args.get("system_prompt").and_then(Value::as_str) {
                    let stab = self
                        .engine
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

                let out = self
                    .engine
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

                let out = self
                    .engine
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
                        self.engine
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

                let out = self
                    .engine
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

                let out = self
                    .engine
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
                let out = self
                    .engine
                    .execute_tool(HarnessToolCall::InspectDoxContracts)
                    .map_err(|e| format!("inspect_dox failed: {e}"))?;
                match out {
                    HarnessToolOutput::Ack(summary) => Ok(json!({
                        "summary": summary,
                        "active_scopes": self.engine.contract_lattice().active_scope_count(),
                        "dirty_contracts": self.engine.contract_lattice().dirty_contracts()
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

                let out = self
                    .engine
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
                let snap = self.engine.diagnostics();
                serde_json::to_value(&snap).map_err(|e| format!("serialization error: {e}"))
            }

            other => Err(format!("unknown LATTICE MCP tool: '{other}'")),
        }
    }
}

fn tool_definitions() -> Vec<Value> {
    vec![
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
            "description": "Returns full LATTICE telemetry diagnostics (active tokens, B*, soft envelope, lambda_t, EXP3 weights, compression savings, volatile hoists, frozen prefix violations).",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
    ]
}
