//! Drop-in Local HTTP/1.1 Reverse Proxy (`lattice proxy`).
//!
//! Point any existing agent harness (Claude Code via `ANTHROPIC_BASE_URL`, Codex / OpenCode /
//! Cursor via `OPENAI_BASE_URL`, DeepSeek, Ollama, vLLM) at `http://127.0.0.1:8787`:
//! - **Zone-0 Volatile Prefix Alignment:** Hoists rotating timestamps/UUIDs/JWTs/nonces out of
//!   system prompts into trailing context so provider KV caches stay locked.
//! - **Memoized Live-Zone Structural Compression:** Compresses bulky tool results (JSON/Logs/
//!   Diffs/Tables/Polyglot Code) on arrival and memoizes `sha256(raw) -> crushed_text` so
//!   historical messages stay 100% byte-identical across subsequent turns (Byte-Faithful Frozen Prefix).
//! - **Lossless Merkle Archival:** Archives every original payload in `MerkleStore` + FTS5
//!   (recoverable via `GET /lattice/artifact/<hash>` or `lattice mcp`).
//! - **Strict Fail-Open Gate:** Any parse error or non-reducing transform forwards raw bytes verbatim.
//! - **Live Telemetry Feedback:** Parses upstream `usage` blocks (Anthropic & OpenAI schemas)
//!   to calibrate `bytes_per_token` and expose `GET /lattice/stats` + `GET /health`.

use crate::cache::PureLruPool;
use crate::engine::LatticeEngine;
use crate::error::{LatticeError, Result};
use crate::features::prefix_aligner::{
    compute_rolling_chunk_chain, diff_rolling_chunk_chains, hmac_sha256_hex,
};
use crate::store::MerkleStore;
use crate::types::{AblationConfig, ApiUsageReport, ArtifactHash, ModelSpec, ProviderKind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Configuration for `LatticeProxy`.
#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub listen_addr: String,
    pub upstream_base_url: String,
    pub state_dir: Option<PathBuf>,
    pub model: ModelSpec,
    /// v0.0.6 (CVE-2025-46570): inject proxy-computed HMAC-SHA256 `cache_salt` and
    /// `kv_transfer_params` (`lmcache.skip_save` / `lmcache.tag.*`) for vLLM/LMCache/SGLang upstreams.
    /// Automatically active when `model.provider` is `LmCachePrefix` or `LmCacheBlend`.
    pub inject_cache_salt: bool,
    /// Operator secret used to derive per-tenant HMAC-SHA256 `cache_salt`.
    /// When `None`, a process-local high-entropy key is derived deterministically at proxy startup.
    pub cache_salt_secret: Option<String>,
    /// Optional `lmcache.v1.api_server` HTTP base URL (e.g. `http://127.0.0.1:9000`) for advisory
    /// fail-open `POST /evict` broadcasts on `POST /lattice/forget` (10th erasure layer).
    pub lmcache_controller_url: Option<String>,
    /// v0.0.11 (MiniMax `PureLRU` multi-tenant pool): Maximum non-default namespaces held hot in RAM
    /// before exact-LRU eviction transparently flushes idle tenant state to disk (`default: 256`).
    pub max_namespaces: usize,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            listen_addr: "127.0.0.1:8787".to_string(),
            upstream_base_url: "https://api.anthropic.com".to_string(),
            state_dir: None,
            model: ModelSpec::anthropic_200k(),
            inject_cache_salt: false,
            cache_salt_secret: None,
            lmcache_controller_url: None,
            max_namespaces: 256,
        }
    }
}

/// Live telemetry exposed via `GET /lattice/stats`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProxyStats {
    pub requests_total: u64,
    pub requests_intercepted: u64,
    pub fail_open_passthroughs: u64,
    pub blocks_crushed: u64,
    pub frozen_cache_replays: u64,
    pub volatile_zone0_hoists: u64,
    pub tokens_in_raw: u64,
    pub tokens_out_compressed: u64,
    pub tokens_saved: u64,
    pub upstream_prompt_tokens: u64,
    pub upstream_cached_tokens: u64,
    pub merkle_objects: usize,
    pub calibrated_bytes_per_token: f64,
    #[serde(default)]
    pub namespaces_active: usize,
    #[serde(default)]
    pub idempotent_replays: u64,
    #[serde(default)]
    pub injections_quarantined: u64,
    #[serde(default)]
    pub cache_salts_injected: u64,
    #[serde(default)]
    pub skip_save_guards: u64,
    #[serde(default)]
    pub proxy_chunk_bleed_tokens: u64,
    #[serde(default)]
    pub proxy_chunk_hit_ratio_est: f64,
    #[serde(default)]
    pub lmcache_evictions_sent: u64,
    #[serde(default)]
    pub namespace_lru_hits: u64,
    #[serde(default)]
    pub namespace_lru_evictions: u64,
    #[serde(default)]
    pub namespace_capacity_limit: usize,
}

struct NamespaceBucket {
    engine: LatticeEngine,
    /// Memoizes `sha256(raw_block) -> (crushed_text, orig_tokens, out_tokens)` so repeated
    /// historical turns replay 100% byte-identical prefixes without busting provider KV caches.
    frozen_transform_cache: HashMap<String, (String, usize, usize)>,
    /// SHA-256 request idempotency cache (`idem:<key>:<body_hash> -> transformed_body`) preventing
    /// duplicate billing & duplicate archiving on client retries.
    idempotency_cache: HashMap<String, Vec<u8>>,
    /// Prior turn's canonical message hashes + LMCache rolling chained chunk hashes.
    last_msg_hashes: Vec<(String, usize)>,
    last_chunk_chain: Vec<String>,
}

struct ProxyState {
    default_bucket: NamespaceBucket,
    namespaces: PureLruPool<String, NamespaceBucket>,
    state_dir: Option<PathBuf>,
    model: ModelSpec,
    inject_cache_salt: bool,
    cache_salt_secret: Vec<u8>,
    lmcache_controller_url: Option<String>,
    stats: ProxyStats,
}

impl ProxyState {
    fn bucket_mut(&mut self, ns: &str) -> Result<&mut NamespaceBucket> {
        if ns == "default" {
            return Ok(&mut self.default_bucket);
        }
        let key = ns.to_string();
        if !self.namespaces.contains_key(&key) {
            let engine = match &self.state_dir {
                Some(dir) => LatticeEngine::open_persistent(
                    dir.join(format!("ns_{ns}")),
                    format!("LATTICE HTTP Reverse Proxy [{ns}]"),
                    self.model.clone(),
                    AblationConfig::default(),
                )?,
                None => LatticeEngine::new(
                    format!("LATTICE HTTP Reverse Proxy [{ns}]"),
                    self.model.clone(),
                    AblationConfig::default(),
                )?,
            };
            if let Some((_evicted_ns, evicted_bucket)) = self.namespaces.insert(
                key.clone(),
                NamespaceBucket {
                    engine,
                    frozen_transform_cache: HashMap::new(),
                    idempotency_cache: HashMap::new(),
                    last_msg_hashes: Vec::new(),
                    last_chunk_chain: Vec::new(),
                },
            ) {
                let _ = evicted_bucket.engine.persist_epistemic_state();
            }
        }
        self.namespaces
            .get_mut(&key)
            .ok_or_else(|| LatticeError::ProtocolViolation(format!("namespace '{ns}' missing")))
    }

    fn total_merkle_objects(&self) -> usize {
        self.default_bucket.engine.merkle().len()
            + self
                .namespaces
                .values()
                .map(|b| b.engine.merkle().len())
                .sum::<usize>()
    }

    fn namespaces_active(&self) -> usize {
        1 + self.namespaces.len()
    }

    fn sync_pool_stats(&self, snap: &mut ProxyStats) {
        let ps = self.namespaces.stats();
        snap.namespaces_active = self.namespaces_active();
        snap.namespace_lru_hits = ps.hits;
        snap.namespace_lru_evictions = ps.evictions;
        snap.namespace_capacity_limit = ps.capacity_limit;
    }
}

/// Running pure-Rust HTTP/1.1 LATTICE Reverse Proxy.
pub struct LatticeProxy {
    listener: TcpListener,
    local_addr: SocketAddr,
    upstream_base_url: String,
    state: Arc<Mutex<ProxyState>>,
    shutdown: Arc<AtomicBool>,
}

impl LatticeProxy {
    /// Binds the TCP listener (supports `127.0.0.1:0` for ephemeral test ports).
    pub fn bind(config: ProxyConfig) -> Result<Self> {
        let engine = match &config.state_dir {
            Some(dir) => LatticeEngine::open_persistent(
                dir,
                "LATTICE HTTP Reverse Proxy",
                config.model.clone(),
                AblationConfig::default(),
            )?,
            None => LatticeEngine::new(
                "LATTICE HTTP Reverse Proxy",
                config.model.clone(),
                AblationConfig::default(),
            )?,
        };
        let bpt = engine.bytes_per_token();
        let listener = TcpListener::bind(&config.listen_addr)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;

        let inject_cache_salt = config.inject_cache_salt
            || matches!(
                config.model.provider,
                ProviderKind::LmCachePrefix | ProviderKind::LmCacheBlend
            );
        let cache_salt_secret = match &config.cache_salt_secret {
            Some(s) if !s.is_empty() => s.as_bytes().to_vec(),
            _ => {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                let seed = format!(
                    "lattice-proxy-ephemeral:{}:{}:{}",
                    std::process::id(),
                    local_addr,
                    nanos
                );
                MerkleStore::hash_bytes(seed.as_bytes()).0.into_bytes()
            }
        };

        let max_ns = if config.max_namespaces == 0 {
            256
        } else {
            config.max_namespaces
        };
        let state = Arc::new(Mutex::new(ProxyState {
            default_bucket: NamespaceBucket {
                engine,
                frozen_transform_cache: HashMap::new(),
                idempotency_cache: HashMap::new(),
                last_msg_hashes: Vec::new(),
                last_chunk_chain: Vec::new(),
            },
            namespaces: PureLruPool::new(max_ns),
            state_dir: config.state_dir.clone(),
            model: config.model.clone(),
            inject_cache_salt,
            cache_salt_secret,
            lmcache_controller_url: config.lmcache_controller_url.clone(),
            stats: ProxyStats {
                calibrated_bytes_per_token: bpt,
                namespaces_active: 1,
                namespace_capacity_limit: max_ns,
                ..ProxyStats::default()
            },
        }));

        Ok(Self {
            listener,
            local_addr,
            upstream_base_url: config.upstream_base_url.trim_end_matches('/').to_string(),
            state,
            shutdown: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    pub fn stats(&self) -> ProxyStats {
        match self.state.lock() {
            Ok(st) => {
                let mut snap = st.stats.clone();
                snap.merkle_objects = st.total_merkle_objects();
                snap.calibrated_bytes_per_token = st.default_bucket.engine.bytes_per_token();
                st.sync_pool_stats(&mut snap);
                snap
            }
            Err(_) => ProxyStats::default(),
        }
    }

    /// Runs the accept loop until the shutdown flag is raised.
    pub fn serve(&self) -> Result<()> {
        while !self.shutdown.load(Ordering::Relaxed) {
            match self.listener.accept() {
                Ok((stream, _peer)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
                    let state = Arc::clone(&self.state);
                    let upstream = self.upstream_base_url.clone();
                    std::thread::spawn(move || {
                        let _ = handle_connection(stream, &upstream, state);
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(15));
                }
                Err(e) => return Err(LatticeError::Io(e)),
            }
        }
        Ok(())
    }
}

struct HttpRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

struct HttpResponse {
    status_line: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn handle_connection(
    mut client: TcpStream,
    upstream_base: &str,
    state: Arc<Mutex<ProxyState>>,
) -> Result<()> {
    let Some(req) = read_http_request(&mut client)? else {
        return Ok(());
    };

    if let Ok(mut st) = state.lock() {
        st.stats.requests_total += 1;
    }

    // Multi-tenant namespace routing via `/ns/<namespace>/...` path prefix OR `x-lattice-namespace` header.
    let (namespace, effective_path) = resolve_namespace_and_path(&req.path, &req.headers);
    let idempotency_key = find_header_ci(&req.headers, "x-idempotency-key")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());

    // Built-in local diagnostics, artifact recovery, & cryptographic erasure endpoints.
    if req.method == "GET" && effective_path == "/health" {
        let body = json!({
            "status": "ok",
            "service": "lattice-proxy",
            "version": env!("CARGO_PKG_VERSION"),
            "upstream": upstream_base,
            "namespace": namespace
        })
        .to_string();
        return write_json_response(&mut client, "200 OK", &body);
    }

    if req.method == "GET" && effective_path == "/lattice/stats" {
        let snap = match state.lock() {
            Ok(st) => {
                let mut s = st.stats.clone();
                s.merkle_objects = st.total_merkle_objects();
                s.calibrated_bytes_per_token = st.default_bucket.engine.bytes_per_token();
                st.sync_pool_stats(&mut s);
                s
            }
            Err(_) => ProxyStats::default(),
        };
        let body = serde_json::to_string_pretty(&snap)?;
        return write_json_response(&mut client, "200 OK", &body);
    }

    if req.method == "GET" && effective_path == "/lattice/attribution" {
        let report_opt = state.lock().ok().and_then(|mut st| {
            let bucket = st.bucket_mut(&namespace).ok()?;
            match bucket
                .engine
                .execute_tool(crate::features::HarnessToolCall::ExplainTokenAttribution)
                .ok()?
            {
                crate::features::HarnessToolOutput::TokenAttribution(rep) => Some(rep),
                _ => None,
            }
        });
        return match report_opt {
            Some(rep) => {
                let body = serde_json::to_string_pretty(&rep)?;
                write_json_response(&mut client, "200 OK", &body)
            }
            None => write_json_response(
                &mut client,
                "500 Internal Server Error",
                &json!({"error": "failed to compute token attribution"}).to_string(),
            ),
        };
    }

    if req.method == "POST" && effective_path == "/lattice/compact" {
        let payload: Value = serde_json::from_slice(&req.body).unwrap_or_else(|_| json!({}));
        let focus_query = payload
            .get("focus_query")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let preserve_nodes: std::collections::BTreeSet<crate::types::NodeId> = payload
            .get("preserve_nodes")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_u64)
                    .map(crate::types::NodeId)
                    .collect()
            })
            .unwrap_or_default();
        let report_opt = state.lock().ok().and_then(|mut st| {
            let bucket = st.bucket_mut(&namespace).ok()?;
            match bucket
                .engine
                .execute_tool(crate::features::HarnessToolCall::CompactWithFocus {
                    focus_query,
                    preserve_nodes,
                })
                .ok()?
            {
                crate::features::HarnessToolOutput::FocusedCompaction(rep) => Some(rep),
                _ => None,
            }
        });
        return match report_opt {
            Some(rep) => {
                let body = serde_json::to_string_pretty(&rep)?;
                write_json_response(&mut client, "200 OK", &body)
            }
            None => write_json_response(
                &mut client,
                "500 Internal Server Error",
                &json!({"error": "focused compaction failed"}).to_string(),
            ),
        };
    }

    if req.method == "GET" && effective_path.starts_with("/lattice/artifact/") {
        let raw_tail = effective_path.trim_start_matches("/lattice/artifact/");
        let (hash_str, query_str) = raw_tail.split_once('?').unwrap_or((raw_tail, ""));
        let mut start_line: Option<usize> = None;
        let mut end_line: Option<usize> = None;
        for pair in query_str.split('&').filter(|p| !p.is_empty()) {
            if let Some((k, v)) = pair.split_once('=') {
                if k == "start_line" {
                    start_line = v.parse::<usize>().ok();
                } else if k == "end_line" {
                    end_line = v.parse::<usize>().ok();
                }
            }
        }
        let lookup = state.lock().ok().and_then(|mut st| {
            let bucket = st.bucket_mut(&namespace).ok()?;
            match bucket
                .engine
                .execute_tool(crate::features::HarnessToolCall::FetchArtifact {
                    hash: ArtifactHash(hash_str.to_string()),
                    start_line,
                    end_line,
                })
                .ok()?
            {
                crate::features::HarnessToolOutput::ArtifactContent { content, .. } => Some(content),
                _ => None,
            }
        });
        return match lookup {
            Some(raw) => write_text_response(&mut client, "200 OK", &raw),
            None => write_json_response(
                &mut client,
                "404 Not Found",
                &json!({"error": "artifact not found", "hash": hash_str, "namespace": namespace})
                    .to_string(),
            ),
        };
    }

    if req.method == "POST" && effective_path == "/lattice/forget" {
        let payload: Value = match serde_json::from_slice(&req.body) {
            Ok(v) => v,
            Err(e) => {
                return write_json_response(
                    &mut client,
                    "400 Bad Request",
                    &json!({"error": format!("invalid json body: {e}")}).to_string(),
                );
            }
        };
        let query = payload
            .get("query")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if query.trim().is_empty() {
            return write_json_response(
                &mut client,
                "400 Bad Request",
                &json!({"error": "missing required non-empty 'query' field"}).to_string(),
            );
        }
        let reason = payload
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("proxy_http_forget")
            .to_string();
        let dry_run = payload
            .get("dry_run")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let (result, controller_evict) = match state.lock() {
            Ok(mut st) => {
                let ctrl_url = st.lmcache_controller_url.clone();
                let salt_for_ns = hmac_sha256_hex(
                    &st.cache_salt_secret,
                    format!("{namespace}|{}", st.model.model_id).as_bytes(),
                );
                let receipt_opt = st.bucket_mut(&namespace).ok().and_then(|bucket| {
                    let receipt = bucket.engine.forget_semantic(&query, &reason, dry_run).ok()?;
                    if !dry_run {
                        // Also scrub erased hashes AND matching raw/crushed payloads from the proxy's
                        // frozen transform cache, idempotency cache & chunk chain so zero residue replays!
                        let q_lower = query.to_ascii_lowercase();
                        let erased_hash_set: std::collections::HashSet<&str> = receipt
                            .erased_artifacts
                            .iter()
                            .map(|h| h.0.as_str())
                            .collect();
                        bucket.frozen_transform_cache.retain(|raw_h, (crushed, _, _)| {
                            !erased_hash_set.contains(raw_h.as_str())
                                && !crushed.to_ascii_lowercase().contains(&q_lower)
                        });
                        bucket.idempotency_cache.retain(|_, cached_bytes| {
                            !String::from_utf8_lossy(cached_bytes)
                                .to_ascii_lowercase()
                                .contains(&q_lower)
                        });
                        bucket.last_chunk_chain.clear();
                        bucket.last_msg_hashes.clear();
                    }
                    Some(receipt)
                });
                let evict_job = if !dry_run {
                    match (&ctrl_url, &receipt_opt) {
                        (Some(url), Some(r)) => Some((
                            url.clone(),
                            salt_for_ns,
                            r.erased_artifacts.iter().map(|h| h.0.clone()).collect::<Vec<_>>(),
                        )),
                        _ => None,
                    }
                } else {
                    None
                };
                (receipt_opt, evict_job)
            }
            Err(_) => (None, None),
        };
        // 10th erasure layer: fail-open advisory POST /evict to external lmcache.v1.api_server!
        if let Some((ctrl_url, salt_for_ns, erased_hashes)) = controller_evict {
            if post_lmcache_controller_evict(&ctrl_url, &namespace, &salt_for_ns, &erased_hashes) {
                if let Ok(mut st) = state.lock() {
                    st.stats.lmcache_evictions_sent += 1;
                }
            }
        }
        return match result {
            Some(receipt) => {
                let body = serde_json::to_string_pretty(&receipt)?;
                write_json_response(&mut client, "200 OK", &body)
            }
            None => write_json_response(
                &mut client,
                "500 Internal Server Error",
                &json!({"error": "erasure failed"}).to_string(),
            ),
        };
    }

    // Intercept LLM wire APIs with strict fail-open safety!
    let is_llm_endpoint = req.method == "POST"
        && (effective_path.starts_with("/v1/messages")
            || effective_path.starts_with("/v1/chat/completions")
            || effective_path.starts_with("/v1/responses"));

    let is_ephemeral = find_header_ci(&req.headers, "x-lattice-ephemeral")
        .map(|v| {
            let l = v.trim().to_ascii_lowercase();
            l == "1" || l == "true" || l == "yes"
        })
        .unwrap_or(false);

    let outbound_body = if is_llm_endpoint {
        match intercept_llm_payload(
            &effective_path,
            &namespace,
            idempotency_key.as_deref(),
            is_ephemeral,
            &req.body,
            &state,
        ) {
            Some(transformed) => transformed,
            None => {
                if let Ok(mut st) = state.lock() {
                    st.stats.fail_open_passthroughs += 1;
                }
                req.body.clone()
            }
        }
    } else {
        req.body.clone()
    };

    let sent_bytes = outbound_body.len();

    // Forward upstream using stripped `effective_path` (so `/ns/<ns>/v1/messages` -> `/v1/messages`).
    match forward_upstream(
        upstream_base,
        &req.method,
        &effective_path,
        &req.headers,
        &outbound_body,
        &mut client,
    ) {
        Ok(Some(resp_body)) => {
            // Feed authoritative provider `usage` telemetry back into Layer 7 calibrator!
            if is_llm_endpoint {
                if let Ok(resp_json) = serde_json::from_slice::<Value>(&resp_body) {
                    if let Some(usage) = extract_api_usage(&resp_json) {
                        if let Ok(mut st) = state.lock() {
                            if let Ok(bucket) = st.bucket_mut(&namespace) {
                                bucket.engine.report_api_usage(sent_bytes, usage);
                                let bpt = bucket.engine.bytes_per_token();
                                let total_in = usage.input_tokens
                                    + usage.cache_read_tokens
                                    + usage.cache_creation_tokens;
                                st.stats.upstream_prompt_tokens += total_in as u64;
                                st.stats.upstream_cached_tokens += usage.cache_read_tokens as u64;
                                st.stats.calibrated_bytes_per_token = bpt;
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        Ok(None) => Ok(()), // SSE streaming already forwarded directly to client.
        Err(err) => {
            let err_body = json!({
                "error": {
                    "type": "lattice_proxy_upstream_error",
                    "message": err.to_string()
                }
            })
            .to_string();
            write_json_response(&mut client, "502 Bad Gateway", &err_body)
        }
    }
}

/// Prefix-safe live-zone wire payload transformer supporting Anthropic `/v1/messages`,
/// OpenAI/DeepSeek `/v1/chat/completions`, and OpenAI `/v1/responses`, with multi-tenant
/// namespace isolation and SHA-256 request idempotency deduplication.
/// Returns `None` on any parse error (fail-open!).
fn intercept_llm_payload(
    path: &str,
    namespace: &str,
    idempotency_key: Option<&str>,
    is_ephemeral: bool,
    raw_body: &[u8],
    state: &Arc<Mutex<ProxyState>>,
) -> Option<Vec<u8>> {
    let mut st = state.lock().ok()?;

    // SHA-256 request idempotency guard: replay exact transformed bytes without double-counting
    // or re-archiving on client retry!
    let idem_cache_key = idempotency_key.map(|k| {
        let body_hash = MerkleStore::hash_bytes(raw_body).0;
        format!("idem:{k}:{body_hash}")
    });
    if let Some(ref ikey) = idem_cache_key {
        let cached = st
            .bucket_mut(namespace)
            .ok()
            .and_then(|b| b.idempotency_cache.get(ikey).cloned());
        if let Some(bytes) = cached {
            st.stats.idempotent_replays += 1;
            return Some(bytes);
        }
    }

    let mut json_val: Value = serde_json::from_slice(raw_body).ok()?;
    let obj = json_val.as_object_mut()?;

    st.stats.requests_intercepted += 1;

    // Extract latest user query hint for signal-preserving structural crushing.
    let query_hint = extract_latest_user_query(obj);
    let mut hoisted_notes: Vec<String> = Vec::new();
    let mut delta = ProxyStats::default();

    let inject_salt = st.inject_cache_salt;
    let salt_secret = st.cache_salt_secret.clone();
    let default_model_id = st.model.model_id.clone();
    let chunk_block_tokens = st.model.pricing.cache_block_tokens.max(1);
    let min_prefix_tokens = st.model.pricing.min_cache_prefix_tokens;

    let model_id = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&default_model_id)
        .to_string();
    let derived_salt = hmac_sha256_hex(&salt_secret, format!("{namespace}|{model_id}").as_bytes());
    let mut zone0_hash_short = String::from("000000000000");

    {
        let bucket = st.bucket_mut(namespace).ok()?;

        // 1. Zone-0 Volatile Prefix Alignment (`system` for Anthropic, leading `system`/`developer`
        //    message for OpenAI Chat, `instructions` for OpenAI Responses).
        if path.starts_with("/v1/messages") {
            if let Some(sys_val) = obj.get_mut("system") {
                stabilize_anthropic_system(sys_val, bucket, &mut delta, &mut hoisted_notes);
                zone0_hash_short = MerkleStore::hash_bytes(sys_val.to_string().as_bytes())
                    .short()
                    .to_string();
            }
        } else if path.starts_with("/v1/responses") {
            if let Some(instr) = obj
                .get("instructions")
                .and_then(Value::as_str)
                .map(ToString::to_string)
            {
                let stab = bucket.engine.prefix_aligner_mut().stabilize_zone0(&instr, true);
                zone0_hash_short = MerkleStore::hash_bytes(stab.stabilized_text.as_bytes())
                    .short()
                    .to_string();
                if stab.volatile_count > 0 {
                    delta.volatile_zone0_hoists += stab.volatile_count as u64;
                    obj.insert("instructions".to_string(), Value::String(stab.stabilized_text));
                    if let Some(tail) = bucket.engine.prefix_aligner_mut().render_hoisted_tail() {
                        hoisted_notes.push(tail);
                    }
                }
            }
        } else if let Some(msgs) = obj.get_mut("messages").and_then(Value::as_array_mut) {
            if let Some(first) = msgs.first_mut() {
                let role = first.get("role").and_then(Value::as_str).unwrap_or("");
                if role == "system" || role == "developer" {
                    if let Some(sys_str) =
                        first.get("content").and_then(Value::as_str).map(ToString::to_string)
                    {
                        let stab =
                            bucket.engine.prefix_aligner_mut().stabilize_zone0(&sys_str, true);
                        zone0_hash_short = MerkleStore::hash_bytes(stab.stabilized_text.as_bytes())
                            .short()
                            .to_string();
                        if stab.volatile_count > 0 {
                            delta.volatile_zone0_hoists += stab.volatile_count as u64;
                            if let Some(mobj) = first.as_object_mut() {
                                mobj.insert(
                                    "content".to_string(),
                                    Value::String(stab.stabilized_text),
                                );
                            }
                            if let Some(tail) =
                                bucket.engine.prefix_aligner_mut().render_hoisted_tail()
                            {
                                hoisted_notes.push(tail);
                            }
                        }
                    }
                }
            }
        }

        // 2. Memoized Live-Zone Structural Crushing across `messages` (or `input` for `/v1/responses`).
        if let Some(msgs) = obj.get_mut("messages").and_then(Value::as_array_mut) {
            // Build `tool_use_id -> tool_name` lookup so Anthropic `tool_result` blocks know the
            // real calling tool (e.g. `read_file` / `Read` vs `web_fetch`) instead of `"tool_result"`.
            let mut tool_use_names: HashMap<String, String> = HashMap::new();
            for msg in msgs.iter() {
                if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
                    for blk in blocks {
                        if blk.get("type").and_then(Value::as_str) == Some("tool_use") {
                            if let (Some(id), Some(name)) = (
                                blk.get("id").and_then(Value::as_str),
                                blk.get("name").and_then(Value::as_str),
                            ) {
                                tool_use_names.insert(id.to_string(), name.to_string());
                            }
                        }
                    }
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        if let (Some(id), Some(name)) = (
                            tc.get("id").and_then(Value::as_str),
                            tc.get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str),
                        ) {
                            tool_use_names.insert(id.to_string(), name.to_string());
                        }
                    }
                }
            }

            for msg in msgs.iter_mut() {
                let role = msg
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let resolved_tc_name = msg
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .and_then(|id| tool_use_names.get(id))
                    .cloned();
                let tool_name = msg
                    .get("name")
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
                    .or(resolved_tc_name)
                    .unwrap_or_else(|| {
                        if role == "tool" {
                            "tool_result".to_string()
                        } else {
                            "message".to_string()
                        }
                    });

                if role == "tool" || role == "user" {
                    if let Some(content) = msg.get_mut("content") {
                        compress_content_value(
                            content,
                            &tool_name,
                            role == "tool",
                            query_hint.as_deref(),
                            &tool_use_names,
                            bucket,
                            &mut delta,
                        );
                    }
                }
            }

            // Append hoisted Zone-0 volatile runtime bindings to trailing user message (Zone 3) so
            // the model keeps 100% live visibility of timestamps/UUIDs with ZERO Zone-0 cache bust!
            if !hoisted_notes.is_empty() {
                let note_block = format!("\n[LATTICE_ZONE3_HOIST]\n{}", hoisted_notes.join("\n"));
                if let Some(last_user) = msgs
                    .iter_mut()
                    .rev()
                    .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
                {
                    append_text_to_message(last_user, &note_block);
                }
            }
        } else if let Some(input_arr) = obj.get_mut("input").and_then(Value::as_array_mut) {
            let mut call_names: HashMap<String, String> = HashMap::new();
            for item in input_arr.iter() {
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    if let (Some(cid), Some(name)) = (
                        item.get("call_id").and_then(Value::as_str),
                        item.get("name").and_then(Value::as_str),
                    ) {
                        call_names.insert(cid.to_string(), name.to_string());
                    }
                }
            }
            for item in input_arr.iter_mut() {
                let item_type = item
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if item_type == "function_call_output" {
                    let resolved_name = item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .and_then(|id| call_names.get(id))
                        .map(String::as_str)
                        .unwrap_or("function_call_output")
                        .to_string();
                    if let Some(output_val) = item.get_mut("output") {
                        compress_content_value(
                            output_val,
                            &resolved_name,
                            true,
                            query_hint.as_deref(),
                            &call_names,
                            bucket,
                            &mut delta,
                        );
                    }
                } else if let Some(content) = item.get_mut("content") {
                    compress_content_value(
                        content,
                        "input",
                        false,
                        query_hint.as_deref(),
                        &call_names,
                        bucket,
                        &mut delta,
                    );
                }
            }
            // Append hoisted Zone-0 bindings to trailing user item on `/v1/responses` as well!
            if !hoisted_notes.is_empty() {
                let note_block = format!("\n[LATTICE_ZONE3_HOIST]\n{}", hoisted_notes.join("\n"));
                if let Some(last_user) = input_arr
                    .iter_mut()
                    .rev()
                    .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
                {
                    append_text_to_message(last_user, &note_block);
                }
            }
        }

        // 3. Wire-Level Rolling Chunk-Chain Diagnostics (LMCache chunk_size visibility).
        let msg_hashes = extract_wire_message_hashes(obj);
        let total_wire_toks: usize = msg_hashes.iter().map(|(_, t)| *t).sum();
        let curr_chain = compute_rolling_chunk_chain(
            &msg_hashes,
            if chunk_block_tokens > 1 {
                chunk_block_tokens
            } else {
                256
            },
            &derived_salt,
        );
        if !bucket.last_msg_hashes.is_empty() && total_wire_toks > 0 {
            let mut raw_shared = 0usize;
            for (a, b) in bucket.last_msg_hashes.iter().zip(msg_hashes.iter()) {
                if a.0 == b.0 {
                    raw_shared += b.1;
                } else {
                    break;
                }
            }
            let report = diff_rolling_chunk_chains(
                &bucket.last_chunk_chain,
                &curr_chain,
                raw_shared,
                if chunk_block_tokens > 1 {
                    chunk_block_tokens
                } else {
                    256
                },
                min_prefix_tokens,
            );
            delta.proxy_chunk_bleed_tokens += report.chunk_boundary_bleed_tokens as u64;
            delta.proxy_chunk_hit_ratio_est =
                (report.effective_hit_tokens as f64 / total_wire_toks as f64).clamp(0.0, 1.0);
        }
        bucket.last_msg_hashes = msg_hashes;
        bucket.last_chunk_chain = curr_chain;

        // 4. CVE-2025-46570 Multi-Tenant `cache_salt` & LMCache `kv_transfer_params` Hygiene.
        if inject_salt {
            // Always overwrite/strip untrusted client-supplied `cache_salt`!
            obj.insert("cache_salt".to_string(), Value::String(derived_salt.clone()));
            delta.cache_salts_injected += 1;

            let kv_params = obj
                .entry("kv_transfer_params".to_string())
                .or_insert_with(|| Value::Object(serde_json::Map::new()));
            if !kv_params.is_object() {
                *kv_params = Value::Object(serde_json::Map::new());
            }
            if let Some(kv_map) = kv_params.as_object_mut() {
                kv_map.insert(
                    "lmcache.tag.lattice_ns".to_string(),
                    Value::String(namespace.to_string()),
                );
                kv_map.insert(
                    "lmcache.tag.zone0_hash".to_string(),
                    Value::String(zone0_hash_short),
                );
                // Prevent poisoned/quarantined or one-shot ephemeral requests from polluting L1/L2 KV!
                if delta.injections_quarantined > 0 || is_ephemeral {
                    kv_map.insert("lmcache.skip_save".to_string(), Value::Bool(true));
                    delta.skip_save_guards += 1;
                }
            }
        }

        // 5. v0.0.10 Frontier Thinking & Protocol Hygiene (GLM-5.3/5.4, DeepSeek-V3.2/V4.1, MiniMax M4):
        // - GLM-5.3/5.4 (`requires_forced_thinking`): passing `thinking.type = "disabled"` throws HTTP 400;
        //   safely rewrite to `thinking.type = "enabled"` + `reasoning_effort = "low"`.
        if st.model.pricing.requires_forced_thinking {
            let disabled = obj
                .get("thinking")
                .and_then(|t| t.get("type"))
                .and_then(Value::as_str)
                .is_some_and(|s| s.eq_ignore_ascii_case("disabled"));
            if disabled {
                if let Some(t_obj) = obj.get_mut("thinking").and_then(Value::as_object_mut) {
                    t_obj.insert("type".to_string(), Value::String("enabled".to_string()));
                }
                obj.entry("reasoning_effort".to_string())
                    .or_insert_with(|| Value::String("low".to_string()));
            }
        }
        // - DeepSeek thinking mode rejects `temperature`, `presence_penalty`, `frequency_penalty`.
        if st.model.provider == ProviderKind::DeepSeekV32 {
            let thinking_on = obj
                .get("thinking")
                .and_then(|t| t.get("type"))
                .and_then(Value::as_str)
                .is_some_and(|s| s.eq_ignore_ascii_case("enabled"))
                || obj.get("reasoning_effort").is_some();
            if thinking_on {
                obj.remove("temperature");
                obj.remove("presence_penalty");
                obj.remove("frequency_penalty");
            }
        }
        // - MiniMax / MFlashKV OpenAI-compatible wire format: preserve `reasoning_split: true` so
        //   interleaved thinking stays cleanly separated in `reasoning_details` instead of polluting `content`.
        if matches!(
            st.model.provider,
            ProviderKind::MiniMax | ProviderKind::MFlashKv
        ) && !path.contains("/messages")
        {
            obj.entry("reasoning_split".to_string())
                .or_insert(Value::Bool(true));
        }
    }

    st.stats.blocks_crushed += delta.blocks_crushed;
    st.stats.frozen_cache_replays += delta.frozen_cache_replays;
    st.stats.volatile_zone0_hoists += delta.volatile_zone0_hoists;
    st.stats.tokens_in_raw += delta.tokens_in_raw;
    st.stats.tokens_out_compressed += delta.tokens_out_compressed;
    st.stats.tokens_saved += delta.tokens_saved;
    st.stats.injections_quarantined += delta.injections_quarantined;
    st.stats.cache_salts_injected += delta.cache_salts_injected;
    st.stats.skip_save_guards += delta.skip_save_guards;
    st.stats.proxy_chunk_bleed_tokens += delta.proxy_chunk_bleed_tokens;
    if delta.proxy_chunk_hit_ratio_est > 0.0 || st.stats.requests_intercepted > 1 {
        st.stats.proxy_chunk_hit_ratio_est = delta.proxy_chunk_hit_ratio_est;
    }
    st.stats.namespaces_active = st.namespaces_active();

    let encoded = serde_json::to_vec(&json_val).ok()?;
    if let Some(ikey) = idem_cache_key {
        if let Ok(bucket) = st.bucket_mut(namespace) {
            bucket.idempotency_cache.insert(ikey, encoded.clone());
        }
    }
    Some(encoded)
}

fn stabilize_anthropic_system(
    sys_val: &mut Value,
    bucket: &mut NamespaceBucket,
    delta: &mut ProxyStats,
    hoisted_notes: &mut Vec<String>,
) {
    match sys_val {
        Value::String(s) => {
            let stab = bucket.engine.prefix_aligner_mut().stabilize_zone0(s, true);
            if stab.volatile_count > 0 {
                delta.volatile_zone0_hoists += stab.volatile_count as u64;
                *s = stab.stabilized_text;
                if let Some(tail) = bucket.engine.prefix_aligner_mut().render_hoisted_tail() {
                    hoisted_notes.push(tail);
                }
            }
        }
        Value::Array(blocks) => {
            let text_indices: Vec<usize> = blocks
                .iter()
                .enumerate()
                .filter_map(|(idx, blk)| {
                    (blk.get("type").and_then(Value::as_str) == Some("text")
                        && blk.get("text").and_then(Value::as_str).is_some())
                    .then_some(idx)
                })
                .collect();
            let raw_texts: Vec<String> = text_indices
                .iter()
                .filter_map(|&idx| {
                    blocks[idx]
                        .get("text")
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                })
                .collect();
            let raw_refs: Vec<&str> = raw_texts.iter().map(String::as_str).collect();
            let (stabilized_blocks, bindings) = bucket
                .engine
                .prefix_aligner_mut()
                .stabilize_zone0_blocks(&raw_refs, true);
            if !bindings.is_empty() {
                delta.volatile_zone0_hoists += bindings.len() as u64;
                for (blk_idx, stab_text) in text_indices.into_iter().zip(stabilized_blocks) {
                    if let Some(bobj) = blocks[blk_idx].as_object_mut() {
                        bobj.insert("text".to_string(), Value::String(stab_text));
                    }
                }
                if let Some(tail) = bucket.engine.prefix_aligner_mut().render_hoisted_tail() {
                    hoisted_notes.push(tail);
                }
            }
        }
        _ => {}
    }
}

fn compress_content_value(
    content: &mut Value,
    tool_name: &str,
    always_try: bool,
    query_hint: Option<&str>,
    tool_use_names: &HashMap<String, String>,
    bucket: &mut NamespaceBucket,
    delta: &mut ProxyStats,
) {
    match content {
        Value::String(text) => {
            // Wire-level zero-LLM prompt-injection quarantine on incoming tool outputs (`tool_result` /
            // `role: "tool"` / `function_call_output`) BEFORE any LLM sees untrusted instructions!
            if always_try && !is_trusted_local_workspace_tool(tool_name) {
                let screening = crate::features::screen_security_hazards(text);
                if screening.is_prompt_injection {
                    let orig_toks = estimate_tokens_fast(text, bucket.engine.bytes_per_token());
                    let hash = bucket
                        .engine
                        .archive_raw_payload(text)
                        .unwrap_or_else(|_| MerkleStore::hash_bytes(text.as_bytes()));
                    let replacement = format!(
                        "[LATTICE_QUARANTINED ref={} tool={} signals={}] External payload blocked by zero-LLM prompt-injection guard. Forensics: GET /lattice/artifact/{}",
                        hash,
                        tool_name,
                        screening.matched_signals.join(","),
                        hash.0
                    );
                    let out_toks =
                        estimate_tokens_fast(&replacement, bucket.engine.bytes_per_token());
                    delta.tokens_in_raw += orig_toks as u64;
                    delta.tokens_out_compressed += out_toks as u64;
                    delta.tokens_saved += orig_toks.saturating_sub(out_toks) as u64;
                    delta.injections_quarantined += 1;
                    *text = replacement;
                    return;
                }
            }
            if text.len() < 384 || (!always_try && text.len() < 1024) {
                let toks = estimate_tokens_fast(text, bucket.engine.bytes_per_token());
                delta.tokens_in_raw += toks as u64;
                delta.tokens_out_compressed += toks as u64;
                return;
            }
            if let Some(replaced) = memoized_crush_text(text, tool_name, query_hint, bucket, delta)
            {
                *text = replaced;
            }
        }
        Value::Array(blocks) => {
            for blk in blocks.iter_mut() {
                let btype = blk
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if btype == "tool_result" {
                    let resolved = blk
                        .get("tool_use_id")
                        .and_then(Value::as_str)
                        .and_then(|id| tool_use_names.get(id))
                        .map(String::as_str)
                        .unwrap_or("tool_result")
                        .to_string();
                    if let Some(inner) = blk.get_mut("content") {
                        compress_content_value(
                            inner,
                            &resolved,
                            true,
                            query_hint,
                            tool_use_names,
                            bucket,
                            delta,
                        );
                    }
                } else if btype == "text" {
                    if let Some(txt_val) = blk.get_mut("text") {
                        compress_content_value(
                            txt_val,
                            tool_name,
                            always_try,
                            query_hint,
                            tool_use_names,
                            bucket,
                            delta,
                        );
                    }
                }
            }
        }
        _ => {}
    }
}

/// Runs deterministic live-zone compression with `sha256(raw) -> frozen_crushed` memoization so
/// previously seen historical blocks replay 100% byte-identically (Byte-Faithful Frozen Prefix!).
fn memoized_crush_text(
    raw: &str,
    tool_name: &str,
    query_hint: Option<&str>,
    bucket: &mut NamespaceBucket,
    delta: &mut ProxyStats,
) -> Option<String> {
    let raw_hash = MerkleStore::hash_bytes(raw.as_bytes()).0;
    if let Some((cached_text, orig_toks, out_toks)) = bucket.frozen_transform_cache.get(&raw_hash) {
        delta.frozen_cache_replays += 1;
        delta.tokens_in_raw += *orig_toks as u64;
        delta.tokens_out_compressed += *out_toks as u64;
        delta.tokens_saved += orig_toks.saturating_sub(*out_toks) as u64;
        return Some(cached_text.clone());
    }

    match bucket
        .engine
        .compress_payload(tool_name, raw, query_hint, false)
    {
        Ok(rep) => {
            delta.tokens_in_raw += rep.original_tokens as u64;
            delta.tokens_out_compressed += rep.output_tokens as u64;
            if rep.was_crushed {
                delta.blocks_crushed += 1;
                delta.tokens_saved += rep.tokens_saved as u64;
                bucket.frozen_transform_cache.insert(
                    raw_hash,
                    (rep.output_text.clone(), rep.original_tokens, rep.output_tokens),
                );
                Some(rep.output_text)
            } else {
                None
            }
        }
        Err(_) => None,
    }
}

fn is_trusted_local_workspace_tool(tool_name: &str) -> bool {
    crate::types::ToolCapabilities::classify(tool_name, &[]).is_trusted_local_workspace()
}

fn find_header_ci<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn sanitize_proxy_namespace(raw: &str) -> String {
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

/// Resolves `(namespace, stripped_upstream_path)` from `/ns/<ns>/...` prefix or `x-lattice-namespace`.
fn resolve_namespace_and_path(path: &str, headers: &[(String, String)]) -> (String, String) {
    if let Some(rest) = path.strip_prefix("/ns/") {
        if let Some((raw_ns, tail)) = rest.split_once('/') {
            let ns = sanitize_proxy_namespace(raw_ns);
            return (ns, format!("/{tail}"));
        }
    }
    let ns = find_header_ci(headers, "x-lattice-namespace")
        .map(sanitize_proxy_namespace)
        .unwrap_or_else(|| "default".to_string());
    (ns, path.to_string())
}

fn extract_latest_user_query(obj: &serde_json::Map<String, Value>) -> Option<String> {
    let items = obj
        .get("messages")
        .or_else(|| obj.get("input"))
        .and_then(Value::as_array)?;
    for msg in items.iter().rev() {
        if msg.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        match msg.get("content") {
            Some(Value::String(s)) if !s.trim().is_empty() => return Some(s.clone()),
            Some(Value::Array(arr)) => {
                for blk in arr {
                    let btype = blk.get("type").and_then(Value::as_str);
                    if btype == Some("text") || btype == Some("input_text") {
                        if let Some(t) = blk.get("text").and_then(Value::as_str) {
                            if !t.trim().is_empty() {
                                return Some(t.to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn append_text_to_message(msg: &mut Value, suffix: &str) {
    let Some(obj) = msg.as_object_mut() else {
        return;
    };
    match obj.get_mut("content") {
        Some(Value::String(s)) => s.push_str(suffix),
        Some(Value::Array(arr)) => {
            arr.push(json!({ "type": "text", "text": suffix.trim_start() }));
        }
        _ => {}
    }
}

/// Parses Anthropic (`input_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`)
/// OR OpenAI/DeepSeek (`prompt_tokens`, `prompt_tokens_details.cached_tokens`) usage blocks.
pub fn extract_api_usage(resp_json: &Value) -> Option<ApiUsageReport> {
    let usage = resp_json.get("usage")?;
    let output_tokens = usage
        .get("output_tokens")
        .or_else(|| usage.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;

    if let Some(in_toks) = usage.get("input_tokens").and_then(Value::as_u64) {
        let cache_read = usage
            .get("cache_read_input_tokens")
            .and_then(Value::as_u64)
            .or_else(|| {
                usage
                    .get("input_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(Value::as_u64)
            })
            .unwrap_or(0) as usize;
        let cache_create = usage
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        return Some(ApiUsageReport {
            input_tokens: in_toks as usize,
            cache_read_tokens: cache_read,
            cache_creation_tokens: cache_create,
            output_tokens,
        });
    }

    if let Some(prompt_toks) = usage.get("prompt_tokens").and_then(Value::as_u64) {
        let cached = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
            .or_else(|| usage.get("prompt_cache_hit_tokens").and_then(Value::as_u64))
            .unwrap_or(0) as usize;
        let uncached = (prompt_toks as usize).saturating_sub(cached);
        return Some(ApiUsageReport {
            input_tokens: uncached,
            cache_read_tokens: cached,
            cache_creation_tokens: 0,
            output_tokens,
        });
    }

    None
}

fn estimate_tokens_fast(text: &str, bpt: f64) -> usize {
    ((text.len() as f64) / bpt.max(1.0)).ceil() as usize
}

/// Extracts canonical `(sha256_hex, immutable_chunk_units)` tuples across system + message entries
/// for wire-level LMCache rolling chunk-chain telemetry (immune to client `bytes_per_token` EMA drift).
fn extract_wire_message_hashes(obj: &serde_json::Map<String, Value>) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    if let Some(sys) = obj.get("system") {
        let s = sys.to_string();
        out.push((MerkleStore::hash_bytes(s.as_bytes()).0, (s.len() / 4).max(1)));
    }
    if let Some(instr) = obj.get("instructions") {
        let s = instr.to_string();
        out.push((MerkleStore::hash_bytes(s.as_bytes()).0, (s.len() / 4).max(1)));
    }
    if let Some(msgs) = obj.get("messages").and_then(Value::as_array) {
        for m in msgs {
            let s = m.to_string();
            out.push((MerkleStore::hash_bytes(s.as_bytes()).0, (s.len() / 4).max(1)));
        }
    } else if let Some(inputs) = obj.get("input").and_then(Value::as_array) {
        for item in inputs {
            let s = item.to_string();
            out.push((MerkleStore::hash_bytes(s.as_bytes()).0, (s.len() / 4).max(1)));
        }
    }
    out
}

/// Fail-open advisory `POST /evict` broadcast to an operator's `lmcache.v1.api_server`
/// triggered atomically when `POST /lattice/forget` scrubs secrets/PII (10th erasure layer).
fn post_lmcache_controller_evict(
    controller_url: &str,
    namespace: &str,
    cache_salt: &str,
    erased_artifacts: &[String],
) -> bool {
    let trimmed = controller_url.trim().trim_end_matches('/');
    let Some(rest) = trimmed.strip_prefix("http://") else {
        return false;
    };
    let (host_port, base_prefix) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let connect_addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    let Ok(mut stream) = TcpStream::connect(&connect_addr) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));

    let payload = json!({
        "instance_id": "lattice-proxy",
        "namespace": namespace,
        "cache_salt": cache_salt,
        "erased_artifacts": erased_artifacts,
        "reason": "lattice_forget_semantic"
    })
    .to_string();
    let req = format!(
        "POST {base_prefix}/evict HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    if stream.write_all(req.as_bytes()).is_err() || stream.flush().is_err() {
        return false;
    }
    let mut buf = [0u8; 64];
    let _ = stream.read(&mut buf);
    true
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(None);
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();

    let mut headers = Vec::new();
    let mut content_length: usize = 0;
    let mut is_chunked = false;

    loop {
        let mut line = String::new();
        let read_n = reader.read_line(&mut line)?;
        if read_n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_string();
            let val = v.trim().to_string();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = val.parse::<usize>().unwrap_or(0);
            }
            if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
            headers.push((key, val));
        }
    }

    const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB hard DoS ceiling
    let body = if is_chunked {
        read_chunked_body(&mut reader, MAX_HTTP_BODY_BYTES)?
    } else if content_length > MAX_HTTP_BODY_BYTES {
        return Err(crate::error::LatticeError::ProtocolViolation(format!(
            "HTTP Content-Length {content_length} exceeds max {MAX_HTTP_BODY_BYTES} bytes"
        )));
    } else if content_length > 0 {
        let mut buf = vec![0u8; content_length];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        Vec::new()
    };

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line)? == 0 {
            break;
        }
        let hex_part = size_line.trim().split(';').next().unwrap_or("0");
        let chunk_len = usize::from_str_radix(hex_part, 16).unwrap_or(0);
        if chunk_len == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer);
            break;
        }
        if out.len().saturating_add(chunk_len) > max_bytes {
            return Err(crate::error::LatticeError::ProtocolViolation(format!(
                "HTTP chunked body exceeds max {max_bytes} bytes"
            )));
        }
        let mut buf = vec![0u8; chunk_len];
        reader.read_exact(&mut buf)?;
        out.extend_from_slice(&buf);
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf);
    }
    Ok(out)
}

fn write_json_response(client: &mut TcpStream, status: &str, body: &str) -> Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    client.write_all(resp.as_bytes())?;
    client.flush()?;
    Ok(())
}

fn write_text_response(client: &mut TcpStream, status: &str, body: &str) -> Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    client.write_all(resp.as_bytes())?;
    client.flush()?;
    Ok(())
}

/// Forwards an HTTP request upstream and writes the response back to `client`.
/// Returns `Ok(Some(body))` for non-streaming responses (for usage extraction),
/// or `Ok(None)` when streamed directly (SSE).
fn forward_upstream(
    upstream_base: &str,
    method: &str,
    path: &str,
    headers: &[(String, String)],
    body: &[u8],
    client: &mut TcpStream,
) -> Result<Option<Vec<u8>>> {
    if let Some(rest) = upstream_base.strip_prefix("http://") {
        forward_http_tcp(rest, method, path, headers, body, client)
    } else if upstream_base.starts_with("https://") {
        forward_https_tls(upstream_base, method, path, headers, body, client)
    } else {
        Err(LatticeError::ProtocolViolation(format!(
            "unsupported upstream URL scheme: {upstream_base}"
        )))
    }
}

fn forward_http_tcp(
    host_and_prefix: &str,
    method: &str,
    path: &str,
    headers: &[(String, String)],
    body: &[u8],
    client: &mut TcpStream,
) -> Result<Option<Vec<u8>>> {
    let (host_port, base_prefix) = match host_and_prefix.find('/') {
        Some(idx) => (&host_and_prefix[..idx], &host_and_prefix[idx..]),
        None => (host_and_prefix, ""),
    };
    let connect_addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };

    let mut upstream = TcpStream::connect(&connect_addr)?;
    let _ = upstream.set_read_timeout(Some(Duration::from_secs(120)));
    let _ = upstream.set_write_timeout(Some(Duration::from_secs(30)));

    let full_path = format!("{base_prefix}{path}");
    let mut wire = format!("{method} {full_path} HTTP/1.1\r\nHost: {host_port}\r\n");
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("host")
            || k.eq_ignore_ascii_case("content-length")
            || k.eq_ignore_ascii_case("transfer-encoding")
            || k.eq_ignore_ascii_case("connection")
            || k.eq_ignore_ascii_case("accept-encoding")
        {
            continue;
        }
        wire.push_str(&format!("{k}: {v}\r\n"));
    }
    wire.push_str("Accept-Encoding: identity\r\n");
    wire.push_str(&format!("Content-Length: {}\r\n", body.len()));
    wire.push_str("Connection: close\r\n\r\n");

    upstream.write_all(wire.as_bytes())?;
    upstream.write_all(body)?;
    upstream.flush()?;

    let mut reader = BufReader::new(upstream);
    let mut status_line = String::new();
    if reader.read_line(&mut status_line)? == 0 {
        return Err(LatticeError::ProtocolViolation(
            "empty response from upstream".to_string(),
        ));
    }

    let mut resp_headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut is_sse = false;

    loop {
        let mut hline = String::new();
        let n = reader.read_line(&mut hline)?;
        if n == 0 || hline == "\r\n" || hline == "\n" {
            break;
        }
        if let Some((k, v)) = hline.split_once(':') {
            let key = k.trim().to_string();
            let val = v.trim().to_string();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = val.parse::<usize>().ok();
            }
            if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
            if key.eq_ignore_ascii_case("content-type")
                && val.to_ascii_lowercase().contains("text/event-stream")
            {
                is_sse = true;
            }
            resp_headers.push((key, val));
        }
    }

    // Stream SSE events transparently without buffering!
    if is_sse {
        client.write_all(status_line.as_bytes())?;
        for (k, v) in &resp_headers {
            if !k.eq_ignore_ascii_case("connection") {
                client.write_all(format!("{k}: {v}\r\n").as_bytes())?;
            }
        }
        client.write_all(b"Connection: close\r\n\r\n")?;
        client.flush()?;
        let mut buf = [0u8; 4096];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            client.write_all(&buf[..n])?;
            client.flush()?;
        }
        return Ok(None);
    }

    let resp_body = if is_chunked {
        read_chunked_body(&mut reader, 64 * 1024 * 1024)?
    } else if let Some(cl) = content_length {
        let mut buf = vec![0u8; cl];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        buf
    };

    let resp = HttpResponse {
        status_line,
        headers: resp_headers,
        body: resp_body,
    };
    write_upstream_response(client, &resp)?;
    Ok(Some(resp.body))
}

fn forward_https_tls(
    upstream_base: &str,
    method: &str,
    path: &str,
    headers: &[(String, String)],
    body: &[u8],
    client: &mut TcpStream,
) -> Result<Option<Vec<u8>>> {
    let url = format!("{upstream_base}{path}");
    let mut cmd = Command::new("curl");
    cmd.arg("--silent")
        .arg("--show-error")
        .arg("--no-buffer")
        .arg("--include")
        .arg("--http1.1")
        .arg("-X")
        .arg(method);

    for (k, v) in headers {
        if k.eq_ignore_ascii_case("host")
            || k.eq_ignore_ascii_case("content-length")
            || k.eq_ignore_ascii_case("transfer-encoding")
            || k.eq_ignore_ascii_case("connection")
            || k.eq_ignore_ascii_case("accept-encoding")
        {
            continue;
        }
        cmd.arg("-H").arg(format!("{k}: {v}"));
    }
    cmd.arg("-H").arg("Accept-Encoding: identity");
    if !body.is_empty() {
        cmd.arg("--data-binary").arg("@-");
    }
    cmd.arg("--").arg(&url);

    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn()?;
    if !body.is_empty() {
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(body)?;
        }
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        let err_msg = String::from_utf8_lossy(&output.stderr).to_string();
        return Err(LatticeError::ProtocolViolation(format!(
            "HTTPS upstream transport failed: {err_msg}"
        )));
    }

    let raw = output.stdout;
    // Strip optional `100 Continue` header block if present.
    let mut slice: &[u8] = &raw;
    while slice.starts_with(b"HTTP/1.1 100") {
        if let Some(pos) = find_double_crlf(slice) {
            slice = &slice[pos + 4..];
        } else {
            break;
        }
    }

    let Some(split_pos) = find_double_crlf(slice) else {
        return Err(LatticeError::ProtocolViolation(
            "malformed HTTP response from HTTPS upstream".to_string(),
        ));
    };
    let head_str = String::from_utf8_lossy(&slice[..split_pos]);
    let resp_body = slice[split_pos + 4..].to_vec();

    let mut lines = head_str.lines();
    let status_line = format!("{}\r\n", lines.next().unwrap_or("HTTP/1.1 200 OK").trim());
    let mut resp_headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            resp_headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }

    let resp = HttpResponse {
        status_line,
        headers: resp_headers,
        body: resp_body,
    };
    write_upstream_response(client, &resp)?;
    Ok(Some(resp.body))
}

fn find_double_crlf(bytes: &[u8]) -> Option<usize> {
    bytes.windows(4).position(|w| w == b"\r\n\r\n")
}

fn write_upstream_response(client: &mut TcpStream, resp: &HttpResponse) -> Result<()> {
    client.write_all(resp.status_line.as_bytes())?;
    for (k, v) in &resp.headers {
        if k.eq_ignore_ascii_case("transfer-encoding")
            || k.eq_ignore_ascii_case("content-length")
            || k.eq_ignore_ascii_case("connection")
        {
            continue;
        }
        client.write_all(format!("{k}: {v}\r\n").as_bytes())?;
    }
    client.write_all(format!("Content-Length: {}\r\n", resp.body.len()).as_bytes())?;
    client.write_all(b"Connection: close\r\n\r\n")?;
    client.write_all(&resp.body)?;
    client.flush()?;
    Ok(())
}
