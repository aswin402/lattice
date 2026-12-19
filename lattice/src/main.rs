use anyhow::Result;
use clap::{Parser, Subcommand};
use lattice::bench::{
    built_in_sample_trace_jsonl, evaluate_trace_file, evaluate_trace_jsonl, format_results_table,
    format_trace_eval_report, generate_all_workloads, probe_live_http_endpoint,
    run_ablation_suite, run_full_benchmark_suite, run_lattice_on_workload,
};
use lattice::features::{StreamRuleSpec, SubagentAccessMode, SubagentHandoff};
use lattice::server::{LatticeProxy, McpServer, ProxyConfig};
use lattice::store::{CatalogEntry, MerkleStore};
use lattice::{
    AblationConfig, HarnessToolCall, HarnessToolOutput, LatticeEngine, ModelSpec, ResourceKey,
    ToolEffect, TurnEvent,
};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "lattice",
    version = env!("CARGO_PKG_VERSION"),
    about = "LATTICE: Universal Zero-LLM Mathematical Context Management Engine, MCP Server & HTTP Proxy"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run full 26-workload x 17-strategy benchmark arena (LATTICE v0.0.11 vs v0.0.10..v0.0.1 vs 7 baselines)
    Bench {
        /// Emit raw JSON report in addition to summary table
        #[arg(long)]
        json: bool,
    },
    /// Run controlled scientific ablation study removing each mathematical layer
    Ablate {
        /// Emit raw JSON report
        #[arg(long)]
        json: bool,
    },
    /// Run adversarial stress test suite (W6) and inspect live mathematical telemetry
    Stress,
    /// Exercise every LATTICE context tool (Merkle fetch, FTS5 search, BM25 tool router, TTSR, RepoMap, DAG branch/rewind, Subagent isolation)
    DemoTools,
    /// Run drop-in Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio
    Mcp {
        /// Optional persistent state directory (Merkle store + DAG WAL + SQLite FTS5)
        #[arg(long)]
        state_dir: Option<PathBuf>,
        /// Target model pricing & context-window preset (anthropic-200k, openai-200k, deepseek-v4.1-flash, minimax-m4, mflashkv-1m, glm-5.4, qwen-hybrid, local-32k, portal-128k)
        #[arg(long, default_value = "anthropic-200k")]
        model: String,
        /// Maximum non-default tenant namespaces kept hot in PureLRU RAM pool before transparent disk spill
        #[arg(long, default_value_t = 256)]
        max_namespaces: usize,
    },
    /// Run drop-in local HTTP/1.1 reverse proxy for Anthropic (/v1/messages) and OpenAI/DeepSeek (/v1/chat/completions, /v1/responses)
    Proxy {
        /// Local listen address (default: 127.0.0.1:8787)
        #[arg(long, default_value = "127.0.0.1:8787")]
        listen: String,
        /// Upstream provider base URL (e.g., https://api.anthropic.com, https://api.openai.com, http://127.0.0.1:11434)
        #[arg(long, default_value = "https://api.anthropic.com")]
        upstream: String,
        /// Optional persistent state directory for lossless Merkle recovery across restarts
        #[arg(long)]
        state_dir: Option<PathBuf>,
        /// Target model pricing & context-window preset (anthropic-200k, openai-200k, deepseek-v4.1-flash, minimax-m4, mflashkv-1m, glm-5.4, qwen-hybrid, local-32k, portal-128k)
        #[arg(long, default_value = "anthropic-200k")]
        model: String,
        /// Inject proxy-derived HMAC-SHA256 `cache_salt` and `kv_transfer_params` for vLLM/LMCache/SGLang upstreams (CVE-2025-46570)
        #[arg(long, default_value_t = false)]
        inject_cache_salt: bool,
        /// Optional operator secret used to compute per-tenant HMAC-SHA256 `cache_salt`
        #[arg(long)]
        cache_salt_secret: Option<String>,
        /// Optional `lmcache.v1.api_server` HTTP base URL for fail-open `/evict` broadcasts on `/lattice/forget`
        #[arg(long)]
        lmcache_controller: Option<String>,
        /// Maximum non-default tenant namespaces kept hot in PureLRU RAM pool before transparent disk spill
        #[arg(long, default_value_t = 256)]
        max_namespaces: usize,
    },
    /// Evaluate LATTICE against a recorded OpenAI/Anthropic/SWE-bench JSONL conversation trace (or built-in sample)
    Eval {
        /// Path to a JSONL transcript or recorded API request log (uses built-in SWE-bench-style sample if omitted)
        #[arg(long)]
        trace: Option<PathBuf>,
        /// Emit raw JSON report
        #[arg(long)]
        json: bool,
        /// Optional live HTTP endpoint to probe (e.g. http://127.0.0.1:8787/v1/chat/completions)
        #[arg(long)]
        live_url: Option<String>,
        /// Model name used when --live-url is provided
        #[arg(long, default_value = "claude-sonnet-4")]
        model: String,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Bench { json: as_json } => {
            let results = run_full_benchmark_suite()?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&results)?);
            } else {
                println!("{}", format_results_table(&results));
            }
        }
        Command::Ablate { json: as_json } => {
            let results = run_ablation_suite()?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&results)?);
            } else {
                println!("{}", format_results_table(&results));
            }
        }
        Command::Stress => {
            let workloads = generate_all_workloads();
            if let Some(w6) = workloads.iter().find(|w| w.id == "W6_Adversarial") {
                let metrics = run_lattice_on_workload(
                    "LATTICE(Full)",
                    AblationConfig::default(),
                    w6,
                )?;
                println!("{}", format_results_table(&[metrics]));
            }
        }
        Command::DemoTools => {
            run_tools_demo()?;
        }
        Command::Mcp {
            state_dir,
            model,
            max_namespaces,
        } => {
            let spec = parse_model_preset(&model);
            let mut server = match state_dir {
                Some(dir) => McpServer::open_persistent(dir, spec)?,
                None => McpServer::in_memory(spec)?,
            }
            .with_max_namespaces(max_namespaces);
            server.run_stdio()?;
        }
        Command::Proxy {
            listen,
            upstream,
            state_dir,
            model,
            inject_cache_salt,
            cache_salt_secret,
            lmcache_controller,
            max_namespaces,
        } => {
            let spec = parse_model_preset(&model);
            let proxy = LatticeProxy::bind(ProxyConfig {
                listen_addr: listen,
                upstream_base_url: upstream.clone(),
                state_dir,
                model: spec,
                inject_cache_salt,
                cache_salt_secret,
                lmcache_controller_url: lmcache_controller,
                max_namespaces,
            })?;
            eprintln!(
                "LATTICE proxy v{} listening on http://{} -> {}",
                env!("CARGO_PKG_VERSION"),
                proxy.local_addr(),
                upstream
            );
            eprintln!(
                "  Health: http://{}/health  |  Stats: http://{}/lattice/stats  |  Attribution: http://{}/lattice/attribution",
                proxy.local_addr(),
                proxy.local_addr(),
                proxy.local_addr()
            );
            proxy.serve()?;
        }
        Command::Eval {
            trace,
            json: as_json,
            live_url,
            model,
        } => {
            let spec = parse_model_preset(&model);
            let sample_jsonl = built_in_sample_trace_jsonl();
            let (report, raw_jsonl) = match &trace {
                Some(path) => {
                    let raw = std::fs::read_to_string(path)?;
                    let rep = evaluate_trace_file(path, spec)?;
                    (rep, raw)
                }
                None => {
                    let rep = evaluate_trace_jsonl(
                        "builtin_swe_polyglot_sample.jsonl",
                        &sample_jsonl,
                        spec,
                    )?;
                    (rep, sample_jsonl)
                }
            };
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", format_trace_eval_report(&report));
            }
            if let Some(url) = live_url {
                let live_res = probe_live_http_endpoint(&url, &model, &raw_jsonl)?;
                println!("=== Live Endpoint Probe ===\n{}", serde_json::to_string_pretty(&live_res)?);
            }
        }
    }
    Ok(())
}

fn parse_model_preset(name: &str) -> ModelSpec {
    match name.trim().to_ascii_lowercase().as_str() {
        "openai" | "openai-200k" | "openai-128k" | "gpt-4o" | "gpt-4.1" => {
            ModelSpec::openai_200k()
        }
        "deepseek" | "deepseek-128k" | "deepseek-v3" | "deepseek-v3.2" => ModelSpec::deepseek_128k(),
        "deepseek-v4" | "deepseek-v4-pro" => ModelSpec::deepseek_v4_pro(),
        "deepseek-flash" | "deepseek-v4.1-flash" | "deepseek-v41-flash" => {
            ModelSpec::deepseek_v41_flash()
        }
        "minimax" | "minimax-m4" => ModelSpec::minimax_m4(),
        "mflashkv" | "mflashkv-1m" | "minimax-m4-mflashkv" => ModelSpec::mflashkv_1m(),
        "minimax-m3" => ModelSpec::minimax_m3(),
        "minimax-m3.1-flash" | "minimax-m31-flash" => ModelSpec::minimax_m31_flash(),
        "glm" | "glm-5" | "glm-5-200k" => ModelSpec::glm_5_200k(),
        "glm-4.7" | "glm-47" => ModelSpec::glm_47_200k(),
        "glm-5.4" | "glm-54" | "glm-5.4-1m" => ModelSpec::glm_54_1m(),
        "qwen" | "qwen-dashscope" | "qwen3.5" | "qwen3.5-plus" => {
            ModelSpec::qwen_dashscope_256k()
        }
        "qwen-hybrid" | "qwen-hybrid-linear" | "qwen3-next" | "qwen3.6" => {
            ModelSpec::qwen_hybrid_linear_256k()
        }
        "basinkv" | "basinkv-256k" => ModelSpec::basinkv_256k(),
        "local" | "local-32k" | "tight-32k" | "ollama" | "vllm-32k" => {
            ModelSpec::tight_32k_uncached()
        }
        "lmcache-prefix" | "vllm-lmcache" => ModelSpec::lmcache_prefix_128k(),
        "lmcache-blend" | "cacheblend" => ModelSpec::lmcache_blend_128k(),
        "portal" | "portal-128k" => ModelSpec::portal_128k(),
        _ => ModelSpec::anthropic_200k(),
    }
}

fn run_tools_demo() -> Result<()> {
    let mut engine = LatticeEngine::new(
        "You are a universal agent powered by LATTICE.\nTimestamp: 2026-12-18T19:00:00Z",
        ModelSpec::anthropic_200k(),
        AblationConfig::default(),
    )?;

    // 0. Register hierarchical DOX contracts (never mutates Zone 0!).
    let dox_ack = engine.execute_tool(HarnessToolCall::RegisterContract {
        scope_path: "src".to_string(),
        markdown: "# src DOX\n## Local Contracts\n- Keep query latency below 25ms\n## Verification\n- `just test`\n".to_string(),
    })?;
    println!("RegisterContract => {dox_ack:?}");

    // 1. Register dormant tools/skills (0 baseline tokens) & TTSR rules (0 baseline tokens).
    engine.register_catalog_entry(&CatalogEntry {
        id: "mcp.postgres.explain".to_string(),
        category: "mcp_tool".to_string(),
        name: "postgres_explain".to_string(),
        description: "Runs EXPLAIN ANALYZE on PostgreSQL queries to inspect index scans".to_string(),
        schema_json: r#"{"query":"string"}"#.to_string(),
        tags: vec!["sql".into(), "postgres".into(), "index".into(), "perf".into()],
        token_cost: 95,
    })?;
    engine.ttsr_mut().register_rule(StreamRuleSpec {
        id: "no_unsafe_rust".to_string(),
        pattern: r"\bunsafe\s*\{".to_string(),
        instruction: "STOP: Unsafe Rust blocks are forbidden in this workspace; use safe slice APIs.".to_string(),
        priority: 10,
    })?;

    // 2. Ingest turns + verify TTSR zero-baseline rule firing.
    engine.ingest(TurnEvent::UserMessage {
        text: "Investigate slow PostgreSQL index query in src/db.rs".to_string(),
        constraints: vec!["No unsafe Rust".to_string()],
        pin: true,
    })?;
    let db_code = "pub struct DbPool {}\npub fn run_slow_query(pool: &DbPool) -> usize { 42 }\n";
    let db_hash = MerkleStore::hash_bytes(db_code.as_bytes());
    let step = engine.ingest(TurnEvent::ToolExecution {
        call_id: "demo_1".to_string(),
        tool_name: "read_file".to_string(),
        args_json: json!({"path": "src/db.rs"}),
        raw_output: db_code.to_string(),
        effects: vec![ToolEffect::Read {
            key: ResourceKey::file("src/db.rs"),
            content_hash: db_hash.clone(),
        }],
        is_error: false,
        error_signature: None,
        reasoning: None,
    })?;

    // 3. Progressive BM25 tool discovery
    let discovered = engine.execute_tool(HarnessToolCall::DiscoverTools {
        query: "postgres index explain".to_string(),
        category: Some("mcp_tool".to_string()),
        limit: 3,
        auto_activate: true,
    })?;
    println!("DiscoverTools => {discovered:?}");

    // 4. Zero-embedding FTS5 cold session search
    let hits = engine.execute_tool(HarnessToolCall::SearchSession {
        query: "run_slow_query".to_string(),
        limit: 3,
    })?;
    println!("SearchSession => {hits:?}");

    // 5. Lossless O(1) Merkle artifact fetch
    let fetched = engine.execute_tool(HarnessToolCall::FetchArtifact {
        hash: db_hash.clone(),
        start_line: Some(1),
        end_line: Some(2),
    })?;
    println!("FetchArtifact => {fetched:?}");

    // 6. Zero-LLM Personalized PageRank Repo Map
    let mut files = BTreeMap::new();
    files.insert("src/db.rs".to_string(), db_code.to_string());
    files.insert(
        "src/api.rs".to_string(),
        "pub fn handle_req(pool: &DbPool) { let _ = run_slow_query(pool); }\n".to_string(),
    );
    let rmap = engine.execute_tool(HarnessToolCall::GenerateRepoMap {
        files,
        active_files: HashSet::from(["src/db.rs".to_string()]),
        active_symbols: HashSet::from(["run_slow_query".to_string()]),
        token_budget: 200,
    })?;
    println!("RepoMap => {rmap:?}");

    // 7. Git-like immutable DAG branch + rewind
    let anchor = step.node_id;
    engine.execute_tool(HarnessToolCall::BranchContext {
        branch_name: "experiment-idx".to_string(),
        from_node: anchor,
    })?;
    engine.execute_tool(HarnessToolCall::SwitchBranch {
        branch_name: "experiment-idx".to_string(),
    })?;

    // 8. Isolated Read-Only Subagent spawn + physical tool guard + typed handoff
    let brief_out = engine.execute_tool(HarnessToolCall::SpawnSubagent {
        agent_id: "reader_1".to_string(),
        parent_depth: 0,
        access_mode: SubagentAccessMode::ReadOnly,
        goal: "Inspect query plan".to_string(),
        requested_tools: BTreeSet::from(["read_file".to_string(), "edit_file".to_string()]),
        write_paths: BTreeSet::new(),
    })?;
    if let HarnessToolOutput::SubagentBrief(brief) = brief_out {
        println!(
            "Subagent spawned (physically filtered tools): {:?}",
            brief.allowed_tools
        );
        // edit_file must be DENIED!
        assert!(engine.authorize_subagent_tool("reader_1", "edit_file").is_err());
        assert!(engine.authorize_subagent_tool("reader_1", "read_file").is_ok());
        engine.execute_tool(HarnessToolCall::CommitSubagentHandoff {
            handoff: SubagentHandoff {
                agent_id: "reader_1".to_string(),
                status_verified: true,
                findings: vec!["Seq Scan found on events table".to_string()],
                evidence_pointers: vec!["src/db.rs:2".to_string()],
                unresolved_risks: Vec::new(),
                full_trace_artifact: db_hash,
                touched_resources: BTreeSet::new(),
            },
        })?;
    }

    // 9. Inspect active DOX contracts, live controller diagnostics & materialize verified prompt
    let dox = engine.execute_tool(HarnessToolCall::InspectDoxContracts)?;
    println!("InspectDoxContracts => {dox:?}");
    let diag = engine.execute_tool(HarnessToolCall::InspectContextState)?;
    println!("Diagnostics => {diag:?}");
    let prompt = engine.materialize_prompt()?;
    println!(
        "Materialized prompt: {} msgs, ~{} tokens, Zone0={}, KV hit={:.1}%",
        prompt.messages.len(),
        prompt.total_tokens_est,
        prompt.zone0_prefix_hash.short(),
        prompt.simulated_kv_hit_ratio * 100.0
    );
    Ok(())
}
