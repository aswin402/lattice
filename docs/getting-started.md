# Getting Started with LATTICE

This guide covers setting up **LATTICE** locally with **`forge`** (Rust build tool) and **`just`** (task runner), running the benchmark arena, and integrating `lattice` as a Rust library inside your own AI agent harness.

---

## Prerequisites

* **Rust Toolchain** (`rustc` 1.75+, tested on 1.99)
* **Forge** (`forge`) — drop-in Rust build frontend with shared build store
* **Just** (`just` 1.25+) — command runner for all workspace recipes
* **C Compiler** (`cc` / `gcc` / `clang`) — required to build bundled `zstd` (RFC 8878) and bundled `SQLite + FTS5`

Verify your toolchain:

```sh
forge --version
just --version
cc --version
```

---

## Installation

```sh
git clone https://github.com/aswin402/lattice.git
cd lattice
just release
```

---

## Workspace Task Runner (`justfile`)

All build, lint, test, benchmark, and documentation workflows run through `just` + `forge`:

| Command | Description |
| :--- | :--- |
| `just` | List all available recipes |
| `just check` | Fast type-check via `forge check` |
| `just build` | Compile debug binary via `forge build` |
| `just release` | Compile optimized release binary via `forge build --release` |
| `just test` | Run unit & integration test suite via `forge test` |
| `just test-fast` | Run isolated parallel tests via `forge test --fast` |
| `just lint` | Strict Clippy lint gate (`-D warnings`) via `forge clippy` |
| `just no-unwrap` | Verify zero `.unwrap()` / `.expect()` calls in `lattice/src/` |
| `just ci` | Full offline CI verification (`no-unwrap`, `lint`, `test`, `release`) |
| `just bench` | Run the 10-workload × 10-strategy benchmark arena |
| `just bench-json` | Export benchmark results as JSON |
| `just ablate` | Run the 17-variant controlled scientific ablation suite |
| `just eval` | Evaluate recorded OpenAI/Anthropic/SWE-bench JSONL traces (or built-in sample) |
| `just mcp` | Run drop-in MCP JSON-RPC 2.0 stdio server (`lattice mcp`) |
| `just proxy` | Run drop-in HTTP/1.1 reverse proxy (`lattice proxy`, default `127.0.0.1:8787`) |
| `just stress` | Run the `W6` adversarial protocol & bug torture suite |
| `just demo` | Exercise all 14 context tools, DOX contracts, TTSR, RepoMap, DAG branching & subagent isolation |
| `just size` | Inspect release binary section & crate size via `forge size` |
| `just docs` | Generate Rustdoc API documentation via `forge doc` |

---

## Drop-In Integration (Zero Code Changes)

### 1. HTTP/1.1 Reverse Proxy (`lattice proxy`)

Run LATTICE locally in front of Anthropic, OpenAI, DeepSeek, Ollama, or vLLM:

```sh
# Start the proxy (supports --state-dir for persistent lossless Merkle storage)
just proxy --listen 127.0.0.1:8787 --upstream https://api.anthropic.com --state-dir ./.lattice_state

# Point Claude Code / Anthropic clients at LATTICE:
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787

# Or point OpenAI / Codex / DeepSeek / Ollama clients at LATTICE:
# just proxy --listen 127.0.0.1:8787 --upstream https://api.openai.com
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1

# Live diagnostics & lossless artifact recovery:
curl http://127.0.0.1:8787/health
curl http://127.0.0.1:8787/lattice/stats
curl http://127.0.0.1:8787/lattice/artifact/<sha256>
```

### 2. MCP Stdio Server (`lattice mcp`)

Register `lattice mcp` in any MCP-capable harness (`claude_desktop_config.json`, Claude Code, Cursor, OpenCode, Hermes):

```json
{
  "mcpServers": {
    "lattice": {
      "command": "/path/to/lattice/target/release/lattice",
      "args": ["mcp", "--state-dir", "./.lattice_state"]
    }
  }
}
```

Exposes 8 tools: `lattice_compress`, `lattice_fetch_artifact`, `lattice_search_session`, `lattice_discover_tools`, `lattice_register_contract`, `lattice_inspect_dox`, `lattice_repo_map`, and `lattice_inspect_state`.

### 3. Real-Trace Replay Evaluator (`lattice eval`)

Benchmark LATTICE against your own recorded JSONL agent traces (or run the built-in SWE-bench-style polyglot sample):

```sh
just eval
just eval --trace ./path/to/recorded_session.jsonl
just eval --trace ./session.jsonl --live-url http://127.0.0.1:8787/v1/chat/completions --model claude-sonnet-4
```

---

## Embedding `lattice` in an AI Agent Harness (Rust SDK)

```rust
use lattice::{
    AblationConfig, ApiUsageReport, HarnessToolCall, LatticeEngine, ModelSpec, ResourceKey,
    ToolEffect, TurnEvent,
};
use lattice::store::MerkleStore;
use serde_json::json;

fn run_agent_loop() -> lattice::Result<()> {
    // 1. Initialize in-memory or crash-safe disk-backed engine
    let mut engine = LatticeEngine::new(
        "You are a precise autonomous coding agent.",
        ModelSpec::anthropic_200k(), // Or openai_200k(), deepseek_128k(), portal_128k(), tight_32k_uncached()
        AblationConfig::default(),
    )?;

    // 2. Ingest user prompt with pinned invariants
    engine.ingest(TurnEvent::UserMessage {
        text: "Refactor src/auth.rs without breaking TokenV2.".into(),
        constraints: vec!["Preserve TokenV2 wire compatibility".into()],
        pin: true,
    })?;

    // 3. Ingest tool execution with structured SSA state effects
    let code = "pub fn verify_token(raw: &[u8]) -> bool { !raw.is_empty() }";
    let hash = MerkleStore::hash_bytes(code.as_bytes());
    engine.ingest(TurnEvent::ToolExecution {
        call_id: "call_001".into(),
        tool_name: "read_file".into(),
        args_json: json!({ "path": "src/auth.rs" }),
        raw_output: code.into(),
        effects: vec![ToolEffect::Read {
            key: ResourceKey::file("src/auth.rs"),
            content_hash: hash.clone(),
        }],
        is_error: false,
        error_signature: None,
        reasoning: None,
    })?;

    // 4. Materialize a protocol-verified, KV-cache-friendly prompt for the target provider
    let prompt = engine.materialize_prompt()?;
    println!(
        "Ready to dispatch {} messages (~{} tok, KV hit {:.1}%)",
        prompt.messages.len(),
        prompt.total_tokens_est,
        prompt.simulated_kv_hit_ratio * 100.0
    );

    // 5. Report real provider token usage back for unbiased live bytes/token calibration
    engine.report_api_usage(
        prompt.canonical_wire_bytes_len,
        ApiUsageReport {
            input_tokens: 120,
            cache_read_tokens: 800,
            cache_creation_tokens: 120,
            output_tokens: 210,
        },
    );

    // 6. Execute lossless O(1) artifact recovery or FTS5 cold recall on demand
    let _recovered = engine.execute_tool(HarnessToolCall::FetchArtifact {
        hash,
        start_line: Some(1),
        end_line: Some(5),
    })?;

    Ok(())
}
```

### Persistent Crash-Safe Sessions

To enable atomic write-and-rename Merkle objects, WAL-flushed JSONL DAG lineage, and persistent SQLite FTS5 indexing on disk:

```rust
let mut engine = LatticeEngine::open_persistent(
    "./.lattice_state",
    "Static Zone 0 system prompt",
    ModelSpec::openai_200k(),
    AblationConfig::default(),
)?;
```
