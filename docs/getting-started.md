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
| `just bench` | Run the 7-workload × 7-strategy benchmark arena |
| `just bench-json` | Export benchmark results as JSON |
| `just ablate` | Run the 10-variant controlled scientific ablation suite |
| `just stress` | Run the `W6` adversarial protocol & bug torture suite |
| `just demo` | Exercise all 12 context tools, TTSR, RepoMap, DAG branching & subagent isolation |
| `just size` | Inspect release binary section & crate size via `forge size` |
| `just docs` | Generate Rustdoc API documentation via `forge doc` |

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
