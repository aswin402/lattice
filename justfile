# LATTICE Task Runner — powered by `just` + `forge` (zero cargo invocations)
set shell := ["bash", "-euo", "pipefail", "-c"]

manifest := "lattice/Cargo.toml"
bin_rel  := "lattice/target/release/lattice"

# Show available recipes
default:
    @just --list

# Fast type-check with Forge
check *args:
    forge check --manifest-path {{manifest}} {{args}}

# Build debug binary with Forge
build *args:
    forge build --manifest-path {{manifest}} {{args}}

# Build optimized release binary with Forge
release *args:
    forge build --release --manifest-path {{manifest}} {{args}}

# Run full test suite with Forge
test *args:
    forge test --manifest-path {{manifest}} {{args}}

# Run parallel isolated tests with Forge fast runner
test-fast *args:
    forge test --fast --manifest-path {{manifest}} {{args}}

# Strict zero-warning Clippy lint gate
lint *args:
    forge clippy --all-targets --manifest-path {{manifest}} {{args}} -- -D warnings

# Format Rust sources
fmt:
    forge fmt --manifest-path {{manifest}}

# Verify formatting without modifying files
fmt-check:
    forge fmt --manifest-path {{manifest}} -- --check

# Run full 16-workload x 13-strategy benchmark arena (LATTICE v0.0.7 vs v0.0.6 vs v0.0.5 vs v0.0.3 vs v0.0.2 vs v0.0.1 vs 7 baselines)
bench *args: (release args)
    ./{{bin_rel}} bench

# Run benchmark arena and output raw JSON
bench-json *args: (release args)
    ./{{bin_rel}} bench --json

# Run 33-variant controlled scientific ablation study across all mathematical layers
ablate *args: (release args)
    ./{{bin_rel}} ablate

# Run adversarial protocol & bug torture test (W6: A1-E3)
stress *args: (release args)
    ./{{bin_rel}} stress

# Exercise all LATTICE context tools, TTSR, RepoMap, DAG branching & subagent isolation
demo *args: (release args)
    ./{{bin_rel}} demo-tools

# Run real-trace JSONL replay evaluation (pass --trace path/to/log.jsonl or use built-in SWE sample)
eval *args: (release "--offline")
    ./{{bin_rel}} eval {{args}}

# Start drop-in MCP JSON-RPC 2.0 stdio server (for Claude Code, Codex, Cursor, OpenCode, Hermes)
mcp *args: (release "--offline")
    ./{{bin_rel}} mcp {{args}}

# Start drop-in HTTP/1.1 reverse proxy (default 127.0.0.1:8787 -> https://api.anthropic.com)
proxy *args: (release "--offline")
    ./{{bin_rel}} proxy {{args}}

# Verify zero `.unwrap()` or `.expect()` calls exist in production library code
no-unwrap:
    @if grep -rn '\.unwrap(\|\.expect(' lattice/src; then \
        echo "ERROR: unwrap/expect found in production src/"; exit 1; \
    else \
        echo "OK: Zero unwrap/expect calls in lattice/src/"; \
    fi

# Inspect binary size breakdown with Forge
size:
    forge size --release --manifest-path {{manifest}}

# Inspect unused dependencies with Forge
unused:
    forge unused --manifest-path {{manifest}}

# Build Rust API documentation with Forge
docs:
    forge doc --no-deps --manifest-path {{manifest}}

# Run full offline CI verification gate (no-unwrap, clippy, tests, release build)
ci: no-unwrap
    forge clippy --offline --all-targets --manifest-path {{manifest}} -- -D warnings
    forge test --offline --manifest-path {{manifest}}
    forge build --offline --release --manifest-path {{manifest}}

# Clean build artifacts
clean:
    forge clean --manifest-path {{manifest}}
