<!-- Improved compatibility of back to top link: See: https://github.com/othneildrew/Best-README-Template/pull/73 -->
<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT License][license-shield]][license-url]
[![Version][version-shield]][changelog-url]

<!-- PROJECT LOGO -->
<br />
<div align="center">
  <a href="https://github.com/aswin402/lattice">
    <img src="assets/logo.svg" alt="LATTICE Logo" width="96" height="96">
  </a>

  <h3 align="center">LATTICE</h3>

  <p align="center">
    <strong>Liveness-Aware, Theory-Tuned, Invariant-Certified Context Engine</strong><br />
    A universal, zero-separate-LLM, non-hardcoded mathematical context management architecture, tool suite, and benchmark arena for AI agent harnesses — built in Rust.
    <br />
    <a href="docs/README.md"><strong>Explore the docs »</strong></a>
    <br />
    <br />
    <a href="docs/benchmarks.md">View Benchmarks</a>
    &middot;
    <a href="https://github.com/aswin402/lattice/issues/new?labels=bug">Report Bug</a>
    &middot;
    <a href="https://github.com/aswin402/lattice/issues/new?labels=enhancement">Request Feature</a>
    &middot;
    <a href="CHANGELOG.md">Changelog (v0.0.8)</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#why-lattice">Why LATTICE?</a></li>
        <li><a href="#architecture-at-a-glance">Architecture at a Glance</a></li>
        <li><a href="#benchmark-highlights">Benchmark Highlights</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#cli--justfile-workflows">CLI &amp; Justfile Workflows</a></li>
        <li><a href="#rust-sdk-example">Rust SDK Example</a></li>
      </ul>
    </li>
    <li><a href="#documentation--research-library">Documentation &amp; Research Library</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

<!-- ABOUT THE PROJECT -->
## About The Project

<div align="center">
  <img src="assets/banner.svg" alt="LATTICE Banner" width="720" />
</div>

<br />

Modern AI coding and research agent harnesses suffer from an inverted-U failure curve:
* **Too much context (Context Rot):** Empirical studies (*NoLiMa*, *RULER*, *Chroma Context Rot*, *Du et al. EMNLP 2025*) prove that effective reasoning degrades sharply far below advertised 128K–2M windows, while uncached history bloat explodes API spend (~100:1 input:output token ratios).
* **Too little context (Information Starvation & The Complexity Trap):** Naive sliding windows and lossy auxiliary LLM summarization erase file paths/line numbers, trigger redundant tool re-reads, break KV prefix caches, and elongate agent trajectories by ~15% (*JetBrains Research, NeurIPS 2025*).

### Why LATTICE?

Synthesized from a deep verified audit of **19 agent harnesses, memory engines, serving caches, quantization engines & knowledge formats** (Claude Code, OpenAI Codex, DeepSeek Harness, OpenCode, Charmbracelet Crush, Pi & Oh My Pi, Nous Hermes Agent, Prime Intellect Prime Agent/RLM, Mercury ecosystem, `agent0ai/dox`, `headroomlabs-ai/headroom`, `semantica-agi/semantica`, `supermemoryai/supermemory`, `Prefrontal-AI/latent-sparse-attention`, `LMCache/LMCache`, `zellige-ai/basinkv`, `tonbistudio/turboquant-pytorch`, `RyanCodrai/turbovec`, and `GoogleCloudPlatform/knowledge-catalog` OKF v0.3) and **50 academic papers**, **LATTICE** solves context management from first principles:

* **Zero Separate LLM / SLM & 100% Bit-Exact Determinism:** No summarizer model, judge SLM, or neural embedding model in the control loop — runs in **~3.5 ms p95 on CPU** (`2.1×` faster than `v0.0.7` via thread-local fast zstd, L1 `u32` CSR BM25/PPMI, hardware `AND + POPCNT` `b4`/`b2` scoring, O(1) append FTS5, and zero-waste prefix hashing), reproduces **100.0000% bit-identical scores & costs across runs**, and enforces **zero `.unwrap()` / `.expect()`** in production code.
* **Zero Hardcoded Magic Thresholds:** No `"compact at 80%"`, `"keep last 10 turns"`, or `"max_items = 20"`. Optimal working context $B_t^*$, sweep cadence, cut frontiers $i^*$, Kneedle elbows, MAD/CUSUM anomaly bounds, intrinsic-density Drain log budgets ($\rho = C(x)/|x|$), causal `ARC`/`S3-FIFO` recency/frequency balance $p_t$, verified Denning (1968) working-set swap-in footprints $W(t, D^*)$, graph restart $\alpha_t$, shifted-Beta Lloyd-Max `b4`/`b2` centroids, finite-$D$ spherical-cap floors $\max(\|c_b\|_2/\sqrt{D}, 0.03)\sqrt{\max(1, \frac{1}{2}\ln(M+1))}$, dynamic entropy beam widths $\lceil e^{H(p)}\rceil$, decoupled subspace UCB factors $(z_t, z_{\text{struct}}, z_{\text{lex}})$, CacheBlend $r$-derived retention & clash floors $(1-r)$, pricing-derived incumbent hysteresis deadbands, and signal weights $\mathbf{w}_t$ emerge analytically from model specs, pricing, geometry, and closed-loop telemetry.
* **4-Tier Live-Zone Multi-Resolution Ladder, KV-Preserving SSA Read-Alias & Unified 4-Regime Prefix/CacheBlend Optimality:** Compresses JSON arrays, CI logs (density-adaptive Drain clustering), git diffs, CSV/Markdown tables, and polyglot code skeletons (Rust/TS/Go/Python indentation/Ruby `end`) *before* turns freeze into the KV cache; elides byte-identical re-reads of live verbatim prefix files via **`StubStatus::LiveAlias`** (`0` KV prefix kills, `0` stale duplicate rot); stabilizes volatile Zone-0 timestamps/UUIDs via **`PrefixCacheAligner`** hoisting + O($|\text{messages}|$) byte-anchored rolling chunk-chain telemetry; separates durable **Dual-Timescale Static/Dynamic Profiles** flushed ONLY at sweep boundaries; and unifies Uncached (with verified Denning working-set swap-in pre-paging), Strict Prefix (with exact backward chunk bleed $T_{\text{prefix}}(i)\bmod C$), SSA/PDG-gated **LMCache CacheBlend** ($r\in(0,1)$ with exact $r$-costing and $(1-r)$ clash floor), **BasinKVLocal** (`B=16` local serving with incumbent switching-cost hysteresis), and **PORTAL** ($r=0$) inside **Online Ski-Rental (`LazySweep`)** with exact post-sweep rent conservation.
* **TurboVec `b4`/`b2` Tiered `ClosedBlockWardTree`, Orthogonal `SphereIndex` & 1-ULP `f64::next_down` Co-Fetch (Layer 3e):** Freezes prior epochs into Merkle-hashed closed blocks with interned `u32` CSR sparse centroids, analytical **TurboQuant shifted-Beta Lloyd-Max `b4` (4-bit warm) → `b2` (2-bit cold)** bit-plane quantization with 3-round full-width FWHT, RaBitQ length-renormalization, and zero-inverse-FWHT rotated-space cold compaction beyond $\lceil\sqrt{B}\rceil$ blocks. Adds Stage-1 zero-FN `[u64; 4]` Bloom bit-signatures, rank-$r$ anisotropic UCB spread sketches + non-double-counted orthogonal structural `SphereIndex` radii `(r_struct, r_lex)`, zero-parameter 1-hop `f64::next_down` causal boundary continuation co-fetch (`Extends` / `TestFail → FixWrite`), surgical single-node `purge_nodes`, and N-LSA variance-ranked `FoldNode` unfolding.
* **Zero-LLM Semantic, Glossary & Structural Bridging:** Length-invariant **Char-3gram Dice morphology** (stack-allocated zero-heap) + **Zero-Redundancy Online Corpus NPMI/PPMI** co-occurrence expansion + union-find **`GlossaryGraph`** synonym/acronym canonicalization (bridging true zero-overlap NoLiMa pairs like `k8s ↔ kubernetes`, `wal ↔ write_ahead_log`, `oidc ↔ openid_connect`, `slo ↔ service_level_objective`) + **Shannon-IDF Adamic-Adar 2-hop link prediction** + **Layer 6d `R_unfold_semantic`** recall bridge vocabulary and call-graph gaps without embeddings or separate LLMs.
* **OKF v0.3 Epistemic Lifecycle, Trust Quarantine, CVE-2025-46570 Isolation & 10-Layer Erasure:** Interval-aware `LineSpan` `Extends` vs `Updates` SSA + **SCC-safe DRed TMS** (`Updates`, `Extends`, `Derives`, `SupersededBy`, markdown footnote premise grounding `[^id]`), full **13-relation Allen (1983) bitemporal algebra** + orthogonal soft `review_after` `[STALE]` badges & TTL expiry, **4-tier `TrustLattice`** with monotone OKF **`verified.at >= generated.at`** auto-demotion (`[UNVERIFIED_AFTER_EDIT]`), deterministic `AttestedCheck`/`AttestationReceipt` verification, pure-Rust OKF v0.3 bundle validation/ingest/export with strict symlink containment, engine + wire-level proxy prompt-injection quarantine + `lmcache.skip_save`, proxy RFC 2104 HMAC-SHA256 **`cache_salt`** (CVE-2025-46570), provenance-bound **`DecisionLedger`** with `superseded_by` forwarding, saturating turn-bounded **`PinLease`** (immune to `#2954`), atomic cross-restart **`epistemic_state.json`** persistence, and atomic **10-layer `ErasureCoordinator`** (including WAL rewrite, surgical WardTree purge, and fail-open LMCache `/evict`) emitting SHA-256 `ErasureReceipt`s.
* **Formally Lossless, DOX-Scoped & Crash-Proof:** Content-addressed SHA-256 Merkle storage ($H(\mathcal{H}_t \mid \mathcal{D}_t, \mathcal{M}) = 0$), hierarchical **`ContractLattice`** (`AGENTS.md` semilattice + OKF YAML frontmatter `x-*` preservation + SSA drift tracking), session-typed atomic `ToolSpan` nodes, shared chunk-aligned subagent KV prefix inheritance, and confluent algebraic rewrites eliminate HTTP 400 crashes, compaction loops, and irreversible amnesia by construction.
* **Drop-In Multi-Tenant Servers & Batteries-Included Suite:** Built-in **MCP JSON-RPC 2.0 stdio server** (`lattice mcp`, **17 tools** including OKF v0.3 bundle validate/ingest/export, glossary links, and bitemporal queries + multi-tenant `namespace` isolation), **HTTP/1.1 reverse proxy** (`lattice proxy` with `/ns/<ns>/...` tenant routing, `--inject-cache-salt`, `--lmcache-controller`, wire-level prompt-injection quarantine + `lmcache.skip_save`, SHA-256 `x-idempotency-key` deduplication, and `POST /lattice/forget`), **JSONL trace replay evaluator** (`lattice eval`), **23 SDK context tools**, SQLite FTS5 cold recall with contextualized AST breadcrumbs, progressive BM25 tool/skill routing, TTSR stream rules, Bayesian online TOIN, causal Failure→Fix lessons, PageRank Repo Map, DAG branching, physically isolated subagents, and **9 provider adapters** (including `LmCachePrefix`, `LmCacheBlend` & `BasinKVLocal`).

### Architecture at a Glance

```mermaid
flowchart LR
    E["Turn / Tool Event"] --> L0["L0: Merkle Store + DAG + Grapheme Ingress"]
    L0 --> L1["L1: Compiler SSA / PDG / Dominators"]
    L0 --> L4["L4: zstd Density & Prefix-Dict + BM25 + JSD"]
    L1 --> L2["L2: Logical Pinning S_pin + Tail Manifest"]
    L1 --> L3["L3: Heterogeneous Graph + ACL PPR + Leiden"]
    L2 --> L5["L5: Goldilocks Submodular Solver + ARC/S3-FIFO/LIRS"]
    L3 --> L5
    L4 --> L5
    L5 --> L6["L6: LazySweep Ski-Rental + Certified Rewrites"]
    L6 --> A["Provider Adapters + Prefix SHA-256 Telemetry"]
    A --> L7["L7: Mirror Descent + AIMD + EXP3 Online Control"]
    L7 --> L5
```

### Benchmark Highlights

Evaluated across **16 multi-turn, structured-data, DOX-monorepo, polyglot-semantic, epistemic-conflict, multi-phase-profile, LMCache CacheBlend, ultra-long 6-epoch tree, OKF zero-overlap glossary, BasinKV `B=16` scale & adversarial workloads (`W1`–`W16`)** against **7 reference baselines** plus frozen `LATTICE(v0.0.7)`–`LATTICE(v0.0.1)` (`just bench`), with exact paired two-sided McNemar significance testing:

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | p95ms ↓ | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.8`** | **93.2** | **98.6%** | **0.1%** | **0.37** | **$5.73** | **72.3%** | **14,990** | **100%** | **3.50** | **0** |
| `LATTICE v0.0.7` | 91.2 | 97.9% | 0.7% | 0.58 | $8.02 | 70.1% | 19,650 | 100% | 4.84 | 0 |
| `LATTICE v0.0.6` | 91.1 | 97.6% | 0.6% | 0.59 | $8.03 | 70.3% | 19,672 | 100% | 4.69 | 0 |
| `LATTICE v0.0.5` | 91.1 | 97.6% | 0.6% | 0.59 | $8.03 | 70.4% | 19,693 | 100% | 4.91 | 0 |
| `LATTICE v0.0.3` | 90.3 | 97.4% | 0.6% | 0.64 | $8.21 | 69.8% | 19,592 | 98% | 4.61 | 0 |
| `LATTICE v0.0.2` | 90.0 | 96.1% | 0.7% | 0.63 | $7.95 | 70.4% | 19,277 | 98% | 4.39 | 0 |
| `LATTICE v0.0.1` | 88.5 | 94.4% | 0.7% | 0.66 | $10.30 | 67.5% | 20,527 | 96% | 4.38 | 0 |
| `B4:PureLRU` | 81.2 | 83.2% | 11.7% | 0.50 | $24.51 | 32.6% | 20,337 | 98% | 0.04 | 0 |
| `B2:Fixed80%` | 80.7 | 96.0% | 0.6% | 2.10 | $17.75 | 74.1% | 49,116 | 79% | 0.04 | 1 |
| `B6:HeadroomCrush` | 79.6 | 97.9% | 0.0% | 1.80 | $16.55 | 76.8% | 41,591 | 98% | 0.35 | 47 |
| `B3:ObsMask(M=10)` | 77.4 | 85.4% | 1.1% | 0.83 | $40.36 | 18.1% | 29,241 | 98% | 0.04 | 8 |
| `B5:LossyLLMSum` | 71.5 | 82.0% | 7.2% | 0.50 | $28.14 | 60.5% | 20,461 | 43% | 11.27 | 2 |
| `B1:SlidingWin(10)` | 62.1 | 83.9% | 1.1% | 0.82 | $41.78 | 11.2% | 28,730 | 24% | 0.04 | 8 |
| `B0:KeepAll` | 61.2 | 97.9% | 0.0% | 2.55 | $27.65 | 75.7% | 72,374 | 98% | 0.06 | 105 |

> **Paired Exact Two-Sided McNemar Significance (`just bench`):** `LATTICE v0.0.8` vs `B6:HeadroomCrush` = **`16W / 0L / 0T` (`p = 0.00003 < 0.05` — unanimous clean sweep, `0` vs `47` crashes!)** · vs `LATTICE v0.0.7` = **`15W / 0L / 1T` (`p = 0.00006 < 0.05` — zero losses, `-28.6%` cost, `7×` fewer faults!)** · vs `B3:ObsMask(M=10)` = **`15W / 1L / 0T` (`p = 0.00052 < 0.05`)**.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

* [![Rust][Rust-badge]][Rust-url]
* [![Forge][Forge-badge]][Forge-url]
* [![Just][Just-badge]][Just-url]
* [![SQLite FTS5][SQLite-badge]][SQLite-url]
* [![Zstandard][Zstd-badge]][Zstd-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->
## Getting Started

All workspace builds, tests, lints, and benchmarks use **`forge`** and **`just`**.

### Prerequisites

* **Rust** (`rustc` 1.75+, tested on 1.99)
* **Forge** (`forge` build tool)
* **Just** (`just` command runner)
* A C compiler (`cc` / `gcc` / `clang`) for bundled `zstd` and `SQLite + FTS5`

```sh
forge --version && just --version
```

### Installation

1. Clone the repository
   ```sh
   git clone https://github.com/aswin402/lattice.git
   cd lattice
   ```
2. Build the optimized release binary via `just` + `forge`
   ```sh
   just release
   ```
3. Run the full verification gate (zero-unwrap check, strict Clippy `-D warnings`, integration tests, release build)
   ```sh
   just ci
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- USAGE EXAMPLES -->
## Usage

### CLI, Drop-In Servers & Justfile Workflows

```sh
# List every available recipe
just

# Start drop-in MCP JSON-RPC 2.0 stdio server (Claude Code, Codex, Cursor, OpenCode, Hermes)
just mcp --state-dir ./.lattice_state

# Start drop-in local HTTP/1.1 reverse proxy (then set ANTHROPIC_BASE_URL or OPENAI_BASE_URL=http://127.0.0.1:8787)
just proxy --listen 127.0.0.1:8787 --upstream https://api.anthropic.com

# Replay a real OpenAI/Anthropic/SWE-bench JSONL trace (or built-in polyglot sample)
just eval
just eval --trace ./my_session.jsonl

# Run the 16-workload x 14-strategy benchmark arena + Paired Exact McNemar Significance
just bench

# Run the 39-variant controlled scientific ablation study
just ablate

# Run the W6 adversarial bug & protocol torture suite (A1-E3)
just stress

# Exercise all 23 context tools, OKF v0.3 bundles, GlossaryGraph, DOX contracts, TTSR, RepoMap & subagent isolation
just demo

# Run parallel isolated tests with Forge fast runner
just test-fast
```

### Rust SDK Example

```rust
use lattice::{AblationConfig, HarnessToolCall, LatticeEngine, ModelSpec, ResourceKey, ToolEffect, TurnEvent};
use lattice::store::MerkleStore;
use serde_json::json;

let mut engine = LatticeEngine::new(
    "You are an autonomous systems engineer.",
    ModelSpec::anthropic_200k(),
    AblationConfig::default(),
)?;

engine.ingest(TurnEvent::UserMessage {
    text: "Refactor src/auth.rs without breaking TokenV2.".into(),
    constraints: vec!["Preserve TokenV2 wire compatibility".into()],
    pin: true,
})?;

let code = "pub fn verify(raw: &[u8]) -> bool { !raw.is_empty() }";
let hash = MerkleStore::hash_bytes(code.as_bytes());
engine.ingest(TurnEvent::ToolExecution {
    call_id: "call_1".into(),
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

// Emit a protocol-verified, KV-cache-friendly prompt
let prompt = engine.materialize_prompt()?;

// Lossless O(1) Merkle artifact recovery on demand
let _artifact = engine.execute_tool(HarnessToolCall::FetchArtifact {
    hash,
    start_line: Some(1),
    end_line: Some(10),
})?;
```

_For complete SDK guides, provider adapter details, and mathematical proofs, see the [Documentation](docs/README.md)._

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- DOCUMENTATION & RESEARCH LIBRARY -->
## Documentation & Research Library

* **Documentation Hub:** [`docs/README.md`](docs/README.md)
  * [Getting Started](docs/getting-started.md) · [Architecture](docs/architecture.md) · [Math Foundations](docs/math-foundations.md) · [Tools & Adapters](docs/tools-and-adapters.md) · [Benchmarks](docs/benchmarks.md)
* **Architecture & Empirical Reports:** [`ARCHITECTURE_BLUEPRINT.md`](ARCHITECTURE_BLUEPRINT.md) · [`ITERATION_REPORT.md`](ITERATION_REPORT.md) · [`CHANGELOG.md`](CHANGELOG.md)
* **Verified Research Dossiers (`research/`):**
  * [Master Synthesis & Bug Matrix](research/00_MASTER_SYNTHESIS_AND_BUG_MATRIX.md)
  * [Claude Code, Codex & DeepSeek](research/01_frontier_cli_harnesses.md) · [OpenCode, Crush & Oh My Pi](research/02_oss_agents_opencode_crush_ohmypi.md) · [Hermes, Prime Agent & Mercury](research/03_hermes_prime_mercury.md)
  * [Ecosystem & Blogs](research/04_ecosystem_and_blogs.md) · [Papers, Benchmarks & Bugs](research/05_papers_benchmarks_bugs.md) · [Math & Algorithms Theory](research/06_math_algorithms_universal_theory.md) · [DOX & Headroom Analysis](research/07_dox_and_headroom_analysis.md) · [Semantica & Supermemory Analysis](research/08_semantica_and_supermemory_analysis.md) · [LSA & LMCache Analysis](research/09_lsa_and_lmcache_analysis.md) · [BasinKV, TurboQuant, TurboVec & OKF Analysis](research/10_basinkv_turboquant_turbovec_okf_analysis.md)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ROADMAP -->
## Roadmap

- [x] Deep cross-harness technical research across 9 agent harnesses & 41 papers (`research/`)
- [x] Core 7-layer zero-LLM mathematical engine in Rust (`v0.0.1`)
- [x] 12 exposed agent context tools, progressive BM25 tool/skill router, TTSR, RepoMap & subagent isolation
- [x] Universal provider protocol adapters (Anthropic, OpenAI, DeepSeek-V3.2, PORTAL, Generic)
- [x] 7-workload × 6-baseline × 9-metric benchmark arena & controlled `v0 → v5` iterations
- [x] Live-zone `ContentRouter` & 5 zero-LLM structural compressors (`JsonCrusher`, Drain `LogCompressor`, `DiffCompressor`, `TabularCompressor`, `CodeSkeletonizer`) + `PrefixCacheAligner` + DOX `ContractLattice` + Bayesian TOIN + Causal Failure→Fix ledger (`v0.0.2`, `v6 → v10`, 9 workloads)
- [x] Drop-in MCP stdio server (`lattice mcp`), HTTP/1.1 reverse proxy (`lattice proxy`), real-trace JSONL replay evaluator (`lattice eval`), polyglot Python/Ruby AST skeletonizer, and zero-LLM PPMI/3-gram semantic bridging + proactive recall (`v0.0.3`, `v11 → v16`, 10 workloads)
- [x] SCC-safe DRed TMS (`Updates`/`Extends`/`Derives`), Allen-13 bitemporal algebra + TTL expiry, 4-tier `TrustLattice` prompt-injection quarantine & conflict resolution, cache-optimal Dual-Timescale Static/Dynamic Profiles, Shannon-IDF Adamic-Adar 2-hop link prediction + Dijkstra path confidence, `DecisionLedger`, 9-layer cryptographic `ErasureCoordinator` (`ErasureReceipt`), multi-tenant MCP, and `/ns/<ns>/` idempotent proxy with `POST /lattice/forget` (`v0.0.4`, `v17 → v20`, 12 workloads)
- [x] Full wiring closure: interval-aware `LineSpan` `Extends` SSA skip, Dijkstra high-confidence reinforcement (`conf >= 0.62`), 13th MCP tool `lattice_query_bitemporal` + `temporal_conflicts` telemetry, wire-level HTTP proxy prompt-injection quarantine (`injections_quarantined`), and crash-safe cross-restart `epistemic_state.json` + atomic WAL rewrite on `forget_semantic` (`v0.0.5`, `v21 → v22`, 21/21 integration tests)
- [x] LSA & LMCache pure-math serving upgrades: unified 4-regime chunk-aligned `LazySweep` + SSA/PDG-gated `LmCacheBlend`, byte-anchored rolling chunk-chain telemetry, proxy CVE-2025-46570 HMAC-SHA256 `cache_salt` + `lmcache.skip_save` + advisory `/evict`, shared subagent KV prefix inheritance + saturating turn-bounded `PinLease`, Layer 3e `ClosedBlockWardTree` (rank-$r$ anisotropic UCB spread sketch + ambient spherical noise gating + entropy-derived dynamic beam $\lceil e^{H(p)}\rceil$), N-LSA variance-ranked `FoldNode` unfolding + causal micro-pools, and `W13_LmCacheBlend` + `W14_UltraLongTree` (`v0.0.6`, `v23 → v29`, 14 workloads, 28 ablations, 26/26 integration tests)
- [x] BasinKV, TurboQuant, TurboVec (`b4`/`b2`) & OKF v0.3 upgrades: pure-Rust analytical Beta Lloyd-Max `b4`/`b2` bit-plane quantizer + 3-round full-width FWHT + RaBitQ renormalization + zero-inverse-FWHT warm→cold compaction + Stage-1 zero-FN `[u64; 4]` bit-signatures + surgical single-node WardTree purge, `BasinKVLocal` (`B=16`) + orthogonal `SphereIndex` radii + zero-parameter `f64::next_down` causal boundary co-fetch + pricing-derived incumbent hysteresis + paired exact McNemar significance, `GlossaryGraph` union-find synonym canonicalization, OKF v0.3 epistemic lifecycle (`verified.at >= generated.at` auto-demotion, orthogonal `review_after`, `superseded_by`, footnote grounding, attested receipts, bundle validate/ingest/export with symlink containment, 23 SDK / 17 MCP tools), 100% bit-exact determinism, 5× `expand_query_morphology` speedup, and `W15_OkfGlossary` + `W16_BasinScale` (`v0.0.7`, `v30 → v39`, 16 workloads, 33 ablations, 31/31 integration tests)
- [x] First-principles algorithmic & systems-kernel breakthroughs: causal `ARC T2`/`S3-FIFO` scan immunity + canonical target-stem anchor matching + exact CacheBlend $r$-costing & $(1-r)$ clash floor, verified Denning (1968) working-set shield & lossless Merkle swap-in pre-paging (`W4_CyclicLoop` `2.4%` single-fault optimum, beating `ObsMask`!), KV-preserving SSA Read-Alias (`StubStatus::LiveAlias`, `W2_LogSpill` `98.4` beating `HeadroomCrush`!), intrinsic-density-adaptive Drain log budget, and fast systems kernels (thread-local fast zstd, L1 `u32` CSR BM25 & flat-array `u32` CSR PPMI, hardware `AND + POPCNT` `b4`/`b2` dot products, O(1) append FTS5, zero-clone graph traversals, zero-waste memoized prefix hashing — **93.2 Goldi, 98.6% Recall, 0.1% Fault%, `$5.73` Cost [-28.6%], 3.50ms p95, `16W/0L/0T` vs `HeadroomCrush` `p=0.00003`, `15W/0L/1T` vs `v0.0.7` `p=0.00006`**) (`v0.0.8`, `v40 → v47b`, 16 workloads, 39 ablations, 36/36 integration tests)
- [ ] Optional `PyO3` Python bindings & C-ABI FFI bindings
- [ ] Optional `tree-sitter` feature flag for full AST-node SSA intervals
- [ ] Live SWE-bench / Terminal-Bench end-to-end LLM pass-rate evaluation suite

See the [open issues](https://github.com/aswin402/lattice/issues) for proposed features and known issues.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTRIBUTING -->
## Contributing

Contributions are warmly welcomed! If you have an algorithmic improvement, new benchmark workload, or provider adapter:

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/amazing-improvement`)
3. Run the verification gate (`just ci && just bench`)
4. Commit your Changes (`git commit -m 'feat: add amazing improvement'`)
5. Push to the Branch (`git push origin feature/amazing-improvement`)
6. Open a Pull Request

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- LICENSE -->
## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTACT -->
## Contact

**aswin402** — [GitHub Profile](https://github.com/aswin402) — `aswinvishal402@gmail.com`

Project Link: [https://github.com/aswin402/lattice](https://github.com/aswin402/lattice)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

LATTICE builds on foundational ideas from open-source harnesses and research literature:

* **Agent Harnesses & Engineering:** Anthropic Claude Code, OpenAI Codex, DeepSeek-V3.2, OpenCode (`opencode-dcp`/Sleev), Charmbracelet Crush, Pi & Oh My Pi (`oh-my-pi`), Nous Research Hermes Agent, Prime Intellect Prime Agent (RLM), Manus, Aider, OpenHands, Letta/MemGPT, Factory.ai, and Sourcegraph Amp.
* **Algorithms & Theory:** Kildall (1973), Weiser (1981), Cytron et al. (1991), Cooper–Harvey–Kennedy (2001), Andersen–Chung–Lang (FOCS 2006), Traag et al. Leiden (2019), Cilibrasi & Vitányi NCD (2005), Megiddo & Modha ARC (FAST 2003), Jiang & Zhang LIRS (2002), Yang et al. S3-FIFO (SOSP 2023), Leskovec et al. CELF (KDD 2007), Harshaw et al. Distorted Greedy (ICML 2019), Karlin et al. Ski-Rental (1994), Lindenbauer et al. *The Complexity Trap* (NeurIPS 2025), Santoni *CMV* (2026), Jia et al. *LazySweep* (2026), and Qi et al. *PORTAL* (2026).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[contributors-shield]: https://img.shields.io/github/contributors/aswin402/lattice.svg?style=for-the-badge
[contributors-url]: https://github.com/aswin402/lattice/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/aswin402/lattice.svg?style=for-the-badge
[forks-url]: https://github.com/aswin402/lattice/network/members
[stars-shield]: https://img.shields.io/github/stars/aswin402/lattice.svg?style=for-the-badge
[stars-url]: https://github.com/aswin402/lattice/stargazers
[issues-shield]: https://img.shields.io/github/issues/aswin402/lattice.svg?style=for-the-badge
[issues-url]: https://github.com/aswin402/lattice/issues
[license-shield]: https://img.shields.io/github/license/aswin402/lattice.svg?style=for-the-badge
[license-url]: https://github.com/aswin402/lattice/blob/main/LICENSE
[version-shield]: https://img.shields.io/badge/version-0.0.8-38BDF8.svg?style=for-the-badge
[changelog-url]: https://github.com/aswin402/lattice/blob/main/CHANGELOG.md
[Rust-badge]: https://img.shields.io/badge/Rust-000000?style=for-the-badge&logo=rust&logoColor=white
[Rust-url]: https://www.rust-lang.org/
[Forge-badge]: https://img.shields.io/badge/Forge-Build%20System-6366F1?style=for-the-badge
[Forge-url]: https://github.com/aswin402/lattice/blob/main/justfile
[Just-badge]: https://img.shields.io/badge/Just-Task%20Runner-0EA5E9?style=for-the-badge
[Just-url]: https://just.systems/
[SQLite-badge]: https://img.shields.io/badge/SQLite%20FTS5-003B57?style=for-the-badge&logo=sqlite&logoColor=white
[SQLite-url]: https://www.sqlite.org/fts5.html
[Zstd-badge]: https://img.shields.io/badge/Zstandard-RFC%208878-A855F7?style=for-the-badge
[Zstd-url]: https://facebook.github.io/zstd/
