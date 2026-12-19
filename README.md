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
    <a href="CHANGELOG.md">Changelog (v0.0.9)</a>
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

Synthesized from a deep verified audit of **24+ agent harnesses, memory engines, serving caches, quantization engines, security models & knowledge formats** (Claude Code, OpenAI Codex, DeepSeek Harness, OpenCode, Charmbracelet Crush, Pi & Oh My Pi, Nous Hermes Agent, Prime Intellect Prime Agent/RLM, Mercury ecosystem, `agent0ai/dox`, `headroomlabs-ai/headroom`, `semantica-agi/semantica`, `supermemoryai/supermemory`, `Prefrontal-AI/latent-sparse-attention`, `LMCache/LMCache`, `zellige-ai/basinkv`, `tonbistudio/turboquant-pytorch`, `RyanCodrai/turbovec`, `GoogleCloudPlatform/knowledge-catalog` OKF v0.3, *Serena*, *OpenViking*, *Acon*, *CaMeL*, and *FastCDC-2020*) and **65+ academic papers**, **LATTICE** solves context management from first principles:

* **Zero Separate LLM / SLM, Zero Hardcoded Regexes & 100% Bit-Exact Determinism:** No summarizer model, judge SLM, or neural embedding model in the control loop; **9 of 10** hardcoded regexes replaced with single-pass $O(n)$ byte DFAs, a polyglot lexical FSM (`lexer.rs`), and token-class automata (only user-supplied `TtsrEngine` uses a single-pass `RegexSet`). Runs in **~3.11 ms p95 on CPU**, reproduces **100.0000% bit-identical scores & costs across runs**, and enforces **zero `.unwrap()` / `.expect()`** in production code.
* **Zero Hardcoded Magic Thresholds:** No `"compact at 80%"`, `"keep last 10 turns"`, or `"max_items = 20"`. Optimal working context $B_t^*$, sweep cadence, deep-cut frontiers $i^*$ (physical KV-block sweep quantum + online stub EMA + quartic residual rot + exact `prefix_stale` clash rent), Kneedle elbows, **Conjugate NIG BOCPD + Bhattacharyya–Ramdas Conformal E-Detector** drift bounds, **DtACI** adaptive conformal recall, **AdaGReS** pool-adaptive redundancy $\beta^*$, intrinsic-density Drain log budgets ($\rho = C(x)/|x|$), causal `ARC`/`S3-FIFO` + **4-bit TinyLFU** + **ACT-R/FSRS** activity-time stability, verified Denning (1968) working-set swap-in footprints $W(t, D^*)$, shifted-Beta Lloyd-Max `b4`/`b2` centroids, finite-$D$ spherical-cap floors, dynamic entropy beam widths $\lceil e^{H(p)}\rceil$, decoupled subspace UCB factors, and signal weights $\mathbf{w}_t$ emerge analytically from model specs, pricing, geometry, and closed-loop telemetry.
* **4-Tier Live-Zone Multi-Resolution Ladder, FastCDC-2020 Delta-Aliasing, Compact Structural Stubs & Unified 4-Regime Prefix/CacheBlend Optimality:** Structure-first `ContentRouter` compresses JSON/JSONL, CI logs (density-adaptive Drain clustering), git diffs (relative-density folding), RFC-4180 CSV & Markdown tables, YAML/TOML configs, and zero-regex polyglot FSM code skeletons *before* turns freeze into the KV cache; elides byte-identical re-reads via **`StubStatus::LiveAlias`** and minor sibling edits via newline-aligned **FastCDC-2020 Gear rolling chunking**; stabilizes volatile Zone-0 tokens via Turn-1 $O(n)$ Byte DFA + Turn $\ge 2$ Cross-Turn Token-Diff hoisting (`PrefixCacheAligner`, multi-block safe) + byte-anchored rolling chunk-chain telemetry; replaces swept history with 5.5× leaner compact structural stubs (zero stale head/tail bleed); and unifies Uncached (with verified Denning pre-paging), Strict Prefix, SSA/PDG-gated **LMCache CacheBlend**, **BasinKVLocal** (`B=16`), and **PORTAL** inside **Online Ski-Rental (`LazySweep`)**.
* **TurboVec `b4`/`b2` Tiered `ClosedBlockWardTree`, Orthogonal `SphereIndex` & 1-ULP `f64::next_down` Co-Fetch (Layer 3e):** Freezes prior epochs into Merkle-hashed closed blocks with interned `u32` CSR sparse centroids, analytical **TurboQuant shifted-Beta Lloyd-Max `b4` (4-bit warm) → `b2` (2-bit cold)** bit-plane quantization with 3-round full-width FWHT, RaBitQ length-renormalization, hardware `AND + POPCNT` scoring, zero-inverse-FWHT rotated-space cold compaction, Stage-1 zero-FN `[u64; 4]` Bloom bit-signatures, orthogonal `SphereIndex` radii `(r_struct, r_lex)`, zero-parameter 1-hop `f64::next_down` causal boundary co-fetch, surgical single-node `purge_nodes`, and N-LSA variance-ranked `FoldNode` unfolding.
* **Zero-LLM Semantic, Glossary & Structural Bridging:** Length-invariant **Char-3gram Dice morphology** + **Online Corpus NPMI/PPMI** + union-find **`GlossaryGraph`** synonym/acronym canonicalization (`k8s ↔ kubernetes`, `wal ↔ write_ahead_log`, `oidc ↔ openid_connect`, `slo ↔ service_level_objective`) + **Shannon-IDF Adamic-Adar 2-hop link prediction** + **3-stage FTS5 identifier-preserving cascade** + **Layer 6d `R_unfold_semantic`** recall bridge vocabulary and call-graph gaps without embeddings or separate LLMs.
* **2D Product IFC (`Trust × Confidentiality`), *Reverse CAPTCHA* Unicode Security, OKF v0.3 Epistemic Lifecycle & Deep 10-Layer Erasure:** Zero-regex **Unicode/UTS #39 confusable normalizer** (Unicode Tags `U+E0000..=U+E007F`, Variation Selectors, Bidi overrides, zero-width splitters) + case-preserving Base64 smuggling decoder + $O(n)$ token-class injection automaton + 2-stage entropy Secret Scanner; **2D Product IFC** (`propagate_ifc` + `check_sink_policy`) with default-deny `ToolCapabilities`; strict 64-char hex `MerkleStore` traversal guard; interval-aware `LineSpan` SSA + **SCC-safe DRed TMS** + **Allen-13 bitemporal algebra**; OKF v0.3 monotone **`verified.at >= generated.at`** auto-demotion, soft `review_after` `[STALE]` badges, bundle validation/ingest/export with symlink containment; proxy RFC 2104 HMAC-SHA256 **`cache_salt`** (CVE-2025-46570) + `lmcache.skip_save`; and atomic **10-layer `ErasureCoordinator`** scrubbing across active + inactive branches, `canonical_args_json`, `active_folds`, `DecisionLedger`, WAL disk rewrite, surgical WardTree purge, and LMCache `/evict` with SHA-256 `ErasureReceipt`s.
* **Formally Lossless, DOX-Scoped & Crash-Proof:** Content-addressed SHA-256 Merkle storage ($H(\mathcal{H}_t \mid \mathcal{D}_t, \mathcal{M}) = 0$), multi-harness **`ContractLattice`** (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.cursorrules`, `copilot-instructions.md` + argv-tokenized verification), session-typed atomic `ToolSpan` nodes, DAG LCA + SSA $\phi$-node subagent branch merging (`MergeSubagentBranch`), shared chunk-aligned subagent KV prefix inheritance, and confluent algebraic rewrites eliminate HTTP 400 crashes, compaction loops, and irreversible amnesia by construction.
* **Drop-In Multi-Tenant Servers & Complete 33-SDK / 34-MCP Tool Suite:** Built-in **MCP JSON-RPC 2.0 stdio server** (`lattice mcp`, **34 tools** with universal `namespace` isolation + `--model` presets), **HTTP/1.1 reverse proxy** (`lattice proxy` with `/ns/<ns>/...`, `/v1/messages`, `/v1/chat/completions`, `/v1/responses`, `GET /lattice/attribution`, `POST /lattice/compact`, `POST /lattice/forget`, `?start_line=&end_line=` artifact slicing, 64 MiB body cap, `--inject-cache-salt`, `--lmcache-controller`, wire-level quarantine + `lmcache.skip_save`, and idempotency deduplication), **JSONL trace replay evaluator** (`lattice eval`), **33 SDK context tools** (including `ExplainTokenAttribution`, `ForecastContextBudget`, `CompactWithFocus`, `ExportHandoffPacket`, `ListSymbols`, `ReadSymbol`, `PinWithLease`, `ListPins`, `BrowseContextTree`, `MergeSubagentBranch`), single-pass `RegexSet` TTSR stream rules, Schema-Key-Intersection Bayesian TOIN, PageRank Repo Map, and **9 provider adapters**.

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

Evaluated across **20 multi-turn, structured-data, DOX-monorepo, polyglot-semantic, epistemic-conflict, multi-phase-profile, LMCache CacheBlend, ultra-long 6-epoch tree, OKF zero-overlap glossary, BasinKV `B=16` scale, FastCDC polyglot-format, volatile-diff, gradual-drift, obfuscated-security & adversarial workloads (`W1`–`W20`)** against **7 reference baselines** plus frozen `LATTICE(v0.0.8)`–`LATTICE(v0.0.1)` (`just bench`), with exact paired two-sided McNemar significance testing:

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | p95ms ↓ | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.9`** | **94.0** | **98.9%** | **0.1%** | **0.25** | **$5.93** | **71.5%** | **11,588** | **100%** | **3.11** | **0** |
| `LATTICE v0.0.8` | 92.6 | 98.5% | 0.1% | 0.41 | $6.53 | 73.5% | 14,556 | 98% | 2.99 | 0 |
| `LATTICE v0.0.7` | 91.0 | 98.0% | 0.6% | 0.59 | $9.15 | 71.3% | 18,306 | 98% | 3.74 | 0 |
| `LATTICE v0.0.6` | 90.9 | 97.8% | 0.5% | 0.59 | $9.14 | 71.5% | 18,321 | 98% | 3.71 | 0 |
| `LATTICE v0.0.5` | 90.9 | 97.8% | 0.5% | 0.60 | $9.13 | 71.5% | 18,336 | 98% | 3.65 | 0 |
| `LATTICE v0.0.3` | 90.5 | 98.1% | 0.5% | 0.63 | $9.02 | 71.5% | 18,239 | 97% | 3.60 | 0 |
| `LATTICE v0.0.2` | 90.0 | 96.3% | 0.6% | 0.62 | $8.84 | 71.9% | 17,985 | 97% | 3.40 | 0 |
| `LATTICE v0.0.1` | 88.4 | 95.4% | 0.6% | 0.64 | $11.15 | 69.4% | 19,297 | 92% | 3.21 | 0 |
| `B2:Fixed80%` | 81.6 | 96.0% | 0.5% | 1.95 | $18.98 | 75.9% | 44,100 | 79% | 0.03 | 1 |
| `B4:PureLRU` | 81.5 | 84.8% | 9.7% | 0.56 | $26.87 | 37.8% | 19,380 | 94% | 0.02 | 0 |
| `B6:HeadroomCrush` | 80.6 | 97.5% | 0.0% | 1.75 | $17.44 | 78.2% | 37,715 | 94% | 0.38 | 47 |
| `B3:ObsMask(M=10)` | 76.9 | 82.3% | 1.1% | 0.79 | $42.66 | 21.0% | 25,511 | 94% | 0.03 | 8 |
| `B5:LossyLLMSum` | 73.4 | 83.1% | 6.0% | 0.53 | $29.40 | 64.1% | 18,934 | 47% | 10.21 | 2 |
| `B0:KeepAll` | 66.0 | 97.5% | 0.0% | 2.31 | $28.88 | 77.2% | 62,707 | 94% | 0.04 | 105 |
| `B1:SlidingWin(10)` | 62.6 | 81.1% | 1.1% | 0.78 | $44.17 | 14.1% | 25,054 | 26% | 0.03 | 8 |

> **Paired Exact Two-Sided McNemar Significance (`just bench`):** `LATTICE v0.0.9` vs `B6:HeadroomCrush` = **`20W / 0L / 0T` (`p = 0.00000 < 0.05` — unanimous clean sweep, `0` vs `47` crashes!)** · vs `B3:ObsMask(M=10)` = **`20W / 0L / 0T` (`p = 0.00000 < 0.05` — first-ever 20/20 clean sweep against EVERY external baseline!)** · vs `LATTICE v0.0.8` = **`17W / 0L / 3T` (`p = 0.00002 < 0.05` — zero losses, `-39.0%` rot, `-20.4%` tokens, `-9.3%` cost, `100%` vs `98%` invariants!)**.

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

# Run the 20-workload x 15-strategy benchmark arena + Paired Exact McNemar Significance
just bench

# Run the 44-variant controlled scientific ablation study
just ablate

# Run the W6 adversarial bug & protocol torture suite (A1-E3)
just stress

# Exercise all 33 SDK context tools, OKF v0.3 bundles, GlossaryGraph, DOX contracts, TTSR, RepoMap & subagent isolation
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
  * [Ecosystem & Blogs](research/04_ecosystem_and_blogs.md) · [Papers, Benchmarks & Bugs](research/05_papers_benchmarks_bugs.md) · [Math & Algorithms Theory](research/06_math_algorithms_universal_theory.md) · [DOX & Headroom Analysis](research/07_dox_and_headroom_analysis.md) · [Semantica & Supermemory Analysis](research/08_semantica_and_supermemory_analysis.md) · [LSA & LMCache Analysis](research/09_lsa_and_lmcache_analysis.md) · [BasinKV, TurboQuant, TurboVec & OKF Analysis](research/10_basinkv_turboquant_turbovec_okf_analysis.md) · [Codebase Audit & Frontier Research](research/11_codebase_audit_and_frontier_research.md)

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
- [x] First-principles algorithmic & systems-kernel breakthroughs: causal `ARC T2`/`S3-FIFO` scan immunity + canonical target-stem anchor matching + exact CacheBlend $r$-costing & $(1-r)$ clash floor, verified Denning (1968) working-set shield & lossless Merkle swap-in pre-paging (`W4_CyclicLoop` `2.4%` single-fault optimum, beating `ObsMask`!), KV-preserving SSA Read-Alias (`StubStatus::LiveAlias`, `W2_LogSpill` `98.4` beating `HeadroomCrush`!), intrinsic-density-adaptive Drain log budget, and fast systems kernels (`v0.0.8`, `v40 → v47b`, 16 workloads, 39 ablations, 36/36 integration tests)
- [x] Forensic audit, zero-regex migrations & frontier math/tooling breakthroughs: 2D Product IFC (`Trust × Confidentiality`) + *Reverse CAPTCHA* Unicode/UTS #39 confusable/Base64/entropy security + strict Merkle traversal guard + default-deny `ToolCapabilities` + deep inactive-branch/`args_json`/`DecisionLedger` erasure, Turn-1 Byte DFA + Turn $\ge 2$ Cross-Turn Token-Diff Zone-0 hoisting, zero-regex Polyglot Lexical FSM (`lexer.rs`) + structure-first `ContentRouter` (YAML/TOML, JSONL, RFC-4180 CSV/Markdown) + FastCDC-2020 Gear delta-aliasing, deep-cut `LazySweep` + 5.5× leaner compact structural stubs, 4-bit TinyLFU + ACT-R/FSRS activity-time stability + phase-boundary demotion, Conjugate NIG BOCPD + Conformal E-Detector + DtACI + AdaGReS, 3-stage identifier-preserving FTS5, **33 SDK tools / 34 universal-namespace MCP tools** (`ExplainTokenAttribution`, `ForecastContextBudget`, `CompactWithFocus`, `ExportHandoffPacket`, `ListSymbols`, `ReadSymbol`, `PinWithLease`, `ListPins`, `BrowseContextTree`, `MergeSubagentBranch`), `/lattice/attribution` & `/lattice/compact` proxy routes, and `--model` CLI presets — **94.0 Goldi, 98.9% Recall, 0.1% Fault%, 0.25 Rot [-39%], `$5.93` Cost [-9.3%], 11,588 MeanTok [-20.4%], 100% Invariants, 3.11ms p95, unanimous `20W/0L/0T` clean sweep vs `HeadroomCrush` AND `ObsMask`, `17W/0L/3T` zero losses vs `v0.0.8`** (`v0.0.9`, `v48 → v59`, 20 workloads, 44 ablations, 43/43 integration tests)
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
[version-shield]: https://img.shields.io/badge/version-0.0.9-38BDF8.svg?style=for-the-badge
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
