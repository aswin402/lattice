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
    <a href="CHANGELOG.md">Changelog (v0.0.5)</a>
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

Synthesized from a deep verified audit of **13 agent harnesses, memory engines & context frameworks** (Claude Code, OpenAI Codex, DeepSeek Harness, OpenCode, Charmbracelet Crush, Pi & Oh My Pi, Nous Hermes Agent, Prime Intellect Prime Agent/RLM, Mercury ecosystem, `agent0ai/dox`, `headroomlabs-ai/headroom`, `semantica-agi/semantica`, and `supermemoryai/supermemory`) and **43 academic papers**, **LATTICE** solves context management from first principles:

* **Zero Separate LLM / SLM:** No summarizer model, judge SLM, or neural reranker in the control loop — runs in **~6.7 ms p95 on CPU** with **zero `.unwrap()` / `.expect()`** in production code.
* **Zero Hardcoded Magic Thresholds:** No `"compact at 80%"`, `"keep last 10 turns"`, or `"max_items = 20"`. Optimal working context $B_t^*$, sweep cadence, cut frontiers $i^*$, Kneedle elbows, MAD/CUSUM anomaly bounds, recency/frequency mix $p_t$, graph restart $\alpha_t$, and signal weights $\mathbf{w}_t$ emerge analytically from model specs, pricing, and closed-loop telemetry.
* **4-Tier Live-Zone Multi-Resolution Ladder & Prefix-Cache Optimal:** Compresses JSON arrays, CI logs (Drain clustering), git diffs, CSV/Markdown tables, and polyglot code skeletons (Rust/TS/Go/Python indentation/Ruby `end`) *before* turns freeze into the KV cache, stabilizes volatile Zone-0 timestamps/UUIDs via **`PrefixCacheAligner`** hoisting, separates durable **Dual-Timescale Static/Dynamic Profiles** flushed ONLY at sweep boundaries, and decouples logical marking from physical sweeping via **Online Ski-Rental (`LazySweep`)** + native **PORTAL** visibility masks.
* **Zero-LLM Semantic & Structural Bridging:** Length-invariant **Char-3gram Dice morphology** + **Zero-Redundancy Online Corpus NPMI/PPMI** co-occurrence expansion + **Shannon-IDF Adamic-Adar 2-hop link prediction** + **Layer 6d `R_unfold_semantic`** recall bridge vocabulary and call-graph gaps (`authenticate ↔ authenticator`, `payment ↔ ledger_settlement`, 2-hop AST callers) without embeddings or separate LLMs.
* **Epistemic Truth Maintenance, Trust Quarantine & Zero-Residue Erasure:** Interval-aware `LineSpan` `Extends` vs `Updates` SSA + **SCC-safe DRed TMS**, full **13-relation Allen (1983) bitemporal algebra** + TTL expiry & conflict telemetry, **4-tier `TrustLattice`** (engine + wire-level proxy indirect prompt-injection quarantine, multi-source corroboration, credibility-weighted conflict resolution), provenance-bound **`DecisionLedger`**, atomic cross-restart **`epistemic_state.json`** persistence, and atomic **9-layer `ErasureCoordinator`** (with WAL disk rewrite) emitting verifiable SHA-256 `ErasureReceipt`s.
* **Formally Lossless, DOX-Scoped & Crash-Proof:** Content-addressed SHA-256 Merkle storage ($H(\mathcal{H}_t \mid \mathcal{D}_t, \mathcal{M}) = 0$), hierarchical **`ContractLattice`** (`AGENTS.md` semilattice + SSA drift tracking), session-typed atomic `ToolSpan` nodes, and confluent algebraic rewrites eliminate HTTP 400 crashes, compaction loops, and irreversible amnesia by construction.
* **Drop-In Multi-Tenant Servers & Batteries-Included Suite:** Built-in **MCP JSON-RPC 2.0 stdio server** (`lattice mcp`, **13 tools** including `lattice_query_bitemporal` + multi-tenant `namespace` isolation), **HTTP/1.1 reverse proxy** (`lattice proxy` with `/ns/<ns>/...` tenant routing, wire-level prompt-injection quarantine + forensic Merkle archival, SHA-256 `x-idempotency-key` deduplication, and `POST /lattice/forget`), **JSONL trace replay evaluator** (`lattice eval`), **19 SDK context tools**, SQLite FTS5 cold recall with contextualized AST breadcrumbs, progressive BM25 tool/skill routing, TTSR stream rules, Bayesian online TOIN, causal Failure→Fix lessons, PageRank Repo Map, DAG branching, physically isolated subagents, and 6 provider adapters.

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

Evaluated across **12 multi-turn, structured-data, DOX-monorepo, polyglot-semantic, epistemic-conflict, multi-phase-profile & adversarial workloads (`W1`–`W12`)** against **7 reference baselines** plus frozen `LATTICE(v0.0.3)`, `LATTICE(v0.0.2)`, and `LATTICE(v0.0.1)` (`just bench`):

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.5`** | **91.3** | **97.3%** | **0.8%** | **0.52** | **$6.71** | **70.0%** | **16,844** | **100%** | **0** |
| `LATTICE v0.0.3` | 90.6 | 97.0% | 0.8% | 0.56 | $6.96 | 69.6% | 16,755 | 98% | 0 |
| `LATTICE v0.0.2` | 90.2 | 95.3% | 0.8% | 0.55 | $6.60 | 70.1% | 16,504 | 98% | 0 |
| `LATTICE v0.0.1` | 88.3 | 93.4% | 0.8% | 0.60 | $8.83 | 67.6% | 18,198 | 95% | 0 |
| `B4:PureLRU` | 79.8 | 79.2% | 15.6% | 0.49 | $21.87 | 35.7% | 19,762 | 98% | 0 |
| `B2:Fixed80%` | 78.8 | 95.4% | 0.8% | 2.03 | $16.61 | 71.6% | 48,226 | 73% | 1 |
| `B6:HeadroomCrush` | 77.1 | 97.9% | 0.0% | 1.66 | $15.66 | 75.0% | 39,537 | 98% | 47 |
| `B3:ObsMask(M=10)` | 74.4 | 82.2% | 1.4% | 1.00 | $38.40 | 19.1% | 34,024 | 98% | 8 |
| `B5:LossyLLMSum` | 68.2 | 77.7% | 9.6% | 0.56 | $27.23 | 56.8% | 22,063 | 43% | 2 |
| `B1:SlidingWin(10)` | 59.8 | 80.2% | 1.4% | 0.98 | $39.94 | 13.7% | 33,627 | 27% | 8 |
| `B0:KeepAll` | 52.7 | 97.9% | 0.0% | 2.62 | $26.50 | 73.7% | 78,994 | 98% | 105 |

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

# Run the 12-workload x 11-strategy benchmark arena (LATTICE v0.0.5 vs v0.0.3 vs v0.0.2 vs v0.0.1 vs 7 baselines)
just bench

# Run the 22-variant controlled scientific ablation study
just ablate

# Run the W6 adversarial bug & protocol torture suite (A1-E3)
just stress

# Exercise all 19 context tools, DOX contracts, TTSR, RepoMap, DAG branching & subagent isolation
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
  * [Ecosystem & Blogs](research/04_ecosystem_and_blogs.md) · [Papers, Benchmarks & Bugs](research/05_papers_benchmarks_bugs.md) · [Math & Algorithms Theory](research/06_math_algorithms_universal_theory.md) · [DOX & Headroom Analysis](research/07_dox_and_headroom_analysis.md) · [Semantica & Supermemory Analysis](research/08_semantica_and_supermemory_analysis.md)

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
[version-shield]: https://img.shields.io/badge/version-0.0.5-38BDF8.svg?style=for-the-badge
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
