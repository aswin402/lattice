# Changelog

All notable changes to **LATTICE** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.0.1] - 2026-12-18

### Added

#### Research & Empirical Foundation (`research/`)
- Comprehensive cross-harness technical research library (**3,089+ lines**, 100+ verified primary sources & GitHub issues) covering:
  - **9 Frontier & Open-Source Agent Harnesses:** Claude Code, OpenAI Codex (`openai/codex`), DeepSeek Harness (V3.2 / R1 / V4), OpenCode (`anomalyco/opencode` & `opencode-dcp`/Sleev), Charmbracelet Crush, Pi & Oh My Pi (`oh-my-pi`), Nous Research Hermes Agent, Prime Intellect Prime Agent (RLM), and the Mercury Ecosystem (Inception Labs Mercury dLLMs, Cosmic Stack `mercury-agent`, Mercury.com).
  - **Broader Ecosystem & Literature:** Manus, Aider, OpenHands, Letta/MemGPT, Sourcegraph Amp, Factory.ai, Cline/Roo Code, Block Goose, SWE-agent, Cursor, Windsurf, Mastra Observational Memory, Mem0, Zep/Graphiti, plus 41 arXiv papers (NoLiMa, RULER, Chroma Context Rot, Du et al. EMNLP 2025, JetBrains *The Complexity Trap*, Context-Folding, AgentFold, ACON, Focus, RLM, SWE-Pruner, LazySweep, CMV, PORTAL).
  - **Master Synthesis & Category A–E Bug Catalog** (`research/00_MASTER_SYNTHESIS_AND_BUG_MATRIX.md`).

#### LATTICE Core Engine — 7 Mathematical Zero-LLM Layers (`lattice/src/`)
- **Layer 0 — Immutable Storage & Grapheme-Safe Ingress:**
  - Content-addressed SHA-256 **Merkle Artifact Store** (`store/merkle.rs`) guaranteeing zero-loss conservation ($H(\mathcal{H}_t \mid \mathcal{D}_t, \mathcal{M}) = 0$) and atomic disk write-and-rename persistence.
  - Crash-safe append-only **Branching DAG Ledger** (`store/dag.rs`) with git-like `/branch`, `/switch`, `/rewind`, and Lowest Common Ancestor (LCA) lookup.
  - Bundled **SQLite + FTS5 BM25** cold session recall and zero-baseline tool/skill catalog (`store/fts_index.rs`).
  - **Grapheme-Safe Online Ingress Gate** (`ingress.rs`) with median-relative boilerplate detection, deterministic mid-log compiler diagnostic extraction, and single-turn Catch-22 overflow prevention.
- **Layer 1 — Compiler IR & Dataflow Analysis (`compiler/`):**
  - AST-scoped **Static Single Assignment (SSA)** world-state tracker with $O(1)$ Kildall forward reaching definitions (`R_kill`), `OUT_reach` live-out tracking, branch $\phi$-nodes, and **exact SSA Page-Fault Discrimination** (distinguishing controller eviction faults from legitimate external disk edits).
  - **Program Dependence Graph (PDG)** (`compiler/pdg.rs`) for $O(|V|+|E|)$ backward causal slicing and shortest causal radius computation.
  - **Cooper–Harvey–Kennedy Dominator** SESE verified sub-task folding (`compiler/dominators.rs`) preserving live-out boundary definitions intact.
- **Layer 2 — Formal Logic Invariant Guard (`invariants.rs`):**
  - Non-evictable logical floor $S_{\text{pin}}(t)$ protecting system root, active user constraints, unresolved errors, live uncommitted edits, and manual pins.
  - Deterministic **Tail Artifact & Failed-Attempts Manifest** decoupling loaded rules, artifact trails, and negative tool evidence from mutable message text.
  - Session-typed atomic **`ToolSpan`** product nodes making orphaned `tool_use`/`tool_result` crashes impossible by Rust's type system.
- **Layer 3 — Sublinear Heterogeneous Context Graph (`graph/`):**
  - Multi-language symbol/reference extractor and Aider-style Personalized PageRank **Repository Map** with exact binary-search token packing (`graph/symbols.rs`).
  - Heterogeneous `Turn ↔ Resource ↔ Symbol ↔ Error` graph running **Andersen–Chung–Lang (FOCS 2006) Local Push PPR** in $O(1/(\alpha_t\epsilon))$ with topology-derived restart rate $\alpha_t = (1 + r_{\text{eff}})^{-1}$ and **Tarjan Articulation-Point** bridge protection (`graph/context_graph.rs`).
  - **Leiden Community Detection** with connectedness refinement and parameter-free conductance $\phi(C)$ folding filter (`graph/leiden.rs`).
- **Layer 4 — Zero-LLM Information Theory (`info/`):**
  - Real **Zstandard (RFC 8878)** intrinsic entropy density $\rho(u) = C(u)/|u|$, cached prefix-dictionary marginal novelty $\Delta C(u \mid S)$, and single-dictionary frontier NCD (`info/compression.rs`).
  - Identifier-aware corpus-scaled **Okapi BM25** and bounded **Jensen-Shannon Divergence (JSD)** MAD phase-shift detector (`info/lexical.rs`).
- **Layer 5 — Adaptive OS Caching & Endogenous Goldilocks Solver (`cache/eviction.rs`, `optimizer.rs`):**
  - Resource-aware **Weighted ARC** ($T_1/T_2/B_1/B_2$ zero-constant ghost $p_t$), **S3-FIFO** one-hit filter, **LIRS** cyclic IRR tracker, and **Denning Working-Set Knee** $\Delta^*$.
  - **CELF / Distorted Greedy** submodular-minus-convex-dilution solver maximizing frontier coverage, orthogonal working-set resource coverage, cluster diversity, and `zstd` novelty minus cubic attention dilution and dual shadow cost—determining optimal context size $B_t^*$ endogenously with zero hardcoded thresholds.
- **Layer 6 — Prefix-Cache Economics & Certified Rewrites (`cache/lazysweep.rs`, `rewrite.rs`):**
  - Decoupled Mark-vs-Sweep **Online Ski-Rental / LazySweep** (deterministic 2-competitive and Karlin $e/(e-1)$ randomized) with $O(t)$ optimal cut frontier $i^*$ and zero-buy **PORTAL** visibility-mask pass-through.
  - Certified confluent algebraic rewrite engine $\{R_{\text{kill}}, R_{\text{stub}}, R_{\text{fold}}, R_{\text{unfold}}\}$ enforcing Subject Reduction, Strong Normalization, Confluence, and Zero-Loss Merkle Conservation.
- **Layer 7 — Closed-Loop Online Controller (`control.rs`):**
  - **Primal-Dual Mirror Descent** ($\lambda_t$), **AIMD** working-set envelope control, **EXP3 / Hedge** online signal weighting ($\mathbf{w}_t$), deterministic state-hash rot-loop detection, and unbiased live API `usage` bytes/token calibration.

#### Agent Harness Tools, Protocol Adapters & Multi-Agent Isolation (`lattice/src/features/`)
- 12 exposed context tools (`fetch_artifact`, `search_session`, `discover_tools`, `inspect_context_state`, `pin_invariant`, `unpin_invariant`, `branch_context`, `switch_branch`, `rewind_context`, `generate_repo_map`, `spawn_subagent`, `commit_subagent_handoff`).
- **Zero-Baseline Progressive Tool & Skill Router** (`tools_router.rs`) and **TTSR (Time-Traveling Stream Rules)** (`ttsr.rs`).
- **Multi-Agent Coordinator** (`subagents.rs`) with physically filtered tool registries, single-writer path locks, zero-copy Merkle discovery index, depth limits, and typed handoff contracts.
- **Universal Provider Protocol Adapters** (`adapters.rs`) for Anthropic, OpenAI Responses/Chat, DeepSeek-V3.2 (turn-scoped reasoning), PORTAL/SGLang, and Generic endpoints, with $O(n)$ pre-flight verification, SHA-256 prefix-stability telemetry, and cache-TTL keepalive monitoring.

#### Benchmark Arena, Scientific Iterations (`v0 → v5`) & Developer Experience
- 7-workload × 6-baseline × 9-metric quantitative benchmark arena (`lattice/src/bench/`) plus 10-variant controlled ablation suite.
- Iterated empirically through **5 versions (`v0 → v5`)**, improving Grand Mean Goldilocks score from `75.2` → **`87.4`** (#1 overall, +9.3 pts over runner-up), Recall from `52.7%` → **`96.4%`**, Faults from `18.5%` → **`3.1%`**, at lowest total billed cost (**$8.98** vs. $9.46–$25.10) with **100% invariant retention** and **0 crashes**.
- Added `docs/` documentation suite, Best-README-Template `README.md`, minimal geometric SVG logo/banner (`assets/`), `justfile` powered by `forge`, MIT `LICENSE`, and zero-warning integration test suite.
