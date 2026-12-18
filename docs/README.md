# LATTICE Documentation

Welcome to the documentation for **LATTICE** (*Liveness-Aware, Theory-Tuned, Invariant-Certified Context Engine*) `v0.0.6` — a universal, zero-separate-LLM, non-hardcoded mathematical context management engine for AI agent harnesses.

## Core Guides

| Document | What You'll Learn |
| :--- | :--- |
| [Getting Started](getting-started.md) | Installing `forge` and `just`, running recipes, and embedding `lattice` in any Rust agent loop |
| [Architecture Overview](architecture.md) | The 7-layer pipeline, Mermaid dataflow diagram, stratified KV stability zones, unified 4-regime chunk-aligned `LazySweep` + `LmCacheBlend`, Layer 3e `ClosedBlockWardTree` (anisotropic UCB + entropy beam), DRed TMS, Allen-13 bitemporal index, TrustLattice, Dual-Timescale Profiles, and bug-elimination proofs (A1–E3) |
| [Mathematical Foundations](math-foundations.md) | Exact equations for the Goldilocks submodular equilibrium, SSA liveness, `zstd` conditional entropy, ACL PPR, ARC/S3-FIFO/LIRS, LazySweep Ski-Rental, Mirror Descent/AIMD/EXP3, and algebraic rewrite theorems |
| [Tools, Features & Provider Adapters](tools-and-adapters.md) | All 19 SDK context tools, 13-tool multi-tenant MCP server, namespaced HTTP reverse proxy with CVE-2025-46570 `cache_salt` + wire-level quarantine + LMCache `/evict`, zero-baseline BM25 tool/skill routing, TTSR stream rules, shared-prefix subagent isolation, and all 8 provider adapters |
| [Benchmarks & Iteration Log](benchmarks.md) | 14-workload × 12-strategy × 9-metric arena, `v0 → v29` empirical evolution, and 28-variant layer-by-layer ablation proofs |

## Primary Research Library (`../research/`)

LATTICE was synthesized from a verified, source-cited audit of 15 frontier/OSS agent harnesses, memory engines, serving caches & sparse-attention frameworks, 47 academic papers, and 53 mathematical references:

1. [Master Synthesis & Real-World Bug Matrix](../research/00_MASTER_SYNTHESIS_AND_BUG_MATRIX.md)
2. [Frontier CLI Harnesses: Claude Code, OpenAI Codex & DeepSeek](../research/01_frontier_cli_harnesses.md)
3. [OSS Terminal Agents: OpenCode, Crush & Pi / Oh My Pi](../research/02_oss_agents_opencode_crush_ohmypi.md)
4. [Specialized Harnesses: Hermes Agent, Prime Agent (RLM) & Mercury](../research/03_hermes_prime_mercury.md)
5. [Broader OSS Ecosystem & Seminal Engineering Blogs](../research/04_ecosystem_and_blogs.md)
6. [Academic Papers, Benchmarks & Failure-Mode Catalog (2023–2026)](../research/05_papers_benchmarks_bugs.md)
7. [Mathematical, Logical & Algorithmic Theory Dossier](../research/06_math_algorithms_universal_theory.md)
8. [DOX & Headroom Architectural Analysis](../research/07_dox_and_headroom_analysis.md)
9. [Semantica & Supermemory Architectural Analysis](../research/08_semantica_and_supermemory_analysis.md)
10. [Latent Sparse Attention & LMCache Architectural Analysis](../research/09_lsa_and_lmcache_analysis.md)
