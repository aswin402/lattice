# LATTICE Documentation

Welcome to the documentation for **LATTICE** (*Liveness-Aware, Theory-Tuned, Invariant-Certified Context Engine*) `v0.0.11` — a universal, zero-separate-LLM, zero-hardcoded-regex, non-hardcoded mathematical context management engine for AI agent harnesses.

## Core Guides

| Document | What You'll Learn |
| :--- | :--- |
| [Getting Started](getting-started.md) | Installing `forge` and `just`, running recipes, and embedding `lattice` in any Rust agent loop |
| [Architecture Overview](architecture.md) | The 7-layer pipeline, Mermaid dataflow diagram, stratified KV stability zones, **MiniMax `MFlashKV`/`MSA2`/`PureLRU`** prefill/phase warmup + 2-step Markov lookahead demand paging + 2-tier HBM/4 KiB NVMe SSD `LazySweep` + bounded `PureLruPool` + 4 KiB page-aligned cold packfile, Turn-1 Byte DFA + Turn $\ge 2$ Cross-Turn Token-Diff Zone-0 hoisting, **DeepSeek Engram** conditional phrase memory & static boilerplate offloading, **CSA2/DSA/NSA/MSA2/HCA** hierarchy + **Twilight** sort-free Top-$p$ nucleus, **IterResearch** Markovian reset + Two-Scale folding + Zero-Duplication Deterministic Host Backstops, **Skip-Observation BOCPD** + **Wilson-UCB** + **CompactionRL/EXP3-IX** + **3-Tier Loop Guards** + **Agent-R**, TITO wire freeze + piggybacked Ski-Rental `clear_thinking` + cache-safe `MediaFrame` tiering, 2D Product IFC + *Reverse CAPTCHA* Unicode security, zero-regex Polyglot Lexical FSM + FastCDC-2020, deep-cut `LazySweep`, 4-bit TinyLFU + ACT-R/FSRS, TurboVec `b4`/`b2` WardTree, `GlossaryGraph`, OKF v0.3, DRed TMS, Allen-13 bitemporal index, and bug-elimination proofs (A1–E3) |
| [Mathematical Foundations](math-foundations.md) | Exact equations for the Goldilocks submodular equilibrium, Twilight Top-$p$ nucleus, AdaGReS redundancy, SSA liveness, `zstd` conditional entropy, Engram prime-modulo hashing & Beta collision gating, ACL PPR, ARC/S3-FIFO/LIRS/TinyLFU/ACT-R, 2-step Markov lookahead posteriors, 5-regime deep-cut/frontier/MFlashKV 2-tier HBM+SSD LazySweep Ski-Rental (incl. `clear_thinking` & hybrid DeltaNet replay), Conjugate NIG + Skip-Obs BOCPD, Conformal E-Detector, DtACI, Wilson-UCB, Mirror Descent/AIMD/EXP3-IX, and algebraic rewrite theorems |
| [Tools, Features & Provider Adapters](tools-and-adapters.md) | All **37 SDK context tools**, **38-tool universal-namespace MCP server** (incl. `InspectStorageAndPrefetch`, `EvaluateSubagentSplit`, `TriggerMarkovReset`, `InspectLoopAndBackstops`, attribution, budget forecasting, focused compaction, handoff packets, Serena-style symbol tools, OpenViking L0/L1/L2 tree, LCA+SSA $\phi$-merge, OKF v0.3 bundles & wikilink glossary), bounded `PureLruPool` multi-tenant `--max-namespaces`, 3-stage FTS5 cascade, namespaced HTTP reverse proxy (incl. GLM-5.4 forced-thinking guard, DeepSeek/MiniMax/MFlashKV hygiene, CVE-2025-46570 `cache_salt`, wire-level quarantine, LMCache `/evict`), 18 `--model` CLI presets, single-pass `RegexSet` TTSR, shared-prefix subagent isolation, and all **14 provider adapters** |
| [Benchmarks & Iteration Log](benchmarks.md) | 26-workload × 17-strategy × 9-metric arena + exact paired McNemar significance (`26W/0L/0T` vs `HeadroomCrush` AND `ObsMask`, `3W/0L/23T` zero losses vs `v0.0.10`, `11W/0L/15T` `p=0.00098` vs `v0.0.9`), `v0 → v68` empirical evolution, and 54-variant layer-by-layer ablation proofs |

## Primary Research Library (`../research/`)

LATTICE was synthesized from a verified, source-cited audit of 30+ frontier/OSS agent harnesses, labs, memory engines, serving caches, quantization engines, security models & knowledge formats, 95+ academic papers, and 75+ mathematical references:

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
11. [BasinKV, TurboQuant, TurboVec & OKF v0.3 Architectural Analysis](../research/10_basinkv_turboquant_turbovec_okf_analysis.md)
12. [Forensic Codebase Audit & 2025–2026 Frontier Research Synthesis](../research/11_codebase_audit_and_frontier_research.md)
13. [4-Frontier-Lab Synthesis: DeepSeek, MiniMax, Zhipu GLM & Alibaba Qwen/Tongyi](../research/12_chinese_frontier_labs_deepseek_minimax_glm_qwen.md)
14. [MiniMax MFlashKV, MSA2 & PureLRU SSD KV-Cache Co-Design](../research/13_minimax_mflashkv_ssd_kv_cache.md)
