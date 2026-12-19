# LATTICE Architecture Overview

**LATTICE** (*Liveness-Aware, Theory-Tuned, Invariant-Certified Context Engine*) replaces brittle hardcoded compaction thresholds, fragile regexes, and lossy auxiliary summarization LLMs with a **7-layer closed-loop mathematical control plane** running in **~3.09 ms p95 on CPU** across **14 provider adapters**.

---

## Core Design Axioms

1. **Zero Separate LLM / SLM Dependency:** No summarizer model, judge SLM, or mandatory neural embedding model sits inside the context controller.
2. **Zero Hardcoded Magic Thresholds:** No `"compact at 80%"`, `"keep last 10 turns"`, `"truncate at 2,000 chars"`, or `"damping = 0.85"`. Optimal working context $B_t^*$, sweep epochs, cut frontiers $i^*$, recency/frequency balance $p_t$, and signal weights $\mathbf{w}_t$ self-calibrate mathematically.
3. **Endogenous Goldilocks Equilibrium:** Balances **Context Rot** (too high) against **Information Starvation** (too low) via monotone submodular coverage minus strictly convex attention dilution.
4. **Decoupled Mark-vs-Sweep KV-Cache Optimality:** Logical marking never breaks server-side prefix caches; physical prefix rewrites execute strictly via Online Ski-Rental (`LazySweep`) break-even math.
5. **Formally Lossless & Crash-Proof:** Content-addressed SHA-256 Merkle storage ($H(\mathcal{H}_t \mid \mathcal{D}_t, \mathcal{M}) = 0$) plus session-typed atomic `ToolSpan` nodes and confluent algebraic rewrites eliminate protocol 400s and irreversible amnesia by construction.

---

## Seven-Layer Pipeline

```mermaid
flowchart TD
    Event["Turn / Tool Event e_t"] --> L0["Layer 0: Merkle Store M + DAG + Live-Zone ContentRouter (JSON/Log/Diff/Tabular/Code) + Ingress Gate"]
    L0 --> L1["Layer 1: Compiler IR (AST-Scoped SSA, R_kill, Causal Failure->Fix Lessons, PDG Slice, SESE Dominators)"]
    L0 --> L4["Layer 4: Zero-LLM Info Theory (zstd Density rho, Cached Prefix-Dict Delta-C, Corpus BM25, JSD Phase Shift)"]
    L1 --> L2["Layer 2: Formal Logic Pinning Guard (S_pin + DOX ContractLattice + Tail Manifest)"]
    L1 --> L3["Layer 3: Heterogeneous Context Graph G_t (Symbols + ACL Local PPR + Tarjan Bridges + Leiden + BM25 Tool Router)"]
    L2 --> L5["Layer 5: Goldilocks Optimizer (CELF Submodular Max - Quartic Phi_attn - lambda_t L + ARC/S3-FIFO/LIRS)"]
    L3 --> L5
    L4 --> L5
    L5 --> Mark["Logical Marking Set: LIVE vs DEAD (Zero Prefix Mutation)"]
    Mark --> L6{"Layer 6: Online Ski-Rental / LazySweep + PrefixCacheAligner"}
    L6 -- "No (Rent)" --> Append["Append-Only Byte-Faithful Frozen Prefix (~90-95% KV-Cache Hit)"]
    L6 -- "Yes (Buy) or PORTAL" --> ARS["Certified Confluent Rewrites {R_kill, R_stub, R_fold} over 4-Tier Ladder (Full->Crushed->Stub->Fold)"]
    ARS --> Emit["Provider Protocol Adapter (Volatile Zone-0 Hoisting + Atomic ToolSpan + SHA-256 Frozen-Prefix Proof)"]
    Append --> Emit
    Emit --> LLM["Primary Agent LLM (Universal — Any Provider/Window)"]
    LLM --> L7["Layer 7: Closed-Loop Control (Zero-Lag AIMD, Mirror Descent lambda_t, EXP3 w_t, Bayesian TOIN, Usage Calibration)"]
    L7 --> L5
```

---

## Stratified Stability Zones (Prefix-Cache Hygiene)

LATTICE organizes rendered prompts in monotonically decreasing stability order:

```text
[ Zone 0: Immutable Prefix ]  ||  [ Zone 1: Stable Working Set (T2) ]  ||  [ Zone 2: Volatile Tail + State Anchor ]
  • Static System Root              • Pinned Constraints                     • Active ToolSpans (T1)
  • Canonical Sorted Core Tools     • Verified FoldNodes                     • Tail Artifact & Failed-Attempts Manifest
  • Zero Dynamic Timestamps         • Rare Cold-Epoch Sweeps                 • Lazily Activated Extension Tools
```

* **Zone 0** carries a monitored SHA-256 digest (`zone0_prefix_busts == 0` invariant). **`PrefixCacheAligner` (Layer 6c)** eliminates all hardcoded regexes in favor of a Turn-1 single-pass $O(n)$ Byte DFA (calendar-validated RFC-3339 timestamps, RFC-4122 UUIDs, 3-part base64url JWS, context-keyed Unix epochs with no Y2033 cutoff, and runtime hex nonces leaving static Git SHAs untouched) plus Turn $\ge 2$ Cross-Turn Token-Diff volatility hoisting (`<LATTICE_VOLATILE_DIFF_k>`) and multi-block-safe `stabilize_zone0_blocks`, computes O($|\text{messages}|$) byte-anchored rolling chunk-chain divergence matching vLLM/LMCache chunked prefix cache physics, and cryptographically verifies bit-for-bit byte equality across `[0..frozen_count)` via collision-free memoized `PrefixStabilityMonitor` SHA-256 hashes.
* **KV-Preserving SSA Read-Alias (`StubStatus::LiveAlias`) & FastCDC-2020 Gear Delta-Aliasing (Layer 1a & 0a):** Byte-identical re-reads of an already-live verbatim `Outcome::Full` file keep the frozen prefix node alive (`0` prefix kills, `0` duplicate rot) and emit an ultra-compact tail `LiveAlias` stub with a 1-hop PDG edge (`repair_dangling_live_aliases` ensures safe dereference across sweeps/rewinds). For minor sibling edits/reads in the same directory/stem, newline-aligned **FastCDC-2020 Gear rolling chunking** (`fastcdc_chunk_lines`, `render_fastcdc_partial_alias`) emits lossless chunk-referenced delta aliases.
* **Causal `ARC T2`/`S3-FIFO` + 4-Bit TinyLFU + ACT-R/FSRS Activity-Time Stability, Phase-Boundary Demotion & Verified Denning Working-Set Swap-In (Layers 5a, 6d, 7):** `AdaptiveCachePrior` combines dataflow-only causal updates with a 4-bit **TinyLFU** Count-Min Sketch, **ACT-R/FSRS** activity-time stability with grace-windowed `retention_prior_v9`, Empirical-Bayes T2 hit tracking, and `on_phase_shift_demote(protected_keys)` (shedding stale prior-phase anchors on phase shifts while protecting semantically recalled nodes). Verified Layer-1a SSA page faults trigger Denning (1968) working-set expansion (`on_denning_working_set`) and lossless Merkle pre-paging.
* **Deep-Cut Unified 4-Regime `LazySweep` + 5.5× Leaner Compact Structural Stubs, AdaGReS, Conjugate NIG BOCPD + Conformal E-Detector & DtACI (Layers 4, 5b, 6a, 7):**
  - `LazySweepScheduler::evaluate_v9` combines quartic residual rot, super-$L_{\text{eff}}$ deep-cut penalty, exact `prefix_stale` residual Context-Clash rent, quadratic Context-Clash severity scaling, physical KV-block minimum non-stale sweep quantum (`cache_block_tokens.max(128)`), Context-Clash cut dominance, and online `observed_stub_tokens_ema`, paired with **`apply_sweep_rewrites_v9` compact structural stubs** (~34 tok `SupersededBy` with zero stale head/tail/symbol bleed, ~44 tok `Offloaded` preserving lossless Merkle refs, while keeping full `IngressSpilled` previews).
  - `PhaseShiftDetector::observe_with_bocpd` augments JSD+MAD with exact Lanczos `ln_gamma` Student-$t$ Conjugate NIG **BOCPD** + **Bhattacharyya–Ramdas Conformal E-Detector** catching gradual domain drift; `OnlineController::update_turn_v9` adds **DtACI** (4-rate Hedge pinball-loss conformal recall) + physical-prefix bloat feedback; `solve_goldilocks_context_v9` adds monotone CELF with **AdaGReS** closed-form pool-adaptive redundancy $\beta^* = \bar{\rho}_{\text{pool}} / (\bar{\rho}_{\text{pool}} + \sigma_r + 0.08)$.
* **Layer 3e: TurboVec `b4`/`b2` Tiered `ClosedBlockWardTree`, Hardware `AND + POPCNT` Scoring, Orthogonal `SphereIndex`, 1-ULP `f64::next_down` Co-Fetch & Variance-Ranked Folding (`src/info/quantizer.rs`, `src/graph/hierarchy_tree.rs`):** On long trajectories ($\ge 72$ turns), strictly prior epochs freeze into Merkle-hashed closed blocks partitioned via bounded Ward agglomerative clustering over interned `u32` CSR sparse vectors (with atomic causal `Write → Verify` / `TestFail → FixWrite` micro-pools and safe `reset()` clearing `node_vecs` on branch switches/rewinds). Each closed block is encoded using pure-Rust analytical shifted-Beta Lloyd-Max **TurboVec `b4` (4-bit warm)** bit-planes with 3-round full power-of-2 orthonormal FWHT and RaBitQ length-renormalization, automatically demoting cold blocks older than $\lceil\sqrt{B}\rceil$ to **`b2` (2-bit cold)** directly in rotated space (`demote_to_b2`) and scoring via hardware `AND + u64::count_ones()`, with Stage-1 zero-FN `[u64; 4]` rejection, orthogonal `SphereIndex` radii `(r_struct, r_lex)`, 1-hop `f64::next_down` causal boundary co-fetch, surgical single-node `purge_nodes`, and N-LSA variance-ranked `FoldNode` unfolding.
* **Zero-Regex Polyglot Lexical FSM, Structure-First `ContentRouter` & Fast Systems Kernels (`src/transform/lexer.rs`, `src/transform/`):** Single-pass zero-regex lexical FSM handles nested `/* */`, Rust lifetimes & `r#"..."#`, Python triple-quotes, JS `${...}` templates, Go receivers, C++/Java/C# return-type methods, TS arrows, and Serena-style `extract_symbol_spans`/`read_symbol_body` (replacing all 3 regexes in `graph/symbols.rs`). Structure-first `classify_content` routes JSON/JSONL, RFC-4180 CSV + Markdown tables, YAML/TOML `ContentKind::Config`, relative-density unified diffs, density-adaptive Drain logs, and polyglot code skeletons before checking tool names, backed by Schema-Key-Intersection Bayesian TOIN, thread-local fast zstd, L1 `u32` CSR BM25/PPMI, and 3-stage identifier-preserving SQLite FTS5.
* **SCC-Safe DRed TMS, `GlossaryGraph`, Interval-Aware `LineSpan` SSA & Allen-13 Bitemporal Algebra (Layers 1d & 1e):** `SsaTracker::apply_effects_with_spans` classifies partial-file reads via `LineSpan` interval algebra (`Extends` vs `Updates`), `record_phi_merge` wires DAG LCA subagent branch merges, `TruthMaintenanceGraph` runs well-founded least-fixpoint Delete-and-Rederive retraction across `Updates`/`Extends`/`Derives`/`SupersededBy` + OKF markdown footnote citations, `GlossaryGraph` bridges zero-overlap NoLiMa acronyms via union-find + max-envelope hybrid BM25, and `BitemporalIndex` tracks all 13 Allen (1983) interval relations + soft `review_after` `[STALE]` badges + `ttl_turns` expiry.
* **2D Product IFC (`Trust × Confidentiality`), *Reverse CAPTCHA* Unicode Security, OKF v0.3 Epistemic Lifecycle, CVE-2025-46570 Isolation & Deep 10-Layer Erasure (Layers 2c, 2d, 0f, 6e):** `TrustLattice` replaces hardcoded regex/string lists with a **Reverse CAPTCHA Unicode normalizer** (Unicode Tags `U+E0000..=U+E007F`, Variation Selectors Supplement, Bidi overrides, zero-width splitters, UTS #39 Cyrillic/Greek/fullwidth confusables), case-preserving Base64 smuggling decoder, $O(n)$ token-class injection automaton, zero-regex 2-stage entropy Secret Scanner, and **2D Product IFC** (`propagate_ifc` + `check_sink_policy`) via default-deny `ToolCapabilities`. Quarantined payloads have `extracted_symbols` cleared before indexing and are protected from stub rewrites (`[LATTICE_QUARANTINED ` guard), while `MerkleStore::is_valid_hash` enforces strict 64-char lowercase hex against path traversal. OKF v0.3 enforces monotone **`verified.at >= generated.at`** auto-demotion (`[UNVERIFIED_AFTER_EDIT]`), attested checks, and pure-Rust bundle validate/ingest/export with symlink containment. `LatticeProxy` adds RFC 2104 HMAC-SHA256 `cache_salt` (CVE-2025-46570), `lmcache.skip_save`, 64 MiB body cap, `/lattice/attribution`, and `/lattice/compact`. `ErasureCoordinator` (`forget_semantic`) atomically scrubs active + inactive DAG branches (`all_nodes()`), `canonical_args_json`, `active_folds`, `DecisionLedger`, MerkleStore, FTS5, BM25/PPMI, Graph, surgical WardTree purge, Glossary, Bitemporal, Trust, TMS, disk WAL rewrite, and advisory LMCache `/evict`, emitting a SHA-256 `ErasureReceipt`.
* **Multi-Harness DOX Contract Semilattice (`ContractLattice`, Layer 2b):** Walks `root → ... → target` scopes across `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `QWEN.md`, `.cursorrules`, and `copilot-instructions.md` into Zone 3 with argv-tokenized verification (`tokenize_command_argv` + `contains_shell_chaining`), exact scope prefix matching, and SSA drift reminders.
* **4-Frontier-Lab `v0.0.10` Subsystems (DeepSeek + MiniMax + GLM/Zhipu + Qwen/Tongyi):**
  - **DeepSeek Engram Conditional Memory (`src/info/engram.rs`):** Surjective canonicalizer $\mathcal{P}$ (`canonicalize_surjective_hashes_capped`) + $O(1)$ 4-head prime-modulo $N$-gram consensus + Zipfian rarity filter + Beta-centered collision gate $\alpha_t$ + post-crusher static boilerplate offloading (`EngramBoilerplateTable`) + Obsidian `[[wikilink]]` glossary edges.
  - **CSA2/DSA/NSA/MSA2/HCA Hierarchy & Twilight Top-$p$ Nucleus (`src/graph/hierarchy_tree.rs`, `src/optimizer.rs`):** Cross-turn $O(1)$ `RetrievalMode::Reuse` fast-path, 4-head ReLU subspace scoring with online detached KL calibration, exponential-free Max-Max buried-needle rescue, half-stride adjacent overlap, compact V4 HCA global epoch backbone, and sort-free binary-search Top-$p$ nucleus tail attenuation (`twilight_nucleus_cutoff`).
  - **IterResearch Markovian Reset, Two-Scale Folding & Zero-Duplication Deterministic Host Backstops (`src/rewrite.rs`, `src/invariants.rs`, `src/store/dag.rs`, `src/features/subagents.rs`):** Zero-LLM Markovian State Capsules (`TriggerMarkovReset`), `Granular`/`Deep` folding, S1–S5 hard budget ladder, Zone-3 `PendingUserAsks` survival strictly when evicted/reset out of Zone 1, Tree-MSA `heavy_path_order` HLD, and analytical `evaluate_split_gate`.
  - **Wilson-UCB Pruning, CompactionRL/EXP3-IX, Skip-Obs BOCPD, 3-Tier Loop Guards, Agent-R, TITO & Multimodal Tiering (`src/control.rs`, `src/features/adapters.rs`, `src/cache/lazysweep.rs`):** Statistical decision utility pruning, cross-segment blame propagation, action-stream Skip-Observation BOCPD isolated from noisy stdout, 3-tier pre-API `LoopGuardEngine` (losslessly offloading degenerate marathon-thinking streams into `MerkleStore`), `lowest_clean_ancestor`, TITO wire-byte freeze, piggybacked amortized Ski-Rental `clear_thinking`, `LazySweep::evaluate_v10` (50:1 discounts + hybrid Gated-DeltaNet recurrent replay + lean-prompt Context-Clash sweep), and cache-safe `TurnEvent::MediaFrame` tiering (0 per-turn KV busts).
* **MiniMax `MFlashKV` + `MSA2` + `PureLRU` `v0.0.11` Subsystems (`src/cache/eviction.rs`, `src/cache/lazysweep.rs`, `src/cache/pure_lru.rs`, `src/store/merkle.rs`, `src/optimizer.rs`):**
  - **Prefill/Phase/Reset/Branch Anchor Warmup (`AdaptiveCachePrior::warmup_from_anchors`):** Deterministically warms `TinyLFU` (+2), `FSRS` stability floor ($\ge 6.0$), and `T1`/`S3-Small` residency without forging `T2` immortality.
  - **2-Step Empirical Markov Lookahead & Demand Paging (`TransitionLookaheadTable::predict_from_chain`):** Tracks 1-step & 2-step transitions over `ResourceKey`s (bridging over intervening 1-hit scan noise $A_{t-1} \to [\text{scan } A_t] \to X_{t+1}$), soft-boosts live successors in Goldilocks, pre-pages authoritative SSA snapshots at Ski-Rental break-even, and enables zero-KV-bust ($P_{\text{buy}} = 0$) demand paging on tight uncached cycles.
  - **5th Serving Regime — 2-Tier HBM + 4 KiB NVMe SSD (`ProviderKind::MFlashKv`, `LazySweep::evaluate_v11`, `solve_goldilocks_context_v11`):** Models exact piecewise-linear cached-read cost $C_{\text{cached}}(T)$ across `hbm_hot_pool_tokens = 8,192` (`$0.05/M` HBM) and 4 KiB NVMe SSD overflow (`$0.14/M`, 16-tok blocks) plus the $c_{\text{ssd}} / c_{\text{cache}}$ Goldilocks marginal tier step.
  - **Bounded Exact-LRU Pool (`PureLruPool<K, V>`) & 4 KiB Page-Aligned Cold Packfile (`merkle_pack.bin` / `.idx`):** Bounds active multi-tenant namespaces in `LatticeProxy` & `McpServer` (`--max-namespaces`) with transparent `epistemic_state.json` disk flush/reload, while `MerkleStore::open_disk_packfile` aligns records on exact 4,096-byte page boundaries with sorted sequential `get_batch` and GDPR cryptographic zero-fill `purge`.
* Dynamic metadata (`TailArtifactManifest`, `VerifiedFailureFixLessons`, `RuntimeVolatileBindings`, `[LATTICE_DOX_CONTRACTS]`, `StaticProfile`/`DynamicProfile`, evicted `PendingUserAsks`, `ActiveVisualFrame`, `GlobalEpochBackbone`, `LoopGuardAdvisory`, activated MCP tool schemas) is appended **exclusively at the tail**, after rolling `cache_control` breakpoints—preventing silent 5×–50× cache-busting bugs.

---

## Structural Bug-Elimination Matrix (Categories A–E)

Every major failure mode cataloged across Claude Code, OpenAI Codex, DeepSeek, OpenCode, Crush, Pi/Oh My Pi, Hermes, Prime Agent, and Mercury is structurally eliminated:

| Category | Real-World Bug Sighted in Production Harnesses | LATTICE Structural Prevention |
| :---: | :--- | :--- |
| **A1** | Orphaned `tool_use`/`tool_result` HTTP 400 bricking (Claude Code, OpenCode `#6605`, Hermes `#647`, Pi `#2796`) | Session-typed atomic `ToolSpan` product type + Theorem 6.1 Subject Reduction |
| **A2** | Signed `thinking` / `reasoning_content` mismatch 400s (Claude Code `#27954`, DeepSeek wrappers) | Opaque `ReasoningBlock` + provider-exact turn-scoped epoch lifecycle in `ProtocolAdapter` |
| **A3** | Empty tool output `""` poisoning session (Crush `#4780`) & role alternation crashes | Guaranteed non-empty stub/content rendering + strict role-merging pre-flight validator |
| **A4** | Mid-codepoint UTF-8 / emoji slicing crashes | `unicode-segmentation` grapheme-cluster boundary truncation & control-char scrubbing |
| **A5** | Non-atomic JSONL / concurrent SQLite corruption (Pi `#11460`, Crush `#2682`) | Atomic temp-write+rename Merkle blobs, crash-tolerant WAL JSONL loader, SQLite WAL + `busy_timeout` |
| **B1–B4** | Prefix cache busting from timestamps, `git status`, unsorted JSON, per-turn observation masking | Immutable Zone 0 + recursive `BTreeMap` `canonical_json_string` + Decoupled Mark-vs-Sweep `LazySweep` |
| **C1–C5** | Compaction amnesia (Factory Artifact Trail 2.19/5), Context Collapse, infinite loops, single-turn Catch-22 detonation, auxiliary LLM stalls | Zero auxiliary LLM + programmatic `TailArtifactManifest` + Merkle `R_unfold` + `IngressGate` + Theorem 6.2 Strong Normalization |
| **D1–D4** | Error poisoning vs. erasure (+15% elongation), stale file clash, token-count drift, forgotten rules (OpenCode `#31764`) | SSA `R_kill` + separated Failed-Attempts Ledger vs. hypotheses + unbiased `ApiUsageReport` EMA + decoupled `InvariantGuard` rule registry |
| **E1–E3** | Parallel-writer clashes (MAST `FC2` 32.35%), duplicated discovery (15.7%), subagent tool escape (Mercury `#74`), multi-GB cloning | Single-writer resource locks + physically filtered subagent tool registries + zero-copy Merkle discovery index + typed `SubagentHandoff` contracts |

For the complete source-file map, see [`lattice/src/`](../lattice/src/).
