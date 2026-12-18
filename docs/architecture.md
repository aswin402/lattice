# LATTICE Architecture Overview

**LATTICE** (*Liveness-Aware, Theory-Tuned, Invariant-Certified Context Engine*) replaces brittle hardcoded compaction thresholds and lossy auxiliary summarization LLMs with a **7-layer closed-loop mathematical control plane** running in **~6–11 ms on CPU**.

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

* **Zone 0** carries a monitored SHA-256 digest (`zone0_prefix_busts == 0` invariant). **`PrefixCacheAligner` (Layer 6c)** deterministically extracts volatile timestamps, UUIDs, JWTs, Unix epochs, and high-entropy nonces from Zone 0 into canonical placeholders and hoists their live values into Zone 3 (`RuntimeVolatileBindings`), while verifying bit-for-bit byte equality across `[0..frozen_count)`.
* **4-Tier Multi-Resolution Ladder (`Full → Crushed → Stub → Fold`):** Live-zone `ContentRouter` (`src/transform/`) structurally crushes JSON arrays (lossless columnar + MAD/Tukey + Page-Hinkley CUSUM + Satopää Kneedle), CI logs (Drain online template clustering), unified git diffs (lockfile folding), CSV/Markdown tables, and polyglot code skeletons (Rust/TS/Go/Python/Ruby) *before* turns freeze into the KV cache, backed by online Bayesian TOIN fidelity feedback (`src/features/telemetry.rs`).
* **SCC-Safe DRed TMS, Interval-Aware `LineSpan` SSA & Allen-13 Bitemporal Algebra (Layers 1d & 1e):** `SsaTracker::apply_effects_with_spans` classifies partial-file reads via `LineSpan` interval algebra (`Extends` for disjoint slices that stay alive together vs. `Updates` for overlapping reads or whole-file writes that kill superseded slices). `TruthMaintenanceGraph` tracks typed `Updates`/`Extends`/`Derives` edges and runs well-founded least-fixpoint Delete-and-Rederive retraction (soundly eliminating cyclic mutual-support ghosts `{A <-> B}` and auto-retracting stale lessons/decisions when upstream premises change). `BitemporalIndex` tracks `valid_at × known_at` intervals, all 13 Allen (1983) interval relations, live `temporal_conflicts` telemetry, and deterministic `ttl_turns` expiry.
* **Epistemic Trust Lattice, Dual-Timescale Profiles, Decision Ledger, Disk Persistence & 9-Layer Erasure (Layers 2c, 2d, 0f, 6e):** `TrustLattice` screens untrusted external tool payloads against indirect prompt injection both inside `LatticeEngine` and at the HTTP wire layer in `LatticeProxy` (`injections_quarantined`, archiving raw payloads in `MerkleStore` for forensics), promotes multi-source corroborated observations, and resolves cross-tier conflicts by credibility. `DualTimescaleProfile` promotes durable phase-surviving ARC `T2` anchors into Layer 5b protection and flushes static invariants ONLY at `LazySweep` boundaries (0 Zone-0 busts). `DecisionLedger` tracks provenance-bound architectural precedents, while `open_persistent` atomically persists and reloads all epistemic state in `epistemic_state.json`. `ErasureCoordinator` (`forget_semantic`) atomically scrubs all 9 in-memory/FTS5/Merkle layers AND rewrites `trajectory.jsonl` atomically on disk (`DagLedger::rewrite_wal_atomic`) so erased secrets/PII never resurrect after restart, emitting a cryptographic SHA-256 `ErasureReceipt`.
* **Shannon-IDF Adamic-Adar Link Prediction, Dijkstra Confidence & Contextualized AST Breadcrumbs (Layer 3d):** `HeterogeneousContextGraph` combines ACL Local Push PPR with Shannon-IDF-weighted Michaelis-Menten Adamic-Adar/Resource Allocation 2-hop structural affinity and high-confidence Dijkstra multiplicative path confidence (`max_hops = 2`, `conf >= 0.62`), while SQLite FTS5 indexes prepended `[AST_CONTEXT file=... scopes=[...] imports=[...]]` breadcrumbs for higher-precision cold recall.
* **DOX Hierarchical Contract Semilattice (`ContractLattice`, Layer 2b):** Automatically walks `root → ... → target` `AGENTS.md` scopes into Zone 3 (zero Zone-0 mutation), enforces monotone non-weakening safety invariants, flags edited scopes dirty until verified, and expires cold scopes beyond Denning's knee $\Delta^*$.
* Dynamic metadata (`TailArtifactManifest`, `VerifiedFailureFixLessons`, `RuntimeVolatileBindings`, `[LATTICE_DOX_CONTRACTS]`, `StaticProfile`/`DynamicProfile`, activated MCP tool schemas) is appended **exclusively at the tail**, after the Anthropic rolling `cache_control` breakpoint—preventing silent 5×–10× cache-busting bugs.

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
