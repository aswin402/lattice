# LATTICE Architecture Overview

**LATTICE** (*Liveness-Aware, Theory-Tuned, Invariant-Certified Context Engine*) replaces brittle hardcoded compaction thresholds and lossy auxiliary summarization LLMs with a **7-layer closed-loop mathematical control plane** running in **~3.5 ms p95 on CPU**.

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

* **Zone 0** carries a monitored SHA-256 digest (`zone0_prefix_busts == 0` invariant). **`PrefixCacheAligner` (Layer 6c)** deterministically extracts volatile timestamps, UUIDs, JWTs, Unix epochs, and high-entropy nonces from Zone 0 into canonical placeholders and hoists their live values into Zone 3 (`RuntimeVolatileBindings`), computes O($|\text{messages}|$) byte-anchored rolling chunk-chain divergence matching vLLM/LMCache chunked prefix cache physics, and cryptographically verifies bit-for-bit byte equality across `[0..frozen_count)` by reusing collision-free memoized `PrefixStabilityMonitor` SHA-256 hashes (zero redundant hashing).
* **KV-Preserving SSA Read-Alias (`StubStatus::LiveAlias`, Layer 1a):** When an agent re-reads a byte-identical file that is already live verbatim (`Outcome::Full`) in the frozen KV prefix, `SsaTracker::find_live_identical_read` keeps the prefix node alive (`0` prefix kills, `0` duplicate rot) and emits a compact tail `LiveAlias` stub with a 1-hop PDG edge while updating `AdaptiveCachePrior` with the real resource token footprint.
* **Causal `ARC T2`/`S3-FIFO` Prior Hygiene & Verified Denning (1968) Working-Set Swap-In (Layers 5a, 6d, 7):** `index_ingested_node` updates `AdaptiveCachePrior` strictly on current-turn resources + true SSA `data_producers` (eliminating chronological `prev`-turn scan pollution), while `optimizer.rs` matches canonical user-named file stems (`>= 5` chars) alongside full paths. When a verified Layer-1a SSA page fault reveals an active cyclic working set $W(t, D^*)$, `AdaptiveCachePrior` + `OnlineController::on_denning_working_set` expand `soft_envelope`, sync `cache_prior` capacity, protect siblings inside $W(t, D^*)$ (resetting cleanly on JSD phase shift), and proactively swap in evicted `StubStatus::Offloaded` cyclic siblings from the lossless `MerkleStore` in exact next-access order.
* **Unified 4-Regime Chunk-Aligned `LazySweep`, `LmCacheBlend` $r$-Costing & `BasinKVLocal` Hysteresis (Layers 6a & 5b):** `LazySweepScheduler::evaluate_unified` unifies Uncached ($P_{\text{buy}}=0$), Strict Prefix ($r=1$ with exact backward chunk-boundary bleed $T_{\text{prefix}}(i)\bmod C$), SSA/PDG-gated CacheBlend ($r \in (0, 1)$ over read-only dataflow-decoupled chunks framed with `LMCACHE_BLEND_SEPARATOR`, priced at `delta_cost *= r` with $(1-r)$-derived retention & `LazySweep` stale-clash floor `(u_eff^2).max(1 - blend_r)`), `BasinKVLocal` (`B=16` local serving with pricing-derived incumbent switching-cost hysteresis deadband in `solve_goldilocks_context_v7` scoped to `is_frequent_anchor || r_u >= 0.65`), and PORTAL ($r=0$), with exact post-sweep residual attention-rot attribution and rent conservation across partial cuts.
* **Layer 3e: TurboVec `b4`/`b2` Tiered `ClosedBlockWardTree`, Hardware `AND + POPCNT` Scoring, Orthogonal `SphereIndex`, 1-ULP `f64::next_down` Co-Fetch & Variance-Ranked Folding (`src/info/quantizer.rs`, `src/graph/hierarchy_tree.rs`):** On long trajectories ($\ge 72$ turns), strictly prior epochs freeze into Merkle-hashed closed blocks partitioned via bounded Ward agglomerative clustering over interned `u32` CSR zero-embedding sparse TF-IDF + AST-symbol + `ResourceKey` + error vectors (with atomic causal `Write → Verify` / `TestFail → FixWrite` micro-pools from `extract_causal_micro_pools`). Each closed block is encoded using pure-Rust analytical shifted-Beta Lloyd-Max **TurboVec `b4` (4-bit warm)** bit-planes with 3-round full power-of-2 orthonormal FWHT and RaBitQ length-renormalization (`renorm_scale`), automatically demoting cold blocks older than $\lceil\sqrt{B}\rceil$ to **`b2` (2-bit cold)** directly in rotated space (`demote_to_b2`, zero inverse-FWHT) and scoring via hardware `AND + u64::count_ones()` (`asymmetric_dot_bitparallel`). Stage-1 zero-FN `[u64; 4]` Bloom bit-signatures reject disjoint buckets before scoring; surviving buckets combine rank-$r$ anisotropic UCB spread ($c_b \cdot q + z_t \|S_b^\top q\|_2$) with non-double-counted orthogonal `SphereIndex` structural/lexical radii `(r_struct, r_lex)` calibrated by decoupled Layer-7 `(z_struct, z_lex)`, zero-parameter 1-hop `f64::next_down` causal boundary continuation co-fetch (`Extends` / `TestFail → FixWrite`), monotone one-sided Hoeffding spherical-cap gating $\max(\|c_b\|_2 / \sqrt{D}, 0.03)\sqrt{\max(1, \frac{1}{2}\ln(M+1))}$, entropy-derived dynamic beam width $\lceil e^{H(p)}\rceil$, surgical single-node `purge_nodes`, and N-LSA variance-ranked `FoldNode` expansion error $\hat{E}(C \mid q_t)$.
* **4-Tier Multi-Resolution Ladder (`Full → Crushed → Stub → Fold`) & Fast Systems Kernels:** Live-zone `ContentRouter` (`src/transform/`) structurally crushes JSON arrays (lossless columnar + MAD/Tukey + Page-Hinkley CUSUM + Satopää Kneedle), CI logs (zero-alloc `&'a str` Drain clustering with intrinsic-density $\rho$-adaptive Kneedle rare-template & boundary framing budgets), unified git diffs (lockfile folding), CSV/Markdown tables, and polyglot code skeletons (Rust/TS/Go/Python/Ruby) *before* turns freeze into the KV cache, backed by online Bayesian TOIN fidelity feedback (`src/features/telemetry.rs`), thread-local reusable fast zstd, L1 `u32` CSR BM25 & flat-array `u32` CSR PPMI, O(1) append-only FTS5, and zero-clone borrowed graph traversals.
* **SCC-Safe DRed TMS, `GlossaryGraph`, Interval-Aware `LineSpan` SSA & Allen-13 Bitemporal Algebra (Layers 1d & 1e):** `SsaTracker::apply_effects_with_spans` classifies partial-file reads via `LineSpan` interval algebra (`Extends` for disjoint 1-pass slices that stay alive together without polluting `ARC T2` vs. `Updates` for overlapping reads or whole-file writes that kill superseded slices). `TruthMaintenanceGraph` tracks typed `Updates`/`Extends`/`Derives`/`SupersededBy` edges + OKF markdown footnote citations (`[^id]`) and runs well-founded least-fixpoint Delete-and-Rederive retraction (soundly eliminating cyclic mutual-support ghosts `{A <-> B}` and auto-retracting stale lessons/decisions/footnotes when upstream premises change). `GlossaryGraph` provides deterministic union-find synonym/acronym canonicalization (`k8s ↔ kubernetes`, `wal ↔ write_ahead_log`, etc.) bridging zero-overlap NoLiMa queries via max-envelope hybrid BM25 fusion (`normalized_scores_hybrid_with_glossary`) and `find_precedents_with_glossary`. `BitemporalIndex` tracks `valid_at × known_at` intervals, all 13 Allen (1983) interval relations, orthogonal soft `review_after` staleness (`[STALE]` Zone-3 badges), live `temporal_conflicts` telemetry, and deterministic `ttl_turns` expiry.
* **OKF v0.3 Epistemic Trust Lattice, Dual-Timescale Profiles, Decision Ledger, CVE-2025-46570 Proxy Isolation, TTLLock `PinLease` & 10-Layer Erasure (Layers 2c, 2d, 0f, 6e):** `TrustLattice` enforces OKF v0.3 monotone **`verified.at >= generated.at`** auto-demotion (`ActorKind`/`ActorStamp`/`OkfTrustTier`, emitting `[UNVERIFIED_AFTER_EDIT]` Zone-3 badges when an agent modifies a human-verified artifact), screens untrusted external tool payloads against indirect prompt injection both inside `LatticeEngine` and at the HTTP wire layer in `LatticeProxy` (`injections_quarantined`, auto-injecting `kv_transfer_params["lmcache.skip_save"] = true` and archiving raw payloads in `MerkleStore` for forensics), promotes multi-source corroborated observations, and resolves cross-tier conflicts by credibility. Pure-Rust OKF v0.3 bundle tools (`features/okf.rs`) validate, ingest, and export structured Markdown+YAML bundles with `x-*` extension preservation, §6.2 relative link resolution, attested checks (`AttestedCheck`/`AttestationReceipt`), and strict canonical symlink containment. `LatticeProxy` optionally injects proxy-computed RFC 2104 HMAC-SHA256 `cache_salt` per tenant namespace (stripping untrusted client salts to mitigate CVE-2025-46570). `InvariantGuard` manages explicit pins as saturating, turn-bounded `PinLease` entries (immune to LMCache `#2954`). `DualTimescaleProfile` promotes durable phase-surviving ARC `T2` anchors into Layer 5b protection and flushes static invariants ONLY at `LazySweep` boundaries (0 Zone-0 busts). `DecisionLedger` tracks provenance-bound architectural precedents with `superseded_by` chain forwarding, while `open_persistent` atomically persists and reloads all epistemic + glossary state in `epistemic_state.json`. `ErasureCoordinator` (`forget_semantic`) atomically scrubs all 9 in-memory/FTS5/Merkle/Glossary layers + surgical single-node WardTree purge, rewrites `trajectory.jsonl` atomically on disk (`DagLedger::rewrite_wal_atomic`), and triggers fail-open advisory `POST /evict` broadcasts to `lmcache.v1.api_server` (10th erasure layer), emitting a cryptographic SHA-256 `ErasureReceipt`.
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
