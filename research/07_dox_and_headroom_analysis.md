# Research Dossier 07: `agent0ai/dox` & `headroomlabs-ai/headroom` — Deep Analysis & LATTICE v0.0.2 Upgrade Blueprint

> **Date:** 2026-12-18
> **Targets Analyzed:**
> 1. [`agent0ai/dox`](https://github.com/agent0ai/dox) — Hierarchical Self-Documenting `AGENTS.md` Contract Tree (Agent Zero AI)
> 2. [`headroomlabs-ai/headroom`](https://github.com/headroomlabs-ai/headroom) — Content-Aware Live-Zone Compression, CCR, CacheAligner, TOIN & Rust `headroom-core` (Headroom Labs)
>
> **Lens:** Extract every mathematically sound, zero-LLM, non-hardcoded mechanism that fixes real blind spots in **LATTICE v0.0.1**, while explicitly rejecting neural/SLM dependencies and hardcoded heuristics.

---

## 1. Deep Audit of `agent0ai/dox`

### 1.1 Architecture & Mechanics
`agent0ai/dox` is a zero-runtime, Markdown-only specification that solves **repo-scale instruction bloat and architectural drift** through a hierarchical tree of `AGENTS.md` files:

- **Canonical 6-Section Contract Shape:** Every `AGENTS.md` follows a strict, token-lean schema:
  1. `Purpose` — domain/folder responsibility
  2. `Ownership` — owning subsystem or maintainer
  3. `Local Contracts` — invariants, interfaces, side effects, constraints
  4. `Work Guidance` — active operational standards
  5. `Verification` — concrete validation/test/lint commands for this subtree
  6. `Child DOX Index` — explicit index of immediate child `AGENTS.md` scopes
- **Root Rail + Path-Walk Progressive Disclosure ("Read Before Editing"):**
  - Root `AGENTS.md` holds global rules + top-level child index.
  - Before modifying path `P`, the agent walks `root → ancestor₁ → ancestor₂ → ... → nearest(P)`, loading **only** contracts along the active path rather than dumping all repository docs into Zone 0.
- **Monotone Override Algebra:** Deeper (closer) contracts refine local details, **but no child contract may weaken a parent/root safety rule**.
- **Self-Documenting Drift Closure ("Update After Editing"):** Any edit affecting contracts, structure, ownership, or child topology mandates a DOX pass updating the owning `AGENTS.md` (and parent index) and immediately deleting stale/diary prose.

### 1.2 Strengths vs. Failure Modes in Practice
| Dimension | DOX Strength | DOX Failure Mode / Gap |
|---|---|---|
| **Instruction Scoping** | Eliminates global system-prompt bloat; matches directory topology natively. | Purely advisory natural language — LLMs routinely skip tree walks or forget intermediate contracts after compaction (OpenCode `#31764`). |
| **KV-Cache Economics** | Avoids putting all repo docs in Zone 0 upfront. | Has no runtime prefix-zone discipline: naively mutating Zone 0 as directories change busts 100% of provider KV caches. |
| **Drift Prevention** | Explicit "Update After Editing" rule and `Verification` commands. | Zero programmatic enforcement — relies on LLM memory to notice that an edit made an owning contract or verification command stale. |

---

## 2. Deep Audit of `headroomlabs-ai/headroom`

### 2.1 Architecture & Mechanics
`headroomlabs-ai/headroom` is a local-first context compression proxy/SDK/MCP layer with a **Rust core (`crates/headroom-core`)** bridged to Python via PyO3. Its pipeline operates strictly on the **live zone** (newly arriving turns/tool outputs) while keeping historical prefixes untouched:

```
Request ─▶ CacheAligner (Prefix Stability)
        ─▶ ContentRouter (MIME / Syntax / Schema Classifier)
        ─▶ Specialized Compressors:
             ├─ SmartCrusher (JSON arrays & nested records: 60–95% reduction)
             ├─ LogCompressor (CI/build/test traces: 85–95% reduction)
             ├─ DiffCompressor (unified git diffs: 40–80% reduction)
             ├─ TabularIngest (CSV / TSV / Markdown tables: 60–90% reduction)
             ├─ CodeAwareCompressor (tree-sitter AST folding + _verify_syntax() fail-open)
             └─ Kompress (ModernBERT ONNX/PyTorch neural compressor for prose — REJECTED for LATTICE)
        ─▶ CCR (Compress-Cache-Retrieve: SQLite blob store + retrieval hash tool)
        ─▶ read_lifecycle (skips mutations inside frozen KV prefix)
        ─▶ TOIN (Tool Output Information Network: per-tool compression & field telemetry)
        ─▶ SharedContext (compressed inter-agent handoffs) + headroom learn (failure→fix extraction)
```

### 2.2 High-Value Engineering Innovations Inside Headroom
1. **Live-Zone-Only Compression + Byte-Faithful Frozen Prefix Invariant:**
   - Messages at index `i < frozen_count` are forwarded **byte-identically** so internal serializers/normalizers never accidentally bust provider KV caches.
   - Heavy structural compression happens **at ingress before the turn freezes**, saving tokens on *every subsequent turn* with **zero** cache invalidation!
2. **`CacheAligner` Volatile Token Detection:**
   - Uses multi-tier regex + entropy + `uuid`/`ISO-8601` parsers to detect dynamic timestamps, session UUIDs, Unix epochs, and JWTs embedded inside system prefixes.
3. **`SmartCrusher` Two-Stage Structured Data Reduction:**
   - **Stage 1 (Lossless):** Converts uniform JSON object arrays into compact columnar/tabular encoding (zero rows dropped).
   - **Stage 2 (Statistical Selection):** Keeps boundaries (first-k / last-k), **100% of error objects**, statistical numeric outliers (`μ ± 2σ`), **sequence change points**, and query-relevant BM25 matches — using **Satopää's Kneedle algorithm** to find the adaptive elbow!
4. **Fail-Open Syntax/Safety Gate (`_verify_syntax()`):**
   - If any transform fails to verify valid structure or fails to strictly shrink token count, it deterministically falls back to verbatim passthrough (0% crash risk).
5. **TOIN (Tool Output Information Network) & Forward References:**
   - Tracks per-tool structural patterns, field variance across rows, and forward references (which fields/entities subsequent turns actually cite).
6. **`headroom learn` (Causal Failure → Fix Correlation):**
   - Rather than logging raw errors forever, pairs a failed tool/command attempt with the eventual succeeding fix to distill compact, reusable operational lessons.

### 2.3 Weaknesses & Hardcodings in Headroom (What LATTICE Must NOT Copy)
1. **Neural SLM dependency (`Kompress` / ModernBERT ONNX):** Violates LATTICE's zero-LLM/zero-SLM invariant, adds model weights, latency, and hardware friction.
2. **Hardcoded parameters inside `SmartCrusher`:** Uses static `anomaly_std_threshold=2.0`, `min_chars_to_compress`, static `ScoringWeights`, and mean/std (`μ ± 2σ`) which suffers from **outlier masking** (one extreme value inflates `σ` and hides moderate anomalies).
3. **Retired history management (`rolling_window` removed):** Because Headroom focuses primarily on live-zone ingress crushing without a full compiler SSA/PDG + Ski-Rental LazySweep eviction loop, extremely long sessions still accumulate stale dead file reads once they enter the frozen prefix (`read_lifecycle` must skip frozen messages without an optimal Ski-Rental break-even scheduler!).
4. **`CacheAligner` is detector-only:** It warns about volatile timestamps/UUIDs in Zone 0 instead of hoisting them cleanly to the tail so KV caching works automatically.

---

## 3. Exact Gap Analysis: LATTICE v0.0.1 vs. DOX + Headroom

Inspecting `lattice/src/ingress.rs`, `lattice/src/rewrite.rs`, `lattice/src/invariants.rs`, and `lattice/src/cache/lazysweep.rs` exposes **6 concrete blind spots** in LATTICE v0.0.1:

| # | Blind Spot in LATTICE v0.0.1 | Impact in Production | Pure-Math Solution (Zero-LLM, Zero-Hardcoding) |
|---|---|---|---|
| **G1** | **Binary Ingress Cliff (`Full` vs. `Stub`)** in `ingress.rs` | A 200-row JSON API dump or 1,000-line CI log either enters 100% raw `Full` (bloating every future turn) OR gets collapsed to a tiny 320-grapheme `Stub` (hiding row #137's latency spike or mid-log state transition and forcing a `FetchArtifact` page fault). | **4-Tier Multi-Resolution Representation Ladder** (`Full → StructuralCrushed → Stub → FoldedRegion`) + **Live-Zone ContentRouter** with 5 pure-Rust zero-LLM structural compressors. |
| **G2** | **No Structured JSON/Tabular/Diff/Log Compression** | JSON arrays repeat keys 200×; CI logs repeat `INFO`/`test ok` 400×; git diffs carry unchanged lockfile/context hunks. | **Schema-Factored Columnar JSON**, **MAD + Tukey IQR + Page-Hinkley CUSUM + Satopää Kneedle** row selection, **Drain Log-Template Mining** (He et al. 2017), **Unified Diff Hunk Compactor**, and **Syntax-Verified Structural Code Skeletonizer** — all fail-open and Merkle-backed (`R_unfold` lossless). |
| **G3** | **Zone-0 Volatile Prefix Leakage & Serializer Drift** | Upstream harnesses/MCP servers that embed timestamps, UUIDs, request nonces, or unsorted JSON tool schemas in Zone 0 silently bust 100% of provider KV caches. | **Layer 6c `PrefixCacheAligner`**: deterministic volatile-token extraction + hoisting into Zone 3 (`[LATTICE_STATE_ANCHOR]`) + canonical JSON key sorting + **Byte-Faithful Frozen Prefix SHA-256 Verifier**. |
| **G4** | **No Hierarchical Directory-Scoped Contracts (DOX)** | Monorepos with nested `AGENTS.md` / local rules either dump every folder's rules globally into Zone 0 or lose local rules during compaction/folder switches. | **Layer 2b `ContractLattice`**: automatic path-walk `root → ... → target` resolution into Zone 2/3 (zero Zone-0 cache bust!), monotone non-weakening precedence semilattice, **SSA-coupled Dirty Contract Drift Detector**, and automatic verification command pinning. |
| **G5** | **No Online Per-Tool Compression Feedback (TOIN)** | Every tool type gets treated identically at ingress regardless of whether crushing that specific tool causes `FetchArtifact` page faults or never gets unfolded. | **Layer 7b `ToolTelemetryMatrix`**: online Bayesian Beta-Binomial fault-rate tracker per `(tool_name, content_type)` + per-key Shannon entropy & forward-reference hit rate. Faults automatically relax compression aggressiveness on that tool (zero hardcoded rules!). |
| **G6** | **Unresolved Errors Only — No Resolved Failure→Fix Synthesis** | When a failing tool/test finally passes, LATTICE v0.0.1 kills the error cleanly, but discards the **causal lesson** `(failure_sig → fix_action)` that prevents the agent from repeating the same pitfall later in the session or across subagents. | **Causal Failure→Fix Correlation Ledger**: when `SsaTracker` resolves an error on `target` via write/command `N_fix`, emit a compact 1-line deterministic verified lesson `(error_sig ⇒ fixed_by: resource@v_k)` into the cross-session/subagent knowledge anchor. |

---

## 4. Advanced Pure-Math Algorithms to Integrate (LATTICE v0.0.2 Architecture)

All additions strictly preserve LATTICE's 3 core axioms: **zero LLMs/SLMs**, **zero hardcoded magic thresholds**, and **100% Merkle-backed lossless recoverability**.

### 4.1 Upgrade A — Live-Zone ContentRouter & 5 Zero-LLM Structural Compressors (`src/transform/`)
Runs **strictly in the live zone on ingress** (zero KV-cache invalidation!) with a **fail-open safety contract** (`tokens(out) < tokens(in)` AND structural verifier passes; otherwise verbatim `Full`):

1. **`JsonCrusher` (Lossless Columnar + Robust Anomaly + CUSUM + Kneedle):**
   - **Pass 1 (Lossless Columnar Projection):** Detects uniform arrays of JSON objects (`≥ 3` items sharing schema keys), factors repeated keys into a single header row + compact value rows, drops zero-variance constant fields into a `const:{...}` header block. Strictly lossless!
   - **Pass 2 (Parameter-Free Adaptive Selection via Kneedle):** When token mass still exceeds the endogenous per-item budget derived from `L_eff`:
     - Always retain boundary anchors (first + last item) and explicit error/diagnostic items.
     - **Robust Statistical Outliers (Masking-Resistant):** For every numeric column, compute median $\tilde{x}$ and Median Absolute Deviation $\text{MAD} = \text{median}(|x_i - \tilde{x}|)$, flagging items where modified Z-score $|0.6745(x_i - \tilde{x})/\text{MAD}| > 3.5$ (Iglewicz & Hoaglin 1993) OR outside Tukey's outer IQR fence $[Q_1 - 3\cdot\text{IQR}, Q_3 + 3\cdot\text{IQR}]$.
     - **Sequential Change-Point Detection (Page-Hinkley / CUSUM):** Detects regime transitions along array index (e.g., latency step-change or categorical state flip from `"healthy"` to `"degraded"`).
     - **Field Entropy & Query BM25 Relevance:** Weights keys by empirical Shannon entropy $H(k)$ (constant keys have $H = 0$, high-information keys dominate) plus BM25 match against the active user query + TOIN forward-referenced keys.
     - **Satopää Kneedle Elbow (2011):** Sorts remaining candidate rows by marginal score, normalizes cumulative gain curve to $[0, 1]^2$, and cuts cleanly at $\arg\max_k (y_k - x_k)$ — **zero hardcoded `max_items`**!
2. **`LogCompressor` (Drain Online Log-Template Clustering — He et al., ICWS 2017):**
   - Masks variable tokens (IPs, hex hashes, UUIDs, numbers, timestamps) into `<*>` wildcards, groups lines by `(token_len, first_token)` prefix tree into structural log templates, and collapses repetitive runs into compact template summaries with exact counts + line ranges (e.g., `[×412 L14..L425] INFO Compiling crate <*>`).
   - Unconditionally preserves: first/last lines, all diagnostic/error/panic/assertion/stack-trace blocks (with ±2 surrounding context lines), rare templates whose empirical frequency falls below the **Kneedle rarity elbow**, and template state transitions!
3. **`DiffCompressor` (Unified Git Diff Hunk Compactor):**
   - Parses `diff --git` / `---` / `+++` / `@@` hunks.
   - Automatically folds generated/lockfile/vendor hunks (`Cargo.lock`, `package-lock.json`, `*.min.js`, zero-entropy repetitive diffs) into single-line Merkle anchors (`[diff folded: Cargo.lock +482/-391, hash=...]`).
   - Strips redundant unchanged context lines beyond immediate edit adjacency while keeping **100% of `+`/`-` mutations and `@@` line headers**.
4. **`TabularCompressor` (CSV / TSV / Markdown Table Schema Compactor):**
   - Parses delimited/Markdown tables, strips alignment padding whitespace, factors constant columns into header metadata, and applies the same **MAD + CUSUM + Kneedle** row selector when oversized.
5. **`CodeSkeletonizer` (Multi-Resolution AST/Block Folder + Dependency Closure):**
   - Used as **Tier-1 degradation** during sweeps (before collapsing all the way to a Tier-2 `Stub`!) and for oversized non-target reference files:
   - Preserves imports, type/struct/trait/class definitions, function signatures, doc headers, and any function body referencing active working-set symbols (1-hop dependency closure), folding cold function bodies into `{ /* ... L42..L98 (57 lines) hash=... */ }`.
   - **Brace/Delimiter Balance Verifier:** Verifies syntactic balance (`{}`, `()`, `[]`) before accepting; fails open to verbatim `Full` if unbalanced.

### 4.2 Upgrade B — Layer 6c: `PrefixCacheAligner` (Volatile Hoisting + Byte-Faithful Frozen Prefix)
- **Volatile Token Detector & Hoister:** Scans Zone 0 system prompt and tool definitions for:
  - ISO-8601 timestamps (`YYYY-MM-DDTHH:MM:SS...`), RFC-2822 dates, Unix epoch timestamps
  - UUIDs (v1–v7), JWTs (`eyJ...`), long hex request/trace IDs with Shannon entropy $H > 3.5\text{ bits/char}$
  - Replaces each volatile span in Zone 0 with a deterministic slot `<LATTICE_VOLATILE_0>` and hoists live runtime values into Zone 3 (`[LATTICE_STATE_ANCHOR]`) → **100% KV-cache preservation, 0% lost data**.
- **Canonical Tool Schema Normalizer:** Recursively sorts JSON object keys inside tool schemas so serialization jitter never busts Zone 0.
- **Byte-Faithful Frozen Prefix Invariant:** Computes SHA-256 over the exact serialized bytes of each message in `[0..frozen_count)`. Whenever `LazySweep` selects `RentAppendOnly`, verifies `hash_t[i] == hash_{t-1}[i]` for all `i < frozen_count` — providing a **hard cryptographic proof of zero accidental prefix drift**.

### 4.3 Upgrade C — Layer 2b: `ContractLattice` (Formal DOX Hierarchical Scope Engine)
- **Trie-Indexed Scope Registry:** Stores `AGENTS.md` / scoped contracts keyed by canonical directory prefix with structured sections (`purpose`, `local_contracts`, `verification_cmd`, `non_weakening_rules`, `child_index`).
- **Automatic Path-Walk Activation:** Any `Read`/`Write` on `ResourceKey("crates/auth/src/jwt.rs")` automatically resolves the ancestor chain `["AGENTS.md", "crates/AGENTS.md", "crates/auth/AGENTS.md"]` and injects active local contracts into **Zone 2/3** (never mutating Zone 0!).
- **Monotone Semilattice Precedence:** Deeper contracts override local work guidance while ancestor `non_weakening` invariants are unioned monotonically into `S_pin(t)`.
- **SSA-Coupled Dirty Contract Tracker:** Writes under subtree `D` mark `D/AGENTS.md` as `DirtyContract` in `[LATTICE_STATE_ANCHOR]` alongside its `verification_cmd`, clearing deterministically once the verification command passes or the contract file is updated!
- **Automatic Scope Eviction:** When the working set moves away from subtree `D` beyond Denning's knee $\Delta^*$, `D/AGENTS.md` unpins cleanly for the next LazySweep.

### 4.4 Upgrade D — Layer 7b: `ToolTelemetryMatrix` (Zero-Hardcoding Online TOIN + Forward-Reference Utility)
- Tracks per-`(tool_name, content_kind)` statistics online:
  - Empirical Beta posterior over post-crush page-fault probability: $\hat{p}_{\text{fault}} = \frac{\alpha_0 + F}{\alpha_0 + \beta_0 + N}$ (starts at uniform Beta(1, 3)).
  - **Self-Calibrating Retention Multiplier:** Whenever crushing tool `T` triggers a `FetchArtifact` unfold, $F$ increments and automatically relaxes the Kneedle aggressiveness (retains more rows/context for tool `T` next time!). When compressed outputs go unused/unfaulted, $N$ grows and compression tightens smoothly.
  - **Per-Key Forward-Reference Counter:** Tracks which JSON keys / log symbols from tool `T` are actually echoed in subsequent assistant calls or edits, feeding directly into `JsonCrusher` key weights and `ContextOptimizer` PDG utility!

### 4.5 Upgrade E — Causal Failure → Fix Correlation Ledger
- Extends `SsaTracker` + `TailArtifactManifest`:
  - When an unresolved error `E` (`tool_name`, `target`, `error_sig`) transitions to **resolved** via a subsequent edit/command `N_fix`, LATTICE extracts a deterministic 1-line lesson:
    `ResolvedLesson { error_sig, target, fix_tool, fix_summary }`
  - Compactly surfaces active verified lessons in Zone 3 and passes them through `SubagentBrief` / `SharedContext` so neither the main agent nor spawned subagents repeat already-solved mistakes!

### 4.6 Upgrade F — Expanded 9-Workload × 8-Strategy Benchmark & Ablation Arena
To verify every single upgrade scientifically without cherry-picking:
- **Preserve ALL 7 existing workloads (`W0`–`W6`)** to ensure zero regression against `LATTICE v0.0.1`.
- **Add 2 new brutal real-world workloads:**
  - **`W7` (Structured Telemetry, JSON Arrays, Massive Diffs & Volatile Zone-0 Storm):** 200-row JSON API/DB payloads with buried MAD/CUSUM outliers, 600-line unified diffs with lockfile noise, CSV tables, Drain-compressible CI traces, and rotating ISO timestamps + UUIDs injected into Zone 0 every turn.
  - **`W8` (DOX Monorepo Hierarchical Scope Switching & Contract Drift):** Multi-package monorepo with nested `AGENTS.md` contracts, conflicting local overrides, non-weakening root safety rules, directory hops, and edits requiring verification/contract updates.
- **Add 2 new comparison strategies:**
  - **`B6:HeadroomStyleCrusherOnly`** — live-zone JSON/log/diff crushing + CCR retrieval + volatile prefix detection, *without* LATTICE's SSA/PDG/Submodular/LazySweep/DOX stack (measures pure Headroom-style compression vs. full LATTICE!).
  - **`LATTICE_v0_0_1` (Frozen Reference Snapshot)** — head-to-head quantitative delta proving `v0.0.2` strictly improves upon `v0.0.1`!
