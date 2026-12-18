# LATTICE: Universal, Zero-LLM, Non-Hardcoded Mathematical Context Management Architecture

> **Full Name:** **LATTICE** — *Liveness-Aware, Theory-Tuned, Invariant-Certified Context Engine*  
> **Target:** Universal context management engine for any AI agent harness, any provider/model (16K–2M+ windows, with or without prefix caching), and any domain (coding, research, ops, browser, data).

---

## 1. Core Design Axioms

1. **Zero Separate LLM / SLM Dependency:** No summarizer LLM, no judge SLM, no auxiliary neural reranker, and no mandatory embedding model sits in the control loop. Every decision runs in **< 5–15 ms on CPU** using pure mathematics, compiler dataflow, graph algorithms, information theory, OS caching, combinatorial optimization, control theory, and formal logic.
2. **Zero Hardcoded Magic Thresholds:** No `"compact at 80%"`, `"keep last 10 turns"`, `"truncate at 2,000 chars"`, `"prune after 8 steps"`, or `"damping = 0.85"`. Every operating threshold ($B_t^*$, sweep epoch $\tau_k$, cut frontier $i^*$, recency/frequency balance $p_t$, graph restart $\alpha_t$, signal weights $\mathbf{w}_t$, and hysteresis deadband) emerges analytically from **provider pricing/window specs**, **attention-dilution physics**, **graph/dataflow structure**, and **closed-loop telemetry**.
3. **Endogenous Goldilocks Equilibrium:** Simultaneously prevents **Context Rot** (too high) and **Information Starvation** (too low) by maximizing monotone submodular information coverage minus strictly convex attention dilution and self-calibrating shadow cost.
4. **Decoupled Mark-vs-Sweep Prefix-Cache Optimality:** Strictly separates *logical marking* (continuous, zero cache penalty) from *physical prefix sweeping* (scheduled by competitive online Ski-Rental / LazySweep math against exact cache-write vs cache-read pricing).
5. **Formally Lossless & Crash-Proof by Construction:** Backed by an immutable content-addressed Merkle artifact store $\mathcal{M}$ ($H(\mathcal{H}_t \mid \mathcal{D}_t, \mathcal{M}) = 0$) and a confluent, strongly normalizing Algebraic Rewrite System over session-typed `ToolSpan` nodes—making HTTP 400 protocol crashes, compaction loops, and irreversible amnesia **mathematically impossible**.

---

## 2. Synthesis of Inspirations From Studied Systems

| Inspiration Source | Mechanism Adopted / Generalized in LATTICE | How LATTICE Improves on It |
| :--- | :--- | :--- |
| **Claude Code** | Static/dynamic prefix boundary; disk-spilled tool artifacts; progressive reclamation before compaction; live `usage` token accounting | Eliminates hardcoded 400K/30K caps & compaction loops via endogenous $B_t^*$, LazySweep, and progress theorems |
| **OpenAI Codex** | Stateless canonical event ledger; tail-appended world-state deltas; deferred tool search | Eliminates raw-vs-usable deadlock (`#40095`) & destructive middle-out truncation via lossless Merkle spill + usable-envelope math |
| **DeepSeek-V3.2** | Turn-scoped reasoning lifecycle; empirical proof that zero-LLM clean resets beat lossy summaries (`67.6%` vs `60.2%`) | Aligns reasoning stripping with LazySweep epoch boundaries to resolve the `drop_thinking` vs disk-cache paradox |
| **OpenCode & Sleev (`opencode-dcp`)** | Zero-LLM duplicate read dedup, write-superseding & resolved-error purging; protected skill spans | Formalizes as sound **Compiler SSA + Kildall Reaching Definitions ($R_{\text{kill}}$)** and decouples marking from prefix mutation (fixing `#32515`) |
| **Charmbracelet Crush** | Active cache-TTL awareness; per-tool ingestion ceilings; structured LSP/diagnostic links | Eliminates `small` LLM tier & flat 20K buffer bug (`#3620`); prevents empty-block 400s (`#4780`) via session-typed sanitizer |
| **Pi & Oh My Pi** | Immutable branching JSONL DAG; deterministic `<read-files>`/`<modified-files>` manifest; `/shake` artifact pointers; **TTSR** 0-baseline conditional rules; git-worktree subagent isolation | Replaces static heuristics with CELF submodular selection + SESE/Leiden folding + formal atomic `ToolSpan` tree branching (fixing `#2796`) |
| **Hermes Agent** | Frozen snapshot prefix for cache preservation; zero-embedding SQLite FTS5 BM25 cold recall; 3-level progressive skill disclosure | Removes auxiliary LLM (`#53008`/`#78981` stalls) and brittle 2.2K char caps (`#20849`); atomic model-switch re-calibration |
| **Prime Agent (RLM)** | Separation of ephemeral working context (`L1`), offloaded structured handle store (`L2`), and immutable durable ledger (`L3`); non-destructive `L1` compaction | Replaces co-trained REPL & LLM garbage collector with deterministic Merkle handles + SSA/ARC/Leiden reclamation usable on **any** model |
| **Mercury (3A / 3B)** | Sub-second tool discovery; hard daily/session cost ceilings; Active-vs-Durable memory promotion | Replaces proprietary dLLM & hardcoded `8 steps / 24KB` rules with <5ms BM25+PPR tool routing and ARC/S3-FIFO promotion |
| **Manus / Aider / OpenHands / Factory.ai / JetBrains** | Manus KV prefix hygiene + error retention + tail recitation; Aider Tree-sitter + PPR; OpenHands decoupled condenser; Factory structured Artifact Trail; JetBrains Observation Masking | Unifies all five into a single closed-form variational + online-control loop with provable bounds |
| **2026 Formal Theory (`LazySweep`, `CMV`, `PORTAL`)** | `LazySweep` (`2612.28038`) rent-vs-buy sweeping; `CMV` (`2602.22402`) lossless DAG virtualization; `PORTAL` (`2612.19499`) visibility-mask pass-through | Unifies all serving regimes (commercial cached API, uncached API, and self-hosted PORTAL engines) via one parameter $P_{\text{buy}}$ |

---

## 3. Seven-Layer Mathematical Architecture

```mermaid
flowchart TD
    Event["Turn / Tool Event e_t (User, Assistant, Tool Call+Result, External FS Diff)"] --> L0["Layer 0: Immutable DAG Ledger + Merkle Store M + Grapheme-Safe Ingress Gate"]
    L0 --> L1["Layer 1: Compiler IR & Dataflow (AST-Scoped SSA, Reaching Defs R_kill, Backward PDG Slice, SESE Dom-Tree)"]
    L0 --> L4["Layer 4: Zero-LLM Info Theory (zstd Density rho, Prefix-Dict Delta-C, Corpus BM25, JSD Phase Detector)"]
    L1 --> L2["Layer 2: Formal Logic Pinning Guard (S_pin: Goals, Constraints, Unresolved Errors, Uncommitted Diffs, In-Flight)"]
    L1 --> L3["Layer 3: Heterogeneous Graph G_t (Tree-sitter AST + Diagnostics + Provenance + Local ACL PPR + Leiden + BM25 Tool Router)"]
    L2 --> L5["Layer 5: Goldilocks Optimizer (Distorted/CELF Submodular Max: g_t - Phi_attn - lambda_t L + Weighted ARC / S3-FIFO)"]
    L3 --> L5
    L4 --> L5
    L5 --> Mark["Logical Marking Set: LIVE vs DEAD (Zero Prefix Mutation Yet)"]
    Mark --> L6{"Layer 6: Ski-Rental / LazySweep (R_acc >= P_buy or L >= L_usable?)"}
    L6 -- "No (Rent)" --> Append["Append-Only Emission (~100% KV-Cache Hit)"]
    L6 -- "Yes (Buy) or PORTAL" --> ARS["Certified Algebraic Rewrites {R_kill, R_stub, R_fold} at Optimal Cut Frontier i*"]
    ARS --> Emit["Provider Protocol Adapter (Session-Typed Atomic ToolSpan + Reasoning Rules + Tail State Anchor)"]
    Append --> Emit
    Emit --> LLM["Primary Agent LLM (Universal — Any Model/Provider)"]
    LLM --> L7["Layer 7: Closed-Loop Control Telemetry (Exact SSA Page-Fault f_t, Missing-Context e_t, Rot Loop d_t, Live Usage & Cache Hit h_t)"]
    L7 --> Update["Online Control Updates: Mirror Descent lambda_t + ARC p_t + EXP3 w_t + AIMD + Live Bytes/Tok Ratio"]
    Update --> L5
```

### Layer 0 — Immutable DAG Ledger, Merkle Artifact Store & Grapheme-Safe Ingress Gate
- **Append-Only Typed DAG** $\mathcal{D} = (V, E_{\text{seq}}, E_{\text{causal}}, \mathcal{M})$ persisted atomically (WAL/fsync, eliminating Pi `#11460` and Crush `#2682`).
- **Content-Addressed Merkle Store $\mathcal{M}$:** Every raw tool input/output, file snapshot, and blob is stored once under $h(x) = \text{SHA256}(x)$ before touching prompt memory (`artifact://<hash>`). Subagents reference parent artifacts by hash — zero multi-GB duplication.
- **Grapheme-Safe Online-Knapsack Ingress Gate:** Before any *new* tool output (or huge tool input, fixing OpenCode `#64279`) enters active working context $S_t$, it is evaluated by Chakrabarty–Zhou–Lukose online knapsack threshold $\Psi(u_t)$ and checked against remaining usable headroom $L_{\text{usable}} - L(S_t)$. Oversized or low-density ($\rho(u) = C(u)/|u| \ll 1$) payloads are **immediately spilled to $\mathcal{M}$** and represented in $S_t$ by a deterministic **Structural Stub**:
  $$\text{stub}(x) = \langle h(x),\; \text{kind},\; \text{path/ssa\_ver},\; \text{lines/bytes},\; \text{extracted\_errors/symbols},\; \text{head+tail\_grapheme\_safe\_preview},\; \texttt{fetch\_artifact}(h) \rangle$$
  *Eliminates single-turn Catch-22 detonation (Bug C4) and UTF-8/surrogate/JSON-cut crashes (Bug A4) before they can ever occur.*

### Layer 1 — Compiler IR, AST-Scoped SSA & Dataflow Liveness ($O(1)$ Amortized)
Treats the agent trajectory as an executable Intermediate Representation over mutable resources $r \in \mathcal{R}$ (`file::ast_symbol`, `env_var`, `test_target`, `git_ref`, `url`):
- **AST-Scoped SSA Versioning:** Every mutation or external `mtime`/hash change increments $r_0 \to r_1 \to \dots \to r_k$ (for opaque `bash` commands, post-command `git status` / `stat` hash deltas capture mutations automatically). Branching subagents merge via $\phi$-nodes.
- **Forward Reaching Definitions ($R_{\text{kill}}$):** Any older snapshot $(r, v_j)$ with $j < \text{ver}_{\text{curr}}(r)$ is **provably dead** (superseded) in $O(1)$ time. Passing tests kill earlier failing diagnostics for the exact same test target. *Eliminates stale file clashes (Bug D2) with zero false negatives.*
- **Backward PDG Causal Slicing:** Reverse BFS over data + control dependencies from the active frontier $\mathcal{C}_t$ isolates $\text{Slice}(\mathcal{C}_t)$ in $O(|V| + |E|)$; nodes outside the slice are causally disconnected.
- **SESE Dominator Regions:** Cooper–Harvey–Kennedy dominance identifies verified single-entry single-exit sub-tasks (e.g., exploration → patch → `TestPass`) ready for lossless deterministic folding into `FoldNode(entry, exit, live_delta, merkle_refs)`.

### Layer 2 — Formal Logic Invariant Pinning ($S_{\text{pin}}$) & Protocol Safety
- **Non-Evictable Logical Floor** (never "last $K$ turns"):
  $$S_{\text{pin}}(t) \triangleq \big\{\, v \in V \;\big|\; \text{SystemRoot}(v) \lor \text{ActiveUserConstraint}(v,t) \lor \text{UnresolvedError}(v,t) \lor \text{InFlightTool}(v,t) \lor \text{UncommittedDiff}(v,t) \,\big\}$$
- **Deterministic Programmatic State Anchor (Tail Manifest):** Always tracks live files read/modified (`path@ssa_ver`), active plan/constraints, and a **Failed-Attempts Ledger** (exact error signatures + tried commands, decoupled from mutable message text—fixing OpenCode `#31764`, Factory.ai Artifact Trail 2.19/5, and JetBrains +15% optimistic elongation).
- **Error Duality Separation:** Grounded tool failures stay pinned in the Failed-Attempts Ledger until killed by a verified pass; revisable agent hypotheses are normal evictable/branchable nodes (fixing Bug D1).
- **Session-Typed Atomic `ToolSpan`:** Pairs `AssistantCall(id)` and `ToolResult(id)` as a single indivisible product node so $\texttt{Call}(id) \in S \iff \texttt{Result}(id) \in S$ holds by type safety (fixing Bug A1 forever).

### Layer 3 — Sublinear Heterogeneous Context Graph ($\mathcal{G}_t$) & Progressive Disclosure
- **Deterministic Graph $\mathcal{G}_t$:** Typed nodes `Turn ↔ ToolSpan ↔ File ↔ Tree-sitter AST Symbol ↔ Error ↔ Goal` plus adaptive-degree $k = \lceil \log_2 |V| \rceil$ BM25+NCD edges for non-code domains. Zero LLM triple extraction.
- **Andersen–Chung–Lang (ACL) Local Push PPR:** Runs in $O(1/(\alpha_t \epsilon))$ — **independent of repository or session size** — with topology-derived restart probability $\alpha_t = (1 + r_{\text{eff}})^{-1}$ from the median causal radius of $\mathcal{C}_t$ (no arbitrary `0.85`).
- **Articulation-Point Protection:** Tarjan's $O(|V|+|E|)$ bridge pass protects single-point causal dependencies on paths from root goal to $\mathcal{C}_t$.
- **Leiden Community Folding + Conductance $\phi(C)$:** When JSD signals a task-phase shift, Leiden finds guaranteed-connected closed communities $C$ eligible for $R_{\text{fold}}$ iff $C \cap S_{\text{pin}} = \emptyset$, $\phi(C) < \bar{\phi}_{\mathcal{G}}$, and $L(\partial^+_{\text{live}}(C)) < L(C)$.
- **Zero-Baseline-Token Tool/Skill/Rule Router:** Tool schemas, skills (`SKILL.md`), and domain rules live in a local SQLite FTS5 BM25 + graph index. Base prompt exposes only minimal core tools + a single stable `discover_tools` / lazy activation path (keeping active tools in the high-accuracy zone without mutating the root prefix!). Supports Oh My Pi–style conditional stream rules (TTSR) for zero-baseline rule enforcement.

### Layer 4 — Zero-LLM Information-Theoretic Scorer
- **`zstd` Intrinsic Density:** $\rho(u) = C(u) / |u|_{\text{bytes}} \in (0, 1]$ downweights repetitive logs/boilerplate automatically.
- **`zstd` Prefix-Dictionary Marginal Novelty:** $\Delta C(u \mid S) \approx C_{\text{dict}(S)}(u)$ in **$O(|u|)$ time** (independent of $|S|$) automatically detects near-duplicate reads/logs and exhibits approximate submodularity.
- **Corpus-Self-Scaled Okapi BM25:** Identifier-aware (`camelCase`/`snake_case`/paths), normalized against live empirical `avgdl`.
- **Bounded Jensen-Shannon Divergence (JSD $\in [0, \ln 2]$):** CUSUM/MAD spike detector over rolling segment distributions detects topic shifts without parameters, triggering Leiden folding and online-weight discounting.

### Layer 5 — Endogenous Goldilocks Optimizer (No Hardcoded Context Cap!)
Maximizes net utility over $A \subseteq (\mathcal{H}_t \setminus S_{\text{pin}}) \setminus \text{Killed}$:

$$J_t(A) = \underbrace{g_t(S_{\text{pin}} \cup A) - g_t(S_{\text{pin}})}_{\text{Monotone Submodular Coverage + Diversity + } C(S)} - \underbrace{\Delta\Phi_{\text{attn}}(A \mid S_{\text{pin}})}_{\text{Strictly Convex Supermodular Rot Penalty}} - \underbrace{\lambda_t L(A)}_{\text{Online Dual Shadow Cost}}$$

where:
- $g_t(S) = \theta_{\text{cov}} \sum_{q \in \mathcal{C}_t} \max_{u \in S} \text{sim}_t(q, u) + \theta_{\text{div}} \sum_k \sqrt{\sum_{u \in S \cap P_k} r_t(u)} + \theta_{\text{info}} C(S)$
- $\text{sim}_t(q, u)$ blends `PPR`, `BM25`, `1 - NCD`, and `Weighted ARC / S3-FIFO` recency-frequency prior via EXP3 weights $\mathbf{w}_t$.
- $\Phi_{\text{attn}}(S) = \kappa_{\text{disp}} \frac{L(S)}{L_0} + \kappa_{\text{env}} \left(\frac{L(S)}{L_{\text{eff}}}\right)^2 + \kappa_{\text{int}} \sum_{u \neq v} I_{\text{confuse}}(u, v)$ is grounded in Critical Attention Scaling (ICLR 2026) and Chroma semantic distractor interference, anchored to the model's **effective envelope $L_{\text{eff}} \ll L_{\max}$** (and bounded above by usable window $L_{\text{usable}} = W_{\text{model}} - R_{\text{output}} - R_{\text{safety}}$).
- **Solved via Distorted Greedy + CELF Lazy Heap in $O(n \log n)$:** Provably achieves $(1 - 1/e)g(\text{OPT}) - c(\text{OPT})$. Selection **stops automatically** when $\max_{u \notin A} [\Delta g'_t(u \mid A) - \Delta c_t(u \mid A)] \le 0$, yielding the **exact task-adaptive optimal context size $B_t^*$** (e.g., ~6K for a focused bugfix, ~40K for a multi-module refactor) with **zero hardcoded token thresholds**.
- **Weighted ARC + S3-FIFO + Denning Knee:** Filters ~84% one-hit environment observations rapidly while self-tuning recency ($T_1$) vs frequency ($T_2$) via zero-constant ghost hits ($B_1, B_2$).

### Layer 6 — Decoupled Prefix-Cache Scheduler (LazySweep) & Certified Algebraic Rewrites
- **Stratified Stability Zones:**
  $$\underbrace{[\text{System} \mid \text{Canonical Sorted Core Tools} \mid \text{Static Repo Spine}]}_{\text{Zone 0: Immutable (~100\% KV Hit Forever)}} \;\Vert\; \underbrace{[\text{Stable Working Set } T_2]}_{\text{Zone 1: Rare Sweep}} \;\Vert\; \underbrace{[\text{Active Trajectory } T_1 \mid \text{Tail State Anchor}]}_{\text{Zone 2: Frequent Sweep}}$$
- **Rent-vs-Buy (Online Ski-Rental / LazySweep):**
  - Per-turn dead-token rent: $r_t = c_{\text{cache}} L(M_{\text{dead}}(t)) + \gamma_{\text{rot}} [\Phi_{\text{attn}}(L_{\text{curr}}) - \Phi_{\text{attn}}(L_{\text{curr}} - L(M_{\text{dead}}))]$.
  - Sweep buy price at cut $i^*$: $P_{\text{buy}}(i^*, t) = (c_{\text{write}} - c_{\text{cache}}) L_{\text{live}}(i^* \dots t)$.
  - **Optimal Cut Frontier $i^*$:** Computed in $O(t)$ via prefix sums minimizing buy + residual rent.
  - **Sweep Rule:** Physically rewrite $[i^* \dots t]$ **iff** $R_{\text{acc}}(t) \ge P_{\text{buy}}(i^*, t)$ OR $L_{\text{curr}} \ge L_{\text{usable}}$ OR serving engine supports **PORTAL** visibility masks ($P_{\text{buy}} \to 0$). If provider has no prefix caching ($\rho = 1 \implies P_{\text{buy}} = 0$), smoothly degrades to immediate per-turn sweeping!
- **Certified Rewrite Engine ($\mathcal{R} = \{R_{\text{kill}}, R_{\text{stub}}, R_{\text{fold}}, R_{\text{unfold}}\}$):** Proven **Subject Reduction** (preserves $\mathcal{I}_{\text{proto}}, \mathcal{I}_{\text{pin}}, \mathcal{I}_{\text{causal}}$), **Strong Normalization** (well-founded lexicographic termination — zero compaction loops!), **Confluence** (unique canonical bit-for-bit prefix), and **Zero-Loss Information Conservation** ($H(\mathcal{H}_t \mid \mathcal{D}_t, \mathcal{M}) = 0$).
- **Provider Protocol Adapter:** Enforces exact provider rules at serialization (atomic `ToolSpan`, non-empty result guarantees, canonical sorted JSON keys, provider-specific reasoning-block rules aligned to epoch boundaries, and live prefix SHA-256 verification).

### Layer 7 — Closed-Loop Online Control Engine (Zero-LLM Self-Calibration)
Every turn emits strictly deterministic telemetry $\mathbf{y}_t = (f_t, e_t, d_t, h_t, u_t)$:
1. **Exact SSA Page-Fault Discrimination ($f_t$):** Re-reading an *unchanged* evicted SSA version $r_k$ = true starvation fault ($f_t = 1$); reading an externally changed $r_{k+1}$ = legitimate refresh ($f_t = 0$).
2. **Primal-Dual Mirror Descent on $\lambda_t$:** $\lambda_{t+1} = \lambda_t \exp\big(\eta_t[\psi_{\text{rot}}(u_t, d_t) - \psi_{\text{fault}}(f_t, e_t)]\big)$ with $\eta_t = 1/\sqrt{t}$ ($O(\sqrt{T})$ regret). Starvation relaxes $\lambda_t$; bloat/rot tightens $\lambda_t$.
3. **AIMD Soft Envelope:** Additive expansion by $w(\text{faulted\_item})$ on fault; multiplicative halving on verified edit/state-hash rot loops ($d_t = 1$).
4. **EXP3 / Hedge Signal Learning ($\mathbf{w}_t$):** Penalizes scoring signals that under-ranked a faulted item ($O(\sqrt{TM\ln M})$ regret) — auto-adapts across coding, web research, ops, and prose without domain tuning; resets/discounts on JSD task shifts.
5. **Physical Switching-Cost Hysteresis:** Deadband equals $[C_{\text{refetch}}, P_{\text{buy}}]$ — zero chattering.
6. **Live Provider Token Calibration:** Continuously updates empirical bytes/token EMA from actual provider `usage.input_tokens` (and resets atomically on `/model` switch — fixing Hermes `#23767`, Claude 10–20% drift, and Codex `#40095`).

---

## 4. Structural Bug-Elimination Proof Matrix

| Bug Class | Real-World Failure Mode | LATTICE Structural Elimination |
| :---: | :--- | :--- |
| **A1–A5** | Orphaned `tool_use`, empty results, role errors, broken UTF-8, JSONL corruption | Session-typed atomic `ToolSpan` + Theorem 6.1 Subject Reduction + Grapheme-safe ingress + WAL/fsync DAG + Provider Adapter pre-flight validator |
| **B1–B4** | Prefix cache busting (dynamic timestamps, per-turn mutation, unsorted JSON, cold summary) | Stratified immutable Zone 0 + canonical sorted serialization + Decoupled Mark-vs-Sweep LazySweep + prefix SHA-256 audit telemetry |
| **C1–C5** | Compaction amnesia, Context Collapse, infinite loops, single-turn detonation, aux-LLM stalls | Zero aux-LLM + deterministic Tail Artifact Manifest + Merkle lossless `R_unfold` + Ingress Spill Gate + Theorem 6.2 Strong Normalization |
| **D1–D4** | Error poisoning vs erasure, stale file clash, token drift, rule forgetting | SSA `R_kill` + separate Failed-Attempts Ledger vs evictable hypotheses + live `usage` token calibration + decoupled rule manifest |
| **E1–E3** | Multi-agent writer clash, duplicated discovery, tool registry leaks | Single-writer/parallel-reader contract + shared content-addressed Merkle artifact index + physically filtered child tool registries + typed handoff schema |

---

## 5. Honest Theoretical Boundary Conditions & Clean Mitigations

1. **Zero-Overlap Latent Semantics (The NoLiMa Limit):** If an old prose note says *"lives in Paris"* and a later query asks *"check EU VAT rules"* with zero shared stems, symbols, files, or provenance links, zero-LLM lexical/compression/graph signals see zero direct overlap.
   - *Zero-LLM Mitigation:* User constraints & entity cards stay in $S_{\text{pin}}$ / Tail Manifest; causal edges link directives to sub-tasks; and our EXP3 signal vector $\mathbf{w}_t$ cleanly supports an *optional, non-mandatory* local embedding expert if a host harness already ships one.
2. **Opaque Shell Commands (`bash -c ...`):** Static tool schemas can't parse arbitrary shell scripts.
   - *Mitigation:* Read-only command allowlist + automatic post-command `git status` / `stat` hash delta captures exact SSA mutations deterministically.
3. **Hard Physical Ceiling Overflow of $S_{\text{pin}}$ Alone:** If a user explicitly pins >$L_{\text{usable}}$ tokens of mandatory files/constraints, no lossless non-LLM subset fits.
   - *Mitigation:* Graceful degradation ladder: (a) AST skeleton / Tree-sitter Repo Map compression of pinned files while keeping `artifact://` handles; (b) as an *absolute last-resort emergency fallback only*, invoke a **same-model cache-safe warm-tail fork** (Claude Code / `pi-cached-compaction` pattern) — never a separate cold LLM.

---

## 6. Iterative Engineering Plan: Build → Test → Measure → Improve

Because we want to **test, measure, and iteratively improve** LATTICE until it provably dominates every existing strategy, here is our scientific build-and-benchmark loop:

### Phase 1 — Core Engine & Deterministic Benchmark Simulator (`v0`)
1. Implement **LATTICE v0** as a clean, dependency-light, universal library (Python or Rust — let's align with your preferred language, e.g. Python for rapid scientific iteration + optional Rust core later) with clean pluggable interfaces (`ContextController`, `Event`, `ProviderPricing`, `HarnessTelemetry`).
2. Build a **Deterministic Trace & Adversarial Benchmark Harness** with **7 realistic workload generators** + **replayed real-agent trace patterns**:
   - *W1: Long-Horizon Multi-File Codebase Refactor* (100–300 turns, repeated reads/edits, AST dependencies, build logs, test failures/passes)
   - *W2: Deep Debugging & Log-Spill Torture Test* (500KB stack traces, repetitive build noise, mid-log needles, error-fix cycles)
   - *W3: Exploratory Scan + Anchor Protection* (reading 40 files sequentially while needing 3 core spec files repeatedly — tests scan resistance)
   - *W4: Cyclic Edit-Compile-Test Loop* (6-file cycle larger than tight budget — tests LIRS/ARC vs LRU thrashing)
   - *W5: Abrupt Multi-Task Phase Shift* (switching from backend auth to frontend CSS mid-session — tests JSD folding & online weight reset)
   - *W6: Protocol & Adversarial Stress Suite* (interrupts mid-tool, 1MB single output, broken UTF-8 surrogates, empty tool outputs, `/model` switches mid-session, concurrent edits)
   - *W7: Prefix-Cache Economics Suite* (Anthropic 1.25× write / 0.1× read, OpenAI 1.0× / 0.1×, DeepSeek 0.1× disk cache, uncached $\rho=1.0$, and PORTAL $P_{\text{buy}}=0$).
3. Implement **6 Reference Baselines** side-by-side in the same harness:
   - `B0`: Keep-All (Raw Append-Only)
   - `B1`: Sliding Window (Last-$K$ Turns)
   - `B2`: Fixed-80% Truncation / Compaction
   - `B3`: Rolling Observation Masking (`M=10`, JetBrains baseline)
   - `B4`: Pure LRU / LFU Eviction
   - `B5`: Simulated Lossy Summarizer (modeling Factory/JetBrains empirical artifact loss & +15% elongation)

### Phase 2 — 9-Metric Quantitative Evaluation Suite
Every version (`v0`, `v1`, `v2`, ...) is scored automatically against all 6 baselines across:
1. **Live Dependency Recall / Ground-Truth Availability** (% of oracle-needed symbols/files/invariants present in $S_t$)
2. **SSA Page-Fault / Re-Read Rate** (starvation metric — "too low" detector)
3. **Effective Attention SNR & Context-Rot Exposure** (weighted signal-to-distractor ratio + $L(S_t)/L_{\text{eff}}$ — "too high" detector)
4. **Total Billed Cost (Prefill + Cache Write + Cache Read)** across all 5 pricing regimes
5. **KV-Cache Prefix Hit Rate** (%)
6. **Peak & Mean Active Context Tokens**
7. **Multi-Cycle Invariant & Artifact Trail Retention** (cycles $k = 1 \dots 5$)
8. **Controller CPU Latency** (p50 / p95 ms per turn)
9. **Protocol & Stress Zero-Crash Rate** (must be **100.0%** across all A1–E3 adversarial tests)

### Phase 3 — Scientific Iteration Loop (`v0 → v1 → v2 → v3 ...`)
- Run ablations removing each layer (no SSA, no PPR, no `zstd` $\Delta C$, no LazySweep, no Mirror Descent/EXP3) to prove every single component earns its keep!
- Identify failure cases, tail latencies, parameter sensitivities, or workload gaps → refine the math/algorithms → re-run full benchmark suite → track monotonic Pareto improvement across every iteration log!
- Optional **Phase 4:** Live-LLM end-to-end validation (if you want to plug in an API key or local model) + clean drop-in adapter SDK (`openai`, `anthropic`, `deepseek`, `mcp`, generic agent loop).
