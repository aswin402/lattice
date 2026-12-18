# Context Management Research Dossier: Hermes Agent, Prime Agent, and Mercury Agent

**Research Scope:** Deep technical analysis of context management architectures, persistent memory layers, compaction/folding mechanisms, tools, real-world bugs, and structural trade-offs across three specialized/frontier AI agent ecosystems (2025–2026), synthesized toward designing a **universal, non-hardcoded, no-separate-LLM context architecture**.

---

## Executive Comparison Matrix

| Dimension | 1. Hermes Agent (`NousResearch/hermes-agent`) | 2. Prime Agent (`PrimeIntellect-ai/prime-agent`) | 3A. Inception Labs Mercury (dLLM Family in Harnesses) | 3B. Cosmic Stack Mercury Agent (`cosmicstack-labs/mercury-agent`) |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Nature** | Open-source self-improving autonomous agent runtime & multi-surface gateway | Open-source Rust/IPython Recursive Language Model (RLM) & Continual Harness | Commercial Diffusion LLMs (dLLMs) deployed as ultra-fast subagents/compactors/editors inside external harnesses | Open-source local-first 24/7 soul-driven daemon agent harness |
| **Working Context Model** | Linear transcript + `ContextEngine` ABC; Frozen Snapshot system prompt | 4-tier hierarchy: `L0` weights, `L1` active tokens, `L2` persistent IPython REPL vars/subagents, `L3` JSONL/Continual Harness | 128K–1M native windows (Mercury 2 → 3) via parallel coarse-to-fine block diffusion; decoupled subagent isolation | Linear transcript with fixed-window tool stubbing (>8 steps), 24KB output cap, Token Saver mode |
| **Persistent Memory** | Bounded `MEMORY.md` (~2.2K chars) & `USER.md` (~1.375K chars) + SQLite FTS5 (`state.db`) + pluggable `MemoryProvider` (Honcho) | `L3` Continual Harness (CRUD durable state: supplemental prompts, memories, skills, subagent specs) + append-only JSONL trees | Stateless API models; external harnesses supply persistence | `soul.md` / `persona.md` / `taste.md` / `heartbeat.md` + SQLite FTS5 "Second Brain" (`UserMemoryStore`, Active/Durable tiers) |
| **Procedural / Skill Layer** | 3-level progressive disclosure `SKILL.md` (`agentskills.io`) + `skill_manage` self-authoring loop | Versioned Continual Harness skills & subagent specs updated via `/refine` with snapshot rollbacks | Dynamic MCP `find-tool` sub-second retrieval (avoids schema bloat); KTO-aligned Apply-Edit / FIM (`Mercury Edit 2`) | Soul/taste markdown directives + permission-hardened tool policies |
| **Compaction / Folding** | Phase 1 deterministic `_prune_old_tool_results` → Phase 2 auxiliary LLM structured summary (`protect_first`/`protect_last`); pluggable lossless DAG (`hermes-trove`) | Prompt-as-a-variable in REPL; `compact.run()` / threshold prefix rewrite + **asynchronous agentic GC** pruning `L2` REPL vars & subagents | External harnesses offload session compaction to Mercury 2/2.5 subagents (e.g., Augment Code: -82% latency, -90% cost vs Sonnet) | Deterministic tool-output stubbing (>8 steps) + 24KB single-output cap + opt-in Token Saver |
| **Separate LLM Dependency?** | **Yes** (`agent/auxiliary_client.py` for compression, `session_search` summaries, titles, approvals) | **Yes** (sub-LLMs via `llm_batch`/`rlm.spawn`, compaction summaries, and spawned GC subagent) | **Core premise** (is *literally* a dedicated fast secondary dLLM for compaction/routing/editing) | **Partial** (deterministic tool stubbing, but async `extractMemory()` ~800-tok LLM call per turn + hourly consolidation) |
| **Prompt Cache Strategy** | High priority: **Frozen Snapshot** keeps system prefix byte-identical mid-session | Prefix breaks on L1 compaction; preserves `L2` kernel state instead of relying solely on L1 cache | **Structural tension**: bidirectional attention causes KV drift across denoising steps; mitigated via block diffusion | Live TUI tracking of cached vs new input vs output tokens; dynamic ~900-char memory injection risks prefix churn if placed early |
| **Signature Failure Modes** | Infinite compression loops (`#53008`), 10-min hangs (`#78981`), orphaned `tool_call` splits (`#647`), memory demotion (`#17251`) | Non-RLM model code-writing failures, REPL loops/OOM, unguarded `/refine` drift, `verifiers` compaction edge loss (`#3039`, `#3038`) | Diffusion token-revision quirks, block-diffusion KV trade-offs, multi-turn tool latency still dominates wall clock | Sub-agent tool-registry escape (`#74`), brittle hardcoded constants (8 steps / 24KB / 74% / 900 chars) |

---

## 1. Hermes Agent (Nous Research)

### 1.1 Exact Project Identity & Source Links
* **Project:** Hermes Agent — an open-source, self-improving, always-on autonomous AI agent framework and multi-surface runtime (CLI, TUI, desktop, Telegram/Discord/Slack messaging gateways) built by **Nous Research**.
* **Primary Repository:** [https://github.com/NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)
* **Key Source Modules Verified:**
  * Context Compressor: [`agent/context_compressor.py`](https://github.com/NousResearch/hermes-agent/blob/main/agent/context_compressor.py)
  * Pluggable Context Engine ABC: `agent/context_engine.py`
  * Auxiliary Model Router: `agent/auxiliary_client.py`
  * Session Database: `hermes_state.py` (`~/.hermes/state.db`)
  * Session Search Tool: `tools/session_search_tool.py`
  * Subagent Delegation Tool: `tools/delegate_tool.py`
  * Agent Loop & Gateway: `run_agent.py`, `conversation_loop.py`, `gateway/run.py`
* **Documentation:**
  * Official Docs Portal: `https://hermes-agent.nousresearch.com`
  * Skills Guide (in-repo): [`website/docs/guides/work-with-skills.md`](https://github.com/NousResearch/hermes-agent/blob/main/website/docs/guides/work-with-skills.md)
* **Key Plugins & Ecosystem Extensions:**
  * **Honcho (`hermes-plugin-honcho`)** by Plastic Labs ([https://honcho.dev](https://honcho.dev)) — external dialectic user-modeling `MemoryProvider`.
  * **`hermes-trove` / `hermes-lcm`** — community DAG-based, SQLite-backed Lossless Context Management (LCM) plugin (inspired by TROVE / *lossless-claw*) implementing `ContextEngine`.
  * **`LLMSlim`** ([https://llmslim.app](https://llmslim.app)) — pluggable deterministic text-slimmer alternative engine.

---

### 1.2 Core Context Architecture

Hermes separates **hot always-on state**, **warm on-demand procedural state**, **cold episodic recall**, and **isolated delegation sandboxes** to maximize provider-side prompt cache hits while supporting multi-week agent continuity:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                       SYSTEM PROMPT (FROZEN SNAPSHOT)                   │
│  [Immutable Base Prompt] + [Workspace: .hermes.md / AGENTS.md / CLAUDE] │
│  + [Curated Hot Memory: MEMORY.md (≤2.2K) + USER.md (≤1.375K) FROZEN]  │
│  + [Skills Level-1 Metadata Index]  +  [Honcho / MemoryProvider block]  │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ (Static prefix → high KV/prompt cache hits)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    WORKING TRANSCRIPT (ContextEngine)                   │
│  [protect_first] ──► [Middle: Pruned & Summarized] ──► [protect_last]   │
│                                                                         │
│   On-Demand Injections:                                                 │
│   • Skills Level-2 (full SKILL.md body) & Level-3 (scripts/templates)   │
│   • session_search (SQLite FTS5 BM25 + auxiliary summary excerpts)      │
│   • delegate_task results (consolidated summaries from depth≤2 children)│
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ (Async / Pre-compress hooks)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       PERSISTENT DISK LAYER (~/.hermes/)                │
│  • memories/MEMORY.md & USER.md (injection-scanned disk writes)         │
│  • state.db (SQLite + FTS5 full transcript archive across surfaces)     │
│  • skills/**/SKILL.md (self-authored procedural memory via skill_manage)│
│  • Optional external MemoryProvider (e.g., Honcho dialectic graph)      │
└─────────────────────────────────────────────────────────────────────────┘
```

1. **Working Context & Frozen Snapshot Pattern:**
   * At session start, Hermes discovers workspace instruction files (`.hermes.md`, `AGENTS.md`, `CLAUDE.md`), loads `MEMORY.md` and `USER.md`, and injects Level-1 skill metadata into the system prompt.
   * Crucially, curated memory is **frozen into the session's initial system prompt snapshot**. When the agent calls `memory_tool` mid-session to write a new fact, it persists immediately to disk (`~/.hermes/memories/`) so future sessions inherit it, **without mutating the active session's system prompt prefix**. This deliberate trade-off preserves provider-side prompt caching (e.g., Anthropic / OpenAI prefix caches) across dozens of turns.
2. **Persistent Curated Memory (`MEMORY.md` & `USER.md`):**
   * Strictly bounded character budgets: `MEMORY.md` is capped at **~2,200 characters (~800 tokens)** for environment facts, conventions, and operational lessons; `USER.md` is capped at **~1,375 characters** for user communication style, preferences, and constraints.
   * `memory_tool` exposes `add`, `replace`, and `remove` (omitting `read` because the full snapshot is already prompt-injected).
   * **Prompt-Injection Defense:** Because memory entries are injected into future system prompts, Hermes runs security scans on incoming memory writes to detect prompt-injection strings, credential exfiltration attempts, SSH backdoors, and invisible Unicode payloads before persisting.
3. **Cold Episodic Recall (`state.db` + SQLite FTS5):**
   * Every conversation across CLI, TUI, and messaging gateways is archived into local SQLite (`~/.hermes/state.db`) indexed via **FTS5 (BM25 + phrase matching)**—deliberately avoiding vector databases and embedding pipelines.
   * `tools/session_search_tool.py` supports discovery, scroll, search-in-session, read, and browse modes using anchored sliding windows, then passes matching slices through a lightweight auxiliary model to synthesize compact recall snippets.
4. **Procedural Memory (3-Level Progressive Disclosure Skills):**
   * Compatible with the `agentskills.io` `SKILL.md` standard (YAML frontmatter + markdown instructions).
   * **Level 1 (Always-On):** Lightweight metadata index (name + description) in the base prompt.
   * **Level 2 (On-Demand):** Full `SKILL.md` procedural body loaded into working context only when relevant.
   * **Level 3 (Execution Artifacts):** Bundled helper scripts, templates, and reference assets brought into scope strictly during workflow execution.
   * **Closed Self-Improvement Loop:** Using `skill_manage`, Hermes autonomously creates, patches, and refines skills after solving novel multi-step tasks without weight updates.
5. **External Dialectic User Modeling (`MemoryProvider` & Honcho):**
   * `MemoryProvider` exposes lifecycle hooks—most notably **`on_pre_compress`**, which fires immediately before context pruning/summarization so external memory managers can harvest facts before conversational details are compressed away.
   * The optional **Honcho** plugin (`hermes-plugin-honcho` by Plastic Labs) adds cross-device, cross-surface (CLI/Telegram/Discord/git-repo) dialectic user modeling beyond flat markdown files.
6. **Subagent Delegation (`tools/delegate_tool.py`):**
   * `delegate_task` spawns isolated child `AIAgent` instances (single or parallel batch) with **scoped toolsets** (e.g., read-only code analysis) and isolated execution backends (local, Docker, SSH, Singularity, Modal, Daytona).
   * **Hard Structural Guardrails:** Recursion is capped at **`max_depth = 2`** (parent → child; grandchildren forbidden). Child agents are blocked from recursive delegation, direct user interaction, and mutating global `MEMORY.md`/`USER.md`; only a consolidated summary returns to the parent context.

---

### 1.3 Context Management Mechanisms & Tools

* **Pluggable `ContextEngine` ABC (`agent/context_engine.py`):** Decouples transcript lifecycle management from the main agent loop (`config.yaml` → `context.engine: "compressor"` vs `"lcm"` / `hermes-trove` / `LLMSlim`).
* **Two-Phase Default Compaction (`agent/context_compressor.py`):**
  1. **Triggering:** Evaluates `should_compress()` against a dynamic watermark relative to the active model's usable context window (commonly `threshold_percent` default `0.50` at the inner compressor, paired with an outer gateway hygiene safety net around `0.85` and anti-thrashing guards).
  2. **Boundary Protection:** Locks **`protect_first`** (system prompt + foundational early user/assistant exchanges) and **`protect_last`** (recent active tail window, e.g., last ~20K tokens or last $N$ turns). Only the middle slice `messages[compress_start:compress_end]` is eligible for reduction.
  3. **Phase 1 — Deterministic Tool-Output Pruning (`_prune_old_tool_results`):** Cheaply scans old tool results in the compressible zone before making any LLM call, replacing oversized historical tool outputs with deterministic placeholders (e.g., `[Old tool output cleared to save context space]`).
  4. **Phase 2 — Structured Auxiliary LLM Summarization (`_generate_summary`):** Invokes `agent/auxiliary_client.py` (`call_llm(task="compression")` via a designated `summary_model` or fallback chain such as Gemini Flash / OpenRouter tiers) to condense the middle turns into a strict schema:
     * `## Goal`
     * `## Constraints & Preferences`
     * `## Progress` (`### Done` with exact file paths/commands/results; `### In Progress`)
     * `## Key Decisions`
  5. **Iterative Re-compression:** Subsequent threshold crossings fold older summaries plus newly aged turns iteratively so long autonomous loops stay bounded.
* **Lossless Plugin Alternative (`hermes-trove` / `hermes-lcm`):** Replaces destructive middle-window summarization with a SQLite-backed **summary DAG**: raw turns remain permanently archived on disk while the active prompt holds hierarchical summary nodes, plus explicit drill-down recall tools for exact recovery.

---

### 1.4 Known Bugs, Limitations & Trade-offs

Real GitHub issues documented in `NousResearch/hermes-agent` expose classic failure modes of auxiliary-LLM, boundary-sliced lossy compression:

| Issue / Area | Documented Mechanism & Root Cause |
| :--- | :--- |
| **Infinite Compression Loop (`#53008`)** | When the configured auxiliary compression model has a smaller context window than the main model's trigger threshold, Hermes auto-lowers the session threshold, triggering repeated back-to-back compression cycles without converging. |
| **10-Minute Compression Stalls (`#78981`)** | On very large contexts (e.g., 500K-token DeepSeek sessions), streaming compression calls can stall for up to 10 minutes lacking automatic timeout aborts or deterministic fallbacks, freezing the agent. |
| **Orphaned Tool-Call Slicing (`#647`)** | Slicing boundaries by raw message index or token count can split an `assistant` message containing a `tool_call` from its subsequent `tool` result message, producing an invalid sequence that providers reject with HTTP 400. Similarly, triggering compaction mid-flight after an assistant declares intent + emits a `write_file` call drops pending execution state. |
| **Model-Switch Token Undercounting (`#23767`) & Amnesia (`#17013`)** | Switching mid-session via `/model` to a model with a smaller context window caused undercounted token estimates (sending repeated oversized prompts) or severed access to active session context and memory files. |
| **Gateway Caching Bad Window Limits (`#150519`)** | Transient HTTP 400 errors or sub-64K limits returned by gateways could be persistently cached as the model's true context ceiling, breaking cron and auxiliary runs until manually cleared from the cache table. |
| **Memory Demotion & Restart Amnesia (`#17251`)** | Compaction passes occasionally reframed `MEMORY.md` rules as passive "background reference" rather than active constraints, causing behavioral drift or amnesia across gateway restarts. |
| **Brittle Fixed Memory Cap (`#20849`)** | The hard 2,200-char cap on `MEMORY.md` and exact string-replacement semantics in `memory_tool` cause write failures and fragile edits when managing rich project guidelines. |
| **Silent Truncation (`#3694`) & Bloat Defaults (`#32156`)** | Early/edge truncation dropped preferences and project terminology silently without user notice or an `on_context_truncation` observability hook; conversely, a conservative `0.5` threshold allowed massive build-log/tool bloat before firing. |

**Architectural Trade-offs:**
* **Secondary LLM Dependence:** Core compaction (`_generate_summary`) and `session_search` synthesis rely on `auxiliary_client.py`. Whenever the auxiliary provider lags, rate-limits, or mismatches context size with the primary model (`#53008`, `#78981`), the entire agent stalls.
* **Frozen Snapshot Staleness:** Freezing `MEMORY.md` mid-session maximizes prompt caching, but means mid-session memory edits are invisible in the system prompt until the next session/rebuild.
* **Lossy Default vs. DAG Complexity:** Default compaction permanently loses fine-grained details (exact line numbers, subtle errors) from the middle window unless users install `hermes-trove` or rely on `session_search` to dig back into `state.db`.

---

### 1.5 Key Inspirations & Lessons for a Universal, No-Separate-LLM Architecture
1. **Adopt the Frozen Prefix Snapshot invariant** — never mutate the top of the system prompt mid-session; route mid-session state updates to append-only tail blocks or on-demand pull tools so prefix KV caching stays intact.
2. **Adopt Deterministic Phase-1 Tool Pruning (`_prune_old_tool_results`) and Pluggable `ContextEngine` Abstraction** — deterministic eviction of stale tool payloads yields most of the token savings at zero LLM cost and zero latency.
3. **Adopt Strict Atomic Turn-Group Boundaries** — never slice between a `tool_call` and its `tool_result` (solving `#647` by construction via grouping assistant+tool pairs as indivisible units).
4. **Adopt 3-Level Progressive Disclosure & SQLite FTS5** — zero-embedding BM25 lexical recall over archived transcripts + lazy skill loading eliminates external vector DB and auxiliary-model overhead if recall returns bounded raw windows rather than LLM-summarized excerpts.
5. **Avoid Auxiliary-Model Window Mismatches & Silent Compaction** — removing the separate summarizer LLM completely eliminates `#53008` and `#78981`.

---

## 2. Prime Agent (Prime Intellect)

### 2.1 Exact Project Identity & Source Links
* **Project:** **Prime Agent** — an open-source, Rust-rewritten terminal coding and research agent harness developed by **Prime Intellect** (with collaborators from MIT CSAIL and Princeton), operationalizing **Recursive Language Models (RLMs)** and the **Continual Harness** paradigm.
* **Disambiguation Check:** Verification across GitHub and arXiv confirms that in the 2025–2026 AI agent harness landscape, "Prime Agent" uniquely refers to Prime Intellect's `PrimeIntellect-ai/prime-agent` stack (and its companion training/evaluation repos).
* **Primary Repositories:**
  * Production Agent Harness: [https://github.com/PrimeIntellect-ai/prime-agent](https://github.com/PrimeIntellect-ai/prime-agent)
  * Minimal RLM Training Harness (ACP-compatible): [https://github.com/PrimeIntellect-ai/nano-rlm](https://github.com/PrimeIntellect-ai/nano-rlm)
  * Agentic RL & Evaluation Environment Library (`RLMEnv`, v1): [https://github.com/PrimeIntellect-ai/verifiers](https://github.com/PrimeIntellect-ai/verifiers)
  * Distributed Async RL Training Stack: [https://github.com/PrimeIntellect-ai/prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)
* **Primary Technical Papers:**
  * *Recursive Language Models* — Alex L. Zhang, Tim Kraska, Omar Khattab (MIT CSAIL, Dec 2025 / NeurIPS 2026): [`arXiv:2512.24601`](https://arxiv.org/abs/2512.24601)
  * *Prime Agent: A Self-Improving RLM Harness* — Seth Karten, Alex L. Zhang, Kevin Thomas, Sebastian Müller, Elie Bakouch, Daniel Auras, Mika Senghaas, Fares Obeid, Konstantin Dunas, Johannes Hagemann, Sami Jaghouar (Prime Intellect / MIT / Princeton, 2026): [`arXiv:2608.23552`](https://arxiv.org/abs/2608.23552)
* **Official Technical Blog Posts:**
  * RLM Paradigm Post: [https://www.primeintellect.ai/blog/rlm](https://www.primeintellect.ai/blog/rlm)
  * Prime Agent Launch Post: [https://www.primeintellect.ai/blog/prime-agent](https://www.primeintellect.ai/blog/prime-agent)
  * Verifiers v1 Architecture Post: [https://www.primeintellect.ai/blog/verifiers-v1](https://www.primeintellect.ai/blog/verifiers-v1)

---

### 2.2 Core Context Architecture

Prime Agent rejects the assumption that an agent's working state must live as a linear sequence of chat tokens. Instead, it structures context across a **4-tier memory hierarchy (`L0`–`L3`)** centered on a **persistent IPython REPL** and a **CRUD-editable Continual Harness**:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  L0: MODEL WEIGHTS (Fine-tuned via prime-rl + verifiers / nano-rlm)     │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼─────────────────────────────────────┐
│  L1: ACTIVE TOKEN CONTEXT (Ephemeral, Compactable)                      │
│  • Immutable Base Prompt + Supplemental Continual Harness Prompt        │
│  • Recent reasoning & serialized slices pulled explicitly from L2       │
│  • Prefix rewritten via automatic threshold or REPL `compact.run()`     │
└───────────────────▲───────────────────────────────────┬─────────────────┘
   Explicit print / │ serialization                     │ Python code /
   tool return      │                                   │ `rlm.spawn()`
┌───────────────────┴───────────────────────────────────▼─────────────────┐
│  L2: PERSISTENT IPYTHON REPL & LIVE SUBAGENT GRAPH                      │
│  • Prompt-as-a-Variable: huge files, logs, tool outputs live as RAM     │
│    Python objects (NEVER dumped raw into L1 attention)                  │
│  • Programmatic slicing, regex, AST parsing, aggregation                │
│  • `rlm.spawn(...)` / `llm_batch(...)` parallel & A2A subagents         │
│  • Asynchronous **Agentic Garbage Collector** prunes stale vars/agents  │
└───────────────────▲───────────────────────────────────┬─────────────────┘
   Reload / Query   │                                   │ Append-only /
   past events      │                                   │ `/refine` CRUD
┌───────────────────┴───────────────────────────────────▼─────────────────┐
│  L3: CONTINUAL HARNESS & DISK STORAGE (Durable Across Sessions)         │
│  • Append-only JSONL session logs (branching/forking, model switches)   │
│  • Versioned CRUD state: supplemental prompts, memories, SKILL.md,      │
│    subagent blueprints (with snapshot rollback safety)                  │
└─────────────────────────────────────────────────────────────────────────┘
```

1. **The RLM Abstraction ("Prompt-as-a-Variable"):**
   * Originating from `arXiv:2512.24601` and operationalized in `verifiers`'s `RLMEnv`, `nano-rlm`, and `prime-agent`: massive documents, search results, repo trees, and raw execution logs are bound to **external Python variables inside a persistent IPython REPL** rather than injected into `L1` token space.
   * The root LLM acts as a control plane: it writes Python code to inspect metadata, search/slice subsets, run deterministic filtering, and selectively serialize only high-signal values into `L1`. This allows scaling to 10M+ effective input tokens while avoiding quadratic attention blowup and "context rot."
2. **Programmatic Subagent Swarms (`rlm.spawn` & `llm_batch`):**
   * Rather than static JSON tool-calling menus, subagents are first-class **function calls inside Python**:
     * In `verifiers`'s `RLMEnv`: `llm_batch(...)` fans out parallel sub-queries over slices of `context` to smaller/cheaper sub-LLMs (e.g., `GPT-5-mini` or fine-tuned `Qwen3-8B`), keeping heavy raw tool outputs isolated inside sub-calls.
     * In `prime-agent`: `rlm.spawn(...)` launches real asynchronous/background child agents whose return values bind directly to Python variables in `L2`. Subagents support direct **Agent-to-Agent (A2A)** messaging and cross-session communication.
3. **Durable Continual Harness (`L3` CRUD State):**
   * Traditional harnesses hardcode prompts, tool lists, and subagent personas at design time. Prime Agent treats its entire supplemental scaffold—supplemental prompts, memories, skill descriptions, and subagent blueprints—as **durable CRUD state** stored on disk alongside append-only **JSONL** session trees (tracking branching, forking, model switches, and raw pre-compaction events).
   * The **`/refine`** command triggers an evidence-backed trajectory review that proposes small, versioned patches to `L3` state (never touching the immutable base system prompt), backed by snapshot rollback safety.
4. **Runtime & Ecosystem Infrastructure:**
   * Rewritten in **Rust** for daemon reliability and low overhead, paired with a **`pi`-based TUI** (with an *Agents View* for human oversight), background daemons for session recovery, and **ACP (Agent Client Protocol) / RPC / JSON** interfaces for IDE embedding.
   * **`verifiers` v1** cleanly separates **Tasksets** (what is solved), **Harnesses** (how it is solved—ReAct, Bash, RLM), and **Runtimes** (local, Docker, E2B, Prime Sandboxes), preserving non-linear branching rollouts and compaction edges directly for RL training in **`prime-rl`**.

---

### 2.3 Context Management Mechanisms & Tools

* **Explicit & Automatic `L1` Compaction (`compact.run()`):**
  * When `L1` approaches token limits—or whenever the agent explicitly calls `compact.run()` inside the REPL—the harness rewrites the `L1` conversational prefix into a handoff summary.
  * **Crucial Distinction from Standard Compaction:** Compaction *only* rewrites `L1`. The **IPython kernel (`L2`) stays alive with all variables intact**, and raw historical events remain permanently queryable in disk-backed **JSONL (`L3`)**. Thus, compaction is structurally decoupled from state loss.
* **Agentic Garbage Collection (`L2` State Hygiene):**
  * Because persistent REPLs accumulate stale dataframes, multi-megabyte strings, and finished/detached subagent handles over multi-hour sessions, Prime Agent runs **asynchronous agentic garbage collection**: a spawned background subagent inspects `L2` alongside `L1` compaction to delete unneeded REPL variables and reap inactive subagent sessions.
* **RLM Context Folding via RL (`prime-rl` + `verifiers`):**
  * Rather than relying solely on prompt engineering, Prime Intellect trains models (e.g., `RLM-Qwen3-8B` in the MIT paper; `verifiers` + `prime-rl` pipelines) directly on RLM rollouts so models learn *when* to slice via code, *when* to call `llm_batch`/`compact.run()`, and how to fold context optimally under reward signals.

---

### 2.4 Known Bugs, Limitations & Trade-offs

#### Documented Codebase Bugs (`PrimeIntellect-ai/verifiers` & `prime-agent`)
* **`verifiers` Issue `#2924` (RLM Harness ShellJob Return Bug):** Assigning an awaited shell job inside an RLM REPL cell (`r = await rlm.shell.run(...)`) returned an empty tool result, breaking variable-bound state capture.
* **`verifiers` Issue `#3039` (Lost Compaction Edges on Deadline Cancel):** In the ACP harness, when an agent deadline cancelled a prompt without sending a shutdown request, the agent's **compaction edges were dropped**, corrupting trajectory lineage.
* **`verifiers` Issue `#3038` (Rejected Compaction Leakage into RL Training):** In the default bash harness, rejected compaction summaries still emitted `Branch.trainable=True`, risking training models on bad/discarded compactions.
* **`verifiers` Issue `#2937` (Silent Toolset Shadowing + 180s Timeout):** Defining a toolset method named `run` shadowed `Toolset.run()`, crashing the tool server at launch while masking the root error behind a 180-second port timeout.

#### Fundamental Architectural Limitations & Trade-offs (from `arXiv:2512.24601`, `arXiv:2608.23552`, and Prime Agent Docs)
1. **Model Co-Training Gap (Capability Floor):** Standard frontier models are trained for sequential chat/JSON tool use, not programmatic RLM self-context management. Untrained models frequently write buggy slicing scripts, print giant objects back into `L1` (defeating the entire RLM benefit), or under-utilize `L2` variables.
2. **REPL Code Fragility & Infinite Loops:** Giving the model imperative Python control over its own context introduces runtime exceptions, hanging loops, and accidental memory leaks inside `L2`.
3. **Persistence $\neq$ Security Sandbox:** Prime Agent explicitly warns that its persistent IPython REPL and background daemon are designed for *state recovery*, **not security isolation**. Autonomous code execution can damage host files unless externally containerized.
4. **Error Propagation & Global Narrative Fragmentation:** Slicing large corpora into isolated `llm_batch` / `rlm.spawn` chunks can miss holistic cross-cutting dependencies, while a single hallucination in a child call silently corrupts parent aggregation.
5. **Latency & Unpredictable Cost Multipliers:** Every RLM step incurs a sequential `generate → execute REPL → spawn sub-LLMs → return` round-trip, degrading wall-clock latency for interactive tasks. Without strict recursion/turn caps, unconstrained subagent trees can multiply API costs unpredictably.
6. **Unguarded Self-Refinement Drift (`/refine`):** Automated updates to `L3` Continual Harness rules lack a built-in semantic scope checker; without strict external verification gates (e.g., deterministic test suites), `/refine` can overfit to noisy trajectories and pollute future sessions with bad heuristics.
7. **Heavy Secondary-LLM Footprint:** Despite deterministic Python slicing in `L2`, Prime Agent still depends heavily on secondary LLM invocations for `llm_batch`, `rlm.spawn`, `L1` compaction summaries, and its spawned **agentic garbage collector**.

---

### 2.5 Key Inspirations & Lessons for a Universal, No-Separate-LLM Architecture
1. **Separate Execution State (`L2`) from Attention State (`L1`) and Durable Log (`L3`)** — This is arguably the single cleanest architectural insight in 2025–2026 agent design. Storing large tool outputs, files, and search results as **addressed external handles/objects** (and only serializing compact metadata/slices into `L1`) eliminates 90% of context rot *deterministically*, without needing an LLM summarizer.
2. **Make Compaction Non-Destructive via Append-Only `L3` Logs + Pointers** — Compacting `L1` is safe when raw data remains addressable by handle/offset on disk or in `L2` state.
3. **Replace "Agentic Garbage Collection" with Deterministic Reference/LRU/TTL Reclamation** — Prime Agent uses a spawned LLM subagent to GC `L2` variables, which adds cost and nondeterminism. A universal no-LLM harness can achieve `L2` hygiene deterministically via explicit variable scopes, LRU/byte-budget eviction to `L3` spill files, and lifecycle-bound subagent reaping.
4. **Require Deterministic Verification Gates Before Persisting Self-Modifications** — Never let an agent mutate persistent procedural memory (`L3`) without schema validation, immutable base-prompt separation, and rollback snapshots.

---

## 3. Mercury Agent — Disambiguating the Ecosystem

Web verification reveals **three distinct entities** using the "Mercury" name in the 2025–2026 AI agent and context-management space. Conflating them is a common pitfall; below, each is verified and analyzed separately.

* **Track 3A — Inception Labs Mercury (`Mercury Coder`, `Mercury 2`, `Mercury 2.5`, `Mercury 3`, `Mercury Edit 2`):** Commercial **Diffusion Large Language Models (dLLMs)**—*not* a standalone open-source agent harness, but a foundational model family specifically architected and deployed inside external agent harnesses for ultra-fast **context compaction subagents, real-time routing, MCP tool search, and Apply-Edit/FIM**.
* **Track 3B — Cosmic Stack Mercury Agent (`cosmicstack-labs/mercury-agent` / `mercuryagent.sh`):** An actual **open-source, local-first, 24/7 soul-driven AI agent harness** with an explicit multi-layered memory, deterministic compaction, and token-budgeting architecture.
* **Track 3C — Disambiguation Note (`mercury.com` Fintech Engineering Blog):** Mercury (the banking/fintech company) has published technical engineering articles on building internal agent harnesses (e.g., for agentic security scanning) that prominently discuss **"context rot"** and **sub-agent context isolation** ([https://mercury.com](https://mercury.com)). While conceptually aligned with best practices (avoiding a single endlessly growing thread by isolating sub-tasks in fresh subagent windows), it is an internal engineering blog rather than an open-source harness or model family.

---

### Track 3A: Inception Labs Mercury (Diffusion LLMs in Agent Harnesses)

#### 3A.1 Exact Identity & Source Links
* **Developer:** **Inception Labs** (founded by Stanford/UCLA/Cornell diffusion researchers including Aditya Grover et al.).
* **Foundational Paper:** *Mercury: Ultra-Fast Language Models Based on Diffusion* — [`arXiv:2506.17298`](https://arxiv.org/abs/2506.17298) (introduces commercial-scale discrete text diffusion and `Mercury Coder` Mini/Small at >1,100 tok/s on H100s).
* **Official Product & Architecture Posts:**
  * Original Release: [https://inceptionlabs.ai/blog/introducing-mercury](https://inceptionlabs.ai/blog/introducing-mercury)
  * Reasoning dLLM (`Mercury 2`, 128K ctx, >1,000 tok/s on Blackwell): [https://inceptionlabs.ai/blog/introducing-mercury-2](https://inceptionlabs.ai/blog/introducing-mercury-2)
  * Real-Time Subagents & Context Compaction Case Studies: [https://www.inceptionlabs.ai/blog/mercury-2-and-the-rise-of-real-time-subagents](https://www.inceptionlabs.ai/blog/mercury-2-and-the-rise-of-real-time-subagents)
  * Next-Edit / Code Editing (`Mercury Edit 2`, KTO-aligned): [https://inceptionlabs.ai/blog/introducing-mercury-edit-2](https://inceptionlabs.ai/blog/introducing-mercury-edit-2)
  * Scale-Up (`Mercury 2.5` at 260K ctx; `Mercury 3` at 1M ctx, 1,068 tok/s): [https://inceptionlabs.ai/blog/diffusion-at-scale-introducing-mercury-3](https://inceptionlabs.ai/blog/diffusion-at-scale-introducing-mercury-3)
* **Independent Harness Benchmark Repository:** [`zbruceli/mercury3`](https://github.com/zbruceli/mercury3) (open-source comparative harness benchmarking Mercury 3 vs Claude Haiku, Gemini Flash-Lite, and Cerebras-hosted models across coding & multi-step tool-calling loops like BIRD SQL).

#### 3A.2 Core Context & Harness Integration Architecture

Inception Labs does **not** ship a monolithic open-source agent harness; instead, its Mercury dLLMs reshape **harness-level context management** by altering the latency/cost frontier of parallel text generation (~850–1,100+ tokens/sec via coarse-to-fine parallel iterative denoising):

```text
                ┌──────────────────────────────────────────┐
                │   PRIMARY FRONTIER AGENT (AR Model)      │
                │   Holds clean high-signal working thread │
                └──────┬─────────────┬──────────────┬──────┘
                       │             │              │
      (1) Context      │  (2) Tool   │  (3) Code    │ (4) Model
          Compaction   │   Discovery │   Apply-Edit │  Routing
                       ▼             ▼              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│             MERCURY dLLM SUBAGENT LAYER (>1,000 tok/s)                  │
│  • Compaction Subagent: Compresses long tool/chat logs → structured     │
│    state summary (Augment Code: ~150s → 27s [-82%], -90% cost)          │
│  • Dynamic MCP `find-tool`: Queries/summarizes tool schemas <1s so      │
│    unused tool definitions never pollute primary context                │
│  • Mercury Edit 2 / Coder: KTO-aligned FIM & targeted diff/apply-edit   │
│    (eliminates full-file regurgitation & lazy `# ... unchanged` bugs)   │
│  • Router (e.g., Augment Prism): Offloads fast exploratory scans        │
└─────────────────────────────────────────────────────────────────────────┘
```

1. **Decoupled High-Speed Context Compaction:**
   * In conventional harnesses, asking the primary frontier autoregressive model to summarize a bloated session causes severe interactive stalls and high bills.
   * Harnesses such as **Augment Code** decoupled compaction onto **Mercury 2 / 2.5** subagents: Mercury ingests massive raw session transcripts + tool outputs and outputs structured state summaries (decisions, touched files, unresolved errors, next steps), cutting compaction latency by **82% (~150s down to 27s)** and cost by **90%** at Claude Sonnet–equivalent compaction fidelity (~5× faster than Sonnet).
2. **Dynamic Tool Selection (`find-tool`) to Prevent Schema Context Bloat:**
   * Loading dozens of MCP server schemas statically destroys working context budgets. Harnesses deploy Mercury 2 as a sub-second tool-discovery subagent that queries/summarizes MCP server registries on demand, injecting *only* the matched tool definitions into the primary thread.
3. **Minimal Context Pollution via Apply-Edit / FIM (`Mercury Coder` & `Mercury Edit 2`):**
   * Standard chat LLMs pollute transcripts by outputting entire files or breaking apply loops with lazy placeholders (`# ... rest of file unchanged`).
   * `Mercury Coder` and `Mercury Edit 2` (aligned via KTO — Kahneman-Tversky Optimization on human edit feedback) ingest localized codebase context + recent edit history and iteratively denoise targeted edit blocks concurrently, keeping IDE harnesses (Zed, VS Code) near zero-lag without bloated edit transcripts.
4. **Native Context Scaling:**
   * Progressed rapidly from 128K (`Mercury 2`) → 260K (`Mercury 2.5`, parallel tool calls + schema-aligned JSON) → **1M tokens (`Mercury 3`)**, enabling large evidence bundles directly inside diffusion passes.

#### 3A.3 Known Bugs, Limitations & Trade-offs (Diffusion vs. Context)

1. **The Fundamental KV-Cache Conflict (Bidirectional Drift vs. Block Diffusion):**
   * Autoregressive models use causal masks, making past Key/Value tensors mathematically immutable and ideal for persistent prefix KV caching across multi-turn agent loops.
   * Pure diffusion LLMs use **bidirectional attention** across iterative denoising passes: because tokens change globally on every step, **all KV states drift**, invalidating naive KV caching and threatening $O(n^2)$ recomputation per denoising pass.
   * Commercial dLLMs mitigate this via **block diffusion** (and delayed KV caching), freezing finalized historical blocks while running bidirectional denoising inside the active block. **Trade-off:** Restores practical speed/caching, but restricts true unconstrained global editing across block boundaries.
2. **Token-Revision Artifacts & Behavioral Quirks:**
   * Independent harness evaluations (`zbruceli/mercury3`) report distinct structural output habits and occasional token-revision artifacts stemming from parallel block denoising compared to strictly left-to-right AR models.
3. **Multi-Turn Agent Latency Still Dominated by Turns & Tools:**
   * In multi-step agent loops (e.g., BIRD SQL or iterative bug-fixing), raw decoding speed (850–1,000+ tok/s) only accelerates generation phases; overall wall-clock latency remains bounded by round-trip turn counts, prefill of long prompts, and external tool execution. Furthermore, specialized hardware accelerators running open-weight AR models (e.g., Cerebras) can rival or exceed diffusion decoding speeds in raw throughput.
4. **Long-Context Tracking & Closed-Weight Dependency:**
   * Very long-context needle/tracking tasks can still challenge diffusion schedules relative to specialized AR architectures, making harness-level compaction essential. Moreover, Mercury is a proprietary hosted API—relying on it for compaction/routing *locks* a harness into external network calls and secondary-LLM dependencies.

---

### Track 3B: Cosmic Stack Mercury Agent (`cosmicstack-labs/mercury-agent`)

#### 3B.1 Exact Identity & Source Links
* **Project:** **Mercury Agent** — an open-source, terminal-native, 24/7 soul-driven autonomous AI agent harness built by **Cosmic Stack**, deployable as a standalone binary or npm package across macOS, Linux, Windows, and Android (Termux) with multi-channel gateways (CLI/TUI, web dashboard, Telegram, Discord, Slack, WhatsApp, Signal).
* **Primary Repository:** [https://github.com/cosmicstack-labs/mercury-agent](https://github.com/cosmicstack-labs/mercury-agent)
* **Official Sites & Distribution:**
  * Primary Site / Installer: [https://mercuryagent.sh](https://mercuryagent.sh) (`curl -fsSL https://mercuryagent.sh/install.sh | sh`)
  * Companion Docs / Portal: [https://mercuryagent.lol](https://mercuryagent.lol)
  * Organization: [https://cosmicstack.ai](https://cosmicstack.ai)
  * npm Package: `@cosmicstack/mercury-agent`

#### 3B.2 Core Context Architecture & Mechanisms

Mercury Agent (`cosmicstack-labs/mercury-agent`) focuses on **local-first persistence, strict cost/token governance, and predictable deterministic pruning** for always-on personal/developer daemons:

1. **Markdown "Soul" Identity Layer (`~/.mercury/soul/`):**
   * Plain-text inspectable configuration files govern persistent identity and constraints without black-box cloud prompts:
     * `soul.md` — core values, operational boundaries, safety rules.
     * `persona.md` — voice, tone, communication style.
     * `taste.md` — coding style, tooling, and structural output preferences.
     * `heartbeat.md` — autonomous background schedules and periodic checks.
2. **"Second Brain" Persistent Memory (`~/.mercury/memory/` — SQLite + FTS5):**
   * **Asynchronous Extraction (`extractMemory()`):** After non-trivial conversations, a background routine invokes a separate ~800-token LLM call to extract **0 to 3 typed memory candidates** (preferences, active goals, project structures, decisions).
   * **Deduplication & Conflict Resolution (`UserMemoryStore.remember()`):**
     * Compares new candidates against existing entries; if similarity overlap is **$\ge 74\%$**, merges evidence and boosts confidence rather than duplicating.
     * Detects semantic negations (e.g., `"likes X"` vs `"dislikes X"`) and resolves conflicts via confidence weighting and recency tie-breakers.
   * **Auto-Tiering & Hourly Consolidation:**
     * *Active tier:* Short-lived goals/projects that decay and prune when stale.
     * *Durable tier:* Long-lived identity/preferences promoted after being reinforced 3+ times.
     * An **hourly auto-consolidation pass** synthesizes profile summaries and reflection memories.
   * **Bounded Prompt Injection:** Before each response, SQLite FTS5 retrieves relevant facts within a strict **~900-character budget** to prevent memory bloat.
3. **Deterministic Context Compaction & Hygiene:**
   * **Recency-Window Tool Stubbing:** Tool execution results **older than the last 8 steps** are automatically stubbed/collapsed deterministically, preventing linear context growth across long tool loops.
   * **Per-Tool Output Hard Cap:** Every individual tool response is hard-capped at **24KB**, blocking runaway `cat`/log outputs from instantly blowing the context window.
   * **Token Saver Mode:** Opt-in mode aggressively stripping non-essential prompt boilerplate and context to keep continuous daemon loops economical on smaller/cheaper model tiers.
4. **Strict Token Budgeting & Cache Observability (`/budget`):**
   * Enforces explicit financial guardrails: **per-bot daily token caps (1M–5M tokens)** and a **fleet-wide daily cap (20M tokens)**, emitting warnings or pausing autonomous routines at **80% consumption**.
   * Live TUI status bar breaks down per-turn and daily tokens into **cached prompt tokens, new input tokens, and output tokens**, making prompt-cache hit rates directly visible to the operator.

#### 3B.3 Known Bugs, Limitations & Trade-offs

* **Sub-Agent Capability Boundary Escape (`cosmicstack-labs/mercury-agent` Issue `#74`):** A critical runtime policy-binding bug allowed restricted sub-agents (explicitly configured with narrowed permissions such as `allowedTools=['read_file']`) to still access the full global runtime tool registry—enabling child agents to call orchestration tools like `list_agents` and `stop_agent` to enumerate and halt sibling agents.
* **Provider Auth & Model-Picker Sync Edge Cases:** OAuth handshakes with OpenAI/ChatGPT-compatible provider layers have exhibited state desynchronization where authentication succeeds but model routing/picker bindings fail unless exact model IDs match.
* **Hardcoded Magic Constants:** Fixed parameters (**8-step** tool stub window, **24KB** output cap, **74%** string-overlap merge threshold, **~900-char** memory injection cap) are simple and predictable, but fail to adapt cleanly across vastly different context windows (e.g., 16K local models vs 1M frontier windows) or tasks requiring comparison of two >24KB files or outputs from 12 steps ago.
* **Hidden Secondary-LLM Dependency in Memory:** While working-transcript compaction (8-step stubbing + 24KB cap) is admirably deterministic and LLM-free, the "Second Brain" still invokes an async secondary LLM call (`extractMemory()`, ~800 tokens) after non-trivial turns plus hourly consolidation LLM jobs—introducing background API cost and extraction hallucination risks.
* **24/7 Daemon Crash-Recovery & Quota Exhaustion:** Persistent daemon supervision (systemd / LaunchAgents / Task Scheduler) can enter noisy retry loops if API credits or daily budgets exhaust mid-schedule unless backoff/circuit-breakers are strictly enforced.

---

### 3.4 Key Inspirations & Lessons from Mercury (3A & 3B)
1. **Hard Input-Edge Caps + Deterministic Age-Based Stubbing (3B):** Capping raw tool outputs at ingestion (e.g., relative to context budget rather than a hardcoded 24KB) and deterministically stubbing aged tool payloads (while keeping spill-to-disk pointers!) stops context bloat *before* compaction is ever needed.
2. **Dynamic Tool Discovery Instead of Static Schema Dumping (3A):** Inspired by Mercury's `find-tool` pattern, a **no-separate-LLM** harness can use fast deterministic lexical/BM25/tag-based tool search (e.g., SQLite FTS5 over tool descriptions) to load only matching tool schemas on demand—getting the exact context savings with zero external LLM calls and <5ms latency.
3. **Structured Apply-Edit Primitives Prevent Transcript Pollution (3A):** Providing surgical patch/diff/line-range edit tools prevents the model from regenerating entire files into the transcript.
4. **Token Budgets & Live Cache Telemetry as First-Class Context Signals (3B):** Exposing cached vs. uncached input tokens directly in the runtime makes prefix-invalidation regressions immediately observable.
5. **Enforce Capability Isolation at the Registry/Dispatch Layer, Not Just Prompt/Config (3B `#74`):** Sub-agents must receive physically filtered tool registries (and scoped context views), never a shared global registry filtered only by soft config checks.

---

## 4. Cross-System Synthesis: Designing a Universal, Non-Hardcoded, No-Separate-LLM Context Architecture

Synthesizing all three ecosystems exposes a clear convergence—and a sharp gap. Every production harness studied here still reaches for a **separate secondary LLM** somewhere in its critical path (Hermes `auxiliary_client` for summarization & search synthesis; Prime Agent `llm_batch`/GC subagent; Inception Mercury *as* the compaction subagent; Cosmic Stack `extractMemory()`). Every single one of those secondary-LLM paths introduces **context-window mismatches (`#53008`), stream hangs (`#78981`), latency spikes, nondeterministic loss, or hidden token costs**.

Combining the strongest deterministic mechanisms from all three yields a clean, **universal, budget-proportional, zero-separate-LLM** blueprint:

### 4.1 Five Foundational Design Principles

1. **Proportional Budgeting Over Magic Constants (Fixing Cosmic Stack & Hermes Rigidity):**
   * Replace hardcoded numbers (`2,200 chars`, `24KB`, `8 steps`, `20K tail`, `0.50 threshold`) with **window-proportional fractions** derived dynamically from the active model's verified `(max_context_tokens - max_output_reserve)`—and re-evaluated atomically on any model switch (preventing Hermes `#23767`, `#17013`, `#150519`).
   * Reserve explicit fractional lanes: e.g., Stable System/Memory Prefix ($\le 10\%$), Active Working Tail ($\sim 30\text{–}40\%$), Single Tool-Output Inline Cap ($\le 3\text{–}5\%$, spill excess to `L2`/`L3`), and Trigger Watermarks scaled to usable headroom.

2. **Three-Tier Non-Destructive Storage (`L1` Attention / `L2` Addressed Handles / `L3` Append-Only SQLite+FTS5 Log) (Prime Agent + Hermes):**
   * **Never destroy raw data to fit `L1`.** Every large tool output, file read, or evicted turn is stored as an immutable artifact in `L2`/`L3` (disk/SQLite FTS5) with a deterministic short handle (`artifact://step_14_stdout [48.2KB, 1,140 lines, exit=0, head/tail preview]`).
   * When `L1` nears its proportional watermark, perform **deterministic staged reduction** (zero separate LLM!):
     1. *Stage 1 (Tool Spill & Stub):* Replace aged inline tool outputs (outside the protected tail) with deterministic structural stubs containing metadata + head/tail lines + exact `L3` artifact pointer (combining Hermes `_prune_old_tool_results` + Cosmic Stack stubbing + Prime Agent `L2` handles).
     2. *Stage 2 (Atomic Turn Folding):* Evict oldest middle **atomic turn groups** (grouping `assistant(tool_call)` + all matching `tool_result`s inseparably so Hermes `#647` is impossible!) into a deterministic structural index entry (turn ID, tool names, touched file paths, exit statuses, artifact handles, and first/last lines) while leaving full text searchable via local BM25/FTS5.
     3. *Stage 3 (Self-Authored Checkpoint — Same Primary Model Only, Optional):* If semantic synthesis is ever desired, let the **primary model itself** emit a structured checkpoint via a native tool call using its already-cached KV prefix—zero auxiliary model mismatch, zero extra model routing.

3. **Prefix Immutability for Universal Prompt Caching (Hermes Frozen Snapshot + Cosmic Stack Telemetry):**
   * Keep the top prefix (base instructions + workspace rules + frozen persistent memory snapshot + minimal core tool schemas) **byte-identical** for the entire session.
   * Append mid-session memory updates, newly disclosed skills, and dynamically loaded tool schemas **strictly at the active tail** (or via tool results), and track `cached_tokens / total_input_tokens` continuously as a first-class health metric.

4. **Progressive Disclosure Across Both Skills and Tool Schemas (Hermes + Mercury `find-tool` without an LLM):**
   * Combine Hermes's 3-level `SKILL.md` disclosure with a **deterministic FTS5/BM25 tool-search tool** (replacing Mercury's LLM-powered `find-tool`): keep only core meta-tools + a compact Level-1 catalog in the base prompt, loading full tool/MCP schemas and skill bodies on demand into the tail.

5. **Physically Isolated, Depth-Bounded Subagents with Deterministic Reclamation (Hermes + Prime Agent + Cosmic Stack `#74` Fix):**
   * Spawn subagents with **physically filtered tool registries** (immutable capability subset, preventing `#74`), bounded recursion depth (`max_depth`), isolated working transcripts (`L1`), and **deterministic scope/TTL/LRU cleanup** of spilled `L2` artifacts—eliminating Prime Agent's LLM garbage collector while retaining clean working-thread isolation.

---

## 5. Verified Sources & References

### Hermes Agent (Nous Research)
* Repository: [https://github.com/NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent)
* Context Compressor Implementation: [https://github.com/NousResearch/hermes-agent/blob/main/agent/context_compressor.py](https://github.com/NousResearch/hermes-agent/blob/main/agent/context_compressor.py)
* Skills Documentation: [https://github.com/NousResearch/hermes-agent/blob/main/website/docs/guides/work-with-skills.md](https://github.com/NousResearch/hermes-agent/blob/main/website/docs/guides/work-with-skills.md)
* Official Docs Portal: [https://hermes-agent.nousresearch.com](https://hermes-agent.nousresearch.com)
* Honcho Memory Provider (Plastic Labs): [https://honcho.dev](https://honcho.dev)
* LLMSlim Context Engine Plugin: [https://llmslim.app](https://llmslim.app)
* Referenced GitHub Issues (`NousResearch/hermes-agent`): `#647`, `#3694`, `#17013`, `#17251`, `#20849`, `#23767`, `#32156`, `#53008`, `#78981`, `#118333`, `#150519`

### Prime Agent & Recursive Language Models (Prime Intellect / MIT CSAIL)
* Prime Agent Repository: [https://github.com/PrimeIntellect-ai/prime-agent](https://github.com/PrimeIntellect-ai/prime-agent)
* Nano-RLM Training Harness: [https://github.com/PrimeIntellect-ai/nano-rlm](https://github.com/PrimeIntellect-ai/nano-rlm)
* Verifiers Library (`RLMEnv` & v1): [https://github.com/PrimeIntellect-ai/verifiers](https://github.com/PrimeIntellect-ai/verifiers)
* Prime-RL Training Framework: [https://github.com/PrimeIntellect-ai/prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)
* Paper — *Recursive Language Models* (Zhang, Kraska, Khattab, MIT CSAIL): [https://arxiv.org/abs/2512.24601](https://arxiv.org/abs/2512.24601)
* Paper — *Prime Agent: A Self-Improving RLM Harness* (Karten, Zhang et al., Prime Intellect/MIT/Princeton): [https://arxiv.org/abs/2608.23552](https://arxiv.org/abs/2608.23552)
* Blog — Recursive Language Models: [https://www.primeintellect.ai/blog/rlm](https://www.primeintellect.ai/blog/rlm)
* Blog — Prime Agent: [https://www.primeintellect.ai/blog/prime-agent](https://www.primeintellect.ai/blog/prime-agent)
* Blog — Verifiers v1: [https://www.primeintellect.ai/blog/verifiers-v1](https://www.primeintellect.ai/blog/verifiers-v1)
* Referenced GitHub Issues (`PrimeIntellect-ai/verifiers`): `#2924`, `#2937`, `#3038`, `#3039`

### Mercury Ecosystem (Disambiguated)
* **Inception Labs — Foundational Paper:** *Mercury: Ultra-Fast Language Models Based on Diffusion* — [https://arxiv.org/abs/2506.17298](https://arxiv.org/abs/2506.17298)
* **Inception Labs — Original Release:** [https://inceptionlabs.ai/blog/introducing-mercury](https://inceptionlabs.ai/blog/introducing-mercury)
* **Inception Labs — Mercury 2:** [https://inceptionlabs.ai/blog/introducing-mercury-2](https://inceptionlabs.ai/blog/introducing-mercury-2)
* **Inception Labs — Real-Time Subagents & Context Compaction:** [https://www.inceptionlabs.ai/blog/mercury-2-and-the-rise-of-real-time-subagents](https://www.inceptionlabs.ai/blog/mercury-2-and-the-rise-of-real-time-subagents)
* **Inception Labs — Mercury Edit 2:** [https://inceptionlabs.ai/blog/introducing-mercury-edit-2](https://inceptionlabs.ai/blog/introducing-mercury-edit-2)
* **Inception Labs — Mercury 3 (1M Context):** [https://inceptionlabs.ai/blog/diffusion-at-scale-introducing-mercury-3](https://inceptionlabs.ai/blog/diffusion-at-scale-introducing-mercury-3)
* **Independent Mercury 3 Harness Benchmarks:** [https://github.com/zbruceli/mercury3](https://github.com/zbruceli/mercury3)
* **Cosmic Stack Mercury Agent Repository:** [https://github.com/cosmicstack-labs/mercury-agent](https://github.com/cosmicstack-labs/mercury-agent) (including Issue `#74`)
* **Cosmic Stack Mercury Agent Sites:** [https://mercuryagent.sh](https://mercuryagent.sh), [https://mercuryagent.lol](https://mercuryagent.lol), [https://cosmicstack.ai](https://cosmicstack.ai)
* **Mercury Fintech Engineering Blog (Disambiguation):** [https://mercury.com](https://mercury.com)
