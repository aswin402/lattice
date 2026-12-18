# Ecosystem Research Dossier: AI Agent Context Management, Harnesses & Seminal Engineering Literature (2024–2026)

> **Scope:** Comprehensive technical synthesis of seminal engineering essays, empirical studies, open-source agent harnesses, AI IDE architectures, and dedicated memory layers (2024–2026). Special focus on separating **deterministic / algorithmic (zero-LLM)** techniques from **LLM-dependent** mechanisms, KV-cache economics, and bidirectional failure modes (context too high vs. context too low).

---

## Executive Synthesis: The 2024–2026 Paradigm Shift

Between 2024 and 2026, production AI agent engineering underwent a decisive shift from **prompt engineering** (optimizing phrasing for single-turn inference) to **context engineering** — treating the LLM context window as finite, precious working memory (**RAM** in Andrej Karpathy's LLM-as-OS framing) whose token-by-token composition must be actively curated on every step of an agent loop.

Five cross-cutting findings anchor the entire 2024–2026 ecosystem:

1. **Long Context Windows Do Not Scale Uniformly ("Context Rot"):** Empirical work by Chroma Research (18 frontier models, ~195k calls), Databricks (32k degradation cliff on Llama 3.1 405B), and Microsoft/Salesforce (39% average multi-turn degradation) proved that accuracy degrades non-linearly far below nominal 128k–1M token limits. Signal-to-noise ratio — not maximum window size — governs agent reliability.
2. **Input-to-Output Asymmetry Makes KV-Cache Economics Dominant:** Production agents exhibit ~100:1 input-to-output token ratios over ~50-step loops (Manus). With cached input tokens priced ~10x lower than uncached tokens (e.g., $0.30/M vs. $3.00/M on Claude Sonnet), naive history mutation (prefix timestamps, dynamic tool removal, sliding-window prefix edits) silently destroys prefix caches and multiplies cost and Time-to-First-Token (TTFT).
3. **"The Complexity Trap" — Deterministic Techniques Rival or Beat LLM Summarization:** JetBrains Research / TUM (NeurIPS DL4Code 2025, arXiv:2508.21433) demonstrated that raw environment observations constitute **~84%** of coding-agent tokens, and simple deterministic **observation masking** cuts costs in half while matching or outperforming LLM summarization on SWE-bench Verified. Worse, LLM summarization triggers a **trajectory-elongation effect** (+13% to +15% longer runs) by smoothing over failure signals.
4. **The Filesystem Has Emerged as Universal External Memory:** Manus, Anthropic (Claude Code), Cursor (Dynamic Context Discovery), LangChain DeepAgents, and Letta (Context Repositories / MemFS) all converged on writing bulky tool outputs, terminal streams, MCP schemas, and long-horizon notes to the filesystem and retrieving slices on demand via standard primitives (`grep`, `glob`, `head`/`tail`, Git). Even on conversational memory benchmarks (LoCoMo), plain files + `grep` scored ~74.0%, rivaling specialized memory databases.
5. **Structure Prevents Drift; Unstructured Compression Fails on Artifact Trails:** When LLM compaction *is* required, Factory.ai's probe-based evaluation across 36,000+ production messages proved that **anchored iterative structured summarization** (3.70/5) beats both regenerative summaries (3.44/5) and opaque 99.3% compression endpoints (3.35/5), and that optimizing **total tokens per task** beats maximizing single-turn compression ratio.

---

## Part I: Seminal Engineering Articles, Taxonomies & Empirical Studies

### 1.1 Manus: *"Context Engineering for AI Agents: Lessons from Building Manus"*
* **Author / Date:** Yichao "Peak" Ji (Manus), July 2025
* **Source:** https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
* **Core Thesis:** Don't fine-tune models into fixed pillars; build a context-engineering harness that acts as a "boat rising with the tide" of frontier model releases ("Stochastic Gradient Descent" on context architecture).

**Six Concrete Production Lessons:**
1. **Design Around the KV-Cache (Single Most Important Metric):**
   * Manus averages **~50 tool calls per task** with a **~100:1 input-to-output token ratio**.
   * Cached vs. uncached pricing diverges by **10x** (e.g., **$0.30/M vs. $3.00/M** on Claude Sonnet), making KV-cache hit rate the dominant lever for both cost and TTFT.
   * **Strict rules:** (a) Never put dynamic values like second-precision timestamps at the beginning of the system prompt; (b) Keep history **strictly append-only**; (c) Enforce **deterministic JSON serialization** (stable key ordering — non-deterministic dict/map serialization silently invalidates prefix caches); (d) Place explicit cache breakpoints cleanly across multi-worker / vLLM / SGLang serving boundaries.
2. **Mask, Don't Remove (Logit Masking / State Machine Over Tool Definitions):**
   * Dynamically adding or removing tools mid-session mutates early prompt tokens (where tool definitions live), destroying the KV-cache and confusing the model when prior tool calls reference now-absent schemas.
   * **Solution:** Keep the full static tool schema fixed in the prefix, use consistent action prefixes (e.g., `browser_*`, `shell_*`, `file_*`), and enforce a **response-prefill / logit-masking state machine** across decoding modes (`auto`, `required`, `specified`) to disable disallowed tools at decoding time with zero cache invalidation.
3. **Use the Filesystem as the Ultimate External Context (Restorable Compression):**
   * Rather than lossy irreversible compression, Manus prioritizes **restorable compression**: drop raw web page HTML from context while retaining the URL, or drop full file contents while retaining the filesystem path. Because the sandbox filesystem persists all raw artifacts, the model can always re-read anything evicted.
4. **Manipulate Attention Through Recitation (`todo.md`):**
   * Over 50+ steps, global objectives suffer from "lost-in-the-middle" drift. Manus has the agent continuously create and rewrite a `todo.md` checklist, pushing current goals and progress back into the **most recent tail of the attention window** purely through natural language.
5. **Keep the Wrong Stuff In:**
   * Sanitizing failed tool calls, stack traces, or invalid edits from context is an anti-pattern. Leaving raw failure traces in history forces the model to update its implicit beliefs away from broken paths, sharply reducing repeat mistakes.
6. **Don't Get Few-Shotted (Controlled Serialization Diversity):**
   * In-context learning is a double-edged sword: if 20 previous turns follow an identical rigid template (e.g., reviewing 20 files/resumes in a row), the model falls into mechanical imitation drift or hallucinated repetition. Manus injects controlled variation into action/observation serialization templates to break rhythmic loops.

---

### 1.2 Anthropic: *"Effective Context Engineering for AI Agents"*
* **Author / Date:** Anthropic Engineering Team, September 2025
* **Source:** https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
* **Core Thesis:** Treat context as a **finite attention budget** subject to diminishing marginal returns and **context rot**. The engineering objective is to find the **smallest possible set of high-signal tokens** that maximize the likelihood of the desired next step.

**Key Architectural Pillars:**
* **System Prompts at the "Right Altitude":** Avoid two failure extremes — brittle hardcoded `if-else` procedural micromanagement (too low/prescriptive) and vague platitudes lacking concrete heuristics (too high/vague). Aim for concise, structured guidance (XML/Markdown sections) with canonical few-shot exemplars rather than exhaustive edge-case lists.
* **Curated, Non-Overlapping Toolsets:** Treat tools as part of the prompt ("prompt-engineering your tools"). Avoid bloated overlapping tool registries; each tool should be self-contained, token-efficient in its return format, and unambiguous.
* **Hybrid Upfront + Just-in-Time (JIT) Retrieval:** Exemplified by Claude Code — load lightweight static human-curated project rules upfront (`CLAUDE.md`), while maintaining lightweight pointers (paths, queries, links) and retrieving heavy content dynamically at runtime via `glob`, `grep`, `head`/`tail`, and scoped reads rather than fragile pre-indexed snapshots.
* **Three Long-Horizon Strategies:**
  1. **Compaction:** When approaching window limits, summarize history into architectural decisions, unresolved bugs, and active implementation details while discarding redundant logs. **Tool-result clearing** (pruning raw outputs of deep historical tool calls once processed) is highlighted as the safest, lightest-weight form of compaction.
  2. **Structured Note-Taking (Agentic Memory):** Agents persist structured external files (`NOTES.md`, `TODO.md`, progress logs) outside the context window so critical state survives across resets or multi-hour runs.
  3. **Sub-Agent Architectures (Context Firewalls):** Specialized sub-agents explore deep codebases or search results inside clean, isolated context windows and return distilled summaries (~1–2k tokens) to the lead orchestrator, quarantining tens of thousands of search tokens.

---

### 1.3 Drew Breunig: *"How Contexts Fail"* & *"How to Fix Your Context"*
* **Author / Date:** Drew Breunig, June 22 & June 26, 2025
* **Sources:**
  * https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html
  * https://www.dbreunig.com/2025/06/26/how-to-fix-your-context.html

**Part 1 — Taxonomy of Four Long-Context Failure Modes (Backed by Empirical Evidence):**
| Failure Mode | Mechanism | Empirical Anchor Cited |
| :--- | :--- | :--- |
| **Context Poisoning** | An early hallucination or error enters persistent context/goal state and is repeatedly cited as ground truth. | Google DeepMind Gemini 2.5 Pro playing *Pokémon Red*: hallucinated game state entered the goals/notes summary and caused the agent to pursue impossible objectives indefinitely. |
| **Context Distraction** | Accumulated context volume overwhelms pre-trained reasoning; the model mimics repetitive history instead of synthesizing novel plans. | Databricks long-context evaluation: correctness drops sharply around **32k tokens** for Llama 3.1 405B (and earlier for smaller models); Gemini Pokémon agent looping on past actions past ~100k tokens. |
| **Context Confusion** | Superfluous data or excessive tool definitions compel the model to attend to irrelevant options, degrading tool choice and output quality. | Tool-calling / MCP overload studies: exposing dozens/hundreds of tool schemas causes wrong-tool invocation and degraded adherence. |
| **Context Clash** | Conflicting instructions, stale intermediate assumptions, or contradictory tool outputs coexist in the same window, stalling or derailing reasoning. | Microsoft & Salesforce *"LLMs Get Lost in Multi-Turn Conversation"*: sharding benchmark prompts across turns caused a **39% average performance drop** (OpenAI o3 plunged from **98.1 → 64.1**) because early wrong assumptions polluted subsequent turns. |

**Part 2 — Six Tactical Remedies:**
1. **RAG:** Inject only high-relevance chunks instead of corpus stuffing.
2. **Tool Loadout:** Dynamically select a minimal active tool subset (e.g., via embedding retrieval over tool descriptions) rather than dumping an entire MCP server catalog.
3. **Context Quarantine:** Isolate noisy subtasks in dedicated sub-agent threads.
4. **Context Pruning:** Deterministic removal of outdated/irrelevant turns or tool outputs (e.g., Provence / observation elision).
5. **Context Summarization:** Compress accrued histories at clear boundaries.
6. **Context Offloading:** Move scratchpads, plans, and bulky artifacts to external tools/files (`plan.md`, scratchpad tools).

---

### 1.4 Cognition (Devin): *"Don't Build Multi-Agents"* (and Nuanced Follow-Up)
* **Author / Date:** Walden Yan (Cognition AI), June 2025 (+ follow-up *"Multi-Agents: What's Actually Working"*)
* **Sources:**
  * https://cognition.ai/blog/dont-build-multi-agents
  * https://cognition.ai/blog/ (follow-up analysis on multi-agent read vs. write patterns)
* **Core Thesis:** Multi-agent "parallel-writer swarms" (popularized by early Swarm/AutoGen patterns) are fragile in production because splitting context across independent writers causes compounding misalignment and integration collapse.

**Two Fundamental Principles of Context Engineering:**
1. **Principle 1 — Share Context (Full Traces, Not Just Final Messages):** Passing only compressed instructions or final messages across agent boundaries creates a "telephone game" where subtle constraints, rejected dead ends, and intermediate discoveries vanish. Reliable systems share full execution traces across decision steps.
2. **Principle 2 — Actions Carry Implicit Decisions:** Every concrete write action (naming conventions, error-handling style, schema layout, UI styling) embeds dozens of unstated local assumptions. When two agents mutate shared artifacts concurrently without seeing each other's intermediate traces, their implicit decisions clash irreconcilably.

**Nuanced Production Architecture (Follow-Up):**
* **Parallel Readers = Good:** Read-only sub-agents (e.g., searching codebases, inspecting logs, gathering docs — like Cognition's own SWE-grep Fast Context subagent) cleanly quarantine exploration noise without making conflicting state mutations.
* **Single-Threaded Writers = Mandatory:** State-mutating writes should be serialized through a single cohesive context (or strict file/module isolation with explicit contracts) and paired with a dedicated **compression model** when single-thread context approaches window limits.

---

### 1.5 Factory.ai: *"Evaluating Context Compression for AI Agents"*
* **Author / Date:** Factory.ai Engineering, December 2025
* **Source:** https://factory.ai/news/evaluating-compression
* **Dataset & Methodology:** Evaluated compression on **36,000+ real production software-engineering messages** using a **probe-based functional evaluation** (rather than lexical metrics like ROUGE or embedding cosine similarity). After compressing real sessions, agents were probed across four functional categories:
  * **Recall** (exact error strings, constants, factual parameters)
  * **Artifact Trail** (exact files read, created, modified, and what changed in each)
  * **Continuation** (accurate next steps without redoing completed work)
  * **Decision** (preserving architectural rationale and why rejected options failed)

**Anchored Iterative Summarization vs. Alternatives:**
| Compression Strategy | Mechanism | Compression Ratio | Overall Quality (5-pt scale) | Key Trade-off |
| :--- | :--- | :---: | :---: | :--- |
| **Factory (Anchored Iterative)** | Maintains a rigid structured state document (*Session Intent, File Modifications, Decisions Made, Next Steps*). Only the **newly evicted message span** is summarized and merged into the persistent anchor. | ~98.6% | **3.70** | Highest continuity & artifact accuracy; avoids O(n²) re-summarization cost and progressive detail drift. |
| **Anthropic (Regenerative Structured)** | Re-summarizes history into a structured summary when hitting window bounds. | ~98.7% | **3.44** | Strong structure, but full regeneration risks dropping subtle earlier details on repeated compactions. |
| **OpenAI (Opaque `/compact` Endpoint)** | Server-side encrypted/opaque token compression. | **99.3%** | **3.35** | Highest raw compression, but non-inspectable and sacrifices exact technical identifiers needed for coding. |

**Key Lessons:**
1. **Structure acts as a checklist:** Explicit mandatory headings prevent the summarizer from silently omitting file paths or rejected approaches.
2. **Artifact Trail is universally the weakest dimension:** Even the best prose summarizers degrade on exact file-modification tracking — proving that file/artifact trails should be tracked **deterministically by the harness**, not left solely to LLM prose.
3. **Optimize "Tokens per Task," not Compression Ratio:** Saving 0.7% more tokens via aggressive opaque compression backfires when the agent forgets a file path and burns 50,000 tokens re-exploring and re-debugging.

---

### 1.6 LangChain / Lance Martin: *"Context Engineering for Agents"* & DeepAgents
* **Author / Date:** Lance Martin & LangChain Team, June–July 2025
* **Sources:**
  * https://blog.langchain.com/context-engineering-for-agents/
  * https://rlancemartin.github.io/2025/06/23/context_engineering/
  * https://github.com/langchain-ai/deepagents

**The Four-Quadrant Taxonomy (Write, Select, Compress, Isolate):**
1. **Write (Offload Outside Context):** Save scratchpads, plans, and oversized tool payloads to external state objects or a virtual filesystem; keep only lightweight pointers/previews in active messages.
2. **Select (Retrieve Into Context):** Pull relevant facts, episodic/procedural memories, tool definitions, and progressive-disclosure skills (`AGENTS.md`, skills catalog) only when needed.
3. **Compress (Shrink In-Context Tokens):** Middleware-driven summarization, dual-form tool outputs (full payload on disk, compact view in history), and stale tool-output pruning/trimming.
4. **Isolate (Partition Contexts):** Separate heavy execution into LangGraph state fields, code-execution sandboxes (keeping raw blobs/media in runtime variables, not tokens), and quarantined sub-agents returning distilled outputs.

**Operationalization in `DeepAgents` (`langchain-ai/deepagents`):**
* Batteries-included open-source harness built on LangGraph implementing all four pillars by default: built-in virtual filesystem for automatic offloading of large tool results/arguments, pluggable summarization middleware triggered at model-specific token thresholds, sub-agent delegation, progressive skill loading, human-in-the-loop interrupts, and automatic provider prompt caching for static prefixes.

---

### 1.7 Chroma Research: *"Context Rot: How Increasing Input Tokens Impacts LLM Performance"*
* **Authors / Date:** Kelly Hong, Anton Troynikov, Jeff Huber (Chroma), July 2025
* **Source:** https://research.trychroma.com/context-rot
* **Scale:** **18 leading LLMs** across OpenAI (GPT-4o/4.1/o-series), Anthropic (Claude 3.5/3.7/4), Google (Gemini 2.0/2.5), and Alibaba (Qwen) over **~195,000 LLM calls**.

**Four Core Empirical Experiments & Findings:**
1. **Universal Non-Linear Degradation:** *Every single tested model* degraded as input token length increased — well before approaching hard context limits. Models do not attend uniformly across token positions.
2. **Semantic NIAH & Distractor Amplification:** Classic lexical Needle-in-a-Haystack (NIAH) tests mask real-world failure. When lexical overlap between query and needle is low (requiring semantic inference) or when **even a single topically related distractor** is introduced, accuracy drops immediately and compounds sharply with context length.
3. **Structure Paradox (Coherent vs. Shuffled Haystacks):** Paradoxically, **logically coherent, naturally structured haystacks often hurt retrieval more than randomly shuffled text** when confounding distractors are present, because narrative coherence draws attention across distractor passages.
4. **Repeated Words & LongMemEval Reality Check:**
   * Even on a trivial **Repeated Words** replication task, scaling token length caused unexpected breakdowns, hallucinations, and outright refusals across frontier models.
   * On **LongMemEval**, models given full bloated conversation history (~113k tokens) performed dramatically worse than the exact same models given focused retrieved context (~300 tokens) — definitively debunking the *"long context kills RAG"* thesis.

---

### 1.8 Sourcegraph Amp: Compaction → Handoff → Automated Handoffs, Threads & Oracle
* **Authors / Date:** Quinn Slack, Thorsten Ball & Amp Team, 2025–2026
* **Sources:**
  * https://ampcode.com/context-management
  * https://ampcode.com/handoff
  * https://ampcode.com/news/handoff
  * https://ampcode.com/how-to-build-an-agent

**Architectural Evolution & Core Lessons:**
* **Why Amp Killed Manual `/compact` for `/handoff` (Late 2025):** Traditional `/compact` encourages endless, meandering threads where lossy summaries stack atop older lossy summaries ("summary of a summary"), silently eroding original user intent. Amp replaced `/compact` with **`/handoff [goal]`**, which extracts only the goal-relevant context and exact file references from the current thread into an editable draft prompt to spin up a **brand-new, clean thread**.
* **Cloud-Synced Threads:** Every session is a shareable, addressable thread (`ampcode.com/threads/...`) across CLI, web, and desktop, shifting the workflow unit from "one infinite chat" to "short, goal-scoped linked threads."
* **Specialized Read-Only Subagents as Context Firewalls:**
  * **Oracle:** Deep-reasoning subagent (initially OpenAI `o3`, later `GPT-5`) invoked for hard debugging, architecture reviews, and complex planning. Crucially, the Oracle **cannot mutate local files directly**, keeping heavy reasoning chains isolated from execution history.
  * **Librarian:** External repository research subagent that clones and searches remote GitHub/private repositories in isolation to answer dependency/framework questions without flooding the main thread.
* **2026 Evolution ("Amp, Rebuilt"):** Recognizing that manually babysitting context meters and triggering handoffs still creates developer cognitive load, Amp introduced **automated background compaction/handoffs** (~90% capacity threshold) that preserve intent, active plans, modified files, and error states automatically while retaining subagent isolation (Orbs/cloud runners) — aiming to make context management invisible plumbing.

---

### 1.9 JetBrains Research / TUM: *"The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management"*
* **Authors / Date:** Tobias Lindenbauer, Ivan Slinko, Leonid Felder, Egor Bogomolov, Yaroslav Zharov (JetBrains Research / TUM), August 2025 (NeurIPS DL4Code Workshop 2025)
* **Source:** https://arxiv.org/abs/2508.21433
* **Significance:** Arguably the single most important empirical paper challenging LLM-heavy context compression in coding agents.

**Key Findings on SWE-bench Verified:**
* **84% Observation Dominance:** In multi-step SWE trajectories, raw environment observations (file reads, compiler logs, pytest outputs) account for **~84%** of all accumulated tokens; agent thoughts and actions are small by comparison.
* **Simple Observation Masking (`M = 10`) Halves Costs Without Losing Accuracy:** Keeping the last $M = 10$ turns' observations verbatim and replacing older observations with a short deterministic placeholder (while preserving all prior agent reasoning and action calls!) **cut total inference costs by ~50%** relative to unmanaged agents while matching — and on several model configurations (e.g., Qwen3-Coder 480B) **slightly exceeding** — both raw baselines and LLM summarization (`N = 21` trigger window).
* **Discovery of the "Trajectory-Elongation Effect":** LLM summarization subtly **smooths over raw failure signals** (error tracebacks, failed test outputs), producing an overly optimistic narrative summary that tricks the agent into persisting down dead-end debugging paths. On Qwen3-Coder 480B, LLM summarization increased mean trajectory length by **+15% vs. Raw Agent** and **+13% vs. Observation Masking**, erasing much of its per-turn token savings.
* **Optimal Hybrid Recipe:** Combining deterministic observation masking *first* with periodic LLM summarization *only when truly needed* reduced costs by an **additional 7%–11%** over either standalone approach (~**60% total reduction** vs. unmanaged baseline).

---

## Part II: Influential Open-Source Agent Harnesses & Context Systems

### 2.1 Aider: Deterministic Graph-Algorithmic Repo Map
* **Project / Sources:**
  * https://aider.chat/2023/10/22/repomap.html
  * https://aider.chat/docs/repomap.html
  * https://github.com/Aider-AI/aider (`aider/repomap.py`)
* **LLM Cost for Context Selection:** **Zero (100% deterministic graph + AST algorithm).**

**Exact Pipeline Architecture:**
1. **AST Extraction via Tree-sitter (`tags.scm`):** Parses source files across 100+ languages using Tree-sitter and language-specific `tags.scm` queries to extract **symbol definitions** (classes, functions, methods, signatures) and **cross-file references** (call sites, usages).
2. **Incremental Persistence (`diskcache`):** Caches extracted AST tags in a local SQLite-backed `diskcache` (`.aider.tags.cache.v*`), keyed by file `mtime` so unchanged files are never re-parsed (millisecond incremental refreshes).
3. **Dependency Graph + Personalized PageRank (`NetworkX`):**
   * Constructs a directed graph where **nodes = files** and **edges = cross-file symbol references**.
   * Runs **Personalized PageRank** with a personalization vector biased toward files currently in the chat or actively edited.
   * **Heuristic Edge Weighting:** Explicitly mentioned identifiers/files and active chat-neighborhood symbols receive strong boosts (e.g., **10× multiplier**), while isolated definitions without references receive a small floor weight (**0.1×** self-loop) to preserve mathematical convergence without drowning central architectural hubs.
4. **Exact Token-Budget Packing via Binary Search:**
   * Given a strict target budget (`--map-tokens`, defaulting to **~1,000 tokens**), Aider performs a **binary search** over the ranked prefix of symbol definitions to emit the maximal-density structural skeleton (signatures + key elided headers) that fits precisely within the token budget.

* **Strengths:** Zero LLM latency/cost, deterministic, high structural awareness of large repos in ~1k tokens, cache-friendly when map refresh is gated.
* **Limitations:** Purely syntactic/structural (cannot answer purely semantic queries like "where is retry backoff configured?" if symbols don't match), and dynamic map re-ranking mid-conversation can shift prompt prefixes unless refresh frequency is throttled (`--map-refresh`).

---

### 2.2 OpenHands (formerly OpenDevin): Pluggable `Condenser` Architecture
* **Project / Sources:**
  * https://openhands.dev/blog/openhands-context-condensation-for-more-efficient-ai-agents
  * https://github.com/All-Hands-AI/OpenHands
* **Core Innovation:** First-class, composable, pluggable `Condenser` abstraction separating **event-stream storage** (complete immutable log) from the **condensed view** presented to the LLM on each turn.

**Complete Condenser Catalog:**
| Condenser Class | Category | Mechanism |
| :--- | :--- | :--- |
| `NoOpCondenser` | Deterministic | Pass-through baseline; zero compression (for short runs / debugging). |
| `RecentEventsCondenser` | Deterministic | Hard sliding window keeping only the last $K$ events. |
| `AmortizedForgettingCondenser` | Deterministic | Keeps initial head events (system/goal) + recent tail window, gradually forgetting middle chunks amortized across turns with zero LLM overhead. |
| `ObservationMaskingCondenser` | Deterministic | Replaces historical bulky tool/command `Observation` payloads with compact placeholders while preserving actions and reasoning structure. |
| `BrowserOutputCondenser` | Deterministic | Domain-specialized masking keeping only the most recent $N$ browser observations (DOM dumps, accessibility trees, screenshots) verbatim and eliding older ones. |
| `LLMSummarizingCondenser` | LLM-Dependent | **Production default.** Preserves head (initial prompt/specs) + recent tail; summarizes middle spans once event/token threshold is exceeded. |
| `StructuredSummaryCondenser` | LLM-Dependent | Compresses history into explicit structured slots (goals, technical specs, completed milestones, active files, failing tests) rather than free prose. |
| `LLMAttentionCondenser` | LLM-Dependent | Prompts an LLM to score/select the top-$K$ most relevant historical events verbatim instead of rewriting them into prose. |
| `CondenserPipeline` / `PipelineCondenser` | Composable | Chains multiple condensers sequentially (e.g., `BrowserOutputCondenser` → `ObservationMaskingCondenser` → `LLMSummarizingCondenser`). |

* **Empirical Benchmark Impact (SWE-bench Verified):** Converts per-turn API cost scaling from **quadratic to linear**; cuts per-turn API costs by **>2×** once active while slightly improving solve rate (**54% condensed vs. 53% uncompressed**).

---

### 2.3 Letta (formerly MemGPT): OS Virtual Context, Sleep-Time Compute & Context Repositories
* **Project / Sources:**
  * MemGPT Paper (UC Berkeley, 2023): https://arxiv.org/abs/2310.08560
  * Sleep-Time Compute: https://www.letta.com/blog/sleep-time-compute
  * Context Repositories (MemFS): https://www.letta.com/blog/context-repositories
  * Benchmarking AI Agent Memory: https://www.letta.com/blog/benchmarking-ai-agent-memory
  * Repo: https://github.com/letta-ai/letta

**Evolution Across Three Eras:**
1. **Era 1 — OS-Inspired Virtual Context Management (MemGPT):**
   * **Three-Tier Memory Hierarchy:**
     * **Core Memory (RAM):** Structured, persistent XML **Memory Blocks** (e.g., `<persona>`, `<human>`, custom blocks with char limits & metadata) compiled into the system prompt on every turn. The agent self-edits these via tool calls (`core_memory_replace`, `core_memory_append`).
     * **Recall Memory (FIFO Buffer):** Recent message queue; overflows are evicted/summarized to external search.
     * **Archival Memory (Disk):** External vector/relational store queried explicitly by the agent via paging tools (`archival_memory_insert`, `archival_memory_search`).
   * **Context Compilation:** Dynamically compiles system instructions + live memory blocks + recent recall window + tool definitions before every LLM call.
2. **Era 2 — Sleep-Time Compute (2025):**
   * Decouples latency-sensitive user interaction (**primary agent**) from asynchronous background memory consolidation (**sleep-time agent**). During idle periods, the sleep-time agent reviews interaction traces, synthesizes patterns, and rewrites Core Memory blocks ahead of test time — achieving a Pareto improvement in test-time accuracy and latency.
3. **Era 3 — Context Repositories / MemFS (2025–2026, Letta Code):**
   * Projects agent memory directly onto a **Git-backed local/server filesystem**. Every memory update creates an automated Git commit with a descriptive message.
   * Enables standard CLI primitives (`bash`, `grep`, progressive-disclosure directory trees) and lets parallel subagents work on **isolated Git branches** and reconcile conflicting memory updates via Git merges.
   * **Benchmarking Wake-Up Call:** Letta's *"Is a Filesystem All You Need?"* experiment demonstrated that dumping conversation logs to plain files and giving an agent simple search/`grep` tools achieved **~74.0% on LoCoMo**, proving that agentic search over simple files is a remarkably strong baseline against complex specialized memory DBs.

---

### 2.4 Cline & Roo Code: IDE Context Engineering, AST Tooling, Shadow Git & Real-World Bugs
* **Projects / Sources:**
  * https://github.com/cline/cline (`src/core/context/context-management/ContextManager.ts`)
  * https://github.com/RooCodeInc/Roo-Code
  * https://docs.roocode.com/features/intelligent-context-condensing

**Core Context Mechanisms:**
* **Tree-sitter WASM AST Exploration (`list_code_definition_names`):** Exposes a lightweight directory-level AST summary tool (classes, functions, interfaces, line numbers via WASM Tree-sitter grammars) so the agent inspects architecture before reading full files.
* **Explicit Context Mentions:** User/agent shortcuts (`@file`, `@folder`, `@problems` for VS Code diagnostics, `@git` for diffs/commits, `@terminal`, `@url`) inject targeted live workspace state.
* **`ContextManager` & Deterministic Deduplication (`optimizeContext`):**
  * Tracks every file read/edited via `fileContextTracker` and maintains a `contextHistoryUpdates` overlay map (mutating views rather than corrupting canonical logs).
  * **Duplicate File Read Elimination:** Automatically detects repeated `read_file` payloads for unchanged files and replaces redundant earlier reads with compact `[DUPLICATE FILE READ]` markers — a purely deterministic, high-yield token saver.
* **Deterministic Truncation (`getNextTruncationRange`):**
  * Protects the initial user–assistant pair (indices `0–1`, preserving original task intent) and enforces strict `user → assistant` alternation.
  * Supports **`half`** truncation (drops ~25%, retains ~75% of middle history) and **`quarter`** truncation (drops ~50%, retains ~50%) on severe overflow.
* **Roo Code Intelligent Context Condensing (`condenseContext`):** Configurable threshold slider triggering LLM summarization into structured progress/file/task blocks, alongside manual one-click condensing.
* **Shadow Git Checkpoints:** Hidden shadow Git repository commits automatic workspace snapshots before each AI edit so users can inspect diffs and roll back code cleanly without touching the project's `.git`.

**Documented Production Bugs & Failure Modes (Critical Engineering Warnings):**
1. **Infinite Auto-Condense / Truncation Loop:** Overly broad regex matching for provider context-limit errors has falsely triggered 75% aggressive truncation even at 20k/200k tokens, causing retry loops that terminate in `"exponential backoff failed"`.
2. **Single-Payload Overflow Deadlock:** Reading a single gigantic log/CSV file exceeding the context window traps auto-condense in an unrecoverable failure loop.
3. **Checkpoint Rollback vs. Permanent Condensation Desync:** Rolling back workspace files via a Shadow Git checkpoint reverts *filesystem state*, but does not always cleanly un-condense already-flushed/summarized LLM message history — leaving the model mentally stuck in a "future" state whose code no longer exists.
4. **Silent Context Loss:** Compaction fallbacks and truncation passes have occasionally dropped appended project rules or early system constraints without surfacing UI warnings.

---

### 2.5 SWE-agent & mini-SWE-agent: Composable History Processors
* **Projects / Sources:**
  * https://swe-agent.com/latest/config/demonstrations/ & https://swe-agent.com/latest/reference/history_processors/
  * https://github.com/SWE-agent/SWE-agent
  * https://github.com/SWE-agent/mini-swe-agent

**Pipeline Architecture:**
* `self.history_processors` executes a **sequential chain of pure functions** transforming the raw immutable trajectory into the LLM input message array right before each inference call.
* **Built-In Processors (100% Deterministic):**
  * **`LastNObservations` (default `n = 5`):** Retains the most recent $n$ environment observations raw and replaces older ones with `"Old environment output: (n lines omitted)"`.
  * **`CacheControlHistoryProcessor` (`last_n_messages: 2`):** Injects Anthropic prompt-caching breakpoints onto trailing messages for maximum KV-cache reuse across agent turns.
  * **`ClosedWindowHistoryProcessor`:** Elides contents of previously viewed file windows once navigated away from, keeping file-editor navigation compact.
* **Critical Ordering Invariant (Cache vs. Elision Trade-Off):** Because `LastNObservations` mutates past message strings on every turn as the sliding window shifts forward, **combining rolling elision with prefix KV-caching invalidates the cache on every turn**! SWE-agent docs explicitly warn that `CacheControlHistoryProcessor` ordering relative to mutating processors determines whether caching works at all — and on large-context modern models, pure cache-control breakpoints often beat rolling elision on cost unless elision is done in **amortized step-function batches** (like OpenHands' `AmortizedForgettingCondenser` or Manus's append-only checkpoints).
* **`mini-SWE-agent`:** Distills SWE-agent into a **~100-line Python core** using only stateless bash execution (no complex custom ACI editors or multi-agent graphs), proving that a clean minimal loop + linear history handles the majority of SWE-bench performance when base models are strong.

---

### 2.6 Goose (Block): Two-Tiered Auto-Compaction & Lead/Worker Routing
* **Project / Sources:**
  * https://github.com/block/goose
  * https://block.github.io/goose/docs/guides/sessions/smart-context-management
* **Core Context Architecture (Rust, Linux Foundation governed):**
  * **Dual-Boundary Auto-Compaction:** Triggers automatically at **80% of the model's context window** (`GOOSE_AUTO_COMPACT_THRESHOLD=0.8`, set `0.0` to disable) OR an absolute ceiling of **225,000 tokens** (`GOOSE_AUTO_COMPACT_TOKEN_LIMIT`), whichever hits first — recognizing that context rot degrades quality past ~200k tokens even on 1M-token models.
  * **Structured Compaction Schema:** Preserves user intent, technical concepts, modified files, errors/fixes, and pending tasks via structured prompt schemas.
  * **Out-of-Band Standalone Compaction (`GOOSE_STANDALONE_COMPACTION`):** Option to run compaction in a separate background request rather than inline.
  * **Lead / Worker Multi-Model Routing:** Splits high-level orchestration/planning ("lead" frontier model) from repetitive execution or summarization ("worker" faster/cheaper model).
  * **Recipes & Subagents:** Reusable declarative workflow templates ("Recipes") and isolated subagents keep noisy search/log-parsing outputs off the lead thread.

---

### 2.7 Cursor: Cryptographic Indexing, Dynamic Context Discovery & Speculative Edits
* **Sources:**
  * Dynamic Context Discovery (Jan 2026): https://cursor.com/blog/dynamic-context-discovery
  * Secure Codebase Indexing: https://cursor.com/blog/secure-codebase-indexing
  * Instant Apply / Speculative Edits: https://cursor.com/blog/instant-apply
  * Turbopuffer Infrastructure Case Study: https://turbopuffer.com/customers/cursor

**Three Distinct Engineering Innovations:**
1. **Merkle-Tree Cryptographic Codebase Indexing + Dual Search:**
   * Builds a local **Merkle tree** (files = leaf hashes, directories = aggregate hashes) for O(log N) incremental delta syncing on repos with 50,000+ files.
   * Cryptographic proofs enable **secure teammate index reuse**, cutting repo-onboarding indexing from hours to milliseconds without exposing plaintext source code to unauthorized users.
   * Combines **Tree-sitter AST chunking + semantic vector search** (hosted on **turbopuffer**, an S3/object-storage-backed vector + full-text engine replacing expensive RAM-heavy clusters) with a **trigram sparse inverted index** for exact symbol/regex lookup.
2. **Dynamic Context Discovery (5 File-Backed Patterns, Jan 2026):**
   * Shifts from upfront static context stuffing to treating *all* dynamic runtime state as inspectable files:
     1. **Long tool responses → files** (agent reads selectively via `head`/`tail`/grep instead of truncating blindly).
     2. **Chat history → searchable files on compaction** (when summarization triggers, raw transcript stays queryable on disk so lost details are recoverable).
     3. **Agent Skills open standard** (domain instructions loaded progressively only when invoked).
     4. **MCP tool descriptions → synced folder** (prompt lists only minimal tool names; schemas fetched on demand — yielding a **46.9% total token reduction** in MCP-heavy runs!).
     5. **Integrated terminal sessions → synced files** (agent greps live server logs and build failures directly without copy-paste).
3. **Instant Apply / Speculative Edits:**
   * Separates *planning* (frontier model emitting concise edit sketches) from *applying* (fine-tuned 70B apply model using the existing source file as deterministic draft tokens for speculative decoding), reaching **~1,000 tokens/sec (9×–13× speedup)** while eliminating full-file rewrite token bloat and truncation laziness.

---

### 2.8 Windsurf (Codeium / Cognition): Cascade, Fast Context (`SWE-grep`) & Persistent Memories
* **Sources:**
  * SWE-grep / Fast Context (Oct 2025): https://cognition.ai/blog/swe-grep
  * Windsurf Cascade & Memories Docs: https://docs.windsurf.com/windsurf/cascade/memories

**Key Context Innovations:**
* **Fast Context via RL-Trained Subagents (`SWE-grep` & `SWE-grep-mini`):**
  * Diagnosed that coding agents spend **>60% of wall-clock time** sequentially searching codebases, while static embeddings miss multi-hop code dependencies.
  * Trained specialized retrieval models via Reinforcement Learning to execute up to **8 parallel tool calls per turn** across a hard cap of **4 turns** (3 parallel search turns + 1 synthesis turn).
  * Hosted on Cerebras, `SWE-grep-mini` runs at **>2,800 tokens/sec** (~10× faster than frontier models), acting as a quarantined retrieval subagent that hands exact code spans to Cascade without polluting the main reasoning context.
* **Cascade Memories:** Workspace-scoped persistent memory layer storing explicit developer rules, architectural preferences, and learned repo conventions across sessions so lossy compaction never erases durable preferences.

---

### 2.9 Mastra: Observational Memory (Observer + Reflector)
* **Project / Sources:**
  * https://mastra.ai/blog/observational-memory
  * https://mastra.ai/research/observational-memory
  * https://github.com/mastra-ai/mastra
* **Core Innovation:** Rejects both dynamic vector RAG (which mutates prompts every turn and destroys prompt caches) and manual agent memory tools. Instead, maintains a **plain-text, multi-dated observation log as a stable prompt prefix**.

**Two-Agent Asynchronous Pipeline:**
1. **Observer Agent:** Triggers when raw message history reaches **30,000 tokens** (default). Distills raw dialogue and bulky tool outputs into dense, structured, multi-dated observations, then drops the raw messages. Achieves **3×–6× compression** on prose and **5×–40× compression** on tool-heavy outputs (code execution, DOM trees, API dumps).
2. **Reflector Agent:** Triggers when the observation log itself reaches **40,000 tokens** (default). Consolidates redundant observations, merges patterns, and prunes stale entries.

**Why It Works So Well:**
* **100% Prompt-Cache Friendly Prefix:** The observation log stays stable across turns until the next Observer batch triggers, unlocking full KV-cache hit rates without vector DB infrastructure.
* **State-of-the-Art LongMemEval Results (`longmemeval_s`, 500 questions across ~57M tokens / ~50 sessions per question):**
  * **GPT-5-mini:** **94.87%** (highest published score across memory systems).
  * **GPT-4o:** **84.23%** (outperforming even oracle baselines manually fed only the answer-bearing sessions).

---

### 2.10 Mem0 & Zep / Graphiti: Dedicated Long-Term Agent Memory Layers
* **Sources:**
  * Mem0 Paper (April 2025): https://arxiv.org/abs/2504.19413 | https://github.com/mem0ai/mem0
  * Zep / Graphiti Paper (Jan 2025): https://arxiv.org/abs/2501.13956 | https://github.com/getzep/graphiti

| Dimension | **Mem0** (Hybrid Extraction-First) | **Zep / Graphiti** (Bi-Temporal Knowledge Graph) |
| :--- | :--- | :--- |
| **Core Data Model** | Vector store + optional entity/relation graph (`Mem0g`), scoped by User / Session / Agent / Org. | 3-tier dynamic graph (**Episodic** raw turns, **Semantic** entities/edges, **Community** thematic subgraphs) on Neo4j / FalkorDB / Neptune. |
| **Fact Updates / Contradictions** | LLM extraction pipeline compares candidate facts against existing memories to `ADD`, `UPDATE`, `DELETE`, or `NOOP` (overwrites stale facts). | **Bi-temporal modeling** tracking both **Valid Time** (`valid_from`, `valid_to` in real world) and **System/Assertion Time** (`created_at`, `invalid_at` in knowledge base). Performs non-destructive **fact succession** (closes old edge window, opens new edge). |
| **Temporal / Counterfactual Queries** | Limited to latest state unless custom metadata is maintained. | Native point-in-time & retroactive reasoning (*"What did we believe in Q1 before the Q2 revision?"*). |
| **Published Benchmarks** | **LoCoMo:** **+26% relative LLM-as-a-Judge** improvement over OpenAI Memory; **91% lower p95 latency**; **>90% token savings** vs. full-context. | **DMR:** **94.8%** (vs. MemGPT 93.4%). **LongMemEval:** up to **+18.5% accuracy** and **90% latency reduction** vs. full-context baselines. |
| **Trade-Offs / Failure Modes** | Extraction LLM can miss subtle context or silently overwrite nuanced history; per-turn retrieval mutates prompt prefix (hurts KV-cache). | High graph-ingestion LLM cost & operational DB complexity; heavy for short single-session coding tasks where filesystem + grep suffices. |

---

## Part III: Master Ecosystem Inventory & Deterministic vs. LLM-Dependent Taxonomy

### 3.1 Master Comparison Matrix of Agent Harnesses & Memory Systems

| System | Primary Domain | Deterministic Mechanisms | LLM-Dependent Mechanisms | External Memory Backing | KV-Cache Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Aider** | CLI Coding | Tree-sitter AST, NetworkX Personalized PageRank, binary-search budget packing, `diskcache` | Chat history summarization (only when exceeding token cap) | Local SQLite tag cache + Git repo | Prefix-stable when `--map-refresh` is manual/files-only |
| **OpenHands** | Autonomous SWE | `ObservationMasking`, `BrowserOutput`, `AmortizedForgetting`, `RecentEvents` | `LLMSummarizing`, `StructuredSummary`, `LLMAttention` | Immutable Event Stream | Amortized batching preserves prefix between condensations |
| **SWE-agent / mini** | Autonomous SWE | `LastNObservations`, `ClosedWindow`, `CacheControlHistoryProcessor` | None (zero-LLM context mgmt!) | Raw trajectory JSON | Explicit Anthropic breakpoints (warning: conflicts with rolling `LastN`) |
| **Cline / Roo Code** | VS Code IDE | Tree-sitter WASM definitions, `[DUPLICATE FILE READ]` dedup, `half`/`quarter` truncation, `@` mentions, Shadow Git | Roo Intelligent Context Condensing / Cline auto-compact | Shadow Git + `fileContextTracker` | Overlay `contextHistoryUpdates` avoids mutating raw log |
| **Goose (Block)** | General / Coding CLI+App | Dual threshold triggers (80% / 225k cap), recipes | Structured schema auto-compact, standalone compaction, Lead/Worker routing | Session SQLite/JSONL | Static recipe prefix; periodic compaction resets |
| **Manus** | General Autonomous | Prefix-stable append-only log, deterministic JSON, logit masking (`browser_*`), restorable URL/path compression | Agent-written `todo.md` recitation, controlled template diversity | Sandbox Linux Filesystem | **First-class citizen** (100:1 ratio; strict append-only + breakpoints) |
| **Cursor** | AI IDE | Merkle-tree sync, Tree-sitter AST chunks, trigram index, files-for-MCP/terminal/tools (46.9% token drop) | Semantic embeddings (Turbopuffer), Speculative Edits 70B apply, chat compaction | Filesystem + Turbopuffer | Keeps tool schemas & outputs out of static prefix |
| **Windsurf** | AI IDE | Parallel grep/read tool primitives, workspace memory files | RL-trained `SWE-grep` (8×4 parallel retrieval), Cascade auto-memories | Local workspace + Cascade Memories | Quarantines search tokens inside subagent |
| **Amp** | Coding Agent | Cloud threads, file pointers, read-only Oracle/Librarian boundaries | `/handoff` extraction, automated ~90% background compaction | Cloud-synced Thread store | Fresh clean thread per handoff avoids prefix bloat |
| **Letta / MemGPT** | Stateful Agents | OS tiered compilation, MemFS Git commits/branches/merges, `bash`/`grep` | Self-editing Core Memory blocks, Sleep-Time background agents | Git Context Repos + Vector/SQL DB | Block edits mutate system prompt (trades cache for always-on RAM) |
| **Mastra OM** | Long-Horizon Agents | Fixed 30k/40k batch triggers, plain-text log assembly | Async **Observer** (raw→notes) & **Reflector** (notes→condensed) | Plain-text observation log | **High cache hit rate** (stable prefix between 30k batches!) |
| **Mem0 / Zep** | Cross-Session Memory | Vector ANN / BM25 / Graph traversal / Bi-temporal validity filters | Fact extraction, entity resolution, community summarization | Vector DB / Neo4j / FalkorDB | Low prefix cache reuse if injected memories change every turn |

---

### 3.2 Complete Technique Taxonomy: Deterministic (Zero-LLM) vs. Hybrid vs. LLM-Dependent

#### Tier A: Purely Deterministic / Algorithmic Patterns (Zero Separate LLM Cost)
*These techniques add zero extra LLM calls, zero hallucination risk, millisecond latency, and should form the **first line of defense** in any agent harness:*

1. **Deterministic Observation Masking / Tool-Result Clearing** *(SWE-agent `LastNObservations`, OpenHands `ObservationMaskingCondenser` / `BrowserOutputCondenser`, JetBrains "Complexity Trap", Anthropic)*
   * **How:** Replace bulky historical tool/browser outputs (84% of tokens) older than $M$ turns (e.g., $M=10$) with concise placeholders while keeping agent thoughts and actions intact.
   * **Impact:** **~50% cost reduction** with zero accuracy loss (often *higher* solve rate than LLM summarization).
   * **Cache Caveat:** Do masking in **amortized batches** (e.g., every $K$ turns or at a threshold) rather than shifting a 1-turn rolling window on every step, or you will invalidate the prefix KV-cache every turn!
2. **Duplicate File Read & Redundant Payload Deduplication** *(Cline `ContextManager.ts`)*
   * **How:** Track file path + content hash (`fileContextTracker`); replace superseded earlier copies of the same file read with `[DUPLICATE FILE READ - see later read]`.
   * **Impact:** Eliminates one of the worst silent token leaks in coding loops with zero semantic loss.
3. **Filesystem Offloading & Restorable Compression** *(Manus, Cursor Dynamic Context Discovery, LangChain DeepAgents, Letta MemFS)*
   * **How:** Write oversized tool outputs (>N KB), terminal session streams, and raw chat transcripts to disk; inject only a compact preview + file path/URL into context. Drop raw web/file content once read while keeping the restorable pointer.
   * **Impact:** Bounds token growth deterministically while guaranteeing **zero permanent data loss** (agent can `grep`/`head`/`tail` at any time).
4. **Lazy / On-Demand MCP & Tool Schema Syncing (Dynamic Tool Loadout)** *(Cursor Dynamic Context Discovery, Drew Breunig)*
   * **How:** Sync verbose MCP tool schemas to local files; expose only compact tool names/one-liners in the prompt and load full JSON schemas on demand.
   * **Impact:** **46.9% token reduction** in MCP-heavy sessions (Cursor) and prevents Context Confusion.
5. **AST + Graph Ranking + Binary-Search Token Budgeting** *(Aider `repomap.py`)*
   * **How:** Tree-sitter `tags.scm` → `diskcache` (mtime-invalidated) → NetworkX file-reference graph → Personalized PageRank (10× boost on active files/mentions, 0.1× floor) → binary search to pack maximum symbol signatures into exact `--map-tokens` budget (~1,000 tokens).
   * **Impact:** Whole-repo architectural awareness at zero LLM cost.
6. **Merkle-Tree Cryptographic Delta Indexing** *(Cursor)*
   * **How:** Hierarchical directory/file hashing for O(log N) incremental sync and cryptographic team-index deduplication across 50k+ file repos.
7. **Deterministic Logit Masking / Constrained State-Machine Decoding** *(Manus)*
   * **How:** Keep tool schemas frozen in prompt prefix; group tools by prefix (`browser_*`, `shell_*`); enforce state-dependent action availability via token logit masking during decoding.
   * **Impact:** Preserves 100% KV-cache prefix stability while dynamically constraining action spaces.
8. **Append-Only Canonical Serialization & Explicit Cache Breakpoints** *(Manus, SWE-agent `CacheControlHistoryProcessor`)*
   * **How:** Freeze system prompt prefix (strip dynamic second-level timestamps), sort JSON object keys deterministically, append-only message logs, and place provider cache breakpoints on trailing turns.
   * **Impact:** Captures **~10× input token discount** and slashes TTFT.
9. **Head+Tail Protected Amortized Truncation** *(OpenHands `AmortizedForgettingCondenser`, Cline `getNextTruncationRange`)*
   * **How:** Lock initial task/system turns (indices `0–1`) + recent tail window; evict middle spans in amortized batches (`half`/`quarter`) while preserving `user → assistant` turn parity.
10. **Deterministic Artifact & File-State Ledger** *(Factory.ai insight, Cline `fileContextTracker`, Shadow Git)*
    * **How:** Track every file created/read/modified/reverted programmatically in harness state (or shadow Git diffs) and inject a compact deterministic manifest — solving Factory.ai's finding that LLM prose summaries consistently fail on *Artifact Trail*.
11. **AST Skeleton / Definition Inspection Tools** *(Cline `list_code_definition_names` via Tree-sitter WASM)*
    * **How:** Return top-level symbols + line numbers before full file reads so the agent reads exact line slices instead of 3,000-line files.
12. **Hard Dual-Ceiling Circuit Breakers & Per-Tool Output Caps** *(Goose 80% / 225k cap, Cline line limits)*
    * **How:** Enforce both relative (% of window) and absolute token ceilings (e.g., ~200k–225k) plus per-tool byte/line caps to prevent single-file payload deadlocks and context-rot cliffs.
13. **Git-Backed Versioned Memory / Checkpointing** *(Letta Context Repositories / MemFS, Cline/Roo Shadow Git)*
    * **How:** Version workspace and memory files via Git commits/branches so multi-agent writes merge deterministically and rollbacks are auditable.
14. **Controlled Template/Serialization Variation** *(Manus)*
    * **How:** Deterministically vary wrapper phrasing/formatting across repeated homogeneous tool observations to prevent few-shot rhythm drift.

#### Tier B: Hybrid / Specialized-Model Patterns
1. **Dual-Index Hybrid Code Search (AST Vector + Trigram Sparse)** *(Cursor + Turbopuffer)* — Deterministic Tree-sitter chunking & trigram index paired with fast embedding retrieval.
2. **RL-Trained Parallel Retrieval Subagents (`SWE-grep`)** *(Windsurf / Cognition)* — Small ultra-fast RL model (>2,800 tok/s, 8 parallel tool calls × 4 turns) isolating search noise from the frontier model.
3. **Speculative Edits / Fast Apply** *(Cursor)* — Existing file acts as deterministic draft tokens for a 70B apply model (~1,000 tok/s), cutting output tokens and rewrite errors.
4. **Hybrid Observation Masking + Compaction** *(JetBrains Research, OpenHands `CondenserPipeline`)* — Deterministic masking handles 80%+ of bloat; LLM compaction triggers only after masking saturates (~60% total cost savings).

#### Tier C: Full LLM-Dependent Patterns
1. **Anchored Iterative Structured Summarization** *(Factory.ai, OpenHands `StructuredSummaryCondenser`, Goose)* — Incremental delta merges into a rigid checklist schema (Intent, File Mods, Decisions, Next Steps). Highest-fidelity LLM compression (3.70/5), best used sparingly alongside deterministic masking.
2. **Goal-Scoped Thread Handoff** *(Sourcegraph Amp `/handoff`)* — Distill only next-goal essentials + file pointers into a fresh thread rather than mutating an infinite thread.
3. **Cache-Stable Background Observational Memory** *(Mastra Observer + Reflector)* — Async background agents rewrite 30k raw tokens → dated observation prefix (94.87% LongMemEval, 5–40× tool compression).
4. **Sleep-Time Compute & Self-Editing Memory Blocks** *(Letta / MemGPT)* — Background consolidation during idle time + explicit agent-edited RAM blocks.
5. **Quarantined Reasoning / Research Subagents** *(Anthropic, Amp Oracle/Librarian, LangChain DeepAgents)* — Isolated LLM contexts for read-only exploration or deep reasoning, returning compact reports.
6. **LLM-Extracted Long-Term / Bi-Temporal Knowledge Graphs** *(Mem0, Zep/Graphiti)* — Entity/fact extraction and bi-temporal edge invalidation for cross-session enterprise/user memory.
7. **Recitation / Structured Note-Taking** *(Manus `todo.md`, Anthropic `NOTES.md`)* — Agent explicitly maintains external progress files re-injected at the tail of attention.

---

### 3.3 The KV-Cache Compatibility & Pipeline Ordering Matrix

A subtle engineering trap spans almost every harness: **compaction and pruning techniques frequently fight KV-cache prefix reuse.**

| Operation | KV-Cache Impact | Engineering Rule |
| :--- | :--- | :--- |
| Append new turn / tool result / `todo.md` at tail | **100% Preserved** | Ideal steady-state loop. |
| Logit masking over frozen tool schema | **100% Preserved** | Never delete tools from prefix mid-session. |
| Offloading new tool output to file *at creation time* | **100% Preserved** | Decide preview vs. full payload *before* appending to history! |
| Rolling 1-turn `LastNObservations` elision on every step | **Invalidated Every Turn!** | Mutating turn $t-M$ shifts/changes prefix tokens every step. Convert to **amortized batch masking** (mask turns $1..k$ once every $B$ steps). |
| Mastra Observer (every 30k tokens) / Anchored Compaction | **Preserved Between Batches** | Rebuilds prefix once per 30k–150k tokens; enjoys 100% cache hits in between. |
| Dynamic per-turn RAG / Mem0 / Aider map rewrite in system prompt | **Invalidated Every Turn** | Inject dynamic per-turn retrievals near the **tail** (latest user/tool turn), NEVER inside the static system prompt prefix! |
| Dynamic timestamp in system prompt / unsorted JSON keys | **Invalidated Every Turn** | Ban second-level timestamps from prefixes; use canonical sorted JSON keys. |

---

## Part IV: Bidirectional Failure Analysis — What Breaks When Context Is Too High vs. Too Low

Effective context engineering operates on a narrow **Pareto ridge** between two symmetric cliff edges: **Context Bloat (Too High)** and **Context Starvation / Over-Compression (Too Low)**.

### 4.1 What Breaks When Context Is TOO HIGH (Over-Stuffing / Unmanaged Growth)

| Failure Mode | Symptom in Production Agents | Root Cause & Empirical Evidence |
| :--- | :--- | :--- |
| **1. Context Rot (Non-Linear Attention Dilution)** | Agent forgets a file detail read 8 turns ago or misses a constraint buried mid-prompt, despite being at only 30% of the nominal window. | Chroma (18 models, 195k calls): universal accuracy decay with length; Databricks: sharp drop at **~32k tokens**; Goose caps auto-compact at **225k** even on 1M models. |
| **2. Context Distraction & Imitation Loops** | Agent stops applying pre-trained problem solving and mindlessly repeats past actions or formatting patterns. | Gemini Pokémon Red loops past ~100k tokens; Manus "don't get few-shotted" rhythm drift. |
| **3. Context Poisoning** | A single early hallucination, stale hypothesis, or bogus tool output gets amplified across dozens of subsequent turns. | Gemini Pokémon Red hallucinating nonexistent items in persistent goal trackers. |
| **4. Context Confusion (Tool & Noise Overload)** | Model invokes wrong MCP tools, hallucinates parameters, or tries to incorporate irrelevant files because they are present. | Drew Breunig Tool Loadout; Chroma distractor experiments (a single topically similar distractor causes immediate accuracy drop; coherent distractors hurt more than shuffled ones). |
| **5. Context Clash** | Early tentative assumptions contradict newly discovered code/user clarifications, causing logical paralysis or oscillation. | Microsoft/Salesforce multi-turn study: **39% average drop** (o3: **98.1 → 64.1**). |
| **6. Quadratic Cost & Latency Collapse** | Turn $N$ pays for $\sum_{i=1}^{N} t_i$ tokens; 50–100 turn sessions blow budgets and stall TTFT. | OpenHands benchmark (uncompressed quadratic cost vs. linear condensed cost); Manus 100:1 ratio economics. |
| **7. Single-Payload Overflow Deadlock** | One giant log/CSV tool return exceeds hard model window, crashing the loop or trapping retry handlers. | Cline/Roo Code documented infinite auto-condense / exponential backoff crashes. |

### 4.2 What Breaks When Context Is TOO LOW (Over-Pruning / Lossy Compression / Fragmentation)

| Failure Mode | Symptom in Production Agents | Root Cause & Empirical Evidence |
| :--- | :--- | :--- |
| **1. Artifact Trail Amnesia** | Agent forgets exact file paths, symbol names, line numbers, or which edits were already applied; hallucinates nonexistent functions or overwrites its own fixes. | Factory.ai (36k messages): **Artifact Trail** is universally the lowest-scoring compression dimension; OpenAI's 99.3% opaque compression scored lowest overall (3.35 vs. 3.70). |
| **2. Trajectory Elongation & Optimistic Persistence** | Agent keeps pursuing broken approaches for 13%–15% more turns, burning *more* total tokens than if raw failures were kept. | JetBrains *"The Complexity Trap"* (arXiv:2508.21433): LLM summarization smooths over harsh error traces into reassuring prose, masking dead-end signals; Manus *"Keep the wrong stuff in."* |
| **3. Re-Fetch Thrashing ("Tokens per Task" Backfire)** | Aggressive pruning saves tokens on turn $t$ only for the agent to spend 10× more tokens re-reading the same files and re-running the same tests on turns $t+1..t+5$. | Factory.ai finding: optimizing raw compression ratio instead of **total tokens per task** is net-negative; irreversible lossy compression without filesystem restore pointers compounds waste. |
| **4. Telephone-Game Fragmentation & Implicit Decision Clash** | Sub-agents given stripped-down prompts produce incompatible code styles, conflicting schemas, or ignore unstated global invariants. | Cognition *"Don't Build Multi-Agents"*: Principles 1 & 2 (missing full traces + conflicting implicit decisions across parallel writers). |
| **5. Silent Rule / Constraint Evaporation** | System instructions, `CLAUDE.md` rules, user constraints ("don't touch migrations"), or early error invariants silently vanish after multiple summary-on-summary compactions. | Amp's critique of stacked `/compact`; Cline/Roo silent context-loss bugs; Factory.ai drift under regenerative summaries. |
| **6. State–History Desynchronization on Rollback** | Code is reverted via checkpoint/Git, but condensed chat memory still assumes the reverted edits exist — causing bizarre phantom-bug edits. | Cline/Roo Shadow Git checkpoint vs. permanent condensation bug. |
| **7. KV-Cache Thrashing** | Continuously trimming/sliding the context prefix by small amounts destroys prompt caching on every step, raising real dollar cost and latency *despite lower token counts*. | SWE-agent `LastNObservations` vs. `CacheControlHistoryProcessor` conflict; Manus cache-breakpoint analysis. |

---

### 4.3 Recommended Layered Architecture (Synthesis Blueprint)

Synthesizing all empirical evidence from 2024–2026 yields a clear **5-Layer Defense-in-Depth Stack** that maximizes deterministic leverage before ever paying an LLM to compress context:

1. **Layer 0 — Cache-Invariant Prefix Foundation (Deterministic):** Static system prompt at "right altitude" + frozen tool definitions (with logit masking or lazy MCP file stubs) + deterministic JSON serialization + explicit cache breakpoints. Place any dynamic retrievals at the **tail**, never the head.
2. **Layer 1 — Ingestion Prevention & Filesystem Offloading (Deterministic):** Hard per-tool byte/line caps; automatically spill large outputs/terminal logs/DOM trees to workspace files *at creation time* with compact previews + paths; expose structural AST/graph navigation (`repomap` / `list_code_definition_names`) so the agent reads slices, not whole files.
3. **Layer 2 — Lossless Deduplication & Amortized Observation Masking (Deterministic):** Automatically collapse duplicate file reads (`[DUPLICATE FILE READ]`), maintain a programmatic **Artifact Trail manifest** (exact files read/edited/reverted), and run **amortized batch observation masking** (keeping last $M \approx 10$ turns raw and retaining raw error tracebacks) rather than per-turn rolling edits.
4. **Layer 3 — Read-Only Isolation (Hybrid / Subagents):** Route noisy search/research/deep-review workloads into quarantined read-only subagents (`SWE-grep`, `Oracle`, `Librarian`, research subagents), keeping all state-mutating writes single-threaded or Git-branch isolated.
5. **Layer 4 — Structured Anchored Compaction or Clean Handoff (LLM Last Resort):** Trigger only at a dual boundary (e.g., ~75%–80% window OR ~150k–225k absolute cap). Use **anchored iterative structured summarization** (preserving exact raw transcript on disk as a searchable file, Cursor-style) or spin up a **fresh goal-scoped thread** (Amp `/handoff`), while persisting durable cross-session facts via Git-backed notes (Letta MemFS), cache-stable Observational Memory (Mastra), or bi-temporal graphs (Zep/Graphiti) only when multi-session memory is genuinely required.

---

## Part V: Verified Bibliography & Source URLs

### Seminal Engineering Blogs & Empirical Studies
1. **Manus (Yichao "Peak" Ji, July 2025)** — *Context Engineering for AI Agents: Lessons from Building Manus*: https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
2. **Anthropic Engineering (Sept 2025)** — *Effective Context Engineering for AI Agents*: https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
3. **Drew Breunig (June 22, 2025)** — *How Contexts Fail*: https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html
4. **Drew Breunig (June 26, 2025)** — *How to Fix Your Context*: https://www.dbreunig.com/2025/06/26/how-to-fix-your-context.html
5. **Cognition AI (Walden Yan, June 2025)** — *Don't Build Multi-Agents*: https://cognition.ai/blog/dont-build-multi-agents
6. **Factory.ai (Dec 2025)** — *Evaluating Context Compression for AI Agents*: https://factory.ai/news/evaluating-compression
7. **LangChain / Lance Martin (June–July 2025)** — *Context Engineering for Agents*: https://blog.langchain.com/context-engineering-for-agents/ & https://rlancemartin.github.io/2025/06/23/context_engineering/
8. **Chroma Research (Kelly Hong, Anton Troynikov, Jeff Huber, July 2025)** — *Context Rot: How Increasing Input Tokens Impacts LLM Performance*: https://research.trychroma.com/context-rot
9. **Sourcegraph Amp (2025–2026)** — *Context Management*, *Handoff*, & *How to Build an Agent*:
   * https://ampcode.com/context-management
   * https://ampcode.com/handoff
   * https://ampcode.com/news/handoff
   * https://ampcode.com/how-to-build-an-agent
10. **JetBrains Research / TUM (Aug 2025, NeurIPS DL4Code 2025)** — *The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management*: https://arxiv.org/abs/2508.21433

### Open-Source Harnesses, AI IDEs & Memory Frameworks
11. **Aider** — *Building a Better Repository Map with Tree-sitter* & Docs:
    * https://aider.chat/2023/10/22/repomap.html
    * https://aider.chat/docs/repomap.html
    * https://github.com/Aider-AI/aider
12. **OpenHands (OpenDevin)** — *Context Condensation for More Efficient AI Agents* & Repo:
    * https://openhands.dev/blog/openhands-context-condensation-for-more-efficient-ai-agents
    * https://github.com/All-Hands-AI/OpenHands
13. **Letta / MemGPT** — Paper, Sleep-Time Compute, Context Repositories & Benchmarking:
    * https://arxiv.org/abs/2310.08560
    * https://www.letta.com/blog/sleep-time-compute
    * https://www.letta.com/blog/context-repositories
    * https://www.letta.com/blog/benchmarking-ai-agent-memory
    * https://github.com/letta-ai/letta
14. **Cline & Roo Code** — Open-Source VS Code Coding Agents:
    * https://github.com/cline/cline
    * https://github.com/RooCodeInc/Roo-Code
    * https://docs.roocode.com/features/intelligent-context-condensing
15. **SWE-agent & mini-SWE-agent** — History Processors & Minimal Harness:
    * https://swe-agent.com/latest/reference/history_processors/
    * https://github.com/SWE-agent/SWE-agent
    * https://github.com/SWE-agent/mini-swe-agent
16. **Goose (Block)** — Smart Context Management & Repo:
    * https://github.com/block/goose
    * https://block.github.io/goose/docs/guides/sessions/smart-context-management
17. **LangChain DeepAgents** — Open-Source Context-Engineered Harness:
    * https://github.com/langchain-ai/deepagents
18. **Cursor** — Dynamic Context Discovery, Secure Codebase Indexing, Instant Apply & Turbopuffer:
    * https://cursor.com/blog/dynamic-context-discovery
    * https://cursor.com/blog/secure-codebase-indexing
    * https://cursor.com/blog/instant-apply
    * https://turbopuffer.com/customers/cursor
19. **Windsurf / Cognition** — `SWE-grep` / Fast Context & Cascade Memories:
    * https://cognition.ai/blog/swe-grep
    * https://docs.windsurf.com/windsurf/cascade/memories
20. **Mastra** — Observational Memory Research & Repo:
    * https://mastra.ai/blog/observational-memory
    * https://mastra.ai/research/observational-memory
    * https://github.com/mastra-ai/mastra
21. **Mem0** — *Building Production-Ready AI Agents with Scalable Long-Term Memory* (arXiv:2504.19413):
    * https://arxiv.org/abs/2504.19413
    * https://github.com/mem0ai/mem0
22. **Zep & Graphiti** — *A Temporal Knowledge Graph Architecture for Agent Memory* (arXiv:2501.13956):
    * https://arxiv.org/abs/2501.13956
    * https://github.com/getzep/graphiti
