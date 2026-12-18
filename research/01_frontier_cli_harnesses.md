# Frontier AI Agent Harnesses: Context Management Systems, Architectures, and Failure Modes

**Scope:** Deep technical dossier covering **Claude Code (Anthropic)**, **OpenAI Codex (`openai/codex`)**, and the **DeepSeek Agent Harness Ecosystem (DeepSeek-V3.2 / R1 / V4)**.  
**Epistemic Hygiene Note:** Technical details below are grounded in official engineering blogs, official API/CLI documentation, open-source repositories (`openai/codex`, Hugging Face `DeepSeek-V3.2`), peer-reviewed/arXiv papers (`arXiv:2512.02556`), verified GitHub issue trackers, and community reverse-engineering analyses of Claude Code's bundled client. Where exact internal constants or undocumented internals come from reverse-engineering or version-specific snapshots rather than stable official specs, they are explicitly marked as such.

---

## Executive Summary & Cross-Harness Comparison Matrix

The three frontier ecosystems represent fundamentally different philosophies for solving the same core systems problem: **running long-horizon, tool-heavy agentic loops over finite, attention-degrading, economically expensive context windows**.

1. **Claude Code (Anthropic) — *Cache-First, Multi-Tier Progressive Compression & Client+API Co-Design***  
   Treats **prompt prefix caching** as the primary architectural constraint of the entire harness (cache-hit regressions are treated as production SEVs). Combines client-side disk spilling, 5+ progressive compression tiers (`snipCompact` → `microCompact` → `contextCollapse` → `autoCompact`/`sessionMemory` → `reactiveCompact`), server-side API primitives (`clear_tool_uses_20250919`, `clear_thinking_20251015`, `compact_20260112`, `cache_edits`), lazy `ToolSearch` (`defer_loading`), and **same-model cache-safe forked compaction** (`CacheSafeParams`).
2. **OpenAI Codex (`openai/codex`) — *Stateless Append-Only Item Ledger with Opaque Server-Side Compaction***  
   Built as an open-source Rust runtime (`codex-rs/core`) driving stateless OpenAI Responses API calls over a `Vec<ResponseItem>` ledger. Emphasizes prefix immutability via **append-only tail state deltas**, shard-routed automatic caching (`prompt_cache_key`), middle-out head+tail tool truncation (`truncate.rs`), encrypted stateless reasoning (`encrypted_content`), remote opaque compaction (`POST /v1/responses/compact`), and a two-phase background cross-session memory consolidation pipeline (`MEMORY.md` + `memory_summary.md`).
3. **DeepSeek Harness (V3.2 / R1 / V4) — *Model-Native Sparse Attention & Protocol-Enforced Thinking-in-Tool-Use***  
   Unlike Anthropic and OpenAI, DeepSeek does **not** ship a standalone proprietary coding CLI harness. Instead, its "harness" operates across (a) **model-native KV/attention compression** (`MLA` + `DeepSeek Sparse Attention (DSA)` in V3.2 → `Hybrid Compressed Attention (HCA)` 1M window in V4), (b) **protocol-level encoding** (`encoding_dsv32.py` with `<｜DSML｜>` tool syntax and user-turn-scoped `drop_thinking`), (c) **zero-markup distributed Context Caching on Disk**, and (d) **zero-LLM test-time context resets** (`Discard-all` at >80% window), alongside a native Anthropic-compatible API endpoint (`api.deepseek.com/anthropic`) so external harnesses like Claude Code can drive DeepSeek models directly.

### Architectural Comparison Matrix

| Dimension | Claude Code (Anthropic) | OpenAI Codex (`openai/codex`) | DeepSeek Harness (V3.2 / R1 / V4) |
| :--- | :--- | :--- | :--- |
| **Harness Form Factor** | Proprietary CLI / IDE / SDK harness + co-designed Messages API betas | Open-source Rust CLI/Core (`codex-rs/core`) + Responses API | Model-native attention/template (`encoding_dsv32.py`) + API + eval harness (`arXiv:2512.02556`) + external CLIs via `/anthropic` or OpenAI API |
| **History Representation** | Messages array (`user`/`assistant` blocks: `text`, `tool_use`, `tool_result`, `thinking`, `redacted_thinking`), persisted as JSONL in `~/.claude/projects/` | Stateless `Vec<ResponseItem>` (`Message`, `Reasoning`, `FunctionCall`, `FunctionCallOutput`, `Compaction`), persisted as `.jsonl` rollouts in `$CODEX_HOME/sessions/` | Chat completions `messages[]` with explicit `reasoning_content`, `content`, `tool_calls`, `role: "tool"`; serialized via Python `encoding_dsv32.py` (`<think>`, `<｜DSML｜>`) |
| **Instruction & Memory Files** | `CLAUDE.md` hierarchy (global, root, local, lazy subdirs) + `.claude/rules/` (path-scoped) + Auto Memory `MEMORY.md` (first 200 lines / ~25 KB) | `~/.codex/AGENTS.md` (outside budget) + root-to-leaf `AGENTS.md`/`AGENTS.override.md` capped cumulatively at `project_doc_max_bytes` (32 KiB) + Phase 1/2 consolidated `MEMORY.md` & `memory_summary.md` | None native to model/API; delegated entirely to outer harness (e.g., Claude Code's `CLAUDE.md` when run via `api.deepseek.com/anthropic`) |
| **Prompt Caching** | Explicit `cache_control: { type: "ephemeral" }` (up to 4 breakpoints; 5m default, gated 1h TTL); ~90% read discount, 1.25x write; `__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__` split | Automatic prefix caching (≥1,024 tokens, up to 90–95% discount) + `prompt_cache_key` shard routing + WebSocket persistent connections + diagnostics API | Automatic **Context Caching on Disk** (0th-token exact prefix match, 64-token block granularity, ~90–98% read discount, peak/off-peak tiers); zero markup required |
| **Tool Output Truncation & Spilling** | Per-tool char/token caps (30k–50k chars; `BASH_MAX_OUTPUT_LENGTH`; `MAX_MCP_OUTPUT_TOKENS` = 25k) + **disk spilling** to `.claude/tool-results/` with file-path preview; 2,000-char line limit blindspot | **Middle-out (head + tail)** truncation via `TruncationPolicy::Bytes(10_000)` / legacy `256` lines → migrating to `TruncationPolicy::Tokens`; inline omission marker, no default disk spill | Delegated to outer harness; no built-in API-level tool-output truncation or disk spilling |
| **Surgical Pruning / Micro-Compaction** | `microCompact.ts` dual-path: cold-cache local clearing (`KEEP_RECENT` ~5) vs. hot-cache server-side `cache_edits`; API `clear_tool_uses_20250919` & `clear_thinking_20251015`; `snipCompact` | None at fine-grained per-tool turn level; relies on tool output truncation + full local/remote compaction (oldest-item trimming only on overflow retry) | `Discard-75%` / `Discard-all` tool-history resets in eval harness (>80% window); no native per-tool clearing API |
| **Compaction Mechanism** | Multi-tier: `contextCollapse` (staged folding ~90–95%) + `sessionMemoryCompact` + `autoCompact` (same-model cache-safe fork, 9-section structured summary + 50k-token file rehydration) + API `compact_20260112` + `reactiveCompact` (413 fallback) | Dual-mode: **Local** (`compact.rs` inline summarization keeping user messages ≤20k tokens) OR **Remote** (`compact_remote.rs` → `POST /v1/responses/compact` returning opaque `encrypted_content`) | Eval harness tested `Summary` (60.2% BrowseComp) vs. **zero-LLM `Discard-all`** (67.6% BrowseComp); production CLI compaction delegated to outer harness |
| **Thinking / Reasoning Tokens** | Cryptographically signed/immutable `thinking` & `redacted_thinking`; dropped on standard compaction or selectively cleared via `clear_thinking_20251015` / `prefix_mismatch_behavior: "drop_block"` | Opaque `encrypted_content` reasoning items echoed back verbatim in stateless mode (`store: false`); bound to specific model/key (breaks on model switch or key rotation) | **Turn-scoped retention (V3.2 innovation):** Retained verbatim across tool loops within active user turn (mandatory—missing triggers HTTP 400); stripped via `drop_thinking=True` on new user message |
| **Deferred Tool Loading** | `ToolSearch` (`MCPSearch`, `defer_loading: true`) auto-enabled when MCP schemas >10% of context window (>85% token reduction) | Responses API `tool_search` (`defer_loading: true`, GPT-5.4+), tail-appending discovered schemas to preserve prefix cache + modular `.agents/skills/` | Not native to DeepSeek API; relies on outer harness or DSML schema encoding |
| **Subagent Context Isolation** | Clean-slate isolated subagents (Explore/Plan) + **Forked subagents** (`subagent_type: 'fork'`) sharing full parent prefix cache; defaults to parent model inheritance | Multi-Agent V1/V2 (`spawn_agent`, `.codex/agents/*.toml`, `/subagents`); separate role configs/models, but prone to rollout fan-out history duplication bugs | Delegated to outer harness (e.g., Claude Code subagents or parallel rollouts in eval harness) |
| **Checkpointing / Rewind** | Automatic snapshots before tool file edits (100 recent checkpoints); `/rewind` decouples code vs. conversation rollback (misses raw Bash & non-forked subagents) | Session `.jsonl` rollouts + ghost snapshots / undo boundaries | None native |
| **Token Counting & Triggers** | Exact API `usage` (`input + cache_read + cache_creation`) + `roughTokenCount` (~3.6 chars/tok); 400k default auto-compact on 1M models; `MAX_CONSECUTIVE_AUTOCOMPACT_FAILURES = 3` | Local heuristic `APPROX_BYTES_PER_TOKEN = 4` (`(bytes+3)/4`) + response telemetry; `effective_context_window_percent` = 95%, default `auto_compact_limit` = 90% of **raw** window | Exact server-side tokenization; 128K (V3.2) → 1M (V4) windows; >80% trigger in V3.2 Search Agent eval; DSA top-$k=2048$ attention budget |
| **Signature Failure Modes** | Rolling cache breakpoint on `role: "system"` (`#111948`); dynamic `git status` prefix bust (`#47107`); skipped thinking post-compact (`#27954`); infinite compact loops (`#51088`); `tool_use` orphan 400s | Raw-vs-usable 94.7% compact delay (`#40095`); 100%-full compact deadlocks (`#29319`, `#44456`); `<command_sessions>` 0% cache hits (`#66208`); 32 KiB silent `AGENTS.md` cut; multi-GB subagent fan-out | Missing `reasoning_content` HTTP 400 across clients (OpenCode `#24190`, `#24722`); `drop_thinking` vs. disk KV-cache invalidation paradox; DSA indexer false-negative blindness; DSML parser glitches |

---

## 1. Claude Code (Anthropic)

### 1.1 Core Context Architecture

Claude Code is built around Anthropic's engineering thesis from [Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) and [Lessons from Building Claude Code: Prompt Caching Is Everything](https://claude.com/blog/lessons-from-building-claude-code-prompt-caching-is-everything): treat the context window as a scarce, attention-degrading resource while treating **strict prefix-cache alignment** as the load-bearing architectural invariant of the entire harness.

#### Message & Transcript Representation
- Active session state is stored as an append-only array of Anthropic Messages API turn objects (`user` and `assistant` roles containing typed content blocks: `text`, `tool_use`, `tool_result`, `thinking`, `redacted_thinking`, `image`, and `document`).
- Sessions are persisted locally as JSONL transcripts under `~/.claude/projects/` (each line recording tool calls, user prompts, assistant replies, and exact API `usage` payloads).

#### Strict Static-to-Dynamic Prompt Layout
Because Anthropic's prompt caching requires exact byte-for-byte prefix matching from token 0, Claude Code enforces a deterministic layered ordering from most static to most volatile:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. Tool Definitions (Built-in + MCP schemas, or deferred ToolSearch)    │ ◀── Breakpoint 1
├─────────────────────────────────────────────────────────────────────────┤
│ 2. Static System Prompt (Core behavior, safety, tool instructions)      │
│    ────── __SYSTEM_PROMPT_DYNAMIC_BOUNDARY__ (internal sentinel) ────── │ ◀── Breakpoint 2 (global scope)
│    Dynamic System Context (OS, environment, dynamic session framing)    │
├─────────────────────────────────────────────────────────────────────────┤
│ 3. Persistent Project Context & Memory                                  │
│    • Org / User ~/.claude/CLAUDE.md + Root CLAUDE.md + CLAUDE.local.md  │
│    • Unscoped .claude/rules/                                            │
│    • Auto Memory: MEMORY.md (first 200 lines / ~25 KB cap)              │ ◀── Breakpoint 3
├─────────────────────────────────────────────────────────────────────────┤
│ 4. Append-Only Conversation History & Dynamic Tail                      │
│    • Prior user/assistant turns, tool_use / tool_result pairs           │
│    • Ephemeral updates injected as <system-reminder> tags inside turns  │
│      (cwd changes, mode switches, path-scoped .claude/rules/,           │
│       lazy subdirectory CLAUDE.md loads, file-edit reminders)           │ ◀── Breakpoint 4 (rolling tail)
└─────────────────────────────────────────────────────────────────────────┘
```

- **Static vs. Dynamic Boundary (`__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__`):** Reverse-engineering and SDK issue investigations revealed that Claude Code splits the system prompt internally via an undocumented sentinel string (`__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__`). Everything above the boundary receives global-scope prefix caching (`cacheScope: "global"`), while dynamic runtime data sits below it.
- **Dynamic Updates as Messages, Not Header Edits:** Rather than mutating the top-level system prompt when the working directory changes, Plan Mode toggles, or a subdirectory `CLAUDE.md` / path-scoped `.claude/rules/` file becomes relevant, Claude Code injects `<system-reminder>` blocks into subsequent user/tool messages so the static prefix remains untouched.
- **Working vs. Persistent Context:**
  - *Working context:* Active message array, tool results, transient `<system-reminder>` notices, in-flight thinking blocks.
  - *Persistent context:* Human-authored `CLAUDE.md` hierarchy + `.claude/rules/` (re-injected on startup and post-compaction), Claude-authored cross-session Auto Memory (`MEMORY.md`, loaded up to 200 lines / ~25 KB per [Claude Code Memory Docs](https://code.claude.com/docs/en/memory)), externalized task/plan artifacts, and Git commits.

---

### 1.2 Context Management Mechanisms & Tools

Claude Code implements a **6-layer progressive context management pipeline** (documented across Anthropic's API/CLI docs and reverse-engineered client module analyses of `src/services/compact/`), escalating from zero-LLM deterministic pruning to full semantic summarization and emergency recovery:

#### Layer 0: Per-Tool Output Capping & Disk Spilling
- Large outputs from `Bash`, `Read`, `Grep`, or `MCP` tools are capped inline (general character caps around **30,000–50,000 characters** depending on tool and version; Bash controlled via `BASH_MAX_OUTPUT_LENGTH` / `bashOutputMaxChars`).
- **MCP Caps:** MCP tool responses trigger warnings above **10,000 tokens** and hard-cap at **25,000 tokens** by default (`MAX_MCP_OUTPUT_TOKENS` override; individual MCP tools can declare `anthropic/maxResultSizeChars` up to 500,000 chars).
- **Disk Spilling (`tool-results`):** Instead of irreversibly destroying oversized outputs, Claude Code persists the full raw payload to a local temporary file (e.g., under `.claude/tool-results/`) and returns a truncated inline preview plus a notice: `"Output too large. Full output saved to: [path]"`.
- **Line-Length Cap:** Individual lines exceeding **2,000 characters** (e.g., minified JS/JSON blobs) have historically been truncated by internal file-reading parsers.

#### Layer 1: History Snipping (`snipCompact`)
- *(Observed in client bundle analyses; feature-flagged via `HISTORY_SNIP`.)* A lightweight early defense that drops or trims older low-value history spans to shed headroom before heavier interventions fire.

#### Layer 2: Micro-Compaction (`microCompact.ts`) & Server-Side Context Editing
- **Purpose:** Reclaim tokens every turn from bulky, stale tool outputs *without* calling an LLM to summarize. Targets core I/O tools (`Read`, `Bash`, `Grep`, `Glob`, `WebFetch`, `Edit`, `Write`).
- **Dual-Path Cache-Aware Execution *(client architecture analyses)*:**
  - **Path A — Cold Cache / Time-Based (`timeBasedMCConfig.ts`):** If elapsed idle time since the last assistant turn exceeds `GAP_THRESHOLD` (indicating the server-side 5m or 1h prompt cache TTL has expired), `microCompact` mutates local history directly—replacing old tool-result bodies with `CLEARED_MESSAGE` (`[Old tool result content cleared]`) while retaining the most recent `KEEP_RECENT` (~5) tool results.
  - **Path B — Hot Cache (`cache_edits`):** When the session is active and the KV cache is warm, mutating historical messages locally would bust the prefix cache. Instead, `microCompact` tags historical tool results via `cache_reference` and emits server-side `cache_edits` deletion instructions so Anthropic's backend excises stale tool outputs *in place* while preserving cache warmth.
- **Public API Primitives ([Context Editing Docs](https://platform.claude.com/docs/en/build-with-claude/context-editing), beta `context-management-2025-06-27`):**
  - `clear_tool_uses_20250919`: Server-side pruning of old `tool_use`/`tool_result` pairs once `input_tokens` crosses `trigger`, preserving `keep` recent tool uses, respecting `clear_at_least` and `exclude_tools`.
  - `clear_thinking_20251015`: Server-side clearing of older extended thinking blocks while keeping recent thinking turns (`keep: "all"` or N turns).

#### Layer 3: Staged Context Folding (`contextCollapse`)
- *(Observed in client architecture analyses of advanced builds.)* Rather than waiting for a cliff-edge full compaction, `contextCollapse` stages and commits progressive history folds near high utilization (~90% commit threshold, ~92–95% blocking/secondary sweeps), flattening older logical work phases (e.g., completed debugging loops) into a sawtooth token curve before full compaction triggers.

#### Layer 4: Auto-Compact, Session Memory, & Native API Compaction
- **Incremental Session Memory (`sessionMemoryCompact.ts`):** Runs an asynchronous background memory-maintenance plane (updating incrementally after ~10k initial tokens and ≥5k token deltas + tool-call counts) so durable working notes already exist before an overflow occurs.
- **Cache-Safe Forked Same-Model Compaction (`autoCompact.ts` / `/compact`):**
  - Rather than switching to a separate "cheaper" model (which would miss the cache and pay 100% full prefill on the entire history), Claude Code runs compaction via a forked call (`runForkedAgent()` with `CacheSafeParams`) using the **exact same model, system prompt bytes, tool schemas, and message prefix**. The entire conversation history registers a **cache hit**, paying uncached input rates *only* for the appended compaction prompt.
  - Generates a **structured multi-section summary** covering: (1) Primary Request and Intent, (2) Key Technical Concepts, (3) Files and Code Sections, (4) Errors and Fixes, (5) Problem Solving, (6) All User Messages, (7) Pending Tasks, (8) Current Work, and (9) Optional Next Step.
- **Post-Compact Rehydration:** Immediately after swapping history for the summary, Claude Code rebuilds operational state by re-injecting `CLAUDE.md`, Auto Memory (`MEMORY.md`), active skills/plans, and the **most recently read source files** (reported in client analyses as capped at **~50,000 tokens total** and **~5,000 tokens per file**).
- **Server-Side API Compaction ([Compaction Docs](https://platform.claude.com/docs/en/build-with-claude/compaction)):** Beta headers `compact-2026-01-12` (`compact_20260112`) and later `compact-2026-09-04` (adding preserved-thinking support) allow the API server itself to replace older turns with a signed compaction summary block.
- **Manual User Controls:** `/compact [optional focus instructions]`, `/autocompact [threshold]`, `/context` (visual token breakdown by system/tools/MCP/memory/messages), `/clear` (full wipe).

#### Layer 5: Reactive Emergency Compaction (`reactiveCompact.ts`) & Circuit Breaker
- If an unexpectedly massive turn or tool payload triggers an upstream **HTTP 413 (`Prompt is too long`)** before proactive `autoCompact` ran, `reactiveCompact` catches the error mid-turn, aggressively compacts history, and retries automatically.
- Protected by a hardcoded circuit breaker (`MAX_CONSECUTIVE_AUTOCOMPACT_FAILURES = 3` in client source analyses): after 3 consecutive compaction failures, auto-compaction disables itself for the session to halt runaway retry loops and API burn.

#### Prompt Caching Strategy
- Places up to 4 explicit `cache_control: { type: "ephemeral" }` breakpoints at structural boundaries (tools, system prompt, project context, rolling history tail).
- Default TTL is **5 minutes**; **1-hour (`1h`) TTL** exists (`promptCache1hAllowlist` / `tengu_prompt_cache_1h_config`) but is gated by Anthropic server-side feature flags.
- **Four Iron Rules** (from [Thariq Shihipar's blog post](https://claude.com/blog/lessons-from-building-claude-code-prompt-caching-is-everything)): (1) Order static → dynamic; (2) Never add/remove/reorder tool schemas mid-session (use deferred stubs or mode transitions); (3) Never switch models mid-session inside the main loop (delegate to subagents instead); (4) Append state updates as messages, never prefix mutations.

#### Deferred Tool Loading (`ToolSearch` / `MCPSearch`)
- Detailed in [Introducing Advanced Tool Use](https://www.anthropic.com/engineering/advanced-tool-use) and [Tool Search Tool Docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool).
- When configured MCP tool definitions exceed **10% of the context window**, Claude Code automatically activates `ToolSearch` (`defer_loading: true`).
- Only lightweight names/search index (`MCPSearch`) load upfront; Claude searches by keyword on demand and expands only the 3–5 needed schemas into the active turn—cutting tool-definition overhead by **>85%** while improving tool-selection accuracy.

#### Subagent Isolation vs. Forked Subagents
- Per [Create Custom Subagents](https://code.claude.com/docs/en/create-custom-subagents):
  - **Isolated Subagents (default — e.g., `Explore`, `Plan`, custom agents):** Start with a clean context window containing only the subagent system prompt, delegated task prompt, `CLAUDE.md`, and git snapshot. Prevents verbose exploration from polluting the main thread, at the cost of a cold cache prefix.
  - **Forked Subagents (`subagent_type: 'fork'` / `/subtask`):** Inherit the entire parent system prompt, tools, and conversation history—instantly **reusing the parent's warm prompt cache** for fast, low-cost parallel branches.
  - **Model Inheritance:** Earlier builds frequently defaulted helper subagents to Haiku; newer versions default subagent frontmatter to **inherit** the main session model (requiring explicit `CLAUDE_CODE_SUBAGENT_MODEL=haiku` or frontmatter `model: haiku` to downgrade).

#### Checkpointing & `/rewind`
- Per [Checkpointing Docs](https://code.claude.com/docs/en/checkpointing), Claude Code automatically snapshots files before every turn modifying code via built-in file tools (`Write`, `Edit`, `NotebookEdit`), retaining the **100 most recent checkpoints** per session.
- `/rewind` (or double `Esc`) decouples state rollback into three modes: **Restore code & conversation**, **Restore conversation only**, or **Restore code only**.
- *Blindspots:* Does **not** track file mutations made via raw `Bash` commands (e.g., `sed -i`, scripts) or non-forked subagent edits.

#### Extended & Interleaved Thinking Retention vs. Dropping
- Thinking blocks (`thinking` and `redacted_thinking`) are cryptographically bound/immutable; modifying or partially truncating them triggers HTTP 400 validation errors.
- Standard compaction drops older thinking blocks and replaces the history with a summary.
- With **preserved thinking** (`compact-2026-09-04` / `clear_thinking_20251015`), the API verifies that retained thinking blocks match the exact prior context prefix; manual history edits that leave orphaned thinking blocks require stripping them or setting `prefix_mismatch_behavior: "drop_block"`.

---

### 1.3 Trigger Logic & Budgets

- **Exact Token Accounting:** Derived from the last API response's `usage` object:
  $$\text{Active Context Tokens} = \text{input\_tokens} + \text{cache\_read\_input\_tokens} + \text{cache\_creation\_input\_tokens}$$
  *(In long sessions, `cache_read_input_tokens` routinely represents >95–98% of processed input volume.)*
- **Local Estimation Fallback:** Client-side heuristic (`roughTokenCount`) approximates ~3.5–4 chars/token for prose and ~3 chars/token for code (note: newer Claude 4.7+ tokenizers emit ~30% more tokens for identical text vs. legacy models, shifting effective density).
- **Thresholds & Safety Buffers:**
  - Reserved completion/compaction headroom (`AUTOCOMPACT_BUFFER_TOKENS`) has shifted across releases (commonly ~13K buffer tokens alongside 33K–45K total output+compaction safety margins; default output cap `CLAUDE_CODE_MAX_OUTPUT_TOKENS` ~32,000, configurable up to 64k+).
  - **Quality-Preserving 400K Default on 1M Windows:** On 1M-token context models, Claude Code intentionally defaults its auto-compact trigger to **400,000 tokens (~40% utilization)** rather than 95% to prevent long-context attention degradation ("context rot") and runaway cost. Overridable via `/autocompact <limit>` or `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE`.

---

### 1.4 Known Bugs, Failure Modes & Real-World Issues

| Category | Verified Issue(s) / Evidence | Mechanism & Impact |
| :--- | :--- | :--- |
| **Compaction Partial Cache Miss** | [`anthropics/claude-code#105535`](https://github.com/anthropics/claude-code/issues/105535) | Compaction requests only read the prompt cache up to the *last summarized assistant message*; recent large `tool_result` blocks after that point are billed as uncached input despite sitting warm in the main thread's cache. |
| **Silent Cache Zeroing via System Role** | [`anthropics/claude-code#111948`](https://github.com/anthropics/claude-code/issues/111948) | In v2.1.329, a rolling `cache_control` breakpoint landing on a `role: "system"` message inside `messages[]` silently resulted in `cache_creation_input_tokens: 0`, billing the entire session uncached. |
| **Prefix Cache Busting (Git / Resume / SDK)** | [`anthropics/claude-code#47107`](https://github.com/anthropics/claude-code/issues/47107); resume regressions (`#34629`, `#27048`); SDK boundary bugs | Dynamic `git status` injection into the startup prefix (`includeGitInstructions`) constantly mutated the prefix unless `CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS=1` was set. Similarly, `--resume` shifted attachment/MCP block positions (20x cost spikes), and SDK users unaware of undocumented `__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__` suffered 6x–12x cache write multipliers. |
| **Auto-Compact Failure → Hard Crash** | [`anthropics/claude-code#46348`](https://github.com/anthropics/claude-code/issues/46348), [`#66144`](https://github.com/anthropics/claude-code/issues/66144) | Auto-compact fails to trigger under rapid codebase/tool ingestion or hardcoded threshold desyncs, letting context hit 100% and halting with unrecoverable `Prompt is too long` (even manual `/compact` then fails due to zero headroom). |
| **Infinite Compaction Loops** | [`anthropics/claude-code#6315`](https://github.com/anthropics/claude-code/issues/6315), [`#51088`](https://github.com/anthropics/claude-code/issues/51088) | Post-compaction state, volatile reminders, or immediate large tool re-reads instantly re-cross the compact threshold, causing dozens of consecutive compactions that burn rate limits and tokens. |
| **`tool_use` / `tool_result` Orphan 400s** | Multiple `anthropics/claude-code` issues | Interrupting (`Esc`), network disconnects, hook race conditions, or firing `/compact` mid-tool leaves an assistant `tool_use` without an immediately following `tool_result` block, permanently bricking the session with HTTP 400 until `/rewind` or manual JSONL surgery. |
| **Post-Compaction Skipped Thinking** | [`anthropics/claude-code#27954`](https://github.com/anthropics/claude-code/issues/27954) | Immediately following compaction, the model's *first* response skips generating a `thinking` block, causing shallow pattern-matching that drops nuanced constraints even when present in the summary. |
| **Compaction Amnesia (`CLAUDE.md` / Rules)** | Community reports (`#4017`, `#6354`, `#10006`, `#19471`) | Lossy summarization drops conversational constraints and subdirectory/plugin states; Claude frequently ignores re-injected `CLAUDE.md` rules buried in a freshly compacted prompt. |
| **Tool-Result Blindness & Silent Line Clipping** | Community / GitHub issue reports | When outputs spill to `.claude/tool-results/`, Claude often treats the truncated preview as complete instead of reading the spilled file. Separately, single lines >2,000 chars suffered silent truncation in internal readers. |

---

### 1.5 Recent Improvements & Design Evolution

1. **Prompt-Cache-Driven Architecture Refactor:** Shifted dynamic updates (git status, cwd, Plan Mode) out of the system prefix into trailing `<system-reminder>` messages; froze mid-session tool schemas; introduced `__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__` and cache-safe forked compaction (`CacheSafeParams`).
2. **Server-Side Context Primitives:** Graduated ad-hoc client pruning into official Anthropic API capabilities (`clear_tool_uses_20250919`, `clear_thinking_20251015`, `compact_20260112`, `compact-2026-09-04` preserved thinking, and `cache_edits` for zero-invalidation micro-compaction).
3. **Tool Search (`defer_loading`) & Subagent Cache Forking:** Eliminated the 30k–55k MCP tool-definition tax via automatic 10%-threshold `MCPSearch` and enabled cache-warm forked subagents.
4. **Proactive Quality Thresholds & Safety Nets:** Added `reactiveCompact` (HTTP 413 catch), `MAX_CONSECUTIVE_AUTOCOMPACT_FAILURES = 3` circuit breaker, incremental `sessionMemory`, Auto Memory (`MEMORY.md`), and lowered default 1M-window auto-compact to **400K tokens** to prioritize reasoning quality over raw fill percentage.

---

## 2. OpenAI Codex (`openai/codex`)

### 2.1 Core Context Architecture

Described in Michael Bolin's engineering deep dive [Unrolling the Codex Agent Loop](https://openai.com/index/unrolling-the-codex-agent-loop/) and implemented in the open-source Rust codebase [`openai/codex`](https://github.com/openai/codex) (`codex-rs/core`), Codex treats the **stateless agent loop** over the OpenAI Responses API as its core abstraction.

#### Message & History Representation
- **Stateless Client-Managed Ledger:** Rather than chaining stateful server-side `previous_response_id` pointers (which couple sessions tightly to server storage and complicate resilience/editing), Codex manages the full history locally inside `ContextManager` (`codex-rs/core/src/context_manager/history.rs`) as a `Vec<ResponseItem>` (Responses API item types: `Message`, `Reasoning`, `FunctionCall`, `FunctionCallOutput`, `LocalShellCall`, `CustomToolCall`, `CustomToolCallOutput`, `WebSearchCall`, `Compaction`).
- Turn boundary helpers (`is_user_turn_boundary`, `is_instruction_turn_boundary`) govern slicing, normalization, and compaction safe points.
- Full session rollouts are persisted locally as `.jsonl` files under `$CODEX_HOME/sessions/`.

#### Prompt Layout & `AGENTS.md` Instruction Hierarchy
Codex assembles each API payload in strict prefix-stable order:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. Base Model Instructions (`instructions`) + Deterministic Tool Schemas│
├─────────────────────────────────────────────────────────────────────────┤
│ 2. `developer` Role Items                                               │
│    • Sandbox & approval permissions policy                              │
│    • Available modular skills (.agents/skills/) & collaboration mode    │
├─────────────────────────────────────────────────────────────────────────┤
│ 3. Initial `user` Role Project & Environment Context                    │
│    • Global ~/.codex/AGENTS.md / AGENTS.override.md (outside 32KiB cap) │
│    • Consolidated cross-session memory_summary.md (if enabled)          │
│    • Root-to-leaf repo AGENTS.md / AGENTS.override.md chain             │
│      (STRICTLY capped cumulatively at `project_doc_max_bytes` = 32 KiB) │
│    • <environment_context> XML block (cwd, shell, OS)                   │
├─────────────────────────────────────────────────────────────────────────┤
│ 4. Append-Only Conversation & Tool-Loop Tail (`Vec<ResponseItem>`)      │
│    • User messages, encrypted Reasoning items, FunctionCall/Output      │
│    • Mid-session state changes (cwd, sandbox, approvals) APPENDED as    │
│      new trailing developer/user items to avoid mutating the prefix!    │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Global vs. Project `AGENTS.md` Budget:** Codex walks from repository root (`.git`) down to CWD; in each directory, `AGENTS.override.md` overrides `AGENTS.md`. Files concatenate root-to-leaf (so deeper rules override root rules), sharing a **single cumulative 32 KiB (`32,768` bytes) cap** (`project_doc_max_bytes`, configurable in `~/.codex/config.toml`). Global `~/.codex/AGENTS.md` sits outside this budget.
- **Two-Phase Cross-Session Memory Consolidation (`codex-rs/core/src/memories/`):** On root session startup, Codex runs an automated background memory pipeline:
  - *Phase 1 (Rollout Extraction):* Scans eligible idle session rollouts from the local state DB, redacts sensitive tokens, and extracts high-signal facts into per-rollout summaries (`rollout_summaries/<slug>.md`).
  - *Phase 2 (Consolidation):* Aggregates raw memories (`raw_memories.md`) and performs an `INIT` or `INCREMENTAL UPDATE` into durable `MEMORY.md` (handbook/keywords) and `memory_summary.md` (dense navigational summary injected into future session prefixes).

---

### 2.2 Context Management Mechanisms & Tools

#### Tool Output Truncation (`truncate.rs` / `output-truncation`)
- Implemented in `codex-rs/core/src/truncate.rs` and `codex-rs/utils/output-truncation/src/lib.rs` via `codex_protocol::protocol::TruncationPolicy`.
- **Policies:** Historically enforced rigid byte/line caps—`TruncationPolicy::Bytes(10_000)` (~10 KiB) and `MODEL_FORMAT_MAX_LINES = 256`—and progressively evolved toward `TruncationPolicy::Tokens(...)` using a 4-byte/token ratio.
- **Middle-Out (Head + Tail) Strategy:** Unlike Claude Code's spill-to-disk approach, Codex keeps a head chunk and a tail chunk while **discarding the middle** and inserting an inline omission marker (e.g., `Warning: truncated output (original token count: N)` / `…N tokens truncated…`). Because full raw output is not spilled to an addressable temp file by default, mid-log data is irreversibly lost unless the agent re-runs a filtered command.

#### Dual-Mode Compaction: Local (`compact.rs`) vs. Remote (`compact_remote.rs`)
Codex supports two distinct compaction paths (manually invocable via `/compact` or triggered automatically at `auto_compact_limit`):

1. **Local Inline Compaction (`codex-rs/core/src/compact.rs`):**
   - `run_inline_auto_compact_task` prompts the model with `SUMMARIZATION_PROMPT` to produce a handoff checkpoint for resuming the task.
   - `build_compaction_replacement_history` reconstructs the replacement `Vec<ResponseItem>` by retaining initial instructions/context, preserving verbatim user messages up to `COMPACT_USER_MESSAGE_MAX_TOKENS` (**`20,000` tokens**), and inserting the handoff summary.
   - If the summarization call itself overflows the context window, local fallback loops trim oldest items before retrying.
2. **Remote Server-Side Compaction (`compact_remote.rs` / `compact_remote_v2.rs` → [`POST /v1/responses/compact`](https://platform.openai.com/docs/guides/compaction)):**
   - Offloads history condensation to OpenAI's server-side compaction endpoint (also configurable server-side via `context_management` + `compact_threshold`).
   - Returns a compact replacement item list containing preserved user/developer structure plus an **opaque, provider-encrypted `CompactionItem` (`encrypted_content`)** carrying compressed latent state and reasoning continuity in far fewer tokens.
   - *Trade-off:* Eliminates client-side summarization prompt engineering and preserves internal hidden reasoning continuity, but is completely opaque to inspection, historically bypassed local `compact_prompt` overrides, and binds the session tightly to OpenAI's backend/key version.

#### Prompt Caching & Transport Strategy
- Per OpenAI's [Prompt Caching Guide](https://platform.openai.com/docs/guides/prompt-caching) and [Diagnostics Guide](https://platform.openai.com/docs/guides/prompt-caching/diagnostics):
  - **Automatic Prefix Caching:** Automatically caches identical prefixes ≥1,024 tokens with up to **90–95% input discounts** and reduced TTFT—no explicit cache breakpoints required by default (though newer models like GPT-5.6 added optional `prompt_cache_breakpoint`).
  - **`prompt_cache_key` Shard Routing:** Codex passes a session-anchored `prompt_cache_key` so consecutive stateless turns route to the same backend cache cluster.
  - **Persistent WebSocket Mode:** Responses API WebSocket support (`/v1/responses`) eliminates per-turn HTTP/TLS setup overhead, enables connection-scoped prefix caching, and supports parallel path multiplexing via `stream_id`.
  - **Append-Only Cache Hygiene:** Mid-session changes to approvals, sandbox mode, or working directory are appended as new trailing messages rather than rewriting earlier `developer`/`user` items.

#### Deferred Tool Loading (`tool_search`)
- Per OpenAI's [Tool Search Guide](https://platform.openai.com/docs/guides/tools-tool-search) (GPT-5.4+ Responses API), tools and MCP servers marked `defer_loading: true` expose only lightweight names/namespaces initially.
- **Cache-Safe Injection:** When the model invokes `tool_search`, dynamically discovered schemas are appended at the **end** of the context window rather than inserted into the top-level tool declaration prefix—preserving prefix cache hits.

#### Multi-Agent Orchestration & Isolation
- Codex implements Multi-Agent V1/V2 (`spawn_agent`, role configs in `~/.codex/agents/*.toml` or `.codex/agents/*.toml`, CLI `/subagents`), enabling parallel delegation with distinct model profiles, reasoning efforts, and sandbox permissions.
- Rollbacks and state tracking rely on `.jsonl` session rollouts and ghost snapshot boundaries under `$CODEX_HOME/sessions/`.

#### Reasoning Token Handling (`encrypted_content`)
- In stateless mode (`store: false`), reasoning models return internal chain-of-thought as opaque `encrypted_content` blocks inside `Reasoning` items.
- Codex must echo these exact `encrypted_content` items back verbatim in chronological order on subsequent turns so the model retains reasoning continuity without exposing raw CoT text. Because encryption keys are model- and provider-specific, switching models mid-thread or replaying across key rotations breaks continuity (`invalid_encrypted_content`).

---

### 2.3 Trigger Logic & Budgets

- **Fast Byte-Division Token Estimation:** Instead of running heavy BPE tokenization on every hot-loop check, `codex-rs` uses a lightweight local constant (`APPROX_BYTES_PER_TOKEN = 4`):
  $$\text{approx\_token\_count}(\text{text}) = \left\lfloor \frac{\text{utf8\_bytes} + 3}{4} \right\rfloor = \lceil \text{utf8\_bytes} / 4 \rceil$$
  via `approx_token_count`, `approx_bytes_for_tokens`, and `approx_tokens_from_byte_count`, paired with upstream API `token_count` telemetry events.
- **Effective Window vs. Auto-Compact Trigger:**
  - Model catalog entries (`models_cache.json`) specify a raw `context_window` and `effective_context_window_percent` (typically **95%**—e.g., `272,000 × 0.95 = 258,400` or `372,000 × 0.95 = 353,400` usable tokens).
  - Default `auto_compact_limit` triggers at **~90% of the raw catalog window** (overridable in `config.toml` via `model_auto_compact_token_limit` and `model_context_window`). Because 90% of the *raw* window equals **94.7% of the 95% usable window**, this leaves razor-thin headroom (just ~5.3% of usable capacity) before hitting hard overflow!

---

### 2.4 Known Bugs, Failure Modes & Real-World Issues

| Category | Verified Issue(s) / Evidence | Mechanism & Impact |
| :--- | :--- | :--- |
| **Raw vs. Usable Threshold Miscalculation** | [`openai/codex#40095`](https://github.com/openai/codex/issues/40095) | Default auto-compaction calculates 90% of the *raw* catalog window instead of the 95% *usable* window, delaying compaction until **94.7% of usable capacity** and burning excessive tokens in heavy tool loops before firing. |
| **100%-Full Compaction Deadlocks** | [`openai/codex#29319`](https://github.com/openai/codex/issues/29319), [`#44456`](https://github.com/openai/codex/issues/44456), `#10823` | When a thread reaches 100% capacity (e.g., 258k/258k tokens), auto-compaction or remote compaction attempts to run with zero headroom and aborts with `"Your input exceeds the context window"`, leaving the entire thread permanently unrecoverable. |
| **Remote Compact Reliability Failures** | [`openai/codex#21343`](https://github.com/openai/codex/issues/21343) | High failure rates (users reporting up to ~80% failures in affected builds) on remote `/responses/compact` backend calls causing stream disconnections and aborted compaction turns. |
| **Catastrophic Prompt Cache Misses** | [`openai/codex#66208`](https://github.com/openai/codex/issues/66208), [`#35925`](https://github.com/openai/codex/issues/35925), [`#67053`](https://github.com/openai/codex/issues/67053), [`#35300`](https://github.com/openai/codex/issues/35300), [`#43615`](https://github.com/openai/codex/issues/43615) | (1) Dynamic `<command_sessions>` world-state injections busted prefixes causing repeated `cached_tokens=0` (`#66208`); (2) Silent mid-loop pruning/compaction caused 94% of a $210 session's uncached spend (`#35925`); (3) 99.1% cache miss regression exhausted 5-hour quotas in 13 minutes (`#67053`); (4) Missing `prompt_cache_breakpoint` emission for GPT-5.6 (`#35300`); (5) Mis-hashed `prompt_cache_key` (per-turn vs. session-scoped) breaking shard affinity; (6) Cache hit rate hidden from CLI status line (`#43615`). |
| **Compaction Amnesia & Re-Read Loops** | `#25394`, `#4123` (GitHub & OpenAI community reports) | Compaction drops the last 2–3 recent turns, exact stack traces, or active file paths while keeping stale early context—causing agents to loop infinitely re-reading files or re-running web searches just compacted away. |
| **Silent `AGENTS.md` Truncation** | `openai/codex` docs & GitHub reports | Cumulative 32 KiB `project_doc_max_bytes` silently slices mid-text and drops deeper subdirectory `AGENTS.md` files with no obvious in-prompt error, causing package-specific rules to vanish silently. |
| **Middle-Out Diagnostic Loss** | `openai/codex` truncation issues | Head+tail truncation (`Bytes(10_000)` / 256 lines) drops compiler errors and failing assertions that land in the middle of large test/build logs, without spilling the full log to a temp file for offset inspection. |
| **Multi-Agent V2 History Fan-Out Bloat** | `openai/codex` Multi-Agent V2 GitHub issues | Spawning parallel subagents after long compacted sessions duplicates massive parent compaction records and inline artifacts into *every* child `.jsonl` rollout, amplifying disk/RAM usage into gigabytes and freezing clients. |
| **`call_id` Mismatches & `invalid_encrypted_content`** | `openai/codex` & Responses API issues | Parallel tool call races or compaction dropping pending `call_id`s trigger `400 No tool output found for function call`. Key rotations, model switches, or corrupt `.jsonl` rows trigger `invalid_encrypted_content`, requiring manual rollout JSONL editing. |

---

### 2.5 Recent Improvements & Design Evolution

1. **Byte/Line Caps → Token-Aware Truncation:** Migrated tool output capping from rigid `Bytes(10_000)` / `256` lines toward `TruncationPolicy::Tokens`.
2. **Local Summarization → Opaque Remote Compaction:** Added `/v1/responses/compact` (`compact_remote.rs` / `compact_remote_v2.rs`) to preserve internal reasoning state across long multi-hour refactors via encrypted compaction items.
3. **HTTP SSE → Persistent WebSockets + `tool_search`:** Added persistent WebSocket connections (`stream_id` multiplexing), prompt-cache diagnostics (`comparison_response_id`), and cache-preserving tail-appended deferred tool loading (`defer_loading: true`).
4. **Stateless Sessions → Two-Phase Background Memory:** Introduced Phase 1 rollout extraction + Phase 2 consolidation (`MEMORY.md` + `memory_summary.md`) to bridge knowledge across separate Codex threads.

---

## 3. DeepSeek Harness Ecosystem (DeepSeek-V3.2 / R1 / V4)

### 3.1 Core Context Architecture

DeepSeek represents a fundamentally different architectural layer from Claude Code and Codex CLI: **DeepSeek does not ship a proprietary terminal coding CLI harness**. Instead, its context-management "harness" is co-designed across **model architecture, serialization protocol, server-side disk caching, and research evaluation harnesses** (documented in [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (`arXiv:2512.02556`)](https://arxiv.org/abs/2512.02556), [`encoding_dsv32.py`](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/encoding/encoding_dsv32.py), and the [DeepSeek API Documentation](https://api-docs.deepseek.com/guides/thinking_mode)).

#### Layer 1: Model-Native Attention & KV Compression
DeepSeek attacks context bloat *inside the Transformer itself*, dramatically lowering the cost of keeping long tool trajectories in context:
- **Multi-Head Latent Attention (MLA)** (V2/V3/R1/V3.2): Projects Keys and Values into a low-dimensional joint latent vector, slashing KV-cache VRAM footprint vs. standard MHA/GQA.
- **DeepSeek Sparse Attention (DSA)** (V3.2, `arXiv:2512.02556`): Layered atop MLA, DSA adds an FP8-optimized **Lightning Indexer** that scores every preceding token against the current query and selects a fixed fine-grained **top-$k$ token budget ($k = 2048$)** for core attention—reducing attention complexity from $O(L^2)$ to $O(L \cdot k)$ and cutting 128K long-context inference costs by 50–75%.
- **Hybrid Compressed Attention (HCA)** (DeepSeek-V4 Pro / Flash, 2026): Evolves MLA/DSA to support native **1,000,000-token** context windows affordably, alongside granular thinking effort controls (`low`, `high`, `max`).

#### Layer 2: Protocol & Serialization Harness (`encoding_dsv32.py`)
Because V3.2 unified **interleaved thinking + structured tool calling**, DeepSeek abandoned brittle Jinja chat templates and shipped an explicit Python encoder/decoder module ([`encoding_dsv32.py`](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/encoding/encoding_dsv32.py)) as its canonical message harness:
- **Message Schema:** OpenAI-style `messages[]` extended with an explicit `reasoning_content` field on `assistant` messages alongside `content` (which may legitimately be empty `""` during intermediate tool-call steps) and `tool_calls`, followed by `role: "tool"` observation messages.
- **DeepSeek Structured Model Language (DSML):** Tools and invocations are serialized via XML-like special tokens rather than raw JSON fences:
  ```xml
  <｜DSML｜function_calls>
  <｜DSML｜invoke name="function_name">
  <｜DSML｜parameter name="arg_name" string="true">value</｜DSML｜parameter>
  </｜DSML｜invoke>
  </｜DSML｜function_calls>
  ```
- **API Compatibility Harnesses:** DeepSeek operates both an OpenAI-compatible endpoint (`/chat/completions`) and a **native Anthropic-compatible endpoint** ([`https://api.deepseek.com/anthropic`](https://api-docs.deepseek.com/guides/anthropic_api)) explicitly engineered so **Claude Code** can drive DeepSeek models (mapping `claude-opus*` → `deepseek-v4-pro`, `claude-sonnet`/`haiku` → `deepseek-flash`, supporting `[1m]` windows and Claude Code's client-side compaction/truncation harness).

---

### 3.2 Context Management Mechanisms & Tools

#### 1. Thinking Context Management ("Thinking in Tool-Use") — V3.2's Core Innovation
Earlier reasoning models (DeepSeek-R1 and V3.1) dropped `<think>...</think>` tokens after *every* assistant generation. In multi-step coding or search loops, this caused a severe **Re-Reasoning Penalty**: after every single tool output, the model had to burn thousands of tokens re-deriving its prior plan and hypotheses from scratch.

DeepSeek-V3.2 (`arXiv:2512.02556`, Section 3.2) solved this via **Turn-Scoped Thinking Context Management**, implemented directly in `encoding_dsv32.py` (`encode_messages(..., drop_thinking=True)`):

```text
User Message 1 ("Fix failing auth test")
  ├─ Assistant Step 1: <think>Plan A...</think> + tool_call(read_file)    ◀── RETAINED during Turn 1 loop
  ├─ Tool Result 1:    [file contents]                                    ◀── RETAINED permanently
  ├─ Assistant Step 2: <think>Analyze bug...</think> + tool_call(edit)    ◀── RETAINED during Turn 1 loop
  ├─ Tool Result 2:    [edit ok]                                          ◀── RETAINED permanently
  └─ Assistant Final:  <think>Verify...</think> + "Fixed auth bug."       ◀── Retained until next user turn
──────────────────────────────────────────────────────────────────────────
User Message 2 ("Now add rate limiting")  ◀── find_last_user_index(messages)
  └─ drop_thinking_messages() STRIPS all <think>/reasoning_content from
     Assistant Steps BEFORE User Message 2, while KEEPING all tool_calls,
     tool results, and final assistant text!
```

- **Strict API Contract ([Thinking Mode Guide](https://api-docs.deepseek.com/guides/thinking_mode)):**
  - *Within an active tool-calling turn:* All prior assistant `reasoning_content` blocks MUST be echoed back verbatim alongside `tool_calls`. Omitting them causes an immediate **HTTP 400 Bad Request**.
  - *Across a new user turn:* Historical `reasoning_content` before the latest user message should be cleared/dropped (and in pure non-tool chat, the API ignores historical `reasoning_content` even if echoed).

#### 2. Test-Time Agentic Context Management: Zero-LLM `Discard-all` vs. `Summary`
In Section 4.4 of [`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556) (*"Context Management of Search Agent"*), DeepSeek showed that even with a 128K context window, long-horizon search trajectories prematurely overflow and truncate reasoning. Triggered whenever token consumption exceeds **80% of the context window**, DeepSeek evaluated three simple test-time harness policies on **BrowseComp**:

| Context Management Strategy (>80% Window Trigger) | Mechanism | BrowseComp Accuracy (Pass@1) | Efficiency / Step Dynamics |
| :--- | :--- | :---: | :--- |
| **Baseline (None)** | No intervention; trajectory truncates at 128K limit | **51.4%** | Premature termination |
| **Summary** | LLM summarizes overflowed trajectory and restarts rollout | **60.2%** | Extends avg depth up to ~364 steps, but lower sample efficiency & extra summarization cost |
| **Discard-75%** | Deterministically drops the first 75% of tool-call history | *(Intermediate — plotted in Fig. 6 of paper; exact scalar not tabulated in text)* | Partial recovery without LLM summary |
| **Discard-all** | Deterministically resets context by discarding **all** previous tool-call history (fresh context reset) | **67.6%** | **Highest accuracy (+16.2 pts over baseline, +7.4 pts over Summary)**; matches heavy `Parallel-fewest-step` scaling with far fewer total steps and **zero LLM summarization overhead** |

> **Research Significance:** DeepSeek's empirical result challenges the industry assumption that LLM summarization is always superior to hard pruning. On open-ended search trajectories where accumulated tool noise causes severe context rot, **a clean-slate deterministic reset (`Discard-all`) outperformed LLM summarization by +7.4 percentage points** with zero auxiliary LLM calls.

#### 3. Automatic Context Caching on Disk
Per the [DeepSeek Context Caching Guide](https://api-docs.deepseek.com/guides/kv_cache):
- **Zero-Config Distributed Disk Cache:** Unlike Anthropic's explicit `cache_control` breakpoints, DeepSeek automatically persists prefix KV blocks to distributed disk arrays in **64-token granularity units**, matching strictly left-to-right from token 0.
- **Extreme Economics:** Cache hits receive a **~90–98% discount** over cache misses (e.g., on DeepSeek-Flash tiers: ~$0.003–0.006/1M hit vs. ~$0.15–0.30/1M miss, with 50% off-peak reductions), turning multi-turn $O(n^2)$ agent prefill costs into near-$O(n)$ linear scaling *provided the prefix remains byte-identical*.

#### 4. Missing Harness Primitives (Delegated Outward)
Because DeepSeek focuses on model+protocol+cache infrastructure, its native stack has **no built-in**: per-tool micro-compaction (`microCompact` / `clear_tool_uses`), disk-spilled tool truncation, native `ToolSearch` deferred loading, file checkpointing/`/rewind`, or `CLAUDE.md`/`AGENTS.md` loaders. In production coding workflows, users supply these via an outer harness (e.g., Claude Code pointed at `api.deepseek.com/anthropic`, OpenCode, Cline, or custom SWE-agent harnesses).

---

### 3.3 Trigger Logic & Budgets

- **Context Ceilings:** 128K tokens in DeepSeek-V3.2; expanded to **1M tokens** in DeepSeek-V4 Pro/Flash (usable in Claude Code via `[1m]` model suffixes and `CLAUDE_CODE_AUTO_COMPACT_WINDOW=786432`).
- **Harness Reset Trigger:** **>80% of context window** in V3.2's search-agent harness (`Summary` / `Discard-75%` / `Discard-all`).
- **Thinking Eviction Trigger:** Deterministic structural boundary—`find_last_user_index(messages)` in `encoding_dsv32.py` (`drop_thinking=True`).
- **Model-Internal Attention Budget:** Fixed top-$k = 2048$ selected tokens per query in V3.2's DSA Lightning Indexer.
- **Reasoning Budget Control (V4):** Configurable `reasoning_effort` / `output_config` (`low`, `high`, `max`; mapped from `CLAUDE_CODE_EFFORT_LEVEL` on the Anthropic endpoint).

---

### 3.4 Known Bugs, Failure Modes & Real-World Issues

| Category | Verified Issue(s) / Evidence | Mechanism & Impact |
| :--- | :--- | :--- |
| **`reasoning_content` Round-Trip HTTP 400s** | [`anomalyco/opencode#24190`](https://github.com/anomalyco/opencode/issues/24190), [`#24722`](https://github.com/anomalyco/opencode/issues/24722), [`#25311`](https://github.com/anomalyco/opencode/issues/25311); LiteLLM & n8n issues | Generic OpenAI-compatible SDKs and agent wrappers normalize assistant messages to `{role, content, tool_calls}` and silently strip `reasoning_content`. DeepSeek immediately rejects multi-turn tool loops with `400 Bad Request: The reasoning_content in the thinking mode must be passed back to the API`. |
| **`drop_thinking` vs. Disk KV-Cache Invalidation Paradox** | DeepSeek KV Cache docs + vLLM / `encoding_dsv32.py` mechanics | While keeping `reasoning_content` *within* a tool loop preserves 100% append-only disk cache hits, stripping `reasoning_content` via `drop_thinking=True` when a *new user message* arrives mutates historical assistant tokens—shifting all subsequent 64-token blocks and **invalidating the disk prefix cache from that turn onward**. |
| **DSA Sparse Attention "Index-Selection Blindness"** | [`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556) & sparse-attention evaluations | The FP8 Lightning Indexer acts as a hard gatekeeper (top-$k=2048$). If it under-scores a critical "needle" token in a 128K+ context, core attention is physically barred from attending to it—producing silent false-negative forgetting despite the token sitting in context. Additionally, scanning the full cache per layer adds decode latency, and MLA latent caches still hit GPU VRAM ceilings. |
| **Self-Hosted Serving & DSML Parser Glitches** | vLLM & SGLang issue trackers | Self-hosted deployments (`--reasoning-parser deepseek-v32` / `deepseek_v41`) suffered tool-call parsing bugs: misclassifying standard assistant text as `reasoning_content`, DSML tag leakage, and rejecting effort strings (`"medium"`, `"minimal"`) with HTTP 400s. |
| **Anthropic-Compatibility Endpoint Quirks** | [DeepSeek Anthropic API Docs](https://api-docs.deepseek.com/guides/anthropic_api) & Claude Code community reports | Silent model name aliasing (`claude-opus*` → `deepseek-v4-pro`); `ANTHROPIC_AUTH_TOKEN` vs `ANTHROPIC_API_KEY` header mismatches (401/403); premature local Claude Code compaction unless `CLAUDE_CODE_AUTO_COMPACT_WINDOW` is overridden; translation edge cases around Anthropic-specific blocks like `mcp_tool_use`. |
| **Severe Harness Sensitivity on SWE/Terminal Benchmarks** | SWE-bench / Terminal-Bench evaluations | Because DeepSeek lacks a bundled coding harness, pairing V3.2 with minimalist harnesses (e.g., `mini-swe-agent`) without truncation or compaction causes a large fraction of long-horizon runs to fail purely from 128K context overflow. |

---

### 3.5 Recent Improvements & Design Evolution

1. **R1 → V3.1 (Siloed Reasoning & Re-Reasoning Penalty):** Early R1 excelled at pure RL reasoning but struggled to interleave CoT with tools; dropping `<think>` every turn forced redundant re-planning on every tool result.
2. **V3.2 (`arXiv:2512.02556`, Dec 2025 — Agentic Co-Design):** Trained across >1,800 synthetic environments and 85,000+ multi-step agent instructions; introduced **DSA** (cutting 128K cost 50–75%), **Thinking in Tool-Use** (`encoding_dsv32.py` turn-scoped retention), and empirically validated **zero-LLM `Discard-all`** context resets (+16.2% BrowseComp over baseline).
3. **V4 Pro / Flash (2026 — 1M Context & Native Harness Interop):** Upgraded attention to **Hybrid Compressed Attention (HCA)** unlocking 1M tokens, added granular `reasoning_effort` controls (`low`/`high`/`max`), and shipped a production **Anthropic-compatible endpoint** (`api.deepseek.com/anthropic`) with automatic disk caching to plug directly into mature harnesses like Claude Code.

---

## 4. Synthesis: Key Inspirations & Lessons for a Universal, Non-Hardcoded, No-Separate-LLM Context Architecture

Synthesizing the engineering successes and real-world bug postmortems across all three frontier systems yields **seven foundational design principles** for a universal, model-agnostic, zero-separate-LLM context architecture:

### Lesson 1: Make Prefix-Cache Stability a Structural Invariant (Append-Only State)
- **What worked:** Both Claude Code ([Prompt Caching Is Everything](https://claude.com/blog/lessons-from-building-claude-code-prompt-caching-is-everything)) and OpenAI Codex ([Unrolling the Codex Agent Loop](https://openai.com/index/unrolling-the-codex-agent-loop/)) discovered that agent economics collapse without >85–95% prefix cache hit rates. Both converged independently on **append-only tail state deltas**—emitting cwd, permission, mode, and environment changes as trailing messages rather than mutating the top-level prefix.
- **What broke:** Dynamic `git status` in prefixes (`claude-code#47107`), `<command_sessions>` world-state mutations (`codex#66208`), rolling cache breakpoints landing on invalid roles (`claude-code#111948`), and `drop_thinking` rewriting past assistant turns on DeepSeek's 64-token disk cache.
- **Universal Design Rule:** Partition every prompt cleanly into `(Immutable Static Prefix) ∥ (Stable Project Context) ∥ (Append-Only Event Stream)`. Treat prefix mutation as a prohibited operation except at explicit reset/compaction boundaries, and **instrument live cache-hit telemetry** (solving `codex#43615`) to surface regressions immediately.

### Lesson 2: Eliminate the "Separate Summarizer LLM" — Use Progressive Zero-LLM Reclamation + Same-Model Cache-Safe Forks or Hard Resets
All three harnesses collectively dismantle the old pattern of spinning up a separate small LLM (e.g., Haiku/GPT-4o-mini) to summarize full history:
1. **Tier 1 (Zero-LLM, Lossless): Spill-to-Disk + Structured Preview (Fixing Both Claude & Codex):** Never use Codex's destructive middle-out truncation alone (which permanently erases mid-log stack traces), and fix Claude Code's "tool-result blindness" by returning a **structured manifest** (head + tail + error/match grep summary + byte/line count + addressable handle/offset tool) rather than a passive file-path string.
2. **Tier 2 (Zero-LLM, Deterministic): Cache-Aware Observation Masking:** Follow Claude Code's `microCompact` dual-path principle—keep the $K$ most recent tool observations intact; when the prefix cache is **cold** (past TTL) or at an explicit pruning boundary, replace older bulky observations with compact typed tombstones referencing their on-disk artifact IDs; when the cache is **hot**, prefer provider-native in-place cache edits (`clear_tool_uses` / `cache_edits`) or defer local mutation until the cache-miss penalty is outweighed by reclaimed context.
3. **Tier 3 (Zero-LLM, Externalized State): DeepSeek's `Discard-all` Reset:** DeepSeek-V3.2 proved that when noisy tool trajectories exceed ~80% capacity, **dropping history completely outperformed LLM summarization by +7.4 points on BrowseComp**. Combine this with durable workspace artifacts (a maintained `STATE.md` / structured task ledger on disk, updated by the main agent during normal turns) so a zero-LLM reset discards raw tool chatter while losing zero durable state.
4. **Tier 4 (Optional Semantic Compaction, Zero Separate Model):** If semantic synthesis *is* ever invoked, follow Claude Code's **same-model cache-safe fork (`CacheSafeParams`)**: invoke the **exact same active model with the exact same warm prefix**. A separate "cheap" model pays 100% cold prefill on the full context and frequently costs *more* and runs *slower* than a 90%-cached same-model fork.

### Lesson 3: Replace Hardcoded Caps with Dynamic, Usable-Window-Relative Budgets & Circuit Breakers
- **What broke:** Codex computing 90% of the *raw* window (`#40095`) pushed triggers to 94.7% of *usable* context and caused 100%-full unrecoverable deadlocks (`#29319`, `#44456`). Codex's hardcoded 32 KiB `AGENTS.md` silently chopped package instructions mid-sentence. Claude Code's hardcoded 2,000-char line limit silently clipped minified files, and missed triggers caused infinite compaction loops (`#6315`, `#51088`).
- **Universal Design Rule:**
  - Compute budgets dynamically from the active model's **effective usable window**:
    $$W_{\text{usable}} = W_{\text{model}} - R_{\text{max\_output}} - R_{\text{compaction\_reserve}}$$
  - Separate **quality watermark** (e.g., Claude Code's 400K / 40% cap on 1M models, or DeepSeek's 80% search threshold) from **hard safety watermark** (always leaving guaranteed room to execute a reset/compaction without overflowing).
  - Prefer exact API-reported token usage (`input + cache_read + cache_write`) over static char/byte heuristics; calibrate fallback estimators dynamically using the rolling ratio of observed bytes-to-API-tokens for the current session (adapting automatically to code density and tokenizer changes like Claude 4.7's +30% token shift).
  - Always pair proactive triggers with (a) a **reactive 413/overflow catcher** (`reactiveCompact`), and (b) a **consecutive-failure circuit breaker** (`max_failures = 3`) plus a post-action net-reduction check (aborting compaction if reclaimed tokens < minimum delta to prevent infinite loops).

### Lesson 4: Enforce Transactional History Invariants Before Every Model Call
- **What broke:** Orphaned `tool_use`/`tool_result` pairs crashing Claude Code with HTTP 400; orphaned `call_id`s crashing Codex (`No tool output found for function call`); stripped `reasoning_content` crashing DeepSeek clients (OpenCode `#24190`, `#24722`); invalid `encrypted_content` bricking Codex rollouts on model switches/key rotations; immutable thinking blocks failing prefix checks.
- **Universal Design Rule:** Route *every* history mutation (truncation, masking, reset, compaction, user interrupt, rewind, model switch) through a deterministic **Protocol Invariant Sanitizer** implementing provider-adapter contracts:
  1. **Atomic Tool Pairing:** Tool-call and tool-result messages form indivisible atomic units; never slice between them, and synthesize explicit `[Cancelled/Interrupted]` tool results immediately on user abort or crash recovery.
  2. **Provider-Scoped Reasoning Hygiene:** Automatically strip opaque encrypted blocks (`encrypted_content`, signed `thinking`) on cross-model migration, while preserving `reasoning_content` / `thinking` verbatim across active same-model tool loops.
  3. **Post-Compaction Reasoning Priming:** Explicitly re-enable/verify thinking mode on the first post-compaction turn (preventing Claude Code `#27954`'s skipped-thinking regression).

### Lesson 5: Align Thinking-Token Eviction with Turn & Cache Boundaries
- DeepSeek-V3.2's `drop_thinking` rule—**retain reasoning within an active multi-step tool loop, evict across completed user turns**—is the cleanest principled lifecycle policy across all three systems.
- However, to avoid DeepSeek's **KV-cache invalidation paradox**, a universal harness should **batch thinking eviction with natural cache-invalidation boundaries** (e.g., after cache TTL expiry, during a task-boundary compaction/reset, or via server-side `clear_thinking`), rather than mutating historical turns while a warm prefix cache is actively saving 90%+ prefill cost.

### Lesson 6: Lazy, Tail-Appended Capability & Instruction Discovery
- Both Anthropic (`ToolSearch`) and OpenAI (`tool_search`) converged on **`defer_loading: true` with tail-appended schema expansion** to eliminate the 30k–55k MCP tool tax without breaking prefix caches.
- Extend the exact same pattern to project instructions and memory: load only a tiny, stable **capability & rule index** in the static prefix, and pull directory-specific instructions (`AGENTS.md` / `.claude/rules/`), skills, and spilled tool outputs **lazily at the tail**—eliminating silent 32 KiB truncation while keeping the working context sharp.

### Lesson 7: Pointer-Based Subagent Isolation (No History Blob Duplication)
- Combine Claude Code's two modes—**isolated clean-slate subagents** (for noisy exploration) and **prefix-sharing forks** (when parent context is genuinely needed)—while storing session logs as an immutable **content-addressed DAG / parent pointer** rather than copying compacted parent `.jsonl` blobs into every child (directly preventing Codex Multi-Agent V2's multi-gigabyte storage/RAM amplification bug).

---

## 5. Verified Sources & Reference Index

### Claude Code & Anthropic
1. Anthropic Engineering — *Effective Context Engineering for AI Agents*: https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
2. Thariq Shihipar (Anthropic / Claude Blog) — *Lessons from Building Claude Code: Prompt Caching Is Everything*: https://claude.com/blog/lessons-from-building-claude-code-prompt-caching-is-everything
3. Anthropic Engineering — *Introducing Advanced Tool Use* (Tool Search Tool): https://www.anthropic.com/engineering/advanced-tool-use
4. Claude Platform Docs — *Context Editing* (`clear_tool_uses_20250919`, `clear_thinking_20251015`): https://platform.claude.com/docs/en/build-with-claude/context-editing
5. Claude Platform Docs — *Compaction Overview* (`compact_20260112`, preserved thinking): https://platform.claude.com/docs/en/build-with-claude/compaction
6. Claude Platform Docs — *Tool Search Tool* (`defer_loading`): https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool
7. Claude Code Docs — *How Claude Remembers Your Project* (`CLAUDE.md`, `MEMORY.md`, `.claude/rules/`): https://code.claude.com/docs/en/memory
8. Claude Code Docs — *Checkpointing & `/rewind`*: https://code.claude.com/docs/en/checkpointing
9. Claude Code Docs — *Create Custom Subagents*: https://code.claude.com/docs/en/create-custom-subagents
10. Claude Code Docs — *Manage Costs Effectively*: https://code.claude.com/docs/en/manage-costs-effectively
11. Claude Code Docs — *Connect to External Tools with MCP*: https://code.claude.com/docs/en/connect-to-external-tools-with-mcp
12. Verified `anthropics/claude-code` GitHub Issues:
    - Continuous compaction loop (`#6315`): https://github.com/anthropics/claude-code/issues/6315
    - Thinking block skipped on first post-compaction response (`#27954`): https://github.com/anthropics/claude-code/issues/27954
    - Fails with "Prompt is too long" instead of auto-compacting (`#46348`): https://github.com/anthropics/claude-code/issues/46348
    - Uncachable system prompt from dynamic `git status` (`#47107`): https://github.com/anthropics/claude-code/issues/47107
    - Auto-compact infinite loop (`#51088`): https://github.com/anthropics/claude-code/issues/51088
    - Auto-compact fails to trigger at 100% context (`#66144`): https://github.com/anthropics/claude-code/issues/66144
    - Compaction reads prompt cache only up to last summarized assistant message (`#105535`): https://github.com/anthropics/claude-code/issues/105535
    - Rolling `cache_control` on `role: "system"` silently defeats cache writes (`#111948`): https://github.com/anthropics/claude-code/issues/111948

### OpenAI Codex (`openai/codex`)
13. Michael Bolin (OpenAI Engineering) — *Unrolling the Codex Agent Loop*: https://openai.com/index/unrolling-the-codex-agent-loop/
14. OpenAI Codex Developer Docs: https://developers.openai.com/codex
15. OpenAI Codex Open-Source Repository (`codex-rs/core/src/compact.rs`, `compact_remote.rs`, `context_manager/history.rs`, `truncate.rs`, `memories/`): https://github.com/openai/codex
16. OpenAI API Docs — *Compaction Guide* (`/v1/responses/compact`): https://platform.openai.com/docs/guides/compaction
17. OpenAI API Docs — *Prompt Caching Guide*: https://platform.openai.com/docs/guides/prompt-caching
18. OpenAI API Docs — *Prompt Cache Diagnostics*: https://platform.openai.com/docs/guides/prompt-caching/diagnostics
19. OpenAI API Docs — *Tool Search Guide* (`defer_loading`): https://platform.openai.com/docs/guides/tools-tool-search
20. Verified `openai/codex` GitHub Issues:
    - Remote/automatic context compact error (`#21343`): https://github.com/openai/codex/issues/21343
    - Automatic compaction fails at 258k/258k (`#29319`): https://github.com/openai/codex/issues/29319
    - Cannot emit `prompt_cache_breakpoint` on GPT-5.6 (`#35300`): https://github.com/openai/codex/issues/35300
    - Prompt-cache misses after silent pruning = 94% of $210 uncached spend (`#35925`): https://github.com/openai/codex/issues/35925
    - Default auto-compaction waits until 94.7% of usable context due to raw window math (`#40095`): https://github.com/openai/codex/issues/40095
    - Feature request: show prompt-cache hit rate in CLI status line (`#43615`): https://github.com/openai/codex/issues/43615
    - Remote compaction fails at full window leaving thread unrecoverable (`#44456`): https://github.com/openai/codex/issues/44456
    - Repeated `cached_tokens=0` misses following `<command_sessions>` world-state updates (`#66208`): https://github.com/openai/codex/issues/66208
    - Severe quota consumption regression with 99.1% cache miss rate (`#67053`): https://github.com/openai/codex/issues/67053

### DeepSeek Harness Ecosystem (V3.2 / R1 / V4)
21. DeepSeek-AI Technical Report — *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models* (`arXiv:2512.02556`, Sections 3.2 & 4.4): https://arxiv.org/abs/2512.02556
22. DeepSeek-V3.2 Model Repository (Hugging Face): https://huggingface.co/deepseek-ai/DeepSeek-V3.2
23. DeepSeek-V3.2 Official Prompt & Context Encoding Script (`encoding_dsv32.py`): https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/encoding/encoding_dsv32.py
24. DeepSeek API Docs — *Thinking Mode & `reasoning_content` Tool-Use Contract*: https://api-docs.deepseek.com/guides/thinking_mode
25. DeepSeek API Docs — *Context Caching on Disk*: https://api-docs.deepseek.com/guides/kv_cache
26. DeepSeek API Docs — *Using the Anthropic API* (`https://api.deepseek.com/anthropic`): https://api-docs.deepseek.com/guides/anthropic_api
27. DeepSeek API Docs — *Chat Completions API Reference*: https://api-docs.deepseek.com/api/create-chat-completion
28. DeepSeek API Docs — *Messages API Reference (Anthropic Format)*: https://api-docs.deepseek.com/api/create-message
29. Verified Ecosystem GitHub Issues (`anomalyco/opencode` DeepSeek `reasoning_content` 400 crashes):
    - `reasoning_content` not round-tripped on multi-turn tool calls (`#24190`): https://github.com/anomalyco/opencode/issues/24190
    - `reasoning_content` not passed back for tool call turns (`#24722`): https://github.com/anomalyco/opencode/issues/24722
    - `reasoning_content` 400 error persistence (`#25311`): https://github.com/anomalyco/opencode/issues/25311
