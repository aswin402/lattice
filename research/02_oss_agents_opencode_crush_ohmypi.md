# Open-Source Terminal Coding Agent Harnesses: Context Management Deep Dive

**Scope:** Architecture, context management mechanisms, tools, real-world failure modes, evolution (2025–2026), and design lessons from three influential open-source terminal coding agent lineages:
1. **OpenCode** (`sst/opencode` → `anomalyco/opencode`, diverging from original `opencode-ai/opencode`)
2. **Crush** (`charmbracelet/crush`, continuation of original `opencode-ai/opencode`)
3. **Pi & Oh My Pi** (`badlogic/pi-mono` → `earendil-works/pi`, and Can Bölük's fork `can1357/oh-my-pi`)

---

## 0. Lineage & Ecosystem Map

Before examining internals, it is essential to disentangle the shared ancestry and organizational splits across these repositories:

```text
TermAI (Kujtim Hoxha)
  └── opencode-ai/opencode (Go, Bubble Tea TUI)  [ARCHIVED for provenance]
        ├──▶ charmbracelet/crush (Go + Bubble Tea + Fantasy + Catwalk)
        │      Charmbracelet hired Kujtim Hoxha; continued the Go codebase as Crush.
        └──▶ sst/opencode ──▶ anomalyco/opencode (TypeScript / Bun rewrite)
               Dax Raad (SST) & community retained the opencode.ai domain and rebuilt from scratch.

badlogic/pi-mono (Mario Zechner, Nov 2025, TypeScript)
  ├──▶ earendil-works/pi (Apr 2026 migration to Earendil; @earendil/pi, MIT)
  │      Radically minimal core (4 tools, <1K-token system prompt, JSONL session tree).
  └──▶ can1357/oh-my-pi ("omp", Can Bölük, TypeScript/Bun + ~80K-line Rust core)
         Batteries-included fork pioneering Hashline, TTSR, /shake, snapcompact, worktree subagents.
```

---

## 1. OpenCode (`sst/opencode` → `anomalyco/opencode`)

### 1.1 Project Identity & Lineage
- **Origin & Split:** Originally created in Go by Kujtim Hoxha (starting as *TermAI* and growing into [`opencode-ai/opencode`](https://github.com/opencode-ai/opencode)), with major early contributions and the `opencode.ai` domain from Dax Raad (`thdxr` of SST). When Charmbracelet brought Kujtim aboard and transitioned the Go codebase toward Crush, `opencode-ai/opencode` was archived for provenance, and Dax Raad / SST initiated a complete TypeScript/Bun rewrite under `sst/opencode`, later moved to [`anomalyco/opencode`](https://github.com/anomalyco/opencode) (docs: [`opencode.ai/docs`](https://opencode.ai/docs)).
- **Runtime & Form Factor:** TypeScript/Bun client-server architecture (CLI/TUI, desktop app, HTTP API, SDK, plugin system).

### 1.2 Core Context Architecture

#### Session Storage Format
- **Evolution from Flat JSON to SQLite (`opencode.db`):** Early OpenCode stored sessions as flat JSON files split across `storage/session/`, `storage/message/`, and `storage/part/`. Newer versions migrated to a centralized SQLite database at `~/.local/share/opencode/opencode.db` (or `%LOCALAPPDATA%\opencode\opencode.db` on Windows) using startup migration gates (`json-migration.ts` and V1→V2 importers).
- **Relational Hierarchy:** `projects` → `sessions` (`session` / `session_v2`, with `parent_id` linking subagent child sessions) → `messages` (`message` / `session_message`) → `parts` (`part` / `PartTable`).
- **Storage Bloat ("Compaction Trap"):** Even after compaction summarizes old turns, raw pre-compaction messages, tool outputs, reasoning blocks, and base64 files remain persisted in SQLite without automatic garbage collection or `VACUUM`, allowing `opencode.db` to grow to multi-gigabyte sizes over extended usage.

#### Message / Part Data Model
- Managed via **`MessageV2`** (`packages/opencode/src/session/message-v2.ts`), where each `user`/`assistant`/`system` message decomposes into typed JSON-serialized **parts**: `text`, `tool` (tracking `state.status`, inputs, outputs, metadata, and `state.time.compacted`), `reasoning`, `step-start`, `patch`, `file`, and compaction markers.
- **`MessageV2.toModelMessages()`** converts internal persisted parts into provider SDK `ModelMessage[]`, performing filtering of stale progress text, pairing `tool_use`/`tool_result` parts, and substituting cleared placeholders for pruned tool outputs.
- **`filterCompacted` / `filterCompactedEffect`** slices history at the most recent compaction boundary during prompt assembly so pre-compaction turns remain on disk losslessly while being hidden from active model requests.

#### System Prompt Construction & Rules/Skills Loading
- **`packages/opencode/src/session/system.ts`** assembles provider-specific base instructions alongside dynamic runtime environment blocks (working directory, platform, git repository state, date string).
- **Instruction Hierarchy (`AGENTS.md` / `CLAUDE.md`):**
  - Global rules (`~/.config/opencode/AGENTS.md`) + project-root `AGENTS.md`, walking up directory hierarchies, with automatic fallback to `CLAUDE.md` and `~/.claude/CLAUDE.md` / `.claude/skills/`.
  - Explicit `instructions` arrays in `opencode.jsonc` support file paths, globs (e.g., `docs/guidelines/*.md`), and remote URLs.
  - Nested `AGENTS.md` files are discovered dynamically nearest-first as the agent reads files in subdirectories (tracked via `instruction.ts`).
  - *Live-reload nuance:* Current [`opencode.ai/docs`](https://opencode.ai/docs) describe detecting `AGENTS.md` modifications before subsequent model requests in newer server builds, while legacy/nested config file watching remained a known gap tracked in [`anomalyco/opencode#34492`](https://github.com/anomalyco/opencode/issues/34492).

#### Dynamic Context Injection
- **LSP Diagnostics:** Language servers surface errors/warnings/type hints into tool execution metadata (`metadata.diagnostics`) upon file edits/reads. However, injecting raw diagnostics inline has caused both context bloat in large repos and model confusion (interpreting post-edit compiler errors as total tool-call failures).
- **Git Snapshots:** `Snapshot.Service` tracks worktree states via Git tree hashes to power `/undo` rollbacks, though retention vs. `git gc --prune` interactions required dedicated lifecycle design ([`anomalyco/opencode#36093`](https://github.com/anomalyco/opencode/issues/36093)).

### 1.3 Context Management Mechanisms & Tools

#### Two-Phase Context Reduction: Pruning + Compaction (`packages/opencode/src/session/compaction.ts`)
1. **Phase 1 — Mechanical Tool Output Pruning (`SessionCompaction.prune()`):**
   - Walks backward through message parts after assistant turns.
   - **`PRUNE_PROTECT = 40_000` tokens:** Protects the most recent ~40K tokens of tool outputs untouched so immediate working memory stays intact.
   - **`PRUNE_MINIMUM = 20_000` tokens:** Only commits a prune pass if reclaimable tokens beyond the protection boundary exceed 20K (avoiding minor churn).
   - **`PRUNE_PROTECTED_TOOLS = ["skill"]`:** Whitelist exempting critical tool outputs (such as loaded skills) from pruning.
   - Marks pruned parts with `part.state.time.compacted` and substitutes a lightweight placeholder (`[Old tool result content cleared]`) during `toModelMessages()` while preserving raw content in SQLite.
2. **Phase 2 — Full LLM Compaction (`SessionCompaction.process()`):**
   - Triggered automatically when **`isOverflow()`** detects that token consumption crosses `model.contextLimit - compaction.reserved`, or manually via `/compact` or the REST API (`POST /api/session/<id>/compact`).
   - OpenCode **V2** overhauled V1's blunt tail clipping into structured summarization that preserves a verbatim recent tail configured via `compaction.keep.tokens` (default `15000` tokens in `opencode.jsonc`).
   - Community pushback against compaction acting as a "one-way door" (hiding history via `filterCompacted`) sparked [`anomalyco/opencode#32368`](https://github.com/anomalyco/opencode/issues/32368) (*Make compaction revertible*).

#### Tool Output Truncation (`packages/opencode/src/tool/truncation.ts`)
- Hardcoded defaults **`MAX_LINES = 2000`** and **`MAX_BYTES = 50 * 1024` (50 KiB)** cap tool and MCP outputs before returning them to the model.
- Oversized outputs spill to disk with inline guidance instructing the model to inspect the saved output using `Grep` or `Read` with offset/limit ranges.

#### Prompt Caching Strategy (`packages/opencode/src/provider/transform.ts`)
- `ProviderTransform.applyCaching()` attaches provider cache markers (`cacheControl: { type: "ephemeral" }`) to stable system prompt prefixes and trailing message breakpoints to maximize cache-read pricing on multi-turn runs.
- Configurable TTL extensions beyond Anthropic's 5-minute default were requested in [`anomalyco/opencode#51109`](https://github.com/anomalyco/opencode/issues/51109).

#### Subagent Isolation & Forking
- The `task` tool spawns background child sessions (`explore`, `general`, or custom Markdown agents in `.opencode/agents/<name>.md` with `mode: subagent`), linked via `parentID` and bounded by `subagent_depth` (default `2`).
- Child sessions start with **blank isolated contexts**, protecting the parent from search/trial-and-error noise. However, this prevents children from sharing parent planning context or prefix caches — driving feature requests like [`anomalyco/opencode#58182`](https://github.com/anomalyco/opencode/issues/58182) (`context: "fork"` / `session.fork({ parentID })`).

#### Extensibility Hooks & Community Context Plugins
- Built-in experimental hooks:
  - **`experimental.session.compacting`:** Intercept compaction lifecycle to inject custom prompt guidance or override default summarization.
  - **`experimental.chat.messages.transform`:** Transform `{ messages, model, sessionID }` right before provider dispatch.
- **Community Plugin — `opencode-dynamic-context-pruning` ([`Tarquinen/opencode-dynamic-context-pruning`](https://github.com/Tarquinen/opencode-dynamic-context-pruning)):** Adds zero-LLM mechanical pruning strategies: (1) **Deduplication** of identical tool calls, (2) **Write Superseding** (pruning obsolete reads/writes overwritten by later edits), and (3) **Error Purging** (dropping resolved tool error traces). Its authors later evolved these ideas into a cross-harness successor called **Sleev** targeting KV-cache-safe compression across Claude Code, Codex, OpenCode, Pi, and Hermes.

### 1.4 Known Bugs, Failure Modes & Real-World Issues (Verified)

| Category | Verified GitHub Issue | Root Cause & Failure Mode |
| :--- | :--- | :--- |
| **Prefix Cache Busting (Pruning)** | [`#32515`](https://github.com/anomalyco/opencode/issues/32515) | `compaction.prune()` mutates older tool outputs in-place to `[Old tool result content cleared]`, changing serialized prefix bytes and invalidating Anthropic/provider KV-caches from that point onward — potentially *increasing* API costs. |
| **Prefix Cache Busting (Reminders)** | [`#58485`](https://github.com/anomalyco/opencode/issues/58485) | Moving plan/build mode reminders shift byte positions in the conversation prefix across turns, repeatedly busting prompt caches. |
| **Prefix Cache Busting (Date)** | [`#32622`](https://github.com/anomalyco/opencode/issues/32622) | Injecting `toDateString()` inside the cached system prompt prefix invalidates the entire prefix cache at local midnight. |
| **Prefix Cache Busting (Plugins)** | [`#43507`](https://github.com/anomalyco/opencode/issues/43507) | Plugins appending messages shift cache breakpoints off the stable tail, collapsing cache read hits to 0%. |
| **Prune × Instruction Dedup Bug** | [`#31764`](https://github.com/anomalyco/opencode/issues/31764) & [`#30807`](https://github.com/anomalyco/opencode/issues/30807) | `instruction.ts`'s `extract()` skips `Read` tool parts marked `part.state.time.compacted`, causing OpenCode to forget `AGENTS.md`/`CLAUDE.md` was already loaded and redundantly re-attach instruction files after pruning/compaction. |
| **Orphaned `tool_use` (Session Wedge)** | [`#6605`](https://github.com/anomalyco/opencode/issues/6605), [`#17065`](https://github.com/anomalyco/opencode/issues/17065), [`#57373`](https://github.com/anomalyco/opencode/issues/57373) | Compaction or failed tool parts (`state.status: "error"`) emit dangling `tool_use` blocks without paired `tool_result`s. In `#6605`, the tool-pair validator was inert against OpenCode's real `Part` model, leaving a non-retryable Anthropic HTTP 400 that permanently wedged the session. |
| **Post-Compaction Context Growth** | [`#51818`](https://github.com/anomalyco/opencode/issues/51818) | Kept `recent` text serialization retained verbose model `reasoning`/thinking blocks unchecked, occasionally making the post-compaction context *larger* than pre-compaction. |
| **Untruncated Tool Inputs** | [`#64279`](https://github.com/anomalyco/opencode/issues/64279) | While tool *outputs* were truncated, massive tool *inputs* (e.g., 40K-char file writes or patches) inside kept recent turns were never truncated, inflating token costs on every subsequent turn. |
| **Infinite Compaction Loops** | Tracked across `isOverflow` / `keep.tokens` reports (`#43250`, `#58717`) | When irreducible overhead (system prompt + `AGENTS.md` + MCP schemas + `keep.tokens`) nears the window limit, `Overflow → Compact → Auto-continue → Overflow` loops indefinitely, burning credits. |
| **Fixed Threshold Scaling** | Hardcoded `PRUNE_PROTECT = 40_000` | Fixed token constants do not scale with 1M+ context models, causing premature pruning when massive headroom remains. |

### 1.5 Evolution & Improvements
- Migrated from flat JSON storage to normalized SQLite (`opencode.db`), though database GC/vacuuming remains an active pain point.
- Redesigned compaction from V1 tail-clipping to V2 structured summarization with configurable `compaction.keep.tokens`, `compaction.reserved`, and plugin hooks (`experimental.session.compacting`, `experimental.chat.messages.transform`).
- Iteratively hardened `MessageV2.toModelMessages()` against orphaned tool pairs, interrupted tool states, and provider `400 context_length_exceeded` parsing.

---

## 2. Crush Agent (`charmbracelet/crush`)

### 2.1 Project Identity & Lineage
- **Origin:** Direct continuation of the original Go-based [`opencode-ai/opencode`](https://github.com/opencode-ai/opencode) repository after Charmbracelet hired creator Kujtim Hoxha, archived `opencode-ai/opencode` for provenance, and relaunched active development as [`charmbracelet/crush`](https://github.com/charmbracelet/crush).
- **Stack:** Written in Go using Charm's TUI stack (Bubble Tea, Lip Gloss), pure-Go SQLite (`modernc.org/sqlite` + `sqlc`), Charm's multi-provider agent SDK [`charmbracelet/fantasy`](https://github.com/charmbracelet/fantasy), and the open-source model registry [`charmbracelet/catwalk`](https://github.com/charmbracelet/catwalk).

### 2.2 Core Context Architecture

#### Session Storage Format (`.crush/crush.db`)
- **Normalized SQLite Schema (`internal/db/migrations/`):**
  - `sessions`: `id`, `parent_session_id`, `title`, `message_count`, `prompt_tokens`, `completion_tokens`, `cost`, `updated_at`, `created_at`, plus summary checkpoint tracking (`SummaryMessageID` in `internal/session/session.go`).
  - `messages`: `id`, `session_id`, `role`, `parts` (JSON-serialized array of content blocks), `model`, `created_at`, `updated_at`, `finished_at`.
  - `files` (`filetracker` service): Tracks files read/modified per session and captures historical file snapshots.
- **SQLite Concurrency Hardening:** Concurrent subagent writes historically caused WAL corruption (`SQLITE_NOTADB`, code 26), fixed in [`charmbracelet/crush#2682`](https://github.com/charmbracelet/crush/issues/2682) by serializing writes with `db.SetMaxOpenConns(1)` and `_txlock=immediate`.

#### Message / Part Data Model (`internal/message/content.go`)
- Typed Go structs serialized into the `messages.parts` JSON column:
  - `TextContent` (`text`, `hidden`)
  - `ReasoningContent` (chain-of-thought/thinking blocks)
  - `ToolCall` (`id`, `name`, `input`, `provider_executed`, `finished`)
  - `ToolResult` (`tool_call_id`, `name`, `content`, `data`, `mime_type`, `metadata`, `is_error`)
  - `BinaryContent` and `ImageURLContent`
- Multi-provider translation is delegated to **`charmbracelet/fantasy`**, normalizing Anthropic, OpenAI, Gemini, Bedrock, and local OpenAI-compatible payloads.

#### System Prompt Construction & Project Context Loading
- **Role Templates:** System prompts are assembled from embedded Go templates (`coder.md.tpl`, `task.md.tpl` in `internal/app/prompts.go` / `internal/app/templates/`), with CLI/config overrides (`--prompt name=path` or `prompts/summary.md`).
- **`CRUSH.md` / `AGENTS.md` & `context_paths`:** Running workspace initialization generates `CRUSH.md` by default (configurable via `options.initialize_as: "AGENTS.md"` in `crush.json`). Arbitrary global and local context files can be injected via `options.context_paths`.
- **Skills:** Modular skills/instruction templates load from `.crush/skills` and global agent directories.

#### Dynamic Context Injection
- **Native LSP Manager (`internal/lsp/`):** Auto-discovers, starts on demand, and tears down language servers (`gopls`, `rust-analyzer`, TypeScript, etc.) to supply compiler diagnostics, symbol definitions, and references directly inside the agent loop.
- **Read-Only Parallel Tools & Directory Context:** `ls`, `view`, `glob`, and `grep` execute in parallel (`NewParallelAgentTool`), with `ls` bounded by schema options (`max_depth`, `max_items`) and cross-platform coreutils middleware.
- **Context Status Injection:** `<context_status>` system updates expose remaining token budgets and utilization percentages to support proactive compaction/session rollover.

### 2.3 Context Management Mechanisms & Tools

#### Auto-Summarization & Compaction (`summary.md` & `SummaryMessageID`)
- **Dual-Tier Thresholds:** Monitors context utilization (`auto-summarize-threshold`) and triggers summarization when remaining headroom drops below ~20% on standard windows, or below a flat buffer (historically 20,000 tokens) on >200K windows.
- **Prompt Template (`internal/agent/templates/summary.md`):** Guides the LLM to condense prior conversation history into a summary message recorded on the session via `SummaryMessageID`, while preserving the full transcript in SQLite/log files for auditability.
- **Tail Preservation Evolution:** Early Crush performed destructive "summarize everything" resets (criticized in community Discussion `#4028` for severe post-summary amnesia and wasted re-reading turns); newer releases preserve a verbatim trailing slice of recent turns alongside the summary checkpoint.
- **Large vs. Small Model Tiering:** Crush explicitly configures two model slots (`SelectedModelTypeLarge` and `SelectedModelTypeSmall`, switchable via `Ctrl+L`/`Tab`):
  - `large`: Main coding/reasoning loop.
  - `small`: Session title generation, lightweight exploration subagents, and auxiliary/summarization tasks.

#### Tool Output Truncation & Spilling
- Historically, `bash` and fetch tools used per-tool character budgets (~30,000 chars).
- Hardened globally via [`charmbracelet/crush#4436`](https://github.com/charmbracelet/crush/pull/4436) (and commit `cff5006`): tool and MCP outputs exceeding **256 KiB** are automatically trimmed inline, with the full untruncated payload spilled to a fallback file on disk that the agent can inspect selectively.

#### Prompt Caching & Active Cache Warming
- **Standout Innovation — Active Cache Warming ([`charmbracelet/crush#4011`](https://github.com/charmbracelet/crush/pull/4011)):** Enabled via `option cache-warming true` (`GetCacheWarmingInterval()` in `internal/config/config.go`). During long-running tool executions (e.g., slow builds or test suites that exceed Anthropic's 5-minute ephemeral cache TTL), Crush proactively pings/warms the provider prompt cache so the next reasoning turn still hits warm KV-cache rather than paying a full cache-write penalty.
- **Session Affinity Headers:** Added support for transport-level session headers (e.g., `x-opencode-session` tracked in [`#3706`](https://github.com/charmbracelet/crush/issues/3706)) to maintain proxy-level prefix cache routing.

#### Subagent Isolation
- Uses a **Coordinator** architecture spawning task subagents via `CreateTaskSession` (linked via `parent_session_id` and `tool_call_id`).
- Subagents typically run on the `small` model tier inside isolated sessions to explore codebases ("find how X works") and return concise findings to the parent coder session.

#### Extensibility
- First-class **MCP** (`stdio`, `http`, `sse` transports), customizable prompt templates (`--prompt name=path`), `.crush/skills`, and `crush.json` / `crushrc` options. Unlike OpenCode and Pi, Crush does *not* expose an arbitrary in-process JavaScript/TypeScript message-transform hook API (`transformContext`) to intercept raw message arrays per turn.

### 2.4 Known Bugs, Failure Modes & Real-World Issues (Verified)

| Category | Verified GitHub Issue / PR | Root Cause & Failure Mode |
| :--- | :--- | :--- |
| **Truncated Summary Adopted** | [`#4564`](https://github.com/charmbracelet/crush/issues/4564) | When a provider truncates a compaction summary mid-generation due to `max_tokens`, Crush still recorded the cut-off message as the session's active summary and returned success, corrupting subsequent history loading. |
| **Self-Executing Summary Loop** | [`#2551`](https://github.com/charmbracelet/crush/issues/2551) | Auto-compaction summaries formatted with sections like "Goal", "Instructions", and "Left to do" were misinterpreted by non-Anthropic models as *new imperative tasks*, triggering infinite `Build → Compact → Execute Summary → Compact` loops. |
| **Flat Buffer Overshoot (1M Window)** | [`#3620`](https://github.com/charmbracelet/crush/issues/3620) | Waiting for a hardcoded 20K-token remaining buffer even on 1M-token context windows allowed a single turn's batch of tool results to overshoot the entire remaining window, permanently killing the session before auto-summarize could fire. |
| **Empty Tool Result Session Poisoning** | [`#4780`](https://github.com/charmbracelet/crush/issues/4780) | Tools returning empty output (notably `lsp_diagnostics` with zero findings) serialized as empty text blocks (`""`), causing Anthropic HTTP 400 (`text content is empty`) on every subsequent turn until fixed by injecting placeholders like `(no diagnostics)` / `(no output)`. |
| **Hanging Compaction** | [`#472`](https://github.com/charmbracelet/crush/issues/472) | `/summarize` hung indefinitely or failed silently under provider timeouts, OpenRouter routing fallbacks, or small-context local models without UI feedback. |
| **Prompt Cache Failures & Regressions** | [`#801`](https://github.com/charmbracelet/crush/issues/801), [`#1249`](https://github.com/charmbracelet/crush/issues/1249), [`#3110`](https://github.com/charmbracelet/crush/issues/3110) | `#801`: hardcoded `disableCache: true` silently disabled Bedrock caching. `#1249`: v0.11.0 prompt re-processing regression hurt `llama.cpp` prefix reuse. `#3110`: Charm Hyper proxy delivered 0% cache hit rates on DeepSeek V4 / Gemma 4. |
| **Token Bloat & Prompt Pollution** | [`#1851`](https://github.com/charmbracelet/crush/issues/1851), [`#3775`](https://github.com/charmbracelet/crush/issues/3775) | Heavy boilerplate, repetitive system prompts, and verbose MCP schemas inflated token burn even on trivial edits (prompting `MaxSteps` limits and systematic request-pollution cleanup). |
| **SQLite Corruption & GB Bloat** | [`#2682`](https://github.com/charmbracelet/crush/issues/2682), [`#4246`](https://github.com/charmbracelet/crush/issues/4246) | Concurrent subagents triggered `SQLITE_NOTADB` corruption (fixed via `MaxOpenConns(1)` + `_txlock=immediate`), while unpruned `files` snapshots and `messages` tables grow `.crush/crush.db` to gigabytes. |
| **Stale LSP Diagnostics** | [`#1361`](https://github.com/charmbracelet/crush/issues/1361) | Language servers (`gopls`, `rust-analyzer`) lagged or crashed after programmatic edits, serving stale diagnostics with no in-session restart command. |

### 2.5 Evolution & Improvements
- Extracted provider handling into **`charmbracelet/fantasy`** and model metadata into **`charmbracelet/catwalk`**.
- Added proactive **cache warming during long tool calls** ([`#4011`](https://github.com/charmbracelet/crush/pull/4011)), global **256 KiB tool/MCP output capping with disk spill** ([`#4436`](https://github.com/charmbracelet/crush/pull/4436)), empty-output placeholder guards ([`#4780`](https://github.com/charmbracelet/crush/issues/4780)), and single-writer SQLite serialization ([`#2682`](https://github.com/charmbracelet/crush/issues/2682)).
- Moved from total-wipe summarization toward tail-preserving compaction, while community discussions ([`#939`](https://github.com/charmbracelet/crush/issues/939), Discussion `#4028`) continue exploring idle-time incremental context rebuilding and selective tool-output pruning.

---

## 3. Pi (`badlogic/pi-mono` → `earendil-works/pi`) & Oh My Pi (`can1357/oh-my-pi`)

Because **Oh My Pi** (`omp`) is built directly atop Mario Zechner's **Pi** foundation — inheriting its JSONL tree session engine while radically extending it with mechanical/optical compaction, Hashline, TTSR, and native Rust tooling — both layers are analyzed in detail below.

### 3.1 Project Identity & Lineage
- **Upstream Foundation — Pi:** Created by Mario Zechner (creator of libGDX) in late 2025 as [`badlogic/pi-mono`](https://github.com/badlogic/pi-mono) (detailed in his seminal Nov 30, 2025 essay, [*What I learned building an opinionated and minimal coding agent*](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/), site: [`pi.dev`](https://pi.dev)). In **April 2026**, Zechner joined **Earendil** (co-founded by Armin Ronacher) and migrated the repo to [`earendil-works/pi`](https://github.com/earendil-works/pi) (`@earendil/pi`, `@earendil-works/pi-agent-core`), remaining MIT open-source.
  - **Modular 4-Package Architecture:** `pi-ai` (unified multi-provider API with cross-provider context handoff), `pi-agent-core` (lightweight loop + `transformContext`/`convertToLlm` pipeline), `pi-tui` (differential-rendering terminal UI), `pi-coding-agent` (CLI harness).
  - **Philosophy:** Radical minimalism and total context transparency — rejecting hidden system reminders, built-in MCP bloat, built-in subagents, plan mode, and permission walls in favor of **4 core tools** (`read`, `write`, `edit`, `bash`), a **<1,000-token system prompt**, and hot-reloading TypeScript extensions.
- **Batteries-Included Fork — Oh My Pi (`omp`):** Created by security researcher **Can Bölük** ([`can1357/oh-my-pi`](https://github.com/can1357/oh-my-pi)), author of [*The Harness Problem*](https://blog.can.ac/2026/02/12/the-harness-problem/) (Feb 12, 2026). Combines Pi's TypeScript/Bun session architecture with an ~80,000-line **Rust native core** (`@oh-my-pi/pi-natives` for parsing, glob, grep, PTY, bitmap rasterization) and full IDE/context engineering primitives (Hashline, LSP, DAP, AST edit/grep, Python, browser, MCP, worktree subagents, TTSR, `/shake`, `snapcompact`, `/handoff`).

### 3.2 Core Context Architecture

#### Session Storage Format: Append-Only JSONL Tree / DAG
- **Pi's Core Innovation (`~/.pi/agent/sessions/`):** Rather than a flat linear transcript or opaque SQLite DB, every session is a single **append-only JSONL file** where every record carries an **`id`** and **`parentId: string | null`** (following a versioned header line).
- **Entry Types:** `session` (header), `message`, `model_change`, `thinking_level_change`, `compaction`, `branch_summary`, `custom_message` (extension-injected context), `custom`, and `label`.
- **Active Context Construction (`buildSessionContext`):** Walks backward from the active leaf node via `parentId` to the root (stopping at the most recent `compaction` entry's `firstKeptEntryId` horizon) to dynamically reconstruct the current branch's context path.
- **Oh My Pi Extensions — Blob Externalization & Artifacts (`docs/blob-artifact-architecture.md`):**
  - **Blob Externalization:** Replaces inline base64 image payloads / provider data URLs inside persisted JSONL entries with content-addressed references so session files never bloat with megabytes of inline binary blobs.
  - **Session-Scoped Artifacts (`packages/coding-agent/src/session/artifacts.ts`):** Spills large execution logs, subagent dumps, and elided tool outputs into `<timestamp>_<sessionId>/local/<numericId>.log`, addressable back by the agent via `local://<numericId>.log` or `artifact://<id>`.

#### Message Pipeline & Cross-Provider Transformation
- **Two-Stage Pipeline in `pi-agent-core`:**
  1. **`transformContext(messages: AgentMessage[])`:** Extension-facing hook (`pi.on("context", ...)`) operating on rich internal `AgentMessage[]` (including UI/custom entries) for pruning, context injection, or compaction before LLM dispatch.
  2. **`convertToLlm(messages: AgentMessage[])` / `transformMessages()`:** Translates internal records into strict provider-valid `Message[]` (`user`, `assistant`, `toolResult`), normalizing tool-call IDs across Anthropic/OpenAI/Gemini, stripping/adapting unsigned thinking blocks on cross-provider switches, and filtering errored/aborted assistant messages.

#### System Prompt Construction & Rules/Skills Loading
- **Upstream Pi:**
  - Deliberately tiny default system prompt (~150 words; total prompt + 4 tool schemas **<1,000 tokens**), pointing the agent to its own `README.md` for self-extension.
  - Hierarchical **`AGENTS.md`** loading from `~/.pi/agent/` down through parent and project directories.
  - **Progressive Disclosure over MCP:** Instead of eagerly loading dozens of heavy MCP tool schemas into every turn, Pi advocates CLI tools paired with local `README.md` files that the model reads via `read`/`bash` only when needed.
- **Oh My Pi (`packages/coding-agent/src/system-prompt.ts`):**
  - **Cache-Optimized Block Ordering:** Splits the system prompt into an ordered block array where **static, `cwd`-independent blocks** (base instructions, preludes) come first to maximize prefix cache stability, followed by trailing dynamic footer blocks (`<project-context>`, `<repo-rules>`, `<dir-context>`, workspace tree, nested-repo git state).
  - Supports overrides via `SYSTEM.md`, `SYSTEM_TEMPLATE.md`, `APPEND_SYSTEM.md`, `--system-prompt-template`, plus automatic discovery of `AGENTS.md`, `CLAUDE.md`, `.claude`, `.codex`, and MCP configurations.

#### Dynamic Context Injection (Oh My Pi)
- **TTSR — Time-Traveling Stream Rules (`packages/coding-agent/src/export/ttsr.ts`, `session/ttsr-coordinator.ts`, `docs/ttsr-injection-lifecycle.md`):**
  - *Zero baseline token cost:* Rules stay **completely dormant** (not in the system prompt!) while the model streams tokens.
  - *Mid-stream regex interception:* As text, thinking deltas, or tool-call arguments stream in, the runtime matches deltas against rule regexes.
  - *Rollback & inject:* On a violation/trigger match, the runner **aborts the stream mid-token**, rolls back, injects the violated rule via `ttsr-interrupt.md` (or passive `ttsr-tool-reminder.md`), and retries generation. Injected reminders persist across compaction.
- **Hashline Edits ([`The Harness Problem`](https://blog.can.ac/2026/02/12/the-harness-problem/)):**
  - Tags every displayed file line with a short content hash anchor when read. Models target edits by line hash rather than repeating giant verbatim search-and-replace blocks, slashing output tokens, detecting stale files deterministically, and lifting coding success dramatically across 15 tested LLMs without changing model weights.
- **AST & LSP + File Watchers:** Native `ast_grep` / `ast_edit` structural tools, synchronous LSP symbol renames & diagnostics, and `omp-xfs` / LSP watched-files daemons keeping workspace indexes synchronized.

### 3.3 Context Management Mechanisms & Tools

#### Upstream Pi: Tree Compaction & Branch Summarization (`packages/coding-agent/docs/compaction.md`)
- **Non-Destructive `CompactionEntry`:** Appended into the JSONL tree with `{ type: "compaction", id, parentId, summary, firstKeptEntryId, tokensBefore, details: { readFiles, modifiedFiles } }`. Extensions can attach arbitrary JSON metadata in `details`.
- **Thresholds (`settings.json`):**
  - `reserveTokens` (default `16384`): Triggers auto-compaction when `contextTokens > model.contextWindow - reserveTokens`.
  - `keepRecentTokens` (default `20000`): Verbatim recent tail preserved by **`findCutPoint()`**, which scans backward respecting turn/tool-pair integrity (`splitTurn`) so `toolResult`s are not orphaned from `toolCall`s.
- **Structured Incremental Summarization:**
  - Uses **`serializeConversation()`** to flatten old messages to plain text before summarizing (preventing the summarizer from treating the transcript as a live chat to continue!), omits thinking blocks, and caps old tool results at ~2,000 chars.
  - Passes **`previousSummary`** on subsequent compactions for iterative narrative updates.
  - Tracks file provenance deterministically via **`extractFileOperations()` / `computeFileLists()`**, embedding `<read-files>` and `<modified-files>` XML blocks into compaction metadata.
- **Branch Navigation & Summarization (`/tree`, `/fork`):**
  - Switching branches via `/tree` locates the **deepest common ancestor** between the old leaf and target node, gathers the abandoned branch up to a token budget, summarizes lessons/findings, and appends a **`branch_summary`** entry at the pivot point — transferring knowledge without polluting the new branch with dead-end tool logs.

#### Oh My Pi: Multi-Tier Compaction Cascade (Mechanical → Optical → Semantic)
`oh-my-pi` turns compaction into a **tiered pipeline** that avoids unnecessary LLM calls whenever possible:
1. **Tier 1 — `/shake` (`packages/agent/src/compaction/shake.ts`) — Mechanical Non-LLM Elision:**
   - Deterministically strips or elides verbose/stale historical tool outputs and clutter without invoking any LLM.
   - Replaces elided payloads with recoverable `artifact://` / `local://<id>.log` pointers so the model can re-fetch exact output on demand.
   - If auto-compaction uses `shake` and usage remains above threshold, cascades automatically to deeper tiers.
2. **Tier 2 — `snapcompact` (`packages/snapcompact/src/snapcompact.ts`, `@oh-my-pi/snapcompact`) — Deterministic Local Optical Archival:**
   - **Zero-LLM, zero-API-cost, zero-network** compaction for vision-capable models!
   - Normalizes discarded history (stripping ANSI codes, decorative emojis, private-use glyphs, excess whitespace) and rasterizes it locally via Rust (`@oh-my-pi/pi-natives`) into **dense PNG frames of pixel-font glyphs**.
   - Persists frames in the compaction entry's `preserveData` and re-attaches them to `messages[0]` on context rebuilds so vision-capable LLMs (Claude, Gemini, GPT) visually "read back" their verbatim historical transcript without lossy text summarization.
3. **Tier 3 — `/handoff` & Context-Full / Remote / Morph Compaction (`docs/handoff-generation-pipeline.md`, `src/session/session-handoff.ts`):**
   - **`/handoff [focus]`** (alias `/compact handoff`): Generates a structured oneshot handoff document of active goals, progress, and files, committing it as a first-class compaction entry.
   - **`/handoff --local`:** **Zero-inference offline mode** — deterministically dumps active task requests, observed tool outcomes, and modified/read file paths directly to a local artifact with *no LLM call*.
   - Also supports provider-native remote compaction and external compression backends (e.g., Morph).

#### Tool Output Truncation
- **Pi (`packages/coding-agent/src/tools/truncate.ts`):** `truncateHead` and `truncateTail` utilities enforcing **`DEFAULT_MAX_LINES = 2000`** and **`DEFAULT_MAX_BYTES = 50 * 1024` (50 KiB)** with explicit notice headers/footers and temp-file spilling for overflow.
- **Oh My Pi:** Strips ANSI escapes, collapses blank lines, retains head/tail bookends, and spills overflow into session-scoped `local://<numericId>.log` artifacts.

#### Prompt Caching Strategy
- **Pi's Cache-Busting Default & Community Solution (`pi-cached-compaction` / `pi-prefix-cache-compaction`):**
  - Default Pi compaction sends a *brand-new* isolated payload (different system prompt, no tools, serialized plain text), causing a **100% KV-cache miss** and forcing full-context re-prefill (minutes on local `llama.cpp`, full input billing on Anthropic/DeepSeek).
  - Community extensions hook `session_before_compact` to keep `[Live System Prompt + Tools + Chronological Messages]` **byte-identical** and simply append the summarization instruction as the final user turn — achieving **90%+ prefix cache hits**, cutting local compaction from minutes to seconds, and summarizing from *untruncated* in-cache tool outputs!
- **Oh My Pi (`appendOnlyContext`):**
  - Implemented `appendOnlyContext` and `shouldAutoEnableAppendOnlyContext` (`packages/coding-agent/src/config/append-only-context-mode.ts`) to freeze historical turns and tool/system prefixes for KV-cache reuse across Anthropic, DeepSeek, SGLang, vLLM, and `llama.cpp` (later folded into default stable prompt behavior in v19.7.0).

#### Subagents & Extensions
- **Pi:** Deliberately ships **zero built-in subagents**; users add custom subagent workflows via TypeScript extensions hooking `pi.on("context")`, `session_before_compact`, `session_before_tree`, and `beforeToolCall`.
- **Oh My Pi:** First-class parallel task fan-out running workers inside **isolated git worktrees** (`omp-iso`) to prevent merge collisions, returning **schema-validated typed objects** instead of verbose prose, plus a secondary **advisor** model loop.

### 3.4 Known Bugs, Failure Modes & Real-World Issues (Verified)

#### Upstream Pi (`earendil-works/pi`, formerly `badlogic/pi-mono`)
| Category | Verified GitHub Issue | Root Cause & Failure Mode |
| :--- | :--- | :--- |
| **Unbounded Compaction Input** | [`#8371`](https://github.com/earendil-works/pi/issues/8371) | Summarization serialized the entire oversized history without chunking/capping; once a session exceeded the context window, both auto-compaction and `/compact` hit the exact same overflow error and permanently bricked recovery. |
| **Tree Branch onto `tool_use` (400 Wedge)** | [`#2796`](https://github.com/earendil-works/pi/issues/2796) | Using `/tree` to navigate onto an assistant entry with `stopReason: "toolUse"` and sending a follow-up parented the user message directly to the assistant node instead of its `tool_result` child, producing an unrecoverable Anthropic HTTP 400. |
| **Pre-Compaction Overshoot** | [`#3609`](https://github.com/earendil-works/pi/issues/3609) | Requests exceeding the compaction trigger threshold were dispatched before compaction intervened — frequently overflowing smaller-window local models (e.g., 32K `llama.cpp`). |
| **Infinite Failed Compaction Loop** | [`#12483`](https://github.com/earendil-works/pi/issues/12483) | Failed auto-compaction resumed agent execution and re-triggered compaction indefinitely without circuit-breaking. |
| **Orphan `parentId` Drops All Tools (`ENOSPC`)** | [`#11460`](https://github.com/earendil-works/pi/issues/11460) | Mid-write disk-full (`ENOSPC`) truncated JSONL appends, leaving orphaned `parentId` pointers; on `--continue` / `/resume`, tree walking broke and silently stripped all built-in tools from the active session. |
| **Cold-Cache Compaction & 2K Truncation Loss** | Documented in `pi-cached-compaction` ecosystem | Default compaction breaks prefix caches (0% hit rate) and truncates historical `toolResult`s to 2,000 chars before summarizing, losing bottom-of-log compiler errors. |

#### Oh My Pi (`can1357/oh-my-pi`)
| Category | Verified GitHub Issue | Root Cause & Failure Mode |
| :--- | :--- | :--- |
| **Local Provider Cache Misses** | [`#3033`](https://github.com/can1357/oh-my-pi/issues/3033) | Prompt caching broke on local/custom endpoints (Ollama, LM Studio, `llama.cpp`) when `shouldAutoEnableAppendOnlyContext` defaulted to `false`, causing full prompt reprocessing every turn. |
| **Uncompacted Advisor Replay** | [`#8908`](https://github.com/can1357/oh-my-pi/issues/8908) | Background advisor models re-primed using the *full uncompacted primary transcript*, immediately overflowing smaller-window advisor models even while the primary session was healthy. |
| **Subagent Compaction Timeout Overflow** | [`#4823`](https://github.com/can1357/oh-my-pi/issues/4823) | When native or Morph compaction timed out inside a subagent (e.g., Codex/GPT), the fallback left context oversized, causing hard `input exceeds context window` rejections. |
| **Insufficient Compaction Progress** | [`#9235`](https://github.com/can1357/oh-my-pi/issues/9235) | Compaction freed too little headroom (e.g., 115K → 73K tokens), tripping progress-guard warnings that halted auto-maintenance to avoid infinite retry loops. |
| **Encrypted Reasoning Overcounting** | [`#2628`](https://github.com/can1357/oh-my-pi/issues/2628) | Pre-prompt context-full checks miscounted OpenAI encrypted reasoning blobs, firing premature compaction while the TUI status bar showed low context usage. |
| **Remote Compaction Cache Miss** | Tracked in remote compaction reports (`#126` / prefix-key fixes) | Provider-native remote compaction suffered 0% prompt-cache hit rates despite warm turns until cache prefix keys were preserved across compaction boundaries. |

### 3.5 Evolution & Improvements
- **Pi:** Grew from a single-author minimalist repo (`badlogic/pi-mono`) into `earendil-works/pi` with clean extension hooks (`session_before_compact`, `session_before_tree`, `context`), explicit file-operation tracking (`<read-files>`/`<modified-files>`), and cross-provider message adapters (`transformMessages`) that inspired an entire community extension ecosystem (`pi-cached-compaction`).
- **Oh My Pi:** Systematically attacked *every* hidden tax of context management — replacing string-diff retries with **Hashline**, eager rule bloat with **TTSR**, inline base64/log bloat with **blob/artifact externalization**, LLM-heavy compaction with **`/shake`**, **`snapcompact`**, and **`/handoff --local`**, and append-only toggles with default prefix-stable prompt layouts.

---

## 4. Cross-Harness Architectural Comparison Matrix

| Dimension | OpenCode (`anomalyco/opencode`) | Crush (`charmbracelet/crush`) | Pi (`earendil-works/pi`) | Oh My Pi (`can1357/oh-my-pi`) |
| :--- | :--- | :--- | :--- | :--- |
| **Language / Runtime** | TypeScript / Bun | Go (Bubble Tea + Fantasy + Catwalk) | TypeScript / Node | TypeScript / Bun + ~80K-line Rust core |
| **Session Storage** | SQLite (`opencode.db`: `session`/`message`/`part`) | SQLite (`.crush/crush.db`: `sessions`/`messages`/`files`, `MaxOpenConns(1)`) | Append-only JSONL Tree (`id`/`parentId`) | JSONL Tree + Blob externalization + `local://` artifacts |
| **System Prompt Size & Strategy** | Moderate + `AGENTS.md`/`CLAUDE.md` + dynamic env | Template-driven (`coder.md.tpl`) + `CRUSH.md` + `context_paths` + MCP | Ultra-minimal (<1K tokens, 4 tools), progressive disclosure | Static-first block array (cache-friendly) + dynamic footer + **TTSR** |
| **Mechanical / Zero-LLM Pruning** | `SessionCompaction.prune()` (`PRUNE_PROTECT=40K`, `PRUNE_MINIMUM=20K`, `skill` exempt) + `opencode-dcp` plugin | None built-in (Discussion `#4028` tracking) | Extension-only (`pi.on("context")`) | **`/shake`** (elides to `artifact://`), **`/handoff --local`**, **`snapcompact`** (PNG bitmap frames) |
| **LLM Summarization / Compaction** | V2 `SessionCompaction.process()` (`keep.tokens=15K`, `compaction.reserved`) | `summary.md` + `SummaryMessageID` (`auto-summarize-threshold`, 20% / flat 20K buffer; tail preserved in newer versions) | `findCutPoint` (`reserveTokens=16384`, `keepRecentTokens=20000`), `previousSummary`, `<read-files>`/`<modified-files>` | Multi-tier cascade: `shake` → `snapcompact` → context-full / `/handoff` / remote / Morph |
| **Tool Output Truncation & Spill** | `MAX_LINES=2000`, `MAX_BYTES=50 KiB` + disk spill | 256 KiB cap + fallback spill file (`#4436`) | `truncateHead`/`truncateTail` (`2000` lines, `50 KiB`) + temp file | ANSI strip + head/tail bookends + `local://<id>.log` |
| **Prompt Caching** | `ProviderTransform.applyCaching()` ephemeral breakpoints | **Active cache warming during long tool calls (`#4011`)** + session headers | Cold-cache default; community **`pi-cached-compaction`** appends summary prompt to warm tail | Static-prefix ordering + `appendOnlyContext` (now default baseline) |
| **Branching / Rewind** | Git snapshots (`/undo`); revertible compaction requested (`#32368`) | Linear sessions + file snapshots | First-class **`/tree`**, `/fork`, **`branch_summary`** via LCA | Inherits Pi's `/tree` + branch summarization + `/handoff` |
| **Subagent Isolation** | Fresh child sessions (`parentID`, `subagent_depth=2`); fork mode requested (`#58182`) | `CreateTaskSession` (`parent_session_id`), `small` model tier | Intentionally omitted (DIY via extensions) | **Git-worktree isolated** (`omp-iso`) + typed schema returns |
| **Context Extension API** | `experimental.session.compacting`, `experimental.chat.messages.transform` | MCP + prompt templates + skills (no per-turn JS hook) | `transformContext`, `convertToLlm`, `pi.on("context")`, `session_before_compact`, `session_before_tree` | Pi hooks + **TTSR** mid-stream rule engine |

---

## 5. Key Inspirations & Design Lessons (Universal, Non-Hardcoded, No-Separate-LLM Context Architecture)

Synthesizing the strongest innovations and the nastiest production bugs across all three harnesses yields a clear architectural blueprint for a **universal, model-agnostic, non-hardcoded, zero-separate-LLM** context management system:

### 5.1 High-Leverage Patterns to Adopt (Zero Separate LLM Required)
1. **Append-Only Tree/DAG Session Ledger + Content-Addressed Artifact/Blob Store (Pi + Oh My Pi):**
   - Store the canonical transcript as an immutable tree (`id`, `parentId`, typed entries) with binary blobs and oversized tool outputs externalized to addressable local artifacts (`artifact://<id>` / `local://<id>.log`).
   - Compaction/elision becomes a **non-destructive view projection** over the ledger — making every compaction **revertible** (solving OpenCode `#32368`) and enabling Git-like branching (`/tree`) without data loss.
2. **Tiered Mechanical Context Reduction Before Any Summarization (Oh My Pi `/shake` + `opencode-dcp`):**
   - Apply deterministic, zero-inference passes in order:
     - *Exact tool-call deduplication* (drop identical repeated reads/queries).
     - *Write/read superseding* (when file `X` is edited or re-read, elide earlier stale snapshots of `X` into `artifact://` stubs).
     - *Resolved error purging* (collapse failed compile/test outputs once a subsequent run succeeds).
     - *Artifact-backed elision (`/shake`)* (replace bulky old tool outputs with compact pointers + metadata rather than deleting irretrievably).
   - **Critical caveat from OpenCode `#32515`:** Never mutate historical messages *inside* a live cached prefix on every turn! Either perform mechanical pruning only at explicit **cache-epoch boundaries** (when cache TTL expires or context pressure crosses a budget gate) or structure pruning as a new compacted checkpoint.
3. **Zero-Baseline-Token Conditional Rule Injection (Oh My Pi TTSR + Pi Progressive Disclosure):**
   - Keep the base system prompt lean (<1K tokens) and static (`cwd`-independent first, dynamic footer last).
   - Load skills/docs progressively on demand (Pi) and keep specialized guardrails dormant until triggered dynamically (Oh My Pi TTSR), eliminating the persistent prompt-pollution tax seen in Crush `#1851`/`#3775`.
4. **Deterministic Provenance Tracking & Offline Handoffs (Pi `fileOperations` + Oh My Pi `/handoff --local`):**
   - Track `<read-files>`, `<modified-files>`, active commands, and open errors structurally from tool-call metadata — zero LLM needed.
   - Support deterministic local handoff manifests (`/handoff --local`) so sessions can reset cleanly with zero inference cost.
5. **Optical Archival as a Vision-Model Escape Hatch (Oh My Pi `snapcompact`):**
   - For multimodal models, deterministic local rasterization of pruned transcript frames into compact PNG sheets provides near-verbatim long-term recall with zero summarizer API calls or hallucinated drift.
6. **In-Place Tail-Append Summarization When Primary-Model Summarization *Is* Needed (`pi-cached-compaction` + Crush Cache Warming):**
   - If the primary model itself must produce a prose summary/handoff, **never** spin up a cold, reformatted prompt with a different system prompt. Keep `[System + Tools + History]` byte-identical to the warm KV-cache and append the handoff instruction at the tail (reusing 90%+ cached tokens), and keep long tool runs warm via TTL-aware heartbeats (Crush `#4011`).
7. **Token-Efficient Tool Contracts (Oh My Pi Hashline + Typed Subagent Returns):**
   - Better edit interfaces (hash-anchored edits) and schema-bounded subagent outputs prevent context bloat at the *source* rather than trying to clean up 50K tokens of failed diff retries later.

### 5.2 Hardcoded Traps & Catastrophic Failure Modes to Engineer Out
1. **Never Hardcode Flat Token Constants:** OpenCode's fixed `PRUNE_PROTECT = 40_000` / `PRUNE_MINIMUM = 20_000` and Crush's flat 20K buffer (`#3620`) fail simultaneously on 32K local models (too late/impossible) and 1M models (premature pruning or single-turn tool-batch overshoot). Derive thresholds dynamically as a **clamped function of `(model.contextWindow, model.maxOutputTokens, measuredFixedOverhead)`**, with an explicit ceiling for single-turn tool ingestion.
2. **Enforce Structural Invariants at the Serialization Boundary (Not Ad-Hoc):**
   - *Atomic `tool_use` ↔ `tool_result` pairing:* Both OpenCode (`#6605`, `#17065`, `#57373`) and Pi (`#2796`) permanently wedged sessions with HTTP 400 errors after compaction, tool errors, aborts, or tree navigation. The context builder must guarantee every `tool_use` has a paired `tool_result` (synthesizing an interrupted/error result if missing) and forbid cut-points or branch attachments between a call and its result.
   - *Non-empty content blocks:* Prevent Crush `#4780` by guaranteeing every tool result emits a non-empty canonical marker (e.g., `(no output)`).
   - *Bound ALL payload dimensions:* Truncate tool **inputs** as well as tool **outputs** (OpenCode `#64279`), bound retained **reasoning/thinking** blocks (OpenCode `#51818`), and account accurately for encrypted reasoning blobs (Oh My Pi `#2628`).
3. **Guard Against Compaction Loops, Unbounded Inputs & Partial Outputs:**
   - Bound compaction input size via chunking/mechanical pre-elision so an already-overflowed session can *always* recover (Pi `#8371`).
   - Reject any summary whose `stopReason == "max_tokens"` (Crush `#4564`).
   - Track net token reduction per maintenance pass and circuit-break when irreducible overhead prevents meaningful progress (Pi `#12483`, Oh My Pi `#9235`, OpenCode `isOverflow` loops).
   - Frame compaction checkpoints explicitly as *historical state snapshots*, never as imperative task lists, so non-Anthropic models don't self-trigger execution loops (Crush `#2551`).
4. **Decouple Metadata State from Pruned Display Views:**
   - OpenCode `#31764` (`AGENTS.md` re-attached after `Read` output was pruned) shows that provenance ("which files/rules are already active") must live in an **independent metadata index**, never inferred by scraping unpruned tool-result bodies.
5. **Respect Prefix-Cache Byte Stability Everywhere:**
   - Ban volatile strings (like `toDateString()` across midnight — OpenCode `#32622`), moving mode reminders (`#58485`), or uncoordinated plugin appends (`#43507`) inside cached prefixes; enable append-only prefix stability universally across both cloud and local (`llama.cpp`/vLLM/Ollama) backends (Oh My Pi `#3033`).
6. **Bound Every Auxiliary / Subagent Consumer:**
   - Never replay an uncompacted primary transcript into a smaller-window advisor or subagent (Oh My Pi `#8908`); project context against *each* target model's own window budget.
7. **Atomic Persistence & Garbage Collection:**
   - Use atomic writes/checksums on JSONL appends (preventing `ENOSPC` truncation from stripping tools as in Pi `#11460`), serialize SQLite writers (Crush `#2682`), and ship bounded retention/GC policies so session databases don't silently balloons to gigabytes (OpenCode `opencode.db`, Crush `#4246`).

---

## 6. Research Gaps & Verification Notes
- **Rapid V1→V2 / 2026 Churn:** All three projects evolved rapidly throughout 2025–2026 (`sst/opencode` → `anomalyco/opencode` v2, `badlogic/pi-mono` → `earendil-works/pi`, `oh-my-pi` v19+). Because this dossier was compiled via web search rather than cloning and checking out HEAD commits locally, exact line numbers or recently changed default constants (e.g., whether OpenCode's `PRUNE_PROTECT` / `MAX_BYTES` or Crush's `auto-summarize-threshold` were recently made dynamic on `main`) should be re-verified directly in source if exact implementation parity is needed.
- **Unindexed Private/Internal Details:** Exact prompt wording of OpenCode's V2 compaction prompt and Crush's latest `internal/agent/templates/summary.md` could not be retrieved verbatim via web search and are described structurally based on verified docs and issue discussions.
- **Issue Verification Standard:** Every GitHub issue and PR linked above was individually verified against GitHub search results with matching repository, number, and title; three unconfirmed issue indices encountered in secondary summaries were deliberately excluded to preserve citation integrity.

---

## 7. Primary Sources & References

### OpenCode (`anomalyco/opencode` / `opencode-ai/opencode`)
- Original Archived Repo: [https://github.com/opencode-ai/opencode](https://github.com/opencode-ai/opencode)
- Active Repository: [https://github.com/anomalyco/opencode](https://github.com/anomalyco/opencode)
- Official Documentation: [https://opencode.ai/docs](https://opencode.ai/docs)
- Community Dynamic Context Pruning Plugin (`opencode-dcp`): [https://github.com/Tarquinen/opencode-dynamic-context-pruning](https://github.com/Tarquinen/opencode-dynamic-context-pruning)
- Verified Issues:
  - [`#6605`](https://github.com/anomalyco/opencode/issues/6605) — Compaction emits orphaned `tool_use` (Anthropic 400) & inert tool-pair validator
  - [`#17065`](https://github.com/anomalyco/opencode/issues/17065) — Session compaction produces orphaned `tool_use` blocks in tool-heavy sessions
  - [`#30807`](https://github.com/anomalyco/opencode/issues/30807) — Prune clears read results causing instruction re-attachment
  - [`#31764`](https://github.com/anomalyco/opencode/issues/31764) — Compaction causes `AGENTS.md` re-attachment because `extract()` skips compacted `Read` results
  - [`#32368`](https://github.com/anomalyco/opencode/issues/32368) — Feature request: Make compaction revertible
  - [`#32515`](https://github.com/anomalyco/opencode/issues/32515) — Could `compaction.prune` invalidate provider prompt cache by mutating old tool outputs?
  - [`#32622`](https://github.com/anomalyco/opencode/issues/32622) — Daily date in cached system prefix breaks prompt cache across midnight
  - [`#43507`](https://github.com/anomalyco/opencode/issues/43507) — Prompt caching breaks when a plugin appends a message
  - [`#51818`](https://github.com/anomalyco/opencode/issues/51818) — Compaction keeps reasoning text in `recent`, making context larger post-compaction
  - [`#57373`](https://github.com/anomalyco/opencode/issues/57373) — Tool parts with `state.status: "error"` produce orphaned `tool_use` and permanently wedge session
  - [`#58182`](https://github.com/anomalyco/opencode/issues/58182) — Subagent option to start child as a fork of parent conversation
  - [`#58485`](https://github.com/anomalyco/opencode/issues/58485) — Moving plan/build reminders invalidate prompt cache and increase API costs
  - [`#64279`](https://github.com/anomalyco/opencode/issues/64279) — Tool call inputs in kept recent part are never truncated

### Crush Agent (`charmbracelet/crush`)
- Repository: [https://github.com/charmbracelet/crush](https://github.com/charmbracelet/crush)
- Multi-Provider Agent Library (`fantasy`): [https://github.com/charmbracelet/fantasy](https://github.com/charmbracelet/fantasy)
- Model Registry (`catwalk`): [https://github.com/charmbracelet/catwalk](https://github.com/charmbracelet/catwalk)
- Verified Issues & PRs:
  - [`#472`](https://github.com/charmbracelet/crush/issues/472) — Compacting session hangs
  - [`#801`](https://github.com/charmbracelet/crush/issues/801) — Prompt caching disabled for Bedrock (`disableCache: true`)
  - [`#939`](https://github.com/charmbracelet/crush/issues/939) — Offline/periodic/incremental context rebuild
  - [`#1249`](https://github.com/charmbracelet/crush/issues/1249) — Prompt re-processing performance regression (`llama.cpp`)
  - [`#1361`](https://github.com/charmbracelet/crush/issues/1361) — Stale LSP and no command to restart in a running session
  - [`#1851`](https://github.com/charmbracelet/crush/issues/1851) — Excessive context and token usage even on simple tasks
  - [`#2551`](https://github.com/charmbracelet/crush/issues/2551) — Auto-compaction summary triggers infinite Build→Compact loop
  - [`#2682`](https://github.com/charmbracelet/crush/issues/2682) — Prevent SQLite corruption (`SQLITE_NOTADB`) under concurrent subagents
  - [`#3110`](https://github.com/charmbracelet/crush/issues/3110) — Charm Hyper 0% cache hit rate regression
  - [`#3620`](https://github.com/charmbracelet/crush/issues/3620) — Flat 20K buffer on 1M-token windows allows single-turn overshoot
  - [`#3706`](https://github.com/charmbracelet/crush/issues/3706) — `x-opencode-session` header for cache routing
  - [`#3775`](https://github.com/charmbracelet/crush/issues/3775) — Prompt optimization: reduce request pollution and model distraction
  - [`#4011`](https://github.com/charmbracelet/crush/pull/4011) — `feat(agent): warm prompt cache during long tool calls`
  - [`#4246`](https://github.com/charmbracelet/crush/issues/4246) — Crush DB gets very large
  - [`#4436`](https://github.com/charmbracelet/crush/pull/4436) — `feat(mcp): cap large tool output` (256 KiB cap + spill file)
  - [`#4564`](https://github.com/charmbracelet/crush/issues/4564) — Compaction adopts summary explicitly truncated by provider (`max_tokens`)
  - [`#4780`](https://github.com/charmbracelet/crush/issues/4780) — Empty tool result text (`lsp_diagnostics`) poisons session with HTTP 400

### Pi (`badlogic/pi-mono` → `earendil-works/pi`) & Oh My Pi (`can1357/oh-my-pi`)
- Pi Repository: [https://github.com/earendil-works/pi](https://github.com/earendil-works/pi) (formerly `https://github.com/badlogic/pi-mono`)
- Pi Website & Docs: [https://pi.dev](https://pi.dev)
- Mario Zechner's Design Essay (Nov 30, 2025): [https://mariozechner.at/posts/2025-11-30-pi-coding-agent/](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/)
- Oh My Pi Repository: [https://github.com/can1357/oh-my-pi](https://github.com/can1357/oh-my-pi)
- Can Bölük's Essay on Hashline & Harnesses (Feb 12, 2026): [https://blog.can.ac/2026/02/12/the-harness-problem/](https://blog.can.ac/2026/02/12/the-harness-problem/)
- Verified Pi Issues (`earendil-works/pi`):
  - [`#2796`](https://github.com/earendil-works/pi/issues/2796) — Branching onto `tool_use` assistant entry creates unrecoverable HTTP 400
  - [`#3609`](https://github.com/earendil-works/pi/issues/3609) — Agent sends requests larger than compaction threshold
  - [`#8371`](https://github.com/earendil-works/pi/issues/8371) — Compaction input is unbounded; overflowed sessions can never be compacted
  - [`#11460`](https://github.com/earendil-works/pi/issues/11460) — Resume drops all built-in tools after `ENOSPC` orphan `parentId`
  - [`#12483`](https://github.com/earendil-works/pi/issues/12483) — Failed auto-compaction resumes work and retries indefinitely
- Verified Oh My Pi Issues (`can1357/oh-my-pi`):
  - [`#2628`](https://github.com/can1357/oh-my-pi/issues/2628) — Pre-prompt context-full compaction overcounts OpenAI encrypted reasoning
  - [`#3033`](https://github.com/can1357/oh-my-pi/issues/3033) — Prompt caching broken on local/custom providers (`shouldAutoEnableAppendOnlyContext`)
  - [`#4823`](https://github.com/can1357/oh-my-pi/issues/4823) — Subagent fails with `input exceeds context window` when compaction times out
  - [`#8908`](https://github.com/can1357/oh-my-pi/issues/8908) — Advisor's context is not compacted (replays full uncompacted transcript)
  - [`#9235`](https://github.com/can1357/oh-my-pi/issues/9235) — Compaction freed too little context to make progress
