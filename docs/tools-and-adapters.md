# Agent Harness Tools, Features & Provider Adapters

LATTICE ships as a complete context runtime—not just an eviction algorithm—providing every context tool, dynamic rule mechanism, multi-agent isolation guard, and provider protocol adapter required by modern AI agent harnesses.

---

## 1. Exposed Context Tool Suite (`HarnessToolCall`)

Invoke any tool via `LatticeEngine::execute_tool(call)`:

| Tool Variant | Complexity | Purpose |
| :--- | :---: | :--- |
| `FetchArtifact { hash, start_line?, end_line? }` | $O(1)$ | Lossless recovery (`R_unfold`) or surgical line-range read of any offloaded/spilled/folded payload from the SHA-256 Merkle store |
| `SearchSession { query, limit }` | $< 1\text{ ms}$ | Zero-embedding SQLite FTS5 BM25 search across the full immutable session trajectory (including stubbed history) |
| `DiscoverTools { query, category?, limit, auto_activate }` | $< 1\text{ ms}$ | Zero-baseline progressive discovery of MCP tools, `SKILL.md` skills, or workflows via BM25; injects activated schemas at the tail without mutating Zone 0 |
| `InspectContextState` | $O(1)$ | Returns live `ContextStateSnapshot` ($\lambda_t$, $B_t^*$, ARC $p_t$, Denning $\Delta^*$, EXP3 $\mathbf{w}_t$, sweeps, folds, SSA kills/faults, `temporal_conflicts`, KV hit ratio) |
| `PinInvariant { node_id }` / `UnpinInvariant` | $O(1)$ | Explicit user/agent pinning into non-evictable logical floor $S_{\text{pin}}$ |
| `BranchContext { branch_name, from_node? }` | $O(1)$ | Git-like non-destructive DAG branching (atomic `ToolSpan` anchor guarantees zero Pi `#2796` crashes) |
| `SwitchBranch { branch_name }` | $O(1)$ | Switch active trajectory branch cleanly |
| `RewindContext { target_node }` | $O(1)$ | Non-destructive branch rewind to an earlier ancestor (resets TTSR fired rules) |
| `GenerateRepoMap { files, active_files, active_symbols, token_budget }` | Near-linear | Aider-inspired zero-LLM Personalized PageRank + binary-search packed Repository Map |
| `SpawnSubagent { ... }` | $O(|R|)$ | Launches an isolated child subagent with physically filtered tools, write locks, zero-copy Merkle discovery pointers, and inherited verified Failure→Fix lessons |
| `CommitSubagentHandoff { handoff }` | $O(|R|)$ | Validates typed handoff findings/evidence, commits results, and releases exclusive write locks |
| `RegisterContract { scope_path, markdown }` | $O(|P|)$ | Parses and registers a hierarchical DOX `AGENTS.md` scoped contract (with non-weakening invariants & verification command) without mutating Zone 0 |
| `InspectDoxContracts` | $O(|S|)$ | Returns currently active path-walked DOX scoped contracts and any SSA-dirty contract drift reminders |
| `RecordDecision { scenario, choice, rationale, premises, confidence? }` | $O(|P|)$ | Records a provenance-bound architectural/debugging decision into `DecisionLedger` and DRed `TruthMaintenanceGraph` (auto-retracted if premises change or are erased) |
| `FindPrecedents { query, limit }` | $< 1\text{ ms}$ | Zero-LLM Jaccard + token-overlap precedent lookup over grounded (non-retracted) decisions |
| `QueryBitemporal { valid_at, known_at }` | $O(|N|)$ | Bitemporal `as_of(valid_at, known_at)` historical slice query over the Allen-13 `BitemporalIndex` |
| `ForgetSemantic { query, reason, dry_run }` | Near-linear | Atomic 9-layer Cryptographic Erasure Coordinator (supports `dry_run` preview + real purge across DAG, MerkleStore, FTS5, BM25/PPMI, Graph, Bitemporal, Trust, DRed TMS, DecisionLedger) returning a SHA-256 `ErasureReceipt` |
| `InspectProfile` | $O(|E|)$ | Returns `ProfileSnapshot` of cache-optimal Dual-Timescale Static vs. Dynamic Profile state |

---

## 2. Zero-Baseline Progressive Disclosure & TTSR

### Progressive Tool & Skill Router (`features/tools_router.rs`)
* **Root Prefix Stability:** Core Zone 0 tools are sorted canonically and frozen at session init.
* **MCP Scale Immunity:** Register 20–500+ MCP tools or 3-level `SKILL.md` skills into SQLite FTS5 at **0 baseline prompt tokens**. Only discovered extensions (capped by `max_active_extensions`) render at the prompt tail, eliminating LongFuncEval parameter-mismatch collapse (95% → 65% at 20+ tools) and Bug B4 cache invalidation.

### Hierarchical DOX Contract Semilattice (`features/contracts.rs`) & Online Bayesian TOIN (`features/telemetry.rs`)
* **Path-Walk Scoping (`ContractLattice`):** Any `ToolEffect::Read`/`Write` on `crates/auth/src/jwt.rs` auto-walks `root → crates → crates/auth` into Zone 3 (0 Zone-0 KV-cache busts), enforcing monotone non-weakening root safety rules and flagging mutated scopes as `DirtyContractsNeedDoxPass` until their `Verification` command passes.
* **Self-Calibrating Bayesian TOIN (`ToolTelemetryMatrix`):** Tracks per-`(tool_name, ContentKind)` post-crush `FetchArtifact` unfold rates via a Beta(1, 3) posterior and forward-referenced JSON keys—automatically relaxing compression aggressiveness for fault-prone tools with zero hardcoded rules.
* **PrefixCacheAligner (`features/prefix_aligner.rs`):** Extracts volatile timestamps, UUIDs, JWTs, and hex nonces from Zone 0 into canonical placeholders, hoists live bindings into Zone 3, and cryptographically audits the Byte-Faithful Frozen Prefix Invariant.

### Time-Traveling Stream Rules — TTSR (`features/ttsr.rs`)
* Register dormant regex-guarded engineering rules (`StreamRuleSpec`) occupying **0 baseline tokens**.
* `inspect_stream()` monitors assistant chunks / tool arguments and triggers a one-time `TtsrInterrupt` (rollback + rule injection) only when a rule actually matches.
* Fired rule IDs persist in `InvariantGuard` decoupled from pruned messages (structurally immune to OpenCode `#31764`).

---

## 3. Multi-Agent Context Isolation (`features/subagents.rs`)

Eliminates MAST multi-agent failure modes (`FC2` 32.35% misalignment, `FM-1.3` 15.7% duplicate reads, Cosmic Stack `#74` tool escape, and Codex multi-GB history cloning):

1. **Physically Filtered Tool Registries:** `ReadOnly` subagents have all mutating/shell/control tools physically stripped from `allowed_tools` and enforced via `authorize_tool_call()`.
2. **Single-Writer / Multi-Reader Locks:** `ExclusiveWriter` subagents acquire resource-covering locks (`ResourceKey::covers()`); concurrent overlapping writers are rejected with `LatticeError::SubagentViolation`.
3. **Zero-Copy Discovery Sharing:** Parents pass `BTreeMap<Resource, (SsaVersion, ArtifactHash)>` pointers instead of duplicating raw transcripts.
4. **Typed Handoff Contracts (`SubagentHandoff`):** Requires structured `findings`, `evidence_pointers`, `unresolved_risks`, and `full_trace_artifact` hash.
5. **Recursive Depth Guard:** Enforces `depth <= max_depth`.

---

## 4. Universal Provider Protocol Adapters (`features/adapters.rs`)

`ProtocolAdapter::render()` adapts the canonical DAG view for **6 target provider grammars**, followed by an $O(n)$ pre-flight validator (`verify_rendered`) guaranteeing 0% HTTP 400 crashes:

| `ProviderKind` | Role & Tool Grammar | Reasoning Lifecycle | Caching Behavior |
| :--- | :--- | :--- | :--- |
| `Anthropic` | Strict role alternation; `tool_result` in `user`; non-empty text | Opaque signed `thinking` preserved cleanly | Explicit `cache_control` breakpoints on Zone 0 + pre-tail history |
| `OpenAiResponses` | `assistant` tool call + `tool` output | Opaque `encrypted_content` preserved verbatim | Automatic prefix cache (`>= 1024` tok) |
| `OpenAiChat` | Standard chat completions (`tool` role) | Stripped unless supported | Automatic prefix cache |
| `DeepSeekV32` | Standard `tool` role | **Turn-scoped retention:** kept verbatim inside active `user_turn_epoch`, stripped cleanly on prior turns | 64-token automatic disk prefix cache |
| `PortalNative` | Unmodified physical prefix + `portal_visibility_mask: Vec<bool>` | Preserved | ~98% radix KV-cache reuse with $P_{\text{buy}} \to 0$ |
| `Generic` | Provider-agnostic canonical messages | Safe default | Adapts cleanly to cached or uncached (`rho = 1.0`) serving |

Includes `PrefixStabilityMonitor` (live Zone 0 SHA-256 bust audit + simulated/wire KV hit ratio) and Crush-inspired `needs_cache_keepalive(idle_secs, cache_ttl_secs)` for active cache warming during long tool runs.

---

## 5. Drop-In Multi-Tenant MCP Server (`lattice mcp`) & Namespaced HTTP Reverse Proxy (`lattice proxy`) (`v0.0.5`)

- **MCP JSON-RPC 2.0 Stdio Server (`lattice/src/server/mcp.rs`):** Implements MCP `2024-11-05` (`initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`) with optional per-call multi-tenant `namespace` isolation and crash-safe cross-restart `epistemic_state.json` persistence (`--state-dir`), exposing **13 MCP tools**: `lattice_compress`, `lattice_fetch_artifact`, `lattice_search_session`, `lattice_discover_tools`, `lattice_register_contract`, `lattice_inspect_dox`, `lattice_repo_map`, `lattice_inspect_state`, `lattice_record_decision`, `lattice_find_precedents`, `lattice_query_bitemporal`, `lattice_forget_semantic`, and `lattice_inspect_profile`.
- **HTTP/1.1 Reverse Proxy (`lattice/src/server/proxy.rs`):** Intercepts Anthropic `/v1/messages`, OpenAI/DeepSeek `/v1/chat/completions`, and OpenAI `/v1/responses` with:
  - Multi-tenant namespace isolation via `/ns/<namespace>/...` path prefix (stripped before forwarding upstream) or `x-lattice-namespace` header
  - Wire-level zero-LLM indirect prompt-injection quarantine (`screen_security_hazards`) across Anthropic `tool_result`, OpenAI `role: "tool"`, and Responses `function_call_output` payloads (`injections_quarantined` in `ProxyStats`), archiving raw payloads losslessly in `MerkleStore` for `GET /lattice/artifact/<hash>` forensics
  - SHA-256 request idempotency deduplication via `x-idempotency-key` (`idempotent_replays` in `ProxyStats`) preventing duplicate archiving/billing on client retries
  - Atomic cryptographic erasure via `POST /lattice/forget` (or `/ns/<ns>/lattice/forget`) scrubbing engine layers, disk `trajectory.jsonl` WAL + `epistemic_state.json`, AND proxy `frozen_transform_cache` and `idempotency_cache`, returning JSON `ErasureReceipt`
  - Zone-0 volatile token hoisting (`PrefixCacheAligner`)
  - Memoized `sha256(raw) -> crushed_text` live-zone compression guaranteeing 100% Byte-Faithful Frozen Prefixes across repeated turns
  - Lossless Merkle archival (`GET /lattice/artifact/<hash>`)
  - SSE streaming passthrough, strict fail-open on malformed JSON, live upstream `usage` bytes/token calibration, and `GET /health` + `GET /lattice/stats`.
