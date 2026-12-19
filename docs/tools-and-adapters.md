# Agent Harness Tools, Features & Provider Adapters

LATTICE ships as a complete context runtime—not just an eviction algorithm—providing **37 SDK context tools**, **38 universal-namespace MCP tools**, a bounded `PureLRU` **multi-tenant HTTP/1.1 reverse proxy**, dynamic stream rules, multi-agent isolation guards, and **14 provider protocol adapters** required by modern AI agent harnesses.

---

## 1. Exposed Context Tool Suite (`HarnessToolCall`, 37 SDK Tools)

Invoke any tool via `LatticeEngine::execute_tool(call)`:

| Tool Variant | Complexity | Purpose |
| :--- | :---: | :--- |
| `FetchArtifact { hash, start_line?, end_line? }` | $O(1)$ | Lossless recovery (`R_unfold`) or surgical line-range read of any offloaded/spilled/folded payload from the SHA-256 Merkle store (guarded by strict 64-char hex validation) |
| `SearchSession { query, limit }` | $< 1\text{ ms}$ | Zero-embedding 3-stage SQLite FTS5 BM25 search cascade (`AND → phrase → OR`, preserving `_-:/.` identifiers) across the full immutable session trajectory |
| `DiscoverTools { query, category?, limit, auto_activate }` | $< 1\text{ ms}$ | Zero-baseline progressive discovery of MCP tools, `SKILL.md` skills, or workflows via BM25; injects activated schemas at the tail without mutating Zone 0 |
| `InspectContextState` | $O(1)$ | Returns live `ContextStateSnapshot` ($\lambda_t$, $B_t^*$, ARC $p_t$, Denning $\Delta^*$, EXP3 $\mathbf{w}_t$, sweeps, folds, SSA kills/faults, `temporal_conflicts`, `chunk_boundary_bleed_tokens`, `ward_tree_*`, `ucb_spread_z`, `fold_variance_unfolds`, `active_pin_leases`, `glossary_terms`, `okf_stale_nodes`, `okf_unverified_after_edit`, KV hit ratio) |
| `PinInvariant { node_id }` / `UnpinInvariant { node_id }` | $O(1)$ | Explicit user/agent pinning/unpinning into non-evictable logical floor $S_{\text{pin}}$ (clearing `pinned_override` cleanly on unpin) |
| `PinWithLease { node_id, ttl_turns }` | $O(1)$ | Pins a node into $S_{\text{pin}}$ via a saturating, turn-bounded `PinLease` expiring deterministically after `ttl_turns` (immune to LMCache `#2954`) |
| `ListPins` | $O(|P|)$ | Lists all currently pinned nodes, active lease refcounts, and expiration turns |
| `BranchContext { branch_name, from_node? }` | $O(1)$ | Git-like non-destructive DAG branching (atomic `ToolSpan` anchor guarantees zero Pi `#2796` crashes) |
| `SwitchBranch { branch_name }` | $O(1)$ | Switch active trajectory branch cleanly (resets `ClosedBlockWardTree` & `node_vecs` safely) |
| `RewindContext { target_node }` | $O(1)$ | Non-destructive branch rewind to an earlier ancestor (resets TTSR fired rules & repairs dangling live aliases) |
| `MergeSubagentBranch { branch_name, strategy }` | $O(|E|)$ | Merges a divergent subagent/exploration branch back into the active branch using `DagLedger::lowest_common_ancestor` + `SsaTracker::record_phi_merge` |
| `GenerateRepoMap { files, active_files, active_symbols, token_budget }` | Near-linear | Aider-inspired zero-LLM Personalized PageRank + binary-search packed Repository Map |
| `ListSymbols { resource_or_hash }` | $O(n)$ | Serena-style zero-regex Polyglot Lexical FSM symbol outline (name, kind, signature, line range) for any ingested file or Merkle artifact |
| `ReadSymbol { resource_or_hash, symbol_name }` | $O(n)$ | Serena-style surgical single-symbol body reader from Merkle storage without flooding context with an entire file |
| `ExplainTokenAttribution { top_k }` | $O(|N| \log |N|)$ | Explains exact per-node and per-zone token share, status (`Full`/`Crushed`/`Stub`/`Fold`/`LiveAlias`), pin reason, and eviction pressure |
| `ForecastContextBudget { upcoming_turns }` | $O(|N|)$ | Forecasts projected token growth, turns until `LazySweep` break-even, and estimated prefix-cached vs uncached API cost |
| `CompactWithFocus { focus_query, preserve_nodes }` | Near-linear | Runs an immediate user/agent-guided focused compaction (`apply_sweep_rewrites_v9` compact stubs), pinning focus-matched nodes and explicit `preserve_nodes` while reclaiming cold spans |
| `ExportHandoffPacket` | $O(|N|)$ | Exports a structured, lossless cross-agent/cross-session handoff packet (pinned constraints, artifact trail with SSA versions, grounded decisions, active DOX contracts, verified lessons) |
| `BrowseContextTree { depth }` | $O(|N|)$ | OpenViking-style L0 (session summary) / L1 (zone & epoch folders) / L2 (leaf node outlines) hierarchical browser of active context |
| `SpawnSubagent { ... }` | $O(|R|)$ | Launches an isolated child subagent with default-deny `ToolCapabilities` filtering (`is_readonly_safe`), exclusive write locks, zero-copy Merkle discovery pointers, and shared chunk-aligned prefix inheritance |
| `CommitSubagentHandoff { handoff }` | $O(|R|)$ | Validates typed handoff findings/evidence, commits results, and releases exclusive write locks |
| `RegisterContract { scope_path, markdown }` | $O(|P|)$ | Parses and registers a hierarchical DOX scoped contract (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.cursorrules`, `copilot-instructions.md`) without mutating Zone 0 |
| `InspectDoxContracts` | $O(|S|)$ | Returns currently active path-walked DOX scoped contracts and any SSA-dirty contract drift reminders |
| `RecordDecision { scenario, choice, rationale, premises, confidence? }` | $O(|P|)$ | Records a provenance-bound architectural/debugging decision into `DecisionLedger` and DRed `TruthMaintenanceGraph` |
| `FindPrecedents { query, limit }` | $< 1\text{ ms}$ | Zero-LLM Jaccard + token-overlap + `GlossaryGraph` precedent lookup over grounded decisions (following `superseded_by` chains) |
| `QueryBitemporal { valid_at, known_at }` | $O(|N|)$ | Bitemporal `as_of(valid_at, known_at)` historical slice query over the Allen-13 `BitemporalIndex` |
| `ForgetSemantic { query, reason, dry_run }` | Near-linear | Atomic 10-layer Cryptographic Erasure Coordinator scrubbing active + inactive branches (`all_nodes()`), `canonical_args_json`, `active_folds`, `DecisionLedger`, MerkleStore, FTS5, BM25/PPMI, Graph, surgical WardTree purge, Glossary, Bitemporal, Trust, TMS, disk WAL rewrite, and advisory LMCache `/evict` -> SHA-256 `ErasureReceipt` |
| `InspectProfile` | $O(|E|)$ | Returns `ProfileSnapshot` of cache-optimal Dual-Timescale Static vs. Dynamic Profile state |
| `RegisterGlossaryLinks { links }` | $O(|L| \alpha(n))$ | Registers deterministic union-find synonym/acronym/related links into `GlossaryGraph` (`k8s ↔ kubernetes`, `wal ↔ write_ahead_log`, etc.) |
| `ValidateOkfBundle { root_dir }` | Near-linear | Validates an OKF v0.3 Markdown+YAML knowledge bundle directory with strict canonical symlink containment |
| `IngestOkfBundle { root_dir }` | Near-linear | Parses and ingests a validated OKF v0.3 bundle into LATTICE (contracts, `GlossaryGraph`, `TrustLattice`, `BitemporalIndex`, footnote DRed premises & `DecisionLedger`) |
| `ExportOkfBundle { output_dir }` | Near-linear | Exports active LATTICE contracts, grounded decisions, glossary links, and verified lessons into a compliant OKF v0.3 directory bundle with `x-*` metadata preserved |
| `EvaluateSubagentSplit { access_mode, requested_write_paths, estimated_trace_tokens, estimated_handoff_tokens, estimated_brief_tokens }` | $O(|R|)$ | Analytical DeepSeek-V3.2 / MiniMax Subagent Split Gate weighing context-isolation benefit $\gamma_{\text{rot}}(u)$ against briefing/coordination/prefix-rebuild tax and write-lock conflicts |
| `TriggerMarkovReset { keep_recent_tail }` | Near-linear | Executes an *IterResearch*-inspired zero-LLM deterministic Markovian horizon reset into a lossless `MARKOV_STATE_CAPSULE` while preserving `PendingUserAsks` Host Backstops & pinned invariants |
| `InspectLoopAndBackstops` | $O(1)$ | Returns live 3-tier `LoopGuardReport` ($k$-cycles, LZ77 collapse, marathon-thinking velocity, transcription drift), pending/completed Host Backstops, active plan items, and subagent statuses |
| `InspectStorageAndPrefetch` | $O(1)$ | Returns `StorageAndPrefetchReport`: prefill/phase warmup seeds, 2-step Markov lookahead edges/shields/prefetches/hit rate, 2-tier HBM+SSD split, 4 KiB cold packfile page telemetry & Merkle object count |

*(Total: 37 `HarnessToolCall` variants — counting `PinInvariant` and `UnpinInvariant` separately.)*

---

## 2. Zero-Baseline Progressive Disclosure, Multi-Harness DOX & Single-Pass TTSR

### Progressive Tool & Skill Router (`features/tools_router.rs`)
* **Root Prefix Stability:** Core Zone 0 tools are sorted canonically and frozen at session init.
* **MCP Scale Immunity:** Register 20–500+ MCP tools or 3-level `SKILL.md` skills into SQLite FTS5 at **0 baseline prompt tokens**. Only discovered extensions render at the prompt tail.

### Multi-Harness DOX Contract Semilattice (`features/contracts.rs`) & Schema-Key-Intersection TOIN (`features/telemetry.rs`)
* **Path-Walk Scoping (`ContractLattice`):** Automatically walks `root → ... → target` across `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.cursorrules`, and `copilot-instructions.md` into Zone 3 (0 Zone-0 KV-cache busts), enforces monotone non-weakening safety rules, verifies completion commands via argv tokenization (`tokenize_command_argv` + `contains_shell_chaining`), and flags mutated scopes dirty until verified.
* **Schema-Key-Intersection Bayesian TOIN (`ToolTelemetryMatrix`):** Tracks per-`(tool_name, ContentKind)` post-crush `FetchArtifact` unfold rates via a Beta(1, 3) posterior and intersects observed JSON/tabular schema keys against later agent references.
* **Zero-Regex `PrefixCacheAligner` (`features/prefix_aligner.rs`):** Combines a Turn-1 single-pass $O(n)$ Byte DFA (preserving static Git SHAs) with Turn $\ge 2$ Cross-Turn Token-Diff volatility hoisting (`<LATTICE_VOLATILE_DIFF_k>`) and multi-block-safe `stabilize_zone0_blocks`.

### Single-Pass `RegexSet` TTSR (`features/ttsr.rs`)
* Register dormant user-supplied engineering rules (`StreamRuleSpec`) occupying **0 baseline tokens**; compiled into a single-pass `RegexSet` automaton (`O(|stream|)`).
* Fired rule IDs persist in `InvariantGuard` and emit their active instructions directly into Zone 3 (structurally immune to OpenCode `#31764`).

---

## 3. Multi-Agent Context Isolation & 2D Product IFC (`features/subagents.rs`, `features/trust.rs`)

Eliminates MAST multi-agent failure modes (`FC2`, `FM-1.3`, Cosmic Stack `#74`, Codex multi-GB cloning) and cross-tool exfiltration:

1. **Default-Deny `ToolCapabilities` & 2D Product IFC:** `ReadOnly` subagents enforce `!ToolCapabilities::classify(tool, &[]).is_readonly_safe()`, physically blocking `run_command`, `bash`, `apply_patch`, and unknown tools. `TrustLattice` tracks `TrustTier × ConfidentialityTier` via `propagate_ifc` and `check_sink_policy` (blocking `Secret`-tainted data from untrusted network sinks and `Quarantined` payloads from shell sinks).
2. **Single-Writer / Multi-Reader Locks:** `ExclusiveWriter` subagents acquire resource-covering locks (`ResourceKey::covers()`); concurrent overlapping writers are rejected with `LatticeError::SubagentViolation`.
3. **Zero-Copy Discovery Sharing & LCA + SSA $\phi$-Merge:** Parents share `BTreeMap<Resource, (SsaVersion, ArtifactHash)>` pointers, and `MergeSubagentBranch` reconciles diverged branches via `lowest_common_ancestor` + `SsaTracker::record_phi_merge`.
4. **Shared Chunk-Aligned Prefix Inheritance (`spawn_with_prefix_envelope` & `reclaim_expired_leases`):** Child subagents inherit parent `inherited_zone0_hash`, `inherited_cache_salt`, and `shared_core_readonly_tools` in Zone 0 while rendering child objectives in Zone 3.

---

## 4. Universal Provider Protocol Adapters (`features/adapters.rs`)

`ProtocolAdapter::render()` and `render_with_options()` adapt the canonical DAG view for **14 target provider grammars** (18 `--model` presets), followed by an $O(n)$ pre-flight validator (`verify_rendered`) guaranteeing 0% HTTP 400 crashes:

| `ProviderKind` | Role & Tool Grammar | Reasoning Lifecycle | Caching Behavior |
| :--- | :--- | :--- | :--- |
| `Anthropic` | Strict role alternation; `tool_result` in `user`; non-empty text | Opaque signed `thinking` preserved cleanly | Explicit `cache_control` breakpoints on Zone 0 + pre-tail history; native `defer_loading` |
| `OpenAiResponses` | `assistant` tool call + `tool` output | Opaque `encrypted_content` preserved verbatim | Automatic prefix cache (`>= 1024` tok, 128-tok chunks) |
| `OpenAiChat` | Standard chat completions (`tool` role) | Stripped unless supported | Automatic prefix cache (`>= 1024` tok, 128-tok chunks) |
| `DeepSeekV32` | Standard `tool` role; proxy strips invalid sampling params in thinking mode | **Turn-scoped retention:** kept verbatim inside active `user_turn_epoch`, stripped cleanly on prior turns | 64-token automatic disk prefix cache (10:1 `V3.2`, 30:1 `V4-Pro`, 50:1 `V4.1-Flash` + `defer_loading`) |
| `MiniMax` | Standard `tool` role; proxy enforces `reasoning_split: true` | **Interleaved Thinking** preserved across trajectory + piggybacked/amortized Ski-Rental clear | 16-tok MSA2/M4 blocks (16:1 discount on `M4`, 10:1 `M3`/`M3.1-Flash`) + TITO wire freeze |
| `MFlashKv` | Standard `tool` role; proxy enforces `reasoning_split: true` | **Interleaved Thinking** preserved + piggybacked Ski-Rental clear | 2-tier HBM hot pool (`8,192` tok, `$0.05/M`) + 4 KiB NVMe SSD overflow (`$0.14/M`, 16-tok blocks) modeled in `LazySweep::evaluate_v11` & `solve_goldilocks_context_v11` |
| `ZaiGlm` | Standard `tool` role; proxy enforces GLM-5.4 forced-thinking guard (`disabled` → `enabled` + `low`) | **Preserved Thinking** (`clear_thinking` governed by exact Ski-Rental crossover + piggybacked sweep) | 64-tok blocks (`GLM-4.7`/`5`/`5.4` 1M) + TITO verbatim wire-byte freeze |
| `QwenDashScope` | Standard `tool` role + optional Qwen3-Coder XML (`format_qwen_xml_tool_call`) + `QWEN.md` contracts | Empty `<think>\n\n</think>` Jinja scaffolds stripped; substantive thinking Ski-Rental governed | Up to 4 explicit `cache_control` breakpoints + 10:1 cache discount + `defer_loading` |
| `QwenHybridLinear` | Standard `tool` role + `QWEN.md` contracts | Empty `<think>\n\n</think>` stripped; higher Ski-Rental break-even accounting for recurrent replay | 75% Gated DeltaNet recurrent suffix-replay penalty (`1 + 0.35 * r_hyb`) in `LazySweep::evaluate_v10` |
| `LmCachePrefix` | Standard OpenAI/vLLM chat grammar + rolling chunk-chain alignment | Preserved | 256-token chunk-aligned distributed prefix cache + HMAC-SHA256 `cache_salt` isolation |
| `LmCacheBlend` | SSA/PDG-gated `LMCACHE_BLEND_SEPARATOR` (`"\n # # \n"`) framing around read-only decoupled chunks | Preserved | 256-token CacheBlend non-prefix KV reuse (`r = 0.15` HKVD recompute costing + `(u_eff^2).max(1 - r)` LazySweep clash floor) |
| `BasinKVLocal` | Local paged-KV OpenAI/vLLM chat grammar + pricing-derived incumbent hysteresis | Preserved | `B = 16` fine-grained local paged KV blocks (`ModelSpec::basinkv_256k()`) |
| `PortalNative` | Unmodified physical prefix + `portal_visibility_mask: Vec<bool>` | Preserved | ~98% radix KV-cache reuse with $P_{\text{buy}} \to 0$ |
| `Generic` | Provider-agnostic canonical messages | Safe default | Adapts cleanly to cached or uncached (`rho = 1.0`) serving |

---

## 5. Drop-In 38-Tool Bounded-`PureLRU` Multi-Tenant MCP Server (`lattice mcp`) & HTTP Reverse Proxy (`lattice proxy`) (`v0.0.11`)

- **MCP JSON-RPC 2.0 Stdio Server (`lattice/src/server/mcp.rs`):** Implements MCP `2024-11-05` (`initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`) with 18 `--model <preset>` selections (`anthropic-200k`, `openai-128k`, `deepseek-128k`, `deepseek-v4-pro`, `deepseek-v41-flash`, `minimax-m4`, `mflashkv-1m`, `minimax-m3`, `minimax-m31-flash`, `glm-47`, `glm-5`, `glm-54`, `qwen-dashscope`, `qwen-hybrid-linear`, `local-32k`, `lmcache-prefix`, `lmcache-blend`, `portal-128k`), deterministic $O(1)$ **`PureLruPool`** bounding (`--max-namespaces`, default `256`) with transparent disk spill/reload + 4 KiB cold packfile (`--state-dir`), and **universal per-call `namespace` isolation on all 38 MCP tools**:
  - *Core Compression, Retrieval & Inspection:* `lattice_compress`, `lattice_fetch_artifact`, `lattice_search_session`, `lattice_discover_tools`, `lattice_inspect_state`, `lattice_inspect_storage_and_prefetch`, `lattice_explain_attribution`, `lattice_forecast_budget`, `lattice_compact_with_focus`, `lattice_trigger_markov_reset`, `lattice_inspect_loop_and_backstops`, `lattice_export_handoff`, `lattice_browse_context_tree`
  - *Code & Symbol Navigation:* `lattice_repo_map`, `lattice_list_symbols`, `lattice_read_symbol`
  - *Pinning, DAG Branching & Subagent Orchestration:* `lattice_pin_invariant`, `lattice_unpin_invariant`, `lattice_pin_with_lease`, `lattice_list_pins`, `lattice_branch_context`, `lattice_switch_branch`, `lattice_rewind_context`, `lattice_merge_subagent_branch`, `lattice_evaluate_subagent_split`, `lattice_spawn_subagent`, `lattice_commit_subagent_handoff`
  - *Contracts, Epistemic Memory, Erasure & OKF v0.3:* `lattice_register_contract`, `lattice_inspect_dox`, `lattice_record_decision`, `lattice_find_precedents`, `lattice_query_bitemporal`, `lattice_forget_semantic`, `lattice_inspect_profile`, `lattice_register_glossary_links`, `lattice_validate_okf_bundle`, `lattice_ingest_okf_bundle`, `lattice_export_okf_bundle`
- **HTTP/1.1 Reverse Proxy (`lattice/src/server/proxy.rs`):** Intercepts Anthropic `/v1/messages`, OpenAI/DeepSeek/MiniMax/MFlashKV/Z.ai/Qwen/vLLM `/v1/chat/completions`, and OpenAI `/v1/responses` with bounded `PureLruPool` multi-tenant eviction (`--max-namespaces`, default `256`) exposing `namespace_lru_hits`, `namespace_lru_evictions`, and `namespace_capacity_limit` on `GET /lattice/stats`, GLM-5.4 forced-thinking HTTP-400 protection, DeepSeek thinking sampling-param stripping, MiniMax/MFlashKV `reasoning_split: true` injection, `--model <preset>` (all 18 presets), 64 MiB HTTP body cap, `/ns/<namespace>/...`, `/lattice/attribution`, `/lattice/compact`, `/lattice/forget`, CVE-2025-46570 HMAC-SHA256 `cache_salt`, wire-level quarantine + `lmcache.skip_save`, and fail-open LMCache `/evict`.
