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
| `InspectContextState` | $O(1)$ | Returns live `ContextStateSnapshot` ($\lambda_t$, $B_t^*$, ARC $p_t$, Denning $\Delta^*$, EXP3 $\mathbf{w}_t$, sweeps, folds, SSA kills/faults, `temporal_conflicts`, `chunk_boundary_bleed_tokens`, `ward_tree_*` incl. `b4`/`b2` buckets, quant bytes, bit-plane skips & co-fetched buckets, `ucb_spread_z`, `fold_variance_unfolds`, `active_pin_leases`, `glossary_terms`, `okf_stale_nodes`, `okf_unverified_after_edit`, KV hit ratio) |
| `PinInvariant { node_id }` / `UnpinInvariant` | $O(1)$ | Explicit user/agent pinning into non-evictable logical floor $S_{\text{pin}}$ via saturating turn-bounded `PinLease` (`pin_with_lease` / `expire_leases`, immune to LMCache `#2954` refcount underflow) |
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
| `ForgetSemantic { query, reason, dry_run }` | Near-linear | Atomic 10-layer Cryptographic Erasure Coordinator (supports `dry_run` preview + real purge across DAG, WAL disk rewrite, MerkleStore, FTS5, BM25/PPMI, Graph, surgical single-node WardTree purge, GlossaryGraph, Bitemporal, Trust, DRed TMS, DecisionLedger, plus fail-open proxy LMCache `/evict`) returning a SHA-256 `ErasureReceipt` |
| `InspectProfile` | $O(|E|)$ | Returns `ProfileSnapshot` of cache-optimal Dual-Timescale Static vs. Dynamic Profile state |
| `RegisterGlossaryLinks { links }` | $O(|L| \alpha(n))$ | Registers deterministic union-find synonym/acronym/related links into `GlossaryGraph` for zero-overlap NoLiMa recall (`k8s ↔ kubernetes`, `wal ↔ write_ahead_log`, etc.) |
| `ValidateOkfBundle { root_dir }` | Near-linear | Validates an OKF v0.3 Markdown+YAML knowledge bundle directory (checks YAML frontmatter, §6.2 relative links, strict canonical symlink containment inside bundle root, skips untyped `.md` safely) |
| `IngestOkfBundle { root_dir }` | Near-linear | Parses and ingests a validated OKF v0.3 bundle into LATTICE (contracts, `GlossaryGraph`, `TrustLattice` `verified.at >= generated.at`, `BitemporalIndex` `review_after`, footnote DRed premises & `DecisionLedger`) |
| `ExportOkfBundle { output_dir }` | Near-linear | Exports active LATTICE contracts, grounded decisions, glossary links, and verified lessons into a compliant OKF v0.3 directory bundle with `x-*` metadata preserved |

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
6. **Shared Chunk-Aligned Prefix Inheritance (`spawn_with_prefix_envelope` & `reclaim_expired_leases`):** Child subagents inherit parent `inherited_zone0_hash`, `inherited_cache_salt`, `shared_prefix_chunk_alignment`, and `shared_core_readonly_tools` in Zone 0 while emitting child-specific objective and delta tools strictly in Zone 3 (`render_zone3_assignment`), preserving ~85%+ parent→child KV prefix reuse on vLLM/LMCache/Anthropic/OpenAI while expiring leaked child locks automatically at `lease_expires_at_turn`.

---

## 4. Universal Provider Protocol Adapters (`features/adapters.rs`)

`ProtocolAdapter::render()` and `render_with_options()` adapt the canonical DAG view for **9 target provider grammars**, followed by an $O(n)$ pre-flight validator (`verify_rendered`) guaranteeing 0% HTTP 400 crashes:

| `ProviderKind` | Role & Tool Grammar | Reasoning Lifecycle | Caching Behavior |
| :--- | :--- | :--- | :--- |
| `Anthropic` | Strict role alternation; `tool_result` in `user`; non-empty text | Opaque signed `thinking` preserved cleanly | Explicit `cache_control` breakpoints on Zone 0 + pre-tail history |
| `OpenAiResponses` | `assistant` tool call + `tool` output | Opaque `encrypted_content` preserved verbatim | Automatic prefix cache (`>= 1024` tok, 128-tok chunks) |
| `OpenAiChat` | Standard chat completions (`tool` role) | Stripped unless supported | Automatic prefix cache (`>= 1024` tok, 128-tok chunks) |
| `DeepSeekV32` | Standard `tool` role | **Turn-scoped retention:** kept verbatim inside active `user_turn_epoch`, stripped cleanly on prior turns | 64-token automatic disk prefix cache |
| `LmCachePrefix` | Standard OpenAI/vLLM chat grammar + rolling chunk-chain alignment | Preserved | 256-token chunk-aligned distributed prefix cache + HMAC-SHA256 `cache_salt` isolation |
| `LmCacheBlend` | SSA/PDG-gated `LMCACHE_BLEND_SEPARATOR` (`"\n # # \n"`) framing around read-only decoupled chunks | Preserved | 256-token CacheBlend non-prefix KV reuse (`r = 0.15` HKVD recompute costing + `(u_eff^2).max(1 - r)` LazySweep stale-clash floor) |
| `BasinKVLocal` | Local paged-KV OpenAI/vLLM chat grammar + pricing-derived incumbent hysteresis | Preserved | `B = 16` fine-grained local paged KV blocks (`ModelSpec::basinkv_256k()`) |
| `PortalNative` | Unmodified physical prefix + `portal_visibility_mask: Vec<bool>` | Preserved | ~98% radix KV-cache reuse with $P_{\text{buy}} \to 0$ |
| `Generic` | Provider-agnostic canonical messages | Safe default | Adapts cleanly to cached or uncached (`rho = 1.0`) serving |

Includes `PrefixStabilityMonitor` (live Zone 0 SHA-256 bust audit, zero-alloc `ByteCounter` + collision-free `ToolResultCacheKey` memoization + reused `last_stable_hashes()`, symmetric physical block-floored & CacheBlend KV hit ratio, O($|\text{messages}|$) rolling chunk divergence, `chunk_boundary_bleed_tokens`, `first_diverged_chunk_idx`) and Crush-inspired `needs_cache_keepalive(idle_secs, cache_ttl_secs)` for active cache warming during long tool runs.

---

## 5. Drop-In Multi-Tenant MCP Server (`lattice mcp`) & Namespaced HTTP Reverse Proxy (`lattice proxy`) (`v0.0.8`)

- **MCP JSON-RPC 2.0 Stdio Server (`lattice/src/server/mcp.rs`):** Implements MCP `2024-11-05` (`initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`) with optional per-call multi-tenant `namespace` isolation and crash-safe cross-restart `epistemic_state.json` persistence (`--state-dir`), exposing **17 MCP tools**: `lattice_compress`, `lattice_fetch_artifact`, `lattice_search_session`, `lattice_discover_tools`, `lattice_register_contract`, `lattice_inspect_dox`, `lattice_repo_map`, `lattice_inspect_state`, `lattice_record_decision`, `lattice_find_precedents`, `lattice_query_bitemporal`, `lattice_forget_semantic`, `lattice_inspect_profile`, `lattice_register_glossary_links`, `lattice_validate_okf_bundle`, `lattice_ingest_okf_bundle`, and `lattice_export_okf_bundle`.
- **HTTP/1.1 Reverse Proxy (`lattice/src/server/proxy.rs`):** Intercepts Anthropic `/v1/messages`, OpenAI/DeepSeek/vLLM `/v1/chat/completions`, and OpenAI `/v1/responses` with:
  - Multi-tenant namespace isolation via `/ns/<namespace>/...` path prefix (stripped before forwarding upstream) or `x-lattice-namespace` header
  - **CVE-2025-46570 Proxy-Side `cache_salt` Isolation (`--inject-cache-salt`, `--cache-salt-secret`):** Strips untrusted client `cache_salt` fields and injects proxy-derived RFC 2104 HMAC-SHA256 tenant `cache_salt`, `lmcache.tag.lattice_ns`, and `lmcache.tag.zone0_hash` into `kv_transfer_params` for vLLM/LMCache/SGLang upstreams
  - **Wire-Level Prompt-Injection Quarantine & `lmcache.skip_save`:** Screens Anthropic `tool_result`, OpenAI `role: "tool"`, and Responses `function_call_output` payloads (`injections_quarantined`), archiving raw payloads losslessly in `MerkleStore` for `GET /lattice/artifact/<hash>` forensics and automatically injecting `kv_transfer_params["lmcache.skip_save"] = true` on quarantined or `x-lattice-ephemeral: true` requests so poisoned/ephemeral turns never pollute shared KV pools
  - SHA-256 request idempotency deduplication via `x-idempotency-key` (`idempotent_replays` in `ProxyStats`) preventing duplicate archiving/billing on client retries
  - **10-Layer Atomic Erasure + Advisory LMCache `/evict` (`POST /lattice/forget`, `--lmcache-controller`):** Scrubs engine layers, disk `trajectory.jsonl` WAL + `epistemic_state.json`, proxy `frozen_transform_cache` and `idempotency_cache`, and fires fail-open advisory `POST /evict` broadcasts to `lmcache.v1.api_server`, returning JSON `ErasureReceipt`
  - Zone-0 volatile token hoisting (`PrefixCacheAligner`) + wire-level rolling chunk-chain prefix telemetry
  - Memoized `sha256(raw) -> crushed_text` live-zone compression guaranteeing 100% Byte-Faithful Frozen Prefixes across repeated turns
  - Lossless Merkle archival (`GET /lattice/artifact/<hash>`)
  - SSE streaming passthrough, strict fail-open on malformed JSON, live upstream `usage` bytes/token calibration, and `GET /health` + `GET /lattice/stats`.
