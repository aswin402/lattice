# Codebase Forensic Audit & 2025–2026 Frontier Research Synthesis (`v0.0.8 → v0.0.9`)

> **Date:** 2026-12-19  
> **Scope:** Exhaustive zero-sugarcoating audit of `lattice v0.0.8` (`lattice/src/`, `lattice/tests/`, `docs/benchmarks.md`) + deep synthesis of 2025–2026 zero-LLM research papers, frontier open-source harnesses, and pure-Rust systems algorithms.

---

## 1. Honest Forensic Audit: Hardcoding, Regexes & Unwanted `if/else` Chains

Despite strong architectural foundations, a line-by-line audit of `lattice/src/` (~26.7K LOC) uncovered **190+ arbitrary hand-tuned magic constants**, **10 `regex::Regex` instances**, **30+ ad-hoc English keyword/prefix `if/else` ladders**, and **13 concrete security/correctness bugs**:

### 1.1 Critical Security & Correctness Bugs Identified
1. **Cross-Tenant Path Traversal (`store/merkle.rs:79,111,141`):** `dir.join(format!("{}.art", hash.0))` never validates that `hash.0` is 64 lowercase hex characters; MCP (`server/mcp.rs:299-318`) and Proxy (`server/proxy.rs:361-377`) forward untrusted caller hashes straight into `FetchArtifact`.
2. **`ReadOnly` Subagent Shell-Escape Bug (`features/subagents.rs:346-356` vs `features/tools_router.rs:33`):** `is_mutating_or_control_tool()` checks only 8 substrings (`write|edit|delete|stop_agent|kill_agent|list_agents|exec|shell`), missing `"run_command"` (a default core tool in `ToolSkillRouter::default()`!), `"bash"`, `"apply_patch"`, `"rm"`, `"mv"`.
3. **100% Closed-Block Search Blindness After `SwitchBranch`/`RewindContext` (`graph/hierarchy_tree.rs:519-532,629`):** `ClosedBlockWardTree::reset()` cleared `node_sigs` without clearing `node_vecs`; on rebuild, `if !self.node_vecs.contains_key(&node.id)` skipped recomputing `node_sigs`, leaving all rebuilt buckets with all-zero `ZeroFnBitSignature`s rejected 100% by Stage-1 filtering.
4. **Objective–Derivative Mismatch & CELF Monotonicity Violation (`optimizer.rs:91-98,709-719`):** `scalar_attention_penalty(L)` computed `0.12*u + 1.10*u^3` (derivative `0.12 + 3.30*u^2`) while `eval_marginal` used `phi_prime = 0.06*u + 1.25*u^3`; additionally `distort = (1 - 1/k_est).powi(rem_steps)` strictly *increased* across rounds (`0.65 → 1.0`), violating CELF lazy upper-bound pruning monotonicity.
5. **Anthropic Proxy Tool-Name Blindness & Multi-Block Collision (`server/proxy.rs:870-958,1024-1029`):** Anthropic `tool_result` blocks passed hardcoded `"tool_result"` instead of resolving `tool_use_id → tool_use.name`; `stabilize_anthropic_system` reset placeholder index per array block causing `<LATTICE_VOLATILE_TS_0>` collisions; `/v1/responses` missed `input` query extraction, hoisted notes injection, and `cached_tokens`; unbounded `vec![0u8; content_length]` enabled trivial OOM DoS.
6. **Hardcoded Tool Names (`engine.rs:1083-1087,1194-1196`, `proxy.rs:1024-1029`):** Exact checks for `"read_file"|"edit_file"|"write_file"` break on Claude Code (`Read`/`Edit`/`Write`), Codex (`apply_patch`), and OpenCode (`view`).
7. **Incomplete Cryptographic Erasure (`engine.rs:3534-3749`):** `forget_semantic` did not scrub `ToolSpan::canonical_args_json`, inactive DAG branches, `active_folds`, or `DecisionRecord` verbatim text (`scenario`/`choice`/`rationale`).
8. **Broken `UnpinNode` on `UserMessage { pin: true }` (`engine.rs:616,2963`):** `UnpinNode` never cleared `node.pinned_override`.
9. **TTSR Drops Rule Body (`engine.rs:656-658`, `invariants.rs:53-56`):** Fired TTSR rules recorded only `rule_id` and discarded `injected_instruction` and `should_rollback_and_retry`.
10. **Dead `has_secret_leak` + Trivial Injection Bypass + Fail-Open Trust Default (`features/trust.rs:58,190-249,354`):** `has_secret_leak` was never consumed; `screen_security_hazards` matched only 12 exact lowercase English phrases (trivially bypassed by zero-width Unicode `\u{200B}`, Unicode Tags `U+E0000..=U+E007F`, Bidi overrides, Cyrillic homoglyphs, base64, or `"ignore all previous"`); unknown external tools defaulted to `Verified`.
11. **Parser & Router Bugs (`transform/mod.rs:116-131`, `code_skeleton.rs:800,923`, `log_compressor.rs:31,134`, `prefix_aligner.rs:417-425`, `contracts.rs:383,530`):**
    - `ContentRouter` routed `LogTrace` *before* `SourceCode` (breaking `bash` running `cat foo.rs`).
    - `code_skeleton.rs:800` treated `'` as a string delimiter, breaking brace matching on Rust lifetimes (`fn foo<'a>(x: &'a str) {`), and ignored `/* */` comments & raw strings `r#"..."#`.
    - `log_compressor.rs:134` checked `"caused by:"` case-sensitively on non-lowercased text and used `starts_with("202")` (Y2030 bug).
    - `prefix_aligner.rs:417-425` hardcoded `1[6-9]\d{8}` (Y2033 bug) and falsely hoisted static Git SHAs / Merkle hashes from Zone 0.
    - `contracts.rs:383,530` used bidirectional `.contains()` (1-word signal clears unrelated dirty contracts; chained command spoofs attestation).
12. **`LiveAlias` Dangling Pointer & Permanent Pin Leaks (`engine.rs:870-908`, `ssa.rs:446-467`, `invariants.rs:254-262`):** Emitted alias stubs pointed to `live_node` without verifying it stayed live after sweeps; non-test `ErrorSignal`s and old-phase `is_live_write` spans stayed pinned indefinitely across phase shifts.
13. **Unbounded `s3_ghost` & Internal Constant Drift (`cache/eviction.rs:373`, `optimizer.rs:21` vs `control.rs:75`):** `s3_ghost` was never trimmed in `trim_ghosts()`; `SignalWeights::default()` disagreed with `OnlineController::new()`; stub size varied across `48`/`56`/`45`/`55`; doc/code drift (`0.58` vs `0.52`, `log2(256)` vs `6.0`, `50%` vs `45%`).

### 1.2 All 10 Regex Sites & Replacement Strategy
| # | Location | Old Regex | Principled Zero-Regex Replacement |
|---|---|---|---|
| 1 | `features/trust.rs:225` | 4-pattern `secret_regex()` | O(n) Prefix-Trie (15+ vendor formats) + Alphabet-Normalized Shannon Entropy ($H / \log_2 |\Sigma| > 0.85$) |
| 2–6 | `features/prefix_aligner.rs:387-425` | 5 `Regex::new` (`jwt`, `uuid`, `iso_ts`, Y2033 `unix_epoch`, static-SHA-eating `hex_nonce`) | **Cross-Turn Token-Diff Volatility Hoister** (100% precision on turn $\ge 2$) + Single-Pass Byte DFA (RFC-3339, RFC-4122, JWS) on turn 1 — **0 regexes!** |
| 7–9 | `graph/symbols.rs:23-48` | `def_regex`, `py_from_import_regex`, 26-ext `path_regex` | **Single-Pass Polyglot Lexical FSM** (handles Go receivers, Rust lifetimes/raw strings, C++/Java/C#, TS arrows, nested comments, root files without `/`, IDF identifier filtering) — **0 regexes!** |
| 10 | `features/ttsr.rs:30` | User-supplied `StreamRuleSpec.pattern` | Legitimate user-configured rule API (upgraded with `RegexSet` single-pass scan + wired rule body delivery!) |

---

## 2. Frontier 2025–2026 Research & OSS Synthesis (Strictly Zero-LLM)

### 2.1 Research Papers (Pure Math, Control, Security, Memory & Cache Theory)
1. **Conformal E-Detectors & Online Changepoint Detection:**
   - Bhattacharyya & Ramdas (2026), *Optimal Distribution-Free Sequential Change Detection with Conformal Martingales* ([arXiv:2609.27179](https://arxiv.org/abs/2609.27179)): Anytime-valid Shiryaev-Roberts conformal e-detector $R_t = (1 + R_{t-1}) e_t$ over sequential conformal p-values.
   - Adams & MacKay (2007) + Moen (2025/2026, [arXiv:2504.09573](https://arxiv.org/abs/2504.09573)): Conjugate **Normal-Inverse-Gamma BOCPD** over bounded run lengths — replaces hardcoded `z > 2.2` / `jsd > 0.55*ln2` in `PhaseShiftDetector`!
2. **Conformal Recall Control (`DtACI` / `OnlineSCI`):**
   - Chakraborty et al. (2025/2026, [arXiv:2511.17908](https://arxiv.org/abs/2511.17908)) & Humbert et al. (2025/2026, [arXiv:2508.10336](https://arxiv.org/abs/2508.10336)): Distribution-free coverage updates $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{Err}_t)$ driven directly by closed-loop deterministic SSA page-fault telemetry.
3. **Adaptive Redundancy & Submodular Geometry (`AdaGReS` / `ScalDPP` / `CapKV`):**
   - Peng et al. (Dec 2025, [arXiv:2512.25052](https://arxiv.org/abs/2512.25052)): Closed-form pool-statistics $\beta^*$ eliminating manual redundancy penalty tuning.
   - Sun et al. (Apr 2026, [arXiv:2604.03240](https://arxiv.org/abs/2604.03240)) & Yang et al. (Apr 2026, [arXiv:2604.25975](https://arxiv.org/abs/2604.25975)): Log-Det DPP / Gram volume diversity capturing multi-way redundancy beyond pairwise cosine.
4. **Content-Defined Chunking (`Chonkers` / `FastCDC-2020`):**
   - Berger (Sep 2025, [arXiv:2509.11121](https://arxiv.org/abs/2509.11121)) & Xia et al. (FastCDC Gear rolling hash): Deterministic newline-aligned content-defined chunking extending `StubStatus::LiveAlias` from byte-identical re-reads to *partially edited files* with 0 KV prefix invalidation.
5. **Non-LLM Security Isolation (`CaMeL` / `FIDES` / `Type-Directed` / `Reverse CAPTCHA`):**
   - Debenedetti et al. (Mar 2025, [arXiv:2503.18813](https://arxiv.org/abs/2503.18813)), Costa et al. (May 2025, [arXiv:2505.23643](https://arxiv.org/abs/2505.23643)), Jacob et al. (Sep 2025, [arXiv:2509.25926](https://arxiv.org/abs/2509.25926)), Graves (Mar 2026, [arXiv:2603.00164](https://arxiv.org/abs/2603.00164)): 2D Product IFC Capability Lattice $(\text{Conf}, \text{Integ})$ + Invisible Unicode (`U+E0000..=U+E007F`, Variation Selectors `U+E0100..=U+E01EF`, Bidi overrides, zero-width splitters) & UTS #39 homoglyph confusable sanitizer + Aho-Corasick token-window automaton.
6. **Cache & Memory Theory (`When Fancy Eviction Fails` / `RR-Evict` / `SAECache` / `CAKE` / `R-KV` / `ACT-R` / `FSRS` / `FOREVER` / `HippoRAG 2` / `HGMem`):**
   - Liu, Yu, Yang (Sep 2026, [arXiv:2609.28870](https://arxiv.org/abs/2609.28870)), Pan et al. (`RR-Evict`, [arXiv:2609.32278](https://arxiv.org/abs/2609.32278)), Qin et al. (`CAKE`, ICLR 2025, [arXiv:2503.12491](https://arxiv.org/abs/2503.12491)), Cai et al. (`R-KV`, NeurIPS 2025), Honda et al. (`ACT-R` HAI '25), `FSRS` DSR power-law stability, `FOREVER` ([arXiv:2601.03938](https://arxiv.org/abs/2601.03938)) Activity-Time $\tau_t = \sum \text{JSD}_s$, and bounded 4-bit Count-Min Sketch (W-TinyLFU).

### 2.2 Frontier OSS Harnesses & Missing Tools (Adopted Zero-LLM)
- **Claude Code `/context` & `/compact <focus>`:** Category-attributed `ExplainTokenAttribution` + `ForecastContextBudget` + `CompactWithFocus`.
- **Sourcegraph Amp `/handoff` & Factory.ai Artifact Trail:** Deterministic `ExportHandoffPacket` with SSA-grounded Artifact Trail, active decisions, unresolved errors, pins, and Merkle pointers.
- **Serena (`find_symbol` / `read_symbol`) without LSP:** `ListSymbols` + `ReadSymbol` powered by our pure-Rust single-pass Lexical FSM!
- **OpenViking `L0/L1/L2` Virtual Tree & Context-Mode 3-Stage FTS5 Cascade:** `BrowseContextTree` + path-preserving FTS5 cascade (exact AND → prefix/trigram → OR fallback).
- **Letta / Pin Lease Visibility & Multi-Agent Phi Merge:** `PinWithLease`, `ListPins`, and `MergeSubagentBranch` (wiring previously unused `lowest_common_ancestor` + `record_phi_merge`).

---

## 3. Benchmark Headroom Diagnosis (`W1`–`W16`) & New Stress Workloads (`W17`–`W20`)

- **Why `W14_UltraLongTree` (`91.19`) trailed `B3:ObsMask(M=10)` (`91.42`) by `-0.23` (our sole loss vs `ObsMask`):** LATTICE beat `ObsMask` on Recall (`100.0%` vs `98.8%`), KVHit (`87.6%` vs `26.0%`), and Cost (`$0.2850` vs `$0.2866`), losing solely on `-6.72` Rot (`1.02` vs `0.06`, `MeanTok = 31,485`, `PeakTok = 61,158`) because `LazySweep` took 44 tail micro-sweeps on DeepSeek's 10:1 cache pricing while leaving 20K–40K of older `marked_dead` prefix unswept, `excess_rot` was zero below `L_eff`, and `controller.update_turn` received logical `b_star` instead of physical `active_tokens`.
- **Why `W5_PhaseShift` (`89.47`) left `+3.5–4.5` Goldi on the table:** `AdaptiveCachePrior::on_phase_shift()` left old-phase files permanently in `ARC T2` / `s3_main`, and `is_live_write` pinned old-phase writes forever (`Rot = 0.73`, `MeanTok = 19,400`).
- **New `W17`–`W20` Realistic Stress Workloads to Eliminate Blind Spots:**
  - **`W17_PolyglotFormats`:** Go receivers, Rust lifetimes & raw strings, TS arrows, YAML/TOML, JSONL, RFC-4180 CSV, embedded Markdown tables, `bash cat foo.rs`.
  - **`W18_MultiAgentForkJoin`:** Branch/Switch/Rewind past 72-turn `WardTree`, `ReadOnly` `run_command` privilege escape attempts, exclusive write locks, SSA `Phi` branch merge.
  - **`W19_GradualDriftBOCPD`:** Slow sliding topic drift + periodic revisits validating NIG BOCPD + ACT-R/FSRS activity-time stability + phase-aware `T2` decay.
  - **`W20_ObfuscatedInjectionAndDeepErasure`:** Unicode Tag smuggling (`U+E0000`), Bidi overrides, zero-width splitters, Cyrillic homoglyphs, base64 smuggling, API-key leaks, and deep `ForgetSemantic` across `args_json` + inactive branches.

---

## 4. `v0.0.8 → v0.0.9` Iterative Implementation Waves

1. **Wave 1 (`v48`) — Security, Correctness & Zero-Regex Foundations:** `MerkleStore` 64-hex guard, `WardTree::reset()` fix, default-deny `ToolCapabilities`, `UnpinNode` + TTSR body delivery + `LiveAlias` liveness guard + bounded `s3_ghost` + deep `forget_semantic`, Unicode/UTS#39 + Aho-Corasick token-window + 2-stage entropy secret scanner + 2D Product IFC lattice, zero-regex Cross-Turn Diff + Byte-DFA `PrefixCacheAligner`, Anthropic `tool_use_id` + multi-block + `/v1/responses` + DoS fixes, argv-tokenized `contracts.rs`.
2. **Wave 2 (`v49`) — Single-Pass Lexical FSM, Structure-First `ContentRouter`, New Format Compressors & FastCDC:** Zero-regex `lexer.rs` + `code_skeleton.rs` + `symbols.rs`, JSONL/YAML/TOML/RFC-4180 CSV/embedded-MD-table compressors, MDL Drain + info-theoretic diff folding, schema-key-intersection TOIN, and Gear-hash FastCDC partial-edit block aliasing.
3. **Wave 3 (`v50–v52`) — Pure-Math Control, Deep-Cut `LazySweep`, Phase-Aware Cache & BOCPD/DtACI/AdaGReS:** Unified $\Phi/\Phi'$ + monotone CELF + physical-utilization control + prefix-rot-aware `LazySweep` (`W14` clean sweep!), phase-aware `T2`/write-pin demotion (`W5`), Empirical-Bayes + 4-bit Count-Min Sketch + ACT-R/FSRS activity-time memory, NIG BOCPD + Conformal E-Detector, DtACI conformal recall, AdaGReS closed-form $\beta^*$, and RLS wire/stub estimator.
4. **Wave 4 (`v53`) — 30-Tool Harness & Full MCP/Proxy Parity:** `ExplainTokenAttribution`, `ForecastContextBudget`, `CompactWithFocus`, `ExportHandoffPacket`, `ListSymbols`, `ReadSymbol`, `PinWithLease`, `ListPins`, `BrowseContextTree`, `MergeSubagentBranch`, 3-stage FTS5 cascade, full MCP parity + `"namespace"` schema, and proxy `--model`/`--provider` + line-range artifact fetch + attribution/compact endpoints.
5. **Wave 5 (`v54+`) — `W17`–`W20` Workloads, 45+-Variant Ablations, Iterative Benchmark Tuning & `v0.0.9` CI Release.**
