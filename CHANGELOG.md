# Changelog

All notable changes to **LATTICE** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.0.11] - 2026-12-19

### Added

#### 1. MiniMax `MFlashKV` + `MSA2` + `PureLRU` SSD KV-Cache Research (`research/13_minimax_mflashkv_ssd_kv_cache.md`) & Prefill/Phase Warmup + 2-Step Markov Lookahead Demand Paging (`enable_prefill_warmup_and_lookahead`)
- **Research Dossier (`research/13_minimax_mflashkv_ssd_kv_cache.md`):** Verified technical synthesis of MiniMax's open-source **`MFlashKV`** (`github.com/MiniMax-AI/MFlashKV`, `docs/MFlashKV-MiniMax.pdf`), **`MSA2`** (`arXiv:2612.07395`, 16-token = 4 KiB exact NVMe SSD page geometry + 2-layer pre-MoE lookahead), and **`PureLRU`** (shared exact-LRU pool + prefill warmup `81.6% → 90.5%`), cleanly separating serving-kernel primitives from 5 universal harness-level mathematical & systems upgrades.
- **Prefill / Phase / Reset / Branch Anchor Warmup (`cache/eviction.rs`, `engine.rs`):** Added `AdaptiveCachePrior::warmup_from_anchors` seeding `TinyLFU` (+2), `FSRS` stability floor ($\ge 6.0$), and `T1`/`S3-Small` slots from structurally reachable anchors on Turn 1, verified BOCPD/JSD phase shifts (strictly new-phase targets without un-demoting old-phase parents), `TriggerMarkovReset`, and `SwitchBranch` — without forging `T2`/`S3-Main` scan immortality.
- **2-Step Empirical Markov Transition Lookahead & Zero-KV-Bust Demand Paging (`TransitionLookaheadTable`, `engine.rs`):** Deterministic bounded `BTreeMap` tracking 1-step $c_1(A \to B)$ and 2-step $c_2(A \to C)$ resource transitions with Laplace-smoothed posteriors (`predict_next` + `predict_from_chain` bridging over intervening unseen 1-hit scan noise $A_{t-1} \to [\text{scan } A_t] \to X_{t+1}$, mirroring MSA2's $n-2 \to n$ lookahead). Soft-boosts live successors inside Goldilocks without hard-pin bloat, pre-pages cold `StubStatus::Offloaded` authoritative SSA snapshots under exact Ski-Rental break-even, and enables zero-KV-bust ($P_{\text{buy}} = 0$) demand paging under tight uncached cyclic pressure (**`W4_CyclicLoop`: `80.2 → 82.5` Goldi [+2.3], Rot `0.86 → 0.46` [-46.5%], Cost `$1.3095 → $0.9527` [-27.2%], MeanTok `15,226 → 11,077` [-27.2%] with identical `2.4%` faults & `91.9%` recall**; **`W26_Lookahead`: `79.2 → 79.7` Goldi [+0.5, overtaking `B3:ObsMask` `79.3`!], Rot `1.28 → 1.11` [-13.3%], Cost `$2.3537 → $2.1684` [-7.9%], MeanTok `18,680 → 17,209`**).

#### 2. 5th Serving Regime: `ProviderKind::MFlashKv` + 2-Tier HBM & 4 KiB NVMe SSD `LazySweep` + Goldilocks Tier Costing (`enable_mflashkv_two_tier_sweep`)
- **14th Provider & 18th CLI `--model` Preset (`types.rs`, `features/adapters.rs`, `server/proxy.rs`, `main.rs`):** Added `ProviderKind::MFlashKv`, `ProviderPricing::mflashkv_ssd()` (`$0.80/M` prefill, `$0.05/M` HBM hot-pool read up to `hbm_hot_pool_tokens = 8,192` calibrated to MiniMax's 5.45M HBM / ~665–768 DeepSWE sessions, `$0.14/M` 4 KiB NVMe SSD overflow read, 16-tok exact NVMe blocks), `ModelSpec::mflashkv_1m()` (`--model mflashkv-1m`), symmetric `ProviderPricing::turn_input_cost` across all benchmark strategies, Interleaved Thinking adapter support, and proxy `reasoning_split: true`.
- **Exact 2-Tier Piecewise-Linear Rent & Goldilocks Step (`cache/lazysweep.rs`, `optimizer.rs`):** Added `LazySweepScheduler::evaluate_v11` + `SweepReason::MFlashKvTierBreakEven` (keeping `evaluate_v10`/`evaluate_v9` 100% bit-exact frozen!) and `solve_goldilocks_context_v11` with exact physical SSD-to-HBM marginal cost step $c_{\text{ssd}} / c_{\text{cache}}$ past `hbm_hot_pool_tokens` (**`W25_MFlashKvTier`: `94.8 → 95.1` Goldi [+0.3], Rot `0.23 → 0.18` [-21.7%], Cost `$0.3362 → $0.3165` [-5.9%], PeakTok `35,642 → 31,988` [-10.3%], MeanTok `21,585 → 19,167` [-11.2%], `100.0%` Recall, `0.0%` Faults**).

#### 3. Deterministic $O(1)$ `PureLruPool<K, V>`, 4 KiB Page-Aligned Cold Packfile & 38th MCP Tool (`enable_pure_lru_pool_and_packfile`)
- **`PureLruPool<K, V>` (`cache/pure_lru.rs`, `server/proxy.rs`, `server/mcp.rs`, `main.rs`):** Zero-`unsafe`, zero-`.unwrap()` slab-backed exact-LRU pool bounding multi-tenant `LatticeProxy` and `McpServer` namespaces (`--max-namespaces <N>`, default `256`). Transparently flushes `persist_epistemic_state()` on LRU eviction and reloads transparently from disk on re-access, exposing `namespace_lru_hits`, `namespace_lru_evictions`, and `namespace_capacity_limit` on `GET /lattice/stats`.
- **4 KiB Page-Aligned Append-Only Cold Packfile (`store/merkle.rs`):** Added `PACK_PAGE_SIZE = 4096` (`merkle_pack.bin` + `merkle_pack.idx`), `open_disk_packfile`, `put_page_aligned`, `evict_from_ram`, sorted-offset sequential `get_batch(&[ArtifactHash])`, and GDPR-compliant cryptographic zero-fill page overwrite in `purge(&hash)` (leaving zero plaintext residue on disk while preserving strict 64-char hex traversal protection). Auto-enabled in `LatticeEngine::open_persistent`.
- **37th SDK Tool & 38th Universal-Namespace MCP Tool (`features/harness_tools.rs`, `engine.rs`, `server/mcp.rs`):** Added `HarnessToolCall::InspectStorageAndPrefetch` / `lattice_inspect_storage_and_prefetch` (`StorageAndPrefetchReport` + live `namespace_pool` stats) and extended `ContextStateSnapshot` with `warmup_seeds`, `lookahead_prefetches`, `lookahead_hits`, and `packfile_pages_written`.

#### 4. Expanded Arena (`26` Workloads × `17` Strategies), `54`-Variant Ablations & `54` Integration Tests
- Added 2 new stress workloads (`W25_MFlashKvTier`, `W26_Lookahead`), froze `LATTICE(v0.0.10)` via `AblationConfig::v0_0_10_reference()`, added 3 new `v0.0.11` controlled ablations (`-WarmupLookahead`, `-MFlashKvTier`, `-PureLruPack`) → **54-variant ablation suite**, and added **5 new integration tests** → **54/54 integration tests passing offline**.

### Verified `v0.0.11` Grand Summary (`v64 → v68`, 26 Workloads × 17 Strategies)
- **Goldilocks Score:** **`94.1`** (**#1 overall**, **`+0.2`** over frozen `v0.0.10` `93.9`, **`+0.4`** over `v0.0.9` `93.7`, **`+13.9`** over `B6:HeadroomCrush` `80.2`, **`+16.8`** over `B3:ObsMask(M=10)` `77.3`)
- **Live Recall% / SSA Page Fault%:** **`98.8%` Recall** (**#1 overall** — higher than `KeepAll` `97.4%`) · **`0.2%` Fault%** (50× lower than `B4:PureLRU` `10.0%`)
- **Context Rot:** **`0.24`** (**`-7.7%`** lower than `v0.0.10` `0.26`, **`6.9×`** lower than `HeadroomCrush` `1.66`, **`8.8×`** lower than `KeepAll` `2.11`)
- **Total 26-Workload API Cost:** **`$8.1105`** (**`-6.48%` / `-$0.5619`** cheaper than `v0.0.10` `$8.6724`, **`3.31×`** cheaper than `HeadroomCrush` `$26.8077`, **`4.74×`** cheaper than `KeepAll` `$38.4787`, **`5.82×`** cheaper than `ObsMask` `$47.1927`)
- **KV Prefix Hit% / MeanTok:** **`69.9%` KVHit** · **`11,413` MeanTok** (**`-309` tokens** leaner than `v0.0.10` `11,722`, **`3.30×`** leaner than `HeadroomCrush` `37,636`, **`5.06×`** leaner than `KeepAll` `57,755`)
- **Invariants / Crashes / Latency / Determinism:** **`100%` Invariants**, **`0` Crashes** (vs `96` on `HeadroomCrush`, `154` on `KeepAll`), **`3.09 ms` p95** (faster than `v0.0.10`'s `3.19 ms`), **100.0000% bit-exact determinism** (`442/442` records × 16 non-timing fields = 0 diffs), **54/54 tests passing**, **0 unwraps / 0 Clippy warnings**.
- **Paired Exact Two-Sided McNemar Significance:**
  - `LATTICE(v0.0.11)` vs `B6:HeadroomCrush`: **`26W / 0L / 0T` (`p = 0.00000 < 0.05`)** — unanimous 26/26 clean sweep!
  - `LATTICE(v0.0.11)` vs `B3:ObsMask(M=10)`: **`26W / 0L / 0T` (`p = 0.00000 < 0.05`)** — unanimous 26/26 clean sweep!
  - `LATTICE(v0.0.11)` vs `LATTICE(v0.0.10)`: **`3W / 0L / 23T`** — zero losses across all 26 workloads!
  - `LATTICE(v0.0.11)` vs `LATTICE(v0.0.9)`: **`11W / 0L / 15T` (`p = 0.00098 < 0.05`)** — zero losses & statistically significant!

---

## [0.0.10] - 2026-12-19

### Added

#### 1. 4-Frontier-Lab Synthesis (`research/12_chinese_frontier_labs_deepseek_minimax_glm_qwen.md`), 4 New Provider Adapters (13 Total), TITO Wire Freeze, Amortized Ski-Rental Thinking & Cache-Safe Multimodal Tiering (`enable_frontier_adapters_and_thinking`)
- **4-Frontier-Lab Research Dossier (`research/12_chinese_frontier_labs_deepseek_minimax_glm_qwen.md`):** Deep verified synthesis of 2025–2026 papers, OSS harnesses, and API specs from **DeepSeek AI** (*Engram* `arXiv:2601.07372`, *DSA* / *NSA*, *DeepSeek-V3.2* / *V4* *HCA* / *V4.1-Flash* *CSA2* `arXiv:2609.19969`, 30:1–50:1 discounts), **MiniMax** (*MiniMax-M1* `arXiv:2506.13585`, *M3*/*M3.1*/*M4*, *MSA2* / *Tree-MSA*, Interleaved Thinking, MiniMax Code Deterministic Host Backstops), **Zhipu AI / Z.ai (GLM / THUDM)** (*GLM-4.7*/*5*/*5.4*, *TITO*, `clear_thinking`, *CompactionRL* `arXiv:2607.05378`, *SAO*, *Agent-R*, *Open-AutoGLM*), and **Alibaba Qwen / Tongyi Lab** (*Qwen3-Coder* / *Qwen3-Next* / *3.5* / *3.6* 3:1 Gated DeltaNet hybrid linear attention, *IterResearch* Markovian reset, *ReMe* `arXiv:2512.10696`, *MemSkill*, *Qwen-Agent* / *qwen-code* loop detection, *Twilight* `arXiv:2502.02770`).
- **4 New `ProviderKind` Variants (13 Total) & 10 Frontier `ModelSpec` Presets (`types.rs`, `features/adapters.rs`, `features/contracts.rs`, `server/proxy.rs`, `main.rs`):**
  - Added `ProviderKind::MiniMax`, `ProviderKind::ZaiGlm`, `ProviderKind::QwenDashScope`, and `ProviderKind::QwenHybridLinear` plus 10 presets (`deepseek-v4-pro`, `deepseek-v41-flash`, `minimax-m4`, `minimax-m3`, `minimax-m31-flash`, `glm-47`, `glm-5`, `glm-54`, `qwen-dashscope`, `qwen-hybrid-linear`) across CLI/MCP/Proxy `--model`.
  - **Exact Ski-Rental `clear_thinking` Break-Even & Piggybacked Sweeps (`cache/lazysweep.rs`, `features/adapters.rs`):** Analytical crossover $R_{\text{old}} > \frac{c_{\text{write}} - c_{\text{cache}}}{c_{\text{cache}} H_{\text{rem}}} S_{\text{suffix}} \cdot (1 + 0.35 r_{\text{hyb}})$ with stateful amortized watermark `cleared_thinking_before_epoch` piggybacking FOR FREE onto `LazySweep` boundaries (zero per-turn prefix busts!), plus Qwen empty `<think>\n\n</think>` scaffold stripping, 4 explicit `cache_control` breakpoints on `QwenDashScope`, `format_qwen_xml_tool_call`, `decorate_tool_schema_with_defer`, `QWEN.md` contract detection, and proxy-level GLM-5.4 forced-thinking HTTP-400 guard (`thinking.type="disabled"` → `"enabled"` + `reasoning_effort="low"`).
  - **TITO Verbatim Wire-Byte Freeze (`PrefixStabilityMonitor`):** Freezes completed historical assistant wire JSON once per turn (`freeze_tito_wire_bytes`) preventing silent BPE retokenization drift.
  - **Cache-Safe Multimodal Visual Frame Tiering (`TurnEvent::MediaFrame`, `MediaAttachment`):** Content-addressed deduplication in `MerkleStore` + compact `[LATTICE_MEDIA_STUB]` in Zone 1 + compact `ActiveVisualFrame` anchor in Zone 3 — eliminating Open-AutoGLM's 100% per-turn KV bust (**`W22_ThinkMedia`: `96.4` Goldi [+2.8 vs `v0.0.9`], Rot `0.49 → 0.10` [-79.6%], Cost `$0.3379 → $0.0434` [-87.2% / 7.8× cheaper!], MeanTok `27,344 → 2,562` [-90.6%]**).
  - **Frontier `LazySweepScheduler::evaluate_v10`:** Extends `evaluate_v9` (leaving `v0.0.9` 100% frozen!) with `h_cap = 48.0` for 30:1–50:1 extreme cache discounts, hybrid Gated-DeltaNet recurrent suffix-replay multiplier `1 + 0.35 * hybrid_recurrent_ratio`, and lean-prompt Context-Clash boost (`stale_clash_ratio >= 0.22`).

#### 2. DeepSeek Engram Conditional Memory, Static Boilerplate Offloading & Wikilinks (`enable_engram_phrase_memory`)
- **Zero-LLM Conditional Memory (`lattice/src/info/engram.rs`, `engine.rs`):**
  - **Surjective Canonicalizer $\mathcal{P}$ (`canonicalize_surjective` + zero-alloc `canonicalize_surjective_hashes_capped`):** Deterministically collapses `"Token-Guard-V2"`, `"TOKEN_GUARD_V2"`, and `"token guard v2"` into one canonical hash stream.
  - **$O(1)$ 4-Head Prime-Modulo $N$-Gram Phrase Index (`EngramPhraseIndex`):** Disjoint prime moduli (`2053..4129`) + $\ge 3/4$ head consensus + Zipfian rarity filter (`df <= 0.20 * N`) + zero-parameter Beta-centered cosine collision/polysemy gate $\alpha_t$ + calibrated IDF-saturated residual fusion + surgical `purge_node` wired into `forget_semantic`.
  - **Post-Crusher Zipfian Static Boilerplate Offloader (`EngramBoilerplateTable`):** Single-pass zero-alloc FNV-1a 4-line window offloading on uncrushed `Outcome::Full` tool envelopes while preserving 100% of diagnostics and query hits (**`W21_EngramBoiler`: `98.4` Goldi [+0.5 vs `v0.0.9`, beating all 7 baselines], Cost `$0.0042 → $0.0031` [-26.2%], Rot `0.06 → 0.03` [-50%]**).
- **Obsidian `[[wikilink]]` Extraction (`features/okf.rs`):** `extract_wikilinks` automatically registers bidirectional `GlossaryLinkKind::RelatedTo` edges during OKF bundle parsing.

#### 3. DeepSeek CSA2/DSA/NSA/HCA, MiniMax MSA2 & Twilight Sort-Free Top-$p$ Nucleus (`enable_csa2_dsa_hierarchy`)
- **Hierarchical Retrieval Upgrades (`graph/hierarchy_tree.rs`, `control.rs`, `optimizer.rs`):**
  - **CSA2 3-Mode Cross-Turn Reuse (`classify_csa2_retrieval_mode` + `query_candidates_v10`):** Reuses `last_report` verbatim in $O(1)$ on low-drift intra-subgoal tool bursts (`RetrievalMode::Reuse`), runs lightweight `Reindex` on user turns, and full hierarchical descent on BOCPD shifts or new closed blocks.
  - **DSA 4-Head ReLU Subspace Scoring + Online Detached KL Mirror Descent (`calibrate_dsa_weights_kl`), MSA2 Exp-Free Max-Max Buried-Needle Rescue & NSA Half-Stride Overlap:** Aligns Stage-1 WardTree subspace weights online to Stage-2 BM25+PPR relevance while rescuing high peak-to-mean single-turn needles (`max_leaf_dot >= 0.65 && max_leaf_dot > 1.5 * centroid_dot`).
  - **DeepSeek-V4 HCA Global Epoch Backbone (`render_hca_global_backbone`):** Compact macro-epoch topology digest emitted in Zone 3 on ultra-long folded/swept trajectories.
  - **Twilight (`arXiv:2502.02770`) Sort-Free Binary-Search Top-$p$ Nucleus (`twilight_nucleus_cutoff` + `solve_goldilocks_context_v10`):** Smoothly attenuates zero-signal peripheral tail noise in $O(K \log(1/\epsilon))$ without sorting or starving dense working sets.

#### 4. IterResearch Markovian Reset, Two-Scale Folding, Deterministic Host Backstops, Tree-MSA HLD & Split Gate (`enable_markov_twoscale_and_host_backstops`)
- **Zero-Duplication Deterministic Host Backstops (`invariants.rs`):** Tracks verbatim `PendingUserAsks`, `CompletedUserAsks`, `ActivePlan`, and `LiveSubagents`; automatically surfaces pending asks in Zone 3 strictly when evicted/folded/reset out of Zone 1 (zero Zone-3 bloat while live; 100% survival across compaction/Markov resets without resurrecting completed asks).
- **Deterministic Markovian Reset, Two-Scale Folding & S1–S5 Budget Ladder (`rewrite.rs`):** Added `apply_markov_horizon_reset` (zero-LLM Markovian State Capsule), `apply_two_scale_fold` (`FoldScale::Granular` vs `FoldScale::Deep`), and `enforce_hard_budget_s1_s5`.
- **Tree-MSA Heavy-Path-First HLD (`store/dag.rs::heavy_path_order`) & Analytical Subagent Split Gate (`features/subagents.rs::evaluate_split_gate`):** Optimal tree-traversal ordering and zero-magic-constant isolation-benefit vs coordination-tax subagent admission gate.

#### 5. Wilson-UCB Utility Pruning, CompactionRL Blame, EXP3-IX, Skip-Observation BOCPD, 3-Tier Loop Guards & Agent-R (`enable_utility_credit_and_loop_guards`)
- **Statistical Utility Pruning (`features/erasure.rs`):** `DecisionLedger::wilson_ucb_95` and `prune_low_utility_wilson` demote empirically unhelpful decisions when their 95% Wilson UCB falls below baseline success rate.
- **CompactionRL Cross-Segment Blame & EXP3-IX (`control.rs`):** `record_cross_segment_blame` propagates discounted $\gamma^{\Delta_{\text{seg}}}$ blame across compaction boundaries into clipped-variance `EXP3-IX` signal weights.
- **Skip-Observation BOCPD (`engine.rs`):** Dedicated action-stream `action_phase_detector` isolated from noisy stdout/DOM tool dumps (driving **`W3_ScanAnchor` `95.1 → 95.7` [-15.4% cost]**, **`W5_PhaseShift` `90.5 → 90.9`**, **`W19_GradualDrift` `93.0 → 93.5`**!).
- **3-Tier Pre-API `LoopGuardEngine` & Agent-R `lowest_clean_ancestor` (`control.rs`, `store/dag.rs`, `engine.rs`):** Catches Tier-1 exact $k$-cycles ($k \in 1..=4$), Tier-2 Rabin-Karp + zstd LZ77 stream collapse (losslessly offloading degenerate marathon-thinking streams into `MerkleStore` before Zone 1!) + MiniMax-M1 conformal logprob saturation E-Detector, and Tier-3 GLM-5.4 marathon-thinking & dropped-prefix transcription drift.
- **3 New SDK Tools (`33 → 36`) & 3 New MCP Tools (`34 → 37` Universal-Namespace MCP Tools):** `EvaluateSubagentSplit` (`lattice_evaluate_subagent_split`), `TriggerMarkovReset` (`lattice_trigger_markov_reset`), and `InspectLoopAndBackstops` (`lattice_inspect_loop_and_backstops`).

#### 6. Expanded Arena (`24` Workloads × `16` Strategies), `50`-Variant Ablations & `49` Integration Tests
- Added 4 new frontier stress workloads (`W21_EngramBoiler`, `W22_ThinkMedia`, `W23_HybridCsa2`, `W24_LoopBackstop`), froze `LATTICE(v0.0.9)` as a reference strategy, added 5 new `v0.0.10` controlled ablations (`-EngramPhrase`, `-Csa2DsaHier`, `-FrontierThink`, `-MarkovBackstop`, `-UtilLoopGuard`) → **50-variant ablation study**, and added **6 new integration tests** → **49/49 integration tests passing**.

### Verified `v0.0.10` Grand Summary (`v60 → v63`, 24 Workloads × 16 Strategies)
- **Goldilocks Score:** **`94.5`** (**#1 overall**, **`+0.2`** over frozen `v0.0.9` `94.3`, **`+1.4`** over `v0.0.8` `93.1`, **`+11.7`** over `B6:HeadroomCrush` `82.8`)
- **Live Recall%:** **`99.0%`** (**#1 overall** — higher than `KeepAll` `97.4%`)
- **SSA Page Fault%:** **`0.1%`** (1 single cold-start discovery fault across all 24 workloads)
- **Context Rot:** **`0.22`** (**`-12.0%`** lower than `v0.0.9` `0.25`, **`7.0×`** lower than `HeadroomCrush` `1.54`, **`9.1×`** lower than `KeepAll` `2.00`)
- **Total 24-Workload API Cost:** **`$5.9825`** (**`-6.5%`** cheaper than `v0.0.9` `$6.3963`, **`2.98×`** cheaper than `HeadroomCrush` `$17.8324`, **`4.89×`** cheaper than `KeepAll` `$29.2804`, **`7.24×`** cheaper than `ObsMask` `$43.2949`)
- **KV Prefix Hit%:** **`72.7%`** · **MeanTok:** **`11,022`** (**`-11.1%`** leaner than `v0.0.9` `12,401`, **`3.17×`** leaner than `HeadroomCrush` `34,919`, **`5.07×`** leaner than `KeepAll` `55,828`)
- **Invariants / Crashes / Latency:** **`100%` Invariants**, **`0` Crashes** (vs `47` on `HeadroomCrush`, `105` on `KeepAll`), **`3.44–3.54 ms` p95** (on par with / faster than `v0.0.9`'s `3.44–3.55 ms`), **100.0000% bit-exact determinism** (384/384 records × 16 fields identical across separate runs), **49/49 tests passing**, **0 unwraps / 0 Clippy warnings**.
- **Paired Exact Two-Sided McNemar Significance:**
  - `LATTICE(v0.0.10)` vs `B6:HeadroomCrush`: **`24W / 0L / 0T` (`p = 0.00000 < 0.05`)** — unanimous 24/24 clean sweep!
  - `LATTICE(v0.0.10)` vs `B3:ObsMask(M=10)`: **`24W / 0L / 0T` (`p = 0.00000 < 0.05`)** — unanimous 24/24 clean sweep!
  - `LATTICE(v0.0.10)` vs `LATTICE(v0.0.9)`: **`8W / 0L / 16T` (`p = 0.00781 < 0.05`)** — zero losses & statistically significant improvement over `v0.0.9`!
  - `LATTICE(v0.0.10)` vs `LATTICE(v0.0.8)`: **`20W / 1L / 3T` (`p = 0.00002 < 0.05`)**!

---

## [0.0.9] - 2026-12-19

### Added

#### 1. Forensic Audit, Frontier Research (`research/11_codebase_audit_and_frontier_research.md`) & Zero-Regex Security/Correctness Hardening (`enable_ifc_unicode_security`)
- **Deep Forensic Audit & 2025–2026 Frontier Research Synthesis:** Audited the entire `lattice/src/` codebase for hardcoded constants, brittle regexes (eliminating **9 of 10** hardcoded regexes across `trust.rs`, `prefix_aligner.rs`, and `symbols.rs`; only user-supplied `TtsrEngine` uses a single-pass `RegexSet`), unwanted `if/else` chains, subtle security/correctness bugs, and missing harness/MCP/proxy capabilities — then synthesized 15+ strictly zero-LLM 2025–2026 algorithms and OSS harness designs (*CaMeL* 2D IFC, *Reverse CAPTCHA* Unicode/UTS #39 confusables, FastCDC-2020 Gear rolling chunking, *AdaGReS* closed-form redundancy, *DtACI* conformal recall, Conjugate NIG *BOCPD* + Bhattacharyya–Ramdas Conformal E-Detector, *TinyLFU* 4-bit CMS + *ACT-R/FSRS* activity-time stability, *Acon*/*KV-Compress* deep-cut LazySweep, *Serena* symbol tools, and *OpenViking* L0/L1/L2 context tree).
- **2D Product-Lattice IFC, Unicode/Confusable Normalizer, Base64 Smuggling & Zero-Regex Secret Scanner (`lattice/src/features/trust.rs`, `types.rs`):**
  - Replaced `secret_regex()` and the 12-string injection list with a **Reverse CAPTCHA Unicode normalizer** (stripping/decoding Unicode Tags `U+E0000..=U+E007F`, Variation Selectors Supplement, Bidi overrides `U+202A..=U+202E`/`U+2066..=U+2069`, zero-width splitters, and UTS #39 Cyrillic/Greek/fullwidth confusables), case-preserving Base64 smuggling decoder (zero-width stripped), $O(n)$ token-class window prompt-injection automaton, and zero-regex 2-stage Secret Scanner (vendor prefixes + PEM headers + alphabet-normalized Shannon entropy).
  - Implemented **2D Product IFC (`TrustTier × ConfidentialityTier`)** with taint propagation (`propagate_ifc`) and sink policy checks (`check_sink_policy`) via default-deny `ToolCapabilities` (`is_readonly_safe`, `is_trusted_local_workspace`).
  - Zero-leak quarantine hygiene: `engine.rs` clears `extracted_symbols` before indexing quarantined nodes and indexes only the safe quarantine notice, while `rewrite.rs` protects `[LATTICE_QUARANTINED ` spans from being rewritten into stubs.
- **13 Security & Correctness Fixes Across Storage, Subagents, Prefix Alignment, Contracts, Erasure & Proxy:**
  - `store/merkle.rs`: Strict 64-character lowercase hex `MerkleStore::is_valid_hash` blocking path-traversal attacks (`../../ns_victim/...`) across `get`, `contains`, and `purge`.
  - `graph/hierarchy_tree.rs`: Fixed `ClosedBlockWardTree::reset()` clearing `self.node_vecs` on branch switch/rewind.
  - `features/subagents.rs`: Replaced substring tool blocklist with default-deny `!ToolCapabilities::classify(tool, &[]).is_readonly_safe()` (blocking `run_command`, `bash`, `apply_patch`, etc. for `ReadOnly` subagents).
  - `features/prefix_aligner.rs`: Deleted all 5 `Regex::new` calls; replaced with Turn-1 $O(n)$ Byte DFA (preserving static Git SHAs, calendar-validated RFC-3339, no Y2033 cutoff) + Turn $\ge 2$ Cross-Turn Token-Diff volatility hoister (`<LATTICE_VOLATILE_DIFF_k>`) + multi-block-safe `stabilize_zone0_blocks`.
  - `features/ttsr.rs`: Single-pass `RegexSet` automaton (`O(|stream|)` instead of $O(R \cdot |stream|)$) and wired fired TTSR rule instructions directly into Zone 3.
  - `features/contracts.rs`: Argv-tokenized command matching (`tokenize_command_argv` + `contains_shell_chaining`), exact scope prefix matching, and multi-harness `is_contract_filename` (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.cursorrules`, `copilot-instructions.md`).
  - `invariants.rs`, `store/dag.rs`, `features/erasure.rs`, `engine.rs`: Fixed `UnpinNode`/`UnpinInvariant` clearing `pinned_override`, added `repair_dangling_live_aliases()` after sweeps/rewinds, bounded `s3_ghost` `VecDeque`, deepened `forget_semantic` across `all_nodes()` (inactive branches) + `canonical_args_json` + `active_folds` + `DecisionLedger::redact_matching_decisions`, fixed Anthropic `tool_use_id -> tool_name` lookup, added `/v1/responses` support, 64 MiB proxy body cap, and `?start_line=&end_line=` on `GET /lattice/artifact/<hash>`.

#### 2. Zero-Regex Polyglot Lexical FSM, Structure-First Router & FastCDC-2020 (`enable_lexical_fsm_and_cdc`)
- **Zero-Regex Polyglot Lexical FSM (`lattice/src/transform/lexer.rs`, `graph/symbols.rs`, `transform/code_skeleton.rs`):** Built a single-pass lexical FSM (~1,027 LOC, zero regexes) handling nested `/* */` comments, Rust lifetimes & `r#"..."#` raw strings, Python triple-quotes, JS templates `${...}`, Go method receivers `func (s *S) Name`, C++/Java/C# return-type methods, TS arrows, zero-regex file path extraction, and Serena-style `extract_symbol_spans` & `read_symbol_body` — deleting all 3 regexes from `graph/symbols.rs`.
- **Structure-First `ContentRouter` & Compressor Upgrades (`transform/mod.rs`, `log_compressor.rs`, `diff_compressor.rs`, `tabular_compressor.rs`, `json_crusher.rs`, `features/telemetry.rs`):** Reordered `classify_content` to inspect payload structure before tool names; added `ContentKind::Config` (YAML/TOML), JSONL/NDJSON crushing, RFC-4180 CSV + embedded Markdown tables, relative-density diff folding, Schema-Key-Intersection TOIN, and fixed case-sensitive `"caused by:"` and Y2030 `"202"` in `log_compressor.rs`.
- **Newline-Aligned FastCDC-2020 Gear Rolling Chunking (`store/merkle.rs`, `engine.rs`):** Added `fastcdc_chunk_lines` and `render_fastcdc_partial_alias` to emit compact delta-aliases for minor re-edits/re-reads of sibling same-directory/stem files (`W17_PolyglotFmt`: **`97.2` Goldi, `$0.1704` [-23% vs `-LexFsmCdc` `$0.2217`], `81.1%` KVHit [+4.9pt]**).

#### 3. Deep-Cut `LazySweep`, Compact Structural Stubs, ACT-R/TinyLFU Memory & BOCPD/DtACI/AdaGReS (`enable_deep_cut_lazysweep`, `enable_phase_actr_memory`, `enable_bocpd_dtaci_adagres`)
- **Deep-Cut `LazySweep` & Compact Structural Stubs (`cache/lazysweep.rs`, `rewrite.rs`):**
  - Replaced bloated ~240-token historical sweep stubs with **5.5× leaner compact structural stubs** (`apply_sweep_rewrites_v9(..., compact_stubs)`: ~34 tok `SupersededBy` with zero stale head/tail/symbol bleed, ~44 tok `Offloaded` preserving lossless Merkle refs, while keeping full `IngressSpilled` error/query previews).
  - Upgraded `LazySweepScheduler::evaluate_v9` with quartic residual rot, super-$L_{\text{eff}}$ deep-cut penalty, exact `prefix_stale` residual Context-Clash rent, quadratic Context-Clash severity scaling, physical KV-block minimum non-stale sweep quantum (`cache_block_tokens.max(128)`), Context-Clash cut dominance, and online `observed_stub_tokens_ema`.
  - Lifted `W14_UltraLongTree` from **`91.2 → 93.9` Goldi** (`Rot 1.02 → 0.45`, `$0.2850 → $0.2101`), beating `B3:ObsMask(M=10)` (`91.4`) by `+2.5` points to achieve LATTICE's **first-ever `20W / 0L / 0T` clean sweep against EVERY external baseline!**
- **4-Bit TinyLFU, ACT-R / FSRS Activity-Time Stability & Phase-Boundary Demotion (`cache/eviction.rs`, `compiler/ssa.rs`, `invariants.rs`):** Added 4-bit TinyLFU Count-Min Sketch, activity-time ACT-R/FSRS stability with grace-windowed `retention_prior_v9`, Empirical-Bayes T2 hit tracking, phase-scoped `compute_pinned_set_scoped` / `clear_non_test_error_signals()`, and `on_phase_shift_demote(protected_keys)` (protecting semantically recalled nodes while shedding stale prior-phase anchors — cutting `W19_GradualDrift` PeakTok `35,660 → 23,060` and Rot `0.54 → 0.45`).
- **Conjugate NIG BOCPD + Conformal E-Detector, DtACI & AdaGReS (`info/lexical.rs`, `control.rs`, `optimizer.rs`):**
  - `info/lexical.rs`: Exact Lanczos `ln_gamma` Student-$t$ Conjugate NIG **BOCPD** + **Bhattacharyya–Ramdas Conformal E-Detector** (`observe_with_bocpd`) catching gradual domain drift missed by abrupt JSD spikes.
  - `control.rs`: **DtACI** (`DtAciCalibrator`, 4-rate Hedge pinball-loss conformal recall), `align_v9_signal_prior()`, and physical-prefix bloat feedback in `update_turn_v9`.
  - `optimizer.rs`: Unified quartic attention penalty (`scalar_attention_penalty_unified`) + `solve_goldilocks_context_v9` with monotone CELF (`distort = 0.82`) and **AdaGReS** closed-form pool-adaptive redundancy $\beta^* = \bar{\rho}_{\text{pool}} / (\bar{\rho}_{\text{pool}} + \sigma_r + 0.08)$.

#### 4. 10 New SDK Tools (33 Total), 3-Stage FTS5, 34-Tool Universal MCP Parity & Proxy Endpoints (`harness_tools.rs`, `store/fts_index.rs`, `server/mcp.rs`, `server/proxy.rs`, `main.rs`)
- **10 New SDK Tools (`23 → 33`):** `ExplainTokenAttribution`, `ForecastContextBudget`, `CompactWithFocus`, `ExportHandoffPacket`, `ListSymbols`, `ReadSymbol`, `PinWithLease`, `ListPins`, `BrowseContextTree` (OpenViking L0/L1/L2), and `MergeSubagentBranch` (wiring `DagLedger::lowest_common_ancestor` + `SsaTracker::record_phi_merge`!).
- **3-Stage FTS5 Cascade (`store/fts_index.rs`):** Preserves identifier characters (`_-:/.`) and falls back gracefully `AND → phrase → OR` without silently dropping identifier/path queries.
- **Full 34-Tool MCP Parity & Proxy/CLI Upgrades:** Exposed all 7 previously unexposed SDK tools + all 10 new tools (**`17 → 34` MCP tools**, every tool advertising `"namespace"` in `inputSchema`), added `GET /lattice/attribution` & `POST /lattice/compact` on `LatticeProxy`, and added `--model` presets across `mcp`, `proxy`, and `eval`.

#### 5. Expanded Arena (`20` Workloads × `15` Strategies), `44`-Variant Ablations & `43` Integration Tests
- Added 4 new stress workloads (`W17_PolyglotFmt`, `W18_VolatileDiff`, `W19_GradualDrift`, `W20_SecAndErase`), froze `LATTICE(v0.0.8)` as a reference strategy, added 5 new `v0.0.9` ablations (`-IfcUnicodeSec`, `-LexFsmCdc`, `-DeepCutSweep`, `-PhaseActrMem`, `-BocpdDtaciAda`) → **44-variant ablation study**, and added **7 new integration tests** → **43/43 integration tests passing**.

### Verified `v0.0.9` Grand Summary (`v48 → v59`, 20 Workloads × 15 Strategies)
- **Goldilocks Score:** **`94.0`** (**#1 overall**, **`+1.4`** over `v0.0.8` `92.6`, **`+3.0`** over `v0.0.7` `91.0`, **`+13.4`** over `B6:HeadroomCrush` `80.6`)
- **Live Recall%:** **`98.9%`** (**#1 overall** — higher than `KeepAll` `97.5%` and `v0.0.8` `98.5%`)
- **SSA Page Fault%:** **`0.1%`** (1 single cold-start discovery fault across all 20 workloads)
- **Context Rot:** **`0.25`** (**`-39.0%`** lower than `v0.0.8` `0.41`, **`7.0×`** lower than `HeadroomCrush` `1.75`, **`9.2×`** lower than `KeepAll` `2.31`)
- **Total 20-Workload API Cost:** **`$5.9283`** (**`-9.3%`** cheaper than `v0.0.8` `$6.5340`, **`-35.2%`** vs `v0.0.7` `$9.1490`, **`2.94×`** cheaper than `HeadroomCrush` `$17.4369`, **`4.87×`** cheaper than `KeepAll` `$28.8753`)
- **KV Prefix Hit%:** **`71.5%`** · **MeanTok:** **`11,588`** (**`-20.4%`** leaner than `v0.0.8` `14,556`, **`3.25×`** leaner than `HeadroomCrush` `37,715`)
- **Invariants / Crashes / Latency:** **`100%` Invariants** (vs `98%` `v0.0.8` and `94%` on baselines), **`0` Crashes**, **`3.11ms` p95**, **100.0000% bit-exact determinism** (300/300 records identical across separate runs), **43/43 tests passing**, **0 unwraps / 0 Clippy warnings**.
- **Paired Exact Two-Sided McNemar Significance:**
  - `LATTICE(v0.0.9)` vs `B6:HeadroomCrush`: **`20W / 0L / 0T` (`p = 0.00000 < 0.05`)** — unanimous clean sweep!
  - `LATTICE(v0.0.9)` vs `B3:ObsMask(M=10)`: **`20W / 0L / 0T` (`p = 0.00000 < 0.05`)** — **first-ever 20/20 clean sweep against EVERY external baseline!**
  - `LATTICE(v0.0.9)` vs `LATTICE(v0.0.8)`: **`17W / 0L / 3T` (`p = 0.00002 < 0.05`)** — zero losses across all 20 workloads!

---

## [0.0.8] - 2026-12-19

### Added

#### 1. Causal `ARC T2` / `S3-FIFO` Prior Hygiene, Canonical Target-Stem Matching & CacheBlend $r$-Costing (`lattice/src/engine.rs`, `optimizer.rs`, `cache/lazysweep.rs`, `types.rs`)
- **Eliminated Chronological `ARC T2` Scan Pollution (`enable_causal_arc_prior`):** Removed blind chronological `prev`-turn promotion inside `index_ingested_node` — only touching the active turn's own resources (including all resources explicitly named on `User`/`Assistant` turns) plus genuine distinct SSA `data_producers`, restoring true S3-FIFO / ARC `T1` vs `T2` separation and slashing one-hit scan bloat across all 16 workloads (`W3_ScanAnchor`: `89.0 → 94.5`, Cost `-49%`; `W14_UltraLongTree`: `88.2 → 91.2`, Cost `-57%`; `W16_BasinScale`: `91.0 → 93.7`, Cost `-49%`).
- **Canonical Target-Stem Anchor Recognition (`optimizer.rs`):** Matches canonical file stems (`>= 5` chars, e.g., `kernel_bus` → `src/kernel_bus.rs`, `crypto_vault` → `src/crypto_vault.rs`) explicitly named in pinned `UserMessage`s alongside full-path `ResourceKey`s, lifting `W12_MultiSessionProfile` to **`93.0` Goldi, `100.0%` Recall, `0.0%` Faults, `$0.0693` Cost (`-37.6%` vs `v0.0.7`)**.
- **Exact EuroSys '25 CacheBlend $r$-Costing & LazySweep Clash Floor (`optimizer.rs`, `cache/lazysweep.rs`):** Prices read-only dataflow-decoupled CacheBlend chunks at their true HKVD recompute cost `delta_cost *= r` (`r = 0.15`), exempts distinct CacheBlend reference docs from pairwise prose-overlap interference, and floors `LazySweep` stale SSA clash utilization at `(u_eff * u_eff).max(1.0 - blend_r)` (zero hardcoded constants — identically `u_eff^2` on strict-prefix APIs where `blend_r = 1.0`, lifting `W13_LmCacheBlend` to **`94.6` Goldi, `$0.0865`, `84.3%` KVHit**).

#### 2. Verified Denning (1968) Working-Set Shield & Lossless Merkle Swap-In / Pre-Paging (`lattice/src/cache/eviction.rs`, `control.rs`, `engine.rs`, `optimizer.rs`)
- **Verified Working-Set Protection & Pre-Paging (`enable_denning_proactive_ws`):** Tracks exact `(stack_distance, ws_tokens)` footprints in `AdaptiveCachePrior`, triggering **strictly on verified Layer-1a SSA page faults** (zero false positives from internal S3-FIFO Small evictions on fault-free cached workloads) and resetting cleanly on JSD phase shifts (`on_phase_shift`). Expands `soft_envelope` via `OnlineController::on_denning_working_set`, syncs `cache_prior.set_capacity(soft_envelope)`, avoids double-recording `record_access` on fault turns (preserving exact LIRS `irr`), and proactively swaps in evicted `StubStatus::Offloaded` cyclic siblings from `verified_working_set_resources()` in exact next-access order directly from the lossless `MerkleStore`.
- Collapses `W4_CyclicLoop` page faults to the **information-theoretic online optimum of 1 single cold-start discovery fault (`2.4%` vs `4.8%` in `v0.0.7` and `33.3%` ablated!)**, beating `B3:ObsMask(M=10)` (`80.0`) for the first time ever (**`80.2` Goldi #1 overall, `91.9%` Recall, `0.87` Rot, `$1.3112` Cost**) and cutting grand-mean `Fault%` **7× (`0.7% → 0.1%`)**.

#### 3. KV-Preserving SSA Read-Alias Elision (`StubStatus::LiveAlias`) (`lattice/src/types.rs`, `compiler/ssa.rs`, `engine.rs`)
- **`enable_ssa_read_alias`:** Adds `SsaTracker::find_live_identical_read` and `record_read_alias` + `StubStatus::LiveAlias { live_node }`. Byte-identical re-reads of an already-live verbatim `Outcome::Full` file keep the frozen prefix node alive (`0` prefix kills, `0` stale duplicate rot) and emit an ultra-compact tail `LiveAlias` stub with a 1-hop PDG edge while feeding the true token weight to `AdaptiveCachePrior`.
- Lifts `W2_LogSpill` from **`92.8 → 98.4` Goldi** (beating `B6:HeadroomCrush` `97.9` to achieve a **unanimous `16W / 0L / 0T` clean sweep, exact McNemar `p = 0.00003`!**) and saves `$0.45` across all 16 workloads.

#### 4. Intrinsic-Density-Adaptive Drain Log Budget (`lattice/src/transform/log_compressor.rs`, `transform/mod.rs`, `ingress.rs`)
- **`enable_density_log_budget`:** Passes zstd intrinsic density $\rho = C(x)/|x|$ through `CrushContext::density_rho` into zero-allocation `&'a str` `DrainTemplate<'a>` clustering. Tightens non-diagnostic rare-template Kneedle budget by `(rho / 0.25).clamp(0.15, 1.0)` and hyper-repetitive (`rho < 0.12`, >8× compressible) boilerplate boundary framing from `(2 head, 3 tail)` → `(1 head, 1 tail)` + UTF-8-safe 72-char run previews while preserving **100%** of diagnostics, stack frames, `+/-1` error context, and query hits.

#### 5. Fast Systems Kernels (`enable_fast_kernels`) — 2.1× Faster CPU p95 with 100% Bit-Exact Determinism
- **Thread-Local Reusable Fast Zstd & Stratified Density (`info/compression.rs`, `optimizer.rs`, `ingress.rs`):** Reusable thread-local zstd `Compressor` + scratch buffer (`compressed_len_fast`), stratified 16 KiB `intrinsic_density_fast`, zero-alloc `compress_to_buffer` reusing `standalone_c_cache` inside `PrefixDictNovelty::new_fast` & `marginal_novelty_with_c`, fast ASCII `sanitize_utf8`, and massive crushed-log (`> 16 KiB` `LogTrace`) BM25/FTS5/phase fast path (**`3.0×` speedup on `W2_LogSpill`**).
- **L1-Resident `u32` CSR BM25 & Flat-Array `u32` CSR PPMI (`info/lexical.rs`):** Pre-compiled `(TermId(u32), idf)` `prepare_query` / `score_doc_prepared`, two-pointer integer merge `lexical_overlap`, and flat `Vec<u32>` `co_counts` in `expand_query_ppmi` (eliminating string `HashMap` lookups across up to ~100K term pairs/turn).
- **Hardware `AND + POPCNT` `b4`/`b2` Bit-Plane Dot Products (`info/quantizer.rs`, `graph/hierarchy_tree.rs`):** `QuantizedQueryPlanes` + `BitPlaneQuantizedVec::asymmetric_dot_bitparallel` using `u64::count_ones()` hardware popcount across 4-bit and 2-bit bit-planes.
- **Zero-Waste Rendering, Hashing, Graph & FTS5 Kernels (`features/adapters.rs`, `prefix_aligner.rs`, `store/fts_index.rs`, `graph/context_graph.rs`, `graph/symbols.rs`, `types.rs`, `engine.rs`):** Zero-alloc `ByteCounter` + collision-free `ToolResultCacheKey` memoization + reused `PrefixStabilityMonitor::last_stable_hashes()` (eliminating duplicate O($T^2$) JSON serialization & SHA-256 passes), O($|\text{messages}|$) rolling chunk divergence, O(1) append-only FTS5 (`indexed_nodes` guard + `prepare_cached`), zero-clone borrowed `local_push_ppr` & `multiplicative_path_confidence`, lazy `turn_projection` in `try_deterministic_folding`, byte-level ASCII symbol scanner, and `DagNode::searchable_prefix_bytes`.

#### Expanded Arena (`16` Workloads × `14` Strategies), `39`-Variant Ablations & `36` Integration Tests
- Froze `LATTICE(v0.0.7)` as a reference strategy in `just bench` & `just ablate` and added 5 new controlled `v0.0.8` ablations (`-CausalArcPrior`, `-DenningProactiveWs`, `-SsaReadAlias`, `-DensityLogBudget`, `-FastKernels`) → **39-variant ablation study**.
- Added **5 new `v0.0.8` integration tests** → **36/36 integration tests passing** (`test_v008_causal_arc_prior_scan_immunity_and_stem_targeting`, `test_v008_denning_verified_working_set_shield_and_swap_in`, `test_v008_kv_preserving_ssa_read_alias_elision`, `test_v008_density_adaptive_drain_log_budget`, `test_v008_fast_kernels_equivalence_popcnt_csr_and_prefix_slicing`).

### Verified `v0.0.8` Grand Summary (`v40 → v47b`, 16 Workloads × 14 Strategies)
- **Goldilocks Score:** **`93.2`** (**#1 overall**, **`+2.0`** over `v0.0.7` `91.2`, **`+13.6`** over `B6:HeadroomCrush` `79.6`)
- **Live Recall%:** **`98.6%`** (**#1 overall** — higher than `KeepAll` `97.9%` and `v0.0.7` `97.9%`)
- **SSA Page Fault%:** **`0.1%`** (**7× lower** than `v0.0.7` `0.7%` — 1 single cold-start discovery fault across all 16 workloads!)
- **Context Rot:** **`0.37`** (**`-36.2%`** lower than `v0.0.7` `0.58`, `4.9×` lower than `HeadroomCrush` `1.80`)
- **Total 16-Workload API Cost:** **`$5.7251`** (**`-28.6%`** cheaper than `v0.0.7` `$8.0224`, `2.89×` cheaper than `HeadroomCrush` `$16.5522`, `4.83×` cheaper than `KeepAll` `$27.6476`)
- **KV Prefix Hit%:** **`72.3%`** (`+2.2pt` over `v0.0.7` `70.1%`) · **MeanTok:** **`14,990`** (`-23.7%` vs `v0.0.7` `19,650`)
- **Invariants / Crashes / Latency:** **`100%` Invariants**, **`0` Crashes**, **`3.50ms` p95** (`2.09×` faster than original `v0.0.7` `7.31ms`, `1.38×` faster than `v0.0.7` `4.84ms` in the same run), **100.0000% bit-exact determinism**, **36/36 tests passing**, **0 unwraps / 0 Clippy warnings**.
- **Paired Exact Two-Sided McNemar Significance:**
  - `LATTICE(v0.0.8)` vs `B6:HeadroomCrush`: **`16W / 0L / 0T` (`p = 0.00003 < 0.05`)** — unanimous clean sweep!
  - `LATTICE(v0.0.8)` vs `LATTICE(v0.0.7)`: **`15W / 0L / 1T` (`p = 0.00006 < 0.05`)** — zero losses!
  - `LATTICE(v0.0.8)` vs `LATTICE(v0.0.6)`: **`15W / 0L / 1T` (`p = 0.00006 < 0.05`)** — zero losses!
  - `LATTICE(v0.0.8)` vs `B3:ObsMask(M=10)`: **`15W / 1L / 0T` (`p = 0.00052 < 0.05`)**!

---

## [0.0.7] - 2026-12-18

### Added

#### Research Synthesis (`research/10_basinkv_turboquant_turbovec_okf_analysis.md`)
- Deep source-level audit of [`zellige-ai/basinkv`](https://github.com/zellige-ai/basinkv) (`SphereIndex`, zero-parameter `nextafter`/`f64::next_down` boundary co-fetch, `B=16` local serving, exact paired McNemar significance), [`tonbistudio/turboquant-pytorch`](https://github.com/tonbistudio/turboquant-pytorch) (exact finite-$D$ shifted-Beta Lloyd-Max quantization on $\mathbb{S}^{D-1}$), [`RyanCodrai/turbovec`](https://github.com/RyanCodrai/turbovec) (`b4`/`b2` bit-plane quantization, RaBitQ length-renormalization, Issue #309 full-width FWHT fix, surgical delete), and [`GoogleCloudPlatform/knowledge-catalog` OKF v0.3](https://github.com/GoogleCloudPlatform/knowledge-catalog/tree/main/okf) (epistemic provenance `verified.at >= generated.at`, orthogonal `review_after`, `superseded_by`, `GlossaryGraph`, attested checks, markdown footnote grounding, symlink containment), extracting 8 strictly zero-LLM pure-math upgrades while rejecting dense neural embeddings, QJL 1-bit inner-product bias on short sparse buckets, and non-deterministic hash ordering.

#### Pure-Rust TurboVec / TurboQuant `b4` (4-bit) & `b2` (2-bit) Bit-Plane Quantizer (`lattice/src/info/quantizer.rs`, `info/mod.rs`)
- **Zero-Calibration Analytical Beta Lloyd-Max Codebook (`compute_beta_lloyd_max`, `TurboVecCodebook`):** Solves exact 1D symmetric Lloyd-Max centroids for the finite-$D$ unit-sphere coordinate marginal $f_X(x) \propto (1 - x^2)^{(D-3)/2}$ for both **`QuantBits::B4` (16 levels, 4-bit warm blocks)** and **`QuantBits::B2` (4 levels, 2-bit cold blocks)**, paired with 3-round full power-of-2 orthonormal randomized Fast Walsh-Hadamard Transform ($H D_3 H D_2 H D_1$) avoiding `turbovec` Issue #309 weak-block collapse.
- **Bit-Sliced `BitPlaneQuantizedVec`, Zero-Inverse-FWHT `demote_to_b2` & Zero-FN `[u64; 4]` `ZeroFnBitSignature`:** Packs 1 sign plane + `(b - 1)` magnitude bit-planes with RaBitQ encode-time length-renormalization (`renorm_scale`), auto-compacts cold closed epoch blocks older than $\lceil\sqrt{B}\rceil$ from `B4 → B2` directly in rotated space with zero original-vector access, and adds Stage-1 zero-false-negative `[u64; 4]` Bloom bit-signatures (`may_overlap`) + exact finite-$D$ one-sided Hoeffding spherical-cap floor `spherical_cap_noise_floor`.
- **`FeatureInterner` & `InternedSparseVec`:** Maps sparse feature strings to compact `u32` IDs with sorted CSR `(u32, f32)` inner products and deterministic CountSketch projection (`project_sparse_to_dense`).

#### Upgraded `ClosedBlockWardTree`, `BasinKVLocal`, Subspace UCB, Incumbent Hysteresis & Exact McNemar (`lattice/src/graph/hierarchy_tree.rs`, `types.rs`, `control.rs`, `optimizer.rs`, `bench/metrics.rs`)
- **Tiered `B4`/`B2` `ClosedBlockWardTree` + Surgical Single-Node `purge_nodes`:** Integrates interned `u32` CSR centroids, warm `B4` → cold `B2` auto-compaction, Stage-1 zero-FN `[u64; 4]` rejection, orthogonal structural vs. lexical `SphereIndex` radii `(r_struct, r_lex)` (computed as non-double-counted orthogonal residual above anisotropic PCA spread), zero-parameter 1-hop `f64::next_down` causal boundary co-fetch (`boundary_succ` + `boundary_node_succ` across `Extends` and `TestFail → FixWrite` edges), and surgical single-node `purge_nodes` recomputing only touched leaves/parents on `forget_semantic` instead of discarding entire epoch blocks.
- **`ProviderKind::BasinKVLocal` (`ModelSpec::basinkv_256k()`, `cache_block_tokens = 16`):** 9th provider adapter modeling local paged-KV serving (`B=16`) with pricing-derived incumbent switching-cost hysteresis deadband (`solve_goldilocks_context_v7`, scoped to genuine `is_frequent_anchor || r_u >= 0.65` anchors) and decoupled Layer-7 online subspace calibration `(ucb_struct_z, ucb_lex_z)` (`update_subspace_ucb_z`).
- **Exact Paired Two-Sided McNemar Significance (`mcnemar_exact_p`, `McNemarReport`):** Overflow-safe log-gamma exact binomial paired significance test reported across every benchmark and ablation suite.

#### `GlossaryGraph`, OKF v0.3 Epistemic Lifecycle & OKF Bundle Tools (`lattice/src/features/okf.rs`, `compiler/tms.rs`, `compiler/temporal.rs`, `features/trust.rs`, `features/contracts.rs`, `features/erasure.rs`, `invariants.rs`, `engine.rs`, `server/mcp.rs`)
- **`GlossaryGraph` (`compiler/tms.rs`, `info/lexical.rs`):** Deterministic union-find equivalence classes + directed `Alias` / `Abbreviation` / `Related` links bridging true zero-overlap NoLiMa acronyms (`k8s ↔ kubernetes`, `wal ↔ write_ahead_log`, `oidc ↔ openid_connect`, `slo ↔ service_level_objective`) via `normalized_scores_hybrid_with_glossary` and `DecisionLedger::find_precedents_with_glossary`, with crash-safe persistence and zero-residue erasure.
- **OKF v0.3 Epistemic Lifecycle:**
  - Monotone `verified.at >= generated.at` auto-demotion (`ActorKind`, `ActorStamp`, `OkfTrustTier`, `SourceRef`, `unverified_after_edit_nodes`) emitting `[UNVERIFIED_AFTER_EDIT]` Zone-3 badges whenever an agent edits a human-verified artifact.
  - Orthogonal soft `review_after` / `stale_after` (`record_node_with_review`, `stale_nodes_at`) emitting `[STALE]` Zone-3 badges without hard DRed deletion.
  - `RelationKind::SupersededBy` & `DecisionStatus::Superseded { by }` chain forwarding (`supersede_decision`).
  - Markdown footnote premise grounding (`extract_markdown_footnote_ids` → DRed TMS `DerivedArtifact`) and deterministic `AttestedCheck` / `AttestationReceipt` verification (`verify_attested_receipt`) + OKF YAML frontmatter `x-*` extension preservation.
- **Pure-Rust OKF v0.3 Bundle Tools (`features/okf.rs`):** `validate_okf_bundle`, `parse_okf_bundle`, and `export_okf_bundle` with safe untyped-`.md` skipping, OKF §6.2 relative link resolution, and strict canonical symlink containment rejecting path-traversal escapes (`..` / external symlinks).
- **23 SDK Context Tools & 17 MCP Tools:** Added `RegisterGlossaryLinks`, `ValidateOkfBundle`, `IngestOkfBundle`, and `ExportOkfBundle` across `HarnessToolCall` (**23 tools total**) and `McpServer` (`lattice_register_glossary_links`, `lattice_validate_okf_bundle`, `lattice_ingest_okf_bundle`, `lattice_export_okf_bundle` → **17 MCP tools total**), plus **8 new `ContextStateSnapshot` fields** (`ward_tree_b4_buckets`, `ward_tree_b2_buckets`, `ward_tree_quant_bytes`, `ward_tree_bitplane_skipped`, `ward_tree_cofetched_buckets`, `glossary_terms`, `okf_stale_nodes`, `okf_unverified_after_edit`).

#### Expanded Arena (`16` Workloads × `13` Strategies), `33`-Variant Ablations & `31` Integration Tests
- Added **`W15_OkfGlossary`** (zero-overlap NoLiMa acronym recall + OKF `verified.at < generated.at` & `review_after` badges) and **`W16_BasinScale`** (`ModelSpec::basinkv_256k()`, `B=16`, 5-epoch `B4 → B2` cold compaction & disjoint `LineSpan` `Extends` boundary continuations).
- Added 4 controlled `v0.0.7` ablation flags (`-TurboVecB4B2`, `-SubspaceCofetch`, `-GlossarySyn`, `-OkfEpistemic`) → **33-variant ablation study**, plus frozen `LATTICE(v0.0.6)` reference and Paired Exact McNemar Significance footer.
- Added **5 comprehensive `v0.0.7` integration tests** → **31/31 integration tests passing** (`test_turbovec_b4_and_b2_bitplane_quantization_demotion_and_surgical_purge`, `test_basinkv_subspace_radii_next_down_cofetch_and_mcnemar`, `test_glossary_synonym_canonicalization_bridges_zero_overlap_nolima`, `test_okf_verified_ge_generated_auto_demotion_superseded_by_and_attested_receipt`, `test_okf_v03_bundle_ingest_validate_export_and_symlink_containment`).

### Changed & Fixed (Empirical Iterations `v30 → v39`)
- **`v30 → v31` (100% Bit-Exact Determinism & 5× `W15` Speedup):** Replaced `HashMap` iteration in `CorpusBm25::doc_tf` with `BTreeMap`, `HashSet` in `jensen_shannon_divergence` with `BTreeSet`, and added deterministic tie-breakers in `leiden.rs` and `optimizer.rs`, achieving **100.0000% bit-identical scores and costs across separate runs**. Eliminated `0x0*` hex-bucket explosion in `expand_query_morphology` via alphabetic gating, top-16 IDF cap, and stack-allocated `[u32; 32]` zero-heap `term_trigram_dice` (**5× latency speedup on `W15`: `36.83ms → 6.84ms`**).
- **`v31 → v32` (Glossary Fusion Calibration):** Replaced raw additive glossary channel addition with max-envelope fusion (`e_norm.max(sem) + 0.12 * e_norm.min(sem)`), lifting `W15_OkfGlossary` to **`100.0%` Recall / `91.4` Goldi (`+5.1pt` Recall / `+1.1` Goldi over `v0.0.6`)**.
- **`v33 → v39` (Spherical-Cap Floor, Disjoint `Extends` ARC Hygiene & Non-Double-Counted `SphereIndex`):** Refined `spherical_cap_noise_floor` to the monotone one-sided Hoeffding spherical cap `max(||c_b||_2 / sqrt(D), 0.03) * sqrt(max(1, 0.5 * ln(M + 1)))`, kept 1-pass disjoint `LineSpan` `Extends` reads from falsely polluting `ARC T2`, added 1-hop `f64::next_down` causal boundary co-fetch in `R_unfold_semantic`, scoped incumbent hysteresis to genuine anchors (`is_frequent_anchor || r_u >= 0.65`), and computed `SphereIndex` `subspace_bonus` strictly as the non-double-counted orthogonal residual above PCA `spread`.
- **Verified `v0.0.7` Grand Summary (16 Workloads × 13 Strategies):** **`91.2` Goldilocks (#1 overall, `3W / 0L / 13T` zero losses vs `LATTICE(v0.0.6)`, `14W / 2L / 0T` exact McNemar `p = 0.00418 < 0.05` vs `B3:ObsMask`, `12W / 4L / 0T` vs `B6:HeadroomCrush`)**, **`97.9%` Recall**, **`0.7%` Faults**, **`0.58` Rot**, **`$8.0220` Total Cost (cheaper than both `v0.0.6` `$8.0394` & `v0.0.5` `$8.0370`, 2.1×–5.2× cheaper than every baseline)**, **`70.1%` KVHit%**, **`19,649` MeanTok**, **`100%` Invariants**, **`7.31ms` p95**, **`0` Crashes**, **31/31 integration tests passing**.

---

## [0.0.6] - 2026-12-18

### Added

#### Research Synthesis (`research/09_lsa_and_lmcache_analysis.md`)
- Deep source-level audit of [`Prefrontal-AI/latent-sparse-attention`](https://github.com/Prefrontal-AI/latent-sparse-attention) (LSA, `arXiv:2610.42147`, Tree-LSA / N-LSA) and [`LMCache/LMCache`](https://github.com/LMCache/LMCache) (`arXiv:2510.09665`, CacheBlend EuroSys 2025, CacheGen SIGCOMM 2024, CVE-2025-46570, `#2954` TTLLock refcount underflow), extracting 8 strictly zero-LLM pure-math & serving-engine upgrades while rejecting neural KV quantization, learned attention heads, and arbitrary cross-document attention blending.

#### Unified 4-Regime Chunk-Aligned `LazySweep`, `LmCachePrefix` / `LmCacheBlend` & Rolling Chunk-Chain Telemetry (`lattice/src/types.rs`, `cache/lazysweep.rs`, `features/prefix_aligner.rs`, `features/adapters.rs`)
- **4-Regime Unified `LazySweep` (`LazySweepScheduler::evaluate_unified`):** Unifies Uncached ($P_{\text{buy}}=0$), Strict Prefix ($r=1$ + exact backward chunk-boundary bleed `T_prefix(i) mod cache_block_tokens`), SSA/PDG-gated CacheBlend ($r \in (0, 1)$ over read-only dataflow-decoupled chunks + unblended tail + bleed, emitting `SweepReason::CacheBlendBreakEven`), and PORTAL ($r=0$), with exact post-sweep residual attention-rot attribution and rent conservation across partial cuts (`v28 → v29`).
- **LMCache Provider Adapters & Rolling Chunk-Chain Integrity (`ProviderKind::{LmCachePrefix, LmCacheBlend}`, `ModelSpec::{lmcache_prefix_128k, lmcache_blend_128k}`):** Added `LMCACHE_BLEND_SEPARATOR` (`"\n # # \n"`) framing gated strictly on SSA read-only dataflow decoupling (never blending mutated or error-coupled spans), symmetric physical `cache_block_tokens` / `min_cache_prefix_tokens` server billing, and immutable byte-anchored rolling SHA-256 chunk chains (`compute_rolling_chunk_chain`, `diff_rolling_chunk_chains`) immune to client `bytes_per_token` EMA drift.

#### Layer 3e: Closed-Block Bounded Ward Context Tree, Rank-$r$ Anisotropic UCB Spread Sketch & Entropy-Derived Beam (`lattice/src/graph/hierarchy_tree.rs`, `control.rs`, `info/lexical.rs`, `optimizer.rs`)
- **`ClosedBlockWardTree` (`graph/hierarchy_tree.rs`):** 3-region causal hierarchy (Attention Sinks `S_pin`, Open Local Window `ceil(sqrt(|V|))`, and Merkle-hashed immutable Closed Epoch Blocks) using bounded Ward agglomerative clustering over zero-embedding sparse TF-IDF + AST-symbol + `ResourceKey` + error vectors, with `O(1)` amortized incremental upper-level append and `last_synced_len` fast skip.
- **Rank-$r$ Anisotropic Spread Sketch `S_b` & Online-Calibrated UCB (`c_b · q + z_t * ||S_b^T q||_2`):** Deterministic sparse power-iteration residual axes with participation-ratio effective rank `r = ceil((sum lambda)^2 / sum lambda^2)` preventing Tree-LSA's needle-recall cliff; `z_t` (`ucb_spread_z`) auto-calibrates online in Layer 7 (`control.rs`) on pruned-bucket `FetchArtifact` / page-fault events.
- **Ambient Spherical Noise Gating & Entropy-Derived Dynamic Beam Width:** Filters orthogonal cold closed blocks against the exact ambient vocabulary spherical random-projection floor `||c_b||_2 / sqrt(D)` (`CorpusBm25::vocab_size()`), then selects `ceil(exp(H(p)))` buckets using scaled dot-product entropy (`beta = sqrt(d_q)`) — narrowing to 1–2 buckets on sharp single-epoch needles and widening across all matching epochs on dispersed multi-hop synthesis.
- **Sublinear Prefiltering & Inverted Posting-List Neighbors:** Wired `ClosedBlockWardTree` ahead of link prediction, Tarjan bridges, subset-scoped BM25 (`normalized_scores_hybrid_for_subset`), and `solve_goldilocks_context_with_tree`, plus replaced `O(|V|^2)` neighbor scanning in `CorpusBm25::top_k_neighbors` with inverted posting lists (`term_docs`).

#### N-LSA Variance-Ranked `FoldNode` Unfolding & Causal Micro-Pools (`lattice/src/compiler/dominators.rs`, `rewrite.rs`, `engine.rs`)
- **Variance-Ranked `FoldNode` Expansion (`FoldNode::{intra_dispersion, centroid_terms, original_tokens}`, `fold_expansion_error`):** Tracks exact within-community dispersion $\sigma^2(C)$ during `apply_region_fold_with_stats` so homogeneous low-dispersion folds stay safely compacted while heterogeneous relevant folds incur high `sim(q_t, C) * sqrt(sigma^2(C)) * ln(1 + L(C))` error and trigger priority `R_unfold` (`fold_variance_unfolds`).
- **Causal Micro-Pools (`extract_causal_micro_pools`):** Atomically pairs `Write -> Verify/Test` and `TestFail -> FixWrite` spans before Ward clustering so causal verification evidence is never split across buckets.

#### Proxy CVE-2025-46570 `cache_salt`, `lmcache.skip_save`, Advisory `/evict`, Subagent Shared Prefix & TTLLock `PinLease` (`lattice/src/server/proxy.rs`, `main.rs`, `features/subagents.rs`, `invariants.rs`)
- **Proxy Security & Serving-Engine Telemetry (`server/proxy.rs`, `main.rs`):** Added `--inject-cache-salt`, `--cache-salt-secret`, and `--lmcache-controller` flags; proxy-side pure-Rust RFC 2104 HMAC-SHA256 `cache_salt` injection stripping untrusted client salts (mitigating vLLM/LMCache CVE-2025-46570 timing side-channels); automatic `kv_transfer_params["lmcache.skip_save"] = true` on quarantined prompt injections or `x-lattice-ephemeral: true`; wire-level rolling chunk-chain telemetry; and fail-open advisory `POST /evict` broadcast to `lmcache.v1.api_server` on `POST /lattice/forget` (10th erasure layer).
- **Subagent Shared Chunk-Aligned Prefix Inheritance & Turn-Bounded `PinLease` (`features/subagents.rs`, `invariants.rs`):** Added `SubagentCoordinator::spawn_with_prefix_envelope` inheriting `inherited_zone0_hash`, `inherited_cache_salt`, and `shared_core_readonly_tools` (rendering child diffs cleanly into Zone 3 for ~85%+ parent→child KV reuse), plus saturating ref-counted `PinLease { ref_count, expires_at_turn }` (`pin_with_lease`, `expire_leases`, saturating `unpin` structurally immune to LMCache `#2954`).
- **7 New `ContextStateSnapshot` Telemetry Fields (`features/harness_tools.rs`):** Added `chunk_boundary_bleed_tokens`, `ward_tree_closed_blocks`, `ward_tree_buckets_scored`, `ward_tree_beam_width`, `ucb_spread_z`, `fold_variance_unfolds`, and `active_pin_leases`.

#### Expanded Benchmark Arena (`14` Workloads × `12` Strategies), `28`-Variant Ablations & `26` Integration Tests
- Added **`W13_LmCacheBlend`** (`ModelSpec::lmcache_blend_128k()`, 5 read-only RFC docs + CacheBlend `r=0.15` + volatile Zone-0 + prompt-injection quarantine) and **`W14_UltraLongTree`** (165-turn 6-epoch ultra-long synthesis & multi-hop recall, `ModelSpec::deepseek_128k()`).
- Added 5 new controlled ablation flags (`-ChunkAlign`, `-WardTree`, `-UcbSpread`, `-EntropyBeam`, `-FoldVariance`) → **28-variant ablation study**, plus frozen `LATTICE(v0.0.5)` reference in the arena.
- Added **5 new end-to-end integration tests** → **26/26 integration tests passing** (`test_chunk_aligned_lazysweep_and_cacheblend_pdg_gated_framing`, `test_proxy_cve_2025_46570_cache_salt_skip_save_and_lmcache_controller_evict`, `test_subagent_shared_prefix_inheritance_and_ttllock_pin_leases`, `test_closed_block_ward_tree_ucb_spread_and_entropy_beam`, `test_fold_variance_expansion_error_and_causal_micro_pools`).

### Changed & Fixed (Empirical Iterations `v23 → v29`)
- **`v23 → v24`:** Fixed two interacting bugs exposed by `v23` benchmarks: (1) rolling chunk chain used EMA-drifting client tokens instead of immutable byte-anchored units `(wire_bytes / 4).max(1)`; (2) physical server block-flooring was asymmetric across strategies. Restored `#1` overall immediately (`91.1` Goldi, `69.5%` KVHit%).
- **`v25 → v26`:** Scoped adaptive topology refresh to active tree prefilter, added `O(1)` `last_synced_len` skip + inverted posting lists in `CorpusBm25::top_k_neighbors`, and added exact `ResourceKey` path disambiguation + Ward-tree UCB recall in `R_unfold_semantic` (lifting `W13_LmCacheBlend` to `100.0%` Recall / `94.2` Goldi and `W14_UltraLongTree` to `99.8%` Recall).
- **`v27 → v29`:** Diagnosed and fixed two foundational mathematical bugs: (1) z-scoring zero-overlap closed blocks produced uniform maximum-entropy `H = ln(M)` selecting 100% of unrelated epochs — replaced with exact ambient-vocabulary spherical noise gating `||c_b||_2 / sqrt(D)` + scaled dot-product entropy (`beta = sqrt(d_q)`); (2) partial-cut `LazySweep` credited full prefix rent to tiny tail cuts — fixed with exact post-sweep residual attention-rot attribution (`post_sweep_tokens > effective_window`) and rent conservation, lifting `W1_Refactor` (`92.1 → 92.8`, `$1.31 → $1.19`), `W12` (`89.4 → 89.8`), `W13_LmCacheBlend` (**`94.1` Goldi, `100%` Recall, `0.39` Rot [-23.5% vs `v0.0.5`]**), and `W14_UltraLongTree` (**`88.1` Goldi, `$0.6725` [-4.7%], `72.7%` KVHit% [+1.5pt], `9.79ms` p95 [-12.7% faster than `v0.0.5`]**).
- **Verified `v0.0.6` Grand Summary (14 Workloads × 12 Strategies):** **`91.2` Goldilocks (#1 overall, beating `v0.0.5` `91.1`, `v0.0.3` `90.2`, `v0.0.2` `89.8`, `v0.0.1` `88.1`, and all 7 baselines by `+10.9` to `+33.9` pts)**, **`97.6%` Recall**, **`0.8%` Faults**, **`0.57` Rot (lowest across all LATTICE versions!)**, **`$7.44` Total Cost (`$7.4412`, cheapest across all LATTICE versions & 2.2×–5.5× cheaper than every baseline)**, **`69.6%` KVHit%**, **`17,930` MeanTok**, **`100%` Invariants**, **`0` Crashes**, **26/26 integration tests passing**.

---

## [0.0.5] - 2026-12-18

### Added

#### Full Wiring-Closure Pass (`dox`, `headroom`, `semantica`, `supermemory`)
- **Interval-Aware `LineSpan` `Extends` SSA Liveness (`lattice/src/compiler/ssa.rs`, `engine.rs`):** Added `SsaTracker::apply_effects_with_spans(...)`, `snapshot_spans: HashMap<NodeId, LineSpan>`, and `extended_nodes: Vec<NodeId>` in `SsaStepReport`, wired directly to `classify_span_relation(...)` from `engine.rs` (parsing `start_line`/`end_line` from `args_json`). Disjoint partial-file reads now classify as `RelationKind::Extends` — staying alive together without false SSA `R_kill` clobbering or spurious external-refresh flags — while overlapping reads and whole-file writes classify as `RelationKind::Updates` and cleanly kill superseded slices.
- **Dijkstra Multiplicative Path-Confidence Reinforcement (`lattice/src/engine.rs`):** Wired `HeterogeneousContextGraph::multiplicative_path_confidence(&frontier_ids, 0.85, 2)` into Layer 3d structural reinforcement alongside ACL PPR and Shannon-IDF Adamic-Adar, tightened (`v21 → v22`) to `max_hops = 2` and `conf >= 0.62` to boost high-confidence structural chains without 1-hop chronological chatter.
- **13th MCP Tool `lattice_query_bitemporal` & Conflict Telemetry (`lattice/src/compiler/temporal.rs`, `features/harness_tools.rs`, `server/mcp.rs`):** Added `BitemporalIndex::all_temporal_conflicts()` / `total_temporal_conflicts()`, exposed `temporal_conflicts: usize` in `ContextStateSnapshot`, and added **`lattice_query_bitemporal`** (`valid_at`, `known_at?`, `include_conflicts?`, `namespace?`) to the multi-tenant MCP stdio server (**13 MCP tools total**).
- **Wire-Level HTTP Proxy Prompt-Injection Quarantine (`lattice/src/server/proxy.rs`, `engine.rs`):** Wired deterministic zero-LLM `screen_security_hazards` directly into `LatticeProxy::compress_content_value` across Anthropic `tool_result`, OpenAI `role: "tool"`, and Responses `function_call_output` payloads (skipping local file edit/read tools), losslessly archiving raw payloads via `LatticeEngine::archive_raw_payload` (recoverable via `GET /lattice/artifact/<hash>`), replacing hazardous payloads with deterministic `[LATTICE_QUARANTINED ...]` markers, and incrementing `ProxyStats.injections_quarantined`.
- **Crash-Safe Disk Persistence & Zero-Resurrection WAL Rewriting (`lattice/src/engine.rs`, `store/dag.rs`, `compiler/tms.rs`, `compiler/temporal.rs`, `features/trust.rs`, `features/profile.rs`, `features/erasure.rs`):** Added atomic `epistemic_state.json` snapshot persistence (DRed TMS, Allen-13 `BitemporalIndex` with index rebuild, `TrustLattice`, `DualTimescaleProfile`, `DecisionLedger`) reloaded automatically by `LatticeEngine::open_persistent(...)`, plus atomic `DagLedger::rewrite_wal_atomic()` (`temp + sync_all + rename`) called inside `forget_semantic` so erased secrets/PII are physically scrubbed from `trajectory.jsonl` and never resurrect after restart.

#### Expanded Verification (`21` Integration Tests)
- Updated `test_mcp_stdio_jsonrpc_full_session` (13 MCP tools + `lattice_query_bitemporal`) and added **3 new end-to-end integration tests** (`test_linespan_extends_preserves_disjoint_slices_and_updates_kills_overlap`, `test_proxy_wire_level_prompt_injection_quarantine`, `test_persistent_epistemic_state_survives_restart_and_erasure`).

### Changed & Fixed (Empirical Iterations `v21 → v22`)
- **`v21 → v22`:** Controlled ablations on `v21` detected slight 1-hop chronological Dijkstra noise (`max_hops = 3`, `conf >= 0.45`) dipping `W8` (`95.7 → 95.5`) and `W10` (`95.0 → 94.9`). Tightening to `max_hops = 2`, `conf >= 0.62` fully restored `W8 = 95.7` and `W10 = 95.0 / 100.0% Recall / $0.3880` while lowering total spend across all 12 workloads to **`$6.71` (`-$0.11` vs `v0.0.4`, `-$0.25` vs `v0.0.3`)** and solo latency to **`6.69ms` p95**.
- **Verified `v0.0.5` Grand Summary (12 Workloads):** **`91.3` Goldilocks (#1 overall)**, **`97.3%` Recall**, **`0.8%` Faults**, **`0.52` Rot (lowest!)**, **`$6.71` Total Cost (`$6.7065`, 2.3×–6.0× cheaper than every baseline)**, **`70.0%` KVHit%**, **`16,844` MeanTok**, **`100%` Invariants**, **`6.69ms` p95**, **`0` Crashes**, **21/21 integration tests passing**.

---

## [0.0.4] - 2026-12-18

### Added

#### Research Synthesis (`research/08_semantica_and_supermemory_analysis.md`)
- Deep architectural audit of [`semantica-agi/semantica`](https://github.com/semantica-agi/semantica) and [`supermemoryai/supermemory`](https://github.com/supermemoryai/supermemory), extracting 7 strictly zero-LLM, non-hardcoded mathematical & systems upgrades while rejecting write-time LLM extraction, dreaming lag, neural GraphRAG, non-recursive TMS, and cache-busting hooks.

#### Layer 1d & 1e: SCC-Safe DRed TMS & Allen-13 Bitemporal Algebra (`lattice/src/compiler/tms.rs`, `temporal.rs`)
- **`TruthMaintenanceGraph` (`compiler/tms.rs`):** Typed epistemic/structural relation graph (`Updates`, `Extends`, `Derives`) with `LineSpan` interval classification (`classify_span_relation`), `DerivedArtifact` (`ValidityPolicy::Dependencies | Snapshot`), and **SCC-safe DRed (Delete-and-Rederive)** well-founded least-fixpoint retraction that soundly retracts cyclic self-supporting ghost loops `{A <-> B}` once external base facts retract, while auto-retracting stale `ResolvedLesson`s and `DecisionRecord`s on upstream file overwrites or erasure.
- **`BitemporalIndex` (`compiler/temporal.rs`):** Full **Allen (1983) 13-relation Interval Algebra** (`Before`, `After`, `Meets`, `MetBy`, `Overlaps`, `OverlappedBy`, `Starts`, `StartedBy`, `During`, `Contains`, `Finishes`, `FinishedBy`, `Equals`), bitemporal `valid_at × known_at` `as_of` snapshots, temporal conflict detection, and deterministic `ttl_turns` (`forgetAfter`) expiration coupled to DRed retraction.

#### Layer 2c, 2d, 0f & 6e: Epistemic Trust Lattice, Dual-Timescale Profiles, Decision Ledger & Cryptographic Erasure (`lattice/src/features/`)
- **`TrustLattice` (`features/trust.rs`):** Monotone 4-tier epistemic lattice (`Quarantined < Unverified < Corroborated < Verified`) with deterministic zero-LLM indirect prompt-injection & credential-leak screening (`screen_security_hazards`), `Option<f64>` confidence (never fabricated `1.0`), multi-source corroboration promotion (`Unverified → Corroborated`), and credibility-weighted epistemic conflict resolution (scoped strictly to non-verified vs verified/competing claims so normal verified SSA edits never self-conflict).
- **`DualTimescaleProfile` (`features/profile.rs`):** Cache-optimal separation of durable `StaticProfileEntry` invariants (root DOX rules, pinned constraints, and ARC `T2` anchors surviving `>= 2` JSD phase shifts with `trust >= Corroborated`, buffered and flushed canonically ONLY at `LazySweep` boundaries for **0 Zone-0 KV-cache busts**) vs. compact Zone-3 dynamic notes, feeding durable anchors into Layer 5b `frequent_anchors` with zero-duplication Zone-3 rendering.
- **`DecisionLedger` & `ErasureReceipt` (`features/erasure.rs`):** Provenance-bound architectural/debugging `DecisionRecord`s with zero-LLM Jaccard+token precedent lookup (`find_precedents`), plus atomic 9-layer **`ErasureCoordinator` (`forget_semantic`)** supporting `dry_run` preview and verifiable SHA-256 `ErasureReceipt` zero-residue scrubbing across DAG, MerkleStore (including standalone MCP/Proxy blobs), SQLite FTS5, BM25/PPMI, ContextGraph, BitemporalIndex, TrustLattice, DRed TMS, and DecisionLedger.

#### Layer 3d: Shannon-IDF Adamic-Adar Link Prediction, Dijkstra Path Confidence & Contextualized AST FTS5 Headers (`lattice/src/graph/`)
- **`HeterogeneousContextGraph` (`graph/context_graph.rs`):** Added zero-LLM `adamic_adar_score`, `resource_allocation_score`, Shannon-IDF-weighted Michaelis-Menten bounded `structural_link_affinity` (coupled into both Layer 3b `ppr_scores` and Layer 6d `R_unfold_semantic` 2-hop structural recall), Dijkstra `multiplicative_path_confidence`, and `remove_turn_node`.
- **Contextualized AST Breadcrumbs (`graph/symbols.rs`):** Prepends deterministic `[AST_CONTEXT file=... scopes=[...] imports=[...]]` headers (`code-chunk` pattern) into SQLite FTS5 indexing for higher-precision cold recall.

#### 19 SDK Tools, 12-Tool Multi-Tenant MCP Server & Namespaced Idempotent HTTP Proxy (`lattice/src/server/`)
- Added **5 new `HarnessToolCall` tools** (`RecordDecision`, `FindPrecedents`, `QueryBitemporal`, `ForgetSemantic`, `InspectProfile` → **19 SDK tools total**) and **4 new MCP tools** (`lattice_record_decision`, `lattice_find_precedents`, `lattice_forget_semantic`, `lattice_inspect_profile` → **12 MCP tools total**) with optional multi-tenant `namespace` isolation.
- Upgraded **`LatticeProxy` (`server/proxy.rs`)** with `/ns/<namespace>/...` path-prefix & `x-lattice-namespace` multi-tenant bucket isolation, SHA-256 request idempotency deduplication (`x-idempotency-key` → `idempotent_replays`), and `POST /lattice/forget` scrubbing engine layers plus proxy `frozen_transform_cache` and `idempotency_cache`.

#### Workloads `W11_TruthConflict`, `W12_MultiSessionProfile` & 18 Integration Tests
- Expanded benchmark arena to **12 workloads × 11 strategies** (`LATTICE v0.0.4` vs `v0.0.3` vs `v0.0.2` vs `v0.0.1` vs 7 baselines) and **22-variant ablation suite**, with symmetric `step_forbidden_needles` security/erasure/retraction grading across all strategies.
- Expanded integration test suite from 13 → **18 tests** (proving cyclic DRed retraction, all 13 Allen relations, prompt-injection quarantine, multi-source corroboration & conflict resolution, 9-layer zero-residue erasure, Adamic-Adar/Dijkstra confidence, dual profile, 12-tool multi-tenant MCP, and multi-namespace idempotent proxy with `POST /lattice/forget`).

### Changed & Fixed (Empirical Iterations `v17 → v20`)
- **`v17 → v18`:** Fixed two real bugs exposed by `W11`/proxy tests and `v17` ablations: (1) standalone MCP/Proxy MerkleStore blobs now scrub atomically in `forget_semantic`; (2) `ResolvedLesson` DRed premise matching now strips SSA `@vN` suffixes; (3) scoped `TrustLattice` conflict resolution to epistemic non-verified claims and `Read`/`Write`-only effects (eliminating `W1` 14.3% fault regression → **0.0%** and `W8` 94.0% recall drop → **100.0%**); (4) upgraded Adamic-Adar to Shannon-IDF + Michaelis-Menten saturation; (5) deduplicated `StaticProfile` against `active_constraints` / `dox_contracts_block`.
- **`v19 → v20`:** Fed durable `StaticProfile` phase-surviving anchors into Layer 5b `frequent_anchors` while deduplicating live resources from Zone 3 (driving `W10_Polyglot` to **100.0% Recall / $0.3880 / 82.6% KVHit%**) and refined Layer 3d+6d 2-hop structural seeds strictly to `ToolSpan` AST nodes.
- **Verified `v0.0.4` Grand Summary (12 Workloads):** **`91.3` Goldilocks (#1 overall, Pareto-dominating `v0.0.3` `90.6`, `v0.0.2` `90.2`, `v0.0.1` `88.3`, and all 7 baselines by +11.5 to +38.6 pts)**, **`97.3%` Recall**, **`0.8%` Faults**, **`0.52` Rot (lowest!)**, **`$6.82` Total Cost (2.3×–5.9× cheaper than every baseline)**, **`70.0%` KVHit%**, **`100%` Invariants**, **`7.78ms` p95**, **`0` Crashes**, **18/18 integration tests passing**.

---

## [0.0.3] - 2026-12-18

### Added

#### Drop-In Integration Servers (`lattice/src/server/`)
- **MCP Stdio JSON-RPC 2.0 Server (`lattice mcp`, `server/mcp.rs`):** Spec-compliant Model Context Protocol server (`2024-11-05`) over stdin/stdout with optional `--state-dir` persistence, exposing **8 MCP tools**: `lattice_compress`, `lattice_fetch_artifact`, `lattice_search_session`, `lattice_discover_tools`, `lattice_register_contract`, `lattice_inspect_dox`, `lattice_repo_map`, and `lattice_inspect_state`. Zero external async bloat.
- **Local HTTP/1.1 Reverse Proxy (`lattice proxy`, `server/proxy.rs`):** Pure-Rust multithreaded reverse proxy intercepting Anthropic `/v1/messages`, OpenAI/DeepSeek `/v1/chat/completions`, and OpenAI `/v1/responses`:
  - Applies Zone-0 volatile prefix alignment (`PrefixCacheAligner`) hoisting rotating timestamps/UUIDs/JWTs into trailing context.
  - Applies **memoized live-zone structural compression** (`sha256(raw) -> crushed_text`) so repeated historical turns replay 100% byte-identical prefixes without busting provider KV caches.
  - Archives raw bytes losslessly in `MerkleStore` + FTS5 (recoverable via `GET /lattice/artifact/<hash>`), supports SSE streaming passthrough, strict fail-open on malformed JSON, live upstream `usage` bytes/token calibration, and diagnostics endpoints (`GET /health`, `GET /lattice/stats`).
  - Native pure-Rust `TcpStream` client for `http://` upstreams (Ollama, vLLM, SGLang, LiteLLM, local mocks) plus zero-bloat TLS forwarding for `https://` cloud endpoints.
- **Direct Engine Compression API:** Exposed `LatticeEngine::compress_payload(...)` returning `CompressedPayloadReport` for SDK, MCP, and Proxy consumers.

#### Polyglot Structural AST Skeletonizer (`lattice/src/transform/code_skeleton.rs`, `graph/symbols.rs`)
- Extended `CodeSkeletonizer` from brace-only languages to **3 structural grammar families**:
  1. **Python indentation-scoped AST skeletonizer** (`def`/`async def`/`class`, `@decorator` retention, multi-line signatures, concise docstring retention, triple-quote/bracket continuation tracking, and fail-open `verify_python_syntax` suite validator).
  2. **Ruby keyword-`end` AST skeletonizer** (`module`/`class`/`def`..`end` with fail-open `verify_ruby_balance`).
  3. **Brace-scoped languages** upgraded with multi-line function header support (Rust, TS/JS, Go, Java, C/C++, C#).
- Added **information-theoretic intra-file symbol-specificity IDF gating**: filters out ubiquitous file-wide parameter/context types (occurring in >1/3 of functions, e.g. `AuditContext`, `Session`, `Result`) so 1-hop closure preserves truly specific target handlers while folding boilerplate helpers.
- Upgraded `UniversalSymbolExtractor` with Python `from pkg.mod import Sym`, Ruby `module`, and `.rb`/`.kt`/`.swift`/`.cs`/`.sh`/`.proto`/`.graphql` path support.

#### Layer 4c & 6d: Zero-LLM Semantic Bridging & Proactive Recall (`lattice/src/info/lexical.rs`, `engine.rs`)
- **Length-Invariant Char-3gram Dice Morphological Expansion** (`prefix3_vocab` inverted index, `Dice >= 0.52`) bridging morphological variants (`authenticate <-> authenticator`, `serialize <-> serialization`) in microseconds with zero stemming dictionaries or LLMs.
- **Zero-Redundancy Online Corpus NPMI/PPMI Co-Occurrence Expansion** with strict bridge reach criterion (`df_c > co_df`) discovering session-specific domain bridges (`payment <-> ledger_settlement / invoice_reconciler`) directly from trajectory co-occurrence statistics.
- **Per-Channel Max-Envelope Fusion** (`normalized_scores_hybrid_excluding`) excluding self-matching query nodes so tiny notes never compress long semantic code targets.
- **Layer 6d Semantic Proactive Recall (`R_unfold_semantic`):** On `UserMessage` focus shifts, proactively re-materializes up to 2 non-killed evicted stubs matched by hybrid BM25+PPMI+Morphology into compact Tier-1 `Crushed` skeletons with ARC T2 / S3-Main ghost-hit promotion.

#### Real-Trace Replay Evaluator (`lattice eval`, `lattice/src/bench/eval.rs`) & Workload `W10_Polyglot`
- Added **`lattice eval`** replaying recorded OpenAI/Anthropic/SWE-bench JSONL traces (plus built-in polyglot sample trace and optional `--live-url` HTTP probing) across `RawPassthrough` vs `HeadroomLiveCrush` vs `LATTICE(v0.0.3)` with multi-provider USD cost projections (Anthropic, OpenAI, DeepSeek) and needle retention audits.
- Added **`W10_Polyglot`** benchmark workload (10-workload × 10-strategy arena, 17-variant ablation suite) and **5 new integration tests** (13 total, including live localhost TCP proxy wire tests & full MCP stdio JSON-RPC session tests).

### Changed & Fixed (Empirical Iterations `v11 → v16`)
- Removed redundant per-function `fetch_artifact(...)` strings from folded skeleton bodies (keeping the SHA-256 pointer once in the file header), turning 5-line function folds into >65% net token reduction.
- Scoped `active_symbols` in `engine.rs` to task-frontier nodes (`UserMessage` + unresolved errors + latest `Write`) instead of unrelated peripheral reads; paired with intra-file specificity gating, cut `W10_Polyglot` cost by 37% (`$0.65 → $0.41`).
- Added Zero-Redundancy Bridge Criterion (`df_c > co_df`) + Per-Channel Max-Envelope Fusion + S3-FIFO/ARC ghost-hit promotion on `R_unfold_semantic`, driving `W10_Polyglot` Recall from **`77.4% → 96.8%`** (`+13.7%` vs `v0.0.2`, `+19.4%` vs `v0.0.1`) and Goldilocks from **`86.8 → 93.6`**.
- **Verified `v0.0.3` Grand Summary (10 Workloads):** **`91.1` Goldilocks (#1 overall, vs `v0.0.2` `90.7`, `v0.0.1` `88.5`, `B4:PureLRU` `79.6`, `B6:HeadroomCrush` `75.1`)**, **`97.6%` Recall**, **`0.7%` Faults**, **`0.54` Rot**, **`$6.78` Total Cost**, **`68.1%` KVHit%**, **`100%` Invariants**, **`6.70ms` p95**, **`0` Crashes**, **13/13 integration tests passing**.

---

## [0.0.2] - 2026-12-18

### Added

#### Research Synthesis (`research/07_dox_and_headroom_analysis.md`)
- Deep architectural audit of [`agent0ai/dox`](https://github.com/agent0ai/dox) (hierarchical self-documenting `AGENTS.md` trees) and [`headroomlabs-ai/headroom`](https://github.com/headroomlabs-ai/headroom) (live-zone structural compression, CCR, `CacheAligner`, `TOIN`, `headroom learn`), extracting zero-LLM, non-hardcoded mathematical upgrades while rejecting neural/SLM dependencies and hardcoded heuristics.

#### 4-Tier Multi-Resolution Ladder & Live-Zone `ContentRouter` (`lattice/src/transform/`)
- Added `Outcome::Crushed` (Tier 1 between `Full` and `Stub`, extending Theorem 6.2 Strong Normalization to the well-founded ordinal rank sum `Full=2 > Crushed=1 > Stub=0`).
- **`JsonCrusher` (`transform/json_crusher.rs`):** Two-stage zero-LLM JSON array crusher: strictly lossless schema-factored columnar projection with constant-column hoisting (`const={...}`), followed by masking-resistant **Iglewicz–Hoaglin MAD + Tukey IQR** numeric outliers, **Page–Hinkley CUSUM** sequential change-point detection, categorical regime-flip preservation, Shannon field entropy, TOIN forward-reference weighting, and parameter-free **Satopää Kneedle (2011)** adaptive row cutoffs.
- **`LogCompressor` (`transform/log_compressor.rs`):** Online **Drain log-template clustering (He et al., ICWS 2017)** collapsing repetitive CI/build/test runs (`[x384 L12..L395]`) while preserving 100% of errors, stack traces, boundary framing, and rare templates below the Kneedle elbow.
- **`DiffCompressor` (`transform/diff_compressor.rs`):** Preserves 100% of `@@`/`+`/`-` source code mutations while folding lockfile/generated hunks (`Cargo.lock`, `package-lock.json`, minified files) into 1-line Merkle anchors.
- **`TabularCompressor` (`transform/tabular_compressor.rs`):** CSV/TSV/Markdown pipe-table padding stripping, constant-column factoring, and MAD/CUSUM/Kneedle anomaly row retention.
- **`CodeSkeletonizer` (`transform/code_skeleton.rs`):** Structural signature/import/1-hop dependency-closure code folder with a fail-open delimiter-balance syntax verifier (`verify_delimiter_balance`).

#### Layer 6c: `PrefixCacheAligner` (`lattice/src/features/prefix_aligner.rs`)
- Deterministically extracts volatile Zone-0 tokens (ISO-8601 timestamps, UUIDs, JWTs, Unix epochs, high-entropy hex nonces) into canonical cache-stable slots and **hoists live runtime values into Zone 3 (`[LATTICE_STATE_ANCHOR]`)** — achieving **0 Zone-0 prefix busts** without hiding live timestamps/IDs.
- Adds cryptographic **Byte-Faithful Frozen Prefix Verification** (`SHA-256` across all historical messages on `RentAppendOnly` turns).

#### Layer 2b: Formal DOX `ContractLattice` (`lattice/src/features/contracts.rs`)
- Trie-indexed hierarchical `AGENTS.md` contract registry with deterministic Markdown parsing, automatic root-to-target path-walk activation into **Zone 3** (zero Zone-0 cache invalidation), monotone non-weakening safety semilattice inheritance, **SSA-coupled Dirty Contract Drift Detection** linked to subtree `Verification` commands, and Denning-knee cold-scope expiry.
- Exposed via `TurnEvent::RegisterContract`, `HarnessToolCall::RegisterContract`, and `HarnessToolCall::InspectDoxContracts`.

#### Layer 7b: Online Bayesian TOIN (`lattice/src/features/telemetry.rs`) & Causal Failure→Fix Ledger
- Online per-`(tool_name, ContentKind)` **Beta-Binomial** posterior over post-crush `FetchArtifact` unfold faults automatically relaxing/tightening Kneedle fidelity with zero hardcoded per-tool rules, plus forward-reference key tracking.
- Deterministic **`ResolvedLesson`** synthesis in `SsaTracker` correlating `TestFail → Write → TestPass` into compact verified lessons surfaced in Zone 3 and inherited by spawned `SubagentBrief.inherited_lessons`.

#### Expanded 9-Workload × 9-Strategy Benchmark & 15-Variant Ablation Arena
- Added **`W8_StructStorm`** (200-row JSON telemetry with MAD/CUSUM outliers, lockfile diffs, CSV tables, Drain CI logs & rotating volatile Zone-0 refreshes) and **`W9_DoxMonorepo`** (hierarchical DOX monorepo scope switching & edit drift) with exact prompt-needle verification.
- Added **`B6:HeadroomCrush`** (live-zone crusher without SSA/PDG/LazySweep/DOX/hoisting) and frozen **`LATTICE(v0.0.1)`** reference baseline.

### Changed & Fixed (Empirical Iterations `v6 → v10`)
- Fixed `optimizer.rs` scale-invariant slot sizing (`P75 / eff_cap/16`) so live-zone log crushing never inflates relative cost of active source files.
- Fixed `optimizer.rs` `covered_resources` & `engine.rs` `materialized_live_resources()` to only credit explicit `ToolEffect::Read | Write` effects (eliminating false `src/auth.rs` evictions from incidental error-log path mentions — dropping `W1_Refactor` faults from `19.0% → 0.0%`).
- Fixed `control.rs` zero-lag fault expansion (`on_verified_page_faults`) and uncoupled Mirror Descent utilization (`active_tokens / soft_envelope`) + quartic attention-dilution barrier (`u^3` marginal derivative), cutting `W4_CyclicLoop` faults from `19.0% → 4.8%`.
- Fixed `runner.rs` API usage accounting (stopped double-counting `uncached_toks` in both `input_tokens` and `cache_creation_tokens`), `adapters.rs` zero-null JSON serialization (`skip_serializing_if`) & stable rolling-breakpoint prefix hashing, `engine.rs` hard `usable_window` ceiling guard on `PORTAL`, and `context_graph.rs` / `leiden.rs` `BTreeMap` ordering for 100% determinism.
- **Verified `v0.0.2` Grand Summary (9 Workloads):** **`90.9` Goldilocks (#1, `+2.2` over `v0.0.1`, `+11.7` over `B4:PureLRU`, `+18.1` over `B6:HeadroomCrush`)**, **`97.8%` Recall**, **`0.7%` Faults**, **`0.57` Rot**, **`$6.05` total cost (`-23.9%` vs `v0.0.1`, `2.5×–5.9×` cheaper than every baseline)**, **`67.4%` KVHit%**, **`100%` Invariants**, **`0` crashes**, **8/8 integration tests passing**.

---

## [0.0.1] - 2026-12-18

### Added

#### Research & Empirical Foundation (`research/`)
- Comprehensive cross-harness technical research library (**3,089+ lines**, 100+ verified primary sources & GitHub issues) covering:
  - **9 Frontier & Open-Source Agent Harnesses:** Claude Code, OpenAI Codex (`openai/codex`), DeepSeek Harness (V3.2 / R1 / V4), OpenCode (`anomalyco/opencode` & `opencode-dcp`/Sleev), Charmbracelet Crush, Pi & Oh My Pi (`oh-my-pi`), Nous Research Hermes Agent, Prime Intellect Prime Agent (RLM), and the Mercury Ecosystem (Inception Labs Mercury dLLMs, Cosmic Stack `mercury-agent`, Mercury.com).
  - **Broader Ecosystem & Literature:** Manus, Aider, OpenHands, Letta/MemGPT, Sourcegraph Amp, Factory.ai, Cline/Roo Code, Block Goose, SWE-agent, Cursor, Windsurf, Mastra Observational Memory, Mem0, Zep/Graphiti, plus 41 arXiv papers (NoLiMa, RULER, Chroma Context Rot, Du et al. EMNLP 2025, JetBrains *The Complexity Trap*, Context-Folding, AgentFold, ACON, Focus, RLM, SWE-Pruner, LazySweep, CMV, PORTAL).
  - **Master Synthesis & Category A–E Bug Catalog** (`research/00_MASTER_SYNTHESIS_AND_BUG_MATRIX.md`).

#### LATTICE Core Engine — 7 Mathematical Zero-LLM Layers (`lattice/src/`)
- **Layer 0 — Immutable Storage & Grapheme-Safe Ingress:**
  - Content-addressed SHA-256 **Merkle Artifact Store** (`store/merkle.rs`) guaranteeing zero-loss conservation ($H(\mathcal{H}_t \mid \mathcal{D}_t, \mathcal{M}) = 0$) and atomic disk write-and-rename persistence.
  - Crash-safe append-only **Branching DAG Ledger** (`store/dag.rs`) with git-like `/branch`, `/switch`, `/rewind`, and Lowest Common Ancestor (LCA) lookup.
  - Bundled **SQLite + FTS5 BM25** cold session recall and zero-baseline tool/skill catalog (`store/fts_index.rs`).
  - **Grapheme-Safe Online Ingress Gate** (`ingress.rs`) with median-relative boilerplate detection, deterministic mid-log compiler diagnostic extraction, and single-turn Catch-22 overflow prevention.
- **Layer 1 — Compiler IR & Dataflow Analysis (`compiler/`):**
  - AST-scoped **Static Single Assignment (SSA)** world-state tracker with $O(1)$ Kildall forward reaching definitions (`R_kill`), `OUT_reach` live-out tracking, branch $\phi$-nodes, and **exact SSA Page-Fault Discrimination** (distinguishing controller eviction faults from legitimate external disk edits).
  - **Program Dependence Graph (PDG)** (`compiler/pdg.rs`) for $O(|V|+|E|)$ backward causal slicing and shortest causal radius computation.
  - **Cooper–Harvey–Kennedy Dominator** SESE verified sub-task folding (`compiler/dominators.rs`) preserving live-out boundary definitions intact.
- **Layer 2 — Formal Logic Invariant Guard (`invariants.rs`):**
  - Non-evictable logical floor $S_{\text{pin}}(t)$ protecting system root, active user constraints, unresolved errors, live uncommitted edits, and manual pins.
  - Deterministic **Tail Artifact & Failed-Attempts Manifest** decoupling loaded rules, artifact trails, and negative tool evidence from mutable message text.
  - Session-typed atomic **`ToolSpan`** product nodes making orphaned `tool_use`/`tool_result` crashes impossible by Rust's type system.
- **Layer 3 — Sublinear Heterogeneous Context Graph (`graph/`):**
  - Multi-language symbol/reference extractor and Aider-style Personalized PageRank **Repository Map** with exact binary-search token packing (`graph/symbols.rs`).
  - Heterogeneous `Turn ↔ Resource ↔ Symbol ↔ Error` graph running **Andersen–Chung–Lang (FOCS 2006) Local Push PPR** in $O(1/(\alpha_t\epsilon))$ with topology-derived restart rate $\alpha_t = (1 + r_{\text{eff}})^{-1}$ and **Tarjan Articulation-Point** bridge protection (`graph/context_graph.rs`).
  - **Leiden Community Detection** with connectedness refinement and parameter-free conductance $\phi(C)$ folding filter (`graph/leiden.rs`).
- **Layer 4 — Zero-LLM Information Theory (`info/`):**
  - Real **Zstandard (RFC 8878)** intrinsic entropy density $\rho(u) = C(u)/|u|$, cached prefix-dictionary marginal novelty $\Delta C(u \mid S)$, and single-dictionary frontier NCD (`info/compression.rs`).
  - Identifier-aware corpus-scaled **Okapi BM25** and bounded **Jensen-Shannon Divergence (JSD)** MAD phase-shift detector (`info/lexical.rs`).
- **Layer 5 — Adaptive OS Caching & Endogenous Goldilocks Solver (`cache/eviction.rs`, `optimizer.rs`):**
  - Resource-aware **Weighted ARC** ($T_1/T_2/B_1/B_2$ zero-constant ghost $p_t$), **S3-FIFO** one-hit filter, **LIRS** cyclic IRR tracker, and **Denning Working-Set Knee** $\Delta^*$.
  - **CELF / Distorted Greedy** submodular-minus-convex-dilution solver maximizing frontier coverage, orthogonal working-set resource coverage, cluster diversity, and `zstd` novelty minus cubic attention dilution and dual shadow cost—determining optimal context size $B_t^*$ endogenously with zero hardcoded thresholds.
- **Layer 6 — Prefix-Cache Economics & Certified Rewrites (`cache/lazysweep.rs`, `rewrite.rs`):**
  - Decoupled Mark-vs-Sweep **Online Ski-Rental / LazySweep** (deterministic 2-competitive and Karlin $e/(e-1)$ randomized) with $O(t)$ optimal cut frontier $i^*$ and zero-buy **PORTAL** visibility-mask pass-through.
  - Certified confluent algebraic rewrite engine $\{R_{\text{kill}}, R_{\text{stub}}, R_{\text{fold}}, R_{\text{unfold}}\}$ enforcing Subject Reduction, Strong Normalization, Confluence, and Zero-Loss Merkle Conservation.
- **Layer 7 — Closed-Loop Online Controller (`control.rs`):**
  - **Primal-Dual Mirror Descent** ($\lambda_t$), **AIMD** working-set envelope control, **EXP3 / Hedge** online signal weighting ($\mathbf{w}_t$), deterministic state-hash rot-loop detection, and unbiased live API `usage` bytes/token calibration.

#### Agent Harness Tools, Protocol Adapters & Multi-Agent Isolation (`lattice/src/features/`)
- 12 exposed context tools (`fetch_artifact`, `search_session`, `discover_tools`, `inspect_context_state`, `pin_invariant`, `unpin_invariant`, `branch_context`, `switch_branch`, `rewind_context`, `generate_repo_map`, `spawn_subagent`, `commit_subagent_handoff`).
- **Zero-Baseline Progressive Tool & Skill Router** (`tools_router.rs`) and **TTSR (Time-Traveling Stream Rules)** (`ttsr.rs`).
- **Multi-Agent Coordinator** (`subagents.rs`) with physically filtered tool registries, single-writer path locks, zero-copy Merkle discovery index, depth limits, and typed handoff contracts.
- **Universal Provider Protocol Adapters** (`adapters.rs`) for Anthropic, OpenAI Responses/Chat, DeepSeek-V3.2 (turn-scoped reasoning), PORTAL/SGLang, and Generic endpoints, with $O(n)$ pre-flight verification, SHA-256 prefix-stability telemetry, and cache-TTL keepalive monitoring.

#### Benchmark Arena, Scientific Iterations (`v0 → v5`) & Developer Experience
- 7-workload × 6-baseline × 9-metric quantitative benchmark arena (`lattice/src/bench/`) plus 10-variant controlled ablation suite.
- Iterated empirically through **5 versions (`v0 → v5`)**, improving Grand Mean Goldilocks score from `75.2` → **`87.4`** (#1 overall, +9.3 pts over runner-up), Recall from `52.7%` → **`96.4%`**, Faults from `18.5%` → **`3.1%`**, at lowest total billed cost (**$8.98** vs. $9.46–$25.10) with **100% invariant retention** and **0 crashes**.
- Added `docs/` documentation suite, Best-README-Template `README.md`, minimal geometric SVG logo/banner (`assets/`), `justfile` powered by `forge`, MIT `LICENSE`, and zero-warning integration test suite.
