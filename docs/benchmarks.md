# Benchmarks, Ablations & Iterative Improvement (`v0 → v63`)

LATTICE is validated by a 100% bit-exact deterministic benchmark arena (`just bench`, `just ablate`, and `just eval`) evaluating **24 multi-turn, structured-data, DOX-monorepo, polyglot-semantic, epistemic-conflict, multi-phase-profile, LMCache CacheBlend, ultra-long 6-epoch tree, OKF zero-overlap glossary, BasinKV `B=16` scale, FastCDC polyglot-format, volatile-diff, gradual-drift, obfuscated-security, Engram boilerplate/50:1, GLM-5.4 forced-thinking/multimodal, Qwen hybrid DeltaNet/CSA2, MiniMax-M4 loop/backstops, and adversarial workloads (`W1`–`W24`)** against **7 industry baselines** plus frozen `LATTICE(v0.0.9)`–`LATTICE(v0.0.1)` across **9 quantitative metrics** + **Paired Exact Two-Sided McNemar Significance** — with symmetric physical `cache_block_tokens` / `min_cache_prefix_tokens` wire-level KV-cache billing, ground-truth oracle resource + needle recall, forbidden-leak security/erasure enforcement, page-fault detection, Context Rot scoring, and crash enforcement.

---

## 1. Benchmark Arena Summary (`LATTICE v0.0.10` vs. `v0.0.9`–`v0.0.1` vs. 7 Baselines)

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | p95ms | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.10`** | **94.5** | **99.0%** | **0.1%** | **0.22** | **$5.9825** | **72.7%** | **11,022** | **100%** | **3.44** | **0** |
| `LATTICE v0.0.9` | 94.3 | 99.0% | 0.1% | 0.25 | $6.3963 | 73.1% | 12,401 | 100% | 3.44 | 0 |
| `LATTICE v0.0.8` | 93.1 | 98.8% | 0.1% | 0.38 | $7.0273 | 75.1% | 15,224 | 99% | 3.34 | 0 |
| `LATTICE v0.0.7` | 91.7 | 98.3% | 0.5% | 0.54 | $9.6511 | 73.5% | 18,620 | 99% | 4.27 | 0 |
| `LATTICE v0.0.6` | 91.7 | 98.2% | 0.4% | 0.54 | $9.6440 | 73.6% | 18,633 | 99% | 4.26 | 0 |
| `LATTICE v0.0.5` | 91.7 | 98.2% | 0.4% | 0.54 | $9.6051 | 73.6% | 18,508 | 99% | 4.15 | 0 |
| `LATTICE v0.0.3` | 91.2 | 98.2% | 0.4% | 0.57 | $9.5011 | 73.5% | 18,413 | 97% | 4.13 | 0 |
| `LATTICE v0.0.2` | 90.8 | 96.7% | 0.5% | 0.56 | $9.3115 | 73.8% | 18,201 | 97% | 4.03 | 0 |
| `LATTICE v0.0.1` | 89.5 | 95.9% | 0.5% | 0.58 | $11.6400 | 71.7% | 19,361 | 94% | 3.73 | 0 |
| `B2:Fixed80%` | 83.7 | 96.2% | 0.4% | 1.70 | $19.3871 | 77.9% | 40,322 | 82% | 0.03 | 1 |
| `B4:PureLRU` | 82.9 | 85.1% | 8.0% | 0.52 | $27.4113 | 44.1% | 19,272 | 95% | 0.03 | 0 |
| `B6:HeadroomCrush` | 82.8 | 97.4% | 0.0% | 1.54 | $17.8324 | 79.8% | 34,919 | 95% | 0.47 | 47 |
| `B3:ObsMask(M=10)` | 77.5 | 78.9% | 1.0% | 0.69 | $43.2949 | 24.6% | 23,461 | 95% | 0.03 | 8 |
| `B5:LossyLLMSum` | 76.5 | 84.1% | 5.0% | 0.48 | $29.8422 | 67.5% | 18,377 | 55% | 9.52 | 2 |
| `B0:KeepAll` | 70.7 | 97.4% | 0.0% | 2.00 | $29.2804 | 79.0% | 55,828 | 95% | 0.04 | 105 |
| `B1:SlidingWin(10)` | 63.0 | 77.9% | 1.0% | 0.67 | $45.0380 | 15.1% | 22,641 | 26% | 0.03 | 8 |

**Paired Exact Two-Sided McNemar Significance (`just bench`):**
* **`LATTICE(v0.0.10)` vs `B6:HeadroomCrush`:** **`24W / 0L / 0T`** (**unanimous 24/24 clean sweep, exact two-sided $p = 0.00000 < 0.05$**, `0` vs `47` crashes)
* **`LATTICE(v0.0.10)` vs `B3:ObsMask(M=10)`:** **`24W / 0L / 0T`** (**unanimous 24/24 clean sweep, exact two-sided $p = 0.00000 < 0.05$**)
* **`LATTICE(v0.0.10)` vs `LATTICE(v0.0.9)`:** **`8W / 0L / 16T`** (**zero losses across all 24 workloads, exact two-sided $p = 0.00781 < 0.05$**)
* **`LATTICE(v0.0.10)` vs `LATTICE(v0.0.8)`:** **`20W / 1L / 3T`** (**exact two-sided $p = 0.00002 < 0.05$**)

---

## 2. The 24 Stress Workloads

| Workload | Model & Pricing Regime | What It Stress-Tests | `LATTICE v0.0.10` Result |
| :--- | :--- | :--- | :--- |
| **`W1_Refactor`** | Anthropic 200K (`1.25×` write / `0.1×` read) | 91-turn multi-file refactor, edits, stale reads, test fail→pass SESE cycles, grep noise | **94.7 Goldi (#1, +0.3 vs `v0.0.8`)**, 100% Recall, 0% Fault, **0.36 Rot**, **86.8% KVHit**, **$0.7893 (-15.5% vs `v0.0.8`)** |
| **`W2_LogSpill`** | OpenAI 200K (`1.0×` / `0.1×`, 128-tok blocks) | 24 massive 40–180KB CI logs with buried mid-log compiler errors | **98.4 Goldi (#1, beating `HeadroomCrush` 98.0!)**, 100% Recall, 0% Fault, **0.01 Rot**, **$0.0789 (-17.4% vs `v0.0.8`)**, **85.7% KVHit** |
| **`W3_ScanAnchor`** | Anthropic 200K | 40 sequential one-hit plugin scans + 3 core spec anchors (Causal ARC/S3-FIFO/TinyLFU vs LRU) | **95.1 Goldi (#1, +0.6 vs `v0.0.8`)**, **98.1% Recall**, **0.0% Fault**, **0.18 Rot (-35.7%)**, **79.8% KVHit**, **$0.8284** |
| **`W4_CyclicLoop`** | Tight 32K Uncached ($\rho = 1.0$) | 7-file cyclic working set larger than initial $L_{\text{eff}}$ (Verified Denning Working-Set Shield + Pre-Paging) | **80.2 Goldi (#1, beating `ObsMask` 80.0!)**, **91.9% Recall**, **2.4% Fault (1 cold-start discovery fault)**, 0.86 Rot, **$1.3095**, **0 Crashes** |
| **`W5_PhaseShift`** | DeepSeek-V3.2 128K (64-tok disk cache) | 3 abrupt domain shifts (Rust Auth → TS UI → SQL Ops) + turn-scoped reasoning + phase demotion | **90.5 Goldi (#1, +1.0 vs `v0.0.8`)**, 94.1% Recall, 0% Fault, **0.45 Rot (-38.4%)**, **$0.0574 (-29.0%)**, 100% Invariants |
| **`W6_Adversarial`** | Anthropic 200K → 32K switch | Empty `lsp_diagnostics` (Crush `#4780`), emoji UTF-8 boundaries, 120KB tool inputs, `/model` switch, external formatter edits, rot loops | **89.3 Goldi (#1, +0.2 vs `v0.0.8`)**, 100% Recall, 0% Fault, **0.15 Rot**, **$0.2678 (-6.2%)**, **0 Crashes** |
| **`W7_Portal`** | SGLang PORTAL 128K ($P_{\text{buy}} = 0$) | Refactor under token-level visibility masks | **98.7 Goldi (#1)**, 100% Recall, 0% Fault, **95.2% KVHit**, **0.06 Rot**, **$0.1736 (-2.9%)** |
| **`W8_StructStorm`** | Anthropic 200K | 200-row JSON arrays (buried MAD/CUSUM/error), `Cargo.lock` unified diffs, CSV tables, Drain CI logs & rotating volatile Zone-0 tokens | **96.6 Goldi (#1, +0.4 vs `v0.0.8`)**, **100% Recall**, 0% Fault, **0.15 Rot (-28.6%)**, **$0.4584 (-9.6%)**, **85.5% KVHit** |
| **`W9_DoxMonorepo`** | OpenAI 200K (128-tok blocks) | Multi-crate hierarchical `AGENTS.md`/`CLAUDE.md` scope switching, non-weakening invariants, edit drift & verification | **94.6 Goldi (#1, +0.2 vs `v0.0.8`)**, **100% Recall**, **100% Invariants**, **0.20 Rot**, **$0.3076** |
| **`W10_Polyglot`** | Anthropic 200K | Python FastAPI & Ruby `end` skeletonizers, char 3-gram morphology, online corpus PPMI, AdaGReS redundancy & deep-cut LazySweep | **94.7 Goldi (#1, +2.7 vs `v0.0.8`, beating `HeadroomCrush` 91.6!)**, **100.0% Recall**, 0% Fault, **0.14 Rot (-33.3%)**, **$0.5101 (-16.8%)** |
| **`W11_TruthConflict`** | Anthropic 200K | Unverified web claim vs verified workspace conflict, 6 prompt-injection waves, PII leak + atomic erasure, bitemporal TTL & DRed TMS | **93.2 Goldi (#1)**, **0.21 Rot**, **100% Invariants (0 leaks)**, **$0.0651** |
| **`W12_MultiSessionProfile`** | DeepSeek-V3.2 128K (64-tok blocks) | 3-phase >120K-token multi-domain session testing Static Profile promotion, canonical target-stem anchoring, `Extends` & 2-hop Adamic-Adar | **94.4 Goldi (#1, +1.4 vs `v0.0.8`)**, **100.0% Recall**, **0.0% Fault**, **0.22 Rot (-53.2%!)**, **$0.0685**, **100% Invariants** |
| **`W13_LmCacheBlend`** | LMCache CacheBlend 128K (256-tok chunks, `r=0.15`) | 5 read-only RFC docs + live `src/router.rs` mutations + volatile Zone-0 + prompt-injection quarantine with zero-leak symbol hygiene | **95.4 Goldi (#1, +0.8 vs `v0.0.8`, +10.2 vs `HeadroomCrush`)**, **100.0% Recall**, **0.26 Rot (-23.5%)**, **$0.0779 (-10.9%)**, **84.8% KVHit**, **100% Invariants** |
| **`W14_UltraLongTree`** | DeepSeek-V3.2 128K (64-tok blocks) | 165-turn 6-epoch ultra-long audit testing TurboVec `b4`/`b2` WardTree, deep-cut `LazySweep`, and 5.5× leaner compact structural stubs | **93.9 Goldi (#1, +2.7 vs `v0.0.8`, beating `B3:ObsMask` 91.4 by +2.5!)**, **99.9% Recall**, **0.45 Rot (-55.9%!)**, **$0.2101 (-26.3%!)**, **85.6% KVHit**, **3.61ms p95** |
| **`W15_OkfGlossary`** | DeepSeek-V3.2 128K (64-tok blocks) | Zero-overlap NoLiMa acronym queries (`k8s`, `wal`, `oidc`, `slo`) + OKF v0.3 `verified.at < generated.at` & `review_after` staleness badges | **94.4 Goldi (#1, +0.4 vs `v0.0.8`)**, **100.0% Recall**, **0.20 Rot (-31.0%)**, **$0.0592 (-6.3%)**, **100% Invariants** |
| **`W16_BasinScale`** | BasinKVLocal 256K (`B=16` local serving) | 5-epoch `B4 → B2` cold compaction + disjoint `LineSpan` `Extends` continuations + deep-cut `LazySweep` | **95.1 Goldi (#1, +1.4 vs `v0.0.8`)**, **100.0% Recall**, **0.26 Rot (-43.5%)**, **$0.1927 (-26.0%)**, **82.0% KVHit**, **100% Invariants** |
| **`W17_PolyglotFmt`** | OpenAI 200K (128-tok blocks) | Go receivers, Rust lifetimes/raw strings, YAML/TOML configs, JSONL streams, RFC-4180 CSV/Markdown tables & FastCDC-2020 sibling edits | **97.2 Goldi (#1, beating `HeadroomCrush` 97.0 & `-LexFsmCdc` 96.7)**, **100.0% Recall**, **0.07 Rot**, **$0.1704 (-23.1% vs `-LexFsmCdc` `$0.2217`!)**, **81.1% KVHit (+4.9pt)** |
| **`W18_VolatileDiff`** | Anthropic 200K | Custom rotating Zone-0 build counters/nonces + static Git SHA preservation + Cross-Turn Token-Diff hoisting + Context-Clash cut dominance | **93.3 Goldi (#1, +0.5 vs `v0.0.8`, +15.2 vs `HeadroomCrush`)**, **100.0% Recall**, **0.34 Rot (-29.2%)**, **$0.1673 (-12.0%)**, **71.6% KVHit**, **100% Invariants** |
| **`W19_GradualDrift`** | DeepSeek-V3.2 128K (64-tok blocks) | Slow progressive domain drift across 4 overlapping phases testing Conjugate NIG BOCPD + Conformal E-Detector + ACT-R/TinyLFU phase demotion | **93.0 Goldi (#1, +0.9 vs `v0.0.8`)**, **100.0% Recall**, **0.45 Rot (-30.8%)**, **$0.0692 (-27.2%)**, **76.5% KVHit**, **100% Invariants** |
| **`W20_SecAndErase`** | Anthropic 200K | 5 obfuscated injection attacks (Unicode Tags `U+E0000`, Bidi `U+202E`, UTS #39 Cyrillic confusables, zero-width splitters, Base64 smuggling) + deep inactive-branch/`args_json`/`DecisionLedger` erasure | **97.8 Goldi (#1, +14.3 vs `v0.0.8` `83.5`!)**, **100.0% Recall**, **0.01 Rot (vs `1.04`!)**, **100% Invariants (vs `66%` in `v0.0.8` & all baselines!)**, **$0.0666** |
| **`W21_EngramBoiler`** | DeepSeek-V4.1-Flash 1M (50:1 cache discount!) | 24 CI runs wrapped in repeating static SDK banners + surjective compound-entity surface variants (`Token-Guard-V2` ↔ `token guard v2`) | **98.4 Goldi (#1, +0.5 vs `v0.0.9`, beating all 7 baselines!)**, **100.0% Recall**, **0.03 Rot (-50%)**, **$0.0031 (-26.2%!)**, **88.6% KVHit**, **7,353 MeanTok (-28.5%)** |
| **`W22_ThinkMedia`** | Z.ai GLM-5.4 1M (forced thinking, 5:1 discount) | 14 visual GUI `MediaFrame` Base64 payloads + interleaved forced-thinking blocks + edits to `ui_controller.rs` | **96.4 Goldi (#1, +2.8 vs `v0.0.9`, +5.2 vs `HeadroomCrush`!)**, **100.0% Recall**, **0.10 Rot (-79.6%!)**, **$0.0434 (-87.2% / 7.8× cheaper than `v0.0.9`!)**, **2,562 MeanTok (-90.6%!)** |
| **`W23_HybridCsa2`** | Qwen Hybrid Gated-DeltaNet 256K (75% recurrent) | 4-epoch multi-subgoal bursts + Epoch-0 dispersed needle testing CSA2 `Reuse`/DSA/MSA2/NSA/HCA + recurrent suffix replay | **94.4 Goldi (#1, +0.1 vs `v0.0.9`)**, **100.0% Recall**, **0.27 Rot**, **$0.0711**, **76.2% KVHit (+2.3pt vs `v0.0.9`!)** |
| **`W24_LoopBackstop`** | MiniMax-M4 1M/40K eff (16:1, 16-tok blocks) | Early `PendingUserAsks` Host Backstops + 2-step oscillating tool error cycle + degenerate marathon-thinking spam + Skip-Obs BOCPD | **96.7 Goldi (#1, beating `v0.0.9` 96.6 & `HeadroomCrush` 96.6!)**, **100.0% Recall**, **0.08 Rot**, **$0.0522 (-4.0%)**, **77.4% KVHit** |

---

## 3. Iteration Trajectory (`v0 → v63`) & 50-Variant Controlled Ablations

See the complete `v0 → v63` root-cause iteration log and 50-variant ablation proof table in [ITERATION_REPORT.md](../ITERATION_REPORT.md).

## Reproducing Locally

```sh
just bench       # Full 24-workload x 16-strategy comparison table + exact McNemar significance
just ablate      # 50-variant layer-by-layer ablation study
just eval        # Real-trace JSONL replay evaluator (or pass --trace path.jsonl)
just stress      # W6 adversarial torture suite
just bench-json  # Machine-readable JSON metrics
```
