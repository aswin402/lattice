# Benchmarks, Ablations & Iterative Improvement (`v0 → v68`)

LATTICE is validated by a 100% bit-exact deterministic benchmark arena (`just bench`, `just ablate`, and `just eval`) evaluating **26 multi-turn, structured-data, DOX-monorepo, polyglot-semantic, epistemic-conflict, multi-phase-profile, LMCache CacheBlend, ultra-long 6-epoch tree, OKF zero-overlap glossary, BasinKV `B=16` scale, FastCDC polyglot-format, volatile-diff, gradual-drift, obfuscated-security, Engram boilerplate/50:1, GLM-5.4 forced-thinking/multimodal, Qwen hybrid DeltaNet/CSA2, MiniMax-M4 loop/backstops, MFlashKV 2-tier HBM+SSD, predictive Markov lookahead, and adversarial workloads (`W1`–`W26`)** against **7 industry baselines** plus frozen `LATTICE(v0.0.10)`–`LATTICE(v0.0.1)` across **9 quantitative metrics** + **Paired Exact Two-Sided McNemar Significance** — with symmetric physical `cache_block_tokens` / `min_cache_prefix_tokens` / 2-tier HBM+SSD wire-level KV-cache billing, ground-truth oracle resource + needle recall, forbidden-leak security/erasure enforcement, page-fault detection, Context Rot scoring, and crash enforcement.

---

## 1. Benchmark Arena Summary (`LATTICE v0.0.11` vs. `v0.0.10`–`v0.0.1` vs. 7 Baselines)

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | p95ms | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.11`** | **94.1** | **98.8%** | **0.2%** | **0.24** | **$8.1105** | **69.9%** | **11,413** | **100%** | **3.09** | **0** |
| `LATTICE v0.0.10` | 93.9 | 98.8% | 0.2% | 0.26 | $8.6724 | 70.0% | 11,722 | 100% | 3.19 | 0 |
| `LATTICE v0.0.9` | 93.7 | 98.8% | 0.2% | 0.28 | $9.0862 | 70.4% | 12,995 | 100% | 3.19 | 0 |
| `LATTICE v0.0.8` | 91.5 | 98.6% | 0.2% | 0.43 | $9.8578 | 72.5% | 15,824 | 99% | 3.00 | 1 |
| `LATTICE v0.0.7` | 91.0 | 97.8% | 1.0% | 0.57 | $12.7506 | 70.8% | 19,430 | 99% | 3.64 | 0 |
| `LATTICE v0.0.6` | 91.0 | 97.6% | 0.9% | 0.57 | $12.7206 | 70.9% | 19,409 | 99% | 3.61 | 0 |
| `LATTICE v0.0.5` | 91.0 | 97.6% | 0.9% | 0.57 | $12.6818 | 70.9% | 19,294 | 99% | 3.56 | 0 |
| `LATTICE v0.0.3` | 90.6 | 97.7% | 0.9% | 0.60 | $12.5821 | 70.8% | 19,203 | 98% | 3.71 | 0 |
| `LATTICE v0.0.2` | 90.2 | 96.3% | 1.0% | 0.59 | $12.3195 | 71.1% | 18,933 | 98% | 3.27 | 0 |
| `LATTICE v0.0.1` | 89.0 | 95.6% | 1.0% | 0.61 | $14.7159 | 69.0% | 20,035 | 94% | 3.14 | 0 |
| `B2:Fixed80%` | 83.1 | 96.2% | 0.4% | 1.73 | $22.5575 | 75.4% | 41,602 | 81% | 0.03 | 1 |
| `B4:PureLRU` | 81.8 | 82.6% | 10.0% | 0.51 | $30.1198 | 41.8% | 19,497 | 95% | 0.02 | 0 |
| `B6:HeadroomCrush` | 80.2 | 97.4% | 0.0% | 1.66 | $26.8077 | 77.2% | 37,636 | 95% | 0.32 | 96 |
| `B3:ObsMask(M=10)` | 77.3 | 78.2% | 0.9% | 0.70 | $47.1927 | 23.2% | 23,526 | 96% | 0.02 | 8 |
| `B5:LossyLLMSum` | 74.8 | 81.4% | 7.2% | 0.47 | $33.1063 | 65.3% | 18,300 | 53% | 9.71 | 2 |
| `B0:KeepAll` | 68.9 | 97.4% | 0.0% | 2.11 | $38.4787 | 76.4% | 57,755 | 95% | 0.03 | 154 |
| `B1:SlidingWin(10)` | 62.7 | 77.3% | 0.9% | 0.68 | $48.8790 | 14.2% | 22,725 | 26% | 0.02 | 8 |

**Paired Exact Two-Sided McNemar Significance (`just bench`):**
* **`LATTICE(v0.0.11)` vs `B6:HeadroomCrush`:** **`26W / 0L / 0T`** (**unanimous 26/26 clean sweep, exact two-sided $p = 0.00000 < 0.05$**, `0` vs `96` crashes)
* **`LATTICE(v0.0.11)` vs `B3:ObsMask(M=10)`:** **`26W / 0L / 0T`** (**unanimous 26/26 clean sweep, exact two-sided $p = 0.00000 < 0.05$**)
* **`LATTICE(v0.0.11)` vs `LATTICE(v0.0.10)`:** **`3W / 0L / 23T`** (**zero losses across all 26 workloads!**)
* **`LATTICE(v0.0.11)` vs `LATTICE(v0.0.9)`:** **`11W / 0L / 15T`** (**exact two-sided $p = 0.00098 < 0.05$**)

---

## 2. The 26 Stress Workloads

| Workload | Model & Pricing Regime | What It Stress-Tests | `LATTICE v0.0.11` Result |
| :--- | :--- | :--- | :--- |
| **`W1_Refactor`** | Anthropic 200K (`1.25×` write / `0.1×` read) | 91-turn multi-file refactor, edits, stale reads, test fail→pass SESE cycles, grep noise | **94.7 Goldi (#1, +0.3 vs `v0.0.8`)**, 100% Recall, 0% Fault, **0.36 Rot**, **86.8% KVHit**, **$0.7893 (-15.5% vs `v0.0.8`)** |
| **`W2_LogSpill`** | OpenAI 200K (`1.0×` / `0.1×`, 128-tok blocks) | 24 massive 40–180KB CI logs with buried mid-log compiler errors | **98.4 Goldi (#1, beating `HeadroomCrush` 98.0!)**, 100% Recall, 0% Fault, **0.01 Rot**, **$0.0789 (-17.4% vs `v0.0.8`)**, **85.7% KVHit** |
| **`W3_ScanAnchor`** | Anthropic 200K | 40 sequential one-hit plugin scans + 3 core spec anchors (Causal ARC/S3-FIFO/TinyLFU vs LRU) | **95.1 Goldi (#1, +0.6 vs `v0.0.8`)**, **98.1% Recall**, **0.0% Fault**, **0.18 Rot (-35.7%)**, **79.8% KVHit**, **$0.8284** |
| **`W4_CyclicLoop`** | Tight 32K Uncached ($\rho = 1.0$) | 7-file cyclic working set larger than $L_{\text{eff}}$ (2-Step Markov Lookahead Demand Paging + Verified Denning Shield) | **82.5 Goldi (#1, +2.3 vs `v0.0.10` 80.2, +2.5 vs `ObsMask` 80.0!)**, **91.9% Recall**, **2.4% Fault**, **0.46 Rot (-46.5%!)**, **$0.9527 (-27.2%!)**, **11,077 MeanTok (-27.2%)**, **0 Crashes** |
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
| **`W25_MFlashKvTier`** | MiniMax `MFlashKV` 1M (8,192 HBM + 4 KiB SSD overflow, 16-tok blocks) | DeepSWE-style archival reads & logs spilling past HBM hot pool into 2.8×-costlier NVMe SSD tier while preserving 3 core modules | **95.1 Goldi (#1, +0.3 vs `v0.0.10` 94.8, +6.4 vs `HeadroomCrush` 88.7!)**, **100.0% Recall**, **0.0% Fault**, **0.18 Rot (-21.7%!)**, **$0.3165 (-5.9%!)**, **19,167 MeanTok (-11.2%)** |
| **`W26_Lookahead`** | Tight 32K Uncached ($\rho = 1.0$, $L_{\text{eff}} = 12,288$) | Two abrupt phases of 5-stage repeating pipelines (`planner→reporter`, `codec→ack`) interleaved with bulky scan noise testing Prefill/Phase Warmup & 2-Step Lookahead over scan noise | **79.7 Goldi (#1, +0.5 vs `v0.0.10` 79.2, overtaking `ObsMask` 79.3!)**, **92.9% Recall**, **1.7% Fault**, **1.11 Rot (-13.3%!)**, **$2.1684 (-7.9%!)**, **17,209 MeanTok (-7.9%)**, **0 Crashes** (vs `49` on `HeadroomCrush`) |

---

## 3. Iteration Trajectory (`v0 → v68`) & 54-Variant Controlled Ablations

See the complete `v0 → v68` root-cause iteration log and 54-variant ablation proof table in [ITERATION_REPORT.md](../ITERATION_REPORT.md).

## Reproducing Locally

```sh
just bench       # Full 26-workload x 17-strategy comparison table + exact McNemar significance
just ablate      # 54-variant layer-by-layer ablation study
just eval        # Real-trace JSONL replay evaluator (or pass --trace path.jsonl)
just stress      # W6 adversarial torture suite
just bench-json  # Machine-readable JSON metrics
```
