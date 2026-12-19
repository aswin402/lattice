# Benchmarks, Ablations & Iterative Improvement (`v0 → v59`)

LATTICE is validated by a 100% bit-exact deterministic benchmark arena (`just bench`, `just ablate`, and `just eval`) evaluating **20 multi-turn, structured-data, DOX-monorepo, polyglot-semantic, epistemic-conflict, multi-phase-profile, LMCache CacheBlend, ultra-long 6-epoch tree, OKF zero-overlap glossary, BasinKV `B=16` scale, FastCDC polyglot-format, volatile-diff, gradual-drift, obfuscated-security, and adversarial workloads (`W1`–`W20`)** against **7 industry baselines** plus frozen `LATTICE(v0.0.8)`–`LATTICE(v0.0.1)` across **9 quantitative metrics** + **Paired Exact Two-Sided McNemar Significance** — with symmetric physical `cache_block_tokens` / `min_cache_prefix_tokens` wire-level KV-cache billing, ground-truth oracle resource + needle recall, forbidden-leak security/erasure enforcement, page-fault detection, Context Rot scoring, and crash enforcement.

---

## 1. Benchmark Arena Summary (`LATTICE v0.0.9` vs. `v0.0.8`–`v0.0.1` vs. 7 Baselines)

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | p95ms | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.9`** | **94.0** | **98.9%** | **0.1%** | **0.25** | **$5.9283** | **71.5%** | **11,588** | **100%** | **3.11** | **0** |
| `LATTICE v0.0.8` | 92.6 | 98.5% | 0.1% | 0.41 | $6.5340 | 73.5% | 14,556 | 98% | 2.99 | 0 |
| `LATTICE v0.0.7` | 91.0 | 98.0% | 0.6% | 0.59 | $9.1490 | 71.3% | 18,306 | 98% | 3.74 | 0 |
| `LATTICE v0.0.6` | 90.9 | 97.8% | 0.5% | 0.59 | $9.1419 | 71.5% | 18,321 | 98% | 3.71 | 0 |
| `LATTICE v0.0.5` | 90.9 | 97.8% | 0.5% | 0.60 | $9.1343 | 71.5% | 18,336 | 98% | 3.65 | 0 |
| `LATTICE v0.0.3` | 90.5 | 98.1% | 0.5% | 0.63 | $9.0188 | 71.5% | 18,239 | 97% | 3.60 | 0 |
| `LATTICE v0.0.2` | 90.0 | 96.3% | 0.6% | 0.62 | $8.8371 | 71.9% | 17,985 | 97% | 3.40 | 0 |
| `LATTICE v0.0.1` | 88.4 | 95.4% | 0.6% | 0.64 | $11.1531 | 69.4% | 19,297 | 92% | 3.21 | 0 |
| `B2:Fixed80%` | 81.6 | 96.0% | 0.5% | 1.95 | $18.9820 | 75.9% | 44,100 | 79% | 0.03 | 1 |
| `B4:PureLRU` | 81.5 | 84.8% | 9.7% | 0.56 | $26.8684 | 37.8% | 19,380 | 94% | 0.02 | 0 |
| `B6:HeadroomCrush` | 80.6 | 97.5% | 0.0% | 1.75 | $17.4369 | 78.2% | 37,715 | 94% | 0.38 | 47 |
| `B3:ObsMask(M=10)` | 76.9 | 82.3% | 1.1% | 0.79 | $42.6551 | 21.0% | 25,511 | 94% | 0.03 | 8 |
| `B5:LossyLLMSum` | 73.4 | 83.1% | 6.0% | 0.53 | $29.4042 | 64.1% | 18,934 | 47% | 10.21 | 2 |
| `B0:KeepAll` | 66.0 | 97.5% | 0.0% | 2.31 | $28.8753 | 77.2% | 62,707 | 94% | 0.04 | 105 |
| `B1:SlidingWin(10)` | 62.6 | 81.1% | 1.1% | 0.78 | $44.1650 | 14.1% | 25,054 | 26% | 0.03 | 8 |

**Paired Exact Two-Sided McNemar Significance (`just bench`):**
* **`LATTICE(v0.0.9)` vs `B6:HeadroomCrush`:** **`20W / 0L / 0T`** (**unanimous clean sweep, exact two-sided $p = 0.00000 < 0.05$**, `0` vs `47` crashes)
* **`LATTICE(v0.0.9)` vs `B3:ObsMask(M=10)`:** **`20W / 0L / 0T`** (**first-ever unanimous 20/20 clean sweep against EVERY external baseline, exact two-sided $p = 0.00000 < 0.05$**)
* **`LATTICE(v0.0.9)` vs `LATTICE(v0.0.8)`:** **`17W / 0L / 3T`** (**zero losses across all 20 workloads, exact two-sided $p = 0.00002 < 0.05$**)
* **`LATTICE(v0.0.9)` vs `LATTICE(v0.0.7)`:** **`18W / 1L / 1T`** (**exact two-sided $p = 0.00008 < 0.05$**)

---

## 2. The 20 Stress Workloads

| Workload | Model & Pricing Regime | What It Stress-Tests | `LATTICE v0.0.9` Result |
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

---

## 3. Iteration Trajectory (`v0 → v59`) & 44-Variant Controlled Ablations

See the complete `v0 → v59` root-cause iteration log and 44-variant ablation proof table in [ITERATION_REPORT.md](../ITERATION_REPORT.md).

## Reproducing Locally

```sh
just bench       # Full 20-workload x 15-strategy comparison table + exact McNemar significance
just ablate      # 44-variant layer-by-layer ablation study
just eval        # Real-trace JSONL replay evaluator (or pass --trace path.jsonl)
just stress      # W6 adversarial torture suite
just bench-json  # Machine-readable JSON metrics
```
