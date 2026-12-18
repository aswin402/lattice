# Benchmarks, Ablations & Iterative Improvement (`v0 → v47b`)

LATTICE is validated by a 100% bit-exact deterministic benchmark arena (`just bench`, `just ablate`, and `just eval`) evaluating **16 multi-turn, structured-data, DOX-monorepo, polyglot-semantic, epistemic-conflict, multi-phase-profile, LMCache CacheBlend, ultra-long 6-epoch tree, OKF zero-overlap glossary, BasinKV `B=16` scale, and adversarial workloads** against **7 industry baselines** plus frozen `LATTICE(v0.0.7)`–`LATTICE(v0.0.1)` across **9 quantitative metrics** + **Paired Exact Two-Sided McNemar Significance** — with symmetric physical `cache_block_tokens` / `min_cache_prefix_tokens` wire-level KV-cache billing, ground-truth oracle resource + needle recall, forbidden-leak security/erasure enforcement, page-fault detection, Context Rot scoring, and crash enforcement.

---

## 1. Benchmark Arena Summary (`LATTICE v0.0.8` vs. `v0.0.7`–`v0.0.1` vs. 7 Baselines)

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | p95ms | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.8`** | **93.2** | **98.6%** | **0.1%** | **0.37** | **$5.7251** | **72.3%** | **14,990** | **100%** | **3.50** | **0** |
| `LATTICE v0.0.7` | 91.2 | 97.9% | 0.7% | 0.58 | $8.0224 | 70.1% | 19,650 | 100% | 4.84 | 0 |
| `LATTICE v0.0.6` | 91.1 | 97.6% | 0.6% | 0.59 | $8.0285 | 70.3% | 19,672 | 100% | 4.69 | 0 |
| `LATTICE v0.0.5` | 91.1 | 97.6% | 0.6% | 0.59 | $8.0261 | 70.4% | 19,693 | 100% | 4.91 | 0 |
| `LATTICE v0.0.3` | 90.3 | 97.4% | 0.6% | 0.64 | $8.2080 | 69.8% | 19,592 | 98% | 4.61 | 0 |
| `LATTICE v0.0.2` | 90.0 | 96.1% | 0.7% | 0.63 | $7.9544 | 70.4% | 19,277 | 98% | 4.39 | 0 |
| `LATTICE v0.0.1` | 88.5 | 94.4% | 0.7% | 0.66 | $10.2955 | 67.5% | 20,527 | 96% | 4.38 | 0 |
| `B4:PureLRU` | 81.2 | 83.2% | 11.7% | 0.50 | $24.5098 | 32.6% | 20,337 | 98% | 0.04 | 0 |
| `B2:Fixed80%` | 80.7 | 96.0% | 0.6% | 2.10 | $17.7543 | 74.1% | 49,116 | 79% | 0.04 | 1 |
| `B6:HeadroomCrush` | 79.6 | 97.9% | 0.0% | 1.80 | $16.5522 | 76.8% | 41,591 | 98% | 0.35 | 47 |
| `B3:ObsMask(M=10)` | 77.4 | 85.4% | 1.1% | 0.83 | $40.3560 | 18.1% | 29,241 | 98% | 0.04 | 8 |
| `B5:LossyLLMSum` | 71.5 | 82.0% | 7.2% | 0.50 | $28.1428 | 60.5% | 20,461 | 43% | 11.27 | 2 |
| `B1:SlidingWin(10)` | 62.1 | 83.9% | 1.1% | 0.82 | $41.7778 | 11.2% | 28,730 | 24% | 0.04 | 8 |
| `B0:KeepAll` | 61.2 | 97.9% | 0.0% | 2.55 | $27.6476 | 75.7% | 72,374 | 98% | 0.06 | 105 |

*(Note: `v0.0.1`–`v0.0.7` p95ms also benefited from shared `v0.0.8` adapter/benchmark infrastructure; compared to the original `v0.0.7` release binary `7.31ms`, `LATTICE v0.0.8` `3.50ms` is **`2.09×` faster** overall and **`1.38×` faster** than frozen `v0.0.7` `4.84ms` in the same binary.)*

**Paired Exact Two-Sided McNemar Significance (`just bench`):**
* **`LATTICE(v0.0.8)` vs `B6:HeadroomCrush`:** **`16W / 0L / 0T`** (**unanimous clean sweep, exact two-sided $p = 0.00003 < 0.05$**, `0` vs `47` crashes)
* **`LATTICE(v0.0.8)` vs `LATTICE(v0.0.7)`:** **`15W / 0L / 1T`** (**zero losses across all 16 workloads, exact two-sided $p = 0.00006 < 0.05$**; sole tie `W11_TruthConflict = 93.2`)
* **`LATTICE(v0.0.8)` vs `LATTICE(v0.0.6)`:** **`15W / 0L / 1T`** (**zero losses, exact two-sided $p = 0.00006 < 0.05$**)
* **`LATTICE(v0.0.8)` vs `B3:ObsMask(M=10)`:** **`15W / 1L / 0T`** (**exact two-sided $p = 0.00052 < 0.05$**)

---

## 2. The 16 Stress Workloads

| Workload | Model & Pricing Regime | What It Stress-Tests | `LATTICE v0.0.8` Result |
| :--- | :--- | :--- | :--- |
| **`W1_Refactor`** | Anthropic 200K (`1.25×` write / `0.1×` read) | 91-turn multi-file refactor, edits, stale reads, test fail→pass SESE cycles, grep noise | **94.5 Goldi (#1, +1.7 vs `v0.0.7`)**, 100% Recall, 0% Fault, 0.43 Rot, **89.5% KVHit**, **$0.9275 (-21.8%)** |
| **`W2_LogSpill`** | OpenAI 200K (`1.0×` / `0.1×`, 128-tok blocks) | 24 massive 40–180KB CI logs with buried mid-log compiler errors | **98.4 Goldi (#1, beating `B6:HeadroomCrush` 97.9!)**, 100% Recall, 0% Fault, **0.02 Rot**, **$0.0962 (-42.4%)**, **86.0% KVHit**, **5.92ms p95 (`3.0×` faster)** |
| **`W3_ScanAnchor`** | Anthropic 200K | 40 sequential one-hit plugin scans + 3 core spec anchors (Causal ARC/S3-FIFO vs LRU) | **94.5 Goldi (#1, +5.5 vs `v0.0.7`)**, **98.1% Recall**, **0.0% Fault**, **0.28 Rot**, **83.7% KVHit**, **$0.8455 (-49.0%)** |
| **`W4_CyclicLoop`** | Tight 32K Uncached ($\rho = 1.0$) | 7-file cyclic working set larger than initial $L_{\text{eff}}$ (Verified Denning Working-Set Shield + Pre-Paging vs LRU thrash) | **80.2 Goldi (#1, beating `ObsMask` 80.0!)**, **91.9% Recall**, **2.4% Fault (1 single cold-start discovery fault!)**, 0.87 Rot, **$1.3112**, **0 Crashes** (PureLRU: 83.3% faults; HeadroomCrush: 28 crashes) |
| **`W5_PhaseShift`** | DeepSeek-V3.2 128K (64-tok disk cache) | 3 abrupt domain shifts (Rust Auth → TS UI → SQL Ops) + turn-scoped reasoning | **89.5 Goldi (#1)**, 94.1% Recall, 0% Fault, 0.73 Rot, **75.4% KVHit**, **$0.0808**, 100% Invariants |
| **`W6_Adversarial`** | Anthropic 200K → 32K switch | Empty `lsp_diagnostics` (Crush `#4780`), emoji UTF-8 boundaries, 120KB tool inputs (OpenCode `#64279`), `/model` switch (Hermes `#23767`), external formatter edits, rot loops | **89.1 Goldi (#1, +0.8 vs `v0.0.7`)**, 100% Recall, 0% Fault, **0.16 Rot**, **$0.2854 (-16.8%)**, **0 Crashes** |
| **`W7_Portal`** | SGLang PORTAL 128K ($P_{\text{buy}} = 0$) | Refactor under token-level visibility masks | **98.7 Goldi (#1, +0.8 vs `v0.0.7`)**, 100% Recall, 0% Fault, **95.2% KVHit**, **0.05 Rot**, **$0.1777**, PeakTok 12,210 |
| **`W8_StructStorm`** | Anthropic 200K | 200-row JSON arrays (buried MAD outlier + CUSUM flip + error), `Cargo.lock` unified diffs, CSV tables, Drain CI logs & rotating volatile Zone-0 timestamps/UUIDs | **96.2 Goldi (#1, +0.6 vs `v0.0.7`)**, **100% Recall**, 0% Fault, **0.21 Rot**, **$0.5071** (2.37× cheaper than `B6:HeadroomCrush`), **87.4% KVHit** |
| **`W9_DoxMonorepo`** | OpenAI 200K (128-tok blocks) | Multi-crate hierarchical `AGENTS.md` scope switching, non-weakening invariants, edit drift & verification | **94.4 Goldi (#1, +1.9 vs `v0.0.7`)**, **100% Recall**, **100% Invariants**, **0.23 Rot**, **$0.3165 (-21.6%)** |
| **`W10_Polyglot`** | Anthropic 200K | Python FastAPI indentation-scoped AST skeletonizer, Ruby `end` skeletonizer, char 3-gram morphology (`authenticate ↔ authenticator`), online corpus PPMI (`payment ↔ ledger_settlement`), durable profile anchoring & incumbent hysteresis | **95.7 Goldi (#1, beating `B6:HeadroomCrush` 94.9!)**, **100.0% Recall**, 0% Fault, **0.09 Rot**, **$0.3478 (-7.2% vs `v0.0.7`)**, 100% Invariants |
| **`W11_TruthConflict`** | Anthropic 200K | Unverified web claim vs verified workspace conflict, 6 indirect prompt-injection waves, PII leak + atomic `ForgetSemantic` erasure, bitemporal TTL expiry & DRed TMS lesson retraction | **93.2 Goldi (#1, +7.8 vs `v0.0.3`)**, **0.21 Rot (-73%)**, **100% Invariants (0 leaks vs 78–81% on all baselines & `v0.0.3`)**, **$0.0648** |
| **`W12_MultiSessionProfile`** | DeepSeek-V3.2 128K (64-tok blocks) | 3-phase >120K-token multi-domain session testing durable ARC `T2` Static Profile promotion (0 Zone-0 busts), canonical target-stem anchoring, disjoint `Extends` reads, and 2-hop Adamic-Adar structural caller recall | **93.0 Goldi (#1, +3.2 vs `v0.0.7`)**, **100.0% Recall (+5.7pt)**, **0.0% Fault**, **0.47 Rot**, **$0.0693 (-37.6%)**, **77.4% KVHit (+7.8pt)**, **100% Invariants**, **0 Crashes** |
| **`W13_LmCacheBlend`** | LMCache CacheBlend 128K (256-tok chunks, `r=0.15`) | 5 read-only RFC docs + live `src/router.rs` mutations + volatile Zone-0 timestamps + indirect prompt-injection quarantine testing SSA/PDG-gated CacheBlend framing, exact $r$-costing & $(1-r)$ `LazySweep` clash floor | **94.6 Goldi (#1, +0.1 vs `v0.0.7`, +9.4 vs `B6:HeadroomCrush`)**, **100.0% Recall**, **0.34 Rot**, **$0.0865**, **84.3% KVHit (+0.4pt)**, **1.57ms p95**, **100% Invariants** |
| **`W14_UltraLongTree`** | DeepSeek-V3.2 128K (64-tok blocks) | 165-turn 6-epoch ultra-long audit testing TurboVec `b4`/`b2` bit-plane quantization, hardware `AND+POPCNT` dots, Stage-1 zero-FN `[u64; 4]` filtering, Hoeffding spherical-cap floor & entropy beam | **91.2 Goldi (+3.0 vs `v0.0.7`)**, **100.0% Recall (exceeding `KeepAll` 99.8%!)**, **1.02 Rot**, **$0.2850 (-56.9% vs `v0.0.7` `$0.6615`!)**, **87.6% KVHit (+14.3pt!)**, **5.57ms p95**, **100% Invariants** |
| **`W15_OkfGlossary`** | DeepSeek-V3.2 128K (64-tok blocks) | Zero-overlap NoLiMa acronym queries (`k8s`, `wal`, `oidc`, `slo`) + OKF v0.3 unreviewed agent edit (`verified.at < generated.at`) & `review_after` staleness badges | **94.0 Goldi (#1, +2.6 vs `v0.0.7`)**, **100.0% Recall (+2.6pt vs `KeepAll` `97.4%`!)**, **0.29 Rot (-51%)**, **$0.0632 (-41.0%)**, **74.2% KVHit (+4.6pt)**, **100% Invariants** |
| **`W16_BasinScale`** | BasinKVLocal 256K (`B=16` local serving) | 5-epoch `B4 → B2` cold compaction + disjoint `LineSpan` `Extends` split-file continuations testing zero-parameter `f64::next_down` boundary co-fetch & causal ARC hygiene | **93.7 Goldi (#1, +2.7 vs `v0.0.7`, +5.5 vs `KeepAll`)**, **100.0% Recall**, **0.46 Rot (-42.5%)**, **$0.2605 (-49.5% vs `v0.0.7` `$0.5155`!)**, **83.7% KVHit (+7.4pt)**, **100% Invariants** |

---

## 3. Iteration Trajectory (`v0 → v47b`) & 39-Variant Controlled Ablations

See the complete `v0 → v47b` root-cause iteration log and 39-variant ablation proof table in [ITERATION_REPORT.md](../ITERATION_REPORT.md).

## Reproducing Locally

```sh
just bench       # Full 16-workload x 14-strategy comparison table + exact McNemar significance
just ablate      # 39-variant layer-by-layer ablation study
just eval        # Real-trace JSONL replay evaluator (or pass --trace path.jsonl)
just stress      # W6 adversarial torture suite
just bench-json  # Machine-readable JSON metrics
```
