# Benchmarks, Ablations & Iterative Improvement (`v0 → v39`)

LATTICE is validated by a 100% bit-exact deterministic benchmark arena (`just bench`, `just ablate`, and `just eval`) evaluating **16 multi-turn, structured-data, DOX-monorepo, polyglot-semantic, epistemic-conflict, multi-phase-profile, LMCache CacheBlend, ultra-long 6-epoch tree, OKF zero-overlap glossary, BasinKV `B=16` scale, and adversarial workloads** against **7 industry baselines** plus frozen `LATTICE(v0.0.6)`–`LATTICE(v0.0.1)` across **9 quantitative metrics** + **Paired Exact Two-Sided McNemar Significance** — with symmetric physical `cache_block_tokens` / `min_cache_prefix_tokens` wire-level KV-cache billing, ground-truth oracle resource + needle recall, forbidden-leak security/erasure enforcement, page-fault detection, Context Rot scoring, and crash enforcement.

---

## 1. Benchmark Arena Summary (`LATTICE v0.0.7` vs. `v0.0.6`–`v0.0.1` vs. 7 Baselines)

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | p95ms | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.7`** | **91.2** | **97.9%** | **0.7%** | **0.58** | **$8.0220** | **70.1%** | **19,649** | **100%** | **7.31** | **0** |
| `LATTICE v0.0.6` | 91.1 | 97.6% | 0.7% | 0.59 | $8.0394 | 70.3% | 19,682 | 100% | 7.27 | 0 |
| `LATTICE v0.0.5` | 91.1 | 97.6% | 0.7% | 0.59 | $8.0370 | 70.4% | 19,702 | 100% | 7.22 | 0 |
| `LATTICE v0.0.3` | 90.2 | 97.4% | 0.7% | 0.64 | $8.2188 | 69.8% | 19,601 | 98% | 7.08 | 0 |
| `LATTICE v0.0.2` | 90.0 | 96.0% | 0.7% | 0.63 | $7.9512 | 70.4% | 19,272 | 98% | 6.84 | 0 |
| `LATTICE v0.0.1` | 88.5 | 94.4% | 0.7% | 0.66 | $10.2992 | 67.5% | 20,520 | 96% | 6.85 | 0 |
| `B4:PureLRU` | 81.2 | 83.2% | 11.7% | 0.50 | $24.5098 | 32.6% | 20,337 | 98% | 0.03 | 0 |
| `B2:Fixed80%` | 80.7 | 96.0% | 0.6% | 2.10 | $17.7543 | 74.1% | 49,116 | 79% | 0.04 | 1 |
| `B6:HeadroomCrush` | 79.6 | 97.9% | 0.0% | 1.80 | $16.5522 | 76.8% | 41,591 | 98% | 0.30 | 47 |
| `B3:ObsMask(M=10)` | 77.4 | 85.4% | 1.1% | 0.83 | $40.3560 | 18.1% | 29,241 | 98% | 0.03 | 8 |
| `B5:LossyLLMSum` | 71.5 | 82.0% | 7.2% | 0.50 | $28.1428 | 60.5% | 20,461 | 43% | 11.27 | 2 |
| `B1:SlidingWin(10)` | 62.1 | 83.9% | 1.1% | 0.82 | $41.7778 | 11.2% | 28,730 | 24% | 0.03 | 8 |
| `B0:KeepAll` | 61.2 | 97.9% | 0.0% | 2.55 | $27.6476 | 75.7% | 72,374 | 98% | 0.05 | 105 |

**Paired Exact Two-Sided McNemar Significance (`just bench`):**
* **`LATTICE(v0.0.7)` vs `B3:ObsMask(M=10)`:** `14W / 2L / 0T` (**exact two-sided $p = 0.00418 < 0.05$**)
* **`LATTICE(v0.0.7)` vs `B6:HeadroomCrush`:** `12W / 4L / 0T` (exact two-sided $p = 0.07681$, `0` vs `47` crashes)
* **`LATTICE(v0.0.7)` vs `LATTICE(v0.0.6)`:** **`3W / 0L / 13T` (zero losses across all 16 workloads!)**

---

## 2. The 16 Stress Workloads

| Workload | Model & Pricing Regime | What It Stress-Tests | `LATTICE v0.0.7` Result |
| :--- | :--- | :--- | :--- |
| **`W1_Refactor`** | Anthropic 200K (`1.25×` write / `0.1×` read) | 91-turn multi-file refactor, edits, stale reads, test fail→pass SESE cycles, grep noise | **92.8 Goldi (#1)**, 100% Recall, 0% Fault, **91.4% KVHit**, **$1.19** |
| **`W2_LogSpill`** | OpenAI 200K (`1.0×` / `0.1×`, 128-tok blocks) | 24 massive 40–180KB CI logs with buried mid-log compiler errors | **92.8 Goldi**, 100% Recall, 0% Fault, **$0.17** (56× cheaper than ObsMask) |
| **`W3_ScanAnchor`** | Anthropic 200K | 40 sequential one-hit plugin scans + 3 core spec anchors (ARC/S3-FIFO vs LRU) | **89.0 Goldi**, **94.7% Recall**, 3.9% Fault, **77.1% KVHit**, $1.66 (PureLRU: 74.8% / 7.8%) |
| **`W4_CyclicLoop`** | Tight 32K Uncached ($\rho = 1.0$) | 7-file cyclic working set larger than initial $L_{\text{eff}}$ (AIMD + LIRS vs LRU thrash) | **78.4 Goldi**, **90.7% Recall**, **4.8% Fault**, 0 Crashes (PureLRU: 83.3% faults; HeadroomCrush: 28 crashes) |
| **`W5_PhaseShift`** | DeepSeek-V3.2 128K (64-tok disk cache) | 3 abrupt domain shifts (Rust Auth → TS UI → SQL Ops) + turn-scoped reasoning | **89.3 Goldi (#1)**, 94.1% Recall, 0% Fault, $0.08, 100% Invariants |
| **`W6_Adversarial`** | Anthropic 200K → 32K switch | Empty `lsp_diagnostics` (Crush `#4780`), emoji UTF-8 boundaries, 120KB tool inputs (OpenCode `#64279`), `/model` switch (Hermes `#23767`), external formatter edits, rot loops | **88.3 Goldi (#1)**, 100% Recall, 0% Fault, 0.24 Rot, **$0.34**, **0 Crashes** |
| **`W7_Portal`** | SGLang PORTAL 128K ($P_{\text{buy}} = 0$) | Refactor under token-level visibility masks | **97.9 Goldi (#1)**, 100% Recall, 0% Fault, **95.0% KVHit**, 0.12 Rot, **$0.19**, PeakTok 16,697 |
| **`W8_StructStorm`** | Anthropic 200K | 200-row JSON arrays (buried MAD outlier + CUSUM flip + error), `Cargo.lock` unified diffs, CSV tables, Drain CI logs & rotating volatile Zone-0 timestamps/UUIDs | **95.6 Goldi (#1)**, **100% Recall**, 0% Fault, 0.27 Rot, **$0.55** (2.2× cheaper than `B6:HeadroomCrush`, **87.9% KVHit**) |
| **`W9_DoxMonorepo`** | OpenAI 200K (128-tok blocks) | Multi-crate hierarchical `AGENTS.md` scope switching, non-weakening invariants, edit drift & verification | **92.5 Goldi (#1)**, **100% Recall**, **100% Invariants**, **76.0% KVHit**, **$0.40** |
| **`W10_Polyglot`** | Anthropic 200K | Python FastAPI indentation-scoped AST skeletonizer, Ruby `end` skeletonizer, char 3-gram morphology (`authenticate ↔ authenticator`), online corpus PPMI (`payment ↔ ledger_settlement`), durable profile anchoring & incumbent hysteresis | **94.4 Goldi**, **100.0% Recall**, 0% Fault, **0.29 Rot**, **$0.3749 (-3.4% vs `v0.0.6`)**, **78.0% KVHit**, 100% Invariants |
| **`W11_TruthConflict`** | Anthropic 200K | Unverified web claim vs verified workspace conflict, 6 indirect prompt-injection waves, PII leak + atomic `ForgetSemantic` erasure, bitemporal TTL expiry & DRed TMS lesson retraction | **93.2 Goldi (#1, +7.8 vs `v0.0.3`)**, **0.21 Rot (-73%)**, **100% Invariants (0 leaks vs 78–81% on all baselines & `v0.0.3`)**, **$0.06** |
| **`W12_MultiSessionProfile`** | DeepSeek-V3.2 128K (64-tok blocks) | 3-phase >120K-token multi-domain session testing durable ARC `T2` Static Profile promotion (0 Zone-0 busts), disjoint `Extends` reads, and 2-hop Adamic-Adar structural caller recall | **89.8 Goldi (#1)**, **94.3% Recall**, **0.51 Rot**, **100% Invariants**, **0 Crashes** (KeepAll crashed; PureLRU 68.9% recall; LossyLLMSum 53.1% recall / 38% Inv) |
| **`W13_LmCacheBlend`** | LMCache CacheBlend 128K (256-tok chunks, `r=0.15`) | 5 read-only RFC docs + live `src/router.rs` mutations + volatile Zone-0 timestamps + indirect prompt-injection quarantine testing SSA/PDG-gated CacheBlend framing & chunk-aligned `LazySweep` | **94.5 Goldi (#1, +0.2 vs `v0.0.6`, +1.1 vs `v0.0.5`, +9.3 vs `B6:HeadroomCrush`)**, **100.0% Recall**, **0.34 Rot**, **$0.0880**, **83.9% KVHit**, **100% Invariants** |
| **`W14_UltraLongTree`** | DeepSeek-V3.2 128K (64-tok blocks) | 165-turn 6-epoch ultra-long audit testing TurboVec `b4`/`b2` bit-plane quantization, Stage-1 zero-FN `[u64; 4]` filtering, Hoeffding spherical-cap floor & entropy beam | **88.2 Goldi**, **99.8% Recall (KeepAll ceiling)**, **$0.6615 (cheaper than `v0.0.6` `$0.6703` & `-TurboVecB4B2` `$0.6709`)**, **73.3% KVHit (+0.6pt vs `v0.0.6`)**, **10.04ms p95**, **100% Invariants** |
| **`W15_OkfGlossary`** | DeepSeek-V3.2 128K (64-tok blocks) | Zero-overlap NoLiMa acronym queries (`k8s`, `wal`, `oidc`, `slo`) + OKF v0.3 unreviewed agent edit (`verified.at < generated.at`) & `review_after` staleness badges | **91.4 Goldi (#1, +1.1 vs `v0.0.6`)**, **100.0% Recall (+5.1pt vs `v0.0.6` `94.9%`, +2.6pt vs `KeepAll` `97.4%`!)**, **0.59 Rot**, **100% Invariants** |
| **`W16_BasinScale`** | BasinKVLocal 256K (`B=16` local serving) | 5-epoch `B4 → B2` cold compaction + disjoint `LineSpan` `Extends` split-file continuations testing zero-parameter `f64::next_down` boundary co-fetch & non-T2 scan hygiene | **91.0 Goldi (#1 vs `v0.0.6` `90.9`, `v0.0.5` `90.9`, `KeepAll` `88.2`)**, **100.0% Recall**, **$0.5155 (cheaper than `v0.0.6` `$0.5237` & `-TurboVecB4B2` `$0.5231`)**, **76.3% KVHit**, **100% Invariants** |

---

## 3. Iteration Trajectory (`v0 → v39`) & 33-Variant Controlled Ablations

See the complete `v0 → v39` root-cause iteration log and 33-variant ablation proof table in [ITERATION_REPORT.md](../ITERATION_REPORT.md).

## Reproducing Locally

```sh
just bench       # Full 16-workload x 13-strategy comparison table + exact McNemar significance
just ablate      # 33-variant layer-by-layer ablation study
just eval        # Real-trace JSONL replay evaluator (or pass --trace path.jsonl)
just stress      # W6 adversarial torture suite
just bench-json  # Machine-readable JSON metrics
```
