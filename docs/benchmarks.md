# Benchmarks, Ablations & Iterative Improvement (`v0 → v29`)

LATTICE is validated by a reproducible benchmark arena (`just bench`, `just ablate`, and `just eval`) evaluating **14 multi-turn, structured-data, DOX-monorepo, polyglot-semantic, epistemic-conflict, multi-phase-profile, LMCache CacheBlend, ultra-long 6-epoch tree, and adversarial workloads** against **7 industry baselines** plus frozen `LATTICE(v0.0.5)`, `LATTICE(v0.0.3)`, `LATTICE(v0.0.2)`, and `LATTICE(v0.0.1)` across **9 quantitative metrics**—with symmetric physical `cache_block_tokens` / `min_cache_prefix_tokens` wire-level KV-cache billing, ground-truth oracle resource + needle recall, forbidden-leak security/erasure enforcement, page-fault detection, Context Rot scoring, and crash enforcement.

---

## 1. Benchmark Arena Summary (`LATTICE v0.0.6` vs. `v0.0.5` / `v0.0.3` / `v0.0.2` / `v0.0.1` vs. 7 Baselines)

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.6`** | **91.2** | **97.6%** | **0.8%** | **0.57** | **$7.44** | **69.6%** | **17,930** | **100%** | **0** |
| `LATTICE v0.0.5` | 91.1 | 97.6% | 0.8% | 0.58 | $7.48 | 69.4% | 17,956 | 100% | 0 |
| `LATTICE v0.0.3` | 90.2 | 97.4% | 0.8% | 0.63 | $7.74 | 69.1% | 17,892 | 98% | 0 |
| `LATTICE v0.0.2` | 89.8 | 95.7% | 0.8% | 0.63 | $7.35 | 69.6% | 17,617 | 98% | 0 |
| `LATTICE v0.0.1` | 88.1 | 94.1% | 0.8% | 0.66 | $9.70 | 66.4% | 19,065 | 95% | 0 |
| `B4:PureLRU` | 80.3 | 81.5% | 13.4% | 0.52 | $23.33 | 32.8% | 19,815 | 98% | 0 |
| `B2:Fixed80%` | 79.6 | 95.7% | 0.7% | 2.05 | $17.33 | 71.6% | 47,322 | 76% | 1 |
| `B6:HeadroomCrush` | 78.3 | 97.8% | 0.0% | 1.70 | $16.13 | 74.6% | 38,722 | 98% | 47 |
| `B3:ObsMask(M=10)` | 75.9 | 84.1% | 1.2% | 0.92 | $39.57 | 18.4% | 31,065 | 98% | 8 |
| `B5:LossyLLMSum` | 69.9 | 80.2% | 8.2% | 0.54 | $27.81 | 57.6% | 20,941 | 43% | 2 |
| `B1:SlidingWin(10)` | 61.0 | 82.4% | 1.2% | 0.91 | $40.96 | 11.5% | 30,585 | 25% | 8 |
| `B0:KeepAll` | 57.3 | 97.8% | 0.0% | 2.57 | $27.22 | 73.4% | 73,903 | 98% | 105 |

---

## 2. The 14 Stress Workloads

| Workload | Model & Pricing Regime | What It Stress-Tests | `LATTICE v0.0.6` Result |
| :--- | :--- | :--- | :--- |
| **`W1_Refactor`** | Anthropic 200K (`1.25×` write / `0.1×` read) | 91-turn multi-file refactor, edits, stale reads, test fail→pass SESE cycles, grep noise | **92.8 Goldi (#1)**, 100% Recall, 0% Fault, **91.4% KVHit**, **$1.19** |
| **`W2_LogSpill`** | OpenAI 200K (`1.0×` / `0.1×`, 128-tok blocks) | 24 massive 40–180KB CI logs with buried mid-log compiler errors | **92.8 Goldi**, 100% Recall, 0% Fault, **$0.17** (56× cheaper than ObsMask) |
| **`W3_ScanAnchor`** | Anthropic 200K | 40 sequential one-hit plugin scans + 3 core spec anchors (ARC/S3-FIFO vs LRU) | **89.0 Goldi**, **94.7% Recall**, 3.9% Fault, **77.1% KVHit**, $1.66 (PureLRU: 74.8% / 7.8%) |
| **`W4_CyclicLoop`** | Tight 32K Uncached ($\rho = 1.0$) | 7-file cyclic working set larger than initial $L_{\text{eff}}$ (AIMD + LIRS vs LRU thrash) | **78.4 Goldi**, **90.7% Recall**, **4.8% Fault**, 0 Crashes (PureLRU: 83.3% faults; HeadroomCrush: 28 crashes) |
| **`W5_PhaseShift`** | DeepSeek-V3.2 128K (64-tok disk cache) | 3 abrupt domain shifts (Rust Auth → TS UI → SQL Ops) + turn-scoped reasoning | **89.3 Goldi (#1)**, 94.1% Recall, 0% Fault, $0.08, 100% Invariants |
| **`W6_Adversarial`** | Anthropic 200K → 32K switch | Empty `lsp_diagnostics` (Crush `#4780`), emoji UTF-8 boundaries, 120KB tool inputs (OpenCode `#64279`), `/model` switch (Hermes `#23767`), external formatter edits, rot loops | **88.3 Goldi (#1)**, 100% Recall, 0% Fault, 0.24 Rot, **$0.34**, **0 Crashes** |
| **`W7_Portal`** | SGLang PORTAL 128K ($P_{\text{buy}} = 0$) | Refactor under token-level visibility masks | **97.8 Goldi (#1)**, 100% Recall, 0% Fault, **95.0% KVHit**, 0.13 Rot, **$0.19** |
| **`W8_StructStorm`** | Anthropic 200K | 200-row JSON arrays (buried MAD outlier + CUSUM flip + error), `Cargo.lock` unified diffs, CSV tables, Drain CI logs & rotating volatile Zone-0 timestamps/UUIDs | **95.6 Goldi (#1)**, **100% Recall**, 0% Fault, 0.27 Rot, **$0.55** (2.2× cheaper than `B6:HeadroomCrush`, **87.9% KVHit**) |
| **`W9_DoxMonorepo`** | OpenAI 200K (128-tok blocks) | Multi-crate hierarchical `AGENTS.md` scope switching, non-weakening invariants, edit drift & verification | **92.5 Goldi (#1)**, **100% Recall**, **100% Invariants**, **76.0% KVHit**, **$0.40** |
| **`W10_Polyglot`** | Anthropic 200K | Python FastAPI indentation-scoped AST skeletonizer, Ruby `end` skeletonizer, char 3-gram morphology (`authenticate ↔ authenticator`), online corpus PPMI (`payment ↔ ledger_settlement`), and durable profile anchoring | **94.5 Goldi**, **100.0% Recall (+3.2% vs `v0.0.3`, +16.9% vs `v0.0.2`)**, 0% Fault, **0.28 Rot**, **$0.40**, **77.3% KVHit**, 100% Invariants |
| **`W11_TruthConflict`** | Anthropic 200K | Unverified web claim vs verified workspace conflict, 6 indirect prompt-injection waves, PII leak + atomic `ForgetSemantic` erasure, bitemporal TTL expiry & DRed TMS lesson retraction | **93.2 Goldi (#1, +7.8 vs `v0.0.3`)**, **0.21 Rot (-73%)**, **100% Invariants (0 leaks vs 78–81% on all baselines & `v0.0.3`)**, **$0.06** |
| **`W12_MultiSessionProfile`** | DeepSeek-V3.2 128K (64-tok blocks) | 3-phase >120K-token multi-domain session testing durable ARC `T2` Static Profile promotion (0 Zone-0 busts), disjoint `Extends` reads, and 2-hop Adamic-Adar structural caller recall | **89.8 Goldi (#1)**, **94.3% Recall**, **0.51 Rot**, **100% Invariants**, **0 Crashes** (KeepAll crashed; PureLRU 68.9% recall; LossyLLMSum 53.1% recall / 38% Inv) |
| **`W13_LmCacheBlend`** | LMCache CacheBlend 128K (256-tok chunks, `r=0.15`) | 5 read-only RFC docs + live `src/router.rs` mutations + volatile Zone-0 timestamps + indirect prompt-injection quarantine testing SSA/PDG-gated CacheBlend framing & chunk-aligned `LazySweep` | **94.1 Goldi (#1, +0.8 vs `v0.0.5`, +8.9 vs `B6:HeadroomCrush`)**, **100.0% Recall**, **0.39 Rot (-23.5% vs `v0.0.5`)**, **$0.0914**, **83.2% KVHit**, **100% Invariants** |
| **`W14_UltraLongTree`** | DeepSeek-V3.2 128K (64-tok blocks) | 165-turn 6-epoch ultra-long audit (144 distractor workers + 6 buried epoch specs + 2 SESE fix cycles + sharp single-epoch & dispersed 3-epoch multi-hop synthesis queries) | **88.1 Goldi (+0.1 vs `v0.0.5`)**, **99.8% Recall (KeepAll ceiling)**, **$0.6725 (-4.7% vs `v0.0.5`)**, **72.7% KVHit (+1.5pt vs `v0.0.5`)**, **9.79ms p95 (-12.7% faster than `v0.0.5`!)**, **100% Invariants** |

---

## 3. Iteration Trajectory (`v0 → v29`) & 28-Variant Controlled Ablations

See the complete `v0 → v29` root-cause iteration log and 28-variant ablation proof table in [ITERATION_REPORT.md](../ITERATION_REPORT.md).

## Reproducing Locally

```sh
just bench       # Full 14-workload x 12-strategy comparison table
just ablate      # 28-variant layer-by-layer ablation study
just eval        # Real-trace JSONL replay evaluator (or pass --trace path.jsonl)
just stress      # W6 adversarial torture suite
just bench-json  # Machine-readable JSON metrics
```
