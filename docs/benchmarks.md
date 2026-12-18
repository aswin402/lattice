# Benchmarks, Ablations & Iterative Improvement (`v0 → v16`)

LATTICE is validated by a 100% deterministic, reproducible benchmark arena (`just bench`, `just ablate`, and `just eval`) evaluating **10 multi-turn, structured-data, DOX-monorepo, polyglot-semantic, and adversarial workloads** against **7 industry baselines** plus frozen `LATTICE(v0.0.2)` and `LATTICE(v0.0.1)` across **9 quantitative metrics**—with identical wire-level KV-cache billing, ground-truth oracle resource + needle recall, page-fault detection, Context Rot scoring, and crash enforcement.

---

## 1. Benchmark Arena Summary (`LATTICE v0.0.3` vs. `v0.0.2` vs. `v0.0.1` vs. 7 Baselines)

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | p95ms | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.3`** | **91.1** | **97.6%** | **0.7%** | **0.54** | **$6.78** | **68.1%** | **17,511** | **100%** | 6.70 | **0** |
| `LATTICE v0.0.2` | 90.7 | 96.1% | 1.1% | 0.53 | $6.44 | 68.7% | 17,158 | 100% | 6.44 | 0 |
| `LATTICE v0.0.1` | 88.5 | 93.7% | 1.1% | 0.58 | $8.57 | 65.5% | 19,292 | 96% | 6.49 | 0 |
| `B4:PureLRU` | 79.6 | 79.2% | 18.0% | 0.48 | $21.37 | 32.2% | 20,696 | 100% | 0.04 | 0 |
| `B2:Fixed80%` | 77.8 | 96.1% | 1.0% | 2.13 | $16.30 | 69.1% | 51,981 | 71% | 0.05 | 1 |
| `B6:HeadroomCrush` | 75.1 | 98.1% | 0.0% | 1.66 | $15.51 | 72.4% | 41,699 | 100% | 0.40 | 47 |
| `B3:ObsMask(M=10)` | 74.1 | 85.3% | 1.0% | 1.09 | $37.39 | 16.3% | 37,751 | 100% | 0.04 | 8 |
| `B5:LossyLLMSum` | 66.8 | 78.9% | 10.8% | 0.57 | $26.74 | 53.5% | 23,927 | 39% | 12.02 | 2 |
| `B1:SlidingWin(10)` | 58.8 | 83.1% | 1.0% | 1.07 | $38.88 | 11.4% | 37,328 | 24% | 0.04 | 8 |
| `B0:KeepAll` | 49.0 | 98.1% | 0.0% | 2.80 | $26.19 | 71.4% | 88,149 | 100% | 0.06 | 104 |

---

## 2. The 10 Stress Workloads

| Workload | Model & Pricing Regime | What It Stress-Tests | `LATTICE v0.0.3` Result |
| :--- | :--- | :--- | :--- |
| **`W1_Refactor`** | Anthropic 200K (`1.25×` write / `0.1×` read) | 91-turn multi-file refactor, edits, stale reads, test fail→pass SESE cycles, grep noise | **92.1 Goldi (#1)**, 100% Recall, 0% Fault, **90.8% KVHit**, $1.31 |
| **`W2_LogSpill`** | OpenAI 200K (`1.0×` / `0.1×`) | 24 massive 40–180KB CI logs with buried mid-log compiler errors | **92.9 Goldi**, 100% Recall, 0% Fault, **$0.16** (58× cheaper than ObsMask) |
| **`W3_ScanAnchor`** | Anthropic 200K | 40 sequential one-hit plugin scans + 3 core spec anchors (ARC/S3-FIFO vs LRU) | **89.6 Goldi (#1)**, **95.2% Recall**, 2.0% Fault (PureLRU: 74.8% / 7.8%) |
| **`W4_CyclicLoop`** | Tight 32K Uncached ($\rho = 1.0$) | 7-file cyclic working set larger than initial $L_{\text{eff}}$ (AIMD + LIRS vs LRU thrash) | **78.4 Goldi**, **90.7% Recall**, **4.8% Fault**, 0 Crashes (PureLRU: 83.3% faults; HeadroomCrush: 28 crashes) |
| **`W5_PhaseShift`** | DeepSeek-V3.2 128K (64-tok disk cache) | 3 abrupt domain shifts (Rust Auth → TS UI → SQL Ops) + turn-scoped reasoning | **89.3 Goldi (#1)**, 94.1% Recall, 0% Fault, $0.08, 100% Invariants |
| **`W6_Adversarial`** | Anthropic 200K → 32K switch | Empty `lsp_diagnostics` (Crush `#4780`), emoji UTF-8 boundaries, 120KB tool inputs (OpenCode `#64279`), `/model` switch (Hermes `#23767`), external formatter edits, rot loops | **88.6 Goldi (#1)**, 100% Recall, 0% Fault, 0.23 Rot, **0 Crashes** |
| **`W7_Portal`** | SGLang PORTAL 128K ($P_{\text{buy}} = 0$) | Refactor under token-level visibility masks | **97.8 Goldi (#1)**, 100% Recall, 0% Fault, **95.0% KVHit**, 0.13 Rot, **$0.18** |
| **`W8_StructStorm`** | Anthropic 200K | 200-row JSON arrays (buried MAD outlier + CUSUM flip + error), `Cargo.lock` unified diffs, CSV tables, Drain CI logs & rotating volatile Zone-0 timestamps/UUIDs | **95.7 Goldi (#1)**, **100% Recall**, 0% Fault, 0.26 Rot, **$0.56** (2.1× cheaper than `B6:HeadroomCrush`) |
| **`W9_DoxMonorepo`** | OpenAI 200K | Multi-crate hierarchical `AGENTS.md` scope switching, non-weakening invariants, edit drift & verification | **93.7 Goldi (#1)**, **100% Recall**, **100% Invariants**, **85.5% KVHit**, **$0.36** |
| **`W10_Polyglot`** | Anthropic 200K | Python FastAPI indentation-scoped AST skeletonizer, Ruby `end` skeletonizer, char 3-gram morphology (`authenticate ↔ authenticator`), and online corpus PPMI domain bridging (`payment ↔ ledger_settlement`) under context pressure | **93.6 Goldi**, **96.8% Recall (+13.7% vs `v0.0.2`, +19.4% vs `v0.0.1`)**, 0% Fault, **0.27 Rot**, 100% Invariants |

---

## 3. Iteration Trajectory (`v0 → v16`) & 17-Variant Controlled Ablations

See the complete `v0 → v16` root-cause iteration log and 17-variant ablation proof table in [ITERATION_REPORT.md](../ITERATION_REPORT.md).

## Reproducing Locally

```sh
just bench       # Full 10-workload x 10-strategy comparison table
just ablate      # 17-variant layer-by-layer ablation study
just eval        # Real-trace JSONL replay evaluator (or pass --trace path.jsonl)
just stress      # W6 adversarial torture suite
just bench-json  # Machine-readable JSON metrics
```
