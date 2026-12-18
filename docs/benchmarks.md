# Benchmarks, Ablations & Iterative Improvement (`v0 → v10`)

LATTICE is validated by a 100% deterministic, reproducible benchmark arena (`just bench` and `just ablate`) evaluating **9 multi-turn, structured-data, DOX-monorepo, and adversarial workloads** against **7 industry baselines** plus frozen `LATTICE(v0.0.1)` across **9 quantitative metrics**—with identical wire-level KV-cache billing, ground-truth oracle resource + needle recall, page-fault detection, Context Rot scoring, and crash enforcement.

---

## 1. Benchmark Arena Summary (`LATTICE v0.0.2` vs. `v0.0.1` vs. 7 Baselines)

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | p95ms | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.2`** | **90.9** | **97.8%** | **0.7%** | **0.57** | **$6.05** | **67.4%** | **16,927** | **100%** | 6.95 | **0** |
| `LATTICE v0.0.1` | 88.7 | 95.5% | 1.3% | 0.60 | $7.95 | 64.1% | 18,489 | 96% | 7.58 | 0 |
| `B4:PureLRU` | 79.2 | 79.8% | 20.0% | 0.50 | $19.59 | 31.2% | 20,408 | 100% | 0.04 | 0 |
| `B2:Fixed80%` | 76.5 | 95.6% | 1.1% | 2.18 | $15.49 | 67.4% | 52,279 | 68% | 0.05 | 1 |
| `B3:ObsMask(M=10)` | 73.5 | 86.5% | 1.1% | 1.15 | $34.37 | 15.7% | 38,744 | 100% | 0.04 | 8 |
| `B6:HeadroomCrush` | 72.8 | 97.9% | 0.0% | 1.82 | $15.21 | 71.0% | 44,145 | 100% | 0.39 | 47 |
| `B5:LossyLLMSum` | 65.8 | 79.4% | 12.0% | 0.61 | $25.35 | 52.1% | 24,447 | 38% | 12.02 | 2 |
| `B1:SlidingWin(10)` | 58.1 | 84.1% | 1.1% | 1.14 | $35.78 | 10.6% | 38,294 | 23% | 0.05 | 8 |
| `B0:KeepAll` | 44.5 | 97.9% | 0.0% | 2.93 | $25.38 | 70.0% | 92,465 | 100% | 0.06 | 104 |

---

## 2. The 9 Stress Workloads

| Workload | Model & Pricing Regime | What It Stress-Tests | `LATTICE v0.0.2` Result |
| :--- | :--- | :--- | :--- |
| **`W1_Refactor`** | Anthropic 200K (`1.25×` write / `0.1×` read) | 91-turn multi-file refactor, edits, stale reads, test fail→pass SESE cycles, grep noise | **92.2 Goldi (#1)**, 100% Recall, 0% Fault, **90.8% KVHit**, $1.30 |
| **`W2_LogSpill`** | OpenAI 200K (`1.0×` / `0.1×`) | 24 massive 40–180KB CI logs with buried mid-log compiler errors | **92.9 Goldi**, 100% Recall, 0% Fault, **$0.16** (58× cheaper than ObsMask) |
| **`W3_ScanAnchor`** | Anthropic 200K | 40 sequential one-hit plugin scans + 3 core spec anchors (ARC/S3-FIFO vs LRU) | **89.7 Goldi (#1)**, **95.2% Recall**, 2.0% Fault (PureLRU: 74.8% / 7.8%) |
| **`W4_CyclicLoop`** | Tight 32K Uncached ($\rho = 1.0$) | 7-file cyclic working set larger than initial $L_{\text{eff}}$ (AIMD + LIRS vs LRU thrash) | **78.4 Goldi**, **90.7% Recall**, **4.8% Fault**, 0 Crashes (PureLRU: 83.3% faults; HeadroomCrush: 28 crashes) |
| **`W5_PhaseShift`** | DeepSeek-V3.2 128K (64-tok disk cache) | 3 abrupt domain shifts (Rust Auth → TS UI → SQL Ops) + turn-scoped reasoning | **89.3 Goldi (#1)**, 94.1% Recall, 0% Fault, $0.08, 100% Invariants |
| **`W6_Adversarial`** | Anthropic 200K → 32K switch | Empty `lsp_diagnostics` (Crush `#4780`), emoji UTF-8 boundaries, 120KB tool inputs (OpenCode `#64279`), `/model` switch (Hermes `#23767`), external formatter edits, rot loops | **88.6 Goldi (#1)**, 100% Recall, 0% Fault, 0.23 Rot, **0 Crashes** |
| **`W7_Portal`** | SGLang PORTAL 128K ($P_{\text{buy}} = 0$) | Refactor under token-level visibility masks | **98.0 Goldi (#1)**, 100% Recall, 0% Fault, **95.0% KVHit**, 0.11 Rot, **$0.19** |
| **`W8_StructStorm`** | Anthropic 200K | 200-row JSON arrays (buried MAD outlier + CUSUM flip + error), `Cargo.lock` unified diffs, CSV tables, Drain CI logs & rotating volatile Zone-0 timestamps/UUIDs | **95.7 Goldi (#1)**, **100% Recall**, 0% Fault, 0.26 Rot, **$0.56** (2.1× cheaper than `B6:HeadroomCrush`!) |
| **`W9_DoxMonorepo`** | OpenAI 200K | Multi-crate hierarchical `AGENTS.md` scope switching, non-weakening invariants, edit drift & verification | **93.7 Goldi (#1)**, **100% Recall**, **100% Invariants**, **85.6% KVHit**, **$0.35** |

---

## 3. Iteration Trajectory (`v0 → v10`) & Controlled Ablations

See the complete `v0 → v10` root-cause iteration log and 15-variant ablation proof table in [ITERATION_REPORT.md](../ITERATION_REPORT.md).

## Reproducing Locally

```sh
just bench       # Full 9-workload x 9-strategy comparison table
just ablate      # 15-variant layer-by-layer ablation study
just stress      # W6 adversarial torture suite
just bench-json  # Machine-readable JSON metrics
```
