# Benchmarks, Ablations & Iterative Improvement (`v0 → v5`)

LATTICE is validated by a deterministic, reproducible benchmark arena (`just bench` and `just ablate`) evaluating **7 multi-turn workloads** against **6 industry baselines** across **9 quantitative metrics**—with identical wire-level KV-cache billing, ground-truth oracle recall, page-fault detection, Context Rot scoring, and crash enforcement.

---

## 1. Benchmark Arena Summary (`LATTICE v5` vs. 6 Baselines)

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | p95ms | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LATTICE v5 (Full)** | **87.4** | **96.4%** | **3.1%** | **0.95** | **$8.98** | **58.1%** | **27,184** | **100%** | 11.28 | **0** |
| `B4:PureLRU` | 78.1 | 80.2% | 25.7% | 0.52 | $13.90 | 28.5% | 19,116 | 100% | 0.07 | 0 |
| `B2:Fixed80%` | 74.8 | 96.7% | 1.4% | 2.18 | $9.46 | 64.4% | 49,554 | 63% | 0.08 | 1 |
| `B3:ObsMask(M=10)` | 71.4 | 88.8% | 1.4% | 1.33 | $24.79 | 13.9% | 41,920 | 100% | 0.07 | 8 |
| `B5:LossyLLMSum` | 63.8 | 82.5% | 15.4% | 0.70 | $20.26 | 48.5% | 25,619 | 36% | 12.03 | 2 |
| `B1:SlidingWin(10)` | 57.1 | 88.8% | 1.4% | 1.32 | $25.10 | 10.3% | 41,462 | 23% | 0.07 | 8 |
| `B0:KeepAll` | 43.0 | 97.3% | 0.0% | 3.12 | $18.42 | 67.4% | 97,257 | 100% | 0.08 | 89 |

---

## 2. The 7 Stress Workloads

| Workload | Model & Pricing Regime | What It Stress-Tests | LATTICE v5 Result |
| :--- | :--- | :--- | :--- |
| **`W1_Refactor`** | Anthropic 200K (`1.25×` write / `0.1×` read) | 91-turn multi-file refactor, edits, stale reads, test fail→pass SESE cycles, grep noise | **89.3 Goldi (#1)**, 100% Recall, 0% Fault, 85.7% KVHit |
| **`W2_LogSpill`** | OpenAI 200K (`1.0×` / `0.1×`) | 24 massive 40–180KB CI logs with buried mid-log compiler errors | **92.6 Goldi (#1)**, 100% Recall, 0% Fault, **$0.29** (32× cheaper than ObsMask) |
| **`W3_ScanAnchor`** | Anthropic 200K | 40 sequential one-hit plugin scans + 3 core spec anchors (ARC/S3-FIFO vs LRU) | **88.0 Goldi**, **98.1% Recall**, **0% Fault** (PureLRU: 74.8% / 7.8%) |
| **`W4_CyclicLoop`** | Tight 32K Uncached ($\rho = 1.0$) | 7-file cyclic working set larger than initial $L_{\text{eff}}$ (AIMD + LIRS vs LRU thrash) | **82.6% Recall**, 21.4% Fault, 0 Crashes (PureLRU: 51.2% / 83.3% faults; KeepAll: 28 crashes) |
| **`W5_PhaseShift`** | DeepSeek-V3.2 128K (64-tok disk cache) | 3 abrupt domain shifts (Rust Auth → TS UI → SQL Ops) + turn-scoped reasoning | **86.7 Goldi**, 94.1% Recall, 0% Fault, 100% Invariants |
| **`W6_Adversarial`** | Anthropic 200K → 32K switch | Empty `lsp_diagnostics` (Crush `#4780`), emoji UTF-8 boundaries, 120KB tool inputs (OpenCode `#64279`), `/model` switch (Hermes `#23767`), external formatter edits, rot loops | **86.4 Goldi (#1)**, 100% Recall, 0% Fault, 0.44 Rot, **0 Crashes** |
| **`W7_Portal`** | SGLang PORTAL 128K ($P_{\text{buy}} = 0$) | Refactor under token-level visibility masks | **95.6 Goldi (#1)**, 100% Recall, 0% Fault, **94.7% KVHit**, 0.35 Rot |

---

## 3. Iteration Trajectory (`v0 → v5`) & Controlled Ablations

| Version | Goldi | Recall% | Fault% | Rot | Cost ($) | Crash | Breakthrough |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v0` | 75.2 | 52.7% | 18.5% | 0.83 | $6.88 | 0 | Baseline prototype; exposed IngressGate false spills on source code |
| `v1` | 74.1 | 86.3% | 15.6% | 1.33 | $11.18 | 4 | Resource-Aware ARC/S3-FIFO/LIRS + median-relative IngressGate |
| `v2` | 62.2 | 77.9% | 23.6% | 0.91 | $7.98 | 26 | Added `OUT_reach` preservation & single-dict NCD; exposed `rewrite.rs` & EMA bugs |
| `v3` | 84.5 | 88.1% | 10.2% | 0.81 | $8.04 | **0** | Fixed audit ordering, unbiased EMA & zero-floor convex cost (#1 overall!) |
| `v4` | 86.5 | 93.7% | 4.2% | 0.96 | $8.63 | **0** | Fixed `UserMessage` vs. `Full ToolSpan` coverage bug (W1 & W7 hit 100% recall) |
| **`v5`** | **87.4** | **96.4%** | **3.1%** | **0.95** | **$8.98** | **0** | S3-FIFO one-hit demotion + piecewise excess-rot LazySweep (#1 by +9.3 pts!) |

See the complete ablation proof table in [ITERATION_REPORT.md](../ITERATION_REPORT.md).

## Reproducing Locally

```sh
just bench       # Full 7-workload x 7-strategy comparison table
just ablate      # 10-variant layer-by-layer ablation study
just stress      # W6 adversarial torture suite
just bench-json  # Machine-readable JSON metrics
```
