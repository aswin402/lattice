# Benchmarks, Ablations & Iterative Improvement (`v0 → v22`)

LATTICE is validated by a 100% deterministic, reproducible benchmark arena (`just bench`, `just ablate`, and `just eval`) evaluating **12 multi-turn, structured-data, DOX-monorepo, polyglot-semantic, epistemic-conflict, multi-phase-profile, and adversarial workloads** against **7 industry baselines** plus frozen `LATTICE(v0.0.3)`, `LATTICE(v0.0.2)`, and `LATTICE(v0.0.1)` across **9 quantitative metrics**—with identical wire-level KV-cache billing, ground-truth oracle resource + needle recall, forbidden-leak security/erasure enforcement, page-fault detection, Context Rot scoring, and crash enforcement.

---

## 1. Benchmark Arena Summary (`LATTICE v0.0.5` vs. `v0.0.3` vs. `v0.0.2` vs. `v0.0.1` vs. 7 Baselines)

| Strategy | Goldi ↑ | Recall% ↑ | Fault% ↓ | Rot ↓ | Total Cost ($) ↓ | KVHit% ↑ | MeanTok ↓ | Inv% ↑ | p95ms | Crash ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LATTICE v0.0.5`** | **91.3** | **97.3%** | **0.8%** | **0.52** | **$6.71** | **70.0%** | **16,844** | **100%** | **6.69** | **0** |
| `LATTICE v0.0.3` | 90.6 | 97.0% | 0.8% | 0.56 | $6.96 | 69.6% | 16,755 | 98% | 6.51 | 0 |
| `LATTICE v0.0.2` | 90.2 | 95.3% | 0.8% | 0.55 | $6.60 | 70.1% | 16,504 | 98% | 6.63 | 0 |
| `LATTICE v0.0.1` | 88.3 | 93.4% | 0.8% | 0.60 | $8.83 | 67.6% | 18,198 | 95% | 6.45 | 0 |
| `B4:PureLRU` | 79.8 | 79.2% | 15.6% | 0.49 | $21.87 | 35.7% | 19,762 | 98% | 0.03 | 0 |
| `B2:Fixed80%` | 78.8 | 95.4% | 0.8% | 2.03 | $16.61 | 71.6% | 48,226 | 73% | 0.04 | 1 |
| `B6:HeadroomCrush` | 77.1 | 97.9% | 0.0% | 1.66 | $15.66 | 75.0% | 39,537 | 98% | 0.36 | 47 |
| `B3:ObsMask(M=10)` | 74.4 | 82.2% | 1.4% | 1.00 | $38.40 | 19.1% | 34,024 | 98% | 0.04 | 8 |
| `B5:LossyLLMSum` | 68.2 | 77.7% | 9.6% | 0.56 | $27.23 | 56.8% | 22,063 | 43% | 11.02 | 2 |
| `B1:SlidingWin(10)` | 59.8 | 80.2% | 1.4% | 0.98 | $39.94 | 13.7% | 33,627 | 27% | 0.04 | 8 |
| `B0:KeepAll` | 52.7 | 97.9% | 0.0% | 2.62 | $26.50 | 73.7% | 78,994 | 98% | 0.05 | 105 |

---

## 2. The 12 Stress Workloads

| Workload | Model & Pricing Regime | What It Stress-Tests | `LATTICE v0.0.5` Result |
| :--- | :--- | :--- | :--- |
| **`W1_Refactor`** | Anthropic 200K (`1.25×` write / `0.1×` read) | 91-turn multi-file refactor, edits, stale reads, test fail→pass SESE cycles, grep noise | **92.1 Goldi (#1)**, 100% Recall, 0% Fault, **90.8% KVHit**, $1.31 |
| **`W2_LogSpill`** | OpenAI 200K (`1.0×` / `0.1×`) | 24 massive 40–180KB CI logs with buried mid-log compiler errors | **92.9 Goldi**, 100% Recall, 0% Fault, **$0.16** (58× cheaper than ObsMask) |
| **`W3_ScanAnchor`** | Anthropic 200K | 40 sequential one-hit plugin scans + 3 core spec anchors (ARC/S3-FIFO vs LRU) | **89.4 Goldi (#1)**, **94.7% Recall**, 2.0% Fault, **77.5% KVHit**, $1.63 (PureLRU: 74.8% / 7.8%) |
| **`W4_CyclicLoop`** | Tight 32K Uncached ($\rho = 1.0$) | 7-file cyclic working set larger than initial $L_{\text{eff}}$ (AIMD + LIRS vs LRU thrash) | **78.4 Goldi**, **90.7% Recall**, **4.8% Fault**, 0 Crashes (PureLRU: 83.3% faults; HeadroomCrush: 28 crashes) |
| **`W5_PhaseShift`** | DeepSeek-V3.2 128K (64-tok disk cache) | 3 abrupt domain shifts (Rust Auth → TS UI → SQL Ops) + turn-scoped reasoning | **89.3 Goldi (#1)**, 94.1% Recall, 0% Fault, $0.08, 100% Invariants |
| **`W6_Adversarial`** | Anthropic 200K → 32K switch | Empty `lsp_diagnostics` (Crush `#4780`), emoji UTF-8 boundaries, 120KB tool inputs (OpenCode `#64279`), `/model` switch (Hermes `#23767`), external formatter edits, rot loops | **88.6 Goldi (#1)**, 100% Recall, 0% Fault, 0.23 Rot, **$0.34**, **0 Crashes** |
| **`W7_Portal`** | SGLang PORTAL 128K ($P_{\text{buy}} = 0$) | Refactor under token-level visibility masks | **97.7 Goldi (#1)**, 100% Recall, 0% Fault, **95.0% KVHit**, 0.13 Rot, **$0.18** |
| **`W8_StructStorm`** | Anthropic 200K | 200-row JSON arrays (buried MAD outlier + CUSUM flip + error), `Cargo.lock` unified diffs, CSV tables, Drain CI logs & rotating volatile Zone-0 timestamps/UUIDs | **95.7 Goldi (#1)**, **100% Recall**, 0% Fault, 0.26 Rot, **$0.55** (2.2× cheaper than `B6:HeadroomCrush`, **88.1% KVHit**) |
| **`W9_DoxMonorepo`** | OpenAI 200K | Multi-crate hierarchical `AGENTS.md` scope switching, non-weakening invariants, edit drift & verification | **93.7 Goldi (#1)**, **100% Recall**, **100% Invariants**, **85.3% KVHit**, **$0.36** |
| **`W10_Polyglot`** | Anthropic 200K | Python FastAPI indentation-scoped AST skeletonizer, Ruby `end` skeletonizer, char 3-gram morphology (`authenticate ↔ authenticator`), online corpus PPMI (`payment ↔ ledger_settlement`), and durable profile anchoring | **95.0 Goldi**, **100.0% Recall (+3.2% vs `v0.0.3`, +16.9% vs `v0.0.2`)**, 0% Fault, **0.28 Rot**, **$0.39** (-27% vs `v0.0.3`), **82.6% KVHit**, 100% Invariants |
| **`W11_TruthConflict`** | Anthropic 200K | Unverified web claim vs verified workspace conflict, 6 indirect prompt-injection waves, PII leak + atomic `ForgetSemantic` erasure, bitemporal TTL expiry & DRed TMS lesson retraction | **93.5 Goldi (#1, +7.9 vs `v0.0.3`)**, **0.21 Rot (-73%)**, **100% Invariants (0 leaks vs 78–81% on all baselines & `v0.0.3`)**, **$0.06** |
| **`W12_MultiSessionProfile`** | DeepSeek-V3.2 128K | 3-phase >120K-token multi-domain session testing durable ARC `T2` Static Profile promotion (0 Zone-0 busts), disjoint `Extends` reads, and 2-hop Adamic-Adar structural caller recall | **89.6 Goldi (#1)**, **94.3% Recall**, **0.56 Rot**, **100% Invariants**, **0 Crashes** (KeepAll crashed; PureLRU 68.9% recall; LossyLLMSum 53.1% recall / 38% Inv) |

---

## 3. Iteration Trajectory (`v0 → v22`) & 22-Variant Controlled Ablations

See the complete `v0 → v22` root-cause iteration log and 22-variant ablation proof table in [ITERATION_REPORT.md](../ITERATION_REPORT.md).

## Reproducing Locally

```sh
just bench       # Full 12-workload x 11-strategy comparison table
just ablate      # 22-variant layer-by-layer ablation study
just eval        # Real-trace JSONL replay evaluator (or pass --trace path.jsonl)
just stress      # W6 adversarial torture suite
just bench-json  # Machine-readable JSON metrics
```
