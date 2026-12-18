# Mathematical & Algorithmic Foundations

This document summarizes the exact mathematical formulations implemented in `lattice/src/`. For full derivations and all 53 primary citations, see [research/06_math_algorithms_universal_theory.md](../research/06_math_algorithms_universal_theory.md).

---

## 1. Endogenous Goldilocks Variational Objective (`optimizer.rs`)

At every turn $t$, LATTICE selects the active live subset $S_t^* = S_{\text{pin}}(t) \cup A_t^*$ maximizing net submodular information utility minus strictly convex attention dilution and dual shadow cost:

$$
A_t^* = \arg\max_{A \subseteq (\mathcal{H}_t \setminus S_{\text{pin}}) \setminus \text{Killed}} \Big[\, \underbrace{g_t(S_{\text{pin}} \cup A) - g_t(S_{\text{pin}})}_{\text{Monotone Submodular Utility}} - \underbrace{\Delta\Phi_{\text{attn}}(A \mid S_{\text{pin}})}_{\text{Strictly Convex Supermodular Rot}} - \underbrace{\lambda_t L(A)}_{\text{Online Dual Cost}} \,\Big]
$$

where the monotone submodular utility $g_t(S)$ unifies four zero-LLM terms:
1. **Facility Location Frontier Coverage:** $\sum_{q \in \mathcal{C}_t} \max_{u \in S} \text{sim}_t(q, u)$
2. **Orthogonal Working-Set Resource Coverage:** distinct live `ResourceKey` coverage gated quadratically by $r_u^2$ and weighted by ARC/S3-FIFO/LIRS anchor status
3. **Concave-over-Modular Cluster Diversity:** $\sum_k \sqrt{\sum_{u \in S \cap P_k} r_u^2}$ over Leiden communities
4. **Universal Compression Novelty:** cached `zstd` prefix-dictionary conditional entropy $\Delta C(u \mid S) \approx C_{\text{dict}(S)}(u)$

The attention-dilution barrier uses a strictly convex cubic envelope anchored to the effective attention envelope $L_{\text{eff}}$:

$$
\Phi_{\text{attn}}(L) = \kappa_{\text{disp}}\frac{L}{L_{\text{eff}}} + \kappa_{\text{env}}\left(\frac{L}{L_{\text{eff}}}\right)^3
$$

Solved in $O(n \log n)$ via **CELF Lazy Priority Queue** (Leskovec et al., KDD 2007) with **Distorted Greedy** weighting (Harshaw et al., ICML 2019, $(1 - 1/e)g(\text{OPT}) - c(\text{OPT})$ guarantee). Selection halts **automatically** when $\max_{u \notin A} [\Delta g_t(u \mid A) - \Delta c_t(u \mid A)] \le 0$—yielding the task-adaptive optimal budget $B_t^*$ with zero hardcoded thresholds.

---

## 2. Compiler IR, SSA & Exact Page-Fault Discrimination (`compiler/`)

* **AST-Scoped SSA & Kildall Forward Reaching Definitions ($O(1)$ amortized):**
  $$\text{OUT}_{\text{reach}}[n] = \text{GEN}[n] \cup \big(\text{IN}_{\text{reach}}[n] \setminus \text{KILL}[n]\big)$$
  Supersedes obsolete file reads on edits/refreshes and kills resolved `TestFail` traces on `TestPass`.
* **Exact Page-Fault Discrimination:** Re-reading an *unchanged* evicted SSA version $r_k$ triggers `PageFaultKind::TrueControllerFault` ($f_t = 1$); reading an externally mutated version $r_{k+1}$ triggers `LegitimateExternalRefresh` ($f_t = 0$).
* **Live-Out Boundary Preservation ($\partial^+_{\text{live}}$):** Both SESE Dominator folding (`dominators.rs`) and Leiden conductance folding (`leiden.rs`) strictly exclude `OUT_reach` snapshots so folding never evicts the sole live version of an active file.

---

## 3. Sublinear Graph Propagation & Zero-LLM Information Theory (`graph/`, `info/`)

* **Andersen–Chung–Lang (FOCS 2006) Local Push PPR:** Runs in $O(1 / (\alpha_t \epsilon))$ independent of total repository/history size, with topology-derived restart rate $\alpha_t = (1 + r_{\text{eff}})^{-1}$ from the PDG median causal radius.
* **Zstandard (RFC 8878) Primitives:**
  * Intrinsic density: $\rho(u) = C(u) / |u|_{\text{bytes}}$ (median-relative boilerplate filter).
  * Single-dictionary frontier NCD: builds one `zstd` dictionary over the active frontier $\mathcal{C}_t$ to score all $N$ candidates in $O(\sum |u|)$.
  * Cached prefix-dict marginal novelty: $\Delta C(u \mid S) \approx C_{\text{dict}(S)}(u)$ reusing the compiled dictionary compressor across CELF evaluations.
* **Bounded JSD Phase-Shift Detector:** $\text{JSD}(P \| Q) \in [0, \ln 2]$ paired with a running Median + MAD outlier detector ($z > 2.2$) detects abrupt task pivots with zero fixed thresholds.

---

## 4. Resource-Aware OS Caching & Online Ski-Rental Prefix Economics (`cache/`)

* **Resource-Aware `CacheKey` Unification:** Keys **Weighted ARC** ($T_1/T_2/B_1/B_2$, zero-constant ghost $p_t$), **S3-FIFO** (Small/Main/Ghost one-hit filter), **LIRS** (Inter-Reference Recency for cyclic loops), and **Denning's Stack-Distance Knee** $\Delta^*$ by canonical `ResourceKey` across append-only DAG `NodeId`s.
* **Decoupled Mark-vs-Sweep (`LazySweep`, Jia et al. 2026):**
  * Per-turn dead-token rent: $r_t = c_{\text{cache}} L_{\text{dead}}(t) + \mathbb{I}[L > L_{\text{eff}}] \cdot \gamma_{\text{rot}} \Delta\Phi_{\text{attn}}$
  * Sweep buy price at $O(t)$ optimal cut frontier $i^*$: $P_{\text{buy}}(i^*, t) = (c_{\text{write}} - c_{\text{cache}}) L_{\text{live}}(i^* \dots t)$
  * Sweeps iff $R_{\text{acc}}(t) \ge Z \cdot P_{\text{buy}}(i^*, t)$ ($Z = 1$ deterministic 2-competitive, or $Z \sim \frac{e^z}{e-1}$ Karlin optimal randomized $e/(e-1) \approx 1.582$-competitive).
  * Automatically collapses to $P_{\text{buy}} = 0$ on uncached APIs ($\rho = 1$) and **PORTAL** visibility-mask engines.

---

## 5. Closed-Loop Control & Certified Algebraic Rewrites (`control.rs`, `rewrite.rs`)

* **Decoupled Primal-Dual Mirror Descent:** Updates $\lambda_{t+1} = \lambda_t \exp\big(\eta_t[\psi_{\text{rot}}(u_{\text{live}}, d_t) - \psi_{\text{fault}}(f_t, e_t)]\big)$ using *logical* utilization $u_{\text{live}} = B_t^* / L_{\text{eff}}$ so Mirror Descent never conflicts with LazySweep's physical rent window.
* **AIMD Soft Envelope:** Additively expands working-set capacity by $w(\text{faulted\_item})$ on verified SSA faults; multiplicatively halves on deterministic state-hash rot loops.
* **EXP3 / Hedge Online Signal Weights:** $O(\sqrt{TM\ln M})$ adversarial regret over `[PPR, BM25, NCD, ARC/S3/LIRS, PDG]`, discounted toward uniform upon JSD task shifts.
* **Certified Rewrites $\mathcal{R} = \{R_{\text{kill}}, R_{\text{stub}}, R_{\text{fold}}, R_{\text{unfold}}\}$:** Enforces runtime checks for **Subject Reduction**, **Strong Normalization** (strict decrease of $\mu = (|V|, \#\texttt{Full})$), **Confluence**, and **Zero-Loss Merkle Conservation**.
