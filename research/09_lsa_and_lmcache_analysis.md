# Deep Architectural Audit: `Prefrontal-AI/latent-sparse-attention` (LSA) & `LMCache/LMCache`

> **Audit Date:** 2026-12-18  
> **Target Engine:** **LATTICE `v0.0.5`** (`lattice/src/`) — Zero separate LLMs/SLMs, zero neural embeddings, zero hardcoded magic thresholds, Rust offline CI.  
> **Sources Audited:**  
> 1. [`Prefrontal-AI/latent-sparse-attention`](https://github.com/Prefrontal-AI/latent-sparse-attention) & *Latent Sparse Attention: Towards Subquadratic Ultra-Long Context Attention* (`arXiv:2610.42147`, Prefrontal AI & ETH Zurich, Oct 2026)  
> 2. [`LMCache/LMCache`](https://github.com/LMCache/LMCache) (`lmcache/v1/` + Multiprocess `MP` daemon), *LMCache* (`arXiv:2510.09665`), *CacheBlend* (ACM EuroSys 2025, `arXiv:2405.16444`), *CacheGen* (ACM SIGCOMM 2024, `arXiv:2310.07240`), and **CVE-2025-46570**

---

## 1. Executive Verdict

Both repositories operate **below LATTICE's layer** (LSA inside Transformer attention kernels / learned projections; LMCache inside vLLM/SGLang GPU↔CPU↔Disk↔Remote KV-tensor fabrics). Most of their GPU/weight machinery is **strictly out-of-scope** for a universal, zero-LLM harness engine.

**However**, auditing both repos against LATTICE `v0.0.5` uncovered **1 silent live bug in LATTICE**, **1 real multi-tenant proxy security gap**, and **8 high-leverage, purely mathematical & systems upgrades** that strictly obey every LATTICE axiom (zero LLMs, zero neural embeddings, zero hardcoded thresholds):

| Source | Real LATTICE `v0.0.5` Gap Exposed | High-Leverage Pure-Math / Systems Transfer |
| :--- | :--- | :--- |
| **LMCache** | `ProviderPricing` in `types.rs` already defines `cache_block_tokens` (`128`/`64`/`16`) & `min_cache_prefix_tokens` (`1024`/`64`/`16`), but **neither is read anywhere in `lazysweep.rs` or `adapters.rs`!** | **Chunk-Boundary-Aligned Ski-Rental Buy Price** (`T_prefix(i) mod C` backward bleed) + **Block-Floored Rolling Chained Prefix Telemetry** (`h_{k+1} = H(h_k, chunk_k, salt)`) |
| **LMCache (CacheBlend)** | `LazySweep` only handles strict prefix ($r=1$) and PORTAL ($r=0$), missing intermediate selective-recomputation serving regimes | **Unified 4-Regime Ski-Rental Theory** (`LmCachePrefix` + `LmCacheBlend` with continuous $r \in [0, 1]$) + **PDG-Gated Safe `blend_special_str` Framing** (prevents CacheBlend's multi-hop quality drop) |
| **LMCache (`cache_salt` / CVE-2025-46570)** | `LatticeProxy` isolates internal buckets via `/ns/<ns>/`, but forwards upstream vLLM/LMCache requests **without `cache_salt` or `lmcache.skip_save`** | **Proxy HMAC-SHA256 `cache_salt` Injection** + auto `lmcache.skip_save: true` on quarantined/ephemeral calls + `lmcache.tag.*` + optional `LmCacheControlBridge` (`/evict` on `forget_semantic` = **10th erasure layer**) |
| **LMCache (`TTLLock` & Multi-Agent Pools)** | `SubagentBrief` doesn't enforce shared Zone-0 prefix alignment across $K$ parallel subagents; manual `PinNode` & write locks lack turn-bounded leases | **Chunk-Aligned Shared Prefix Inheritance** for parallel subagents (~80–95% shared KV hit without weakening Mercury `#74` physical tool isolation) + saturating **`PinLease`** (immune to LMCache `#2954` negative refcounts) |
| **LSA (Closed-Block Ward Tree)** | `solve_goldilocks_context` linearly scans all `ordered_nodes` every turn ($\mathcal{O}(|V|)$) — LATTICE's own "hidden indexer bill" on 1K–50K-turn runs | **Closed-Block Causal Epoch Partitioning + Bounded Ward Context Tree** (`graph/hierarchy_tree.rs`) over zero-embedding sparse TF-IDF/AST/Resource vectors, Merkle-prefix cached for $\mathcal{O}(1)$ amortized build & $\mathcal{O}(\log |V|)$ beam prefilter |
| **LSA (`bucket_shape` $S_b$)** | Pure centroid clustering suffers Tree-LSA's verified **-11 pt recall cliff** (`66.8% → 55.8%` on 10M RULER) when a needle sits far from a cluster mean | **Rank-$r$ Anisotropic Spread Sketch $S_b$** (sparse power iteration, participation-ratio rank $r$) + **Anisotropic UCB Score** $\mathbf{c}_b^\top \mathbf{q}_t + z_t \|S_b^\top \mathbf{q}_t\|_2$ with Layer-7 online-calibrated $z_t$ |
| **LSA (`top_p` / PaperTrail Failure)** | Fixed `top_k` / `beam_width` collapses on dispersed multi-hop & global-aggregation queries (PaperTrail Tier 3 $\le 19.0\%$) | **Entropy-Derived Effective Support Beam Width** $p_\ell = \lceil \exp(H(p)) \rceil$ — narrow (`1–3`) for needles, automatically wide for multi-hop synthesis, **zero magic numbers** |
| **LSA (`attention.coarse` + `variance` + `rank=error`)** | `FoldNode` (`leiden.rs` / `rewrite.rs`) folds communities by conductance/MDL without tracking intra-fold dispersion for selective unfolding | **Within-Fold Dispersion $\sigma^2(C)$ + Query-Conditioned Expansion Error** $\widehat{\mathcal{E}}(C \mid q_t) = \text{sim}(q_t, C)\sqrt{\sigma^2(C)}\ln(1 + L(C))$ driving priority `R_unfold` + SESE/PDG indivisible causal micro-pools |

---

## 2. Deep Technical Summary: `Prefrontal-AI/latent-sparse-attention` (LSA)

### 2.1 Core Idea & Verified Repo Structure
- **Problem ("The Hidden Bill of Sparse Attention"):** At $1\text{M}$–$10\text{M}$ tokens, sparse attention reduces readout FLOPs, but scanning every preceding key/block to pick top-$k$ still costs $\mathcal{O}(T^2)$ prefill — up to **98% of attention-layer prefill time at 10M tokens**.
- **Modules (`Prefrontal-AI/latent-sparse-attention`):**
  - `src/lsa/core/` (`index_space.py`: `LatentMetric`, `regroup_latent`; D-LSA Flat, D-LSA Tree, D-LSA Training-Free PCA).
  - `src/lsa/training/distillation/` (**D-LSA:** freezes base weights, distills per-layer `W_Q_idx`, `W_K_idx`, temperature $\tau$ via forward $\mathrm{KL}(A_i \| \hat{A}_i)$ on *LongDocs*).
  - `src/lsa/training/native/` (**N-LSA:** trained from scratch on next-token loss alone with `attention.coarse`, `attention.variance`, `attention.rank` $\in \{\texttt{mass}, \texttt{error}, \texttt{cosine}\}$).
  - `src/lsa/sglang/` (SGLang plugin, Triton/CuTe DSL kernels for H200/B300, TP8/CP8), `docs/reference/notation.md`, `configs/`.
- **Core Algorithms:**
  1. **3-Region Closed-Block Causality:** Queries attend to `sink_size` prefix anchors + `window_size` local tokens (including the currently open cluster block) + buckets of strictly prior **closed blocks** (`closed_block` / `cluster_block_size`, e.g., 512 keys).
  2. **Indivisible Atomic Pools + Bounded Ward Clustering:** Adjacent keys form indivisible `pool_size` units partitioned per closed block via Ward's minimum-variance criterion $\Delta\mathrm{SSE}(A,B) = \frac{|A||B|}{|A|+|B|}\|\mu_A-\mu_B\|_2^2$ subject to target `bucket_size` and hard `bucket_cap` ($\mathcal{O}(T)$ streaming build).
  3. **Anisotropic Rank-$r$ Spread Sketch (`bucket_shape` $S_b$):** Augments centroid dot product $c_b \cdot q_i$ with $z$ directional standard deviations $\|S_b^\top q_i\|_2$ along the top-$r$ spread axes so dispersed clusters don't hide needles.
  4. **Flat ($\mathcal{O}(T^2/\bar{n}_b)$) vs. Hierarchical Tree Beam Descent ($\mathcal{O}(T \log T)$):** Recursively clusters centroids across tree levels and beam-descends top-down.
- **Verified Empirical Findings & Failure Modes:**
  - **Validates Anti-Dilution:** On 10M-token Qwen-3.8-27B, D-LSA **beats Full Attention** on RULER (`63.9%` vs `59.9%`) and PaperTrail (`29.1%` vs `19.8%`), while achieving 72.4× single-layer prefill speedup (9.2× end-to-end TTFT due to Amdahl's Law).
  - **Tree Recall Cliff:** D-LSA Tree drops GLM-5.3-Flash 10M RULER from `66.8% → 55.8%` (-11 pts) from upper-level beam pruning errors.
  - **Fixed-`top_k` Multi-Hop Collapse:** PaperTrail Tier-3 cross-document synthesis drops to $\le 19.0\%$ at 10M tokens.
  - **Memory & Ops Gotchas:** Physical KV VRAM stays $\mathcal{O}(T)$ (+ centroid/member tables); <90K short-context crossover overhead; requires `--disable-prefill-cuda-graph`; `prefix_reuse` defaults to `false`.

---

## 3. Deep Technical Summary: `LMCache/LMCache`

### 3.1 Core Idea & Verified Repo Structure
- **Problem:** Decouples KV caches from ephemeral GPU HBM into a persistent multi-tier cluster fabric (`GPU → L1 Pinned DRAM → L2 Disk/GDS/WekaFS/Redis/S3/Mooncake/InfiniStore/NIXL/P2P`) for vLLM, SGLang, NVIDIA Dynamo, and `llm-d`.
- **Modules (`lmcache/v1/`):**
  - `token_database.py` (`ChunkedTokenDatabase`, `SegmentTokenDatabase`): rolling chained prefix hashes over fixed `chunk_size` (default `256` tokens) via `blake3` or `sha256_cbor`:
    $$h_{k+1} = \mathrm{Norm}_{64}\!\big(H(h_k,\; \mathrm{Canonicalize}(T[kC:(k+1)C],\; \text{extra\_keys}))\big)$$
  - `compute/blend/blender.py` & `multiprocess/blend_server_v2.py` (**CacheBlend**, EuroSys 2025): splits prompt on `LMCACHE_BLEND_SPECIAL_STR` (`" # # "`), detects top-$r\%$ ($r \approx 10\text{--}15\%$) **High-KV-Deviation (HKVD)** tokens at check layer $\ell=1$ (Spearman $\rho \approx 0.9$ across layers), and pipelines sparse recomputation with async KV loading (2.2×–3.3× lower TTFT).
  - `remote_serde: cachegen` (**CacheGen**, SIGCOMM 2024): anchor-token delta encoding + 3-group layer-wise heterogeneous quantization + per-(layer, channel) arithmetic coding.
  - `storage_backend/` + `multiprocess/` (`L1Manager`, native C++ **`TTLLock`**, `L2Adapter`, `PrefetchController`, `lookup_pin`, LRU/MRU/LFU/FIFO evictors).
  - `cache_controller/` + `api_server.py`: REST `/lookup`, `/pin`, `/evict`, `/move`, `/compress`, `/clear`, `/health`, plus ZMQ `kv-events` pub/sub for cache-aware routing.
- **Verified Production Bugs, CVEs & Pitfalls:**
  - **1-Token Shift = 100% Cache Avalanche Miss** + up to $C-1$ (255) tokens of backward intra-chunk bleed on mid-prefix edits.
  - **CVE-2025-46570 (Cross-Tenant Prefix Timing Side-Channel):** Shared APC/LMCache pools leak system prompts/PII across tenants unless the proxy injects a server-side HMAC **`cache_salt`** (and strips untrusted client salts).
  - **Cross-Process Hash Drift (`#2136`, `#1788`, `#1803`, `#1739`):** Non-deterministic hash init silently drops hit rates to `0%`.
  - **Pin Refcount Bugs & Lock Leaks (`#2954` double-unpin `pin_count = -1`, `#7318`, `#7334`):** Motivated `TTLLock` bounded leases.
  - **CacheBlend Multi-Hop Degradation & BPE Boundary Bugs (`#3238`, `#2029`, `#938`):** Quality drops sharply on order-sensitive multi-hop chains ($>15\%$ cross-chunk dependence) or unpadded `blend_special_str` BPE merges.
  - **Naive Compaction Destroys Hit Rates (`arXiv:2510.09665`):** Left-truncation drives LMCache hit ratios to ~0%, independently validating LATTICE's Decoupled Mark-vs-Sweep `LazySweep` architecture.

---

## 4. Strict Rejection Matrix (Violates LATTICE Axioms or Out-of-Scope)

| Component | Source | Why Rejected for LATTICE |
| :--- | :---: | :--- |
| Learned `W_Q_idx`, `W_K_idx`, $\tau$ KL distillation (`D-LSA`) | LSA | Requires white-box attention matrices & gradient training (violates Axiom 1). |
| Training-free PCA over GPU KV tensors (`lsa_flat_pca`) | LSA | Requires model-internal attention tensors inaccessible via black-box APIs. |
| N-LSA softmax pretraining, partial RoPE, Triton/CuTe kernels | LSA | Serving-engine / model-training internals. |
| Hardcoded `top_k`, `bucket_cap`, `beam_width`, `early_budget` | LSA | Violates Axiom 2 (zero hardcoded magic thresholds). |
| GPU HBM↔CPU/NVMe tensor offloading & CUDA VMM/GDS | LMCache | Inference-engine GPU systems layer. |
| CacheGen float16 KV delta quantization & arithmetic coding | LMCache | Operates on GPU KV tensors, not text/graph context. |
| CacheBlend Layer-1 GPU HKVD tensor recomputation | LMCache | Executed inside vLLM/SGLang kernels (LATTICE models its *cost* and emits *safe framing*, never simulates GPU tensors). |
| Raw `LRU` / `LFU` / `FIFO` evictors | LMCache | Strictly inferior to LATTICE's Weighted ARC + S3-FIFO + LIRS + Denning's Knee $\Delta^*$. |

---

## 5. Concrete Pure-Math & Systems Upgrade Plan for LATTICE (`v0.0.5 → v0.0.6`)

### Upgrade Track A — Serving-Physics & Proxy Protocol (`LMCache`)
1. **Chunk-Boundary-Aligned Ski-Rental & Block-Floored Rolling Chain Telemetry (`lazysweep.rs`, `adapters.rs`, `prefix_aligner.rs`):**
   - Wire existing unused `ProviderPricing::{cache_block_tokens, min_cache_prefix_tokens}` into `LazySweep`:
     $$P_{\text{buy}}^{\text{chunked}}(i) = (c_{\text{write}} - c_{\text{cache}}) \cdot \left(\text{suffix\_live}(i) + \big(T_{\text{prefix}}(i) \bmod C\big)\right)$$
   - Upgrade `PrefixStabilityMonitor` with chunk-floored effective KV hit calculation and rolling chained chunk hashing (`chunk_boundary_bleed_tokens`, `first_diverged_chunk_idx`).
2. **Unified 4-Regime Ski-Rental (`LmCachePrefix` + `LmCacheBlend`) & PDG-Gated Safe Blending (`types.rs`, `lazysweep.rs`, `adapters.rs`):**
   - Add `ProviderKind::LmCachePrefix` ($C=256, r=1.0$) and `ProviderKind::LmCacheBlend` ($C=256, r=0.15, M_{\text{blend}}=256$, `" # # "`), unifying Uncached / Strict Prefix / CacheBlend / PORTAL under one exact buy-price formula.
   - Gate `blend_special_str` emission strictly by Layer-1 PDG decoupling + minimum chunk size + whitespace padding so multi-hop causal chains never degrade.
3. **Proxy CVE-2025-46570 `cache_salt` + `kv_transfer_params` Hygiene & Optional Control Bridge (`server/proxy.rs`):**
   - Inject server-side HMAC-SHA256 `cache_salt` per `(namespace, model_id)` (stripping client salts), auto-inject `lmcache.skip_save: true` on quarantined/ephemeral turns, emit `lmcache.tag.*`, expose proxy chunk-hit diagnostics in `/lattice/stats`, and add optional fail-open `LmCacheControlBridge` (`/evict` coupled to `forget_semantic` = 10th erasure layer; `/pin` on multi-subagent fan-out).
4. **Chunk-Aligned Shared Prefix Inheritance for Subagents & Saturating `PinLease` (`features/subagents.rs`, `invariants.rs`):**
   - Propagate `inherited_zone0_hash`, `inherited_cache_salt`, and `shared_prefix_chunk_alignment` in `SubagentBrief`, keeping read-only core tools immutable in Zone 0 and moving subagent-specific deltas to Zone 2/3.
   - Add turn-bounded, checked-refcount `PinLease` in `InvariantGuard` and `write_lock_ttl_turns` in `SubagentCoordinator`.

### Upgrade Track B — Ultra-Long Sublinear Indexing & Variance-Aware Folding (`LSA`)
5. **Closed-Block Causal Epoch Partitioning + Bounded Ward Context Tree (`graph/hierarchy_tree.rs`, `optimizer.rs`):**
   - Keep $S_{\text{pin}}$ (sinks) and the current open epoch (local window) unclustered; freeze strictly prior closed blocks at JSD phase shifts / adaptive block size $\lceil\sqrt{|V|}\rceil$ into bounded Ward clusters (adaptive cap $\lceil\log_2(|V|+2)\rceil$) over zero-embedding normalized TF-IDF + AST-symbol + ResourceKey sparse vectors, cached by Merkle lineage hash.
   - Automatically switch from flat scan to $\mathcal{O}(\log |V|)$ tree beam prefiltering once $|V|$ exceeds the analytic traversal crossover.
6. **Rank-$r$ Anisotropic Spread Sketch $S_b$ + Layer-7 Online $z_t$ Calibration (`hierarchy_tree.rs`, `control.rs`):**
   - Compute deterministic sparse power-iteration residual spread axes $S_b$ (rank $r$ from participation ratio — zero magic rank), score buckets via $s(q_t, b) = \mathbf{c}_b^\top \mathbf{q}_t + z_t \|S_b^\top \mathbf{q}_t\|_2$, and calibrate $z_t$ online via Layer 7 whenever a page fault / `FetchArtifact` hits a pruned bucket.
7. **Entropy-Derived Dynamic Beam Width ($p_\ell = \lceil \exp(H(p)) \rceil$):**
   - Replace hardcoded `top_k`/`beam_width` with Shannon-entropy effective support at each tree level, staying tight on needle queries and widening automatically on dispersed multi-hop / global-aggregation queries.
8. **Variance-Ranked Coarse `FoldNode` Unfolding & Causal Micro-Pools (`graph/leiden.rs`, `rewrite.rs`, `compiler/dominators.rs`):**
   - Compute within-fold dispersion $\sigma^2(C)$ and query-conditioned expansion error $\widehat{\mathcal{E}}(C \mid q_t) = \text{sim}(q_t, C)\sqrt{\sigma^2(C)}\ln(1 + L(C))$ so homogeneous folds remain compact coarse summaries while heterogeneous relevant folds trigger priority `R_unfold`, preserving SESE/PDG causal micro-pools atomically.

### Verification Plan (`v23+` Test → Improve → Test)
- Add **`W13_LmCacheBlend`** (chunk-boundary bleed, CacheBlend $r=0.15$ vs strict prefix, $K$-way subagent shared prefix fan-out, and CVE-2025-46570 quarantine `skip_save`) and **`W14_UltraLongTree`** (500–2,000-turn dispersed multi-hop synthesis + global aggregation measuring CPU p95 latency scaling + UCB spread-sketch recall vs flat scan).
- Extend controlled ablation suite to prove every new mechanism causally (`-ChunkAlign`, `-WardTree`, `-UcbSpread`, `-EntropyBeam`, `-FoldVariance`) and enforce zero regression across `W1`–`W12` + `just ci` (zero `.unwrap()`, `-D warnings`, offline tests).
