# Research Dossier 13: MiniMax MFlashKV, MSA2, and PureLRU — SSD-Tiered KV-Cache Co-Design for LATTICE v0.0.11

> **Date:** December 2026
> **Target Release:** LATTICE `v0.0.11` (strictly `+0.0.1` over `v0.0.10`)
> **Primary Sources:**
> - **MiniMax `MFlashKV`** — Open-source GPU-driven direct NVMe SSD KV-cache engine (`github.com/MiniMax-AI/MFlashKV`, MIT License, Dec 2026) & technical report `docs/MFlashKV-MiniMax.pdf`
> - **MiniMax Sparse Attention 2 (`MSA2`)** — *"Memory Sparse Attention 2: Hardware-Co-Designed SSD-Scale Sparse Attention"* (`arXiv:2612.07395`, Dec 2026), powering **MiniMax-M4** (2.74T MoE)
> - **`PureLRU`** — Standalone GPU-resident exact-LRU cache manager shipped inside `MFlashKV` (`make lru-cuda`)

---

## 1. Executive Summary

MiniMax's **`MFlashKV`** + **`MSA2`** + **`PureLRU`** stack represents a paradigm shift in long-horizon multi-turn agent serving: treating high-capacity **NVMe SSD** (`~$1.25/GB`) as a native, GPU-driven extension of **HBM** (`~$220/GB` — a **99.4% storage media cost reduction**), rather than a slow CPU-proxied overflow store.

Rather than copying CUDA/RDMA/NVMe kernel primitives that belong strictly inside the LLM inference server, this dossier separates **inference-engine kernel physics** from **universal harness-level mathematics & systems engineering** — extracting **5 zero-LLM, deterministic, formally verifiable upgrades** for LATTICE `v0.0.11`:

| # | MiniMax MFlashKV / MSA2 / PureLRU Insight | Harness-Level LATTICE `v0.0.11` Upgrade | Ablation Flag |
|---|---|---|---|
| **1** | **Prefill Cache Warmup** (`81.6% → 90.5%` HBM hit rate, +8.9 pp) | **Prefill / Phase / Reset Anchor Warmup** (`AdaptiveCachePrior::warmup_from_anchors`) | `enable_prefill_warmup_and_lookahead` |
| **2** | **MSA2 2-Layer Pre-MoE Lookahead Prefetch** (hides cold 4 KiB SSD latency off critical path) | **2-Step Empirical Markov Transition Lookahead Pre-Paging** (`TransitionLookaheadTable`) | `enable_prefill_warmup_and_lookahead` |
| **3** | **2-Tier HBM + 4 KiB NVMe SSD KV Economics** (`16 tokens = 4,096 B` zero read amplification) | **5th Serving Regime: `ProviderKind::MFlashKv` + 2-Tier `LazySweep::evaluate_v11`** | `enable_mflashkv_two_tier_sweep` |
| **4** | **`PureLRU` Shared Exact-LRU Multi-Session Pool** (eliminates OOM collapse at `1,152` concurrent sessions) | **Deterministic O(1) `PureLruPool<K, V>`** bounding `LatticeProxy` & `McpServer` multi-tenant namespaces | `enable_pure_lru_pool_and_packfile` |
| **5** | **4 KiB Page-Aligned NVMe SSD Layout** (zero read amplification, batched sequential I/O) | **4 KiB Page-Aligned Append-Only Cold Packfile (`merkle_pack.bin` / `.idx`)** with sorted `get_batch` & cryptographic zero-fill `purge` | `enable_pure_lru_pool_and_packfile` |

---

## 2. Verified Technical Findings from MiniMax MFlashKV, MSA2 & PureLRU

### 2.1 MFlashKV: GPU-Driven Direct NVMe SSD KV Storage
- **Direct GPU↔SSD I/O (`IoLink` + `mflashkv_target.ko`):** Bypasses the host CPU, OS page cache, and syscall path completely. Supports **NVIDIA CUDA** (RoCEv2 via DOCA GPUNetIO), **AMD HIP** (ROCm XIO), **Moore Threads MUSA**, and **Huawei Ascend 950DT** (AIV UDMA).
- **Storage Media Economics:** HBM costs roughly **`$220/GB`** vs enterprise NVMe SSD at **`$1.25/GB`** (**~99.4% media cost reduction**), unlocking massive multi-tenant KV retention without GPU memory exhaustion.
- **DeepSWE Agent Replay Benchmarks (MiniMax-M4 2.74T MoE, ~114K-token sessions):**
  - **768 concurrent sessions:** `38.5K tok/s` (**~99.3%** of all-HBM throughput), median TPOT **`14.2 ms`** (virtually indistinguishable from all-HBM).
  - **1,152 concurrent sessions (`~7.7M` active KV tokens vs `5.45M` HBM capacity):** All-HBM collapses to **`2.1K tok/s`** due to preemption/recomputation thrashing; MFlashKV sustains **`47.6K–53.8K tok/s`** (**~22×–25×** higher throughput!).

### 2.2 MSA2 (`arXiv:2612.07395`): Hardware-Co-Designed 4 KiB SSD Page Attention
- **Exact 4 KiB Page Geometry:** Shared-KV Multi-Query Attention (MQA) with head dimension $d_h = 256$ in FP8 ($1\text{ B/elem}$) across a block of **$B = 16$ tokens** yields:
  $$256 \times 1\text{ B} \times 16\text{ tokens} = 4{,}096\text{ bytes} = 1\text{ exact 4 KiB NVMe SSD page.}$$
  Every sparse block read fetches exactly one physical NVMe page with **zero read amplification**. Rotary-free value vectors ($\mathbf{v}_j = \mathbf{c}_j^N \in \mathbb{R}^{192}$) allow positional decoupling without re-rotating cached values.
- **Permanent HBM-Resident Index vs. Cold SSD Payload:** Lightweight 4× learned Softmax-Pool + exp-free **Max-Max** index sketches stay permanently resident in HBM (`4.48×` FP8 prefill, `8.00×` FP8 decode over MSA v1), while full KV blocks live on NVMe SSD. *(Already partially mirrored in LATTICE `v0.0.10`'s exp-free Max-Max `query_candidates_v10` and in-RAM index / on-disk `MerkleStore` split.)*
- **2-Layer Pre-MoE Lookahead Prefetch:** Layer $n$'s sparse block indexer executes early on layer $n-2$'s pre-MoE residual hidden states, overlapping asynchronous 4 KiB SSD page fetches with layers $n-2$ and $n-1$ compute so cold KV pages arrive in HBM *before* layer $n$'s attention kernel stalls.

### 2.3 `PureLRU`: Shared Exact-LRU Pool + Prefill Warmup
- **Unified GPU Pool:** Rather than rigid per-request HBM quotas (which under-utilize idle slots and thrash busy sessions), `PureLRU` maintains a single exact-LRU HBM pool shared across all layers and concurrent requests (`make lru-cuda`).
- **Prefill Cache Warmup:** Pre-populating HBM cache slots from prefill-selected blocks before decode begins lifts per-request cache hit rate from **`81.6% → 90.5%`** (**+8.9 percentage points**), drastically cutting early-decode SSD page faults.

---

## 3. Architectural Boundary: What Belongs in LATTICE vs. the Inference Server

| Capability | Inference Engine (`MFlashKV`/`SGLang`/`vLLM`) | Universal Harness (`LATTICE`) |
|---|---|---|
| CUDA/RDMA/NVMe direct DMA (`IoLink`) | Owns GPU↔NVMe ring buffers | Out of scope (hardware-specific) |
| FP8 MQA attention kernels | Owns transformer forward pass | Out of scope (model-internal) |
| **Prefill / Phase / Reset Cache Warmup** | Warms HBM slots from prefill selections | **Owns** `AdaptiveCachePrior` working-set seeding from structural anchors on Turn 1 / phase shift / reset / branch switch |
| **Predictive Lookahead Pre-Paging** | 2-layer pre-MoE SSD prefetch | **Owns** empirical 2-step Markov transition table $P(B \mid A)$ pre-paging offloaded cold resources from `MerkleStore` *before* SSA page faults |
| **2-Tier HBM + SSD Cache Economics** | Physically tiers hot/cold KV blocks | **Owns** exact 2-tier Ski-Rental `LazySweep` cost model (HBM tier $\le H_{\text{hot}}$ at $c_{\text{cache}}$, SSD overflow tier $> H_{\text{hot}}$ at $c_{\text{ssd}}$ + 16-tok page alignment) |
| **Bounded Exact-LRU Multi-Tenant Pool** | `PureLRU` GPU cache pool across 1,152 sessions | **Owns** deterministic O(1) `PureLruPool<K, V>` bounding active tenant `LatticeEngine` instances in `LatticeProxy` & `McpServer` with transparent disk checkpointing |
| **4 KiB Page-Aligned Cold Storage** | 4 KiB NVMe KV pages | **Owns** 4 KiB page-aligned append-only cold packfile (`merkle_pack.bin` + `.idx`) with sorted sequential `get_batch` & cryptographic zero-fill `purge` |

---

## 4. Mathematical & Systems Specification of LATTICE `v0.0.11` Upgrades

### 4.1 Pillar 1: Prefill / Phase / Reset Anchor Warmup (`enable_prefill_warmup_and_lookahead`)
On Turn 1 (session start), verified BOCPD/JSD phase shift, `TriggerMarkovReset`, or `SwitchBranch`, cold-start cache eviction suffers avoidable early page faults because `AdaptiveCachePrior` (`ARC` / `S3-FIFO` / `TinyLFU` / `FSRS`) has zero frequency history for the new phase's core files.

Given the set of structurally reachable anchor resources $\mathcal{A}_0$ (files explicitly cited in the active `UserMessage` / `ContractLattice` active scopes / 1-hop `PDG` & `GlossaryGraph` neighbors of cited symbols):
- For each $r \in \mathcal{A}_0$, `AdaptiveCachePrior::warmup_from_anchors(&anchors)` seeds:
  1. `TinyLFU` frequency boost (`+2` sketch increments — sufficient to clear one-hit scan eviction without faking permanent `T2` immortality),
  2. Initial `FSRS` stability floor $S_r \leftarrow \max(S_r, 6.0)$ and fresh `last_activity_time[r] = activity_clock`,
  3. Bounded residency slot in `T1` / `S3-Small` (strictly *not* `T2` unless already promoted by empirical reuse, preserving `v0.0.8`'s zero-scan-pollution invariant!).

### 4.2 Pillar 2: 2-Step Empirical Markov Transition Lookahead Pre-Paging (`TransitionLookaheadTable`)
MSA2 hides cold SSD latency by predicting which block layer $n$ needs while still at layer $n-2$. At the agent-trajectory timescale, coding and debugging workflows follow repeatable resource chains (e.g., `auth.rs → auth_test.rs → session.rs`, or `error(E) → fix(F) → verify(T)`).

`TransitionLookaheadTable` maintains deterministic bounded `BTreeMap` transition statistics over canonical `ResourceKey`s:
- **1-step counts:** $c_1(A \to B)$ whenever resource $B$ is accessed immediately after distinct resource $A$ ($A \neq B$).
- **2-step counts:** $c_2(A \to C)$ whenever resource $C$ is accessed two distinct resource hops after $A$ ($A \neq C$).
- **Laplace-smoothed empirical posterior confidence:**
  $$\hat{P}_1(B \mid A) = \frac{c_1(A \to B)}{\sum_{x} c_1(A \to x) + 1.0}, \qquad \hat{P}_2(C \mid A) = \frac{c_2(A \to C)}{\sum_{x} c_2(A \to x) + 1.0}$$
  Combined lookahead confidence score:
  $$\text{conf}(X \mid A) = \max\!\big(\hat{P}_1(X \mid A),\; 0.85 \cdot \hat{P}_2(X \mid A)\big).$$
- **Strict Zero-Bloat Pre-Paging Admission Gate:** A predicted successor $X$ is proactively swapped back in from `MerkleStore` (restoring its latest live-version `Outcome::Stub(Offloaded)` node to materialized content) **if and only if**:
  1. Proven empirical recurrence: $c(A \to X) \ge 2$ AND $\text{conf}(X \mid A) \ge 0.60$ (zero speculative bloat on one-hit scans!),
  2. $X$ is currently **offloaded** (`StubStatus::Offloaded`) — never superseded/killed by SSA! — and its recovered token footprint fits cleanly inside the current `soft_envelope` (or Denning verified working-set ceiling) without triggering hard pressure,
  3. At most $k_{\max} = 2$ lookahead pre-pages per turn, strictly deterministic ordering by `(-conf, ResourceKey)`.
- **Hit-Rate Closed-Loop Telemetry:** Whenever a subsequently accessed resource matches a previously pre-paged `NodeId`, `lookahead_hits` increments — letting `InspectStorageAndPrefetch` report exact empirical prefetch precision $\text{hits} / \text{prefetches}$.

### 4.3 Pillar 3: 5th Serving Regime — 2-Tier HBM + SSD `MFlashKV` Economics (`enable_mflashkv_two_tier_sweep`)
Extends LATTICE's 4-regime Ski-Rental unification (`Uncached`, `Strict Prefix`, `CacheBlend r ∈ (0,1)`, `PORTAL r = 0`) to a **5th physical serving regime** (`ProviderKind::MFlashKv`, `ModelSpec::mflashkv_1m()`):
- `ProviderPricing` gains backward-compatible (`#[serde(default)]`) 2-tier fields:
  - `supports_ssd_kv_tier: bool`
  - `hbm_hot_pool_tokens: usize` (per-session share of the shared GPU HBM pool, e.g., `24_576` tokens before spilling cold prefix blocks to NVMe SSD)
  - `ssd_cache_read_per_mtok: f64` (effective NVMe SSD-tier cached read cost $c_{\text{ssd}}$, strictly between HBM cache read $c_{\text{cache}}$ and full prefill $c_{\text{write}}$: $c_{\text{cache}} < c_{\text{ssd}} < c_{\text{write}}$)
- **Exact Piecewise-Linear 2-Tier Rent & Rewrite Physics (`LazySweepScheduler::evaluate_v11`):**
  Let $T_{\text{hot}} = \min(T_{\text{curr}}, H_{\text{hot}})$ and $T_{\text{ssd}} = \max(0, T_{\text{curr}} - H_{\text{hot}})$.
  1. Dead tokens residing in the SSD overflow tier ($T_{\text{curr}} > H_{\text{hot}}$) pay the higher marginal cache-read rent $c_{\text{ssd}}$ (plus exact quartic attention-rot rent) compared to HBM-resident dead tokens paying $c_{\text{cache}}$:
     $$r_t^{\text{tier}} = c_{\text{cache}} \cdot D_{\text{hbm}} + c_{\text{ssd}} \cdot D_{\text{ssd}} + w_{\text{rot}} \Delta \Phi + r_{\text{clash}}.$$
  2. When cutting at prefix position $i$, tokens preserved in $[0..i)$ remain split across HBM vs SSD; suffix tokens recomputed in $[i..n)$ incur exact 16-token (4 KiB) NVMe page-alignment bleed $T_{\text{prefix}}(i) \bmod 16$ and exact tier-aware buy differential $(c_{\text{write}} - c_{\text{tier}})$!
  3. **Bit-Exact Freeze Guarantee:** `evaluate_v10` and `evaluate_v9` remain 100% untouched; `evaluate_v11` delegates identically when `!enable_mflashkv_two_tier || !pricing.supports_ssd_kv_tier`.

### 4.4 Pillar 4: Deterministic O(1) `PureLruPool<K, V>` for Multi-Tenant `LatticeProxy` & `McpServer` (`enable_pure_lru_pool_and_packfile`)
In `v0.0.10`, both `LatticeProxy` and `McpServer` stored multi-tenant namespace engines in an unbounded `BTreeMap<String, ...>`. Under 1,000+ concurrent namespaces (analogous to MFlashKV's 1,152-session DeepSWE stress test), memory grows without bound.
- **`PureLruPool<K, V>`** (zero `unsafe`, zero `.unwrap()`, strictly deterministic):
  - Backed by a `BTreeMap<K, usize>` key index + slab-allocated `Vec<Slot<K, V>>` doubly-linked LRU list (`head`, `tail`, `free_list`), delivering strict **$O(1)$ recency promotion & eviction** and deterministic tie-free ordering.
  - Configurable capacity `max_namespaces` (default `256`, CLI `--max-namespaces <N>` for both `lattice proxy` and `lattice mcp`).
  - **Transparent Disk Spill & Reload:** When inserting a new namespace at capacity, `PureLruPool` evicts the exact least-recently-used namespace cleanly, invoking its flush callback (`save_epistemic_snapshot()` on persistent `state_dir`), and transparently reloads from disk on subsequent requests while preserving strict per-tenant HMAC-SHA256 `cache_salt` isolation!
  - Tracks `hits`, `misses`, `evictions`, `active_entries`, `capacity_limit` — exposed on `GET /lattice/stats` and via the new `lattice_inspect_storage_and_prefetch` MCP tool.

### 4.5 Pillar 5: 4 KiB Page-Aligned Append-Only Cold Packfile in `MerkleStore` (`enable_pure_lru_pool_and_packfile`)
Inspired directly by MSA2/MFlashKV's 4 KiB NVMe page alignment (zero read amplification):
- `MerkleStore` supports an optional **4 KiB page-aligned append-only cold packfile** (`merkle_pack.bin` + `merkle_pack.idx`, `PACK_PAGE_SIZE = 4096`):
  - Every `put_page_aligned` record begins on an exact `4096`-byte page boundary (`page_offset % 4096 == 0`), writes `[magic: 4B "LPK1"][byte_len: u32 LE][sha256_raw: 32B][payload_bytes][zero_pad_to_4096_boundary]`, and appends a compact index entry `(hash, page_offset, byte_len, page_count)` to `merkle_pack.idx`.
  - **Sorted Sequential Batched Recovery (`get_batch(&[ArtifactHash])`):** Given multiple artifact hashes (e.g., during multi-node lookahead pre-paging or fold expansion), resolves packfile offsets, sorts disk reads strictly by ascending `page_offset` to maximize sequential NVMe/OS read-ahead throughput, and returns all payloads deterministically.
  - **GDPR-Safe Cryptographic Zero-Fill `purge(&hash)`:** Overwrites the exact `page_count * 4096` byte span in `merkle_pack.bin` with zeros, calls `sync_all()`, removes the hash from the live index, and preserves `MerkleStore::is_valid_hash` strict 64-char hex traversal protection — guaranteeing **zero plaintext residue** on disk after `ForgetSemantic`!

---

## 5. Verification & Benchmark Plan (`v0.0.10 → v0.0.11`)

1. **Frozen Baseline Preservation:** Add `AblationConfig::v0_0_10_reference()` so `LATTICE(v0.0.10)` runs 100% bit-exact identically alongside `LATTICE(v0.0.11)` inside the expanded arena.
2. **Expanded 26-Workload × 17-Strategy Benchmark Arena (`W1`–`W26`):**
   - **`W25_MFlashKvTiered`:** 110-turn DeepSWE-style multi-module coding session on `ModelSpec::mflashkv_1m()` exceeding `hbm_hot_pool_tokens`, alternating active edits with archival cold lookups — tests 2-tier HBM+SSD `LazySweep` + 16-tok page alignment + prefill warmup.
   - **`W26_PredictiveLookahead`:** Multi-phase repeating `edit(A) → test(B) → verify(C)` + `TriggerMarkovReset` + post-reset phase shift under tight effective window — tests Prefill/Phase Warmup + 2-Step Empirical Markov Lookahead Pre-Paging against reactive `v0.0.10` and all 7 external baselines.
3. **54-Variant Ablation Suite:** Adds `LATTICE:v0.0.11`, `LATTICE:v0.0.10`, `-WarmupLookahead`, `-MFlashKvTier`, and `-PureLruPack`.
4. **Target Release Criteria:**
   - `26W / 0L / 0T` unanimous sweep vs both `B6:HeadroomCrush` and `B3:ObsMask(M=10)` (`p = 0.00000`),
   - Strictly `0` losses vs frozen `LATTICE(v0.0.10)` across all 26 workloads,
   - `54/54` integration tests passing offline, `0` `.unwrap()`/`.expect()` in `lattice/src/`, `0` Clippy `-D warnings`, and `100.0000%` bit-exact determinism across `26 × 17 = 442` records.
