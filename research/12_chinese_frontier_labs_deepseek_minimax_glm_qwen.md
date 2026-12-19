# Frontier Lab Research Dossier: DeepSeek, MiniMax, GLM (Zhipu / Z.ai) & Qwen (Alibaba / Tongyi) (2025–2026)

> **Date:** 2026-12-19  
> **Baseline Audited Against:** `LATTICE v0.0.9` (`46f0913`, Rust, zero separate LLMs/SLMs, zero neural embeddings, zero hardcoded magic thresholds, 9 provider adapters, 33 SDK / 34 MCP tools, `94.0` Goldi, `20W/0L/0T` vs `HeadroomCrush` & `ObsMask`, `3.11ms` CPU p95, `100%` bit-exact determinism)  
> **Goal:** Catalog verified 2025–2026 papers, open-source projects, harnesses, and API caching/thinking specs across **DeepSeek AI**, **MiniMax**, **Zhipu AI / Z.ai (GLM / THUDM)**, and **Alibaba Qwen / Tongyi Lab**, disambiguate authorship rigorously, and extract strictly **zero-LLM, pure-math, algorithmic, and protocol upgrades** genuinely absent from `LATTICE v0.0.9`.

---

## 1. Cross-Lab Executive Convergence (4 Independent Labs, 4 Universal Laws)

Auditing all four labs side-by-side reveals four striking 2025–2026 convergences that directly validate LATTICE's architecture while exposing high-leverage upgrades for `v0.0.10`:

1. **Clean-Slate Deterministic State Reset Strictly Beats Lossy LLM Summarization:**
   - **DeepSeek-V3.2** (`arXiv:2512.02556`, BrowseComp): `Discard-all` (**67.6%**) beats `LLM Summary` (**60.2%**) by **+7.4 pts** and `Keep-all` (**51.4%**) by **+16.2 pts**.
   - **Tongyi Lab** (`IterResearch` `arXiv:2511.07327`, `WebResearcher` `arXiv:2509.13309`, `Tongyi DeepResearch` `arXiv:2510.24701`): Periodic Markovian workspace reconstruction beats linear mono-context accumulation.
   - **GLM-5** (`arXiv:2602.15763`): Raw tool-log accuracy collapses past ~100K even inside 200K DSA windows; requires hierarchical `Keep-recent-k` + `Discard-all`.
   - **MiniMax Code** (`arXiv:2612.13801`): Active Workbench (`400K`) is intentionally smaller than nominal Warehouse (`1M`), and prose checkpoints drop/resurrect user asks unless anchored by **Deterministic Host Backstops**.
   - *LATTICE Opportunity:* Compile a **Zero-LLM Deterministic Markovian State Capsule (`MaterializeMode::MarkovReset`)** directly from SSA live files, grounded `DecisionLedger`, `ContractLattice`, unresolved `TestFail` signals, `TailArtifactManifest` Host Backstops, and lossless `MerkleStore` refs — getting clean-slate scaling with zero LLM hallucination or amnesia.

2. **KV-Cache Economics Shifted to `16:1–50:1` Discounts & Thinking-Lifecycle Fragility:**
   - **DeepSeek-V4.1-Flash** (`arXiv:2609.19969`, Dec 2026): **50:1** cache discount (`$0.15/$0.003`), `DeepSeek-V4-Pro` **30:1**, `defer_loading: true`, and `DualPath` (`arXiv:2602.21548`) proves >98% agentic KV hit rates.
   - **MiniMax-M4** (`arXiv:2612.11484`, Dec 2026): **16:1** cache discount (`$0.80/$0.05`, 16-tok MSA2 blocks) + mandatory Interleaved Thinking (`thinking` / `reasoning_split: true` → `reasoning_details`).
   - **GLM-4.7 → GLM-5.4** (`arXiv:2602.15763`, `z.ai/blog/glm-5.4`): `clear_thinking: false` (Preserved Thinking) is the global default from GLM-5.4, GLM-5.3/5.4 enforce **forced thinking** (`thinking.type = "disabled"` throws HTTP 400!), and GLM-5 `slime` introduced **TITO** to stop BPE retokenization prefix drift.
   - **Qwen3 / Qwen3.5 / Qwen3.6** (`arXiv:2505.09388`, Qwen3-Next 3:1 Gated DeltaNet): Empty `<think>\n\n</think>` Jinja drift silently busts prefix caches, and 75% recurrent state $S_t$ layers disable non-prefix splicing (`LmCacheBlend`/`PortalNative`) without block-aligned checkpoint suffix replay.
   - *LATTICE Opportunity:* Add native `MiniMax`, `ZaiGlm`, `QwenDashScope`, `QwenHybridLinear`, `DeepSeek-V4-Pro` (30:1), and `DeepSeek-V4.1-Flash` (50:1) adapters + **TITO verbatim wire-byte freeze** + **Analytical Ski-Rental `clear_thinking` Break-Even Law** ($R_{\text{old}} > \frac{1-\rho}{\rho H_{\text{rem}}} S_{\text{suffix}}$).

3. **$O(1)$ Conditional Memory, 3-Tier Context Hierarchies & Cross-Turn Retrieval Reuse:**
   - **DeepSeek Engram** (`arXiv:2601.07372`) introduces $O(1)$ multi-head prime-modulo $N$-gram lookup + surjective canonicalization $\mathcal{P}$ (-23% vocab) + cosine collision gating $\alpha_t$ (lifting Multi-Query NIAH `84.2 → 97.0`).
   - **DeepSeek-V4 / V4.1-Flash** (`2606.19348`, `2609.19969`) combine an **Always-On Ultra-Compressed Global Backbone (HCA)** + **Medium-Fidelity Retrieved Epochs (CSA)** + **CSA2 3-Mode Retrieval (`Full` / `Reindex` / `Reuse`)** + **SWA Bounded-Replay Checkpoints**.
   - **DeepSeek DSA** (`2512.02556`), **NSA** (`2502.11089`), **MiniMax MSA2** (`2612.07395`), and **Tree-MSA** (`2612.11484`) contribute Noise-Rectified ReLU multi-subspace scoring + detached online KL calibration, half-stride shadow sketches, exponential-free Max-Max sub-block upper bounds, 2-step lookahead prefetch, and Heavy-Path-First prefix-tree linearization.

4. **Harness-Level Control Theory & Runaway-Loop Defenses:**
   - **Qwen Code** (`loopDetectionService.ts`), **MiniMax-M1** (`p > 0.99` 3K-tok saturation guard), and **GLM-5.4** ("marathon thinking" + thinking-to-tool dropped-prefix loops) all expose real production failure modes solvable in pure deterministic Rust.
   - **Tongyi `ReMe`** (`2512.10696`), **Tongyi `AgentFold`** (`2510.24699`), **Zhipu `CompactionRL`** (`2607.05378`), **Zhipu `SAO`** (`2607.07508`), **MiniMax `mcode-stack`** (`subagent-split-check`), and **`Open-AutoGLM`** yield zero-LLM pure-math upgrades for utility-pruned memory, two-scale range folding, cross-segment blame attribution, skip-observation BOCPD, subagent split gating, and cache-safe multimodal frame tiering.

---

## 2. Lab-by-Lab Verified Research Catalog

### 2.1 DeepSeek AI (`github.com/deepseek-ai`)

| Artifact | Date | Citation / URL | Core Context / Agent Mechanism |
| :--- | :---: | :--- | :--- |
| **DeepSeek-R1** | Jan 2025 | `arXiv:2501.12948` | Stateless CoT discard broke multi-step tool loops (motivated V3.2). |
| **NSA** (*ACL 2025 Best Paper*) | Feb 2025 | `arXiv:2502.11089` | 3-branch sparse hierarchy: overlapping compression ($l=32, d=16$) + zero-overhead spatial-pooled GQA group-shared selection + local sliding window. |
| **Open Source Week** | Feb 2025 | `deepseek-ai/{FlashMLA,3FS,smallpond,DeepEP}` | Hopper MLA kernels + RDMA/NVMe distributed FS (`3FS`) backing Context Caching on Disk. |
| **DeepSeek-OCR / OCR 2** | Oct 2025 / Jan 2026 | `arXiv:2510.18234`, `arXiv:2601.20552` | Optical 2D compression + `DeepEncoder V2` causal reading-order linearization (Visual Causal Flow). |
| **DeepSeek-V3.2 / V3.2-Exp** | Sep / Dec 2025 | `arXiv:2512.02556`, `deepseek-ai/DeepSeek-V3.2-Exp` | **DSA + Lightning Indexer** ($I_{t,s} = \sum_j w_{t,j}^I \operatorname{ReLU}(q_{t,j}^I \cdot k_s^I)$ + detached sparse KL alignment), Thinking-in-Tool-Use, BrowseComp `Discard-all` (`67.6%`) > `LLM Summary` (`60.2%`). |
| **mHC** | Dec 2025 | `arXiv:2512.24880` | Sinkhorn–Knopp doubly stochastic projection on Birkhoff polytope for multi-stream residual stability. |
| **DeepSeek Engram** | Jan 2026 (v2 Jul 2026) | `arXiv:2601.07372`, `deepseek-ai/Engram` | Surjective tokenizer compression $\mathcal{P}$ (-23% vocab), $O(1)$ multi-head odd-multiplier prime-modulo $N$-gram hash lookup, RMSNorm-cosine sigmoid gating $\alpha_t$, U-shaped 20–25% memory allocation (MQ-NIAH `84.2 → 97.0`), Zipfian prefetch. |
| **DualPath** | Feb 2026 | `arXiv:2602.21548` | Proves multi-turn agents hit **>98% KV cache hit rates** (~22 GB KV/PFLOP); dual-path storage-to-prefill loading. |
| **DeepSeek-V4** | Apr / Jun 2026 | `arXiv:2606.19348` | 1M context via interleaved **CSA** (stride-4 overlapping pool + Hierarchical FP4 Indexer) + **HCA** (stride-128 non-overlapping always-on global summary pool, no indexer) + SWA ($w=128$). |
| **DeepSeek Harness (`dsh`)** | Aug 2026 | `deepseek-ai/deepseek-harness` (MIT) | Official Cordis-plugin agent runtime with `@deepseek-ai/dsh-compaction` pluggable `/compact` contract & `.agent/{STATE,PROJECT,DECISIONS}.md`. |
| **DeepSeek-V4.1-Flash & API** | Sep / Dec 2026 | `arXiv:2609.19969`, `api-docs.deepseek.com` | **CSA2** (`Full`/`Reindex`/`Reuse` cross-layer reuse), FP4 KV (890 B/tok), **SWA Bounded Replay** (8× smaller persistent KV), **30:1 (`deepseek-v4-pro`) & 50:1 (`deepseek-flash`) cache discounts**, UTC peak/off-peak 2:1 pricing, **`defer_loading: true`** native tool deferral. |

### 2.2 MiniMax (`github.com/MiniMax-AI`)

| Artifact | Date | Citation / URL | Core Context / Agent Mechanism |
| :--- | :---: | :--- | :--- |
| **MiniMax-01** | Jan 2025 | `arXiv:2501.08313`, `MiniMax-AI/MiniMax-01` | 456B/45.9B MoE, **7:1 Lightning Attention : Softmax** hybrid (multi-scale geometric decay $\lambda_h = \exp(-s_h)$ + periodic exact-recall softmax spine), 4M inference extrapolation. |
| **MiniMax-M1** | Jun 2025 | `arXiv:2506.13585`, `MiniMax-AI/MiniMax-M1` | 1M context, 80K thinking, **CISPO** (clipped detached IS weights keeping rare forks alive), FP32 LM head, **3,000-tok $p>0.99$ early-truncation loop guard**. |
| **MiniMax-M2 Series (M2–M2.7)** | Oct 2025 – May 2026 | `arXiv:2605.26494`, `MiniMax-AI/MiniMax-M2` | Native **Interleaved Thinking** (`thinking` blocks / OpenAI `reasoning_split: true` → `reasoning_details`), Resilient Context Mgmt (M2.1), **Forge V1.0 Prefix-Tree Merging** (~40× prefix speedup). |
| **MSA & MiniMax-M3 / M3.1-Flash** | Jun / Oct 2026 | `arXiv:2606.13392`, `MiniMax-AI/MiniMax-M3` | Two-branch GQA block-sparse attention ($B_k=128$, top-$k=16$ = 2,048 active tok + local/sinks); 1M ctx; `$0.30/$0.06` (M3) & `$0.15/$0.015` (M3.1-Flash). |
| **MSA2** | Dec 2026 | `arXiv:2612.07395` | Shared-KV MQA, **16-tok FP8 blocks = 4 KiB NVMe page**, **exp-free Max-Max indexer**, 4:1 softmax pooling, **2-Layer Lookahead** ($h_{l-2}$) async prefetch. |
| **MiniMax-M4 + MFlashKV + Tree-MSA** | Dec 2026 | `arXiv:2612.11484`, `MiniMax-AI/MFlashKV` | 2.74T/66B MoE, 1M ctx, `$0.80/$0.05` (**93.75% cache discount**), 4 KiB NVMe KV offload (99.3% all-HBM throughput), **Tree-MSA Heavy-Path-First** prefix-tree flattening (1.77× speedup). |
| **MiniMax Code (`mcode` / `mcode-stack`)** | Dec 2026 | `arXiv:2612.13801`, `MiniMax-AI/minimax-code`, `mcode-stack` | 230 tasks × 8 harnesses: ~3× cost spread, -57% tokens vs Claude Code; **Workbench (400K) vs Warehouse (1M)**, Two-Stage Loss-Aware Compaction + **Deterministic Host Backstops**, Tool Search (-46%), QuickJS PTC, **Bunny SQLite Working-State Ledger**, **`subagent-split-check`**. |
| **OpenAgentCore / Mini-Agent** | 2025–2026 | `MiniMax-AI/{OpenAgentCore,Mini-Agent}` | Append-only event WAL session control plane + `.agent_memory.json` notes. |

### 2.3 Zhipu AI / Z.ai — GLM Lab & THUDM (`github.com/THUDM`, `github.com/zai-org`)

| Artifact | Date | Citation / URL | Core Context / Agent Mechanism |
| :--- | :---: | :--- | :--- |
| **GLM-4.5 / 4.6 / 4.7** | Aug–Dec 2025 | `arXiv:2508.06471`, `z.ai/blog/glm-4.7` | 128K→200K ctx; formalized **Interleaved + Preserved + Turn-Level Thinking** (`clear_thinking` + `last_user_index` Jinja rule), `tool_stream`, `$0.60/$0.11` cached ($\rho=0.183$). |
| **GLM-5 / 5.1 / 5.2 / 5.3 / 5.4** | Feb–Nov 2026 | `arXiv:2602.15763`, `z.ai/blog/glm-5.{1,2,3,4}` | DSA (`k=2048`), **IndexShare** (1 indexer per 4 layers, 1M ctx), **TITO** raw-token gateway in `slime`, Hierarchical Context Mgmt (`Keep-recent-k` + `Discard-all`), **forced thinking** (GLM-5.3/5.4 reject `thinking.type="disabled"`), `clear_thinking: false` global default + **Loop Transformer** "marathon thinking" caveat (GLM-5.4), `tokens_per_block=64`, $\rho \in [0.183, 0.20]$. |
| **CompactionRL** | Jul 2026 | `arXiv:2607.05378`, `THUDM/CompactionRL` | Token-level loss normalization + **Cross-Segment GAE** propagating terminal credit across compaction boundaries. |
| **SAO** | Jul 2026 | `arXiv:2607.07508` | Single-rollout async RL + **Skip-Observation GAE** (bypassing noisy observation dumps so credit links action-to-action). |
| **HiSparse** *(collab incl. Zhipu)* | Aug 2026 | `arXiv:2608.07009` | Bounded GPU hot buffer $C_{\text{hot}}$ + pinned CPU RAM KV + fused miss-resolution & IndexShare layer prefetch (4.7× decode throughput). |
| **Open-AutoGLM / AgentRL / ComputerRL / MobileRL / Agent-R** | Jan–Oct 2025 | `zai-org/Open-AutoGLM`, `arXiv:2501.11425`, `2508.14040`, `2509.18119`, `2510.04206` | `Open-AutoGLM` strips screenshots in-place every turn (**100% KV prefix bust bug**); `Agent-R` online error-recovery backtracking; `AgentRL` / `slime` async harness infra. |
| **Ecosystem-Adjacent (Non-THUDM Disambiguated)** | 2024–2026 | `Twilight` (`2502.02770`, Tsinghua/MIT/UCB), `ArkVale` (NeurIPS '24, PKU), `InfLLM-v2` (`2509.24663`, OpenBMB), `SpargeAttn` (`2502.18137`, thu-ml), `Memex(RL)` (`2603.04257`) | `Twilight`: sort-free binary-search **Top-$p$ (Nucleus) Pruning** ($\sum_{s_i \ge \tau^*} \tilde{s}_i \ge p$). |

### 2.4 Alibaba Qwen / Tongyi Lab (`github.com/QwenLM`, `github.com/Alibaba-NLP`, `github.com/agentscope-ai`)

| Artifact | Date | Citation / URL | Core Context / Agent Mechanism |
| :--- | :---: | :--- | :--- |
| **Qwen2.5-1M** | Jan 2025 | `arXiv:2501.15383` | Training-free 1M via **Dual Chunk Attention (DCA)** + YaRN + MInference + chunked prefill. |
| **Gated Attention** *(NeurIPS 2025 Best Paper)* | May / Dec 2025 | `arXiv:2505.06708` | Query-dependent sigmoid gate after SDPA eliminating attention sinks & massive activations. |
| **Qwen3 / Qwen3-Coder** | May / Jul 2025 | `arXiv:2505.09388`, `QwenLM/Qwen3-Coder` | Hybrid `/think` & `/no_think` (empty `<think>\n\n</think>` Jinja KV-bust hazard); native **XML tool-calling** (`<tool_call><function=…><parameter=…>`). |
| **Qwen3-Next / 3-Coder-Next / 3.5 / 3.6** | Sep 2025 – Apr 2026 | `qwen.ai` | **3:1 Hybrid Attention (75% Gated DeltaNet recurrent state $S_t$ + 25% Gated Full Attention)** + 512-expert MoE + MTP; requires block-aligned recurrent state checkpoints (`--mamba-cache-mode=align`) + suffix replay on prefix edits. |
| **DashScope Context Cache** | 2025–2026 | Alibaba Cloud Model Studio | Explicit `cache_control: {"type": "ephemeral"}` (up to 4 breakpoints, 1024-tok floor, 1.25× write / 0.10× read, 5m/1h TTL) vs Implicit (1.0× / 0.20×). |
| **`QwenLM/qwen-code` & `Qwen-Agent`** | 2025–2026 | `QwenLM/qwen-code`, `QwenLM/Qwen-Agent` | Multi-tier **`loopDetectionService.ts`** (tool-call repeats before provider 400 + streaming chunk loops), `QWEN.md`, and `Qwen-Agent` deterministic **5-stage truncation ladder (S1–S5)**. |
| **Tongyi DeepResearch / WebResearcher / IterResearch / ReSum** | Sep–Nov 2025 | `arXiv:2510.24701`, `2509.13309`, `2511.07327`, `2509.13313` | MDP **IterResearch** periodic workspace reconstruction $s_t = (q, R_{t-1}, o_{t-1})$ scaling to thousands of turns; `ReSum` periodic summary + GRPO advantage broadcasting. |
| **AgentFold** | Oct 2025 | `arXiv:2510.24699` (Tongyi Lab + SJTU) | Dual-scale active range folding: **Granular Condensation** (single step) vs **Deep Consolidation** (multi-step sub-task / dead-end range $[i, j]$). |
| **ReMe** (*Remember Me, Refine Me*) | Dec 2025 | `arXiv:2512.10696`, `agentscope-ai/ReMe` | Procedural memory **Utility-Based Refinement** (tracks retrieval count $f$ & success count $u$, pruning low-$u/f$ entries) + file-native Markdown + `[[wikilink]]` bidirectional graph expansion. |
| **QwenLong-L1 / L1.5 / CPRS** | May / Dec 2025 | `arXiv:2505.17667`, `2512.12967`, `2505.18092` | 1M–4M reasoning via recurrent memory fusion (`AEPO`); `CPRS` neural token-critic compressor. |
| **CAKE** *(Ant Group affiliate)* | Mar 2025 (ICLR) | `arXiv:2503.12491` | Training-free budget allocation $P_l = H_l^{1/\tau_1} V_l^{1/\tau_2}$ using spatial entropy $H$ × temporal shift variance $V$. |
| **Disambiguated Non-Alibaba Papers** | 2024–2026 | `MemAgent` (`2507.02259`, ByteDance/AIR), `FoldAgent` (`2510.11967`, ByteDance/CMU), `Mem-α` (`2509.25911`, Anuttacon/UCSD), `DuoAttention` (`2410.10819`, MIT), `Ada-KV` (`2407.11550`, USTC), `RocketKV` (`2502.14051`, NVIDIA), `XAttention` (`2503.16428`, MIT/Tsinghua), `R-KV` (`2505.24133`, CMU), `LoongRL` (`2510.19363`, MSRA) | Explicitly excluded from Alibaba/Qwen attribution. |

---

## 3. Master Prioritized Upgrade Roadmap for `LATTICE v0.0.10` (Strictly Zero-LLM & Genuinely New)

### Tier 1 — Immediate High-ROI Protocol, Caching & Host-Backstop Upgrades (ADOPT)
1. **Frontier Provider Adapters (`MiniMax`, `ZaiGlm`, `QwenDashScope`, `QwenHybridLinear`, `DeepSeek-V4-Pro` 30:1 & `DeepSeek-V4.1-Flash` 50:1):**
   - Fixes real production breakage (`adapters.rs` currently strips thinking on MiniMax/GLM/Qwen; GLM-5.3/5.4 throw HTTP 400 if `thinking.type="disabled"`; Qwen3 empty `<think>\n\n</think>` busts KV caches; Qwen3-Next/3.5/3.6 75% Gated DeltaNet requires suffix-replay checkpoint costing; DeepSeek-V4.1-Flash introduces 50:1 discounts & `defer_loading: true`).
   - Adds **TITO verbatim wire-byte freeze** (GLM-5) on frozen Zone-1 assistant turns to stop BPE retokenization drift, plus `QWEN.md` contract discovery in `ContractLattice` and optional `@deepseek-ai/dsh-compaction` adapter support.
2. **Deterministic Host Backstops + Control-State Protection (`invariants.rs`, `lazysweep.rs`):**
   - Extends `TailArtifactManifest` with *(a) Verbatim Pending vs. Completed User Asks*, *(b) Active Plan/TODO State*, and *(c) Live Background Subagent Statuses + Lease TTLs* (`MiniMax Code`), and protects active control-state nodes from premature Deep-Cut stubbing.
3. **Analytical Ski-Rental `clear_thinking` Break-Even Controller (`lazysweep.rs` / `control.rs`):**
   - Exact zero-constant crossover $R_{\text{old}} > \frac{1-\rho}{\rho H_{\text{rem}}} S_{\text{suffix}}$ (GLM-4.7–5.4 / MiniMax / Qwen3.6) deciding whether to preserve thinking (`clear_thinking: false`) or flush at sweep break-even.

### Tier 2 — Genuinely New Zero-LLM Pure-Math & Algorithmic Layers (ADAPT)
4. **`EngramPhraseIndex` — $O(1)$ Conditional Memory & Static Boilerplate Offloading (`DeepSeek Engram` `2601.07372`):**
   - Surjective NFKC/case/whitespace canonicalizer $\mathcal{P}$ + $K$-head odd-multiplier prime-modulo bigram/trigram table mapping compound error signatures, multi-token entities, and recurring Zipfian boilerplate in $O(1)$, gated by zero-parameter Beta-centered cosine collision/polysemy gate $\alpha_t = \sigma((\hat{q}^\top \hat{k} - \tau_{\text{beta}})/\tau_{\text{beta}})$.
5. **CSA2 3-Mode Cross-Turn Retrieval (`Full` / `Reindex` / `Reuse`) + DSA Noise-Rectified ReLU Multi-Subspace Scorer & Online Detached KL Calibration (`DeepSeek V4.1-Flash` `2609.19969` & `DSA` `2512.02556`):**
   - Intra-subgoal tool loops hit `Reuse` (sub-ms CPU + 100% prefix stability under 50:1 cache discounts!); Stage-1 WardTree head weights $w_{t,j}$ self-calibrate every turn against Stage-2 exact BM25+PPR+CELF via 1-step online mirror descent on $D_{\text{KL}}(p_{t,S_t} \parallel \operatorname{Softmax}(I_{t,S_t}))$, augmented with **MSA2 exp-free Max-Max sub-block bounds** (`2612.07395`), **NSA half-stride shadow sketches** ($d=l/2$, `2502.11089`), and **V4 HCA Always-On Ultra-Compressed Global Backbone** (`2606.19348`).
6. **Zero-LLM Markovian State Reset (`MaterializeMode::MarkovReset`) + Two-Scale Range Folding (`Granular` vs `Deep`) + Ordered S1–S5 Hard-Budget Ladder (`Tongyi IterResearch` / `AgentFold` / `DeepSeek-V3.2` / `Qwen-Agent`):**
   - Adds a 5th Deep-Cut Regime ("Branch-Exhaustion Markovian Reset") compiling a deterministic zero-LLM state capsule from SSA + `DecisionLedger` + `ContractLattice` + Host Backstops + `MerkleStore`, plus explicit `FoldScale::Granular` vs `FoldScale::Deep` choices inside Goldilocks CELF.
7. **Tree-MSA Heavy-Path-First Prefix Linearization + Quantitative Subagent Split Gate (`MiniMax M4` `2612.11484` & `mcode-stack`):**
   - $O(|V|)$ Heavy-Light DFS ordering (`heavy_path_order`) on branched DAGs/subagent batches to maximize contiguous KV page sharing, plus `SubagentCoordinator::evaluate_split_gate` rejecting subagent fan-out when fragmentation/re-prefill tax exceeds workbench relief.
8. **Statistical Memory Utility Pruning, Cross-Segment Credit Attribution, Skip-Observation BOCPD & Twilight Nucleus Cap (`ReMe` `2512.10696`, `CompactionRL` `2607.05378`, `SAO` `2607.07508`, `Twilight` `2502.02770`, `CAKE` `2503.12491`):**
   - Beta-Binomial / Sequential E-Value utility pruning on `DecisionLedger` & `ResolvedLesson`; discounted cross-segment blame $\gamma^{\Delta\text{seg}}$ from post-fold `R_unfold`/`TestFail` back to `EXP3`/TOIN; parallel assistant-action-only Skip-Observation BOCPD; sort-free binary-search Top-$p$ nucleus soft-cap in Goldilocks; `[[wikilink]]` graph edges in `okf.rs`; and `EXP3-IX` clipped importance weights (`MiniMax-M1` CISPO analogue).
9. **Pre-API Action/Stream/Marathon-Thinking Loop Guards & Cache-Safe Multimodal Frame Tiering (`qwen-code`, `MiniMax-M1`, `GLM-5.4`, `Open-AutoGLM`, `Agent-R`):**
   - $O(1)$ Floyd/Brent $k$-cycle tool-call detector + streaming Rabin-Karp / LZ77-collapse / logprob saturation E-Detector + GLM-5.4 marathon-thinking / thinking-to-tool dropped-prefix guard + `lowest_clean_ancestor` rewind advisor + Zone-3/LazySweep-aligned `MediaAttachment` tiering (solving Open-AutoGLM's per-turn KV bust!).

### Tier 3 — Explicitly REJECTED (Violates LATTICE Axioms or Out of Layer Scope)
- **LLM/SLM Summarizers & Neural Compressors:** `qwen-code` LLM `<state_snapshot>`, `minimax-code` LLM 8-section checkpoint, `Mini-Agent` `summarize_messages`, `ReMe` LLM distillation, `QwenLong-CPRS`, `DeepSeek-OCR` / `OCR-2` VLMs, `Remory`.
- **Weight-Level RL & Attention/GPU/Cluster Kernels:** `CISPO`, `ReSum-GRPO`, `IterResearch EAPO`, `CompactionRL` PPO weights, `SAO` critic, `AgentRL`/`slime`, `Gated DeltaNet`/`Lightning Attention`/`DSA`/`NSA`/`MSA`/`MSA2`/`mHC` GPU kernels, `FlashMLA`/`3FS`/`MFlashKV`/`DualPath`/`HiSparse` CUDA kernels.
- **Hardcoded Thresholds & Naive Eviction:** `256 KiB` / `5 rounds` / `95%` / `token_limit=80000`, `PureLRU` (MFlashKV), naive per-turn in-place screenshot deletion (`Open-AutoGLM`), embedded QuickJS VM or external MySQL orchestrator (`OpenAgentCore`).
