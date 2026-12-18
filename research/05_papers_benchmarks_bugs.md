# Empirical Foundations of AI Agent Context Management (2023–2026): Academic Papers, Benchmarks, and Real-World Failure-Mode Catalog

> **Scope:** Quantitative synthesis of long-context degradation studies, agent context management & compression papers (2023–2026), inference-level KV eviction vs. harness-level context management, a structured taxonomy of production harness bugs & pathologies, and an evaluation blueprint for benchmarking context architectures.

---

## Executive Synthesis: The Empirical Law of Context Engineering

Empirical evidence from 2023–2026 converges on a single architectural law: **agent context quality follows an inverted-U curve bounded by Context Rot on the high end and Information Starvation on the low end.**

- **Too High (Context Bloat / Rot):** Advertised context windows (128K–2M tokens) vastly exceed *effective* context windows (**2K–32K tokens** on non-lexical reasoning tasks). Even under **perfect retrieval**, sheer input length degrades reasoning by **13.9%–85%** (Du et al., 2025). Expanding tool catalogs from 1 to 20+ tools drops function-calling accuracy from **95%+ to 65%–78%**, with **60%–75%** of errors being parameter mismatches. In multi-turn settings, LLMs lose **39%** average performance due to a **+112% spike in unreliability** (Laban et al., 2025). Meanwhile, in agent loops with **~100:1 input-to-output token ratios** (Manus, 2025), raw history retention explodes cost and latency.
- **Too Low (Over-Compression / Starvation):** Naive truncation and aggressive LLM summarization induce **brevity bias and context collapse** across repeated rewrites (ACE, 2025), destroy code syntax and schemas (perplexity token dropping), strip exact file paths/diffs (Factory.ai artifact tracking scores **2.19–2.45 / 5.0**), erase error evidence (triggering blind retry loops), and paradoxically **lengthen trajectories by ~15%** by smoothing over failure signals (JetBrains Research, 2025).
- **The Simplicity Baseline:** On SWE-bench Verified, simple rolling-window **observation masking** cuts cost by **>50%** ($1.29 → $0.61/task) while slightly **outperforming** complex LLM summarization (54.8% vs. 53.8% solve rate; Lindenbauer et al., 2025). Any complex compression or memory mechanism must empirically beat observation masking + append-only KV-cache prefix discipline on *cost per solved task*, *solve rate*, and *protocol zero-crash rate*.

---

## 1. The "Too High vs. Too Low" Context Problem: Empirical Evidence

### 1.1 Effective Context Window ≪ Nominal Context Window ("Too High")

Across seven foundational empirical evaluations (2023–2025), every frontier and open-weight model exhibits severe degradation well below its advertised context limit:

| Study / Benchmark | Venue & Citation | Scale & Setup | Key Quantitative Findings |
| :--- | :--- | :--- | :--- |
| **Lost in the Middle** | Liu et al., TACL 2024 ([arXiv:2307.03172](https://arxiv.org/abs/2307.03172)) | Multi-doc QA with 20 documents (~4K tokens; 1 gold + 19 distractors) | Strong U-shaped positional bias. **GPT-3.5-Turbo** drops from **75.8%** (1st pos) to **53.8%** (middle pos) — **below its 56.1% closed-book baseline** — recovering to ~63%–65% at the 20th pos. Claude-1.3 shows the same asymmetric U-curve. |
| **RULER** | Hsieh et al. (NVIDIA), COLM 2024 ([arXiv:2404.06654](https://arxiv.org/abs/2404.06654)) | 17 models across 13 synthetic tasks (multi-needle, variable tracking, aggregation, QA) | Uses Llama-2 7B at 4K (**85.6%**) as effective-length cutoff. Although nearly all tested models claimed **32K+** windows, **only ~half** maintained satisfactory performance at 32K. |
| **BABILong** | Kuratov et al. (AIRI / MIPT), NeurIPS 2024 ([arXiv:2406.10149](https://arxiv.org/abs/2406.10149)) | Multi-hop bAbI reasoning embedded inside PG19 books (0K to 10M tokens) | Frontier 128K models (GPT-4 / GPT-4o) effectively utilize only **10%–20%** of their nominal window for multi-hop reasoning. Standard RAG caps near **~60%** on single-fact lookup and fails on order-dependent multi-hop tasks. Recurrent Memory Transformers (RMT) extrapolate to 11M–50M tokens. |
| **LongBench v2** | Bai et al. (THUDM), 2024/2025 ([arXiv:2412.15204](https://arxiv.org/abs/2412.15204)) | 8K–2M word realistic multitasks requiring deep synthesis | Time-limited human experts (15 min) score **53.7%**. Direct-answering frontier models peak near **50.1%**; test-time CoT compute (**o1-preview**) reaches **57.7%**, showing raw window size alone does not yield deep comprehension. |
| **NoLiMa** | Modarressi et al. (LMU Munich / Adobe), 2025 ([arXiv:2502.05167](https://arxiv.org/abs/2502.05167)) | Long-context retrieval with literal lexical overlap removed; effective length = max length staying ≥85% of base score | **11 of 13 models claiming 128K+ drop below 50% of base score by 32K tokens.** Effective lengths: **GPT-4o** (128K→**8K**, 99.3%→69.7% at 32K), **GPT-4.1** (1M→**16K**, 97.0%→79.8% at 32K), **Gemini 1.5 Pro** (2M→**2K**), **Llama 3.3 70B** (128K→**2K**, 97.3%→42.7% at 32K), **Llama 3.1** (128K→**1K–2K**). |
| **Context Rot** | Hong, Troynikov, Huber (Chroma), July 2025 ([Chroma Report](https://research.trychroma.com/context-rot)) | 18 frontier/open models (GPT-4.1, Claude 4, Gemini 2.5, Qwen3); **~195,000 API calls** across NIAH variants, LongMemEval, Repeated Words | **Universal degradation across all 18 models.** Extended retrieval drops **20%–50%** from 10K to 100K+ tokens; semantic matching degrades far faster than lexical lookup; even **1 topically related distractor** lowers accuracy. Failure styles diverge: Claude abstains conservatively, GPT hallucinates confidently, Gemini/Qwen lose structural output coherence. |
| **Context Length Alone Hurts LLM Performance Despite Perfect Retrieval** | Du et al., EMNLP 2025 ([arXiv:2510.05381](https://arxiv.org/abs/2510.05381)) | 5 open/closed LLMs on math, coding, QA under controlled length & attention masking | Accuracy drops **13.9% to 85%** purely as input length increases — **even under 100% perfect retrieval**, even when distractors are replaced by whitespace, and **even when attention to irrelevant tokens is masked out**. Reciting retrieved evidence into recent output restores short-context behavior (up to **+4%** on RULER for GPT-4o). |

#### Fine-Grained Degradation Curve Example (NoLiMa Table 3, [arXiv:2502.05167](https://arxiv.org/abs/2502.05167))

| Model | Claimed Window | Base (<1K) | 1K | 2K | 4K | 8K | 16K | 32K | Effective Length (≥85% Base) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-4o** | 128K | 99.3% | 98.1% | 98.0% | 95.7% | 89.2% | 81.6% | 69.7% | **8K** (6.25% of claimed) |
| **GPT-4.1** | 1M | 97.0% | ~95.2% | — | ~91.7% | 87.5% | 84.9% | 79.8% | **16K** (1.6% of claimed) |
| **Llama 3.3 70B** | 128K | 97.3% | 94.2% | 87.4% | 81.5% | — | 59.5% | 42.7% | **2K** (1.56% of claimed) |
| **Gemini 1.5 Pro** | 2M | High | — | Cutoff | — | — | — | ~48%–52% | **2K** (0.1% of claimed) |

---

### 1.2 Instruction-Following, Multi-Turn Coherence, and Tool-Use Precision Degradation

Long contexts do not merely hurt fact retrieval; they actively erode **constraint adherence**, **multi-turn recovery**, and **tool-calling precision**:

1. **Multi-Turn Collapse ("LLMs Get Lost in Multi-Turn Conversation")** — Laban, Hayashi, Zhou, Neville, 2025 ([arXiv:2505.06120](https://arxiv.org/abs/2505.06120)):
   - Across **>200,000 simulated conversations** and **15 LLMs** (math, code, SQL, data-to-text, tool use), moving from single-turn fully-specified prompts to multi-turn underspecified prompts causes an **average performance drop of 39%**.
   - Decomposition reveals only a minor **~15% drop in aptitude**, overshadowed by a **+112% surge in unreliability** (best-case vs. worst-case trajectory variance). Models make premature assumptions early, anchor strongly to their own prior outputs, and fail to recover once a wrong turn enters context.
2. **Instruction Capacity & Constraint Decay** — **LIFBench** ([arXiv:2411.07037](https://arxiv.org/abs/2411.07037)) and **IFScale** ([arXiv:2507.11538](https://arxiv.org/abs/2507.11538)):
   - Scaling simultaneous constraints (up to 500 rules in IFScale) produces threshold, linear, or exponential adherence decay accompanied by primacy bias (early rules obeyed, mid/late rules dropped).
   - Long reasoning traces (LRMs) also introduce adherence drift where extended chain-of-thought crowds out formatting/policy constraints.
3. **Tool-Catalog & Tool-Output Bloat** — **LongFuncEval** ([arXiv:2505.10570](https://arxiv.org/abs/2505.10570)), **MCPVerse** ([arXiv:2508.16260](https://arxiv.org/abs/2508.16260), 550+ tools / >140K tokens), **MCP-Bench** ([arXiv:2508.20453](https://arxiv.org/abs/2508.20453)), and **MCP-Atlas** (Scale AI, 36 servers / 220 tools):
   - **Catalog scale:** Increasing available tool count drives **7%–85%** accuracy drops (LongFuncEval). Across function-calling suites, frontier accuracy falls from **95%+** (1 tool) → **85%–91%** (5 tools) → **65%–78%** (20+ tools), with **60%–75%** of failures being **parameter-mismatch errors** rather than selecting the wrong tool name.
   - **Verbose tool outputs:** Long tool responses degrade downstream synthesis/retrieval by **7%–91%**; multi-turn tool histories degrade accuracy by **13%–40%** (LongFuncEval).
4. **Conversational Long-Term Memory Decay** — **LongMemEval** (Wu et al., ICLR 2025, [arXiv:2410.10813](https://arxiv.org/abs/2410.10813)):
   - Frontier models and commercial chat assistants lose **~30% accuracy** when tracking facts, temporal changes, and knowledge updates across sustained multi-session timelines.

---

### 1.3 The "Too Low" Side: Over-Compression, Information Starvation, and Oscillation Loops

Aggressive truncation or blind summarization does *not* solve Context Rot — it replaces it with **Information Starvation** and secondary failure pathologies:

| Pathology | Empirical Source | Mechanism & Observed Consequence |
| :--- | :--- | :--- |
| **Brevity Bias & Context Collapse** | **ACE** (Stanford / UC Berkeley / SambaNova, [arXiv:2510.04618](https://arxiv.org/abs/2510.04618)) | Monolithic iterative rewriting causes LLMs to over-condense (*brevity bias*), stripping edge cases and domain specifics; repeated summary-of-summary rewrites progressively wash out operational fidelity (*context collapse*, analogous to model collapse). |
| **The Granularity Trap & Artifact Amnesia** | **Factory.ai** ([Evaluating Context Compression](https://factory.ai)) | Endpoints optimizing raw compression ratio (up to **98%+** token reduction) discard exact file paths, line numbers, error codes, and rejected approaches. Across all evaluated compressors (Factory 3.70, Anthropic 3.44, OpenAI 3.35 / 5.0), **artifact tracking scored lowest (2.19–2.45 / 5.0)**, causing agents to re-read files or repeat finished edits. |
| **Trajectory Elongation (+15% turns)** | **The Complexity Trap** (Lindenbauer et al., [arXiv:2508.21433](https://arxiv.org/abs/2508.21433)) | LLM summaries smooth away raw failure signals and negative environment feedback, acting as an optimistic distortion that causes agents to persist **~15% longer** down failing paths instead of failing fast. |
| **Error-Erasure Oscillation Loops** | **Manus** ([Context Engineering Blog](https://manus.im/blog)) | Erasing failed tool calls and stack traces to keep context "clean" removes the negative evidence needed to update beliefs; agents blindly regenerate the exact same failing call or strategy in loops. |
| **Syntax & Schema Destruction** | **LLMLingua / SWE-Pruner** ([arXiv:2310.05736](https://arxiv.org/abs/2310.05736); [arXiv:2601.16746](https://arxiv.org/abs/2601.16746)) | Statistical/perplexity token pruners trained on prose strip brackets, indentation, type signatures, and JSON argument names at high compression ratios (e.g., >3×–20×), breaking code edits and tool invocations. |
| **Redundant Tool Re-Reads** | Cline `#5790`, OpenHands `#7175`, Anthropic Context Engineering | Evicting active file content or working state forces the agent to re-issue `read_file` / `grep` calls, burning extra turns, breaking KV-cache prefixes, and re-inflating context back to the compaction threshold. |

**Architectural Implication:** Context management cannot be a scalar compression knob. It requires **structured, typed state stratification** (preserving lossless invariants, artifact pointers, and failure evidence while shedding high-volume raw observations) operating within a model's empirically validated effective context band.

---

## 2. Key Academic Papers on Agent Context Management & Compression (2023–2026)

### 2.1 Comparative Landscape Matrix

| Paper / System | Authors & Venue | Citation | Core Mechanism | Headline Quantitative Results | Key Limitation / Caveat |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **The Complexity Trap** (Observation Masking vs. LLM Summarization) | Lindenbauer, Slinko, Felder, Bogomolov, Zharov (JetBrains / TUM), NeurIPS 2025 DL4C | [arXiv:2508.21433](https://arxiv.org/abs/2508.21433) | Rolling window keeping recent turns; older tool observations replaced with placeholder text | **SWE-bench Verified** (Qwen3-Coder 480B): Keep-All **53.4% / $1.29**; LLM Summary **53.8% / $0.64**; Observation Masking **54.8% / $0.61** (>50% cheaper, higher solve rate). Summarization elongates trajectories **~15%**. Hybrid cuts cost up to **~60%**. | Masking earlier turns in-place can invalidate server-side prefix KV caches unless aligned with cache checkpoints; loses raw detail if old observation becomes relevant later without external disk pointer. |
| **Context-Folding / FoldAgent** | Sun, Lu, Ling, Liu, Yao, Yang, Chen (ByteDance / CMU / Stanford), ICML | [arXiv:2510.11967](https://arxiv.org/abs/2510.11967) | Procedural `branch` into sub-trajectory & `return` folding noisy intermediate steps into concise outcome; RL via **FoldGRPO / FoldPO** | Up to **10× smaller active working context** while matching/exceeding long-horizon baselines on SWE-bench & BrowseComp. | Requires RL post-training (FoldGRPO) for optimal branch/fold policy; fold boundaries still risk dropping unpredicted details needed later. |
| **AgentFold** | Ye, Zhang, Li et al. (Alibaba), ICLR | [arXiv:2510.24699](https://arxiv.org/abs/2510.24699) | Proactive per-turn multi-scale folding (*granular condensation* vs. *deep consolidation*) | `AgentFold-30B-A3B` achieves **36.2%** BrowseComp, **47.3%** BrowseComp-ZH, holding active context to **~7K tokens after 100 turns** (scales to 500 turns). | Mutating workspace every turn destroys provider prefix KV caches (high prefill cost per turn if served via cached commercial APIs). |
| **ACON** (Adaptive Context Optimization) | Kang, Chen, Han, Inan, Wutschitz, Chen, Sim, Rajmohan (Microsoft Research), ICML | [arXiv:2510.00615](https://arxiv.org/abs/2510.00615) | Contrastive failure analysis optimizes natural-language compression guidelines; distills compressor to small open model | **26%–54%** peak token reduction (AppWorld, OfficeBench, Multi-obj QA); **>95%** accuracy retained after distillation; boosts small-model agents up to **+46%**. | Needs offline contrastive trajectory calibration per domain/benchmark; still relies on lossy summarization guidelines. |
| **Focus** (Active Context Compression) | Nikhil Verma, Jan 2026 | [arXiv:2601.07190](https://arxiv.org/abs/2601.07190) | Slime-mold-inspired autonomous agent primitives (`start_focus` / `complete_focus`) consolidating into persistent Knowledge block and pruning dead ends | **SWE-bench Lite** (Claude Haiku): **22.7%** avg token reduction (up to **57%** peak per task) at identical accuracy. | Relies on base model discipline to invoke focus boundaries accurately; overhead of extra tool calls on short tasks. |
| **Recursive Language Models (RLM)** | Alex L. Zhang, Tim Kraska, Omar Khattab (MIT CSAIL), NeurIPS | [arXiv:2512.24601](https://arxiv.org/abs/2512.24601) | Offloads huge input into external Python REPL variable; model symbolically slices, queries, and recursively invokes itself / sub-models | Handles inputs **100× beyond native window**. RLM (GPT-5) beats compaction by median **+26%**, CodeAct+sub-calls by **+130%**, Claude Code by **+13%** at comparable/lower cost. **RLM-Qwen3-8B** beats base by **+28.3%**. | Requires sandboxed code-execution REPL; recursive sub-calls increase wall-clock latency unless parallelized; best suited for massive read/synthesis corpora. |
| **SWE-Pruner** (+ Pro) | Wang, Shi, Yang, Zhang, He, Lian, Chen, Ye, Cai, Gu, Jan 2026 | [arXiv:2601.16746](https://arxiv.org/abs/2601.16746) | Task-aware **0.6B neural skimmer** + CRF head scoring code lines against explicit agent goal hints | **23%–54%** token reduction on SWE-bench Verified (maintaining/improving resolve rate); ~40% total token cut & **20.2%** fewer rounds on real agents; **14.84×** on LongCodeQA. **Pro** saves 39% tokens & lifts MiMo-V2-Flash **+3.8%**. | Requires hosting/running auxiliary 0.6B skimmer (or white-box hidden states for Pro); specialized to line-structured code. |
| **ReSum** | Wu, Li, Zhao et al. (Alibaba Tongyi / CUHK / HKUST / PSU), 2025 | [arXiv:2509.13313](https://arxiv.org/abs/2509.13313) | Periodic summarization of search trajectory into compact reasoning state (summarize-then-continue); **ReSum-GRPO** RL | Significant accuracy gains over ReAct baselines on long-horizon web search without exhausting context budget. | Designed around periodic hard reset/continue cycles; summary errors still propagate across segments. |
| **MemAgent** | Yu et al. (ByteDance), ICLR Oral | [arXiv:2507.02259](https://arxiv.org/abs/2507.02259) | Reads ultra-long inputs in segments; RL-optimized overwrite of fixed-size working memory (multi-conv DAPO) | Trained on **32K** window, extrapolates to **3.5M-token QA** with **<5% performance loss**. | Primarily validated on document QA / sequential reading rather than arbitrary interactive tool/code mutation environments. |
| **ACE** (Agentic Context Engineering) | Stanford / UC Berkeley / SambaNova, Oct 2025 | [arXiv:2510.04618](https://arxiv.org/abs/2510.04618) | Evolving structured playbook (Generator–Reflector–Curator) with **incremental delta updates** instead of monolithic rewrites | Structurally prevents *brevity bias* and *context collapse*; improves agentic & domain benchmarks over monolithic prompt optimizers. | Requires curation pipeline to prevent playbook bloat over very long lifetimes. |
| **A-MEM** | Xu et al., Feb 2025 | [arXiv:2502.12110](https://arxiv.org/abs/2502.12110) | Zettelkasten self-evolving memory graph (dynamic indexing, tags, semantic links, retroactive memory updates) | Outperforms static vector RAG on long-horizon multi-session recall & associative tasks. | Higher write-time LLM overhead (linking & evolving existing nodes on each memory ingestion). |
| **HippoRAG & HippoRAG 2** | Gutiérrez et al., NeurIPS 2024 / Feb 2025 | [arXiv:2405.14831](https://arxiv.org/abs/2405.14831); [arXiv:2502.14802](https://arxiv.org/abs/2502.14802) | Neurobiological hippocampal indexing: LLM-extracted KG + Personalized PageRank (PPR); v2 adds dual passage-phrase nodes | Major gains in multi-hop associative recall and non-parametric continual learning over dense RAG. | KG extraction cost and latency at index time; schema noise on rapidly mutating codebases. |
| **MemGPT** | Packer et al. (UC Berkeley), 2023 | [arXiv:2310.08560](https://arxiv.org/abs/2310.08560) | OS-inspired virtual context management paging between main context ("RAM") and external recall/archival ("disk") | Pioneered unbounded conversational/document sessions via agent-invoked memory tools. | Relies heavily on agent proactively choosing to page/retrieve; high tool-call churn under naive policies. |
| **LLMLingua / LongLLMLingua / LLMLingua-2** | Jiang et al. (EMNLP 2023 / ACL 2024); Pan et al. (ACL 2024) | [2310.05736](https://arxiv.org/abs/2310.05736); [2310.06839](https://arxiv.org/abs/2310.06839); [2403.12968](https://arxiv.org/abs/2403.12968) | Coarse-to-fine perplexity pruning (v1/Long) or distilled bidirectional encoder token classification (v2) | Up to **20× compression** on natural language prompts/RAG passages with minimal accuracy loss on prose QA. | Breaks code syntax, indentation, JSON schemas, and structured agent state above ~1.5×–3×; not KV-cache friendly across turns. |
| **Selective Context** | Li et al., EMNLP 2023 | [arXiv:2310.06201](https://arxiv.org/abs/2310.06201) ([2304.12102](https://arxiv.org/abs/2304.12102)) | Training-free pruning of lexical units with low self-information | Cuts prompt redundancy & inference latency without modifying target LLM. | Same fragility on code/structured tool outputs; query-agnostic in base form. |

#### Emerging 2025–2026 Frontier Variants Worth Tracking
- **FocusAgent** ([arXiv:2510.03204](https://arxiv.org/abs/2510.03204), TMLR): Uses a lightweight goal-guided LLM retriever to prune noisy web accessibility trees (AxTrees) by **>50%** on WebArena/WorkArena while increasing prompt-injection resilience.
- **ContextCurator** (*Escaping the Context Bottleneck*, [arXiv:2604.11462](https://arxiv.org/abs/2604.11462)): Decouples an RL-trained lightweight curation policy (*ContextCurator*) from a frozen frontier *TaskExecutor*, pruning environmental noise while preserving sparse "reasoning anchors."
- **Coca-Cola** (*Tools Need Not Speak in Text*, [arXiv:2611.06500](https://arxiv.org/abs/2611.06500)): Encodes verbose tool outputs directly into continuous latent tokens fed into the LLM's input embedding space, cutting token usage by up to **89%** (requires white-box model access).
- **Anthropic Native Context Editing + Memory Tool** (Sept 2025, [Anthropic Engineering](https://anthropic.com/engineering/effective-context-engineering-for-ai-agents)): Server-side `clear_tool_uses_20250919` reduces token consumption by **84%** over 100-turn web-search workflows; combining context editing with file-backed `memory_20250818` improves agentic task performance by **+39%** over baseline (**+29%** from context editing alone).

---

### 2.2 Critical Distinction: Inference-Level KV-Cache Eviction vs. Harness-Level Context Management

A recurring conceptual error in agent design is conflating **inference-engine KV-cache compression** with **agent harness context management**. They operate at completely different layers of the stack and can actively fight each other if misaligned.

#### Inference-Level KV-Cache Eviction Algorithms

| Method | Authors & Citation | Eviction Policy | Strength | Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **StreamingLLM** | Xiao et al., ICLR 2024 ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453)) | Retains initial **Attention Sinks** (first few tokens) + local sliding window | Infinite streaming stability without fine-tuning | Discards all middle tokens; fails long-range retrieval/reasoning |
| **H₂O (Heavy-Hitter Oracle)** | Zhang et al., NeurIPS 2023 ([arXiv:2306.14048](https://arxiv.org/abs/2306.14048)) | Retains recent tokens + cumulative power-law "Heavy Hitters" | Dynamic drop-in VRAM savings with strong theoretical grounding | Uniform budget across all Transformer layers prunes critical lower-layer tokens |
| **SnapKV** | Li et al., NeurIPS 2024 ([arXiv:2404.14469](https://arxiv.org/abs/2404.14469)) | Observation-window attention voting + pooling/clustering before generation | Captures query-relevant semantic clusters better than raw frequency | Prefill profiling/clustering overhead; tuned for single-turn prompt→generation |
| **PyramidKV** | Cai et al., 2024 ([arXiv:2406.02069](https://arxiv.org/abs/2406.02069)) | Layer-adaptive **pyramidal funneling** (large KV cache in lower syntax layers, tiny in upper semantic layers) | Best accuracy-to-VRAM ratio under tight memory budgets | Requires per-layer budget tuning inside custom inference engines |

#### Why KV-Cache Eviction Cannot Substitute for Harness Context Management (and Vice Versa)

| Dimension | Inference-Level KV Eviction (H₂O / SnapKV / PyramidKV) | Harness-Level Context Management (Masking / Folding / Offloading / Compaction) |
| :--- | :--- | :--- |
| **Execution Layer** | GPU VRAM tensor states inside model server (vLLM, SGLang, TensorRT-LLM) | Logical message array, tool manifest, filesystem pointers, and memory store in agent runtime |
| **API Availability** | **Unavailable** to closed/API model consumers (Anthropic, OpenAI, Gemini); requires self-hosted weights | **Model-agnostic**; works across all commercial APIs and local engines |
| **Economic Impact** | Reduces GPU VRAM footprint & decode memory bandwidth | Directly controls **billed API input tokens**, **TTFT prefill**, and **prefix cache hit rate** |
| **Semantic Awareness** | Pure attention-score geometry; blind to stale file edits, superseded plans, or tool-schema contradictions | Understands artifact lifecycle, file hashes/versions, protocol pairs (`tool_use`/`tool_result`), and task invariants |
| **Interaction Hazard** | — | **Prefix Busting:** Harness strategies that mutate earlier turns in-place (e.g., per-turn observation masking or per-turn AgentFold rewriting) **destroy server-side prefix KV caches** on every turn, turning a 10× cheaper cached read ($0.30/MTok) into a full-price uncached prefill ($3.00/MTok)! |

> **Design Rule:** Harness-level context management MUST be **prefix-cache-aware** — preferring strictly append-only transcripts between explicit, amortized compaction/masking epochs (or using provider-native cache-preserving context-editing APIs) rather than mutating historical messages on every single turn.

---

## 3. Comprehensive Catalog of Real-World Agent Context Bugs & Pathologies

Every failure mode below has been repeatedly observed in production coding/research agents (**Claude Code, Codex CLI, Cline, Roo Code, Cursor, OpenHands, LangGraph, Manus, AutoGen/CrewAI**).

### Category A: Protocol & Structural Bugs (Hard Crashes / HTTP 400s)

| ID | Failure Mode | Root Cause & Trigger | Real-World Sightings & Error Signatures | Structural Prevention |
| :--- | :--- | :--- | :--- | :--- |
| **A1** | **Orphaned `tool_use` / `tool_result` Pairs** | Sliding-window slicing, compaction, or user interruption (`Esc`/timeout/subagent crash) drops an assistant `tool_use` while keeping the subsequent user `tool_result` (or vice versa). | **Claude Code, Cline, OpenHands, LangGraph** (`MessagesState` slicing). HTTP 400: `"tool_use ids were found without tool_result blocks immediately after"` or `"tool_result block references a tool_use id that does not exist"`. | Model turns as **atomic transaction units** `(assistant_turn + all_matching_tool_results)`. Never slice inside an atomic unit. Enforce an $O(n)$ pre-flight structural invariant validator before every API dispatch. |
| **A2** | **Extended-Thinking Block Signature / Prefix-Binding Violation** | Compaction, truncation, or sanitizer mutates, reorders, or strips immutable `thinking` / `redacted_thinking` blocks, or edits prefix messages/tools to which cryptographic thinking signatures are bound. | **Claude Code, GitHub Copilot Chat, Claude Agent SDK**. HTTP 400: `"Invalid signature in thinking block"`, `"The block is bound to a different conversation"`, `"thinking or redacted_thinking blocks in the latest assistant message cannot be modified"`. | Treat provider-signed reasoning blocks as **immutable opaque blobs**. Strip thinking blocks cleanly only at full-epoch compaction boundaries (or opt into provider `prefix_mismatch_behavior: "drop_block"` where supported). |
| **A3** | **Role Alternation Violations** | Dropping a failed assistant turn, rejected tool call, or inserting a summary message creates consecutive `user` or `assistant` messages. | **Anthropic Messages API / strict chat templates**. HTTP 400: `"messages: roles must alternate between 'user' and 'assistant', but found multiple 'user' roles in a row"`. | Canonicalize the rendered message array in a dedicated **Protocol Adapter** layer that merges adjacent same-role blocks and verifies strict role grammar per target provider. |
| **A4** | **Malformed UTF-8 / Surrogates / Broken JSON-XML After Naive Slicing** | Naive byte or UTF-16 char slicing (`text[:N]`) cuts mid-codepoint (multi-byte emoji/CJK), leaves orphaned UTF-16 surrogates (`U+D800`–`U+DFFF`), or severs closing JSON braces / XML tags in tool stdout. | **Claude Code, CLI harnesses, Bash stdout truncation**. HTTP 400: `"The request body is not valid JSON: str is not valid UTF-8: surrogates not allowed"`. | Truncate strictly on **grapheme/UTF-8 scalar boundaries** with surrogate sanitization (`errors='replace'`), line-aware head+tail truncation, and structural envelope escaping so tool output can never break outer tags. |
| **A5** | **Parallel Tool-Call Race Conditions** | Concurrent tool execution resolves parameters asynchronously (`undefined` paths) or appends `tool_result` blocks out of order / partially when one branch errors. | **Multi-tool coding harnesses & MCP clients**. HTTP 400 / malformed JSON payloads / missing `tool_use_id` mappings. | Use a barrier join collecting deterministic `tool_result` arrays ordered identically to `tool_use` IDs, generating explicit error `tool_result` stubs for cancelled/timed-out calls. |

---

### Category B: Cache & Economic Bugs (Silent 5×–10× Cost & Latency Blowups)

In production agents, **input-to-output token ratios average ~100:1** (Manus, 2025), and cached input tokens are up to **10× cheaper** than uncached prefill (e.g., $0.30 vs. $3.00/MTok). Silent cache misses do not throw errors — they quietly incinerate budgets and degrade TTFT.

| ID | Failure Mode | Root Cause & Trigger | Real-World Evidence | Structural Prevention |
| :--- | :--- | :--- | :--- | :--- |
| **B1** | **Dynamic Prefix Pollution (Timestamps / UUIDs / Volatility)** | Injecting `Current Time: HH:MM:SS`, request IDs, git branch status, or volatile counters into the system prompt invalidates the KV cache from token 0 on every turn. | **Manus** ("Context Engineering for AI Agents"): single changing timestamp at top of prompt drops cache hit rate to **0%**, spiking cost ~10×. | Enforce a **Static Immutable Prefix Zone** (tools + system instructions) with zero dynamic interpolation. Place timestamps/volatile state exclusively in a tail ephemeral user/system-reminder block. |
| **B2** | **In-Place Mutation of Historical Messages** | Running observation masking or per-turn rewriting directly on turn $t-k$ mutates token prefix $0 \dots T_{t-k}$, busting the cached prefix for turns $t-k \dots t$ on **every single turn**. | Common pitfall when naively implementing SWE-agent observation masking or AgentFold against commercial cached APIs. | Use **Epoch-Based / Checkpoint-Aligned Compaction** (keep transcript strictly append-only during an epoch to achieve 90%+ cache hit rate; compact/mask in batches at explicit hysteresis thresholds, or use server-side cache-preserving edits). |
| **B3** | **Non-Deterministic Tool Ordering & JSON Key Serialization** | Iterating unordered maps/sets (`dict`, Go maps, hash sets) or calling `json.dumps` without `sort_keys=True` produces semantically identical but byte-different prefixes across turns. | Production harnesses (LangChain, Hermes, OpenCode, custom MCP loops); `cache_read_input_tokens` drops to 0. | Freeze canonical alphabetically sorted tool manifests at session init; enforce deterministic canonical JSON serialization (`sort_keys=True`) across all prompt layers; verify prefix SHA-256 stability in CI & runtime telemetry. |
| **B4** | **Mid-Session MCP Tool Schema Hot-Swapping** | Dynamically mounting/unmounting MCP tools or filtering the tool array per turn mutates the `tools` block, which sits **first** in provider prefix order (`tools → system → messages`). | **MCP-heavy harnesses** & dynamic tool-pruning frameworks. | Keep top-level tool schemas static across an epoch. Use **state-machine logit/choice masking** (Manus) or a **single stable meta-tool / lazy-load tool router** instead of mutating the root tool array mid-session. |
| **B5** | **Dynamic Memory / RAG Injection into System Prompt** | Refreshing retrieved memories or workspace rules inside the system prompt every turn invalidates the entire conversation cache below it. | Custom RAG-agent harnesses & IDE rule loaders. | Append retrieved context as **versioned tail messages** (or isolated memory tool results), keeping the prefix strictly invariant. |

---

### Category C: Compression & Memory Bugs (State Corruption & Death Spirals)

| ID | Failure Mode | Root Cause & Trigger | Real-World Evidence | Structural Prevention |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | **Compaction Amnesia & Granularity Loss** | Narrative LLM summarization drops exact file paths, line numbers, symbol names, compiler error codes, active user constraints, and already-rejected dead ends. | **Factory.ai**: artifact tracking averages **2.19–2.45 / 5.0** across Factory, Anthropic, OpenAI. **Cline `#5790`**: post-160K compaction causes agent to forget completed tasks and redo them. | Separate **Deterministic Structured State** (pinned invariants, active plan, git diff/file manifest, rejected hypotheses, exact error registry) from narrative prose; never let an LLM rewrite pinned invariants lossily. |
| **C2** | **Telephone-Game Drift ("Context Collapse")** | Repeatedly summarizing prior summaries (`S_1 → S_2 → S_3 ...`) progressively erodes specificity, inverts chronological causality, and washes out rules. | **ACE** ([arXiv:2510.04618](https://arxiv.org/abs/2510.04618)): identifies *brevity bias* & *context collapse*. **OpenHands `#7175`**: condenser drifts timeline backward, losing recent workspace state. | Use **Incremental Structured Delta Merging** (Factory.ai / ACE) over a canonical JSON/typed state object backed by an **immutable append-only event log on disk** — never summarize a summary verbatim. |
| **C3** | **Infinite Compaction Loop ("The Death Spiral")** | Post-compaction context (system prompt + tool schemas + pinned rules + summary + auto-reloaded files) still exceeds or immediately trips the compaction threshold, looping infinitely and burning quota. | **Claude Code `#6004`, `#51088`, `#9766`, `#22195`** (re-reading `.claude/rules/*` re-triggers compaction endlessly until `kill -9`); Codex CLI file-read compaction loop. | Enforce **Compaction Hysteresis & Monotonic Progress Guard**: verify `tokens_after <= target_budget * 0.65`, enforce a hard minimum-reclaim delta & cooldown/circuit-breaker, and reserve guaranteed headroom outside pinned static overhead. |
| **C4** | **Single-Turn Context Detonation (Catch-22 Overflow)** | One massive tool output (e.g., `cat` of minified bundle, huge `pytest` dump) exceeds the entire remaining window in a single turn; the subsequent compaction LLM call itself crashes with `400 prompt is too long`. | Observed across **Claude Code, Cline, OpenHands** when large logs/files bypass ingestion guards. | **Ingress Spill-to-Disk Gate:** Every tool output passes through a hard byte/token ingress cap *before* entering the message array. Oversized outputs are saved to content-addressed artifact files on disk and replaced in context by a bounded head+tail preview + file handle/search hint. |
| **C5** | **Premature Eviction / Miscalibrated Thresholds** | Hardcoded 200K assumptions on 1M models, heuristic overshoot firing compaction at 50%–55%, or unwired compaction triggers never firing until hard OOM crash. | **Cline `#14979`, `#10637`** (premature/silent compaction), **Cline `#14314`** (compaction never fires). | Derive budget ceilings dynamically from model capability registries + actual provider `usage.input_tokens` feedback from the previous response (self-calibrating token accounting). |
| **C6** | **Trajectory Elongation via Optimistic Summarization** | Summaries compress raw stack traces/failures into neutral prose ("attempted fix X"), erasing urgency and negative signal; agent keeps trying variations of a doomed approach. | **JetBrains Research** ([arXiv:2508.21433](https://arxiv.org/abs/2508.21433)): LLM summarization lengthens trajectories by **~15%** relative to observation masking. | Preserve an explicit **Failed-Attempts & Negative-Evidence Ledger** (exact error signatures + why each attempt failed) alongside observation masking. |

---

### Category D: Information & Attention Bugs (Silent Reasoning Degradation)

| ID | Failure Mode | Root Cause & Trigger | Real-World Evidence | Structural Prevention |
| :--- | :--- | :--- | :--- | :--- |
| **D1** | **The Error Duality: Context Poisoning vs. Error Erasure** | **Poisoning:** A hallucinated assumption or wrong plan enters working state/summary and gets echoed forever (Drew Breunig's *Pokémon* agent; Laban et al. `2505.06120` 39% multi-turn drop). **Erasure:** Conversely, deleting raw tool errors strips negative evidence and causes blind retry loops (Manus). | **Drew Breunig** ([How Long Contexts Fail](https://www.dbreunig.com)); **Laban et al.** ([arXiv:2505.06120](https://arxiv.org/abs/2505.06120)); **Manus** ("Keep the Wrong Stuff In"). | **Distinguish Verified Environment Errors from Unverified Agent Hypotheses.** Retain concise tool failure traces (especially recent ones) as grounded negative evidence, while tagging/invalidating superseded agent hypotheses and allowing explicit hypothesis rollback/branching. |
| **D2** | **Stale File Snapshots Contradicting Disk State (Context Clash)** | Append-only history preserves old `read_file` outputs after subsequent `edit_file` calls, external auto-formatters (Prettier/Black), or concurrent editors modify the file on disk. Model attends to stale code and generates failing `str_replace` diffs. | **Cline, Cursor, Claude Code, OpenHands** (`"File has been unexpectedly modified"`, `"Search block failed to match"`). Drew Breunig's *Context Clash*. | **Versioned Artifact Superseding:** Track `(path, content_hash, mtime)` for every read/edited file. On subsequent writes or external hash changes, mark prior full-file snapshots as `[SUPERSEDED by rev N — re-read or consult diff]` at the next compaction/masking boundary and validate file hashes before applying edits. |
| **D3** | **Context Distraction & Confusion (Log/Tool Noise)** | Verbose build logs, unpruned search results, and 20–200+ MCP tool definitions dilute attention away from instructions and trigger parameter hallucinations. | **LongFuncEval** ([arXiv:2505.10570](https://arxiv.org/abs/2505.10570)): 7%–91% drop on long tool outputs; 60%–75% parameter errors at 20+ tools. **Chroma Context Rot**: even 1 distractor lowers accuracy. | Combine **Ingress Output Filtering/Offloading**, **Task-Aware Code Skimming** (SWE-Pruner style / AST outlines), and **Deferred/Progressive Tool Loading** (keep active tool count ≤10–15 or route via search-tool). |
| **D4** | **Middle-Context Neglect & Pure Length Penalty** | Critical constraints or user specs drift into the middle of long trajectories where attention degrades; pure sequence length penalizes reasoning even without distractors. | **Lost in the Middle** ([arXiv:2307.03172](https://arxiv.org/abs/2307.03172)); **Du et al.** ([arXiv:2510.05381](https://arxiv.org/abs/2510.05381): 13.9%–85% length-alone drop). | **Recitation / Tail Anchor Pattern:** Periodically recite active plan/constraints/todo state at the tail (Manus `todo.md` recitation + Du et al. evidence recitation), and keep active working context inside the effective operating band (~32K–64K tokens for complex reasoning, even on 200K–1M models). |
| **D5** | **Token-Counting Mismatch** | Client estimates tokens with `chars/4` or OpenAI `tiktoken` (`cl100k_base`) for Claude/Gemini, or omits MCP tool schemas, image/PDF tiles, and extended thinking tokens. | `chars/4` and `tiktoken` undercount Claude payloads by **10%–20%** (**~14%+** on code); causes surprise `400 Prompt Token Count Exceeded`. | Use **Provider-Authoritative Token Accounting**: anchor exact baseline via last API response `usage.input_tokens` + `POST /v1/messages/count_tokens` before tight thresholds, and apply a **1.25× safety multiplier** on incremental local delta estimates (explicitly including tool schemas & multimodal budgets). |

---

### Category E: Multi-Agent & Subagent Bugs

Empirical evidence from **MAST** (*Why Do Multi-Agent LLM Systems Fail?*, Cemri et al., UC Berkeley, [arXiv:2503.13657](https://arxiv.org/abs/2503.13657) — 1,600+ traces across MetaGPT, ChatDev, Magentic-One, OpenManus), **Cognition** ("Don't Build Multi-Agents"), and **Anthropic** ("How we built our multi-agent research system") exposes sharp structural failure modes:

| ID | Failure Mode | Empirical Prevalence / Quantitative Cost | Root Cause | Structural Prevention |
| :--- | :--- | :--- | :--- | :--- |
| **E1** | **Context Fragmentation & Conflicting Implicit Decisions** | **MAST `FC2` (Inter-Agent Misalignment) = 32.35%** of all failures (Reasoning-Action Mismatch **13.2%**, Task Derailment **7.4%**, Wrong Assumptions **6.8%**, Ignoring Other Agents **1.9%**). | Parallel writers make incompatible architectural assumptions without shared decision traces (Cognition's Flappy Bird vs. Super Mario clash). | **Single-Writer, Multi-Reader Topology:** Restrict parallel subagents to **read-only exploration/verification** or strictly disjoint file ownership; pass an explicit shared decision/invariant contract; keep state mutations single-threaded or merge-gated. |
| **E2** | **Duplicated Discovery & Token Blowup** | **Anthropic Multi-Agent Research System**: **15×** tokens of chat, **4×** tokens of single-agent (token spend explains **80%** of BrowseComp variance). **MAST `FM-1.3` (Step Repetitions) = 15.7%** (largest single failure mode). | Subagents lack visibility into what parent/sibling agents already explored, re-reading the same repo files and web pages independently. | Maintain a **Shared Workspace Knowledge Index / Artifact Registry** (files already inspected, symbol summaries, search queries already run) passed by reference into subagent briefs. |
| **E3** | **Lossy Parent-Child Handoff & Information Withholding** | **MAST `FM-1.4` (Context Loss) = 2.8%**, **`FM-2.1` (Unexpected Resets) = 2.2%**, **`FM-2.4` (Information Withholding) = 0.85%**. | Free-form prose return messages omit exact file paths, line ranges, caveats, or raw evidence; parent cannot inspect child trace when something fails. | Enforce **Typed Structured Handoff Contracts** (`findings`, `evidence_pointers: [file:line]`, `unresolved_risks`, `full_trace_path`) so the parent gets a compact 1K–2K token summary with lossless drill-down pointers on disk. |
| **E4** | **Completion & Verification Blind Spots** | **MAST `FC3` (Task Verification) = 23.5%** (Incorrect Verification **9.1%**, No/Incomplete Verification **8.2%**, Premature Termination **6.2%**); **`FM-1.5` (Failure to recognize completion) = 12.4%**; **`FM-1.1` (Disobeying specs) = 11.8%**. | Verifier/parent evaluates summarized claims rather than live ground-truth workspace state/tests, or loses original spec constraints after handoffs. | Ground verification directly against **external ground truth** (executable tests, git diff, exit codes) and re-inject immutable original task specs into the verification prompt. |

---

## 4. How Benchmarks Evaluate Context Management

### 4.1 Benchmark Ecosystem Map

| Evaluation Category | Representative Benchmarks | What It Measures | Blind Spots / What It Misses |
| :--- | :--- | :--- | :--- |
| **Long-Context Retrieval & Reasoning** | **RULER** ([2404.06654](https://arxiv.org/abs/2404.06654)), **NoLiMa** ([2502.05167](https://arxiv.org/abs/2502.05167)), **BABILong** ([2406.10149](https://arxiv.org/abs/2406.10149)), **LongBench v2** ([2412.15204](https://arxiv.org/abs/2412.15204)), **OOLONG** (in RLM [2512.24601](https://arxiv.org/abs/2512.24601)) | Effective context length, non-lexical recall, multi-hop synthesis, pure length penalty | Static single-turn inputs; ignores interactive tool loops, mutating disk state, and KV-cache economics |
| **Multi-Turn & Long-Term Memory** | **LongMemEval** ([2410.10813](https://arxiv.org/abs/2410.10813)), **LoCoMo** ([2402.17753](https://arxiv.org/abs/2402.17753)), **MemoryAgentBench** ([2507.05257](https://arxiv.org/abs/2507.05257)), **Lost in Multi-Turn** ([2505.06120](https://arxiv.org/abs/2505.06120)) | Multi-session recall, temporal updates, conflict resolution / selective forgetting, multi-turn recovery | Primarily dialogue/QA; limited code/diff artifact tracking and tool protocol invariants |
| **Long-Horizon Agentic Coding & Web** | **SWE-bench Verified / Lite**, **BrowseComp / BrowseComp-Plus**, **AppWorld**, **OfficeBench** | End-to-end task solve rate over 30–500 turns, trajectory cost, turns to resolve | Coarse binary pass/fail hides *why* a context strategy failed (starvation vs. rot vs. cache busting) |
| **Tool Scaling & Instruction Density** | **LongFuncEval** ([2505.10570](https://arxiv.org/abs/2505.10570)), **MCPVerse** ([2508.16260](https://arxiv.org/abs/2508.16260)), **MCP-Bench** ([2508.20453](https://arxiv.org/abs/2508.20453)), **MCP-Atlas**, **LIFBench** ([2411.07037](https://arxiv.org/abs/2411.07037)), **IFScale** ([2507.11538](https://arxiv.org/abs/2507.11538)) | Tool selection & parameter accuracy under 20–550 tools, long tool output handling, constraint adherence | Does not benchmark multi-compaction drift or cache economics |
| **Direct Context-Compression Quality** | **Factory.ai Probe-Based Eval** ([factory.ai](https://factory.ai)) | Functional post-compression retention via targeted probes (exact files, diffs, errors, next steps, intent) graded 1–5 by judge | Probes snapshot fidelity rather than full downstream closed-loop execution cost |

---

### 4.2 Complete 9-Metric Evaluation Suite for Context Architectures

Because optimizing any single metric creates perverse trade-offs (e.g., maximizing raw compression ratio destroys artifact recall; per-turn folding minimizes token count while wrecking KV-cache hit rate; LLM summarization cuts tokens per turn while elongating trajectories by 15%), a rigorous context management benchmark **must report all 9 dimensions jointly**:

| # | Metric | Operational Definition | What Pathology It Catches | Target / Healthy Benchmark |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Task Solve Rate** | End-to-end verified Pass@1 on long-horizon suites (e.g., SWE-bench Verified, BrowseComp, AppWorld) | Context rot OR information starvation hurting outcomes | ≥ Unmanaged full-context baseline (and ≥ Observation Masking) |
| **2** | **Cost per Solved Task** | $\frac{\text{Total \$ across all attempts (incl. compactor/subagent calls)}}{\text{Number of solved tasks}}$ | "Complexity Trap" where auxiliary summarization models or trajectory elongation erase token savings | ≤ 0.5× unmanaged baseline (matching/beating JetBrains $0.61 vs. $1.29) |
| **3** | **KV-Cache Hit Rate & Prefix Stability** | $\frac{\sum \text{cache\_read\_input\_tokens}}{\sum (\text{input\_tokens} + \text{cache\_read} + \text{cache\_write})}$ + prefix hash churn count | Dynamic timestamps, in-place history mutation, unstable JSON/tool ordering, MCP hot-swap | **≥85%–95%** within an epoch; zero accidental prefix breaks outside planned checkpoints |
| **4** | **Token Efficiency Profile** | Peak active context tokens, cumulative billed tokens, and compression ratio *per epoch* | Unbounded bloat pushing past effective window (32K–64K) | Peak active context bounded inside model's effective operating band |
| **5** | **Redundant Tool / Re-Read Rate** | Fraction of tool calls repeating an identical read/search of an unchanged file/query (MAST `FM-1.3`) | Over-aggressive eviction / compaction amnesia forcing re-discovery | Minimal delta vs. unmanaged baseline (<5% redundant reads) |
| **6** | **Invariant & Artifact Retention (Probe Eval)** | Post-compaction Factory.ai-style probes across 5 axes: *Intent, Active Constraints, Exact File/Diff Artifacts, Error/Dead-End Ledger, Next Step* (1–5 rubric + exact-match regex checks) | Granularity trap, artifact amnesia, telephone-game drift across compaction cycles $k = 1, 2, \dots, 5$ | ≥4.0/5.0 overall; **≥4.0/5.0 on artifact tracking** (vs. industry 2.19–2.45) with zero decay from $k=1 \to k=5$ |
| **7** | **Trajectory Elongation Ratio** | $\frac{\text{Median turns to solve (managed)}}{\text{Median turns to solve (unmanaged / masking)}}$ | JetBrains optimistic-summary elongation (+15% turns) or oscillation loops | ≤ 1.05× (no hidden turn inflation) |
| **8** | **Latency & TTFT Profile** | p50/p95 Time-to-First-Token, total wall-clock time, and synchronous compaction pause duration | Prefill latency spikes from cache misses or blocking multi-second compactor calls | Low p95 TTFT; asynchronous or amortized sub-second compaction pauses |
| **9** | **Stress-Test Recovery & Protocol Zero-Crash Rate** | (a) HTTP 400 / protocol error rate across 1,000+ trajectories; (b) recovery after injected 500K-token single tool output; (c) recovery across 5+ forced compactions; (d) stale-file external edit detection | Orphaned tool pairs, thinking signature breaks, UTF-8/JSON errors, infinite compaction loops, Catch-22 detonation | **0.0% protocol crashes**, 0 infinite compaction loops, 100% graceful spill-to-disk recovery |

---

## 5. Master Bibliography & Reference Links

### Academic Papers (arXiv & Conferences)
1. **Liu et al. (2023/2024)** — *Lost in the Middle: How Language Models Use Long Contexts* (TACL 2024) — https://arxiv.org/abs/2307.03172
2. **Zhang et al. (2023)** — *H₂O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models* (NeurIPS 2023) — https://arxiv.org/abs/2306.14048
3. **Xiao et al. (2023/2024)** — *Efficient Streaming Language Models with Attention Sinks (StreamingLLM)* (ICLR 2024) — https://arxiv.org/abs/2309.17453
4. **Jiang et al. (2023)** — *LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models* (EMNLP 2023) — https://arxiv.org/abs/2310.05736
5. **Li et al. (2023)** — *Compressing Context to Enhance Inference Efficiency of Large Language Models (Selective Context)* (EMNLP 2023) — https://arxiv.org/abs/2310.06201 (preprint: https://arxiv.org/abs/2304.12102)
6. **Jiang et al. (2023/2024)** — *LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression* (ACL 2024) — https://arxiv.org/abs/2310.06839
7. **Packer et al. (2023)** — *MemGPT: Towards LLMs as Operating Systems* — https://arxiv.org/abs/2310.08560
8. **Maharana et al. (2024)** — *Evaluating Very Long-Term Conversational Memory of LLM Agents (LoCoMo)* (ACL 2024) — https://arxiv.org/abs/2402.17753
9. **Pan et al. (2024)** — *LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression* (ACL 2024) — https://arxiv.org/abs/2403.12968
10. **Hsieh et al. (2024)** — *RULER: What's the Real Context Size of Your Long-Context Language Models?* (COLM 2024) — https://arxiv.org/abs/2404.06654
11. **Li et al. (2024)** — *SnapKV: LLM Knows What You are Looking for Before Generation* (NeurIPS 2024) — https://arxiv.org/abs/2404.14469
12. **Gutiérrez et al. (2024)** — *HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models* (NeurIPS 2024) — https://arxiv.org/abs/2405.14831
13. **Cai et al. (2024)** — *PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling* — https://arxiv.org/abs/2406.02069
14. **Kuratov et al. (2024)** — *BABILong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack* (NeurIPS 2024) — https://arxiv.org/abs/2406.10149
15. **Wu et al. (2024/2025)** — *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory* (ICLR 2025) — https://arxiv.org/abs/2410.10813
16. **Wu et al. (2024)** — *LIFBench: Evaluating the Instruction Following Performance and Stability of Large Language Models in Long-Context Scenarios* — https://arxiv.org/abs/2411.07037
17. **Bai et al. (2024/2025)** — *LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks* — https://arxiv.org/abs/2412.15204
18. **Modarressi et al. (2025)** — *NoLiMa: Long-Context Evaluation Beyond Literal Matching* — https://arxiv.org/abs/2502.05167
19. **Xu et al. (2025)** — *A-MEM: Agentic Memory for LLM Agents* — https://arxiv.org/abs/2502.12110
20. **Gutiérrez et al. (2025)** — *From RAG to Memory: Non-Parametric Continual Learning for Large Language Models (HippoRAG 2)* — https://arxiv.org/abs/2502.14802
21. **Cemri et al. (2025)** — *Why Do Multi-Agent LLM Systems Fail? (MAST)* — https://arxiv.org/abs/2503.13657
22. **Laban et al. (2025)** — *LLMs Get Lost in Multi-Turn Conversation* — https://arxiv.org/abs/2505.06120
23. **LongFuncEval (2025)** — *LongFuncEval: Measuring the Effectiveness of Long Context Models for Function Calling* — https://arxiv.org/abs/2505.10570
24. **Yu et al. (2025)** — *MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent* (ICLR Oral) — https://arxiv.org/abs/2507.02259
25. **Hu et al. (2025)** — *Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions (MemoryAgentBench)* — https://arxiv.org/abs/2507.05257
26. **IFScale (2025)** — *How Many Instructions Can LLMs Follow at Once?* — https://arxiv.org/abs/2507.11538
27. **MCPVerse (2025)** — *MCPVerse: An Expansive, Real-World Benchmark for Agentic Tool Use* — https://arxiv.org/abs/2508.16260
28. **MCP-Bench (2025)** — *MCP-Bench: Benchmarking Tool-Using LLM Agents with Complex Real-World Tasks via MCP Servers* — https://arxiv.org/abs/2508.20453
29. **Lindenbauer et al. (2025)** — *The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management* (NeurIPS 2025 DL4C Workshop) — https://arxiv.org/abs/2508.21433
30. **Wu et al. (2025)** — *ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization* — https://arxiv.org/abs/2509.13313
31. **Kang et al. (2025)** — *ACON: Optimizing Context Compression for Long-Horizon LLM Agents* (ICML) — https://arxiv.org/abs/2510.00615
32. **FocusAgent (2025)** — *FocusAgent: Simple Yet Effective Ways of Trimming the Large Context of Web Agents* (TMLR) — https://arxiv.org/abs/2510.03204
33. **ACE (2025)** — *Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models* — https://arxiv.org/abs/2510.04618
34. **Du et al. (2025)** — *Context Length Alone Hurts LLM Performance Despite Perfect Retrieval* (EMNLP 2025) — https://arxiv.org/abs/2510.05381
35. **Sun et al. (2025)** — *Scaling Long-Horizon LLM Agent via Context-Folding (FoldAgent)* (ICML) — https://arxiv.org/abs/2510.11967
36. **Ye et al. (2025)** — *AgentFold: Long-Horizon Web Agents with Proactive Context Management* (ICLR) — https://arxiv.org/abs/2510.24699
37. **Zhang, Kraska, Khattab (2025)** — *Recursive Language Models (RLM)* (NeurIPS) — https://arxiv.org/abs/2512.24601
38. **Verma (2026)** — *Active Context Compression: Autonomous Memory Management in LLM Agents (Focus)* — https://arxiv.org/abs/2601.07190
39. **Wang et al. (2026)** — *SWE-Pruner: Self-Adaptive Context Pruning for Coding Agents* — https://arxiv.org/abs/2601.16746
40. **ContextCurator (2026)** — *Escaping the Context Bottleneck: Active Context Curation for LLM Agents via Reinforcement Learning* — https://arxiv.org/abs/2604.11462
41. **Coca-Cola (2026)** — *Tools Need Not Speak in Text: Latent Context Compression for Agents* — https://arxiv.org/abs/2611.06500

### Engineering Reports, Technical Postmortems & Industry Benchmarks
- **Chroma Research (July 2025)** — *Context Rot: How Increasing Input Tokens Impacts LLM Performance* — https://research.trychroma.com/context-rot
- **Anthropic Engineering (2025)** — *Effective Context Engineering for AI Agents* — https://anthropic.com/engineering/effective-context-engineering-for-ai-agents
- **Anthropic Engineering (June 2025)** — *How We Built Our Multi-Agent Research System* — https://www.anthropic.com/engineering
- **Manus AI (July 2025)** — *Context Engineering for AI Agents: Lessons from Building Manus* (Yichao 'Peak' Ji) — https://manus.im/blog
- **Factory.ai (2025)** — *Evaluating Context Compression for AI Agents* — https://factory.ai
- **Cognition Labs (June 2025)** — *Don't Build Multi-Agents* (Walden Yan) — https://cognition.ai
- **Drew Breunig (June 2025)** — *How Long Contexts Fail* & *How to Fix Your Context* — https://www.dbreunig.com
- **JetBrains Research (Dec 2025)** — *Cutting Through the Noise: Smarter Context Management for LLM-Powered Agents* — https://blog.jetbrains.com/research
