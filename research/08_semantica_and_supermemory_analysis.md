# Research Dossier 08: Architectural Audit of `semantica-agi/semantica` & `supermemoryai/supermemory`

> **Purpose:** Evaluate [`semantica-agi/semantica`](https://github.com/semantica-agi/semantica) and [`supermemoryai/supermemory`](https://github.com/supermemoryai/supermemory) rigorously against **LATTICE v0.0.3**, extract genuinely advanced zero-LLM / pure-math techniques that strengthen LATTICE, and reject LLM-dependent, closed-core, or bloat-prone patterns.

---

## 1. Audit of `semantica-agi/semantica`

- **Identity:** MIT-licensed Python 3.11+ semantic, context, and decision-intelligence framework (~15k+ stars, `v0.5.0`–`v0.8.0` in 2026) targeting regulated enterprise agent workflows (W3C PROV-O, EU AI Act, HIPAA, GDPR, SOX).
- **Strengths (Deterministic / Zero-LLM Core):**
  1. **4-Stage Grounded Context Assembly & Truth Maintenance:** `TruthMaintenanceSession` → immutable `ContextReadView` → `ContextArtifactIndex` (`GroundedArtifact` with `validity_policy="snapshot" | "dependencies"`) → `GroundedContextAssembler` automatically excluding artifacts whose upstream supports were retracted.
  2. **Bitemporal Coordinates & Allen's 13 Interval Algebra Relations:** Orthogonal `valid_at` (real-world validity) × `known_at` (system belief time) + all 13 Allen interval relations (*before, meets, overlaps, during, starts, finishes, equals* + inverses).
  3. **Corroboration Trust Lattice & Conflict Resolution:** Strict deduplicate-first, conflict-second pipeline; credibility-weighted voting; corroboration trust tiers (`quarantine → bronze → silver → gold`) with `min_trust_tier` retrieval gating.
  4. **First-Class Decision Graph & Causal Attribution:** `DecisionRecorder` + `CausalChainAnalyzer` (`get_causal_chain`, `trace_at_time`, `find_precedents`) + `PolicyEngine` compliance gates.
  5. **Graph Distance Intelligence & Local Link Prediction:** Multiplicative path confidence decay ($\prod w_i$), distance bands, **Adamic-Adar** ($\sum_{z} 1/\log|N(z)|$), **Resource Allocation** ($\sum_{z} 1/|N(z)|$), Common Neighbors, Preferential Attachment.
  6. **Cross-Store Compliant Erasure:** `ErasureCoordinator` emitting auditable `ErasureReceipt`s across stores, plus pre-ingestion indirect prompt-injection & credential-exfiltration screening.
  7. **Symbolic Rule Engines:** Incremental `ReteEngine` and semi-naive bottom-up `DatalogReasoner`.
- **Weaknesses & Pitfalls LATTICE Must Reject:**
  1. **Pure-Python GIL + Coarse `threading.RLock` & 22–44 Direct Dependencies:** Heavy runtime (`torch`/`spacy`/`sentence-transformers`/`faiss` or polyglot Neo4j+Qdrant+Oxigraph sprawl), naive LRU eviction in `AgentMemory` (vulnerable to scan thrashing).
  2. **Non-Recursive TMS Limitation:** `TruthMaintenanceSession` restricts retraction to non-recursive rules — cyclic mutual supports are NOT safely retracted. *(LATTICE fix: **DRed / SCC-stratified well-founded justification maintenance**.)*
  3. **LLM Extraction "Semantic Gap" & LLM Community GraphRAG:** `mode="global"|"drift"` and high-recall NER/triplet extraction depend on LLMs/embeddings; deterministic rules over heuristic regex NER risk "audited garbage".
  4. **Verified Bugs & Security Surface:** Past cycle-bridge misclassification (`identify_bridges`), silent PageRank drop & zero-norm `NaN` propagation, false `1.0` default confidence, silent `False` on unevaluable policies, and 7 security advisories patched in `v0.8.0` (SSRF via `rdflib`/`SPARQL SERVICE`, query injection, dedup OOM).

---

## 2. Audit of `supermemoryai/supermemory`

- **Identity:** Hosted + local-binary AI memory engine (MIT open-client monorepo — Bun/TypeScript SDKs, MCP server, `memorybench`, `code-chunk` Tree-sitter chunker, Claude Code/OpenCode plugins — paired with a **closed-source core extraction/dreaming engine**).
- **Strengths (Architectural Primitives):**
  1. **Typed Memory Evolution Graph:** Distinguishes `updates` (contradiction/supersession with version chain `version`, `isLatest`, `parentMemoryId`, `rootMemoryId`), `extends` (compatible non-destructive enrichment), and `derives` (synthesized inference).
  2. **Dual-Timescale Static vs. Dynamic User/Project Profiles:** Separates stable baseline traits (`profile.static`) from evolving working context (`profile.dynamic`), solving standard RAG blindness on foundational constraints.
  3. **Temporal Validity & Smart Soft-Forgetting:** Separates `documentDate` vs `eventDate` vs ingestion time, supports explicit TTL (`forgetAfter`), soft-forget (`isForgotten`, `forgetReason`), and `DELETE /memories/semantic` with `dryRun: true` preview.
  4. **AST-Aware Contextualized Code Chunking (`supermemoryai/code-chunk`):** Attaches `file_path > scope_chain + imports + line_range` breadcrumbs to every code chunk (100% zero-LLM!).
  5. **Namespace / Space Isolation:** Clean v5 `/ns/{namespace}/` & `x-sm-user-id` / `x-sm-conversation-id` multi-tenant partitioning.
  6. **Unified Long-Horizon Benchmark Harness (`memorybench`):** Hash-chained evaluation ledgers across LongMemEval, LoCoMo, ConvoMem, BEAM, ATM-Bench.
- **Weaknesses & Pitfalls LATTICE Must Reject:**
  1. **Closed-Source Core & High Write-Time LLM Cost:** Every `"memory"` write incurs LLM extraction + relation classification + embedding fees (forcing `taskType: "superrag"` 5× cheaper bypass and charging extra for `dreaming: "instant"`).
  2. **Async "Dreaming" Read-After-Write Lag & Desync (`#792`):** Default `dreaming: "dynamic"` introduces minutes of lag; issue `#792` documented thousands of written memories returning empty on every API/MCP read path.
  3. **Client Timeout Retry Duplication (`opencode-supermemory#106`, `claude-supermemory#130`):** Missing write-path idempotency keys caused timed-out hooks to re-extract and re-bill duplicate memories.
  4. **Hallucinated `derives` & Over-Extraction (`claude-supermemory#111`):** Speculative assistant text and prompt examples got extracted into permanent user memory; `derives` inferences can compound hallucinations forward.
  5. **KV Prefix-Cache Busting & Hardcoded Thresholds:** Per-turn `UserPromptSubmit` / `SessionStart` profile injection busts Anthropic/OpenAI KV caches; retrieval relies on hardcoded `threshold: 0.3` and lacks compiler-exact SSA code invalidation.
  6. **March 2026 "ASMR" Benchmark Stunt:** ~98.6% LongMemEval-S score used 8–12 parallel observer agents at **~70s latency and 10k+ tokens/query** (impractical in real loops).

---

## 3. High-Value Zero-LLM / Pure-Math Upgrades for `LATTICE v0.0.4`

Every proposed upgrade preserves LATTICE's strict axioms (**0 separate LLMs/SLMs, 0 neural embeddings, 0 hardcoded magic thresholds, 0 `.unwrap()`/`.expect()`, 100% deterministic & fail-open**):

| # | Upgrade Module (LATTICE Layer) | Inspiration & Gap Closed | Exact Zero-LLM Mathematical Formalization |
| :---: | :--- | :--- | :--- |
| **1** | **Typed `Updates`/`Extends`/`Derives` + DRed Truth Maintenance** (`Layer 1d`, `compiler/tms.rs`) | Supermemory typed relations + Semantica TMS (upgraded to handle cyclic supports!) | `Updates` = SSA `R_kill`; `Extends` = disjoint AST symbol/line interval enrichment (no kill); `Derives` = strictly provenance-bound (`FoldNode`, `ResolvedLesson`, PPMI bridge) carrying `premises: Vec<NodeId>`. **DRed (Delete-and-Rederive)** with well-founded justification depth transitively retracts derived artifacts the instant any premise is SSA-killed or erased — zero stale hallucinations, zero cyclic ghost loops. |
| **2** | **Bitemporal Coordinates & Allen's 13 Interval Algebra** (`Layer 1e`, `compiler/temporal.rs`) | Semantica `valid_at × known_at` + Supermemory `documentDate`/`forgetAfter` | Every DAG/SSA node carries `(known_at_turn, valid_from, Option<valid_to>, Option<ttl_turn>)`. Implements all **13 Allen Interval relations** (`Before`, `Meets`, `Overlaps`, `During`, `Starts`, `Finishes`, `Equals` + inverses), deterministic temporal conflict detection, and exact **`as_of(valid_at, known_at)`** historical state slicing. |
| **3** | **Epistemic Trust Lattice + Prompt-Injection Quarantine + Multi-Source Conflict Resolution** (`Layer 2c`, `features/trust.rs`) | Semantica `quarantine → bronze → silver → gold` + ingestion security screening | Monotone 4-tier lattice **`Quarantined < Unverified < Corroborated < Verified`** with `Option<f64>` confidence (never fabricated `1.0`). Deterministic **indirect prompt-injection & credential-exfiltration scanner** quarantines poisoned external tool outputs before they pollute context/subagents; multi-source agreement promotes `Unverified → Corroborated`; test/compiler/DOX/user pins promote to `Verified`; `min_trust_tier` gates prompt assembly & subagent handoffs. |
| **4** | **Cache-Optimal Dual-Timescale Static vs. Dynamic Profile Compiler** (`Layer 6e`, `features/profile.rs`) | Supermemory `static`/`dynamic` profiles (without KV-cache busting!) | **Static Profile** = `DOX Root Contracts ∪ {u ∈ ARC T2 | phase_survivals(u) >= 2 ∧ ssa_kills(u) == 0 ∧ trust >= Corroborated}`, canonically sorted and frozen between `LazySweep` epochs (0 Zone-0 busts!). **Dynamic Profile** = Zone-3 Tail Anchor (live `path@ssa_ver`, active errors, active sub-scope DOX, recent causal delta). |
| **5** | **Adamic-Adar / Resource Allocation Link Prediction + Multiplicative Path Confidence Decay** (`Layer 3d`, `graph/context_graph.rs`) | Semantica Distance Intelligence & `LinkPredictor` | Adds deterministic 2-hop structural affinity (`adamic_adar(u, v)` + `resource_allocation(u, v)`) and **Dijkstra multiplicative path confidence decay** ($\prod w_i$) over the heterogeneous context graph for zero-LLM implicit dependency discovery & hop-attenuated relevance. |
| **6** | **Decision & Precedent Graph + Cryptographic Cross-Layer `ErasureCoordinator`** (`Layer 0f` + `Layer 2d`, `features/erasure.rs`) | Semantica `DecisionRecorder` + `ErasureCoordinator` + Supermemory `DELETE /memories/semantic (dryRun)` | First-class `DecisionRecord` (scenario, choice, rationale, premises, blast-radius query, zero-LLM precedent lookup) + `forget_semantic(query, reason, dry_run)` and atomic `ErasureCoordinator` purging/tombstoning across DAG, Merkle, FTS5, BM25/PPMI, Graph & Proxy cache with a verifiable SHA-256 **`ErasureReceipt`**. |
| **7** | **Multi-Tenant Namespace Isolation + Proxy Write Idempotency + Contextualized AST FTS5 Breadcrumbs** (`server/` + `store/`) | Supermemory `/ns/{namespace}/`, `#106`/`#130` retry dedup, `code-chunk` scope headers | `x-lattice-namespace` / `x-lattice-conversation-id` partition routing + SHA-256 ingress idempotency keys (preventing retry duplication) + deterministic `file > class > fn + imports` FTS5 headers. |

---

## 4. Proposed `v0.0.4` Verification Workloads (`W11`–`W12`)

- **`W11_TruthConflict`:** Multi-source observations with retracted premises (testing DRed transitive retraction of derived lessons/folds), indirect prompt-injection & secret-leak tool outputs (testing `Quarantined` trust-tier gating & `ErasureCoordinator`), bitemporal `as_of` queries, and Allen interval conflict resolution.
- **`W12_MultiSessionProfile`:** Long multi-phase session with recurring project invariants (testing Dual-Timescale Static/Dynamic Profile promotion without Zone-0 KV busts), `Extends` vs `Updates` partial-file reads, Adamic-Adar 2-hop implicit file recall, and `forget_semantic(dry_run)` + `ErasureReceipt`.
