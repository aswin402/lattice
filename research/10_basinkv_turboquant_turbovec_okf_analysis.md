# Architectural Research Dossier: BasinKV, TurboQuant (PyTorch), TurboVec & GCP Knowledge Catalog OKF

> **Date:** 2026-12-18  
> **Scope:** Source-level audit of 4 external repositories & underlying papers against LATTICE's non-negotiable axioms (**zero separate LLMs/SLMs**, **zero mandatory neural embeddings**, **zero hardcoded magic thresholds**, **pure offline Rust CPU control plane**)  
> **Target Release:** `LATTICE v0.0.7` (patch `+0.0.1` from `v0.0.6`)

---

## 1. Executive Summary & Cross-Repository Verdict

| Repository | Primary Domain | Key Papers / Spec | Must REJECT (Violates LATTICE Axioms or Harmful) | High-Value Pure-Math / Systems / Formal Transfers for LATTICE |
| :--- | :--- | :--- | :--- | :--- |
| **[`zellige-ai/basinkv`](https://github.com/zellige-ai/basinkv)** | Bounded-VRAM GPU/RAM/NVMe sparse KV-cache serving (`llama.cpp`, `SGLang`, `vLLM V1`) | OasisKV (`arXiv:2608.08097`), SphereIndex, Shrunk-Box Quest | GPU KV-tensor pool, WHT-INT4 KV tensors, EAGLE-3/MTP speculative draft lookahead, static magic budgets (`W=2048/4096`, `alpha=0.25`, `beta=0.10`), pure LRU | 1. **Zero-parameter `f64::next_down` 1-hop causal boundary successor co-fetch** across closed Ward blocks<br>2. **Orthogonal Structural vs. Lexical Subspace Radii (`SphereIndex` geometry)** + online `(z_struct, z_lex)` + exact Cauchy–Schwarz upper bound<br>3. **Incumbent switching-cost hysteresis deadband** & `BasinKVLocal` (`B=16`) serving regime<br>4. **Exact two-sided paired McNemar test** (`mcnemar_exact_p`) in `bench/metrics.rs` |
| **[`tonbistudio/turboquant-pytorch`](https://github.com/tonbistudio/turboquant-pytorch)** | PyTorch online vector/KV quantization | TurboQuant (`arXiv:2504.19874`, ICLR 2026), PolarQuant (`arXiv:2502.02617`), QJL (`arXiv:2406.03482`) | PyTorch/CUDA KV-tensor quantization, dense FWHT rotation on sparse open-vocab vectors, **feeding 1-bit QJL into Boltzmann softmax** (Issues `#10/#16/#18` Jensen exponential variance amplification!), hardcoded `residual_window=128` / `K4/V2` | 1. **Exact finite-$D$ Beta/Chernoff spherical cap noise floor** ($\tau = \|c_b\|_2\sqrt{\frac{2\ln(M+1)}{D}}$) replacing ad-hoc `.max(0.03)` in `select_beam`<br>2. **Formal Softmax-Variance Guardrail** (never feed noisy 1-bit unbiased estimators into `exp(beta * s)` gates)<br>3. Keep pure-Rust FWHT + V3 MSE-only bit-packed Lloyd-Max reserved strictly for genuinely dense fixed-$d$ sketches |
| **[`RyanCodrai/turbovec`](https://github.com/RyanCodrai/turbovec)** | Rust + PyO3 in-process quantized flat vector search | TurboQuant + RaBitQ length-renormalization + staged bit-plane scanning | Dense block-FWHT + 2/4-bit quantization on LATTICE sparse vectors (**Issue #309: up to -65pt recall cliff on sparse/BoW inputs!**), `TQ+` first-batch calibration, hardcoded `N >= 32768`, `rayon`/`statrs` bloat, panicking search APIs (Issue #351), exhaustive $O(N)$ scan replacing $O(\log |V|)$ Ward tree | 1. **Flat Interned `TermId(u32)` Sparse CSR Storage (`Vec<(u32, f32)>`)** eliminating `String` heap chasing inside `ClosedBlockWardTree` (6–8× less RAM, 0.000 distortion)<br>2. **Two-stage zero-false-negative `[u64; 4]` Structural + Lexical Bit-Plane Prefilter** (1-cycle `POPCNT` orthogonal pruning with 0% FN)<br>3. **Dense `u32` slot `IdMap` + `Vec<u64>` bitmasks + surgical single-node `purge_nodes`** (no whole-epoch discard on single-node erasure!) |
| **[`GoogleCloudPlatform/knowledge-catalog/tree/main/okf`](https://github.com/GoogleCloudPlatform/knowledge-catalog/tree/main/okf)** *(evolved to `open-knowledge-format/open-knowledge-format` v0.3)* | Open Knowledge Format (OKF) portable Markdown/YAML knowledge bundles + Dataplex Knowledge Catalog (`EntryLink` / `AspectType`) | OKF v0.3 RFC 2119 Spec (`SPEC.md`, Nov 2026) | `reference_agent` Gemini/Vertex AI LLM wiki generation, GCP Dataplex/BigQuery/`kcmd` cloud lock-in, auto-fabricated calendar `stale_after` heuristics, duplicating live code ASTs in manual prose | 1. **Deterministic `SynonymOf` / `Defines` / `RelatedTo` Glossary Canonicalization** (union-find equivalence classes wired into `CorpusBm25`, `FtsIndex`, `DecisionLedger` — directly attacks the **NoLiMa zero-overlap lexical gap** with 0 LLMs & 0 embeddings!)<br>2. **Monotone `verified.at >= generated.at` auto-demotion** + `Human \| Process \| Agent` actor stamps in `TrustLattice`<br>3. **Soft `stale_after` review warnings vs. hard `ttl_turn`**, `status: deprecated` + cycle-guarded `superseded_by` forwarding chains (`DecisionLedger`, `ContractLattice`, `BitemporalIndex`, Zone-3 `TailArtifactManifest`)<br>4. **Structured `AttestedCheck` receipts** & Markdown `[^id]` footnote-to-`sources[]` DRed TMS premise grounding<br>5. **Pure-Rust OKF v0.3 bundle ingest/validate/export** (`lattice_ingest_okf_bundle`, `lattice_validate_okf_bundle`, `lattice_export_okf_bundle`, `lattice_register_glossary_links` — RFC 2119 §6.2 path resolution, symlink containment, `type`-gate coexistence, `x-*` preservation) |

---

## 2. Critical Negative Results (Traps Proven by Source & Issue Trackers)

### 2.1 Why Dense FWHT / TurboQuant / TurboVec MUST NOT Replace LATTICE's Sparse Vectors
Both `tonbistudio/turboquant-pytorch` and `RyanCodrai/turbovec` independently prove why applying dense random orthogonal/FWHT quantization to LATTICE's 99%-sparse open-vocabulary `ClosedBlockWardTree` vectors would actively **degrade** both recall and memory:
1. **Sparse FWHT Concentration Failure (`turbovec` Issue #309, #370):** For a $k$-sparse vector ($k \ll d$), fast block-FWHT produces sums of $k$ Rademacher variables rather than the isotropic shifted Beta marginal $f_X(x) \propto (1-x^2)^{(d-3)/2}$, causing up to a **65 percentage-point recall cliff** on sparse/BoW/SPLADE inputs.
2. **Sparsity Destruction:** LATTICE's `node_vecs` keep $\le 48$ active features over a dynamically growing open vocabulary $D \in [500, 50\text{K}+]$. Interning `(TermId(u32), f32)` stores a node **losslessly** in **~384 bytes**; densifying to $D = 16{,}384$ at 3-bit costs **6,144 bytes** (**16× larger** AND lossy!).
3. **QJL Softmax Convexity Amplification (`tonbistudio` Issues #10, #16, #18):** Even when $\mathbb{E}[\hat{s}] = s$, feeding noisy 1-bit QJL estimates into an exponential gate $\exp(\beta \hat{s})$ induces Jensen blow-up $\mathbb{E}[e^{\beta(s+\epsilon)}] \approx e^{\beta s + \frac{1}{2}\beta^2\sigma^2}$, which corrupted `generation_test.py` (forcing `tonbistudio` V3 to abandon QJL for MSE-only) and would corrupt LATTICE's `select_beam` Boltzmann entropy $\lceil e^{H(p)}\rceil$.

### 2.2 Why BasinKV's Static Budgets & Lookahead Drafts Violate LATTICE Axioms
- BasinKV's `W = 2048` vs `4096` ($\ge 32$ layers), `alpha = 0.25` ($D \ge 256$), and `beta = 0.10` are classic hardware-coupled magic constants; furthermore, BasinKV itself documents a severe **unkeyed global counting/aggregation cliff** (RULER `CWE`/`FWE`) at tight sub-1% resident ratios.
- EAGLE-3 / MTP lookahead relies on an auxiliary/draft forward pass, violating Axiom 1 (zero auxiliary LLM/SLM).

### 2.3 Why OKF's LLM Enrichment & Cloud Sync Must Stay Out
- `okf/reference_agent` depends on Gemini / Vertex AI to generate Markdown wikis (ironically forcing OKF v0.2/v0.3 to introduce trust tiers to police LLM hallucinations), and `kcmd` couples to `dataplex.googleapis.com` / BigQuery. Only OKF's **pure deterministic formal specification** (frontmatter schema, trust derivation, attested computation, `superseded_by`, §6.2 path/symlink validation) and **local** glossary equivalence classes belong in LATTICE.

---

## 3. Synthesized Mathematical & Systems Upgrades for `LATTICE v0.0.7`

### Upgrade 1 — Flat Interned `TermId(u32)` CSR Vectors + Zero-FN `[u64; 4]` Bit-Plane Prefilter + Exact Finite-$D$ Beta Spherical Cap Floor (`graph/hierarchy_tree.rs`)
* **Origin:** `turbovec` (`pack.rs`, `search.rs`, `IdMapIndex`) + `turboquant-pytorch` (exact coordinate Beta marginal $f_X(x)$).
* **Math & Mechanics:**
  1. Intern every sparse feature string once into a monotonic `FeatureInterner` (`String <-> u32`). Store frozen `node_vecs`, leaf centroids, and spread sketches as sorted `Vec<(u32, f32)>` (zero `String` heap chasing, exact `0.000` distortion, **~6–8× lower RAM**).
  2. Attach two **zero-false-negative 128-bit bloom/superimposed bit-planes** per leaf bucket and upper tree node (`struct_sig: [u64; 2]` for `sym:/res:/err:`, `lex_sig: [u64; 2]` for TF-IDF terms). Stage 1 tests `(q_struct & b_struct) == 0 && (q_lex & b_lex) == 0` in ~2 CPU cycles — provably **0% false negatives** (`exact dot == 0.0`), skipping orthogonal closed epochs without touching sparse arrays!
  3. Replace the ad-hoc `.max(0.03)` floor in `select_beam` with the exact finite-$D$ spherical cap Bonferroni bound from $\frac{1+x}{2} \sim \operatorname{Beta}(\frac{D-1}{2}, \frac{D-1}{2})$:
     $$\tau_{\text{sphere}}(c_b, D, M) = \|c_b\|_2 \cdot \sqrt{\frac{\ln(M + 1)}{D}}$$
     (scaling monotonically with both ambient vocabulary size $D$ and scored bucket count $M$, with zero hardcoded magic floor!).
  4. Replace whole-block discard on `purge_nodes` with **surgical single-node bucket removal & leaf recomputation** (only dropping a bucket if it becomes empty), preserving healthy sibling closed-block nodes during `forget_semantic`.

### Upgrade 2 — Orthogonal Structural vs. Lexical Subspace Radii (`SphereIndex` Geometry) & Zero-Parameter `f64::next_down` 1-Hop Causal Boundary Co-Fetch (`graph/hierarchy_tree.rs`, `control.rs`, `engine.rs`)
* **Origin:** `zellige-ai/basinkv` (`selector.py`: decoupled RoPE/NoPE SphereIndex radii + 1-ULP `nextafter` induction-head successor co-fetch).
* **Math & Mechanics:**
  1. Partition each bucket's interned sparse vector into orthogonal **Structural** ($\mathcal{S}$) and **Lexical** ($\mathcal{L}$) subspaces with exact Euclidean radii $r_{b,\mathcal{S}} = \max_{u \in b}\|v_{u,\mathcal{S}} - \mu_{b,\mathcal{S}}\|_2$ and $r_{b,\mathcal{L}} = \max_{u \in b}\|v_{u,\mathcal{L}} - \mu_{b,\mathcal{L}}\|_2$, scored via:
     $$s(q, b) = (q \cdot \mu_b) + z_{\text{spread},t}\|S_b^\top q\|_2 + \gamma_{\text{sub},t}\Big(\|q_{\mathcal{S}}\|_2\,r_{b,\mathcal{S}} + \eta_{\mathcal{L}/\mathcal{S}}\|q_{\mathcal{L}}\|_2\,r_{b,\mathcal{L}}\Big)$$
     where `(z_struct, z_lex)` calibrate online in Layer 7 (`control.rs`) on pruned-bucket `FetchArtifact` / SSA page faults (high-variance prose cannot drown razor-sharp symbol/resource needles!).
  2. Track cross-bucket causal edges (`boundary_succ: HashMap<usize, Vec<usize>>`) whenever an explicit PDG/causal or `RelationKind::Extends` edge crosses from leaf bucket $b$ to a subsequent leaf bucket $b'$. Immediately before `select_beam` (non-recursively):
     $$s'[b'] = \max\!\big(s[b'],\; \texttt{f64::next\_down}(s[b])\big)$$
     Zero hyperparameters, strictly preserves $b \succ b'$, and prevents causal error→fix or `LineSpan` slice pairs straddling closed-block boundaries from being split.

### Upgrade 3 — Incumbent Switching-Cost Hysteresis, `BasinKVLocal` (`B=16`) Serving Regime & Exact Paired McNemar Testing (`optimizer.rs`, `types.rs`, `features/adapters.rs`, `bench/metrics.rs`)
* **Origin:** `zellige-ai/basinkv` (`pool.py`, `OKVP1/OKVS1` 16-token blocks, paired McNemar evaluation).
* **Math & Mechanics:**
  1. Add `ProviderKind::BasinKVLocal`, `ProviderPricing::basinkv_local()` (`cache_block_tokens = 16`, matching `OKVP1`/`OKVS1` block alignment), and `ModelSpec::basinkv_256k()`.
  2. Add pricing-derived **incumbent hysteresis deadband** in `optimizer.rs` so already-resident working-set nodes $u \in S_{t-1}$ resist zero-margin tie-boundary churn without suppressing genuine utility shifts.
  3. Add exact two-sided **paired McNemar test** (`mcnemar_exact_p(n01, n10)`) to `bench/metrics.rs` for formal statistical significance reporting between LATTICE versions and baselines.

### Upgrade 4 — Deterministic `SynonymOf` Glossary Canonicalization (Zero-LLM Attack on NoLiMa!) (`compiler/tms.rs`, `info/lexical.rs`, `features/erasure.rs`, `engine.rs`)
* **Origin:** Google Cloud Knowledge Catalog `EntryLink` (`synonym` / `related` / `definition`).
* **Math & Mechanics:**
  1. Implement `GlossaryGraph` (union-find canonical equivalence classes for `SynonymOf`, plus typed `Defines` and `RelatedTo` edges) persisted in `epistemic_state.json` and scrubbed cleanly by `forget_semantic`.
  2. Expand query terms deterministically through canonical `SynonymOf` equivalence classes inside `CorpusBm25`, `FtsIndex`, `ClosedBlockWardTree`, and `DecisionLedger::find_precedents` (with exact match prioritized ahead of alias match, zero embeddings, zero LLMs), bridging zero-lexical-overlap domain terminology (`"k8s" ↔ "kubernetes"`, `"jwt" ↔ "bearer_token"`, `"wal" ↔ "write_ahead_log"`).

### Upgrade 5 — OKF v0.3 Formal Epistemic Governance: `verified >= generated` Auto-Demotion, Soft `stale_after` vs `superseded_by` Chains, `AttestedCheck` Receipts & Footnote Premise Grounding (`features/trust.rs`, `features/contracts.rs`, `compiler/temporal.rs`, `compiler/tms.rs`, `features/erasure.rs`, `invariants.rs`)
* **Origin:** Open Knowledge Format v0.3 (`SPEC.md`).
* **Math & Mechanics:**
  1. **`TrustLattice` (`features/trust.rs`):** Add typed `ActorStamp { actor_kind: Human | Process | Agent, actor_id, at_turn }` with separate `generated` and `verifications: Vec<ActorStamp>`. Enforce OKF's exact monotone derivation: only verifications with `v.at_turn >= generated.at_turn` are current (`Unverified` → `MachineConfirmed` → `HumanReviewed`); any post-review edit automatically demotes the effective trust tier until re-verified!
  2. **`BitemporalIndex` & `DecisionLedger` (`compiler/temporal.rs`, `features/erasure.rs`):** Add optional `review_after: Option<u64>` (soft non-blocking freshness warning, orthogonal to hard `ttl_turn` DRed closure) and `DecisionStatus { Draft, Active, Deprecated, Superseded { by }, Retracted }` with cycle-guarded `superseded_by` forwarding in `find_precedents` and compact Zone-3 epistemic status badges (`[STALE]`, `[UNVERIFIED_AFTER_EDIT]`, `[SUPERSEDED_BY]`) in `TailArtifactManifest`.
  3. **`ContractLattice` & `TruthMaintenanceGraph` (`features/contracts.rs`, `compiler/tms.rs`):** Parse optional OKF YAML frontmatter (`type`, `status`, `superseded_by`, `generated`, `verified`, `stale_after`, `sources[]`, preserving unknown `x-*` keys), support structured `AttestedCheck` receipt verification (provenance + fidelity), and ground Markdown `[^id]` claim footnotes to `sources[]` inside DRed TMS so upstream SSA kills or erasure cascade automatically.

### Upgrade 6 — Pure-Rust OKF v0.3 Bundle Ingest / Validate / Export & Local Glossary MCP/SDK Tools (`features/okf.rs`, `features/harness_tools.rs`, `server/mcp.rs`)
* **Origin:** OKF v0.3 RFC 2119 conformance spec (`scripts/validate.py`, `okf-generate`, `okf-consume`).
* **New Pure-Rust Module (`features/okf.rs`):**
  1. **`ingest_okf_bundle`:** Walks a local OKF v0.3 directory enforcing §6.2 file-relative path resolution, canonical symlink root containment (zero directory traversal!), `type`-gate coexistence (skips untyped `.md` like `README.md`), `x-*` key preservation, and loads concepts, `sources[]`/`[^id]` premises, `generated`/`verified` stamps, `stale_after`/`superseded_by` metadata, and contracts into `MerkleStore` + `FtsIndex` + `ContextGraph` + `ContractLattice` + `TrustLattice` + `TruthMaintenanceGraph`.
  2. **`validate_okf_bundle`:** Deterministic RFC 2119 validator evaluated at explicit `at_turn` / `at_date`, separating hard `errors` (broken links, symlink escapes, cycles, invalid frontmatter) from non-blocking advisory `warnings` (`stale_after`, `deprecated`, unverified-after-edit).
  3. **`export_okf_bundle`:** Lossless, Git-diffable OKF v0.3 bundle export (`index.md` + `log.md` + concept `.md` files) from LATTICE's live `ContractLattice`, `DecisionLedger`, `ResolvedLesson`s, and `GlossaryGraph`.
  4. Exposed via **4 new SDK tools (23 total)** & **4 new MCP tools (17 total)**: `lattice_ingest_okf_bundle`, `lattice_validate_okf_bundle`, `lattice_export_okf_bundle`, and `lattice_register_glossary_links`.

---

## 4. Proposed `v0.0.7` Validation Plan (Workloads, Ablations & Tests)

- **2 New Benchmark Workloads (`16` total):**
  - **`W15_OkfGlossaryAudit`:** Multi-domain zero-overlap terminology audit (NoLiMa-style aliases bridged via deterministic `SynonymOf` glossary + OKF v0.3 `verified >= generated` post-edit auto-demotion + `superseded_by` decision evolution + `[^id]` footnote DRed retraction on upstream source overwrite).
  - **`W16_BasinBoundaryScale`:** 180-turn `ModelSpec::basinkv_256k()` (`B=16`) long-horizon trajectory with cross-epoch causal `Error → Fix` & `LineSpan` `Extends` boundary straddles testing interned `u32` CSR WardTree, `[u64; 4]` zero-FN bit-plane prefilter, `SphereIndex` structural-vs-lexical radii, `f64::next_down` 1-hop boundary co-fetch, and exact paired McNemar statistical certification.
- **4 New Controlled Ablations (`32` total):**
  - `-BitPlaneIntern` (ablate interned `u32` + `[u64; 4]` bit-planes + Beta spherical floor)
  - `-SubspaceCofetch` (ablate orthogonal structural/lexical radii + `f64::next_down` boundary co-fetch)
  - `-GlossarySyn` (ablate deterministic `SynonymOf` canonicalization)
  - `-OkfEpistemic` (ablate `verified >= generated` auto-demotion, `superseded_by` forwarding & `[^id]` footnote DRed grounding)
- **5+ New Integration Tests (`31+` total):** Proving zero-FN bit-plane equivalence & surgical `purge_nodes`, orthogonal subspace radii & `f64::next_down` boundary co-fetch, `SynonymOf` NoLiMa zero-overlap recall, `verified >= generated` auto-demotion + `superseded_by` + `AttestedCheck` receipts, and full OKF v0.3 ingest/validate/export (including symlink-escape rejection & `type`-gate coexistence) via SDK & 17-tool MCP server.
