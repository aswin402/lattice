use lattice::bench::{generate_all_workloads, run_lattice_on_workload};
use lattice::features::{StreamRuleSpec, SubagentAccessMode, SubagentHandoff};
use lattice::store::{CatalogEntry, MerkleStore};
use lattice::{
    AblationConfig, HarnessToolCall, HarnessToolOutput, LatticeEngine, ModelSpec, ProviderKind,
    ResourceKey, ToolEffect, TurnEvent,
};
use serde_json::json;
use std::collections::{BTreeSet, HashSet};
use tempfile::tempdir;

#[test]
fn test_ssa_kill_and_exact_page_fault_discrimination() {
    let mut engine = LatticeEngine::new(
        "sys",
        ModelSpec::tight_32k_uncached(),
        AblationConfig::default(),
    )
    .expect("engine init");

    let key = ResourceKey::file("src/core.rs");
    let v1 = "pub fn alpha() -> usize { 1 }\n".repeat(40);
    let h1 = MerkleStore::hash_bytes(v1.as_bytes());
    let s1 = engine
        .ingest(TurnEvent::ToolExecution {
            call_id: "c1".into(),
            tool_name: "read_file".into(),
            args_json: json!({"path": "src/core.rs"}),
            raw_output: v1.clone(),
            effects: vec![ToolEffect::Read {
                key: key.clone(),
                content_hash: h1.clone(),
            }],
            is_error: false,
            error_signature: None,
            reasoning: None,
        })
        .expect("read v1");

    // External mutation bumps SSA version & marks earlier read superseded (R_kill).
    let v2 = "pub fn alpha() -> usize { 2 }\n".repeat(40);
    let h2 = MerkleStore::hash_bytes(v2.as_bytes());
    let s_ext = engine
        .ingest(TurnEvent::ExternalFileMutation {
            key: key.clone(),
            new_content: v2.clone(),
        })
        .expect("external mutation");
    assert!(s_ext.ssa_kills_marked >= 1);

    // Re-reading the externally changed file MUST NOT count as a controller page fault!
    let s_reread = engine
        .ingest(TurnEvent::ToolExecution {
            call_id: "c2".into(),
            tool_name: "read_file".into(),
            args_json: json!({"path": "src/core.rs"}),
            raw_output: v2,
            effects: vec![ToolEffect::Read {
                key: key.clone(),
                content_hash: h2,
            }],
            is_error: false,
            error_signature: None,
            reasoning: None,
        })
        .expect("read v2");
    assert_eq!(s_reread.ssa_page_faults, 0);

    // Exact O(1) lossless recovery of v1 still works via Merkle store even after R_kill!
    let recovered = engine
        .execute_tool(HarnessToolCall::FetchArtifact {
            hash: h1,
            start_line: None,
            end_line: None,
        })
        .expect("fetch v1");
    match recovered {
        HarnessToolOutput::ArtifactContent { content, .. } => assert_eq!(content, v1),
        _ => panic!("expected artifact content"),
    }
    assert!(s1.node_id.is_some());
}

#[test]
fn test_subagent_physical_tool_isolation_and_single_writer_lock() {
    let mut engine = LatticeEngine::new(
        "sys",
        ModelSpec::anthropic_200k(),
        AblationConfig::default(),
    )
    .expect("init");

    // Fixes Cosmic Stack Mercury #74: ReadOnly subagent requesting write/edit tools gets physically stripped.
    let brief_out = engine
        .execute_tool(HarnessToolCall::SpawnSubagent {
            agent_id: "ro_auditor".into(),
            parent_depth: 0,
            access_mode: SubagentAccessMode::ReadOnly,
            goal: "audit".into(),
            requested_tools: BTreeSet::from(["read_file".into(), "edit_file".into()]),
            write_paths: BTreeSet::new(),
        })
        .expect("spawn ro");
    if let HarnessToolOutput::SubagentBrief(b) = brief_out {
        assert!(b.allowed_tools.contains("read_file"));
        assert!(!b.allowed_tools.contains("edit_file"));
    } else {
        panic!("expected brief");
    }
    assert!(engine.authorize_subagent_tool("ro_auditor", "edit_file").is_err());

    // Fixes MAST FC2: second concurrent ExclusiveWriter on overlapping path MUST be rejected.
    let p = BTreeSet::from([ResourceKey::file("src/auth.rs")]);
    engine
        .execute_tool(HarnessToolCall::SpawnSubagent {
            agent_id: "writer_1".into(),
            parent_depth: 0,
            access_mode: SubagentAccessMode::ExclusiveWriter,
            goal: "refactor auth".into(),
            requested_tools: BTreeSet::from(["read_file".into(), "edit_file".into()]),
            write_paths: p.clone(),
        })
        .expect("writer 1");

    let clash = engine.execute_tool(HarnessToolCall::SpawnSubagent {
        agent_id: "writer_2".into(),
        parent_depth: 0,
        access_mode: SubagentAccessMode::ExclusiveWriter,
        goal: "also edit auth".into(),
        requested_tools: BTreeSet::from(["edit_file".into()]),
        write_paths: p,
    });
    assert!(clash.is_err());

    // Commit handoff releases write lock cleanly.
    let trace_hash = MerkleStore::hash_bytes(b"trace");
    engine
        .execute_tool(HarnessToolCall::CommitSubagentHandoff {
            handoff: SubagentHandoff {
                agent_id: "writer_1".into(),
                status_verified: true,
                findings: vec!["Refactored AuthToken".into()],
                evidence_pointers: vec!["src/auth.rs:10".into()],
                unresolved_risks: Vec::new(),
                full_trace_artifact: trace_hash,
                touched_resources: BTreeSet::from([ResourceKey::file("src/auth.rs")]),
            },
        })
        .expect("commit handoff");
}

#[test]
fn test_persistent_disk_storage_and_crash_safe_recovery() {
    let tmp = tempdir().expect("tempdir");
    {
        let mut engine = LatticeEngine::open_persistent(
            tmp.path(),
            "Persistent system root",
            ModelSpec::openai_200k(),
            AblationConfig::default(),
        )
        .expect("open disk");
        engine
            .ingest(TurnEvent::UserMessage {
                text: "Remember project codename HYPERION".into(),
                constraints: vec!["Codename is HYPERION".into()],
                pin: true,
            })
            .expect("ingest");
        engine
            .register_catalog_entry(&CatalogEntry {
                id: "skill.deploy".into(),
                category: "skill".into(),
                name: "deploy_k8s".into(),
                description: "Safely rolls out Kubernetes manifests".into(),
                schema_json: "{}".into(),
                tags: vec!["k8s".into(), "deploy".into()],
                token_cost: 120,
            })
            .expect("register catalog");
    }

    // Reopen from disk and verify FTS5 search & DAG lineage survived intact.
    let mut reopened = LatticeEngine::open_persistent(
        tmp.path(),
        "Persistent system root",
        ModelSpec::openai_200k(),
        AblationConfig::default(),
    )
    .expect("reopen disk");
    assert!(reopened.ledger().len() >= 2);
    let hits = reopened
        .execute_tool(HarnessToolCall::SearchSession {
            query: "HYPERION".into(),
            limit: 5,
        })
        .expect("fts search");
    match hits {
        HarnessToolOutput::SessionHits(list) => assert!(!list.is_empty()),
        _ => panic!("expected session hits"),
    }
}

#[test]
fn test_ttsr_zero_baseline_and_provider_adapters_zero_crash() {
    let mut engine = LatticeEngine::new(
        "Static immutable Zone 0 prompt",
        ModelSpec::deepseek_128k(),
        AblationConfig::default(),
    )
    .expect("init");
    engine
        .ttsr_mut()
        .register_rule(StreamRuleSpec {
            id: "ban_unwrap".into(),
            pattern: r"\.unwrap\(\)".into(),
            instruction: "Never call .unwrap() in production code.".into(),
            priority: 10,
        })
        .expect("register ttsr");

    engine
        .ingest(TurnEvent::AssistantMessage {
            text: "Let me write `val.unwrap()` here".into(),
            reasoning: None,
            is_hypothesis: true,
        })
        .expect("ingest");
    assert!(engine.ttsr_mut().fired_rules().contains("ban_unwrap"));

    let p = engine.materialize_prompt().expect("materialize deepseek");
    assert_eq!(p.provider, ProviderKind::DeepSeekV32);
    assert_eq!(engine.diagnostics().zone0_prefix_busts, 0);
}

#[test]
fn test_all_ten_workloads_zero_crashes_and_100pct_invariants() {
    let workloads = generate_all_workloads();
    assert_eq!(workloads.len(), 10);
    let mut seen_ids = HashSet::new();
    let mut sum_v003 = 0.0;
    let mut sum_v002 = 0.0;
    let mut sum_v001 = 0.0;
    for wl in &workloads {
        seen_ids.insert(wl.id.clone());
        let m3 = run_lattice_on_workload("LATTICE(v0.0.3)", AblationConfig::default(), wl)
            .expect("workload run v0.0.3");
        let m2 = run_lattice_on_workload(
            "LATTICE(v0.0.2)",
            AblationConfig::v0_0_2_reference(),
            wl,
        )
        .expect("workload run v0.0.2");
        let m1 = run_lattice_on_workload(
            "LATTICE(v0.0.1)",
            AblationConfig::v0_0_1_reference(),
            wl,
        )
        .expect("workload run v0.0.1");
        assert_eq!(m3.crashes, 0, "v0.0.3 workload {} had crashes!", wl.id);
        assert_eq!(m2.crashes, 0, "v0.0.2 workload {} had crashes!", wl.id);
        assert_eq!(m1.crashes, 0, "v0.0.1 workload {} had crashes!", wl.id);
        assert!(
            m3.invariant_retention_pct >= 99.9,
            "workload {} dropped invariants: {:.1}%",
            wl.id,
            m3.invariant_retention_pct
        );
        sum_v003 += m3.goldilocks_score;
        sum_v002 += m2.goldilocks_score;
        sum_v001 += m1.goldilocks_score;
    }
    assert_eq!(seen_ids.len(), 10);
    assert!(
        sum_v003 >= sum_v002 - 0.5 && sum_v003 > sum_v001,
        "v0.0.3 grand mean ({:.2}) should match/beat v0.0.2 ({:.2}) and beat v0.0.1 ({:.2})",
        sum_v003 / 10.0,
        sum_v002 / 10.0,
        sum_v001 / 10.0
    );
}

#[test]
fn test_live_zone_structural_compressors_and_kneedle_mad_needles() {
    let mut engine = LatticeEngine::new(
        "System prompt for telemetry debugging",
        ModelSpec::anthropic_200k(),
        AblationConfig::default(),
    )
    .expect("init");

    // 1. 200-row JSON telemetry array with MAD outlier + CUSUM shift + buried error
    let mut events = Vec::new();
    for i in 0..200 {
        let (st, lat, err) = if i == 111 {
            ("healthy", 9876, serde_json::Value::Null)
        } else if (140..155).contains(&i) {
            ("degraded", 410, serde_json::Value::Null)
        } else if i == 179 {
            ("error", 1200, serde_json::Value::String("deadlock_needle_42".into()))
        } else {
            ("healthy", 16 + (i % 5), serde_json::Value::Null)
        };
        events.push(json!({
            "service": "orders",
            "region": "us-east-1",
            "idx": i,
            "status": st,
            "latency_ms": lat,
            "error": err,
        }));
    }
    let raw_json = serde_json::to_string_pretty(&json!({"events": events})).expect("json");
    let raw_hash = MerkleStore::hash_bytes(raw_json.as_bytes());
    engine
        .ingest(TurnEvent::ToolExecution {
            call_id: "c_json".into(),
            tool_name: "query_metrics".into(),
            args_json: json!({"service": "orders"}),
            raw_output: raw_json.clone(),
            effects: vec![ToolEffect::Command {
                command: "query_metrics".into(),
                read_only: true,
            }],
            is_error: false,
            error_signature: None,
            reasoning: None,
        })
        .expect("ingest json");

    let prompt = engine.materialize_prompt().expect("materialize");
    let joined: String = prompt.messages.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join("\n");
    assert!(joined.contains("9876"), "MAD outlier must survive JSON crushing");
    assert!(joined.contains("degraded"), "CUSUM regime flip must survive JSON crushing");
    assert!(joined.contains("deadlock_needle_42"), "Error record must survive JSON crushing");
    assert!(
        engine.diagnostics().tokens_saved_by_crushing > 2000,
        "Expected major token savings from JSON crushing"
    );

    // Verify lossless Merkle recovery via FetchArtifact AND Bayesian TOIN fidelity boost!
    let pre_mult = engine
        .tool_telemetry()
        .fidelity_multiplier("query_metrics", lattice::ContentKind::Json);
    let fetched = engine
        .execute_tool(HarnessToolCall::FetchArtifact {
            hash: raw_hash,
            start_line: None,
            end_line: None,
        })
        .expect("fetch raw json");
    match fetched {
        HarnessToolOutput::ArtifactContent { content, .. } => assert_eq!(content, raw_json),
        _ => panic!("expected ArtifactContent"),
    }
    let post_mult = engine
        .tool_telemetry()
        .fidelity_multiplier("query_metrics", lattice::ContentKind::Json);
    assert!(
        post_mult > pre_mult,
        "Bayesian TOIN must relax fidelity multiplier after FetchArtifact unfold ({pre_mult} -> {post_mult})"
    );

    // 2. Unified diff with Cargo.lock churn folded & code edit preserved
    let mut diff = String::from(
        "diff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -10,8 +10,9 @@\n-old_call();\n+critical_fix_needle();\ndiff --git a/Cargo.lock b/Cargo.lock\n--- a/Cargo.lock\n+++ b/Cargo.lock\n@@ -1,120 +1,120 @@\n",
    );
    for k in 0..120 {
        diff.push_str(&format!("-checksum = \"aaa{k:04}\"\n+checksum = \"bbb{k:04}\"\n"));
    }
    engine
        .ingest(TurnEvent::ToolExecution {
            call_id: "c_diff".into(),
            tool_name: "git_diff".into(),
            args_json: json!({}),
            raw_output: diff,
            effects: vec![],
            is_error: false,
            error_signature: None,
            reasoning: None,
        })
        .expect("ingest diff");
    let p2 = engine.materialize_prompt().expect("materialize 2");
    let j2: String = p2.messages.iter().map(|m| m.content.as_str()).collect::<Vec<_>>().join("\n");
    assert!(j2.contains("critical_fix_needle()"));
    assert!(j2.contains("[diff folded: Cargo.lock"));
}

#[test]
fn test_prefix_cache_aligner_volatile_hoisting_and_byte_faithful_frozen_prefix() {
    let mut engine = LatticeEngine::new(
        "Static core rules.\nTimestamp: 2026-12-18T18:00:00Z\nReq: 550e8400-e29b-41d4-a716-446655440000",
        ModelSpec::anthropic_200k(),
        AblationConfig::default(),
    )
    .expect("init");
    let p0 = engine.materialize_prompt().expect("p0");
    let z0_initial = p0.zone0_prefix_hash.clone();

    for i in 1..=6 {
        let ts = format!("2026-12-18T18:0{i}:12Z");
        let uuid = format!("550e8400-e29b-41d4-a716-44665544000{i}");
        engine
            .ingest(TurnEvent::SystemPromptRefresh {
                new_system_prompt: format!(
                    "Static core rules.\nTimestamp: {ts}\nReq: {uuid}"
                ),
            })
            .expect("refresh");
        let pi = engine.materialize_prompt().expect("pi");
        assert_eq!(pi.zone0_prefix_hash, z0_initial, "Zone 0 must stay 100% invariant!");
        let tail_has_ts = pi.messages.iter().any(|m| m.content.contains(&ts));
        assert!(tail_has_ts, "Hoisted live timestamp {ts} must remain visible in Zone 3!");
    }

    let diag = engine.diagnostics();
    assert_eq!(diag.zone0_prefix_busts, 0);
    assert_eq!(diag.frozen_prefix_violations, 0);
    assert!(diag.volatile_prefix_hoists >= 12);
}

#[test]
fn test_dox_contract_lattice_and_causal_failure_fix_lessons() {
    let mut engine = LatticeEngine::new(
        "Monorepo agent",
        ModelSpec::openai_200k(),
        AblationConfig::default(),
    )
    .expect("init");
    let p_init = engine.materialize_prompt().expect("init prompt");
    let z0 = p_init.zone0_prefix_hash.clone();

    engine
        .ingest(TurnEvent::RegisterContract {
            scope_path: "".into(),
            markdown: "# Root\n## Non-Weakening Core Contracts\n- Never break tenant isolation\n".into(),
        })
        .expect("root dox");
    engine
        .ingest(TurnEvent::RegisterContract {
            scope_path: "crates/auth".into(),
            markdown: "# Auth\n## Local Contracts\n- Enforce 15m JWT TTL\n## Verification\n- `just test auth`\n".into(),
        })
        .expect("auth dox");

    let jwt_key = ResourceKey::file("crates/auth/src/jwt.rs");
    let body = "pub fn verify() -> bool { true }";
    let h1 = MerkleStore::hash_bytes(body.as_bytes());

    // Fail test -> write fix -> pass test -> verify DOX drift cleared + causal lesson distilled!
    engine
        .ingest(TurnEvent::ToolExecution {
            call_id: "t_fail".into(),
            tool_name: "run_tests".into(),
            args_json: json!({"cmd": "just test auth"}),
            raw_output: "error: jwt ttl expired check missing".into(),
            effects: vec![ToolEffect::TestFail {
                target: "just test auth".into(),
                signature: "JwtTtlMissing".into(),
            }],
            is_error: true,
            error_signature: Some("JwtTtlMissing".into()),
            reasoning: None,
        })
        .expect("fail");

    engine
        .ingest(TurnEvent::ToolExecution {
            call_id: "t_write".into(),
            tool_name: "edit_file".into(),
            args_json: json!({"path": "crates/auth/src/jwt.rs"}),
            raw_output: body.into(),
            effects: vec![ToolEffect::Write {
                key: jwt_key,
                content_hash: h1,
            }],
            is_error: false,
            error_signature: None,
            reasoning: None,
        })
        .expect("write");

    assert_eq!(engine.diagnostics().dirty_dox_contracts, 1);

    let p_mid = engine.materialize_prompt().expect("mid prompt");
    assert_eq!(p_mid.zone0_prefix_hash, z0, "DOX scope activation must NOT mutate Zone 0!");
    let rules = engine.active_constraints_preserved();
    assert!(rules.contains("Never break tenant isolation"));
    assert!(rules.contains("Enforce 15m JWT TTL"));

    engine
        .ingest(TurnEvent::ToolExecution {
            call_id: "t_pass".into(),
            tool_name: "run_tests".into(),
            args_json: json!({"cmd": "just test auth"}),
            raw_output: "test auth ... ok".into(),
            effects: vec![ToolEffect::TestPass {
                target: "just test auth".into(),
            }],
            is_error: false,
            error_signature: None,
            reasoning: None,
        })
        .expect("pass");

    assert_eq!(engine.diagnostics().dirty_dox_contracts, 0);
    assert_eq!(engine.diagnostics().resolved_failure_lessons, 1);

    // Spawned subagent must inherit the distilled causal Failure->Fix lesson!
    let brief_out = engine
        .execute_tool(HarnessToolCall::SpawnSubagent {
            agent_id: "auditor_v002".into(),
            parent_depth: 0,
            access_mode: SubagentAccessMode::ReadOnly,
            goal: "Verify auth module".into(),
            requested_tools: ["read_file".to_string()].into_iter().collect(),
            write_paths: BTreeSet::new(),
        })
        .expect("spawn");
    match brief_out {
        HarnessToolOutput::SubagentBrief(brief) => {
            assert!(!brief.inherited_lessons.is_empty());
            assert!(brief.inherited_lessons[0].contains("JwtTtlMissing"));
        }
        _ => panic!("expected SubagentBrief"),
    }
}

#[test]
fn test_python_and_ruby_ast_skeletonizer_fail_open_and_1hop_closure() {
    use lattice::transform::code_skeleton::{
        detect_code_family, skeletonize_code, verify_python_syntax, verify_ruby_balance, CodeFamily,
    };
    use lattice::transform::CrushContext;
    use std::collections::HashMap;

    // 1. Python FastAPI module with decorators, docstrings, cold helpers, and 1-hop active handler.
    let mut py_src = String::from(
        "from fastapi import APIRouter\nfrom services.tokens import verify_jwt_claim\n\nrouter = APIRouter()\n\n",
    );
    for i in 0..8 {
        py_src.push_str(&format!(
            "def cold_helper_{i}(x: int, y: int) -> int:\n    \"\"\"Helper {i} summary.\"\"\"\n    a = x + {i}\n    b = y * 2\n    c = a + b\n    d = c - {i}\n    return d\n\n"
        ));
    }
    py_src.push_str(
        "@router.post('/login')\nasync def handle_login(\n    user_id: str,\n    token: str,\n) -> dict:\n    \"\"\"Active auth endpoint.\"\"\"\n    claim = verify_jwt_claim(token)\n    status = 'ok' if claim else 'denied'\n    audit = f'login:{user_id}:{status}'\n    return {'audit': audit, 'ok': bool(claim)}\n",
    );

    assert_eq!(detect_code_family(&py_src), CodeFamily::PythonIndent);
    let h = MerkleStore::hash_bytes(py_src.as_bytes());
    let q_terms = HashSet::new();
    let active_syms: HashSet<String> = ["verify_jwt_claim".to_string()].into_iter().collect();
    let frefs = HashMap::new();
    let ctx = CrushContext {
        hash: &h,
        tool_name: "inspect_source",
        query_terms: &q_terms,
        active_symbols: &active_syms,
        forward_ref_keys: &frefs,
        bytes_per_token: 4.0,
        target_tokens: 400,
        fidelity_multiplier: 1.0,
        is_direct_resource_read: false,
    };

    let crushed = skeletonize_code(&py_src, &ctx).expect("python skeletonize");
    assert!(verify_python_syntax(&crushed.body));
    assert!(crushed.body.contains("# [LATTICE_SKELETON lang=python"));
    // Cold bodies folded into `pass # ... fetch_artifact(...)`, docstrings preserved!
    assert!(crushed.body.contains("pass  # ... L"));
    assert!(crushed.body.contains("Helper 0 summary."));
    // 1-hop active symbol function body kept verbatim!
    assert!(crushed.body.contains("claim = verify_jwt_claim(token)"));
    assert!(crushed.crushed_tokens < py_src.len() / 4);

    // 2. Ruby keyword-end module skeletonization.
    let mut rb_src = String::from("require_relative 'base'\n\nmodule Billing\n  class Runner\n");
    for i in 0..8 {
        rb_src.push_str(&format!(
            "    def cold_job_{i}(rows)\n      sum = 0\n      rows.each do |r|\n        sum += r + {i}\n      end\n      sum\n    end\n\n"
        ));
    }
    rb_src.push_str(
        "    def active_auth_job(token)\n      claim = verify_jwt_claim(token)\n      puts claim\n      claim ? 200 : 401\n    end\n  end\nend\n",
    );
    assert_eq!(detect_code_family(&rb_src), CodeFamily::RubyEnd);
    let rb_h = MerkleStore::hash_bytes(rb_src.as_bytes());
    let rb_ctx = CrushContext {
        hash: &rb_h,
        ..ctx
    };
    let rb_crushed = skeletonize_code(&rb_src, &rb_ctx).expect("ruby skeletonize");
    assert!(verify_ruby_balance(&rb_crushed.body));
    assert!(rb_crushed.body.contains("# [LATTICE_SKELETON lang=ruby"));
    assert!(rb_crushed.body.contains("ref=artifact://"));
    assert!(rb_crushed.body.contains("claim = verify_jwt_claim(token)"));
    assert!(rb_crushed.body.contains("# ... L"));
    assert!(rb_crushed.crushed_tokens < rb_src.len() / 4);

    // 3. Fail-open on broken Python syntax (unclosed parenthesis).
    let broken_py = format!("{py_src}\ndef broken(x:\n    return (\n");
    assert!(!verify_python_syntax(&broken_py));
}

#[test]
fn test_zero_llm_ppmi_and_trigram_semantic_bridging() {
    use lattice::info::CorpusBm25;
    use lattice::NodeId;

    let mut bm25 = CorpusBm25::new();
    // Establish session co-occurrence: `payment` co-occurs with `ledger` and `reconciler` in docs 1-3.
    bm25.index_document(
        NodeId(1),
        "payment gateway submits settlement records to ledger reconciler pipeline",
    );
    bm25.index_document(
        NodeId(2),
        "payment retry loop invokes ledger reconciler idempotency check",
    );
    bm25.index_document(
        NodeId(3),
        "payment timeout alert triggered inside ledger reconciler worker",
    );
    // Target doc 4 talks ONLY about `ledger` & `reconciler` (ZERO mention of `payment`!).
    bm25.index_document(
        NodeId(4),
        "def commit_ledger_entry(): ledger reconciler commits balanced journal lines",
    );
    // Target doc 5 talks ONLY about `authenticator` (morphological variant of `authenticate`!).
    bm25.index_document(
        NodeId(5),
        "class TokenAuthenticator: authenticator validates jwt signature claims",
    );
    // Unrelated distractor docs 6-10.
    for id in 6..=10 {
        bm25.index_document(
            NodeId(id),
            &format!("css frontend sidebar rendering layout grid margin padding component_{id}"),
        );
    }

    // Pure exact BM25 completely misses doc 4 on query "payment" and doc 5 on query "authenticate"!
    let exact_pay = bm25.normalized_scores("payment");
    assert_eq!(exact_pay.get(&NodeId(4)).copied().unwrap_or(0.0), 0.0);
    let exact_auth = bm25.normalized_scores("authenticate");
    assert_eq!(exact_auth.get(&NodeId(5)).copied().unwrap_or(0.0), 0.0);

    // Hybrid zero-LLM PPMI + char 3-gram bridges BOTH with zero hardcoded synonyms & zero LLMs!
    let hybrid_pay = bm25.normalized_scores_hybrid("payment");
    assert!(
        hybrid_pay.get(&NodeId(4)).copied().unwrap_or(0.0) > 0.10,
        "Online PPMI must surface co-occurring ledger doc 4 for 'payment' query: {hybrid_pay:?}"
    );
    assert_eq!(
        hybrid_pay.get(&NodeId(7)).copied().unwrap_or(0.0),
        0.0,
        "Unrelated CSS distractor must remain 0.0"
    );

    let hybrid_auth = bm25.normalized_scores_hybrid("authenticate");
    assert!(
        hybrid_auth.get(&NodeId(5)).copied().unwrap_or(0.0) > 0.25,
        "Char 3-gram IDF must surface morphological variant 'authenticator' doc 5: {hybrid_auth:?}"
    );
}

#[test]
fn test_mcp_stdio_jsonrpc_full_session() {
    use lattice::McpServer;

    let mut srv = McpServer::in_memory(ModelSpec::anthropic_200k()).expect("mcp init");

    // 1. Initialize handshake
    let init_resp = srv
        .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
        .expect("init reply");
    let init_val: serde_json::Value = serde_json::from_str(&init_resp).expect("json");
    assert_eq!(init_val["result"]["serverInfo"]["name"], "lattice");

    // 2. Notification emits NO response per JSON-RPC 2.0
    assert!(srv
        .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
        .is_none());

    // 3. tools/list exposes all 8 LATTICE MCP tools
    let list_resp = srv
        .handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
        .expect("list reply");
    let list_val: serde_json::Value = serde_json::from_str(&list_resp).expect("json");
    let tools = list_val["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 8);

    // 4. lattice_compress crushes a 150-row JSON payload & stabilizes volatile Zone-0 system prompt
    let mut rows = Vec::new();
    for i in 0..150 {
        rows.push(json!({
            "service": "api",
            "idx": i,
            "latency_ms": if i == 88 { 8888 } else { 15 + (i % 5) },
            "status": if i == 88 { "error" } else { "ok" }
        }));
    }
    let big_json = serde_json::to_string(&rows).expect("rows");
    let call_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "lattice_compress",
            "arguments": {
                "tool_name": "query_metrics",
                "content": big_json,
                "system_prompt": "Core instructions.\nTime: 2026-12-18T19:30:00Z"
            }
        }
    })
    .to_string();
    let comp_resp = srv.handle_line(&call_req).expect("compress reply");
    let comp_val: serde_json::Value = serde_json::from_str(&comp_resp).expect("json");
    assert_eq!(comp_val["result"]["isError"], false);
    let sc = &comp_val["result"]["structuredContent"];
    assert_eq!(sc["was_crushed"], true);
    assert!(sc["tokens_saved"].as_u64().unwrap_or(0) > 500);
    assert!(sc["output_text"]
        .as_str()
        .unwrap_or("")
        .contains("8888"));
    assert!(sc["stabilized_system_prompt"]
        .as_str()
        .unwrap_or("")
        .contains("<LATTICE_VOLATILE_TS_0>"));
    let hash = sc["artifact_hash"].as_str().expect("hash").to_string();

    // 5. Lossless Merkle recovery via lattice_fetch_artifact
    let fetch_req = json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "lattice_fetch_artifact",
            "arguments": { "hash": hash }
        }
    })
    .to_string();
    let fetch_resp = srv.handle_line(&fetch_req).expect("fetch reply");
    let fetch_val: serde_json::Value = serde_json::from_str(&fetch_resp).expect("json");
    assert_eq!(
        fetch_val["result"]["structuredContent"]["content"].as_str(),
        Some(big_json.as_str())
    );

    // 6. DOX contract registration + inspection + diagnostics
    let dox_req = json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "lattice_register_contract",
            "arguments": {
                "scope_path": "services/auth",
                "markdown": "## Local Contracts\n- Always verify JWT audience\n"
            }
        }
    })
    .to_string();
    let dox_resp = srv.handle_line(&dox_req).expect("dox reply");
    let dox_val: serde_json::Value = serde_json::from_str(&dox_resp).expect("json");
    assert_eq!(dox_val["result"]["isError"], false);

    let state_resp = srv
        .handle_line(
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"lattice_inspect_state","arguments":{}}}"#,
        )
        .expect("state reply");
    let state_val: serde_json::Value = serde_json::from_str(&state_resp).expect("json");
    assert!(state_val["result"]["structuredContent"]["merkle_objects"]
        .as_u64()
        .unwrap_or(0)
        >= 1);
}

#[test]
fn test_http_proxy_end_to_end_anthropic_and_openai_wire_interception() {
    use lattice::{LatticeProxy, ProxyConfig};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{atomic::Ordering, Arc, Mutex};
    use std::thread;

    // 1. Spawn a real localhost mock upstream LLM server capturing every forwarded HTTP body!
    let mock_listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
    let mock_addr = mock_listener.local_addr().expect("mock addr");
    let captured_bodies: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured_bodies);

    let mock_handle = thread::spawn(move || {
        // Handle 4 requests (2 Anthropic turns + 1 OpenAI turn + 1 fail-open malformed JSON)
        for _ in 0..4 {
            let Ok((mut stream, _)) = mock_listener.accept() else {
                break;
            };
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut req_line = String::new();
            let _ = reader.read_line(&mut req_line);
            let path = req_line
                .split_whitespace()
                .nth(1)
                .unwrap_or("/")
                .to_string();
            let mut content_len = 0usize;
            loop {
                let mut h = String::new();
                if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
                    break;
                }
                if let Some((k, v)) = h.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            let mut body = vec![0u8; content_len];
            let _ = reader.read_exact(&mut body);
            let body_str = String::from_utf8_lossy(&body).to_string();
            cap_clone.lock().expect("lock").push((path.clone(), body_str));

            let resp_json = if path.starts_with("/v1/messages") {
                json!({
                    "id": "msg_mock",
                    "type": "message",
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {
                        "input_tokens": 120,
                        "cache_read_input_tokens": 600,
                        "cache_creation_input_tokens": 80,
                        "output_tokens": 24
                    }
                })
                .to_string()
            } else {
                json!({
                    "id": "chatcmpl_mock",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {
                        "prompt_tokens": 500,
                        "prompt_tokens_details": { "cached_tokens": 350 },
                        "completion_tokens": 20
                    }
                })
                .to_string()
            };
            let wire = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                resp_json.len()
            );
            let _ = stream.write_all(wire.as_bytes());
            let _ = stream.flush();
        }
    });

    // 2. Bind and spawn real LatticeProxy pointing at mock upstream!
    let proxy = LatticeProxy::bind(ProxyConfig {
        listen_addr: "127.0.0.1:0".to_string(),
        upstream_base_url: format!("http://{mock_addr}"),
        state_dir: None,
        model: ModelSpec::anthropic_200k(),
    })
    .expect("bind proxy");
    let proxy_addr = proxy.local_addr();
    let shutdown = proxy.shutdown_handle();
    let proxy_thread = thread::spawn(move || {
        let _ = proxy.serve();
    });

    let send_http = |method: &str, path: &str, body: &str| -> (String, String) {
        let mut s = TcpStream::connect(proxy_addr).expect("connect proxy");
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {proxy_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).expect("write");
        s.flush().expect("flush");
        let mut resp = String::new();
        s.read_to_string(&mut resp).expect("read");
        let (head, b) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
        (head.to_string(), b.to_string())
    };

    // 3. Check GET /health
    let (h_head, h_body) = send_http("GET", "/health", "");
    assert!(h_head.contains("200 OK"));
    assert!(h_body.contains("lattice-proxy"));

    // Build bulky 160-row JSON tool result with needle 9777
    let mut rows = Vec::new();
    for i in 0..160 {
        rows.push(json!({
            "service": "payments",
            "idx": i,
            "latency_ms": if i == 110 { 9777 } else { 12 + (i % 4) },
            "status": if i == 110 { "error" } else { "healthy" }
        }));
    }
    let big_json = serde_json::to_string(&rows).expect("big_json");
    let raw_hash = MerkleStore::hash_bytes(big_json.as_bytes()).0;

    // 4. Turn 1 Anthropic /v1/messages with volatile timestamp + huge JSON tool_result
    let anth_turn1 = json!({
        "model": "claude-sonnet-4",
        "system": "You are an SRE.\nTime: 2026-12-18T19:01:00Z",
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "tool_result", "tool_use_id": "tu_1", "content": big_json },
                    { "type": "text", "text": "Why did payments fail?" }
                ]
            }
        ]
    })
    .to_string();
    let (head1, _) = send_http("POST", "/v1/messages", &anth_turn1);
    assert!(head1.contains("200 OK"));

    // 5. Turn 2 Anthropic /v1/messages with DIFFERENT timestamp + SAME historical JSON block
    //    -> MUST keep Zone-0 system prompt 100% identical AND replay byte-identical crushed JSON!
    let anth_turn2 = json!({
        "model": "claude-sonnet-4",
        "system": "You are an SRE.\nTime: 2026-12-18T19:02:30Z",
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "tool_result", "tool_use_id": "tu_1", "content": big_json },
                    { "type": "text", "text": "Why did payments fail?" }
                ]
            },
            { "role": "assistant", "content": "Checking latency spike." },
            { "role": "user", "content": "Confirm root cause now." }
        ]
    })
    .to_string();
    let (head2, _) = send_http("POST", "/v1/messages", &anth_turn2);
    assert!(head2.contains("200 OK"));

    // 6. OpenAI /v1/chat/completions with volatile UUID in system + tool message
    let oai_req = json!({
        "model": "gpt-5-codex",
        "messages": [
            { "role": "system", "content": "Agent prompt Session: 550e8400-e29b-41d4-a716-446655440009" },
            { "role": "tool", "name": "query_metrics", "content": big_json },
            { "role": "user", "content": "Summarize error." }
        ]
    })
    .to_string();
    let (head3, _) = send_http("POST", "/v1/chat/completions", &oai_req);
    assert!(head3.contains("200 OK"));

    // 7. Fail-open test: malformed JSON MUST pass through verbatim without crashing!
    let bad_json = "{not valid json at all";
    let (head4, _) = send_http("POST", "/v1/chat/completions", bad_json);
    assert!(head4.contains("200 OK"));

    // 8. Check GET /lattice/stats AND GET /lattice/artifact/<hash> lossless recovery!
    let (_, stats_body) = send_http("GET", "/lattice/stats", "");
    let stats_val: serde_json::Value = serde_json::from_str(&stats_body).expect("stats json");
    assert!(stats_val["tokens_saved"].as_u64().unwrap_or(0) > 1000);
    assert!(stats_val["volatile_zone0_hoists"].as_u64().unwrap_or(0) >= 3);
    assert!(stats_val["frozen_cache_replays"].as_u64().unwrap_or(0) >= 2);
    assert_eq!(stats_val["fail_open_passthroughs"].as_u64().unwrap_or(0), 1);
    assert!(stats_val["upstream_cached_tokens"].as_u64().unwrap_or(0) >= 950);

    let (art_head, art_body) = send_http("GET", &format!("/lattice/artifact/{raw_hash}"), "");
    assert!(art_head.contains("200 OK"));
    assert_eq!(art_body, big_json);

    shutdown.store(true, Ordering::Relaxed);
    let _ = proxy_thread.join();
    let _ = mock_handle.join();

    // Verify captured upstream payloads directly!
    let caps = captured_bodies.lock().expect("caps");
    assert_eq!(caps.len(), 4);
    let up1: serde_json::Value = serde_json::from_str(&caps[0].1).expect("up1");
    let up2: serde_json::Value = serde_json::from_str(&caps[1].1).expect("up2");
    // Zone-0 system prompt MUST be byte-identical across Turn 1 and Turn 2 despite rotating timestamp!
    assert_eq!(up1["system"], up2["system"]);
    assert!(up1["system"]
        .as_str()
        .unwrap_or("")
        .contains("<LATTICE_VOLATILE_TS_0>"));
    // Crushed JSON in Turn 1 and Turn 2 MUST be byte-identical (frozen prefix replay) and preserve needle 9777!
    let crushed1 = up1["messages"][0]["content"][0]["content"]
        .as_str()
        .expect("crushed1");
    let crushed2 = up2["messages"][0]["content"][0]["content"]
        .as_str()
        .expect("crushed2");
    assert_eq!(crushed1, crushed2);
    assert!(crushed1.contains("9777"));
    assert!(crushed1.len() < big_json.len() / 2);
    // Malformed JSON forwarded verbatim (fail-open)!
    assert_eq!(caps[3].1, bad_json);
}

#[test]
fn test_trace_replay_evaluator_sample_jsonl() {
    use lattice::bench::{built_in_sample_trace_jsonl, evaluate_trace_jsonl};

    let sample = built_in_sample_trace_jsonl();
    let report = evaluate_trace_jsonl("sample.jsonl", &sample, ModelSpec::anthropic_200k())
        .expect("eval sample");
    assert_eq!(report.summaries.len(), 3);
    let raw = &report.summaries[0];
    let lattice = &report.summaries[2];
    assert_eq!(lattice.crashes, 0);
    assert!(
        lattice.total_wire_tokens < raw.total_wire_tokens,
        "LATTICE ({}) must reduce wire tokens vs Raw ({})",
        lattice.total_wire_tokens,
        raw.total_wire_tokens
    );
    assert!(
        lattice.token_reduction_pct > 45.0,
        "Expected >45% wire token reduction on polyglot sample trace, got {:.1}%",
        lattice.token_reduction_pct
    );
    assert!(
        lattice.needle_retention_pct >= 99.9,
        "Expected 100% needle retention on sample trace, got {:.1}%",
        lattice.needle_retention_pct
    );
}
