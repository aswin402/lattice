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
fn test_all_nine_workloads_zero_crashes_and_100pct_invariants() {
    let workloads = generate_all_workloads();
    assert_eq!(workloads.len(), 9);
    let mut seen_ids = HashSet::new();
    let mut sum_v002 = 0.0;
    let mut sum_v001 = 0.0;
    for wl in &workloads {
        seen_ids.insert(wl.id.clone());
        let m = run_lattice_on_workload("LATTICE(v0.0.2)", AblationConfig::default(), wl)
            .expect("workload run v0.0.2");
        let m_old = run_lattice_on_workload(
            "LATTICE(v0.0.1)",
            AblationConfig::v0_0_1_reference(),
            wl,
        )
        .expect("workload run v0.0.1");
        assert_eq!(m.crashes, 0, "workload {} had crashes!", wl.id);
        assert_eq!(m_old.crashes, 0, "v0.0.1 workload {} had crashes!", wl.id);
        assert!(
            m.invariant_retention_pct >= 99.9,
            "workload {} dropped invariants: {:.1}%",
            wl.id,
            m.invariant_retention_pct
        );
        sum_v002 += m.goldilocks_score;
        sum_v001 += m_old.goldilocks_score;
    }
    assert_eq!(seen_ids.len(), 9);
    assert!(
        sum_v002 > sum_v001,
        "v0.0.2 grand mean ({:.2}) should exceed v0.0.1 ({:.2})",
        sum_v002 / 9.0,
        sum_v001 / 9.0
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
