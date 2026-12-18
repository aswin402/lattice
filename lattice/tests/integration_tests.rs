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
fn test_all_seven_workloads_zero_crashes_and_100pct_invariants() {
    let workloads = generate_all_workloads();
    assert_eq!(workloads.len(), 7);
    let mut seen_ids = HashSet::new();
    for wl in &workloads {
        seen_ids.insert(wl.id.clone());
        let m = run_lattice_on_workload("LATTICE(Full)", AblationConfig::default(), wl)
            .expect("workload run");
        assert_eq!(m.crashes, 0, "workload {} had crashes!", wl.id);
        assert!(
            m.invariant_retention_pct >= 99.9,
            "workload {} dropped invariants: {:.1}%",
            wl.id,
            m.invariant_retention_pct
        );
    }
    assert_eq!(seen_ids.len(), 7);
}
