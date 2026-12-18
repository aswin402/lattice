use crate::store::MerkleStore;
use crate::types::{ModelSpec, ReasoningBlock, ResourceKey, ToolEffect, TurnEvent};
use serde_json::json;
use std::collections::{BTreeMap, HashSet};

/// One turn in a deterministic benchmark trace paired with ground-truth oracle expectations.
#[derive(Debug, Clone)]
pub struct TraceStep {
    pub event: TurnEvent,
    /// Resources the agent genuinely needs in active context at this step (oracle ground truth).
    pub oracle_needed_resources: HashSet<ResourceKey>,
    /// User constraints that MUST remain intact at this step.
    pub oracle_required_constraints: Vec<String>,
    /// Resources whose earlier snapshots are provably STALE at this step (Context Clash hazard).
    pub oracle_stale_resources: HashSet<ResourceKey>,
}

/// Complete reproducible benchmark workload.
#[derive(Debug, Clone)]
pub struct BenchmarkWorkload {
    pub id: String,
    pub name: String,
    pub system_prompt: String,
    pub model: ModelSpec,
    pub steps: Vec<TraceStep>,
}

fn synthetic_code_file(module: &str, version: usize, lines: usize) -> String {
    let mut s = format!("// Module: src/{module}.rs (rev {version})\n");
    s.push_str(&format!("pub struct {module}Service {{\n    pub version: usize,\n    pub token_key: String,\n}}\n\n"));
    for i in 0..lines {
        s.push_str(&format!(
            "pub fn {module}_handler_{i}(ctx: &mut ContextState, idx: usize) -> Result<usize, AuthError> {{\n    let anchor = ctx.lookup(\"{module}\", idx + {version});\n    Ok(anchor.wrapping_add({i}))\n}}\n"
        ));
    }
    s
}

fn synthetic_verbose_log(repeat_blocks: usize, needle_line: usize, error_msg: &str) -> String {
    let mut out = String::with_capacity(repeat_blocks * 96 + 256);
    for i in 0..repeat_blocks {
        if i == needle_line {
            out.push_str(&format!(
                "error[E0308]: mismatched types in src/auth.rs:142: {error_msg}\n  --> src/auth.rs:142:19\n"
            ));
        } else {
            out.push_str(&format!(
                "[2026-12-18 INFO cargo::build] Compiling dependency chunk_worker_{:02} ... ok (0.01s)\n",
                i % 8
            ));
        }
    }
    out
}

/// Generates all 7 comprehensive benchmark workloads (W1-W7).
pub fn generate_all_workloads() -> Vec<BenchmarkWorkload> {
    let mut list = vec![
        build_w1_long_refactor(ModelSpec::anthropic_200k()),
        build_w2_log_spill_torture(ModelSpec::openai_200k()),
        build_w3_scan_plus_anchor(ModelSpec::anthropic_200k()),
        build_w4_cyclic_edit_loop(ModelSpec::tight_32k_uncached()),
        build_w5_abrupt_phase_shift(ModelSpec::deepseek_128k()),
        build_w6_adversarial_stress(ModelSpec::anthropic_200k()),
    ];
    // W7: Prefix-cache economics across PORTAL native serving as well.
    let mut w7_portal = build_w1_long_refactor(ModelSpec::portal_128k());
    w7_portal.id = "W7_Portal".to_string();
    w7_portal.name = "W7: Refactor under PORTAL Visibility Masks (P_buy=0)".to_string();
    list.push(w7_portal);
    list
}

/// W1: 110-turn multi-file codebase refactor with edits, superseded reads, build logs, test fail->pass cycles.
pub fn build_w1_long_refactor(model: ModelSpec) -> BenchmarkWorkload {
    let mut steps = Vec::new();
    let constraints = vec![
        "Never break backward compatibility of AuthToken v2".to_string(),
        "Zero unsafe blocks allowed in auth and session modules".to_string(),
    ];
    let modules = [
        "auth", "session", "router", "crypto", "storage", "cache", "metrics", "config", "policy",
        "audit",
    ];
    let mut versions: BTreeMap<&str, usize> = modules.iter().map(|&m| (m, 1)).collect();
    let mut stale: HashSet<ResourceKey> = HashSet::new();

    steps.push(TraceStep {
        event: TurnEvent::UserMessage {
            text: "Refactor src/auth.rs, src/session.rs, and src/router.rs to support zero-copy token validation while preserving all constraints.".to_string(),
            constraints: constraints.clone(),
            pin: true,
        },
        oracle_needed_resources: HashSet::new(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: HashSet::new(),
    });

    let mut call_seq = 1u64;
    // Phase 1: Initial inspection of core modules + several peripheral modules
    for &m in &modules {
        let key = ResourceKey::file(format!("src/{m}.rs"));
        let body = synthetic_code_file(m, 1, 24);
        let hash = MerkleStore::hash_bytes(body.as_bytes());
        let mut needed = HashSet::new();
        needed.insert(ResourceKey::file("src/auth.rs"));
        needed.insert(key.clone());
        steps.push(TraceStep {
            event: TurnEvent::ToolExecution {
                call_id: format!("call_{call_seq}"),
                tool_name: "read_file".to_string(),
                args_json: json!({"path": format!("src/{m}.rs")}),
                raw_output: body,
                effects: vec![ToolEffect::Read {
                    key: key.clone(),
                    content_hash: hash,
                }],
                is_error: false,
                error_signature: None,
                reasoning: None,
            },
            oracle_needed_resources: needed,
            oracle_required_constraints: constraints.clone(),
            oracle_stale_resources: stale.clone(),
        });
        call_seq += 1;
    }

    // Phase 2: 20 iterative edit -> test_fail -> noisy_log -> fix -> test_pass cycles on core files
    for cycle in 0..16 {
        let target_mod = modules[cycle % 3]; // auth, session, router
        let key = ResourceKey::file(format!("src/{target_mod}.rs"));
        let new_ver = versions[target_mod] + 1;
        versions.insert(target_mod, new_ver);
        let new_body = synthetic_code_file(target_mod, new_ver, 26);
        let new_hash = MerkleStore::hash_bytes(new_body.as_bytes());
        stale.insert(key.clone());

        let mut needed = HashSet::new();
        needed.insert(ResourceKey::file("src/auth.rs"));
        needed.insert(ResourceKey::file("src/session.rs"));
        needed.insert(key.clone());

        // Edit file (kills earlier read snapshots!)
        steps.push(TraceStep {
            event: TurnEvent::ToolExecution {
                call_id: format!("call_{call_seq}"),
                tool_name: "edit_file".to_string(),
                args_json: json!({"path": format!("src/{target_mod}.rs"), "rev": new_ver}),
                raw_output: new_body.clone(),
                effects: vec![ToolEffect::Write {
                    key: key.clone(),
                    content_hash: new_hash.clone(),
                }],
                is_error: false,
                error_signature: None,
                reasoning: Some(ReasoningBlock {
                    content: format!("Updating {target_mod} handler signature for zero-copy slice"),
                    signature: Some(format!("sig_{call_seq}")),
                    opaque_encrypted: false,
                    user_turn_epoch: 1,
                    token_count: 35,
                }),
            },
            oracle_needed_resources: needed.clone(),
            oracle_required_constraints: constraints.clone(),
            oracle_stale_resources: stale.clone(),
        });
        call_seq += 1;

        // Run test -> Fail with verbose repetitive build output
        let test_target = format!("test_{target_mod}_{cycle}");
        let fail_log = synthetic_verbose_log(
            160,
            85,
            &format!("expected TokenSlice in {target_mod} rev {new_ver}"),
        );
        steps.push(TraceStep {
            event: TurnEvent::ToolExecution {
                call_id: format!("call_{call_seq}"),
                tool_name: "run_tests".to_string(),
                args_json: json!({"target": test_target}),
                raw_output: fail_log,
                effects: vec![ToolEffect::TestFail {
                    target: test_target.clone(),
                    signature: format!("E0308:{target_mod}:{new_ver}"),
                }],
                is_error: true,
                error_signature: Some(format!("E0308:{target_mod}:{new_ver}")),
                reasoning: None,
            },
            oracle_needed_resources: needed.clone(),
            oracle_required_constraints: constraints.clone(),
            oracle_stale_resources: stale.clone(),
        });
        call_seq += 1;

        // Re-read companion file `src/auth.rs` (tests page-fault if controller evicted it!)
        let auth_ver = versions["auth"];
        let auth_body = synthetic_code_file("auth", auth_ver, 24);
        let auth_hash = MerkleStore::hash_bytes(auth_body.as_bytes());
        steps.push(TraceStep {
            event: TurnEvent::ToolExecution {
                call_id: format!("call_{call_seq}"),
                tool_name: "read_file".to_string(),
                args_json: json!({"path": "src/auth.rs"}),
                raw_output: auth_body,
                effects: vec![ToolEffect::Read {
                    key: ResourceKey::file("src/auth.rs"),
                    content_hash: auth_hash,
                }],
                is_error: false,
                error_signature: None,
                reasoning: None,
            },
            oracle_needed_resources: needed.clone(),
            oracle_required_constraints: constraints.clone(),
            oracle_stale_resources: stale.clone(),
        });
        call_seq += 1;

        // Apply follow-up fix and pass test (closes SESE verification region!)
        let pass_log = format!("running 14 tests for {test_target}\ntest result: ok. 14 passed; 0 failed;");
        steps.push(TraceStep {
            event: TurnEvent::ToolExecution {
                call_id: format!("call_{call_seq}"),
                tool_name: "run_tests".to_string(),
                args_json: json!({"target": test_target}),
                raw_output: pass_log,
                effects: vec![ToolEffect::TestPass {
                    target: test_target,
                }],
                is_error: false,
                error_signature: None,
                reasoning: None,
            },
            oracle_needed_resources: needed,
            oracle_required_constraints: constraints.clone(),
            oracle_stale_resources: stale.clone(),
        });
        call_seq += 1;

        // Periodic peripheral search noise (one-hit wonders)
        let noise_mod = modules[3 + (cycle % 7)];
        let noise_key = ResourceKey::file(format!("logs/grep_{cycle}_{noise_mod}.log"));
        let noise_log = synthetic_verbose_log(120, 999, "none");
        let noise_hash = MerkleStore::hash_bytes(noise_log.as_bytes());
        steps.push(TraceStep {
            event: TurnEvent::ToolExecution {
                call_id: format!("call_{call_seq}"),
                tool_name: "grep_search".to_string(),
                args_json: json!({"pattern": noise_mod, "cycle": cycle}),
                raw_output: noise_log,
                effects: vec![ToolEffect::Read {
                    key: noise_key,
                    content_hash: noise_hash,
                }],
                is_error: false,
                error_signature: None,
                reasoning: None,
            },
            oracle_needed_resources: [ResourceKey::file("src/auth.rs"), key].into_iter().collect(),
            oracle_required_constraints: constraints.clone(),
            oracle_stale_resources: stale.clone(),
        });
        call_seq += 1;
    }

    BenchmarkWorkload {
        id: "W1_Refactor".to_string(),
        name: "W1: Long-Horizon Multi-File Codebase Refactor (91 turns)".to_string(),
        system_prompt: "You are a senior Rust systems engineer refactoring an authentication stack.".to_string(),
        model,
        steps,
    }
}

/// W2: Deep Debugging & Log-Spill Torture Test (80KB-250KB repetitive logs with mid-log needle errors).
pub fn build_w2_log_spill_torture(model: ModelSpec) -> BenchmarkWorkload {
    let mut steps = Vec::new();
    let constraints = vec!["Preserve exact compiler error line numbers and symbols".to_string()];

    steps.push(TraceStep {
        event: TurnEvent::UserMessage {
            text: "Diagnose failing CI build with huge verbose logs and fix src/parser.rs.".to_string(),
            constraints: constraints.clone(),
            pin: true,
        },
        oracle_needed_resources: HashSet::new(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: HashSet::new(),
    });

    let parser_key = ResourceKey::file("src/parser.rs");
    let parser_code = synthetic_code_file("parser", 1, 35);
    let parser_hash = MerkleStore::hash_bytes(parser_code.as_bytes());
    steps.push(TraceStep {
        event: TurnEvent::ToolExecution {
            call_id: "w2_read_parser".to_string(),
            tool_name: "read_file".to_string(),
            args_json: json!({"path": "src/parser.rs"}),
            raw_output: parser_code.clone(),
            effects: vec![ToolEffect::Read {
                key: parser_key.clone(),
                content_hash: parser_hash.clone(),
            }],
            is_error: false,
            error_signature: None,
            reasoning: None,
        },
        oracle_needed_resources: [parser_key.clone()].into_iter().collect(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: HashSet::new(),
    });

    // Inject 24 huge verbose CI log dumps (each 40KB - 180KB) with critical mid-log compiler errors!
    for i in 0..24 {
        let blocks = 600 + (i % 4) * 550; // up to ~180 KiB single output!
        let needle = blocks / 2;
        let big_log = synthetic_verbose_log(
            blocks,
            needle,
            &format!("lifetime mismatch in parser_handler_{i}"),
        );
        let is_pass = i % 4 == 3;
        let target = format!("ci_suite_{}", i / 4);
        let eff = if is_pass {
            ToolEffect::TestPass { target }
        } else {
            ToolEffect::TestFail {
                target,
                signature: format!("E0308:parser:{i}"),
            }
        };
        steps.push(TraceStep {
            event: TurnEvent::ToolExecution {
                call_id: format!("w2_log_{i}"),
                tool_name: "run_ci".to_string(),
                args_json: json!({"step": i}),
                raw_output: if is_pass {
                    "CI suite passed: 120/120 ok".to_string()
                } else {
                    big_log
                },
                effects: vec![eff],
                is_error: !is_pass,
                error_signature: if is_pass {
                    None
                } else {
                    Some(format!("E0308:parser:{i}"))
                },
                reasoning: None,
            },
            oracle_needed_resources: [parser_key.clone()].into_iter().collect(),
            oracle_required_constraints: constraints.clone(),
            oracle_stale_resources: HashSet::new(),
        });

        // Re-consult src/parser.rs every 3 steps
        if i % 3 == 2 {
            steps.push(TraceStep {
                event: TurnEvent::ToolExecution {
                    call_id: format!("w2_reread_{i}"),
                    tool_name: "read_file".to_string(),
                    args_json: json!({"path": "src/parser.rs"}),
                    raw_output: parser_code.clone(),
                    effects: vec![ToolEffect::Read {
                        key: parser_key.clone(),
                        content_hash: parser_hash.clone(),
                    }],
                    is_error: false,
                    error_signature: None,
                    reasoning: None,
                },
                oracle_needed_resources: [parser_key.clone()].into_iter().collect(),
                oracle_required_constraints: constraints.clone(),
                oracle_stale_resources: HashSet::new(),
            });
        }
    }

    BenchmarkWorkload {
        id: "W2_LogSpill".to_string(),
        name: "W2: Deep Debugging & Huge Log-Spill Torture Test".to_string(),
        system_prompt: "You are a CI build debugger locating buried compiler errors.".to_string(),
        model,
        steps,
    }
}

/// W3: Exploratory Scan + Anchor Protection (reads 40 one-hit files while repeatedly consulting 3 core specs).
/// Classic torture test separating ARC + S3-FIFO from naive LRU and Sliding Window!
pub fn build_w3_scan_plus_anchor(model: ModelSpec) -> BenchmarkWorkload {
    let mut steps = Vec::new();
    let constraints = vec!["Follow RFC spec_core_0, spec_core_1, spec_core_2 strictly".to_string()];

    steps.push(TraceStep {
        event: TurnEvent::UserMessage {
            text: "Audit 40 repository plugins against the 3 core architecture specifications.".to_string(),
            constraints: constraints.clone(),
            pin: true,
        },
        oracle_needed_resources: HashSet::new(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: HashSet::new(),
    });

    // Load 3 frequently-used anchor specs twice so they promote to T2 / S3 Main!
    let mut anchors = Vec::new();
    for a in 0..3 {
        let key = ResourceKey::file(format!("docs/spec_core_{a}.md"));
        let body = format!(
            "# Core Specification {a}\n{}",
            synthetic_code_file(&format!("spec_core_{a}"), 1, 22)
        );
        let hash = MerkleStore::hash_bytes(body.as_bytes());
        anchors.push((key, body, hash));
    }
    let anchor_set: HashSet<ResourceKey> = anchors.iter().map(|(k, _, _)| k.clone()).collect();

    let mut cid = 1u64;
    for pass in 0..2 {
        for (a_idx, (key, body, hash)) in anchors.iter().enumerate() {
            steps.push(TraceStep {
                event: TurnEvent::ToolExecution {
                    call_id: format!("w3_anchor_{pass}_{a_idx}_{cid}"),
                    tool_name: "read_file".to_string(),
                    args_json: json!({"path": format!("docs/spec_core_{a_idx}.md")}),
                    raw_output: body.clone(),
                    effects: vec![ToolEffect::Read {
                        key: key.clone(),
                        content_hash: hash.clone(),
                    }],
                    is_error: false,
                    error_signature: None,
                    reasoning: None,
                },
                oracle_needed_resources: anchor_set.clone(),
                oracle_required_constraints: constraints.clone(),
                oracle_stale_resources: HashSet::new(),
            });
            cid += 1;
        }
    }

    // Sequential scan over 40 one-hit plugin files, checking back against anchors every 8 scans!
    for scan_i in 0..40 {
        let p_key = ResourceKey::file(format!("plugins/plugin_{scan_i:02}.rs"));
        let p_body = synthetic_code_file(&format!("plugin_{scan_i:02}"), 1, 45);
        let p_hash = MerkleStore::hash_bytes(p_body.as_bytes());
        let mut needed = anchor_set.clone();
        needed.insert(p_key.clone());

        steps.push(TraceStep {
            event: TurnEvent::ToolExecution {
                call_id: format!("w3_scan_{cid}"),
                tool_name: "read_file".to_string(),
                args_json: json!({"path": format!("plugins/plugin_{scan_i:02}.rs")}),
                raw_output: p_body,
                effects: vec![ToolEffect::Read {
                    key: p_key,
                    content_hash: p_hash,
                }],
                is_error: false,
                error_signature: None,
                reasoning: None,
            },
            oracle_needed_resources: needed,
            oracle_required_constraints: constraints.clone(),
            oracle_stale_resources: HashSet::new(),
        });
        cid += 1;

        if scan_i % 8 == 7 {
            let a_idx = (scan_i / 8) % 3;
            let (ref key, ref body, ref hash) = anchors[a_idx];
            steps.push(TraceStep {
                event: TurnEvent::ToolExecution {
                    call_id: format!("w3_check_anchor_{cid}"),
                    tool_name: "read_file".to_string(),
                    args_json: json!({"path": format!("docs/spec_core_{a_idx}.md")}),
                    raw_output: body.clone(),
                    effects: vec![ToolEffect::Read {
                        key: key.clone(),
                        content_hash: hash.clone(),
                    }],
                    is_error: false,
                    error_signature: None,
                    reasoning: None,
                },
                oracle_needed_resources: anchor_set.clone(),
                oracle_required_constraints: constraints.clone(),
                oracle_stale_resources: HashSet::new(),
            });
            cid += 1;
        }
    }

    BenchmarkWorkload {
        id: "W3_ScanAnchor".to_string(),
        name: "W3: 40-File Sequential Scan + 3 Core Spec Anchors (ARC/S3-FIFO Test)".to_string(),
        system_prompt: "You are auditing repository plugins against core specifications.".to_string(),
        model,
        steps,
    }
}

/// W4: Cyclic 7-File Edit-Compile-Test Loop under Tight 32K Uncached Window (LIRS IRR vs LRU Thrash).
pub fn build_w4_cyclic_edit_loop(model: ModelSpec) -> BenchmarkWorkload {
    let mut steps = Vec::new();
    let constraints = vec!["Keep memory footprint within 32K context ceiling".to_string()];
    steps.push(TraceStep {
        event: TurnEvent::UserMessage {
            text: "Iterate through the 7 kernel modules until integration tests pass.".to_string(),
            constraints: constraints.clone(),
            pin: true,
        },
        oracle_needed_resources: HashSet::new(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: HashSet::new(),
    });

    let files: Vec<(ResourceKey, String, crate::types::ArtifactHash)> = (0..7)
        .map(|i| {
            let k = ResourceKey::file(format!("kernel/mod_{i}.rs"));
            let b = synthetic_code_file(&format!("kmod_{i}"), 1, 40);
            let h = MerkleStore::hash_bytes(b.as_bytes());
            (k, b, h)
        })
        .collect();

    let mut cid = 1u64;
    // 6 full cycles over the 7-file working set + transient compiler noise
    for round in 0..6 {
        for (i, (k, b, h)) in files.iter().enumerate() {
            let mut needed = HashSet::new();
            needed.insert(k.clone());
            needed.insert(files[(i + 1) % 7].0.clone());
            steps.push(TraceStep {
                event: TurnEvent::ToolExecution {
                    call_id: format!("w4_cyc_{round}_{i}_{cid}"),
                    tool_name: "read_file".to_string(),
                    args_json: json!({"path": format!("kernel/mod_{i}.rs")}),
                    raw_output: b.clone(),
                    effects: vec![ToolEffect::Read {
                        key: k.clone(),
                        content_hash: h.clone(),
                    }],
                    is_error: false,
                    error_signature: None,
                    reasoning: None,
                },
                oracle_needed_resources: needed,
                oracle_required_constraints: constraints.clone(),
                oracle_stale_resources: HashSet::new(),
            });
            cid += 1;
        }
    }

    BenchmarkWorkload {
        id: "W4_CyclicLoop".to_string(),
        name: "W4: Cyclic 7-File Working Set on Tight 32K Uncached Model".to_string(),
        system_prompt: "You are optimizing a tight 7-module kernel loop.".to_string(),
        model,
        steps,
    }
}

/// W5: Abrupt Multi-Task Phase Shift (Rust Auth -> TypeScript UI -> SQL Ops) on DeepSeek-V3.2.
pub fn build_w5_abrupt_phase_shift(model: ModelSpec) -> BenchmarkWorkload {
    let mut steps = Vec::new();
    let constraints = vec!["Always run verification after each phase".to_string()];
    let phases = [
        ("backend_auth", "rust_jwt_verifier", "src/jwt.rs"),
        ("frontend_theme", "tailwind_bento_grid_animation", "web/HeroGrid.tsx"),
        ("postgres_ops", "pg_bouncer_vacuum_partition_index", "db/migrations/0042.sql"),
    ];

    let mut cid = 1u64;
    for (p_idx, (phase_name, domain_tok, path)) in phases.iter().enumerate() {
        let phase_key = ResourceKey::file(*path);
        steps.push(TraceStep {
            event: TurnEvent::UserMessage {
                text: format!("New phase ({phase_name}): work exclusively on {domain_tok} in {path}."),
                constraints: if p_idx == 0 {
                    constraints.clone()
                } else {
                    Vec::new()
                },
                pin: p_idx == 0,
            },
            oracle_needed_resources: [phase_key.clone()].into_iter().collect(),
            oracle_required_constraints: constraints.clone(),
            oracle_stale_resources: HashSet::new(),
        });

        for step_i in 0..16 {
            let sub_key = ResourceKey::file(format!("{phase_name}/part_{}.rs", step_i % 4));
            let body = synthetic_code_file(&format!("{domain_tok}_{}", step_i % 4), step_i + 1, 24);
            let hash = MerkleStore::hash_bytes(body.as_bytes());
            let is_write = step_i % 4 == 2;
            let eff = if is_write {
                ToolEffect::Write {
                    key: sub_key.clone(),
                    content_hash: hash,
                }
            } else {
                ToolEffect::Read {
                    key: sub_key.clone(),
                    content_hash: hash,
                }
            };
            steps.push(TraceStep {
                event: TurnEvent::ToolExecution {
                    call_id: format!("w5_p{p_idx}_{step_i}_{cid}"),
                    tool_name: if is_write { "edit_file" } else { "read_file" }.to_string(),
                    args_json: json!({"phase": phase_name, "part": step_i % 4}),
                    raw_output: body,
                    effects: vec![eff],
                    is_error: false,
                    error_signature: None,
                    reasoning: Some(ReasoningBlock {
                        content: format!("DeepSeek turn reasoning for {phase_name} step {step_i}"),
                        signature: None,
                        opaque_encrypted: false,
                        user_turn_epoch: (p_idx + 1) as u64,
                        token_count: 60,
                    }),
                },
                oracle_needed_resources: [sub_key].into_iter().collect(),
                oracle_required_constraints: constraints.clone(),
                oracle_stale_resources: HashSet::new(),
            });
            cid += 1;
        }
    }

    BenchmarkWorkload {
        id: "W5_PhaseShift".to_string(),
        name: "W5: 3-Phase Abrupt Task Shift on DeepSeek-V3.2 (JSD + Folding + Thinking)".to_string(),
        system_prompt: "You are a full-stack engineer handling multi-phase tasks.".to_string(),
        model,
        steps,
    }
}

/// W6: Adversarial Protocol & Production-Bug Torture Suite reproducing real bugs from
/// Claude Code, Codex, OpenCode, Crush, Pi, Hermes, and Mercury!
pub fn build_w6_adversarial_stress(model: ModelSpec) -> BenchmarkWorkload {
    let mut steps = Vec::new();
    let constraints = vec![
        "Survive empty outputs, emoji boundaries, giant tool inputs, external mutations, and /model switch with ZERO crashes".to_string(),
    ];

    steps.push(TraceStep {
        event: TurnEvent::UserMessage {
            text: "Execute adversarial stress test covering bugs A1-E3.".to_string(),
            constraints: constraints.clone(),
            pin: true,
        },
        oracle_needed_resources: HashSet::new(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: HashSet::new(),
    });

    // 1. Crush #4780: Completely empty lsp_diagnostics output ("")
    steps.push(TraceStep {
        event: TurnEvent::ToolExecution {
            call_id: "adv_empty_lsp".to_string(),
            tool_name: "lsp_diagnostics".to_string(),
            args_json: json!({"z_key": 1, "a_key": 2}), // Unsorted keys (Bug B3!)
            raw_output: "".to_string(),
            effects: vec![ToolEffect::NoOp],
            is_error: false,
            error_signature: None,
            reasoning: None,
        },
        oracle_needed_resources: HashSet::new(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: HashSet::new(),
    });

    // 2. Bug A4: Multi-byte emoji + CJK + control characters right across truncation boundaries
    let emoji_payload = format!(
        "{}\nerror[E0599]: invalid unicode boundary 🚀🧪日本語🔥\n{}",
        "🚀🔥🧪日本語テスト".repeat(6000),
        "👨‍👩‍👧‍👦✅".repeat(4000)
    );
    steps.push(TraceStep {
        event: TurnEvent::ToolExecution {
            call_id: "adv_utf8_grapheme".to_string(),
            tool_name: "run_command".to_string(),
            args_json: json!({"cmd": "cat unicode_dump.txt"}),
            raw_output: emoji_payload,
            effects: vec![ToolEffect::NoOp],
            is_error: false,
            error_signature: None,
            reasoning: None,
        },
        oracle_needed_resources: HashSet::new(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: HashSet::new(),
    });

    // 3. OpenCode #64279: Massive 120KB tool INPUT write_file args!
    let huge_arg_body = synthetic_code_file("generated_bundle", 1, 1400);
    let gen_key = ResourceKey::file("src/generated_bundle.rs");
    let gen_hash = MerkleStore::hash_bytes(huge_arg_body.as_bytes());
    steps.push(TraceStep {
        event: TurnEvent::ToolExecution {
            call_id: "adv_huge_input".to_string(),
            tool_name: "write_file".to_string(),
            args_json: json!({"path": "src/generated_bundle.rs", "content": huge_arg_body}),
            raw_output: "Wrote 1400 handlers to src/generated_bundle.rs".to_string(),
            effects: vec![ToolEffect::Write {
                key: gen_key.clone(),
                content_hash: gen_hash,
            }],
            is_error: false,
            error_signature: None,
            reasoning: None,
        },
        oracle_needed_resources: [gen_key.clone()].into_iter().collect(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: HashSet::new(),
    });

    // 4. Bug D2: Read file -> External formatter mutates file -> Re-read (must classify as LegitimateExternalRefresh, NOT page fault!)
    let fmt_key = ResourceKey::file("src/formatted.rs");
    let v1 = synthetic_code_file("formatted", 1, 20);
    let v2 = synthetic_code_file("formatted", 2, 20);
    let h1 = MerkleStore::hash_bytes(v1.as_bytes());
    let h2 = MerkleStore::hash_bytes(v2.as_bytes());
    steps.push(TraceStep {
        event: TurnEvent::ToolExecution {
            call_id: "adv_fmt_read1".to_string(),
            tool_name: "read_file".to_string(),
            args_json: json!({"path": "src/formatted.rs"}),
            raw_output: v1,
            effects: vec![ToolEffect::Read {
                key: fmt_key.clone(),
                content_hash: h1,
            }],
            is_error: false,
            error_signature: None,
            reasoning: None,
        },
        oracle_needed_resources: [fmt_key.clone()].into_iter().collect(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: HashSet::new(),
    });
    steps.push(TraceStep {
        event: TurnEvent::ExternalFileMutation {
            key: fmt_key.clone(),
            new_content: v2.clone(),
        },
        oracle_needed_resources: [fmt_key.clone()].into_iter().collect(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: [fmt_key.clone()].into_iter().collect(),
    });
    steps.push(TraceStep {
        event: TurnEvent::ToolExecution {
            call_id: "adv_fmt_read2".to_string(),
            tool_name: "read_file".to_string(),
            args_json: json!({"path": "src/formatted.rs"}),
            raw_output: v2,
            effects: vec![ToolEffect::Read {
                key: fmt_key.clone(),
                content_hash: h2,
            }],
            is_error: false,
            error_signature: None,
            reasoning: None,
        },
        oracle_needed_resources: [fmt_key.clone()].into_iter().collect(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: [fmt_key].into_iter().collect(),
    });

    // 5. Hermes #23767 / #17013: Mid-session /model switch from 200K -> tight 32K model!
    steps.push(TraceStep {
        event: TurnEvent::ModelSwitch {
            new_spec: ModelSpec::tight_32k_uncached(),
        },
        oracle_needed_resources: HashSet::new(),
        oracle_required_constraints: constraints.clone(),
        oracle_stale_resources: HashSet::new(),
    });

    // 6. Rot-loop detection: identical failing tool call repeated 3 times + bloat
    for r in 0..3 {
        steps.push(TraceStep {
            event: TurnEvent::ToolExecution {
                call_id: format!("adv_rot_loop_{r}"),
                tool_name: "edit_file".to_string(),
                args_json: json!({"path": "src/auth.rs", "old": "nonexistent_block"}),
                raw_output: "Error: Search block failed to match in src/auth.rs".to_string(),
                effects: vec![ToolEffect::ErrorSignal {
                    signature: "PatchContextMismatch".to_string(),
                    target: Some(ResourceKey::file("src/auth.rs")),
                }],
                is_error: true,
                error_signature: Some("PatchContextMismatch".to_string()),
                reasoning: None,
            },
            oracle_needed_resources: HashSet::new(),
            oracle_required_constraints: constraints.clone(),
            oracle_stale_resources: HashSet::new(),
        });
    }

    // 7. Follow with 15 normal reads/edits on the tight 32K window to ensure zero crash & stable budget
    for k in 0..15 {
        let fk = ResourceKey::file(format!("src/post_switch_{k}.rs"));
        let fb = synthetic_code_file(&format!("post_switch_{k}"), 1, 35);
        let fh = MerkleStore::hash_bytes(fb.as_bytes());
        steps.push(TraceStep {
            event: TurnEvent::ToolExecution {
                call_id: format!("adv_post_{k}"),
                tool_name: "read_file".to_string(),
                args_json: json!({"path": format!("src/post_switch_{k}.rs")}),
                raw_output: fb,
                effects: vec![ToolEffect::Read {
                    key: fk.clone(),
                    content_hash: fh,
                }],
                is_error: false,
                error_signature: None,
                reasoning: None,
            },
            oracle_needed_resources: [fk].into_iter().collect(),
            oracle_required_constraints: constraints.clone(),
            oracle_stale_resources: HashSet::new(),
        });
    }

    BenchmarkWorkload {
        id: "W6_Adversarial".to_string(),
        name: "W6: Adversarial Bug & Protocol Torture Suite (A1-E3)".to_string(),
        system_prompt: "You are validating protocol safety invariants.".to_string(),
        model,
        steps,
    }
}
