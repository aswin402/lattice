pub mod baselines;
pub mod eval;
pub mod metrics;
pub mod runner;
pub mod workloads;

pub use baselines::{run_baseline, BaselineKind};
pub use eval::{
    built_in_sample_trace_jsonl, evaluate_trace_file, evaluate_trace_jsonl,
    format_trace_eval_report, probe_live_http_endpoint, ReplayTurn, TraceEvalReport,
    TraceEvalSummary,
};
pub use metrics::{mcnemar_exact_p, McNemarReport, StrategyMetrics, TurnSample};
pub use runner::{
    format_results_table, run_ablation_suite, run_full_benchmark_suite, run_lattice_on_workload,
};
pub use workloads::{generate_all_workloads, BenchmarkWorkload, TraceStep};
