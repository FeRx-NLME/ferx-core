pub mod api;
pub mod build_info;
pub mod cancel;
#[cfg(feature = "survival")]
pub mod categorical;
pub(crate) mod cold_sort;
pub(crate) mod columns;
pub(crate) mod covariate_stats;
pub mod diagnostics;
pub(crate) mod dosing;
pub mod edit;
pub(crate) mod entry_refusals;
pub mod environment;
pub mod estimation;
pub mod frem;
pub mod io;
pub(crate) mod levels;
#[cfg(feature = "markov")]
pub mod markov;
pub(crate) mod model_checks;
pub mod model_selection;
pub mod nn;
pub(crate) mod occasions;
pub mod ode;
pub(crate) mod par;
pub mod parser;
pub mod pk;
pub(crate) mod pool;
pub mod propensity_match;
pub(crate) mod rng;
pub(crate) mod scratch;
pub mod sens;
pub(crate) mod serde_nalgebra;
pub mod sim;
pub mod stats;
pub mod suggest_start;
#[cfg(feature = "survival")]
pub mod survival;
#[cfg(feature = "survival")]
pub(crate) mod tte_records;
pub mod types;

// Deprecated in favour of `bind_from_fit` (#1619); kept for callers pinned to it.
#[allow(deprecated)]
pub use api::bind_theta_levels_from_fit;
pub use api::{
    bind_from_fit, bind_theta_levels, check_model_data, check_model_data_warnings,
    check_model_options, configure_global_thread_pool, decompose_adaptive, decompose_contrast, fit,
    fit_from_files, install_on_engine_pool, layout_from_fit, predict, predict_diag, prepare_run,
    prepare_run_with_inits, read_population_with, read_population_with_source, resolve_data_path,
    run_model_simulate, run_model_simulate_with_overrides, run_model_with_data,
    run_model_with_data_inits, run_model_with_overrides, simulate, simulate_adaptive,
    simulate_adaptive_from_spec, simulate_adaptive_from_spec_with_inputs,
    simulate_adaptive_with_inputs, simulate_at_etas_diag, simulate_with_options,
    simulate_with_options_diag, simulate_with_seed, simulate_with_uncertainty,
    simulate_with_uncertainty_diag, summarize_adaptive, summarize_contrast, theta_level_map,
    theta_level_values, validate_model_file, validate_model_file_with, AdaptiveArmLabels,
    AdaptiveBandStatus, AdaptiveComponentStatus, AdaptiveContrast, AdaptiveDecomposition,
    AdaptiveDecompositionSkip, AdaptiveInputs, AdaptivePopulationSummary,
    AdaptivePredictionInterval, AdaptiveQuantiles, AdaptiveRunManifest, AdaptiveSimulateOptions,
    AdaptiveSimulationResult, AdaptiveSummaryBand, AdaptiveSummaryMetric, AdaptiveSummaryOptions,
    AdaptiveSummaryRow, AdaptiveSummaryStatistic, AdaptiveVarianceComponent, AdaptiveVarianceLayer,
    AdaptiveVarianceScope, DrawnParameters, PoolPlan, PredictionOutput, PredictionResult,
    PreparedRun, ReaderSettings, RunOverrides, SimulateOptions, SimulateUncertaintyOptions,
    SimulatedParameters, SimulatedSubjectParameters, SimulationOutput, SimulationResult,
    SuppliedEtas, UncertaintySpec, UnmatchedSubjects, FIT_RAYON_STACK_SIZE,
};
pub use cancel::CancelFlag;
pub use diagnostics::{CheckReport, Diagnostic, EngineError, Severity};
pub use environment::EnvironmentInfo;
pub use estimation::fit_inputs::ScoringSettings;
pub use estimation::run_covariance::run_covariance;
pub use estimation::run_sir::run_sir;
pub use estimation::uncertainty_samples::UncertaintyMethod;
pub use frem::{prepare_frem, FremDataInfo, FremFitInit, FremPrepareResult};
pub use io::data_source::DataSource;
pub use io::datareader::{read_nonmem_csv, read_nonmem_csv_with_covariates};
pub use io::model_source::ModelSource;
pub use model_selection::{
    bic, check_strictness, estimate_near_boundary, max_abs_correlation, natural_scale_covariance,
    stalled_at_init, BicType, Strictness, StrictnessVerdict,
};
pub use parser::model_parser::{
    apply_method_option, known_block_names, parse_full_model_file, parse_method_token,
    parse_model_file, parse_model_string, ODE_INIT_REJECTED_BUILTINS, ODE_INIT_SCOPE_BUILTINS,
};
pub use propensity_match::MatchMethod;
// Adaptive (feedback) dosing vocabulary (#391). Re-exported at the crate root so
// the public `simulate_adaptive` API — its controller, monitors, and the fields
// of `AdaptiveSimulationResult` (`ledger` / `decisions`) — is usable without
// reaching into the `sim::adaptive` module path.
pub use sim::adaptive::{
    AdaptiveAction, AdaptiveDosingSpec, AdaptiveRoute, AdaptiveRule, AdaptiveSubjectMetrics,
    Comparison, ControllerCtx, DecisionLogEntry, DecisionOutcome, DoseAction, DoseLedgerEntry,
    DoseStep, IntervalStep, MonitorSpec, ObserveMode, ObservedSignal,
};
pub use suggest_start::{inits_from_nca, NcaInit, SuggestedStart};
pub use types::*;

#[cfg(feature = "survival")]
pub use api::{
    predict_categorical, predict_survival, predict_survival_at_etas_diag, predict_survival_diag,
    SurvivalPredictionOutput, SurvivalPredictionResult,
};
// Cumulative-incidence VPC of competing risks: every cause's Aalen–Johansen curve (#1887).
#[cfg(feature = "survival")]
pub use api::{vpc_cif, CifCauseBand, CifVpc, CifVpcBand, CifVpcStratum, VpcCifOptions};
// Kaplan–Meier mean covariate VPC of a single-event TTE endpoint (#1886).
#[cfg(feature = "survival")]
pub use api::{vpc_kmmc, KmmcVpc, KmmcVpcStratum, VpcKmmcOptions};
// VPC of a repeated-events endpoint: mean cumulative function and Kaplan–Meier by
// event order (#1886).
#[cfg(feature = "survival")]
pub use api::{vpc_rtte, RtteMcfBand, RtteOrderBand, RtteVpc, RtteVpcStratum, VpcRtteOptions};
// Kaplan–Meier VPC of a single-event TTE endpoint (#1886).
#[cfg(feature = "survival")]
pub use api::{
    vpc_tte, TteVpc, TteVpcStratum, VpcCensoring, VpcGrid, VpcStratify, VpcTteOptions,
    VPC_TTE_MAX_STRATA,
};

/// Positive proof that the `debug_assert!` guards in this crate are LIVE
/// (#344, #1248).
///
/// `release`, `ci-test` and `ci-fast` all leave `debug-assertions` off, so all ~180
/// `debug_assert!`s compile to nothing there. `[profile.ci-cov]` turns them on, and
/// the two per-PR coverage jobs build under it — which both runs the guards and
/// stops their condition lines being regions that can never execute, the
/// permanently-missed patch lines of #1248.
///
/// That is an invariant held by *absence*, which is the fragile kind. Nothing in a
/// test result distinguishes a build with the guards live from one without: a
/// `[profile.ci-cov] debug-assertions = false` in `Cargo.toml`, a
/// `CARGO_PROFILE_CI_COV_DEBUG_ASSERTIONS=false` in the workflow environment, or a
/// `--profile` that quietly reverted to `ci-fast` would neuter the whole thing while
/// all 4366 tests and every preflight-contract test stayed green. The gate would
/// then be exactly the no-op #344 was filed to replace.
///
/// So each caller arms this canary explicitly — `FERX_REQUIRE_DEBUG_ASSERTIONS=1`,
/// on the coverage steps in `ci.yml` and in the argument vector of
/// `tools/preflight.sh`'s `debug-assertions` group (visible in `--list`, and
/// asserted by `tests/preflight_owns_the_fast_gates.rs`) — and the canary fails the
/// run when the guards turn out to be dead.
#[cfg(test)]
#[path = "lib_tests.rs"]
mod debug_assertion_canary;

/// Model texts shared by test modules (written once instead of per test).
#[cfg(test)]
pub(crate) mod test_models;
