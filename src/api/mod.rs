use crate::diagnostics::{CheckReport, Diagnostic};
use crate::io::datareader::{ERR_COV_MISSING_COLUMNS, ERR_COV_NON_NUMERIC};
use crate::pk;
use crate::types::*;
#[allow(unused_imports)]
use ferx_model::internal::*;
#[cfg(test)]
use nalgebra::{DMatrix, DVector};
use std::path::Path;

// ── validation subsystem (extracted verbatim; see src/api/validation.rs) ──
pub(crate) mod validation;
// `check_covariates` / `check_kappa_weights` / `check_residual_magnitude` are the
// *parts* of `check_simulation_data` (#1083). Production now calls the bundle, so
// the parts are re-exported for the unit tests that pin each one's message
// individually — hence the allow, which would otherwise fire on a non-test build.
#[allow(unused_imports)]
pub(crate) use crate::occasions::apply_iov_occasion_rule;
#[cfg(feature = "markov")]
pub(crate) use validation::check_ctmm_time_dependent_pk_diags;
pub(crate) use validation::{
    all_uncertainty_draws_skipped_diags, check_simulation_iov_occasions,
    check_simulation_iov_single_occasion, frem_drawn_eta_warning, max_obs_dose_occasions,
    no_occasion_warning, twinless_absorption_closed_form, uncertainty_draws_skipped_warning,
    with_derived_occasions, SimulatedFlipFlopTally,
};
#[allow(unused_imports)]
pub(crate) use validation::{
    check_absorption_closed_form_support, check_absorption_closed_form_support_diags,
    check_absorption_dosing, check_absorption_flip_flop_no_twin,
    check_absorption_flip_flop_no_twin_diags, check_analytic_readout_support,
    check_covariate_levels, check_covariate_model_bound, check_covariates, check_derived_names,
    check_dose_compartments, check_endpoint_routing, check_kappa_weights,
    check_level_index_columns, check_modeled_dose_rates, check_ode_method_linear,
    check_packed_start_in_box, check_per_cmt_scaling, check_residual_magnitude,
    check_simulation_data, check_unbound_theta_levels, check_variance_init_rails,
    unbound_level_refusal, LevelDataEntry, UnboundLevelsEntry,
};
pub use validation::{
    check_experimental_features, check_model_data, check_model_data_rule,
    check_model_data_warnings, check_model_options, validate_model_file, validate_model_file_with,
    validate_output_columns,
};
#[cfg(feature = "survival")]
pub(crate) use validation::{check_rtte_records_diags, check_survival_tv_covariates};
pub(crate) use validation::{data_read_diagnostic, model_source_refusal};
// The `Option<String>` core the `_diags` form wraps; only its unit tests read it directly.
#[cfg(all(test, feature = "markov"))]
pub(crate) use validation::check_ctmm_time_dependent_pk;

// ── production submodules (peeled from this file) ──
mod adaptive;
mod adaptive_contrast;
mod adaptive_decomposition;
mod adaptive_inputs;
mod adaptive_summary;
mod fit;
mod lower_optimum_probe;
pub(crate) mod ode_abstol;
mod output_columns;
pub(crate) mod postfit;
mod predict;
mod run;
mod run_spec;
mod scoring_horizon;
mod simulate;
mod verification;
#[cfg(feature = "survival")]
mod vpc_cif;
#[cfg(feature = "survival")]
mod vpc_kmmc;
#[cfg(feature = "survival")]
mod vpc_rtte;
#[cfg(feature = "survival")]
mod vpc_tte;

pub use crate::covariate_stats::{assert_covariate_model_bound, bind_covariate_stats};
pub(crate) use crate::entry_refusals::{adaptive_spec, adaptive_unsupported_diag};
pub use adaptive::{
    simulate_adaptive, simulate_adaptive_from_spec, simulate_adaptive_from_spec_with_inputs,
    simulate_adaptive_with_inputs, AdaptiveRunManifest, AdaptiveSimulateOptions,
    AdaptiveSimulationResult, DrawnParameters,
};
pub use adaptive_contrast::{
    decompose_contrast, summarize_contrast, AdaptiveArmLabels, AdaptiveContrast,
};
pub use adaptive_decomposition::{
    decompose_adaptive, AdaptiveComponentStatus, AdaptiveDecomposition, AdaptiveDecompositionSkip,
    AdaptiveVarianceComponent, AdaptiveVarianceLayer, AdaptiveVarianceScope,
};
pub use adaptive_inputs::{AdaptiveInputs, SuppliedEtas, UncertaintySpec, UnmatchedSubjects};
pub use adaptive_summary::{
    summarize_adaptive, AdaptiveBandStatus, AdaptivePopulationSummary, AdaptivePredictionInterval,
    AdaptiveQuantiles, AdaptiveSummaryBand, AdaptiveSummaryMetric, AdaptiveSummaryOptions,
    AdaptiveSummaryRow, AdaptiveSummaryStatistic,
};
pub use fit::{fit, fit_from_files};
pub use ode_abstol::pin_ode_abstol;
pub use run_spec::{simulate_adaptive_run, ResolvedRun, RunArguments, RunRecord, RunSpec};
pub use verification::{VerificationCheck, VerificationRow};
// The fit-scoped pools live at the crate root (#3041); `api` keeps their public paths.
pub(crate) use crate::pool::install_on_fit_pool;
pub use crate::pool::{
    configure_global_thread_pool, install_on_engine_pool, PoolPlan, FIT_RAYON_STACK_SIZE,
};

// Deprecated in favour of `bind_from_fit` (#1619); kept for callers pinned to it.
#[allow(deprecated)]
pub use crate::levels::bind_theta_levels_from_fit;
pub use crate::levels::{
    bind_from_fit, bind_theta_levels, layout_from_fit, level_map as theta_level_map,
    theta_level_values, ThetaLevelValue,
};
pub(crate) use crate::levels::{bind_from_fit_on, rsr_one_subject_levels_warning};
pub(crate) use output_columns::compute_extra_output_columns;
pub use output_columns::tafd_tad_for_subject;
// The fit path reaches these through `kappa_shrinkages` (#1911); the shrinkage tests
// call them directly.
pub(crate) use postfit::{
    absorption_flip_flop_ebe_warning, apply_held_at_bound, apply_sir_result,
    boundary_estimate_warning, compute_eps_shrinkage, compute_eta_shrinkage,
    compute_subject_results, contribution_terms, cov_diagnostics, covariate_relation_estimates,
    degenerate_cl_v_warning, eps_shrinkage_warning, eta_shrinkage_warning,
    extract_mixture_override_se, extract_residual_correlation_se, extract_standard_errors,
    held_guard_coordinates, high_correlation_warning, inflated_rse_warning, integrates_odes,
    is_last_estimating_stage, kappa_shrinkages, kappa_weight_typicals, keep_gn_zero_eta_warning,
    mcem_marginal_warning, mcem_settling_warning, name_nonfinite_subjects, non_fit_diagnostics,
    nonfinite_objective_warning, ode_solver_diagnostics_warning,
    practically_unidentifiable_warning, probe_nlopt_algorithms, profiled_bound_report,
    rebuild_warnings_structured, refresh_held_at_bound_report, refresh_profiled_bound_report,
    refresh_se_derived_warnings, report_resolved_levels, resolve_covariance_status,
    resolve_sir_fallback, runaway_guard_warning_for, sir_unavailable_warning, solver_stats_scope,
    stalled_at_init_warning, with_solver_stats, ContributionSource, SolverStatsPhase,
};
#[cfg(test)]
pub(crate) use postfit::{
    compute_kappa_shrinkage, compute_kappa_shrinkage_by_occ, held_at_bound_list,
    profiled_bound_warning,
};
pub(crate) use predict::predict_diag_undrained;
pub use predict::{predict, predict_diag, PredictionOutput, PredictionResult};
#[cfg(feature = "survival")]
pub use predict::{
    predict_categorical, predict_survival, predict_survival_at_etas_diag, predict_survival_diag,
    SurvivalPredictionOutput, SurvivalPredictionResult,
};
pub(crate) use run::{
    log_transform_observations, read_population_as_fitted, read_population_routed_by,
    read_population_with_diag,
};
pub use run::{
    prepare_run, prepare_run_with_inits, read_population_for, read_population_for_simulation,
    read_population_with, read_population_with_source, resolve_data_path, run_model_simulate,
    run_model_simulate_with_overrides, run_model_with_data, run_model_with_data_inits,
    run_model_with_overrides, PreparedRun, ReaderSettings, RunOverrides,
};
pub(crate) use simulate::check_theta_length;
#[cfg(feature = "survival")]
pub(crate) use simulate::simulate_with_options_tallied;
#[cfg(feature = "survival")]
pub use vpc_cif::{vpc_cif, CifCauseBand, CifVpc, CifVpcBand, CifVpcStratum, VpcCifOptions};
#[cfg(feature = "survival")]
pub use vpc_kmmc::{vpc_kmmc, KmmcVpc, KmmcVpcStratum, VpcKmmcOptions};
#[cfg(feature = "survival")]
pub use vpc_rtte::{vpc_rtte, RtteMcfBand, RtteOrderBand, RtteVpc, RtteVpcStratum, VpcRtteOptions};
#[cfg(feature = "survival")]
pub use vpc_tte::{
    vpc_tte, TteVpc, TteVpcStratum, VpcCensoring, VpcGrid, VpcStratify, VpcTteOptions,
    VPC_TTE_MAX_STRATA,
};

#[cfg(test)]
thread_local! {
    /// How many times the simulate chokepoint's draw-independent checks ran on this thread
    /// — what pins that an uncertainty run checks once, not once per draw (#1288). Here, not
    /// in `simulate.rs`, which a scan of its source pins free of `#[cfg(test)]`.
    pub(crate) static DRAW_INDEPENDENT_RUNS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Count one run of the simulate chokepoint's draw-independent checks; a no-op outside tests.
#[inline]
fn note_draw_independent_run() {
    #[cfg(test)]
    DRAW_INDEPENDENT_RUNS.with(|n| n.set(n.get() + 1));
}
pub(crate) use simulate::obs_row_time;
pub(crate) use simulate::{check_param_shape, ParamBlock};
pub use simulate::{
    simulate, simulate_at_etas_diag, simulate_with_options, simulate_with_options_diag,
    simulate_with_seed, simulate_with_uncertainty, simulate_with_uncertainty_diag, SimulateOptions,
    SimulateUncertaintyOptions, SimulatedParameters, SimulatedSubjectParameters, SimulationOutput,
    SimulationResult,
};

// ── test-support re-exports (reached via `super::` from the relocated
//    #[cfg(test)] test siblings; production code uses these items in place) ──
#[cfg(test)]
pub(crate) use crate::pool::{
    cap_default_threads, default_thread_count, effective_default_threads, fit_thread_warnings_with,
    reconfiguration_result, resolve_default_threads, resolve_fit_threads, thread_warnings,
    ThreadSource,
};
#[cfg(test)]
pub(crate) use adaptive::{
    pk_bits_eq, reject_selected_error_for_adaptive, reject_unsupported_adaptive,
    verify_adaptive_snapshots,
};
#[cfg(test)]
pub(crate) use fit::{
    dw_autocorrelation_warning, multistart_prefers, per_start_options, per_start_seed,
    perturb_init, saem_active_covariate_group_etas, saem_active_mixture_switched_etas,
    saem_non_mu_referenced_individual_params_warning, select_start, DwAdvice, SubjectLine,
};
pub(crate) use fit::{fitted_population, stage_optimizer_request};
#[cfg(test)]
pub(crate) use postfit::{
    diagnostic_details, fit_reporting_options, high_correlation_pairs, packed_guard_side,
    should_run_sir_fallback, solver_reporting_options, theta_boundary_side, DiagStats,
};
#[cfg(all(test, feature = "survival"))]
pub(crate) use predict::grid_median_from_cumhaz;
#[cfg(test)]
pub(crate) use run::derive_output_occasions;
pub(crate) use scoring_horizon::scored_population;
#[cfg(test)]
pub(crate) use simulate::emit_correlated_residual_rows;
pub(crate) use simulate::{
    correlated_residual_draw, draw_correlations, propensity_fitted_etas, SimClasses,
};

/// Route predictions through analytical PK or ODE solver, then apply
/// `model.scaling` so simulate / predict / post-fit IPRED see the same
/// scaled output as the estimation dispatcher in `pk::compute_predictions_with_tv_into_with_schedule`.
///
/// `theta` and `eta` are required so that `ScalingSpec::ExpressionScale`
/// can evaluate its `scale_fn(theta, eta, covariates)`. Callers that don't
/// have a separate eta vector (population predictions) pass an all-zero eta.
///
/// Production code routes through [`pk::compute_predictions_with_tv`] (the
/// TV-covariate-aware dispatcher) instead; this baseline-only helper now only
/// backs the TV-vs-no-TV gap assertions in the regression tests. Its `[scaling]` step
/// is `apply_scaling`, per observation since #3248, so only the structural part is
/// baseline.
#[cfg(test)]
pub(crate) fn model_preds(
    model: &CompiledModel, subject: &Subject, pk_params: &PkParams, theta: &[f64], eta: &[f64],
) -> Vec<f64> {
    let mut preds = if let Some(ref ode_spec) = model.ode_spec {
        pk::compute_predictions_ode(ode_spec, subject, &pk_params.values, theta, eta)
    } else {
        // Resolve any modeled-`RATE` doses (#324/#394, e.g. `RATE=-2` → `D{cmt}`)
        // to a concrete duration/rate before the analytical closed form — mirrors
        // the ODE `resolve_subject_doses` step inside `compute_predictions_ode`.
        // Borrowed (no allocation) for the all-`Fixed` common case.
        let resolved = crate::dosing::resolve_subject_doses(
            subject,
            model.active_dose_attr_map(),
            &pk_params.values,
        );
        model.active_dose_attr_map().compute_predictions(model.pk_model, &resolved, pk_params)
    };
    // Analytic Form C readout (#650): replaces the built-in concentration. No-op
    // for ODE models (handled inside `compute_predictions_ode`) and when unset.
    pk::apply_analytic_readout(model, subject, theta, eta, &mut preds);
    pk::apply_scaling(model, subject, theta, eta, &mut preds);
    pk::apply_log_transform(model, &mut preds);
    preds
}

// ── Step 7: [output] validation and TAFD/TAD helpers ────────────────────────

use crate::model_checks::OUTPUT_MANDATORY;

// ── Step 8: post-fit extra column computation ────────────────────────────────

#[cfg(test)]
#[path = "tests/multistart_prefers_tests.rs"]
mod multistart_prefers_tests;

#[cfg(test)]
#[path = "tests/nested_correlation_tests.rs"]
mod nested_correlation_tests;
#[cfg(test)]
#[path = "tests/nested_levels_tests.rs"]
mod nested_levels_tests;

#[cfg(test)]
#[path = "tests/written_time_message_tests.rs"]
mod written_time_message_tests;

#[cfg(test)]
#[path = "tests/indiv_param_values_tests.rs"]
mod indiv_param_values_tests;

#[cfg(test)]
#[path = "tests/quiet_fit_tests.rs"]
mod quiet_fit_tests;

#[cfg(test)]
#[path = "tests/auto_optimizer_gradient_coupling_tests.rs"]
mod auto_optimizer_gradient_coupling_tests;

#[cfg(test)]
#[path = "tests/gradient_scope_tests.rs"]
mod gradient_scope_tests;

#[cfg(test)]
#[path = "tests/bloq_scope_tests.rs"]
mod bloq_scope_tests;

#[cfg(test)]
#[path = "tests/no_scored_observations_tests.rs"]
mod no_scored_observations_tests;

#[cfg(test)]
#[path = "tests/practically_unidentifiable_tests.rs"]
mod practically_unidentifiable_tests;

#[cfg(test)]
#[path = "tests/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/threads_override_tests.rs"]
mod threads_override_tests;

#[cfg(test)]
#[path = "tests/thread_env_tests.rs"]
mod thread_env_tests;

#[cfg(test)]
#[path = "tests/dose_compartment_tests.rs"]
mod dose_compartment_tests;

#[cfg(test)]
#[path = "tests/outer_fd_fallback_warning_tests.rs"]
mod outer_fd_fallback_warning_tests;

#[cfg(test)]
#[path = "tests/fd_salvage_guard_fires_in_a_fit_tests.rs"]
mod fd_salvage_guard_fires_in_a_fit_tests;

#[cfg(test)]
#[path = "tests/reader_warning_suppression_tests.rs"]
mod reader_warning_suppression_tests;

#[cfg(test)]
#[path = "tests/data_source_read_tests.rs"]
mod data_source_read_tests;

#[cfg(test)]
#[path = "tests/bare_dose_attr_tests.rs"]
mod bare_dose_attr_tests;
#[cfg(test)]
#[path = "tests/compartment_free_doses_tests.rs"]
mod compartment_free_doses_tests;

#[cfg(test)]
#[path = "tests/scaling_undefined_tests.rs"]
mod scaling_undefined_tests;

#[cfg(test)]
#[path = "tests/simulation_template_tests.rs"]
mod simulation_template_tests;

#[cfg(test)]
#[path = "tests/simulation_design_covariates_tests.rs"]
mod simulation_design_covariates_tests;

#[cfg(test)]
#[path = "tests/endpoint_routing_tests.rs"]
mod endpoint_routing_tests;
#[cfg(test)]
#[path = "tests/endpoint_state_read_tests.rs"]
mod endpoint_state_read_tests;

#[cfg(test)]
#[path = "tests/referenced_role_column_read_tests.rs"]
mod referenced_role_column_read_tests;

#[cfg(test)]
#[path = "tests/per_cmt_unmatched_tests.rs"]
mod per_cmt_unmatched_tests;

#[cfg(test)]
#[path = "tests/obs_cmt_unread_tests.rs"]
mod obs_cmt_unread_tests;

#[cfg(test)]
#[path = "tests/record_clock_tests.rs"]
mod record_clock_tests;

#[cfg(test)]
#[path = "tests/cotimed_record_order_tests.rs"]
mod cotimed_record_order_tests;

// ======================================================================
// Adaptive (state-reactive / feedback) dosing — epic #391, beta.
//
// Two public entry points wrap the `pub(crate)` reactive driver
// (`ode_predictions_adaptive_impl`) with shared per-(subject, replicate)
// orchestration (`run_adaptive_population`), the tagged-row output schema
// (Part D), and the frozen-schedule replay verifier (Part E backbone,
// default-on): `simulate_adaptive` takes a hand-written controller closure, and
// `simulate_adaptive_from_spec` compiles a declarative `[adaptive_dosing]` block
// into the same engine. Both support Ipred and `Dv` (assay-noised) monitors on
// the S1.5 controller-assay substreams.
// ======================================================================

// ── TTE / survival prediction ─────────────────────────────────────────────────

#[cfg(all(test, feature = "survival"))]
#[path = "tests/survival_predict_tests.rs"]
mod survival_predict_tests;

// ─────────────────────────────────────────────────────────────────────────────
//  IOV integration tests
//
//  Each test builds a minimal warfarin-like 1-cpt IV model with a single kappa
//  for CL, simulates a small population (4 subjects × 2 occasions × 3 obs),
//  and verifies that `fit()` completes without panicking and returns meaningful
//  IOV estimates.  Tests run under `--features ci`.
// ─────────────────────────────────────────────────────────────────────────────
#[cfg(test)]
#[path = "tests/iov_integration.rs"]
mod iov_integration;

#[cfg(test)]
#[path = "tests/extract_se_tests.rs"]
mod extract_se_tests;

#[cfg(test)]
#[path = "tests/tests_cov_diagnostics.rs"]
mod tests_cov_diagnostics;

#[cfg(test)]
#[path = "tests/covariance_method_label_tests.rs"]
mod covariance_method_label_tests;

#[cfg(test)]
#[path = "tests/tests_sir_fallback.rs"]
mod tests_sir_fallback;

#[cfg(test)]
#[path = "tests/tests_param_corr.rs"]
mod tests_param_corr;

#[cfg(test)]
#[path = "tests/ode_solver_diagnostics_tests.rs"]
mod ode_solver_diagnostics_tests;
#[cfg(test)]
#[path = "tests/unfinished_solve_tests.rs"]
mod unfinished_solve_tests;

#[cfg(test)]
#[path = "tests/non_fit_diagnostics_tests.rs"]
mod non_fit_diagnostics_tests;

#[cfg(test)]
#[path = "tests/stalled_at_init_warning_tests.rs"]
mod stalled_at_init_warning_tests;

#[cfg(test)]
#[path = "tests/degenerate_cl_v_warning_tests.rs"]
mod degenerate_cl_v_warning_tests;

#[cfg(test)]
#[path = "tests/ode_rhs_route_tests.rs"]
mod ode_rhs_route_tests;

#[cfg(test)]
#[path = "tests/nonfinite_objective_tests.rs"]
mod nonfinite_objective_tests;

// #1617: a run whose every outer trial was rejected is not a converged fit at the
// midpoint of its bounds.
#[cfg(test)]
#[path = "tests/no_feasible_eval_tests.rs"]
mod no_feasible_eval_tests;

#[cfg(test)]
#[path = "tests/ode_solver_options_tests.rs"]
mod ode_solver_options_tests;

#[cfg(test)]
#[path = "tests/held_at_bound_tests.rs"]
mod held_at_bound_tests;

#[cfg(test)]
#[path = "tests/simulate_with_uncertainty_tests.rs"]
mod simulate_with_uncertainty_tests;

// #1605: a zero ω / κ draws exactly zero in every simulation consumer.
#[cfg(test)]
#[path = "tests/sim_zero_omega_tests.rs"]
mod sim_zero_omega_tests;

// #1918: a TIME-dependent disposition on a drug-driven CTMM generator's `[odes]` solve.
#[cfg(all(test, feature = "markov"))]
#[path = "tests/ctmm_time_dependent_pk_tests.rs"]
mod ctmm_time_dependent_pk_tests;

// #898: a precondition failure on a non-`fit()` entry point is an `Err` carrying `fit()`'s
// text, not a panic.
#[cfg(test)]
#[path = "tests/entry_point_errors_tests.rs"]
mod entry_point_errors_tests;
// #1774: the codes of the predict / simulate / adaptive refusals `ferx check` cannot reach.
#[cfg(all(test, feature = "survival"))]
#[path = "tests/degenerate_hazard_once_tests.rs"]
mod degenerate_hazard_once_tests;
#[cfg(test)]
#[path = "tests/entry_refusal_codes_tests.rs"]
mod entry_refusal_codes_tests;
// #1788: the codes of the refusals only `fit()` and the file entry points raised uncoded.
#[cfg(test)]
#[path = "tests/fit_refusal_codes_tests.rs"]
mod fit_refusal_codes_tests;

// #2181: a covariate is present when every subject carries it, not when it is listed.
#[cfg(test)]
#[path = "tests/covariate_presence_tests.rs"]
mod covariate_presence_tests;

// #3445: a `[derived]` name that resolves to nothing is refused.
#[cfg(test)]
#[path = "tests/derived_names_tests.rs"]
mod derived_names_tests;

#[cfg(test)]
#[path = "tests/covariate_missing_scope_tests.rs"]
mod covariate_missing_scope_tests;

// #3476: an `[output]` name matches as the echo reads it; simulate checks it too.
#[cfg(test)]
#[path = "tests/output_columns_check_tests.rs"]
mod output_columns_check_tests;

// #1614: every `simulate*` entry refuses a θ vector whose length is not the model's.
#[cfg(test)]
#[path = "tests/theta_length_gate_tests.rs"]
mod theta_length_gate_tests;

// #1752: every entry point reads its model file once.
#[cfg(test)]
#[path = "tests/single_model_read_tests.rs"]
mod single_model_read_tests;

// ── SDE end-to-end integration ───────────────────────────────────────────────

#[cfg(test)]
#[path = "tests/sde_integration.rs"]
mod sde_integration;

#[cfg(test)]
#[path = "tests/multi_start_tests.rs"]
mod multi_start_tests;

#[cfg(test)]
#[path = "tests/tests_mixture_postfit.rs"]
mod tests_mixture_postfit;

#[cfg(test)]
#[path = "tests/derived_lookup_parallel_tests.rs"]
mod derived_lookup_parallel_tests;

// #3469: a subject id that names two subjects, refused where the id is a key.
#[cfg(test)]
#[path = "tests/duplicate_subject_id_tests.rs"]
mod duplicate_subject_id_tests;

// #2163: each simulated subject runs under a class drawn from the mixing probabilities.
#[cfg(test)]
#[path = "tests/tests_mixture_simulate.rs"]
mod tests_mixture_simulate;

#[cfg(test)]
#[path = "tests/zero_omega_tests.rs"]
mod zero_omega_tests;

#[cfg(test)]
#[path = "tests/tests_sdtab_tv_cov.rs"]
mod tests_sdtab_tv_cov;

// #1499: IWRES/CWRES agree with the likelihood about which rows are censored.
#[cfg(test)]
#[path = "tests/cens_under_bloq_method_tests.rs"]
mod cens_under_bloq_method_tests;

// #1948: CWRES under IOV linearizes over [η, κ₁…κ_K], as the IOV marginal does.
#[cfg(test)]
#[path = "tests/iov_cwres_tests.rs"]
mod iov_cwres_tests;

#[cfg(test)]
#[path = "tests/tests_derived_session_clock.rs"]
mod tests_derived_session_clock;

#[cfg(test)]
#[path = "tests/tests_derived_iov_kappa.rs"]
mod tests_derived_iov_kappa;

#[cfg(test)]
#[path = "tests/derived_values_tests.rs"]
mod derived_values_tests;

// ── Tests: adaptive (state-reactive) dosing — simulate_adaptive (#391 S1.4b) ──
#[cfg(test)]
#[path = "tests/adaptive_sim_tests.rs"]
mod adaptive_sim_tests;

// ── Tests: the population summary, bands and prediction interval (#946 PR2) ──
#[cfg(test)]
#[path = "tests/adaptive_contrast_tests.rs"]
mod adaptive_contrast_tests;
#[cfg(test)]
#[path = "tests/adaptive_decomposition_tests.rs"]
mod adaptive_decomposition_tests;
#[cfg(test)]
#[path = "tests/adaptive_summary_tests.rs"]
mod adaptive_summary_tests;

// ── Tests: under IOV every decision is a record (#2895) ──
#[cfg(test)]
#[path = "tests/adaptive_decision_record_tests.rs"]
mod adaptive_decision_record_tests;

// ── Tests: `auc_target` under a time-varying covariate, `TIME` in the PK and IOV (#943) ──
#[cfg(test)]
#[path = "tests/adaptive_auc_tv_tests.rs"]
mod adaptive_auc_tv_tests;

#[cfg(test)]
#[path = "tests/adaptive_obs_scale_tests.rs"]
mod adaptive_obs_scale_tests;

// #3470: a decision at a tied reset's written TIME runs after that reset.
#[cfg(test)]
#[path = "tests/adaptive_tied_reset_tests.rs"]
mod adaptive_tied_reset_tests;

// #2756: a monitor's readout reads the TIME as written after a reset that restarts it.
#[cfg(test)]
#[path = "tests/adaptive_written_time_tests.rs"]
mod adaptive_written_time_tests;

// #2741: the controller assay applies the residual-error magnitude.
#[cfg(test)]
#[path = "tests/adaptive_assay_magnitude_tests.rs"]
mod adaptive_assay_magnitude_tests;

// #2753: compartment on/off records on the adaptive path.
#[cfg(test)]
#[path = "tests/adaptive_cmt_toggle_tests.rs"]
mod adaptive_cmt_toggle_tests;

// #2156: FREM covariate rows on the adaptive path.
#[cfg(test)]
#[path = "tests/adaptive_frem_tests.rs"]
mod adaptive_frem_tests;

// #2259: sdtab IPRED / IWRES of an ODE FREM fit on the covariate rows.
#[cfg(test)]
#[path = "tests/frem_ode_sdtab_tests.rs"]
mod frem_ode_sdtab_tests;

// #944: per-subject dose expressions in `[adaptive_dosing]`.
#[cfg(test)]
#[path = "tests/adaptive_dose_expr_tests.rs"]
mod adaptive_dose_expr_tests;

// #944 PR2: which subjects a dose expression may read individual values for.
#[cfg(test)]
#[path = "tests/adaptive_dose_knowledge_tests.rs"]
mod adaptive_dose_knowledge_tests;

// #944 PR3: `round_to`, the dose grid.
#[cfg(test)]
#[path = "tests/adaptive_round_to_tests.rs"]
mod adaptive_round_to_tests;

// #1594: supplied per-subject η on the adaptive path.
#[cfg(test)]
#[path = "tests/adaptive_inputs_tests.rs"]
mod adaptive_inputs_tests;

// #946: parameter-uncertainty draws on the adaptive path.
#[cfg(test)]
#[path = "tests/adaptive_uncertainty_tests.rs"]
mod adaptive_uncertainty_tests;

// #947 C3: the baseline `pk` re-derived from the leaves.
#[cfg(test)]
#[path = "tests/adaptive_baseline_pk_tests.rs"]
mod adaptive_baseline_pk_tests;

// ── Tests: #748 independent adaptive-snapshot correctness check ──────────────
//
// The frozen-replay verifier reuses the precomputed snapshots (`eta_occ`,
// the decision readout, `event_pk`) the driver was handed, so it validates their
// *consumption*, not their *correctness* — a build-loop that feeds a leaf the
// wrong covariate / occasion / κ passes it bit-exact. These tests pin the teeth of
// `verify_adaptive_snapshots`, the independent re-derivation that closes that gap:
// a canonical build is accepted, and each deliberately-corrupted snapshot class
// (the twice-fixed #732 / #739 "decision covariate frozen at t=0" defect included)
// is rejected. Every corruption is constructed to differ from the canonical build,
// so the tests fail if the check ever regresses to a no-op.
#[cfg(test)]
#[path = "tests/adaptive_snapshot_verify_tests.rs"]
mod adaptive_snapshot_verify_tests;

// #947 (S6) C2': each controller dose's `F`, re-derived from primitives and bit-compared
// with the ledger's `f_applied`, so an `F` the driver took from the wrong PK snapshot
// fails the run itself rather than only hand-written assertions.
#[cfg(test)]
#[path = "tests/adaptive_dose_f_verify_tests.rs"]
mod adaptive_dose_f_verify_tests;

// #947 (S6) C1: a declarative controller's decisions, replayed from its rules on the logged
// signals, so a state-machine defect fails the run itself.
#[cfg(test)]
#[path = "tests/adaptive_decision_audit_tests.rs"]
mod adaptive_decision_audit_tests;

// #1764: Ω / σ / Ω_IOV shape against the model, and θ length on `fit()`'s initial parameters.
#[cfg(test)]
#[path = "tests/param_shape_gate_tests.rs"]
mod param_shape_gate_tests;

#[cfg(test)]
#[path = "tests/nested_levels_output_tests.rs"]
mod nested_levels_output_tests;

// #2505: `SimulationOutput::parameters` reports each simulated subject's drawn parameters.
#[cfg(test)]
#[path = "tests/simulated_parameters_tests.rs"]
mod simulated_parameters_tests;
