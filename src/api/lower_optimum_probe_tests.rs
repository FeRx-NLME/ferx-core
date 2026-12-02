use super::*;
use crate::types::test_helpers::{bare_params, minimal_fit_result};
use crate::types::{classify_warning, FitStatus, StatusReason, WarningSeverity};

/// Ω for two etas at correlation `rho`, variances 0.1 and 0.2.
fn omega_at(rho: f64) -> DMatrix<f64> {
    let c = rho * (0.1_f64 * 0.2).sqrt();
    DMatrix::from_row_slice(2, 2, &[0.1, c, c, 0.2])
}

/// The model's initial parameters: a 2×2 block Ω (both off-diagonals free) at ρ = 0.3,
/// θ `[1, 2, 0.5]`, σ `[0.2]`.
fn init() -> ModelParameters {
    let names = vec!["eta_CL".to_string(), "eta_V".to_string()];
    let mask = DMatrix::from_element(2, 2, true);
    let omega = OmegaMatrix::from_matrix_with_mask(omega_at(0.3), names, false, mask);
    ModelParameters {
        theta: vec![1.0, 2.0, 0.5],
        theta_names: vec!["CL".into(), "V".into(), "KA".into()],
        theta_lower: vec![0.01; 3],
        theta_upper: vec![100.0; 3],
        theta_fixed: vec![false; 3],
        omega_fixed: vec![false, false],
        sigma: SigmaVector { values: vec![0.2], names: vec!["prop".into()] },
        ..bare_params(omega)
    }
}

/// A converged FOCEI result at OFV 100 whose Ω sits at correlation `rho`.
fn fit_at(rho: f64) -> FitResult {
    FitResult { omega: omega_at(rho), ..minimal_fit_result() }
}

fn probe_at(ofv: f64) -> FitResult {
    FitResult { ofv, theta: vec![1.5, 2.5, 0.6], omega: omega_at(0.8), ..minimal_fit_result() }
}

fn no_refit(_: &ModelParameters, _: &FitOptions) -> Result<FitResult, EngineError> {
    panic!("the probe must not run here")
}

#[test]
fn near_singular_correlation_reads_free_entries_at_the_threshold() {
    let p = init();
    // Both signs, at and above 0.99; below it nothing.
    assert_eq!(
        near_singular_correlation(&omega_at(0.995), &p).map(|(i, j, _)| (i, j)),
        Some((1, 0))
    );
    let (_, _, rho) = near_singular_correlation(&omega_at(-0.995), &p).unwrap();
    assert!((rho + 0.995).abs() < 1e-12, "{rho}");
    assert!(near_singular_correlation(&omega_at(0.99), &p).is_some());
    assert!(near_singular_correlation(&omega_at(0.985), &p).is_none());
    // A structural zero's entry is not one the optimizer moved.
    let mut structural = p.clone();
    structural.omega.free_mask = DMatrix::from_fn(2, 2, |i, j| i == j);
    assert!(near_singular_correlation(&omega_at(0.995), &structural).is_none());
    // Nor is a pair with a fixed eta.
    let fixed = ModelParameters { omega_fixed: vec![true, false], ..p.clone() };
    assert!(near_singular_correlation(&omega_at(0.995), &fixed).is_none());
    // A zero variance has no correlation.
    let zero = DMatrix::from_row_slice(2, 2, &[0.0, 0.0, 0.0, 0.2]);
    assert!(near_singular_correlation(&zero, &p).is_none());
}

#[test]
fn a_lower_refit_warns_with_its_estimates_and_marks_the_status() {
    let (result, p, opts) = (fit_at(0.998), init(), FitOptions::default());
    let mut seen: Option<(ModelParameters, FitOptions)> = None;
    let w = lower_optimum_warning(&result, &p, &opts, |start, o| {
        seen = Some((start.clone(), o.clone()));
        Ok(probe_at(99.24))
    })
    .expect("0.76 lower warns");
    assert!(w.starts_with("W_LOWER_OPTIMUM_FOUND"), "{w}");
    assert!(w.contains("rho(eta_V, eta_CL) = 0.9980"), "{w}");
    assert!(w.contains("OFV 99.2400, 0.76 below the reported 100.0000"), "{w}");
    assert!(w.contains("CL = 1.500000, V = 2.500000, KA = 0.600000"), "{w}");
    assert!(w.contains("eta_CL = 0.100000, eta_V = 0.200000"), "{w}");

    // The start: the fit's θ and σ, the model's initial Ω.
    let (start, o) = seen.unwrap();
    assert_eq!(start.theta, result.theta);
    assert_eq!(start.sigma.values, result.sigma);
    assert_eq!(start.omega.matrix, p.omega.matrix);
    // The options: estimation only, nothing reported or checkpointed.
    assert!(!o.run_covariance_step && !o.sir && !o.checkpoint && !o.global_search);
    assert!(!o.report_final_gradient && !o.optimizer_trace && !o.verbose);
    assert_eq!((o.npde_nsim, o.n_starts), (0, 1));

    // Critical under its own code, so the status says so and `converged` stays.
    let entry = classify_warning(&w);
    assert_eq!(
        (entry.severity.clone(), entry.category),
        (WarningSeverity::Critical, WarningCode::LowerOptimumFound)
    );
    let mut r = result.clone();
    r.warnings = vec![w];
    r.warnings_structured = vec![entry];
    assert_eq!(
        r.status(),
        FitStatus::ConvergedWithIssues {
            reasons: vec![StatusReason::CriticalWarning(WarningCode::LowerOptimumFound)]
        }
    );
}

#[test]
fn a_refit_that_is_not_materially_lower_says_nothing() {
    let (result, p, opts) = (fit_at(0.998), init(), FitOptions::default());
    // The same optimum, a stop 0.4 short of it, a worse one, a failure and a sentinel.
    for ofv in [100.0, 99.6, 101.0, f64::NAN, 1e20] {
        assert!(
            lower_optimum_warning(&result, &p, &opts, |_, _| Ok(probe_at(ofv))).is_none(),
            "{ofv}"
        );
    }
    let err = |_: &ModelParameters, _: &FitOptions| Err(EngineError::uncoded("boom".to_string()));
    assert!(lower_optimum_warning(&result, &p, &opts, err).is_none());
    // Just past the gap warns: the bound is the gate, not something else.
    assert!(lower_optimum_warning(&result, &p, &opts, |_, _| Ok(probe_at(99.49))).is_some());
}

#[test]
fn the_probe_runs_only_on_a_converged_single_stage_foce_family_fit_near_the_rail() {
    let (p, opts) = (init(), FitOptions::default());
    // Below the threshold.
    assert!(lower_optimum_warning(&fit_at(0.95), &p, &opts, no_refit).is_none());
    // Not converged, evaluation only, or an invalid objective.
    let r = FitResult { converged: false, ..fit_at(0.998) };
    assert!(lower_optimum_warning(&r, &p, &opts, no_refit).is_none());
    let r = FitResult { evaluation_only: true, ..fit_at(0.998) };
    assert!(lower_optimum_warning(&r, &p, &opts, no_refit).is_none());
    let r = FitResult { ofv: 1e20, ..fit_at(0.998) };
    assert!(lower_optimum_warning(&r, &p, &opts, no_refit).is_none());
    // Not FOCE-family, or a chain.
    let r = FitResult { method: EstimationMethod::Saem, ..fit_at(0.998) };
    assert!(lower_optimum_warning(&r, &p, &opts, no_refit).is_none());
    let chain = FitOptions {
        methods: vec![EstimationMethod::Saem, EstimationMethod::FoceI],
        ..FitOptions::default()
    };
    assert!(lower_optimum_warning(&fit_at(0.998), &p, &chain, no_refit).is_none());
    // Every FOCE-family method does probe.
    for m in [
        EstimationMethod::Foce,
        EstimationMethod::FoceI,
        EstimationMethod::FoceGn,
        EstimationMethod::FoceGnHybrid,
        EstimationMethod::Laplace,
    ] {
        let r = FitResult { method: m, ..fit_at(0.998) };
        assert!(lower_optimum_warning(&r, &p, &opts, |_, _| Ok(probe_at(90.0))).is_some(), "{m:?}");
    }
}
