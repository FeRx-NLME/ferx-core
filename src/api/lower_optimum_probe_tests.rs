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

/// The unpenalized ranking.
fn plain() -> Ranking<fn(&FitResult) -> f64> {
    Ranking { rank: |r| r.ofv, penalized: false }
}

/// The `W_LOWER_OPTIMUM_FOUND` message of a probe run under [`plain`], or `None` (the probe
/// did not run, or ran and found nothing lower).
fn warn(
    result: &FitResult, p: &ModelParameters, opts: &FitOptions,
    refit: impl FnOnce(&ModelParameters, &FitOptions) -> Result<FitResult, EngineError>,
) -> Option<String> {
    let (m, e) = lower_optimum_warning(result, p, opts, &plain(), refit)?;
    (e.severity == WarningSeverity::Critical).then_some(m)
}

/// Assert the probe ran and found nothing lower: an Info `W_LOWER_OPTIMUM_NOT_FOUND` under
/// the same code, which leaves the status alone. Returns the message.
fn assert_not_found(note: Option<(String, WarningEntry)>) -> String {
    let (m, e) = note.expect("the probe ran, so it says so");
    assert!(m.starts_with("W_LOWER_OPTIMUM_NOT_FOUND"), "{m}");
    assert_eq!(
        (e.severity.clone(), e.category),
        (WarningSeverity::Info, WarningCode::LowerOptimumProbe)
    );
    let c = classify_warning(&m);
    assert_eq!((c.severity, c.category), (WarningSeverity::Info, WarningCode::LowerOptimumProbe));
    let mut r = fit_at(0.998);
    r.warnings_structured = vec![e];
    assert_eq!(r.status(), FitStatus::Converged);
    m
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
fn a_lower_refit_warns_with_its_whole_estimate_and_marks_the_status() {
    let (result, p) = (fit_at(0.998), init());
    let opts = FitOptions { inits_from_nca: Some(crate::NcaInit::Nca), ..FitOptions::default() };
    let mut seen: Option<(ModelParameters, FitOptions)> = None;
    let refit_result = FitResult {
        sigma: vec![0.07],
        omega_iov: Some(DMatrix::from_row_slice(1, 1, &[0.03])),
        kappa_names: vec!["KAPPA_CL".into()],
        ..probe_at(99.24)
    };
    let (w, entry) = lower_optimum_warning(&result, &p, &opts, &plain(), |start, o| {
        seen = Some((start.clone(), o.clone()));
        Ok(refit_result.clone())
    })
    .expect("0.76 lower warns");
    assert!(w.starts_with("W_LOWER_OPTIMUM_FOUND"), "{w}");
    assert!(w.contains("rho(eta_V, eta_CL) = 0.9980"), "{w}");
    assert!(w.contains("OFV 99.2400, 0.76 below the reported 100.0000"), "{w}");
    // Every estimate a restart needs: θ, the whole Ω (its off-diagonal included), Ω_IOV, σ.
    let c = 0.8 * (0.1_f64 * 0.2).sqrt();
    assert!(w.contains("theta CL = 1.500000, V = 2.500000, KA = 0.600000"), "{w}");
    assert!(
        w.contains(&format!("omega eta_CL = 0.100000, eta_V,eta_CL = {c:.6}, eta_V = 0.200000")),
        "{w}"
    );
    assert!(w.contains("omega_iov KAPPA_CL = 0.030000"), "{w}");
    assert!(w.contains("sigma prop = 0.070000"), "{w}");
    assert!(!w.contains("residual correlation"), "{w}");

    // The same estimate, machine-readable.
    let d = entry.details.as_ref().expect("details");
    assert_eq!(d["refit"]["theta"]["V"], 2.5);
    assert_eq!(d["refit"]["omega"][1][0], c);
    assert_eq!(d["refit"]["omega_iov"][0][0], 0.03);
    assert_eq!(d["refit"]["sigma"]["prop"], 0.07);
    assert_eq!(
        (d["reported_objective"].as_f64(), d["refit_objective"].as_f64()),
        (Some(100.0), Some(99.24))
    );
    assert_eq!(d["penalized"], false);

    // The start: the fit's θ and σ, the model's initial Ω.
    let (start, o) = seen.unwrap();
    assert_eq!(start.theta, result.theta);
    assert_eq!(start.sigma.values, result.sigma);
    assert_eq!(start.omega.matrix, p.omega.matrix);
    // The options: estimation only, nothing reported or checkpointed.
    assert!(!o.run_covariance_step && !o.sir && !o.checkpoint && !o.global_search);
    assert!(!o.report_final_gradient && !o.optimizer_trace && !o.verbose);
    assert_eq!((o.npde_nsim, o.n_starts), (0, 1));
    // NCA values would replace the start asserted above.
    assert_eq!(o.inits_from_nca, None);

    // Critical under its own code, typed at source and by its token alike, so the status
    // says so and `converged` stays.
    assert_eq!(
        (entry.severity.clone(), entry.category),
        (WarningSeverity::Critical, WarningCode::LowerOptimumProbe)
    );
    let reclassified = classify_warning(&w);
    assert_eq!(
        (reclassified.severity, reclassified.category),
        (WarningSeverity::Critical, WarningCode::LowerOptimumProbe)
    );
    let mut r = result.clone();
    r.warnings = vec![w];
    r.warnings_structured = vec![entry];
    assert_eq!(
        r.status(),
        FitStatus::ConvergedWithIssues {
            reasons: vec![StatusReason::CriticalWarning(WarningCode::LowerOptimumProbe)]
        }
    );
}

#[test]
fn residual_correlations_are_part_of_the_estimate() {
    let refit = FitResult {
        sigma: vec![0.1, 0.2],
        sigma_names: vec!["A".into(), "B".into()],
        residual_correlations: vec![crate::types::ResidualCorrelation {
            sigma_i: 1,
            sigma_j: 0,
            rho: 0.25,
        }],
        ..probe_at(90.0)
    };
    let w = warn(&fit_at(0.998), &init(), &FitOptions::default(), |_, _| Ok(refit)).unwrap();
    assert!(
        w.contains("sigma A = 0.100000, B = 0.200000; residual correlation B,A = 0.250000"),
        "{w}"
    );
}

/// Under a covariate-NN penalty the fits minimised `ofv + penalty`, so that is what is
/// compared, both ways round.
#[test]
fn a_penalized_fit_is_compared_on_its_penalized_objective() {
    let (result, p, opts) = (fit_at(0.998), init(), FitOptions::default());
    // The penalty reads θ: the reported θ[0] = 1.0 pays 0, the refit's 1.5 pays 10·0.5 = 5.
    let ranking =
        Ranking { rank: |r: &FitResult| r.ofv + 10.0 * (r.theta[0] - 1.0), penalized: true };
    // A lower OFV with a larger penalty is not a lower optimum…
    let m = assert_not_found(lower_optimum_warning(&result, &p, &opts, &ranking, |_, _| {
        Ok(probe_at(97.0))
    }));
    assert!(m.contains("penalized objective 102.0000 against the reported 100.0000"), "{m}");
    // …and the gap is read on the penalized scale.
    let (w, entry) =
        lower_optimum_warning(&result, &p, &opts, &ranking, |_, _| Ok(probe_at(94.0))).unwrap();
    assert!(w.contains("penalized objective 99.0000, 1.00 below the reported 100.0000"), "{w}");
    assert_eq!(entry.details.unwrap()["penalized"], true);
    // Unpenalized, the same 97.0 refit warns: the ranking is what decided above.
    assert!(warn(&result, &p, &opts, |_, _| Ok(probe_at(97.0))).is_some());
}

#[test]
fn a_refit_that_is_not_materially_lower_is_only_noted() {
    let (result, p, opts) = (fit_at(0.998), init(), FitOptions::default());
    // The same optimum, a stop 0.4 short of it, a worse one, a failure and a sentinel: each
    // is noted as checked, at Info, and none warns.
    for ofv in [100.0, 99.6, 101.0, f64::NAN, 1e20] {
        let m = assert_not_found(lower_optimum_warning(&result, &p, &opts, &plain(), |_, _| {
            Ok(probe_at(ofv))
        }));
        assert!(
            m.contains("rho(eta_V, eta_CL) = 0.9980") && m.contains("found no lower optimum"),
            "{m}"
        );
    }
    let m = assert_not_found(lower_optimum_warning(&result, &p, &opts, &plain(), |_, _| {
        Ok(probe_at(99.6))
    }));
    assert!(
        m.contains("reached OFV 99.6000 against the reported 100.0000, not more than 0.5 lower"),
        "{m}"
    );
    let err = |_: &ModelParameters, _: &FitOptions| Err(EngineError::uncoded("boom".to_string()));
    let m = assert_not_found(lower_optimum_warning(&result, &p, &opts, &plain(), err));
    assert!(m.ends_with("and the refit failed: boom"), "{m}");
    // Just past the gap warns: the bound is the gate, not something else.
    assert!(warn(&result, &p, &opts, |_, _| Ok(probe_at(99.49))).is_some());
}

#[test]
fn the_probe_runs_only_on_a_converged_single_stage_foce_family_fit_near_the_rail() {
    let (p, opts) = (init(), FitOptions::default());
    // Below the threshold: no refit and no note.
    assert!(lower_optimum_warning(&fit_at(0.95), &p, &opts, &plain(), no_refit).is_none());
    assert!(warn(&fit_at(0.95), &p, &opts, no_refit).is_none());
    // Not converged, evaluation only, or an invalid objective.
    let r = FitResult { converged: false, ..fit_at(0.998) };
    assert!(warn(&r, &p, &opts, no_refit).is_none());
    let r = FitResult { evaluation_only: true, ..fit_at(0.998) };
    assert!(warn(&r, &p, &opts, no_refit).is_none());
    let r = FitResult { ofv: 1e20, ..fit_at(0.998) };
    assert!(warn(&r, &p, &opts, no_refit).is_none());
    // Not FOCE-family, or a chain.
    let r = FitResult { method: EstimationMethod::Saem, ..fit_at(0.998) };
    assert!(warn(&r, &p, &opts, no_refit).is_none());
    let chain = FitOptions {
        methods: vec![EstimationMethod::Saem, EstimationMethod::FoceI],
        ..FitOptions::default()
    };
    assert!(warn(&fit_at(0.998), &p, &chain, no_refit).is_none());
    // A mixture model, whose per-class Ω the start does not carry.
    let mixture = crate::types::MixtureParams {
        omega: vec![p.omega.clone()],
        sigma: vec![p.sigma.clone()],
        omega_override_addr: Vec::new(),
        omega_override_fixed: Vec::new(),
        sigma_override_addr: Vec::new(),
        sigma_override_fixed: Vec::new(),
    };
    let mix = ModelParameters { mixture: Some(mixture), ..p.clone() };
    assert!(warn(&fit_at(0.998), &mix, &opts, no_refit).is_none());
    // Every FOCE-family method does probe.
    for m in [
        EstimationMethod::Foce,
        EstimationMethod::FoceI,
        EstimationMethod::FoceGn,
        EstimationMethod::FoceGnHybrid,
        EstimationMethod::Laplace,
    ] {
        let r = FitResult { method: m, ..fit_at(0.998) };
        assert!(warn(&r, &p, &opts, |_, _| Ok(probe_at(90.0))).is_some(), "{m:?}");
    }
}
