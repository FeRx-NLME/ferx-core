use super::fit;
use crate::parser::model_parser::parse_full_model;
use crate::types::*;

/// 1-cpt IV ODE model with a [diffusion] block on the central compartment.
/// Sigma (ADD) is fixed so that the diffusion parameter must absorb residual
/// variance. We verify:
///   (a) uses_sde = true
///   (b) DIFF_CENTRAL is estimated positive
///   (c) OFV is finite and the fit converges
///   (d) OFV with diffusion <= OFV without diffusion (diffusion can only help)
const SDE_MODEL_SRC: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 1.0, 500.0)
  omega ETA_CL ~ 0.09
  sigma ADD ~ 1.0 FIX

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -(CL/V) * central

[diffusion]
  central ~ 0.5

[error_model]
  DV ~ additive(ADD)

[fit_options]
  method = foce
"#;

/// Same model without the [diffusion] block (for OFV comparison).
const BASE_MODEL_SRC: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 1.0, 500.0)
  omega ETA_CL ~ 0.09
  sigma ADD ~ 1.0 FIX

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -(CL/V) * central

[error_model]
  DV ~ additive(ADD)

[fit_options]
  method = foce
"#;

fn make_sde_population() -> Population {
    // 4 subjects, single IV bolus dose=100 at t=0, observations at 3 times.
    // The ODE `d/dt(central) = -(CL/V) * central` describes the amount in
    // the central compartment (mg) — ferx adds `dose.amt` directly to the
    // state, so for an IV bolus the state IS the dose in amount units.
    // Observations must therefore also be in amount (mg), not concentration.
    // True amounts from a 1-cpt model with CL=5, V=50 (k = 0.1/h):
    //   t=1: A(t) = 100·exp(-0.1) = 90.48
    //   t=4: A(t) = 100·exp(-0.4) = 67.03
    //   t=8: A(t) = 100·exp(-0.8) = 44.93
    // Values below are symmetric ±5% perturbations of the true amounts
    // (two subjects below, two above) so the population sample remains
    // centered on the analytical trajectory.
    let obs_times = vec![1.0, 4.0, 8.0];
    let dvs: &[(&str, Vec<f64>)] = &[
        // -5% across all times
        ("S1", vec![85.96, 63.68, 42.68]),
        // +5% across all times
        ("S2", vec![95.00, 70.38, 47.18]),
        // -3% across all times
        ("S3", vec![87.77, 65.02, 43.58]),
        // +3% across all times
        ("S4", vec![93.19, 69.04, 46.28]),
    ];
    let subjects = dvs
        .iter()
        .map(|(id, obs)| Subject {
            id: id.to_string(),
            doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            obs_times: obs_times.clone(),
            observations: obs.clone(),
            obs_cmts: vec![1; 3],
            cens: vec![0; 3],
            occasions: vec![1u32; 3],
            dose_occasions: vec![1u32],
            ..Default::default()
        })
        .collect();
    Population {
        subjects,
        covariate_names: Vec::new(),
        dv_column: "DV".to_string(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    }
}

fn fast_foce_opts() -> FitOptions {
    FitOptions {
        method: EstimationMethod::Foce,
        methods: Vec::new(),
        outer_maxiter: 80,
        outer_gtol: 1e-3,
        inner_maxiter: 50,
        inner_tol: 1e-4,
        run_covariance_step: false,
        interaction: false,
        mu_referencing: false,
        optimizer: Optimizer::Slsqp,
        verbose: false,
        ..FitOptions::default()
    }
}

#[test]
fn test_sde_fit_smoke() {
    // Combined smoke test: one SDE fit, three assertions. Each EKF FOCE
    // fit takes ~30–50 min on the 2-core CI runner, so the previous
    // 3-tests-1-assertion split tripled CI wall for no extra coverage.
    let parsed = parse_full_model(SDE_MODEL_SRC).expect("SDE model should parse");
    let pop = make_sde_population();
    let opts = fast_foce_opts();
    let result = fit(&parsed.model, &pop, &parsed.model.default_params, &opts)
        .expect("SDE fit should succeed");
    assert!(result.uses_sde, "uses_sde must be true");
    assert!(result.ofv.is_finite(), "OFV must be finite, got {}", result.ofv);
    let diff_idx = result
        .theta_names
        .iter()
        .position(|n| n == "DIFF_CENTRAL")
        .expect("DIFF_CENTRAL must be in theta_names");
    let diff_val = result.theta[diff_idx];
    assert!(diff_val > 0.0, "DIFF_CENTRAL must be positive, got {diff_val}");
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn test_sde_ofv_le_base_ofv() {
    // Reference: the OFV from the identical model fit without the
    // [diffusion] block (BASE_MODEL_SRC). Since [diffusion] adds an extra
    // free parameter (DIFF_CENTRAL ≥ 0) and the EKF observation variance
    // collapses to the residual-only variance when DIFF_CENTRAL → 0, the
    // SDE OFV must be ≤ the base OFV at the optimum.
    // The +1 unit of slack absorbs numerical noise from finite-difference
    // gradients, NLopt's stopping tolerance (`outer_gtol = 1e-3`), and the
    // truncated `outer_maxiter = 80` cap in `fast_foce_opts`; without the
    // slack we'd flake on iterations where the SDE fit stopped a hair
    // short of the base fit's OFV.
    let pop = make_sde_population();
    let opts = fast_foce_opts();

    let parsed_base = parse_full_model(BASE_MODEL_SRC).expect("base model should parse");
    let base_result = fit(&parsed_base.model, &pop, &parsed_base.model.default_params, &opts)
        .expect("base fit should succeed");

    let parsed_sde = parse_full_model(SDE_MODEL_SRC).expect("SDE model should parse");
    let sde_result = fit(&parsed_sde.model, &pop, &parsed_sde.model.default_params, &opts)
        .expect("SDE fit should succeed");

    assert!(
        sde_result.ofv <= base_result.ofv + 1.0,
        "SDE OFV ({}) should not be worse than base OFV ({}) by more than 1 unit",
        sde_result.ofv,
        base_result.ofv,
    );
}

/// SDE + gn / gn_hybrid must fail with a clear error message.
#[test]
fn sde_gn_returns_error() {
    use crate::types::EstimationMethod;

    let parsed = parse_full_model(SDE_MODEL_SRC).expect("SDE model should parse");
    let pop = {
        // Minimal single-subject population (no data needed — error fires before fitting).
        use crate::types::{DoseEvent, Population, Subject};
        let subj = Subject {
            id: "1".into(),
            doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            obs_times: vec![1.0],
            observations: vec![1.0],
            obs_cmts: vec![1],
            cens: vec![0],
            ..Default::default()
        };
        Population {
            subjects: vec![subj],
            covariate_names: Vec::new(),
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        }
    };

    for method in [EstimationMethod::FoceGn, EstimationMethod::FoceGnHybrid] {
        let opts = FitOptions { method, ..FitOptions::default() };
        let result = fit(&parsed.model, &pop, &parsed.model.default_params, &opts);
        assert!(result.is_err(), "expected error for {:?} + SDE", method);
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("gn") || msg.contains("gn_hybrid"),
            "error message should mention gn: {msg}"
        );
    }
}

/// Issue #175: an SDE ([diffusion]) model must surface the experimental
/// feature warning, classified into the `experimental` category. The check
/// is data-independent (`check_experimental_features` takes only the model),
/// so `ferx check` reports it even without a `--data` file. Fast — no fit.
#[test]
fn sde_emits_experimental_warning() {
    let parsed = parse_full_model(SDE_MODEL_SRC).expect("SDE model should parse");
    let diags = super::check_experimental_features(&parsed.model);
    let exp = diags
        .iter()
        .find(|d| d.code == "W_EXPERIMENTAL_SDE")
        .expect("SDE model should emit W_EXPERIMENTAL_SDE");
    assert_eq!(exp.severity, crate::diagnostics::Severity::Warning);
    assert_eq!(crate::types::classify_warning(&exp.message).category.as_str(), "experimental");

    // #1285 (#1350 row 10a): "experimental" alone does not tell a user *what*
    // is fitted. Since #1285 the filter corrects its state with the data, and the
    // message says the fit scores its one-step-ahead predictions — and no longer
    // that the mean is never corrected. Mutation: restoring the old sentence.
    //
    // The category assertion above is load-bearing for the wording: the
    // `classify_warning` chain tests "autocorrelation" / "durbin" *before*
    // "experimental feature", so a future edit that explains the filter in
    // those words would silently re-file this warning under
    // `dw_autocorrelation`.
    assert!(
        exp.message.contains("one-step-ahead predictions")
            && !exp.message.contains("never corrected"),
        "W_EXPERIMENTAL_SDE must say what an SDE fit scores: {}",
        exp.message
    );

    // Sanity: a non-SDE model must NOT emit the experimental warning.
    let base = parse_full_model(BASE_MODEL_SRC).expect("base model should parse");
    assert!(
        super::check_experimental_features(&base.model)
            .iter()
            .all(|d| d.code != "W_EXPERIMENTAL_SDE"),
        "non-SDE model should not emit W_EXPERIMENTAL_SDE"
    );
}

/// #1263: dosing features the EKF/SDE path silently drops must **warn**, mirroring the
/// `W_SDE_RESET` precedent, rather than return a plausible wrong number.
///
/// `solve_ekf` never calls `DoseAttrMap::lagtime` at all. The gap does not fail; it is in the
/// filter's predictions the fit scores (`IPRED`, #1285). The `SS=1`
/// gap that sat next to it (`W_SDE_STEADY_STATE`) closed on #1260 — the filter now
/// equilibrates the record, so the warning is gone and the population that used to
/// raise it is asserted clean below.
///
/// Each case is asserted against its **own** control — the same population without the
/// feature — so a warning that fired unconditionally would fail here too.
mod sde_unsupported_dosing_warnings {
    use super::*;

    /// The shared SDE model with a `lagtime` bound, so `model.has_lagtime()` is true.
    const SDE_LAG_MODEL_SRC: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 1.0, 500.0)
  theta TVLAG(0.5, 0.01, 5.0)
  omega ETA_CL ~ 0.09
  sigma ADD ~ 1.0 FIX

[individual_parameters]
  CL      = TVCL * exp(ETA_CL)
  V       = TVV
  lagtime = TVLAG

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -(CL/V) * central

[diffusion]
  central ~ 0.5

[error_model]
  DV ~ additive(ADD)

[fit_options]
  method = foce
"#;

    /// The same, without `[diffusion]` — the non-SDE control for the lag warning.
    const ODE_LAG_MODEL_SRC: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 1.0, 500.0)
  theta TVLAG(0.5, 0.01, 5.0)
  omega ETA_CL ~ 0.09
  sigma ADD ~ 1.0 FIX

[individual_parameters]
  CL      = TVCL * exp(ETA_CL)
  V       = TVV
  lagtime = TVLAG

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -(CL/V) * central

[error_model]
  DV ~ additive(ADD)

[fit_options]
  method = foce
"#;

    fn codes(src: &str, pop: &Population) -> Vec<String> {
        let parsed = parse_full_model(src).expect("model parses");
        let m = &parsed.model;
        super::super::check_model_data_warnings(m, pop, &m.default_params)
            .iter()
            .map(|d| d.code.clone())
            .collect()
    }

    /// `make_sde_population` with every subject's dose flipped to `SS=1, II=12`.
    fn ss_population() -> Population {
        let mut pop = make_sde_population();
        for s in &mut pop.subjects {
            s.doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0)];
        }
        pop
    }

    #[test]
    fn a_lagtime_under_diffusion_warns() {
        let pop = make_sde_population();
        assert!(
            codes(SDE_LAG_MODEL_SRC, &pop).contains(&"W_SDE_LAGTIME".to_string()),
            "a [diffusion] model declaring lagtime must raise W_SDE_LAGTIME"
        );
        // Control 1 — the same lagtime with no [diffusion] block. Isolates the SDE half
        // of the predicate: without this the warning could be keyed on lagtime alone.
        assert!(
            !codes(ODE_LAG_MODEL_SRC, &pop).contains(&"W_SDE_LAGTIME".to_string()),
            "an ODE model with a lagtime must NOT raise W_SDE_LAGTIME"
        );
        // Control 2 — [diffusion] with no lagtime. Isolates the other half.
        assert!(
            !codes(SDE_MODEL_SRC, &pop).contains(&"W_SDE_LAGTIME".to_string()),
            "a [diffusion] model without a lagtime must NOT raise W_SDE_LAGTIME"
        );
    }

    /// `W_SDE_STEADY_STATE` was retired on #1260: an `SS=1` record under `[diffusion]` is
    /// equilibrated by the filter (`ode::ekf::equilibrate_ss_ekf`), so the check must not
    /// tell the user to expand it into a dose train any more. Pinned against the lagtime
    /// warning on the same population, so an SDE check that went silent altogether would
    /// fail here rather than pass by omission.
    #[test]
    fn a_steady_state_dose_under_diffusion_no_longer_warns() {
        let ss = ss_population();
        let got = codes(SDE_MODEL_SRC, &ss);
        assert!(
            !got.iter().any(|c| c == "W_SDE_STEADY_STATE"),
            "an SS=1 record under [diffusion] is equilibrated since #1260; got {got:?}"
        );
        assert!(
            codes(SDE_LAG_MODEL_SRC, &ss).contains(&"W_SDE_LAGTIME".to_string()),
            "the sibling lagtime gap on the same population must still be named"
        );
    }

    /// `W_SDE_RESET` names a reset the EKF ignores. One on the subject's first record (every
    /// first dose written `EVID=4`) re-seeds the state the filter starts from, so ignoring it
    /// changes nothing and it does not warn (#3094); one after the first dose still does.
    #[test]
    fn a_first_record_reset_under_diffusion_does_not_warn() {
        let with_resets = |reset_times: Vec<f64>| {
            let mut pop = make_sde_population();
            pop.subjects[0].reset_times = reset_times;
            codes(SDE_MODEL_SRC, &pop).contains(&"W_SDE_RESET".to_string())
        };
        assert!(with_resets(vec![2.0]), "a reset after the dose must warn");
        assert!(!with_resets(vec![0.0]), "a first-record reset is a no-op");
        assert!(!with_resets(vec![]));
    }

    /// The message has to name the workaround, not just the gap — a warning that says
    /// only "not supported" leaves the user with a silently wrong objective and no move.
    #[test]
    fn the_messages_say_what_to_do_instead() {
        let parsed_lag = parse_full_model(SDE_LAG_MODEL_SRC).expect("model parses");
        let ml = &parsed_lag.model;
        let lag_diags =
            super::super::check_model_data_warnings(ml, &make_sde_population(), &ml.default_params);
        let lag =
            lag_diags.iter().find(|d| d.code == "W_SDE_LAGTIME").expect("W_SDE_LAGTIME present");
        assert_eq!(lag.severity, crate::diagnostics::Severity::Warning);
        assert!(
            lag.message.contains("record time"),
            "the lag warning must say what happens instead: {}",
            lag.message
        );
    }
}

/// #1260 at the objective: an `SS=1` record under `[diffusion]` scores like the explicit
/// train it stands for.
///
/// The issue's own fixture — Michaelis–Menten elimination (`VMAX = 20`, `KM = 50`),
/// `central ~ 5.0` diffusion, one subject dosed 100 mg every 12 h for 480 h and observed
/// at 2, 5, 8 and 11 h after the last dose — scored **610.41** from one `SS=1, II=12`
/// record against **489.88** from the 41 explicit records (Δ 120.53), while the ODE path
/// gave the identical objective both ways. The filter applied the record as a single
/// dose from a zero state with `P = 0`. Now it equilibrates the pair (`solve_ekf`'s
/// `SS=1` hook), and the two spellings are the same subject again.
///
/// Evaluation-only (`outer_maxiter = 0`): the fit is the objective at the initial vector,
/// so nothing here depends on where an optimizer stops. What the objective sees is the
/// filter covariance only — `likelihood.rs` discards the EKF mean and `IPRED` is the ODE
/// path's, equilibrated either way — so this is the `p_obs` half of the fix end to end;
/// the nonlinear RHS makes the run-in's *mean* reach it through the Riccati Jacobian, and
/// the mean itself is pinned in `ode::ekf`'s tests. The `SS=0` control pins the straddle —
/// it must sit far from the train, or the bound would be met by ignoring the flag. The
/// warning that used to name this gap (`W_SDE_STEADY_STATE`) must be gone from the fit
/// too.
mod sde_steady_state_scores_like_the_explicit_train {
    use super::*;

    const MM_SDE_SRC: &str = r#"
[parameters]
  theta TVVMAX(20.0, 1.0, 100.0)
  theta TVKM(50.0, 1.0, 500.0)
  omega ETA_VMAX ~ 1e-4
  sigma PROP ~ 1e-4

[individual_parameters]
  VMAX = TVVMAX * exp(ETA_VMAX)
  KM = TVKM

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -VMAX * central / (KM + central)

[diffusion]
  central ~ 5.0

[error_model]
  DV ~ proportional(PROP)

[fit_options]
  method = foce
"#;

    fn subject(doses: Vec<DoseEvent>) -> Population {
        let mut pop = make_sde_population();
        pop.subjects.truncate(1);
        let s = &mut pop.subjects[0];
        s.doses = doses;
        s.obs_times = vec![482.0, 485.0, 488.0, 491.0];
        // The train's own trajectory (`solve_ekf` on the 41 records, 4 s.f.), so the
        // train scores its floor and every bias in the record's arm is paid in full.
        s.observations = vec![80.47, 47.18, 23.03, 9.155];
        s.obs_cmts = vec![1; 4];
        s.cens = vec![0; 4];
        s.occasions = vec![1; 4];
        pop
    }

    fn ofv(pop: &Population) -> (f64, Vec<String>) {
        let parsed = parse_full_model(MM_SDE_SRC).expect("model parses");
        let m = &parsed.model;
        let opts =
            FitOptions { outer_maxiter: 0, run_covariance_step: false, ..FitOptions::default() }
                .quiet();
        let fit = fit(m, pop, &m.default_params, &opts).expect("evaluation succeeds");
        assert!(fit.ofv.is_finite(), "non-finite objective {}", fit.ofv);
        (fit.ofv, fit.warnings)
    }

    #[test]
    fn one_ss_record_scores_like_forty_one_explicit_doses() {
        let ss = subject(vec![DoseEvent::new(480.0, 100.0, 1, 0.0, true, 12.0)]);
        let train = subject(
            (0..=40).map(|k| DoseEvent::new(12.0 * k as f64, 100.0, 1, 0.0, false, 0.0)).collect(),
        );
        let single = subject(vec![DoseEvent::new(480.0, 100.0, 1, 0.0, false, 0.0)]);
        let (got, warnings) = ofv(&ss);
        let (want, _) = ofv(&train);
        let (was, _) = ofv(&single);
        // Measured: 10.125362 vs 10.125364 (2e-6: the EBE now converges on the exact kernel
        // gradient, so the two subjects stop at slightly different points; they were
        // bit-identical on the FD gradient). The straddle is measured against the
        // OLD behaviour itself, not inferred from the control below: with the `SS=1` hook
        // in `solve_ekf` disabled, this arm scores **9.290403** — 0.835 *below* the train,
        // `p_obs` 55 % low at the first sample and 2–3 % low after the first update on an
        // `IPRED` that is the ODE path's and so already equilibrated. The bound sits four
        // orders inside that gap. (The issue's 120.53 was on DVs with more residual
        // leverage.)
        assert!(
            (got - want).abs() < 1e-4,
            "SS=1 record scores {got:.6} against the explicit train's {want:.6}"
        );
        // Non-degeneracy of the flag: the `SS=0` control scores 15.2427, a 5.12 gap. That is
        // *not* the pre-fix number — with the flag off, the ODE path's `IPRED` is single-dose
        // too, so both halves of the objective move — but it pins that this fixture can
        // tell a record read as one dose from the train at all.
        assert!(
            (was - want).abs() > 1.5,
            "the single-dose control must sit far from the train ({was:.3} vs {want:.3}) \
             for the bound above to test anything"
        );
        assert!(
            !warnings.iter().any(|w| w.contains("W_SDE_STEADY_STATE")
                || w.contains("Steady-state doses are not yet equilibrated")),
            "the retired SS warning must not reach the fit: {warnings:?}"
        );
    }
}

/// `examples/warfarin_sde.ferx` fits on the exact gradient: no `gradient = fd` line, and a
/// FOCE fit on a small population reports no finite-difference fallback. Dies when an SDE
/// subject declines the adjoint (the variance rows fail to record) and falls back per subject.
#[test]
fn the_warfarin_sde_example_fits_without_a_finite_difference_fallback() {
    let src =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/warfarin_sde.ferx"))
            .expect("example readable");
    assert!(!src.contains("gradient_method"), "the example must not pin FD");
    let parsed = parse_full_model(&src).expect("example parses");
    assert!(parsed.model.is_sde());
    let opts = FitOptions { outer_maxiter: 3, optimizer: Optimizer::Auto, ..fast_foce_opts() };
    let fit = fit(&parsed.model, &make_sde_population(), &parsed.model.default_params, &opts)
        .expect("fit runs");
    assert!(fit.ofv.is_finite());
    let fd: Vec<_> = fit.warnings.iter().filter(|w| w.contains("finite-difference")).collect();
    assert!(fd.is_empty(), "FD fallback reported: {fd:?}");
}

/// The same example with the covariance step on: the R-matrix through the variance rows and
/// the held-EBE score run, and no warning anywhere reports a finite-difference route.
#[test]
fn the_warfarin_sde_example_reports_no_fd_fallback_with_a_covariance_step() {
    let src =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/examples/warfarin_sde.ferx"))
            .expect("example readable");
    let parsed = parse_full_model(&src).expect("example parses");
    let opts = FitOptions {
        outer_maxiter: 3,
        optimizer: Optimizer::Auto,
        run_covariance_step: true,
        ..fast_foce_opts()
    };
    let fit = fit(&parsed.model, &make_sde_population(), &parsed.model.default_params, &opts)
        .expect("fit runs");
    assert!(fit.ofv.is_finite());
    assert!(fit.covariance_matrix.is_some(), "the covariance step must run");
    let fd: Vec<_> = fit
        .warnings
        .iter()
        .filter(|w| w.contains("finite-difference") || w.contains("finite difference"))
        .collect();
    assert!(fd.is_empty(), "FD fallback reported: {fd:?}");
}

/// #1285: the filter reads one parameter set per subject, at its baseline covariates. A kappa
/// under `[diffusion]` is refused before a fit; a time-varying covariate the model reads warns.
/// Each against its control: the same model without `[diffusion]`, and a static covariate.
mod sde_one_parameter_set {
    use super::*;

    fn src(kappa: bool, diffusion: bool, wt: bool) -> String {
        format!(
            "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 1.0, 500.0)\n  \
             omega ETA_CL ~ 0.09\n{}  sigma ADD ~ 1.0 FIX\n[individual_parameters]\n  \
             CL = TVCL * exp(ETA_CL{}){}\n  V = TVV\n[structural_model]\n  \
             ode(obs_cmt=central, states=[central])\n[odes]\n  d/dt(central) = -(CL/V) * central\n\
             {}[error_model]\n  DV ~ additive(ADD)\n[fit_options]\n  method = foce\n{}",
            if kappa { "  kappa KAPPA_CL ~ 0.04\n" } else { "" },
            if kappa { " + KAPPA_CL" } else { "" },
            if wt { " * WT / 70" } else { "" },
            if diffusion { "[diffusion]\n  central ~ 0.5\n" } else { "" },
            if kappa { "  iov_column = OCC\n" } else { "" },
        )
    }

    fn model(kappa: bool, diffusion: bool, wt: bool) -> CompiledModel {
        parse_full_model(&src(kappa, diffusion, wt)).expect("model parses").model
    }

    #[test]
    fn a_kappa_under_diffusion_is_refused() {
        let refused = |m: &CompiledModel| {
            super::super::check_model_options(m, &fast_foce_opts()).iter().any(|d| {
                d.code == "E_SDE_INCOMPATIBLE"
                    && d.severity == crate::diagnostics::Severity::Error
                    && d.message.contains("kappa")
            })
        };
        assert!(refused(&model(true, true, false)), "kappa × [diffusion] must be refused");
        assert!(!refused(&model(true, false, false)), "kappa without [diffusion] is an IOV fit");
        assert!(!refused(&model(false, true, false)), "[diffusion] without kappa is an SDE fit");
    }

    /// The filter conditions on Gaussian records only: M3 censoring and FREM pseudo-observations
    /// under `[diffusion]` are refused (#1285 review), each against the same model without the
    /// block and the SDE model without the shape.
    #[test]
    fn m3_and_frem_under_diffusion_are_refused() {
        let refused = |m: &CompiledModel, what: &str| {
            super::super::check_model_options(m, &fast_foce_opts()).iter().any(|d| {
                d.code == "E_SDE_INCOMPATIBLE"
                    && d.severity == crate::diagnostics::Severity::Error
                    && d.message.contains(what)
            })
        };
        let m3 = |diffusion: bool| {
            let mut m = model(false, diffusion, false);
            m.bloq_method = BloqMethod::M3;
            m
        };
        let frem = |diffusion: bool| {
            let mut m = model(false, diffusion, false);
            m.frem_config = Some(FremConfig {
                fremtype_to_indices: std::collections::HashMap::from([(100, (0, 0))]),
                covariate_sigma_index: 0,
            });
            m
        };
        assert!(refused(&m3(true), "bloq_method = m3"), "M3 × [diffusion] must be refused");
        assert!(!refused(&m3(false), "bloq_method = m3"), "M3 alone is an M3 fit");
        assert!(refused(&frem(true), "FREM"), "FREM × [diffusion] must be refused");
        assert!(!refused(&frem(false), "FREM"), "FREM alone is a FREM fit");
        let sde = model(false, true, false);
        assert!(!refused(&sde, "bloq_method = m3") && !refused(&sde, "FREM"), "plain SDE");
    }

    #[test]
    fn a_time_varying_covariate_under_diffusion_warns() {
        let pop = |varies: bool| {
            let mut p = make_sde_population();
            for s in &mut p.subjects {
                s.covariates.insert("WT".into(), 70.0);
                let w = |v: f64| std::collections::HashMap::from([("WT".to_string(), v)]);
                s.obs_covariates = vec![w(70.0), w(70.0), w(if varies { 80.0 } else { 70.0 })];
            }
            p
        };
        let warns = |m: &CompiledModel, p: &Population| {
            super::super::check_model_data_warnings(m, p, &m.default_params)
                .iter()
                .find(|d| d.code == "W_SDE_TV_COVARIATE")
                .map(|d| d.message.clone())
        };
        let msg = warns(&model(false, true, true), &pop(true)).expect("must warn");
        assert!(msg.starts_with("4 subject(s)") && msg.contains("first value"), "{msg}");
        assert!(warns(&model(false, true, true), &pop(false)).is_none(), "a static WT");
        assert!(warns(&model(false, false, true), &pop(true)).is_none(), "no [diffusion]");
        assert!(warns(&model(false, true, false), &pop(true)).is_none(), "WT not read");
    }
}

/// #1285: an SDE fit's sdtab reports what its objective scores. `IPRED` is the filter's
/// one-step-ahead prediction (`ekf_rows`), and `IWRES` is the innovation over
/// `sqrt(R + P)`. Controls: the ODE prediction and the `sqrt(R)` scaling are each a different
/// number on this fixture, so reverting either half fails.
#[test]
fn sde_sdtab_reports_the_filtered_prediction_and_its_variance() {
    let m = parse_full_model(SDE_MODEL_SRC).expect("parse").model;
    let mut pop = make_sde_population();
    pop.subjects.truncate(1);
    let p = m.default_params.clone();
    let eta = nalgebra::DVector::from_vec(vec![0.05]);
    let h = nalgebra::DMatrix::from_column_slice(3, 1, &[-9.0, -27.0, -36.0]);
    let (subjects, _) = super::postfit::compute_subject_results(
        &m,
        &pop,
        &p,
        std::slice::from_ref(&eta),
        std::slice::from_ref(&h),
        &[Vec::new()],
        false,
        None,
        None,
        false,
    );
    let (s, r) = (&pop.subjects[0], &subjects[0]);
    let (f, pv) = crate::stats::likelihood::ekf_rows(
        &m,
        s,
        &p.theta,
        eta.as_slice(),
        &p.sigma.values,
        &p.residual_correlations,
        None,
    );
    let ode = crate::pk::compute_predictions_with_tv(&m, s, &p.theta, eta.as_slice());
    let rv = p.sigma.values[0] * p.sigma.values[0];
    for j in 0..3 {
        let y = s.observations[j];
        assert_eq!(r.ipred[j].to_bits(), f[j].to_bits(), "row {j}: IPRED is the filter's");
        let want = (y - f[j]) / (rv + pv[j]).sqrt();
        assert!((r.iwres[j] - want).abs() <= 1e-12 * want.abs().max(1.0), "row {j}: {r:?}");
        if j > 0 {
            assert!((f[j] - ode[j]).abs() > 1e-3, "row {j}: the filter must have moved");
            assert!(pv[j] > 1e-3 * rv, "row {j}: P must be live");
        }
    }
}
