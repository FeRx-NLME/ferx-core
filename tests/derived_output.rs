//! Integration tests for `[derived]` and `[output]` blocks (Steps 5–10).
//!
//! Tier 2: parse-time validation (fast, no `slow-tests` gate). Tier 3 tests
//! that require a full fit to convergence are gated with `#[cfg_attr(..., ignore)]`.

use ferx_core::api::{check_model_data, tafd_tad_for_subject};
use ferx_core::parser::model_parser::{parse_full_model, parse_model_string};
use ferx_core::types::{DoseEvent, Population, Subject};
use ferx_core::{fit, FitOptions};
use std::collections::HashMap;

mod common;

// ── Minimal model template ───────────────────────────────────────────────────

const BASE_MODEL: &str = "
[parameters]
  theta CL(1.0, 0, 100)
  theta V(10.0, 0, 1000)
  omega ETA_CL ~ 0.09
  sigma PROP   ~ 0.01

[individual_parameters]
  CL = exp(log(CL) + ETA_CL)
  V  = V

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)
";

fn base_with_extra(extra: &str) -> String {
    format!("{BASE_MODEL}\n{extra}")
}

fn one_dose_population() -> Population {
    let obs_times = vec![1.0, 4.0, 12.0, 24.0];
    let n_obs = obs_times.len();
    let mut cov = HashMap::new();
    cov.insert("WT".to_string(), 70.0);
    Population {
        covariate_names: vec!["WT".to_string()],
        dv_column: "DV".to_string(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
        subjects: vec![{
            let mut s = common::subject(
                "1",
                vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                obs_times,
                vec![5.0, 3.0, 1.5, 0.7],
                vec![1; n_obs],
            );
            s.covariates = cov;
            s
        }],
    }
}

// ── Parser validation tests ───────────────────────────────────────────────────

#[test]
fn derived_name_conflict_returns_err() {
    let src = base_with_extra("[derived]\n  IPRED = CL / V");
    let result = parse_full_model(&src);
    assert!(result.is_err(), "IPRED is a built-in column — must error");
    let msg = match result {
        Err(e) => e,
        Ok(_) => panic!("expected Err"),
    };
    assert!(msg.contains("E_DERIVED_NAME_CONFLICT"), "expected E_DERIVED_NAME_CONFLICT in: {msg}");
}

#[test]
fn derived_eta_name_conflict_returns_err() {
    let src = base_with_extra("[derived]\n  ETA_CL = CL / V");
    let result = parse_full_model(&src);
    assert!(result.is_err(), "ETA_CL is an eta name — must error");
    let msg = match result {
        Err(e) => e,
        Ok(_) => panic!("expected Err"),
    };
    assert!(msg.contains("E_DERIVED_NAME_CONFLICT"), "expected E_DERIVED_NAME_CONFLICT in: {msg}");
}

#[test]
fn derived_theta_name_conflict_returns_err() {
    let src = base_with_extra("[derived]\n  CL = V / V");
    let result = parse_full_model(&src);
    assert!(result.is_err(), "CL is an indiv param name — must error");
    let msg = match result {
        Err(e) => e,
        Ok(_) => panic!("expected Err"),
    };
    assert!(msg.contains("E_DERIVED_NAME_CONFLICT"));
}

#[test]
fn output_unknown_column_emits_error() {
    let src = base_with_extra("[output]\n  UNKNOWN_COLUMN");
    let model = parse_full_model(&src).expect("parse ok").model;
    let pop = one_dose_population();
    let diags = check_model_data(&model, &pop);
    let codes: Vec<&str> = diags.iter().map(|d| d.code.as_str()).collect();
    assert!(
        codes.contains(&"E_OUTPUT_UNKNOWN_COLUMN"),
        "expected E_OUTPUT_UNKNOWN_COLUMN in: {codes:?}"
    );
}

#[test]
fn output_duplicate_tafd_emits_warning() {
    let src = base_with_extra("[output]\n  TAFD");
    let model = parse_full_model(&src).expect("parse ok").model;
    let pop = one_dose_population();
    let diags = check_model_data(&model, &pop);
    let codes: Vec<&str> = diags.iter().map(|d| d.code.as_str()).collect();
    assert!(codes.contains(&"W_OUTPUT_DUPLICATE"), "expected W_OUTPUT_DUPLICATE in: {codes:?}");
}

#[test]
fn output_valid_covariate_no_error() {
    let src = base_with_extra("[output]\n  WT");
    let model = parse_full_model(&src).expect("parse ok").model;
    let pop = one_dose_population();
    let diags = check_model_data(&model, &pop);
    let errors: Vec<&str> = diags
        .iter()
        .filter(|d| d.severity == ferx_core::diagnostics::Severity::Error)
        .map(|d| d.code.as_str())
        .collect();
    assert!(errors.is_empty(), "WT is a covariate — no errors expected; got: {errors:?}");
}

#[test]
fn derived_integral_step_ignored_warning_for_dv() {
    let src = base_with_extra("[derived]\n  AUC = integral(DV, from=0, to=24, step=0.1)");
    let result = parse_full_model(&src).expect("parse ok");
    let has_step_warn =
        result.model.parse_warnings.iter().any(|w| w.contains("W_DERIVED_STEP_IGNORED"));
    assert!(
        has_step_warn,
        "expected W_DERIVED_STEP_IGNORED when step= given for DV integral; got: {:?}",
        result.model.parse_warnings
    );
}

// ── TAFD/TAD helper unit tests ────────────────────────────────────────────────

fn make_subject_with_doses(obs_times: Vec<f64>, doses: Vec<DoseEvent>) -> Subject {
    let n = obs_times.len();
    common::subject("1", doses, obs_times, vec![0.0; n], vec![1; n])
}

#[test]
fn tafd_correct_single_dose() {
    // Dose at t=5, obs at t=10 → TAFD = 5
    let subj =
        make_subject_with_doses(vec![10.0], vec![DoseEvent::new(5.0, 100.0, 1, 0.0, false, 0.0)]);
    let (tafd, _) = tafd_tad_for_subject(&subj, 0, &[]);
    assert!((tafd - 5.0).abs() < 1e-10, "TAFD should be 5, got {tafd}");
}

#[test]
fn tafd_nan_when_no_dose() {
    // No doses → TAFD is NaN
    let subj = make_subject_with_doses(vec![10.0], vec![]);
    let (tafd, _) = tafd_tad_for_subject(&subj, 0, &[]);
    assert!(tafd.is_nan(), "TAFD should be NaN with no doses, got {tafd}");
}

#[test]
fn tad_nan_when_dose_after_obs() {
    // Dose at t=20, obs at t=1 → no prior dose → TAD is NaN
    let subj =
        make_subject_with_doses(vec![1.0], vec![DoseEvent::new(20.0, 100.0, 1, 0.0, false, 0.0)]);
    let (_, tad) = tafd_tad_for_subject(&subj, 0, &[]);
    assert!(tad.is_nan(), "TAD should be NaN when dose is after obs, got {tad}");
}

#[test]
fn tad_ss_modular() {
    // SS dose at t=0, II=12, obs at t=50 → TAD = 50 mod 12 = 2
    let mut dose = DoseEvent::new(0.0, 100.0, 1, 0.0, false, 12.0);
    dose.ss = true;
    let subj = make_subject_with_doses(vec![50.0], vec![dose]);
    let (_, tad) = tafd_tad_for_subject(&subj, 0, &[]);
    assert!((tad - 2.0).abs() < 1e-10, "TAD(SS) should be 2, got {tad}");
}

#[test]
fn tad_after_addl_expanded_doses() {
    // Dose at t=0, plus explicit doses at t=24,48 (simulating ADDL=2, II=24).
    // Obs at t=50 → last effective dose at t=48 → TAD=2
    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(24.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(48.0, 100.0, 1, 0.0, false, 0.0),
    ];
    let subj = make_subject_with_doses(vec![50.0], doses);
    let (_, tad) = tafd_tad_for_subject(&subj, 0, &[]);
    assert!((tad - 2.0).abs() < 1e-10, "TAD should be 2, got {tad}");
}

// ── Per-dose-occasion absorption lag (BID across occasions; follow-up to #238) ──

#[test]
fn tad_bid_explicit_no_lag() {
    // Explicit q12h BID, no lag: TAD = time since the most recent dose.
    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(24.0, 100.0, 1, 0.0, false, 0.0),
    ];
    let subj = make_subject_with_doses(vec![6.0, 14.0, 26.0], doses);
    let tad: Vec<f64> = (0..3).map(|j| tafd_tad_for_subject(&subj, j, &[]).1).collect();
    assert_eq!(tad, vec![6.0, 2.0, 2.0], "BID TAD = time since the most recent q12h dose");
}

#[test]
fn tad_bid_uniform_lag_excludes_unabsorbed_dose() {
    // Uniform lag = 1h (no IOV on lag). A dose whose lagged arrival is after the
    // observation is excluded from the "most recent dose" pick.
    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
    ];
    // obs @12.5: evening dose @12 arrives @13 — not yet → from morning (arrived @1).
    let subj_a = make_subject_with_doses(vec![12.5], doses.clone());
    let tad_a = tafd_tad_for_subject(&subj_a, 0, &[1.0, 1.0]).1;
    assert!((tad_a - 11.5).abs() < 1e-12, "evening dose not yet absorbed: TAD {tad_a}");
    // obs @13.5: evening dose arrived @13 → TAD = 0.5.
    let subj_b = make_subject_with_doses(vec![13.5], doses);
    let tad_b = tafd_tad_for_subject(&subj_b, 0, &[1.0, 1.0]).1;
    assert!((tad_b - 0.5).abs() < 1e-12, "evening dose absorbed: TAD {tad_b}");
}

#[test]
fn tad_bid_per_dose_occasion_lag() {
    // BID spanning two IOV occasions with IOV on the absorption lag:
    //   morning dose @0  (occasion 1, lag 1.0)
    //   evening dose @12 (occasion 2, lag 1.5)
    //   obs @13          (occasion 2)
    // The evening dose arrives at 13.5 — not yet absorbed at obs 13 — so TAD must
    // count from the morning dose's arrival at 1.0 → 12.0.
    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
    ];
    let subj = make_subject_with_doses(vec![13.0], doses);

    // Correct: each dose shifted by its own occasion's lag.
    let tad_per_dose = tafd_tad_for_subject(&subj, 0, &[1.0, 1.5]).1;
    assert!(
        (tad_per_dose - 12.0).abs() < 1e-12,
        "per-dose lag must pick the morning dose @1.0 → TAD 12.0, got {tad_per_dose}"
    );

    // Regression contrast: a single obs-occasion scalar (1.5) applied to both
    // doses mis-shifts the morning dose → 11.5, the behaviour this follow-up
    // removes. (Pre-#238, the zero-lag scalar gave 1.0 — the wrong dose entirely.)
    let tad_uniform = tafd_tad_for_subject(&subj, 0, &[1.5, 1.5]).1;
    assert!(
        (tad_uniform - 11.5).abs() < 1e-12,
        "single obs-occasion lag mis-shifts the morning dose, got {tad_uniform}"
    );
}

// ── End-to-end: fit() produces finite extra_columns ──────────────────────────

/// End-to-end coverage: after a short FOCE-I fit, extra_columns from [derived]
/// and [output] must be populated with finite, non-NaN values for every subject.
/// Exercises the full post-fit derived pipeline including PerRow, Aggregate, and
/// the output-column echo.
#[test]
fn fit_produces_finite_derived_and_output_columns() {
    const MODEL: &str = "
[parameters]
  theta CL(1.0, 0.01, 50.0)
  theta V(10.0, 0.1, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP   ~ 0.01

[individual_parameters]
  CL = CL * exp(ETA_CL)
  V  = V

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)

[derived]
  Cmax = max(IPRED)
  AUC  = integral(IPRED, from=0, to=24)

[output]
  CL

[fit_options]
  method   = focei
  maxiter  = 2
  gradient = fd
";
    let model = parse_model_string(MODEL).expect("model must parse");
    let pop = one_dose_population();

    let mut opts = FitOptions::default();
    opts.verbose = false;
    let result = fit(&model, &pop, &model.default_params, &opts).expect("short fit must not error");

    // Every subject result must have extra_columns for Cmax, AUC, and CL.
    for sr in &result.subjects {
        for name in &["Cmax", "AUC", "CL"] {
            let col =
                sr.extra_columns.iter().find(|(n, _)| n == name).unwrap_or_else(|| {
                    panic!("extra column '{name}' missing for subject {}", sr.id)
                });
            assert!(!col.1.is_empty(), "column '{name}' is empty for subject {}", sr.id);
            for &v in &col.1 {
                assert!(
                    v.is_finite(),
                    "column '{name}' has non-finite value {v} for subject {}",
                    sr.id
                );
            }
        }
    }
}

/// Regression: an [output] covariate written in all lower case against an upper-case
/// dataset header must echo the covariate value, not NaN. A name resolves its key as
/// written, in all upper case or in all lower case (`column_match`, #3476): `wt` is
/// `WT`'s lower-case spelling, so `validate_output_columns` accepts it and the post-fit
/// echo in `compute_extra_output_columns` reads `WT`.
#[test]
fn output_covariate_lower_case_echo() {
    const MODEL: &str = "
[parameters]
  theta CL(1.0, 0.01, 50.0)
  theta V(10.0, 0.1, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP   ~ 0.01

[individual_parameters]
  CL = CL * exp(ETA_CL)
  V  = V

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)

[output]
  wt

[fit_options]
  method   = focei
  maxiter  = 2
  gradient = fd
";
    let model = parse_model_string(MODEL).expect("model must parse");
    // Population covariate header is uppercase `WT` = 70.0; the [output] entry
    // is lowercase `wt`.
    let pop = one_dose_population();

    let mut opts = FitOptions::default();
    opts.verbose = false;
    let result = fit(&model, &pop, &model.default_params, &opts).expect("short fit must not error");

    for sr in &result.subjects {
        let col = sr
            .extra_columns
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case("wt"))
            .unwrap_or_else(|| panic!("output column 'wt' missing for subject {}", sr.id));
        assert!(!col.1.is_empty(), "column 'wt' is empty for subject {}", sr.id);
        for &v in &col.1 {
            assert_eq!(
                v, 70.0,
                "output 'wt' must echo covariate header WT=70 for subject {}, got {v}",
                sr.id
            );
        }
    }
}

/// Regression for #610: a `[derived]` column that references the `TIME` built-in
/// must evaluate `TIME` at each observation's event time, not the 0.0 model-time
/// default. Before the fix `[derived]` evaluated `Expression::Time` against an
/// unset thread-local, so every row read 0.0 — a silently wrong diagnostic.
#[test]
fn derived_time_builtin_echoes_per_observation_time() {
    let src = base_with_extra("[derived]\n  T_ECHO = TIME");
    let model = parse_model_string(&src).expect("model with [derived] TIME parses");
    let pop = one_dose_population(); // obs_times = [1, 4, 12, 24]
    let expected = [1.0, 4.0, 12.0, 24.0];

    let mut opts = FitOptions::default();
    opts.verbose = false;
    opts.outer_maxiter = 1;
    let result = fit(&model, &pop, &model.default_params, &opts).expect("short fit must not error");

    let sr = &result.subjects[0];
    let col = sr
        .extra_columns
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case("T_ECHO"))
        .expect("derived column T_ECHO present");
    assert_eq!(col.1.len(), expected.len(), "one T_ECHO value per observation");
    for (got, want) in col.1.iter().zip(expected) {
        assert!(
            (got - want).abs() < 1e-9,
            "T_ECHO must equal the observation TIME (got {got}, want {want}); \
             a value of 0.0 is the pre-#610 frozen-time bug"
        );
    }
}

/// #2149: `x mod 0` is `0` in `[derived]` (the tree evaluator) exactly as in
/// `[individual_parameters]` (the bytecode VM). Before the fix `ZD` was `NaN`
/// on every row while `ZI`, the same expression read back from the VM, was `0`.
#[test]
fn derived_mod_zero_matches_individual_parameters() {
    let src = "
[parameters]
  theta CL(1.0, 0, 100)
  theta V(10.0, 0, 1000)
  omega ETA_CL ~ 0.09
  sigma PROP   ~ 0.01

[individual_parameters]
  Z  = TIME mod 0
  CL = exp(log(CL) + ETA_CL) * (1 + Z)
  V  = V

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)

[derived]
  ZD = TIME mod 0
  ZI = Z
";
    let model = parse_model_string(src).expect("model with `mod 0` parses");
    let pop = one_dose_population();

    let mut opts = FitOptions::default();
    opts.verbose = false;
    opts.outer_maxiter = 1;
    let result = fit(&model, &pop, &model.default_params, &opts).expect("short fit must not error");

    let sr = &result.subjects[0];
    let col = |name: &str| {
        sr.extra_columns
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .unwrap_or_else(|| panic!("derived column {name} present"))
            .1
            .clone()
    };
    let (zd, zi) = (col("ZD"), col("ZI"));
    assert_eq!(zd.len(), 4, "one ZD value per observation");
    assert_eq!(zi.len(), 4, "one ZI value per observation");
    for (d, i) in zd.iter().zip(&zi) {
        assert_eq!(*i, 0.0, "[individual_parameters] `TIME mod 0` is 0");
        assert_eq!(*d, *i, "[derived] `TIME mod 0` must equal the VM's value");
    }
}

/// Parser must reject step=0 and step negative in [derived] integral().
#[test]
fn integral_step_zero_is_rejected_at_parse() {
    let src = base_with_extra("[derived]\n  AUC = integral(IPRED, from=0, to=24, step=0)");
    let err = parse_full_model(&src).err().expect("step=0 must be rejected at parse time");
    assert!(
        err.contains("step") && err.contains("positive"),
        "error should cite step= and positive, got: {err}"
    );
}

/// Parser must reject window=0 in [derived] integral().
#[test]
fn integral_window_zero_is_rejected_at_parse() {
    let src = base_with_extra("[derived]\n  AUC = integral(IPRED, window=0)");
    let err = parse_full_model(&src).err().expect("window=0 must be rejected at parse time");
    assert!(
        err.contains("window") && err.contains("positive"),
        "error should cite window= and positive, got: {err}"
    )
}

/// Regression (#375): a `[derived]` **grid integral** over `compartments[i]` must
/// degrade to `NaN` for a subject dosing a non-default compartment, exactly like
/// the per-observation `compartments[i]` column next to it.
///
/// The two are computed by different code paths — the per-obs column by
/// `compute_predictions_with_states`, the integral by a dense-grid reconstruction
/// in `api::output_columns` — and they must consult the *same* predicate for
/// "superposition cannot place this dose". When the grid path still used the older,
/// narrower `has_oral_depot_infusion`, it fell through to the compartment-blind
/// `analytical_state_at_times`: in the same sdtab row `compartments[1]` read `NaN`
/// while `integral(compartments[1], 0→24)` read 19.17 against a true 31.13 (a
/// `1e-12` `[odes]` twin of the same system) — a confident wrong number beside a
/// column that correctly admitted it had none.
/// #1187 at the `[derived]` grid. `integral(compartments[..])` reconstructs its grid with
/// `ode_dense_solve_states` (`api::output_columns`), which resolved infusions through the
/// unguarded `gated_infusions` — so a `RATE>0` dose into a built-in absorption compartment
/// was integrated at roughly twice the true exposure.
///
/// Both subjects sit in **one** population and `omega ETA_CL ~ 0`, so they are evaluated at
/// identical parameters with `eta = 0`: the only difference between them is how the same
/// 100 mg is delivered. Subject `inf` gets it as one infusion over `[0, 3]`; subject
/// `train` gets it as 200 sub-doses spanning the same window, which is immune to the defect
/// because a *bolus* into an input-rate compartment never enters the infusion resolver at
/// all. Their `[derived]` integrals must therefore agree.
#[test]
fn derived_grid_integral_matches_a_subdose_train_for_infusion_into_absorption() {
    const MODEL: &str = "
[parameters]
  theta CL(2.0, 0.1, 50.0)
  theta V(20.0, 1.0, 300.0)
  theta KA(0.6, 0.01, 20.0)
  omega ETA_CL ~ 0 FIX
  sigma PROP   ~ 0.01

[individual_parameters]
  CL = CL * exp(ETA_CL)
  V  = V
  KA = KA

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = first_order(ka=KA) - CL/V * central

[error_model]
  DV ~ proportional(PROP)

[derived]
  AUC_C = integral(compartments[0], from=0, to=8)

[fit_options]
  method   = focei
  maxiter  = 0
  gradient = fd
";
    let model = parse_model_string(MODEL).expect("model must parse");

    let obs_times = vec![1.0, 4.0, 8.0];
    let obs = vec![2.0, 3.0, 1.5];
    // 40 sub-doses, not 300: this arm has to separate a ~2x error, and every extra dose
    // costs a break time on a dense `[derived]` grid. The bound below is set from the
    // measured discretisation error of *this* n, not inherited from the unit tests.
    let (amt, t_inf, n_sub) = (100.0_f64, 3.0_f64, 40usize);

    let infusion = DoseEvent::new(0.0, amt, 1, amt / t_inf, false, 0.0);
    assert!(infusion.is_infusion(), "fixture must carry a real infusion or it tests nothing");
    let train: Vec<DoseEvent> = (0..n_sub)
        .map(|k| {
            let tk = (k as f64 + 0.5) * t_inf / n_sub as f64;
            DoseEvent::new(tk, amt / n_sub as f64, 1, 0.0, false, 0.0)
        })
        .collect();

    let pop = Population {
        covariate_names: vec![],
        dv_column: "DV".to_string(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
        subjects: vec![
            common::subject(
                "inf",
                vec![infusion],
                obs_times.clone(),
                obs.clone(),
                vec![1; obs_times.len()],
            ),
            common::subject(
                "train",
                train,
                obs_times.clone(),
                obs.clone(),
                vec![1; obs_times.len()],
            ),
        ],
    };

    let mut opts = FitOptions::default();
    opts.verbose = false;
    let result =
        fit(&model, &pop, &model.default_params, &opts).expect("evaluation must not error");

    let auc = |id: &str| -> f64 {
        let sr = result
            .subjects
            .iter()
            .find(|s| s.id == id)
            .unwrap_or_else(|| panic!("subject '{id}' missing from the fit result"));
        let col = sr
            .extra_columns
            .iter()
            .find(|(n, _)| n == "AUC_C")
            .unwrap_or_else(|| panic!("extra column 'AUC_C' missing for '{id}'"));
        let v = col.1[0];
        assert!(v.is_finite(), "'{id}' AUC_C must be finite, got {v}");
        v
    };

    let (auc_inf, auc_train) = (auc("inf"), auc("train"));
    // Non-degeneracy: a zero (or drug-free) integral would agree for the wrong reason.
    assert!(
        auc_train > 1.0,
        "the sub-dose train's AUC is {auc_train} — no drug reached the compartment, so the \
         comparison would be vacuous"
    );
    let rel = (auc_inf - auc_train).abs() / auc_train;
    assert!(
        // Measured at n_sub = 40: 1.80e-4, which is the train's own midpoint-rule
        // discretisation, not ferx error. 1e-3 is ~5x that, and the defect this separates
        // is ~100% — three orders of margin either side.
        rel < 1e-3,
        "[derived] grid integral under an infusion into the absorption compartment is \
         {auc_inf}, but the equivalent sub-dose train gives {auc_train} (rel {rel:.2e}) — \
         the grid is reconstructing the wrong exposure"
    );
}

#[test]
fn derived_grid_integral_over_compartments_is_nan_for_a_rerouted_subject() {
    const MODEL: &str = "
[parameters]
  theta CL(5.0, 0.1, 50.0)
  theta V1(30.0, 3.0, 300.0)
  theta Q(2.0, 0.1, 20.0)
  theta V2(50.0, 5.0, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP   ~ 0.01

[individual_parameters]
  CL = CL * exp(ETA_CL)
  V1 = V1
  Q  = Q
  V2 = V2

[structural_model]
  pk two_cpt_iv(cl=CL, v1=V1, q=Q, v2=V2)

[error_model]
  DV ~ proportional(PROP)

[derived]
  C_P   = compartments[1]
  AUC_P = integral(compartments[1], from=0, to=24)

[fit_options]
  method   = focei
  maxiter  = 2
  gradient = fd
";
    let model = parse_model_string(MODEL).expect("model must parse");
    // Bolus into CMT=2 — the peripheral. Superposition cannot place it, so the
    // subject reroutes to the event-driven walk and has no compartment states.
    let mut pop = one_dose_population();
    pop.subjects[0].doses = vec![DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0)];

    let mut opts = FitOptions::default();
    opts.verbose = false;
    let result = fit(&model, &pop, &model.default_params, &opts).expect("short fit must not error");

    for sr in &result.subjects {
        for name in &["C_P", "AUC_P"] {
            let col = sr
                .extra_columns
                .iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| panic!("extra column '{name}' missing"));
            assert!(
                col.1.iter().all(|v| v.is_nan()),
                "'{name}' must be NaN for a subject dosing a non-default compartment \
                 (superposition cannot reconstruct its states), got {:?}",
                col.1
            );
        }
    }
}

// ── Dense model grid (#3423) ─────────────────────────────────────────────────
//
// Every oracle here is computed outside ferx: `OralWalk` propagates a 1-cpt oral model in
// closed form between records, each interval under the record that ends it (NONMEM's
// end-of-interval convention), and integrates it by composite Simpson.

mod dense {
    use super::*;
    use ferx_core::io::datareader::read_nonmem_csv;
    use ferx_core::types::{FitResult, SubjectResult};

    /// The sparse q12h design of the #3423 plan's M1 probe: 100 mg at 0–48 h, two samples per
    /// interval. DVs from the probe's simulation (`~/ferx-probes/3423/sparse.csv`).
    pub(super) const OBS_TIMES: [f64; 11] =
        [1.5, 11.5, 14.0, 23.5, 25.0, 30.0, 37.0, 47.5, 49.0, 55.0, 59.5];
    pub(super) const DVS: [[f64; 11]; 6] = [
        [
            2.45282, 1.05968, 3.72919, 1.35173, 3.04368, 2.94691, 3.63339, 1.69377, 3.28944,
            2.64036, 1.59929,
        ],
        [
            4.36647, 2.50458, 5.74426, 4.17448, 6.41116, 6.46105, 6.61025, 4.72843, 7.91468,
            6.63151, 4.84615,
        ],
        [
            3.6268, 2.336, 6.2331, 3.30295, 5.94512, 5.81334, 5.6061, 3.84177, 6.12716, 6.71708,
            4.05705,
        ],
        [
            2.567, 1.60106, 4.17702, 1.99233, 3.57712, 3.37641, 4.72819, 2.30194, 3.68326, 2.83669,
            1.99453,
        ],
        [
            3.16032, 1.4433, 5.22638, 1.60995, 3.81855, 3.15274, 4.82392, 1.49242, 4.44397,
            2.76876, 1.75596,
        ],
        [
            4.28271, 2.08594, 5.54056, 2.31253, 6.06179, 3.28845, 5.98454, 2.73222, 5.36031,
            4.30718, 2.56279,
        ],
    ];

    /// The probe's 1-cpt oral model with `[derived]` lines `derived` (empty: no block) and an
    /// `[individual_parameters]` `CL` line `cl`.
    pub(super) fn oral_model(cl: &str, kappa: bool, derived: &str) -> String {
        let derived =
            if derived.is_empty() { String::new() } else { format!("[derived]\n{derived}\n") };
        let kappa_line = if kappa { "  kappa KAPPA_CL ~ 0.04\n" } else { "" };
        let iov_line = if kappa { "  iov_column = OCC\n" } else { "" };
        format!(
            "[parameters]
  theta TVCL(2.0, 0.01, 100.0)
  theta TVV(20.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.09
{kappa_line}  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = {cl}
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

{derived}
[output]
  CL V KA

[fit_options]
  method = foce
  maxiter = 0
{iov_line}  covariance = false
"
        )
    }

    /// The sparse design as CSV, with an extra column `extra(id, t)` when given.
    pub(super) fn sparse_csv(extra: Option<(&str, &dyn Fn(usize, f64) -> f64)>) -> String {
        let head = extra.map_or(String::new(), |(n, _)| format!(",{n}"));
        let mut s = format!("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV{head}\n");
        for (i, dvs) in DVS.iter().enumerate() {
            let id = i + 1;
            let col = |t: f64| extra.map_or(String::new(), |(_, f)| format!(",{}", f(id, t)));
            let mut rows: Vec<(f64, String)> = (0..5)
                .map(|k| {
                    let t = 12.0 * k as f64;
                    (t, format!("{id},{t},.,1,100,1,0,1{}", col(t)))
                })
                .collect();
            rows.extend(
                OBS_TIMES
                    .iter()
                    .zip(dvs)
                    .map(|(&t, dv)| (t, format!("{id},{t},{dv},0,.,1,0,0{}", col(t)))),
            );
            rows.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, r) in rows {
                s.push_str(&r);
                s.push('\n');
            }
        }
        s
    }

    /// The sparse design with its samples alternating between CMT 1 and CMT 2 (#3443): the
    /// sample at `OBS_TIMES[k]` is on CMT `1 + k % 2`.
    pub(super) fn two_cmt_csv() -> String {
        let mut out = String::new();
        for line in sparse_csv(None).lines() {
            let mut f: Vec<&str> = line.split(',').collect();
            let cmt;
            if f[3] == "0" {
                let t: f64 = f[1].parse().unwrap();
                cmt = (1 + OBS_TIMES.iter().position(|&o| o == t).unwrap() % 2).to_string();
                f[5] = &cmt;
            }
            out.push_str(&f.join(","));
            out.push('\n');
        }
        out
    }

    /// A parent + metabolite ODE (doses into the parent, `y[CMT=1]` parent, `y[CMT=2]`
    /// metabolite) with `[derived]` lines `derived`.
    pub(super) fn metabolite_model(derived: &str) -> String {
        format!(
            "[parameters]
  theta TVCL(2.0, 0.01, 100.0)
  theta TVV(20.0, 0.1, 500.0)
  theta TVCLM(1.0, 0.01, 100.0)
  theta TVVM(10.0, 0.1, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  CLM = TVCLM
  VM = TVVM

[structural_model]
  ode(states=[parent, metab])

[odes]
  d/dt(parent) = -CL / V * parent
  d/dt(metab)  = CL / V * parent - CLM / VM * metab

[scaling]
  y[CMT=1] = parent / V
  y[CMT=2] = metab / VM

[error_model]
  DV ~ proportional(PROP_ERR)

[derived]
{derived}

[fit_options]
  method = foce
  maxiter = 0
  covariance = false
"
        )
    }

    /// Fit `model` (maxiter = 0) on `csv`, written to a file named for the calling test.
    pub(super) fn fit_on(tag: &str, model: &str, csv: &str, iov: Option<&str>) -> FitResult {
        let path = std::env::temp_dir().join(format!("ferx_3423_{tag}_{}.csv", std::process::id()));
        std::fs::write(&path, csv).unwrap();
        let pop = read_nonmem_csv(&path, None, iov).expect("fixture data reads");
        std::fs::remove_file(&path).ok();
        let parsed = parse_full_model(model).expect("fixture model parses");
        fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options)
            .expect("maxiter = 0 fit runs")
    }

    pub(super) fn col<'a>(sr: &'a SubjectResult, name: &str) -> &'a [f64] {
        &sr.extra_columns.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no {name}")).1
    }

    /// One record of the oracle walk: time, dose amount (0 for an observation), and the
    /// `(CL, V, KA)` its `$PK` gives.
    #[derive(Clone, Copy)]
    pub(super) struct Rec {
        pub t: f64,
        pub amt: f64,
        pub p: (f64, f64, f64),
    }

    /// Closed-form 1-cpt oral, each interval `(r_{i-1}, r_i]` under record `r_i`'s parameters,
    /// past the last record under the last's. `recs` sorted by time, doses ahead of
    /// observations at one time.
    pub(super) struct OralWalk(pub Vec<Rec>);

    fn step(ad: f64, ac: f64, dt: f64, (cl, v, ka): (f64, f64, f64)) -> (f64, f64) {
        let k = cl / v;
        let (ek, eka) = ((-k * dt).exp(), (-ka * dt).exp());
        (ad * eka, ac * ek + ad * ka / (ka - k) * (ek - eka))
    }

    impl OralWalk {
        /// Concentration at `t`; at a record time, after its dose (`before`: ahead of it).
        pub(super) fn conc(&self, t: f64, before: bool) -> f64 {
            let (mut ad, mut ac, mut cur) = (0.0, 0.0, self.0[0].t);
            if t < cur {
                return 0.0;
            }
            for r in &self.0 {
                if r.t > t || (before && r.t == t && r.amt > 0.0) {
                    let (_, c) = step(ad, ac, t - cur, r.p);
                    return c / r.p.1;
                }
                (ad, ac) = step(ad, ac, r.t - cur, r.p);
                ad += r.amt;
                cur = r.t;
            }
            let p = self.0.last().unwrap().p;
            step(ad, ac, t - cur, p).1 / p.1
        }

        /// `∫_a^b conc` by composite Simpson on `n` (even) panels.
        pub(super) fn auc(&self, a: f64, b: f64, n: usize) -> f64 {
            let h = (b - a) / n as f64;
            let mut s = self.conc(a, false) + self.conc(b, true);
            for i in 1..n {
                s += self.conc(a + i as f64 * h, false) * if i % 2 == 1 { 4.0 } else { 2.0 };
            }
            s * h / 3.0
        }
    }

    /// The oracle walk of sparse subject `si` with `p(t)` the record's parameters at `t`.
    pub(super) fn sparse_walk(p: &dyn Fn(f64) -> (f64, f64, f64)) -> OralWalk {
        let mut recs: Vec<Rec> =
            (0..5).map(|k| 12.0 * k as f64).map(|t| Rec { t, amt: 100.0, p: p(t) }).collect();
        recs.extend(OBS_TIMES.iter().map(|&t| Rec { t, amt: 0.0, p: p(t) }));
        recs.sort_by(|a, b| a.t.total_cmp(&b.t).then(b.amt.total_cmp(&a.amt)));
        OralWalk(recs)
    }

    /// Worst relative gap of a periodic `window=12` AUC column against the oracle, over every
    /// observation row of every subject.
    pub(super) fn worst_window_auc_gap(
        res: &FitResult, column: &str, walk_of: &dyn Fn(usize, &SubjectResult) -> OralWalk,
    ) -> f64 {
        let mut worst = 0.0_f64;
        for (si, sr) in res.subjects.iter().enumerate() {
            let walk = walk_of(si, sr);
            for (&t, &got) in OBS_TIMES.iter().zip(col(sr, column)) {
                assert!(got.is_finite(), "{column} at {t}: {got}");
                let a = (t / 12.0).floor() * 12.0;
                let want = walk.auc(a, a + 12.0, 24_000);
                let gap = ((got - want) / want).abs();
                assert!(gap.is_finite(), "{column} at {t}: {got} vs {want}");
                worst = worst.max(gap);
            }
        }
        worst
    }

    /// The per-subject `(CL, V, KA)` of a model without time-varying parameters.
    pub(super) fn static_params(sr: &SubjectResult) -> (f64, f64, f64) {
        (col(sr, "CL")[0], col(sr, "V")[0], col(sr, "KA")[0])
    }
}

/// T4 + T6 (#3423): `integral(IPRED)` on the default grid is the model's AUC, not the
/// nearest observation's (16.6 % off on this design before); `obs = true` is the trapezoid of
/// the sdtab IPRED at the observations, bit for bit.
#[test]
fn dense_integral_is_the_model_auc_and_obs_true_is_the_observation_trapezoid() {
    let model = dense::oral_model(
        "TVCL * exp(ETA_CL)",
        false,
        "  AUC_AUTO = integral(IPRED, window=12)\n  AUC_OBS = integral(IPRED, window=12, obs = true)",
    );
    let res = dense::fit_on("t4", &model, &dense::sparse_csv(None), None);
    let worst = dense::worst_window_auc_gap(&res, "AUC_AUTO", &|_, sr| {
        let p = dense::static_params(sr);
        dense::sparse_walk(&|_| p)
    });
    eprintln!("T4 worst |rel| AUC_AUTO vs closed form: {worst:e}");
    // Measured 9.4e-6 (the 501-point trapezoid); nearest-observation IPRED was 0.166.
    assert!(worst < 3e-5, "AUC_AUTO worst |rel| {worst:e}");

    for sr in &res.subjects {
        for (&t, &got) in dense::OBS_TIMES.iter().zip(dense::col(sr, "AUC_OBS")) {
            let a = (t / 12.0).floor() * 12.0;
            let pts: Vec<(f64, f64)> = dense::OBS_TIMES
                .iter()
                .zip(&sr.ipred)
                .filter(|(&x, _)| x >= a && x <= a + 12.0)
                .map(|(&x, &y)| (x, y))
                .collect();
            let mut want = 0.0;
            for w in pts.windows(2) {
                want += (w[1].0 - w[0].0) * (w[0].1 + w[1].1) * 0.5;
            }
            assert_eq!(got.to_bits(), want.to_bits(), "AUC_OBS at {t}: {got} vs {want}");
        }
    }
}

/// T5 (#3423): `max`/`tmax(IPRED, step=)` read the model on a grid, not the sampled rows
/// (−5 % to −12 % on this design); `max(IPRED)` without a keyword stays the row maximum.
#[test]
fn dense_max_and_tmax_follow_the_model_and_the_row_form_is_unchanged() {
    let model = dense::oral_model(
        "TVCL * exp(ETA_CL)",
        false,
        "  CMAX = max(IPRED, step=0.01)\n  TMAX = tmax(IPRED, step=0.01)\n  CMAX_ROWS = max(IPRED)",
    );
    let res = dense::fit_on("t5", &model, &dense::sparse_csv(None), None);
    let (mut worst_c, mut worst_t) = (0.0_f64, 0.0_f64);
    for sr in &res.subjects {
        let p = dense::static_params(sr);
        let walk = dense::sparse_walk(&|_| p);
        let (cmax, tmax) = (0..=595_000)
            .map(|i| i as f64 * 1e-4)
            .map(|t| (walk.conc(t, false), t))
            .fold((f64::NEG_INFINITY, f64::NAN), |a, b| if b.0 > a.0 { b } else { a });
        let (got_c, got_t) = (dense::col(sr, "CMAX")[0], dense::col(sr, "TMAX")[0]);
        assert!(got_c.is_finite() && got_t.is_finite());
        let (gap_c, gap_t) = (((got_c - cmax) / cmax).abs(), (got_t - tmax).abs());
        assert!(gap_c.is_finite() && gap_t.is_finite(), "{got_c}@{got_t} vs {cmax}@{tmax}");
        worst_c = worst_c.max(gap_c);
        worst_t = worst_t.max(gap_t);
        assert!(sr.ipred.iter().all(|x| x.is_finite()));
        let rows = sr.ipred.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(dense::col(sr, "CMAX_ROWS")[0].to_bits(), rows.to_bits());
        assert!(rows < 0.97 * cmax, "the fixture must sample below the peak: {rows} vs {cmax}");
    }
    eprintln!("T5 worst |rel| CMAX {worst_c:e}, worst |Δ| TMAX {worst_t:e}");
    // Measured 1.1e-6 / 4.2e-3 h: a step of 0.01 h brackets the peak to half a step.
    assert!(worst_c < 4e-6, "CMAX worst |rel| {worst_c:e}");
    assert!(worst_t <= 0.0051, "TMAX worst |Δ| {worst_t:e}");
}

/// T7 (#3423): under a time-varying covariate and a `TIME`-reading `CL`, a grid readout runs
/// on the record that governs its interval. A grid point given its own row's parameters
/// (a data row at the grid time) is 0.74 % / 13 % off.
#[test]
fn dense_integral_reads_the_governing_record_under_tv_covariates_and_time() {
    let model = dense::oral_model(
        "TVCL * exp(ETA_CL) * (WT / 70) * (1 + 0.02 * TIME)",
        false,
        "  AUC = integral(IPRED, window=12)",
    );
    let wt = |_: usize, t: f64| if t < 24.0 { 70.0 } else { 100.0 };
    let res = dense::fit_on("t7", &model, &dense::sparse_csv(Some(("WT", &wt))), None);
    let worst = dense::worst_window_auc_gap(&res, "AUC", &|_, sr| {
        // `CL` at each observation row gives `CL_i = c·(WT/70)·(1 + 0.02·t)`: recover `c`.
        let c = dense::col(sr, "CL")[0] / (1.0 + 0.02 * dense::OBS_TIMES[0]);
        let (_, v, ka) = dense::static_params(sr);
        dense::sparse_walk(&|t| (c * wt(0, t) / 70.0 * (1.0 + 0.02 * t), v, ka))
    });
    eprintln!("T7 worst |rel| AUC vs governing-record closed form: {worst:e}");
    // Measured 1.2e-5, the grid's own trapezoid error.
    assert!(worst < 4e-5, "AUC worst |rel| {worst:e}");
}

/// T8 (#3423): under IOV each grid readout carries the κ of its governing record's occasion
/// (a dose in occasion 2 governs the gap after occasion 1's last sample), not the session's
/// first-observation κ.
#[test]
fn dense_integral_carries_each_occasions_kappa() {
    let model = dense::oral_model(
        "TVCL * exp(ETA_CL + KAPPA_CL)",
        true,
        "  AUC = integral(IPRED, window=12)",
    );
    let occ = |_: usize, t: f64| if t < 24.0 { 1.0 } else { 2.0 };
    let res = dense::fit_on("t8", &model, &dense::sparse_csv(Some(("OCC", &occ))), Some("OCC"));
    let kappa_moves = std::cell::Cell::new(false);
    let worst = dense::worst_window_auc_gap(&res, "AUC", &|_, sr| {
        let cl = dense::col(sr, "CL");
        let (cl1, cl2) = (cl[0], cl[cl.len() - 1]);
        kappa_moves.set(kappa_moves.get() || ((cl1 - cl2) / cl1).abs() > 1e-3);
        let (_, v, ka) = dense::static_params(sr);
        dense::sparse_walk(&|t| (if t < 24.0 { cl1 } else { cl2 }, v, ka))
    });
    assert!(kappa_moves.get(), "the fixture needs occasions with different κ̂");
    eprintln!("T8 worst |rel| AUC vs per-occasion closed form: {worst:e}");
    // Measured 9.4e-6.
    assert!(worst < 3e-5, "AUC worst |rel| {worst:e}");
}

/// T9 (#3423): dense `[derived]` columns change no fit number — sdtab IPRED, PRED, CWRES and
/// the OFV are bit-identical with and without them, on the static, TV/TIME and IOV fixtures,
/// and with closed-form `[initial_conditions]` static and under IOV (#3441), and with a Form C
/// output reading the depot amount and `TIME` (#3442). An `at()` column (A7) is among them.
#[test]
fn dense_columns_leave_every_fit_number_bit_identical() {
    let derived =
        "  AUC = integral(IPRED, window=12)\n  CMAX = max(IPRED, step=0.05, window=12)\n  \
                   AUCP = integral(PRED, from=0, to=60)\n  CTR = at(IPRED, tad=12)";
    let wt = |_: usize, t: f64| if t < 24.0 { 70.0 } else { 100.0 };
    let occ = |_: usize, t: f64| if t < 24.0 { 1.0 } else { 2.0 };
    type Extra<'a> = Option<(&'a str, &'a dyn Fn(usize, f64) -> f64)>;
    // The block each case adds ahead of `[error_model]`.
    let init = "[initial_conditions]\n  init(central) = 0.5 * V\n";
    let form_c = "[scaling]\n  y = central / V + 0.01 * depot + 0.5 * TIME / (TIME + 4)\n";
    let cases: [(&str, bool, Extra, Option<&str>, &str); 6] = [
        ("TVCL * exp(ETA_CL)", false, None, None, ""),
        ("TVCL * exp(ETA_CL) * (WT / 70) * (1 + 0.02 * TIME)", false, Some(("WT", &wt)), None, ""),
        ("TVCL * exp(ETA_CL + KAPPA_CL)", true, Some(("OCC", &occ)), Some("OCC"), ""),
        ("TVCL * exp(ETA_CL)", false, None, None, init),
        ("TVCL * exp(ETA_CL + KAPPA_CL)", true, Some(("OCC", &occ)), Some("OCC"), init),
        ("TVCL * exp(ETA_CL)", false, None, None, form_c),
    ];
    for (i, (cl, kappa, extra, iov, block)) in cases.into_iter().enumerate() {
        let csv = dense::sparse_csv(extra);
        let model = |d: &str| {
            let m = dense::oral_model(cl, kappa, d);
            m.replace("[error_model]", &format!("{block}\n[error_model]"))
        };
        assert_eq!(model("").contains("init(central)"), block == init, "case {i}");
        assert_eq!(model("").contains("[scaling]"), block == form_c, "case {i}");
        let with = dense::fit_on(&format!("t9w{i}"), &model(derived), &csv, iov);
        let without = dense::fit_on(&format!("t9o{i}"), &model(""), &csv, iov);
        assert_eq!(with.ofv.to_bits(), without.ofv.to_bits(), "case {i}: OFV");
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (a, b) in with.subjects.iter().zip(&without.subjects) {
            assert_eq!(bits(&a.ipred), bits(&b.ipred), "case {i}: IPRED");
            assert_eq!(bits(&a.pred), bits(&b.pred), "case {i}: PRED");
            assert_eq!(bits(&a.cwres), bits(&b.cwres), "case {i}: CWRES");
            for name in ["AUC", "CMAX", "AUCP", "CTR"] {
                assert!(dense::col(a, name).iter().all(|x| x.is_finite()), "case {i}: {name}");
            }
        }
        assert!(
            !with.warnings.iter().any(|w| w.contains("W_DERIVED_DENSE_UNSUPPORTED")),
            "case {i}: a supported model warns nothing: {:?}",
            with.warnings
        );
    }
}

/// T10 (#3423): an engine with no readouts gets NaN and one warning naming the column, the
/// engine and the subject count; never the IOV or covariate wording of the `CMT` siblings.
/// Closed-form transit has readouts (its walk): finite, and no warning. The refused case is a
/// subject observed on several compartments and a column naming none (#3443); the column
/// naming one beside it is served.
#[test]
fn dense_read_on_an_unsupported_engine_is_nan_with_one_warning() {
    let transit = "[parameters]
  theta TVCL(2.0, 0.01, 100.0)
  theta TVV(20.0, 0.1, 500.0)
  theta TVMTT(2.0, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  MTT = TVMTT
  NTR = 3

[structural_model]
  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)

[error_model]
  DV ~ proportional(PROP_ERR)

[derived]
  CMAX = max(IPRED, step=0.1)
  CMAX_ROWS = max(IPRED)

[fit_options]
  method = foce
  maxiter = 0
  covariance = false
";
    let res = dense::fit_on("t10", transit, &dense::sparse_csv(None), None);
    assert!(!res.warnings.iter().any(|w| w.contains("W_DERIVED_DENSE_UNSUPPORTED")));
    for sr in &res.subjects {
        assert!(dense::col(sr, "CMAX").iter().all(|x| x.is_finite()));
    }
    let model = dense::metabolite_model(
        "  CMAX = max(IPRED, step=0.1)\n  CMAX2 = max(IPRED, step=0.1, cmt=2)\n  \
         CMAX_ROWS = max(IPRED)",
    );
    let res = dense::fit_on("t10m", &model, &dense::two_cmt_csv(), None);
    let w: Vec<&String> =
        res.warnings.iter().filter(|w| w.contains("W_DERIVED_DENSE_UNSUPPORTED")).collect();
    assert_eq!(w.len(), 1, "{:?}", res.warnings);
    for needle in
        ["`CMAX` (max)", "6 subjects", "several observed compartments", "`cmt = N`", "NaN"]
    {
        assert!(w[0].contains(needle), "missing {needle:?}: {}", w[0]);
    }
    for absent in ["CMAX2", "CMAX_ROWS", "initial amounts", "FREM", "IOV", "kappa", "covariate"] {
        assert!(!w[0].contains(absent), "must not say {absent:?}: {}", w[0]);
    }
    for sr in &res.subjects {
        assert!(dense::col(sr, "CMAX").iter().all(|x| x.is_nan()));
        assert!(dense::col(sr, "CMAX2").iter().all(|x| x.is_finite()));
        assert!(dense::col(sr, "CMAX_ROWS").iter().all(|x| x.is_finite()));
    }
}

/// 3e (#3443): `cmt = N` restricts an aggregate's observation rows to CMT N, with or without
/// `step=`: `max(IPRED, cmt=2)` is the largest metabolite `IPRED`, not the parent's, and an
/// `obs = true` integral with `cmt=2` runs over the metabolite samples only. The dense metabolite
/// peak sits at or above the sampled one.
#[test]
fn derived_cmt_restricts_rows_to_that_compartment() {
    let model = dense::metabolite_model(
        "  ROWS = max(IPRED)\n  ROWS1 = max(IPRED, cmt=1)\n  ROWS2 = max(IPRED, cmt=2)\n  \
         DENSE2 = max(IPRED, step=0.05, cmt=2)\n  AUC2 = integral(IPRED, from=0, to=60, obs=true, cmt=2)",
    );
    let res = dense::fit_on("t3e", &model, &dense::two_cmt_csv(), None);
    for sr in &res.subjects {
        assert!(sr.ipred.iter().all(|x| x.is_finite()));
        // Sample `j` is on CMT `1 + j % 2` (`two_cmt_csv`).
        let on = |c: usize| -> Vec<(f64, f64)> {
            (0..sr.ipred.len())
                .filter(|j| 1 + j % 2 == c)
                .map(|j| (dense::OBS_TIMES[j], sr.ipred[j]))
                .collect()
        };
        let max_of = |pts: &[(f64, f64)]| {
            assert!(pts.iter().all(|p| p.1.is_finite()));
            pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max) // nan-ok: every value asserted finite above
        };
        let (m1, m2) = (max_of(&on(1)), max_of(&on(2)));
        assert!((m1 - m2).abs() > 1e-3 * m1, "fixture inert: CMT 1 {m1} vs CMT 2 {m2}");
        assert_eq!(dense::col(sr, "ROWS1")[0].to_bits(), m1.to_bits());
        assert_eq!(dense::col(sr, "ROWS2")[0].to_bits(), m2.to_bits());
        assert_eq!(dense::col(sr, "ROWS")[0].to_bits(), m1.max(m2).to_bits());
        let dense2 = dense::col(sr, "DENSE2")[0];
        assert!(dense2.is_finite() && dense2 >= m2, "{dense2} vs rows {m2}");
        let mut pts = on(2);
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let auc: f64 = pts.windows(2).map(|w| (w[1].0 - w[0].0) * (w[0].1 + w[1].1) / 2.0).sum();
        // The same trapezoid over the same points: bit-equal.
        assert_eq!(dense::col(sr, "AUC2")[0].to_bits(), auc.to_bits());
    }
}

/// #3457: a grid point of a `cmt = N` column reads `CMT` as `N`, on the dense aggregate and on
/// the grid integral alike, for `N` = 1 and 2 (two values, so a constant cannot pass). A
/// `CMT == N` filter keeps every grid point (bit-identical to no filter; before the fix it
/// dropped them all, giving NaN), and a value reading `CMT` scales the column by `N` exactly
/// (scaling by 1 or 2 is exact in binary). A grid column with no `cmt=` keeps `CMT` NaN, so its
/// `CMT == 1` filter drops every point.
#[test]
fn dense_grid_point_reads_cmt_from_the_columns_cmt_n() {
    let derived: String = [1, 2]
        .iter()
        .map(|n| {
            format!(
                "  MAX{n} = max(IPRED, step=0.1, cmt={n})\n  \
                 MAX{n}F = max(IPRED, CMT == {n}, step=0.1, cmt={n})\n  \
                 MAX{n}V = max(IPRED * CMT, step=0.1, cmt={n})\n  \
                 AUC{n} = integral(IPRED, from=0, to=24, cmt={n})\n  \
                 AUC{n}F = integral(IPRED, CMT == {n}, from=0, to=24, cmt={n})\n  \
                 AUC{n}V = integral(IPRED * CMT, from=0, to=24, cmt={n})\n"
            )
        })
        .collect();
    let model = dense::metabolite_model(&derived);
    let res = dense::fit_on("t3457", &model, &dense::two_cmt_csv(), None);
    assert!(
        !res.warnings.iter().any(|w| {
            w.contains("W_DERIVED_DENSE_UNSUPPORTED") || w.contains("W_DERIVED_GRID_CMT_NAN")
        }),
        "{:?}",
        res.warnings
    );
    for sr in &res.subjects {
        for n in [1u32, 2] {
            for kind in ["MAX", "AUC"] {
                let (base, filtered, valued) =
                    (format!("{kind}{n}"), format!("{kind}{n}F"), format!("{kind}{n}V"));
                let b = dense::col(sr, &base)[0];
                assert!(b.is_finite() && b > 0.0, "{base} = {b}");
                assert_eq!(dense::col(sr, &filtered)[0].to_bits(), b.to_bits(), "{filtered}");
                let scaled = f64::from(n) * b;
                assert_eq!(dense::col(sr, &valued)[0].to_bits(), scaled.to_bits(), "{valued}");
            }
        }
    }
    // No `cmt=` (single-compartment subjects, so the grid is supported): `CMT` stays NaN.
    let model = dense::oral_model(
        "TVCL * exp(ETA_CL)",
        false,
        "  MAX = max(IPRED, step=0.1)\n  MAXF = max(IPRED, CMT == 1, step=0.1)\n  \
         AUC = integral(IPRED, from=0, to=24)\n  AUCF = integral(IPRED, CMT == 1, from=0, to=24)",
    );
    let res = dense::fit_on("t3457n", &model, &dense::sparse_csv(None), None);
    // ...and the fit says so, once per column that reads it (PR #3461 review row 4).
    let warned: Vec<&String> =
        res.warnings.iter().filter(|w| w.contains("W_DERIVED_GRID_CMT_NAN")).collect();
    assert_eq!(warned.len(), 2, "{:?}", res.warnings);
    assert!(warned[0].contains("`MAXF`") && warned[1].contains("`AUCF`"), "{warned:?}");
    for sr in &res.subjects {
        assert!(dense::col(sr, "MAX")[0].is_finite());
        assert!(dense::col(sr, "AUC")[0].is_finite());
        assert!(dense::col(sr, "MAXF").iter().all(|x| x.is_nan()));
        assert!(dense::col(sr, "AUCF").iter().all(|x| x.is_nan()));
    }
}

/// #3461 review: a grid point of a `cmt = N` column carries an earlier `[derived]` column
/// forward from the last row on CMT `N` only. `ISM` is 1 on the metabolite rows and 0 on the
/// parent rows, which alternate (`two_cmt_csv`), so before the fix a grid point after a parent
/// sample (or before the first metabolite one) saw `ISM == 0` and the filter dropped it. Now the
/// filtered aggregate and integral equal the unfiltered ones bit for bit.
#[test]
fn dense_grid_locf_reads_only_rows_on_the_columns_cmt() {
    let model = dense::metabolite_model(
        "  ISM = if (CMT == 2) 1 else 0\n  \
         MAX2 = max(IPRED, step=0.1, cmt=2)\n  \
         MAX2F = max(IPRED, ISM == 1, step=0.1, cmt=2)\n  \
         AUC2 = integral(IPRED, from=0, to=24, cmt=2)\n  \
         AUC2F = integral(IPRED, ISM == 1, from=0, to=24, cmt=2)",
    );
    let res = dense::fit_on("t3461", &model, &dense::two_cmt_csv(), None);
    for sr in &res.subjects {
        // The fixture straddles: `ISM` takes both values across the rows.
        let ism = dense::col(sr, "ISM");
        assert!(ism.contains(&0.0) && ism.contains(&1.0), "{ism:?}");
        for (base, filtered) in [("MAX2", "MAX2F"), ("AUC2", "AUC2F")] {
            let b = dense::col(sr, base)[0];
            assert!(b.is_finite() && b > 0.0, "{base} = {b}");
            assert_eq!(dense::col(sr, filtered)[0].to_bits(), b.to_bits(), "{filtered}");
        }
    }
}

/// T12 (#3423): a window is `[from, to)` plus the left limit at `to`. On IV boluses the peak
/// of a window is its own dose's C0 (a closed right edge read after the next dose would take
/// that dose's), and the trough is the level just before the next dose (dropping the left limit
/// misses it by one grid step's decay).
#[test]
fn dense_window_edges_take_the_trough_before_and_the_peak_after_an_iv_bolus() {
    let model = "[parameters]
  theta TVCL(5.0, 0.01, 100.0)
  theta TVV(50.0, 0.1, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP_ERR)

[derived]
  CMAX = max(IPRED, window=12, step=0.1)
  CMIN = min(IPRED, window=12, step=0.1)

[output]
  CL V

[fit_options]
  method = foce
  maxiter = 0
  covariance = false
";
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n");
    for k in 0..6 {
        let t0 = 12.0 * k as f64;
        csv.push_str(&format!("1,{t0},.,1,100,1,0,1\n"));
        for (dt, dv) in [(1.0, 1.5), (6.0, 1.0), (11.0, 0.6)] {
            csv.push_str(&format!("1,{},{dv},0,.,1,0,0\n", t0 + dt));
        }
    }
    let res = dense::fit_on("t12", model, &csv, None);
    let sr = &res.subjects[0];
    let k = dense::col(sr, "CL")[0] / dense::col(sr, "V")[0];
    let v = dense::col(sr, "V")[0];
    let (cmax, cmin) = (dense::col(sr, "CMAX"), dense::col(sr, "CMIN"));
    for w in 0..6 {
        // Peak: this window's dose on the train of the earlier ones. Trough: one interval on.
        let peak: f64 = (0..=w).map(|j| 100.0 / v * (-k * 12.0 * (w - j) as f64).exp()).sum();
        let trough = peak * (-k * 12.0).exp();
        for row in 3 * w..3 * w + 3 {
            assert!(
                (cmax[row] - peak).abs() / peak < 1e-12,
                "window {w}: CMAX {} vs {peak}",
                cmax[row]
            );
            assert!(
                (cmin[row] - trough).abs() / trough < 1e-12,
                "window {w}: CMIN {} vs {trough}",
                cmin[row]
            );
        }
    }
}

/// T13 (#3426 r1 B1): across an `EVID=4` reset, session 1's window `[0, 10]` ends at the reset.
/// Its right edge is the level just before the reset (read after it, the integral took the next
/// dose's C0: +0.59 %), and the stretch from its last record (t = 8) to the reset runs under
/// that record's `WT = 70`, not the next session's `WT = 100`. Subject 2's reset at 1.85 pins
/// the grid's last point to the reset exactly. Per engine: closed-form walk and ODE walk
/// (amount state, so `IPRED` is the amount).
#[test]
fn dense_window_ending_at_a_reset_stays_in_its_session() {
    let model = |structural: &str, odes: &str, tol: &str| {
        format!(
            "[parameters]
  theta TVCL(1.2, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL) * (WT / 70)
  V = TVV

[structural_model]
  {structural}
{odes}
[error_model]
  DV ~ proportional(PROP_ERR)

[derived]
  AUC1 = integral(IPRED, from=0, to=10, step=0.1)
  CMIN1 = min(IPRED, from=0, to=10, step=0.1)
  WTMAX1 = max(WT, from=0, to=10, step=1)

[output]
  CL V

[fit_options]
  method = foce
  maxiter = 0
  covariance = false
{tol}"
        )
    };
    let analytic = model("pk one_cpt_iv(cl=CL, v=V)", "", "");
    let ode = model(
        "ode(obs_cmt=central, states=[central])",
        "\n[odes]\n  d/dt(central) = -CL/V * central\n",
        "  ode_reltol = 1e-11\n  ode_abstol = 1e-13\n",
    );
    // Subject 2 resets at 1.85, where the unpinned last grid point `19 · (1.85 / 19)` is
    // 1.8500000000000003: one ULP past the reset, in the next session.
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,WT\n");
    for (id, t, dv, evid, amt, mdv, wt) in [
        (1, "0", ".", 1, "100", 1, 70),
        (1, "1", "9.0", 0, ".", 0, 70),
        (1, "4", "6.0", 0, ".", 0, 70),
        (1, "8", "3.5", 0, ".", 0, 70),
        (1, "10", ".", 4, "100", 1, 100),
        (1, "11", "8.0", 0, ".", 0, 100),
        (1, "14", "4.0", 0, ".", 0, 100),
        (1, "18", "1.5", 0, ".", 0, 100),
        (2, "0", ".", 1, "100", 1, 70),
        (2, "0.5", "9.0", 0, ".", 0, 70),
        (2, "1", "8.0", 0, ".", 0, 70),
        (2, "1.5", "7.5", 0, ".", 0, 70),
        (2, "1.85", ".", 4, "100", 1, 100),
        (2, "2.5", "8.0", 0, ".", 0, 100),
        (2, "3", "7.0", 0, ".", 0, 100),
    ] {
        csv.push_str(&format!("{id},{t},{dv},{evid},{amt},1,0,{mdv},{wt}\n"));
    }
    for (tag, src, conc_scale) in [("t13a", &analytic, true), ("t13o", &ode, false)] {
        let res = dense::fit_on(tag, src, &csv, None);
        for (sr, z) in res.subjects.iter().zip([10.0_f64, 1.85]) {
            let (cl1, v) = (dense::col(sr, "CL")[0], dense::col(sr, "V")[0]);
            assert!(dense::col(sr, "CL")[3] > 1.4 * cl1, "{tag}: the sessions must differ in CL");
            let c0 = if conc_scale { 100.0 / v } else { 100.0 };
            let conc = |t: f64| c0 * (-cl1 / v * t).exp();
            // The column's own trapezoid over `[0, z]` (step 0.1), the last point the session-1
            // level at the reset.
            let n = (z / 0.1).ceil() as usize;
            let dt = z / n as f64;
            let x = |k: usize| if k == n { z } else { k as f64 * dt };
            let auc: f64 =
                (0..n).map(|k| 0.5 * (x(k + 1) - x(k)) * (conc(x(k)) + conc(x(k + 1)))).sum();
            let trough = conc(z);
            for row in 0..3 {
                let a = dense::col(sr, "AUC1")[row];
                let m = dense::col(sr, "CMIN1")[row];
                let w = dense::col(sr, "WTMAX1")[row];
                let (ga, gm) = (((a - auc) / auc).abs(), ((m - trough) / trough).abs());
                assert!(ga.is_finite() && gm.is_finite(), "{tag}: {a} vs {auc}, {m} vs {trough}");
                eprintln!("T13 {tag} row {row}: |rel| AUC1 {ga:e}, CMIN1 {gm:e}");
                assert!(ga < 1e-9, "{tag} AUC1 {a} vs {auc}");
                assert!(gm < 1e-9, "{tag} CMIN1 {m} vs {trough}");
                assert_eq!(w, 70.0, "{tag}: WT before the reset is session 1's");
            }
        }
    }
}

/// The IV-bolus model of T12 with `[derived]` lines `derived` and the extra
/// `[individual_parameters]` / `pk` arguments `extra` (#3423 `at()`).
fn at_iv_model(derived: &str, lag: Option<f64>) -> String {
    let (lag_param, lag_arg) = match lag {
        Some(l) => (format!("\n  ALAG = {l}"), ", lagtime=ALAG"),
        None => (String::new(), ""),
    };
    format!(
        "[parameters]
  theta TVCL(5.0, 0.01, 100.0)
  theta TVV(50.0, 0.1, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV{lag_param}

[structural_model]
  pk one_cpt_iv(cl=CL, v=V{lag_arg})

[error_model]
  DV ~ proportional(PROP_ERR)

[derived]
{derived}

[output]
  CL V

[fit_options]
  method = foce
  maxiter = 0
  covariance = false
"
    )
}

/// Concentration of an IV bolus train (`amt / v` each, arrivals `arrivals`) at `t`, elimination
/// rate `k`; at an arrival, ahead of it when `before` (the left limit).
fn bolus_train(arrivals: &[f64], c0: f64, k: f64, t: f64, before: bool) -> f64 {
    arrivals
        .iter()
        .filter(|&&a| a < t || (a == t && !before))
        .map(|&a| c0 * (-k * (t - a)).exp())
        .sum()
}

/// A1 + A2c + A3 (#3423): `at()` reads the left limit. On T12's IV boluses q12h, `at(IPRED,
/// tad = 12)` is the trough before the next dose (read after it, the next peak), `time = 24` the
/// trough before the dose at 24, `tad = 18` crosses the next dose, and `tad = 11.9999` is not
/// snapped onto the dose at 12. `at(IPRED, time = 13)` at a sample with no dose is that row's
/// `IPRED`. Subject 2 has one `SS=1, II=12` dose and no `ADDL`: its prediction decays, while its
/// sdtab `TAD` keeps wrapping into the period, and `at(…, tad =)` inherits that wrap.
#[test]
fn at_reads_the_left_limit_after_the_referent_dose() {
    let model = at_iv_model(
        "  CTR = at(IPRED, tad = 12)\n  C30 = at(IPRED, time = 30)\n  C24 = at(IPRED, time = 24)\n  \
         C18 = at(IPRED, tad = 18)\n  CNEAR = at(IPRED, tad = 11.9999)\n  C13 = at(IPRED, time = 13)",
        None,
    );
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,SS,II\n");
    for k in 0..6 {
        let t0 = 12.0 * k as f64;
        csv.push_str(&format!("1,{t0},.,1,100,1,0,1,0,0\n"));
        for (dt, dv) in [(1.0, 1.5), (6.0, 1.0), (11.0, 0.6)] {
            csv.push_str(&format!("1,{},{dv},0,.,1,0,0,0,0\n", t0 + dt));
        }
    }
    csv.push_str("2,0,.,1,100,1,0,1,1,12\n2,30,0.5,0,.,1,0,0,0,0\n2,40,0.3,0,.,1,0,0,0,0\n");
    let res = dense::fit_on("at_a1", &model, &csv, None);
    assert!(
        !res.warnings.iter().any(|w| w.contains("W_DERIVED_DENSE_UNSUPPORTED")),
        "a supported model warns nothing: {:?}",
        res.warnings
    );
    let mut worst = 0.0_f64;
    let mut check = |what: String, got: f64, want: f64| {
        let gap = ((got - want) / want).abs();
        assert!(gap.is_finite(), "{what}: {got} vs {want}");
        worst = worst.max(gap);
        assert!(gap < 1e-12, "{what}: {got} vs {want} (|rel| {gap:e})");
    };

    let sr = &res.subjects[0];
    let v = dense::col(sr, "V")[0];
    let k = dense::col(sr, "CL")[0] / v;
    let doses: Vec<f64> = (0..6).map(|j| 12.0 * j as f64).collect();
    let conc = |t: f64, before: bool| bolus_train(&doses, 100.0 / v, k, t, before);
    // The fixture must tell the sides apart: a dose at 24 and at each referent + 12.
    assert!(conc(24.0, false) > 1.5 * conc(24.0, true));
    let obs: Vec<f64> =
        (0..6).flat_map(|j| [1.0, 6.0, 11.0].map(|dt| 12.0 * j as f64 + dt)).collect();
    for (row, &t) in obs.iter().enumerate() {
        let referent = (t / 12.0).floor() * 12.0;
        check(format!("CTR row {row}"), dense::col(sr, "CTR")[row], conc(referent + 12.0, true));
        check(format!("C18 row {row}"), dense::col(sr, "C18")[row], conc(referent + 18.0, true));
        check(
            format!("CNEAR row {row}"),
            dense::col(sr, "CNEAR")[row],
            conc(referent + 11.9999, true),
        );
        check(format!("C30 row {row}"), dense::col(sr, "C30")[row], conc(30.0, true));
        check(format!("C24 row {row}"), dense::col(sr, "C24")[row], conc(24.0, true));
    }
    // A3: no dose at 13, so the left limit is what the sample there reads.
    let c13 = dense::col(sr, "C13");
    assert_eq!(obs[3], 13.0);
    eprintln!("A3 C13 {} vs sdtab IPRED {}", c13[0], sr.ipred[3]);
    assert!(c13.iter().all(|c| c.to_bits() == sr.ipred[3].to_bits()), "{c13:?} vs {}", sr.ipred[3]);

    // Subject 2: steady state at 0, then no further dose.
    let sr = &res.subjects[1];
    let v = dense::col(sr, "V")[0];
    let k = dense::col(sr, "CL")[0] / v;
    let css0 = 100.0 / v / (1.0 - (-k * 12.0).exp());
    let ss = |t: f64| css0 * (-k * t).exp();
    // ferx's prediction decays after a lone SS dose (asserted before the `at` columns).
    check("SS IPRED at 30".into(), sr.ipred[0], ss(30.0));
    check("SS IPRED at 40".into(), sr.ipred[1], ss(40.0));
    // TAD wraps: 30 → 6 (referent 24), 40 → 4 (referent 36).
    assert_eq!(sr.per_obs_tad, vec![6.0, 4.0]);
    check("SS CTR at 30".into(), dense::col(sr, "CTR")[0], ss(36.0));
    check("SS CTR at 40".into(), dense::col(sr, "CTR")[1], ss(48.0));
    check("SS C24".into(), dense::col(sr, "C24")[0], ss(24.0));
    eprintln!("A1 worst |rel| vs closed form: {worst:e}");
}

/// A2 + A2b (#3423): a target `referent + X` that should land on the next dose's arrival misses
/// it by one ULP, and a left-limit readout one ULP past an IV bolus reads that bolus's peak. The
/// target snaps onto the arrival. A2: a lag of 0.37 h, q12h (`(24 + 0.37) + 12 > 36 + 0.37`).
/// A2b: no lag, `ADDL` doses `k · 7.3` (the expansion `0 + k as f64 * ii`), where the referent
/// `18 · 7.3` plus 7.3 lands past `19 · 7.3`. Rows whose target lands exactly are unaffected.
#[test]
fn at_tad_snaps_onto_the_next_arrival_under_a_lag_and_addl() {
    // A2: the straddle itself, as the row's `t − TAD` computes it.
    let lag = 0.37;
    let straddles = |t: f64, arrival: f64, ii: f64, next: f64| (t - (t - arrival)) + ii > next;
    assert!(straddles(30.0, 24.0 + lag, 12.0, 36.0 + lag));
    let model = at_iv_model("  CTR = at(IPRED, tad = 12)", Some(lag));
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n");
    for (t, dv, evid) in [
        (0.0, ".", 1),
        (6.0, "1.5", 0),
        (12.0, ".", 1),
        (24.0, ".", 1),
        (30.0, "1.2", 0),
        (36.0, ".", 1),
        (42.0, "1.3", 0),
    ] {
        let (amt, mdv) = if evid == 1 { ("100", 1) } else { (".", 0) };
        csv.push_str(&format!("1,{t},{dv},{evid},{amt},1,0,{mdv}\n"));
    }
    let res = dense::fit_on("at_a2", &model, &csv, None);
    let sr = &res.subjects[0];
    let v = dense::col(sr, "V")[0];
    let k = dense::col(sr, "CL")[0] / v;
    let arrivals: Vec<f64> = [0.0, 12.0, 24.0, 36.0].iter().map(|d| d + lag).collect();
    let ctr = dense::col(sr, "CTR");
    // The trough before the next arrival, read at that arrival itself (`36.0 + 0.37`): the
    // oracle's `referent + 12` would be the same ULP late.
    for (row, (t, next)) in [(6.0, 12.0), (30.0, 36.0), (42.0, 48.0)].into_iter().enumerate() {
        let want = bolus_train(&arrivals, 100.0 / v, k, next + lag, true);
        let gap = ((ctr[row] - want) / want).abs();
        eprintln!("A2 row at {t}: CTR {} vs trough {want} (|rel| {gap:e})", ctr[row]);
        assert!(gap < 1e-12, "A2 row at {t}: CTR {} vs trough {want}", ctr[row]);
    }
    // Without the snap the row at 30 reads the 36.37 peak, a dose's 100 / V above the trough.
    assert!(100.0 / v > 0.5 * ctr[1], "fixture inert: peak and trough must differ");

    // A2b: the straddle, computed exactly as the reader expands ADDL.
    let ii = 7.3;
    let addl = |k: u32| 0.0 + (k as f64) * ii;
    assert!(straddles(135.0, addl(18), ii, addl(19)));
    // A2d: a typed `time = 94.9` sits an ULP past the dose `13 · 7.3`, so it snaps too.
    assert!(addl(13) < 94.9 && 94.9 - addl(13) < 1e-12);
    let model = at_iv_model("  CTR = at(IPRED, tad = 7.3)\n  C949 = at(IPRED, time = 94.9)", None);
    let csv = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,II,ADDL\n1,0,.,1,100,1,0,1,7.3,25\n\
               1,3,1.5,0,.,1,0,0,0,0\n1,135,1.2,0,.,1,0,0,0,0\n";
    let res = dense::fit_on("at_a2b", &model, csv, None);
    let sr = &res.subjects[0];
    let v = dense::col(sr, "V")[0];
    let k = dense::col(sr, "CL")[0] / v;
    let doses: Vec<f64> = (0..=25).map(addl).collect();
    let ctr = dense::col(sr, "CTR");
    for (row, (t, next)) in [(3.0, addl(1)), (135.0, addl(19))].into_iter().enumerate() {
        let want = bolus_train(&doses, 100.0 / v, k, next, true);
        let gap = ((ctr[row] - want) / want).abs();
        eprintln!("A2b row at {t}: CTR {} vs trough {want} (|rel| {gap:e})", ctr[row]);
        assert!(gap < 1e-12, "A2b row at {t}: CTR {} vs trough {want}", ctr[row]);
    }
    // A2d: the trough before dose 13, read at its arrival; unsnapped, its peak.
    let want = bolus_train(&doses, 100.0 / v, k, addl(13), true);
    for (row, c) in dense::col(sr, "C949").iter().enumerate() {
        let gap = ((c - want) / want).abs();
        eprintln!("A2d row {row}: C949 {c} vs trough {want} (|rel| {gap:e})");
        assert!(gap < 1e-12, "A2d row {row}: C949 {c} vs trough {want}");
    }
}

/// A4 (#3423): across an `EVID=4` reset that restarts the clock (session 2's `TIME` runs from 0
/// again; the reader shifts it past session 1), `time = T` reads each session at its own `TIME =
/// T`, `NaN` where T lies past the session's reset or at a session's first instant (its left
/// limit is the session before's), and a `tad` target past the reset is `NaN`. Per engine:
/// closed-form walk and ODE walk (amount state, so `IPRED` is the amount).
#[test]
fn at_time_is_per_session_on_the_raw_clock() {
    let model = |structural: &str, odes: &str, tol: &str| {
        format!(
            "[parameters]
  theta TVCL(1.2, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL) * (WT / 70)
  V = TVV

[structural_model]
  {structural}
{odes}
[error_model]
  DV ~ proportional(PROP_ERR)

[derived]
  C3 = at(IPRED, time = 3)
  C12 = at(IPRED, time = 12)
  C0 = at(IPRED, time = 0)
  CT = at(IPRED, tad = 10)
  TT = at(TIME, tad = 10)
  TD = at(TAD, tad = 10)

[output]
  CL V

[fit_options]
  method = foce
  maxiter = 0
  covariance = false
{tol}"
        )
    };
    let analytic = model("pk one_cpt_iv(cl=CL, v=V)", "", "");
    let ode = model(
        "ode(obs_cmt=central, states=[central])",
        "\n[odes]\n  d/dt(central) = -CL/V * central\n",
        "  ode_reltol = 1e-11\n  ode_abstol = 1e-13\n",
    );
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,WT\n");
    for (t, dv, evid, amt, mdv, wt) in [
        ("0", ".", 1, "100", 1, 70),
        ("1", "9.0", 0, ".", 0, 70),
        ("4", "6.0", 0, ".", 0, 70),
        ("8", "3.5", 0, ".", 0, 70),
        ("0", ".", 4, "100", 1, 100),
        ("1", "8.0", 0, ".", 0, 100),
        ("4", "4.0", 0, ".", 0, 100),
        ("8", "1.5", 0, ".", 0, 100),
    ] {
        csv.push_str(&format!("1,{t},{dv},{evid},{amt},1,0,{mdv},{wt}\n"));
    }
    for (tag, src, conc_scale) in [("at_a4a", &analytic, true), ("at_a4o", &ode, false)] {
        let res = dense::fit_on(tag, src, &csv, None);
        let sr = &res.subjects[0];
        let v = dense::col(sr, "V")[0];
        let (cl1, cl2) = (dense::col(sr, "CL")[0], dense::col(sr, "CL")[3]);
        assert!(cl2 > 1.4 * cl1, "{tag}: the sessions must differ in CL");
        let c0 = if conc_scale { 100.0 / v } else { 100.0 };
        // Session `s`'s level at its own `TIME = t`.
        let conc = |cl: f64, t: f64| c0 * (-cl / v * t).exp();
        let mut worst = 0.0_f64;
        for row in 0..6 {
            let cl = if row < 3 { cl1 } else { cl2 };
            let (c3, c12, z, ct) = (
                dense::col(sr, "C3")[row],
                dense::col(sr, "C12")[row],
                dense::col(sr, "C0")[row],
                dense::col(sr, "CT")[row],
            );
            let gap = ((c3 - conc(cl, 3.0)) / conc(cl, 3.0)).abs();
            assert!(gap.is_finite(), "{tag} row {row}: C3 {c3}");
            worst = worst.max(gap);
            assert!(gap < 1e-9, "{tag} row {row}: C3 {c3} vs {}", conc(cl, 3.0));
            if row < 3 {
                // Session 1 ends at the reset (internal 9): 12 and 0 + 10 are past it. At 0 the
                // left limit is the level before the first dose.
                assert!(c12.is_nan() && ct.is_nan(), "{tag} row {row}: {c12}, {ct}");
                assert_eq!(z, 0.0, "{tag} row {row}: C0");
            } else {
                let (g12, gt) = (
                    ((c12 - conc(cl, 12.0)) / conc(cl, 12.0)).abs(),
                    ((ct - conc(cl, 10.0)) / conc(cl, 10.0)).abs(),
                );
                assert!(g12.is_finite() && gt.is_finite(), "{tag} row {row}: {c12}, {ct}");
                worst = worst.max(g12).max(gt);
                assert!(g12 < 1e-9 && gt < 1e-9, "{tag} row {row}: C12 {c12}, CT {ct}");
                assert!(z.is_nan(), "{tag} row {row}: C0 at the reset instant is {z}");
                // The context inside `at()`: `TIME` on the raw (session) clock, not the
                // reader's shifted one, and `TAD` of the readout point.
                let (tt, td) = (dense::col(sr, "TT")[row], dense::col(sr, "TD")[row]);
                assert!((tt - 10.0).abs() < 1e-12, "{tag} row {row}: TT {tt}");
                assert!((td - 10.0).abs() < 1e-12, "{tag} row {row}: TD {td}");
            }
        }
        eprintln!("A4 {tag} worst |rel| vs closed form: {worst:e}");
    }
}

/// A6 (#3423): `at()` on an engine with no readouts (a compartment-free model) is `NaN`, with the
/// one `W_DERIVED_DENSE_UNSUPPORTED` naming the column as `(at)`; `at()` of a value that reads
/// no prediction is served there, and warns nothing.
#[test]
fn at_on_a_compartment_free_model_is_nan_with_the_dense_warning() {
    let model = "[parameters]
  theta E0(1.0, 0.01, 100.0)
  omega ETA_E0 ~ 0.09
  sigma ADD ~ 0.1 (sd)

[individual_parameters]
  E = E0 * exp(ETA_E0)

[structural_model]
  y = E * TIME

[error_model]
  DV ~ additive(ADD)

[derived]
  X = at(IPRED, time = 5)
  Y = at(E, time = 5)

[fit_options]
  method = foce
  maxiter = 0
  covariance = false
";
    let csv = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n1,1,1.1,0,.,1,0,0\n1,3,2.9,0,.,1,0,0\n";
    let res = dense::fit_on("at_a6", model, csv, None);
    let w: Vec<&String> =
        res.warnings.iter().filter(|w| w.contains("W_DERIVED_DENSE_UNSUPPORTED")).collect();
    assert_eq!(w.len(), 1, "{:?}", res.warnings);
    assert!(w[0].contains("`X` (at)"), "{}", w[0]);
    assert!(w[0].contains("compartment-free"), "{}", w[0]);
    assert!(!w[0].contains("`Y`"), "{}", w[0]);
    let sr = &res.subjects[0];
    assert!(dense::col(sr, "X").iter().all(|x| x.is_nan()));
    let e = sr.ipred[0] / 1.0;
    assert!(dense::col(sr, "Y").iter().all(|&y| y.to_bits() == e.to_bits()), "Y vs E = {e}");
}

/// T14 (#3426 r1 B2): `max(DV, step=)` is the row maximum of `DV` (it was `-inf`, and `tmax`
/// the last grid time), and an aggregate whose every point is `NaN` (compartment states are not
/// read on an aggregate's grid) is `NaN`, not the `-inf` / `+inf` of an empty fold.
#[test]
fn dense_aggregate_on_dv_stays_on_the_rows_and_all_nan_is_nan() {
    let model = dense::oral_model(
        "TVCL * exp(ETA_CL)",
        false,
        "  DVMAX = max(DV, step=0.5)\n  DVTMAX = tmax(DV, step=0.5)\n  \
         CMTMAX = max(compartments[1], step=0.5)\n  CMTMIN = min(compartments[1], step=0.5)",
    );
    let res = dense::fit_on("t14", &model, &dense::sparse_csv(None), None);
    assert!(
        res.warnings.iter().any(|w| w.contains("W_DERIVED_STEP_IGNORED") && w.contains("`DVMAX`")),
        "{:?}",
        res.warnings
    );
    for (si, sr) in res.subjects.iter().enumerate() {
        let dvs = dense::DVS[si];
        assert!(dvs.iter().all(|x| x.is_finite()));
        let (k, &want) = dvs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("the fixture has observations");
        assert_eq!(dense::col(sr, "DVMAX")[0], want, "subject {si}");
        assert_eq!(dense::col(sr, "DVTMAX")[0], dense::OBS_TIMES[k], "subject {si}");
        assert!(dense::col(sr, "CMTMAX").iter().all(|x| x.is_nan()), "subject {si}");
        assert!(dense::col(sr, "CMTMIN").iter().all(|x| x.is_nan()), "subject {si}");
    }
}

// ── The documented example: docs/examples/derived-output.qmd ─────────────────

/// The page's run, `fit_from_files("examples/warfarin_derived.ferx", "data/warfarin.csv")`,
/// fits and fills every documented derived and output column with finite values.
/// The example used to read a `WT` column that `data/warfarin.csv` does not carry,
/// so the documented run was refused before the fit (`E_OUTPUT_UNKNOWN_COLUMN`).
/// Two outer iterations: the columns, not the estimates, are under test.
#[test]
fn warfarin_derived_example_runs_on_its_documented_data() {
    let mut opts = FitOptions::default();
    opts.verbose = false;
    opts.outer_maxiter = 2;
    opts.run_covariance_step = false;
    let fit = ferx_core::fit_from_files(
        "examples/warfarin_derived.ferx",
        Some("data/warfarin.csv"),
        None,
        Some(opts),
    )
    .expect("the documented run fits");
    let names =
        ["KE", "T_HALF", "CMAX", "TMAX", "CTROUGH", "AUC_0_120", "AUC_DV_120", "CL", "V", "KA"];
    for sr in &fit.subjects {
        for name in names {
            let (_, col) = sr
                .extra_columns
                .iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| panic!("subject {}: no column `{name}`", sr.id));
            assert!(!col.is_empty(), "subject {}: `{name}` is empty", sr.id);
            assert!(col.iter().all(|v| v.is_finite()), "subject {}: `{name}` = {col:?}", sr.id);
        }
    }
}

// ── #3445: CMT per row, and an unknown name refused ──────────────────────────

/// The issue's parent + metabolite: `y[CMT=1] = parent/V`, `y[CMT=2] = metab/VM`.
fn parent_metabolite(derived: &str) -> String {
    format!(
        "
[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVCLM(2.0, 0.05, 20.0)
  theta TVVM(30.0, 5.0, 300.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.10 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  CLM = TVCLM
  VM  = TVVM
[structural_model]
  ode(states=[parent, metab])
[odes]
  d/dt(parent) = -CL/V * parent
  d/dt(metab)  =  CL/V * parent - CLM/VM * metab
[scaling]
  y[CMT=1] = parent / V
  y[CMT=2] = metab  / VM
[error_model]
  DV ~ proportional(PROP_ERR)
[derived]
  {derived}
[fit_options]
  method = foce
  maxiter = 0
  covariance = false
"
    )
}

/// Three subjects, one dose, observations on both compartments at 1, 4 and 12 h.
fn parent_metabolite_population(tag: &str) -> Population {
    let mut s = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV\n");
    for id in 1..=3 {
        s.push_str(&format!("{id},0,.,1,100,1,1\n"));
        for t in [1.0, 4.0, 12.0] {
            s.push_str(&format!("{id},{t},{},0,.,1,0\n", 1.0 + id as f64 * 0.1));
            s.push_str(&format!("{id},{t},{},0,.,2,0\n", 0.5 + id as f64 * 0.1));
        }
    }
    let path = std::env::temp_dir().join(format!("ferx_3445_{tag}_{}.csv", std::process::id()));
    std::fs::write(&path, s).unwrap();
    let pop = ferx_core::io::datareader::read_nonmem_csv(&path, None, None).expect("reads");
    std::fs::remove_file(&path).ok();
    pop
}

/// `if (CMT == 2) IPRED else 0` is `IPRED` on the metabolite rows and 0 on the parent
/// rows (#3445). Measured at `93b7cf44f` before the fix: 0 on every row. Mutation: drop
/// the `CMT` built-in in `derived_lookup` → the CMT=2 rows are 0.
#[test]
fn derived_cmt_selects_the_metabolite_rows() {
    let parsed =
        parse_full_model(&parent_metabolite("R2 = if (CMT == 2) IPRED else 0")).expect("parses");
    let pop = parent_metabolite_population("cmt");
    let r = fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options)
        .expect("maxiter = 0 fit runs");
    for (sr, subj) in r.subjects.iter().zip(&pop.subjects) {
        let r2 = &sr.extra_columns.iter().find(|(n, _)| n == "R2").expect("R2").1;
        assert!(subj.obs_cmts.contains(&1) && subj.obs_cmts.contains(&2), "both sides present");
        for (j, &cmt) in subj.obs_cmts.iter().enumerate() {
            let want = if cmt == 2 { sr.ipred[j] } else { 0.0 };
            assert!(want.is_finite() && (cmt == 1 || want > 0.0), "IPRED {want} at CMT {cmt}");
            assert_eq!(r2[j], want, "subject {}, row {j}, CMT {cmt}", sr.id);
        }
    }
}

/// The page quotes the example file as "the contents of" it, so the quoted block
/// must be the file, byte for byte (it had drifted to a different model).
#[test]
fn derived_output_page_quotes_the_example_file() {
    // Built from components, not one docs-rooted literal: `slow_test_path_filter` harvests
    // every repo-relative path literal under `tests/` as an input of the heavy fit suite,
    // and would demand `docs/**` in slow-tests.yml's push filter (as in `golden_fit_set.rs`).
    let page_path = std::path::Path::new("docs").join("examples").join("derived-output.qmd");
    let page = std::fs::read_to_string(page_path).unwrap();
    let file = std::fs::read_to_string("examples/warfarin_derived.ferx").unwrap();
    let after = &page[page.find("## Model file").expect("section")..];
    let start = after.find("```\n").expect("code block") + 4;
    let end = start + after[start..].find("\n```\n").expect("block end");
    assert_eq!(&after[start..end], file.trim_end_matches('\n'));
    // The page's Rust call is the one `warfarin_derived_example_runs_on_its_documented_data`
    // runs, bar the options (#3451 review row 1: it had two arguments, not four).
    let call = "ferx_core::fit_from_files(\n    \"examples/warfarin_derived.ferx\",\n    Some(\"data/warfarin.csv\"),\n    None,";
    assert!(page.contains(call), "page Rust call drifted from fit_from_files' signature");
}

/// `examples/warfarin_derived_pkpd.ferx` echoed a `WT` column in `[output]` that no
/// data file next to it carries, so the model was refused (`E_OUTPUT_UNKNOWN_COLUMN`)
/// on `data/warfarin.csv`, the warfarin data the repository ships.
#[test]
fn warfarin_derived_pkpd_example_passes_the_checks_on_warfarin_data() {
    let src = std::fs::read_to_string("examples/warfarin_derived_pkpd.ferx").unwrap();
    let model = parse_full_model(&src).expect("parses").model;
    let pop = ferx_core::read_nonmem_csv(std::path::Path::new("data/warfarin.csv"), None, None)
        .expect("reads");
    let errors: Vec<_> = check_model_data(&model, &pop)
        .into_iter()
        .filter(|d| d.severity == ferx_core::Severity::Error)
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
}

/// A name that resolves to nothing refuses the fit, naming the column and the name
/// (#3445); before, `max(IPRED, FOO == 2)` was `NaN` with no warning. Mutation: drop
/// the `check_derived_names` call in `check_model_data_rule_at` → `Ok`.
#[test]
fn derived_unknown_name_refuses_the_fit() {
    let parsed = parse_full_model(&parent_metabolite("F2 = max(IPRED, FOO == 2)")).expect("parses");
    let pop = parent_metabolite_population("foo");
    let Err(e) = fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options) else {
        panic!("an unknown [derived] name must refuse the fit");
    };
    assert_eq!(e.code(), Some("E_DERIVED_UNKNOWN_NAME"), "{e}");
    assert!(e.to_string().contains("`F2` reads `FOO`"), "{e}");
}

/// A hand-written `__cmt_300` passed `ferx check` and read 0.0 on every row, while
/// `compartments[300]` is refused (#3462, measured at `d5feef17c` on this example and
/// data). Now the checks the fit and `ferx check` run refuse it; `__cmt_1`, which
/// `compartments[1]` lowers to, still passes. Mutation: put `starts_with("__cmt_")`
/// back in `note_derived_reads` → no error.
#[test]
fn hand_written_cmt_name_is_refused_on_warfarin_data() {
    let pop = ferx_core::read_nonmem_csv(std::path::Path::new("data/warfarin.csv"), None, None)
        .expect("reads");
    let example = std::fs::read_to_string("examples/warfarin_derived.ferx").unwrap();
    let errors = |line: &str| {
        let src = example.replace("[derived]\n", &format!("[derived]\n  {line}\n"));
        let model = parse_full_model(&src).expect("parses").model;
        check_model_data(&model, &pop)
            .into_iter()
            .filter(|d| d.severity == ferx_core::Severity::Error)
            .collect::<Vec<_>>()
    };
    let refused = errors("X = __cmt_300");
    assert_eq!(refused.len(), 1, "{refused:?}");
    assert_eq!(refused[0].code, "E_DERIVED_UNKNOWN_NAME");
    assert_eq!(refused[0].block.as_deref(), Some("derived"));
    assert!(refused[0].message.contains("whose index 300 exceeds the maximum (255)"));
    assert!(errors("X = __cmt_1").is_empty());
}

/// `[derived] Y = compartments[0]` read 999 on every row when the data carried an
/// undeclared column `__CMT_0 = 999`: the reader keeps it as a covariate, and its
/// lower-case alias overwrote the compartment state (#3465, measured `[999, 999]` at
/// `bc56235d3`). Now `Y` equals, bit for bit, the twin whose extra column is `WT`
/// (both `[8.151561010526606, 2.9338959005525638]` on macOS, FOCE). `C` reads the extra column by its own spelling: 999 in
/// both twins, so the column reaches `[derived]` and the twin is not vacuous.
/// Mutation: move the `derived_cmt_index` check in `derived_lookup` back after the named
/// sources → `Y` is `[999, 999]`.
#[test]
fn compartments_read_ignores_a_data_column_spelt_cmt() {
    let run = |col: &str| {
        let model = format!(
            "{BASE_MODEL}\n[derived]\n  Y = compartments[0]\n  C = {col}\n\n[fit_options]\n  \
             method = foce\n  maxiter = 0\n  covariance = false\n"
        );
        let csv = format!(
            "ID,TIME,AMT,DV,EVID,MDV,{col}\n1,0,100,0,1,1,999\n1,2,0,7,0,0,999\n\
             1,12,0,3,0,0,999\n"
        );
        let r = dense::fit_on(&format!("3465_{col}"), &model, &csv, None);
        let sr = &r.subjects[0];
        (dense::col(sr, "Y").to_vec(), dense::col(sr, "C").to_vec())
    };
    let ((control, c_control), (twin, c_twin)) = (run("WT"), run("__CMT_0"));
    assert_eq!(c_control, [999.0, 999.0]);
    assert_eq!(c_twin, [999.0, 999.0], "the twin's column reaches [derived]");
    assert_eq!(control.len(), 2);
    assert!(control.iter().all(|v| v.is_finite() && *v != 999.0), "{control:?}");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&twin), bits(&control), "twin {twin:?} vs control {control:?}");
}

// ── #3476: case-colliding [output] names ─────────────────────────────────────

/// One-compartment oral (analytical: an ODE model refuses individual parameters that
/// differ only in case at parse) with individual parameters `CL` and `cl = 2·TVCL`
/// (0.4), and `[output]` names `output`.
fn case_collision_model(output: &str) -> ferx_core::types::CompiledModel {
    parse_model_string(&format!(
        "[parameters]\n  theta TVCL(0.2, 0.01, 10)\n  theta TVV(10, 1, 100)\n  \
         theta TVKA(1, 0.1, 10)\n  omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  cl = 2 * TVCL\n  V = TVV\n  \
         KA = TVKA\n[structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n\
         [error_model]\n  DV ~ proportional(PROP)\n[output]\n  {output}\n"
    ))
    .expect("model parses")
}

/// 16 subjects, each with data columns `WT` = 70 and `wt` = 80. Each subject's map is
/// its own `HashMap`, so its iteration order is drawn afresh: the old first-hit echo
/// gave all 16 the same column with probability 2⁻¹⁵.
fn case_collision_population() -> Population {
    let subjects = (1..=16)
        .map(|i| {
            let mut s = common::subject(
                &i.to_string(),
                vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                vec![1.0, 4.0, 12.0],
                vec![5.0, 3.0, 1.5],
                vec![2; 3],
            );
            s.covariates = HashMap::from([("WT".to_string(), 70.0), ("wt".to_string(), 80.0)]);
            s
        })
        .collect();
    Population {
        covariate_names: vec!["WT".to_string(), "wt".to_string()],
        dv_column: "DV".to_string(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
        subjects,
    }
}

/// #3476: data columns `WT` and `wt`, individual parameters `CL` and `cl`: each
/// `[output]` name echoes the key spelt as written, on every row of every subject.
#[test]
fn case_colliding_output_names_echo_their_own_spelling() {
    let model = case_collision_model("WT wt CL cl");
    let pop = case_collision_population();
    let mut opts = FitOptions::default();
    opts.verbose = false;
    opts.outer_maxiter = 0;
    let result = fit(&model, &pop, &model.default_params, &opts).expect("fit runs");
    assert_eq!(result.subjects.len(), 16);
    let col = |sr: &ferx_core::types::SubjectResult, name: &str| -> Vec<f64> {
        sr.extra_columns
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("column `{name}` missing for subject {}", sr.id))
            .1
            .clone()
    };
    for sr in &result.subjects {
        assert!(col(sr, "WT").iter().all(|&v| v == 70.0), "{}: WT {:?}", sr.id, col(sr, "WT"));
        assert!(col(sr, "wt").iter().all(|&v| v == 80.0), "{}: wt {:?}", sr.id, col(sr, "wt"));
        let (big, small) = (col(sr, "CL"), col(sr, "cl"));
        assert_eq!(small.len(), 3);
        assert!(small.iter().all(|&v| (v - 0.4).abs() < 1e-12), "{}: cl {small:?}", sr.id);
        assert!(big.iter().all(|v| v.is_finite()), "{}: CL {big:?}", sr.id);
        assert!(big.iter().zip(&small).all(|(a, b)| a != b), "{}: CL {big:?} cl {small:?}", sr.id);
    }
}

/// #3476: the second production echo, the simulated parameter table
/// (`drawn_derived_columns`), reads `WT` and `wt` by their own spelling too.
#[test]
fn simulated_parameters_echo_their_own_spelling() {
    let model = case_collision_model("WT wt cl");
    let pop = case_collision_population();
    let out = ferx_core::api::simulate_with_options_diag(
        &model,
        &pop,
        &model.default_params,
        1,
        &ferx_core::SimulateOptions::default(),
    )
    .expect("simulate runs");
    let names = &out.parameters.derived_names;
    let at = |name: &str| names.iter().position(|n| n == name).expect(name);
    assert_eq!(out.parameters.rows.len(), 16);
    for row in &out.parameters.rows {
        assert_eq!(row.derived[at("WT")], 70.0, "{}: {:?}", row.id, row.derived);
        assert_eq!(row.derived[at("wt")], 80.0, "{}: {:?}", row.id, row.derived);
        assert!((row.derived[at("cl")] - 0.4).abs() < 1e-12, "{}: {:?}", row.id, row.derived);
    }
}

/// #3476: simulate refuses an `[output]` name that is not a column, parameter or
/// derived expression; before, it wrote a `NaN` column with no warning.
#[test]
fn simulate_refuses_an_unknown_output_name() {
    let model = case_collision_model("NOPE");
    let err = ferx_core::api::simulate_with_options_diag(
        &model,
        &case_collision_population(),
        &model.default_params,
        1,
        &ferx_core::SimulateOptions::default(),
    )
    .expect_err("an unknown [output] name is refused");
    assert_eq!(err.code(), Some("E_OUTPUT_UNKNOWN_COLUMN"), "{err}");
    assert!(err.to_string().contains("`NOPE`"), "{err}");
}

/// `ROW` is the sdtab's data-file row (#3591): a `[derived] ROW` is refused as a built-in
/// name, and an `[output] ROW` is ignored with the duplicate warning instead of writing a
/// second `ROW` header. Mutation: drop `ROW` from either table; its assertion dies.
#[test]
fn row_is_a_reserved_sdtab_column() {
    let msg = match parse_full_model(&base_with_extra("[derived]\n  ROW = V / V")) {
        Err(e) => e,
        Ok(_) => panic!("a [derived] ROW must be refused"),
    };
    assert!(msg.contains("`ROW` conflicts with a built-in sdtab column"), "{msg}");

    // `[output] ROW` used to echo a data column of that name: the warning says what replaced
    // it and how to keep the data column, and only for `ROW` (`TAD` keeps the plain text).
    let duplicate = |extra: &str| {
        let model = parse_full_model(&base_with_extra(extra)).expect("parse ok").model;
        let diags = check_model_data(&model, &one_dose_population());
        let codes: Vec<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        assert!(!codes.contains(&"E_OUTPUT_UNKNOWN_COLUMN"), "{codes:?}");
        let dup: Vec<String> = diags
            .iter()
            .filter(|d| d.code == "W_OUTPUT_DUPLICATE")
            .map(|d| d.message.clone())
            .collect();
        assert_eq!(dup.len(), 1, "{codes:?}");
        dup.into_iter().next().unwrap()
    };
    let row = duplicate("[output]\n  row");
    for part in [
        "column `row` is reserved for the record's data-file row",
        "which sdtab writes when the data come from a file",
        "a data column named `row` is not echoed",
        "rename it in `[data]` (e.g. `SRCROW = row`)",
        "the declaration is ignored",
    ] {
        assert!(row.contains(part), "missing {part:?} in {row}");
    }
    assert!(!row.contains("already written to sdtab automatically"), "{row}");
    let tad = duplicate("[output]\n  TAD");
    assert!(tad.contains("already written to sdtab automatically"), "{tad}");
    assert!(!tad.contains("data-file row"), "{tad}");
}
