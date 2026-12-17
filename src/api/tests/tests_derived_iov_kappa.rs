//! Regression tests for issue #238: `compute_extra_output_columns` must
//! thread each observation's **occasion** kappa into `pk_param_fn` and into
//! `DerivedContext.eta`, instead of silently using a BSV-only eta vector
//! (kappas → 0). Both the individual-parameter map (driving `[derived]`
//! expressions and `[output]` columns) and `ctx.eta` are checked.

use super::*;
use crate::types::{
    CompiledModel, DerivedContext, DerivedExprSpec, DerivedKind, DoseEvent, ErrorModel, ErrorSpec,
    IndivParamPartials, ModelParameters, OmegaMatrix, PkParams, Population, SigmaVector, Subject,
    PK_IDX_LAGTIME,
};
use nalgebra::DVector;
use std::collections::HashMap;

/// 1-cpt IV model with one BSV eta (`ETA_CL`) and one IOV kappa
/// (`KAPPA_CL`). CL = 10 · exp(κ); the kappa is read from `eta[1]` with a
/// `.get(1)` guard, so the *broken* (BSV-only) path would read κ=0 → CL=10
/// for every observation, while the fix yields the per-occasion CL.
fn minimal_iov_model(derived_exprs: Vec<DerivedExprSpec>) -> CompiledModel {
    CompiledModel {
        name: "test_iov_kappa".into(),
        error_model: ErrorModel::Additive,
        error_spec: ErrorSpec::Single(ErrorModel::Additive),
        pk_param_fn: Box::new(
            |_theta: &[f64], eta: &[f64], _cov: &HashMap<String, f64>, _t: f64| {
                let kappa = eta.get(1).copied().unwrap_or(0.0);
                let mut p = PkParams::default();
                p.values[0] = 10.0 * kappa.exp(); // CL slot
                p
            },
        ),
        n_theta: 0,
        n_kappa: 1,
        kappa_names: vec!["KAPPA_CL".into()],
        theta_names: Vec::new(),
        indiv_param_names: vec!["CL".into()],
        indiv_param_partials: IndivParamPartials::empty(),
        kappa_init_as_sd: vec![false],
        tv_fn: Some(Box::new(|_t, _c| vec![])),
        pk_indices: vec![0],
        eta_map: Vec::new(),
        pk_idx_f64: Vec::new(),
        sel_flat: Vec::new(),
        derived_exprs,
        output_columns: Vec::new(),
        ..crate::types::test_helpers::bare_model(ModelParameters {
            theta: Vec::new(),
            theta_names: Vec::new(),
            theta_lower: Vec::new(),
            theta_upper: Vec::new(),
            theta_fixed: Vec::new(),
            sigma: SigmaVector { values: vec![0.1], names: vec!["ERR".into()] },
            omega_iov: Some(OmegaMatrix::from_diagonal(&[1.0], vec!["KAPPA_CL".into()])),
            kappa_fixed: vec![false],
            ..crate::types::test_helpers::bare_params(OmegaMatrix::from_diagonal(
                &[1.0],
                vec!["ETA_CL".into()],
            ))
        })
    }
}

/// Subject with two occasions: obs 0,1 on occasion 1; obs 2,3 on occasion 2.
fn two_occasion_subject() -> Subject {
    Subject {
        id: "S1".into(),
        obs_times: vec![0.0, 1.0, 2.0, 3.0],
        obs_raw_times: vec![0.0, 1.0, 2.0, 3.0],
        observations: vec![1.0; 4],
        obs_cmts: vec![1; 4],
        cens: vec![0; 4],
        occasions: vec![1, 1, 2, 2],
        ..Default::default()
    }
}

fn sr_iov(n_obs: usize) -> SubjectResult {
    SubjectResult {
        id: "S1".into(),
        eta: DVector::from_vec(vec![0.0]), // BSV η = 0 so CL is driven purely by κ
        ipred: vec![1.0; n_obs],
        pred: vec![1.0; n_obs],
        iwres: vec![0.0; n_obs],
        cwres: vec![0.0; n_obs],
        npde: vec![],
        npd: vec![],
        epred: vec![],
        pwres: vec![],
        ofv_contribution: 0.0,
        cens: vec![0; n_obs],
        n_obs,
        pmix: None,
        mixest: None,
        extra_columns: Vec::new(),
        per_obs_tad: Vec::new(),
        per_discrete_tad: Vec::new(),
        #[cfg(feature = "survival")]
        per_tte_tad: Vec::new(),
        compartment_states: Vec::new(),
        discrete_rows: Vec::new(),
        #[cfg(feature = "survival")]
        tte_rows: Vec::new(),
    }
}

/// Both the indiv-param map (CL, via `pk_param_fn`) and `ctx.eta` must carry
/// the per-observation occasion kappa. With κ₁ = ln 2 (occasion 1) and
/// κ₂ = ln 3 (occasion 2), CL = 10·exp(κ) = [20, 20, 30, 30] and the kappa
/// exposed through `ctx.eta[1]` = [ln2, ln2, ln3, ln3]. The pre-fix code
/// produced CL = 10 for every row (κ silently 0).
#[test]
fn derived_and_indiv_use_per_occasion_kappa() {
    let ln2 = 2.0_f64.ln();
    let ln3 = 3.0_f64.ln();

    let derived_exprs = vec![
        // CL_OUT exercises the pk_param_fn call that builds per_obs_indiv.
        DerivedExprSpec {
            name: "CL_OUT".into(),
            kind: DerivedKind::PerRow {
                eval: Box::new(|ctx: &DerivedContext| {
                    ctx.indiv_params.get("CL").copied().unwrap_or(f64::NAN)
                }),
            },
            uses_compartments: false,
            dense_prediction: false,
        },
        // K_OUT exercises DerivedContext.eta threading (eta[1] = occasion κ).
        DerivedExprSpec {
            name: "K_OUT".into(),
            kind: DerivedKind::PerRow {
                eval: Box::new(|ctx: &DerivedContext| ctx.eta.get(1).copied().unwrap_or(-1.0)),
            },
            uses_compartments: false,
            dense_prediction: false,
        },
    ];

    let model = minimal_iov_model(derived_exprs);
    let population = Population {
        subjects: vec![two_occasion_subject()],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    // ebe_kappas[subject][occasion]; occasion order matches split_obs_by_occasion
    // (first-seen): occasion 1 → index 0 (κ=ln2), occasion 2 → index 1 (κ=ln3).
    let kappas: Vec<Vec<DVector<f64>>> =
        vec![vec![DVector::from_vec(vec![ln2]), DVector::from_vec(vec![ln3])]];
    let mut subjects_results = vec![sr_iov(4)];

    compute_extra_output_columns(
        &model,
        &population,
        &population,
        &[],
        &kappas,
        &mut subjects_results,
        None,
    );

    let cols = &subjects_results[0].extra_columns;
    let cl = &cols.iter().find(|(n, _)| n == "CL_OUT").unwrap().1;
    let kout = &cols.iter().find(|(n, _)| n == "K_OUT").unwrap().1;

    let expected_cl = [20.0, 20.0, 30.0, 30.0];
    let expected_k = [ln2, ln2, ln3, ln3];
    for (j, (&got, &exp)) in cl.iter().zip(expected_cl.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-9,
            "CL_OUT[{j}] (occasion {}): got {got}, expected {exp}",
            if j < 2 { 1 } else { 2 }
        );
    }
    for (j, (&got, &exp)) in kout.iter().zip(expected_k.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-12,
            "ctx.eta[1] at obs {j}: got {got}, expected occasion κ {exp}"
        );
    }
}

/// Defensive path: when a subject's kappa vector is missing (e.g. fewer
/// occasion entries than occasions seen), the kappa slots fall back to 0
/// rather than panicking — CL collapses to the κ=0 value (10).
#[test]
fn missing_kappa_falls_back_to_zero() {
    let derived_exprs = vec![DerivedExprSpec {
        name: "CL_OUT".into(),
        kind: DerivedKind::PerRow {
            eval: Box::new(|ctx: &DerivedContext| {
                ctx.indiv_params.get("CL").copied().unwrap_or(f64::NAN)
            }),
        },
        uses_compartments: false,
        dense_prediction: false,
    }];
    let model = minimal_iov_model(derived_exprs);
    let population = Population {
        subjects: vec![two_occasion_subject()],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    // Empty kappas for the subject → every occasion lookup misses → κ=0.
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![]];
    let mut subjects_results = vec![sr_iov(4)];

    compute_extra_output_columns(
        &model,
        &population,
        &population,
        &[],
        &kappas,
        &mut subjects_results,
        None,
    );

    let cl = &subjects_results[0].extra_columns[0].1;
    for (j, &v) in cl.iter().enumerate() {
        assert!(
            (v - 10.0).abs() < 1e-9,
            "CL_OUT[{j}] with missing kappa should fall back to κ=0 → 10, got {v}"
        );
    }
}

/// Caller-level regression for the per-dose-occasion absorption lag
/// (follow-up to #238). `compute_extra_output_columns` must build TAD using
/// each *dose's* occasion lag, not the observation's. The model puts IOV on
/// the lag (`lag = 1.0 + κ`); a subject is dosed BID across two occasions:
///   morning dose @0  (occasion 1, κ=0.0 → lag 1.0)
///   evening dose @12 (occasion 2, κ=0.5 → lag 1.5)
/// with observations @2 (occ 1) and @13 (occ 2). At obs @13 the evening dose
/// arrives at 13.5 — not yet absorbed — so TAD counts from the morning dose's
/// arrival at 1.0 → 12.0. Applying the obs-occasion lag (1.5) to every dose,
/// as before this follow-up, would give 11.5.
#[test]
fn tad_uses_per_dose_occasion_lag() {
    let mut model = minimal_iov_model(vec![]);
    // Declare an absorption lag (ALAG → PK_IDX_LAGTIME) so `model.has_lagtime()`
    // holds; compute_extra_output_columns only builds per-dose lags for models
    // that declare a lag.
    model.indiv_param_names = vec!["CL".into(), "ALAG".into()];
    model.pk_indices = vec![0, PK_IDX_LAGTIME];
    // Drive the absorption lag (slot PK_IDX_LAGTIME) from the occasion kappa.
    model.pk_param_fn =
        Box::new(|_theta: &[f64], eta: &[f64], _cov: &HashMap<String, f64>, _t: f64| {
            let kappa = eta.get(1).copied().unwrap_or(0.0);
            let mut p = PkParams::default();
            p.values[PK_IDX_LAGTIME] = 1.0 + kappa;
            p
        });

    let subject = Subject {
        id: "S1".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
        ],
        obs_times: vec![2.0, 13.0],
        obs_raw_times: vec![2.0, 13.0],
        observations: vec![1.0, 1.0],
        obs_cmts: vec![1, 1],
        cens: vec![0, 0],
        occasions: vec![1, 2],
        dose_occasions: vec![1, 2],
        ..Default::default()
    };
    let population = Population {
        subjects: vec![subject],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    // ebe_kappas in split_obs_by_occasion order: occ 1 → idx 0 (κ=0.0),
    // occ 2 → idx 1 (κ=0.5).
    let kappas: Vec<Vec<DVector<f64>>> =
        vec![vec![DVector::from_vec(vec![0.0]), DVector::from_vec(vec![0.5])]];
    let mut subjects_results = vec![sr_iov(2)];

    compute_extra_output_columns(
        &model,
        &population,
        &population,
        &[],
        &kappas,
        &mut subjects_results,
        None,
    );

    let tad = &subjects_results[0].per_obs_tad;
    assert!(
        (tad[0] - 1.0).abs() < 1e-9,
        "obs@2 TAD: morning dose arrives @1.0 → 1.0, got {}",
        tad[0]
    );
    assert!(
        (tad[1] - 12.0).abs() < 1e-9,
        "obs@13 TAD must be 12.0 (evening dose uses its own occ-2 lag 1.5 → arrives \
             @13.5, excluded; counts from morning @1.0). The pre-follow-up obs-occasion \
             lag would give 11.5. Got {}",
        tad[1]
    );
}

/// Regression for the per-compartment TAD lag (issue #369). On an ODE model
/// declaring `ALAGn`, the TAD column must anchor each dose on *its own*
/// compartment's lag — resolved through `dose_attr_map`, the same single
/// source of truth the prediction paths use — not the bare `PK_IDX_LAGTIME`
/// slot, which a model declaring only `ALAG2` leaves at 0. A dose into
/// compartment 2 at t=0 with `ALAG2 = 2` effectively arrives at t=2, so an
/// observation at t=3 has TAD = 1.0. The pre-fix code read the bare lag (0)
/// and reported TAD = 3.0.
#[test]
fn tad_uses_per_compartment_alag_on_ode_models() {
    let src = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 1.0, 500.0)
  theta TVLAG2(2.0, 0.01, 10.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.04 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  ALAG2 = TVLAG2

[structural_model]
  ode(obs_cmt=central, states=[depot, central])

[odes]
  d/dt(depot)   = -CL/V * depot
  d/dt(central) =  CL/V * depot - CL/V * central

[error_model]
  DV ~ proportional(PROP)
"#;
    let model = crate::parser::model_parser::parse_full_model(src).expect("parse ok").model;
    assert!(model.has_lagtime(), "ALAG2 must enable has_lagtime()");

    // Dose into compartment 2 (central) at t=0; observe cmt 2 at t=3.
    let subject = Subject {
        id: "S1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0)],
        obs_times: vec![3.0],
        obs_raw_times: vec![3.0],
        observations: vec![1.0],
        obs_cmts: vec![2],
        cens: vec![0],
        occasions: vec![1],
        dose_occasions: vec![1],
        ..Default::default()
    };
    let population = Population {
        subjects: vec![subject],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let theta = model.default_params.theta.clone();
    let kappas: Vec<Vec<DVector<f64>>> = Vec::new(); // no IOV
    let mut subjects_results = vec![sr_iov(1)];

    compute_extra_output_columns(
        &model,
        &population,
        &population,
        &theta,
        &kappas,
        &mut subjects_results,
        None,
    );

    let tad = &subjects_results[0].per_obs_tad;
    // 3 − (dose@0 + ALAG2=2) = 1.0; the pre-fix bare-lag path gives 3.0.
    assert!((tad[0] - 1.0).abs() < 1e-9, "tad: {}", tad[0]);
}

/// #3620: on a `pk` model the bare `lagtime=` is compartment 1's and `ALAG2` (read by name)
/// compartment 2's, so TAD anchors each dose on its own compartment's lag. A CMT 1 dose at 0
/// (lag 1.5) and a CMT 2 dose at 10, observed at 3 and 13: TAD 1.5 and then 3.0 with no
/// `ALAG2` (the CMT 2 dose is undelayed; before #3620 it took the bare 1.5 and gave 1.5), or
/// 1.0 with `ALAG2 = 2`.
#[test]
fn tad_takes_each_dose_compartments_lag_on_pk_models() {
    for (alag2, want) in [(false, [1.5, 3.0]), (true, [1.5, 1.0])] {
        let src = format!(
            "[parameters]\n  theta TVCL(5.0, 0.1, 100.0)\n  theta TVV(50.0, 1.0, 500.0)\n  \
             theta TVKA(1.0, 0.1, 10.0)\n  theta TVLAG(1.5, 0.01, 10.0)\n  theta TVLAG2(2.0, 0.01, 10.0)\n  \
             omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.04 (sd)\n[individual_parameters]\n  \
             CL = TVCL * exp(ETA_CL)\n  V = TVV\n  KA = TVKA\n  LAG = TVLAG\n{}\
             [structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=LAG)\n\
             [error_model]\n  DV ~ proportional(PROP)\n",
            if alag2 { "  ALAG2 = TVLAG2\n" } else { "" }
        );
        let model = crate::parser::model_parser::parse_full_model(&src).expect("parse ok").model;
        let subject = Subject {
            id: "S1".into(),
            doses: vec![
                DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
                DoseEvent::new(10.0, 100.0, 2, 0.0, false, 0.0),
            ],
            obs_times: vec![3.0, 13.0],
            obs_raw_times: vec![3.0, 13.0],
            observations: vec![1.0, 1.0],
            obs_cmts: vec![2, 2],
            cens: vec![0, 0],
            occasions: vec![1, 1],
            dose_occasions: vec![1, 1],
            ..Default::default()
        };
        let population = Population {
            subjects: vec![subject],
            covariate_names: Vec::new(),
            dv_column: "DV".into(),
            input_columns: Vec::new(),
            exclusions: None,
            warnings: Vec::new(),
        };
        let theta = model.default_params.theta.clone();
        let kappas: Vec<Vec<DVector<f64>>> = Vec::new();
        let mut subjects_results = vec![sr_iov(2)];
        compute_extra_output_columns(
            &model,
            &population,
            &population,
            &theta,
            &kappas,
            &mut subjects_results,
            None,
        );
        let tad = &subjects_results[0].per_obs_tad;
        for (j, w) in want.iter().enumerate() {
            assert!((tad[j] - w).abs() < 1e-9, "ALAG2={alag2} obs {j}: tad {} want {w}", tad[j]);
        }
    }
}

// ── #1189: a negative lag is a fit-init error, as in NONMEM ──────────────────

/// One subject `S1` dosing 100 into 1-based `cmt` at each of `dose_times`, observed once
/// at t = 30 on that compartment.
fn neg_lag_population(cmt: usize, dose_times: &[f64]) -> Population {
    let subject = Subject {
        id: "S1".into(),
        doses: dose_times.iter().map(|&t| DoseEvent::new(t, 100.0, cmt, 0.0, false, 0.0)).collect(),
        obs_times: vec![30.0],
        obs_raw_times: vec![30.0],
        observations: vec![1.0],
        obs_cmts: vec![cmt],
        cens: vec![0],
        occasions: vec![1],
        dose_occasions: vec![1; dose_times.len()],
        ..Default::default()
    };
    Population {
        subjects: vec![subject],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

/// The two-state ODE model with a compartment-indexed `ALAG2 = TVLAG2 + SLOPE*TIME`.
fn alag2_model(tvlag2: f64, slope: f64) -> CompiledModel {
    let src = format!(
        r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 1.0, 500.0)
  theta TVLAG2({tvlag2}, -10.0, 10.0)
  theta SLOPE({slope}, -10.0, 10.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.04 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  ALAG2 = TVLAG2 + SLOPE * TIME

[structural_model]
  ode(obs_cmt=central, states=[depot, central])

[odes]
  d/dt(depot)   = -CL/V * depot
  d/dt(central) =  CL/V * depot - CL/V * central

[error_model]
  DV ~ proportional(PROP)
"#
    );
    crate::parser::model_parser::parse_full_model(&src).expect("parse ok").model
}

/// One-state ODE model whose compartment 1 is fed by `first_order(ka, lag=TVLAG)`.
fn route_lag_model(tvlag: f64) -> CompiledModel {
    let src = format!(
        r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 1.0, 500.0)
  theta TVKA(1.0, 0.05, 24.0)
  theta TVLAG({tvlag}, -10.0, 10.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.04 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  KA  = TVKA
  LAG = TVLAG
[structural_model]
  ode(states=[central, periph])
[odes]
  d/dt(central) = first_order(ka=KA, lag=LAG) - CL/V*central
  d/dt(periph)  = -CL/V*periph
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP)
"#
    );
    crate::parser::model_parser::parse_full_model(&src).expect("parse ok").model
}

fn find_code<'a>(diags: &'a [Diagnostic], code: &str) -> Option<&'a Diagnostic> {
    diags.iter().find(|d| d.code == code)
}

/// A negative compartment-indexed `ALAGn` is refused by the fit-init data checks
/// (`E_NEGATIVE_LAGTIME`), naming the subject, the compartment, the dose record and the
/// NONMEM behaviour it matches; the same lag at `+1` passes. The `ALAG2` spare slot is read
/// through the dose-attribute map, which the bare-`lagtime` slot alone never sees (#369).
///
/// Regressions caught: deleting the `check_negative_lagtime` call from
/// `check_model_data_rule_at` (no error); reading the bare slot instead of the
/// map (`ALAG2` missed); a `<= 0.0` predicate (the `+1` twin is unaffected, see the
/// zero case in `negative_lag_is_read_per_dose_record`).
#[test]
fn negative_alag_is_a_fit_init_error() {
    let pop = neg_lag_population(2, &[0.0]);

    let bad = alag2_model(-1.0, 0.0);
    let diags = check_model_data(&bad, &pop);
    let err = find_code(&diags, "E_NEGATIVE_LAGTIME").expect("a negative ALAG2 must be refused");
    assert!(err.is_error(), "must be an error, got {err:?}");
    for want in [
        "compartment 2",
        "-1.0000",
        "subject S1",
        "dose 1 at TIME=0",
        "NONMEM rejects it",
        "positive-link",
    ] {
        assert!(err.message.contains(want), "missing {want:?} in: {}", err.message);
    }
    // One finding, one severity: the fit's warning bundle no longer carries it.
    assert!(
        !check_model_data_warnings(&bad, &pop, &bad.default_params)
            .iter()
            .any(|d| d.code.contains("NEGATIVE_LAGTIME")),
        "the warning half must not duplicate the error"
    );

    let good = alag2_model(1.0, 0.0);
    assert!(
        find_code(&check_model_data(&good, &pop), "E_NEGATIVE_LAGTIME").is_none(),
        "a positive ALAG2 must pass"
    );
}

/// The lag is read at **each dose record's own snapshot**, as the engine reads it: with
/// `ALAG2 = 1 - 0.1*TIME`, a dose at t = 0 (lag 1) and t = 5 (lag 0.5) passes, while a
/// third dose at t = 20 (lag -1) is refused and named. A lag of exactly 0 passes.
///
/// Regressions caught: a single t = 0 snapshot per subject (the t = 20 dose is missed);
/// stopping after the first dose; `<= 0.0` instead of `< 0.0` (the zero-lag twin fails).
#[test]
fn negative_lag_is_read_per_dose_record() {
    let model = alag2_model(1.0, -0.1);
    assert!(
        find_code(
            &check_model_data(&model, &neg_lag_population(2, &[0.0, 5.0])),
            "E_NEGATIVE_LAGTIME"
        )
        .is_none(),
        "lags 1 and 0.5 are both non-negative"
    );
    let diags = check_model_data(&model, &neg_lag_population(2, &[0.0, 5.0, 20.0]));
    let err = find_code(&diags, "E_NEGATIVE_LAGTIME").expect("the t = 20 dose has lag -1");
    assert!(
        err.message.contains("dose 3 at TIME=20"),
        "must name the late dose, got: {}",
        err.message
    );

    let zero = alag2_model(0.0, 0.0);
    assert!(
        find_code(&check_model_data(&zero, &neg_lag_population(2, &[0.0])), "E_NEGATIVE_LAGTIME")
            .is_none(),
        "a lag of exactly 0 is not negative"
    );
}

/// A negative **per-route** lag (`fn(..., lag=L)`) is refused too. It lives on the
/// forcing's `lag_slot`, not the dose-attribute map, so `model.has_lagtime()` is false and
/// only the route-lag arm sees it. The route is scoped to the compartment it feeds: the
/// same model dosing only into compartment 2 (no forcing there) passes.
///
/// Regressions caught: dropping the route-lag arm; gating the whole check on
/// `has_lagtime()`; dropping the `f.cmt + 1 == cmt` scope (the compartment-2 twin fails).
#[test]
fn negative_per_route_lag_is_a_fit_init_error() {
    let model = route_lag_model(-1.0);
    assert!(!model.has_lagtime(), "route lag must not ride the dose-attribute map");

    let diags = check_model_data(&model, &neg_lag_population(1, &[0.0]));
    let err = find_code(&diags, "E_NEGATIVE_LAGTIME").expect("a negative route lag is refused");
    assert!(
        err.message.contains("per-route absorption lag")
            && err.message.contains("FirstOrder")
            && err.message.contains("compartment 1"),
        "must name the route and its compartment, got: {}",
        err.message
    );

    assert!(
        find_code(&check_model_data(&model, &neg_lag_population(2, &[0.0])), "E_NEGATIVE_LAGTIME")
            .is_none(),
        "a dose into an unforced compartment never sees the route lag"
    );
    assert!(
        find_code(
            &check_model_data(&route_lag_model(1.0), &neg_lag_population(1, &[0.0])),
            "E_NEGATIVE_LAGTIME"
        )
        .is_none(),
        "a positive route lag must pass"
    );
}

/// The bare `lagtime` slot of an **analytical** model (no `ode_spec`) is checked too.
#[test]
fn negative_lag_on_an_analytical_model_is_a_fit_init_error() {
    let mut model = minimal_iov_model(vec![]);
    model.indiv_param_names = vec!["CL".into(), "LAGTIME".into()];
    model.pk_indices = vec![0, PK_IDX_LAGTIME];
    model.pk_param_fn =
        Box::new(|_t: &[f64], _e: &[f64], _c: &HashMap<String, f64>, _time: f64| {
            let mut p = PkParams::default();
            p.values[PK_IDX_LAGTIME] = -1.0;
            p
        });
    assert!(model.has_lagtime() && model.ode_spec.is_none());
    let err =
        find_code(&check_model_data(&model, &neg_lag_population(1, &[0.0])), "E_NEGATIVE_LAGTIME")
            .cloned()
            .expect("bare negative lag must be refused on an analytical model");
    assert!(err.message.contains("compartment 1"), "{}", err.message);
}

/// `fit()` checks the lag at **its own initial estimates**, which a caller may have
/// replaced, not at the compiled defaults: the same model is refused from a negative
/// start and accepted from a positive one, in both directions.
///
/// Regression caught: reading `model.default_params.theta` in
/// `check_model_data_rule_at` instead of the `params` it is handed.
#[test]
fn negative_lag_is_checked_at_the_fits_initial_estimates() {
    let pop = neg_lag_population(2, &[0.0]);
    let rule = crate::types::IovOccasionRule::Column;
    let lag_idx = 2; // TVLAG2

    let defaults_bad = alag2_model(-1.0, 0.0);
    let mut start_good = defaults_bad.default_params.clone();
    start_good.theta[lag_idx] = 1.0;
    assert!(
        find_code(
            &crate::api::validation::check_model_data_rule_at(
                &defaults_bad,
                &pop,
                &rule,
                &start_good
            ),
            "E_NEGATIVE_LAGTIME"
        )
        .is_none(),
        "a positive replaced start must pass on negative defaults"
    );

    let defaults_good = alag2_model(1.0, 0.0);
    let mut start_bad = defaults_good.default_params.clone();
    start_bad.theta[lag_idx] = -1.0;
    assert!(
        find_code(
            &crate::api::validation::check_model_data_rule_at(
                &defaults_good,
                &pop,
                &rule,
                &start_bad
            ),
            "E_NEGATIVE_LAGTIME"
        )
        .is_some(),
        "a negative replaced start must be refused on positive defaults"
    );
}

/// `predict()` runs no data errors and serves a negative lag, so it reports the same
/// predicate as `W_NEGATIVE_LAGTIME`, pointing at the error `fit()` raises; a positive lag
/// reports nothing.
///
/// Regression caught: dropping `negative_lagtime_warning` from `non_fit_diagnostics`
/// (the finding then vanishes from every non-fit entry point once the fit bundle lost it).
#[test]
fn predict_reports_a_negative_lag_as_a_warning() {
    let pop = neg_lag_population(2, &[0.0]);
    let bad = alag2_model(-1.0, 0.0);
    let out = crate::api::predict_diag(&bad, &pop, &bad.default_params).expect("predict");
    let w = out
        .warnings
        .iter()
        .find(|w| w.contains("input starts before its record time"))
        .unwrap_or_else(|| panic!("predict must warn, got {:?}", out.warnings));
    assert!(
        w.contains("E_NEGATIVE_LAGTIME") && w.contains("compartment 2"),
        "must name the fit-side error and the compartment, got: {w}"
    );

    let good = alag2_model(1.0, 0.0);
    let out = crate::api::predict_diag(&good, &pop, &good.default_params).expect("predict");
    assert!(
        !out.warnings.iter().any(|w| w.contains("E_NEGATIVE_LAGTIME")),
        "a positive lag must not warn: {:?}",
        out.warnings
    );
}

// ── #830: block_sigma L2 pairing warnings ───────────────────────────────

/// A two-endpoint block_sigma model correlating cmt-1 (slot 0) with cmt-2
/// (slot 1) via ρ.
fn block_sigma_two_endpoint_model() -> CompiledModel {
    let mut m = minimal_iov_model(vec![]);
    m.error_spec = ErrorSpec::PerCmt(HashMap::from([
        (
            1,
            crate::types::EndpointError {
                error_model: ErrorModel::Proportional,
                sigma_idx: vec![0],
            },
        ),
        (
            2,
            crate::types::EndpointError {
                error_model: ErrorModel::Proportional,
                sigma_idx: vec![1],
            },
        ),
    ]));
    m.error_model = ErrorModel::Proportional;
    m.n_epsilon = 2;
    m.default_params.sigma =
        SigmaVector { values: vec![0.3, 0.4], names: vec!["S1".into(), "S2".into()] };
    m.default_params.sigma_fixed = vec![false, false];
    m.residual_correlations =
        vec![crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 1, rho: 0.5 }];
    m
}

fn obs_only_subject(cmts: Vec<usize>, times: Vec<f64>, l2: Vec<i64>) -> Subject {
    let n = cmts.len();
    Subject {
        id: "S1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: times.clone(),
        obs_raw_times: times,
        observations: vec![1.0; n],
        obs_cmts: cmts,
        cens: vec![0; n],
        occasions: vec![1; n],
        obs_l2: l2,
        dose_occasions: vec![1],
        ..Default::default()
    }
}

fn population_of(subject: Subject) -> Population {
    Population {
        subjects: vec![subject],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

/// Four co-temporal rows (total1, unbound1, total2, unbound2) with a
/// block_sigma correlation and NO L2 column: a total row can pair with either
/// unbound row, so the greedy row-order pairing is ambiguous and must warn.
#[test]
fn block_sigma_ambiguous_pairing_without_l2_warns() {
    let model = block_sigma_two_endpoint_model();
    let pop =
        population_of(obs_only_subject(vec![1, 2, 1, 2], vec![1.0, 1.0, 1.0, 1.0], Vec::new()));
    let diags = check_model_data_warnings(&model, &pop, &model.default_params);
    assert!(
        diags.iter().any(|d| d.code == "W_BLOCK_SIGMA_L2_ORDER"),
        "ambiguous co-temporal pairing with no L2 must warn"
    );
}

/// #1959. The ambiguity check groups rows by the instant the pairing itself uses: a
/// total row with two unbound partners at written `TIME = 1` warns whether or not the
/// reader moved it a ULP below 1 (#1810), and does not warn when the second partner is
/// in a stacked-reset period that also writes `TIME = 1`.
///
/// Mutations — the grouping back on `obs_times` bits: the moved total has no partner
/// and the first case is quiet. `same_instant` on the written times: the reset partner
/// joins and the second case warns.
#[test]
fn block_sigma_ambiguity_groups_by_the_written_instant() {
    let model = block_sigma_two_endpoint_model();
    let warns = |engine: Vec<f64>| {
        let mut s = obs_only_subject(vec![1, 2, 2], engine, Vec::new());
        s.obs_raw_times = vec![1.0, 1.0, 1.0];
        let diags = check_model_data_warnings(&model, &population_of(s), &model.default_params);
        diags.iter().any(|d| d.code == "W_BLOCK_SIGMA_L2_ORDER")
    };
    assert!(warns(vec![1.0, 1.0, 1.0]), "the unmoved control");
    assert!(warns(vec![1.0f64.next_down(), 1.0, 1.0]), "the moved total");
    assert!(!warns(vec![1.0, 1.0, 30.0]), "a partner after a reset");
}

/// The same four rows grouped by an explicit L2 id are unambiguous — no warning.
#[test]
fn block_sigma_l2_grouped_pairing_does_not_warn() {
    let model = block_sigma_two_endpoint_model();
    let pop = population_of(obs_only_subject(
        vec![1, 2, 1, 2],
        vec![1.0, 1.0, 1.0, 1.0],
        vec![1, 1, 2, 2],
    ));
    let diags = check_model_data_warnings(&model, &pop, &model.default_params);
    assert!(
        !diags.iter().any(|d| d.code == "W_BLOCK_SIGMA_L2_ORDER"),
        "explicit L2 grouping is order-independent — must not warn"
    );
}

/// A clean two-row draw (one total + one unbound) has only one possible
/// pairing even without L2 — no warning.
#[test]
fn block_sigma_two_row_layout_does_not_warn() {
    let model = block_sigma_two_endpoint_model();
    let pop = population_of(obs_only_subject(vec![1, 2], vec![1.0, 1.0], Vec::new()));
    let diags = check_model_data_warnings(&model, &pop, &model.default_params);
    assert!(
        !diags.iter().any(|d| d.code == "W_BLOCK_SIGMA_L2_ORDER"),
        "an unambiguous two-row draw must not warn"
    );
}

/// An L2 column present while the model declares no block_sigma correlation
/// means L2 is inert (and a covariate of that name was silently reserved) —
/// warn W_L2_UNUSED.
#[test]
fn l2_column_without_block_sigma_warns_unused() {
    let model = minimal_iov_model(vec![]); // no residual_correlations
    let pop = population_of(obs_only_subject(vec![1], vec![1.0], vec![0]));
    let diags = check_model_data_warnings(&model, &pop, &model.default_params);
    assert!(
        diags.iter().any(|d| d.code == "W_L2_UNUSED"),
        "an L2 column unused by any block_sigma model must warn"
    );
}

/// No L2 column and no block_sigma: nothing to warn about.
#[test]
fn no_l2_column_no_block_sigma_is_quiet() {
    let model = minimal_iov_model(vec![]);
    let pop = population_of(obs_only_subject(vec![1], vec![1.0], Vec::new()));
    let diags = check_model_data_warnings(&model, &pop, &model.default_params);
    assert!(!diags.iter().any(|d| d.code == "W_L2_UNUSED"));
    assert!(!diags.iter().any(|d| d.code == "W_BLOCK_SIGMA_L2_ORDER"));
}

/// A block_sigma model whose data DOES carry an L2 column must not raise
/// W_L2_UNUSED — the column is consumed.
#[test]
fn block_sigma_with_l2_is_not_flagged_unused() {
    let model = block_sigma_two_endpoint_model();
    let pop = population_of(obs_only_subject(vec![1, 2], vec![1.0, 1.0], vec![1, 1]));
    let diags = check_model_data_warnings(&model, &pop, &model.default_params);
    assert!(!diags.iter().any(|d| d.code == "W_L2_UNUSED"));
}

/// An SS=1 dose combined with an [initial_conditions] baseline double-counts
/// the starting amount (the SS closed form already pre-equilibrates an
/// infinite dose history). `check_model_data_warnings` must surface it
/// (W_STEADY_STATE_INIT) rather than silently superpose the two (#521 review).
#[test]
fn ss_dose_with_analytical_init_warns() {
    let src = crate::test_models::ONE_CPT_IV_4;
    let model = crate::parser::model_parser::parse_full_model(src).expect("parse ok").model;
    assert_eq!(model.analytical_init.len(), 1);

    // Subject with a steady-state dose (ss=true, ii=24).
    let subject = Subject {
        id: "S1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, 24.0)],
        obs_times: vec![1.0, 6.0],
        obs_raw_times: vec![1.0, 6.0],
        observations: vec![1.0, 1.0],
        obs_cmts: vec![1, 1],
        cens: vec![0, 0],
        ..Default::default()
    };
    let population = Population {
        subjects: vec![subject],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };

    let diags = check_model_data_warnings(&model, &population, &model.default_params);
    assert!(
        diags.iter().any(|d| d.code == "W_STEADY_STATE_INIT"),
        "SS dose + [initial_conditions] must raise W_STEADY_STATE_INIT; got: {:?}",
        diags.iter().map(|d| &d.code).collect::<Vec<_>>()
    );
}

/// No SS dose → no W_STEADY_STATE_INIT, even with an init baseline present.
#[test]
fn non_ss_dose_with_analytical_init_does_not_warn() {
    let src = crate::test_models::ONE_CPT_IV_4;
    let model = crate::parser::model_parser::parse_full_model(src).expect("parse ok").model;
    let subject = Subject {
        id: "S1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0],
        obs_raw_times: vec![1.0],
        observations: vec![1.0],
        obs_cmts: vec![1],
        cens: vec![0],
        ..Default::default()
    };
    let population = Population {
        subjects: vec![subject],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let diags = check_model_data_warnings(&model, &population, &model.default_params);
    assert!(
        !diags.iter().any(|d| d.code == "W_STEADY_STATE_INIT"),
        "no SS dose → no W_STEADY_STATE_INIT"
    );
}

/// Caller-level regression: the per-dose lag uses each dose's *covariate*
/// snapshot (`dose_cov`), not the observation's — so a lag depending on a
/// time-varying covariate is shifted by conditions at dosing, matching
/// `predict_iov`. Lag = `LAGCOV`: the dose sees `LAGCOV=1` (lag 1.0), the
/// observation sees `LAGCOV=5` (lag 5.0). With a dose @0 and obs @3, the dose
/// covariate gives arrival @1.0 → TAD 2.0; the obs covariate would push arrival
/// to @5.0 (after the obs) → TAD NaN. Asserting TAD = 2.0 proves `dose_cov` is
/// used. (No IOV here — this isolates the covariate basis, not kappa.)
#[test]
fn tad_lag_uses_dose_covariate_not_obs() {
    let mut model = minimal_iov_model(vec![]);
    model.indiv_param_names = vec!["CL".into(), "ALAG".into()];
    model.pk_indices = vec![0, PK_IDX_LAGTIME];
    // Lag = LAGCOV covariate (time-varying); independent of eta/kappa.
    model.pk_param_fn =
        Box::new(|_theta: &[f64], _eta: &[f64], cov: &HashMap<String, f64>, _t: f64| {
            let mut p = PkParams::default();
            p.values[PK_IDX_LAGTIME] = cov.get("LAGCOV").copied().unwrap_or(0.0);
            p
        });

    let cov_dose = HashMap::from([("LAGCOV".to_string(), 1.0)]);
    let cov_obs = HashMap::from([("LAGCOV".to_string(), 5.0)]);
    let subject = Subject {
        id: "S1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![3.0],
        obs_raw_times: vec![3.0],
        observations: vec![1.0],
        obs_cmts: vec![1],
        dose_covariates: vec![cov_dose],
        obs_covariates: vec![cov_obs],
        cens: vec![0],
        occasions: vec![1],
        dose_occasions: vec![1],
        ..Default::default()
    };
    let population = Population {
        subjects: vec![subject],
        covariate_names: vec!["LAGCOV".into()],
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![DVector::from_vec(vec![0.0])]];
    let mut subjects_results = vec![sr_iov(1)];

    compute_extra_output_columns(
        &model,
        &population,
        &population,
        &[],
        &kappas,
        &mut subjects_results,
        None,
    );

    let tad = &subjects_results[0].per_obs_tad;
    assert!(
        (tad[0] - 2.0).abs() < 1e-9,
        "TAD must use the dose covariate (LAGCOV=1 → lag 1.0 → arrival @1.0 → TAD 2.0); \
             the obs covariate (LAGCOV=5) would push arrival to @5.0 (after the obs) → NaN. \
             Got {}",
        tad[0]
    );
}

/// #847: `check_model_data_warnings` flags a combined error model whose
/// **additive** SD initial estimate is negligible relative to the data scale
/// (median |DV|) on that endpoint — the pre-fit guard against the additive-
/// collapse local minimum. Exercises the endpoint-enumeration + observation-
/// gathering plumbing (the median/threshold decision is unit-tested separately
/// in `additive_init_scale_tests`).
fn combined_endpoint_model() -> CompiledModel {
    let mut m = minimal_iov_model(vec![]);
    m.error_spec = ErrorSpec::PerCmt(HashMap::from([(
        1,
        crate::types::EndpointError {
            error_model: ErrorModel::Combined,
            sigma_idx: vec![0, 1], // [proportional, additive]
        },
    )]));
    m.error_model = ErrorModel::Combined;
    m.n_epsilon = 2;
    m.default_params.sigma = SigmaVector {
        values: vec![0.2, 0.5], // additive SD 0.5 ≪ 1% of median |DV| (2.0)
        names: vec!["PROP".into(), "ADD".into()],
    };
    m.default_params.sigma_fixed = vec![false, false];
    m
}

fn subject_with_obs(cmt: usize, dvs: Vec<f64>) -> Subject {
    let n = dvs.len();
    Subject {
        id: "S1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: (0..n).map(|i| (i + 1) as f64).collect(),
        obs_raw_times: (0..n).map(|i| (i + 1) as f64).collect(),
        observations: dvs,
        obs_cmts: vec![cmt; n],
        cens: vec![0; n],
        occasions: vec![1; n],
        dose_occasions: vec![1],
        ..Default::default()
    }
}

#[test]
fn additive_init_scale_warns_end_to_end() {
    let model = combined_endpoint_model();
    // median |DV| = 200 → 1% threshold = 2.0; additive SD init 0.5 < 2.0 → warn.
    let pop = population_of(subject_with_obs(1, vec![100.0, 200.0, 300.0]));
    let diags = check_model_data_warnings(&model, &pop, &model.default_params);
    let d = diags
        .iter()
        .find(|d| d.code == "W_ADDITIVE_INIT_SCALE")
        .expect("negligible additive init on a combined endpoint must warn");
    assert!(d.message.contains("CMT=1"), "message: {}", d.message);
    assert!(d.message.contains("ADD"), "message: {}", d.message);
}

#[test]
fn additive_init_scale_silent_when_well_scaled() {
    let mut model = combined_endpoint_model();
    // Bump additive SD to 40 (far above 1% of 200) → no warning.
    model.default_params.sigma.values[1] = 40.0;
    let pop = population_of(subject_with_obs(1, vec![100.0, 200.0, 300.0]));
    let diags = check_model_data_warnings(&model, &pop, &model.default_params);
    assert!(
        !diags.iter().any(|d| d.code == "W_ADDITIVE_INIT_SCALE"),
        "a data-scaled additive init must not warn"
    );
}

/// #847 (Copilot review): `ErrorSpec::Selected` dispatch keys are covariate
/// **branch indices**, not CMTs — the warning must label them `endpoint={k}`,
/// not `CMT={k}`. A single-branch selector routes every observation to key 0.
#[test]
fn additive_init_scale_selected_labels_endpoint_not_cmt() {
    let mut model = combined_endpoint_model();
    model.error_spec = ErrorSpec::Selected {
        selector: crate::types::ErrorSelector {
            eval: Box::new(|_cov| 0), // one branch → key 0 for every obs
            branch_labels: vec!["all".into()],
        },
        endpoints: HashMap::from([(
            0,
            crate::types::EndpointError {
                error_model: ErrorModel::Combined,
                sigma_idx: vec![0, 1],
            },
        )]),
    };
    let pop = population_of(subject_with_obs(1, vec![100.0, 200.0, 300.0]));
    let diags = check_model_data_warnings(&model, &pop, &model.default_params);
    let d = diags
        .iter()
        .find(|d| d.code == "W_ADDITIVE_INIT_SCALE")
        .expect("negligible additive init on a Selected combined endpoint must warn");
    assert!(
        d.message.contains("endpoint=0"),
        "Selected key must be labelled endpoint=, got: {}",
        d.message
    );
    assert!(
        !d.message.contains("CMT="),
        "Selected key must not be mislabelled CMT=, got: {}",
        d.message
    );
}

/// #3271: an observation with no occasion label reports κ = 0, as `predict_iov` predicts
/// it, even when a dose row's `OCC = 0` gives the subject an occasion-0 group with κ = ln 2.
/// Regression: the per-observation κ read occasion 0's (CL = 20, not 10).
#[test]
fn unlabelled_observation_reports_kappa_zero_beside_an_occasion_zero_dose() {
    let derived_exprs = vec![DerivedExprSpec {
        name: "CL_OUT".into(),
        kind: DerivedKind::PerRow {
            eval: Box::new(|ctx: &DerivedContext| {
                ctx.indiv_params.get("CL").copied().unwrap_or(f64::NAN)
            }),
        },
        uses_compartments: false,
        dense_prediction: false,
    }];
    let model = minimal_iov_model(derived_exprs);
    let mut subject = two_occasion_subject();
    subject.occasions.clear();
    subject.doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    subject.dose_occasions = vec![0];
    let layout = crate::stats::stacked_layout::StackedLayout::of(&model, &subject);
    assert_eq!(layout.group_of(0), Some(0), "the dose row makes occasion 0 a group");
    let population = Population {
        subjects: vec![subject],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![DVector::from_vec(vec![2.0_f64.ln()])]];
    let mut subjects_results = vec![sr_iov(4)];

    compute_extra_output_columns(
        &model,
        &population,
        &population,
        &[],
        &kappas,
        &mut subjects_results,
        None,
    );

    let cl = &subjects_results[0].extra_columns[0].1;
    assert_eq!(cl.len(), 4);
    for (j, &v) in cl.iter().enumerate() {
        assert!((v - 10.0).abs() < 1e-9, "CL_OUT[{j}]: unlabelled row is κ = 0 → 10, got {v}");
    }
}
