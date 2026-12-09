//! C2' (#947, epic #391 S6): each controller dose's bioavailability `F`, re-derived from
//! the PK its decision reads and bit-compared with the ledger's `f_applied`.
//!
//! The driver resolves one `F` per controller dose and writes it to both the dose it
//! integrates and the ledger; the frozen replay reads the ledger back. An `F` taken from
//! the wrong PK snapshot (mutation (e): `pk_params_flat` for `pk_readout` at the two
//! `reject_unsupported_dose_compartment` calls in `ode_predictions_adaptive_impl`)
//! therefore passed every verifier. With C2' the run itself fails.

use super::adaptive_sim_tests::{fixed_bolus, population, subj};
use super::*;
use crate::api::adaptive::verify_dose_f;
use crate::parser::model_parser::parse_model_string;
use crate::sim::adaptive::AdaptiveRun;
use std::collections::HashMap;

/// A one-compartment ODE whose `F` is `f_expr`. `kappa` adds `KAPPA_CL ~ kappa` on CL.
fn f_model(f_expr: &str, kappa: Option<&str>) -> String {
    format!(
        r#"
[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 1.0, 500.0)
  omega ETA_CL ~ 1e-10
  {k}
  sigma PROP ~ 0.04
[individual_parameters]
  CL = TVCL * exp(ETA_CL{kk})
  V  = TVV
  f  = {f_expr}
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = -(CL / V) * central
[scaling]
  y = central
[error_model]
  DV ~ proportional(PROP)
"#,
        k = kappa.map_or(String::new(), |v| format!("kappa KAPPA_CL ~ {v}")),
        kk = if kappa.is_some() { " + KAPPA_CL" } else { "" }
    )
}

/// Decisions at 0 and 24 sit on the observation records; 12 and 36 fall between them.
const DECISIONS: [f64; 4] = [0.0, 12.0, 24.0, 36.0];

/// Observations at 0 and 24 with `CRCL` `c0` then `c24`.
fn crcl_subject(id: &str, c0: f64, c24: f64) -> Subject {
    let mut s = subj(id, vec![0.0, 24.0], vec![]);
    let row = |c: f64| HashMap::from([("CRCL".to_string(), c)]);
    s.covariates = row(c0);
    s.obs_covariates = vec![row(c0), row(c24)];
    s
}

fn crcl_population(subjects: Vec<Subject>) -> Population {
    let mut pop = population(subjects);
    pop.covariate_names = vec!["CRCL".to_string()];
    pop
}

fn run(model: &CompiledModel, pop: &Population) -> AdaptiveSimulationResult {
    let opts = AdaptiveSimulateOptions {
        seed: Some(1),
        decision_times: DECISIONS.to_vec(),
        ..Default::default()
    };
    simulate_adaptive(model, pop, &model.default_params, 1, fixed_bolus, &opts)
        .unwrap_or_else(|e| panic!("the run must pass every verifier, C2' included: {e}"))
}

/// The ledger `F` of subject `id`'s dose at `t`.
fn f_at(res: &AdaptiveSimulationResult, id: &str, t: f64) -> f64 {
    res.ledger
        .iter()
        .find(|e| e.subject == id && e.time == t)
        .unwrap_or_else(|| panic!("no dose for '{id}' at t={t}"))
        .f_applied
}

/// Non-IOV, time-varying covariate on `F` (F = CRCL/200). Under mutation (e) the dose at
/// t=36 takes the t=0 baseline's F (0.5) instead of the record in force's (1.0), and the
/// run fails with C2''s error; before C2' it passed.
///
/// The second subject has a constant CRCL, so its baseline and decision F agree and (e)
/// cannot be seen there: the straddle is asserted on both sides.
#[test]
fn tv_covariate_dose_f_is_rederived_from_the_record_in_force() {
    let model = parse_model_string(&f_model("CRCL / 200.0", None)).expect("parse");
    let pop =
        crcl_population(vec![crcl_subject("tv", 100.0, 200.0), crcl_subject("c", 100.0, 100.0)]);
    let res = run(&model, &pop);
    // `tv`: the off-record decision at 36 reads the record at 24 (F = 1.0), and the t=0
    // baseline (what (e) applies) gives 0.5, so (e) is visible.
    assert_eq!(f_at(&res, "tv", 36.0), 1.0);
    assert_eq!(f_at(&res, "tv", 12.0), 0.5);
    // `c`: every decision's F equals the baseline's, so (e) is invisible here.
    for t in DECISIONS {
        assert_eq!(f_at(&res, "c", t), 0.5, "constant subject at t={t}");
    }
}

/// IOV, `F` reads κ (F = 0.3·exp(κ)). Under (e) a dose takes the baseline PK, whose κ is
/// zero (F = 0.3), not `decision_pk[g]`'s κ_g, and the run fails with C2''s error.
#[test]
fn iov_dose_f_on_kappa_is_rederived_from_decision_pk() {
    let model = parse_model_string(&f_model("0.3 * exp(KAPPA_CL)", Some("0.09"))).expect("parse");
    assert_eq!(model.n_kappa, 1);
    let pop = population(vec![subj("1", vec![0.0, 24.0], vec![])]);
    let res = run(&model, &pop);
    // The straddle: (e) is visible only where κ_g moves F off the baseline's 0.3.
    let moved = DECISIONS.iter().filter(|&&t| (f_at(&res, "1", t) - 0.3).abs() > 1e-3).count();
    assert!(moved >= 3, "κ must move F off 0.3 at most decisions: {:?}", res.ledger);
}

/// One rule for a decision's `TIME` on both arms (#3482): a decision reads `[individual_
/// parameters]` at its own `TIME`, with or without `[iov]`. `F = 1 + 0.01·TIME`, so each
/// dose's `F` is the closed form at its decision, and the IOV arm's bits equal the non-IOV
/// arm's (κ reaches only an unused `X`). The run passes every verifier, so C2' re-derives
/// the same `F` independently.
///
/// Before #3482 the non-IOV arm read the record in force's `TIME`: 1.06 at 12 and 1.30 at
/// 36. The straddle below asserts that the two clocks part at 12 and 36 and agree at 0 and
/// 24, so the test sees that rule.
#[test]
fn time_dependent_f_reads_the_decisions_time_on_both_arms() {
    use super::adaptive_sim_tests::{run_time_f, TIME_F_DECISIONS, TIME_F_OBS};
    let f = |time: f64| 1.0 + 0.01 * time;
    let mut arms: Vec<Vec<u64>> = Vec::new();
    for kappa in [false, true] {
        let (_, res) = run_time_f(kappa);
        let mut bits = Vec::new();
        for t in TIME_F_DECISIONS {
            let got = f_at(&res, "1", t);
            assert_eq!(got, f(t), "iov={kappa}: the decision at {t} reads TIME {t}");
            bits.push(got.to_bits());
        }
        arms.push(bits);
    }
    assert_eq!(arms[0], arms[1], "the non-IOV and IOV arms read one rule");
    // The straddle: the record in force at each decision (the last observation at or
    // before it), and whether its TIME gives another F.
    for (t, parts) in [(0.0, false), (12.0, true), (24.0, false), (36.0, true)] {
        let rec = *TIME_F_OBS.iter().rev().find(|&&o| o <= t).expect("a record at 0");
        assert_eq!(f(rec) != f(t), parts, "decision at {t}, record in force at {rec}");
    }
}

/// A decision before the subject's first record reads its own `TIME` too (#3482). The
/// first observation is at 6 and the decision at 2 has no record at or before it: F 1.02 on
/// both arms. Before #3482 the non-IOV arm read the t=0 snapshot there (F 1.00).
#[test]
fn time_dependent_f_before_the_first_record_reads_the_decisions_time() {
    let f = |time: f64| 1.0 + 0.01 * time;
    let mut arms: Vec<u64> = Vec::new();
    for kappa in [None, Some("0.09")] {
        let model = parse_model_string(&f_model("1.0 + 0.01 * TIME", kappa)).expect("parse");
        let pop = population(vec![subj("1", vec![6.0, 24.0], vec![])]);
        let opts = AdaptiveSimulateOptions {
            seed: Some(1),
            decision_times: vec![2.0, 12.0],
            ..Default::default()
        };
        let res = simulate_adaptive(&model, &pop, &model.default_params, 1, fixed_bolus, &opts)
            .unwrap_or_else(|e| panic!("the run must pass every verifier, C2' included: {e}"));
        let got = f_at(&res, "1", 2.0);
        assert_eq!(got, f(2.0), "iov={}: the decision at 2 reads TIME 2", kappa.is_some());
        arms.push(got.to_bits());
    }
    assert_eq!(arms[0], arms[1], "the non-IOV and IOV arms read one rule");
    // The straddle: the t=0 snapshot (the non-IOV rule before #3482) gives another F.
    assert_ne!(f(2.0), f(0.0));
}

/// The decision's `TIME` as written, not its engine time (#1969, #3482). An EVID=4 reset at
/// engine 48 restarts `TIME` at 0, so the engine and written clocks part after it:
///
/// - the decision at 48 sits on the reset row (written `TIME` 0; the #3510 tie): F 1.00,
/// - the one at 50 is past the reset (written 2): F 1.02,
/// - the one at 60 is past the base dose at engine 54 (written 12): F 1.12,
/// - the one at 72 sits on the observation at engine 72 (written 24): F 1.24.
///
/// Before #3482 the decisions at 50 and 60 read their record's `TIME` (0 and 6), giving
/// 1.00 and 1.06; the decision at 48 is the control, the same under both rules. Reading
/// engine time instead gives 1.48 … 1.72.
#[test]
fn time_dependent_f_reads_the_decisions_written_time_past_a_reset() {
    let model = parse_model_string(&f_model("1.0 + 0.01 * TIME", None)).expect("parse");
    let mut s =
        subj("1", vec![0.0, 24.0, 72.0], vec![DoseEvent::new(54.0, 1.0, 1, 0.0, false, 0.0)]);
    s.obs_raw_times = vec![0.0, 24.0, 24.0];
    s.reset_times = vec![48.0];
    s.reset_period_times = vec![(48.0, 0.0)];
    let opts = AdaptiveSimulateOptions {
        seed: Some(1),
        decision_times: vec![0.0, 24.0, 48.0, 50.0, 60.0, 72.0],
        ..Default::default()
    };
    let res = simulate_adaptive(
        &model,
        &population(vec![s]),
        &model.default_params,
        1,
        fixed_bolus,
        &opts,
    )
    .unwrap_or_else(|e| panic!("the run must pass every verifier, C2' included: {e}"));
    let f = |time: f64| 1.0 + 0.01 * time;
    // (decision, its written TIME, the written TIME of the record in force there).
    for (t, written, record) in
        [(48.0, 0.0, 0.0), (50.0, 2.0, 0.0), (60.0, 12.0, 6.0), (72.0, 24.0, 24.0)]
    {
        assert_eq!(f_at(&res, "1", t), f(written), "decision at {t}");
        // The straddle: the engine clock gives another F at every one.
        assert_ne!(f(written), f(t), "decision at {t}");
        // The record's TIME (the rule before #3482) parts only between records.
        assert_eq!(f(written) != f(record), t == 50.0 || t == 60.0, "decision at {t}");
    }
}

/// No false positive on a `[mixture]` model whose `F` depends on the class (#947 audit 3
/// row 8). The check runs inside the subject's class scope, where `MIXNUM` is the class
/// drawn; run outside it, a class-2 subject's F is re-derived under the wrong class.
#[test]
fn class_dependent_f_on_a_mixture_without_a_false_positive() {
    let src = r#"
[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 1.0, 500.0)
  theta MIXL(0.0, -5.0, 5.0)
  omega ETA_CL ~ 1e-10
  sigma PROP ~ 0.04
[mixture]
  nsub = 2
  logit(1) = MIXL
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  f  = if (MIXNUM == 1) 0.4 else 0.8
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = -(CL / V) * central
[scaling]
  y = central
[error_model]
  DV ~ proportional(PROP)
"#;
    let model = parse_model_string(src).expect("parse");
    let ids: Vec<String> = (1..=8).map(|i| i.to_string()).collect();
    let pop = population(ids.iter().map(|id| subj(id, vec![0.0, 24.0], vec![])).collect());
    let res = run(&model, &pop);
    let mut seen = [false; 2];
    for id in &ids {
        let class = res
            .trajectories
            .iter()
            .find(|r| &r.id == id)
            .and_then(|r| r.mixnum)
            .expect("a mixture row carries its class");
        seen[class - 1] = true;
        let want = if class == 1 { 0.4 } else { 0.8 };
        for t in DECISIONS {
            assert_eq!(f_at(&res, id, t), want, "subject {id} (class {class}) at t={t}");
        }
    }
    assert_eq!(seen, [true, true], "both classes must be drawn, or the class cannot matter");
}

/// No false positive with a supplied η (#1594): the check reads `eta_slice`, which is the
/// supplied η, and `F` reads it.
///
/// A smoke test, not a mutation-backed guard (#3486 review r1 row 6): `eta_slice` is the
/// only η at the call site, so no edit to the check's η alone can redden it today. It
/// guards a future split of the η the driver and the check read.
#[test]
fn supplied_eta_on_f_without_a_false_positive() {
    let model = parse_model_string(&f_model("CRCL / 200.0 * exp(ETA_CL)", None)).expect("parse");
    let pop = crcl_population(vec![crcl_subject("1", 100.0, 200.0)]);
    let etas = crate::SuppliedEtas::from_table(
        vec!["1".to_string()],
        vec!["ETA_CL".to_string()],
        vec![vec![0.4]],
    )
    .expect("η table");
    let inputs = crate::AdaptiveInputs::new(&model.default_params).with_etas(&etas);
    let opts = AdaptiveSimulateOptions {
        seed: Some(1),
        decision_times: DECISIONS.to_vec(),
        ..Default::default()
    };
    let res = simulate_adaptive_with_inputs(&model, &pop, &inputs, 1, fixed_bolus, &opts)
        .unwrap_or_else(|e| panic!("supplied η must pass C2': {e}"));
    assert_eq!(f_at(&res, "1", 36.0), 0.4_f64.exp());
}

/// `verify_dose_f` itself, on the ledger and log of a real run of the TV fixture, with the
/// PK each decision reads written out by hand: the record in force's row (CRCL 100 at 0 and
/// 12, 200 at 24 and 36). Pins the error text in full and the `n_dosed` count check.
#[test]
fn verify_dose_f_names_the_decision_the_compartment_and_both_f() {
    let model = parse_model_string(&f_model("CRCL / 200.0", None)).expect("parse");
    let pop = crcl_population(vec![crcl_subject("1", 100.0, 200.0)]);
    let res = run(&model, &pop);
    let ode = model.ode_spec.as_ref().expect("an ODE model");
    let theta = &model.default_params.theta;
    let read_pk: Vec<PkParams> = [100.0, 100.0, 200.0, 200.0]
        .iter()
        .map(|&c| {
            let cov = HashMap::from([("CRCL".to_string(), c)]);
            (model.pk_param_fn)(theta, &[0.0], &cov, 0.0)
        })
        .collect();
    let adaptive_run = |ledger: Vec<_>| AdaptiveRun {
        predictions: vec![],
        ledger,
        decisions: res.decisions.clone(),
    };
    verify_dose_f(ode, &read_pk, &adaptive_run(res.ledger.clone())).expect("the real run passes");

    // Mutation (e)'s footprint: the dose at 36 carries the t=0 baseline's F.
    let mut ledger = res.ledger.clone();
    ledger[3].f_applied = 0.5;
    let err = verify_dose_f(ode, &read_pk, &adaptive_run(ledger)).expect_err("a wrong F fails");
    assert_eq!(
        err,
        "decision 3 at t=36: the dose into compartment 1 applied F = 0.5, but the PK this \
         decision reads gives F = 1. The applied F came from another PK snapshot, and the \
         frozen replay reuses it, so only this check sees it (#947)."
    );

    // A ledger row written twice (#3486 review r1 row 3): the count's other direction.
    let mut ledger = res.ledger.clone();
    ledger.push(ledger[2].clone());
    let err = verify_dose_f(ode, &read_pk, &adaptive_run(ledger)).expect_err("a twin row fails");
    assert_eq!(
        err,
        "decision 2 at t=24 logged 1 dose(s) but the dose ledger holds 2 row(s) for it (#947)."
    );

    // A row naming a decision past the schedule is the run's error, not a panic (row 7).
    let mut ledger = res.ledger.clone();
    ledger[3].decision_idx = 4;
    let err = verify_dose_f(ode, &read_pk, &adaptive_run(ledger)).expect_err("out of range");
    assert_eq!(
        err,
        "the dose at t=36 names decision 4, but the run has 4 decision time(s) (#947)."
    );

    // A dose integrated without its ledger row.
    let mut ledger = res.ledger.clone();
    ledger.remove(2);
    let err = verify_dose_f(ode, &read_pk, &adaptive_run(ledger)).expect_err("a lost row fails");
    assert_eq!(
        err,
        "decision 2 at t=24 logged 1 dose(s) but the dose ledger holds 0 row(s) for it (#947)."
    );
}
