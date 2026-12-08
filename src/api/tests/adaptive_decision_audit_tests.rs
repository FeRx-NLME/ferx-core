//! C1, the decision audit (#947, epic #391 S6), on real runs: a declarative controller's
//! decisions, replayed from its rules on the signals its log recorded.
//!
//! Every test here passes on a correct engine, so each is a no-false-positive fixture for
//! the audit. Each names the controller defect that makes the run itself fail with the
//! audit's error (planted by hand in `sim/adaptive_control.rs` or the driver; the kill
//! list is in the PR), and the audit branch whose mutation makes the run fail on a
//! correct controller.
//!
//! The signal is a data column (`observe = SIG`), so each decision's reading is written
//! in the data and the rule sequence it drives is exact.
//!
//! Adaptive-dosing exception (AGENTS.md): no NONMEM. The oracles are hand-computed doses.

use super::adaptive::audit_decisions;
use super::*;
use crate::diagnostics::EngineError;
use crate::parser::model_parser::parse_full_model;
use crate::sim::adaptive::DecisionOutcome;
use crate::sim::adaptive_audit::DecisionAudit;
use crate::types::ParsedModel;
use crate::{ControllerCtx, DoseAction};
use std::io::Write;

/// A one-compartment bolus model, η on CL, additive error of variance `sigma`, with
/// `block` as its `[adaptive_dosing]`.
fn model(sigma: f64, block: &str) -> ParsedModel {
    parse_full_model(&format!(
        "[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 1.0, 500.0)
  omega ETA_CL ~ 0.09
  sigma ADD ~ {sigma}
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
[structural_model]
  ode(states=[CENT])
[odes]
  d/dt(CENT) = -(CL / V) * CENT
[scaling]
  y = CENT / V
[error_model]
  DV ~ additive(ADD)
[adaptive_dosing]
{block}"
    ))
    .expect("model parses")
}

/// Signal from the `SIG` column, start 100 within `[0, {hi}]`, bolus, decisions at `at`,
/// `extra` keys, then `rules`.
fn block(at: &str, hi: &str, extra: &str, rules: &[&str]) -> String {
    let rules: String = rules.iter().map(|r| format!("  when {r}\n")).collect();
    format!(
        "  observe = SIG
  at = {at}
  start_dose = 100
  route = bolus(cmt=1)
  dose_bounds = [0, {hi}]
{extra}{rules}"
    )
}

const AT4: &str = "[0, 24, 48, 72]";

/// One record per `times[i]` for each subject, with `SIG` the subject's `sig[i]` and `WT`
/// its weight.
fn pop(subjects: &[(&str, f64, &[f64])], times: &[f64]) -> Population {
    let mut s = String::from("ID,TIME,DV,AMT,EVID,CMT,MDV,SIG,WT\n");
    for (id, wt, sig) in subjects {
        for (t, x) in times.iter().zip(sig.iter()) {
            s.push_str(&format!("{id},{t},0,0,0,1,0,{x},{wt}\n"));
        }
    }
    let mut f = tempfile::NamedTempFile::new().expect("temp file");
    f.write_all(s.as_bytes()).expect("write csv");
    crate::read_nonmem_csv(f.path(), None, None).expect("data reads")
}

fn pop4(subjects: &[(&str, &[f64])]) -> Population {
    let s: Vec<(&str, f64, &[f64])> = subjects.iter().map(|&(id, sig)| (id, 70.0, sig)).collect();
    pop(&s, &[0.0, 24.0, 48.0, 72.0])
}

fn run(p: &ParsedModel, population: &Population) -> Result<AdaptiveSimulationResult, EngineError> {
    let spec = p.adaptive_dosing.as_ref().expect("block present");
    let opts = AdaptiveSimulateOptions { seed: Some(5), ..Default::default() };
    simulate_adaptive_from_spec(&p.model, population, &p.model.default_params, 1, spec, &opts)
}

fn ok(p: &ParsedModel, population: &Population) -> AdaptiveSimulationResult {
    run(p, population).unwrap_or_else(|e| panic!("a correct run passes the audit: {e}"))
}

/// Subject `id`'s dose amounts, in order.
fn doses(r: &AdaptiveSimulationResult, id: &str) -> Vec<f64> {
    r.ledger.iter().filter(|e| e.subject == id).map(|e| e.amt).collect()
}

/// Subject `id`'s decision outcomes, in order.
fn outcomes(r: &AdaptiveSimulationResult, id: &str) -> Vec<&'static str> {
    r.decisions.iter().filter(|d| d.subject == id).map(|d| d.outcome.label()).collect()
}

/// `confirm = 2` counts consecutive matches: a reading no rule matches resets the streak.
/// Subject `gap` breaches, reads in window, breaches again: two matches, never in a row,
/// so it never acts. Subject `run` breaches twice in a row and acts at decision 1.
///
/// Mutation (d), the two resets of the no-match arm deleted
/// (`AdaptiveController::decide`): `gap` acts at decision 2 (150), the audit's replay
/// does not, and the run fails with the audit's error; before C1 only #3475's unit test
/// saw it. `run` cannot see (d), since its matches are consecutive: the straddle is
/// asserted on both sides. Audit mutation: the replay's `(None, _) => None` arm made to
/// keep the streak reddens this test on the correct controller.
#[test]
fn a_reading_no_rule_matches_resets_the_confirm_streak() {
    let p = model(1.0, &block(AT4, "1000", "  confirm = 2\n", &["signal < 10 : increase 50%"]));
    let r = ok(&p, &pop4(&[("gap", &[5.0, 50.0, 5.0, 50.0]), ("run", &[5.0, 5.0, 50.0, 50.0])]));
    assert_eq!(doses(&r, "gap"), [100.0; 4], "two matches with a gap never act");
    assert_eq!(doses(&r, "run"), [100.0, 150.0, 150.0, 150.0], "two in a row act");
}

/// A rule that fires starts a fresh streak: four breaches in a row under `confirm = 2` act
/// at decisions 1 and 3, not at 1, 2 and 3.
///
/// Mutation (a), `self.streak = 0` after a fire deleted: decision 2 acts too (225) and the
/// run fails with the audit's error. Audit mutation: the replay's `armed = None` after a
/// fire deleted reddens this test on the correct controller.
#[test]
fn a_fired_rule_rebuilds_its_streak() {
    let p = model(1.0, &block(AT4, "1000", "  confirm = 2\n", &["signal < 10 : increase 50%"]));
    let r = ok(&p, &pop4(&[("1", &[5.0; 4])]));
    assert_eq!(doses(&r, "1"), [100.0, 150.0, 150.0, 225.0]);
}

/// Under `with_assay_error` the controller reads the assay draw and the log records it next
/// to the latent readout. With σ = 1 against a trough below 1, the draw falls on the other
/// side of the threshold from the latent value at some consulted decision: asserted, so the
/// fixture can see the defect below.
///
/// Mutation (b), the controller handed the latent readout while the log records the draw
/// (`signals.insert(m.name.clone(), latent)` in `ode_predictions_adaptive_impl`): at that
/// decision the controller and the replay choose differently and the run fails with the
/// audit's error. The frozen replay cannot see it: it replays the ledger the controller
/// wrote.
#[test]
fn the_audit_replays_the_assay_draw_the_controller_read() {
    let b = "  with_assay_error = true
  assay_cmt = 1
  at = every 24 from 0 to 240
  start_dose = 100
  route = bolus(cmt=1)
  dose_bounds = [0, 1000]
  when signal < 0.5 : increase 10%
";
    let p = model(1.0, b);
    let ids: Vec<String> = (1..=4).map(|i| i.to_string()).collect();
    let subjects: Vec<(&str, &[f64])> = ids.iter().map(|i| (i.as_str(), &[0.0][..])).collect();
    let r = ok(&p, &pop4(&subjects));
    let straddles = r
        .decisions
        .iter()
        .filter(|d| {
            let s = &d.observed_signals[0];
            assert!(s.value.is_finite() && s.latent.is_finite(), "{s:?}");
            (s.value < 0.5) != (s.latent < 0.5)
        })
        .count();
    assert!(straddles >= 3, "the draw must cross the threshold the latent value does not");
}

/// Level steps saturate at both ends of the ladder: subject `up` asks for a higher level at
/// every decision from the top rung, `down` for a lower one from the bottom.
///
/// Audit mutations: the replay's `.min(levels.len() - 1)` or `saturating_sub(1)` removed
/// (an index past the ladder, or an underflow) reddens this test.
#[test]
fn level_steps_saturate_at_both_ends_without_a_false_positive() {
    let extra = "  levels = [50, 100, 200]\n";
    let rules = ["signal < 10 : increase", "signal > 100 : decrease"];
    let p = model(1.0, &block(AT4, "1000", extra, &rules));
    let r = ok(&p, &pop4(&[("up", &[5.0; 4]), ("down", &[500.0; 4])]));
    assert_eq!(doses(&r, "up"), [200.0; 4]);
    assert_eq!(doses(&r, "down"), [50.0; 4]);
}

/// A percentage step is clamped to the bounds: `increase 100%` from 100 under a bound of
/// 300 gives 200, then 300 three times.
///
/// Audit mutation: the replay's `.clamp(lo, hi)` removed (400) reddens this test.
#[test]
fn percent_steps_clamp_at_the_bounds_without_a_false_positive() {
    let p = model(1.0, &block(AT4, "300", "", &["signal < 10 : increase 100%"]));
    let r = ok(&p, &pop4(&[("1", &[5.0; 4])]));
    assert_eq!(doses(&r, "1"), [200.0, 300.0, 300.0, 300.0]);
}

/// A `stop` ends the log: decision 1 stops, nothing is logged after it.
///
/// Audit mutation: the replay not recording the stop (`stopped_at = Some(k)` deleted)
/// expects the two remaining decisions and reddens this test.
#[test]
fn a_stop_ends_the_log_without_a_false_positive() {
    let p = model(1.0, &block(AT4, "1000", "", &["signal > 100 : stop"]));
    let r = ok(&p, &pop4(&[("1", &[5.0, 500.0, 5.0, 5.0])]));
    assert_eq!(outcomes(&r, "1"), ["dosed", "stop"]);
    assert_eq!(doses(&r, "1"), [100.0]);
}

/// The interval ladder `[24, 48]` from 24: the first decision lengthens to 48, so every
/// other point of the daily grid is not due, and each later lengthen is at the top rung
/// and changes nothing.
///
/// Audit mutations: the replay consulting every point (the due test dropped), or its rung
/// step's `.min(ladder.len() - 1)` removed, reddens this test.
#[test]
fn points_not_due_and_a_saturated_rung_without_a_false_positive() {
    let at = "every 24 from 0 to 144";
    let extra = "  intervals = [24, 48]\n  start_interval = 24\n";
    let p = model(1.0, &block(at, "1000", extra, &["signal < 10 : lengthen"]));
    let times: Vec<f64> = (0..=6).map(|k| 24.0 * k as f64).collect();
    let r = ok(&p, &pop(&[("1", 70.0, &[5.0; 7])], &times));
    let not_due = DecisionOutcome::NotDue.label();
    assert_eq!(outcomes(&r, "1"), ["dosed", not_due, "dosed", not_due, "dosed", not_due, "dosed"]);
    assert!(r.decisions.iter().all(|d| d.interval == Some(48.0)), "{:?}", r.decisions);
    assert_eq!(doses(&r, "1"), [100.0; 4]);
}

/// A correct run passes the audit silently, so the wiring is read off the test-only
/// record of audited subjects: a spec run is audited under `verify` (the default), from
/// its literal plan and from an oracle plan, and not without `verify`. The subject ids
/// are this test's own, so other tests' runs cannot touch them.
///
/// Mutations: the spec factory's plan arm returning no audit reddens the first
/// assertion, its oracle arm the second. Calling the audit outside `verify` reddens the
/// third.
#[test]
fn a_spec_run_is_audited_under_verify_and_only_then() {
    let p = model(1.0, &block(AT4, "1000", "", &["signal < 10 : increase 50%"]));
    let spec = p.adaptive_dosing.as_ref().expect("block present");
    let run = |id: &str, verify: bool| {
        let opts = AdaptiveSimulateOptions { seed: Some(5), verify, ..Default::default() };
        let population = pop4(&[(id, &[5.0; 4])]);
        simulate_adaptive_from_spec(&p.model, &population, &p.model.default_params, 1, spec, &opts)
            .unwrap_or_else(|e| panic!("a correct run: {e}"));
    };
    run("c1-wired-on", true);
    run("c1-wired-off", false);
    // A start dose read off the drawn CL: the subject is dosed from its oracle plan.
    let oracle = block(AT4, "1000", "  dose_knowledge = oracle\n", &["signal < 10 : increase 50%"])
        .replace("start_dose = 100", "start_dose = 4 * CL");
    let po = model(1.0, &oracle);
    let opts = AdaptiveSimulateOptions { seed: Some(5), ..Default::default() };
    let spec = po.adaptive_dosing.as_ref().expect("block present");
    let population = pop4(&[("c1-wired-oracle", &[5.0; 4])]);
    let r = simulate_adaptive_from_spec(
        &po.model,
        &population,
        &po.model.default_params,
        1,
        spec,
        &opts,
    )
    .unwrap_or_else(|e| panic!("a correct oracle run: {e}"));
    assert!(r.metrics.iter().all(|m| m.dose_oracle), "the oracle arm ran: {:?}", r.metrics);
    let audited = crate::sim::adaptive_audit::AUDITED_SUBJECTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert!(audited.iter().any(|s| s == "c1-wired-on"), "a verified spec run is audited");
    assert!(audited.iter().any(|s| s == "c1-wired-oracle"), "an oracle-plan run is audited");
    assert!(!audited.iter().any(|s| s == "c1-wired-off"), "an unverified run is not");
}

/// Each subject's dose plan (#944), here bounds of `2·WT`: the replay must run from the
/// subject's own plan. Subjects of WT 60 and 90 clamp at 120 and 180; subject 1 has its η
/// supplied, subject 2 drawn. The per-subject `[mixture]` oracle plan is the run in
/// `an_oracle_reads_the_mixture_class_the_subject_is_simulated_under`.
///
/// Audit mutation: the replay given another subject's plan (or the literal block's)
/// reddens this test.
#[test]
fn each_subject_is_replayed_from_its_own_plan() {
    let b = block(AT4, "2 * WT", "", &["signal < 10 : increase 50%"]);
    let p = model(1.0, &b);
    let population =
        pop(&[("1", 60.0, &[5.0; 4]), ("2", 90.0, &[5.0; 4])], &[0.0, 24.0, 48.0, 72.0]);
    let spec = p.adaptive_dosing.as_ref().expect("block present");
    let etas = crate::SuppliedEtas::from_table(
        vec!["1".to_string()],
        p.model.eta_names.clone(),
        vec![vec![0.3]],
    )
    .expect("η table");
    let inputs = crate::AdaptiveInputs::new(&p.model.default_params)
        .with_etas(&etas)
        .with_unmatched(crate::UnmatchedSubjects::Draw);
    let opts = AdaptiveSimulateOptions { seed: Some(5), ..Default::default() };
    let r = simulate_adaptive_from_spec_with_inputs(&p.model, &population, &inputs, 1, spec, &opts)
        .unwrap_or_else(|e| panic!("a correct run passes the audit: {e}"));
    assert_eq!(doses(&r, "1"), [120.0; 4]);
    assert_eq!(doses(&r, "2"), [150.0, 180.0, 180.0, 180.0]);
}

/// The run's error names the subject and replicate ahead of the audit's own message. A
/// correct run's log is tampered with (one dose amount) and audited as the run audits it.
/// Without an audit, as for a closure controller, the same tampered log passes: the audit
/// is skipped, not failed.
///
/// Mutations: the prefix dropped or naming another subject; the `None` arm made to fail.
#[test]
fn the_runs_error_names_the_subject_and_a_closure_controller_is_not_audited() {
    let p = model(1.0, &block(AT4, "1000", "", &["signal < 10 : increase 50%"]));
    let r = ok(&p, &pop4(&[("7", &[5.0; 4])]));
    let mut ledger = r.ledger.clone();
    ledger[1].amt = 200.0;
    let spec = p.adaptive_dosing.as_ref().expect("block present");
    let audit = DecisionAudit {
        spec,
        plan: std::sync::Arc::new(spec.literal_dose_plan().expect("numbers")),
    };
    let e = audit_decisions(Some(&audit), &spec.at, &r.decisions, &ledger, "7", "sim 1")
        .expect_err("a tampered amount");
    assert_eq!(e.code(), None, "an engine defect carries no `ferx check` code");
    assert_eq!(
        e.message(),
        "decision audit failed for subject '7' (sim 1): decision 1 at t=24: dose amt: the \
         controller logged 200, a replay of its rules on the logged signal gives 225"
    );
    audit_decisions(None, &spec.at, &r.decisions, &ledger, "7", "sim 1")
        .expect("no audit, no check");
}

/// A closure controller has no rules: a run of one that no rule set describes (a dose that
/// doubles each decision) passes with verification on.
///
/// Mutation: the programmatic factory handing over an audit (of any spec) reddens this.
#[test]
fn a_closure_controller_run_passes_unaudited() {
    let p = model(1.0, &block(AT4, "1000", "", &["signal < 10 : increase 50%"]));
    let population = pop4(&[("1", &[5.0; 4])]);
    let opts = AdaptiveSimulateOptions {
        seed: Some(5),
        decision_times: vec![0.0, 24.0, 48.0, 72.0],
        ..Default::default()
    };
    assert!(opts.verify);
    let make = || {
        let mut amt = 50.0;
        move |_: &ControllerCtx| {
            amt *= 2.0;
            vec![DoseAction::Bolus { amt, cmt: 1 }]
        }
    };
    let r = simulate_adaptive(&p.model, &population, &p.model.default_params, 1, make, &opts)
        .unwrap_or_else(|e| panic!("a closure run is not audited: {e}"));
    assert_eq!(doses(&r, "1"), [100.0, 200.0, 400.0, 800.0]);
}
