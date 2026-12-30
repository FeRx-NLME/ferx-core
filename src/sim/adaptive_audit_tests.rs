//! C1 on hand-written logs: one correct log that the replay accepts, then one tampered
//! field per test, each asserting the whole message, so deleting a clause of it, or
//! swapping the logged and replayed values, reddens the test that reaches it.
//!
//! The state machine itself is exercised on real runs, where the controller produced the
//! log (`api/tests/adaptive_decision_audit_tests.rs`).

use super::*;
use crate::sim::adaptive::{AdaptiveRule, Comparison, ObserveMode, ObservedSignal};
use ferx_model::internal::AdaptiveDosingSpecInternal;

/// `when signal < 10 : increase 25%` (confirm 1), start 100 within `[0, 1000]`, on
/// `route`.
fn spec(route: AdaptiveRoute) -> AdaptiveDosingSpec {
    let rule = AdaptiveRule {
        op: Comparison::Lt,
        threshold: 10.0,
        action: AdaptiveAction::Increase(DoseStep::Percent(25.0)),
        interval: None,
    };
    AdaptiveDosingSpec {
        observe: Some("central".to_string()),
        observe_declared_covariates: Vec::new(),
        with_assay_error: false,
        assay_cmt: None,
        at: vec![0.0, 24.0, 48.0],
        start_dose: 100.0.into(),
        route,
        dose_bounds: (0.0.into(), 1000.0.into()),
        confirm: 1,
        levels: None,
        target_window: None,
        auc_target: None,
        reference: None,
        round_to: None,
        dose_knowledge: Default::default(),
        decision_covariates: Default::default(),
        rules: vec![rule],
        intervals: None,
        start_interval: None,
    }
}

fn plan(s: &AdaptiveDosingSpec) -> SubjectDosePlan {
    s.literal_dose_plan().expect("a block of numbers")
}

fn entry(k: usize, signal: f64, outcome: DecisionOutcome) -> DecisionLogEntry {
    DecisionLogEntry {
        subject: "1".to_string(),
        draw: 0,
        sim: 0,
        rep: 0,
        decision_idx: k,
        time: 24.0 * k as f64,
        observed_signals: vec![ObservedSignal {
            name: ADAPTIVE_SIGNAL.to_string(),
            value: signal,
            latent: signal,
            mode: ObserveMode::Ipred,
        }],
        outcome,
        interval: None,
    }
}

/// A real ledger row: `DoseLedgerEntry` is `#[non_exhaustive]` across the ferx-model
/// boundary (#3041), so this module cannot write one as a literal. It takes the first row
/// of a one-subject run, once, and `row` overwrites every field the audit reads.
fn template_row() -> DoseLedgerEntry {
    static ROW: std::sync::OnceLock<DoseLedgerEntry> = std::sync::OnceLock::new();
    ROW.get_or_init(|| {
        let p = crate::parser::model_parser::parse_full_model(
            "[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 1.0, 500.0)
  omega ETA_CL ~ 0.09
  sigma ADD ~ 1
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
  observe = SIG
  at = [0]
  start_dose = 100
  route = bolus(cmt=1)
  dose_bounds = [0, 1000]
  when signal < 10 : increase 25%
",
        )
        .expect("model parses");
        let mut f = tempfile::NamedTempFile::new().expect("temp file");
        std::io::Write::write_all(&mut f, b"ID,TIME,DV,AMT,EVID,CMT,MDV,SIG\n1,0,0,0,0,1,0,5\n")
            .expect("write csv");
        let population = crate::read_nonmem_csv(f.path(), None, None).expect("data reads");
        let spec = p.adaptive_dosing.as_ref().expect("block present");
        let opts = crate::AdaptiveSimulateOptions { seed: Some(1), ..Default::default() };
        let r = crate::simulate_adaptive_from_spec(
            &p.model,
            &population,
            &p.model.default_params,
            1,
            spec,
            &opts,
        )
        .expect("the template run");
        r.ledger[0].clone()
    })
    .clone()
}

fn row(dose_idx: usize, k: usize, amt: f64, rate: f64) -> DoseLedgerEntry {
    let mut r = template_row();
    r.dose_idx = dose_idx;
    r.time = 24.0 * k as f64;
    r.amt = amt;
    r.cmt = 1;
    r.rate = rate;
    r.decision_idx = k;
    r
}

const DOSED: DecisionOutcome = DecisionOutcome::Dosed { n: 1 };

/// Signals 5, 50, 5: the rule fires (125), nothing matches (125 re-issued), it fires
/// again (156.25). Every value is exact in binary, so the log is written as numbers.
fn bolus_log() -> (Vec<DecisionLogEntry>, Vec<DoseLedgerEntry>) {
    let decisions = vec![entry(0, 5.0, DOSED), entry(1, 50.0, DOSED), entry(2, 5.0, DOSED)];
    let ledger = vec![row(0, 0, 125.0, 0.0), row(1, 1, 125.0, 0.0), row(2, 2, 156.25, 0.0)];
    (decisions, ledger)
}

fn audit(
    s: &AdaptiveDosingSpec, decisions: &[DecisionLogEntry], ledger: &[DoseLedgerEntry],
) -> Result<(), String> {
    DecisionAudit { spec: s, plan: Arc::new(plan(s)) }.check(&s.at, decisions, ledger)
}

fn bolus_spec() -> AdaptiveDosingSpec {
    spec(AdaptiveRoute::Bolus { cmt: 1 })
}

/// The base of every tamper below: a log the controller would write passes.
#[test]
fn the_controllers_own_log_passes() {
    let (d, l) = bolus_log();
    audit(&bolus_spec(), &d, &l).expect("the correct log");
}

#[test]
fn a_wrong_amount_names_decision_dose_and_both_values() {
    let (d, mut l) = bolus_log();
    l[2].amt = 150.0;
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "decision 2 at t=48: dose amt: the controller logged 150, a replay of its rules on \
         the logged signal gives 156.25"
    );
}

/// An amount one ulp off: the comparison is on bits, not a tolerance.
#[test]
fn an_amount_one_ulp_off_is_caught() {
    let (d, mut l) = bolus_log();
    l[2].amt = f64::from_bits(156.25f64.to_bits() + 1);
    let e = audit(&bolus_spec(), &d, &l).unwrap_err();
    assert!(
        e.starts_with("decision 2 at t=48: dose amt: the controller logged 156.25000000000003"),
        "{e}"
    );
}

#[test]
fn a_wrong_compartment_is_caught() {
    let (d, mut l) = bolus_log();
    l[0].cmt = 2;
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "decision 0 at t=0: dose cmt: the controller logged 2, a replay of its rules on the \
         logged signal gives 1"
    );
}

/// An infusion's rate is `dose / over` (125 / 2 = 62.5); a log with the rate of the
/// previous dose is caught.
#[test]
fn an_infusion_rate_is_the_dose_over_its_duration() {
    let s = spec(AdaptiveRoute::Infuse { cmt: 1, over: 2.0 });
    let (d, mut l) = bolus_log();
    for (r, rate) in l.iter_mut().zip([62.5, 62.5, 78.125]) {
        r.rate = rate;
    }
    audit(&s, &d, &l).expect("rates are dose / over");
    l[2].rate = 62.5;
    assert_eq!(
        audit(&s, &d, &l).unwrap_err(),
        "decision 2 at t=48: dose rate: the controller logged 62.5, a replay of its rules on \
         the logged signal gives 78.125"
    );
}

#[test]
fn a_wrong_outcome_is_caught() {
    let (mut d, l) = bolus_log();
    d[1].outcome = DecisionOutcome::Hold;
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "decision 1 at t=24: outcome: the controller logged hold, a replay of its rules on the \
         logged signal gives dosed"
    );
}

/// The outcome's label agrees and its count does not.
#[test]
fn a_wrong_dose_count_is_caught() {
    let (mut d, l) = bolus_log();
    d[1].outcome = DecisionOutcome::Dosed { n: 2 };
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "decision 1 at t=24: doses: the controller logged 2, a replay of its rules on the \
         logged signal gives 1"
    );
}

/// The log says one dose and the ledger holds none for that decision.
#[test]
fn a_missing_ledger_row_is_caught() {
    let (d, mut l) = bolus_log();
    l.remove(1);
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "decision 1 at t=24: ledger rows: the controller logged 0, a replay of its rules on the \
         logged signal gives 1"
    );
}

#[test]
fn a_wrong_interval_is_caught() {
    let (mut d, l) = bolus_log();
    d[0].interval = Some(24.0);
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "decision 0 at t=0: interval: the controller logged 24, a replay of its rules on the \
         logged signal gives none"
    );
}

#[test]
fn a_misnumbered_decision_is_caught() {
    let (mut d, l) = bolus_log();
    d[1].decision_idx = 5;
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "decision 1 at t=24 is logged as decision 5"
    );
}

/// The due test reads `d.time`, so a decision logged off the block's `at` grid is caught
/// before it is replayed.
#[test]
fn a_decision_logged_off_the_schedule_is_caught() {
    let (mut d, l) = bolus_log();
    d[1].time = 25.0;
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "decision 1 at t=25 is logged off the schedule, which places it at t=24"
    );
}

#[test]
fn a_decision_beyond_the_schedule_is_caught() {
    let (mut d, mut l) = bolus_log();
    d.push(entry(3, 50.0, DOSED));
    l.push(row(3, 3, 156.25, 0.0));
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "decision 3 at t=72 is logged beyond the schedule's 3 decisions"
    );
}

#[test]
fn a_dose_stamped_off_its_decision_is_caught() {
    let (d, mut l) = bolus_log();
    l[1].time = 30.0;
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "decision 1 at t=24: dose time: the controller logged 30, a replay of its rules on \
         the logged signal gives 24"
    );
}

#[test]
fn a_decision_without_the_signal_is_caught() {
    let (mut d, l) = bolus_log();
    d[0].observed_signals.clear();
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "decision 0 at t=0 logs no `signal` reading"
    );
}

/// The rule `signal < 10 : stop`: the first decision stops, so a second is refused, and
/// the log may end there, short of the grid.
#[test]
fn a_decision_after_the_stop_is_caught() {
    let mut s = bolus_spec();
    s.rules[0].action = AdaptiveAction::Stop;
    let stopped = [entry(0, 5.0, DecisionOutcome::Stop { dosed: 0 })];
    audit(&s, &stopped, &[]).expect("a log ending at its stop");
    let after = [stopped[0].clone(), entry(1, 50.0, DOSED)];
    assert_eq!(
        audit(&s, &after, &[row(0, 1, 100.0, 0.0)]).unwrap_err(),
        "decision 1 at t=24 is logged after the stop at decision 0"
    );
}

#[test]
fn a_log_ending_short_of_the_grid_without_a_stop_is_caught() {
    let (mut d, mut l) = bolus_log();
    d.pop();
    l.pop();
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "the log ends after 2 of 3 decisions without a stop"
    );
}

#[test]
fn a_ledger_row_no_decision_issued_is_caught() {
    let (d, mut l) = bolus_log();
    let mut stray = row(3, 2, 156.25, 0.0);
    stray.decision_idx = 7;
    l.push(stray);
    assert_eq!(
        audit(&bolus_spec(), &d, &l).unwrap_err(),
        "ledger row 3 names decision 7, which no logged decision issued"
    );
}
