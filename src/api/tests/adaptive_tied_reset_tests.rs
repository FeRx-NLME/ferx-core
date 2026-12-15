//! A decision at or after a tied reset's written `TIME` moves with the rows after it (#3470).
//!
//! The reader runs an EVID=3/4 reset written at the `TIME` of the record before it 1e-10 h
//! after that record (`RESET_TIE_GAP`), and every later row with it. Decision times are on
//! the engine clock, so `run_adaptive_population` moves a decision at or after the reset's
//! written `TIME` by the same shift: at the reset's `TIME` it runs at the reset's engine
//! time, where the driver applies the reset first, and later it runs with the rows written
//! at its `TIME`. The ledger and decision log report it at the written time.
//!
//! Every fixture is read through `read_nonmem_csv`, because the gap is the reader's: an
//! in-memory subject carries no written times, so its two clocks agree by construction.
//! Each test asserts its own premise (where the reader put the reset) first, so a reader
//! change fails as a premise. Before #3470 the reader moved a tied reset past the latest
//! event, a running infusion's end included, and `W_ADAPTIVE_DECISION_BEFORE_MOVED_RESET`
//! (#2559) told the user to shift the decision; this mapping leaves that warning nothing to
//! flag, so it is gone.
use super::*;
use crate::parser::model_parser::parse_model_string;
use crate::sim::adaptive::{ControllerCtx, DoseAction};
#[allow(unused_imports)]
use ferx_model::internal::*;
use std::sync::{Arc, Mutex};

/// `ODE_5` (`CL = 5`, `V = 50`) at η = 0, so the trajectory, and every bound on it, does not
/// hang on a draw: since #947 each subject's η is keyed by its ID, which re-drew this one.
fn model() -> CompiledModel {
    let src = crate::test_models::ODE_5.replace("omega ETA_CL ~ 0.09", "omega ETA_CL ~ 0.0");
    assert_ne!(src, crate::test_models::ODE_5, "ODE_5's omega line moved");
    parse_model_string(&src).expect("parse ODE model")
}

const HEADER: &str = "ID,TIME,DV,EVID,AMT,CMT,MDV,RATE,II,ADDL\n";

/// The engine time of a reset tied at 18: `RESET_TIE_GAP` after it.
const TIED_18: f64 = 18.0 + 1e-10;

/// 600 into central at rate 20 from 0 (running to 30), an observation at 18, then EVID=3
/// at 18: the reset ties with the observation and runs at `TIED_18`, cutting the infusion.
/// With `cotimed = false` the observation is left out, and the reset follows every record
/// and stays at 18 (#1609).
fn infusion_rows(cotimed: bool) -> String {
    let tie = if cotimed { "1,18,0,0,0,1,0,0,0,0\n" } else { "" };
    format!(
        "1,0,0,1,600,1,1,20,0,0
1,6,0,0,0,1,0,0,0,0
1,12,0,0,0,1,0,0,0,0
{tie}1,18,0,3,0,1,1,0,0,0
1,20,0,0,0,1,0,0,0,0
1,30,0,0,0,1,0,0,0,0
1,42,0,0,0,1,0,0,0,0
"
    )
}

/// A restarting period: `TIME` goes back to 0 at the reset, so the reader moves the reset
/// to 25 (past the last record at 24) and the second period's rows with it.
const RESTART_CSV: &str = "1,0,0,1,100,1,1,0,0,0
1,6,0,0,0,1,0,0,0,0
1,24,0,0,0,1,0,0,0,0
1,0,0,3,0,1,1,0,0,0
1,0,0,1,100,1,1,0,0,0
1,6,0,0,0,1,0,0,0,0
";

/// Period 1 at 0–24, a restart at `TIME` 0 (engine 25), then 600 @ 20 from written 0
/// (engine 25 to 55), an observation and a tied EVID=3 at written 30 (engine 55 + gap).
/// Written 30 is above every period-1 `TIME`, so it passes the in-order test, but after a
/// restart the user writes decisions on the engine clock: 40 is period-2 written 15.
const RESET_AFTER_RESTART_CSV: &str = "1,0,0,1,100,1,1,0,0,0
1,6,0,0,0,1,0,0,0,0
1,24,0,0,0,1,0,0,0,0
1,0,0,3,0,1,1,0,0,0
1,0,0,1,600,1,1,20,0,0
1,6,0,0,0,1,0,0,0,0
1,30,0,0,0,1,0,0,0,0
1,30,0,3,0,1,1,0,0,0
1,36,0,0,0,1,0,0,0,0
";

fn read(rows: &str) -> Population {
    let mut f = tempfile::NamedTempFile::new().unwrap();
    std::io::Write::write_all(&mut f, format!("{HEADER}{rows}").as_bytes()).unwrap();
    crate::io::datareader::read_nonmem_csv(f.path(), None, None).unwrap()
}

fn options(decisions: &[f64]) -> AdaptiveSimulateOptions {
    AdaptiveSimulateOptions {
        seed: Some(11),
        decision_times: decisions.to_vec(),
        ..Default::default()
    }
}

/// The premise of every fixture: where the reader put each reset, and the written `TIME`
/// it kept for it.
fn assert_resets(pop: &Population, engine: &[f64], written: &[f64], label: &str) {
    let s = &pop.subjects[0];
    assert_eq!(s.reset_times, engine, "{label}: engine reset times");
    let got: Vec<f64> = s.reset_times.iter().map(|&t| s.param_time_at(t)).collect();
    assert_eq!(got, written, "{label}: written reset times");
}

/// A run whose controller gives a 100 bolus at every decision. Returns the result and the
/// clock `ControllerCtx::t` showed at each decision.
fn bolus_at_each_decision(
    pop: &Population, decisions: &[f64],
) -> (AdaptiveSimulationResult, Vec<f64>) {
    let m = model();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let make = || {
        let seen = Arc::clone(&seen);
        move |c: &ControllerCtx| {
            seen.lock().unwrap().push(c.t);
            vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }]
        }
    };
    let res = simulate_adaptive(&m, pop, &m.default_params, 1, make, &options(decisions))
        .expect("the run completes and passes the frozen-replay verifier");
    let seen = seen.lock().unwrap().clone();
    (res, seen)
}

fn ipred_at(res: &AdaptiveSimulationResult, t: f64) -> f64 {
    let r = res.trajectories.iter().find(|r| r.time == t).expect("row");
    assert!(r.ipred.is_finite(), "t={t}: {}", r.ipred);
    r.ipred
}

#[test]
fn a_dose_decided_at_a_tied_reset_runs_after_it() {
    // The bolus decided at 18 runs at the reset's engine time, after the reset, so it is
    // in the body at 20. Run before the reset it would be wiped with the infusion, and 20
    // would read 0. The tied observation at 18 reads the running infusion, pre-reset.
    let pop = read(&infusion_rows(true));
    assert_resets(&pop, &[TIED_18], &[18.0], "tied");
    let (res, seen) = bolus_at_each_decision(&pop, &[18.0]);
    assert_eq!(seen, vec![TIED_18], "the controller runs at the reset's engine time");
    assert!(
        ipred_at(&res, 18.0) > 100.0,
        "the trough reads the infusion: {}",
        ipred_at(&res, 18.0)
    );
    assert!(ipred_at(&res, 20.0) > 50.0, "the bolus survives: {}", ipred_at(&res, 20.0));
    // The ledger and the decision log report the written decision time, not the engine one.
    let dosed: Vec<f64> = res.ledger.iter().map(|e| e.time).collect();
    let decided: Vec<f64> = res.decisions.iter().map(|d| d.time).collect();
    assert_eq!((dosed, decided), (vec![18.0], vec![18.0]));
}

#[test]
fn a_decision_before_the_written_reset_is_not_moved() {
    // 17.9 is before the reset on both clocks: its bolus runs at 17.9 and the reset wipes
    // it with the infusion, so 20 reads 0.
    let pop = read(&infusion_rows(true));
    assert_resets(&pop, &[TIED_18], &[18.0], "tied");
    let (res, seen) = bolus_at_each_decision(&pop, &[17.9]);
    assert_eq!(seen, vec![17.9]);
    assert_eq!(ipred_at(&res, 20.0), 0.0, "the reset wipes a dose decided before it");
    assert_eq!(res.ledger.iter().map(|e| e.time).collect::<Vec<_>>(), vec![17.9]);
}

#[test]
fn a_reset_after_every_record_maps_nothing() {
    // #1609: without the tied observation the reset stays at 18 exactly, and a decision at
    // 18 runs at 18, after the reset at the same break.
    let pop = read(&infusion_rows(false));
    assert_resets(&pop, &[18.0], &[18.0], "in order");
    let (res, seen) = bolus_at_each_decision(&pop, &[18.0]);
    assert_eq!(seen, vec![18.0]);
    assert!(ipred_at(&res, 20.0) > 50.0, "the bolus survives: {}", ipred_at(&res, 20.0));
}

#[test]
fn a_restarting_period_is_not_mapped() {
    // The reset is moved (0 → 25), and decision 6 lies after it on the written clock and
    // before it on the engine clock, so the side test alone would move it to 25. It is a
    // restart, though: `TIME` 6 exists in both periods, and decisions are engine times.
    let pop = read(RESTART_CSV);
    assert_resets(&pop, &[25.0], &[0.0], "restart");
    let (_, seen) = bolus_at_each_decision(&pop, &[6.0, 31.0]);
    assert_eq!(seen, vec![6.0, 31.0]);
}

#[test]
fn a_reset_after_a_restart_is_not_mapped() {
    // #2595 review r1, row 1: after a restart no reset's written `TIME` is on the decision
    // clock. 40 is after the tied reset's written 30 and before its engine time, so the
    // side test alone would move it; it is period-2 written 15, before that reset as meant.
    let pop = read(RESET_AFTER_RESTART_CSV);
    let tie = pop.subjects[0].reset_times[1];
    assert_resets(&pop, &[25.0, tie], &[0.0, 30.0], "reset after a restart");
    assert!(tie > 55.0 && tie - 55.0 < 1e-9, "premise: the tie runs just after 55: {tie}");
    let d = 40.0;
    assert!(d >= 30.0 && d < tie, "premise: the side test straddles the second reset");
    let (_, seen) = bolus_at_each_decision(&pop, &[25.0, d]);
    assert_eq!(seen, vec![25.0, d]);
}

#[test]
fn a_tie_before_a_restart_moves_only_the_decisions_before_the_restart() {
    // A tie at 6, then a restart (`TIME` back to 0, engine 25 + δ). 10 is written in the
    // first period and moves with its rows; 30 is past the restart, so it is an engine time
    // and stays. Without the restart cut-off it would take the tie's shift too.
    let pop = read(
        "1,0,0,1,100,1,1,0,0,0
1,6,0,0,0,1,0,0,0,0
1,6,0,3,0,1,1,0,0,0
1,24,0,0,0,1,0,0,0,0
1,0,0,3,0,1,1,0,0,0
1,0,0,1,100,1,1,0,0,0
1,6,0,0,0,1,0,0,0,0
",
    );
    let resets = pop.subjects[0].reset_times.clone();
    let shift = resets[0] - 6.0;
    assert!(shift > 0.0 && shift < 2e-10, "premise: the tie at 6 shifts {shift:e}");
    assert!(resets[1] > 25.0 && resets[1] < 25.0 + 1e-9, "premise: restart at 25: {resets:?}");
    let (res, seen) = bolus_at_each_decision(&pop, &[10.0, 30.0]);
    assert_eq!(seen, vec![10.0 + shift, 30.0]);
    assert_eq!(res.ledger.iter().map(|e| e.time).collect::<Vec<_>>(), vec![10.0, 30.0]);
}

/// Two ties, at 18 and 30, with `WT` changing at 24 and 36; with `tied = false` the
/// observations at 18 and 30 are written at 17 and 29, so neither reset ties and nothing
/// moves. Every row after a tie runs its shift later, so a decision at 24 or 36 has to move
/// with them to read the row written there.
fn covariate_rows(tied: bool) -> String {
    let (a, b) = if tied { (18, 30) } else { (17, 29) };
    format!(
        "ID,TIME,DV,EVID,AMT,CMT,MDV,RATE,II,ADDL,WT
1,0,0,1,100,1,1,0,0,0,70
1,6,0,0,0,1,0,0,0,0,70
1,{a},0,0,0,1,0,0,0,0,70
1,18,0,3,0,1,1,0,0,0,70
1,20,0,1,100,1,1,0,0,0,70
1,24,0,0,0,1,0,0,0,0,90
1,{b},0,0,0,1,0,0,0,0,90
1,30,0,3,0,1,1,0,0,0,90
1,32,0,1,100,1,1,0,0,0,90
1,36,0,0,0,1,0,0,0,0,110
1,40,0,0,0,1,0,0,0,0,110
"
    )
}

#[test]
fn a_decision_after_a_tie_reads_the_row_written_at_its_time() {
    // #3510 review r1, finding 1: mapping only the gap left a decision at 24 at engine 24,
    // before the row written at 24 (at 24 + δ), so it read WT 70 from the row before. The
    // second tie doubles the shift: a decision moved by the first tie's alone reads 90 at 36.
    let decide = |rows: &str| {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        std::io::Write::write_all(&mut f, rows.as_bytes()).unwrap();
        let pop = crate::io::datareader::read_nonmem_csv(f.path(), None, None).unwrap();
        let m = model();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let make = || {
            let seen = Arc::clone(&seen);
            move |c: &ControllerCtx| {
                seen.lock().unwrap().push((c.t, c.covariates["WT"]));
                vec![DoseAction::Hold]
            }
        };
        let res = simulate_adaptive(&m, &pop, &m.default_params, 1, make, &options(&[24.0, 36.0]))
            .expect("the run completes and passes the frozen-replay verifier");
        let decided: Vec<f64> = res.decisions.iter().map(|d| d.time).collect();
        assert_eq!(decided, vec![24.0, 36.0], "the decision log keeps the written times");
        let seen = seen.lock().unwrap().clone();
        (pop.subjects[0].reset_times.clone(), seen)
    };
    let (resets, seen) = decide(&covariate_rows(true));
    let (one, two) = (resets[0] - 18.0, resets[1] - 30.0);
    assert!(one > 0.0 && two > one && two < 3e-10, "premise: two ties shift {one:e}, {two:e}");
    assert_eq!(seen, vec![(24.0 + one, 90.0), (36.0 + two, 110.0)]);
    let (resets, seen) = decide(&covariate_rows(false));
    assert_eq!(resets, vec![18.0, 30.0], "control: no tie, nothing moves");
    assert_eq!(seen, vec![(24.0, 90.0), (36.0, 110.0)]);
}

#[test]
fn two_decisions_shifted_onto_one_time_are_refused() {
    // A tie at 1 shifts every later decision by about 1e-10. Near 2 that crosses into the
    // next binade, whose ULP is twice theirs, so these two neighbouring floats round onto
    // one engine time, and the driver could not order them.
    let pop = read(
        "1,0,0,1,100,1,1,0,0,0
1,1,0,0,0,1,0,0,0,0
1,1,0,3,0,1,1,0,0,0
1,3,0,0,0,1,0,0,0,0
",
    );
    let (a, b) = (1.9999999999999991, 1.9999999999999993);
    assert!(a < b, "premise: the decisions are strictly increasing");
    let m = model();
    let make = || |_c: &ControllerCtx| vec![DoseAction::Hold];
    let err = simulate_adaptive(&m, &pop, &m.default_params, 1, make, &options(&[a, b]))
        .err()
        .expect("refused")
        .to_string();
    assert!(
        err.contains(
            "subject '1': decision times 1.9999999999999991 and 1.9999999999999993 land on one \
             engine time, 2.000000000099999, once moved with the rows after a reset that ties \
             with the record before it (#3470); keep one of them"
        ),
        "{err}"
    );
}
