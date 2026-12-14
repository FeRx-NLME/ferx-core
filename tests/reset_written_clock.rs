//! `[odes]` reads the written clock on reset data that restarts `TIME` (#1978).
//!
//! One subject, two identical periods: a bolus at `TIME = 0` with observations at 1, 2, 4,
//! 6, 9 and 12, then an `EVID=4` reset and bolus that restart `TIME` at 0 with the same
//! observations. The reader runs period 2 on a shifted engine clock
//! (`RESET_SEGMENT_GAP`); the model reads `TIME` or `T` inside `[odes]`. NONMEM's `$DES`
//! restarts `T` at the reset row (`tests/reset_clock_nonmem_anchor.rs`), so period 2 must
//! predict what period 1 does. A restart also starts a new dose history for `TAFD` and `TAD`
//! (#3612, #3611): the tests below the `TIME` ones pin both clocks across a restart, in a
//! restarted pre-dose window, a washout, and the reactive driver. A time-free control twin measures how far the two periods differ for reasons other than
//! the clock: the integrator steps on the engine clock, and its rounding is not
//! offset-invariant.
//!
//! Tier 2: `predict()`, the adaptive walk and the model/data checks, no fit.

use std::io::Write;

use ferx_core::api::tafd_tad_for_subject;
use ferx_core::sim::adaptive::{ControllerCtx, DoseAction};
use ferx_core::{
    check_model_data_warnings, predict, prepare_run, simulate_adaptive, AdaptiveSimulateOptions,
};

const OBS: [f64; 6] = [1.0, 2.0, 4.0, 6.0, 9.0, 12.0];

/// The data: period 1 from written `TIME = p1_start`, period 2 restarting at `p2_start`
/// after an `EVID=4` row. The same doses and sample offsets in both periods.
fn data(p1_start: f64, p2_start: f64) -> String {
    let mut s = String::from("ID,TIME,DV,AMT,EVID,CMT,MDV\n");
    for (start, evid) in [(p1_start, 1), (p2_start, 4)] {
        s.push_str(&format!("1,{start},.,100,{evid},1,1\n"));
        for t in OBS {
            s.push_str(&format!("1,{},1.0,.,0,1,0\n", start + t));
        }
    }
    s
}

fn model(factor: &str) -> String {
    format!(
        "
[parameters]
  theta TVCL(2.0, 0.01, 100.0)
  theta TVV(20.0, 1.0, 500.0)
  omega ETA_CL ~ 0.05
  sigma PROP_ERR ~ 0.01 (variance)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV

[structural_model]
  ode(states=[central])

[odes]
  d/dt(central) = -(CL/V) * ({factor}) * central

[scaling]
  y = central / V

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  ode_reltol = 1e-10
  ode_abstol = 1e-12
"
    )
}

/// Which engine predicts: `predict()` (the event-driven walk a reset subject routes to) or
/// the adaptive walk (`simulate_adaptive`, a controller that never doses, so the data's own
/// doses run through `integrate_segment`).
#[derive(Clone, Copy, Debug)]
enum Engine {
    Predict,
    Adaptive,
}

/// The prediction per observation, in file order: period 1's six, then period 2's. PRED from
/// `predict()`, IPRED from the adaptive walk (one η draw, the same in both periods).
fn preds_on(engine: Engine, factor: &str, p1_start: f64, p2_start: f64) -> Vec<f64> {
    let pred = run(engine, &model(factor), &data(p1_start, p2_start), p1_start, factor);
    assert_eq!(pred.len(), 2 * OBS.len(), "{factor}: one PRED per observation");
    pred
}

/// [`preds_on`] for any model and data: the first decision of the adaptive walk at `p1_start`.
fn run(engine: Engine, model_src: &str, data_src: &str, p1_start: f64, factor: &str) -> Vec<f64> {
    let dir = tempfile::tempdir().expect("tempdir");
    let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
    write!(std::fs::File::create(&m).unwrap(), "{model_src}").unwrap();
    write!(std::fs::File::create(&d).unwrap(), "{data_src}").unwrap();
    let run = prepare_run(m.to_str().unwrap(), Some(d.to_str().unwrap()))
        .unwrap_or_else(|e| panic!("{factor}: loads: {e}"));
    let pred: Vec<f64> = match engine {
        Engine::Predict => predict(&run.parsed.model, &run.population, &run.init_params)
            .unwrap_or_else(|e| panic!("{factor}: predicts: {e}"))
            .iter()
            .map(|r| r.pred)
            .collect(),
        Engine::Adaptive => {
            let mut opts = AdaptiveSimulateOptions::default();
            opts.seed = Some(1);
            // One decision at the first dose, already a break, so the timeline is the data's.
            opts.decision_times = vec![p1_start];
            simulate_adaptive(
                &run.parsed.model,
                &run.population,
                &run.init_params,
                1,
                || |_: &ControllerCtx| -> Vec<DoseAction> { Vec::new() },
                &opts,
            )
            .unwrap_or_else(|e| panic!("{factor}: adaptive run: {e}"))
            .trajectories
            .iter()
            .map(|r| r.ipred)
            .collect()
        }
    };
    assert!(
        !pred.is_empty() && pred.iter().all(|v| v.is_finite() && *v > 0.0),
        "{factor}: {pred:?}"
    );
    pred
}

/// The worst relative gap between period 2 and period 1.
fn period_gap(pred: &[f64]) -> f64 {
    let (p1, p2) = pred.split_at(OBS.len());
    p1.iter().zip(p2).map(|(a, b)| ((a - b) / a).abs()).fold(0.0, f64::max) // nan-ok: finite, asserted in `preds_on`
}

/// The two cells: periods written from `0`, and from `0.1`, which makes the engine offset of
/// period 2 a sum that is not exactly representable (#1978 audit A9).
const CELLS: [f64; 2] = [0.0, 0.1];

/// Measured worst period-2 vs period-1 relative gap of a clock-reading model, macOS arm64:
/// 1.9e-15 (cell 0), the time-free control 0 and 8.7e-16. `TIME` is `t − offset`, one
/// rounding off the written clock, and the integrator steps on the engine clock. On main the
/// gap was 0.54 (PRED at 12: 1.050680 vs 0.481638). The bound sits 50× above the realised
/// gap and 1e12× below main's.
const PERIOD_TOL: f64 = 1e-13;

/// `TIME` and `T` read inside `[odes]` restart with the written clock: period 2 predicts
/// what period 1 does. Mutations: seed `T` with the bare engine `t` in
/// `RhsBindingPlan::f64_seeds`, or write no offset in the event-driven walk.
#[test]
fn odes_clocks_restart_with_the_written_time() {
    for engine in [Engine::Predict, Engine::Adaptive] {
        for start in CELLS {
            let control = preds_on(engine, "1.0", start, start);
            let c = period_gap(&control);
            assert!(c <= PERIOD_TOL, "{engine:?} control cell {start}: {c:.3e}");
            for f in ["1.0 + 0.05 * TIME", "1.0 + 0.05 * T"] {
                let pr = preds_on(engine, f, start, start);
                let gap = period_gap(&pr);
                eprintln!("{engine:?} cell {start} `{f}`: control {c:.3e} period gap {gap:.3e}");
                assert!(gap <= PERIOD_TOL, "{engine:?} cell {start} `{f}`: gap {gap:.3e}");
                // Non-degenerate: the clock term moves the prediction far past the bound.
                assert!(
                    period_gap(&[pr[..6].to_vec(), control[..6].to_vec()].concat()) > 1e-2,
                    "{engine:?} cell {start} `{f}`: the clock term must matter"
                );
            }
        }
    }
}

// ------------------------------------------------- TAFD and TAD across a restart (#3612, #3611)

/// Two doses per period (0 and 6), so `TAD` differs from `TAFD` after 6; period 2 restarts
/// `TIME` with an `EVID=4` dose.
fn two_dose_data() -> String {
    let mut s = String::from("ID,TIME,DV,AMT,EVID,CMT,MDV\n");
    for evid in [1, 4] {
        s.push_str(&format!("1,0,.,100,{evid},1,1\n"));
        for t in [1.0, 2.0, 4.0] {
            s.push_str(&format!("1,{t},1.0,.,0,1,0\n"));
        }
        s.push_str("1,6,.,100,1,1,1\n");
        for t in [7.0, 9.0, 12.0] {
            s.push_str(&format!("1,{t},1.0,.,0,1,0\n"));
        }
    }
    s
}

/// `TAFD` and `TAD` restart with a reset that restarts `TIME`: inside a restart period both
/// read only that period's doses, so period 2 predicts what period 1 does, on one dose per
/// period and on two (where `TAD` and `TAFD` part after the second). Measured worst gap,
/// macOS arm64: 1.9e-15 (one dose), 1.4e-15 (two); before #3612 `TAFD` gave 0.54 / 0.40.
/// Mutations: anchor `TAFD` at the subject's first dose (`Subject::segment_tafd_anchor`
/// unbounded); drop the restart period's `TAFD` write in `write_segment_clocks`.
#[test]
fn dose_clocks_restart_with_the_written_time() {
    for engine in [Engine::Predict, Engine::Adaptive] {
        for f in ["1.0 + 0.05 * TAFD", "1.0 + 0.05 * TAD"] {
            for start in CELLS {
                let pr = preds_on(engine, f, start, start);
                let gap = period_gap(&pr);
                eprintln!("{engine:?} cell {start} `{f}`: period gap {gap:.3e}");
                assert!(gap <= PERIOD_TOL, "{engine:?} cell {start} `{f}`: gap {gap:.3e}");
                let control = preds_on(engine, "1.0", start, start);
                assert!(
                    period_gap(&[pr[..6].to_vec(), control[..6].to_vec()].concat()) > 1e-2,
                    "{engine:?} `{f}`: the clock term must matter"
                );
            }
            let pr = run(engine, &model(f), &two_dose_data(), 0.0, f);
            let gap = period_gap(&pr);
            eprintln!("{engine:?} two doses `{f}`: period gap {gap:.3e}");
            assert!(gap <= PERIOD_TOL, "{engine:?} two doses `{f}`: gap {gap:.3e}");
        }
    }
}

/// A constant-input model, so the state is non-zero before a period's first dose.
fn infusion_model(factor: &str) -> String {
    model(factor).replace(
        &format!("d/dt(central) = -(CL/V) * ({factor}) * central"),
        &format!("d/dt(central) = 10 * ({factor}) - (CL/V) * central"),
    )
}

/// The population of `data_src` under `model_src`.
fn load(model_src: &str, data_src: &str) -> ferx_core::Population {
    let dir = tempfile::tempdir().expect("tempdir");
    let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
    write!(std::fs::File::create(&m).unwrap(), "{model_src}").unwrap();
    write!(std::fs::File::create(&d).unwrap(), "{data_src}").unwrap();
    prepare_run(m.to_str().unwrap(), Some(d.to_str().unwrap())).expect("loads").population
}

/// The sdtab's `(TAFD, TAD)` of every observation of subject 0.
fn sdtab_clocks(pop: &ferx_core::Population) -> Vec<(f64, f64)> {
    let s = &pop.subjects[0];
    (0..s.obs_times.len()).map(|j| tafd_tad_for_subject(s, j, &[])).collect()
}

const HDR: &str = "ID,TIME,DV,AMT,EVID,CMT,MDV\n";
/// Period 1: a dose at 0, samples at 2 and 12.
const P1: &str = "1,0,.,100,1,1,1\n1,2,1.0,.,0,1,0\n1,12,1.0,.,0,1,0\n";
/// Period 2 after an `EVID=3` restart: samples at 2 and 4 before the period's dose at 6.
const P2_PREDOSE: &str = "1,0,.,.,3,1,1\n1,2,1.0,.,0,1,0\n1,4,1.0,.,0,1,0\n\
                          1,6,.,100,1,1,1\n1,7,1.0,.,0,1,0\n1,10,1.0,.,0,1,0\n";

/// A restart is a subject start: a restarted period whose first dose comes after pre-dose
/// samples predicts what the same period does read as its own subject, in `[odes]` (both
/// clocks negative there, the pre-first-dose convention) and in the sdtab (`TAFD` negative,
/// `TAD` `NaN` before the period's first dose). Measured worst gap, macOS arm64: 2.7e-16
/// (predict), 5.1e-16 (adaptive); before #3611 0.42. Mutations: let `tad_anchor` read every
/// dose (`Subject::period_doses` unfiltered; the `[odes]` `TAD` cell and the sdtab `TAD`
/// column), or `data_tad_at` read every dose.
#[test]
fn restarted_predose_window_is_a_subject_start() {
    let both = format!("{HDR}{P1}{P2_PREDOSE}");
    // Period 2 alone, from its subject's start: the reset row becomes an `EVID=2` record.
    let alone = format!("{HDR}1,0,.,.,2,1,1\n{}", P2_PREDOSE.split_once('\n').unwrap().1);
    for engine in [Engine::Predict, Engine::Adaptive] {
        let control = run(engine, &infusion_model("1.0"), &both, 0.0, "1.0");
        for f in ["1.0 + 0.02 * TAFD", "1.0 + 0.02 * TAD"] {
            let m = infusion_model(f);
            let b = run(engine, &m, &both, 0.0, f);
            let a = run(engine, &m, &alone, 0.0, f);
            assert_eq!(b.len(), a.len() + 2, "{engine:?} `{f}`");
            let gap = b[2..].iter().zip(&a).map(|(x, y)| ((x - y) / y).abs()).fold(0.0, f64::max); // nan-ok: finite, asserted in `run`
            eprintln!("{engine:?} pre-dose `{f}`: gap {gap:.3e}");
            assert!(gap <= PERIOD_TOL, "{engine:?} `{f}`: gap {gap:.3e}");
            // Non-degenerate: the clock moves the pre-dose samples themselves.
            assert!(((b[2] - control[2]) / control[2]).abs() > 1e-2, "{engine:?} `{f}`");
        }
    }
    let m = infusion_model("1.0");
    let (b, a) = (sdtab_clocks(&load(&m, &both)), sdtab_clocks(&load(&m, &alone)));
    let same = |x: f64, y: f64| if y.is_nan() { x.is_nan() } else { (x - y).abs() <= 1e-9 };
    for (j, (&(tafd, tad), &(want_tafd, want_tad))) in b[2..].iter().zip(&a).enumerate() {
        assert!(
            same(tafd, want_tafd) && same(tad, want_tad),
            "row {j}: {tafd} {tad} vs {want_tafd} {want_tad}"
        );
    }
    assert_eq!((a[0].0, a[1].0), (-4.0, -2.0), "TAFD negative before the period's dose");
    assert!(a[0].1.is_nan() && a[1].1.is_nan() && a[2].1 == 1.0, "TAD NaN before it: {a:?}");
}

/// A washout: a dose-free restarted period between two dosed ones. Both clocks have no value
/// there, so `[odes]` and the sdtab read `NaN`, the dosed periods are unaffected, and
/// `W_DOSE_CLOCK_NO_DOSE` names the clock(s) read and the subject (#3612 Q1: warn, as a
/// dose-free subject's `NaN` does, which the same warning now names). Before #3612 the washout
/// rows were finite and depended on the reader's gap between periods (0.979 and 2.540 under
/// `TAFD`), and the sdtab counted them to the next period's dose. Mutations: drop the restart
/// bound in `segment_tafd_anchor` or in `occasion_first_dose_time`; invert or drop the
/// warning's predicate.
#[test]
fn washout_after_a_restart_reads_nan_and_warns() {
    let washout = format!(
        "{HDR}1,0,.,100,1,1,1\n1,2,1.0,.,0,1,0\n1,0,.,.,3,1,1\n1,2,1.0,.,0,1,0\n1,6,1.0,.,0,1,0\n\
         1,0,.,100,4,1,1\n1,2,1.0,.,0,1,0\n"
    );
    for f in ["1.0 + 0.02 * TAFD", "1.0 + 0.02 * TAD"] {
        let p = predict_raw(&infusion_model(f), &washout).expect("a washout predicts");
        assert!(p[1].is_nan() && p[2].is_nan(), "`{f}`: the washout reads NaN: {p:?}");
        assert!(p[0].is_finite() && (p[0] - p[3]).abs() <= 1e-12 * p[0], "`{f}`: {p:?}");
    }
    // A comparison with the NaN clock picks a side, so the prediction stays finite: the
    // warning says so instead of calling every dependent prediction NaN.
    let compared = "if (TAD < 1000) 1.0 else 2.0";
    let p = predict_raw(&infusion_model(compared), &washout).expect("a washout predicts");
    assert!(p.iter().all(|v| v.is_finite()), "a compared clock picks a side: {p:?}");
    let clocks = sdtab_clocks(&load(&infusion_model("1.0"), &washout));
    assert!(clocks[1..3].iter().all(|c| c.0.is_nan() && c.1.is_nan()), "sdtab: {clocks:?}");
    assert_eq!(clocks[3], (2.0, 2.0), "the next period counts from its own dose");

    // The warning, per clock read, and on a dose-free subject.
    let warning = |f: &str, data: &str| -> Option<String> {
        let dir = tempfile::tempdir().unwrap();
        let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
        write!(std::fs::File::create(&m).unwrap(), "{}", infusion_model(f)).unwrap();
        write!(std::fs::File::create(&d).unwrap(), "{data}").unwrap();
        let run = prepare_run(m.to_str().unwrap(), Some(d.to_str().unwrap())).unwrap();
        check_model_data_warnings(&run.parsed.model, &run.population, &run.init_params)
            .into_iter()
            .find(|d| d.code == "W_DOSE_CLOCK_NO_DOSE")
            .map(|d| d.message)
    };
    let dose_free = format!("{HDR}1,0,.,.,2,1,1\n1,2,1.0,.,0,1,0\n");
    let dosed = format!("{HDR}{P1}{P2_PREDOSE}");
    for (f, reads) in [
        ("1.0 + 0.02 * TAFD", "reads TAFD,"),
        ("1.0 + 0.02 * TAD", "reads TAD,"),
        ("1.0 + 0.01 * TAFD + 0.01 * TAD", "reads TAFD and TAD,"),
    ] {
        let w = warning(f, &washout).unwrap_or_else(|| panic!("`{f}`: a washout warns"));
        assert!(w.contains(reads) && w.contains("after a reset that restarts TIME"), "{w}");
        assert!(w.contains(": 1 (1)") && !w.contains("no dose: "), "{w}");
        assert!(!w.to_lowercase().contains("objective"), "claims nothing about the OFV: {w}");
        assert!(
            w.contains("arithmetic on it there is NaN")
                && w.contains("a comparison with it picks one side")
                && !w.contains("predictions that depend on it"),
            "{w}"
        );
        let w = warning(f, &dose_free).unwrap_or_else(|| panic!("`{f}`: a dose-free subject"));
        assert!(w.contains(reads) && w.contains("subject(s) with no dose: 1 (1)"), "{w}");
        assert!(!w.contains("restarts TIME (an EVID"), "{w}");
        assert_eq!(warning(f, &dosed), None, "`{f}`: every period dosed");
    }
    assert_eq!(warning("1.0", &washout), None, "no clock read");
}

/// The first decision of a reactive run on `data_src` at engine time `dec`: a 100 bolus.
fn controller_run(
    model_src: &str, data_src: &str, dec: impl Fn(&ferx_core::Subject) -> f64,
) -> Result<Vec<f64>, String> {
    let dir = tempfile::tempdir().unwrap();
    let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
    write!(std::fs::File::create(&m).unwrap(), "{model_src}").unwrap();
    write!(std::fs::File::create(&d).unwrap(), "{data_src}").unwrap();
    let run = prepare_run(m.to_str().unwrap(), Some(d.to_str().unwrap())).unwrap();
    let mut opts = AdaptiveSimulateOptions::default();
    opts.seed = Some(1);
    opts.decision_times = vec![dec(&run.population.subjects[0])];
    simulate_adaptive(
        &run.parsed.model,
        &run.population,
        &run.init_params,
        1,
        || {
            |_: &ControllerCtx| -> Vec<DoseAction> {
                vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }]
            }
        },
        &opts,
    )
    .map(|r| r.trajectories.iter().map(|t| t.ipred).collect())
    .map_err(|e| e.to_string())
}

/// The reactive driver (#1572) on a restarted period: a controller dose is the period's first,
/// and the driver judges the period's pre-dose windows as it judges a subject's.
///
/// * **Phase A**, a controller bolus at period-2 written 4 that opens the period: the window
///   before it diverges and is refused, and the message names the restart, not "no dose ... in
///   this run" (period 1 was dosed). The subject-start twin keeps today's text.
/// * **Phase B**, `min(clock, 24)`: a bolus at the restart runs, and period 2 equals period 1
///   (the windows still pending from period 1 are dropped at the restart, before the decision
///   hook); a bolus 1 h later is refused by the driver on the restarted window, not by the
///   frozen-replay verifier.
///
/// Mutations: clear the pending windows after the decision hook, or not at all (the dose at
/// the restart after a dose-free period 1 is refused); drop the driver's restart `TAFD` write (the verifier refuses instead); restore the
/// subject-start text.
#[test]
fn a_controller_dose_that_opens_a_restarted_period_is_judged_as_a_subject_start() {
    let decision_at_written_4 = |s: &ferx_core::Subject| *s.pk_only_times.last().unwrap();
    let opens = format!(
        "{HDR}{P1}1,0,.,.,3,1,1\n1,2,1.0,.,0,1,0\n1,4,.,.,2,1,1\n1,6,1.0,.,0,1,0\n1,9,1.0,.,0,1,0\n"
    );
    let subject_start =
        format!("{HDR}1,0,.,.,2,1,1\n1,2,1.0,.,0,1,0\n1,4,.,.,2,1,1\n1,6,1.0,.,0,1,0\n");
    for clock in ["TAFD", "TAD"] {
        let m = infusion_model(&format!("1.0 + 0.02 * {clock}"));
        let e = controller_run(&m, &opens, decision_at_written_4).expect_err("phase A refuses");
        assert!(
            e.contains(
                "no dose has been given since TIME restarted at the reset written at TIME=0"
            ) && e.contains("restart period's first record")
                && e.contains("until the next reset that restarts TIME"),
            "{clock}: {e}"
        );
        assert!(!e.contains("in this run") && !e.contains("for the whole run"), "{clock}: {e}");
        let e = controller_run(&m, &subject_start, decision_at_written_4).expect_err("twin");
        assert!(
            e.contains("no dose has been given in this run")
                && e.contains("subject's first record")
                && !e.contains("restarted"),
            "{clock} subject start: {e}"
        );
    }
    assert!(controller_run(&infusion_model("1.0"), &opens, decision_at_written_4).is_ok());

    let restart = format!(
        "{HDR}1,0,.,100,1,1,1\n1,2,1.0,.,0,1,0\n1,6,1.0,.,0,1,0\n\
         1,0,.,.,3,1,1\n1,1,.,.,2,1,1\n1,2,1.0,.,0,1,0\n1,6,1.0,.,0,1,0\n"
    );
    for clock in ["TAFD", "TAD"] {
        let m = infusion_model(&format!("1.0 + 0.02 * min({clock}, 24.0)"));
        let p = controller_run(&m, &restart, |s| s.reset_times[0]).expect("a dose at the restart");
        let gap = (0..2).map(|j| ((p[j] - p[j + 2]) / p[j]).abs()).fold(0.0, f64::max); // nan-ok: finite, asserted below
        assert!(p.iter().all(|v| v.is_finite()) && gap <= PERIOD_TOL, "{clock}: {p:?}");
        // Period 1 dose-free: its windows are still pending at the restart and must be dropped
        // there, or the dose at the restart is judged against them and refused.
        let dose_free_p1 = restart.replacen("1,0,.,100,1,1,1", "1,0,.,.,2,1,1", 1);
        let p = controller_run(&m, &dose_free_p1, |s| s.reset_times[0])
            .unwrap_or_else(|e| panic!("{clock}: period 1's windows dropped at the restart: {e}"));
        assert!(p[2..].iter().all(|v| v.is_finite()), "{clock}: {p:?}");
        let e = controller_run(&m, &restart, |s| s.reset_times[0] + 1.0).expect_err("1 h later");
        assert!(
            e.contains("over the segment (7, 8]")
                && e.contains("no dose had been given since TIME restarted")
                && e.contains("first dose this run gave in that period"),
            "{clock}: refused by the driver on the restarted window: {e}"
        );
    }
}

/// `predict()`'s PRED per observation, or its error.
fn predict_raw(model_src: &str, data_src: &str) -> Result<Vec<f64>, String> {
    let dir = tempfile::tempdir().expect("tempdir");
    let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
    write!(std::fs::File::create(&m).unwrap(), "{model_src}").unwrap();
    write!(std::fs::File::create(&d).unwrap(), "{data_src}").unwrap();
    let run =
        prepare_run(m.to_str().unwrap(), Some(d.to_str().unwrap())).map_err(|e| e.to_string())?;
    predict(&run.parsed.model, &run.population, &run.init_params)
        .map(|v| v.iter().map(|r| r.pred).collect())
        .map_err(|e| e.to_string())
}

/// #3612 review: the scoring horizon (`scored_population`) keeps the first dose of the
/// restart period that holds the last scored record, which the clocks read before it
/// arrives, and drops a restart past the horizon with its reset row. Subject 1 restarts
/// `TIME` with samples at 2 and 4 and its dose at 6; subject 2 restarts after its last
/// sample. Mutations: drop the period's first dose from the kept prefix (`fit` diverges);
/// keep the cut restart (a debug build panics in `period_bounds`).
#[test]
fn the_scoring_horizon_keeps_a_restart_periods_first_dose() {
    let mut data = String::from(HDR);
    for id in 1..=4 {
        data.push_str(&format!(
            "{id},0,.,100,1,1,1\n{id},1,4.1,.,0,1,0\n{id},4,3.0,.,0,1,0\n{id},8,2.2,.,0,1,0\n"
        ));
        match id {
            1 => {
                data.push_str("1,0,.,.,3,1,1\n1,2,3.0,.,0,1,0\n1,4,3.5,.,0,1,0\n1,6,.,100,1,1,1\n")
            }
            2 => data.push_str("2,0,.,100,4,1,1\n"),
            _ => {}
        }
    }
    for clock in ["TAFD", "TAD"] {
        let src = infusion_model(&format!("1.0 + 0.02 * {clock}"))
            .replace("[fit_options]", "[fit_options]\n  maxiter = 0");
        let dir = tempfile::tempdir().unwrap();
        let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
        write!(std::fs::File::create(&m).unwrap(), "{src}").unwrap();
        write!(std::fs::File::create(&d).unwrap(), "{data}").unwrap();
        let run = prepare_run(m.to_str().unwrap(), Some(d.to_str().unwrap())).unwrap();
        let s2 = &run.population.subjects[1];
        assert_eq!(s2.restart_times.len(), 1, "premise: subject 2 restarts past its samples");
        let r = ferx_core::fit(
            &run.parsed.model,
            &run.population,
            &run.init_params,
            &run.parsed.fit_options,
        )
        .unwrap_or_else(|e| panic!("{clock}: {e}"));
        let ipred = &r.subjects[0].ipred;
        assert!(
            r.ofv.is_finite() && r.ofv.abs() < 1e6 && ipred.iter().all(|v| v.is_finite()),
            "{clock}: ofv {} ipred {ipred:?}",
            r.ofv
        );
        assert!(!r.warnings.iter().any(|w| w.to_string().contains("W_NONFINITE")), "{clock}");
    }
}
