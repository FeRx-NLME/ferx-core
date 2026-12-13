//! `[odes]` reads the written clock on reset data that restarts `TIME` (#1978).
//!
//! One subject, two identical periods: a bolus at `TIME = 0` with observations at 1, 2, 4,
//! 6, 9 and 12, then an `EVID=4` reset and bolus that restart `TIME` at 0 with the same
//! observations. The reader runs period 2 on a shifted engine clock
//! (`RESET_SEGMENT_GAP`); the model reads `TIME`, `T` or `TAFD` inside `[odes]`. NONMEM's
//! `$DES` restarts `T` at the reset row (`tests/reset_clock_nonmem_anchor.rs`), and the
//! sdtab's `TAFD` restarts per occasion, so period 2 must predict what period 1 does. A
//! time-free control twin measures how far the two periods differ for reasons other than
//! the clock: the integrator steps on the engine clock, and its rounding is not
//! offset-invariant.
//!
//! Tier 2: `predict()` only, no fit.

use std::io::Write;

use ferx_core::sim::adaptive::{ControllerCtx, DoseAction};
use ferx_core::{predict, prepare_run, simulate_adaptive, AdaptiveSimulateOptions};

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

/// `TIME`, `T` and `TAFD` read inside `[odes]` restart with the written clock: period 2
/// predicts what period 1 does. Mutations, each reddens its own factor's row: seed `T` with
/// the bare engine `t` in `RhsBindingPlan::f64_seeds` (`TIME`, `T`); leave the occasion's
/// `TAFD` anchor out of the event-driven walk (`TAFD`); write no offset there (all three).
#[test]
fn odes_clocks_restart_with_the_written_time() {
    for engine in [Engine::Predict, Engine::Adaptive] {
        for start in CELLS {
            let control = preds_on(engine, "1.0", start, start);
            let c = period_gap(&control);
            assert!(c <= PERIOD_TOL, "{engine:?} control cell {start}: {c:.3e}");
            for f in ["1.0 + 0.05 * TIME", "1.0 + 0.05 * T", "1.0 + 0.05 * TAFD"] {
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

/// A turnover model whose input reads `factor`, so the state is not zero over an occasion
/// without a dose.
fn turnover(factor: &str) -> String {
    format!(
        "
[parameters]
  theta TVKIN(2.0, 0.01, 100.0)
  theta TVKOUT(0.3, 0.01, 10.0)
  omega ETA_KIN ~ 0.05
  sigma PROP_ERR ~ 0.01 (variance)

[individual_parameters]
  KIN = TVKIN * exp(ETA_KIN)
  KOUT = TVKOUT

[structural_model]
  ode(states=[e])

[odes]
  d/dt(e) = KIN * ({factor}) - KOUT * e

[scaling]
  y = e

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  ode_reltol = 1e-10
  ode_abstol = 1e-12
"
    )
}

/// A dosed period from `TIME = 0`, then an `EVID=3` washout row at written `TIME = p2_start`
/// with no dose in its occasion, sampled at the same offsets; with `p3_start`, a third
/// occasion after it, opened by an `EVID=4` dose row.
fn washout_data(p2_start: f64, p3_start: Option<f64>) -> String {
    let mut s = String::from("ID,TIME,DV,AMT,EVID,CMT,MDV\n1,0,.,100,1,1,1\n");
    for t in OBS {
        s.push_str(&format!("1,{t},1.0,.,0,1,0\n"));
    }
    s.push_str(&format!("1,{p2_start},.,.,3,1,1\n"));
    for t in OBS {
        s.push_str(&format!("1,{},1.0,.,0,1,0\n", p2_start + t));
    }
    if let Some(p3) = p3_start {
        s.push_str(&format!("1,{p3},.,100,4,1,1\n"));
        for t in OBS {
            s.push_str(&format!("1,{},1.0,.,0,1,0\n", p3 + t));
        }
    }
    s
}

/// #3609 review, finding 1 and round 2: an occasion with no dose of its own has no first
/// dose, and `TAFD` inside `[odes]` keeps counting from the subject's first dose there. On a
/// clock that does not restart, with the first dose at `TIME = 0`, that is `TAFD = TIME`, so
/// the two spellings predict alike to the last bit through the washout. Two cells: the
/// washout last, and the washout between two dosed occasions (compared up to the third,
/// where `TAFD` restarts at its dose and the spellings part on purpose). Mutations: drop the
/// fallback in `Subject::segment_tafd_anchor` and the trailing washout predicts `NaN`; drop
/// the `end` bound of `first_dose_time_in` and the middle washout counts toward the third
/// occasion's dose (`TAFD` from −23). The restarting cell (washout written from `TIME = 0`
/// again) only asserts finite predictions: there `TAFD` and the written `TIME` part ways.
#[test]
fn tafd_in_an_occasion_without_a_dose_counts_from_the_first_dose() {
    let n = 2 * OBS.len();
    for engine in [Engine::Predict, Engine::Adaptive] {
        for (label, data) in
            [("trailing", washout_data(24.0, None)), ("middle", washout_data(24.0, Some(48.0)))]
        {
            let tafd = run(engine, &turnover("1.0 + 0.05 * TAFD"), &data, 0.0, "TAFD");
            let time = run(engine, &turnover("1.0 + 0.05 * TIME"), &data, 0.0, "TIME");
            assert_eq!(tafd.len(), time.len(), "{engine:?} {label}: one PRED per observation");
            assert_eq!(tafd[..n], time[..n], "{engine:?} {label}: TAFD in the washout occasion");
        }
        let restarted = washout_data(0.0, None);
        run(engine, &turnover("1.0 + 0.05 * TAFD"), &restarted, 0.0, "TAFD restarted");
    }
}
