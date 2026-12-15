//! #947 C4: mass balance of the adaptive ODE driver, as a test oracle (S6, epic #391).
//!
//! Each fixture closes the system with an explicit elimination sink state, so the drug in
//! the system is conserved, and `[scaling] y` is the sum of every state. The noise-free
//! prediction is then the total mass, and it must equal the bioavailable amount delivered
//! by that time. RK and Rosenbrock steppers conserve linear invariants and the matrix
//! exponential is exact, so the gap is round-off. This file runs at default tolerances; the
//! #947 plan's probe also ran `ode_reltol = 1e-10` / `ode_abstol = 1e-12` on rk45 and rodas4,
//! and the gap was round-off there too (≤ 2.4e-14).
//!
//! This is a test, not a runtime check (#947 Q2): an arbitrary `[odes]` block has no
//! identifiable elimination flux, so a mass balance on a user model is not defined.
//!
//! Every case pins `ode_method`: a linear `[odes]` block under `auto` goes to the matrix
//! exponential, so `auto` would hide the RK and Rosenbrock steppers.
//!
//! Tier 2: one adaptive run per case, 8 subjects × 2 simulations.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{read_nonmem_csv, simulate_adaptive_from_spec, AdaptiveSimulateOptions};
use ferx_core::{AdaptiveSimulationResult, SimulationResult};
use std::io::Write;

/// Every pinned stepper (`OdeMethod`, less `auto`, which picks one of these).
const STEPPERS: [&str; 6] = ["linear", "rk45", "vern7", "rosenbrock23", "rodas4", "rodas5p"];

// Measured worst relative error over every checked row of all 36 stepper × case runs:
// 4.762e-13 (stop/linear) on Linux aarch64, and the same on macOS arm64; every RK and
// Rosenbrock run ≤ 1.6e-14. 1e-11 is 21× the worst. The smallest error a landing mutation
// produced is 1.5e-1 (overlap case, controller infusion window end not inserted as a break). One band for every
// stepper is the #947 Q2 decision: the defects it guards are O(1e-1), so a tighter
// per-stepper band would buy no detection.
const MASS_BAND: f64 = 1e-11;

/// A base dose from the dataset (not in the ledger): `(time, amt, lag)`, F = 1.
type BaseDose = (f64, f64, f64);

/// The mass delivered to the system by time `row.time`, from the ledger and the base doses.
///
/// Rows it excludes, so `MASS_BAND` covers only the rows it returns `Some` for:
///   * rows where nothing has been delivered yet (`expected ≤ 0`, no relative error);
///   * rows inside the window of an infusion with `F ≠ 1`, since whether `F` scales the rate
///     or the duration is the engine's mode-aware choice (`bioavailable_infusion`), which
///     this oracle does not re-derive. The window is bounded by `amt·max(1, F)/rate`.
///
/// The controller doses' `F` comes from the ledger's `f_applied`, so a wrong `F` recorded
/// the same way it was applied is invisible here (#947 C2' covers that). A wrong `F` at the
/// landing, with the ledger left right, is what this catches.
fn delivered(
    res: &AdaptiveSimulationResult, row: &SimulationResult, base: &[BaseDose],
) -> Option<f64> {
    let t = row.time;
    let mut expected = 0.0;
    for &(time, amt, lag) in base {
        if time + lag <= t {
            expected += amt;
        }
    }
    let ledger =
        res.ledger.iter().filter(|l| l.subject == row.id && l.draw == row.draw && l.sim == row.sim);
    for l in ledger {
        let fa = l.amt * l.f_applied;
        if l.rate == 0.0 {
            if l.time <= t {
                expected += fa;
            }
        } else if l.f_applied == 1.0 {
            expected += fa * ((t - l.time) / (l.amt / l.rate)).clamp(0.0, 1.0);
        } else if t >= l.time + l.amt * l.f_applied.max(1.0) / l.rate {
            expected += fa;
        } else if t > l.time {
            return None;
        }
    }
    (expected > 0.0).then_some(expected)
}

/// Worst relative mass error over the rows [`delivered`] checks, and how many it checked.
fn worst_mass_error(res: &AdaptiveSimulationResult, base: &[BaseDose]) -> (f64, usize) {
    let (mut worst, mut n) = (0.0f64, 0usize);
    for row in &res.trajectories {
        let Some(expected) = delivered(res, row, base) else { continue };
        assert!(row.ipred.is_finite(), "non-finite ipred at t={} (id {})", row.time, row.id);
        let rel = (row.ipred - expected).abs() / expected;
        assert!(rel.is_finite(), "non-finite relative error at t={}", row.time);
        worst = worst.max(rel); // nan-ok: rel asserted finite on the line above
        n += 1;
    }
    (worst, n)
}

struct Case {
    states: &'static str,
    odes: &'static str,
    total: &'static str,
    /// Extra `[individual_parameters]` lines (F / lag).
    indiv: &'static str,
    route: &'static str,
    rules: &'static str,
    /// Base dose rows written into the dataset (cmt 1).
    base: &'static [BaseDose],
}

const TITRATE: &str = "  when signal < 10 : increase 25%\n  when signal > 20 : decrease 25%";
const IV_ODES: &str = "  d/dt(central) = -(CL / V) * central\n  d/dt(sink) = (CL / V) * central";
const PO_ODES: &str = "  d/dt(depot) = -KA * depot\n  d/dt(central) = KA * depot - (CL / V) * central\n  d/dt(sink) = (CL / V) * central";

/// Absorption with F: controller boluses into the depot, `F1 = 0.7`.
const ABSORPTION_F: Case = Case {
    states: "depot, central, sink",
    odes: PO_ODES,
    total: "depot + central + sink",
    indiv: "  F1 = 0.7",
    route: "bolus(cmt=1)",
    rules: TITRATE,
    base: &[],
};

/// A lagged base dose: 500 into the depot at 0 with `ALAG1 = 1.25`, which arrives between
/// observation rows (0.5 h grid). Controller doses go to the unlagged central compartment
/// (a lagged controller dose is refused).
const LAG_BASE: Case = Case {
    states: "depot, central, sink",
    odes: PO_ODES,
    total: "depot + central + sink",
    indiv: "  ALAG1 = 1.25",
    route: "bolus(cmt=2)",
    rules: TITRATE,
    base: &[(0.0, 500.0, 1.25)],
};

/// A 2 h infusion (F = 1), so mid-window rows are checked too.
const INFUSION: Case = Case {
    states: "central, sink",
    odes: IV_ODES,
    total: "central + sink",
    indiv: "",
    route: "infuse(cmt=1, over=2)",
    rules: TITRATE,
    base: &[],
};

/// A 2 h infusion with `F1 = 0.7`: F reaches both the delivered amount and the window end the
/// driver inserts as a break.
const INFUSION_F: Case = Case { indiv: "  F1 = 0.7", ..INFUSION };

/// 24 h infusions every 12 h, so consecutive infusions overlap (F = 1, mid-window rows checked).
const OVERLAP: Case = Case { route: "infuse(cmt=1, over=24)", ..INFUSION };

/// Two-compartment 6 h infusions with a `stop` rule: a stopped subject's mass stays at what
/// it was given.
const STOP: Case = Case {
    states: "central, periph, sink",
    odes: "  d/dt(central) = -(CL / V) * central - 5.0 * central + 2.0 * periph\n  d/dt(periph) = 5.0 * central - 2.0 * periph\n  d/dt(sink) = (CL / V) * central",
    total: "central + periph + sink",
    indiv: "",
    route: "infuse(cmt=1, over=6)",
    rules: "  when signal > 15 : stop\n  when signal < 10 : increase 25%",
    base: &[],
};

fn model_text(c: &Case, stepper: &str) -> String {
    format!(
        "[parameters]\n  theta TVCL(4.0, 0.5, 20.0)\n  theta TVV(50.0, 5.0, 200.0)\n  theta TVKA(1.2, 0.1, 10.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n  sigma PROP ~ 0.10 (sd)\n\
[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n  KA = TVKA\n{indiv}\n\
[structural_model]\n  ode(states=[{states}])\n\
[odes]\n{odes}\n\
[scaling]\n  y = {total}\n\
[error_model]\n  DV ~ proportional(PROP)\n\
[fit_options]\n  ode_method = {stepper}\n\
[adaptive_dosing]\n  observe = central / V\n  at = every 12 from 0 to 96\n  start_dose = 1000\n  route = {route}\n  dose_bounds = [250, 2000]\n  confirm = 1\n{rules}\n",
        indiv = c.indiv,
        states = c.states,
        odes = c.odes,
        total = c.total,
        route = c.route,
        rules = c.rules,
    )
}

/// 8 subjects, observations every 0.5 h to 75 h and at 200 h (every infusion closed).
fn dataset(base: &[BaseDose]) -> tempfile::NamedTempFile {
    let mut s = String::from("ID,TIME,AMT,DV,EVID,MDV,CMT\n");
    for id in 1..=8 {
        for &(time, amt, _) in base {
            s.push_str(&format!("{id},{time},{amt},0,1,1,1\n"));
        }
        let times = (0..=150).map(|h| h as f64 * 0.5).chain([200.0]);
        for t in times {
            s.push_str(&format!("{id},{t},0,0,0,0,1\n"));
        }
    }
    let mut f = tempfile::Builder::new().suffix(".csv").tempfile().unwrap();
    f.write_all(s.as_bytes()).unwrap();
    f
}

fn run(c: &Case, stepper: &str) -> AdaptiveSimulationResult {
    let parsed = parse_full_model(&model_text(c, stepper)).expect("fixture parses");
    let spec = parsed.adaptive_dosing.as_ref().expect("[adaptive_dosing]");
    let data = dataset(c.base);
    let pop = read_nonmem_csv(data.path(), None, None).expect("dataset reads");
    let mut opts = AdaptiveSimulateOptions::default();
    opts.seed = Some(7);
    // The frozen-schedule replay verifier is off so the oracle stands alone: with it on, a
    // landing defect the replay also sees fails the run before the oracle reads a row, and
    // a defect in code the replay shares with the driver (`land_live_arrival`) passes both.
    opts.verify = false;
    simulate_adaptive_from_spec(&parsed.model, &pop, &parsed.model.default_params, 2, spec, &opts)
        .unwrap_or_else(|e| panic!("{stepper}: adaptive run failed: {e:?}"))
}

/// Runs `c` on every stepper and asserts the mass band; returns the per-stepper results for
/// case-specific checks.
fn assert_mass_balance(name: &str, c: &Case) -> Vec<AdaptiveSimulationResult> {
    STEPPERS
        .iter()
        .map(|&stepper| {
            let res = run(c, stepper);
            assert!(!res.ledger.is_empty(), "{name}/{stepper}: the controller dosed nothing");
            let (worst, n) = worst_mass_error(&res, c.base);
            eprintln!("mass-balance {name}/{stepper}: worst_rel={worst:.3e} rows={n}");
            assert!(n > 100, "{name}/{stepper}: only {n} rows checked");
            assert!(
                worst <= MASS_BAND,
                "{name}/{stepper}: mass not conserved, worst relative error {worst:.3e} > {MASS_BAND:e}"
            );
            res
        })
        .collect()
}

#[test]
fn mass_balance_absorption_with_f() {
    for res in assert_mass_balance("absorption_f", &ABSORPTION_F) {
        // The F under test is not 1, so dropping or doubling it at the landing moves the mass.
        assert!(res.ledger.iter().all(|l| l.f_applied == 0.7 && l.rate == 0.0));
    }
}

#[test]
fn mass_balance_lagged_base_dose() {
    for res in assert_mass_balance("lag_base", &LAG_BASE) {
        // Straddle: checked rows exist before the base dose arrives (controller mass only),
        // so a base dose landing at its record, not record + lag, reddens them.
        let before_arrival = res
            .trajectories
            .iter()
            .filter(|r| {
                r.time > 0.0 && r.time < 1.25 && delivered(&res, r, LAG_BASE.base).is_some()
            })
            .count();
        assert!(before_arrival > 0, "no checked row before the lagged arrival");
        assert!(res.ledger.iter().all(|l| l.cmt == 2));
    }
}

/// Checked rows strictly inside some controller infusion's window (F = 1 only).
fn mid_window_rows(res: &AdaptiveSimulationResult) -> usize {
    res.trajectories
        .iter()
        .filter(|r| {
            res.ledger.iter().any(|l| {
                l.subject == r.id
                    && l.draw == r.draw
                    && l.sim == r.sim
                    && l.time < r.time
                    && r.time < l.time + l.amt / l.rate
            }) && delivered(res, r, &[]).is_some()
        })
        .count()
}

#[test]
fn mass_balance_infusion() {
    for res in assert_mass_balance("infusion", &INFUSION) {
        assert!(res.ledger.iter().all(|l| l.rate > 0.0 && l.f_applied == 1.0));
        // A 2 h infusion on a 0.5 h grid: rows inside the window are checked, not skipped.
        assert!(mid_window_rows(&res) > 0, "no checked row inside an infusion window");
    }
}

#[test]
fn mass_balance_infusion_with_f() {
    for res in assert_mass_balance("infusion_f", &INFUSION_F) {
        // F ≠ 1, so a window end inserted without F leaves part of the dose undelivered.
        assert!(res.ledger.iter().all(|l| l.rate > 0.0 && l.f_applied == 0.7));
    }
}

#[test]
fn mass_balance_overlapping_infusions() {
    for res in assert_mass_balance("overlap", &OVERLAP) {
        let overlapping = res.ledger.windows(2).any(|w| {
            w[0].subject == w[1].subject
                && w[0].sim == w[1].sim
                && w[1].time < w[0].time + w[0].amt / w[0].rate
        });
        assert!(overlapping, "no two consecutive infusions overlap");
        assert!(mid_window_rows(&res) > 0, "no checked row inside an infusion window");
    }
}

#[test]
fn mass_balance_stop() {
    for res in assert_mass_balance("stop", &STOP) {
        let n_stop = res.decisions.iter().filter(|d| d.outcome.label() == "stop").count();
        assert!(n_stop > 0, "no subject stopped, so the stop path was not exercised");
    }
}

/// The oracle's own sum must include the sink: without it the expected mass is wrong by
/// everything eliminated, so the band fails. Pins that the oracle can fail on its sum.
#[test]
fn mass_balance_oracle_reddens_without_the_sink() {
    let c = Case { total: "central", ..INFUSION };
    let res = run(&c, "rk45");
    let (worst, n) = worst_mass_error(&res, c.base);
    assert!(n > 100);
    assert!(worst > 1e-2, "omitting the sink should break the balance, got {worst:.3e}");
}
