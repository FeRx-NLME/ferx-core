//! The cumulative hazard of a `hazard = ...` endpoint goes on through an EVID=3/4 reset (#3801).
//!
//! A reset empties the compartments; the subject stays at risk. ferx set the accumulated hazard
//! to 0 there with the compartments, so the time at risk before a reset did not count: an event
//! at 40 after a reset at 24 scored the hazard of the last 16 hours only. A reset that restarts
//! `TIME` is a new follow-up and does start the hazard again (`tests/tte_records_per_subject.rs`).
#![cfg(feature = "survival")]

use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::types::SimOutcome;
use ferx_core::{
    fit, simulate_with_options, vpc_rtte, CompiledModel, FitOptions, FitResult, Population,
    SimulateOptions, VpcRtteOptions,
};
use std::io::Write;

const HEADER: &str = "ID,TIME,DV,AMT,EVID,CMT,TENTRY,WT";
const DRUG: &str = "hazard = H0 * exp(BETA * (central / V))";
const FORWARD: &str = "  type = rtte\n  clock = forward\n";
const RESET: &str = "  type = rtte\n  clock = reset\n";

/// A joint model with `endpoint` lines on `CMT` 2 and `cl` the CL line.
fn joint(endpoint: &str, cl: &str) -> CompiledModel {
    parse_model_string(&format!(
        "[parameters]\n  theta TVCL(1.0, 0.01, 100.0)\n  theta TVV(10.0, 0.1, 500.0)\n  \
         theta TVH0(0.03, 1e-5, 10.0)\n  theta TVBETA(0.25, -10.0, 10.0)\n  \
         sigma PROP_ERR ~ 0.05 (sd)\n[individual_parameters]\n  CL = {cl}\n  V = TVV\n  \
         H0 = TVH0\n  BETA = TVBETA\n[structural_model]\n  ode(obs_cmt=central, \
         states=[central])\n[odes]\n  d/dt(central) = -(CL/V) * central\n[scaling]\n  \
         obs_scale = V\n[event_model]\n  cmt = 2\n{endpoint}\n[error_model]\n  \
         DV ~ proportional(PROP_ERR)\n[fit_options]\n  ode_reltol = 1e-10\n  ode_abstol = 1e-12\n"
    ))
    .expect("parse")
}

fn model(hazard: &str, recurrence: &str) -> CompiledModel {
    joint(&format!("{recurrence}  {hazard}"), "TVCL")
}

/// Rows `ID,TIME,DV,AMT,EVID,CMT[,TENTRY[,WT]]`, padded with `0,70`.
fn read(model: &CompiledModel, rows: &str) -> Population {
    let mut f = tempfile::Builder::new().suffix(".csv").tempfile().unwrap();
    writeln!(f, "{HEADER}").unwrap();
    for row in rows.lines() {
        let pad = ["", ",70", ",0,70"][8 - row.split(',').count()];
        writeln!(f, "{row}{pad}").unwrap();
    }
    read_population_for(model, &None, f.path().to_str().unwrap(), None, None, None, &[])
        .expect("read")
        .0
}

fn score(model: &CompiledModel, pop: &Population) -> FitResult {
    let opts = FitOptions {
        outer_maxiter: 0,
        run_covariance_step: false,
        ode_reltol: 1e-10,
        ode_abstol: 1e-12,
        ..Default::default()
    };
    fit(model, pop, &model.default_params, &opts).unwrap_or_else(|e| panic!("fit refused: {e}"))
}

fn ofv(model: &CompiledModel, rows: &str) -> f64 {
    let v = score(model, &read(model, rows)).ofv;
    assert!(v.is_finite() && v < 1e6, "no score: {v}");
    v
}

const RESET_ROWS: [&str; 2] = ["1,24,.,.,3,1\n", "1,24,.,100,4,1\n"];

/// The records of each kind, split where the reset goes.
const KINDS: [(&str, &str, &str); 4] = [
    ("", "1,0,.,100,1,1\n", "1,40,1,.,0,2\n"),
    ("", "1,0,.,100,1,1\n1,20,0,.,0,2\n", "1,40,2,.,0,2\n"),
    (FORWARD, "1,0,.,100,1,1\n1,10,1,.,0,2\n", "1,40,1,.,0,2\n1,50,0,.,0,2\n"),
    (RESET, "1,0,.,100,1,1\n1,10,1,.,0,2\n", "1,40,1,.,0,2\n1,50,0,.,0,2\n"),
];

/// A hazard no drug reaches does not see a reset at all: with one, a constant `hazard =` scores
/// as without, and as `family = exponential`, for one event, an interval and repeated events.
///
/// Dies on: `H` at 0 after the reset (24 h of 0.03 are lost); a refusal of the interval or of the
/// repeated events across a reset.
#[test]
fn a_constant_hazard_does_not_see_a_reset() {
    for (recurrence, before, after) in KINDS {
        let constant = model("hazard = H0", recurrence);
        let family = model("family = exponential\n  scale = TVH0", recurrence);
        let want = ofv(&family, &format!("{before}{after}"));
        for reset in ["", RESET_ROWS[0], RESET_ROWS[1]] {
            let rows = format!("{before}{reset}{after}");
            for (what, m) in [("hazard", &constant), ("family", &family)] {
                let got = ofv(m, &rows);
                // Measured: 3.6e-15 at worst.
                assert!((got - want).abs() < 1e-10, "{what} {recurrence}{rows}: {got}, {want}");
            }
        }
    }
}

/// The gap clock `TSLE` runs through a reset as well: a hazard that reads it scores as the
/// built-in Weibull under `clock = reset`, with a reset inside a gap and without.
#[test]
fn the_gap_clock_runs_through_a_reset() {
    let (_, before, after) = KINDS[3];
    let gap = model("hazard = (1.5 / 20) * (TSLE / 20)^0.5", RESET);
    let family = model("family = weibull\n  scale = 20\n  shape = 1.5", RESET);
    let want = ofv(&family, &format!("{before}{after}"));
    for reset in ["", RESET_ROWS[0], RESET_ROWS[1]] {
        let got = ofv(&gap, &format!("{before}{reset}{after}"));
        // Measured: 2.6e-8 at worst, also without a reset.
        assert!((got - want).abs() < 1e-7, "{reset}: {got} against {want}");
    }
}

/// NONMEM 7.6.0 with the hazard before each reset added back
/// (`nonmem_anchor/hazard_through_reset.ctl`): one event, an interval-censored event, repeated
/// events, and a censored subject with two resets.
#[test]
fn nonmem_carries_the_hazard_through_a_reset() {
    let csv = std::fs::read_to_string("nonmem_anchor/hazard_through_reset.csv").unwrap();
    let phi = std::fs::read_to_string("nonmem_anchor/results/hazard_through_reset.phi").unwrap();
    let obj: Vec<f64> = phi
        .lines()
        .skip(2)
        .map(|l| l.split_whitespace().last().unwrap().parse().expect("a number"))
        .collect();
    assert_eq!(obj.len(), 4);
    for (i, want) in obj.iter().enumerate() {
        let id = format!("{}", i + 1);
        // ferx reads neither the EVID=2 rows, which save the hazard in NONMEM, nor MDV and KIND.
        let rows: String = csv
            .lines()
            .skip(1)
            .map(|l| l.split(',').collect::<Vec<_>>())
            .filter(|f| f[0] == id && f[4] != "2")
            .map(|f| format!("{}\n", f[..6].join(",")))
            .collect();
        let m = model(DRUG, if i == 2 { FORWARD } else { "" });
        let got = ofv(&m, &rows);
        println!("ID {id}: ferx {got}, NONMEM {want}, gap {:e}", got - want);
        // Measured: 8.5e-10 at worst.
        assert!((got - want).abs() < 1e-8, "ID {id}: ferx {got}, NONMEM {want}");
    }
}

/// `TENTRY` at the reset gives the hazard since the reset, which is what a hazard compartment in
/// NONMEM holds without the add-back, and what ferx scored before.
#[test]
fn an_entry_at_the_reset_counts_from_the_reset() {
    let m = model(DRUG, "");
    let late = ofv(&m, "1,0,.,100,1,1\n1,24,.,100,4,1\n1,40,1,.,0,2,24\n");
    let alone = ofv(&m, "1,0,.,100,1,1\n1,16,1,.,0,2\n");
    assert!((late - alone).abs() < 1e-7, "{late} against {alone}");
    // Two records that meet at the reset are the whole follow-up.
    let whole = ofv(&m, "1,0,.,100,1,1\n1,24,.,100,4,1\n1,40,1,.,0,2\n");
    let parts = "1,0,.,100,1,1\n1,24,0,.,0,2\n1,24,.,100,4,1\n1,40,1,.,0,2,24\n";
    assert!((ofv(&m, parts) - whole).abs() < 1e-7, "{} against {whole}", ofv(&m, parts));
    assert!((whole - alone).abs() > 1.0, "the first 24 h count: {whole} against {alone}");
}

/// Without a reset after the first record nothing changes: an EVID=4 first row is an EVID=1 row.
#[test]
fn an_evid4_first_row_is_a_dose() {
    let m = model(DRUG, "");
    for t in ["0", "5"] {
        let rows = |evid: u8| format!("1,{t},.,100,{evid},1\n1,40,1,.,0,2\n");
        assert_eq!(ofv(&m, &rows(4)).to_bits(), ofv(&m, &rows(1)).to_bits(), "first row at {t}");
    }
}

/// The covariate on CL that changes at the reset does not reach a constant hazard, so that still
/// scores as without the reset.
#[test]
fn a_time_varying_covariate_keeps_the_hazard() {
    let m = joint("  hazard = H0", "TVCL * (WT / 70)");
    let run = |reset: &str| ofv(&m, &format!("1,0,.,100,1,1,0,70\n{reset}1,30,1,.,0,2,0,90\n"));
    let (with, without) = (run("1,24,.,.,3,1,0,90\n"), run(""));
    assert!((with - without).abs() < 1e-7, "{with} against {without}");
}

/// Event times drawn over a reset: the constant hazard's are those drawn without it, for one
/// event and for repeated events on either clock, and the drug-driven share of subjects with an
/// event by 40 is `1 - exp(-H(40))` with the hazard of both periods.
#[test]
fn simulate_draws_through_a_reset() {
    let opts = SimulateOptions { seed: Some(7), horizon: Some(40.0), ..Default::default() };
    let draw = |m: &CompiledModel, reset: &str, n: usize| {
        let pop = read(m, &format!("1,0,.,100,1,1\n{reset}1,40,1,.,0,2\n"));
        simulate_with_options(m, &pop, &m.default_params, n, &opts)
            .expect("simulate")
            .into_iter()
            .filter_map(|r| match r.outcome {
                SimOutcome::Event { time, observed } => Some((r.sim, time, observed)),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    for recurrence in ["", FORWARD, RESET] {
        let m = model("hazard = H0", recurrence);
        let (with, without) = (draw(&m, RESET_ROWS[1], 50), draw(&m, "", 50));
        assert_eq!(with.len(), without.len(), "{recurrence}");
        assert!(without.iter().any(|e| e.2 && e.1 > 24.0), "events after the reset");
        for (a, b) in with.iter().zip(&without) {
            assert!(a.2 == b.2 && (a.1 - b.1).abs() < 1e-5, "{recurrence}: {a:?} against {b:?}");
        }
    }
    let m = model(DRUG, "");
    // A censored record scores 2 H(40).
    let h = ofv(&m, "1,0,.,100,1,1\n1,24,.,100,4,1\n1,40,0,.,0,2\n") / 2.0;
    let want = 1.0 - (-h).exp();
    let n = 2000;
    let share = draw(&m, RESET_ROWS[1], n).iter().filter(|e| e.2).count() as f64 / n as f64;
    let se = (want * (1.0 - want) / n as f64).sqrt();
    println!("share {share}, exact {want}, se {se}");
    assert!((share - want).abs() < 4.0 * se, "share {share}, exact {want}");
}

/// `vpc_rtte` simulates the same subjects, so it runs over a reset as well.
#[test]
fn vpc_rtte_runs_over_a_reset() {
    let m = model(DRUG, FORWARD);
    let rows = "1,0,.,100,1,1\n1,10,1,.,0,2\n1,24,.,100,4,1\n1,40,1,.,0,2\n1,50,0,.,0,2\n";
    let pop = read(&m, rows);
    let opts = VpcRtteOptions { n_sim: 25, ..Default::default() };
    vpc_rtte(&m, &pop, &m.default_params, &opts).expect("vpc_rtte over a reset");
}
