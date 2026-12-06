//! NONMEM cross-check for #1609: **an in-order EVID=3/4 reset inside a running infusion or
//! `ADDL` train stays at its written time, and cancels the `ADDL` doses still due.**
//!
//! Before #1609 the reader moved such a reset past the running dose's end (its occasion
//! watermark folded in infusion ends and `ADDL` doses), and every later row of the subject
//! with it. A term that reads the engine clock then saw a shifted time: `t` in `[odes]`
//! (NONMEM's `$DES` `T`) was off by up to 14 %. `TIME` in `[individual_parameters]` reads
//! the written clock since #1969, so the `reset_window.ctl` twin cannot see #1609; it
//! is kept as the control showing nothing else moved. The `reset_window_des.ctl` arm is the
//! one that dies on the old reader.
//!
//! The reference is NONMEM 7.6.0 (`nm3`, `anchor` build), `MAXEVAL=0`, all `$THETA` `FIX`,
//! `FORMAT=s1PE23.16`, `CL = 2, V = 20, KA = 0.15`, `AMT = 100` into the depot:
//! `nonmem_anchor/reset_window{,_des}.ctl` on `reset_window.csv` (written by
//! `reset_window_gen.py`), and `reset_window_focei.ctl` (`METHOD=1 INTER POSTHOC`,
//! `ω²_CL = 0.09`) on `reset_window_focei.csv`, whose `DV` was simulated once by
//! `reset_window_focei_sim.ctl` (seed 16091609). Every cell is multi-dose with drug still in
//! the body, and every reset is followed by a dose. Observations at 2, 6, 9.5, 11, 14, 17,
//! 19, 20, 24.5, 26, 30, 36.5, 42.
//!
//! | ID | data | old reader moved the reset to |
//! |---|---|---|
//! | 1 | 100 q12h `ADDL=3` from 0, EVID=3 at 18, bolus 100 at 24 | 37 |
//! | 2 | control: `ADDL=1` (train ends at 12), same reset and later dose | 18 (unmoved) |
//! | 3 | no reset | – |
//! | 4 | as 1, EVID=4 (50) at 18 | 37 |
//! | 5 | train 0/12/24/36, EVID=3 at 24, on the implied dose; bolus at 30.5 | 37 |
//! | 12 | bolus 0, depot infusion rate 25 at 9 (ends 13), EVID=3 at 10, bolus 16 | 14 |
//! | 13 | control: same, rate 200 (ends 9.5) | 10 (unmoved) |
//! | 14 | as 12, infusion into central | 14 |
//! | 15 | `ADDL=2` 2 h infusion train q12h, EVID=3 at 13, inside the 2nd window; bolus 20 | 25 |
//! | 16 | restarting clock: EVID=4 at written 0 after records at 0–12 | moved (restart) |
//!
//! ID 16 restarts `TIME`; the reader must move it, and `t` in `[odes]` then reads the
//! moved clock (#1978, open), so the `$DES` arm skips it. The FOCEI dataset leaves it out.
//! Evaluation only — not gated.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::sens::provider::subject_eta_grad;
use ferx_core::sim::adaptive::{ControllerCtx, DoseAction};
use ferx_core::types::FitOptions;
use ferx_core::{
    fit, predict, read_nonmem_csv, simulate_adaptive, AdaptiveSimulateOptions, CompiledModel,
    Population,
};

const DATA: &str = "nonmem_anchor/reset_window.csv";
const DATA_FOCEI: &str = "nonmem_anchor/reset_window_focei.csv";
const TABLE_TIME: &str = "nonmem_anchor/results/reset_window.tab";
const TABLE_DES: &str = "nonmem_anchor/results/reset_window_des.tab";
/// `reset_window_focei.ext`, the `-1000000000` row's `OBJ`.
const NM_OFV_FOCEI: f64 = -378.07557422700853;

/// The restart cell, judged by #1978, not here.
const RESTART: &[&str] = &["16"];

const PARAMS: &str = r#"
[parameters]
  theta TVCL(2.0, 0.01, 50.0)
  theta TVV(20.0, 0.5, 200.0)
  theta TVKA(0.15, 0.005, 20.0)
  omega ETA_CL ~ 0.0
  sigma ADD_ERR ~ 0.1 (sd)
"#;

/// `CL = θ·(1 + 0.02·TIME)`: NONMEM's `reset_window.ctl`.
fn time_analytic() -> CompiledModel {
    let src = format!(
        r#"{PARAMS}
[individual_parameters]
  CL = TVCL * (1 + 0.02 * TIME) * exp(ETA_CL)
  V  = TVV
  KA = TVKA
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[error_model]
  DV ~ additive(ADD_ERR)
"#
    );
    parse_full_model(&src).expect("analytic model parses").model
}

/// The `$DES` model: `t` in `[odes]` is NONMEM's `T`. `omega` / `sigma` follow `pars`.
fn des_src(pars: &str) -> String {
    format!(
        r#"{pars}
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA
[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  d/dt(depot)   = -KA*depot
  d/dt(central) = KA*depot - CL * (1 + 0.02 * t) / V * central
[scaling]
  y = central / V
[error_model]
  DV ~ additive(ADD_ERR)
[fit_options]
  method = focei
  covariance = false
  ode_reltol = 1e-11
  ode_abstol = 1e-11
"#
    )
}

fn des() -> CompiledModel {
    parse_full_model(&des_src(PARAMS)).expect("ODE model parses").model
}

fn pop() -> Population {
    read_nonmem_csv(std::path::Path::new(DATA), None, None).expect("dataset loads")
}

/// `(ID, TIME, PRED)` for every observation of a committed NONMEM table (`PRED` is the
/// last column).
fn nonmem_obs(path: &str) -> Vec<(String, f64, f64)> {
    let text = std::fs::read_to_string(path).expect("NONMEM table");
    text.lines()
        .skip(2)
        .map(|l| l.split_whitespace().map(|x| x.parse().expect("number")).collect::<Vec<f64>>())
        .filter(|c| c[2] == 0.0)
        .map(|c| (format!("{}", c[0] as i64), c[1], *c.last().unwrap()))
        .collect()
}

/// Assert the engine's `(ID, TIME, value)` rows reproduce NONMEM to `bound` in
/// `|Δ| / (1 + |NONMEM|)`, outside `skip`. Every value is asserted finite before it is
/// folded; every miss is listed; a skipped ID absent from the data fails.
fn assert_matches(label: &str, table: &str, got: &[(String, f64, f64)], bound: f64, skip: &[&str]) {
    let want = nonmem_obs(table);
    assert_eq!(got.len(), want.len(), "{label}: observation count");
    let mut worst = 0.0_f64;
    let mut bad = Vec::new();
    let mut skipped = std::collections::BTreeSet::new();
    for ((gid, gt, g), (id, t, w)) in got.iter().zip(&want) {
        assert!(
            gid == id && (gt - t).abs() < 1e-12,
            "{label}: row order ({gid}, {gt}) vs NONMEM ({id}, {t})"
        );
        if skip.contains(&id.as_str()) {
            skipped.insert(id.clone());
            continue;
        }
        let err = (g - w).abs() / (1.0 + w.abs());
        assert!(err.is_finite(), "{label}: ID {id} t={t} non-finite ({g}, {w})");
        if !(err < bound) {
            bad.push(format!("ID {id} t={t}: ferx {g} vs NONMEM {w} (err {err:.3e})"));
        }
        worst = worst.max(err);
    }
    assert_eq!(skipped.len(), skip.len(), "{label}: a skipped ID is not in the data");
    println!(
        "#1609 {label}: worst err vs NONMEM {worst:.3e} (bound {bound:.0e}, skipped {skip:?})"
    );
    assert!(
        bad.is_empty(),
        "{label}: {} rows off (a reset inside a running dose must stay at its written time):\n{}",
        bad.len(),
        bad.join("\n")
    );
}

fn via_predict(model: &CompiledModel) -> Vec<(String, f64, f64)> {
    predict(model, &pop(), &model.default_params)
        .expect("predict")
        .into_iter()
        .map(|p| (p.id, p.time, p.pred))
        .collect()
}

/// A dual walk's value (`o.f`), paired with the written times `predict` reports. Asserts
/// every subject stays on `subject_eta_grad`'s dual walk: an FD-routed subject would make
/// this leg FD-of-f64 and blind to the dual walk.
fn via_dual(model: &CompiledModel) -> Vec<(String, f64, f64)> {
    let eta = vec![0.0; model.n_eta];
    let mut out = Vec::new();
    for s in &pop().subjects {
        let r = subject_eta_grad(model, s, &model.default_params.theta, &eta)
            .unwrap_or_else(|| panic!("ID {}: routed to FD, the dual walk is not exercised", s.id));
        out.extend(r.into_iter().map(|o| (s.id.clone(), o.f)));
    }
    let raw: Vec<f64> = via_predict(model).into_iter().map(|r| r.1).collect();
    assert_eq!(out.len(), raw.len(), "row count vs predict");
    out.into_iter().zip(raw).map(|((id, v), t)| (id, t, v)).collect()
}

/// `simulate_adaptive` with a controller that never doses, at η = 0 (`omega ~ 0.0`, #1605).
fn via_adaptive(model: &CompiledModel) -> Vec<(String, f64, f64)> {
    let mut opts = AdaptiveSimulateOptions::default();
    opts.seed = Some(1);
    opts.decision_times = vec![21.0];
    let res = simulate_adaptive(
        model,
        &pop(),
        &model.default_params,
        1,
        || |_: &ControllerCtx| -> Vec<DoseAction> { Vec::new() },
        &opts,
    )
    .expect("adaptive sim runs and passes the frozen-replay verifier");
    assert!(res.ledger.is_empty(), "the no-op controller dosed");
    res.trajectories.into_iter().map(|r| (r.id, r.time, r.ipred)).collect()
}

// Measured at the fix on macOS arm64 (err = |ferx − NONMEM| / (1 + |NONMEM|)): ODE predict
// 2.28e-12, ODE dual 2.30e-12, adaptive 2.30e-12 (43× under `ODE_BOUND`); analytic value and
// dual 1.03e-13 (10× under `ANALYTIC_BOUND`, NONMEM's own `ADVAN2` floor here). The old
// reader put the `$DES` arm off by 1.37e-1 at worst and 3.1e-2 at least (IDs 12 / 14).
const ODE_BOUND: f64 = 1e-10;
const ANALYTIC_BOUND: f64 = 1e-12;

/// The table itself straddles what the old reader keyed on. IDs 1 and 2 differ only in
/// `ADDL` (a train still running at the reset, or ended before it), and 12 and 13 only in
/// the infusion rate (still running at the reset, or ended): the old reader moved the first
/// of each pair and not the second. NONMEM reads each pair identically from the reset on,
/// because a reset cuts the running infusion and cancels the `ADDL` doses still due. ID 3
/// (no reset) shows the table would see those doses if they were kept.
#[test]
fn the_nonmem_table_reads_the_running_dose_as_cut() {
    let want = nonmem_obs(TABLE_DES);
    let from = |id: &str, t0: f64| -> Vec<f64> {
        want.iter().filter(|(i, t, _)| i == id && *t >= t0).map(|r| r.2).collect()
    };
    for (a, b, t0) in [("1", "2", 18.0), ("12", "13", 10.0)] {
        let (x, y) = (from(a, t0), from(b, t0));
        assert!(!x.is_empty() && x.len() == y.len(), "IDs {a}/{b}");
        let gaps: Vec<f64> = x.iter().zip(&y).map(|(p, q)| (p - q).abs()).collect();
        assert!(gaps.iter().all(|e| e.is_finite()), "IDs {a}/{b} finite: {x:?} {y:?}");
        let gap = gaps.iter().copied().fold(0.0, f64::max);
        assert!(gap < 1e-12, "IDs {a}/{b} must agree from the reset at {t0} on (gap {gap:e})");
    }
    let (cut, live) = (from("1", 19.0), from("3", 19.0));
    assert!(cut.iter().zip(&live).all(|(c, l)| l - c > 2.0), "ID 3 keeps the train: {live:?}");
}

// ID 16 included: `TIME` in `[individual_parameters]` reads the written clock (#1969), and
// this term matched NONMEM before #1609 too.
#[test]
fn analytic_time_term_matches_nonmem() {
    assert_matches(
        "analytic TIME",
        TABLE_TIME,
        &via_predict(&time_analytic()),
        ANALYTIC_BOUND,
        &[],
    );
}

#[test]
fn analytic_dual_matches_nonmem() {
    assert_matches("analytic dual", TABLE_TIME, &via_dual(&time_analytic()), ANALYTIC_BOUND, &[]);
}

// The old reader: ID 1 1.1e-1, 4 1.4e-1, 5 7.4e-2, 12 / 14 3.1e-2, 15 9.5e-2.
#[test]
fn ode_t_in_odes_matches_nonmem() {
    assert_matches("ODE t", TABLE_DES, &via_predict(&des()), ODE_BOUND, RESTART);
}

#[test]
fn ode_dual_t_in_odes_matches_nonmem() {
    assert_matches("ODE dual t", TABLE_DES, &via_dual(&des()), ODE_BOUND, RESTART);
}

#[test]
fn adaptive_driver_t_in_odes_matches_nonmem() {
    assert_matches("adaptive t", TABLE_DES, &via_adaptive(&des()), ODE_BOUND, RESTART);
}

/// FOCEI at `MAXEVAL=0`: the inner optimizer finds each η̂ and the objective is scored on
/// the geometry the reader built. Measured: Δ 2.7e-9 (365× under `OFV_BOUND`); the old
/// reader gave −335.6016, 42 units off.
#[test]
fn focei_objective_matches_nonmem() {
    let pars = PARAMS
        .replace("omega ETA_CL ~ 0.0", "omega ETA_CL ~ 0.09")
        .replace("sigma ADD_ERR ~ 0.1 (sd)", "sigma ADD_ERR ~ 0.01 (variance)");
    let parsed = parse_full_model(&des_src(&pars)).expect("FOCEI model parses");
    let pop = read_nonmem_csv(std::path::Path::new(DATA_FOCEI), None, None).expect("data loads");
    let options = FitOptions { outer_maxiter: 0, ..parsed.fit_options.clone() };
    let result = fit(&parsed.model, &pop, &parsed.model.default_params, &options).expect("fit");
    assert!(result.ofv.is_finite(), "OFV {}", result.ofv);
    println!("#1609 FOCEI warnings: {:?}", result.warnings);
    let delta = (result.ofv - NM_OFV_FOCEI).abs();
    println!("#1609 FOCEI OFV: ferx {:.8} vs NONMEM {NM_OFV_FOCEI:.8} (Δ {delta:.3e})", result.ofv);
    assert!(delta < OFV_BOUND, "OFV {} vs NONMEM {NM_OFV_FOCEI} (Δ {delta:.3e})", result.ofv);
}

const OFV_BOUND: f64 = 1e-6;
