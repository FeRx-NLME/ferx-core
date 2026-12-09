//! NONMEM cross-check for #3470: **an EVID=3/4 reset written at the same `TIME` as the
//! record before it (a tie) runs at that `TIME`, after the tied records, and cuts the
//! infusion or `ADDL` train still running.**
//!
//! Before #3470 the reader treated a tie like a restart: it moved the reset past the latest
//! event, a running infusion's end or `ADDL` dose included, and every later row of the
//! subject with it. A term that reads the engine clock then saw a shifted time: `t` in
//! `[odes]` (NONMEM's `$DES` `T`) was off by up to 1.24e-1 on the tie IDs. `TIME` in
//! `[individual_parameters]` reads the written clock since #1969, so the `reset_tie.ctl`
//! twin cannot see #3470; it is kept as the control showing nothing else moved. The
//! `reset_tie_des.ctl` arm is the one that dies on the old reader.
//!
//! The reader now runs a tied reset `RESET_TIE_GAP` (1e-10 h) after the tied record. One
//! ULP was measured and rejected: the dual walk and the adaptive driver then matched the
//! reset to the tied record's break and fired it before a co-timed observation (IDs 6, 13,
//! 15, 17; err up to 4.8).
//!
//! The reference is NONMEM 7.6.0 (`nm3`, `anchor` build), `MAXEVAL=0`, all `$THETA` `FIX`,
//! `FORMAT=s1PE23.16`, `CL = 2, V = 20, KA = 0.15`, `AMT = 100` into the depot unless
//! noted: `nonmem_anchor/reset_tie{,_des}.ctl` on `reset_tie.csv` (written by
//! `reset_tie_gen.py`), and `reset_tie_focei.ctl` (`METHOD=1 INTER POSTHOC`, `ω²_CL = 0.09`)
//! on `reset_tie_focei.csv`, whose `DV` was simulated once by `reset_tie_focei_sim.ctl`
//! (seed 34703470). Rows are in file order.
//!
//! | ID | rows at the tie (file order) | role |
//! |---|---|---|
//! | 1 | `ADDL` 0/12/24/36; obs 18, `EVID=3` 18; bolus 30 | the issue's case |
//! | 2 | as 1, `EVID=4` (50) at 18 | EVID=4 |
//! | 3 | `EVID=3` 18, then obs 18 | control: in-order reset (#1609) |
//! | 4 | no reset | control: train live |
//! | 5 | depot bolus 18, `EVID=3` 18 | tied to a dose record |
//! | 6 | obs 24 (on an implied depot dose), `EVID=3` 24 | tied on an implied dose |
//! | 7 / 8 | depot / central infusion 14–22; obs 18, `EVID=3` 18 | running infusion |
//! | 9 | `ADDL=2` 2 h infusion train; obs 13, `EVID=3` 13 | infusion train |
//! | 10 | obs 18, obs 18, `EVID=3` 18, obs 18 | rows after the reset at the same `TIME` |
//! | 11 | obs 18, `EVID=3` 18, bolus 18, obs 18 | dose after the reset at the same `TIME` |
//! | 12 | restart (`EVID=4` at `TIME` 0), then obs 9, `EVID=3` 9 | restart, then a tie |
//! | 13 / 14 | central `ADDL`; obs 24, `EVID=3` 24 / no reset | implied dose before a tied obs |
//! | 15 | central bolus 18, obs 18, `EVID=3` 18 | dose, obs, reset |
//! | 16 / 17 | as 1 / 15 at `TIME` 1 | below the 1e-15 break dedup |
//!
//! ID 12 restarts `TIME`; the reader must move it, and `t` in `[odes]` then reads the moved
//! clock (#1978, open), so the `$DES` arms skip it. The FOCEI dataset leaves it out.
//! Evaluation only — not gated.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::sens::provider::subject_eta_grad;
use ferx_core::sim::adaptive::{ControllerCtx, DoseAction};
use ferx_core::types::FitOptions;
use ferx_core::{
    fit, predict, read_nonmem_csv, simulate_adaptive, AdaptiveSimulateOptions, CompiledModel,
    Population,
};

const DATA: &str = "nonmem_anchor/reset_tie.csv";
const DATA_FOCEI: &str = "nonmem_anchor/reset_tie_focei.csv";
const TABLE_TIME: &str = "nonmem_anchor/results/reset_tie.tab";
const TABLE_DES: &str = "nonmem_anchor/results/reset_tie_des.tab";
/// `reset_tie_focei.ext`, the `-1000000000` row's `OBJ`.
const NM_OFV_FOCEI: f64 = -707.22810443627009;

/// The restart cell, judged by #1978, not here.
const RESTART: &[&str] = &["12"];

const PARAMS: &str = r#"
[parameters]
  theta TVCL(2.0, 0.01, 50.0)
  theta TVV(20.0, 0.5, 200.0)
  theta TVKA(0.15, 0.005, 20.0)
  omega ETA_CL ~ 0.0
  sigma ADD_ERR ~ 0.1 (sd)
"#;

/// `CL = θ·(1 + 0.02·TIME)`: NONMEM's `reset_tie.ctl`.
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
        "#3470 {label}: worst err vs NONMEM {worst:.3e} (bound {bound:.0e}, skipped {skip:?})"
    );
    assert!(
        bad.is_empty(),
        "{label}: {} rows off (a tied reset must run at its written time, after the tied \
         records):\n{}",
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
    opts.decision_times = vec![40.0];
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

// Worst `|Δ|/(1+|PRED|)` measured at the fix, the same on macOS arm64 and Linux aarch64:
// analytic value and dual 3.151e-14, ODE predict 2.727e-12, ODE dual 2.749e-12, adaptive
// 2.749e-12; bounds keep ≥ 30× headroom. On the old reader the three `$DES` arms read 1.239e-1 (the `TIME` twin
// stays at 3.151e-14); with a 1-ULP gap instead of `RESET_TIE_GAP` the ODE dual and the
// adaptive arms read 4.750 (ODE predict 2.653e-12).
const ODE_BOUND: f64 = 1e-10;
const ANALYTIC_BOUND: f64 = 1e-12;

/// The table itself straddles what the old reader keyed on. IDs 1, 5, 7, 8 and 10 tie the
/// reset with an earlier record at 18; ID 3 writes the reset before its observation at 18,
/// which the old reader already left in place (#1609). NONMEM reads all of them identically
/// after 18, because a tied reset runs at its written `TIME` and cuts the running dose.
/// ID 4 (no reset) shows the table would see the train if it were kept. The tied
/// observation reads the pre-reset state: ID 1 at 18 equals ID 4 at 18.
#[test]
fn the_nonmem_table_runs_a_tied_reset_at_its_time() {
    let want = nonmem_obs(TABLE_DES);
    let after = |id: &str, t0: f64| -> Vec<f64> {
        want.iter().filter(|(i, t, _)| i == id && *t > t0).map(|r| r.2).collect()
    };
    let at = |id: &str, t0: f64| -> f64 {
        want.iter().find(|(i, t, _)| i == id && *t == t0).expect("row").2
    };
    let control = after("3", 18.0);
    assert!(!control.is_empty());
    for id in ["1", "5", "7", "8", "10"] {
        let x = after(id, 18.0);
        assert_eq!(x.len(), control.len(), "ID {id}");
        let gaps: Vec<f64> = x.iter().zip(&control).map(|(p, q)| (p - q).abs()).collect();
        assert!(gaps.iter().all(|e| e.is_finite()), "ID {id} finite: {x:?}");
        let gap = gaps.iter().copied().fold(0.0, f64::max);
        assert!(gap < 1e-12, "ID {id} must equal ID 3 after the reset at 18 (gap {gap:e})");
    }
    let live = after("4", 18.0);
    assert!(control.iter().zip(&live).all(|(c, l)| l - c > 2.0), "ID 4 keeps the train: {live:?}");
    let (tied, open) = (at("1", 18.0), at("4", 18.0));
    assert!(tied > 1.0 && (tied - open).abs() < 1e-12, "ID 1 at 18 reads pre-reset: {tied} {open}");
}

// ID 12 included: `TIME` in `[individual_parameters]` reads the written clock (#1969), and
// this term matched NONMEM before #3470 too.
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
/// the geometry the reader built.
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
    println!("#3470 FOCEI warnings: {:?}", result.warnings);
    // A tie subject routed to FD would leave the OFV to the FD path and this anchor blind to
    // the analytic chain (#3510 review r1, row 2); at `outer_maxiter = 0` the FD EBEs give the
    // same OFV, so only the reported route tells them apart. The model-level route is the
    // `gradient_method_inner` label: a model put on FD as a whole emits no warning.
    println!(
        "#3470 FOCEI routes: inner {:?}, outer {:?}",
        result.gradient_method_inner, result.gradient_method_outer
    );
    // Exact, not `contains`: a mixed label ("analytic ×k, FD ×m") also names the analytic route.
    assert_eq!(
        result.gradient_method_inner,
        ferx_core::build_info::GradientMethodKind::Analytic.as_str(),
        "the inner gradient is not analytic for every subject"
    );
    // The per-subject route, which that label cannot see, is in the warnings. One phrase per
    // producer, as it is written:
    // the inner (`fd_fallback_warning`), the outer (`outer_fd_fallback_warning`) and the
    // compiled plan (`plan_fd_fallback_warning`) each count the subjects they put on FD.
    let fd: Vec<&String> = result
        .warnings
        .iter()
        .filter(|w| {
            w.contains("use finite-difference inner gradients")
                || w.contains("could not be given the exact analytic outer gradient")
                || w.contains("W_PLAN_FD_FALLBACK")
        })
        .collect();
    assert!(fd.is_empty(), "the fit fell back to FD: {fd:?}");
    let delta = (result.ofv - NM_OFV_FOCEI).abs();
    println!("#3470 FOCEI OFV: ferx {:.8} vs NONMEM {NM_OFV_FOCEI:.8} (Δ {delta:.3e})", result.ofv);
    assert!(delta < OFV_BOUND, "OFV {} vs NONMEM {NM_OFV_FOCEI} (Δ {delta:.3e})", result.ofv);
}

// Measured Δ 1.970e-7 at the fix, the same on macOS arm64 and Linux aarch64; 6.084e1 on
// the old reader, 1.927 with a 1-ULP gap.
const OFV_BOUND: f64 = 1e-6;
