//! NONMEM cross-check for #3762: **an `SS=1` record cancels the `ADDL` doses still due.**
//!
//! NONMEM drops every additional dose due after the `SS=1` record's `TIME`, from any dose
//! row before it and into any compartment. The record decides, not an arrival: a dose due
//! before the record and still in its lag is cancelled too, and so is one due after the
//! record but before a lagged `SS=1` dose arrives. One due at the record's `TIME` is given
//! first, so a record listed before the `SS=1` row sees it (IDs 23-26). ferx kept giving the
//! doses due after the record, silently.
//!
//! The reference is NONMEM 7.6.0, `MAXEVAL=0`, all `$THETA` `FIX`, `FORMAT=s1PE23.16`,
//! `CL = 5, V = 50, KA = 0.8`: `nonmem_anchor/addl_ss1.ctl` (`ADVAN2`) and
//! `addl_ss1_des.ctl` (`ADVAN13 TOL=12`), equal to 8e-11, on `addl_ss1.csv`. The arms are
//! listed in `addl_ss1_gen.py`, which writes it. Evaluation only, so not gated.
//!
//! `addl_round.ctl` is the companion for `t0 + k*II` rounding off the written `TIME`, on
//! `addl_round.csv` (`addl_round_gen.py`): NONMEM gives the dose when `fma(k, II, t0)` is at
//! or below that `TIME`. Its build is arm64, where the compiler fuses the two operations.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::sens::provider::subject_eta_grad;
use ferx_core::{predict, read_nonmem_csv, CompiledModel, Population};

const DATA: &str = "nonmem_anchor/addl_ss1.csv";
const DATA_ROUND: &str = "nonmem_anchor/addl_round.csv";
const TABLE_ROUND: &str = "nonmem_anchor/results/addl_round.tab";
const TABLE: &str = "nonmem_anchor/results/addl_ss1.tab";
const TABLE_DES: &str = "nonmem_anchor/results/addl_ss1_des.tab";

const PARAMS: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 1.0, 1000.0)
  theta TVKA(0.8, 0.01, 20.0)
  omega ETA_CL ~ 0.0
  sigma ADD_ERR ~ 0.1 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA
"#;
const LAG: &str = "  ALAG1 = LAGC\n  ALAG2 = LAGC\n";
const ERROR: &str = "[error_model]\n  DV ~ additive(ADD_ERR)\n";

fn analytic(lag: &str) -> CompiledModel {
    let src = format!(
        "{PARAMS}{lag}[structural_model]\n  \
         pk one_cpt_oral(cl=CL, v=V, ka=KA)\n{ERROR}"
    );
    parse_full_model(&src).expect("analytic model parses").model
}

fn ode(lag: &str) -> CompiledModel {
    let src = format!(
        r#"{PARAMS}{lag}[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  d/dt(depot)   = -KA*depot
  d/dt(central) = KA*depot - CL/V*central
[scaling]
  y = central / V
{ERROR}
[fit_options]
  ode_reltol = 1e-11
  ode_abstol = 1e-11
"#
    );
    parse_full_model(&src).expect("ODE model parses").model
}

fn pop(data: &str) -> Population {
    read_nonmem_csv(std::path::Path::new(data), None, None).expect("dataset loads")
}

/// `(ID, TIME, PRED)` for every observation of a committed NONMEM table.
fn nonmem_obs(path: &str) -> Vec<(String, f64, f64)> {
    let text = std::fs::read_to_string(path).expect("NONMEM table");
    text.lines()
        .skip(2)
        .map(|l| l.split_whitespace().map(|x| x.parse().expect("number")).collect::<Vec<f64>>())
        .filter(|c| c[2] == 0.0)
        .map(|c| (format!("{}", c[0] as i64), c[1], c[3]))
        .collect()
}

fn via_predict(model: &CompiledModel, data: &str) -> Vec<f64> {
    predict(model, &pop(data), &model.default_params)
        .expect("predict")
        .into_iter()
        .map(|p| p.pred)
        .collect()
}

/// The sensitivity walk's value. A subject routed to FD would not exercise it.
fn via_dual(model: &CompiledModel, data: &str) -> Vec<f64> {
    let eta = vec![0.0; model.n_eta];
    pop(data)
        .subjects
        .iter()
        .flat_map(|s| {
            subject_eta_grad(model, s, &model.default_params.theta, &eta)
                .unwrap_or_else(|| panic!("ID {}: routed to FD", s.id))
        })
        .map(|o| o.f)
        .collect()
}

fn assert_matches(label: &str, table: &str, got: &[f64], bound: f64) {
    let want = nonmem_obs(table);
    assert_eq!(got.len(), want.len(), "{label}: observation count");
    let mut worst = 0.0_f64;
    let mut bad = Vec::new();
    for (g, (id, t, w)) in got.iter().zip(&want) {
        let err = (g - w).abs() / (1.0 + w.abs());
        assert!(err.is_finite(), "{label}: ID {id} t={t} non-finite ({g}, {w})");
        if err >= bound {
            bad.push(format!("ID {id} t={t}: ferx {g} vs NONMEM {w} (err {err:.3e})"));
        }
        worst = worst.max(err);
    }
    println!("#3762 {label}: worst err vs NONMEM {worst:.3e} (bound {bound:.0e})");
    assert!(bad.is_empty(), "{label}: {} rows off:\n{}", bad.len(), bad.join("\n"));
}

// Measured on macOS arm64, value and dual alike (err = |ferx − NONMEM| / (1 + |NONMEM|)):
// `[odes]` 1.5e-11, closed form 8.6e-12. The closed form is at 2.7e-16 but for the four
// observations listed before a co-timed `SS=1` row, which run 1e-10 h early (#2568).
// Before #3762, 79 of the 298 rows were off on both engines, by up to 29.
const ODE_BOUND: f64 = 1e-10;
const ANALYTIC_BOUND: f64 = 1e-10;

#[test]
fn closed_form_matches_nonmem() {
    let m = analytic(LAG);
    assert_matches("closed form, predict", TABLE, &via_predict(&m, DATA), ANALYTIC_BOUND);
    assert_matches("closed form, dual", TABLE, &via_dual(&m, DATA), ANALYTIC_BOUND);
}

#[test]
fn ode_matches_nonmem() {
    let m = ode(LAG);
    assert_matches("[odes], predict", TABLE_DES, &via_predict(&m, DATA), ODE_BOUND);
    assert_matches("[odes], dual", TABLE_DES, &via_dual(&m, DATA), ODE_BOUND);
}

#[test]
fn a_record_at_a_rounded_addl_time_matches_nonmem() {
    for (label, m) in [("closed form", analytic("")), ("[odes]", ode(""))] {
        for (path, got) in
            [("predict", via_predict(&m, DATA_ROUND)), ("dual", via_dual(&m, DATA_ROUND))]
        {
            assert_matches(&format!("rounding, {label}, {path}"), TABLE_ROUND, &got, ODE_BOUND);
        }
    }
}
