//! #1920 — an ODE-accumulated (drug-driven) hazard integrates a `TIME`-dependent
//! disposition per record, as the Gaussian predictions do.
//!
//! Until #1920 `survival::ode_cumhaz_hazard` (the TTE objective's dedicated engine and
//! `predict_survival`) and `survival::draw_ode_tte_latent` (`simulate()`'s event times)
//! integrated the whole timeline under one `$PK` snapshot at `TIME = 0`, and #1853 refused
//! such a model. The hazard pass now runs `$PK` at every record and integrates the interval
//! ending at a record under that record's snapshot — the event row included, since NONMEM
//! runs `$PK` there too.
//!
//! ## The oracle
//!
//! `CL = TVCL·(1 + KT·TIME)`, `TVCL = 1`, `V = 10`, a 100 mg bolus at `t = 0`, records at
//! 1, 8 and an exact event at 20, `hazard = H0·exp(BETA·central/V)`. Under the per-record
//! convention the concentration is piecewise exponential (`CL` = 1.05 on `(0, 1]`, 1.4 on
//! `(1, 8]`, 2.0 on `(8, 20]`), so `H` is a one-dimensional quadrature of a closed form:
//! composite Simpson, 20 000 panels per piece, in Python, outside both engines.
//!
//! | quantity | per record (oracle) | frozen at `TIME = 0` (before #1920) |
//! |---|---|---|
//! | `central(8)/V`  | 3.37901785895  | 4.49328964117 |
//! | `central(20)/V` | 0.306537584292 | 1.35335283237 |
//! | `H(1)`  | 0.0516989015881 | |
//! | `H(8)`  | 0.303520308840  | |
//! | `H(20)` | 0.577304587464  | 0.635569335705 |
//! | `h(20)` | 0.0206225684509 | |
//! | `−log L` (exact event @20) | 4.45867383446 | 4.412257057897 |
//!
//! NONMEM (`$DES` with the accumulator as a compartment, `$PK` reading `TIME`) computes the
//! same convention: `nonmem_anchor/pktte_tdep_pk.ctl`, compared in
//! `tests/pktte_tdep_pk_nonmem_anchor.rs`.

#![cfg(feature = "survival")]

mod common;

use ferx_core::api::{read_population_for, simulate_with_options};
use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::types::{CompiledModel, Population};
use ferx_core::{
    check_model_data, fit, predict, predict_survival, validate_model_file, EstimationMethod,
    FitOptions, SimulateOptions,
};
use std::io::Write;

/// `CL_EXPR` is spliced into `CL`; everything else is held fixed so the arms differ in
/// nothing but that one line.
const MODEL: &str = r"
[parameters]
  theta TVCL(1.0, FIX)
  theta TVV(10.0, FIX)
  theta TVKT(0.05, FIX)
  theta TVH0(0.02, FIX)
  theta TVBETA(0.1, FIX)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.01

[individual_parameters]
  CL   = CL_EXPR
  V    = TVV
  H0   = TVH0
  BETA = TVBETA

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -(CL/V) * central

[scaling]
  obs_scale = V

[event_model]
  cmt    = 2
  hazard = H0 * exp(BETA * (central / V))

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method     = focei
  maxiter    = 0
  ode_reltol = 1e-10
  ode_abstol = 1e-12
";

/// A 100 mg bolus at 0, PK observations at 1 and 8 (CMT 1), an exact event at 20 (CMT 2).
const DATA: &str = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,SS,II\n\
                    1,0,.,1,100,1,0,1,0,0\n\
                    1,1,9,0,.,1,0,0,0,0\n\
                    1,8,4,0,.,1,0,0,0,0\n\
                    1,20,1,0,0,2,0,0,0,0\n";

const TIME_CL: &str = "TVCL * (1.0 + TVKT * TIME) * exp(ETA_CL)";
const FREE_CL: &str = "TVCL * exp(ETA_CL)";

fn model(cl: &str) -> CompiledModel {
    parse_model_string(&MODEL.replace("CL_EXPR", cl)).expect("the joint PK-TTE model parses")
}

fn population(model: &CompiledModel) -> Population {
    let mut f = tempfile::NamedTempFile::new().expect("create temp csv");
    f.write_all(DATA.as_bytes()).expect("write temp csv");
    let path = f.path().to_str().expect("temp path is utf-8");
    let (pop, _) = read_population_for(model, &None, path, None, None, None, &[])
        .expect("endpoint-routed load must succeed");
    assert_eq!(pop.subjects.len(), 1, "fixture is a single subject");
    pop
}

fn fit_opts() -> FitOptions {
    FitOptions {
        method: EstimationMethod::FoceI,
        outer_maxiter: 0,
        run_covariance_step: false,
        threads: Some(2),
        ode_reltol: 1e-10,
        ode_abstol: 1e-12,
        ..FitOptions::default()
    }
}

/// `(H, h)` at each of `times`, from `predict_survival` (η = 0).
fn curves(m: &CompiledModel, times: &[f64]) -> Vec<(f64, f64)> {
    let rows = predict_survival(m, &population(m), &m.default_params, times)
        .expect("predict_survival must accept a TIME-dependent disposition (#1920)");
    times
        .iter()
        .map(|&t| {
            let r = rows.iter().find(|r| r.cmt == 2 && r.time == t).expect("a CMT 2 row");
            (r.cum_hazard, r.hazard)
        })
        .collect()
}

/// **The numerical test.** `H` at every record and `h` and `−log L` at the event match the
/// per-record closed form. Measured worst relative error 4.1e-12 (`H(8)`; `h(20)` 3.1e-12,
/// `−log L` 3.5e-12 absolute) at the 1e-10 / 1e-12 solver tolerances; the 1e-10 bound
/// leaves 24× headroom. The frozen pass
/// (`H(20) = 0.6356`) misses by 10 %, so every row here dies on a regression to it.
#[test]
fn the_hazard_pass_reads_the_disposition_per_record() {
    let m = model(TIME_CL);
    let got = curves(&m, &[1.0, 8.0, 20.0]);
    let want_h_cum = [0.051698901588061875, 0.30352030884041004, 0.5773045874640098];
    for (i, (&(cum, _), want)) in got.iter().zip(want_h_cum).enumerate() {
        assert!(cum.is_finite(), "H at record {i} must be finite, got {cum}");
        let rel = (cum - want).abs() / want;
        assert!(rel < 1e-10, "H at record {i}: ferx {cum} vs closed form {want} (rel {rel:e})");
    }
    let (cum20, haz20) = got[2];
    let want_haz = 0.02062256845094349;
    let rel_h = (haz20 - want_haz).abs() / want_haz;
    assert!(rel_h < 1e-10, "h(20): ferx {haz20} vs closed form {want_haz} (rel {rel_h:e})");
    let nll = cum20 - haz20.ln();
    let want_nll = 4.45867383446295;
    assert!((nll - want_nll).abs() < 1e-10, "−log L: ferx {nll} vs closed form {want_nll}");
}

/// **The straddle**: one line of `$PK` apart, the `TIME` coefficient now moves `H(20)`
/// (it was bit-identical across the two before #1920), and the time-free control is the
/// closed form at `CL = 1` throughout.
#[test]
fn the_time_coefficient_reaches_the_hazard() {
    let (with_time, free) =
        (curves(&model(TIME_CL), &[20.0])[0], curves(&model(FREE_CL), &[20.0])[0]);
    assert!(
        (with_time.0 - free.0).abs() > 1e-2,
        "H(20) with KT = 0.05 ({}) must differ from KT = 0 ({}) by the 0.0098 the oracles do",
        with_time.0,
        free.0
    );
}

/// Every public entry point accepts the model and returns a live answer: `fit()` a real
/// objective (not the `1e20` repel sentinel, which `is_finite()` cannot see), `predict()`
/// finite predictions, `simulate()` the TTE endpoint's rows, and `ferx check` no error.
#[test]
fn every_entry_point_accepts_a_time_dependent_disposition() {
    let m = model(TIME_CL);
    let pop = population(&m);

    let res = fit(&m, &pop, &m.default_params, &fit_opts()).expect("fit must accept the model");
    assert!(res.ofv.is_finite() && res.ofv.abs() < 1e6, "objective {}", res.ofv);

    let preds = predict(&m, &pop, &m.default_params).expect("predict must accept the model");
    assert!(preds.iter().all(|p| p.pred.is_finite()), "{preds:?}");

    let opts = SimulateOptions {
        horizon: Some(30.0),
        seed: Some(1920),
        match_method: None,
        iov_occasion: None,
    };
    let sim = simulate_with_options(&m, &pop, &m.default_params, 1, &opts)
        .expect("simulate must accept the model");
    assert!(sim.iter().any(|s| s.cmt == 2), "the TTE endpoint's rows");

    let mut f = tempfile::Builder::new().suffix(".ferx").tempfile().expect("create temp model");
    f.write_all(MODEL.replace("CL_EXPR", TIME_CL).as_bytes()).expect("write temp model");
    let report = validate_model_file(f.path().to_str().expect("utf-8 path"), None);
    assert!(report.valid, "{:?}", report.diagnostics);
}

/// `check_model_data` (#1926, the guard a caller of the public `individual_nll*` kernels runs)
/// and `ferx check --data` no longer refuse the model: the hazard the kernels score reads `$PK`
/// per record, so nothing is frozen to guard against (#1920).
#[test]
fn check_model_data_and_ferx_check_with_data_accept_it() {
    let m = model(TIME_CL);
    let diags = check_model_data(&m, &population(&m));
    assert!(diags.iter().all(|d| !d.is_error()), "{diags:?}");

    let mut f = tempfile::Builder::new().suffix(".ferx").tempfile().expect("create temp model");
    f.write_all(MODEL.replace("CL_EXPR", TIME_CL).as_bytes()).expect("write temp model");
    let mut d = tempfile::Builder::new().suffix(".csv").tempfile().expect("create temp csv");
    d.write_all(DATA.as_bytes()).expect("write temp csv");
    let report = validate_model_file(
        f.path().to_str().expect("utf-8 path"),
        Some(d.path().to_str().expect("utf-8 path")),
    );
    assert!(report.valid, "{:?}", report.diagnostics);
}
