//! A θ that reaches `[odes]` only through an `if` condition must move (#2649).
//!
//! The objective depends on `TLAG`, but its analytic gradient was exactly zero, so the
//! default route never moved it; the model was then routed to finite differences, and is now
//! served by the exact gradient, the switch located and its sensitivity jump applied. Tier-2: a handful of outer iterations on a small dataset
//! generated with the switch at 2, started at 1.13. Asserting that `TLAG` left its start is
//! the whole claim: before the fix it came back bit-identical.

use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::types::{EstimationMethod, FitOptions};
use ferx_core::{fit, read_nonmem_csv};
use std::io::Write;

const MODEL: &str = "
[parameters]
  theta TLAG(1.13, 0.1, 6.0)
  theta TVKE(0.2, 0.01, 5.0)
  omega ETA_KE ~ 0.2
  sigma ADD ~ 0.5 (sd)
[individual_parameters]
  KE = TVKE * exp(ETA_KE)
  LAGT = TLAG
[structural_model]
  ode(obs_cmt=a, states=[a, tau])
[odes]
  d/dt(a) = if (tau > LAGT) -KE * a else 0.0
  d/dt(tau) = 1.0
[error_model]
  DV ~ additive(ADD)
";

#[test]
fn a_theta_only_in_an_odes_condition_is_estimated() {
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV\n");
    for id in 1..=8 {
        let ke = 0.3 * (0.2 * (f64::from(id) - 4.5) / 3.5).exp();
        csv.push_str(&format!("{id},0,0,1,10,1,1\n"));
        for t in [0.5_f64, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0] {
            let wobble = 0.1 * (7.0 * t + f64::from(id)).sin();
            let dv = 10.0 * (-ke * (t - 2.0).max(0.0)).exp() + wobble;
            csv.push_str(&format!("{id},{t},{dv:.4},0,0,1,0\n"));
        }
    }
    let mut file = tempfile::NamedTempFile::new().expect("temp file");
    file.write_all(csv.as_bytes()).expect("write data");
    let population = read_nonmem_csv(file.path(), None, None).expect("data loads");

    let model = parse_model_string(MODEL).expect("model parses");
    let options = FitOptions {
        method: EstimationMethod::FoceI,
        outer_maxiter: 5,
        run_covariance_step: false,
        ..FitOptions::default()
    };
    let result = fit(&model, &population, &model.default_params, &options).expect("fit runs");

    let tlag = result.theta[0];
    assert!(tlag.is_finite(), "TLAG = {tlag}");
    assert!((tlag - 1.13).abs() > 1e-3, "TLAG never left its start: {tlag}");
    assert!(
        !result.warnings.iter().any(|w| w.contains("finite-difference")),
        "the exact gradient serves it: {:?}",
        result.warnings
    );
}

/// The #3562 fixture: a response that relaxes at `KE1` below its Emax steady state and at
/// `KE2` above it, written as an `if` on an intermediate in `[odes]`.
const NO_CROSS_MODEL: &str = "
[parameters]
  theta TVBASE(1.0, 0.01, 20)
  theta TVEMAX(30, 1, 100)
  theta TVEC50(1.0, 0.01, 100)
  theta TVKE1(0.5, 0.001, 10)
  theta TVKE2(0.015, 0.0001, 10)
  omega ETA_EC50 ~ 0.09
  sigma SIG ~ 1.0 (sd)
[individual_parameters]
  KA = 0.02
  V = 1.0
  CL = 0.0041
  BASE = TVBASE
  EMAX = TVEMAX
  EC50 = TVEC50 * exp(ETA_EC50)
  KE1 = TVKE1
  KE2 = TVKE2
[structural_model]
  ode(states=[depot, central, resp])
[odes]
  CP = central / V
  SS = BASE + EMAX * CP^2 / (EC50^2 + CP^2)
  KE = if (resp > SS) KE2 else KE1
  d/dt(depot) = -KA * depot
  d/dt(central) = KA * depot - CL / V * central
  d/dt(resp) = -KE * (resp - SS)
[scaling]
  y = resp
[error_model]
  DV ~ additive((if (TIME > 168) 3 else 1) * SIG)
[fit_options]
  method = focei
  maxiter = 0
  covariance = false
  ode_method = rk45
";

/// Subject 9's first 700 h of the #3562 data: unit doses weekly from 0, DV daily from 12 h.
const NO_CROSS_DV: [f64; 29] = [
    2.6445, 6.2626, 12.2484, 13.6247, 13.0354, 13.0847, 14.2995, 11.4659, 16.0639, 16.8645,
    19.0921, 17.2670, 20.1778, 17.6774, 15.4261, 17.5019, 26.4658, 22.6522, 22.0677, 22.5536,
    21.7638, 23.9477, 25.0843, 22.0887, 21.3769, 20.4618, 19.6827, 27.1798, 19.7940,
];

/// #3562: a step whose unforced attempt crosses the switch only because its later stages take
/// the other arm, while the old arm's flow stays on the near side, ends on no switch. Before,
/// the jump was applied off the switch there and undone on a zero-length step, and the exact
/// η-sensitivities were wrong from that step on. Measured (Linux): the default-tolerance OFV is
/// 0.334 above the converged one without the fix and 0.026 with it, the same at every start
/// scaled by `1 + k·1e-13` (|k| ≤ 6).
#[test]
fn a_step_whose_forced_flow_does_not_cross_ends_on_no_switch() {
    let mut csv = String::from("ID,TIME,AMT,DV,EVID,CMT,MDV\n");
    let mut dose = 0;
    for (i, dv) in NO_CROSS_DV.iter().enumerate() {
        let t = 12 + 24 * i;
        while dose < t {
            csv.push_str(&format!("9,{dose},1,.,1,1,1\n"));
            dose += 168;
        }
        csv.push_str(&format!("9,{t},0,{dv},0,2,0\n"));
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let (model, data) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
    std::fs::write(&data, csv).expect("write data");
    let ofv = |reltol: f64, abstol: f64| {
        let src = format!("{NO_CROSS_MODEL}  ode_reltol = {reltol:e}\n  ode_abstol = {abstol:e}\n");
        std::fs::write(&model, src).expect("write model");
        ferx_core::run_model_with_data(model.to_str().unwrap(), data.to_str()).expect("runs").0.ofv
    };
    let (loose, tight) = (ofv(1e-4, 1e-6), ofv(1e-10, 1e-12));
    assert!((loose - tight).abs() < 0.1, "default tolerance {loose} against converged {tight}");
}
