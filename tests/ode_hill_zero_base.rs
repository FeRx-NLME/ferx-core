//! A Hill term with an exponent below 1 on a concentration that starts at zero (#3158).
//!
//! `examples/emax_pkpd.ferx` with the sigmoid Emax moved into the effect-compartment ODE:
//! after the oral dose `central` is exactly 0, where `(central/V)^0.56` has an infinite slope.
//! The native tangent took that slope literally (`0.56·0^(−0.44) = inf`, times a zero tangent
//! `NaN`), so every Rosenbrock step's `W` was singular, each segment clamped at the minimum
//! step and freeze-padded, and the objective was the failure value (8.7e14) under `rodas5p`,
//! `rosenbrock23` and `rodas4`, while `rk45` (which needs no Jacobian) integrated it. With the
//! forward duals' zero slope at the zero base, every method scores the `rk45` objective.
//!
//! Evaluation only (`maxiter = 0`), so not `slow-tests`-gated: each fit takes milliseconds.

const DATA: &str = "data/emax_pkpd.csv";

/// The model, with the Hill coefficient fixed at `gamma` and the method named.
fn model(gamma: f64, method: &str) -> String {
    format!(
        "[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVKA(1.0, 0.05, 20.0)
  theta TVKE0(0.3, 0.01, 5.0)
  theta TVE0(2.0, 0.0, 50.0)
  theta TVEMAX(40.0, 1.0, 200.0)
  theta TVEC50(5.0, 0.1, 100.0)
  theta TVGAMMA({gamma}, FIX)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.09
  sigma PROP_ERR_PK ~ 0.10 (sd)
  sigma ADD_ERR_PD  ~ 1.00 (sd)

[individual_parameters]
  CL    = TVCL * exp(ETA_CL)
  V     = TVV  * exp(ETA_V)
  KA    = TVKA
  KE0   = TVKE0
  E0    = TVE0
  EMAX  = TVEMAX
  EC50  = TVEC50
  GAMMA = TVGAMMA

[structural_model]
  ode(states=[depot, central, effect])

[odes]
  d/dt(depot)   = -KA * depot
  d/dt(central) =  KA * depot - CL/V * central
  d/dt(effect)  =  KE0 * ((central/V)^GAMMA / (EC50^GAMMA + (central/V)^GAMMA) - effect)

[scaling]
  y[CMT=2] = central / V
  y[CMT=3] = E0 + EMAX * effect

[error_model]
  CMT=2: DV ~ proportional(PROP_ERR_PK)
  CMT=3: DV ~ additive(ADD_ERR_PD)

[fit_options]
  method     = focei
  maxiter    = 0
  covariance = false
  ode_method = {method}
  ode_reltol = 1e-6
  ode_abstol = 1e-9
"
    )
}

/// The objective at the initial estimates, and whether the run warned about the ODE solver.
fn ofv(gamma: f64, method: &str) -> (f64, bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("hill_{method}.ferx"));
    std::fs::write(&path, model(gamma, method)).unwrap();
    let (fit, _) = ferx_core::run_model_with_data(path.to_str().unwrap(), Some(DATA))
        .unwrap_or_else(|e| panic!("{method}, gamma {gamma}: {e}"));
    let solver_warned = fit.warnings.iter().any(|w| w.contains("W_ODE_SOLVER_DIAGNOSTICS"));
    (fit.ofv, solver_warned)
}

/// Every Rosenbrock method scores the `rk45` objective at a Hill coefficient below 1, to its
/// own accuracy at these tolerances, with no solver warning; `gamma = 1.6` (where the zero slope
/// at the zero base is the true one) is the control, where the methods agreed before the fix
/// too. Before #3158 each Rosenbrock row at 0.56 was 8.745e14.
///
/// Measured `|OFV − rk45|` (macOS; gamma 0.56 / 1.6): `rodas5p` 2.6e-4 / 7.8e-4, `rodas4`
/// 2.6e-5 / 3.5e-4, `rosenbrock23` (second order) 5.6e-3 / 5.1e-3, and `auto` 0 / 0 (it keeps
/// `rk45` on this system). Each bound leaves about 2.5x headroom over its method's worst.
#[test]
fn every_rosenbrock_method_integrates_a_hill_exponent_below_one_from_a_zero_base() {
    for gamma in [0.56, 1.6] {
        let (reference, warned) = ofv(gamma, "rk45");
        assert!(reference.is_finite() && reference < 2000.0, "rk45, gamma {gamma}: {reference}");
        assert!(!warned, "rk45, gamma {gamma}");
        for (method, bound) in
            [("rodas5p", 2e-3), ("rodas4", 1e-3), ("rosenbrock23", 1.5e-2), ("auto", 1e-9)]
        {
            let (got, warned) = ofv(gamma, method);
            assert!(got.is_finite(), "{method}, gamma {gamma}: {got}");
            assert!(!warned, "{method}, gamma {gamma}: a solver warning");
            let diff = (got - reference).abs();
            eprintln!("gamma {gamma} {method}: {got:.9} vs rk45 {reference:.9} (diff {diff:e})");
            assert!(diff < bound, "{method}, gamma {gamma}: {got} vs rk45 {reference}");
        }
    }
}
