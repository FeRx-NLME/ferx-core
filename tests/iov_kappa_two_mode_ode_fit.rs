//! #3176: an ODE + IOV fit keeps the κ mode its first, scanned solve chose.
//!
//! The FOCE/FOCEI outer caches never hand an ODE + IOV model the last pass's κ̂ (#2508).
//! Before #3176 they restarted κ at 0 instead, and since the cached η̂ is non-zero the start
//! was warm and the multi-start never scanned κ again. On `iov_kappa_two_mode` (#2730:
//! subject 1's second occasion has a shallow κ mode and a deep one) every evaluation after
//! the first was scored in the shallow mode, above the scanned first evaluation, and the ODE
//! form of the model never left its start (OFV −4.5724, `W_STALLED_AT_INIT`) while the
//! closed form converged to −13.5002. The cache now holds the scanned κ̂ as a fixed seed.
//!
//! A mixture's per-class cache held η̂ alone on every IOV model, closed form included, so
//! the same model with a two-class `[mixture]` stalled there too (FOCEI −4.5724, Laplace
//! −5.93); each class now goes through the same rule.
//!
//! The oracle is the single-population closed form. The ODE fit differs from it only in the
//! structural engine; the mixture's two classes are identical with `p(1) = 0.5`, so its
//! objective is the single population's exactly (`log(½e⁻ᵃ + ½e⁻ᵃ) = −a`). Every arm must reach
//! the oracle's optimum. Measured realised gaps (macOS arm64, debug) sit beside each test's
//! bounds.

use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{fit, FitOptions, FitResult};

const MODEL: &str = include_str!("../nonmem_anchor/iov_kappa_two_mode.ferx");

const CLOSED_FORM: &str = "  pk one_cpt_oral(cl=CL, v=V, ka=KA)";

/// The structure of `MODEL` written as `[odes]`: the only change is the IOV route of the
/// inner solve.
const ODE_STRUCTURE: &str = "  ode(obs_cmt=central, states=[depot, central])\n\n\
    [odes]\n  d/dt(depot)   = -KA * depot\n  d/dt(central) =  KA * depot - (CL/V) * central\n\n\
    [scaling]\n  y = central / V";

/// `MODEL` with the structure written as `[odes]` when `ode`, a two-class `[mixture]` of
/// identical classes when `mixture`, and `method`.
fn variant(ode: bool, mixture: bool, method: &str) -> String {
    assert!(MODEL.contains(CLOSED_FORM), "fixture: closed-form structure moved");
    assert!(MODEL.contains("method     = focei"), "fixture: method line moved");
    let mut src = MODEL.replace("method     = focei", &format!("method     = {method}"));
    if ode {
        src = src.replace(CLOSED_FORM, ODE_STRUCTURE);
    }
    if mixture {
        src = src.replacen(
            "[individual_parameters]",
            "[mixture]\n  nsub = 2\n  p(1) = 0.5\n\n[individual_parameters]",
            1,
        );
    }
    src
}

fn fit_model(src: &str) -> FitResult {
    let parsed = parse_full_model(src).expect("model must parse");
    let (pop, _) = read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        "nonmem_anchor/iov_kappa_two_mode.csv",
        None,
        parsed.fit_options.iov_column.as_deref(),
        None,
        &parsed.column_map,
    )
    .expect("data must load");
    let opts = FitOptions {
        outer_maxiter: 60,
        run_covariance_step: false,
        threads: Some(1),
        ..parsed.fit_options.clone()
    };
    let params = parsed.model.default_params.clone();
    fit(&parsed.model, &pop, &params, &opts).expect("fit")
}

/// Each `(ode, mixture)` arm fitted under `method` must reach the single-population closed
/// form's optimum, to `ofv_tol` in OFV and `theta_tol` relative in every θ.
fn assert_arms_reach_the_closed_form(
    method: &str, arms: &[(bool, bool)], ofv_tol: f64, theta_tol: f64,
) {
    let cf = fit_model(&variant(false, false, method));
    assert!(cf.converged, "{method}: closed form did not converge");
    for &(ode, mixture) in arms {
        let label = format!("{method}, ode = {ode}, mixture = {mixture}");
        let r = fit_model(&variant(ode, mixture, method));
        let d_ofv = (r.ofv - cf.ofv).abs();
        let d_theta = r.theta.iter().zip(&cf.theta).map(|(a, b)| (a - b).abs() / b.abs()).fold(
            0.0_f64,
            |m, d| {
                assert!(d.is_finite(), "{label}: θ gap {d}");
                m.max(d)
            },
        );
        eprintln!(
            "MEASURE {label}: cf OFV {:.6}, OFV {:.6}, |ΔOFV| {d_ofv:.3e}, worst rel Δθ \
             {d_theta:.3e}",
            cf.ofv, r.ofv
        );
        assert!(r.converged, "{label}: did not converge");
        // Before #3176 these fits stalled 7–9 units above, at their start.
        assert!(d_ofv < ofv_tol, "{label}: {} vs closed form {}", r.ofv, cf.ofv);
        assert!(d_theta < theta_tol, "{label}: θ {:?} vs closed form {:?}", r.theta, cf.theta);
    }
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn ode_iov_fit_reaches_the_closed_form_optimum() {
    // Worst realised: |ΔOFV| 1.6e-9, rel Δθ 1.5e-6 (ODE mixture).
    assert_arms_reach_the_closed_form(
        "focei",
        &[(true, false), (false, true), (true, true)],
        1e-7,
        1e-5,
    );
}

/// The quadrature mixture solves its classes on its own path (#3025).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn ode_iov_laplace_fit_reaches_the_closed_form_optimum() {
    // The Laplace optimum is flatter in θ under the ODE's integration error. Worst realised:
    // |ΔOFV| 8.2e-8, rel Δθ 3.4e-5 (ODE, single population).
    assert_arms_reach_the_closed_form("laplace", &[(true, false), (true, true)], 1e-6, 3e-4);
}
