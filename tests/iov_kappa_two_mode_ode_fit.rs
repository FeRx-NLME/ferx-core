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
//! The two fits differ only in the structural engine, so the closed form is the oracle: the
//! ODE fit must reach the same optimum. Measured (macOS arm64, debug): |ΔOFV| 2.1e-10,
//! worst relative Δθ 5.9e-7; the bounds below leave ~500× and ~17× of headroom.

use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{fit, FitOptions, FitResult};

const MODEL: &str = include_str!("../nonmem_anchor/iov_kappa_two_mode.ferx");

/// The structure of `MODEL` written as `[odes]`: the only change is the IOV route of the
/// inner solve.
const ODE_STRUCTURE: &str = "  ode(obs_cmt=central, states=[depot, central])\n\n\
    [odes]\n  d/dt(depot)   = -KA * depot\n  d/dt(central) =  KA * depot - (CL/V) * central\n\n\
    [scaling]\n  y = central / V";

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

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn ode_iov_fit_reaches_the_closed_form_optimum() {
    let closed_form_line = "  pk one_cpt_oral(cl=CL, v=V, ka=KA)";
    assert!(MODEL.contains(closed_form_line), "fixture: closed-form structure moved");
    let cf = fit_model(MODEL);
    let ode = fit_model(&MODEL.replace(closed_form_line, ODE_STRUCTURE));
    let d_ofv = (ode.ofv - cf.ofv).abs();
    let d_theta = ode.theta.iter().zip(&cf.theta).map(|(a, b)| (a - b).abs() / b.abs()).fold(
        0.0_f64,
        |m, d| {
            assert!(d.is_finite(), "θ gap {d}");
            m.max(d)
        },
    );
    eprintln!(
        "MEASURE cf OFV {:.6}, ode OFV {:.6}, |ΔOFV| {d_ofv:.3e}, worst rel Δθ {d_theta:.3e}",
        cf.ofv, ode.ofv
    );
    assert!(cf.converged && ode.converged, "cf {} / ode {}", cf.converged, ode.converged);
    // Before #3176 the ODE fit stalled 8.9 units above, at its start.
    assert!(d_ofv < 1e-7, "ode {} vs closed form {}", ode.ofv, cf.ofv);
    assert!(d_theta < 1e-5, "ode θ {:?} vs closed form {:?}", ode.theta, cf.theta);
}
