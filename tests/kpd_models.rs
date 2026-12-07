//! K-PD model equivalences (#2970), each checked by one objective evaluation.
//!
//! ferx writes a K-PD model with the existing building blocks, so what needs pinning
//! is that the documented ways of writing the same model really are the same model:
//!
//! - the closed-form linear K-PD (`pk one_cpt_iv` with `V = 1`, Form C on `central`)
//!   scores the same objective as its one-state `[odes]` twin;
//! - the EDK50 and A50 parameterisations, with `A50 = EDK50 / KDE`, score the same
//!   objective under linear elimination and a **different** one under
//!   Michaelis-Menten elimination. That second half is the reason the docs recommend
//!   A50 for nonlinear K-PD (Ooi et al. 2020): the forms coincide only when the
//!   elimination rate is proportional to the amount.
//!
//! All evaluations are at the shipped example's initial estimates on its NONMEM-
//! simulated data (`data/kpd_linear_emax.csv`), with `outer_maxiter = 0`.

use ferx_core::ode::OdeMethod;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{fit, read_nonmem_csv, EstimationMethod, FitOptions};
use std::path::Path;

const EXAMPLE: &str = "examples/kpd_linear_emax.ferx";
const DATA: &str = "data/kpd_linear_emax.csv";

fn ofv(src: &str) -> f64 {
    let model = parse_full_model(src).expect("K-PD model must parse").model;
    let pop = read_nonmem_csv(Path::new(DATA), None, None).expect("K-PD data");
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        outer_maxiter: 0,
        run_covariance_step: false,
        verbose: false,
        // Tight ODE tolerances, so the ODE side is an oracle for the closed form
        // rather than a source of its own error.
        ode_method: OdeMethod::Rk45,
        ode_reltol: 1e-10,
        ode_abstol: 1e-12,
        ..Default::default()
    };
    let r = fit(&model, &pop, &model.default_params, &opts).expect("evaluation must run");
    assert!(r.ofv.is_finite(), "OFV must be finite, got {}", r.ofv);
    r.ofv
}

fn example() -> String {
    std::fs::read_to_string(EXAMPLE).expect("the K-PD example")
}

/// Replaces `from` in `src`, asserting it occurs exactly once.
fn swap(src: &str, from: &str, to: &str) -> String {
    assert_eq!(src.matches(from).count(), 1, "line not found exactly once: {from}");
    src.replace(from, to)
}

/// The closed-form linear K-PD is a one-compartment model with `V = 1`, so its
/// objective must equal that of the same model integrated as a one-state ODE.
#[test]
fn closed_form_kpd_matches_its_one_state_ode_twin() {
    let closed = example();
    let ode = swap(
        &closed,
        "  pk one_cpt_iv(cl=KDE, v=V1)\n",
        "  ode(states=[central])\n\n[odes]\n  d/dt(central) = -KDE / V1 * central\n",
    );
    assert!(!parse_full_model(&closed).unwrap().model.is_ode_based());
    assert!(parse_full_model(&ode).unwrap().model.is_ode_based());

    let (a, b) = (ofv(&closed), ofv(&ode));
    // Measured gap 5.6e-9 on an OFV of 1898.3 (ODE at reltol 1e-10); bound ~18x that.
    assert!((a - b).abs() < 1e-7, "closed form {a:.8} vs ODE twin {b:.8}");
}

/// One K-PD model in either parameterisation, with linear or Michaelis-Menten
/// elimination of the virtual compartment. `KDE` is the first-order rate constant
/// under linear elimination and the initial slope `VMAX / KM` under MM, and the A50
/// form uses `A50 = EDK50 / KDE` in both, so the two forms share every parameter.
fn kpd_variant(a50_form: bool, michaelis_menten: bool) -> String {
    let rate =
        if michaelis_menten { "KDE * KM * central / (KM + central)" } else { "KDE * central" };
    let readout = if a50_form {
        "E0 + EMAX * central / (A50 + central)".to_string()
    } else {
        format!("E0 + EMAX * ({rate}) / (EDK50 + {rate})")
    };
    let src = swap(
        &example(),
        "  V1    = 1                         # the virtual compartment has no volume to estimate\n",
        "  A50   = EDK50 / KDE\n  KM    = 20\n",
    );
    let src = swap(
        &src,
        "  pk one_cpt_iv(cl=KDE, v=V1)\n",
        &format!("  ode(states=[central])\n\n[odes]\n  d/dt(central) = -{rate}\n"),
    );
    swap(
        &src,
        "  y = E0 + EMAX * KDE * central / (EDK50 + KDE * central)\n",
        &format!("  y = {readout}\n"),
    )
}

/// The differential pair behind the docs' EDK50-vs-A50 rule. Under linear elimination
/// `KDE·A / EDK50 = A / A50`, so the two forms are one model. Under Michaelis-Menten
/// elimination the elimination rate is no longer `KDE·A`, the two drives differ, and
/// so do the objectives. The pair differs only in the elimination term; asserting
/// both sides catches a readout that silently ignores either parameterisation.
#[test]
fn edk50_and_a50_coincide_under_linear_elimination_only() {
    let lin_gap = (ofv(&kpd_variant(false, false)) - ofv(&kpd_variant(true, false))).abs();
    let mm_gap = (ofv(&kpd_variant(false, true)) - ofv(&kpd_variant(true, true))).abs();
    // Measured: linear gap 2.3e-13 (rounding only), Michaelis-Menten gap 273. The bounds
    // sit far from both, and a pair whose drives stopped differing fails the second.
    assert!(lin_gap < 1e-9, "EDK50 and A50 must coincide under linear elimination: {lin_gap:.3e}");
    assert!(
        mm_gap > 27.0,
        "EDK50 and A50 must differ under Michaelis-Menten elimination: {mm_gap:.3e}"
    );
}
