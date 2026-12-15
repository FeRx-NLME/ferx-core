//! #1285: an SDE fit is a state-space likelihood. The filter corrects its state mean with
//! each innovation, and the objective scores `y − ŷ` against `R + P`, with `ŷ` the filter's
//! one-step-ahead prediction.
//!
//! NONMEM has no Kalman filter, so `nonmem_anchor/sde_kalman_{focei,laplace}.ctl` write the
//! scalar filter of a 1-cpt IV SDE over amounts in `$PRED`, unrolled over each row's earlier
//! observations (`sde_kalman_gen.py`; NONMEM 7.5.1, `MAXEVAL=0`, `INTERACTION`, 8 subjects ×
//! 5 records drawn from the SDE). `nonmem_anchor/sde_kalman_fit.ferx` is the same model, scored
//! here at the same parameters.
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{fit, read_nonmem_csv, EstimationMethod, FitOptions};
use std::path::Path;

fn ofv(method: EstimationMethod) -> f64 {
    let src = std::fs::read_to_string("nonmem_anchor/sde_kalman_fit.ferx").unwrap();
    let parsed = parse_full_model(&src).expect("the model parses");
    let pop = read_nonmem_csv(Path::new("nonmem_anchor/sde_kalman.csv"), None, None)
        .expect("the data load");
    let options = FitOptions {
        method,
        outer_maxiter: 0,
        run_covariance_step: false,
        ..parsed.fit_options.clone()
    }
    .quiet();
    fit(&parsed.model, &pop, &parsed.model.default_params, &options).expect("evaluates").ofv
}

/// The `OBJ` of the `ITERATION = -1000000000` row of a NONMEM `.ext`.
fn nonmem_ofv(run: &str) -> f64 {
    let text = std::fs::read_to_string(format!("nonmem_anchor/results/{run}.ext")).unwrap();
    let last = text.lines().find(|l| l.split_whitespace().next() == Some("-1000000000"));
    last.and_then(|l| l.split_whitespace().last()).expect("final row").parse().unwrap()
}

/// ferx's FOCEI and Laplace objectives against NONMEM's filter, and against the
/// covariance-only filter ferx ran before #1285 (`sde_kalman_nomean.ctl`, no mean update).
///
/// Measured (macOS arm64): FOCEI ferx 66.3650610652 vs NONMEM 66.3656885371 (gap −6.3e-4);
/// Laplace 66.3749753757 vs 66.3750552044 (−8.0e-5); covariance-only 70.0684550591, 3.69 above
/// the Laplace value. The Laplace gap is the filter's Crank–Nicolson Riccati step
/// (`RICCATI_DT_MAX = 0.5`): at 0.02 it is −3.2e-7. The FOCEI gap does not move with the step
/// (−5.5e-4 at 0.02). It is FOCEI's `H̃`, which holds the filter's `p_obs` η-independent where
/// NONMEM's FOCE INTER differentiates the whole `W`. Bounds: 2e-3 FOCEI, 4e-4 Laplace;
/// the control is 3.69 away.
#[test]
fn sde_objective_matches_nonmem_state_space_filter() {
    let laplace = ofv(EstimationMethod::Laplace);
    for (got, run, bound) in [
        (ofv(EstimationMethod::FoceI), "sde_kalman_focei", 2e-3),
        (laplace, "sde_kalman_laplace", 4e-4),
    ] {
        let want = nonmem_ofv(run);
        eprintln!("{run}: ferx {got:.10} NONMEM {want:.10} gap {:.3e}", got - want);
        assert!(got.is_finite(), "{run}: {got}");
        assert!((got - want).abs() < bound, "{run}: ferx {got} vs NONMEM {want}");
    }
    // The anchor sees #1285: the covariance-only filter is far from ferx's objective.
    let old = nonmem_ofv("sde_kalman_nomean");
    eprintln!("covariance-only filter (NONMEM): {old:.10}");
    assert!((laplace - old).abs() > 1.0, "ferx {laplace} vs covariance-only {old}");
}
