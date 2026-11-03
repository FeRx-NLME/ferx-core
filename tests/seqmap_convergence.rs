//! Tier 3: a full SEQMAP fit to convergence on `examples/warfarin.ferx`.
//!
//! SEQMAP minimises its own sequential-forecast objective, so at its estimates that
//! objective must be no worse than at FOCEI's — the one ordering that holds whatever
//! the data. The forecast error is reported, not asserted: whether SEQMAP's estimates
//! forecast better than FOCEI's *out of sample* is the question the method is for, and
//! a 10-subject simulated dataset cannot settle it.

use ferx_core::{fit_from_files, EstimationMethod, FitOptions};

const MODEL: &str = "examples/warfarin.ferx";
const DATA: &str = "data/warfarin.csv";

fn opts(method: EstimationMethod, outer_maxiter: usize) -> FitOptions {
    FitOptions {
        method,
        outer_maxiter,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    }
}

#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: opt in with --features slow-tests"
)]
fn seqmap_converges_and_beats_focei_on_its_own_objective() {
    let focei = fit_from_files(
        MODEL,
        Some(DATA),
        None,
        Some(opts(EstimationMethod::FoceI, 300)),
    )
    .expect("focei fit");
    let seqmap = fit_from_files(
        MODEL,
        Some(DATA),
        None,
        Some(opts(EstimationMethod::SeqMap, 300)),
    )
    .expect("seqmap fit");
    assert!(seqmap.converged, "warnings: {:?}", seqmap.warnings);
    assert!(
        seqmap.ofv.is_finite() && seqmap.ofv < 1e19,
        "OFV {}",
        seqmap.ofv
    );

    // SEQMAP's objective at FOCEI's estimates: a `maxiter = 0` SEQMAP run from them.
    let model =
        ferx_core::parser::model_parser::parse_model_file(std::path::Path::new(MODEL)).unwrap();
    let population = ferx_core::read_nonmem_csv(std::path::Path::new(DATA), None, None).unwrap();
    let focei_params =
        ferx_core::estimation::uncertainty_samples::fitted_params_from_result(&focei, &model)
            .expect("FOCEI estimates as parameters");
    let at_focei = ferx_core::fit(
        &model,
        &population,
        &focei_params,
        &opts(EstimationMethod::SeqMap, 0),
    )
    .expect("seqmap evaluation at the FOCEI estimates");
    eprintln!(
        "SEQMAP OFV: {:.4} at its own estimates, {:.4} at FOCEI's",
        seqmap.ofv, at_focei.ofv
    );
    assert!(
        seqmap.ofv <= at_focei.ofv + 1e-6 * at_focei.ofv.abs(),
        "SEQMAP stopped above its own objective at FOCEI's estimates: {} vs {}",
        seqmap.ofv,
        at_focei.ofv
    );

    let rmse = |t: &ferx_core::SeqMapResult| {
        let (mut ss, mut n) = (0.0, 0usize);
        for s in &t.subjects {
            for (y, f) in s.dv.iter().zip(&s.forecast_ipred) {
                ss += (y - f) * (y - f);
                n += 1;
            }
        }
        (ss / n as f64).sqrt()
    };
    eprintln!(
        "sequential forecast RMSE: {:.4} (SEQMAP estimates) vs {:.4} (FOCEI estimates)",
        rmse(seqmap.seqmap.as_ref().unwrap()),
        rmse(at_focei.seqmap.as_ref().unwrap())
    );
}
