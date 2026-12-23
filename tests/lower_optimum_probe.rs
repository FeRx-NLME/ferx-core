//! #3366 — a converged fit next to a singular Ω is checked for a lower optimum.
//!
//! The issue's case is a melphalan model on data that cannot be committed: the default FOCEI
//! fit stopped at OFV 2686.67 with ρ(η_CL, η_V) = 0.999 and no warning, while a lower optimum
//! sat at 2685.91. The fixture (`tests/fixtures/lower_optimum_probe/`) is a synthetic stand-in
//! of the same shape: a two-compartment model with a block Ω on CL, V and V2, sparse data, and
//! the same initial values. Its default fit converges next to a singular Ω on every platform
//! measured, so the probe always runs; where it lands does not agree across platforms
//! (release / `ci-test`, one thread):
//!
//! | Platform | Reported OFV | Refit OFV | Note |
//! |---|---|---|---|
//! | macOS arm64 | 349.3871 | 346.2391 | `W_LOWER_OPTIMUM_FOUND` (3.15 lower) |
//! | Linux arm64 (`tools/linux-test.sh`) | 349.3777 | 349.2962 | `W_LOWER_OPTIMUM_NOT_FOUND` |
//!
//! Since #3702 the default search reaches 346.2381 on Linux x86-64, so the fits here use
//! `inner_optimizer = lbfgs`, which stops at 349.4418 (`W_LOWER_OPTIMUM_NOT_FOUND`).
//!
//! In 800 seeded synthetic draws scanned on both platforms, no dataset made the probe warn on both platforms by much
//! more than its 0.5 threshold, so the test checks whichever outcome the platform gives on its
//! own terms. Full fits to convergence, so it is Tier 3.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::{
    FitResult, FitStatus, ModelParameters, OmegaMatrix, WarningCode, WarningSeverity,
};
use ferx_core::{fit, read_nonmem_csv};
use nalgebra::DMatrix;
use std::path::Path;

const DIR: &str = "tests/fixtures/lower_optimum_probe";

/// Fit the fixture from `start` (the model's own initial values when `None`).
fn fit_fixture(start: Option<&dyn Fn(&ModelParameters) -> ModelParameters>) -> FitResult {
    let text = std::fs::read_to_string(format!("{DIR}/model.ferx")).expect("fixture model");
    let parsed = parse_full_model(&text).expect("fixture model parses");
    let population =
        read_nonmem_csv(Path::new(&format!("{DIR}/data.csv")), None, None).expect("fixture data");
    let mut opts = parsed.fit_options.clone();
    opts.verbose = false;
    // The default search now fits this fixture to 346.2381, the lower optimum itself (#3702), so
    // there is nothing left to probe. A search without the metric still stops next to the
    // singular Ω, at 349.44.
    opts.inner_optimizer = ferx_core::types::InnerOptimizer::Lbfgs;
    let init = start
        .map_or_else(|| parsed.model.default_params.clone(), |f| f(&parsed.model.default_params));
    fit(&parsed.model, &population, &init, &opts).expect("the fixture fit returns a result")
}

/// The fit through `fit()` runs the probe and says so. Whether the probe's refit lands lower
/// depends on the platform (see the module doc), so the two outcomes are checked each on its
/// own terms: a `W_LOWER_OPTIMUM_FOUND` must carry an estimate that a fresh fit started from
/// it reproduces at least 0.5 below the reported OFV, and a `W_LOWER_OPTIMUM_NOT_FOUND` must
/// leave the status alone. Deleting the probe's call in `fit()` leaves neither, which fails
/// the first assertion on every platform.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_fit_next_to_a_singular_omega_runs_the_probe() {
    // The probe reads a converged fit only, and whether a start converges here or runs into
    // the evaluation cap turns on its last bits: over 90 starts with TVCL moved by k·1e-9
    // relative, 67 converged before #3700 and 61 after, every one of them with the probe's
    // note. So the claim is made on the first of a few such starts that converges.
    let result = (0..10)
        .map(|k| {
            fit_fixture(Some(&move |p: &ModelParameters| {
                let mut p = p.clone();
                p.theta[0] *= 1.0 + f64::from(k) * 1e-9;
                p
            }))
        })
        .find(|r| r.converged)
        .expect("one of ten starts converges");
    let notes: Vec<_> = result
        .warnings_structured
        .iter()
        .filter(|e| e.category == WarningCode::LowerOptimumProbe)
        .collect();
    assert_eq!(notes.len(), 1, "one probe note: {:?}", result.warnings);
    let entry = notes[0];
    let d = entry.details.as_ref().expect("details");
    let reached = d["refit_objective"].as_f64().expect("the refit ran");
    println!(
        "ferx-platform: {} reported {:.4}, refit {reached:.4}, {:?}",
        std::env::consts::OS,
        result.ofv,
        entry.severity
    );
    if entry.severity == WarningSeverity::Info {
        assert!(entry.message.starts_with("W_LOWER_OPTIMUM_NOT_FOUND"), "{}", entry.message);
        assert!(reached >= result.ofv - 0.5, "refit {reached} vs reported {}", result.ofv);
        assert_eq!(result.status(), FitStatus::Converged, "{:?}", result.warnings);
        return;
    }
    assert_eq!(entry.severity, WarningSeverity::Critical);
    assert!(entry.message.starts_with("W_LOWER_OPTIMUM_FOUND"), "{}", entry.message);
    assert!(
        matches!(&result.status(), FitStatus::ConvergedWithIssues { reasons }
            if reasons.iter().any(|r| r.label() == "lower_optimum_probe")),
        "{:?}",
        result.status()
    );
    assert!(reached < result.ofv - 0.5, "refit {reached} vs reported {}", result.ofv);

    // Restart from the warning's estimate, read from `details` alone.
    let refit = &d["refit"];
    let start = |p: &ModelParameters| -> ModelParameters {
        let mut p = p.clone();
        for (k, name) in p.theta_names.clone().iter().enumerate() {
            p.theta[k] = refit["theta"][name].as_f64().unwrap();
        }
        for (k, name) in p.sigma.names.clone().iter().enumerate() {
            p.sigma.values[k] = refit["sigma"][name].as_f64().unwrap();
        }
        let n = p.omega.matrix.nrows();
        let m = DMatrix::from_fn(n, n, |i, j| refit["omega"][i][j].as_f64().unwrap());
        p.omega = OmegaMatrix::from_matrix_with_mask(
            m,
            p.omega.eta_names.clone(),
            false,
            p.omega.free_mask.clone(),
        );
        p
    };
    // The restart may go below the probe's refit, which is one fit's stop on the way down
    // (x86-64 since #3701: reported 349.384, probe 348.731, restart 347.977), never back up.
    let restarted = fit_fixture(Some(&start));
    assert!(
        restarted.ofv < result.ofv - 0.5 && restarted.ofv < reached + 0.5,
        "restart from the warning's estimate reached {}, reported {}, probe {reached}",
        restarted.ofv,
        result.ofv
    );
}
