//! Slow convergence tests for the Gauss-Newton trust-region optimizer.
//!
//! These run to convergence and verify that the TR-based GN optimizer finds
//! a good minimum. Gate them so they are skipped in the default PR job
//! (only run nightly / on demand):
//!
//!   cargo test --features slow-tests --test gn_convergence
//!
//! Baselines are hard-coded to the best observed OFV for each dataset.
//! The assertion is one-sided: finding a *better* (lower) OFV is never a
//! failure; regressing above `baseline + tolerance` is.  Update the constant
//! if a deliberate algorithmic improvement raises the bar.
//!
//! ## Baseline history
//!
//! The original baselines (`-285.7163` warfarin, `-1198.3229` two_cpt_oral_cov)
//! were captured against the Sheiner–Beal linearised marginal NLL.  PR #130
//! ([`fix(focei): switch FOCEI INTER marginal to Almquist 2015 Laplace form`])
//! replaced that NLL with the Almquist Laplace form for `interaction=true`.
//! These tests run with the `FitOptions::default()` (which sets
//! `interaction: true`), so the GN optimiser now targets the Laplace NLL —
//! a different objective whose minimum sits at a different OFV value.  The
//! baselines below reflect the Almquist Laplace minimum and were re-anchored
//! at HEAD on the issue #144 fix.  GN-TR still finds a better minimum than
//! SLSQP on both datasets (the original ordering the tests were written to
//! enforce):
//!
//! | Dataset           | SLSQP    | GN-TR     | GN-hybrid |
//! |-------------------|----------|-----------|-----------|
//! | warfarin          | -278.734 | -279.114  | -286.004 (#1540; was -279.124) |
//! | two_cpt_oral_cov  |-1144.948 |-1153.071  |   —       |

use ferx_core::parser::model_parser::parse_model_file;
use ferx_core::{fit, read_nonmem_csv, EstimationMethod, FitOptions};
use std::path::Path;

fn warfarin_data_and_model() -> (ferx_core::types::CompiledModel, ferx_core::types::Population) {
    let model =
        parse_model_file(Path::new("examples/warfarin.ferx")).expect("warfarin model must parse");
    let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
        .expect("warfarin data must load");
    (model, population)
}

/// GN trust-region on warfarin must reach the known-good minimum.
///
/// Baseline: best observed OFV from GN-TR under the Almquist Laplace NLL
/// (-279.1136).  SLSQP reaches -278.7336 on this dataset — GN-TR
/// consistently finds a marginally better minimum (~0.38 OFV).  Tolerance
/// of 0.25 sits comfortably below that gap, so a regression to SLSQP-level
/// performance still fails the assert (enforcing the "GN-TR > SLSQP"
/// invariant), while leaving ~0.24 OFV of headroom for run-to-run
/// numerical variation (observed variation between GN-TR and GN-hybrid on
/// this dataset is ~0.01 OFV, so 0.25 is generous).  See the
/// module-level "Baseline history" comment for why this differs from the
/// pre-#130 Sheiner-Beal baseline (-285.7163).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn gn_tr_warfarin_ofv_matches_slsqp_baseline() {
    const KNOWN_GOOD_OFV: f64 = -279.1136;
    const TOLERANCE: f64 = 0.25;

    let (model, population) = warfarin_data_and_model();

    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceGn;
    opts.outer_maxiter = 200;
    opts.run_covariance_step = false;
    opts.verbose = false;
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("GN trust-region fit must succeed");

    assert!(result.ofv.is_finite(), "GN-TR OFV must be finite, got {}", result.ofv);
    assert!(
        result.ofv <= KNOWN_GOOD_OFV + TOLERANCE,
        "GN-TR OFV {:.4} regressed above known-good {:.4} (tolerance {:.1})",
        result.ofv,
        KNOWN_GOOD_OFV,
        TOLERANCE,
    );
}

/// GN-hybrid trust-region on warfarin: the GN phase followed by FOCEI polish
/// must reach the known-good minimum.
///
/// Baseline -286.0042 (measured on #1540, release, macOS). The FOCEI polish
/// reaches the same minimum under every outer optimizer measured: `auto` (which
/// resolves to `nlopt_lbfgs` on warfarin since #490) -286.0042, `slsqp`
/// -286.0042, `bobyqa` -286.0040. So this test pins the minimum the hybrid
/// reaches, not which optimizer polishes it. The older -279.1243 (BOBYQA polish)
/// and -278.7336 (SLSQP polish) baselines predate later engine changes and no
/// longer describe either optimizer. The previous bound (-278.87) sat 7 OFV above
/// the current minimum, so a regression to the old one would have passed; the
/// 0.25 tolerance is ~1000x the measured spread between optimizers (2.4e-4)
/// and rejects it. It was measured on macOS only; the nightly Linux run is
/// the cross-platform check. Name says "beats_slsqp"
/// because of that threshold placement, not because of any direct
/// `ofv < slsqp_ofv` comparison in the code.  See the module-level
/// "Baseline history" comment for the Almquist Laplace shift from the
/// pre-#130 SB baseline.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn gn_hybrid_tr_warfarin_ofv_beats_slsqp_baseline() {
    const KNOWN_GOOD_OFV: f64 = -286.0042;
    const TOLERANCE: f64 = 0.25;

    let (model, population) = warfarin_data_and_model();

    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceGnHybrid;
    opts.outer_maxiter = 200;
    opts.run_covariance_step = false;
    opts.verbose = false;
    let result =
        fit(&model, &population, &model.default_params, &opts).expect("GN-hybrid fit must succeed");

    assert!(result.ofv.is_finite(), "GN-hybrid OFV must be finite, got {}", result.ofv);
    assert!(
        result.ofv <= KNOWN_GOOD_OFV + TOLERANCE,
        "GN-hybrid OFV {:.4} regressed above known-good {:.4} (tolerance {:.1})",
        result.ofv,
        KNOWN_GOOD_OFV,
        TOLERANCE,
    );
}

/// GN trust-region on the covariate model must reach the known-good minimum.
///
/// This model has weakly-identified covariate exponents alongside well-identified
/// PK parameters — the TR per-direction step scaling handles the mixed-curvature
/// case.  Baseline: best observed OFV from GN-TR under the Almquist Laplace
/// NLL (-1153.0708); SLSQP reaches only -1144.9481, so GN-TR still finds a
/// meaningfully better minimum on the flat covariate directions.  Tolerance
/// of 1.0 absorbs minor numerical variation; a jump of more than ~8 OFV
/// units (back toward the SLSQP basin) would indicate a real regression.
/// See the module-level "Baseline history" comment for the shift from the
/// pre-#130 SB baseline (-1198.3229).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn gn_tr_two_cpt_oral_cov_ofv_matches_slsqp_baseline() {
    const KNOWN_GOOD_OFV: f64 = -1153.0708;
    const TOLERANCE: f64 = 1.0;

    let model = parse_model_file(Path::new("examples/two_cpt_oral_cov.ferx"))
        .expect("two_cpt_oral_cov model must parse");
    let population = read_nonmem_csv(Path::new("data/two_cpt_oral_cov.csv"), None, None)
        .expect("two_cpt_oral_cov data must load");

    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceGn;
    opts.outer_maxiter = 300;
    opts.run_covariance_step = false;
    opts.verbose = false;
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("GN trust-region fit must succeed");

    assert!(result.ofv.is_finite(), "GN-TR OFV must be finite, got {}", result.ofv);
    assert!(
        result.ofv <= KNOWN_GOOD_OFV + TOLERANCE,
        "GN-TR OFV {:.4} regressed above known-good {:.4} (tolerance {:.1})",
        result.ofv,
        KNOWN_GOOD_OFV,
        TOLERANCE,
    );
}

/// #2740: `method = gn` on an M3 BLOQ FOCEI model must recover NONMEM's MLE.
///
/// M3 takes the kernel fixed-EBE score, which had no EBE-response correction (`tᵢ = 0`),
/// so GN stepped along a gradient that disagreed with its own objective (θ: 49.86 vs a
/// reconverged central difference of 6.86). The trust region collapsed and GN stopped
/// 10.6 OFV above FOCEI. It now takes each subject's exact total derivative. The
/// reference is the NONMEM 7.5.1 LAPLACE M3 fit `bloq_convergence.rs` anchors L-BFGS
/// to (`tests/nonmem/warfarin_bloq.nm.json`), at the same tolerances.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn gn_warfarin_bloq_m3_matches_nonmem() {
    let model = parse_model_file(Path::new("examples/warfarin_bloq.ferx"))
        .expect("warfarin BLOQ model must parse");
    let population = read_nonmem_csv(Path::new("data/warfarin_bloq.csv"), None, None)
        .expect("warfarin BLOQ data must load");

    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceGn;
    opts.outer_maxiter = 200;
    opts.run_covariance_step = false;
    opts.verbose = false;
    let result =
        fit(&model, &population, &model.default_params, &opts).expect("GN fit must succeed");
    assert!(result.ofv.is_finite(), "OFV must be finite, got {}", result.ofv);
    eprintln!(
        "[#2740] GN warfarin_bloq: OFV {:.6}, θ {:?}, σ {:?}, converged {}",
        result.ofv, result.theta, result.sigma, result.converged
    );
    // #2738: before #2740 this fit stopped at −206.196 (+10.6 above FOCEI's −216.8187,
    // max |grad| 34.7) on a micro-step at a collapsed radius and reported converged. A
    // `converged: true` must now sit at the optimum; 0.1 OFV is far below that gap.
    assert!(
        !result.converged || (result.ofv - (-216.8187)).abs() < 0.1,
        "GN reports converged at OFV {} away from FOCEI's -216.8187",
        result.ofv
    );

    let rel = |got: f64, want: f64| (got - want).abs() / want.abs();
    for (name, got, want, tol) in [
        ("TVCL", result.theta[0], 0.132801, 0.01),
        ("TVV", result.theta[1], 7.73139, 0.01),
        ("TVKA", result.theta[2], 0.809824, 0.02),
        ("PROP", result.sigma[0], 0.0107600, 0.02),
        ("ω²(CL)", result.omega[(0, 0)], 0.0288494, 0.05),
        ("ω²(V)", result.omega[(1, 1)], 0.00954401, 0.05),
        ("ω²(KA)", result.omega[(2, 2)], 0.335772, 0.05),
    ] {
        assert!(rel(got, want) < tol, "{name} {got} vs NONMEM {want} (rel {:.3e})", rel(got, want));
    }
}

/// #2777: on `examples/one_cpt_transit.ferx` GN drives `TVV` onto its upper bound (500)
/// with the gradient still pushing outward. Before the fix, rho was measured against the
/// unclamped step's predicted reduction, which counted the reduction from the coordinate
/// the clamp holds still, so rho was a fixed 0.214 at every radius and the fit stopped on
/// "trust radius collapsed" at 1513.94. With the bound-active coordinate held and rho on
/// the clamped step it ends at 1492.1729 (Linux x86_64). The bound stays active, and the
/// gap to FOCEI (1215.98, in a different basin with `TVMTT` on its upper bound) is not
/// this test's object.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn gn_one_cpt_transit_does_not_collapse_on_the_volume_bound() {
    let model = parse_model_file(Path::new("examples/one_cpt_transit.ferx"))
        .expect("one_cpt_transit model must parse");
    let population = read_nonmem_csv(Path::new("data/datsim_oral.csv"), None, None)
        .expect("datsim_oral data must load");

    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceGn;
    opts.outer_maxiter = 500;
    opts.run_covariance_step = false;
    opts.verbose = false;
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("GN fit must return a result");

    assert!(
        !result.warnings.iter().any(|w| w.contains("trust radius collapsed")),
        "GN collapsed its trust region: {:?}",
        result.warnings
    );
    assert!(result.ofv.is_finite(), "OFV must be finite: {}", result.ofv);
    // Measured 1492.1729 after the fix against 1513.94 before; 5 OFV of headroom.
    assert!(result.ofv < 1497.0, "GN OFV {} regressed toward the collapsed 1513.94", result.ofv);
}

/// #2974: on `pkpd_nonmem`, GN's exact total-derivative rows reach a lower OFV than the
/// fixed-mode rows did (−60.097043 against −60.097016, Linux x86_64), but near the optimum
/// each predicted decrease falls below the objective's re-solve noise, the ratio test rejects
/// step after step and the radius collapses. #2738's rule refuses a small change at a collapsed
/// radius, so the fit ran on to a degenerate-BHHH collapse and reported `converged: false`. The
/// BHHH Newton decrement at that point (1.34e-4 OFV) shows nothing left to gain, so it now
/// stops converged. Mutation: `gn_collapsed_stop_converged` always false -> `converged` false.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn gn_pkpd_nonmem_converges_at_its_optimum() {
    let model = parse_model_file(Path::new("examples/pkpd_nonmem.ferx"))
        .expect("pkpd_nonmem model must parse");
    let population = read_nonmem_csv(Path::new("data/pkpd_nonmem.csv"), None, None)
        .expect("pkpd_nonmem data must load");
    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceGn;
    opts.run_covariance_step = false;
    opts.verbose = false;
    let result =
        fit(&model, &population, &model.default_params, &opts).expect("GN fit must succeed");
    eprintln!(
        "[#2974] GN pkpd_nonmem: OFV {:.6}, converged {}, warnings {:?}",
        result.ofv, result.converged, result.warnings
    );
    assert!(result.ofv.is_finite(), "OFV {}", result.ofv);
    assert!(result.converged, "GN must report convergence at its optimum");
    // At or below the fixed-mode rows' stop (−60.097016); 1e-5 is the last printed digit.
    assert!(
        result.ofv < -60.097016 + 1e-5,
        "OFV {:.6} above the fixed-mode rows' −60.097016",
        result.ofv
    );
}

/// At `maxiter = 0` the Gauss–Newton hybrid, alone or ahead of `focei`, is an evaluation
/// (#3261): its OFV, θ, Ω and σ are pure GN's at `maxiter = 0`, it does not report
/// convergence, and `FitResult.evaluation_only` says so. Compared with `gn`, not with the
/// input: the pack/unpack round trip moves θ by ~2.2e-16 on every method.
///
/// Not gated: this evaluates once and never runs to convergence (#1132). Before the fix
/// the polish ran and the hybrid reported −286.004220, converged, against `gn`'s
/// −182.666708 (macOS arm64, `b0a3f5cc5`). Mutations: delete the `runs_outer_optimizer`
/// conjunct on `do_polish` → the OFV assert; drop `FoceGnHybrid` from
/// `evaluates_at_maxiter_zero` → the `evaluation_only` assert.
#[test]
fn gn_hybrid_at_maxiter_zero_is_gns_evaluation() {
    let (model, population) = warfarin_data_and_model();
    let run = |methods: &[EstimationMethod]| {
        let opts = FitOptions {
            method: methods[methods.len() - 1],
            methods: if methods.len() > 1 { methods.to_vec() } else { Vec::new() },
            outer_maxiter: 0,
            run_covariance_step: false,
            threads: Some(1),
            verbose: false,
            ..FitOptions::default()
        };
        fit(&model, &population, &model.default_params, &opts).expect("evaluation must succeed")
    };
    let gn = run(&[EstimationMethod::FoceGn]);
    assert!(gn.ofv.is_finite(), "gn OFV {}", gn.ofv);
    assert!(gn.evaluation_only && !gn.converged, "gn at maxiter 0 is the twin evaluation");
    let values = |r: &ferx_core::FitResult| -> Vec<f64> {
        std::iter::once(r.ofv)
            .chain(r.theta.iter().copied())
            .chain(r.omega.iter().copied())
            .chain(r.sigma.iter().copied())
            .collect()
    };
    for chain in [
        &[EstimationMethod::FoceGnHybrid][..],
        &[EstimationMethod::FoceGnHybrid, EstimationMethod::FoceI][..],
    ] {
        let r = run(chain);
        // The hybrid packs and unpacks once more than `gn`, and `exp(ln(x))` is not exact:
        // measured 2 ulp (4e-16) on one Ω entry, the rest equal.
        let (got, want) = (values(&r), values(&gn));
        assert_eq!(got.len(), want.len());
        assert!(
            got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-14 * b.abs()),
            "{chain:?}: OFV {:.6} θ {:?} vs gn OFV {:.6} θ {:?}",
            r.ofv,
            r.theta,
            gn.ofv,
            gn.theta
        );
        assert!(!r.converged, "{chain:?}: an evaluation does not converge");
        assert!(r.evaluation_only, "{chain:?}: evaluation_only must be true");
    }
}

/// Fit `model` on `population` from `default_params` with every θ scaled by
/// `theta_scale`, no covariance step, at the given method and budgets.
fn gn_fit(
    model: &ferx_core::types::CompiledModel, population: &ferx_core::types::Population,
    method: EstimationMethod, outer_maxiter: usize, inner_maxiter: usize, theta_scale: f64,
) -> ferx_core::types::FitResult {
    let mut params = model.default_params.clone();
    for t in params.theta.iter_mut() {
        *t *= theta_scale;
    }
    let opts = FitOptions {
        method,
        outer_maxiter,
        inner_maxiter,
        run_covariance_step: false,
        ..FitOptions::default()
    };
    fit(model, population, &params, &opts).expect("GN fit must succeed")
}

/// #2519: a `gn_hybrid` fit whose FOCE-I polish scores above the GN result reports the
/// GN result, never the polish. The gate is `polish_accepted = polish_penalized < gn_ofv`
/// (`gauss_newton.rs`), and the GN-family fits run no `W_ABOVE_START` check of their own.
///
/// `two_cpt_oral_cov`, full population, `inner_maxiter = 2`: GN ends at −1199.313867.
/// The polish's first evaluation, at the GN endpoint, is guard-rejected (29 of 30
/// subjects unconverged cold, 9 after the warm re-solve); it finds no feasible
/// evaluation and reports the GN endpoint's own parameters re-scored at 166.420650,
/// which is 906.87 above the start (−740.452988, `gn` at `maxiter = 0`). The hybrid
/// discards it and reports pure `gn`'s value bit for bit.
///
/// Measured at `b0a3f5cc5`, macOS arm64 and Linux x86_64 (identical to 6 decimals).
/// Mutation `polish_accepted = true` → hybrid 166.420650 > start, reddens this test.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn gn_hybrid_discards_a_polish_that_scores_above_the_gn_result() {
    let model = parse_model_file(Path::new("examples/two_cpt_oral_cov.ferx"))
        .expect("two_cpt_oral_cov model must parse");
    let population = read_nonmem_csv(Path::new("data/two_cpt_oral_cov.csv"), None, None)
        .expect("two_cpt_oral_cov data must load");
    let start = gn_fit(&model, &population, EstimationMethod::FoceGn, 0, 1, 1.0).ofv;
    let gn = gn_fit(&model, &population, EstimationMethod::FoceGn, 200, 1, 1.0).ofv;
    let hybrid = gn_fit(&model, &population, EstimationMethod::FoceGnHybrid, 200, 1, 1.0);
    eprintln!("[#2519 T1] start {start:.6}, gn {gn:.6}, gn_hybrid {:.6}", hybrid.ofv);
    assert!(
        start.is_finite() && gn.is_finite() && hybrid.ofv.is_finite(),
        "start {start}, gn {gn}, hybrid {}",
        hybrid.ofv
    );
    assert_eq!(hybrid.ofv.to_bits(), gn.to_bits(), "hybrid {} must report gn's {gn}", hybrid.ofv);
    assert!(hybrid.ofv <= start, "hybrid {} above its start {start}", hybrid.ofv);
    // Cannot fail today: `W_ABOVE_START`'s only emitter is `floor_escape.rs`, which the
    // GN arm of `fit` does not reach. It guards a future edit that routes GN through
    // that check: a fit that ends below its start must not carry the warning.
    assert!(
        !hybrid.warnings.iter().any(|w| w.starts_with("W_ABOVE_START")),
        "{:?}",
        hybrid.warnings
    );
}

/// #2519: a `gn` fit keeps a trust-region step only when it lowers the objective, so it
/// never reports above its start. The gate is `update_trust_radius`'s `rho ≥ 0.25`
/// together with the `if !accepted` revert at its call site (`gauss_newton.rs`).
///
/// `warfarin`, first 4 subjects, θ × 0.3, `inner_maxiter = 1`: start 3902.243656
/// (`maxiter = 0`), reported −133.363727. With the revert removed (`if !accepted` →
/// `if false`) the fit reports 226279.422552 on macOS arm64 and 226260.103640 on Linux
/// x86_64; `update_trust_radius` accepting ρ < 0.25 reports the same. Start and baseline
/// agree on both platforms to 6 decimals (measured at `b0a3f5cc5`). The mutant matches
/// the baseline through `outer_maxiter = 10` (#2519 plan, §0), so this needs the full
/// budget.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn gn_never_reports_above_its_start() {
    let (model, mut population) = warfarin_data_and_model();
    population.subjects.truncate(4);
    let start = gn_fit(&model, &population, EstimationMethod::FoceGn, 0, 1, 0.3).ofv;
    let reported = gn_fit(&model, &population, EstimationMethod::FoceGn, 200, 1, 0.3).ofv;
    eprintln!("[#2519 T2] start {start:.6}, gn {reported:.6}");
    assert!(start.is_finite() && reported.is_finite(), "start {start}, gn {reported}");
    assert!(reported <= start, "gn {reported} above its start {start}");
}
