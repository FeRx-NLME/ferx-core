//! Integration tests for the BOBYQA and trust_region outer optimizers.
//!
//! These fit the warfarin example and assert sane convergence behaviour.
//! They don't reproduce reference estimates bit-for-bit — BOBYQA is
//! derivative-free and trust-region uses a CG subproblem, so both take
//! different paths than SLSQP and can settle on slightly different
//! points. The asserts are loose enough to catch "regression to garbage"
//! while tolerating normal optimizer jitter.

use ferx_core::parser::model_parser::parse_model_file;
use ferx_core::{fit, read_nonmem_csv, EstimationMethod, FitOptions, Optimizer};
use std::path::Path;

fn data_and_model() -> (ferx_core::types::CompiledModel, ferx_core::types::Population) {
    let model =
        parse_model_file(Path::new("examples/warfarin.ferx")).expect("warfarin example must parse");
    let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
        .expect("warfarin data must load");
    (model, population)
}

fn base_options() -> FitOptions {
    let mut opts = FitOptions::default();
    opts.verbose = false;
    opts.run_covariance_step = false; // skip FD Hessian — not what we're testing
    opts.outer_maxiter = 100;
    opts
}

#[test]
fn slsqp_reaches_a_sane_ofv() {
    // Baseline: SLSQP (default) should converge on warfarin to a moderate OFV.
    // Used as a reference point for the BOBYQA / trust-region assertions.
    let (model, population) = data_and_model();
    let mut opts = base_options();
    opts.optimizer = Optimizer::Slsqp;
    let result =
        fit(&model, &population, &model.default_params, &opts).expect("slsqp fit must succeed");
    assert!(result.ofv.is_finite(), "SLSQP OFV should be finite, got {}", result.ofv);
}

#[test]
fn bobyqa_fit_converges_to_finite_ofv() {
    let (model, population) = data_and_model();
    let mut opts = base_options();
    opts.optimizer = Optimizer::Bobyqa;
    // BOBYQA is derivative-free: one "iteration" is cheap but it needs many
    // to triangulate a quadratic. Give it a bit more headroom.
    opts.outer_maxiter = 200;
    let result =
        fit(&model, &population, &model.default_params, &opts).expect("bobyqa fit must succeed");
    assert!(result.ofv.is_finite(), "BOBYQA OFV must be finite, got {}", result.ofv);
    // Theta should stay inside the declared bounds from the model file.
    for (i, &th) in result.theta.iter().enumerate() {
        let lo = model.default_params.theta_lower[i];
        let hi = model.default_params.theta_upper[i];
        assert!(th > lo && th < hi, "theta[{}] = {} escaped bounds", i, th);
    }
}

#[test]
fn trust_region_fit_converges_to_finite_ofv() {
    let (model, population) = data_and_model();
    let mut opts = base_options();
    opts.optimizer = Optimizer::TrustRegion;
    opts.steihaug_max_iters = Some(30);
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("trust_region fit must succeed");
    assert!(result.ofv.is_finite(), "trust_region OFV must be finite, got {}", result.ofv);
    for (i, &th) in result.theta.iter().enumerate() {
        let lo = model.default_params.theta_lower[i];
        let hi = model.default_params.theta_upper[i];
        assert!(th > lo && th < hi, "theta[{}] = {} escaped bounds", i, th);
    }
}

#[test]
fn bobyqa_ofv_no_worse_than_slsqp_on_warfarin() {
    // Sanity check: BOBYQA must find a fit that is at least as good as SLSQP
    // by OFV (allowing a small slack for the derivative-free optimizer's
    // coarser termination). The earlier theta-agreement test was misleading
    // — it passed only because the original BOBYQA configuration barely
    // moved from the initial values, which made it spuriously "agree" with
    // SLSQP's local minimum. Once BOBYQA can actually explore (rhobeg set,
    // xtol loosened) it routinely finds a better OFV on warfarin than SLSQP
    // does, so the right invariant is OFV-not-worse, not theta-agreement.
    let (model, population) = data_and_model();

    let mut opts_slsqp = base_options();
    opts_slsqp.optimizer = Optimizer::Slsqp;
    let r_slsqp = fit(&model, &population, &model.default_params, &opts_slsqp)
        .expect("slsqp fit must succeed");

    let mut opts_bobyqa = base_options();
    opts_bobyqa.optimizer = Optimizer::Bobyqa;
    opts_bobyqa.outer_maxiter = 300;
    let r_bobyqa = fit(&model, &population, &model.default_params, &opts_bobyqa)
        .expect("bobyqa fit must succeed");

    // BOBYQA's OFV should be ≤ SLSQP's + 5 units of slack. The bug we
    // care about catching is "BOBYQA is stuck near the initial point",
    // which on warfarin produces an OFV gap of ~150 vs converged SLSQP
    // (worst-case observed pre-fix). A 5-unit slack sits well inside
    // that gap while staying loose enough to absorb the derivative-free
    // optimizer's coarser termination.
    assert!(
        r_bobyqa.ofv <= r_slsqp.ofv + 5.0,
        "BOBYQA OFV {} should be no worse than SLSQP OFV {} + 5",
        r_bobyqa.ofv,
        r_slsqp.ofv,
    );
}

#[test]
fn slsqp_stops_via_stagnation_well_before_a_generous_maxeval() {
    // Regression: on γ-bearing FOCEI scenarios SLSQP used to grind through
    // hundreds of post-convergence evals without terminating. The
    // stagnation guard short-circuits once recent evals show no OFV
    // improvement so NLopt's xtol/ftol can fire.
    let (model, population) = data_and_model();
    let mut opts = base_options();
    opts.optimizer = Optimizer::Slsqp;
    opts.outer_maxiter = 1000;

    let result =
        fit(&model, &population, &model.default_params, &opts).expect("slsqp fit must succeed");
    assert!(result.ofv.is_finite());
    // FD-mode unbounded budget is outer_maxiter * (n+1). Asserting a small
    // fraction of that keeps the assertion meaningful as n grows.
    let n_params = model.default_params.theta.len()
        + model.default_params.omega.matrix.nrows()
        + model.default_params.sigma.values.len();
    let budget = opts.outer_maxiter * (n_params + 1);
    let ceiling = budget / 4;
    assert!(
        result.n_iterations < ceiling,
        "SLSQP burned {} evals (ceiling {}, n={}) — stagnation guard should fire earlier",
        result.n_iterations,
        ceiling,
        n_params,
    );
}

// `stagnation_guard_toggle_runs_to_natural_termination` was removed:
// SLSQP's own `XtolReached` now fires on warfarin at ~eval 100 — well
// before the guard window (~50 evals past the last improvement at ~eval
// 65, so eval ~115).  Both guard-on and guard-off therefore exit with
// identical OFV at exactly the same eval count, so the toggle no longer
// discriminates and the e2e test cannot tell whether the guard wired
// through.  The guard's mechanism is now verified directly by the
// `detect_stagnation_*` unit tests in `src/estimation/outer_optimizer.rs`,
// which is stricter coverage than the e2e ever provided (every branch of
// the `detect_stagnation` predicate is exercised).
//
// The companion test
// `slsqp_stops_via_stagnation_well_before_a_generous_maxeval` (above) is
// retained: it still passes and provides end-to-end coverage that the
// outer loop terminates well below the maxeval ceiling.

#[test]
fn final_ofv_no_worse_than_best_seen_during_trace() {
    // Regression for issue #59: when the stagnation guard short-circuits
    // by returning `best_ofv` with zero gradient, NLopt would still return
    // its *last evaluated* x rather than the best-seen one. The final OFV
    // could then be measurably worse than an intermediate value (and the
    // covariance step would silently fail because the Hessian was being
    // computed off-minimum). The fix tracks the best (xs, OFV) externally
    // and restores x0 to it before the final inner loop runs.
    let (model, population) = data_and_model();
    let mut opts = base_options();
    opts.optimizer = Optimizer::Slsqp;
    opts.outer_maxiter = 1000;
    opts.optimizer_trace = true;
    opts.run_covariance_step = false;
    // Pin to a single worker. The optimizer trace keeps its `TraceWriter` in a
    // thread-local (`estimation::trace`), so init/write/finish must all land on
    // the same thread. `fit_inner` runs inside a shared rayon pool, and after a
    // per-subject `par_iter` rayon may resume the outer-loop continuation on a
    // *different* worker — stranding the writer (empty trace, `trace_path` None).
    // That migration is near-certain when the whole test binary runs concurrent
    // fits on the shared pool. One worker => no migration => deterministic trace.
    // (The regression under test — #59 best-seen restoration — is thread-agnostic.)
    opts.threads = Some(1);

    let result =
        fit(&model, &population, &model.default_params, &opts).expect("slsqp fit must succeed");
    assert!(result.ofv.is_finite());

    let trace_path =
        result.trace_path.clone().expect("optimizer_trace=true must produce a trace path");
    let csv = std::fs::read_to_string(&trace_path).expect("trace file must be readable");
    assert_eq!(
        result.trace_csv.as_deref(),
        Some(csv.as_str()),
        "the fit holds the trace file's text"
    );
    let mut lines = csv.lines();
    lines.next().expect("trace must have a header"); // skip header
    let min_trace_ofv = lines
        .filter_map(|line| {
            // Columns: iter,method,phase,ofv,...
            let ofv = line.split(',').nth(3)?;
            ofv.parse::<f64>().ok()
        })
        .filter(|x| x.is_finite())
        .fold(f64::INFINITY, f64::min);

    assert!(min_trace_ofv.is_finite(), "trace must record at least one finite OFV");
    // Tolerance absorbs the slight OFV change from the final fresh-start
    // inner loop (vs the warm-started ones during the trace). Without the
    // best-seen restoration, the gap can blow up arbitrarily as the
    // optimizer drifts off-minimum during the short-circuit phase.
    assert!(
        result.ofv <= min_trace_ofv + 0.5,
        "final OFV {} is worse than best-seen OFV {} (Δ = {})",
        result.ofv,
        min_trace_ofv,
        result.ofv - min_trace_ofv,
    );

    let _ = std::fs::remove_file(&trace_path);
}

/// Verify that the GN trust-region loop (replacing LM + backtracking) produces
/// a finite, non-NaN result after a handful of outer iterations. This exercises
/// the full `solve_trust_region_subproblem` → `run_inner` → TR-ratio path
/// without waiting for convergence. Uses `outer_maxiter = 5` so it runs fast
/// on every PR.
#[test]
fn gn_tr_warmstart_returns_finite_ofv() {
    let (model, population) = data_and_model();
    let mut opts = base_options();
    opts.method = EstimationMethod::FoceGn;
    opts.outer_maxiter = 5;
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("GN trust-region must not panic");
    assert!(result.ofv.is_finite(), "GN-TR OFV must be finite after 5 iters, got {}", result.ofv);
    assert!(!result.theta.iter().any(|x| x.is_nan()), "GN-TR theta must not contain NaN");
}

/// Verify that the pre-warm cache change in `cost()` is transparent end-to-end:
/// after the refactor, `gradient()` is called on the same x that `cost()` just
/// evaluated (partial hit path), and the result must still be a finite, non-NaN OFV.
/// Uses a very low `outer_maxiter` so this runs fast on every PR.
#[test]
fn trust_region_cost_prewarm_cache_is_transparent() {
    let (model, population) = data_and_model();
    let mut opts = base_options();
    opts.optimizer = Optimizer::TrustRegion;
    opts.steihaug_max_iters = Some(5);
    opts.outer_maxiter = 5;
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("trust_region must not panic with cost() pre-warm cache");
    assert!(result.ofv.is_finite(), "OFV must be finite after cost() pre-warm, got {}", result.ofv);
    assert!(
        !result.theta.iter().any(|x| x.is_nan()),
        "theta must not contain NaN after cost() pre-warm"
    );
}

#[test]
fn steihaug_max_iters_is_respected_by_trust_region() {
    // A very small steihaug_max_iters degrades step quality but should still
    // return a valid FitResult without crashing. Catches regressions in the
    // wiring from FitOptions to the argmin Steihaug subsolver.
    let (model, population) = data_and_model();
    let mut opts = base_options();
    opts.optimizer = Optimizer::TrustRegion;
    opts.steihaug_max_iters = Some(2); // intentionally aggressive
    opts.outer_maxiter = 30;
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("trust_region with tight CG budget must still return");
    assert!(result.ofv.is_finite());
}

/// IOV analytical gradient path: fit() on warfarin_iov with method=focei and
/// outer_maxiter=5 must complete without panic and return a finite OFV.
///
/// This confirms the new IOV analytical gradient is wired through the outer
/// optimizer without running to convergence (slow-test) — any panic or NaN
/// means the IOV analytical path broke.
#[test]
fn iov_analytical_gradient_path_returns_finite_ofv() {
    let model =
        ferx_core::parser::model_parser::parse_model_file(Path::new("examples/warfarin_iov.ferx"))
            .expect("warfarin_iov model must parse");
    let population =
        ferx_core::read_nonmem_csv(Path::new("data/warfarin_iov.csv"), None, Some("OCC"))
            .expect("warfarin_iov data must load");

    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceI;
    opts.outer_maxiter = 5;
    opts.run_covariance_step = false;
    opts.verbose = false;
    let result =
        fit(&model, &population, &model.default_params, &opts).expect("IOV fit must not error");
    assert!(result.ofv.is_finite(), "IOV fit OFV must be finite, got {}", result.ofv);
}

/// Fast coverage for the `Rescale2` scaling path and the non-mu-ref (covariate)
/// θ-gradient FD branch — neither is reachable from the warfarin tests (warfarin
/// is all mu-ref + the fast tests use BOBYQA). `two_cpt_oral_cov` has
/// non-mu-referenced covariate coefficients (`THETA_WT`/`THETA_CRCL`), so:
///   - built-in `Bfgs` under the `Auto` default resolves to `Rescale2`, running
///     `compute_rescale2_scale` and the `optimize_bfgs` scale block;
///   - the covariate θ columns exercise the analytic Laplace θ-gradient's FD
///     branch (the mu-ref shortcut handles only mu-referenced thetas);
///   - `covariance_method = rsr` runs the score cross-product (the `log|H̃|`
///     EBE-response) over those covariate columns.
/// A modest `outer_maxiter` keeps it fast — this guards that the paths execute
/// and a covariance status is decided, not convergence accuracy.
#[test]
fn bfgs_rescale2_and_covariate_covariance_paths_run() {
    use ferx_core::{CovarianceMethod, CovarianceStatus};
    let model = parse_model_file(Path::new("examples/two_cpt_oral_cov.ferx"))
        .expect("two_cpt_oral_cov model must parse");
    let population = read_nonmem_csv(Path::new("data/two_cpt_oral_cov.csv"), None, None)
        .expect("two_cpt_oral_cov data must load");
    let mut opts = FitOptions::default(); // parameter_scaling = Auto (→ Rescale2 for bfgs)
    opts.method = EstimationMethod::FoceI;
    opts.optimizer = Optimizer::Bfgs; // built-in BFGS scale block
    opts.outer_maxiter = 8; // exercise paths; convergence not required
    opts.run_covariance_step = true;
    opts.covariance_method = CovarianceMethod::Sandwich; // rsr → score cross-product
    opts.verbose = false;
    let r = fit(&model, &population, &model.default_params, &opts)
        .expect("two_cpt_oral_cov FOCEI bfgs+rsr fit must run");
    assert!(r.ofv.is_finite(), "OFV must be finite, got {}", r.ofv);
    assert_ne!(
        r.covariance_status,
        CovarianceStatus::NotRequested,
        "covariance was requested; status must be decided"
    );
}

/// Pre-flight flat-theta guard (#826): a model with a theta that never reaches
/// the objective (TVFLAT, declared but unmapped) must degrade gracefully — the
/// gradient NLopt path used to return `Failure` on eval 1 and pin every parameter
/// at its initial value. The fit now returns `Ok`, warns, freezes the flat theta
/// at its initial, and the remaining thetas move off their initials.
#[test]
fn flat_theta_is_frozen_and_fit_proceeds() {
    let model = parse_model_file(Path::new("examples/flat_theta_warfarin.ferx"))
        .expect("flat_theta_warfarin model must parse");
    let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
        .expect("warfarin data must load");
    let init = &model.default_params;
    let mut opts = base_options();
    opts.method = EstimationMethod::FoceI;
    opts.optimizer = Optimizer::NloptLbfgs; // gradient path that used to die at eval 1

    let r = fit(&model, &population, init, &opts).expect("flat-theta fit must return Ok");
    assert!(r.ofv.is_finite(), "OFV must be finite, got {}", r.ofv);

    // The flat param is named TVFLAT; locate it and its active siblings by name.
    let idx = |name: &str| r.theta_names.iter().position(|n| n == name).unwrap();
    let (i_flat, i_cl, i_v, i_ka) = (idx("TVFLAT"), idx("TVCL"), idx("TVV"), idx("TVKA"));

    // Flat theta: frozen (FIX) and held exactly at its initial value.
    assert!(r.theta_fixed[i_flat], "TVFLAT must be frozen");
    assert_eq!(r.theta[i_flat], init.theta[i_flat], "frozen TVFLAT must stay at its initial value");
    // A warning names the flat param and its lack of effect on the objective.
    assert!(
        r.warnings.iter().any(|w| w.contains("TVFLAT") && w.contains("no effect")),
        "a flat-theta warning must be emitted: {:?}",
        r.warnings
    );
    // The active thetas actually moved — the whole fit did not freeze at init.
    let moved = |i: usize| (r.theta[i] - init.theta[i]).abs() > 1e-6;
    assert!(
        moved(i_cl) || moved(i_v) || moved(i_ka),
        "active thetas must move off their initials (TVCL/TVV/TVKA): {:?}",
        r.theta
    );
}

/// #1000, Tier 3: the converged direction, end to end. `trust_region` must not
/// only stop labelling budget exhaustion as convergence — it has to be able to
/// report `converged` at all, which before the fix came for free from any `Ok(_)`
/// and now depends on the no-progress stopping rule firing.
///
/// Warfarin under `foce` settles at iteration 59, well inside this budget, so
/// reaching `maxiter` here would itself be the regression. The OFV is checked
/// against the optimizer `auto` picks for the same options rather than a
/// hardcoded constant, so the anchor cannot drift out of step with the objective
/// these options select.
///
/// `foce` specifically: on the `focei` objective this same fit settles 4.1 OFV
/// units above what `auto` reaches (−281.88 vs −286.00) — a genuine stall at a
/// non-stationary point, which is
/// [#864](https://github.com/FeRx-NLME/ferx-core/issues/864) and not what #1000
/// is about. `trust_region` reports "converged" for a stall the same way the
/// NLopt optimizers report their own `xtol`/`ftol` stops; what #1000 fixed is the
/// separate case of *budget exhaustion* being labelled converged.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn trust_region_reports_converged_when_it_settles() {
    let (model, population) = data_and_model();
    let mut opts = base_options();
    opts.method = EstimationMethod::Foce;
    opts.optimizer = Optimizer::TrustRegion;
    opts.outer_maxiter = 1000;
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("trust_region fit must succeed");

    assert!(
        result.converged,
        "a settled trust-region fit must report converged (OFV {}, warnings {:?})",
        result.ofv, result.warnings
    );
    assert!(
        !result.warnings.iter().any(|w| w.contains("iteration budget")),
        "a settled fit must not carry the budget-exhaustion warning: {:?}",
        result.warnings
    );
    // Anchor: the same fit under the default optimizer. `trust_region` may take a
    // slightly different path, but a run that reports converged must land at the
    // same optimum, not somewhere short of it.
    //
    // Deliberately **one-sided**: the failure this guards against is settling
    // *above* the optimum. A `trust_region` run that reaches a lower OFV than
    // BOBYQA is an improvement, not a regression, and must not turn the nightly
    // job red — so only the shortfall is bounded.
    let mut ref_opts = base_options();
    ref_opts.method = EstimationMethod::Foce;
    ref_opts.optimizer = Optimizer::Auto;
    ref_opts.outer_maxiter = 1000;
    let reference = fit(&model, &population, &model.default_params, &ref_opts)
        .expect("reference fit must succeed");
    assert!(
        result.ofv < reference.ofv + 0.05,
        "trust_region reported converged at OFV {} but the default optimizer reaches {}",
        result.ofv,
        reference.ofv
    );
}

/// #3638: with fewer subjects (5) than free parameters (7), the BHHH outer product has rank at
/// most 5. The exact adjoint Hessian (`exact`, and `auto`, which switches to it because BHHH is
/// rank-deficient) and the quasi-Newton model seeded from it (`bfgs`) must reach the same optimum
/// as BHHH in clearly fewer outer iterations (measured: BHHH 91, exact 31, auto 31, bfgs 35). The
/// iteration bound is what fails if the route silently falls back to BHHH, since the runs would
/// then be identical. Runs four fits to convergence, so it is gated;
/// `hessian_modes_serve_exact_or_decline_to_bhhh` and `bfgs_mode_seeds_exact_updates_then_reseeds`
/// are the per-PR checks that the matrices are served.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn trust_region_exact_hessian_matches_bhhh_with_fewer_subjects_than_parameters() {
    use ferx_core::types::TrustRegionHessian;
    let (model, mut population) = data_and_model();
    population.subjects.truncate(5);
    let run = |mode: TrustRegionHessian| {
        let mut opts = base_options();
        opts.optimizer = Optimizer::TrustRegion;
        opts.outer_maxiter = 300;
        opts.trust_region_hessian = mode;
        fit(&model, &population, &model.default_params, &opts)
            .unwrap_or_else(|e| panic!("{mode:?} fit must succeed: {e:?}"))
    };
    let bhhh = run(TrustRegionHessian::Bhhh);
    let exact = run(TrustRegionHessian::Exact);
    let auto = run(TrustRegionHessian::Auto);
    let bfgs = run(TrustRegionHessian::Bfgs);
    eprintln!(
        "bhhh {} ({} it), exact {} ({} it), auto {} ({} it), bfgs {} ({} it)",
        bhhh.ofv,
        bhhh.n_iterations,
        exact.ofv,
        exact.n_iterations,
        auto.ofv,
        auto.n_iterations,
        bfgs.ofv,
        bfgs.n_iterations
    );
    for (name, r) in [("exact", &exact), ("auto", &auto), ("bfgs", &bfgs)] {
        assert!(r.ofv.is_finite(), "{name} OFV must be finite");
        assert!(
            r.ofv <= bhhh.ofv + 0.1,
            "{name} OFV {} must not be worse than BHHH {}",
            r.ofv,
            bhhh.ofv
        );
        assert!(
            3 * r.n_iterations < 2 * bhhh.n_iterations,
            "{name} used {} outer iterations, BHHH {}: the exact Hessian was not served",
            r.n_iterations,
            bhhh.n_iterations
        );
    }
}

/// #3638: with full-rank BHHH (all 10 subjects, 7 parameters) `bfgs` reaches the BHHH optimum
/// in fewer outer iterations (measured FOCEI on Windows: BHHH 70, bfgs 31, OFV gap 3.6e-8; the
/// `1e-4` bound leaves headroom for platform and inner-solve noise). Two fits to convergence, so
/// gated; the per-PR check of the update is
/// `bfgs_mode_seeds_exact_updates_then_reseeds`.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn trust_region_bfgs_hessian_matches_bhhh_at_full_rank() {
    use ferx_core::types::TrustRegionHessian;
    let (model, population) = data_and_model();
    let run = |mode: TrustRegionHessian| {
        let mut opts = base_options();
        opts.optimizer = Optimizer::TrustRegion;
        opts.outer_maxiter = 300;
        opts.trust_region_hessian = mode;
        fit(&model, &population, &model.default_params, &opts)
            .unwrap_or_else(|e| panic!("{mode:?} fit must succeed: {e:?}"))
    };
    let bhhh = run(TrustRegionHessian::Bhhh);
    let bfgs = run(TrustRegionHessian::Bfgs);
    eprintln!(
        "bhhh {} ({} it), bfgs {} ({} it)",
        bhhh.ofv, bhhh.n_iterations, bfgs.ofv, bfgs.n_iterations
    );
    assert!(bfgs.ofv.is_finite() && bhhh.ofv.is_finite());
    assert!(
        (bfgs.ofv - bhhh.ofv).abs() < 1e-4,
        "bfgs OFV {} must match BHHH {}",
        bfgs.ofv,
        bhhh.ofv
    );
    assert!(
        3 * bfgs.n_iterations < 2 * bhhh.n_iterations,
        "bfgs used {} outer iterations, BHHH {}",
        bfgs.n_iterations,
        bhhh.n_iterations
    );
}
