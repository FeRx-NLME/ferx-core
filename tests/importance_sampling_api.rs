//! Integration tests for the **evaluation-only** IMP stage (`imp_eval_only = true`,
//! NONMEM `IMP EONLY=1`): `[fit_options] method = [..., imp]` with the evaluator
//! flag set.
//!
//! Covers validation (an eval-only Imp must be terminal; not duplicated) and the
//! happy-path wire-up (the IS result lands on `FitResult.importance_sampling`
//! with a plausible relationship to the FOCEI Laplace OFV on a real model). The
//! estimating IMP path (default, `imp_eval_only = false`) is covered in
//! `imp_estimator_api.rs`.
//!
//! All fits here cap iterations aggressively — convergence quality is not what
//! we're testing, only the chain integration.

use ferx_core::parser::model_parser::parse_model_file;
use ferx_core::{fit, read_nonmem_csv, EstimationMethod, FitOptions, KappaTreatment};
use std::path::Path;

fn warfarin_setup() -> (ferx_core::types::CompiledModel, ferx_core::types::Population, FitOptions) {
    let model =
        parse_model_file(Path::new("examples/warfarin.ferx")).expect("warfarin model must parse");
    let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
        .expect("warfarin data must load");
    let mut opts = FitOptions::default();
    opts.verbose = false;
    opts.run_covariance_step = false;
    opts.outer_maxiter = 40;
    opts.imp_samples = 200; // fast — accuracy is checked in Tier 3
    opts.imp_seed = Some(7);
    opts.imp_eval_only = true; // this suite exercises the NONMEM EONLY=1 path
    (model, population, opts)
}

#[test]
fn imp_only_chain_runs_standalone() {
    // Standalone IMP: no preceding estimator. Evaluates the EBEs/Hessians at the
    // initial parameters and reports the −2 log L there.
    let (model, population, mut opts) = warfarin_setup();
    opts.methods = vec![EstimationMethod::Imp];
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("method = [imp] (standalone) must produce a fit");
    let imp = result
        .importance_sampling
        .as_ref()
        .expect("importance_sampling field should be populated for a standalone imp fit");
    assert!(
        imp.minus2_log_likelihood.is_finite(),
        "-2 LL must be finite, got {}",
        imp.minus2_log_likelihood
    );
    assert_eq!(result.method_chain, vec![EstimationMethod::Imp]);
}

/// The notices say these options have no effect on an evaluation (#2717), so the claim
/// itself is pinned: wiring ISCALE or the K ramp into the evaluator reddens this and the
/// warning text has to change with it. `imp_adapt_passes` is the control that shows the
/// fixture can see a change of proposal, so bit-equality is not a fixture that moves nothing.
#[test]
fn iscale_and_imp_auto_do_not_reach_an_evaluation_and_warn_through_fit() {
    use ferx_core::parser::model_parser::apply_fit_option;

    let (model, population, mut base) = warfarin_setup();
    base.methods = vec![EstimationMethod::Imp];
    let run = |keys: &[(&str, &str)]| {
        let mut opts = base.clone();
        for (key, value) in keys {
            apply_fit_option(&mut opts, key, value).expect("the option parses");
        }
        let result =
            fit(&model, &population, &model.default_params, &opts).expect("the evaluation runs");
        let imp = result.importance_sampling.clone().expect("an evaluation reports its marginal");
        (imp, result.warnings)
    };
    let notes = |warnings: &[String]| {
        warnings.iter().filter(|w| w.contains("`imp_eval_only` runs an evaluation")).count()
    };

    let (plain, plain_warnings) = run(&[]);
    assert!(plain.minus2_log_likelihood.is_finite());
    assert_eq!(notes(&plain_warnings), 0, "{plain_warnings:?}");

    let (scaled, scaled_warnings) = run(&[("iscale_min", "5"), ("iscale_max", "5")]);
    assert_eq!(scaled.minus2_log_likelihood.to_bits(), plain.minus2_log_likelihood.to_bits());
    assert_eq!(notes(&scaled_warnings), 2, "{scaled_warnings:?}");

    let (pinned, pinned_warnings) = run(&[("imp_auto", "false")]);
    assert_eq!(pinned.minus2_log_likelihood.to_bits(), plain.minus2_log_likelihood.to_bits());
    assert_eq!(notes(&pinned_warnings), 1, "{pinned_warnings:?}");

    let (unadapted, _) = run(&[("imp_adapt_passes", "0")]);
    assert_ne!(
        unadapted.minus2_log_likelihood.to_bits(),
        plain.minus2_log_likelihood.to_bits(),
        "the control must move, or equality above proves nothing"
    );
}

#[test]
fn imp_before_estimator_is_rejected() {
    // `imp` first but not terminal — caught by the "must be the final stage" rule.
    let (model, population, mut opts) = warfarin_setup();
    opts.methods = vec![EstimationMethod::Imp, EstimationMethod::FoceI];
    let err = fit(&model, &population, &model.default_params, &opts)
        .err()
        .expect("method = [imp, focei] must be rejected")
        .to_string();
    assert!(err.contains("final stage"), "expected `final stage` in error, got: {err}");
}

#[test]
fn imp_non_terminal_in_chain_is_rejected() {
    let (model, population, mut opts) = warfarin_setup();
    opts.methods = vec![EstimationMethod::FoceI, EstimationMethod::Imp, EstimationMethod::FoceI];
    let err = fit(&model, &population, &model.default_params, &opts)
        .err()
        .expect("non-terminal `imp` must be rejected")
        .to_string();
    assert!(err.contains("final stage"), "expected `final stage` in error, got: {err}");
}

#[test]
fn imp_duplicated_in_chain_is_rejected() {
    let (model, population, mut opts) = warfarin_setup();
    opts.methods = vec![EstimationMethod::FoceI, EstimationMethod::Imp, EstimationMethod::Imp];
    let err = fit(&model, &population, &model.default_params, &opts)
        .err()
        .expect("duplicated `imp` must be rejected")
        .to_string();
    assert!(err.contains("at most once"), "expected `at most once` in error, got: {err}");
}

/// #2651: every subject used to come back with ESS 0 and −2 log L = inf.
#[test]
fn imp_eval_only_evaluates_a_normal_proposal() {
    let (model, population, mut opts) = warfarin_setup();
    opts.methods = vec![EstimationMethod::Imp];
    opts.imp_proposal_df = f64::INFINITY;
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("method = [imp] with a normal proposal must produce a fit");
    let imp =
        result.importance_sampling.as_ref().expect("importance_sampling field should be populated");
    assert!(
        imp.minus2_log_likelihood.is_finite(),
        "-2 LL must be finite, got {}",
        imp.minus2_log_likelihood
    );
    assert!(imp.ess_min > 0.0, "ess_min {}", imp.ess_min);
    assert!(imp.proposal_df.is_infinite());
}

#[test]
fn imp_after_focei_populates_field() {
    let (model, population, mut opts) = warfarin_setup();
    opts.methods = vec![EstimationMethod::FoceI, EstimationMethod::Imp];
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("focei → imp chain must produce a fit");
    let imp = result
        .importance_sampling
        .as_ref()
        .expect("importance_sampling field should be populated when imp is in the chain");
    assert!(
        imp.minus2_log_likelihood.is_finite(),
        "-2 LL must be finite, got {}",
        imp.minus2_log_likelihood
    );
    assert!(
        imp.mc_standard_error >= 0.0 && imp.mc_standard_error.is_finite(),
        "MC SE must be finite & non-negative, got {}",
        imp.mc_standard_error
    );
    assert_eq!(imp.n_samples, 200);
    assert_eq!(imp.proposal_df, 5.0);
    assert!(matches!(imp.kappa_treatment, KappaTreatment::NotApplicable));
    // ESS is reported as a fraction of K — must lie in [0, 1].
    assert!((0.0..=1.0).contains(&imp.ess_min), "ess_min out of range: {}", imp.ess_min);
    assert!((0.0..=1.0).contains(&imp.ess_median), "ess_median out of range: {}", imp.ess_median);
    // method_chain preserves the full chain; `method` (the final *estimating*
    // stage) drops the IMP suffix per design.
    assert_eq!(result.method_chain, vec![EstimationMethod::FoceI, EstimationMethod::Imp]);
    assert_eq!(result.method, EstimationMethod::FoceI);
}

#[test]
fn imp_after_focei_handles_fixed_theta_omega_sigma() {
    // `warfarin_fix.ferx` FIXes TVKA (theta), ETA_KA variance (omega), and
    // PROP_ERR (sigma). Exercises that FIX values flow correctly through the
    // IS proposal — Ω⁻¹ uses the FIXED variance, σ used in the obs NLL, θ
    // unchanged across IS samples — without panicking or producing NaN LL.
    let model = parse_model_file(Path::new("examples/warfarin_fix.ferx"))
        .expect("warfarin_fix model must parse");
    let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
        .expect("warfarin data must load");
    let mut opts = FitOptions::default();
    opts.verbose = false;
    opts.run_covariance_step = false;
    opts.outer_maxiter = 40;
    opts.imp_samples = 200;
    opts.imp_seed = Some(11);
    opts.imp_eval_only = true;
    opts.methods = vec![EstimationMethod::FoceI, EstimationMethod::Imp];

    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("FIX-model focei → imp must produce a fit");
    let imp =
        result.importance_sampling.as_ref().expect("importance_sampling field should be populated");
    assert!(
        imp.minus2_log_likelihood.is_finite(),
        "−2 log L on a FIX model must be finite, got {}",
        imp.minus2_log_likelihood
    );
    // FIXED theta/omega/sigma slots must be preserved in the reported fit —
    // IS doesn't update them, but a wiring bug could surface here.
    assert!(
        model.default_params.theta_fixed.iter().any(|&f| f),
        "test fixture should have at least one FIXED theta"
    );
    for (i, &fixed) in model.default_params.theta_fixed.iter().enumerate() {
        if fixed {
            assert_eq!(
                result.theta[i], model.default_params.theta[i],
                "FIXED theta[{}] must not move",
                i
            );
        }
    }
}

#[test]
fn imp_after_saem_populates_field() {
    // SAEM → IMP is the *other* advertised chain (alongside FOCEI → IMP). SAEM
    // routes `h_matrices` through `run_inner_loop_warm` after the stochastic
    // approximation loop, so the per-subject Jacobian shape is structurally the
    // same as FOCEI's — but a future refactor of SAEM's terminal stage could
    // diverge that shape, which IMP's defensive shape check would catch as a
    // hard `Err`. This test locks in the wiring against that regression.
    //
    // Iterations are floored to the minimum SAEM accepts; convergence quality
    // is not being tested.
    let (model, population, mut opts) = warfarin_setup();
    opts.saem_n_exploration = 5;
    opts.saem_n_convergence = 5;
    opts.saem_n_mh_steps = 2;
    opts.methods = vec![EstimationMethod::Saem, EstimationMethod::Imp];
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("saem → imp chain must produce a fit");
    let imp = result
        .importance_sampling
        .as_ref()
        .expect("importance_sampling must be populated after a successful saem → imp run");
    assert!(
        imp.minus2_log_likelihood.is_finite(),
        "-2 LL must be finite after saem → imp, got {}",
        imp.minus2_log_likelihood
    );
    assert!(
        imp.mc_standard_error >= 0.0 && imp.mc_standard_error.is_finite(),
        "MC SE must be finite & non-negative, got {}",
        imp.mc_standard_error
    );
    assert_eq!(imp.n_samples, 200);
    assert!((0.0..=1.0).contains(&imp.ess_min), "ess_min out of range: {}", imp.ess_min);
    // `method_chain` keeps the IMP terminal stage; `method` drops it so the
    // canonical reported method is the last estimating stage (SAEM here).
    assert_eq!(result.method_chain, vec![EstimationMethod::Saem, EstimationMethod::Imp]);
    assert_eq!(result.method, EstimationMethod::Saem);
}

#[test]
fn imp_defensive_mixture_runs_for_both_alpha_branches() {
    // The defensive-mixture proposal (issue #528) is opt-in (default
    // `imp_defensive_alpha = 0.0`, the legacy single-proposal sampler); a small
    // positive `alpha` enables it. Both must produce a finite IS −2LL with
    // in-range ESS, and on a
    // well-identified model (warfarin) the two estimates should be close — the
    // mixture only changes things materially when the narrow proposal is
    // degenerate. This exercises both sampler branches in the fast PR job.
    let (model, population, mut opts) = warfarin_setup();
    opts.methods = vec![EstimationMethod::FoceI, EstimationMethod::Imp];
    // An adaptive evaluation floors alpha, which would make the arms one arm.
    opts.imp_adapt_passes = 0;

    opts.imp_defensive_alpha = 0.1;
    let with_mix = fit(&model, &population, &model.default_params, &opts)
        .expect("defensive-mixture imp must fit")
        .importance_sampling
        .expect("imp field populated");
    assert!(
        with_mix.minus2_log_likelihood.is_finite(),
        "mixture −2LL must be finite, got {}",
        with_mix.minus2_log_likelihood
    );
    assert!((0.0..=1.0).contains(&with_mix.ess_median));

    opts.imp_defensive_alpha = 0.0;
    let without_mix = fit(&model, &population, &model.default_params, &opts)
        .expect("legacy single-proposal imp must fit")
        .importance_sampling
        .expect("imp field populated");
    assert!(without_mix.minus2_log_likelihood.is_finite());

    // Well-identified model: the prior-defensive draws land in the same
    // high-density region, so the marginal estimate barely moves.
    let gap = (with_mix.minus2_log_likelihood - without_mix.minus2_log_likelihood).abs();
    assert!(
        gap < 20.0,
        "defensive mixture shifted warfarin IS −2LL by {gap:.2} (mix {:.2} vs legacy {:.2}); \
         expected < 20 on a well-identified model",
        with_mix.minus2_log_likelihood,
        without_mix.minus2_log_likelihood,
    );
}

#[test]
fn imp_minus2_ll_is_in_loose_neighbourhood_of_focei_ofv() {
    // Warfarin is well-sampled (≈8 obs/subject) — the Laplace approximation is
    // good here, so the IS and FOCEI likelihoods should be within tens of OFV
    // units of each other. The sparse-data test that demonstrates a larger
    // divergence lives in the Tier 3 slow suite.
    let (model, population, mut opts) = warfarin_setup();
    opts.methods = vec![EstimationMethod::FoceI, EstimationMethod::Imp];
    let result = fit(&model, &population, &model.default_params, &opts)
        .expect("focei → imp chain must produce a fit");
    let imp = result.importance_sampling.unwrap();
    let gap = (imp.minus2_log_likelihood - result.ofv).abs();
    assert!(
        gap < 100.0,
        "IS −2LL ({:.2}) and FOCEI OFV ({:.2}) diverge by {:.2}; expected < 100 on \
         well-sampled warfarin",
        imp.minus2_log_likelihood,
        result.ofv,
        gap,
    );
}

/// A lag time with a KAPPA on a bolus makes the likelihood jump, and at these parameters the
/// EBE search leaves three of the six subjects in a mode with one or two lags on the wrong side
/// of a record. The pilots must leave it. Two quadratures of the marginal, cut at the arrivals
/// and outside ferx, give 361.80 and 361.796. A proposal that stayed at the EBE read 386.8 with
/// these draws and this seed. In a copy of the sampler outside ferx no subject was off by more
/// than 0.19 over 20 seeds at K = 3000; the bound is on the sum of six.
#[test]
fn pilots_leave_a_mode_on_the_wrong_side_of_a_jump() {
    let model = parse_model_file(Path::new("tests/data/bolus_kappa_lag.ferx")).expect("parses");
    let data = Path::new("tests/data/bolus_kappa_lag.csv");
    let population = read_nonmem_csv(data, None, Some("OCC")).expect("loads");
    let mut opts = FitOptions::default();
    opts.iov_column = Some("OCC".to_string());
    opts.verbose = false;
    opts.run_covariance_step = false;
    opts.methods = vec![EstimationMethod::Imp];
    opts.imp_eval_only = true;
    opts.imp_samples = 3000;
    opts.imp_seed = Some(42);
    let result = fit(&model, &population, &model.default_params, &opts).expect("evaluates");
    let imp = result.importance_sampling.as_ref().expect("a marginal");
    let error = imp.minus2_log_likelihood - 361.80;
    println!("error {error}, worst ESS {}", imp.ess_min * 3000.0);
    assert!(error.is_finite() && error.abs() < 0.8, "off by {error}");
    let unreliable = result.warnings.iter().find(|w| w.contains("is unreliable"));
    assert!(unreliable.is_none(), "{unreliable:?}");
}
