//! Non-Gaussian random-effect distributions (#1716) through the public `fit()` /
//! `simulate()` entry points.
//!
//! Tier 2: every estimator that scores a density runs a few iterations on one and returns
//! a finite objective, on every omega-line form (copula, multivariate log-normal,
//! truncation, a `[mixture]` override, an IOV κ) and under each Bayes Ω prior.
//! Tier 3 (`slow-tests`): simulate a population with a Gamma clearance with ferx's own
//! sampler, refit it, and recover the generating parameters, which is the only check that
//! the sampler and the likelihood describe the same distribution.

use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::{EstimationMethod, FitOptions, Population, SimOutcome};

/// The warfarin model with a Gamma clearance (mean `TVCL`, variance ω) and a t volume.
const DENSITY_WARFARIN: &str = r#"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  theta NU(10.0, 2.5, 100.0)
  omega ETA_CL ~ 0.09 density gamma
  omega ETA_V  ~ 0.04 density t(NU)
  omega ETA_KA ~ 0.30
  sigma PROP_ERR ~ 0.02 (sd)

[individual_parameters]
  CL = TVCL * ETA_CL
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)
"#;

fn model_and_data() -> (ferx_core::types::CompiledModel, Population) {
    let parsed = parse_full_model(DENSITY_WARFARIN).expect("density model parses");
    let (pop, _) = read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        "data/warfarin.csv",
        None,
        None,
        None,
        &[],
    )
    .expect("warfarin data reads");
    (parsed.model, pop)
}

fn short(method: EstimationMethod, interaction: bool) -> FitOptions {
    FitOptions {
        method,
        interaction,
        outer_maxiter: 3,
        saem_n_exploration: 5,
        saem_n_convergence: 5,
        imp_iterations: 2,
        bayes_warmup: 40,
        bayes_iters: 40,
        bayes_chains: 1,
        vi_iters: 20,
        // VI's own `ofv` is NaN by design (the ELBO is a bound): report the Laplace
        // objective at its estimate, which scores the density too.
        vi_final_ofv: ferx_core::types::ViFinalOfv::Laplace,
        run_covariance_step: false,
        ..FitOptions::default()
    }
}

#[test]
fn estimated_density_shapes_are_owned_once_and_count_as_used() {
    let shared = DENSITY_WARFARIN.replace("density gamma", "density t(NU)");
    let error = parse_full_model(&shared).err().expect("shared free shape must be refused");
    assert!(error.contains("`NU`") && error.contains("used more than once"), "{error}");

    let data_read = DENSITY_WARFARIN.replace("CL = TVCL * ETA_CL", "CL = NU * TVCL * ETA_CL");
    let error = parse_full_model(&data_read).err().expect("shape read by model must be refused");
    assert!(error.contains("`NU`") && error.contains("also read by the model"), "{error}");

    let fixed = shared.replace("theta NU(10.0, 2.5, 100.0)", "theta NU(10.0, 2.5, 100.0, FIX)");
    assert!(parse_full_model(&fixed).is_ok(), "a fixed shape can be shared");
    let parsed = parse_full_model(DENSITY_WARFARIN).unwrap();
    assert!(parsed.model.parse_warnings.iter().all(|w| !w.contains("theta 'NU'")));
}

#[test]
fn foce_refuses_a_pgg_shape_that_can_go_below_two() {
    let (_, pop) = model_and_data();
    let text = DENSITY_WARFARIN
        .replace("theta NU(10.0, 2.5, 100.0)", "theta NU(2.5, 0.5, 10.0)")
        .replace("density t(NU)", "density pgg(NU)");
    let model = parse_full_model(&text).unwrap().model;
    let result =
        ferx_core::fit(&model, &pop, &model.default_params, &short(EstimationMethod::Foce, true));
    let error = result.err().expect("the free shape can reach a singular curvature").to_string();
    assert!(error.contains("density pgeneralizedgaussian"), "{error}");
}

/// With Γ(mean 1, variance 1), the latent is log Γ and its second moment
/// is about 1.98. Resetting the density M-step to that moment biases ω.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn saem_recovers_a_large_gamma_variance() {
    let text = "[parameters]\n  theta TV(10, FIX)\n  omega E ~ 0.4 density gamma\n  \
                sigma ADD ~ 0.1 FIX (sd)\n\n[individual_parameters]\n  P = TV * E\n\n\
                [structural_model]\n  y = P\n\n[error_model]\n  DV ~ additive(ADD)\n";
    let model = parse_full_model(text).unwrap().model;
    let template = Population {
        subjects: vec![ferx_core::Subject {
            id: "1".into(),
            obs_times: vec![1.0],
            obs_cmts: vec![1],
            observations: vec![10.0],
            cens: vec![0],
            ..Default::default()
        }],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let mut truth = model.default_params.clone();
    truth.omega = ferx_core::OmegaMatrix::from_matrix(
        nalgebra::DMatrix::from_element(1, 1, 1.0),
        truth.omega.eta_names.clone(),
        true,
    );
    let simulations = ferx_core::simulate_with_seed(&model, &template, &truth, 300, 2669).unwrap();
    let mut population = template.clone();
    population.subjects = simulations
        .into_iter()
        .map(|row| {
            let SimOutcome::Continuous { value } = row.outcome else { panic!("expected a DV") };
            let mut subject = template.subjects[0].clone();
            subject.id = row.sim.to_string();
            subject.observations[0] = value;
            subject
        })
        .collect();
    assert_eq!(population.subjects.len(), 300);
    let options = FitOptions {
        saem_n_exploration: 100,
        saem_n_convergence: 200,
        ..short(EstimationMethod::Saem, true)
    };
    let result = ferx_core::fit(&model, &population, &model.default_params, &options).unwrap();
    let omega = result.omega[(0, 0)];
    assert!((0.7..1.3).contains(&omega), "SAEM ω={omega}, truth 1.0");
}

/// Each estimator that scores a density returns a finite objective after a few
/// iterations. SAEM's density M-step and Bayes's Metropolis moves shift ν and the
/// gamma's ω off their initial values (under SAEM the data M-step pins ν, so only the
/// density step can move it).
/// Slow tier: 366 s of the coverage run (CI, median of 6). Per PR,
/// `every_curvature_estimator_scores_a_density` evaluates the FOCE family once, and
/// `vi_adam_omega_runs_a_density`, `a_kappa_density_fits`, `bayes_omega_priors_run` and
/// `agq_integrates_a_kink_kind_to_the_is_marginal` run VI, SAEM, Bayes and IMP on a density.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn every_density_estimator_runs() {
    let (model, pop) = model_and_data();
    for (method, interaction) in [
        (EstimationMethod::FoceI, true),
        (EstimationMethod::Foce, false),
        (EstimationMethod::Laplace, true),
        (EstimationMethod::Saem, true),
        (EstimationMethod::Imp, true),
        (EstimationMethod::Bayes, true),
        (EstimationMethod::Vi, true),
    ] {
        let r = ferx_core::fit(&model, &pop, &model.default_params, &short(method, interaction))
            .unwrap_or_else(|e| panic!("{method:?}: {e}"));
        assert!(r.ofv.is_finite() && r.ofv.abs() < 1e10, "{method:?}: OFV {}", r.ofv);
        if matches!(method, EstimationMethod::Saem | EstimationMethod::Bayes | EstimationMethod::Vi)
        {
            assert_ne!(r.theta[3], model.default_params.theta[3], "{method:?} moves ν");
            assert_ne!(r.omega[(0, 0)], 0.09, "{method:?} moves the gamma's ω");
        }
    }
}

/// FOCEI, FOCE without interaction and Laplace score the gamma + t(ν) model to a finite
/// objective at its initial estimates (`outer_maxiter = 0`), and FOCE's differs from
/// FOCEI's: the per-PR half of `every_density_estimator_runs`.
#[test]
fn every_curvature_estimator_scores_a_density() {
    let (model, pop) = model_and_data();
    let mut ofvs = Vec::new();
    for (method, interaction) in [
        (EstimationMethod::FoceI, true),
        (EstimationMethod::Foce, false),
        (EstimationMethod::Laplace, true),
    ] {
        let o = FitOptions { outer_maxiter: 0, ..short(method, interaction) };
        let r = ferx_core::fit(&model, &pop, &model.default_params, &o)
            .unwrap_or_else(|e| panic!("{method:?}: {e}"));
        assert!(r.ofv.is_finite() && r.ofv.abs() < 1e10, "{method:?}: OFV {}", r.ofv);
        ofvs.push(r.ofv);
    }
    assert_ne!(ofvs[0], ofvs[1], "FOCE scores the conditional form, not FOCEI's");
}

/// VI's Ω step under `vi_omega_update = adam` follows the Gaussian prior's gradient; a
/// density group's ω and shape θ are the density M-step's instead, so Adam runs on a
/// density model and the gamma's ω still moves.
#[test]
fn vi_adam_omega_runs_a_density() {
    let (model, pop) = model_and_data();
    let opts = FitOptions {
        vi_omega_update: ferx_core::types::ViOmegaUpdate::Adam,
        ..short(EstimationMethod::Vi, true)
    };
    let r = ferx_core::fit(&model, &pop, &model.default_params, &opts).expect("VI + Adam");
    assert!(r.ofv.is_finite(), "OFV {}", r.ofv);
    assert_ne!(r.omega[(0, 0)], 0.09, "the gamma's ω moves");
}

/// `DENSITY_WARFARIN` with its omega lines and individual parameters replaced.
fn variant(omegas: &str, indiv: &str, extra: &str) -> ferx_core::types::CompiledModel {
    let src = DENSITY_WARFARIN
        .replace(
            "  omega ETA_CL ~ 0.09 density gamma\n  omega ETA_V  ~ 0.04 density t(NU)\n  omega ETA_KA ~ 0.30\n",
            omegas,
        )
        .replace(
            "  CL = TVCL * ETA_CL\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n",
            indiv,
        )
        + extra;
    parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model
}

/// The omega-line forms beyond a single kind — a Gaussian copula of two margins, a
/// multivariate log-normal block, a truncated gamma, and a `[mixture]` class overriding a
/// density ETA's ω — each fit under FOCEI and SAEM to a finite objective, SAEM moving the
/// density's ω (only its density M-step can).
/// Slow tier: 477 s of the coverage run (CI, median of 6); per PR,
/// `every_omega_line_form_scores_under_focei`.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn every_omega_line_form_fits() {
    let (_, pop) = model_and_data();
    for (name, model) in &omega_line_forms() {
        for method in [EstimationMethod::FoceI, EstimationMethod::Saem] {
            let r = ferx_core::fit(model, &pop, &model.default_params, &short(method, true))
                .unwrap_or_else(|e| panic!("{name} {method:?}: {e}"));
            assert!(r.ofv.is_finite() && r.ofv.abs() < 1e10, "{name} {method:?}: OFV {}", r.ofv);
            if method == EstimationMethod::Saem {
                assert_ne!(r.omega[(0, 0)], 0.09, "{name}: SAEM moves the density's ω");
            }
        }
    }
}

/// Each omega-line form of `every_omega_line_form_fits` compiles and FOCEI scores it to a
/// finite objective at its initial estimates (`outer_maxiter = 0`): its per-PR half.
#[test]
fn every_omega_line_form_scores_under_focei() {
    let (_, pop) = model_and_data();
    let once = FitOptions { outer_maxiter: 0, ..short(EstimationMethod::FoceI, true) };
    for (name, model) in &omega_line_forms() {
        let r = ferx_core::fit(model, &pop, &model.default_params, &once)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(r.ofv.is_finite() && r.ofv.abs() < 1e10, "{name}: OFV {}", r.ofv);
    }
}

/// A Gaussian copula of two margins, a multivariate log-normal block, a truncated gamma, and
/// a `[mixture]` class overriding a density ETA's ω.
fn omega_line_forms() -> [(&'static str, ferx_core::types::CompiledModel); 4] {
    let plain = "  CL = TVCL * ETA_CL\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n";
    [
        (
            "copula",
            variant(
                "  block_omega (ETA_CL, ETA_V) = [0.09, 0.01, 0.04] density copula(ETA_CL = gamma, ETA_V = t(NU))\n  omega ETA_KA ~ 0.30\n",
                plain,
                "",
            ),
        ),
        (
            "mvlognormal",
            variant(
                "  block_omega (ETA_CL, ETA_V) = [0.09, 0.01, 0.04] density lognormal_mean\n  omega ETA_KA ~ 0.30 density t(NU)\n",
                "  CL = TVCL * ETA_CL\n  V  = TVV  * ETA_V\n  KA = TVKA * exp(ETA_KA)\n",
                "",
            ),
        ),
        (
            "truncated",
            variant(
                "  omega ETA_CL ~ 0.09 density truncated(gamma, 0.2, 5)\n  omega ETA_V  ~ 0.04 density t(NU)\n  omega ETA_KA ~ 0.30\n",
                plain,
                "",
            ),
        ),
        (
            "mixture",
            variant(
                "  omega ETA_CL ~ 0.09 density gamma\n  omega ETA_V  ~ 0.04 density t(NU)\n  omega ETA_KA ~ 0.30\n",
                "  CL = if (MIXNUM == 1) TVCL * ETA_CL else 2 * TVCL * ETA_CL\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n",
                "\n[mixture]\n  nsub = 2\n  logit(1) = 0\n  omega(2) ETA_CL ~ 0.2\n",
            ),
        ),
    ]
}

/// An IOV `kappa` with a density: FOCEI and SAEM fit it on warfarin's occasions, and SAEM's
/// κ density M-step moves its ω.
#[test]
fn a_kappa_density_fits() {
    let src = DENSITY_WARFARIN
        .replace(
            "  omega ETA_KA ~ 0.30\n",
            "  omega ETA_KA ~ 0.30\n  kappa K_CL ~ 0.04 density gamma\n",
        )
        .replace("  CL = TVCL * ETA_CL\n", "  CL = TVCL * ETA_CL * K_CL\n")
        + "\n[fit_options]\n  iov_column = OCC\n";
    let parsed = parse_full_model(&src).expect("kappa density model parses");
    let (pop, _) = read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        "data/warfarin_iov.csv",
        None,
        Some("OCC"),
        None,
        &[],
    )
    .expect("warfarin IOV data reads");
    let model = parsed.model;
    assert_eq!(model.kappa_densities.len(), 1);
    for method in [EstimationMethod::FoceI, EstimationMethod::Saem] {
        let opts = FitOptions { iov_column: Some("OCC".into()), ..short(method, true) };
        let r = ferx_core::fit(&model, &pop, &model.default_params, &opts)
            .unwrap_or_else(|e| panic!("{method:?}: {e}"));
        assert!(r.ofv.is_finite() && r.ofv.abs() < 1e10, "{method:?}: OFV {}", r.ofv);
        if method == EstimationMethod::Saem {
            let k = r.omega_iov.as_ref().expect("an IOV Ω")[(0, 0)];
            assert_ne!(k, 0.04, "SAEM moves the κ density's ω");
        }
        // The KAPPA row carries the κ's distribution note.
        let note = ferx_core::io::output::kappa_distribution_note(&r, 0).expect("K_CL's note");
        assert!(note.starts_with("density gamma (mean 1, CV% = "), "{note}");
        let rows = ferx_core::io::output::format_kappa_rows_from(
            &ferx_core::io::output::KappaRowsInput::from_result(&r).expect("IOV"),
            Default::default(),
        );
        assert!(rows.contains(&note), "{rows}");
    }
}

/// `bayes_omega_prior = wishart | lkj(η)`: Bayes runs under each, every block moving by
/// the Metropolis step, so the Gaussian ETA_KA's ω moves too.
#[test]
fn bayes_omega_priors_run() {
    let (model, pop) = model_and_data();
    for prior in
        [ferx_core::types::OmegaPrior::Wishart, ferx_core::types::OmegaPrior::Lkj { eta: 2.0 }]
    {
        let opts = FitOptions { bayes_omega_prior: prior, ..short(EstimationMethod::Bayes, true) };
        let r = ferx_core::fit(&model, &pop, &model.default_params, &opts)
            .unwrap_or_else(|e| panic!("{prior:?}: {e}"));
        assert!(r.ofv.is_finite(), "{prior:?}: OFV {}", r.ofv);
        assert_ne!(r.omega[(2, 2)], 0.30, "{prior:?} moves ETA_KA's ω");
    }
}

/// A density ETA's omega row and YAML entry report its distribution and the percentiles
/// of its effect; a Gaussian ETA's do not. The gamma's percentiles are those of a mean-1
/// effect, so they straddle 1.
#[test]
fn a_density_eta_reports_its_distribution() {
    let (model, pop) = model_and_data();
    let r =
        ferx_core::fit(&model, &pop, &model.default_params, &short(EstimationMethod::FoceI, true))
            .expect("FOCEI fit");
    let note = ferx_core::io::output::eta_distribution_note(&r, 0).expect("ETA_CL's note");
    // The gamma's effect has mean 1 and variance ω exactly, so its CV is 100·√ω.
    let cv = 100.0 * r.omega[(0, 0)].sqrt();
    assert!(
        note.starts_with(&format!("density gamma (mean 1, CV% = {cv:.1}): 5/50/95% = ")),
        "{note} (CV {cv})"
    );
    let [lo, mid, hi] = ferx_core::io::output::eta_effect_quantiles(&r, 0).expect("quantiles");
    assert!(lo < mid && mid < 1.0 && 1.0 < hi, "{lo} {mid} {hi}");
    // The t's effect: mean 0, variance ω ν/(ν − 2) (ω is its scale²).
    let nu = r.theta[3];
    let sd = (r.omega[(1, 1)] * nu / (nu - 2.0)).sqrt();
    let t_note = ferx_core::io::output::eta_distribution_note(&r, 1).expect("ETA_V's note");
    assert!(
        t_note.starts_with(&format!("density t(NU), ω = scale² (mean 0, SD = {sd:.4}): ")),
        "{t_note} (SD {sd})"
    );
    // The EBE table on the effect's scale: `exp(ẑ)` for the gamma, the EBE itself for
    // the t (identity map) and the Gaussian ETA_KA.
    let effects = ferx_core::io::output::eta_effects(&r);
    for (s, e) in r.subjects.iter().zip(&effects) {
        assert!(s.eta.iter().chain(e).all(|v| v.is_finite()), "{e:?}");
        assert_eq!(e[0], ferx_model::math::exp(s.eta[0]));
        assert_eq!((e[1], e[2]), (s.eta[1], s.eta[2]));
    }
    // Effect-scale shrinkage for the gamma: `1 − RMS(exp(ẑ) − 1)/√ω`, not the Gaussian
    // `1 − RMS(ẑ)/√ω`; the two differ because the latent is not centred.
    let n = r.subjects.len() as f64;
    let rms = (effects.iter().map(|e| (e[0] - 1.0).powi(2)).sum::<f64>() / n).sqrt();
    let want = 1.0 - rms / r.omega[(0, 0)].sqrt();
    let latent = (r.subjects.iter().map(|s| s.eta[0].powi(2)).sum::<f64>() / n).sqrt();
    let gaussian = 1.0 - latent / r.omega[(0, 0)].sqrt();
    assert!(r.shrinkage_eta[0].is_finite() && want.is_finite() && gaussian.is_finite());
    assert!((r.shrinkage_eta[0] - want).abs() < 1e-12, "{} vs {want}", r.shrinkage_eta[0]);
    assert!((r.shrinkage_eta[0] - gaussian).abs() > 1e-6, "the scale matters here");
    assert_eq!(ferx_core::io::output::eta_distribution_note(&r, 2), None);
    // Which summary each typical value is (#2669): the gamma's TVCL the mean of CL, the
    // symmetric t's TVV and the Gaussian TVKA medians.
    let tv: Vec<(String, String, &str)> = r
        .typical_values
        .iter()
        .map(|v| (v.theta.clone(), v.parameter.clone(), v.statistic.label()))
        .collect();
    for want in [("TVCL", "CL", "mean"), ("TVV", "V", "median"), ("TVKA", "KA", "median")] {
        assert!(
            tv.iter().any(|(t, p, st)| (t.as_str(), p.as_str(), *st) == want),
            "{want:?} in {tv:?}"
        );
    }
    let rows = ferx_core::io::output::format_omega_rows_from(
        &ferx_core::io::output::OmegaRowsInput::from_result(&r),
        Default::default(),
    );
    assert!(rows.contains(&note), "{rows}");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fit.yaml");
    ferx_core::io::output::write_estimates_yaml(&r, path.to_str().unwrap()).unwrap();
    let yaml = std::fs::read_to_string(&path).unwrap();
    assert!(yaml.contains("    distribution: gamma\n"), "{yaml}");
    assert!(yaml.contains("    effect_quantiles_5_50_95: ["), "{yaml}");
    assert!(yaml.contains("    effect_mean: 1.000000\n"), "{yaml}");
    assert!(yaml.contains(&format!("    effect_cv_pct: {cv:.2}\n")), "{yaml}");
    eprintln!("{rows}");
}

/// Simulate 1000 subjects from known parameters with a Gamma clearance (ω = 0.16, so a
/// CV of 40% on a right-skewed CL) and refit with FOCEI: the generating parameters come
/// back. Every fit-side test scores the density on data it did not draw, so only this
/// round trip sees a sampler that draws another distribution than the one scored.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_simulated_gamma_clearance_is_recovered() {
    let (model, template) = model_and_data();
    let mut truth = model.default_params.clone();
    truth.theta = vec![0.15, 9.0, 1.2, 8.0];
    truth.omega = ferx_core::types::OmegaMatrix::from_matrix(
        nalgebra::DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.16, 0.03, 0.2])),
        truth.omega.eta_names.clone(),
        true,
    );
    // 100 replicates of warfarin's 10 subjects: 1000 subjects, so ω_CL's sampling SE is
    // about √(2/1000) = 4.5%. At 210 subjects it was 9.8%, too wide to see a sampler that
    // draws another distribution.
    let n_rep = 100;
    let sims = ferx_core::simulate_with_seed(&model, &template, &truth, n_rep, 1716).unwrap();
    let mut pop = template.clone();
    pop.subjects.clear();
    for k in 0..n_rep {
        let mut rows = sims.iter().filter(|r| r.sim == k + 1);
        for subj in &template.subjects {
            let mut s = subj.clone();
            s.id = format!("{}_{}", subj.id, k + 1);
            for y in s.observations.iter_mut() {
                match rows.next().expect("one row per observation").outcome {
                    SimOutcome::Continuous { value } => *y = value,
                    ref o => panic!("expected a continuous outcome, got {o:?}"),
                }
            }
            pop.subjects.push(s);
        }
    }
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        run_covariance_step: false,
        ..FitOptions::default()
    };
    let r = ferx_core::fit(&model, &pop, &model.default_params, &opts).expect("FOCEI fit");
    let rel = |got: f64, want: f64| (got - want).abs() / want;
    let gaps = [
        ("TVCL", rel(r.theta[0], 0.15)),
        ("TVV", rel(r.theta[1], 9.0)),
        ("ω_CL", rel(r.omega[(0, 0)], 0.16)),
    ];
    eprintln!("recovery: {gaps:?}, ν = {}", r.theta[3]);
    // Measured (seed 1716): TVCL 0.9%, TVV 0.06%, ω_CL 4.0%, about one SE each; bounds
    // about 3 SE. ν (measured 12.6 against 8) is weakly identified by 1000 subjects and
    // is not asserted.
    let bounds = [0.03, 0.03, 0.15];
    for ((name, g), b) in gaps.into_iter().zip(bounds) {
        assert!(g.is_finite() && g < b, "{name}: {g}");
    }
}

/// A kind with a kink or a positive-density edge (`laplace`, `uniform`, `pareto`, …) is
/// refused under every method that reads the prior's curvature at the EBE — FOCE, the GN pair
/// and SAEM's `saem_ofv = focei` — with `E_DENSITY_UNSUPPORTED` naming FOCEI and Laplace,
/// which read the effect as a function of a normal score. A smooth kind (`gamma`) is not
/// refused under FOCEI: the gate is the kind, not the presence of a density.
#[test]
fn a_kink_kind_is_refused_where_curvature_is_read() {
    let (_, pop) = model_and_data();
    let plain = "  CL = TVCL * ETA_CL\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n";
    let kink = variant(
        "  omega ETA_CL ~ 0.09 density gamma\n  omega ETA_V  ~ 0.04 density laplace\n  omega ETA_KA ~ 0.30\n",
        plain,
        "",
    );
    for method in [EstimationMethod::Foce, EstimationMethod::FoceGn, EstimationMethod::FoceGnHybrid]
    {
        let e = ferx_core::fit(&kink, &pop, &kink.default_params, &short(method, true))
            .expect_err(&format!("{method:?} refuses a kink kind"));
        let code = e.diagnostic().map(|d| d.code.clone());
        assert_eq!(code.as_deref(), Some("E_DENSITY_UNSUPPORTED"), "{method:?}: {e}");
        let msg = e.to_string();
        assert!(msg.contains("density laplace") && msg.contains("method = focei"), "{msg}");
    }
    // Where a kink kind runs, the reported number is one that scores its prior (#2669
    // review, finding 1). IMP: `ofv` is the IS marginal itself, labelled so; SAEM: its own
    // objective, with no FOCE/Laplace diagnostic; and the covariance step, which reads the
    // FOCE curvature, is skipped with `W_DENSITY_NO_COVARIANCE` rather than reported.
    for method in [EstimationMethod::Imp, EstimationMethod::Saem, EstimationMethod::Bayes] {
        let o = FitOptions { run_covariance_step: true, ..short(method, true) };
        let r = ferx_core::fit(&kink, &pop, &kink.default_params, &o)
            .unwrap_or_else(|e| panic!("{method:?} runs a kink kind: {e}"));
        assert!(r.ofv.is_finite(), "{method:?}: OFV {}", r.ofv);
        assert!(r.covariance_matrix.is_none(), "{method:?}: a covariance matrix");
        match method {
            EstimationMethod::Imp => {
                let is = r.importance_sampling.as_ref().expect("the IS marginal");
                assert!(r.ofv_is_importance_sampling);
                assert_eq!(r.ofv_data.to_bits(), is.minus2_log_likelihood.to_bits());
                assert!(
                    r.warnings.iter().any(|w| w.starts_with("W_DENSITY_NO_COVARIANCE")),
                    "{:?}",
                    r.warnings
                );
            }
            EstimationMethod::Saem => {
                let so = r.saem_objective.as_ref().expect("SAEM's own objective");
                assert!(so.foce_ofv.is_nan(), "FOCE diagnostic {}", so.foce_ofv);
                assert!(
                    r.warnings.iter().any(|w| w.starts_with("W_DENSITY_NO_COVARIANCE")),
                    "{:?}",
                    r.warnings
                );
            }
            _ => assert!(!r.ofv_is_importance_sampling),
        }
    }
    // SAEM reporting the FOCEI objective reads the curvature: refused under the walk, and on
    // the normal score under `saem_kernel = hmc`.
    let o = FitOptions {
        saem_ofv: ferx_core::types::SaemOfv::Focei,
        ..short(EstimationMethod::Saem, true)
    };
    let e = ferx_core::fit(&kink, &pop, &kink.default_params, &o).expect_err("saem_ofv = focei");
    assert!(e.to_string().contains("saem_ofv = focei"), "{e}");
    let o = FitOptions { saem_kernel: ferx_core::types::SaemKernel::Hmc, ..o };
    let r = ferx_core::fit(&kink, &pop, &kink.default_params, &o).expect("on the normal score");
    assert!(r.ofv.is_finite(), "{}", r.ofv);
    // The other side of the gate: a smooth kind under FOCEI runs (`every_density_
    // estimator_runs` uses gamma and t).
    let (smooth, _) = model_and_data();
    assert!(ferx_core::fit(
        &smooth,
        &pop,
        &smooth.default_params,
        &short(EstimationMethod::FoceI, true)
    )
    .is_ok());
}

/// Adaptive quadrature integrates a kink kind's prior (#2669 review, finding 1): its
/// Hessian only places the nodes. So an AGQ evaluation of a one-ETA `density laplace`
/// model is accepted, and at 15 nodes equals the importance-sampling −2 log L. Measured on
/// warfarin: IS 284.69396 ± 0.0056 (K = 200 000); AGQ 284.6949 / 284.6881 / 284.6893 /
/// 284.6887 at 5 / 9 / 15 / 21 nodes; 3 nodes 284.80. The bound is 4 Monte Carlo SEs at
/// K = 20 000.
/// Dies under: AGQ refused for a kink kind, or a quadrature that misses the kink.
#[test]
fn agq_integrates_a_kink_kind_to_the_is_marginal() {
    let src = r#"
[parameters]
  theta TVCL(0.15, 0.001, 10.0)
  theta TVV(8.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  omega ETA_CL ~ 0.09 density laplace
  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)
"#;
    let parsed = parse_full_model(src).unwrap();
    let (pop, _) = read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        "data/warfarin.csv",
        None,
        None,
        None,
        &[],
    )
    .unwrap();
    let m = &parsed.model;
    let o = FitOptions {
        method: EstimationMethod::Imp,
        imp_eval_only: true,
        imp_samples: 20_000,
        run_covariance_step: false,
        ..FitOptions::default()
    };
    let r = ferx_core::fit(m, &pop, &m.default_params, &o).unwrap();
    let is = r.importance_sampling.as_ref().unwrap();
    assert!(r.ofv_is_importance_sampling && r.ofv == is.minus2_log_likelihood);
    let o = FitOptions {
        method: EstimationMethod::Laplace,
        agq_eval_only: true,
        n_agq: 15,
        run_covariance_step: false,
        ..FitOptions::default()
    };
    let agq = ferx_core::fit(m, &pop, &m.default_params, &o).expect("AGQ runs a kink kind").ofv;
    let gap = (agq - is.minus2_log_likelihood).abs();
    eprintln!(
        "AGQ(15) {agq:.5} vs IS {:.5} ± {:.5}",
        is.minus2_log_likelihood, is.mc_standard_error
    );
    assert!(gap < 4.0 * is.mc_standard_error, "gap {gap:.5}, SE {:.5}", is.mc_standard_error);
    // One node is Laplace, on the effect's normal score: measured 284.8296, 0.14 off.
    let o = FitOptions { n_agq: 1, ..o };
    let laplace = ferx_core::fit(m, &pop, &m.default_params, &o).expect("Laplace runs").ofv;
    assert!((laplace - agq).abs() < 0.2, "Laplace {laplace} against {agq}");
}

/// VI's density M-step writes only its own slots (#2669 review, finding 8): a FIXed θ keeps
/// its declared value bit for bit over a run (a full `unpack → pack` each iteration drifted
/// it by an ULP at a time), under both `vi_omega_update` modes, and the Adam mode runs with
/// the density's slots owned by the M-step.
/// Dies under: the repack restored, or the density slots left to Adam as well.
#[test]
fn vi_density_mstep_leaves_other_slots_bit_exact() {
    let src = DENSITY_WARFARIN
        .replace("theta TVKA(1.5, 0.01, 50.0)", "theta TVKA(1.4537, 0.01, 50.0) FIX");
    let parsed = parse_full_model(&src).unwrap();
    let (pop, _) = read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        "data/warfarin.csv",
        None,
        None,
        None,
        &[],
    )
    .unwrap();
    let m = &parsed.model;
    let ka = m.theta_names.iter().position(|n| n == "TVKA").unwrap();
    for update in
        [ferx_core::types::ViOmegaUpdate::ClosedForm, ferx_core::types::ViOmegaUpdate::Adam]
    {
        let o = FitOptions {
            vi_iters: 60,
            vi_omega_update: update,
            ..short(EstimationMethod::Vi, true)
        };
        let r = ferx_core::fit(m, &pop, &m.default_params, &o).unwrap();
        assert_eq!(
            r.theta[ka].to_bits(),
            m.default_params.theta[ka].to_bits(),
            "{update:?}: {}",
            r.theta[ka]
        );
        assert!(r.omega[(0, 0)].is_finite() && r.omega[(0, 0)] > 0.0, "{update:?}");
    }
}

/// The covariance step runs on a density model (#2669 review, finding 14): FOCEI on the
/// gamma CL + t(ν) V model returns a finite, positive SE for the density ω's and for the
/// shape θ ν, which enters the prior only. Every other density test runs with the step off.
/// Dies under: the step declining density subjects, a shape θ left out of its matrix, or a
/// sentinel-sized SE.
#[test]
fn the_covariance_step_gives_density_parameters_an_se() {
    let (model, pop) = model_and_data();
    let o = FitOptions {
        outer_maxiter: 40,
        run_covariance_step: true,
        ..short(EstimationMethod::FoceI, true)
    };
    let r = ferx_core::fit(&model, &pop, &model.default_params, &o).unwrap();
    let se_theta = r.se_theta.as_ref().expect("θ SEs");
    let nu = r.theta_names.iter().position(|n| n == "NU").unwrap();
    // Measured (macOS): SE(ν) = 1178 with ν at its upper bound 100 (warfarin is close to
    // Gaussian, so ν runs to the bound and its SE is wide), SE(ω) = 0.0129 and 0.0047 at
    // ω = 0.0289 and 0.0094. The upper bounds are ~10× those (#2669 review r2, row 14): a
    // sentinel-sized SE (1e10, f64::MAX) fails them.
    assert!(
        se_theta[nu].is_finite() && se_theta[nu] > 0.0 && se_theta[nu] < 1.2e4,
        "SE(ν) = {}",
        se_theta[nu]
    );
    assert!(r.se_omega.is_some(), "ω SEs");
    for i in 0..2 {
        let se =
            ferx_core::types::omega_se_at(&r.se_omega, r.omega.nrows(), i, i).unwrap_or(f64::NAN);
        assert!(se.is_finite() && se > 0.0 && se < 0.15, "SE(ω_{i}) = {se}");
    }
}

/// A density model stays on the exact adjoint engine (the compiled per-subject plans,
/// #2939): FOCEI, FOCE and Laplace fits, with the covariance step, on a closed form and on a
/// nonlinear `[odes]` twin (so the ODE adjoint runs, not the matrix exponential), report the
/// exact inner and outer gradient routes and no finite-difference fallback: no
/// `W_PLAN_FD_FALLBACK` (a plan that failed at run time) and no outer FD decline.
/// Dies under: any density term the plan recorder cannot record (a value read, an unknown
/// `JetFn`), which sends the subject to FD and raises one of the two warnings.
/// Slow tier: 316 s of the coverage run (CI, median of 6); per PR, the same routes at the
/// initial estimates (`density_fits_stay_on_the_exact_adjoint_at_the_initial_estimates`).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn density_fits_stay_on_the_exact_adjoint() {
    exact_adjoint_routes(3);
}

/// `density_fits_stay_on_the_exact_adjoint` with `outer_maxiter = 0`: every fixture's inner
/// solves and FOCEI's covariance step still record their plans and report their routes.
#[test]
fn density_fits_stay_on_the_exact_adjoint_at_the_initial_estimates() {
    exact_adjoint_routes(0);
}

fn exact_adjoint_routes(outer_maxiter: usize) {
    let ode = DENSITY_WARFARIN.replace(
        "[structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA)",
        "[structural_model]\n  ode(obs_cmt=central, states=[depot, central])\n\n\
         [odes]\n  d/dt(depot)   = -KA * depot\n  \
         d/dt(central) =  KA * depot / V - (CL/V) * central / (1 + central / 1000)",
    );
    assert_ne!(ode, DENSITY_WARFARIN, "fixture: the ODE twin was built");
    for (label, src) in [("closed form", DENSITY_WARFARIN), ("ode", ode.as_str())] {
        let parsed = parse_full_model(src).unwrap_or_else(|e| panic!("{label}: {e}"));
        let (pop, _) = read_population_for(
            &parsed.model,
            &parsed.covariate_decls,
            "data/warfarin.csv",
            None,
            None,
            None,
            &[],
        )
        .unwrap();
        let m = &parsed.model;
        for (method, interaction, n_agq) in [
            (EstimationMethod::FoceI, true, 1),
            (EstimationMethod::Foce, false, 1),
            (EstimationMethod::Laplace, true, 1),
        ] {
            let o = FitOptions {
                n_agq,
                outer_maxiter,
                run_covariance_step: method == EstimationMethod::FoceI,
                ..short(method, interaction)
            };
            let t0 = std::time::Instant::now();
            let r = ferx_core::fit(m, &pop, &m.default_params, &o)
                .unwrap_or_else(|e| panic!("{label} {method:?}: {e}"));
            eprintln!("{label} {method:?}: {:.1} s", t0.elapsed().as_secs_f64());
            assert_eq!(r.uses_ode_solver, label == "ode", "{label}: fixture route");
            let fd: Vec<&String> = r
                .warnings
                .iter()
                .filter(|w| {
                    w.starts_with("W_PLAN_FD_FALLBACK")
                        || w.contains("could not be given the exact analytic outer gradient")
                })
                .collect();
            assert!(fd.is_empty(), "{label} {method:?}: {fd:?}");
            for g in [&r.gradient_method_inner, &r.gradient_method_outer] {
                assert!(!g.to_ascii_lowercase().contains("fd"), "{label} {method:?}: {g}");
            }
            eprintln!(
                "{label} {method:?}: inner {}, outer {}, ofv {}",
                r.gradient_method_inner, r.gradient_method_outer, r.ofv
            );
        }
    }
}

/// FOCE without interaction on an IOV model with a BSV and a κ density (#1716) scores
/// every subject in the conditional form (`likelihood.rs`, the IOV dispatcher's density
/// arm) and returns a finite objective that the same fit with interaction does not share.
/// Dies under: the IOV density arm routed to Sheiner–Beal (a Gaussian marginal that does
/// not carry the density), which makes FOCE and FOCEI read the same prior term.
/// Slow tier: 110 s of the coverage run (CI, median of 6); per PR at the initial estimates
/// (`foce_without_interaction_scores_an_iov_density_model_once`).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn foce_without_interaction_scores_an_iov_density_model() {
    foce_and_focei_differ_on_an_iov_density(2);
}

/// `foce_without_interaction_scores_an_iov_density_model` at `outer_maxiter = 0`: the two
/// objectives at the same initial estimates.
#[test]
fn foce_without_interaction_scores_an_iov_density_model_once() {
    foce_and_focei_differ_on_an_iov_density(0);
}

fn foce_and_focei_differ_on_an_iov_density(outer_maxiter: usize) {
    let prep = ferx_core::prepare_run(
        "examples/warfarin_iov_eta_density.ferx",
        Some("data/warfarin_iov.csv"),
    )
    .expect("prepare");
    let (m, pop) = (&prep.parsed.model, &prep.population);
    let ofv = |interaction: bool| {
        let o = ferx_core::types::FitOptions {
            method: if interaction {
                ferx_core::types::EstimationMethod::FoceI
            } else {
                ferx_core::types::EstimationMethod::Foce
            },
            interaction,
            outer_maxiter,
            run_covariance_step: false,
            ..ferx_core::types::FitOptions::default()
        };
        ferx_core::fit(m, pop, &prep.init_params, &o).expect("fits").ofv
    };
    let (foce, focei) = (ofv(false), ofv(true));
    eprintln!("IOV density: FOCE {foce}, FOCEI {focei}");
    assert!(foce.is_finite() && focei.is_finite());
    assert_ne!(foce, focei);
}

/// IMP and VI on an IOV model with a κ density (#1716): each runs its density M-step on
/// the κ group too (the occasion segments of the draws, against Ω_IOV), so the κ variance
/// leaves its initial value and stays finite and positive.
/// Dies under: the κ segments left out of the density M-step (Ω_IOV would stay at 0.01).
/// Slow tier: 134 s of the coverage run (CI, median of 6); per PR on one IMP iteration and
/// two VI iterations (`imp_and_vi_move_a_kappa_density_block_in_one_step`).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn imp_and_vi_move_a_kappa_density_block() {
    kappa_density_moves(2, 15);
}

/// `imp_and_vi_move_a_kappa_density_block` on the fewest iterations that run each density
/// M-step.
#[test]
fn imp_and_vi_move_a_kappa_density_block_in_one_step() {
    kappa_density_moves(1, 2);
}

fn kappa_density_moves(imp_iterations: usize, vi_iters: usize) {
    use ferx_core::types::{EstimationMethod as M, FitOptions};
    let prep = ferx_core::prepare_run(
        "examples/warfarin_iov_eta_density.ferx",
        Some("data/warfarin_iov.csv"),
    )
    .expect("prepare");
    let (m, pop) = (&prep.parsed.model, &prep.population);
    let init = prep.init_params.omega_iov.as_ref().expect("IOV").matrix[(0, 0)];
    for (label, o) in [
        (
            "imp",
            FitOptions { method: M::Imp, imp_iterations, imp_samples: 40, ..FitOptions::default() },
        ),
        ("vi", FitOptions { method: M::Vi, vi_iters, vi_mc_samples: 2, ..FitOptions::default() }),
    ] {
        let o = FitOptions { run_covariance_step: false, ..o };
        let t0 = std::time::Instant::now();
        let r = ferx_core::fit(m, pop, &prep.init_params, &o)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let k = r.omega_iov.as_ref().expect("Ω_IOV")[(0, 0)];
        eprintln!("{label}: κ variance {init} → {k} ({:.1} s)", t0.elapsed().as_secs_f64());
        assert!(k.is_finite() && k > 0.0 && k != init, "{label}: {k}");
    }
}

/// Every kind of copula (#1716) fits: one representative of each class on a `copula`
/// line over a gamma clearance and a t volume under FOCEI — an Archimedean family of one
/// and of two parameters, an extreme-value family, an Archimax, FGM, Plackett, a survival
/// copula, Khoudraji, and a nested tree over all three ETAs — and the Clayton under SAEM
/// and Bayes, whose density M-step / Metropolis moves its θ. The non-elliptical group's Ω
/// block stays diagonal through every update; the block t copula fits under SAEM (FOCEI on
/// it is `a_block_t_copula_fits_under_focei`, slow-gated).
/// Slow tier (#3665): 1139 s of the core coverage run, 66 s locally; per PR
/// `every_copula_family_scores_under_focei`.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn every_copula_family_fits() {
    copula_family_fits(3);
}

/// `every_copula_family_fits` with each family's FOCEI fit at its initial estimates
/// (`outer_maxiter = 0`): every family compiles, scores to a finite objective and keeps its
/// Ω block diagonal; SAEM and Bayes still move the Clayton's θ.
#[test]
fn every_copula_family_scores_under_focei() {
    copula_family_fits(0);
}

fn copula_family_fits(focei_iters: usize) {
    let (_, pop) = model_and_data();
    let indiv = "  CL = TVCL * ETA_CL\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n";
    let line = |copula: &str| {
        variant(
            &format!(
                "  theta CA(1.0, 0.01, 20.0)\n  theta CB(1.5, 1.0, 20.0)\n  theta WA(0.4, 0.0, 1.0)\n  \
                 theta WB(0.6, 0.0, 1.0)\n  theta CC(2.0, 0.01, 20.0)\n  \
                 omega ETA_CL ~ 0.09 density gamma\n  omega ETA_V  ~ 0.04 density t(NU)\n  omega ETA_KA ~ 0.30\n  {copula}\n"
            ),
            indiv,
            "",
        )
    };
    for c in [
        "copula (ETA_CL, ETA_V) ~ clayton(CA)",
        "copula (ETA_CL, ETA_V) ~ bb1(CA, CB)",
        "copula (ETA_CL, ETA_V) ~ galambos(CA)",
        "copula (ETA_CL, ETA_V) ~ bb4(CA, CB)",
        "copula (ETA_CL, ETA_V) ~ fgm(WA)",
        "copula (ETA_CL, ETA_V) ~ plackett(CC)",
        "copula (ETA_CL, ETA_V) ~ survival(gumbel(CB))",
        "copula (ETA_CL, ETA_V) ~ khoudraji(gumbel(CB), WA, WB)",
        "copula (ETA_CL, ETA_V, ETA_KA) ~ nested(clayton(CA), ETA_KA, clayton(CC)(ETA_CL, ETA_V))",
    ] {
        let model = line(c);
        let t0 = std::time::Instant::now();
        let o = FitOptions { outer_maxiter: focei_iters, ..short(EstimationMethod::FoceI, true) };
        let r = ferx_core::fit(&model, &pop, &model.default_params, &o)
            .unwrap_or_else(|e| panic!("{c} FOCEI: {e}"));
        eprintln!("{c} FOCEI ({focei_iters} iterations): {:.1} s", t0.elapsed().as_secs_f64());
        assert!(r.ofv.is_finite() && r.ofv.abs() < 1e10, "{c}: OFV {}", r.ofv);
        assert_eq!(r.omega[(0, 1)], 0.0, "{c}: the copula block stays diagonal");
    }
    let clayton = line("copula (ETA_CL, ETA_V) ~ clayton(CA)");
    let th = clayton.theta_names.iter().position(|n| n == "CA").expect("θ");
    for method in [EstimationMethod::Saem, EstimationMethod::Bayes] {
        let t0 = std::time::Instant::now();
        let r = ferx_core::fit(&clayton, &pop, &clayton.default_params, &short(method, true))
            .unwrap_or_else(|e| panic!("clayton {method:?}: {e}"));
        eprintln!("clayton {method:?}: {:.1} s", t0.elapsed().as_secs_f64());
        assert!(r.ofv.is_finite() && r.ofv.abs() < 1e10, "{method:?}: OFV {}", r.ofv);
        assert_eq!(r.omega[(0, 1)], 0.0, "{method:?}: the copula block stays diagonal");
        assert_ne!(r.theta[th], clayton.default_params.theta[th], "{method:?} moves the copula θ");
    }
    let t_block = block_copula(", family = t()");
    let t0 = std::time::Instant::now();
    let r = ferx_core::fit(
        &t_block,
        &pop,
        &t_block.default_params,
        &short(EstimationMethod::Saem, true),
    )
    .unwrap_or_else(|e| panic!("t copula SAEM: {e}"));
    eprintln!("t copula SAEM: {:.1} s", t0.elapsed().as_secs_f64());
    assert!(r.ofv.is_finite() && r.ofv.abs() < 1e10, "t copula SAEM: OFV {}", r.ofv);
}

/// FOCEI accepts the block t copula and scores it, per PR (#3665): one objective at the
/// initial estimates (`outer_maxiter = 0`) at ν = 4 and ν = 100, against the same block
/// under the default Gaussian copula, which the t approaches as ν grows. The full FOCEI
/// fit is `a_block_t_copula_fits_under_focei`, slow-gated.
/// Dies under: FOCEI refusing the t block, scoring it as Gaussian (ν = 4 equal to it), or
/// dropping or mis-scaling the t term (ν = 100 not near it).
/// Slow-gated (#3665): every subject's compiled plan fails on this model (#3664), so the
/// three objectives run on finite differences. CI measured 906 s of its own time on one
/// per-PR shard and under 290 s on another, over the 600 s per-test limit. Move it back
/// to the per-PR tier once #3664 keeps the model on the plan.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn focei_scores_a_block_t_copula() {
    let (_, pop) = model_and_data();
    let once = FitOptions { outer_maxiter: 0, ..short(EstimationMethod::FoceI, true) };
    let ofv = |model: &ferx_core::types::CompiledModel,
               params: &ferx_core::types::ModelParameters| {
        let r = ferx_core::fit(model, &pop, params, &once).unwrap_or_else(|e| panic!("{e}"));
        assert!(r.ofv.is_finite() && r.ofv.abs() < 1e10, "OFV {}", r.ofv);
        r.ofv
    };
    let gauss_block = block_copula("");
    let gauss = ofv(&gauss_block, &gauss_block.default_params);
    let t_block = block_copula(", family = t()");
    let nu = t_block.theta_names.iter().position(|n| n == "NU_COP_ETA_CL").expect("ν");
    let at = |v: f64| {
        let mut p = t_block.default_params.clone();
        p.theta[nu] = v;
        ofv(&t_block, &p)
    };
    let (t4, t100) = (at(4.0), at(100.0));
    eprintln!("block copula at the initial estimates: Gaussian {gauss}, t(4) {t4}, t(100) {t100}");
    assert_ne!(t4, gauss, "FOCEI scores the t copula as Gaussian");
    // Measured (macOS, ci-cov): Gaussian −190.3098, t(4) −191.1029, t(100) −190.3499, so
    // |t(100) − G| / |t(4) − G| = 0.051; the bound is 2× that. With the t term dropped
    // both t OFVs sit at −185.84, a ratio of 1.
    let ratio = (t100 - gauss).abs() / (t4 - gauss).abs();
    assert!(ratio < 0.1, "t(100) {t100} not near Gaussian {gauss} (ratio {ratio})");
}

/// The block t copula of `every_copula_family_fits` under FOCEI. Slow-gated (#3665): every
/// subject's compiled plan fails on this model (#3664), so both gradients run on finite
/// differences. The fit alone measured 127 s on Linux (`ci-cov`), against 2–4 s for each
/// other copula family; in the instrumented per-PR core shard it also starved the tests
/// beside it, and the whole `eta_density_fit` binary took 5444 s (94 s before #2703).
/// Move it back into `every_copula_family_fits` once #3664 keeps it on the plan.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_block_t_copula_fits_under_focei() {
    let (_, pop) = model_and_data();
    let m = block_copula(", family = t()");
    let r = ferx_core::fit(&m, &pop, &m.default_params, &short(EstimationMethod::FoceI, true))
        .unwrap_or_else(|e| panic!("t copula FOCEI: {e}"));
    assert!(r.ofv.is_finite() && r.ofv.abs() < 1e10, "t copula FOCEI: OFV {}", r.ofv);
}

/// A gamma CL and normal V joined by a copula on one `block_omega`; `family` is appended
/// to its `copula(...)` (empty for the default Gaussian).
fn block_copula(family: &str) -> ferx_core::types::CompiledModel {
    variant(
        &format!(
            "  block_omega (ETA_CL, ETA_V) = [0.09, 0.01, 0.04] density copula(ETA_CL = gamma, ETA_V = normal{family})\n  omega ETA_KA ~ 0.30\n"
        ),
        "  CL = TVCL * ETA_CL\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n",
        "",
    )
}

/// Simulate 1000 subjects with a Clayton copula (θ = 3, Kendall's τ = 0.6) between a Gamma
/// clearance and a Gaussian volume, and refit with FOCEI: θ, ω_CL and TVCL come back. The
/// sampler (conditional inversion, then each margin's quantile) and the likelihood (the
/// copula's density off its CDF) are separate code, so only a round trip sees them
/// describe different copulas.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_simulated_clayton_copula_is_recovered() {
    let (base, template) = model_and_data();
    let _ = base;
    let model = variant(
        "  omega ETA_CL ~ 0.09 density gamma\n  omega ETA_V  ~ 0.04\n  omega ETA_KA ~ 0.30\n  theta THC(1.0, 0.01, 20.0)\n  copula (ETA_CL, ETA_V) ~ clayton(THC)\n",
        "  CL = TVCL * ETA_CL\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n",
        "",
    );
    let th = model.theta_names.iter().position(|n| n == "THC").unwrap();
    let mut truth = model.default_params.clone();
    truth.theta[0] = 0.15;
    truth.theta[1] = 9.0;
    truth.theta[2] = 1.2;
    truth.theta[th] = 3.0;
    truth.omega = ferx_core::types::OmegaMatrix::from_matrix(
        nalgebra::DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.16, 0.06, 0.2])),
        truth.omega.eta_names.clone(),
        true,
    );
    let n_rep = 100;
    let sims = ferx_core::simulate_with_seed(&model, &template, &truth, n_rep, 1716).unwrap();
    let mut pop = template.clone();
    pop.subjects.clear();
    for k in 0..n_rep {
        let mut rows = sims.iter().filter(|r| r.sim == k + 1);
        for subj in &template.subjects {
            let mut s = subj.clone();
            s.id = format!("{}_{}", subj.id, k + 1);
            for y in s.observations.iter_mut() {
                match rows.next().expect("one row per observation").outcome {
                    SimOutcome::Continuous { value } => *y = value,
                    ref o => panic!("expected a continuous outcome, got {o:?}"),
                }
            }
            pop.subjects.push(s);
        }
    }
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        run_covariance_step: false,
        ..FitOptions::default()
    };
    let r = ferx_core::fit(&model, &pop, &model.default_params, &opts).expect("FOCEI fit");
    let rel = |got: f64, want: f64| (got - want).abs() / want;
    let gaps = [
        ("TVCL", rel(r.theta[0], 0.15)),
        ("ω_CL", rel(r.omega[(0, 0)], 0.16)),
        ("θ_Clayton", rel(r.theta[th], 3.0)),
    ];
    eprintln!("copula recovery: {gaps:?}, θ = {}", r.theta[th]);
    // Measured (seed 1716): TVCL 0.0072, ω_CL 0.040, θ 0.061 (θ̂ = 2.82), each about 1 SE
    // by the asymptotic SEs: TVCL √(ω/n) ≈ 1.3%, ω_CL √(2/n) ≈ 4.5%, and θ through
    // Kendall's τ = 0.6 (SE(τ) ≈ 0.015 over 1000 pairs, dθ/dτ = 2/(1 − τ)² = 12.5, so
    // ≈ 6%). The bounds are 3 SE. A sampler and a likelihood describing different
    // copulas move θ̂ on the scale of θ itself (independence is θ = 0, a gap of 1).
    let bounds = [0.04, 0.15, 0.2];
    for ((name, g), b) in gaps.into_iter().zip(bounds) {
        assert!(g.is_finite() && g < b, "{name}: {g}");
    }
}

/// A class variance inside a copula block has no normal score, so IMP would report a second
/// moment as the width of an edge: refused.
#[test]
fn imp_refuses_an_edge_without_a_normal_score() {
    let src = "[parameters]\n  theta TVCL(0.15, 0.001, 10.0)\n  theta TVV(8.0, 0.1, 500.0)\n  \
        block_omega (ETA_CL, ETA_V) = [0.06, 0.0, 0.05] density copula(ETA_CL = uniform, \
        ETA_V = normal)\n  sigma PROP ~ 0.02\n[individual_parameters]\n  \
        CL = if (MIXNUM == 1) TVCL * exp(ETA_CL) else 2 * TVCL * exp(ETA_CL)\n  \
        V = TVV * exp(ETA_V)\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  \
        DV ~ proportional(PROP)\n[mixture]\n  nsub = 2\n  logit(1) = 0\n  \
        omega(2) ETA_CL ~ 0.2\n";
    let parsed = parse_full_model(src).expect("parses");
    let (pop, _) = read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        "data/warfarin.csv",
        None,
        None,
        None,
        &[],
    )
    .expect("reads");
    let model = parsed.model;
    let e =
        ferx_core::fit(&model, &pop, &model.default_params, &short(EstimationMethod::Imp, true))
            .expect_err("no normal score");
    assert!(e.to_string().contains("admits no normal score"), "{e}");
}
