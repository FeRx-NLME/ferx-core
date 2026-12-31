//! Random-effect densities with an edge or a kink under FOCEI and Laplace (normal scores).

use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::{EstimationMethod, FitOptions, ViFinalOfv};

const MODEL: &str =
    "[parameters]\n  theta TVCL(0.15, 0.001, 10.0)\n  theta TVV(8.0, 0.1, 500.0)\n  \
    theta TVKA(1.0, 0.01, 50.0)\n  omega ETA_CL ~ 0.09 density KIND\n  omega ETA_V ~ 0.04\n  \
    sigma PROP ~ 0.02\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
    V = TVV * exp(ETA_V)\n  KA = TVKA\n[structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n\
    [error_model]\n  DV ~ proportional(PROP)\n";

/// A chain of SAEM, which keeps the effects' own scale, and FOCEI, which runs on their scores:
/// the reported effects are on one scale and inside the density's support, with a covariance
/// step and an omega that is the variance.
#[test]
fn a_bounded_effect_runs_under_focei_and_in_a_chain() {
    for kind in ["uniform", "arcsine"] {
        let parsed = parse_full_model(&MODEL.replace("KIND", kind)).expect("parses");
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
        use EstimationMethod::{FoceI, Laplace, Saem};
        let mut found = Vec::new();
        for methods in [vec![FoceI], vec![Laplace], vec![Saem, FoceI]] {
            let options = FitOptions {
                method: methods[0],
                methods: methods.clone(),
                interaction: true,
                run_covariance_step: true,
                saem_n_exploration: 60,
                saem_n_convergence: 60,
                verbose: false,
                ..FitOptions::default()
            };
            let r = ferx_core::fit(&parsed.model, &pop, &parsed.model.default_params, &options)
                .unwrap_or_else(|e| panic!("{kind}, {methods:?}: {e}"));
            assert!(r.ofv.is_finite(), "{kind}, {methods:?}");
            let half = (r.omega[(0, 0)] * if kind == "uniform" { 3.0 } else { 2.0 }).sqrt();
            let etas: Vec<f64> = r.subjects.iter().map(|s| s.eta[0].abs()).collect();
            assert!(etas.iter().all(|e| e.is_finite()));
            let widest = etas.iter().copied().fold(0.0, f64::max);
            println!(
                "{kind}, {methods:?}: {:.5}, omega {:?}, widest {widest:.4} of {half:.4}, SE {:?}",
                r.ofv,
                r.omega.diagonal().as_slice(),
                r.se_omega
            );
            assert!(widest <= half * (1.0 + 1e-9), "{kind}, {methods:?}: {widest} beyond {half}");
            assert!(r.se_omega.as_ref().is_some_and(|se| se[0].is_finite() && se[0] > 0.0));
            found.push(r.ofv);
        }
        assert!((found[0] - found[2]).abs() < 1e-2, "{kind}: {found:?}");
    }
}

/// VI's Gaussian guide runs on the scores too (#1716): without the twin it draws outside the
/// support, where the objective is not finite. The reported guide is on the effect's scale.
#[test]
fn a_bounded_effect_runs_under_vi() {
    for (kind, reach) in [("uniform", 3.0_f64), ("epanechnikov", 5.0)] {
        let parsed = parse_full_model(&MODEL.replace("KIND", kind)).expect("parses");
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
        let options = FitOptions {
            method: EstimationMethod::Vi,
            methods: vec![EstimationMethod::Vi],
            vi_iters: 400,
            vi_final_ofv: ViFinalOfv::Laplace,
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let r = ferx_core::fit(&parsed.model, &pop, &parsed.model.default_params, &options)
            .unwrap_or_else(|e| panic!("{kind}: {e}"));
        let half = (r.omega[(0, 0)] * reach).sqrt();
        let vi = r.vi.as_ref().expect("a VI result");
        assert!(r.ofv.is_finite() && vi.neg_two_elbo.is_finite(), "{kind}: {}", r.ofv);
        for (mean, cov) in vi.eta_means.iter().zip(&vi.eta_covs) {
            assert!(mean[0].abs() <= half && cov[0][0] >= 0.0, "{kind}: {mean:?} beyond {half}");
        }
    }
}

fn warfarin(
    src: &str, file: &str, iov: Option<&str>,
) -> (ferx_core::types::CompiledModel, ferx_core::types::Population) {
    let parsed = parse_full_model(src).expect("parses");
    let (pop, _) =
        read_population_for(&parsed.model, &parsed.covariate_decls, file, None, iov, None, &[])
            .expect("reads");
    (parsed.model, pop)
}

fn short(method: EstimationMethod) -> FitOptions {
    FitOptions {
        method,
        methods: vec![method],
        interaction: true,
        verbose: false,
        ..FitOptions::default()
    }
}

/// A kink stays in the objective on the normal score, so its covariance is the score cross
/// product; an edge does not, and keeps the default.
#[test]
fn a_kinked_density_takes_its_covariance_from_the_scores() {
    for (kind, scores) in [("laplace", true), ("uniform", false)] {
        let (model, pop) = warfarin(&MODEL.replace("KIND", kind), "data/warfarin.csv", None);
        let options = FitOptions { run_covariance_step: true, ..short(EstimationMethod::FoceI) };
        let r = ferx_core::fit(&model, &pop, &model.default_params, &options).expect(kind);
        let said = r.warnings.iter().any(|w| w.contains("`covariance_method = s`"));
        let used = r.covariance_method == Some(ferx_core::types::CovarianceMethod::CrossProduct);
        assert_eq!((said, used), (scores, scores), "{kind}: {:?}", r.warnings);
    }
}

/// Occasion effects with an edge, flat (`iov_column`) and on two nested levels: fitted on the
/// scores, reported on the effect's scale, and simulated from there.
#[test]
fn occasion_effects_with_an_edge_fit_and_simulate() {
    let flat = MODEL
        .replace("KIND", "gamma")
        .replace("  sigma PROP", "  kappa K_CL ~ 0.04 density uniform\n  sigma PROP");
    let flat = flat.replace("CL = TVCL * exp(ETA_CL)", "CL = TVCL * ETA_CL * exp(K_CL)")
        + "[fit_options]\n  iov_column = OCC\n";
    let nested = flat.replace("[fit_options]\n  iov_column = OCC\n", "").replace(
        "  kappa K_CL ~ 0.04 density uniform\n",
        "  level PER by OCC in ID\n  level DAY by OCC in PER\n  \
             kappa K_CL ~ 0.04 at DAY density uniform\n",
    );
    for (label, src, iov) in [("flat", flat, Some("OCC")), ("nested", nested, None)] {
        let (model, pop) = warfarin(&src, "data/warfarin_iov.csv", iov);
        let options = FitOptions {
            iov_column: iov.map(str::to_string),
            run_covariance_step: false,
            ..short(EstimationMethod::FoceI)
        };
        let r = ferx_core::fit(&model, &pop, &model.default_params, &options)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let half = (r.omega_iov.as_ref().expect("an IOV Ω")[(0, 0)] * 3.0).sqrt();
        for k in r.ebe_kappas.iter().flatten() {
            assert!(k[0].abs() <= half * (1.0 + 1e-9), "{label}: {} beyond {half}", k[0]);
        }
        let mut at = model.default_params.clone();
        at.theta.clone_from(&r.theta);
        let sim = ferx_core::simulate_with_seed(&model, &pop, &at, 1, 1).expect(label);
        assert!(
            !sim.is_empty() && sim.iter().all(|s| s.outcome.continuous_value().is_finite()),
            "{label}"
        );
    }
}
