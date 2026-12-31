//! The covariance step's Hessian of a subject whose censored rows share a joint probability.
use super::*;
use crate::parser::model_parser::parse_full_model;
use crate::sens::ode_provider::adjoint::{
    subject_adjoint_cov_block_with_gradient_at, Objective, PackedPoint,
};

/// [`subject_cov_block`]'s differences against those of two wide steps extrapolated to none
/// (Richardson), one sigma and two, FOCEI and Laplace, relative to the largest entry. The exact
/// second derivatives do not exist for such a subject: they are declined, and the R matrix is not.
/// Dies under: a mode that is not re-solved at the moved point.
#[test]
fn a_differenced_block_is_the_exact_one() {
    let csv = "ID,TIME,AMT,EVID,MDV,CMT,DV,CENS\n1,0,100,1,1,1,0,0\n1,0.5,0,0,0,1,1.92,0\n\
               1,1.5,0,0,0,1,1.83,0\n1,3,0,0,0,1,1.41,0\n1,5,0,0,0,1,1.35,1\n1,8,0,0,0,1,1.35,1\n\
               1,12,0,0,0,1,1.35,1\n";
    let file = tempfile::NamedTempFile::with_suffix(".csv").unwrap();
    std::fs::write(file.path(), csv).unwrap();
    for (sigmas, error) in [
        ("  sigma PROP ~ 0.02\n", "proportional(PROP)"),
        ("  sigma PROP ~ 0.02\n  sigma ADD ~ 0.03\n", "combined(PROP, ADD)"),
    ] {
        let parsed = parse_full_model(&format!(
            "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 1.0, 500.0)\n  \
             theta RHO(0.4, 0.0, 0.9)\n  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n{sigmas}\
             [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n\
             [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\
             [error_model]\n  DV ~ {error}\n  correlation ar1(RHO) by ID\n\
             [fit_options]\n  bloq_method = m3\n"
        ))
        .unwrap();
        let model = &parsed.model;
        let path = file.path().to_str().unwrap();
        let covariates = &parsed.covariate_decls;
        let (mut pop, _) =
            crate::api::read_population_for(model, covariates, path, None, None, None, &[])
                .unwrap();
        crate::stats::residual_error::assign_residual_groups(model, &mut pop);
        let subject = &pop.subjects[0];
        assert!(censored_rows_couple(model, subject));
        let template = &model.default_params;
        let x = pack_params(template);
        let axes: Vec<usize> = (0..x.len()).collect();
        for (method, objective) in [
            (EstimationMethod::FoceI, Objective::Focei),
            (EstimationMethod::Laplace, Objective::Agq { n_agq: 1, exact: true }),
        ] {
            let options = FitOptions { method, inner_tol: 1e-10, ..FitOptions::default() };
            let mu_k = compute_mu_k(model, &template.theta, options.mu_referencing);
            let ebe = find_ebe_for_stage(
                model,
                subject,
                template,
                500,
                1e-10,
                None,
                Some(&mu_k),
                0,
                &options,
            );
            let b = ebe.eta.as_slice();
            let pt = PackedPoint::new(template, &x).unwrap();
            let exact = subject_adjoint_cov_block_with_gradient_at(
                model, subject, &pt, b, objective, &axes,
            );
            assert!(exact.is_none());
            // The R matrix of the covariance step and of the outer Newton steps still forms.
            let modes = [ebe.eta.clone()];
            let AnalyticCovAssembly::Full(r) =
                analytic_cov_assembly(model, &pop, template, &x, &modes, &[Vec::new()], &options)
            else {
                panic!("{error}, {objective:?}: no R matrix");
            };
            assert!(r.iter().all(|v| v.is_finite()));
            let (_, differenced) =
                subject_cov_block(model, subject, template, &pt, &x, b, objective, &axes, &options)
                    .unwrap();
            let wide = |eps: f64| {
                differenced_cov_block(
                    model, subject, template, &x, b, objective, &axes, &options, eps,
                )
                .unwrap()
                .1
            };
            let limit = (wide(5e-3) * 4.0 - wide(1e-2)) / 3.0;
            let gap = (&differenced - &limit).amax() / limit.amax();
            println!("{error}, {objective:?}: {gap:.1e}");
            assert!(gap < 1e-5, "{error}, {objective:?}: {gap:e}");
        }
    }
}
