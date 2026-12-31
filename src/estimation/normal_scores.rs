//! A FOCEI or Laplace stage on a model's twin in normal scores
//! ([`ferx_model::stats::normal_scores`]), and its result as the model's own.
//!
//! Both methods read the prior's curvature at the mode, which a density with an edge or a kink
//! does not have; the twin's prior is normal. Outside such a stage everything keeps the model's
//! latent scale: a chain hands the next stage a lifted result, and only what re-scores the
//! stage's own objective ([`scored`]) goes back to the twin.
use crate::estimation::outer_optimizer::OuterResult;
use crate::estimation::sir::SirResult;
use crate::types::{
    CompiledModel, CovarianceMethod, EstimationMethod, FitOptions, ImpmapTrace, ModelParameters,
    SaemKernel, SaemOfv, ViFinalOfv,
};
use ferx_model::internal::*;
use ferx_model::stats::normal_scores::NormalScores;
use nalgebra::{DMatrix, DVector};

/// The twin a stage of `method` runs on, `None` for one that scores the model as it is.
pub(crate) fn of_stage<'m>(
    model: &'m CompiledModel, params: &ModelParameters, method: EstimationMethod,
    options: &FitOptions,
) -> Option<&'m NormalScores> {
    let kink = || crate::stats::eta_density::kink_kind(model, params).is_some();
    let edge = || crate::stats::eta_density::edge_kind(model).is_some();
    let jumps = || model.jumps.as_ref().is_some_and(|j| j.on_density(model));
    let needed = match method {
        // Positive at its edge, a density's width has no score on the draws (Punzo and
        // Bagnato, arXiv 2006.12180); on the normal score it is a θ like another. SAEM's
        // random walk moves such a θ slowly, and keeps the effect's scale and its edge step.
        // A quadrature evaluation integrates the prior as it is.
        EstimationMethod::Imp => !options.imp_eval_only && edge(),
        EstimationMethod::Impmap => edge(),
        EstimationMethod::Saem => {
            options.saem_kernel == SaemKernel::Hmc
                && (edge() || (options.saem_ofv == SaemOfv::Focei && kink()))
        }
        // The sum over the intervals between a likelihood's jumps cuts a normal score.
        EstimationMethod::FoceI => kink() || jumps(),
        // A quadrature evaluation integrates the prior as it is.
        EstimationMethod::Laplace => {
            !(options.agq_eval_only && options.n_agq > 1) && (kink() || jumps())
        }
        // VI's Gaussian guide draws outside a bounded support.
        EstimationMethod::Vi => {
            crate::stats::eta_density::bounded_latent(model)
                || (options.vi_final_ofv == ViFinalOfv::Laplace && kink())
        }
        _ => false,
    };
    needed.then_some(())?;
    model.normal_scores.as_ref()?.as_ref().ok().map(|s| &**s)
}

/// A kink that stays on the normal score leaves the objective close to piecewise linear: its
/// curvature sits in the kinks, which a Hessian at one point does not see. The information is
/// still the variance of the score, so the covariance step of such a stage is the score cross
/// product (`covariance_method = s`), and SIR's proposal with it. Returns the note to report.
pub(crate) fn kink_covariance(
    model: &CompiledModel, params: &ModelParameters, options: &mut FitOptions,
) -> Option<String> {
    let (kind, eta) = crate::stats::eta_density::inner_kink_kind(model, params)?;
    options.covariance_method = CovarianceMethod::CrossProduct;
    options.covariance_method_set = true;
    Some(format!(
        "standard errors use `covariance_method = s`: the `{}` density of `{eta}` has a kink, \
         where a Hessian of the objective does not measure its curvature",
        kind.name()
    ))
}

/// The preceding stage's modes, on the twin's scores where this stage runs on the twin at `at`.
pub(crate) fn warm_etas(
    scores: Option<&NormalScores>, at: &ModelParameters, previous: Option<&OuterResult>,
) -> Option<Vec<DVector<f64>>> {
    let r = previous?;
    let Some(s) = scores else { return Some(r.eta_hats.clone()) };
    let class = |i: usize| r.mixture_posteriors.as_ref().map_or(1, |m| m.mixest[i] + 1);
    let lower = |(i, eta)| s.lower_eta(&at.theta, eta, false, class(i));
    Some(r.eta_hats.iter().enumerate().map(lower).collect())
}

/// The twin's `result` as the model's; `like` holds what no fit moves.
pub(crate) fn lift(
    scores: &NormalScores, mut result: OuterResult, like: &ModelParameters,
) -> OuterResult {
    let vi = result.vi.take();
    let impmap_trace = result.impmap_trace.take().map(|t| lift_trace(scores, t, like));
    let theta = &result.params.theta;
    let class = |i: usize| result.mixture_posteriors.as_ref().map_or(1, |m| m.mixest[i] + 1);
    let (mut eta_hats, mut h_matrices) = (Vec::new(), Vec::new());
    for (i, (z, h)) in result.eta_hats.iter().zip(&result.h_matrices).enumerate() {
        let (eta, jac) = scores.lift_eta(theta, z, false, class(i));
        // `∂f/∂z = ∂f/∂η·J`.
        let inverse =
            jac.try_inverse().unwrap_or_else(|| DMatrix::from_element(z.len(), z.len(), f64::NAN));
        h_matrices.push(if h.ncols() == z.len() { h * inverse } else { h.clone() });
        eta_hats.push(eta);
    }
    let kappas = result
        .kappas
        .iter()
        .map(|ks| ks.iter().map(|z| scores.lift_eta(theta, z, true, 1).0).collect())
        .collect();
    // VI's guide on the model's scale: the delta method at its mean.
    let vi = vi.map(|mut vi| {
        for (i, (mean, cov)) in vi.eta_means.iter_mut().zip(&mut vi.eta_covs).enumerate() {
            let z = DVector::from_column_slice(mean);
            let (eta, j) = scores.lift_eta(theta, &z, false, class(i));
            let c = &j * DMatrix::from_fn(z.len(), z.len(), |a, b| cov[a][b]) * j.transpose();
            mean.copy_from_slice(eta.as_slice());
            cov.iter_mut()
                .enumerate()
                .for_each(|(a, r)| r.iter_mut().enumerate().for_each(|(b, v)| *v = c[(a, b)]));
        }
        for k in vi.kappa_means.iter_mut().flatten() {
            let z = DVector::from_column_slice(k);
            k.copy_from_slice(scores.lift_eta(theta, &z, true, 1).0.as_slice());
        }
        vi
    });
    let jac = scores.packed_jacobian(&result.params, like);
    let cov = |c: &Option<DMatrix<f64>>| c.as_ref().map(|c| &jac * c * jac.transpose());
    let params = scores.lift(&result.params, like);
    for w in &mut result.warnings {
        *w = in_model_names(scores, like.theta.len(), w);
    }
    OuterResult {
        eta_hats,
        h_matrices,
        kappas,
        vi,
        impmap_trace,
        covariance_matrix: cov(&result.covariance_matrix),
        covariance_method: result.covariance_method,
        sir_fallback_proposal: cov(&result.sir_fallback_proposal),
        final_gradient: result.final_gradient.as_ref().map(|g| lift_gradient(&jac, g)),
        packed_estimate: None,
        params,
        ..result
    }
}

/// A stage's message with the twin's own θs named as what they are in the model, which has
/// `n_theta` of its own: `OMEGA(ETA)`, `OMEGA(ETA,class)` and `CORR(ETA_A,ETA_B)`.
fn in_model_names(scores: &NormalScores, n_theta: usize, text: &str) -> String {
    let own: Vec<usize> = (0..n_theta).map(|k| scores.theta(k)).collect();
    let mut out = text.to_string();
    for (i, name) in scores.model.theta_names.iter().enumerate() {
        if own.contains(&i) {
            continue;
        }
        let inner = |p: &str| name.strip_prefix(p).and_then(|n| n.strip_suffix(')'));
        let said = if let Some(of) = inner("OMEGA(") {
            match of.split_once(',') {
                Some((eta, class)) => format!("the omega of {eta} in class {class}"),
                None => format!("the omega of {of}"),
            }
        } else if let Some((a, b)) = inner("CORR(").and_then(|of| of.split_once(',')) {
            format!("the correlation of {a} and {b}")
        } else {
            continue;
        };
        out = out.replace(name.as_str(), &said);
    }
    out
}

/// An IMP trace's rows as the model's. The standard-error row keeps the model's θs' entries.
fn lift_trace(
    scores: &NormalScores, mut trace: ImpmapTrace, like: &ModelParameters,
) -> ImpmapTrace {
    let n = like.omega.matrix.nrows();
    let mut twin = scores.lower(like);
    for row in &mut trace.rows {
        // −1e9 − 1 is NONMEM's standard-error row.
        if row.iteration == -1_000_000_001 {
            row.theta = (0..like.theta.len()).map(|k| row.theta[scores.theta(k)]).collect();
            continue;
        }
        twin.theta.clone_from(&row.theta);
        twin.sigma.values.clone_from(&row.sigma);
        let p = scores.lift(&twin, like);
        row.theta = p.theta;
        let tri = |i| (0..=i).map(move |j| (i, j));
        row.omega_lower_tri = (0..n).flat_map(tri).map(|at| p.omega.matrix[at]).collect();
    }
    trace.theta_names.truncate(like.theta.len());
    trace
}

/// The conditional-distribution pass of a SAEM stage on the model's scale: every draw lifted,
/// at the twin's θ `theta`, and the moments taken again. The pass must have kept its draws.
pub(crate) fn lift_cond_dist(
    scores: &NormalScores, model: &CompiledModel, theta: &[f64], result: &mut OuterResult,
    keep_samples: bool,
) {
    let maps = crate::stats::eta_density::model_effect_maps(model, &result.params.theta);
    let mixest = result.mixture_posteriors.as_ref().map(|m| m.mixest.clone());
    let Some(cd) = result.cond_dist.as_mut() else { return };
    for (i, draws) in cd.samples.iter_mut().enumerate() {
        let class = mixest.as_ref().map_or(1, |m| m[i] + 1);
        for x in draws.iter_mut() {
            let (eta, _) = scores.lift_eta(theta, &DVector::from_column_slice(x), false, class);
            for (j, v) in x.iter_mut().enumerate() {
                *v = maps
                    .get(j)
                    .and_then(Option::as_ref)
                    .map_or(eta[j], |d| crate::stats::eta_density::effect_of_latent(d, eta[j]));
            }
        }
        let n = draws.len() as f64;
        for j in 0..cd.cond_mean[i].len() {
            let mean = draws.iter().map(|x| x[j]).sum::<f64>() / n;
            let ss = draws.iter().map(|x| (x[j] - mean).powi(2)).sum::<f64>();
            cd.cond_mean[i][j] = mean;
            cd.cond_sd[i][j] = (ss / (n - 1.0).max(1.0)).sqrt();
        }
    }
    cd.shrinkage =
        crate::estimation::saem_conddist::shrinkage(model, &result.params, &maps, &cd.cond_mean);
    if !keep_samples {
        cd.samples.iter_mut().for_each(Vec::clear);
    }
}

/// What a re-score of the stage's objective reads of its `result` on the twin, kept beside the
/// lifted one.
pub(crate) fn kept(result: &OuterResult) -> OuterResult {
    OuterResult {
        ofv: result.ofv,
        eta_hats: result.eta_hats.clone(),
        h_matrices: result.h_matrices.clone(),
        kappas: result.kappas.clone(),
        covariance_matrix: result.covariance_matrix.clone(),
        covariance_method: result.covariance_method,
        sir_fallback_proposal: result.sir_fallback_proposal.clone(),
        ..OuterResult::from_params(result.params.clone())
    }
}

/// `fit`'s modes as the twin's scores, at the twin's parameters `at`: what a step on a stored fit
/// starts its solves from.
pub(crate) fn lower_modes(
    scores: &NormalScores, fit: &crate::types::FitResult, at: &ModelParameters,
) -> crate::types::FitResult {
    let mut out = fit.clone();
    for s in &mut out.subjects {
        s.eta = scores.lower_eta(&at.theta, &s.eta, false, s.mixest.unwrap_or(1));
    }
    for k in out.ebe_kappas.iter_mut().flatten() {
        *k = scores.lower_eta(&at.theta, k, true, 1);
    }
    out
}

/// A covariance `c` of the model's packed estimates as the twin's: [`lift`]'s inverse, over the
/// coordinates the two share.
pub(crate) fn lower_covariance(
    scores: &NormalScores, c: &DMatrix<f64>, at: &ModelParameters, like: &ModelParameters,
) -> Option<DMatrix<f64>> {
    let jac = scores.packed_jacobian(at, like);
    let rows: Vec<usize> = (0..jac.nrows()).filter(|&r| jac.row(r).amax() > 0.0).collect();
    let cols: Vec<usize> = (0..jac.ncols()).filter(|&k| jac.column(k).amax() > 0.0).collect();
    let inverse = jac.select_rows(&rows).select_columns(&cols).try_inverse()?;
    let small = &inverse * c.select_rows(&rows).select_columns(&rows) * inverse.transpose();
    let mut out = DMatrix::zeros(jac.ncols(), jac.ncols());
    for (a, &i) in cols.iter().enumerate() {
        cols.iter().enumerate().for_each(|(b, &j)| out[(i, j)] = small[(a, b)]);
    }
    Some(out)
}

/// The gradient in the model's packed coordinates: `g_t = Jᵀg` over those `J` reaches.
fn lift_gradient(jac: &DMatrix<f64>, g_twin: &[f64]) -> Vec<f64> {
    let live: Vec<usize> = (0..jac.nrows()).filter(|&r| jac.row(r).amax() > 0.0).collect();
    let j = jac.select_rows(&live);
    let solved = (&j * j.transpose()).lu().solve(&(&j * DVector::from_column_slice(g_twin)));
    let mut g = vec![0.0; jac.nrows()];
    if let Some(s) = solved {
        live.iter().zip(s.iter()).for_each(|(&r, &v)| g[r] = v);
    }
    g
}

/// The model and result a stage's objective is a function of: the twin's where it ran on one.
pub(crate) fn scored<'a>(
    model: &'a CompiledModel, twin: Option<&'a (&'a NormalScores, OuterResult)>,
    result: &'a OuterResult,
) -> (&'a CompiledModel, &'a OuterResult) {
    twin.map_or((model, result), |(scores, r)| (&scores.model, r))
}

/// A SIR run on the twin at `at` as the model's: each draw lifted, and the intervals taken
/// again. The run must have kept its draws.
pub(crate) fn lift_sir(
    scores: &NormalScores, sir: SirResult, at: &ModelParameters, like: &ModelParameters, keep: bool,
) -> SirResult {
    use crate::estimation::parameterization::{coordinate_columns, pack_params, unpack_params};
    let lift = |x: &Vec<f64>| pack_params(&scores.lift(&unpack_params(x, at), like));
    let draws: Vec<Vec<f64>> = sir.resamples_packed.iter().flatten().map(lift).collect();
    let [ci_theta, ci_omega, ci_sigma, ci_kappa] =
        crate::estimation::sir::intervals(draws.iter().map(|x| &x[..]), like);
    let columns = coordinate_columns(like);
    let diagnostics = sir.diagnostics.map(|mut d| {
        d.columns.clone_from(&columns);
        d.draws_packed = d.draws_packed.iter().map(lift).collect();
        d
    });
    SirResult {
        ci_theta,
        ci_omega,
        ci_sigma,
        ci_kappa,
        resamples_packed: keep.then_some(draws),
        resamples_columns: keep.then_some(columns),
        diagnostics,
        ..sir
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stage's warning names the twin's own θs as what they are in the model.
    #[test]
    fn warnings_name_the_twins_thetas_in_the_models_terms() {
        let m = crate::parser::model_parser::parse_model_string(
            "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 1.0, 500.0)\n  \
             block_omega (ETA_CL, ETA_V) = [0.1, 0.03, 0.2] density copula(ETA_CL = uniform, \
             ETA_V = laplace)\n  sigma PROP ~ 0.02\n[individual_parameters]\n  \
             CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n[structural_model]\n  \
             pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(PROP)\n",
        )
        .expect("parses");
        let scores = m.normal_scores.as_ref().expect("wants a twin").as_ref().expect("has one");
        let said = in_model_names(
            scores,
            m.theta_names.len(),
            "OMEGA(ETA_CL) and CORR(ETA_V,ETA_CL) at a bound; TVCL too",
        );
        assert_eq!(
            said,
            "the omega of ETA_CL and the correlation of ETA_V and ETA_CL at a bound; TVCL too"
        );
    }
}
