//! A FOCEI or Laplace stage on a model's twin in normal scores
//! ([`ferx_model::stats::normal_scores`]), and its result as the model's own.
//!
//! Both methods read the prior's curvature at the mode, which a density with an edge or a kink
//! does not have; the twin's prior is normal. Outside such a stage everything keeps the model's
//! latent scale: a chain hands the next stage a lifted result, and only what re-scores the
//! stage's own objective ([`scored`]) goes back to the twin.
use crate::estimation::outer_optimizer::OuterResult;
use crate::estimation::sir::SirResult;
use crate::types::{CompiledModel, EstimationMethod, FitOptions, ModelParameters, ViFinalOfv};
use ferx_model::stats::normal_scores::NormalScores;
use nalgebra::{DMatrix, DVector};

/// The twin a stage of `method` runs on, `None` for one that scores the model as it is.
pub(crate) fn of_stage<'m>(
    model: &'m CompiledModel, params: &ModelParameters, method: EstimationMethod,
    options: &FitOptions,
) -> Option<&'m NormalScores> {
    let kink = || crate::stats::eta_density::kink_kind(model, params).is_some();
    let needed = match method {
        EstimationMethod::FoceI => kink(),
        // A quadrature evaluation integrates the prior as it is.
        EstimationMethod::Laplace => !(options.agq_eval_only && options.n_agq > 1) && kink(),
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

/// The twin's `result` as the model's; `like` holds what no fit moves.
pub(crate) fn lift(
    scores: &NormalScores, mut result: OuterResult, like: &ModelParameters,
) -> OuterResult {
    let vi = result.vi.take();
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
    OuterResult {
        eta_hats,
        h_matrices,
        kappas,
        vi,
        covariance_matrix: cov(&result.covariance_matrix),
        sir_fallback_proposal: cov(&result.sir_fallback_proposal),
        final_gradient: result.final_gradient.as_ref().map(|g| lift_gradient(&jac, g)),
        packed_estimate: None,
        params,
        ..result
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
