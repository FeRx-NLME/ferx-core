//! One subject's data term with its gradient in everything it depends on, from one solve.
//!
//! `−log p(y | θ, z, σ)` reaches the random effects `z` (η, then every occasion's κ) and θ through
//! the predictions alone where θ does not move a residual magnitude. So one forward solve and one
//! reverse with the weights `∂(−log p)/∂f_j` give both, whatever their number, and σ needs only the
//! rows. The estimators that want all three at one point ask here first and take the data term's
//! separate scores ([`super::fixed_eta_gradient`]) and η-gradient where it declines.

use crate::estimation::fixed_eta_gradient::sigma_scores;
use crate::estimation::inner_optimizer::{
    analytic_eta_nll_value_gradient_iov_frozen, analytic_eta_nll_value_gradient_with_schedule,
    Keep, PassExtras,
};
use crate::stats::likelihood::iov_refuses_frem;
use crate::stats::stacked_layout::StackedLayout;
use crate::types::{BloqMethod, CompiledModel, ModelParameters, Subject};
use ferx_model::internal::CompiledModelInternal as _;
use nalgebra::DVector;

/// `−log p(y | θ, z, σ)` without its `½ n ln 2π`, and its gradient.
pub(crate) struct DataGradient {
    pub(crate) nll: f64,
    /// In `z`, without the prior's part.
    pub(crate) d_z: Vec<f64>,
    /// In θ itself, not in its packed form.
    pub(crate) d_theta: Vec<f64>,
    pub(crate) d_log_sigma: Vec<f64>,
}

/// The data term at `z` and its gradient. `None` where one reverse does not give all of it:
/// censored rows under M3, correlated residuals, an SDE model, a residual magnitude that reads θ,
/// a record without an exact gradient, nested levels, FREM rows beside occasions, anything the recorders do not serve, and a
/// value or gradient that is not finite.
pub(crate) fn data_gradient(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, z: &[f64],
) -> Option<DataGradient> {
    if matches!(model.bloq_in_force(), BloqMethod::M3)
        || model.residual_is_dense()
        || model.is_sde()
        || model.has_theta_dependent_ruv_magnitude()
    {
        return None;
    }
    let (theta, sigma) = (&params.theta, &params.sigma.values);
    let mult = model.ruv_obs_mult(subject, theta);
    let cov = model.residual_cov_theta(theta);
    let mut extras = PassExtras { keep: Keep::Tape, ..Default::default() };
    let mut rows = Vec::new();
    if model.n_kappa > 0 {
        let layout = StackedLayout::sens_of_cached(model, subject)?;
        // Nested levels share occasion effects: their axes are not `z`'s. The pass over occasions
        // scores a FREM row as a measured one.
        if layout.nested().is_some()
            || layout.n_axes() != z.len()
            || iov_refuses_frem(model, subject)
        {
            return None;
        }
        #[rustfmt::skip]
        analytic_eta_nll_value_gradient_iov_frozen(
            model, subject, &layout, theta, z, &params.omega, params.omega_iov.as_ref()?, sigma,
            mult.as_deref(), None, &mut rows, cov, Some(&mut extras),
        )?;
    } else {
        let (mut a, mut b) = (DVector::zeros(0), DVector::zeros(0));
        #[rustfmt::skip]
        analytic_eta_nll_value_gradient_with_schedule(
            model, subject, theta, z, &params.omega, sigma, cov, None, mult.as_deref(),
            model.error_spec.obs_keys(subject).as_ref(), &mut rows, &mut a, &mut b, None,
            Some(&mut extras),
        )?;
    }
    let mut solve = extras.solve?;
    let d_log_sigma = sigma_scores(model, subject, theta, z, &solve.preds(), sigma);
    let (d_z, d_theta) = (std::mem::take(&mut solve.d_z), std::mem::take(&mut solve.d_theta));
    let out = DataGradient { nll: solve.data?, d_z, d_theta, d_log_sigma };
    let gradient = out.d_z.iter().chain(&out.d_theta).chain(&out.d_log_sigma);
    (out.nll.is_finite()
        && out.d_theta.len() == theta.len()
        && gradient.clone().all(|v| v.is_finite()))
    .then_some(out)
}

impl DataGradient {
    /// The gradient in the packed `[θ | ln σ]`, zero where `lower == upper`: the layout of
    /// [`super::fixed_eta_gradient::obs_nll_subject_grad`].
    pub(crate) fn packed(
        &self, theta: &[f64], packs_log: &[bool], lower: &[f64], upper: &[f64],
    ) -> Vec<f64> {
        let d_theta = self.d_theta.iter().zip(theta).zip(packs_log);
        let d_theta = d_theta.map(|((d, t), &log)| if log { d * t } else { *d });
        let mut g: Vec<f64> = d_theta.chain(self.d_log_sigma.iter().copied()).collect();
        for (g, (l, u)) in g.iter_mut().zip(lower.iter().zip(upper)) {
            if l == u {
                *g = 0.0;
            }
        }
        g
    }
}

#[cfg(test)]
#[path = "data_gradient_tests.rs"]
mod tests;
