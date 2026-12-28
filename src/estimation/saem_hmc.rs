//! `saem_kernel = hmc`: one Hamiltonian Monte Carlo transition per chain and iteration, in the
//! coordinates in which the subject's posterior is close to a unit normal.
//!
//! Each subject has one object, its conditional mode and the Gauss–Newton curvature `H` there
//! ([`Posterior`]), a function of the data and the parameters alone. The chain starts at the mode
//! (again at each renewal while Ω is held) and moves in `x`, `z = mode + L·x`, `L·Lᵀ = H⁻¹`, over `z = [η, κ₁..κ_K]`. However unequally
//! the data inform the random effects, every direction of `x` then has about unit scale; under
//! `Ω`'s factor instead, a transition costs the ratio of the widest to the narrowest
//! posterior-to-prior standard deviation (Neal 2011, §4.2), 10⁴ for a FREM subject. Mode and
//! curvature are the f-SAEM proposal's (Karimi, Lavielle & Moulines 2020, eq. 17), used as a
//! metric.
//!
//! On a unit normal the leapfrog step `ε` turns `(x, p)` by the angle `a`, `cos a = 1 − ε²/2`, and
//! conserves `|p|² + (1 − ε²/4)|x|²`, so nothing is adapted ([`Trajectory`]):
//! - `n` steps of `ε = 2·sin(π/4n)` make a quarter turn, after which `x` no longer depends on
//!   where it was.
//! - The energy error is `ε²/8·(|x'|² − |x|²)`, normal with variance `d·ε⁴/16` in many dimensions
//!   `d`, so the acceptance is about `2Φ(−√d·ε²/8)`. The most movement per gradient is at 0.651
//!   (Beskos et al., arXiv 1001.4460, Theorem 4.1), which `n ≥ 0.826·d^¼` steps reach.
//! - Our own choice: `n ≥ 2`, so that a posterior up to 2.2 times narrower than its curvature says
//!   stays within the leapfrog's stability limit (`ε < 2` standard deviations, Neal §4.2).
//! - Each transition draws its step from `ε·(1 ± 0.2)`, against near-periodic directions (Neal
//!   §3.2, and the interval of his §3.3).
//!
//! The parameters at an iteration fix `L` and `ε`, never the chain's state or its past, so each
//! transition leaves that iteration's posterior invariant.
//!
//! Measured against the alternatives in `docs/estimation/saem.qmd`, "Where each part comes from".

use crate::estimation::inner_optimizer as inner;
use crate::pk::event_driven::EventSchedule;
use crate::pk::EventPkParams;
use crate::stats::likelihood::{
    individual_nll_into_with_schedule_cov, individual_nll_iov_with_scratch_and_schedule,
};
use crate::stats::stacked_layout::StackedLayout;
use crate::types::{CompiledModel, FitOptions, ModelParameters, OmegaMatrix, Subject};
use ferx_model::dist::StandardNormal;
use ferx_model::internal::CompiledModelInternal as _;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};
use rand::{Rng, RngExt};

/// `N(mode, L·Lᵀ)`, the Laplace approximation of one subject's conditional of `z = [η, κ₁..κ_K]`.
#[derive(Clone, Debug)]
pub(crate) struct Posterior {
    pub(crate) mode: Vec<f64>,
    /// Lower Cholesky factor of `H⁻¹`.
    pub(crate) l: DMatrix<f64>,
}

impl Posterior {
    /// At `params`, the mode followed from an earlier one (`warm`). Without one it is the lowest
    /// that FOCEI's cold multi-start finds: a chain does not leave the basin it starts in. `None`
    /// where the engine has no curvature for the subject.
    pub(crate) fn at(
        model: &CompiledModel, subject: &Subject, params: &ModelParameters, warm: Option<&[f64]>,
        schedule: Option<&EventSchedule>, options: &FitOptions,
    ) -> Option<Self> {
        let (iterations, tol) = (options.inner_maxiter, options.inner_tol);
        #[rustfmt::skip]
        let ebe = match warm {
            Some(_) => inner::find_ebe_cached(
                model, subject, params, iterations, tol, warm, None, 0, schedule,
                inner::InnerSolvePolicy { init_is_warm: true, ..Default::default() },
            ),
            None => inner::find_ebe_for_stage(
                model, subject, params, iterations, tol, None, None, options.inner_restarts, options,
            ),
        };
        let mode: Vec<f64> =
            ebe.eta.iter().chain(ebe.kappas.iter().flat_map(|k| k.iter())).copied().collect();
        if ebe.hard_reject || !mode.iter().all(|v| v.is_finite()) {
            return None;
        }
        let h = crate::sens::ode_provider::adjoint::exact_htilde(model, subject, params, &mode)
            .filter(|h| h.nrows() == mode.len())?;
        let l = h.cholesky()?.inverse().cholesky()?.l();
        Some(Self { mode, l })
    }

    /// `ln |L|`: with the density at the mode, the Laplace value of the marginal.
    pub(crate) fn log_det(&self) -> f64 {
        self.l.diagonal().iter().map(|d| d.pln()).sum()
    }
}

/// One subject's `−log p(y, z)` and its gradient at fixed parameters.
pub(crate) struct Target<'a> {
    pub(crate) model: &'a CompiledModel,
    pub(crate) subject: &'a Subject,
    pub(crate) theta: &'a [f64],
    pub(crate) omega: &'a OmegaMatrix,
    pub(crate) omega_iov: Option<&'a OmegaMatrix>,
    pub(crate) sigma: &'a [f64],
    pub(crate) schedule: Option<&'a EventSchedule>,
}

impl Target<'_> {
    pub(crate) fn nll(&self, z: &[f64]) -> f64 {
        let Self { model, subject, theta, omega, omega_iov, sigma, schedule } = *self;
        let (eta, kappas) = z.split_at(model.n_eta);
        let mut pk = EventPkParams::default();
        match omega_iov {
            Some(iov) => {
                let kappas: Vec<&[f64]> = kappas.chunks(model.n_kappa).collect();
                #[rustfmt::skip]
                let nll = individual_nll_iov_with_scratch_and_schedule(
                    model, subject, theta, eta, &kappas, omega, Some(iov), sigma, &mut pk, schedule,
                );
                nll
            }
            None => {
                let cov = model.residual_cov_theta(theta);
                #[rustfmt::skip]
                let nll = individual_nll_into_with_schedule_cov(
                    model, subject, theta, eta, omega, sigma, cov, &mut pk, schedule,
                );
                nll
            }
        }
    }

    /// The value and the gradient, from one pass where the engine scores the subject in it.
    /// `None` where it has no gradient.
    pub(crate) fn nll_gradient(&self, z: &[f64]) -> Option<(f64, Vec<f64>)> {
        let Self { model, subject, theta, omega, omega_iov, sigma, schedule } = *self;
        let mult = model.ruv_obs_mult(subject, theta);
        let mut rows = Vec::new();
        let mut fused = inner::PassExtras::default();
        #[rustfmt::skip]
        let g = match omega_iov {
            Some(iov) => {
                let layout = StackedLayout::sens_of_cached(model, subject)?;
                inner::analytic_eta_nll_value_gradient_iov_frozen(
                    model, subject, &layout, theta, z, omega, iov, sigma, mult.as_deref(), None,
                    &mut rows, model.residual_cov_theta(theta), Some(&mut fused),
                )
            }
            None => inner::analytic_eta_nll_value_gradient_with_schedule(
                model, subject, theta, z, omega, sigma, model.residual_cov_theta(theta), schedule,
                mult.as_deref(), model.error_spec.obs_keys(subject).as_ref(), &mut rows,
                &mut DVector::zeros(z.len()), &mut DVector::zeros(z.len()), None, Some(&mut fused),
            ),
        }?;
        // Nested levels compact the axes: then they are not `z`'s.
        if g.len() != z.len() || !g.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some((fused.value.unwrap_or_else(|| self.nll(z)), g))
    }
}

/// The mean step and the number of steps of a quarter turn on a unit normal of `d` dimensions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Trajectory {
    pub(crate) step: f64,
    pub(crate) steps: usize,
}

impl Trajectory {
    pub(crate) fn unit_normal(d: usize) -> Self {
        // 2Φ(−√d·ε²/8) = 0.651 at √d·ε² = 3.62, and ε ≈ π/2n.
        let steps = ((0.826 * (d as f64).sqrt().sqrt()).ceil() as usize).max(2);
        Self { step: 2.0 * (std::f64::consts::PI / (4 * steps) as f64).psin(), steps }
    }
}

/// A chain's state: the point, its `−log p(y, z)` and the gradient there; without the gradient a
/// transition takes both afresh.
pub(crate) struct Chain {
    pub(crate) z: Vec<f64>,
    pub(crate) nll: f64,
    pub(crate) gradient: Option<Vec<f64>>,
}

/// One transition; whether it moved. A gradient that fails on the way rejects.
pub(crate) fn transition(
    chain: &mut Chain, l: &DMatrix<f64>, target: &Target<'_>, rng: &mut impl Rng,
) -> bool {
    let d = chain.z.len();
    let g = match chain.gradient.take() {
        Some(g) => g,
        None => {
            let Some((nll, g)) = target.nll_gradient(&chain.z) else { return false };
            chain.nll = nll;
            g
        }
    };
    let Trajectory { step, steps } = Trajectory::unit_normal(d);
    let step = step * rng.random_range(0.8..1.2);
    let mut p = DVector::from_fn(d, |_, _| rng.sample::<f64, _>(StandardNormal));
    let start = chain.nll + 0.5 * p.norm_squared();
    let mut z = DVector::from_column_slice(&chain.z);
    let mut end = (chain.nll, g.clone());
    let pull = |g: &[f64]| l.tr_mul(&DVector::from_column_slice(g)) * (0.5 * step);
    for _ in 0..steps {
        p -= pull(&end.1);
        z += l * &p * step;
        let Some(at) = target.nll_gradient(z.as_slice()) else {
            chain.gradient = Some(g);
            return false;
        };
        end = at;
        p -= pull(&end.1);
    }
    let gain = start - end.0 - 0.5 * p.norm_squared();
    // A NaN energy is no `>`, so it rejects.
    let moved = gain > rng.random::<f64>().pln();
    if moved {
        (chain.z, chain.nll, chain.gradient) = (z.as_slice().to_vec(), end.0, Some(end.1));
    } else {
        chain.gradient = Some(g);
    }
    moved
}

#[cfg(test)]
#[path = "saem_hmc_tests.rs"]
mod tests;
