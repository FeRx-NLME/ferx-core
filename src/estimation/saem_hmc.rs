//! `saem_kernel = hmc`: one Hamiltonian Monte Carlo transition per chain and iteration, in the
//! coordinates in which the subject's posterior is close to a unit normal.
//!
//! Each subject has one object, its conditional mode and the Gauss–Newton curvature `H` there
//! ([`Posterior`]), a function of the data and the parameters alone. The chain starts at a draw
//! from `N(mode, H⁻¹)` and is never put on the mode, which is no draw of the posterior; in the
//! burn-in a proposal from there is accepted or not ([`jump`]). It moves in `x`,
//! `z = mode + L·x`, `L·Lᵀ = H⁻¹`, over `z = [η, κ₁..κ_K]`. However unequally the data inform the
//! random effects, every direction of `x` then has about unit scale; under `Ω`'s factor instead, a
//! transition costs the ratio of the widest to the narrowest posterior-to-prior standard deviation
//! (Neal 2011, §4.2), 10⁴ for a FREM subject. Mode and curvature are the f-SAEM proposal's
//! (Karimi, Lavielle & Moulines 2020, eq. 17), used as a metric.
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
//! Away from the mode the posterior can be far narrower than there, in a curved tail say, and
//! there the step is unstable: a chain that gets in would stay for hundreds of iterations. So a
//! rejected trajectory is tried again from the same start with a fifth of the step and five times
//! the steps: delayed rejection (Modi, Barnett & Carpenter, arXiv 2110.00610, §3 and eq. 30–31).
//! Two things about it are our own choice:
//! - It runs only after an acceptance below 1/6. With the first try from its end it takes the
//!   gradients of six first tries, so it pays only where a new first try is accepted less than
//!   once in six; after an ordinary rejection it hardly ever succeeds.
//! - It is one macro step of Tran, Kleppe & Bou-Rabee (arXiv 2610.16506, Algorithm 1): its steps
//!   are halved, to a sixteenth at most, until the energy ranges over no more than ln 6 along the
//!   trajectory, the error at which a trajectory is accepted once in six. A fifth of the step is
//!   still too long where the curvature is 200 times the mode's.
//!
//! The parameters at an iteration fix `L` and `ε`, never the chain's state or its past, so each
//! transition leaves that iteration's posterior invariant.
//!
//! Measured against the alternatives in `docs/estimation/saem-hmc.qmd`.

use crate::estimation::inner_optimizer::{self as inner, Keep, Solve};
use crate::estimation::saem_imh::{gn_map_refine, GN_RECURVE_MAHA, IMH_GN_MAX_STEPS};
use crate::estimation::saem_levels as levels;
use crate::pk::event_driven::EventSchedule;
use crate::pk::EventPkParams;
use crate::stats::eta_density::{self, EtaDensity};
use crate::stats::likelihood::{
    individual_nll_into_with_schedule_cov, individual_nll_iov_with_scratch_and_schedule,
    obs_nll_subject_from_preds, SUBJECT_SENTINEL_NLL,
};
use crate::stats::stacked_layout::StackedLayout;
use crate::types::{CompiledModel, FitOptions, ModelParameters, OmegaMatrix, Subject};
use ferx_model::dist::StandardNormal;
use ferx_model::internal::CompiledModelInternal as _;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};
use rand::{Rng, RngExt};
use std::borrow::Cow;

/// `N(mode, L·Lᵀ)`, the Laplace approximation of one subject's conditional of the chain's `z`
/// ([`levels`]).
#[derive(Clone, Debug)]
pub(crate) struct Posterior {
    pub(crate) mode: Vec<f64>,
    /// The curvature `H` there, and the lower Cholesky factor `l` of `H⁻¹`.
    pub(crate) h: DMatrix<f64>,
    pub(crate) l: DMatrix<f64>,
    /// `false` where no mode was found ([`Self::around`]): `mode` is then where the chain stood
    /// at a renewal of the exploration, not a point of zero gradient, and `l` the curvature's
    /// there. Both are fixed through the averaging phase but for the joint step's shift.
    pub(crate) laplace: bool,
    /// The prior's precision at the parameters it was made with.
    pub(crate) prior: DMatrix<f64>,
    /// The other modes [`jump`] goes to: each one's place from `mode`, and the posterior there.
    pub(crate) others: Vec<(DVector<f64>, Posterior)>,
}

/// Two searches end at one mode within this many posterior standard deviations.
const ONE_MODE: f64 = 0.5;

impl Posterior {
    /// At `params`, the mode followed from an earlier one (`warm`) by Gauss–Newton steps on the
    /// curvature, by the full search where those do not settle. Without one it is the lowest that
    /// FOCEI's cold multi-start finds: a chain does not leave the basin it starts in. `None` where
    /// the engine has no curvature for the subject.
    pub(crate) fn at(
        model: &CompiledModel, subject: &Subject, params: &ModelParameters, warm: Option<&[f64]>,
        schedule: Option<&EventSchedule>, options: &FitOptions,
    ) -> Option<Self> {
        #[cfg(test)]
        if withheld("no posterior", &subject.id) {
            return None;
        }
        let curvature = |z: &[f64]| Self::curvature(model, subject, params, z);
        let target = Target::at(model, subject, params, schedule, false);
        let inside = |z: &[f64]| target.prior(z).0.is_finite();
        // Gauss–Newton's end is a mode where it settles inside the support: it can step over the
        // edge of a density and settle there.
        let follow = |from: &[f64]| {
            let gradient = |z: &[f64]| target.nll_gradient(z, None).map(|v| v.gradient);
            let prior = prior_precision(model, params, subject, from.len());
            gn_map_refine(&gradient, &curvature, from, &prior, IMH_GN_MAX_STEPS)
        };
        let settled = |end: &(Vec<f64>, DMatrix<f64>, bool)| end.2 && inside(&end.0);
        let (mode, h, _) = match warm.and_then(follow).filter(settled) {
            Some(found) => found,
            None => {
                let (iterations, tol) = (options.inner_maxiter, options.inner_tol);
                #[rustfmt::skip]
                let ebe = match warm {
                    // Further than Gauss–Newton follows: the parameters jumped.
                    Some(_) => inner::find_ebe_cached(
                        model, subject, params, iterations, tol,
                        warm.map(|z| levels::stacked(model, subject, z)).as_deref(), None, 0, schedule,
                        inner::InnerSolvePolicy { init_is_warm: true, ..Default::default() },
                    ),
                    None => inner::find_ebe_for_stage(
                        model, subject, params, iterations, tol, None, None,
                        options.inner_restarts, options,
                    ),
                };
                let kappas = ebe.kappas.iter().flat_map(|k| k.iter());
                let found: Vec<f64> = ebe.eta.iter().chain(kappas).copied().collect();
                let found = levels::compact(model, subject, found);
                if ebe.hard_reject || !inside(&found) {
                    return None;
                }
                // A search that stopped short of its own tolerance has not found the mode, unless
                // the support holds it back: Gauss–Newton then leaves the support from its end.
                let followed = if ebe.converged { None } else { Some(follow(&found)?) };
                match followed {
                    Some(end) if inside(&end.0) => Some(end).filter(settled)?,
                    _ => {
                        let h = curvature(&found)?;
                        (found, h, true)
                    }
                }
            }
        };
        let l = h.clone().cholesky()?.inverse().cholesky()?.l();
        let prior = prior_precision(model, params, subject, mode.len());
        Some(Self { mode, h, l, laplace: true, prior, others: Vec::new() })
    }

    /// A subject's modes, the lowest as itself and the rest in [`Self::others`]: this one, the
    /// others followed from their last places and, with `normals`, the end of a search from that
    /// draw of the prior (from its centre where they are zero). An end is a mode where the search
    /// settled there, and two are one by Pompe et al.'s rule (2020, 2.2.3): the mean of the two
    /// squared distances by either curvature, the denser end kept. A stand-in ([`Self::around`]) is
    /// no mode, and stays only where none is found: it sits where the chain was, and a proposal
    /// there would depend on that.
    pub(crate) fn modes(
        mut self, normals: Option<Vec<f64>>, model: &CompiledModel, subject: &Subject,
        params: &ModelParameters, schedule: Option<&EventSchedule>, options: &FitOptions,
    ) -> Self {
        let from = |z: &[f64]| Self::at(model, subject, params, Some(z), schedule, options);
        let followed: Vec<Self> = std::mem::take(&mut self.others)
            .into_iter()
            .filter_map(|(far, _)| {
                let z: Vec<f64> = self.mode.iter().zip(far.iter()).map(|(m, f)| m + f).collect();
                from(&z)
            })
            .collect();
        // `Lᵀ x = n` with `L Lᵀ` the prior's precision.
        let searched = normals.and_then(|n| {
            let l = self.prior.clone().cholesky()?.l();
            from(l.transpose().solve_upper_triangular(&DVector::from_vec(n))?.as_slice())
        });
        let target = Target::at(model, subject, params, schedule, false);
        let located = |p: &Self| {
            target.nll_gradient(&p.mode, None).is_some_and(|e| {
                (p.l.transpose() * DVector::from_vec(e.gradient)).norm() < GN_RECURVE_MAHA
            })
        };
        let one = |a: &Self, b: &Self| {
            let w = DVector::from_column_slice(&a.mode) - DVector::from_column_slice(&b.mode);
            0.5 * (w.dot(&(&a.h * &w)) + w.dot(&(&b.h * &w))) < ONE_MODE * ONE_MODE
        };
        let own = self.laplace.then(|| (target.nll(&self.mode), self.clone()));
        let mut found = Vec::from_iter(own);
        for p in followed.into_iter().chain(searched).filter(located) {
            let end = (target.nll(&p.mode), p);
            match found.iter_mut().find(|f| one(&f.1, &end.1)) {
                Some(f) if end.0 < f.0 => *f = end,
                Some(_) => {}
                None => found.push(end),
            }
        }
        if found.is_empty() {
            return self;
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut first = found.remove(0).1;
        let lowest = DVector::from_column_slice(&first.mode);
        first.others = found
            .into_iter()
            .map(|(_, p)| (DVector::from_column_slice(&p.mode) - &lowest, p))
            .collect();
        first
    }

    /// The scale of the curvature at the chain's state `z`, where [`Self::at`] finds no mode: the
    /// Gauss–Newton curvature is positive definite at any point. A transition is exact for a
    /// scale that does not depend on its state, so this one is for the exploration, and the
    /// averaging phase keeps the last.
    pub(crate) fn around(
        model: &CompiledModel, subject: &Subject, params: &ModelParameters, z: Vec<f64>,
    ) -> Option<Self> {
        let h = Self::curvature(model, subject, params, &z)?;
        let prior = prior_precision(model, params, subject, z.len());
        let l = h.clone().cholesky()?.inverse().cholesky()?.l();
        Some(Self { mode: z, h, l, laplace: false, prior, others: Vec::new() })
    }

    fn curvature(
        model: &CompiledModel, subject: &Subject, params: &ModelParameters, z: &[f64],
    ) -> Option<DMatrix<f64>> {
        if subject.observations.is_empty() && subject.obs_records.is_empty() {
            // Nothing observed: the posterior is the prior.
            return Some(prior_precision(model, params, subject, z.len()));
        }
        let stacked = levels::stacked(model, subject, z);
        crate::sens::ode_provider::adjoint::exact_htilde(model, subject, params, &stacked)
            .filter(|h| h.nrows() == z.len())
    }

    /// `ln |L|`: with the density at the mode, the Laplace value of the marginal.
    pub(crate) fn log_det(&self) -> f64 {
        self.l.diagonal().iter().map(|d| d.pln()).sum()
    }
}

/// Whether a chain can be at a point of this value: not where the density is zero, or the model
/// has none, which some routes score with a large number.
pub(crate) fn possible(nll: f64) -> bool {
    nll < SUBJECT_SENTINEL_NLL
}

/// Where a chain starts again that parameters have moved out of its support, with its value: a
/// draw about the mode as at first ([`from_mode`]), the mode sought anew where they have moved past
/// that too. Only a draw with no density either leaves the chain on the mode itself.
pub(crate) fn restart(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, at: &mut Option<Posterior>,
    schedule: Option<&EventSchedule>, options: &FitOptions, rng: &mut impl Rng,
) -> Option<(Vec<f64>, f64)> {
    let target = Target::at(model, subject, params, schedule, false);
    if !possible(target.nll(&at.as_ref()?.mode)) {
        *at = Posterior::at(model, subject, params, None, schedule, options);
    }
    let p = at.as_ref()?;
    let drawn = from_mode(p, Vec::new(), true, &target, rng).map(|c| (c.z, c.nll));
    drawn.or_else(|| Some((p.mode.clone(), target.nll(&p.mode))).filter(|v| possible(v.1)))
}

/// The precision of the prior of the chain's `z`, `n` long.
pub(crate) fn prior_precision(
    model: &CompiledModel, params: &ModelParameters, subject: &Subject, n: usize,
) -> DMatrix<f64> {
    levels::prior(model, params, subject, n).0
}

/// The likeliest class of a mixture's subject by the Laplace value of each class's marginal,
/// `log_p` the classes' prior log probabilities and `at` each one's posterior with the NLL at its
/// mode. `None` where no class has a posterior.
pub(crate) fn likeliest_class(log_p: &[f64], at: &[Option<(Posterior, f64)>]) -> Option<usize> {
    let evidence = |c: usize| at[c].as_ref().map(|(p, nll)| log_p[c] - nll + p.log_det());
    (0..at.len())
        .filter_map(|c| Some((evidence(c)?, c)))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|v| v.1)
}

/// When mode and curvature are taken again: once Ω and σ, which with the data set the curvature,
/// can have moved the whole way to their targets, at the share `gamma` of it per iteration that θ
/// and the plain draws have. In between the control variate's curvature follows Ω
/// ([`crate::estimation::saem_newton`]), which can move faster; the kernel's scale does not have
/// to, a transition is exact for any. Our own rule; f-SAEM renews at every iteration, for 1.5 to
/// 3.6 times the work of a fit and hardly better estimates.
#[derive(Default)]
pub(crate) struct Renewal {
    moved: f64,
}

impl Renewal {
    pub(crate) fn due(&mut self, k: usize, gamma: f64) -> bool {
        self.moved += gamma;
        let due = k == 1 || self.moved >= 1.0 - f64::EPSILON.sqrt();
        if due {
            self.moved = 0.0;
        }
        due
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
    /// The derivative in θ is wanted too.
    pub(crate) theta_score: bool,
}

impl<'a> Target<'a> {
    pub(crate) fn at(
        model: &'a CompiledModel, subject: &'a Subject, params: &'a ModelParameters,
        schedule: Option<&'a EventSchedule>, theta_score: bool,
    ) -> Self {
        Self {
            model,
            subject,
            theta: &params.theta,
            omega: &params.omega,
            omega_iov: params.omega_iov.as_ref().filter(|_| model.n_kappa > 0),
            sigma: &params.sigma.values,
            schedule,
            theta_score,
        }
    }

    pub(crate) fn nll(&self, z: &[f64]) -> f64 {
        let Self { model, subject, theta, omega, omega_iov, sigma, schedule, .. } = *self;
        let z = levels::stacked(model, self.subject, z);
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

    /// The value and the gradient at `z`: one solve and its derivatives. With the `kept` solve of
    /// the same predictions no new one: its rows are weighed again, or, at the σ it was last
    /// weighed with, only the prior is new. `None` where the engine has no gradient.
    pub(crate) fn nll_gradient(&self, z: &[f64], kept: Option<Solve>) -> Option<Eval> {
        #[cfg(test)]
        if withheld("no gradient", &self.subject.id) {
            return None;
        }
        // In a test build every fit checks every solve it uses again.
        #[cfg(test)]
        if let Some(kept) = &kept {
            assert!(self.holds(z, kept), "a kept solve is not the one at the chain's state");
        }
        let magnitude = self.model.has_custom_ruv_magnitude();
        let at_sigma = |s: &Solve| !magnitude && s.weighed.as_deref() == Some(self.sigma);
        let solve = match kept {
            Some(s) if at_sigma(&s) => s,
            // A reverse costs about half a solve at any number of effects; the forward's own
            // directions are cheaper while they and the value fit one vector of four.
            kept if self.theta_score || z.len() > 3 => self.pass(z, Keep::Tape, kept)?,
            kept => self.pass(z, Keep::Rows, kept)?,
        };
        let (prior, mut gradient) = self.prior(z);
        gradient.iter_mut().zip(&solve.d_z).for_each(|(g, d)| *g += d);
        let nll = solve.data? + prior;
        gradient.iter().all(|v| v.is_finite()).then_some(Eval { nll, gradient, solve })
    }

    /// Whether `kept` has the predictions of a new solve at `z`.
    pub(crate) fn holds(&self, z: &[f64], kept: &Solve) -> bool {
        let all = |s: &Solve| s.preds().into_iter().chain(s.events()).collect::<Vec<_>>();
        let near = |(a, b): (f64, f64)| (a - b).abs() <= f64::EPSILON.sqrt() * (a.abs() + b.abs());
        self.pass(z, Keep::Value, None)
            .is_some_and(|new| all(kept).into_iter().zip(all(&new)).all(near))
    }

    /// The value at `z`, its solve kept for [`Self::nll_gradient`]. Without one where the engine
    /// has no gradient.
    pub(crate) fn nll_kept(&self, z: &[f64]) -> (f64, Option<Solve>) {
        match self.pass(z, Keep::Value, None) {
            Some(s) => (s.data.unwrap_or(f64::NAN) + self.prior(z).0, Some(s)),
            None => (self.nll(z), None),
        }
    }

    fn pass(&self, z: &[f64], keep: Keep, solve: Option<Solve>) -> Option<Solve> {
        let Self { model, subject, theta, omega, omega_iov, sigma, schedule, .. } = *self;
        let mult = model.ruv_obs_mult(subject, theta);
        let mut rows = Vec::new();
        let mut work = [DVector::zeros(0), DVector::zeros(0)];
        let [a, b] = &mut work;
        let mut extras = inner::PassExtras { keep, solve, ..Default::default() };
        #[rustfmt::skip]
        match omega_iov {
            Some(iov) => {
                let layout = StackedLayout::sens_of_cached(model, subject)?;
                inner::analytic_eta_nll_value_gradient_iov_frozen(
                    model, subject, &layout, theta, &levels::stacked(model, subject, z), omega, iov, sigma, mult.as_deref(), None,
                    &mut rows, model.residual_cov_theta(theta), Some(&mut extras),
                )
            }
            None => inner::analytic_eta_nll_value_gradient_with_schedule(
                model, subject, theta, z, omega, sigma, model.residual_cov_theta(theta), schedule,
                mult.as_deref(), model.error_spec.obs_keys(subject).as_ref(), &mut rows,
                a, b, None, Some(&mut extras),
            ),
        }?;
        let mut solve = extras.solve?;
        if solve.data.is_none() {
            // Rows the pass does not score one by one.
            let (eta, cov) = (&z[..model.n_eta], model.residual_cov_theta(theta));
            let preds = solve.preds();
            solve.data =
                Some(obs_nll_subject_from_preds(model, subject, &preds, theta, sigma, cov, eta));
        }
        Some(solve)
    }

    /// `−log p(z)` and its gradient.
    pub(crate) fn prior(&self, z: &[f64]) -> (f64, Vec<f64>) {
        let n_eta = self.model.n_eta;
        let (mut value, mut gradient) = (0.0, vec![0.0; z.len()]);
        let mut block = |at: std::ops::Range<usize>,
                         inv: &DMatrix<f64>,
                         log_det: f64,
                         densities: &[EtaDensity]| {
            let (x, g) = (&z[at.clone()], &mut gradient[at]);
            for (r, g) in g.iter_mut().enumerate() {
                *g = x.iter().enumerate().map(|(c, x)| inv[(r, c)] * x).sum();
                value += 0.5 * *g * x[r];
            }
            value += 0.5 * log_det;
            if !densities.is_empty() {
                value += 0.5 * eta_density::correction(densities, x, inv, self.theta);
                eta_density::add_half_grad(densities, x, inv, self.theta, g);
            }
        };
        block(0..n_eta, &self.omega.inv, self.omega.log_det, &self.model.eta_densities);
        if let Some(iov) = self.omega_iov {
            for (ks, at) in levels::kappa_blocks(self.model, self.subject, z.len()) {
                let p = levels::block_prior(iov, &ks);
                let densities = levels::block_densities(self.model, &ks);
                block(at..at + ks.len(), &p.inv, p.log_det, &densities);
            }
        }
        (value, gradient)
    }
}

/// `−log p(y, z)` at a point, its gradient and the solve they come from.
pub(crate) struct Eval {
    pub(crate) nll: f64,
    pub(crate) gradient: Vec<f64>,
    pub(crate) solve: Solve,
}

/// Test hook: a subject called `<what> after <n> ..` is refused `what` after its first `n`
/// requests, one called `<what> until <n> ..` at those, for the fits that have to do without it
/// there. The rest of the name tells the tests apart.
#[cfg(test)]
pub(crate) fn withheld(what: &str, id: &str) -> bool {
    static REQUESTS: std::sync::Mutex<std::collections::BTreeMap<String, usize>> =
        std::sync::Mutex::new(std::collections::BTreeMap::new());
    let Some(rest) = id.strip_prefix(what) else { return false };
    let after = rest.starts_with(" after ");
    let Some(n) = rest.strip_prefix(" after ").or_else(|| rest.strip_prefix(" until ")) else {
        return false;
    };
    let n: usize = n.split(' ').next().and_then(|n| n.parse().ok()).expect("a number");
    let mut requests = REQUESTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let made = requests.entry(id.to_string()).or_default();
    *made += 1;
    (*made > n) == after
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

    /// `mala`'s: one step of `ℓ·d^(-1/6)`, at which the acceptance is 0.574 in many dimensions
    /// (Roberts & Rosenthal 1998). On a unit normal the acceptance is there `2Φ(−ℓ³/8)`.
    pub(crate) fn langevin(d: usize) -> Self {
        Self { step: 1.65 * (d as f64).ppowf(-1.0 / 6.0), steps: 1 }
    }
}

/// A chain's state: the point, its `−log p(y, z)`, and the gradient there with its solve; without
/// these a transition takes all afresh.
pub(crate) struct Chain {
    pub(crate) z: Vec<f64>,
    pub(crate) nll: f64,
    pub(crate) at: Option<(Vec<f64>, Solve)>,
}

/// By how much a second try divides the step. From Modi et al.'s grid of 2, 5 and 10: with 2 a
/// chain could still stay for hundreds of iterations where the curvature is 30 times the mode's.
const RETRY: usize = 5;

/// A point of phase space.
struct Point {
    z: DVector<f64>,
    p: DVector<f64>,
    at: Eval,
}

impl Point {
    fn energy(&self) -> f64 {
        self.at.nll + 0.5 * self.p.norm_squared()
    }

    /// The end of `steps` leapfrog steps, the momentum first multiplied by `flip`. `None` where a
    /// gradient fails on the way, or once the energy has ranged over more than `within` among the
    /// points so far, the start included.
    fn leapfrog(
        &self, flip: f64, l: &DMatrix<f64>, target: &Target<'_>, step: f64, steps: usize,
        within: f64,
    ) -> Option<Point> {
        let pull = |g: &[f64]| l.tr_mul(&DVector::from_column_slice(g)) * (0.5 * step);
        let (mut z, mut p) = (self.z.clone(), &self.p * flip);
        let (mut low, mut high) = (self.energy(), self.energy());
        let mut end = None;
        for _ in 0..steps {
            p -= pull(end.as_ref().map_or(&self.at.gradient, |e: &Eval| &e.gradient));
            z += l * &p * step;
            let at = target.nll_gradient(z.as_slice(), None)?;
            p -= pull(&at.gradient);
            let energy = at.nll + 0.5 * p.norm_squared();
            // Written so that a NaN is out of range.
            if !(energy - low <= within && high - energy <= within) {
                return None;
            }
            (low, high) = (low.min(energy), high.max(energy));
            end = Some(at);
        }
        Some(Point { z, p, at: end? })
    }

    /// The second try's trajectory, a macro step of Tran, Kleppe & Bou-Rabee (arXiv 2610.16506,
    /// Algorithm 1): the first of `steps` leapfrog steps of `step`, each halved 0 to [`HALVINGS`]
    /// times, on which the energy stays within [`tolerance`]. `None`, so no move, where none does,
    /// and where fewer halvings would do from the end with the momentum reversed: the trajectory
    /// back would then be another one. What is left is its own inverse and preserves volume.
    fn refined(
        &self, l: &DMatrix<f64>, target: &Target<'_>, step: f64, steps: usize,
    ) -> Option<Point> {
        let halved = |from: &Point, flip: f64, halvings: u32| {
            let fine = 1_usize << halvings;
            from.leapfrog(flip, l, target, step / fine as f64, steps * fine, tolerance())
        };
        let (halvings, end) = (0..=HALVINGS).find_map(|h| Some((h, halved(self, 1.0, h)?)))?;
        (0..halvings).all(|h| halved(&end, -1.0, h).is_none()).then_some(end)
    }
}

/// How often a step of the second try can be halved: to a sixteenth. Our choice: that step is
/// stable up to 30,000 times the mode's curvature, and 340 times is the most we have seen.
const HALVINGS: u32 = 4;

/// The range of the energy a second try refines its steps to: that of a trajectory accepted once
/// in `RETRY + 1`, the acceptance below which it runs ([`tried_again`]).
fn tolerance() -> f64 {
    ((RETRY + 1) as f64).pln()
}

/// The Metropolis probability of moving from energy `from` to `to`; an undefined end is refused.
fn metropolis(from: f64, to: Option<&Point>) -> f64 {
    let gain = to.map_or(f64::NEG_INFINITY, |t| from - t.energy());
    if gain.is_nan() {
        0.0
    } else {
        gain.min(0.0).pexp()
    }
}

/// Whether a rejected trajectory of acceptance `accept` is tried again. A second try takes the
/// gradients of `RETRY + 1` first ones, the look back included, so it pays only where a new first
/// try is accepted less than once in as many. (After an ordinary rejection it hardly ever succeeds.)
fn tried_again(accept: f64) -> bool {
    accept < 1.0 / (RETRY + 1) as f64
}

/// The probability of accepting a second try from energy `from` to `to`, `accept` the acceptance
/// of the first try and `back` that of the first try from the other end: each end is left with
/// `1 − α` for the rejection, and nothing where it is not tried again (delayed rejection with a
/// second stage that depends on the start alone: Tierney & Mira 1999, Green & Mira 2001).
fn second_try(from: f64, to: f64, accept: f64, back: f64) -> f64 {
    if tried_again(back) {
        (from - to).pexp() * (1.0 - back) / (1.0 - accept)
    } else {
        0.0
    }
}

/// One transition; whether it moved. A trajectory whose acceptance is very low, so where the step
/// is far too long, is tried again with steps as small as the energy asks for. `None`, with the
/// chain as it was and nothing drawn, where the engine has no gradient at its state: another
/// kernel has to serve it there.
pub(crate) fn transition(
    chain: &mut Chain, l: &DMatrix<f64>, target: &Target<'_>, rng: &mut impl Rng,
) -> Option<bool> {
    let along = Trajectory::unit_normal(chain.z.len());
    trajectory(chain, l, target, along, rng)
}

/// [`transition`] along a trajectory of one's own.
pub(crate) fn trajectory(
    chain: &mut Chain, l: &DMatrix<f64>, target: &Target<'_>, along: Trajectory, rng: &mut impl Rng,
) -> Option<bool> {
    #[cfg(test)]
    if ["no move", "no transition"].iter().any(|what| withheld(what, &target.subject.id)) {
        return Some(false);
    }
    let d = chain.z.len();
    let at = match chain.at.take() {
        Some((gradient, solve)) => Eval { nll: chain.nll, gradient, solve },
        None => {
            let at = target.nll_gradient(&chain.z, None)?;
            chain.nll = at.nll;
            at
        }
    };
    let Trajectory { step, steps } = along;
    let step = step * rng.random_range(0.8..1.2);
    let start = Point {
        z: DVector::from_column_slice(&chain.z),
        p: DVector::from_fn(d, |_, _| rng.sample::<f64, _>(StandardNormal)),
        at,
    };
    let first = start.leapfrog(1.0, l, target, step, steps, f64::INFINITY);
    let accept = metropolis(start.energy(), first.as_ref());
    let mut end = first.filter(|_| rng.random::<f64>() < accept);
    if end.is_none() && tried_again(accept) {
        let u = rng.random::<f64>();
        end = start.refined(l, target, step / RETRY as f64, RETRY * steps).filter(|second| {
            let (from, to) = (start.energy(), second.energy());
            // A NaN is no `<`, so it rejects.
            let passes = |back: f64| u < second_try(from, to, accept, back);
            // What the first try from there, with the momentum reversed, would have done; not
            // needed where the test fails whatever that is.
            passes(0.0) && {
                let back = second.leapfrog(-1.0, l, target, step, steps, f64::INFINITY);
                passes(metropolis(to, back.as_ref()))
            }
        });
    }
    let moved = end.is_some();
    let Point { z, at, .. } = end.unwrap_or(start);
    *chain = Chain { z: z.as_slice().to_vec(), nll: at.nll, at: Some((at.gradient, at.solve)) };
    Some(moved)
}

/// One proposal from the population, accepted by the ratio of the likelihoods alone; whether the
/// chain moved. An accepted one leaves the chain without its gradient.
///
/// A trajectory follows the gradient, so it does not leave the basin it starts in where a
/// posterior has two. A draw from the prior can be anywhere, and the prior cancels from its
/// Metropolis ratio (the first kernel of Kuhn & Lavielle 2004, saemix's first and NONMEM's mode
/// 1). Where the data leave a random effect wide open, and only there has it far modes of real
/// mass, such draws are accepted often.
///
/// With occasion effects one block of `z` is drawn, the η or one occasion's κ, each as likely, with
/// the others held: all at once hardly ever fit the data of every occasion.
pub(crate) fn from_population(chain: &mut Chain, target: &Target<'_>, rng: &mut impl Rng) -> bool {
    let Target { model, subject, omega, omega_iov, theta, .. } = *target;
    let mut blocks: Vec<(Vec<usize>, usize)> = Vec::new();
    if model.n_eta > 0 {
        blocks.push(((0..model.n_eta).collect(), 0));
    }
    if omega_iov.is_some() {
        blocks.extend(levels::kappa_blocks(model, subject, chain.z.len()));
    }
    let n = blocks.len();
    let Some((effects, at)) = (match n {
        0 | 1 => blocks.pop(),
        _ => Some(blocks.swap_remove(rng.random_range(0..n))),
    }) else {
        return false;
    };
    let of_kappas = omega_iov.filter(|_| at >= model.n_eta);
    let all = &of_kappas.unwrap_or(omega).chol;
    let l = match effects.len() == all.nrows() {
        true => Cow::Borrowed(all),
        false => Cow::Owned(all.select_rows(&effects).select_columns(&effects)),
    };
    let normal = DVector::from_fn(effects.len(), |_, _| rng.sample::<f64, _>(StandardNormal));
    let mut block = (&*l * normal).as_slice().to_vec();
    let densities = match of_kappas {
        None => Cow::Borrowed(&model.eta_densities[..]),
        Some(_) => levels::block_densities(model, &effects),
    };
    if !densities.is_empty() {
        eta_density::redraw_latents(&densities, &(&*l * l.transpose()), theta, &mut block, rng);
    }
    let mut z = chain.z.clone();
    z[at..at + block.len()].copy_from_slice(&block);
    let nll = target.nll(&z);
    let data = |nll: f64, z: &[f64]| nll - target.prior(z).0;
    // A NaN is no `<`, so it rejects.
    let moved = rng.random::<f64>().pln() < data(chain.nll, &chain.z) - data(nll, &z);
    if moved {
        *chain = Chain { z, nll, at: None };
    }
    moved
}

/// One draw at one of a subject's modes, each as likely, from a t with 5 degrees of freedom and
/// the mode's own scale, accepted by its Metropolis ratio; whether the chain moved. With one mode
/// this is f-SAEM's independence proposal (Karimi, Lavielle & Moulines 2020), with a t's tails.
///
/// A proposal that does not depend on the state leaves the posterior as it is whatever it is made
/// of (an independence sampler), so the choices here bear on how often it is accepted and on the
/// cost, not on what is sampled. The precedent is the independent proposal jumps of Pompe, Holmes
/// & Łatuszyński (2020, Ann. Statist. 48, eq. 2.4); the ratio over the whole mixture, one sampler
/// per subject inside SAEM and the search at doubled iterations are ferx's.
pub(crate) fn jump(
    chain: &mut Chain, at: &Posterior, target: &Target<'_>, rng: &mut impl Rng,
) -> bool {
    const DF: u8 = 5;
    #[cfg(test)]
    if withheld("no move", &target.subject.id) {
        return false;
    }
    let first = DVector::from_column_slice(&at.mode);
    let mut parts = vec![(first.clone(), at)];
    parts.extend(at.others.iter().map(|(far, p)| (&first + far, p)));
    let d = at.mode.len();
    let (mode, p) = &parts[rng.random_range(0..parts.len())];
    let x = DVector::from_fn(d, |_, _| rng.sample::<f64, _>(StandardNormal));
    let chi: f64 = (0..DF).map(|_| rng.sample::<f64, _>(StandardNormal).powi(2)).sum();
    let z = (mode + &p.l * x * (f64::from(DF) / chi).sqrt()).as_slice().to_vec();
    let nll = target.nll(&z);
    // The proposal's log density, up to what the two ends share.
    let log_q = |z: &[f64]| {
        let of = |(mode, p): &(DVector<f64>, &Posterior)| {
            let w = DVector::from_column_slice(z) - mode;
            let m = w.dot(&(&p.h * &w)) / f64::from(DF);
            -0.5 * (f64::from(DF) + d as f64) * m.pln_1p()
                - p.l.diagonal().iter().map(|v| v.pln()).sum::<f64>()
        };
        let each: Vec<f64> = parts.iter().map(of).collect();
        let top = each.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        top + each.iter().map(|v| (v - top).pexp()).sum::<f64>().pln()
    };
    // A NaN is no `<`, so it rejects.
    let gain = (chain.nll + log_q(&chain.z)) - (nll + log_q(&z));
    let moved = rng.random::<f64>().pln() < gain;
    if moved {
        *chain = Chain { z, nll, at: None };
    }
    moved
}

/// A chain's place from its mode while Ω is held, `None` where it stays at `z`.
///
/// The `first` is a draw from `N(mode, H⁻¹)`: a Markov chain may start anywhere, and the mode itself
/// is no draw of the posterior. Later ones are Metropolis steps that keep the posterior: f-SAEM's
/// independence proposal, [`jump`]'s t at the mode, mixed with one of the prior's scale at its
/// centre, each part as likely as each of the subject's modes. That part makes the mixture defensive (Hesterberg 1995): it reaches a chain
/// wherever it is, in another hill say, where the mode's own t would refuse every proposal
/// (Mengersen & Tweedie 1996).
pub(crate) fn from_mode(
    at: &Posterior, z: Vec<f64>, first: bool, target: &Target<'_>, rng: &mut impl Rng,
) -> Option<Chain> {
    // Without a mode the scale sits at the chain's state: nothing independent of it to draw from.
    if !at.laplace {
        return None;
    }
    let mode = DVector::from_column_slice(&at.mode);
    if first {
        let x = DVector::from_fn(mode.len(), |_, _| rng.sample::<f64, _>(StandardNormal));
        let z = (mode + &at.l * x).as_slice().to_vec();
        let nll = target.nll(&z);
        return possible(nll).then_some(Chain { z, nll, at: None });
    }
    let mut chain = Chain { nll: target.nll(&z), z, at: None };
    independence(&mut chain, at, target, rng).then_some(chain)
}

/// One proposal of [`from_mode`]'s mixture, which is also the kernel `imh`; whether the chain
/// moved. Only for a posterior with a mode ([`Posterior::laplace`]).
pub(crate) fn independence(
    chain: &mut Chain, at: &Posterior, target: &Target<'_>, rng: &mut impl Rng,
) -> bool {
    // The prior's part, its mode at the origin.
    let h = at.prior.clone();
    let Some(l) = h.clone().try_inverse().and_then(|v| v.cholesky()) else { return false };
    let mode = DVector::from_column_slice(&at.mode);
    let mut mixed = at.clone();
    mixed.others.push((-mode, Posterior { h, l: l.l(), others: Vec::new(), ..at.clone() }));
    jump(chain, &mixed, target, rng)
}

#[cfg(test)]
#[path = "saem_hmc_tests.rs"]
pub(crate) mod tests;
