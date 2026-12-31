//! The mode-response step for the θ that no random effect carries.
//!
//! With η held fixed, a θ without its own η moves at the EM rate `1 − I_o/I_c`, which is near one
//! whenever the random effects can absorb its change. Writing `η_i = u_i + A_i(κ − κ̄)` and holding
//! `u_i` instead leaves the marginal likelihood, hence every stationary point, unchanged for *any*
//! `A_i` that is a function of θ and the data. `A_i = dη̂_i/dκ` minimises the complete-data
//! information, whose value is then the Schur complement of the joint curvature.
//!
//! This is conditional augmentation with a location working parameter, chosen by the EM criterion
//! (van Dyk & Meng 2001, §2, after Meng & van Dyk 1997). The derivation is in
//! `docs/estimation/saem-hmc.qmd`, "A θ without a random effect".

use crate::estimation::inner_optimizer::Solve;
use crate::estimation::saem_hmc::{prior_precision, Posterior, Target};
use crate::estimation::saem_imh::eta_jacobian_and_preds;
use crate::estimation::saem_levels as levels;
use crate::parser::model_parser::MixtureClassGuard;
use crate::pk::event_driven::EventSchedule;
use crate::sens::focei_kernel::{focei_information, LikCtx, OmegaT, ParT};
use crate::sens::ode_provider::adjoint::{
    fixed_eta_data_score, fixed_eta_theta_adjoint_cols, joint_jacobian,
};
use crate::types::{CompiledModel, ModelParameters, Population, Subject};
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};
use std::sync::{Mutex, PoisonError};

/// One subject's response `A = dη̂/dκ` (`n_eta × n_κ`, packed κ) and its share of the gain, at its
/// mode as the steps since the last renewal have moved it: the step solves the same equations for
/// any `A` fixed before the draw. Held between renewals it would save another tenth of a fit, and
/// left one of eight models 0.05 [0.02, 0.08] higher.
struct Response {
    a: DMatrix<f64>,
    gain: DMatrix<f64>,
}

impl Response {
    /// The predictions and their derivatives in `(η, packed κ)` at `eta`, one row each. `cols`:
    /// the θ being moved; `chain[c]`: `dθ/dx` of each.
    fn rows(
        model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], cols: &Vec<usize>,
        chain: &[f64],
    ) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
        let (ne, nk, nt) = (eta.len(), cols.len(), theta.len());
        // The engine reads one κ per cell and differentiates over `z`'s axes.
        let eta = &*levels::stacked(model, subject, eta);
        if subject.observations.is_empty() {
            // No prediction rows: event records, whose curvature is exact, or nothing at all.
            return Some((Vec::new(), Vec::new()));
        }
        let w = ne + nk;
        // One forward over η and θ; past its widest kernel one for each.
        let (f, jac) = match joint_jacobian(model, subject, theta, eta, cols) {
            Some(x) => x,
            None => {
                let (h_eta, f, _) = eta_jacobian_and_preds(model, subject, theta, None, eta)?;
                let over = Some(cols);
                let weights = vec![0.0; f.len()];
                let theta =
                    fixed_eta_theta_adjoint_cols(model, subject, theta, eta, over, &weights)?.jac?;
                let at = |j: usize, c: usize| match c.checked_sub(ne) {
                    None => h_eta[(j, c)],
                    Some(c) => theta[j * nt + cols[c]],
                };
                let jac = (0..f.len() * w).map(|k| at(k / w, k % w)).collect();
                (f, jac)
            }
        };
        let g = (0..f.len())
            .map(|j| {
                (0..w)
                    .map(|c| jac[j * w + c] * c.checked_sub(ne).map_or(1.0, |k| chain[k]))
                    .collect()
            })
            .collect();
        Some((f, g))
    }

    fn at(
        model: &CompiledModel, subject: &Subject, params: &ModelParameters, eta: &[f64],
        cols: &Vec<usize>, chain: &[f64],
    ) -> Option<Self> {
        let (f, g) = Self::rows(model, subject, &params.theta, eta, cols, chain)?;
        let (ne, nk) = (eta.len(), cols.len());
        // FOCEI's expected information over (η, κ), for every residual model, at once: κ has no
        // prior, so its block of Ω⁻¹ is zero. That of η's prior is Ω⁻¹ whatever its density: the
        // curvature of one with a kink is zero beside it, and would leave a θ that moves with such
        // an η without information.
        let mut inv = vec![vec![0.0; ne + nk]; ne + nk];
        let prior = prior_precision(model, params, subject, ne);
        for (a, row) in inv.iter_mut().enumerate().take(ne) {
            for (b, v) in row.iter_mut().enumerate().take(ne) {
                *v = prior[(a, b)];
            }
        }
        let omega = OmegaT { chol: Vec::new(), inv, log_det: 0.0 };
        let pv = ParT::of_with_omega(model, subject, params, omega);
        let mut at = eta.to_vec();
        at.resize(ne + nk, 0.0);
        let ctx = LikCtx::new(model, subject, params).with_normal_prior();
        let info = focei_information(&ctx, &f, &g, &at, &pv)?;
        let mut c = DMatrix::from_fn(ne + nk, ne + nk, |a, b| info[a][b]);
        // A FREM covariate row predicts `θ + η`, which the recorded rows do not hold.
        for (t, e, s) in (0..f.len()).filter_map(|j| ctx.frem_row(j)) {
            let Some(k) = cols.iter().position(|&c| c == t) else { continue };
            let (weight, k) = ((params.sigma.values[s].powi(2)).max(1e-12).recip(), ne + k);
            let d = chain[k - ne];
            c[(e, k)] += d * weight;
            c[(k, e)] += d * weight;
            c[(k, k)] += d * d * weight;
        }
        if !c.iter().all(|v| v.is_finite()) {
            return None;
        }
        if !subject.obs_records.is_empty() {
            // The event, binary and Markov records' exact share. The packing's own curvature
            // is left out here as in the Gauss-Newton blocks: it multiplies the total θ-score,
            // which is zero at the solution.
            let nb = model.n_eta;
            let q = crate::sens::ode_provider::adjoint::terms::non_gaussian_joint_hessian(
                model,
                subject,
                &params.theta,
                &eta[..nb],
                cols,
            )?;
            let at = |k: usize| if k < nb { (k, 1.0) } else { (ne + k - nb, chain[k - nb]) };
            for (a, row) in q.iter().enumerate() {
                for (b, v) in row.iter().enumerate() {
                    let ((i, ci), (j, cj)) = (at(a), at(b));
                    c[(i, j)] += v * ci * cj;
                }
            }
        }
        let h_ek = c.view((0, ne), (ne, nk)).into_owned();
        let a = -c.view((0, 0), (ne, ne)).into_owned().cholesky()?.solve(&h_ek);
        let gain = c.view((ne, ne), (nk, nk)) + h_ek.transpose() * &a;
        Some(Self { a, gain })
    }
}

/// What the step needs besides the state it moves.
pub(crate) struct ShiftStep<'a> {
    pub model: &'a CompiledModel,
    pub population: &'a Population,
    /// Each subject's cached event schedule.
    pub schedules: &'a [Option<EventSchedule>],
    /// θ, Ω, σ of this iteration (natural scale).
    pub params: &'a ModelParameters,
    /// A mixture's drawn class of every chain, and each class's parameters.
    pub classes: Option<(&'a [usize], &'a [ModelParameters])>,
    /// The θ to move, and which of all θ pack in log space.
    pub cols: &'a Vec<usize>,
    pub packs_log: &'a [bool],
    pub lower: &'a [f64],
    pub upper: &'a [f64],
    /// The Robbins–Monro step (one in exploration).
    pub gamma: f64,
}

/// Marquardt's (1963) first damping, relative to the gain's diagonal, and its factor.
/// Why [`ShiftStep::run`] moved nothing.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum NoStep {
    /// No subject has a response, or the gain is none to step with: nothing to report, the
    /// caller's own M-step moves the θ.
    NoResponse,
    /// A chain has no finite score in θ at its draw, so the sum over the chains has none.
    NoScore,
}

const MARQUARDT_START: f64 = 1e-3;
const MARQUARDT_FACTOR: f64 = 10.0;

/// The minimum-norm solution of `G d = b` for a positive semidefinite `G`: directions the data
/// say nothing about (redundant θ, e.g. a network's weights) stay where they are. `None` for an
/// indefinite `G`. `mu` is Marquardt's damping, `G + μ·diag(G)`. Solved in the units of `G`'s own diagonal, so it does not depend on θ's.
fn min_norm_solve(g: DMatrix<f64>, b: &DVector<f64>, mu: f64) -> Option<DVector<f64>> {
    let n = g.nrows();
    let unit =
        DVector::from_fn(n, |i, _| if g[(i, i)] > 0.0 { g[(i, i)].sqrt().recip() } else { 0.0 });
    let e = DMatrix::from_fn(n, n, |i, j| unit[i] * g[(i, j)] * unit[j]).symmetric_eigen();
    // The usual numerical rank: eigenvalues within rounding of zero, relative to the largest.
    let tol = n as f64 * f64::EPSILON * e.eigenvalues.amax();
    if !tol.is_finite() || e.eigenvalues.iter().any(|&v| v < -f64::EPSILON.sqrt()) {
        return None;
    }
    let mut c = e.eigenvectors.transpose() * b.component_mul(&unit);
    for (c, &v) in c.iter_mut().zip(e.eigenvalues.iter()) {
        *c = if v > tol { *c / (v + mu) } else { 0.0 };
    }
    Some((e.eigenvectors * c).component_mul(&unit))
}

impl ShiftStep<'_> {
    /// The step as chain `i` sees it: under a mixture, its drawn class (part of the complete
    /// data, so held here) selects the class's Ω and σ, and `MIXNUM` while the guard lives.
    fn of(&self, i: usize) -> (ShiftStep<'_>, Option<MixtureClassGuard>) {
        match self.classes {
            Some((class, params)) => {
                let c = class[i % class.len()];
                (ShiftStep { params: &params[c], ..*self }, Some(MixtureClassGuard::enter(c + 1)))
            }
            None => (ShiftStep { ..*self }, None),
        }
    }

    fn target<'t>(&'t self, i: usize, theta: &'t [f64]) -> Target<'t> {
        let p = self.params;
        Target {
            model: self.model,
            subject: &self.population.subjects[i],
            theta,
            omega: &p.omega,
            omega_iov: p.omega_iov.as_ref().filter(|_| self.model.n_kappa > 0),
            sigma: &p.sigma.values,
            schedule: self.schedules[i].as_ref(),
            theta_score: true,
        }
    }

    /// At one chain's draw the objective and its shifted score `∂_κ + Aᵀ∂_z`, both from the
    /// solve the transition ended on, and whether the chain follows its response `r`. `None`
    /// without a score in θ.
    fn score(
        &self, target: &Target<'_>, z: &[f64], solve: Option<Solve>, r: Option<&Response>,
        chain: &[f64],
    ) -> Option<(f64, DVector<f64>, Option<Solve>, bool)> {
        let (model, cols, theta) = (self.model, self.cols, target.theta);
        let at = target.nll_gradient(z, solve.filter(|s| !s.d_theta.is_empty()));
        #[cfg(test)]
        if crate::estimation::saem_hmc::withheld("no score", &target.subject.id) {
            return None;
        }
        // A θ-dependent magnitude moves the variance beside the predictions, and a subject may
        // have no gradient: these are scored on their own.
        let direct = model.has_theta_dependent_ruv_magnitude();
        let of_theta = match at.as_ref().filter(|_| !direct) {
            Some(at) => at.solve.d_theta.clone(),
            None => {
                let sigma = &self.params.sigma.values;
                let z = levels::stacked(model, target.subject, z);
                fixed_eta_data_score(model, target.subject, theta, sigma, &z)?.1
            }
        };
        let mut s = DVector::from_fn(cols.len(), |c, _| chain[c] * of_theta[cols[c]]);
        let (nll, gradient, solve) = match at {
            Some(at) => (at.nll, Some(at.gradient), Some(at.solve)),
            None => (target.nll(z), None, None),
        };
        // Without a gradient the chain keeps its η, `A_i = 0`: in the score, the gain and the
        // move.
        let follows = r.zip(gradient).map(|(r, gradient)| {
            s += r.a.tr_mul(&DVector::from_vec(gradient));
        });
        s.iter().all(|v| v.is_finite()).then_some((nll, s, solve, follows.is_some()))
    }

    /// Move `x` (packed θ) and every η with it. `etas` holds the chains
    /// (stacked with their occasion effects under IOV)
    /// one after another, `at` each subject's posterior, whose mode follows its response. A subject
    /// without a mode or a response keeps its η, `A_i = 0`: the step is EM on the same likelihood
    /// for any `A_i`, only slower.
    /// A chain without a gradient at its draw keeps its η too.
    /// Returns the θ it owns: those with a gain, the predictions' curvature in them. The others
    /// (one read by the residual error alone) stay where they are, for the caller to move.
    /// Nothing was moved where it returns a [`NoStep`]. `kept`: the solve at each of the first
    /// chains, before and after.
    pub fn run(
        &self, x: &mut [f64], etas: &mut [Vec<f64>], at: &mut [Option<&mut Posterior>],
        kept: &mut [Option<Solve>], damping: &mut f64,
    ) -> Result<Vec<usize>, NoStep> {
        let ns = self.population.subjects.len();
        let (model, params, cols) = (self.model, self.params, self.cols);
        // The score is a gradient, whose mean misses what a jump adds: across one, in a random
        // effect, `E[∂_z]` is not zero, and a θ that moves its place has a term of its own. A
        // subject's own θ-score alone would serve the first and not the second, which no flag
        // tells apart per θ.
        let jumps =
            |s: &Subject| !crate::estimation::saem_newton::jumping_axes(model, s).is_empty();
        if self.population.subjects.iter().any(jumps) {
            return Err(NoStep::NoResponse);
        }
        let theta = &params.theta;
        let nk = cols.len();
        let chain: Vec<f64> =
            cols.iter().map(|&t| if self.packs_log[t] { theta[t] } else { 1.0 }).collect();
        let nt = theta.len();
        let solves: Vec<Mutex<Option<Solve>>> =
            (0..etas.len()).map(|i| Mutex::new(kept.get_mut(i).and_then(Option::take))).collect();
        let take = |i: usize| solves[i].lock().unwrap_or_else(PoisonError::into_inner).take();
        // One response per subject, whatever its number of chains (per chain under a mixture,
        // whose chains differ in class).
        let base: Vec<Option<Response>> = crate::par::map(at.len(), |i| {
            let (this, _class) = self.of(i);
            let mode = &at[i].as_ref()?.mode;
            Response::at(model, &self.population.subjects[i], this.params, mode, cols, &chain)
        });
        if base.iter().all(Option::is_none) {
            return Err(NoStep::NoResponse);
        }
        let nb = base.len();
        let per = crate::par::map(etas.len(), |i| {
            let (this, _class) = self.of(i);
            this.score(
                &this.target(i % ns, theta),
                &etas[i],
                take(i),
                base[i % nb].as_ref(),
                &chain,
            )
        });
        let per = per.into_iter().collect::<Option<Vec<_>>>().ok_or(NoStep::NoScore)?;
        let follows = |i: usize| per[i].3;
        let mut gain = DMatrix::zeros(nk, nk);
        let mut score = DVector::zeros(nk);
        for (b, r) in base.iter().enumerate() {
            let chains = (b..etas.len()).step_by(nb).filter(|&i| follows(i)).count();
            if let Some(r) = r.as_ref().filter(|_| chains > 0) {
                gain += &r.gain * chains as f64;
            }
        }
        for (_, s, _, _) in &per {
            score += s;
        }
        let owned: Vec<usize> = (0..nk).filter(|&c| gain[(c, c)] > 0.0).map(|c| cols[c]).collect();
        // Damped Newton step on the coordinates that are not held at a bound they push against.
        let direction = |mu: f64| -> Option<DVector<f64>> {
            let mut free = vec![true; nk];
            loop {
                let idx: Vec<usize> = (0..nk).filter(|&c| free[c]).collect();
                let mut d = DVector::zeros(nk);
                if idx.is_empty() {
                    return Some(d);
                }
                let g = DMatrix::from_fn(idx.len(), idx.len(), |a, b| gain[(idx[a], idx[b])]);
                let b = DVector::from_iterator(idx.len(), idx.iter().map(|&c| -score[c]));
                let step = min_norm_solve(g, &b, mu)?;
                let mut held = false;
                for (a, &c) in idx.iter().enumerate() {
                    d[c] = step[a];
                    let t = cols[c];
                    if (step[a] < 0.0 && x[t] <= self.lower[t])
                        || (step[a] > 0.0 && x[t] >= self.upper[t])
                    {
                        free[c] = false;
                        held = true;
                    }
                }
                if !held {
                    return Some(d);
                }
            }
        };
        // The realised step after the bounds, and η with it.
        let moved = |d: &DVector<f64>| {
            let mut y = x.to_vec();
            for (c, &t) in cols.iter().enumerate() {
                y[t] = (x[t] + self.gamma * d[c]).clamp(self.lower[t], self.upper[t]);
            }
            let dk = DVector::from_iterator(nk, cols.iter().map(|&t| y[t] - x[t]));
            let e: Vec<Vec<f64>> = etas
                .iter()
                .enumerate()
                .map(|(i, e)| match base[i % nb].as_ref().filter(|_| follows(i)) {
                    Some(r) => e.iter().zip((&r.a * &dk).iter()).map(|(a, b)| a + b).collect(),
                    None => e.clone(),
                })
                .collect();
            (y, e)
        };
        // The value at a trial point, each chain's solve there kept.
        let trial = |y: &[f64], e: &[Vec<f64>]| -> Vec<(f64, Option<Solve>)> {
            let th: Vec<f64> =
                (0..nt).map(|t| if self.packs_log[t] { y[t].pexp() } else { y[t] }).collect();
            crate::par::map(e.len(), |i| {
                let (this, _class) = self.of(i);
                this.target(i % ns, &th).nll_kept(&e[i])
            })
        };
        // The step stands where the shifted complete-data objective does not increase; else the
        // damping grows (Marquardt 1963). The step descends for every μ, so once γ is small the
        // test always holds and the recursion is the plain Robbins-Monro one; its zeros are the
        // same for every positive definite gain.
        let before: f64 = per.iter().map(|p| p.0).sum();
        let (y, e, solves) = loop {
            let d = direction(*damping).ok_or(NoStep::NoResponse)?;
            let (y, e) = moved(&d);
            let there = trial(&y, &e);
            if there.iter().map(|t| t.0).sum::<f64>() <= before {
                *damping =
                    if *damping > MARQUARDT_START { *damping / MARQUARDT_FACTOR } else { 0.0 };
                break (y, e, there.into_iter().map(|t| t.1).collect::<Vec<_>>());
            }
            *damping = (*damping * MARQUARDT_FACTOR).max(MARQUARDT_START);
            if *damping > f64::EPSILON.recip() {
                // Nothing left to gain at this draw.
                *damping = 0.0;
                for (k, (_, _, solve, _)) in kept.iter_mut().zip(per) {
                    *k = solve;
                }
                return Ok(owned);
            }
        };
        // Each mode follows its own response, so the next search starts at the mode to first order.
        let dk = DVector::from_iterator(nk, cols.iter().map(|&t| y[t] - x[t]));
        for (p, r) in at.iter_mut().zip(&base) {
            let (Some(p), Some(r)) = (p, r) else { continue };
            for (m, d) in p.mode.iter_mut().zip((&r.a * &dk).iter()) {
                *m += d;
            }
        }
        for (k, solve) in kept.iter_mut().zip(solves) {
            *k = solve;
        }
        x.copy_from_slice(&y);
        for (old, new) in etas.iter_mut().zip(e) {
            *old = new;
        }
        Ok(owned)
    }
}

#[cfg(test)]
#[path = "saem_shift_tests.rs"]
pub(crate) mod tests;
