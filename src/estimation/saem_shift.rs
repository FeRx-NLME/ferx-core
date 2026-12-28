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
//! `docs/estimation/saem.qmd`, "A θ without a random effect under `hmc`".

use crate::estimation::saem_hmc::Target;
use crate::estimation::saem_imh::{eta_jacobian_and_preds, GN_RECURVE_MAHA, IMH_GN_MAX_STEPS};
use crate::parser::model_parser::MixtureClassGuard;
use crate::pk::event_driven::EventSchedule;
use crate::stats::likelihood::conditional_eta_precision;
use crate::types::{CompiledModel, ModelParameters, OmegaMatrix, Population, Subject};
use ferx_model::internal::CompiledModelInternal as _;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};

/// The predictions of one subject near its mode and their derivatives in (η, packed κ).
struct Linearised {
    mode: Vec<f64>,
    f: Vec<f64>,
    p: Vec<f64>,
    h: DMatrix<f64>,
}

/// One subject's response `A = dη̂/dκ` (`n_eta × n_κ`, packed κ) and its share of the gain.
struct Response {
    /// Cholesky factor of the η block of the curvature.
    h_ee: nalgebra::Cholesky<f64, nalgebra::Dyn>,
    a: DMatrix<f64>,
    gain: DMatrix<f64>,
}

impl Linearised {
    /// `cols`: the θ being moved; `chain[c]`: `dθ/dx` of each.
    fn at(
        model: &CompiledModel, subject: &Subject, theta: &[f64], sigma: &[f64], mode: &[f64],
        cols: &Vec<usize>, chain: &[f64],
    ) -> Option<Self> {
        let (ne, nk, nt) = (mode.len(), cols.len(), theta.len());
        if subject.observations.is_empty() {
            // Event records only: no prediction rows, and their curvature is exact.
            let h = DMatrix::zeros(0, ne + nk);
            return Some(Self { mode: mode.to_vec(), f: Vec::new(), p: Vec::new(), h });
        }
        let (mut h_eta, f, p) =
            eta_jacobian_and_preds(model, subject, theta, model.is_sde().then_some(sigma), mode)?;
        crate::estimation::inner_optimizer::overwrite_frem_pseudo_obs_rows(
            &mut h_eta, model, subject, ne,
        );
        let jac = crate::sens::ode_provider::adjoint::fixed_eta_theta_adjoint_cols(
            model,
            subject,
            theta,
            mode,
            Some(cols),
            &vec![0.0; f.len()],
        )?
        .jac?;
        // A FREM covariate row predicts `θ + η`.
        let covariate = |j: usize| {
            let ft = subject.fremtype.get(j).filter(|&&ft| ft > 0)?;
            model.frem_config.as_ref()?.fremtype_to_indices.get(ft).map(|at| at.0)
        };
        let h = DMatrix::from_fn(f.len(), ne + nk, |j, c| {
            if let (Some(t), true) = (covariate(j), c >= ne) {
                f64::from(cols[c - ne] == t) * chain[c - ne]
            } else if c < ne {
                h_eta[(j, c)]
            } else {
                jac[j * nt + cols[c - ne]] * chain[c - ne]
            }
        });
        Some(Self { mode: mode.to_vec(), f, p, h })
    }

    fn response(
        &self, model: &CompiledModel, subject: &Subject, params: &ModelParameters, cols: &[usize],
        chain: &[f64],
    ) -> Option<Response> {
        // Shapes `conditional_eta_precision` does not score.
        if model.residual_is_dense() || model.log_transform {
            return None;
        }
        let ne = self.mode.len();
        let nk = self.h.ncols() - ne;
        // One curvature over (η, κ): κ has no prior, so its block of Ω⁻¹ is zero. Under IOV η
        // is stacked with the occasion effects, each occasion under Ω_IOV.
        let mut wide: OmegaMatrix = params.omega.clone();
        wide.inv = DMatrix::zeros(ne + nk, ne + nk);
        let nb = model.n_eta;
        wide.inv.view_mut((0, 0), (nb, nb)).copy_from(&params.omega.inv);
        if let Some(iov) = params.omega_iov.as_ref() {
            let w = model.n_kappa;
            for at in (nb..ne).step_by(w) {
                wide.inv.view_mut((at, at), (w, w)).copy_from(&iov.inv);
            }
        }
        let mut at = self.mode.clone();
        at.resize(ne + nk, 0.0);
        let mut c = conditional_eta_precision(
            model,
            subject,
            &params.theta,
            &at,
            &self.f,
            &self.p,
            &self.h,
            &wide,
            &params.sigma.values,
            true,
        )?;
        if !subject.obs_records.is_empty() {
            // The event, binary and Markov records' exact share. The packing's own curvature
            // is left out here as in the Gauss-Newton blocks: it multiplies the total θ-score,
            // which is zero at the solution.
            let q = crate::sens::ode_provider::adjoint::terms::non_gaussian_joint_hessian(
                model,
                subject,
                &params.theta,
                &self.mode[..nb],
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
        let h_ee = c.view((0, 0), (ne, ne)).into_owned().cholesky()?;
        let a = -h_ee.solve(&h_ek);
        let gain = c.view((ne, ne), (nk, nk)) + h_ek.transpose() * &a;
        Some(Response { h_ee, a, gain })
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
    pub inner_maxiter: usize,
    pub inner_tol: f64,
}

/// Marquardt's (1963) first damping, relative to the gain's diagonal, and its factor.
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

/// The occasion effects of a stacked `z = [η, κ₁, κ₂, …]`.
fn occasions(model: &CompiledModel, z: &[f64]) -> Vec<Vec<f64>> {
    z[model.n_eta..].chunks(model.n_kappa.max(1)).map(<[f64]>::to_vec).collect()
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
        }
    }

    /// The mode reached from `warm` and the response there. Gauss–Newton steps on the curvature
    /// the response needs anyway; the full inner search only where they do not settle.
    fn at_mode(&self, i: usize, warm: &[f64], chain: &[f64]) -> Option<Linearised> {
        let ModelParameters { theta, sigma, .. } = self.params;
        let subject = &self.population.subjects[i];
        let at = |m: &[f64]| {
            Linearised::at(self.model, subject, theta, &sigma.values, m, self.cols, chain)
        };
        let mut m = warm.to_vec();
        let mut last = f64::INFINITY;
        for _ in 0..IMH_GN_MAX_STEPS {
            let Some(mut lin) = at(&m) else { break };
            let (Some(r), Some(g)) = (
                lin.response(self.model, subject, self.params, self.cols, chain),
                self.target(i, theta).nll_gradient(&m).map(|v| DVector::from_vec(v.1)),
            ) else {
                break;
            };
            let d = r.h_ee.solve(&g);
            let len = d.dot(&g).sqrt();
            if len < GN_RECURVE_MAHA {
                // The response here is the mode's to that accuracy, and exact for any point
                // fixed before the draw; the mode itself takes the step.
                lin.mode.iter_mut().zip(d.iter()).for_each(|(m, d)| *m -= d);
                return Some(lin);
            }
            if !(len < last) {
                break;
            }
            last = len;
            for (m, d) in m.iter_mut().zip(d.iter()) {
                *m -= d;
            }
        }
        if self.model.n_kappa > 0 {
            // Any point fixed before the draw serves; the search goes on from here next time.
            return at(warm);
        }
        let m = crate::estimation::inner_optimizer::find_ebe_cached(
            self.model,
            subject,
            self.params,
            self.inner_maxiter,
            self.inner_tol,
            Some(warm),
            None,
            0,
            self.schedules[i].as_ref(),
            Default::default(),
        )
        .eta
        .as_slice()
        .to_vec();
        at(&m)
    }

    /// Move `x` (packed θ) and every η with it. `etas` holds the chains
    /// (stacked with their occasion effects under IOV)
    /// one after another, `modes` each subject's mode, which follows its response.
    /// Returns the θ it owns: those with a gain, the predictions' curvature in them. The others
    /// (one read by the residual error alone) stay where they are, for the caller to move.
    /// `None`: some subject has no response, nothing was moved.
    pub fn run(
        &self, x: &mut [f64], etas: &mut [Vec<f64>], modes: &mut [&mut Vec<f64>], damping: &mut f64,
    ) -> Option<Vec<usize>> {
        let ns = self.population.subjects.len();
        let (model, params, cols) = (self.model, self.params, self.cols);
        let (theta, sigma) = (&params.theta, &params.sigma.values);
        let nk = cols.len();
        let chain: Vec<f64> =
            cols.iter().map(|&t| if self.packs_log[t] { theta[t] } else { 1.0 }).collect();
        let nt = theta.len();
        // σ is not moved here: pinned, so the score skips it.
        let wide = |b: &[f64]| [b, &vec![0.0; sigma.len()][..]].concat();
        let (lower, upper) = (wide(self.lower), wide(self.upper));
        // One mode and response per subject, whatever its number of chains (per chain under a
        // mixture, whose chains differ in class).
        let base = crate::par::map(modes.len(), |i| {
            let subject = &self.population.subjects[i];
            let (this, _class) = self.of(i);
            let lin = this.at_mode(i, &modes[i], &chain)?;
            Some((lin.response(model, subject, this.params, cols, &chain)?, lin.mode))
        });
        let base = base.into_iter().collect::<Option<Vec<_>>>()?;
        let (base, at): (Vec<Response>, Vec<Vec<f64>>) = base.into_iter().unzip();
        for (m, at) in modes.iter_mut().zip(at) {
            **m = at;
        }
        let nb = base.len();
        let per = crate::par::map(etas.len(), |i| {
            let subject = &self.population.subjects[i % ns];
            // The shifted score at the draw: ∂_κ + Aᵀ∂_η of the individual objective.
            let (this, _class) = self.of(i);
            let sigma = &this.params.sigma.values;
            let mut scratch = crate::pk::EventPkParams::default();
            use crate::estimation::fixed_eta_gradient as fixed;
            let (log, n_sig) = (self.packs_log, sigma.len());
            let g = if model.n_kappa > 0 {
                let occ = occasions(model, &etas[i]);
                let eta = &etas[i][..model.n_eta];
                #[rustfmt::skip]
                let g = fixed::obs_nll_subject_score_iov(
                    model, subject, theta, sigma, eta, &occ, log, &lower, &upper, nt, n_sig,
                    &mut scratch, false, None, self.schedules[i % ns].as_ref(),
                );
                g.1
            } else {
                #[rustfmt::skip]
                let g = fixed::obs_nll_subject_score(
                    model, subject, theta, sigma, &etas[i], log, &lower, &upper, nt, n_sig,
                    &mut scratch, false, None, self.schedules[i % ns].as_ref(),
                );
                g.1
            };
            let ge = DVector::from_vec(this.target(i % ns, theta).nll_gradient(&etas[i])?.1);
            let s = DVector::from_iterator(nk, cols.iter().map(|&t| g[t]))
                + base[i % nb].a.transpose() * ge;
            s.iter().all(|v| v.is_finite()).then_some(s)
        });
        let per = per.into_iter().collect::<Option<Vec<_>>>()?;
        let chains = (etas.len() / nb) as f64;
        let mut gain = DMatrix::zeros(nk, nk);
        let mut score = DVector::zeros(nk);
        for r in &base {
            gain += &r.gain * chains;
        }
        for s in &per {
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
                .map(|(i, e)| {
                    e.iter().zip((&base[i % nb].a * &dk).iter()).map(|(a, b)| a + b).collect()
                })
                .collect();
            (y, e)
        };
        let nll = |y: &[f64], e: &[Vec<f64>]| -> f64 {
            let th: Vec<f64> =
                (0..nt).map(|t| if self.packs_log[t] { y[t].pexp() } else { y[t] }).collect();
            crate::par::map(e.len(), |i| {
                let (this, _class) = self.of(i);
                this.target(i % ns, &th).nll(&e[i])
            })
            .into_iter()
            .sum()
        };
        // The step stands where the shifted complete-data objective does not increase; else the
        // damping grows (Marquardt 1963). The step descends for every μ, so once γ is small the
        // test always holds and the recursion is the plain Robbins-Monro one; its zeros are the
        // same for every positive definite gain.
        let at = nll(x, etas);
        let (y, e) = loop {
            let d = direction(*damping)?;
            let (y, e) = moved(&d);
            if nll(&y, &e) <= at {
                *damping =
                    if *damping > MARQUARDT_START { *damping / MARQUARDT_FACTOR } else { 0.0 };
                break (y, e);
            }
            *damping = (*damping * MARQUARDT_FACTOR).max(MARQUARDT_START);
            if *damping > f64::EPSILON.recip() {
                // Nothing left to gain at this draw.
                *damping = 0.0;
                return Some(owned);
            }
        };
        // Each mode follows its own response, so the next search starts at the mode to first order.
        let dk = DVector::from_iterator(nk, cols.iter().map(|&t| y[t] - x[t]));
        for (m, r) in modes.iter_mut().zip(&base) {
            for (m, d) in m.iter_mut().zip((&r.a * &dk).iter()) {
                *m += d;
            }
        }
        x.copy_from_slice(&y);
        for (old, new) in etas.iter_mut().zip(e) {
            *old = new;
        }
        Some(owned)
    }
}

#[cfg(test)]
#[path = "saem_shift_tests.rs"]
pub(crate) mod tests;
