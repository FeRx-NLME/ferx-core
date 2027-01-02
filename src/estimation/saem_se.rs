//! SAEM's standard errors from SAEM's own likelihood: Louis' formula (Louis 1982; Kuhn &
//! Lavielle 2005) over a sampling phase at the final estimates.
//!
//! With `U(z; x) = −log p(y, z; x)`, `z = φ` a subject's individual parameters on the
//! mu scale (so that a typical value and Ω sit in the prior alone), `g = ∇_z U`,
//! `S_a = U_a`, and any affine field `v_a(z) = l_a + B_a (z − m)` independent of the draws,
//!
//! ```text
//!   S~_a = S_a + g·v_a − tr B_a
//!   I_ab = E[U_ab + v_a·U_zb] − Cov(S~_a, S_b)
//! ```
//!
//! exactly, by parts. Only `U_zb` needs a derivative in `z`: closed for a mu-referenced theta
//! and for Ω; for every other coordinate (Σ, a theta without an effect) `U_ab + v_a·U_zb` is a
//! directional second derivative along `(v_a, e_a)`. The field only sets the Monte Carlo noise:
//! `v_a = −C b_a − C G_a (z − m)/2`, `b_a` and `G_a` the slope and curvature of `S_a` at the
//! subject's mode `m`, `C` the inverse Hessian there. On a normal posterior it leaves `S~_a`
//! constant. I know no source for the field's form.

use crate::estimation::cov_diagnostics::{decrement_is_non_stationary, newton_decrement};
use crate::estimation::covariance::{
    build_non_pd_fallback_proposal, combine_covariance, condition_on_held, embed_free,
    free_coordinate_names, free_coordinate_units, held_free_positions,
    invert_psd_with_floor_unit_free, published_covariance_method, s_singular_msg, stacked_mode,
    CoordUnits, CovStepOutcome,
};
use crate::estimation::mixture::{class_params, class_route, mixture_ofv_cached};
use crate::estimation::parameterization::{
    lower_tri_iter, pack_params, pack_with_bounds, packed_segments, rho_packed_start,
    theta_packs_log, unpack_params, PackedStart,
};
use crate::estimation::saem::closed_form_mu_ref;
use crate::estimation::saem_conddist::{served, Sampler};
use crate::estimation::saem_hmc::Posterior;
use crate::estimation::saem_levels as levels;
use crate::parser::model_parser::{eval_mixing_log_probs, mixing_logp_derivs, MixtureClassGuard};
use crate::sens::ode_provider::adjoint::hessian::subject_joint_derivatives;
use crate::sens::ode_provider::adjoint::PackedPoint;
use crate::stats::convergence::{effective_sample_size, sample_var};
use crate::stats::eta_density::{
    add_half_grad, add_half_grad_hess, edge_kind, layout_groups, EtaDensity,
};
use crate::stats::likelihood::{individual_nll, individual_nll_iov};
use crate::types::*;
use ferx_model::dist::StandardNormal;
use ferx_model::internal::*;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// Draws per chain of the first look at least. Split in two, each chain then holds 50 draws,
/// below which Vehtari, Gelman, Simpson, Carpenter and Bürkner (2021) do not trust an estimate of
/// the autocorrelation, and with it the Monte Carlo error.
const MIN_DRAWS: usize = 100;

/// Purpose tag of this pass's random number streams.
const STREAM_TAG: u64 = 555_000_000;

/// Draws per subject at most, over both chains. A bound on cost alone: a standard error whose
/// numerical error still exceeds its sampling error there is not reported.
const MAX_DRAWS: usize = 4000;
const WEIGHT_TAG: u64 = 0x5745_4947;
const SEARCH_TAG: u64 = 0x5345_4152;

/// What a free coordinate is to the prior of `z`.
enum Coord {
    /// A theta of a typical value: `t = −∂μ/∂x` per effect, and whether `∂²μ/∂x² = ∂μ/∂x`
    /// (an exponent packed as its logarithm) rather than zero.
    Mu(DVector<f64>, bool),
    /// An entry of Ω's Cholesky factor `L`: `A = L⁻¹ ∂L/∂x`, and whether it is a diagonal one
    /// (packed as its logarithm, so that `∂²L/∂x² = ∂L/∂x`).
    Omega(DMatrix<f64>, bool),
    /// Anything that reaches the data. `scales`: the number of residuals it is the one
    /// log scale of, so that `U_aa = 2 (n − U_a)` needs no second derivative.
    Data { sigma: bool, scales: Option<f64> },
}

/// A theta that may be a typical value: its coordinate, the effects whose value reads it, and
/// whether the parser says so.
type Typical = (usize, Vec<usize>, bool);

/// `N(0, LL')` on the effects, `L⁻¹` and `Ω⁻¹`, and what non-normal distributions add to its
/// `−ln`: half the correction `c`, over these groups and at these `θ`.
struct Prior {
    li: DMatrix<f64>,
    precision: DMatrix<f64>,
    shape: Option<(Vec<EtaDensity>, Vec<f64>)>,
}

impl Prior {
    /// `∂/∂η` of `−ln p(η)`.
    fn gradient(&self, eta: &DVector<f64>) -> DVector<f64> {
        let mut g = &self.precision * eta;
        if let Some((groups, theta)) = &self.shape {
            add_half_grad(groups, eta.as_slice(), &self.precision, theta, g.as_mut_slice());
        }
        g
    }

    /// `∂²/∂η²` of `−ln p(η)`.
    fn curvature(&self, eta: &DVector<f64>) -> Cow<'_, DMatrix<f64>> {
        let Some((groups, theta)) = &self.shape else { return Cow::Borrowed(&self.precision) };
        let mut h = self.precision.clone();
        let mut unused = vec![0.0; eta.len()];
        add_half_grad_hess(groups, eta.as_slice(), &self.precision, theta, &mut unused, &mut h);
        Cow::Owned(h)
    }

    /// `∂U/∂x_a` at the effects `eta`, for a coordinate of the prior. An Ω entry is that of
    /// normal effects; the step checks it against the model before it uses it.
    fn score(&self, c: &Coord, eta: &DVector<f64>) -> Option<f64> {
        match c {
            Coord::Mu(t, _) => Some(t.dot(&self.gradient(eta))),
            Coord::Omega(a, _) => {
                let u = &self.li * eta;
                Some(a.trace() - u.dot(&(a * &u)))
            }
            Coord::Data { .. } => None,
        }
    }

    /// `∂²U/∂z∂x_a`, for a coordinate of the prior.
    fn cross(&self, c: &Coord, eta: &DVector<f64>) -> Option<DVector<f64>> {
        match c {
            Coord::Mu(t, _) => Some(self.curvature(eta).as_ref() * t),
            Coord::Omega(a, _) => Some(-self.li.tr_mul(&((a + a.transpose()) * (&self.li * eta)))),
            Coord::Data { .. } => None,
        }
    }
}

/// What of `U_ab` does not move with the draw, or only through `u = L⁻¹ η`: the mu columns
/// `T`, their own block `T'Ω⁻¹T`, and per pair of Ω coordinates `u'Mu + k`.
struct Second {
    t: DMatrix<f64>,
    /// `∂²U/∂z∂x` of normal effects: `Ω⁻¹T` in the mu columns, and per Ω coordinate the `M`
    /// with `Mη` for its column.
    fixed: DMatrix<f64>,
    linear: Vec<(usize, DMatrix<f64>)>,
    mu: DMatrix<f64>,
    curved: Vec<usize>,
    omega: Vec<(usize, usize, DMatrix<f64>, f64)>,
}

impl Second {
    fn new(coords: &[Coord], prior: &Prior) -> Second {
        let (d, p) = (prior.li.nrows(), coords.len());
        let mut t = DMatrix::zeros(d, p);
        let mut omega = Vec::new();
        let mut curved = Vec::new();
        for (a, coord) in coords.iter().enumerate() {
            match coord {
                Coord::Mu(ta, bend) => {
                    t.set_column(a, ta);
                    if *bend {
                        curved.push(a);
                    }
                }
                Coord::Omega(c, _) => {
                    for (b, other) in coords.iter().enumerate() {
                        let Coord::Omega(m, diag) = other else { continue };
                        let delta = (*diag && m == c).then_some(m);
                        let mut quad = c.transpose() * (m + m.transpose()) + c * m;
                        let mut k = -(c * m).trace();
                        if let Some(delta) = delta {
                            quad -= delta;
                            k += delta.trace();
                        }
                        if k != 0.0 || quad.iter().any(|&v| v != 0.0) {
                            omega.push((a, b, quad, k));
                        }
                    }
                }
                Coord::Data { .. } => {}
            }
        }
        let mu = t.transpose() * &prior.precision * &t;
        let fixed = &prior.precision * &t;
        let linear = (coords.iter().enumerate())
            .filter_map(|(a, coord)| match coord {
                Coord::Omega(c, _) => {
                    Some((a, -(prior.li.tr_mul(&((c + c.transpose()) * &prior.li)))))
                }
                _ => None,
            })
            .collect();
        Second { t, fixed, linear, mu, curved, omega }
    }

    /// [`Prior::cross`] of every coordinate of the prior at `eta`, one column each; zero for the
    /// others.
    fn cross(&self, coords: &[Coord], prior: &Prior, eta: &DVector<f64>) -> DMatrix<f64> {
        if prior.shape.is_none() {
            let mut out = self.fixed.clone();
            for (a, m) in &self.linear {
                out.column_mut(*a).gemv(1.0, m, eta, 0.0);
            }
            return out;
        }
        let mut out = DMatrix::zeros(eta.len(), coords.len());
        for (a, coord) in coords.iter().enumerate() {
            if let Some(w) = prior.cross(coord, eta) {
                out.set_column(a, &w);
            }
        }
        out
    }

    /// `U_ab` for `b` of the prior, from the draw's cross derivatives `w` (one column each).
    fn at(&self, prior: &Prior, eta: &DVector<f64>, w: &DMatrix<f64>) -> DMatrix<f64> {
        // Transposed first: the product then runs in the blocked kernel.
        let a = self.t.transpose() * w;
        let mu = match prior.shape {
            None => Cow::Borrowed(&self.mu),
            Some(_) => Cow::Owned(self.t.transpose() * prior.curvature(eta).as_ref() * &self.t),
        };
        let mut u = &a + a.transpose() - mu.as_ref();
        let z = &prior.li * eta;
        // `−(∂²μ/∂x²)'Ω⁻¹η`, which is the score again.
        let gradient = prior.gradient(eta);
        for &k in &self.curved {
            u[(k, k)] += self.t.column(k).dot(&gradient);
        }
        for (i, j, quad, k) in &self.omega {
            let form: f64 = z.iter().zip(quad.column_iter()).map(|(z_j, q)| z_j * q.dot(&z)).sum();
            u[(*i, *j)] += form + k;
        }
        u
    }
}

/// The field `v_a(z) = l_a + B_a (z − m)` of every coordinate, from the slopes `b` (one column
/// each) and curvatures `g` of the scores at the mode.
struct Field {
    mode: DVector<f64>,
    l: DMatrix<f64>,
    b: Vec<DMatrix<f64>>,
    /// The `B_a` under each other.
    stacked: DMatrix<f64>,
}

impl Field {
    fn new(mode: DVector<f64>, c: &DMatrix<f64>, b: &DMatrix<f64>, g: &[DMatrix<f64>]) -> Field {
        let b_a = g.iter().map(|g| c * g * -0.5).collect();
        let mut out = Field { mode, l: -(c * b), b: b_a, stacked: DMatrix::zeros(0, 0) };
        out.stack();
        out
    }

    /// Call after a change of `b`.
    fn stack(&mut self) {
        let d = self.mode.len();
        self.stacked = DMatrix::zeros(d * self.b.len(), d);
        for (a, b) in self.b.iter().enumerate() {
            self.stacked.rows_mut(a * d, d).copy_from(b);
        }
    }

    /// `v(z)`, one column per coordinate.
    fn at(&self, z: &DVector<f64>) -> DMatrix<f64> {
        let w = z - &self.mode;
        let mut v = self.l.clone();
        let bw = &self.stacked * &w;
        v.as_mut_slice().iter_mut().zip(bw.iter()).for_each(|(v, b)| *v += b);
        v
    }
}

/// Batches of a chain's draws: at least this many and at most twice. The mean of the batch means
/// is that of the draws, so the Monte Carlo error is estimated from their series
/// ([`monte_carlo_variance`]); this many leaves each half chain the four values that takes.
const BATCHES: usize = 8;

/// The sums over one half of a subject's draws, and what the regression of each of them on the
/// control variates takes ([`Sums::controlled`]). A draw gives `f`: `S~`, `S`, and the upper
/// triangle of `U_ab + v_a·U_zb − S~_a S_b`, symmetrised, which is all of it that the
/// information reads.
#[derive(Clone)]
struct Sums {
    n: f64,
    /// Of `f`, the control variates `h`, `h h'` and `f h'`.
    f: DVector<f64>,
    h: DVector<f64>,
    hh: DMatrix<f64>,
    fh: DMatrix<f64>,
    /// `h` and `f` of the draws not yet in `hh` and `fh`, which take a block at once.
    pending: (Vec<f64>, Vec<f64>),
    /// The draws, `f` and `h` of each batch of `size` draws; the last one may be short.
    batches: Vec<(f64, DVector<f64>, DVector<f64>)>,
    size: usize,
}

impl Sums {
    fn new(p: usize) -> Sums {
        let m = 2 * p + p * (p + 1) / 2;
        let (f, h) = (DVector::zeros(m), DVector::zeros(0));
        let (hh, fh) = (DMatrix::zeros(0, 0), DMatrix::zeros(0, 0));
        let (pending, batches) = Default::default();
        Sums { n: 0.0, f, h, hh, fh, pending, batches, size: 1 }
    }

    /// One draw, its `q` and its control variates `h`. `data`: per coordinate, whether it
    /// reaches the data; `U_ab` of such a one is complete only in the row of another such, so a
    /// mixed pair takes that orientation.
    fn add(
        &mut self, draw: &Draw, field: &Field, data: &[bool], q: &DMatrix<f64>, h: &DVector<f64>,
    ) {
        let tilde = draw.tilde(field);
        let p = tilde.len();
        let mut f = Vec::with_capacity(self.f.len());
        f.extend_from_slice(tilde.as_slice());
        f.extend_from_slice(draw.score.as_slice());
        let j = |a: usize, b: usize| q[(a, b)] - tilde[a] * draw.score[b];
        for a in 0..p {
            for b in a..p {
                f.push(match (data[a], data[b]) {
                    (true, false) => j(a, b),
                    (false, true) => j(b, a),
                    _ => (j(a, b) + j(b, a)) * 0.5,
                });
            }
        }
        self.n += 1.0;
        if self.batches.last().is_none_or(|b| b.0 == self.size as f64) {
            // All full: neighbours become one.
            if self.batches.len() == 2 * BATCHES {
                let pair = |c: &[(f64, DVector<f64>, DVector<f64>)]| {
                    (c[0].0 + c[1].0, &c[0].1 + &c[1].1, &c[0].2 + &c[1].2)
                };
                self.batches = self.batches.chunks_exact(2).map(pair).collect();
                self.size *= 2;
            }
            self.batches.push((0.0, DVector::zeros(f.len()), DVector::zeros(h.len())));
        }
        if let Some((n, sum, variates)) = self.batches.last_mut() {
            *n += 1.0;
            sum.iter_mut().zip(&f).for_each(|(sum, f)| *sum += f);
            *variates += h;
        }
        self.f.iter_mut().zip(&f).for_each(|(sum, f)| *sum += f);
        if !h.is_empty() {
            if self.h.is_empty() {
                let k = h.len();
                (self.h, self.hh) = (DVector::zeros(k), DMatrix::zeros(k, k));
                self.fh = DMatrix::zeros(f.len(), k);
            }
            self.h += h;
            self.pending.0.extend_from_slice(h.as_slice());
            self.pending.1.extend_from_slice(&f);
        }
    }

    /// Brings `hh` and `fh` up to date.
    fn flush(&mut self) {
        let (h, f) = std::mem::take(&mut self.pending);
        if h.is_empty() {
            return;
        }
        let n = h.len() / self.h.len();
        let h = DMatrix::from_vec(self.h.len(), n, h);
        let ht = h.transpose();
        self.hh.gemm(1.0, &h, &ht, 1.0);
        self.fh.gemm(1.0, &DMatrix::from_vec(self.f.len(), n, f), &ht, 1.0);
    }

    /// The draws and the sum of `f` of all of them and then of each batch, less the control variates, which have mean zero, times the coefficients of
    /// the regression on the `other` half's draws (the zero-variance estimator of Mira, Solgi
    /// and Imparato 2013; coefficients from independent draws leave no bias). The degree of each
    /// quantity's polynomial is the one, none included, whose coefficients leave the least
    /// variance in this half, which they were not fitted to (cross-validation, Stone 1974). A
    /// polynomial that extrapolates, to a draw in the tail that one half has and the other has
    /// not, shows there and nowhere else. `ends`: how many variates the degrees up to each take.
    fn controlled(&self, other: &Sums, ends: &[usize]) -> Vec<(f64, DVector<f64>)> {
        let parts = || {
            let all = std::iter::once((self.n, &self.f, &self.h));
            all.chain(self.batches.iter().map(|b| (b.0, &b.1, &b.2)))
        };
        let mut out: Vec<_> = parts().map(|(n, f, _)| (n, f.clone())).collect();
        let (n, all) = (other.n, self.h.len());
        if all == 0 || other.h.len() != all {
            return out;
        }
        let mean = &other.h / n;
        let f = &other.f / n;
        let mut cov = &other.hh / n - &mean * mean.transpose();
        // In units of each variate's own spread, for the factorisation.
        let unit = DVector::from_fn(all, |a, _| 1.0 / cov[(a, a)].sqrt());
        cov.component_mul_assign(&(&unit * unit.transpose()));
        // The most degrees that leave a residual degree of freedom and factorise.
        let factor = (ends.iter().rev())
            .filter(|&&k| n > k as f64 + 1.0)
            .find_map(|&k| cov.view((0, 0), (k, k)).into_owned().cholesky());
        let Some(factor) = factor.map(|c| c.unpack()) else { return out };
        let most = factor.nrows();
        let Some(inv) = factor.solve_lower_triangular(&DMatrix::identity(most, most)) else {
            return out;
        };
        // `z` with a row per quantity and `LLᵀ` the variates' correlation: `β = L⁻ᵀz`. `held`
        // and `gram` are this half's covariances in the same units, `gram` folded into its
        // upper triangle, so that the variance left by the variates up to the `k`th, less that
        // of `f`, is `Σ_{a≤k} z_a ((z gram)_a − 2 held_a)`.
        let whiten = |fh: &DMatrix<f64>, f_mean: &DVector<f64>, mean: &DVector<f64>| {
            let mut cross = fh.columns(0, most).into_owned();
            cross.ger(-1.0, f_mean, &mean.rows(0, most), 1.0);
            cross.column_iter_mut().enumerate().for_each(|(a, mut column)| column *= unit[a]);
            cross * inv.transpose()
        };
        let mut z = whiten(&(&other.fh / n), &f, &mean);
        let own = &self.h / self.n;
        let held = whiten(&(&self.fh / self.n), &(&self.f / self.n), &own);
        let cov = &self.hh / self.n - &own * own.transpose();
        let units = &unit * unit.transpose();
        let cov = cov.component_mul(&units).view((0, 0), (most, most)).into_owned();
        let mut gram = &inv * cov * inv.transpose();
        gram.fill_lower_triangle(0.0, 1);
        for b in 1..most {
            for a in 0..b {
                gram[(a, b)] *= 2.0;
            }
        }
        let left = &z * gram - held * 2.0;
        for j in 0..f.len() {
            let (mut sum, mut best, mut terms, mut from) = (0.0, 0.0, 0, 0);
            for &end in ends.iter().take_while(|&&k| k <= most) {
                sum += (from..end).map(|a| z[(j, a)] * left[(j, a)]).sum::<f64>();
                from = end;
                if sum < best {
                    (best, terms) = (sum, end);
                }
            }
            // `L` is triangular: with zeros beyond them `β` is that of the leading block.
            z.row_mut(j).columns_mut(terms, most - terms).fill(0.0);
        }
        let back = z * inv;
        if back.iter().all(|v: &f64| v.is_finite()) {
            for ((_, f), (_, _, h)) in out.iter_mut().zip(parts()) {
                f.gemv(-1.0, &back, &unit.component_mul(h).rows(0, most), 1.0);
            }
        }
        out
    }
}

/// Control variates at most, unless the linear ones are more: each costs a draw `2p²`
/// operations and a subject as many numbers. A cost bound only (degree 4 up to 5 effects, 2 up
/// to 14); which of them are used the draws decide.
const CONTROLS: usize = 128;

/// The monomials of the `free` axes up to the highest degree, four at most, with no more than
/// [`CONTROLS`] of them, each as its axes, and how many the degrees up to each take.
fn monomials(free: &[usize]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let (mut all, mut ends) = (Vec::<Vec<usize>>::new(), Vec::new());
    let mut last: Vec<Vec<usize>> = vec![Vec::new()];
    for degree in 1..=4 {
        let next: Vec<Vec<usize>> = (last.iter())
            .flat_map(|m| {
                let from = m.last().copied().unwrap_or(0);
                free.iter().filter(move |&&k| k >= from).map(|&k| [&m[..], &[k]].concat())
            })
            .collect();
        if next.is_empty() || (degree > 1 && all.len() + next.len() > CONTROLS) {
            break;
        }
        all.extend(next.iter().cloned());
        ends.push(all.len());
        last = next;
    }
    (all, ends)
}

/// A draw: the field, the scores and `∇_z U` there.
struct Draw {
    v: DMatrix<f64>,
    score: DVector<f64>,
    gz: DVector<f64>,
}

impl Draw {
    /// `S~ = S + g·v − tr B`.
    fn tilde(&self, field: &Field) -> DVector<f64> {
        let trace = DVector::from_iterator(self.score.len(), field.b.iter().map(|b| b.trace()));
        &self.score + self.v.tr_mul(&self.gz) - trace
    }
}

/// What a subject's draws are weighed with, fixed before them.
struct Local {
    coords: Vec<Coord>,
    prior: Prior,
    second: Second,
    field: Field,
    /// The monomials behind the control variates, over the axes with no jump, how many the
    /// degrees up to each take, and the unit of each axis: its spread at the mode.
    powers: Vec<Vec<usize>>,
    ends: Vec<usize>,
    unit: Vec<f64>,
    /// A root of the inverse Hessian at the mode.
    root: DMatrix<f64>,
    /// The free coordinates, then the subject's random effects.
    dirs: Vec<(Option<usize>, Vec<f64>)>,
    /// Typical values of an effect whose closed form did not verify.
    refused: Vec<usize>,
}

impl Local {
    /// The control variates at the draw `z`, where `∇U = gz`: `Δm − ∇m·∇U` for each monomial
    /// `m`, whose mean under `e^{−U}` is zero, by parts (Assaraf and Caffarel 1999).
    fn controls(&self, z: &DVector<f64>, gz: &DVector<f64>) -> DVector<f64> {
        let u: Vec<f64> =
            (0..z.len()).map(|k| (z[k] - self.field.mode[k]) / self.unit[k]).collect();
        DVector::from_iterator(
            self.powers.len(),
            self.powers.iter().map(|m| {
                // `m` without the factors at positions `a` and `b`.
                let without = |a: usize, b: usize| {
                    let rest = m.iter().enumerate().filter(|&(c, _)| c != a && c != b);
                    rest.map(|(_, &k)| u[k]).product::<f64>()
                };
                let mut h = 0.0;
                for (a, &k) in m.iter().enumerate() {
                    h -= without(a, a) * gz[k] / self.unit[k];
                    for b in (0..m.len()).filter(|&b| b != a && m[b] == k) {
                        h += without(a, b) / (self.unit[k] * self.unit[k]);
                    }
                }
                h
            }),
        )
    }

    /// The coordinates that reach the data.
    fn data(&self) -> Vec<usize> {
        let data = |a: &usize| matches!(self.coords[*a], Coord::Data { .. });
        (0..self.coords.len()).filter(data).collect()
    }

    /// `q_aa` of a lone residual scale `a`, without a second derivative; `false` for any
    /// other coordinate.
    fn lone(&self, a: usize, draw: &Draw, q: &mut DMatrix<f64>) -> bool {
        let Coord::Data { scales: Some(n), .. } = self.coords[a] else { return false };
        let shift = draw.tilde(&self.field)[a] - draw.score[a];
        q[(a, a)] = 2.0 * (n - draw.score[a]) + shift * draw.score[a];
        true
    }

    /// `U_ab + v_a·U_zb` for every `b` of the prior, from their `∂²U/∂z∂x` ([`Second::cross`]);
    /// the other columns are zero.
    fn prior_pairs(
        &self, z: &DVector<f64>, v: &DMatrix<f64>, cross: &DMatrix<f64>,
    ) -> DMatrix<f64> {
        self.second.at(&self.prior, z, cross) + v.transpose() * cross
    }

    /// `∂U/∂x` of each coordinate of the prior at `z`, from `cross` there; zero for the others,
    /// which take theirs from the data.
    fn prior_scores(&self, z: &DVector<f64>, cross: &DMatrix<f64>) -> DVector<f64> {
        DVector::from_fn(self.coords.len(), |a, _| match (&self.coords[a], &self.prior.shape) {
            (Coord::Mu(..), None) => z.dot(&cross.column(a)),
            (Coord::Omega(m, _), None) => m.trace() + 0.5 * z.dot(&cross.column(a)),
            (c, _) => self.prior.score(c, z).unwrap_or(0.0),
        })
    }
}

/// The symmetric matrix of a subject from `j`, where a pair of a data and another coordinate
/// takes the row of the data one ([`Sums::add`]). `data[a]`: the coordinate reaches the data,
/// which also orients the terms of a mixture's class probabilities.
fn orient(data: &[bool], j: DMatrix<f64>) -> DMatrix<f64> {
    let p = data.len();
    let j = DMatrix::from_fn(p, p, |a, b| if data[b] && !data[a] { j[(b, a)] } else { j[(a, b)] });
    (&j + j.transpose()) * 0.5
}

/// A subject's score in its two halves and its information.
fn estimates(data: &[bool], h: &[Moments; 2]) -> ([DVector<f64>; 2], DMatrix<f64>) {
    // `E S E S'` from the two halves of the chain: no bias from the autocorrelation within one.
    let product = &h[0].s * h[1].s.transpose();
    let info = orient(data, (&h[0].j + &h[1].j) * 0.5 + (&product + product.transpose()) * 0.5);
    ([h[0].s.clone(), h[1].s.clone()], info)
}

/// What each batch of draws says a subject's information and score are: the information is
/// `J + g g'` to first order in the batch's score, at the score `g` of all draws.
fn per_batch(
    data: &[bool], g: &DVector<f64>, batches: &[(f64, Moments)],
) -> Vec<(DMatrix<f64>, DVector<f64>)> {
    (batches.iter())
        .map(|(_, m)| {
            let product = &m.s * g.transpose();
            (orient(data, &m.j + &product + product.transpose()), m.s.clone())
        })
        .collect()
}

/// The Monte Carlo variance of the mean of `x`, the batches of one chain and then as many of the
/// other: their variance over their effective number, from the autocorrelations of the chains
/// split in halves (Geyer's 1992 initial monotone sequence over several chains, Vehtari et al.
/// 2021; `posterior::mcse_mean`). Halves that disagree count as correlation, so a chain that
/// moves slowly shows where the spread of a few batches does not.
fn monte_carlo_variance(x: &[f64]) -> f64 {
    let (a, b) = x.split_at(x.len() / 2);
    let half = a.len() / 2;
    let halves = [a, b].map(|c| [c[..half].to_vec(), c[c.len() - half..].to_vec()]).concat();
    sample_var(x) / effective_sample_size(&halves)
}

/// Draws per chain of each subject for the next look. `errors`: per quantity, the Monte Carlo
/// variance each subject gives it and its bias, both in units of the `target`. For a quantity
/// beyond the target, the fewest draws that reach it go to each subject as `√(variance per
/// draw)` (Neyman 1934), where the variance per draw is `draws · variance`. A subject takes the
/// most any quantity asks of it, at most twice what it has before the next look, and `cap`.
fn allocate(draws: &[usize], errors: &[(Vec<f64>, f64)], target: f64, cap: usize) -> Vec<usize> {
    let mut next = draws.to_vec();
    for (parts, bias) in errors {
        let var: f64 = parts.iter().sum();
        let over = (var.sqrt() + bias) / target;
        if over <= 1.0 {
            continue;
        }
        let spread: Vec<f64> =
            parts.iter().zip(draws).map(|(v, &n)| (v * n as f64).sqrt()).collect();
        let total: f64 = spread.iter().sum();
        // The variance and the bias fall as one over the draws, at least.
        let scale = total * over * over / var;
        for ((next, &n), s) in next.iter_mut().zip(draws).zip(spread) {
            *next = (*next).max(((s * scale).ceil() as usize).min(2 * n).min(cap));
        }
    }
    next
}

/// `E S~` and `E q − E S~ S'` of a subject in the free coordinates of the fit, over its classes.
struct Moments {
    s: DVector<f64>,
    j: DMatrix<f64>,
}

impl Moments {
    /// Adds a class of posterior probability `w`, from the sum `f` over `n` draws ([`Sums`]):
    /// `to` places its coordinates, `pi` and `d2pi` are the derivatives of `−ln p(class)`.
    fn add(
        &mut self, f: &DVector<f64>, n: f64, w: f64, to: &[usize], pi: &DVector<f64>,
        d2pi: &DMatrix<f64>,
    ) {
        let (p, q) = (self.s.len(), to.len());
        let place = |v: &[f64]| {
            let mut out = DVector::zeros(p);
            for (k, &a) in to.iter().enumerate() {
                out[a] += v[k] / n;
            }
            out
        };
        let (tilde, plain) = (place(&f.as_slice()[..q]), place(&f.as_slice()[q..2 * q]));
        let mut upper = f.as_slice()[2 * q..].iter();
        for (k, &a) in to.iter().enumerate() {
            for (l, &b) in to.iter().enumerate().skip(k) {
                let v = upper.next().map_or(0.0, |v| w * v / n);
                self.j[(a, b)] += v;
                if l != k {
                    self.j[(b, a)] += v;
                }
            }
        }
        self.j.ger(-w, &tilde, pi, 1.0);
        self.j.ger(-w, pi, &(&plain + pi), 1.0);
        self.s += (tilde + pi) * w;
        self.j += d2pi * w;
    }
}

/// Importance draws for a class's `ln ∫ e^{−U}`, half from the normal at the mode and half
/// from the effects' own distribution (a defensive mixture, Hesterberg 1995): a weight is then
/// at most twice the likelihood of the data, and the variance at most twice that of the better
/// half alone (Owen & Zhou 2000). Half and half is the choice that keeps that factor smallest.
struct Weights {
    rng: StdRng,
    logs: Vec<f64>,
}

struct Subj<'a> {
    /// Two independent chains.
    chains: [Sampler<'a>; 2],
    local: Local,
    /// The sums of each chain.
    halves: [Sums; 2],
    /// `ln ∫ e^{−U}` in its class, per half; 0 without a mixture.
    ln_m: [f64; 2],
    weights: Option<[Weights; 2]>,
    /// Per coordinate of its class, whether it reaches the data in any class.
    data: Vec<bool>,
    /// Its class and the derivatives of `−ln p(class)`.
    class: usize,
    pi: DVector<f64>,
    d2pi: DMatrix<f64>,
}

struct Problem<'a> {
    model: &'a CompiledModel,
    template: &'a ModelParameters,
    population: &'a Population,
    params: &'a ModelParameters,
    pt: PackedPoint<'a>,
    free: Vec<usize>,
    /// `2σ`.
    doubled: Vec<f64>,
    /// Whether any derivative was taken by differences.
    differenced: AtomicBool,
}

impl Problem<'_> {
    /// A subject's prior at `d` effects, `[η, κ blocks]` (a block per occasion, or per group
    /// of each nested level), and what each free coordinate is to it.
    #[allow(clippy::type_complexity)]
    fn local_prior(&self, i: usize, d: usize) -> Option<(Vec<Coord>, Vec<Typical>, Prior)> {
        let (model, params, template) = (self.model, &self.params, self.template);
        let (n_eta, n_kappa) = (model.n_eta, model.n_kappa);
        let seg = packed_segments(template);
        let iov = params.omega_iov.as_ref();
        let blocks = levels::kappa_blocks(model, &self.population.subjects[i], d);
        let mut l = DMatrix::zeros(d, d);
        l.view_mut((0, 0), (n_eta, n_eta)).copy_from(&params.omega.chol);
        for (ks, at) in &blocks {
            let chol = &iov?.chol;
            for (r, &kr) in ks.iter().enumerate() {
                for (c, &kc) in ks.iter().enumerate() {
                    l[(at + r, at + c)] = chol[(kr, kc)];
                }
            }
        }
        let li = l.solve_lower_triangular(&DMatrix::identity(d, d))?;
        let precision = li.tr_mul(&li);
        let bsv = [((0..n_eta).collect(), 0)];
        let entry = |a: usize| {
            let find = |start: usize, n: usize, diagonal: bool, at: &[(Vec<usize>, usize)]| {
                let (r, c) = lower_tri_iter(n, diagonal).nth(a.checked_sub(start)?)?;
                let mut e = DMatrix::zeros(d, d);
                for (ks, k) in at {
                    let place = |x| ks.iter().position(|&y| y == x).map(|p| k + p);
                    if let (Some(i), Some(j)) = (place(r), place(c)) {
                        e[(i, j)] = if r == c { l[(i, j)] } else { 1.0 };
                    }
                }
                Some(Coord::Omega(&li * e, r == c))
            };
            let iov_start = seg.theta + seg.omega + seg.sigma;
            find(seg.theta, n_eta, params.omega.diagonal, &bsv)
                .filter(|_| a < seg.theta + seg.omega)
                .or_else(|| {
                    find(iov_start, n_kappa, iov?.diagonal, &blocks)
                        .filter(|_| a >= iov_start && a < iov_start + seg.iov)
                })
        };
        let mut typical = Vec::new();
        let coords = (self.free.iter().enumerate())
            .map(|(k, &a)| {
                if let Some(omega) = entry(a) {
                    return omega;
                }
                if a >= seg.theta {
                    let sigma = a < seg.theta + seg.omega + seg.sigma && a >= seg.theta + seg.omega;
                    return Coord::Data { sigma, scales: None };
                }
                // The effects whose typical value reads this theta.
                let name = &model.theta_names[a];
                // An effect that anything reads beside its typical value gives no closed form
                // (#3842): the theta then takes the path of a data parameter.
                let reads = |eta: &String| {
                    closed_form_mu_ref(model, eta).is_some_and(|mu| &mu.theta_name == name)
                        || (!model.indiv_param_partials.beside_phi().contains(eta)
                            && (model.covariate_mu_refs.iter())
                                .any(|c| &c.eta_name == eta && c.theta_names.contains(name)))
                };
                let etas: Vec<usize> = (0..n_eta).filter(|&j| reads(&model.eta_names[j])).collect();
                if etas.is_empty() {
                    // The parser finds no mu reference through a distribution's map: try each
                    // such effect, the values decide.
                    let mapped = model.eta_densities.iter().flat_map(|d| d.etas().iter());
                    typical.extend(mapped.map(|&j| (k, vec![j], false)));
                } else {
                    typical.push((k, etas, true));
                }
                Coord::Data { sigma: false, scales: None }
            })
            .collect();
        let groups = layout_groups(model, &blocks);
        let shape = (!groups.is_empty()).then(|| (groups, params.theta.clone()));
        Some((coords, typical, Prior { li, precision, shape }))
    }

    /// A subject's coordinates and field at its mode. A coordinate keeps its closed form only
    /// where `U_a` agrees with it at the mode and beside it: the data do not read it then.
    fn local(&self, i: usize, mode: DVector<f64>) -> Option<Local> {
        let d = mode.len();
        let p = self.free.len();
        let subject = &self.population.subjects[i];
        let (closed, typical, prior) = self.local_prior(i, d)?;
        let unit = |k: usize| (None, (0..d).map(|j| f64::from(j == k)).collect());
        let dirs: Vec<(Option<usize>, Vec<f64>)> =
            self.free.iter().map(|&a| (Some(a), vec![0.0; d])).chain((0..d).map(unit)).collect();
        let joint = |z: &DVector<f64>, second| self.derivatives(i, z, &dirs, second);
        let (g, h) = joint(&mode, true)?;
        let h = h?;
        let hz = h.view((p, p), (d, d)).into_owned();
        // Not positive definite: the prior's covariance, the mean is exact for any field.
        let c = hz
            .clone()
            .cholesky()
            .map_or_else(|| prior.precision.clone().try_inverse(), |chol| Some(chol.inverse()))?;
        // The mode, and points beside it for what has to hold away from it too.
        let sd = DVector::from_fn(d, |k, _| c[(k, k)].max(0.0).sqrt());
        let most = typical.iter().map(|t| t.1.len()).max().unwrap_or(1);
        let mut at = vec![(mode.clone(), g.clone())];
        for point in 0..=most {
            let z = match point {
                0 => &mode + &sd,
                1 => &mode - &sd,
                k => {
                    let mut z = mode.clone();
                    z[(k - 2) % d] += sd[(k - 2) % d];
                    z
                }
            };
            let g = joint(&z, false)?.0;
            at.push((z, g));
        }
        // Agreement to the noise of the derivatives. A closed form that passes is wrong by at
        // most this relative amount; one that fails takes the data path, which is exact too.
        // A second difference at the step `ε^¼` is off by `√ε |U|` from rounding alone.
        let noise = match self.differenced.load(Ordering::Relaxed) {
            true => f64::EPSILON.sqrt() * (1.0 + self.nll(i, &mode).abs()),
            false => 0.0,
        };
        let near = |a: f64, b: f64| (a - b).abs() <= noise.max(1e-7) * (1.0 + b.abs());
        let mut coords: Vec<Coord> = closed;
        let mut refused = Vec::new();
        for (a, coord) in coords.iter_mut().enumerate() {
            match coord {
                Coord::Data { sigma: true, scales } => {
                    let n = subject.obs_times.len() as f64;
                    *scales = near(h[(a, a)], 2.0 * (n - g[a])).then_some(n);
                }
                Coord::Omega(..) => {
                    let agrees = at
                        .iter()
                        .all(|(z, g)| prior.score(coord, z).is_some_and(|s| near(g[a], s)));
                    if !agrees {
                        *coord = Coord::Data { sigma: false, scales: None };
                    }
                }
                _ => {}
            }
        }
        // A theta of a typical value keeps its closed form where the data do not read it at
        // fixed `φ = η + μ(x)`: then `U_a = Σ_k ∂μ_k/∂x_a · ∂U_data/∂η_k` at every point,
        // which also gives `∂μ`, and the Hessian has the prior's own second derivative.
        for (a, etas, by_parser) in &typical {
            let (a, m) = (*a, etas.len());
            if matches!(coords[a], Coord::Mu(..)) {
                continue;
            }
            let data_g = DMatrix::from_fn(at.len(), m, |n, j| {
                let (z, g) = &at[n];
                g[p + etas[j]] - prior.gradient(z)[etas[j]]
            });
            let u_a = DVector::from_fn(at.len(), |n, _| at[n].1[a]);
            let svd = data_g.clone().svd(true, true);
            // The usual numerical rank (Golub & Van Loan); the result is checked below.
            let rank = f64::EPSILON * at.len().max(m) as f64 * svd.singular_values.max();
            let dmu = svd.solve(&u_a, rank).ok().filter(|dmu| {
                let r = &data_g * dmu - &u_a;
                r.iter().zip(u_a.iter()).all(|(r, &u)| near(u + r, u))
            });
            let Some(dmu) = dmu else {
                refused.extend(by_parser.then_some(a));
                continue;
            };
            let mut t = DVector::zeros(d);
            for (j, &k) in etas.iter().enumerate() {
                t[k] = -dmu[j];
            }
            // `U_aa` at fixed `φ`: along `(e_a, t)`.
            let found = h[(a, a)]
                + 2.0 * (0..d).map(|k| h[(a, p + k)] * t[k]).sum::<f64>()
                + t.dot(&(&hz * &t));
            let flat = t.dot(&(prior.curvature(&mode).as_ref() * &t));
            let score = t.dot(&prior.gradient(&mode));
            // A curved `μ(x)` adds `∇_η U · ∂²η/∂x² = t·∇_η U`, zero at an exact mode only.
            let curved = found + (0..d).map(|k| t[k] * g[p + k]).sum::<f64>();
            let bend = [(false, found, flat), (true, curved, flat + score)];
            match bend.iter().find(|(_, got, want)| near(*got, *want)) {
                Some(&(bend, ..)) => coords[a] = Coord::Mu(t, bend),
                None => refused.extend(by_parser.then_some(a)),
            }
        }
        let mut b = DMatrix::zeros(d, p);
        let mut curve = vec![DMatrix::zeros(d, d); p];
        for (a, coord) in coords.iter().enumerate() {
            match prior.cross(coord, &mode) {
                Some(cross) => b.set_column(a, &cross),
                None => b.column_mut(a).copy_from(&h.view((p, a), (d, 1))),
            }
            match coord {
                Coord::Omega(m, _) => {
                    let m = m + m.transpose();
                    curve[a] = -(prior.li.transpose() * m * &prior.li);
                }
                // A residual SD scales the data's part of `U` by its inverse square.
                Coord::Data { sigma: true, .. } => curve[a] = (&hz - &prior.precision) * -2.0,
                _ => {}
            }
        }
        let mut field = Field::new(mode, &c, &b, &curve);
        // Integration by parts needs a likelihood that is continuous along the effect.
        for (k, _) in (self.jumps(i, d).iter().enumerate()).filter(|(_, &j)| j) {
            field.l.row_mut(k).fill(0.0);
            field.b.iter_mut().for_each(|b| b.row_mut(k).fill(0.0));
        }
        field.stack();
        let second = Second::new(&coords, &prior);
        let root = c.clone().cholesky()?.l();
        refused.retain(|&a| matches!(coords[a], Coord::Data { .. }));
        // By parts needs no jump along a variate's axes.
        let smooth: Vec<usize> = (self.jumps(i, d).iter().enumerate())
            .filter(|(_, &jumps)| !jumps)
            .map(|(k, _)| k)
            .collect();
        let (powers, ends) = monomials(&smooth);
        let unit = (0..d).map(|k| root.row(k).norm()).collect();
        Some(Local { coords, prior, second, field, powers, ends, unit, root, dirs, refused })
    }

    /// The scores of the data coordinates, and their rows of `q`: the second derivative along
    /// `(v_a, e_a)` and `e_b`. A lone residual scale needs none: by parts `E[v_a·U_za] = E[(S~_a − S_a) S_a]`,
    /// which leaves plain Louis for its own entry. `b` runs over the data coordinates and,
    /// where the effects have another distribution than the normal, over all: a data
    /// coordinate then reaches the prior, so its pair with a typical value is not zero.
    fn data_pairs(
        &self, i: usize, local: &Local, z: &DVector<f64>, draw: &mut Draw, q: &mut DMatrix<f64>,
    ) -> Option<()> {
        let data = local.data();
        match data[..] {
            [] => return Some(()),
            [a] if local.lone(a, draw, q) => return Some(()),
            _ => {}
        }
        let columns: Vec<usize> = match local.prior.shape {
            Some(_) => (0..local.coords.len()).collect(),
            None => data.clone(),
        };
        let rows =
            (data.iter()).map(|&a| (local.dirs[a].0, draw.v.column(a).iter().copied().collect()));
        // A typical value is held at a fixed `φ`: its direction moves the effects by `t`.
        let cols = (columns.iter())
            .map(|&b| (local.dirs[b].0, local.second.t.column(b).iter().copied().collect()));
        let dirs: Vec<_> = rows.chain(cols).collect();
        let (g, h) = self.derivatives(i, z, &dirs, true)?;
        let h = h?;
        for (j, &a) in data.iter().enumerate() {
            // Along `(v_a, e_a)`.
            draw.score[a] = g[j] - draw.v.column(a).dot(&draw.gz);
            for (k, &b) in columns.iter().enumerate() {
                q[(a, b)] = h[(j, data.len() + k)];
            }
        }
        Some(())
    }

    /// `U`'s gradient, and with `second` its Hessian, along `dirs` at `z` by the adjoint,
    /// which takes the effects per occasion cell and answers on the axes of `z`.
    #[allow(clippy::type_complexity)]
    fn derivatives(
        &self, i: usize, z: &DVector<f64>, dirs: &[(Option<usize>, Vec<f64>)], second: bool,
    ) -> Option<(Vec<f64>, Option<DMatrix<f64>>)> {
        let subject = &self.population.subjects[i];
        let cells = levels::stacked(self.model, subject, z.as_slice());
        let exact = (!crate::types::GradientMethod::forced_fd(self.model))
            .then(|| subject_joint_derivatives(self.model, subject, &self.pt, &cells, dirs, second))
            .flatten();
        exact.or_else(|| {
            self.differenced.store(true, Ordering::Relaxed);
            self.differences(i, z, dirs, second)
        })
    }

    /// [`Self::derivatives`] by central differences of `U`, where there are no exact ones
    /// (`gradient = fd`, a model outside their scope, or a compiled plan that failed). The
    /// step is `ε^¼`, the best for a second difference.
    #[allow(clippy::type_complexity)]
    fn differences(
        &self, i: usize, z: &DVector<f64>, dirs: &[(Option<usize>, Vec<f64>)], second: bool,
    ) -> Option<(Vec<f64>, Option<DMatrix<f64>>)> {
        let subject = &self.population.subjects[i];
        let x = pack_params(self.params);
        // `U` a step along each of `steps`: a direction and its signed length.
        let at = |steps: &[(usize, f64)]| {
            let (mut x, mut z) = (x.clone(), z.clone());
            for &(j, h) in steps {
                let (a, v) = &dirs[j];
                if let Some(a) = a {
                    x[*a] += h;
                }
                z.iter_mut().zip(v).for_each(|(z, v)| *z += h * v);
            }
            nll(self.model, subject, &unpack_params(&x, self.template), &z)
        };
        let step: Vec<f64> = (dirs.iter())
            .map(|(_, v)| {
                let length = v.iter().fold(1.0f64, |m, v| m.max(v.abs()));
                f64::EPSILON.sqrt().sqrt() / length
            })
            .collect();
        let g: Vec<f64> = (step.iter().enumerate())
            .map(|(j, &h)| (at(&[(j, h)]) - at(&[(j, -h)])) / (2.0 * h))
            .collect();
        let hessian = second.then(|| {
            let mut out = DMatrix::zeros(dirs.len(), dirs.len());
            for (j, &a) in step.iter().enumerate() {
                for (k, &b) in step.iter().enumerate().take(j + 1) {
                    let d = at(&[(j, a), (k, b)]) - at(&[(j, a), (k, -b)]) - at(&[(j, -a), (k, b)])
                        + at(&[(j, -a), (k, -b)]);
                    out[(j, k)] = d / (4.0 * a * b);
                    out[(k, j)] = out[(j, k)];
                }
            }
            out
        });
        let finite = g.iter().all(|v| v.is_finite())
            && hessian.iter().all(|h| h.iter().all(|v| v.is_finite()));
        finite.then_some((g, hessian))
    }

    /// `∇_z U` and the scores at `z` by the adjoint.
    fn scores(
        &self, i: usize, local: &Local, z: &DVector<f64>,
    ) -> Option<(DVector<f64>, DVector<f64>)> {
        let (p, d) = (self.free.len(), z.len());
        let (g, _) = self.derivatives(i, z, &local.dirs, false)?;
        let gz = DVector::from_column_slice(&g[p..p + d]);
        let score = DVector::from_fn(p, |a, _| match &local.coords[a] {
            Coord::Mu(t, _) => g[a] + t.dot(&gz),
            _ => g[a],
        });
        Some((gz, score))
    }

    /// Adds the draw `z` to `sums`. Without `scores` from [`Self::scores`], the prior's are in
    /// closed form, a `lone` residual scale's is given and the other data coordinates' come
    /// with their second derivatives ([`Self::data_pairs`]).
    #[allow(clippy::too_many_arguments)]
    fn weigh(
        &self, i: usize, local: &Local, data: &[bool], z: &DVector<f64>, gz: DVector<f64>,
        scores: Option<DVector<f64>>, lone: Option<(usize, f64)>, sums: &mut Sums,
    ) -> Option<()> {
        let cross = local.second.cross(&local.coords, &local.prior, z);
        let score = scores.unwrap_or_else(|| {
            let mut score = local.prior_scores(z, &cross);
            if let Some((a, value)) = lone {
                score[a] = value;
            }
            score
        });
        let mut draw = Draw { v: local.field.at(z), score, gz };
        let mut q = local.prior_pairs(z, &draw.v, &cross);
        self.data_pairs(i, local, z, &mut draw, &mut q)?;
        sums.add(&draw, &local.field, data, &q, &local.controls(z, &draw.gz));
        Some(())
    }

    /// Per axis of `z` of length `d`, whether a jump of subject `i`'s likelihood can lie on it.
    fn jumps(&self, i: usize, d: usize) -> Vec<bool> {
        let (model, subject) = (self.model, &self.population.subjects[i]);
        let flags = model.jump_axes(subject);
        let kappas = levels::kappa_blocks(model, subject, d);
        let mut out = flags[..model.n_eta].to_vec();
        out.extend(kappas.iter().flat_map(|(ks, _)| ks.iter().map(|&k| flags[model.n_eta + k])));
        out
    }

    /// `U` of subject `i` at its effects `z`.
    fn nll(&self, i: usize, z: &DVector<f64>) -> f64 {
        nll(self.model, &self.population.subjects[i], self.params, z)
    }

    /// Subject `i`'s posterior as the `ferx` set sees it, and its `Local` at the lowest mode. The
    /// modes are the one the fit left (`eta`, `kappa`) and those of the searches a jump fit of
    /// this length makes, at iterations 1, 2, 4, …: the first from the prior's centre, each later
    /// one from a draw of the prior.
    fn start(
        &self, i: usize, eta: &DVector<f64>, kappa: Option<&Vec<DVector<f64>>>,
        fit: Option<&Posterior>, sampling: &FitOptions,
    ) -> Option<(Local, Option<Posterior>)> {
        let (model, subject, params) = (self.model, &self.population.subjects[i], self.params);
        let stacked = stacked_mode(model, subject, eta, kappa)?.into_owned();
        let warm = levels::compact(model, subject, stacked);
        let schedule = crate::estimation::inner_optimizer::cacheable_schedule(model, subject);
        let schedule = schedule.as_ref();
        let set = sampling.saem_kernel;
        // A density with a positive edge keeps the walk, as in the fit.
        let mut at = (edge_kind(model).is_none())
            .then(|| served(model, subject, params, &warm, fit, set, schedule, sampling))
            .flatten();
        let seed = sampling.saem_seed.unwrap_or(12345);
        let mut rng = StdRng::seed_from_u64(crate::rng::stream_seed(seed, &[SEARCH_TAG, i as u64]));
        let mut k = 2;
        while k <= sampling.saem_n_exploration + sampling.saem_n_convergence {
            let from = (0..warm.len()).map(|_| rng.sample::<f64, _>(StandardNormal)).collect();
            at = at.map(|p| p.modes(Some(from), model, subject, params, schedule, sampling));
            k *= 2;
        }
        let mode = at.as_ref().map_or(warm, |p| p.mode.clone());
        Some((self.local(i, DVector::from_vec(mode))?, at))
    }

    /// Adds draws to `w` until it has `n`, and returns `ln ∫ e^{−U}`.
    fn weight_draws(&self, i: usize, local: &Local, w: &mut Weights, n: usize) -> f64 {
        let d = local.field.mode.len();
        let half_ln_tau = 0.5 * std::f64::consts::TAU.pln();
        let precision = &local.prior.precision;
        let prior_root = precision.clone().cholesky().map(|c| c.l());
        let Some(prior_root) = prior_root else { return f64::NAN };
        let ln_det = |m: &DMatrix<f64>| m.diagonal().iter().map(|v| v.pln()).sum::<f64>();
        while w.logs.len() < n {
            for from_prior in [false, true] {
                let xi = DVector::from_fn(d, |_, _| w.rng.sample::<f64, _>(StandardNormal));
                let z = if from_prior {
                    match prior_root.tr_solve_lower_triangular(&xi) {
                        Some(z) => z,
                        None => return f64::NAN,
                    }
                } else {
                    &local.field.mode + &local.root * &xi
                };
                let Some(a) = local.root.solve_lower_triangular(&(&z - &local.field.mode)) else {
                    return f64::NAN;
                };
                let at_mode = -0.5 * a.norm_squared() - ln_det(&local.root);
                let at_prior = -0.5 * z.dot(&(precision * &z)) + ln_det(&prior_root);
                let q = ln_sum([at_mode, at_prior].into_iter())
                    - std::f64::consts::LN_2
                    - d as f64 * half_ln_tau;
                let lw = -self.nll(i, &z) - q;
                w.logs.push(if lw.is_finite() { lw } else { f64::NEG_INFINITY });
            }
        }
        ln_sum(w.logs.iter().copied()) - (w.logs.len() as f64).pln()
    }

    /// Brings subject `i` to `draws` draws per chain.
    fn draw(&self, i: usize, s: &mut Subj<'_>, draws: usize) -> Option<()> {
        if let Some(weights) = s.weights.as_mut() {
            for (ln_m, w) in s.ln_m.iter_mut().zip(weights) {
                *ln_m = self.weight_draws(i, &s.local, w, draws);
            }
        }
        // The one data coordinate, where it is a residual scale: its score needs `e'e` only.
        let lone = match s.local.data()[..] {
            [a] => match s.local.coords[a] {
                Coord::Data { scales: Some(n), .. } => Some((a, n)),
                _ => None,
            },
            _ => None,
        };
        for (chain, sums) in s.chains.iter_mut().zip(&mut s.halves) {
            while sums.n < draws as f64 {
                let subject = &self.population.subjects[i];
                let z = DVector::from_vec(levels::compact(self.model, subject, chain.draw()));
                // The transition that made the draw has `∂U/∂z`; the walk has none.
                let (gz, scores, lone) = match chain.gradient() {
                    Some(gz) => {
                        let gz = DVector::from_column_slice(gz);
                        // `e'e` from the data term at `σ` and at `2σ`.
                        let lone = lone.and_then(|(a, n)| {
                            let (at, doubled) = chain.data_at(&self.doubled)?;
                            let ln2 = std::f64::consts::LN_2;
                            Some((a, n - 8.0 / 3.0 * (at - doubled + n * ln2)))
                        });
                        (gz, None, lone)
                    }
                    None => {
                        let (gz, score) = self.scores(i, &s.local, &z)?;
                        (gz, Some(score), None)
                    }
                };
                self.weigh(i, &s.local, &s.data, &z, gz, scores, lone, sums)?;
            }
            sums.flush();
        }
        Some(())
    }
}

/// The packed coordinates SAEM estimates: not the held ones, and not a `block_sigma`
/// correlation, packed last, which it keeps as declared (#847).
fn estimated(template: &ModelParameters) -> Vec<usize> {
    let PackedStart { fixed, .. } = pack_with_bounds(template);
    (0..rho_packed_start(template)).filter(|&i| !fixed[i]).collect()
}

/// Each mixture class's parameters and packed vector, or the one vector.
fn classes_of(x_hat: &[f64], params: &ModelParameters) -> Vec<(ModelParameters, Vec<f64>)> {
    match params.mixture.as_ref() {
        Some(mp) => (0..mp.omega.len())
            .map(|c| {
                let cp = class_params(params, c);
                let x = pack_params(&cp);
                (cp, x)
            })
            .collect(),
        None => vec![(params.clone(), x_hat.to_vec())],
    }
}

/// What a pass over the subjects' posteriors runs on: a problem per class, where each of its
/// free coordinates is among the fit's, every subject's state in every class and, of a
/// mixture, its `ln p(class)`.
struct Setup<'a> {
    problems: Vec<Problem<'a>>,
    places: Vec<Vec<usize>>,
    subjects: Vec<Vec<Mutex<Subj<'a>>>>,
    lnp: Vec<Vec<f64>>,
}

/// Each class's posterior probability from `ln p(class)` and `ln ∫ e^{−U}` in it.
fn posterior(joint: impl Iterator<Item = f64> + Clone) -> Vec<f64> {
    let total = ln_sum(joint.clone());
    joint.map(|v| (v - total).pexp()).collect()
}

/// `Err`: why this model is not served, with nothing computed.
#[allow(clippy::too_many_arguments)]
fn setup<'a>(
    template: &'a ModelParameters, model: &'a CompiledModel, population: &'a Population,
    params: &ModelParameters, classes: &'a [(ModelParameters, Vec<f64>)], free: &[usize],
    eta_hats: &[DVector<f64>], kappas: &[Vec<DVector<f64>>], fit_modes: &[Option<Posterior>],
    sampling: &'a FitOptions,
) -> Result<Setup<'a>, String> {
    if eta_hats.len() != population.subjects.len() {
        return Err("no mode for every subject".into());
    }
    let (n, p) = (pack_params(template).len(), free.len());
    let n_subjects = population.subjects.len();
    // A mixture is a latent class beside the effects: each class is a problem of its own, in its
    // own coordinates, each of which is one of the fit's.
    let mixture = model.mixture.as_ref().zip(params.mixture.as_ref());
    let guard = |c: usize| mixture.is_some().then(|| MixtureClassGuard::enter(c + 1));
    let mut problems = Vec::with_capacity(classes.len());
    let mut places: Vec<Vec<usize>> = Vec::with_capacity(classes.len());
    for (c, (cp, x)) in classes.iter().enumerate() {
        let route = match mixture {
            Some((_, mp)) => class_route(c, params, mp),
            None => (0..n).map(Some).collect(),
        };
        let (own, to): (Vec<usize>, Vec<usize>) = (route.iter().enumerate())
            .filter_map(|(k, &d)| Some((k, free.iter().position(|&f| Some(f) == d)?)))
            .unzip();
        let template = if mixture.is_some() { cp } else { template };
        let pt = PackedPoint::new(template, x).ok_or("a parameter vector of another shape")?;
        let doubled = cp.sigma.values.iter().map(|s| 2.0 * s).collect();
        let differenced = AtomicBool::new(false);
        problems.push(Problem {
            model,
            template,
            population,
            params: cp,
            pt,
            free: own,
            doubled,
            differenced,
        });
        places.push(to);
    }
    // The subjects' modes in each class.
    let modes = mixture.map(|_| {
        let tight = FitOptions {
            inner_tol: sampling.effective_cov_inner_tol(model.uses_closed_form_ltbs_inner()),
            ..sampling.clone()
        };
        mixture_ofv_cached(model, population, params, &tight, None, None)
    });

    let seed = sampling.saem_seed.unwrap_or(12345);
    #[allow(clippy::type_complexity)]
    let subjects: Vec<Option<(Vec<Mutex<Subj>>, Vec<f64>)>> = crate::par::map(n_subjects, |i| {
        let subject = &population.subjects[i];
        // `ln p(class)` and its derivatives in `θ`.
        let prior = match mixture {
            Some((spec, _)) => {
                let cov = &subject.covariates;
                let lnp = eval_mixing_log_probs(spec, &params.theta, cov);
                let derivs = mixing_logp_derivs(model, spec, &params.theta, cov, true)?;
                Some((lnp, derivs))
            }
            None => None,
        };
        let mut states = Vec::with_capacity(problems.len());
        for (c, problem) in problems.iter().enumerate() {
            let _class = guard(c);
            let (eta, kappa) = match &modes {
                Some((eval, m)) => (&eval.etas_by_class[c][i], m.kappas[c].get(i)),
                None => (&eta_hats[i], kappas.get(i)),
            };
            let fit = fit_modes.get(c * n_subjects + i).and_then(Option::as_ref);
            let (local, at) = problem.start(i, eta, kappa, fit, sampling)?;
            let kappa = kappa.map_or(&[][..], Vec::as_slice);
            let chains = [0, 1].map(|h| {
                Sampler::new(
                    model,
                    population,
                    i,
                    problem.params,
                    eta,
                    kappa,
                    at.clone(),
                    sampling.saem_kernel,
                    sampling,
                    STREAM_TAG + h as u64,
                )
            });
            let weights = mixture.map(|_| {
                [0, 1].map(|h| Weights {
                    rng: StdRng::seed_from_u64(crate::rng::stream_seed(
                        seed,
                        &[WEIGHT_TAG + h, c as u64, i as u64],
                    )),
                    logs: Vec::new(),
                })
            });
            let q = problem.free.len();
            let mut state = Subj {
                chains,
                local,
                halves: [Sums::new(q), Sums::new(q)],
                ln_m: [0.0; 2],
                weights,
                data: Vec::new(),
                class: c,
                pi: DVector::zeros(p),
                d2pi: DMatrix::zeros(p, p),
            };
            // A class's probability before any draw of its chains.
            if mixture.is_some() {
                if let Some(w) = state.weights.as_mut() {
                    for (ln_m, w) in state.ln_m.iter_mut().zip(w) {
                        *ln_m = problem.weight_draws(i, &state.local, w, first_draws(sampling));
                    }
                }
            }
            states.push(state);
        }
        let mut ln_p = Vec::new();
        if let Some((lnp, (d1, d2))) = prior {
            let weight =
                posterior(states.iter().map(|s| lnp[s.class] + ln_sum(s.ln_m.into_iter())));
            let n_theta = params.theta.len();
            // `dθ/dx` and `d²θ/dx²`.
            let log = |a: usize| theta_packs_log(params.theta_lower[a]);
            let chain = |a: usize| if log(a) { params.theta[a] } else { 1.0 };
            for s in &mut states {
                let c = s.class;
                for (u, &a) in free.iter().enumerate().filter(|(_, &a)| a < n_theta) {
                    s.pi[u] = -d1[c][a] * chain(a);
                    for (v, &b) in free.iter().enumerate().filter(|(_, &b)| b < n_theta) {
                        let second = if a == b && log(a) { d1[c][a] * chain(a) } else { 0.0 };
                        s.d2pi[(u, v)] = -(d2[c][a * n_theta + b] * chain(a) * chain(b) + second);
                    }
                }
            }
            if weight.iter().any(|w| !w.is_finite()) {
                return None;
            }
            // A class whose probability is below rounding adds nothing.
            let mut w = weight.iter();
            states.retain(|_| w.next().is_some_and(|&w| w > f64::EPSILON));
            ln_p = lnp;
        }
        let mut data = vec![false; p];
        for s in &states {
            for (&a, coord) in places[s.class].iter().zip(&s.local.coords) {
                data[a] |= matches!(coord, Coord::Data { .. });
            }
        }
        for s in &mut states {
            s.data = places[s.class].iter().map(|&a| data[a]).collect();
        }
        Some((states.into_iter().map(Mutex::new).collect(), ln_p))
    });
    let Some(subjects) = subjects.into_iter().collect::<Option<Vec<_>>>() else {
        return Err("no finite derivatives of the joint likelihood for some subject".into());
    };
    let (subjects, lnp) = subjects.into_iter().unzip();
    Ok(Setup { problems, places, subjects, lnp })
}

/// Per free coordinate, by how much the sampling error of its standard error exceeds
/// `1/√(2N)`. The standard error of a variance grows with the variance, whose own estimate is
/// uncertain by `√(2/N)`: twice.
fn sampling_scale(template: &ModelParameters, free: &[usize]) -> Vec<f64> {
    let mut scale = vec![1.0; template.theta.len()];
    let omega = |dim: usize, diagonal: bool, scale: &mut Vec<f64>| {
        for (i, j) in lower_tri_iter(dim, diagonal) {
            scale.push(if i == j { 2.0 } else { 1.0 });
        }
    };
    omega(template.omega.dim(), template.omega.diagonal, &mut scale);
    scale.extend(std::iter::repeat_n(1.0, template.sigma.values.len()));
    if let Some(iov) = &template.omega_iov {
        omega(iov.dim(), iov.diagonal, &mut scale);
    }
    free.iter().map(|&a| scale.get(a).copied().unwrap_or(1.0)).collect()
}

/// Draws per chain of the first look: at least as many as its burn-in, so that the start weighs
/// no more than the draws do, and [`MIN_DRAWS`].
fn first_draws(sampling: &FitOptions) -> usize {
    sampling.saem_conddist_burnin.max(MIN_DRAWS)
}

/// `U` of a subject at its effects `z`.
fn nll(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, z: &DVector<f64>,
) -> f64 {
    let (theta, omega, sigma) = (&params.theta, &params.omega, &params.sigma);
    let cells = levels::stacked(model, subject, z.as_slice());
    let (eta, kappas) = cells.split_at(model.n_eta);
    if model.n_kappa == 0 {
        return individual_nll(model, subject, theta, eta, omega, &sigma.values);
    }
    let kappas: Vec<Vec<f64>> = kappas.chunks(model.n_kappa).map(<[f64]>::to_vec).collect();
    let iov = params.omega_iov.as_ref();
    individual_nll_iov(model, subject, theta, eta, &kappas, omega, iov, &sigma.values)
}

fn ln_sum(terms: impl Iterator<Item = f64> + Clone) -> f64 {
    let top = terms.clone().fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return f64::NEG_INFINITY;
    }
    top + terms.map(|v| (v - top).pexp()).sum::<f64>().pln()
}

/// `f` in the target `f/2N` of the squared relative numerical error of a standard error. One
/// from `N` subjects has itself a sampling variance of about `1/2N`: a tenth of that on top
/// makes it 5% wider, and lowers the coverage of a 95% interval by `0.022/N`.
const NUMERIC_SHARE: f64 = 0.1;

/// The Monte Carlo variance, by subject, and the bias of each relative standard error from the
/// matrix `m`. `var(c)` is what each subject's draws give the variance of `c' m c`, `bias(c)`
/// what is known to be off in it, and `c` column `a` of `C = m⁻¹` gives `δC_aa`. Both are in
/// units of `scales`, the sampling error of each standard error. `None`: `m` is not positive
/// definite.
fn errors(
    m: &DMatrix<f64>, var: impl Fn(&DVector<f64>) -> Vec<f64>, bias: impl Fn(&DVector<f64>) -> f64,
    scales: &[f64],
) -> Option<Vec<(Vec<f64>, f64)>> {
    let cov = m.clone().cholesky()?.inverse();
    let errors: Vec<(Vec<f64>, f64)> = (0..cov.ncols())
        .map(|a| {
            let c = cov.column(a).into_owned();
            // `δ√C_aa / √C_aa = δC_aa / 2 C_aa`.
            let scale = 2.0 * cov[(a, a)] * scales[a];
            let mut parts = var(&c);
            parts.iter_mut().for_each(|v| *v /= scale * scale);
            (parts, bias(&c).abs() / scale)
        })
        .collect();
    let finite = |e: &(Vec<f64>, f64)| e.0.iter().all(|v| v.is_finite()) && e.1.is_finite();
    errors.iter().all(finite).then_some(errors)
}

/// The Monte Carlo error of a quantity of [`errors`]: its standard deviation and its bias.
fn total((parts, bias): &(Vec<f64>, f64)) -> f64 {
    parts.iter().sum::<f64>().sqrt() + bias
}

/// The covariance step of a SAEM estimate. `Err`: why this model is not served, with
/// nothing computed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn covariance_step(
    x_hat: &[f64], template: &ModelParameters, model: &CompiledModel, population: &Population,
    eta_hats: &[DVector<f64>], kappas: &[Vec<DVector<f64>>], fit_modes: &[Option<Posterior>],
    options: &FitOptions,
) -> Result<CovStepOutcome, String> {
    let timer = std::time::Instant::now();
    let n = x_hat.len();
    let free = estimated(template);
    let p = free.len();
    if p == 0 {
        return Ok(CovStepOutcome {
            matrix: Some(DMatrix::zeros(n, n)),
            method: Some(options.covariance_method),
            wall_time_secs: timer.elapsed().as_secs_f64(),
            ..CovStepOutcome::skipped()
        });
    }
    let params = unpack_params(x_hat, template);
    let mixture = model.mixture.as_ref().zip(params.mixture.as_ref());
    let classes = classes_of(x_hat, &params);
    // The posterior is the same whatever kernel fitted it: ferx's own set.
    let sampling = FitOptions { saem_kernel: SaemKernel::FERX, ..options.clone() };
    let guard = |c: usize| mixture.is_some().then(|| MixtureClassGuard::enter(c + 1));
    let Setup { problems, places, subjects, lnp } = setup(
        template, model, population, &params, &classes, &free, eta_hats, kappas, fit_modes,
        &sampling,
    )?;
    let n_subjects = population.subjects.len();
    // A time or a switch moved by a theta through the prior alone leaves the likelihood given
    // the effects as it was; read by the data, its second derivative would miss the jump.
    let movers = model.jump_thetas();
    let read = subjects.iter().flatten().filter_map(|s| s.lock().ok()).find_map(|s| {
        let c = s.class;
        (places[c].iter().zip(&s.local.coords))
            .find(|(&a, coord)| {
                movers.get(free[a]) == Some(&true)
                    && matches!(coord, Coord::Data { sigma: false, .. })
            })
            .map(|(&a, _)| model.theta_names[free[a]].clone())
    });
    if let Some(name) = read {
        return Err(format!(
            "{name}, which moves a lag time or a switch and has no mu-referenced random effect"
        ));
    }

    // A data parameter's score jumps where it moves a bend, and with it the second derivative
    // is lost: only the scores remain.
    let bends = model.bend_thetas();
    let mut bent: Vec<usize> = (subjects.iter().flatten().filter_map(|s| s.lock().ok()))
        .flat_map(|s| {
            (places[s.class].iter().zip(&s.local.coords))
                .filter(|(&a, coord)| {
                    bends.get(free[a]) == Some(&true)
                        && matches!(coord, Coord::Data { sigma: false, .. })
                })
                .map(|(&a, _)| a)
                .collect::<Vec<_>>()
        })
        .collect();
    bent.sort_unstable();
    bent.dedup();
    let requested = match bent.is_empty() {
        true => options.covariance_method,
        false => CovarianceMethod::CrossProduct,
    };

    let target = (NUMERIC_SHARE / (2.0 * n_subjects as f64)).sqrt();
    let method = requested;
    let own = sampling_scale(template, &free);
    let mut draws = vec![first_draws(&sampling); n_subjects];
    let (info, score, s, error_r, error_s) = loop {
        let done = crate::par::map(n_subjects, |i| {
            if crate::cancel::is_cancelled(&options.cancel) {
                return None;
            }
            let mut data = vec![false; p];
            let zero = || Moments { s: DVector::zeros(p), j: DMatrix::zeros(p, p) };
            let mut states = Vec::with_capacity(subjects[i].len());
            for state in &subjects[i] {
                let mut state = state.lock().ok()?;
                let c = state.class;
                let _class = guard(c);
                problems[c].draw(i, &mut state, draws[i])?;
                for (&a, coord) in places[c].iter().zip(&state.local.coords) {
                    data[a] |= matches!(coord, Coord::Data { .. });
                }
                states.push(state);
            }
            // Of each half: all its draws, then each batch.
            let parts: Vec<_> = (states.iter())
                .map(|s| [0, 1].map(|h| s.halves[h].controlled(&s.halves[1 - h], &s.local.ends)))
                .collect();
            let part = |h: usize, k: usize| {
                let ln_m = |c: usize, s: &Subj| match (&s.weights, k) {
                    // The importance draws of the batch's share of the chain.
                    (Some(w), 1..) => {
                        let logs = &w[h].logs;
                        let upto =
                            |k: usize| -> f64 { parts[c][h][1..=k].iter().map(|p| p.0).sum() };
                        let at =
                            |k: usize| (logs.len() as f64 * upto(k) / parts[c][h][0].0) as usize;
                        let slice = &logs[at(k - 1)..at(k).max(at(k - 1) + 1).min(logs.len())];
                        ln_sum(slice.iter().copied()) - (slice.len() as f64).pln()
                    }
                    _ => s.ln_m[h],
                };
                let weights = match lnp[i].is_empty() {
                    true => vec![1.0; states.len()],
                    false => posterior(
                        (states.iter().enumerate()).map(|(c, s)| lnp[i][s.class] + ln_m(c, s)),
                    ),
                };
                let mut m = zero();
                for ((state, w), parts) in states.iter().zip(weights).zip(&parts) {
                    let c = state.class;
                    let (n, f) = &parts[h][k];
                    m.add(f, *n, w, &places[c], &state.pi, &state.d2pi);
                }
                (parts.first().map_or(0.0, |p| p[h][k].0), m)
            };
            let (g, info) = estimates(&data, &[part(0, 0).1, part(1, 0).1]);
            let count = parts.first().map_or(1, |p| p[0].len());
            let batches: Vec<_> = (0..2)
                .flat_map(|h| (1..count).map(move |k| (h, k)))
                .map(|(h, k)| part(h, k))
                .collect();
            let mean = (&g[0] + &g[1]) * 0.5;
            let moved = per_batch(&data, &mean, &batches);
            Some((mean, info, moved))
        });
        if crate::cancel::is_cancelled(&options.cancel) {
            return Ok(CovStepOutcome::skipped());
        }
        let Some(done) = done.into_iter().collect::<Option<Vec<_>>>() else {
            return Err("no finite derivatives of the joint likelihood at some draw".into());
        };
        let zero = || DMatrix::<f64>::zeros(p, p);
        let (mut info, mut s) = (zero(), zero());
        let mut score = DVector::zeros(p);
        let mut spread = Vec::with_capacity(n_subjects);
        for (g, i, moved) in done {
            s.ger(1.0, &g, &g, 1.0);
            score += &g;
            info += i;
            spread.push((g, moved));
        }
        // Parameter priors are part of the objective that was minimised; `add_hessian` is of
        // the OFV, twice the negative log-likelihood.
        if !model.priors.is_empty() {
            let at: Vec<Option<usize>> =
                (0..n).map(|k| free.iter().position(|&f| f == k)).collect();
            crate::estimation::outer_optimizer::build_prior_set(model, template).add_hessian(
                &mut |i, j, v| {
                    if let (Some(a), Some(b)) = (at[i], at[j]) {
                        info[(a, b)] += 0.5 * v;
                    }
                },
            );
        }
        // What each subject's draws give the variance of `c' I c` and of `c' S c`, subjects
        // being independent.
        let of = |x: &mut dyn Iterator<Item = f64>| monte_carlo_variance(&x.collect::<Vec<_>>());
        let var_r = |c: &DVector<f64>| {
            let one = |s: &(DVector<f64>, Vec<(DMatrix<f64>, DVector<f64>)>)| {
                of(&mut s.1.iter().map(|(x, _)| c.dot(&(x * c))))
            };
            spread.iter().map(one).collect::<Vec<_>>()
        };
        let score_var = |s: &(DVector<f64>, Vec<(DMatrix<f64>, DVector<f64>)>),
                         c: &DVector<f64>| {
            of(&mut s.1.iter().map(|(_, d)| c.dot(d)))
        };
        // To first order in a subject's score `g`, `c' g g' c` moves by `2 c'g c'δg`.
        let var_s = |c: &DVector<f64>| {
            let one = |s: &(DVector<f64>, _)| (2.0 * c.dot(&s.0)).powi(2) * score_var(s, c);
            spread.iter().map(one).collect::<Vec<_>>()
        };
        // `E g g'` of a noisy `g` is too large by its variance.
        let noise_s = |c: &DVector<f64>| spread.iter().map(|s| score_var(s, c)).sum::<f64>();
        // The errors of the matrices the method reads; `S` also where `I` gives none.
        let error_r = (method != CovarianceMethod::CrossProduct)
            .then(|| errors(&info, var_r, |_| 0.0, &own))
            .flatten();
        let lost_r = method != CovarianceMethod::CrossProduct && error_r.is_none();
        let error_s = (method != CovarianceMethod::Hessian || lost_r)
            .then(|| errors(&s, var_s, noise_s, &own))
            .flatten();
        // An `I` that no number of draws will make positive definite: negative along a
        // direction beyond its noise at the 95 % level of the intervals.
        let indefinite = lost_r && {
            let eig = info.clone().symmetric_eigen();
            let k = eig.eigenvalues.imin();
            let v = eig.eigenvectors.column(k);
            eig.eigenvalues[k] < -1.96 * var_r(&v.into_owned()).iter().sum::<f64>().sqrt()
        };
        let missing =
            (lost_r && !indefinite) || (method != CovarianceMethod::Hessian && error_s.is_none());
        let quantities: Vec<_> =
            [&error_r, &error_s].into_iter().flatten().flatten().cloned().collect();
        let most = draws.iter().copied().max().unwrap_or(0);
        if options.verbose {
            let error = quantities.iter().map(total).fold(0.0, f64::max);
            eprintln!(
                "  [covariance] {} draws per chain in all, {most} at most: error {error:.4}, \
                 target {target:.4}",
                draws.iter().sum::<usize>()
            );
        }
        let cap = MAX_DRAWS / 2;
        let next = match missing {
            true => draws.iter().map(|&n| (2 * n).min(cap)).collect(),
            false => allocate(&draws, &quantities, target, cap),
        };
        // No change: every quantity is at its target, or those who could help are at the cap.
        if next == draws {
            break (info, score, s, error_r, error_s);
        }
        draws = next;
    };

    let differenced = problems.iter().any(|p| p.differenced.load(Ordering::Relaxed));
    let units = free_coordinate_units(template, x_hat, &free, &model.nn_weight_theta_ranges());
    let mut warnings = Vec::new();
    let names = free_coordinate_names(template, &free);
    let mut refused: Vec<usize> = Vec::new();
    for (i, states) in subjects.iter().enumerate() {
        for state in states {
            let state = state.lock().map_err(|_| format!("subject {i} was lost"))?;
            refused.extend(state.local.refused.iter().map(|&a| places[state.class][a]));
        }
    }
    if !bent.is_empty() {
        let names: Vec<&str> = bent.iter().map(|&a| names[a].as_str()).collect();
        warnings.push(format!(
            "SAEM standard errors: {} move{} a min, max or abs in a parameter's expression, where \
             the likelihood has no second derivative, so they are those of covariance_method = s, \
             from the scores.",
            names.join(", "),
            if names.len() == 1 { "s" } else { "" }
        ));
    }
    if differenced {
        warnings.push(
            "SAEM standard errors: there are no exact derivatives of the likelihood here \
             (`gradient = fd`, or a model outside their scope), so they are taken by central \
             differences."
                .to_string(),
        );
    }
    refused.sort_unstable();
    refused.dedup();
    if !refused.is_empty() {
        let names: Vec<&str> = refused.iter().map(|&a| names[a].as_str()).collect();
        warnings.push(format!(
            "SAEM standard errors: no closed form for how {} enter{} the typical value of a \
             random effect; handled as data parameters, which is exact but has more Monte Carlo \
             error.",
            names.join(", "),
            if names.len() == 1 { "s" } else { "" }
        ));
    }
    let clean = |m: &DMatrix<f64>, units: &[CoordUnits]| {
        invert_psd_with_floor_unit_free(m, units).filter(|i| i.n_clipped == 0).map(|i| i.inverse)
    };
    let inverse = clean(&info, &units).filter(|_| bent.is_empty());
    let mut method = requested;
    let fell_back = inverse.is_none() && method != CovarianceMethod::CrossProduct;
    if fell_back {
        method = CovarianceMethod::CrossProduct;
    }
    // The errors of what is reported.
    let of = |e: Vec<(Vec<f64>, f64)>| e.iter().map(total).collect::<Vec<f64>>();
    let error: Option<Vec<f64>> = match method {
        CovarianceMethod::Hessian => error_r.map(of),
        CovarianceMethod::CrossProduct => error_s.map(of),
        CovarianceMethod::Sandwich => error_r
            .zip(error_s)
            .map(|(r, s)| of(r).into_iter().zip(of(s)).map(|(r, s)| r.max(s)).collect()),
    };
    let none = |mut warnings: Vec<String>, message: String| {
        warnings.push(message);
        Ok(CovStepOutcome {
            method: published_covariance_method(None, options.covariance_method),
            wall_time_secs: timer.elapsed().as_secs_f64(),
            warnings,
            ..CovStepOutcome::skipped()
        })
    };
    let most = draws.iter().copied().max().unwrap_or(0);
    let spent = format!("up to {} draws per subject", 2 * most);
    // Nothing is reported where the numerical error exceeds the sampling error itself.
    let sampling_error = 1.0 / (2.0 * n_subjects as f64).sqrt();
    // The coordinate furthest above its own, and how far.
    let worst = error
        .as_ref()
        .and_then(|e| e.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)));
    if let Some((a, e)) = worst.filter(|&(_, e)| e > sampling_error) {
        return none(
            warnings,
            format!(
                "SAEM standard errors: after {spent}, the most this pass takes, their \
                 numerical error is still {:.0}% for {}, above the {:.0}% by which it is \
                 uncertain from the data, so none are reported.",
                100.0 * e * own[a],
                names[a],
                100.0 * sampling_error * own[a]
            ),
        );
    }
    // The inverse conditional on the coordinates collapsed on the internal guard (#2797).
    let held = held_free_positions(x_hat, template, &free);
    let conditional = |m: &DMatrix<f64>| {
        condition_on_held(m, &held, |sub, keep| {
            clean(sub, &keep.iter().map(|&a| units[a]).collect::<Vec<_>>())
        })
    };
    let cov = match method {
        CovarianceMethod::CrossProduct => clean(&s, &units).map(|i| conditional(&s).unwrap_or(i)),
        _ => inverse
            .clone()
            .and_then(|r| combine_covariance(method, conditional(&info).unwrap_or(r), &s, &units)),
    };
    let mut fallback = None;
    if fell_back {
        warnings.push(format!(
            "SAEM standard errors: the observed information is not positive definite at the \
             estimates after {spent}, {}",
            match cov {
                Some(_) => "so they are those of covariance_method = s, from the same scores.",
                None => "and the scores give no covariance_method = s either.",
            }
        ));
    }
    if let (Some(e), true) = (&error, cov.is_some()) {
        let list: Vec<String> = (names.iter().zip(e.iter().zip(&own)))
            .map(|(name, (e, own))| format!("{name} {:.1}%", 100.0 * e * own))
            .collect();
        let short = match worst.filter(|&(_, e)| e > target) {
            Some((a, _)) => format!(
                " The target of {:.1}% for {} was not reached.",
                100.0 * target * own[a],
                names[a]
            ),
            None => String::new(),
        };
        warnings.push(format!(
            "SAEM standard errors: their numerical error is {}, as far as the draws show it: \
             it is too small where a subject's chain moves slowly, and says nothing of a mode \
             that was not found. A standard error from \
             {n_subjects} subjects is itself uncertain by about {:.0}%, that of a variance by \
             about {:.0}%.{short}",
            list.join(", "),
            100.0 * sampling_error,
            200.0 * sampling_error
        ));
    }
    if cov.is_none() {
        warnings.push(s_singular_msg(&s, &units, &names, n_subjects));
        let curvature = if bent.is_empty() { &info } else { &s };
        fallback = build_non_pd_fallback_proposal(&(curvature * 2.0), &free, n, 4.0, &units).into();
    }

    // The Newton decrement of the OFV at the estimates, on SAEM's own likelihood.
    let decrement = inverse
        .filter(|_| model.priors.is_empty())
        .map(|i| newton_decrement(&(score * 2.0), &(i * 0.5)));
    if let Some(d) = decrement.filter(|&d| decrement_is_non_stationary(d)) {
        // At a bound the gradient need not vanish, and more iterations change nothing.
        let mut bound: Vec<String> =
            crate::api::boundary_estimates(&params).into_iter().map(|b| b.0).collect();
        bound.extend(held.iter().map(|&a| names[a].clone()));
        let advice = match bound.is_empty() {
            true => "SAEM stopped short of the maximum of its likelihood; raise n_exploration / \
                     n_convergence."
                .to_string(),
            false => format!("{} lies on a bound, where that is expected.", bound.join(", ")),
        };
        warnings.push(format!(
            "W_COV_NON_STATIONARY_ESTIMATE: a Newton step on SAEM's likelihood is predicted to \
             lower the OFV by {d:.2}. The standard errors are taken at the reported estimates. \
             {advice}"
        ));
    }
    let matrix = cov.map(|c| embed_free(&c, &free, n));
    Ok(CovStepOutcome {
        method: published_covariance_method(matrix.as_ref(), method),
        matrix,
        wall_time_secs: timer.elapsed().as_secs_f64(),
        warnings,
        sir_fallback_proposal: fallback,
        newton_decrement: decrement,
        non_stationary_optimum: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two observations `y_k ~ N(φ_k, σ²)`, `φ ~ N(θ, Ω)` with a block Ω: the marginal is
    /// normal, so the information is a difference quotient of a closed form, and the posterior
    /// is, so that nodes of a quadrature stand for its draws exactly.
    ///
    /// The mean must not move with the field: none, the mode's, or a wrong multiple of it. On
    /// the mode's own, `S~` is the same at every draw.
    #[test]
    fn the_centred_form_is_the_information_for_every_field() {
        let y = DVector::from_column_slice(&[1.3, -0.4]);
        // θ1, θ2, then L11 (log), L21, L22 (log), then ln σ.
        let x0 = [0.2, 0.1, -0.3, 0.25, -0.5, -0.2];
        let chol = |x: &[f64]| DMatrix::from_row_slice(2, 2, &[x[2].exp(), 0.0, x[3], x[4].exp()]);
        let marginal = |x: &[f64]| {
            let l = chol(x);
            let v = &l * l.transpose() + DMatrix::identity(2, 2) * (2.0 * x[5]).exp();
            let r = &y - DVector::from_column_slice(&x[..2]);
            0.5 * (r.dot(&(v.clone().try_inverse().unwrap() * &r)) + v.determinant().ln())
        };
        let h = 1e-4;
        let truth = DMatrix::from_fn(6, 6, |a, b| {
            let at = |i: f64, j: f64| {
                let mut x = x0;
                x[a] += i * h;
                x[b] += j * h;
                marginal(&x)
            };
            (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) / (4.0 * h * h)
        });

        let l = chol(&x0);
        let li = l.clone().try_inverse().unwrap();
        let precision = li.tr_mul(&li);
        let w = (-2.0 * x0[5]).exp();
        let mu = DVector::from_column_slice(&x0[..2]);
        let hz = &precision + DMatrix::identity(2, 2) * w;
        let c = hz.clone().try_inverse().unwrap();
        let mode = &c * (&precision * &mu + &y * w);
        let coords = || {
            let omega = |r: usize, k: usize| {
                let mut e = DMatrix::zeros(2, 2);
                e[(r, k)] = if r == k { l[(r, k)] } else { 1.0 };
                Coord::Omega(&li * e, r == k)
            };
            let t = |k: usize| Coord::Mu(DVector::from_fn(2, |j, _| -f64::from(j == k)), false);
            let sigma = Coord::Data { sigma: true, scales: Some(2.0) };
            vec![t(0), t(1), omega(0, 0), omega(1, 0), omega(1, 1), sigma]
        };
        // Gauss-Hermite nodes 0 and ±√3 with weights 4/6 and 1/6, as repeats.
        let nodes: Vec<f64> = [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0].map(|v| v * 3f64.sqrt()).into();
        let root = c.clone().cholesky().unwrap().l();

        for multiple in [0.0, 1.0, 2.5] {
            let prior = Prior { li: li.clone(), precision: precision.clone(), shape: None };
            let coords = coords();
            let mut b = DMatrix::zeros(2, 6);
            let mut curve = vec![DMatrix::zeros(2, 2); 6];
            for (a, coord) in coords.iter().enumerate() {
                match prior.cross(coord, &(&mode - &mu)) {
                    Some(cross) => b.set_column(a, &cross),
                    None => b.set_column(a, &((&y - &mode) * (2.0 * w))),
                }
                match coord {
                    Coord::Omega(m, _) => {
                        curve[a] = -(li.transpose() * (m + m.transpose()) * &li);
                    }
                    Coord::Data { .. } => curve[a] = (&hz - &precision) * -2.0,
                    Coord::Mu(..) => {}
                }
            }
            let mut field = Field::new(mode.clone(), &c, &b, &curve);
            field.l *= multiple;
            field.b.iter_mut().for_each(|b| *b *= multiple);
            field.stack();
            let second = Second::new(&coords, &prior);
            let root = root.clone();
            let local = Local {
                coords,
                prior,
                second,
                field,
                powers: Vec::new(),
                ends: Vec::new(),
                unit: Vec::new(),
                root,
                dirs: Vec::new(),
                refused: Vec::new(),
            };
            let data = [false, false, false, false, false, true];
            let mut sums = Sums::new(6);
            let mut first: Option<DVector<f64>> = None;
            for &i in &nodes {
                for &j in &nodes {
                    let z = &mode + &local.root * DVector::from_column_slice(&[i, j]);
                    let eta = &z - &mu;
                    let gz = (&z - &y) * w + &precision * &eta;
                    let score = DVector::from_fn(6, |a, _| {
                        local
                            .prior
                            .score(&local.coords[a], &eta)
                            .unwrap_or_else(|| 2.0 - (&y - &z).norm_squared() * w)
                    });
                    let v = local.field.at(&z);
                    // The prior's terms are at `η`, the field at `φ`.
                    let cross = local.second.cross(&local.coords, &local.prior, &eta);
                    let mut q = local.prior_pairs(&eta, &v, &cross);
                    // The scores of the prior's coordinates, from the cross derivatives.
                    let read = local.prior_scores(&eta, &cross);
                    assert!((0..5).all(|a| (read[a] - score[a]).abs() < 1e-10), "{read} {score}");
                    let draw = Draw { v, score, gz };
                    assert!(local.lone(5, &draw, &mut q));
                    if multiple == 1.0 {
                        let tilde = draw.tilde(&local.field);
                        let first = first.get_or_insert_with(|| tilde.clone());
                        assert!((&tilde - &*first).amax() < 1e-10, "S~ moves: {tilde} {first}");
                    }
                    sums.add(&draw, &local.field, &data, &q, &DVector::zeros(0));
                }
            }
            let halves = [0, 1].map(|_| {
                let mut m = Moments { s: DVector::zeros(6), j: DMatrix::zeros(6, 6) };
                let none = (DVector::zeros(6), DMatrix::zeros(6, 6));
                m.add(&sums.f, sums.n, 1.0, &[0, 1, 2, 3, 4, 5], &none.0, &none.1);
                m
            });
            let (_, info) = estimates(&data, &halves);
            let off = (&info - &truth).amax();
            assert!(off < 1e-5, "field x{multiple}: {off:e}\n{info}{truth}");
        }
    }

    /// Neighbouring batches become one as the draws grow, the last one short.
    #[test]
    fn batches_merge_as_the_draws_grow() {
        let one = DMatrix::zeros(1, 1);
        let field = Field::new(DVector::zeros(1), &one, &one, &[one.clone()]);
        let x: Vec<f64> = (0..1000).map(|i| (0.7 * i as f64).psin()).collect();
        let mut sums = Sums::new(1);
        for &x in &x {
            let (score, gz) = (DVector::from_element(1, x), DVector::zeros(1));
            let draw = Draw { v: one.clone(), score, gz };
            sums.add(&draw, &field, &[false], &one, &DVector::zeros(0));
        }
        // 1000 draws in batches of 64.
        let parts = sums.controlled(&sums, &[]);
        let sizes: Vec<f64> = parts[1..].iter().map(|p| p.0).collect();
        let want: Vec<f64> = x.chunks(64).map(|c| c.len() as f64).collect();
        assert_eq!(sizes, want);
        for ((_, f), c) in parts[1..].iter().zip(x.chunks(64)) {
            assert!((f[0] - c.iter().sum::<f64>()).abs() < 1e-9);
        }
    }

    /// Chains that move slowly, autocorrelation time 19 draws, in 26 batches of 8 draws, as the
    /// first look has them: over many runs the estimated variance of the mean is the real one,
    /// where the spread of the batches (as for independent ones) gives under half of it.
    #[test]
    fn the_monte_carlo_variance_holds_for_slow_chains() {
        let rho: f64 = 0.9;
        let mut rng = StdRng::seed_from_u64(1);
        let (mut real, mut got, mut spread) = (0.0, 0.0, 0.0);
        for _ in 0..4000 {
            let mut batches = Vec::new();
            for _ in 0..2 {
                let mut x = rng.sample::<f64, _>(StandardNormal);
                for _ in 0..13 {
                    let mut sum = 0.0;
                    for _ in 0..8 {
                        x = rho * x
                            + (1.0 - rho * rho).sqrt() * rng.sample::<f64, _>(StandardNormal);
                        sum += x;
                    }
                    batches.push(sum / 8.0);
                }
            }
            real += (batches.iter().sum::<f64>() / 26.0).powi(2);
            got += monte_carlo_variance(&batches);
            spread += sample_var(&batches) / 26.0;
        }
        assert!((got / real - 1.0).abs() < 0.25, "{got} against {real}");
        assert!(spread / real < 0.6, "{spread} against {real}");
    }

    /// The draws go where the error is: a subject with all of a quantity's variance takes them,
    /// at most twice what it has; equal subjects share; a quantity at its target asks nothing.
    #[test]
    fn draws_are_allocated_to_the_subjects_that_carry_the_error() {
        let one = |parts: [f64; 4]| vec![(parts.to_vec(), 0.0)];
        let draws = [100; 4];
        // Within a draw, for rounding.
        let is = |parts, target, want: [usize; 4]| {
            let got = allocate(&draws, &one(parts), target, 2000);
            assert!(got.iter().zip(want).all(|(g, w)| g.abs_diff(w) <= 1), "{got:?} for {want:?}");
        };
        is([0.25; 4], 1.0, draws);
        is([9.0, 0.0, 0.0, 0.0], 1.0, [200, 100, 100, 100]);
        // Half as much variance again as the target's, evenly: half as many draws again.
        is([0.375; 4], 1.0, [150; 4]);
        // Spreads 10, 5, 5, 0: `n_i = s_i · 20 / 1` reaches the target, and a subject keeps
        // what it has.
        is([1.0, 0.25, 0.25, 0.0], 1.0, [200, 100, 100, 100]);
        is([1.0, 0.25, 0.25, 0.0], 0.9, [200, 124, 124, 100]);
        assert_eq!(allocate(&draws, &one([9.0, 0.0, 0.0, 0.0]), 1.0, 150)[0], 150);
    }

    /// A flip-flop subject: the search from the prior's centre finds one mode, and the fit's
    /// list adds the other.
    #[test]
    fn the_fits_modes_are_added_to_the_searched_ones() {
        let source = "
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV(25.0, 1.0, 500.0)
  theta TVKA(0.8, 0.01, 50.0)
  omega ETA_CL ~ 0.04
  omega ETA_V ~ 0.25
  omega ETA_KA ~ 0.25
  sigma PROP ~ 0.1 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[error_model]
  DV ~ proportional(PROP)
";
        // CL = 4, V = 25, KA = 0.8.
        let mut data = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV\n1,0,.,1,100,1,1\n");
        for t in [0.5_f64, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 24.0] {
            let y = 100.0 * 0.8 / (25.0 * 0.64) * ((-0.16 * t).pexp() - (-0.8 * t).pexp());
            data += &format!("1,{t},{y},0,.,1,0\n");
        }
        let path = tempfile::NamedTempFile::new().expect("file");
        std::fs::write(path.path(), data).expect("write");
        let (model, pop) = load(source, path.path().to_str().expect("path"));
        let params = &model.default_params;
        let x = pack_params(params);
        // No search beyond the one from the prior's centre.
        let sampling = FitOptions {
            saem_kernel: SaemKernel::FERX,
            saem_n_exploration: 0,
            saem_n_convergence: 0,
            ..Default::default()
        };
        // The same curve with absorption and elimination exchanged.
        let (v, ka) = (25.0 * 0.16 / 0.8, 0.16);
        let flipped = [0.0, (v / 25.0_f64).pln(), (ka / 0.8_f64).pln()];
        let schedule =
            crate::estimation::inner_optimizer::cacheable_schedule(&model, &pop.subjects[0]);
        let fit = Posterior::at(
            &model,
            &pop.subjects[0],
            params,
            Some(&flipped),
            schedule.as_ref(),
            &sampling,
        )
        .expect("the other mode");
        let problem = Problem {
            model: &model,
            template: params,
            population: &pop,
            params,
            pt: PackedPoint::new(params, &x).expect("shape"),
            free: estimated(params),
            doubled: vec![0.2],
            differenced: AtomicBool::new(false),
        };
        let modes = |fit| {
            let eta = DVector::zeros(3);
            let (_, at) = problem.start(0, &eta, None, fit, &sampling).expect("start");
            at.expect("posterior").others.len()
        };
        assert_eq!((modes(None), modes(Some(&fit))), (0, 1));
    }

    /// The regression: a quantity that is a constant plus a multiple of variates of mean zero
    /// loses exactly that multiple, whether it needs none of them, the first degree or the
    /// second, and however the draws fell into blocks.
    #[test]
    fn control_variates_take_out_what_they_explain() {
        let (n, ends) = (40, [2, 5]);
        let variates = |i: usize| {
            let (a, b) = ((0.7 * i as f64).psin(), (1.3 * i as f64).psin() + 0.2);
            DVector::from_column_slice(&[a, b, a * a, a * b, b * b])
        };
        // Per quantity of `f`: its constant and its multiple of one variate.
        let truth = |j: usize| (j as f64 - 3.0, if j % 3 == 0 { None } else { Some(j % 5) });
        let halves = [0, 1].map(|half| {
            let mut sums = Sums::new(2);
            let m = sums.f.len();
            let k = 5;
            (sums.h, sums.hh) = (DVector::zeros(k), DMatrix::zeros(k, k));
            sums.fh = DMatrix::zeros(m, k);
            for i in 0..n {
                let h = variates(2 * i + half);
                let f = DVector::from_fn(m, |j, _| {
                    let (c, at) = truth(j);
                    c + at.map_or(0.0, |a| 2.5 * h[a])
                });
                sums.n += 1.0;
                sums.f += &f;
                sums.h += &h;
                sums.pending.0.extend_from_slice(h.as_slice());
                sums.pending.1.extend_from_slice(f.as_slice());
                if i % 17 == 0 {
                    sums.flush();
                }
            }
            sums.flush();
            sums
        });
        let got = halves[0].controlled(&halves[1], &ends);
        for (j, got) in got[0].1.iter().enumerate() {
            let want = n as f64 * truth(j).0;
            assert!((got - want).abs() < 1e-8, "quantity {j}: {got} for {want}");
        }
    }

    /// Coefficients that are exact on the draws they were fitted to must not be applied to a
    /// half with a draw far out in the tail, where the quantity does not follow them: the
    /// polynomial would set that half's sum alone.
    #[test]
    fn control_variates_do_not_extrapolate_to_the_other_halfs_tail() {
        let halves = [0, 1].map(|half| {
            let mut sums = Sums::new(1);
            let m = sums.f.len();
            (sums.h, sums.hh) = (DVector::zeros(2), DMatrix::zeros(2, 2));
            sums.fh = DMatrix::zeros(m, 2);
            for i in 0..40 {
                let far = half == 0 && i == 7;
                let a = if far { 1000.0 } else { (0.7 * i as f64).psin() };
                let h = DVector::from_column_slice(&[a, a * a]);
                let f = DVector::from_element(m, if far { 1.0 } else { 3.0 * a * a });
                sums.n += 1.0;
                sums.f += &f;
                sums.h += &h;
                sums.pending.0.extend_from_slice(h.as_slice());
                sums.pending.1.extend_from_slice(f.as_slice());
            }
            sums.flush();
            sums
        });
        let got = halves[0].controlled(&halves[1], &[1, 2]);
        let off = (&got[0].1 - &halves[0].f).amax();
        assert!(off < 10.0, "moved by {off:e}");
    }

    fn load(source: &str, data: &str) -> (CompiledModel, Population) {
        let model = crate::parser::model_parser::parse_model_string(source).expect("parse");
        let (pop, _) = crate::api::read_population_for(&model, &None, data, None, None, None, &[])
            .expect("data");
        (model, pop)
    }

    /// The covariance step at the model's initial values.
    fn at_init(
        model: &CompiledModel, pop: &Population, kappas: &[Vec<DVector<f64>>],
    ) -> Result<CovStepOutcome, String> {
        let template = &model.default_params;
        let etas = vec![DVector::zeros(model.n_eta); pop.subjects.len()];
        let options = FitOptions { method: EstimationMethod::Saem, ..Default::default() };
        let x = pack_params(template);
        covariance_step(&x, template, model, pop, &etas, kappas, &[], &options)
    }

    /// `∂U` and `∂²U` of `subject_joint_derivatives` against differences of `U`.
    #[test]
    fn the_joint_derivatives_match_differences() {
        let source = std::fs::read_to_string("examples/warfarin.ferx").expect("model");
        let (model, pop) = load(&source, "data/warfarin.csv");
        let template = &model.default_params;
        let x0 = pack_params(template);
        let (n, d) = (x0.len(), model.n_eta);
        let eta0 = [0.1, -0.05, 0.2];
        let subject = &pop.subjects[0];
        let value = |at: &[f64]| {
            let p = unpack_params(&at[..n], template);
            individual_nll(&model, subject, &p.theta, &at[n..], &p.omega, &p.sigma.values)
        };
        let dirs: Vec<(Option<usize>, Vec<f64>)> = (0..n + d)
            .map(|k| {
                let eta = (0..d).map(|j| f64::from(k == n + j)).collect();
                ((k < n).then_some(k), eta)
            })
            .collect();
        let exact = |at: &[f64], second| {
            let pt = PackedPoint::new(template, &at[..n]).expect("shape");
            subject_joint_derivatives(&model, subject, &pt, &at[n..], &dirs, second).expect("scope")
        };
        let mut at = x0.clone();
        at.extend(eta0);
        let (g, h) = exact(&at, true);
        let h = h.expect("second");
        let step = 1e-5;
        for a in 0..n + d {
            let moved = |s: f64| {
                let mut v = at.clone();
                v[a] += s * step;
                v
            };
            let (up, down) = (moved(1.0), moved(-1.0));
            let fd = (value(&up) - value(&down)) / (2.0 * step);
            assert!((g[a] - fd).abs() < 1e-5 * (1.0 + fd.abs()), "g[{a}] {} {fd}", g[a]);
            let (gu, gd) = (exact(&up, false).0, exact(&down, false).0);
            for b in 0..n + d {
                let fd = (gu[b] - gd[b]) / (2.0 * step);
                assert!((h[(a, b)] - fd).abs() < 1e-5 * (1.0 + fd.abs()), "h[{a},{b}] {fd}");
            }
        }
    }

    /// Two classes, one effect: the exact information of the mixture marginal, computed outside
    /// ferx (a 1601-point grid per subject and class, differenced twice).
    #[test]
    fn a_mixture_is_louis_over_the_class_and_the_effects() {
        let source = "[parameters]
  theta TVCL1(1.191357, 0.01, 100.0)
  theta TVCL2(2.536101, 0.01, 100.0)
  theta TVV(9.901126, 0.1, 1000.0)
  theta MIXL(-0.123329, -10.0, 10.0)
  omega ETA_CL ~ 0.062139
  sigma EPS ~ 0.098954 (sd)
[mixture]
  nsub = 2
  logit(1) = MIXL
  omega(2) ETA_CL ~ 0.283597
  sigma(2) EPS ~ 0.2 (sd) FIX
[individual_parameters]
  CL = if (MIXNUM == 1) TVCL1 * exp(ETA_CL) else TVCL2 * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(EPS)
";
        let (model, pop) = load(source, "nonmem_anchor/mix_override_se.csv");
        let cov = at_init(&model, &pop, &[]).expect("served").matrix.expect("matrix");
        let template = &model.default_params;
        let omega2 = packed_segments(template).mixture_omega_start();
        // Packed coordinate, `d natural / d packed`, exact standard error.
        for (at, scale, exact) in [
            (0, 1.191357, 0.0546871),
            (1, 2.536101, 0.240713),
            (2, 9.901126, 0.0759291),
            (3, 1.0, 0.267081),
            (4, 2.0 * 0.062139, 0.0179722),
            (5, 0.098954, 0.00595774),
            (omega2, 2.0 * 0.283597, 0.0689768),
        ] {
            let got = cov[(at, at)].sqrt() * scale;
            println!("MIXTURE coordinate {at}: {got} against {exact}");
            // Draws: the worst realised is 0.5 %.
            assert!((got / exact - 1.0).abs() < 2e-2, "coordinate {at}: {got} against {exact}");
        }
    }

    /// A lag time with no random effect moves a jump the data read.
    #[test]
    fn a_lag_time_without_an_effect_is_refused() {
        let source = std::fs::read_to_string("examples/warfarin.ferx")
            .expect("model")
            .replace("theta TVKA", "theta TVLAG(0.3, 0.01, 5.0)\n  theta TVKA")
            .replace("[structural_model]", "  ALAG = TVLAG\n\n[structural_model]")
            .replace("ka=KA)", "ka=KA, lagtime=ALAG)");
        let (model, pop) = load(&source, "data/warfarin.csv");
        let reason = at_init(&model, &pop, &[]).err().expect("refused");
        assert!(reason.starts_with("TVLAG, which moves a lag time"), "{reason}");
    }

    /// Nested levels, on a model linear in every effect: FOCE's information is exact there, and
    /// the constants are its standard errors at these values (`method = foce`, `maxiter = 0`).
    /// 12 subjects leave a Monte Carlo target of 20 %. Over seeds 1 to 8 the typical value of
    /// `F` came out between 0.85 and 1.15 of exact (1.23 at the default seed), the rest within
    /// 5 %.
    #[test]
    fn nested_levels_match_the_exact_information() {
        let source = "
[parameters]
  theta TVF(1.0, 0.1, 10.0)
  theta TVCL(1.0, 0.01, 100.0)
  omega ETA_F ~ 0.04
  level STUDY by STUDY in ID
  level ARM by ARM in STUDY
  kappa K_ST ~ 0.02 at STUDY
  kappa K_ARM ~ 0.01 at ARM
  sigma ADD ~ 0.4 (sd)
[individual_parameters]
  F  = TVF + ETA_F + K_ST + K_ARM
  CL = TVCL
  V  = 10
[structural_model]
  pk one_cpt_iv(cl=CL, v=V, f=F)
[error_model]
  DV ~ additive(ADD)
";
        let mut data = String::from("ID,TIME,DV,EVID,AMT,CMT,STUDY,ARM,MDV\n");
        for i in 0..12_i32 {
            for (k, (study, arm)) in
                [(1_i32, 1_i32), (1, 2), (2, 1), (2, 2)].into_iter().enumerate()
            {
                let start = 100 * k;
                data += &format!("{i},{start},.,4,100,1,{study},{arm},1\n");
                for t in [1_i32, 4, 8, 16] {
                    let shift = f64::from((7 * i + 3 * study + arm + t) % 11) / 5.0 - 1.0;
                    // Spreads near the model's: 0.2 by subject, 0.14 by study, 0.1 by arm.
                    let f = 1.0
                        + 0.14 * f64::from(i % 5 - 2)
                        + 0.1 * f64::from((3 * i + 2 * study) % 5 - 2)
                        + 0.12 * f64::from((i + study + 2 * arm) % 3 - 1);
                    let y = f * 10.0 * (-0.1 * f64::from(t)).exp() + 0.65 * shift;
                    data += &format!("{i},{},{y},0,.,1,{study},{arm},0\n", start + t as usize);
                }
            }
        }
        let path = tempfile::NamedTempFile::new().expect("file");
        std::fs::write(path.path(), data).expect("write");
        let (model, mut pop) = load(source, path.path().to_str().expect("path"));
        crate::stats::nested_levels::assign_level_cells(&model, &mut pop);
        let kappas: Vec<Vec<DVector<f64>>> =
            vec![vec![DVector::zeros(model.n_kappa); 4]; pop.subjects.len()];
        let out = at_init(&model, &pop, &kappas).expect("served");
        let cov = out.matrix.expect("matrix");
        // Packed scale to natural: both thetas are 1 and log-packed, a variance is packed
        // as the log of its SD, sigma as the log of the SD.
        let natural = [1.0, 1.0, 2.0 * 0.04, 0.4, 2.0 * 0.02, 2.0 * 0.01];
        let exact = [0.067065, 0.014717, 0.023923, 0.020903, 0.010128, 0.002781];
        for (k, (to, want)) in natural.into_iter().zip(exact).enumerate() {
            let got = to * cov[(k, k)].sqrt();
            let bound = if k == 0 { 0.3 } else { 0.1 };
            assert!((got / want - 1.0).abs() < bound, "{k}: {got} against {want}");
        }
    }

    /// `V` reads its effect without `TVV` where `SEX == 1` (#3842). The model, its 20
    /// subjects and each one's mode under the initial values.
    fn beside_phi() -> (CompiledModel, Population, Vec<DVector<f64>>) {
        let source = "
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV(40.0, 1.0, 500.0)
  omega ETA_V ~ 0.05
  sigma ADD ~ 0.1 (sd)
[covariates]
  SEX categorical
[individual_parameters]
  CL = TVCL
  V  = if (SEX == 1) 30 * exp(ETA_V) else TVV * exp(ETA_V)
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ additive(ADD)
";
        let mut data = String::from("ID,TIME,DV,EVID,AMT,CMT,SEX,MDV\n");
        for i in 0..20_i32 {
            let sex = i % 2;
            let eta = 0.15 * f64::from(i % 5 - 2) + 0.05 * f64::from(i % 3 - 1);
            let v = f64::from(if sex == 1 { 30 } else { 40 }) * eta.exp();
            data += &format!("{i},0,.,1,100,1,{sex},1\n");
            for t in [1_i32, 4, 8, 16] {
                let shift = f64::from((7 * i + t) % 11) / 5.0 - 1.0;
                let y = 100.0 / v * (-4.0 / v * f64::from(t)).exp() + 0.15 * shift;
                data += &format!("{i},{t},{y},0,.,1,{sex},0\n");
            }
        }
        let path = tempfile::NamedTempFile::new().expect("file");
        std::fs::write(path.path(), data).expect("write");
        let (model, pop) = load(source, path.path().to_str().expect("path"));
        let modes = (pop.subjects.iter())
            .map(|subject| {
                let u = |e: f64| {
                    nll(&model, subject, &model.default_params, &DVector::from_element(1, e))
                };
                let best = (-1000..=1000)
                    .map(|k| 1e-3 * f64::from(k))
                    .min_by(|a, b| u(*a).total_cmp(&u(*b)));
                DVector::from_element(1, best.expect("a grid"))
            })
            .collect();
        (model, pop, modes)
    }

    /// `TVV` has no closed form here. The constants are the standard errors of
    /// `method = laplace`, `n_agq = 21`, `maxiter = 0` at these values.
    #[test]
    fn a_theta_read_beside_its_effect_takes_the_data_path() {
        let (model, pop, modes) = beside_phi();
        let template = &model.default_params;
        let options = FitOptions { method: EstimationMethod::Saem, ..Default::default() };
        let x = pack_params(template);
        let out = covariance_step(&x, template, &model, &pop, &modes, &[], &[], &options);
        let cov = out.expect("served").matrix.expect("matrix");
        // Packed to natural: a logged theta or SD times its value, a variance `2ω²`.
        let natural = [4.0, 40.0, 2.0 * 0.05, 0.1];
        let exact = [0.055139, 2.886217, 0.016607, 0.009496];
        for (k, (to, want)) in natural.into_iter().zip(exact).enumerate() {
            let got = to * cov[(k, k)].sqrt();
            // Draws: the worst realised is 0.5 %.
            assert!((got / want - 1.0).abs() < 2e-2, "{k}: {got} against {want}");
        }
    }

    /// `CL = max(TVCL e^ETA, TVMIN)`: no second derivative at the bend, so the scores'
    /// standard errors, and a warning that names both thetas. Fails if the bend is not seen.
    #[test]
    fn a_bend_in_a_parameter_takes_the_score_form() {
        let source = "
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV(40.0, 1.0, 500.0)
  theta TVMIN(4.0, 0.1, 50.0)
  omega ETA_CL ~ 0.25
  sigma ADD ~ 0.1 (sd)
[individual_parameters]
  CL = max(TVCL * exp(ETA_CL), TVMIN)
  V = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ additive(ADD)
";
        let (model, pop) = one_effect(source);
        let cov = at_init(&model, &pop, &[]).expect("served");
        assert_eq!(cov.method, Some(CovarianceMethod::CrossProduct));
        let named = |w: &String| w.contains("TVCL, TVMIN move a min");
        assert!(cov.warnings.iter().any(named), "{:?}", cov.warnings);
    }

    /// One-effect data of a one-compartment bolus at `CL = 4 (WT/70)^0.75 e^{e}`, `e` spread
    /// with a long right tail.
    fn one_effect(source: &str) -> (CompiledModel, Population) {
        let mut data = String::from("ID,TIME,DV,EVID,AMT,CMT,WT,MDV\n");
        for i in 0..30_i32 {
            let q = (f64::from((7 * i) % 30) + 0.5) / 30.0;
            let e = 0.234 * (-(-q.pln()).pln() - 0.577);
            let wt = f64::from(50 + (11 * i) % 41);
            let cl = 4.0 * (wt / 70.0).powf(0.75) * e.pexp();
            data += &format!("{i},0,.,1,100,1,{wt},1\n");
            for t in [1_i32, 4, 8, 16] {
                let noise = f64::from((13 * i + 5 * t) % 11) / 5.0 - 1.0;
                let y = 2.5 * (-cl / 40.0 * f64::from(t)).pexp() + 0.15 * noise;
                data += &format!("{i},{t},{y},0,.,1,{wt},0\n");
            }
        }
        let path = tempfile::NamedTempFile::new().expect("file");
        std::fs::write(path.path(), data).expect("write");
        load(source, path.path().to_str().expect("path"))
    }

    /// The packed standard errors from the marginal on a grid over the one effect.
    fn grid_se(model: &CompiledModel, pop: &Population) -> Vec<f64> {
        let template = &model.default_params;
        let x0 = pack_params(template);
        let marginal = |x: &[f64]| -> f64 {
            let p = unpack_params(x, template);
            (pop.subjects.iter())
                .map(|subject| {
                    let terms = (-400..=600).map(|k| {
                        -nll(model, subject, &p, &DVector::from_element(1, 5e-3 * f64::from(k)))
                    });
                    -ln_sum(terms)
                })
                .sum()
        };
        let (n, h) = (x0.len(), 1e-3);
        let hessian = DMatrix::from_fn(n, n, |a, b| {
            let at = |i: f64, j: f64| {
                let mut x = x0.clone();
                x[a] += i * h;
                x[b] += j * h;
                marginal(&x)
            };
            (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) / (4.0 * h * h)
        });
        let cov = hessian.try_inverse().expect("inverse");
        cov.diagonal().iter().map(|v| v.sqrt()).collect()
    }

    fn one_effect_source(omega: &str, cl: &str, theta: &str) -> String {
        format!(
            "
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV(40.0, 1.0, 500.0)
{theta}  omega ETA_CL ~ {omega}
  sigma ADD ~ 0.1 (sd)
[covariates]
  WT continuous
[individual_parameters]
  CL = {cl}
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ additive(ADD)
"
        )
    }

    /// Every standard error against the grid, to `2e-2` relative (draws: worst realised 0.8 %), from modes `off` the true
    /// ones.
    fn matches_the_grid(source: &str, off: f64, gradient: GradientMethod) -> CovStepOutcome {
        let (mut model, pop) = one_effect(source);
        model.gradient_method = gradient;
        let template = &model.default_params;
        let modes: Vec<DVector<f64>> = (pop.subjects.iter())
            .map(|subject| {
                let u = |e: f64| nll(&model, subject, template, &DVector::from_element(1, e));
                let best = (-2000..=3000)
                    .map(|k| 1e-3 * f64::from(k))
                    .min_by(|a, b| u(*a).total_cmp(&u(*b)));
                DVector::from_element(1, best.expect("a grid") + off)
            })
            .collect();
        let options = FitOptions { method: EstimationMethod::Saem, ..Default::default() };
        let x = pack_params(template);
        let out = covariance_step(&x, template, &model, &pop, &modes, &[], &[], &options)
            .expect("served");
        let cov = out.matrix.clone().expect("matrix");
        for (a, exact) in grid_se(&model, &pop).into_iter().enumerate() {
            let got = cov[(a, a)].sqrt();
            println!("GRID coordinate {a}: {got} against {exact}");
            assert!((got / exact - 1.0).abs() < 2e-2, "coordinate {a}: {got} against {exact}");
        }
        out
    }

    /// A data coordinate that reaches the prior, Ω and the typical value under a skewed
    /// effect distribution.
    #[test]
    fn a_skewed_effect_distribution_matches_the_grid() {
        let source = one_effect_source("0.09 density gumbel", "TVCL * exp(ETA_CL)", "");
        matches_the_grid(&source, 0.0, GradientMethod::Auto);
    }

    /// A log-packed exponent keeps its closed form at modes that are only near.
    #[test]
    fn a_curved_typical_value_keeps_its_closed_form_away_from_the_mode() {
        let source = one_effect_source(
            "0.09",
            "TVCL * (WT / 70)^THETA_WT * exp(ETA_CL)",
            "  theta THETA_WT(0.75, 0.01, 3.0)\n",
        );
        let out = matches_the_grid(&source, 2e-3, GradientMethod::Auto);
        let said = out.warnings.iter().any(|w| w.contains("no closed form for how"));
        assert!(!said, "{:?}", out.warnings);
    }

    /// With `gradient = fd` the derivatives are differences, and the errors the same.
    #[test]
    fn differences_serve_where_there_are_no_exact_derivatives() {
        let source = one_effect_source("0.09", "TVCL * exp(ETA_CL)", "");
        matches_the_grid(&source, 0.0, GradientMethod::Fd);
    }
}
