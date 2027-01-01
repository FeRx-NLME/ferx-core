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
use crate::estimation::parameterization::{
    lower_tri_iter, pack_with_bounds, theta_packs_log, unpack_params, PackedStart,
};
use crate::estimation::saem_conddist::Sampler;
use crate::sens::ode_provider::adjoint::hessian::subject_joint_derivatives;
use crate::sens::ode_provider::adjoint::PackedPoint;
use crate::types::*;
use ferx_model::internal::*;
use nalgebra::{DMatrix, DVector};
use std::ops::AddAssign;
use std::sync::Mutex;

pub(crate) static T: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];
fn tick(k: usize, t: std::time::Instant) {
    T[k].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Purpose tag of this pass's random number streams.
const STREAM_TAG: u64 = 555_000_000;

/// Draws per subject before the reported error is first read. Not derived: at 100 and 200 draws
/// the two halves of a chain reported two thirds of the true error on the 11-state model.
const FIRST_DRAWS: usize = 250;

/// What a free coordinate is to the prior of `z`.
enum Coord {
    /// A mu-referenced theta: `∂φ/∂x` per effect.
    Mu(DVector<f64>),
    /// An entry of Ω's Cholesky factor `L`: `A = L⁻¹ ∂L/∂x`, and whether it is a diagonal one
    /// (packed as its logarithm, so that `∂²L/∂x² = ∂L/∂x`).
    Omega(DMatrix<f64>, bool),
    /// Anything that reaches the data. `scales`: the number of residuals it is the one
    /// log scale of, so that `U_aa = 2 (n − U_a)` needs no second derivative.
    Data { sigma: bool, scales: Option<f64> },
}

/// `N(0, LL')` on the effects: `L⁻¹` and `Ω⁻¹`.
struct Prior {
    li: DMatrix<f64>,
    precision: DMatrix<f64>,
}

impl Prior {
    /// `∂U/∂x_a` at the effects `eta`, for a coordinate of the prior.
    fn score(&self, c: &Coord, eta: &DVector<f64>) -> Option<f64> {
        match c {
            Coord::Mu(t) => Some(t.dot(&(&self.precision * eta))),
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
            Coord::Mu(t) => Some(&self.precision * t),
            Coord::Omega(a, _) => Some(-self.li.tr_mul(&((a + a.transpose()) * (&self.li * eta)))),
            Coord::Data { .. } => None,
        }
    }
}

/// What of `U_ab` does not move with the draw, or only through `u = L⁻¹ η`: the mu columns
/// `T`, their own block `T'Ω⁻¹T`, and per pair of Ω coordinates `u'Mu + k`.
struct Second {
    t: DMatrix<f64>,
    mu: DMatrix<f64>,
    omega: Vec<(usize, usize, DMatrix<f64>, f64)>,
}

impl Second {
    fn new(coords: &[Coord], prior: &Prior) -> Second {
        let (d, p) = (prior.li.nrows(), coords.len());
        let mut t = DMatrix::zeros(d, p);
        let mut omega = Vec::new();
        for (a, coord) in coords.iter().enumerate() {
            match coord {
                Coord::Mu(ta) => t.set_column(a, ta),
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
        Second { t, mu, omega }
    }

    /// `U_ab` for `b` of the prior, from the draw's cross derivatives `w` (one column each).
    fn at(&self, prior: &Prior, eta: &DVector<f64>, w: &DMatrix<f64>) -> DMatrix<f64> {
        let a = self.t.tr_mul(w);
        let mut u = &a + a.transpose() - &self.mu;
        let z = &prior.li * eta;
        for (i, j, quad, k) in &self.omega {
            u[(*i, *j)] += z.dot(&(quad * &z)) + k;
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
}

impl Field {
    fn new(mode: DVector<f64>, c: &DMatrix<f64>, b: &DMatrix<f64>, g: &[DMatrix<f64>]) -> Field {
        Field { mode, l: -(c * b), b: g.iter().map(|g| c * g * -0.5).collect() }
    }

    /// `v(z)`, one column per coordinate.
    fn at(&self, z: &DVector<f64>) -> DMatrix<f64> {
        let w = z - &self.mode;
        let mut v = self.l.clone();
        for (a, b) in self.b.iter().enumerate() {
            let bw = b * &w;
            v.column_mut(a).add_assign(&bw);
        }
        v
    }
}

/// The sums over one half of a subject's draws of `S~`, `S~ S'` and `U_ab + v_a·U_zb`.
#[derive(Clone)]
struct Sums {
    n: f64,
    s: DVector<f64>,
    ss: DMatrix<f64>,
    q: DMatrix<f64>,
}

impl Sums {
    fn new(p: usize) -> Sums {
        Sums { n: 0.0, s: DVector::zeros(p), ss: DMatrix::zeros(p, p), q: DMatrix::zeros(p, p) }
    }

    /// One draw: the scores `s`, `∇_z U`, the field there, and `q`.
    fn add(
        &mut self, s: &DVector<f64>, gz: &DVector<f64>, field: &Field, v: &DMatrix<f64>,
        q: &DMatrix<f64>,
    ) {
        let tilde =
            s + v.tr_mul(gz) - DVector::from_iterator(s.len(), field.b.iter().map(|b| b.trace()));
        self.n += 1.0;
        self.ss.ger(1.0, &tilde, s, 1.0);
        self.s += tilde;
        self.q += q;
    }
}

/// A subject's score, its information and the difference of the information's two halves.
/// `data[a]`: `U_ab` of a coordinate that reaches the data is complete only in the row of
/// another such coordinate, so a mixed pair takes that orientation.
fn estimates(data: &[bool], h: &[Sums; 2]) -> (DVector<f64>, DMatrix<f64>, DMatrix<f64>) {
    let p = data.len();
    let orient = |j: DMatrix<f64>| {
        let j =
            DMatrix::from_fn(p, p, |a, b| if data[b] && !data[a] { j[(b, a)] } else { j[(a, b)] });
        (&j + j.transpose()) * 0.5
    };
    let mean = h.each_ref().map(|h| &h.s / h.n);
    let part = |k: usize| &h[k].q / h[k].n - &h[k].ss / h[k].n;
    // `E S E S'` from the two halves of the chain: no bias from the autocorrelation within one.
    let product = &mean[0] * mean[1].transpose();
    let info = orient((part(0) + part(1)) * 0.5 + (&product + product.transpose()) * 0.5);
    let one = |k: usize| part(k) + &mean[k] * mean[k].transpose();
    let diff = orient(one(0) - one(1));
    ((&mean[0] + &mean[1]) * 0.5, info, diff)
}

struct Subj<'a> {
    chain: Sampler<'a>,
    coords: Vec<Coord>,
    prior: Prior,
    second: Second,
    field: Field,
    zs: Vec<f64>,
    halves: [Sums; 2],
}

struct Problem<'a> {
    model: &'a CompiledModel,
    population: &'a Population,
    pt: PackedPoint<'a>,
    /// The free coordinates, then the random effects.
    dirs: Vec<(Option<usize>, Vec<f64>)>,
    coords: Vec<Coord>,
    prior: Prior,
    /// `2σ`.
    doubled: Vec<f64>,
}

impl Problem<'_> {
    /// The derivatives of `U` along the free coordinates and then the effects.
    fn joint(
        &self, i: usize, z: &DVector<f64>, second: bool,
    ) -> Option<(Vec<f64>, Option<DMatrix<f64>>)> {
        let subject = &self.population.subjects[i];
        subject_joint_derivatives(self.model, subject, &self.pt, z.as_slice(), &self.dirs, second)
    }

    /// A subject's coordinates and field at its mode. A coordinate keeps its closed form only
    /// where `U_a` agrees with it at the mode and beside it: the data do not read it then.
    fn at_mode(&self, i: usize, mode: DVector<f64>) -> Option<(Vec<Coord>, Field)> {
        let d = mode.len();
        let p = self.dirs.len() - d;
        let subject = &self.population.subjects[i];
        let (g, h) = self.joint(i, &mode, true)?;
        let h = h?;
        let hz = h.view((p, p), (d, d)).into_owned();
        // Not positive definite: the prior's covariance, the mean is exact for any field.
        let c = hz.clone().cholesky().map_or_else(
            || self.prior.precision.clone().try_inverse(),
            |chol| Some(chol.inverse()),
        )?;
        let beside = DVector::from_fn(d, |k, _| mode[k] + 0.5 * c[(k, k)].max(0.0).sqrt());
        let (g2, _) = self.joint(i, &beside, false)?;
        let free = self.dirs.iter();
        let coords: Vec<Coord> = (self.coords.iter().zip(free).enumerate())
            .map(|(a, (coord, _))| {
                let agrees = [(&mode, &g), (&beside, &g2)].iter().all(|(z, g)| {
                    let t = match coord {
                        Coord::Mu(t) => (0..d).map(|k| t[k] * g[p + k]).sum(),
                        _ => 0.0,
                    };
                    self.prior
                        .score(coord, z)
                        .is_some_and(|s| (s - g[a] - t).abs() <= 1e-7 * (1.0 + s.abs()))
                });
                match coord {
                    Coord::Mu(t) if agrees => Coord::Mu(t.clone()),
                    Coord::Omega(m, diag) if agrees => Coord::Omega(m.clone(), *diag),
                    Coord::Data { sigma, .. } => {
                        let n = subject.obs_times.len() as f64;
                        let closed = 2.0 * (n - g[a]);
                        let scales = (*sigma
                            && (h[(a, a)] - closed).abs() <= 1e-7 * (1.0 + closed.abs()))
                        .then_some(n);
                        Coord::Data { sigma: *sigma, scales }
                    }
                    _ => Coord::Data { sigma: false, scales: None },
                }
            })
            .collect();
        let mut b = DMatrix::zeros(d, p);
        let mut curve = vec![DMatrix::zeros(d, d); p];
        for (a, coord) in coords.iter().enumerate() {
            match self.prior.cross(coord, &mode) {
                Some(cross) => b.set_column(a, &cross),
                None => b.column_mut(a).copy_from(&h.view((p, a), (d, 1))),
            }
            match coord {
                Coord::Omega(m, _) => {
                    let m = m + m.transpose();
                    curve[a] = -(self.prior.li.transpose() * m * &self.prior.li);
                }
                // A residual SD scales the data's part of `U` by its inverse square.
                Coord::Data { sigma: true, .. } => curve[a] = (&hz - &self.prior.precision) * -2.0,
                _ => {}
            }
        }
        let k: f64 = std::env::var("SE_KAPPA").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
        let mut field = Field::new(mode, &c, &b, &curve);
        field.l *= k;
        field.b.iter_mut().for_each(|b| *b *= k);
        Some((coords, field))
    }

    /// `block` more draws of subject `i`, the first half of them into the first half.
    fn draw(&self, i: usize, s: &mut Subj<'_>, block: usize) -> Option<()> {
        let d = s.field.mode.len();
        let p = self.dirs.len() - d;
        let data: Vec<usize> =
            (0..p).filter(|&a| matches!(s.coords[a], Coord::Data { .. })).collect();
        let subject = &self.population.subjects[i];
        // Every coordinate closed or a lone residual scale: the transition that made the draw
        // has all that is left, `∂U/∂z` and `e'e` (from the data term at `σ` and at `2σ`).
        let reuse = data.len() <= 1
            && data.iter().all(|&a| matches!(s.coords[a], Coord::Data { scales: Some(_), .. }))
            && std::env::var("SE_JOINT").is_err();
        for n in 0..block {
            let t = std::time::Instant::now();
            let z = DVector::from_vec(s.chain.draw());
            tick(0, t);
            if std::env::var("SE_STATS").is_ok() {
                s.zs.extend(z.iter());
            }
            let t = std::time::Instant::now();
            let (gz, score) = match s.chain.last(&self.doubled).filter(|_| reuse) {
                Some((gz, at, at_doubled)) => {
                    // The closed `U_a` at fixed `η` plus `t·g` is the prior's own `t'Ω⁻¹η`,
                    // the score at fixed `φ`.
                    let score = DVector::from_fn(p, |a, _| match &s.coords[a] {
                        Coord::Data { scales: Some(n), .. } => {
                            n - 8.0 / 3.0 * (at - at_doubled + n * std::f64::consts::LN_2)
                        }
                        c => s.prior.score(c, &z).unwrap_or(0.0),
                    });
                    (DVector::from_column_slice(gz), score)
                }
                None => {
                    let (g, _) = self.joint(i, &z, false)?;
                    let gz = DVector::from_column_slice(&g[p..]);
                    let score = DVector::from_fn(p, |a, _| match &s.coords[a] {
                        Coord::Mu(t) => g[a] + t.dot(&gz),
                        _ => g[a],
                    });
                    (gz, score)
                }
            };
            tick(1, t);
            let v = s.field.at(&z);
            let mut cross = DMatrix::zeros(d, p);
            for (a, coord) in s.coords.iter().enumerate() {
                if let Some(w) = s.prior.cross(coord, &z) {
                    cross.set_column(a, &w);
                }
            }
            let mut q = s.second.at(&s.prior, &z, &cross) + v.tr_mul(&cross);
            // Pairs of data coordinates: the second derivative along `(v_a, e_a)` and `e_b`.
            // A lone residual scale needs none: by parts `E[v_a·U_za] = E[(S~_a − S_a) S_a]`,
            // which leaves plain Louis for its own entry.
            let lone = match data[..] {
                [a] => match s.coords[a] {
                    Coord::Data { scales: Some(n), .. } => Some((a, n)),
                    _ => None,
                },
                _ => None,
            };
            if let Some((a, n)) = lone {
                let shift = v.column(a).dot(&gz) - s.field.b[a].trace();
                q[(a, a)] = 2.0 * (n - score[a]) + shift * score[a];
            } else if !data.is_empty() {
                let along = |a: usize, v: Vec<f64>| (self.dirs[a].0, v);
                let dirs: Vec<_> = (data.iter())
                    .map(|&a| along(a, v.column(a).iter().copied().collect()))
                    .chain(data.iter().map(|&a| along(a, vec![0.0; d])))
                    .collect();
                let t = std::time::Instant::now();
                let (_, h) = subject_joint_derivatives(
                    self.model,
                    subject,
                    &self.pt,
                    z.as_slice(),
                    &dirs,
                    true,
                )?;
                tick(2, t);
                let h = h?;
                for (j, &a) in data.iter().enumerate() {
                    for (k, &b) in data.iter().enumerate() {
                        q[(a, b)] = h[(j, data.len() + k)];
                    }
                }
            }
            s.halves[usize::from(n >= block - block / 2)].add(&score, &gz, &s.field, &v, &q);
        }
        Some(())
    }
}

/// The largest relative Monte Carlo error of a standard error, from the two halves of every
/// subject's chain: `√(Σᵢ (c'(I_i1 − I_i2)c)² / 4) / (2 C_aa)`, `c` column `a` of `C = I⁻¹`.
fn monte_carlo_error(info: &DMatrix<f64>, halves: &[DMatrix<f64>]) -> Option<f64> {
    let cov = info.clone().cholesky()?.inverse();
    let worst = (0..cov.ncols())
        .map(|a| {
            let c = cov.column(a);
            let var: f64 = halves.iter().map(|d| (c.dot(&(d * c))).powi(2)).sum::<f64>() / 4.0;
            var.sqrt() / (2.0 * cov[(a, a)])
        })
        .fold(0.0, f64::max);
    Some(worst).filter(|w| w.is_finite())
}

/// The covariance step of a SAEM estimate. `Err`: why this model is not served, with
/// nothing computed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn covariance_step(
    x_hat: &[f64], template: &ModelParameters, model: &CompiledModel, population: &Population,
    eta_hats: &[DVector<f64>], kappas: &[Vec<DVector<f64>>], options: &FitOptions,
) -> Result<CovStepOutcome, String> {
    let timer = std::time::Instant::now();
    if template.mixture.is_some() {
        return Err("a [mixture] model".into());
    }
    if model.n_kappa > 0 {
        return Err("inter-occasion variability".into());
    }
    if model.has_non_gaussian() {
        return Err("a non-Gaussian endpoint".into());
    }
    if model.has_lagtime() {
        return Err("a model with a lag time".into());
    }
    if model.is_sde() {
        return Err("a [diffusion] model".into());
    }
    if !options.analytic_cov_hessian || crate::types::GradientMethod::forced_fd(model) {
        return Err("analytic derivatives switched off".into());
    }
    if eta_hats.len() != population.subjects.len() {
        return Err("no mode for every subject".into());
    }
    let n = x_hat.len();
    let PackedStart { fixed, .. } = pack_with_bounds(template);
    let free: Vec<usize> = (0..n).filter(|&i| !fixed[i]).collect();
    let p = free.len();
    let params = unpack_params(x_hat, template);
    let pt = PackedPoint::new(template, x_hat).ok_or("a parameter vector of another shape")?;
    let d = model.n_eta;
    let unit = |k: usize| (None, (0..d).map(|j| f64::from(j == k)).collect());
    let dirs: Vec<_> =
        free.iter().map(|&a| (Some(a), vec![0.0; d])).chain((0..d).map(unit)).collect();
    let l = &params.omega.chol;
    let identity = DMatrix::identity(d, d);
    let li = l.solve_lower_triangular(&identity).ok_or("a singular Omega")?;
    let precision = li.tr_mul(&li);
    let omega: Vec<(usize, usize)> = lower_tri_iter(d, params.omega.diagonal).collect();
    let n_theta = template.theta.len();
    let coords = (free.iter())
        .map(|&a| {
            if let Some(&(r, c)) = a.checked_sub(n_theta).and_then(|k| omega.get(k)) {
                let mut e = DMatrix::zeros(d, d);
                e[(r, c)] = if r == c { l[(r, c)] } else { 1.0 };
                return Coord::Omega(&li * e, r == c);
            }
            if a >= n_theta {
                let sigma = a < n_theta + omega.len() + params.sigma.values.len();
                return Coord::Data { sigma, scales: None };
            }
            // The effects whose mean is linear in this coordinate.
            let log = theta_packs_log(template.theta_lower[a]);
            let mut t = DVector::zeros(d);
            for (k, eta) in model.eta_names.iter().enumerate() {
                if let Some(mu) = model.mu_refs.get(eta) {
                    let linear = (mu.transform == MuTransform::Log) == log
                        && mu.transform != MuTransform::LogitProbability;
                    if linear && mu.theta_name == model.theta_names[a] {
                        t[k] = -1.0;
                    }
                }
            }
            if t.amax() > 0.0 {
                // `φ = η + μ(x)`: at fixed `φ`, `η` moves against `μ`.
                Coord::Mu(t)
            } else {
                Coord::Data { sigma: false, scales: None }
            }
        })
        .collect();
    let prior = Prior { li, precision };
    let doubled = params.sigma.values.iter().map(|s| 2.0 * s).collect();
    let problem = Problem { model, population, pt, dirs, coords, prior, doubled };
    // The posterior is the same whatever kernel fitted it: `hmc` wherever it serves.
    let sampling = FitOptions { saem_kernel: SaemKernel::Hmc, ..options.clone() };
    if p == 0 {
        return Ok(CovStepOutcome {
            matrix: Some(DMatrix::zeros(n, n)),
            method: Some(options.covariance_method),
            wall_time_secs: timer.elapsed().as_secs_f64(),
            ..CovStepOutcome::skipped()
        });
    }

    let n_subjects = population.subjects.len();
    let subjects: Vec<Option<Mutex<Subj>>> = crate::par::map(n_subjects, |i| {
        let subject = &population.subjects[i];
        let mode = stacked_mode(model, subject, &eta_hats[i], kappas.get(i))?;
        let (coords, field) = problem.at_mode(i, DVector::from_column_slice(&mode))?;
        #[rustfmt::skip]
        let chain = Sampler::new(
            model, population, i, &params, &eta_hats[i],
            kappas.get(i).map_or(&[][..], Vec::as_slice), &sampling,
            STREAM_TAG + std::env::var("SE_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(0) * 7919,
        );
        let prior =
            Prior { li: problem.prior.li.clone(), precision: problem.prior.precision.clone() };
        let halves = [Sums::new(p), Sums::new(p)];
        let second = Second::new(&coords, &prior);
        let zs = Vec::new();
        Some(Mutex::new(Subj { chain, coords, prior, second, field, halves, zs }))
    });
    let Some(subjects) = subjects.into_iter().collect::<Option<Vec<_>>>() else {
        return Err("no exact derivatives of the joint likelihood for some subject".into());
    };

    // A standard error from `N` subjects is itself known to about `1/√(2N)`: draw until the
    // Monte Carlo error is below that, in one block and then doubling, at most 16 blocks' worth
    // (our own choice: an error four times the target after the first block still reaches it).
    let target = 1.0 / (2.0 * n_subjects as f64).sqrt();
    let fixed_draws: Option<usize> = std::env::var("SE_DRAWS").ok().and_then(|s| s.parse().ok());
    let first = fixed_draws.unwrap_or(FIRST_DRAWS);
    let max_draws = fixed_draws.unwrap_or(16 * FIRST_DRAWS);
    let mut drawn = 0;
    let (info, score, s, error) = loop {
        let block = if drawn == 0 { first } else { drawn.min(max_draws - drawn) };
        let done = crate::par::map(n_subjects, |i| {
            if crate::cancel::is_cancelled(&options.cancel) {
                return None;
            }
            let mut state = subjects[i].lock().ok()?;
            problem.draw(i, &mut state, block)?;
            let data: Vec<bool> =
                state.coords.iter().map(|c| matches!(c, Coord::Data { .. })).collect();
            Some(estimates(&data, &state.halves))
        });
        if crate::cancel::is_cancelled(&options.cancel) {
            return Ok(CovStepOutcome::skipped());
        }
        let Some(done) = done.into_iter().collect::<Option<Vec<_>>>() else {
            return Err("no exact derivatives of the joint likelihood at some draw".into());
        };
        drawn += block;
        let mut info = DMatrix::zeros(p, p);
        let mut score = DVector::zeros(p);
        let mut s = DMatrix::zeros(p, p);
        let mut halves = Vec::with_capacity(n_subjects);
        for (g, i, diff) in done {
            s.ger(1.0, &g, &g, 1.0);
            score += g;
            info += i;
            halves.push(diff);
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
        let error = monte_carlo_error(&info, &halves);
        if std::env::var("SE_TIME").is_ok() {
            eprintln!(
                "SE_TIME drawn {drawn} wall {:.2}s reported error {error:?} target {target:.3} sample/grad/pass {:?}",
                timer.elapsed().as_secs_f64(),
                T.each_ref().map(|t| t.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9)
            );
        }
        if std::env::var("SE_STATS").is_ok() {
            // ESS per draw of each effect, initial positive sequence, mean over subjects.
            let mut ess = vec![0.0; d];
            for m in &subjects {
                let st = m.lock().unwrap();
                for (k, ess) in ess.iter_mut().enumerate() {
                    let x: Vec<f64> = st.zs.iter().skip(k).step_by(d).copied().collect();
                    let n = x.len();
                    let mean = x.iter().sum::<f64>() / n as f64;
                    let c = |l: usize| {
                        (0..n - l).map(|i| (x[i] - mean) * (x[i + l] - mean)).sum::<f64>()
                            / n as f64
                    };
                    let (c0, mut tau, mut l) = (c(0), -1.0, 0);
                    while l + 1 < n {
                        let pair = (c(l) + c(l + 1)) / c0;
                        if pair <= 0.0 {
                            break;
                        }
                        tau += 2.0 * pair;
                        l += 2;
                    }
                    *ess += 1.0 / f64::max(tau, 1.0) / n_subjects as f64;
                }
            }
            eprintln!(
                "SE_STATS ess/draw {:?}",
                ess.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>()
            );
        }
        if drawn >= max_draws || error.is_some_and(|e| e <= target) {
            break (info, score, s, error);
        }
    };

    let units = free_coordinate_units(template, x_hat, &free, &model.nn_weight_theta_ranges());
    let mut warnings = Vec::new();
    if !error.is_some_and(|e| e <= target || fixed_draws.is_some()) {
        let reached = error.map_or_else(
            || "the observed information is not positive definite".to_string(),
            |e| format!("their Monte Carlo error is still {:.0}%", 100.0 * e),
        );
        warnings.push(format!(
            "SAEM standard errors: after {drawn} draws per subject, the most this pass takes, \
             {reached} (target {:.0}%), so none are reported.",
            100.0 * target
        ));
        return Ok(CovStepOutcome {
            method: published_covariance_method(None, options.covariance_method),
            wall_time_secs: timer.elapsed().as_secs_f64(),
            warnings,
            ..CovStepOutcome::skipped()
        });
    }
    let clean = |m: &DMatrix<f64>, units: &[CoordUnits]| {
        invert_psd_with_floor_unit_free(m, units).filter(|i| i.n_clipped == 0).map(|i| i.inverse)
    };
    let inverse = clean(&info, &units);
    let mut method = options.covariance_method;
    if inverse.is_none() && method != CovarianceMethod::CrossProduct {
        warnings.push(
            "SAEM standard errors: the observed information is not positive definite at the \
             estimates, so they are those of covariance_method = s, from the same draws."
                .into(),
        );
        method = CovarianceMethod::CrossProduct;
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
    if cov.is_none() {
        warnings.push(s_singular_msg(
            &s,
            &units,
            &free_coordinate_names(template, &free),
            n_subjects,
        ));
        fallback = build_non_pd_fallback_proposal(&(&info * 2.0), &free, n, 4.0, &units).into();
    }

    // The Newton decrement of the OFV at the estimates, on SAEM's own likelihood.
    let decrement = inverse
        .filter(|_| model.priors.is_empty())
        .map(|i| newton_decrement(&(score * 2.0), &(i * 0.5)));
    if let Some(d) = decrement.filter(|&d| decrement_is_non_stationary(d)) {
        warnings.push(format!(
            "SAEM stopped short of its maximum likelihood estimate: a Newton step on its own \
             likelihood is predicted to lower the OFV by {d:.2}. The standard errors are taken \
             at the reported estimates. Raise n_exploration / n_convergence."
        ));
    }
    if options.verbose {
        eprintln!("  [covariance] Louis' formula, {drawn} draws per subject");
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
