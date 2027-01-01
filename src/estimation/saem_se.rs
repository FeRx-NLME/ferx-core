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

use crate::estimation::agq::gauss_hermite;
use crate::estimation::cov_diagnostics::{decrement_is_non_stationary, newton_decrement};
use crate::estimation::covariance::{
    build_non_pd_fallback_proposal, combine_covariance, condition_on_held, embed_free,
    free_coordinate_names, free_coordinate_units, held_free_positions,
    invert_psd_with_floor_unit_free, published_covariance_method, s_singular_msg, stacked_mode,
    CoordUnits, CovStepOutcome,
};
use crate::estimation::parameterization::{
    lower_tri_iter, pack_with_bounds, packed_segments, theta_packs_log, unpack_params, PackedStart,
};
use crate::estimation::saem_conddist::Sampler;
use crate::sens::ode_provider::adjoint::hessian::subject_joint_derivatives;
use crate::sens::ode_provider::adjoint::PackedPoint;
use crate::stats::likelihood::individual_nll;
use crate::types::*;
use ferx_model::internal::*;
use nalgebra::{DMatrix, DVector};
use std::ops::AddAssign;
use std::sync::Mutex;

/// Purpose tag of this pass's random number streams.
const STREAM_TAG: u64 = 555_000_000;

/// Draws per subject before the reported error is first read. Not derived: at 100 and 200 draws
/// the two halves of a chain reported two thirds of the true error on the 11-state model.
const FIRST_DRAWS: usize = 250;

/// Gauss-Hermite nodes per effect, by the number of effects, for a subject with at most two:
/// its expectations are then integrals and no draws are needed. Checked against a dense grid
/// on single-event subjects, whose posteriors are the least normal.
const NODES: [usize; 2] = [31, 21];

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

/// `N(0, LL')` on the effects: `L⁻¹` and `Ω⁻¹`.
struct Prior {
    li: DMatrix<f64>,
    precision: DMatrix<f64>,
}

impl Prior {
    /// `∂U/∂x_a` at the effects `eta`, for a coordinate of the prior.
    fn score(&self, c: &Coord, eta: &DVector<f64>) -> Option<f64> {
        match c {
            Coord::Mu(t, _) => Some(t.dot(&(&self.precision * eta))),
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
            Coord::Mu(t, _) => Some(&self.precision * t),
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
        Second { t, mu, curved, omega }
    }

    /// `U_ab` for `b` of the prior, from the draw's cross derivatives `w` (one column each).
    fn at(&self, prior: &Prior, eta: &DVector<f64>, w: &DMatrix<f64>) -> DMatrix<f64> {
        let a = self.t.tr_mul(w);
        let mut u = &a + a.transpose() - &self.mu;
        let z = &prior.li * eta;
        // `−(∂²μ/∂x²)'Ω⁻¹η`, which is the score again.
        for &k in &self.curved {
            u[(k, k)] += self.t.column(k).dot(&(&prior.precision * eta));
        }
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

    /// One draw or node of weight `w` and its `q`.
    fn add(&mut self, draw: &Draw, field: &Field, q: &DMatrix<f64>, w: f64) {
        let tilde = draw.tilde(field);
        self.n += w;
        self.ss.ger(w, &tilde, &draw.score, 1.0);
        self.s += tilde * w;
        self.q += q * w;
    }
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
    /// A root of the inverse Hessian at the mode.
    root: DMatrix<f64>,
    /// The free coordinates, then the subject's random effects.
    dirs: Vec<(Option<usize>, Vec<f64>)>,
}

impl Local {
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

    /// `U_ab + v_a·U_zb` for every `b` of the prior; the other columns are zero.
    fn prior_pairs(&self, z: &DVector<f64>, v: &DMatrix<f64>) -> DMatrix<f64> {
        let mut cross = DMatrix::zeros(z.len(), self.coords.len());
        for (a, coord) in self.coords.iter().enumerate() {
            if let Some(w) = self.prior.cross(coord, z) {
                cross.set_column(a, &w);
            }
        }
        self.second.at(&self.prior, z, &cross) + v.tr_mul(&cross)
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
    /// `None`: integrated by quadrature.
    chain: Option<Sampler<'a>>,
    local: Local,
    halves: [Sums; 2],
}

struct Problem<'a> {
    model: &'a CompiledModel,
    template: &'a ModelParameters,
    population: &'a Population,
    params: ModelParameters,
    pt: PackedPoint<'a>,
    free: Vec<usize>,
    /// `2σ`.
    doubled: Vec<f64>,
}

impl Problem<'_> {
    /// A subject's prior at `d` effects, `[η, κ_1, …, κ_K]`, and what each free coordinate is
    /// to it.
    fn local_prior(&self, d: usize) -> Option<(Vec<Coord>, Vec<(usize, Vec<usize>)>, Prior)> {
        let (model, params, template) = (self.model, &self.params, self.template);
        let (n_eta, n_kappa) = (model.n_eta, model.n_kappa);
        let seg = packed_segments(template);
        // Ω's blocks: where each repeats along the diagonal.
        let iov = params.omega_iov.as_ref();
        let occasions: Vec<usize> =
            (0..(d - n_eta) / n_kappa.max(1)).map(|k| n_eta + k * n_kappa).collect();
        let mut l = DMatrix::zeros(d, d);
        l.view_mut((0, 0), (n_eta, n_eta)).copy_from(&params.omega.chol);
        for &at in &occasions {
            l.view_mut((at, at), (n_kappa, n_kappa)).copy_from(&iov?.chol);
        }
        let li = l.solve_lower_triangular(&DMatrix::identity(d, d))?;
        let precision = li.tr_mul(&li);
        let entry = |a: usize| {
            let find = |start: usize, n: usize, diagonal: bool, at: &[usize]| {
                let (r, c) = lower_tri_iter(n, diagonal).nth(a.checked_sub(start)?)?;
                let mut e = DMatrix::zeros(d, d);
                for &k in at {
                    e[(k + r, k + c)] = if r == c { l[(k + r, k + c)] } else { 1.0 };
                }
                Some(Coord::Omega(&li * e, r == c))
            };
            let iov_start = seg.theta + seg.omega + seg.sigma;
            find(seg.theta, n_eta, params.omega.diagonal, &[0])
                .filter(|_| a < seg.theta + seg.omega)
                .or_else(|| {
                    find(iov_start, n_kappa, iov?.diagonal, &occasions)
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
                let reads = |eta: &String| {
                    model.mu_refs.get(eta).is_some_and(|mu| &mu.theta_name == name)
                        || (model.covariate_mu_refs.iter())
                            .any(|c| &c.eta_name == eta && c.theta_names.contains(name))
                };
                let etas: Vec<usize> = (0..n_eta).filter(|&j| reads(&model.eta_names[j])).collect();
                if !etas.is_empty() {
                    typical.push((k, etas));
                }
                Coord::Data { sigma: false, scales: None }
            })
            .collect();
        Some((coords, typical, Prior { li, precision }))
    }

    /// A subject's coordinates and field at its mode. A coordinate keeps its closed form only
    /// where `U_a` agrees with it at the mode and beside it: the data do not read it then.
    fn local(&self, i: usize, mode: DVector<f64>) -> Option<Local> {
        let d = mode.len();
        let p = self.free.len();
        let subject = &self.population.subjects[i];
        let (closed, typical, prior) = self.local_prior(d)?;
        let unit = |k: usize| (None, (0..d).map(|j| f64::from(j == k)).collect());
        let dirs: Vec<(Option<usize>, Vec<f64>)> =
            self.free.iter().map(|&a| (Some(a), vec![0.0; d])).chain((0..d).map(unit)).collect();
        let joint = |z: &DVector<f64>, second| {
            subject_joint_derivatives(self.model, subject, &self.pt, z.as_slice(), &dirs, second)
        };
        let (g, h) = joint(&mode, true)?;
        let h = h?;
        let hz = h.view((p, p), (d, d)).into_owned();
        // Not positive definite: the prior's covariance, the mean is exact for any field.
        let c = hz
            .clone()
            .cholesky()
            .map_or_else(|| prior.precision.clone().try_inverse(), |chol| Some(chol.inverse()))?;
        // The mode, and points beside it for what has to hold away from it too.
        let sd = DVector::from_fn(d, |k, _| 0.5 * c[(k, k)].max(0.0).sqrt());
        let most = typical.iter().map(|t| t.1.len()).max().unwrap_or(1);
        let mut at = vec![(mode.clone(), g.clone())];
        for point in 0..=most {
            let z = match point {
                0 => &mode + &sd,
                1 => &mode - &sd,
                k => {
                    let mut z = mode.clone();
                    z[(k - 2) % d] += 2.0 * sd[(k - 2) % d];
                    z
                }
            };
            let g = joint(&z, false)?.0;
            at.push((z, g));
        }
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-7 * (1.0 + b.abs());
        let mut coords: Vec<Coord> = closed;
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
        for (a, etas) in &typical {
            let (a, m) = (*a, etas.len());
            let data_g = DMatrix::from_fn(at.len(), m, |n, j| {
                let (z, g) = &at[n];
                g[p + etas[j]] - prior.precision.row(etas[j]).transpose().dot(z)
            });
            let u_a = DVector::from_fn(at.len(), |n, _| at[n].1[a]);
            let svd = data_g.clone().svd(true, true);
            let Ok(dmu) = svd.solve(&u_a, 1e-12 * svd.singular_values.max()) else { continue };
            if !(&data_g * &dmu - &u_a).iter().zip(u_a.iter()).all(|(r, &u)| near(u + r, u)) {
                continue;
            }
            let mut t = DVector::zeros(d);
            for (j, &k) in etas.iter().enumerate() {
                t[k] = -dmu[j];
            }
            // `U_aa` at fixed `φ`: along `(e_a, t)`.
            let found = h[(a, a)]
                + 2.0 * (0..d).map(|k| h[(a, p + k)] * t[k]).sum::<f64>()
                + t.dot(&(&hz * &t));
            let flat = t.dot(&(&prior.precision * &t));
            let score = t.dot(&(&prior.precision * &mode));
            let bend = [(false, flat), (true, flat + score)];
            if let Some(&(bend, _)) = bend.iter().find(|(_, want)| near(found, *want)) {
                coords[a] = Coord::Mu(t, bend);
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
        let field = Field::new(mode, &c, &b, &curve);
        let second = Second::new(&coords, &prior);
        let root = c.clone().cholesky()?.l();
        Some(Local { coords, prior, second, field, root, dirs })
    }

    /// The pairs of data coordinates of `q`: the second derivative along `(v_a, e_a)` and
    /// `e_b`. A lone residual scale needs none: by parts `E[v_a·U_za] = E[(S~_a − S_a) S_a]`,
    /// which leaves plain Louis for its own entry.
    fn data_pairs(
        &self, i: usize, local: &Local, z: &DVector<f64>, draw: &Draw, q: &mut DMatrix<f64>,
    ) -> Option<()> {
        let data = local.data();
        match data[..] {
            [] => return Some(()),
            [a] if local.lone(a, draw, q) => return Some(()),
            _ => {}
        }
        let d = z.len();
        let along = |a: usize, v: Vec<f64>| (local.dirs[a].0, v);
        let dirs: Vec<_> = (data.iter())
            .map(|&a| along(a, draw.v.column(a).iter().copied().collect()))
            .chain(data.iter().map(|&a| along(a, vec![0.0; d])))
            .collect();
        let subject = &self.population.subjects[i];
        let (_, h) =
            subject_joint_derivatives(self.model, subject, &self.pt, z.as_slice(), &dirs, true)?;
        let h = h?;
        for (j, &a) in data.iter().enumerate() {
            for (k, &b) in data.iter().enumerate() {
                q[(a, b)] = h[(j, data.len() + k)];
            }
        }
        Some(())
    }

    /// `∇_z U` and the scores at `z` by the adjoint.
    fn scores(
        &self, i: usize, local: &Local, z: &DVector<f64>,
    ) -> Option<(DVector<f64>, DVector<f64>)> {
        let (p, d) = (self.free.len(), z.len());
        let subject = &self.population.subjects[i];
        let (g, _) = subject_joint_derivatives(
            self.model,
            subject,
            &self.pt,
            z.as_slice(),
            &local.dirs,
            false,
        )?;
        let gz = DVector::from_column_slice(&g[p..p + d]);
        let score = DVector::from_fn(p, |a, _| match &local.coords[a] {
            Coord::Mu(t, _) => g[a] + t.dot(&gz),
            _ => g[a],
        });
        Some((gz, score))
    }

    /// Adds the point `z` of weight `w` to `sums`.
    #[allow(clippy::too_many_arguments)]
    fn weigh(
        &self, i: usize, local: &Local, z: &DVector<f64>, gz: DVector<f64>, score: DVector<f64>,
        sums: &mut Sums, w: f64,
    ) -> Option<()> {
        let draw = Draw { v: local.field.at(z), score, gz };
        let mut q = local.prior_pairs(z, &draw.v);
        self.data_pairs(i, local, z, &draw, &mut q)?;
        sums.add(&draw, &local.field, &q, w);
        Some(())
    }

    /// Subject `i`'s expectations by Gauss-Hermite quadrature around its mode, both halves the
    /// same: there is no Monte Carlo error.
    fn integrate(&self, i: usize, s: &mut Subj<'_>) -> Option<()> {
        let local = &s.local;
        let d = local.field.mode.len();
        let (x, w) = gauss_hermite(NODES[d - 1]);
        let subject = &self.population.subjects[i];
        let (theta, omega, sigma) = (&self.params.theta, &self.params.omega, &self.params.sigma);
        let nodes: Vec<(DVector<f64>, f64)> = (0..x.len().pow(d as u32))
            .map(|n| {
                let at = |k: usize| n / x.len().pow(k as u32) % x.len();
                let xi = DVector::from_fn(d, |k, _| x[at(k)]);
                let z = &local.field.mode + &local.root * &xi * std::f64::consts::SQRT_2;
                let u =
                    individual_nll(self.model, subject, theta, z.as_slice(), omega, &sigma.values);
                let lw = (0..d).map(|k| w[at(k)].ln()).sum::<f64>() + xi.norm_squared() - u;
                (z, if lw.is_finite() { lw } else { f64::NEG_INFINITY })
            })
            .collect();
        let top = nodes.iter().map(|n| n.1).fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = nodes.iter().map(|n| (n.1 - top).exp()).sum();
        let mut sums = Sums::new(self.free.len());
        for (z, lw) in &nodes {
            // A node below rounding of the sum also need not be one the solver can take.
            let w = (lw - top).exp() / total;
            if w > 1e-17 {
                let (gz, score) = self.scores(i, local, z)?;
                self.weigh(i, local, z, gz, score, &mut sums, w)?;
            }
        }
        s.halves = [sums.clone(), sums];
        Some(())
    }

    /// `block` more draws of subject `i`, the first half of them into the first half.
    fn draw(&self, i: usize, s: &mut Subj<'_>, block: usize) -> Option<()> {
        let Some(chain) = s.chain.as_mut() else {
            return if s.halves[0].n > 0.0 { Some(()) } else { self.integrate(i, s) };
        };
        let p = self.free.len();
        let data = s.local.data();
        // Every coordinate closed or a lone residual scale: the transition that made the draw
        // has all that is left, `∂U/∂z` and `e'e` (from the data term at `σ` and at `2σ`).
        let reuse = data.len() <= 1
            && (data.iter())
                .all(|&a| matches!(s.local.coords[a], Coord::Data { scales: Some(_), .. }));
        for n in 0..block {
            let z = DVector::from_vec(chain.draw());
            let (gz, score) = match chain.last(&self.doubled).filter(|_| reuse) {
                Some((gz, at, at_doubled)) => {
                    // The closed `U_a` at fixed `η` plus `t·g` is the prior's own `t'Ω⁻¹η`,
                    // the score at fixed `φ`.
                    let score = DVector::from_fn(p, |a, _| match &s.local.coords[a] {
                        Coord::Data { scales: Some(n), .. } => {
                            n - 8.0 / 3.0 * (at - at_doubled + n * std::f64::consts::LN_2)
                        }
                        c => s.local.prior.score(c, &z).unwrap_or(0.0),
                    });
                    (DVector::from_column_slice(gz), score)
                }
                None => self.scores(i, &s.local, &z)?,
            };
            let half = usize::from(n >= block - block / 2);
            self.weigh(i, &s.local, &z, gz, score, &mut s.halves[half], 1.0)?;
        }
        Some(())
    }
}

/// The largest relative Monte Carlo error of a standard error, from the two halves of every
/// subject's chain: `√(Σᵢ (c'(I_i1 − I_i2)c)² / 4) / (2 C_aa)`, `c` column `a` of `C = I⁻¹`.
fn monte_carlo_error(info: &DMatrix<f64>, halves: &[DMatrix<f64>]) -> Option<f64> {
    // Integrated subjects only: an `I` that is not positive definite is then the estimate's,
    // and no more work changes it.
    if halves.iter().all(|d| d.iter().all(|&v| v == 0.0)) {
        return Some(0.0);
    }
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
    if model.has_nested_levels() {
        return Err("nested occasion levels".into());
    }
    if model.has_lagtime() {
        return Err("a model with a lag time".into());
    }
    // The closed forms take the random effects to be normal.
    if !model.eta_densities.is_empty() || !model.kappa_densities.is_empty() {
        return Err("a non-normal random-effect distribution".into());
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
    let doubled = params.sigma.values.iter().map(|s| 2.0 * s).collect();
    // The posterior is the same whatever kernel fitted it: `hmc` wherever it serves.
    let sampling = FitOptions { saem_kernel: SaemKernel::Hmc, ..options.clone() };
    let problem = Problem { model, template, population, params, pt, free: free.clone(), doubled };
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
        let local = problem.local(i, DVector::from_column_slice(&mode))?;
        let integrated = model.n_kappa == 0 && local.field.mode.len() <= NODES.len();
        #[rustfmt::skip]
        let chain = (!integrated).then(|| Sampler::new(
            model, population, i, &problem.params, &eta_hats[i],
            kappas.get(i).map_or(&[][..], Vec::as_slice), &sampling, STREAM_TAG,
        ));
        Some(Mutex::new(Subj { chain, local, halves: [Sums::new(p), Sums::new(p)] }))
    });
    let Some(subjects) = subjects.into_iter().collect::<Option<Vec<_>>>() else {
        return Err("no exact derivatives of the joint likelihood for some subject".into());
    };

    // A standard error from `N` subjects is itself known to about `1/√(2N)`: draw until the
    // Monte Carlo error is below that, in one block and then doubling, at most 16 blocks' worth
    // (our own choice: an error four times the target after the first block still reaches it).
    let target = 1.0 / (2.0 * n_subjects as f64).sqrt();
    let max_draws = 16 * FIRST_DRAWS;
    let mut drawn = 0;
    let (info, score, s, error) = loop {
        let block = if drawn == 0 { FIRST_DRAWS } else { drawn.min(max_draws - drawn) };
        let done = crate::par::map(n_subjects, |i| {
            if crate::cancel::is_cancelled(&options.cancel) {
                return None;
            }
            let mut state = subjects[i].lock().ok()?;
            problem.draw(i, &mut state, block)?;
            let data: Vec<bool> =
                state.local.coords.iter().map(|c| matches!(c, Coord::Data { .. })).collect();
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
        if drawn >= max_draws || error.is_some_and(|e| e <= target) {
            break (info, score, s, error);
        }
    };

    let units = free_coordinate_units(template, x_hat, &free, &model.nn_weight_theta_ranges());
    let mut warnings = Vec::new();
    if !error.is_some_and(|e| e <= target) {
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
             estimates, so they are those of covariance_method = s, from the same SAEM scores."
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
            "W_COV_NON_STATIONARY_ESTIMATE: SAEM stopped short of the maximum of its likelihood: a Newton step \
             on it is predicted to lower the OFV by {d:.2}. The standard errors are taken \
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
            let prior = Prior { li: li.clone(), precision: precision.clone() };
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
            let second = Second::new(&coords, &prior);
            let root = root.clone();
            let local = Local { coords, prior, second, field, root, dirs: Vec::new() };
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
                    let mut q = local.prior_pairs(&eta, &v);
                    let draw = Draw { v, score, gz };
                    assert!(local.lone(5, &draw, &mut q));
                    if multiple == 1.0 {
                        let tilde = draw.tilde(&local.field);
                        let first = first.get_or_insert_with(|| tilde.clone());
                        assert!((&tilde - &*first).amax() < 1e-10, "S~ moves: {tilde} {first}");
                    }
                    sums.add(&draw, &local.field, &q, 1.0);
                }
            }
            let data = [false, false, false, false, false, true];
            let (_, info, _) = estimates(&data, &[sums.clone(), sums]);
            let off = (&info - &truth).amax();
            assert!(off < 1e-5, "field x{multiple}: {off:e}\n{info}{truth}");
        }
    }
}
