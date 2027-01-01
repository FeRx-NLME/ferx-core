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
use crate::estimation::mixture::{class_params, class_route, mixture_ofv_cached};
use crate::estimation::parameterization::{
    lower_tri_iter, pack_params, pack_with_bounds, packed_segments, rho_packed_start,
    theta_packs_log, unpack_params, PackedStart,
};
use crate::estimation::saem::closed_form_mu_ref;
use crate::estimation::saem_conddist::Sampler;
use crate::estimation::saem_levels as levels;
use crate::parser::model_parser::{eval_mixing_log_probs, mixing_logp_derivs, MixtureClassGuard};
use crate::sens::ode_provider::adjoint::hessian::subject_joint_derivatives;
use crate::sens::ode_provider::adjoint::PackedPoint;
use crate::stats::eta_density::{add_half_grad, add_half_grad_hess, layout_groups, EtaDensity};
use crate::stats::likelihood::{individual_nll, individual_nll_iov};
use crate::types::*;
use ferx_model::dist::StandardNormal;
use ferx_model::internal::*;
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::borrow::Cow;
use std::ops::AddAssign;
use std::sync::Mutex;

/// Purpose tag of this pass's random number streams.
const STREAM_TAG: u64 = 555_000_000;

/// Draws per subject at most, over both chains; a grid has at most as many nodes. A bound on
/// cost alone: reaching it reports no standard errors, never less accurate ones.
const MAX_DRAWS: usize = 4000;
const WEIGHT_TAG: u64 = 0x5745_4947;

/// Nodes per effect of the first Gauss-Hermite rule, the smallest exact on a normal posterior
/// for the products of two quadratic scores. The next has `2n − 1`.
const FIRST_NODES: usize = 3;

/// Effects up to which a subject is integrated on a grid: `n^d` is then fewer evaluations than
/// the draws. A matter of cost only, both ways meet the same error target.
const GRID_DIMS: usize = 2;

/// Nodes per effect of the finest rule a subject of `d` effects takes.
fn max_nodes(d: usize) -> usize {
    let mut n = FIRST_NODES;
    while (2 * n - 1).pow(d as u32) <= MAX_DRAWS {
        n = 2 * n - 1;
    }
    n
}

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
        let mu = match prior.shape {
            None => Cow::Borrowed(&self.mu),
            Some(_) => Cow::Owned(self.t.transpose() * prior.curvature(eta).as_ref() * &self.t),
        };
        let mut u = &a + a.transpose() - mu.as_ref();
        let z = &prior.li * eta;
        // `−(∂²μ/∂x²)'Ω⁻¹η`, which is the score again.
        for &k in &self.curved {
            u[(k, k)] += self.t.column(k).dot(&prior.gradient(eta));
        }
        for (i, j, quad, k) in &self.omega {
            u[(*i, *j)] += z.dot(&(quad * &z)) + k;
        }
        u
    }
}

/// The field `v_a(z) = l_a + B_a (z − m)` of every coordinate, from the slopes `b` (one column
/// each) and curvatures `g` of the scores at the mode.
#[derive(Clone)]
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
    /// Of `S`.
    g: DVector<f64>,
    ss: DMatrix<f64>,
    q: DMatrix<f64>,
}

impl Sums {
    fn new(p: usize) -> Sums {
        let (v, m) = (DVector::zeros(p), DMatrix::zeros(p, p));
        Sums { n: 0.0, s: v.clone(), g: v, ss: m.clone(), q: m }
    }

    /// One draw or node of weight `w` and its `q`.
    fn add(&mut self, draw: &Draw, field: &Field, q: &DMatrix<f64>, w: f64) {
        let tilde = draw.tilde(field);
        self.n += w;
        self.ss.ger(w, &tilde, &draw.score, 1.0);
        self.s += tilde * w;
        self.g += &draw.score * w;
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
fn estimates(data: &[bool], h: &[Moments; 2]) -> (DVector<f64>, DMatrix<f64>, DMatrix<f64>) {
    let p = data.len();
    let orient = |j: DMatrix<f64>| {
        let j =
            DMatrix::from_fn(p, p, |a, b| if data[b] && !data[a] { j[(b, a)] } else { j[(a, b)] });
        (&j + j.transpose()) * 0.5
    };
    let part = |k: usize| &h[k].q - &h[k].ss;
    // `E S E S'` from the two halves of the chain: no bias from the autocorrelation within one.
    let product = &h[0].s * h[1].s.transpose();
    let info = orient((part(0) + part(1)) * 0.5 + (&product + product.transpose()) * 0.5);
    let one = |k: usize| part(k) + &h[k].s * h[k].s.transpose();
    let diff = orient(one(0) - one(1));
    ((&h[0].s + &h[1].s) * 0.5, info, diff)
}

/// `E S~`, `E S~ S'` and `E q` of a subject in the free coordinates of the fit, over its classes.
struct Moments {
    s: DVector<f64>,
    ss: DMatrix<f64>,
    q: DMatrix<f64>,
}

impl Moments {
    /// Adds a class of posterior probability `w`: `to` places its coordinates, `pi` and
    /// `d2pi` are the derivatives of `−ln p(class)`.
    fn add(&mut self, sums: &Sums, w: f64, to: &[usize], pi: &DVector<f64>, d2pi: &DMatrix<f64>) {
        let p = self.s.len();
        let place = |v: &DVector<f64>| {
            let mut out = DVector::zeros(p);
            for (k, &a) in to.iter().enumerate() {
                out[a] += v[k];
            }
            out
        };
        let (tilde, plain) = (place(&sums.s) / sums.n, place(&sums.g) / sums.n);
        for (k, &a) in to.iter().enumerate() {
            for (j, &b) in to.iter().enumerate() {
                self.ss[(a, b)] += w * sums.ss[(k, j)] / sums.n;
                self.q[(a, b)] += w * sums.q[(k, j)] / sums.n;
            }
        }
        self.ss.ger(w, &tilde, pi, 1.0);
        self.ss.ger(w, pi, &(&plain + pi), 1.0);
        self.s += (tilde + pi) * w;
        self.q += d2pi * w;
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
    /// Two independent chains. `None`: integrated on a grid.
    chain: Option<[Sampler<'a>; 2]>,
    local: Local,
    /// The sums of each chain, or twice those of the grid.
    halves: [Sums; 2],
    /// `ln ∫ e^{−U}` in its class, per half; 0 without a mixture.
    ln_m: [f64; 2],
    /// Nodes per effect of the grid, and the sums and `ln_m` of the rule before it.
    nodes: usize,
    coarse: Option<(Sums, f64)>,
    weights: Option<[Weights; 2]>,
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
}

impl Problem<'_> {
    /// A subject's prior at `d` effects, `[η, κ blocks]` (a block per occasion, or per group
    /// of each nested level), and what each free coordinate is to it.
    #[allow(clippy::type_complexity)]
    fn local_prior(
        &self, i: usize, d: usize,
    ) -> Option<(Vec<Coord>, Vec<(usize, Vec<usize>)>, Prior)> {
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
                    typical.extend(mapped.map(|&j| (k, vec![j])));
                } else {
                    typical.push((k, etas));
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
            let Ok(dmu) = svd.solve(&u_a, rank) else { continue };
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
            let flat = t.dot(&(prior.curvature(&mode).as_ref() * &t));
            let score = t.dot(&prior.gradient(&mode));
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
        let mut field = Field::new(mode, &c, &b, &curve);
        // Integration by parts needs a likelihood that is continuous along the effect.
        for (k, _) in (self.jumps(i, d).iter().enumerate()).filter(|(_, &j)| j) {
            field.l.row_mut(k).fill(0.0);
            field.b.iter_mut().for_each(|b| b.row_mut(k).fill(0.0));
        }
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
        let (_, h) = self.derivatives(i, z, &dirs, true)?;
        let h = h?;
        for (j, &a) in data.iter().enumerate() {
            for (k, &b) in data.iter().enumerate() {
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
        subject_joint_derivatives(self.model, subject, &self.pt, &cells, dirs, second)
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

    /// The nodes of the `n`-point Gauss-Hermite rule about subject `i`'s mode with the logs of
    /// their weights, their largest, and `ln ∫ e^{−U}`.
    fn nodes(&self, i: usize, local: &Local, n: usize) -> (Vec<(DVector<f64>, f64)>, f64, f64) {
        let d = local.field.mode.len();
        let (x, w) = gauss_hermite(n);
        let nodes: Vec<(DVector<f64>, f64)> = (0..n.pow(d as u32))
            .map(|m| {
                let at = |k: usize| m / n.pow(k as u32) % n;
                let xi = DVector::from_fn(d, |k, _| x[at(k)]);
                let z = &local.field.mode + &local.root * &xi * std::f64::consts::SQRT_2;
                let lw = (0..d).map(|k| w[at(k)].ln()).sum::<f64>() + xi.norm_squared()
                    - self.nll(i, &z);
                (z, if lw.is_finite() { lw } else { f64::NEG_INFINITY })
            })
            .collect();
        let top = nodes.iter().map(|n| n.1).fold(f64::NEG_INFINITY, f64::max);
        let volume = 0.5 * d as f64 * std::f64::consts::LN_2
            + local.root.diagonal().iter().map(|v| v.ln()).sum::<f64>();
        let ln = ln_sum(nodes.iter().map(|n| n.1)) + volume;
        (nodes, top, ln)
    }

    /// Adds draws to `w` until it has `n`, and returns `ln ∫ e^{−U}`.
    fn weight_draws(&self, i: usize, local: &Local, w: &mut Weights, n: usize) -> f64 {
        let d = local.field.mode.len();
        let half_ln_tau = 0.5 * std::f64::consts::TAU.ln();
        let precision = &local.prior.precision;
        let prior_root = precision.clone().cholesky().map(|c| c.l());
        let Some(prior_root) = prior_root else { return f64::NAN };
        let ln_det = |m: &DMatrix<f64>| m.diagonal().iter().map(|v| v.ln()).sum::<f64>();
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
        ln_sum(w.logs.iter().copied()) - (w.logs.len() as f64).ln()
    }

    /// Subject `i`'s expectations by the `n`-point rule, and `ln ∫ e^{−U}`.
    fn integrate(&self, i: usize, local: &Local, n: usize) -> Option<(Sums, f64)> {
        let (nodes, top, ln) = self.nodes(i, local, n);
        let total: f64 = nodes.iter().map(|n| (n.1 - top).exp()).sum();
        let mut sums = Sums::new(self.free.len());
        for (z, lw) in &nodes {
            // A node below rounding of the sum also need not be one the solver can take.
            let w = (lw - top).exp() / total;
            if w > f64::EPSILON {
                let (gz, score) = self.scores(i, local, z)?;
                self.weigh(i, local, z, gz, score, &mut sums, w)?;
            }
        }
        Some((sums, ln))
    }

    /// Brings subject `i` to `draws` draws per chain, or to the rule of `nodes` nodes.
    fn draw(&self, i: usize, s: &mut Subj<'_>, draws: usize, nodes: usize) -> Option<()> {
        let Some(chains) = s.chain.as_mut() else {
            let nodes = nodes.min(max_nodes(s.local.field.mode.len()));
            while s.nodes < nodes {
                let n = if s.nodes == 0 { FIRST_NODES } else { 2 * s.nodes - 1 };
                let (sums, ln) = self.integrate(i, &s.local, n)?;
                let before = std::mem::replace(&mut s.halves, [sums.clone(), sums]);
                s.coarse = (s.nodes > 0).then(|| (before[0].clone(), s.ln_m[0]));
                s.ln_m = [if s.weights.is_some() { ln } else { 0.0 }; 2];
                s.nodes = n;
            }
            return Some(());
        };
        if let Some(weights) = s.weights.as_mut() {
            for (ln_m, w) in s.ln_m.iter_mut().zip(weights) {
                *ln_m = self.weight_draws(i, &s.local, w, draws);
            }
        }
        let p = self.free.len();
        let data = s.local.data();
        // Every coordinate closed or a lone residual scale: the transition that made the draw
        // has all that is left, `∂U/∂z` and `e'e` (from the data term at `σ` and at `2σ`).
        let reuse = data.len() <= 1
            && (data.iter())
                .all(|&a| matches!(s.local.coords[a], Coord::Data { scales: Some(_), .. }));
        for (chain, sums) in chains.iter_mut().zip(&mut s.halves) {
            while sums.n < draws as f64 {
                let subject = &self.population.subjects[i];
                let z = DVector::from_vec(levels::compact(self.model, subject, chain.draw()));
                let (gz, score) = match chain.last(&self.doubled).filter(|_| reuse) {
                    Some((gz, at, at_doubled)) => {
                        // The closed `U_a` at fixed `η` plus `t·g` is the prior's own
                        // `t'Ω⁻¹η`, the score at fixed `φ`.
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
                self.weigh(i, &s.local, &z, gz, score, sums, 1.0)?;
            }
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
    joint.map(|v| (v - total).exp()).collect()
}

/// `Err`: why this model is not served, with nothing computed.
#[allow(clippy::too_many_arguments)]
fn setup<'a>(
    template: &'a ModelParameters, model: &'a CompiledModel, population: &'a Population,
    params: &ModelParameters, classes: &'a [(ModelParameters, Vec<f64>)], free: &[usize],
    eta_hats: &[DVector<f64>], kappas: &[Vec<DVector<f64>>], sampling: &'a FitOptions,
) -> Result<Setup<'a>, String> {
    if !sampling.analytic_cov_hessian || crate::types::GradientMethod::forced_fd(model) {
        return Err("analytic derivatives switched off".into());
    }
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
        problems.push(Problem { model, template, population, params: cp, pt, free: own, doubled });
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
            let mode = stacked_mode(model, subject, eta, kappa)?.into_owned();
            let mode = DVector::from_vec(levels::compact(model, subject, mode));
            let local = problem.local(i, mode)?;
            let integrated = local.field.mode.len() <= GRID_DIMS
                && !problem.jumps(i, local.field.mode.len()).contains(&true);
            #[rustfmt::skip]
            let chain = (!integrated).then(|| [0, 1].map(|h| Sampler::new(
                model, population, i, problem.params, eta,
                kappa.map_or(&[][..], Vec::as_slice), sampling, STREAM_TAG + h,
            )));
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
                chain,
                local,
                halves: [Sums::new(q), Sums::new(q)],
                ln_m: [0.0; 2],
                nodes: 0,
                coarse: None,
                weights,
                class: c,
                pi: DVector::zeros(p),
                d2pi: DMatrix::zeros(p, p),
            };
            // A class's probability before any draw of its chains.
            if mixture.is_some() {
                if let Some(w) = state.weights.as_mut() {
                    if state.chain.is_some() {
                        for (ln_m, w) in state.ln_m.iter_mut().zip(w) {
                            *ln_m = problem.weight_draws(i, &state.local, w, first_draws(sampling));
                        }
                    } else {
                        state.ln_m = [problem.nodes(i, &state.local, 2 * FIRST_NODES - 1).2; 2];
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
        Some((states.into_iter().map(Mutex::new).collect(), ln_p))
    });
    let Some(subjects) = subjects.into_iter().collect::<Option<Vec<_>>>() else {
        return Err("no exact derivatives of the joint likelihood for some subject".into());
    };
    let (subjects, lnp) = subjects.into_iter().unzip();
    Ok(Setup { problems, places, subjects, lnp })
}

/// Draws per chain of the first look: as many as its burn-in, so that the start weighs no
/// more than the draws do. The error is unbiased at any number; it decides what follows.
fn first_draws(sampling: &FitOptions) -> usize {
    sampling.saem_conddist_burnin.max(1)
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

/// Points of a subject's effects in one class, each with `ln` of its weight plus `U` at the
/// estimates, their `ln Σ` of weighted likelihoods there and `ln ∫ e^{−U}` in the class.
struct Points {
    points: Vec<(DVector<f64>, f64)>,
    at: f64,
    ln_m: f64,
}

/// A subject's effects in one class with their weights, to score the likelihood elsewhere.
struct Cloud {
    class: usize,
    field: Field,
    /// `−∂μ/∂x`: how `η` moves at a fixed `φ = η + μ(x)`.
    typical: DMatrix<f64>,
    /// The two chains, or twice the grid.
    halves: [Points; 2],
    /// The grid before it.
    coarse: Option<Points>,
}

/// `ln ∫ e^{−U}` of each part a subject's likelihood is read from.
#[derive(Clone, Copy)]
enum Part {
    Both,
    Half(usize),
    Coarse,
}

fn ln_sum(terms: impl Iterator<Item = f64> + Clone) -> f64 {
    let top = terms.clone().fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return f64::NEG_INFINITY;
    }
    top + terms.map(|v| (v - top).exp()).sum::<f64>().ln()
}

/// SAEM's marginal likelihood about its estimates, for SIR: each subject's effects are drawn
/// (or, with at most two, placed) once at the estimates and reweighted at other parameters.
pub(crate) struct Marginal<'a> {
    model: &'a CompiledModel,
    population: &'a Population,
    theta: Vec<f64>,
    /// Each class's packed estimates and free coordinates.
    classes: Vec<(Vec<f64>, Vec<usize>)>,
    subjects: Vec<Vec<Cloud>>,
}

impl<'a> Marginal<'a> {
    /// `joint`: each subject's mode as SIR holds it, `η` then every `κ`. Draws and nodes are
    /// added until the error of `ln L` at each of `probes` is at most `target`. `Err`: why
    /// this model is not served.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        params: &ModelParameters, model: &'a CompiledModel, population: &'a Population,
        joint: &[DVector<f64>], options: &FitOptions, probes: &[ModelParameters], target: f64,
    ) -> Result<Marginal<'a>, String> {
        let eta_hats: Vec<DVector<f64>> =
            joint.iter().map(|v| v.rows(0, model.n_eta).into_owned()).collect();
        let kappas: Vec<Vec<DVector<f64>>> = (joint.iter())
            .map(|v| {
                let rest = &v.as_slice()[model.n_eta..];
                rest.chunks(model.n_kappa.max(1)).map(DVector::from_column_slice).collect()
            })
            .collect();
        let x_hat = pack_params(params);
        let free = estimated(params);
        let classes = classes_of(&x_hat, params);
        let sampling = FitOptions { saem_kernel: SaemKernel::Hmc, ..options.clone() };
        let Setup { problems, subjects: states, .. } = setup(
            params, model, population, params, &classes, &free, &eta_hats, &kappas, &sampling,
        )?;
        let packed: Vec<(Vec<f64>, Vec<usize>)> = (classes.iter().zip(&problems))
            .map(|((_, x), problem)| (x.clone(), problem.free.clone()))
            .collect();
        let mut marginal = Marginal {
            model,
            population,
            theta: params.theta.clone(),
            classes: packed,
            subjects: population.subjects.iter().map(|_| Vec::new()).collect(),
        };
        let (mut draws, mut nodes) = (first_draws(&sampling), 2 * FIRST_NODES - 1);
        loop {
            let clouds = crate::par::map(population.subjects.len(), |i| {
                let subject = &population.subjects[i];
                let mut clouds = Vec::with_capacity(states[i].len());
                for (k, state) in states[i].iter().enumerate() {
                    let state = &mut *state.lock().ok()?;
                    let problem = &problems[state.class];
                    let _class =
                        model.mixture.is_some().then(|| MixtureClassGuard::enter(state.class + 1));
                    let old = marginal.subjects[i].get(k);
                    let at_points = |points: Vec<(DVector<f64>, f64)>, ln_m: f64| {
                        let at = ln_sum(points.iter().map(|(z, w)| w - problem.nll(i, z)));
                        at.is_finite().then_some(Points { points, at, ln_m })
                    };
                    let (halves, coarse) = match state.chain.as_mut() {
                        None => {
                            let n = nodes.min(max_nodes(state.local.field.mode.len()));
                            let rule = |n: usize| {
                                let (nodes, top, ln) = problem.nodes(i, &state.local, n);
                                // Below rounding of the sum at the estimates.
                                let points = (nodes.into_iter())
                                    .filter(|(_, lw)| *lw > top + f64::EPSILON.ln())
                                    .map(|(z, lw)| {
                                        let u = problem.nll(i, &z);
                                        (z, lw + u)
                                    })
                                    .collect();
                                at_points(points, if state.weights.is_some() { ln } else { 0.0 })
                            };
                            ([rule(n)?, rule(n)?], Some(rule(n / 2 + 1)?))
                        }
                        Some(chains) => {
                            if let Some(weights) = state.weights.as_mut() {
                                for (ln_m, w) in state.ln_m.iter_mut().zip(weights) {
                                    *ln_m = problem.weight_draws(i, &state.local, w, draws);
                                }
                            }
                            let mut halves = Vec::with_capacity(2);
                            for (h, chain) in chains.iter_mut().enumerate() {
                                let mut points =
                                    old.map_or_else(Vec::new, |c| c.halves[h].points.clone());
                                while points.len() < draws {
                                    let z = levels::compact(model, subject, chain.draw());
                                    let z = DVector::from_vec(z);
                                    let u = problem.nll(i, &z);
                                    points.push((z, u));
                                }
                                halves.push(at_points(points, state.ln_m[h])?);
                            }
                            (halves.try_into().ok()?, None)
                        }
                    };
                    clouds.push(Cloud {
                        class: state.class,
                        field: state.local.field.clone(),
                        typical: state.local.second.t.clone(),
                        halves,
                        coarse,
                    });
                }
                Some(clouds)
            });
            marginal.subjects = (clouds.into_iter().collect::<Option<Vec<_>>>())
                .ok_or("no finite likelihood at the estimates for some subject")?;
            // The Monte Carlo variance and the grid's bias, at the probe where they are
            // largest.
            let (mut variance, mut bias) = (0.0f64, 0.0f64);
            for probe in probes {
                let parts = [Part::Both, Part::Half(0), Part::Half(1), Part::Coarse];
                let [all, a, b, coarse] = parts.map(|part| marginal.ratios(probe, part));
                let v: f64 = a.iter().zip(&b).map(|(a, b)| 0.25 * (a - b).powi(2)).sum();
                let c: f64 = all.iter().zip(&coarse).map(|(a, b)| a - b).sum();
                (variance, bias) = (variance.max(v), bias.max(c.abs()));
            }
            let error = variance.sqrt() + bias;
            let sampled =
                states.iter().flatten().any(|s| s.lock().is_ok_and(|s| s.chain.is_some()));
            let more = sampled && draws < MAX_DRAWS / 2;
            let finer = bias > 0.0 && nodes < max_nodes(1);
            if error.is_nan() || error <= target || !(more || finer) {
                break;
            }
            if more && (variance.sqrt() >= bias || !finer) {
                draws = (2 * draws).min(MAX_DRAWS / 2);
            } else {
                nodes = 2 * nodes - 1;
            }
            if options.verbose {
                eprintln!("  SIR: error of ln L {error:.3}, target {target:.3}");
            }
        }
        if options.verbose {
            eprintln!("  SIR: {draws} draws per chain, {nodes} nodes per effect");
        }
        Ok(marginal)
    }

    /// `−2 ln L(params) + 2 ln L(estimates)`.
    pub(crate) fn delta_ofv(&self, params: &ModelParameters) -> f64 {
        -2.0 * self.ratios(params, Part::Both).iter().sum::<f64>()
    }

    /// Each subject's `ln L(params) − ln L(estimates)` from `part` of its points. The points
    /// move with the parameters, at a fixed `φ` for a typical value and then along the field,
    /// `z' = z + (T + v(z))·Δx`: an affine change of variables, exact for any such map, which
    /// keeps the weights near one because the points follow their posterior.
    fn ratios(&self, params: &ModelParameters, part: Part) -> Vec<f64> {
        let (model, mixture) = (self.model, self.model.mixture.as_ref());
        let at: Vec<(ModelParameters, DVector<f64>)> = (self.classes.iter().enumerate())
            .map(|(c, (x_hat, free))| {
                let cp = match params.mixture {
                    Some(_) => class_params(params, c),
                    None => params.clone(),
                };
                let x = pack_params(&cp);
                let dx = DVector::from_iterator(free.len(), free.iter().map(|&k| x[k] - x_hat[k]));
                (cp, dx)
            })
            .collect();
        let mut out = Vec::with_capacity(self.subjects.len());
        for (subject, clouds) in self.population.subjects.iter().zip(&self.subjects) {
            let lnp = |theta: &[f64]| {
                mixture.map(|spec| eval_mixing_log_probs(spec, theta, &subject.covariates))
            };
            let (then, now) = (lnp(&self.theta), lnp(&params.theta));
            let mut terms = Vec::with_capacity(clouds.len());
            for cloud in clouds {
                let (cp, dx) = &at[cloud.class];
                let _class = mixture.map(|_| MixtureClassGuard::enter(cloud.class + 1));
                let field = &cloud.field;
                let d = field.mode.len();
                let mut a = DMatrix::identity(d, d);
                for (b, &step) in field.b.iter().zip(dx.iter()) {
                    a += b * step;
                }
                let centre = &field.mode + (&field.l + &cloud.typical) * dx;
                let volume = a.determinant().abs().ln();
                let [first, second] = &cloud.halves;
                let parts = match part {
                    Part::Both => vec![first, second],
                    Part::Half(h) => vec![&cloud.halves[h]],
                    Part::Coarse => match &cloud.coarse {
                        Some(coarse) => vec![coarse],
                        None => vec![first, second],
                    },
                };
                let moved = ln_sum(
                    (parts.iter().flat_map(|p| &p.points))
                        .map(|(z, w)| {
                            let z = &centre + &a * (z - &field.mode);
                            let u = w - nll(model, subject, cp, &z);
                            if u.is_nan() {
                                f64::NEG_INFINITY
                            } else {
                                u
                            }
                        })
                        .collect::<Vec<_>>()
                        .into_iter(),
                );
                let ratio = moved - ln_sum(parts.iter().map(|p| p.at)) + volume;
                let (before, after) = match (&then, &now) {
                    (Some(t), Some(n)) => {
                        let ln_m = ln_sum(parts.iter().map(|p| p.ln_m)) - (parts.len() as f64).ln();
                        (t[cloud.class] + ln_m, n[cloud.class] + ln_m)
                    }
                    _ => (0.0, 0.0),
                };
                terms.push((before, after + ratio));
            }
            out.push(ln_sum(terms.iter().map(|t| t.1)) - ln_sum(terms.iter().map(|t| t.0)));
        }
        out
    }
}

/// The relative Monte Carlo error and grid error of a standard error, each the largest over
/// the coordinates. `halves` is the difference of each subject's information between its two
/// independent halves, so `E (c'(I_i1 − I_i2)c)² / 4` is the variance of `c' I_i c` whatever
/// the autocorrelation in a chain, and `c` column `a` of `C = I⁻¹` gives `δC_aa`. `grid` is
/// the sum over subjects of what the last finer rule changed.
fn errors(
    info: &DMatrix<f64>, halves: &[DMatrix<f64>], grid: &DMatrix<f64>, sampled: bool,
) -> Option<(f64, f64)> {
    let Some(chol) = info.clone().cholesky() else {
        // With a grid alone an `I` that is not positive definite is the estimate's once the
        // rules agree.
        return (!sampled).then(|| (0.0, grid.norm() / info.norm()));
    };
    let cov = chol.inverse();
    let (mut mc, mut rule) = (0.0f64, 0.0f64);
    for a in 0..cov.ncols() {
        let c = cov.column(a);
        let var: f64 = halves.iter().map(|d| (c.dot(&(d * c))).powi(2)).sum::<f64>() / 4.0;
        // `δ√C_aa / √C_aa = δC_aa / 2 C_aa`.
        let scale = 2.0 * cov[(a, a)];
        mc = mc.max(var.sqrt() / scale);
        rule = rule.max(c.dot(&(grid * c)).abs() / scale);
    }
    Some((mc, rule)).filter(|(a, b)| a.is_finite() && b.is_finite())
}

/// The covariance step of a SAEM estimate. `Err`: why this model is not served, with
/// nothing computed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn covariance_step(
    x_hat: &[f64], template: &ModelParameters, model: &CompiledModel, population: &Population,
    eta_hats: &[DVector<f64>], kappas: &[Vec<DVector<f64>>], options: &FitOptions,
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
    // The posterior is the same whatever kernel fitted it: `hmc` wherever it serves.
    let sampling = FitOptions { saem_kernel: SaemKernel::Hmc, ..options.clone() };
    let guard = |c: usize| mixture.is_some().then(|| MixtureClassGuard::enter(c + 1));
    let Setup { problems, places, subjects, lnp } =
        setup(template, model, population, &params, &classes, &free, eta_hats, kappas, &sampling)?;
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

    // A standard error from `N` subjects is itself uncertain by about `1/√(2N)`. An error of
    // the computation of relative size `τ` lowers the coverage of a 95% interval by `0.44 τ²`,
    // so at that size by `0.22/N`, and the two together are at most `√2` times the first.
    let target = 1.0 / (2.0 * n_subjects as f64).sqrt();
    let sampled = subjects.iter().flatten().any(|s| s.lock().is_ok_and(|s| s.chain.is_some()));
    let (mut draws, mut nodes) = (first_draws(&sampling), 2 * FIRST_NODES - 1);
    let (info, score, s, error) = loop {
        let done = crate::par::map(n_subjects, |i| {
            if crate::cancel::is_cancelled(&options.cancel) {
                return None;
            }
            let mut data = vec![false; p];
            let zero = || Moments {
                s: DVector::zeros(p),
                ss: DMatrix::zeros(p, p),
                q: DMatrix::zeros(p, p),
            };
            let mut states = Vec::with_capacity(subjects[i].len());
            for state in &subjects[i] {
                let mut state = state.lock().ok()?;
                let c = state.class;
                let _class = guard(c);
                problems[c].draw(i, &mut state, draws, nodes)?;
                for (&a, coord) in places[c].iter().zip(&state.local.coords) {
                    data[a] |= matches!(coord, Coord::Data { .. });
                }
                states.push(state);
            }
            // The two halves, and the subject as the rule before the last had it.
            let weights = |ln_m: &dyn Fn(&Subj) -> f64| match lnp[i].is_empty() {
                true => vec![1.0; states.len()],
                false => posterior(states.iter().map(|s| lnp[i][s.class] + ln_m(s))),
            };
            let half = |h: usize| {
                let mut m = zero();
                for (state, w) in states.iter().zip(weights(&|s| s.ln_m[h])) {
                    let c = state.class;
                    m.add(&state.halves[h], w, &places[c], &state.pi, &state.d2pi);
                }
                m
            };
            let (g, info, diff) = estimates(&data, &[half(0), half(1)]);
            let mut rule = DMatrix::zeros(p, p);
            if states.iter().any(|s| s.coarse.is_some()) {
                let coarse = || {
                    let mut m = zero();
                    let ln_m = |s: &Subj| s.coarse.as_ref().map_or(s.ln_m[0], |c| c.1);
                    for (state, w) in states.iter().zip(weights(&ln_m)) {
                        let c = state.class;
                        let sums = state.coarse.as_ref().map_or(&state.halves[0], |c| &c.0);
                        m.add(sums, w, &places[c], &state.pi, &state.d2pi);
                    }
                    m
                };
                rule = &info - estimates(&data, &[coarse(), coarse()]).1;
            }
            Some((g, info, diff, rule))
        });
        if crate::cancel::is_cancelled(&options.cancel) {
            return Ok(CovStepOutcome::skipped());
        }
        let Some(done) = done.into_iter().collect::<Option<Vec<_>>>() else {
            return Err("no exact derivatives of the joint likelihood at some draw".into());
        };
        let mut info = DMatrix::zeros(p, p);
        let mut score = DVector::zeros(p);
        let mut s = DMatrix::zeros(p, p);
        let mut grid = DMatrix::zeros(p, p);
        let mut halves = Vec::with_capacity(n_subjects);
        for (g, i, diff, rule) in done {
            s.ger(1.0, &g, &g, 1.0);
            score += g;
            info += i;
            grid += rule;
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
        let error = errors(&info, &halves, &grid, sampled);
        if options.verbose {
            eprintln!(
                "  [covariance] {draws} draws per chain, {nodes} nodes: error (draws, grid) \
                 {error:?}, target {target:.3}"
            );
        }
        // More of whichever errs more, while there is more to be had.
        let more = sampled && draws < MAX_DRAWS / 2;
        let finer = grid.iter().any(|&v| v != 0.0) && nodes < max_nodes(1);
        let (mc, rule) = error.unwrap_or((f64::INFINITY, f64::INFINITY));
        if mc + rule <= target || !(more || finer) {
            break (info, score, s, error.map(|(a, b)| a + b));
        }
        let both = error.is_none();
        if more && (both || mc >= rule || !finer) {
            draws = (2 * draws).min(MAX_DRAWS / 2);
        }
        if finer && (both || mc < rule || !more) {
            nodes = 2 * nodes - 1;
        }
    };

    let units = free_coordinate_units(template, x_hat, &free, &model.nn_weight_theta_ranges());
    let mut warnings = Vec::new();
    if !error.is_some_and(|e| e <= target) {
        let reached = error.map_or_else(
            || "the observed information is not positive definite".to_string(),
            |e| format!("their numerical error is still {:.0}%", 100.0 * e),
        );
        warnings.push(format!(
            "SAEM standard errors: after {} draws per subject, the most this pass takes, \
             {reached} (target {:.0}%), so none are reported.",
            2 * draws,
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
            let halves = [0, 1].map(|_| {
                let mut m = Moments {
                    s: DVector::zeros(6),
                    ss: DMatrix::zeros(6, 6),
                    q: DMatrix::zeros(6, 6),
                };
                let none = (DVector::zeros(6), DMatrix::zeros(6, 6));
                m.add(&sums, 1.0, &[0, 1, 2, 3, 4, 5], &none.0, &none.1);
                m
            });
            let (_, info, _) = estimates(&data, &halves);
            let off = (&info - &truth).amax();
            assert!(off < 1e-5, "field x{multiple}: {off:e}\n{info}{truth}");
        }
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
        covariance_step(&x, template, model, pop, &etas, kappas, &options)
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
            assert!((got / exact - 1.0).abs() < 1e-4, "coordinate {at}: {got} against {exact}");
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
        let out = covariance_step(&x, template, &model, &pop, &modes, &[], &options);
        let cov = out.expect("served").matrix.expect("matrix");
        // Packed to natural: a logged theta or SD times its value, a variance `2ω²`.
        let natural = [4.0, 40.0, 2.0 * 0.05, 0.1];
        let exact = [0.055139, 2.886217, 0.016607, 0.009496];
        for (k, (to, want)) in natural.into_iter().zip(exact).enumerate() {
            let got = to * cov[(k, k)].sqrt();
            assert!((got / want - 1.0).abs() < 1e-3, "{k}: {got} against {want}");
        }
    }

    /// SIR's weights after SAEM: the reweighted marginal against a grid over the effect.
    #[test]
    fn the_reweighted_marginal_matches_a_grid() {
        let (model, pop, modes) = beside_phi();
        let params = &model.default_params;
        let options = FitOptions { method: EstimationMethod::Saem, ..Default::default() };
        let marginal =
            Marginal::new(params, &model, &pop, &modes, &options, &[], 0.0).expect("served");
        assert_eq!(marginal.delta_ofv(params), 0.0);
        let grid = |p: &ModelParameters| -> f64 {
            (pop.subjects.iter())
                .map(|subject| {
                    let terms = (-4000..=4000).map(|k| {
                        -nll(&model, subject, p, &DVector::from_element(1, 2.5e-4 * f64::from(k)))
                    });
                    -2.0 * ln_sum(terms)
                })
                .sum()
        };
        let at_estimates = grid(params);
        let x = pack_params(params);
        for step in [[0.02, 0.0, 0.0, 0.0], [0.0, 0.1, 0.0, 0.0], [-0.01, -0.1, 0.3, 0.1]] {
            let moved: Vec<f64> = x.iter().zip(step).map(|(a, b)| a + b).collect();
            let p = unpack_params(&moved, params);
            let (got, want) = (marginal.delta_ofv(&p), grid(&p) - at_estimates);
            println!("GRID {step:?}: {got} {want}");
            assert!((got - want).abs() < 0.01, "{step:?}: {got} against {want}");
        }
    }
}
