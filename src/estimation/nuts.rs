//! Prototype: joint NUTS over (θ, Ω, Ω_iov, σ, η, κ) with `nuts-rs`, on ferx's analytic scores.
//!
//! Targets the posterior of `method = bayes` under its default (inverse-Wishart) Ω prior.
//!
//! # Coordinates
//!
//! `[free θ | free Ω blocks | free Ω_iov blocks | free ln σ | per subject (η, κ₁ … κ_K)]`
//!
//! - **θ**: a smooth map of its declared bounds onto ℝ (`Map`), so no draw is rejected at a bound
//!   and an estimate that FOCEI left on one can still start a chain.
//! - **Ω block**: `L = D·T`, `D = diag(exp d)`, `T` unit lower-triangular: `[d₁ | d₂ t₂₁ | d₃ …]`.
//! - **random effects**, per block: *centred* `ψ = μ(θ) + η` (`μ` from `MuDesign`, 0 for a κ) or
//!   *non-centred* `z = L⁻¹η`, by the EBE shrinkage at the start (`NC_SHRINKAGE`).
//!
//! A FIXed parameter has no coordinate.
#[allow(unused_imports)]
use ferx_model::internal::*;

use crate::estimation::bayes_mu_design::MuDesign;
use crate::estimation::fixed_eta_gradient::{obs_nll_subject_grad, obs_nll_subject_grad_iov};
use crate::estimation::parameterization::theta_packs_log;
use crate::estimation::vi::elbo::{
    eta_data_grad, split_stacked, stacked_prior, subject_k_occasions, unsupported_data_term_reason,
    EtaGradMode,
};
use crate::pk::EventPkParams;
use crate::types::{CompiledModel, ModelParameters, OmegaMatrix, Population};
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};
use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsSettings, LogpError, LowRankNutsSettings,
    Settings,
};
use rand::{rngs::StdRng, Rng, RngExt, SeedableRng};
use rayon::prelude::*;
use std::collections::HashMap;

/// Shrinkage above which a block is sampled non-centred: where ferx starts warning about it.
const NC_SHRINKAGE: f64 = 0.3;
/// Prior SD of a θ outside the conjugate move and of ln σ, as `method = bayes` has it.
const POP_PRIOR_SD: f64 = 10.0;
/// Warmup draws between two low-rank metric updates (`nuts-rs` updates after every draw).
const LOW_RANK_UPDATE_EVERY: u64 = 20;

#[derive(Debug, thiserror::Error)]
#[error("non-finite log density or gradient")]
struct Rejected;
impl LogpError for Rejected {
    fn is_recoverable(&self) -> bool {
        true
    }
}

/// Smooth map from ℝ onto a θ's declared bounds.
#[derive(Clone, Copy, Debug)]
enum Map {
    /// `ln θ` on a scaled logistic of `(ln l, ln u)`.
    LogLogit(f64, f64),
    /// `θ` on a scaled logistic of `(l, u)`.
    Logit(f64, f64),
    /// `θ = l + exp q`.
    Log(f64),
    Identity,
}

impl Map {
    fn new(lower: f64, upper: f64, linear: bool) -> Self {
        match (lower.is_finite(), upper.is_finite()) {
            (true, true) if theta_packs_log(lower) && lower > 0.0 && !linear => {
                Map::LogLogit(lower.pln(), upper.pln())
            }
            (true, true) => Map::Logit(lower, upper),
            (true, false) => Map::Log(lower),
            _ => Map::Identity,
        }
    }
    /// `(θ, dθ/dq, d ln(dθ/dq)/dq)`.
    fn eval(self, q: f64) -> (f64, f64, f64) {
        let logistic = |q: f64| {
            let s = 1.0 / (1.0 + (-q).pexp());
            (s, s / (1.0 + q.pexp()))
        };
        match self {
            Map::LogLogit(a, b) => {
                let (s, ds) = logistic(q);
                let (t, dl) = ((a + (b - a) * s).pexp(), (b - a) * ds);
                (t, t * dl, dl + 1.0 - 2.0 * s)
            }
            Map::Logit(l, u) => {
                let (s, ds) = logistic(q);
                (l + (u - l) * s, (u - l) * ds, 1.0 - 2.0 * s)
            }
            Map::Log(l) => (l + q.pexp(), q.pexp(), 1.0),
            Map::Identity => (q, 1.0, 0.0),
        }
    }
    /// The coordinate of `t`, pulled 2% inside a bound it sits on.
    fn start(self, t: f64) -> f64 {
        let logit = |s: f64| {
            let s = s.clamp(0.02, 0.98);
            (s / (1.0 - s)).pln()
        };
        match self {
            Map::LogLogit(a, b) => logit((t.pln() - a) / (b - a)),
            Map::Logit(l, u) => logit((t - l) / (u - l)),
            Map::Log(l) => (t - l).max(1e-8).pln(),
            Map::Identity => t,
        }
    }
}

/// One independent block of Ω (or of Ω_iov) and the random effects it governs.
struct Block {
    /// Indices into η (or into one occasion's κ), ascending.
    idx: Vec<usize>,
    iov: bool,
    fixed: bool,
    nc: bool,
    /// First of its `n(n+1)/2` coordinates (unused when FIXed).
    at: usize,
    /// Inverse-Wishart prior: df and the Cholesky factor of its scale.
    nu: f64,
    lam: DMatrix<f64>,
}

impl Block {
    fn n(&self) -> usize {
        self.idx.len()
    }
}

/// The connected blocks of `free_mask`, each FIXed as a whole or free as a whole.
fn blocks(om: &OmegaMatrix, fixed: &[bool], iov: bool) -> Result<Vec<Block>, String> {
    let p = om.dim();
    let mut seen = vec![false; p];
    let mut out = Vec::new();
    for i in 0..p {
        if seen[i] {
            continue;
        }
        let mut idx = vec![i];
        let mut k = 0;
        while k < idx.len() {
            for b in 0..p {
                if !idx.contains(&b) && (om.free_mask[(idx[k], b)] || om.free_mask[(b, idx[k])]) {
                    idx.push(b);
                }
            }
            k += 1;
        }
        idx.sort_unstable();
        idx.iter().for_each(|&b| seen[b] = true);
        let fx = |j: &usize| fixed.get(*j).copied().unwrap_or(false);
        let is_fixed = fx(&idx[0]);
        if idx.iter().any(|j| fx(j) != is_fixed) {
            return Err("method = nuts: a block that is only partly FIXed is not supported".into());
        }
        let n = idx.len();
        let lam = DMatrix::from_fn(n, n, |a, b| om.matrix[(idx[a], idx[b])]);
        let lam = lam.cholesky().ok_or("method = nuts: a singular initial Omega block")?.l();
        // IW(p + 2, Λ₀)'s marginal on an n-dimensional block loses p − n degrees of freedom.
        out.push(Block { nu: (n + 2) as f64, idx, iov, fixed: is_fixed, nc: false, at: 0, lam });
    }
    Ok(out)
}

/// The starting point of the random effects: a fit's individual estimates.
#[derive(Clone, Default)]
pub struct Ebes {
    pub etas: Vec<Vec<f64>>,
    /// `kappas[subject][occasion]`; may be empty, and then every κ starts at 0, non-centred.
    pub kappas: Vec<Vec<Vec<f64>>>,
}

struct Target<'a> {
    model: &'a CompiledModel,
    pop: &'a Population,
    init: &'a ModelParameters,
    /// `init` with the current Ω, Ω_iov, for the kernels that take a parameter set.
    cur: ModelParameters,
    design: MuDesign<'a>,
    maps: Vec<Map>,
    /// θ drawn by the Bayes conjugate move: `Some(true)` flat on ln θ, `Some(false)` flat on θ.
    flat: Vec<Option<bool>>,
    log_mask: Vec<bool>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    free_theta: Vec<usize>,
    free_sigma: Vec<usize>,
    blocks: Vec<Block>,
    sigma_at: usize,
    n_pop: usize,
    k_occ: Vec<usize>,
    offset: Vec<usize>,
    dim: usize,
    /// Subject gradients that needed finite differences.
    n_fd: u64,
}

impl<'a> Target<'a> {
    fn new(
        model: &'a CompiledModel, pop: &'a Population, init: &'a ModelParameters,
    ) -> Result<Self, String> {
        if model.mixture.is_some() || model.has_densities() || model.residual_is_dense() {
            return Err(
                "method = nuts: mixtures, non-Gaussian random effects and correlated residuals \
                        are not supported"
                    .into(),
            );
        }
        if let Some(why) = unsupported_data_term_reason(model) {
            return Err(why.replace("VI", "NUTS"));
        }
        let design = MuDesign::build_partial(model, pop, init)
            .ok_or("method = nuts: the mu-reference design could not be formed")?;
        // The Bayes sampler draws θ conjugately only when its design covers every η.
        let bayes = MuDesign::build(model, pop, init, true);
        let nt = init.theta.len();
        let ns = init.sigma.values.len();
        let coord =
            |d: &MuDesign<'_>, t: usize| d.coords.iter().find(|c| c.theta_idx == t).map(|c| c.log);
        let flat = (0..nt).map(|t| bayes.as_ref().and_then(|d| coord(d, t))).collect();
        let maps = (0..nt)
            .map(|t| {
                let linear = coord(&design, t) == Some(false);
                Map::new(init.theta_lower[t], init.theta_upper[t], linear)
            })
            .collect();
        let is = |v: &[bool], i: usize| v.get(i).copied().unwrap_or(false);
        let free_theta: Vec<usize> = (0..nt).filter(|t| !is(&init.theta_fixed, *t)).collect();
        let free_sigma: Vec<usize> = (0..ns).filter(|k| !is(&init.sigma_fixed, *k)).collect();
        let mut bl = blocks(&init.omega, &init.omega_fixed, false)?;
        if let Some(iov) = init.omega_iov.as_ref().filter(|_| model.n_kappa > 0) {
            bl.extend(blocks(iov, &init.kappa_fixed, true)?);
        }
        let mut at = free_theta.len();
        for b in bl.iter_mut().filter(|b| !b.fixed) {
            b.at = at;
            at += b.n() * (b.n() + 1) / 2;
        }
        let sigma_at = at;
        let n_pop = at + free_sigma.len();
        let k_occ: Vec<usize> =
            pop.subjects.iter().map(|s| subject_k_occasions(model, s)).collect();
        let mut dim = n_pop;
        let offset = k_occ
            .iter()
            .map(|k| {
                let o = dim;
                dim += model.n_eta + k * model.n_kappa;
                o
            })
            .collect();
        // `lower == upper` is how the score kernels are told that a coordinate is pinned.
        let pinned = |i: usize| {
            if i < nt {
                is(&init.theta_fixed, i)
            } else {
                is(&init.sigma_fixed, i - nt)
            }
        };
        let bound = |v: f64| (0..nt + ns).map(|i| if pinned(i) { 0.0 } else { v }).collect();
        Ok(Self {
            cur: init.clone(),
            log_mask: init.theta_lower.iter().map(|l| theta_packs_log(*l)).collect(),
            lower: bound(f64::NEG_INFINITY),
            upper: bound(f64::INFINITY),
            blocks: bl,
            n_fd: 0,
            model,
            pop,
            init,
            design,
            maps,
            flat,
            free_theta,
            free_sigma,
            sigma_at,
            n_pop,
            k_occ,
            offset,
            dim,
        })
    }

    fn dim(&self) -> usize {
        self.dim
    }
    /// Which η (then which κ) are sampled non-centred.
    fn non_centred(&self) -> Vec<bool> {
        let mut v = vec![false; self.model.n_eta + self.model.n_kappa];
        for b in &self.blocks {
            for &j in &b.idx {
                v[if b.iov { self.model.n_eta + j } else { j }] = b.nc;
            }
        }
        v
    }

    /// `L` of every block at `q`; a FIXed block keeps its declared one.
    fn chols(&self, q: &[f64]) -> Vec<DMatrix<f64>> {
        self.blocks
            .iter()
            .map(|b| {
                if b.fixed {
                    return b.lam.clone();
                }
                let mut at = b.at;
                let mut l = DMatrix::zeros(b.n(), b.n());
                for i in 0..b.n() {
                    let sd = q[at].pexp();
                    l[(i, i)] = sd;
                    for j in 0..i {
                        l[(i, j)] = sd * q[at + 1 + j];
                    }
                    at += i + 1;
                }
                l
            })
            .collect()
    }

    /// Ω and Ω_iov assembled from their blocks.
    fn omegas(&self, chols: &[DMatrix<f64>]) -> (OmegaMatrix, Option<OmegaMatrix>) {
        let build = |tmpl: &OmegaMatrix, iov: bool| {
            let mut l = DMatrix::zeros(tmpl.dim(), tmpl.dim());
            for (b, c) in self.blocks.iter().zip(chols).filter(|(b, _)| b.iov == iov) {
                for (i, &r) in b.idx.iter().enumerate() {
                    for (j, &s) in b.idx.iter().enumerate().take(i + 1) {
                        l[(r, s)] = c[(i, j)];
                    }
                }
            }
            OmegaMatrix::from_chol_factor(
                l,
                tmpl.eta_names.clone(),
                tmpl.diagonal,
                tmpl.free_mask.clone(),
            )
        };
        (
            build(&self.init.omega, false),
            self.init.omega_iov.as_ref().filter(|_| self.model.n_kappa > 0).map(|o| build(o, true)),
        )
    }

    /// Free population parameters, named as `method = bayes` reports them.
    fn names(&self) -> Vec<String> {
        let mut v: Vec<String> =
            self.free_theta.iter().map(|&t| self.model.theta_names[t].clone()).collect();
        for b in self.blocks.iter().filter(|b| !b.fixed) {
            let tag = if b.iov { "OMEGA_IOV" } else { "OMEGA" };
            for i in 0..b.n() {
                for j in 0..=i {
                    v.push(format!("{tag}({},{})", b.idx[i] + 1, b.idx[j] + 1));
                }
            }
        }
        v.extend(self.free_sigma.iter().map(|&k| self.init.sigma.names[k].clone()));
        v
    }
    /// Values of [`Self::names`] at `q`.
    fn natural(&self, q: &[f64]) -> Vec<f64> {
        let mut v: Vec<f64> =
            self.free_theta.iter().zip(q).map(|(&t, &x)| self.maps[t].eval(x).0).collect();
        for (b, l) in self.blocks.iter().zip(self.chols(q)).filter(|(b, _)| !b.fixed) {
            let m = &l * l.transpose();
            (0..b.n()).for_each(|i| v.extend((0..=i).map(|j| m[(i, j)])));
        }
        v.extend((0..self.free_sigma.len()).map(|k| q[self.sigma_at + k].pexp()));
        v
    }

    /// Positions of a block's effects in occasion group `g` within a subject's stacked vector.
    fn base(&self, b: &Block, g: usize) -> usize {
        if b.iov {
            self.model.n_eta + g * self.model.n_kappa
        } else {
            0
        }
    }

    /// Choose each block's parameterization from the starting EBEs: non-centred where the data
    /// barely inform the effects (mean shrinkage above [`NC_SHRINKAGE`]).
    fn set_parameterization(&mut self, e: &Ebes) {
        let om = [Some(&self.init.omega), self.init.omega_iov.as_ref()];
        for b in &mut self.blocks {
            let m = &om[b.iov as usize].expect("an IOV block implies an Omega_iov").matrix;
            let shrink = |j: usize| {
                let (mut ss, mut n) = (0.0, 0usize);
                let mut add = |x: f64| {
                    ss += x * x;
                    n += 1;
                };
                if b.iov {
                    e.kappas.iter().flatten().for_each(|k| add(k[j]));
                } else {
                    e.etas.iter().for_each(|x| add(x[j]));
                }
                if n == 0 {
                    1.0
                } else {
                    1.0 - (ss / n as f64 / m[(j, j)]).sqrt()
                }
            };
            b.nc = b.idx.iter().map(|&j| shrink(j)).sum::<f64>() / b.n() as f64 > NC_SHRINKAGE;
        }
    }

    /// A start at `init` and the EBEs, with a small jitter.
    fn start(&self, e: &Ebes, jitter: f64, rng: &mut StdRng) -> Vec<f64> {
        let mut q = vec![0.0; self.dim];
        for (c, &t) in self.free_theta.iter().enumerate() {
            q[c] = self.maps[t].start(self.init.theta[t]);
        }
        for b in self.blocks.iter().filter(|b| !b.fixed) {
            let mut at = b.at;
            for i in 0..b.n() {
                q[at] = b.lam[(i, i)].pln();
                (0..i).for_each(|j| q[at + 1 + j] = b.lam[(i, j)] / b.lam[(i, i)]);
                at += i + 1;
            }
        }
        for (c, &k) in self.free_sigma.iter().enumerate() {
            q[self.sigma_at + c] = self.init.sigma.values[k].pln();
        }
        q[..self.n_pop].iter_mut().for_each(|x| *x += jitter * rng.random_range(-1.0..1.0));
        let mut theta = self.init.theta.clone();
        for (c, &t) in self.free_theta.iter().enumerate() {
            theta[t] = self.maps[t].eval(q[c]).0;
        }
        let chols = self.chols(&q);
        for (i, s) in self.pop.subjects.iter().enumerate() {
            let mu = self.design.mus(&theta, s);
            for (b, l) in self.blocks.iter().zip(&chols) {
                for g in 0..if b.iov { self.k_occ[i] } else { 1 } {
                    let src =
                        if b.iov { e.kappas.get(i).and_then(|k| k.get(g)) } else { e.etas.get(i) };
                    let x = DVector::from_iterator(
                        b.n(),
                        b.idx.iter().map(|&j| src.map_or(0.0, |v| v[j])),
                    );
                    let x = if b.nc { l.solve_lower_triangular(&x).unwrap_or(x) } else { x };
                    for (a, &j) in b.idx.iter().enumerate() {
                        let m = if b.nc || b.iov { 0.0 } else { mu[j] };
                        q[self.offset[i] + self.base(b, g) + j] =
                            m + x[a] + 0.1 * jitter * rng.random_range(-1.0..1.0);
                    }
                }
            }
        }
        q
    }

    /// Log posterior and its gradient, or `None` where either is not finite.
    fn logp_grad(&mut self, q: &[f64], g: &mut [f64]) -> Option<f64> {
        g.fill(0.0);
        let (nt, ns) = (self.init.theta.len(), self.init.sigma.values.len());
        let (ne, nk) = (self.model.n_eta, self.model.n_kappa);
        let mut lp = 0.0;

        // θ, σ and Ω at q.
        let mut theta = self.init.theta.clone();
        let mut jac = vec![(0.0, 0.0); self.free_theta.len()];
        for (c, &t) in self.free_theta.iter().enumerate() {
            let (v, d, dl) = self.maps[t].eval(q[c]);
            theta[t] = v;
            jac[c] = (d, dl);
            lp += d.pln();
        }
        let mut sigma = self.init.sigma.values.clone();
        for (c, &k) in self.free_sigma.iter().enumerate() {
            sigma[k] = q[self.sigma_at + c].pexp();
        }
        let chols = self.chols(q);
        (self.cur.omega, self.cur.omega_iov) = self.omegas(&chols);
        let k_max = self.k_occ.iter().copied().max().unwrap_or(0);
        let priors: Vec<Option<OmegaMatrix>> = (0..=k_max)
            .map(|k| {
                self.k_occ
                    .contains(&k)
                    .then(|| stacked_prior(&self.cur.omega, self.cur.omega_iov.as_ref(), k))
            })
            .collect();

        // Gradients in θ and in each block's L.
        let mut g_theta = vec![0.0; nt];
        let mut g_l: Vec<DMatrix<f64>> =
            self.blocks.iter().map(|b| DMatrix::zeros(b.n(), b.n())).collect();
        let mut scratch = EventPkParams::default();

        for (i, s) in self.pop.subjects.iter().enumerate() {
            let (o, k) = (self.offset[i], self.k_occ[i]);
            let mu = self.design.mus(&theta, s);
            // The effects themselves, whatever the parameterization.
            let mut z = vec![0.0; ne + k * nk];
            for (b, l) in self.blocks.iter().zip(&chols) {
                for grp in 0..if b.iov { k } else { 1 } {
                    let base = self.base(b, grp);
                    for (a, &j) in b.idx.iter().enumerate() {
                        z[base + j] = if b.nc {
                            (0..=a).map(|c| l[(a, c)] * q[o + base + b.idx[c]]).sum()
                        } else {
                            q[o + base + j] - if b.iov { 0.0 } else { mu[j] }
                        };
                    }
                }
            }
            let (eta, kappas) = split_stacked(&z, ne, nk, k);
            let (nll, gts) = if kappas.is_empty() {
                obs_nll_subject_grad(
                    self.model,
                    s,
                    &theta,
                    &sigma,
                    eta,
                    &self.log_mask,
                    &self.lower,
                    &self.upper,
                    nt,
                    ns,
                    &mut scratch,
                )
            } else {
                obs_nll_subject_grad_iov(
                    self.model,
                    s,
                    &theta,
                    &sigma,
                    eta,
                    &kappas,
                    &self.log_mask,
                    &self.lower,
                    &self.upper,
                    nt,
                    ns,
                    &mut scratch,
                )
            };
            if !nll.is_finite() {
                return None;
            }
            lp -= nll;
            for &t in &self.free_theta {
                g_theta[t] -= if self.log_mask[t] { gts[t] / theta[t] } else { gts[t] };
            }
            for (c, &m) in self.free_sigma.iter().enumerate() {
                g[self.sigma_at + c] -= gts[nt + m];
            }
            let (gd, fd) = eta_data_grad(
                self.model,
                s,
                &theta,
                &self.cur,
                priors[k].as_ref()?,
                &sigma,
                &z,
                &kappas,
                k,
                EtaGradMode::Auto,
                &mut scratch,
            );
            self.n_fd += fd as u64;

            // The effects' prior, and the chain of the data gradient.
            let mut to_mu = vec![0.0; ne];
            for ((b, l), gl) in self.blocks.iter().zip(&chols).zip(&mut g_l) {
                let n = b.n();
                for grp in 0..if b.iov { k } else { 1 } {
                    let base = self.base(b, grp);
                    let at = |a: usize| base + b.idx[a];
                    if b.nc {
                        for a in 0..n {
                            let x = q[o + at(a)];
                            lp -= 0.5 * x * x;
                            g[o + at(a)] -= x + (a..n).map(|r| l[(r, a)] * gd[at(r)]).sum::<f64>();
                            for r in a..n {
                                gl[(r, a)] -= gd[at(r)] * x;
                            }
                        }
                    } else {
                        let e = DVector::from_iterator(n, (0..n).map(|a| z[at(a)]));
                        let u = l.solve_lower_triangular(&e)?;
                        let v = l.tr_solve_lower_triangular(&u)?;
                        lp -= 0.5 * u.norm_squared();
                        for a in 0..n {
                            lp -= l[(a, a)].pln();
                            gl[(a, a)] -= 1.0 / l[(a, a)];
                            for r in a..n {
                                gl[(r, a)] += v[r] * u[a];
                            }
                            let d = gd[at(a)] + v[a];
                            g[o + at(a)] -= d;
                            if !b.iov {
                                to_mu[b.idx[a]] = d;
                            }
                        }
                    }
                }
            }
            for (c, b) in self.design.coords.iter().enumerate() {
                let push: f64 = (0..ne).map(|j| to_mu[j] * self.design.x[i][(j, c)]).sum();
                g_theta[b.theta_idx] += if b.log { push / theta[b.theta_idx] } else { push };
            }
        }

        // Population priors.
        for (c, &t) in self.free_theta.iter().enumerate() {
            let v = theta[t];
            let prior = |x: f64, m: f64| {
                let d = (x - m) / POP_PRIOR_SD;
                (-0.5 * d * d, -d / POP_PRIOR_SD)
            };
            // Density on ln θ carries `− ln θ` onto θ.
            match (self.flat[t], self.log_mask[t]) {
                (Some(false), _) => {}
                (Some(true), _) => {
                    lp -= v.pln();
                    g_theta[t] -= 1.0 / v;
                }
                (None, true) => {
                    let (p, d) = prior(v.pln(), self.init.theta[t].pln());
                    lp += p - v.pln();
                    g_theta[t] += (d - 1.0) / v;
                }
                (None, false) => {
                    let (p, d) = prior(v, self.init.theta[t]);
                    lp += p;
                    g_theta[t] += d;
                }
            }
            g[c] = g_theta[t] * jac[c].0 + jac[c].1;
        }
        for (c, &k) in self.free_sigma.iter().enumerate() {
            let d = (sigma[k] / self.init.sigma.values[k]).pln() / POP_PRIOR_SD;
            lp -= 0.5 * d * d;
            g[self.sigma_at + c] -= d / POP_PRIOR_SD;
        }
        for ((b, l), gl) in
            self.blocks.iter().zip(&chols).zip(&mut g_l).filter(|((b, _), _)| !b.fixed)
        {
            // Ω ~ IW(ν, Λ): −½ tr(ΛΩ⁻¹) is −½‖L⁻¹chol(Λ)‖².
            let n = b.n();
            let u = l.solve_lower_triangular(&b.lam)?;
            let v = l.tr_solve_lower_triangular(&u)?;
            lp -= 0.5 * u.norm_squared();
            *gl += &v * u.transpose();
            let mut at = b.at;
            for i in 0..n {
                // |Ω|^{−(ν+n+1)/2}, |dΩ/dL| ∝ Π L_ii^{n−i}, |dL/d(d,t)| = Π L_ii^{i+1}.
                let pow = -(b.nu + (n + 1) as f64) + (n - i) as f64 + (i + 1) as f64;
                lp += pow * q[at];
                g[at] += pow + (0..=i).map(|j| gl[(i, j)] * l[(i, j)]).sum::<f64>();
                (0..i).for_each(|j| g[at + 1 + j] += gl[(i, j)] * l[(i, i)]);
                at += i + 1;
            }
        }
        (lp.is_finite() && g.iter().all(|x| x.is_finite())).then_some(lp)
    }
}

struct Func<'a>(Target<'a>);
impl nuts_storable::HasDims for Func<'_> {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        let n = self.0.dim() as u64;
        HashMap::from([("unconstrained_parameter".into(), n), ("dim".into(), n)])
    }
}
impl CpuLogpFunc for Func<'_> {
    type LogpError = Rejected;
    type FlowParameters = ();
    type ExpandedVector = Vec<f64>;
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn logp(&mut self, q: &[f64], g: &mut [f64]) -> Result<f64, Rejected> {
        self.0.logp_grad(q, g).ok_or(Rejected)
    }
    fn expand_vector<R: Rng + ?Sized>(
        &mut self, _: &mut R, q: &[f64],
    ) -> Result<Vec<f64>, CpuMathError> {
        Ok(q.to_vec())
    }
}

/// The mass matrix a chain adapts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Metric {
    Diagonal,
    /// Diagonal plus low rank: follows the correlations of the posterior.
    LowRank,
}

#[derive(Clone, Copy, Debug)]
pub struct NutsOptions {
    pub chains: u64,
    pub warmup: u64,
    pub draws: u64,
    pub metric: Metric,
    pub target_accept: f64,
    pub seed: u64,
}

impl Default for NutsOptions {
    fn default() -> Self {
        Self {
            chains: 4,
            warmup: 1000,
            draws: 1000,
            metric: Metric::LowRank,
            target_accept: 0.8,
            seed: 1,
        }
    }
}

pub struct ChainOut {
    /// Free population parameters per kept draw, in the order of [`NutsResult::names`].
    pub draws: Vec<Vec<f64>>,
    pub gradients: u64,
    pub divergent: u64,
    pub secs: f64,
}

pub struct NutsResult {
    /// The free population parameters, named as `method = bayes` reports them.
    pub names: Vec<String>,
    /// Which η, then which κ, were sampled non-centred.
    pub non_centred: Vec<bool>,
    pub chains: Vec<ChainOut>,
}

/// Sample the joint posterior, every chain started near `init` and `ebes` (a preceding fit's).
pub fn run_nuts(
    model: &CompiledModel, pop: &Population, init: &ModelParameters, ebes: &Ebes, o: &NutsOptions,
) -> Result<NutsResult, String> {
    let mut target = Target::new(model, pop, init)?;
    target.set_parameterization(ebes);
    let chains = (0..o.chains)
        .into_par_iter()
        .map(|c| {
            let seed = o.seed.wrapping_mul(1000).wrapping_add(c);
            match o.metric {
                Metric::Diagonal => {
                    let mut s = DiagNutsSettings {
                        num_tune: o.warmup,
                        num_draws: o.draws,
                        ..Default::default()
                    };
                    s.adapt_options.step_size_settings.target_accept = o.target_accept;
                    run_chain(s, &target, ebes, o, seed)
                }
                Metric::LowRank => {
                    let mut s = LowRankNutsSettings {
                        num_tune: o.warmup,
                        num_draws: o.draws,
                        ..Default::default()
                    };
                    s.adapt_options.step_size_settings.target_accept = o.target_accept;
                    s.adapt_options.mass_matrix_update_freq = LOW_RANK_UPDATE_EVERY;
                    run_chain(s, &target, ebes, o, seed)
                }
            }
        })
        .collect::<Result<_, _>>()?;
    Ok(NutsResult { names: target.names(), non_centred: target.non_centred(), chains })
}

fn run_chain<S: Settings>(
    settings: S, view: &Target<'_>, ebes: &Ebes, o: &NutsOptions, seed: u64,
) -> Result<ChainOut, String> {
    let t0 = std::time::Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut target = Target::new(view.model, view.pop, view.init)?;
    target.set_parameterization(ebes);
    let q0 = target.start(ebes, 0.02, &mut rng);
    let math = CpuMath::new(Func(target));
    let mut chain = settings.new_chain(0, math, &mut rng).map_err(|e| e.to_string())?;
    chain.set_position(&q0).map_err(|e| e.to_string())?;
    let mut out = ChainOut { draws: Vec::new(), gradients: 0, divergent: 0, secs: 0.0 };
    for i in 0..o.warmup + o.draws {
        let (q, progress) = chain.draw().map_err(|e| e.to_string())?;
        out.gradients += progress.num_gradients;
        if i >= o.warmup {
            out.draws.push(view.natural(&q));
            out.divergent += progress.diverging as u64;
        }
    }
    out.secs = t0.elapsed().as_secs_f64();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// The gradient of every block (FIX, block Ω, IOV, a θ at its bound), centred and not,
    /// against a five-point difference of the log posterior.
    #[test]
    fn gradient_matches_a_finite_difference() {
        for (model, data, occ) in [
            ("warfarin", "warfarin", None),
            ("warfarin_fix", "warfarin", None),
            ("warfarin_block_omega", "warfarin_block_omega", None),
            ("warfarin_iov", "warfarin_iov", Some("OCC")),
        ] {
            let m = crate::parser::model_parser::parse_model_file(Path::new(&format!(
                "examples/{model}.ferx"
            )))
            .expect("model parses");
            let pop = crate::read_nonmem_csv(Path::new(&format!("data/{data}.csv")), None, occ)
                .expect("data loads");
            let mut init = m.default_params.clone();
            init.theta[0] = 0.15;
            init.theta[1] = 8.0;
            init.theta_upper[1] = 8.0; // starts on its bound
            init.sigma.values[0] = 0.2;
            let mut t = Target::new(&m, &pop, &init).expect("supported");
            for nc in [false, true] {
                t.blocks.iter_mut().for_each(|b| b.nc = nc);
                let q = t.start(&Ebes::default(), 0.05, &mut StdRng::seed_from_u64(1));
                let (mut g, mut scrap) = (vec![0.0; q.len()], vec![0.0; q.len()]);
                t.logp_grad(&q, &mut g).expect("finite");
                for i in 0..q.len() {
                    let h = 1e-4;
                    let mut f = |d: f64| {
                        let mut x = q.clone();
                        x[i] += d;
                        t.logp_grad(&x, &mut scrap).expect("finite")
                    };
                    let fd = (8.0 * (f(h) - f(-h)) - (f(2.0 * h) - f(-2.0 * h))) / (12.0 * h);
                    assert!(
                        (fd - g[i]).abs() < 1e-5 * (1.0 + fd.abs()),
                        "{model} nc={nc} coord {i}: {} vs {fd}",
                        g[i]
                    );
                }
            }
            assert_eq!(t.n_fd, 0, "{model}: every η-gradient is analytic");
        }
    }

    fn warfarin(file: &str) -> (CompiledModel, Population) {
        let m = crate::parser::model_parser::parse_model_file(Path::new(file)).expect("parses");
        let pop = crate::read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("data");
        (m, pop)
    }

    /// Both metrics return the asked number of finite draws in every chain, and the same ones
    /// for the same seed.
    #[test]
    fn a_short_run_is_finite_and_reproducible() {
        let (m, pop) = warfarin("examples/warfarin_fix.ferx");
        let init = m.default_params.clone();
        for metric in [Metric::Diagonal, Metric::LowRank] {
            let o = NutsOptions { chains: 2, warmup: 30, draws: 5, metric, ..Default::default() };
            let run = || run_nuts(&m, &pop, &init, &Ebes::default(), &o).expect("runs");
            let (a, b) = (run(), run());
            // KA, its omega and sigma are FIXed.
            assert_eq!(a.names, ["TVCL", "TVV", "OMEGA(1,1)", "OMEGA(2,2)"]);
            assert_eq!(a.non_centred, [true; 3]);
            assert_eq!(a.chains.len(), 2);
            for (x, y) in a.chains.iter().zip(&b.chains) {
                assert_eq!(x.draws.len(), 5);
                assert!(x.draws.iter().flatten().all(|v| v.is_finite() && *v > 0.0));
                assert_eq!(x.draws, y.draws);
            }
            assert_ne!(a.chains[0].draws, a.chains[1].draws);
        }
    }

    /// Shrinkage decides the parameterization per effect.
    #[test]
    fn a_shrunken_effect_is_non_centred() {
        let (m, pop) = warfarin("examples/warfarin.ferx");
        let init = m.default_params.clone();
        let mut t = Target::new(&m, &pop, &init).expect("supported");
        let sd = |j: usize| init.omega.matrix[(j, j)].sqrt();
        let etas = vec![vec![sd(0), 0.5 * sd(1), 0.8 * sd(2)]; pop.subjects.len()];
        t.set_parameterization(&Ebes { etas, kappas: Vec::new() });
        assert_eq!(t.non_centred(), [false, true, false]);
    }

    #[test]
    fn a_partly_fixed_block_is_refused() {
        let m = crate::parser::model_parser::parse_model_file(Path::new(
            "examples/warfarin_block_omega.ferx",
        ))
        .expect("parses");
        let o = &m.default_params.omega;
        let why = blocks(o, &[true, false, false], false).err().expect("refused");
        assert!(why.contains("partly FIXed"), "{why}");
        assert_eq!(blocks(o, &[true, true, false], false).expect("whole").len(), 2);
    }

    #[test]
    fn correlated_residuals_are_refused() {
        let src = std::fs::read_to_string("examples/warfarin.ferx").expect("reads");
        let serial = src
            .replacen("[parameters]", "[parameters]\n  theta RHO(0.3, 0.0, 0.95)", 1)
            .replacen("[error_model]", "[error_model]\n  correlation car1(RHO) by ID", 1);
        let block =
            std::fs::read_to_string("examples/correlated_residual_combined.ferx").expect("reads");
        let pop = crate::read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("data");
        for src in [serial, block] {
            let m = crate::parser::model_parser::parse_full_model(&src).expect("parses").model;
            assert!(m.residual_is_dense());
            let why = Target::new(&m, &pop, &m.default_params).err().expect("refused");
            assert!(why.contains("correlated residuals"), "{why}");
        }
    }
}
