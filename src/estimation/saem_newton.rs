//! What SAEM averages under `saem_kernel = hmc`, with less Monte Carlo noise.
//!
//! The gradient `g` of `U = −log p(y, z)` at a draw is there already. Under the posterior
//! `E[g] = 0` and `E[(z − ẑ)gᵀ] = I`, by parts, so with `n = H⁻¹g` the statistics
//!
//! `z − c·n` and `zzᵀ + c·(H⁻¹ − ½[n(z + ẑ)ᵀ + (z + ẑ)nᵀ])`
//!
//! have the means of `z` and `zzᵀ`, for every fixed mode `ẑ`, curvature `H` and `c`: zero-variance
//! estimators (Assaraf & Caffarel 1999; Mira, Solgi & Imparato 2013), here with the coefficients of
//! the curvature at the mode. On a normal posterior with `c = 1` neither varies.
//!
//! `c` is one number per subject. In the coordinates of the mode `E[xᵀLᵀg] = d`, so
//! `c = d / E|Lᵀg|²` leaves the least variance: one on a normal posterior, about zero where a part
//! of the posterior is far narrower than at its mode, where a draw's `n` is large. The mean is over
//! the subject's earlier draws, from the exploration on. Not the present one: `c` would be small
//! just where `n` is large, and those draws balance the others in `E[g] = 0` (ω² came out 7.5 % too
//! large in short runs on sparse data; successive draws are correlated, so 2.4 % is left). Nor the
//! exploration's alone: a narrow part it did not visit then meets `c = 1`, and a few draws there
//! took an ω² nearly to zero, from where no chain comes back (1 of 400 fits with one event each).
//!
//! `E[g] = 0` needs a density that vanishes at the edge of its support. A random effect with one
//! that does not leaves the model to the random walk (`edge_kind`), or is cut by `truncated`; the
//! statistics then stay plain.
//!
//! It fails, too, in a random effect the likelihood jumps in ([`CompiledModel::jump_axes`]). A
//! subject with one has its draws averaged along it instead (`saem_balanced`).
//!
//! σ has no average of its own that every residual error shares. Its statistic is the score of the
//! data in the variance, `S = ∂(−log p(y | z))/∂σ²`, and
//!
//! `S − c·(bᵀn + ½(z − ẑ)ᵀA n − ½tr(AH⁻¹))`
//!
//! has the mean of `S` for every fixed `b` and `A`. The slope and the curvature of `S` at the mode
//! leave the least variance, and those are what `∇U` and `H` change by with `σ²`: nothing here
//! knows the residual error. A scoring step on it is linear in the draws, so its steps average as
//! the statistics do.
//!
//! In the averaging phase only: before it the draws are forgotten anyway.

use crate::estimation::saem_balanced::Balanced;
use crate::estimation::saem_hmc::{Posterior, Target};
use crate::estimation::saem_levels as levels;
use crate::pk::event_driven::EventSchedule;
use crate::types::{CompiledModel, ModelParameters, Subject};
use ferx_model::internal::EtaDensityInternal as _;
use nalgebra::{DMatrix, DVector};

/// The slope `b` and the curvature `A` in `z` of the score in one `σ²`, at the mode.
type Curve = (DVector<f64>, DMatrix<f64>);

/// Those of the `free` σ. From differences in `ln σ`: how exact they are is a matter of how much
/// noise is taken out, not of the mean. Per variance, and not per `ln σ`, where they would shrink
/// with a σ that goes to its floor before they are taken again.
pub(crate) fn sigma_curves(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, at: &Posterior,
    free: &[usize], schedule: Option<&EventSchedule>,
) -> Option<Vec<Curve>> {
    let of = |p: &ModelParameters| {
        let target = Target::at(model, subject, p, schedule, false);
        let g = target.nll_gradient(&at.mode, None)?.gradient;
        let z = levels::stacked(model, subject, &at.mode);
        let h = crate::sens::ode_provider::adjoint::exact_htilde(model, subject, p, &z)?;
        Some((DVector::from_vec(g), h))
    };
    let (g0, h0) = of(params)?;
    let step = 1e-4;
    let curve = |&k: &usize| {
        let mut p = params.clone();
        p.sigma.values[k] *= 1.0 + step;
        let (g, h) = of(&p)?;
        let step = 2.0 * step * params.sigma.values[k].powi(2);
        Some(((g - &g0) / step, (h - &h0) / step))
    };
    free.iter().map(curve).collect()
}

/// One draw's corrections.
#[derive(Clone)]
pub(super) struct Correction {
    /// `−c·n`.
    pub(super) mean: DVector<f64>,
    pub(super) outer: DMatrix<f64>,
    /// Per free σ of its score.
    pub(super) sigma: Vec<f64>,
    /// Per coordinate `c·(1 − zⱼgⱼ)`.
    pub(super) virial: DVector<f64>,
}

impl Correction {
    /// Of the draw `z`, `g` its gradient and `m = H⁻¹`.
    fn of(
        at: &Posterior, z: Vec<f64>, m: &DMatrix<f64>, g: &DVector<f64>, c: f64, curves: &[Curve],
    ) -> Self {
        let step = m * g * c;
        let virial = DVector::from_fn(g.len(), |j, _| c * (1.0 - z[j] * g[j]));
        let (z, mode) = (DVector::from_vec(z), DVector::from_column_slice(&at.mode));
        let from_mode = &z - &mode;
        let sigma = curves
            .iter()
            .map(|(b, a)| 0.5 * (c * a.dot(m) - (a * &from_mode).dot(&step)) - b.dot(&step));
        let sigma = sigma.collect();
        let cross = &step * (z + mode).transpose() * 0.5;
        Self { outer: m * c - &cross - cross.transpose(), mean: -step, sigma, virial }
    }
}

/// The coordinates of a subject's draw that its likelihood can jump in, empty where none. Under
/// nested levels a block of the draw moves every cell of its group.
pub(super) fn jumping_axes(model: &CompiledModel, subject: &Subject) -> Vec<bool> {
    let cells = model.jump_axes(subject);
    let width = levels::width(model, subject);
    let moves = |a: usize| {
        let mut unit = vec![0.0; width];
        unit[a] = 1.0;
        let spread = levels::stacked(model, subject, &unit);
        spread.iter().zip(&cells).any(|(v, &jumps)| jumps && *v != 0.0)
    };
    let jumps: Vec<bool> = (0..width).map(moves).collect();
    Some(jumps).filter(|j| j.contains(&true)).unwrap_or_default()
}

/// A subject's [`Target`] at the parameters its draw was made with, and the free σ.
pub(crate) type At<'a> = (&'a (dyn Fn(usize, &mut dyn FnMut(&Target)) + Sync), &'a [usize]);

pub(crate) struct Newton {
    /// Per subject whether its draws are corrected: no density is cut where it is positive, and no
    /// draw has lacked a gradient.
    smooth: Vec<bool>,
    /// Per subject its [`jumping_axes`].
    jumps: Vec<Vec<bool>>,
    /// Per subject the κ of each block of its draw and where they start (`levels::kappa_blocks`).
    blocks: Vec<Vec<(Vec<usize>, usize)>>,
    /// Per subject the sum of `gᵀMg/rank` over its draws so far, and their number.
    steep: Vec<(f64, f64)>,
    draws: Vec<Option<Correction>>,
    /// The corrections of the second moments of η and of κ, averaged as those are.
    outer: [DMatrix<f64>; 2],
    /// Per posterior its [`sigma_curves`], since it was last renewed.
    curves: Vec<Option<Vec<Curve>>>,
    /// Per posterior its balanced coordinates where the likelihood jumps, since it was last renewed.
    balanced: Vec<Option<Option<Balanced>>>,
}

impl Newton {
    pub(crate) fn new(model: &CompiledModel, subjects: &[Subject]) -> Self {
        let cut =
            model.eta_densities.iter().chain(&model.kappa_densities).any(|d| d.is_truncated());
        let jumps: Vec<Vec<bool>> = subjects.iter().map(|s| jumping_axes(model, s)).collect();
        let blocks = |s: &Subject| levels::kappa_blocks(model, s, levels::width(model, s));
        Self {
            smooth: vec![!cut; subjects.len()],
            jumps,
            blocks: match model.n_kappa {
                0 => vec![Vec::new(); subjects.len()],
                _ => subjects.iter().map(blocks).collect(),
            },
            steep: vec![(0.0, 0.0); subjects.len()],
            draws: Vec::new(),
            outer: Default::default(),
            curves: Vec::new(),
            balanced: Vec::new(),
        }
    }

    /// At new modes and curvatures.
    pub(crate) fn renew(&mut self) {
        self.curves.clear();
        self.balanced.clear();
    }

    /// The draws `z` with the gradients at them, both at the parameters they were made with;
    /// `averaging`: with their corrections, in place of setting the strength alone. A subject that
    /// once has no gradient at its draw keeps plain statistics from then on: to leave out just
    /// those draws would be a choice by where the chain is.
    pub(crate) fn draw(
        &mut self, at: &[Option<Posterior>], averaging: bool, slot: impl Fn(usize) -> usize + Sync,
        curves: impl Fn(usize, &Posterior) -> Option<Vec<Curve>> + Sync,
        draw: impl Fn(usize) -> Option<(Vec<f64>, Vec<f64>)> + Sync, (on, free): At<'_>,
    ) {
        self.curves.resize_with(at.len(), || None);
        self.balanced.resize_with(at.len(), || None);
        // A subject with a jump: in the averaging phase only, its strength too.
        let made = crate::par::map(self.smooth.len(), |i| {
            let wanted = averaging && self.smooth[i] && !self.jumps[i].is_empty();
            let p = at[slot(i)].as_ref().filter(|_| wanted)?;
            self.balanced[slot(i)].is_none().then(|| {
                let mut made = None;
                on(i, &mut |target| made = Balanced::new(p, &self.jumps[i], target));
                made
            })
        });
        for (i, made) in made.into_iter().enumerate().filter(|(_, made)| made.is_some()) {
            self.balanced[slot(i)] = made;
        }
        let new = crate::par::map(self.smooth.len(), |i| {
            let wanted = averaging && self.smooth[i] && self.jumps[i].is_empty();
            let p = at[slot(i)].as_ref().filter(|_| wanted)?;
            self.curves[slot(i)].is_none().then(|| curves(i, p).unwrap_or_default())
        });
        for (i, new) in new.into_iter().enumerate().filter(|(_, new)| new.is_some()) {
            self.curves[slot(i)] = new;
        }
        let made = crate::par::map(self.smooth.len(), |i| {
            let jumps = !self.jumps[i].is_empty();
            let p = at[slot(i)].as_ref().filter(|_| self.smooth[i] && (averaging || !jumps))?;
            let Some((z, g)) = draw(i) else { return Some(None) };
            let (sum, n) = self.steep[i];
            if jumps {
                // No table, where its lines have no value: plain, for this posterior.
                let balanced = self.balanced[slot(i)].as_ref()?.as_ref()?;
                let mut score = None;
                on(i, &mut |target| score = balanced.score(p, &z, &g, target, free));
                let Some(score) = score else { return Some(None) };
                let steep = balanced.steep(&score);
                let correct = || balanced.correct(z, score, (n / sum).min(1.0));
                return Some(Some((steep, (n > 0.0).then(correct))));
            }
            let m = &p.l * p.l.transpose();
            let g = DVector::from_vec(g);
            let steep = g.dot(&(&m * &g)) / g.len() as f64;
            let curves = self.curves[slot(i)].as_deref().unwrap_or_default();
            let correct = || Correction::of(p, z, &m, &g, (n / sum).min(1.0), curves);
            Some(Some((steep, (averaging && n > 0.0).then(correct))))
        });
        self.draws = vec![None; made.len()];
        for (i, made) in made.into_iter().enumerate() {
            let Some(made) = made else { continue };
            self.smooth[i] = made.is_some();
            if let Some((steep, correction)) = made {
                self.steep[i] = (self.steep[i].0 + steep, self.steep[i].1 + 1.0);
                self.draws[i] = correction;
            }
        }
    }

    /// The draws' η, each with its correction of the mean.
    pub(crate) fn means(&self, etas: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut etas = etas.to_vec();
        for (eta, c) in etas.iter_mut().zip(&self.draws) {
            let Some(c) = c else { continue };
            eta.iter_mut().zip(c.mean.iter()).for_each(|(e, m)| *e += m);
        }
        etas
    }

    /// The corrections of subject `i`'s score in each free `σ²`.
    pub(crate) fn sigma(&self, i: usize) -> &[f64] {
        self.draws.get(i).and_then(Option::as_ref).map_or(&[], |c| &c.sigma)
    }

    /// Subject `i`'s correction of `ηₐη_b`.
    pub(crate) fn product(&self, i: usize, (a, b): (usize, usize)) -> f64 {
        self.draws.get(i).and_then(Option::as_ref).map_or(0.0, |c| c.outer[(a, b)])
    }

    /// The draws' `η_k` were all moved by `−by`.
    pub(crate) fn recentred(&mut self, k: usize, by: f64) {
        for c in self.draws.iter_mut().flatten() {
            let moved = &c.mean * by;
            c.outer.column_mut(k).axpy(-1.0, &moved, 1.0);
            let mut row = c.outer.row_mut(k);
            row -= moved.transpose();
        }
    }

    /// The draws' `η_k`, and what their second moments were averaged to, were scaled by `a`.
    pub(crate) fn rescaled(&mut self, k: usize, a: f64) {
        let draws = self.draws.iter_mut().flatten();
        for outer in draws.map(|c| {
            c.mean[k] *= a;
            &mut c.outer
        }) {
            outer.column_mut(k).scale_mut(a);
            outer.row_mut(k).scale_mut(a);
        }
        if k < self.outer[0].nrows() {
            self.outer[0].column_mut(k).scale_mut(a);
            self.outer[0].row_mut(k).scale_mut(a);
        }
    }

    /// The correction of the data's slope in `ln a`, `a` a common scale of the draws' `η_k`:
    /// `Σ z_k(g_k − z_k/ω²)`.
    pub(crate) fn scale_slope(&self, k: usize, omega: f64) -> f64 {
        self.draws.iter().flatten().map(|c| c.virial[k] - c.outer[(k, k)] / omega).sum()
    }

    /// Average the corrections of the second moments of η and, over its blocks, of κ with the step
    /// `gamma`, as SAEM averages those: `kept` says whether subject `i` is in the entry `(a, b)` of
    /// η's, and `counts` how many are.
    pub(crate) fn average(
        &mut self, gamma: f64, n_kappa: usize, kept: impl Fn(usize, usize, usize) -> bool,
        counts: &DMatrix<usize>,
    ) {
        let n_eta = counts.nrows();
        let mut sums = [DMatrix::zeros(n_eta, n_eta), DMatrix::zeros(n_kappa, n_kappa)];
        let mut blocks = DMatrix::<f64>::zeros(n_kappa, n_kappa);
        for (i, c) in self.draws.iter().enumerate() {
            let c = c.as_ref();
            for (ks, at) in &self.blocks[i] {
                for (a, &j) in ks.iter().enumerate() {
                    for (b, &l) in ks.iter().enumerate() {
                        blocks[(j, l)] += 1.0;
                        sums[1][(j, l)] += c.map_or(0.0, |c| c.outer[(at + a, at + b)]);
                    }
                }
            }
            let Some(c) = c else { continue };
            let own = c.outer.view((0, 0), (n_eta, n_eta));
            sums[0] += own.map_with_location(|a, b, v| if kept(i, a, b) { v } else { 0.0 });
        }
        sums[1].zip_apply(&blocks, |s, n| *s /= n.max(1.0));
        for (mean, sum) in self.outer.iter_mut().zip(&sums) {
            if mean.shape() != sum.shape() {
                *mean = DMatrix::zeros(sum.nrows(), sum.ncols());
            }
        }
        for (at, &n) in counts.iter().enumerate().filter(|(_, n)| **n > 0) {
            let mean = &mut self.outer[0][at];
            *mean += gamma * (sums[0][at] / n as f64 - *mean);
        }
        self.outer[1] = &self.outer[1] * (1.0 - gamma) + &sums[1] * gamma;
    }

    /// The averaged second moment `plain` of the η (`level` 0) or κ (1), corrected; as it is while
    /// the corrected one is no covariance over the `free` entries of Ω. Both are averages, so no
    /// iteration is taken or left for how it came out.
    pub(crate) fn second_moment(
        &self, level: usize, plain: &DMatrix<f64>, free: &DMatrix<bool>,
    ) -> DMatrix<f64> {
        if self.outer[level].shape() != plain.shape() {
            return plain.clone();
        }
        let corrected = plain + &self.outer[level];
        let of_omega = corrected.zip_map(free, |v, free| if free { v } else { 0.0 });
        if of_omega.cholesky().is_some() {
            corrected
        } else {
            plain.clone()
        }
    }
}

#[cfg(test)]
#[path = "saem_newton_tests.rs"]
mod tests;
