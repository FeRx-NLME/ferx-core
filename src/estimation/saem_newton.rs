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
//! In both phases. The exploration forgets its draws, but not their noise: with a constant gain the
//! noise of ω² acts as a penalty on `ln ω²` of the size gain × variance, whatever the number of
//! subjects, and a variance the data say little about drifts to zero. A correction that leaves the
//! share ρ of the variance takes the penalty down with it, and allows a larger gain
//! ([`Newton::gains`]).
//!
//! Between two renewals of the mode Ω can move far. `H` and `ẑ` follow it exactly in the prior:
//! `H + ΔΩ⁻¹` and `ẑ − (H + ΔΩ⁻¹)⁻¹ΔΩ⁻¹ẑ`. With the old ones a falling ω² steepens `g`, the
//! correction overshoots, and ω² falls further.

use crate::estimation::saem_balanced::{Balanced, Line};
use crate::estimation::saem_hmc::{Posterior, Target};
use crate::estimation::saem_levels as levels;
use crate::pk::event_driven::EventSchedule;
use crate::types::{CompiledModel, ModelParameters, Subject};
use ferx_model::internal::EtaDensityInternal as _;
use nalgebra::{DMatrix, DVector};

/// What a subject's corrections are made with: the centre `ẑ` and `M = H⁻¹`. The one place that
/// forms them. Zero rows and columns of `M` take a coordinate out: every identity here needs
/// `E[∂ⱼU] = 0` and `E[zᵢ∂ⱼU] = δᵢⱼ` for the `j` that `M` keeps, and nothing of the others.
/// `prior`: the present precision of the prior, that `H` and `ẑ` are to follow.
fn metric(at: &Posterior, prior: Option<DMatrix<f64>>) -> (DVector<f64>, DMatrix<f64>) {
    let mode = DVector::from_column_slice(&at.mode);
    match prior.and_then(|now| (&at.h + (now - &at.prior)).cholesky()) {
        Some(h) => {
            let m = h.inverse();
            (&m * (&at.h * mode), m)
        }
        None => (mode, &at.l * at.l.transpose()),
    }
}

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
    /// What `outer` times this has the strength `c`.
    pub(super) to_c: f64,
}

impl Correction {
    /// Of the draw `z`, `g` its gradient, with the strength `c` and for the second moments
    /// `of_squares`.
    fn of(
        (mode, m): &(DVector<f64>, DMatrix<f64>), z: Vec<f64>, g: &DVector<f64>, c: f64,
        of_squares: f64, curves: &[Curve],
    ) -> Self {
        let step = m * g * c;
        let virial = DVector::from_fn(g.len(), |j, _| c * (1.0 - z[j] * g[j]));
        let z = DVector::from_vec(z);
        let from_mode = &z - mode;
        let sigma = curves
            .iter()
            .map(|(b, a)| 0.5 * (c * a.dot(m) - (a * &from_mode).dot(&step)) - b.dot(&step));
        let sigma = sigma.collect();
        let sum = z + mode;
        let cross = m * g * sum.transpose() * 0.5;
        let outer = (m - &cross - cross.transpose()) * of_squares;
        Self { outer, mean: -step, sigma, virial, to_c: c / of_squares }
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
    /// Per subject whether its last draw had a correction, and of each coordinate the square and
    /// the correction.
    last: Vec<(bool, Vec<(f64, f64)>)>,
    /// Per η and per κ the sums over the draws of `ΔS²`, `ΔS·ΔC` and `ΔC²`: how the squares `S` and
    /// their corrections `C` changed from a draw to the next.
    changes: [Vec<[f64; 3]>; 2],
    /// The share of each correction of a second moment that is used: in the exploration the best
    /// one for a single draw; all of it in the averaging, where the noise of the mean counts.
    used: [DMatrix<f64>; 2],
    /// The gain of each entry of a second moment that the exploration came to, one where no
    /// correction has been measured.
    gain: [DMatrix<f64>; 2],
    /// Per posterior its balanced coordinates where the likelihood jumps, since it was last renewed.
    balanced: Vec<Option<Option<Balanced>>>,
    /// The tables they are made of, and the iteration of its phase these are from.
    lines: Vec<Option<Option<Vec<Line>>>>,
    lines_from: usize,
    /// Per subject the move its chain is to make within its orbit, a coordinate and its change, and
    /// how many it has had.
    moves: Vec<(Option<(usize, f64)>, usize)>,
}

/// Per effect the smallest value of its block, over the `free` entries of Ω.
fn of_block(mut v: Vec<f64>, free: &DMatrix<bool>) -> Vec<f64> {
    let n = v.len();
    for _ in 0..n {
        for (a, b) in (0..n * n).map(|i| (i / n, i % n)).filter(|&at| free[at]) {
            v[a] = v[a].min(v[b]);
            v[b] = v[a];
        }
    }
    v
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
            last: vec![(false, Vec::new()); subjects.len()],
            changes: [vec![[0.0; 3]; model.n_eta], vec![[0.0; 3]; model.n_kappa]],
            used: [model.n_eta, model.n_kappa].map(|n| DMatrix::from_element(n, n, 1.0)),
            gain: [model.n_eta, model.n_kappa].map(|n| DMatrix::from_element(n, n, 1.0)),
            balanced: Vec::new(),
            lines: Vec::new(),
            lines_from: 0,
            moves: vec![(None, 0); subjects.len()],
        }
    }

    /// Take in the present draws `z(i)`: how their squares and the corrections changed.
    fn measure(&mut self, z: impl Fn(usize) -> Vec<f64>) {
        for i in 0..self.last.len() {
            let of = |(j, z): (usize, f64)| (z * z, self.product(i, (j, j)));
            let now: Vec<_> = z(i).into_iter().enumerate().map(of).collect();
            let corrected = self.draws.get(i).is_some_and(Option::is_some);
            // Between a draw with a correction and one without, all of it would count as a change.
            if self.last[i].0 != corrected {
                self.last[i].1.clear();
            }
            let etas = (0..self.changes[0].len()).map(|j| (0, j, j));
            let of_block = |(ks, at): &(Vec<usize>, usize)| {
                let at = *at;
                ks.clone().into_iter().enumerate().map(move |(a, k)| (1, k, at + a))
            };
            for (level, k, j) in etas.chain(self.blocks[i].iter().flat_map(of_block)) {
                let (Some(was), Some(now)) = (self.last[i].1.get(j), now.get(j)) else { continue };
                let (s, c) = (now.0 - was.0, now.1 - was.1);
                let sums = &mut self.changes[level][k];
                *sums = [sums[0] + s * s, sums[1] + s * c, sums[2] + c * c];
            }
            self.last[i] = (corrected, now);
        }
    }

    /// The [`gains`](Self::gains) of both levels at the present draws `z(i)`, by the draws before
    /// them: a gain that knows the draw it multiplies would be biased.
    pub(crate) fn gains_before(
        &mut self, free: [Option<&DMatrix<bool>>; 2], gamma: f64, averaging: bool,
        z: impl Fn(usize) -> Vec<f64>,
    ) -> [Option<DMatrix<f64>>; 2] {
        let gains = [0, 1].map(|l| Some(self.gains(l, free[l]?, gamma, averaging)));
        if !averaging {
            self.measure(z);
        }
        gains
    }

    /// The gain of each entry of `level`'s second moment where plain draws have `gamma`.
    ///
    /// - In the exploration `gamma/√ρ`, at most one, where the corrected squares have the share `ρ`
    ///   of the plain ones' variance: one draw then moves Ω no further than a plain one. Far from
    ///   the solution a correction can add noise, so each is used with the regression's share
    ///   `−Cov(S, C)/Var(C)` in `[0, 1]`, with which `ρ` is at most one. A block of Ω has one share
    ///   and one gain, the smallest of its effects': it stays a covariance.
    /// - In the averaging the exploration's last one until `gamma` is below it: to start again from
    ///   one would replace Ω by a single draw. `gamma` itself where no correction has been
    ///   measured. The corrections are used in full.
    fn gains(
        &mut self, level: usize, free: &DMatrix<bool>, gamma: f64, averaging: bool,
    ) -> DMatrix<f64> {
        if averaging {
            self.used[level].fill(1.0);
            return self.gain[level].map(|gain| gain.min(gamma));
        }
        let changes = &self.changes[level];
        let share = |&[_, sc, c]: &[f64; 3]| {
            if c > 0.0 {
                (-sc / c).clamp(0.0, 1.0)
            } else {
                1.0
            }
        };
        let used = of_block(changes.iter().map(share).collect(), free);
        let gain = |(&[s, sc, c], u): (&[f64; 3], &f64)| {
            let left = (s + u * (2.0 * sc + u * c)).max(0.0);
            if s > 0.0 {
                (gamma * (s / left).sqrt()).min(1.0)
            } else {
                gamma
            }
        };
        let gains: Vec<f64> = changes.iter().zip(&used).map(gain).collect();
        let measured =
            gains.iter().zip(changes).map(|(&g, sums)| if sums[2] > 0.0 { g } else { 1.0 });
        let measured = of_block(measured.collect(), free);
        let gains = of_block(gains, free);
        let entries = |v: Vec<f64>| DMatrix::from_fn(v.len(), v.len(), |a, b| v[a].min(v[b]));
        self.used[level] = entries(used);
        self.gain[level] = entries(measured);
        entries(gains)
    }

    /// At new modes and curvatures, in iteration `k` of a phase. The tables across the jumps are
    /// exact at any age, and a poor fit only costs moves. They are made anew each time the
    /// iterations of the phase have doubled, our own choice: their number then grows with the
    /// logarithm of the run.
    pub(crate) fn renew(&mut self, k: usize) {
        self.curves.clear();
        self.balanced.clear();
        if k < self.lines_from || k >= 2 * self.lines_from {
            self.lines.clear();
            self.lines_from = k;
        }
    }

    /// The draws `z` with the gradients at them, both at the parameters they were made with;
    /// `averaging`: with that of σ's score too. `prior(i, n)`: the present precision of subject `i`'s
    /// prior, none where a random effect is not normal. A subject that once has no gradient at its
    /// draw keeps plain statistics from then on: to leave out just those draws would be a choice by
    /// where the chain is.
    pub(crate) fn draw(
        &mut self, at: &[Option<Posterior>], averaging: bool, slot: impl Fn(usize) -> usize + Sync,
        curves: impl Fn(usize, &Posterior) -> Option<Vec<Curve>> + Sync,
        prior: impl Fn(usize, usize) -> Option<DMatrix<f64>> + Sync,
        draw: impl Fn(usize) -> Option<(Vec<f64>, Vec<f64>)> + Sync, (on, free): At<'_>,
        own: impl Fn(usize, &Target, &[f64], &[usize]) -> (f64, Vec<f64>) + Sync,
        uniform: impl Fn(usize) -> f64 + Sync,
    ) {
        self.curves.resize_with(at.len(), || None);
        self.balanced.resize_with(at.len(), || None);
        self.lines.resize_with(at.len(), || None);
        // A subject with a jump: its tables.
        let made = crate::par::map(self.smooth.len(), |i| {
            let wanted = self.smooth[i] && !self.jumps[i].is_empty();
            let p = at[slot(i)].as_ref().filter(|_| wanted)?;
            self.balanced[slot(i)].is_none().then(|| {
                let mut lines = None;
                if self.lines[slot(i)].is_none() {
                    on(i, &mut |target| lines = Some(Line::all(p, &self.jumps[i], target)));
                }
                let of = lines.as_ref().or(self.lines[slot(i)].as_ref());
                (of.and_then(Option::as_ref).and_then(|of| Balanced::new(p, of)), lines)
            })
        });
        for (i, made) in made.into_iter().enumerate() {
            let Some((balanced, lines)) = made else { continue };
            self.balanced[slot(i)] = Some(balanced);
            if lines.is_some() {
                self.lines[slot(i)] = lines;
            }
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
            let p = at[slot(i)].as_ref().filter(|_| self.smooth[i])?;
            let Some((z, g)) = draw(i) else { return Some(None) };
            let (sum, n) = self.steep[i];
            let c = if n > 0.0 { (n / sum).min(1.0) } else { 0.0 };
            // The exploration learns how far to use a correction of a square over all subjects.
            let of_squares = if averaging { c } else { 1.0 };
            if !self.jumps[i].is_empty() {
                // No table, where its lines have no value: plain, for this posterior.
                let balanced = self.balanced[slot(i)].as_ref()?.as_ref()?;
                let free = if averaging { free } else { &[] };
                let mut score = None;
                let lines = self.lines[slot(i)].as_ref()?.as_ref()?;
                on(i, &mut |target| {
                    let here = own(i, target, &z, free);
                    score = balanced.score(lines, &z, &g, here, target, free);
                });
                let Some(score) = score else { return Some(None) };
                let centre = balanced.metric(p, prior(i, p.mode.len()));
                let steep = score.steep(&centre.1);
                let chosen = score.choose(self.moves[i].1, uniform(i));
                let correct = || Balanced::correct(&centre, z, score, c, of_squares);
                return Some(Some((steep, (of_squares > 0.0).then(correct), Some(chosen))));
            }
            let centre = metric(p, prior(i, p.mode.len()));
            let g = DVector::from_vec(g);
            let steep = g.dot(&(&centre.1 * &g)) / g.len() as f64;
            let curves = self.curves[slot(i)].as_deref().unwrap_or_default();
            let correct = || Correction::of(&centre, z, &g, c, of_squares, curves);
            Some(Some((steep, (of_squares > 0.0).then(correct), None)))
        });
        self.draws = vec![None; made.len()];
        for (i, made) in made.into_iter().enumerate() {
            let Some(made) = made else { continue };
            self.smooth[i] = made.is_some();
            if let Some((steep, correction, chosen)) = made {
                self.moves[i] = (chosen, self.moves[i].1 + 1);
                self.steep[i] = (self.steep[i].0 + steep, self.steep[i].1 + 1.0);
                self.draws[i] = correction;
            }
        }
    }

    /// The move of subject `i`'s chain within its orbit, to be made once the draw it leaves has been
    /// used. As a change: the M-steps shift every η, and the point it goes to with it.
    pub(crate) fn take_move(&mut self, i: usize) -> Option<(usize, f64)> {
        self.moves[i].0.take().filter(|m| m.1 != 0.0)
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

    /// Subject `i`'s correction of `ηⱼ²` with its own strength, for an average that uses no share.
    pub(crate) fn square(&self, i: usize, j: usize) -> f64 {
        let of = |c: &Correction| c.to_c * c.outer[(j, j)];
        self.draws.get(i).and_then(Option::as_ref).map_or(0.0, of)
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
        for (_, by) in self.moves.iter_mut().flat_map(|m| &mut m.0).filter(|m| m.0 == k) {
            *by *= a;
        }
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
        self.draws.iter().flatten().map(|c| c.virial[k] - c.to_c * c.outer[(k, k)] / omega).sum()
    }

    /// Average the corrections of the second moments of η and, over its blocks, of κ with the steps
    /// `gamma`, as SAEM averages those: `kept` says whether subject `i` is in the entry `(a, b)` of
    /// η's, and `counts` how many are.
    pub(crate) fn average(
        &mut self, gamma: &[DMatrix<f64>; 2], kept: impl Fn(usize, usize, usize) -> bool,
        counts: &DMatrix<usize>,
    ) {
        let (n_eta, n_kappa) = (counts.nrows(), gamma[1].nrows());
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
            *mean += gamma[0][at] * (self.used[0][at] * sums[0][at] / n as f64 - *mean);
        }
        let sum = sums[1].component_mul(&self.used[1]);
        self.outer[1] += (sum - &self.outer[1]).component_mul(&gamma[1]);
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
