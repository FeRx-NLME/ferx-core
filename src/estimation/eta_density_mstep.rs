//! The M-step of a non-Gaussian random-effect distribution (#1716,
//! `crate::stats::eta_density`): its Ω block and its shape θ (ν, μ) from the latent draws.
//!
//! A Gaussian block has a sufficient statistic, `E[zzᵀ]`, and keeps its closed form. A
//! density group generally has none, so its parameters `ψ` move along the exact score of
//! the complete-data prior `Σᵢ ln p(zᵢ; ψ)`, preconditioned by its information:
//!
//! - **SAEM** ([`DensityMstep::sa_step`]) takes one step per iteration on the current draws,
//!   `ψ ← ψ + γ I⁻¹ s`, with the information `I` (the sum of per-subject score outer
//!   products) averaged at the same `γ`. This is the "expected gradients, single
//!   iteration" rule NONMEM applies to parameters without a sufficient statistic
//!   (*Introduction to NONMEM 7.5*, §I.34). By Fisher's identity its fixed point is the
//!   MLE.
//! - **MCEM** ([`DensityMstep::maximise`]) maximises the importance-weighted prior of one
//!   iteration's draws outright, by the same Fisher scoring run to convergence.
//!
//! Both backtrack so that a step never lowers the objective it is a step on.
//!
//! `ψ` is unconstrained: a univariate group's `ln ω`, a t block's Cholesky factor (log
//! diagonal, raw off-diagonal), and a shape θ on the logit of its position between its
//! bounds. A FIXed ω or θ is left out of `ψ`. The score comes from forward duals of the
//! one prior implementation ([`crate::stats::eta_density::correction_g`] beside the
//! Gaussian term), so it is exact.

use ferx_model::internal::EtaDensityInternal;
use ferx_model::math::PortableMath;

use crate::sens::jet::DualT;
use crate::sens::num::PkNum;
use crate::stats::eta_density::{correction, correction_g, EtaDensity};
use crate::types::CompiledModel;
use nalgebra::{DMatrix, DVector};

/// Where a group's free parameters sit in `ψ`.
#[derive(Debug, Clone)]
struct GroupLayout {
    /// Whether Ω's block is free (not FIX).
    omega_free: bool,
    /// The block is diagonal (`EtaDensity::diagonal_omega`): its packed entries are the
    /// `n` log-diagonal Cholesky entries alone, and the off-diagonals stay 0.
    diag: bool,
    /// Per shape θ of the group (in `shape_thetas` order): its index and bounds when free,
    /// `None` when FIXed (read from θ).
    shapes: Vec<Option<(usize, f64, f64)>>,
    /// `n(n+1)/2` Cholesky entries (row-major lower triangle) when `omega_free`.
    n_chol: usize,
}

impl GroupLayout {
    fn dim(&self) -> usize {
        self.n_chol + self.shapes.iter().filter(|s| s.is_some()).count()
    }
}

/// The density groups' M-step state: per group, the SA-averaged information.
#[derive(Debug, Clone)]
pub(crate) struct DensityMstep {
    /// The density groups this M-step serves (the BSV ones, or the κ ones against Ω_IOV).
    groups: Vec<EtaDensity>,
    layouts: Vec<GroupLayout>,
    info: Vec<Option<DMatrix<f64>>>,
    /// Per group whether a step did not follow the edge of its support.
    unreliable: Vec<bool>,
    /// Per group the edges before and after its last step, where it followed them.
    moved: Vec<Option<(Edge, Edge)>>,
    /// Per group the scores of its steps along an edge while they are averaged.
    scores: Vec<Vec<DVector<f64>>>,
}

/// `logit((θ − lo)/(hi − lo))`, and back.
fn to_unit(theta: f64, lo: f64, hi: f64) -> f64 {
    let u = ((theta - lo) / (hi - lo)).clamp(1e-12, 1.0 - 1e-12);
    (u / (1.0 - u)).pln()
}

fn from_unit<T: PkNum>(phi: T, lo: f64, hi: f64) -> T {
    let one = T::from_f64(1.0);
    T::from_f64(lo) + T::from_f64(hi - lo) * (one / (one + (-phi).exp()))
}

impl DensityMstep {
    /// Keep each density block at the previous iterate while updating the Gaussian
    /// blocks. The density M-step owns those blocks and starts from that iterate.
    pub(crate) fn restore_omega_blocks(&self, omega: &mut DMatrix<f64>, previous: &DMatrix<f64>) {
        for group in &self.groups {
            for &i in group.etas() {
                for &j in group.etas() {
                    omega[(i, j)] = previous[(i, j)];
                }
            }
        }
    }

    /// The state for `model`'s density groups, or `None` for a Gaussian model. `omega_fixed`
    /// and `theta_fixed` are per ETA and per θ; `theta_bounds` are the natural-scale bounds.
    pub(crate) fn new(
        model: &CompiledModel, omega_fixed: &[bool], theta_fixed: &[bool],
        theta_bounds: &[(f64, f64)],
    ) -> Option<Self> {
        Self::for_groups(&model.eta_densities, omega_fixed, theta_fixed, theta_bounds)
    }

    /// [`Self::new`] for κ: the model's κ density groups, against Ω_IOV, `kappa_fixed`
    /// per κ.
    pub(crate) fn for_kappas(
        model: &CompiledModel, kappa_fixed: &[bool], theta_fixed: &[bool],
        theta_bounds: &[(f64, f64)],
    ) -> Option<Self> {
        Self::for_groups(&model.kappa_densities, kappa_fixed, theta_fixed, theta_bounds)
    }

    /// The state for `groups`, `None` without any.
    pub(crate) fn for_groups(
        groups: &[EtaDensity], omega_fixed: &[bool], theta_fixed: &[bool],
        theta_bounds: &[(f64, f64)],
    ) -> Option<Self> {
        if groups.is_empty() {
            return None;
        }
        let layouts: Vec<GroupLayout> = groups
            .iter()
            .map(|d| {
                let n = d.etas().len();
                let omega_free =
                    !d.etas().iter().any(|&a| omega_fixed.get(a).copied().unwrap_or(false));
                let shapes = d
                    .shape_thetas()
                    .iter()
                    .map(|&k| {
                        let (lo, hi) = theta_bounds[k];
                        (!theta_fixed.get(k).copied().unwrap_or(false) && lo < hi)
                            .then_some((k, lo, hi))
                    })
                    .collect();
                let diag = d.diagonal_omega();
                GroupLayout {
                    omega_free,
                    diag,
                    shapes,
                    n_chol: match (omega_free, diag) {
                        (false, _) => 0,
                        (true, true) => n,
                        (true, false) => n * (n + 1) / 2,
                    },
                }
            })
            .collect();
        let n = layouts.len();
        let (info, unreliable, moved) = (vec![None; n], vec![false; n], vec![None; n]);
        let groups = groups.to_vec();
        Some(Self { groups, layouts, info, unreliable, moved, scores: vec![vec![]; n] })
    }

    /// Put a draw that the last step left outside its support where it was between the edges. From
    /// outside, every other step of the fit reads an infinite value.
    pub(crate) fn carry(&self, eta: &mut [f64], of: &dyn Fn(&EtaDensity) -> bool) {
        for (d, moved) in self.groups.iter().zip(&self.moved).filter(|(d, _)| of(d)) {
            let Some(((low, high), (new_low, new_high))) = *moved else { continue };
            let z = &mut eta[d.etas()[0]];
            if *z > new_low && *z < new_high {
                continue;
            }
            *z = match (low.is_finite(), high.is_finite()) {
                (true, true) => new_low + (*z - low) * (new_high - new_low) / (high - low),
                (true, false) => new_low + (*z - low),
                _ => new_high - (high - *z),
            };
        }
    }

    /// The effects with an edge that a step did not follow.
    pub(crate) fn unreliable(&self) -> impl Iterator<Item = usize> + '_ {
        let groups = self.groups.iter().zip(&self.unreliable).filter(|(_, u)| **u);
        groups.flat_map(|(d, _)| d.etas().iter().copied())
    }

    /// The effects whose edge was still on its way at the end. Where the likelihood is highest its
    /// score has mean zero. At ten, a width 5 % off costs one unit of `−2 log L`.
    pub(crate) fn moving(&self) -> impl Iterator<Item = usize> + '_ {
        let groups = self.groups.iter().zip(&self.scores).filter(|(_, s)| {
            // The second half: a width that arrived on the way is there.
            let of = |k: usize| s[s.len() / 2..].iter().map(move |s| s[k]).collect::<Vec<_>>();
            (0..s.first().map_or(0, DVector::len)).any(|k| {
                let (mean, se) = batch_mean(&of(k));
                mean.abs() >= 10.0 && mean.abs() >= 10.0 * se
            })
        });
        groups.flat_map(|(d, _)| d.etas().iter().copied())
    }

    /// The θ indices this M-step owns: every free shape θ. The data M-step must leave them
    /// alone (they enter the prior only).
    pub(crate) fn owned_thetas(&self) -> Vec<usize> {
        self.layouts.iter().flat_map(|l| l.shapes.iter().filter_map(|s| s.map(|s| s.0))).collect()
    }

    /// One SAEM step for every group on the current latent draws `etas` (one per subject),
    /// at SA gain `gamma`, writing the new Ω blocks into `omega` and shape θs into `theta`
    /// (natural scale).
    ///
    /// Each group steps on the subjects `keep(group, subject)`
    /// admits: under a `[mixture]` ω override (#2669 review, finding 9) a class's subjects
    /// leave the base step of the overridden group only, not of every density group.
    pub(crate) fn sa_step(
        &mut self, _model: &CompiledModel, etas: &[Vec<f64>],
        keep: &dyn Fn(&EtaDensity, usize) -> bool, pull: Pull<'_>, omega: &mut DMatrix<f64>,
        theta: &mut [f64], gamma: f64,
    ) {
        for g in 0..self.layouts.len() {
            self.moved[g] = None;
            let layout = self.layouts[g].clone();
            if layout.dim() == 0 {
                continue;
            }
            let d = &self.groups[g];
            let draws: Vec<(&[f64], f64)> = etas
                .iter()
                .enumerate()
                .filter(|&(i, _)| keep(d, i))
                .map(|(_, e)| (e.as_slice(), 1.0))
                .collect();
            if draws.is_empty() {
                continue;
            }
            let psi = pack(d, &layout, omega, theta);
            let Some((mut s, mut j)) = score_and_info(d, &layout, &psi, &draws, omega, theta)
            else {
                continue;
            };
            // Where the density vanishes at its edge the score is the marginal's as it is.
            let edges = d.has_edge().then(|| support(d, &draws, omega, theta)).flatten();
            let edges = edges.filter(|e| e.iter().any(|e| e.0.is_finite() || e.1.is_finite()));
            let bounded = edges.as_deref().and_then(|edges| {
                let &[edge] = edges else { return None };
                // `latent_cdf` is not that of a truncated kind.
                if d.is_truncated() {
                    return None;
                }
                let kept: Vec<_> = (0..etas.len()).filter(|&i| keep(d, i)).collect();
                let kept: Vec<_> = kept.into_iter().map(|i| (i, etas[i].as_slice())).collect();
                let pull = |i: usize| pull(i, d.etas()[0], edge);
                bounded_score_and_info((d, &layout, &psi), &kept, pull, omega, theta)
            });
            self.unreliable[g] |= edges.is_some() && bounded.is_none();
            let follows_edge = bounded.is_some();
            if let Some(bounded) = bounded {
                (s, j) = bounded;
            }
            let g_eff = gamma.clamp(0.0, 1.0);
            if follows_edge && g_eff < 1.0 {
                self.scores[g].push(s.clone());
            }
            let before = self.info[g].take();
            let kept = match &before {
                Some(i) => i + (&j - i) * g_eff,
                None => j,
            };
            // A draw beside the edge has a large score, and would shorten its own step by the
            // information it adds: outward steps would be short and inward ones long. Along an edge
            // the information is that of the iterations before.
            let info = before.filter(|_| follows_edge).unwrap_or_else(|| kept.clone());
            if let Some(step) = info.clone().lu().solve(&s) {
                if let (true, Some(old)) = (follows_edge, edges) {
                    // The draws' own objective ends where the edge would leave one of them out;
                    // `carry` takes that one along, from a draw that is still inside. At most half
                    // a unit of a log or a logit.
                    let mut share = g_eff.min(0.5 / step.amax());
                    let new = loop {
                        unpack(d, &layout, &(&psi + &step * share), omega, theta);
                        match support(d, &draws, omega, theta) {
                            None if share > 1e-9 => share *= 0.5,
                            new => break new,
                        }
                    };
                    self.moved[g] = new.map(|new| (old[0], new[0]));
                } else {
                    let psi_new =
                        backtrack(d, &layout, &psi, &(step * g_eff), &draws, omega, theta);
                    unpack(d, &layout, &psi_new, omega, theta);
                }
            }
            self.info[g] = Some(kept);
        }
    }

    /// The MCEM M-step: maximise `Σ w ln p(z; ψ)` over importance-weighted draws
    /// (`(z, w)`, the weights of each subject summing to 1) by Fisher scoring.
    pub(crate) fn maximise(
        &self, _model: &CompiledModel, draws: &[(&[f64], f64)], omega: &mut DMatrix<f64>,
        theta: &mut [f64],
    ) {
        for (g, layout) in self.layouts.iter().enumerate() {
            if layout.dim() == 0 {
                continue;
            }
            let d = &self.groups[g];
            for _ in 0..100 {
                let psi = pack(d, layout, omega, theta);
                let Some((s, j)) = score_and_info(d, layout, &psi, draws, omega, theta) else {
                    break;
                };
                let Some(step) = j.lu().solve(&s) else {
                    break;
                };
                let psi_new = backtrack(d, layout, &psi, &step, draws, omega, theta);
                let moved = (&psi_new - &psi).amax();
                unpack(d, layout, &psi_new, omega, theta);
                if moved < 1e-10 {
                    break;
                }
            }
        }
    }
}

/// The prior on one Ω block for [`mh_group_omega_prior`] (#1716).
#[derive(Debug, Clone)]
pub(crate) enum BlockPrior {
    /// `IW(ν, Λ)`: `−(ν + n + 1)/2 ln|Ω| − ½ tr(ΛΩ⁻¹)`.
    InverseWishart { nu: f64, lambda: DMatrix<f64> },
    /// `W(ν, Λ/ν)` (mean Λ): `(ν − n − 1)/2 ln|Ω| − ½ ν tr(Λ⁻¹Ω)`.
    Wishart { nu: f64, lambda: DMatrix<f64> },
    /// LKJ(η) on the correlation `R`, `IG(a, bᵢ)` on each variance `ωᵢ`, with the
    /// Jacobian `|∂Ω/∂(ω, R)| = Πᵢ ωᵢ^{(n−1)/2}`: `(η − 1) ln|R| + Σᵢ ln IG(ωᵢ) −
    /// ((n − 1)/2) Σᵢ ln ωᵢ`.
    Lkj { eta: f64, a: f64, b: Vec<f64> },
    /// A diagonal block (`EtaDensity::diagonal_omega`, #1716): each variance under its own
    /// 1×1 prior, the marginal each ETA would carry on its own `omega` line.
    Diagonal(Vec<BlockPrior>),
}

impl BlockPrior {
    /// `ln p(Ω)` up to a constant, `−∞` for a non-PD block.
    pub(crate) fn log_density(&self, om: &DMatrix<f64>) -> f64 {
        if let BlockPrior::Diagonal(ps) = self {
            return ps
                .iter()
                .enumerate()
                .map(|(i, p)| p.log_density(&DMatrix::from_element(1, 1, om[(i, i)])))
                .sum();
        }
        let n = om.nrows() as f64;
        let Some(ch) = om.clone().cholesky() else {
            return f64::NEG_INFINITY;
        };
        let log_det = 2.0 * ch.l().diagonal().iter().map(|v| v.pln()).sum::<f64>();
        match self {
            BlockPrior::InverseWishart { nu, lambda } => {
                let oi = ch.inverse();
                -0.5 * (nu + n + 1.0) * log_det - 0.5 * (lambda * oi).trace()
            }
            BlockPrior::Wishart { nu, lambda } => {
                let Some(li) = lambda.clone().try_inverse() else {
                    return f64::NEG_INFINITY;
                };
                0.5 * (nu - n - 1.0) * log_det - 0.5 * nu * (li * om).trace()
            }
            BlockPrior::Lkj { eta, a, b } => {
                let d: Vec<f64> = (0..om.nrows()).map(|i| om[(i, i)]).collect();
                let log_det_r = log_det - d.iter().map(|v| v.pln()).sum::<f64>();
                let mut lp = (eta - 1.0) * log_det_r;
                for (i, &w) in d.iter().enumerate() {
                    lp += -(a + 1.0) * w.pln() - b[i] / w;
                }
                lp - 0.5 * (n - 1.0) * d.iter().map(|v| v.pln()).sum::<f64>()
            }
            BlockPrior::Diagonal(_) => unreachable!("returned above"),
        }
    }
}

/// Bayes (#1716): one random-walk Metropolis move on a density group's Ω block, for its
/// full conditional `∝ Πᵢ p(zᵢ; Ω_g, θ) · IW(Ω_g; ν, Λ)`. The prior is the marginal the
/// conjugate update's inverse Wishart puts on the block (`ν = ν₀ − (p − n_g)`,
/// `Λ = Λ₀`'s block), so Gaussian and density blocks share one prior; for one ETA it is
/// the inverse gamma `IG(ν/2, Λ/2)`. The walk is on the block's log-Cholesky `ψ`, with the
/// Jacobian `|∂Ω/∂ψ| ∝ Πᵢ L_iiⁿ⁻ⁱ⁺²` in the target. Moves `omega`'s block in place;
/// returns whether the move was accepted.
/// Under any [`BlockPrior`]; the inverse Wishart is the conjugate update's own.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mh_group_omega_prior(
    d: &EtaDensity, etas: &[Vec<f64>], omega: &mut DMatrix<f64>, theta: &[f64], prior: &BlockPrior,
    step: f64, rng: &mut impl rand::Rng,
) -> bool {
    use ferx_model::dist::{Distribution, StandardNormal, Uniform};
    let n = d.etas().len();
    let diag = d.diagonal_omega();
    let layout = GroupLayout {
        omega_free: true,
        diag,
        shapes: vec![None; d.shape_thetas().len()],
        n_chol: if diag { n } else { n * (n + 1) / 2 },
    };
    let log_target = |psi: &DVector<f64>| -> f64 {
        let l = chol_from(&layout, n, psi.as_slice());
        let mut log_det = 0.0;
        let mut log_jac = 0.0;
        for (i, row) in l.iter().enumerate() {
            log_det += 2.0 * row[i].pln();
            // ψ → Ω: the log-Cholesky Jacobian, or for a diagonal block ωᵢ = e^{2ψᵢ}'s.
            log_jac += if diag { 2.0 } else { (n - i + 1) as f64 } * row[i].pln();
        }
        let lm = DMatrix::from_fn(n, n, |i, j| l[i][j]);
        let om = &lm * lm.transpose();
        let _ = log_det;
        let mut lp = prior.log_density(&om) + log_jac;
        for e in etas {
            lp += group_log_density(d, &layout, psi.as_slice(), &group_z(d, e), omega, theta);
        }
        lp
    };
    let psi0 = pack(d, &layout, omega, theta);
    let psi1 = DVector::from_iterator(
        psi0.len(),
        psi0.iter().map(|&v| {
            let n: f64 = StandardNormal.sample(rng);
            v + step * n
        }),
    );
    let (l0, l1) = (log_target(&psi0), log_target(&psi1));
    let log_u =
        Uniform::new(0.0f64, 1.0).map_or(0.0, |u| u.sample(rng)).max(f64::MIN_POSITIVE).pln();
    if l1.is_finite() && log_u < l1 - l0 {
        let mut theta_scratch = theta.to_vec();
        unpack(d, &layout, &psi1, omega, &mut theta_scratch);
        true
    } else {
        false
    }
}

/// `ψ` of group `d` at the current `omega` and `theta`.
fn pack(d: &EtaDensity, l: &GroupLayout, omega: &DMatrix<f64>, theta: &[f64]) -> DVector<f64> {
    let mut v = Vec::with_capacity(l.dim());
    if l.omega_free {
        let n = d.etas().len();
        let block = DMatrix::from_fn(n, n, |i, j| omega[(d.etas()[i], d.etas()[j])]);
        let chol = block.clone().cholesky().map(|c| c.l()).unwrap_or_else(|| {
            DMatrix::from_diagonal(&block.diagonal().map(|x| x.max(1e-12).sqrt()))
        });
        for i in 0..n {
            for j in 0..=i {
                if i == j {
                    v.push(chol[(i, i)].pln());
                } else if !l.diag {
                    v.push(chol[(i, j)]);
                }
            }
        }
    }
    for &(k, lo, hi) in l.shapes.iter().flatten() {
        v.push(to_unit(theta[k], lo, hi));
    }
    DVector::from_vec(v)
}

/// Write `ψ` back into `omega` and `theta`.
fn unpack(
    d: &EtaDensity, l: &GroupLayout, psi: &DVector<f64>, omega: &mut DMatrix<f64>,
    theta: &mut [f64],
) {
    if l.omega_free {
        let n = d.etas().len();
        let lch = chol_from(l, n, &psi.as_slice()[..l.n_chol]);
        for (i, &a) in d.etas().iter().enumerate() {
            for (j, &b) in d.etas().iter().enumerate() {
                omega[(a, b)] = (0..n).map(|k| lch[i][k] * lch[j][k]).sum();
            }
        }
    }
    for (j, &(k, lo, hi)) in l.shapes.iter().flatten().enumerate() {
        theta[k] = from_unit(psi[l.n_chol + j], lo, hi);
    }
}

/// The lower Cholesky factor from a layout's packed entries: [`chol_of`]'s, or for a
/// diagonal block the diagonal alone.
fn chol_from<T: PkNum>(l: &GroupLayout, n: usize, p: &[T]) -> Vec<Vec<T>> {
    if !l.diag {
        return chol_of(n, p);
    }
    let mut m = vec![vec![T::from_f64(0.0); n]; n];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = p[i].exp();
    }
    m
}

/// The lower Cholesky factor from its packed entries (log diagonal).
fn chol_of<T: PkNum>(n: usize, p: &[T]) -> Vec<Vec<T>> {
    let mut l = vec![vec![T::from_f64(0.0); n]; n];
    let mut at = 0;
    for (i, row) in l.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate().take(i + 1) {
            *x = if i == j { p[at].exp() } else { p[at] };
            at += 1;
        }
    }
    l
}

/// The mean of a chain's values and its standard error, from the means of `√n` batches.
fn batch_mean(x: &[f64]) -> (f64, f64) {
    let size = (x.len() as f64).sqrt().ceil() as usize;
    let means: Vec<f64> =
        x.chunks_exact(size.max(1)).map(|b| b.iter().sum::<f64>() / size as f64).collect();
    let n = means.len() as f64;
    let mean = means.iter().sum::<f64>() / n;
    let squares = means.iter().map(|m| (m - mean).powi(2)).sum::<f64>();
    (mean, (squares / (n * (n - 1.0))).sqrt())
}

/// The edges of a coordinate's support.
pub(crate) type Edge = (f64, f64);

/// Those of the `groups`' coordinates among `n`, from any point `z` inside; infinite for the
/// others. By bisection on where the density is one: it alone knows its support.
pub(crate) fn edges(
    groups: &[EtaDensity], z: &[f64], prior: &DMatrix<f64>, theta: &[f64],
) -> Vec<Edge> {
    let mut edges = vec![(f64::NEG_INFINITY, f64::INFINITY); z.len()];
    for d in groups {
        for &a in d.etas() {
            let inside = |by: f64| {
                let mut z = z.to_vec();
                z[a] += by;
                correction(std::slice::from_ref(d), &z, prior, theta).is_finite()
            };
            let edge = |side: f64| {
                let out = (-10..10).map(|k| side * 2f64.powi(k)).find(|&by| !inside(by));
                out.map_or(side * f64::INFINITY, |mut out| {
                    let mut within = 0.0;
                    for _ in 0..60 {
                        let middle = 0.5 * (within + out);
                        *(if inside(middle) { &mut within } else { &mut out }) = middle;
                    }
                    z[a] + within
                })
            };
            edges[a] = (edge(-1.0), edge(1.0));
        }
    }
    edges
}

/// `h` at `z` and its gradient: one, and over the last posterior SD before an edge the distance to
/// it in that SD.
pub(crate) fn fade(z: &[f64], m: &DMatrix<f64>, edges: &[Edge]) -> (f64, DVector<f64>) {
    let (mut h, mut dh) = (1.0, DVector::zeros(z.len()));
    for (k, &(low, high)) in edges.iter().enumerate() {
        let sd = m[(k, k)].sqrt();
        for (near, side) in [((z[k] - low) / sd, 1.0), ((high - z[k]) / sd, -1.0)] {
            if near < 1.0 {
                dh *= near;
                dh[k] += h * side / sd;
                h *= near;
            }
        }
    }
    (h, dh)
}

/// The edges of the group's support, seen from a draw inside them.
fn support(
    d: &EtaDensity, draws: &[(&[f64], f64)], omega: &DMatrix<f64>, theta: &[f64],
) -> Option<Vec<Edge>> {
    let (own, inv) = (std::slice::from_ref(d), omega.clone().try_inverse()?);
    let inside = |z: &&(&[f64], f64)| correction(own, z.0, &inv, theta).is_finite();
    let edges = edges(own, draws.iter().find(inside)?.0, &inv, theta);
    Some(d.etas().iter().map(|&a| edges[a]).collect())
}

/// The group's shapes at `ψ`.
fn shapes_at<T: PkNum>(d: &EtaDensity, l: &GroupLayout, psi: &[T], theta: &[f64]) -> Vec<T> {
    let c = |v: f64| T::from_f64(v);
    let mut free = 0;
    l.shapes
        .iter()
        .zip(d.shape_thetas())
        .map(|(sp, &k)| match sp {
            Some((_, lo, hi)) => {
                let v = from_unit(psi[l.n_chol + free], *lo, *hi);
                free += 1;
                v
            }
            None => c(theta[k]),
        })
        .collect()
}

/// `ln p(z_g; ψ)` (the full group log-density, normalising constants included) over `T`.
fn group_log_density<T: PkNum>(
    d: &EtaDensity, l: &GroupLayout, psi: &[T], z: &[f64], omega: &DMatrix<f64>, theta: &[f64],
) -> T {
    let n = d.etas().len();
    let c = |v: f64| T::from_f64(v);
    // L of the block: from ψ when free, from Ω when FIXed.
    let lch: Vec<Vec<T>> = if l.omega_free {
        chol_from(l, n, &psi[..l.n_chol])
    } else {
        let block = DMatrix::from_fn(n, n, |i, j| omega[(d.etas()[i], d.etas()[j])]);
        let lf = block.clone().cholesky().map(|ch| ch.l()).unwrap_or(block);
        (0..n).map(|i| (0..n).map(|j| c(lf[(i, j)])).collect()).collect()
    };
    // L⁻¹ by forward substitution, then Ω⁻¹ = L⁻ᵀL⁻¹ and ln|Ω| = 2 Σ ln L_ii.
    let mut li = vec![vec![c(0.0); n]; n];
    for i in 0..n {
        li[i][i] = c(1.0) / lch[i][i];
        for j in 0..i {
            let mut s = c(0.0);
            for k in j..i {
                s = s + lch[i][k] * li[k][j];
            }
            li[i][j] = -s / lch[i][i];
        }
    }
    let mut oi = vec![vec![c(0.0); n]; n];
    for a in 0..n {
        for b in 0..n {
            let mut s = c(0.0);
            for row in &li {
                s = s + row[a] * row[b];
            }
            oi[a][b] = s;
        }
    }
    let mut log_det = c(0.0);
    for (i, row) in lch.iter().enumerate() {
        log_det = log_det + c(2.0) * row[i].ln();
    }
    let zt: Vec<T> = z.iter().map(|&v| c(v)).collect();
    let mut q = c(0.0);
    for a in 0..n {
        for b in 0..n {
            q = q + oi[a][b] * zt[a] * zt[b];
        }
    }
    // The group on its own: η positions 0..n, its shape θs at 0..m.
    let local = d.local_mstep_group();
    let shape_vals = shapes_at(d, l, psi, theta);
    let corr = correction_g(&[local], &zt, |a, b| oi[a][b], |k| shape_vals[k]);
    let ln_2pi = std::f64::consts::TAU.pln();
    c(-0.5) * (q + log_det + c(n as f64 * ln_2pi) + corr)
}

/// Of the `i`-th draw's coordinate, whose support ends at the edge: `h`, which is zero there, and
/// `(1 − h)·∂z U_data + h′`. `None` without a gradient.
pub(crate) type Pull<'a> = &'a dyn Fn(usize, usize, Edge) -> Option<(f64, f64)>;

/// `(s, J)` as [`score_and_info`] has them, for one effect whose support ends at `edge`. The edge
/// moves with ψ, so `E[∂ψ ln p(z; ψ)]` is not the score of the marginal. That is `−E[w·∂z U_data]`
/// with `w = −∂ψF/p`, how a draw moves with its quantile held, and by parts, for every `h` that is
/// zero at the edge, `E[h·∂ψ ln p − w·((1 − h)·∂z U_data + h′)]`.
fn bounded_score_and_info(
    (d, l, psi): (&EtaDensity, &GroupLayout, &DVector<f64>), draws: &[(usize, &[f64])],
    pull: impl Fn(usize) -> Option<(f64, f64)>, omega: &DMatrix<f64>, theta: &[f64],
) -> Option<(DVector<f64>, DMatrix<f64>)> {
    let (m, a) = (l.dim(), d.etas()[0]);
    let (mut s, mut info) = (DVector::zeros(m), DMatrix::zeros(m, m));
    for &(i, eta) in draws {
        let (h, pull) = pull(i)?;
        let mut own = score_and_info(d, l, psi, &[(eta, 1.0)], omega, theta)?.0 * h;
        for k in (0..m).filter(|_| h < 1.0) {
            let dual = |i: usize| DualT { v: psi[i], g: [f64::from(u8::from(i == k))] };
            let psi_k: Vec<DualT<1, f64>> = (0..m).map(dual).collect();
            let fixed = DualT { v: omega[(a, a)], g: [0.0] };
            let w = if l.omega_free { (psi_k[0] + psi_k[0]).exp() } else { fixed };
            let below = d.latent_cdf(eta[a], w, &shapes_at(d, l, &psi_k, theta))?.g[0];
            let ln_p = group_log_density(d, l, psi.as_slice(), &[eta[a]], omega, theta);
            own[k] += below * (-ln_p).pexp() * pull;
        }
        info += &own * own.transpose();
        s += own;
    }
    Some((s, info))
}

/// The group's latent draw out of a full η vector.
fn group_z(d: &EtaDensity, eta: &[f64]) -> Vec<f64> {
    d.etas().iter().map(|&a| eta[a]).collect()
}

/// `(s, J)`: the weighted score `Σ w ∇ψ ln p` and the weighted outer-product information
/// `Σ w ∇ψ ln p ∇ψ ln pᵀ`, from one forward dual per `ψ` coordinate per draw. `None` when a
/// term is not finite.
fn score_and_info(
    d: &EtaDensity, l: &GroupLayout, psi: &DVector<f64>, draws: &[(&[f64], f64)],
    omega: &DMatrix<f64>, theta: &[f64],
) -> Option<(DVector<f64>, DMatrix<f64>)> {
    let m = l.dim();
    let mut s = DVector::zeros(m);
    let mut j = DMatrix::zeros(m, m);
    let mut gi = DVector::zeros(m);
    for &(eta, w) in draws {
        let z = group_z(d, eta);
        for k in 0..m {
            let p: Vec<DualT<1, f64>> =
                (0..m).map(|i| DualT { v: psi[i], g: [if i == k { 1.0 } else { 0.0 }] }).collect();
            gi[k] = group_log_density(d, l, &p, &z, omega, theta).g[0];
        }
        if !gi.iter().all(|v| v.is_finite()) {
            return None;
        }
        s += &gi * w;
        j += &gi * gi.transpose() * w;
    }
    Some((s, j))
}

/// `Σ w ln p(z; ψ)` at `f64`.
fn objective(
    d: &EtaDensity, l: &GroupLayout, psi: &DVector<f64>, draws: &[(&[f64], f64)],
    omega: &DMatrix<f64>, theta: &[f64],
) -> f64 {
    draws
        .iter()
        .map(|&(eta, w)| {
            w * group_log_density(d, l, psi.as_slice(), &group_z(d, eta), omega, theta)
        })
        .sum()
}

/// `psi + step`, halved until the objective on these draws does not fall (at most 30
/// halvings; `psi` itself if none qualifies).
fn backtrack(
    d: &EtaDensity, l: &GroupLayout, psi: &DVector<f64>, step: &DVector<f64>,
    draws: &[(&[f64], f64)], omega: &DMatrix<f64>, theta: &[f64],
) -> DVector<f64> {
    let f0 = objective(d, l, psi, draws, omega, theta);
    let mut t = 1.0;
    for _ in 0..30 {
        let cand = psi + step * t;
        let f = objective(d, l, &cand, draws, omega, theta);
        if f.is_finite() && f >= f0 {
            return cand;
        }
        t *= 0.5;
    }
    psi.clone()
}

#[cfg(test)]
#[path = "eta_density_mstep_tests.rs"]
mod tests;
