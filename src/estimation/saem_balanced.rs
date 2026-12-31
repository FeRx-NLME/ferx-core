//! The corrected statistics where the likelihood jumps in a random effect.
//!
//! `E[∂ⱼU] = 0` fails across a jump by the step's height times the density there. Along such a
//! coordinate the draw is averaged instead: `q`, the density of the posterior's line tabulated at a
//! renewal, gives an orbit of four points through the draw, `u, 1−u, u+½, ½−u` in `q`'s quantiles
//! `u`. These maps form a group that preserves `q`, so the average of `t` over the points, each
//! weighted by `p/q`, has the posterior mean of `t` for any `p` that lives where `q` does (Liu &
//! Sabatti 2000; Tjelmeland 2004). Nothing has to be located.
//!
//! With `C[t]` that average less `t` at the draw, `g*ⱼ = −C[s]/v` takes the place of `∂ⱼU` and
//! `1/v` that of `Hⱼⱼ`, `v` the variance of the line: without a jump both are the gradient and the
//! curvature. σ takes the average of its score alone, `E[S | orbit]`.
//!
//! The cost per jumping coordinate is three solves a draw and 48 a renewal.

use crate::estimation::saem_hmc::{possible, Posterior, Target};
use crate::estimation::saem_levels as levels;
use crate::estimation::saem_newton::Correction;
use crate::estimation::saem_table::Table;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};

/// `U` of the subject at `z`, infinite where it has no value, and the scores of the `free` σ there,
/// `∂/∂σ²` of its data term.
fn value(target: &Target, z: &[f64], free: &[usize]) -> (f64, Vec<f64>) {
    let (u, solve) = target.nll_kept(z);
    let u = if possible(u) { u } else { f64::INFINITY };
    if free.is_empty() || !u.is_finite() {
        return (u, Vec::new());
    }
    let Target { model, subject, theta, sigma, schedule, .. } = *target;
    let z = levels::stacked(model, subject, z);
    let preds = solve.map(|s| s.preds()).unwrap_or_else(|| {
        let (eta, kappas) = z.split_at(model.n_eta);
        let kappas: Vec<Vec<f64>> =
            kappas.chunks(model.n_kappa.max(1)).map(<[f64]>::to_vec).collect();
        let kappas = (model.n_kappa > 0).then_some(kappas.as_slice());
        crate::estimation::saem::draw_predictions(model, subject, theta, eta, kappas, schedule)
    });
    let s = crate::estimation::fixed_eta_gradient::sigma_score_info(
        model, subject, theta, &z, &preds, sigma, free,
    );
    (u, s.grad.iter().zip(free).map(|(g, &k)| g / (2.0 * sigma[k] * sigma[k])).collect())
}

/// A posterior's balanced coordinates, from the lines through its mode at a renewal.
#[derive(Clone)]
pub(super) struct Balanced {
    h: DMatrix<f64>,
    /// `H*⁻¹`: `H` with `Hⱼⱼ` replaced by `1/v` on each jumping `j`.
    m: DMatrix<f64>,
    /// The mode, on a jumping coordinate the mean of its line.
    centre: DVector<f64>,
    /// Per jumping coordinate: it, `v` and its table.
    axes: Vec<(usize, f64, Table)>,
}

/// One draw's balanced score.
pub(super) struct Score {
    /// `g*`.
    g: DVector<f64>,
    /// `W`'s diagonal on the jumping coordinates, in place of `zⱼg*ⱼ`.
    w: Vec<(usize, f64)>,
    /// Per free σ, the average of its score over the orbit less the draw's own.
    sigma: Vec<f64>,
}

impl Balanced {
    /// `jumps` flags the jumping coordinates of the draw.
    pub(super) fn new(at: &Posterior, jumps: &[bool], target: &Target) -> Option<Self> {
        let n = at.mode.len();
        let h = at.h.clone();
        let mut star = h.clone();
        let mut centre = DVector::from_column_slice(&at.mode);
        let mut axes = Vec::new();
        for j in (0..n).filter(|&j| jumps[j]) {
            let mut unit = vec![0.0; n];
            unit[j] = 1.0;
            // The prior's precision of `j`: only the nodes' spread hangs on it.
            let precision = target.prior(&unit).1[j];
            let prior = if precision > 0.0 { precision.sqrt().recip() } else { 1.0 };
            let table = Table::new(at.mode[j], prior, h[(j, j)], |x| {
                let mut z = at.mode.clone();
                z[j] = x;
                value(target, &z, &[]).0
            })?;
            let (mean, variance) = table.tilted(0.0).moments();
            let v = variance.min(1.0 / h[(j, j)]);
            if !(v > 0.0 && mean.is_finite()) {
                return None;
            }
            star[(j, j)] = 1.0 / v;
            centre[j] = mean;
            axes.push((j, v, table));
        }
        Some(Self { m: star.cholesky()?.inverse(), h, centre, axes })
    }

    /// At the draw `z` with `g = ∇U`. `None` where the draw itself has no value.
    pub(super) fn score(
        &self, at: &Posterior, z: &[f64], g: &[f64], target: &Target, free: &[usize],
    ) -> Option<Score> {
        let (here, own) = value(target, z, free);
        if !here.is_finite() {
            return None;
        }
        let mut star = DVector::from_column_slice(g);
        let mut diagonal = Vec::with_capacity(self.axes.len());
        let mut sigma = vec![0.0; free.len()];
        for (j, v, table) in &self.axes {
            let (j, v) = (*j, *v);
            // The line's density with the others at the draw.
            let tilt = (0..z.len())
                .filter(|&l| l != j)
                .map(|l| self.h[(j, l)] * (z[l] - at.mode[l]))
                .sum();
            let q = table.tilted(tilt);
            let s = z[j];
            // C[s], C[s²] and per σ C[S]. A draw outside the nodes has none, whichever of its
            // orbit it is: the points stay inside them.
            let (mut mass, mut c) = (1.0, [0.0; 2]);
            let mut score = vec![0.0; free.len()];
            if q.holds(s) {
                let (u, q_s) = (q.cdf(s), q.at(s));
                for point in [1.0 - u, u + 0.5, 1.5 - u] {
                    let x = q.quantile(point - point.floor());
                    let mut p = z.to_vec();
                    p[j] = x;
                    let (there, theirs) = value(target, &p, free);
                    // No value, no weight: the chain cannot be there either.
                    let weight = (here - there).pexp() * q_s / q.at(x);
                    if !(weight > 0.0 && weight.is_finite()) {
                        continue;
                    }
                    mass += weight;
                    c[0] += weight * (x - s);
                    c[1] += weight * (x * x - s * s);
                    for ((sum, a), b) in score.iter_mut().zip(theirs).zip(&own) {
                        *sum += weight * (a - b);
                    }
                }
            }
            let c = c.map(|v| v / mass);
            star[j] = -c[0] / v;
            diagonal.push((j, 1.0 - c[1] / v - (s + c[0]) * star[j]));
            let share = self.axes.len() as f64 * mass;
            sigma.iter_mut().zip(score).for_each(|(a, b)| *a += b / share);
        }
        let finite = star.iter().chain(diagonal.iter().map(|(_, w)| w)).chain(&sigma);
        finite.clone().all(|v| v.is_finite()).then_some(Score { g: star, w: diagonal, sigma })
    }

    /// `gᵀH*⁻¹g/d` of `g*`.
    pub(super) fn steep(&self, score: &Score) -> f64 {
        score.g.dot(&(&self.m * &score.g)) / score.g.len() as f64
    }

    /// The corrections of the draw `z` with the strength `c`; σ's needs none.
    pub(super) fn correct(&self, z: Vec<f64>, score: Score, c: f64) -> Correction {
        let step = &self.m * &score.g * c;
        let z = DVector::from_vec(z);
        let mut w = &z * score.g.transpose();
        score.w.iter().for_each(|&(j, v)| w[(j, j)] = v);
        let virial = DVector::from_fn(z.len(), |j, _| c * (1.0 - w[(j, j)]));
        // `c·W·H*⁻¹`, in place of `c·z·nᵀ`.
        let zn = &w * &self.m * c;
        let cross = (&zn + &self.centre * step.transpose()) * 0.5;
        let outer = &self.m * c - &cross - cross.transpose();
        Correction { mean: -step, outer, sigma: score.sigma, virial, to_c: 1.0 }
    }
}
