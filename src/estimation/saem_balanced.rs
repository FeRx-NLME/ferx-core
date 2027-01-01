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
//! The cost per jumping coordinate is three solves a draw and 48 a table.
//!
//! **The move.** A trajectory does not see the step: it is accepted across it as often as the step's
//! height allows, and a chain can stay on one side for hundreds of iterations. The same orbit moves
//! it. With `p` the posterior and `w = p/q`, the chain at `z` goes to the point `gz` of its orbit,
//! `z` itself among them, with the probability `w(gz) / Σₕ w(hz)`. That leaves `p` as it is, for
//! every `q`:
//!
//! 1. In `u` each map is a shift or a reflection of the circle. The four are closed under
//!    composition and each is its own inverse: from every one of its points the orbit is the same
//!    four, and so is the sum.
//! 2. `u` is uniform under `q`, and shifts and reflections keep `du = q ds`. The other coordinates
//!    do not move, and the table and its tilt hang on nothing else.
//! 3. So with respect to `du` the density of `p` is `w`, and the flow from `z` to `gz`,
//!    `w(z)·w(gz)/Σ`, is the flow back: detailed balance.
//!
//! This is the generalised Gibbs step of Liu & Sabatti (2000) for a finite group. To weigh a whole
//! orbit like this, and keep all its points, is also in Neklyudov & Welling (arXiv 2010.08047,
//! equation 16), for the iterates of one map. Our own is the group: four maps of the quantiles of a
//! tabulated `q`, each its own inverse.
//! What it needs, and where that is seen to: a table is made before the draws it serves, at the
//! mode, and may be old; `q` is continuous and positive between the first node and the last (its
//! floor), and a draw outside them stays; all weights are of the full posterior at the parameters the
//! draw was made with; the choice has a random number of its own. Of several jumping coordinates one
//! moves per iteration, in a fixed rotation. The statistics are taken before the move: they are the
//! orbit's average, given the draw it starts from. A subject without a mode has its table made at the
//! chain's state, in the exploration only, whose iterations are then not exact.

use crate::estimation::inner_optimizer::Solve;
use crate::estimation::saem_hmc::{possible, Posterior, Target};
use crate::estimation::saem_levels as levels;
use crate::estimation::saem_newton::Correction;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};

/// The nodes of a table: half spread under the prior, half about the mode.
const NODES: usize = 24;

/// `U` of the subject at `z`, infinite where it has no value, and the scores of the `free` σ there,
/// `∂/∂σ²` of its data term.
pub(super) fn value(target: &Target, z: &[f64], free: &[usize]) -> (f64, Vec<f64>) {
    let (u, solve) = target.nll_kept(z);
    kept_value(target, z, free, (u, solve.as_ref()))
}

/// [`value`] where `U` and its solve are at hand.
pub(super) fn kept_value(
    target: &Target, z: &[f64], free: &[usize], (u, solve): (f64, Option<&Solve>),
) -> (f64, Vec<f64>) {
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

/// `U` along one coordinate at fixed others.
#[derive(Clone)]
pub(super) struct Table {
    x: Vec<f64>,
    u: Vec<f64>,
}

impl Table {
    /// `prior` is the standard deviation of the coordinate under the prior given the others, `h`
    /// the curvature at the mode.
    pub(super) fn new(
        mode: f64, prior: f64, h: f64, mut u: impl FnMut(f64) -> f64,
    ) -> Option<Self> {
        let n = NODES as f64;
        let mut x: Vec<f64> = (0..NODES)
            .flat_map(|i| {
                let e = 2.0 * i as f64 / (n - 1.0) - 1.0;
                let cell = 2.0 * (i as f64 + 0.5) / n - 1.0;
                [mode + 5.0 * prior * e * e.abs(), mode + 4.0 / h.sqrt() * cell]
            })
            .collect();
        x.sort_by(f64::total_cmp);
        x.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        let u: Vec<f64> = x.iter().map(|&x| u(x)).collect();
        u.iter().any(|v| v.is_finite()).then_some(Self { x, u })
    }

    /// `q` with the slope `t` the other coordinates give: linear between the nodes.
    pub(super) fn tilted(&self, t: f64) -> Density<'_> {
        let finite = |(x, u): (&f64, &f64)| {
            if u.is_finite() {
                u + t * x
            } else {
                f64::INFINITY
            }
        };
        let l: Vec<f64> = self.x.iter().zip(&self.u).map(finite).collect();
        let low = l.iter().copied().fold(f64::INFINITY, f64::min);
        // The floor `e⁻²⁵` keeps every cell inside the table within reach of the orbit.
        let d: Vec<f64> = l.iter().map(|l| (-(l - low).min(25.0)).pexp()).collect();
        let mut cd = vec![0.0; d.len()];
        for i in 1..d.len() {
            cd[i] = cd[i - 1] + (self.x[i] - self.x[i - 1]) * (d[i] + d[i - 1]) / 2.0;
        }
        Density { x: &self.x, d, cd }
    }
}

pub(super) struct Density<'a> {
    x: &'a [f64],
    d: Vec<f64>,
    cd: Vec<f64>,
}

impl Density<'_> {
    fn total(&self) -> f64 {
        self.cd[self.cd.len() - 1]
    }

    fn holds(&self, s: f64) -> bool {
        s > self.x[0] && s < self.x[self.x.len() - 1]
    }

    fn cell(&self, s: f64) -> usize {
        self.x.partition_point(|&x| x <= s).saturating_sub(1).min(self.x.len() - 2)
    }

    pub(super) fn at(&self, s: f64) -> f64 {
        let a = self.cell(s);
        self.d[a] + (s - self.x[a]) / (self.x[a + 1] - self.x[a]) * (self.d[a + 1] - self.d[a])
    }

    pub(super) fn cdf(&self, s: f64) -> f64 {
        let a = self.cell(s);
        (self.cd[a] + (s - self.x[a]) * (self.d[a] + self.at(s)) / 2.0) / self.total()
    }

    pub(super) fn quantile(&self, u: f64) -> f64 {
        let u = u * self.total();
        let a = self.cd.partition_point(|&c| c <= u).saturating_sub(1).min(self.x.len() - 2);
        let (r, h) = (u - self.cd[a], self.x[a + 1] - self.x[a]);
        let slope = (self.d[a + 1] - self.d[a]) / h;
        let y = 2.0 * r / (self.d[a] + (self.d[a] * self.d[a] + 2.0 * slope * r).max(0.0).sqrt());
        self.x[a] + y.clamp(0.0, h)
    }

    /// Mean and variance, exact for a `q` linear in each cell (Simpson).
    pub(super) fn moments(&self) -> (f64, f64) {
        let (mut m1, mut m2) = (0.0, 0.0);
        for a in 0..self.x.len() - 1 {
            let h = self.x[a + 1] - self.x[a];
            for (f, w) in [(0.0, 1.0), (0.5, 4.0), (1.0, 1.0)] {
                let x = self.x[a] + f * h;
                let q = w * h / 6.0 * (self.d[a] + f * (self.d[a + 1] - self.d[a]));
                m1 += q * x;
                m2 += q * x * x;
            }
        }
        let m = m1 / self.total();
        (m, m2 / self.total() - m * m)
    }
}

/// The table of the jumping coordinate `j`, made on the line through `mode`, and the curvature's
/// row there: any `q` that does not hang on the draw is exact, so it serves on at later modes.
pub(super) struct Line {
    j: usize,
    table: Table,
    mode: Vec<f64>,
    h: Vec<f64>,
}

impl Line {
    /// One per coordinate that `jumps`. `None` where a line has no value.
    pub(super) fn all(at: &Posterior, jumps: &[bool], target: &Target) -> Option<Vec<Self>> {
        let n = at.mode.len();
        let line = |j: usize| {
            let mut unit = vec![0.0; n];
            unit[j] = 1.0;
            // The prior's precision of `j`: only the nodes' spread hangs on it.
            let precision = target.prior(&unit).1[j];
            let prior = if precision > 0.0 { precision.sqrt().recip() } else { 1.0 };
            let table = Table::new(at.mode[j], prior, at.h[(j, j)], |x| {
                let mut z = at.mode.clone();
                z[j] = x;
                value(target, &z, &[]).0
            })?;
            let h = at.h.row(j).iter().copied().collect();
            Some(Self { j, table, mode: at.mode.clone(), h })
        };
        (0..n).filter(|&j| jumps[j]).map(line).collect()
    }

    /// `q` on the line through `z`.
    pub(super) fn density(&self, z: &[f64]) -> Density<'_> {
        let others = (0..z.len()).filter(|&l| l != self.j);
        self.table.tilted(others.map(|l| self.h[l] * (z[l] - self.mode[l])).sum())
    }
}

/// A posterior's balanced coordinates at a renewal.
pub(super) struct Balanced {
    /// `H*`: `H` with `Hⱼⱼ` replaced by `1/v` on each jumping `j`; and its inverse.
    star: DMatrix<f64>,
    m: DMatrix<f64>,
    /// The mode, on a jumping coordinate the mean of its line.
    centre: DVector<f64>,
    /// Per jumping coordinate its `v`.
    variances: Vec<f64>,
}

/// One draw's balanced score.
pub(super) struct Score {
    /// `g*`.
    g: DVector<f64>,
    /// `W`'s diagonal on the jumping coordinates, in place of `zⱼg*ⱼ`.
    w: Vec<(usize, f64)>,
    /// Per free σ, the average of its score over the orbit less the draw's own.
    sigma: Vec<f64>,
    /// Per jumping coordinate the orbit, the draw first: how far each point is from the draw, and
    /// its weight.
    pub(super) orbit: Vec<(usize, Vec<(f64, f64)>)>,
}

impl Score {
    /// The point of its orbit the chain goes to, `u` uniform, along the coordinate whose `turn` it
    /// is: that coordinate and by how much it changes.
    pub(super) fn choose(&self, turn: usize, u: f64) -> (usize, f64) {
        let (j, points) = &self.orbit[turn % self.orbit.len()];
        let mut left = u * points.iter().map(|p| p.1).sum::<f64>();
        let chosen = points.iter().find(|p| {
            left -= p.1;
            left < 0.0
        });
        // By rounding `u` can be past the last one.
        (*j, chosen.map_or(0.0, |p| p.0))
    }

    /// `gᵀMg/d` of `g*`.
    pub(super) fn steep(&self, m: &DMatrix<f64>) -> f64 {
        self.g.dot(&(m * &self.g)) / self.g.len() as f64
    }
}

impl Balanced {
    /// At a posterior, with the tables of its jumping coordinates.
    pub(super) fn new(at: &Posterior, lines: &[Line]) -> Option<Self> {
        let mut star = at.h.clone();
        let mut centre = DVector::from_column_slice(&at.mode);
        let mut variances = Vec::new();
        for line in lines {
            let j = line.j;
            let (mean, variance) = line.density(&at.mode).moments();
            let v = variance.min(1.0 / at.h[(j, j)]);
            if !(v > 0.0 && mean.is_finite()) {
                return None;
            }
            star[(j, j)] = 1.0 / v;
            centre[j] = mean;
            variances.push(v);
        }
        Some(Self { m: star.clone().cholesky()?.inverse(), star, centre, variances })
    }

    /// At the draw `z` with `g = ∇U` and its own [`value`]. `None` where it has none.
    pub(super) fn score(
        &self, lines: &[Line], z: &[f64], g: &[f64], (here, own): (f64, Vec<f64>), target: &Target,
        free: &[usize],
    ) -> Option<Score> {
        if !here.is_finite() {
            return None;
        }
        let mut star = DVector::from_column_slice(g);
        let mut diagonal = Vec::with_capacity(lines.len());
        let mut sigma = vec![0.0; free.len()];
        let mut orbit = Vec::with_capacity(lines.len());
        for (line, &v) in lines.iter().zip(&self.variances) {
            let j = line.j;
            // The line's density with the others at the draw.
            let q = line.density(z);
            let s = z[j];
            // C[s], C[s²] and per σ C[S]. A draw outside the nodes has none, whichever of its
            // orbit it is: the points stay inside them.
            let mut points = vec![(s, 0.0, Vec::new())];
            if q.holds(s) {
                let (u, q_s) = (q.cdf(s), q.at(s));
                for point in [1.0 - u, u + 0.5, 1.5 - u] {
                    let x = q.quantile(point - point.floor());
                    let mut p = z.to_vec();
                    p[j] = x;
                    let (there, theirs) = value(target, &p, free);
                    // No value, no weight: the chain cannot be there either.
                    if there.is_finite() {
                        points.push((x, here - there + (q_s / q.at(x)).pln(), theirs));
                    }
                }
            }
            // Relative to the largest, which can be far above the draw's.
            let top = points.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
            let (mut mass, mut c) = (0.0, [0.0; 2]);
            let mut score = vec![0.0; free.len()];
            let mut weighed = Vec::with_capacity(points.len());
            for (x, weight, theirs) in points {
                let weight = (weight - top).pexp();
                mass += weight;
                c[0] += weight * (x - s);
                c[1] += weight * (x * x - s * s);
                for ((sum, a), b) in score.iter_mut().zip(theirs).zip(&own) {
                    *sum += weight * (a - b);
                }
                weighed.push((x - s, weight));
            }
            orbit.push((j, weighed));
            let c = c.map(|v| v / mass);
            star[j] = -c[0] / v;
            diagonal.push((j, 1.0 - c[1] / v - (s + c[0]) * star[j]));
            let share = lines.len() as f64 * mass;
            sigma.iter_mut().zip(score).for_each(|(a, b)| *a += b / share);
        }
        let finite = star.iter().chain(diagonal.iter().map(|(_, w)| w)).chain(&sigma);
        finite.clone().all(|v| v.is_finite()).then_some(Score {
            g: star,
            w: diagonal,
            sigma,
            orbit,
        })
    }

    /// The centre and `H*⁻¹`, following the `prior`'s present precision.
    pub(super) fn metric(
        &self, at: &Posterior, prior: Option<DMatrix<f64>>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        match prior.and_then(|now| (&self.star + (now - &at.prior)).cholesky()) {
            Some(h) => {
                let m = h.inverse();
                (&m * (&self.star * &self.centre), m)
            }
            None => (self.centre.clone(), self.m.clone()),
        }
    }

    /// The corrections of the draw `z` about the centre and with the `M` of [`Self::metric`], with the
    /// strength `c` and for the second moments `of_squares`; σ's needs none.
    pub(super) fn correct(
        (centre, m): &(DVector<f64>, DMatrix<f64>), z: Vec<f64>, score: Score, c: f64,
        of_squares: f64,
    ) -> Correction {
        let step = m * &score.g;
        let z = DVector::from_vec(z);
        let mut w = &z * score.g.transpose();
        score.w.iter().for_each(|&(j, v)| w[(j, j)] = v);
        let virial = DVector::from_fn(z.len(), |j, _| c * (1.0 - w[(j, j)]));
        // `W·M`, in place of `z·(M g)ᵀ`.
        let cross = (&w * m + centre * step.transpose()) * 0.5;
        let outer = (m - &cross - cross.transpose()) * of_squares;
        Correction { mean: -step * c, outer, sigma: score.sigma, virial, to_c: c / of_squares }
    }
}
