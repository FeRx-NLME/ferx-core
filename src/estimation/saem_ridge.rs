//! A move along the ridge of a posterior with a long flat tail.
//!
//! Where two parameters can change together at hardly any cost, as volume and absorption with
//! flip-flop kinetics, a posterior has a tail of many of its mode's standard deviations. The kernel
//! diffuses along it, some 100 transitions in and as many out, and the averages take the visit in.
//!
//! The ridge `γ(s)` starts at the mode along the softest direction `v` of the curvature, with
//! `v'γ(s) = s`, and the other coordinates follow at their own mode. With `s = v'(z − ẑ)` a move
//! draws `s'` from a density `q`, `exp(−U)` tabulated along the ridge, and goes to
//!
//! `z' = z + γ(s') − γ(s)`, accepted with `min(1, exp(U(z) − U(z')) q(s)/q(s'))`.
//!
//! In `(s, z − γ(s))` it changes `s` alone and has the Jacobian one: an independence step that
//! leaves the posterior as it is for every curve and every `q` that do not depend on the draw. A bad
//! one costs acceptance. This is Metropolis within Gibbs with a tabulated proposal (Ritter & Tanner
//! 1992), in a cycle with the kernel (Tierney 1994), and a case of Kitagawa & Kuang, arXiv
//! 2511.12847, section 2: a kernel on the level sets of any map, here `z − γ(s)`, that is reversible
//! for the conditional law.
//!
//! **Who gets it.** A transition of the kernel moves about one unit along the ridge, in the metric of
//! the curvature `H`. By the diffusion limit the squares `f = s²` then have the correlation time
//! `τ = 2∫(F²/q)(dl/ds)² ds / ∫f²q ds`, `f` centred, `F` the integral of `fq` and `l` that length:
//! one on a normal posterior. A subject has the move where `τ` is above the iterations between two
//! renewals in the exploration: a chain should forget within the time the parameters may move. That is
//! a choice of budget; by cost per effective draw the bound would be 2 to 2.5. How the ridge is
//! followed and this test are our own.

use crate::estimation::saem_hmc::{possible, Chain, Posterior, Target};
use crate::estimation::saem_newton::jumping_axes;
use crate::estimation::saem_table::{Table, DEPTH};
use ferx_model::math::PortableMath;
use nalgebra::DVector;
use rand::{Rng, RngExt};

/// The distance of two nodes in standard deviations of the softest direction.
const SPACING: f64 = 1.5;
/// At most as many nodes on each side.
const NODES: usize = 40;

/// The ridge of one posterior.
pub(crate) struct Ridge {
    v: DVector<f64>,
    /// Per node `s`, its place from the mode, and `U` there without the prior's part.
    s: Vec<f64>,
    x: Vec<DVector<f64>>,
    data: Vec<f64>,
}

impl Ridge {
    /// `None` where the kernel forgets within `period` transitions, where there is no mode to start
    /// from or no gradient, and where the likelihood jumps.
    pub(crate) fn of(at: &Posterior, target: &Target, period: f64) -> Option<Self> {
        if !at.laplace || !jumping_axes(target.model, target.subject).is_empty() {
            return None;
        }
        let m = &at.l * at.l.transpose();
        let eigen = m.clone().symmetric_eigen();
        let (soft, sd) = (eigen.eigenvalues.imax(), eigen.eigenvalues.max().sqrt());
        let v = eigen.eigenvectors.column(soft).into_owned();
        let mode = DVector::from_column_slice(&at.mode);
        let bottom = target.nll_gradient(&at.mode, None)?.nll;
        let mut nodes = vec![(0.0, mode.clone(), bottom)];
        for side in [1.0, -1.0] {
            let (mut from, mut slope) = (mode.clone(), v.clone());
            for k in 1..=NODES {
                let ahead = &from + &slope * (side * SPACING * sd);
                let Some(e) = target.nll_gradient(ahead.as_slice(), None) else { break };
                if !possible(e.nll) {
                    break;
                }
                // To where the others' gradient is zero by the mode's curvature, `v` being one of its
                // axes.
                let g = DVector::from_vec(e.gradient);
                let back = &v * (sd * sd * v.dot(&g)) - &m * &g;
                let there = &ahead + &back;
                // The value there by the same curvature, within a factor `e` of the density while the
                // way down is short. Far out it can be a wall instead.
                let down = -0.5 * g.dot(&back);
                let u = if down < 1.0 { e.nll - down } else { target.nll(there.as_slice()) };
                let (node, u) = if u < e.nll { (there, u) } else { (ahead, e.nll) };
                slope = (&node - &from) / (side * SPACING * sd);
                nodes.push((side * k as f64 * SPACING * sd, node.clone(), u));
                from = node;
                // A second peak may lie behind a wall: on to where the table has its floor.
                if !(u < bottom + DEPTH) {
                    break;
                }
            }
        }
        nodes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let ridge = Self {
            v,
            s: nodes.iter().map(|n| n.0).collect(),
            data: nodes.iter().map(|n| n.2 - target.prior(n.1.as_slice()).0).collect(),
            x: nodes.iter().map(|n| &n.1 - &mode).collect(),
        };
        (ridge.time(at, target)? > period).then_some(ridge)
    }

    /// `q`'s table under the present prior.
    fn table(&self, at: &Posterior, target: &Target) -> Option<Table> {
        let mode = DVector::from_column_slice(&at.mode);
        let u = |(x, data): (&DVector<f64>, &f64)| data + target.prior((x + &mode).as_slice()).0;
        Table::through(self.s.clone(), self.x.iter().zip(&self.data).map(u).collect())
    }

    /// The correlation time `τ` of the squares.
    fn time(&self, at: &Posterior, target: &Target) -> Option<f64> {
        const CELLS: usize = 16;
        let table = self.table(at, target)?;
        let density = table.tilted(0.0);
        let mut points = Vec::new();
        for (s, x) in self.s.windows(2).zip(self.x.windows(2)) {
            let (h, step) = (s[1] - s[0], &x[1] - &x[0]);
            let stretch = step.dot(&(&at.h * &step)) / (h * h);
            points.extend((0..CELLS).map(|i| {
                let s = s[0] + h * (i as f64 + 0.5) / CELLS as f64;
                (s * s, density.at(s) * h / CELLS as f64, density.at(s), stretch)
            }));
        }
        let mass: f64 = points.iter().map(|p| p.1).sum();
        let mean = points.iter().map(|p| p.0 * p.1).sum::<f64>() / mass;
        let (mut below, mut slow, mut variance) = (0.0, 0.0, 0.0);
        for (f, w, q, stretch) in points {
            // At the middle of the cell.
            let here = below + 0.5 * (f - mean) * w;
            below += (f - mean) * w;
            slow += here * here / q * stretch * (w / q);
            variance += (f - mean).powi(2) * w;
        }
        Some(2.0 * slow / variance).filter(|t| t.is_finite())
    }

    /// The place `s` on the ridge, linear between the nodes.
    fn place(&self, s: f64) -> DVector<f64> {
        let a = self.s.partition_point(|&x| x <= s).clamp(1, self.s.len() - 1) - 1;
        let part = (s - self.s[a]) / (self.s[a + 1] - self.s[a]);
        &self.x[a] * (1.0 - part) + &self.x[a + 1] * part
    }

    /// How far `z` is from the ridge, at its own `s`.
    #[cfg(test)]
    pub(crate) fn beside(&self, z: &[f64], at: &Posterior) -> DVector<f64> {
        let x = DVector::from_column_slice(z) - DVector::from_column_slice(&at.mode);
        let s = self.v.dot(&x);
        x - self.place(s)
    }

    /// One move of the chain, which has its value at the present parameters. Whether it moved.
    pub(crate) fn transition(
        &self, chain: &mut Chain, at: &Posterior, target: &Target, rng: &mut impl Rng,
    ) -> bool {
        let z = DVector::from_column_slice(&chain.z);
        let s = self.v.dot(&(&z - DVector::from_column_slice(&at.mode)));
        let Some(table) = self.table(at, target) else { return false };
        let q = table.tilted(0.0);
        if !q.holds(s) {
            return false;
        }
        let to = q.quantile(rng.random());
        let end = z + self.place(to) - self.place(s);
        let (nll, solve) = target.nll_kept(end.as_slice());
        let accept = (chain.nll - nll).pexp() * q.at(s) / q.at(to);
        if !possible(nll) || !(rng.random::<f64>() < accept) {
            return false;
        }
        let Some(e) = target.nll_gradient(end.as_slice(), solve) else { return false };
        *chain = Chain { z: end.as_slice().to_vec(), nll: e.nll, at: Some((e.gradient, e.solve)) };
        true
    }
}
