//! SAEM's step for a θ that only the data term sees and whose closed form was withheld.
//!
//! Such a θ has no sufficient statistic. The maximiser `θ̂(z)` of one draw, or the SA average of
//! those maximisers, has the mean fixed point `E[θ̂ | y] = θ`, which is not the maximum: it is off by
//! `O(1/N)` over the *observed* share of the information, a few percent where the η carry most of
//! it. The score step (Gu and Kong 1998)
//!
//! ```text
//! θ_k = θ_{k-1} + γ_k J_{k-1}⁻¹ Σ_i s_i(z_k),     J_k = J_{k-1} + k^-α (Σ_i I_i(z_k) − J_{k-1})
//! ```
//!
//! The step is Fisher scoring in `(θ, log σ)` together, of which only θ is kept (σ has its own
//! M-step): `J` is the Schur complement of the σ block, and `s` takes σ's score out with it. With σ
//! held instead, the information about the scale of `f` is mostly what it says about the residual
//! *variance*, `2 (∂log f)²` against `(∂log f / σ)²` from the mean, and where the fit is poor and σ
//! large the step is shorter by `σ²`: a proportional-error fit with `f ≪ y` determines little but
//! `f·σ`, and stayed there for the whole exploration.
//!
//! has the fixed point `E[Σ s_i | y] = 0`, which by Fisher's identity is the likelihood's score
//! equation, for any positive definite `J` that does not depend on the draw it scales. `J_{k-1}`
//! is made of earlier draws, and the share of the last one, which is correlated with `z_k`, goes to
//! zero with `k^-α` (`α` the run's step exponent); unlike `1/k` those weights also forget a far
//! start.
//!
//! `J` decides only how long the step is. `I_i` is the expected information of subject `i`'s data
//! at its draw, so `J` estimates the complete-data information, which in expectation is at least the
//! observed one: the step is a damped Gauss-Newton step on the draw's likelihood and does not
//! overshoot. The outer products `s_i s_i′` have the same expectation over data sets, but on one
//! they rank at most `N`, and with few subjects or nearly equal scores the step they give is longer
//! by any factor. Where the likelihood has no `I_i` (M3, a correlated residual, TTE, counts) the
//! outer products are nevertheless what there is: a `J_A` short of rank makes its θ wait, and `J_B`
//! stays at least `N Ω⁻¹`, so the second step is at most of the order of the shift `mean η`. A `J_A`
//! of full rank built from expected information that is nevertheless deficient leaves its θ to the
//! numerical M-step.
//!
//! Under a mixture the class is part of the complete data, so everything is a class's own: its Ω,
//! its mu-references and its subjects. The number of them changes from draw to draw, so `J` is
//! averaged per member and read back times the present draw's members ([`Average`]): it and the
//! score are then sums over the same subjects, and an emptying class cannot leave a long step.
//!
//! That step moves θ with η held, and covers the *observed* share `f` of the complete information
//! in one go, which is small where the data fix `ψ = g(g⁻¹(θ) + η)` well. The same draw has a
//! second score, with `ψ` held (`μ = g⁻¹(θ)` moves and `η` against it), whose share is about
//! `1 − f`:
//!
//! ```text
//! s_B = Σ_i (Ω⁻¹η_i − ∂(−log p(y_i))/∂μ |ψ),     J_B = N Ω⁻¹ + Σ_i I_i |ψ
//! ```
//!
//! Both have the score of the likelihood as their mean given the data (Fisher's identity), so the
//! sum of the two steps is a positive definite matrix times that score, with no weight to choose.
//! For a linear Gaussian model `J_A⁻¹ + J_B⁻¹` is the inverse observed information and the sum
//! does not depend on the draw at all. With nothing else reading θ, `s_B` alone is the closed-form
//! shift `mean η`. Moving a parameter once in each coordinate is the interweaving of Yu and Meng
//! (2011) (ASIS; Kastner and Frühwirth-Schnatter 2014 give the steps), a sampler that redraws in
//! one after the other. Here both scores are of one draw and the steps are added, as an M-step of
//! stochastic approximation, which we have not found in the literature. Where η moves a jump, `ψ`
//! held does not hold the likelihood's reading of η continuous, and only the first step is taken.
//!
//! Each step is taken on the scale on which its own problem is linear, however θ is packed. With η
//! held, `ψ = g(g⁻¹(θ) + η)` is linear in θ itself for an additive and for a multiplicative
//! reference (`θ e^η`), so the first step moves the natural θ; in `log θ` a wanted change `Δθ`
//! would become `θ·e^{Δθ/θ}`, which near zero is any size. With `ψ` held the prior is quadratic in
//! `μ`, so the second moves `μ`.
//!
//! Both steps run on every iteration, as the closed-form shift they stand in for does. With them
//! only in the averaging phase, a θ that tells two mixture classes apart moved too slowly through
//! the exploration and the classes merged.
//!
//! In the exploration each iteration maximises its own draw, and the first step is halved until
//! that draw's likelihood does not fall (a generalised EM step). σ is solved with these θ held, so
//! a step that made the fit worse would be taken up by σ, the data would lose their say about θ,
//! and both run off. With θ and then σ each not lowering the likelihood, σ cannot grow that
//! way; the second step is not tested, so this is no proof that σ never runs away.
//! In the averaging phase there is no such test, which would make the gain depend on the draw.

use crate::stats::likelihood::is_usable_subject_nll;
use crate::types::MuTransform;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};

/// A subject's `(−log L, gradient, expected information)` of the data at its draw, the last where
/// the likelihood has it and it was asked for.
pub(super) type DataScore = (f64, Vec<f64>, Option<Vec<f64>>);

/// The SA average of `J` over the draws so far, weights `k^-α`, row-major. Per member (under a
/// mixture, whose classes change size from draw to draw) an entry is held divided by
/// `√(n_a n_b)`, the numbers of subjects the draw's score of each coordinate sums over, and read
/// back times the present draw's: `J` and the score are then sums over the same number of
/// subjects, so an emptying class cannot leave a long step behind.
struct Average {
    value: Vec<f64>,
    draws: Vec<usize>,
    alpha: f64,
    per_member: bool,
}

impl Average {
    fn new(n: usize, alpha: f64, per_member: bool) -> Self {
        Self { value: vec![0.0; n * n], draws: vec![0; n * n], alpha, per_member }
    }

    /// Whether the draws so far say anything about coordinate `a`.
    fn informs(&self, a: usize) -> bool {
        let m = self.draws.len().isqrt();
        self.value[a * m + a] > 0.0
    }

    /// Take `draw` in, and return the `J` of the draws before it in the units of `members`.
    fn take(&mut self, draw: &[f64], members: &[usize]) -> Vec<f64> {
        let m = members.len();
        let unit: Vec<f64> = (0..m * m)
            .map(|k| match self.per_member {
                true => ((members[k / m] * members[k % m]) as f64).sqrt(),
                false => 1.0,
            })
            .collect();
        let before = self.value.iter().zip(&unit).map(|(v, u)| v * u).collect();
        for (((j, n), &o), &u) in self.value.iter_mut().zip(&mut self.draws).zip(draw).zip(&unit) {
            if u > 0.0 {
                *n += 1;
                *j += (*n as f64).ppowf(-self.alpha) * (o / u - *j);
            }
        }
        before
    }
}

pub(super) struct ScoreStep {
    /// The θ it moves.
    pub(super) thetas: Vec<usize>,
    /// The estimated σ.
    sigmas: Vec<usize>,
    /// `J` of the draws so far, over `thetas` and then `sigmas`.
    info: Average,
}

impl ScoreStep {
    pub(super) fn new(
        thetas: Vec<usize>, sigmas: Vec<usize>, alpha: f64, per_member: bool,
    ) -> Self {
        let info = Average::new(thetas.len() + sigmas.len(), alpha, per_member);
        Self { thetas, sigmas, info }
    }

    /// Take this draw into `J`, and step the θ by `gamma` on the `J` of the earlier ones.
    /// `score(θ, σ, lower, upper, information)` is each subject's [`DataScore`] at its draw, with
    /// no derivative in θ where `lower == upper`, and with `information` one in each estimated
    /// `log σ`. Returns the θ it holds: the others are left to the numerical M-step.
    pub(super) fn step(
        &mut self, theta_now: &mut [f64], sigma: &[f64], (lower, upper): (&[f64], &[f64]),
        gamma: f64, ascent: bool,
        score: impl Fn(&[f64], &[f64], &[f64], &[f64], bool) -> Vec<DataScore>,
    ) -> Vec<usize> {
        let m = self.thetas.len();
        // Where `J`'s coordinates stand in a `DataScore`: the θ, then the σ.
        let at_score: Vec<usize> = (self.thetas.iter().copied())
            .chain(self.sigmas.iter().map(|&k| theta_now.len() + k))
            .collect();
        let p = at_score.len();
        let (mut lo, mut hi) = (theta_now.to_vec(), theta_now.to_vec());
        for &t in &self.thetas {
            (lo[t], hi[t]) = (lower[t], upper[t]);
        }
        let at = score(theta_now, sigma, &lo, &hi, true);
        let mut grad = vec![0.0; p];
        let mut draw = vec![0.0; p * p];
        let mut members = vec![0; p];
        // A likelihood without an expected information: the scores' outer products, whose mean
        // over data is the same (Bartlett), in its place.
        let expected = at.iter().all(|s| s.2.is_some());
        for (nll, g, info) in &at {
            if !is_usable_subject_nll(*nll) {
                return Vec::new();
            }
            let n = g.len();
            for (a, &i) in at_score.iter().enumerate() {
                grad[a] += g[i];
                members[a] += usize::from(g[i] != 0.0);
                for (b, &j) in at_score.iter().enumerate() {
                    draw[a * p + b] += match info {
                        Some(info) if expected => info[i * n + j],
                        _ => g[i] * g[j],
                    };
                }
            }
        }
        if !draw.iter().chain(&grad).all(|v| v.is_finite()) {
            return Vec::new();
        }
        // A class with no member in this draw says nothing now: its θ waits, and is still ours.
        let informed: Vec<bool> = (0..m).map(|a| self.info.informs(a)).collect();
        let before = self.info.take(&draw, &members);
        // The θ the earlier draws inform. On a bound with the step pointing out it stays there.
        let held: Vec<usize> = (0..m)
            .filter(|&a| {
                let t = self.thetas[a];
                lower[t] < upper[t] && informed[a]
            })
            .collect();
        let free: Vec<usize> = held
            .iter()
            .copied()
            .filter(|&a| before[a * p + a] > 0.0)
            .filter(|&a| {
                let t = self.thetas[a];
                !(theta_now[t] <= lower[t] && grad[a] > 0.0)
                    && !(theta_now[t] >= upper[t] && grad[a] < 0.0)
            })
            .collect();
        let held: Vec<usize> = held.iter().map(|&a| self.thetas[a]).collect();
        let n = free.len();
        if n == 0 {
            return held;
        }
        // σ out of the step: `S = J_θθ − J_θσ J_σσ⁻¹ J_σθ`, `s = s_θ − J_θσ J_σσ⁻¹ s_σ`.
        let j = |a: usize, b: usize| before[a * p + b];
        let informed_sigma: Vec<usize> = (m..p).filter(|&a| j(a, a) > 0.0).collect();
        let q = informed_sigma.len();
        let sigma_info = DMatrix::from_fn(q, q, |a, b| j(informed_sigma[a], informed_sigma[b]));
        let cross = DMatrix::from_fn(q, n, |a, b| j(informed_sigma[a], free[b]));
        let sigma_score = DVector::from_fn(q, |a, _| grad[informed_sigma[a]]);
        // `J_σσ⁻¹ J_σθ` and `J_σσ⁻¹ s_σ`; none of either where `J_σσ` has no inverse.
        let (slope, shift) = match sigma_info.cholesky() {
            Some(c) => (c.solve(&cross), c.solve(&sigma_score)),
            None => (DMatrix::zeros(q, n), DVector::zeros(q)),
        };
        let schur = DMatrix::from_fn(n, n, |a, b| j(free[a], free[b])) - cross.transpose() * &slope;
        // Rank on the correlation scale, so that it does not depend on the parameters' units.
        let scale: Vec<f64> = free.iter().map(|&a| j(a, a).sqrt()).collect();
        let unit = DMatrix::from_fn(n, n, |a, b| schur[(a, b)] / (scale[a] * scale[b]));
        let eigen = unit.clone().symmetric_eigenvalues();
        // The outer products of few subjects are short of rank by construction: θ waits where it
        // is. The maximiser of one draw is what this step replaces.
        let waits = |held: Vec<usize>| if expected { Vec::new() } else { held };
        let floor = n as f64 * f64::EPSILON * eigen.max();
        if eigen.min().partial_cmp(&floor) != Some(std::cmp::Ordering::Greater) {
            return waits(held);
        }
        let rest = cross.transpose() * &shift;
        let rhs = DVector::from_fn(n, |a, _| (rest[a] - grad[free[a]]) / scale[a]);
        let Some(solved) = unit.cholesky().map(|c| c.solve(&rhs)) else {
            return waits(held);
        };
        let direction = DVector::from_fn(n, |a, _| solved[a] / scale[a]);
        if !direction.iter().all(|v| v.is_finite()) {
            return Vec::new();
        }
        // With `ascent` (the exploration, where each iteration maximises its draw) halved until
        // the draw's likelihood does not fall: σ is solved with this θ held, so a step that made
        // the fit worse would be taken up by σ, and the data would lose their say about θ. In the
        // averaging phase halved only where the model cannot be evaluated, since a test on this
        // draw's likelihood would make the gain depend on the draw.
        let total = |at: &[f64], sigma: &[f64]| {
            let mut sum = 0.0;
            for s in score(at, sigma, at, at, false) {
                if !is_usable_subject_nll(s.0) {
                    return None;
                }
                sum += s.0;
            }
            Some(sum)
        };
        let worst = if ascent { total(theta_now, sigma) } else { None };
        let worst = worst.unwrap_or(f64::INFINITY);
        let mut scale = gamma;
        for _ in 0..f64::MANTISSA_DIGITS {
            let mut next = theta_now.to_vec();
            for (a, &c) in free.iter().enumerate() {
                let t = self.thetas[c];
                next[t] = (next[t] + scale * direction[a]).clamp(lower[t], upper[t]);
            }
            // The test is of the joint step, σ's part with it.
            let moved = DVector::from_fn(n, |a, _| {
                let t = self.thetas[free[a]];
                next[t] - theta_now[t]
            });
            let log_by = -(&shift * scale + &slope * moved);
            let mut next_sigma = sigma.to_vec();
            for (&a, by) in informed_sigma.iter().zip(log_by.iter()) {
                next_sigma[self.sigmas[a - m]] *= by.pexp();
            }
            if total(&next, &next_sigma).is_some_and(|nll| nll <= worst) {
                theta_now.copy_from_slice(&next);
                return held;
            }
            scale *= 0.5;
        }
        held
    }
}

/// A θ of the [`ScoreStep`] and the η its line adds to `g⁻¹(θ)`.
#[derive(Clone, Copy)]
pub(super) struct Pair {
    pub(super) theta: usize,
    pub(super) eta: usize,
    pub(super) link: MuTransform,
    /// The mixture classes whose line this is, one bit each; all of them without a mixture.
    pub(super) classes: u64,
}

impl Pair {
    pub(super) fn covers(&self, class: usize) -> bool {
        self.classes >> class.min(63) & 1 == 1
    }

    pub(super) fn mu(&self, theta: f64) -> f64 {
        match self.link {
            MuTransform::Log => theta.pln(),
            MuTransform::Identity | MuTransform::Logit => theta,
            MuTransform::LogitProbability => (theta / (1.0 - theta)).pln(),
        }
    }

    pub(super) fn theta_at(&self, mu: f64) -> f64 {
        match self.link {
            MuTransform::Log => mu.pexp(),
            MuTransform::Identity | MuTransform::Logit => mu,
            MuTransform::LogitProbability => 1.0 / (1.0 + (-mu).pexp()),
        }
    }
}

/// The step with `ψ` held: `J_B` of the earlier draws over [`Self::pairs`].
pub(super) struct CenteredStep {
    pub(super) pairs: Vec<Pair>,
    info: Average,
}

impl CenteredStep {
    pub(super) fn new(pairs: Vec<Pair>, alpha: f64, per_member: bool) -> Self {
        let info = Average::new(pairs.len(), alpha, per_member);
        Self { pairs, info }
    }

    /// Take this draw's `J_B` and return `J⁻¹ s_B` in μ over the pairs in `moved`, zero elsewhere,
    /// on the `J` of the earlier draws. `score` is `s_B` and `draw` the draw's information, both
    /// over all pairs, row-major; `members` the subjects each pair sums over in this draw.
    pub(super) fn step(
        &mut self, score: &[f64], draw: &[f64], members: &[usize], moved: &[usize],
    ) -> Option<Vec<f64>> {
        if !score.iter().chain(draw).all(|v| v.is_finite()) {
            return None;
        }
        let m = self.pairs.len();
        let before = self.info.take(draw, members);
        let free: Vec<usize> = (0..m)
            .filter(|&a| moved.contains(&self.pairs[a].theta) && before[a * m + a] > 0.0)
            .collect();
        if free.is_empty() {
            return None;
        }
        let info = DMatrix::from_fn(free.len(), free.len(), |a, b| before[free[a] * m + free[b]]);
        let rhs = DVector::from_fn(free.len(), |a, _| score[free[a]]);
        let solved = info.cholesky()?.solve(&rhs);
        let mut out = vec![0.0; m];
        for (&a, &v) in free.iter().zip(solved.iter()) {
            out[a] = v;
        }
        out.iter().all(|v| v.is_finite()).then_some(out)
    }

    /// Move each pair's `μ` by `gamma` times its `direction`, within θ's bounds, with `ψ` held:
    /// the η of the subjects the pair covers take back what `μ` moved, in every one of `draws`.
    pub(super) fn apply<'a>(
        &self, direction: &[f64], gamma: f64, theta: &mut [f64], (lower, upper): (&[f64], &[f64]),
        draws: impl Iterator<Item = &'a mut Vec<Vec<f64>>>, classes: Option<&[usize]>,
    ) {
        let mut moved = Vec::with_capacity(self.pairs.len());
        for (p, d) in self.pairs.iter().zip(direction) {
            let t = p.theta;
            let from = p.mu(theta[t]);
            let to = p.theta_at(from + gamma * d).clamp(lower[t], upper[t]);
            let by = p.mu(to) - from;
            if by != 0.0 && by.is_finite() {
                theta[t] = to;
                moved.push((p, by));
            }
        }
        for draw in draws {
            for (i, eta) in draw.iter_mut().enumerate() {
                let class = classes.map_or(0, |c| c[i]);
                for &(p, by) in moved.iter().filter(|(p, _)| p.covers(class)) {
                    eta[p.eta] -= by;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `−log L = Σ_i (θ₀ − y_i)²/2 + Σ_i (θ₁ − 2 y_i)⁴/4`, gradients where not pinned.
    fn score(theta: &[f64], _: &[f64], lower: &[f64], upper: &[f64], _: bool) -> Vec<DataScore> {
        [1.0, 3.0, 8.0]
            .iter()
            .map(|y| {
                let (a, b) = (theta[0] - y, theta[1] - 2.0 * y);
                let free = |t: usize, g: f64| if lower[t] < upper[t] { g } else { 0.0 };
                let g = vec![free(0, a), free(1, b.powi(3))];
                // The outer product stands for the information: any positive `J` will do here.
                let info = g.iter().flat_map(|x| g.iter().map(move |y| x * y)).collect();
                (a * a / 2.0 + b.powi(4) / 4.0, g, Some(info))
            })
            .collect()
    }

    /// For `y_i ~ N(μ + η_i, s)`, `η_i ~ N(0, w)`, the two steps sum to `mean(y) − μ`, the Newton
    /// step of the likelihood, whatever the draw η.
    #[test]
    fn the_two_steps_sum_to_the_newton_step_of_a_gaussian_model() {
        let (y, s, w, mu, eta) = ([1.0, 3.0, 8.0], 0.7, 2.0, 0.5, [0.9, -0.4, 2.0]);
        let n = y.len() as f64;
        let s_a: f64 = y.iter().zip(&eta).map(|(y, e)| (y - mu - e) / s).sum();
        let s_b: f64 = eta.iter().map(|e| e / w).sum();
        let mut centered = CenteredStep::new(
            vec![Pair { theta: 0, eta: 0, link: MuTransform::Identity, classes: u64::MAX }],
            0.6,
            false,
        );
        assert!(centered.step(&[s_b], &[n / w], &[3], &[0]).is_none(), "no J from earlier draws");
        let b = centered.step(&[s_b], &[n / w], &[3], &[0]).expect("a step");
        let total = s_a / (n / s) + b[0];
        // Realised 4e-16.
        assert!((total - (4.0 - mu)).abs() < 1e-12, "{total}");
    }

    /// The step stops where the summed score is zero, whatever `J` estimates; the first draw only
    /// collects; a bound holds.
    #[test]
    fn the_score_step_stops_at_the_score_equation() {
        let (lower, upper) = ([-50.0; 2], [50.0; 2]);
        let mut step = ScoreStep::new(vec![0], vec![], 0.6, false);
        let mut theta = [0.0, 1.5];
        step.step(&mut theta, &[], (&lower, &upper), 1.0, false, score);
        assert_eq!(theta, [0.0, 1.5], "no J from earlier draws");
        for _ in 0..500 {
            step.step(&mut theta, &[], (&lower, &upper), 1.0, false, score);
        }
        assert!((theta[0] - 4.0).abs() < 1e-9, "{theta:?}");
        assert_eq!(theta[1], 1.5, "not one of its θ");

        // Two θ, one of them steep, from near the solution: far from it an outer-product `J`
        // hardly moves.
        let mut both = ScoreStep::new(vec![0, 1], vec![], 0.6, false);
        let mut theta = [3.0, 7.0];
        for k in 1..20000 {
            let gamma = if k < 10000 { 1.0 } else { 1.0 / (k - 9999) as f64 };
            both.step(&mut theta, &[], (&lower, &upper), gamma, false, score);
        }
        let grad: Vec<f64> = (0..2)
            .map(|t| score(&theta, &[], &lower, &upper, true).iter().map(|s| s.1[t]).sum())
            .collect();
        // Realised 2.7e-3, from about 6e2 at the start.
        assert!(grad.iter().all(|g| g.abs() < 1e-2), "{theta:?} {grad:?}");

        let mut held = ScoreStep::new(vec![0], vec![], 0.6, false);
        let mut theta = [0.0, 1.5];
        for _ in 0..50 {
            held.step(&mut theta, &[], (&lower, &[2.5, 50.0]), 1.0, false, score);
        }
        assert_eq!(theta[0], 2.5);

        // A likelihood without an information steps on the outer products of the scores. With
        // fewer subjects than θ they are short of rank: both are held and wait. An information
        // of rank one over two θ leaves them to the numerical M-step.
        let blind = |t: &[f64], s: &[f64], l: &[f64], u: &[f64], w: bool| -> Vec<DataScore> {
            score(t, s, l, u, w).into_iter().map(|(n, g, _)| (n, g, None)).collect()
        };
        let few = |t: &[f64], s: &[f64], l: &[f64], u: &[f64], w: bool| {
            blind(t, s, l, u, w)[..1].to_vec()
        };
        let one = |t: &[f64], s: &[f64], l: &[f64], u: &[f64], w: bool| {
            score(t, s, l, u, w)[..1].to_vec()
        };
        let new = |thetas| ScoreStep::new(thetas, vec![], 0.6, false);
        let mut outer = new(vec![0]);
        let mut theta = [3.0, 1.5];
        for _ in 0..500 {
            outer.step(&mut theta, &[], (&lower, &upper), 1.0, false, blind);
        }
        assert!((theta[0] - 4.0).abs() < 1e-9, "{theta:?}");
        let mut theta = [0.0, 1.5];
        let (mut short, mut thin) = (new(vec![0, 1]), new(vec![0, 1]));
        for k in 0..3 {
            let held = short.step(&mut theta, &[], (&lower, &upper), 1.0, false, few);
            assert_eq!(held.len(), if k == 0 { 0 } else { 2 });
            assert!(thin.step(&mut theta, &[], (&lower, &upper), 1.0, false, one).is_empty());
        }
        assert_eq!(theta, [0.0, 1.5]);
    }

    /// Six subjects, one dose, drawn with a level `TH·e^η` that is next to nothing (`TH = 0.001`).
    const LEVEL_NEAR_ZERO: [[f64; 6]; 6] = [
        [3.89268, 4.69956, 2.87178, 2.3905, 1.28746, 0.0742524],
        [4.08813, 4.33862, 3.26485, 2.47218, 1.2561, 1.24956],
        [5.1002, 4.80998, 4.38698, 3.71881, 1.8118, 0.995348],
        [4.15895, 4.22472, 4.10154, 3.18545, 2.17666, 1.39071],
        [2.51427, 2.68945, 2.61909, 2.60661, 0.413172, 0.75842],
        [3.63589, 3.24619, 3.2065, 2.61125, 0.623178, 0.665152],
    ];

    /// `occasions` splits the samples in two, each its own occasion.
    fn short_fit(
        model: &str, occasions: bool, iterations: (usize, usize),
    ) -> crate::types::FitResult {
        let times = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
        fit_rows(model, &times, &LEVEL_NEAR_ZERO, occasions, iterations, 1)
    }

    /// A SAEM fit of one 100 mg dose per subject, `rows` observed at `times`.
    fn fit_rows<const N: usize>(
        model: &str, times: &[f64], rows: &[[f64; N]], occasions: bool, iterations: (usize, usize),
        seed: u64,
    ) -> crate::types::FitResult {
        let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV,OCC\n");
        for (i, row) in rows.iter().enumerate() {
            csv += &format!("{},0,.,1,100,1,1,1\n", i + 1);
            for (j, (t, y)) in times.iter().zip(row).enumerate() {
                csv += &format!("{},{t},{y},0,.,1,0,{}\n", i + 1, 1 + j / 3);
            }
        }
        let file = format!("ferx_score_step_{occasions}_{N}_{}.csv", std::process::id());
        let path = std::env::temp_dir().join(file);
        std::fs::write(&path, csv).expect("writes");
        let occasion = occasions.then_some("OCC");
        let population = crate::io::datareader::read_nonmem_csv(&path, None, occasion);
        let population = population.expect("reads");
        let _ = std::fs::remove_file(&path);
        let parsed = crate::parser::model_parser::parse_full_model(model).expect("parses");
        let options = crate::types::FitOptions {
            method: crate::types::EstimationMethod::Saem,
            saem_n_exploration: iterations.0,
            saem_n_convergence: iterations.1,
            saem_seed: Some(seed),
            run_covariance_step: false,
            ..parsed.fit_options.clone()
        };
        crate::api::fit(&parsed.model, &population, &parsed.model.default_params, &options)
            .expect("fits")
    }

    /// `TH·e^η`, with η also read beside it, and `TH` packed as its log.
    const READ_BESIDE: &str = "
[parameters]
  theta TVCL(3.0, 0.1, 100.0)
  theta TVV(20.0, 2.0, 200.0)
  theta TH(0.5, 0.0, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V ~ 0.09
  omega ETA_P ~ 0.25
  sigma ADD ~ 0.3 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV * exp(ETA_V)
  P = TH * exp(ETA_P)
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  d/dt(central) = -CL/V * central
[scaling]
  y = central / V + 5 * P + 0.3 * ETA_P * exp(-0.5 * TIME)
[error_model]
  DV ~ additive(ADD)
";

    fn stepped(fitted: &crate::types::FitResult) -> bool {
        let warning = "stepped on the likelihood's score";
        fitted.warnings.iter().any(|w| w.contains("[TH]") && w.contains(warning))
    }

    /// Stepped in `log TH`, a wanted change `Δ` is `TH·e^{Δ/TH}`: `TH` went to its bound of zero
    /// and the residual SD to 17.7. The data were drawn with 0.3, and the optimum is 0.38.
    #[test]
    fn a_log_packed_theta_near_zero_is_stepped_in_its_natural_value() {
        let fitted = short_fit(READ_BESIDE, false, (150, 250));
        assert!(stepped(&fitted), "{:?}", fitted.warnings);
        // Realised 0.40.
        assert!(fitted.sigma[0].is_finite() && fitted.sigma[0] < 1.0, "{:?}", fitted.sigma);
    }

    /// With an occasion effect the scores go through the whole-subject path.
    #[test]
    fn the_score_step_runs_with_an_occasion_effect() {
        let model = READ_BESIDE
            .replace("  sigma ADD", "  kappa KAPPA_CL ~ 0.04\n  sigma ADD")
            .replace("exp(ETA_CL)", "exp(ETA_CL + KAPPA_CL)");
        let fitted = short_fit(&model, true, (10, 10));
        assert!(stepped(&fitted), "{:?}", fitted.warnings);
        assert!(fitted.ofv.is_finite() && fitted.theta[2] > 0.0, "{:?}", fitted.theta);
    }

    /// `TVV` read beside the switched line, so neither typical volume has a closed form. Where the
    /// classes merge, ω²_V takes the difference between them. With the score steps only after the
    /// exploration they merge under `rw` on the ten subjects, and without the class move under
    /// `hmc` on the six.
    #[test]
    fn the_classes_of_a_switched_typical_value_read_beside_stay_apart() {
        let model = "
[parameters]
  theta TVCL(3.0, 0.1, 100.0)
  theta TVV(20.0, 2.0, 300.0)
  theta TVV2(START, 2.0, 300.0)
  theta MIXL(0.3, -4.0, 4.0)
  omega ETA_CL ~ 0.09
  omega ETA_V ~ PRIOR
  sigma PROP ~ 0.15 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = if (MIXNUM == 1) TVV * exp(ETA_V) else TVV2 * exp(ETA_V)
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[scaling]
  obs_scale = (TVV/20)^0.5
[mixture]
  nsub = 2
  logit(1) = MIXL
[error_model]
  DV ~ proportional(PROP)
";
        let rows = [
            [5.80951, 3.88174, 2.90651, 1.30375],
            [3.45511, 2.7823, 1.77178, 0.661355],
            [1.49188, 1.69454, 1.19008, 0.679761],
            [1.35572, 1.72057, 1.73213, 1.01456],
            [4.24421, 2.73294, 1.68, 1.16712],
            [4.79195, 2.46047, 1.15661, 0.239759],
            [3.76409, 3.06029, 1.84118, 0.695087],
            [1.09782, 1.60347, 1.29987, 0.890555],
            [1.74711, 2.134, 1.67913, 1.22567],
            [5.30621, 1.67615, 1.04598, 0.222134],
        ];
        let six = [
            [5.24901, 3.07201, 1.37602, 0.519597],
            [3.4469, 2.66621, 1.80307, 0.876139],
            [3.44799, 1.70607, 0.333533, 0.0520342],
            [7.45622, 2.73939, 0.701531, 0.0735413],
            [5.24205, 2.60502, 1.00398, 0.368624],
            [2.90274, 2.64482, 0.952736, 0.161607],
        ];
        let with = |start: &str, prior: &str, kernel: &str| {
            model.replace("START", start).replace("PRIOR", prior)
                + &format!("[fit_options]\n  method = saem\n  saem_kernel = {kernel}\n")
        };
        let times = [0.5, 3.0, 7.0, 12.0];
        let cases = [
            ("rw", fit_rows(&with("40.0", "0.04", "rw"), &times, &rows, false, (150, 250), 1)),
            ("hmc", fit_rows(&with("30.0", "0.09", "[hmc 1]"), &times, &six, false, (150, 250), 2)),
        ];
        for (kernel, fitted) in cases {
            // Realised 0.002 and 0.002; merged, 0.23 and 0.06.
            let omega = fitted.omega[(1, 1)];
            assert!(omega < 0.02, "{kernel}: {omega} {:?}", fitted.theta);
        }
    }

    /// `y_j ~ N(f, (σf)²)` with `f = e^θ`, from `f` a hundredth of the data and σ solved there. On
    /// θ's own information, with σ held, a step is about `1/(2σ)` in θ: fifty of them move a few
    /// tenths. Without σ in `J` it is Fisher scoring of the likelihood itself.
    #[test]
    fn a_large_sigma_does_not_hold_the_score_step() {
        const Y: [f64; 4] = [4.0, 5.0, 6.0, 5.5];
        let score = |t: &[f64], s: &[f64], l: &[f64], u: &[f64], _: bool| -> Vec<DataScore> {
            let (f, sigma) = (t[0].exp(), s[0]);
            let one = |y: f64| {
                let r = (y - f) / (f * sigma);
                let free = if l[0] < u[0] { 1.0 - r * y / (f * sigma) } else { 0.0 };
                let info = vec![1.0 / (sigma * sigma) + 2.0, 2.0, 2.0, 2.0];
                ((f * sigma).ln() + r * r / 2.0, vec![free, 1.0 - r * r], Some(info))
            };
            Y.iter().map(|&y| one(y)).collect()
        };
        let solved = |theta: f64| {
            let f = theta.exp();
            (Y.iter().map(|y| (y / f - 1.0).powi(2)).sum::<f64>() / Y.len() as f64).sqrt()
        };
        let mut step = ScoreStep::new(vec![0], vec![0], 0.6, false);
        let mut theta = [0.05_f64.ln()];
        for _ in 0..50 {
            let sigma = [solved(theta[0])];
            step.step(&mut theta, &sigma, (&[-20.0], &[20.0]), 1.0, true, score);
        }
        // Realised σ 0.14; with θ's information alone, 85.
        assert!(solved(theta[0]) < 0.2, "{theta:?} {}", solved(theta[0]));
    }

    /// A correlated block and `V` started five times too high. A full score step from there makes
    /// the draw's fit worse; σ, solved with the θ held, takes it up (65 for 0.2), the data lose
    /// their say and the θ run off. In the exploration the step may not lower the draw's
    /// likelihood.
    #[test]
    fn a_far_start_does_not_run_away() {
        let model = "
[parameters]
  theta TVCL(3.0, 0.01, 100.0)
  theta TVV(100.0, 0.2, 3000.0)
  block_omega (ETA_CL, ETA_V) = [0.09, 0.04, 0.09]
  sigma PROP ~ 0.15 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV * exp(ETA_V)
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[scaling]
  obs_scale = (TVV/20)^(-0.4) * (TVCL/3)^0.3
[error_model]
  DV ~ proportional(PROP)
";
        let rows = [
            [3.25396, 2.02627, 0.879673, 0.622005],
            [5.35632, 3.95197, 1.32015, 0.483688],
            [6.58026, 3.98091, 1.85236, 1.33773],
            [4.65566, 3.93041, 1.47783, 0.735557],
            [4.11929, 2.72274, 0.823793, 0.541233],
            [6.92011, 2.92477, 3.27857, 1.32131],
            [2.37145, 3.27983, 1.61858, 0.789328],
            [5.1284, 3.86639, 2.28084, 0.964158],
            [3.36732, 2.87417, 1.49075, 0.674911],
            [4.9132, 2.75835, 0.931756, 0.297449],
            [3.04157, 3.65386, 1.81772, 2.16258],
            [2.73894, 2.13173, 1.57969, 0.658475],
        ];
        let fitted = fit_rows(model, &[0.5, 3.0, 7.0, 12.0], &rows, false, (150, 250), 4);
        // Realised 0.20 and 21.6; run away, 22 and 689.
        assert!(fitted.sigma[0] < 0.5 && fitted.theta[1] < 40.0, "{:?}", fitted.theta);
    }

    /// An emptying class: `J` of draws with four members, then one with one, whose score is that
    /// one subject's. The step is the subject's own ratio, not four times it.
    #[test]
    fn a_class_j_is_scaled_to_the_subjects_the_score_sums_over() {
        let pair = Pair { theta: 0, eta: 0, link: MuTransform::Identity, classes: 1 };
        for (per_member, expected) in [(true, 0.5), (false, 0.125)] {
            let mut c = CenteredStep::new(vec![pair], 0.6, per_member);
            c.step(&[0.0], &[8.0], &[4], &[0]);
            let b = c.step(&[1.0], &[2.0], &[1], &[0]).expect("a step");
            assert!((b[0] - expected).abs() < 1e-12, "{per_member} {b:?}");
        }
        // A draw without a member says nothing, neither to `J` nor to the step after it.
        let mut c = CenteredStep::new(vec![pair], 0.6, true);
        c.step(&[0.0], &[0.0], &[0], &[0]);
        c.step(&[0.0], &[8.0], &[4], &[0]);
        let b = c.step(&[1.0], &[2.0], &[1], &[0]).expect("a step");
        assert!((b[0] - 0.5).abs() < 1e-12, "{b:?}");
    }

    /// `ψ = g(g⁻¹(θ) + η)` is what it was, for the subjects of the pair's class alone.
    #[test]
    fn the_centered_step_holds_psi() {
        let pair = Pair { theta: 0, eta: 0, link: MuTransform::Log, classes: 2 };
        let c = CenteredStep::new(vec![pair], 0.6, true);
        let (mut theta, mut etas) = ([2.0], vec![vec![0.3], vec![-0.2]]);
        let draws = std::iter::once(&mut etas);
        c.apply(&[0.5], 0.4, &mut theta, (&[0.1], &[10.0]), draws, Some(&[0, 1]));
        assert!((theta[0] - 2.0 * 0.2_f64.exp()).abs() < 1e-12);
        assert_eq!(etas[0], [0.3]);
        assert!((theta[0] * etas[1][0].exp() - 2.0 * (-0.2_f64).exp()).abs() < 1e-12);
        // On a bound η takes back the realised move only.
        let draws = std::iter::once(&mut etas);
        c.apply(&[50.0], 1.0, &mut theta, (&[0.1], &[10.0]), draws, Some(&[0, 1]));
        assert_eq!(theta[0], 10.0);
        assert!((theta[0] * etas[1][0].exp() - 2.0 * (-0.2_f64).exp()).abs() < 1e-12);
    }

    /// `s_B` of one θ, `TVV` read beside its η, against central differences of the complete log
    /// density with `ψ` held, for likelihoods with and without an expected information.
    #[test]
    fn the_psi_held_score_is_the_derivative_of_the_complete_log_density() {
        use crate::types::BloqMethod;
        use ferx_model::internal::*;
        let text = |extra: &str, v: &str, error: &str| {
            format!(
                "[parameters]
  theta TVCL(3.0, 0.1, 100.0)
  theta TVV(20.0, 2.0, 300.0)
  theta TVV2(40.0, 2.0, 300.0)
  theta MIXL(0.3, -4.0, 4.0)
  theta RHO(0.3, -0.9, 0.9)
  omega ETA_CL ~ 0.09
  omega ETA_V ~ 0.09
  sigma PROP ~ 0.15 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  {v}
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[scaling]
  obs_scale = (TVV/20)^0.5
{extra}[error_model]
  DV ~ proportional(PROP)
{error}"
            )
        };
        let plain = "V = TVV * exp(ETA_V)";
        let switched = "V = if (MIXNUM == 1) TVV * exp(ETA_V) else TVV2 * exp(ETA_V)";
        let mixture = "[mixture]\n  nsub = 2\n  logit(1) = MIXL\n";
        let cases = [
            ("gaussian", text("", plain, ""), None, u64::MAX),
            ("m3", text("", plain, ""), None, u64::MAX),
            ("ar1", text("", plain, "  correlation ar1(RHO) by ID\n"), None, u64::MAX),
            ("mixture", text(mixture, switched, ""), Some([0usize, 1, 0, 1]), 1),
        ];
        let read = |censored: bool| {
            let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV,CENS\n");
            for i in 0..4 {
                csv += &format!("{},0,.,1,100,1,1,0\n", i + 1);
                for (j, (t, y)) in [(0.5, 4.6), (3.0, 3.1), (12.0, 0.6)].iter().enumerate() {
                    let y = y * (1.0 + 0.1 * i as f64);
                    csv +=
                        &format!("{},{t},{y},0,.,1,0,{}\n", i + 1, usize::from(censored && j == 2));
                }
            }
            let path = std::env::temp_dir()
                .join(format!("ferx_psi_held_{censored}_{}.csv", std::process::id()));
            std::fs::write(&path, csv).expect("writes");
            let population = crate::io::datareader::read_nonmem_csv(&path, None, None);
            let population = population.expect("reads");
            let _ = std::fs::remove_file(&path);
            population
        };
        let etas: Vec<Vec<f64>> =
            vec![vec![0.1, -0.2], vec![-0.3, 0.25], vec![0.2, 0.15], vec![0.0, -0.1]];
        for (name, text, classes, mask) in cases {
            let mut model =
                crate::parser::model_parser::parse_full_model(&text).expect("parses").model;
            if name == "m3" {
                model.bloq_method = BloqMethod::M3;
            }
            let model = &model;
            let mut population = read(name == "m3");
            crate::stats::residual_error::assign_residual_groups(model, &mut population);
            let theta = model.default_params.theta.clone();
            let sigma = model.default_params.sigma.values.clone();
            let omega = model.default_params.omega.matrix.clone();
            let classes = classes.as_ref().map(|c| &c[..]);
            let omegas = vec![&omega; 1 + usize::from(classes.is_some())];
            let pair = Pair { theta: 1, eta: 1, link: MuTransform::Log, classes: mask };
            let (score, info, members) = crate::estimation::saem::centered_score(
                model,
                &population,
                (&theta, &sigma),
                (&etas, &[]),
                &omegas,
                classes,
                &[pair],
                &[],
                None,
            )
            .expect("an Ω with an inverse");
            let precision = omega.clone().cholesky().expect("PD").inverse();
            let log_density = |mu_shift: f64| -> f64 {
                let mut scratch = crate::pk::EventPkParams::default();
                let mut total = 0.0;
                for (i, subject) in population.subjects.iter().enumerate() {
                    let class = classes.map_or(0, |c| c[i]);
                    if !pair.covers(class) {
                        continue;
                    }
                    let _class = classes
                        .map(|_| crate::parser::model_parser::MixtureClassGuard::enter(class + 1));
                    let (mut t, mut e) = (theta.clone(), etas[i].clone());
                    t[1] *= mu_shift.exp();
                    e[1] -= mu_shift;
                    let nll = crate::stats::likelihood::obs_nll_subject_into(
                        model,
                        subject,
                        &t,
                        &sigma,
                        model.residual_cov_theta(&t),
                        &e,
                        &mut scratch,
                    );
                    let e = nalgebra::DVector::from_column_slice(&e);
                    total -= nll + 0.5 * e.dot(&(&precision * &e));
                }
                total
            };
            let h = 1e-4;
            let fd = (log_density(h) - log_density(-h)) / (2.0 * h);
            let n = if classes.is_some() { 2 } else { 4 };
            assert_eq!(members, [n], "{name}");
            // Realised below 1e-5 of the score.
            assert!((score[0] - fd).abs() < 1e-4 * fd.abs(), "{name}: {} against {fd}", score[0]);
            assert!(info[0] >= n as f64 * precision[(1, 1)], "{name}: {}", info[0]);
        }
    }
}
