//! SAEM's step for a θ that only the data term sees and whose closed form was withheld.
//!
//! Such a θ has no sufficient statistic. The maximiser `θ̂(z)` of one draw, or the SA average of
//! those maximisers, has the mean fixed point `E[θ̂ | y] = θ`, which is not the maximum: it is off by
//! `O(1/N)` over the *observed* share of the information, a few percent where the η carry most of
//! it. The score step (Gu and Kong 1998)
//!
//! ```text
//! θ_k = θ_{k-1} + γ_k J_{k-1}⁻¹ Σ_i s_i(z_k),     J_k = J_{k-1} + k^-α (Σ_i s_i s_i' − J_{k-1})
//! ```
//!
//! has the fixed point `E[Σ s_i | y] = 0`, which by Fisher's identity is the likelihood's score
//! equation, for any positive definite `J` that does not depend on the draw it scales. `J_{k-1}`
//! is made of earlier draws, and the share of the last one, which is correlated with `z_k`, goes to
//! zero with `k^-α` (`α` the run's step exponent); unlike `1/k` those weights also forget a far
//! start. The outer products estimate the complete-data information with first derivatives, which
//! every likelihood here has.
//!
//! Exploration keeps the maximiser of the draw: far from the optimum the outer products overstate
//! the curvature and the score step hardly moves.

use crate::stats::likelihood::is_usable_subject_nll;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};

pub(super) struct ScoreStep {
    /// The θ it moves.
    pub(super) thetas: Vec<usize>,
    /// SA average of the outer products of the draws so far, over `thetas`.
    info: Vec<f64>,
    draws: usize,
    alpha: f64,
}

impl ScoreStep {
    pub(super) fn new(thetas: Vec<usize>, alpha: f64) -> Self {
        let info = vec![0.0; thetas.len() * thetas.len()];
        Self { thetas, info, draws: 0, alpha }
    }

    /// Take this draw into `J`, and with `gamma` step the packed θ on the `J` of the earlier ones.
    /// `score(θ, lower, upper)` is each subject's `(−log L, gradient)` of the data at its draw,
    /// with no gradient where `lower == upper`.
    pub(super) fn step(
        &mut self, log_theta: &mut [f64], (lower, upper): (&[f64], &[f64]), gamma: Option<f64>,
        score: impl Fn(&[f64], &[f64], &[f64]) -> Vec<(f64, Vec<f64>)>,
    ) {
        let m = self.thetas.len();
        let (mut lo, mut hi) = (log_theta.to_vec(), log_theta.to_vec());
        for &t in &self.thetas {
            (lo[t], hi[t]) = (lower[t], upper[t]);
        }
        let at = score(log_theta, &lo, &hi);
        let mut grad = vec![0.0; m];
        let mut outer = vec![0.0; m * m];
        for (nll, g) in &at {
            if !is_usable_subject_nll(*nll) {
                return;
            }
            for (a, &i) in self.thetas.iter().enumerate() {
                grad[a] += g[i];
                for (b, &j) in self.thetas.iter().enumerate() {
                    outer[a * m + b] += g[i] * g[j];
                }
            }
        }
        if !outer.iter().chain(&grad).all(|v| v.is_finite()) {
            return;
        }
        let before = self.info.clone();
        self.draws += 1;
        let weight = (self.draws as f64).ppowf(-self.alpha);
        for (j, o) in self.info.iter_mut().zip(outer) {
            *j += weight * (o - *j);
        }
        let Some(gamma) = gamma else {
            return;
        };
        // On a bound with the step pointing out, or with no information yet: left where it is.
        let free: Vec<usize> = (0..m)
            .filter(|&a| {
                let t = self.thetas[a];
                lower[t] < upper[t]
                    && !(log_theta[t] <= lower[t] && grad[a] > 0.0)
                    && !(log_theta[t] >= upper[t] && grad[a] < 0.0)
                    && before[a * m + a] > 0.0
            })
            .collect();
        let n = free.len();
        if n == 0 {
            return;
        }
        let info = DMatrix::from_fn(n, n, |a, b| before[free[a] * m + free[b]]);
        let rhs = DVector::from_fn(n, |a, _| -grad[free[a]]);
        let Some(direction) = info.cholesky().map(|c| c.solve(&rhs)) else {
            return;
        };
        if !direction.iter().all(|v| v.is_finite()) {
            return;
        }
        // Halved only where the model cannot be evaluated: a test on this draw's likelihood would
        // make the gain depend on the draw.
        let mut scale = gamma;
        for _ in 0..f64::MANTISSA_DIGITS {
            let mut next = log_theta.to_vec();
            for (a, &c) in free.iter().enumerate() {
                let t = self.thetas[c];
                next[t] = (next[t] + scale * direction[a]).clamp(lower[t], upper[t]);
            }
            if score(&next, &next, &next).iter().all(|s| is_usable_subject_nll(s.0)) {
                log_theta.copy_from_slice(&next);
                return;
            }
            scale *= 0.5;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `−log L = Σ_i (θ₀ − y_i)²/2 + Σ_i (θ₁ − 2 y_i)⁴/4`, gradients where not pinned.
    fn score(theta: &[f64], lower: &[f64], upper: &[f64]) -> Vec<(f64, Vec<f64>)> {
        [1.0, 3.0, 8.0]
            .iter()
            .map(|y| {
                let (a, b) = (theta[0] - y, theta[1] - 2.0 * y);
                let free = |t: usize, g: f64| if lower[t] < upper[t] { g } else { 0.0 };
                (a * a / 2.0 + b.powi(4) / 4.0, vec![free(0, a), free(1, b.powi(3))])
            })
            .collect()
    }

    /// The step stops where the summed score is zero, whatever `J` estimates; the first draw and
    /// an exploration draw only collect; a bound holds.
    #[test]
    fn the_score_step_stops_at_the_score_equation() {
        let (lower, upper) = ([-50.0; 2], [50.0; 2]);
        let mut step = ScoreStep::new(vec![0], 0.6);
        let mut theta = [0.0, 1.5];
        step.step(&mut theta, (&lower, &upper), Some(1.0), score);
        assert_eq!(theta, [0.0, 1.5], "no J from earlier draws");
        step.step(&mut theta, (&lower, &upper), None, score);
        assert_eq!(theta, [0.0, 1.5], "collects only");
        for _ in 0..500 {
            step.step(&mut theta, (&lower, &upper), Some(1.0), score);
        }
        assert!((theta[0] - 4.0).abs() < 1e-9, "{theta:?}");
        assert_eq!(theta[1], 1.5, "not one of its θ");

        // Two θ, one of them steep, from near the solution: far from it an outer-product `J`
        // hardly moves, which is why the exploration keeps the maximiser.
        let mut both = ScoreStep::new(vec![0, 1], 0.6);
        let mut theta = [3.0, 7.0];
        for k in 1..20000 {
            let gamma = if k < 10000 { 1.0 } else { 1.0 / (k - 9999) as f64 };
            both.step(&mut theta, (&lower, &upper), Some(gamma), score);
        }
        let grad: Vec<f64> =
            (0..2).map(|t| score(&theta, &lower, &upper).iter().map(|s| s.1[t]).sum()).collect();
        // Realised 2.7e-3, from about 6e2 at the start.
        assert!(grad.iter().all(|g| g.abs() < 1e-2), "{theta:?} {grad:?}");

        let mut held = ScoreStep::new(vec![0], 0.6);
        let mut theta = [0.0, 1.5];
        for _ in 0..50 {
            held.step(&mut theta, (&lower, &[2.5, 50.0]), Some(1.0), score);
        }
        assert_eq!(theta[0], 2.5);
    }
}
