//! SAEM's step for a θ that only the data term sees and whose closed form was withheld.
//!
//! Such a θ has no sufficient statistic. The maximiser of one draw, or the SA average of those
//! maximisers, is not the likelihood's: the average's fixed point `E[θ̂ | y] = θ` is off by
//! `O(1/N)` over the *observed* share of the information, a few percent where the η carry most of
//! it. The score step
//!
//! ```text
//! J_k = J_{k-1} + γ_k (Σ_i s_i s_i' − J_{k-1}),     θ_k = θ_{k-1} + γ_k J_k⁻¹ Σ_i s_i
//! ```
//!
//! with `s_i` subject `i`'s score of the data at its draw, has the fixed point `E[Σ s_i | y] = 0`,
//! which by Fisher's identity is the likelihood's own score equation, for every positive definite
//! `J`: `J` sets the speed only. The outer products estimate the complete-data information with
//! first derivatives, which every likelihood here has.

use nalgebra::{DMatrix, DVector};

pub(super) struct ScoreStep {
    /// The θ it moves.
    pub(super) thetas: Vec<usize>,
    /// SA average of the outer products, over `thetas`.
    info: Vec<f64>,
}

impl ScoreStep {
    pub(super) fn new(thetas: Vec<usize>) -> Self {
        let info = vec![0.0; thetas.len() * thetas.len()];
        Self { thetas, info }
    }

    /// One step of the packed θ. `score(θ, lower, upper)` is each subject's `(−log L, gradient)`
    /// of the data at its draw, with no gradient where `lower == upper`.
    pub(super) fn step(
        &mut self, log_theta: &mut [f64], (lower, upper): (&[f64], &[f64]), gamma: f64,
        score: impl Fn(&[f64], &[f64], &[f64]) -> Vec<(f64, Vec<f64>)>,
    ) {
        let m = self.thetas.len();
        let (mut lo, mut hi) = (log_theta.to_vec(), log_theta.to_vec());
        for &t in &self.thetas {
            (lo[t], hi[t]) = (lower[t], upper[t]);
        }
        let at = score(log_theta, &lo, &hi);
        let nll: f64 = at.iter().map(|s| s.0).sum();
        let mut grad = vec![0.0; m];
        let mut outer = vec![0.0; m * m];
        for (_, g) in &at {
            for (a, &i) in self.thetas.iter().enumerate() {
                grad[a] += g[i];
                for (b, &j) in self.thetas.iter().enumerate() {
                    outer[a * m + b] += g[i] * g[j];
                }
            }
        }
        if !nll.is_finite() || !outer.iter().chain(&grad).all(|v| v.is_finite()) {
            return;
        }
        // The first draw's is the whole average, whatever its γ.
        let g = if self.info.iter().all(|&v| v == 0.0) { 1.0 } else { gamma };
        for (j, o) in self.info.iter_mut().zip(outer) {
            *j += g * (o - *j);
        }
        // On a bound with the step pointing out, or with no information yet: left where it is.
        let free: Vec<usize> = (0..m)
            .filter(|&a| {
                let t = self.thetas[a];
                lower[t] < upper[t]
                    && !(log_theta[t] <= lower[t] && grad[a] > 0.0)
                    && !(log_theta[t] >= upper[t] && grad[a] < 0.0)
                    && self.info[a * m + a] > 0.0
            })
            .collect();
        let n = free.len();
        if n == 0 {
            return;
        }
        let info = DMatrix::from_fn(n, n, |a, b| self.info[free[a] * m + free[b]]);
        let rhs = DVector::from_fn(n, |a, _| -grad[free[a]]);
        let Some(direction) = info.cholesky().map(|c| c.solve(&rhs)) else {
            return;
        };
        if !direction.iter().all(|v| v.is_finite()) {
            return;
        }
        // Ascent of this draw's likelihood: a `J` from few subjects can be far too small. The
        // direction is one of ascent, so this never binds as γ falls and the fixed point stays.
        let mut scale = gamma;
        for _ in 0..f64::MANTISSA_DIGITS {
            let mut next = log_theta.to_vec();
            for (a, &c) in free.iter().enumerate() {
                let t = self.thetas[c];
                next[t] = (next[t] + scale * direction[a]).clamp(lower[t], upper[t]);
            }
            let pinned = score(&next, &next, &next);
            if pinned.iter().map(|s| s.0).sum::<f64>() <= nll {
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

    /// The step stops where the summed score is zero, whatever `J` estimates, and holds a bound.
    #[test]
    fn the_score_step_stops_at_the_score_equation() {
        let (lower, upper) = ([-50.0; 2], [50.0; 2]);
        let mut step = ScoreStep::new(vec![0]);
        let mut theta = [0.0, 1.5];
        for _ in 0..200 {
            step.step(&mut theta, (&lower, &upper), 1.0, score);
        }
        assert!((theta[0] - 4.0).abs() < 1e-9, "{theta:?}");
        assert_eq!(theta[1], 1.5, "not one of its θ");

        // Two θ, one of them steep and far off, under a decaying gain.
        let mut both = ScoreStep::new(vec![0, 1]);
        let mut theta = [0.0, -20.0];
        for k in 1..4000 {
            let gamma = if k < 200 { 1.0 } else { 1.0 / (k - 199) as f64 };
            both.step(&mut theta, (&lower, &upper), gamma, score);
        }
        let grad: Vec<f64> =
            (0..2).map(|t| score(&theta, &lower, &upper).iter().map(|s| s.1[t]).sum()).collect();
        assert!(grad.iter().all(|g| g.abs() < 1e-3), "{theta:?} {grad:?}");

        let mut held = ScoreStep::new(vec![0]);
        let mut theta = [0.0, 1.5];
        for _ in 0..50 {
            held.step(&mut theta, (&lower, &[2.5, 50.0]), 1.0, score);
        }
        assert_eq!(theta[0], 2.5);
    }
}
