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
//! by any factor. A likelihood without `I_i`, or a `J` without full numerical rank, leaves its θ to
//! the numerical M-step.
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
//! Exploration keeps the maximiser of the draw.

use crate::stats::likelihood::is_usable_subject_nll;
use crate::types::MuTransform;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};

/// A subject's `(−log L, gradient, expected information)` of the data at its draw, the last where
/// the likelihood has it and it was asked for.
pub(super) type DataScore = (f64, Vec<f64>, Option<Vec<f64>>);

pub(super) struct ScoreStep {
    /// The θ it moves.
    pub(super) thetas: Vec<usize>,
    /// SA average of the information at the draws so far, over `thetas`.
    info: Vec<f64>,
    draws: usize,
    alpha: f64,
}

impl ScoreStep {
    pub(super) fn new(thetas: Vec<usize>, alpha: f64) -> Self {
        let info = vec![0.0; thetas.len() * thetas.len()];
        Self { thetas, info, draws: 0, alpha }
    }

    /// Take this draw into `J`, and with `gamma` step the θ on the `J` of the earlier ones.
    /// `score(θ, lower, upper, information)` is each subject's [`DataScore`] at its draw, with no
    /// derivative where `lower == upper`. Returns the θ it holds: the others are left to the
    /// numerical M-step.
    pub(super) fn step(
        &mut self, theta_now: &mut [f64], (lower, upper): (&[f64], &[f64]), gamma: Option<f64>,
        score: impl Fn(&[f64], &[f64], &[f64], bool) -> Vec<DataScore>,
    ) -> Vec<usize> {
        let m = self.thetas.len();
        let (mut lo, mut hi) = (theta_now.to_vec(), theta_now.to_vec());
        for &t in &self.thetas {
            (lo[t], hi[t]) = (lower[t], upper[t]);
        }
        let at = score(theta_now, &lo, &hi, true);
        let mut grad = vec![0.0; m];
        let mut draw = vec![0.0; m * m];
        for (nll, g, info) in &at {
            let Some(info) = info.as_ref().filter(|_| is_usable_subject_nll(*nll)) else {
                return Vec::new();
            };
            // Row-major over the packed `[θ | σ]` the gradient is over.
            let n = g.len();
            for (a, &i) in self.thetas.iter().enumerate() {
                grad[a] += g[i];
                for (b, &j) in self.thetas.iter().enumerate() {
                    draw[a * m + b] += info[i * n + j];
                }
            }
        }
        if !draw.iter().chain(&grad).all(|v| v.is_finite()) {
            return Vec::new();
        }
        let before = self.info.clone();
        self.draws += 1;
        let weight = (self.draws as f64).ppowf(-self.alpha);
        for (j, o) in self.info.iter_mut().zip(draw) {
            *j += weight * (o - *j);
        }
        let Some(gamma) = gamma else {
            return Vec::new();
        };
        // The θ the earlier draws inform. On a bound with the step pointing out it stays there.
        let held: Vec<usize> = (0..m)
            .filter(|&a| {
                let t = self.thetas[a];
                lower[t] < upper[t] && before[a * m + a] > 0.0
            })
            .collect();
        let free: Vec<usize> = held
            .iter()
            .copied()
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
        // Rank on the correlation scale, so that it does not depend on the parameters' units.
        let scale: Vec<f64> = free.iter().map(|&a| before[a * m + a].sqrt()).collect();
        let unit =
            DMatrix::from_fn(n, n, |a, b| before[free[a] * m + free[b]] / (scale[a] * scale[b]));
        let eigen = unit.clone().symmetric_eigenvalues();
        let floor = n as f64 * f64::EPSILON * eigen.max();
        if eigen.min().partial_cmp(&floor) != Some(std::cmp::Ordering::Greater) {
            return Vec::new();
        }
        let rhs = DVector::from_fn(n, |a, _| -grad[free[a]] / scale[a]);
        let Some(solved) = unit.cholesky().map(|c| c.solve(&rhs)) else {
            return Vec::new();
        };
        let direction = DVector::from_fn(n, |a, _| solved[a] / scale[a]);
        if !direction.iter().all(|v| v.is_finite()) {
            return Vec::new();
        }
        // Halved only where the model cannot be evaluated: a test on this draw's likelihood would
        // make the gain depend on the draw.
        let mut scale = gamma;
        for _ in 0..f64::MANTISSA_DIGITS {
            let mut next = theta_now.to_vec();
            for (a, &c) in free.iter().enumerate() {
                let t = self.thetas[c];
                next[t] = (next[t] + scale * direction[a]).clamp(lower[t], upper[t]);
            }
            if score(&next, &next, &next, false).iter().all(|s| is_usable_subject_nll(s.0)) {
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
}

impl Pair {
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
    info: Vec<f64>,
    draws: usize,
    alpha: f64,
}

impl CenteredStep {
    pub(super) fn new(pairs: Vec<Pair>, alpha: f64) -> Self {
        let info = vec![0.0; pairs.len() * pairs.len()];
        Self { pairs, info, draws: 0, alpha }
    }

    /// Take this draw's `J_B` and return `J⁻¹ s_B` in μ over the pairs in `moved`, zero elsewhere,
    /// on the `J` of the earlier draws. `score` is `s_B` and `draw` the draw's information, both
    /// over all pairs, row-major.
    pub(super) fn step(
        &mut self, score: &[f64], draw: &[f64], moved: &[usize],
    ) -> Option<Vec<f64>> {
        if !score.iter().chain(draw).all(|v| v.is_finite()) {
            return None;
        }
        let m = self.pairs.len();
        let before = self.info.clone();
        self.draws += 1;
        let weight = (self.draws as f64).ppowf(-self.alpha);
        for (j, o) in self.info.iter_mut().zip(draw) {
            *j += weight * (o - *j);
        }
        let free: Vec<usize> = (0..m).filter(|&a| moved.contains(&self.pairs[a].theta)).collect();
        if free.is_empty() || self.draws == 1 {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `−log L = Σ_i (θ₀ − y_i)²/2 + Σ_i (θ₁ − 2 y_i)⁴/4`, gradients where not pinned.
    fn score(theta: &[f64], lower: &[f64], upper: &[f64], _: bool) -> Vec<DataScore> {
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
        let mut centered =
            CenteredStep::new(vec![Pair { theta: 0, eta: 0, link: MuTransform::Identity }], 0.6);
        assert!(centered.step(&[s_b], &[n / w], &[0]).is_none(), "no J from earlier draws");
        let b = centered.step(&[s_b], &[n / w], &[0]).expect("a step");
        let total = s_a / (n / s) + b[0];
        // Realised 4e-16.
        assert!((total - (4.0 - mu)).abs() < 1e-12, "{total}");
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
        let grad: Vec<f64> = (0..2)
            .map(|t| score(&theta, &lower, &upper, true).iter().map(|s| s.1[t]).sum())
            .collect();
        // Realised 2.7e-3, from about 6e2 at the start.
        assert!(grad.iter().all(|g| g.abs() < 1e-2), "{theta:?} {grad:?}");

        let mut held = ScoreStep::new(vec![0], 0.6);
        let mut theta = [0.0, 1.5];
        for _ in 0..50 {
            held.step(&mut theta, (&lower, &[2.5, 50.0]), Some(1.0), score);
        }
        assert_eq!(theta[0], 2.5);

        // Without an information, or with one of rank one over two θ, nothing is held.
        let blind = |t: &[f64], l: &[f64], u: &[f64], w: bool| -> Vec<DataScore> {
            score(t, l, u, w).into_iter().map(|(n, g, _)| (n, g, None)).collect()
        };
        let one = |t: &[f64], l: &[f64], u: &[f64], w: bool| score(t, l, u, w)[..1].to_vec();
        let mut theta = [0.0, 1.5];
        let (mut none, mut thin) = (ScoreStep::new(vec![0], 0.6), ScoreStep::new(vec![0, 1], 0.6));
        for _ in 0..3 {
            assert!(none.step(&mut theta, (&lower, &upper), Some(1.0), blind).is_empty());
            assert!(thin.step(&mut theta, (&lower, &upper), Some(1.0), one).is_empty());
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
        let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV,OCC\n");
        for (i, row) in LEVEL_NEAR_ZERO.iter().enumerate() {
            csv += &format!("{},0,.,1,100,1,1,1\n", i + 1);
            for (j, (t, y)) in [0.5, 1.0, 2.0, 4.0, 8.0, 12.0].iter().zip(row).enumerate() {
                csv += &format!("{},{t},{y},0,.,1,0,{}\n", i + 1, 1 + j / 3);
            }
        }
        let file = format!("ferx_score_step_{occasions}_{}.csv", std::process::id());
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
            saem_seed: Some(1),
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
}
