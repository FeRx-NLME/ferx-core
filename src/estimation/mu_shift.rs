//! The closed-form M-step of typical values that shift with their random effect
//! (`g(P) = g(θ) + η`), jointly under a correlated Ω: SAEM's and IMP/IMPMAP's, with and without
//! a `[mixture]`.
//!
//! Given the individual parameters the θ enter the complete-data likelihood through the prior
//! alone, so their steps `δ` minimise
//!
//! ```text
//! Σ_c R_c · (η̄_c − E_c δ)ᵀ Ω_c⁻¹ (η̄_c − E_c δ)
//! ```
//!
//! over the classes `c` (one without a mixture), with `R_c` the class's weight, `η̄_c` its mean η
//! and `E_c` naming the θ each η shifts with. Where Ω is diagonal, or one class's every
//! correlated η has a θ free to move, the minimiser is each θ's own mean η. Otherwise it is not:
//! beside an η whose typical value is FIX, on a bound, or no shift at all, the mean of the free
//! one at the optimum is `Ω_JN Ω_NN⁻¹ η̄_N`, not zero. A step by the own mean then converges to a
//! point that is no maximum of the likelihood, whatever the number of iterations or subjects.

use nalgebra::{DMatrix, DVector};

/// One class of subjects.
pub(crate) struct ShiftClass<'a> {
    /// Its share of the subjects (any common scale).
    pub weight: f64,
    /// Its weighted mean η.
    pub mean: Vec<f64>,
    pub omega: &'a DMatrix<f64>,
    /// Per η the θ that shifts with it, if one may move.
    pub theta: Vec<Option<usize>>,
}

/// Per θ its step before damping, given `means`, each θ's own (weighted) mean η, `None` for one
/// that holds. `room` is how far each may move, on its mu scale, and `gamma` the damping its
/// caller applies: a θ whose damped step leaves its room stops there, and the others then step
/// given that. Where `means` is the minimiser it is returned as it is.
pub(crate) fn joint_mu_shift(
    classes: &[ShiftClass<'_>], means: Vec<Option<f64>>, gamma: f64, room: &[(f64, f64)],
) -> Vec<Option<f64>> {
    let classes: Vec<&ShiftClass> = classes.iter().filter(|c| c.weight > 0.0).collect();
    let mut stopped: Vec<Option<f64>> = vec![None; means.len()];
    let mut out = means;
    loop {
        let free: Vec<usize> =
            (0..out.len()).filter(|&t| out[t].is_some() && stopped[t].is_none()).collect();
        let slot =
            |c: &ShiftClass, e: usize| c.theta[e].and_then(|t| free.iter().position(|&f| f == t));
        let coupled = classes.iter().any(|c| {
            let n = c.mean.len();
            (0..n).filter(|&a| slot(c, a).is_some()).any(|a| {
                (0..n).any(|b| {
                    b != a && c.omega[(a, b)] != 0.0 && (classes.len() > 1 || slot(c, b).is_none())
                })
            })
        });
        if coupled {
            let Some(step) = solve(&classes, free.len(), &slot, &stopped) else { return out };
            for (&t, &d) in free.iter().zip(step.iter()) {
                out[t] = Some(d);
            }
        }
        let mut any = false;
        for &t in &free {
            let step = gamma * out[t].unwrap_or(0.0);
            let (lo, hi) = room[t];
            if step < lo || step > hi {
                stopped[t] = Some(step.max(lo).min(hi));
                any = true;
            }
        }
        if !any {
            return out;
        }
    }
}

/// The minimiser over the `q` free θ, `slot` naming each η's, with the `stopped` ones where they
/// stopped. `None` where an Ω or the system is singular.
fn solve(
    classes: &[&ShiftClass<'_>], q: usize, slot: &dyn Fn(&ShiftClass, usize) -> Option<usize>,
    stopped: &[Option<f64>],
) -> Option<DVector<f64>> {
    let (mut a, mut g) = (DMatrix::<f64>::zeros(q, q), DVector::<f64>::zeros(q));
    for c in classes {
        let n = c.mean.len();
        let mut omega = c.omega.clone();
        // An η without variance is zero and correlates with nothing.
        for e in (0..n).filter(|&e| c.omega[(e, e)] == 0.0) {
            omega[(e, e)] = 1.0;
        }
        let w = omega.cholesky()?.inverse();
        for i in 0..n {
            let Some(s) = slot(c, i) else { continue };
            for j in 0..n {
                let at = c.theta[j].and_then(|t| stopped[t]).unwrap_or(0.0);
                g[s] += c.weight * w[(i, j)] * (c.mean[j] - at);
                if let Some(r) = slot(c, j) {
                    a[(s, r)] += c.weight * w[(i, j)];
                }
            }
        }
    }
    let step = a.cholesky()?.solve(&g);
    step.iter().all(|x| x.is_finite()).then_some(step)
}

#[cfg(test)]
#[path = "mu_shift_tests.rs"]
mod tests;
