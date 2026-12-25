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
//! and `E_c` naming the θ each η shifts with, each `δ` within its θ's bounds. Where every class
//! has the same diagonal Ω, or one class's every correlated η has a θ free to move, the minimiser
//! is each θ's own mean η. Otherwise it is not:
//! beside an η whose typical value is FIX, on a bound, or no shift at all, the mean of the free
//! one at the optimum is `Ω_JN Ω_NN⁻¹ η̄_N`, not zero. A step by the own mean then converges to a
//! point that is no maximum of the likelihood, whatever the number of iterations or subjects.

use nalgebra::{DMatrix, DVector};

/// One class of subjects.
pub(crate) struct ShiftClass<'a> {
    /// Its share of the subjects (any common scale).
    pub weight: f64,
    /// Its weighted mean η; of an η whose θ another step moves, the mean that step leaves.
    pub mean: Vec<f64>,
    pub omega: &'a DMatrix<f64>,
    /// Per η the θ that shifts with it, if one may move.
    pub theta: Vec<Option<usize>>,
}

/// Per θ its step before damping, given `means`, each θ's own (weighted) mean η, `None` for one
/// that holds. `room` is how far each may move, on its mu scale: the steps are the minimiser
/// within it. Where that is `means`, or `means` cut to the room by its caller, `means` is
/// returned as it is.
pub(crate) fn joint_mu_shift(
    classes: &[ShiftClass<'_>], mut means: Vec<Option<f64>>, room: &[(f64, f64)],
) -> Vec<Option<f64>> {
    let classes: Vec<&ShiftClass> = classes.iter().filter(|c| c.weight > 0.0).collect();
    let moving: Vec<usize> = (0..means.len()).filter(|&t| means[t].is_some()).collect();
    let slot =
        |c: &ShiftClass, e: usize| c.theta[e].and_then(|t| moving.iter().position(|&m| m == t));
    let reaches = |t: usize| means[t].is_some_and(|m| m >= room[t].0 && m <= room[t].1);
    let own_mean_is_joint = classes.iter().all(|c| {
        let n = c.mean.len();
        (0..n).filter(|&a| slot(c, a).is_some()).all(|a| {
            c.omega[(a, a)] == classes[0].omega[(a, a)]
                && (0..n)
                    .filter(|&b| b != a && c.omega[(a, b)] != 0.0)
                    .all(|b| classes.len() == 1 && c.theta[b].is_some_and(|t| reaches(t)))
        })
    });
    if own_mean_is_joint {
        return means;
    }
    let room: Vec<(f64, f64)> = moving.iter().map(|&t| room[t]).collect();
    if let Some(step) = normal_equations(&classes, moving.len(), &slot)
        .and_then(|(a, g)| minimise_in_box(&a, &g, &room))
    {
        for (&t, &d) in moving.iter().zip(&step) {
            means[t] = Some(d);
        }
    }
    means
}

/// `A` and `g` of the objective `½δᵀAδ − gᵀδ` over the `q` moving θ, `slot` naming each η's.
/// `None` where an Ω is not positive definite.
fn normal_equations(
    classes: &[&ShiftClass<'_>], q: usize, slot: &dyn Fn(&ShiftClass, usize) -> Option<usize>,
) -> Option<(DMatrix<f64>, DVector<f64>)> {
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
                g[s] += c.weight * w[(i, j)] * c.mean[j];
                if let Some(r) = slot(c, j) {
                    a[(s, r)] += c.weight * w[(i, j)];
                }
            }
        }
    }
    Some((a, g))
}

/// The minimiser of `½xᵀAx − gᵀx` (`A` positive definite) with each `x` within its `room`, which
/// contains zero, by the primal active-set method: towards the free ones' minimiser up to the
/// first bound met, which then holds; at that minimiser, the held one the objective most wants
/// back inside is freed; done when none is.
fn minimise_in_box(a: &DMatrix<f64>, g: &DVector<f64>, room: &[(f64, f64)]) -> Option<Vec<f64>> {
    let q = room.len();
    let mut x = DVector::<f64>::zeros(q);
    let mut held: Vec<bool> = room.iter().map(|r| r.0 >= r.1).collect();
    // Each pass holds or frees one; the objective falls between two sets of held ones, so none
    // recurs. The cap only guards rounding, and `x` is feasible throughout.
    for _ in 0..20 * (q + 1) {
        let free: Vec<usize> = (0..q).filter(|&t| !held[t]).collect();
        let slope = a * &x - g;
        let sub = DMatrix::from_fn(free.len(), free.len(), |r, c| a[(free[r], free[c])]);
        let rhs = DVector::from_fn(free.len(), |r, _| -slope[free[r]]);
        let dir = sub.cholesky()?.solve(&rhs);
        if dir.iter().any(|d| !d.is_finite()) {
            return None;
        }
        // How far along `dir` each free one meets its bound, as a fraction.
        let (mut along, mut first) = (1.0, None);
        for (&t, &d) in free.iter().zip(dir.iter()) {
            let bound = if d > 0.0 { room[t].1 } else { room[t].0 };
            if d != 0.0 && x[t] + d != bound && (x[t] + d > bound) == (d > 0.0) {
                let f = ((bound - x[t]) / d).max(0.0);
                if f < along {
                    (along, first) = (f, Some((t, bound)));
                }
            }
        }
        for (&t, &d) in free.iter().zip(dir.iter()) {
            x[t] += along * d;
        }
        if let Some((t, bound)) = first {
            (x[t], held[t]) = (bound, true);
            continue;
        }
        let slope = a * &x - g;
        let inward = |t: usize| if x[t] <= room[t].0 { -slope[t] } else { slope[t] };
        let freed = (0..q)
            .filter(|&t| held[t] && room[t].0 < room[t].1)
            .filter(|&t| inward(t) > 1e-12 * (g[t].abs() + a[(t, t)] * x[t].abs()))
            .max_by(|&s, &t| inward(s).total_cmp(&inward(t)));
        match freed {
            Some(t) => held[t] = false,
            None => break,
        }
    }
    Some(x.iter().copied().collect())
}

#[cfg(test)]
#[path = "mu_shift_tests.rs"]
mod tests;
