//! The kernel `nuts`: the No-U-Turn sampler (Hoffman & Gelman 2014) with multinomial sampling of
//! the orbit and the generalised turn criterion (Betancourt, arXiv 1701.02434), as Stan's
//! `base_nuts.hpp` arranges them. Coordinates, metric and step are hmc's
//! ([`crate::estimation::saem_hmc`]): `z = mode + L·x`, the identity metric in `x`, and the step
//! of [`Trajectory::unit_normal`] drawn within ±20 %. Only the orbit's length is found anew at
//! each transition, so nothing is adapted. Stan's own limits: ten doublings, and a step of the
//! orbit diverges once its energy is 1000 above the start's.

use crate::estimation::saem_hmc::{Chain, Target, Trajectory};
use ferx_model::dist::StandardNormal;
use ferx_model::math::PortableMath;
use nalgebra::{DMatrix, DVector};
use rand::{Rng, RngExt};

const DOUBLINGS: u32 = 10;
const DIVERGED: f64 = 1000.0;

/// An end of the orbit: place, momentum and the gradient there.
struct End {
    z: DVector<f64>,
    p: DVector<f64>,
    g: Vec<f64>,
}

/// A stretch of the orbit in the order it was built: the momenta at its two ends and their sum,
/// its log weight, and the state drawn from it.
struct Stretch {
    first: DVector<f64>,
    last: DVector<f64>,
    sum: DVector<f64>,
    weight: f64,
    draw: Chain,
}

/// Whether the orbit still opens up: neither `a` with `b` after it, nor either of them with the
/// other's nearest point, turns back. `a` and `b` are the momenta at their ends and their sums.
fn goes_on(a: [&DVector<f64>; 3], b: [&DVector<f64>; 3]) -> bool {
    let open = |x: &DVector<f64>, y: &DVector<f64>, sum: DVector<f64>| {
        x.dot(&sum) > 0.0 && y.dot(&sum) > 0.0
    };
    open(a[0], b[1], a[2] + b[2]) && open(a[0], b[0], a[2] + b[0]) && open(a[1], b[1], b[2] + a[1])
}

fn log_sum_exp(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).pexp().pln_1p()
}

struct Orbit<'a, 't> {
    l: &'a DMatrix<f64>,
    target: &'a Target<'t>,
    energy: f64,
}

impl Orbit<'_, '_> {
    /// `2^depth` leapfrog steps of `step` on from `end`; `None` once a step diverges or a part
    /// turns back, and then nothing of it is drawn.
    fn build(&self, depth: u32, end: &mut End, step: f64, rng: &mut impl Rng) -> Option<Stretch> {
        if depth == 0 {
            let pull = |g: &[f64]| self.l.tr_mul(&DVector::from_column_slice(g)) * (0.5 * step);
            end.p -= pull(&end.g);
            end.z += self.l * &end.p * step;
            let at = self.target.nll_gradient(end.z.as_slice(), None)?;
            end.p -= pull(&at.gradient);
            end.g.clone_from(&at.gradient);
            let weight = self.energy - at.nll - 0.5 * end.p.norm_squared();
            // A NaN is no `>`, so it diverges.
            let p = (weight > -DIVERGED).then(|| end.p.clone())?;
            let z = end.z.as_slice().to_vec();
            let draw = Chain { z, nll: at.nll, at: Some((at.gradient, at.solve)) };
            return Some(Stretch { first: p.clone(), last: p.clone(), sum: p, weight, draw });
        }
        let a = self.build(depth - 1, end, step, rng)?;
        let b = self.build(depth - 1, end, step, rng)?;
        let weight = log_sum_exp(a.weight, b.weight);
        let draw = if rng.random::<f64>() < (b.weight - weight).pexp() { b.draw } else { a.draw };
        goes_on([&a.first, &a.last, &a.sum], [&b.first, &b.last, &b.sum]).then(|| Stretch {
            first: a.first,
            last: b.last,
            sum: a.sum + b.sum,
            weight,
            draw,
        })
    }
}

/// One transition; whether it moved. `None` where the engine has no gradient at the chain's state.
pub(crate) fn nuts(
    chain: &mut Chain, l: &DMatrix<f64>, target: &Target<'_>, rng: &mut impl Rng,
) -> Option<bool> {
    let d = chain.z.len();
    let (gradient, solve) = match chain.at.take() {
        Some(kept) => kept,
        None => {
            let at = target.nll_gradient(&chain.z, None)?;
            chain.nll = at.nll;
            (at.gradient, at.solve)
        }
    };
    let step = Trajectory::unit_normal(d).step * rng.random_range(0.8..1.2);
    let p = DVector::from_fn(d, |_, _| rng.sample::<f64, _>(StandardNormal));
    let orbit = Orbit { l, target, energy: chain.nll + 0.5 * p.norm_squared() };
    let z = DVector::from_column_slice(&chain.z);
    // Backward and forward.
    let mut ends = [
        End { z: z.clone(), p: p.clone(), g: gradient.clone() },
        End { z, p: p.clone(), g: gradient.clone() },
    ];
    chain.at = Some((gradient, solve));
    let (mut sum, mut weight, mut moved) = (p, 0.0, false);
    for depth in 0..DOUBLINGS {
        let side = usize::from(rng.random::<bool>());
        let (far, near) = (ends[1 - side].p.clone(), ends[side].p.clone());
        let towards = if side == 1 { step } else { -step };
        let Some(new) = orbit.build(depth, &mut ends[side], towards, rng) else { break };
        // Biased to the new half (Betancourt, appendix A.3.2).
        if rng.random::<f64>() < (new.weight - weight).pexp() {
            *chain = new.draw;
            moved = true;
        }
        weight = log_sum_exp(weight, new.weight);
        let open = goes_on([&far, &near, &sum], [&new.first, &new.last, &new.sum]);
        sum += new.sum;
        if !open {
            break;
        }
    }
    Some(moved)
}
