//! The map of a standard normal into an interval, and the classes' probabilities.
use super::*;
use crate::stats::eta_density::{quantile::Quantile, DensityKind};
use crate::stats::special::log_normal_cdf;

const CUTS: [(f64, f64); 9] = [
    (-REACH, -6.0),
    (-6.0, -0.4),
    (-0.4, -0.4 + 1e-6),
    (-0.4, 1.3),
    (1.3, 5.0),
    (5.0, 7.0),
    (7.0, REACH),
    // Beyond where `φ(z)⁻⁴` overflows.
    (24.0, 24.5),
    (-REACH, -30.0),
];

/// Cuts that tile the line have probabilities that sum to one.
#[test]
fn the_probabilities_sum_to_one() {
    let tiles = [CUTS[0], CUTS[1], CUTS[3], CUTS[4], CUTS[5], CUTS[6]];
    let sum: f64 = tiles.iter().map(|&(a, b)| ln_mass(a, b).exp()).sum();
    assert!((sum - 1.0).abs() < 1e-15, "{sum}");
    // The far tail keeps its digits: `ln Φ(−7)`.
    assert!((ln_mass(7.0, REACH) - log_normal_cdf(-7.0)).abs() < 1e-12);
}

/// Out to `x = ±8` the score stays in its interval, rises, and has the slope `P·φ(x)/φ(z)` in
/// `x` and the implicit function's in the bounds.
#[test]
fn a_score_stays_in_its_interval_with_the_maps_slopes() {
    let dual = |v: f64, k: usize, p: usize| DualT::<1, f64> { v, g: [f64::from(u8::from(k == p))] };
    let phi = |z: f64| (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt();
    for (a, b) in CUTS {
        let mass = ln_mass(a, b).exp();
        let mut last = a;
        for i in 0..=32 {
            let x = -8.0 + 0.5 * f64::from(i);
            let z = interval_score(&[x, a, b]);
            let slack = 1e-13 * z.abs().max(1.0);
            assert!(z >= last - slack && z <= b + slack, "({a}, {b}) at {x}: {z} after {last}");
            last = z;
            let share = crate::stats::special::pnorm;
            let want = [mass * phi(x), share(-x) * phi(a), share(x) * phi(b)].map(|v| v / phi(z));
            for (k, want) in want.into_iter().enumerate() {
                let g = interval_score(&[dual(x, 0, k), dual(a, 1, k), dual(b, 2, k)]).g[0];
                // A slope read off a mass of 4e-7 has lost seven digits; one that is a small
                // rest of `φ/φ` keeps that term's last digit.
                let tol = if b - a < 1e-3 { 1e-7 } else { 1e-9 };
                let last = 4.0 * f64::EPSILON * phi(a).max(phi(b)) / phi(z);
                assert!(
                    (g - want).abs() < tol * want.abs() + last,
                    "({a}, {b}) at {x}, {k}: {g} {want}"
                );
            }
        }
    }
}

/// One interval is the truncated normal density's own map.
#[test]
fn an_interval_is_the_truncated_normal_quantile() {
    let q = Quantile { kind: DensityKind::Normal, lo: true, hi: true, t_score: false };
    let w = 0.3_f64;
    for (a, b) in [(-1.2, 0.4), (-0.3, 2.0)] {
        for x in [-3.0, -0.5, 0.0, 1.1, 3.0] {
            let (own, theirs) =
                (w * interval_score(&[x, a, b]), q.value(&[x, w * w, a * w, b * w]));
            assert!((own - theirs).abs() < 1e-14, "{x} in ({a}, {b}): {own} {theirs}");
        }
    }
    // Uncut, it is the score itself, bit for bit.
    assert_eq!(interval_score(&[1.234, -REACH, REACH]), 1.234);
}
