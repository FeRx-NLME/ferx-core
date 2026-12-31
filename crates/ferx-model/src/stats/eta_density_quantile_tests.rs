use super::*;
use crate::sens::jet::DualT;
use crate::stats::special::normal_cdf;

/// Every kind with a CDF, at an `(ω, shapes)` inside its domain.
fn kinds_at() -> Vec<(DensityKind, f64, Vec<f64>)> {
    use DensityKind::*;
    vec![
        (Normal, 0.3, vec![]),
        (StudentT, 0.3, vec![5.0]),
        (Logistic, 0.3, vec![]),
        (Laplace, 0.3, vec![]),
        (Cauchy, 0.3, vec![]),
        (Gumbel, 0.3, vec![]),
        (NormalInverseGaussian, 0.3, vec![1.5, 0.3]),
        (PGeneralizedGaussian, 0.3, vec![1.2]),
        (PGeneralizedGaussian, 0.3, vec![3.0]),
        (GeneralizedExtremeValue, 0.3, vec![0.2]),
        (GeneralizedExtremeValue, 0.3, vec![-0.2]),
        (Arcsine, 0.3, vec![]),
        (Uniform, 0.3, vec![]),
        (Biweight, 0.3, vec![]),
        (Triweight, 0.3, vec![]),
        (Epanechnikov, 0.3, vec![]),
        (Cosine, 0.3, vec![]),
        (Semicircle, 0.3, vec![]),
        (SymTriangular, 0.3, vec![]),
        (Gamma, 0.3, vec![]),
        (InvGamma, 0.3, vec![]),
        (LogNormalMean, 0.3, vec![]),
        (Exponential, 1.0, vec![]),
        (Erlang, 1.0, vec![2.5]),
        (Chi, 0.3, vec![]),
        (Weibull, 0.3, vec![]),
        (Frechet, 0.3, vec![]),
        (InverseGaussian, 0.3, vec![]),
        (BetaPrime, 0.3, vec![]),
        (NoncentralChiSq, 0.3, vec![2.0]),
        (Pareto, 0.3, vec![]),
        (GeneralizedPareto, 0.3, vec![]),
        (GeneralizedPareto, 1.7, vec![]),
        (LogUniform, 1.0, vec![0.5, 2.0]),
        (Beta, 0.03, vec![0.4]),
        (LogitNormal, 0.3, vec![0.4]),
    ]
}

fn plain(kind: DensityKind) -> Quantile {
    Quantile { kind, lo: false, hi: false, t_score: false }
}

/// `F(Q(Φ(z))) = Φ(z)`, both tails: the map carries the standard normal to the density.
#[test]
fn the_quantile_inverts_the_cdf_of_every_kind() {
    for (kind, w, s) in kinds_at() {
        for z in [-3.0, -1.1, -0.2, 0.0, 0.3, 1.4, 3.0] {
            let args = [&[z, w], &s[..]].concat();
            let x = plain(kind).value(&args);
            let f = kinds::eta_cdf(kind, x, w, &s).expect("a CDF");
            let gap = (f - normal_cdf(z)).abs();
            assert!(gap <= 2e-13, "{kind:?} at {z}: {x}, off by {gap:e}");
        }
    }
}

/// The dual's first and second derivatives in every argument, against differences of the value
/// and of the first derivative.
///
/// Mutation: the Newton steps left out give zero derivatives of every kind without a closed `Q`.
#[test]
fn the_quantile_differentiates_in_score_variance_shapes_and_bounds() {
    type D = DualT<1, DualT<1, f64>>;
    let mut cases: Vec<(Quantile, Vec<f64>)> =
        kinds_at().into_iter().map(|(k, w, s)| (plain(k), [&[w], &s[..]].concat())).collect();
    let trunc = |kind, lo, hi| Quantile { kind, lo, hi, t_score: false };
    cases.push((trunc(DensityKind::Laplace, true, true), vec![0.3, -0.4, 0.9]));
    cases.push((trunc(DensityKind::Uniform, true, false), vec![0.3, -0.4]));
    cases.push((trunc(DensityKind::Pareto, false, true), vec![0.3, 3.0]));
    cases.push((Quantile { t_score: true, ..plain(DensityKind::Uniform) }, vec![0.3, 6.0]));
    cases.push((Quantile { t_score: true, ..plain(DensityKind::Gamma) }, vec![0.3, 6.0]));
    // The NIG's CDF is a 2300-point sum at each of the root's 200 bisections.
    let slow = |q: &Quantile| q.kind == DensityKind::NormalInverseGaussian;
    for (q, tail) in cases.into_iter().filter(|(q, _)| !slow(q)) {
        for z in [-1.3, 0.45, 1.9] {
            let args = [&[z], &tail[..]].concat();
            assert_eq!(args.len(), q.arity());
            for k in 0..args.len() {
                let at = |v: f64| -> D {
                    let args: Vec<D> = (0..args.len())
                        .map(|i| {
                            let one = f64::from(u8::from(i == k));
                            let v = if i == k { v } else { args[i] };
                            D { v: DualT { v, g: [one] }, g: [DualT { v: one, g: [0.0] }] }
                        })
                        .collect();
                    q.value(&args)
                };
                let h = 1e-4 * args[k].abs().max(0.1);
                let here = at(args[k]);
                let five = |f: &dyn Fn(f64) -> f64| {
                    (8.0 * (f(h) - f(-h)) - (f(2.0 * h) - f(-2.0 * h))) / (12.0 * h)
                };
                let d1 = five(&|e| at(args[k] + e).v.v);
                let d2 = five(&|e| at(args[k] + e).v.g[0]);
                let scale = 1.0 + here.v.v.abs() + d1.abs() + d2.abs();
                let gaps = [(here.v.g[0] - d1).abs(), (here.g[0].g[0] - d2).abs()];
                assert!(
                    gaps.iter().all(|g| *g <= 1e-7 * scale),
                    "{q:?} at {args:?}, argument {k}: {gaps:?}"
                );
            }
        }
    }
}

/// The exponential tails keep their digits where `1 − Φ(z)` has none.
#[test]
fn both_tails_are_resolved_far_out() {
    for kind in [DensityKind::Laplace, DensityKind::Pareto, DensityKind::GeneralizedPareto] {
        let at = |z: f64| plain(kind).value(&[z, 1.3]);
        let slope = |z: f64| (at(z + 0.01) - at(z - 0.01)) / 0.02;
        assert!(slope(12.0) > slope(9.0) && slope(12.0).is_finite(), "{kind:?}");
    }
}

/// A wide gamma's lower tail lies far below any fixed bracket of its root.
#[test]
fn the_lower_tail_of_a_wide_gamma_is_found() {
    let w = 5.0;
    let x = plain(DensityKind::Gamma).value(&[-4.0, w]);
    assert!(x > 0.0 && x < 1e-12, "{x:e}");
    let f = kinds::eta_cdf(DensityKind::Gamma, x, w, &[]).expect("a CDF");
    assert!((f / normal_cdf(-4.0) - 1.0).abs() < 1e-10, "{x:e}: {f:e}");
}

/// The distance to a bound beside a density's singular edge: it holds the mass it should, both
/// where it is far longer than the bound's own distance to the edge and far shorter.
#[test]
fn a_gap_beside_a_singular_edge_holds_its_mass() {
    let (w, lo) = (2.0, 1e-5);
    let q = Quantile { kind: DensityKind::Gamma, lo: true, hi: false, t_score: false };
    let cdf = |x: f64| kinds::eta_cdf(DensityKind::Gamma, x, w, &[]).expect("a CDF");
    for z in [-6.0, -3.0, -2.0] {
        let (_, gaps) = q.value_and_gaps(&[z, w, lo]);
        let d = gaps[0].expect("a lower bound");
        let mass = normal_cdf(z) * (1.0 - cdf(lo));
        let off = (cdf(lo + d) - cdf(lo)) / mass - 1.0;
        assert!(off.abs() < 1e-8, "z = {z}: d = {d:e}, mass off by {off:e}");
    }
}
