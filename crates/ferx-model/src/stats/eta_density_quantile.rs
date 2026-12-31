//! A random effect as a function of a standard normal: `η = Q(Φ(z); ω, shapes)`, the
//! probability integral transform (Nelson et al. 2006, *J. Comput. Graph. Stat.* 15:39;
//! Liu and Yu 2008), over [`PkNum`]. With `z ~ N(0, 1)` the prior has no edge and no kink
//! whatever the kind, and `ω`, the shapes and a truncation's bounds act through `η`.
//!
//! `Q` is written on both tail masses, `p = Φ(z)` and `q = Φ(−z)`: `1 − p` has no digits left
//! beyond `z ≈ 8`. A kind without a closed `Q` takes the root of its CDF ([`quantile_root`], a
//! [`HostFn`]) and three Newton steps over `T`, whose jets are those of the implicit function
//! `∂Q/∂ψ = −(∂F/∂ψ)/f`, as [`super::kinds`]' implied shapes do.

use super::{kinds, DensityKind, DomainMap};
use crate::sens::num::{BranchCmp as B, HostFn, JetFn, PkNum};

/// Which quantile function: the kind, which truncation bounds the arguments end with, and
/// whether the score is a Student-t's (a t copula's margin), whose ν is then the last argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Quantile {
    pub(crate) kind: DensityKind,
    pub(crate) lo: bool,
    pub(crate) hi: bool,
    pub(crate) t_score: bool,
}

impl Quantile {
    /// `z, ω, shapes…, [lo], [hi], [ν]`.
    pub(crate) fn arity(self) -> usize {
        2 + self.kind.shapes().len()
            + usize::from(self.lo)
            + usize::from(self.hi)
            + usize::from(self.t_score)
    }

    /// The random effect at score `args[0]`; `NaN` where the parameters admit no distribution.
    pub(crate) fn value<T: PkNum>(self, args: &[T]) -> T {
        self.parts(args).map_or_else(|| T::from_f64(f64::NAN), |(x, _)| x)
    }

    /// The effect at `args`, and its distances `x − lo` and `hi − x` to a truncation's bounds,
    /// each positive and to full relative precision however close the effect is to the bound.
    pub(crate) fn value_and_gaps<T: PkNum>(self, args: &[T]) -> (T, [Option<T>; 2]) {
        let nan = T::from_f64(f64::NAN);
        let Some((x, bounds)) = self.parts(args) else {
            return (nan, [self.lo.then_some(nan), self.hi.then_some(nan)]);
        };
        let (w, s) = (args[1], &args[2..2 + self.kind.shapes().len()]);
        let gap = |side: usize| {
            bounds[side].map(|(b, mass)| {
                let inward = T::from_f64(if side == 0 { 1.0 } else { -1.0 });
                gap(self.kind, b, inward, mass, x, w, s)
            })
        };
        (x, [gap(0), gap(1)])
    }

    /// The effect, and for each bound its value and the probability mass between it and the
    /// effect.
    #[allow(clippy::type_complexity)]
    fn parts<T: PkNum>(self, args: &[T]) -> Option<(T, [Option<(T, T)>; 2])> {
        let c = T::from_f64;
        let (z, w) = (args[0], args[1]);
        let (s, tail) = args[2..].split_at(self.kind.shapes().len());
        let mut tail = tail.iter().copied();
        let lo = self.lo.then(|| tail.next()).flatten();
        let hi = self.hi.then(|| tail.next()).flatten();
        let phi = |z: T| z.jet_unary(JetFn::Pnorm);
        let score = match self.t_score.then(|| tail.next()).flatten() {
            Some(nu) => {
                let t = |z| kinds::eta_cdf(DensityKind::StudentT, z, c(1.0), &[nu]);
                t(z).zip(t(-z)).map(|(p, q)| [p, q])
            }
            None => Some([phi(z), phi(-z)]),
        };
        // A truncation takes the share of the mass between its bounds.
        let cdf = |b: Option<T>, open: f64| match b {
            Some(b) => kinds::eta_cdf(self.kind, b, w, s),
            None => Some(c(open)),
        };
        let (Some([p, q]), Some(below), Some(upto)) = (score, cdf(lo, 0.0), cdf(hi, 1.0)) else {
            return None;
        };
        if !(self.lo || self.hi) {
            return Some((of_tails(self.kind, p, q, w, s), [None, None]));
        }
        let mass = upto - below;
        let x = of_tails(self.kind, below + p * mass, (c(1.0) - upto) + q * mass, w, s);
        Some((x, [lo.map(|b| (b, p * mass)), hi.map(|b| (b, q * mass))]))
    }
}

/// The distance from the bound `b` to the effect `x`, `mass` of the density lying between them.
/// Subtracting keeps `ε·|b|/d` of relative precision. That is enough down to `d = 10⁻³ ℓ`, `ℓ`
/// the length the density varies over: its SD, and on `(0, ∞)` also `b`, the distance to the
/// edge where it may be singular. Closer in, `d` is the root of `d·f̄ = mass`, `f̄` the
/// two-point Gauss mean of the density over the interval (error `(d/ℓ)⁴`), by fixed point from
/// `mass / f(b)`.
fn gap<T: PkNum>(kind: DensityKind, b: T, inward: T, mass: T, x: T, w: T, s: &[T]) -> T {
    let c = T::from_f64;
    let direct = inward * (x - b);
    let pdf = |t: T| kinds::eta_log_pdf(kind, b + inward * t, w, s).exp();
    let at_bound = pdf(c(0.0));
    // A bound on the density's own edge, where it is zero or unbounded, has no such root.
    let usable = at_bound.br_cmp(B::Gt, c(0.0)) && at_bound.br_cmp(B::Lt, c(f64::MAX));
    let sd = w.sqrt();
    let length = if kind.map() == DomainMap::Exp && b.br_cmp(B::Lt, sd) { b } else { sd };
    if direct.br_cmp(B::Gt, c(1e-3) * length) || !usable {
        return direct;
    }
    let node = 0.5 / 3f64.sqrt();
    let mut d = mass / at_bound;
    for _ in 0..4 {
        d = mass / ((pdf(d * c(0.5 - node)) + pdf(d * c(0.5 + node))) * c(0.5));
    }
    d
}

/// `Q` at `P(η ≤ x) = p`, `P(η > x) = q`.
pub(super) fn of_tails<T: PkNum>(kind: DensityKind, p: T, q: T, w: T, s: &[T]) -> T {
    use DensityKind as K;
    let c = T::from_f64;
    let two = c(2.0);
    let below = p.br_cmp(B::Lt, q);
    // An odd function of the score, from the smaller tail.
    let odd = |half: &dyn Fn(T) -> T| if below { -half(p) } else { half(q) };
    // `ln q`, exact where `q → 1`, and `ln p`, exact where `p → 1`.
    let ln_q = || if below { kinds::ln1p_g(-p) } else { q.ln() };
    let ln_p = || if below { p.ln() } else { kinds::ln1p_g(-q) };
    match kind {
        K::Normal => odd(&|m| -w.sqrt() * m.jet_unary(JetFn::NormInvCdf)),
        K::Laplace => odd(&|m| -(w * c(0.5)).sqrt() * (two * m).ln()),
        K::SymTriangular => odd(&|m| (c(6.0) * w).sqrt() * (c(1.0) - (two * m).sqrt())),
        K::Uniform => (c(3.0) * w).sqrt() * (p - q),
        K::Arcsine => (two * w).sqrt() * (c(std::f64::consts::FRAC_PI_2) * (p - q)).sin(),
        K::LogUniform => (s[0].ln() + p * (s[1].ln() - s[0].ln())).exp(),
        K::Pareto => {
            let a = c(1.0) + (c(1.0) + c(1.0) / w).sqrt();
            (((a - c(1.0)) / a).ln() - ln_q() / a).exp()
        }
        K::GeneralizedPareto => {
            let xi = (c(1.0) - c(1.0) / w) * c(0.5);
            (c(1.0) - xi) * kinds::expm1_over(-ln_q(), xi)
        }
        K::Logistic => {
            let sc = (c(3.0) * w).sqrt() * c(1.0 / std::f64::consts::PI);
            odd(&|m| sc * (kinds::ln1p_g(-m) - m.ln()))
        }
        K::Gumbel => {
            let beta = (c(6.0) * w).sqrt() * c(1.0 / std::f64::consts::PI);
            -beta * ((-ln_p()).ln() + c(kinds::EULER_GAMMA))
        }
        K::GeneralizedExtremeValue => {
            let (vr, m1) = kinds::gev_moments(s[0]);
            (w / vr).sqrt() * (kinds::expm1_over(-(-ln_p()).ln(), s[0]) - m1)
        }
        // A symmetric kind's upper half is its lower one mirrored: `F − p` near `p = 1` has
        // none of the digits the tail `q` carries.
        _ if kind.symmetric() && q.br_cmp(B::Lt, p) => -of_tails(kind, q, p, w, s),
        _ => {
            let mut at = vec![c(kind as u8 as f64), p, q, w];
            at.extend_from_slice(s);
            let mut x = T::host(HostFn::DensityQuantile, &at)[0];
            if !kinds::finite(x) {
                return c(f64::NAN);
            }
            for _ in 0..3 {
                let Some(f) = kinds::eta_cdf(kind, x, w, s) else { return c(f64::NAN) };
                x = x - (f - p) / kinds::eta_log_pdf(kind, x, w, s).exp();
            }
            x
        }
    }
}

/// `x` with `F(x) = p`, on a symmetric kind from the smaller tail: the root behind
/// [`Quantile::value`]. `args = [kind, p, q, ω, shapes…]`.
pub(crate) fn quantile_root(args: &[f64]) -> f64 {
    let kind = DensityKind::ALL.into_iter().find(|&k| k as u8 as f64 == args[0]);
    let (p, q, w, s) = (args[1], args[2], args[3], &args[4..]);
    match kind {
        Some(kind) if p > 0.0 && q > 0.0 && w > 0.0 => {
            if kind.symmetric() && q < p {
                -super::margin_quantile(kind, q, w, s)
            } else {
                super::margin_quantile(kind, p, w, s)
            }
        }
        _ => f64::NAN,
    }
}

#[cfg(test)]
#[path = "eta_density_quantile_tests.rs"]
mod tests;
