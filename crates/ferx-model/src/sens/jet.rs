//! Forward jets over a base number type: [`DualT`] (first order, `N` directions, nested for
//! second order). Over the recording type they are the likelihood kernel's local derivatives
//! (`∂V/∂f`, the inner Hessian), recorded into its plan.
#![allow(clippy::needless_range_loop, clippy::suspicious_arithmetic_impl)]

use super::num::PkNum;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// First-order forward dual in `N` directions over a base `B` (value and tangents are
/// `B`). With `B` the recording type, its tangents are recorded expressions.
#[derive(Clone, Copy, Debug)]
pub struct DualT<const N: usize, B: Copy> {
    pub v: B,
    pub g: [B; N],
}

impl<const N: usize, B: PkNum> DualT<N, B> {
    /// Whether this width's arithmetic runs out of line ([`crate::sens::num::outlined`]).
    const WIDE: bool = crate::sens::num::outlined(N, std::mem::size_of::<Self>());
    #[inline]
    pub fn constant(v: f64) -> Self {
        DualT { v: B::from_f64(v), g: [B::from_f64(0.0); N] }
    }
    #[inline]
    fn chain(self, hv: B, d: B) -> Self {
        if Self::WIDE {
            self.chain_wide(hv, d)
        } else {
            self.chain_body(hv, d)
        }
    }
    /// [`Self::chain`]'s body out of line ([`Self::WIDE`]).
    #[inline(never)]
    fn chain_wide(self, hv: B, d: B) -> Self {
        self.chain_body(hv, d)
    }
    #[inline]
    fn chain_body(self, hv: B, d: B) -> Self {
        let mut g = self.g;
        for k in 0..N {
            g[k] = d * self.g[k];
        }
        DualT { v: hv, g }
    }
}

impl<const N: usize, B: PkNum> Add for DualT<N, B> {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        if Self::WIDE {
            self.add_wide(o)
        } else {
            self.add_body(o)
        }
    }
}

impl<const N: usize, B: PkNum> DualT<N, B> {
    #[inline]
    fn add_body(self, o: Self) -> Self {
        let mut g = self.g;
        for k in 0..N {
            g[k] = self.g[k] + o.g[k];
        }
        DualT { v: self.v + o.v, g }
    }
    /// [`Self::add_body`] out of line ([`Self::WIDE`]).
    #[inline(never)]
    fn add_wide(self, o: Self) -> Self {
        self.add_body(o)
    }
}
impl<const N: usize, B: PkNum> Sub for DualT<N, B> {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        if Self::WIDE {
            self.sub_wide(o)
        } else {
            self.sub_body(o)
        }
    }
}

impl<const N: usize, B: PkNum> DualT<N, B> {
    #[inline]
    fn sub_body(self, o: Self) -> Self {
        let mut g = self.g;
        for k in 0..N {
            g[k] = self.g[k] - o.g[k];
        }
        DualT { v: self.v - o.v, g }
    }
    /// [`Self::sub_body`] out of line ([`Self::WIDE`]).
    #[inline(never)]
    fn sub_wide(self, o: Self) -> Self {
        self.sub_body(o)
    }
}
impl<const N: usize, B: PkNum> Mul for DualT<N, B> {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        if Self::WIDE {
            self.mul_wide(o)
        } else {
            self.mul_body(o)
        }
    }
}

impl<const N: usize, B: PkNum> DualT<N, B> {
    #[inline]
    fn mul_body(self, o: Self) -> Self {
        let mut g = self.g;
        for k in 0..N {
            g[k] = self.g[k] * o.v + self.v * o.g[k];
        }
        DualT { v: self.v * o.v, g }
    }
    /// [`Self::mul_body`] out of line ([`Self::WIDE`]).
    #[inline(never)]
    fn mul_wide(self, o: Self) -> Self {
        self.mul_body(o)
    }
}
impl<const N: usize, B: PkNum> Div for DualT<N, B> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        if Self::WIDE {
            self.div_wide(o)
        } else {
            self.div_body(o)
        }
    }
}

impl<const N: usize, B: PkNum> DualT<N, B> {
    #[inline]
    fn div_body(self, o: Self) -> Self {
        let inv = B::from_f64(1.0) / o.v;
        let q = self.v * inv;
        let mut g = self.g;
        for k in 0..N {
            g[k] = (self.g[k] - q * o.g[k]) * inv;
        }
        DualT { v: q, g }
    }
    /// [`Self::div_body`] out of line ([`Self::WIDE`]).
    #[inline(never)]
    fn div_wide(self, o: Self) -> Self {
        self.div_body(o)
    }
}
impl<const N: usize, B: PkNum> Neg for DualT<N, B> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        if Self::WIDE {
            self.neg_wide()
        } else {
            self.neg_body()
        }
    }
}

impl<const N: usize, B: PkNum> DualT<N, B> {
    #[inline]
    fn neg_body(self) -> Self {
        let mut g = self.g;
        for k in 0..N {
            g[k] = -self.g[k];
        }
        DualT { v: -self.v, g }
    }
    /// [`Self::neg_body`] out of line ([`Self::WIDE`]).
    #[inline(never)]
    fn neg_wide(self) -> Self {
        self.neg_body()
    }
}

impl<const N: usize, B: PkNum> crate::sens::num::RecHooks for DualT<N, B> {
    // A nested dual over a recording has no `ode_segment` (the segment's sensitivities would
    // be the recorder's to record, not a dual's to carry): nothing integrates one, and the
    // driver's entry points assert it.
    const ODE_DRIVER_OK: bool = !B::RECORDS_BRANCHES;
    #[cfg(feature = "markov")]
    fn note_declined() {
        B::note_declined();
    }
    fn note_point_decline(why: &str) {
        B::note_point_decline(why);
    }
    fn floor_c(self) -> Self {
        DualT { v: self.v.floor_c(), g: [B::from_f64(0.0); N] }
    }
    fn ceil_c(self) -> Self {
        DualT { v: self.v.ceil_c(), g: [B::from_f64(0.0); N] }
    }
    fn round_c(self) -> Self {
        DualT { v: self.v.round_c(), g: [B::from_f64(0.0); N] }
    }
    fn span_value(self) -> f64 {
        self.v.span_value()
    }
    fn br_value(self) -> f64 {
        self.v.br_value()
    }
    fn value_read_refused(self) -> f64 {
        self.v.value_read_refused()
    }
    fn magnitude_hint(self) -> f64 {
        self.v.magnitude_hint()
    }
    fn abs_hint(self) -> f64 {
        self.v.abs_hint()
    }
    fn probe_value(self) -> f64 {
        self.v.probe_value()
    }
}

impl<const N: usize, B: crate::sens::num::NonRecording> crate::sens::num::NonRecording
    for DualT<N, B>
{
    #[inline]
    fn val(self) -> f64 {
        self.v.val()
    }
}

impl<const N: usize, B: PkNum> PkNum for DualT<N, B> {
    const SECOND_ORDER: bool = false;
    const JET_ORDER: usize = B::JET_ORDER + 1;
    fn ln_orthant(
        structure: crate::stats::orthant::Structure, m: usize, x: &[Self], along: &[Vec<Self>],
    ) -> Self {
        crate::stats::orthant::dual(structure, m, x, along)
    }
    fn ln_cdf(self) -> [Self; 3] {
        let [l, h, a] = self.v.ln_cdf();
        let ha = h * a;
        let rise = B::from_f64(1.0) - ha;
        [self.chain(l, h), self.chain(h, B::from_f64(0.0) - ha), self.chain(a, rise)]
    }
    fn by_gradient<F: crate::sens::num::ByGradient>(f: &F, x: &[Self]) -> Self {
        let base: Vec<B> = x.iter().map(|x| x.v).collect();
        let v = B::by_gradient(f, &base);
        let by = f.gradient(&base, v);
        let along =
            |l: usize| by.iter().zip(x).fold(B::from_f64(0.0), |s, (&by, x)| s + by * x.g[l]);
        DualT { v, g: std::array::from_fn(along) }
    }
    /// `f` on the base with its tangent factor `f′` on the base: exact to the base's order,
    /// with no value read (a recording base records both, #2786).
    #[inline]
    fn jet_unary(self, f: crate::sens::num::JetFn) -> Self {
        self.jet_k(f, 0)
    }
    #[inline]
    fn jet_k(self, f: crate::sens::num::JetFn, k: u8) -> Self {
        self.chain(self.v.jet_k(f, k), self.v.jet_k(f, k + 1))
    }
    // The branch API on the base value (#2786): a recording base records the decision, so a
    // nested dual over it — the kernel's `f`-derivative helper — decides as the base does.
    const RECORDS_BRANCHES: bool = B::RECORDS_BRANCHES;
    #[inline]
    fn br_cmp(self, cc: crate::sens::num::BranchCmp, other: Self) -> bool {
        self.v.br_cmp(cc, other.v)
    }
    #[inline]
    fn br_cmp_c(self, cc: crate::sens::num::BranchCmp, c: f64) -> bool {
        self.v.br_cmp_c(cc, c)
    }
    #[inline]
    fn br_shift_cmp(self, base: f64, cc: crate::sens::num::BranchCmp, c: f64) -> bool {
        self.v.br_shift_cmp(base, cc, c)
    }
    #[inline]
    fn br_abs_lt(self, tol: f64) -> bool {
        self.v.br_abs_lt(tol)
    }
    #[inline]
    fn br_absdiff_lt(self, other: Self, tol: f64) -> bool {
        self.v.br_absdiff_lt(other.v, tol)
    }
    #[inline]
    fn br_is_nan(self) -> bool {
        self.v.br_is_nan()
    }
    #[inline]
    fn br_floor_div(self, step: f64) -> f64 {
        self.v.br_floor_div(step)
    }
    /// Every part selected on the values' condition.
    #[inline]
    fn select_if(cc: crate::sens::num::BranchCmp, x: Self, y: Self, a: Self, b: Self) -> Self {
        DualT {
            v: B::select_if(cc, x.v, y.v, a.v, b.v),
            g: std::array::from_fn(|k| B::select_if(cc, x.v, y.v, a.g[k], b.g[k])),
        }
    }
    fn nonrec_val(self) -> Option<f64> {
        self.v.nonrec_val()
    }
    fn sin(self) -> Self {
        self.chain(self.v.sin(), self.v.cos())
    }
    fn host(f: crate::sens::num::HostFn, args: &[Self]) -> Vec<Self> {
        let vs: Vec<B> = args.iter().map(|a| a.v).collect();
        B::host(f, &vs).into_iter().map(|v| DualT { v, g: [B::from_f64(0.0); N] }).collect()
    }
    fn exprel(self, _orders: usize) -> Self {
        self.jet_k(crate::sens::num::JetFn::Exprel, 0)
    }
    #[inline]
    fn value_only(self) -> Self {
        DualT { v: self.v.value_only(), g: [B::from_f64(0.0); N] }
    }
    #[inline]
    fn is_constant(self) -> bool {
        self.v.is_constant()
            && self
                .g
                .iter()
                .all(|d| d.is_constant() && d.br_cmp_c(crate::sens::num::BranchCmp::Eq, 0.0))
    }
    fn from_f64(x: f64) -> Self {
        DualT::constant(x)
    }
    fn var(x: f64, dim: usize) -> Self {
        let mut d = DualT::constant(x);
        if dim < N {
            d.g[dim] = B::from_f64(1.0);
        }
        d
    }
    fn exp(self) -> Self {
        let e = self.v.exp();
        self.chain(e, e)
    }
    fn ln(self) -> Self {
        let d = B::from_f64(1.0) / self.v;
        self.chain(self.v.ln(), d)
    }
    /// Flat at a non-positive argument, as on every other type (#2892), the divisor read as `1`
    /// there. A selection, not a branch: on a recording base a branch would be a guard (#3002).
    fn sqrt(self) -> Self {
        let zero = B::from_f64(0.0);
        let pos = |p: B, q: B| B::select_if(crate::sens::num::BranchCmp::Gt, self.v, zero, p, q);
        let s = self.v.sqrt();
        self.chain(s, pos(B::from_f64(0.5) / pos(s, B::from_f64(1.0)), zero))
    }
    fn pow(self, e: Self) -> Self {
        // A constant exponent (`(AGE − 40)^2`, `C^2` in `[odes]`) is the power rule in `B`,
        // as the forward dual's `pow` has it: `exp(e·ln x)` is NaN at `x ≤ 0` and declined the subject
        // to finite differences (#2093 review). The forward dual's convention at `x = 0` (a zero
        // derivative) is kept, so this differentiates the function the gradient records.
        if e.is_constant() {
            let n = e.v;
            // At a zero base an exponent below 1 is flat, for its true slope is infinite (#3158).
            if self.v.br_cmp_c(crate::sens::num::BranchCmp::Eq, 0.0)
                && n.br_cmp_c(crate::sens::num::BranchCmp::Lt, 1.0)
            {
                // `0ⁿ` as `f64::powf` has it, decided on the exponent through the branch API.
                use crate::sens::num::BranchCmp::{Eq, Gt, Lt};
                let v = if n.br_cmp_c(Eq, 0.0) {
                    1.0
                } else if n.br_cmp_c(Gt, 0.0) {
                    0.0
                } else if n.br_cmp_c(Lt, 0.0) {
                    f64::INFINITY
                } else {
                    f64::NAN
                };
                return DualT { v: B::from_f64(v), g: [B::from_f64(0.0); N] };
            }
            let d1 = n * self.v.pow(n - B::from_f64(1.0));
            return self.chain(self.v.pow(n), d1);
        }
        // The derivatives of `exp(e·ln x)` on the value `B` itself takes.
        let v = self.v.pow(e.v);
        (e * self.ln()).chain(v, v)
    }
    fn abs(self) -> Self {
        if self.v.br_cmp_c(crate::sens::num::BranchCmp::Ge, 0.0) {
            self
        } else {
            -self
        }
    }
    fn inv_logit(self) -> Self {
        let u = self.v.inv_logit();
        let d = u * (B::from_f64(1.0) - u);
        self.chain(u, d)
    }
    fn logit(self) -> Self {
        let x = self.v;
        let d = B::from_f64(1.0) / (x * (B::from_f64(1.0) - x));
        self.chain(x.logit(), d)
    }
    fn cos(self) -> Self {
        let s = (B::from_f64(std::f64::consts::FRAC_PI_2) - self.v).cos();
        self.chain(self.v.cos(), -s)
    }
    fn acos(self) -> Self {
        let x = self.v;
        let d = -(B::from_f64(1.0) / (B::from_f64(1.0) - x * x).sqrt());
        self.chain(x.acos(), d)
    }
    fn guard_floor(self, lo: f64) -> Self {
        if !self.v.br_cmp_c(crate::sens::num::BranchCmp::Ge, lo) {
            DualT::constant(lo)
        } else {
            self
        }
    }
    fn ln_gamma(self) -> Self {
        // The derivative ψ with its own ψ′, ψ″ (tetragamma) and ψ‴ on the base, so a
        // higher-order base differentiates it exactly instead of seeing a truncated `0`.
        let d = self.v.jet_k(crate::sens::num::JetFn::LnGamma, 1);
        self.chain(self.v.ln_gamma(), d)
    }
    /// `P(a, x)` (`Q` when `upper`) as the base's own `gamma_pq`, with the tangent in `x` from
    /// its closed form `∂P/∂x = x^{a−1}e^{−x}/Γ(a)`: no value-dependent iteration over this
    /// type, so a recording base records one primitive and never guards the series' regime
    /// (#1716: a density CDF under the kernel's η-jets). A tangent in `a`, or `x ≤ 0`, takes
    /// the generic body, exact as before.
    fn gamma_pq(self, x: Self, upper: bool) -> Self {
        use crate::sens::num::BranchCmp;
        // Decided on the tangents' values, not their structure: a recording does not fold
        // every `0/x`, and a tangent that is zero by construction keeps this guard true. Under
        // a nested dual this reads each tangent's value only, which is exact while the shape
        // `a` carries no η-direction at any order — true of every density CDF, whose shapes
        // read θ and Ω alone.
        let a_still = self.g.iter().all(|d| d.br_cmp_c(BranchCmp::Eq, 0.0));
        if !a_still || !x.v.br_cmp_c(BranchCmp::Gt, 0.0) {
            return crate::stats::special::gamma_pq_g(self, x, upper);
        }
        let a = self.v;
        let dens = ((a - B::from_f64(1.0)) * x.v.ln() - x.v - a.ln_gamma()).exp();
        x.chain(a.gamma_pq(x.v, upper), if upper { -dens } else { dens })
    }
    fn jets_finite(self) -> bool {
        self.g.iter().all(|x| x.br_abs_lt(f64::INFINITY))
    }
    /// The tangents, and the base's own jets of the value and of each tangent.
    fn jet_max_abs(self) -> f64 {
        crate::sens::num::nan_max_abs(
            std::iter::once(self.v.jet_max_abs())
                .chain(self.g.iter().flat_map(|x| [x.abs_hint(), x.jet_max_abs()])),
        )
    }
    /// `φ(self)` with `φ = v`, `φ′ = d1`, `φ″ = d2`: the tangent factor `φ′(x)` is lifted
    /// on the base with derivative `φ″`, so a reverse sweep over the tangents is exact. Its own
    /// second derivative `φ‴` is unknown here: exact as `0` for an affine lift (`φ″ = 0`), and
    /// otherwise `NaN`, which a first-order base (`f64`, `R`) never reads and a second-order one
    /// turns into a visible decline rather than a silently truncated jet (#2093 review).
    fn lift2(self, v: f64, d1: f64, d2: f64) -> Self {
        let d = self.v.lift2(d1, d2, if d2 == 0.0 { 0.0 } else { f64::NAN });
        self.chain(self.v.lift2(v, d1, d2), d)
    }
    /// The value lifted on the base with the derivatives it tracks, and the tangent factor
    /// `φ′` with one order fewer each — so a base carrying orders of its own is exact.
    fn lift3(self, v: f64, d1: f64, d2: f64, d3: f64) -> Self {
        self.chain(self.v.lift3(v, d1, d2, d3), self.v.lift2(d1, d2, d3))
    }
    fn lift4(self, v: f64, d1: f64, d2: f64, d3: f64, d4: f64) -> Self {
        self.chain(self.v.lift4(v, d1, d2, d3, d4), self.v.lift3(d1, d2, d3, d4))
    }
}

/// Packed lower-triangle index of the symmetric pair `(k, l)`.
#[inline]
pub const fn tri(k: usize, l: usize) -> usize {
    if l <= k {
        k * (k + 1) / 2 + l
    } else {
        l * (l + 1) / 2 + k
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// #2093 review (round 2, finding 12): a constant exponent is the power rule, finite at a
    /// negative base where `exp(e·ln x)` is NaN (`(AGE − 40)^2` at AGE = 30). `x = −2 + t₀`,
    /// `x²`: value 4, first derivative `2x = −4`, second `2`. The straddle is a non-constant
    /// exponent at the same base, which keeps the `exp(e·ln x)` route (NaN there).
    #[test]
    fn a_constant_exponent_is_the_power_rule_at_a_negative_base() {
        let x = DualT::<2, f64> { v: -2.0, g: [1.0, 0.5] };
        let y = x.pow(DualT::constant(2.0));
        assert_eq!(y.v, 4.0);
        assert_eq!(y.g, [-4.0, -2.0]);
        let live = DualT::<2, f64> { v: 2.0, g: [0.0, 1.0] };
        let y = x.pow(live);
        assert_eq!(y.v, 4.0, "the value is `f64`'s");
        assert!(y.g.iter().all(|g| g.is_nan()), "a live exponent has no slope there: {:?}", y.g);
    }

    /// A power with a live exponent is `f64`'s power to the last bit in every type, and has the
    /// derivatives of `exp(e·ln x)`: `x^e·(e/x, ln x)` and their own.
    #[test]
    fn a_live_exponent_takes_the_value_of_f64() {
        use crate::sens::dual2::Dual2;
        let mut apart = 0;
        for x in [0.03_f64, 0.7, 1.7, 42.0] {
            for e in [-1.3_f64, 0.4, 1.0, 2.7] {
                let v = PkNum::pow(x, e);
                apart += usize::from(v != PkNum::exp(e * PkNum::ln(x)));
                let y = DualT::<2, f64> { v: x, g: [1.0, 0.0] }.pow(DualT { v: e, g: [0.0, 1.0] });
                let z = PkNum::pow(Dual2::<2>::var(x, 0), Dual2::<2>::var(e, 1));
                assert_eq!((y.v.to_bits(), z.value.to_bits()), (v.to_bits(), v.to_bits()));
                let l = x.ln();
                let near = |got: f64, want: f64| {
                    let gap = (got - want).abs() / (1.0 + want.abs());
                    assert!(gap < 1e-13, "{x}^{e}: {got} vs {want}");
                };
                for g in [y.g, z.grad] {
                    near(g[0], v * e / x);
                    near(g[1], v * l);
                }
                near(z.hess[0][0], v * e * (e - 1.0) / (x * x));
                near(z.hess[0][1], v * (1.0 + e * l) / x);
                near(z.hess[1][1], v * l * l);
            }
        }
        assert!(apart > 0, "`exp(e·ln x)` is another number somewhere, or this tests nothing");
    }

    /// `PkNum` has no value accessor, so `DualT` computes `sin`, `exprel` and `ln Γ` from its
    /// base's own primitives (`JetFn::{Exprel, LnGamma}`, the base's `sin`/`cos`) instead of
    /// reading a value. Pinned against the forward `Dual2` (value and first derivative, bit for
    /// bit where the base is `f64`): dies if the tangent factor of any of the three is wrong.
    #[test]
    fn dualt_sin_exprel_ln_gamma_match_dual2() {
        use crate::sens::dual2::Dual2;
        for &x in &[0.3_f64, 1.7, 4.2] {
            let d = DualT::<1, f64> { v: x, g: [1.0] };
            let e = Dual2::<1>::var(x, 0);
            let cases = [
                ("sin", d.sin(), e.sin()),
                ("exprel", d.exprel(2), e.exprel(2)),
                ("ln_gamma", d.ln_gamma(), e.ln_gamma()),
            ];
            for (name, got, want) in cases {
                assert!(got.v.is_finite() && got.g[0].is_finite(), "{name}({x})");
                assert_eq!(got.v.to_bits(), want.value.to_bits(), "{name}({x}) value");
                let rel = (got.g[0] - want.grad[0]).abs() / want.grad[0].abs().max(1e-300);
                assert!(rel < 1e-13, "{name}({x}): tangent {} vs {}", got.g[0], want.grad[0]);
            }
        }
    }

    /// The host-function and jet-function tables are exhaustive by construction (`index` is a
    /// `match`); this pins `ALL` and `from_index` to it, so a variant added to the enum and the
    /// `match` but not to the table fails here instead of panicking at run time.
    #[test]
    fn jet_and_host_function_tables_round_trip() {
        use crate::sens::num::{HostFn, JetFn};
        for (i, f) in JetFn::ALL.iter().enumerate() {
            assert_eq!(f.index() as usize, i);
            assert_eq!(JetFn::from_index(f.index()), *f);
        }
        for f in HostFn::ALL {
            assert_eq!(HostFn::from_index(f.index()), f);
        }
        let mut out = Vec::new();
        HostFn::RemEuclid.run(&[-7.5, 2.0], &mut out);
        assert_eq!(out, vec![(-7.5f64).rem_euclid(2.0), (-7.5f64).div_euclid(2.0)]);
    }
}
