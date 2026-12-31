//! Special functions: erf, normal CDF, log normal CDF (M3 BLOQ likelihood),
//! ln Γ (Lanczos), and the regularized lower incomplete gamma `P(a, x)` — the
//! last two for the transit-compartment absorption model.
//!
//! The differentiable ones are built from polynomial/rational approximations
//! (Abramowitz & Stegun 7.1.26 for erf) and elementary operations only —
//! `+ − * /`, `.exp()`, `.ln()`, and `ln Γ` — with no `f64::max`/`min` branch
//! ambiguity, so a generic `PkNum`/`Dual2` instantiation differentiates them
//! cleanly. (`normal_inv_cdf` is `f64`-only and off the gradient path.)

use crate::math::PortableMath;
use crate::sens::num::BranchCmp;
#[cfg(test)]
use crate::sens::num::NonRecording;
use crate::sens::num::PkNum;

/// 1 / sqrt(2)
const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// 1 / sqrt(2*pi)
pub const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
/// Smallest probability retained before taking `ln`. Prevents `-inf` contamination
/// of the likelihood when a BLOQ observation lies many SDs above the prediction.
const MIN_PROB: f64 = 1e-300;
/// ½·ln(2π) — the constant term of the Lanczos `ln_gamma` formula.
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_74;
/// Lanczos `g` parameter (g = 7) shared by [`ln_gamma`] and its analytic
/// derivatives [`digamma`] / [`trigamma`], so the value and its 1st/2nd
/// derivatives are computed from the *same* approximation and can't drift apart.
const LANCZOS_G: f64 = 7.0;
/// Lanczos coefficients for g = 7 (n = 9 terms); see [`LANCZOS_G`].
const LANCZOS_COEF: [f64; 9] = [
    0.999_999_999_999_809_93,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_13,
    -176.615_029_162_140_59,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_571_6e-6,
    1.505_632_735_149_311_6e-7,
];

/// Abramowitz & Stegun 7.1.26 — max error ~1.5e-7 over the whole real line.
/// Entirely polynomial in t = 1/(1 + p*|x|) and exp(-x²), so cleanly differentiable.
pub fn erf(x: f64) -> f64 {
    let a1 = 0.254_829_592;
    let a2 = -0.284_496_736;
    let a3 = 1.421_413_741;
    let a4 = -1.453_152_027;
    let a5 = 1.061_405_429;
    let p = 0.327_591_1;

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = if x < 0.0 { -x } else { x };
    let t = 1.0 / (1.0 + p * ax);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-ax * ax).pexp();
    sign * y
}

/// Complementary error function. Uses `erfc(x) = 1 - erf(x)` directly; for very
/// large positive x this loses precision but the `log_normal_cdf` path below
/// uses the asymptotic form directly, so the precision loss never matters.
pub fn erfc(x: f64) -> f64 {
    1.0 - erf(x)
}

/// Standard normal CDF `Φ(z)`, to `f64` accuracy: [`normal_cdf_g`] at `T = f64` (the
/// incomplete-gamma form, cancellation-free in both tails).
///
/// Not `½·(1 + erf(z/√2))` over the A&S [`erf`]: that is off by up to ~1.5e-7, and the M3
/// likelihood takes `log Φ` from here while its exact derivatives use `φ/Φ`
/// ([`inv_mills`]) — the derivative of the *true* `Φ`. Over the approximation the kernel's
/// gradient was the exact derivative of a different function from the one it scored (2e-5
/// relative on an NN weight of a censored DCM subject, #2482); over the accurate `Φ` the
/// value and its `φ/Φ` agree to rounding.
pub fn normal_cdf(z: f64) -> f64 {
    normal_cdf_g(z)
}

/// Numerically stable log Φ(z).
///
/// While Φ is representable (z > −37, Φ ≈ 6e−300 there) this is `ln Φ(z)` over the
/// accurate [`normal_cdf`], which evaluates the lower tail as `½·Q(½, z²/2)` without
/// cancellation. Below, Φ would underflow, so the asymptotic expansion of the Mills ratio
/// takes over:
///
///   log Φ(z) ≈ log φ(z) + log(−1/z) + log(1 − 1/z² + 3/z⁴ − 15/z⁶)
///
/// whose truncation error is bounded by the first omitted term, `105/z⁸` — below 1e-10
/// at z = −37. (It used to take over at z = −5, where that bound is 2.7e-4, and its slope
/// then disagreed with the `φ/Φ` the M3 kernels use as its derivative, #2482.)
pub fn log_normal_cdf(z: f64) -> f64 {
    if z > -37.0 {
        let p = normal_cdf(z);
        if p < MIN_PROB {
            MIN_PROB.pln()
        } else {
            p.pln()
        }
    } else {
        let log_phi = -0.5 * z * z - (1.0_f64 / INV_SQRT_2PI).pln();
        let inv_z2 = 1.0 / (z * z);
        let series = 1.0 - inv_z2 + 3.0 * inv_z2 * inv_z2 - 15.0 * inv_z2 * inv_z2 * inv_z2;
        // z < 0, so -z > 0 and ln(-z) is well-defined; series > 0 for z < -37.
        log_phi - (-z).pln() + series.pln()
    }
}

// ── PkNum-generic siblings for the analytical inverse-Gaussian absorption closed form (#790) ──
//
// The `igd()` closed form (exponential tilting of the inverse-Gaussian,
// `src/pk/analytical_absorption.rs`) needs the normal CDF `Φ` and, where a huge `exp(2λ/μ*)`
// prefactor multiplies a vanishing `Φ` in the far tail, its stable log `ln Φ`, over
// `T: PkNum` so FOCE/FOCEI `Dual2` sensitivities ride through exactly (as
// `regularized_gamma_p`, #604, did for transit). All three use the identities
// `erf(x) = sign(x)·P(½, x²)` / `erfc(x) = Q(½, x²)`, reusing the tested incomplete gamma
// [`regularized_gamma_p`] / [`regularized_gamma_q`]. They are the exact-derivative
// counterparts of the f64 `erf` / `normal_cdf` / `log_normal_cdf` above, which stay on the
// fast A&S 7.1.26 approximation for the M3/BLOQ likelihood (~1.5e-7 value error is immaterial).

/// `2/√π` — the factor of `erf'(x) = (2/√π)·e^{−x²}` and of the small-argument
/// `erf(x) ≈ (2/√π)·(x − x³/3 + …)` germ.
const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

/// `erf`'s germ half-width: below `|x| = NEAR_ZERO` the cubic germ replaces the
/// `P(½, x²)` identity (whose `x = 0` clamp would zero `erf'`); `1e-3` keeps the
/// germ's `O(x³)` Hessian error ~1e-9 while sitting far above the `x²` underflow.
const ERF_GERM_HALF_WIDTH: f64 = 1e-3;

/// Error function `erf(x)` over [`PkNum`], with exact 1st/2nd-order `Dual2` derivatives, the
/// exact-derivative sibling of the f64 [`erf`].
///
/// Built on `erf(x) = sign(x)·P(½, x²)` with `P` the regularized lower incomplete gamma
/// [`regularized_gamma_p`], so it inherits its value accuracy (~1e-12) **and** exact dual jets,
/// rather than differentiating a rational approximation (whose derivative carries a separate
/// ~1e-5 error). `erf'(x) = (2/√π)e^{−x²}` falls out of the chain rule `sign(x)·P_x(½,x²)·2x`.
///
/// Near `x = 0` the identity is replaced by the cubic germ `erf(x) ≈ (2/√π)·(x − x³/3)`:
/// `P(½, x²)` at `x = 0` hits `regularized_gamma_p`'s flat `x ≤ 0` clamp (zero jet), dropping
/// the finite `erf'(0) = 2/√π`; the germ carries the exact value and 1st/2nd derivatives there
/// (the `O(x⁵)` remainder touches only 3rd+ order). This is on the live gradient path: `Φ(0)` is
/// a real point of the IG CDF, reached at observation time `t = MAT`.
pub fn erf_g<T: PkNum>(x: T) -> T {
    if x.br_abs_lt(ERF_GERM_HALF_WIDTH) {
        // erf(x) = (2/√π)(x − x³/3 + …); the cubic germ is accurate in value, grad,
        // and Hessian through x = 0 (where the raw `P(½,x²)` clamp loses erf'(0)).
        let c = T::from_f64(TWO_OVER_SQRT_PI);
        return c * (x - x * x * x / T::from_f64(3.0));
    }
    let sign = if x.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) { -1.0 } else { 1.0 };
    T::from_f64(sign) * regularized_gamma_p(T::from_f64(0.5), x * x)
}

/// Complementary error function `erfc(x) = 1 − erf(x)` over [`PkNum`], computed
/// **without** the `1 − erf` cancellation in the upper tail — the exact-derivative,
/// tail-safe sibling of the f64 [`erfc`].
///
/// For `x > 1` it is the upper incomplete gamma `Q(½, x²)` ([`regularized_gamma_q`])
/// **directly** (its continued fraction, not `1 − P`), so it stays accurate where
/// `erf → 1` and `1 − erf` would lose every significant digit — the regime the IG
/// closed form's far-tail `Φ` term lives in. For `x ≤ 1`, `1 − erf(x)` is
/// well-conditioned (`erf ≤ erf(1) ≈ 0.843`) and reuses [`erf_g`]'s near-zero germ,
/// so `erfc'(0) = −2/√π` stays exact.
pub fn erfc_g<T: PkNum>(x: T) -> T {
    if x.br_cmp_c(crate::sens::num::BranchCmp::Gt, 1.0) {
        regularized_gamma_q(T::from_f64(0.5), x * x)
    } else {
        T::from_f64(1.0) - erf_g(x)
    }
}

/// Standard normal CDF `Φ(z) = ½·erfc(−z/√2)` over [`PkNum`], with exact `Dual2`
/// derivatives (`Φ'(z) = φ(z)`). The exact-derivative sibling of the f64
/// [`normal_cdf`].
///
/// Routing through [`erfc_g`] (rather than `½·(1 + erf)`) keeps **both** tails
/// cancellation-free: the lower tail is `½·Q(½, z²/2)` directly, so a far-negative
/// `z` gives an accurate tiny `Φ` instead of a `0.5·(1 − 1) = 0`.
pub fn normal_cdf_g<T: PkNum>(z: T) -> T {
    T::from_f64(0.5) * erfc_g(-z * T::from_f64(INV_SQRT_2))
}

/// Numerically-stable `ln Φ(z)` over [`PkNum`], with exact `Dual2` derivatives
/// (`(ln Φ)'(z) = φ(z)/Φ(z)`, the inverse Mills ratio), the tail-safe exact-derivative sibling
/// of the f64 [`log_normal_cdf`].
///
/// The IG closed form's second CDF term is `exp(2λ/μ*)·Φ(z₂)` with `z₂` deep in the left tail
/// and `exp(2λ/μ*)` astronomically large for small `CV²`; forming it as
/// `exp(2λ/μ* + ln Φ(z₂))` sidesteps a direct `Φ(z₂)` underflowing to `0` (a spurious `0`
/// instead of the true `O(1)`). `Φ(z) = ½·erfc(−z/√2)` evaluates the lower tail as the direct
/// `Q(½, z²/2)`, so `ln Φ` is accurate down to `z = −10` (`LOG_NORMAL_CDF_MILLS_SWITCH`). Below
/// it the value is the Mills form `ln Φ(z) = −z²/2 − ½ln 2π − ln(t + a(t))`, `t = −z`,
/// `a` = `mills_excess` (Laplace continued fraction, #2769): no `Φ` is formed, so there is no
/// floor (the value goes to `−∞` only when `z²` overflows) and the jet has no `grad²/val²`
/// term to underflow.
///
/// Both matter to the IG closed form, which adds `ln Φ(z₂)` to `2λ/μ* ≈ 2/CV²` with
/// `z₂ ≈ −2/CV` near `t = MAT`: the old `MIN_PROB.ln()` clamp (from `z ≈ −37.5`) left
/// `exp(2/CV² − 690.8)` standing for `CV ≲ 0.053` (`~1e48` at `CV = 0.05`, `inf` at `0.03`), and
/// the `Dual2` Hessian of `ln Q(½, z²/2)` was `0/0 = NaN` from `z ≈ −26.5` (IG Hessians from
/// `CV ≈ 0.075`, where values were still right).
pub fn log_normal_cdf_g<T: PkNum>(z: T) -> T {
    // The compare is a recordable branch (`br_cmp_c`), so a compiled plan re-checks it.
    if z.br_cmp_c(crate::sens::num::BranchCmp::Lt, LOG_NORMAL_CDF_MILLS_SWITCH) {
        let t = -z;
        T::from_f64(-0.5) * t * t - T::from_f64(HALF_LN_2PI) - (t + mills_excess(t)).ln()
    } else {
        normal_cdf_g(z).ln()
    }
}

/// [`normal_cdf_g`] for a recording type (#2786) that reads it **inside an ODE step**, where `z`
/// moves with the stage time: the same value, with every branch of [`erf_g`] and [`erfc_g`] a
/// selection. Those branches are guards of a recorded body, which fail at any other stage of the
/// segment than the one recorded (#3004: an infusion into an `igd()` kernel evaluates `Φ` at the
/// stage time). Each arm is read at a safe argument where it is not taken, the incomplete gamma
/// off its `x ≤ 0` clamp. Both arms are evaluated, so a caller whose `z` is fixed per recording
/// keeps the branching form.
pub fn normal_cdf_stage<T: PkNum>(z: T) -> T {
    use crate::sens::num::BranchCmp::{Gt, Lt};
    let (zero, one, half) = (T::from_f64(0.0), T::from_f64(1.0), T::from_f64(0.5));
    // Φ(z) = ½·erfc(x), x = −z/√2; erfc = 1 − erf, or Q(½, x²) above x = 1 (`erfc_g`).
    let x = -z * T::from_f64(INV_SQRT_2);
    let germ_sq = T::from_f64(ERF_GERM_HALF_WIDTH * ERF_GERM_HALF_WIDTH);
    let near = x * x;
    let germ = T::from_f64(TWO_OVER_SQRT_PI) * (x - x * x * x / T::from_f64(3.0));
    let away = T::select_if(Lt, near, germ_sq, one, x);
    let sign = T::select_if(Lt, x, zero, T::from_f64(-1.0), one);
    let erf = T::select_if(Gt, near, germ_sq, sign * regularized_gamma_p(half, away * away), germ);
    let upper_x = T::select_if(Gt, x, one, x, T::from_f64(2.0));
    let upper = regularized_gamma_q(half, upper_x * upper_x);
    half * T::select_if(Gt, x, one, upper, one - erf)
}

/// [`log_normal_cdf_g`] for a recording type inside an ODE step: [`normal_cdf_stage`]'s
/// selections, and the Mills switch one too, each arm read at a safe `z` where it is not taken
/// (the Mills fraction needs `t ≥ 2`, `ln Φ` a `z` above its underflow).
pub fn log_normal_cdf_stage<T: PkNum>(z: T) -> T {
    use crate::sens::num::BranchCmp::Lt;
    let switch = T::from_f64(LOG_NORMAL_CDF_MILLS_SWITCH);
    let t = T::select_if(Lt, z, switch, -z, -switch);
    let mills = T::from_f64(-0.5) * t * t - T::from_f64(HALF_LN_2PI) - (t + mills_excess(t)).ln();
    let direct = normal_cdf_stage(T::select_if(Lt, z, switch, switch, z)).ln();
    T::select_if(Lt, z, switch, mills, direct)
}

/// Below this `z`, [`log_normal_cdf_g`] takes the Mills form instead of `ln Φ(z)` (#2769).
/// Measured against a 60-digit `mpmath` `ln Φ` and its derivatives on `z ∈ [−42, −2]`
/// in steps of ½: the Mills form is exact to the last bit in value, gradient and Hessian
/// from `z = −10.5` down, while the `ln Φ` branch carries up to 2.8e-14 relative in its
/// Hessian on `[−10, −2]`; at the switch the two meet to 2.7e-16 / 1.8e-16 / 1.4e-14.
/// The switch is free in `(−26.5, −2)`. It must sit above `z ≈ −26.5`, because below
/// it the `Dual2` Hessian of `ln Q(½, z²/2)` is `NaN`. It must sit below `z = −2`,
/// because above it [`mills_excess`]'s continued fraction is not converged at
/// [`MILLS_CF_DEPTH`].
const LOG_NORMAL_CDF_MILLS_SWITCH: f64 = -10.0;

/// Depth of [`mills_excess`]'s continued fraction. Measured against an 80-digit reference
/// (#2603): at `t = 2` depth 80 leaves 5e-14 relative and depth 160 nothing; larger `t`
/// converge faster (depth 40 is exact from `t = 4`).
const MILLS_CF_DEPTH: usize = 160;

/// `a(t) = 1/R(t) − t` for `t ≥ 2`, where `R(t) = Q(t)/φ(t)` is the Mills ratio of the upper
/// tail, by the Laplace continued fraction `a = 1/(t + 2/(t + 3/(t + …)))` (#2603).
///
/// Every step adds positive terms, so there is no cancellation however large `t` is, and over
/// a jet type it gives `a`'s derivatives the same way. `1/R = t + a` is the inverse Mills ratio
/// `φ(−t)/Φ(−t)` of the lower tail; `a ≈ 1/t` is the part of it a direct `φ/Φ − t` loses to
/// cancellation. Callers take it only for `t ≥ 2`, where `MILLS_CF_DEPTH` has converged.
pub fn mills_excess<T: PkNum>(t: T) -> T {
    let mut f = t;
    for k in (2..=MILLS_CF_DEPTH).rev() {
        f = t + T::from_f64(k as f64) / f;
    }
    T::from_f64(1.0) / f
}

/// `Φ(x)` accurate in both tails and defined at `±∞` (#2603): the `pnorm` expression function
/// and the probit link's `P(Y = 1)`. [`normal_cdf`] (incomplete-gamma form, no cancellation in
/// either tail) down to `x = −37`; below it, `φ(x)/(t + a)` with `t = −x` and `a` the Mills
/// continued fraction ([`mills_excess`]), so the value keeps its digits into the subnormals and
/// reaches `0` only when `Φ` itself is below them (`−∞` gives `0`). The upper side is
/// [`normal_cdf`] all the way out: `Φ` rounds to `1` from about `8.3`, and `normal_cdf(+∞) = 1`
/// since #2762 — the `x > 38 ⇒ 1` arm this used to carry for that rejected exactly the inputs
/// `normal_cdf` now gets right, so it went (one gate, not two). `NaN` stays `NaN`.
/// `Φ` and its first four derivatives, `φ`, `−xφ`, `(x² − 1)φ`, `(3x − x³)φ` — each `0`
/// where `φ` is (past `|x| ≈ 38.6`, and at `±∞`), where the polynomial factors would make
/// `0 · ∞ = NaN` once `x²` overflows.
pub fn pnorm_jet(x: f64) -> [f64; 5] {
    let d = (-0.5 * x * x).pexp() * INV_SQRT_2PI;
    if d == 0.0 {
        return [pnorm(x), 0.0, 0.0, 0.0, 0.0];
    }
    [pnorm(x), d, -x * d, (x * x - 1.0) * d, (3.0 * x - x * x * x) * d]
}

/// `ln(1 + x)` and its first four derivatives (`u = 1/(1 + x)`: `u`, `−u²`, `2u³`, `−6u⁴`).
pub(crate) fn ln1p_jet(x: f64) -> [f64; 5] {
    let u = 1.0 / (1.0 + x);
    [x.pln_1p(), u, -u * u, 2.0 * u * u * u, -6.0 * u * u * u * u]
}

/// `atan x` and its first four derivatives (`s = 1/(1 + x²)`).
pub(crate) fn atan_jet(x: f64) -> [f64; 5] {
    let s = 1.0 / (1.0 + x * x);
    let s2 = s * s;
    [x.patan(), s, -2.0 * x * s2, (6.0 * x * x - 2.0) * s2 * s, 24.0 * x * (1.0 - x * x) * s2 * s2]
}

/// `lnrel(x) = ln(1 + x)/x` (`1` at `x = 0`) and its first four derivatives. Below
/// `|x| = ½` the series `Σ_m (−x)^m/(m + 1)` differentiated term by term (90 terms leave
/// `½⁸⁶·86⁴ ≈ 7e-19`); above, Leibniz's rule on `ln(1 + x)·x⁻¹`, whose terms no longer
/// cancel.
pub(crate) fn lnrel_jet(x: f64) -> [f64; 5] {
    let mut out = [0.0; 5];
    if x.abs() < 0.5 {
        for (n, o) in out.iter_mut().enumerate() {
            // Σ_{m≥n} (−1)^m·m!/(m − n)!·x^{m−n}/(m + 1), by Horner from the top.
            let mut acc = 0.0;
            for m in (n..90).rev() {
                let fall: f64 = (m - n + 1..=m).map(|i| i as f64).product();
                let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
                acc = acc * x + sign * fall / (m + 1) as f64;
            }
            *o = acc;
        }
        return out;
    }
    // L⁽ᵏ⁾ = (−1)^{k−1}(k − 1)!·uᵏ (k ≥ 1), (x⁻¹)⁽ᵐ⁾ = (−1)^m·m!·x^{−m−1}.
    let u = 1.0 / (1.0 + x);
    let l = |k: usize| -> f64 {
        if k == 0 {
            x.pln_1p()
        } else {
            let fact: f64 = (1..k).map(|i| i as f64).product();
            let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
            sign * fact * u.powi(k as i32)
        }
    };
    let w = |m: usize| -> f64 {
        let fact: f64 = (1..=m).map(|i| i as f64).product();
        let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
        sign * fact * x.powi(-(m as i32) - 1)
    };
    let binom = [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0, 0.0, 0.0],
        [1.0, 3.0, 3.0, 1.0, 0.0],
        [1.0, 4.0, 6.0, 4.0, 1.0],
    ];
    for (n, o) in out.iter_mut().enumerate() {
        *o = (0..=n).map(|k| binom[n][k] * l(k) * w(n - k)).sum();
    }
    out
}

/// `ln K₁(x)` (`x > 0`) and its first four derivatives, from `r = K₀/K₁`:
/// `f′ = −r − 1/x`, `r′ = r² + r/x − 1`, and each further order by differentiating those.
/// `e^x K_ν(x) = ∫₀^∞ e^{−x(cosh t − 1)} cosh(νt) dt` by the trapezoid rule at step
/// `h = min(1/8, ½/√x)`. The integrand is entire, and on the line `Im t = d` it grows by
/// `e^{x(1 − cos d)} ≈ e^{xd²/2}`, so the rule's error is `O(e^{−2π²/(h²x)})` at the best `d`:
/// `e^{−8π²}` at this step, far below rounding, where a fixed `1/8` lost every digit by
/// `x ≈ 10⁴` (its width, `1/√x`, falls below the step). Nodes run until the exponent passes
/// `−750`. `NaN` off `x > 0`.
pub(crate) fn ln_bessel_k1_jet(x: f64) -> [f64; 5] {
    if !(x > 0.0 && x.is_finite()) {
        return [f64::NAN; 5];
    }
    let h = 0.125f64.min(0.5 / x.sqrt());
    let (mut k0, mut k1) = (0.5, 0.5);
    for j in 1.. {
        let t = h * j as f64;
        let e = x * (t.pcosh() - 1.0);
        if e > 750.0 {
            break;
        }
        let w = (-e).pexp();
        k0 += w;
        k1 += w * t.pcosh();
    }
    let r = k0 / k1;
    let r1 = r * r + r / x - 1.0;
    let r2 = 2.0 * r * r1 + r1 / x - r / (x * x);
    let r3 = 2.0 * r1 * r1 + 2.0 * r * r2 + r2 / x - 2.0 * r1 / (x * x) + 2.0 * r / x.powi(3);
    [
        (h * k1).pln() - x,
        -r - 1.0 / x,
        -r1 + 1.0 / (x * x),
        -r2 - 2.0 / x.powi(3),
        -r3 + 6.0 / x.powi(4),
    ]
}

/// `Φ⁻¹(p)` and its first four derivatives in `p`: [`normal_inv_cdf`] polished by two Newton
/// steps on the accurate [`normal_cdf`], then `q′ = 1/φ`, `q″ = q/φ²`, `q‴ = (1 + 2q²)/φ³`,
/// `q⁗ = q(7 + 6q²)/φ⁴` at `φ = φ(q)`. `∓∞` (and `NaN` derivatives) off `(0, 1)`.
pub(crate) fn norm_inv_cdf_jet(p: f64) -> [f64; 5] {
    let mut q = normal_inv_cdf(p);
    if !q.is_finite() {
        return [q, f64::NAN, f64::NAN, f64::NAN, f64::NAN];
    }
    let phi = |q: f64| (-0.5 * q * q).pexp() * INV_SQRT_2PI;
    for _ in 0..2 {
        q -= (normal_cdf(q) - p) / phi(q);
    }
    let f = phi(q);
    [q, 1.0 / f, q / (f * f), (1.0 + 2.0 * q * q) / f.powi(3), q * (7.0 + 6.0 * q * q) / f.powi(4)]
}

/// `z = Φ⁻¹(eˡ)` for `l ≤ ln ½` and its first four derivatives in `l`, by the Mills ratio
/// `h = φ/Φ` at `z`: `z′ = 1/h`, `h′ = −h·s` with `s = z + h`. Newton steps on `ln Φ` polish the
/// start until one no longer moves it.
pub(crate) fn log_norm_inv_cdf_jet(l: f64) -> [f64; 5] {
    let mut z = if l > -700.0 { normal_inv_cdf(l.pexp()) } else { -(-2.0 * l).sqrt() };
    let mut h = f64::NAN;
    for _ in 0..8 {
        let ln_phi = log_normal_cdf_g(z);
        h = (-0.5 * z * z - HALF_LN_2PI - ln_phi).pexp();
        let step = (ln_phi - l) / h;
        z -= step;
        if !(step.abs() > 4.0 * f64::EPSILON * z.abs()) {
            break;
        }
    }
    if !z.is_finite() {
        return [z, f64::NAN, f64::NAN, f64::NAN, f64::NAN];
    }
    let s = z + h;
    let n = 1.0 - h * s + 2.0 * s * s;
    let dn = h * s * s + (4.0 * s - h) * (1.0 - h * s);
    [z, 1.0 / h, s / (h * h), n / h.powi(3), (dn + 3.0 * n * s) / h.powi(4)]
}

/// `softplus(x) = ln(1 + eˣ)` (`max(x, 0) + ln1p(e^{−|x|})`, without overflow) and its
/// first four derivatives: the logistic `p` and its own first three.
pub fn softplus_jet(x: f64) -> [f64; 5] {
    let [p, q, d2, d3, _] = logistic_jet(x);
    [x.max(0.0) + (-x.abs()).pexp().pln_1p(), p, q, d2, d3]
}

/// `tanh` and its first four derivatives.
pub fn tanh_jet(x: f64) -> [f64; 5] {
    let t = x.ptanh();
    let d1 = 1.0 - t * t;
    [t, d1, -2.0 * t * d1, -2.0 * d1 * (1.0 - 3.0 * t * t), 8.0 * t * d1 * (2.0 - 3.0 * t * t)]
}

/// `[log Φ, (log Φ)′, …, (log Φ)⁗]` at `x`: production's value (`log_normal_cdf`) and the
/// derivatives from the inverse Mills ratio `h = φ/Φ` — `(log Φ)′ = h`, `h′ = −h(x + h)`,
/// `h″ = −h′(x + h) − h(1 + h′)`, `h‴ = −h″(x + 2h) − 2h′(1 + h′)`.
pub fn log_normal_cdf_jet(x: f64) -> [f64; 5] {
    let [h, h1, h2, h3, _] = inv_mills_jet(x);
    [log_normal_cdf(x), h, h1, h2, h3]
}

/// `[h, h′, h″, h‴, h⁗]` of the inverse Mills ratio `h = φ/Φ` at `x`, by its recursion
/// `h′ = −h(x + h)`, `h″ = −h′(x + h) − h(1 + h′)`, `h‴ = −h″(x + 2h) − 2h′(1 + h′)`,
/// `h⁗ = −h‴(x + 2h) − 3h″(1 + 2h′)`.
pub fn inv_mills_jet(x: f64) -> [f64; 5] {
    let h = inv_mills(x);
    if h == 0.0 {
        // Past `h`'s underflow every derivative is `h` times a polynomial in `x`: limit `0`.
        // Without the arm `x = +∞` makes the recursion `0·∞` (#2772).
        return [0.0; 5];
    }
    let h1 = -h * (x + h);
    let h2 = -h1 * (x + h) - h * (1.0 + h1);
    let h3 = -h2 * (x + 2.0 * h) - 2.0 * h1 * (1.0 + h1);
    let h4 = -h3 * (x + 2.0 * h) - 3.0 * h2 * (1.0 + 2.0 * h1);
    [h, h1, h2, h3, h4]
}

/// The logistic `s = 1/(1 + e⁻ˣ)` (each sign's overflow-free spelling) and its first four
/// derivatives: `q = s(1 − s)`, `q(1 − 2s)`, `q(1 − 6s + 6s²)`, `q(1 − 2s)(1 − 12s + 12s²)`.
pub fn logistic_jet(x: f64) -> [f64; 5] {
    let s = if x >= 0.0 {
        1.0 / (1.0 + (-x).pexp())
    } else {
        let e = x.pexp();
        e / (1.0 + e)
    };
    let q = s * (1.0 - s);
    [
        s,
        q,
        q * (1.0 - 2.0 * s),
        q * (1.0 - 6.0 * s + 6.0 * s * s),
        q * (1.0 - 2.0 * s) * (1.0 - 12.0 * s + 12.0 * s * s),
    ]
}

pub fn pnorm(x: f64) -> f64 {
    if x < -37.0 {
        let t = -x;
        (-0.5 * t * t).pexp() * INV_SQRT_2PI / (t + mills_excess(t))
    } else {
        normal_cdf(x)
    }
}

/// Inverse Mills ratio `h = φ(z)/Φ(z)`, evaluated through logs (via
/// [`log_normal_cdf`]) so it stays finite in the far tail where `Φ(z) → 0`.
/// Single source for the M3-censored kernels (the closed-form and ODE inner
/// df-coefficients, the residual-η column, and the cross-curvature terms).
#[inline]
pub fn inv_mills(z: f64) -> f64 {
    let ln_phi = -0.5 * z * z - 0.5 * std::f64::consts::TAU.pln();
    (ln_phi - log_normal_cdf(z)).pexp()
}

/// Shared M3-censored kernel at a censored row with limit `y`, prediction `f`, residual
/// variance `v`, `dv_df = ∂v/∂f`, and censoring sign `cens` (NONMEM convention: `cens > 0` =
/// below-LLOQ / lower tail, `cens < 0` = above-ULOQ / upper tail). Returns the **signed**
/// `(h, z, m)` with `σ = sign(cens)` (`+1` left, `−1` right): `z = σ·(y − f)/√v` is the tail
/// argument the objective scores (`−logΦ(z)`, matching `m3_logcdf`), `h = φ(z)/Φ(z)`
/// ([`inv_mills`]), and `m = σ·[1/√v + (y − f)·dv_df / (2·v^{3/2})]`.
///
/// Signing `z` and `m` together keeps every downstream censored derivative tail-correct with
/// **no** per-caller branch: the data-term f-coefficient `∂(−logΦ)/∂f = h·m`; the `iiv_on_ruv`
/// residual-η column `∂(−logΦ)/∂η_ruv = h·z`; the censored × residual-η cross coefficients via
/// `C = h·(z² + h·z − 1)` (`C·z`, `C·m`). (The f-curvature `g2` in [`m3_censored_outer`] signs
/// its `∂m/∂f` term by the same `σ`.) For the lower tail (`cens ≥ 0`) `σ = +1` and these reduce
/// to the historical unsigned forms.
#[inline]
pub fn m3_censored_kernel(y: f64, f: f64, v: f64, dv_df: f64, cens: i8) -> (f64, f64, f64) {
    let w = v.sqrt();
    let sgn = if cens < 0 { -1.0 } else { 1.0 };
    let z = sgn * (y - f) / w;
    let h = inv_mills(z);
    let m = sgn * (1.0 / w + (y - f) * dv_df / (2.0 * v * w));
    (h, z, m)
}

/// All M3-censored-row coefficients from a **single** [`m3_censored_kernel`] eval:
/// `(g1, g2, cz, cm)` = `(∂L/∂f, ∂²L/∂f², C·z, C·m)` for `L = −logΦ(z)`, `z = σ·(y−f)/√v`
/// (`σ = sign(cens)`), `(h, z, m)` the signed kernel, `C = h(z²+h·z−1)`:
/// ```text
///   g1 = h·m
///   g2 = h(h+z)·m² + h·∂m/∂f,   ∂m/∂f = σ·{[−2d + (y−f)d2]/(2w³) − 3(y−f)d²/(4w⁵)}
///   (cz, cm) = (C·z, C·m)       (residual-eta cross coefficients, `iiv_on_ruv`)
/// ```
/// `d = ∂v/∂f`, `d2 = ∂²v/∂f²`. `z` and `m` carry the tail sign from the kernel; `∂m/∂f` is
/// signed by the same `σ` so the curvature matches the upper tail for right-censored rows. One
/// kernel (one `erfc`/`exp` pair) per censored row, single-sourced so the FOCEI marginal
/// ([`gaussian_foce_accum`](crate::stats::likelihood)) and the analytic outer gradient
/// ([`sens_outer_gradient`](crate::estimation::sens_outer_gradient)) cannot drift.
#[inline]
pub fn m3_censored_outer(
    y: f64, f: f64, v: f64, d: f64, d2: f64, cens: i8,
) -> (f64, f64, f64, f64) {
    let (h, z, m) = m3_censored_kernel(y, f, v, d, cens);
    if h == 0.0 {
        // The row is certain and `h` has underflowed (from `z ≈ 38.6`). Each coefficient is
        // `h` times a polynomial in `z`, `m` and `∂m/∂f`, so its limit is `0`; past
        // `|z| ≈ 1.3e154` those factors overflow and the products would be `0·∞` (#2772).
        return (0.0, 0.0, 0.0, 0.0);
    }
    let sgn = if cens < 0 { -1.0 } else { 1.0 };
    let w = v.sqrt();
    let w3 = v * w; // w³
    let w5 = v * v * w; // w⁵
    let g1 = h * m;
    let dm_df = sgn * ((-2.0 * d + (y - f) * d2) / (2.0 * w3) - 3.0 * (y - f) * d * d / (4.0 * w5));
    let g2 = h * (h + z) * m * m + h * dm_df;
    let c = h * (z * z + h * z - 1.0);
    (g1, g2, c * z, c * m)
}

/// Inverse standard normal CDF (quantile / probit function): the `z` such that
/// `Φ(z) = p`, for `p ∈ (0, 1)`. Peter Acklam's rational approximation, with a
/// maximum relative error of ~1.15e-9 over the open interval. Returns `-∞` at
/// `p ≤ 0` and `+∞` at `p ≥ 1`.
///
/// (A Halley refinement step is intentionally omitted: it would have to evaluate
/// the forward CDF, and our [`normal_cdf`] carries the A&S 7.1.26 error of
/// ~1.5e-7, so refining against it degrades rather than improves the result.)
///
/// Used by the simulation-based NPDE/NPD diagnostics (`crate::stats::npde`) to
/// inverse-normal-transform empirical CDF probabilities. `f64`-only — not on any
/// gradient path.
pub fn normal_inv_cdf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }

    // Acklam coefficients.
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];

    // Break-points between the central rational region and the two tails.
    const P_LOW: f64 = 0.024_25;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        // Lower tail.
        let q = (-2.0 * p.pln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        // Central region.
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        // Upper tail.
        let q = (-2.0 * (1.0 - p).pln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Natural log of the Gamma function, ln Γ(x), via the Lanczos approximation
/// (g = 7, n = 9), accurate to ~1e-13 (relative) for x > 0.
///
/// Added for the transit-compartment absorption model (Savic et al. 2007): its
/// gamma-density input rate needs `ln Γ(n + 1)` for a *continuous* number of
/// transit compartments `n`, where `n!` is undefined. Bare Stirling errs ~8% at
/// n = 1 — enough to bias the absorption peak — so Lanczos is used instead.
///
/// Cleanly differentiable: only `+`, `-`, `*`, `/`, `.ln()`, and (on the
/// reflection branch) `.sin()` — no `f64::max`/`min` branch ambiguity. The
/// reflection branch (x < 0.5) is never exercised by the transit path
/// (n ≥ 0 ⇒ argument ≥ 1) but keeps the function correct over the whole
/// domain x > 0.
pub fn ln_gamma(x: f64) -> f64 {
    // Reflection for x < 0.5: ln Γ(x) = ln(π / sin(πx)) − ln Γ(1 − x).
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).psin()).pln() - ln_gamma(1.0 - x);
    }

    let y = x - 1.0;
    let mut a = LANCZOS_COEF[0];
    for (i, &c) in LANCZOS_COEF.iter().enumerate().skip(1) {
        a += c / (y + i as f64);
    }
    let t = y + LANCZOS_G + 0.5;
    HALF_LN_2PI + (y + 0.5) * t.pln() - t + a.pln()
}

/// Largest count whose negative-binomial `ln Γ(r + k) − ln Γ(r)` is summed term by term
/// (`k` logs per record) in [`negbin_log_pmf_g`]; a larger count takes a closed form.
pub const NEGBIN_SUM_MAX_K: u32 = 256;

/// Below this `x = λ/r`, [`r_log1p_ratio`] takes `r·log1p(x)` from its series.
const LOG1P_SERIES_MAX: f64 = 1e-3;

/// Smallest size at which [`ln_rising_over_power_g`] takes the Stirling difference for a
/// count past [`NEGBIN_SUM_MAX_K`]; below it `ln Γ(r)` is small and the `ln Γ` difference
/// keeps its digits.
const NEGBIN_STIRLING_MIN_R: f64 = 20.0;

/// `r·log1p(λ/r)`, generic over the number type (`PkNum` has no `log1p`). `r·ln(1 + λ/r)`
/// loses `λ/r` entirely once it falls below machine epsilon (`λ = 1, r = 1e17` scored 0
/// instead of 1). For `x = λ/r < 1e-3` it is `λ·(1 − x/2 + x²/3 − x³/4 + x⁴/5 − x⁵/6)`, whose
/// dropped `x⁶/7` term is below 1.5e-19 relative and whose derivatives are a polynomial's.
/// Above it, `λ·ln(u)/(u − 1)` with `u = 1 + x` (Goldberg), `log1p` to a few ulps: the ratio
/// cancels the rounding of `u`, and `r·x = λ`. `λ ≥ 0`, `r > 0`.
fn r_log1p_ratio<T: PkNum>(mu: T, r: T) -> T {
    let x = mu / r;
    if x.br_cmp_c(BranchCmp::Lt, LOG1P_SERIES_MAX) {
        let c = |v: f64| T::from_f64(v);
        let poly = c(1.0)
            - x * (c(0.5) - x * (c(1.0 / 3.0) - x * (c(0.25) - x * (c(0.2) - x * c(1.0 / 6.0)))));
        mu * poly
    } else {
        let u = T::from_f64(1.0) + x;
        mu * u.ln() / (u - T::from_f64(1.0))
    }
}

/// `ln[Γ(r + k) / (Γ(r)·r^k)] = Σ_{j<k} log1p(j/r)`, generic over the number type. Taking
/// the `k·ln r` out is what keeps a large size exact: `ln Γ(r + k) − ln Γ(r)` is ~`k·ln r`,
/// and its `−k·ln(r + λ)` partner in the PMF cancels it, so an NB near its Poisson limit was
/// a difference of numbers ~`k·ln r` (and the `ln Γ` difference alone carries
/// `|ln Γ(r)|·eps` — 335.7 for 3.69 at `λ = k = 257, r = 1e17`).
///
/// For `k ≤ NEGBIN_SUM_MAX_K` it is the sum, each term `ln(1 + j/r)` with absolute error
/// ~eps. Past it, for `r ≥ 20`, it is the Stirling difference
/// `(r + k − ½)·log1p(k/r) − k + S(r + k) − S(r)`, `S(z) = 1/(12z) − 1/(360z³) + 1/(1260z⁵)`
/// (the first dropped term, `1/(1680z⁷)`, is below 4.7e-13 at `z ≥ 20`); a smaller `r` keeps
/// `ln Γ(r + k) − ln Γ(r) − k·ln r`, where `|ln Γ(r)| < 40`.
fn ln_rising_over_power_g<T: PkNum>(r: T, k: u32) -> T {
    let c = |v: f64| T::from_f64(v);
    if k <= NEGBIN_SUM_MAX_K {
        let inv_r = c(1.0) / r;
        (1..k).fold(c(0.0), |acc, j| acc + (c(1.0) + c(f64::from(j)) * inv_r).ln())
    } else if r.br_cmp_c(BranchCmp::Ge, NEGBIN_STIRLING_MIN_R) {
        let kt = c(f64::from(k));
        let stirling = |z: T| {
            let w = c(1.0) / z;
            let w2 = w * w;
            w * (c(1.0 / 12.0) - w2 * (c(1.0 / 360.0) - w2 * c(1.0 / 1260.0)))
        };
        // `r·log1p(k/r) − k` and `(k − ½)·log1p(k/r)`; both stay small as `r → ∞`.
        let rl = r_log1p_ratio(kt, r);
        (rl - kt) + (kt - c(0.5)) * (rl / r) + stirling(r + kt) - stirling(r)
    } else {
        let kt = c(f64::from(k));
        (r + kt).ln_gamma() - r.ln_gamma() - kt * r.ln()
    }
}

/// The negative-binomial log-PMF `ln P(Y = k)` at mean `μ = exp(log_mu)` and size `r`,
/// generic over the number type — the one implementation the `[count_model]` likelihood
/// kernel and [`count_log_pmf`] share. With `ρ = r·log1p(μ/r)` it is
/// `ln[Γ(r+k)/(Γ(r)·r^k)] − ln k! + k·ln μ − ρ·(1 + k/r)`, every term of which stays
/// bounded as `r → ∞`, where it tends to the Poisson `k·ln μ − μ − ln k!`.
/// The caller checks `μ ≥ 0` (`> 0` unless `k = 0`) and `r` finite and positive.
pub fn negbin_log_pmf_g<T: PkNum>(mu: T, log_mu: T, r: T, k: u32) -> T {
    let kf = f64::from(k);
    let rho = r_log1p_ratio(mu, r);
    let mut out = ln_rising_over_power_g(r, k)
        - T::from_f64(ln_gamma(kf + 1.0))
        - rho * (T::from_f64(1.0) + T::from_f64(kf) / r);
    if k > 0 {
        out = out + T::from_f64(kf) * log_mu;
    }
    out
}

/// `log P(Y = k)` for a count endpoint (#2877): Poisson with mean `lambda` when `size` is
/// `None`, negative binomial with mean `lambda` and size `r = size` otherwise (variance
/// `λ + λ²/r`). A zero mean is the degenerate law at 0 (`0` for `k = 0`, `−∞` otherwise).
/// `NaN` for a mean that is negative or not finite, a size that is not finite and positive,
/// or a `k` that is not an integer in `0..=u32::MAX` (the counts a record carries) — the
/// caller decides what an undefined law means.
///
/// The value side of the `[count_model]` record kernel, which differentiates the same
/// formula on its own number type; this is the `f64` form the public
/// [`Prediction::prob`](crate::types::Prediction::prob) and the tests read.
pub fn count_log_pmf(lambda: f64, size: Option<f64>, k: f64) -> f64 {
    let valid = |x: f64| x.is_finite() && x > 0.0;
    // A count is a `u32` wherever ferx holds one (`ObsRecord::Count`); a larger `k` is outside
    // the law's domain here rather than narrowed to `u32::MAX` by the cast below.
    let in_domain = k >= 0.0 && k.fract() == 0.0 && k <= f64::from(u32::MAX);
    if !(lambda.is_finite() && lambda >= 0.0) || !in_domain {
        return f64::NAN;
    }
    if lambda == 0.0 {
        // The zero-mean limit (a `log_lambda` that underflows): all mass at 0, for either
        // family, as the `[count_model]` likelihood scores it.
        return if size.is_none_or(valid) {
            if k == 0.0 {
                0.0
            } else {
                f64::NEG_INFINITY
            }
        } else {
            f64::NAN
        };
    }
    match size {
        None => k * lambda.pln() - lambda - ln_gamma(k + 1.0),
        Some(r) if valid(r) => {
            // The `[count_model]` likelihood kernel's own implementation, so prediction and
            // fitting score a record identically.
            negbin_log_pmf_g(lambda, lambda.pln(), r, k as u32)
        }
        Some(_) => f64::NAN,
    }
}

/// `P(Y = k)` for a count endpoint: `exp` of [`count_log_pmf`].
pub fn count_pmf(lambda: f64, size: Option<f64>, k: f64) -> f64 {
    count_log_pmf(lambda, size, k).pexp()
}

/// Digamma ψ(x) = d/dx ln Γ(x) — the exact analytic derivative of [`ln_gamma`]'s
/// Lanczos form (same `LANCZOS_COEF` / `LANCZOS_G`), so a finite difference of
/// `ln_gamma` and `digamma` agree to ~1e-12 (an independent ψ approximation would
/// not). The first-order `Dual2` rule for `ln Γ` on the transit absorption
/// sensitivity path (#430). Reflection mirrors `ln_gamma`:
/// ψ(x) = ψ(1 − x) − π·cot(πx) for x < 0.5.
pub fn digamma(x: f64) -> f64 {
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        return digamma(1.0 - x) - pi / (pi * x).ptan();
    }

    let y = x - 1.0;
    let mut a = LANCZOS_COEF[0];
    let mut da = 0.0;
    for (i, &c) in LANCZOS_COEF.iter().enumerate().skip(1) {
        let d = y + i as f64;
        a += c / d;
        da -= c / (d * d);
    }
    let t = y + LANCZOS_G + 0.5;
    t.pln() + (y + 0.5) / t - 1.0 + da / a
}

/// Trigamma ψ′(x) = d²/dx² ln Γ(x) — the exact second derivative of [`ln_gamma`]'s
/// Lanczos form; the second-order `Dual2` rule for `ln Γ` (#430). Reflection:
/// ψ′(x) = π²/sin²(πx) − ψ′(1 − x) for x < 0.5.
pub fn trigamma(x: f64) -> f64 {
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        let s = (pi * x).psin();
        return pi * pi / (s * s) - trigamma(1.0 - x);
    }

    let y = x - 1.0;
    let mut a = LANCZOS_COEF[0];
    let mut da = 0.0;
    let mut dda = 0.0;
    for (i, &c) in LANCZOS_COEF.iter().enumerate().skip(1) {
        let d = y + i as f64;
        a += c / d;
        da -= c / (d * d);
        dda += 2.0 * c / (d * d * d);
    }
    let t = y + LANCZOS_G + 0.5;
    let a_ratio = da / a;
    2.0 / t - (y + 0.5) / (t * t) + dda / a - a_ratio * a_ratio
}

/// Tetragamma ψ″(x) = d³/dx³ ln Γ(x) — the exact derivative of [`trigamma`]'s Lanczos
/// form, so the three stay mutually consistent; the third-order rule for `ln Γ` on the
/// taped-Hessian vector tape. Reflection: ψ″(x) = ψ″(1 − x) − 2π³·cos(πx)/sin³(πx) for
/// x < 0.5.
pub fn tetragamma(x: f64) -> f64 {
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        let s = (pi * x).psin();
        return tetragamma(1.0 - x) - 2.0 * pi * pi * pi * (pi * x).pcos() / (s * s * s);
    }

    let y = x - 1.0;
    let mut a = LANCZOS_COEF[0];
    let mut da = 0.0;
    let mut dda = 0.0;
    let mut ddda = 0.0;
    for (i, &c) in LANCZOS_COEF.iter().enumerate().skip(1) {
        let d = y + i as f64;
        a += c / d;
        da -= c / (d * d);
        dda += 2.0 * c / (d * d * d);
        ddda -= 6.0 * c / (d * d * d * d);
    }
    let t = y + LANCZOS_G + 0.5;
    let r = da / a;
    -3.0 / (t * t) + 2.0 * (y + 0.5) / (t * t * t) + ddda / a
        - dda * da / (a * a)
        - 2.0 * r * (dda / a - r * r)
}

/// Pentagamma ψ‴(x) = d⁴/dx⁴ ln Γ(x) — the exact derivative of [`tetragamma`]'s Lanczos form,
/// for the covariance step's nested dual over `ln Γ` (its `φ⁗`). Reflection, from
/// `ψ‴(x) + ψ‴(1 − x) = −π·d³cot(πx)/dx³`: ψ‴(x) = −ψ‴(1 − x) + 2π⁴(1 + 2cos²πx)/sin⁴πx.
pub fn pentagamma(x: f64) -> f64 {
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        let (s, c) = ((pi * x).psin(), (pi * x).pcos());
        return -pentagamma(1.0 - x) + 2.0 * pi.powi(4) * (1.0 + 2.0 * c * c) / s.powi(4);
    }
    let y = x - 1.0;
    let mut a = LANCZOS_COEF[0];
    let mut da = 0.0;
    let mut dda = 0.0;
    let mut ddda = 0.0;
    let mut dddda = 0.0;
    for (i, &c) in LANCZOS_COEF.iter().enumerate().skip(1) {
        let d = y + i as f64;
        a += c / d;
        da -= c / (d * d);
        dda += 2.0 * c / (d * d * d);
        ddda -= 6.0 * c / (d * d * d * d);
        dddda += 24.0 * c / (d * d * d * d * d);
    }
    let t = y + LANCZOS_G + 0.5;
    // tetragamma = −3/t² + 2(y + ½)/t³ + ddda/a − dda·da/a² − 2r·q, r = da/a, q = r′ = dda/a − r².
    let r = da / a;
    let q = dda / a - r * r;
    let dq = ddda / a - dda * da / (a * a) - 2.0 * r * q;
    8.0 / (t * t * t) - 6.0 * (y + 0.5) / (t * t * t * t) + dddda / a
        - ddda * da / (a * a)
        - (ddda * da + dda * dda) / (a * a)
        + 2.0 * dda * da * da / (a * a * a)
        - 2.0 * (q * q + r * dq)
}

/// Regularized lower incomplete gamma `P(a, x) = γ(a, x) / Γ(a)`, the CDF of a Gamma(shape =
/// `a`, rate = 1) at `x`, defined for `a > 0`, `x ≥ 0` (returns `0` for `x ≤ 0`).
///
/// **Boundary `x ≤ 0`** is a flat clamp: value `0` with a **zero** gradient. Exact for `a > 1`
/// (`∂P/∂x → 0`) and a deliberate clamp for `a ≤ 1` (the true `∂P/∂x|_{x→0⁺}` is `1` at `a = 1`
/// and `+∞` for `a < 1`, neither representable). The transit closed form only reaches
/// `a = n + 1 = 1` at `t = 0`, where the concentration is `0` regardless, so the clamp is never
/// on a live sensitivity path there.
///
/// Added for the **Phase 3** analytical absorption closed forms (#386): the exponential-tilting
/// convolution of a Savic transit (Gamma) input with a linear 1-/2-cpt disposition is
/// `P(n + 1, (KTR − k)·t)` (see `plans/absorption-models.md` §Phase 3).
///
/// **Generic over [`PkNum`] on purpose.** Unlike [`ln_gamma`], whose parameter derivative is
/// closed-form ([`digamma`] / [`trigamma`]), `∂P/∂a` is *not* elementary. So the series /
/// continued-fraction iteration is written **once** over `T: PkNum` and the dual numbers carry
/// the exact `∂P/∂a`, `∂P/∂x` (and 2nd order) through the same arithmetic (the `sens/`
/// `*_g<T>` convention, no second copy to drift). Only branch and convergence *decisions* read
/// `T::val()`; the body is `+ − * / .exp() .ln()` and [`PkNum::ln_gamma`].
///
/// Algorithm (Numerical Recipes §6.2; Abramowitz & Stegun 6.5): the power series for
/// `x < a + 1`, else Lentz's continued fraction for the upper tail `Q(a, x)` with `P = 1 − Q`,
/// each converging fastest on its own side of the switch. Transit fits sit mostly in the
/// continued-fraction regime (`x = (KTR − k)·t` grows with the dosing interval while
/// `a = n + 1` stays small).
pub fn regularized_gamma_p<T: PkNum>(a: T, x: T) -> T {
    a.gamma_pq(x, false)
}

/// Regularized **upper** incomplete gamma `Q(a, x) = 1 − P(a, x) = Γ(a, x)/Γ(a)` —
/// the complement of [`regularized_gamma_p`], computed **without** the `1 − P`
/// cancellation in the upper tail (`x ≥ a + 1`): there `Q` is the continued
/// fraction `gamma_q_cf` *directly*, so it keeps full precision where `P → 1` and
/// `1 − P` would collapse to `0` (e.g. `erfc` far in its tail — the regime the IG
/// closed form's second `Φ` term evaluates, #790). For `x < a + 1` the series side
/// is well-conditioned, so `Q = 1 − P_series`. `x ≤ 0 ⇒ Q = 1`.
///
/// Generic over [`PkNum`] with the same exact 1st/2nd-order dual jets as
/// [`regularized_gamma_p`] (it shares the very same `gamma_p_series` /
/// `gamma_q_cf` iterations), so `Q + P = 1` holds for the values **and** their
/// derivatives cancel to zero.
pub fn regularized_gamma_q<T: PkNum>(a: T, x: T) -> T {
    a.gamma_pq(x, true)
}

/// [`regularized_gamma_p`] (`upper = false`) or [`regularized_gamma_q`] (`upper = true`):
/// the body [`PkNum::gamma_pq`] runs for every number type. A recording type (#2786)
/// records the function as one primitive instead, whose derivatives
/// [`gamma_pq_partial`] takes from this same body.
pub fn gamma_pq_g<T: PkNum>(a: T, x: T, upper: bool) -> T {
    let one = T::from_f64(1.0);
    // Branches through the branch API: a recording type decides on guards, never on a value.
    if x.br_cmp_c(BranchCmp::Le, 0.0) {
        return if upper { one } else { T::from_f64(0.0) };
    }
    let series = x.br_cmp(BranchCmp::Lt, a + one);
    // The prefactor `exp(a·ln x − x − lnΓ(a))` underflows to exactly `+0`: for `a > 0`,
    // `lnΓ(a) ≥ −0.1215` (its minimum, near `a = 1.4616`), so the exponent is below
    // `−747 + 0.1215`, past `exp`'s underflow at `−745.13`. The series or the fraction it
    // multiplies is then never read: the side's limit is the body's value bit for bit, and
    // its jets equal it up to the sign of zero (#3234). `P = 0, Q = 1` on the series side
    // (`x → 0`), `P = 1, Q = 0` on the fraction's (`x → ∞`).
    if a.br_cmp_c(BranchCmp::Gt, 0.0) && (a * x.ln() - x).br_cmp_c(BranchCmp::Lt, -747.0) {
        #[cfg(any(test, feature = "test-support"))]
        GAMMA_UNDERFLOW_RETURNS.with(|c| c.set(c.get() + 1));
        #[cfg(any(test, feature = "test-support"))]
        if GAMMA_UNDERFLOW_ARM_OFF.get() {
            return gamma_pq_body(a, x, series, upper);
        }
        return if series == upper { one } else { T::from_f64(0.0) };
    }
    gamma_pq_body(a, x, series, upper)
}

// Test hooks of `gamma_pq_g`'s underflow arm, per thread: how often it returned, and a
// switch that evaluates the body instead (the arm's bit-identity oracle).
#[cfg(any(test, feature = "test-support"))]
thread_local! {
    pub static GAMMA_UNDERFLOW_RETURNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub static GAMMA_UNDERFLOW_ARM_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`gamma_pq_g`] past its `x ≤ 0` and underflow arms: the series (`series`) or the fraction.
fn gamma_pq_body<T: PkNum>(a: T, x: T, series: bool, upper: bool) -> T {
    let one = T::from_f64(1.0);
    match (series, upper) {
        (true, false) => gamma_p_series(a, x),
        (true, true) => one - gamma_p_series(a, x),
        (false, false) => one - gamma_q_cf(a, x),
        (false, true) => gamma_q_cf(a, x),
    }
}

/// `∂^(i+j) P / ∂aⁱ ∂xʲ` at `(a, x)` — of `Q` when `upper`, which is `1 − P`, so every
/// partial but the value is the negated one of `P` — for `i + j ≤ 4`; `NaN` above, where no
/// layout differentiates (a misuse shows as a non-finite derivative, which the checks
/// reject). The primitive's local derivatives (#2786). Order 4 is the Laplace / AGQ
/// covariance step's: the forward over reverse of a second-order layout (#3619).
///
/// Every partial with an `x` derivative is closed form: `∂P/∂x = h = x^(a−1) e^(−x) / Γ(a)`,
/// so with `g = ln h` (`g_a = ln x − ψ(a)`, `g_x = (a−1)/x − 1`) the others are polynomials in
/// `g`'s partials times `h`. Only the pure-`a` partials need the series, which are taken from
/// [`gamma_pq_g`] over a *one*-variable Taylor polynomial of the order asked (the two-variable
/// one of the order-3 partials carried ten coefficients for four numbers that were needed).
/// A point outside `a, x > 0` takes the two-variable polynomial
/// ([`gamma_pq_partial_taylor`]). The last point's results are kept per thread, as a recorded
/// program asks for several partials at one point in a row, and the pure-`a` polynomial is
/// taken to the highest order the previous point needed, so a program asking order 1, 2, 3
/// then 4 at each point builds it once.
pub fn gamma_pq_partial(a: f64, x: f64, upper: bool, i: u8, j: u8) -> f64 {
    use crate::sens::taylor::Taylor;
    use std::cell::Cell;
    let ord = (i + j) as usize;
    if ord == 0 {
        return gamma_pq_g(a, x, upper);
    }
    if ord > 4 {
        return f64::NAN;
    }
    if !(a > 0.0 && x > 0.0 && a.is_finite() && x.is_finite()) {
        return gamma_pq_partial_taylor(a, x, upper, i, j);
    }
    thread_local! {
        /// `(a, x)` bits, `h`, `ψ(a)`, `ψ′(a)`, `ψ″(a)` (`NaN` until asked).
        static ANA: Cell<(u64, u64, f64, [f64; 3])> = const { Cell::new((0, 0, 0.0, [f64::NAN; 3])) };
        /// `(a, x)` bits, the order built, `[∂a, ∂aa, ∂aaa, ∂aaaa]` of `P`, and the order the
        /// previous point ended at.
        static PURE: Cell<(u64, u64, usize, [f64; 4], usize)> = const { Cell::new((0, 0, 0, [0.0; 4], 1)) };
    }
    let (ka, kx) = (a.to_bits(), x.to_bits());
    let p = if j == 0 {
        let (la, lx, lord, mut d, hint) = PURE.get();
        let (same, mut hint) = (la == ka && lx == kx, hint);
        if !same || lord < i as usize {
            // `c_k = ∂ᵏ P / k!`.
            fn fill<const O: usize, const L: usize>(a: f64, x: f64, d: &mut [f64; 4]) {
                let p = gamma_pq_g(Taylor::<1, O, L>::seed(a, 0), Taylor::constant(x), false);
                const FACT: [f64; 4] = [1.0, 2.0, 6.0, 24.0];
                for (k, f) in FACT.iter().enumerate().take(L - 1) {
                    d[k] = p.c[k + 1] * f;
                }
            }
            let want = if same { (i as usize).max(3) } else { (i as usize).max(hint) };
            if x < a + 1.0 {
                // The power series' own `a`-derivatives, all four at once.
                d = p_series_a_partials(a, x);
            } else {
                match want {
                    1 => fill::<1, 2>(a, x, &mut d),
                    2 => fill::<2, 3>(a, x, &mut d),
                    3 => fill::<3, 4>(a, x, &mut d),
                    _ => fill::<4, 5>(a, x, &mut d),
                }
            }
            if !same {
                hint = lord.max(1);
            }
            PURE.set((ka, kx, want.min(4), d, hint));
        }
        d[i as usize - 1]
    } else {
        let (la, lx, mut h, mut psi) = ANA.get();
        if la != ka || lx != kx {
            h = (x.pln() * (a - 1.0) - x - ln_gamma(a)).pexp();
            psi = [f64::NAN; 3];
        }
        // `ψ⁽ᵏ⁾(a)`, computed once per point.
        let mut poly = |k: usize| {
            if psi[k].is_nan() {
                psi[k] = [digamma, trigamma, tetragamma][k](a);
            }
            psi[k]
        };
        // `g = ln h`'s partials: `g_x`, `g_xx`, `g_xxx`; `g_ax = 1/x`, `g_axx = −1/x²`. Spelled
        // as before order 4 was added, so orders 1–3 keep their bits.
        let xi = 1.0 / x;
        let gx = (a - 1.0) / x - 1.0;
        let gxx = -((a - 1.0) / (x * x));
        let gxxx = 2.0 * (a - 1.0) / (x * x * x);
        // `∂_aⁱ ∂_x^(j−1) h`, `h = ∂P/∂x`.
        let v = match (i, j) {
            (0, 1) => h,
            (0, 2) => h * gx,
            (0, 3) => h * (gx * gx + gxx),
            (0, 4) => h * (gx * gx * gx + 3.0 * gx * gxx + gxxx),
            (1, 1) => h * (x.pln() - poly(0)),
            (1, 2) => h * ((x.pln() - poly(0)) * gx + xi),
            (1, 3) => {
                let ga = x.pln() - poly(0);
                h * (ga * (gx * gx + gxx) + 2.0 * gx * xi - xi * xi)
            }
            (2, 1) => {
                // `h (g_a² + g_aa)`, `g_aa = −ψ′(a)`.
                let ga = x.pln() - poly(0);
                h * (ga * ga - poly(1))
            }
            (2, 2) => {
                let ga = x.pln() - poly(0);
                h * (gx * (ga * ga - poly(1)) + 2.0 * ga * xi)
            }
            _ => {
                // (3, 1): `h (g_a³ + 3 g_a g_aa + g_aaa)`, `g_aaa = −ψ″(a)`.
                let ga = x.pln() - poly(0);
                h * (ga * ga * ga - 3.0 * ga * poly(1) - poly(2))
            }
        };
        ANA.set((ka, kx, h, psi));
        v
    };
    if upper {
        -p
    } else {
        p
    }
}

/// `[∂P/∂a, ∂²P/∂a², ∂³P/∂a³, ∂⁴P/∂a⁴]` of the power series [`gamma_p_series`] (`x < a + 1`),
/// by the series' own recurrences instead of a Taylor polynomial through its loop: with
/// `tₙ = xⁿ / ∏ₖ₌₀ⁿ (a+k)`, `ln tₙ` has `a`-derivatives `−H₁, H₂, −2H₃, 6H₄` in the running
/// sums `Hₘ = Σₖ (a+k)⁻ᵐ`, so those of `tₙ` are `tₙ` times [`log_derivative_polys`] of them;
/// the prefactor `u = e^(a ln x − x − ln Γ(a))` has `ln u` derivatives `ln x − ψ(a)`, `−ψ′(a)`,
/// `−ψ″(a)`, `−ψ‴(a)`. The loop stops on the same value-part test as [`gamma_p_series`].
fn p_series_a_partials(a: f64, x: f64) -> [f64; 4] {
    const EPS: f64 = 1e-15;
    const MAX_ITER: usize = 300;
    let terms = |t: f64, h: [f64; 4]| {
        log_derivative_polys(-h[0], h[1], -2.0 * h[2], 6.0 * h[3]).map(|p| t * p)
    };
    let r = 1.0 / a;
    let mut h = [r, r * r, r * r * r, r * r * r * r];
    let mut del = r;
    let mut s = terms(del, h);
    let mut ap = a;
    for _ in 0..MAX_ITER {
        ap += 1.0;
        del = del * x / ap;
        let r = 1.0 / ap;
        let mut rk = 1.0;
        for hk in h.iter_mut() {
            rk *= r;
            *hk += rk;
        }
        let t = terms(del, h);
        for k in 0..5 {
            s[k] += t[k];
        }
        if del.abs() < s[0].abs() * EPS {
            break;
        }
    }
    let u = gamma_pref(a, x);
    let un =
        log_derivative_polys(x.pln() - digamma(a), -trigamma(a), -tetragamma(a), -pentagamma(a))
            .map(|p| u * p);
    // Leibniz: `∂ᵏ(u·s) = Σ C(k, m) ∂ᵐu ∂^(k−m)s`.
    [
        un[1] * s[0] + un[0] * s[1],
        un[2] * s[0] + 2.0 * un[1] * s[1] + un[0] * s[2],
        un[3] * s[0] + 3.0 * un[2] * s[1] + 3.0 * un[1] * s[2] + un[0] * s[3],
        un[4] * s[0] + 4.0 * un[3] * s[1] + 6.0 * un[2] * s[2] + 4.0 * un[1] * s[3] + un[0] * s[4],
    ]
}

/// [`gamma_pq_partial`] over [`gamma_pq_g`]'s two-variable Taylor polynomial of the order asked:
/// the partials the dual types carry through the same iteration, rounded once more. The
/// fallback outside `a, x > 0`, and the reference the closed forms are tested against.
pub fn gamma_pq_partial_taylor(a: f64, x: f64, upper: bool, i: u8, j: u8) -> f64 {
    use crate::sens::taylor::Taylor;
    use std::cell::Cell;
    let ord = (i + j) as usize;
    if ord == 0 {
        return gamma_pq_g(a, x, upper);
    }
    if ord > 4 {
        return f64::NAN;
    }
    thread_local! {
        /// `(a, x, order)` and the partials of `P` in graded order (`[∂a, ∂x, ∂aa, ∂ax, ∂xx,
        /// ∂aaa, …, ∂xxxx]`, unset past the order).
        static LAST: Cell<(u64, u64, usize, [f64; 14])> = const { Cell::new((0, 0, 0, [0.0; 14])) };
    }
    let (ka, kx) = (a.to_bits(), x.to_bits());
    let (la, lx, lord, mut d) = LAST.get();
    if la != ka || lx != kx || lord < ord {
        // `c_α = ∂^α f / α!` in graded order: `1, a, x, a², ax, x², a³, a²x, ax², x³, a⁴, …`.
        fn fill<const O: usize, const L: usize>(a: f64, x: f64, d: &mut [f64; 14]) {
            let p = gamma_pq_g(Taylor::<2, O, L>::seed(a, 0), Taylor::seed(x, 1), false);
            const FACT: [f64; 14] =
                [1.0, 1.0, 2.0, 1.0, 2.0, 6.0, 2.0, 2.0, 6.0, 24.0, 6.0, 4.0, 6.0, 24.0];
            for (k, f) in FACT.iter().enumerate().take(L - 1) {
                d[k] = p.c[k + 1] * f;
            }
        }
        match ord {
            1 => fill::<1, 3>(a, x, &mut d),
            2 => fill::<2, 6>(a, x, &mut d),
            3 => fill::<3, 10>(a, x, &mut d),
            _ => fill::<4, 15>(a, x, &mut d),
        }
        LAST.set((ka, kx, ord, d));
    }
    let k = graded(i, j) - 1;
    if upper {
        -d[k]
    } else {
        d[k]
    }
}

/// The two-argument special functions a recording type (#2786) records as one primitive each,
/// with their local derivatives from [`Self::partial`]: what a recorded `GammaPq` instruction
/// evaluates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Bivariate {
    /// The regularized lower incomplete gamma `P(a, x)` ([`regularized_gamma_p`]).
    GammaP = 0,
    /// Its complement `Q(a, x)` ([`regularized_gamma_q`]).
    GammaQ = 1,
    /// The transit flip-flop series `S(a, y)` ([`PkNum::transit_series`], #3258).
    TransitSeries = 2,
}

impl Bivariate {
    /// `P` or `Q`.
    pub(crate) fn gamma(upper: bool) -> Self {
        if upper {
            Self::GammaQ
        } else {
            Self::GammaP
        }
    }
    /// The variant of [`Self::index`] (`GammaP` past the last).
    pub(crate) const fn from_index(k: u8) -> Self {
        match k {
            1 => Self::GammaQ,
            2 => Self::TransitSeries,
            _ => Self::GammaP,
        }
    }
    /// The variant's discriminant.
    pub(crate) const fn index(self) -> u8 {
        self as u8
    }
    /// The function at `(a, x)` on any number type (the body a recording type replaces).
    pub(crate) fn value<T: PkNum>(self, a: T, x: T) -> T {
        match self {
            Self::GammaP => a.gamma_pq(x, false),
            Self::GammaQ => a.gamma_pq(x, true),
            Self::TransitSeries => a.transit_series(x),
        }
    }
    /// `∂^(i+j) f / ∂aⁱ ∂xʲ` at `(a, x)` for `i + j ≤ 4`, `NaN` above.
    pub(crate) fn partial(self, a: f64, x: f64, i: u8, j: u8) -> f64 {
        match self {
            Self::GammaP => gamma_pq_partial(a, x, false, i, j),
            Self::GammaQ => gamma_pq_partial(a, x, true, i, j),
            Self::TransitSeries => transit_series_partial(a, x, i, j),
        }
    }
}

/// Index of `∂^(i+j)/∂aⁱ∂yʲ` in a graded partials array `[1, a, y, a², ay, y², a³, a²y, ay², y³,
/// a⁴, …, y⁴]`.
const fn graded(i: u8, j: u8) -> usize {
    let o = (i + j) as usize;
    o * (o + 1) / 2 + j as usize
}

/// The transit flip-flop series (#3258)
///
/// ```text
///   S(a, y) = ₁F₁(1; a+1; −y) = Σⱼ Poisson(j; y) · a/(a+j),
/// ```
///
/// with which the unit-dose convolution of a `Gamma(a, KTR)` absorption density with a
/// disposition exponential `e^{−kt}` is `s^a e^{−s} / Γ(a+1) · S(a, (k − KTR)t)`, `s = KTR·t`,
/// for **every** `k` (`pk::analytical_absorption`). Defined for `a > 0` and every finite `y`.
///
/// On any number type but a recording one this lifts the `f64` partials of
/// [`transit_series_partial`] onto the type by a Taylor polynomial in `(a − a₀, y − y₀)` of the
/// type's jet order: its value is `S(a₀, y₀)` and its jets are the partials, exactly. A
/// recording type records one primitive instead (the loop's length depends on the values). A
/// nested dual over a recording type cannot read the value and fails the recording.
pub(crate) fn transit_series_g<T: PkNum>(a: T, y: T) -> T {
    use crate::sens::num::NonRecRead;
    if T::RECORDS_BRANCHES {
        // A nested dual over the recording type: no value to read, so the recording fails
        // (finite differences for this subject) instead of baking one in.
        return T::from_f64(a.value_read_refused());
    }
    let (a0, y0) = (a.plain(), y.plain());
    // The partials go to fourth order; a jet type of a higher order would get zero jets past it.
    debug_assert!(T::JET_ORDER <= 4, "transit_series lifts partials to fourth order only");
    let ord = T::JET_ORDER.min(4);
    let p = transit_series_partials(a0, y0, ord);
    let c = |i: u8, j: u8| T::from_f64(p[graded(i, j)]);
    let mut f = c(0, 0);
    if ord == 0 {
        return f;
    }
    // The increments' values are exactly zero, so the polynomial's value is `S(a₀, y₀)` and its
    // jets through order `ord` are the partials.
    let da = a - T::from_f64(a0);
    let dy = y - T::from_f64(y0);
    f = f + c(1, 0) * da + c(0, 1) * dy;
    if ord >= 2 {
        let two = T::from_f64(2.0);
        f = f + T::from_f64(0.5)
            * (c(2, 0) * da * da + two * c(1, 1) * da * dy + c(0, 2) * dy * dy);
    }
    if ord >= 3 {
        let three = T::from_f64(3.0);
        f = f + T::from_f64(1.0 / 6.0)
            * (c(3, 0) * da * da * da
                + three * c(2, 1) * da * da * dy
                + three * c(1, 2) * da * dy * dy
                + c(0, 3) * dy * dy * dy);
    }
    if ord >= 4 {
        let (four, six) = (T::from_f64(4.0), T::from_f64(6.0));
        let (da2, dy2) = (da * da, dy * dy);
        f = f + T::from_f64(1.0 / 24.0)
            * (c(4, 0) * da2 * da2
                + four * c(3, 1) * da2 * da * dy
                + six * c(2, 2) * da2 * dy2
                + four * c(1, 3) * da * dy2 * dy
                + c(0, 4) * dy2 * dy2);
    }
    f
}

/// `∂^(i+j) S / ∂aⁱ ∂yʲ` of [`transit_series_g`] at `(a, y)` for `i + j ≤ 4`, `NaN` above: the
/// recorded primitive's local derivatives (order 4: the Laplace / AGQ covariance step, #3619).
pub(crate) fn transit_series_partial(a: f64, y: f64, i: u8, j: u8) -> f64 {
    if i + j > 4 {
        return f64::NAN;
    }
    transit_series_partials(a, y, (i + j) as usize)[graded(i, j)]
}

/// The graded partials of `S` through order `ord`, `[S, Sₐ, S_y, Sₐₐ, Sₐ_y, S_yy, …]` (zero past
/// `ord`). The last point's are kept per thread: a recorded program asks for several partials
/// at one point in a row.
fn transit_series_partials(a: f64, y: f64, ord: usize) -> [f64; 15] {
    use std::cell::Cell;
    thread_local! {
        /// `(a, y)` bits, the order built plus one (`0`: none) and the partials.
        static LAST: Cell<(u64, u64, usize, [f64; 15])> = const { Cell::new((0, 0, 0, [0.0; 15])) };
    }
    let (ka, ky) = (a.to_bits(), y.to_bits());
    let (la, ly, lord, d) = LAST.get();
    if la == ka && ly == ky && lord > ord {
        return d;
    }
    let d = if !(a > 0.0 && a.is_finite() && y.is_finite()) {
        [f64::NAN; 15]
    } else if y >= 0.0 {
        (y >= TRANSIT_ASYMPTOTIC_Y + a)
            .then(|| transit_series_asymptotic(a, y, ord))
            .flatten()
            .unwrap_or_else(|| transit_series_poisson(a, y, ord))
    } else {
        transit_series_kummer(a, -y, ord)
    };
    LAST.set((ka, ky, ord + 1, d));
    d
}

/// `[1, L₁, L₁² + L₂, L₁³ + 3L₁L₂ + L₃, L₁⁴ + 6L₁²L₂ + 4L₁L₃ + 3L₂² + L₄]`: the
/// `a`-derivatives of `g = e^{ln g}` divided by `g`, from the derivatives `L₁ … L₄` of `ln g`.
fn log_derivative_polys(l1: f64, l2: f64, l3: f64, l4: f64) -> [f64; 5] {
    let l11 = l1 * l1;
    [
        1.0,
        l1,
        l11 + l2,
        l11 * l1 + 3.0 * l1 * l2 + l3,
        l11 * l11 + 6.0 * l11 * l2 + 4.0 * l1 * l3 + 3.0 * l2 * l2 + l4,
    ]
}

/// Relative size below which a term no longer changes a sum: the series stop when every
/// derivative order's term is below this times its sum.
const SERIES_EPS: f64 = 1e-17;

/// [`transit_series_partials`] for `y ≥ 0`: the Poisson form. A `y`-derivative is a forward
/// difference in `j` (`∂_y Σ wⱼ cⱼ = Σ wⱼ (cⱼ₊₁ − cⱼ)`, `wⱼ = Poisson(j; y)`), and the `m`-th
/// difference of `cⱼ = a/(a+j)` is `(−1)ᵐ m! a / ∏ᵢ₌₀ᵐ (a+j+i)`: one sign for every `j`, so no
/// sum cancels (the recursion in `S(a+1, y)` loses up to 1e-9 at `y = 1270`, plan amendment
/// row 2). The `a`-derivatives of each term come from those of its logarithm. Summed outward
/// from the Poisson mode with the weights carried multiplicatively, so the count is `O(√y)`
/// and `e^{−y}` never underflows on its own.
fn transit_series_poisson(a: f64, y: f64, ord: usize) -> [f64; 15] {
    #[cfg(test)]
    TRANSIT_POISSON_SUMS.with(|c| c.set(c.get() + 1));
    let mut acc = [0.0; 15];
    let mode = y.floor();
    let ln_w_mode = if mode == 0.0 { -y } else { -y + mode * y.pln() - ln_gamma(mode + 1.0) };
    let w_mode = ln_w_mode.pexp();
    // Adds term `j` with weight `w`; returns its largest size relative to its order's sum.
    let mut add = |j: f64, w: f64| -> f64 {
        let mut worst: f64 = 0.0;
        // `∏ (a+j+i)` and the power sums of `1/(a+j+i)` over `i = 0..=m`, grown with `m`.
        let (mut prod, mut h1, mut h2, mut h3, mut h4) = (1.0, 0.0, 0.0, 0.0, 0.0);
        let mut fact = 1.0;
        for m in 0..=ord {
            let r = 1.0 / (a + j + m as f64);
            prod /= a + j + m as f64;
            h1 += r;
            h2 += r * r;
            h3 += r * r * r;
            h4 += r * r * r * r;
            if m > 0 {
                fact *= -(m as f64);
            }
            let g = fact * a * prod;
            let (ra, ra2) = (1.0 / a, 1.0 / (a * a));
            let polys = log_derivative_polys(
                ra - h1,
                h2 - ra2,
                2.0 * ra2 * ra - 2.0 * h3,
                6.0 * h4 - 6.0 * ra2 * ra2,
            );
            for (p, poly) in polys.iter().enumerate().take(ord - m + 1) {
                acc[graded(p as u8, m as u8)] += w * g * poly;
            }
            let rel = (w * g).abs() / acc[graded(0, m as u8)].abs();
            worst = worst.max(rel); // nan-ok: `acc` holds a positive weight times `g ≠ 0`
        }
        worst
    };
    add(mode, w_mode);
    // Upward from the mode, past `y + 3` and until no order changes.
    let (mut j, mut w) = (mode, w_mode);
    for _ in 0..1_000_000 {
        w *= y / (j + 1.0);
        j += 1.0;
        if add(j, w) < SERIES_EPS && j > y + 3.0 {
            break;
        }
    }
    // Downward to `j = 0`, or until no order changes below `y − 3`.
    let (mut j, mut w) = (mode, w_mode);
    while j > 0.0 {
        w *= j / y;
        j -= 1.0;
        if add(j, w) < SERIES_EPS && j < y - 3.0 {
            break;
        }
    }
    acc
}

// Test hook: how often the Poisson sum ran, per thread (the large-`y` expansion's routing test).
#[cfg(test)]
thread_local! {
    pub(crate) static TRANSIT_POISSON_SUMS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `y − a` from which [`transit_series_partials`] takes the large-`y` expansion: its neglected
/// term is `Γ(a)·e^{−y}·y^{1−a}` relative to `S`, and the smallest term of the `a`-derivative series
/// (which diverge, unlike the value's for integer `a`) is `~e^{−y}·y^{3/2}`: both below 1e-18 there
/// (at `y = 41` the latter is 1e-15, above the 1e-17 stop, so the expansion declines). The
/// Poisson sum it replaces needs `O(√y)` terms (thousands at the `y ~ 1e4` an inner screen's
/// extreme η reaches).
const TRANSIT_ASYMPTOTIC_Y: f64 = 50.0;

/// [`transit_series_partials`] for large `y`: the asymptotic expansion
/// `S ~ Σₛ a·(1−a)ₛ·y^{−s−1}` (Kummer's `M(1, a+1, −y)`, DLMF 13.7.2, whose second, `e^{−y}`
/// series is below `e^{−50}` relative from `y ≥ 50 + a`). For integer `a` the value's series
/// terminates. Each coefficient `a·(1−a)ₛ` is carried as a Taylor polynomial in `a` to fourth
/// order — the product's zero factor at integer `a` has nonzero `a`-derivatives, which a
/// logarithmic derivative would lose — and `y^{−s−1}` is differentiated exactly. `None` when
/// the terms are not negligible within 400 (a diverging tail; the caller sums the Poisson form).
fn transit_series_asymptotic(a: f64, y: f64, ord: usize) -> Option<[f64; 15]> {
    const FACT: [f64; 5] = [1.0, 1.0, 2.0, 6.0, 24.0];
    let mut acc = [0.0; 15];
    // `a·(1−a)ₛ` as `Σₖ p[k]·δaᵏ`, starting from `a = a₀ + δa`.
    let mut p = [a, 1.0, 0.0, 0.0, 0.0];
    // `y^{−s−1}`.
    let mut ypow = 1.0 / y;
    for s in 0..400_usize {
        let sf = s as f64;
        // `(−1)ᵐ (s+1)…(s+m) · y^{−s−1−m}`, grown with `m`.
        let (mut dy, mut worst) = (ypow, 0.0_f64);
        for m in 0..=ord {
            if m > 0 {
                dy *= -(sf + m as f64) / y;
            }
            for i in 0..=ord - m {
                let term = FACT[i] * p[i] * dy;
                acc[graded(i as u8, m as u8)] += term;
                // Against the value-order sum of the same `y`-order: a partial in `a` can be
                // zero (at integer `a`) where its terms are not.
                worst = worst.max(term.abs() / acc[graded(0, m as u8)].abs()); // nan-ok: positive sum
            }
        }
        if worst < SERIES_EPS {
            return Some(acc);
        }
        let u = 1.0 - a + sf;
        for k in (1..5).rev() {
            p[k] = p[k] * u - p[k - 1];
        }
        p[0] *= u;
        ypow /= y;
    }
    None
}

/// [`transit_series_partials`] for `y = −z < 0`: the Kummer series
/// `S = ₁F₁(1; a+1; z) = Σₙ Tₙ zⁿ`, `Tₙ = 1/∏ᵢ₌₁ⁿ (a+i)`, whose every term is positive (the
/// Poisson form alternates there). `∂_y = −∂_z`, and `∂_zᵐ S = Σ_{n≥m} Tₙ · n!/(n−m)! · z^{n−m}`;
/// the `a`-derivatives of `Tₙ` come from its logarithm, `−Σ ln(a+i)`. Reached only inside the
/// seam band below `KTR` (`pk::analytical_absorption`), where `z ≤ δ·KTR·t`.
fn transit_series_kummer(a: f64, z: f64, ord: usize) -> [f64; 15] {
    let mut acc = [0.0; 15];
    // `q[m] = Tₙ z^{n−m}` once `n ≥ m`.
    let mut q = [0.0; 5];
    let (mut t, mut h1, mut h2, mut h3, mut h4) = (1.0, 0.0, 0.0, 0.0, 0.0);
    for n in 0..1_000_000_usize {
        let nf = n as f64;
        if n > 0 {
            let r = 1.0 / (a + nf);
            t *= r;
            h1 += r;
            h2 += r * r;
            h3 += r * r * r;
            h4 += r * r * r * r;
        }
        let polys = log_derivative_polys(-h1, h2, -2.0 * h3, 6.0 * h4);
        let mut worst: f64 = 0.0;
        // `n!/(n−m)!`, grown with `m`.
        let mut falling = 1.0;
        for m in 0..=ord.min(n) {
            if m > 0 {
                falling *= nf - (m - 1) as f64;
            }
            q[m] = if n == m { t } else { q[m] * z / (a + nf) };
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            let term = sign * q[m] * falling;
            for (p, poly) in polys.iter().enumerate().take(ord - m + 1) {
                acc[graded(p as u8, m as u8)] += term * poly;
            }
            worst = worst.max(term.abs() / acc[graded(0, m as u8)].abs()); // nan-ok: a positive sum
        }
        if n >= ord && nf > z + 3.0 && worst < SERIES_EPS {
            break;
        }
    }
    acc
}

/// Largest ν for which [`chi_squared_inv_cdf`] is validated (see its docs).
pub const CHI_SQ_INV_MAX_NU: f64 = 1000.0;

/// Inverse CDF (quantile) of the χ² distribution with `nu > 0` degrees of freedom: the `x ≥ 0`
/// with `P(ν/2, x/2) = p`. Maps a quasi-random uniform onto the Student-t scale-mixing variable
/// in importance sampling (#1965), so the whole t draw comes from the Sobol point. `f64`-only;
/// not on any gradient path.
///
/// Safeguarded Newton on `y = x/2`, started from Wilson–Hilferty and kept inside a bracket that
/// bisection falls back on. The upper half (`p > ½`) solves `Q(a, y) = 1 − p` so the far upper
/// tail keeps its precision where `1 − P` would cancel.
///
/// **Valid for `ν ≤` [`CHI_SQ_INV_MAX_NU`].** The incomplete-gamma series and continued fraction
/// it inverts are capped at 300 iterations and need `O(√ν)` of them, so above that the
/// residual is a truncated CDF: measured against Wilson–Hilferty, the median is right to 7e-8 at
/// ν = 1000, drifts at ν = 1e4, and comes back as `ν + 2` at ν ≥ 3e4. Callers keep ν inside the
/// bound (`impmap::check_sobol_config`).
pub fn chi_squared_inv_cdf(nu: f64, p: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let a = 0.5 * nu;
    let upper = p > 0.5;
    let target = if upper { 1.0 - p } else { p };
    // Residual in the orientation that keeps precision: increasing in y.
    let resid = |y: f64| -> f64 {
        if upper {
            target - regularized_gamma_q(a, y)
        } else {
            regularized_gamma_p(a, y) - target
        }
    };
    let ln_gamma_a = ln_gamma(a);
    let pdf = |y: f64| -> f64 { ((a - 1.0) * y.pln() - y - ln_gamma_a).pexp() };

    // Wilson–Hilferty start (x = 2y), floored for the far lower tail.
    let z = normal_inv_cdf(p);
    let c = 2.0 / (9.0 * nu);
    let wh = nu * (1.0 - c + z * c.sqrt()).powi(3);
    let mut y = if wh > 0.0 { 0.5 * wh } else { 1e-3 * a.max(1e-3) };

    // Bracket [lo, hi] with resid(lo) < 0 < resid(hi).
    let mut lo = 0.0_f64;
    let mut hi = y.max(1.0);
    while resid(hi) < 0.0 {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..100 {
        let r = resid(y);
        if r == 0.0 {
            break;
        }
        if r < 0.0 {
            lo = y;
        } else {
            hi = y;
        }
        let d = pdf(y);
        let newton = if d > 0.0 && d.is_finite() { y - r / d } else { f64::NAN };
        let next =
            if newton.is_finite() && newton > lo && newton < hi { newton } else { 0.5 * (lo + hi) };
        if (next - y).abs() <= 1e-14 * y.max(1e-300) {
            y = next;
            break;
        }
        y = next;
    }
    2.0 * y
}

/// Shared prefactor `x^a · e^{−x} / Γ(a) = exp(a·ln x − x − ln Γ(a))` of both the
/// series and the continued fraction. Caller guarantees `x > 0`, `a > 0`.
fn gamma_pref<T: PkNum>(a: T, x: T) -> T {
    (a * x.ln() - x - a.ln_gamma()).exp()
}

/// Power series for `P(a, x)`, used when `x < a + 1`:
/// `P = pref · Σ_{n≥0} xⁿ / [a(a+1)…(a+n)]`, with term₀ = 1/a and
/// termₙ = termₙ₋₁ · x/(a+n). Converges in `O(x)` terms in this regime.
fn gamma_p_series<T: PkNum>(a: T, x: T) -> T {
    const EPS: f64 = 1e-15;
    const MAX_ITER: usize = 300;
    let one = T::from_f64(1.0);
    let mut ap = a;
    let mut del = one / a;
    let mut sum = del;
    for _ in 0..MAX_ITER {
        ap = ap + one;
        del = del * x / ap;
        sum = sum + del;
        // Convergence is judged on the value part; the dual jets of `sum` are
        // resolved at least as tightly (the per-term derivatives decay with the
        // term), and the gradient-agreement tests confirm it.
        if del.abs().br_cmp(BranchCmp::Lt, sum.abs() * T::from_f64(EPS)) {
            break;
        }
    }
    sum * gamma_pref(a, x)
}

/// Lentz's continued fraction for the upper incomplete gamma `Q(a, x)`, used when `x ≥ a + 1`;
/// the caller returns `P = 1 − Q`. `aₙ = −n·(n − a)`, `bₙ = x + 1 − a + 2n`.
///
/// `x = +∞` returns `Q = 0` exactly (so `P = 1`) with a zero jet, the true limit (the Gamma tail
/// and its `a`-sensitivity both vanish). Without it the prefactor `exp(−x + a·ln x − ln Γ(a))`
/// is `exp(−∞ + ∞) = NaN`. This is the one gate behind every `Φ` here (#2762): [`erf_g`] /
/// [`erfc_g`] square their argument, so any `|z| ≳ 1.9e154` reaches here as `x = +∞`, and
/// `normal_cdf(±∞)` (or of a huge finite `z`) was `NaN`, taking `log_normal_cdf`, an M3 censored
/// term and the `pnorm` expression function with it. Every finite `x` takes the iteration below
/// unchanged.
///
/// The limit holds only for a shape in the domain `0 < a < ∞`: a `NaN` shape (a transit `n` gone
/// `NaN`) or `a = ∞` (`P(∞, ∞)` is indeterminate) falls through to the iteration and stays
/// `NaN`, not a confident `P = 1` (#2767).
fn gamma_q_cf<T: PkNum>(a: T, x: T) -> T {
    if x.br_cmp_c(BranchCmp::Eq, f64::INFINITY)
        && a.br_cmp_c(BranchCmp::Gt, 0.0)
        && a.br_abs_lt(f64::INFINITY)
    {
        return T::from_f64(0.0);
    }
    const EPS: f64 = 1e-15;
    const FPMIN: f64 = 1e-300;
    const MAX_ITER: usize = 300;
    /// Consecutive converged steps required before breaking. Numerical Recipes
    /// breaks the f64 CF on a single `|del−1| < EPS` step, but **differentiating**
    /// the truncated CF needs more care: near the switch `x ≈ a + 1` the CF *value*
    /// converges several iterations before its parameter-derivative jets (`∂/∂a`,
    /// `∂²/∂a²`) do, and the single-step test can even fire at iteration 1 for
    /// integer `a` — there `aₙ = −n·(n − a) = 0` makes `del ≡ 1` while the value is
    /// exact only by coincidence and the jet is far from converged. Requiring the
    /// step to stay converged for a sustained streak runs the extra iterations the
    /// jets need (empirically ≤ ~95 total at the worst near-seam point; the FD
    /// gradient floor ~3e-9 is reached by a streak of 15, so 20 carries margin).
    const SETTLE: usize = 20;
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let mut b = x + one - a;
    let mut c = T::from_f64(1.0 / FPMIN);
    let mut d = one / b;
    let mut h = d;
    let mut settled = 0usize;
    for i in 1..=MAX_ITER {
        let ai = T::from_f64(i as f64);
        let an = -ai * (ai - a); // aₙ = −n·(n − a)
        b = b + two;
        d = an * d + b;
        // Guard a vanishing denominator (Lentz). This fires with probability ~0 for
        // valid `a, x` (here `d, c` are O(1)); the constant rescue zeros the local
        // jet, but the flat region is never reached on the tested paths.
        if d.br_abs_lt(FPMIN) {
            d = T::from_f64(FPMIN);
        }
        c = b + an / c;
        if c.br_abs_lt(FPMIN) {
            c = T::from_f64(FPMIN);
        }
        d = one / d;
        let del = d * c;
        h = h * del;
        if (del - one).br_abs_lt(EPS) {
            settled += 1;
            if settled >= SETTLE {
                break;
            }
        } else {
            settled = 0;
        }
    }
    h * gamma_pref(a, x)
}

#[cfg(test)]
pub mod tests {
    /// `pentagamma` is `tetragamma`'s derivative (central FD, both sides of the reflection) and
    /// hits ψ‴(1) = π⁴/15.
    #[test]
    fn pentagamma_is_the_derivative_of_tetragamma_and_hits_its_known_value() {
        let want = std::f64::consts::PI.powi(4) / 15.0;
        assert!((pentagamma(1.0) - want).abs() < 1e-9 * want, "{}", pentagamma(1.0));
        for x in [-1.3, -0.4, 0.2, 0.7, 1.0, 2.5, 7.0, 31.0] {
            let h = 1e-4 * (1.0 + f64::abs(x));
            let fd = (tetragamma(x + h) - tetragamma(x - h)) / (2.0 * h);
            let got = pentagamma(x);
            assert!(
                got.is_finite() && (got - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                "x = {x}: pentagamma {got} vs FD {fd}"
            );
        }
    }

    use super::*;
    use approx::assert_relative_eq;

    /// `x` with `a·ln x − x = t`: on the fraction's side (`x > a + 1`) by Newton from `-t`, on
    /// the series side (`x → 0`) by the fixed point `x = exp((t + x)/a)`.
    fn x_at_exponent(a: f64, t: f64, large: bool) -> f64 {
        let mut x = if large { -t } else { (t / a).exp() };
        for _ in 0..60 {
            x = if large { x - (a * x.ln() - x - t) / (a / x - 1.0) } else { ((t + x) / a).exp() };
        }
        x
    }

    /// Jet coefficients equal: `==` (so `±0` match) or the same bits (so a `NaN` matches itself).
    fn jets_eq(x: &[f64], y: &[f64]) -> bool {
        x.len() == y.len() && x.iter().zip(y).all(|(a, b)| a == b || a.to_bits() == b.to_bits())
    }

    /// `gamma_pq_g` with its underflow arm switched off: the series or the fraction itself.
    fn without_arm<T: PkNum>(f: impl FnOnce() -> T) -> T {
        GAMMA_UNDERFLOW_ARM_OFF.set(true);
        let v = f();
        GAMMA_UNDERFLOW_ARM_OFF.set(false);
        v
    }

    /// #3234 step 5: where the prefactor `exp(a·ln x − x − lnΓ(a))` underflows, the arm returns
    /// the side's limit, and that is the body's value bit for bit, with jets `==` (±0 equal),
    /// under `f64`, `Dual2` and `Taylor`, on both sides of the bound and on both of the
    /// series/fraction sides. The `−742` points are where the series' `P` is still a nonzero
    /// subnormal, so a bound loosened past them (`−740`) answers `0` there and reddens.
    /// (`a = 0.5` has no such point: `0.5·ln x ≥ −372.2` for every positive `f64`; the series
    /// points use `a = 1` and `a = 1.4616`, `lnΓ`'s minimum.)
    #[test]
    fn gamma_underflow_arm_is_the_body_bit_for_bit() {
        use crate::sens::dual2::Dual2;
        use crate::sens::taylor::Taylor;
        let mut cases = Vec::new();
        for a in [0.5, 1.0, 4.11, 30.0] {
            for t in [-746.0, -748.0] {
                cases.push((a, x_at_exponent(a, t, true), t < -747.0));
            }
        }
        for a in [4.11, 30.0] {
            for t in [-746.0, -748.0] {
                cases.push((a, x_at_exponent(a, t, false), t < -747.0));
            }
        }
        let mut subnormal = 0;
        for a in [1.0, 1.4616] {
            let x = x_at_exponent(a, -742.0, false);
            let p = gamma_pq_g(a, x, false);
            assert!(p > 0.0 && p < f64::MIN_POSITIVE, "a = {a}: P = {p:e} is not a subnormal");
            subnormal += 1;
            cases.push((a, x, false));
        }
        assert_eq!(subnormal, 2);
        // `a < 0`: below the bound, but the `lnΓ ≥ −0.1215` premise fails, and the body's value
        // (measured `NaN`) is not the limit, so the arm must not fire (its `a > 0` gate).
        let (a_neg, x_neg) = (-100.5, x_at_exponent(-100.5, -748.0, true));
        let q_neg = without_arm(|| gamma_pq_g(a_neg, x_neg, true));
        assert_ne!(q_neg.to_bits(), 0.0f64.to_bits(), "a < 0: the body's Q is the limit");
        cases.push((a_neg, x_neg, true));
        for &(a, x, below) in &cases {
            let u = a * x.ln() - x;
            assert!(x.is_finite() && x > 0.0, "a = {a}: x = {x}");
            assert_eq!(u < -747.0, below, "a = {a}, x = {x:e}: a·ln x − x = {u}");
            let fires = below && a > 0.0;
            for upper in [false, true] {
                GAMMA_UNDERFLOW_RETURNS.set(0);
                let v = gamma_pq_g(a, x, upper);
                assert_eq!(GAMMA_UNDERFLOW_RETURNS.get() > 0, fires, "a = {a}, u = {u}: arm");
                let body = without_arm(|| gamma_pq_g(a, x, upper));
                assert_eq!(v.to_bits(), body.to_bits(), "f64 a = {a}, u = {u}, upper = {upper}");

                let d = |x| gamma_pq_g(Dual2::<2>::var(a, 0), Dual2::<2>::var(x, 1), upper);
                let (dv, db) = (d(x), without_arm(|| d(x)));
                assert_eq!(dv.value.to_bits(), db.value.to_bits(), "Dual2 a = {a}, u = {u}");
                let flat = |d: &Dual2<2>| [d.grad.to_vec(), d.hess.concat()].concat();
                assert!(jets_eq(&flat(&dv), &flat(&db)), "Dual2 jets a = {a}, u = {u}");

                let ty = |x| gamma_pq_g(Taylor::<1, 3, 4>::seed(a, 0), Taylor::constant(x), upper);
                let (tv, tb) = (ty(x), without_arm(|| ty(x)));
                assert_eq!(tv.c[0].to_bits(), tb.c[0].to_bits(), "Taylor a = {a}, u = {u}");
                assert!(
                    jets_eq(&tv.c, &tb.c),
                    "Taylor jets a = {a}, u = {u}: {:?} vs {:?}",
                    tv.c,
                    tb.c
                );
            }
        }
    }

    #[test]
    fn erf_zero() {
        // A&S 7.1.26 is a max-error-1.5e-7 rational approximation; erf(0) is
        // close to but not exactly zero.
        assert!(erf(0.0).abs() < 2e-7);
    }

    #[test]
    fn erf_one() {
        // erf(1) = 0.8427007929... — A&S 7.1.26 matches to ~1.5e-7.
        let v = erf(1.0);
        assert!((v - 0.842_700_792_949_715).abs() < 2e-7, "got {}", v);
    }

    #[test]
    fn erf_symmetry() {
        for &x in &[0.1, 0.5, 1.0, 2.0, 3.5] {
            assert_relative_eq!(erf(-x), -erf(x), epsilon = 1e-12);
        }
    }

    #[test]
    fn erf_bounds() {
        assert!(erf(-10.0) > -1.0 - 1e-6);
        assert!(erf(-10.0) < -1.0 + 1e-6);
        assert!(erf(10.0) < 1.0 + 1e-6);
        assert!(erf(10.0) > 1.0 - 1e-6);
    }

    #[test]
    fn normal_cdf_zero() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 2e-7);
    }

    #[test]
    fn normal_cdf_standard_values() {
        // Φ(1.96) ≈ 0.975 (classic) — allow A&S 1.5e-7 error.
        assert!((normal_cdf(1.96) - 0.975).abs() < 1e-5);
        assert!((normal_cdf(-1.96) - 0.025).abs() < 1e-5);
    }

    #[test]
    fn normal_inv_cdf_known_quantiles() {
        // Standard quantiles — Acklam's rational approximation, ~1.15e-9.
        assert_relative_eq!(normal_inv_cdf(0.975), 1.959_963_98, epsilon = 1e-6);
        assert_relative_eq!(normal_inv_cdf(0.025), -1.959_963_98, epsilon = 1e-6);
        assert_relative_eq!(normal_inv_cdf(0.5), 0.0, epsilon = 1e-9);
        assert_relative_eq!(normal_inv_cdf(0.9), 1.281_551_57, epsilon = 1e-6);
        assert_relative_eq!(normal_inv_cdf(0.1), -1.281_551_57, epsilon = 1e-6);
    }

    #[test]
    fn normal_inv_cdf_inverts_normal_cdf() {
        // Round-trip Φ⁻¹(Φ(z)) ≈ z across the central region and into the tails.
        // The tolerance is set by normal_cdf's A&S error (~1.5e-7), amplified by
        // 1/φ(z) in the tails — not by normal_inv_cdf, which is good to ~1e-9.
        for &z in &[-3.5, -2.0, -0.7, 0.0, 0.4, 1.5, 3.0] {
            let round = normal_inv_cdf(normal_cdf(z));
            assert_relative_eq!(round, z, epsilon = 1e-4);
        }
    }

    #[test]
    fn normal_inv_cdf_edge_cases() {
        assert_eq!(normal_inv_cdf(0.0), f64::NEG_INFINITY);
        assert_eq!(normal_inv_cdf(1.0), f64::INFINITY);
        assert_eq!(normal_inv_cdf(-0.1), f64::NEG_INFINITY);
        assert_eq!(normal_inv_cdf(1.1), f64::INFINITY);
    }

    /// `inv_mills(z) = φ/Φ` is what the M3 kernels use as the derivative of
    /// `log_normal_cdf`, so it must be the slope of that very function — not of a nearby
    /// one. Richardson of the central difference (truncation `O(h⁴)`) across both tails and
    /// the `z = −37` branch switch. Over the A&S Φ this was off by up to ~1e-5 relative
    /// (#2482); measured worst now: see the `eprintln!`.
    #[test]
    fn inv_mills_is_the_slope_of_log_normal_cdf() {
        let d = |z: f64, h: f64| (log_normal_cdf(z + h) - log_normal_cdf(z - h)) / (2.0 * h);
        let mut worst = 0.0f64;
        let zs = (0..=56)
            .map(|k| -9.0 + 0.25 * k as f64)
            .chain([-20.0, -36.5, -36.99, -37.01, -37.5, -40.0]);
        for z in zs {
            let h = 1e-3;
            let r = (4.0 * d(z, h / 2.0) - d(z, h)) / 3.0;
            let m = inv_mills(z);
            assert!(m.is_finite() && r.is_finite(), "z = {z}: {m} vs {r}");
            // The difference quotient's own rounding is ~`ε/h` in absolute terms (≈1e-13
            // where Φ → 1 and the slope is ~1e-6), hence the absolute floor.
            let gap = (m - r).abs();
            let rel = gap / m.abs();
            if gap > 1e-12 {
                worst = worst.max(rel);
            }
            assert!(
                gap < 1e-8 * m.abs() + 1e-12,
                "z = {z}: inv_mills {m:.12e}, slope {r:.12e}, rel {rel:.2e}"
            );
        }
        eprintln!("inv_mills vs slope of log_normal_cdf, worst relative {worst:.3e}");
    }

    #[test]
    fn log_normal_cdf_matches_direct_for_moderate_z() {
        // For z > -5 the two branches should agree closely.
        for &z in &[-4.99, -3.0, -1.0, 0.0, 1.0, 3.0] {
            let direct = normal_cdf(z).ln();
            let stable = log_normal_cdf(z);
            assert_relative_eq!(direct, stable, epsilon = 1e-4);
        }
    }

    #[test]
    fn log_normal_cdf_stable_at_extreme_negative() {
        // At z = -20 the `½·(1 + erf)` form underflows to zero; the incomplete-gamma
        // tail keeps Φ ≈ 2.8e-89, so log Φ ≈ -203.92.
        let v = log_normal_cdf(-20.0);
        assert!(v.is_finite(), "log_normal_cdf(-20) must be finite");
        assert!((v - (-203.917)).abs() < 0.01, "expected ≈ -203.917, got {}", v);
    }

    #[test]
    fn log_normal_cdf_is_monotone_increasing() {
        let mut prev = log_normal_cdf(-30.0);
        for z in [-25.0, -20.0, -10.0, -5.5, -5.01, -4.99, -2.0, 0.0, 2.0].iter() {
            let v = log_normal_cdf(*z);
            assert!(v >= prev - 1e-6, "non-monotone at z={}: {} < {}", z, v, prev);
            prev = v;
        }
    }

    #[test]
    fn ln_gamma_integer_factorials() {
        // ln Γ(n+1) = ln(n!). Includes the near-zero cases (0! = 1! = 1).
        let cases = [
            (1.0, 0.0),                    // 0! = 1
            (2.0, 0.0),                    // 1! = 1
            (3.0, std::f64::consts::LN_2), // 2! = 2
            (5.0, 24.0_f64.ln()),          // 4! = 24
            (6.0, 120.0_f64.ln()),         // 5! = 120
            (11.0, 3_628_800.0_f64.ln()),  // 10! = 3628800
        ];
        for (x, want) in cases {
            assert_relative_eq!(ln_gamma(x), want, epsilon = 1e-9, max_relative = 1e-10);
        }
    }

    #[test]
    fn ln_gamma_half_integers_closed_form() {
        // ln Γ(1/2) = ln √π (main branch, x = 0.5 exactly).
        assert_relative_eq!(ln_gamma(0.5), 0.5 * std::f64::consts::PI.ln(), epsilon = 1e-12);
        // ln Γ(3/2) = ln(√π / 2).
        assert_relative_eq!(
            ln_gamma(1.5),
            (std::f64::consts::PI.sqrt() / 2.0).ln(),
            epsilon = 1e-12
        );
    }

    #[test]
    fn ln_gamma_reflection_branch_small_x() {
        // x < 0.5 exercises the reflection formula. ln Γ(1/4) = 1.2880225246980776.
        assert_relative_eq!(ln_gamma(0.25), 1.288_022_524_698_077_6, epsilon = 1e-9);
    }

    #[test]
    fn ln_gamma_recurrence() {
        // Functional equation: ln Γ(x+1) = ln Γ(x) + ln x (spans both branches).
        for &x in &[0.3, 0.7, 1.0, 2.5, 4.2, 9.0] {
            assert_relative_eq!(
                ln_gamma(x + 1.0),
                ln_gamma(x) + x.ln(),
                epsilon = 1e-9,
                max_relative = 1e-10
            );
        }
    }

    #[test]
    fn ln_gamma_large_argument_no_overflow() {
        // Γ(100) overflows f64, but ln Γ(100) = 359.1342053695754 is finite.
        let v = ln_gamma(100.0);
        assert!(v.is_finite());
        assert_relative_eq!(v, 359.134_205_369_575_4, max_relative = 1e-11);
    }

    #[test]
    fn ln_gamma_legendre_duplication() {
        // Legendre duplication formula — an independent identity that needs no
        // external reference table and exercises both branches (z = 0.3 takes
        // the reflection path):
        //   ln Γ(z) + ln Γ(z+½) = (1−2z)·ln2 + ½·ln π + ln Γ(2z).
        let ln2 = std::f64::consts::LN_2;
        let half_ln_pi = 0.5 * std::f64::consts::PI.ln();
        for &z in &[0.3, 0.7, 1.3, 2.0, 3.5, 6.1] {
            let lhs = ln_gamma(z) + ln_gamma(z + 0.5);
            let rhs = (1.0 - 2.0 * z) * ln2 + half_ln_pi + ln_gamma(2.0 * z);
            assert_relative_eq!(lhs, rhs, epsilon = 1e-9, max_relative = 1e-10);
        }
    }

    #[test]
    fn digamma_known_values() {
        // ψ(1) = −γ, ψ(2) = 1 − γ, ψ(½) = −γ − 2 ln 2.
        let gamma = std::f64::consts::EULER_GAMMA;
        let ln2 = std::f64::consts::LN_2;
        assert_relative_eq!(digamma(1.0), -gamma, max_relative = 1e-10);
        assert_relative_eq!(digamma(2.0), 1.0 - gamma, max_relative = 1e-10);
        assert_relative_eq!(digamma(0.5), -gamma - 2.0 * ln2, max_relative = 1e-10);
    }

    #[test]
    fn trigamma_known_values() {
        // ψ′(1) = π²/6, ψ′(2) = π²/6 − 1, ψ′(½) = π²/2.
        let pi = std::f64::consts::PI;
        assert_relative_eq!(trigamma(1.0), pi * pi / 6.0, max_relative = 1e-9);
        assert_relative_eq!(trigamma(2.0), pi * pi / 6.0 - 1.0, max_relative = 1e-9);
        assert_relative_eq!(trigamma(0.5), pi * pi / 2.0, max_relative = 1e-9);
    }

    #[test]
    fn tetragamma_matches_fd_of_trigamma_incl_reflection() {
        for &x in &[0.2, 0.45, 0.7, 1.0, 2.5, 7.0, 31.0] {
            let h = 1e-5 * (1.0 + x);
            let fd = (trigamma(x + h) - trigamma(x - h)) / (2.0 * h);
            let t = tetragamma(x);
            assert!(
                (t - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                "x = {x}: tetragamma {t} vs FD {fd}"
            );
        }
        // Known value: ψ″(1) = −2ζ(3).
        assert!((tetragamma(1.0) + 2.0 * 1.202_056_903_159_594_2).abs() < 1e-9);
    }

    #[test]
    fn digamma_trigamma_recurrence() {
        // ψ(x+1) = ψ(x) + 1/x ; ψ′(x+1) = ψ′(x) − 1/x².
        for &x in &[0.7, 1.3, 3.0, 6.5] {
            assert_relative_eq!(digamma(x + 1.0), digamma(x) + 1.0 / x, max_relative = 1e-11);
            assert_relative_eq!(
                trigamma(x + 1.0),
                trigamma(x) - 1.0 / (x * x),
                max_relative = 1e-10
            );
        }
    }

    /// digamma/trigamma must be the finite-difference derivatives of `ln_gamma`,
    /// including the reflection branch (x < 0.5) where `ln_gamma` flips to the sine
    /// form — the branch the transit path never hits but correctness still demands.
    #[test]
    fn digamma_trigamma_match_fd_of_ln_gamma_incl_reflection() {
        for &x in &[0.2, 0.35, 0.8, 1.0, 2.5, 5.0, 12.0, 15.0] {
            let h1 = 1e-6;
            let fd1 = (ln_gamma(x + h1) - ln_gamma(x - h1)) / (2.0 * h1);
            assert_relative_eq!(digamma(x), fd1, max_relative = 1e-5, epsilon = 1e-8);
            let h2 = 1e-4;
            let fd2 = (digamma(x + h2) - digamma(x - h2)) / (2.0 * h2);
            assert_relative_eq!(trigamma(x), fd2, max_relative = 1e-5, epsilon = 1e-8);
        }
    }

    /// digamma/trigamma must be continuous across the `x = 0.5` branch seam
    /// (reflection below, Lanczos at/above) — a wrong reflection constant or sign
    /// surfaces as a jump here, which neither side's anchor alone catches. The two
    /// sides differ only by `O(ψ′)·2ε` / `O(ψ″)·2ε`; a real discontinuity is O(1).
    #[test]
    fn digamma_trigamma_continuous_across_reflection_seam() {
        let eps = 1e-7;
        assert_relative_eq!(digamma(0.5 - eps), digamma(0.5 + eps), epsilon = 1e-5);
        assert_relative_eq!(trigamma(0.5 - eps), trigamma(0.5 + eps), epsilon = 1e-4);
    }

    /// `P(a, x)` against two independent closed forms, spanning both algorithm
    /// branches (`x < a+1` series, `x ≥ a+1` continued fraction):
    /// `P(1, x) = 1 − e^{−x}` (exponential CDF) and `P(½, x) = erf(√x)`.
    #[test]
    fn regularized_gamma_p_matches_closed_forms() {
        for &x in &[0.05_f64, 0.5, 1.0, 1.9, 2.0, 3.0, 8.0, 20.0] {
            let want = 1.0 - (-x).exp();
            assert_relative_eq!(
                regularized_gamma_p::<f64>(1.0, x),
                want,
                epsilon = 1e-12,
                max_relative = 1e-12
            );
        }
        // P(1/2, x) = erf(√x); tolerance set by erf's A&S ~1.5e-7 error.
        for &x in &[0.1, 0.7, 1.5, 4.0] {
            assert_relative_eq!(
                regularized_gamma_p::<f64>(0.5, x),
                erf(x.sqrt()),
                epsilon = 1e-6,
                max_relative = 1e-6
            );
        }
    }

    /// Boundary behaviour: `P(a, 0) = 0`, `x ≤ 0 ⇒ 0`, and `P(a, x) → 1` as `x → ∞`.
    #[test]
    fn regularized_gamma_p_boundary_values() {
        for &a in &[0.5, 1.0, 3.0, 7.5] {
            assert_eq!(regularized_gamma_p::<f64>(a, 0.0), 0.0);
            assert_eq!(regularized_gamma_p::<f64>(a, -1.0), 0.0);
            let tail = regularized_gamma_p::<f64>(a, a + 80.0);
            assert!((tail - 1.0).abs() < 1e-9, "P({a}, {}) = {tail}", a + 80.0);
        }
    }

    /// `P(a, ·)` is a CDF: it stays in `[0, 1]` and is monotone non-decreasing in `x`,
    /// across the series/CF switch at `x = a + 1`.
    #[test]
    fn regularized_gamma_p_is_a_monotone_cdf() {
        let a = 3.0;
        let mut prev = -1.0;
        for k in 0..=40 {
            let x = k as f64 * 0.5;
            let p = regularized_gamma_p::<f64>(a, x);
            assert!((-1e-15..=1.0 + 1e-12).contains(&p), "P out of [0,1]: {p}");
            assert!(p >= prev - 1e-12, "non-monotone at x={x}");
            prev = p;
        }
    }

    /// The series (`x < a+1`) and continued fraction (`x ≥ a+1`) must agree across the
    /// seam: stepping `±ε` over `x = a + 1` may move `P` only by `O(ε·pdf)` (the true
    /// derivative), never the `O(1)` jump a branch mismatch would produce.
    #[test]
    fn regularized_gamma_p_continuous_across_branch_seam() {
        for &a in &[0.7, 2.0, 4.5] {
            let seam = a + 1.0;
            let eps = 1e-6;
            let below = regularized_gamma_p::<f64>(a, seam - eps); // series
            let above = regularized_gamma_p::<f64>(a, seam + eps); // continued fraction
            assert!((below - above).abs() < 1e-5, "branch jump at a={a}: {below} vs {above}");
        }
    }

    /// The point of the generic `PkNum` form: the `Dual2` 1st **and** 2nd-order
    /// sensitivities in *both* arguments (and the cross term) must match central
    /// finite differences of the `f64` value — including the non-elementary `∂P/∂a`.
    /// Cases span both branches and the transit-typical large-`x` (CF) regime; a
    /// mis-transcribed series/CF coefficient or a broken `ln_gamma` dual rule fails
    /// here. (FD-only checks would miss exactly this — cf. #317 / #458.)
    #[test]
    fn regularized_gamma_p_dual_gradients_match_central_fd() {
        use crate::sens::dual2::Dual2;
        let p = |av: f64, xv: f64| regularized_gamma_p::<f64>(av, xv);
        // (a, x): series (x<a+1) for (2,1)/(3.5,2), CF (x≥a+1) for the rest incl.
        // transit-like large x (6,16). (Near-seam CF is covered by its own test below.)
        for &(av, xv) in &[(2.0, 1.0), (3.5, 2.0), (4.0, 9.0), (1.5, 6.0), (6.0, 16.0)] {
            let dual = regularized_gamma_p(Dual2::<2>::var(av, 0), Dual2::<2>::var(xv, 1));
            assert_relative_eq!(dual.value, p(av, xv), max_relative = 1e-12);

            let h = 1e-5;
            let dpda = (p(av + h, xv) - p(av - h, xv)) / (2.0 * h);
            let dpdx = (p(av, xv + h) - p(av, xv - h)) / (2.0 * h);
            assert_relative_eq!(dual.grad[0], dpda, max_relative = 1e-5, epsilon = 1e-9);
            assert_relative_eq!(dual.grad[1], dpdx, max_relative = 1e-5, epsilon = 1e-9);

            let h2 = 1e-3;
            let d2a = (p(av + h2, xv) - 2.0 * p(av, xv) + p(av - h2, xv)) / (h2 * h2);
            let d2x = (p(av, xv + h2) - 2.0 * p(av, xv) + p(av, xv - h2)) / (h2 * h2);
            let dax = (p(av + h2, xv + h2) - p(av + h2, xv - h2) - p(av - h2, xv + h2)
                + p(av - h2, xv - h2))
                / (4.0 * h2 * h2);
            assert_relative_eq!(dual.hess[0][0], d2a, max_relative = 2e-3, epsilon = 1e-6);
            assert_relative_eq!(dual.hess[1][1], d2x, max_relative = 2e-3, epsilon = 1e-6);
            assert_relative_eq!(dual.hess[0][1], dax, max_relative = 2e-3, epsilon = 1e-6);
        }
    }

    /// Exercise the second-order chain through a **composite** input (`a = e^θ`, so the
    /// seeded variable carries a nonzero input Hessian `x″`): `∂²P/∂θ²` must match the
    /// central second difference of `θ ↦ P(e^θ, x)`. This is the `ψ·x″`-style term the
    /// bare-`var` case in the test above does not exercise (cf. the `ln_gamma` chain
    /// test in `sens::num`).
    #[test]
    fn regularized_gamma_p_dual_chain_rule_with_composite_input() {
        use crate::sens::dual2::Dual2;
        let f = |theta: f64, xv: f64| regularized_gamma_p::<f64>(theta.exp(), xv);
        for &(theta, xv) in &[(0.4_f64, 1.0), (1.0, 9.0), (-0.3, 3.0)] {
            let dual =
                regularized_gamma_p(Dual2::<1>::var(theta, 0).exp(), Dual2::<1>::from_f64(xv));
            assert_relative_eq!(dual.value, f(theta, xv), max_relative = 1e-12);
            let h = 1e-5;
            let fd1 = (f(theta + h, xv) - f(theta - h, xv)) / (2.0 * h);
            assert_relative_eq!(dual.grad[0], fd1, max_relative = 1e-5, epsilon = 1e-9);
            let h2 = 1e-3;
            let fd2 = (f(theta + h2, xv) - 2.0 * f(theta, xv) + f(theta - h2, xv)) / (h2 * h2);
            assert_relative_eq!(dual.hess[0][0], fd2, max_relative = 2e-3, epsilon = 1e-6);
        }
    }

    /// Regression for the continued-fraction `SETTLE` streak (see `gamma_q_cf`): just
    /// inside the CF branch (`x` barely above `a + 1`) the CF *value* converges several
    /// iterations before its `∂/∂a` jet, and for **integer `a`** the naive single-step
    /// `|del−1| < EPS` break fires at iteration 1 (`aₙ = −n·(n − a) = 0 ⇒ del ≡ 1`),
    /// truncating the jet. This pins both 1st- and 2nd-order `∂/∂a` (the transit-`N`
    /// gradient direction) against central FD in exactly that regime. Without the streak
    /// fix, `∂P/∂a` at `(1, 2.001)` is wrong by ~1.8e-3 (≈0.8% relative) — this test
    /// fails; the deeper-CF points of the test above do not exercise it.
    #[test]
    fn regularized_gamma_p_dual_da_accurate_just_inside_cf_seam() {
        use crate::sens::dual2::Dual2;
        let p = |av: f64, xv: f64| regularized_gamma_p::<f64>(av, xv);
        // Integer `a` (the aₙ=0 trap) and a non-integer, each just inside the CF branch.
        for &(av, xv) in &[(1.0, 2.001), (2.0, 3.001), (4.0, 5.02), (1.0, 2.5), (3.0, 4.1)] {
            assert!(xv >= av + 1.0, "case ({av},{xv}) must be in the CF branch");
            let dual = regularized_gamma_p(Dual2::<2>::var(av, 0), Dual2::<2>::var(xv, 1));
            let h = 1e-6;
            let dpda = (p(av + h, xv) - p(av - h, xv)) / (2.0 * h);
            let dpdx = (p(av, xv + h) - p(av, xv - h)) / (2.0 * h);
            assert_relative_eq!(dual.grad[0], dpda, max_relative = 1e-4, epsilon = 1e-7);
            assert_relative_eq!(dual.grad[1], dpdx, max_relative = 1e-4, epsilon = 1e-7);
            // ALL second-order components must be converged near the seam — not just
            // ∂²/∂a² (the SETTLE streak covers every jet, but the slow `a`-direction
            // also drives the cross term, so pin ∂²/∂a∂x and ∂²/∂x² too).
            let h2 = 1e-3;
            let d2a = (p(av + h2, xv) - 2.0 * p(av, xv) + p(av - h2, xv)) / (h2 * h2);
            let d2x = (p(av, xv + h2) - 2.0 * p(av, xv) + p(av, xv - h2)) / (h2 * h2);
            let d2ax = (p(av + h2, xv + h2) - p(av + h2, xv - h2) - p(av - h2, xv + h2)
                + p(av - h2, xv - h2))
                / (4.0 * h2 * h2);
            assert_relative_eq!(dual.hess[0][0], d2a, max_relative = 5e-3, epsilon = 1e-5);
            assert_relative_eq!(dual.hess[1][1], d2x, max_relative = 5e-3, epsilon = 1e-5);
            assert_relative_eq!(dual.hess[0][1], d2ax, max_relative = 5e-3, epsilon = 1e-5);
        }
    }

    // ── PkNum-generic erf / normal_cdf / log_normal_cdf (#790) ───────────────

    /// `erf_g::<f64>` must match tabulated `erf` values to ~1e-9 — far tighter than
    /// the f64 A&S [`erf`]'s 1.5e-7 (it rides the ~1e-12 `regularized_gamma_p`), and
    /// odd symmetry `erf(−x) = −erf(x)` must hold (the `sign(x)` branch).
    #[test]
    fn erf_g_matches_tabulated_values_and_is_odd() {
        // (x, erf(x)) from standard tables.
        for &(x, want) in &[
            (0.0_f64, 0.0_f64),
            (0.1, 0.112_462_916_018_284_9),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (1.5, 0.966_105_146_475_310_7),
            (2.0, 0.995_322_265_018_952_7),
            (3.0, 0.999_977_909_503_001_4),
            (4.0, 0.999_999_984_582_742_1),
        ] {
            assert_relative_eq!(erf_g::<f64>(x), want, epsilon = 1e-9, max_relative = 1e-9);
            assert_relative_eq!(erf_g::<f64>(-x), -want, epsilon = 1e-9, max_relative = 1e-9);
        }
    }

    /// `normal_cdf_g::<f64>` against tabulated `Φ` values (tight, ~1e-9).
    #[test]
    fn normal_cdf_g_matches_tabulated_values() {
        for &(z, want) in &[
            (0.0_f64, 0.5_f64),
            (1.0, 0.841_344_746_068_542_9),
            (1.96, 0.975_002_104_851_780_2),
            (-1.96, 0.024_997_895_148_219_8),
            (2.0, 0.977_249_868_051_820_8),
            (-3.0, 0.001_349_898_031_630_1),
        ] {
            assert_relative_eq!(normal_cdf_g::<f64>(z), want, epsilon = 1e-9, max_relative = 1e-8);
        }
    }

    /// The point of the generic form: exact `Dual2` `erf'(x) = (2/√π)e^{−x²}` and
    /// `erf''(x) = −2x·(2/√π)e^{−x²}`, validated **both** against the analytic
    /// Gaussian (the mutation check — a wrong transcription of the identity or the
    /// near-zero germ fails here) **and** against a central FD of the `f64` value.
    /// `x = 0` exercises the linear germ (where the raw `P(½,x²)` clamp would lose
    /// `erf'(0)`); the rest span both `regularized_gamma_p` branches.
    #[test]
    fn erf_g_dual_derivatives_are_exact_gaussian_and_match_fd() {
        use crate::sens::dual2::Dual2;
        // Includes points either side of the germ seam (±1e-3) and both
        // `regularized_gamma_p` branches.
        for &x in
            &[0.0_f64, 1e-7, -1e-7, 5e-4, -5e-4, 1.5e-3, -1.5e-3, 0.3, -0.7, 1.0, -1.5, 2.5, -3.0]
        {
            let d = erf_g(Dual2::<1>::var(x, 0));
            let gauss = TWO_OVER_SQRT_PI * (-x * x).exp(); // erf'(x)
            let gauss2 = -2.0 * x * gauss; // erf''(x)
            assert_relative_eq!(d.grad[0], gauss, max_relative = 1e-6, epsilon = 1e-9);
            assert_relative_eq!(d.hess[0][0], gauss2, max_relative = 1e-5, epsilon = 1e-8);
            // Central FD of the f64 value (self-consistency / mutation check).
            let h = 1e-6;
            let fd = (erf_g::<f64>(x + h) - erf_g::<f64>(x - h)) / (2.0 * h);
            assert_relative_eq!(d.grad[0], fd, max_relative = 1e-5, epsilon = 1e-8);
        }
    }

    /// `normal_cdf_g` `Dual2` 1st/2nd derivatives are exactly `φ(z)` and
    /// `φ'(z) = −z·φ(z)`, including `z = 0` (the live IG-CDF point at `t = MAT`).
    #[test]
    fn normal_cdf_g_dual_derivative_is_phi() {
        use crate::sens::dual2::Dual2;
        for &z in &[0.0_f64, 0.5, -1.0, 1.96, -2.5, 3.0] {
            let d = normal_cdf_g(Dual2::<1>::var(z, 0));
            let phi = INV_SQRT_2PI * (-0.5 * z * z).exp();
            assert_relative_eq!(d.grad[0], phi, max_relative = 1e-6, epsilon = 1e-9);
            assert_relative_eq!(d.hess[0][0], -z * phi, max_relative = 1e-5, epsilon = 1e-9);
        }
    }

    /// The cubic germ and the `P(½,x²)` identity must agree **at the same point**
    /// `x = ERF_GERM_HALF_WIDTH` (both value and dual derivative), so the branch
    /// switch introduces no kink on the gradient path. (Comparing two *different*
    /// points either side would just measure the true slope, not a jump.)
    #[test]
    fn erf_g_germ_and_p_branches_agree_at_seam() {
        use crate::sens::dual2::Dual2;
        let x = Dual2::<1>::var(ERF_GERM_HALF_WIDTH, 0);
        // Germ branch, evaluated explicitly.
        let c = Dual2::<1>::from_f64(TWO_OVER_SQRT_PI);
        let germ = c * (x - x * x * x / Dual2::from_f64(3.0));
        // P(½,x²) branch, evaluated explicitly.
        let p = regularized_gamma_p(Dual2::<1>::from_f64(0.5), x * x);
        assert_relative_eq!(germ.value, p.value, max_relative = 1e-11);
        assert_relative_eq!(germ.grad[0], p.grad[0], max_relative = 1e-9);
    }

    /// `erfc_g::<f64>` against tabulated `erfc` values, spanning the `x = 1`
    /// small-arg (`1 − erf`) / large-arg (`Q(½,x²)`) seam, and cancellation-free deep
    /// in the tail where `1 − erf` would collapse to `0` (the regime the IG closed
    /// form's second `Φ` term needs).
    #[test]
    fn erfc_g_matches_tabulated_values_including_far_tail() {
        for &(x, want) in &[
            (0.0_f64, 1.0_f64),
            (0.5, 0.479_500_122_186_953_5),
            (1.0, 0.157_299_207_050_285_1),
            (2.0, 0.004_677_734_981_047_265),
            (3.0, 2.209_049_699_858_544e-5),
            (5.0, 1.537_459_794_428_035e-12),
            (8.0, 1.122_429_717_298_292e-29), // far tail: `1 − erf(8)` would give 0
        ] {
            assert_relative_eq!(erfc_g::<f64>(x), want, max_relative = 1e-9);
        }
        // erfc(−x) = 2 − erfc(x) (odd erf), the well-conditioned near-2 side.
        assert_relative_eq!(erfc_g::<f64>(-2.0), 2.0 - erfc_g::<f64>(2.0), max_relative = 1e-12);
    }

    /// `log_normal_cdf_g` is accurate on moderate `z` (vs `ln` of tabulated `Φ`),
    /// stays finite/accurate deep in the left tail (where a direct `ln Φ` would be
    /// `ln 0 = −∞`), is consistent with `ln(normal_cdf_g)`, and is monotone.
    #[test]
    fn log_normal_cdf_g_value_is_accurate_and_tail_stable() {
        // Moderate z: ln of well-known Φ values.
        for &(z, want) in &[
            (0.0_f64, -std::f64::consts::LN_2), // ln Φ(0) = ln 0.5
            (-1.0, -1.841_021_645_009_877_6),   // ln Φ(−1)
            (-3.0, -6.607_726_219_040_6),       // ln Φ(−3)
        ] {
            assert_relative_eq!(log_normal_cdf_g::<f64>(z), want, max_relative = 1e-5);
        }
        // Deep tail: finite, and matches the documented ≈ −203.917 (external ref).
        assert!(log_normal_cdf_g::<f64>(-40.0).is_finite());
        assert_relative_eq!(log_normal_cdf_g::<f64>(-20.0), -203.917, epsilon = 0.01);
        // Consistent with ln(normal_cdf_g) wherever Φ ≥ MIN_PROB.
        for &z in &[-6.0_f64, -2.0, 0.0, 1.5] {
            assert_relative_eq!(
                log_normal_cdf_g::<f64>(z),
                normal_cdf_g::<f64>(z).ln(),
                max_relative = 1e-12
            );
        }
        // Monotone increasing.
        let mut prev = log_normal_cdf_g::<f64>(-30.0);
        for &z in &[-25.0, -10.0, -6.0, -1.414, -1.0, 0.0, 2.0] {
            let v = log_normal_cdf_g::<f64>(z);
            assert!(v >= prev - 1e-9, "non-monotone at z={z}: {v} < {prev}");
            prev = v;
        }
    }

    /// `log_normal_cdf_g`'s exact `Dual2` derivative is the inverse Mills ratio
    /// `φ(z)/Φ(z)` — the tail term of the IG closed form's second CDF piece rides
    /// this, so a wrong tail jet would bias the IG sensitivities exactly where the
    /// huge `exp(2λ/μ*)` prefactor amplifies it. Referenced against the analytic
    /// `φ(z)/Φ(z)` (using the accurate `normal_cdf_g` for `Φ`, so it stays valid deep
    /// in the tail — unlike the f64 [`inv_mills`], which inherits the A&S tail error),
    /// **and** a central FD of the `f64` value. Points span the `erfc_g` `x = 1` seam
    /// (`z = ∓√2`) and the far tail.
    #[test]
    fn log_normal_cdf_g_dual_derivative_is_inv_mills() {
        use crate::sens::dual2::Dual2;
        for &z in &[-12.0_f64, -6.0, -1.415, -1.413, -1.0, 0.0, 1.5] {
            let d = log_normal_cdf_g(Dual2::<1>::var(z, 0));
            // Analytic φ/Φ with the accurate Φ (valid until φ underflows, |z| < 26).
            let phi_over_phi = (INV_SQRT_2PI * (-0.5 * z * z).exp()) / normal_cdf_g::<f64>(z);
            assert_relative_eq!(d.grad[0], phi_over_phi, max_relative = 1e-6, epsilon = 1e-9);
            let h = 1e-6;
            let fd = (log_normal_cdf_g::<f64>(z + h) - log_normal_cdf_g::<f64>(z - h)) / (2.0 * h);
            assert_relative_eq!(d.grad[0], fd, max_relative = 1e-5, epsilon = 1e-7);
            // 2nd order vs central FD of the exact dual 1st-derivative.
            let h2 = 1e-4;
            let gp = log_normal_cdf_g(Dual2::<1>::var(z + h2, 0)).grad[0];
            let gm = log_normal_cdf_g(Dual2::<1>::var(z - h2, 0)).grad[0];
            assert_relative_eq!(
                d.hess[0][0],
                (gp - gm) / (2.0 * h2),
                max_relative = 1e-4,
                epsilon = 1e-6
            );
        }
    }

    /// `ln Φ(z)` and its 1st/2nd derivatives at 60 digits (`mpmath` `log(ncdf(z))` and
    /// `diff`; the script is in the PR that fixed #2769), straddling the Mills switch at `z = −10`
    /// and running past where the old `MIN_PROB` floor (`z ≈ −37.5`) and the old `NaN`
    /// Hessian (`z ≈ −26.5`) began (#2769).
    const LN_PHI_REF: [(f64, f64, f64, f64); 10] = [
        (-9.5, -48.30601929896523, 9.6030500903842821, -0.98959517977888859),
        (-10.0, -53.231285150512471, 10.098093233962512, -0.99055462217434374),
        (-10.5, -58.404187061073243, 10.593583926132378, -0.9913891756203221),
        (-26.0, -342.17850892992783, 26.038348579495471, -0.99853368043156099),
        (-27.0, -368.71614246865635, 27.036936116444191, -0.9986394206911267),
        (-28.0, -396.25241451163104, 28.035623753469084, -0.99873414894556458),
        (-37.5, -707.66898931750719, 37.526628874883654, -0.99929190511457925),
        (-40.0, -804.60844201375379, 40.024968847207264, -0.99937733162140861),
        (-100.0, -5005.5242086942051, 100.00999800099926, -0.99990005995005174),
        (-1000.0, -500007.82669481218, 1000.000999998, -0.99999900000599995),
    ];

    /// `log_normal_cdf_g`'s value, exact `Dual2` gradient and Hessian against the
    /// 60-digit reference on both sides of the Mills switch (#2769). Each failure names
    /// the point and the quantity: `−37.5 … −1000` value is what the old `ln 1e-300`
    /// floor gets wrong (by up to 5e5), `−27`/`−28` Hessian is what the old `ln Q` jet
    /// turned to `NaN`, and `−9.5`/`−10` pin the `ln Φ` branch.
    #[test]
    fn log_normal_cdf_g_matches_mpmath_on_both_sides_of_the_mills_switch() {
        use crate::sens::dual2::Dual2;
        for &(z, v, g, h) in &LN_PHI_REF {
            let d = log_normal_cdf_g(Dual2::<1>::var(z, 0));
            let (dv, dg, dh) = (d.value, d.grad[0], d.hess[0][0]);
            assert!(
                dv.is_finite() && dg.is_finite() && dh.is_finite(),
                "ln Φ jet not finite at z = {z}: ({dv}, {dg}, {dh})"
            );
            assert_eq!(log_normal_cdf_g::<f64>(z), dv, "f64 vs Dual2 value at z = {z}");
            // Measured worst over the ten points (macOS arm64): value 2.7e-16, gradient
            // 1.9e-16, Hessian 2.8e-14 — the last on the `ln Φ` branch at z = −9.5; the
            // Mills branch is exact to the printed digit in all three from −10.5 on. The
            // bounds leave ~15× / ~20× / ~10× headroom.
            assert_relative_eq!(dv, v, max_relative = 4e-15);
            assert_relative_eq!(dg, g, max_relative = 4e-15);
            assert_relative_eq!(dh, h, max_relative = 3e-13);
        }
    }

    /// The two branches of `log_normal_cdf_g` must meet at the switch (#2769). Both sides
    /// come from the production function: the `ln Φ` branch it takes **at**
    /// `z = LOG_NORMAL_CDF_MILLS_SWITCH` (the test is `z < switch`), and the Mills branch
    /// it takes one ulp below. A seam in the value is a jump in the IG CDF. A seam in the
    /// slope or curvature is a jump in the gradient and Hessian that the optimizer and the
    /// covariance step see.
    #[test]
    fn log_normal_cdf_g_branches_meet_at_the_mills_switch() {
        use crate::sens::dual2::Dual2;
        let z0 = LOG_NORMAL_CDF_MILLS_SWITCH;
        let below = z0.next_down();
        let at = log_normal_cdf_g(Dual2::<1>::var(z0, 0));
        let mills = log_normal_cdf_g(Dual2::<1>::var(below, 0));
        // Each side is the branch it is meant to be (else this compares one branch with
        // itself): the value at the switch is the `ln Φ` spelling bit for bit, and the
        // value one ulp below is not.
        assert_eq!(at.value, normal_cdf_g::<f64>(z0).ln());
        assert_ne!(mills.value, normal_cdf_g::<f64>(below).ln());
        // One ulp of z at −10 is 1.8e-15; with slope ≈ 10 and value ≈ −53 that moves the
        // value by ~3e-16 relative and the slope by ~2e-16, both inside the bounds.
        // Measured at z = −10 (macOS arm64): value 2.7e-16, gradient 1.8e-16, Hessian
        // 1.4e-14 relative. That is the `ln Φ` branch's own error against mpmath at the
        // same point, so the seam is no larger than the branch's accuracy.
        assert_relative_eq!(at.value, mills.value, max_relative = 4e-15);
        assert_relative_eq!(at.grad[0], mills.grad[0], max_relative = 4e-15);
        assert_relative_eq!(at.hess[0][0], mills.hess[0][0], max_relative = 2e-13);
    }

    /// Without the floor, `log_normal_cdf_g` reaches `−∞` only where `ln Φ` itself is out
    /// of range (#2769): `z = −1e150` is still a finite `−5e299`, and from `z ≈ −1.9e154`
    /// on `z²/2` overflows, so the value is `−∞` — the f64 [`log_normal_cdf`]'s limit
    /// too. The jet stays the exact one there (`(ln Φ)' = t + O(1/t)`, `(ln Φ)'' → −1`),
    /// never `NaN`. (A caller's `exp(A + ln Φ)` there has Hessian `0·(slope²) = 0·∞`. The
    /// IG callers' `|z₂| = √(λ/t)·(t·r/μ + 1)` passes `1.3e154` only once `λ/t` or
    /// `λ·t/μ²` is near `f64::MAX`.)
    #[test]
    fn log_normal_cdf_g_is_minus_infinity_only_past_the_square_overflow() {
        use crate::sens::dual2::Dual2;
        let v = log_normal_cdf_g::<f64>(-1e150);
        assert!(v.is_finite() && v < -4.9e299, "ln Φ(−1e150) = {v}");
        for z in [-1e155_f64, -1e300] {
            let d = log_normal_cdf_g(Dual2::<1>::var(z, 0));
            assert_eq!(d.value, f64::NEG_INFINITY, "ln Φ({z:e})");
            assert_relative_eq!(d.grad[0], -z, max_relative = 1e-15);
            assert_relative_eq!(d.hess[0][0], -1.0, max_relative = 1e-15);
        }
        assert_eq!(log_normal_cdf_g::<f64>(f64::NEG_INFINITY), f64::NEG_INFINITY);
    }

    /// Dual-vs-FD parity for `log_normal_cdf_g` across the Mills switch and through the
    /// old `NaN`-Hessian and floor zones (#2769): the exact `Dual2` gradient against a
    /// central difference of the `f64` value, and the Hessian against a central
    /// difference of the exact gradient.
    #[test]
    fn log_normal_cdf_g_dual_matches_fd_across_the_mills_switch() {
        use crate::sens::dual2::Dual2;
        for &z in &[-9.9_f64, -10.1, -20.0, -26.0, -27.0, -40.0, -100.0] {
            let d = log_normal_cdf_g(Dual2::<1>::var(z, 0));
            let h = 1e-6 * z.abs();
            let fd = (log_normal_cdf_g::<f64>(z + h) - log_normal_cdf_g::<f64>(z - h)) / (2.0 * h);
            let h2 = 1e-4;
            let gp = log_normal_cdf_g(Dual2::<1>::var(z + h2, 0)).grad[0];
            let gm = log_normal_cdf_g(Dual2::<1>::var(z - h2, 0)).grad[0];
            let fd2 = (gp - gm) / (2.0 * h2);
            for (name, x) in [("grad", d.grad[0]), ("hess", d.hess[0][0]), ("fd", fd), ("fd2", fd2)]
            {
                assert!(x.is_finite(), "{name} not finite at z = {z}: {x}");
            }
            // Measured worst (macOS arm64): gradient 8.4e-11 (z = −26), Hessian 5.9e-11
            // (z = −40) — FD truncation and rounding; 1e-9 leaves ~12× headroom.
            assert_relative_eq!(d.grad[0], fd, max_relative = 1e-9);
            assert_relative_eq!(d.hess[0][0], fd2, max_relative = 1e-9);
        }
    }

    /// The `z` grid of the stage-form parity: every arm of `normal_cdf_stage` (the erf germ
    /// `|z| < √2·1e-3`, the `P` region both signs, the `Q` tail `x > 1` i.e. `z < −√2`, and
    /// `x < −1`, i.e. `z > √2`, where `Φ = ½(1 + erf)`), the points a relative 1e-9 each side of
    /// the three seams (not the seams themselves: the two forms compare `x` and `x²` against
    /// the same threshold, which can round to opposite arms at the exact value), and the Mills switch of `log_normal_cdf_stage` (`z = −10`) with the
    /// Mills arm well below it.
    fn stage_parity_grid() -> Vec<f64> {
        let germ_edge = std::f64::consts::SQRT_2 * ERF_GERM_HALF_WIDTH;
        let mut zs = vec![
            0.0, 1e-4, -1e-4, 0.5, -0.5, 1.0, -1.0, 2.5, -2.5, 6.0, -6.0, -9.9, -10.0, -10.1,
            -15.0, -30.0, -100.0,
        ];
        for edge in [germ_edge, std::f64::consts::SQRT_2, LOG_NORMAL_CDF_MILLS_SWITCH] {
            for e in [edge, -edge] {
                zs.extend([e * (1.0 + 1e-9), e * (1.0 - 1e-9)]);
            }
        }
        zs
    }

    /// [`normal_cdf_stage`] / [`log_normal_cdf_stage`] are the branching [`normal_cdf_g`] /
    /// [`log_normal_cdf_g`] with the branches turned into selections: the same value, gradient
    /// and Hessian on every arm and across every seam (#3004). Regression caught: an arm of
    /// the selection form that drifts from its branching twin (a sign, a threshold, the safe
    /// argument of the arm not taken). Measured over the grid, at `f64` and in `Dual2<1>`
    /// jets: the two forms are bit-identical (worst relative difference 0, Linux), so the 1e-13
    /// bound is headroom for another libm, not the observed error.
    #[test]
    fn the_stage_cdfs_match_the_branching_forms_on_every_arm() {
        use crate::sens::dual2::Dual2;
        let note = |what: &str, z: f64, a: f64, b: f64| {
            assert!(a.is_finite() && b.is_finite(), "{what} at z = {z}: {a} vs {b}");
            assert!(
                (a - b).abs() <= 1e-13 * (1e-300 + a.abs().max(b.abs())),
                "{what} at z = {z}: stage {a:e} vs branching {b:e}"
            );
        };
        for z in stage_parity_grid() {
            note("Phi value", z, normal_cdf_stage(z), normal_cdf_g(z));
            note("ln Phi value", z, log_normal_cdf_stage(z), log_normal_cdf_g(z));
            let (s, g) =
                (normal_cdf_stage(Dual2::<1>::var(z, 0)), normal_cdf_g(Dual2::<1>::var(z, 0)));
            note("Phi grad", z, s.grad[0], g.grad[0]);
            note("Phi hess", z, s.hess[0][0], g.hess[0][0]);
            let (s, g) = (
                log_normal_cdf_stage(Dual2::<1>::var(z, 0)),
                log_normal_cdf_g(Dual2::<1>::var(z, 0)),
            );
            note("ln Phi grad", z, s.grad[0], g.grad[0]);
            note("ln Phi hess", z, s.hess[0][0], g.hess[0][0]);
        }
    }

    /// `erfc_g`'s two branches — `1 − erf` (`x ≤ 1`) and `Q(½,x²)` (`x > 1`) — must
    /// agree **at the same point** (value and dual derivative) across the `x = 1`
    /// seam, so the branch switch is a no-op on the gradient path. Evaluated
    /// explicitly at points in `(1, 1.5)` where the two formulas coexist.
    #[test]
    fn erfc_g_branches_agree_at_seam() {
        use crate::sens::dual2::Dual2;
        for &xv in &[1.02_f64, 1.1, 1.22, 1.4] {
            let x = Dual2::<1>::var(xv, 0);
            let one_minus_erf = Dual2::<1>::from_f64(1.0) - erf_g(x);
            let q = regularized_gamma_q(Dual2::<1>::from_f64(0.5), x * x);
            assert_relative_eq!(one_minus_erf.value, q.value, max_relative = 1e-10);
            assert_relative_eq!(one_minus_erf.grad[0], q.grad[0], max_relative = 1e-9);
        }
    }

    /// Bit patterns of a tuple, so `NaN` compares and `-0.0` is not `0.0`.
    fn bits<const N: usize>(xs: [f64; N]) -> [u64; N] {
        xs.map(f64::to_bits)
    }

    /// #1496, site `m3_censored_kernel` (`cens < 0`): a `CENS` flag outside -1/0/1
    /// is scored by its sign alone — `7` exactly as `1`, `-2` exactly as `-1` — as
    /// `W_CENS_UNEXPECTED` tells the user. `y ≠ f` and `dv_df ≠ 0`, so every output
    /// carries the tail sign and the two tails differ.
    #[test]
    fn m3_censored_kernel_scores_an_out_of_domain_flag_by_its_sign() {
        let at = |cens: i8| {
            let (h, z, m) = m3_censored_kernel(10.0, 12.0, 4.0, 0.3, cens);
            [h, z, m]
        };
        assert!(at(1).iter().chain(at(-1).iter()).all(|x| x.is_finite()));
        assert_ne!(bits(at(1)), bits(at(-1)), "the two tails differ here");
        for (flag, code) in [(7, 1), (i8::MAX, 1), (-2, -1), (i8::MIN, -1)] {
            assert_eq!(
                bits(at(flag)),
                bits(at(code)),
                "m3_censored_kernel: CENS={flag} must score as CENS={code}"
            );
        }
    }

    /// #1496, site `m3_censored_outer` (its own `cens < 0`, which signs `∂m/∂f`): as
    /// the kernel test above. The outer calls the kernel, so a kernel that tests
    /// `cens == -1` reddens this test too; the reverse does not hold — with the
    /// kernel intact, only this test sees the outer's own sign.
    #[test]
    fn m3_censored_outer_scores_an_out_of_domain_flag_by_its_sign() {
        let at = |cens: i8| {
            let (g1, g2, cz, cm) = m3_censored_outer(10.0, 12.0, 4.0, 0.3, 0.05, cens);
            [g1, g2, cz, cm]
        };
        assert!(at(1).iter().chain(at(-1).iter()).all(|x| x.is_finite()));
        assert_ne!(bits(at(1)), bits(at(-1)), "the two tails differ here");
        for (flag, code) in [(7, 1), (i8::MAX, 1), (-2, -1), (i8::MIN, -1)] {
            assert_eq!(
                bits(at(flag)),
                bits(at(code)),
                "m3_censored_outer: CENS={flag} must score as CENS={code}"
            );
        }
    }

    #[test]
    fn chi_squared_inv_cdf_matches_closed_form_and_tables() {
        // ν = 2 is exponential with mean 2: F⁻¹(p) = −2·ln(1 − p) exactly, which
        // pins both far tails (the upper one runs through the Q-orientation).
        for &p in &[1e-12, 1e-6, 0.01, 0.3, 0.5, 0.7, 0.99, 1.0 - 1e-6, 1.0 - 1e-12] {
            let want = -2.0 * (-p as f64).ln_1p();
            let got = chi_squared_inv_cdf(2.0, p);
            assert_relative_eq!(got, want, max_relative = 1e-9);
        }
        // Standard table quantiles.
        assert_relative_eq!(
            chi_squared_inv_cdf(1.0, 0.95),
            3.841_458_820_694_124,
            max_relative = 1e-9
        );
        assert_relative_eq!(
            chi_squared_inv_cdf(4.0, 0.95),
            9.487_729_036_781_154,
            max_relative = 1e-9
        );
        assert_relative_eq!(
            chi_squared_inv_cdf(4.0, 0.05),
            0.710_723_021_397_324_1,
            max_relative = 1e-9
        );
        assert_relative_eq!(
            chi_squared_inv_cdf(5.0, 0.99),
            15.086_272_469_388_99,
            max_relative = 1e-9
        );
        assert_eq!(chi_squared_inv_cdf(4.0, 0.0), 0.0);
        assert_eq!(chi_squared_inv_cdf(4.0, 1.0), f64::INFINITY);
    }

    /// Independent tail oracles at the production clamp (`p` ∈ [1e-15,
    /// 1 − 1e-15], see `importance_sampling::sobol_qmc_draws`), not routed
    /// through the gamma functions the quantile itself inverts.
    ///
    /// Lower tail: `P(a, y) = y^a / Γ(a+1) · (1 − a·y/(a+1) + O(y²))`, so
    /// `y₀ = (p·Γ(a+1))^{1/a}` and one correction `y = y₀·(1 + y₀/(a+1))`
    /// leave an O(y²) relative error — below 1e-9 for every case here (largest
    /// y is 1.6e-4 at ν = 7.3, p = 1e-15). Upper tail for ν = 4: the χ²₄
    /// survival is exactly `e^{−x/2}(1 + x/2)`, solved here by bisection on its
    /// logarithm.
    #[test]
    fn chi_squared_inv_cdf_matches_independent_tail_oracles() {
        for &nu in &[1.0_f64, 1.5, 4.0, 7.3] {
            for &p in &[1e-15_f64, 1e-12] {
                let a = 0.5 * nu;
                let y0 = (p * ln_gamma(a + 1.0).exp()).powf(1.0 / a);
                let want = 2.0 * y0 * (1.0 + y0 / (a + 1.0));
                let got = chi_squared_inv_cdf(nu, p);
                assert!(got.is_finite() && got > 0.0, "nu={nu} p={p}: {got}");
                let rel = (got - want).abs() / want;
                assert!(rel < 1e-6, "nu={nu} p={p}: got {got}, want {want} (rel {rel:e})");
            }
        }
        for &tail in &[1e-15_f64, 1e-12, 1e-6] {
            // Target the tail the quantile actually receives: `1 − 1e-15` is not
            // representable (f64 spacing near 1 is 1.1e-16), so `1 − p` comes
            // back as 9.992e-16 — a 0.08% tail shift that moves x by 0.0016.
            let p = 1.0 - tail;
            let target = (1.0 - p).ln();
            let (mut lo, mut hi) = (0.0_f64, 400.0_f64);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if -0.5 * mid + (0.5 * mid).ln_1p() > target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let want = 0.5 * (lo + hi);
            let got = chi_squared_inv_cdf(4.0, p);
            assert_relative_eq!(got, want, max_relative = 1e-6);
        }
    }

    /// Large ν, against an oracle outside the gamma functions: Wilson–Hilferty,
    /// whose relative error falls as O(1/ν). Measured at p ∈ {0.01, 0.5, 0.99}:
    /// worst 2.2e-4 at ν = 100 and 5.3e-6 at ν = 1000 — which is WH's own error
    /// (it shrinks 100× per 10× in ν at the median: 6.9e-6 → 6.9e-8), so each
    /// bound leaves ~2× headroom over the oracle. At ν = 1e4 the median already
    /// strays from that trend (4.4e-7 against an expected ~7e-10), which is
    /// why `CHI_SQ_INV_MAX_NU` is 1000.
    #[test]
    fn chi_squared_inv_cdf_matches_wilson_hilferty_at_large_nu() {
        for &(nu, tol) in &[(100.0_f64, 5e-4_f64), (CHI_SQ_INV_MAX_NU, 1.2e-5)] {
            for &p in &[0.01_f64, 0.5, 0.99] {
                let z = normal_inv_cdf(p);
                let c = 2.0 / (9.0 * nu);
                let wh = nu * (1.0 - c + z * c.sqrt()).powi(3);
                let got = chi_squared_inv_cdf(nu, p);
                let rel = (got - wh).abs() / wh;
                assert!(
                    rel.is_finite() && rel < tol,
                    "nu={nu} p={p}: got {got}, WH {wh} (rel {rel:e})"
                );
            }
        }
    }

    /// The production clamp at the two ends of the validated ν range, against
    /// R 4.5.3's `qchisq` — an independent implementation, not the gamma
    /// routines this quantile inverts. Upper-tail references use the tail the
    /// function actually receives (`1 − (1 − t)` in f64: 9.992e-16 for 1e-15,
    /// 9.99978e-13 for 1e-12), passed to `qchisq(..., lower.tail = FALSE)`.
    /// Measured worst relative error: 7.0e-14 (ν = 1000, p = 1 − 1e-12); bound 1e-12.
    #[test]
    fn chi_squared_inv_cdf_matches_r_qchisq_at_the_clamp() {
        // (ν, p as passed, R reference)
        let cases: [(f64, f64, f64); 6] = [
            (1000.0, 1e-15, 685.059_891_527_132_44),
            (1000.0, 1e-12, 716.949_478_789_497_68),
            (1000.0, 1.0 - 1e-15, 1_397.577_036_679_521_4),
            (1000.0, 1.0 - 1e-12, 1_347.620_221_764_733_3),
            (100.0, 1e-15, 24.916_472_003_682_532),
            (100.0, 1.0 - 1e-15, 256.637_541_548_863_11),
        ];
        for (nu, p, want) in cases {
            let got = chi_squared_inv_cdf(nu, p);
            let rel = (got - want).abs() / want;
            assert!(
                rel.is_finite() && rel < 1e-12,
                "nu={nu} p={p}: got {got}, R {want} (rel {rel:e})"
            );
        }
    }

    #[test]
    fn chi_squared_inv_cdf_round_trips_through_the_cdf() {
        // Includes fractional and large ν (the IS proposal takes any ν ≥ 1).
        for &nu in &[1.0, 1.5, 3.0, 4.0, 7.3, 30.0, 200.0] {
            for i in 1..200 {
                let p = i as f64 / 200.0;
                let x = chi_squared_inv_cdf(nu, p);
                assert!(x.is_finite() && x > 0.0, "nu={nu} p={p} gave {x}");
                let back = regularized_gamma_p(0.5 * nu, 0.5 * x);
                assert!((back - p).abs() < 1e-11, "nu={nu} p={p}: P(x)={back}");
            }
        }
    }

    /// #2762: `Φ` and `ln Φ` at `±∞` — and at every finite `|z| ≳ 1.9e154`, where
    /// `erf_g`/`erfc_g` square `z/√2` to `+∞` — are the limits, not `NaN`. Before the
    /// `gamma_q_cf` gate all of `1e155`, `1e300` and `∞` were `NaN` both ways while `1e150`
    /// (square still finite) was already `1` / `0`; the pair straddles the overflow, and the
    /// gated side must agree with the ungated one. Exact equalities throughout, so a `NaN`
    /// fails every assertion rather than folding away.
    #[test]
    fn normal_cdf_and_log_normal_cdf_are_the_limits_at_infinity() {
        let ungated = 1e150;
        assert!(
            (ungated / std::f64::consts::SQRT_2).powi(2).is_finite(),
            "the control must stay below the square's overflow"
        );
        for z in [ungated, 1e155, 1e300, f64::INFINITY] {
            assert!(
                z == ungated || (z / std::f64::consts::SQRT_2).powi(2) == f64::INFINITY,
                "z={z:e} must reach the gate"
            );
            assert_eq!(normal_cdf(z), 1.0, "Φ({z:e})");
            assert_eq!(normal_cdf(-z), 0.0, "Φ(−{z:e})");
            assert_eq!(normal_cdf_g::<f64>(z), 1.0, "Φ_g({z:e})");
            assert_eq!(normal_cdf_g::<f64>(-z), 0.0, "Φ_g(−{z:e})");
            assert_eq!(pnorm(z), 1.0, "pnorm({z:e})");
            assert_eq!(pnorm(-z), 0.0, "pnorm(−{z:e})");
            assert_eq!(log_normal_cdf(z), 0.0, "ln Φ({z:e})");
            assert_eq!(log_normal_cdf_g::<f64>(z), 0.0, "ln Φ_g({z:e})");
            // The upper-tail inverse Mills ratio the M3 kernels differentiate with.
            assert_eq!(inv_mills(z), 0.0, "φ/Φ({z:e})");
            assert_eq!(erf_g::<f64>(z), 1.0, "erf_g({z:e})");
            assert_eq!(erf_g::<f64>(-z), -1.0, "erf_g(−{z:e})");
            assert_eq!(erfc_g::<f64>(z), 0.0, "erfc_g({z:e})");
            assert_eq!(erfc_g::<f64>(-z), 2.0, "erfc_g(−{z:e})");
            // Lower tail: neither function has a floor, and both are monotone into it. The
            // f64 `log_normal_cdf` takes its Mills branch below −37 (−804.6 at −40). Since
            // #2769 the generic sibling takes a Mills branch below −10, so it is a finite
            // −5e299 at the ungated −1e150 and −∞ only once `z²` overflows. That is the same
            // limit as the f64 function.
            let lo = log_normal_cdf(-z);
            assert!(lo <= log_normal_cdf(-40.0), "ln Φ(−{z:e}) = {lo}");
            assert_eq!(log_normal_cdf(-f64::INFINITY), f64::NEG_INFINITY);
            let lo_g = log_normal_cdf_g::<f64>(-z);
            assert!(lo_g <= log_normal_cdf_g::<f64>(-40.0), "ln Φ_g(−{z:e}) = {lo_g}");
            if z == ungated {
                assert!(lo_g.is_finite() && lo_g < -4.9e299, "ln Φ_g(−{z:e}) = {lo_g}");
            } else {
                assert_eq!(lo_g, f64::NEG_INFINITY, "ln Φ_g(−{z:e})");
            }
            // Same value at −40, both Mills forms. Measured: 2.0e-14 relative. The generic
            // side matches the 60-digit mpmath −804.60844201375379 to the last digit; the gap
            // is the f64 function's own asymptotic, which #2769 leaves alone.
            assert_relative_eq!(
                log_normal_cdf_g::<f64>(-40.0),
                log_normal_cdf(-40.0),
                max_relative = 5e-14
            );
        }
        // The gate itself: every shape parameter, both functions, and `NaN` stays `NaN`.
        for a in [0.5, 1.0, 3.7, 50.0] {
            assert_eq!(regularized_gamma_p(a, f64::INFINITY), 1.0, "P({a}, ∞)");
            assert_eq!(regularized_gamma_q(a, f64::INFINITY), 0.0, "Q({a}, ∞)");
            assert!(regularized_gamma_p(a, f64::NAN).is_nan(), "P({a}, NaN)");
        }
        // …but only for a shape in the domain: a `NaN` or infinite `a` must not borrow the
        // `x = ∞` limit (review r1 #3; both were `1` with the gate ignoring `a`).
        for a in [f64::NAN, f64::INFINITY] {
            assert!(regularized_gamma_p(a, f64::INFINITY).is_nan(), "P({a}, ∞)");
            assert!(regularized_gamma_q(a, f64::INFINITY).is_nan(), "Q({a}, ∞)");
        }
        assert!(normal_cdf(f64::NAN).is_nan());
        assert!(log_normal_cdf(f64::NAN).is_nan());
        assert!(pnorm(f64::NAN).is_nan());
        // The finite tails are untouched (every finite argument below the square's
        // overflow takes the iteration): the two values here are the pre-#2762 ones.
        assert_eq!(normal_cdf(-37.0), 5.725_571_222_524_531_3e-300);
        assert_eq!(normal_cdf(9.0), 1.0);
        assert!(normal_cdf(7.0) < 1.0);
        // `pnorm` dropped its `x > 38 ⇒ 1` arm for `normal_cdf`: across the whole span that
        // arm used to answer, up to the gate, `normal_cdf` gives the same exact `1`.
        for k in 0..=1540 {
            let x = 38.0 * 10f64.powf(k as f64 / 10.0);
            if x > 1.9e154 {
                break;
            }
            assert_eq!(pnorm(x), 1.0, "pnorm({x:e})");
            if x >= 40.0 {
                // Φ(−38) is still a subnormal (2.9e-316); from −40 it is below them.
                assert_eq!(normal_cdf(-x), 0.0, "Φ(−{x:e})");
            }
        }
    }

    /// #2762's gate on the dual path: past the square's overflow `Φ` is constant, and so is
    /// `ln Φ` on the upper tail. There the exact jet is zero, matching a central FD of the
    /// `f64` value, and the `∂/∂a` of `P(a, ∞)` is zero too. Before the gate every jet here
    /// was `NaN`. The lower tail of `ln Φ_g` is not flat: since #2769 it is the Mills form,
    /// `−∞` with slope `−z` and curvature `−1`, which
    /// `log_normal_cdf_g_is_minus_infinity_only_past_the_square_overflow` pins.
    #[test]
    fn the_infinity_gate_carries_a_zero_jet_matching_fd() {
        use crate::sens::dual2::Dual2;
        for z in [1e300, -1e300, f64::INFINITY, f64::NEG_INFINITY] {
            let d = normal_cdf_g(Dual2::<1>::var(z, 0));
            let l = log_normal_cdf_g(Dual2::<1>::var(z, 0));
            let mut jets = vec![("Φ_g", d.val(), d.grad[0], d.hess[0][0])];
            if z > 0.0 {
                jets.push(("ln Φ_g", l.val(), l.grad[0], l.hess[0][0]));
            }
            for (name, v, g, h) in jets {
                assert!(v.is_finite(), "{name}({z:e}) = {v}");
                assert_eq!(g, 0.0, "{name}'({z:e})");
                assert_eq!(h, 0.0, "{name}''({z:e})");
            }
            if z.is_finite() {
                // Both stencil points sit in the flat region, so this FD is 0 for any finite
                // constant value, right or wrong: it checks the value path is not `NaN` beside
                // the jet. The `grad == 0` / `hess == 0` assertions above test the jet itself.
                let step = 1e-6 * z.abs();
                let fd = |f: &dyn Fn(f64) -> f64| (f(z + step) - f(z - step)) / (2.0 * step);
                assert_eq!(fd(&normal_cdf_g::<f64>), d.grad[0], "Φ_g FD at {z:e}");
            }
            if z.is_finite() && z > 0.0 {
                let step = 1e-6 * z.abs();
                let fd = |f: &dyn Fn(f64) -> f64| (f(z + step) - f(z - step)) / (2.0 * step);
                assert_eq!(fd(&log_normal_cdf_g::<f64>), l.grad[0], "ln Φ_g FD at {z:e}");
            }
        }
        for a in [0.5, 3.7] {
            let p = regularized_gamma_p(Dual2::<2>::var(a, 0), Dual2::<2>::var(f64::INFINITY, 1));
            assert_eq!(p.val(), 1.0);
            assert_eq!(p.grad, [0.0, 0.0], "∇P({a}, ∞)");
            assert_eq!(p.hess, [[0.0; 2]; 2], "∇²P({a}, ∞)");
            let h = 1e-4;
            let fd_a = (regularized_gamma_p(a + h, f64::INFINITY)
                - regularized_gamma_p(a - h, f64::INFINITY))
                / (2.0 * h);
            assert_eq!(fd_a, p.grad[0], "∂P/∂a FD at ({a}, ∞)");
        }
    }

    /// #2772: once `h = φ/Φ` underflows to `0` (from `z ≈ 38.6`), every coefficient of
    /// `m3_censored_outer` is `h` times a polynomial in `z`, `m` and `∂m/∂f`. `h` decays like
    /// `φ`, faster than any power, so each limit is `0`. But the factors overflow before `z`
    /// does: `z²` from `|z| ≈ 1.3e154` (so `C = h(z² + hz − 1)` was `0·∞`), and at
    /// `z = +∞` `m` and `∂m/∂f` themselves (`∞ − ∞` in `∂m/∂f`), so `g1` and `g2` were `NaN`
    /// too. Both tails, both straddles. Every row, `±1e6` included, is past `h`'s underflow,
    /// so the oracle is the exact limit `0`, not a neighbouring row.
    #[test]
    fn m3_censored_outer_is_zero_where_inv_mills_underflows() {
        // Proportional error at f = 1, σ = 0.1: v = σ²f², d = 2σ²f, d2 = 2σ².
        let (f, v, d, d2) = (1.0, 0.01, 0.02, 0.02);
        for (near, sq_over, inf, cens) in [(1e6, 1e300, 1e308, 1), (-1e6, -1e300, -1e308, -1)] {
            let (h, z, _) = m3_censored_kernel(near, f, v, d, cens);
            assert!(h == 0.0 && (z * z).is_finite(), "control {near:e}: h={h}, z={z}");
            let (h, z, _) = m3_censored_kernel(sq_over, f, v, d, cens);
            assert!(h == 0.0 && z.is_finite() && z * z == f64::INFINITY, "{sq_over:e}");
            let (h, z, m) = m3_censored_kernel(inf, f, v, d, cens);
            assert!(h == 0.0 && z == f64::INFINITY && m.is_infinite(), "{inf:e}: m={m}");
            for y in [near, sq_over, inf] {
                let (g1, g2, cz, cm) = m3_censored_outer(y, f, v, d, d2, cens);
                for (name, c) in [("g1", g1), ("g2", g2), ("cz", cz), ("cm", cm)] {
                    assert!(c == 0.0, "{name} at y={y:e}, cens={cens}: {c}");
                }
            }
        }
    }

    /// The closed-form partials of `P` / `Q` against the two-variable Taylor polynomial they
    /// replaced, on both sides of the series / continued-fraction switch `x = a + 1`, in every
    /// call order a program uses (ascending per point, a new point mid-order, order 4 first).
    /// Mutation: a wrong `g_a` / `g_x` combination in any one arm (e.g. `(1, 2)` without the
    /// `1/x`) moves that partial by O(1). Order 4 is what the Laplace covariance step's forward
    /// over reverse reads (#3619): a `NaN` there failed the analytic R-matrix for every subject.
    #[test]
    fn gamma_pq_partials_match_the_taylor_polynomial() {
        const ALL: [(u8, u8); 14] = [
            (1, 0),
            (0, 1),
            (2, 0),
            (1, 1),
            (0, 2),
            (3, 0),
            (2, 1),
            (1, 2),
            (0, 3),
            (4, 0),
            (3, 1),
            (2, 2),
            (1, 3),
            (0, 4),
        ];
        let mut worst = 0.0f64;
        for &a in &[0.3, 1.0, 2.5, 7.0, 25.0] {
            for &x in &[0.05, 0.9, 2.4, 3.5, 8.0, 30.0] {
                for upper in [false, true] {
                    for order in [false, true] {
                        let mut ks = ALL.to_vec();
                        if order {
                            ks.reverse();
                        }
                        for (i, j) in ks {
                            let got = gamma_pq_partial(a, x, upper, i, j);
                            let want = gamma_pq_partial_taylor(a, x, upper, i, j);
                            assert!(got.is_finite() && want.is_finite(), "a={a} x={x} ({i},{j})");
                            let e = (got - want).abs() / (1e-12 + want.abs());
                            worst = worst.max(e); // nan-ok: both asserted finite above
                            assert!(
                                e < 1e-7 || (got - want).abs() < 1e-13,
                                "a={a} x={x} upper={upper} ({i},{j}): {got:e} vs {want:e}"
                            );
                        }
                    }
                }
            }
        }
        // Measured worst 1.6e-8 (macOS arm64; 1.1e-9 through order 3): ~6x under the bound.
        eprintln!("gamma_pq_partial closed form vs Taylor: worst relative gap {worst:.2e}");
        // Past the series range both sides above build the pure-`a` partials from a Taylor
        // polynomial through `gamma_pq_g`: there `(4, 0)` is checked against a Richardson central
        // difference of `(3, 0)` instead. Measured worst 1.5e-11 (macOS arm64); 1e-9 leaves
        // headroom for the difference's platform drift, a wrong order-4 build is off by O(1).
        let mut worst_fd = 0.0f64;
        for &a in &[0.3, 2.5, 7.0] {
            for &x in &[a + 1.5, 8.0 + a, 30.0] {
                let d3 = |h: f64| {
                    let f = |a: f64| gamma_pq_partial(a, x, false, 3, 0);
                    (f(a + h) - f(a - h)) / (2.0 * h)
                };
                let h = 1e-3 * a;
                let fd = (4.0 * d3(0.5 * h) - d3(h)) / 3.0;
                let got = gamma_pq_partial(a, x, false, 4, 0);
                assert!(got.is_finite() && fd.is_finite(), "a={a} x={x}");
                let e = (got - fd).abs() / (1e-12 + got.abs());
                worst_fd = worst_fd.max(e); // nan-ok: both asserted finite above
                assert!(e < 1e-9, "a={a} x={x} (4,0): {got:e} vs FD {fd:e}");
            }
        }
        eprintln!("gamma_pq_partial (4,0) past the series range vs FD of (3,0): {worst_fd:.2e}");
        // Outside a, x > 0 the Taylor polynomial answers (zero derivatives where x <= 0).
        assert_eq!(gamma_pq_partial(2.0, -1.0, false, 1, 1), 0.0);
        assert_eq!(gamma_pq_partial(2.0, 1.0, false, 5, 0).is_nan(), true);
    }

    /// The density kernels' jets (#1716): each derivative of `ln1p`, `atan`, `lnrel`,
    /// `ln K₁` and `Φ⁻¹` matches a central difference of the order below, across both of
    /// `lnrel`'s arms. Dies under a wrong coefficient in any order of any of the five.
    #[test]
    fn density_jets_match_central_differences() {
        let cases: [(fn(f64) -> [f64; 5], &[f64]); 5] = [
            (ln1p_jet, &[-0.6, -0.1, 1e-3, 0.4, 3.0]),
            (atan_jet, &[-4.0, -0.7, 0.0, 0.3, 2.5]),
            (lnrel_jet, &[-0.7, -0.49, -0.1, 0.0, 0.2, 0.499, 0.501, 1.5, 9.0]),
            (ln_bessel_k1_jet, &[0.01, 0.3, 1.0, 4.0, 25.0, 200.0, 1e4]),
            (norm_inv_cdf_jet, &[1e-6, 0.02, 0.3, 0.5, 0.9, 0.999]),
        ];
        let mut worst = 0.0f64;
        for (i, (jet, xs)) in cases.into_iter().enumerate() {
            for &x in xs {
                // A step on the scale of `x`, and for `Φ⁻¹` of the distance to the nearer
                // edge of `(0, 1)`.
                let scale = match (i, x) {
                    (4, p) => p.min(1.0 - p),
                    (_, 0.0) => 1.0,
                    (_, x) => x.abs(),
                };
                let h = 1e-5 * scale;
                let (up, dn) = (jet(x + h), jet(x - h));
                let at = jet(x);
                for k in 0..4 {
                    let fd = (up[k] - dn[k]) / (2.0 * h);
                    let rel = (at[k + 1] - fd).abs() / (1.0 + fd.abs());
                    assert!(rel.is_finite(), "x = {x}, order {k}: jet {} fd {fd}", at[k + 1]);
                    worst = worst.max(rel);
                }
            }
        }
        eprintln!("worst relative gap {worst:.2e}");
        // Measured 1.0e-8 (the difference's own truncation and rounding); 10× headroom.
        assert!(worst < 1e-7, "worst {worst:.2e}");
    }

    /// The jets' values against independent references: `K₁` from Abramowitz & Stegun
    /// table 9.8, `Φ⁻¹` through the accurate [`normal_cdf`], `lnrel` continuous across its
    /// switch at `½` in every order.
    #[test]
    fn density_jet_values_match_references() {
        for (x, k1) in
            [(0.1, 9.853_844_780_870_6), (1.0, 0.601_907_230_197_2), (10.0, 1.864_877_345_382_6e-5)]
        {
            let got = ln_bessel_k1_jet(x)[0].exp();
            assert!((got / k1 - 1.0).abs() < 1e-12, "K1({x}) = {got}, want {k1}");
        }
        // Large x, where the trapezoid's step must shrink with `1/√x`, against the
        // asymptotic series `e^x K₁(x) = √(π/2x)·Σ_k a_k`, `a_k = a_{k−1}(4 − (2k−1)²)/(8kx)`,
        // summed to rounding (an independent formula). A fixed step of 1/8 was off by 3.4e-3
        // at x = 200 and by 4× at x = 1e4.
        for x in [100.0, 1e3, 1e4] {
            let (mut a, mut s) = (1.0, 1.0);
            for k in 1..30 {
                a *= (4.0 - ((2 * k - 1) as f64).powi(2)) / (8.0 * k as f64 * x);
                s += a;
            }
            let want = (std::f64::consts::PI / (2.0 * x)).sqrt() * s;
            let got = (ln_bessel_k1_jet(x)[0] + x).exp();
            assert!((got / want - 1.0).abs() < 1e-12, "e^x K1({x}) = {got}, want {want}");
        }
        for p in [1e-12, 1e-4, 0.25, 0.5, 0.8, 1.0 - 1e-6] {
            let q = norm_inv_cdf_jet(p)[0];
            assert!((normal_cdf(q) / p - 1.0).abs() < 1e-13, "Φ(Φ⁻¹({p})) = {}", normal_cdf(q));
        }
        let (lo, hi) = (lnrel_jet(0.5 - 1e-12), lnrel_jet(0.5 + 1e-12));
        for k in 0..5 {
            assert!((lo[k] - hi[k]).abs() < 1e-9 * (1.0 + lo[k].abs()), "order {k}: {lo:?} {hi:?}");
        }
        assert_eq!(lnrel_jet(0.0)[0], 1.0);
        assert!((lnrel_jet(0.3)[0] - 0.3f64.ln_1p() / 0.3).abs() < 1e-15);
    }

    /// T3 (#3258): every partial of the transit series through order 4 (#3619) is the central finite
    /// difference of the partial one order below, on both series forms (`y < 0` Kummer,
    /// `y ≥ 0` Poisson, and across `y = 0` where they meet), at `n` on its floor
    /// (`a = 1 + 1e-10`) and at `y` up to 1270. Dies on a wrong sign in a `y`-difference, a
    /// wrong `a`-derivative of a term's logarithm, or a lost term of either form.
    #[test]
    fn transit_series_partials_are_the_finite_differences_of_the_order_below() {
        const ALL: [(u8, u8); 14] = [
            (1, 0),
            (0, 1),
            (2, 0),
            (1, 1),
            (0, 2),
            (3, 0),
            (2, 1),
            (1, 2),
            (0, 3),
            (4, 0),
            (3, 1),
            (2, 2),
            (1, 3),
            (0, 4),
        ];
        let mut worst = 0.0_f64;
        for &a in &[1.0 + 1e-10, 1.0, 4.3, 5.0, 21.0] {
            for &y in
                &[-5.0, -0.5, -1e-6, 0.0, 1e-6, 0.3, 5.0, 51.0, 54.3, 55.0, 71.0, 83.0, 1270.0, 1e4]
            {
                let s = transit_series_partial(a, y, 0, 0);
                assert!(s > 0.0 && s.is_finite(), "S({a}, {y}) = {s}");
                let (ha, hy) = (1e-4 * a, 1e-4 * (1.0 + f64::abs(y)));
                for (i, j) in ALL {
                    let got = transit_series_partial(a, y, i, j);
                    let fd = if i > 0 {
                        let f = |a: f64| transit_series_partial(a, y, i - 1, j);
                        (f(a + ha) - f(a - ha)) / (2.0 * ha)
                    } else {
                        let f = |y: f64| transit_series_partial(a, y, i, j - 1);
                        (f(y + hy) - f(y - hy)) / (2.0 * hy)
                    };
                    assert!(got.is_finite() && fd.is_finite(), "a={a} y={y} ({i},{j})");
                    // Relative to the partial, with a floor at the size a lower-order partial's
                    // rounding gives the difference (`ε·S/h`).
                    let e = (got - fd).abs() / (got.abs() + 1e-11 * s / ha.min(hy));
                    worst = worst.max(e); // nan-ok: both asserted finite above
                    assert!(
                        e <= TRANSIT_SERIES_FD_TOL,
                        "a={a} y={y} ({i},{j}): {got:e} vs FD {fd:e} (scaled {e:.2e})"
                    );
                }
            }
        }
        eprintln!("transit_series partials vs FD: worst scaled gap {worst:.2e}");
        assert!(transit_series_partial(2.0, 1.0, 5, 0).is_nan());
        // The lift onto a fourth-order jet type carries every partial through order 4 (#3619):
        // the polynomial's coefficient `∂^(i+j)S / (i! j!)` at `(i, j)`.
        type T4 = crate::sens::taylor::Taylor<2, 4, 15>;
        let (a, y) = (4.3, 5.0);
        let lifted = transit_series_g(T4::seed(a, 0), T4::seed(y, 1));
        const FACT: [f64; 5] = [1.0, 1.0, 2.0, 6.0, 24.0];
        for o in 0..=4u8 {
            for i in 0..=o {
                let j = o - i;
                let want = transit_series_partial(a, y, i, j);
                let got = lifted.c[graded(i, j)] * FACT[i as usize] * FACT[j as usize];
                assert!(
                    (got - want).abs() <= 1e-14 * (1.0 + want.abs()),
                    "lift ({i},{j}): {got:e} vs {want:e}"
                );
            }
        }
        assert!(transit_series_partial(0.0, 1.0, 0, 0).is_nan(), "a ≤ 0 is outside the domain");
    }

    /// G6 (#3258): from `y = 50 + a` up the series is the large-`y` expansion, never the Poisson
    /// sum, whose `O(√y)` terms made one Laplace evaluation slower than the ODE twin it replaced
    /// (thousands of terms per call at the `y ~ 1e4` an inner screen's extreme η reaches). Below
    /// the seam the Poisson sum serves. The two agree at the seam (both sides of it are in the
    /// FD test's grid). Dies when the expansion is dropped or never converges.
    #[test]
    fn large_y_takes_the_expansion_not_the_poisson_sum() {
        for &a in &[1.0, 1.0 + 1e-10, 4.3, 5.0, 21.0] {
            for (y, expansion) in [(49.9 + a, false), (50.0 + a, true), (1e4, true), (1e9, true)] {
                let before = TRANSIT_POISSON_SUMS.with(|c| c.get());
                // A distinct order each time, so the per-point cache cannot answer.
                let s = transit_series_partial(a, y, 1, 2);
                let sums = TRANSIT_POISSON_SUMS.with(|c| c.get()) - before;
                assert!(s.is_finite(), "a {a} y {y}: {s}");
                assert_eq!(sums == 0, expansion, "a {a} y {y}: {sums} Poisson sums");
            }
        }
        // Against the Poisson sum just past the seam, all ten partials.
        for &a in &[1.0, 4.3, 5.0, 21.0] {
            let y = 50.0 + a + 1.0;
            let asym = transit_series_asymptotic(a, y, 3).expect("converges past the seam");
            let pois = transit_series_poisson(a, y, 3);
            for k in 0..10 {
                let e = (asym[k] - pois[k]).abs() / (pois[k].abs() + 1e-15 * pois[0]);
                assert!(e < 1e-11, "a {a} partial {k}: {} vs {} ({e:.1e})", asym[k], pois[k]);
            }
        }
    }

    /// [`transit_series_partials_are_the_finite_differences_of_the_order_below`]'s bound:
    /// measured worst 5.6e-6 through order 3, 1.1e-5 with order 4 (#3619; macOS arm64), the
    /// central difference's own error at `h = 1e-4`. 4e-5 leaves ~4× headroom; the defects it
    /// guards are off by order one.
    const TRANSIT_SERIES_FD_TOL: f64 = 4e-5;
}
