//! Elementary functions that give the same bits on every platform.
//!
//! `f64::exp`, `ln`, `powf` and the rest call the operating system's math library. Apple's
//! and glibc's differ in the last bit on a fraction of a percent of inputs, and a fit
//! amplifies that: the same model and data stopped at different estimates on macOS and
//! Linux. These call the pure-Rust `libm` crate instead, which is compiled into the
//! library, so its result depends on the input alone. The exponential, a fifth of a fit, is
//! written out here (`exp_by_table`) from operations IEEE 754 rounds exactly.
//!
//! Library code uses these and never the `f64` methods; `clippy.toml` lists the banned
//! methods and `tools/preflight.sh clippy` denies them. `sqrt`, `abs`, `mul_add`, `floor`
//! and the other operations IEEE 754 rounds exactly are the same everywhere and stay as
//! they are.

macro_rules! portable_math {
    ($($(#[$doc:meta])* $method:ident, $name:ident($($arg:ident),*) -> $ret:ty = $body:expr;)*) => {
        /// The portable functions as methods, so a call reads like the `f64` one it
        /// replaces: `x.pexp()` for `x.exp()`.
        pub trait PortableMath: Copy {
            $($(#[$doc])* fn $method(self $(, $arg: f64)*) -> $ret;)*
        }
        impl PortableMath for f64 {
            $(#[inline] fn $method(self $(, $arg: f64)*) -> $ret { $name(self $(, $arg)*) })*
        }
        $($(#[$doc])* #[inline] pub fn $name(x: f64 $(, $arg: f64)*) -> $ret { $body(x $(, $arg)*) })*
    };
}

portable_math! {
    /// `e^x`.
    pexp, exp() -> f64 = exp_by_table;
    /// `e^x - 1`, accurate near zero.
    pexp_m1, exp_m1() -> f64 = libm::expm1;
    /// Natural logarithm.
    pln, ln() -> f64 = libm::log;
    /// `ln(1 + x)`, accurate near zero.
    pln_1p, ln_1p() -> f64 = libm::log1p;
    /// Base-2 logarithm.
    plog2, log2() -> f64 = libm::log2;
    /// Base-10 logarithm.
    plog10, log10() -> f64 = libm::log10;
    /// `x^e`.
    ppowf, powf(e) -> f64 = libm::pow;
    /// Sine.
    psin, sin() -> f64 = libm::sin;
    /// Cosine.
    pcos, cos() -> f64 = libm::cos;
    /// Sine and cosine.
    psin_cos, sin_cos() -> (f64, f64) = libm::sincos;
    /// Tangent.
    ptan, tan() -> f64 = libm::tan;
    /// Arcsine.
    pasin, asin() -> f64 = libm::asin;
    /// Arccosine.
    pacos, acos() -> f64 = libm::acos;
    /// Arctangent.
    patan, atan() -> f64 = libm::atan;
    /// Hyperbolic cosine.
    pcosh, cosh() -> f64 = libm::cosh;
    /// Hyperbolic tangent.
    ptanh, tanh() -> f64 = libm::tanh;
    /// Inverse hyperbolic tangent.
    patanh, atanh() -> f64 = libm::atanh;
    /// Cube root.
    pcbrt, cbrt() -> f64 = libm::cbrt;
    /// `sqrt(x² + y²)` without overflow.
    phypot, hypot(y) -> f64 = libm::hypot;
}

/// `e^x = 2^(k/128)·e^r`, `|r| ≤ ln 2/256`: a table of the 128 fractions and five terms of a
/// series, whose sixth is below 6e-19. A third of the work of `libm::exp`, which takes the
/// argument to `ln 2/2` only, and the last bit is right more often.
fn exp_by_table(x: f64) -> f64 {
    let [e] = exp_each([x]);
    e
}

/// [`exp`] of each of a few numbers. The steps are loops over all of them, which a compiler turns
/// into operations on pairs.
#[inline(always)]
pub(crate) fn exp_each<const N: usize>(x: [f64; N]) -> [f64; N] {
    // Past this a result can leave the normal numbers. (`all`, not `any`: a `NaN` fails it.)
    if !x.iter().all(|x| x.abs() < 708.0) {
        return x.map(|x| if N > 1 && x.abs() < 708.0 { exp(x) } else { libm::exp(x) });
    }
    // 1.5·2^52. Adding it rounds to an integer, which the low bits of the sum then hold.
    const ROUND: f64 = 6_755_399_441_055_744.0;
    // `ln 2/128` as 33 bits, so that `k` times it is exact, and the rest.
    const HI: f64 = f64::from_bits((LN_2 / 128.0).to_bits() & !0xf_ffff);
    const LO: f64 = (LN_2 / 128.0 - HI) + LN_2_LOW / 128.0;
    let bits = x.map(|x| (x * (128.0 / LN_2) + ROUND).to_bits());
    let mut e = [0.0; N];
    let mut scale = [0.0; N];
    for i in 0..N {
        let (value, rest) = EXP2[(bits[i] % 128) as usize];
        // `2^(k div 128)` into the exponent.
        scale[i] = f64::from_bits(value.to_bits().wrapping_add((bits[i] >> 7) << 52));
        e[i] = rest;
    }
    for i in 0..N {
        let k = f64::from_bits(bits[i]) - ROUND;
        let r = (x[i] - k * HI) - k * LO;
        let r2 = r * r;
        let more =
            e[i] + r + r2 * (0.5 + r * (1.0 / 6.0)) + r2 * r2 * (1.0 / 24.0 + r * (1.0 / 120.0));
        e[i] = scale[i] + scale[i] * more;
    }
    e
}

use std::f64::consts::LN_2;
/// `ln 2 − LN_2`.
const LN_2_LOW: f64 = 2.319_046_813_846_299_6e-17;

/// `2^(i/128)` as the nearest number and what is left of it, relative to that number.
static EXP2: [(f64, f64); 128] = {
    let (mut table, mut i) = ([(1.0, 0.0); 128], 1);
    while i < 128 {
        // The series of `exp(i·ln 2/128)`, from its last term in, on pairs of numbers.
        let x = times((LN_2, LN_2_LOW), (i as f64 / 128.0, 0.0));
        let (mut sum, mut n) = ((1.0, 0.0), 30);
        while n > 0 {
            let term = over(times(x, sum), n as f64);
            let (one, low) = two_sum(1.0, term.0);
            sum = two_sum(one, low + term.1);
            n -= 1;
        }
        table[i] = (sum.0, sum.1 / sum.0);
        i += 1;
    }
    table
};

/// `a + b` and its rounding error.
const fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// `a·b` and its rounding error, over halves of 26 bits.
const fn two_product(a: f64, b: f64) -> (f64, f64) {
    const fn high(a: f64) -> f64 {
        let c = 134_217_729.0 * a; // 2^27 + 1
        c - (c - a)
    }
    let (p, ah, bh) = (a * b, high(a), high(b));
    let (al, bl) = (a - ah, b - bh);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

const fn times(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (p, e) = two_product(a.0, b.0);
    two_sum(p, e + (a.0 * b.1 + a.1 * b.0))
}

const fn over(a: (f64, f64), n: f64) -> (f64, f64) {
    let q = a.0 / n;
    let (p, e) = two_product(q, n);
    two_sum(q, ((a.0 - p) - e + a.1) / n)
}

#[cfg(test)]
mod tests {
    use super::*;

    type Unary = fn(f64) -> f64;

    /// Each function, the system's version of it, an input range, and [`sweep`]'s digest.
    const FUNCTIONS: [(&str, Unary, Unary, [f64; 2], u64); 18] = [
        ("exp", exp, f64::exp, [-30.0, 30.0], 0xf0e9_d321_08fe_b48f),
        ("exp_m1", exp_m1, f64::exp_m1, [-3.0, 3.0], 0x3393_f99e_e80b_59ba),
        ("ln", ln, f64::ln, [1e-6, 50.0], 0x2a0f_8c99_cd7c_e84a),
        ("ln_1p", ln_1p, f64::ln_1p, [-0.9, 5.0], 0xb649_3cfc_29aa_89d7),
        ("log2", log2, f64::log2, [1e-6, 50.0], 0xd2c6_7b79_1c6f_9818),
        ("log10", log10, f64::log10, [1e-6, 50.0], 0xccfc_1092_e5a7_0068),
        ("powf 0.75", |x| powf(x, 0.75), |x| x.powf(0.75), [1e-6, 50.0], 0x9ad5_caae_81c5_2189),
        ("sin", sin, f64::sin, [-10.0, 10.0], 0x8ef3_11d4_81a2_657b),
        ("cos", cos, f64::cos, [-10.0, 10.0], 0x2f4e_1aa2_bd5f_a25b),
        (
            "sin_cos",
            |x| sin_cos(x).0 - sin_cos(x).1,
            |x| x.sin() - x.cos(),
            [-10.0, 10.0],
            0x9775_487b_631d_7b6b,
        ),
        ("tan", tan, f64::tan, [-1.5, 1.5], 0xd1f7_4ccc_b5da_45c6),
        ("asin", asin, f64::asin, [-1.0, 1.0], 0x55e2_3104_c6a7_eba5),
        ("acos", acos, f64::acos, [-1.0, 1.0], 0xe8fa_e9c5_6b9d_0095),
        ("atan", atan, f64::atan, [-10.0, 10.0], 0x5c72_c6aa_5e45_7bff),
        ("cosh", cosh, f64::cosh, [-10.0, 10.0], 0x75e4_9379_6f95_3fb3),
        ("tanh", tanh, f64::tanh, [-3.0, 3.0], 0x56ad_d908_4a52_8ca2),
        ("cbrt", cbrt, f64::cbrt, [-50.0, 50.0], 0xc178_8221_f5d9_40a5),
        ("hypot 1.5", |x| hypot(x, 1.5), |x| x.hypot(1.5), [-50.0, 50.0], 0x1004_5cf9_eaee_572f),
    ];

    /// 10,000 evenly spaced inputs, and an FNV-1a digest of the bits `f` returns for them.
    fn sweep(f: Unary, [lo, hi]: [f64; 2]) -> (Vec<f64>, u64) {
        let xs: Vec<f64> = (0..10_000).map(|i| lo + (hi - lo) * (i as f64 / 9_999.0)).collect();
        let digest = xs.iter().fold(0xcbf2_9ce4_8422_2325, |h: u64, &x| {
            (h ^ f(x).to_bits()).wrapping_mul(0x0000_0100_0000_01b3)
        });
        (xs, digest)
    }

    /// The bits are the same on every platform: one digest per function, recorded on macOS
    /// arm64 and equal on Linux arm64. Dies on any function that goes back to the system's
    /// library, on whichever platform differs from the recording one.
    #[test]
    fn every_function_returns_the_recorded_bits() {
        let got: Vec<(&str, u64)> =
            FUNCTIONS.iter().map(|(name, f, _, range, _)| (*name, sweep(*f, *range).1)).collect();
        let want: Vec<(&str, u64)> = FUNCTIONS.iter().map(|f| (f.0, f.4)).collect();
        assert_eq!(got, want, "{got:#x?}");
    }

    /// The exponential's last bit: `e` itself, products that must return their factors' result
    /// to two roundings, and the ends of the range, which `libm` answers.
    #[test]
    fn the_exponential_is_right_to_its_last_bit() {
        assert_eq!(exp(1.0).to_bits(), std::f64::consts::E.to_bits());
        assert_eq!((exp(0.0), exp(-0.0), exp(1e-320)), (1.0, 1.0, 1.0));
        for x in sweep(exp, [-700.0, 700.0]).0 {
            let (a, b) = (exp(x), libm::exp(x));
            assert!((a - b).abs() <= 1.5 * f64::EPSILON * b, "exp({x}) = {a} vs {b}");
            assert!((a * exp(-x) - 1.0).abs() <= 2.0 * f64::EPSILON, "exp({x})");
        }
        for (x, y) in [(710.0, f64::INFINITY), (-746.0, 0.0), (f64::NEG_INFINITY, 0.0)] {
            assert_eq!(exp(x), y);
        }
        assert!(exp(f64::NAN).is_nan() && exp(-745.0) > 0.0);
        // Several at once are the same numbers, one of them out of range or not.
        for x in [[-3.0, 0.1, -40.0, 0.0], [-3.0, -900.0, -40.0, -720.0]] {
            assert_eq!(exp_each(x).map(f64::to_bits), x.map(|x| exp(x).to_bits()));
        }
    }

    /// Each name maps to its own function, to a few ulps of the system's.
    #[test]
    fn every_function_agrees_with_the_system_library() {
        for (name, ours, system, range, _) in FUNCTIONS {
            for x in sweep(ours, range).0 {
                let (a, b) = (ours(x), system(x));
                assert!((a - b).abs() <= 1e-14 * b.abs().max(0.1), "{name}({x}) = {a} vs {b}");
            }
        }
        for x in [-0.99, -0.3, 1e-9, 0.5, 0.999] {
            let (a, b) = (atanh(x), x.atanh());
            assert!((a - b).abs() <= 1e-13 * b.abs(), "atanh({x}) = {a} vs {b}");
        }
    }
}
