//! Elementary functions that give the same bits on every platform.
//!
//! `f64::exp`, `ln`, `powf` and the rest call the operating system's math library. Apple's
//! and glibc's differ in the last bit on a fraction of a percent of inputs, and a fit
//! amplifies that: the same model and data stopped at different estimates on macOS and
//! Linux. These call the pure-Rust `libm` crate instead, which is compiled into the
//! library, so its result depends on the input alone.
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
    pexp, exp() -> f64 = libm::exp;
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

#[cfg(test)]
mod tests {
    use super::*;

    type Unary = fn(f64) -> f64;

    /// Each function, the system's version of it, an input range, and [`sweep`]'s digest.
    const FUNCTIONS: [(&str, Unary, Unary, [f64; 2], u64); 18] = [
        ("exp", exp, f64::exp, [-30.0, 30.0], 0x2414_8f21_2323_dc53),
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
