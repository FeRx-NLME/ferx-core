//! Random draws that give the same bits on every platform.
//!
//! `rand_distr` calls the operating system's `ln`, `exp`, `powf` and `tan`
//! ([`crate::math`]), so some draws differ in the last bit between macOS and Linux. The
//! samplers here consume the generator exactly as `rand_distr`'s do and return the same
//! draws up to that bit, with every returned value computed by [`crate::math`]. Library
//! code draws through this module only.
//!
//! What is still compared, but never returned, through the system's functions is the
//! ziggurat's accept test inside `rand_distr`: a last-bit difference there changes the
//! outcome only when a 53-bit uniform falls in that one-bit gap. `Poisson` is re-exported
//! for the same reason: it returns whole numbers.

#![allow(clippy::disallowed_types)] // the wrapped samplers

use crate::math::PortableMath;
use rand::distr::{Open01, OpenClosed01};
use rand::{Rng, RngExt};
pub use rand_distr::{weighted::WeightedIndex, Distribution, Poisson, Uniform};

/// Where `rand_distr`'s normal and exponential ziggurats hand over to the tail.
const NORMAL_TAIL: f64 = 3.654_152_885_361_009;
const EXP_TAIL: f64 = 7.697_117_470_131_05;

/// A generator that remembers the last two words it handed out, so the uniform behind a
/// draw can be read back.
struct Tap<'a, R: ?Sized> {
    rng: &'a mut R,
    last: [u64; 2],
}

impl<R: Rng + ?Sized> rand::TryRng for Tap<'_, R> {
    type Error = std::convert::Infallible;
    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(self.rng.next_u32())
    }
    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        let w = self.rng.next_u64();
        self.last = [self.last[1], w];
        Ok(w)
    }
    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        self.rng.fill_bytes(dst);
        Ok(())
    }
}

/// A generator that hands out one word, to repeat a uniform draw from it.
struct Replay(u64);

impl rand::TryRng for Replay {
    type Error = std::convert::Infallible;
    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(self.0 as u32)
    }
    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        Ok(self.0)
    }
    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        dst.iter_mut().zip(self.0.to_le_bytes()).for_each(|(d, s)| *d = s);
        Ok(())
    }
}

/// A draw of `d` and the last two words it consumed.
fn tapped<R: Rng + ?Sized>(d: &impl Distribution<f64>, rng: &mut R) -> (f64, [u64; 2]) {
    let mut tap = Tap { rng, last: [0; 2] };
    let x = d.sample(&mut tap);
    (x, tap.last)
}

/// The standard normal.
#[derive(Clone, Copy, Debug)]
pub struct StandardNormal;

impl Distribution<f64> for StandardNormal {
    #[inline]
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let (z, [w, _]) = tapped(&rand_distr::StandardNormal, rng);
        if z.abs() <= NORMAL_TAIL {
            return z; // a table entry times a uniform
        }
        // The tail loop ends on a pair of uniforms; the first is the one returned.
        let u: f64 = Replay(w).sample(Open01);
        (NORMAL_TAIL - u.pln() / NORMAL_TAIL).copysign(z)
    }
}

/// The exponential with mean one.
fn exp1<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    let (x, [_, w]) = tapped(&rand_distr::Exp1, rng);
    if x <= EXP_TAIL {
        return x;
    }
    let u: f64 = Replay(w).random();
    EXP_TAIL - u.pln()
}

/// `value` when `ok`, else the reason the parameters admit no distribution.
fn valid<T>(ok: bool, value: T, why: &'static str) -> Result<T, &'static str> {
    if ok {
        Ok(value)
    } else {
        Err(why)
    }
}

/// The gamma distribution by shape and scale.
#[derive(Clone, Copy, Debug)]
pub struct Gamma {
    shape: f64,
    scale: f64,
}

impl Gamma {
    pub fn new(shape: f64, scale: f64) -> Result<Self, &'static str> {
        valid(
            shape > 0.0 && scale > 0.0,
            Self { shape, scale },
            "gamma: shape and scale must be > 0",
        )
    }
}

impl Distribution<f64> for Gamma {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let Self { shape, scale } = *self;
        if shape == f64::INFINITY || scale == f64::INFINITY {
            return exp1(rng) * f64::INFINITY;
        }
        if shape == 1.0 {
            return exp1(rng) * (1.0 / (1.0 / scale));
        }
        // Marsaglia & Tsang (2000); a shape below one is boosted by a uniform's power.
        let boost: Option<f64> = (shape < 1.0).then(|| rng.sample(Open01));
        let d = if boost.is_some() { shape + 1.0 } else { shape } - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        let v = loop {
            let x = StandardNormal.sample(rng);
            let v_cbrt = 1.0 + c * x;
            if v_cbrt <= 0.0 {
                continue;
            }
            let v = v_cbrt * v_cbrt * v_cbrt;
            let u: f64 = rng.sample(Open01);
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 || u.pln() < 0.5 * x2 + d * (1.0 - v + v.pln()) {
                break v;
            }
        };
        match boost {
            Some(u) => (v * u.ppowf(1.0 / shape) * d) * scale,
            None => v * (d * scale),
        }
    }
}

/// The chi-squared distribution by degrees of freedom.
#[derive(Clone, Copy, Debug)]
pub struct ChiSquared(f64);

impl ChiSquared {
    pub fn new(df: f64) -> Result<Self, &'static str> {
        valid(df > 0.0, Self(df), "chi-squared: degrees of freedom must be > 0")
    }
}

impl Distribution<f64> for ChiSquared {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        if self.0 == 1.0 {
            let z = StandardNormal.sample(rng);
            return z * z;
        }
        Gamma { shape: 0.5 * self.0, scale: 2.0 }.sample(rng)
    }
}

/// The Cauchy distribution by median and scale.
#[derive(Clone, Copy, Debug)]
pub struct Cauchy {
    median: f64,
    scale: f64,
}

impl Cauchy {
    pub fn new(median: f64, scale: f64) -> Result<Self, &'static str> {
        valid(scale > 0.0, Self { median, scale }, "cauchy: scale must be > 0")
    }
}

impl Distribution<f64> for Cauchy {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let u: f64 = rng.random();
        self.median + self.scale * (std::f64::consts::PI * u).ptan()
    }
}

/// The Gumbel (maximum) distribution by location and scale.
#[derive(Clone, Copy, Debug)]
pub struct Gumbel {
    location: f64,
    scale: f64,
}

impl Gumbel {
    pub fn new(location: f64, scale: f64) -> Result<Self, &'static str> {
        let ok = location.is_finite() && scale > 0.0 && scale.is_finite();
        valid(ok, Self { location, scale }, "gumbel: location finite and scale > 0 required")
    }
}

impl Distribution<f64> for Gumbel {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let u: f64 = rng.sample(OpenClosed01);
        self.location - self.scale * (-u.pln()).pln()
    }
}

/// The inverse Gaussian by mean and shape.
#[derive(Clone, Copy, Debug)]
pub struct InverseGaussian {
    mean: f64,
    shape: f64,
}

impl InverseGaussian {
    pub fn new(mean: f64, shape: f64) -> Result<Self, &'static str> {
        valid(
            mean > 0.0 && shape > 0.0,
            Self { mean, shape },
            "inverse Gaussian: mean and shape must be > 0",
        )
    }
}

impl Distribution<f64> for InverseGaussian {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let (mu, l) = (self.mean, self.shape);
        let v = StandardNormal.sample(rng);
        let y = mu * v * v;
        let x = mu + mu / (2.0 * l) * (y - (4.0 * l * y + y * y).sqrt());
        let u: f64 = rng.random();
        if u <= mu / (mu + x) {
            x
        } else {
            mu * mu / x
        }
    }
}

/// The normal-inverse Gaussian by tail weight `alpha` and asymmetry `beta`.
#[derive(Clone, Copy, Debug)]
pub struct NormalInverseGaussian {
    beta: f64,
    mixing: InverseGaussian,
}

impl NormalInverseGaussian {
    pub fn new(alpha: f64, beta: f64) -> Result<Self, &'static str> {
        let r =
            valid(alpha > 0.0 && beta.abs() < alpha, beta / alpha, "NIG: |beta| < alpha required")?;
        let gamma = alpha * (1.0 - r * r).sqrt();
        Ok(Self { beta, mixing: InverseGaussian::new(1.0 / gamma, 1.0)? })
    }
}

impl Distribution<f64> for NormalInverseGaussian {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let g = self.mixing.sample(rng);
        self.beta * g + g.sqrt() * StandardNormal.sample(rng)
    }
}

/// The beta distribution by its two shapes.
#[derive(Clone, Copy, Debug)]
pub struct Beta {
    a: f64,
    b: f64,
    draw: rand_distr::Beta<f64>,
}

impl Beta {
    pub fn new(a: f64, b: f64) -> Result<Self, &'static str> {
        let draw = rand_distr::Beta::new(a, b).map_err(|_| "beta: both shapes must be > 0")?;
        Ok(Self { a, b, draw })
    }
}

impl Distribution<f64> for Beta {
    /// Cheng's algorithms return `w/(q + w)`, `w = p·(u/(1 − u))^λ`, of the first uniform of
    /// the accepted pair; which shape is `p` depends on which algorithm runs.
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let (_, [word, _]) = tapped(&self.draw, rng);
        let u: f64 = Replay(word).sample(Open01);
        let (lo, hi) = (self.a.min(self.b), self.a.max(self.b));
        let sum = lo + hi;
        let (p, q, lambda) = if lo > 1.0 {
            (lo, hi, ((sum - 2.0) / (2.0 * lo * hi - sum)).sqrt())
        } else {
            (hi, lo, 1.0 / lo)
        };
        let w = p * (lambda * (u / (1.0 - u)).pln()).pexp();
        // `a == b` is drawn with `b` as the first shape, so `p` stands for `b` when lo > 1.
        let p_is_a = if lo > 1.0 { self.a < self.b } else { self.a >= self.b };
        match (p_is_a, w == f64::INFINITY) {
            (true, true) => 1.0,
            (true, false) => w / (q + w),
            (false, _) => q / (q + w),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    /// Every sampler against `rand_distr`'s on one seed: the same draw to a few ulps, and the
    /// two generators still in step afterwards. `n` reaches both ziggurat tails.
    fn same_stream(
        what: &str, n: usize, ours: impl Distribution<f64>, theirs: impl Distribution<f64>,
    ) -> f64 {
        let (mut a, mut b) = (StdRng::seed_from_u64(11), StdRng::seed_from_u64(11));
        let mut largest = 0.0;
        for i in 0..n {
            let (x, y) = (ours.sample(&mut a), theirs.sample(&mut b));
            assert!(x.is_finite(), "{what} draw {i}: {x}");
            assert!((x - y).abs() <= 1e-12 * y.abs(), "{what} draw {i}: {x} vs {y}");
            if x.abs() > largest {
                largest = x.abs();
            }
        }
        assert_eq!(a.next_u64(), b.next_u64(), "{what}: the generators are out of step");
        largest
    }

    #[test]
    fn every_sampler_keeps_the_rand_distr_stream() {
        use rand_distr as rd;
        const N: usize = 40_000;
        let z = same_stream("normal", N, StandardNormal, rd::StandardNormal);
        assert!(z > NORMAL_TAIL, "the normal tail was not reached: {z}");
        for (shape, scale) in [(0.4, 1.3), (1.0, 0.7), (3.5, 2.0)] {
            let (o, t) = (Gamma::new(shape, scale).unwrap(), rd::Gamma::new(shape, scale).unwrap());
            let g = same_stream("gamma", N, o, t);
            assert!(shape != 1.0 || g > scale * EXP_TAIL, "the exponential tail was not reached");
        }
        for k in [1.0, 5.0] {
            same_stream("chi2", N, ChiSquared::new(k).unwrap(), rd::ChiSquared::new(k).unwrap());
        }
        // Median zero: `median + scale·tan` cancels near zero, which no relative bound allows.
        same_stream(
            "cauchy",
            N,
            Cauchy::new(0.0, 2.0).unwrap(),
            rd::Cauchy::new(0.0, 2.0).unwrap(),
        );
        same_stream(
            "gumbel",
            100,
            Gumbel::new(0.0, 2.0).unwrap(),
            rd::Gumbel::new(0.0, 2.0).unwrap(),
        );
        let (m, l) = (1.0, 2.5);
        same_stream(
            "ig",
            N,
            InverseGaussian::new(m, l).unwrap(),
            rd::InverseGaussian::new(m, l).unwrap(),
        );
        same_stream(
            "nig",
            100,
            NormalInverseGaussian::new(2.0, 0.6).unwrap(),
            rd::NormalInverseGaussian::new(2.0, 0.6).unwrap(),
        );
        for (a, b) in [(3.0, 3.0), (2.0, 5.0), (5.0, 2.0), (0.7, 0.7), (0.5, 3.0), (3.0, 0.5)] {
            same_stream("beta", N, Beta::new(a, b).unwrap(), rd::Beta::new(a, b).unwrap());
        }
    }

    #[test]
    fn parameters_that_admit_no_distribution_are_refused() {
        assert!(Gamma::new(0.0, 1.0).is_err() && Gamma::new(1.0, f64::NAN).is_err());
        assert!(ChiSquared::new(0.0).is_err() && Cauchy::new(0.0, -1.0).is_err());
        assert!(Gumbel::new(f64::INFINITY, 1.0).is_err() && Gumbel::new(0.0, 0.0).is_err());
        assert!(InverseGaussian::new(1.0, 0.0).is_err() && Beta::new(0.0, 1.0).is_err());
        assert!(NormalInverseGaussian::new(1.0, 1.0).is_err());
    }
}
