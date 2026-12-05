//! Analytical closed forms for absorption models that are **closed under
//! exponential tilting** — the #386 / absorption-Phase-3 acceleration that moves
//! `transit()` (#386) and `igd()` (inverse-Gaussian, #790) off the numerical ODE
//! forcing path onto the analytic `pk` path, where sensitivities come from
//! `sens/`'s generic `PkNum` kernels (compiled plans) rather than finite differences.
//!
//! ## The tilting identity
//!
//! A 1-cpt central compartment fed by an absorption-time density `f` (with
//! `∫₀^∞ f = 1`, so the whole `F·Dose` is eventually delivered) and eliminated at
//! rate `ke` has
//!
//! ```text
//!   A_central(t) = F·Dose · ∫₀ᵗ f(u) e^{-ke(t-u)} du
//!                = F·Dose · e^{-ke t} ∫₀ᵗ f(u) e^{ke u} du.
//! ```
//!
//! Writing the MGF `M(k) = ∫₀^∞ e^{ku} f(u) du` and the CDF of the
//! exponentially-tilted density `g(u) = e^{ku} f(u) / M(k)` as
//! `G(t; k) = (1/M(k)) ∫₀ᵗ e^{ku} f(u) du`, the inner integral is `M(k)·G(t; k)`,
//! so
//!
//! ```text
//!   C(t) = A_central(t)/V = (F·Dose/V) · M(ke) · e^{-ke t} · G(t; ke).
//! ```
//!
//! Any density that is *closed under tilting* — its tilted form stays in the same
//! family with a closed-form CDF — therefore gives an elementary `C(t)`. The
//! [`TiltedAbsorption`] trait captures the two pieces `M` and `G`; [`convolve_1cpt`]
//! assembles them. A 2-cpt disposition decomposes into the same tilting form at
//! its two macro-rates `α`, `β` — see [`convolve_2cpt`] (#386 Phase-3 PR D).
//!
//! ## Generic over `PkNum`
//!
//! Every function here is written once over `T: PkNum` (the `sens/ *_g<T>`
//! convention), so `T = f64` gives the plain concentration and `T = Dual2<N>`
//! gives the exact `∂C/∂θ`, `∂C/∂η` (and 2nd-order) gradients FOCE/FOCEI need —
//! no hand-derived absorption-gradient rule and no ODE solve. The non-elementary
//! `∂/∂a` of the incomplete gamma rides through [`regularized_gamma_p`], which is
//! itself generic over `PkNum` (#386 PR B).
//!
//! ## Domain
//!
//! The tilting identity needs `ke` below the MGF's abscissa of convergence
//! (`ke < KTR` for transit). Physically this is "elimination slower than the
//! absorption rate constant" — the usual absorption-rate-limited regime.
//!
//! **Transit has no domain limit** (#3258): from `KTR·(1 − δ)` up it is evaluated as
//! `s^a e^{−s}/Γ(a+1) · S(a, (k − KTR)t)` ([`PkNum::transit_series`]), which holds for every
//! `k` (flip-flop included) and keeps its jets where the tilting product's `M(k)` diverges.
//! Below the band the product is unchanged. **IG** keeps the limit: a flip-flop IG subject is
//! kept on the numerical ODE forcing path by the dispatch.

use crate::sens::num::{BranchCmp, PkNum};
use crate::stats::special::{log_normal_cdf_g, normal_cdf_g, regularized_gamma_p};

/// An absorption-time distribution that is **closed under exponential tilting**:
/// both its MGF `M(k) = E[e^{kX}]` and the CDF of the `e^{kt}`-tilted density have
/// closed forms. Implementors plug into [`convolve_1cpt`] / [`convolve_2cpt`]
/// to give an elementary central-compartment concentration.
///
/// Generic over the numeric type `T` so one implementation serves both the
/// scalar prediction (`T = f64`) and its `Dual2` sensitivities.
pub trait TiltedAbsorption<T: PkNum> {
    /// Moment-generating function `M(k) = E[e^{kX}] = ∫₀^∞ e^{ku} f(u) du`, for
    /// `k` below the distribution's abscissa of convergence.
    fn mgf(&self, k: T) -> T;

    /// CDF at `t` of the `e^{ku}`-tilted density `g(u) = e^{ku} f(u) / M(k)`,
    /// i.e. `G(t; k) = (1/M(k)) ∫₀ᵗ e^{ku} f(u) du`.
    fn tilted_cdf(&self, t: T, k: T) -> T;

    /// `w · ∫₀ᵗ f(u) e^{−k(t−u)} du`, the weighted unit-dose convolution. The default is the
    /// tilting product `((w·M(k))·e^{−kt})·G(t; k)`, valid below the MGF's abscissa; an
    /// implementor with a form valid past it overrides this (transit, #3258).
    fn convolved_weighted(&self, t: T, k: T, w: T) -> T {
        tilting_product(self, t, k, w)
    }

    /// `∫_{t0}^{t1} f(u) e^{−k(t1−u)} du`, the windowed term of `windowed_tilted_term`. The
    /// default is `(M(k)·e^{−k t1})·(G(t1; k) − G(t0; k))`, valid below the MGF's abscissa.
    fn windowed(&self, t0: T, t1: T, k: T) -> T {
        tilting_window(self, t0, t1, k)
    }
}

/// [`TiltedAbsorption::convolved_weighted`]'s default, a function so an override can keep it
/// on its own domain.
#[inline]
fn tilting_product<T: PkNum, A: TiltedAbsorption<T> + ?Sized>(abs: &A, t: T, k: T, w: T) -> T {
    w * abs.mgf(k) * (-(k * t)).exp() * abs.tilted_cdf(t, k)
}

/// [`TiltedAbsorption::windowed`]'s default, a function so an override can keep it on its own
/// domain.
#[inline]
fn tilting_window<T: PkNum, A: TiltedAbsorption<T> + ?Sized>(abs: &A, t0: T, t1: T, k: T) -> T {
    abs.mgf(k) * (-(k * t1)).exp() * (abs.tilted_cdf(t1, k) - abs.tilted_cdf(t0, k))
}

/// Savic et al. (2007) transit-compartment absorption: the dose's first-passage
/// time into central is `Gamma(shape = n+1, rate = KTR)` with `KTR = (n+1)/mtt`.
/// The Gamma family is closed under exponential tilting, so both
/// [`TiltedAbsorption`] pieces are elementary.
///
/// This is the *continuous-N* Savic approximation (`n` need not be an integer) —
/// the same `transit(n, mtt)` density the ODE forcing path implements (see
/// [`crate::pk::absorption::PreparedInputRate`]). With `n = 0` the chain reduces
/// to first-order absorption with `ka = KTR = 1/mtt`.
pub struct TransitAbsorption<T: PkNum> {
    /// Number of transit compartments (continuous), `n ≥ 0`.
    pub n: T,
    /// Mean transit time, `mtt > 0`.
    pub mtt: T,
}

impl<T: PkNum> TransitAbsorption<T> {
    /// Transit rate constant `KTR = (n+1)/mtt`.
    #[inline]
    fn ktr(&self) -> T {
        (self.n + T::from_f64(1.0)) / self.mtt
    }

    /// Whether `k` takes the series arm: `k ≥ KTR·(1 − δ)` ([`TRANSIT_SEAM_DELTA`]). A
    /// decision through the branch API, so a recording guards it per rate (#3258).
    #[inline]
    fn series_arm(&self, k: T) -> bool {
        k.br_cmp(BranchCmp::Ge, self.ktr() * T::from_f64(1.0 - TRANSIT_SEAM_DELTA))
    }

    /// The unit-dose convolution `∫₀ᵗ f(u) e^{−k(t−u)} du` by the series form, valid for
    /// every `k`:
    ///
    /// ```text
    ///   s^a e^{−s} / Γ(a+1) · S(a, (k − KTR)·t),   a = n + 1,  s = KTR·t,
    /// ```
    ///
    /// with `S` = [`PkNum::transit_series`]. Every factor is positive, so nothing cancels, and
    /// no factor diverges as `k → KTR` (where the tilting product's `M(k)` does). `0` for
    /// `t ≤ 0`, and when the prefactor underflows (`a·ln s − s < −747`; `S ≤ e^{δ·s}` inside
    /// the band, so the product is below the smallest normal number there too).
    fn series_conv(&self, t: T, k: T) -> T {
        if t.br_cmp_c(BranchCmp::Le, 0.0) {
            return T::from_f64(0.0);
        }
        let one = T::from_f64(1.0);
        let a = self.n + one;
        let ktr = self.ktr();
        let s = ktr * t;
        let ln_pref = a * s.ln() - s;
        if ln_pref.br_cmp_c(BranchCmp::Lt, -747.0) {
            return T::from_f64(0.0);
        }
        (ln_pref - (a + one).ln_gamma()).exp() * a.transit_series((k - ktr) * t)
    }
}

/// Width of the band below `KTR` that the transit series serves (#3258): `k ≥ KTR·(1 − δ)`.
/// The tilting product `M(k)·e^{−kt}·P(a, (KTR − k)t)` loses its jets as `k → KTR⁻` (its
/// `M` and `P` factors cancel: second-derivative error 1.3e-9 at `k = KTR(1 − 1e-2)`,
/// 1.7e-1 at `KTR(1 − 1e-6)`, a = 5, t = 10; plan amendment row 5), so the series takes over
/// before it. Below the band the product is unchanged bit for bit.
pub(crate) const TRANSIT_SEAM_DELTA: f64 = 1e-2;

impl<T: PkNum> TiltedAbsorption<T> for TransitAbsorption<T> {
    fn mgf(&self, k: T) -> T {
        // Gamma(n+1, KTR) MGF: M(k) = (KTR/(KTR−k))^{n+1}, converges for k < KTR.
        let ktr = self.ktr();
        // Enforce the domain at the point of violation: above the abscissa the base
        // KTR/(KTR−k) goes negative and `.pow` of a non-integer exponent is NaN,
        // which would otherwise propagate silently into the likelihood. The product
        // arm is taken only below `KTR·(1 − δ)` (`series_arm`; the series serves the
        // rest, #3258), so this never fires on a valid call — it catches a regression
        // of that gate in tests.
        // A debug check on values: skipped on a dependent recorded value (nothing to check
        // there that a guard would not over-constrain).
        debug_assert!(
            k.nonrec_val().zip(ktr.nonrec_val()).is_none_or(|(a, b)| a < b),
            "transit MGF diverges for k ≥ KTR; only the series arm may serve k near or past KTR"
        );
        (ktr / (ktr - k)).pow(self.n + T::from_f64(1.0))
    }

    fn tilted_cdf(&self, t: T, k: T) -> T {
        // The e^{ku}-tilted Gamma(n+1, KTR) is Gamma(n+1, KTR−k); its CDF at t is
        // the regularized lower incomplete gamma P(n+1, (KTR−k)·t).
        let ktr = self.ktr();
        regularized_gamma_p(self.n + T::from_f64(1.0), (ktr - k) * t)
    }

    /// The series form from `KTR·(1 − δ)` up, which serves every `k` there (flip-flop
    /// included); the tilting product below, bit for bit.
    fn convolved_weighted(&self, t: T, k: T, w: T) -> T {
        if self.series_arm(k) {
            w * self.series_conv(t, k)
        } else {
            tilting_product(self, t, k, w)
        }
    }

    /// `conv(t1) − e^{−k(t1−t0)}·conv(t0)` from `KTR·(1 − δ)` up (both terms positive past
    /// `KTR`, where the integrand grows, so only a short window cancels); the tilting product
    /// below, bit for bit.
    fn windowed(&self, t0: T, t1: T, k: T) -> T {
        if self.series_arm(k) {
            self.series_conv(t1, k) - (-(k * (t1 - t0))).exp() * self.series_conv(t0, k)
        } else {
            tilting_window(self, t0, t1, k)
        }
    }
}

/// Freijer & Post inverse-Gaussian (convection–dispersion) absorption: the dose's
/// first-passage time into central is `InverseGaussian(μ = MAT, λ = MAT/CV²)`. The
/// IG family is closed under exponential tilting, so both [`TiltedAbsorption`]
/// pieces are elementary in the normal CDF `Φ` (#790).
///
/// This is the same `igd(mat, cv2)` density the ODE forcing path implements (see
/// [`crate::pk::absorption::PreparedInputRate::InverseGaussian`]); the closed form
/// replaces the ODE solve with exact tolerance-free `Dual2` gradients. Unlike transit
/// (whose stiff-ish ODE makes the closed form much faster), IG's ODE is non-stiff and
/// cheap, so this is a correctness/consistency path, **not** a speed win — the
/// normal-CDF terms ride the incomplete-gamma continued fraction ([`normal_cdf_g`] /
/// [`log_normal_cdf_g`]), which is ~2× slower per eval than integrating `igd()` (#790).
/// `MAT` is the mean absorption time; `CV²` the squared coefficient of variation of the
/// absorption-time distribution (so the shape is `λ = μ/CV²`, i.e. `lambda = mat / cv2`).
/// The dispatcher constructs this from the user's `(mat, cv2)`.
pub struct IgAbsorption<T: PkNum> {
    /// Mean absorption time `μ = MAT > 0`.
    pub mat: T,
    /// Inverse-Gaussian shape `λ = MAT/CV² > 0`.
    pub lambda: T,
}

impl<T: PkNum> IgAbsorption<T> {
    /// `2μ²/λ` — the coefficient of `k` under the tilting square root. Equals
    /// `2·MAT·CV²`, so the MGF's abscissa of convergence `k < λ/(2μ²)` is
    /// `k < 1/(2·MAT·CV²)`.
    #[inline]
    fn two_mu2_over_lambda(&self) -> T {
        T::from_f64(2.0) * self.mat * self.mat / self.lambda
    }

    /// `λ/μ` (`= 1/CV²`) — the MGF/tilt scale factor.
    #[inline]
    fn lambda_over_mu(&self) -> T {
        self.lambda / self.mat
    }

    /// Tilt factor `r(k) = √(1 − 2μ²k/λ)`; the tilted mean is `μ* = μ/r`. Real for
    /// `k < λ/(2μ²)`; [`PkNum::sqrt`]'s non-positive guard keeps a domain violation
    /// finite (flat 0) rather than `NaN`, but the dispatch guards `k` upstream.
    #[inline]
    fn tilt_r(&self, k: T) -> T {
        (T::from_f64(1.0) - self.two_mu2_over_lambda() * k).sqrt()
    }
}

impl<T: PkNum> TiltedAbsorption<T> for IgAbsorption<T> {
    fn mgf(&self, k: T) -> T {
        // IG(μ,λ) MGF: M(k) = exp((λ/μ)(1 − √(1 − 2μ²k/λ))), converging for
        // k < λ/(2μ²) = 1/(2·MAT·CV²). Above the abscissa the radicand goes
        // negative; `sqrt` then clamps to a finite (wrong) value rather than NaN,
        // so — unlike transit's `.pow` — this can't poison the likelihood, but the
        // dispatch still guards `ke < 1/(2·MAT·CV²)` upstream (routing to the ODE
        // `igd()` twin otherwise). The assert catches a guard regression in tests.
        debug_assert!(
            (self.two_mu2_over_lambda() * k).nonrec_val().is_none_or(|p| p < 1.0),
            "IG MGF diverges for k ≥ λ/(2μ²); caller must guard ke < 1/(2·MAT·CV²)"
        );
        (self.lambda_over_mu() * (T::from_f64(1.0) - self.tilt_r(k))).exp()
    }

    fn tilted_cdf(&self, t: T, k: T) -> T {
        // The e^{ku}-tilted IG(μ,λ) is IG(μ* = μ/r, λ) with r = √(1 − 2μ²k/λ). Its
        // CDF is the standard inverse-Gaussian CDF
        //   F_IG(t; μ*, λ) = Φ(z₁) + exp(2λ/μ*)·Φ(z₂),
        //   z₁ = √(λ/t)(t/μ* − 1),   z₂ = −√(λ/t)(t/μ* + 1),
        // written via `r` (t/μ* = t·r/μ, 2λ/μ* = 2λr/μ) so the diverging μ* = μ/r at
        // the abscissa never forms. The second term multiplies an astronomically
        // large `exp(2λ/μ*)` (for small CV²) by a vanishing `Φ(z₂)`; evaluating it as
        // `exp(2λ/μ* + ln Φ(z₂))` via [`log_normal_cdf_g`] avoids the catastrophic
        // cancellation of a direct product (which would underflow to a spurious 0).
        // `z₂ < 0` for all `t > 0`, so the log form is always in its stable regime.
        if t.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0) {
            return T::from_f64(0.0);
        }
        let r = self.tilt_r(k);
        let q_t = (self.lambda / t).sqrt(); // √(λ/t)
        let tr_over_mu = t * r / self.mat; // t/μ* = t·r/μ
        let z1 = q_t * (tr_over_mu - T::from_f64(1.0));
        let z2 = -(q_t * (tr_over_mu + T::from_f64(1.0)));
        let two_lambda_over_mu_star = T::from_f64(2.0) * self.lambda_over_mu() * r; // 2λ/μ*
        normal_cdf_g(z1) + (two_lambda_over_mu_star + log_normal_cdf_g(z2)).exp()
    }
}

/// Central-compartment concentration at time `t` for a single dose absorbed into
/// a **1-cpt** disposition through `abs`, eliminated at rate `ke = CL/V`:
///
/// ```text
///   C(t) = (F·Dose/V) · M(ke) · e^{-ke t} · G(t; ke).
/// ```
///
/// `f_dose_over_v = F·Dose/V`. Evaluated by [`TiltedAbsorption::convolved_weighted`]: for
/// transit every `ke` is in the domain (the series form past `KTR`, #3258); for IG `ke` must be
/// below the MGF abscissa, which the caller guards upstream.
#[inline]
pub fn convolve_1cpt<T: PkNum, A: TiltedAbsorption<T>>(
    abs: &A, t: T, ke: T, f_dose_over_v: T,
) -> T {
    abs.convolved_weighted(t, ke, f_dose_over_v)
}

/// The **windowed** tilting term: the part of one unit dose absorbed through `abs` during
/// the window `[t0, t1]` (elapsed times since the dose's arrival), carried to `t1` under a
/// single disposition exponential `e^{-k(t1−u)}`:
///
/// ```text
///   W(t0, t1; k) = ∫_{t0}^{t1} f(u) e^{-k(t1−u)} du = M(k) · e^{-k t1} · [G(t1; k) − G(t0; k)].
/// ```
///
/// With `t0 = 0` it is the per-unit-dose [`convolve_1cpt`] amount. The window is what lets
/// `k` change between windows (#1560): the event-driven absorption walk
/// (`crate::pk::absorption_walk`) carries the amount already delivered across a record where
/// the disposition changes, and adds each open dose's delivery over the next window at that
/// window's rate. `G(t ≤ 0; k) = 0` for both kernels, so a window beginning at the arrival
/// needs no special case — and, under `Dual2`, contributes no jet from its lower limit.
///
/// Same domain as [`convolve_1cpt`] (transit: every `k`; IG: below its MGF abscissa), through
/// [`TiltedAbsorption::windowed`].
#[inline]
pub(crate) fn windowed_tilted_term<T: PkNum, A: TiltedAbsorption<T>>(
    abs: &A, t0: T, t1: T, k: T,
) -> T {
    abs.windowed(t0, t1, k)
}

/// Central-compartment concentration at time `t` for a single dose absorbed into a
/// **2-cpt** disposition through `abs`, with macro-rate constants `α ≥ β` and
/// peripheral micro-rate `k21` (all from
/// `crate::sens::two_cpt::macro_rates_g`):
///
/// ```text
///   C(t) = (F·Dose/V1) · [ cα·M(α)·e^{-α t}·G(t; α) + cβ·M(β)·e^{-β t}·G(t; β) ],
///   cα = (α−k21)/(α−β),   cβ = (k21−β)/(α−β)    (cα + cβ = 1).
/// ```
///
/// The 2-cpt IV-bolus central impulse response is the bi-exponential
/// `(1/V1)[cα e^{-αt} + cβ e^{-βt}]` (the same `cα`, `cβ` as
/// [`crate::sens::two_cpt::two_cpt_iv_bolus_amt_g`]); convolving each disposition
/// exponential with the absorption density turns `e^{-rate·t}` into the tilting
/// form `M(rate)·e^{-rate·t}·G(t; rate)`, so each term is one [`convolve_1cpt`]
/// call. With a degenerate absorption (`M ≡ 1`, `G ≡ 1`, e.g. transit `mtt → 0`)
/// it reduces to the IV bolus; with first-order absorption (transit `n = 0`) it
/// reduces to [`crate::sens::two_cpt::two_cpt_oral_amt_g`].
///
/// `f_dose_over_v1 = F·Dose/V1`. Each rate takes its own arm of
/// [`TiltedAbsorption::convolved_weighted`], so for transit any `α`, `β` are in the domain
/// (#3258); IG needs both below its MGF abscissa, guarded by the caller. The caller also
/// excludes the confluent `α = β` case (`diff → 0`).
#[inline]
pub fn convolve_2cpt<T: PkNum, A: TiltedAbsorption<T>>(
    abs: &A, t: T, alpha: T, beta: T, k21: T, f_dose_over_v1: T,
) -> T {
    let diff = alpha - beta;
    let c_alpha = (alpha - k21) / diff;
    let c_beta = (k21 - beta) / diff;
    // Each term is c·M(rate)·e^{-rate·t}·G(t;rate) — one convolve_1cpt with the
    // coefficient passed as its `f_dose_over_v` weight; the shared F·Dose/V1 scales
    // the sum. No second copy of the tilting algebra.
    f_dose_over_v1 * (convolve_1cpt(abs, t, alpha, c_alpha) + convolve_1cpt(abs, t, beta, c_beta))
}

/// Peripheral-compartment **concentration** at time `t` (`A2(t)/V2`) for a single
/// dose absorbed into a 2-cpt disposition through `abs`, with macro-rates `α ≥ β`
/// and central→peripheral micro-rate `k12 = Q/V1`:
///
/// ```text
///   C2(t) = (F·Dose/V2) · (k12/(α−β)) · [ M(β)·e^{-β t}·G(t; β) − M(α)·e^{-α t}·G(t; α) ].
/// ```
///
/// The peripheral IV-bolus impulse response (amount) is
/// `(k12/(α−β))·(e^{-βt} − e^{-αt})`; convolving with the absorption density and
/// dividing by `V2` gives the two-term tilting form above (each a [`convolve_1cpt`]
/// call with the shared coefficient). Used only for `[derived]` peripheral amounts
/// — the likelihood needs only the central concentration ([`convolve_2cpt`]).
/// Same domain requirement and `α ≠ β` exclusion as [`convolve_2cpt`].
#[inline]
pub(crate) fn convolve_2cpt_peripheral<T: PkNum, A: TiltedAbsorption<T>>(
    abs: &A, t: T, alpha: T, beta: T, k12: T, f_dose_over_v2: T,
) -> T {
    let coeff = f_dose_over_v2 * k12 / (alpha - beta);
    convolve_1cpt(abs, t, beta, coeff) - convolve_1cpt(abs, t, alpha, coeff)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sens::dual2::Dual2;
    use crate::stats::special::ln_gamma;
    use approx::assert_relative_eq;

    /// `f64` concentration for a transit model, for the value-level tests.
    fn conc(n: f64, mtt: f64, t: f64, ke: f64, f_dose_over_v: f64) -> f64 {
        let abs = TransitAbsorption { n, mtt };
        convolve_1cpt(&abs, t, ke, f_dose_over_v)
    }

    /// Same concentration with `n`, `mtt`, `ke` seeded as the three `Dual2`
    /// variables (dims 0, 1, 2), so `.grad`/`.hess` carry the exact derivatives.
    fn dual_conc(n: f64, mtt: f64, t: f64, ke: f64, f_dose_over_v: f64) -> Dual2<3> {
        let abs = TransitAbsorption { n: Dual2::<3>::var(n, 0), mtt: Dual2::<3>::var(mtt, 1) };
        convolve_1cpt(
            &abs,
            Dual2::<3>::from_f64(t),
            Dual2::<3>::var(ke, 2),
            Dual2::<3>::from_f64(f_dose_over_v),
        )
    }

    /// With `n = 0` the transit chain is exponential absorption with
    /// `ka = KTR = 1/mtt`, so `convolve_1cpt` must reproduce the Bateman
    /// (one-compartment first-order) equation exactly.
    #[test]
    fn transit_n0_recovers_bateman() {
        let mtt = 2.0;
        let ka = 1.0 / mtt; // KTR for n = 0
        let ke = 0.1;
        let f_dose_over_v = 2.0;
        let bateman = |t: f64| f_dose_over_v * ka / (ka - ke) * ((-ke * t).exp() - (-ka * t).exp());
        for &t in &[0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0] {
            assert_relative_eq!(
                conc(0.0, mtt, t, ke, f_dose_over_v),
                bateman(t),
                max_relative = 1e-12,
                epsilon = 1e-14
            );
        }
    }

    /// The closed form must equal the defining convolution
    /// `(F·Dose/V) ∫₀ᵗ f(u) e^{-ke(t-u)} du` with `f` the `Gamma(n+1, KTR)`
    /// transit density — checked by fine quadrature for *non-integer* `n` (so this
    /// is independent of the `n=0` Bateman identity and of the ODE path).
    #[test]
    fn convolve_1cpt_matches_numerical_convolution() {
        let f_dose_over_v = 2.0;
        // (n, mtt, ke) — the last case is near the seam (ke = 0.9·KTR, KTR = 3.5),
        // where the MGF factor (KTR/(KTR−ke))^{n+1} ≈ 10^{3.5} is large; because the
        // closed form is a *product* M(ke)·G(t;ke) (not a difference), it must still
        // match the convolution there.
        for &(n, mtt, ke) in &[
            (2.5, 1.0, 0.10),
            (1.3, 0.7, 0.20),
            (4.0, 2.0, 0.05),
            (0.4, 3.0, 0.15),
            (2.5, 1.0, 0.9 * 3.5),
        ] {
            let ktr = (n + 1.0) / mtt;
            // Gamma(n+1, KTR) density f(u) = KTR^{n+1} u^n e^{-KTR u} / Γ(n+1).
            let ln_norm = (n + 1.0) * ktr.ln() - ln_gamma(n + 1.0);
            let dens = |u: f64| (ln_norm + n * u.ln() - ktr * u).exp();
            for &t in &[0.5, 1.0, 2.0, 4.0, 8.0] {
                // Composite trapezoid for ∫₀ᵗ f(u) e^{-ke(t-u)} du.
                let steps = 200_000usize;
                let h = t / steps as f64;
                let mut acc = 0.0;
                for i in 0..=steps {
                    let u = i as f64 * h;
                    // f(0)=0 for n>0; the u^n factor handles the u=0 endpoint.
                    let integrand = if u == 0.0 { 0.0 } else { dens(u) * (-ke * (t - u)).exp() };
                    let w = if i == 0 || i == steps { 0.5 } else { 1.0 };
                    acc += w * integrand;
                }
                let numeric = f_dose_over_v * acc * h;
                assert_relative_eq!(
                    conc(n, mtt, t, ke, f_dose_over_v),
                    numeric,
                    max_relative = 1e-4,
                    epsilon = 1e-9
                );
            }
        }
    }

    /// MGF / tilted-CDF sanity: `M(0) = 1`, `G(0; k) = 0`, `G` rises to 1, and the
    /// concentration starts at 0 and is positive thereafter.
    #[test]
    fn mgf_and_tilted_cdf_sanity() {
        let abs = TransitAbsorption { n: 3.0, mtt: 1.5 };
        assert_relative_eq!(abs.mgf(0.0), 1.0, max_relative = 1e-12);
        assert_relative_eq!(abs.tilted_cdf(0.0, 0.2), 0.0, epsilon = 1e-12);
        assert_relative_eq!(abs.tilted_cdf(1e6, 0.2), 1.0, max_relative = 1e-9);
        assert_relative_eq!(conc(3.0, 1.5, 0.0, 0.1, 2.0), 0.0, epsilon = 1e-12);
        assert!(conc(3.0, 1.5, 2.0, 0.1, 2.0) > 0.0);
    }

    /// The reason for the closed form: exact `Dual2` sensitivities. We validate a
    /// two-rung ladder so each order is checked against the one below:
    ///   * 1st order `∂C/∂{n,mtt,ke}` vs a central difference of the `f64` value;
    ///   * 2nd order (all three diagonals plus the `∂²C/∂n∂mtt`, `∂²C/∂n∂ke`,
    ///     `∂²C/∂mtt∂ke` cross terms) vs a central difference of the **exact dual
    ///     1st-derivative** — this avoids the `1/h²` roundoff blow-up of a
    ///     value-based second difference (differencing values that nearly cancel),
    ///     the trap that a naive 2nd-order FD reference falls into.
    ///
    /// `t` and `F·Dose/V` are held constant here; their sensitivities are checked
    /// in [`convolve_1cpt_t_and_dose_sensitivities`].
    #[test]
    fn convolve_1cpt_dual_gradients_match_fd() {
        let fdv = 2.0;
        // (n, mtt, ke, t), all with ke < KTR = (n+1)/mtt.
        for &(nv, mv, kv, tv) in &[
            (2.5, 1.0, 0.10, 1.5),
            (1.3, 0.7, 0.20, 3.0),
            (4.0, 2.0, 0.05, 6.0),
            (0.4, 3.0, 0.15, 2.0),
        ] {
            let d = dual_conc(nv, mv, tv, kv, fdv);

            // 1st order vs central difference of the value.
            let h = 1e-6;
            let dn = (conc(nv + h, mv, tv, kv, fdv) - conc(nv - h, mv, tv, kv, fdv)) / (2.0 * h);
            let dm = (conc(nv, mv + h, tv, kv, fdv) - conc(nv, mv - h, tv, kv, fdv)) / (2.0 * h);
            let dk = (conc(nv, mv, tv, kv + h, fdv) - conc(nv, mv, tv, kv - h, fdv)) / (2.0 * h);
            assert_relative_eq!(d.grad[0], dn, max_relative = 1e-4, epsilon = 1e-8);
            assert_relative_eq!(d.grad[1], dm, max_relative = 1e-4, epsilon = 1e-8);
            assert_relative_eq!(d.grad[2], dk, max_relative = 1e-4, epsilon = 1e-8);

            // 2nd order vs central difference of the exact dual 1st-derivative.
            let h2 = 1e-4;
            let d2n = (dual_conc(nv + h2, mv, tv, kv, fdv).grad[0]
                - dual_conc(nv - h2, mv, tv, kv, fdv).grad[0])
                / (2.0 * h2);
            let d2m = (dual_conc(nv, mv + h2, tv, kv, fdv).grad[1]
                - dual_conc(nv, mv - h2, tv, kv, fdv).grad[1])
                / (2.0 * h2);
            let d2k = (dual_conc(nv, mv, tv, kv + h2, fdv).grad[2]
                - dual_conc(nv, mv, tv, kv - h2, fdv).grad[2])
                / (2.0 * h2);
            // cross term ∂²C/∂n∂ke: difference ∂C/∂n in the ke direction.
            let dnk = (dual_conc(nv, mv, tv, kv + h2, fdv).grad[0]
                - dual_conc(nv, mv, tv, kv - h2, fdv).grad[0])
                / (2.0 * h2);
            // cross term ∂²C/∂n∂mtt: difference ∂C/∂n in the mtt direction.
            let dnm = (dual_conc(nv, mv + h2, tv, kv, fdv).grad[0]
                - dual_conc(nv, mv - h2, tv, kv, fdv).grad[0])
                / (2.0 * h2);
            // cross term ∂²C/∂mtt∂ke: difference ∂C/∂mtt in the ke direction.
            let dmk = (dual_conc(nv, mv, tv, kv + h2, fdv).grad[1]
                - dual_conc(nv, mv, tv, kv - h2, fdv).grad[1])
                / (2.0 * h2);
            assert_relative_eq!(d.hess[0][0], d2n, max_relative = 1e-4, epsilon = 1e-7);
            assert_relative_eq!(d.hess[1][1], d2m, max_relative = 1e-4, epsilon = 1e-7);
            assert_relative_eq!(d.hess[2][2], d2k, max_relative = 1e-4, epsilon = 1e-7);
            assert_relative_eq!(d.hess[0][2], dnk, max_relative = 1e-4, epsilon = 1e-7);
            assert_relative_eq!(d.hess[0][1], dnm, max_relative = 1e-4, epsilon = 1e-7);
            assert_relative_eq!(d.hess[1][2], dmk, max_relative = 1e-4, epsilon = 1e-7);
        }
    }

    /// `n = 0` is the Bateman boundary: `a = n+1 = 1`, exactly where `special.rs`
    /// clamps `∂P/∂x` at `x → 0`. The `n=0` *value* is anchored against Bateman above;
    /// here we confirm the clamp doesn't corrupt the *live* (`t > 0`) gradient path —
    /// `∂C/∂mtt` and `∂C/∂ke` at `n = 0` match a central difference. (`∂C/∂n` is
    /// one-sided at the `n ≥ 0` boundary, not a meaningful two-sided derivative there,
    /// so it is intentionally not asserted.)
    #[test]
    fn transit_n0_gradients_match_fd() {
        let fdv = 2.0;
        let h = 1e-6;
        for &(mv, kv, tv) in &[(2.0, 0.10, 1.5), (0.7, 0.20, 3.0), (1.5, 0.05, 6.0)] {
            let d = dual_conc(0.0, mv, tv, kv, fdv);
            let dm = (conc(0.0, mv + h, tv, kv, fdv) - conc(0.0, mv - h, tv, kv, fdv)) / (2.0 * h);
            let dk = (conc(0.0, mv, tv, kv + h, fdv) - conc(0.0, mv, tv, kv - h, fdv)) / (2.0 * h);
            assert_relative_eq!(d.grad[1], dm, max_relative = 1e-4, epsilon = 1e-8);
            assert_relative_eq!(d.grad[2], dk, max_relative = 1e-4, epsilon = 1e-8);
        }
    }

    /// Sensitivities in the two arguments the gradient ladder holds constant:
    ///   * `∂C/∂t` (and `∂²C/∂t²`) — the only direct exercise of the incomplete
    ///     gamma's `∂P/∂x` through the closed form — vs the same two-rung FD ladder;
    ///   * `F·Dose/V`, in which `C` must be *exactly* linear (`∂C/∂fdv = C/fdv`,
    ///     `∂²C/∂fdv² = 0`).
    #[test]
    fn convolve_1cpt_t_and_dose_sensitivities() {
        let h = 1e-6;
        let h2 = 1e-4;
        for &(n, mtt, ke, t) in
            &[(2.5, 1.0, 0.10, 1.5), (1.3, 0.7, 0.20, 3.0), (0.4, 3.0, 0.15, 2.0)]
        {
            let abs =
                TransitAbsorption { n: Dual2::<1>::from_f64(n), mtt: Dual2::<1>::from_f64(mtt) };
            let ke_c = Dual2::<1>::from_f64(ke);
            let fdv_c = Dual2::<1>::from_f64(2.0);
            let d = convolve_1cpt(&abs, Dual2::<1>::var(t, 0), ke_c, fdv_c);
            // 1st order ∂C/∂t vs central difference of the value.
            let dt = (conc(n, mtt, t + h, ke, 2.0) - conc(n, mtt, t - h, ke, 2.0)) / (2.0 * h);
            assert_relative_eq!(d.grad[0], dt, max_relative = 1e-4, epsilon = 1e-8);
            // 2nd order ∂²C/∂t² vs central difference of the exact dual 1st-derivative.
            let gp = convolve_1cpt(&abs, Dual2::<1>::var(t + h2, 0), ke_c, fdv_c).grad[0];
            let gm = convolve_1cpt(&abs, Dual2::<1>::var(t - h2, 0), ke_c, fdv_c).grad[0];
            assert_relative_eq!(
                d.hess[0][0],
                (gp - gm) / (2.0 * h2),
                max_relative = 1e-4,
                epsilon = 1e-7
            );
        }
        // C is exactly linear in F·Dose/V: ∂C/∂fdv = C/fdv, ∂²C/∂fdv² = 0.
        let fdv = 2.0;
        let abs =
            TransitAbsorption { n: Dual2::<1>::from_f64(2.5), mtt: Dual2::<1>::from_f64(1.0) };
        let d = convolve_1cpt(
            &abs,
            Dual2::<1>::from_f64(1.5),
            Dual2::<1>::from_f64(0.1),
            Dual2::<1>::var(fdv, 0),
        );
        assert_relative_eq!(d.grad[0], conc(2.5, 1.0, 1.5, 0.1, fdv) / fdv, max_relative = 1e-12);
        assert_relative_eq!(d.hess[0][0], 0.0, epsilon = 1e-12);
    }

    // ── convolve_2cpt (2-cpt disposition) ────────────────────────────────────

    use crate::sens::two_cpt::{macro_rates_g, two_cpt_oral_amt_g};

    /// `f64` central concentration for a 2-cpt transit model, `F·Dose/V1` folded
    /// in from `amt`/`f_bio` so seeding `v1` captures the full `∂C/∂v1`.
    fn tc(cl: f64, v1: f64, q: f64, v2: f64, n: f64, mtt: f64, t: f64, amt: f64) -> f64 {
        let (a, b, k21) = macro_rates_g(cl, v1, q, v2);
        let abs = TransitAbsorption { n, mtt };
        convolve_2cpt(&abs, t, a, b, k21, amt / v1)
    }

    /// Same with all six PK params seeded as `Dual2<6>` vars (cl,v1,q,v2,n,mtt =
    /// dims 0..6), so `.grad`/`.hess` carry the exact derivatives.
    fn tc_dual(cl: f64, v1: f64, q: f64, v2: f64, n: f64, mtt: f64, t: f64, amt: f64) -> Dual2<6> {
        let cld = Dual2::<6>::var(cl, 0);
        let v1d = Dual2::<6>::var(v1, 1);
        let qd = Dual2::<6>::var(q, 2);
        let v2d = Dual2::<6>::var(v2, 3);
        let nd = Dual2::<6>::var(n, 4);
        let mttd = Dual2::<6>::var(mtt, 5);
        let (a, b, k21) = macro_rates_g(cld, v1d, qd, v2d);
        let abs = TransitAbsorption { n: nd, mtt: mttd };
        convolve_2cpt(&abs, Dual2::<6>::from_f64(t), a, b, k21, Dual2::<6>::from_f64(amt) / v1d)
    }

    /// With `n = 0` the transit chain is first-order absorption with
    /// `ka = KTR = 1/mtt`, so the 2-cpt convolution must reproduce the independent,
    /// already-validated `two_cpt_oral_amt_g` (the 2-cpt oral Bateman) **exactly** —
    /// the strongest check of the `cα`/`cβ` bi-exponential decomposition. Params are
    /// chosen absorption-rate-limited (`ka = 1/mtt > α`, i.e. `α < KTR`) so the
    /// tilting closed form converges — small `mtt` makes absorption faster than the
    /// fast disposition macro-rate.
    #[test]
    fn convolve_2cpt_n0_recovers_two_cpt_oral() {
        let amt = 100.0;
        // (cl, v1, q, v2, mtt) with ka = 1/mtt ABOVE the fast macro-rate α (n=0 ⇒
        // KTR = 1/mtt; the tilting form needs α < KTR).
        for &(cl, v1, q, v2, mtt) in &[
            (5.0, 20.0, 10.0, 40.0, 0.3), // α≈0.93 < ka≈3.33
            (3.0, 30.0, 6.0, 60.0, 0.5),  // α≈0.37 < ka=2.0
            (8.0, 50.0, 20.0, 30.0, 0.4), // α≈1.13 < ka=2.5
        ] {
            let ka = 1.0 / mtt;
            for &t in &[0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0] {
                let got = tc(cl, v1, q, v2, 0.0, mtt, t, amt);
                let want = two_cpt_oral_amt_g::<f64>(amt, t, cl, v1, q, v2, ka, 1.0);
                assert_relative_eq!(got, want, max_relative = 1e-10, epsilon = 1e-12);
            }
        }
    }

    /// The 2-cpt closed form must equal the defining convolution
    /// `(F·Dose/V1) ∫₀ᵗ f(u)(cα e^{-α(t-u)} + cβ e^{-β(t-u)}) du` with `f` the
    /// `Gamma(n+1, KTR)` transit density — fine quadrature, *non-integer* `n` (so this
    /// is independent of the `n=0 ↔ two_cpt_oral` identity).
    #[test]
    fn convolve_2cpt_matches_numerical_convolution() {
        let amt = 100.0;
        for &(cl, v1, q, v2, n, mtt) in &[
            (5.0, 20.0, 10.0, 40.0, 2.5, 1.0),
            (3.0, 30.0, 6.0, 60.0, 1.3, 0.7),
            (8.0, 50.0, 20.0, 30.0, 4.0, 2.0),
        ] {
            let (alpha, beta, k21) = macro_rates_g::<f64>(cl, v1, q, v2);
            let diff = alpha - beta;
            let c_alpha = (alpha - k21) / diff;
            let c_beta = (k21 - beta) / diff;
            let ktr = (n + 1.0) / mtt;
            let ln_norm = (n + 1.0) * ktr.ln() - ln_gamma(n + 1.0);
            let dens = |u: f64| (ln_norm + n * u.ln() - ktr * u).exp();
            for &t in &[0.5, 1.0, 2.0, 4.0, 8.0] {
                let steps = 200_000usize;
                let h = t / steps as f64;
                let mut acc = 0.0;
                for i in 0..=steps {
                    let u = i as f64 * h;
                    let kernel =
                        c_alpha * (-alpha * (t - u)).exp() + c_beta * (-beta * (t - u)).exp();
                    let integrand = if u == 0.0 { 0.0 } else { dens(u) * kernel };
                    let w = if i == 0 || i == steps { 0.5 } else { 1.0 };
                    acc += w * integrand;
                }
                let numeric = (amt / v1) * acc * h;
                assert_relative_eq!(
                    tc(cl, v1, q, v2, n, mtt, t, amt),
                    numeric,
                    max_relative = 1e-4,
                    epsilon = 1e-9
                );
            }
        }
    }

    /// Exact `Dual2` `∂C/∂{cl,v1,q,v2,n,mtt}` (the FOCE/FOCEI gradients) vs a central
    /// difference of the `f64` value, plus the six diagonal 2nd derivatives vs a
    /// central difference of the exact dual 1st-derivative (the two-rung ladder that
    /// avoids the `1/h²` value-difference blow-up).
    #[test]
    fn convolve_2cpt_dual_gradients_match_fd() {
        let amt = 100.0;
        let p = [5.0, 20.0, 10.0, 40.0, 2.5, 1.0]; // cl,v1,q,v2,n,mtt
        for &t in &[1.0, 3.0, 6.0] {
            let d = tc_dual(p[0], p[1], p[2], p[3], p[4], p[5], t, amt);
            let h = 1e-6;
            for dim in 0..6 {
                let mut pp = p;
                let mut pm = p;
                pp[dim] += h;
                pm[dim] -= h;
                let fd = (tc(pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], t, amt)
                    - tc(pm[0], pm[1], pm[2], pm[3], pm[4], pm[5], t, amt))
                    / (2.0 * h);
                assert_relative_eq!(d.grad[dim], fd, max_relative = 1e-4, epsilon = 1e-7);
                // 2nd-order diagonal vs central difference of the exact dual grad.
                let h2 = 1e-4;
                let mut qp = p;
                let mut qm = p;
                qp[dim] += h2;
                qm[dim] -= h2;
                let gp = tc_dual(qp[0], qp[1], qp[2], qp[3], qp[4], qp[5], t, amt).grad[dim];
                let gm = tc_dual(qm[0], qm[1], qm[2], qm[3], qm[4], qm[5], t, amt).grad[dim];
                assert_relative_eq!(
                    d.hess[dim][dim],
                    (gp - gm) / (2.0 * h2),
                    max_relative = 2e-4,
                    epsilon = 1e-6
                );
            }
        }
    }

    /// The peripheral concentration `C2 = A2/V2` must equal its defining convolution
    /// `(F·Dose/V2)(k12/(α−β)) ∫₀ᵗ f(u)(e^{-β(t-u)} − e^{-α(t-u)}) du` (the peripheral
    /// IV-bolus impulse response convolved with the transit density), `k12 = Q/V1`.
    #[test]
    fn convolve_2cpt_peripheral_matches_numerical() {
        let amt = 100.0;
        for &(cl, v1, q, v2, n, mtt) in
            &[(5.0, 20.0, 10.0, 40.0, 2.5, 1.0), (3.0, 30.0, 6.0, 60.0, 1.3, 0.7)]
        {
            let (alpha, beta, _k21) = macro_rates_g::<f64>(cl, v1, q, v2);
            let k12 = q / v1;
            let abs = TransitAbsorption { n, mtt };
            let ktr = (n + 1.0) / mtt;
            let ln_norm = (n + 1.0) * ktr.ln() - ln_gamma(n + 1.0);
            let dens = |u: f64| (ln_norm + n * u.ln() - ktr * u).exp();
            for &t in &[0.5, 1.0, 2.0, 4.0, 8.0] {
                let steps = 200_000usize;
                let h = t / steps as f64;
                let mut acc = 0.0;
                for i in 0..=steps {
                    let u = i as f64 * h;
                    let kernel = (-beta * (t - u)).exp() - (-alpha * (t - u)).exp();
                    let integrand = if u == 0.0 { 0.0 } else { dens(u) * kernel };
                    let w = if i == 0 || i == steps { 0.5 } else { 1.0 };
                    acc += w * integrand;
                }
                let numeric = (amt / v2) * (k12 / (alpha - beta)) * acc * h;
                let got = convolve_2cpt_peripheral(&abs, t, alpha, beta, k12, amt / v2);
                assert_relative_eq!(got, numeric, max_relative = 1e-4, epsilon = 1e-9);
            }
        }
    }

    // ── IgAbsorption (inverse-Gaussian, #790) ────────────────────────────────

    /// Standard inverse-Gaussian density `f(u; μ=mat, λ=lambda)` — the independent
    /// reference the closed form's convolutions are checked against.
    fn ig_density(mat: f64, lambda: f64, u: f64) -> f64 {
        if u <= 0.0 {
            return 0.0;
        }
        (lambda / (std::f64::consts::TAU * u * u * u)).sqrt()
            * (-lambda * (u - mat) * (u - mat) / (2.0 * mat * mat * u)).exp()
    }

    /// The MGF abscissa of convergence `k < λ/(2μ²) = 1/(2·MAT·CV²)`.
    fn ig_abscissa(mat: f64, lambda: f64) -> f64 {
        lambda / (2.0 * mat * mat)
    }

    /// `f64` 1-cpt IG concentration for the value-level tests.
    fn ig_conc(mat: f64, lambda: f64, t: f64, ke: f64, fdv: f64) -> f64 {
        convolve_1cpt(&IgAbsorption { mat, lambda }, t, ke, fdv)
    }

    /// Same, with `mat`, `lambda`, `ke` seeded as `Dual2` vars (dims 0, 1, 2).
    fn ig_dual_conc(mat: f64, lambda: f64, t: f64, ke: f64, fdv: f64) -> Dual2<3> {
        let abs = IgAbsorption { mat: Dual2::<3>::var(mat, 0), lambda: Dual2::<3>::var(lambda, 1) };
        convolve_1cpt(
            &abs,
            Dual2::<3>::from_f64(t),
            Dual2::<3>::var(ke, 2),
            Dual2::<3>::from_f64(fdv),
        )
    }

    /// MGF / tilted-CDF sanity: `M(0) = 1`, `G(0; k) = 0`, `G` rises to 1, the
    /// concentration starts at 0 and is positive after, and `G` is a monotone CDF.
    #[test]
    fn ig_mgf_and_tilted_cdf_sanity() {
        let abs = IgAbsorption { mat: 2.0, lambda: 6.0 };
        assert_relative_eq!(abs.mgf(0.0), 1.0, max_relative = 1e-12);
        assert_relative_eq!(abs.tilted_cdf(0.0, 0.1), 0.0, epsilon = 1e-12);
        assert_relative_eq!(abs.tilted_cdf(1e6, 0.1), 1.0, max_relative = 1e-9);
        assert_relative_eq!(ig_conc(2.0, 6.0, 0.0, 0.1, 2.0), 0.0, epsilon = 1e-12);
        assert!(ig_conc(2.0, 6.0, 2.0, 0.1, 2.0) > 0.0);
        // Monotone CDF in t.
        let mut prev = -1.0;
        for k in 0..=40 {
            let t = k as f64 * 0.5;
            let g = abs.tilted_cdf(t, 0.1);
            assert!((-1e-12..=1.0 + 1e-9).contains(&g), "G out of [0,1]: {g}");
            assert!(g >= prev - 1e-12, "non-monotone at t={t}");
            prev = g;
        }
    }

    /// At `k = 0` the tilted CDF is the **untilted** IG CDF `F_IG(t; μ, λ)`; check it
    /// against the defining `∫₀ᵗ f_IG(u) du` by fine quadrature — validates the
    /// `Φ`-based CDF formula independently of the tilting and the convolution.
    #[test]
    fn ig_untilted_cdf_matches_integrated_density() {
        for &(mat, lambda) in &[(2.0, 6.0), (1.0, 4.0), (4.0, 20.0), (3.0, 3.0)] {
            let abs = IgAbsorption { mat, lambda };
            for &t in &[0.5, 1.0, 2.0, 4.0, 8.0] {
                let steps = 400_000usize;
                let h = t / steps as f64;
                let mut acc = 0.0;
                for i in 0..=steps {
                    let u = i as f64 * h;
                    let w = if i == 0 || i == steps { 0.5 } else { 1.0 };
                    acc += w * ig_density(mat, lambda, u);
                }
                let numeric = acc * h;
                assert_relative_eq!(
                    abs.tilted_cdf(t, 0.0),
                    numeric,
                    max_relative = 2e-4,
                    epsilon = 1e-7
                );
            }
        }
    }

    /// The 1-cpt closed form must equal the defining convolution
    /// `(F·Dose/V) ∫₀ᵗ f_IG(u) e^{−ke(t−u)} du` — fine quadrature, including the
    /// near-seam `ke = 0.9·abscissa` where the MGF factor is large (yet the closed
    /// form, a *product* `M(ke)·G`, must still match).
    #[test]
    fn convolve_1cpt_ig_matches_numerical_convolution() {
        let fdv = 2.0;
        for &(mat, lambda) in &[(2.0, 6.0), (1.0, 4.0), (4.0, 20.0), (1.5, 3.0)] {
            let abscissa = ig_abscissa(mat, lambda);
            for &ke_frac in &[0.05_f64, 0.2, 0.5, 0.9] {
                let ke = ke_frac * abscissa;
                for &t in &[0.5, 1.0, 2.0, 4.0, 8.0] {
                    let steps = 400_000usize;
                    let h = t / steps as f64;
                    let mut acc = 0.0;
                    for i in 0..=steps {
                        let u = i as f64 * h;
                        let w = if i == 0 || i == steps { 0.5 } else { 1.0 };
                        acc += w * ig_density(mat, lambda, u) * (-ke * (t - u)).exp();
                    }
                    let numeric = fdv * acc * h;
                    assert_relative_eq!(
                        ig_conc(mat, lambda, t, ke, fdv),
                        numeric,
                        max_relative = 2e-4,
                        epsilon = 1e-8
                    );
                }
            }
        }
    }

    /// Exact `Dual2` `∂C/∂{mat,lambda,ke}` (the FOCE/FOCEI gradients) vs a central
    /// difference of the `f64` value, plus the three diagonal 2nd derivatives vs a
    /// central difference of the exact dual 1st-derivative (the two-rung ladder that
    /// dodges the `1/h²` value-difference blow-up), and the cross terms.
    #[test]
    fn convolve_1cpt_ig_dual_gradients_match_fd() {
        let fdv = 2.0;
        // (mat, lambda, ke, t) with ke < abscissa = lambda/(2·mat²).
        for &(mv, lv, kv, tv) in &[
            (2.0, 6.0, 0.10, 1.5),
            (1.0, 4.0, 0.30, 3.0),
            (4.0, 20.0, 0.05, 6.0),
            (1.5, 3.0, 0.20, 2.0),
        ] {
            let d = ig_dual_conc(mv, lv, tv, kv, fdv);
            let h = 1e-6;
            let dm =
                (ig_conc(mv + h, lv, tv, kv, fdv) - ig_conc(mv - h, lv, tv, kv, fdv)) / (2.0 * h);
            let dl =
                (ig_conc(mv, lv + h, tv, kv, fdv) - ig_conc(mv, lv - h, tv, kv, fdv)) / (2.0 * h);
            let dk =
                (ig_conc(mv, lv, tv, kv + h, fdv) - ig_conc(mv, lv, tv, kv - h, fdv)) / (2.0 * h);
            assert_relative_eq!(d.grad[0], dm, max_relative = 1e-4, epsilon = 1e-8);
            assert_relative_eq!(d.grad[1], dl, max_relative = 1e-4, epsilon = 1e-8);
            assert_relative_eq!(d.grad[2], dk, max_relative = 1e-4, epsilon = 1e-8);

            let h2 = 1e-4;
            let d2m = (ig_dual_conc(mv + h2, lv, tv, kv, fdv).grad[0]
                - ig_dual_conc(mv - h2, lv, tv, kv, fdv).grad[0])
                / (2.0 * h2);
            let d2l = (ig_dual_conc(mv, lv + h2, tv, kv, fdv).grad[1]
                - ig_dual_conc(mv, lv - h2, tv, kv, fdv).grad[1])
                / (2.0 * h2);
            let d2k = (ig_dual_conc(mv, lv, tv, kv + h2, fdv).grad[2]
                - ig_dual_conc(mv, lv, tv, kv - h2, fdv).grad[2])
                / (2.0 * h2);
            // cross terms.
            let dml = (ig_dual_conc(mv, lv + h2, tv, kv, fdv).grad[0]
                - ig_dual_conc(mv, lv - h2, tv, kv, fdv).grad[0])
                / (2.0 * h2);
            let dmk = (ig_dual_conc(mv, lv, tv, kv + h2, fdv).grad[0]
                - ig_dual_conc(mv, lv, tv, kv - h2, fdv).grad[0])
                / (2.0 * h2);
            assert_relative_eq!(d.hess[0][0], d2m, max_relative = 2e-4, epsilon = 1e-6);
            assert_relative_eq!(d.hess[1][1], d2l, max_relative = 2e-4, epsilon = 1e-6);
            assert_relative_eq!(d.hess[2][2], d2k, max_relative = 2e-4, epsilon = 1e-6);
            assert_relative_eq!(d.hess[0][1], dml, max_relative = 2e-4, epsilon = 1e-6);
            assert_relative_eq!(d.hess[0][2], dmk, max_relative = 2e-4, epsilon = 1e-6);
        }
    }

    /// Sensitivities in the two arguments the gradient ladder holds constant:
    /// `∂C/∂t` (+ `∂²C/∂t²`) via the same two-rung FD ladder, and exact linearity in
    /// `F·Dose/V` (`∂C/∂fdv = C/fdv`, `∂²C/∂fdv² = 0`).
    #[test]
    fn convolve_1cpt_ig_t_and_dose_sensitivities() {
        let h = 1e-6;
        let h2 = 1e-4;
        for &(mat, lambda, ke, t) in
            &[(2.0, 6.0, 0.10, 1.5), (1.0, 4.0, 0.30, 3.0), (4.0, 20.0, 0.05, 6.0)]
        {
            let abs = IgAbsorption {
                mat: Dual2::<1>::from_f64(mat),
                lambda: Dual2::<1>::from_f64(lambda),
            };
            let ke_c = Dual2::<1>::from_f64(ke);
            let fdv_c = Dual2::<1>::from_f64(2.0);
            let d = convolve_1cpt(&abs, Dual2::<1>::var(t, 0), ke_c, fdv_c);
            let dt = (ig_conc(mat, lambda, t + h, ke, 2.0) - ig_conc(mat, lambda, t - h, ke, 2.0))
                / (2.0 * h);
            assert_relative_eq!(d.grad[0], dt, max_relative = 1e-4, epsilon = 1e-8);
            let gp = convolve_1cpt(&abs, Dual2::<1>::var(t + h2, 0), ke_c, fdv_c).grad[0];
            let gm = convolve_1cpt(&abs, Dual2::<1>::var(t - h2, 0), ke_c, fdv_c).grad[0];
            assert_relative_eq!(
                d.hess[0][0],
                (gp - gm) / (2.0 * h2),
                max_relative = 1e-4,
                epsilon = 1e-7
            );
        }
        // Exactly linear in F·Dose/V.
        let fdv = 2.0;
        let abs =
            IgAbsorption { mat: Dual2::<1>::from_f64(2.0), lambda: Dual2::<1>::from_f64(6.0) };
        let d = convolve_1cpt(
            &abs,
            Dual2::<1>::from_f64(1.5),
            Dual2::<1>::from_f64(0.1),
            Dual2::<1>::var(fdv, 0),
        );
        assert_relative_eq!(
            d.grad[0],
            ig_conc(2.0, 6.0, 1.5, 0.1, fdv) / fdv,
            max_relative = 1e-12
        );
        assert_relative_eq!(d.hess[0][0], 0.0, epsilon = 1e-12);
    }

    /// `f64` 2-cpt central IG concentration, `F·Dose/V1` folded from `amt`/`f_bio`.
    fn ig_tc(cl: f64, v1: f64, q: f64, v2: f64, mat: f64, lambda: f64, t: f64, amt: f64) -> f64 {
        let (a, b, k21) = macro_rates_g(cl, v1, q, v2);
        convolve_2cpt(&IgAbsorption { mat, lambda }, t, a, b, k21, amt / v1)
    }

    /// Same with all six PK params seeded as `Dual2<6>` (cl,v1,q,v2,mat,lambda).
    #[allow(clippy::too_many_arguments)]
    fn ig_tc_dual(
        cl: f64, v1: f64, q: f64, v2: f64, mat: f64, lambda: f64, t: f64, amt: f64,
    ) -> Dual2<6> {
        let (a, b, k21) = macro_rates_g(
            Dual2::<6>::var(cl, 0),
            Dual2::<6>::var(v1, 1),
            Dual2::<6>::var(q, 2),
            Dual2::<6>::var(v2, 3),
        );
        let abs = IgAbsorption { mat: Dual2::<6>::var(mat, 4), lambda: Dual2::<6>::var(lambda, 5) };
        convolve_2cpt(
            &abs,
            Dual2::<6>::from_f64(t),
            a,
            b,
            k21,
            Dual2::<6>::from_f64(amt) / Dual2::<6>::var(v1, 1),
        )
    }

    /// The 2-cpt closed form must equal the defining convolution
    /// `(F·Dose/V1) ∫₀ᵗ f_IG(u)(cα e^{−α(t−u)} + cβ e^{−β(t−u)}) du` — fine
    /// quadrature. Params are chosen absorption-rate-limited (`α < abscissa`).
    #[test]
    fn convolve_2cpt_ig_matches_numerical_convolution() {
        let amt = 100.0;
        for &(cl, v1, q, v2, mat, lambda) in &[
            (5.0, 20.0, 10.0, 40.0, 1.0, 3.333),
            (3.0, 30.0, 6.0, 60.0, 1.5, 6.0),
            (8.0, 50.0, 20.0, 30.0, 1.0, 5.0),
        ] {
            let (alpha, beta, k21) = macro_rates_g::<f64>(cl, v1, q, v2);
            assert!(alpha < ig_abscissa(mat, lambda), "α must be inside the abscissa");
            let diff = alpha - beta;
            let c_alpha = (alpha - k21) / diff;
            let c_beta = (k21 - beta) / diff;
            for &t in &[0.5, 1.0, 2.0, 4.0, 8.0] {
                let steps = 400_000usize;
                let h = t / steps as f64;
                let mut acc = 0.0;
                for i in 0..=steps {
                    let u = i as f64 * h;
                    let kernel =
                        c_alpha * (-alpha * (t - u)).exp() + c_beta * (-beta * (t - u)).exp();
                    let w = if i == 0 || i == steps { 0.5 } else { 1.0 };
                    acc += w * ig_density(mat, lambda, u) * kernel;
                }
                let numeric = (amt / v1) * acc * h;
                assert_relative_eq!(
                    ig_tc(cl, v1, q, v2, mat, lambda, t, amt),
                    numeric,
                    max_relative = 2e-4,
                    epsilon = 1e-8
                );
            }
        }
    }

    /// Exact `Dual2` `∂C/∂{cl,v1,q,v2,mat,lambda}` vs central FD of the value, plus
    /// the six diagonal 2nd derivatives vs central FD of the exact dual grad.
    #[test]
    fn convolve_2cpt_ig_dual_gradients_match_fd() {
        let amt = 100.0;
        let p = [5.0, 20.0, 10.0, 40.0, 1.0, 3.333]; // cl,v1,q,v2,mat,lambda
        for &t in &[1.0, 3.0, 6.0] {
            let d = ig_tc_dual(p[0], p[1], p[2], p[3], p[4], p[5], t, amt);
            let h = 1e-6;
            for dim in 0..6 {
                let mut pp = p;
                let mut pm = p;
                pp[dim] += h;
                pm[dim] -= h;
                let fd = (ig_tc(pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], t, amt)
                    - ig_tc(pm[0], pm[1], pm[2], pm[3], pm[4], pm[5], t, amt))
                    / (2.0 * h);
                assert_relative_eq!(d.grad[dim], fd, max_relative = 1e-4, epsilon = 1e-7);
                let h2 = 1e-4;
                let mut qp = p;
                let mut qm = p;
                qp[dim] += h2;
                qm[dim] -= h2;
                let gp = ig_tc_dual(qp[0], qp[1], qp[2], qp[3], qp[4], qp[5], t, amt).grad[dim];
                let gm = ig_tc_dual(qm[0], qm[1], qm[2], qm[3], qm[4], qm[5], t, amt).grad[dim];
                assert_relative_eq!(
                    d.hess[dim][dim],
                    (gp - gm) / (2.0 * h2),
                    max_relative = 3e-4,
                    epsilon = 1e-6
                );
            }
        }
    }

    /// The peripheral concentration `C2 = A2/V2` must equal its defining convolution
    /// `(F·Dose/V2)(k12/(α−β)) ∫₀ᵗ f_IG(u)(e^{−β(t−u)} − e^{−α(t−u)}) du`.
    #[test]
    fn convolve_2cpt_ig_peripheral_matches_numerical() {
        let amt = 100.0;
        for &(cl, v1, q, v2, mat, lambda) in
            &[(5.0, 20.0, 10.0, 40.0, 1.0, 3.333), (3.0, 30.0, 6.0, 60.0, 1.5, 6.0)]
        {
            let (alpha, beta, _k21) = macro_rates_g::<f64>(cl, v1, q, v2);
            let k12 = q / v1;
            let abs = IgAbsorption { mat, lambda };
            for &t in &[0.5, 1.0, 2.0, 4.0, 8.0] {
                let steps = 400_000usize;
                let h = t / steps as f64;
                let mut acc = 0.0;
                for i in 0..=steps {
                    let u = i as f64 * h;
                    let kernel = (-beta * (t - u)).exp() - (-alpha * (t - u)).exp();
                    let w = if i == 0 || i == steps { 0.5 } else { 1.0 };
                    acc += w * ig_density(mat, lambda, u) * kernel;
                }
                let numeric = (amt / v2) * (k12 / (alpha - beta)) * acc * h;
                let got = convolve_2cpt_peripheral(&abs, t, alpha, beta, k12, amt / v2);
                assert_relative_eq!(got, numeric, max_relative = 2e-4, epsilon = 1e-8);
            }
        }
    }

    // ── Windowed tilting term (#1560) ─────────────────────────────────────────

    /// Composite Simpson of `g` over `[a, b]` with `steps` (even) panels. The windows
    /// below start strictly after the arrival, where both densities are smooth, so this
    /// converges at `h⁴` and 20 000 panels sit far below the 1e-10 bound.
    fn simpson(g: impl Fn(f64) -> f64, a: f64, b: f64, steps: usize) -> f64 {
        let h = (b - a) / steps as f64;
        let mut acc = g(a) + g(b);
        for i in 1..steps {
            let w = if i % 2 == 1 { 4.0 } else { 2.0 };
            acc += w * g(a + i as f64 * h);
        }
        acc * h / 3.0
    }

    /// Transit `Gamma(n+1, KTR)` density, the reference for the windowed checks.
    fn transit_density(n: f64, mtt: f64, u: f64) -> f64 {
        if u <= 0.0 {
            return 0.0;
        }
        let ktr = (n + 1.0) / mtt;
        ((n + 1.0) * ktr.ln() - ln_gamma(n + 1.0) + n * u.ln() - ktr * u).exp()
    }

    /// T1 (#1560): the windowed term equals its defining integral
    /// `∫_{t0}^{t1} f(u) e^{-k(t1−u)} du` on windows that start **after** the arrival, for
    /// both kernels and a non-integer `n`. The lower limit is what the walk adds over
    /// [`convolve_1cpt`]: a window from `t0 > 0` must not be the window from `0` — each
    /// case asserts the two differ by more than 1 %, so dropping the `G(t0; k)` term cannot
    /// pass. A window reaching back before the arrival (`t0 < 0`) is the whole delivery
    /// since the arrival, i.e. `convolve_1cpt` per unit dose.
    #[test]
    fn windowed_tilted_term_matches_quadrature() {
        // (t0, t1, k): a mid-absorption window, a late one, and one near the transit seam
        // (KTR = 3.5).
        let windows = [(1.5, 4.0, 0.12), (6.0, 9.5, 0.3), (0.4, 1.1, 0.9 * 3.5)];
        let transit = TransitAbsorption { n: 2.5, mtt: 1.0 };
        let ig = IgAbsorption { mat: 2.0, lambda: 2.0 / 0.4 };
        for &(t0, t1, k) in &windows {
            let got_tr = windowed_tilted_term(&transit, t0, t1, k);
            let want_tr =
                simpson(|u| transit_density(2.5, 1.0, u) * (-k * (t1 - u)).exp(), t0, t1, 20_000);
            assert!(got_tr.is_finite() && want_tr > 0.0);
            assert_relative_eq!(got_tr, want_tr, max_relative = 1e-10);
            let from_zero = convolve_1cpt(&transit, t1, k, 1.0);
            assert!(
                (from_zero - got_tr).abs() > 0.01 * got_tr,
                "window [{t0}, {t1}] must differ from the window from 0 ({from_zero} vs \
                 {got_tr}) or the lower limit is untested"
            );
            // IG only inside its abscissa k < λ/(2μ²) = 0.625.
            if k < ig_abscissa(ig.mat, ig.lambda) {
                let got_ig = windowed_tilted_term(&ig, t0, t1, k);
                let want_ig = simpson(
                    |u| ig_density(ig.mat, ig.lambda, u) * (-k * (t1 - u)).exp(),
                    t0,
                    t1,
                    20_000,
                );
                assert!(got_ig.is_finite() && want_ig > 0.0);
                assert_relative_eq!(got_ig, want_ig, max_relative = 1e-10);
                assert!((convolve_1cpt(&ig, t1, k, 1.0) - got_ig).abs() > 0.01 * got_ig);
            }
        }
        // A window that begins before the arrival is the full delivery to t1.
        for &(t1, k) in &[(2.0, 0.1), (7.0, 0.3)] {
            assert_relative_eq!(
                windowed_tilted_term(&transit, -3.0, t1, k),
                convolve_1cpt(&transit, t1, k, 1.0),
                max_relative = 1e-15
            );
            assert_relative_eq!(
                windowed_tilted_term(&ig, -3.0, t1, k),
                convolve_1cpt(&ig, t1, k, 1.0),
                max_relative = 1e-15
            );
        }
        // Composition — the walk's step: the window [0, tm] carried to t1 at the same rate,
        // plus the window [tm, t1], is the whole delivery to t1.
        let (tm, t1, k) = (1.7, 5.0, 0.2);
        let composed = windowed_tilted_term(&transit, 0.0, tm, k) * (-k * (t1 - tm)).exp()
            + windowed_tilted_term(&transit, tm, t1, k);
        assert_relative_eq!(composed, convolve_1cpt(&transit, t1, k, 1.0), max_relative = 1e-13);
    }

    /// T2 (#1560): the windowed term's `Dual2` jets against central differences of its
    /// own `f64` value, in all five inputs — the two kernel parameters, the rate `k` and
    /// **both window limits**. The limits carry a jet in the walk whenever the arrival
    /// moves (an estimated lagtime), so a limit whose jet is dropped is a wrong `∂/∂ALAG`
    /// that the value path cannot see.
    #[test]
    fn windowed_tilted_term_dual_matches_fd() {
        type D = Dual2<5>;
        // x = [a, b, k, t0, t1]: transit (n, mtt), IG (mat, λ).
        let eval_tr = |x: [f64; 5]| {
            windowed_tilted_term(&TransitAbsorption { n: x[0], mtt: x[1] }, x[3], x[4], x[2])
        };
        let eval_ig = |x: [f64; 5]| {
            windowed_tilted_term(&IgAbsorption { mat: x[0], lambda: x[1] }, x[3], x[4], x[2])
        };
        let dual_tr = |x: [f64; 5]| {
            windowed_tilted_term(
                &TransitAbsorption { n: D::var(x[0], 0), mtt: D::var(x[1], 1) },
                D::var(x[3], 3),
                D::var(x[4], 4),
                D::var(x[2], 2),
            )
        };
        let dual_ig = |x: [f64; 5]| {
            windowed_tilted_term(
                &IgAbsorption { mat: D::var(x[0], 0), lambda: D::var(x[1], 1) },
                D::var(x[3], 3),
                D::var(x[4], 4),
                D::var(x[2], 2),
            )
        };
        let check = |name: &str,
                     x: [f64; 5],
                     val: &dyn Fn([f64; 5]) -> f64,
                     dual: &dyn Fn([f64; 5]) -> D| {
            let d = dual(x);
            assert_relative_eq!(d.value, val(x), max_relative = 1e-14);
            for dim in 0..5 {
                let h = 1e-6 * x[dim].abs().max(1.0);
                let (mut xp, mut xm) = (x, x);
                xp[dim] += h;
                xm[dim] -= h;
                let fd = (val(xp) - val(xm)) / (2.0 * h);
                assert!(fd.is_finite() && d.grad[dim].is_finite());
                assert!(
                    (d.grad[dim] - fd).abs() <= 1e-6 * fd.abs().max(1e-3),
                    "{name} x={x:?} ∂/∂x{dim}: dual {} vs FD {fd}",
                    d.grad[dim]
                );
                // Second order against a central difference of the exact first derivative.
                let h2 = 1e-4 * x[dim].abs().max(1.0);
                let (mut qp, mut qm) = (x, x);
                qp[dim] += h2;
                qm[dim] -= h2;
                let (gp, gm) = (dual(qp).grad, dual(qm).grad);
                for e in 0..5 {
                    let fd2 = (gp[e] - gm[e]) / (2.0 * h2);
                    assert!(
                        (d.hess[e][dim] - fd2).abs() <= 1e-5 * fd2.abs().max(1e-2),
                        "{name} x={x:?} ∂²/∂x{e}∂x{dim}: dual {} vs FD {fd2}",
                        d.hess[e][dim]
                    );
                }
            }
            // Both limits are live: the window's value moves with each of them.
            assert!(
                d.grad[3].abs() > 1e-3 && d.grad[4].abs() > 1e-3,
                "{name}: a window limit carries no sensitivity at {x:?}"
            );
        };
        for x in [[2.5, 1.0, 0.12, 1.5, 4.0], [1.3, 2.2, 0.3, 0.6, 3.1]] {
            check("transit", x, &eval_tr, &dual_tr);
        }
        for x in [[2.0, 5.0, 0.12, 1.5, 4.0], [1.2, 4.0, 0.3, 0.9, 2.6]] {
            check("ig", x, &eval_ig, &dual_ig);
        }
    }

    // ── IG at low CV (#2769) ─────────────────────────────────────────────────

    /// `(CV, t, C₁, C₂)`: the 1-cpt and 2-cpt central concentration for 100 mg into
    /// `CL 2, V 10` (2-cpt adds `Q 3, V2 20`), `MAT 1`, `F 1`, at 60 digits — by `mpmath`
    /// quadrature of the IG density against the disposition kernel, which agrees with an
    /// `mpmath` evaluation of the closed form to ≤ 1.3e-58 at every row
    /// (the script is in the PR that fixed #2769). The three times bracket `t = MAT`, where
    /// `z₂ ≈ −2/CV` is deepest relative to the size of the second CDF term.
    const IG_LOW_CV_REF: [(f64, f64, f64, f64); 18] = [
        (0.2, 0.97, 4.6602148034953166, 4.4842422420689227),
        (0.2, 1.0, 5.2403568290409183, 5.0236533377926398),
        (0.2, 1.1, 6.9074637947108364, 6.5266336168696154),
        (0.1, 0.97, 3.9417845380775431, 3.867045103684288),
        (0.1, 1.0, 5.1202975750652359, 5.0065998230995991),
        (0.1, 1.1, 8.2091735377646246, 7.903913384453903),
        (0.06, 0.97, 3.1405928601070539, 3.1068540215820986),
        (0.06, 1.0, 5.072085911692386, 5.0024835079602182),
        (0.06, 1.1, 9.2732956020049948, 8.9854934619505002),
        (0.05, 0.97, 2.7784496575877398, 2.7544253798946019),
        (0.05, 1.0, 5.0600428455249029, 5.0017439069237642),
        (0.05, 1.1, 9.5348474848572057, 9.2485788661335398),
        (0.03, 0.97, 1.5806649543465496, 1.5735756717823345),
        (0.03, 1.0, 5.0359843080902185, 5.0006419208705699),
        (0.03, 1.1, 9.7951240055036127, 9.5086526252949053),
        (0.01, 0.97, 0.011780295596705113, 0.011770731460977946),
        (0.01, 1.0, 5.0119778790129245, 5.0000729315698582),
        (0.01, 1.1, 9.8020063374527132, 9.5145987143457512),
    ];

    /// The IG closed form (`one_cpt_ig_g`, `two_cpt_ig_g`) against an `mpmath`
    /// reference outside both ferx engines, from `CV = 0.2` down to `CV = 0.01` (#2769).
    /// Before the fix every row from `CV = 0.05` down was wrong — `~1e48` at `0.05`,
    /// `inf` at `0.03` and `0.01` — because `log_normal_cdf_g` floored `ln Φ(z₂)` at
    /// `ln 1e-300` while the closed form adds it to `2λ/μ* ≈ 2/CV²`.
    #[test]
    fn ig_closed_form_matches_mpmath_down_to_cv_one_percent() {
        use crate::sens::one_cpt::one_cpt_ig_g;
        use crate::sens::two_cpt::two_cpt_ig_g;
        for &(cv, t, c1, c2) in &IG_LOW_CV_REF {
            let cv2 = cv * cv;
            let g1 = one_cpt_ig_g::<f64>(100.0, t, 2.0, 10.0, 1.0, cv2, 1.0);
            let g2 = two_cpt_ig_g::<f64>(100.0, t, 2.0, 10.0, 3.0, 20.0, 1.0, cv2, 1.0);
            for (label, got, want) in [("1-cpt", g1, c1), ("2-cpt", g2, c2)] {
                assert!(got.is_finite(), "{label} CV {cv} t {t}: {got} not finite");
                // Measured worst (macOS arm64): 1-cpt 3.7e-13, 2-cpt 4.8e-14, the 1-cpt at
                // CV 0.01 — the closed form adds `ln Φ(z₂) ≈ −2/CV²` to `2λ/μ* ≈ 2/CV²`
                // and keeps their difference to ~`2e4·ε`. 2e-12 leaves ~5× headroom.
                assert_relative_eq!(got, want, max_relative = 2e-12);
            }
        }
    }

    /// Exact `Dual2` gradient and Hessian of the 1-cpt and 2-cpt IG closed forms at low
    /// CV against central differences (#2769). `z₂ ≈ −2/CV` passes `−26.5` at
    /// `CV ≈ 0.075`, and from there the old `ln Q(½, z²/2)` jet's Hessian was `0/0 = NaN`
    /// — at `CV = 0.06`, where the *value* was still right, the IG Hessian came back
    /// `NaN`. The FD steps are relative to each parameter, since `λ = MAT/CV²` reaches
    /// `1e4`.
    #[test]
    fn ig_dual_matches_fd_at_low_cv() {
        let mut worst = (0.0_f64, 0.0_f64);
        for &cv in &[0.06_f64, 0.03, 0.01] {
            let lambda = 1.0 / (cv * cv);
            for &t in &[0.97_f64, 1.0, 1.1] {
                let label = format!("CV {cv} t {t}");
                // 1-cpt over (mat, lambda, ke).
                let x1 = [1.0, lambda, 0.2];
                let d1 = ig_dual_conc(x1[0], x1[1], t, x1[2], 10.0);
                let w1 = check_ig_jet(
                    &format!("1-cpt {label}"),
                    &x1,
                    &|x| ig_conc(x[0], x[1], t, x[2], 10.0),
                    d1.grad,
                    d1.hess,
                    &|x| ig_dual_conc(x[0], x[1], t, x[2], 10.0).grad,
                );
                // 2-cpt over (cl, v1, q, v2, mat, lambda).
                let x2 = [2.0, 10.0, 3.0, 20.0, 1.0, lambda];
                let d2 = ig_tc_dual(x2[0], x2[1], x2[2], x2[3], x2[4], x2[5], t, 100.0);
                let w2 = check_ig_jet(
                    &format!("2-cpt {label}"),
                    &x2,
                    &|x| ig_tc(x[0], x[1], x[2], x[3], x[4], x[5], t, 100.0),
                    d2.grad,
                    d2.hess,
                    &|x| ig_tc_dual(x[0], x[1], x[2], x[3], x[4], x[5], t, 100.0).grad,
                );
                worst = (worst.0.max(w1.0).max(w2.0), worst.1.max(w1.1).max(w2.1));
                // nan-ok: each operand asserted finite in check_ig_jet
            }
        }
        // The fixture must reach the old NaN zone (`z₂ < −26.5`) at its *largest* CV,
        // or the finiteness checks would test nothing: `z₂ = −√(λ/t)(t·r/μ + 1)`,
        // `r = √(1 − 2μ²k/λ)`, at CV 0.06, t = 1.1, k = ke = 0.2 (the shallowest cell).
        let (lam, t, k) = (1.0 / (0.06_f64 * 0.06), 1.1_f64, 0.2_f64);
        let z2 = -(lam / t).sqrt() * (t * (1.0 - 2.0 * k / lam).sqrt() + 1.0);
        assert!(z2 < -26.5, "fixture no longer reaches the old NaN zone: z₂ = {z2}");
        assert!(worst.0.is_finite() && worst.1.is_finite());
    }

    /// Gradient vs a central difference of the value, Hessian vs a central difference
    /// of the exact gradient, each step relative to its coordinate and each error
    /// relative to the largest entry of its gradient / Hessian row (entries span many
    /// orders, e.g. `∂C/∂λ` against `∂C/∂ke`). Every jet entry and every error must be
    /// finite first, so a `NaN` jet fails naming the entry. Returns the worst
    /// `(gradient, Hessian)` scaled error.
    fn check_ig_jet<const N: usize>(
        label: &str, x: &[f64; N], f: &dyn Fn([f64; N]) -> f64, grad: [f64; N],
        hess: [[f64; N]; N], dual_grad: &dyn Fn([f64; N]) -> [f64; N],
    ) -> (f64, f64) {
        for i in 0..N {
            assert!(grad[i].is_finite(), "{label}: grad[{i}] = {}", grad[i]);
            for j in 0..N {
                assert!(hess[i][j].is_finite(), "{label}: hess[{i}][{j}] = {}", hess[i][j]);
            }
        }
        let gscale = grad.iter().fold(0.0_f64, |m, g| m.max(g.abs())); // nan-ok: grad asserted finite above
        let (mut wg, mut wh) = (0.0_f64, 0.0_f64);
        for j in 0..N {
            let h = 1e-6 * x[j].abs();
            let (mut xp, mut xm) = (*x, *x);
            xp[j] += h;
            xm[j] -= h;
            let fd = (f(xp) - f(xm)) / (2.0 * h);
            let eg = (grad[j] - fd).abs() / gscale;
            assert!(eg.is_finite(), "{label}: grad[{j}] FD error not finite (fd {fd})");
            assert!(
                eg <= IG_FD_TOL,
                "{label}: grad[{j}] {} vs FD {fd} (scaled error {eg:.2e})",
                grad[j]
            );
            wg = wg.max(eg); // nan-ok: asserted finite above
            let h2 = 1e-4 * x[j].abs();
            let (mut xp, mut xm) = (*x, *x);
            xp[j] += h2;
            xm[j] -= h2;
            let (gp, gm) = (dual_grad(xp), dual_grad(xm));
            for i in 0..N {
                let fd2 = (gp[i] - gm[i]) / (2.0 * h2);
                let hscale = hess[i].iter().fold(0.0_f64, |m, v| m.max(v.abs())); // nan-ok: hess asserted finite above
                let eh = (hess[i][j] - fd2).abs() / hscale;
                assert!(eh.is_finite(), "{label}: hess[{i}][{j}] FD error not finite (fd {fd2})");
                assert!(
                    eh <= IG_FD_TOL,
                    "{label}: hess[{i}][{j}] {} vs FD {fd2} (scaled error {eh:.2e})",
                    hess[i][j]
                );
                wh = wh.max(eh); // nan-ok: asserted finite above
            }
        }
        (wg, wh)
    }

    /// Bound for [`check_ig_jet`]'s scaled errors. Measured worst over
    /// [`ig_dual_matches_fd_at_low_cv`] (macOS arm64): gradient 2.4e-6, Hessian 5.4e-4.
    /// The Hessian figure is the FD's own truncation, not the jet: the worst cells are the
    /// `mat` columns at `CV = 0.01`, where a step of `1e-4·MAT` against an absorption
    /// width of `CV·MAT` gives `(1e-4/0.01)² = 1e-4`, and shrinking the step tenfold
    /// trades it for rounding on the smallest cross entries (1e-2). 2e-3 leaves ~4×
    /// headroom; the defect it guards is a `NaN`, caught by the `is_finite` lines first.
    const IG_FD_TOL: f64 = 2e-3;

    /// `(a, KTR, t, k, conv)`: the unit-dose transit convolution at rates on both sides of
    /// `KTR`, exact to 25+ digits outside ferx (`nonmem_anchor/transit_flipflop_closed_form.py`,
    /// Python `decimal`, 80 digits: the elementary integral for integer `a`, cross-checked
    /// against a decimal series; the series alone for `a = 4.3`). `y = (k − KTR)t` covers
    /// `0` (`k = KTR` exactly), `1e-9`, `0.5`, `83`, `1270` and the seam band below `KTR`.
    const TRANSIT_CONV_EXACT: [(f64, f64, f64, f64, f64); 19] = [
        (1.0, 0.5, 10.0, 5.00000000000000000000e-1, 3.36897349954273355e-2),
        (1.0, 0.5, 10.0, 5.00000000100000000000e-1, 3.36897349785824680e-2),
        (1.0, 0.5, 10.0, 5.50000000000000000000e-1, 2.65117556062140010e-2),
        (1.0, 0.1, 672.0, 2.23511904761904761905e-1, 5.29300125273693963e-30),
        (1.0, 0.1, 672.0, 1.98988095238095238095e+0, 3.45920554312729125e-31),
        (1.0, 0.5, 10.0, 4.96000000000000000000e-1, 3.43726041874946099e-2),
        (1.0, 0.25, 100.0, 2.48000000000000000000e-1, 3.84353634609580424e-10),
        (5.0, 0.5, 10.0, 5.00000000000000000000e-1, 1.75467369767850706e-1),
        (5.0, 0.5, 10.0, 5.00000000100000000000e-1, 1.75467369738606144e-1),
        (5.0, 0.5, 10.0, 5.50000000000000000000e-1, 1.61827712685444798e-1),
        (5.0, 0.1, 672.0, 2.23511904761904761905e-1, 4.28836790869561183e-24),
        (5.0, 0.1, 672.0, 1.98988095238095238095e+0, 2.93005275415371926e-25),
        (5.0, 0.5, 10.0, 4.96000000000000000000e-1, 1.76643870275695256e-1),
        (5.0, 0.25, 100.0, 2.48000000000000000000e-1, 1.16898112821146012e-6),
        (4.3, 0.25, 10.0, 3.73200000000000000000e-1, 8.93816937013620362e-2),
        (4.3, 0.25, 300.0, 3.73200000000000000000e-1, 8.66306846925891087e-28),
        (4.3, 0.5, 20.0, 4.96000000000000000000e-1, 2.41529749437009476e-2),
        (21.0, 2.0, 50.0, 1.98200000000000000000e+0, 7.59126264231139368e-22),
        (21.0, 2.0, 50.0, 2.80000000000000000000e+0, 2.53405102285616867e-22),
    ];

    /// T1 (#3258): the transit convolution serves every rate, flip-flop (`k > KTR`) included,
    /// to the exact values. Dies when a series term is dropped, a weight `a/(a+j)` is off by
    /// one, the sum stops at the mode, or the flip-flop arm is removed (the tilting product's
    /// `M(k)` is `NaN` past `KTR`).
    #[test]
    fn transit_convolution_matches_exact_values_at_every_rate() {
        let mut worst = 0.0_f64;
        for (a, ktr, t, k, want) in TRANSIT_CONV_EXACT {
            let abs = TransitAbsorption { n: a - 1.0, mtt: a / ktr };
            let got = abs.convolved_weighted(t, k, 1.0);
            let rel = ((got - want) / want).abs();
            assert!(rel.is_finite(), "a {a} KTR {ktr} t {t} k {k}: {got} vs {want}");
            worst = worst.max(rel); // nan-ok: asserted finite above
        }
        assert!(worst <= TRANSIT_CONV_TOL, "worst relative error {worst:.2e}");
    }

    /// [`transit_convolution_matches_exact_values_at_every_rate`]'s bound: measured worst
    /// 1.57e-13 (macOS arm64), which is the input's own rounding: the convolution's
    /// sensitivity to `ln k` is up to `k·t ≈ 1340`, times `k`'s 1.1e-16 rounding is 1.5e-13.
    /// 1e-12 leaves 6× headroom.
    const TRANSIT_CONV_TOL: f64 = 1e-12;

    /// Largest scaled difference between two `Dual2<3>` concentrations: value relative to the
    /// value, each gradient and Hessian entry relative to its largest entry.
    fn jet_gap(l: &Dual2<3>, r: &Dual2<3>) -> f64 {
        let gs = l.grad.iter().fold(0.0_f64, |m, g| m.max(g.abs())); // nan-ok: gap asserted finite
        let hs = l.hess.iter().flatten().fold(0.0_f64, |m, h| m.max(h.abs())); // nan-ok: same
        let mut gap = ((l.value - r.value) / l.value).abs();
        for i in 0..3 {
            gap = gap.max((l.grad[i] - r.grad[i]).abs() / gs); // nan-ok: gap asserted finite
            for j in 0..3 {
                gap = gap.max((l.hess[i][j] - r.hess[i][j]).abs() / hs); // nan-ok: same
            }
        }
        gap
    }

    /// T2 (#3258): the value and the first and second jets (in `n`, `mtt`, `ke`) are continuous
    /// across `k = KTR` (Kummer form below, Poisson form above, both at `k = KTR` exactly) and
    /// across the seam `k = KTR·(1 − δ)` (tilting product below, series above). Each pair sits
    /// 1e-12 apart, where the true change is below 1e-11. Dies when the band is removed
    /// (`δ = 0`: the product's second jets just below `KTR` are 2e5 off, plan amendment row 5),
    /// or when either series form is wrong near `y = 0`.
    #[test]
    fn transit_jets_continuous_across_ktr_and_the_seam() {
        let (n, fdv) = (4.0, 2.0);
        let mut worst = [0.0_f64; 2];
        for &mtt in &[2.0, 10.0] {
            let ktr = (n + 1.0) / mtt;
            for &t in &[0.5, 10.0, 100.0] {
                for (s, k0) in [ktr, ktr * (1.0 - TRANSIT_SEAM_DELTA)].into_iter().enumerate() {
                    let at = |rel: f64| dual_conc(n, mtt, t, k0 * (1.0 + rel), fdv);
                    let (l, c, r) = (at(-1e-12), at(0.0), at(1e-12));
                    assert!(c.value > 0.0, "mtt {mtt} t {t} k {k0}: {c:?}");
                    for gap in [jet_gap(&l, &c), jet_gap(&c, &r), jet_gap(&l, &r)] {
                        assert!(gap.is_finite(), "mtt {mtt} t {t} k {k0}: {l:?} {c:?} {r:?}");
                        worst[s] = worst[s].max(gap); // nan-ok: asserted finite above
                    }
                }
            }
        }
        assert!(worst[0] <= TRANSIT_KTR_JET_TOL, "across KTR: {:.2e}", worst[0]);
        assert!(worst[1] <= TRANSIT_SEAM_JET_TOL, "across the seam: {:.2e}", worst[1]);
    }

    /// [`transit_jets_continuous_across_ktr_and_the_seam`]'s bound across `k = KTR`: measured
    /// worst 8.3e-11 (macOS arm64), the size of the true change of a Hessian entry over the
    /// pair's `2e-12·k` at `t = 100` (`≈ k·t·Δ`). 1e-9 leaves 12× headroom; the defects it
    /// guards are off by 1e-1 and more.
    const TRANSIT_KTR_JET_TOL: f64 = 1e-9;
    /// The same across the seam `k = KTR·(1 − δ)`: measured worst 1.1e-10 (macOS arm64).
    const TRANSIT_SEAM_JET_TOL: f64 = 1e-9;
}
