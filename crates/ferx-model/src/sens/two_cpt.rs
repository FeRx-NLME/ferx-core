//! Two-compartment analytic solutions generic over [`PkNum`] — the 2-cpt
//! counterpart to [`super::one_cpt`]. Written once and monomorphised for `f64`
//! (prediction) and [`Dual2`](super::dual2::Dual2) (exact PK-parameter
//! sensitivities). Mirrors [`crate::pk::two_compartment`]; only the central-
//! compartment concentration is needed for the likelihood.
// PK closed forms carry many positional params (dose descriptors + 4 PK params);
// the wide signatures are inherent, not a smell.
#![allow(clippy::too_many_arguments)]

use super::num::{bateman, bateman_ss, ss_factor, PkNum};
use super::one_cpt::{modal_sum, mode_infusion, mode_infusion_ss};
use crate::pk::analytical_absorption::{convolve_2cpt, IgAbsorption, TransitAbsorption};
use crate::types::DoseEvent;

/// Macro-rate constants `(α, β, k21)` from the PK params ([`quadratic_roots`]).
pub fn macro_rates_g<T: PkNum>(cl: T, v1: T, q: T, v2: T) -> (T, T, T) {
    let k10 = cl / v1;
    let k12 = q / v1;
    let k21 = q / v2;
    let (alpha, beta, _) = roots_g(k10, k12, k21);
    (alpha, beta, k21)
}

/// `(α, β, α − β)` of the micro rates: the roots of `λ² − (k10 + k12 + k21)·λ + k10·k21`. The
/// discriminant is `(k10 + k12 − k21)² + 4·k12·k21`, two terms that do not cancel however close
/// the roots are; as `s² − 4d` it loses the digits the roots share, and its square root's
/// derivatives twice as many.
pub fn roots_g<T: PkNum>(k10: T, k12: T, k21: T) -> (T, T, T) {
    let u = k10 + k12 - k21;
    let x = u * u + T::from_f64(4.0) * k12 * k21;
    let some = |x: T, lo: f64| x.br_cmp_c(crate::sens::num::BranchCmp::Gt, lo);
    let zero = T::from_f64(0.0);
    let r = if some(x, 0.0) { x.sqrt() } else { zero };
    let alpha = (k10 + k12 + k21 + r) * T::from_f64(0.5);
    (alpha, if some(alpha, 1e-30) { k10 * k21 / alpha } else { zero }, r)
}

/// The roots `α ≥ β` of `λ² − s·λ + d` (`s, d ≥ 0`), the larger as a sum of positives and the
/// smaller by Vieta's `β = d/α`, so neither cancels. Branches on `.val()` only.
pub fn quadratic_roots<T: PkNum>(s: T, d: T) -> (T, T) {
    let disc = {
        let x = s * s - T::from_f64(4.0) * d;
        if x.br_cmp_c(crate::sens::num::BranchCmp::Gt, 0.0) {
            x.sqrt()
        } else {
            T::from_f64(0.0)
        }
    };
    let alpha = (s + disc) * T::from_f64(0.5);
    let beta = if alpha.br_cmp_c(crate::sens::num::BranchCmp::Gt, 1e-30) {
        d / alpha
    } else {
        T::from_f64(0.0)
    };
    (alpha, beta)
}

/// `(α − k21, k21 − β)`, `r = α − β`: the roots of `d² ∓ u·d − k12·k21`, `u = k10 + k12 − k21`,
/// the larger as a sum of positives and the other from their product, so neither cancels. Which
/// is the larger is a selection, so that one recording serves both signs of `u`.
pub fn offsets_g<T: PkNum>(k10: T, k12: T, k21: T, r: T) -> (T, T) {
    use crate::sens::num::BranchCmp::Ge;
    let zero = T::from_f64(0.0);
    let u = k10 + k12 - k21;
    let large = (r + T::select_if(Ge, u, zero, u, zero - u)) * T::from_f64(0.5);
    let small = k12 * k21 / large;
    (T::select_if(Ge, u, zero, large, small), T::select_if(Ge, u, zero, small, large))
}

/// A two-compartment disposition: the micro parameters and their macro rates
/// ([`macro_rates_g`]), computed once for a parameter set and shared by every dose and
/// observation evaluated at it.
#[derive(Clone, Copy)]
pub struct TwoCpt<T> {
    pub cl: T,
    pub v1: T,
    pub q: T,
    pub v2: T,
    pub alpha: T,
    pub beta: T,
    /// `α − β`.
    gap: T,
    pub k21: T,
}

impl<T: PkNum> TwoCpt<T> {
    pub fn new(cl: T, v1: T, q: T, v2: T) -> Self {
        let k21 = q / v2;
        let (alpha, beta, gap) = roots_g(cl / v1, q / v1, k21);
        Self { cl, v1, q, v2, alpha, beta, gap, k21 }
    }

    /// The disposition modes `(c, λ)` of the central impulse response `(1/V1)·Σ c·e^{−λt}`:
    /// `c_α = (α − k21)/(α − β)`, `c_β = (k21 − β)/(α − β)` — both `≥ 0`, so no closed form
    /// built on them cancels. `None` at `α = β`, which needs `CL = Q = 0` (a non-physical
    /// disposition the discriminant clamp reaches only from `Q < 0`).
    pub fn modes(&self) -> Option<[(T, T); 2]> {
        let diff = self.gap;
        if diff.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0) {
            return None;
        }
        let (da, db) = offsets_g(self.cl / self.v1, self.q / self.v1, self.k21, diff);
        Some([(da / diff, self.alpha), (db / diff, self.beta)])
    }
}

/// Shared domain guard for the analytic 2-cpt transit closed forms (#386 PR D):
/// the central concentration ([`two_cpt_transit_amt_g`]) and the peripheral / depot
/// `[derived]` amounts (`crate::pk::two_compartment`) must reject the *same*
/// parameter region or they drift out of mass balance (#634 review findings 4/7).
/// Returns the macro-rates `(α, β, k21)` when the disposition params are physical,
/// the eigenvalues are distinct (non-confluent — `convolve_2cpt`'s `1/(α−β)`
/// residues are otherwise undefined); returns `None` otherwise. Every `KTR` is in the
/// domain: each macro-rate takes its own arm of the transit convolution, the series past
/// `KTR` (#3258). Valid parameters give `α − β = √((k10−k21)² + 2k12(k10+k21) + k12²) > 0`,
/// so the `α ≤ β` test is only the guard before `1/(α−β)` against rounding, and against a
/// `NaN` macro-rate.
pub fn transit_2cpt_domain_ok<T: PkNum>(
    cl: T, v1: T, q: T, v2: T, n: T, mtt: T,
) -> Option<(T, T, T)> {
    if v1.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || cl.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || q.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0)
        || v2.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || n.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0)
        || mtt.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
    {
        return None;
    }
    let (alpha, beta, k21) = macro_rates_g(cl, v1, q, v2);
    if !alpha.br_cmp(crate::sens::num::BranchCmp::Gt, beta) {
        return None;
    }
    Some((alpha, beta, k21))
}

/// 2-cpt IV bolus: `C = A·e^{−αt} + B·e^{−βt}`. `t` is generic so the caller can
/// seed it as a dual carrying the lagtime sensitivity (`∂t/∂lagtime = −1`).
pub fn two_cpt_iv_bolus_g<T: PkNum>(amt: f64, t: T, cl: T, v1: T, q: T, v2: T) -> T {
    two_cpt_iv_bolus_d(amt, t, &TwoCpt::new(cl, v1, q, v2))
}

/// [`two_cpt_iv_bolus_g`] over a precomputed disposition (its macro rates computed once per
/// parameter set, not once per dose and observation).
pub fn two_cpt_iv_bolus_d<T: PkNum>(amt: f64, t: T, d: &TwoCpt<T>) -> T {
    two_cpt_iv_bolus_amt_d(T::from_f64(amt), t, d)
}

/// As [`two_cpt_iv_bolus_g`] but with a generic amount `amt` (issue #524), so an
/// analytical initial condition `A₀(θ,η)` threads its sensitivity through the
/// central impulse. The single-dose path delegates here with a constant `amt`.
pub fn two_cpt_iv_bolus_amt_g<T: PkNum>(amt: T, t: T, cl: T, v1: T, q: T, v2: T) -> T {
    two_cpt_iv_bolus_amt_d(amt, t, &TwoCpt::new(cl, v1, q, v2))
}

/// [`two_cpt_iv_bolus_amt_g`] over a precomputed disposition (its macro rates computed once per
/// parameter set, not once per dose and observation).
pub fn two_cpt_iv_bolus_amt_d<T: PkNum>(amt: T, t: T, d: &TwoCpt<T>) -> T {
    let TwoCpt { cl, v1, .. } = *d;

    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v1) {
        return c;
    }
    let Some(m) = d.modes() else {
        return T::from_f64(0.0);
    };
    (amt / v1) * modal_sum(&m, |lam| (-(lam * t)).exp())
}

/// 2-cpt infusion (zero-order input, duration `dur`, rate `rate`).
pub fn two_cpt_infusion_g<T: PkNum>(
    rate: f64, dur: f64, amt: f64, t: T, cl: T, v1: T, q: T, v2: T,
) -> T {
    two_cpt_infusion_d(rate, dur, amt, t, &TwoCpt::new(cl, v1, q, v2))
}

/// [`two_cpt_infusion_g`] over a precomputed disposition (its macro rates computed once per
/// parameter set, not once per dose and observation).
pub fn two_cpt_infusion_d<T: PkNum>(rate: f64, dur: f64, amt: f64, t: T, d: &TwoCpt<T>) -> T {
    let TwoCpt { cl, v1, .. } = *d;

    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v1) {
        return c;
    }
    if dur <= 0.0 {
        return two_cpt_iv_bolus_d(amt, t, d);
    }
    let Some(m) = d.modes() else {
        return T::from_f64(0.0);
    };
    let (r_v1, dd) = (T::from_f64(rate) / v1, T::from_f64(dur));
    modal_sum(&m, |lam| mode_infusion(lam, r_v1, dd, t))
}

/// 2-cpt zero-order (box-car) absorption of duration `dur` — the closed-form
/// modified-release counterpart of [`two_cpt_infusion_g`] with `dur` (and the
/// rate `mass/dur`) generic over [`PkNum`], carrying `∂C/∂dur` (#860 Phase B).
/// Same value formula as `two_cpt_infusion_g`, same `.val()`-branch convention
/// at the `t == dur` boundary as every other kernel here; see
/// [`one_cpt_zero_order_g`](crate::sens::one_cpt::one_cpt_zero_order_g) for the rationale (only the domain of `dur` differs
/// from the fixed-duration infusion kernel).
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_zero_order_g<T: PkNum>(
    amt: f64, t: T, cl: T, v1: T, q: T, v2: T, dur: T, f_bio: T,
) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v1) {
        return c;
    }
    if dur.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0) {
        return T::from_f64(0.0);
    }
    let Some(m) = TwoCpt::new(cl, v1, q, v2).modes() else {
        return T::from_f64(0.0);
    };
    let r_v1 = f_bio * T::from_f64(amt) / (dur * v1);
    modal_sum(&m, |lam| mode_infusion(lam, r_v1, dur, t))
}

/// 2-cpt oral (first-order absorption): `(F·D·KA/V1)·Σ c·B(λ, KA, t)` over the disposition
/// modes, the Bateman function one smooth function through `KA = λ` (`bateman`).
pub fn two_cpt_oral_g<T: PkNum>(amt: f64, t: T, cl: T, v1: T, q: T, v2: T, ka: T, f_bio: T) -> T {
    two_cpt_oral_d(amt, t, &TwoCpt::new(cl, v1, q, v2), ka, f_bio)
}

/// [`two_cpt_oral_g`] over a precomputed disposition (its macro rates computed once per
/// parameter set, not once per dose and observation).
pub fn two_cpt_oral_d<T: PkNum>(amt: f64, t: T, d: &TwoCpt<T>, ka: T, f_bio: T) -> T {
    two_cpt_oral_amt_d(T::from_f64(amt), t, d, ka, f_bio)
}

/// As [`two_cpt_oral_g`] but with a generic amount `amt` (issue #524); the
/// initial-condition path passes a pre-loaded depot `A₀` as a dual with `F = 1`.
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_oral_amt_g<T: PkNum>(amt: T, t: T, cl: T, v1: T, q: T, v2: T, ka: T, f_bio: T) -> T {
    two_cpt_oral_amt_d(amt, t, &TwoCpt::new(cl, v1, q, v2), ka, f_bio)
}

/// [`two_cpt_oral_amt_g`] over a precomputed disposition (its macro rates computed once per
/// parameter set, not once per dose and observation).
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_oral_amt_d<T: PkNum>(amt: T, t: T, d: &TwoCpt<T>, ka: T, f_bio: T) -> T {
    let TwoCpt { cl, v1, .. } = *d;

    use crate::sens::num::BranchCmp as B;
    if t.br_cmp_c(B::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v1) {
        return c;
    }
    if ka.br_cmp_c(B::Le, 0.0) {
        return T::from_f64(0.0);
    }

    let Some(m) = d.modes() else {
        return T::from_f64(0.0);
    };
    (f_bio * amt * ka / v1) * modal_sum(&m, |lam| bateman(lam, ka, t))
}

/// 2-cpt with Savic transit-compartment absorption (`n` transit compartments,
/// mean transit time `mtt`) — the 2-cpt counterpart of
/// [`crate::sens::one_cpt::one_cpt_transit_g`] (#386 PR D). The Gamma(n+1, KTR)
/// absorption time feeds a 2-cpt disposition via the exponential-tilting closed
/// form ([`convolve_2cpt`]), so `T = f64` gives the central concentration and
/// `T = Dual2<N>` gives exact `∂C/∂{cl,v1,q,v2,n,mtt,f}` (+ 2nd order). With
/// `n = 0` it reduces to [`two_cpt_oral_g`] with `ka = 1/mtt`.
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_transit_g<T: PkNum>(
    amt: f64, t: T, cl: T, v1: T, q: T, v2: T, n: T, mtt: T, f_bio: T,
) -> T {
    two_cpt_transit_amt_g(T::from_f64(amt), t, cl, v1, q, v2, n, mtt, f_bio)
}

/// As [`two_cpt_transit_g`] but with a generic amount `amt` (issue #524 init path).
///
/// Domain: every valid parameter set, flip-flop `α ≥ KTR = (n+1)/mtt` included (each
/// macro-rate takes its own arm of the transit convolution, #3258). Invalid params or
/// (by rounding only) confluent eigenvalues return `0.0`, matching the sibling closed
/// forms' invalid-parameter convention (penalising the optimiser back into the valid
/// region rather than letting `convolve_2cpt` divide by `α − β = 0`).
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_transit_amt_g<T: PkNum>(
    amt: T, t: T, cl: T, v1: T, q: T, v2: T, n: T, mtt: T, f_bio: T,
) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // A `NaN` parameter is served as `NaN` (#2134), before the domain guard clamps it.
    if [cl, v1, q, v2, n, mtt].iter().any(|x| x.br_is_nan()) {
        return crate::sens::one_cpt::nan_jet(cl + v1);
    }
    // Shared disposition-domain guard (params valid, non-confluent, NaN-safe);
    // central and peripheral read the same helper so they can't drift (#634 finding 7).
    let Some((alpha, beta, k21)) = transit_2cpt_domain_ok(cl, v1, q, v2, n, mtt) else {
        return T::from_f64(0.0);
    };
    let abs = TransitAbsorption { n, mtt };
    convolve_2cpt(&abs, t, alpha, beta, k21, (f_bio * amt) / v1)
}

/// Transit-absorption counterpart to [`two_cpt_oral_g`] for the analytic
/// `two_cpt_transit` model (#386 PR D), used by the analytic gradient path. Transit
/// rejects infusion/SS doses at parse, so only the absorbed-bolus route exists — a
/// thin wrapper over [`two_cpt_transit_amt_g`] with `F` baked into the kernel.
/// Generic over [`PkNum`] so prediction (`T = f64`) and the `Dual2`/`Dual2`
/// sensitivity share one definition.
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_transit_conc_g<T: PkNum>(
    dose: &DoseEvent, t: T, cl: T, v1: T, q: T, v2: T, n: T, mtt: T, f_bio: T,
) -> T {
    two_cpt_transit_amt_g(T::from_f64(dose.amt), t, cl, v1, q, v2, n, mtt, f_bio)
}

/// Shared domain guard for the analytic 2-cpt inverse-Gaussian closed forms (#790) —
/// the IG counterpart of [`transit_2cpt_domain_ok`]. Returns the macro-rates
/// `(α, β, k21)` when the disposition params are physical, the eigenvalues are
/// distinct (non-confluent — `convolve_2cpt`'s `1/(α−β)` residues are otherwise
/// undefined), and the fast macro-rate is inside the tilting convergence domain
/// `α < 1/(2·MAT·CV²)` (since `α ≥ β`, guarding `α` suffices); `None` otherwise. The
/// `!(α < abscissa)` form makes a transient `NaN` short-circuit to `None`, matching
/// the central/peripheral readers so they can't drift.
pub fn ig_2cpt_domain_ok<T: PkNum>(cl: T, v1: T, q: T, v2: T, mat: T, cv2: T) -> Option<(T, T, T)> {
    if v1.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || cl.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || q.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0)
        || v2.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || mat.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || cv2.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
    {
        return None;
    }
    let (alpha, beta, k21) = macro_rates_g(cl, v1, q, v2);
    if alpha.br_cmp(crate::sens::num::BranchCmp::Le, beta) {
        return None;
    }
    let abscissa = T::from_f64(1.0) / (T::from_f64(2.0) * mat * cv2);
    if !(alpha.br_cmp(crate::sens::num::BranchCmp::Lt, abscissa)) {
        return None;
    }
    Some((alpha, beta, k21))
}

/// 2-cpt with Freijer & Post inverse-Gaussian absorption (`igd(mat, cv2)`) — the
/// 2-cpt counterpart of [`crate::sens::one_cpt::one_cpt_ig_g`] (#790). The IG
/// absorption time feeds a 2-cpt disposition via the exponential-tilting closed form
/// ([`convolve_2cpt`]), so `T = f64` gives the central concentration and
/// `T = Dual2<N>` gives exact `∂C/∂{cl,v1,q,v2,mat,cv2,f}` (+ 2nd order).
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_ig_g<T: PkNum>(
    amt: f64, t: T, cl: T, v1: T, q: T, v2: T, mat: T, cv2: T, f_bio: T,
) -> T {
    two_cpt_ig_amt_g(T::from_f64(amt), t, cl, v1, q, v2, mat, cv2, f_bio)
}

/// As [`two_cpt_ig_g`] but with a generic amount `amt` (issue #524 init path).
///
/// Domain: converges only when **both** macro-rates lie below the IG MGF abscissa
/// `1/(2·MAT·CV²)`; since `α ≥ β`, guarding `α < 1/(2·MAT·CV²)` suffices. Outside it —
/// invalid params, confluent eigenvalues, or the flip-flop `α ≥ 1/(2·MAT·CV²)` — this
/// returns `0.0` (the sibling closed forms' invalid-parameter convention), with the
/// NaN-safe `!(α < abscissa)` form of `ig_2cpt_domain_ok`.
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_ig_amt_g<T: PkNum>(
    amt: T, t: T, cl: T, v1: T, q: T, v2: T, mat: T, cv2: T, f_bio: T,
) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // A `NaN` parameter is served as `NaN` (#2134), before the domain guard clamps it.
    if [cl, v1, q, v2, mat, cv2].iter().any(|x| x.br_is_nan()) {
        return crate::sens::one_cpt::nan_jet(cl + v1);
    }
    let Some((alpha, beta, k21)) = ig_2cpt_domain_ok(cl, v1, q, v2, mat, cv2) else {
        return T::from_f64(0.0);
    };
    let abs = IgAbsorption { mat, lambda: mat / cv2 };
    convolve_2cpt(&abs, t, alpha, beta, k21, (f_bio * amt) / v1)
}

/// Inverse-Gaussian counterpart to [`two_cpt_transit_conc_g`] for the analytic
/// `two_cpt_ig` model (#790), used by the analytic gradient path. IG rejects
/// infusion/SS doses at parse, so only the absorbed-bolus route exists — a thin
/// wrapper over [`two_cpt_ig_amt_g`] with `F` baked into the kernel.
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_ig_conc_g<T: PkNum>(
    dose: &DoseEvent, t: T, cl: T, v1: T, q: T, v2: T, mat: T, cv2: T, f_bio: T,
) -> T {
    two_cpt_ig_amt_g(T::from_f64(dose.amt), t, cl, v1, q, v2, mat, cv2, f_bio)
}

/// 2-cpt IV bolus at steady state.
pub fn two_cpt_iv_bolus_ss_g<T: PkNum>(amt: f64, t: T, ii: f64, cl: T, v1: T, q: T, v2: T) -> T {
    two_cpt_iv_bolus_ss_d(amt, t, ii, &TwoCpt::new(cl, v1, q, v2))
}

/// [`two_cpt_iv_bolus_ss_g`] over a precomputed disposition (its macro rates computed once per
/// parameter set, not once per dose and observation).
pub fn two_cpt_iv_bolus_ss_d<T: PkNum>(amt: f64, t: T, ii: f64, d: &TwoCpt<T>) -> T {
    let TwoCpt { cl, v1, q, v2, .. } = *d;

    // `q < 0` (e.g. a step or additive IIV driving Q negative) makes a disposition
    // eigenvalue negative, so the SS geometric `1/(1−e^{−λΙΙ})` flips sign and the
    // closed form returns a non-physical (or NaN, via a negative discriminant)
    // concentration. The production SS path returned 0 here; mirror it (PR #381 #3).
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v1) {
        return c;
    }
    if v2.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || q.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0)
        || ii <= 0.0
    {
        return T::from_f64(0.0);
    }

    let Some(m) = d.modes() else {
        return T::from_f64(0.0);
    };
    (T::from_f64(amt) / v1) * modal_sum(&m, |lam| (-(lam * t)).exp() * ss_factor(lam, ii))
}

/// 2-cpt oral at steady state: `(F·D·KA/V1)·Σ c·B_ss(λ, KA, t)`, smooth through `KA = λ`
/// (`bateman_ss`).
pub fn two_cpt_oral_ss_g<T: PkNum>(
    amt: f64, t: T, ii: f64, cl: T, v1: T, q: T, v2: T, ka: T, f_bio: T,
) -> T {
    two_cpt_oral_ss_d(amt, t, ii, &TwoCpt::new(cl, v1, q, v2), ka, f_bio)
}

/// [`two_cpt_oral_ss_g`] over a precomputed disposition (its macro rates computed once per
/// parameter set, not once per dose and observation).
pub fn two_cpt_oral_ss_d<T: PkNum>(amt: f64, t: T, ii: f64, d: &TwoCpt<T>, ka: T, f_bio: T) -> T {
    let TwoCpt { cl, v1, q, v2, .. } = *d;

    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v1) {
        return c;
    }
    if ka.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || v2.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || q.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0)
        || ii <= 0.0
    {
        return T::from_f64(0.0);
    }

    let Some(m) = d.modes() else {
        return T::from_f64(0.0);
    };
    (f_bio * T::from_f64(amt) * ka / v1) * modal_sum(&m, |lam| bateman_ss(lam, ka, t, ii))
}

/// 2-cpt infusion at steady state (interval `ii`), for any `dur` — including
/// overlapping pulses (`dur > ii`). Mirrors production `two_cpt_infusion_ss`.
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_infusion_ss_g<T: PkNum>(
    rate: f64, dur: f64, amt: f64, t: T, ii: f64, cl: T, v1: T, q: T, v2: T,
) -> T {
    two_cpt_infusion_ss_d(rate, dur, amt, t, ii, &TwoCpt::new(cl, v1, q, v2))
}

/// [`two_cpt_infusion_ss_g`] over a precomputed disposition (its macro rates computed once per
/// parameter set, not once per dose and observation).
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_infusion_ss_d<T: PkNum>(
    rate: f64, dur: f64, amt: f64, t: T, ii: f64, d: &TwoCpt<T>,
) -> T {
    let TwoCpt { cl, v1, q, v2, .. } = *d;

    // See `two_cpt_iv_bolus_ss_g` for why SS guards `q < 0` (PR #381 #3).
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v1) {
        return c;
    }
    if v2.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || q.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0)
        || ii <= 0.0
    {
        return T::from_f64(0.0);
    }
    if dur <= 0.0 {
        return two_cpt_iv_bolus_ss_d(amt, t, ii, d);
    }

    let Some(m) = d.modes() else {
        return T::from_f64(0.0);
    };
    let r_v1 = T::from_f64(rate) / v1;
    modal_sum(&m, |lam| mode_infusion_ss(lam, r_v1, T::from_f64(dur), ii, t))
}

/// Central-compartment concentration contribution of a single dose at elapsed
/// time `t`, dispatching bolus / infusion / oral and their SS variants — the
/// 2-cpt counterpart to [`super::one_cpt::one_cpt_conc_g`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_conc_g<T: PkNum>(
    dose: &DoseEvent, t: T, cl: T, v1: T, q: T, v2: T, ka: T, f_bio: T, oral: bool,
) -> T {
    two_cpt_conc_d(dose, t, &TwoCpt::new(cl, v1, q, v2), ka, f_bio, oral)
}

/// `two_cpt_conc_g` over a precomputed disposition (its macro rates computed once per
/// parameter set, not once per dose and observation).
#[allow(clippy::too_many_arguments)]
pub fn two_cpt_conc_d<T: PkNum>(
    dose: &DoseEvent, t: T, d: &TwoCpt<T>, ka: T, f_bio: T, oral: bool,
) -> T {
    // The shared #2104 rule decides an arrived dose before `F` scales it, as
    // `pk::single_dose_concentration` does: a degenerate `CL`/`V` drops the dose (0 even
    // when `F` is `NaN` or infinite, which the post-multiply below would turn `NaN`), a
    // `NaN` one serves `NaN`. Before arrival the leaf kernels read 0.
    if t.br_cmp_c(crate::sens::num::BranchCmp::Ge, 0.0) {
        if let Some(c) = crate::sens::propagate::dose_override_g(d.cl, d.v1) {
            return c;
        }
    }
    // `F` rule mirrors production `route_f_scale` (#327): oral-depot bolus bakes
    // `F` in; IV bolus and every infusion are linear in dose → post-multiply.
    let oral_bolus = oral && !dose.is_infusion();
    let raw = if dose.ss && dose.ii > 0.0 {
        if dose.is_infusion() {
            two_cpt_infusion_ss_d(dose.rate, dose.duration, dose.amt, t, dose.ii, d)
        } else if oral {
            two_cpt_oral_ss_d(dose.amt, t, dose.ii, d, ka, f_bio)
        } else {
            two_cpt_iv_bolus_ss_d(dose.amt, t, dose.ii, d)
        }
    } else if dose.is_infusion() {
        two_cpt_infusion_d(dose.rate, dose.duration, dose.amt, t, d)
    } else if oral {
        two_cpt_oral_d(dose.amt, t, d, ka, f_bio)
    } else {
        two_cpt_iv_bolus_d(dose.amt, t, d)
    };
    if oral_bolus {
        raw
    } else {
        raw * f_bio
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::sens::dual2::Dual2;

    /// A negative inter-compartmental clearance `Q` (reachable via a step or
    /// additive IIV) must yield 0 from the SS forms — not a non-physical or NaN
    /// concentration — matching the production SS guard (PR #381 review #3).
    #[test]
    fn ss_forms_return_zero_and_finite_for_negative_q() {
        let (cl, v1, v2, ka) = (1.2f64, 12.0, 30.0, 1.5);
        let q = -0.5f64; // negative inter-compartmental clearance
        let ii = 12.0;
        let bolus = two_cpt_iv_bolus_ss_g::<f64>(100.0, 2.0, ii, cl, v1, q, v2);
        let oral = two_cpt_oral_ss_g::<f64>(100.0, 2.0, ii, cl, v1, q, v2, ka, 1.0);
        let inf = two_cpt_infusion_ss_g::<f64>(50.0, 2.0, 100.0, 2.0, ii, cl, v1, q, v2);
        for (name, v) in [("bolus", bolus), ("oral", oral), ("infusion", inf)] {
            assert!(v.is_finite() && v == 0.0, "{name} SS with q<0 = {v}");
        }
        // Sanity: a physical q>0 still produces a positive SS concentration.
        assert!(two_cpt_iv_bolus_ss_g::<f64>(100.0, 2.0, ii, cl, v1, 2.0, v2) > 0.0);
    }

    /// Coverage + correctness for `two_cpt_conc_g` across every dose kind. Reached
    /// only via the `Dual2` provider (the f64 production walk dispatches through
    /// `single_dose_concentration`, not `conc_g`), so otherwise uncovered. Checks
    /// the `Dual2` value against the f64 value (gradient finite), also exercising
    /// the `F` post-multiply.
    #[test]
    fn conc_g_all_dose_kinds_dual_matches_f64() {
        let (cl, v1, q, v2, ka, fb) = (1.2, 12.0, 2.0, 30.0, 1.5, 0.8);
        let t = 2.0;
        let mk = |rate: f64, ss: bool, ii: f64| DoseEvent::new(0.0, 100.0, 1, rate, ss, ii);
        let cases: [(DoseEvent, bool); 6] = [
            (mk(0.0, false, 0.0), false),
            (mk(50.0, false, 0.0), false),
            (mk(0.0, false, 0.0), true),
            (mk(0.0, true, 12.0), false),
            (mk(0.0, true, 12.0), true),
            (mk(50.0, true, 24.0), false),
        ];
        for (dose, oral) in &cases {
            let v64 = two_cpt_conc_g::<f64>(dose, t, cl, v1, q, v2, ka, fb, *oral);
            let d = two_cpt_conc_g::<Dual2<6>>(
                dose,
                Dual2::constant(t),
                Dual2::var(cl, 0),
                Dual2::var(v1, 1),
                Dual2::var(q, 2),
                Dual2::var(v2, 3),
                Dual2::var(ka, 4),
                Dual2::var(fb, 5),
                *oral,
            );
            assert!(
                d.value.is_finite() && (d.value - v64).abs() <= 1e-9 * (1.0 + v64.abs()),
                "value {} vs f64 {v64} for {dose:?}",
                d.value
            );
            assert!(d.grad.iter().all(|g| g.is_finite()), "non-finite grad for {dose:?}");
        }
    }

    /// Domain / robustness guards for `two_cpt_transit_amt_g` (#386 PR D): the
    /// flip-flop `α ≥ KTR` is served (equal to the oral form at `n = 0`, #3258); invalid params, and a
    /// transient NaN macro-rate must all yield a finite `0.0` — never a NaN nor a
    /// `mgf` `debug_assert` panic. A valid absorption-rate-limited case is the
    /// positive control; a `Dual2` evaluation checks the sensitivity path
    /// (`two_cpt_transit_conc_g`) stays finite. (The equivalence suite only drives
    /// valid params, so these guard branches are otherwise uncovered.)
    #[test]
    fn two_cpt_transit_amt_g_guards_and_dual_finite() {
        let (cl, v1, q, v2) = (0.13f64, 8.0, 0.5, 4.0);
        // Valid (small mtt ⇒ ka = 1/mtt > α): positive and finite.
        let ok = two_cpt_transit_amt_g::<f64>(100.0, 2.0, cl, v1, q, v2, 3.0, 0.3, 1.0);
        assert!(ok.is_finite() && ok > 0.0, "valid case = {ok}");
        // Flip-flop α ≥ KTR (large mtt ⇒ tiny KTR) is served (#3258): with n = 0 it is
        // first-order absorption at ka = 1/mtt, so it must equal the 2-cpt oral closed form.
        let flip = two_cpt_transit_amt_g::<f64>(100.0, 2.0, cl, v1, q, v2, 0.0, 50.0, 1.0);
        let oral = two_cpt_oral_amt_g::<f64>(100.0, 2.0, cl, v1, q, v2, 1.0 / 50.0, 1.0);
        assert!(
            oral > 0.0 && (flip - oral).abs() <= 1e-12 * oral,
            "flip-flop {flip} vs oral {oral}"
        );
        // Each invalid-param guard branch ⇒ 0.
        for p in [
            (0.0, v1, q, v2, 3.0, 0.3),   // cl ≤ 0
            (cl, 0.0, q, v2, 3.0, 0.3),   // v1 ≤ 0
            (cl, v1, -0.1, v2, 3.0, 0.3), // q < 0
            (cl, v1, q, 0.0, 3.0, 0.3),   // v2 ≤ 0
            (cl, v1, q, v2, -1.0, 0.3),   // n < 0
            (cl, v1, q, v2, 3.0, 0.0),    // mtt ≤ 0
        ] {
            let r = two_cpt_transit_amt_g::<f64>(100.0, 2.0, p.0, p.1, p.2, p.3, p.4, p.5, 1.0);
            assert_eq!(r, 0.0, "invalid params must return 0: {p:?}");
        }
        // A NaN parameter is served as NaN (#2134), and returns before `mgf`'s
        // debug_assert, so a debug build does not panic. It used to clamp to 0.
        for p in [
            (f64::NAN, v1, q, v2, 3.0, 0.3),
            (cl, f64::NAN, q, v2, 3.0, 0.3),
            (cl, v1, f64::NAN, v2, 3.0, 0.3),
            (cl, v1, q, f64::NAN, 3.0, 0.3),
            (cl, v1, q, v2, f64::NAN, 0.3),
            (cl, v1, q, v2, 3.0, f64::NAN),
        ] {
            let r = two_cpt_transit_amt_g::<f64>(100.0, 2.0, p.0, p.1, p.2, p.3, p.4, p.5, 1.0);
            assert!(r.is_nan(), "a NaN parameter must be served as NaN: {p:?} → {r}");
            let r = two_cpt_ig_amt_g::<f64>(100.0, 2.0, p.0, p.1, p.2, p.3, 0.3, 0.5, 1.0);
            let ig_nan = p.4.is_nan() || p.5.is_nan();
            assert_eq!(r.is_nan(), !ig_nan, "IG, disposition {p:?} → {r}");
            let r = two_cpt_ig_amt_g::<f64>(100.0, 2.0, cl, v1, q, v2, p.4, p.5 * 1.5, 1.0);
            assert_eq!(r.is_nan(), ig_nan, "IG, kernel {p:?} → {r}");
        }
        // A NaN wins over a finite non-physical parameter (#2134 review).
        let mixed = two_cpt_transit_amt_g::<f64>(100.0, 2.0, -cl, v1, q, v2, f64::NAN, 0.3, 1.0);
        assert!(mixed.is_nan(), "transit, CL < 0 with n = NaN: {mixed}");
        let mixed = two_cpt_ig_amt_g::<f64>(100.0, 2.0, f64::NAN, v1, q, -v2, 0.3, 0.5, 1.0);
        assert!(mixed.is_nan(), "IG, CL = NaN with V2 < 0: {mixed}");
        // Dual2 sensitivity path stays finite (exercises two_cpt_transit_conc_g).
        let d = two_cpt_transit_conc_g::<Dual2<6>>(
            &DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            Dual2::constant(2.0),
            Dual2::var(cl, 0),
            Dual2::var(v1, 1),
            Dual2::var(q, 2),
            Dual2::var(v2, 3),
            Dual2::var(3.0, 4),
            Dual2::var(0.3, 5),
            Dual2::constant(1.0),
        );
        assert!(
            d.value.is_finite() && d.grad.iter().all(|g| g.is_finite()),
            "dual transit conc not finite: value={}",
            d.value
        );
    }
}
