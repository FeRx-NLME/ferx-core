//! One-compartment analytic sensitivities via `Dual2` (issue #367 clean slate).
//!
//! The closed-form solutions are written **once**, generic over [`PkNum`]:
//! evaluating in `f64` gives the prediction, evaluating in `Dual2<N>` (seeded on
//! the PK parameters) gives `f`, `∂f/∂pk`, `∂²f/∂pk²` exactly, no hand-derivation.
//! The `*_hardcoded` form is kept only as an independent cross-check in tests.

use super::num::{bateman, bateman_ss, one_minus_exp_rel, ss_factor, PkNum};
use crate::pk::analytical_absorption::{convolve_1cpt, IgAbsorption, TransitAbsorption};
use crate::sens::num::NonRecRead;
use crate::types::DoseEvent;

// ── Generic closed-form single-dose solutions ────────────────────────────────

/// A `NaN` with a `NaN` derivative jet, for a closed form that serves a `NaN` parameter as
/// `NaN` before reaching its formula (#2134). `T::from_f64(f64::NAN)` alone would carry
/// zero derivatives: a finite `∂f/∂η` next to a `NaN` prediction lets the FOCEI curvature
/// `H̃` factor, and the subject's `NaN` objective escapes the `1e20` repel that a `NaN`
/// propagated through the formula's own arithmetic gets. `NaN · x` is `NaN` in every
/// component, whatever `x`'s seeds.
#[inline]
pub fn nan_jet<T: PkNum>(x: T) -> T {
    T::from_f64(f64::NAN) * x
}

/// 1-cpt IV bolus: `C(t) = (D/V)·exp(−(CL/V)·t)`. `t` (elapsed time since dose) is
/// generic so the caller can seed it as a dual carrying the lagtime sensitivity
/// (`∂t/∂lagtime = −1`); pass an `f64` for the plain prediction.
pub fn one_cpt_iv_bolus_g<T: PkNum>(amt: f64, t: T, cl: T, v: T) -> T {
    one_cpt_iv_bolus_amt_g(T::from_f64(amt), t, cl, v)
}

/// As [`one_cpt_iv_bolus_g`] but the amount `amt` is itself generic over
/// [`PkNum`], so an analytical initial condition `A₀(θ,η)` (issue #524) threads
/// its parameter sensitivity through the impulse. The single-dose path passes a
/// constant `amt` via [`one_cpt_iv_bolus_g`]; the only formula lives here.
pub fn one_cpt_iv_bolus_amt_g<T: PkNum>(amt: T, t: T, cl: T, v: T) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v) {
        return c;
    }
    let k = cl / v;
    (amt / v) * (-(k * t)).exp()
}

/// 1-cpt oral (first-order absorption): `(F·D·KA/V)·B(k, KA, t)`, the Bateman function one
/// smooth function through `KA = k` (`bateman`).
pub fn one_cpt_oral_g<T: PkNum>(amt: f64, t: T, cl: T, v: T, ka: T, f_bio: T) -> T {
    one_cpt_oral_amt_g(T::from_f64(amt), t, cl, v, ka, f_bio)
}

/// As [`one_cpt_oral_g`] but with a generic amount `amt` (issue #524). The
/// initial-condition path passes `A₀` as a dual with `F = 1`.
pub fn one_cpt_oral_amt_g<T: PkNum>(amt: T, t: T, cl: T, v: T, ka: T, f_bio: T) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v) {
        return c;
    }
    if ka.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0) {
        return T::from_f64(0.0);
    }
    (f_bio * amt * ka / v) * bateman(cl / v, ka, t)
}

/// 1-cpt with Savic transit-compartment absorption (`n` transit compartments,
/// mean transit time `mtt`) — the analytic closed form of #386. Like
/// [`one_cpt_oral_g`] this is the single exact `Dual2`-differentiable model; it
/// routes through [`convolve_1cpt`] over a [`TransitAbsorption`] (Gamma) density,
/// so `T = f64` gives the concentration and `T = Dual2<N>` gives exact
/// `∂C/∂{cl,v,n,mtt,f}` (+ 2nd order). With `n = 0` it reduces to first-order oral.
pub fn one_cpt_transit_g<T: PkNum>(amt: f64, t: T, cl: T, v: T, n: T, mtt: T, f_bio: T) -> T {
    one_cpt_transit_amt_g(T::from_f64(amt), t, cl, v, n, mtt, f_bio)
}

/// As [`one_cpt_transit_g`] but with a generic amount `amt` (issue #524 init path).
///
/// Domain: every valid parameter set, flip-flop `ke ≥ KTR = (n+1)/mtt` included
/// (`convolve_1cpt` takes the series form there, #3258). Invalid params return `0.0`,
/// matching the sibling closed forms' invalid-parameter convention (penalising the
/// optimiser back into the valid region).
///
/// A `NaN` `ke` or `KTR` (a `NaN` `CL`, `V`, `n` or `MTT`) is served as `NaN`, as the
/// superposition, event-driven and ODE engines serve it (#2134), so the objective is
/// repelled and `W_NONFINITE_OBJECTIVE` is raised. It used to clamp to `0.0` with the
/// flip-flop (#386), and the subject was scored against a confident zero. It returns
/// before `convolve_1cpt`, so `mgf`'s `debug_assert` still never sees it.
pub fn one_cpt_transit_amt_g<T: PkNum>(amt: T, t: T, cl: T, v: T, n: T, mtt: T, f_bio: T) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // A `NaN` parameter is served as `NaN` (#2134), before — and in preference to — the
    // non-physical-parameter penalty below, so a `NaN` alongside e.g. a finite `CL ≤ 0`
    // still reaches the objective.
    if [cl, v, n, mtt].iter().any(|x| x.br_is_nan()) {
        return nan_jet(cl + v + n + mtt);
    }
    if v.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || cl.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || n.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0)
        || mtt.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
    {
        return T::from_f64(0.0);
    }
    let ke = cl / v;
    let ktr = (n + T::from_f64(1.0)) / mtt;
    // `ke = ∞/∞` is `NaN` too, served the same way.
    if ke.br_is_nan() || ktr.br_is_nan() {
        return nan_jet(ke + ktr);
    }
    // Every finite `ke` is in the closed form's domain: past `KTR·(1 − δ)` it takes the
    // series form (flip-flop included, #3258). An infinite one (`CL = ∞`) is non-physical:
    // the penalty `0`, as the flip-flop clamp used to give it.
    if !ke.br_abs_lt(f64::INFINITY) {
        return T::from_f64(0.0);
    }
    let abs = TransitAbsorption { n, mtt };
    convolve_1cpt(&abs, t, ke, (f_bio * amt) / v)
}

/// 1-cpt with Freijer & Post inverse-Gaussian absorption (`igd(mat, cv2)`) — the
/// analytic closed form of #790. Like [`one_cpt_transit_g`] it routes through
/// [`convolve_1cpt`], here over an [`IgAbsorption`] density (`μ = mat`,
/// `λ = mat/cv2`), so `T = f64` gives the concentration and `T = Dual2<N>` gives
/// exact `∂C/∂{cl,v,mat,cv2,f}` (+ 2nd order).
pub fn one_cpt_ig_g<T: PkNum>(amt: f64, t: T, cl: T, v: T, mat: T, cv2: T, f_bio: T) -> T {
    one_cpt_ig_amt_g(T::from_f64(amt), t, cl, v, mat, cv2, f_bio)
}

/// As [`one_cpt_ig_g`] but with a generic amount `amt` (issue #524 init path).
///
/// Domain: the exponential-tilting closed form converges only for `ke = CL/V` below
/// the IG MGF abscissa `1/(2·MAT·CV²)` (the absorption-rate-limited regime). Outside
/// it — invalid params, or the flip-flop `ke ≥ 1/(2·MAT·CV²)` — this returns `0.0`,
/// matching the sibling closed forms' invalid-parameter convention (penalising the
/// optimiser back into the valid region rather than letting `convolve_1cpt` produce a
/// wrong value; `mgf`'s own `debug_assert` then never fires on this guarded path).
/// A `NaN` `ke` or abscissa is served as `NaN` before the guard (#2134), matching
/// [`one_cpt_transit_amt_g`].
pub fn one_cpt_ig_amt_g<T: PkNum>(amt: T, t: T, cl: T, v: T, mat: T, cv2: T, f_bio: T) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // A `NaN` parameter wins over the non-physical-parameter penalty (#2134), as in
    // `one_cpt_transit_amt_g`.
    if [cl, v, mat, cv2].iter().any(|x| x.br_is_nan()) {
        return nan_jet(cl + v + mat + cv2);
    }
    if v.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || cl.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || mat.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
        || cv2.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0)
    {
        return T::from_f64(0.0);
    }
    let ke = cl / v;
    // MGF abscissa of convergence: ke < 1/(2·MAT·CV²). A `NaN` is served as `NaN`
    // (#2134, see `one_cpt_transit_amt_g`).
    let abscissa = T::from_f64(1.0) / (T::from_f64(2.0) * mat * cv2);
    if ke.br_is_nan() || abscissa.br_is_nan() {
        return nan_jet(ke + abscissa);
    }
    if !(ke.br_cmp(crate::sens::num::BranchCmp::Lt, abscissa)) {
        return T::from_f64(0.0);
    }
    let abs = IgAbsorption { mat, lambda: mat / cv2 };
    convolve_1cpt(&abs, t, ke, (f_bio * amt) / v)
}

/// 1-cpt infusion (zero-order input of duration `dur`, rate `rate`).
pub fn one_cpt_infusion_g<T: PkNum>(rate: f64, dur: f64, amt: f64, t: T, cl: T, v: T) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v) {
        return c;
    }
    if dur <= 0.0 {
        return one_cpt_iv_bolus_g(amt, t, cl, v);
    }
    mode_infusion(cl / v, T::from_f64(rate) / v, T::from_f64(dur), t)
}

/// 1-cpt zero-order (box-car) absorption of duration `dur` — the closed-form
/// modified-release counterpart of [`one_cpt_infusion_g`] with `dur` (and hence
/// the rate `mass/dur`) itself generic over [`PkNum`], so a `Dual2` carries
/// `∂C/∂dur` (#860 Phase B). `amt`/`f_bio` follow the same convention as the
/// other MR-superposable kernels (`route_conc_g` calls with unit `amt = 1.0`
/// and folds the dose mass in via `f_bio` externally). The value formula is
/// identical to `one_cpt_infusion_g`'s (same box-car-into-1cpt convolution);
/// only the domain of `dur` differs (a fitted individual parameter here, not
/// dose data), so this is not a duplicate derivation. The branch on
/// `t.val() <= dur.val()` picks one side's smooth formula at the boundary
/// (like every other `.val()`-branching kernel in this module) — the resulting
/// `∂/∂dur` jet is exact on whichever side is selected; real observation times
/// essentially never land exactly on `dur`.
pub fn one_cpt_zero_order_g<T: PkNum>(amt: f64, t: T, cl: T, v: T, dur: T, f_bio: T) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v) {
        return c;
    }
    if dur.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0) {
        return T::from_f64(0.0);
    }
    mode_infusion(cl / v, f_bio * T::from_f64(amt) / (dur * v), dur, t)
}

/// 1-cpt IV bolus at steady state (interval `ii`).
pub fn one_cpt_iv_bolus_ss_g<T: PkNum>(amt: f64, t: T, ii: f64, cl: T, v: T) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v) {
        return c;
    }
    if ii <= 0.0 {
        return T::from_f64(0.0);
    }
    let k = cl / v;
    (T::from_f64(amt) / v) * (-(k * t)).exp() * ss_factor(k, ii)
}

/// 1-cpt oral at steady state (interval `ii`): `(F·D·KA/V)·B_ss(k, KA, t)`, smooth through
/// `KA = k` (`bateman_ss`).
pub fn one_cpt_oral_ss_g<T: PkNum>(amt: f64, t: T, ii: f64, cl: T, v: T, ka: T, f_bio: T) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v) {
        return c;
    }
    if ka.br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0) || ii <= 0.0 {
        return T::from_f64(0.0);
    }
    (f_bio * T::from_f64(amt) * ka / v) * bateman_ss(cl / v, ka, t, ii)
}

/// 1-cpt infusion at steady state (interval `ii`), for any `dur` — including
/// overlapping pulses (`dur > ii`). Mirrors the production
/// [`crate::pk::one_cpt_infusion_ss`]; the `dur > ii` branch superposes the
/// infinite past pulse train (`N` simultaneously-active infusions at phase `t`).
pub fn one_cpt_infusion_ss_g<T: PkNum>(
    rate: f64, dur: f64, amt: f64, t: T, ii: f64, cl: T, v: T,
) -> T {
    if t.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
        return T::from_f64(0.0);
    }
    // The shared #2104 rule: degenerate → 0, `NaN` → `NaN`, ahead of this form's own
    // numerical guards (which would otherwise read a `NaN` disposition as 0).
    if let Some(c) = crate::sens::propagate::dose_override_g(cl, v) {
        return c;
    }
    if ii <= 0.0 {
        return T::from_f64(0.0);
    }
    if dur <= 0.0 {
        return one_cpt_iv_bolus_ss_g(amt, t, ii, cl, v);
    }
    mode_infusion_ss(cl / v, T::from_f64(rate) / v, T::from_f64(dur), ii, t)
}

// ── One disposition mode ─────────────────────────────────────────────────────
//
// A 1–3 compartment closed form is `Σ c·φ(λ)` over its disposition modes (rate `λ`, residue
// `c`, [`modal_sum`]); the 1-cpt forms are the single mode `c = 1, λ = k`. The per-mode
// responses `φ` below are written once, through `exprel` ([`one_minus_exp_rel`]), so none has a
// pole at `λ = 0` or cancels at small `λ·τ`.

/// `Σ c·f(λ)` over the `(c, λ)` modes.
pub fn modal_sum<T: PkNum>(modes: &[(T, T)], f: impl Fn(T) -> T) -> T {
    modes.iter().fold(T::from_f64(0.0), |acc, &(c, lam)| acc + c * f(lam))
}

/// One mode's response at `t` to a zero-order input of `r_v` (rate per central volume) over
/// `[0, dur]`: `r_v·(1 − e^{−λτ})/λ`, then decaying at `λ` after `dur`.
pub fn mode_infusion<T: PkNum>(lam: T, r_v: T, dur: T, t: T) -> T {
    if t.br_cmp(crate::sens::num::BranchCmp::Le, dur) {
        r_v * t * one_minus_exp_rel(lam * t)
    } else {
        r_v * dur * one_minus_exp_rel(lam * dur) * (-(lam * (t - dur))).exp()
    }
}

/// One mode's response at `t` to `dose` per unit residue: a bolus `amt·e^{−λt}`, an infusion
/// ([`mode_infusion`] at the dose's rate; a zero-length one is a bolus), and their steady
/// states.
pub fn mode_dose<T: PkNum>(dose: &DoseEvent, lam: T, t: T) -> T {
    let (rate, dur, ii) = (T::from_f64(dose.rate), dose.duration, dose.ii);
    match (dose.is_infusion() && dur > 0.0, dose.ss && ii > 0.0) {
        (true, true) => mode_infusion_ss(lam, rate, T::from_f64(dur), ii, t),
        (true, false) => mode_infusion(lam, rate, T::from_f64(dur), t),
        (false, true) => T::from_f64(dose.amt) * (-(lam * t)).exp() * ss_factor(lam, ii),
        (false, false) => T::from_f64(dose.amt) * (-(lam * t)).exp(),
    }
}

/// How many pulses of a steady-state infusion of length `dur` every `ii` still run `t` after the
/// newest began, and how long ago the last one that no longer runs ended. The count is the
/// integer `N ≥ 0` with `dur − N·II < t ≤ dur − (N−1)·II` (just `t > dur` at `N = 0`), one more
/// than `⌊(dur − t)/II⌋`; a recording counts through guards (#2949). The time is
/// `t − dur + N·II`, floored at 0: where `dur` is so long that rounding exceeds an interval, it
/// would come out negative and overflow the exponentials it enters (#3761).
pub fn running_pulses<T: PkNum>(dur: T, ii: f64, t: T) -> (f64, T) {
    let left = dur - t;
    let whole =
        if T::RECORDS_BRANCHES { left.br_floor_div(ii) } else { (left.plain() / ii).floor() };
    let n = (whole + 1.0).max(0.0);
    (n, (t - dur + T::from_f64(n * ii)).guard_floor(0.0))
}

/// [`mode_infusion`] at steady state (interval `ii`), for any `dur` — including overlapping
/// pulses (`dur > ii`), where `N ≥ 1` pulses still infuse at phase `t` and the last to end did so
/// `e` ago ([`running_pulses`]; `N` is a locally-constant integer, seeded as a constant). The
/// geometric sums over the running and the ended pulses together are
///
/// `r_v·(N + (e^{−λe} − e^{−λt})/(1 − e^{−λ·II}))/λ`
///
/// at the cost of one pulse whatever `N` is (a search tries durations of 1e20 h, #3761). Through
/// `φ(x) = (1 − e^{−λx})/λ` the bracket neither cancels nor has a pole at small `λ·II`, where the
/// value itself grows as `r_v·dur/(λ·II)`; its subtraction loses no digits either: at least one
/// pulse always runs, so the bracket is at least a third of its terms' sum. `λ ≤ 0` has no steady
/// state and gives 0 ([`ss_factor`]).
pub fn mode_infusion_ss<T: PkNum>(lam: T, r_v: T, dur: T, ii: f64, t: T) -> T {
    use crate::sens::num::BranchCmp as B;
    if dur.br_cmp_c(B::Eq, f64::INFINITY) {
        // Endless pulses reach no steady state.
        return T::from_f64(f64::NAN);
    }
    let s = ss_factor(lam, ii);
    if dur.br_cmp_c(B::Gt, ii) {
        let (n, ended) = running_pulses(dur, ii, t);
        if n > 0.0 {
            let phi = |x: T| x * one_minus_exp_rel(lam * x);
            let whole = T::from_f64(n) * phi(T::from_f64(ii));
            return r_v * s * (whole + phi(t) - phi(ended));
        }
    }
    let infused = r_v * dur * one_minus_exp_rel(lam * dur);
    if t.br_cmp(B::Le, dur) {
        // Past pulses (n ≥ 1) are always "after-infusion".
        let past = infused * (-(lam * (t + (T::from_f64(ii) - dur)))).exp() * s;
        r_v * t * one_minus_exp_rel(lam * t) + past
    } else {
        infused * (-(lam * (t - dur))).exp() * s
    }
}

/// Concentration contribution of a single dose at elapsed time `t` since the
/// dose, dispatching bolus / infusion / oral and their steady-state variants —
/// the generic counterpart to [`crate::pk::one_cpt_predict`]. `oral` selects the
/// absorption route (the PK model is per-subject-static, so this is a flag, not
/// per-dose). `cl`/`v`/`ka`/`f_bio` are the seeded PK params.
///
/// Bioavailability `F` follows the same `route_f_scale` rule as the production
/// predictor ([`crate::pk::predict_concentration`]): the oral-depot bolus form
/// bakes `F` in (so it takes the `1.0` branch), while IV bolus and every infusion
/// (which bypass the depot even on oral models) use an `F`-agnostic closed form
/// and get `F` by post-multiplying the linear-in-dose result — seeded through
/// `f_bio` so `∂C/∂F` is exact (#327).
pub fn one_cpt_conc_g<T: PkNum>(
    dose: &DoseEvent, t: T, cl: T, v: T, ka: T, f_bio: T, oral: bool,
) -> T {
    // The shared #2104 rule decides an arrived dose before `F` scales it, as
    // `pk::single_dose_concentration` does: a degenerate `CL`/`V` drops the dose (0 even
    // when `F` is `NaN` or infinite, which the post-multiply below would turn `NaN`), a
    // `NaN` one serves `NaN`. Before arrival the leaf kernels read 0.
    if t.br_cmp_c(crate::sens::num::BranchCmp::Ge, 0.0) {
        if let Some(c) = crate::sens::propagate::dose_override_g(cl, v) {
            return c;
        }
    }
    let oral_bolus = oral && !dose.is_infusion();
    let raw = if dose.ss && dose.ii > 0.0 {
        if dose.is_infusion() {
            one_cpt_infusion_ss_g(dose.rate, dose.duration, dose.amt, t, dose.ii, cl, v)
        } else if oral {
            one_cpt_oral_ss_g(dose.amt, t, dose.ii, cl, v, ka, f_bio)
        } else {
            one_cpt_iv_bolus_ss_g(dose.amt, t, dose.ii, cl, v)
        }
    } else if dose.is_infusion() {
        one_cpt_infusion_g(dose.rate, dose.duration, dose.amt, t, cl, v)
    } else if oral {
        one_cpt_oral_g(dose.amt, t, cl, v, ka, f_bio)
    } else {
        one_cpt_iv_bolus_g(dose.amt, t, cl, v)
    };
    if oral_bolus {
        raw // `F` already baked into the oral-depot form
    } else {
        raw * f_bio // IV bolus / infusion: linear in dose, scale by `F`
    }
}

/// Transit-absorption counterpart to [`one_cpt_conc_g`] for the analytic
/// `one_cpt_transit` model (#386). Transit rejects infusion and SS doses at parse,
/// so only the absorbed-bolus route exists — a thin wrapper over
/// [`one_cpt_transit_amt_g`] with `F` baked into the kernel (no post-multiply, the
/// `oral_bolus` branch of [`one_cpt_conc_g`]). Generic over [`PkNum`] so prediction
/// (`T = f64`) and the `Dual2` sensitivity share one definition.
pub fn one_cpt_transit_conc_g<T: PkNum>(
    dose: &DoseEvent, t: T, cl: T, v: T, n: T, mtt: T, f_bio: T,
) -> T {
    one_cpt_transit_amt_g(T::from_f64(dose.amt), t, cl, v, n, mtt, f_bio)
}

/// Inverse-Gaussian counterpart to [`one_cpt_conc_g`] for the analytic `one_cpt_ig`
/// model (#790), used by the analytic gradient path — a thin `DoseEvent` wrapper over
/// [`one_cpt_ig_amt_g`] with `F` baked into the kernel. Generic over [`PkNum`] so
/// prediction (`T = f64`) and the `Dual2` sensitivity share one definition.
pub fn one_cpt_ig_conc_g<T: PkNum>(
    dose: &DoseEvent, t: T, cl: T, v: T, mat: T, cv2: T, f_bio: T,
) -> T {
    one_cpt_ig_amt_g(T::from_f64(dose.amt), t, cl, v, mat, cv2, f_bio)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::sens::dual2::Dual2;

    // ── Sensitivity extraction (seed the active PK params as Dual2 variables) ─────

    /// `(f, ∂f/∂[CL,V], ∂²f/∂[CL,V]²)` for the IV bolus.
    fn iv_bolus_sens(amt: f64, t: f64, cl: f64, v: f64) -> (f64, [f64; 2], [[f64; 2]; 2]) {
        let f = one_cpt_iv_bolus_g::<Dual2<2>>(
            amt,
            Dual2::constant(t),
            Dual2::var(cl, 0),
            Dual2::var(v, 1),
        );
        (f.value, f.grad, f.hess)
    }

    /// `(f, ∂f/∂[CL,V,KA,F], ∂²f/∂[CL,V,KA,F]²)` for oral.
    fn oral_sens(
        amt: f64, t: f64, cl: f64, v: f64, ka: f64, f_bio: f64,
    ) -> (f64, [f64; 4], [[f64; 4]; 4]) {
        let f = one_cpt_oral_g::<Dual2<4>>(
            amt,
            Dual2::constant(t),
            Dual2::var(cl, 0),
            Dual2::var(v, 1),
            Dual2::var(ka, 2),
            Dual2::var(f_bio, 3),
        );
        (f.value, f.grad, f.hess)
    }

    /// Independent hand-derived IV-bolus derivatives, used only to cross-check the
    /// dual path in tests (`k=CL/V`, `f=(D/V)e^{−kt}`).
    fn iv_bolus_hardcoded(amt: f64, t: f64, cl: f64, v: f64) -> (f64, [f64; 2], [[f64; 2]; 2]) {
        if t < 0.0 || v <= 0.0 || cl <= 0.0 {
            return (0.0, [0.0; 2], [[0.0; 2]; 2]);
        }
        let k = cl / v;
        let f = (amt / v) * (-k * t).exp();
        let v2 = v * v;
        let grad = [f * (-t / v), f * (k * t - 1.0) / v];
        let hess = [
            [f * t * t / v2, f * t * (2.0 - k * t) / v2],
            [f * t * (2.0 - k * t) / v2, f * (k * k * t * t - 4.0 * k * t + 2.0) / v2],
        ];
        (f, grad, hess)
    }

    /// Central FD grad + 4-point Hessian of an `N`-arg value closure.
    fn fd<const N: usize>(p: [f64; N], val: impl Fn([f64; N]) -> f64) -> ([f64; N], [[f64; N]; N]) {
        let h: [f64; N] = std::array::from_fn(|i| 1e-5 * (1.0 + p[i].abs()));
        let bump = |d: [f64; N]| {
            let mut q = p;
            for i in 0..N {
                q[i] += d[i];
            }
            val(q)
        };
        let mut g = [0.0; N];
        let mut hh = [[0.0; N]; N];
        for i in 0..N {
            let mut u = [0.0; N];
            u[i] = h[i];
            let mut dn = [0.0; N];
            dn[i] = -h[i];
            g[i] = (bump(u) - bump(dn)) / (2.0 * h[i]);
        }
        for i in 0..N {
            for j in 0..N {
                let mut pp = [0.0; N];
                pp[i] += h[i];
                pp[j] += h[j];
                let mut pm = [0.0; N];
                pm[i] += h[i];
                pm[j] -= h[j];
                let mut mp = [0.0; N];
                mp[i] -= h[i];
                mp[j] += h[j];
                let mut mm = [0.0; N];
                mm[i] -= h[i];
                mm[j] -= h[j];
                hh[i][j] = (bump(pp) - bump(pm) - bump(mp) + bump(mm)) / (4.0 * h[i] * h[j]);
            }
        }
        (g, hh)
    }

    #[test]
    fn iv_bolus_dual_matches_hardcoded_and_fd() {
        for &(amt, t, cl, v) in &[(100.0, 0.5, 3.0, 30.0), (50.0, 9.0, 5.0, 40.0)] {
            let (fd_v, gd, hd) = iv_bolus_sens(amt, t, cl, v);
            let (fh, gh, hh) = iv_bolus_hardcoded(amt, t, cl, v);
            approx::assert_relative_eq!(fd_v, fh, max_relative = 1e-12);
            for i in 0..2 {
                approx::assert_relative_eq!(gd[i], gh[i], max_relative = 1e-10);
                for j in 0..2 {
                    approx::assert_relative_eq!(hd[i][j], hh[i][j], max_relative = 1e-10);
                }
            }
        }
    }

    #[test]
    fn oral_dual_matches_fd() {
        let (amt, t, cl, v, ka, fb) = (100.0, 2.0, 1.2, 12.0, 0.8, 0.9);
        let (_, gd, hd) = oral_sens(amt, t, cl, v, ka, fb);
        let (gfd, hfd) =
            fd([cl, v, ka, fb], |p| one_cpt_oral_g::<f64>(amt, t, p[0], p[1], p[2], p[3]));
        for i in 0..4 {
            approx::assert_relative_eq!(gd[i], gfd[i], max_relative = 1e-4, epsilon = 1e-9);
            // `epsilon` is the FD Hessian's own noise floor, `ε·|f|/h² ≈ 2e-6` at `h ≈ 2e-5`
            // (6.2e-7 measured on the exactly-zero `∂²f/∂F²`); the mpmath reference
            // (`closed_form_reference_tests`) pins the Hessian to 1e-11.
            for j in 0..4 {
                approx::assert_relative_eq!(
                    hd[i][j],
                    hfd[i][j],
                    max_relative = 3e-3,
                    epsilon = 5e-6
                );
            }
        }
    }

    /// The analytic `one_cpt_transit_amt_g` wrapper (#386) seeds the *model*
    /// parameters CL, V, N, MTT, F as dual axes and packs them into `convolve_1cpt`
    /// (`ke = CL/V`, `KTR = (N+1)/MTT`, scale `F·amt/V`). #606 FD-checks the
    /// `convolve_1cpt` kernel directly, but in terms of `ke` / `F·Dose/V` — so a
    /// `CL/V → ke` slip or an `N`/`MTT` packing swap in *this* wrapper would not
    /// show up there. This is the exact sensitivity the FOCEI provider seeds for an
    /// estimable transit fit, so check `∂f/∂{CL,V,N,MTT,F}` (and the Hessian)
    /// against a central difference of the f64 form. Guards the headline
    /// "continuous (estimable) N" against a silent gradient regression.
    #[test]
    fn transit_amt_dual_matches_fd() {
        // ke = CL/V = 0.10 well below KTR = (N+1)/MTT = 4/1.5 ≈ 2.67 (valid regime).
        let (amt, t, cl, v, n, mtt, fb) = (100.0, 2.0, 1.2, 12.0, 3.0, 1.5, 0.9);
        let d = one_cpt_transit_amt_g::<Dual2<5>>(
            Dual2::constant(amt),
            Dual2::constant(t),
            Dual2::var(cl, 0),
            Dual2::var(v, 1),
            Dual2::var(n, 2),
            Dual2::var(mtt, 3),
            Dual2::var(fb, 4),
        );
        let (gfd, hfd) = fd([cl, v, n, mtt, fb], |p| {
            one_cpt_transit_amt_g::<f64>(amt, t, p[0], p[1], p[2], p[3], p[4])
        });
        // A real (positive, finite) concentration, so the gradient check is non-trivial.
        assert!(d.value > 0.0 && d.value.is_finite(), "value = {}", d.value);
        // First order is the load-bearing check (these are the exact ∂C/∂{CL,V,N,MTT,F}
        // the estimator seeds); assert it tightly.
        for (g, gf) in d.grad.iter().zip(&gfd) {
            approx::assert_relative_eq!(*g, *gf, max_relative = 2e-4, epsilon = 1e-9);
        }
        // Second order as a sanity check on the wrapper composition. `C` is exactly
        // linear in `F`, so `∂²C/∂F²` is a structural 0 against which the FD reference
        // is pure rounding noise — an absolute floor (not just a relative bound)
        // keeps that term, and any other near-zero entry, from flaking. The exact
        // kernel Hessian is FD-validated in #606's `convolve_1cpt_dual_gradients_match_fd`.
        for (hrow, hfrow) in d.hess.iter().zip(&hfd) {
            for (h, hf) in hrow.iter().zip(hfrow) {
                approx::assert_relative_eq!(*h, *hf, max_relative = 5e-3, epsilon = 1e-4);
            }
        }
    }

    /// Invalid params return `0.0` (the sibling closed forms' invalid-parameter convention):
    /// bad `n`/`mtt`. The flip-flop `ke = CL/V ≥ KTR = (n+1)/mtt` is served, not clamped
    /// (#3258): dies when the `!(ke < KTR) → 0` clamp is restored.
    #[test]
    fn one_cpt_transit_amt_guards_return_zero() {
        let z = 0.0_f64;
        // n < 0 → invalid-param guard
        assert_eq!(one_cpt_transit_g::<f64>(100.0, 1.0, 1.0, 10.0, -0.5, 1.5, 1.0), z);
        // mtt = 0 → invalid-param guard
        assert_eq!(one_cpt_transit_g::<f64>(100.0, 1.0, 1.0, 10.0, 3.0, 0.0, 1.0), z);
        // ke = CL/V = 3.0 ≥ KTR = (3+1)/1.5 ≈ 2.67: flip-flop, served.
        let ff = one_cpt_transit_g::<f64>(100.0, 1.0, 30.0, 10.0, 3.0, 1.5, 1.0);
        assert!(ff > 0.0 && ff.is_finite(), "flip-flop is served: {ff}");
    }

    /// #2134: a `NaN` `CL`, `V` or kernel parameter is served as `NaN` by the static
    /// transit and IG closed forms, on `f64` and on `Dual2`, where both used to return 0
    /// through the flip-flop guard. `CL = V = ∞` (`ke = ∞/∞`, the transient #386 guarded
    /// against) is served the same `NaN` and does not reach `mgf`'s `debug_assert`. A
    /// finite flip-flop still reads 0 for IG (transit serves it, #3258), so the straddle is in
    /// this test.
    ///
    /// Mutations (run): restore `return T::from_f64(0.0)` for the `NaN` arm in either
    /// closed form → that kernel's rows die; return a bare `T::from_f64(f64::NAN)` (zero
    /// derivatives) → the `Dual2` rows die.
    #[test]
    fn transit_and_ig_serve_a_nan_parameter_as_nan_not_zero() {
        let nan = f64::NAN;
        let (cl, v) = (1.0, 10.0);
        // transit (n, mtt) = (3, 1.5): KTR ≈ 2.67 > ke = 0.1. IG (mat, cv2) = (2, 0.5):
        // abscissa 0.5 > ke.
        let transit = |cl: f64, v: f64, a: f64, b: f64| {
            one_cpt_transit_g::<f64>(100.0, 1.0, cl, v, a, b, 1.0)
        };
        let ig =
            |cl: f64, v: f64, a: f64, b: f64| one_cpt_ig_g::<f64>(100.0, 1.0, cl, v, a, b, 1.0);
        for (kernel, f, a, b) in [
            ("transit", &transit as &dyn Fn(f64, f64, f64, f64) -> f64, 3.0, 1.5),
            ("ig", &ig, 2.0, 0.5),
        ] {
            assert!(f(cl, v, a, b) > 0.0, "{kernel}: the valid control");
            // A finite flip-flop: IG clamps it to 0, transit serves it (#3258).
            let ff = f(30.0, 10.0, a, b);
            assert_eq!(ff == 0.0, kernel == "ig", "{kernel}: a finite flip-flop reads {ff}");
            for (label, p) in [
                ("CL", (nan, v, a, b)),
                ("V", (cl, nan, a, b)),
                ("kernel a", (cl, v, nan, b)),
                ("kernel b", (cl, v, a, nan)),
                ("CL = V = inf", (f64::INFINITY, f64::INFINITY, a, b)),
                // A NaN wins over a finite non-physical parameter (#2134 review).
                ("CL = NaN, V < 0", (nan, -v, a, b)),
                ("CL < 0, kernel a = NaN", (-cl, v, nan, b)),
                ("V = 0, kernel b = NaN", (cl, 0.0, a, nan)),
            ] {
                let r = f(p.0, p.1, p.2, p.3);
                assert!(r.is_nan(), "{kernel}, {label}: must be NaN, not {r}");
            }
        }
        let d = one_cpt_transit_g::<Dual2<2>>(
            100.0,
            Dual2::constant(1.0),
            Dual2::var(nan, 0),
            Dual2::var(v, 1),
            Dual2::constant(3.0),
            Dual2::constant(1.5),
            Dual2::constant(1.0),
        );
        // The jet is `NaN` too, or a finite `∂f/∂η` lets FOCEI's `H̃` factor and the
        // subject's `NaN` objective escape the `1e20` repel (measured on the CLI).
        assert!(
            d.value.is_nan() && d.grad.iter().chain(d.hess.iter().flatten()).all(|g| g.is_nan()),
            "transit Dual2 must be NaN in every component: {d:?}"
        );
        let d = one_cpt_ig_g::<Dual2<2>>(
            100.0,
            Dual2::constant(1.0),
            Dual2::var(nan, 0),
            Dual2::var(v, 1),
            Dual2::constant(2.0),
            Dual2::constant(0.5),
            Dual2::constant(1.0),
        );
        // The jet is `NaN` too, or a finite `∂f/∂η` lets FOCEI's `H̃` factor and the
        // subject's `NaN` objective escape the `1e20` repel (measured on the CLI).
        assert!(
            d.value.is_nan() && d.grad.iter().chain(d.hess.iter().flatten()).all(|g| g.is_nan()),
            "IG Dual2 must be NaN in every component: {d:?}"
        );
    }

    /// Force the full `f+grad+hess` of an IV-bolus sensitivity at dual width `N`
    /// (seed CL@0, V@1; the other N−2 dims stay zero but still cost O(N²) work).
    /// Returns a reduction over every component so nothing is optimised away.
    fn iv_bolus_width<const N: usize>(amt: f64, t: f64, cl: f64, v: f64) -> f64 {
        let f = one_cpt_iv_bolus_g::<Dual2<N>>(
            amt,
            Dual2::constant(t),
            Dual2::var(cl, 0),
            Dual2::var(v, 1),
        );
        let mut s = f.value;
        for i in 0..N {
            s += f.grad[i];
            for j in 0..N {
                s += f.hess[i][j];
            }
        }
        s
    }

    /// Same for 1-cpt oral (seed CL@0, V@1, KA@2, F@3).
    fn oral_width<const N: usize>(amt: f64, t: f64, cl: f64, v: f64, ka: f64, fb: f64) -> f64 {
        let f = one_cpt_oral_g::<Dual2<N>>(
            amt,
            Dual2::constant(t),
            Dual2::var(cl, 0),
            Dual2::var(v, 1),
            Dual2::var(ka, 2),
            Dual2::var(fb, 3),
        );
        let mut s = f.value;
        for i in 0..N {
            s += f.grad[i];
            for j in 0..N {
                s += f.hess[i][j];
            }
        }
        s
    }

    /// Reduction over the explicit (Option-B) IV-bolus f+grad+hess, parity with
    /// `iv_bolus_width` (sum value + 2 grad + 4 hess entries).
    fn iv_bolus_explicit_reduce(amt: f64, t: f64, cl: f64, v: f64) -> f64 {
        let (f, g, h) = iv_bolus_hardcoded(amt, t, cl, v);
        f + g[0] + g[1] + h[0][0] + h[0][1] + h[1][0] + h[1][1]
    }

    /// Option B (explicit closed-form derivatives) vs `Dual2<N>` forward-mode, for
    /// the per-observation `f + ∂f/∂pk + ∂²f/∂pk²` kernel. Shows (a) the explicit
    /// path vs the minimal-width dual, and (b) the O(N²) penalty the provider pays
    /// by seeding `Dual2<8>` for every model regardless of active parameter count.
    #[test]
    #[ignore = "bench: run with -- --ignored --nocapture"]
    fn option_b_vs_dual2_widths() {
        use std::time::Instant;
        let n = 20_000_000u64;
        let (amt, cl, v, ka, fb) = (100.0, 1.2, 12.0, 0.8, 0.9);
        let time_it = |label: &str, f: &dyn Fn(f64) -> f64| {
            let t0 = Instant::now();
            let mut acc = 0.0;
            for i in 0..n {
                let t = (i % 24) as f64 * 0.5;
                acc += f(t);
            }
            let ns = t0.elapsed().as_nanos() as f64 / n as f64;
            std::hint::black_box(acc);
            eprintln!("  {label:<34} {ns:6.2} ns/eval");
            ns
        };

        eprintln!("IV bolus (2 active params: CL, V) — f + grad + hess:");
        let exp = time_it("Option B (explicit f64)", &|t| iv_bolus_explicit_reduce(amt, t, cl, v));
        let d2 = time_it("Dual2<2> (minimal width)", &|t| iv_bolus_width::<2>(amt, t, cl, v));
        let _d4 = time_it("Dual2<4>", &|t| iv_bolus_width::<4>(amt, t, cl, v));
        let d8 = time_it("Dual2<8> (provider width)", &|t| iv_bolus_width::<8>(amt, t, cl, v));
        eprintln!(
            "  → explicit is {:.1}x faster than Dual2<2>, {:.1}x faster than Dual2<8>",
            d2 / exp,
            d8 / exp
        );
        eprintln!("  → Dual2<8> is {:.1}x slower than Dual2<2> (O(N^2) width penalty)\n", d8 / d2);

        eprintln!("1-cpt oral (3-4 active params: CL, V, KA[, F]) — f + grad + hess:");
        let o4 = time_it("Dual2<4> (minimal width)", &|t| oral_width::<4>(amt, t, cl, v, ka, fb));
        let o8 = time_it("Dual2<8> (provider width)", &|t| oral_width::<8>(amt, t, cl, v, ka, fb));
        eprintln!(
            "  → Dual2<8> is {:.1}x slower than Dual2<4> for oral (provider over-seeds)\n",
            o8 / o4
        );
    }

    /// `mode_infusion_ss` at unit rate on `Dual2` over `(λ, dur, t)`, as value, gradient and upper
    /// Hessian triangle.
    fn ss_infusion_jet(lam: f64, dur: f64, ii: f64, t: f64) -> [f64; 10] {
        let x = [Dual2::<3>::var(lam, 0), Dual2::var(dur, 1), Dual2::var(t, 2)];
        flat(mode_infusion_ss(x[0], Dual2::constant(1.0), x[1], ii, x[2]))
    }

    fn flat(f: Dual2<3>) -> [f64; 10] {
        let ([a, b, c], h) = (f.grad, f.hess);
        [f.value, a, b, c, h[0][0], h[0][1], h[0][2], h[1][1], h[1][2], h[2][2]]
    }

    /// The largest gap between two such jets, each entry relative to `scale`: the value over the
    /// powers of the times the entry differentiates by, and no less than the entry itself.
    fn worst_gap(got: [f64; 10], want: [f64; 10], lam: f64, dur: f64, ii: f64) -> f64 {
        let v = want[0];
        // One interval's share of the train is what `dur` and `t` move.
        let u = (1.0 / lam).min(v);
        let scale = [
            v,
            v / lam,
            u / ii,
            u / ii,
            v / lam / lam,
            u / ii / lam,
            u / ii / lam,
            u * lam / ii,
            u * lam / ii,
            u * lam / ii,
        ];
        let mut worst = 0.0;
        for i in 0..10 {
            let gap = (got[i] - want[i]).abs() / scale[i].max(want[i].abs());
            assert!(gap.is_finite(), "entry {i} at λ {lam} dur {dur}: {} vs {}", got[i], want[i]);
            if gap > worst {
                worst = gap;
            }
        }
        worst
    }

    /// Overlapping steady-state pulses against mpmath (80 digits): the running pulses summed one
    /// by one and the ended train as its geometric series, at `II = 12` and unit rate, with first
    /// and second derivatives by differences at that precision. `λ·II` from 1e-9, where the plain
    /// `N + (…)/(1 − e^{−λ·II})` loses its digits, to 900, where `e^{λ·II}` overflows.
    /// `(λ, dur, t, N, [f, f_λ, f_d, f_t, f_λλ, f_λd, f_λt, f_dd, f_dt, f_tt])`.
    #[test]
    #[rustfmt::skip]
    fn overlapping_ss_infusion_matches_the_high_precision_reference() {
        let cases: [(f64, f64, f64, f64, [f64; 10]); 14] = [
        (8.333333333333334e-11, 30.0, 5.0, 3.0, [30000000000.999996, -3.5999999999999993e+20, 999999999.5833333, 0.49999999991666666, 8.639999999999997e+30, -1.1999999999999998e+19, -1.0000000002083334, 0.08333333329861112, -0.08333333329861112, -4.1666666659722225e-11]),
        (8.333333333333334e-11, 3600.5, 0.25, 301.0, [3600499999999.9995, -4.3205999999999994e+22, 999999999.5208333, 0.9583333333333334, 1.0369439999999997e+33, -1.1999999999999998e+19, -7.819733796296298e-11, 0.08333333329340278, -0.08333333329340278, -7.986111111111112e-11]),
        (8.333333333333334e-06, 13.0, 1.5, 1.0, [130000.41667120943, -15599999999.454872, 10000.458339670107, -0.08333680559341199, 3743999999999998.0, -1199999999.2395906, -0.41667575215928365, 0.08333715283058424, -0.08333715283058424, 6.944733799451e-07]),
        (8.333333333333334e-06, 600.25, 11.0, 50.0, [6002499.898438522, -720299999999.8773, 9999.604170334262, -0.020832486987681566, 1.7287199999999997e+17, -1199999999.559881, 0.10156045640945825, 0.08333003475278553, -0.08333003475278553, 1.7360405823067973e-07]),
        (0.0025, 12.5, 0.25, 2.0, [416.6678396080654, -166666.19750504344, 32.85636210622903, 0.9583304009798366, 133333333.31541032, -13332.454600680567, -0.002345845456725295, 0.08214090526557256, -0.08214090526557256, -0.0023958260024495915]),
        (0.0025, 12.5, 0.75, 1.0, [416.8967835637751, -166666.287131772, 33.81469250720886, -0.04224195890943776, 133333332.88183728, -13332.456946526025, -0.23106573434506794, 0.08453673126802215, -0.08453673126802215, 0.00010560489727359439]),
        (0.09999999999999999, 20.0, 3.0, 2.0, [16.504995793486145, -164.91304463503903, 0.7106199064982825, 0.34950042065138553, 3332.717181054952, -8.649774317929534, -0.01369132998224565, 0.07106199064982824, -0.07106199064982824, -0.03495004206513855]),
        (0.09999999999999999, 1000.0, 7.0, 83.0, [833.495004206514, -8335.086955364963, 1.060120327149668, -0.34950042065138553, 166667.2828189451, -8.66346564791178, 0.01369132998224565, 0.1060120327149668, -0.1060120327149668, 0.03495004206513855]),
        (0.09999999999999999, 3600.5, 11.9, 300.0, [3000.223205903779, -30003.75433889959, 0.45766510133159044, -0.0223205903778807, 600082.9773721815, -7.584496140755205, 0.15222798617989008, 0.045766510133159036, -0.045766510133159036, 0.00223205903778807]),
        (3.3333333333333335, 12.001, 0.0005, 2.0, [0.3004995835647184, -0.09000012486119786, 4.255440749488498e-18, 0.9983347214509387, 0.054000000041614614, -5.106316127348724e-17, -0.0004991673607254691, 1.4184802498294996e-17, -1.4184802498294996e-17, -3.3277824048364626]),
        (3.3333333333333335, 50.0, 11.75, 4.0, [1.2000000000000022, -0.3600000000000231, 7.681204685202084e-15, -7.671429324484686e-15, 0.2160000000002325, -7.489174568072032e-14, 7.477688519229089e-14, 2.5604015617340282e-14, -2.5604015617340282e-14, 2.557143108161562e-14]),
        (75.0, 30.0, 5.0, 3.0, [0.04, -0.0005333333333333334, 0.0, 0.0, 1.4222222222222222e-05, 0.0, 0.0, 0.0, 0.0, -1.034261955190604e-161]),
        (75.0, 30.0, 7.0, 2.0, [0.02666666666666667, -0.00035555555555555557, 2.6786369618080778e-33, -2.6786369618080778e-33, 9.481481481481481e-06, -2.6786369618080778e-33, 2.6786369618080778e-33, 2.0089777213560585e-31, -2.0089777213560585e-31, 2.0089777213560585e-31]),
            // No pulse running and `dur > II`: the ended train alone, `λ·t = 40` after its last.
            (0.09999999999999999, 36.5, 400.0, 0.0, [2.2782532670584403e-15, -8.604920710684362e-13, 2.339047758571121e-16, -2.2782532670584401e-16, 3.253532916932426e-10, -8.623417734223861e-14, 8.377095383978516e-14, 2.339047758571121e-17, -2.339047758571121e-17, 2.2782532670584398e-17]),
        ];
        let mut worst = 0.0;
        for (lam, dur, t, n, want) in cases {
            assert_eq!(running_pulses(dur, 12.0, t).0, n, "dur {dur} t {t}");
            let gap = worst_gap(ss_infusion_jet(lam, dur, 12.0, t), want, lam, dur, 12.0);
            eprintln!("λ {lam:e} dur {dur} t {t}: relative error {gap:e}");
            if gap > worst { worst = gap; }
        }
        // Measured 8.2e-15 (a second derivative by `t`; values 4.5e-16).
        assert!(worst < 5e-14, "worst relative error {worst:e}");
    }

    /// The closed form against the pulse-by-pulse sum it replaced (#3761), with first and second
    /// derivatives, for 1 to 300 running pulses. The times are exact in binary, so neither side
    /// rounds `t + n·II`.
    #[test]
    fn overlapping_ss_infusion_equals_the_pulse_by_pulse_sum() {
        type D = Dual2<3>;
        let (ii, mut worst, mut counts) = (12.0, 0.0, std::collections::BTreeSet::new());
        for lam in [1e-3, 0.1, 2.0] {
            for m in 1..=300 {
                for (r, t) in [(0.5, 0.25), (0.5, 7.0), (11.0, 7.0), (11.0, 11.75)] {
                    let dur = f64::from(m) * ii + r;
                    let x = [D::var(lam, 0), D::var(dur, 1), D::var(t, 2)];
                    let n = running_pulses(dur, ii, t).0;
                    counts.insert(n as usize);
                    let one = D::constant(1.0);
                    let running = (0..n as usize).fold(D::constant(0.0), |acc, j| {
                        acc + mode_infusion(x[0], one, x[1], x[2] + D::constant(j as f64 * ii))
                    });
                    let ended = mode_infusion(x[0], one, x[1], x[2] + D::constant(n * ii));
                    let want = flat(running + ended * ss_factor(x[0], ii));
                    let gap = worst_gap(ss_infusion_jet(lam, dur, ii, t), want, lam, dur, ii);
                    if gap > worst {
                        worst = gap;
                    }
                }
            }
        }
        assert!((1..=300).all(|n| counts.contains(&n)), "{counts:?}");
        eprintln!("closed form vs pulse-by-pulse sum: worst relative gap {worst:e}");
        // Measured 1.6e-15.
        assert!(worst < 2e-14, "worst relative gap {worst:e}");
    }

    /// Durations an inner search steps to (2.7e20 h was logged) cost what one pulse does, and
    /// read the train's mean `dur/(λ·II)`, whose phase no longer shows; an endless one, or one
    /// that is no number, reads `NaN`. The reading runs on its own thread, so the pulse-by-pulse
    /// sum fails here at the limit instead of holding the suite (#3761). Mutation: drop the floor
    /// in `running_pulses` -> 6e-4 off at λ = 0.001 and dur 2.8265625e20, where the elapsed
    /// time rounds to -32768 h.
    #[test]
    fn a_huge_ss_infusion_duration_is_read_at_once() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for dur in [1e12, 1e15, 4.7e17, 2.7e20, 2.8265625e20, 1.7031250000000002e25, 1e100] {
                for t in [0.0, 0.5, 11.9] {
                    for lam in [1e-3, 0.1, 5.0] {
                        let _ = tx.send((dur, lam, t, ss_infusion_jet(lam, dur, 12.0, t)));
                    }
                }
            }
        });
        for _ in 0..7 * 3 * 3 {
            let (dur, lam, t, got) = rx
                .recv_timeout(std::time::Duration::from_secs(20))
                .expect("a steady-state infusion that long is still being summed");
            let mean = dur / (lam * 12.0);
            // Measured 7.0e-12, at 1e12 h: what is left of the phase, one pulse in 1e11.
            assert!((got[0] / mean - 1.0).abs() < 1e-10, "dur {dur} λ {lam} t {t}: {got:?}");
            assert!(got.iter().all(|x| x.is_finite()), "dur {dur} λ {lam} t {t}: {got:?}");
        }
        for dur in [f64::INFINITY, f64::NAN] {
            assert!(mode_infusion_ss(0.1, 1.0, dur, 12.0, 0.5).is_nan(), "dur {dur}");
        }
    }

    /// Coverage + correctness for the `one_cpt_conc_g` dispatcher across every
    /// dose kind (bolus / infusion / oral and their SS variants, with `F`). This
    /// path is reached only via the `Dual2` provider — the f64 production walk
    /// dispatches through `single_dose_concentration`, not `conc_g` — so it is
    /// otherwise uncovered. Checks the `Dual2` value/grad against the f64 value
    /// and FD of the same f64 dispatcher (also exercises the `F` post-multiply).
    #[test]
    fn conc_g_all_dose_kinds_match_f64_and_fd() {
        let (cl, v, ka, fb) = (1.2, 12.0, 1.5, 0.8);
        let t = 2.0;
        let mk = |rate: f64, ss: bool, ii: f64| DoseEvent::new(0.0, 100.0, 1, rate, ss, ii);
        let cases: [(DoseEvent, bool); 6] = [
            (mk(0.0, false, 0.0), false),  // IV bolus
            (mk(50.0, false, 0.0), false), // IV infusion (dur = amt/rate = 2)
            (mk(0.0, false, 0.0), true),   // oral bolus
            (mk(0.0, true, 12.0), false),  // SS IV bolus
            (mk(0.0, true, 12.0), true),   // SS oral
            (mk(50.0, true, 24.0), false), // SS infusion (dur 2 < II)
        ];
        for (dose, oral) in &cases {
            let v64 = one_cpt_conc_g::<f64>(dose, t, cl, v, ka, fb, *oral);
            let d = one_cpt_conc_g::<Dual2<4>>(
                dose,
                Dual2::constant(t),
                Dual2::var(cl, 0),
                Dual2::var(v, 1),
                Dual2::var(ka, 2),
                Dual2::var(fb, 3),
                *oral,
            );
            assert!(
                (d.value - v64).abs() <= 1e-9 * (1.0 + v64.abs()),
                "value {} vs f64 {v64} for {dose:?}",
                d.value
            );
            let (g, _) = fd([cl, v, ka, fb], |p| {
                one_cpt_conc_g::<f64>(dose, t, p[0], p[1], p[2], p[3], *oral)
            });
            for k in 0..4 {
                assert!(
                    (d.grad[k] - g[k]).abs() <= 1e-4 * (1.0 + g[k].abs()),
                    "grad[{k}] {} vs FD {} for {dose:?}",
                    d.grad[k],
                    g[k]
                );
            }
        }
    }

    /// Overhead of value + gradient + Hessian (`Dual2`) vs the bare `f64` value.
    #[test]
    #[ignore = "bench: run with -- --ignored --nocapture"]
    fn dual2_overhead() {
        use std::time::Instant;
        let n = 5_000_000u64;
        let (amt, cl, v, ka, fb) = (100.0, 1.2, 12.0, 0.8, 0.9);

        let t0 = Instant::now();
        let mut a = 0.0;
        for i in 0..n {
            let t = (i % 24) as f64 * 0.5;
            a += one_cpt_oral_g::<f64>(amt, t, cl, v, ka, fb);
        }
        let f64_ns = t0.elapsed().as_nanos() as f64 / n as f64;

        let t1 = Instant::now();
        let mut b = 0.0;
        for i in 0..n {
            let t = (i % 24) as f64 * 0.5;
            let (f, _, _) = oral_sens(amt, t, cl, v, ka, fb);
            b += f;
        }
        let dual_ns = t1.elapsed().as_nanos() as f64 / n as f64;

        eprintln!(
            "1-cpt oral (4 params): f64 value = {f64_ns:.1} ns; Dual2<4> value+grad+hess = {dual_ns:.1} ns; overhead = {:.1}x",
            dual_ns / f64_ns
        );
        std::hint::black_box((a, b));
    }
}
