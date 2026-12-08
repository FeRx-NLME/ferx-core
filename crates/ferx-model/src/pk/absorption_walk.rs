//! Exact event-driven walk for the closed-form **transit** and **inverse-Gaussian**
//! absorption models under IOV and time-varying covariates (#1560).
//!
//! The static closed form (`one_cpt_transit_amt_g`, `convolve_1cpt`, …) superposes each
//! dose over its whole history at one parameter set, so it cannot carry drug across a
//! record where the disposition changes (#104). Until #1560 every such subject was rerouted
//! to the model's `transit()` / `igd()` ODE twin (#719). This walk serves them analytically
//! instead, by splitting the model at each record:
//!
//! * **Absorption** is fixed at the dose record (#1569): each dose keeps the `n`/`mtt`
//!   (`mat`/`cv2`), `F` and lagtime of its own record, exactly as the twin and the NONMEM
//!   anchors (`nonmem_anchor/transit_iov_mtt`, `ig_iov_mat`) do.
//! * **Disposition** (`ke`, or `α, β, k12, k21`) is the governing record's, constant on each
//!   interval — the same record the other engines use
//!   ([`crate::dosing::governing_record_indices`]).
//!
//! So on an interval `[s0, s1]`, with `W_d(r)` the windowed tilting term
//! ([`windowed_tilted_term`]) of dose `d` over `[s0 − a_d, s1 − a_d]` (`a_d` its arrival):
//!
//! ```text
//! 1-cpt:  A_c(s1) = A_c(s0)·e^{−ke·Δ} + Σ_d F_d·D_d·W_d(ke)
//! 2-cpt:  (A_c, A_p)(s1) = expm(K·Δ)·(A_c, A_p)(s0)
//!                        + Σ_d F_d·D_d·[ cα·W_d(α) + cβ·W_d(β),  k12/(α−β)·(W_d(β) − W_d(α)) ]
//! ```
//!
//! with `cα = (α−k21)/(α−β)`, `cβ = (k21−β)/(α−β)`. Every term is exact; the walk is one
//! function over [`PkNum`], so `T = f64` is the prediction and `T = Dual2`/`Dual2` its
//! sensitivities (`crate::sens::provider`), with no second copy of the formula.
//!
//! ## Domain — the one owner of "walk or twin"
//!
//! IG's tilting factorisation needs every disposition rate below the MGF abscissa of every
//! dose still being evaluated: under fixed-at-dose absorption the condition is per
//! **(interval, open dose) pair** (`ke`, or `α`, `< 1/(2·MAT_d·CV²_d)`). Transit has no such
//! condition: its windowed term serves every rate (#3258). Both need distinct 2-cpt
//! eigenvalues and `Q > 0`. [`walk_domain`] is the only place that
//! decides it: the walk calls it before propagating, and every router calls it on the same
//! `f64` values before choosing between the walk and the twin, so the prediction and the
//! gradient cannot take different routes for one subject.

use crate::pk::analytical_absorption::{
    windowed_tilted_term, IgAbsorption, TiltedAbsorption, TransitAbsorption,
};
use crate::pk::event_driven::{is_record, EventKind, EventSchedule};
use crate::pk::readouts::{Readout, ReadoutCursor};
use crate::sens::num::BranchCmp::{Gt, Le, Lt};
use crate::sens::num::PkNum;
use crate::sens::propagate::{propagate_two_cpt_core_g, PkDual, TwoCptEigen};
use crate::types::{CompiledModel, PkModel, PkParams, Subject};

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Runs of [`closed_form_sens_walk_g`]'s transit/IG branch. The twin's ODE provider and
    /// the walk both return `Some`, so a route test reads this to know which one served.
    pub static ABSORPTION_SENS_WALK_RUNS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// One dose as the walk sees it: every attribute is the dose record's own (#1569).
#[derive(Clone, Copy, Debug)]
pub struct AbsDose<T: PkNum> {
    /// Arrival `t_dose + ALAG` — a dual when the lagtime is estimated.
    pub arrival: T,
    /// Bioavailable amount `F·AMT`.
    pub mass: T,
    /// Transit `n` / IG `MAT`.
    pub a: T,
    /// Transit `MTT` / IG `CV²`.
    pub b: T,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    Transit,
    Ig,
}

/// `(kernel, two_cpt)` for a closed-form absorption model, `None` for any other.
pub fn kernel_of(pk_model: PkModel) -> Option<(Kernel, bool)> {
    match pk_model {
        PkModel::OneCptTransit => Some((Kernel::Transit, false)),
        PkModel::TwoCptTransit => Some((Kernel::Transit, true)),
        PkModel::OneCptIg => Some((Kernel::Ig, false)),
        PkModel::TwoCptIg => Some((Kernel::Ig, true)),
        _ => None,
    }
}

/// True for the four closed-form absorption models this walk serves.
pub fn is_absorption_closed_form(pk_model: PkModel) -> bool {
    kernel_of(pk_model).is_some()
}

/// Which engine serves a subject the walk is eligible for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WalkDomain {
    /// Every (interval, open dose) pair is inside the tilting domain.
    Walk,
    /// Some pair is outside it — the flip-flop regime, confluent 2-cpt eigenvalues or
    /// `Q ≤ 0` — so the subject is served by the ODE twin, which is valid in both regimes.
    Twin,
    /// A non-physical parameter (`CL ≤ 0`, `V ≤ 0`, `n < 0`, `MTT ≤ 0`, …). The static
    /// closed form returns `0` there as a deliberate optimiser penalty, and so does the walk.
    /// A `NaN` is not in this arm: the walk serves it as `NaN` from the record it starts on
    /// and keeps the records before it (#2134), as every other engine does.
    Invalid,
}

/// A `NaN` in an interval's disposition (`CL`, `V`, and `V2` on a 2-cpt model). The walk
/// serves `NaN` from that interval on (#2134). A `NaN` `Q` is left to [`fastest_rate`],
/// whose `NaN` macro-rates send the subject to the twin, which serves the same `NaN`.
pub fn disposition_is_nan<T: PkNum>(two_cpt: bool, p: &PkDual<T>) -> bool {
    p.cl.br_is_nan() || p.v.br_is_nan() || (two_cpt && p.v2.br_is_nan())
}

/// A `NaN` in a dose's kernel parameters (`n`/`MTT`, `MAT`/`CV²`): the walk serves `NaN`
/// from the first interval that evaluates the dose (#2134).
pub fn kernel_is_nan<T: PkNum>(d: &AbsDose<T>) -> bool {
    d.a.br_is_nan() || d.b.br_is_nan()
}

/// The MGF abscissa of one dose's kernel: `KTR = (n+1)/MTT` (transit) or
/// `1/(2·MAT·CV²)` (IG). `None` for non-physical kernel parameters.
pub fn abscissa<T: PkNum>(kernel: Kernel, a: T, b: T) -> Option<T> {
    use crate::sens::num::BranchCmp::{Ge, Gt};
    let one = T::from_f64(1.0);
    match kernel {
        Kernel::Transit => (a.br_cmp_c(Ge, 0.0) && b.br_cmp_c(Gt, 0.0)).then(|| (a + one) / b),
        Kernel::Ig => {
            (a.br_cmp_c(Gt, 0.0) && b.br_cmp_c(Gt, 0.0)).then(|| one / (T::from_f64(2.0) * a * b))
        }
    }
}

/// The largest disposition rate the tilting factorisation evaluates on an interval —
/// `ke` (1-cpt) or `α` (2-cpt) — or the reason there is none.
pub fn fastest_rate<T: PkNum>(two_cpt: bool, p: &PkDual<T>) -> Result<T, WalkDomain> {
    use crate::sens::num::BranchCmp::{Eq, Gt, Lt};
    if !(p.cl.br_cmp_c(Gt, 0.0) && p.v.br_cmp_c(Gt, 0.0)) {
        return Err(WalkDomain::Invalid);
    }
    if !two_cpt {
        return Ok(p.cl / p.v);
    }
    if !p.v2.br_cmp_c(Gt, 0.0) || p.q.br_cmp_c(Lt, 0.0) {
        return Err(WalkDomain::Invalid);
    }
    if p.q.br_cmp_c(Eq, 0.0) {
        // A disconnected peripheral: valid, but outside the eigen-carry this walk uses.
        T::note_point_decline("absorption walk: Q = 0 at this point");
        return Err(WalkDomain::Twin);
    }
    let (alpha, beta, _) = crate::sens::two_cpt::macro_rates_g::<T>(p.cl, p.v, p.q, p.v2);
    if (alpha - beta).br_cmp_c(crate::sens::num::BranchCmp::Le, 0.0) {
        T::note_point_decline("absorption walk: confluent macro rates at this point");
        return Err(WalkDomain::Twin);
    }
    Ok(alpha)
}

/// The parameters governing each event's interval: the record terminating it (#1073).
/// `None` only for a timeline with no record at all.
pub fn governing<'a, T: PkNum>(
    schedule: &EventSchedule, pk_at_dose: &'a [PkDual<T>], pk_at_obs: &'a [PkDual<T>],
    pk_at_pk_only: &'a [PkDual<T>],
) -> Vec<Option<&'a PkDual<T>>> {
    let rec = crate::dosing::governing_record_indices(schedule.events.len(), |i| {
        is_record(schedule.events[i].kind)
    });
    rec.iter()
        .map(|q| {
            q.map(|q| {
                let ev = schedule.events[q];
                match ev.kind {
                    EventKind::DoseRecord => &pk_at_dose[ev.orig_idx],
                    EventKind::PkOnly => &pk_at_pk_only[ev.orig_idx],
                    _ => &pk_at_obs[ev.orig_idx],
                }
            })
        })
        .collect()
}

/// Where a `NaN` starts acting (#2134): the first event closing an interval of positive
/// length whose governing disposition, or a dose open at its start, is `NaN`, with that
/// interval's start time. A record that governs no elapsed time (the first record, or one
/// co-timed with the previous event) never acts, so it is not an onset, as on the
/// event-driven and ODE engines. The one owner of the rule: [`walk_domain`] stops there,
/// and [`absorption_walk_g`] serves `NaN` from there on, whatever the verdict before it.
pub fn nan_onset<T: PkNum>(
    schedule: &EventSchedule, doses: &[AbsDose<T>], gov: &[Option<&PkDual<T>>], two_cpt: bool,
) -> Option<(usize, f64)> {
    let mut cur_t = schedule.events.first()?.time;
    for (i, ev) in schedule.events.iter().enumerate() {
        if ev.time > cur_t {
            let disp_nan = gov[i].is_some_and(|p| disposition_is_nan(two_cpt, p));
            let open_nan = doses.iter().any(|d| d.arrival.br_cmp_c(Le, cur_t) && kernel_is_nan(d));
            if disp_nan || open_nan {
                return Some((i, cur_t));
            }
            cur_t = ev.time;
        }
    }
    None
}

/// **The** decision between the walk and the ODE twin (see the module docs). Reads only
/// values, so the `f64` router and a dual walk over the same parameters agree.
///
/// A pair is every interval of positive length paired with every dose that has arrived by
/// the interval's start — including doses long since absorbed, because the walk evaluates
/// their (vanishing) window too, and the factorisation diverges regardless of its size.
pub fn walk_domain<T: PkNum>(
    pk_model: PkModel, schedule: &EventSchedule, doses: &[AbsDose<T>], pk_at_dose: &[PkDual<T>],
    pk_at_obs: &[PkDual<T>], pk_at_pk_only: &[PkDual<T>],
) -> WalkDomain {
    let Some((kernel, two_cpt)) = kernel_of(pk_model) else {
        return WalkDomain::Twin;
    };
    let gov = governing(schedule, pk_at_dose, pk_at_obs, pk_at_pk_only);
    // Nothing from the `NaN` onset on is evaluated, so nothing there can make the subject
    // `Invalid` or send it to the twin (#2134): a dose arriving at or after it is not
    // scanned, and the interval loop stops at it.
    let onset = nan_onset(schedule, doses, &gov, two_cpt);
    let mut verdict = WalkDomain::Walk;
    for d in doses {
        if onset.is_some_and(|(_, t)| !d.arrival.br_cmp_c(Lt, t)) {
            continue;
        }
        if !kernel_is_nan(d) && abscissa(kernel, d.a, d.b).is_none() {
            verdict = WalkDomain::Invalid;
        }
    }
    let mut cur_t = match schedule.events.first() {
        Some(e) => e.time,
        None => return verdict,
    };
    for (i, ev) in schedule.events.iter().enumerate() {
        if ev.kind == EventKind::Reset {
            // Resets are rejected on these models at validation, and the walk has no
            // reset semantics of its own; the twin does.
            return WalkDomain::Twin;
        }
        if onset.is_some_and(|(k, _)| i >= k) {
            // From the `NaN` onset on the walk serves `NaN`, so no later pair matters.
            return verdict;
        }
        if ev.time > cur_t {
            let Some(p) = gov[i] else {
                return WalkDomain::Twin;
            };
            let open = doses.iter().filter(|d| d.arrival.br_cmp_c(Le, cur_t));
            let rate = match fastest_rate(two_cpt, p) {
                Ok(r) => Some(r),
                Err(WalkDomain::Twin) => return WalkDomain::Twin,
                Err(_) => {
                    verdict = WalkDomain::Invalid;
                    None
                }
            };
            // Transit serves every finite rate in closed form (#3258); an infinite one
            // (`CL = ∞`) is non-physical, the static form's `0` penalty. Only IG has a
            // flip-flop pair.
            if let Some(r) = rate.filter(|_| matches!(kernel, Kernel::Transit)) {
                if !r.br_abs_lt(f64::INFINITY) {
                    verdict = WalkDomain::Invalid;
                }
            }
            if let Some(r) = rate.filter(|_| matches!(kernel, Kernel::Ig)) {
                for d in open {
                    if let Some(abs) = abscissa(kernel, d.a, d.b) {
                        if !r.br_cmp(Lt, abs) {
                            // The point's own values send it to the twin (#3234): a recording
                            // of the walk here declines this point, not the subject.
                            T::note_point_decline("absorption walk: flip-flop pair at this point");
                            return WalkDomain::Twin;
                        }
                    }
                }
            }
            cur_t = ev.time;
        }
    }
    verdict
}

/// Add one dose's delivery over `[s0, s1]` to the state, at the interval's disposition.
/// `t0`, `t1` are the window limits in the dose's own clock (`s − arrival`).
pub fn add_window<T: PkNum, A: TiltedAbsorption<T>>(
    abs: &A, mass: T, t0: T, t1: T, disp: &Disp<T>, state: &mut [T],
) {
    match *disp {
        Disp::One { ke } => {
            state[0] = state[0] + mass * windowed_tilted_term(abs, t0, t1, ke);
        }
        Disp::Two(e) => {
            let diff = e.alpha - e.beta;
            let wa = windowed_tilted_term(abs, t0, t1, e.alpha);
            let wb = windowed_tilted_term(abs, t0, t1, e.beta);
            let c_alpha = (e.alpha - e.k21) / diff;
            let c_beta = (e.k21 - e.beta) / diff;
            state[0] = state[0] + mass * (c_alpha * wa + c_beta * wb);
            state[1] = state[1] + mass * (e.k12 / diff) * (wb - wa);
        }
    }
}

/// The interval's disposition in the form the step reads.
#[derive(Clone, Copy)]
pub enum Disp<T: PkNum> {
    One { ke: T },
    Two(TwoCptEigen<T>),
}

/// Amount of `d` still in the absorption kernel at `t`: `F·D·(1 − CDF(t − a_d))`, the
/// untilted CDF being `G(·; 0)`. The analytical `depot` state (`one_cpt_transit_depot`).
pub fn undelivered<T: PkNum>(kernel: Kernel, d: &AbsDose<T>, t: f64) -> T {
    let tau = T::from_f64(t) - d.arrival;
    let zero = T::from_f64(0.0);
    let cdf = match kernel {
        Kernel::Transit => TransitAbsorption { n: d.a, mtt: d.b }.tilted_cdf(tau, zero),
        Kernel::Ig => IgAbsorption { mat: d.a, lambda: d.a / d.b }.tilted_cdf(tau, zero),
    };
    d.mass * (T::from_f64(1.0) - cdf)
}

/// The walk. Returns `None` when [`walk_domain`] sends the subject to the twin; otherwise
/// the central concentration at every observation (clamped at `0` like the other walks, a
/// `NaN` kept — and served from the first interval whose disposition or open dose kernel
/// is `NaN`, with the records before it walked as usual, #2134), and — when `states` is `Some` — the per-observation states in the model's
/// analytical layout and convention (`[depot, central]` / `[depot, central, peripheral]`:
/// the kernel's undelivered amount, then concentrations), the one `[derived]` reads by the
/// model's `analytical_compartment_names`.
#[allow(clippy::too_many_arguments)]
pub fn absorption_walk_g<T: PkNum>(
    pk_model: PkModel, schedule: &EventSchedule, doses: &[AbsDose<T>], pk_at_dose: &[PkDual<T>],
    pk_at_obs: &[PkDual<T>], pk_at_pk_only: &[PkDual<T>], n_obs: usize,
    states: Option<&mut Vec<Vec<T>>>,
) -> Option<Vec<T>> {
    let inputs = WalkInputs { pk_model, schedule, doses, pk_at_dose, pk_at_obs, pk_at_pk_only };
    walk_with_readouts(&inputs, n_obs, states, &[], &mut [])
}

/// [`absorption_walk_g`]'s arguments, shared with [`walk_with_readouts`].
#[derive(Clone, Copy)]
struct WalkInputs<'a, T: PkNum> {
    pk_model: PkModel,
    schedule: &'a EventSchedule,
    doses: &'a [AbsDose<T>],
    pk_at_dose: &'a [PkDual<T>],
    pk_at_obs: &'a [PkDual<T>],
    pk_at_pk_only: &'a [PkDual<T>],
}

/// [`absorption_walk_g`] plus dense `readouts` (#3423), written to the same index of
/// `readout_out` (prefilled with `NaN` by the caller). A readout branches off a copy of the state at the
/// start of its interval and is stepped under the record governing that interval, the rule
/// of `pk::readouts`; the walk's own state, and so every observation, is untouched.
fn walk_with_readouts<T: PkNum>(
    w: &WalkInputs<'_, T>, n_obs: usize, mut states: Option<&mut Vec<Vec<T>>>,
    readouts: &[Readout], readout_out: &mut [T],
) -> Option<Vec<T>> {
    let WalkInputs { pk_model, schedule, doses, pk_at_dose, pk_at_obs, pk_at_pk_only } = *w;
    debug_assert_eq!(readouts.len(), readout_out.len());
    let (kernel, two_cpt) = kernel_of(pk_model)?;
    let zero = T::from_f64(0.0);
    let mut preds = vec![zero; n_obs];
    if let Some(s) = states.as_deref_mut() {
        s.clear();
        s.resize(n_obs, Vec::new());
    }
    if (n_obs == 0 && readouts.is_empty()) || schedule.events.is_empty() {
        return Some(preds);
    }
    // A non-finite event time makes the subject non-finite (#1189), as on every engine; the
    // readouts keep the caller's `NaN` prefill.
    if schedule.non_finite_event_time {
        return Some(vec![T::from_f64(f64::NAN); n_obs]);
    }
    let gov = governing(schedule, pk_at_dose, pk_at_obs, pk_at_pk_only);
    let nan = T::from_f64(f64::NAN);
    let n_states = if two_cpt { 3 } else { 2 };
    // From the `NaN` onset on the state is `NaN`, as an integrator's would be, and the
    // tilting terms are not evaluated: their `mgf` `debug_assert` rejects a `NaN` rate
    // (#386). A `NaN` `V` on an observation is still read as `NaN` by the readout.
    let onset_at = nan_onset(schedule, doses, &gov, two_cpt);
    let onset = onset_at.map(|(k, _)| k);
    match walk_domain(pk_model, schedule, doses, pk_at_dose, pk_at_obs, pk_at_pk_only) {
        WalkDomain::Twin => return None,
        WalkDomain::Invalid => {
            // The `0` penalty for a non-physical parameter before the onset; a `NaN`
            // still reaches the objective from it on (#2134).
            for (r, v) in readouts.iter().zip(readout_out.iter_mut()) {
                *v = if onset_at.is_some_and(|(_, t)| r.time > t) { nan } else { zero };
            }
            if let Some(k) = onset {
                for ev in &schedule.events[k..] {
                    if ev.kind == EventKind::Obs {
                        preds[ev.orig_idx] = nan;
                        if let Some(s) = states.as_deref_mut() {
                            s[ev.orig_idx] = vec![nan; n_states];
                        }
                    }
                }
            }
            return Some(preds);
        }
        WalkDomain::Walk => {}
    }
    let mut state = [zero, zero];
    let mut arrived = vec![false; doses.len()];
    let mut cur_t = schedule.events[0].time;
    let step = Step { kernel, two_cpt, doses };
    // Dense readouts. Those due before the first event read the empty initial state; an
    // `After` readout at `cur_t` reads the last event's record there.
    let mut cursor = ReadoutCursor::new(readouts);
    let mut last_pk = gov[0];
    if let Some(p) = last_pk {
        for k in cursor.take_through(cur_t, false) {
            readout_out[k] = observed_conc(state[0], p.v);
        }
    }
    for (i, ev) in schedule.events.iter().enumerate() {
        let pk_now = gov[i];
        let poisoned = onset.is_some_and(|k| i >= k);
        if !readouts.is_empty() && ev.time > cur_t {
            if let (Some(last), Some(p)) = (last_pk, pk_now) {
                for k in cursor.take_through(cur_t, true) {
                    readout_out[k] = observed_conc(state[0], last.v);
                }
                let due = cursor.take_through(ev.time, false);
                if poisoned {
                    readout_out[due].fill(nan);
                } else {
                    let rs = &readouts[due.clone()];
                    step.read_branch(state, cur_t, &arrived, p, rs, &mut readout_out[due]);
                }
            }
        }
        if poisoned {
            state = [nan, nan];
        } else if ev.time > cur_t {
            let p = pk_now.expect("walk_domain declines a timeline with no record");
            step.advance(&mut state, cur_t, ev.time, &arrived, p);
        }
        cur_t = cur_t.max(ev.time);
        match ev.kind {
            EventKind::Dose => arrived[ev.orig_idx] = true,
            EventKind::Obs => {
                let p = pk_now.expect("an observation is a record");
                let conc = per_volume(state[0], p.v);
                preds[ev.orig_idx] = floor_at_zero(conc);
                if let Some(s) = states.as_deref_mut() {
                    // The analytical state convention (`single_dose_states`): the kernel
                    // `depot` as an amount, central and peripheral as concentrations.
                    let depot = if poisoned {
                        nan
                    } else {
                        doses
                            .iter()
                            .zip(&arrived)
                            .filter(|(_, &a)| a)
                            .fold(zero, |acc, (d, _)| acc + undelivered(kernel, d, ev.time))
                    };
                    let row = if two_cpt {
                        vec![depot, conc, per_volume(state[1], p.v2)]
                    } else {
                        vec![depot, conc]
                    };
                    // Floored like `analytical_state_at_times` (a `NaN` is kept).
                    s[ev.orig_idx] = row.into_iter().map(floor_at_zero).collect();
                }
            }
            EventKind::DoseRecord | EventKind::PkOnly => {}
            EventKind::Reset => unreachable!("walk_domain sends a reset timeline to the twin"),
        }
        last_pk = pk_now.or(last_pk);
    }
    // Readouts at or past the last event: the `After` reads there, then a branch under the
    // last record (`governing_record_indices`' forward fill).
    if let Some(p) = last_pk {
        for k in cursor.take_through(cur_t, true) {
            readout_out[k] = observed_conc(state[0], p.v);
        }
        let due = cursor.rest();
        if onset.is_some() {
            readout_out[due].fill(nan);
        } else {
            let rs = &readouts[due.clone()];
            step.read_branch(state, cur_t, &arrived, p, rs, &mut readout_out[due]);
        }
    }
    Some(preds)
}

/// The central concentration an observation reads: `amount / V`, floored at `0`, with a
/// `NaN` volume or amount kept (#2039, #2134).
fn observed_conc<T: PkNum>(amount: T, vol: T) -> T {
    floor_at_zero(per_volume(amount, vol))
}

/// `amount / vol`, `0` for a non-positive volume; a `NaN` volume is kept, as in
/// `central_concentration_g` (#2039, #2134).
fn per_volume<T: PkNum>(amount: T, vol: T) -> T {
    if vol.br_cmp_c(Gt, 0.0) || vol.br_is_nan() {
        amount / vol
    } else {
        T::from_f64(0.0)
    }
}

/// `x` floored at `0`. `x < 0` is false for `NaN`, which is kept rather than floored.
fn floor_at_zero<T: PkNum>(x: T) -> T {
    let zero = T::from_f64(0.0);
    T::select_if(Lt, x, zero, zero, x)
}

/// One interval step of the walk: the disposition decay plus every arrived dose's window.
struct Step<'a, T: PkNum> {
    kernel: Kernel,
    two_cpt: bool,
    doses: &'a [AbsDose<T>],
}

impl<T: PkNum> Step<'_, T> {
    /// Carry `state` from `s0` to `s1` under the interval's disposition `p`.
    fn advance(&self, state: &mut [T; 2], s0: f64, s1: f64, arrived: &[bool], p: &PkDual<T>) {
        let zero = T::from_f64(0.0);
        let dt = T::from_f64(s1 - s0);
        let disp = if self.two_cpt {
            let (alpha, beta, k21) = crate::sens::two_cpt::macro_rates_g(p.cl, p.v, p.q, p.v2);
            let e = TwoCptEigen { alpha, beta, k10: p.cl / p.v, k12: p.q / p.v, k21 };
            propagate_two_cpt_core_g(state, dt, &e, zero, zero);
            Disp::Two(e)
        } else {
            let ke = p.cl / p.v;
            state[0] = state[0] * (-(ke * dt)).exp();
            Disp::One { ke }
        };
        let (s0, s1) = (T::from_f64(s0), T::from_f64(s1));
        for (d, _) in self.doses.iter().zip(arrived).filter(|(_, &a)| a) {
            let (t0, t1) = (s0 - d.arrival, s1 - d.arrival);
            match self.kernel {
                Kernel::Transit => {
                    let abs = TransitAbsorption { n: d.a, mtt: d.b };
                    add_window(&abs, d.mass, t0, t1, &disp, state);
                }
                Kernel::Ig => {
                    let abs = IgAbsorption { mat: d.a, lambda: d.a / d.b };
                    add_window(&abs, d.mass, t0, t1, &disp, state);
                }
            }
        }
    }

    /// Read `readouts` (sorted, all in `(from, next event]`) off a copy of `state`, stepped
    /// through them in order under `p`, the record governing the interval.
    fn read_branch(
        &self, mut state: [T; 2], from: f64, arrived: &[bool], p: &PkDual<T>, readouts: &[Readout],
        out: &mut [T],
    ) {
        let mut at = from;
        for (r, slot) in readouts.iter().zip(out.iter_mut()) {
            if r.time > at {
                self.advance(&mut state, at, r.time, arrived, p);
                at = r.time;
            }
            *slot = observed_conc(state[0], p.v);
        }
    }
}

/// The closed-form event walk for the analytic-sensitivity walks
/// (`crate::sens::provider`'s IOV and TV-covariate walks, over a dual number type):
/// the absorption walk for a transit/IG model, the ordinary event-driven walk
/// ([`crate::sens::propagate::event_driven_sens_with_doses_g`]) for every other one. One
/// dispatch for all four callers, so none of them can reach a transit/IG model with the
/// ordinary walk, which does not implement it.
///
/// For transit/IG, `slot_dual(k, slot)` supplies dose `k`'s kernel parameters as duals at
/// **its own record** — the fixed-at-dose rule (#1569), which puts `∂/∂κ` of an absorbing
/// dose on its dose occasion's κ. `F` is `pk_at_dose[k].f` and the lag the per-dose
/// `dose_lag_dual` (or the schedule's constant lag when the model has none in scope).
/// `None` when [`walk_domain`] sends the subject to the twin: the router decides that on the
/// same values before calling, so it means a routing disagreement, and the caller's `None`
/// takes finite differences rather than a wrong jet. Under a recording, the flip-flop pair,
/// `Q = 0` and confluent verdicts are the point's own values (#3234): that recording fails as
/// the point's, FD at that point only. Every other `None` fails the subject.
#[allow(clippy::too_many_arguments)]
pub fn closed_form_sens_walk_g<T: PkNum>(
    pk_model: PkModel, subject: &Subject, schedule: &EventSchedule,
    eff_doses: &[crate::types::DoseEvent], dose_lag_dual: &[T], dose_inf_dual: &[Option<(T, T)>],
    pk_at_dose: &[PkDual<T>], pk_at_obs: &[PkDual<T>], pk_at_pk_only: &[PkDual<T>],
    slot_dual: &dyn Fn(usize, usize) -> T,
) -> Option<Vec<T>> {
    use crate::types::{PK_IDX_CV2, PK_IDX_MAT, PK_IDX_MTT, PK_IDX_N};
    let Some((kernel, _)) = kernel_of(pk_model) else {
        return Some(crate::sens::propagate::event_driven_sens_with_doses_g(
            pk_model,
            subject,
            schedule,
            eff_doses,
            dose_lag_dual,
            dose_inf_dual,
            pk_at_dose,
            pk_at_obs,
            pk_at_pk_only,
        ));
    };
    #[cfg(any(test, feature = "test-support"))]
    ABSORPTION_SENS_WALK_RUNS.with(|c| c.set(c.get() + 1));
    let (slot_a, slot_b) = match kernel {
        Kernel::Transit => (PK_IDX_N, PK_IDX_MTT),
        Kernel::Ig => (PK_IDX_MAT, PK_IDX_CV2),
    };
    let doses: Vec<AbsDose<T>> = eff_doses
        .iter()
        .enumerate()
        .map(|(k, d)| {
            let lag = dose_lag_dual
                .get(k)
                .copied()
                .unwrap_or_else(|| T::from_f64(schedule.dose_lagtimes[k]));
            AbsDose {
                arrival: T::from_f64(d.time) + lag,
                mass: pk_at_dose[k].f * T::from_f64(d.amt),
                a: slot_dual(k, slot_a),
                b: slot_dual(k, slot_b),
            }
        })
        .collect();
    absorption_walk_g(
        pk_model,
        schedule,
        &doses,
        pk_at_dose,
        pk_at_obs,
        pk_at_pk_only,
        subject.obs_times.len(),
        None,
    )
}

/// Whether the walk may serve this subject at all — the structural half of the routing,
/// before any parameter is known. A closed-form transit/IG model whose subject the static
/// superposition cannot serve **only** because of IOV or time-varying covariates, and which
/// has an ODE twin to fall back to when [`walk_domain`] says so.
///
/// Everything else keeps its existing engine: a `TIME` read, a periodic SS dose, an infusion
/// or a reset still routes to the twin through [`CompiledModel::effective_for`] (#719), and a
/// static subject stays on the static superposition. `effective_for` itself is deliberately
/// unchanged — it is the parameter-free reroute, and consumers that cannot know the
/// parameters (the inner-optimizer stall gate) keep reading it.
///
/// The last clause keeps the twin wherever the walk's **gradient** would not be analytic
/// ([`crate::sens::provider::absorption_walk_sens_in_scope`]): the twin's ODE provider serves
/// a wider scope (uncapped stacked IOV axes, `sens/ode_adjoint.rs`, against the dual
/// walk's 24), and the walk must not
/// trade a subject's analytic gradient for finite differences. Prediction and gradient read
/// this one predicate, so they stay on the same engine.
pub fn walk_eligible(model: &CompiledModel, subject: &Subject) -> bool {
    walk_structural(model, subject)
        && model.absorption_ode_equivalent.is_some()
        && (subject.has_tv_covariates() || model.n_kappa > 0)
        && crate::sens::provider::absorption_walk_sens_in_scope(model, subject)
}

/// Whether the walk's arithmetic covers this subject at all: a closed-form transit/IG model
/// with no `TIME` read, and a subject with no periodic SS dose, infusion or reset. The dense
/// readouts (#3423) ask only this; [`walk_eligible`] adds the routing conditions of the
/// sdtab and gradient paths.
pub(crate) fn walk_structural(model: &CompiledModel, subject: &Subject) -> bool {
    is_absorption_closed_form(model.pk_model)
        && model.ode_spec.is_none()
        && !model.is_algebraic()
        && !crate::parser::model_parser::compiled_model_uses_time_builtin(model)
        && !subject.has_periodic_ss_dose()
        && !subject.doses.iter().any(|d| d.is_infusion())
        && !subject.has_resets()
}

/// The disposition slots of a `PkParams` as the walk's `f64` [`PkDual`].
pub fn disp_f64(p: &PkParams) -> PkDual<f64> {
    PkDual { cl: p.cl(), v: p.v(), q: p.q(), v2: p.v2(), ka: 0.0, q3: 0.0, v3: 0.0, f: p.f_bio() }
}

/// The dose-record attributes of `subject.doses[k]` as the walk's `f64` [`AbsDose`].
pub fn dose_f64(pk_model: PkModel, subject: &Subject, k: usize, p: &PkParams) -> AbsDose<f64> {
    let (a, b) = match kernel_of(pk_model) {
        Some((Kernel::Ig, _)) => (p.mat(), p.cv2()),
        _ => (p.n_transit(), p.mtt()),
    };
    let d = &subject.doses[k];
    AbsDose { arrival: d.time + p.lagtime(), mass: p.bioavailable_amount(d.amt), a, b }
}

/// The event schedule the walk runs on: the subject's timeline with each dose's arrival at
/// its own record's lagtime. Transit/IG doses are boluses (infusions are routed away), so
/// the schedule's infusion bounds are trivial.
pub fn walk_schedule(
    subject: &Subject, pk_model: PkModel, pk_at_dose: &[PkParams],
) -> EventSchedule {
    let lags: Vec<f64> = pk_at_dose.iter().map(|p| p.lagtime()).collect();
    EventSchedule::for_subject(subject, pk_model, &subject.doses, &lags)
}

/// The walk's `f64` inputs, built once from per-event `PkParams`.
pub struct F64Inputs {
    schedule: EventSchedule,
    doses: Vec<AbsDose<f64>>,
    dose_disp: Vec<PkDual<f64>>,
    obs_disp: Vec<PkDual<f64>>,
    only_disp: Vec<PkDual<f64>>,
}

#[cfg(feature = "test-support")]
impl F64Inputs {
    pub fn schedule(&self) -> &EventSchedule {
        &self.schedule
    }
    pub fn doses(&self) -> &Vec<AbsDose<f64>> {
        &self.doses
    }
    pub fn dose_disp(&self) -> &Vec<PkDual<f64>> {
        &self.dose_disp
    }
    pub fn obs_disp(&self) -> &Vec<PkDual<f64>> {
        &self.obs_disp
    }
    pub fn only_disp(&self) -> &Vec<PkDual<f64>> {
        &self.only_disp
    }
}

pub fn f64_inputs(
    pk_model: PkModel, subject: &Subject, pk_at_dose: &[PkParams], pk_at_obs: &[PkParams],
    pk_at_pk_only: &[PkParams],
) -> F64Inputs {
    F64Inputs {
        schedule: walk_schedule(subject, pk_model, pk_at_dose),
        doses: pk_at_dose
            .iter()
            .enumerate()
            .map(|(k, p)| dose_f64(pk_model, subject, k, p))
            .collect(),
        dose_disp: pk_at_dose.iter().map(disp_f64).collect(),
        obs_disp: pk_at_obs.iter().map(disp_f64).collect(),
        only_disp: pk_at_pk_only.iter().map(disp_f64).collect(),
    }
}

/// The router's question, from the same per-event parameters the value path uses: does
/// the walk serve this subject (in domain, or non-physical — both answered by the walk) or
/// must the twin? The [`walk_domain`] verdict, nothing else.
pub fn walk_serves(
    pk_model: PkModel, subject: &Subject, pk_at_dose: &[PkParams], pk_at_obs: &[PkParams],
    pk_at_pk_only: &[PkParams],
) -> bool {
    let x = f64_inputs(pk_model, subject, pk_at_dose, pk_at_obs, pk_at_pk_only);
    walk_domain(pk_model, &x.schedule, &x.doses, &x.dose_disp, &x.obs_disp, &x.only_disp)
        != WalkDomain::Twin
}

/// The value path: predictions (and optionally states) for an eligible subject from its
/// per-event `f64` parameters, or `None` for the twin.
pub fn absorption_walk_predictions(
    pk_model: PkModel, subject: &Subject, pk_at_dose: &[PkParams], pk_at_obs: &[PkParams],
    pk_at_pk_only: &[PkParams], states: Option<&mut Vec<Vec<f64>>>,
) -> Option<Vec<f64>> {
    let x = f64_inputs(pk_model, subject, pk_at_dose, pk_at_obs, pk_at_pk_only);
    absorption_walk_g(
        pk_model,
        &x.schedule,
        &x.doses,
        &x.dose_disp,
        &x.obs_disp,
        &x.only_disp,
        subject.obs_times.len(),
        states,
    )
}

/// The dense readouts (#3423) of a subject the walk serves, from its per-event `f64`
/// parameters: the central concentration at each of `readouts` (sorted), or `None` for the
/// twin.
pub fn absorption_walk_readouts(
    pk_model: PkModel, subject: &Subject, pk_at_dose: &[PkParams], pk_at_obs: &[PkParams],
    pk_at_pk_only: &[PkParams], readouts: &[Readout],
) -> Option<Vec<f64>> {
    let x = f64_inputs(pk_model, subject, pk_at_dose, pk_at_obs, pk_at_pk_only);
    let inputs = WalkInputs {
        pk_model,
        schedule: &x.schedule,
        doses: &x.doses,
        pk_at_dose: &x.dose_disp,
        pk_at_obs: &x.obs_disp,
        pk_at_pk_only: &x.only_disp,
    };
    let mut out = vec![f64::NAN; readouts.len()];
    walk_with_readouts(&inputs, subject.obs_times.len(), None, readouts, &mut out)?;
    Some(out)
}
