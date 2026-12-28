//! The event walk of the 1–3 compartment closed forms, over any [`PkNum`]: predictions
//! (`T = f64`) and every recording of them.
//!
//! The closed-form *superposition* ([`super::provider`]) sums per-dose contributions under one
//! parameter set, which serves a subject whose parameters are constant. Under **IOV** and
//! **time-varying covariates** they switch mid-decay: a dose given in one occasion is carried
//! into the next and goes on decaying with that occasion's clearance (NONMEM, #104). The walk
//! carries the amounts across every boundary and takes each interval's parameters from the
//! record that ends it. This module decides *what* happens *when*: which record governs, where
//! the moving breaks lie, what a sample on one reads. The arithmetic is
//! `modal_state`'s.

use super::modal_state::{add_rate, At, ModalStates, Pulse, Rates};
use super::num::PkNum;
use crate::pk::event_driven::{Event, EventKind, EventSchedule};
use crate::pk::readouts::{Readout, ReadoutCursor};
use crate::pk::topology::{Channel, PkTopology};
use crate::sens::num::NonRecRead;
use crate::types::{DoseEvent, PkModel, PkParams, Subject};

/// Whether a clearance or central volume leaves the closed forms with no answer
/// (#2104): non-positive, or `+inf`.
///
/// This is the one degenerate-parameter rule both closed-form engines apply, so a
/// subject is served the same prediction whether or not one of its covariates
/// varies over time:
///
/// - the **superposition** closed forms drop such a dose — its contribution is 0
///   (`pk::single_dose_concentration` / `single_dose_states` return early);
/// - the **event-driven walk** empties every compartment over an interval whose
///   parameters fail it (`ModalStates::flow`), and reads 0 at an
///   observation whose own parameters fail it ([`observe_central_g`]).
///
/// Before #2104 the walk instead *skipped* the propagation step, so the dose stayed
/// in the body with no elimination: a `CL ≤ 0` on an IV model served `AMT / V` from
/// the dose on where superposition served 0. And neither guard caught `+inf`, where
/// `ke = CL / V` is `0` or `inf` and the closed forms form `0 / 0` or `inf · 0`.
///
/// A `NaN` is **not** degenerate here. It is kept, so the subject is repelled
/// through the likelihood's sentinel rather than served a confident value (#2039).
#[inline]
pub fn cl_or_v_degenerate(cl: f64, v: f64) -> bool {
    let bad = |x: f64| x <= 0.0 || x == f64::INFINITY;
    bad(cl) || bad(v)
}

/// Whether `pk_model` is one of the six 1-/2-/3-cpt IV / oral closed forms the #2104
/// convention governs. The transit and inverse-Gaussian closed forms are deliberately
/// outside it: their kernels and their IOV / time-varying absorption walk
/// (`pk::absorption_walk`) share a convention of their own, which a separate fix owns, so
/// applying this one to their static superposition alone would recreate the very
/// engine-dependent prediction #2104 removes for the six.
#[inline]
pub fn cl_v_rule_governs(pk_model: PkModel) -> bool {
    matches!(
        pk_model,
        PkModel::OneCptIv
            | PkModel::OneCptOral
            | PkModel::TwoCptIv
            | PkModel::TwoCptOral
            | PkModel::ThreeCptIv
            | PkModel::ThreeCptOral
    )
}

/// The superposition half of the #2104 convention, for one arrived dose on a model
/// [`cl_v_rule_governs`]: `Some(0.0)` when `CL` or `V` is degenerate
/// ([`cl_or_v_degenerate`] — the dose is dropped), `Some(NaN)` when neither is degenerate
/// but one is `NaN` (stated here rather than left to each closed form's arithmetic, which
/// at the start of an infusion gave `NaN` on the 1-cpt form and 0 on the 2-cpt one), and
/// `None` when the closed form should run. The value path (`pk::single_dose_concentration`
/// / `single_dose_states`) and the adjoint's static recording (`provider::superpose_doses`)
/// both read it; the event-driven walk's readout ([`observe_central_g`]) applies the same
/// outcomes at an observation.
#[inline]
pub fn superposed_dose_override(cl: f64, v: f64) -> Option<f64> {
    if cl_or_v_degenerate(cl, v) {
        Some(0.0)
    } else if cl.is_nan() || v.is_nan() {
        Some(f64::NAN)
    } else {
        None
    }
}

/// [`superposed_dose_override`] over the generic type: the degenerate 0 is a constant, and
/// a `NaN` is returned through `nan_jet`, so its derivatives are `NaN` too. A bare
/// `T::from_f64(f64::NAN)` carries a zero jet: next to a finite `∂f/∂η` it lets the FOCEI
/// curvature `H̃` factor, and the subject's `NaN` objective escapes the `1e20` repel (#2134).
#[inline]
pub fn dose_override_g<T: PkNum>(cl: T, v: T) -> Option<T> {
    // `superposed_dose_override` through the branch API (#2786), test for test.
    let c = if cl_or_v_degenerate_g(cl, v) {
        Some(0.0)
    } else if cl.br_is_nan() || v.br_is_nan() {
        Some(f64::NAN)
    } else {
        None
    };
    c.map(|c| if c.is_nan() { crate::sens::one_cpt::nan_jet(cl * v) } else { T::from_f64(c) })
}

/// [`cl_or_v_degenerate`] on the values, through the branch API (#2786): a recording type
/// checks each comparison it takes instead of baking the decision in.
#[inline]
pub fn cl_or_v_degenerate_g<T: PkNum>(cl: T, v: T) -> bool {
    use crate::sens::num::BranchCmp as B;
    let bad = |x: T| x.br_cmp_c(B::Le, 0.0) || x.br_cmp_c(B::Eq, f64::INFINITY);
    bad(cl) || bad(v)
}

// ─── the event walk ─────────────────────────────
//
// The amounts are carried across every event boundary with the parameters of each event, so IOV
// (parameters that switch at occasion boundaries, NONMEM #104) and time-varying covariates are
// exact. Steady-state doses equilibrate with their own event's parameters. The parameters come
// in as `T`, seeded by the caller.

/// The rates of a two-compartment disposition, as the absorption walk
/// ([`crate::pk::absorption_walk`]) steps its own states by them.
#[derive(Clone, Copy)]
pub struct TwoCptEigen<T: PkNum> {
    pub alpha: T,
    pub beta: T,
    pub k10: T,
    pub k12: T,
    pub k21: T,
}

/// Two compartments over `dt` under constant rates into each.
pub fn propagate_two_cpt_core_g<T: PkNum>(
    state: &mut [T], dt: T, e: &TwoCptEigen<T>, rate_central: T, rate_periph: T,
) {
    let (alpha, beta, k10, k12, k21) = (e.alpha, e.beta, e.k10, e.k12, e.k21);
    let dtt = dt;

    let denom_ss = k21 * k10;
    let (a_ss_1, a_ss_2) = if denom_ss.br_cmp_c(crate::sens::num::BranchCmp::Gt, 1e-30) {
        (
            (k21 * rate_central + k21 * rate_periph) / denom_ss,
            (k12 * rate_central + (k10 + k12) * rate_periph) / denom_ss,
        )
    } else {
        (T::from_f64(0.0), T::from_f64(0.0))
    };

    let h1_0 = state[0] - a_ss_1;
    let h2_0 = state[1] - a_ss_2;

    let denom = beta - alpha;
    let (c1, c2) = if k12.br_abs_lt(1e-30) {
        (T::from_f64(0.0), T::from_f64(0.0))
    } else if denom.br_abs_lt(1e-30) {
        let s_homog = h2_0 / k12;
        (s_homog * T::from_f64(0.5), s_homog * T::from_f64(0.5))
    } else {
        let s_homog = h2_0 / k12;
        let c1 = (h1_0 - s_homog * (k21 - beta)) / denom;
        let c2 = s_homog - c1;
        (c1, c2)
    };

    let e_alpha = (-(alpha * dtt)).exp();
    let e_beta = (-(beta * dtt)).exp();
    let h1_dt = c1 * (k21 - alpha) * e_alpha + c2 * (k21 - beta) * e_beta;
    let h2_dt = (c1 * e_alpha + c2 * e_beta) * k12;

    state[0] = h1_dt + a_ss_1;
    state[1] = h2_dt + a_ss_2;
}

/// Per-event PK params for the generic walk, carrying every disposition slot the
/// 1-/2-/3-cpt propagators read. Unused slots for a given model are simply ignored.
#[derive(Clone, Copy)]
pub struct PkDual<T: PkNum> {
    pub cl: T,
    pub v: T,
    pub q: T,
    pub v2: T,
    pub ka: T,
    pub q3: T,
    pub v3: T,
    /// Bioavailability `F` (multiplies bolus amount and infusion rate).
    pub f: T,
}

impl PkDual<f64> {
    /// `p`, its doses' bioavailability apart.
    pub fn of(p: &PkParams) -> Self {
        PkDual {
            cl: p.cl(),
            v: p.v(),
            q: p.q(),
            v2: p.v2(),
            ka: p.ka(),
            q3: p.q3(),
            v3: p.v3(),
            f: 1.0,
        }
    }
}

/// Back-compat 1-cpt view — kept so the focused 1-cpt propagator tests and any
/// 1-cpt caller stay terse. Converts to [`PkDual`] for the shared walk.
#[derive(Clone, Copy)]
pub struct OneCptPk<T: PkNum> {
    pub cl: T,
    pub v: T,
    pub ka: T,
    pub f: T,
}

#[cfg(test)]
impl<T: PkNum> OneCptPk<T> {
    fn to_pk_dual(self) -> PkDual<T> {
        PkDual {
            cl: self.cl,
            v: self.v,
            q: T::from_f64(0.0),
            v2: T::from_f64(0.0),
            ka: self.ka,
            q3: T::from_f64(0.0),
            v3: T::from_f64(0.0),
            f: self.f,
        }
    }
}

/// True when the generic walk implements this model — all six analytical 1-/2-/3-
/// cpt models. Callers screen earlier; this is the
/// defensive backstop.
#[inline]
fn walk_supports(pk_model: PkModel) -> bool {
    pk_model.topology().event_walk_supported
}

#[inline]
fn pk_for_g<T: PkNum>(
    ev: Event, pk_at_dose: &[PkDual<T>], pk_at_obs: &[PkDual<T>], pk_at_pk_only: &[PkDual<T>],
) -> PkDual<T> {
    match ev.kind {
        EventKind::DoseRecord | EventKind::Dose => pk_at_dose[ev.orig_idx],
        EventKind::Obs => pk_at_obs[ev.orig_idx],
        EventKind::PkOnly => pk_at_pk_only[ev.orig_idx],
        EventKind::Reset => unreachable!("Reset carries no PK params"),
    }
}

/// Snapshot of the record at event slot `q` — the dual mirror of the value walk's
/// `record_pk_at` in `pk::event_driven` (#1073). Only ever called on a slot the
/// shared [`crate::dosing::governing_record_indices`] resolution returned, i.e. a
/// record.
///
/// Kept as an index → snapshot resolver rather than a materialised
/// `Vec<Option<PkDual<T>>>`: `PkDual<Dual2<N>>` is `8 × (1 + N + N²)` f64, ~4.7 KB
/// at `N = 8`, so a per-event vector would put ~190 KB of copying per subject on the
/// FOCEI inner-loop gradient path — and `cacheable_schedule` refuses lagtime models,
/// so the schedule (and this resolution) is rebuilt on every call for exactly the
/// models #1073 is about.
#[inline]
fn record_pk_at_g<T: PkNum>(
    ev: Event, pk_at_dose: &[PkDual<T>], pk_at_obs: &[PkDual<T>], pk_at_pk_only: &[PkDual<T>],
) -> PkDual<T> {
    match ev.kind {
        EventKind::DoseRecord => pk_at_dose[ev.orig_idx],
        EventKind::PkOnly => pk_at_pk_only[ev.orig_idx],
        _ => pk_at_obs[ev.orig_idx],
    }
}

/// Propagate the dual state across pre-built sub-event bounds, applying any active
/// infusion per sub-interval (central / peripheral-1, per the production
/// model→cmt map). Generic mirror of `event_driven::propagate_with_bounds` for the
/// 1-/2-cpt models.
///
/// `dose_inf_dual[k] = Some((rate_bare, dur_bare))` marks a **modeled** infusion
/// (`RATE=-1/-2` → `R{cmt}`/`D{cmt}`) whose rate and window resolve from PK params
/// (#486): the rate magnitude carries `∂rate/∂(θ,η)` and the window **end**
/// `t_start + dur_bare` is a *moving boundary*. The walk propagates the active and
/// quiet sub-intervals with the exact **dual** window lengths, so the
/// moving-boundary sensitivity flows through the closed-form flow to all orders —
/// no explicit saltation is needed (the closed-form analogue of the ODE path's
/// `cross_rate_switch`, which gets the same all-orders exactness from an `rk4_dual` flow over
/// the dual boundary shift). Under bioavailability every infusion carries such a pair,
/// with its dose-time `F` already applied as production applies it
/// ([`crate::types::DoseEvent::bioavailable_infusion`], #419): a rate-defined window
/// stretched to `F·dur` (so its end moves with `F`), a duration-defined rate scaled. The
/// walk injects that rate as-is. Empty (or `None` entries) recover the fixed-window walk.
/// Every break of the walk on `[lo, hi]`, as `(value, dual position, which break)`: each live
/// dose's arrival and window end where they move (an estimated lag; a modeled window), the
/// earlier pulses of an `SS=1` infusion, the caller's own `extra_moving` positions, and, with no
/// lag, the fixed arrivals and window ends that share an instant with a moving one. In dose
/// order; the one construction of the list, shared by the interval walk
/// ([`propagate_bounds_g`]) and an observation's reading ([`obs_group_reading`]).
///
/// Two breaks share an instant where their times are **equal**, here and everywhere in the walk
/// (#3764). A tolerance would be a decision of its own: a recording guards the order of its
/// breaks as earlier or equal, so one made with an infusion end `1e-10` h before a sample used
/// to hold the pair as one instant and to serve every earlier end that way. Equality needs no
/// slack, since every list of breaks computes a break's time by the same expression
/// (`compute_propagation_bounds`, `DoseIndex`, the schedule's events).
#[allow(clippy::too_many_arguments)]
fn collect_breaks<T: PkNum>(
    lo: Option<f64>, hi: Option<f64>, doses: &[DoseEvent], dose_lagtimes: &[f64],
    dose_lag_dual: &[T], dose_inf_dual: &[Option<(T, T)>], reset_floor: f64,
    index: &crate::dosing::DoseIndex, extra_moving: &[(f64, T)],
) -> Vec<(f64, T, BrkKind)> {
    // Dual clock position of dose `k`'s arrival, `τ_k = t_k + ALAG`. With an estimated
    // lagtime this boundary **moves**: `dose_lag_dual[k]` carries `∂ALAG/∂(θ,η)`, so the
    // sub-intervals on either side of the arrival pick up `±∂ALAG` in their dual lengths
    // and the closed-form flow yields the exact bolus saltation `−A·Φ(t−τ)·b` — the same
    // dual-boundary mechanism the modeled infusion *end* already uses, needing no explicit
    // saltation injection (#486). Empty `dose_lag_dual` ⇒ no lagtime in scope ⇒ a constant.
    let dose_start = |k: usize, d: &DoseEvent| -> (f64, T) {
        let lag = dose_lagtimes.get(k).copied().unwrap_or(0.0);
        let t_start = d.time + lag;
        let dual = match dose_lag_dual.get(k) {
            Some(&lag_d) => T::from_f64(d.time) + lag_d,
            None => T::from_f64(t_start),
        };
        (t_start, dual)
    };
    // Every break whose dual position is not simply its f64 value: each post-reset dose
    // contributes its arrival `τ_k`, and an infusing dose additionally contributes its
    // window end `τ_k + D` (the modeled `D`'s jet on top of the arrival's). Doses recorded
    // before a reset — EVID=3/4 (#1587) or an `SS=1` record this interval has reached
    // (#1586) — are skipped exactly as the rate-accumulation loop below skips them (one
    // `ResetGate`, keyed on the record, built at the interval start), so a boundary coinciding
    // with a reset break does not thread a spurious jet into the post-reset window (#486
    // review #3), and a cancelled lagged dose's arrival moves nothing.
    //
    // Breaks that coincide at the value level each keep their own jet: a group's crossing is
    // taken below (no coincidence declines: a reset or covariate change on a moving break and
    // a sample on several are served, `coincident_moving_breaks_are_served_and_match_fd`).
    //
    // Only boundaries that genuinely *move* are recorded: with no lagtime and no modeled
    // window nothing does, so this stays empty and `dual_pos` below is the same no-op scan it
    // was pre-#486 — the ordinary fixed-dose subject (the hot path) pays nothing.
    //
    // Only doses with an arrival or window end near `[bounds[0], bounds[last]]` are visited
    // (#2754): an entry can match a break only at its own time, and every break lies in
    // that range, so the other doses' entries were dead — yet each cost a dual add and a push,
    // per dose per interval, which made this list most of a lagged walk. The candidates come
    // in dose order, so the surviving entries, and so every first match, are the scan's.
    let has_lag = !dose_lag_dual.is_empty();
    let mut moving_bounds: Vec<(f64, T, BrkKind)> = Vec::new();
    let gate = crate::ode::predictions::ResetGate::at_segment_indexed(
        index,
        doses,
        reset_floor,
        lo.unwrap_or(f64::NEG_INFINITY),
    );
    let near = match (lo, hi) {
        (Some(lo), Some(hi)) => index.near_moving_points(lo, hi),
        _ => Vec::new(),
    };
    for &k in &near {
        let d = &doses[k];
        let (t_start, dual_start) = dose_start(k, d);
        if !gate.live(doses, k) {
            continue;
        }
        // The arrival moves only under a lagtime.
        if has_lag {
            moving_bounds.push((t_start, dual_start, BrkKind::Onset(k)));
        }
        if d.rate > 0.0 && d.duration > 0.0 {
            // The window end moves with the arrival *and* (for a modeled `RATE=-1/-2` dose)
            // with the estimated duration. A fixed infusion under a lagtime still has a moving
            // end — it rides the arrival's jet — but a fixed infusion with no lag does not.
            let dual_end = match dose_inf_dual.get(k).copied().flatten() {
                Some((_, dur_bare)) => Some(dual_start + dur_bare),
                None if has_lag => Some(dual_start + T::from_f64(d.duration)),
                None => None,
            };
            if let Some(dual_end) = dual_end {
                moving_bounds.push((t_start + d.duration, dual_end, BrkKind::End(k)));
            }
        }
        // The earlier pulses of an SS infusion still running after its record (#1121 when
        // seeded; every overlapping pulse when `T_inf > II`) stop at `t + T_inf − ψ − j·II`:
        // they move with the lag (through a seeded phase) and with a modeled duration.
        moving_bounds.extend(
            residual_ends_g(
                k,
                d,
                dose_lagtimes,
                dose_lag_dual,
                dose_inf_dual,
                lo.unwrap_or(f64::NEG_INFINITY),
                hi.unwrap_or(f64::INFINITY),
            )
            .into_iter()
            .map(|(v, e)| (v, e, BrkKind::Residual(k))),
        );
    }
    moving_bounds.extend(extra_moving.iter().map(|&(v, e)| (v, e, BrkKind::Marker)));
    // Without a lagtime a fixed arrival or window end is no moving break, so a moving one (a
    // modeled window's end) can share its instant with it unseen: the walk would then move the
    // fixed break with the moving one's jet. Such breaks join the group at their own constant.
    if !has_lag && !moving_bounds.is_empty() {
        let mut fixed: Vec<(f64, T, BrkKind)> = Vec::new();
        let hit = |v: f64| moving_bounds.iter().any(|m| m.0 == v);
        for &k in &near {
            let d = &doses[k];
            if !gate.live(doses, k) {
                continue;
            }
            let t_start = d.time + dose_lagtimes.get(k).copied().unwrap_or(0.0);
            if hit(t_start) {
                fixed.push((t_start, T::from_f64(t_start), BrkKind::Onset(k)));
            }
            let t_end = t_start + d.duration;
            if d.rate > 0.0
                && d.duration > 0.0
                && dose_inf_dual.get(k).copied().flatten().is_none()
                && hit(t_end)
            {
                fixed.push((t_end, T::from_f64(t_end), BrkKind::End(k)));
            }
        }
        moving_bounds.extend(fixed);
    }
    moving_bounds
}

#[allow(clippy::too_many_arguments)]
fn propagate_bounds_g<T: PkNum>(
    states: &mut ModalStates<T>,
    mut state: Option<At<T>>,
    bounds: &[f64],
    pk: &PkDual<T>,
    topology: &PkTopology,
    doses: &[DoseEvent],
    dose_lagtimes: &[f64],
    dose_lag_dual: &[T],
    dose_inf_dual: &[Option<(T, T)>],
    reset_floor: f64,
    // A `DoseIndex` over these `doses` and `dose_lagtimes` (#2754): the reset gate's `SS=1`
    // cutoff, the doses that can carry a rate, and the doses with a boundary near this
    // interval come from it instead of a scan of every dose.
    index: &crate::dosing::DoseIndex,
    // Break positions whose dual the caller supplies (`value`, dual): matched like the moving
    // breaks below, so a recording can hold a break as a number that follows its inputs.
    extra_moving: &[(f64, T)],
    // A covariate-change record at the interval's left / right edge (see below).
    rec_left: bool,
    rec_right: bool,
    // The windows walked without a break at their end (#3033, `walked_ends`); `doses` carries
    // each as a zero-length, zero-rate dose, and `index` is over those `doses`.
    walked: &[WalkedEnd<T>],
    // The rates of every sub-interval where the schedule holds them (`rates_valid_for`, #1477).
    known_rates: Option<&[[f64; 4]]>,
) -> (Option<At<T>>, Option<EdgeGroup<T>>) {
    // The schedule's bounds hold a walked end at the value it had where the schedule was built:
    // the interval's own bounds over the walk's doses, which have none.
    let own_bounds;
    let bounds = match (bounds.first(), bounds.last()) {
        (Some(&lo), Some(&hi)) if bounds.len() > 2 && !walked.is_empty() => {
            own_bounds = crate::pk::event_driven::compute_propagation_bounds(lo, hi, index);
            &own_bounds[..]
        }
        _ => bounds,
    };
    let lo = bounds.first().copied();
    let hi = bounds.last().copied();
    let mut moving_bounds = collect_breaks(
        lo,
        hi,
        doses,
        dose_lagtimes,
        dose_lag_dual,
        dose_inf_dual,
        reset_floor,
        index,
        extra_moving,
    );
    // A covariate-change record sits at an edge of the interval, where the parameters switch at
    // a fixed instant: the breaks that cross there cross on the value path's side of it. An
    // arrival is in force when the record's parameters are (it sorts before the record), a
    // window end after them (it sorts after). So the interval that ends on the record carries
    // the arrivals up to it and stops at the record's own, jet-free, position; the interval that
    // starts on it crosses the ends there, from that position.
    if let Some(h) = hi.filter(|_| rec_right) {
        moving_bounds.retain(|m| m.0 != h || matches!(m.2, BrkKind::Onset(_)));
        if moving_bounds.iter().any(|m| m.0 == h) {
            moving_bounds.push((h, T::from_f64(h), BrkKind::Marker));
        }
    }
    if let Some(l) = lo.filter(|_| rec_left) {
        moving_bounds.retain(|m| m.0 != l || !matches!(m.2, BrkKind::Onset(_)));
    }
    // Breaks that coincide at the value level cross together (below). A coincident group is
    // the only way this walk differs from the plain lookup, so the ordinary subject keeps it.
    let coincident = moving_bounds
        .iter()
        .enumerate()
        .any(|(i, m)| moving_bounds[..i].iter().any(|u| u.0 == m.0));
    let dual_pos = |w: f64| -> T {
        if coincident {
            // A group's position is its last member's: every break of it has been crossed.
            for &(val, dual, _) in moving_bounds.iter().rev() {
                if w == val {
                    return dual;
                }
            }
        } else {
            for &(val, dual, _) in &moving_bounds {
                if w == val {
                    return dual;
                }
            }
        }
        T::from_f64(w)
    };
    let mut left_pending = rec_left;
    for (wi, w) in bounds.windows(2).enumerate() {
        if w[1] - w[0] <= 0.0 {
            continue;
        }
        let rates = match known_rates {
            Some(r) => r[wi].map(|r| (r != 0.0).then(|| T::from_f64(r))),
            None => active_rates_g(
                doses,
                dose_lagtimes,
                dose_inf_dual,
                topology,
                reset_floor,
                (w[0], w[1]),
                false,
                index,
            ),
        };
        if left_pending {
            left_pending = false;
            // The interval starts on a covariate-change record: the window ends that cross at
            // this instant cross after the record's parameters are in force, from its own
            // position, under the rates that held before them.
            let ends: Vec<usize> =
                (0..moving_bounds.len()).filter(|&i| moving_bounds[i].0 == w[0]).collect();
            if !ends.is_empty() {
                let mut cur = rates;
                for &i in &ends {
                    let (_, _, kind) = moving_bounds[i];
                    if let Some((ch, r)) = break_rate_jump(kind, doses, dose_inf_dual, topology) {
                        add_rate(&mut cur, ch, T::from_f64(0.0) - r);
                    }
                }
                let mut at = T::from_f64(w[0]);
                for &i in &ends {
                    let (_, dual, kind) = moving_bounds[i];
                    state = states.flow(state, dual - at, pk, &cur);
                    at = dual;
                    if let Some((ch, r)) = break_rate_jump(kind, doses, dose_inf_dual, topology) {
                        add_rate(&mut cur, ch, r);
                    }
                }
            }
        }
        let group: Vec<usize> = if coincident {
            (0..moving_bounds.len()).filter(|&i| moving_bounds[i].0 == w[1]).collect()
        } else {
            Vec::new()
        };
        if group.len() < 2 {
            let (a, b) = (dual_pos(w[0]), dual_pos(w[1]));
            state = match walked.iter().find(|we| we.start <= w[0] && w[1] <= we.until) {
                Some(we) => walk_cut(states, state, a, b, we, pk, rates),
                None => states.flow(state, b - a, pk, &rates),
            };
            continue;
        }
        // Several breaks at this instant, each carrying its own jet. The flow is linear in
        // its input, so each break's effect is its own, whichever is crossed first: step to
        // the first, then across the zero-length gaps between the others, each under the
        // rates that hold once the earlier ones are crossed. Every break lands at its dual.
        let mut at = dual_pos(w[0]);
        let mut rates = rates;
        for &i in &group {
            let (_, dual, kind) = moving_bounds[i];
            state = states.flow(state, dual - at, pk, &rates);
            at = dual;
            if let Some((ch, r)) = break_rate_jump(kind, doses, dose_inf_dual, topology) {
                add_rate(&mut rates, ch, r);
            }
        }
    }
    // The right edge's group, for a dose event landing in it.
    let edge = bounds.last().filter(|_| coincident).and_then(|last| {
        let mut back = moving_bounds.iter().rev();
        let of = |&(_, pos, kind): &(f64, T, BrkKind)| EdgeGroup { pos, last: kind };
        back.find(|m| m.0 == *last).map(of)
    });
    (state, edge)
}

/// Which break of the walk a position is, so a group crossing knows the rate it switches.
/// `Marker` is a position the caller supplies, which switches nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
enum BrkKind {
    Onset(usize),
    End(usize),
    Residual(usize),
    Marker,
}

/// Where a walk interval's right edge lands when breaks coincide there: the position every
/// later step starts from (the last crossed break's dual) and which break that is.
struct EdgeGroup<T> {
    pos: T,
    last: BrkKind,
}

/// A modeled infusion window walked without a break at its end (#3033). As a break, the end
/// was sorted against the observations, and a recording keeps the walk's order of its breaks as
/// a guard: every point of an EBE search that moved the end across a sample recorded and
/// compiled the subject again. Walked, each sub-interval between the dose's arrival and the
/// next infusion's is cut where the end falls (`walk_cut`), chosen on every evaluation, so the
/// end can move anywhere inside that span under one recording.
pub struct WalkedEnd<T> {
    /// The dose this window belongs to.
    dose: usize,
    /// Its arrival, and the next infusion's (`∞` past the last): the span the end is walked in.
    start: f64,
    until: f64,
    /// The end, with its derivatives.
    end: T,
    /// The channel the rate enters, and the rate.
    ch: Channel,
    rate: T,
}

/// Whether [`walked_ends`] can have any on `subject`: no reset and no steady-state dose.
pub(crate) fn may_walk_ends(subject: &Subject) -> bool {
    subject.reset_times.is_empty() && !subject.doses.iter().any(|d| d.ss)
}

/// The windows of `eff_doses` the walk can carry without a break at their end (#3033): a
/// modeled window (its end moves with `D`/`R`, or with `F` on a rate-defined dose) on a subject
/// with no lag in scope, no steady-state dose and no reset, whose dose is the only infusion
/// arriving at its instant. Two checks stay, recorded as guards since they decide the
/// structure: the end comes before the next infusion's arrival, so the windows walked are
/// disjoint and none holds another's arrival; and no moving end left as a break (an earlier
/// window this does not walk) lies past this one's arrival, inside its span. Anything else keeps
/// its end as a break, as before.
fn walked_ends<T: PkNum>(
    subject: &Subject, schedule: &EventSchedule, eff_doses: &[DoseEvent], dose_lag_dual: &[T],
    dose_inf_dual: &[Option<(T, T)>], pk_model: PkModel,
) -> Vec<WalkedEnd<T>> {
    use crate::sens::num::BranchCmp as B;
    if !dose_lag_dual.is_empty()
        || !dose_inf_dual.iter().any(Option::is_some)
        || !may_walk_ends(subject)
    {
        return Vec::new();
    }
    let arrival =
        |k: usize| eff_doses[k].time + schedule.dose_lagtimes.get(k).copied().unwrap_or(0.0);
    let infusing = |d: &DoseEvent| d.rate > 0.0 && d.duration > 0.0;
    let mut order: Vec<usize> = (0..eff_doses.len()).collect();
    order.sort_by(|&i, &j| arrival(i).total_cmp(&arrival(j)).then(i.cmp(&j)));
    let mut walked = Vec::new();
    // The moving ends left as breaks: a later span must not hold one.
    let mut hard_ends: Vec<T> = Vec::new();
    for &k in &order {
        let d = &eff_doses[k];
        if !infusing(d) {
            continue;
        }
        // A fixed window's end does not move with no lag in scope.
        let Some((rate, dur)) = dose_inf_dual.get(k).copied().flatten() else {
            continue;
        };
        let start = arrival(k);
        let end = T::from_f64(start) + dur;
        let others = || {
            eff_doses
                .iter()
                .enumerate()
                .filter(move |&(j, o)| j != k && infusing(o))
                .map(|(j, _)| arrival(j))
        };
        let until = others().filter(|&t| t > start).fold(f64::INFINITY, f64::min); // nan-ok: arrivals are finite event times
        let alone = others().all(|t| t != start);
        let ch = pk_model.topology().dose_channel(d.cmt_raw());
        let ok = alone
            && ch.is_some()
            && hard_ends.iter().all(|e| e.br_cmp(B::Le, T::from_f64(start)))
            && (until == f64::INFINITY || end.br_cmp(B::Lt, T::from_f64(until)));
        match ch.filter(|_| ok) {
            Some(ch) => walked.push(WalkedEnd { dose: k, start, until, end, ch, rate }),
            None => {
                if !end.is_constant() {
                    hard_ends.push(end);
                }
            }
        }
    }
    walked
}

/// One sub-interval `[a, b]` of a walked window's span ([`WalkedEnd`]), under the other
/// infusions' `rates`: the window's rate on up to its end and off after it, the end clamped into
/// `[a, b]`. The clamp is chosen per evaluation (`select_if`), so moving the end across `a` or
/// `b` (a sample, a record, a fixed break) changes no structure, and a step it leaves no time
/// for changes nothing. The two lengths carry the end's derivatives where it lies inside, and
/// their exact flows differentiate through it to the rate-off boundary term. An end exactly on
/// `a` is cut there (a zero-length first piece carrying its derivative) and one exactly on `b`
/// leaves the rate on: the end belongs to the later sub-interval, production's convention for a
/// window end on a sample (the window still contributes) and on a covariate change (crossed
/// after the new parameters hold).
fn walk_cut<T: PkNum>(
    states: &mut ModalStates<T>, state: Option<At<T>>, a: T, b: T, we: &WalkedEnd<T>,
    pk: &PkDual<T>, rates: Rates<T>,
) -> Option<At<T>> {
    use crate::sens::num::BranchCmp as B;
    let mut on = rates;
    add_rate(&mut on, we.ch, we.rate);
    let lo = T::select_if(B::Lt, we.end, a, a, we.end);
    let m = T::select_if(B::Ge, lo, b, b, lo);
    let cut = states.flow(state, m - a, pk, &on);
    states.flow(cut, b - m, pk, &rates)
}

/// The channel and signed rate a break switches: an infusing dose's window opening adds its
/// rate, its end (or an earlier pulse's) removes it; a bolus arrival or a marker switches
/// nothing.
fn break_rate_jump<T: PkNum>(
    kind: BrkKind, doses: &[DoseEvent], dose_inf_dual: &[Option<(T, T)>], topology: &PkTopology,
) -> Option<(Channel, T)> {
    let (k, opens) = match kind {
        BrkKind::Onset(k) => (k, true),
        BrkKind::End(k) | BrkKind::Residual(k) => (k, false),
        BrkKind::Marker => return None,
    };
    let d = &doses[k];
    if !(d.rate > 0.0 && d.duration > 0.0) {
        return None;
    }
    let (one, _) = infusion_window_g(d, dose_inf_dual.get(k).copied().flatten());
    let ch = topology.dose_channel(d.cmt_raw())?;
    Some((ch, if opens { one } else { T::from_f64(0.0) - one }))
}

/// Dose `k`'s earlier steady-state pulses still infusing after its record
/// (`dosing::ss_residual_infusions_g`) as `(position, dual end)`: the position is the value
/// walk's own (`dosing::ss_residual_infusion_ends` on the `F`-reshaped dose; a recording reads
/// no value), the dual the same end moving with an estimated lag (through a seeded record's
/// phase) and with a modeled or `F`-reshaped window.
fn residual_ends_g<T: PkNum>(
    k: usize, d: &DoseEvent, dose_lagtimes: &[f64], dose_lag_dual: &[T],
    dose_inf_dual: &[Option<(T, T)>], lo: f64, hi: f64,
) -> Vec<(f64, T)> {
    let lag = dose_lagtimes.get(k).copied().unwrap_or(0.0);
    // Only the ends in `[lo, hi]`, the span the caller looks at (`j` keeps each one's index).
    let ends: Vec<(usize, f64)> =
        crate::dosing::ss_residual_ends(d, lag, 1.0).within(lo, hi).collect();
    if ends.is_empty() {
        return Vec::new();
    }
    let lag_d = dose_lag_dual.get(k).copied().unwrap_or(T::from_f64(lag));
    let t_inf = dose_inf_dual.get(k).copied().flatten().map_or(T::from_f64(d.duration), |(_, w)| w);
    let e0 = T::from_f64(d.time) + crate::dosing::ss_residual_infusions_g(d, lag_d, t_inf).0;
    ends.into_iter().map(|(j, e)| (e, e0 - T::from_f64(j as f64 * d.ii))).collect()
}

/// The infusion rates (`F·rate`, already summed per compartment) active all through `[from, to]`,
/// an interval no infusion starts or stops inside (or a single instant), laid out as
/// `(central, peripheral-1, peripheral-2, depot)` per the production model→cmt map.
/// A **modeled** dose contributes its dual rate (`amt/D` or `R`), so the injected magnitude
/// carries the PK-param jet; a fixed dose contributes its concrete `d.rate`.
///
/// Shared by the interval walk ([`propagate_bounds_g`]) and the observation-on-a-moving-boundary
/// correction in [`event_driven_sens_with_doses_g`], so the two cannot drift apart on which
/// infusions are considered active at a given instant.
///
/// The interval's ends decide, not its midpoint: between two times one rounding step apart the
/// midpoint is one of them, and a window that only touches the interval there would count.
///
/// `strict_start` selects the window convention at a single instant:
/// * `false` — `t_start <= from && t_end >= to`, inclusive at both ends, matching production.
///   This is what the interval walk wants.
/// * `true` — `t_start < from`, i.e. the rates on the segment *immediately before* it. The
///   observation correction wants exactly this: an infusion **ending** there is still
///   contributing (production's full-containment convention), while one **starting** there
///   is not yet, since the walk propagated into that instant under the old rate set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn active_rates_g<T: PkNum>(
    doses: &[DoseEvent],
    dose_lagtimes: &[f64],
    dose_inf_dual: &[Option<(T, T)>],
    topology: &PkTopology,
    reset_floor: f64,
    (from, to): (f64, f64),
    strict_start: bool,
    // A `DoseIndex` over these `doses` (#2754): binary-search reset cutoff, and only the
    // doses that can carry a rate (`duration > 0`), in dose order — the scan's sums exactly.
    index: &crate::dosing::DoseIndex,
) -> Rates<T> {
    let mut rates: Rates<T> = [None; 4];
    // The gate `collect_breaks` uses for the interval, at its start.
    let gate =
        crate::ode::predictions::ResetGate::at_segment_indexed(index, doses, reset_floor, from);
    for &k in index.infusing() {
        let d = &doses[k];
        let lag = dose_lagtimes.get(k).copied().unwrap_or(0.0);
        let t_start = d.time + lag;
        let t_end = t_start + d.duration;
        // Recorded before a reset — EVID=3/4 (#1587) or a reached `SS=1` record (#1586):
        // off, however late its lagged window opens.
        if !gate.live(doses, k) {
            continue;
        }
        let started = |t: f64| if strict_start { t < from } else { t <= from };
        // The earlier pulses of an SS infusion still infusing after its record (#1121; every
        // overlapping pulse when `T_inf > II`), each on `[t, residual_end]`: a window of no
        // `DoseEvent`. Its reset floor is the record (`gate`), not the arrival.
        let residual = if started(d.time) {
            crate::dosing::ss_residual_ends(d, lag, 1.0).count_ending_at_or_after(to)
        } else {
            0
        };
        let own = d.rate > 0.0 && d.duration > 0.0 && started(t_start) && t_end >= to;
        let pulses = residual + usize::from(own);
        if pulses > 0 {
            let (one, _) = infusion_window_g(d, dose_inf_dual.get(k).copied().flatten());
            let r = if pulses == 1 { one } else { one * T::from_f64(pulses as f64) };
            match topology.dose_channel(d.cmt_raw()) {
                Some(ch) => add_rate(&mut rates, ch, r),
                // Unreachable from a validated call: `check_dose_compartments` (#375) rejects an
                // infusion outside `infusable_compartments()` before any prediction.
                None => panic!(
                    "event-driven PK: infusion into compartment {} not supported for a model of \
                     compartments {:?} — should have been rejected by `check_dose_compartments`",
                    d.cmt_raw(),
                    topology.compartment_names
                ),
            }
        }
    }
    rates
}

/// An infusing dose's `(rate, duration)` as the walk injects them: a dual window already
/// carries its dose-time `F` (`modeled_dose_inf_duals`, #419); without one the dose itself does.
fn infusion_window_g<T: PkNum>(d: &DoseEvent, inf: Option<(T, T)>) -> (T, T) {
    inf.unwrap_or((T::from_f64(d.rate), T::from_f64(d.duration)))
}

/// The correction an observation needs when its clock time lands exactly on a **moving
/// boundary** — a dose arrival `t_dose + ALAG`, or an infusion window end `t_dose + ALAG + D`.
///
/// Returns `Δ = boundary(p) − t` and the window convention to evaluate the sliver's rates under.
/// `Δ` has **value zero** — boundary and sample coincide at the current parameters — but a live
/// *jet*, because the boundary moves with the estimated lagtime and/or `D{cmt}`/`R{cmt}`. That jet
/// is exactly the along-the-boundary term the observation must not inherit: its own clock time
/// does not move.
///
/// The caller steps the state back over `−Δ`, i.e. it re-evolves it across the sliver that lies
/// between the sample and the boundary. Which rates act on that sliver depends on which side of
/// the boundary it is on, and that is the returned `strict_start` flag:
///
/// * **Arrival** (`strict_start = false`). The branch that defines the value here is the one where
///   the dose *has landed* (production orders `Dose` before `Obs`), so the sliver lies **after**
///   the arrival: the dose is in the state and, if it is an infusion, that infusion is running.
///   Inclusive rates. The deposited bolus stays in the state — it has had `t_obs − τ` to act.
/// * **Infusion end** (`strict_start = true`). The sliver lies **before** the end, inside the
///   window, so the ending infusion is still contributing (production's full-containment
///   convention) while an infusion merely *starting* at this instant is not.
///
/// `None` (the overwhelmingly common case) when the sample sits on no moving boundary, or when
/// nothing about the coincident boundary actually moves (a fixed window with no lagtime). The
/// a sample on several coincident boundaries applies each in turn.
fn obs_boundary_correction<T: PkNum>(
    doses: &[DoseEvent], dose_lagtimes: &[f64], dose_lag_dual: &[T],
    dose_inf_dual: &[Option<(T, T)>], reset_floor: f64, t: f64, index: &crate::dosing::DoseIndex,
) -> Option<(T, bool)> {
    let has_lag = !dose_lag_dual.is_empty();
    // A window stopped by a reset — EVID=3/4 or an `SS=1` record reached at `t` (#1586) — has
    // no moving boundary to correct.
    let gate = crate::ode::predictions::ResetGate::at_segment_indexed(index, doses, reset_floor, t);
    // Only doses with an arrival or window end near `t` can have one at `t` (#2754); they
    // come in dose order, so the first match is the scan's, and no dual is built for the rest.
    for k in index.near_moving_points(t, t) {
        let d = &doses[k];
        let lag = dose_lagtimes.get(k).copied().unwrap_or(0.0);
        let t_start = d.time + lag;
        if !gate.live(doses, k) {
            continue;
        }
        let dual_start = match dose_lag_dual.get(k) {
            Some(&lag_d) => T::from_f64(d.time) + lag_d,
            None => T::from_f64(t_start),
        };

        // (a) The sample sits on this dose's *arrival*. Only moving under a lagtime.
        if has_lag && t_start == t {
            return Some((dual_start - T::from_f64(t), false));
        }

        // (b) The sample sits on the end of an earlier SS pulse still running after the record.
        if has_lag || dose_inf_dual.get(k).copied().flatten().is_some() {
            let ends = residual_ends_g(k, d, dose_lagtimes, dose_lag_dual, dose_inf_dual, t, t);
            if let Some(&(_, e)) = ends.first().filter(|_| d.time < t) {
                return Some((e - T::from_f64(t), true));
            }
        }
        // (c) The sample sits on this dose's infusion *end*.
        if d.rate > 0.0 && d.duration > 0.0 && t_start + d.duration == t {
            let dual_end = match dose_inf_dual.get(k).copied().flatten() {
                Some((_, dur_bare)) => dual_start + dur_bare,
                None if has_lag => dual_start + T::from_f64(d.duration),
                // A fixed window with no lagtime: the end does not move, nothing to correct.
                None => continue,
            };
            return Some((dual_end - T::from_f64(t), true));
        }
    }
    None
}

/// The state an observation reads when several breaks share its instant, from the walk's `state`
/// at the group's position (its last break's dual). The reading's convention is the single
/// break's ([`obs_boundary_correction`]): arrivals have landed, window ends still contribute. So
/// the state goes from the group's position to the first end with every end out, on to the next
/// with that window's rate back on, and so to the sample's own instant: steps of length 0 that
/// carry the boundaries' derivatives, of a flow linear in its input, so their order is no matter.
#[allow(clippy::too_many_arguments)]
fn obs_group_reading<T: PkNum>(
    states: &mut ModalStates<T>, mut state: Option<At<T>>, group: &[(f64, T, BrkKind)], t: f64,
    mut rates: Rates<T>, doses: &[DoseEvent], dose_inf_dual: &[Option<(T, T)>], pk: &PkDual<T>,
    topology: &PkTopology,
) -> Option<At<T>> {
    let mut ends = Vec::new();
    for &(_, dual, kind) in group {
        if matches!(kind, BrkKind::End(_) | BrkKind::Residual(_)) {
            if let Some((ch, minus_r)) = break_rate_jump(kind, doses, dose_inf_dual, topology) {
                add_rate(&mut rates, ch, minus_r);
                ends.push((dual, ch, T::from_f64(0.0) - minus_r));
            }
        }
    }
    let at_t = T::from_f64(t);
    let mut at = group.last().map_or(at_t, |m| m.1);
    for (dual, ch, r) in ends {
        state = states.flow(state, dual - at, pk, &rates);
        add_rate(&mut rates, ch, r);
        at = dual;
    }
    states.flow(state, at_t - at, pk, &rates)
}

/// Shared early-stop driver for the **dual** SS-equilibration loops (#519; #532 review #9/#10):
/// refresh `cur` from the value parts (`PkNum::val`) of the dual state `u`, decide the stop on
/// the *same* [`crate::dosing::ss_cycle_converged`] criterion the f64 predictor uses
/// (from cycle 1 on), and roll `cur`→`prev` by swap — no per-cycle `O(n_states)` copy. Returns
/// `true` to break. Used by the ODE provider's `equilibrate_ss_state_g` and by
/// `equilibrate_ss_g`'s singular-`I − M` fallback (here) so the dual convergence logic lives in
/// **one** place. Since #908 the analytical walk reaches this only when no periodic steady state
/// exists; its ordinary path is the exact `(I − M)⁻¹·b` solve, which has no cycles to stop.
///
/// **Why decide on the value parts, not the derivative tails** (#532 review #2/#3): the goal is
/// not a fully-converged sensitivity — it is a gradient *consistent with the value the optimizer
/// is handed*. Stopping on the value parts makes the dual break on the *same cycle* the f64
/// predictor would, so the returned dual state is exactly the AD derivative of the truncated f64
/// value: `grad = ∂(truncated value)/∂θ`, with no value/gradient mismatch to stall the outer
/// line search. The variational recursion shares the value iteration's monodromy, so the
/// derivative tails contract at the same geometric rate — but they lag the value by a constant
/// few cycles, so a small tail (~`1e-8` on a stressed scale-separated model, measured by the
/// pre-#2093 `ode_provider_ss_nonlinear_fallback_early_stop_matches_full_budget`, retired in
/// #2093) survives the value stop.
/// That residual is
/// 3–4 orders below the `1e-3` gradient-validation tolerance and NONMEM's SE-matching precision,
/// so the surviving gradient is faithful for every reported purpose; chasing it to zero would
/// add a constant per-evaluation cost on the gradient hot path for no observable benefit. A
/// ULP-level disagreement between the separate f64 and dual value arithmetics can at most shift
/// the stop by ±1 cycle, i.e. by the converged increment (≤ `1e-12` relative).
pub fn ss_dual_cycle_should_stop<T: PkNum>(
    cycle: usize, u: &[T], cur: &mut Vec<f64>, prev: &mut Vec<f64>, prev_t: &mut Vec<T>,
) -> bool {
    if T::RECORDS_BRANCHES {
        return ss_cycle_converged_recorded(cycle, u, prev_t);
    }
    for (c, x) in cur.iter_mut().zip(u) {
        *c = x.plain();
    }
    if cycle > 0
        && crate::dosing::ss_cycle_converged(cur, prev, crate::dosing::SS_EQUILIBRATION_TOL)
    {
        return true;
    }
    std::mem::swap(cur, prev);
    false
}

/// [`crate::dosing::ss_cycle_converged`] for a recording type (#2949): the same mixed
/// `atol`/`rtol` test on the increment, spelled in `T` so each comparison is a guard the plan
/// checks, not a value read that fails the recording. `prev` is the previous cycle's state as
/// `T` (it moves with the point, so it cannot be a constant). A non-finite state never
/// converges, as in the `f64` test.
fn ss_cycle_converged_recorded<T: PkNum>(cycle: usize, u: &[T], prev: &mut Vec<T>) -> bool {
    use crate::sens::num::BranchCmp as B;
    #[cfg(any(test, feature = "test-support"))]
    if crate::dosing::force_full_ss_equilibration() {
        prev.clear();
        prev.extend_from_slice(u);
        return false;
    }
    let converged = cycle > 0 && prev.len() == u.len() && {
        let tol = T::from_f64(crate::dosing::SS_EQUILIBRATION_TOL);
        u.iter().all(|x| x.br_abs_lt(f64::INFINITY)) && {
            let mut max_mag = T::from_f64(0.0);
            for x in u {
                let a = x.abs();
                max_mag = T::select_if(B::Gt, a, max_mag, a, max_mag);
            }
            let atol = tol * max_mag;
            u.iter()
                .zip(prev.iter())
                .all(|(&a, &b)| (a - b).abs().br_cmp(B::Le, tol * a.abs() + atol))
        }
    };
    if !converged {
        prev.clear();
        prev.extend_from_slice(u);
    }
    converged
}

/// One pulse of an `SS=1` dose: a bolus with its `F`, or its infusion.
fn pulse_g<T: PkNum>(d: &DoseEvent, inf: Option<(T, T)>, pk: &PkDual<T>) -> Pulse<T> {
    if d.rate > 0.0 && d.duration > 0.0 {
        let (rate, dur) = infusion_window_g(d, inf);
        Pulse::Infusion(rate, dur)
    } else {
        Pulse::Bolus(pk.f * T::from_f64(d.amt))
    }
}

/// How long the newest pulse has been in at a lagged steady-state record: `II − lag`, carrying
/// the lag's derivatives, and past `lag ≥ II` the instant after the pulse, which moves with
/// nothing (`dosing::ss_seed_phase`). One gate, here: it is also what drops the derivative
/// there (#1229, "two redundant gates cover for each other").
fn seed_phase_g<T: PkNum>(ii: f64, lag: T) -> T {
    let phase = T::from_f64(ii) - lag;
    if phase.br_cmp_c(crate::sens::num::BranchCmp::Gt, 0.0) {
        phase
    } else {
        T::from_f64(0.0)
    }
}

/// The concentration an observation reads from the walk's state, `amount / v` on the
/// central compartment, floored at zero (#2039, #2104); `None`: the system is empty. `cl` and
/// `v` are the observation's own parameters.
///
/// - A degenerate `CL` or `V` ([`cl_or_v_degenerate`]: non-positive or `+inf`) reads
///   0, as the superposition closed forms drop a dose with such parameters (#2104).
/// - A `NaN` amount is kept. The walk used to test `v > 0.0`, which is false for a
///   `NaN`, and floor with `f64::max`, which discards one, so a subject whose `CL` or
///   `V` was `NaN` from some record on was served a prediction of 0 there and scored
///   against it with a finite objective. Superposition keeps the `NaN` since #1399, and
///   so does the ODE engine.
/// - A `NaN` `CL` or `V` reads `NaN` once a dose has arrived in the current reset segment
///   (`dosed`) or any compartment holds drug (#2104). Usually the propagation step has
///   already turned the state `NaN`, but an observation that sits on a dose's arrival
///   has no elapsed time behind it: after a bolus the state is the dose itself, finite,
///   and at the start of a zero-order infusion it is still all zeros, since an infusion
///   makes no instantaneous jump. Superposition serves `NaN` at both, since every
///   arrived dose contributes `NaN` (`pk::single_dose_concentration` says so explicitly,
///   rather than leaving it to each closed form's arithmetic at `τ = 0`) — hence `dosed`,
///   not the state alone. The state half covers an `SS=1` record seeded ahead of its
///   lagged arrival, which superposition also sums. Before any dose, superposition has
///   nothing to sum and both serve 0.
/// - A negative concentration clamps to 0 and its derivatives vanish there, so the
///   dual path is consistent with the objective.
#[inline]
pub fn observe_central_g<T: PkNum>(amount: Option<T>, cl: T, v: T, dosed: bool) -> T {
    use crate::sens::num::BranchCmp as B;
    if cl_or_v_degenerate_g(cl, v) {
        return T::from_f64(0.0);
    }
    if cl.br_is_nan() || v.br_is_nan() {
        // Through `nan_jet`, not a bare `NaN`: see `dose_override_g`.
        return if dosed || amount.is_some() {
            crate::sens::one_cpt::nan_jet(cl * v)
        } else {
            T::from_f64(0.0)
        };
    }
    let Some(amount) = amount else { return T::from_f64(0.0) };
    let conc = amount / v;
    // `<` is false for a `NaN`, which therefore passes through.
    if conc.br_cmp_c(B::Lt, 0.0) {
        T::from_f64(0.0)
    } else {
        conc
    }
}

/// The event walk of the 1–3 compartment models: the concentration at every observation,
/// parallel to `subject.obs_times`.
///
/// `pk_at_dose` / `pk_at_obs` / `pk_at_pk_only` are the **per-event** PK params,
/// already seeded as `T` (parallel to `subject.doses` / `obs_times` /
/// `pk_only_times`). The walk carries dual amounts across boundaries and switches
/// to each event's params, so IOV / time-varying covariates are exact; SS doses
/// equilibrate per-event. Resets (EVID 3/4) zero the dual state; infusions are
/// applied through the bounds.
///
/// The `f64` instantiation is the production walk (`pk::event_driven`).
pub fn event_driven_sens_g<T: PkNum>(
    pk_model: PkModel, subject: &Subject, schedule: &EventSchedule, pk_at_dose: &[PkDual<T>],
    pk_at_obs: &[PkDual<T>], pk_at_pk_only: &[PkDual<T>],
) -> Vec<T> {
    // Fixed-dose entrypoint: the walk reads `subject.doses` directly and carries no
    // modeled-window duals. Modeled-`RATE` subjects use
    // [`event_driven_sens_with_doses_g`] with resolved `eff_doses` + per-dose duals.
    event_driven_sens_with_doses_g(
        pk_model,
        subject,
        schedule,
        &subject.doses,
        &[],
        &[],
        pk_at_dose,
        pk_at_obs,
        pk_at_pk_only,
    )
}

/// As [`event_driven_sens_g`] but with **resolved** `eff_doses` (concrete
/// `rate`/`duration`) and per-dose modeled-infusion duals `dose_inf_dual` (#486).
/// The fixed path passes `&subject.doses` + `&[]`; the modeled-`RATE=-1/-2` path
/// resolves each dose to `f64` (so the schedule's break times and the active-window
/// checks are correct) and supplies `Some((rate_bare, dur_bare))` per modeled dose
/// so the rate magnitude and the moving infusion-end boundary carry their PK-param
/// jets. `eff_doses` / `dose_inf_dual` / `dose_lag_dual` are parallel to `subject.doses`
/// (`dose_inf_dual` may be empty, treated as all-`None`).
///
/// `dose_lag_dual[k]` is dose `k`'s lagtime as a dual (#486). A model with an estimated
/// `ALAG` makes each dose *arrival* a moving boundary, exactly as `D`/`R` makes the
/// infusion *end* one; the walk threads both through the dual sub-interval lengths.
/// Empty ⇒ the model carries no lagtime and every arrival is a fixed break.
#[allow(clippy::too_many_arguments)]
pub fn event_driven_sens_with_doses_g<T: PkNum>(
    pk_model: PkModel, subject: &Subject, schedule: &EventSchedule, eff_doses: &[DoseEvent],
    dose_lag_dual: &[T], dose_inf_dual: &[Option<(T, T)>], pk_at_dose: &[PkDual<T>],
    pk_at_obs: &[PkDual<T>], pk_at_pk_only: &[PkDual<T>],
) -> Vec<T> {
    event_walk_g(
        pk_model,
        subject,
        schedule,
        eff_doses,
        dose_lag_dual,
        dose_inf_dual,
        pk_at_dose,
        pk_at_obs,
        pk_at_pk_only,
        &[],
    )
    .0
}

/// A concentration to be read once the walk's states are known: where it goes, the central
/// amount's place among the walk's results (`None`: empty) and what [`observe_central_g`] takes.
struct Reading<T> {
    to: ReadTo,
    amount: Option<usize>,
    cl: T,
    v: T,
    dosed: bool,
}

enum ReadTo {
    Obs(usize),
    Readout(usize),
}

/// [`event_driven_sens_with_doses_g`] with dense `readouts` (#3423), sorted
/// (`readouts::readouts_sorted`): `(predictions, readouts)`, a readout `NaN` where the walk
/// returns before reading it. They branch off the walk's states, so the predictions are the
/// same with or without them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn event_walk_g<T: PkNum>(
    pk_model: PkModel, subject: &Subject, schedule: &EventSchedule, eff_doses: &[DoseEvent],
    dose_lag_dual: &[T], dose_inf_dual: &[Option<(T, T)>], pk_at_dose: &[PkDual<T>],
    pk_at_obs: &[PkDual<T>], pk_at_pk_only: &[PkDual<T>], readouts: &[Readout],
) -> (Vec<T>, Vec<T>) {
    let n_obs = subject.obs_times.len();
    let mut preds = vec![T::from_f64(0.0); n_obs];
    let mut read_out = vec![T::from_f64(f64::NAN); readouts.len()];
    if n_obs == 0 || schedule.events.is_empty() || !walk_supports(pk_model) {
        return (preds, read_out);
    }
    let topology = pk_model.topology();
    let infuses = |d: &DoseEvent| d.rate > 0.0 && d.duration > 0.0;
    let pks = pk_at_dose.iter().chain(pk_at_obs).chain(pk_at_pk_only);
    let mut states = ModalStates::over(pk_model, eff_doses.iter().any(infuses), pks);

    // Whether a modeled dose infuses at all is read off its resolved `eff_doses` entry, a plain
    // value: a recording keeps it as the structure, with no guard of its own. A window that
    // overflows (`D = TVD1·e^η` at an `η` an EBE search's runaway step reaches) resolves to
    // `rate = amt/∞ = 0`, a dose that does not infuse, and that recording then served every
    // finite window as one that does not either — predictions near zero, and an objective the
    // inner search could not leave (#3033's `ADVAN1` anchor). The same decision taken on the
    // dual window is recorded as the guard; here, at the recording's own point, it is the
    // resolved dose's (`resolve_eff_doses` divides the same values).
    if T::RECORDS_BRANCHES {
        use crate::sens::num::BranchCmp as B;
        for &(rate, dur) in dose_inf_dual.iter().flatten() {
            let _infuses = rate.br_cmp_c(B::Gt, 0.0) && dur.br_cmp_c(B::Gt, 0.0);
        }
    }

    // #3033: a modeled window whose end moves with the inputs is walked without a break at its
    // end (`walked_ends`). The rest of the walk sees its dose as a zero-length, zero-rate one —
    // no window, no end, no rate of its own in `active_rates_g` — and each sub-interval of its
    // window adds the rate where the end leaves it on (`walk_cut`). The arrival is still the
    // dose event it was.
    let walked = walked_ends(subject, schedule, eff_doses, dose_lag_dual, dose_inf_dual, pk_model);
    let (walk_doses, walk_inf);
    let (eff_doses, dose_inf_dual): (&[DoseEvent], &[Option<(T, T)>]) = if walked.is_empty() {
        (eff_doses, dose_inf_dual)
    } else {
        walk_doses = eff_doses
            .iter()
            .enumerate()
            .map(|(k, d)| {
                let mut d = d.clone();
                if walked.iter().any(|w| w.dose == k) {
                    d.rate = 0.0;
                    d.duration = 0.0;
                }
                d
            })
            .collect::<Vec<_>>();
        walk_inf = (0..eff_doses.len())
            .map(|k| {
                if walked.iter().any(|w| w.dose == k) {
                    None
                } else {
                    dose_inf_dual.get(k).copied().flatten()
                }
            })
            .collect::<Vec<_>>();
        (&walk_doses, &walk_inf)
    };

    // A recording keeps the order of the walk's breaks, which the lagged arrivals and the
    // infusion window ends (moving with a lag, a modeled `D`/`R` or `F`) decide: each adjacent
    // pair's relation (earlier, or tied) is a guard on the recorded times (#2786).
    if T::RECORDS_BRANCHES
        && (!dose_lag_dual.is_empty() || dose_inf_dual.iter().any(Option::is_some))
    {
        use crate::sens::num::BranchCmp as B;
        let arrival = |k: usize| -> T {
            let t = eff_doses[k].time;
            dose_lag_dual.get(k).map_or_else(
                || T::from_f64(t + schedule.dose_lagtimes[k]),
                |&lag| T::from_f64(t) + lag,
            )
        };
        let mut breaks: Vec<(T, f64)> = schedule
            .events
            .iter()
            .map(|ev| match ev.kind {
                EventKind::Dose => (arrival(ev.orig_idx), ev.time),
                _ => (T::from_f64(ev.time), ev.time),
            })
            .collect();
        let last_event = schedule.events.last().map_or(f64::NEG_INFINITY, |ev| ev.time);
        for (k, d) in eff_doses.iter().enumerate() {
            if d.rate > 0.0 && d.duration > 0.0 {
                let dur = dose_inf_dual
                    .get(k)
                    .copied()
                    .flatten()
                    .map_or(T::from_f64(d.duration), |(_, w)| w);
                let end_v = d.time + schedule.dose_lagtimes[k] + d.duration;
                breaks.push((arrival(k) + dur, end_v));
            }
            // An SS infusion's earlier pulses: how many still run at the record, and where each
            // stops, up to the first past the last event (the later ones stop after that one).
            // Without it, a pulse that ends after the walk would be free to end inside it.
            if d.ss && d.rate > 0.0 && d.duration > 0.0 {
                let lag = schedule.dose_lagtimes[k];
                let ends = crate::dosing::ss_residual_ends(d, lag, 1.0);
                let dur = dose_inf_dual.get(k).copied().flatten();
                let dur = dur.map_or(T::from_f64(d.duration), |(_, w)| w);
                let lag = dose_lag_dual.get(k).copied().unwrap_or(T::from_f64(lag));
                let (first, n) = crate::dosing::ss_residual_infusions_g(d, lag, dur);
                for j in ends.count_ending_after(last_event).saturating_sub(1)..n {
                    let e = T::from_f64(d.time) + first - T::from_f64(j as f64 * d.ii);
                    breaks.push((e, ends.end(j)));
                }
            }
        }
        breaks.sort_by(|a, b| a.1.total_cmp(&b.1));
        for w in breaks.windows(2) {
            let ((a, av), (b, bv)) = (w[0], w[1]);
            let cc = if av < bv { B::Lt } else { B::Eq };
            if !a.br_cmp(cc, b) {
                return (preds, read_out);
            }
        }
    }
    let mut state: Option<At<T>> = None;
    let mut cur_t = schedule.events[0].time;
    let mut reset_floor = f64::NEG_INFINITY;
    // The breaks that coincide at the instant the last interval ended at, when any do: the
    // walk's position there is the last of them, and a bolus landing in the group arrives
    // at its own break.
    let mut edge: Option<EdgeGroup<T>> = None;
    // Whether a dose has arrived since the last reset — `observe_central_g`'s `dosed`.
    let mut dosed = false;

    // Parameters for the interval ENDING at each event (#1073): a record governs itself, a
    // non-record (the lagged arrival, which only subdivides the interval the next record
    // terminates) takes the next record ahead, and the trailing tail keeps the last record. The
    // one rule all engines share.
    let governing_record = crate::dosing::governing_record_indices(schedule.events.len(), |i| {
        crate::pk::event_driven::is_record(schedule.events[i].kind)
    });
    // The dose list indexed once per walk — the schedule's own when `eff_doses` are the doses
    // it was built from — so no interval, arrival or observation rescans it (#2754).
    let rates_valid = schedule.rates_valid_for(eff_doses);
    let dose_index = schedule.dose_index_for(eff_doses, rates_valid);
    let rates_known = rates_valid && dose_inf_dual.iter().all(Option::is_none);

    let record_pk =
        |q: usize| record_pk_at_g(schedule.events[q], pk_at_dose, pk_at_obs, pk_at_pk_only);
    // A readout in a stretch a reset ends keeps its own session's record (#3423); the walk keeps
    // `governing_record`.
    let readout_record = if readouts.is_empty() {
        Vec::new()
    } else {
        crate::pk::readouts::session_governing(
            &governing_record,
            |i| crate::pk::event_driven::is_record(schedule.events[i].kind),
            |i| schedule.events[i].kind == EventKind::Reset,
        )
    };
    let mut readings: Vec<Reading<T>> = Vec::new();
    // The readouts `due`, off `state` at `at`: a branch of the walk under `pk`.
    let read_branch = |due: std::ops::Range<usize>,
                       states: &mut ModalStates<T>,
                       readings: &mut Vec<Reading<T>>,
                       (mut state, mut at): (Option<At<T>>, f64),
                       pk: &PkDual<T>,
                       reset_floor: f64,
                       dosed: bool| {
        for k in due {
            let t = readouts[k].time;
            if t > at {
                state = propagate_bounds_g(
                    states,
                    state,
                    &crate::pk::event_driven::compute_propagation_bounds(at, t, &dose_index),
                    pk,
                    topology,
                    eff_doses,
                    &schedule.dose_lagtimes,
                    dose_lag_dual,
                    dose_inf_dual,
                    reset_floor,
                    &dose_index,
                    &[],
                    false,
                    false,
                    &walked,
                    None,
                )
                .0;
                at = t;
            }
            let amount = state.as_ref().map(|s| states.read(s));
            let (to, cl, v) = (ReadTo::Readout(k), pk.cl, pk.v);
            readings.push(Reading { to, amount, cl, v, dosed });
        }
    };
    let mut cursor = ReadoutCursor::new(readouts);
    // The parameters an `After` readout at `cur_t` reads with: the last event's there. Those due
    // before the first event read the empty system.
    let mut last_pk = governing_record[0].map(record_pk);
    if let Some(pk) = &last_pk {
        let (due, from) = (cursor.take_through(cur_t, false), (None, f64::INFINITY));
        read_branch(due, &mut states, &mut readings, from, pk, reset_floor, dosed);
    }

    for (i, ev) in schedule.events.iter().enumerate() {
        T::chunk_mark();
        if ev.time > cur_t && !readouts.is_empty() {
            // Entering `(cur_t, ev.time]`: the `After` reads at `cur_t` off the walk's state,
            // then a branch through this interval under the record governing it.
            if let (Some(pk), Some(q)) = (&last_pk, readout_record[i]) {
                let (due, from) = (cursor.take_through(cur_t, true), states.branch(&state));
                read_branch(due, &mut states, &mut readings, (from, cur_t), pk, reset_floor, dosed);
                let (due, pk) = (cursor.take_through(ev.time, false), record_pk(q));
                let from = (states.branch(&state), cur_t);
                read_branch(due, &mut states, &mut readings, from, &pk, reset_floor, dosed);
            }
        }
        if ev.kind == EventKind::Reset {
            state = None;
            // A dose at this time finds no interval in between that would set it anew (#3760).
            edge = None;
            cur_t = ev.time;
            reset_floor = ev.time;
            dosed = false;
            continue;
        }
        // The record terminating this interval — itself for a record, the next one
        // ahead for a lagged arrival (#1073). Mirrors the value walk exactly.
        // `None` only for a subject with no record anywhere in the walk, which the
        // `n_obs == 0` early return above has already handled.
        let pk_now = governing_record[i]
            .map_or_else(|| pk_for_g(*ev, pk_at_dose, pk_at_obs, pk_at_pk_only), record_pk);

        if ev.time > cur_t {
            let bounds = &schedule.bounds_per_interval[i - 1];
            // A covariate-change record at either edge of the interval: its breaks cross on the
            // side of it the value path puts them (see `propagate_bounds_g`).
            let rec_left = schedule.events[..i]
                .iter()
                .rev()
                .take_while(|e| e.time == cur_t)
                .any(|e| e.kind == EventKind::PkOnly);
            let rec_right = schedule.events[i..]
                .iter()
                .take_while(|e| e.time == ev.time)
                .any(|e| e.kind == EventKind::PkOnly);
            let known = schedule.rates_per_interval.get(i - 1).filter(|_| rates_known);
            (state, edge) = propagate_bounds_g(
                &mut states,
                state,
                bounds,
                &pk_now,
                topology,
                eff_doses,
                &schedule.dose_lagtimes,
                dose_lag_dual,
                dose_inf_dual,
                reset_floor,
                &dose_index,
                &[],
                rec_left,
                rec_right,
                &walked,
                known.map(Vec::as_slice),
            );
            cur_t = ev.time;
        }

        match ev.kind {
            EventKind::DoseRecord => {
                // The dose row: a record, so the interval ending here took its
                // snapshot above. State jumps at the arrival, not here (#1073).
                let d = &eff_doses[ev.orig_idx];
                let lag = schedule.dose_lagtimes[ev.orig_idx];
                if crate::dosing::ss_seeded_at_record(d, lag) {
                    let lag_dual =
                        dose_lag_dual.get(ev.orig_idx).copied().unwrap_or_else(|| T::from_f64(lag));
                    let inf = dose_inf_dual.get(ev.orig_idx).copied().flatten();
                    let (pk, phase) = (&pk_at_dose[ev.orig_idx], seed_phase_g(d.ii, lag_dual));
                    state = states.steady(pk, d.cmt_idx(), &pulse_g(d, inf, pk), d.ii, phase);
                }
            }
            EventKind::Dose => {
                let d = &eff_doses[ev.orig_idx];
                // The value walk's reset gate (#1588, #1587): a dose wiped by an `SS=1`
                // record or recorded before the EVID=3/4 reset in force has no arrival. Its
                // lag needs no separate suppression here — the walk threads `∂/∂lag`
                // through the dual sub-interval lengths on either side of the arrival, and
                // with no jump between them the two flows compose to one fixed-length flow.
                if !crate::ode::predictions::ResetGate::at_segment_indexed(
                    &dose_index,
                    eff_doses,
                    reset_floor,
                    ev.time,
                )
                .live(eff_doses, ev.orig_idx)
                {
                    continue;
                }
                dosed = true;
                // A walked window's rate is added by its sub-intervals (`walk_cut`): its zeroed
                // dose here is no bolus.
                if walked.iter().any(|w| w.dose == ev.orig_idx) {
                    continue;
                }
                // Dose attributes belong to the dose row, so `F` and the SS
                // equilibration read that row's snapshot — never `pk_now`, which
                // after #1073 is the next record's (#1073).
                let dose_pk = pk_at_dose[ev.orig_idx];
                let lag = schedule.dose_lagtimes[ev.orig_idx];
                let bolus = d.rate <= 0.0;
                let cmt_idx = d.cmt_idx();
                assert!(
                    !bolus || cmt_idx < topology.n_states,
                    "event-driven PK: dose into compartment {} but model has {} states \
                     (cmt is 1-based) — should have been rejected by `check_dose_compartments`",
                    d.cmt_raw(),
                    topology.n_states
                );
                // The walk stands at the group's last break, this dose arrived at its own: it
                // has been in the body for the gap between them.
                let gap =
                    edge.as_ref().filter(|e| e.last != BrkKind::Onset(ev.orig_idx)).map(|e| {
                        let own = match dose_lag_dual.get(ev.orig_idx) {
                            Some(&lag_d) => T::from_f64(d.time) + lag_d,
                            None => T::from_f64(d.time + lag),
                        };
                        e.pos - own
                    });
                let none = [None; 4];
                let mut landed = false;
                // The exact complement of the `DoseRecord` seed above, read from the same
                // predicate: the walk must not both seed and re-equilibrate (which would
                // discard the propagation), nor do neither.
                if crate::dosing::ss_equilibrates_at_arrival(d, lag) {
                    // The train at its newest pulse, a bolus in; an infusion's windows are the
                    // walk's to carry on.
                    let inf = dose_inf_dual.get(ev.orig_idx).copied().flatten();
                    let (pulse, now) = (pulse_g(d, inf, &dose_pk), T::from_f64(0.0));
                    state = states.steady(&dose_pk, cmt_idx, &pulse, d.ii, now);
                    // Where there is none, this dose lands on the empty system: what a lagged
                    // one, seeded at its record, finds at its arrival.
                    landed = bolus && state.is_some();
                } else if let Some(gap) = gap.filter(|_| bolus) {
                    state = states.flow(state, T::from_f64(0.0) - gap, &pk_now, &none);
                }
                if bolus {
                    if !landed {
                        let amount = dose_pk.f * T::from_f64(d.amt);
                        state = Some(states.bolus(state, cmt_idx, amount, &pk_now));
                    }
                    if let Some(gap) = gap {
                        state = states.flow(state, gap, &pk_now, &none);
                    }
                }
            }
            EventKind::Obs => {
                // **Observation sitting exactly on a moving boundary** (#486) — a dose arrival
                // `t + ALAG`, or an infusion end `t + ALAG + D`.
                //
                // The walk propagates *through* such a boundary, so `state` here is the state at
                // the boundary, `x(bound(p))` — which is what every later event needs. But an
                // observation's clock time does **not** move with the parameters. Reading it here
                // differentiates along the boundary and adds a spurious `ẋ·∂bound/∂p`, giving a
                // value that is not even a subgradient in general.
                //
                // Correct it by stepping a **copy** of the state back across the zero-length
                // sliver `Δ = bound(p) − t_obs`, under the rate set of the segment immediately
                // *before* the sample (`strict_start`). `Δ` has value 0 but a live jet, so the
                // step leaves the prediction's *value* untouched and removes exactly the
                // along-the-boundary term from its derivatives — to second order, since the dual
                // carries it. The main walk's state is untouched, so later observations keep the
                // boundary sensitivity they need.
                //
                // What comes out is the **one-sided** derivative of the branch that production's
                // own event ordering uses to define the value here: `Dose` before `Obs` (the dose
                // has landed), and the infusion-end break *after* `Obs` (the infusion is still
                // contributing). That is the same convention — and the same number — the ODE
                // engine's jump/saltation sensitivities produce, which is what the ODE-twin
                // equivalence tests pin. A bolus deposited at this very instant is lifted off
                // before the step and put back after: it does not decay across a zero-length
                // window.
                let on_record = || {
                    let mut here = schedule.events[..i].iter().rev();
                    here.find(|e| e.time != ev.time || e.kind == EventKind::PkOnly)
                        .is_some_and(|e| e.time == ev.time)
                };
                let amount = match obs_boundary_correction(
                    eff_doses,
                    &schedule.dose_lagtimes,
                    dose_lag_dual,
                    dose_inf_dual,
                    reset_floor,
                    ev.time,
                    &dose_index,
                ) {
                    // Where the sample sits on a covariate-change record too, the walk stands at
                    // the record, with the arrivals crossed and the window ends still ahead,
                    // which is the reading's convention already.
                    Some((delta, strict_start)) if !on_record() => {
                        // Several breaks at this instant: each end's effect is its own.
                        let here: Vec<_> = collect_breaks(
                            Some(ev.time),
                            Some(ev.time),
                            eff_doses,
                            &schedule.dose_lagtimes,
                            dose_lag_dual,
                            dose_inf_dual,
                            reset_floor,
                            &dose_index,
                            &[],
                        )
                        .into_iter()
                        .filter(|m| m.0 == ev.time)
                        .collect();
                        let group = here.len() >= 2;
                        let rates = active_rates_g(
                            eff_doses,
                            &schedule.dose_lagtimes,
                            dose_inf_dual,
                            topology,
                            reset_floor,
                            (ev.time, ev.time),
                            strict_start && !group,
                            &dose_index,
                        );
                        let from = states.branch(&state);
                        let at_sample = if group {
                            obs_group_reading(
                                &mut states,
                                from,
                                &here,
                                ev.time,
                                rates,
                                eff_doses,
                                dose_inf_dual,
                                &pk_now,
                                topology,
                            )
                        } else {
                            states.flow(from, T::from_f64(0.0) - delta, &pk_now, &rates)
                        };
                        at_sample.map(|s| states.read(&s))
                    }
                    _ => state.as_ref().map(|s| states.read(s)),
                };
                let (to, cl, v) = (ReadTo::Obs(ev.orig_idx), pk_now.cl, pk_now.v);
                readings.push(Reading { to, amount, cl, v, dosed });
            }
            EventKind::PkOnly => {}
            EventKind::Reset => unreachable!("Reset handled before pk_for_g above"),
        }
        last_pk = Some(pk_now);
    }
    // Readouts at or past the last event, under the last record.
    if let Some(pk) = &last_pk {
        let (due, from) = (cursor.rest(), (state, cur_t));
        read_branch(due, &mut states, &mut readings, from, pk, reset_floor, dosed);
    }

    let of: Vec<usize> = (0..readings.len()).filter(|&k| readings[k].amount.is_some()).collect();
    let read = states.finish_with(&mut |i, x| {
        let r = &readings[of[i]];
        observe_central_g(Some(x), r.cl, r.v, r.dosed)
    });
    for r in readings {
        let empty = || observe_central_g(None, r.cl, r.v, r.dosed);
        let c = r.amount.map_or_else(empty, |i| read[i]);
        match r.to {
            ReadTo::Obs(j) => preds[j] = c,
            ReadTo::Readout(k) => read_out[k] = c,
        }
    }
    (preds, read_out)
}

/// 1-cpt convenience wrapper around [`event_driven_sens_g`] (maps `oral` to the
/// `PkModel` and lifts [`OneCptPk`] to [`PkDual`]). Kept for the focused 1-cpt
/// tests and terse 1-cpt callers.
#[cfg(test)]
pub fn event_driven_sens_one_cpt_g<T: PkNum>(
    oral: bool, subject: &Subject, schedule: &EventSchedule, pk_at_dose: &[OneCptPk<T>],
    pk_at_obs: &[OneCptPk<T>], pk_at_pk_only: &[OneCptPk<T>],
) -> Vec<T> {
    let pk_model = if oral { PkModel::OneCptOral } else { PkModel::OneCptIv };
    let dose: Vec<PkDual<T>> = pk_at_dose.iter().map(|p| p.to_pk_dual()).collect();
    let obs: Vec<PkDual<T>> = pk_at_obs.iter().map(|p| p.to_pk_dual()).collect();
    let only: Vec<PkDual<T>> = pk_at_pk_only.iter().map(|p| p.to_pk_dual()).collect();
    event_driven_sens_g(pk_model, subject, schedule, &dose, &obs, &only)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::pk::event_driven::event_driven_predictions;
    use crate::sens::dual2::Dual2;
    use crate::types::{PkModel, PkParams, PK_IDX_CL, PK_IDX_KA, PK_IDX_V};

    fn pk_of(cl: f64, v: f64, ka: f64) -> PkParams {
        let mut p = PkParams::default();
        p.values[PK_IDX_CL] = cl;
        p.values[PK_IDX_V] = v;
        p.values[PK_IDX_KA] = ka;
        p
    }

    // ── The record convention in the twin (#1073) ─────────────────────────

    /// A `PkDual` whose `cl` carries the seed jet, everything else constant.
    fn pk_dual_cl_var(cl: f64, v: f64, seed: bool) -> PkDual<Dual2<1>> {
        PkDual {
            cl: if seed { Dual2::var(cl, 0) } else { Dual2::constant(cl) },
            v: Dual2::constant(v),
            q: Dual2::constant(0.0),
            v2: Dual2::constant(0.0),
            ka: Dual2::constant(0.0),
            q3: Dual2::constant(0.0),
            v3: Dual2::constant(0.0),
            f: Dual2::constant(1.0),
        }
    }

    /// The dual walk's VALUE path must equal the production closed-form walk exactly,
    /// and its `∂f/∂CL` must equal a central finite difference **of production**, on a
    /// subject whose lagged arrival crosses a time-varying covariate (#1073).
    ///
    /// This is the oracle `Dual2`-vs-FD parity cannot supply. FD parity perturbs the
    /// twin's *own* value path, so if the twin resolved a segment to a different record
    /// than production does, both its value and its derivative move together and agree
    /// on the wrong answer. Only production is an independent reference — and here it
    /// is one on both counts: the value pins the resolution, and differentiating
    /// w.r.t. the LAST record's `CL` pins *which* record the `(dose row, arrival]`
    /// segment resolved to (a twin still reading the dose row would report a
    /// materially smaller sensitivity, because that segment's decay would no longer
    /// depend on `CL_C` at all).
    #[test]
    fn dual_walk_value_and_grad_match_production_across_a_lagged_arrival() {
        use crate::pk::event_driven::EventSchedule;
        use crate::types::{DoseEvent, PK_IDX_LAGTIME};

        let (v, cl_a, cl_c, lag) = (100.0, 20.0, 5.0, 3.0);
        //   t=0  bolus 1000 (CL_A)   t=5 obs (CL_A)
        //   t=6  dose row, bolus 500, ALAG=3 -> arrival at t=9   t=10 obs (CL_C)
        // The `(6, 9]` segment is governed by the t=10 record, not the t=6 dose row.
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
            DoseEvent::new(6.0, 500.0, 1, 0.0, false, 0.0),
        ];
        let subject = crate::types::Subject {
            id: "1".into(),
            doses: doses.clone(),
            obs_times: vec![5.0, 10.0],
            observations: vec![0.0; 2],
            obs_cmts: vec![1; 2],
            cens: vec![0; 2],
            ..Default::default()
        };

        let production = |cl_c: f64| -> Vec<f64> {
            let mut pk_d0 = pk_of(cl_a, v, 0.0);
            let mut pk_d1 = pk_of(cl_a, v, 0.0);
            pk_d0.values[PK_IDX_LAGTIME] = 0.0;
            pk_d1.values[PK_IDX_LAGTIME] = lag;
            let pk_dose = vec![pk_d0, pk_d1];
            let pk_obs = vec![pk_of(cl_a, v, 0.0), pk_of(cl_c, v, 0.0)];
            event_driven_predictions(PkModel::OneCptIv, &subject, &pk_dose, &pk_obs, &[])
        };

        let lagtimes = vec![0.0, lag];
        let schedule = EventSchedule::for_subject(&subject, PkModel::OneCptIv, &doses, &lagtimes);
        let pk_at_dose = vec![pk_dual_cl_var(cl_a, v, false), pk_dual_cl_var(cl_a, v, false)];
        // Only the LAST record's CL carries the seed jet.
        let pk_at_obs = vec![pk_dual_cl_var(cl_a, v, false), pk_dual_cl_var(cl_c, v, true)];
        let dual: Vec<Dual2<1>> = event_driven_sens_with_doses_g(
            PkModel::OneCptIv,
            &subject,
            &schedule,
            &doses,
            &[Dual2::constant(0.0), Dual2::constant(lag)],
            &[],
            &pk_at_dose,
            &pk_at_obs,
            &[],
        );

        let prod = production(cl_c);
        for (j, (d, p)) in dual.iter().zip(prod.iter()).enumerate() {
            approx::assert_relative_eq!(d.value, *p, max_relative = 1e-12);
            let _ = j;
        }

        // `∂f/∂CL_C` at the last observation vs a central FD of production.
        let h = 1e-6 * (1.0 + cl_c.abs());
        let fd = (production(cl_c + h)[1] - production(cl_c - h)[1]) / (2.0 * h);
        approx::assert_relative_eq!(dual[1].grad[0], fd, max_relative = 1e-6, epsilon = 1e-12);

        // Non-degeneracy: the sensitivity must be materially nonzero, or "matches FD"
        // would be the trivial 0 == 0 and a twin reading the wrong record would pass.
        assert!(fd.abs() > 1e-3, "fixture is inert: d f / d CL_C = {fd} at the last observation");
    }

    /// #2039 / #2104: the observation readout keeps a `NaN`, in the volume or in the
    /// amount, and floors everything else at 0, on `f64` and on `Dual2`. A degenerate
    /// `CL` or `V` (non-positive or `+inf`) reads 0, as the superposition closed forms
    /// do. A `NaN` `CL` reads `NaN` once any compartment holds drug, and 0 before. A
    /// clamped negative carries no derivative.
    #[test]
    fn observe_central_keeps_a_nan_and_floors_the_rest() {
        let f = |amount: f64, v: f64| observe_central_g::<f64>(Some(amount), 5.0, v, true);
        assert_eq!(f(50.0, 10.0), 5.0);
        assert!(f(50.0, f64::NAN).is_nan(), "a NaN volume is kept");
        assert!(f(f64::NAN, 10.0).is_nan(), "a NaN amount is kept");
        assert_eq!(f(50.0, 0.0), 0.0, "a zero volume reads 0");
        assert_eq!(f(50.0, -5.0), 0.0, "a negative volume reads 0");
        assert_eq!(f(50.0, f64::INFINITY), 0.0, "an infinite volume reads 0");
        assert_eq!(f(-1.0, 10.0), 0.0, "a negative concentration clamps");

        // The clearance half (#2104); `None` is the empty system.
        let g = |read: Option<f64>, cl: f64| observe_central_g::<f64>(read, cl, 10.0, false);
        assert_eq!(g(Some(50.0), 0.0), 0.0, "a zero clearance reads 0");
        assert_eq!(g(Some(50.0), -1.0), 0.0, "a negative clearance reads 0");
        assert_eq!(g(Some(50.0), f64::INFINITY), 0.0, "an infinite clearance reads 0");
        assert!(g(Some(50.0), f64::NAN).is_nan(), "NaN CL on central drug");
        assert!(g(Some(0.0), f64::NAN).is_nan(), "NaN CL on depot drug only");
        assert_eq!(g(None, f64::NAN), 0.0, "NaN CL before any dose reads 0");
        assert!(
            observe_central_g::<f64>(None, f64::NAN, 10.0, true).is_nan(),
            "NaN CL at an infusion's start: arrived, but nothing in the state yet"
        );
        assert_eq!(
            observe_central_g::<f64>(Some(50.0), f64::NAN, -10.0, true),
            0.0,
            "a degenerate V wins over a NaN CL, as superposition's early return does"
        );

        let d = |amount: Dual2<1>, v: Dual2<1>| {
            observe_central_g::<Dual2<1>>(Some(amount), Dual2::constant(5.0), v, true)
        };
        let nan_v = d(Dual2::constant(50.0), Dual2::var(f64::NAN, 0));
        // A `NaN` jet too: a zero one lets the subject escape the `1e20` repel (#2134).
        assert!(
            nan_v.value.is_nan() && nan_v.grad[0].is_nan(),
            "a NaN volume reads NaN with a NaN jet"
        );
        assert!(d(Dual2::var(f64::NAN, 0), Dual2::constant(10.0)).value.is_nan());
        let clamped = d(Dual2::var(-1.0, 0), Dual2::constant(10.0));
        assert_eq!((clamped.value, clamped.grad[0]), (0.0, 0.0));
        let live = d(Dual2::var(50.0, 0), Dual2::constant(10.0));
        assert_eq!((live.value, live.grad[0]), (5.0, 0.1));
    }

    /// #2039: the dual walk serves a `NaN` volume as `NaN`, at the same records as the
    /// production walk, so the gradient path and the value path see the same subject.
    /// It already kept a `NaN` concentration (its floor was `<`, not `f64::max`), but
    /// a `NaN` volume failed its `v > 0` test and read 0, while the production walk
    /// served the `NaN` once #2039 fixed it.
    ///
    /// The fixture reaches all three ways the dual walk reads an observation: the IV
    /// bolus state (slot 0), the oral central slot (slot 1), and the stepped-back copy
    /// `obs_boundary_correction` builds when a record sits on a lagged arrival.
    ///
    /// Mutation (run): restore this walk's inline `if v.val() > 0.0 { .. } else { 0 }`
    /// readout → the `V` rows here die, and the production walk's tests stay green.
    #[test]
    fn dual_walk_serves_a_nan_volume_as_nan_where_production_does() {
        use crate::pk::event_driven::EventSchedule;
        use crate::types::{DoseEvent, PK_IDX_LAGTIME};

        let doses = vec![
            DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 500.0, 1, 0.0, false, 0.0),
        ];
        let subject = crate::types::Subject {
            id: "1".into(),
            doses: doses.clone(),
            obs_times: vec![1.0, 2.0, 4.0, 8.0, 13.0, 24.0],
            observations: vec![0.0; 6],
            obs_cmts: vec![1; 6],
            cens: vec![0; 6],
            ..Default::default()
        };
        let bad_from = 2;
        // `lag = 1` puts the second dose's arrival on the t = 13 record, inside the
        // `NaN` span.
        for (route, model, ka, lag) in [
            ("IV bolus", PkModel::OneCptIv, 0.0, 0.0),
            ("oral", PkModel::OneCptOral, 1.2, 0.0),
            ("IV, record on a lagged arrival", PkModel::OneCptIv, 0.0, 1.0),
        ] {
            let lagtimes = [0.0, lag];
            let lag_dual: Vec<Dual2<1>> = if lag > 0.0 {
                lagtimes.iter().map(|&l| Dual2::constant(l)).collect()
            } else {
                Vec::new()
            };
            // Each route must reach the read it is here for, or the row tests nothing.
            assert_eq!(
                obs_boundary_correction::<Dual2<1>>(
                    &doses,
                    &lagtimes,
                    &lag_dual,
                    &[],
                    0.0,
                    13.0,
                    &crate::dosing::DoseIndex::new(&doses, &lagtimes),
                )
                .is_some(),
                lag > 0.0,
                "{route}: the t = 13 record does not take the read this row is for"
            );
            let pk_dose: Vec<PkParams> = lagtimes
                .iter()
                .map(|&l| {
                    let mut p = pk_of(5.0, 80.0, ka);
                    p.values[PK_IDX_LAGTIME] = l;
                    p
                })
                .collect();
            let schedule = EventSchedule::for_subject(&subject, model, &doses, &lagtimes);
            let with_ka = |p: PkDual<Dual2<1>>| PkDual { ka: Dual2::constant(ka), ..p };
            for (label, cl, v) in [("V", 5.0, f64::NAN), ("CL", f64::NAN, 80.0)] {
                let pk_obs: Vec<PkParams> = (0..6)
                    .map(|j| if j < bad_from { pk_of(5.0, 80.0, ka) } else { pk_of(cl, v, ka) })
                    .collect();
                let production = event_driven_predictions(model, &subject, &pk_dose, &pk_obs, &[]);
                let pk_at_obs: Vec<PkDual<Dual2<1>>> = pk_obs
                    .iter()
                    .map(|p| with_ka(pk_dual_cl_var(p.values[PK_IDX_CL], p.values[PK_IDX_V], true)))
                    .collect();
                let dual: Vec<Dual2<1>> = event_driven_sens_with_doses_g(
                    model,
                    &subject,
                    &schedule,
                    &doses,
                    &lag_dual,
                    &[],
                    &[with_ka(pk_dual_cl_var(5.0, 80.0, false)); 2],
                    &pk_at_obs,
                    &[],
                );
                assert!(
                    production[..bad_from].iter().all(|&p| p > 0.0),
                    "{route}: the records before the NaN read 0, so the fixture is inert: \
                     {production:?}"
                );
                for (j, (d, p)) in dual.iter().zip(production.iter()).enumerate() {
                    assert_eq!(
                        (j >= bad_from, j >= bad_from),
                        (d.value.is_nan(), p.is_nan()),
                        "{route}, {label} = NaN from record {bad_from} on, record {j}: dual {} \
                         vs production {p}",
                        d.value
                    );
                }
            }
        }
    }

    /// Central FD grad + 4-point Hessian of a 2-arg `f64` closure.
    fn fd2(p: [f64; 2], val: impl Fn([f64; 2]) -> f64) -> ([f64; 2], [[f64; 2]; 2]) {
        let h = [1e-6 * (1.0 + p[0].abs()), 1e-6 * (1.0 + p[1].abs())];
        let hh = [1e-4 * (1.0 + p[0].abs()), 1e-4 * (1.0 + p[1].abs())];
        let mut g = [0.0; 2];
        for i in 0..2 {
            let mut up = p;
            up[i] += h[i];
            let mut dn = p;
            dn[i] -= h[i];
            g[i] = (val(up) - val(dn)) / (2.0 * h[i]);
        }
        let mut he = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                let mut pp = p;
                pp[i] += hh[i];
                pp[j] += hh[j];
                let mut pm = p;
                pm[i] += hh[i];
                pm[j] -= hh[j];
                let mut mp = p;
                mp[i] -= hh[i];
                mp[j] += hh[j];
                let mut mm = p;
                mm[i] -= hh[i];
                mm[j] -= hh[j];
                he[i][j] = (val(pp) - val(pm) - val(mp) + val(mm)) / (4.0 * hh[i] * hh[j]);
            }
        }
        (g, he)
    }

    // ── Full the event walk ─────────────────────

    pub fn make_subject(doses: Vec<DoseEvent>, obs_times: Vec<f64>) -> Subject {
        let n_obs = obs_times.len();
        Subject {
            id: "1".into(),
            doses,
            obs_times,
            observations: vec![0.0; n_obs],
            obs_cmts: vec![1; n_obs],
            cens: vec![0; n_obs],
            ..Default::default()
        }
    }

    fn pk_full(cl: f64, v: f64, ka: f64) -> PkParams {
        let mut p = pk_of(cl, v, ka);
        p.values[crate::types::PK_IDX_F] = 1.0;
        p
    }

    fn one_cpt_pk_f64(p: &PkParams) -> OneCptPk<f64> {
        OneCptPk { cl: p.cl(), v: p.v(), ka: p.ka(), f: p.f_bio() }
    }

    /// #375: `active_rates_g` used to answer an unroutable infusion with a silent
    /// `None => {}`, dropping the dose from the **gradient** while the production
    /// value walk (`pk::event_driven::propagate_with_bounds`) panicked on the same
    /// input — so had the value path been made lenient, FOCE/FOCEI would have
    /// differentiated a different dosing history than it predicted. Both walks now
    /// fail the same way; `check_dose_compartments` makes this unreachable from a
    /// validated call, and this test is the direct-call proof that the guard is
    /// still there.
    #[test]
    #[should_panic(expected = "infusion into compartment 2 not supported")]
    fn sens_walk_panics_on_an_unroutable_infusion_like_the_value_walk() {
        // `one_cpt_iv` has a single compartment, so cmt 2 has no rate channel.
        let dose = DoseEvent::new(0.0, 100.0, 2, 20.0, false, 0.0);
        let subject = make_subject(vec![dose], vec![1.0, 4.0]);
        let pk = pk_full(5.0, 50.0, 1.0);
        let schedule = EventSchedule::for_subject(
            &subject,
            PkModel::OneCptIv,
            &subject.doses,
            &[pk.lagtime()],
        );
        let pk_g = one_cpt_pk_f64(&pk);
        let _ = event_driven_sens_one_cpt_g::<f64>(
            false,
            &subject,
            &schedule,
            &[pk_g],
            &vec![pk_g; 2],
            &[],
        );
    }

    /// The `f64` instantiation of the full event walk must reproduce the
    /// production event-driven predictions bit-for-bit across dose kinds — bolus,
    /// infusion, oral, and steady state — so the IOV/TV-cov sensitivity walk is the
    /// same closed form as the f64 predictor, only differentiable.
    #[test]
    fn event_walk_g_matches_production_f64() {
        struct Case {
            oral: bool,
            model: PkModel,
            dose: DoseEvent,
            cl: f64,
            v: f64,
            ka: f64,
        }
        let obs = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 18.0, 24.0];
        let cases = [
            // 1-cpt IV bolus.
            Case {
                oral: false,
                model: PkModel::OneCptIv,
                dose: DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
                cl: 5.0,
                v: 50.0,
                ka: 1.0,
            },
            // 1-cpt IV infusion (rate=25 → 4 h).
            Case {
                oral: false,
                model: PkModel::OneCptIv,
                dose: DoseEvent::new(0.0, 100.0, 1, 25.0, false, 0.0),
                cl: 3.0,
                v: 40.0,
                ka: 1.0,
            },
            // 1-cpt oral bolus into depot (cmt 1).
            Case {
                oral: true,
                model: PkModel::OneCptOral,
                dose: DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
                cl: 4.0,
                v: 30.0,
                ka: 1.2,
            },
            // 1-cpt IV bolus at steady state (II=12).
            Case {
                oral: false,
                model: PkModel::OneCptIv,
                dose: DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0),
                cl: 5.0,
                v: 50.0,
                ka: 1.0,
            },
            // 1-cpt oral bolus at steady state (II=24).
            Case {
                oral: true,
                model: PkModel::OneCptOral,
                dose: DoseEvent::new(0.0, 100.0, 1, 0.0, true, 24.0),
                cl: 4.0,
                v: 30.0,
                ka: 1.2,
            },
        ];

        for (ci, c) in cases.iter().enumerate() {
            let subj = make_subject(vec![c.dose.clone()], obs.clone());
            let pk = pk_full(c.cl, c.v, c.ka);
            let prod = event_driven_predictions(c.model, &subj, &[pk], &vec![pk; obs.len()], &[]);
            let schedule = EventSchedule::for_subject(&subj, c.model, &subj.doses, &[pk.lagtime()]);
            let pk_g = one_cpt_pk_f64(&pk);
            let walk = event_driven_sens_one_cpt_g::<f64>(
                c.oral,
                &subj,
                &schedule,
                &[pk_g],
                &vec![pk_g; obs.len()],
                &[],
            );
            for (j, (&p, &w)) in prod.iter().zip(walk.iter()).enumerate() {
                approx::assert_relative_eq!(w, p, max_relative = 1e-12, epsilon = 1e-12);
                assert!(p >= 0.0, "case {ci} obs {j}: production conc negative");
            }
        }
    }

    fn pk_2cpt(cl: f64, v1: f64, q: f64, v2: f64, ka: f64) -> PkParams {
        let mut p = PkParams::default();
        p.values[PK_IDX_CL] = cl;
        p.values[PK_IDX_V] = v1;
        p.values[crate::types::PK_IDX_Q] = q;
        p.values[crate::types::PK_IDX_V2] = v2;
        p.values[PK_IDX_KA] = ka;
        p.values[crate::types::PK_IDX_F] = 1.0;
        p
    }

    fn pk_dual_2cpt_f64(p: &PkParams) -> PkDual<f64> {
        PkDual {
            cl: p.cl(),
            v: p.v(),
            q: p.q(),
            v2: p.v2(),
            ka: p.ka(),
            q3: 0.0,
            v3: 0.0,
            f: p.f_bio(),
        }
    }

    /// The generic 2-cpt walk (`event_driven_sens_g`) at `f64` must reproduce the
    /// production event-driven predictions across IV bolus, IV infusion, and oral —
    /// confirming the eigen-decomposition propagators match production bit-for-bit.
    #[test]
    fn event_walk_g_2cpt_matches_production_f64() {
        struct Case {
            model: PkModel,
            dose: DoseEvent,
        }
        let obs = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
        let (cl, v1, q, v2, ka) = (3.0, 30.0, 1.5, 40.0, 1.2);
        let cases = [
            Case { model: PkModel::TwoCptIv, dose: DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0) },
            Case {
                model: PkModel::TwoCptIv,
                dose: DoseEvent::new(0.0, 100.0, 1, 20.0, false, 0.0), // 5 h infusion
            },
            Case {
                model: PkModel::TwoCptOral,
                dose: DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            },
        ];
        for (ci, c) in cases.iter().enumerate() {
            let subj = make_subject(vec![c.dose.clone()], obs.clone());
            let pk = pk_2cpt(cl, v1, q, v2, ka);
            let prod = event_driven_predictions(c.model, &subj, &[pk], &vec![pk; obs.len()], &[]);
            let schedule = EventSchedule::for_subject(&subj, c.model, &subj.doses, &[0.0]);
            let pkd = pk_dual_2cpt_f64(&pk);
            let walk = event_driven_sens_g::<f64>(
                c.model,
                &subj,
                &schedule,
                &[pkd],
                &vec![pkd; obs.len()],
                &[],
            );
            for (j, (&p, &w)) in prod.iter().zip(walk.iter()).enumerate() {
                approx::assert_relative_eq!(w, p, max_relative = 1e-12, epsilon = 1e-12);
                assert!(p >= 0.0, "case {ci} obs {j}: production conc negative");
            }
        }
    }

    /// The 2-cpt walk's `Dual2` grad/Hessian (w.r.t. cl, v1) must match FD of the
    /// `f64` walk — the eigen-decomposition propagator differentiates exactly.
    #[test]
    fn event_walk_g_2cpt_dual_matches_fd() {
        let dose = DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
        let obs = vec![4.0];
        let subj = make_subject(vec![dose], obs.clone());
        let (cl, v1, q, v2) = (3.0, 30.0, 1.5, 40.0);
        let schedule = EventSchedule::for_subject(&subj, PkModel::TwoCptIv, &subj.doses, &[0.0]);
        let seed = |cl: Dual2<2>, v1: Dual2<2>| PkDual {
            cl,
            v: v1,
            q: Dual2::<2>::constant(q),
            v2: Dual2::<2>::constant(v2),
            ka: Dual2::<2>::constant(0.0),
            q3: Dual2::<2>::constant(0.0),
            v3: Dual2::<2>::constant(0.0),
            f: Dual2::<2>::constant(1.0),
        };
        let pk_d = seed(Dual2::var(cl, 0), Dual2::var(v1, 1));
        let walk = event_driven_sens_g::<Dual2<2>>(
            PkModel::TwoCptIv,
            &subj,
            &schedule,
            &[pk_d],
            &[pk_d],
            &[],
        );
        let out = walk[0];
        let (g, he) = fd2([cl, v1], |p| {
            let pkd = PkDual { cl: p[0], v: p[1], q, v2, ka: 0.0, q3: 0.0, v3: 0.0, f: 1.0 };
            event_driven_sens_g::<f64>(PkModel::TwoCptIv, &subj, &schedule, &[pkd], &[pkd], &[])[0]
        });
        for i in 0..2 {
            approx::assert_relative_eq!(out.grad[i], g[i], max_relative = 1e-5, epsilon = 1e-9);
            for j in 0..2 {
                approx::assert_relative_eq!(
                    out.hess[i][j],
                    he[i][j],
                    max_relative = 3e-3,
                    epsilon = 1e-7
                );
            }
        }
    }

    fn pk_3cpt(cl: f64, v1: f64, q2: f64, v2: f64, q3: f64, v3: f64, ka: f64) -> PkParams {
        let mut p = PkParams::default();
        p.values[PK_IDX_CL] = cl;
        p.values[PK_IDX_V] = v1;
        p.values[crate::types::PK_IDX_Q] = q2;
        p.values[crate::types::PK_IDX_V2] = v2;
        p.values[crate::types::PK_IDX_Q3] = q3;
        p.values[crate::types::PK_IDX_V3] = v3;
        p.values[PK_IDX_KA] = ka;
        p.values[crate::types::PK_IDX_F] = 1.0;
        p
    }

    fn pk_dual_3cpt_f64(p: &PkParams) -> PkDual<f64> {
        PkDual {
            cl: p.cl(),
            v: p.v(),
            q: p.q(),
            v2: p.v2(),
            ka: p.ka(),
            q3: p.q3(),
            v3: p.v3(),
            f: p.f_bio(),
        }
    }

    /// The generic 3-cpt walk at `f64` must reproduce the production event-driven
    /// predictions across IV bolus, IV infusion, and oral — confirming the
    /// eigenmode propagators match production bit-for-bit.
    #[test]
    fn event_walk_g_3cpt_matches_production_f64() {
        struct Case {
            model: PkModel,
            dose: DoseEvent,
        }
        let obs = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 48.0];
        let (cl, v1, q2, v2, q3, v3, ka) = (3.0, 30.0, 2.0, 40.0, 0.8, 120.0, 1.2);
        let cases = [
            Case {
                model: PkModel::ThreeCptIv,
                dose: DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            },
            Case {
                model: PkModel::ThreeCptIv,
                dose: DoseEvent::new(0.0, 100.0, 1, 20.0, false, 0.0), // 5 h infusion
            },
            Case {
                model: PkModel::ThreeCptOral,
                dose: DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            },
            // Steady-state doses exercise the 3-cpt `equilibrate_ss_g` per-event
            // equilibration and the SS branches of the disposition/oral propagators.
            Case {
                model: PkModel::ThreeCptIv,
                dose: DoseEvent::new(0.0, 100.0, 1, 0.0, true, 24.0),
            },
            Case {
                model: PkModel::ThreeCptOral,
                dose: DoseEvent::new(0.0, 100.0, 1, 0.0, true, 24.0),
            },
        ];
        for (ci, c) in cases.iter().enumerate() {
            let subj = make_subject(vec![c.dose.clone()], obs.clone());
            let pk = pk_3cpt(cl, v1, q2, v2, q3, v3, ka);
            let prod = event_driven_predictions(c.model, &subj, &[pk], &vec![pk; obs.len()], &[]);
            let schedule = EventSchedule::for_subject(&subj, c.model, &subj.doses, &[0.0]);
            let pkd = pk_dual_3cpt_f64(&pk);
            let walk = event_driven_sens_g::<f64>(
                c.model,
                &subj,
                &schedule,
                &[pkd],
                &vec![pkd; obs.len()],
                &[],
            );
            for (j, (&p, &w)) in prod.iter().zip(walk.iter()).enumerate() {
                approx::assert_relative_eq!(w, p, max_relative = 1e-10, epsilon = 1e-11);
                assert!(p >= 0.0, "case {ci} obs {j}: production conc negative");
            }
        }
    }

    /// The 3-cpt walk's `Dual2` grad/Hessian (w.r.t. cl, v1) must match FD of the
    /// `f64` walk — the eigenmode propagator differentiates exactly.
    #[test]
    fn event_walk_g_3cpt_dual_matches_fd() {
        let dose = DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
        let obs = vec![6.0];
        let subj = make_subject(vec![dose], obs.clone());
        let (cl, v1, q2, v2, q3, v3) = (3.0, 30.0, 2.0, 40.0, 0.8, 120.0);
        let schedule = EventSchedule::for_subject(&subj, PkModel::ThreeCptIv, &subj.doses, &[0.0]);
        let seed = |cl: Dual2<2>, v1: Dual2<2>| PkDual {
            cl,
            v: v1,
            q: Dual2::<2>::constant(q2),
            v2: Dual2::<2>::constant(v2),
            ka: Dual2::<2>::constant(0.0),
            q3: Dual2::<2>::constant(q3),
            v3: Dual2::<2>::constant(v3),
            f: Dual2::<2>::constant(1.0),
        };
        let pk_d = seed(Dual2::var(cl, 0), Dual2::var(v1, 1));
        let walk = event_driven_sens_g::<Dual2<2>>(
            PkModel::ThreeCptIv,
            &subj,
            &schedule,
            &[pk_d],
            &[pk_d],
            &[],
        );
        let out = walk[0];
        let (g, he) = fd2([cl, v1], |p| {
            let pkd = PkDual { cl: p[0], v: p[1], q: q2, v2, ka: 0.0, q3, v3, f: 1.0 };
            event_driven_sens_g::<f64>(PkModel::ThreeCptIv, &subj, &schedule, &[pkd], &[pkd], &[])
                [0]
        });
        for i in 0..2 {
            approx::assert_relative_eq!(out.grad[i], g[i], max_relative = 1e-5, epsilon = 1e-9);
            for j in 0..2 {
                approx::assert_relative_eq!(
                    out.hess[i][j],
                    he[i][j],
                    max_relative = 4e-3,
                    epsilon = 1e-7
                );
            }
        }
    }

    /// Two-occasion IOV shape: the dose in occasion 1 decays with occasion-1
    /// params; the carried-over amount continues decaying with occasion-2 params
    /// after the boundary. The `f64` walk with per-event params must match the
    /// production event-driven predictor fed the same per-event params (which is
    /// exactly how `predict_iov` runs), confirming the walk handles
    /// parameter-switching mid-decay.
    #[test]
    fn event_walk_g_iov_carryover_matches_production() {
        // One dose at t=0 (occasion 1), observations spanning the boundary at
        // t=12 into occasion 2 with a different clearance.
        let dose = DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
        let obs = vec![1.0, 6.0, 11.0, 13.0, 18.0, 24.0];
        let subj = make_subject(vec![dose], obs.clone());

        let pk_occ1 = pk_full(5.0, 50.0, 1.0);
        let pk_occ2 = pk_full(8.0, 50.0, 1.0); // faster clearance in occasion 2
                                               // Per-event params: dose is occasion 1; obs before t=12 are occasion 1,
                                               // after are occasion 2.
        let pk_at_obs: Vec<PkParams> =
            obs.iter().map(|&t| if t < 12.0 { pk_occ1 } else { pk_occ2 }).collect();

        let prod = event_driven_predictions(PkModel::OneCptIv, &subj, &[pk_occ1], &pk_at_obs, &[]);
        let schedule = EventSchedule::for_subject(&subj, PkModel::OneCptIv, &subj.doses, &[0.0]);
        let pk_at_obs_g: Vec<OneCptPk<f64>> = pk_at_obs.iter().map(one_cpt_pk_f64).collect();
        let walk = event_driven_sens_one_cpt_g::<f64>(
            false,
            &subj,
            &schedule,
            &[one_cpt_pk_f64(&pk_occ1)],
            &pk_at_obs_g,
            &[],
        );
        for (&p, &w) in prod.iter().zip(walk.iter()) {
            approx::assert_relative_eq!(w, p, max_relative = 1e-12, epsilon = 1e-12);
        }
    }

    /// The `Dual2` walk's `∂(conc)/∂(cl, v)` (and Hessian) at one observation must
    /// match finite differences of the `f64` walk — the walk differentiates the
    /// full multi-interval prediction exactly. Single-occasion seeding (the same
    /// `(cl, v)` on every event) isolates the propagation chain.
    #[test]
    fn event_walk_g_dual_matches_fd() {
        let dose = DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
        let obs = vec![6.0];
        let subj = make_subject(vec![dose], obs.clone());
        let (cl, v, ka) = (5.0, 50.0, 1.0);

        let seed = |cl: Dual2<2>, v: Dual2<2>| OneCptPk {
            cl,
            v,
            ka: Dual2::<2>::constant(ka),
            f: Dual2::<2>::constant(1.0),
        };
        let schedule = EventSchedule::for_subject(&subj, PkModel::OneCptIv, &subj.doses, &[0.0]);
        let pk_d = seed(Dual2::var(cl, 0), Dual2::var(v, 1));
        let walk =
            event_driven_sens_one_cpt_g::<Dual2<2>>(false, &subj, &schedule, &[pk_d], &[pk_d], &[]);
        let out = walk[0];

        let (g, he) = fd2([cl, v], |p| {
            let pk_g = OneCptPk { cl: p[0], v: p[1], ka, f: 1.0 };
            let w =
                event_driven_sens_one_cpt_g::<f64>(false, &subj, &schedule, &[pk_g], &[pk_g], &[]);
            w[0]
        });
        for i in 0..2 {
            approx::assert_relative_eq!(out.grad[i], g[i], max_relative = 1e-5, epsilon = 1e-9);
            for j in 0..2 {
                approx::assert_relative_eq!(
                    out.hess[i][j],
                    he[i][j],
                    max_relative = 3e-3,
                    epsilon = 1e-7
                );
            }
        }
    }
}
