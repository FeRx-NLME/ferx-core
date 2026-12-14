//! Event-driven analytical PK propagation.
//!
//! Walks events (doses + observations) in time order, propagating the amount-vector state
//! from one event to the next with the rate matrix built from the *current* per-event PK
//! parameters (as NONMEM `ADVAN` does; this is how time-varying covariates take effect).
//!
//! Coverage: 1-/2-/3-compartment IV bolus & infusion (state `[A_central, A_p1, A_p2]`) and
//! oral (state `[A_depot, A_central, ...]`). For oral models the dose into compartment 1 is
//! the depot (ADVAN2/ADVAN4 convention) and the read-out is the *central* compartment (slot 1).
//!
//! Infusion support (`rate > 0`):
//!   - IV models: into central (cmt 1), plus the peripheral compartment(s) for 2-/3-cpt.
//!   - Oral models: into **central** (cmt 2, depot bypass) AND into the **depot** (cmt 1,
//!     #400: zero-order release then first-order `ka`); since #375 also into the
//!     **peripheral** compartment(s) (cmt 3 on `two_cpt_oral`, cmt 3/4 on `three_cpt_oral`).
//!     Nothing flows back into the depot, so the oral propagator superposes the IV forced
//!     response onto its homogeneous evolution.
//!
//! Every compartment of the six walk-supported models is infusable; `CMT=0` (no default
//! compartment for a zero-order input) and indices past the state vector are rejected.

use crate::pk::readouts::{Readout, ReadoutCursor};
use crate::pk::topology::Channel;
use crate::types::{DoseAttrMap, DoseEvent, PkModel, PkParams, Subject};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

// ── Lightweight profiling / A-B toggles (measurement only) ────────────
//
// `FERX_PROFILE=1` accumulates the count and wall-time of the f64 event-driven
// prediction across the whole fit (printed by the CLI via [`profile_report`]).

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test-only count of [`EventSchedule::for_subject`] calls on **this thread**. It is the
    /// assertion that distinguishes "a schedule was built" from "a schedule was *reused*" (an
    /// equality A/B between a cached and an uncached fit cannot, #1452). Thread-local so a test
    /// reads only the builds it caused; a caller that fans out over rayon reads it from inside
    /// a single-worker `install` (see `saem_hotpath_tests::schedule_builds_in`).
    pub static SCHEDULE_BUILDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Test-only: this thread's [`EventSchedule::for_subject`] count.
#[cfg(any(test, feature = "test-support"))]
pub fn schedule_build_count() -> u64 {
    SCHEDULE_BUILDS.with(|c| c.get())
}

/// Test-only: zero this thread's [`EventSchedule::for_subject`] count.
#[cfg(any(test, feature = "test-support"))]
pub fn reset_schedule_build_count() {
    SCHEDULE_BUILDS.with(|c| c.set(0));
}

static PROFILE_PRED_CALLS: AtomicU64 = AtomicU64::new(0);
static PROFILE_PRED_NANOS: AtomicU64 = AtomicU64::new(0);

fn profile_enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var("FERX_PROFILE").map(|v| v == "1").unwrap_or(false))
}

/// Print the accumulated f64-prediction profile (no-op unless `FERX_PROFILE=1`).
pub fn profile_report() {
    if !profile_enabled() {
        return;
    }
    let c = PROFILE_PRED_CALLS.load(Ordering::Relaxed);
    let n = PROFILE_PRED_NANOS.load(Ordering::Relaxed);
    if c > 0 {
        eprintln!(
            "[profile] event-driven f64 predictions: {} calls, {:.3}s total, {:.1} ns/call",
            c,
            n as f64 / 1e9,
            n as f64 / c as f64
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    /// The dose *row* at `d.time` — a NONMEM record, so `$PK` runs here and this
    /// is where the dose's parameters enter the walk. The compartment jump
    /// happens later, at the lagged arrival ([`EventKind::Dose`]); with no
    /// lagtime the two coincide and `DoseRecord` sorts first (#1073).
    DoseRecord,
    /// The lagged dose *arrival* at `d.time + ALAG` — a state jump, and **not** a
    /// NONMEM record: it supplies no parameters, and the interval it sits inside
    /// runs on the record that terminates that interval.
    Dose,
    Obs,
    /// EVID=2 "other event" — typically a covariate-change marker.
    /// Doesn't mutate compartment amounts; just refreshes the
    /// piecewise-constant rate matrix from the row's covariate values.
    /// Matches NONMEM's `$PK runs at every record` semantic.
    PkOnly,
    /// EVID=3 / EVID=4 system reset — zeros every compartment amount.
    /// For EVID=4 a `Dose` event is scheduled at the same time; the
    /// `Reset < Dose` tie-break (see `kind_order`) makes the reset run
    /// first so the dose lands in a freshly emptied system.
    Reset,
}

#[derive(Debug, Clone, Copy)]
pub struct Event {
    pub time: f64,
    pub kind: EventKind,
    /// Index into `subject.doses`, `subject.obs_times`,
    /// `subject.pk_only_times`, or `subject.reset_times` depending on `kind`.
    /// For `Reset` events the index is unused (a reset carries no per-event
    /// data — it just zeros the state).
    pub orig_idx: usize,
}

/// Pre-computed, subject-static event scheduling for the event-driven propagator.
///
/// The merged event timeline (dose + obs + EVID=2) and per-interval infusion sub-event bounds
/// depend only on the subject's static timeline (times, durations, rates), not on theta or
/// eta, so hot loops (BFGS line search, FOCE NLL) should not redo them per call. Build one per
/// subject per `find_ebe` (or per fit) and pass it to the `*_with_schedule` variants.
#[derive(Debug, Clone)]
pub struct EventSchedule {
    /// Merged + sorted event list. Tie-break order is `Reset < Dose < PkOnly < Obs` so a system
    /// reset zeros the state before a same-time dose lands (EVID=4), and covariate-change markers
    /// run after a dose at the same time but before an observation.
    ///
    /// NONMEM record order (an observation written before its same-TIME dose is a pre-dose
    /// trough) is not expressed here: the data reader nudges such an observation one ULP below
    /// the coincident dose time (see `io::datareader::parse_subject`), and likewise the first
    /// record of a tie that carries a pk-only row (#1810), so it orders correctly by time.
    ///
    /// Dose event times are `subject.doses[k].time + dose_lagtimes[k]` (the schedule reflects
    /// per-dose lagtime).
    pub events: Vec<Event>,
    /// `true` when any event time is `NaN`/infinite (#1189) — a non-finite dose
    /// lagtime, typically. The sort is [`f64::total_cmp`], a total order that puts
    /// `NaN` last and cannot panic, but that alone is a *silent wrong number*: the
    /// walk advances on `ev.time > cur_t`, which is `false` for `NaN`, so the bad
    /// dose is simply never applied and the rest of the trajectory comes back finite
    /// — a drug-free subject reported as a valid prediction. The walk reports the
    /// whole subject non-finite instead, which the estimation guards already handle.
    ///
    /// `pub(crate)`, unlike this struct's other fields: nothing outside the crate has a
    /// use for it, and the public-API baseline is a design gate, not paperwork. The side
    /// effect is that an external struct literal can no longer build an `EventSchedule`
    /// — which is right, since `bounds_per_interval` must stay consistent with `events`
    /// and only [`EventSchedule::for_subject`] can establish that.
    pub(crate) non_finite_event_time: bool,
    /// For each interval `i` between `events[i]` and `events[i+1]`, the
    /// sub-interval boundary points (sorted, deduped, including the two
    /// interval endpoints) at which the active infusion rate matrix
    /// changes. Length = `events.len().saturating_sub(1)`.
    /// For an interval with no infusion start/stop crossing, this is
    /// just `[t_from, t_to]`.
    pub bounds_per_interval: Vec<Vec<f64>>,
    /// Per-dose lagtimes that were used to build this schedule. Parallel
    /// to `subject.doses`. Stored so callers (and the propagator's
    /// active-infusion check) use the same shifted times the schedule
    /// was built with.
    pub dose_lagtimes: Vec<f64>,
    /// Per interval `i`, the active infusion rate per channel of each sub-interval
    /// of `bounds_per_interval[i]` (parallel to its `windows(2)`), as
    /// [`active_rates_at`] computes it at that sub-interval's midpoint under the
    /// reset floor the walk has at that point (#1477). Built from the `doses` this
    /// schedule was built from — see `rates_dose_key`.
    pub(crate) rates_per_interval: Vec<Vec<[f64; 4]>>,
    /// `(rate, duration)` of every dose `rates_per_interval` was computed from,
    /// parallel to `subject.doses`. A walk may use the precomputed rates only for
    /// doses that still carry these two values bit-for-bit
    /// ([`EventSchedule::rates_valid_for`]): bioavailability reshapes a
    /// duration-defined infusion's rate and a modeled `RATE=-1/-2` dose resolves
    /// per η, and the cached schedule built from the unreshaped doses is still
    /// reused in the first case (its *bounds* do not move), so the rates are
    /// validated per walk rather than assumed.
    pub(crate) rates_dose_key: Vec<(f64, f64)>,
    /// The `doses` this schedule was built from, indexed once (#2754). Valid for exactly
    /// the doses [`Self::rates_valid_for`] accepts — see [`Self::dose_index_for`].
    pub(crate) dose_index: crate::dosing::DoseIndex,
}

impl EventSchedule {
    /// Whether [`Self::rates_per_interval`] applies to `doses`: same count, and every
    /// dose's `(rate, duration)` bit-identical to the ones the rates were built from.
    /// `O(n_doses)` once per walk, against the `O(n_doses)` scan per sub-interval it
    /// replaces.
    pub(crate) fn rates_valid_for(&self, doses: &[DoseEvent]) -> bool {
        self.rates_dose_key.len() == doses.len()
            && self.rates_dose_key.iter().zip(doses.iter()).all(|(&(r, d), dose)| {
                r.to_bits() == dose.rate.to_bits() && d.to_bits() == dose.duration.to_bits()
            })
    }

    /// A [`crate::dosing::DoseIndex`] over `doses` under this schedule's lagtimes: the
    /// schedule's own when `doses` are the ones it was built from (`rates_valid` — the
    /// result of [`Self::rates_valid_for`]`(doses)`, which the caller already holds), a
    /// fresh `O(n log n)` build otherwise. The index reads only times, `ss`/`ii`, lagtimes
    /// (all schedule-static) and `rate`/`duration` (what `rates_valid_for` checks).
    pub(crate) fn dose_index_for(
        &self, doses: &[DoseEvent], rates_valid: bool,
    ) -> std::borrow::Cow<'_, crate::dosing::DoseIndex> {
        if rates_valid {
            std::borrow::Cow::Borrowed(&self.dose_index)
        } else {
            std::borrow::Cow::Owned(crate::dosing::DoseIndex::new(doses, &self.dose_lagtimes))
        }
    }

    /// Pre-compute the event timeline and per-interval infusion bounds for `subject` under
    /// `pk_model`. Reusable across `(theta, eta)` evaluations of the same subject as long as the
    /// per-dose lagtimes are unchanged.
    ///
    /// `dose_lagtimes` must have length `subject.doses.len()` (or be empty, meaning all zeros).
    /// `doses` is the per-dose `(rate, duration)` the infusion break times are built from: pass
    /// the **bioavailability-adjusted** doses (`DoseEvent::with_bioavailable_infusion`, #419) so
    /// the infusion-end break reflects `F`'s reshaping of a rate-defined window, or
    /// `&subject.doses` when `F` is `1`/absent or cannot reshape a window (the cached fast path
    /// only caches then). Parallel to `subject.doses` (only `rate`/`duration` may differ).
    pub fn for_subject(
        subject: &Subject, pk_model: PkModel, doses: &[DoseEvent], dose_lagtimes: &[f64],
    ) -> Self {
        // A plan's recording builds what its runs replay: runtime work only (#2786).
        #[cfg(any(test, feature = "test-support"))]
        if !crate::parser::model_parser::rhs_regcode::kernel_jit::recording_open() {
            SCHEDULE_BUILDS.with(|c| c.set(c.get() + 1));
        }
        assert_eq!(
            doses.len(),
            subject.doses.len(),
            "doses length {} does not match subject.doses.len() {}",
            doses.len(),
            subject.doses.len()
        );
        assert!(
            dose_lagtimes.is_empty() || dose_lagtimes.len() == subject.doses.len(),
            "dose_lagtimes length {} does not match subject.doses.len() {}",
            dose_lagtimes.len(),
            subject.doses.len()
        );
        let get_lag = |k: usize| -> f64 {
            if dose_lagtimes.is_empty() {
                0.0
            } else {
                dose_lagtimes[k]
            }
        };

        let mut events: Vec<Event> = Vec::with_capacity(
            2 * subject.doses.len() + subject.obs_times.len() + subject.pk_only_times.len(),
        );
        for (k, d) in doses.iter().enumerate() {
            // The dose row and its lagged arrival are two separate events (#1073).
            // The row is the record `$PK` runs at, so it terminates the interval
            // that ends at `d.time`; the arrival only jumps the state, and the
            // interval containing it belongs to the next record. Pushed
            // unconditionally — with `ALAG = 0` the arrival is no longer a
            // parameter source, so dropping the record would send the segment
            // ending at `d.time` looking forward past the dose instead.
            events.push(Event { time: d.time, kind: EventKind::DoseRecord, orig_idx: k });
            events.push(Event { time: d.time + get_lag(k), kind: EventKind::Dose, orig_idx: k });
        }
        for (j, &t) in subject.obs_times.iter().enumerate() {
            events.push(Event { time: t, kind: EventKind::Obs, orig_idx: j });
        }
        for (m, &t) in subject.pk_only_times.iter().enumerate() {
            events.push(Event { time: t, kind: EventKind::PkOnly, orig_idx: m });
        }
        for (r, &t) in subject.reset_times.iter().enumerate() {
            events.push(Event { time: t, kind: EventKind::Reset, orig_idx: r });
        }
        events.sort_by(|a, b| {
            a.time.total_cmp(&b.time).then_with(|| kind_order(a.kind).cmp(&kind_order(b.kind)))
        });

        // Materialize lagtimes for later use (active-infusion check).
        let stored_lagtimes: Vec<f64> = if dose_lagtimes.is_empty() {
            vec![0.0; subject.doses.len()]
        } else {
            dose_lagtimes.to_vec()
        };

        // Every per-interval query below reads this index instead of scanning `doses`
        // (#2754): schedule construction runs per likelihood call on a lagtime model.
        let dose_index = crate::dosing::DoseIndex::new(doses, &stored_lagtimes);

        let mut bounds_per_interval = Vec::with_capacity(events.len().saturating_sub(1));
        for w in events.windows(2) {
            // Zero-length intervals get no bounds. Both walks skip them (`ev.time >
            // cur_t`, and `cur_t` always equals the previous event's time), so these
            // are never read — while building them anyway costs an O(n_doses) scan
            // plus an alloc, a sort and a dedup *each*. Since #1073 every dose
            // contributes a `DoseRecord → Dose` pair that is zero-length whenever
            // `ALAG = 0`, which made schedule construction O(n_doses²) rather than the
            // O(events) the walk itself is. An empty `Vec` allocates nothing, and its
            // `windows(2)` is empty — so were it ever read it would correctly
            // propagate a zero-length interval by leaving the state untouched.
            if w[1].time > w[0].time {
                bounds_per_interval.push(compute_propagation_bounds(
                    w[0].time,
                    w[1].time,
                    &dose_index,
                ));
            } else {
                bounds_per_interval.push(Vec::new());
            }
        }

        let non_finite_event_time = events.iter().any(|e| !e.time.is_finite());

        // Active rates per sub-interval (#1477), under the reset floor the walk will
        // hold when it propagates that interval: the latest `Reset` at or before the
        // interval's start event — exactly `event_driven_predictions_with_schedule_impl`'s
        // running `reset_floor`, which it raises when it *visits* a reset and reads when
        // it propagates the next interval. Zero-length intervals carry no bounds and
        // so no rates. The `O(n_doses)` scan runs once per sub-interval here instead of
        // once per sub-interval per evaluation in the walk.
        let mut reset_floor = f64::NEG_INFINITY;
        let mut rates_per_interval: Vec<Vec<[f64; 4]>> =
            Vec::with_capacity(bounds_per_interval.len());
        for (i, bounds) in bounds_per_interval.iter().enumerate() {
            if events[i].kind == EventKind::Reset {
                reset_floor = events[i].time;
            }
            rates_per_interval.push(
                bounds
                    .windows(2)
                    .map(|w| {
                        active_rates_at(
                            0.5 * (w[0] + w[1]),
                            doses,
                            &stored_lagtimes,
                            &dose_index,
                            reset_floor,
                            pk_model,
                        )
                    })
                    .collect(),
            );
        }
        let rates_dose_key: Vec<(f64, f64)> = doses.iter().map(|d| (d.rate, d.duration)).collect();

        Self {
            events,
            bounds_per_interval,
            dose_lagtimes: stored_lagtimes,
            non_finite_event_time,
            rates_per_interval,
            rates_dose_key,
            dose_index,
        }
    }
}

#[inline]
fn kind_order(k: EventKind) -> u8 {
    match k {
        // Reset sorts first so an EVID=4 (reset + dose) zeros the state
        // before its own dose lands at the same time.
        EventKind::Reset => 0,
        EventKind::DoseRecord => 1,
        EventKind::Dose => 2,
        EventKind::PkOnly => 3,
        EventKind::Obs => 4,
    }
}

/// Whether an event is a NONMEM **data record** — one `$PK` runs at, and so a
/// source of parameters for the interval it terminates (#1073).
///
/// A lagged dose *arrival* is not one (its [`EventKind::DoseRecord`] is).
/// `Reset` is excluded because the walk handles it before the parameter lookup;
/// NONMEM does run `$PK` at an EVID=3/4 row, which is a latent divergence of the
/// same family, tracked separately rather than half-fixed here.
#[inline]
pub fn is_record(k: EventKind) -> bool {
    matches!(k, EventKind::DoseRecord | EventKind::PkOnly | EventKind::Obs)
}

/// Sub-interval boundaries inside `(t_from, t_to)` at which the active infusion rate changes.
/// Sorted, deduped, always includes the two endpoints, so `windows(2)` enumerates every
/// sub-interval over which the rate matrix is constant.
///
/// The candidate breaks come from `index` ([`crate::dosing::DoseIndex::breaks_within`],
/// #2754): every `rate > 0 && duration > 0` dose's lagged window start and end, plus —
/// for a seeded SS dose (#1121) — the previous cycle's residual infusion end
/// `residual_end`, which is a sub-interval boundary just like the dose's own window
/// edges: `propagate_with_bounds` decides the rate from each sub-interval's midpoint, so
/// an unsplit interval straddling `residual_end` would take the rate for all of it or
/// none. The index was built from the `F`-reshaped `eff_doses`, so `f_bio = 1` there.
/// The scan this replaced pushed the same values in dose order; the total-order sort
/// below makes the result independent of push order, so it is the same `Vec`.
pub fn compute_propagation_bounds(
    t_from: f64, t_to: f64, index: &crate::dosing::DoseIndex,
) -> Vec<f64> {
    let inner = index.breaks_within(t_from + 1e-15, t_to - 1e-15);
    let mut bounds: Vec<f64> = Vec::with_capacity(2 + inner.len());
    bounds.extend([t_from, t_to]);
    bounds.extend_from_slice(&inner);
    bounds.sort_by(|a, b| a.total_cmp(b));
    bounds.dedup_by(|a, b| (*a - *b).abs() < 1e-15);
    bounds
}

/// True when this PK model has an event-driven implementation in this module.
/// Caller-side dispatch (in `pk::compute_predictions`) uses this to fall
/// back to the existing superposition path for unsupported models.
pub fn supports_event_driven(pk_model: PkModel) -> bool {
    pk_model.topology().event_walk_supported
}

/// State-vector dimension and central-compartment slot index for a given
/// pk_model. Central is where the observation read-out reads from.
fn state_layout(pk_model: PkModel) -> (usize, usize) {
    pk_model.topology().state_layout()
}

/// Pre-equilibrate the event-driven analytical state to its SS value for an SS=1 dose. The
/// returned state is the "just-before-next-pulse" SS state; the caller applies the SS dose's
/// own pulse through the normal flow.
///
/// **Exact, not truncated (#908).** One dosing cycle is an affine map `u ↦ M·u + b` (the
/// disposition is constant-coefficient linear, the dose enters additively), so the periodic
/// steady state is `u_ss = (I − M)⁻¹·b`. `M`'s columns and `b` come from the *same*
/// propagator the walk uses, injected into [`crate::dosing::periodic_ss_fixed_point_g`] as
/// one-cycle closures. It agrees with the dose-superposition SS closed forms to f64
/// precision (≤ 1e-12 relative on every walk-supported model) and costs `n + 4` propagator
/// calls plus one `n×n` solve (`n ≤ 4`) instead of up to
/// [`SS_EQUILIBRATION_CYCLES`](crate::dosing::SS_EQUILIBRATION_CYCLES).
///
/// The replaced truncated pulse train left a residual `≈ exp(−50·λ_slow·II)`: **30 %** on a
/// long-half-life one-compartment model (`CL = 0.1`, `V = 50`, `II = 12`), over 50 % on deep
/// peripheral amounts of slow 2-/3-cpt models, silently (a subject is routed here by a
/// time-varying covariate, an `EVID=3/4` reset, IOV, or a non-default compartment dose). The
/// pulse train survives only as the fallback for a **singular** `I − M` (a disposition
/// eigenvalue of zero, e.g. `CL = 0`; no periodic steady state exists), where the capped loop
/// raises the #867 non-convergence warning.
///
/// `dose.ii > 0` is required (callers guard it). Overlapping infusions (`T_inf > II`) replay
/// their `m` always-running pulses as one more cycle window (`DoseEvent::ss_cycle_doses`).
fn equilibrate_ss_state_event_driven(
    pk_model: PkModel, pk: &PkParams, dose: &DoseEvent,
) -> Vec<f64> {
    // Clear the warning observation up front (#1289, PR #1392 review): the exact affine fixed
    // point below and the two bail-outs return without reaching
    // `note_ss_nonconvergence_if_capped`, so without this `last_ss_equilibration_warned()` would
    // report an earlier capped run's warning as this call's answer. Deterministic on a reused
    // harness thread, not a race.
    crate::dosing::record_ss_nonconvergence_warning(None);
    let (n_states, _) = state_layout(pk_model);
    let mut state = vec![0.0_f64; n_states];

    if dose.ii <= 0.0 {
        return state;
    }
    // `CMT=0` is NONMEM's "default dose compartment", and every other dose site
    // on this walk resolves it that way via `saturating_sub(1)` → state 0 (the
    // depot for an oral model, central for an IV one), matching the
    // superposition path, which ignores `cmt` entirely. This branch used to bail
    // to an all-zero state on `cmt == 0` instead, silently dropping the
    // steady-state accumulation of an `SS=1` dose — the walk returned the
    // single-dose curve while superposition returned the correct
    // `(D/V)·e^{-kt}/(1−e^{-k·II})` (#375). Fall through so the default
    // compartment equilibrates like any other.
    let cmt_idx = dose.cmt_idx();
    if cmt_idx >= n_states {
        return state;
    }
    let is_inf = dose.rate > 0.0 && dose.duration > 0.0 && dose.duration.is_finite();
    // Synthetic single-dose at t=0 inside each cycle; propagate over
    // [0, T_inf, II] for infusions (so the bounds split at the infusion
    // end) or [0, II] for boluses. Clone `dose` (not `DoseEvent::new`) so the
    // bioavailability-reshaped `(rate, duration)` it already carries survive -
    // `::new` would recompute `duration = amt/rate` and drop `F` (#419).
    let synthetic_dose = if is_inf { dose.ss_cycle_doses() } else { Vec::new() };
    let synthetic_lagtimes = vec![0.0; synthetic_dose.len()];
    let synthetic_index = crate::dosing::DoseIndex::new(&synthetic_dose, &synthetic_lagtimes);
    let empty_index = crate::dosing::DoseIndex::default();
    let bounds: Vec<f64> =
        if is_inf { vec![0.0, synthetic_dose[0].duration, dose.ii] } else { vec![0.0, dose.ii] };

    // Constant params across all SS-equilibration cycles → one eigendata solve. The `RefCell`
    // lets the two `Fn` closures below share that one cache; a fresh cache per closure call
    // would redo the eigenvalue solve `n + 4` times.
    let eigen = std::cell::RefCell::new(crate::sens::propagate::EigenCacheG::default());

    // One cycle from `u0`, forward from the pulse at phase 0. `forced` includes this cycle's own
    // dose (the bolus jump, or the synthetic infusion window); unforced is the bare homogeneous
    // disposition over the *same* bounds, which is what makes its columns the true monodromy `M`.
    let advance = |u0: &[f64], forced: bool| -> Option<Vec<f64>> {
        let mut s = u0.to_vec();
        if forced && !is_inf {
            // Bolus pulse: instantaneous amount jump (`dose` carries its `F`).
            s[cmt_idx] += dose.amt;
        }
        let (doses, lagtimes, index): (&[DoseEvent], &[f64], _) = if forced {
            (&synthetic_dose, &synthetic_lagtimes, &synthetic_index)
        } else {
            (&[], &[], &empty_index)
        };
        propagate_with_bounds(
            &mut s,
            &bounds,
            pk,
            pk_model,
            doses,
            lagtimes,
            f64::NEG_INFINITY,
            &mut eigen.borrow_mut(),
            None,
            index,
        );
        Some(s)
    };

    // Exact periodic steady state. `reltol = abstol = 0`: the closed-form propagators carry no
    // solver noise, so the helper's linearity self-check runs at its `1e-9·scale` rounding floor.
    if let Some(u_ss) = crate::dosing::periodic_ss_fixed_point_g::<f64, _, _>(
        n_states,
        dose.ii,
        0.0,
        0.0,
        |u0| advance(u0, false),
        |u0| advance(u0, true),
    ) {
        crate::dosing::record_ss_equilibration_cycles(1);
        return u_ss;
    }

    // Fallback — only a singular `I − M` reaches here (a zero disposition eigenvalue, so no
    // periodic steady state exists). Iterate the truncated pulse train as before and, unlike
    // before, say so when it hits the cap (#867 warning, previously wired only on the ODE path).
    // Shared early stop (#519, #532 review #6/#11): same mixed atol/rtol criterion and scaffold
    // (`SsStopTracker`) as the ODE f64 path.
    let mut tracker = crate::dosing::SsStopTracker::default();
    let mut cycles_run = 0usize;
    let mut early_stopped = false;
    for cycle in 0..crate::dosing::SS_EQUILIBRATION_CYCLES {
        if !is_inf {
            state[cmt_idx] += dose.amt;
        }
        propagate_with_bounds(
            &mut state,
            &bounds,
            pk,
            pk_model,
            &synthetic_dose,
            &synthetic_lagtimes,
            f64::NEG_INFINITY,
            &mut eigen.borrow_mut(),
            None,
            &synthetic_index,
        );
        cycles_run = cycle + 1;
        if tracker.should_stop(cycle, &state) {
            early_stopped = true;
            break;
        }
    }
    crate::dosing::record_ss_equilibration_cycles(cycles_run);
    let (incr_prev, incr_last, incr_mag) = tracker.recent_increments();
    crate::dosing::note_ss_nonconvergence_if_capped(early_stopped, incr_prev, incr_last, incr_mag);

    state
}

/// Event-driven steady-state state at `phase` ∈ [0, II) within the dosing
/// cycle, forward from the pulse at phase 0. [`equilibrate_ss_state_event_driven`]
/// returns the pre-pulse trough (phase 0⁻ ≡ II); this advances from that
/// trough through the dose pulse and `phase` units of the cycle.
///
/// Used to recover the *previous interval's* steady-state tail for an SS
/// dose with a lagtime: observations between the dose record time and the
/// lagged arrival sit at phase `II − lagtime` … `II` (issue #15). For SS
/// infusions a `phase` inside the newest pulse leaves it (and any overlapping
/// earlier pulse) mid-flight; the caller's residual windows carry them on.
fn ss_state_at_phase_event_driven(
    pk_model: PkModel, pk: &PkParams, dose: &DoseEvent, phase: f64,
) -> Vec<f64> {
    let mut state = equilibrate_ss_state_event_driven(pk_model, pk, dose);
    let (n_states, _) = state_layout(pk_model);
    let cmt_idx = dose.cmt_idx();
    if cmt_idx >= n_states {
        return state;
    }

    let is_inf = dose.rate > 0.0 && dose.duration > 0.0 && dose.duration.is_finite();
    if phase <= 0.0 {
        // Phase 0 is the instant *after* the pulse — the clamp
        // `crate::dosing::ss_seed_phase` hands back for `lag ≥ II`. A bolus is
        // already in the compartment; an infusion has delivered nothing yet and
        // is carried by the caller's residual window. Mirrors the ODE twin
        // (`ode::predictions::ss_state_at_phase`).
        if !is_inf {
            state[cmt_idx] += dose.amt;
        }
        return state;
    }

    let mut eigen = crate::sens::propagate::EigenCacheG::default();
    if is_inf {
        // The cycle's windows, `F`-reshaped (see `equilibrate_ss_state_event_driven`; #419).
        let synthetic_dose = dose.ss_cycle_doses();
        let synthetic_lagtimes = vec![0.0; synthetic_dose.len()];
        let t_inf = synthetic_dose[0].duration;
        let bounds: Vec<f64> =
            if phase > t_inf { vec![0.0, t_inf, phase] } else { vec![0.0, phase] };
        let synthetic_index = crate::dosing::DoseIndex::new(&synthetic_dose, &synthetic_lagtimes);
        propagate_with_bounds(
            &mut state,
            &bounds,
            pk,
            pk_model,
            &synthetic_dose,
            &synthetic_lagtimes,
            f64::NEG_INFINITY,
            &mut eigen,
            None,
            &synthetic_index,
        );
    } else {
        state[cmt_idx] += dose.amt;
        propagate_with_bounds(
            &mut state,
            &[0.0, phase],
            pk,
            pk_model,
            &[],
            &[],
            f64::NEG_INFINITY,
            &mut eigen,
            None,
            &crate::dosing::DoseIndex::default(),
        );
    }
    state
}

// `is_oral` was a helper for the previous infusion dispatcher; the
// per-model `match (pk_model, d.cmt)` now subsumes it.

/// Per-record PK parameters as the walk reads them (#2549): a slice, one snapshot per
/// record, or an [`Indexed`] table, where records sharing a snapshot hold its index
/// instead of a 1 KB copy each. The walk only ever borrows a record's snapshot.
pub trait PkAt {
    fn at(&self, i: usize) -> &PkParams;
    fn count(&self) -> usize;
}

impl PkAt for [PkParams] {
    #[inline]
    fn at(&self, i: usize) -> &PkParams {
        &self[i]
    }
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }
}

/// Records as indices into a table of distinct snapshots.
pub struct Indexed<'a> {
    pub table: &'a [PkParams],
    pub idx: &'a [u32],
}

impl PkAt for Indexed<'_> {
    #[inline]
    fn at(&self, i: usize) -> &PkParams {
        &self.table[self.idx[i] as usize]
    }
    #[inline]
    fn count(&self) -> usize {
        self.idx.len()
    }
}

/// Per-dose bioavailability-adjusted copies for the event-driven walker
/// (`DoseEvent::with_bioavailability`): each dose's own compartment's `F` (`map`, #3620)
/// at the dose's time, applied exactly once, up front — a rate-defined infusion gets an
/// `F`-scaled duration, a duration-defined one an `F`-scaled rate (#419), a bolus an
/// `F`-scaled amount. Parallel to `subject.doses`.
fn bioavailable_doses<P: PkAt + ?Sized>(
    map: &DoseAttrMap, subject: &Subject, pk_at_dose: &P,
) -> Vec<DoseEvent> {
    subject
        .doses
        .iter()
        .take(pk_at_dose.count())
        .enumerate()
        .map(|(k, d)| d.with_bioavailability(map.f_bio_for_dose(d, &pk_at_dose.at(k).values)))
        .collect()
}

/// Each dose's lag, its own compartment's (`map`, #3620) at the dose's time: the schedule's
/// `dose_lagtimes`.
fn dose_lagtimes(map: &DoseAttrMap, subject: &Subject, pk_at_dose: &[PkParams]) -> Vec<f64> {
    subject.doses.iter().zip(pk_at_dose).map(|(d, p)| map.lagtime_for_dose(d, &p.values)).collect()
}

/// Compute predictions by walking events in time order and propagating the
/// compartment-amount state with per-event PK parameters.
///
/// `pk_at_dose[k]` are the PK parameters at `subject.doses[k].time`;
/// `pk_at_obs[j]` are the PK parameters at `subject.obs_times[j]`;
/// `pk_at_pk_only[m]` are the PK parameters at `subject.pk_only_times[m]`
/// (EVID=2 "other event" rows — typically covariate-change markers).
/// All three slices are produced by [`crate::pk::compute_event_pk_params`].
///
/// Concentration at observation `j` is read out as `state_central / V` where
/// `V` is `pk_at_obs[j].v()` — i.e. the central-compartment volume at the
/// *observation's* time. This matches NONMEM `S1 = V1` / `IPRED = A(1)/S1`.
///
/// `map` resolves each dose's bioavailability and lag by its compartment (#3620).
pub fn event_driven_predictions(
    pk_model: PkModel, map: &DoseAttrMap, subject: &Subject, pk_at_dose: &[PkParams],
    pk_at_obs: &[PkParams], pk_at_pk_only: &[PkParams],
) -> Vec<f64> {
    // Defensive guard (#324/#394): modeled-RATE doses (e.g. RATE=-2 -> D{cmt})
    // must be resolved to concrete `rate`/`duration` before this event-driven
    // walker — the analytical dispatcher resolves them via the model's
    // `dose_attr_map`, and the public entrypoints reject an unbacked modeled dose
    // first (`fit()` / `ferx check` via `check_model_data`, `predict()` /
    // `simulate()` via the same `check_modeled_dose_rates`, #898). Reaching here unresolved
    // means a path forgot to resolve (e.g. a direct caller of this `pub` fn). A
    // real `assert!` (not `debug_assert!`) so release builds fail loudly too
    // instead of silently mis-handling a 0-rate "infusion"; it is O(doses) and
    // dwarfed by the per-interval event-driven evaluation.
    assert!(
        subject.all_doses_fixed(),
        "modeled-RATE dose reached the analytical predictor unresolved \
         (resolve via dose_attr_map, or validate with check_model_data, before predicting)"
    );
    let dose_lagtimes = dose_lagtimes(map, subject, pk_at_dose);
    // Bioavailability-adjusted doses: `F` reshapes a rate-defined infusion by
    // scaling its duration (#419), which moves the infusion-end break time. Build
    // the schedule from these so the (non-cached, per-call) break times track `F`,
    // and hand the same `eff_doses` to the walk so they are built only once (the
    // cached fast path stays correct because it only caches when `F` cannot reshape
    // a window — see `inner_optimizer`/`bayes` schedule gating).
    let eff_doses: Vec<DoseEvent> = bioavailable_doses(map, subject, pk_at_dose);
    let schedule = EventSchedule::for_subject(subject, pk_model, &eff_doses, &dose_lagtimes);
    event_driven_predictions_run(
        pk_model,
        subject,
        &schedule,
        &eff_doses,
        pk_at_dose,
        pk_at_obs,
        pk_at_pk_only,
    )
}

/// [`event_driven_predictions`] plus dense `readouts` (#3423): `(observation predictions,
/// readout values)`. The observation predictions are bit-identical to
/// [`event_driven_predictions`]'s; a readout is `NaN` where the walk returns before reading it
/// (no observation, a non-finite event time).
#[allow(clippy::too_many_arguments)]
pub(crate) fn event_driven_predictions_with_readouts(
    pk_model: PkModel, map: &DoseAttrMap, subject: &Subject, pk_at_dose: &[PkParams],
    pk_at_obs: &[PkParams], pk_at_pk_only: &[PkParams], readouts: &[Readout],
) -> (Vec<f64>, Vec<f64>) {
    assert!(subject.all_doses_fixed(), "modeled-RATE dose reached the readout walk unresolved");
    let dose_lagtimes = dose_lagtimes(map, subject, pk_at_dose);
    let eff_doses: Vec<DoseEvent> = bioavailable_doses(map, subject, pk_at_dose);
    let schedule = EventSchedule::for_subject(subject, pk_model, &eff_doses, &dose_lagtimes);
    let mut out = vec![f64::NAN; readouts.len()];
    let preds = event_driven_predictions_with_schedule_impl(
        pk_model,
        subject,
        &schedule,
        &eff_doses,
        pk_at_dose,
        pk_at_obs,
        pk_at_pk_only,
        readouts,
        &mut out,
    );
    (preds, out)
}

/// Same as [`event_driven_predictions`] but takes a pre-built
/// [`EventSchedule`]. Hot loops should build the schedule once per
/// subject (e.g., once per `find_ebe` call) and pass it here on every
/// `(theta, eta)` evaluation — the merged event sort and per-interval
/// infusion-bound construction otherwise dominate per-call CPU on the
/// TV-cov path.
pub fn event_driven_predictions_with_schedule(
    pk_model: PkModel, map: &DoseAttrMap, subject: &Subject, schedule: &EventSchedule,
    pk_at_dose: &[PkParams], pk_at_obs: &[PkParams], pk_at_pk_only: &[PkParams],
) -> Vec<f64> {
    // `eff_doses` are built here (once) and threaded into the walk so the
    // bioavailability adjustment is not recomputed per call (#419).
    let eff_doses = bioavailable_doses(map, subject, pk_at_dose);
    event_driven_predictions_run(
        pk_model,
        subject,
        schedule,
        &eff_doses,
        pk_at_dose,
        pk_at_obs,
        pk_at_pk_only,
    )
}

/// Profiling wrapper around `event_driven_predictions_with_schedule_impl`,
/// taking the pre-built bioavailability-adjusted `eff_doses` so both entry points
/// ([`event_driven_predictions`] and [`event_driven_predictions_with_schedule`])
/// build them exactly once (#419).
/// [`event_driven_predictions_with_schedule`] over per-record parameters held as a table and
/// indices (#2549): the same walk, borrowing each record's snapshot from the table.
#[allow(clippy::too_many_arguments)]
pub fn event_driven_predictions_with_schedule_at<P: PkAt + ?Sized>(
    pk_model: PkModel, map: &DoseAttrMap, subject: &Subject, schedule: &EventSchedule,
    pk_at_dose: &P, pk_at_obs: &P, pk_at_pk_only: &P,
) -> Vec<f64> {
    let eff_doses = bioavailable_doses(map, subject, pk_at_dose);
    event_driven_predictions_run(
        pk_model,
        subject,
        schedule,
        &eff_doses,
        pk_at_dose,
        pk_at_obs,
        pk_at_pk_only,
    )
}

#[allow(clippy::too_many_arguments)]
fn event_driven_predictions_run<P: PkAt + ?Sized>(
    pk_model: PkModel, subject: &Subject, schedule: &EventSchedule, eff_doses: &[DoseEvent],
    pk_at_dose: &P, pk_at_obs: &P, pk_at_pk_only: &P,
) -> Vec<f64> {
    let t0 = profile_enabled().then(std::time::Instant::now);
    let preds = event_driven_predictions_with_schedule_impl(
        pk_model,
        subject,
        schedule,
        eff_doses,
        pk_at_dose,
        pk_at_obs,
        pk_at_pk_only,
        &[],
        &mut [],
    );
    if let Some(t0) = t0 {
        PROFILE_PRED_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        PROFILE_PRED_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    preds
}

#[allow(clippy::too_many_arguments)]
fn event_driven_predictions_with_schedule_impl<P: PkAt + ?Sized>(
    pk_model: PkModel,
    subject: &Subject,
    schedule: &EventSchedule,
    // Bioavailability-adjusted doses (`F` applied once, up front; #419). Every
    // dose site below reads these instead of `subject.doses`, so the injected
    // rate, the infusion window and a bolus's amount already carry `F`. The passed `schedule`'s
    // break times must match these durations: the non-cached path built it from the
    // same adjusted doses, and the cached path only caches when `F` cannot reshape a
    // rate-defined window. Built once by the caller (`event_driven_predictions_run`).
    eff_doses: &[DoseEvent],
    pk_at_dose: &P,
    pk_at_obs: &P,
    pk_at_pk_only: &P,
    // Dense readouts (#3423), sorted (`readouts::readouts_sorted`): each value is written to
    // the same index of `readout_out`, which the caller prefills with `NaN`. They branch off a
    // copy of the walk state, so `preds` is the same with or without them.
    readouts: &[Readout],
    readout_out: &mut [f64],
) -> Vec<f64> {
    debug_assert_eq!(readouts.len(), readout_out.len());
    assert_eq!(pk_at_dose.count(), subject.doses.len());
    assert_eq!(pk_at_obs.count(), subject.obs_times.len());
    assert_eq!(pk_at_pk_only.count(), subject.pk_only_times.len());
    debug_assert_eq!(eff_doses.len(), subject.doses.len());

    let n_obs = subject.obs_times.len();
    let mut preds = vec![0.0_f64; n_obs];

    if n_obs == 0 || schedule.events.is_empty() {
        return preds;
    }
    // A non-finite event time makes the subject non-finite (#1189) — see
    // `EventSchedule::non_finite_event_time`.
    if schedule.non_finite_event_time {
        return vec![f64::NAN; n_obs];
    }

    let (n_states, central_slot) = state_layout(pk_model);

    // State vector starts at zero (no residual drug before the first event).
    let mut state = vec![0.0_f64; n_states];
    let mut cur_t = schedule.events[0].time;
    // Whether a dose has arrived since the last reset — `observe_central_g`'s `dosed`.
    let mut dosed = false;
    // Most-recent system-reset time. Infusions recorded before this are no
    // longer active, even a lagged one whose window opens after it (#1587): a
    // reset turns off ongoing and pending infusions, the same way it zeros the
    // compartments. `NEG_INFINITY` until the first reset means every infusion
    // is eligible.
    let mut reset_floor = f64::NEG_INFINITY;

    // Per-walk eigendata memo: for a subject without time-varying covariates the
    // disposition params are constant across every interval, so the 2-/3-cpt
    // eigenvalue solve runs once and is reused (the Schnider speedup). A TV-cov
    // change is a cache miss that recomputes transparently.
    let mut eigen = crate::sens::propagate::EigenCacheG::default();
    // The schedule's precomputed per-sub-interval rates apply only when these are
    // the doses it was built from (`F` may have reshaped a rate, #419; a modeled
    // dose resolves per η); checked once here, not assumed (#1477).
    let rates_valid = schedule.rates_valid_for(eff_doses);
    // The dose list indexed once per walk (the schedule's own when it applies), so the
    // arrival gate and any per-call rate scan are not `O(n_doses)` each (#2754).
    let dose_index = schedule.dose_index_for(eff_doses, rates_valid);

    // Parameters for the interval ENDING at each event (#1073). A record supplies
    // its own; a non-record — the lagged dose arrival — supplies none and takes
    // the next record's, because it only subdivides the interval that record
    // terminates. Resolved by the shared [`crate::dosing::governing_record_indices`]
    // rule, the same one the other three engines call, so the resolution cannot
    // drift between them.
    let governing_record = crate::dosing::governing_record_indices(schedule.events.len(), |i| {
        is_record(schedule.events[i].kind)
    });
    // A readout in a stretch a reset ends keeps its own session's record (#3423); the walk
    // keeps `governing_record`, so its arithmetic is the same with or without readouts.
    let readout_record = if readouts.is_empty() {
        Vec::new()
    } else {
        super::readouts::session_governing(
            &governing_record,
            |i| is_record(schedule.events[i].kind),
            |i| schedule.events[i].kind == EventKind::Reset,
        )
    };
    // Borrowed, never copied: `PkParams` is `[f64; MAX_PK_PARAMS]` — 1 KB — and this
    // walk resolves one per event. Returning it by value put a 1 KB `memcpy` on every
    // event, and with `pk_for` and the `Dose` arm's snapshot doing the same the copies
    // were 19 % of a single-threaded SAEM fit on the pembrolizumab bench (#1477).
    let record_pk_at = |q: usize| -> &PkParams {
        let ev = schedule.events[q];
        match ev.kind {
            EventKind::DoseRecord => pk_at_dose.at(ev.orig_idx),
            EventKind::PkOnly => pk_at_pk_only.at(ev.orig_idx),
            _ => pk_at_obs.at(ev.orig_idx),
        }
    };

    // Dense readouts (#3423). Those due before the first event read the empty initial state.
    let mut cursor = ReadoutCursor::new(readouts);
    let mut eigen_readout = crate::sens::propagate::EigenCacheG::default();
    // The snapshot an `After` readout at `cur_t` reads with: the last event's there (an
    // observation, sorting last, reads its own).
    let mut last_pk: Option<&PkParams> = governing_record[0].map(&record_pk_at);
    if let Some(pk) = last_pk {
        for k in cursor.take_through(cur_t, false) {
            readout_out[k] = crate::sens::propagate::observe_central_g(
                &state,
                central_slot,
                pk.cl(),
                pk.v(),
                dosed,
            );
        }
    }

    for (i, ev) in schedule.events.iter().enumerate() {
        if !readouts.is_empty() && ev.time > cur_t {
            // Entering `(cur_t, ev.time]`: the `After` reads at `cur_t` off the walk state,
            // then a branch through this interval under the record governing it.
            if let (Some(pk), Some(q)) = (last_pk, readout_record[i]) {
                for k in cursor.take_through(cur_t, true) {
                    readout_out[k] = crate::sens::propagate::observe_central_g(
                        &state,
                        central_slot,
                        pk.cl(),
                        pk.v(),
                        dosed,
                    );
                }
                let due = cursor.take_through(ev.time, false);
                read_branch(
                    &state,
                    cur_t,
                    &readouts[due.clone()],
                    &mut readout_out[due],
                    record_pk_at(q),
                    pk_model,
                    central_slot,
                    dosed,
                    eff_doses,
                    &schedule.dose_lagtimes,
                    reset_floor,
                    &mut eigen_readout,
                    &dose_index,
                );
            }
        }
        // EVID=3 / EVID=4 reset: zero every compartment. Any drug carried
        // by the interval ending here would just be discarded, so skip the
        // propagation entirely and only advance the clock. A reset carries
        // no PK params, so this also avoids the `pk_for` lookup below.
        if ev.kind == EventKind::Reset {
            state.iter_mut().for_each(|s| *s = 0.0);
            cur_t = ev.time;
            reset_floor = ev.time;
            dosed = false;
            continue;
        }

        // PK params for the propagation [events[i-1], events[i]] are the params
        // evaluated at the RECORD that terminates that interval — matches
        // NONMEM's `$PK runs at every record then ADVAN propagates to that
        // record` semantic (end-of-interval / current-record convention). For a
        // record that is the event itself; for the lagged dose arrival it is the
        // next record ahead (#1073). For the first event the propagation has
        // dt = 0 and `pk_now` is unused. `None` only for a subject with no record
        // anywhere in the walk — which has no observation, so the early return
        // above has already fired.
        let pk_now = governing_record[i]
            .map_or_else(|| pk_for(*ev, pk_at_dose, pk_at_obs, pk_at_pk_only), &record_pk_at);

        if ev.time > cur_t {
            // The interval (events[i-1], events[i]) — its bounds were
            // pre-computed at schedule.bounds_per_interval[i-1], and so were its
            // active rates when `eff_doses` are the doses the schedule was built
            // from (#1477).
            let bounds = &schedule.bounds_per_interval[i - 1];
            let rates = if rates_valid {
                schedule.rates_per_interval.get(i - 1).map(Vec::as_slice)
            } else {
                None
            };
            propagate_with_bounds(
                &mut state,
                bounds,
                pk_now,
                pk_model,
                eff_doses,
                &schedule.dose_lagtimes,
                reset_floor,
                &mut eigen,
                rates,
                &dose_index,
            );
            cur_t = ev.time;
        }

        match ev.kind {
            EventKind::DoseRecord => {
                // The dose row: a record, so `$PK` ran here and the interval
                // ending at it took this snapshot above. No state change — that
                // is the lagged arrival's job (#1073).
                //
                // Except for a *steady-state* dose carrying a lagtime (#1121):
                // NONMEM loads the periodic compartments HERE, at the record, and
                // then ADVANs to the lagged arrival under the record governing that
                // interval. Phase `II − lag` is where the previous cycle's pulse has
                // decayed to by the record time. The predicate is the ODE walk's own
                // (`dosing::ss_seeded_at_record`), shared so the two
                // production engines cannot seed on different sets of doses — they
                // were measured 7.665 OFV apart on `nonmem_anchor/dose_form_lag_ss`
                // before this, having both equilibrated at the arrival instead.
                let d = &eff_doses[ev.orig_idx];
                let lag = schedule.dose_lagtimes.get(ev.orig_idx).copied().unwrap_or(0.0);
                if crate::dosing::ss_seeded_at_record(d, lag) {
                    state = ss_state_at_phase_event_driven(
                        pk_model,
                        pk_at_dose.at(ev.orig_idx),
                        d,
                        crate::dosing::ss_seed_phase(d, lag),
                    );
                }
            }
            EventKind::Dose => {
                let d = &eff_doses[ev.orig_idx];
                // A dose whose record precedes the `SS=1` record reached here, in (time,
                // row order), was wiped by that reset (#1588): no arrival at all. The seed
                // at a lagged `SS=1` record sorts before every co-timed arrival
                // (`DoseRecord < Dose`), so list order alone cannot express this. Nor
                // does a dose recorded before the EVID=3/4 reset in force arrive (#1587);
                // `Reset < Dose` has already raised `reset_floor` for a co-timed reset.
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
                // Dose *attributes* belong to the dose row, so they read that
                // row's own snapshot and never `pk_now`, which after #1073 is the
                // next record's. Before the split the two were the same object.
                let dose_pk = pk_at_dose.at(ev.orig_idx);
                // Steady-state (SS=1): reset state and load with the SS
                // amount from the infinite-past pulse train before the SS
                // dose's own pulse is applied through the normal flow.
                // See `equilibrate_ss_state_event_driven` for the per-cycle
                // scheme. Mirrors `ode/predictions.rs::ode_predictions_*`.
                //
                // Skipped when the trough was already loaded at this dose's record
                // and flowed here (#1121); re-equilibrating would discard that
                // propagation and put the trough at the arrival instead.
                let lag = schedule.dose_lagtimes.get(ev.orig_idx).copied().unwrap_or(0.0);
                if crate::dosing::ss_equilibrates_at_arrival(d, lag) {
                    state = equilibrate_ss_state_event_driven(pk_model, dose_pk, d);
                }
                if d.rate <= 0.0 {
                    // Bolus: instantaneous amount jump in dose's compartment.
                    // Apply bioavailability F1 — mirrors the analytical
                    // *_oral_f path (`d = f_bio * dose.amt * ka / v1`). Without
                    // this, models that compute F as a function of DOSE (e.g.
                    // dose-dependent F = (DOSE/100)^γ) would silently drop the
                    // F multiplier whenever the subject had any time-varying
                    // covariate, since `compute_predictions_with_tv_into_*`
                    // routes to the event-driven path on `has_tv`. SCEN3 in the
                    // astra-testdata-simulator benchmark hits this: DAY/STIME
                    // make every subject look "TV", and predictions for
                    // high-dose subjects came out F× too small.
                    let cmt_idx = d.cmt_idx();
                    if cmt_idx < n_states {
                        state[cmt_idx] += d.amt;
                    } else {
                        // Unreachable from a validated call: `check_dose_compartments`
                        // (#375) rejects `cmt > n_states` up front — as an `Err`
                        // naming the subject/time from `fit()`, `predict()` and
                        // `simulate()` (#898). Kept as a defensive guard so an
                        // internal caller that skips validation still fails loudly
                        // instead of dropping the dose.
                        panic!(
                            "event-driven PK: dose into compartment {} but model has \
                             {} states (cmt is 1-based) — should have been rejected by \
                             `check_dose_compartments`",
                            d.cmt_raw(),
                            n_states
                        );
                    }
                }
                // Infusion: handled inside `propagate` via the active-input
                // lookup. `F` is already baked into `eff_doses` (rate-defined ->
                // scaled duration, duration-defined -> scaled rate; #419), so the
                // window and injected rate both carry it. Total bioavailable input
                // is `F·AMT` either way, so a dur->0 infusion still limits to the
                // bolus path's `F·AMT` jump.
            }
            EventKind::Obs => {
                // Read from the central-compartment slot — depot for slot 0
                // on oral models, central for slot 1. A `NaN` is kept (#2039); a
                // degenerate `CL` or `V` reads 0, as superposition does (#2104).
                preds[ev.orig_idx] = crate::sens::propagate::observe_central_g(
                    &state,
                    central_slot,
                    pk_now.cl(),
                    pk_now.v(),
                    dosed,
                );
            }
            EventKind::PkOnly => {
                // EVID=2: $PK ran at this row but state is unchanged;
                // pk_now is consumed by the next interval's propagation.
            }
            EventKind::Reset => unreachable!("Reset handled before pk_for above"),
        }
        last_pk = Some(pk_now);
    }

    // Readouts at or past the last event: the `After` reads there, then a branch under the
    // last record (`governing_record_indices`' forward fill).
    if let Some(pk) = last_pk {
        for k in cursor.take_through(cur_t, true) {
            readout_out[k] = crate::sens::propagate::observe_central_g(
                &state,
                central_slot,
                pk.cl(),
                pk.v(),
                dosed,
            );
        }
        let due = cursor.rest();
        read_branch(
            &state,
            cur_t,
            &readouts[due.clone()],
            &mut readout_out[due],
            pk,
            pk_model,
            central_slot,
            dosed,
            eff_doses,
            &schedule.dose_lagtimes,
            reset_floor,
            &mut eigen_readout,
            &dose_index,
        );
    }

    // (Issue #15's post-hoc pre-arrival overlay lived here until #1121. The walk
    // used to load the steady state only at the *lagged arrival*, leaving every
    // observation between the dose record and that arrival reading the empty
    // initial state — so those predictions were recomputed afterwards from the SS
    // phase and written over `preds`. Two things were wrong with that. It patched
    // the *predictions* and never the running *state*, so the walk carried on from
    // an unseeded trajectory; and it evaluated the whole pre-arrival decay under
    // the dose row's snapshot, where NONMEM advances under the record terminating
    // each sub-interval. Both are fixed at the source now: the trough is loaded at
    // the `DoseRecord` event and the ordinary walk carries it, so pre-arrival
    // observations are read off a real state by the normal `EventKind::Obs` arm and
    // need no overlay. The dual walk seeds the same state (`sens::propagate`'s
    // `ss_state_at_phase_g`).)

    preds
}

/// Read `readouts` (sorted, all in `(from, next event]`) off a copy of `state` at `from`,
/// stepping the copy through them in order under `pk`, the record governing the interval
/// (#3423). Sub-interval bounds come from `compute_propagation_bounds`, so an infusion edge
/// inside the interval splits the step as it splits the walk's.
#[allow(clippy::too_many_arguments)]
fn read_branch(
    state: &[f64], from: f64, readouts: &[Readout], out: &mut [f64], pk: &PkParams,
    pk_model: PkModel, central_slot: usize, dosed: bool, eff_doses: &[DoseEvent],
    dose_lagtimes: &[f64], reset_floor: f64, eigen: &mut crate::sens::propagate::EigenCacheG,
    dose_index: &crate::dosing::DoseIndex,
) {
    if readouts.is_empty() {
        return;
    }
    let mut copy = state.to_vec();
    let mut at = from;
    for (r, slot) in readouts.iter().zip(out.iter_mut()) {
        if r.time > at {
            propagate_with_bounds(
                &mut copy,
                &compute_propagation_bounds(at, r.time, dose_index),
                pk,
                pk_model,
                eff_doses,
                dose_lagtimes,
                reset_floor,
                eigen,
                None,
                dose_index,
            );
            at = r.time;
        }
        *slot =
            crate::sens::propagate::observe_central_g(&copy, central_slot, pk.cl(), pk.v(), dosed);
    }
}

/// Borrows the event's snapshot (1 KB — see the note at `record_pk_at`).
#[inline]
fn pk_for<'a, P: PkAt + ?Sized>(
    ev: Event, pk_at_dose: &'a P, pk_at_obs: &'a P, pk_at_pk_only: &'a P,
) -> &'a PkParams {
    match ev.kind {
        EventKind::DoseRecord | EventKind::Dose => pk_at_dose.at(ev.orig_idx),
        EventKind::Obs => pk_at_obs.at(ev.orig_idx),
        EventKind::PkOnly => pk_at_pk_only.at(ev.orig_idx),
        // Resets are handled by the caller before `pk_for`; they carry no
        // per-event PK snapshot.
        EventKind::Reset => unreachable!("Reset carries no PK params"),
    }
}

/// The zero-order input rate per channel (`[central, periph1, periph2, depot]`) active at
/// time `mid`, summed over `doses` in dose order.
///
/// **The one spelling of "which infusions are running"** for the f64 walk: the per-call scan
/// in [`propagate_with_bounds`] and the per-schedule precompute in
/// [`EventSchedule::for_subject`] both call it, so cached rates cannot drift from scanned
/// ones (#1477). `O(n_doses)`, hence cached (on the pembrolizumab bench, 58 doses and 74
/// events, it was most of `propagate_with_bounds`'s 13 % self time in a SAEM fit).
///
/// `doses` are the bioavailability-adjusted (`eff_doses`) copies, so `d.rate`/`d.duration`
/// already carry `F` (#419); a dur->0 infusion still limits to the `F·AMT` bolus.
/// `dose_lagtimes[k]` shifts dose `k`'s window. An infusion recorded before a reset reached
/// at `mid` is off (the last EVID=3/4 reset `reset_floor` #1587, or an `SS=1` record #1586,
/// through one `ResetGate` built per call), even a lagged one whose window opens after it.
/// The depot channel (cmt 1, #400) is a zero-order release into the depot followed by
/// first-order `ka` absorption, distinct from the central channel (cmt 2, depot bypass).
///
/// `index` is a [`crate::dosing::DoseIndex`] over these `doses` and lagtimes (#2754): the
/// `SS=1` cutoff is a binary search and only doses with `duration > 0` are visited, in dose
/// order, so the sums are the scan's, bit for bit.
fn active_rates_at(
    mid: f64, doses: &[DoseEvent], dose_lagtimes: &[f64], index: &crate::dosing::DoseIndex,
    reset_floor: f64, pk_model: PkModel,
) -> [f64; 4] {
    let mut rate_central = 0.0;
    let mut rate_periph1 = 0.0;
    let mut rate_periph2 = 0.0;
    let mut rate_depot = 0.0;
    let gate =
        crate::ode::predictions::ResetGate::at_segment_indexed(index, doses, reset_floor, mid);
    for &k in index.infusing() {
        let d = &doses[k];
        let lag = dose_lagtimes.get(k).copied().unwrap_or(0.0);
        let t_start = d.time + lag;
        let t_end = t_start + d.duration;
        // A seeded SS dose whose *previous* cycle is still infusing at the
        // dose record keeps delivering across the pre-arrival window (#1121),
        // on `[d.time, residual_end]` — a window that belongs to no
        // `DoseEvent`, so it is tested here rather than by the arrival window
        // below. Its own reset floor is the *record*, not the arrival: an
        // EVID=3/4 inside the pre-arrival window zeros the seeded state, and
        // a rate that survived it would refill what the reset just emptied.
        let residual = if d.time <= mid {
            crate::dosing::ss_residual_ends(d, lag, 1.0).count_ending_at_or_after(mid)
        } else {
            0
        };
        // Infusions recorded before the last reset — EVID=3/4 (#1587) or `SS=1` (#1586) —
        // are turned off, keyed on the record, so a lagged window opening after the reset
        // is off too. This also covers the seeded residual above, whose own floor is the
        // record: a later `SS=1` record stops it.
        if !gate.live(doses, k) {
            continue;
        }
        let own = d.rate > 0.0 && d.duration > 0.0 && t_start <= mid && t_end >= mid;
        let pulses = residual + usize::from(own);
        if pulses > 0 {
            let r = pulses as f64 * d.rate;
            match pk_model.topology().dose_channel(d.cmt_raw()) {
                Some(Channel::Central) => rate_central += r,
                Some(Channel::Periph1) => rate_periph1 += r,
                Some(Channel::Periph2) => rate_periph2 += r,
                Some(Channel::Depot) => rate_depot += r,
                // Unreachable from a validated call: `check_dose_compartments`
                // (#375) rejects an infusion outside `infusable_compartments()`
                // up front, with the subject/time context this deep-in-the-walk
                // panic could never carry. Kept as a defensive guard, and
                // mirrored by `sens::propagate::active_rates_g` so the value
                // and gradient walks agree on what is unroutable.
                None => panic!(
                    "event-driven PK: infusion into compartment {} not supported \
                     for model {:?}. Supported: central for all models; depot (cmt 1) \
                     and peripheral(s) for oral models; periph1/2 for 2- and 3-cpt IV \
                     models — should have been rejected by `check_dose_compartments`.",
                    d.cmt_raw(),
                    pk_model
                ),
            }
        }
    }
    [rate_central, rate_periph1, rate_periph2, rate_depot]
}

/// Propagate the compartment-amount state across pre-built sub-event
/// bounds (the sorted+deduped sub-interval boundaries inside the
/// containing event interval — see [`compute_propagation_bounds`] /
/// [`EventSchedule`]). The input rate matrix is constant within each
/// `bounds.windows(2)` sub-interval.
///
/// `dose_lagtimes[k]` shifts dose `k`'s active-infusion window by that
/// amount; must be parallel to `doses`.
///
/// `reset_floor` is the time of the most recent system reset (EVID=3/4), or
/// `f64::NEG_INFINITY` when none has happened. Infusions whose (lagged) start
/// is strictly before `reset_floor` are treated as turned off — a reset stops
/// ongoing infusions, just as it zeros the compartments.
#[allow(clippy::too_many_arguments)]
fn propagate_with_bounds(
    state: &mut [f64],
    bounds: &[f64],
    pk: &PkParams,
    pk_model: PkModel,
    doses: &[DoseEvent],
    dose_lagtimes: &[f64],
    reset_floor: f64,
    eigen: &mut crate::sens::propagate::EigenCacheG,
    // The active rates of every sub-interval of `bounds`, parallel to
    // `bounds.windows(2)`, when the schedule precomputed them for exactly these
    // `doses` (`EventSchedule::rates_valid_for`, #1477); `None` asks `index`.
    precomputed: Option<&[[f64; 4]]>,
    index: &crate::dosing::DoseIndex,
) {
    for (wi, w) in bounds.windows(2).enumerate() {
        let s0 = w[0];
        let s1 = w[1];
        let dt = s1 - s0;
        if dt <= 0.0 {
            continue;
        }
        let [rate_central, rate_periph1, rate_periph2, rate_depot] = match precomputed {
            Some(r) => r[wi],
            None => {
                active_rates_at(0.5 * (s0 + s1), doses, dose_lagtimes, index, reset_floor, pk_model)
            }
        };

        // 2-/3-cpt dispatch goes through the per-walk eigendata memo (`eigen`) and
        // the single-source `*_core_g` propagators: the `sqrt`/`acos` eigenvalue
        // solve runs once per distinct param set and is reused across the walk's
        // intervals (the Schnider speedup), with the formula living once in `sens`.
        use crate::sens::propagate::{
            propagate_three_cpt_core_g, propagate_three_cpt_oral_core_g, propagate_two_cpt_core_g,
            propagate_two_cpt_oral_core_g, skip_step_on_cl_v,
        };
        // A degenerate `CL` or `V` empties the system, as superposition drops such a
        // dose, and a `NaN` one leaves an empty, unforced system empty (#2104). The 1-cpt
        // arms apply `skip_step_on_cl_v` inside their
        // `*_g` propagator; the 2-/3-cpt arms bypass the inline `*_g` wrappers for the
        // eigendata memo, so each applies it itself before the memo lookup.
        match pk_model {
            // Transit's and IG's convolution memory is not a finite state vector, so they
            // never use this walk: a static subject takes the closed-form superposition, an
            // IOV / time-varying-covariate subject the absorption walk
            // (`pk::absorption_walk`, #1560), and a `TIME` / SS / infusion / IG flip-flop
            // subject the ODE twin (#719).
            PkModel::OneCptTransit
            | PkModel::TwoCptTransit
            | PkModel::OneCptIg
            | PkModel::TwoCptIg => unreachable!(
                "{pk_model:?} is served by its closed form, the absorption walk or its ODE \
                 twin — never by this event-driven walk"
            ),
            PkModel::OneCptIv => {
                propagate_one_cpt(state, dt, pk, rate_central);
            }
            PkModel::OneCptOral => {
                propagate_one_cpt_oral(state, dt, pk, rate_central, rate_depot);
            }
            PkModel::TwoCptIv => {
                if skip_step_on_cl_v(state, pk.cl(), pk.v(), &[rate_central, rate_periph1]) {
                    continue;
                }
                if let Some(e) = eigen.two_cpt(pk.cl(), pk.v(), pk.q(), pk.v2()) {
                    propagate_two_cpt_core_g::<f64>(state, dt, &e, rate_central, rate_periph1);
                }
            }
            PkModel::TwoCptOral => {
                if skip_step_on_cl_v(
                    state,
                    pk.cl(),
                    pk.v(),
                    &[rate_central, rate_periph1, rate_depot],
                ) {
                    continue;
                }
                if let Some(e) = eigen.two_cpt(pk.cl(), pk.v(), pk.q(), pk.v2()) {
                    propagate_two_cpt_oral_core_g::<f64>(
                        state,
                        dt,
                        &e,
                        pk.ka(),
                        rate_central,
                        rate_periph1,
                        rate_depot,
                    );
                }
            }
            PkModel::ThreeCptIv => {
                if skip_step_on_cl_v(
                    state,
                    pk.cl(),
                    pk.v(),
                    &[rate_central, rate_periph1, rate_periph2],
                ) {
                    continue;
                }
                if let Some(e) = eigen.three_cpt(pk.cl(), pk.v(), pk.q(), pk.v2(), pk.q3(), pk.v3())
                {
                    propagate_three_cpt_core_g::<f64>(
                        state,
                        dt,
                        &e,
                        rate_central,
                        rate_periph1,
                        rate_periph2,
                    );
                }
            }
            PkModel::ThreeCptOral => {
                if skip_step_on_cl_v(
                    state,
                    pk.cl(),
                    pk.v(),
                    &[rate_central, rate_periph1, rate_periph2, rate_depot],
                ) {
                    continue;
                }
                if let Some(e) = eigen.three_cpt(pk.cl(), pk.v(), pk.q(), pk.v2(), pk.q3(), pk.v3())
                {
                    propagate_three_cpt_oral_core_g::<f64>(
                        state,
                        dt,
                        &e,
                        pk.ka(),
                        rate_central,
                        rate_periph1,
                        rate_periph2,
                        rate_depot,
                    );
                }
            }
        }
    }
}

/// 1-cpt linear propagator with constant input `rate` into central:
///   A(t+dt) = exp(-ke·dt)·A(t) + (rate/ke)·(1 - exp(-ke·dt))
///
/// Delegates to the single generic source `sens::propagate::propagate_one_cpt_g`
/// at `T = f64` — the gradient-less instantiation of the same analytical solution
/// the `Dual2` sensitivity walk uses. There is no separate f64 formula to drift.
pub fn propagate_one_cpt(state: &mut [f64], dt: f64, pk: &PkParams, rate: f64) {
    crate::sens::propagate::propagate_one_cpt_g::<f64>(state, dt, pk.cl(), pk.v(), rate);
}

// ─── Oral models ─────────────────────────────────────────────────────

/// 1-cpt oral propagator. State = `[A_depot, A_central]`. The dose-event
/// handler adds a bolus to state`0` (depot); during propagation the depot
/// drains into the central compartment via the absorption rate `ka`.
/// `rate_central` is a constant zero-order input into the central compartment
/// over this sub-interval — a depot-bypassing infusion (RATE>0 into cmt 2) —
/// added by linear superposition. `rate_depot` is a constant zero-order input
/// into the **depot** (RATE>0 into cmt 1, #400): zero-order release into the
/// depot, then first-order `ka` absorption into central.
pub fn propagate_one_cpt_oral(
    state: &mut [f64], dt: f64, pk: &PkParams, rate_central: f64, rate_depot: f64,
) {
    crate::sens::propagate::propagate_one_cpt_oral_g::<f64>(
        state,
        dt,
        pk.cl(),
        pk.v(),
        pk.ka(),
        rate_central,
        rate_depot,
    );
}

// ─── 3-compartment models ────────────────────────────────────────────

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::types::DoseEvent;
    use approx::assert_relative_eq;

    fn pk_one(cl: f64, v: f64) -> PkParams {
        let mut p = PkParams::default();
        p.values[crate::types::PK_IDX_CL] = cl;
        p.values[crate::types::PK_IDX_V] = v;
        p
    }

    fn pk_two(cl: f64, v1: f64, q: f64, v2: f64) -> PkParams {
        let mut p = PkParams::default();
        p.values[crate::types::PK_IDX_CL] = cl;
        p.values[crate::types::PK_IDX_V] = v1;
        p.values[crate::types::PK_IDX_Q] = q;
        p.values[crate::types::PK_IDX_V2] = v2;
        p
    }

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

    #[test]
    #[should_panic(expected = "modeled-RATE dose reached the analytical predictor")]
    fn event_driven_predictions_panics_on_modeled_dose() {
        // #324 / review #2: the analytical event-driven predictor must reject a
        // modeled-RATE dose *loudly in release too* (a real `assert!`, not a
        // `debug_assert!`). A modeled dose has rate == 0 but reports is_infusion(),
        // so before the guard it routed into the infusion closed form as a 0-rate
        // "infusion" — the #324 silent-bolus class. Direct call (bypassing the
        // public-entrypoint gates) confirms the predictor itself fails fast.
        use crate::types::RateMode;
        let modeled = DoseEvent::modeled(0.0, 100.0, 1, false, 0.0, RateMode::ModeledDuration);
        let subject = make_subject(vec![modeled], vec![1.0]);
        let pk = pk_one(5.0, 50.0);
        let _ = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subject,
            std::slice::from_ref(&pk),
            std::slice::from_ref(&pk),
            &[],
        );
    }

    /// #375: `CMT=0` is NONMEM's default dose compartment, and
    /// `check_dose_compartments` permits it on a **bolus** precisely because
    /// both analytical paths agree on it. `equilibrate_ss_state_event_driven`
    /// used to break that agreement for `SS=1`: it bailed to an all-zero state
    /// on `cmt == 0`, so the walk returned the single-dose curve while the
    /// superposition path returned the accumulated steady state.
    ///
    /// Anchored on the closed form rather than on the other path, so this pins
    /// the right answer and not merely agreement:
    /// `C_ss(t) = (D/V)·e^{−kt} / (1 − e^{−k·II})`.
    #[test]
    fn ss_dose_into_cmt_zero_equilibrates_like_the_default_compartment() {
        let (cl, v, amt, ii) = (5.0, 50.0, 100.0, 12.0);
        let obs_times = vec![1.0, 4.0, 8.0];
        let pk = pk_one(cl, v);
        let run = |cmt: usize| -> Vec<f64> {
            let dose = DoseEvent::new(0.0, amt, cmt, 0.0, true, ii);
            let subject = make_subject(vec![dose], obs_times.clone());
            event_driven_predictions(
                PkModel::OneCptIv,
                &DoseAttrMap::default(),
                &subject,
                std::slice::from_ref(&pk),
                &vec![pk; obs_times.len()],
                &[],
            )
        };
        let k = cl / v;
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|t| (amt / v) * (-k * t).exp() / (1.0 - (-k * ii).exp()))
            .collect();
        for (label, got) in [("cmt 0", run(0)), ("cmt 1", run(1))] {
            for (j, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() < 1e-9,
                    "{label} obs {j}: walk {g} vs closed-form steady state {e}"
                );
            }
        }
    }

    /// #375: the walk's routing `match` is the guard `check_dose_compartments`
    /// makes unreachable from a validated call. Direct call (bypassing the
    /// entry-point gates) confirms the predictor still fails loudly rather than
    /// silently dropping the infusion, and pins the message the sens walk
    /// mirrors.
    #[test]
    #[should_panic(expected = "infusion into compartment 2 not supported")]
    fn event_driven_predictions_panics_on_an_unroutable_infusion() {
        // `one_cpt_iv` has a single compartment, so cmt 2 has no rate channel.
        let infusion = DoseEvent::new(0.0, 100.0, 2, 20.0, false, 0.0);
        let subject = make_subject(vec![infusion], vec![1.0]);
        let pk = pk_one(5.0, 50.0);
        let _ = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subject,
            std::slice::from_ref(&pk),
            std::slice::from_ref(&pk),
            &[],
        );
    }

    /// #375's sibling: a bolus past the end of the state vector. Same contract —
    /// rejected up front, defensive panic if an internal caller skips validation.
    #[test]
    #[should_panic(expected = "should have been rejected by `check_dose_compartments`")]
    fn event_driven_predictions_panics_on_an_out_of_range_bolus() {
        let bolus = DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0);
        let subject = make_subject(vec![bolus], vec![1.0]);
        let pk = pk_one(5.0, 50.0);
        let _ = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subject,
            std::slice::from_ref(&pk),
            std::slice::from_ref(&pk),
            &[],
        );
    }

    // ── F (bioavailability) across RATE options (#324 / #419) ──
    // The active (event-driven) path applies F per NONMEM: a bolus (RATE=0) gets
    // F on the *amount* (so the curve is linear in F), while a rate-defined
    // infusion (RATE>0) holds the *rate* and F scales the *duration* (#419) - so
    // its curve is reshaped, not uniformly scaled. (Coded RATE -1/-2 never reach
    // here - they are rejected by the datareader, see #324.)

    #[test]
    fn f_bioavailability_scales_bolus_amount_linearly() {
        let (cl, v, amt) = (5.0, 50.0, 100.0);
        let obs_times = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
        let dose = DoseEvent::new(0.0, amt, 1, 0.0, false, 0.0); // bolus
        let subj = make_subject(vec![dose], obs_times.clone());
        let preds = |f: f64| {
            let mut pk = pk_one(cl, v);
            pk.values[crate::types::PK_IDX_F] = f;
            event_driven_predictions(
                PkModel::OneCptIv,
                &DoseAttrMap::default(),
                &subj,
                &vec![pk; 1],
                &vec![pk; obs_times.len()],
                &[],
            )
        };
        let full = preds(1.0);
        let half = preds(0.5);
        for (j, (&f, &h)) in full.iter().zip(half.iter()).enumerate() {
            assert!(f > 0.0, "expected nonzero conc at obs {j}");
            // Bolus amount scales linearly: F=0.5 halves every concentration.
            assert_relative_eq!(h, 0.5 * f, max_relative = 1e-9);
        }
    }

    #[test]
    fn f_bioavailability_reshapes_rate_defined_infusion_duration() {
        // Rate-defined infusion under F (#419): NONMEM holds the rate and scales
        // the duration to F·AMT/rate. So F=0.5 on (AMT=100, rate=25, T=4h) gives
        // rate 25 over 2h - identical to a *full-F* infusion delivering F·AMT=50
        // at rate 25 (also 2h), and NOT a uniform halving of the F=1 curve.
        let (cl, v) = (5.0, 50.0);
        let obs_times = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
        let preds = |amt: f64, f: f64| {
            let dose = DoseEvent::new(0.0, amt, 1, 25.0, false, 0.0);
            let subj = make_subject(vec![dose], obs_times.clone());
            let mut pk = pk_one(cl, v);
            pk.values[crate::types::PK_IDX_F] = f;
            event_driven_predictions(
                PkModel::OneCptIv,
                &DoseAttrMap::default(),
                &subj,
                &vec![pk; 1],
                &vec![pk; obs_times.len()],
                &[],
            )
        };
        let half_f = preds(100.0, 0.5); // F=0.5, AMT=100 -> rate 25 over 2 h
        let equiv_full = preds(50.0, 1.0); // F=1, AMT=50 -> rate 25 over 2 h (same)
        for (j, (&a, &b)) in half_f.iter().zip(equiv_full.iter()).enumerate() {
            assert_relative_eq!(a, b, max_relative = 1e-9);
            assert!(a > 0.0, "expected nonzero conc at obs {j}");
        }
        // The reshaped curve must NOT equal the old linear-in-F halving.
        let full = preds(100.0, 1.0);
        let differs = half_f.iter().zip(full.iter()).any(|(&h, &f)| (h - 0.5 * f).abs() > 1e-6);
        assert!(differs, "rate-defined infusion under F must reshape the curve, not halve it");
    }

    #[test]
    fn f_bioavailability_superposition_matches_event_driven_iv_bolus_and_infusion() {
        // Regression for #327. Bioavailability F must scale IV-bolus and
        // infusion doses on the analytical *superposition* path
        // (`predict_concentration`) exactly as it already does on the
        // event-driven path. Before the fix the superposition path silently
        // dropped F for these routes, so the same model gave F×-different
        // predictions for a no-TV subject (superposition) versus a TV/IOV
        // subject (event-driven). Asserts the two analytical paths agree at
        // F=0.4, including steady-state (SS) bolus and infusion. (Oral-model
        // infusions are covered separately by
        // `f_bioavailability_scales_oral_infusion_on_superposition`: the
        // event-driven path currently drops infusion input on oral models — a
        // distinct bug — so cross-path equality is not assertable there yet.)
        let f = 0.4_f64;
        let obs_times = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
        let with_f = |mut p: PkParams| {
            p.values[crate::types::PK_IDX_F] = f;
            p
        };

        // rate=0 → bolus; rate>0 → infusion (duration = amt/rate). IV doses go
        // to the central compartment (cmt 1); an oral-model infusion routes to
        // central (cmt 2) — the depot-bypass case.
        let bolus = |cmt: usize| DoseEvent::new(0.0, 100.0, cmt, 0.0, false, 0.0);
        let infusion = |cmt: usize| DoseEvent::new(0.0, 100.0, cmt, 25.0, false, 0.0);
        // Steady-state variants (ss=1, II=24 h). The SS closed forms are linear
        // in the dose too, so `f_scale` must apply there as well — and the
        // event-driven SS equilibration must agree.
        let ss_bolus = |cmt: usize| DoseEvent::new(0.0, 100.0, cmt, 0.0, true, 24.0);
        let ss_infusion = |cmt: usize| DoseEvent::new(0.0, 100.0, cmt, 25.0, true, 24.0);

        let cases: Vec<(&str, PkModel, PkParams, DoseEvent)> = vec![
            ("1cpt-iv bolus", PkModel::OneCptIv, with_f(pk_one(5.0, 50.0)), bolus(1)),
            ("1cpt-iv infusion", PkModel::OneCptIv, with_f(pk_one(5.0, 50.0)), infusion(1)),
            ("2cpt-iv bolus", PkModel::TwoCptIv, with_f(pk_two(5.0, 40.0, 3.0, 60.0)), bolus(1)),
            (
                "2cpt-iv infusion",
                PkModel::TwoCptIv,
                with_f(pk_two(5.0, 40.0, 3.0, 60.0)),
                infusion(1),
            ),
            (
                "3cpt-iv bolus",
                PkModel::ThreeCptIv,
                with_f(pk_three(5.0, 40.0, 3.0, 60.0, 1.0, 120.0)),
                bolus(1),
            ),
            (
                "3cpt-iv infusion",
                PkModel::ThreeCptIv,
                with_f(pk_three(5.0, 40.0, 3.0, 60.0, 1.0, 120.0)),
                infusion(1),
            ),
            // Steady-state (F!=1) across both routes and compartment counts.
            ("1cpt-iv SS bolus", PkModel::OneCptIv, with_f(pk_one(5.0, 50.0)), ss_bolus(1)),
            ("1cpt-iv SS infusion", PkModel::OneCptIv, with_f(pk_one(5.0, 50.0)), ss_infusion(1)),
            (
                "2cpt-iv SS infusion",
                PkModel::TwoCptIv,
                with_f(pk_two(5.0, 40.0, 3.0, 60.0)),
                ss_infusion(1),
            ),
            (
                "3cpt-iv SS infusion",
                PkModel::ThreeCptIv,
                with_f(pk_three(5.0, 40.0, 3.0, 60.0, 1.0, 120.0)),
                ss_infusion(1),
            ),
        ];

        for (label, model, pk, dose) in cases {
            // The single-dose paths are bit-for-bit equal; the event-driven SS
            // path uses finite-cycle equilibration vs the exact analytical SS
            // closed form, so allow a looser (but still tight) tolerance there.
            // The point of the SS cases is that `F` is applied to the SS arms —
            // any `F`-drop would be a ~F× discrepancy, far above this tolerance.
            let rtol = if dose.ss { 1e-3 } else { 1e-7 };
            let subj = make_subject(vec![dose], obs_times.clone());
            let superposition: Vec<f64> = obs_times
                .iter()
                .map(|&t| {
                    crate::pk::predict_concentration(
                        model,
                        &DoseAttrMap::default(),
                        &subj.doses,
                        t,
                        &pk,
                    )
                })
                .collect();
            let ev = event_driven_predictions(
                model,
                &DoseAttrMap::default(),
                &subj,
                &vec![pk; 1],
                &vec![pk; obs_times.len()],
                &[],
            );
            for (j, (&s, &e)) in superposition.iter().zip(ev.iter()).enumerate() {
                assert!(e > 0.0, "{label}: event-driven conc should be >0 at obs {j}");
                assert_relative_eq!(s, e, epsilon = 1e-9, max_relative = rtol);
            }
        }
    }

    #[test]
    fn f_bioavailability_reshapes_oral_infusion_on_superposition() {
        // #327/#419: an infusion on an oral model bypasses the depot and enters
        // central directly, so the analytical superposition path must apply F.
        // For a rate-defined infusion F holds the rate and scales the duration
        // (#419), so F=0.4 on AMT=100 at rate 25 (4 h) gives rate 25 over 1.6 h -
        // identical to a full-F infusion of F·AMT=40 at rate 25, and NOT 0.4x the
        // F=1 curve.
        let obs_times = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
        let preds = |amt: f64, f: f64| -> Vec<f64> {
            let doses = vec![DoseEvent::new(0.0, amt, 2, 25.0, false, 0.0)];
            let mut pk = pk_one_oral(5.0, 50.0, 1.2);
            pk.values[crate::types::PK_IDX_F] = f;
            obs_times
                .iter()
                .map(|&t| {
                    crate::pk::predict_concentration(
                        PkModel::OneCptOral,
                        &DoseAttrMap::default(),
                        &doses,
                        t,
                        &pk,
                    )
                })
                .collect()
        };
        let full = preds(100.0, 1.0);
        let half_f = preds(100.0, 0.4);
        let equiv_full = preds(40.0, 1.0);
        for ((&fu, &hf), &ef) in full.iter().zip(half_f.iter()).zip(equiv_full.iter()) {
            assert!(fu > 0.0, "oral infusion should give nonzero conc");
            assert_relative_eq!(hf, ef, max_relative = 1e-12);
        }
        assert!(
            half_f.iter().zip(full.iter()).any(|(&h, &f)| (h - 0.4 * f).abs() > 1e-6),
            "rate-defined oral infusion under F must reshape, not scale"
        );
    }

    #[test]
    fn lagtime_shifts_bolus_and_infusion_in_time() {
        let (cl, v, amt, lag) = (5.0, 50.0, 100.0, 1.5);
        // Sample strictly after the lag so the lagged curve is "on".
        let obs_times = vec![2.0, 3.0, 5.0, 9.0];
        let shifted: Vec<f64> = obs_times.iter().map(|t| t - lag).collect();
        for &rate in &[0.0_f64, 25.0] {
            // Lagged dose, sampled at t.
            let subj_lag = make_subject(
                vec![DoseEvent::new(0.0, amt, 1, rate, false, 0.0)],
                obs_times.clone(),
            );
            let mut pk_lag = pk_one(cl, v);
            pk_lag.values[crate::types::PK_IDX_LAGTIME] = lag;
            let lagged = event_driven_predictions(
                PkModel::OneCptIv,
                &DoseAttrMap::default(),
                &subj_lag,
                &vec![pk_lag; 1],
                &vec![pk_lag; obs_times.len()],
                &[],
            );

            // Same dose, no lag, sampled at t-L.
            let subj_nolag =
                make_subject(vec![DoseEvent::new(0.0, amt, 1, rate, false, 0.0)], shifted.clone());
            let pk_nolag = pk_one(cl, v); // lagtime defaults to 0
            let unlagged = event_driven_predictions(
                PkModel::OneCptIv,
                &DoseAttrMap::default(),
                &subj_nolag,
                &vec![pk_nolag; 1],
                &vec![pk_nolag; shifted.len()],
                &[],
            );

            for (j, (&l, &u)) in lagged.iter().zip(unlagged.iter()).enumerate() {
                assert!(u > 0.0, "rate={rate}: expected nonzero conc at obs {j}");
                // C_lagged(t) == C_unlagged(t - L).
                assert_relative_eq!(l, u, max_relative = 1e-9);
            }
        }
    }

    // ── The record convention (#1073) ─────────────────────────────────────
    //
    // The ODE walk's twin of these lives in `ode/predictions_tests.rs`. Both
    // production engines carry the same rule and both must be pinned: the ODE half
    // is what the issue was filed against, but the closed-form half was found to have
    // the same defect on reading the code, and it is the engine `fit()` uses for every
    // analytic model.

    /// Time-varying `CL` snapshot per record.
    fn ed_lagged_fixture(
        lag: f64, cl_dose_row: f64, cl_last_obs: f64,
    ) -> (Subject, Vec<PkParams>, Vec<PkParams>) {
        // t=0   bolus 1000, no lag        (CL = CL_A)
        // t=5   obs                       (CL = CL_A)
        // t=6   dose row, bolus 500, lag  (CL = cl_dose_row)
        // t=10  obs                       (CL = cl_last_obs)
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
            DoseEvent::new(6.0, 500.0, 1, 0.0, false, 0.0),
        ];
        let subj = make_subject(doses, vec![5.0, 10.0]);
        let (cl_a, v) = (20.0, 100.0);
        let mut pk_dose_0 = pk_one(cl_a, v);
        let mut pk_dose_1 = pk_one(cl_dose_row, v);
        pk_dose_0.values[crate::types::PK_IDX_LAGTIME] = 0.0;
        pk_dose_1.values[crate::types::PK_IDX_LAGTIME] = lag;
        let pk_obs = vec![pk_one(cl_a, v), pk_one(cl_last_obs, v)];
        (subj, vec![pk_dose_0, pk_dose_1], pk_obs)
    }

    #[test]
    fn ed_lagged_arrival_segment_runs_on_the_next_record_not_the_dose_row() {
        // #1073 on the CLOSED-FORM walk. The `(dose row, arrival]` segment is bounded
        // by the t=8 observation, not by the t=6 dose row: an arrival is a state jump,
        // not a `$PK` evaluation, so it supplies no parameters and merely subdivides
        // the interval the t=8 record terminates.
        //
        //   (0, 5]  CL_A   (5, 6]  CL_A (the dose row)   (6, 9]  CL_C   (9, 10]  CL_C
        //
        // Asserted through a hand-computed closed form on the SEGMENT's parameters, not
        // through an aggregated objective: an OFV moves for either half of the fix and
        // isolates neither.
        let (v, cl_a, cl_c) = (100.0, 20.0, 5.0);
        let (ka, kc) = (cl_a / v, cl_c / v);
        let (subj, pk_dose, pk_obs) = ed_lagged_fixture(3.0, cl_a, cl_c);

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );

        let a6 = 1000.0 * (-6.0 * ka).exp();
        let a9_minus = a6 * (-3.0 * kc).exp();
        let expected = (a9_minus + 500.0) * (-kc).exp() / v;
        // The pre-#1073 reading: the dose row's snapshot stretched to the arrival.
        let stale = (a6 * (-3.0 * ka).exp() + 500.0) * (-kc).exp() / v;

        assert_relative_eq!(preds[1], expected, max_relative = 1e-12);
        assert!(
            (expected - stale).abs() > 0.5,
            "the fixture must separate the two conventions: {expected} vs {stale}"
        );
    }

    #[test]
    fn ed_a_zero_lagtime_dose_still_takes_its_own_row_for_the_incoming_segment() {
        // The mutation the other direction. With `ALAG = 0` the dose record and the
        // arrival coincide, and skipping the `DoseRecord` push as an "optimisation"
        // would send the segment ENDING at t=6 looking forward past the dose to the
        // t=8 record — because since #1073 the arrival is no longer a parameter source.
        // Here the dose row carries CL_A and the next record CL_C, so the two differ.
        let (v, cl_a, cl_c) = (100.0, 20.0, 5.0);
        let (ka, kc) = (cl_a / v, cl_c / v);
        let (subj, pk_dose, pk_obs) = ed_lagged_fixture(0.0, cl_a, cl_c);

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );

        // (0, 6] on the dose row's CL_A, then (6, 10] on the t=10 record's CL_C.
        let a6 = 1000.0 * (-6.0 * ka).exp();
        let expected = (a6 + 500.0) * (-4.0 * kc).exp() / v;
        // Dropping the dose record: (0, 10] would all run on CL_C.
        let stale = (1000.0 * (-6.0 * kc).exp() + 500.0) * (-4.0 * kc).exp() / v;

        assert_relative_eq!(preds[1], expected, max_relative = 1e-12);
        assert!(
            (expected - stale).abs() > 0.5,
            "the fixture must separate the two conventions: {expected} vs {stale}"
        );
    }

    #[test]
    fn ed_a_record_inside_the_dose_to_arrival_window_does_not_move_the_prediction() {
        // The invariance half, and the stronger of the two: inserting an extra record
        // inside `[dose row, arrival]` that carries the SAME covariate as the record
        // already governing that interval must change nothing. It holds for a reason
        // rather than by arithmetic coincidence, so it survives a fix that happens to
        // land on the value above. NONMEM 7.6.0 is invariant here; ferx was not
        // (`tvcov_lag_saltation_nonmem_anchor`, anchor C).
        let (v, cl_a, cl_c) = (100.0, 20.0, 5.0);
        let (subj, pk_dose, pk_obs) = ed_lagged_fixture(3.0, cl_a, cl_c);
        let base = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );

        // Same subject with an extra EVID=2 record at t=7.5 — inside `(6, 9]` — that
        // carries the covariate of the record already governing the interval (CL_C).
        let mut subj_extra = subj.clone();
        subj_extra.pk_only_times = vec![7.5];
        let pk_only = vec![pk_one(cl_c, v)];
        let extra = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj_extra,
            &pk_dose,
            &pk_obs,
            &pk_only,
        );

        assert_relative_eq!(extra[1], base[1], max_relative = 1e-12);
        // And the guard that the fixture is live at all: an extra record carrying a
        // DIFFERENT covariate must move it, or the invariance above is vacuous.
        let pk_only_other = vec![pk_one(cl_a, v)];
        let moved = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj_extra,
            &pk_dose,
            &pk_obs,
            &pk_only_other,
        );
        assert!(
            (moved[1] - base[1]).abs() > 1e-3,
            "fixture is inert: a differing covariate on the inserted record changed \
             nothing ({} vs {})",
            moved[1],
            base[1]
        );
    }

    // ── System resets (EVID=3 / EVID=4) ───────────────────────────────────

    #[test]
    fn reset_evid3_zeros_compartments() {
        // 1-cpt IV bolus at t=0, system reset (EVID=3) at t=5. Observations
        // after the reset must read ~0: the reset emptied every compartment
        // and there is no later dose.
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
        let obs_times = vec![1.0, 6.0, 10.0];
        let mut subj = make_subject(doses, obs_times.clone());
        subj.reset_times = vec![5.0];
        let pk = pk_one(10.0, 100.0);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        assert!(preds[0] > 0.0, "pre-reset obs should be positive");
        assert_relative_eq!(preds[1], 0.0, epsilon = 1e-12);
        assert_relative_eq!(preds[2], 0.0, epsilon = 1e-12);
    }

    #[test]
    fn reset_evid4_dose_into_emptied_system_matches_fresh_dose() {
        // Dose at t=0, then reset + dose (EVID=4) at t=10. Predictions at and
        // after t=10 must equal a single fresh 500 mg dose given at t=10 — the
        // prior drug is zeroed before the new dose lands.
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
            DoseEvent::new(10.0, 500.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![10.0, 12.0, 15.0];
        let mut subj = make_subject(doses, obs_times.clone());
        subj.reset_times = vec![10.0];
        let pk = pk_one(8.0, 50.0);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );

        let fresh = vec![DoseEvent::new(10.0, 500.0, 1, 0.0, false, 0.0)];
        for (i, &t) in obs_times.iter().enumerate() {
            let expected = crate::pk::predict_concentration(
                PkModel::OneCptIv,
                &DoseAttrMap::default(),
                &fresh,
                t,
                &pk,
            );
            assert_relative_eq!(preds[i], expected, epsilon = 1e-10, max_relative = 1e-10);
        }
    }

    #[test]
    fn reset_turns_off_ongoing_infusion() {
        // Infusion 0–8 h started at t=0; a reset at t=4 (mid-infusion) zeros
        // the state AND turns the infusion off, so an obs at t=6 reads ~0.
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 125.0, false, 0.0)];
        let obs_times = vec![3.0, 6.0];
        let mut subj = make_subject(doses, obs_times.clone());
        subj.reset_times = vec![4.0];
        let pk = pk_one(10.0, 100.0);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        assert!(preds[0] > 0.0, "mid-infusion pre-reset obs should be positive");
        assert_relative_eq!(preds[1], 0.0, epsilon = 1e-12);
    }

    /// #1477: the schedule's precomputed per-sub-interval rates must reproduce the walk's
    /// per-call scan **bit for bit**, including the walk's *running* reset floor. The fixture
    /// makes every branch of `active_rates_at` live on the precomputed side: two overlapping
    /// infusions (summed in dose order), a reset mid-infusion, a lagged second dose, and a lagged
    /// SS infusion whose previous cycle is still running at its record (#1121 residual window,
    /// `lag = 11 > II − T_inf = 10`, so the seeded state keeps delivering on `[20, 21]`) with a
    /// second reset inside that pre-arrival window; the scan side is forced by invalidating the
    /// key (also the route an `F`-reshaped or η-resolved dose takes). Mutations: ignoring the
    /// reset floor keeps 175 running past 4 h (5 h obs diverges); skipping the lag misplaces the
    /// 2.5-6.5 h window (3 h obs diverges); testing the residual window against a stale floor
    /// keeps 100 running past the 20.6 h reset (21 h obs diverges; a zero-lag SS dose cannot see
    /// that, PR #1482).
    ///
    /// Since #1587 the 20.6 h reset also **cancels** the SS dose's own lagged arrival window
    /// `[31, 33]` (its record, 20 h, precedes the reset, as NONMEM measures it:
    /// `nonmem_anchor/evid_reset_lag`). A fourth dose recorded after the reset (25 h, lag 6)
    /// lands on the same window, so the lagged-arrival branch stays live, and the 32 h interval
    /// reads 100, not 200.
    #[test]
    fn precomputed_interval_rates_match_the_per_call_scan_bit_for_bit() {
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 125.0, false, 0.0),
            DoseEvent::new(2.0, 200.0, 1, 50.0, false, 0.0),
            DoseEvent::new(20.0, 200.0, 1, 100.0, true, 12.0),
            DoseEvent::new(25.0, 200.0, 1, 100.0, false, 0.0),
        ];
        let obs_times = vec![1.0, 2.7, 3.0, 5.0, 7.0, 10.0, 20.3, 21.0, 23.0, 30.0, 32.0];
        let mut subj = make_subject(doses, obs_times.clone());
        subj.reset_times = vec![4.0, 20.6];
        let lag = vec![0.0, 0.5, 11.0, 6.0];
        let pk = pk_two(10.0, 50.0, 5.0, 100.0);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];
        // The SS dose is the residual-window case, not the arrival-window one: its
        // previous cycle's infusion crosses the record and ends at 21 h.
        assert!(crate::dosing::ss_seeded_at_record(&subj.doses[2], lag[2]));
        assert_eq!(
            crate::dosing::ss_residual_infusion_ends(
                &subj.doses[2],
                lag[2],
                1.0,
                f64::NEG_INFINITY,
                f64::INFINITY
            )
            .collect::<Vec<_>>(),
            vec![21.0]
        );
        let sched = EventSchedule::for_subject(&subj, PkModel::TwoCptIv, &subj.doses, &lag);
        assert!(sched.rates_valid_for(&subj.doses));
        // The precompute is live and sees each regime: the 2.5–6.5 h overlap before
        // the reset (125 + 50), quiet stretches, and the SS infusion alone.
        let central: Vec<f64> = sched.rates_per_interval.iter().flatten().map(|r| r[0]).collect();
        for want in [175.0, 125.0, 0.0, 100.0] {
            assert!(central.contains(&want), "no sub-interval at rate {want}: {central:?}");
        }
        let interval_ending_at_obs = |t: f64| -> &[[f64; 4]] {
            let (i, _) = sched
                .events
                .iter()
                .enumerate()
                .find(|(_, e)| e.kind == EventKind::Obs && e.time == t)
                .unwrap_or_else(|| panic!("obs at {t} h"));
            &sched.rates_per_interval[i - 1]
        };
        // After the 4 h reset both running infusions are off: the sub-interval
        // containing 5 h reads 0, not 175 — the reset-floor branch on this side.
        assert!(
            interval_ending_at_obs(5.0).iter().all(|r| r[0] == 0.0),
            "interval ending at 5 h must be quiet after the 4 h reset: {:?}",
            interval_ending_at_obs(5.0)
        );
        // The residual window is live on the precompute side: between the SS record
        // at 20 h and the 20.3 h observation the previous cycle's 100 still runs,
        // ten hours before the dose's own arrival window `[31, 33]`.
        assert!(
            interval_ending_at_obs(20.3).iter().all(|r| r[0] == 100.0),
            "interval ending at 20.3 h must carry the residual 100: {:?}",
            interval_ending_at_obs(20.3)
        );
        // …and the residual test reads the *running* floor: the 20.6 h reset sits
        // inside the pre-arrival window, after which `d.time >= reset_floor` fails and
        // the residual is off for the rest of `[20.6, 21]`.
        assert!(
            interval_ending_at_obs(21.0).iter().all(|r| r[0] == 0.0),
            "interval ending at 21 h must be quiet after the 20.6 h reset: {:?}",
            interval_ending_at_obs(21.0)
        );
        // A lagged arrival window is live too — the post-reset dose's, alone: the SS
        // dose's window on the same `[31, 33]` was cancelled by the 20.6 h reset its
        // record precedes (#1587), so 100, not 200.
        assert!(
            interval_ending_at_obs(32.0).iter().all(|r| r[0] == 100.0),
            "interval ending at 32 h must carry only the post-reset dose's 100: {:?}",
            interval_ending_at_obs(32.0)
        );

        let fast = event_driven_predictions_with_schedule(
            PkModel::TwoCptIv,
            &DoseAttrMap::default(),
            &subj,
            &sched,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let mut scan = sched.clone();
        scan.rates_dose_key.clear();
        assert!(!scan.rates_valid_for(&subj.doses), "an empty key must force the scan");
        let slow = event_driven_predictions_with_schedule(
            PkModel::TwoCptIv,
            &DoseAttrMap::default(),
            &subj,
            &scan,
            &pk_dose,
            &pk_obs,
            &[],
        );
        assert_eq!(fast.len(), obs_times.len());
        for (j, (a, b)) in fast.iter().zip(slow.iter()).enumerate() {
            assert!(a.is_finite(), "obs {j} non-finite: {a}");
            assert_eq!(a.to_bits(), b.to_bits(), "obs {j}: precomputed {a} vs scanned {b}");
        }
        // The pre-reset observations see drug and the post-reset ones do not — so the
        // identity above is between two live numbers, not two zeros. 20.3 h sits
        // inside the seeded residual window (drug present, still infusing); 21 h is
        // past the 20.6 h reset (zeroed, quiet); 32 h is inside the arrival window.
        assert!(fast[2] > 0.0 && fast[3] == 0.0, "{fast:?}");
        assert!(fast[6] > 0.0 && fast[7] == 0.0 && fast[10] > 0.0, "{fast:?}");
    }

    /// #1586: an `SS=1` record stops an infusion running across it, on **both** sides of
    /// the #1477 schedule cache. The fixture is `nonmem_anchor/ss_infusion_stop`'s ID 2: a
    /// depot infusion over 0–20 h and an `SS=1` depot bolus at 10 h, under which NONMEM
    /// stops the infusion at the record. The precomputed rates read the depot rate 10
    /// before the record and 0 after it; the per-call scan agrees bit for bit; and both
    /// equal NONMEM's `ADVAN2` `PRED` (`nonmem_anchor/results/ss_infusion_stop.sdtab`, ID
    /// 2, which the closed form of the rule reproduces to 4.4e-15). (Superposition is no
    /// oracle here: a depot infusion is the event walk's alone.) So a gate dropped from
    /// `active_rates_at` reddens the rate and value assertions, and a gate applied to only
    /// one of the two paths reddens the bit-identity.
    #[test]
    fn an_ss_record_stops_a_running_infusion_in_the_cached_and_the_scanned_rates() {
        let mut pk = pk_one(2.0, 20.0);
        pk.values[crate::types::PK_IDX_KA] = 0.15;
        let doses = vec![
            DoseEvent::new(0.0, 200.0, 1, 10.0, false, 0.0),
            DoseEvent::new(10.0, 100.0, 1, 0.0, true, 12.0),
        ];
        let obs_times = vec![5.0, 9.5, 10.5, 15.0, 21.0, 24.0];
        let nonmem = [
            6.2570563172064453E-01,
            1.6039692802659027E+00,
            3.7463032710843924E+00,
            4.5306314936372178E+00,
            3.6939077991145917E+00,
            3.0926472497801702E+00,
        ];
        let subj = make_subject(doses, obs_times.clone());
        let lag = vec![0.0; subj.doses.len()];
        let sched = EventSchedule::for_subject(&subj, PkModel::OneCptOral, &subj.doses, &lag);
        assert!(sched.rates_valid_for(&subj.doses));
        let depot_rate_ending_at = |t: f64| -> Vec<f64> {
            let (i, _) = sched
                .events
                .iter()
                .enumerate()
                .find(|(_, e)| e.kind == EventKind::Obs && e.time == t)
                .unwrap_or_else(|| panic!("obs at {t} h"));
            sched.rates_per_interval[i - 1].iter().map(|r| r[3]).collect()
        };
        assert!(
            depot_rate_ending_at(9.5).iter().all(|&r| r == 10.0),
            "before the record the infusion runs: {:?}",
            depot_rate_ending_at(9.5)
        );
        for t in [10.5, 15.0] {
            assert!(
                depot_rate_ending_at(t).iter().all(|&r| r == 0.0),
                "after the `SS=1` record at 10 h the infusion is stopped (t = {t}): {:?}",
                depot_rate_ending_at(t)
            );
        }

        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];
        let fast = event_driven_predictions_with_schedule(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &sched,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let mut scan = sched.clone();
        scan.rates_dose_key.clear();
        assert!(!scan.rates_valid_for(&subj.doses));
        let slow = event_driven_predictions_with_schedule(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &scan,
            &pk_dose,
            &pk_obs,
            &[],
        );
        assert_eq!(fast.len(), nonmem.len());
        for (j, (want, (a, b))) in nonmem.iter().zip(fast.iter().zip(&slow)).enumerate() {
            assert!(a.is_finite(), "obs {j} non-finite: {a}");
            assert_eq!(a.to_bits(), b.to_bits(), "obs {j}: precomputed {a} vs scanned {b}");
            // Measured ≤ 1.1e-15 relative at the fix (91× headroom); the defect is +14 % at
            // 15 h.
            assert_relative_eq!(*a, *want, max_relative = 1e-13);
        }
    }

    /// A dose whose `(rate, duration)` no longer matches what the schedule was built
    /// from — bioavailability reshaping a rate, a modeled dose resolving per η — must
    /// not be served the cached rates (#1477).
    #[test]
    fn precomputed_interval_rates_are_declined_for_reshaped_doses() {
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 125.0, false, 0.0)];
        let subj = make_subject(doses, vec![1.0, 9.0]);
        let sched = EventSchedule::for_subject(&subj, PkModel::OneCptIv, &subj.doses, &[]);
        assert!(sched.rates_valid_for(&subj.doses));
        let mut reshaped = subj.doses.clone();
        reshaped[0].rate *= 0.5;
        assert!(!sched.rates_valid_for(&reshaped), "a changed rate invalidates");
        let mut longer = subj.doses.clone();
        longer[0].duration += 1.0;
        assert!(!sched.rates_valid_for(&longer), "a changed duration invalidates");
        assert!(!sched.rates_valid_for(&[]), "a different dose count invalidates");
    }

    #[test]
    fn reset_zeros_depot_for_oral_model() {
        // Oral model: the dose lands in the depot (state[0]) and observations
        // read central (state[1]). A reset must zero BOTH compartments, so an
        // EVID=4 redose reproduces the fresh-dose curve even though drug was
        // still in the depot/central at reset time.
        let mut pk = pk_one(8.0, 50.0);
        pk.values[crate::types::PK_IDX_KA] = 1.2;
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
            DoseEvent::new(10.0, 1000.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![10.5, 12.0, 16.0];
        let mut subj = make_subject(doses, obs_times.clone());
        subj.reset_times = vec![10.0]; // EVID=4 at t=10

        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];
        let preds = event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );

        let fresh = vec![DoseEvent::new(10.0, 1000.0, 1, 0.0, false, 0.0)];
        for (i, &t) in obs_times.iter().enumerate() {
            let expected = crate::pk::predict_concentration(
                PkModel::OneCptOral,
                &DoseAttrMap::default(),
                &fresh,
                t,
                &pk,
            );
            assert_relative_eq!(preds[i], expected, epsilon = 1e-10, max_relative = 1e-10);
        }
    }

    #[test]
    fn reset_zeros_peripheral_for_two_cpt() {
        // 2-cpt: a reset must empty the peripheral compartment too, not just
        // central. After a long first interval drug has distributed into the
        // periphery; a reset+redose must still match a lone fresh dose.
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
            DoseEvent::new(20.0, 1000.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![20.5, 24.0, 32.0];
        let mut subj = make_subject(doses, obs_times.clone());
        subj.reset_times = vec![20.0];
        let pk = pk_two(5.0, 30.0, 2.0, 50.0);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::TwoCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let fresh = vec![DoseEvent::new(20.0, 1000.0, 1, 0.0, false, 0.0)];
        for (i, &t) in obs_times.iter().enumerate() {
            let expected = crate::pk::predict_concentration(
                PkModel::TwoCptIv,
                &DoseAttrMap::default(),
                &fresh,
                t,
                &pk,
            );
            assert_relative_eq!(preds[i], expected, epsilon = 1e-9, max_relative = 1e-9);
        }
    }

    // ── Equivalence with superposition (constant pk_params) ───────────────────

    #[test]
    fn one_cpt_iv_bolus_matches_superposition_single_dose() {
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
        let obs_times = vec![0.0, 1.0, 2.0, 5.0, 10.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_one(10.0, 100.0);
        let pk_dose = vec![pk; 1];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::OneCptIv,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (a, e) in preds.iter().zip(expected.iter()) {
            assert_relative_eq!(*a, *e, epsilon = 1e-10);
        }
    }

    #[test]
    fn one_cpt_iv_bolus_matches_superposition_multi_dose() {
        let doses = vec![
            DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0),
            DoseEvent::new(8.0, 500.0, 1, 0.0, false, 0.0),
            DoseEvent::new(16.0, 500.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![1.0, 4.0, 8.5, 12.0, 18.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_one(5.0, 80.0);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::OneCptIv,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (i, (a, e)) in preds.iter().zip(expected.iter()).enumerate() {
            assert_relative_eq!(*a, *e, epsilon = 1e-10, max_relative = 1e-10);
            // Sanity: predictions are positive after the first dose.
            assert!(*a > 0.0, "obs {} should be positive, got {}", i, a);
        }
    }

    #[test]
    fn one_cpt_infusion_matches_superposition() {
        // 1000 mg over 2h infusion, then observe.
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 500.0, false, 0.0)];
        let obs_times = vec![0.5, 1.0, 2.0, 4.0, 8.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_one(10.0, 100.0);
        let pk_dose = vec![pk; 1];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::OneCptIv,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (a, e) in preds.iter().zip(expected.iter()) {
            assert_relative_eq!(*a, *e, epsilon = 1e-9, max_relative = 1e-9);
        }
    }

    #[test]
    fn two_cpt_iv_bolus_matches_superposition() {
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 1000.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![0.5, 2.0, 6.0, 12.5, 18.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_two(5.0, 30.0, 2.0, 50.0);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::TwoCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::TwoCptIv,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (i, (a, e)) in preds.iter().zip(expected.iter()).enumerate() {
            assert_relative_eq!(*a, *e, epsilon = 1e-9, max_relative = 1e-9,);
            assert!(*a > 0.0, "obs {} should be positive, got {}", i, a);
        }
    }

    #[test]
    fn two_cpt_infusion_matches_superposition() {
        // 1000 mg over 2h infusion into central, multi-dose.
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 500.0, false, 0.0),
            DoseEvent::new(12.0, 1000.0, 1, 500.0, false, 0.0),
        ];
        let obs_times = vec![0.5, 1.0, 2.0, 6.0, 12.5, 14.0, 18.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_two(5.0, 30.0, 2.0, 50.0);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::TwoCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::TwoCptIv,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (i, (a, e)) in preds.iter().zip(expected.iter()).enumerate() {
            assert_relative_eq!(*a, *e, epsilon = 1e-8, max_relative = 1e-8,);
            assert!(*a > 0.0, "obs {} should be positive, got {}", i, a);
        }
    }

    // ── TV-covariate effect: changing CL between doses changes elimination ───

    #[test]
    fn one_cpt_tv_cl_changes_decay_rate() {
        // Single dose at t=0, two observations: CL doubles between the two
        // observations.
        //
        // NONMEM convention (end-of-interval / current-record): each
        // propagation [t_{i-1}, t_i] uses the PK params evaluated AT t_i
        // (`$PK runs at every record, ADVAN propagates to that record`).
        // So:
        //   [0, t1=1]: uses pk at obs1 = pk_low  → ke = 0.05
        //   [t1, t2]:  uses pk at obs2 = pk_high → ke = 0.10
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
        let obs_times = vec![1.0, 2.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk_low = pk_one(5.0, 100.0); // ke = 0.05
        let pk_high = pk_one(10.0, 100.0); // ke = 0.10
        let pk_dose = vec![pk_low];
        let pk_obs = vec![pk_low, pk_high]; // pk changes at obs2

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );

        // [0, 1] uses pk_low (= pk at obs1):
        //   A1(1) = 1000 * exp(-0.05) ≈ 951.23
        //   C(1)  = 9.5123
        let a1_at_t1 = 1000.0 * (-0.05f64).exp();
        let c1_expected = a1_at_t1 / 100.0;
        assert_relative_eq!(preds[0], c1_expected, epsilon = 1e-12);

        // [1, 2] uses pk_high (= pk at obs2). End-of-interval — the new CL
        // applies to the interval BEFORE its record:
        //   A1(2) = A1(1) * exp(-0.10) ≈ 951.23 * 0.9048 ≈ 860.71
        //   C(2)  = 8.6071
        let a1_at_t2 = a1_at_t1 * (-0.10f64).exp();
        let c2_expected = a1_at_t2 / 100.0; // V from pk_high == 100 anyway.
        assert_relative_eq!(preds[1], c2_expected, epsilon = 1e-12);
    }

    #[test]
    fn one_cpt_tv_cl_between_doses_changes_decay() {
        // Two doses, with CL doubling between them.
        //
        // End-of-interval (NONMEM) propagation:
        //   [0, t_obs1=5]:  uses pk at obs1  = pk_low
        //   [5, t_dose2=10]: uses pk at dose2 = pk_high
        //   [10, t_obs2=12]: uses pk at obs2  = pk_high
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
            DoseEvent::new(10.0, 1000.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![5.0, 12.0];
        let subj = make_subject(doses, obs_times);
        let pk_low = pk_one(5.0, 100.0); // ke = 0.05
        let pk_high = pk_one(10.0, 100.0); // ke = 0.10
        let pk_dose = vec![pk_low, pk_high];
        let pk_obs = vec![pk_low, pk_high];

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );

        // [0, 5] uses pk_low (pk at obs1):
        //   A1(5) = 1000 * exp(-0.05*5) = 778.80, C = 7.788
        let a1_at_5 = 1000.0 * (-0.05f64 * 5.0).exp();
        let c5_expected = a1_at_5 / 100.0;
        assert_relative_eq!(preds[0], c5_expected, epsilon = 1e-12);

        // [5, 10] uses pk_high (pk at dose2): ke=0.10 for 5h.
        //   A1(10⁻) = 778.80 * exp(-0.10*5) = 472.37
        // After dose2: A1(10⁺) = 472.37 + 1000 = 1472.37
        // [10, 12] uses pk_high (pk at obs2): ke=0.10 for 2h.
        //   A1(12) = 1472.37 * exp(-0.10*2) = 1205.49, C = 12.0549
        let a1_at_10_minus = a1_at_5 * (-0.10f64 * 5.0).exp();
        let a1_at_10_plus = a1_at_10_minus + 1000.0;
        let a1_at_12 = a1_at_10_plus * (-0.10f64 * 2.0).exp();
        let c12_expected = a1_at_12 / 100.0;
        assert_relative_eq!(preds[1], c12_expected, epsilon = 1e-12);
    }

    #[test]
    fn supports_event_driven_gates_supported_models_only() {
        // Now covers all analytical PK models.
        assert!(supports_event_driven(PkModel::OneCptIv));
        assert!(supports_event_driven(PkModel::OneCptOral));
        assert!(supports_event_driven(PkModel::TwoCptIv));
        assert!(supports_event_driven(PkModel::TwoCptOral));
        assert!(supports_event_driven(PkModel::ThreeCptIv));
        assert!(supports_event_driven(PkModel::ThreeCptOral));
    }

    // ── Oral and 3-cpt: equivalence with the existing single-dose
    //   superposition path when pk_params are constant ─────────────────

    fn pk_one_oral(cl: f64, v: f64, ka: f64) -> PkParams {
        let mut p = PkParams::default();
        p.values[crate::types::PK_IDX_CL] = cl;
        p.values[crate::types::PK_IDX_V] = v;
        p.values[crate::types::PK_IDX_KA] = ka;
        p
    }

    fn pk_two_oral(cl: f64, v1: f64, q: f64, v2: f64, ka: f64) -> PkParams {
        let mut p = PkParams::default();
        p.values[crate::types::PK_IDX_CL] = cl;
        p.values[crate::types::PK_IDX_V] = v1;
        p.values[crate::types::PK_IDX_Q] = q;
        p.values[crate::types::PK_IDX_V2] = v2;
        p.values[crate::types::PK_IDX_KA] = ka;
        p
    }

    fn pk_three(cl: f64, v1: f64, q2: f64, v2: f64, q3: f64, v3: f64) -> PkParams {
        let mut p = PkParams::default();
        p.values[crate::types::PK_IDX_CL] = cl;
        p.values[crate::types::PK_IDX_V] = v1;
        p.values[crate::types::PK_IDX_Q] = q2;
        p.values[crate::types::PK_IDX_V2] = v2;
        p.values[crate::types::PK_IDX_Q3] = q3;
        p.values[crate::types::PK_IDX_V3] = v3;
        p
    }

    fn pk_three_oral(cl: f64, v1: f64, q2: f64, v2: f64, q3: f64, v3: f64, ka: f64) -> PkParams {
        let mut p = pk_three(cl, v1, q2, v2, q3, v3);
        p.values[crate::types::PK_IDX_KA] = ka;
        p
    }

    /// #2104: the event-driven walk and the superposition closed forms serve the same value, or
    /// both `NaN`, for every degenerate `CL` / `V` on every closed-form model, so a prediction
    /// does not depend on whether a covariate varies over time. (The walk used to *skip* the step
    /// on `CL ≤ 0`, keeping the dose with no elimination: `AMT / V` = 6.25 on every IV row where
    /// superposition served 0; neither engine caught `+inf`, the walk formed `0 / 0`.)
    ///
    /// Three dosing histories: one bolus (an observation on its arrival), two boluses (the
    /// second lands on residual drug), two infusions (an observation on an infusion's start,
    /// where the state is still empty but superposition already sums the dose). A `NaN` `CL` / `V`
    /// is in the table too: both engines keep it (#2039).
    ///
    /// Mutations (run): dropping the degenerate check in `observe_central_g` kills the `CL = 0`
    /// row at `t = 0`; its `NaN`-`CL` check the `NaN` `CL` row at `t = 0`; its `dosed ||` the
    /// infusion history's `NaN` `CL` row at `t = 1`; its `v.is_nan()` half the infusion history's
    /// `V = NaN` row at `t = 0`; the `NaN` early return in `single_dose_concentration` the 2-cpt
    /// infusion `CL = NaN` row at `t = 1`; the `+inf` half of `cl_or_v_degenerate` or the early
    /// return in `single_dose_concentration` the `CL = +inf` rows; the empty-and-unforced clause
    /// of `skip_step_on_cl_v` the infusion history's `NaN` rows at `t = 0.5`. The propagation
    /// step's emptying is not observable here (constant parameters), so the time-varying test
    /// below pins it.
    #[test]
    fn the_walk_and_superposition_agree_on_a_degenerate_clearance_or_volume() {
        let histories: [(&str, Vec<DoseEvent>, Vec<f64>); 3] = [
            (
                "one dose",
                vec![DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0)],
                vec![0.0, 1.0, 10.0],
            ),
            (
                "two doses",
                vec![
                    DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0),
                    DoseEvent::new(12.0, 500.0, 1, 0.0, false, 0.0),
                ],
                vec![0.0, 1.0, 10.0, 12.0, 13.0, 24.0],
            ),
            (
                // Zero-order infusions (5 h): two observations before the first one (no
                // dose to sum: 0 even under a `NaN`; the second makes the walk step its
                // empty state through the `NaN` parameters), one on an infusion's start (an
                // arrived dose with nothing yet in the state), mid-window ones, and a
                // second infusion landing on residual drug. Into central:
                // compartment 1 here, remapped to 2 on the oral models below, where a
                // compartment-1 infusion would feed the walk's depot but superposition's
                // central (it routes every infusion to central).
                "two infusions",
                vec![
                    DoseEvent::new(1.0, 500.0, 1, 100.0, false, 0.0),
                    DoseEvent::new(13.0, 500.0, 1, 100.0, false, 0.0),
                ],
                vec![0.0, 0.5, 1.0, 3.0, 11.0, 13.0, 15.0, 25.0],
            ),
        ];
        let cases: [(&str, usize, f64); 10] = [
            ("control", crate::types::PK_IDX_CL, 5.0),
            ("CL=0", crate::types::PK_IDX_CL, 0.0),
            ("CL=-1", crate::types::PK_IDX_CL, -1.0),
            ("CL=+inf", crate::types::PK_IDX_CL, f64::INFINITY),
            ("CL=NaN", crate::types::PK_IDX_CL, f64::NAN),
            ("V=0", crate::types::PK_IDX_V, 0.0),
            ("V=-80", crate::types::PK_IDX_V, -80.0),
            ("V=+inf", crate::types::PK_IDX_V, f64::INFINITY),
            ("V=1e300", crate::types::PK_IDX_V, 1e300),
            ("V=NaN", crate::types::PK_IDX_V, f64::NAN),
        ];
        for (history, doses, obs_times) in &histories {
            for model in [
                PkModel::OneCptIv,
                PkModel::OneCptOral,
                PkModel::TwoCptIv,
                PkModel::TwoCptOral,
                PkModel::ThreeCptIv,
                PkModel::ThreeCptOral,
            ] {
                let oral = matches!(
                    model,
                    PkModel::OneCptOral | PkModel::TwoCptOral | PkModel::ThreeCptOral
                );
                let doses: Vec<DoseEvent> = doses
                    .iter()
                    .map(|d| {
                        let cmt = if oral && d.rate > 0.0 { 2 } else { 1 };
                        DoseEvent::new(d.time, d.amt, cmt, d.rate, d.ss, d.ii)
                    })
                    .collect();
                let subj = make_subject(doses, obs_times.clone());
                for (label, idx, val) in cases {
                    let mut pk = pk_two(5.0, 80.0, 3.0, 40.0);
                    pk.values[crate::types::PK_IDX_KA] = 1.2;
                    pk.values[crate::types::PK_IDX_Q3] = 2.0;
                    pk.values[crate::types::PK_IDX_V3] = 60.0;
                    pk.values[idx] = val;
                    let walk = event_driven_predictions(
                        model,
                        &DoseAttrMap::default(),
                        &subj,
                        &vec![pk; subj.doses.len()],
                        &vec![pk; obs_times.len()],
                        &[],
                    );
                    let sup: Vec<f64> = obs_times
                        .iter()
                        .map(|&t| {
                            crate::pk::predict_concentration(
                                model,
                                &DoseAttrMap::default(),
                                &subj.doses,
                                t,
                                &pk,
                            )
                        })
                        .collect();
                    for (j, (&w, &c)) in walk.iter().zip(&sup).enumerate() {
                        let t = obs_times[j];
                        let where_ = format!("{history} {model:?} {label} t={t}");
                        if w.is_nan() || c.is_nan() {
                            assert!(
                                w.is_nan() && c.is_nan(),
                                "{where_}: walk {w} vs superposition {c}"
                            );
                            continue;
                        }
                        // Absolute floor 1e-12: superposition's oral closed form reads
                        // 8.9e-16 at the arrival where the walk's depot-only state reads
                        // exactly 0, and at `V = 1e300` (finite and positive, so neither
                        // engine guards it) superposition serves ~5e-298 where the 2-cpt
                        // eigenmode solve drops its `k12 = 3e-300` to 0. Both are numerical
                        // zeros, twelve decades below the 6.25 the old walk served.
                        let tol = 1e-12 * w.abs().max(c.abs()) + 1e-12;
                        assert!((w - c).abs() <= tol, "{where_}: walk {w} vs superposition {c}");
                    }
                    // The fixture must be live where it claims to be: the control serves
                    // drug after the first dose, or "both 0" would pass vacuously.
                    if label == "control" {
                        assert!(
                            sup.iter().any(|&c| c > 0.1) && walk.iter().any(|&w| w > 0.1),
                            "{history} {model:?}: control is inert ({walk:?})"
                        );
                    }
                }
            }
        }
    }

    /// #2104, the time-varying half: a `CL ≤ 0` on one record empties the system over the
    /// interval it governs, and a later dose under valid parameters is served as though it were
    /// the first. Superposition cannot express this, so the reference is superposition of the
    /// *later dose alone* (the walk used to carry the first dose through the bad interval, so
    /// post-second-dose rows read high). The rows after the bad record carry a valid `CL`, so
    /// only the propagation step's emptying can supply the 0. Each model runs on the production
    /// walk and the generic walk at `T = f64` (different code: the memoised arms of
    /// `propagate_with_bounds` vs the inline `propagate_*_g` wrappers).
    ///
    /// Mutations (run): restoring the bare skip in `propagate_one_cpt_g` kills the 1-cpt IV rows
    /// on both walks; dropping the gate in one `propagate_with_bounds` 2-/3-cpt arm kills that
    /// model's production rows; in one inline `propagate_*_g` wrapper, its generic-walk rows.
    #[test]
    fn a_degenerate_clearance_on_one_record_empties_the_system_until_the_next_dose() {
        use crate::sens::propagate::{event_driven_sens_g, PkDual};
        let doses = vec![
            DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 500.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![2.0, 4.0, 8.0, 14.0, 20.0];
        let subj = make_subject(doses.clone(), obs_times.clone());
        let mut good = pk_two(5.0, 80.0, 3.0, 40.0);
        good.values[crate::types::PK_IDX_KA] = 1.2;
        good.values[crate::types::PK_IDX_Q3] = 2.0;
        good.values[crate::types::PK_IDX_V3] = 60.0;
        good.values[crate::types::PK_IDX_F] = 1.0;
        let dual = |p: &PkParams| PkDual {
            cl: p.cl(),
            v: p.v(),
            q: p.q(),
            v2: p.v2(),
            ka: p.ka(),
            q3: p.q3(),
            v3: p.v3(),
            f: p.f_bio(),
        };
        for model in [
            PkModel::OneCptIv,
            PkModel::OneCptOral,
            PkModel::TwoCptIv,
            PkModel::TwoCptOral,
            PkModel::ThreeCptIv,
            PkModel::ThreeCptOral,
        ] {
            for bad_cl in [0.0, -1.0, f64::INFINITY] {
                let mut bad = good;
                bad.values[crate::types::PK_IDX_CL] = bad_cl;
                // Record TIME 4 carries the degenerate CL; it governs the interval (2, 4].
                let pk_obs: Vec<PkParams> =
                    (0..obs_times.len()).map(|j| if j == 1 { bad } else { good }).collect();
                let production = event_driven_predictions(
                    model,
                    &DoseAttrMap::default(),
                    &subj,
                    &[good, good],
                    &pk_obs,
                    &[],
                );
                let schedule = EventSchedule::for_subject(&subj, model, &subj.doses, &[0.0, 0.0]);
                let pk_obs_g: Vec<PkDual<f64>> = pk_obs.iter().map(dual).collect();
                let generic = event_driven_sens_g::<f64>(
                    model,
                    &subj,
                    &schedule,
                    &[dual(&good), dual(&good)],
                    &pk_obs_g,
                    &[],
                );
                for (walk_name, walk) in [("production", &production), ("generic", &generic)] {
                    let at = format!("{model:?} {walk_name} CL={bad_cl}");
                    assert!(walk[0] > 0.1, "{at}: before the bad record drug is served");
                    assert_eq!(walk[1], 0.0, "{at}: the bad record reads 0");
                    assert_eq!(walk[2], 0.0, "{at}: the system stays empty after it");
                    for j in [3, 4] {
                        let want = crate::pk::predict_concentration(
                            model,
                            &DoseAttrMap::default(),
                            &doses[1..],
                            obs_times[j],
                            &good,
                        );
                        assert!(
                            (walk[j] - want).abs() <= 1e-10 * want.abs(),
                            "{at} t={}: walk {} vs the second dose alone {want}",
                            obs_times[j],
                            walk[j]
                        );
                    }
                }
            }
        }
    }

    /// #2039: a subject whose `CL` or `V` is `NaN` from one record on (a covariate that
    /// varies within the subject and is unusable on that record) is served `NaN` there
    /// and after, and its finite value before. The walk used to serve 0 from that record
    /// on, so the subject scored against a confident zero with a finite objective.
    /// Both central slots are covered: slot 0 on an IV model, slot 1 on an oral one.
    ///
    /// Mutations (run): restore `conc.max(0.0)` as the floor in
    /// `observe_central_g` → every row dies (0 served); restore this walk's own inline
    /// `if v > 0.0 { .. } else { 0.0 }` readout → every row dies.
    #[test]
    fn a_nan_clearance_or_volume_from_one_record_on_is_served_as_nan_not_zero() {
        let doses = vec![
            DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 500.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![1.0, 2.0, 4.0, 8.0, 13.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        let bad_from = 2; // TIME 4
        for model in [PkModel::OneCptIv, PkModel::OneCptOral, PkModel::TwoCptIv] {
            for (label, idx) in [("CL", crate::types::PK_IDX_CL), ("V", crate::types::PK_IDX_V)] {
                let mut good = pk_two(5.0, 80.0, 3.0, 40.0);
                good.values[crate::types::PK_IDX_KA] = 1.2;
                let mut bad = good;
                bad.values[idx] = f64::NAN;
                let pk_dose = vec![good; subj.doses.len()];
                let pk_obs: Vec<PkParams> =
                    (0..obs_times.len()).map(|j| if j < bad_from { good } else { bad }).collect();
                let preds = event_driven_predictions(
                    model,
                    &DoseAttrMap::default(),
                    &subj,
                    &pk_dose,
                    &pk_obs,
                    &[],
                );
                for (j, p) in preds.iter().enumerate() {
                    if j < bad_from {
                        assert!(
                            p.is_finite() && *p > 0.0,
                            "{model:?} {label}: record {j} precedes the NaN and must be \
                             finite: {preds:?}"
                        );
                    } else {
                        assert!(
                            p.is_nan(),
                            "{model:?} {label} = NaN from record {bad_from} on: record {j} \
                             must be served NaN, not {p}: {preds:?}"
                        );
                    }
                }
            }
        }
    }

    /// #2039: with the parameter `NaN` on every record, the walk and the superposition
    /// closed form give the same `NaN` (the superposition one since #1399), so whether a
    /// subject's unusable covariate is reported no longer depends on whether that
    /// covariate happens to vary over time. No observation sits on a dose time: there no
    /// time has elapsed, the walk reads the dose itself, and a `NaN` `CL` has not yet
    /// acted on it.
    ///
    /// Mutation (run): restore `conc.max(0.0)` → the walk serves 0, superposition `NaN`.
    #[test]
    fn event_driven_and_superposition_agree_on_a_constant_nan_parameter() {
        let doses = vec![
            DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 500.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![1.0, 4.0, 13.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        for model in [PkModel::OneCptIv, PkModel::OneCptOral, PkModel::TwoCptIv] {
            for (label, idx) in [("CL", crate::types::PK_IDX_CL), ("V", crate::types::PK_IDX_V)] {
                let mut pk = pk_two(5.0, 80.0, 3.0, 40.0);
                pk.values[crate::types::PK_IDX_KA] = 1.2;
                pk.values[idx] = f64::NAN;
                let walk = event_driven_predictions(
                    model,
                    &DoseAttrMap::default(),
                    &subj,
                    &vec![pk; subj.doses.len()],
                    &vec![pk; obs_times.len()],
                    &[],
                );
                let superposition: Vec<f64> = obs_times
                    .iter()
                    .map(|&t| {
                        crate::pk::predict_concentration(
                            model,
                            &DoseAttrMap::default(),
                            &subj.doses,
                            t,
                            &pk,
                        )
                    })
                    .collect();
                assert!(
                    superposition.iter().all(|p| p.is_nan()),
                    "{model:?} {label}: premise — superposition serves NaN: {superposition:?}"
                );
                assert!(
                    walk.iter().all(|p| p.is_nan()),
                    "{model:?} {label}: the walk must serve the NaN superposition does, \
                     not {walk:?}"
                );
            }
        }
    }

    #[test]
    fn one_cpt_oral_matches_superposition_single_dose() {
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
        let obs_times = vec![0.5, 1.0, 2.0, 5.0, 10.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_one_oral(10.0, 100.0, 1.5);
        let pk_dose = vec![pk; 1];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::OneCptOral,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (i, (a, e)) in preds.iter().zip(expected.iter()).enumerate() {
            assert_relative_eq!(*a, *e, epsilon = 1e-10, max_relative = 1e-10);
            assert!(*a >= 0.0, "obs {} should be non-negative, got {}", i, a);
        }
    }

    #[test]
    fn one_cpt_oral_matches_superposition_multi_dose() {
        let doses = vec![
            DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0),
            DoseEvent::new(8.0, 500.0, 1, 0.0, false, 0.0),
            DoseEvent::new(16.0, 500.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![0.5, 4.0, 8.5, 12.0, 18.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_one_oral(5.0, 80.0, 1.2);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::OneCptOral,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (a, e) in preds.iter().zip(expected.iter()) {
            assert_relative_eq!(*a, *e, epsilon = 1e-9, max_relative = 1e-9);
        }
    }

    #[test]
    fn two_cpt_oral_matches_superposition_single_dose() {
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
        let obs_times = vec![0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_two_oral(5.0, 30.0, 2.0, 50.0, 1.5);
        let pk_dose = vec![pk; 1];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::TwoCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::TwoCptOral,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (i, (a, e)) in preds.iter().zip(expected.iter()).enumerate() {
            assert_relative_eq!(*a, *e, epsilon = 1e-9, max_relative = 1e-8);
            assert!(*a >= 0.0, "obs {} should be non-negative, got {}", i, a);
        }
    }

    #[test]
    fn event_driven_applies_f_bio_to_bolus_dose() {
        // Regression for the SCEN3 F-bioavailability bug: the event-driven
        // path was adding `dose.amt` to the depot without multiplying by F,
        // while the analytical superposition path multiplies F into the
        // amplitude (`d = f_bio * amt * ka / v1`). Models that compute F
        // as a function of dose (`F = (DOSE/100)^γ`) silently lost the F
        // factor whenever the subject had any time-varying covariate (which
        // includes "fake" TV columns like DAY/STIME), so high-dose subjects
        // came out F× too small. Verify event-driven and analytical agree
        // bit-for-bit when F ≠ 1.
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
        let obs_times = vec![0.5, 1.0, 2.0, 4.0, 8.0];
        let subj = make_subject(doses, obs_times.clone());

        let mut pk = pk_two_oral(5.0, 30.0, 2.0, 50.0, 1.5);
        pk.values[crate::types::PK_IDX_F] = 2.5; // non-trivial bioavailability

        let pk_dose = vec![pk; 1];
        let pk_obs = vec![pk; obs_times.len()];
        let preds = event_driven_predictions(
            PkModel::TwoCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::TwoCptOral,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (i, (a, e)) in preds.iter().zip(expected.iter()).enumerate() {
            assert_relative_eq!(*a, *e, epsilon = 1e-9, max_relative = 1e-8);
            assert!(*a > 0.0, "obs {} should be positive, got {}", i, a);
        }

        // Cross-check: predictions must scale linearly with F.
        let mut pk_unit = pk;
        pk_unit.values[crate::types::PK_IDX_F] = 1.0;
        let pk_dose_unit = vec![pk_unit; 1];
        let pk_obs_unit = vec![pk_unit; obs_times.len()];
        let preds_unit = event_driven_predictions(
            PkModel::TwoCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose_unit,
            &pk_obs_unit,
            &[],
        );
        for (a_f, a_1) in preds.iter().zip(preds_unit.iter()) {
            assert_relative_eq!(*a_f, 2.5 * *a_1, epsilon = 1e-9, max_relative = 1e-9);
        }
    }

    #[test]
    fn event_driven_applies_f_bio_to_infusion() {
        // Companion to the bolus test above. A rate-defined infusion under `F`
        // holds the rate and scales the duration (#419), so a dur->0 infusion
        // still limits to a bolus of amount F·AMT. Two invariants:
        //   1. At F=1 the event-driven prediction matches the analytical
        //      superposition reference (regression for the infusion path).
        //   2. F=0.4 reshapes the infusion to F·AMT delivered at the same rate -
        //      i.e. the (F=0.4, AMT) curve equals the (F=1, F·AMT) curve, not a
        //      uniform 0.4x scaling of the F=1 curve.
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 500.0, false, 0.0)];
        let obs_times = vec![0.5, 1.0, 2.0, 4.0, 8.0];
        let subj = make_subject(doses, obs_times.clone());

        let mut pk = pk_one(10.0, 100.0);
        pk.values[crate::types::PK_IDX_F] = 1.0;
        let pk_dose_unit = vec![pk; 1];
        let pk_obs_unit = vec![pk; obs_times.len()];
        let preds_unit = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose_unit,
            &pk_obs_unit,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::OneCptIv,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (i, (a, e)) in preds_unit.iter().zip(expected.iter()).enumerate() {
            assert_relative_eq!(*a, *e, epsilon = 1e-9, max_relative = 1e-8);
            assert!(*a > 0.0, "obs {} should be positive, got {}", i, a);
        }

        let mut pk_f = pk;
        pk_f.values[crate::types::PK_IDX_F] = 0.4;
        let pk_dose_f = vec![pk_f; 1];
        let pk_obs_f = vec![pk_f; obs_times.len()];
        let preds_f = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose_f,
            &pk_obs_f,
            &[],
        );
        // (2) F=0.4 holds the rate (500) and scales the duration, so it equals a
        // full-F infusion of F·AMT = 400 at the same rate (#419) - not 0.4x.
        let subj_scaled =
            make_subject(vec![DoseEvent::new(0.0, 400.0, 1, 500.0, false, 0.0)], obs_times.clone());
        let preds_scaled = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj_scaled,
            &pk_dose_unit,
            &pk_obs_unit,
            &[],
        );
        for (a_f, a_s) in preds_f.iter().zip(preds_scaled.iter()) {
            assert_relative_eq!(*a_f, *a_s, epsilon = 1e-9, max_relative = 1e-9);
        }
        // And it must NOT be the old uniform 0.4x scaling.
        assert!(
            preds_f
                .iter()
                .zip(preds_unit.iter())
                .any(|(a_f, a_1)| (*a_f - 0.4 * *a_1).abs() > 1e-6),
            "rate-defined infusion under F must reshape, not scale"
        );
    }

    #[test]
    fn two_cpt_oral_matches_superposition_multi_dose() {
        let doses = vec![
            DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 500.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![0.5, 4.0, 12.5, 16.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_two_oral(5.0, 30.0, 2.0, 50.0, 1.2);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::TwoCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::TwoCptOral,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (a, e) in preds.iter().zip(expected.iter()) {
            assert_relative_eq!(*a, *e, epsilon = 1e-8, max_relative = 1e-8);
        }
    }

    #[test]
    fn event_driven_applies_oral_infusion_into_central() {
        // Regression: the event-driven path once DROPPED infusion input on oral models
        // (`propagate_*_oral` ignored the central input rate), so an infusion into central (cmt 2,
        // depot bypass) returned ~0 (TV-covariate, reset and IOV subjects). Three checks:
        //   1. At F=1, event-driven == the superposition reference (`predict_concentration` models
        //      an oral infusion as a depot-bypassing IV-into-central infusion, the NONMEM result).
        //   2. Predictions scale linearly with F (F=0.4 gives 0.4×): F is applied to the rate.
        //   3. At F≠1 (#327/#349 apply F on the superposition path too), event-driven ==
        //      superposition, guarding against either path silently dropping F (#351).
        let obs_times = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
        // rate=25 → 4 h infusion into central (cmt 2) on an oral model.
        let dose = DoseEvent::new(0.0, 100.0, 2, 25.0, false, 0.0);
        let subj = make_subject(vec![dose], obs_times.clone());

        let cases: Vec<(&str, PkModel, PkParams)> = vec![
            ("1cpt-oral", PkModel::OneCptOral, pk_one_oral(5.0, 50.0, 1.2)),
            ("2cpt-oral", PkModel::TwoCptOral, pk_two_oral(5.0, 40.0, 3.0, 60.0, 1.2)),
            (
                "3cpt-oral",
                PkModel::ThreeCptOral,
                pk_three_oral(5.0, 40.0, 3.0, 60.0, 1.0, 120.0, 1.2),
            ),
        ];

        for (label, model, base) in cases {
            // (1) F=1: event-driven matches the superposition reference.
            let mut pk1 = base;
            pk1.values[crate::types::PK_IDX_F] = 1.0;
            let ed = event_driven_predictions(
                model,
                &DoseAttrMap::default(),
                &subj,
                &vec![pk1; 1],
                &vec![pk1; obs_times.len()],
                &[],
            );
            let sup: Vec<f64> = obs_times
                .iter()
                .map(|&t| {
                    crate::pk::predict_concentration(
                        model,
                        &DoseAttrMap::default(),
                        &subj.doses,
                        t,
                        &pk1,
                    )
                })
                .collect();
            for (j, (&e, &s)) in ed.iter().zip(sup.iter()).enumerate() {
                assert!(
                    e > 0.0,
                    "{label}: event-driven oral infusion should be >0 at obs {j} \
                     (was dropped before the fix)"
                );
                assert_relative_eq!(e, s, epsilon = 1e-9, max_relative = 1e-7);
            }

            // (2) F=0.4 reshapes the rate-defined infusion (#419): it holds the
            // rate and scales the duration, so the (F=0.4, AMT=100) curve equals
            // the (F=1, AMT=40) curve at the same rate - not 0.4x the F=1 curve.
            let mut pkf = base;
            pkf.values[crate::types::PK_IDX_F] = 0.4;
            let ed_f = event_driven_predictions(
                model,
                &DoseAttrMap::default(),
                &subj,
                &vec![pkf; 1],
                &vec![pkf; obs_times.len()],
                &[],
            );
            let subj_scaled = make_subject(
                vec![DoseEvent::new(0.0, 40.0, 2, 25.0, false, 0.0)],
                obs_times.clone(),
            );
            let ed_scaled = event_driven_predictions(
                model,
                &DoseAttrMap::default(),
                &subj_scaled,
                &vec![pk1; 1],
                &vec![pk1; obs_times.len()],
                &[],
            );
            for (a_f, a_s) in ed_f.iter().zip(ed_scaled.iter()) {
                assert_relative_eq!(*a_f, *a_s, max_relative = 1e-9);
            }

            // (3) Cross-path agreement at F≠1: the superposition reference must
            // match the event-driven path at F=0.4, not only F=1. This fails iff
            // one path applies F to the infusion rate and the other does not.
            let sup_f: Vec<f64> = obs_times
                .iter()
                .map(|&t| {
                    crate::pk::predict_concentration(
                        model,
                        &DoseAttrMap::default(),
                        &subj.doses,
                        t,
                        &pkf,
                    )
                })
                .collect();
            for (a_f, s_f) in ed_f.iter().zip(sup_f.iter()) {
                assert_relative_eq!(*a_f, *s_f, epsilon = 1e-9, max_relative = 1e-7);
            }
        }
    }

    #[test]
    fn event_driven_applies_oral_ss_infusion_into_central() {
        // Steady-state companion to the test above. An SS (ss=1, II=24 h)
        // infusion into an oral model's central compartment must equilibrate
        // correctly — it shares `propagate_*_oral`, which previously dropped the
        // input — not return ~0. Since #908 the walk solves the periodic steady
        // state exactly rather than truncating a 50-cycle train, so the cross-path
        // agreement is at f64 precision; this tolerance was `2e-3` when the walk's
        // finite cycle count was the limiting error.
        let obs_times = vec![0.5, 1.0, 2.0, 4.0, 8.0];
        // SS infusion into central (cmt 2); dur = amt/rate = 4 h < II.
        let dose = DoseEvent::new(0.0, 100.0, 2, 25.0, true, 24.0);
        let subj = make_subject(vec![dose], obs_times.clone());

        let cases: Vec<(&str, PkModel, PkParams)> = vec![
            ("1cpt-oral SS", PkModel::OneCptOral, pk_one_oral(5.0, 50.0, 1.2)),
            ("2cpt-oral SS", PkModel::TwoCptOral, pk_two_oral(5.0, 40.0, 3.0, 60.0, 1.2)),
            (
                "3cpt-oral SS",
                PkModel::ThreeCptOral,
                pk_three_oral(5.0, 40.0, 3.0, 60.0, 1.0, 120.0, 1.2),
            ),
        ];

        for (label, model, base) in cases {
            let mut pk1 = base;
            pk1.values[crate::types::PK_IDX_F] = 1.0;
            let ed = event_driven_predictions(
                model,
                &DoseAttrMap::default(),
                &subj,
                &vec![pk1; 1],
                &vec![pk1; obs_times.len()],
                &[],
            );
            let sup: Vec<f64> = obs_times
                .iter()
                .map(|&t| {
                    crate::pk::predict_concentration(
                        model,
                        &DoseAttrMap::default(),
                        &subj.doses,
                        t,
                        &pk1,
                    )
                })
                .collect();
            for (j, (&e, &s)) in ed.iter().zip(sup.iter()).enumerate() {
                assert!(
                    e > 0.0,
                    "{label}: SS oral infusion should be >0 at obs {j} (was dropped before the fix)"
                );
                assert_relative_eq!(e, s, epsilon = 1e-12, max_relative = 1e-12);
            }

            // F=0.4 reshapes the SS rate-defined infusion (#419): it holds the
            // rate and scales the duration, so the (F=0.4, AMT=100) SS curve
            // equals the (F=1, AMT=40) SS curve at the same rate - not 0.4x.
            let mut pkf = base;
            pkf.values[crate::types::PK_IDX_F] = 0.4;
            let ed_f = event_driven_predictions(
                model,
                &DoseAttrMap::default(),
                &subj,
                &vec![pkf; 1],
                &vec![pkf; obs_times.len()],
                &[],
            );
            let subj_scaled = make_subject(
                vec![DoseEvent::new(0.0, 40.0, 2, 25.0, true, 24.0)],
                obs_times.clone(),
            );
            let ed_scaled = event_driven_predictions(
                model,
                &DoseAttrMap::default(),
                &subj_scaled,
                &vec![pk1; 1],
                &vec![pk1; obs_times.len()],
                &[],
            );
            for (a_f, a_s) in ed_f.iter().zip(ed_scaled.iter()) {
                assert_relative_eq!(*a_f, *a_s, max_relative = 1e-9);
            }

            // Cross-path agreement at F≠1 (same f64-precision tolerance as F=1):
            // the SS equilibration path also applies F to the infusion rate, so
            // event-driven == superposition at F=0.4, guarding the SS path
            // against silently dropping F.
            let sup_f: Vec<f64> = obs_times
                .iter()
                .map(|&t| {
                    crate::pk::predict_concentration(
                        model,
                        &DoseAttrMap::default(),
                        &subj.doses,
                        t,
                        &pkf,
                    )
                })
                .collect();
            for (a_f, s_f) in ed_f.iter().zip(sup_f.iter()) {
                assert_relative_eq!(*a_f, *s_f, epsilon = 1e-12, max_relative = 1e-12);
            }
        }
    }

    #[test]
    fn event_driven_oral_multi_dose_infusion_matches_superposition() {
        // Review gap: only a single oral central infusion was covered. Two
        // sequential infusions into an oral model's central compartment (cmt 2,
        // depot bypass) must accumulate across intervals on the event-driven
        // path exactly as the superposition reference does — exercising state
        // carried forward between doses (and an infusion still ongoing at an
        // observation), not just a single isolated forced response.
        let doses = vec![
            DoseEvent::new(0.0, 100.0, 2, 25.0, false, 0.0),
            DoseEvent::new(12.0, 100.0, 2, 25.0, false, 0.0),
        ];
        // 12.5 and 14.0 fall inside the second (t=12..16) infusion.
        let obs_times = vec![0.5, 2.0, 4.0, 8.0, 12.5, 14.0, 16.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());

        let cases: Vec<(&str, PkModel, PkParams)> = vec![
            ("1cpt-oral", PkModel::OneCptOral, pk_one_oral(5.0, 50.0, 1.2)),
            ("2cpt-oral", PkModel::TwoCptOral, pk_two_oral(5.0, 40.0, 3.0, 60.0, 1.2)),
            (
                "3cpt-oral",
                PkModel::ThreeCptOral,
                pk_three_oral(5.0, 40.0, 3.0, 60.0, 1.0, 120.0, 1.2),
            ),
        ];

        for (label, model, pk) in cases {
            let pk_dose = vec![pk; subj.doses.len()];
            let pk_obs = vec![pk; obs_times.len()];
            let preds = event_driven_predictions(
                model,
                &DoseAttrMap::default(),
                &subj,
                &pk_dose,
                &pk_obs,
                &[],
            );
            let expected: Vec<f64> = obs_times
                .iter()
                .map(|&t| {
                    crate::pk::predict_concentration(
                        model,
                        &DoseAttrMap::default(),
                        &subj.doses,
                        t,
                        &pk,
                    )
                })
                .collect();
            for (j, (a, e)) in preds.iter().zip(expected.iter()).enumerate() {
                assert!(*a > 0.0, "{label}: obs {j} should be >0 (infusion accumulation)");
                assert_relative_eq!(*a, *e, epsilon = 1e-8, max_relative = 1e-7);
            }
        }
    }

    #[test]
    fn three_cpt_iv_bolus_matches_superposition() {
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 1000.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![0.5, 1.0, 4.0, 12.5, 18.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_three(5.0, 20.0, 2.0, 30.0, 0.5, 100.0);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::ThreeCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::ThreeCptIv,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (i, (a, e)) in preds.iter().zip(expected.iter()).enumerate() {
            assert_relative_eq!(*a, *e, epsilon = 1e-9, max_relative = 1e-8);
            assert!(*a > 0.0, "obs {} should be positive, got {}", i, a);
        }
    }

    #[test]
    fn three_cpt_infusion_matches_superposition() {
        // 1000 mg over 2h infusion into central, multi-dose.
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 500.0, false, 0.0),
            DoseEvent::new(12.0, 1000.0, 1, 500.0, false, 0.0),
        ];
        let obs_times = vec![0.5, 1.0, 2.0, 4.0, 12.5, 14.0, 18.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_three(5.0, 20.0, 2.0, 30.0, 0.5, 100.0);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::ThreeCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::ThreeCptIv,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (i, (a, e)) in preds.iter().zip(expected.iter()).enumerate() {
            assert_relative_eq!(*a, *e, epsilon = 1e-7, max_relative = 1e-7);
            assert!(*a > 0.0, "obs {} should be positive, got {}", i, a);
        }
    }

    #[test]
    fn three_cpt_peripheral_infusion_propagates_correctly() {
        // 3-cpt IV with infusion into periph1 (cmt=2) over a 2h window.
        // The dispatcher must accept cmt=2 (instead of panicking), and
        // the propagator must produce finite, non-negative central
        // concentrations as drug transfers periph1 → central.
        let doses = vec![DoseEvent::new(0.0, 1000.0, 2, 500.0, false, 0.0)];
        let obs_times = vec![0.5, 2.0, 4.0, 8.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_three(5.0, 20.0, 2.0, 30.0, 0.5, 100.0);
        let pk_dose = vec![pk; 1];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::ThreeCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );

        for (i, &p) in preds.iter().enumerate() {
            assert!(p.is_finite(), "obs {} should be finite, got {}", i, p);
            assert!(
                p > 0.0,
                "obs {} (t={}): expected positive central, got {}",
                i,
                obs_times[i],
                p
            );
        }
    }

    #[test]
    fn three_cpt_periph2_infusion_dispatches_without_panic() {
        // cmt=3 (periph2) infusion path. Just confirm the dispatcher
        // accepts it and produces finite output — exact dynamics depend
        // on the slow-periph2 transfer rates which are model-specific.
        let doses = vec![DoseEvent::new(0.0, 100.0, 3, 50.0, false, 0.0)];
        let obs_times = vec![1.0, 4.0, 12.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_three(5.0, 20.0, 2.0, 30.0, 0.5, 100.0);
        let pk_dose = vec![pk; 1];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::ThreeCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        for &p in &preds {
            assert!(p.is_finite() && p >= 0.0, "got {}", p);
        }
    }

    #[test]
    fn three_cpt_oral_matches_superposition() {
        let doses = vec![
            DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 500.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![0.5, 1.0, 2.0, 4.0, 12.5, 14.0, 24.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk = pk_three_oral(5.0, 20.0, 2.0, 30.0, 0.5, 100.0, 1.2);
        let pk_dose = vec![pk; subj.doses.len()];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::ThreeCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let expected: Vec<f64> = obs_times
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(
                    PkModel::ThreeCptOral,
                    &DoseAttrMap::default(),
                    &subj.doses,
                    t,
                    &pk,
                )
            })
            .collect();
        for (i, (a, e)) in preds.iter().zip(expected.iter()).enumerate() {
            assert_relative_eq!(*a, *e, epsilon = 1e-8, max_relative = 1e-7);
            assert!(*a >= 0.0, "obs {} should be non-negative, got {}", i, a);
        }
    }

    // ── TV cov on oral: pk changes between doses changes elimination ─────

    #[test]
    fn one_cpt_evid2_mid_interval_switches_decay_rate() {
        // Single dose at t=0 (CL_low), pk-only (EVID=2) at t=5 with CL_high,
        // single obs at t=10 (CL_high).
        //
        // End-of-interval (NONMEM) propagation:
        //   [0, 5]:  uses pk at EVID=2 = pk_high → ke = 0.10
        //   [5, 10]: uses pk at obs    = pk_high → ke = 0.10
        // The EVID=2 record's PK params govern the interval LEADING UP to it
        // (NONMEM "$PK runs at every record then ADVAN propagates to it"
        // semantic). Both intervals end up using pk_high here, so the
        // dose's pk_low is effectively unused for propagation.
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
        let obs_times = vec![10.0];
        let mut subj = make_subject(doses, obs_times);
        subj.pk_only_times = vec![5.0];

        let pk_low = pk_one(5.0, 100.0); // ke = 0.05
        let pk_high = pk_one(10.0, 100.0); // ke = 0.10
        let pk_dose = vec![pk_low];
        let pk_obs = vec![pk_high];
        let pk_only = vec![pk_high];

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &pk_only,
        );

        //   A(5⁻) = 1000 * exp(-0.10*5) = 606.53   (uses pk_high — end-of-interval)
        //   A(10) = A(5⁻) * exp(-0.10*5) = 367.88
        //   C(10) = 3.6788
        let a_at_5 = 1000.0 * (-0.10f64 * 5.0).exp();
        let a_at_10 = a_at_5 * (-0.10f64 * 5.0).exp();
        let c10_expected = a_at_10 / 100.0;
        assert_relative_eq!(preds[0], c10_expected, epsilon = 1e-12);

        // Sanity: without any pk-update event the decay would be
        // 1000 * exp(-0.05*10) / 100 = 6.065 — much higher than our 3.68.
        let no_evid2 = 1000.0 * (-0.05f64 * 10.0).exp() / 100.0;
        assert!(
            preds[0] < no_evid2,
            "EVID=2 high-CL update should decay faster than baseline pk_low: \
             with={}, without={}",
            preds[0],
            no_evid2
        );
    }

    #[test]
    fn one_cpt_oral_tv_cl_between_doses_changes_decay() {
        // Two oral doses; CL doubles between dose 1 and dose 2, so the
        // central-compartment decay rate doubles for the second interval.
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 1000.0, 1, 0.0, false, 0.0),
        ];
        let obs_times = vec![6.0, 18.0];
        let subj = make_subject(doses, obs_times.clone());
        let pk_low = pk_one_oral(5.0, 100.0, 2.0); // ke=0.05
        let pk_high = pk_one_oral(10.0, 100.0, 2.0); // ke=0.10
        let pk_dose = vec![pk_low, pk_high];
        let pk_obs = vec![pk_low, pk_high];

        let preds_tv = event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        // Sanity: predictions are positive and finite.
        for &p in &preds_tv {
            assert!(p > 0.0 && p.is_finite(), "got {}", p);
        }
        // Compare with a constant-pk run at pk_high — TV run's decay during
        // the first interval is slower (lower CL) so concentration at obs1
        // (t=6, between doses) should differ.
        let pk_const_high = vec![pk_high; subj.obs_times.len() + subj.doses.len()];
        let preds_const = event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_const_high[..subj.doses.len()],
            &pk_const_high[..subj.obs_times.len()],
            &[],
        );
        // First obs: TV run must give a *higher* concentration than the
        // all-high run because the depot drained more slowly under low CL
        // doesn't matter — what matters is central elimination, which is
        // also slower. So preds_tv[0] > preds_const[0].
        assert!(
            preds_tv[0] > preds_const[0],
            "TV (low CL early) should preserve more drug at t=6 than constant high CL: \
             tv={}, const_high={}",
            preds_tv[0],
            preds_const[0]
        );
    }

    // ── EventSchedule cache ──────────────────────────────────────────────────

    #[test]
    fn event_schedule_orders_events_dose_before_obs_at_same_time() {
        // Same-time tie-break: dose should run before observation so the obs
        // sees post-dose state. EventSchedule.events must reflect that order.
        //
        // Since #1073 each dose contributes two events — the record at `d.time`
        // and the arrival at `d.time + ALAG`, coincident here with no lagtime.
        // The record sorts first so its parameters are in force before the dose
        // lands, and both still precede a co-timed observation.
        let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
        let obs_times = vec![0.0, 1.0]; // first obs at t=0, same as dose
        let subj = make_subject(doses, obs_times);
        let schedule = EventSchedule::for_subject(&subj, PkModel::OneCptIv, &subj.doses, &[]);

        assert_eq!(schedule.events.len(), 4);
        assert!(matches!(schedule.events[0].kind, EventKind::DoseRecord));
        assert_eq!(schedule.events[0].time, 0.0);
        assert!(matches!(schedule.events[1].kind, EventKind::Dose));
        assert_eq!(schedule.events[1].time, 0.0);
        assert!(matches!(schedule.events[2].kind, EventKind::Obs));
        assert_eq!(schedule.events[2].time, 0.0);
        assert!(matches!(schedule.events[3].kind, EventKind::Obs));
        assert_eq!(schedule.events[3].time, 1.0);
    }

    #[test]
    fn event_schedule_bounds_split_intervals_at_infusion_endpoints() {
        // Interval (0, 10) with an infusion that ends at t=2 must be split
        // at t=2 so the rate matrix is constant within each sub-interval.
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 500.0, false, 2.0)];
        let obs_times = vec![10.0];
        let subj = make_subject(doses, obs_times);
        let schedule = EventSchedule::for_subject(&subj, PkModel::OneCptIv, &subj.doses, &[]);

        // Three events since #1073 — the dose record and its arrival, both at
        // t=0 with no lagtime, then the obs at 10 — so two intervals: the
        // zero-length (0, 0] between the pair, and the real (0, 10].
        assert_eq!(schedule.bounds_per_interval.len(), 2);
        let bounds = &schedule.bounds_per_interval[1];
        // Bounds must include the interval endpoints AND the infusion stop.
        // (Infusion start at t=0 is exactly at t_from, so the > t_from + eps
        // guard inside compute_propagation_bounds keeps it out — that's
        // fine because the start point is already implicit at t_from.)
        assert!(bounds.contains(&0.0));
        assert!(bounds.contains(&10.0));
        assert!(
            bounds.iter().any(|&b| (b - 2.0).abs() < 1e-12),
            "expected infusion stop at t=2 in bounds: {:?}",
            bounds
        );
    }

    #[test]
    fn event_driven_with_schedule_matches_no_schedule_path() {
        // Equivalence check: passing a pre-built schedule must produce
        // identical predictions to letting event_driven_predictions
        // build one internally. Run on a multi-dose infusion with TV
        // PK params (per-event clearance differs across the timeline).
        let doses = vec![
            DoseEvent::new(0.0, 1000.0, 1, 500.0, false, 2.0),
            DoseEvent::new(8.0, 1000.0, 1, 500.0, false, 2.0),
        ];
        let obs_times = vec![1.0, 3.0, 8.0, 9.0, 12.0, 24.0];
        let subj = make_subject(doses.clone(), obs_times.clone());

        // TV: clearance grows over time, V is constant.
        let pk_dose = vec![pk_two(5.0, 50.0, 2.0, 100.0); doses.len()];
        let mut pk_obs = Vec::with_capacity(obs_times.len());
        for (i, _) in obs_times.iter().enumerate() {
            pk_obs.push(pk_two(5.0 + 0.1 * i as f64, 50.0, 2.0, 100.0));
        }

        let direct = event_driven_predictions(
            PkModel::TwoCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        let schedule = EventSchedule::for_subject(&subj, PkModel::TwoCptIv, &subj.doses, &[]);
        let with_sched = event_driven_predictions_with_schedule(
            PkModel::TwoCptIv,
            &DoseAttrMap::default(),
            &subj,
            &schedule,
            &pk_dose,
            &pk_obs,
            &[],
        );
        assert_eq!(direct.len(), with_sched.len());
        for (a, b) in direct.iter().zip(with_sched.iter()) {
            assert_relative_eq!(*a, *b, epsilon = 1e-12);
        }
    }

    // --- Steady-state (SS=1) tests for the event-driven path ---
    //
    // Cross-checked against the analytical SS closed forms in
    // `src/pk/one_compartment.rs::*_ss`. The event-driven path is what TV-
    // covariate subjects route through; when the per-event PK params are
    // constant the predictions must equal the no-TV closed-form result.

    #[test]
    fn event_driven_ss_iv_bolus_matches_analytical_ss() {
        use crate::pk::one_cpt_iv_bolus_ss;
        let cl = 5.0;
        let v = 80.0;
        let amt = 1000.0;
        let ii = 12.0;
        let obs_times = vec![1.0, 4.0, 8.0, 11.0, 14.0, 24.0];
        let dose = DoseEvent::new(0.0, amt, 1, 0.0, true, ii);
        let subj = make_subject(vec![dose.clone()], obs_times.clone());
        let pk = pk_one(cl, v);
        let pk_dose = vec![pk; 1];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        for (j, &t) in obs_times.iter().enumerate() {
            let expected = one_cpt_iv_bolus_ss(&dose, t, cl, v);
            assert_relative_eq!(preds[j], expected, epsilon = 1e-12, max_relative = 1e-12);
        }
    }

    #[test]
    fn event_driven_ss_infusion_matches_analytical_ss() {
        use crate::pk::one_cpt_infusion_ss;
        let cl = 5.0;
        let v = 80.0;
        let amt = 1000.0;
        let rate = 250.0; // T_inf = 4 h
        let ii = 24.0;
        let obs_times = vec![1.0, 3.5, 4.0, 8.0, 12.0, 23.0, 48.0];
        let dose = DoseEvent::new(0.0, amt, 1, rate, true, ii);
        let subj = make_subject(vec![dose.clone()], obs_times.clone());
        let pk = pk_one(cl, v);
        let pk_dose = vec![pk; 1];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        for (j, &t) in obs_times.iter().enumerate() {
            let expected = one_cpt_infusion_ss(&dose, t, cl, v);
            assert_relative_eq!(preds[j], expected, epsilon = 1e-12, max_relative = 1e-12);
        }
    }

    #[test]
    fn ss_state_at_phase_event_driven_infusion_matches_analytical() {
        use crate::pk::one_cpt_infusion_ss;
        // Directly exercise the SS-phase reconstruction's infusion branch (the
        // #419 synthetic-dose clone), which the SS+lagtime walk uses to fill
        // pre-arrival samples. For a 1-cpt IV infusion at steady state, the
        // central amount at a given phase divided by V must equal the analytical
        // SS closed form at that phase. Covers both the mid-infusion
        // (phase ≤ t_inf) and post-infusion (phase > t_inf) sub-cases.
        let cl = 5.0;
        let v = 80.0;
        let amt = 1000.0;
        let rate = 250.0; // t_inf = amt/rate = 4 h
        let ii = 24.0;
        let dose = DoseEvent::new(0.0, amt, 1, rate, true, ii);
        let pk = pk_one(cl, v);

        for &phase in &[2.0_f64, 8.0] {
            let st = ss_state_at_phase_event_driven(PkModel::OneCptIv, &pk, &dose, phase);
            let conc = st[0] / v;
            let expected = one_cpt_infusion_ss(&dose, phase, cl, v);
            assert!(conc > 0.0, "central amount must be positive at phase {phase}");
            assert_relative_eq!(conc, expected, epsilon = 1e-12, max_relative = 1e-12);
        }
    }

    #[test]
    fn event_driven_ss_oral_matches_analytical_ss() {
        use crate::pk::one_cpt_oral_ss;
        let cl = 2.0;
        let v = 20.0;
        let ka = 1.5;
        let amt = 100.0;
        let ii = 24.0;
        let obs_times = vec![0.5, 1.0, 4.0, 12.0, 23.0, 48.0];
        // Oral SS: dose into the depot (cmt = 1 for the depot slot).
        let dose = DoseEvent::new(0.0, amt, 1, 0.0, true, ii);
        let subj = make_subject(vec![dose.clone()], obs_times.clone());
        let pk = pk_one_oral(cl, v, ka);
        let pk_dose = vec![pk; 1];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        for (j, &t) in obs_times.iter().enumerate() {
            let expected = one_cpt_oral_ss(&dose, t, cl, v, ka);
            assert_relative_eq!(preds[j], expected, epsilon = 1e-12, max_relative = 1e-12);
        }
    }

    /// **#908 oracle.** The walk's steady-state trough must equal the *exact* periodic steady
    /// state (the dose-superposition SS closed forms) to f64 precision on every walk-supported
    /// model, including slow-disposition cases where the pre-#908 50-cycle pulse train was wrong
    /// by tens of percent. The trough is the pre-pulse state at phase `0⁻ ≡ II`, so
    /// `closed_form(II)` is the reference (isolating the equilibration from the forward walk).
    ///
    /// Regression: restoring the pulse train makes the two `SLOW` one-compartment rows miss by
    /// ~3.0e-1 (a third too low), the slow 2-/3-cpt central rows by ~1.0e-1 / ~8.2e-2, and their
    /// deep peripheral amounts (not seen by concentration assertions) by more than half. The
    /// `cycles == 1` assertion is load-bearing: without it a silent fall back to the pulse train
    /// on a *fast* row would still pass the value check.
    #[test]
    fn ss_equilibration_matches_the_exact_periodic_closed_form() {
        struct Case {
            label: &'static str,
            model: PkModel,
            pk: PkParams,
            dose: DoseEvent,
            /// Closed-form **concentration** at phase `II`, from the superposition path.
            expected_conc: f64,
        }

        let bolus = |ii: f64| DoseEvent::new(0.0, 100.0, 1, 0.0, true, ii);
        let cases = vec![
            {
                let (cl, v, ii) = (5.0, 50.0, 12.0);
                let d = bolus(ii);
                Case {
                    label: "1cpt IV bolus (fast)",
                    model: PkModel::OneCptIv,
                    pk: pk_one(cl, v),
                    expected_conc: crate::pk::one_cpt_iv_bolus_ss(&d, ii, cl, v),
                    dose: d,
                }
            },
            {
                // t½ ≈ 350 h against II = 12: λ_slow·II ≈ 0.024, so the old tail
                // `exp(−50·λ_slow·II)` was ≈ 0.30.
                let (cl, v, ii) = (0.1, 50.0, 12.0);
                let d = bolus(ii);
                Case {
                    label: "1cpt IV bolus (SLOW, cl=0.1)",
                    model: PkModel::OneCptIv,
                    pk: pk_one(cl, v),
                    expected_conc: crate::pk::one_cpt_iv_bolus_ss(&d, ii, cl, v),
                    dose: d,
                }
            },
            {
                let (cl, v, ii) = (5.0, 80.0, 24.0);
                let d = DoseEvent::new(0.0, 1000.0, 1, 250.0, true, ii); // 4 h infusion
                Case {
                    label: "1cpt IV infusion",
                    model: PkModel::OneCptIv,
                    pk: pk_one(cl, v),
                    expected_conc: crate::pk::one_cpt_infusion_ss(&d, ii, cl, v),
                    dose: d,
                }
            },
            {
                let (cl, v, ka, ii) = (2.0, 20.0, 1.5, 24.0);
                let d = bolus(ii);
                Case {
                    label: "1cpt oral (fast)",
                    model: PkModel::OneCptOral,
                    pk: pk_one_oral(cl, v, ka),
                    expected_conc: crate::pk::one_cpt_oral_ss(&d, ii, cl, v, ka),
                    dose: d,
                }
            },
            {
                let (cl, v, ka, ii) = (0.1, 50.0, 1.0, 12.0);
                let d = bolus(ii);
                Case {
                    label: "1cpt oral (SLOW, cl=0.1) — the 3.0e-1 case",
                    model: PkModel::OneCptOral,
                    pk: pk_one_oral(cl, v, ka),
                    expected_conc: crate::pk::one_cpt_oral_ss(&d, ii, cl, v, ka),
                    dose: d,
                }
            },
            {
                let (cl, v, q, v2, ii) = (5.0, 50.0, 0.5, 500.0, 12.0);
                let d = bolus(ii);
                Case {
                    label: "2cpt IV bolus (SLOW deep peripheral, q=0.5 v2=500)",
                    model: PkModel::TwoCptIv,
                    pk: pk_two(cl, v, q, v2),
                    expected_conc: crate::pk::two_cpt_iv_bolus_ss(&d, ii, cl, v, q, v2),
                    dose: d,
                }
            },
            {
                let (cl, v, q, v2, ii) = (5.0, 50.0, 3.0, 80.0, 24.0);
                let d = DoseEvent::new(0.0, 100.0, 1, 20.0, true, ii); // 5 h infusion
                Case {
                    label: "2cpt IV infusion",
                    model: PkModel::TwoCptIv,
                    pk: pk_two(cl, v, q, v2),
                    expected_conc: crate::pk::two_cpt_infusion_ss(&d, ii, cl, v, q, v2),
                    dose: d,
                }
            },
            {
                let (cl, v, q, v2, ka, ii) = (5.0, 50.0, 3.0, 80.0, 1.0, 24.0);
                let d = bolus(ii);
                Case {
                    label: "2cpt oral",
                    model: PkModel::TwoCptOral,
                    pk: pk_two_oral(cl, v, q, v2, ka),
                    expected_conc: crate::pk::two_cpt_oral_ss(&d, ii, cl, v, q, v2, ka),
                    dose: d,
                }
            },
            {
                let (cl, v, q, v2, q3, v3, ii) = (5.0, 50.0, 3.0, 80.0, 0.5, 400.0, 12.0);
                let d = bolus(ii);
                Case {
                    label: "3cpt IV bolus (SLOW third compartment, q3=0.5 v3=400)",
                    model: PkModel::ThreeCptIv,
                    pk: pk_three(cl, v, q, v2, q3, v3),
                    expected_conc: crate::pk::three_cpt_iv_bolus_ss(&d, ii, cl, v, q, v2, q3, v3),
                    dose: d,
                }
            },
            {
                let (cl, v, q, v2, q3, v3, ka, ii) = (3.0, 30.0, 2.0, 40.0, 0.8, 120.0, 1.2, 24.0);
                let d = bolus(ii);
                Case {
                    label: "3cpt oral",
                    model: PkModel::ThreeCptOral,
                    pk: pk_three_oral(cl, v, q, v2, q3, v3, ka),
                    expected_conc: crate::pk::three_cpt_oral_ss(&d, ii, cl, v, q, v2, q3, v3, ka),
                    dose: d,
                }
            },
        ];

        for c in &cases {
            let (_, central) = state_layout(c.model);
            let trough = equilibrate_ss_state_event_driven(c.model, &c.pk, &c.dose);
            assert_eq!(
                crate::dosing::last_ss_equilibration_cycles(),
                1,
                "{}: a linear disposition must equilibrate through the exact (I − M)⁻¹·b \
                 solve, not the pulse-train fallback",
                c.label
            );
            let got = trough[central] / c.pk.v();
            assert!(got > 0.0, "{}: trough concentration must be positive", c.label);
            approx::assert_relative_eq!(got, c.expected_conc, max_relative = 1e-12);
        }
    }

    /// **#908 fallback.** A singular `I − M` — some disposition eigenvalue is zero, so a
    /// compartment never empties — admits no periodic steady state. The exact solve must
    /// decline, the capped pulse train must run, and (unlike before #908, when the analytical
    /// walk truncated silently) the #867 non-convergence warning must fire.
    ///
    /// Routes to the singularity: `Q = 0` makes `two_cpt_eigen_g` decline, `Q3 = 0`
    /// `three_cpt_eigen_g`, and either leaves the state untouched, so `M = I`. `CL = 0` used to
    /// be a third route, through the 1-cpt propagator's own skip; since #2104 a degenerate `CL`
    /// empties the system instead (`M = 0`, which has a steady state: the dose itself).
    ///
    /// Reachable from a Tier-1 unit test only because `PkParams` is built directly here —
    /// model validation would reject either parameter set.
    #[test]
    fn ss_equilibration_falls_back_when_no_steady_state_exists() {
        let dose = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0);
        let n = crate::dosing::SS_EQUILIBRATION_CYCLES;
        for (label, model, pk) in [
            (
                "3cpt q3=0 (eigen solve declines)",
                PkModel::ThreeCptIv,
                pk_three(5.0, 50.0, 3.0, 80.0, 0.0, 60.0),
            ),
            ("2cpt q=0 (eigen solve declines)", PkModel::TwoCptIv, pk_two(5.0, 50.0, 0.0, 80.0)),
        ] {
            let state = equilibrate_ss_state_event_driven(model, &pk, &dose);
            assert_eq!(
                crate::dosing::last_ss_equilibration_cycles(),
                n,
                "{label}: the exact solve must decline and the capped train must run"
            );
            // Nothing is ever eliminated, so the train is a plain sum of `n` doses.
            approx::assert_relative_eq!(state[0], n as f64 * 100.0, max_relative = 1e-12);
        }

        // Per-thread, so it is this walk's own answer and its own text (#1289, #2071). Never
        // read the process-global sink here: a concurrent test's write satisfies a "present"
        // check just as well as this one's, and a concurrent `api` drain empties it under us.
        // That the noted text reaches `FitResult.warnings` is pinned end to end by
        // `tests/ss_absorption_nonmem_anchor.rs`.
        assert!(
            crate::dosing::last_ss_equilibration_warned(),
            "the analytical walk must record a non-convergence warning for its own equilibration"
        );
        let warning = crate::dosing::last_ss_equilibration_warning();
        assert!(
            warning.as_deref().is_some_and(|w| w.contains("Steady-state (SS=1) equilibration")),
            "a model with no periodic steady state must surface a non-convergence warning \
             from the analytical walk; got: {warning:?}"
        );
    }

    /// #1289 / PR #1392 review, analytical half. See
    /// `ode::predictions::tests::an_exact_ss_equilibration_clears_a_previous_runs_warning_flag`
    /// for the ODE half and the full rationale: `last_ss_equilibration_warned()` must report
    /// *this* equilibration, and the exact affine fixed point here returns without ever reaching
    /// `note_ss_nonconvergence_if_capped`, so a warning-producing run earlier on the same thread
    /// would otherwise still be reported as this one's.
    ///
    /// Lives here rather than beside its ODE twin because
    /// [`equilibrate_ss_state_event_driven`] is private to this module — a test-only shim to
    /// reach it from another file would be a wider change than the test is worth.
    #[test]
    fn an_exact_event_driven_ss_clears_a_previous_runs_warning_flag() {
        // `Q = 0` ⇒ the 2-cpt eigen solve declines ⇒ `M = I`: nothing is ever eliminated, so no
        // periodic steady state exists, the exact solve declines and the capped train warns.
        // (The same fixture `ss_equilibration_falls_back_when_no_steady_state_exists` uses.)
        let no_ss = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0);
        let _ = equilibrate_ss_state_event_driven(
            PkModel::TwoCptIv,
            &pk_two(5.0, 50.0, 0.0, 80.0),
            &no_ss,
        );
        assert!(
            crate::dosing::last_ss_equilibration_warned(),
            "the fixture must actually warn first, or this test cannot observe a stale flag"
        );

        // An ordinary linear disposition now takes the exact fixed point and must report its own
        // answer, not the run above's.
        let state =
            equilibrate_ss_state_event_driven(PkModel::OneCptIv, &pk_one(5.0, 50.0), &no_ss);
        assert!(state[0] > 0.0, "the linear equilibration must have run");
        assert!(
            !crate::dosing::last_ss_equilibration_warned(),
            "the reset at the top of `equilibrate_ss_state_event_driven` is missing: an exact \
             analytical equilibration reports the PREVIOUS capped run's warning as its own"
        );
    }

    #[test]
    fn event_driven_ss_iv_bolus_with_lagtime_matches_nonmem() {
        // Event-driven-path coverage of SS + ALAG1 (issue #15). Same NONMEM
        // 7.5.1 reference as the ODE test (ADVAN1 TRANS2, MAXEVAL=0): CL=5,
        // V=80, ALAG1=2.0, single SS=1 II=12 AMT=1000 IV bolus. Control file
        // + dataset in tests/ss_lagtime_nonmem.rs.
        //
        // t=0.5,1.0,1.5 (< ALAG1=2.0) exercise the previous interval's
        // steady-state tail. Since #1121 the walk *carries* that tail — the
        // trough is loaded at the dose record via `ss_state_at_phase_event_driven`
        // and flowed forward — rather than the predictions being recomputed
        // afterwards by an overlay. These times therefore also guard that the
        // seed did not move: without it they read ≈ 0.
        let cl = 5.0;
        let v = 80.0;
        let amt = 1000.0;
        let ii = 12.0;
        let lagtime = 2.0;
        let nonmem: &[(f64, f64)] = &[
            (0.5, 12.291),
            (1.0, 11.912),
            (1.5, 11.546),
            (2.0, 23.691),
            (3.0, 22.255),
            (6.0, 18.450),
            (11.0, 13.499),
            (13.0, 11.912),
            (18.0, 8.7153),
        ];
        let obs_times: Vec<f64> = nonmem.iter().map(|&(t, _)| t).collect();
        let dose = DoseEvent::new(0.0, amt, 1, 0.0, true, ii);
        let subj = make_subject(vec![dose], obs_times.clone());
        let mut pk = pk_one(cl, v);
        pk.values[crate::types::PK_IDX_LAGTIME] = lagtime;
        let pk_dose = vec![pk; 1];
        let pk_obs = vec![pk; obs_times.len()];

        let preds = event_driven_predictions(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &[],
        );
        for (j, &(_t, pred)) in nonmem.iter().enumerate() {
            assert_relative_eq!(preds[j], pred, max_relative = 1e-4);
        }
    }

    // ── Zero-order input into the oral depot (cmt 1, #400) ────────────────
    // The analytical oral propagators gained a `rate_depot` forced response:
    // zero-order release into the depot, then first-order `ka` absorption into
    // central. Validate each against a fine fixed-step RK4 integration of the
    // same depot-infusion ODE — the ground truth the closed form must match.

    /// RK4 integrate `y' = f(t, y)` from 0 to `t_end` with `n` steps; return y(t_end).
    fn rk4<const D: usize>(
        f: impl Fn(f64, &[f64; D]) -> [f64; D], t_end: f64, n: usize,
    ) -> [f64; D] {
        let h = t_end / n as f64;
        let mut y = [0.0_f64; D];
        let mut t = 0.0;
        let add = |a: &[f64; D], b: &[f64; D], s: f64| {
            let mut o = [0.0; D];
            for i in 0..D {
                o[i] = a[i] + s * b[i];
            }
            o
        };
        for _ in 0..n {
            let k1 = f(t, &y);
            let k2 = f(t + 0.5 * h, &add(&y, &k1, 0.5 * h));
            let k3 = f(t + 0.5 * h, &add(&y, &k2, 0.5 * h));
            let k4 = f(t + h, &add(&y, &k3, h));
            for i in 0..D {
                y[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            t += h;
        }
        y
    }

    #[test]
    fn one_cpt_oral_depot_infusion_matches_numerical_ode() {
        let (cl, v, ka, amt, dur) = (5.0, 50.0, 1.2, 100.0, 3.0);
        let ke = cl / v;
        let rate = amt / dur; // RATE=-2 resolves to amt/duration
        let obs_times = vec![0.5, 1.5, 3.0, 4.0, 6.0, 10.0, 16.0];
        let dose = DoseEvent::new(0.0, amt, 1, rate, false, 0.0); // cmt 1 = depot
        let subj = make_subject(vec![dose], obs_times.clone());
        let pk = pk_one_oral(cl, v, ka);

        let preds = event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &vec![pk; 1],
            &vec![pk; obs_times.len()],
            &[],
        );

        for (j, &t) in obs_times.iter().enumerate() {
            // ODE: A_d' = R·[t<dur] − ka·A_d ;  A_c' = ka·A_d − ke·A_c
            let y = rk4::<2>(
                |tt, s| {
                    let inp = if tt < dur { rate } else { 0.0 };
                    [inp - ka * s[0], ka * s[0] - ke * s[1]]
                },
                t,
                40_000,
            );
            let expected = y[1] / v;
            assert!(expected > 0.0);
            assert_relative_eq!(preds[j], expected, max_relative = 1e-4);
        }
    }

    #[test]
    fn one_cpt_oral_depot_infusion_ka_equals_ke_branch() {
        // ka == ke hits the L'Hôpital branch of the central forced term.
        let (cl, v, amt, dur) = (5.0, 50.0, 100.0, 4.0);
        let ke = cl / v;
        let ka = ke; // force the singular branch
        let rate = amt / dur;
        let obs_times = vec![0.5, 2.0, 4.0, 7.0, 12.0];
        let dose = DoseEvent::new(0.0, amt, 1, rate, false, 0.0);
        let subj = make_subject(vec![dose], obs_times.clone());
        let pk = pk_one_oral(cl, v, ka);

        let preds = event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &vec![pk; 1],
            &vec![pk; obs_times.len()],
            &[],
        );
        for (j, &t) in obs_times.iter().enumerate() {
            let y = rk4::<2>(
                |tt, s| {
                    let inp = if tt < dur { rate } else { 0.0 };
                    [inp - ka * s[0], ka * s[0] - ke * s[1]]
                },
                t,
                40_000,
            );
            assert_relative_eq!(preds[j], y[1] / v, max_relative = 1e-4);
        }
    }

    #[test]
    fn two_cpt_oral_depot_infusion_matches_numerical_ode() {
        let (cl, v1, q, v2, ka, amt, dur) = (4.0, 30.0, 6.0, 60.0, 0.9, 120.0, 5.0);
        let k10 = cl / v1;
        let k12 = q / v1;
        let k21 = q / v2;
        let rate = amt / dur;
        let obs_times = vec![0.5, 2.0, 5.0, 7.0, 10.0, 16.0, 24.0];
        let dose = DoseEvent::new(0.0, amt, 1, rate, false, 0.0); // depot
        let subj = make_subject(vec![dose], obs_times.clone());
        let pk = pk_two_oral(cl, v1, q, v2, ka);

        let preds = event_driven_predictions(
            PkModel::TwoCptOral,
            &DoseAttrMap::default(),
            &subj,
            &vec![pk; 1],
            &vec![pk; obs_times.len()],
            &[],
        );
        for (j, &t) in obs_times.iter().enumerate() {
            // [A_d, A_c, A_p]
            let y = rk4::<3>(
                |tt, s| {
                    let inp = if tt < dur { rate } else { 0.0 };
                    [
                        inp - ka * s[0],
                        ka * s[0] - (k10 + k12) * s[1] + k21 * s[2],
                        k12 * s[1] - k21 * s[2],
                    ]
                },
                t,
                60_000,
            );
            assert!(y[1] / v1 > 0.0);
            assert_relative_eq!(preds[j], y[1] / v1, max_relative = 1e-4);
        }
    }

    #[test]
    fn three_cpt_oral_depot_infusion_matches_numerical_ode() {
        let (cl, v1, q2, v2, q3, v3, ka, amt, dur) =
            (4.0, 30.0, 6.0, 60.0, 3.0, 120.0, 0.8, 150.0, 6.0);
        let k10 = cl / v1;
        let k12 = q2 / v1;
        let k21 = q2 / v2;
        let k13 = q3 / v1;
        let k31 = q3 / v3;
        let rate = amt / dur;
        let obs_times = vec![0.5, 2.0, 6.0, 8.0, 12.0, 20.0, 36.0];
        let dose = DoseEvent::new(0.0, amt, 1, rate, false, 0.0); // depot
        let subj = make_subject(vec![dose], obs_times.clone());
        let pk = pk_three_oral(cl, v1, q2, v2, q3, v3, ka);

        let preds = event_driven_predictions(
            PkModel::ThreeCptOral,
            &DoseAttrMap::default(),
            &subj,
            &vec![pk; 1],
            &vec![pk; obs_times.len()],
            &[],
        );
        for (j, &t) in obs_times.iter().enumerate() {
            // [A_d, A_c, A_p1, A_p2]
            let y = rk4::<4>(
                |tt, s| {
                    let inp = if tt < dur { rate } else { 0.0 };
                    [
                        inp - ka * s[0],
                        ka * s[0] - (k10 + k12 + k13) * s[1] + k21 * s[2] + k31 * s[3],
                        k12 * s[1] - k21 * s[2],
                        k13 * s[1] - k31 * s[3],
                    ]
                },
                t,
                80_000,
            );
            assert!(y[1] / v1 > 0.0);
            assert_relative_eq!(preds[j], y[1] / v1, max_relative = 1e-4);
        }
    }

    #[test]
    fn ss_oral_depot_infusion_matches_many_dose_accumulation() {
        // Steady-state (SS=1) zero-order input into the oral depot (#400) has no
        // closed form, so validate the event-driven SS equilibration + the depot
        // forced response together against the limit of a long explicit
        // multi-dose accumulation (which converges to steady state). This is the
        // SS analogue of the single-dose-vs-RK4 checks and the only test that
        // exercises `equilibrate_ss_state_event_driven` on a depot infusion.
        let (cl, v, ka, amt, ii, dur) = (2.0, 20.0, 1.5, 100.0, 24.0, 4.0);
        let rate = amt / dur; // 25 units/h over 4 h, repeated every 24 h
        let phases = [5.0_f64, 8.0, 12.0, 23.0]; // within-cycle, after infusion ends
        let pk = pk_one_oral(cl, v, ka);

        // SS prediction: a single SS=1 depot infusion.
        let ss_dose = DoseEvent::new(0.0, amt, 1, rate, true, ii);
        let ss_subj = make_subject(vec![ss_dose], phases.to_vec());
        let ss_preds = event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &ss_subj,
            &vec![pk; 1],
            &vec![pk; phases.len()],
            &[],
        );

        // Reference: 50 explicit (non-SS) depot infusions spaced `ii`, read in the
        // last cycle. ke = CL/V = 0.1 ⇒ per-cycle carryover e^{-0.1·24} ≈ 0.09, so
        // 50 cycles leaves negligible (≈0.09^50) residual below steady state.
        let n_doses = 50usize;
        let last = (n_doses - 1) as f64 * ii;
        let acc_doses: Vec<DoseEvent> =
            (0..n_doses).map(|k| DoseEvent::new(k as f64 * ii, amt, 1, rate, false, 0.0)).collect();
        let acc_times: Vec<f64> = phases.iter().map(|&p| last + p).collect();
        let acc_subj = make_subject(acc_doses, acc_times.clone());
        let acc_preds = event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &acc_subj,
            &vec![pk; n_doses],
            &vec![pk; acc_times.len()],
            &[],
        );

        for (j, &p) in phases.iter().enumerate() {
            assert!(ss_preds[j] > 0.0, "phase {p}: SS pred must be nonzero");
            assert_relative_eq!(ss_preds[j], acc_preds[j], max_relative = 1e-5);
        }
    }

    #[test]
    fn oral_depot_infusion_mass_balance() {
        // A zero-order depot input delivers F·AMT into the system: at a long
        // observation the cumulative amount eliminated (∫ CL·C dt) plus the
        // amount still resident must equal AMT. Easier proxy: the AUC over a
        // very long horizon equals AMT / CL (total clearance of the full dose),
        // independent of how it was absorbed. Compare a depot infusion's AUC to
        // a depot bolus of the same AMT — both must clear the same total.
        let (cl, v, ka, amt) = (5.0, 50.0, 1.0, 100.0);
        let pk = pk_one_oral(cl, v, ka);
        // Dense grid out to a long horizon for a trapezoidal AUC.
        let obs_times: Vec<f64> = (0..=4000).map(|i| i as f64 * 0.05).collect();

        let auc = |dose: DoseEvent| -> f64 {
            let subj = make_subject(vec![dose], obs_times.clone());
            let c = event_driven_predictions(
                PkModel::OneCptOral,
                &DoseAttrMap::default(),
                &subj,
                &vec![pk; 1],
                &vec![pk; obs_times.len()],
                &[],
            );
            obs_times
                .windows(2)
                .zip(c.windows(2))
                .map(|(t, cc)| 0.5 * (t[1] - t[0]) * (cc[0] + cc[1]))
                .sum()
        };

        let auc_inf = auc(DoseEvent::new(0.0, amt, 1, amt / 4.0, false, 0.0)); // 4 h depot infusion
        let auc_bolus = auc(DoseEvent::new(0.0, amt, 1, 0.0, false, 0.0)); // depot bolus
                                                                           // Both deliver the same AMT; AUC = AMT/CL regardless of absorption shape.
        assert_relative_eq!(auc_inf, amt / cl, max_relative = 2e-3);
        assert_relative_eq!(auc_inf, auc_bolus, max_relative = 2e-3);
    }

    /// #1189: a non-finite dose lagtime must not panic this walk's event sort, and must not come
    /// back as a *finite* answer with the bad dose silently dropped. This is the **analytical**
    /// event walk, a different timeline sort from the ODE engines' (an ODE-model test never
    /// reaches it). It carried `partial_cmp(..).unwrap_or(Ordering::Equal)`, which is not a total
    /// order, and `sort_by` panics on that only opportunistically (measured on this toolchain: a
    /// 30-event (5 NaN) and an 84-event (2 NaN) timeline of this walk's `Event` panic; 24, 40,
    /// 60, 120 do not). `total_cmp` alone is not enough: it sorts `NaN` last and the walk advances
    /// on `ev.time > cur_t`, false for `NaN`, so the lagged dose is never applied and predictions
    /// come back finite and drug-free.
    ///
    /// The fixture (5 doses + 20 observations = 30 events) trips the detector, so both mutations
    /// are lethal: restoring `unwrap_or(Ordering::Equal)` panics; dropping
    /// `EventSchedule::non_finite_event_time`'s guard gives finite predictions and the assert fires.
    #[test]
    fn non_finite_lagtime_gives_a_non_finite_subject_not_a_panic_or_a_silent_drop() {
        // 5 doses x 2 events + 20 observations = 30 events, one of the shapes measured
        // to make `sort_by` detect the old non-total comparator (24 and 40 do not).
        let doses: Vec<DoseEvent> =
            (0..5).map(|k| DoseEvent::new(k as f64 * 12.0, 100.0, 1, 0.0, false, 0.0)).collect();
        let obs_times: Vec<f64> = (1..=20).map(|i| i as f64 * 1.5).collect();
        let subj = make_subject(doses, obs_times.clone());

        for (label, lag) in
            [("NaN", f64::NAN), ("+inf", f64::INFINITY), ("-inf", f64::NEG_INFINITY)]
        {
            let lags = vec![lag; subj.doses.len()];
            let schedule = EventSchedule::for_subject(&subj, PkModel::OneCptIv, &subj.doses, &lags);
            assert_eq!(
                schedule.events.len(),
                30,
                "[{label}] the fixture must keep the 30-event shape the sort-detector \
                 measurement was made on"
            );
            assert!(
                schedule.non_finite_event_time,
                "[{label}] a non-finite lagtime must be recorded on the schedule"
            );

            let mut pk = PkParams::default();
            pk.values[crate::types::PK_IDX_CL] = 1.0;
            pk.values[crate::types::PK_IDX_V] = 10.0;
            let pk_at_dose = vec![pk; subj.doses.len()];
            let pk_at_obs = vec![pk; obs_times.len()];
            let preds = event_driven_predictions_with_schedule(
                PkModel::OneCptIv,
                &DoseAttrMap::default(),
                &subj,
                &schedule,
                &pk_at_dose,
                &pk_at_obs,
                &[],
            );
            assert_eq!(preds.len(), obs_times.len());
            assert!(
                preds.iter().all(|p| !p.is_finite()),
                "[{label}] a non-finite-lagged subject must come back non-finite; the \
                 dose was silently never applied instead: {preds:?}"
            );
        }
    }

    /// The control for the test above: with a **finite** lagtime the same subject is
    /// solved normally. Without this, that test would also pass if the schedule flagged
    /// every subject as non-finite, which would turn every analytical fit into `NaN`.
    #[test]
    fn a_finite_lagtime_is_not_flagged_non_finite() {
        let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
        let obs_times = vec![1.0, 4.0, 8.0];
        let subj = make_subject(doses, obs_times.clone());
        let schedule = EventSchedule::for_subject(&subj, PkModel::OneCptIv, &subj.doses, &[0.5]);
        assert!(!schedule.non_finite_event_time);

        let mut pk = PkParams::default();
        pk.values[crate::types::PK_IDX_CL] = 1.0;
        pk.values[crate::types::PK_IDX_V] = 10.0;
        let preds = event_driven_predictions_with_schedule(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &schedule,
            &[pk],
            &vec![pk; obs_times.len()],
            &[],
        );
        assert!(
            preds.iter().all(|p| p.is_finite() && *p > 0.0),
            "a finite lagtime must still solve normally, got {preds:?}"
        );
    }
    // ── Dense readouts (#3423) ────────────────────────────────────────────

    /// The snapshot of the readout fixture's records with clearance `cl`: `V` moves with `CL`,
    /// so a read under the wrong record differs in the readout's `V` too, not only in the
    /// propagation.
    fn readout_pk(cl: f64) -> PkParams {
        pk_one_oral(cl, 30.0 + 4.0 * cl, 1.2)
    }

    /// 1-cpt oral, q12h × 3, `CL` (and `V`) changing at the t=12 dose record (5 → 7) and at an
    /// EVID=2 row at t=18 (7 → 9). Returns the subject and each record kind's snapshots.
    fn readout_fixture() -> (Subject, Vec<PkParams>, Vec<PkParams>, Vec<PkParams>) {
        let doses = (0..3).map(|k| DoseEvent::new(12.0 * k as f64, 100.0, 1, 0.0, false, 0.0));
        let mut subj = make_subject(doses.collect(), vec![1.5, 11.5, 14.0, 23.5, 25.0, 30.0]);
        subj.pk_only_times = vec![18.0];
        let p = readout_pk;
        let pk_dose = vec![p(5.0), p(7.0), p(9.0)];
        let pk_obs = vec![p(5.0), p(5.0), p(7.0), p(9.0), p(9.0), p(9.0)];
        (subj, pk_dose, pk_obs, vec![p(9.0)])
    }

    /// The readout oracle outside the branch: the same walk with an observation record added
    /// at `t` carrying `pk` — a record with the governing snapshot changes nothing
    /// (`ed_extra_record_with_the_governing_covariate_changes_nothing`), so its value is the
    /// model's at `t`.
    fn walk_with_obs_at(
        subj: &Subject, pk_dose: &[PkParams], pk_obs: &[PkParams], pk_only: &[PkParams], t: f64,
        pk: PkParams,
    ) -> f64 {
        let mut s = subj.clone();
        s.obs_times.push(t);
        s.observations.push(0.0);
        s.obs_cmts.push(1);
        s.cens.push(0);
        let mut obs = pk_obs.to_vec();
        obs.push(pk);
        *event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &s,
            pk_dose,
            &obs,
            pk_only,
        )
        .last()
        .unwrap()
    }

    #[test]
    fn readouts_leave_the_walk_alone_and_read_the_governing_record() {
        use crate::pk::readouts::Readout;
        let (subj, pk_dose, pk_obs, pk_only) = readout_fixture();
        let readouts: Vec<Readout> = (0..=320).map(|k| Readout::after(k as f64 / 10.0)).collect();
        let plain = event_driven_predictions(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &pk_only,
        );
        let (preds, dense) = event_driven_predictions_with_readouts(
            PkModel::OneCptOral,
            &DoseAttrMap::default(),
            &subj,
            &pk_dose,
            &pk_obs,
            &pk_only,
            &readouts,
        );
        // (a) The branch is a copy: the observations are bit-identical with readouts.
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&preds), bits(&plain));
        assert!(dense.iter().all(|x| x.is_finite()), "{dense:?}");
        // (b) A readout at an observation time is that observation's prediction, bit for bit.
        for (j, &t) in subj.obs_times.iter().enumerate() {
            let k = readouts.iter().position(|r| r.time == t).unwrap();
            assert_eq!(dense[k].to_bits(), plain[j].to_bits(), "t = {t}");
        }
        // (c) Between records the readout runs on the record governing that interval: the
        // t=14 observation's CL = 7 over (12, 14], the EVID=2 row's CL = 9 over (14, 18] (the
        // previous record's 7 would be a different value), and the last record's past t=30.
        let p = readout_pk;
        for (t, cl) in [(13.0, 7.0), (16.0, 9.0), (17.9, 9.0), (31.0, 9.0), (5.0, 5.0)] {
            let k = readouts.iter().position(|r| r.time == t).unwrap();
            let oracle = walk_with_obs_at(&subj, &pk_dose, &pk_obs, &pk_only, t, p(cl));
            let rel = (dense[k] - oracle).abs() / oracle;
            // Measured worst 1.2e-15 (the oracle splits the closed-form step once more).
            assert!(rel < 1e-14, "t = {t}: {} vs {oracle} (rel {rel:e})", dense[k]);
            // And the fixture is live: the previous record's CL gives another value.
            let wrong = walk_with_obs_at(&subj, &pk_dose, &pk_obs, &pk_only, t, p(cl - 2.0));
            assert!((wrong - oracle).abs() / oracle > 1e-4, "t = {t}: fixture inert");
        }
    }

    #[test]
    fn readout_side_at_an_iv_bolus_is_the_trough_before_and_the_peak_after() {
        use crate::pk::readouts::Readout;
        // 1-cpt IV bolus 100 at 0 and 12, CL = 5, V = 50: at t = 12 the left limit is the first
        // dose's trough and the right limit adds the second dose's C0. An oral depot has no
        // central jump, so only an IV fixture separates the two sides.
        let (cl, v) = (5.0, 50.0);
        let doses = vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
        ];
        let subj = make_subject(doses, vec![6.0, 18.0]);
        let pk = vec![pk_one(cl, v); 2];
        let rs = [Readout::before(12.0), Readout::after(12.0), Readout::before(24.0)];
        let (_, dense) = event_driven_predictions_with_readouts(
            PkModel::OneCptIv,
            &DoseAttrMap::default(),
            &subj,
            &pk,
            &pk,
            &[],
            &rs,
        );
        let k = cl / v;
        let trough = 100.0 / v * (-k * 12.0).exp();
        assert_relative_eq!(dense[0], trough, max_relative = 1e-14);
        assert_relative_eq!(dense[1], trough + 100.0 / v, max_relative = 1e-14);
        // Past the last record, under its snapshot.
        assert_relative_eq!(
            dense[2],
            (trough + 100.0 / v) * (-k * 12.0).exp(),
            max_relative = 1e-14
        );
    }
}
