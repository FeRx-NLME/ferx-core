//! The closed-form engines the adjoint recorder (`sens::ode_provider::adjoint`) runs on
//! any number type: the static superposition predictions (`analytic_static_predictions`),
//! the event-driven walk (`closed_form_event_predictions`) and the analytic `init(...)`
//! impulses, each the same kernels and conventions as the `f64` predictor, generic over
//! `PkNum` — plus their scope predicates and the public per-observation η-gradient
//! (`subject_eta_grad`) the recorder backs.
#![allow(clippy::needless_range_loop)]

use super::num::PkNum;
use super::one_cpt::{one_cpt_ig_conc_g, one_cpt_transit_conc_g};
use super::two_cpt::{two_cpt_ig_conc_g, two_cpt_transit_conc_g};
use crate::types::{
    CompiledModel, DoseEvent, GradientMethod, PkModel, ScalingSpec, Subject, PK_IDX_CL, PK_IDX_CV2,
    PK_IDX_F, PK_IDX_KA, PK_IDX_LAGTIME, PK_IDX_MAT, PK_IDX_MTT, PK_IDX_N, PK_IDX_Q, PK_IDX_Q3,
    PK_IDX_V, PK_IDX_V2, PK_IDX_V3,
};

/// Map a fixed PK slot to its seed dimension. The analytical 1-/2-/3-cpt
/// solutions read `CL, V1, Q2, V2, KA, F, Q3, V3` (slots 0,1,2,3,4,5,6,7) — an
/// identity map; `LAGTIME` (slot 8) is differentiated too, entering each dose's
/// concentration through the elapsed-time argument (`∂elapsed/∂lagtime = −1`).
#[inline]
fn slot_to_dim(slot: usize) -> Option<usize> {
    match slot {
        PK_IDX_CL => Some(0),
        PK_IDX_V => Some(1),
        PK_IDX_Q => Some(2),
        PK_IDX_V2 => Some(3),
        PK_IDX_KA => Some(4),
        PK_IDX_F => Some(5),
        PK_IDX_Q3 => Some(6),
        PK_IDX_V3 => Some(7),
        PK_IDX_LAGTIME => Some(8),
        // Transit `n`/`mtt` (#386); the analytic `one_cpt_transit` closed form reads
        // them, so they are differentiated like the other structural slots.
        PK_IDX_N => Some(9),
        PK_IDX_MTT => Some(10),
        // Inverse-Gaussian `mat`/`cv2` (#790); the analytic `one_cpt_ig` closed form
        // reads them, so they are differentiated too. WITHOUT these arms an IG model's
        // `pk_indices` (slots 11/12) fail `analytical_supported_core`'s and
        // `prog_covers_required_pk_slots`' `slot_to_dim(s).is_some()` checks, so the
        // closed-form scope predicates here decline the model.
        PK_IDX_MAT => Some(11),
        PK_IDX_CV2 => Some(12),
        _ => None,
    }
}

/// Width of the per-model PK-slot lookup tables — spans the full PK slot space
/// (`CL, V1, Q2, V2, KA, F, Q3, V3, LAGTIME`, the transit `N`/`MTT` slots #386, and
/// the modeled `D{cmt}`/`R{cmt}` slots the parser assigns from `PK_IDX_LAGTIME+1`
/// upward, #486). Sized to `crate::types::MAX_PK_PARAMS` so a subject with three or
/// more modeled infusions (slots ≥ 11) is indexed in-bounds rather than panicking
/// (#486 review #1). This is the slot-space size, not the per-model dual width `M`
/// (the compact count of *seeded* params — e.g. `Dual2<4>` for a 2-cpt IV).
const N_PK: usize = crate::types::MAX_PK_PARAMS;

/// True when the compiled `[individual_parameters]` program emits a differentiable
/// row for every structural PK output `model` requires — the precondition for
/// driving the analytic chain (the recorders' `taped_params`) over its
/// `pk_slots_ref()`-ordered rows.
///
/// Checks the model's *required* PK slots, NOT `pk_indices.len()`. `pk_indices`
/// is parallel to every `[individual_parameters]` assignment, so it also counts
/// intermediate rows (e.g. `WTREL = WT/70` before `CL = ...`); comparing its
/// length against `pk_slots_ref().len()` (structural outputs only) wrongly rejected
/// any model with intermediate assignments and routed it to a fallback that
/// mis-seeds the structural slots (#455/#456). Every non-literal structural
/// parameter is bound as an individual parameter and therefore present in
/// `pk_slots_ref()`; a literal-constant slot (`ka = 1.0`) is absent from it, recorded in
/// `const_pk_slots`, and seeded as a constant by the recorders, so it is covered too.
/// The parser leaves no third case: an argument that is neither is a parse error.
fn prog_covers_required_pk_slots(
    model: &CompiledModel, prog: &crate::parser::model_parser::IndivParamProgram,
) -> bool {
    let prog_slots = prog.pk_slots_ref();
    let literal = model.indiv_param_partials.const_pk_slots();
    model.pk_model.required_pk_params().iter().all(|(slot, _)| {
        (prog_slots.contains(slot) || literal.contains(slot)) && slot_to_dim(*slot).is_some()
    })
}

/// Whether `dose` has arrived by `t_obs` (`dose.time + lag ≤ t_obs`); a recording decides on its
/// own lag, through the branch API (#2786): the same sum.
#[inline]
fn arrived<T: PkNum>(dose: &DoseEvent, t_obs: f64, lag_val: f64, lag_d: T) -> bool {
    if T::RECORDS_BRANCHES {
        lag_d.br_shift_cmp(dose.time, crate::sens::num::BranchCmp::Le, t_obs)
    } else {
        dose.time + lag_val <= t_obs
    }
}

/// The seven PK-class booleans that select which closed-form concentration kernel a dose
/// superposition dispatches to. Bundled into one `Copy` argument so `superpose_doses`
/// takes it in place of seven flags, built once per subject in
/// `analytic_static_predictions`.
#[derive(Clone, Copy)]
struct PkClassFlags {
    oral: bool,
    two_cpt: bool,
    three_cpt: bool,
    transit: bool,
    two_cpt_transit: bool,
    ig: bool,
    two_cpt_ig: bool,
}

impl PkClassFlags {
    fn of(pk_model: PkModel) -> Self {
        Self {
            oral: matches!(
                pk_model,
                PkModel::OneCptOral | PkModel::TwoCptOral | PkModel::ThreeCptOral
            ),
            two_cpt: matches!(pk_model, PkModel::TwoCptIv | PkModel::TwoCptOral),
            three_cpt: matches!(pk_model, PkModel::ThreeCptIv | PkModel::ThreeCptOral),
            transit: matches!(pk_model, PkModel::OneCptTransit),
            two_cpt_transit: matches!(pk_model, PkModel::TwoCptTransit),
            ig: matches!(pk_model, PkModel::OneCptIg),
            two_cpt_ig: matches!(pk_model, PkModel::TwoCptIg),
        }
    }

    /// Whether the class's absorption leaves no finite state to carry between doses, so that
    /// each is superposed on its own.
    fn superposes(self) -> bool {
        self.transit || self.two_cpt_transit || self.ig || self.two_cpt_ig
    }
}

use super::dose_history::{Disposition, DoseHistory, DoseInput};
use super::propagate::PkDual;

/// The 14 PK-parameter duals a dose superposition reads, seeded once from `seed_dim`
/// (which slot maps to which compact dual axis; `None` = constant). Generic over the
/// seeded number type so the outer walker instantiates it at `Dual2<N>` (full `(θ,η)`
/// jet + Hessian) and the inner at `Dual2<N>` (η-gradient only) from identical code.
/// `lag_val` is kept alongside `lag_d` so the lagged-arrival reset test can branch on the
/// plain value without a borrow.
struct SeededPkDuals<T: PkNum> {
    cl_d: T,
    v1_d: T,
    q_d: T,
    v2_d: T,
    ka_d: T,
    f_d: T,
    q3_d: T,
    v3_d: T,
    lag_d: T,
    lag_val: f64,
    n_d: T,
    mtt_d: T,
    mat_d: T,
    cv2_d: T,
    /// The 2-/3-cpt disposition (micro parameters and macro rates), built once per
    /// subject by [`Self::with_disposition`] for the multi-compartment closed forms.
    two: Option<super::two_cpt::TwoCpt<T>>,
    three: Option<super::three_cpt::ThreeCpt<T>>,
}

impl<T: PkNum> SeededPkDuals<T> {
    /// Seed every PK slot through `dv(slot, value)` — the general form of `Self::seed`,
    /// used by the adjoint gradient to seed each slot with its η-tangents directly.
    fn seed_with(pk: &crate::types::PkParams, dv: impl Fn(usize, f64) -> T) -> Self {
        let lag_val = pk.lagtime();
        Self {
            cl_d: dv(PK_IDX_CL, pk.cl()),
            v1_d: dv(PK_IDX_V, pk.v()),
            q_d: dv(PK_IDX_Q, pk.q()),
            v2_d: dv(PK_IDX_V2, pk.v2()),
            ka_d: dv(PK_IDX_KA, pk.ka()),
            f_d: dv(PK_IDX_F, pk.f_bio()),
            q3_d: dv(PK_IDX_Q3, pk.q3()),
            v3_d: dv(PK_IDX_V3, pk.v3()),
            lag_d: dv(PK_IDX_LAGTIME, lag_val),
            lag_val,
            n_d: dv(PK_IDX_N, pk.n_transit()),
            mtt_d: dv(PK_IDX_MTT, pk.mtt()),
            mat_d: dv(PK_IDX_MAT, pk.mat()),
            cv2_d: dv(PK_IDX_CV2, pk.cv2()),
            two: None,
            three: None,
        }
    }

    /// Build the disposition the `flags` class superposes over, once. Not for a degenerate
    /// `CL` or `V` (#2104): [`superpose_doses`] drops every dose then and never reads it,
    /// and its macro rates would be `NaN` (`CL = +inf` gives `inf − inf` in the roots).
    fn with_disposition(mut self, flags: PkClassFlags) -> Self {
        if self.cl_or_v_degenerate() {
            return self;
        }
        if flags.three_cpt {
            self.three = Some(super::three_cpt::ThreeCpt::new(
                self.cl_d, self.v1_d, self.q_d, self.v2_d, self.q3_d, self.v3_d,
            ));
        } else if flags.two_cpt {
            self.two = Some(super::two_cpt::TwoCpt::new(self.cl_d, self.v1_d, self.q_d, self.v2_d));
        }
        self
    }

    /// The degenerate-parameter rule both closed-form engines apply
    /// ([`crate::sens::propagate::cl_or_v_degenerate`], #2104), on the seeded values.
    #[inline]
    fn cl_or_v_degenerate(&self) -> bool {
        crate::sens::propagate::cl_or_v_degenerate_g(self.cl_d, self.v1_d)
    }

    /// What a [`DoseHistory`] of the class runs in.
    fn disposition(&self, flags: PkClassFlags) -> Disposition<T> {
        use crate::sens::num::BranchCmp::{Le, Lt};
        let fixed = self.dose_override(flags);
        let mut settles = true;
        let modes = if fixed.is_some() {
            Vec::new()
        } else if flags.three_cpt {
            let served = !self.v2_d.br_cmp_c(Le, 0.0) && !self.v3_d.br_cmp_c(Le, 0.0);
            let modes = self.three.as_ref().filter(|_| served).and_then(|d| d.modes());
            modes.map_or(Vec::new(), |m| m.to_vec())
        } else if flags.two_cpt {
            settles = !self.v2_d.br_cmp_c(Le, 0.0) && !self.q_d.br_cmp_c(Lt, 0.0);
            self.two.as_ref().and_then(|d| d.modes()).map_or(Vec::new(), |m| m.to_vec())
        } else {
            vec![(T::from_f64(1.0), self.cl_d / self.v1_d)]
        };
        Disposition { v: self.v1_d, ka: flags.oral.then_some(self.ka_d), modes, settles, fixed }
    }

    /// The doses at one bioavailability and lag, as a recording reads them.
    fn history<'a>(
        &self, doses: &'a [DoseEvent], disposition: Disposition<T>,
    ) -> DoseHistory<'a, T> {
        DoseHistory::new(doses, disposition, self.lag_val, self.lag_d, |d| DoseInput {
            rate: d.rate,
            duration: d.duration,
            f: self.f_d,
            lag: self.lag_val,
        })
    }

    /// `crate::sens::propagate::dose_override_g` on the seeded values, for the
    /// six IV / oral classes only — `None` for transit / IG, as the value path's
    /// `cl_v_rule_governs` gate gives (#2104).
    #[inline]
    fn dose_override(&self, flags: PkClassFlags) -> Option<T> {
        if flags.transit || flags.two_cpt_transit || flags.ig || flags.two_cpt_ig {
            return None;
        }
        crate::sens::propagate::dose_override_g(self.cl_d, self.v1_d)
    }
}

/// The reset segment floor at `t_obs`: the most recent EVID=3/4 reset at or before this
/// observation (`−∞` when the subject has no resets). Doses before it were zeroed out of
/// the compartments, so the superposition excludes them — mirroring the event-driven
/// walker's `event_reset_floor`.
#[inline]
pub(crate) fn reset_floor_at(subject: &Subject, t_obs: f64) -> f64 {
    reset_floor(&subject.reset_times, t_obs)
}

/// [`reset_floor_at`] over the reset times.
pub(crate) fn reset_floor(resets: &[f64], t_obs: f64) -> f64 {
    resets.iter().copied().filter(|&r| r <= t_obs).fold(f64::NEG_INFINITY, f64::max)
}

/// When, and at which record, the closed-form `init(...)` baseline an observation at `t_obs`
/// sees was last laid down: the subject's first record `t_first`
/// ([`subject_integration_start`], where NONMEM applies `A_0`, #3142; row `None`) or the
/// latest EVID=3/4 reset at or after it and at or before `t_obs` (#3140; row `Some(r)`, an
/// index into `reset_times`). Two reset rows at one time, the first record's included: the
/// later row, as NONMEM's `$PK` at the later record wins (#3304). Shared by the value path
/// (`pk::add_analytical_init_with`) and [`add_closed_form_init_g`], so the gradient decays from
/// the same instant and reads the same snapshot (`init_origin_inputs`).
///
/// [`subject_integration_start`]: crate::ode::predictions::subject_integration_start
pub fn init_origin(subject: &Subject, t_first: f64, t_obs: f64) -> (f64, Option<usize>) {
    init_origin_side(subject, t_first, t_obs, crate::pk::readouts::ReadSide::After)
}

/// [`init_origin`] for a dense readout at `t` on `side` (#3441). `After` is the observation
/// rule. `Before` is the left limit: a reset at `t` itself has not happened yet, so the origin
/// is the latest reset strictly before `t` (a periodic window's right edge on an `EVID=4` dose
/// keeps the old lay-down). The caller adds nothing when a `Before` readout sits on the origin
/// (the first record, before which nothing is laid down).
pub(crate) fn init_origin_side(
    subject: &Subject, t_first: f64, t: f64, side: crate::pk::readouts::ReadSide,
) -> (f64, Option<usize>) {
    let after = side == crate::pk::readouts::ReadSide::After;
    let mut origin = (t_first, None);
    for (r, &tr) in subject.reset_times.iter().enumerate() {
        if tr >= origin.0 && (tr < t || (after && tr == t)) {
            origin = (tr, Some(r));
        }
    }
    origin
}

/// The `$PK` inputs of the record an [`init_origin`] row names, which both the amount and
/// its decay kernel read: the subject-static covariates at `TIME = 0` for the first record
/// (`None`); otherwise the reset row's own snapshot and written time, as NONMEM re-evaluates
/// `A_0` there and `[odes] init(...)` re-seeds from it (#1133, #3304). A reset row on the
/// first record keeps the first record's `TIME = 0`, so an `EVID=4` first dose reads what its
/// `EVID=1` spelling does.
pub(crate) fn init_origin_inputs(
    subject: &Subject, t_first: f64, row: Option<usize>,
) -> (&std::collections::HashMap<String, f64>, f64) {
    match row {
        Some(r) if subject.reset_times[r] > t_first => {
            (subject.reset_cov(r), subject.param_time_at(subject.reset_times[r]))
        }
        Some(r) => (subject.reset_cov(r), 0.0),
        None => (&subject.covariates, 0.0),
    }
}

/// Superpose one observation's transit or inverse-Gaussian doses (no steady state, no infusion):
/// `f = Σ conc(dose, elapsed)` over the doses recorded since `reset_floor` (one recorded before
/// is cancelled even when its lagged arrival comes after the reset: #1587).
#[inline]
fn superpose_doses<T: PkNum>(
    d: &SeededPkDuals<T>, flags: PkClassFlags, subject: &Subject, t_obs: f64, reset_floor: f64,
) -> T {
    let mut fd = T::from_f64(0.0);
    for dose in &subject.doses {
        if !crate::dosing::evid_reset_live(dose.time, reset_floor) {
            continue;
        }
        if !arrived(dose, t_obs, d.lag_val, d.lag_d) {
            continue;
        }
        let t = T::from_f64(t_obs - dose.time) - d.lag_d;
        // Each dose's term its own chunk: its code depends on the model, not on how many doses
        // came before, so subjects with different designs share it (their times and amounts are
        // the chunk's literals) and it is compiled once per model (#2980).
        T::chunk_mark();
        fd = fd
            + if flags.transit {
                one_cpt_transit_conc_g(dose, t, d.cl_d, d.v1_d, d.n_d, d.mtt_d, d.f_d)
            } else if flags.two_cpt_transit {
                two_cpt_transit_conc_g(
                    dose, t, d.cl_d, d.v1_d, d.q_d, d.v2_d, d.n_d, d.mtt_d, d.f_d,
                )
            } else if flags.ig {
                one_cpt_ig_conc_g(dose, t, d.cl_d, d.v1_d, d.mat_d, d.cv2_d, d.f_d)
            } else {
                two_cpt_ig_conc_g(dose, t, d.cl_d, d.v1_d, d.q_d, d.v2_d, d.mat_d, d.cv2_d, d.f_d)
            };
    }
    fd
}

/// The doses of a 1–3 compartment closed form at `f64`, each at its compartment's
/// bioavailability and lag (`map`), with its disposition: the recording's own recurrence, for
/// every production value. `None` for transit and inverse-Gaussian absorption, whose doses
/// have no finite state to carry ([`PkClassFlags::superposes`]).
fn value_history<'a>(
    pk_model: PkModel, map: &crate::types::DoseAttrMap, doses: &'a [DoseEvent],
    pk: &crate::types::PkParams,
) -> Option<(DoseHistory<'a, f64>, SeededPkDuals<f64>)> {
    let flags = PkClassFlags::of(pk_model);
    if flags.superposes() {
        return None;
    }
    let d = SeededPkDuals::seed_with(pk, |_, v| v).with_disposition(flags);
    let h = DoseHistory::new(doses, d.disposition(flags), d.lag_val, d.lag_d, |x| {
        let (f, lag) = (map.f_bio_for_dose(x, &pk.values), map.lagtime_for_dose(x, &pk.values));
        if x.is_infusion() {
            // `F` reshapes an infusion's window (#419); an undefined window infuses nothing
            // defined.
            let (rate, duration) = match x.bioavailable_infusion(f) {
                (_, duration) if duration.is_nan() => (f64::NAN, x.duration),
                window => window,
            };
            DoseInput { rate, duration, f: 1.0, lag }
        } else {
            DoseInput { rate: 0.0, duration: 0.0, f, lag }
        }
    });
    Some((h, d))
}

/// `x` floored at 0, a `NaN` kept (#1284).
fn floored(x: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else {
        x
    }
}

/// The production concentrations at `times`, each in the reset segment from `floor(t)`, of doses
/// with finite arrivals ([`value_history`]).
pub(crate) fn static_concentrations(
    pk_model: PkModel, map: &crate::types::DoseAttrMap, doses: &[DoseEvent],
    pk: &crate::types::PkParams, times: &[f64], floor: impl Fn(f64) -> f64, out: &mut Vec<f64>,
) -> Option<()> {
    let (h, _) = value_history(pk_model, map, doses, pk)?;
    let at = times.iter().map(|&t| (t, floor(t)));
    out.extend(h.concentrations(at).into_iter().map(floored));
    Some(())
}

/// [`static_concentrations`]' twin for every compartment, in `pk::single_dose_states`' layout.
/// A peripheral reads the modes' amounts through the residues of `1/(s + k21)` (and `k31`) on
/// the central response.
pub(crate) fn static_states(
    pk_model: PkModel, map: &crate::types::DoseAttrMap, doses: &[DoseEvent],
    pk: &crate::types::PkParams, times: &[f64],
) -> Option<Vec<Vec<f64>>> {
    let (h, d) = value_history(pk_model, map, doses, pk)?;
    let flags = PkClassFlags::of(pk_model);
    let n_states = pk_model.topology().n_states;
    // Per peripheral, its weight on each of the disposition's modes; zero at a repeated root.
    let served = |q: f64, v: f64| !(v <= 0.0 || q < 0.0);
    let mut peripherals: Vec<[f64; 3]> = Vec::new();
    if let Some(d3) = &d.three {
        let (q2, q3) = (pk.q(), pk.q3());
        let (a, b, g) = (d3.alpha, d3.beta, d3.gamma);
        let served = served(q2, d3.v2) && served(q3, d3.v3) && d3.modes().is_some();
        for (q, v, k) in [(q2, d3.v2, d3.k31), (q3, d3.v3, d3.k21)] {
            let w = |l: f64, m: f64, n: f64| q / (d.v1_d * v) * (k - l) / ((l - m) * (l - n));
            peripherals.push(if served { [w(a, b, g), w(b, a, g), w(g, a, b)] } else { [0.0; 3] });
        }
    } else if let Some(d2) = &d.two {
        let w = d2.q / (d2.v1 * d2.v2) / (d2.alpha - d2.beta);
        let served = served(d2.q, d2.v2) && d2.modes().is_some();
        peripherals.push(if served { [-w, w, 0.0] } else { [0.0; 3] });
    }
    // A clearance or central volume with no answer leaves no disposition, yet every compartment is
    // read: at 0, as the central one is.
    peripherals.resize(n_states - usize::from(flags.oral) - 1, [0.0; 3]);
    // The compartments' readings, in the layout's order.
    let mut weights = Vec::with_capacity(n_states);
    if flags.oral {
        weights.push((Vec::new(), true));
    }
    let modes = d.disposition(flags).modes;
    let (central, v) = (weights.len(), d.v1_d);
    weights.push((modes.iter().map(|m| m.0).collect(), false));
    weights.extend(peripherals.iter().map(|w| (w[..modes.len()].to_vec(), false)));
    let at = times.iter().map(|&t| (t, f64::NEG_INFINITY));
    let all = h.read(at, &weights, &|k, sum| if k == central { sum / v } else { sum });
    let all: Vec<f64> = all.into_iter().map(floored).collect();
    Some(all.chunks(n_states).map(<[f64]>::to_vec).collect())
}

/// The model-level closed-form scope check behind `tvcov_analytical_supported` (and,
/// before #2093, the retired `analytical_supported`) — everything except the
/// `TIME`-routing clause (#637 review #1). It decides only whether the transit/IG absorption
/// walk serves a subject or the exact ODE twin does (`walk_eligible`); a model it declines
/// is differentiated by the twin, not by finite differences.
fn analytical_supported_core(model: &CompiledModel) -> bool {
    // A compartment-free model (#811) carries a *placeholder* `pk_model` that the
    // `matches!` below would happily admit — and then every walk here would
    // evaluate a closed form the model does not have, against doses it does not
    // carry. Decline before the match so the placeholder can never be dispatched
    // on; such a model is served by `sens::algebraic`, which needs no closed form.
    if model.is_algebraic() {
        return false;
    }
    matches!(
        model.pk_model,
        PkModel::OneCptIv
            | PkModel::OneCptOral
            | PkModel::OneCptTransit
            | PkModel::OneCptIg
            | PkModel::TwoCptIv
            | PkModel::TwoCptOral
            | PkModel::TwoCptTransit
            | PkModel::TwoCptIg
            | PkModel::ThreeCptIv
            | PkModel::ThreeCptOral
    ) && model.ode_spec.is_none()
        && model.tv_fn.is_some()
        && model.n_kappa == 0
        && scaling_supported(model)
        && init_supported(model)
        // Every individual-parameter slot must be one we differentiate; a slot outside
        // `slot_to_dim`'s map (e.g. a modeled-dose `D{cmt}`/`R{cmt}` slot) is not served by
        // the absorption walk: `walk_eligible` keeps such a subject on the exact ODE twin.
        && model.pk_indices.iter().all(|&s| slot_to_dim(s).is_some())
        && closed_form_slot_count_supported(model)
}

/// Widest differentiated-slot count `closed_form_slot_count_supported` admits.
const MAX_CLOSED_FORM_SLOTS: usize = 9;

const ANALYTIC_MIXED_N: [usize; 2] = [4, 6];

const _: () = assert!(ANALYTIC_MIXED_N[0] == 4 && ANALYTIC_MIXED_N[1] == 6);

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static MIXED_ANALYTIC_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Observations whose jet came from the explicit-kernel loop in the retired (#2093) `run_obs`
    /// rather than `superpose_doses` — the discriminator a two-loop parity test asserts (#1576).
    static EXPLICIT_ANALYTIC_OBS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether the model's differentiated-slot count fits the closed-form dispatch tables.
///
/// `analytical_supported_core` checks only that every slot *maps* via `slot_to_dim`, never how
/// many there are; a readout that claims several spare slots (`allocate_readout_extra_slots`)
/// can push `pk_slots_ref()` past 9 on top of the structural set. Bounds the **program** slot
/// list, which is what the readout allocator grows. Past the cap the walk declines and
/// `walk_eligible` keeps the exact ODE twin (no finite differences).
fn closed_form_slot_count_supported(model: &CompiledModel) -> bool {
    model
        .indiv_param_partials
        .indiv_param_program
        .as_ref()
        .is_none_or(|prog| prog.pk_slots_ref().len() <= MAX_CLOSED_FORM_SLOTS)
}

/// The readout program observation `j` evaluates. The outer `Option` is the model's: `None`
/// where the readout has no compiled program (a hand-built model; the parser always compiles
/// one), which declines the subject. The inner one is the observation's: under a per-CMT
/// readout an observation whose CMT has no entry is a `NaN` prediction, as
/// `OdeReadout::eval` serves it.
pub fn readout_program_at<'a>(
    ar: &'a crate::types::AnalyticReadout, subject: &Subject, j: usize,
) -> Option<Option<&'a crate::parser::model_parser::OdeOutputProgram>> {
    match &ar.readout {
        crate::ode::OdeReadout::Single(_) => ar.program.as_ref().map(Some),
        crate::ode::OdeReadout::PerCmt(map) => {
            match map.get(&subject.obs_cmts.get(j).copied().unwrap_or(0)) {
                Some(r) => r.program.as_ref().map(Some),
                None => Some(None),
            }
        }
        crate::ode::OdeReadout::ObsCmt(_) => None,
    }
}

/// The analytic Form C readout (`[scaling] y = <expr>`, #650) at every observation, over the
/// recording's number type: each observation's concentration `conc[j]` (clamped at zero and
/// carrying any `init(...)` impulse, as production applies the readout last of the three)
/// becomes the central **amount** `conc × V` the readout reads (`V` from that observation's
/// parameters), beside the oral depot amount `depot[j]` where the readout reads it, the
/// individual parameters, covariates and `leaves`; the program is the model's uniform one or
/// the observation's CMT's. Each evaluation runs under its own `ModelTimeGuard` so a `TIME`
/// readout resolves to `t_obs`, as `pk::apply_analytic_readout`'s does.
///
/// One evaluator for the static superposition and both event walks, so the three cannot drift.
/// `obs_params(j)` is the flat PK-slot vector at observation `j`. `None` for a readout with no
/// compiled program (see [`readout_program_at`]).
pub fn apply_closed_form_readout_g<'p, T: crate::sens::num::vm::VmNum>(
    model: &CompiledModel, subject: &Subject, conc: Vec<T>, depot: Option<&[T]>,
    obs_params: &dyn Fn(usize) -> std::borrow::Cow<'p, [T; N_PK]>,
    leaves: crate::sens::ode_provider::ReadoutLeaves<'_, T>,
) -> Option<Vec<T>> {
    let Some(ar) = model.analytic_readout.as_ref() else {
        return Some(conc);
    };
    let mut ro_state: Vec<T> = crate::scratch::take_for(0);
    let mut ro_vars: Vec<T> = crate::scratch::take_for(0);
    let mut ro_stack: Vec<T> = crate::scratch::take_for(0);
    let mut out = crate::scratch::take_for(conc.len());
    for (j, &c) in conc.iter().enumerate() {
        let Some(prog) = readout_program_at(ar, subject, j)? else {
            out.push(T::from_f64(f64::NAN));
            continue;
        };
        let _time_guard =
            crate::parser::model_parser::ModelTimeGuard::enter(subject.readout_time(j));
        let params = obs_params(j);
        let n_states = prog.n_states();
        ro_state.clear();
        ro_state.resize(n_states, T::from_f64(0.0));
        ro_state[n_states.saturating_sub(1)] = c * params[PK_IDX_V];
        if let (Some(d), true) = (depot, n_states > 1) {
            ro_state[0] = d[j];
        }
        out.push(prog.eval_output_g::<T>(
            &ro_state,
            &params[..],
            leaves.theta,
            leaves.eta,
            subject.obs_cov(j),
            &mut ro_vars,
            &mut ro_stack,
        ));
    }
    crate::scratch::give_for(conc);
    crate::scratch::give_for(ro_state);
    crate::scratch::give_for(ro_vars);
    crate::scratch::give_for(ro_stack);
    Some(out)
}

/// The oral depot amount at every observation (`pk::analytical_state_at_times`, slot 0) over
/// the recording's number type: the superposed `F·amt·e^{−ka·τ}` of every bolus into the
/// depot (an infusion bypasses it), `τ` the lagged elapsed times of `lagged_terms`, an SS
/// bolus scaled by the steady-state factor, floored at zero — all at the **one** snapshot
/// `pk` production reads it from (the subject-static `t = 0` parameters of the occasion), so
/// on a time-varying-covariate subject it is not the per-observation snapshot the readout's own
/// parameters read. Production refuses the subjects this superposition cannot serve (EVID 3/4
/// resets, a dose off the default compartment), so none reaches here.
/// `dual_of(slot, value)` seeds each PK slot.
pub fn closed_form_depot_amounts_g<T: PkNum>(
    subject: &Subject, pk: &crate::types::PkParams, dual_of: &dyn Fn(usize, f64) -> T,
) -> Vec<T> {
    // Every dose here is into compartment 1 (see above), which takes the bare lag.
    let map = crate::types::DoseAttrMap::default();
    if crate::pk::superposition_arrival_non_finite(&map, &subject.doses, pk) {
        return vec![T::from_f64(f64::NAN); subject.obs_times.len()];
    }
    let d = SeededPkDuals::<T>::seed_with(pk, dual_of);
    let depot =
        Disposition { v: d.v1_d, ka: Some(d.ka_d), modes: Vec::new(), settles: true, fixed: None };
    let history = d.history(&subject.doses, depot);
    let floored = |a: T| {
        if a.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
            T::from_f64(0.0)
        } else {
            a
        }
    };
    let at = subject.obs_times.iter().map(|&t| (t, f64::NEG_INFINITY));
    history.read(at, &[(Vec::new(), true)], &|_, a| a).into_iter().map(floored).collect()
}

/// Whether the model's `[initial_conditions]` baseline (#521) is one the closed-form
/// walks differentiate exactly (#524): every init carries a compiled
/// `amount_deriv` program and the `(θ, η)` axis count fits the init dispatch
/// table (`1..=MAX_SCALE_AXES`, shared with the scale program). An init-free
/// model is trivially supported; a hand-built init with no program is not served by the walk.
fn init_supported(model: &CompiledModel) -> bool {
    model.analytical_init.is_empty()
        || (model.analytical_init.iter().all(|i| i.amount_deriv.is_some()))
}

/// Whether the model's output scaling is one the closed-form walks differentiate exactly:
/// `None` / constant `ScalarScale` (a per-jet divisor, `∂k/∂η = ∂k/∂θ = 0`), or an
/// `ExpressionScale` carrying a `Dual2`-differentiable program whose axis counts
/// match the model. `ExpressionScale` without a program
/// and `PerCmt` are not served by the walk.
fn scaling_supported(model: &CompiledModel) -> bool {
    match &model.scaling {
        ScalingSpec::None | ScalingSpec::ScalarScale(_) => true,
        ScalingSpec::ExpressionScale { deriv: Some(p), .. } => {
            p.n_theta_axis() == model.n_theta && p.n_eta_axis() == model.n_eta
        }
        _ => false,
    }
}

/// Whether the exact analytic **outer** (population) FOCE/FOCEI gradient is
/// available for `model`: it is in the adjoint gradient's scope
/// (`crate::sens::ode_provider::adjoint::outer_model_in_scope`) and the user did not
/// force finite differences via `gradient_method = fd`.
///
/// Single source of truth for the analytic-vs-FD outer-gradient decision. The
/// outer-loop gradient dispatch (`outer_optimizer::population_gradient`),
/// `Optimizer::resolve_auto`, and
/// `build_info::gradient_method_outer` all consult this so the `auto` optimizer
/// can never resolve to a gradient-based optimizer while the loop actually
/// computes an FD gradient (a drift that would run a gradient optimizer on a
/// noisy FD gradient). The per-eval `reconverge_gradient_interval` override is
/// orthogonal and handled at the dispatch site, not here.
///
/// Non-Gaussian endpoints — `[event_model]` TTE, `[binary_model]` and CTMM — are in scope
/// when every one has an exact channel (`inner_optimizer::non_gaussian_endpoints_served`):
/// the adjoint folds their term into the objective. One without (a hazard built without a
/// dual-evaluable program) keeps the model on finite differences, so `resolve_auto` cannot
/// pick a gradient-based optimizer for a gradient the loop cannot supply.
pub fn analytic_outer_gradient_available(model: &CompiledModel) -> bool {
    !GradientMethod::forced_fd(model) && analytic_outer_gradient_in_scope(model)
}

/// The *scope* half of `analytic_outer_gradient_available`: whether the model's
/// structure admits the exact analytic outer gradient, ignoring the user's
/// `gradient_method` override.
///
/// Split out so the `gradient = fd` ⇒ `optimizer = auto` coupling (#1381) can ask
/// the counterfactual — "what would `auto` have picked had the gradient not been
/// forced?" — off the *same* predicate the live decision uses, rather than a second
/// copy of the scope list that would drift from it.
pub fn analytic_outer_gradient_in_scope(model: &CompiledModel) -> bool {
    // The adjoint gradient's model scope: it serves kappa with a residual `correlation … by`
    // line (#1082 PR5, #2101) — the IOV marginal is the non-IOV dense one over the stacked system.
    crate::sens::ode_provider::adjoint::outer_model_in_scope(model)
}

// ─── IOV (inter-occasion variability) analytic sensitivities ──────────
//
// IOV makes the PK parameters switch mid-decay at occasion boundaries (NONMEM
// #104): a dose given in occasion 1 decays with occasion-1 params until the
// boundary, then the carried-over amount continues with occasion-2 params. Dose
// superposition with a single per-subject `pk` (the static path)
// cannot represent that, so IOV runs through the **event-driven sensitivity
// walk** (`crate::sens::propagate::event_driven_sens_g`) instead — the
// same engine production's `predict_iov` uses for the f64 prediction, here over
// `Dual2`.
//
// The inner/outer "η" for an IOV subject is the **stacked** random-effects vector
//   `[η_bsv (n_eta) , κ_group0 (n_kappa) , κ_group1 , … , κ_group(K−1)]`
// with `K = iov_occasion_groups(subject).len()`. The adjoint differentiates over that
// stacked vector (the subject's own `[η, κ]` width, uncapped), so the caller's block-Ω
// (BSV ⊕ K·IOV) assembly consumes it directly. (The clause-by-clause predicates below now
// only gate the absorption-walk routing, `absorption_walk_sens_in_scope`.)

/// Dual width of one IOV program evaluation on the outer builder: the declared θ, the
/// combined `[η_bsv, κ]`, and — for a `[covariate_nn]` model — one axis per network
/// output. The IOV twin of `tvcov_program_axes` (#1339).
fn iov_program_axes(model: &CompiledModel) -> usize {
    n_program_theta(model) + model.n_eta + model.n_kappa + nn_output_count(model)
}

/// Shared body. `require_theta_axis` distinguishes the outer predicate from the
/// η-only one; every other clause applies to both.
fn iov_analytical_supported_core(model: &CompiledModel, require_theta_axis: bool) -> bool {
    if model.n_kappa == 0 || model.ode_spec.is_some() {
        return false;
    }
    // A `TIME`-built-in structural parameter is served analytically: the IOV event walk
    // (pre-#2093 `build_iov_sources`, now the adjoint's `record_analytic_events`) seeds each
    // occasion's PK params at that event's time (per-event branch, gated on
    // `uses_time_builtin`), so both IOV loops evaluate the switch at the right time (#486).
    // No early-return needed.
    // M3 BLOQ + IOV is analytic as of #580. The IOV objective promotes M3 to the
    // censored marginal (`foce_subject_nll_iov` / `individual_nll_iov`, data term
    // `−logΦ(z)`), and the analytic gradient now differentiates that same function:
    // the censored-row coefficients ride the stacked `[η_bsv, κ]` layout via the adjoint
    // kernel (`focei_kernel::m3_terms`; pre-#2093 the shared `prepare_stacked`, true inner
    // Hessian + `mixed_eta_theta` + `sigma_block`; censored rows carry `p = β = 0`,
    // so they leave `H̃`/`log|H̃|` exactly as in the
    // non-IOV assembly and as `foce_subject_nll_iov` builds it) and the IOV inner
    // gradient `analytic_eta_nll_gradient_iov` (censored `h·m` coefficient over the
    // stacked Jacobian).
    //
    // The triple **M3 + IOV + `iiv_on_ruv`** is analytic too as of #591. The (pre-#2093)
    // closed-form assembly already carried the censored residual-eta cross coefficients
    // `(C·z, C·m)` generically (#4c added them to `prepare_stacked` over any random-effect dimension):
    // the censored row's `H[η_ruv,η_ruv] += C·z`, `H[η_ruv,l] += C·m·a_l` enter the true
    // inner Hessian, `mixed_eta_theta`/`sigma_block` read the `C·m`/`C·z` cross-terms, and
    // the IOV inner gradient's `residual_inner_obs` emits the `h·z` residual-eta column —
    // all keyed on the residual-eta index, which lives in the BSV block of the stacked
    // layout. So opening the gate lights up both loops; the censored rows still leave
    // `H̃`/`log|H̃|` (no `c̃` residual-eta column), matching the objective. The ODE *IOV*
    // triple is analytic too (#486); the **non-IOV ODE** M3 + `iiv_on_ruv` combo is analytic
    // as well (#623) — every `iiv_on_ruv` combination is served, with no FD carve-out.
    //
    // IIV on residual error (`iiv_on_ruv`) IS analytic for closed-form IOV models:
    // `η_ruv` enters only through the variance (`v = R(f)·exp(2·η_ruv)`, `∂f/∂η_ruv = 0`),
    // and both halves now carry that scaling — the IOV inner gradient
    // (`analytic_eta_nll_gradient_iov`) scales `v`/`dv_df` and adds the `η_ruv` variance
    // column, and the IOV outer gradient (the adjoint kernel's `variance(.., ruv, ..)`)
    // carries the same `exp(2·η_ruv)` scale over the stacked `[η_bsv, κ]` layout.
    // Mirrors the non-IOV `iiv_on_ruv` path (#474). (Before #2093 ODE IOV +
    // `iiv_on_ruv` stayed FD via the since-retired `ode_iov_supported`.)
    // FREM + IOV: the analytic IOV inner gradient uses the ordinary residual variance for
    // every observation row, never the FREM covariate pseudo-obs variance the objective
    // (`individual_nll_iov`) uses for those rows; and the IOV objective returns a `1e18`
    // sentinel for FREM+IOV anyway. Route to FD. (#466 review round 2.)
    if model.frem_config.is_some() {
        return false;
    }
    // The four closed-form absorption models ride the same stacked-κ walk through
    // `absorption_walk::closed_form_sens_walk_g` (#1560) — but only with an ODE twin, which
    // is what serves an IG subject whose (interval, open dose) pairs leave the tilting domain
    // (and a `Q = 0` or confluent 2-cpt one).
    // A twin-less transit/IG model with IOV is rejected at validation anyway.
    let absorption = crate::pk::absorption_walk::is_absorption_closed_form(model.pk_model)
        && model.absorption_ode_equivalent.is_some();
    if !absorption
        && !matches!(
            model.pk_model,
            PkModel::OneCptIv
                | PkModel::OneCptOral
                | PkModel::TwoCptIv
                | PkModel::TwoCptOral
                | PkModel::ThreeCptIv
                | PkModel::ThreeCptOral
        )
    {
        return false;
    }
    // Output scaling: `None` (raw jet), a constant `ScalarScale` divisor, or a differentiable
    // `ExpressionScale` `obs_scale` divisor whose (θ, η) axis counts match the model and fit the
    // scale dispatch table. The `ExpressionScale` quotient is a per-observation post-walk step
    // in the adjoint's `record_analytic_events` (the closed-form twin of the ODE-IOV path,
    // #575/#590); a constant `ScalarScale k` is the trivial case of that quotient — a
    // covariate/η/κ-independent `f/k` applied uniformly to every jet entry (#486 IOV-scope parity,
    // mirroring the non-IOV `f_scaled = f/k`). LTBS composes with the OUTER gradient (#486): the
    // pre-#2093 `subject_sensitivities_iov` applied the `ln(f)` jet LAST — after the in-walk scale
    // quotient — reproducing production's scale-then-log order `ln(f/s)` (`predict_iov` logs last,
    // after `apply_scaling`). The inner IOV EBE gradient serves LTBS too as of #486
    // (`record_analytic_events` applies `ltbs_log_g` last for both loops), so this gate admits
    // `log_transform` for both loops and `analytic_inner_common_bail` no longer carries an LTBS ×
    // IOV clause.
    match &model.scaling {
        ScalingSpec::None | ScalingSpec::ScalarScale(_) => {}
        // No `n_axes() <= MAX_SCALE_AXES` clause, unlike the non-IOV gate: that bound is the width
        // of the *absolute* `(θ, η)` dispatch the pre-#2093 `apply_expression_scale_outer`
        // monomorphised on, and the IOV walk never used it. Before #2093 `run_obs_iov` evaluated
        // the scale through `eval_scale_dual_cols` at the chunk's own width `M = nc + n_stacked`,
        // which `const_dispatch!` bounded at 24 — so a θ block wider than the table was chunked,
        // exactly like the `[initial_conditions]` amount program right below, whose gate carries no
        // width clause either (#1339).
        ScalingSpec::ExpressionScale { deriv: Some(p), .. }
            if p.n_theta_axis() == model.n_theta && p.n_eta_axis() == model.n_eta => {}
        _ => return false,
    }
    // Lagtime is now carried on the IOV walk (#486): the dose arrival `t + ALAG` is threaded
    // as a moving dual boundary, exactly like a modeled infusion end, so the saltation falls
    // out of the closed-form flow — an SS dose's seed at its record and an SS infusion's
    // previous-cycle residual window included (#2786).
    // Initial-compartment amounts (#521) are now differentiable on the IOV event-driven walk
    // too (#486): the adjoint's `record_analytic_events` layers the `A₀·kernel(t, pk)` impulse
    // per occasion — the amount `A₀` from the BSV-only snapshot (`bsv_amount`, κ = 0) and the decay
    // kernel from each observation's occasion source — mirroring production's
    // `add_analytical_init_with(..., amount_pk = BSV, Some(obs_params))` in `predict_iov`.
    // A hand-built init with no `amount_deriv` program still routes to FD (the impulse loop
    // would otherwise silently drop it), so require every init to carry its amount program; the
    // stacked axis count `n_theta + n_stacked` is bounded by the walk's `1..=24` dispatch (out
    // of range → the walk returns `None` → FD).
    if model.analytical_init.iter().any(|i| i.amount_deriv.is_none()) {
        return false;
    }
    let n_eff = model.n_eta + model.n_kappa;
    // The outer θ-axis clause is on the *declared* θ (`n_program_theta`), not `model.n_theta`: a
    // `[covariate_nn]` model's generated weights are not referenceable from the program and reach
    // the PK parameters only through the network outputs, which the pre-#2093 outer builder seeded
    // on their own axes and chained back to the weights (`iov_nn_combined_derivs_dyn`, #1339 — the
    // IOV twin of #1300; retired in #2093). For a model with no network `n_program_theta ==
    // model.n_theta`, so this is the former clause exactly. Two DCM-only conditions ride along: the
    // output-channel factorization the chain relies on (a direct read of a generated weight θ
    // breaks it — same predicate `tvcov_analytical_supported` / `nn_theta_gradient` use), and the
    // builder's own dual width (declared θ + `[η, κ]` + outputs) fitting its `1..=24` dispatch. The
    // adjoint has no θ-count limit (its width is the per-subject random-effect width),
    // so `model.n_theta` itself is unbounded here.
    if require_theta_axis && nn_weight_theta_count(model) > 0 {
        if !nn_output_chain_supported(model) || iov_program_axes(model) > ABSORPTION_WALK_AXES {
            return false;
        }
        // No clause here for the three post-walk steps (Form C readout, `[initial_conditions]`
        // impulse, `ExpressionScale` quotient). They used to be representable only on the identity
        // θ chunk, which made this gate unanswerable: whether a subject lands on one chunk depends
        // on its occasion count `K` (`n_theta + n_eta + K·n_kappa ≤ 24`), and a model-level
        // predicate cannot see `K`. Any bound written here — `K = 1`, as a first cut did — reports
        // analytic for a band of models whose every real (`K ≥ 2`) subject then reconverges on FD,
        // exactly the route/report drift #637 forbids. The pre-#2093 `run_obs_iov` ran all three in
        // the chunk's own basis instead (and the adjoint has no θ chunks at all), so there is
        // nothing left to gate (#1339, PR #1340 review P2).
    }
    match model.indiv_param_partials.indiv_param_program.as_ref() {
        Some(prog) => {
            prog_covers_required_pk_slots(model, prog)
                && (!require_theta_axis || prog.n_theta_axis() == n_program_theta(model))
                && prog.n_eta_axis() == n_eff
        }
        None => false,
    }
}

/// The widest `(θ, η[, κ])` the closed-form absorption walk is admitted at (#1560): a
/// **prediction routing** rule — wider subjects take the ODE twin — kept at its historical
/// value so routing, and hence every prediction, is unchanged. No derivative reads it.
const ABSORPTION_WALK_AXES: usize = 24;

/// Whether the closed-form engines can differentiate `subject` on the transit/IG absorption
/// walk (#1560) — the scope half of `crate::pk::absorption_walk::walk_eligible`. The walk
/// takes over a subject from the ODE twin only where its gradient is analytic, so no subject
/// trades the twin's analytic ODE sensitivities for finite differences:
///
/// * IOV: the closed-form IOV scope, and a stacked width `n_eta + K·n_kappa` below the dual
///   walk's cap (`ABSORPTION_WALK_AXES = 24`; the outer seeds at least one θ column beside
///   it). The twin's ODE IOV gradient (the adjoint) is uncapped in `ode_adjoint.rs`,
///   so a many-occasion subject past 24 stays there;
/// * time-varying covariates: the closed-form TV-walk scope (`tvcov_analytical_supported`).
pub fn absorption_walk_sens_in_scope(model: &CompiledModel, subject: &Subject) -> bool {
    if model.n_kappa > 0 {
        iov_analytical_supported_core(model, true)
            && crate::stats::stacked_layout::stacked_width(
                model.n_eta,
                model.n_kappa,
                crate::stats::stacked_layout::group_count(subject),
            ) < ABSORPTION_WALK_AXES
    } else {
        tvcov_analytical_supported(model)
    }
}

/// True when the closed-form event walk can serve this model (the pre-#2093
/// `subject_sensitivities_tvcov` scope): an analytical
/// 1-/2-/3-cpt model whose individual parameters carry **time-varying covariates**
/// (the covariate enters the program, so the PK parameters switch mid-decay — the
/// same shape as IOV, handled by the event-driven Dual2 walk rather than dose
/// superposition).
///
/// First cut (the rest stays on the exact ODE twin, `walk_eligible`, until the per-event dual
/// walk is extended):
/// no IOV (the analytical gate already requires `n_kappa == 0`), no dose lagtime,
/// no LTBS, and only `None` / constant `ScalarScale` output scaling. A constant
/// `ScalarScale` divisor is covariate-independent, so it divides the whole jet
/// uniformly; an `ExpressionScale` could itself reference the time-varying
/// covariate and would need a per-observation scale jet (deferred). Requires the
/// compiled individual-parameter program with `(θ, η)` axis counts matching the
/// model, so each event's `∂p/∂(θ, η)` (+ second order) can be evaluated at *that
/// event's* covariate snapshot (the adjoint's `taped_params`, per snapshot).
pub fn tvcov_analytical_supported(model: &CompiledModel) -> bool {
    // `analytical_supported_core` (not the pre-#2093 `analytical_supported`, which called
    // back here for the `uses_time_builtin` case) so a `TIME` model did not recurse
    // (#637 review #1).
    // Lagtime is carried on the TV-cov / `TIME` event walk since #486 (moving dual arrival
    // boundary), an SS dose alongside it since #2786.
    if !analytical_supported_core(model) {
        return false;
    }
    // (The `subject_sensitivities_tvcov` / `subject_eta_grad_tvcov` names in the clauses
    // below are the pre-#2093 forward-provider entry points; the adjoint recorder now runs
    // the same walk.)
    // The TV-cov event-driven walk now layers the analytic `[initial_conditions]` impulse
    // (#486, branch H): the walk folds in `A₀·kernel(t, pk)` (now the adjoint's
    // `add_closed_form_init_g` call in `record_analytic_events`) — the exact `(θ,η)` jet at
    // the subject-static `t = 0` snapshot — BEFORE scaling, matching production's
    // `add_analytical_init` on `compute_predictions_with_tv` (which uses that same snapshot for
    // both amount and decay, so the impulse is independent of the TV-cov switching). Require
    // `init_supported`: a hand-built init with no `amount_deriv` program is not walk-served
    // there (the subject stays on the exact ODE twin; before #2093 it also bounded the
    // `(θ,η)` axis count to the retired `dispatch_init_impulse!` table).
    if !init_supported(model) {
        return false;
    }
    // Bound the *program's* axes to the dual-walk dispatch cap so the outer (`m_dim`) and
    // inner (`n_eta`) TV-cov tables both resolve — matched analytic scope, no fixed-EBE FD
    // inner split (#449 re-review #2). For a `[covariate_nn]` model the bound is on the
    // axes the walk actually seeds — the user-declared θ, η, and one axis per network
    // output — not on `model.n_theta`, which counts every generated weight (#1300): the
    // weights reach the PK parameters only through the network output, so their columns
    // were chained in after the program walk (the pre-#2093 `nn_param_derivatives_at_cov`)
    // and the outer walk seeded them in column chunks of `MAX_TVCOV_AXES - n_eta`
    // (`subject_sensitivities_tvcov`; that constant is now `ABSORPTION_WALK_AXES`). The
    // chunking needs at least one θ column per chunk, hence `n_eta < ABSORPTION_WALK_AXES`
    // whenever there is a θ column at all.
    if tvcov_program_axes(model) > ABSORPTION_WALK_AXES
        || (model.n_theta > 0 && model.n_eta >= ABSORPTION_WALK_AXES)
    {
        return false;
    }
    // A model that reads a generated weight θ *directly* (`… + B_TYPICAL_PK_2_1`) breaks
    // the output-channel factorization the weight chain relies on; the parser records it
    // and the model is not walk-served (same predicate `nn_theta_gradient` uses).
    if nn_weight_theta_count(model) > 0 && !nn_output_chain_supported(model) {
        return false;
    }
    // Output scaling: `None` / constant `ScalarScale` (a uniform per-jet divisor), or an
    // η-dependent `ExpressionScale` whose per-observation quotient is applied post-walk by
    // the adjoint's `closed_form_finish` (the same output stage the dose-superposition path
    // uses, #486 — closes the TV-cov + expression-scale gap). `scaling_supported` bounds the
    // scale program to the dispatch table; `PerCmt` is still not walk-served. LTBS is now admitted
    // (#486): `closed_form_finish` applies the `ln(f)` transform LAST, after any
    // scale quotient — reproducing production's scale-then-log order `ln(f/s)` exactly (the
    // whole transform is post-walk on the closed-form path, unlike the ODE in-walk log). The
    // inner EBE gradient is served analytically here too (the same recording, #673); since
    // #486 LTBS × IOV is served on the inner as well (`record_analytic_events`), so no LTBS
    // combination routes the inner to FD any more.
    if !scaling_supported(model) {
        return false;
    }
    match model.indiv_param_partials.indiv_param_program.as_ref() {
        Some(prog) => {
            prog_covers_required_pk_slots(model, prog)
                // The program's θ axes are the user-declared thetas; generated
                // `[covariate_nn]` weights are not referenceable by name, so for a DCM this
                // is `model.n_theta` minus the weight block (`n_program_theta`).
                && prog.n_theta_axis() == n_program_theta(model)
                && prog.n_eta_axis() == model.n_eta
        }
        None => false,
    }
}

/// Number of auto-generated `[covariate_nn]` weight thetas on the model — `0` without a
/// network (and always `0` without the `nn` feature, where the field does not exist).
#[cfg(feature = "nn")]
pub fn nn_weight_theta_count(model: &CompiledModel) -> usize {
    model.covariate_nns.iter().map(|nn| nn.mapper.mlp().n_weights()).sum()
}

#[cfg(not(feature = "nn"))]
pub fn nn_weight_theta_count(_model: &CompiledModel) -> usize {
    0
}

/// Total `[covariate_nn]` output count across every network, in the flat order
/// `ModelNnAxisGuard` seeds them (`covariate_nns` order, each network's outputs in
/// declaration order). `0` without a network.
#[cfg(feature = "nn")]
fn nn_output_count(model: &CompiledModel) -> usize {
    model.covariate_nns.iter().map(|nn| nn.mapper.mlp().n_outputs()).sum()
}

#[cfg(not(feature = "nn"))]
fn nn_output_count(_model: &CompiledModel) -> usize {
    0
}

/// The θ count the compiled `[individual_parameters]` program can seed: every declared
/// theta, i.e. `model.n_theta` less the generated `[covariate_nn]` weight block.
pub fn n_program_theta(model: &CompiledModel) -> usize {
    model.n_theta - nn_weight_theta_count(model)
}

/// Dual width of one TV-cov program evaluation: the declared θ, the η, and — for a
/// `[covariate_nn]` model — one axis per network output (`ModelNnAxisGuard`), so the
/// program walk yields `∂p/∂z` alongside `∂p/∂(θ,η)`. This, not `model.n_theta + n_eta`,
/// is what the `1..=ABSORPTION_WALK_AXES` dispatch must accommodate (#1300).
fn tvcov_program_axes(model: &CompiledModel) -> usize {
    n_program_theta(model) + model.n_eta + nn_output_count(model)
}

/// Whether every `[covariate_nn]` weight reaches the likelihood through its network's
/// output alone — the invariant behind chaining `∂p/∂w = ∂p/∂z · ∂z/∂w`. The parser
/// records a direct read of a generated weight θ under
/// `NN_WEIGHT_DIRECT_REFERENCE_MARKER`; such a model declines to FD here exactly as
/// `nn_theta_gradient::NnGradPlan::build` does.
pub fn nn_output_chain_supported(model: &CompiledModel) -> bool {
    !model
        .parse_warnings
        .iter()
        .any(|w| w.contains(crate::parser::model_parser::NN_WEIGHT_DIRECT_REFERENCE_MARKER))
}

/// Clamp a **dual** modeled `D`/`R` to its domain floor, keeping the jet in the
/// interior and dropping it at the wall — the dual mirror of
/// `crate::types::clamp_above_floor` used by the f64 `DoseEvent::resolve_rate`.
/// A converged fit is interior, so this is the identity there; it only keeps a
/// transient `D ≤ 0` / `R ≤ 0` from turning `amt/D` into a non-finite rate (#486).
#[inline]
fn clamp_dual_floor<T: crate::sens::num::PkNum>(x: T, floor: f64) -> T {
    if x.br_cmp_c(crate::sens::num::BranchCmp::Gt, floor) {
        x
    } else {
        T::from_f64(floor)
    }
}

/// True when every modeled `RATE=-1/-2` dose on `subject` has its backing
/// `D{cmt}`/`R{cmt}` PK slot declared. A modeled dose with no slot is an invalid
/// model (`check_model_data` rejects it upstream), but the closed-form walks still
/// guard it here so they decline to FD rather than panicking in
/// `DoseEvent::resolve_rate`'s slot `.expect` (#486). Fixed subjects are trivially
/// `true`. Mirrors the ODE `event_walk_scope` slot-presence clause.
fn modeled_doses_resolvable(model: &CompiledModel, subject: &Subject) -> bool {
    if subject.all_doses_fixed() {
        return true;
    }
    let attr_map = model.active_dose_attr_map();
    subject
        .doses
        .iter()
        .all(|d| d.is_fixed() || crate::sens::ode_provider::modeled_slot_for(attr_map, d).is_some())
}

/// Resolve each dose's modeled `RATE=-1/-2` (`R{cmt}`/`D{cmt}`) to a concrete
/// `rate`/`duration` for the walk's **value** path (the schedule's infusion break
/// times + the per-sub-interval active-window checks), using the caller-supplied f64
/// PK params at each dose (`dose_pk(k)`). A fixed subject borrows `subject.doses`
/// unchanged (#486). Single-sourced across the non-IOV and IOV walks — each supplies
/// `dose_pk` from its own already-evaluated per-dose params (so `pk_param_fn` is not
/// re-run here, #486 review). The matching derivative twin is
/// `modeled_dose_inf_duals`.
fn resolve_eff_doses<'a>(
    model: &CompiledModel, subject: &'a Subject, dose_pk: impl Fn(usize) -> crate::types::PkParams,
) -> std::borrow::Cow<'a, [crate::types::DoseEvent]> {
    let bio = f_shapes_infusions(model, subject);
    if subject.all_doses_fixed() && !bio {
        return std::borrow::Cow::Borrowed(&subject.doses);
    }
    let attr_map = model.active_dose_attr_map();
    std::borrow::Cow::Owned(
        (0..subject.doses.len())
            .map(|k| {
                let pk = dose_pk(k);
                let d = subject.doses[k].resolve_rate(attr_map, &pk.values);
                // `F` applied once, up front, at the dose's own time, exactly as production's
                // `bioavailable_doses` does (#419): a rate-defined infusion keeps its rate and
                // its window stretches to `F·dur`; a duration-defined one keeps its window and
                // its rate scales. The walk then injects the rate as-is. `F` is the dose's own
                // compartment's (#3620).
                if bio && d.is_infusion() {
                    d.with_bioavailable_infusion(attr_map.f_bio_for_dose(&d, &pk.values))
                } else {
                    d
                }
            })
            .collect(),
    )
}

/// Whether a dose-time `F` can reach an infusion of `subject`: a bioavailability (declared,
/// or a literal on the `pk(...)` line) and an infusion. Then every infusion carries its own
/// compartment's `F` in its window (`resolve_eff_doses`, `modeled_dose_inf_duals`), so the
/// walk's fixed-window fallback only ever sees `F = 1`.
fn f_shapes_infusions(model: &CompiledModel, subject: &Subject) -> bool {
    (model.has_bioavailability()
        || model.indiv_param_partials.const_pk_slots().contains(&crate::types::PK_IDX_F))
        && subject.doses.iter().any(|d| d.is_infusion())
}

/// Shared FD-fallback gate for modeled `RATE=-1/-2` doses on the analytic closed-form
/// walk (#486, deduped from the per-provider guards). Returns `false` (⇒ decline to
/// FD) when a modeled dose has no backing `D{cmt}`/`R{cmt}` slot — an invalid model
/// `check_model_data` rejects upstream, guarded here so the provider declines rather
/// than panics in `DoseEvent::resolve_rate`.
///
/// A modeled dose combined with a **steady-state** dose is now analytic too (#486):
/// `crate::sens::propagate::equilibrate_ss_g` threads the per-dose modeled-window dual
/// `(rate_bare, dur_bare)` into each equilibration cycle's active/quiet split, so the
/// moving infusion-end jet flows through the SS trough exactly as it does through the
/// current pulse (matching the ODE provider's `equilibrate_ss_state_g`).
pub fn modeled_dose_analytic_gate(model: &CompiledModel, subject: &Subject) -> bool {
    modeled_doses_resolvable(model, subject)
}

/// Per-dose lagtime **values** for the event schedule (`τ_k = t_k + ALAG`), read from each
/// dose's own PK snapshot so a TV-covariate or `TIME`-dependent lag is honoured per dose,
/// and from its own compartment's slot (#3620) — production parity (the event walk builds
/// `dose_lagtimes` the same way, `DoseAttrMap::lagtime_for_dose`, unclamped). All-zero when
/// the model carries no lagtime, which is the schedule's no-lag fast path (#486).
fn dose_lagtime_values(
    model: &CompiledModel, subject: &Subject, dose_pk: &[crate::types::PkParams],
) -> Vec<f64> {
    if !model.has_lagtime() {
        return vec![0.0; dose_pk.len()];
    }
    let map = model.active_dose_attr_map();
    subject.doses.iter().zip(dose_pk).map(|(d, p)| map.lagtime_for_dose(d, &p.values)).collect()
}

/// Per-dose lagtime **duals** for the event walk (#486): `ALAG`'s `(θ, η)` jet at each dose's
/// snapshot, which turns the dose arrival into a moving boundary (see
/// `crate::sens::propagate::event_driven_sens_with_doses_g`). Empty when the model has no
/// lagtime — the walk then treats every arrival as a fixed break, exactly as before.
///
/// `slot_dual(dose_k, pk_slot)` is the same seeder `modeled_dose_inf_duals` takes, so both
/// read the identical per-dose snapshot.
fn dose_lag_duals<T: crate::sens::num::PkNum>(
    model: &CompiledModel, subject: &Subject, slot_dual: impl Fn(usize, usize) -> T,
) -> Vec<T> {
    if !model.has_lagtime() {
        return Vec::new();
    }
    let map = model.active_dose_attr_map();
    subject
        .doses
        .iter()
        .enumerate()
        .map(|(k, d)| map.lag_slot_for_dose(d).map_or(T::from_f64(0.0), |s| slot_dual(k, s)))
        .collect()
}

/// Per-dose infusion duals `(rate, window)` for the event walk
/// (`crate::sens::propagate::event_driven_sens_with_doses_g`, #486): `Some` for a
/// modeled `RATE=-1/-2` dose, and under bioavailability for every infusion; `None`
/// otherwise (an empty vector when no dose needs one). The rate's jet feeds the injected
/// magnitude and the window's makes the infusion **end** a moving boundary. Under
/// bioavailability the dose-time `F` is applied exactly as `resolve_eff_doses` applies
/// it to the f64 window (#419): a rate-defined window stretches to `F·dur`, a
/// duration-defined rate scales by `F`; the walk injects the rate as-is. `slot_dual(dose_k, pk_slot)` supplies the seeded dual of the `D`/`R` PK
/// slot at dose `k`'s snapshot (`Dual2<M>` outer, `Dual2<N>` inner). A transient
/// non-positive `D`/`R` is clamped to its floor, mirroring the f64
/// `DoseEvent::resolve_rate`.
fn modeled_dose_inf_duals<T: crate::sens::num::PkNum>(
    model: &CompiledModel, subject: &Subject, slot_dual: impl Fn(usize, usize) -> T,
) -> Vec<Option<(T, T)>> {
    let bio = f_shapes_infusions(model, subject);
    if subject.all_doses_fixed() && !bio {
        return Vec::new();
    }
    let attr_map = model.active_dose_attr_map();
    subject
        .doses
        .iter()
        .enumerate()
        .map(|(k, d)| {
            let amt = T::from_f64(d.amt);
            // The infusion's bare `(rate, window)`: from its modeled `D`/`R` slot, or the
            // record's own values.
            let (rate, dur) = match crate::sens::ode_provider::modeled_slot_for(attr_map, d) {
                Some((crate::types::RateMode::ModeledDuration, slot)) => {
                    let dur = clamp_dual_floor(
                        slot_dual(k, slot),
                        crate::types::DoseEvent::DURATION_FLOOR,
                    );
                    (amt / dur, dur)
                }
                Some((crate::types::RateMode::ModeledRate, slot)) => {
                    let rate =
                        clamp_dual_floor(slot_dual(k, slot), crate::types::DoseEvent::RATE_FLOOR);
                    (rate, amt / rate)
                }
                _ if bio && d.is_infusion() => (T::from_f64(d.rate), T::from_f64(d.duration)),
                _ => return None,
            };
            if !bio {
                return Some((rate, dur));
            }
            // `F` at the dose's time, applied as `resolve_eff_doses` applies it (#419): it
            // stretches a rate-defined window — a boundary moving with `F` — or scales a
            // duration-defined rate.
            let f = attr_map.f_slot(d.cmt_raw()).map_or(T::from_f64(1.0), |s| slot_dual(k, s));
            Some(match d.infusion_def {
                crate::types::InfusionDef::RateDefined => (rate, f * dur),
                crate::types::InfusionDef::DurationDefined => (f * rate, dur),
            })
        })
        .collect()
}

/// This thread's last walk schedule and the exact inputs it was built from.
struct ScheduleCacheEntry {
    key: Vec<u64>,
    schedule: std::rc::Rc<crate::pk::event_driven::EventSchedule>,
}

thread_local! {
    static SCHEDULE_CACHE: std::cell::RefCell<(Vec<u64>, Option<ScheduleCacheEntry>)> =
        const { std::cell::RefCell::new((Vec::new(), None)) };
}

/// `EventSchedule::for_subject(subject, pk_model, doses, lagtimes)`, reused while every
/// input it reads is bit-identical to the last build on this thread. The walk is recorded
/// many times per subject at the same doses and lags — each inner-loop iteration, the
/// outer gradient's passes, the covariance step — so rebuilding it each time is pure
/// allocation. The key is everything the build reads (the PK model, each effective dose's
/// timing and infusion fields, the lag times, and the observation, pk-only and reset
/// times), so a hit is exactly a rebuild's result; a mutated subject or a moved lag misses.
fn cached_event_schedule(
    subject: &Subject, pk_model: PkModel, doses: &[DoseEvent], lagtimes: &[f64],
) -> std::rc::Rc<crate::pk::event_driven::EventSchedule> {
    SCHEDULE_CACHE.with(|cell| {
        let (scratch, entry) = &mut *cell.borrow_mut();
        scratch.clear();
        scratch.push(pk_model as u64);
        scratch.push(doses.len() as u64);
        for d in doses {
            // Exactly the dose fields the schedule reads (its event times, and the
            // infusion rates of `active_rates_at` / `ss_residual_infusion_ends`); the
            // amount is not one of them — the walk reads it from `doses` directly. `rate`
            // is kept although no edit isolates it: a real rate change moves `duration`
            // too, and the walk revalidates the cached rates itself (`rates_valid_for`).
            // A cache key covers the full read set rather than the minimal one.
            scratch.extend([
                d.time.to_bits(),
                d.cmt_raw() as u64,
                d.rate.to_bits(),
                d.duration.to_bits(),
                u64::from(d.ss),
                d.ii.to_bits(),
                d.infusion_def as u64,
            ]);
        }
        for times in [
            lagtimes,
            subject.obs_times.as_slice(),
            subject.pk_only_times.as_slice(),
            subject.reset_times.as_slice(),
        ] {
            scratch.push(times.len() as u64);
            scratch.extend(times.iter().map(|t| t.to_bits()));
        }
        if let Some(e) = entry.as_ref().filter(|e| e.key == *scratch) {
            return e.schedule.clone();
        }
        let schedule = std::rc::Rc::new(crate::pk::event_driven::EventSchedule::for_subject(
            subject, pk_model, doses, lagtimes,
        ));
        *entry = Some(ScheduleCacheEntry { key: scratch.clone(), schedule: schedule.clone() });
        schedule
    })
}

/// The closed-form event walk's concentrations, over any number type: modeled
/// doses resolved to their windows, lag-shifted arrivals as moving boundaries, the walk
/// itself (`closed_form_sens_walk_g`) and the production clamp of the concentration at zero.
/// The `init(...)` impulses and the analytic Form C readout (#650) follow
/// ([`apply_closed_form_readout_g`]), as in production.
///
/// `dose_pk` are the per-dose f64 PK params (window resolution and lag values),
/// `pk_at_*` the per-event params as `T`, and `slot_dual(k, slot)` dose `k`'s PK slot as `T`
/// (modeled `D`/`R`, `ALAG`). `None` where the walk cannot serve the subject (coincident
/// moving breaks, or an absorption walk the closed form declines).
#[allow(clippy::too_many_arguments)]
pub fn closed_form_event_predictions<T: crate::sens::num::vm::VmNum>(
    model: &CompiledModel, subject: &Subject, dose_pk: &[crate::types::PkParams],
    pk_at_dose: &[crate::sens::propagate::PkDual<T>],
    pk_at_obs: &[crate::sens::propagate::PkDual<T>],
    pk_at_pk_only: &[crate::sens::propagate::PkDual<T>], slot_dual: &dyn Fn(usize, usize) -> T,
) -> Option<Vec<T>> {
    // Modeled-`RATE=-1/-2` doses (#486): resolve to concrete rate/duration for the
    // schedule's break times, and build the per-dose duals so the injected rate and
    // the moving infusion-end boundary carry their `(θ,η)` jets. The per-dose f64 PK
    // params are the caller's hoisted `pk_dose` (one `pk_param_fn` per dose per subject,
    // shared with the dual's value and every chunk). Fixed subjects borrow
    // `subject.doses` and pass no duals (identical to the pre-#486 path).
    let eff_doses = resolve_eff_doses(model, subject, |k| dose_pk[k]);
    // Lagtime on the event walk (#486): the schedule shifts each arrival to `t + ALAG`
    // (production parity) and the walk threads `∂ALAG` through the dual sub-interval
    // lengths, so the arrival is a moving boundary like a modeled infusion end.
    let dose_lagtimes = dose_lagtime_values(model, subject, dose_pk);
    // Breaks that land on one instant — with one another, or on a record — are crossed by the
    // walk itself (`propagate_bounds_g`), each at its own jet: no coincidence declines a point.
    let schedule = cached_event_schedule(subject, model.pk_model, &eff_doses, &dose_lagtimes);
    let dose_inf_dual = modeled_dose_inf_duals::<T>(model, subject, slot_dual);
    let dose_lag_dual = dose_lag_duals::<T>(model, subject, slot_dual);
    let conc = crate::pk::absorption_walk::closed_form_sens_walk_g::<T>(
        model.pk_model,
        subject,
        &schedule,
        &eff_doses,
        &dose_lag_dual,
        &dose_inf_dual,
        pk_at_dose,
        pk_at_obs,
        pk_at_pk_only,
        slot_dual,
    )?;

    // Clamp the concentration jet to ≥ 0 BEFORE any `init(...)` impulse or readout — production
    // clamps `conc.max(0.0)` and only then layers them on (the readout returned unclamped).
    Some(
        conc.into_iter()
            .map(|c| {
                if c.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
                    T::from_f64(0.0)
                } else {
                    c
                }
            })
            .collect(),
    )
}

/// Per observation the prediction and its exact `∂f/∂η` at `(θ, η)` (the stacked `[η, κ]`
/// under IOV), from one recording of the unified recorder
/// (`sens::ode_provider::adjoint`) — closed form, event walks, user ODEs, compartment-free
/// models alike — or `None` for a subject no recorder serves, and for an SDE model, whose
/// predictions are its filter's and read σ (#1285). FREM pseudo-observation rows carry their
/// exact `θ_i + η_e`.
pub fn subject_eta_grad(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<Vec<ObsGrad>> {
    crate::sens::ode_provider::adjoint::exact_obs_grads_in(model, subject, None, theta, None, eta)
}

/// `subject_eta_grad`'s `∂f/∂η` as a row-major `n_obs × n_eta` matrix.
pub fn subject_eta_jacobian(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<Vec<f64>> {
    Some(
        subject_eta_grad(model, subject, theta, eta)?.into_iter().flat_map(|o| o.df_deta).collect(),
    )
}

/// Value and first-order η-gradient of one observation (`subject_eta_grad`).
#[derive(Debug, Clone)]
pub struct ObsGrad {
    pub f: f64,
    /// `∂f/∂η_k`, length `n_eta`.
    pub df_deta: Vec<f64>,
}

/// The closed-form `init(...)` impulses over `T` (`pk::add_analytical_init_with`): each
/// `A₀ = amount(θ, η, p)` from its compiled program, decayed by the closed-form kernel from
/// the latest of the first record and the resets before each observation (`init_origin`),
/// added to `preds` — before any scaling, as production adds them. `amount_at(row)` is the
/// PK-slot vector at that origin's snapshot (`init_origin_inputs`), which the amount reads
/// and, unless `decay_at` is given, the decay kernel too; `decay_at(row, j)` is the one
/// observation `j` decays with from that origin (IOV: the origin's inputs under `j`'s
/// occasion κ). `None` when an init has no compiled amount program or a closure declines.
pub fn add_closed_form_init_g<T: crate::sens::num::vm::VmNum>(
    model: &CompiledModel, subject: &Subject, theta: &[T], eta: &[T],
    amount_at: &dyn Fn(Option<usize>) -> Option<Vec<T>>,
    decay_at: Option<&dyn Fn(Option<usize>, usize) -> Option<Vec<T>>>, preds: &mut [T],
) -> Option<()> {
    let slot = |p: &[T], s: usize| p.get(s).copied().unwrap_or(T::from_f64(0.0));
    let t_first = crate::ode::predictions::subject_integration_start(subject);
    let origins: Vec<(f64, Option<usize>)> =
        subject.obs_times.iter().map(|&t| init_origin(subject, t_first, t)).collect();
    // Each origin's slot vector, once: index 0 the first record, `1 + r` reset row `r`.
    let mut snaps: Vec<Option<Vec<T>>> = vec![None; subject.reset_times.len() + 1];
    for &(_, row) in &origins {
        let k = row.map_or(0, |r| r + 1);
        if snaps[k].is_none() {
            snaps[k] = Some(amount_at(row)?);
        }
    }
    // Under IOV, each observation's decay slots from its origin.
    let decays: Option<Vec<Vec<T>>> = match decay_at {
        Some(f) => Some(
            origins.iter().enumerate().map(|(j, &(_, row))| f(row, j)).collect::<Option<_>>()?,
        ),
        None => None,
    };
    // Per origin its amounts at its own snapshot, one per init. A zero one still carries
    // `∂A₀/∂(θ, η)`, which reaches `∂C` as `kernel · ∂A₀` (#527).
    let progs: Vec<_> =
        model.analytical_init.iter().map(|x| x.amount_deriv.as_ref()).collect::<Option<_>>()?;
    let laid: Vec<Vec<T>> = snaps
        .iter()
        .enumerate()
        .map(|(k, p)| {
            let Some(p) = p else { return Vec::new() };
            let (cov, _) = init_origin_inputs(subject, t_first, k.checked_sub(1));
            let amount = |prog: &&_| {
                let prog: &crate::parser::model_parser::ScaleDerivProgram = prog;
                let vars: Vec<T> = prog.var_to_pk_slot().iter().map(|&s| slot(p, s)).collect();
                prog.eval_scale_g(theta, eta, cov, &vars)
            };
            progs.iter().map(amount).collect()
        })
        .collect();
    let (mut at, mut reads) = (Vec::new(), Vec::new());
    for (j, (&t, &(origin, row))) in subject.obs_times.iter().zip(&origins).enumerate() {
        let k = row.map_or(0, |r| r + 1);
        let Some(amount) = snaps[k].as_deref().filter(|_| t >= origin) else { continue };
        let p: &[T] = decays.as_ref().map_or(amount, |d| d[j].as_slice());
        at.push(j);
        reads.push((
            k,
            t - origin,
            PkDual {
                cl: slot(p, PK_IDX_CL),
                v: slot(p, PK_IDX_V),
                q: slot(p, PK_IDX_Q),
                v2: slot(p, PK_IDX_V2),
                ka: slot(p, PK_IDX_KA),
                q3: slot(p, PK_IDX_Q3),
                v3: slot(p, PK_IDX_V3),
                f: T::from_f64(1.0),
            },
        ));
    }
    let cmts: Vec<usize> = model.analytical_init.iter().map(|x| x.cmt).collect();
    let c = crate::pk::init_concentrations_g(model.pk_model, &cmts, &laid, &reads);
    for (j, c) in at.into_iter().zip(c) {
        preds[j] = preds[j] + c;
    }
    Some(())
}

/// The closed-form engines' model-level scope, as the adjoint gradient's recorders see
/// it: a closed form the superposition and event walk implement, and no ODE; every Form C
/// readout is evaluated ([`apply_closed_form_readout_g`]).
/// Unlike the retired (pre-#2093) `analytical_supported` it carries none of the forward
/// provider's dispatch-width or slot limits.
pub fn closed_form_model_scope(model: &CompiledModel) -> bool {
    !model.is_algebraic()
        && model.ode_spec.is_none()
        && matches!(
            model.pk_model,
            PkModel::OneCptIv
                | PkModel::OneCptOral
                | PkModel::OneCptTransit
                | PkModel::OneCptIg
                | PkModel::TwoCptIv
                | PkModel::TwoCptOral
                | PkModel::TwoCptTransit
                | PkModel::TwoCptIg
                | PkModel::ThreeCptIv
                | PkModel::ThreeCptOral
        )
}

/// The closed-form static-superposition predictions at every observation over a
/// caller-seeded numeric type: `slot_dual(slot)` gives each PK slot's dual (or `None` for
/// a constant). The same kernels, clamp and readout as the f64 predictor, with no
/// `dp_deta` chain (scaling and LTBS follow in the adjoint's `closed_form_finish`). The adjoint
/// gradient (`sens::ode_provider::adjoint`) seeds the slots with η-tangents.
///
/// `None` outside that path's scope (event-driven walk, algebraic or ODE models,
/// resets with SS, unresolved modeled doses, rate-defined infusions under F, analytic
/// `init(...)` impulses). An expression `obs_scale` divisor is not applied here (the
/// adjoint divides by it as its own leaf). FREM pseudo-observation rows are
/// predicted here like any row; the adjoint's likelihood kernel replaces them.
pub fn analytic_static_predictions<T: crate::sens::num::vm::VmNum>(
    model: &CompiledModel, subject: &Subject, pk: &crate::types::PkParams,
    slot_dual: impl Fn(usize) -> Option<T>, theta: &[T], eta: &[T],
) -> Option<Vec<T>> {
    if model.is_algebraic()
        || model.ode_spec.is_some()
        || subject_routes_to_event_walk(model, subject)
    {
        return None;
    }
    // The superposition kernels take each dose's f64 window, so an `F` that stretches a
    // rate-defined one (#419) cannot move it: the caller routes those to the event walk.
    if !closed_form_model_scope(model)
        || model.n_kappa != 0
        || (subject.has_resets() && subject.doses.iter().any(|d| d.ss))
        || !subject.all_doses_fixed()
        || (model.has_bioavailability() && subject.has_rate_defined_infusion())
    {
        return None;
    }
    let flags = PkClassFlags::of(model.pk_model);
    let dual_of = |slot: usize, value: f64| slot_dual(slot).unwrap_or_else(|| T::from_f64(value));
    let seeded = SeededPkDuals::<T>::seed_with(pk, &dual_of).with_disposition(flags);
    // The clamped concentrations, then the analytic `init(...)` impulses on top, then the readout
    // (production's order).
    let mut conc: Vec<T> = crate::scratch::take_for(subject.obs_times.len());
    let floor = |t: f64| reset_floor_at(subject, t);
    if flags.superposes() {
        conc.extend(subject.obs_times.iter().map(|&t_obs| {
            T::chunk_mark();
            let fd = superpose_doses(&seeded, flags, subject, t_obs, floor(t_obs));
            // Mirror production's `conc.max(0.0)`.
            if fd.br_cmp_c(crate::sens::num::BranchCmp::Lt, 0.0) {
                T::from_f64(0.0)
            } else {
                fd
            }
        }));
    } else {
        let h = seeded.history(&subject.doses, seeded.disposition(flags));
        conc.extend(h.concentrations(subject.obs_times.iter().map(|&t| (t, floor(t)))));
    }
    if !model.analytical_init.is_empty() {
        // One snapshot for every origin: a subject whose reset rows carry their own
        // covariates or whose model reads `TIME` takes the event walk instead (the
        // adjoint's `record_cells`, `subject_routes_to_event_walk`), so here a reset row's
        // `$PK` inputs are the `t = 0` ones.
        let amount = |_: Option<usize>| {
            Some((0..pk.values.len()).map(|s| dual_of(s, pk.values[s])).collect())
        };
        add_closed_form_init_g(model, subject, theta, eta, &amount, None, &mut conc)?;
    }
    let Some(ar) = model.analytic_readout.as_ref() else {
        return Some(conc);
    };
    let depot = ar.references_depot().then(|| closed_form_depot_amounts_g(subject, pk, &dual_of));
    let ro_pk: [T; N_PK] =
        std::array::from_fn(|s| dual_of(s, pk.values.get(s).copied().unwrap_or(0.0)));
    apply_closed_form_readout_g(
        model,
        subject,
        conc,
        depot.as_deref(),
        &|_| std::borrow::Cow::Borrowed(&ro_pk),
        crate::sens::ode_provider::ReadoutLeaves { theta, eta },
    )
}

/// The analytic individual-parameter program, when it covers every slot the closed form
/// reads (the same gate the η-gradient path applies).
pub fn analytic_param_program(
    model: &CompiledModel,
) -> Option<&crate::parser::model_parser::IndivParamProgram> {
    model
        .indiv_param_partials
        .indiv_param_program
        .as_ref()
        .filter(|prog| prog_covers_required_pk_slots(model, prog))
}

/// True when an **oral** model carries an **infusion** dose (RATE>0 into the
/// depot/central, or a modeled-duration `D{cmt}`). Such subjects switch the
/// compartment dynamics that dose superposition can't express — the depot
/// zero-order forced response (#400) and the depot-bypass central infusion (#350)
/// — so the derivative path routes them through the state-propagating event walk
/// (whose oral propagators now carry `rate_central`/`rate_depot`), exactly as
/// production's `compute_predictions` routes oral-depot infusion to the
/// event-driven path (`subject_routes_to_event_walk`).
pub fn subject_has_oral_infusion(model: &CompiledModel, subject: &Subject) -> bool {
    matches!(model.pk_model, PkModel::OneCptOral | PkModel::TwoCptOral | PkModel::ThreeCptOral)
        && subject.doses.iter().any(|d| d.is_infusion())
}

/// Whether the event walk, not the static closed form, predicts this subject: the one predicate
/// for the native predictor and for the recordings, so that a plan's value is the native one's
/// bits.
pub fn closed_form_walks(model: &CompiledModel, subject: &Subject) -> bool {
    subject_routes_to_event_walk(model, subject)
        || crate::pk::event_driven::supports_event_driven(model.pk_model)
            && (super::ode_provider::adjoint::closed_form_reshapes_f_window(model, subject)
                || super::ode_provider::adjoint::closed_form_init_reseeds_per_row(model, subject))
}

/// Whether a recording of this closed-form subject carries a moving infusion end without a break
/// (`propagate::walked_ends`), so that its plan outlives the end's moves. The native walk breaks
/// there: the two add the same flows over other intervals, a few ulp apart.
pub fn closed_form_walks_ends(model: &CompiledModel, subject: &Subject) -> bool {
    !model.has_lagtime()
        && (!subject.all_doses_fixed() || f_shapes_infusions(model, subject))
        && super::propagate::may_walk_ends(subject)
        && (closed_form_walks(model, subject)
            || crate::pk::absorption_walk::walk_eligible(model, subject))
}

/// True when a subject must be served by the event-driven per-event walk rather than
/// dose superposition: it carries **time-varying covariates**, an **oral infusion**
/// (#350/#400 forced responses), or the model reads the **`TIME` built-in** in a
/// structural parameter — all of which make the PK parameters per-event dynamic. Single
/// source of truth so the adjoint recorder (`sens::ode_provider::adjoint`), the inner EBE
/// gradient (`inner_optimizer::analytic_inner_grad_supported`),
/// and the two TV-walk triggers cannot drift to different routing decisions (#637 round-2
/// review #3).
pub fn subject_routes_to_event_walk(model: &CompiledModel, subject: &Subject) -> bool {
    // Only models the event-driven walk can state-propagate take that route — mirror production's
    // `compute_predictions_with_tv`, which gates the event-driven predictor on
    // `supports_event_driven` and otherwise falls to the t=0 static superposition.
    // `one_cpt_transit` is analytical (core-supported) but NOT walk-supported: its continuous-`N`
    // Gamma absorption is a closed-form convolution, not a finite linear state
    // (`propagate::walk_supports` / `event_driven::supports_event_driven` both omit it). Routing a
    // transit subject here would hit the walk's unsupported-model early-return, which yields
    // all-ZERO predictions and sensitivities (a zero `Vec`, not an error). Declining here keeps
    // transit on the dose-superposition analytic path (`analytic_static_predictions`), whose t=0
    // snapshot reproduces production's transit prediction exactly — so a transit subject with
    // time-varying covariates / a `TIME` switch stays analytic (matching production), rather than
    // silently zeroing or dropping to FD.
    //
    // Since #1560 a transit/IG subject whose closed form cannot serve it only because of
    // time-varying covariates or IOV *does* take the walk — its own absorption walk, which
    // `absorption_walk::closed_form_sens_walk_g` dispatches to. The same structural test
    // the value path applies; a subject whose pairs leave the tilting domain never gets
    // here, since `effective_model_for_eval` has already sent it to the twin.
    if crate::pk::absorption_walk::walk_eligible(model, subject) {
        return crate::pk::subject_feeds_analytical_pk(model, subject);
    }
    if !crate::pk::event_driven::supports_event_driven(model.pk_model) {
        return false;
    }
    // #905: mirror the value path's declination. A subject with no Gaussian
    // observation on an analytical model feeds the predictor nothing, so
    // `compute_predictions_with_tv_*` returns NaN without walking. The gradient must
    // follow — otherwise FOCE/FOCEI would enter the event-driven walk (and its `sens`
    // twin, `propagate::active_rates_g` and the bolus `cmt_idx` guard, both of which
    // `panic!` on the very unroutable dose the value path just skipped). The Gaussian
    // gradient of a subject with no Gaussian obs is an empty sum, so declining the
    // walk loses nothing. Keyed on the primary `ode_spec`, matching the value gate.
    if model.ode_spec.is_none() && !crate::pk::subject_feeds_analytical_pk(model, subject) {
        return false;
    }
    subject.has_tv_covariates()
        || subject_has_oral_infusion(model, subject)
        // A dose the superposition dispatch cannot place — any bolus outside
        // compartment 1, any infusion outside central (#375). Production reroutes
        // exactly these subjects to the walk (`pk::compute_predictions*`), so the
        // gradient must follow or FOCE/FOCEI would differentiate a different
        // dosing history than it predicted. Same single source of truth.
        || crate::pk::dose_needs_event_walk(model.pk_model, subject)
        || crate::parser::model_parser::compiled_model_uses_time_builtin(model)
        // A modeled-`RATE=-1/-2` dose (`R{cmt}`/`D{cmt}`) resolves its rate/window
        // from PK params, so the infusion *end* is a moving boundary — the
        // event-driven walk carries it via the exact dual window length, which
        // dose superposition can't (#486). This is the closed-form twin of the ODE
        // `event_walk_scope`'s `has_modeled_dose` clause. An oral modeled infusion
        // is already covered by `subject_has_oral_infusion`; this adds the IV route.
        || !subject.all_doses_fixed()
        // **SS + EVID 3/4 reset** (#486). Dose *superposition* genuinely cannot express this
        // (an SS dose folds in an infinite periodic history that a mid-record reset truncates),
        // which is why the static path declines it — but the *walk* can: it equilibrates the SS
        // dose per event (`equilibrate_ss_g`) and zeros the state at each reset, and production
        // already computes exactly these subjects with the f64 instance of this same walk
        // (`pk::compute_predictions*` route on `subject.has_resets()`). So route them here and
        // let the dual walk mirror production, instead of falling to FD.
        || (subject.has_resets() && subject.doses.iter().any(|d| d.ss))
}

#[cfg(test)]
#[path = "provider_degenerate_tests.rs"]
mod degenerate_tests;
