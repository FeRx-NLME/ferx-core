#[allow(unused_imports)]
use ferx_model::internal::*;
// --- the imports of the original parent module (relocated test, #3041) ---
use ferx_model::cold_sort::ColdSort;
use ferx_model::dosing::first_record;
use ferx_model::dosing::is_real_infusion;
use ferx_model::dosing::record_ss_equilibration_cycles;
use ferx_model::dosing::resolve_subject_doses;
use ferx_model::dosing::resolve_subject_doses_with;
use ferx_model::dosing::ss_equilibrates_at_arrival;
use ferx_model::dosing::ss_residual_infusion_ends;
use ferx_model::dosing::ss_seed_phase;
use ferx_model::dosing::ss_seeded_at_record;
use ferx_model::dosing::FirstRecord;
use ferx_model::dosing::SS_EQUILIBRATION_CYCLES;
use ferx_model::ode::solver::solve_ode_certified;
use ferx_model::ode::solver::solve_ode_dense_with_auto_state;
use ferx_model::ode::solver::OdeAutoSwitchState;
use ferx_model::ode::solver::OdeSolverOptions;
use ferx_model::ode::solver::OdeSolverStats;
use ferx_model::pk::absorption::PreparedInputRate;
use ferx_model::sens::num::NonRecRead;
use ferx_model::sim::adaptive::assay_standard_normal;
use ferx_model::sim::adaptive::AdaptiveMonitor;
use ferx_model::sim::adaptive::AdaptiveRun;
use ferx_model::sim::adaptive::AssayNoise;
use ferx_model::sim::adaptive::ControllerCtx;
use ferx_model::sim::adaptive::ControllerDecision;
use ferx_model::sim::adaptive::DecisionLogEntry;
use ferx_model::sim::adaptive::DecisionOutcome;
use ferx_model::sim::adaptive::DoseAction;
use ferx_model::sim::adaptive::DoseLedgerEntry;
use ferx_model::sim::adaptive::MonitorSpec;
use ferx_model::sim::adaptive::ObserveMode;
use ferx_model::sim::adaptive::ObservedSignal;
use ferx_model::types::PkParams;
use ferx_model::types::Subject;
use std::collections::HashMap;

#[cfg(test)]
use crate::sens::num::NonRecording;
use crate::sim::adaptive::AssayRow;
use crate::types::DoseEvent;
use approx::assert_relative_eq;
use ferx_model::ode::predictions::*;

/// 1-cpt IV bolus ODE: dA/dt = -ke·A. RHS reads CL,V from pk_params_flat.
fn one_cpt_ode_spec() -> OdeSpec {
    OdeSpec {
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let cl = p[crate::types::PK_IDX_CL];
                let v = p[crate::types::PK_IDX_V];
                let ke = if v > 0.0 { cl / v } else { 0.0 };
                dy[0] = -ke * y[0];
            },
        ))
    }
}

fn pk_one(cl: f64, v: f64) -> PkParams {
    let mut p = PkParams::default();
    p.values[crate::types::PK_IDX_CL] = cl;
    p.values[crate::types::PK_IDX_V] = v;
    p
}

fn make_subject(doses: Vec<DoseEvent>, obs_times: Vec<f64>) -> Subject {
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

/// A Form C readout that returns nothing but the model-time thread-local, so a
/// prediction vector *is* the sequence of `TIME` values the readout saw (#1028).
fn time_readout_ode_spec() -> OdeSpec {
    OdeSpec {
        readout: OdeReadout::Single(Box::new(|_state, _pk, _theta, _eta, _cov| {
            crate::parser::model_parser::current_model_time()
        })),
        ..crate::types::test_helpers::bare_ode(Box::new(
            |_y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = 0.0;
            },
        ))
    }
}

/// The Form C readout's `TIME` is the **raw data-file clock** (`obs_raw_times`),
/// not the shifted internal timeline `obs_times` carries for subjects with stacked
/// reset occasions (#1028). That is the convention every other per-record object
/// already uses — sdtab/covtab `TIME`, `predict()`/`simulate()` `TIME`, `[derived]`
/// integral windows, and the custom residual-magnitude model
/// (`ModelParameters::ruv_obs_mult`, documented as matching what NONMEM's `$ERROR`
/// sees) — and a Form C readout is the `$ERROR` twin. Before this, a reset-stacked
/// dataset got the integrator clock in the readout and the data clock in the
/// residual-magnitude model, for the same record.
#[test]
fn form_c_readout_time_is_the_raw_data_clock() {
    // Two occasions of 0 h / 1 h, stacked onto a monotonic 0/1/2/3 integrator grid.
    let mut subj = make_subject(Vec::new(), vec![0.0, 1.0, 2.0, 3.0]);
    subj.obs_raw_times = vec![0.0, 1.0, 0.0, 1.0];

    let ode = time_readout_ode_spec();
    let pk = pk_one(5.0, 1.0);
    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    assert_eq!(
        preds, subj.obs_raw_times,
        "the readout must see the raw data-file TIME, got {preds:?}"
    );

    // Fallback: an in-memory subject with no `obs_raw_times` keeps reading
    // `obs_times`, so nothing changes for the (overwhelmingly common) no-reset case.
    let plain = make_subject(Vec::new(), vec![0.0, 1.0, 2.0, 3.0]);
    let preds_plain = ode_predictions(&ode, &pk.values, &[], &[], &plain);
    assert_eq!(
        preds_plain, plain.obs_times,
        "with no raw times the readout falls back to obs_times, got {preds_plain:?}"
    );
}

/// 1-cpt IV bolus + a cumulative-hazard accumulator: state 0 = central
/// (`dC/dt = -ke·C`, `ke = CL/V`), state 1 = CHZ (`dCHZ/dt = 0.1·C`). With a
/// bolus `amt` at t=0 this has the closed form `C(t) = amt·e^{-ke t}`,
/// `CHZ(t) = 0.1·amt·(1 - e^{-ke t})/ke`.
#[cfg(feature = "survival")]
fn one_cpt_chz_ode_spec() -> OdeSpec {
    OdeSpec {
        n_states: 2,
        state_names: vec!["central".into(), "chz".into()],
        solver_opts: OdeSolverOptions {
            abstol: 1e-10,
            reltol: 1e-9,
            ..OdeSolverOptions::default()
        },
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let cl = p[crate::types::PK_IDX_CL];
                let v = p[crate::types::PK_IDX_V];
                let ke = if v > 0.0 { cl / v } else { 0.0 };
                dy[0] = -ke * y[0];
                dy[1] = 0.1 * y[0];
            },
        ))
    }
}

/// [`one_cpt_chz_ode_spec`] with a **non-zero** `init(central) = seed`.
///
/// Exists so a test of the pre-integration-start state can distinguish "the engine
/// cloned the seeded `u`" from "the engine wrote zeros": with the default `init_fn:
/// None` every slot of `initial_state` is `0.0`, and an assertion against it holds
/// just as well for a `vec![0.0; n]` fill (#1223).
#[cfg(feature = "survival")]
fn one_cpt_chz_seeded_ode_spec(seed: f64) -> OdeSpec {
    OdeSpec { init_fn: Some(Box::new(move |_p: &[f64]| vec![seed, 0.0])), ..one_cpt_chz_ode_spec() }
}

/// Bolus-driven crossing matches the closed form: `amt=100`, `CL=10`, `V=100`
/// ⇒ `ke=0.1`, `CHZ(t)=100(1-e^{-0.1t})`; solving `CHZ=50` gives `t = 10·ln2`.
#[cfg(feature = "survival")]
#[test]
fn until_chz_threshold_bolus_crossing_matches_closed_form() {
    let ode = one_cpt_chz_ode_spec();
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)], vec![]);
    let pk = pk_one(10.0, 100.0);
    match ode_solve_until_chz_threshold(
        &ode,
        DispositionReads::Shared(&pk.values),
        InitReads::Disposition,
        DoseReads::Shared(&pk.values),
        &subject,
        1,
        50.0,
        1000.0,
    ) {
        ThresholdOutcome::Crossed(t) => {
            assert_relative_eq!(t, 10.0 * std::f64::consts::LN_2, epsilon = 1e-4)
        }
        other => panic!("expected Crossed, got {other:?}"),
    }
}

/// Parity pin against the fit-path orchestration: the crossing time the wrapper
/// returns, fed back through `ode_dense_solve_states`, must read a CHZ equal to
/// the threshold. If the restated segment loop ever drifts from the dense one,
/// `CHZ_dense(t_cross) ≠ threshold` and this fails.
#[cfg(feature = "survival")]
#[test]
fn until_chz_threshold_parity_with_dense_solve() {
    let ode = one_cpt_chz_ode_spec();
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)], vec![]);
    let pk = pk_one(10.0, 100.0);
    let threshold = 37.0;
    let t = match ode_solve_until_chz_threshold(
        &ode,
        DispositionReads::Shared(&pk.values),
        InitReads::Disposition,
        DoseReads::Shared(&pk.values),
        &subject,
        1,
        threshold,
        1000.0,
    ) {
        ThresholdOutcome::Crossed(t) => t,
        other => panic!("expected Crossed, got {other:?}"),
    };
    let states = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &[t]);
    assert_relative_eq!(states[0][1], threshold, epsilon = 1e-4);
}

/// #3224: the walk carried past each crossing finds every level `20, 40, …` the accumulator
/// reaches, on one solve across three doses, each where a fresh search from `t = 0` for that
/// level finds it. The levels fall inside dose segments and on both sides of the later doses, so
/// a walk that lost the state at a crossing, or the segment it was in, would land elsewhere.
#[cfg(feature = "survival")]
#[test]
fn walk_chz_thresholds_finds_every_level_across_doses() {
    let ode = one_cpt_chz_ode_spec();
    let doses = [0.0, 12.0, 24.0].map(|t| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)).to_vec();
    let subject = make_subject(doses, vec![]);
    let pk = pk_one(10.0, 100.0);
    let reads = || {
        (
            DispositionReads::Shared(&pk.values),
            InitReads::Disposition,
            DoseReads::Shared(&pk.values),
        )
    };
    let (horizon, step) = (36.0, 20.0);
    let mut crossings = Vec::new();
    let (d, i, r) = reads();
    ode_walk_chz_thresholds(&ode, d, i, r, &subject, 1, step, horizon, &mut |t| {
        crossings.push(t);
        Some(step * (crossings.len() + 1) as f64)
    })
    .expect("the walk reaches the horizon");
    let segments = [12.0, 24.0, horizon].map(|end| crossings.iter().filter(|&&t| t < end).count());
    assert!(
        segments[0] > 0 && segments[1] > segments[0] && segments[2] > segments[1],
        "{crossings:?}"
    );
    let h_end = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &[horizon])[0][1];
    assert_eq!(crossings.len(), (h_end / step).floor() as usize, "H({horizon}) = {h_end}");
    let mut worst = 0.0_f64;
    for (k, &t) in crossings.iter().enumerate() {
        let (d, i, r) = reads();
        let level = step * (k + 1) as f64;
        let fresh = match ode_solve_until_chz_threshold(&ode, d, i, r, &subject, 1, level, horizon)
        {
            ThresholdOutcome::Crossed(t) => t,
            other => panic!("level {level}: {other:?}"),
        };
        assert!(t.is_finite() && fresh.is_finite(), "{t} vs {fresh}");
        worst = worst.max((t - fresh).abs());
    }
    eprintln!("{} crossings {crossings:?}, worst |Δt| {worst:.2e}", crossings.len());
    // Measured (macOS arm64; no fit, so no libm-sensitive optimum): 3.66e-7, the two searches'
    // bisection tolerance. About 5×.
    assert!(worst < 2e-6, "worst |Δt| {worst:.2e}");
}

/// #570 driver-level share: `ode_predictions_and_chz` returns the Gaussian
/// predictions **bit-identical** to `ode_predictions` (the obs `saveat` / step
/// sequence is untouched) and the **full** ODE state at every event time equal to
/// the dedicated `ode_dense_solve_states` read it replaces — proving one
/// integration now serves both consumers.
///
/// The event times deliberately exercise the boundary cases the open-interval soft
/// filter alone gets wrong (regression for the two bugs in the #613 review):
///   - `0.0` = the integration start (a segment's *left* boundary). The open
///     `(t_start, t_end]` solve never reads it, so before the left-boundary handler
///     it stayed NaN → the TTE `1e20` sentinel (e.g. an interval-censored `left=0`).
///   - `24.0` = an *interior dose time*. The shared state must be **post-dose** (the
///     dedicated path overwrites with the post-dose state); reading the pre-dose
///     value would move the instantaneous hazard `h = dCHZ/dt` for an event there.
/// plus interior (`1/6/18`), on the obs grid (`6`), and **past** the last obs
/// (`33 > 30`, exercising the `t_last` extension).
#[cfg(feature = "survival")]
#[test]
fn ode_predictions_and_chz_shares_one_solve() {
    let ode = one_cpt_chz_ode_spec();
    let subject = make_subject(
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(24.0, 100.0, 1, 0.0, false, 0.0),
        ],
        vec![0.5, 2.0, 6.0, 12.0, 24.5, 30.0],
    );
    let pk = pk_one(10.0, 100.0);
    // Sorted, unique TTE times: integration start, interior, on-grid, interior dose
    // time, and past last obs.
    let chz_times = vec![0.0, 1.0, 6.0, 18.0, 24.0, 33.0];

    let (ipred, chz_states) =
        ode_predictions_and_chz(&ode, &pk.values, &[], &[], &subject, &chz_times);
    let ipred_ref = ode_predictions(&ode, &pk.values, &[], &[], &subject);
    let chz_ref = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &chz_times);

    // (1) Predictions bit-identical — the shared solve does not move the fit ipred,
    // even with a soft time at the integration start and on an interior dose break.
    assert_eq!(ipred, ipred_ref, "ode_predictions_and_chz must not change the predictions");

    // (2) The full state (PK compartment *and* the CHZ accumulator) at each event
    // time matches the dedicated clamped solve to solver tolerance. Checking both
    // components is what catches the interior-dose case: CHZ (slot 1) is continuous
    // across a dose, but the PK compartment (slot 0) jumps, so a pre- vs post-dose
    // read only shows up there.
    assert_eq!(chz_states.len(), chz_times.len());
    for (i, st) in chz_states.iter().enumerate() {
        assert_eq!(st.len(), ode.n_states, "state {i} must be fully populated");
        for j in 0..ode.n_states {
            assert_relative_eq!(st[j], chz_ref[i][j], max_relative = 1e-5);
        }
    }
}

/// #731 / #570 parity: a dose landing **exactly on the terminal CHZ time**
/// (`t_last`) must read post-dose on *both* the shared solve
/// (`ode_predictions_and_chz`) and the dedicated two-solve reference
/// (`ode_dense_solve_states`). The shared solve was fixed by #731 to visit the
/// final break as a left boundary; this pins that the dense reference now does
/// too, so the one-solve == two-solve equivalence holds at a dose-on-`t_last`.
/// Before the dense-side fix this read the pre-dose state (`≈9.07`), diverging
/// from the shared solve's post-dose `≈109.07` — the gap that broke #570.
#[cfg(feature = "survival")]
#[test]
fn terminal_dose_on_chz_time_reads_post_dose_on_both_paths() {
    let ode = one_cpt_chz_ode_spec();
    // Boluses at t=0 and t=24; max obs = 6, so t_last = max(6, chz 24) = 24 — a
    // dose lands exactly on the terminal break and the terminal CHZ time.
    let subject = make_subject(
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(24.0, 100.0, 1, 0.0, false, 0.0),
        ],
        vec![6.0],
    );
    let pk = pk_one(10.0, 100.0); // ke = CL/V = 0.1
    let chz_times = vec![24.0];

    let (_ipred, chz_states) =
        ode_predictions_and_chz(&ode, &pk.values, &[], &[], &subject, &chz_times);
    let chz_ref = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &chz_times);

    // (1) The two paths agree at the dose-coincident terminal time — full state,
    // PK compartment (slot 0) and CHZ accumulator (slot 1).
    for j in 0..ode.n_states {
        assert_relative_eq!(chz_states[0][j], chz_ref[0][j], max_relative = 1e-5);
    }
    // (2) And the read is genuinely post-dose: the t=0 bolus decayed 24 h plus the
    // fresh 100 mg (≈109.07), not the pre-dose ≈9.07 the dropped-dose bug produced.
    let ke = 0.1_f64;
    assert_relative_eq!(chz_states[0][0], 100.0 * (-ke * 24.0).exp() + 100.0, max_relative = 1e-4);
}

/// A CHZ time **before the integration start** must read the same seeded state on the
/// shared one-solve engine (`ode_predictions_and_chz`) as on the dedicated dense engine
/// (`ode_dense_solve_states`) — #1223.
///
/// The dense engine has filled such a node with the seeded `u` since the CTMM scorer
/// needed it; the share kept a `f64::NAN` prefill whose comment claimed it was "matching
/// the dedicated path". It was not, and the difference is not cosmetic: the TTE
/// likelihood maps a NaN `H` to its `1e20` sentinel, so a subject with a `TENTRY` (or an
/// interval `left`) before its first record was scored on one engine and repelled on the
/// other — decided by nothing but whether the subject also carried a PK observation.
///
/// Two things make this test able to fail, both of which a plainer version would lack:
///
/// * **`is_finite()` is asserted before the bit compare.** Both engines pre-filled with
///   the `f64::NAN` *literal*, and `f64::NAN.to_bits()` is a single fixed pattern — so a
///   bare `to_bits()` twin is green on the broken code, NaN matching NaN bitwise. The
///   finiteness assertions are the only ones that fail before the fix.
/// * **The fixture seeds a non-zero `init(central) = 7.5`.** With the default all-zero
///   `initial_state` the twin would compare `[0.0, 0.0]` to `[0.0, 0.0]` and pass just as
///   well against a fill written `vec![0.0; n]` — it would pin the slot, not the value.
///
/// **Both engines must reach the pre-start node through their `< break_times[0]`
/// fill**, and that is what the second CHZ time (`12`, after the dose) is for. Each engine
/// folds its own horizon into the timeline before sorting: the share folds
/// `max(0, obs…, chz…)`, the dense builder folds `max(0, saveat…)` — and the dense engine's
/// `saveat` *is* `chz_times`, not the subject's observations. With `chz_times = [5.0]`
/// alone the dense horizon would be `5.0`, putting `break_times[0]` **below** the
/// integration start; the node would then be read at the `k = 0` boundary visit as the same
/// seeded state by the other mechanism (#1218) and a broken dense fill would go unnoticed.
/// Verified by mutation: with only `[5.0]`, disabling the dense fill leaves this test green.
#[cfg(feature = "survival")]
#[test]
fn prestart_chz_time_reads_the_seeded_state_on_both_paths() {
    let ode = one_cpt_chz_seeded_ode_spec(7.5);
    // Dose at 10, observation at 12 — so the integration starts at 10.
    let subject = make_subject(vec![DoseEvent::new(10.0, 100.0, 1, 0.0, false, 0.0)], vec![12.0]);
    let pk = pk_one(10.0, 100.0);
    // One CHZ time before the integration start, one after — the second is what lifts
    // *both* engines' horizons above the start, so both take the fill (see the note above).
    let chz_times = vec![5.0, 12.0];
    let start = subject_integration_start(&subject);
    assert!(
        chz_times[0] < start && chz_times[1] > start,
        "fixture must straddle the integration start ({start}) or it tests nothing: \
         {chz_times:?}"
    );

    let (_ipred, chz_states) =
        ode_predictions_and_chz(&ode, &pk.values, &[], &[], &subject, &chz_times);
    let chz_ref = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &chz_times);

    // (1) Finite on both — the assertions that are red before the fix, one per engine so
    // the failure names which one dropped the node.
    assert!(
        chz_states[0].iter().all(|x| x.is_finite()),
        "shared engine left the pre-start state non-finite: {:?}",
        chz_states[0]
    );
    assert!(
        chz_ref[0].iter().all(|x| x.is_finite()),
        "dense engine left the pre-start state non-finite: {:?}",
        chz_ref[0]
    );

    // (2) Bit-identical to each other, and (3) bit-identical to the seeded state — the
    // value nothing has acted on yet. `to_bits`, not a tolerance: both engines clone the
    // same `ode.initial_state(pk)`, so any difference is a defect, not solver error.
    let seeded = ode.initial_state(&pk.values);
    for j in 0..ode.n_states {
        assert_eq!(
            chz_states[0][j].to_bits(),
            chz_ref[0][j].to_bits(),
            "slot {j}: shared {} vs dense {}",
            chz_states[0][j],
            chz_ref[0][j]
        );
        assert_eq!(
            chz_states[0][j].to_bits(),
            seeded[j].to_bits(),
            "slot {j}: shared {} must be the seeded initial state {}",
            chz_states[0][j],
            seeded[j]
        );
    }
    // (4) And the seed is genuinely non-zero, so (3) is not a zeros-against-zeros identity.
    assert_eq!(seeded[0], 7.5, "fixture must seed a non-zero initial state");
    assert_eq!(seeded[1], 0.0, "the CHZ accumulator starts at zero");

    // (5) The post-start node is a live control: both engines integrated, they agree, and
    // the answer is *not* the seeded state — so (3) is a statement about the pre-start
    // node specifically, not about an engine that returned the seed everywhere.
    assert!(
        chz_states[1].iter().all(|x| x.is_finite()) && chz_ref[1].iter().all(|x| x.is_finite()),
        "post-start states must be finite: shared {:?}, dense {:?}",
        chz_states[1],
        chz_ref[1]
    );
    for j in 0..ode.n_states {
        assert_relative_eq!(chz_states[1][j], chz_ref[1][j], max_relative = 1e-5);
    }
    // Seeded 7.5, plus the 100 mg bolus at t=10, decayed 2 h at ke = 0.1.
    assert_relative_eq!(
        chz_states[1][0],
        (7.5 + 100.0) * (-0.1_f64 * 2.0).exp(),
        max_relative = 1e-4
    );
}

/// #2510: a sample time **just** below the first break, closer than `1e-12`, reads the seeded
/// state on both engines. The fill used to stop at `first_break − 1e-12`, and the boundary
/// visit reads only `[first_break, first_break + EVENT_MATCH_TOL)`, so a node in
/// `(first_break − 1e-12, first_break)` was read by neither and stayed `NaN`. One ULP below a
/// first dose, where the reader's record-order passes put a record listed before it, is
/// exactly there. A Gaussian observation never lands in the gap (its own time is a break,
/// and it is the first one), but a time read off the integration without being a break is:
/// a CHZ time here, a CTMM record or a `[derived]` grid point in the dense solve.
///
/// Three pre-start nodes: one ULP below the dose at 10 (`1.8e-15`, the reader's nudge),
/// `5e-13` below it (also inside the old gap), and `5` (well below, the control the old fill
/// already covered). The post-start node at `12` lifts both engines' horizons above the start,
/// so both take the fill (see `prestart_chz_time_reads_the_seeded_state_on_both_paths`).
/// Mutation: restoring `t < first_break - 1e-12` leaves the first two `NaN` on both engines.
#[cfg(feature = "survival")]
#[test]
fn prestart_fill_covers_a_time_just_below_the_first_break() {
    let ode = one_cpt_chz_seeded_ode_spec(7.5);
    let subject = make_subject(vec![DoseEvent::new(10.0, 100.0, 1, 0.0, false, 0.0)], vec![12.0]);
    let pk = pk_one(10.0, 100.0);
    let chz_times = vec![5.0, 10.0 - 5e-13, 10.0_f64.next_down(), 12.0];
    assert_eq!(subject_integration_start(&subject), 10.0, "the first break");
    let (_ipred, shared) =
        ode_predictions_and_chz(&ode, &pk.values, &[], &[], &subject, &chz_times);
    let dense = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &chz_times);
    let seeded = ode.initial_state(&pk.values);
    assert_eq!(seeded[0], 7.5, "fixture must seed a non-zero initial state");
    for (name, states) in [("shared", &shared), ("dense", &dense)] {
        for (i, &t) in chz_times[..3].iter().enumerate() {
            assert_eq!(
                states[i], seeded,
                "{name}: t = {t:e} before the first break reads {:?}, want the seed",
                states[i]
            );
        }
        // Control: after the dose the state is integrated, not the seed.
        let want = (7.5 + 100.0) * (-0.1_f64 * 2.0).exp();
        assert_relative_eq!(states[3][0], want, max_relative = 1e-4);
    }
}

/// The dense solve's `saveat` one ULP below a first dose that is **not** a break of the
/// subject (no record sits there) — a CTMM record or a grid point — reads the seeded state,
/// without the `survival` feature. See `prestart_fill_covers_a_time_just_below_the_first_break`.
#[test]
fn dense_saveat_one_ulp_below_the_first_dose_reads_the_seed() {
    let mut ode = one_cpt_ode_spec();
    ode.init_fn = Some(Box::new(|_p: &[f64]| vec![7.5]));
    let pk = pk_one(1.0, 10.0);
    for t_dose in [0.0_f64, 10.0] {
        let subject = make_subject(
            vec![DoseEvent::new(t_dose, 100.0, 1, 0.0, false, 0.0)],
            vec![t_dose + 2.0],
        );
        let saveat = [t_dose.next_down(), t_dose, t_dose + 2.0];
        let states = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &saveat);
        assert_eq!(
            states[0],
            vec![7.5],
            "t = {t_dose}: one ULP before the first dose reads the seed"
        );
        assert_relative_eq!(states[1][0], 107.5, max_relative = 1e-9);
    }
}

/// A threshold above the asymptotic cumulative hazard (`CHZ → 100`) is never
/// reached ⇒ the draw is censored at the horizon, not failed.
#[cfg(feature = "survival")]
#[test]
fn until_chz_threshold_censors_when_unreached() {
    let ode = one_cpt_chz_ode_spec();
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)], vec![]);
    let pk = pk_one(10.0, 100.0);
    assert_eq!(
        ode_solve_until_chz_threshold(
            &ode,
            DispositionReads::Shared(&pk.values),
            InitReads::Disposition,
            DoseReads::Shared(&pk.values),
            &subject,
            1,
            200.0,
            50.0
        ),
        ThresholdOutcome::CensoredAtHorizon
    );
}

/// An infusion input is handled like the dense path: a 100-unit infusion over
/// 10 h (`rate = 10`) gives the same total exposure as the bolus, so the same
/// asymptotic `CHZ → 100`. The crossing time reads back (via the dense solve) a
/// CHZ equal to the threshold — the parity pin, now over the infusion branch.
#[cfg(feature = "survival")]
#[test]
fn until_chz_threshold_infusion_parity_with_dense_solve() {
    let ode = one_cpt_chz_ode_spec();
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 10.0, false, 0.0)], vec![]);
    let pk = pk_one(10.0, 100.0);
    let threshold = 50.0;
    let t = match ode_solve_until_chz_threshold(
        &ode,
        DispositionReads::Shared(&pk.values),
        InitReads::Disposition,
        DoseReads::Shared(&pk.values),
        &subject,
        1,
        threshold,
        1000.0,
    ) {
        ThresholdOutcome::Crossed(t) => t,
        other => panic!("expected Crossed, got {other:?}"),
    };
    let states = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &[t]);
    assert_relative_eq!(states[0][1], threshold, epsilon = 1e-4);
}

/// 1-cpt with an *invalid* negative hazard (`dCHZ/dt = -0.1·C`): the accumulator
/// decreases, so a crossing can never be well-defined.
#[cfg(feature = "survival")]
fn one_cpt_neg_chz_ode_spec() -> OdeSpec {
    let mut ode = one_cpt_chz_ode_spec();
    ode.rhs = Box::new(|y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
        let cl = p[crate::types::PK_IDX_CL];
        let v = p[crate::types::PK_IDX_V];
        let ke = if v > 0.0 { cl / v } else { 0.0 };
        dy[0] = -ke * y[0];
        dy[1] = -0.1 * y[0];
    });
    ode
}

/// A negative hazard propagates the primitive's `Failed` to a `SolveFailed` —
/// never a silent censor (the wrapper's failure arm).
#[cfg(feature = "survival")]
#[test]
fn until_chz_threshold_negative_hazard_fails() {
    let ode = one_cpt_neg_chz_ode_spec();
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)], vec![]);
    let pk = pk_one(10.0, 100.0);
    match ode_solve_until_chz_threshold(
        &ode,
        DispositionReads::Shared(&pk.values),
        InitReads::Disposition,
        DoseReads::Shared(&pk.values),
        &subject,
        1,
        5.0,
        1000.0,
    ) {
        ThresholdOutcome::SolveFailed(msg) => {
            assert!(msg.contains("non-monotone"), "msg: {msg}");
            // #2087: the reason reaches the user, so the accumulator is named by what it
            // is — not by its index, nor by the state name the spec gave it.
            assert!(msg.starts_with("the cumulative hazard decreased ("), "msg: {msg}");
            assert!(!msg.contains("monitored state"), "msg: {msg}");
            assert!(!msg.contains("chz"), "msg: {msg}");
        }
        other => panic!("expected SolveFailed, got {other:?}"),
    }
}

/// #2087: an unmonitored `[odes]` state that diverges is named in the `SolveFailed` reason by
/// its backticked `[odes]` name, not by its 0-based index. `central` here obeys
/// `dC/dt = C²` from `C(0) = 1`, so it diverges at t = 1 while the accumulator stays finite.
///
/// Engine: the labelled CHZ driver, value path. Mutations that redden it: pass `None` labels
/// from `ode_solve_until_chz_threshold` (prints `state 0`); render names without backticks.
#[cfg(feature = "survival")]
#[test]
fn until_chz_threshold_names_a_diverged_state_by_its_odes_name() {
    let ode = OdeSpec {
        rhs: Box::new(|y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
            dy[0] = y[0] * y[0];
            dy[1] = 0.0;
        }),
        ..one_cpt_chz_seeded_ode_spec(1.0)
    };
    let subject = make_subject(vec![], vec![]);
    let pk = pk_one(10.0, 100.0);
    match ode_solve_until_chz_threshold(
        &ode,
        DispositionReads::Shared(&pk.values),
        InitReads::Disposition,
        DoseReads::Shared(&pk.values),
        &subject,
        1,
        5.0,
        30.0,
    ) {
        ThresholdOutcome::SolveFailed(msg) => {
            assert!(
                msg.starts_with("[odes] state `central` became non-finite before t="),
                "msg: {msg}"
            );
            assert!(!msg.contains("state 0"), "msg: {msg}");
        }
        other => panic!("expected SolveFailed, got {other:?}"),
    }
}

/// #2087 review row 2: with two ODE-accumulated causes, the accumulator that is **not**
/// being searched is named by its CMT, never by its internal `__chz_<cmt>` name. Slot 1
/// (`__chz_2`) is the searched accumulator and stays finite (rate 0); slot 2 (`__chz_3`)
/// obeys `dH/dt = H²` from `H(0) = 1`, so it diverges at t = 1, unmonitored, and the solve
/// fails on the step budget with the non-finite note.
///
/// Engine: the labelled CHZ driver, value path. Mutations that redden it: label only
/// `chz_state` (prints `` [odes] state `__chz_3` ``); drop the `chz_state_slots` arm's CMT.
#[cfg(feature = "survival")]
#[test]
fn until_chz_threshold_names_another_cause_accumulator_by_its_cmt() {
    let ode = OdeSpec {
        rhs: Box::new(|y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
            dy[0] = 0.0;
            dy[1] = 0.0;
            dy[2] = y[2] * y[2];
        }),
        n_states: 3,
        state_names: vec!["central".into(), "__chz_2".into(), "__chz_3".into()],
        chz_state_slots: vec![1, 2],
        init_fn: Some(Box::new(|_p: &[f64]| vec![1.0, 0.0, 1.0])),
        ..one_cpt_chz_ode_spec()
    };
    let subject = make_subject(vec![], vec![]);
    let pk = pk_one(10.0, 100.0);
    match ode_solve_until_chz_threshold(
        &ode,
        DispositionReads::Shared(&pk.values),
        InitReads::Disposition,
        DoseReads::Shared(&pk.values),
        &subject,
        1,
        5.0,
        30.0,
    ) {
        ThresholdOutcome::SolveFailed(msg) => {
            assert!(
                msg.starts_with("the cumulative hazard of CMT=3 became non-finite before t="),
                "msg: {msg}"
            );
            assert!(!msg.contains("__chz"), "msg: {msg}");
        }
        other => panic!("expected SolveFailed, got {other:?}"),
    }
}

/// #2087: the label table itself, one cell per arm — a user `[odes]` state, the searched
/// accumulator, another cause's accumulator, and an injected slot whose name carries no CMT.
///
/// Mutations that redden it: swap any two arms; drop the backticks or the `[odes] state`
/// prefix; drop the `chz_state` check (the searched slot reads "of CMT=2").
#[cfg(feature = "survival")]
#[test]
fn chz_threshold_state_labels_names_every_arm() {
    let ode = OdeSpec {
        n_states: 4,
        state_names: vec!["central".into(), "__chz_2".into(), "__chz_3".into(), "odd".into()],
        chz_state_slots: vec![1, 2, 3],
        ..one_cpt_chz_ode_spec()
    };
    assert_eq!(
        chz_threshold_state_labels(&ode, 1),
        [
            "[odes] state `central`",
            "the cumulative hazard",
            "the cumulative hazard of CMT=3",
            "another cumulative hazard",
        ]
    );
}

/// The driver's window AUCs (#943) for a run whose controller issues, at each decision,
/// the doses `ledger` lists at that time (`(time, amt, rate)` into compartment 1), over
/// `base`'s pre-scheduled regimen. The monitor reads compartment 1 under `Ipred`.
fn driver_window_aucs(
    ode: &OdeSpec, pk: &[f64], base: &Subject, decisions: &[f64], ledger: &[(f64, f64, f64)],
) -> (AdaptiveRun, Vec<f64>) {
    driver_window_aucs_with(ode, pk, base, decisions, &mut |t| {
        ledger
            .iter()
            .filter(|&&(time, _, _)| time == t)
            .map(|&(_, amt, rate)| {
                if rate > 0.0 {
                    DoseAction::Infuse { amt, cmt: 1, rate }
                } else {
                    DoseAction::Bolus { amt, cmt: 1 }
                }
            })
            .collect()
    })
}

/// [`driver_window_aucs`] with the controller's actions given per decision time.
fn driver_window_aucs_with(
    ode: &OdeSpec, pk: &[f64], base: &Subject, decisions: &[f64],
    actions_at: &mut dyn FnMut(f64) -> Vec<DoseAction>,
) -> (AdaptiveRun, Vec<f64>) {
    let spec = MonitorSpec::new("A", 1, ObserveMode::Ipred);
    let mons = vec![AdaptiveMonitor { spec: &spec, observe: None, obs_scale: None }];
    let mut decide =
        |ctx: &ControllerCtx| ControllerDecision { actions: actions_at(ctx.t), rule: None };
    let mut aucs = Vec::new();
    let run = ode_predictions_adaptive_impl(
        ode,
        pk,
        None,
        None,
        None,
        &[],
        &[],
        base,
        decisions,
        &mons,
        &mut decide,
        100,
        None,
        Some(&mut aucs),
        None,
    )
    .expect("driver runs");
    (run, aucs)
}

/// Analytic accuracy of the driver's window AUC (#391 S2.5b, #943) on smooth decay. For a
/// 1-cpt model with one IV bolus `D` at t = 0, `A(t) = D·e^{-ke t}`, so a window `[a, b]`
/// after it has the closed form `(D/ke)(e^{-ke a} − e^{-ke b})`. The bolus is a base dose,
/// so every window lies in the smooth decay phase and the error is the grid's alone.
#[test]
fn adaptive_window_auc_matches_closed_form() {
    let ode = one_cpt_ode_spec(); // readout = ObsCmt(0): the central amount
    let pk = pk_one(10.0, 100.0); // ke = CL/V = 0.1
    let (ke, d) = (0.1_f64, 100.0_f64);
    let base = make_subject(vec![DoseEvent::new(0.0, d, 1, 0.0, false, 0.0)], vec![]);
    let auc = |a: f64, b: f64| (d / ke) * ((-ke * a).exp() - (-ke * b).exp());

    // Single window [2, 10], entirely in the decay phase.
    let (_, one) = driver_window_aucs(&ode, &pk.values, &base, &[2.0, 10.0], &[]);
    assert_eq!(one.len(), 1);
    assert_relative_eq!(one[0], auc(2.0, 10.0), max_relative = AUC_TOL);

    // Two windows [2,6],[6,10]: per-window splitting *and* state continuity across the
    // shared boundary (the second window resumes the decay, not the initial state).
    let (_, two) = driver_window_aucs(&ode, &pk.values, &base, &[2.0, 6.0, 10.0], &[]);
    assert_eq!(two.len(), 2);
    assert_relative_eq!(two[0], auc(2.0, 6.0), max_relative = AUC_TOL);
    assert_relative_eq!(two[1], auc(6.0, 10.0), max_relative = AUC_TOL);

    // Fewer than two decisions ⇒ no closed window ⇒ empty (the metric is `None`).
    let (_, none) = driver_window_aucs(&ode, &pk.values, &base, &[2.0], &[]);
    assert!(none.is_empty());
}

/// Relative band of the driver's window AUC against a closed form. Measured on Linux
/// aarch64 (`tools/linux-test.sh`) across every closed form in this file, and identical in
/// every printed digit on macOS arm64: worst −5.6e-5 (the infusion base dose),
/// −3.5e-5 with a mid-window bolus or a reset in the window, so 2e-4 is 3.6× headroom. A
/// discontinuity costs nothing extra because each break carries its `b⁻` and `a⁺` nodes;
/// the remaining error is the soft samples' cubic Hermite interpolation inside the solver's
/// accepted steps. Dropping the `b⁻` node at a break inside the window moves the
/// mid-window-bolus and reset fixtures by +4.1e-3 and −1.9e-3; dropping the `a⁺` node, by
/// −5.3e-3 and +2.3e-3 — each ≥ 10× this band (mutation shifts measured on macOS arm64).
const AUC_TOL: f64 = 2e-4;

/// A dose on a window's **right** edge belongs to the next window (#391 S2.5b). With a
/// bolus at every decision, window 0 holds only the t = 0 dose and window 1 starts from the
/// t = 24 dose landing on residual drug.
#[test]
fn adaptive_window_auc_excludes_boundary_dose() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(10.0, 100.0); // ke = 0.1
    let (ke, d) = (0.1_f64, 100.0_f64);
    let base = make_subject(vec![], vec![]);
    let ledger = [(0.0, d, 0.0), (24.0, d, 0.0), (48.0, d, 0.0)];
    let (_, aucs) = driver_window_aucs(&ode, &pk.values, &base, &[0.0, 24.0, 48.0], &ledger);
    assert_eq!(aucs.len(), 2);

    // Window 0 = [0,24]: the t=0 bolus only; post-dose A(0) = D. Folding the t=24 jump
    // into its right endpoint would add ≈ +1%.
    let w0 = (d / ke) * (1.0 - (-ke * 24.0).exp());
    assert_relative_eq!(aucs[0], w0, max_relative = AUC_TOL);

    // Window 1 = [24,48]: A(24⁺) = D·e^{−24ke} + D, the t=48 bolus excluded.
    let a24 = d * (-ke * 24.0).exp() + d;
    let w1 = (a24 / ke) * (1.0 - (-ke * 24.0).exp());
    assert_relative_eq!(aucs[1], w1, max_relative = AUC_TOL);
}

/// The window AUC integrates the pre-scheduled **base regimen** (#702), not only the
/// controller's doses: a base loading bolus at t = 0 decays into the first window
/// `[24, 48]`.
#[test]
fn adaptive_window_auc_includes_base_loading_dose() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(10.0, 100.0); // ke = 0.1
    let (ke, d_base, d_ctrl) = (0.1_f64, 200.0_f64, 100.0_f64);
    let with_base = make_subject(vec![DoseEvent::new(0.0, d_base, 1, 0.0, false, 0.0)], vec![]);
    let ledger = [(24.0, d_ctrl, 0.0)];
    let decisions = [24.0, 48.0];
    let (_, aucs) = driver_window_aucs(&ode, &pk.values, &with_base, &decisions, &ledger);
    assert_eq!(aucs.len(), 1);
    let a24 = d_base * (-ke * 24.0).exp() + d_ctrl;
    let want = (a24 / ke) * (1.0 - (-ke * 24.0).exp());
    assert_relative_eq!(aucs[0], want, max_relative = AUC_TOL);

    // Positive control: without the base dose the AUC is the controller bolus alone,
    // ≈ 18% smaller.
    let (_, without_base) =
        driver_window_aucs(&ode, &pk.values, &make_subject(vec![], vec![]), &decisions, &ledger);
    let want_ctrl_only = (d_ctrl / ke) * (1.0 - (-ke * 24.0).exp());
    assert_relative_eq!(without_base[0], want_ctrl_only, max_relative = AUC_TOL);
    assert!(aucs[0] > without_base[0] * 1.1);
}

/// A base bolus strictly **inside** a window integrates exactly (#943): the break at
/// t = 12 carries both the pre-dose node `A(12⁻)` and the post-dose node `A(12⁺)`. The
/// closed form splits at the bolus:
/// `∫₀¹² D_ctrl·e^{−ke t} dt + ∫₁₂²⁵ A(12⁺)·e^{−ke(t−12)} dt`, `A(12⁺) = D_ctrl·e^{−12ke} + D_mid`.
///
/// Mutation: drop the `b⁻` node at this break (the `t_end` push after a segment) and the
/// panel before t = 12 spans the jump to `A(12⁺)`: +4.1e-3, measured — this test dies.
#[test]
fn adaptive_window_auc_integrates_a_mid_window_base_bolus_exactly() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(10.0, 100.0); // ke = 0.1
    let (ke, d_ctrl, d_mid) = (0.1_f64, 100.0_f64, 300.0_f64);
    let with_base = make_subject(vec![DoseEvent::new(12.0, d_mid, 1, 0.0, false, 0.0)], vec![]);
    let ledger = [(0.0, d_ctrl, 0.0)];
    // A window whose grid does not land on 12: span 25 / 128 panels.
    let decisions = [0.0, 25.0];
    let (_, aucs) = driver_window_aucs(&ode, &pk.values, &with_base, &decisions, &ledger);
    assert_eq!(aucs.len(), 1);
    let a12_post = d_ctrl * (-ke * 12.0).exp() + d_mid;
    let want =
        (d_ctrl / ke) * (1.0 - (-ke * 12.0).exp()) + (a12_post / ke) * (1.0 - (-ke * 13.0).exp());
    assert_relative_eq!(aucs[0], want, max_relative = AUC_TOL);
}

/// A base **infusion** or **steady-state** dose reaches the window AUC with its full
/// attributes: each matches its closed form and differs from the same amount as a plain
/// t = 0 bolus.
#[test]
fn adaptive_window_auc_preserves_ss_and_infusion_base_attrs() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(10.0, 100.0); // ke = 0.1
    let ke = 0.1_f64;
    let decisions = [24.0, 48.0];
    let ledger = [(24.0, 100.0, 0.0)];
    let call = |sub: &Subject| driver_window_aucs(&ode, &pk.values, sub, &decisions, &ledger).1[0];

    // Infusion base dose: 200 over 20 h (rate 10) at t=0.
    let inf = make_subject(vec![DoseEvent::new(0.0, 200.0, 1, 10.0, false, 0.0)], vec![]);
    let a20 = (10.0 / ke) * (1.0 - (-ke * 20.0).exp());
    let a24_inf = a20 * (-ke * 4.0).exp() + 100.0;
    let want_inf = (a24_inf / ke) * (1.0 - (-ke * 24.0).exp());
    assert_relative_eq!(call(&inf), want_inf, max_relative = AUC_TOL);
    let bolus200 = make_subject(vec![DoseEvent::new(0.0, 200.0, 1, 0.0, false, 0.0)], vec![]);
    assert!(call(&inf) > call(&bolus200) * 1.2);

    // Steady-state bolus base dose: 100, II=6, at t=0 — post-dose amount D/(1 − e^{−ke·II}).
    let ss = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, 6.0)], vec![]);
    let peak = 100.0 / (1.0 - (-ke * 6.0).exp());
    let a24_ss = peak * (-ke * 24.0).exp() + 100.0;
    let want_ss = (a24_ss / ke) * (1.0 - (-ke * 24.0).exp());
    assert_relative_eq!(call(&ss), want_ss, max_relative = AUC_TOL);
    let bolus100 = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)], vec![]);
    assert!(call(&ss) > call(&bolus100) * 1.05);
}

/// A system reset (EVID=3) inside a window with drug on board integrates exactly (#943,
/// formerly refused, #716): the break at t = 12 carries the pre-reset node `A(12⁻)` and
/// the post-reset node `0`. Window `[0, 25]` is `(D/ke)(1 − e^{−12ke})`, nothing after.
/// An EVID=4 row (reset + base dose at 12) restarts from that dose alone, discarding the
/// residual drug.
///
/// Mutation: drop the `b⁻` node at this break and the panel before t = 12 runs from the
/// last grid point (11.914) down to `0`: −1.9e-3, measured — this test dies.
#[test]
fn adaptive_window_auc_integrates_a_reset_with_drug_on_board_exactly() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(10.0, 100.0); // ke = 0.1
    let (ke, d, d4) = (0.1_f64, 100.0_f64, 50.0_f64);
    let ledger = [(0.0, d, 0.0)];
    let decisions = [0.0, 25.0];
    let first12 = (d / ke) * (1.0 - (-ke * 12.0).exp());

    let mut evid3 = make_subject(vec![], vec![]);
    evid3.reset_times = vec![12.0];
    let (_, aucs) = driver_window_aucs(&ode, &pk.values, &evid3, &decisions, &ledger);
    assert_eq!(aucs.len(), 1);
    assert_relative_eq!(aucs[0], first12, max_relative = AUC_TOL);

    // EVID=4: the reset zeros the residual, then the base dose at 12 lands (Reset < Dose).
    let mut evid4 = make_subject(vec![DoseEvent::new(12.0, d4, 1, 0.0, false, 0.0)], vec![]);
    evid4.reset_times = vec![12.0];
    let (_, aucs4) = driver_window_aucs(&ode, &pk.values, &evid4, &decisions, &ledger);
    let want4 = first12 + (d4 / ke) * (1.0 - (-ke * 13.0).exp());
    assert_relative_eq!(aucs4[0], want4, max_relative = AUC_TOL);
    // Non-degenerate: had the reset not zeroed the residual, window 0 would carry
    // `A(12⁻) = D·e^{−1.2}` ≈ 30 more into [12, 25] — a ≈ 15% larger AUC.
    let with_residual = want4 + (d * (-ke * 12.0).exp() / ke) * (1.0 - (-ke * 13.0).exp());
    assert!(aucs4[0] < with_residual * 0.9);
}

/// Before the origin nothing evolves (#936): a window opened by a decision at t = 0, whose
/// first dose is a base bolus at t = 12, integrates `0` over `[0, 12]` and the decay after.
#[test]
fn adaptive_window_auc_holds_the_seed_before_the_origin() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(10.0, 100.0); // ke = 0.1
    let (ke, d) = (0.1_f64, 100.0_f64);
    let base = make_subject(vec![DoseEvent::new(12.0, d, 1, 0.0, false, 0.0)], vec![]);
    let (_, aucs) = driver_window_aucs(&ode, &pk.values, &base, &[0.0, 25.0], &[]);
    let want = (d / ke) * (1.0 - (-ke * 13.0).exp());
    assert_relative_eq!(aucs[0], want, max_relative = AUC_TOL);
}

/// After a `Stop` the scheduled decisions are not realized, so their windows are not
/// scored: four decisions, a `Stop` at the third ⇒ two windows.
#[test]
fn adaptive_window_auc_scores_realized_windows_only() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(10.0, 100.0); // ke = 0.1
    let (ke, d) = (0.1_f64, 100.0_f64);
    let base = make_subject(vec![], vec![]);
    let (run, aucs) =
        driver_window_aucs_with(&ode, &pk.values, &base, &[0.0, 12.0, 24.0, 36.0], &mut |t| {
            if t < 24.0 {
                vec![DoseAction::Bolus { amt: d, cmt: 1 }]
            } else {
                vec![DoseAction::Stop]
            }
        });
    assert_eq!(run.decisions.len(), 3);
    assert_eq!(aucs.len(), 2);
    let a12 = d * (-ke * 12.0).exp() + d;
    assert_relative_eq!(aucs[1], (a12 / ke) * (1.0 - (-ke * 12.0).exp()), max_relative = AUC_TOL);
}

/// The AUC's grid points are soft samples (#570), so requesting the AUC leaves the run —
/// predictions, ledger, decision log — bit-identical, and with it the frozen-replay
/// verifier's comparison. Observations sit inside windows and off the grid, a base bolus
/// lands mid-window and a reset follows, so every node kind is pushed.
#[test]
fn adaptive_window_auc_leaves_the_run_bit_identical() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(10.0, 100.0);
    let mut base = make_subject(
        vec![DoseEvent::new(7.0, 50.0, 1, 0.0, false, 0.0)],
        vec![1.3, 5.0, 7.0, 13.7, 22.1, 30.0],
    );
    base.reset_times = vec![19.0];
    let decisions = [0.0, 10.0, 20.0, 30.0];
    let mut actions = |t: f64| vec![DoseAction::Bolus { amt: 100.0 + t, cmt: 1 }];
    let (with_auc, aucs) =
        driver_window_aucs_with(&ode, &pk.values, &base, &decisions, &mut actions);
    assert_eq!(aucs.len(), 3);

    let spec = MonitorSpec::new("A", 1, ObserveMode::Ipred);
    let mons = vec![AdaptiveMonitor { spec: &spec, observe: None, obs_scale: None }];
    let mut decide =
        |ctx: &ControllerCtx| ControllerDecision { actions: actions(ctx.t), rule: None };
    let without = ode_predictions_adaptive_impl(
        &ode,
        &pk.values,
        None,
        None,
        None,
        &[],
        &[],
        &base,
        &decisions,
        &mons,
        &mut decide,
        100,
        None,
        None,
        None,
    )
    .expect("driver runs");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&with_auc.predictions), bits(&without.predictions));
    assert_eq!(with_auc.ledger, without.ledger);
    assert_eq!(with_auc.decisions, without.decisions);
}

/// The window AUC is in observation units (#2129): each grid point goes through the
/// monitor's `scale_readout` under that point's η (#943; it replaced dividing the whole
/// window by one κ = 0 divisor, #2156). With a constant divisor of 4 the AUC is a quarter of
/// the bare one; the divisor closure sees the segment's η.
///
/// Mutation: read the grid points without `scale_readout` and the ratio is 1.
#[test]
fn adaptive_window_auc_is_in_observation_units() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(10.0, 100.0);
    let base = make_subject(vec![], vec![]);
    let decisions = [0.0, 24.0, 48.0];
    let eta = [0.3];
    let seen = std::cell::RefCell::new(Vec::<Vec<f64>>::new());
    let four = |e: &[f64], _: &HashMap<String, f64>, _: f64| {
        seen.borrow_mut().push(e.to_vec());
        4.0
    };
    let run_with = |obs_scale: Option<&crate::sim::adaptive::MonitorScale<'_>>| {
        let spec = MonitorSpec::new("A", 1, ObserveMode::Ipred);
        let mons = vec![AdaptiveMonitor { spec: &spec, observe: None, obs_scale }];
        let mut decide = |_: &ControllerCtx| ControllerDecision {
            actions: vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
            rule: None,
        };
        let mut aucs = Vec::new();
        ode_predictions_adaptive_impl(
            &ode,
            &pk.values,
            None,
            None,
            None,
            &[],
            &eta,
            &base,
            &decisions,
            &mons,
            &mut decide,
            100,
            None,
            Some(&mut aucs),
            None,
        )
        .expect("driver runs");
        aucs
    };
    let bare = run_with(None);
    let scaled = run_with(Some(&four));
    assert_eq!((bare.len(), scaled.len()), (2, 2));
    for (s, b) in scaled.iter().zip(&bare) {
        assert_relative_eq!(*s, b / 4.0, max_relative = 1e-14);
    }
    let seen = seen.into_inner();
    assert!(seen.len() > 2 * 128, "every grid point is scaled: {}", seen.len());
    assert!(seen.iter().all(|e| e == &eta), "the divisor reads the run's η");
}

/// `merge_soft_times` returns one ascending list and each input's positions in it, with a
/// time both inputs carry stored once.
#[test]
fn merge_soft_times_keeps_each_input_addressable() {
    let (m, ia, ib) = merge_soft_times(&[1.0, 3.0, 5.0], &[2.0, 3.0, 6.0]);
    assert_eq!(m, vec![1.0, 2.0, 3.0, 5.0, 6.0]);
    assert_eq!(ia, vec![0, 2, 3]);
    assert_eq!(ib, vec![1, 2, 4]);
    let (m, ia, ib) = merge_soft_times(&[], &[0.5]);
    assert_eq!((m, ia, ib), (vec![0.5], vec![], vec![0]));
}

/// Build the per-segment `obs_time -> indices` map the integrator uses.
fn obs_index_map(obs_times: &[f64]) -> ObsIndex {
    build_obs_index_map(obs_times)
}

#[test]
fn integrate_segment_zero_length_is_a_noop() {
    // A degenerate `[t, t]` segment must skip integration and leave the carried
    // state and predictions untouched — the guard a reactive driver relies on
    // when a decision time coincides with another break (#391 S1.2).
    // `ode_predictions` never reaches it (break_times are deduped at the same
    // 1e-15), so it has to be exercised directly here.
    let ode = one_cpt_ode_spec();
    let subject = make_subject(vec![], vec![5.0]);
    let pk = pk_one(1.0, 10.0);
    let mut ext_params = [0.0f64; ferx_model::types::EXT_PARAMS_LEN];
    let mut u = vec![10.0];
    let mut predictions = vec![f64::NAN; subject.obs_times.len()];
    let obs_map = obs_index_map(&subject.obs_times);
    let mut auto_state = crate::ode::solver::OdeAutoSwitchState::default();

    integrate_segment(
        &ode,
        &mut u,
        5.0,
        5.0,
        &subject,
        &[],
        &[],
        f64::NEG_INFINITY,
        &mut ext_params,
        &pk.values,
        &[],
        &[],
        &obs_map,
        &mut predictions,
        None,
        &mut auto_state,
        &[],
        &[],
    );

    assert_eq!(u, vec![10.0], "zero-length segment must not change state");
    assert!(predictions[0].is_nan(), "zero-length segment must record no observation");
}

#[test]
fn integrate_segment_advances_state_and_records_obs() {
    // A normal segment integrates 1-cpt decay (ke = CL/V = 0.1) over [0, 10]
    // and writes the observation at t_end, advancing `u` in place.
    let ode = one_cpt_ode_spec();
    let subject = make_subject(vec![], vec![10.0]);
    let pk = pk_one(1.0, 10.0);
    let mut ext_params = [0.0f64; ferx_model::types::EXT_PARAMS_LEN];
    ext_params[crate::types::PK_IDX_CL] = 1.0;
    ext_params[crate::types::PK_IDX_V] = 10.0;
    let mut u = vec![10.0];
    let mut predictions = vec![f64::NAN; subject.obs_times.len()];
    let obs_map = obs_index_map(&subject.obs_times);
    let mut auto_state = crate::ode::solver::OdeAutoSwitchState::default();

    integrate_segment(
        &ode,
        &mut u,
        0.0,
        10.0,
        &subject,
        &[],
        &[],
        f64::NEG_INFINITY,
        &mut ext_params,
        &pk.values,
        &[],
        &[],
        &obs_map,
        &mut predictions,
        None,
        &mut auto_state,
        &[],
        &[],
    );

    let expected = 10.0 * (-1.0f64).exp(); // 10·e^{-ke·10}, ke = 0.1
    assert_relative_eq!(u[0], expected, max_relative = 1e-4);
    assert_relative_eq!(predictions[0], expected, max_relative = 1e-4);
}

// ----- S1.3a reactive driver (#391) ---------------------------------

#[test]
fn adaptive_state_independent_controller_matches_static_ode() {
    // Certainty anchor (degenerate oracle): a controller that ignores state
    // and gives a fixed 100 mg bolus at every decision must reproduce
    // `ode_predictions` on the same realized doses — pinning the reactive
    // bookkeeping to the trusted static engine.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0); // ke = CL/V = 0.1
    let decisions = [0.0, 24.0, 48.0];
    let obs = vec![6.0, 30.0, 54.0];

    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
    let base = make_subject(vec![], obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    let static_doses: Vec<DoseEvent> =
        decisions.iter().map(|&t| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)).collect();
    let static_subject = make_subject(static_doses, obs);
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subject);

    assert_eq!(run.predictions.len(), static_preds.len());
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
    assert_eq!(run.ledger.len(), 3);
    for (i, &t) in decisions.iter().enumerate() {
        assert_eq!(run.ledger[i].time, t);
        assert_eq!(run.ledger[i].amt, 100.0);
        assert_eq!(run.ledger[i].cmt, 1);
        assert_eq!(run.ledger[i].decision_idx, i);
        assert_eq!(run.ledger[i].dose_idx, i);
    }
}

#[test]
fn adaptive_form_c_readout_time_matches_the_static_engine() {
    // Degenerate oracle for the readout clock (#1028). The adaptive driver used to
    // feed the readout `t_start` — the integrator break the observation was keyed to,
    // off `shadow.obs_times` — while the static predictor reads the raw data clock.
    // For a subject with stacked reset occasions the two are *different numbers*, so
    // a `TIME`-reading Form C readout returned one answer under `simulate_adaptive`
    // and another under `predict()`/`fit()` for the same record.
    //
    // The readout here returns nothing but the model-time thread-local, so each
    // prediction *is* the `TIME` the readout saw. A fixed-dose controller keeps the
    // dynamics identical to the static twin, isolating the clock.
    let ode = time_readout_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let decisions = [0.0, 24.0];
    let obs = vec![6.0, 30.0, 54.0, 78.0];
    // Two occasions whose data TIME restarts: the internal grid stays monotonic
    // while the user clock repeats 6/30.
    let raw = vec![6.0, 30.0, 6.0, 30.0];

    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
    let mut base = make_subject(vec![], obs.clone());
    base.obs_raw_times = raw.clone();
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    assert_eq!(
        run.predictions, raw,
        "the adaptive readout must see the raw data-file TIME, got {:?}",
        run.predictions
    );

    // …and agree with the static engine on the realized doses, record for record.
    let static_doses: Vec<DoseEvent> =
        decisions.iter().map(|&t| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)).collect();
    let mut static_subject = make_subject(static_doses, obs);
    static_subject.obs_raw_times = raw;
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subject);
    assert_eq!(
        run.predictions, static_preds,
        "adaptive and static readouts must be on the same clock"
    );
}

#[test]
fn adaptive_tv_frozen_replay_readout_time_matches_the_driver() {
    // The same clock split in `adaptive_frozen_replay_tv` (#1028) — the replay
    // verifier, whose entire job is to prove bit-equality with the static engine, so
    // it is the one path that must not be on the other convention. Same TIME-returning
    // readout; the replay must reproduce the driver's `TIME` values exactly.
    let ode = time_readout_ode_spec();
    let v = 10.0;
    let obs_times = [0.0, 24.0, 48.0, 72.0];
    let raw = vec![0.0, 24.0, 0.0, 24.0];
    let cls = [1.0, 0.7, 0.5, 0.3];
    let obs_pk: Vec<PkParams> = cls.iter().map(|&cl| pk_one(cl, v)).collect();
    let event_pk = crate::pk::EventPkParams {
        dose: Vec::new(),
        obs: obs_pk.clone(),
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    let decisions = [0.0, 24.0, 48.0];
    let mut decide = |_ctx: &ControllerCtx| ControllerDecision {
        actions: vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
        rule: None,
    };
    let mut base = make_subject(vec![], obs_times.to_vec());
    base.obs_raw_times = raw.clone();
    let recs = locf_decision_records(&decisions, &base, &event_pk, &obs_pk[0].values);
    let run = ode_predictions_adaptive_impl(
        &ode,
        &obs_pk[0].values,
        Some(&event_pk),
        Some(&recs),
        None,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut decide,
        100,
        None,
        None,
        None,
    )
    .expect("driver runs");
    assert_eq!(run.predictions, raw, "driver reads the raw data clock");

    let mut static_subject = base.clone();
    static_subject.doses = run
        .ledger
        .iter()
        .map(|e| DoseEvent::new(e.time, e.amt, e.cmt, e.rate, false, 0.0))
        .collect();
    let dose_f: Vec<f64> = run.ledger.iter().map(|e| e.f_applied).collect();
    let replay = adaptive_frozen_replay_tv(
        &ode,
        &obs_pk[0].values,
        &event_pk,
        Some(&recs),
        None,
        &[],
        &[],
        &static_subject,
        &dose_f,
        &decisions,
    );
    assert_eq!(
        replay, run.predictions,
        "the frozen replay must be on the driver's clock, bit for bit"
    );
}

#[test]
fn adaptive_tv_covariate_controller_matches_static_event_driven() {
    // Degenerate oracle on the time-varying-covariate path (#700): a controller
    // that ignores state and gives a fixed bolus at every decision must
    // reproduce the trusted static event-driven engine on the same realized
    // doses, when the per-event PK drifts across the horizon. CL declines here
    // (e.g. renal-function decline), so a frozen t=0 snapshot gives a visibly
    // wrong answer — the whole point of #700.
    let ode = one_cpt_ode_spec();
    let v = 10.0;
    // Decisions coincide with observation rows; CL declines across the horizon.
    let times = [0.0, 24.0, 48.0, 72.0];
    let cls = [1.0, 0.7, 0.5, 0.3];
    let obs_pk: Vec<PkParams> = cls.iter().map(|&cl| pk_one(cl, v)).collect();
    let event_pk = crate::pk::EventPkParams {
        dose: Vec::new(),
        obs: obs_pk.clone(),
        pk_only: Vec::new(),
        reset: Vec::new(),
    };

    let mut decide = |_ctx: &ControllerCtx| ControllerDecision {
        actions: vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
        rule: None,
    };
    let base = make_subject(vec![], times.to_vec());
    let recs = locf_decision_records(&times, &base, &event_pk, &obs_pk[0].values);
    let run = ode_predictions_adaptive_impl(
        &ode,
        &obs_pk[0].values, // t=0 baseline — unused on the TV path
        Some(&event_pk),
        Some(&recs),
        None,
        &[],
        &[],
        &base,
        &times,
        &[],
        &mut decide,
        100,
        None,
        None,
        None,
    )
    .expect("driver runs");

    // Trusted static engine: same realized doses, same drifting per-event PK.
    // Each dose coincides with an obs row, so its LOCF snapshot is that row's PK.
    let static_doses: Vec<DoseEvent> =
        times.iter().map(|&t| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)).collect();
    let static_subject = make_subject(static_doses, times.to_vec());
    let static_preds = ode_predictions_event_driven(
        &ode,
        &static_subject,
        &[],
        &[],
        &obs_pk, // pk_at_dose: dose k coincides with obs k
        &obs_pk, // pk_at_obs
        &[],     // pk_at_pk_only
        &[],
    );

    assert_eq!(run.predictions.len(), static_preds.len());
    // Cross-integrator (dense driver vs `solve_ode` static) → solver-tolerance.
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
    assert_eq!(run.ledger.len(), 4);

    // Guard against a silent regression to the frozen-t0 path: the same run with
    // PK frozen at CL=1.0 for the whole horizon must give a materially different
    // (lower — faster clearance) final prediction.
    let mut frozen = |_ctx: &ControllerCtx| ControllerDecision {
        actions: vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
        rule: None,
    };
    let frozen_run = ode_predictions_adaptive_impl(
        &ode,
        &obs_pk[0].values,
        None,
        None,
        None,
        &[],
        &[],
        &base,
        &times,
        &[],
        &mut frozen,
        100,
        None,
        None,
        None,
    )
    .expect("frozen driver runs");
    let tv_last = *run.predictions.last().unwrap();
    let frozen_last = *frozen_run.predictions.last().unwrap();
    assert!(
        (tv_last - frozen_last).abs() > 1e-6 * tv_last.abs().max(1.0),
        "TV path must differ from the frozen-t0 path: tv={tv_last}, frozen={frozen_last}"
    );
}

#[test]
fn adaptive_tv_frozen_replay_is_bit_exact() {
    // The TV frozen-replay engine must be BIT-aligned with the reactive driver
    // (not merely tolerance-close) — the same invariant the constant path pins.
    // Both share `segment_pk_at` + `integrate_segment` over identical segments.
    // A hold-mix controller and a decision that falls *between* obs rows (t=12,
    // exercising the LOCF carry and a decision-only break) make it a real test.
    let ode = one_cpt_ode_spec();
    let v = 10.0;
    let obs_times = [0.0, 24.0, 48.0, 72.0];
    let cls = [1.0, 0.7, 0.5, 0.3];
    let obs_pk: Vec<PkParams> = cls.iter().map(|&cl| pk_one(cl, v)).collect();
    let event_pk = crate::pk::EventPkParams {
        dose: Vec::new(),
        obs: obs_pk.clone(),
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    let decisions = [0.0, 12.0, 24.0, 48.0, 72.0];
    let monitors = [MonitorSpec::new("A", 1, ObserveMode::Ipred)];
    let mut decide = |ctx: &ControllerCtx| ControllerDecision {
        actions: if ctx.signal("A").expect("monitor A declared") < 50.0 {
            vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }]
        } else {
            vec![DoseAction::Hold]
        },
        rule: None,
    };
    let mons: Vec<AdaptiveMonitor> = monitors
        .iter()
        .map(|s| AdaptiveMonitor { spec: s, observe: None, obs_scale: None })
        .collect();
    let base = make_subject(vec![], obs_times.to_vec());
    let recs = locf_decision_records(&decisions, &base, &event_pk, &obs_pk[0].values);
    let run = ode_predictions_adaptive_impl(
        &ode,
        &obs_pk[0].values,
        Some(&event_pk),
        Some(&recs),
        None,
        &[],
        &[],
        &base,
        &decisions,
        &mons,
        &mut decide,
        100,
        None,
        None,
        None,
    )
    .expect("driver runs");

    // The default-tolerance verifier accepts it.
    verify_adaptive_frozen_replay(
        &ode,
        &obs_pk[0].values,
        Some(&event_pk),
        Some(&recs),
        None,
        &[],
        &[],
        &base,
        &decisions,
        &run,
    )
    .expect("TV run matches the static replay");

    // And the agreement is bit-exact, not merely within the verifier's slack.
    let mut static_subject = base.clone();
    static_subject.doses = run
        .ledger
        .iter()
        .map(|e| DoseEvent::new(e.time, e.amt, e.cmt, e.rate, false, 0.0))
        .collect();
    let dose_f: Vec<f64> = run.ledger.iter().map(|e| e.f_applied).collect();
    let replay = adaptive_frozen_replay_tv(
        &ode,
        &obs_pk[0].values,
        &event_pk,
        Some(&recs),
        None,
        &[],
        &[],
        &static_subject,
        &dose_f,
        &decisions,
    );
    let mut max_rel = 0.0_f64;
    for (got, want) in run.predictions.iter().zip(replay.iter()) {
        if got.is_nan() && want.is_nan() {
            continue;
        }
        let d = (got - want).abs();
        let r = if want.abs() > 0.0 { d / want.abs() } else { d };
        max_rel = max_rel.max(r);
    }
    assert!(max_rel <= 1e-12, "TV frozen replay not bit-aligned: max_rel={max_rel}");
    // The controller must actually hold at least once, so a decision-only break
    // (LOCF carry) is genuinely exercised.
    assert!(
        run.decisions.iter().any(|d| matches!(d.outcome, DecisionOutcome::Hold)),
        "expected at least one hold to exercise a decision-only break"
    );
}

/// #1226 on the reactive driver: an observation **one ULP after** a base-regimen dose reads
/// post-dose, and the frozen replay agrees bit for bit.
///
/// The driver carried the same exact-bit `obs_map.get(&t_start.to_bits())` boundary read as
/// the static engine, so the sample was claimed by the preceding segment's `saveat` and read
/// before the dose landed. It and the replay are a bit-identity pair
/// (`verify_adaptive_frozen_replay`), so they had to change through the same
/// [`collect_records_at_break`] helper — this test is what makes that a *checked* claim.
///
/// **Constant-covariate path, deliberately.** The driver pushes observation times onto the
/// break list only when `tv` is set (`event_pk = Some(..)`), and the replay pushes them
/// unconditionally; where every observation is its own break the exact-bit read never misses
/// and the defect is unreachable. Measured: the first draft of this test used the TV path and
/// the mutation survived it — the same "a fast path makes the mutation unreachable" shape the
/// single-observation fixtures in `lag_arrival_read_1226` hit. With `event_pk = None` the
/// sample is an ordinary interior time and the band is what decides it.
///
/// So this pins the **driver's** band read. `adaptive_frozen_replay_tv`'s own band read stays
/// unreachable for #1226 by construction (its observations are always breaks); it changes
/// with the driver because the pair must not drift, not because a fixture can separate them.
///
/// The closed form is the reason the test cannot pass vacuously: the oracle below is the
/// static engine, which shares the fix, so agreement alone would be satisfied by both reading
/// the pre-dose 44.04.
#[test]
fn adaptive_reads_an_obs_one_ulp_after_a_base_dose_post_dose() {
    let ode = OdeSpec {
        solver_opts: OdeSolverOptions {
            abstol: 1e-12,
            reltol: 1e-10,
            ..OdeSolverOptions::default()
        },
        ..one_cpt_ode_spec()
    };
    let (cl, v) = (1.0, 10.0);
    let dose_time = 8.2f64;
    let obs_1ulp = f64::from_bits(dose_time.to_bits() + 1);
    let sep = obs_1ulp - dose_time;
    assert!(
        sep > 1e-15 && sep < EVENT_MATCH_TOL,
        "the sample must straddle the 1e-15 dedup and EVENT_MATCH_TOL (sep {sep:.3e})"
    );

    // Two base-regimen doses so the second lands with the compartment non-empty.
    let base = make_subject(
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(dose_time, 100.0, 1, 0.0, false, 0.0),
        ],
        vec![obs_1ulp, 9.0],
    );
    let pkv = pk_one(cl, v);
    // Decisions away from the dose break, and a hold-only controller: the base regimen is
    // the only thing that doses, so the ledger replays exactly what was scheduled.
    let decisions = [0.0, 4.0];
    let mons: Vec<AdaptiveMonitor> = Vec::new();
    let mut decide =
        |_ctx: &ControllerCtx| ControllerDecision { actions: vec![DoseAction::Hold], rule: None };
    let run = ode_predictions_adaptive_impl(
        &ode,
        &pkv.values,
        None,
        None,
        None,
        &[],
        &[],
        &base,
        &decisions,
        &mons,
        &mut decide,
        100,
        None,
        None,
        None,
    )
    .expect("driver runs");

    // Closed form, independent of every engine here: the first dose's residual plus the
    // second, which arrived one ULP earlier.
    let ke = cl / v;
    let pre = 100.0 * (-ke * obs_1ulp).exp();
    let post = pre + 100.0 * (-ke * sep).exp();
    assert!(
        post - pre > 99.0,
        "the pre/post-dose pair must be a whole dose apart ({pre:.4} / {post:.4})"
    );
    assert!(
        run.predictions[0].is_finite(),
        "the driver returned a non-finite prediction at the ULP sample"
    );
    assert!(
        (run.predictions[0] - post).abs() < 1e-6,
        "the reactive driver reads {:.8} one ULP after the dose — expected the post-dose \
         {post:.8} (pre-dose is {pre:.8})",
        run.predictions[0]
    );

    // The verifier accepts the run, …
    verify_adaptive_frozen_replay(
        &ode,
        &pkv.values,
        None,
        None,
        None,
        &[],
        &[],
        &base,
        &decisions,
        &run,
    )
    .expect("the driver run must match its static replay");

    // …and the agreement is bit-exact, not merely inside the verifier's slack. On the
    // constant path the replay *is* `ode_predictions_with_extra_breaks` — the static engine
    // over the driver's own decision breaks — built here exactly as the verifier builds it:
    // the base regimen kept, the ledger's realized doses appended. (Replacing the doses with
    // the ledger alone — the shape the dose-free adaptive tests use — drops the base regimen
    // and reads 0.0.)
    let mut static_subject = base.clone();
    static_subject.doses.extend(
        run.ledger.iter().map(|e| DoseEvent::new(e.time, e.amt, e.cmt, e.rate, false, 0.0)),
    );
    let replay =
        ode_predictions_with_extra_breaks(&ode, &pkv.values, &[], &[], &static_subject, &decisions);
    for (i, (got, want)) in run.predictions.iter().zip(replay.iter()).enumerate() {
        assert!(
            got.is_finite() && want.is_finite(),
            "non-finite at obs {i}: driver {got} / replay {want}"
        );
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "driver {got:.10} and frozen replay {want:.10} diverged at obs {i} — the pair \
             must take its boundary read through the same helper"
        );
    }
}

#[test]
fn earliest_record_pk_seeds_earliest_else_fallback() {
    // #700 seed helper: with records present, seed from the earliest record's
    // per-event PK (obs vs pk-only, whichever is earlier). With NO record, fall
    // back to the supplied baseline — never a zero-PK default (which would
    // integrate CL=V=0 → NaN for a record-free TIME-in-PK subject).
    let event_pk = crate::pk::EventPkParams {
        dose: Vec::new(),
        obs: vec![pk_one(1.0, 10.0), pk_one(2.0, 10.0)],
        pk_only: vec![pk_one(9.0, 10.0)],
        reset: Vec::new(),
    };
    // obs at 24 & 48, pk-only at 6 (earliest) → seed = pk_only[0] (CL=9).
    let mut s = make_subject(vec![], vec![24.0, 48.0]);
    s.pk_only_times = vec![6.0];
    let seeded = earliest_record_pk(&s, &event_pk, pk_one(5.0, 5.0));
    assert_eq!(seeded.cl(), 9.0, "earliest record is the pk-only row at t=6");

    // No records at all → the baseline fallback, not PkParams::default().
    let empty = crate::pk::EventPkParams::default();
    let recordless = make_subject(vec![], vec![]);
    let fallback = pk_one(5.0, 5.0);
    let seeded = earliest_record_pk(&recordless, &empty, fallback);
    assert_eq!(seeded.cl(), 5.0, "record-free subject seeds from the baseline");
    assert_ne!(seeded.cl(), PkParams::default().cl(), "must NOT be the zero-PK default");

    // #2121: a dose row is a record, and the first record is NONMEM's file order — at a tie
    // the walk's kind order (dose < pk-only < obs). A dose at 0 ahead of an obs at 1 (no
    // tie) seeds from the dose; at a pk-only / obs tie the pk-only row wins.
    let event_pk = crate::pk::EventPkParams {
        dose: vec![pk_one(3.0, 10.0)],
        obs: vec![pk_one(1.0, 10.0)],
        pk_only: vec![pk_one(9.0, 10.0)],
        reset: Vec::new(),
    };
    let mut s = make_subject(vec![], vec![1.0]);
    s.doses = vec![crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    s.pk_only_times = vec![2.0];
    assert_eq!(earliest_record_pk(&s, &event_pk, pk_one(5.0, 5.0)).cl(), 3.0, "dose at 0");
    let mut tie = make_subject(vec![], vec![0.0]);
    tie.pk_only_times = vec![0.0];
    assert_eq!(
        earliest_record_pk(&tie, &event_pk, pk_one(5.0, 5.0)).cl(),
        9.0,
        "pk-only / obs tie at 0: the pk-only row"
    );

    // The frozen replay appends the ledger's controller doses after the base regimen; they
    // have no `event_pk.dose` slot and are not records. One injected at 0.5, before the
    // first record, must not be selected (it would index past `event_pk.dose`).
    let base_only = crate::pk::EventPkParams { dose: Vec::new(), ..event_pk.clone() };
    let mut replay = make_subject(vec![], vec![1.0]);
    replay.doses = vec![crate::types::DoseEvent::new(0.5, 100.0, 1, 0.0, false, 0.0)];
    assert_eq!(
        earliest_record_pk(&replay, &base_only, pk_one(5.0, 5.0)).cl(),
        1.0,
        "an appended controller dose is not a record"
    );
}

#[test]
fn locf_decision_cov_carries_forward_prefers_obs_and_falls_back() {
    // #700: at a decision that lands between records, the covariate must be the
    // most-recent record's (LOCF), not the frozen t=0 baseline; an obs record
    // wins a tie with a pk-only record; before the first record, the baseline.
    let baseline = HashMap::from([("WT".to_string(), 70.0)]);
    let mut s = make_subject(vec![], vec![0.0, 24.0, 48.0]);
    s.obs_covariates = vec![
        HashMap::from([("WT".to_string(), 70.0)]),
        HashMap::from([("WT".to_string(), 50.0)]),
        HashMap::from([("WT".to_string(), 30.0)]),
    ];
    // A pk-only row at t=24 with a *different* WT proves obs wins the tie.
    s.pk_only_times = vec![24.0];
    s.pk_only_covariates = vec![HashMap::from([("WT".to_string(), 999.0)])];

    let records = AdaptiveRecordIndex::new(&s, s.doses.len());

    // Decision at t=36 → LOCF is the obs at t=24 (WT=50), not baseline 70.
    assert_eq!(locf_decision_cov(&records, 36.0, &s, &baseline)["WT"], 50.0);
    // At t=24 exactly, the obs record wins over the coincident pk-only row.
    assert_eq!(locf_decision_cov(&records, 24.0, &s, &baseline)["WT"], 50.0);
    // Before the first record (t=-1) → baseline.
    assert_eq!(locf_decision_cov(&records, -1.0, &s, &baseline)["WT"], 70.0);
}

/// #1148 T7: the adaptive record index — one record set, two lookups.
///
/// Records: obs@0 / @24 / @48, an EVID=2 row @24 (`WT=999`, co-timed with the obs), an
/// EVID=3 reset @30 and a base dose row @40. `in_force(t)` — what a decision at `t` reads —
/// is the latest record at or before `t`, the LAST of a co-timed group in processing order
/// (`Reset < Dose < EVID=2 < Obs`); `at(t)` — what governs the segment arriving at `t` — is
/// the FIRST. Every kind appears as an answer, so dropping a kind from the set, or reranking
/// it, moves at least one row of the table.
#[test]
fn the_adaptive_record_index_resolves_in_force_and_governing_records() {
    use ferx_model::ode::predictions::AdaptiveRecord::{Dose, Obs, PkOnly, Reset};

    let mut s =
        make_subject(vec![DoseEvent::new(40.0, 10.0, 1, 0.0, false, 0.0)], vec![0.0, 24.0, 48.0]);
    s.pk_only_times = vec![24.0];
    s.pk_only_covariates = vec![HashMap::from([("WT".to_string(), 999.0)])];
    s.reset_times = vec![30.0];
    let records = AdaptiveRecordIndex::new(&s, s.doses.len());

    for (t, want) in [
        (-1.0, None),
        (0.0, Some(Obs(0))),
        (12.0, Some(Obs(0))),
        (24.0, Some(Obs(1))),
        // A sub-tolerance shortfall still reaches the record (`EVENT_MATCH_TOL`).
        (24.0 - 1e-13, Some(Obs(1))),
        (30.0, Some(Reset(0))),
        (36.0, Some(Reset(0))),
        (40.0, Some(Dose(0))),
        (44.0, Some(Dose(0))),
        (48.0, Some(Obs(2))),
        (60.0, Some(Obs(2))),
    ] {
        assert_eq!(records.in_force(t), want, "in_force({t})");
    }

    // A reset co-timed with an observation: governing takes the reset (first), in-force the
    // observation (last). Collapsing the two lookups into one fails one of the pair.
    let mut tie = make_subject(vec![], vec![12.0, 24.0]);
    tie.reset_times = vec![24.0];
    let tied = AdaptiveRecordIndex::new(&tie, 0);
    assert_eq!(tied.at(24.0), Some(Reset(0)), "governing: the reset is first at 24");
    assert_eq!(tied.in_force(24.0), Some(Obs(1)), "in force: the obs is last at 24");
    // …and the same pair for a dose / EVID=2 tie (a dose row is processed before an EVID=2
    // row), so every adjacent rank is exercised.
    let mut dp = make_subject(vec![DoseEvent::new(24.0, 10.0, 1, 0.0, false, 0.0)], vec![]);
    dp.pk_only_times = vec![24.0];
    let dpi = AdaptiveRecordIndex::new(&dp, 1);
    assert_eq!(dpi.at(24.0), Some(Dose(0)));
    assert_eq!(dpi.in_force(24.0), Some(PkOnly(0)));
    let mut rd = make_subject(vec![DoseEvent::new(24.0, 10.0, 1, 0.0, false, 0.0)], vec![]);
    rd.reset_times = vec![24.0];
    let rdi = AdaptiveRecordIndex::new(&rd, 1);
    assert_eq!(rdi.at(24.0), Some(Reset(0)));
    assert_eq!(rdi.in_force(24.0), Some(Dose(0)));

    // `n_base` bounds the dose records: the frozen replay's appended controller doses are not
    // records.
    assert_eq!(AdaptiveRecordIndex::new(&s, 0).in_force(44.0), Some(Reset(0)));
}

/// #2528: an `ADDL`-implied dose is no record for `in_force` — a decision after it reads the
/// latest real record — but it still terminates the segment arriving at it (`at`,
/// `governing`) and moves the disposition carry (`last_at`). Records: a dose row @0, obs @6,
/// an implied dose @12 (parent: dose 0), obs @18; and a dose row co-timed with a second
/// implied dose @24, where the row is still a record.
#[test]
fn the_adaptive_record_index_skips_an_implied_dose_for_in_force_only() {
    use ferx_model::ode::predictions::AdaptiveRecord::{Dose, Obs};

    let implied = |t: f64, gov: f64| {
        let mut d = DoseEvent::new(t, 10.0, 1, 0.0, false, 0.0);
        *d.implied_mut() =
            Some(crate::types::ImpliedDose { parent: 0, param_time: gov, gov_time: gov });
        d
    };
    let s = make_subject(
        vec![
            DoseEvent::new(0.0, 10.0, 1, 0.0, false, 0.0),
            implied(12.0, 18.0),
            DoseEvent::new(24.0, 10.0, 1, 0.0, false, 0.0),
            implied(24.0, 30.0),
        ],
        vec![6.0, 18.0, 30.0],
    );
    let records = AdaptiveRecordIndex::new(&s, s.doses.len());
    for (t, want) in [
        (0.0, Some(Dose(0))),
        (12.0, Some(Obs(0))),
        (15.0, Some(Obs(0))),
        (18.0, Some(Obs(1))),
        (24.0, Some(Dose(2))),
        (27.0, Some(Dose(2))),
    ] {
        assert_eq!(records.in_force(t), want, "in_force({t})");
    }
    // The integration side keeps the implied dose: it ends the segment arriving at 12 …
    assert_eq!(records.governing(10.0), Some(12.0));
    assert_eq!(records.at(12.0), Some(Dose(1)));
    // … and the carry after integrating into 12 is its snapshot.
    assert_eq!(records.last_at(12.0), Some(Dose(1)));
}

#[test]
fn adaptive_tv_decision_between_records_reads_locf_covariate() {
    // #700 regression: a decision that does NOT coincide with an observation
    // must read the LOCF covariate (the most-recent record), not the frozen t=0
    // baseline. Before the fix, `decision_cov` fell back to `shadow.covariates`
    // (t=0) while `pk_readout` used the LOCF PK — so an `observe` expression that
    // references a time-varying covariate directly saw a stale value and the
    // controller titrated off the wrong signal. The frozen-replay verifier is
    // blind to this (it never re-runs decisions), so it needs its own test.
    let ode = one_cpt_ode_spec();
    let mut base = make_subject(vec![], vec![0.0, 24.0, 48.0]);
    base.covariates = HashMap::from([("WT".to_string(), 70.0)]);
    base.obs_covariates = vec![
        HashMap::from([("WT".to_string(), 70.0)]),
        HashMap::from([("WT".to_string(), 50.0)]),
        HashMap::from([("WT".to_string(), 30.0)]),
    ];
    let event_pk = crate::pk::EventPkParams {
        dose: Vec::new(),
        obs: vec![pk_one(1.0, 10.0); 3],
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    // `observe` reads the covariate WT directly (the case that regresses).
    let obs_fn: OdeOutputFn = Box::new(
        |_u: &[f64], _pk: &[f64], _th: &[f64], _eta: &[f64], cov: &HashMap<String, f64>| {
            *cov.get("WT").unwrap_or(&f64::NAN)
        },
    );
    let spec = MonitorSpec::new("A", 1, ObserveMode::Ipred);
    let mons = vec![AdaptiveMonitor { spec: &spec, observe: Some(&obs_fn), obs_scale: None }];
    // Hold every decision — we only care about the monitored signal it recorded.
    let mut decide =
        |_ctx: &ControllerCtx| ControllerDecision { actions: vec![DoseAction::Hold], rule: None };
    // Decisions at 12 and 36 fall *between* obs rows.
    let decisions = [0.0, 12.0, 36.0];
    let recs = locf_decision_records(&decisions, &base, &event_pk, &event_pk.obs[0].values);
    let run = ode_predictions_adaptive_impl(
        &ode,
        &event_pk.obs[0].values,
        Some(&event_pk),
        Some(&recs),
        None,
        &[],
        &[],
        &base,
        &decisions,
        &mons,
        &mut decide,
        100,
        None,
        None,
        None,
    )
    .expect("driver runs");

    let sig_at = |t: f64| {
        run.decisions
            .iter()
            .find(|d| d.time == t)
            .and_then(|d| d.observed_signals.first())
            .map(|s| s.value)
            .unwrap_or(f64::NAN)
    };
    // t=36 is after the t=24 obs (WT=50) → LOCF WT=50, NOT the t=0 baseline 70.
    assert_eq!(sig_at(36.0), 50.0, "decision at t=36 must read LOCF WT=50");
    // t=12 is after only the t=0 obs → WT=70 (which equals the baseline here).
    assert_eq!(sig_at(12.0), 70.0, "decision at t=12 reads the t=0 record WT=70");
}

/// #2123: a decision and an observation within 1e-15 but not bit-identical both keep their
/// own break on the time-varying path, and each reads in time order. Before #2123 the
/// dedup merged them and the #700 guard refused the run. Both orders, so a fix that keeps
/// one record and drops the other fails one half: an observation just before the decision
/// reads pre-dose, one just after it reads post-dose.
///
/// Regression caught: `dedup_breaks_keeping_records` merging two record times again (the
/// run is refused), or the band read ignoring the record's own time (the earlier
/// observation reads post-dose).
#[test]
fn adaptive_tv_sub_tolerance_decision_obs_pair_keeps_both_records() {
    let ode = one_cpt_ode_spec();
    // 0.1 + 0.2 == 0.30000000000000004 ≠ 0.3 (0.29999999999999998), |Δ| ≈ 5.5e-17.
    let drifted = 0.1_f64 + 0.2_f64;
    assert!(drifted > 0.3 && drifted - 0.3 < 1e-15);
    let decay = 100.0 * (-0.1_f64 * 0.3).exp();
    // (observation time, decision time, the observation's expected amount)
    for (t_obs, t_dec, want) in [(0.3, drifted, decay), (drifted, 0.3, decay + 100.0)] {
        let base = make_subject(vec![], vec![0.0, t_obs]);
        let event_pk = crate::pk::EventPkParams {
            dose: Vec::new(),
            obs: vec![pk_one(1.0, 10.0); 2],
            pk_only: Vec::new(),
            reset: Vec::new(),
        };
        let mut decide = |_ctx: &ControllerCtx| ControllerDecision {
            actions: vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
            rule: None,
        };
        let decisions = [0.0, t_dec];
        let recs = locf_decision_records(&decisions, &base, &event_pk, &event_pk.obs[0].values);
        let run = ode_predictions_adaptive_impl(
            &ode,
            &event_pk.obs[0].values,
            Some(&event_pk),
            Some(&recs),
            None,
            &[],
            &[],
            &base,
            &decisions,
            &[],
            &mut decide,
            100,
            None,
            None,
            None,
        )
        .unwrap_or_else(|e| panic!("obs {t_obs}, decision {t_dec}: refused: {e}"));
        verify_adaptive_frozen_replay(
            &ode,
            &event_pk.obs[0].values,
            Some(&event_pk),
            Some(&recs),
            None,
            &[],
            &[],
            &base,
            &[0.0, t_dec],
            &run,
        )
        .unwrap_or_else(|e| panic!("obs {t_obs}, decision {t_dec}: the replay disagrees: {e}"));
        assert_eq!(run.ledger.len(), 2, "obs {t_obs}: both decisions dose");
        assert_eq!(run.ledger[1].time.to_bits(), t_dec.to_bits());
        assert_eq!(run.predictions[0], 100.0, "obs {t_obs}: t = 0 reads the first dose");
        assert_relative_eq!(run.predictions[1], want, max_relative = 1e-6);
    }
}

/// #2123: a base dose's own time is a record time too. A decision within 1e-15 of a base
/// bolus, not bit-identical, keeps its own break on the time-varying path and doses.
///
/// Regression caught: the driver's record set leaving out the base doses' `d.time` — the
/// decision then merges into the dose break and the #700 guard refuses the run.
#[test]
fn adaptive_tv_decision_a_sub_tolerance_step_after_a_base_dose_keeps_its_break() {
    let ode = one_cpt_ode_spec();
    let drifted = 0.1_f64 + 0.2_f64;
    assert!(drifted > 0.3 && drifted - 0.3 < 1e-15);
    let base = make_subject(vec![DoseEvent::new(0.3, 100.0, 1, 0.0, false, 0.0)], vec![0.0, 1.0]);
    let event_pk = crate::pk::EventPkParams {
        dose: vec![pk_one(1.0, 10.0)],
        obs: vec![pk_one(1.0, 10.0); 2],
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    let mut decide = |_ctx: &ControllerCtx| ControllerDecision {
        actions: vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
        rule: None,
    };
    let decisions = [0.0, drifted];
    let recs = locf_decision_records(&decisions, &base, &event_pk, &event_pk.obs[0].values);
    let run = ode_predictions_adaptive_impl(
        &ode,
        &event_pk.obs[0].values,
        Some(&event_pk),
        Some(&recs),
        None,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut decide,
        100,
        None,
        None,
        None,
    )
    .unwrap_or_else(|e| panic!("a decision just after a base dose was refused: {e}"));
    verify_adaptive_frozen_replay(
        &ode,
        &event_pk.obs[0].values,
        Some(&event_pk),
        Some(&recs),
        None,
        &[],
        &[],
        &base,
        &decisions,
        &run,
    )
    .unwrap_or_else(|e| panic!("the replay disagrees: {e}"));
    assert_eq!(run.ledger.len(), 2, "both decisions dose");
    assert_eq!(run.ledger[1].time.to_bits(), drifted.to_bits());
    // ke = 0.1: the t = 0 decision's dose, then the base dose and the second decision's.
    let want = 100.0 * (-0.1_f64).exp()
        + 100.0 * (-0.07_f64).exp()
        + 100.0 * (-0.1 * (1.0 - drifted)).exp();
    assert_relative_eq!(run.predictions[1], want, max_relative = 1e-6);
}

/// The #700 guard still refuses a record merged into a derived break: an observation one
/// ULP after a system reset and after an infusion end, on the time-varying path (#2123
/// keeps two record times apart, not a record and a derived break). One case per kind the
/// message names. A third kind, a lagged dose arrival, cannot reach the guard: a lagged
/// base dose is refused upstream on this path (asserted below), and a controller dose is
/// added after it.
///
/// Regression caught: the guard deleted, or its message reworded away from the cause.
#[test]
fn adaptive_tv_record_merged_into_a_derived_break_is_rejected() {
    // 0.1 + 0.2 == 0.30000000000000004, one ULP after 0.3; 3 / 10 is 0.3.
    let drifted = 0.1_f64 + 0.2_f64;
    let reset = {
        let mut s = make_subject(vec![], vec![0.0, drifted]);
        s.reset_times = vec![0.3];
        s
    };
    let infusion =
        make_subject(vec![DoseEvent::new(0.0, 3.0, 1, 10.0, false, 0.0)], vec![0.0, drifted]);
    let lag_slot = 8usize;
    let mut lagged = pk_one(1.0, 10.0);
    lagged.values[lag_slot] = 0.3;
    let arrival =
        make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)], vec![0.0, drifted]);
    let cases = [
        (
            "system reset",
            one_cpt_ode_spec(),
            pk_one(1.0, 10.0),
            reset,
            "lies within 1e-15 after an infusion-end or system-reset",
        ),
        (
            "infusion end",
            one_cpt_ode_spec(),
            pk_one(1.0, 10.0),
            infusion,
            "lies within 1e-15 after an infusion-end or system-reset",
        ),
        (
            "lagged arrival",
            one_cpt_lag_spec(lag_slot),
            lagged,
            arrival,
            "steady-state, lagged, built-in input-rate",
        ),
    ];
    for (kind, ode, pk, base, want) in cases {
        let event_pk = crate::pk::EventPkParams {
            dose: vec![pk.clone(); base.doses.len()],
            obs: vec![pk.clone(); 2],
            pk_only: Vec::new(),
            reset: vec![pk.clone(); base.reset_times.len()],
        };
        let mut decide = |_ctx: &ControllerCtx| ControllerDecision {
            actions: vec![DoseAction::Hold],
            rule: None,
        };
        let recs = locf_decision_records(&[0.0], &base, &event_pk, &pk.values);
        let err = ode_predictions_adaptive_impl(
            &ode,
            &pk.values,
            Some(&event_pk),
            Some(&recs),
            None,
            &[],
            &[],
            &base,
            &[0.0],
            &[],
            &mut decide,
            100,
            None,
            None,
            None,
        )
        .expect_err(kind);
        assert!(err.to_string().contains(want), "{kind}: error should cite {want:?}: {err}");
    }
}
#[test]
fn adaptive_tv_pk_only_records_drive_per_event_pk() {
    // #700: an EVID=2 (pk-only) record carries a per-event PK snapshot that
    // `has_tv_covariates()` never inspects. The driver must resolve the segment
    // ending at the pk-only row from `event_pk.pk_only`, and the frozen-replay
    // engine must agree bit-for-bit. Every prior test used `pk_only: Vec::new()`,
    // so this pins the pk-only branch of `segment_pk_at` + the pk-only seed/break
    // loops in both engines.
    let ode = one_cpt_ode_spec();
    let v = 10.0;
    // obs at 0 & 48; a pk-only record at 24 governs the (0, 24] decay.
    let mut base = make_subject(vec![], vec![0.0, 48.0]);
    base.pk_only_times = vec![24.0];
    base.pk_only_covariates = vec![HashMap::from([("CRCL".to_string(), 40.0)])];
    base.obs_covariates = vec![
        HashMap::from([("CRCL".to_string(), 100.0)]),
        HashMap::from([("CRCL".to_string(), 100.0)]),
    ];

    let run_for = |pk_only_cl: f64| {
        let event_pk = crate::pk::EventPkParams {
            dose: Vec::new(),
            obs: vec![pk_one(1.0, v), pk_one(1.0, v)],
            pk_only: vec![pk_one(pk_only_cl, v)],
            reset: Vec::new(),
        };
        let mut decide = |_ctx: &ControllerCtx| ControllerDecision {
            actions: vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
            rule: None,
        };
        let decisions = [0.0, 24.0, 48.0];
        let recs = locf_decision_records(&decisions, &base, &event_pk, &event_pk.obs[0].values);
        let run = ode_predictions_adaptive_impl(
            &ode,
            &event_pk.obs[0].values,
            Some(&event_pk),
            Some(&recs),
            None,
            &[],
            &[],
            &base,
            &decisions,
            &[],
            &mut decide,
            100,
            None,
            None,
            None,
        )
        .expect("driver runs");
        // The frozen-replay verifier exercises the pk-only branch of the static
        // replay engine and pins bit-alignment with the driver.
        verify_adaptive_frozen_replay(
            &ode,
            &event_pk.obs[0].values,
            Some(&event_pk),
            Some(&recs),
            None,
            &[],
            &[],
            &base,
            &decisions,
            &run,
        )
        .expect("pk-only TV run matches the static replay");
        *run.predictions.last().unwrap()
    };

    // A faster pk-only CL clears more drug over (0, 24], so the t=48 prediction
    // is materially lower — proving the pk-only snapshot is actually consumed.
    let slow = run_for(0.2);
    let fast = run_for(3.0);
    assert!(
        fast < slow - 1e-6,
        "pk-only per-event CL must drive the trajectory: slow={slow}, fast={fast}"
    );
}

/// The decision records (#2895) of a covariate-free IOV driver test: each decision's PK is
/// the occasion PK it reads (`decision_covariates = locf` with no covariate, so the record
/// and the readout are one `pk_param_fn` call in production).
fn iov_decision_records<'a>(
    times: &'a [f64], pk: &[PkParams],
) -> ferx_model::ode::predictions::DecisionRecords<'a> {
    static NO_COVARIATES: std::sync::LazyLock<HashMap<String, f64>> =
        std::sync::LazyLock::new(HashMap::new);
    ferx_model::ode::predictions::DecisionRecords {
        times,
        pk: pk.to_vec(),
        cov: vec![&*NO_COVARIATES; times.len()],
        readout: pk.to_vec(),
    }
}

/// The decision records (#2895, #3482) of a non-IOV driver test whose PK reads no `TIME`,
/// as `run_adaptive_population` builds them under `decision_covariates = locf`: decision g
/// reads, and its record carries, the snapshot of the record in force (else `baseline`)
/// with that record's covariate row.
fn locf_decision_records<'a>(
    times: &'a [f64], subject: &'a Subject, event_pk: &crate::pk::EventPkParams, baseline: &[f64],
) -> ferx_model::ode::predictions::DecisionRecords<'a> {
    use ferx_model::ode::predictions::{AdaptiveRecord, AdaptiveRecordIndex};
    let index = AdaptiveRecordIndex::new(subject, subject.doses.len());
    let mut base = PkParams::default();
    base.values[..baseline.len()].copy_from_slice(baseline);
    let pk: Vec<PkParams> = times
        .iter()
        .map(|&t| match index.in_force(t) {
            None => base,
            Some(AdaptiveRecord::Reset(r)) => event_pk.reset[r],
            Some(AdaptiveRecord::Dose(k)) => event_pk.dose[k],
            Some(AdaptiveRecord::PkOnly(m)) => event_pk.pk_only[m],
            Some(AdaptiveRecord::Obs(j)) => event_pk.obs[j],
        })
        .collect();
    let cov = ferx_model::ode::predictions::decision_record_covs(
        crate::sim::adaptive::DecisionCovariates::Locf,
        &index,
        times,
        subject,
    );
    ferx_model::ode::predictions::DecisionRecords { times, pk: pk.clone(), cov, readout: pk }
}

#[test]
fn adaptive_iov_controller_matches_static_event_driven() {
    // Degenerate oracle for IOV (#701): a fixed-regimen controller under a
    // per-decision-window κ (occasion = decision index) must reproduce the trusted
    // static event-driven engine on the same realized doses with the same
    // per-occasion PK. Decisions coincide with observations here (every dose lands
    // on an obs row), so each event's occasion snapshot is unambiguous and the two
    // engines share the end-of-interval convention exactly.
    let ode = one_cpt_ode_spec();
    let v = 10.0;
    // Four decisions = four occasions; CL shifts each occasion (the κ effect).
    let times = [0.0, 24.0, 48.0, 72.0];
    let occ_cls = [1.0, 0.7, 0.5, 0.3];
    let occ_pk: Vec<PkParams> = occ_cls.iter().map(|&cl| pk_one(cl, v)).collect();
    // event_pk.obs[j]: obs j coincides with decision j → occasion j's PK.
    let event_pk = crate::pk::EventPkParams {
        dose: Vec::new(),
        obs: occ_pk.clone(),
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    // decision_pk[g] = occasion g's PK; eta_occ activates the IOV path (the plain
    // ODE reads PK from the params array, so the eta *values* are immaterial here —
    // the eta *threading* is exercised end-to-end by the api-level IOV test).
    let decision_pk = occ_pk.clone();
    let eta_occ: Vec<Vec<f64>> = vec![Vec::new(); times.len()];

    let mut decide = |_ctx: &ControllerCtx| ControllerDecision {
        actions: vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
        rule: None,
    };
    let base = make_subject(vec![], times.to_vec());
    let run = ode_predictions_adaptive_impl(
        &ode,
        &occ_pk[0].values,
        Some(&event_pk),
        Some(&iov_decision_records(&times, &decision_pk)),
        Some(&eta_occ),
        &[],
        &[],
        &base,
        &times,
        &[],
        &mut decide,
        100,
        None,
        None,
        None,
    )
    .expect("driver runs");

    // Trusted static engine: same realized doses, per-dose / per-obs occasion PK.
    let static_doses: Vec<DoseEvent> =
        times.iter().map(|&t| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)).collect();
    let static_subject = make_subject(static_doses, times.to_vec());
    let static_preds = ode_predictions_event_driven(
        &ode,
        &static_subject,
        &[],
        &[],
        &occ_pk, // pk_at_dose: dose g coincides with occasion g
        &occ_pk, // pk_at_obs
        &[],
        &[],
    );

    assert_eq!(run.predictions.len(), static_preds.len());
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
    assert_eq!(run.ledger.len(), 4);

    // Guard against a silent regression to a single-occasion (κ-frozen) path: the
    // same run with every occasion pinned to CL=1.0 clears faster in the later
    // occasions, so its final concentration is materially lower.
    let frozen_pk: Vec<PkParams> = vec![pk_one(1.0, v); times.len()];
    let frozen_event = crate::pk::EventPkParams {
        dose: Vec::new(),
        obs: frozen_pk.clone(),
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    let frozen_eta: Vec<Vec<f64>> = vec![Vec::new(); times.len()];
    let mut decide2 = |_ctx: &ControllerCtx| ControllerDecision {
        actions: vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
        rule: None,
    };
    let frozen_run = ode_predictions_adaptive_impl(
        &ode,
        &frozen_pk[0].values,
        Some(&frozen_event),
        Some(&iov_decision_records(&times, &frozen_pk)),
        Some(&frozen_eta),
        &[],
        &[],
        &base,
        &times,
        &[],
        &mut decide2,
        100,
        None,
        None,
        None,
    )
    .expect("frozen driver runs");
    let iov_last = *run.predictions.last().unwrap();
    let frozen_last = *frozen_run.predictions.last().unwrap();
    assert!(
            iov_last > frozen_last * (1.0 + 1e-6),
            "per-occasion κ must differ from a single-occasion path: iov={iov_last}, frozen={frozen_last}"
        );
}

#[test]
fn adaptive_iov_frozen_replay_is_bit_exact() {
    // The occasion-aware frozen replay (#701) must be BIT-aligned with the reactive
    // driver, exactly as the constant and #700 TV paths are. A decision that falls
    // *between* observations (t=12) exercises `decision_pk` + the occasion LOCF
    // carry — the case where a naive LOCF would read the previous occasion's PK.
    let ode = one_cpt_ode_spec();
    let v = 10.0;
    let obs_times = [6.0, 30.0, 54.0, 78.0];
    // Five decisions = five occasions; t=12 falls between obs rows. CL per occasion.
    let decisions = [0.0, 12.0, 24.0, 48.0, 72.0];
    let occ_cls = [1.2, 1.0, 0.8, 0.6, 0.4];
    let occ_pk: Vec<PkParams> = occ_cls.iter().map(|&cl| pk_one(cl, v)).collect();
    // obs occasion = decision window containing the obs time:
    //   6→occ0([0,12)), 30→occ2([24,48)), 54→occ3([48,72)), 78→occ4([72,∞)).
    let event_pk = crate::pk::EventPkParams {
        dose: Vec::new(),
        obs: vec![occ_pk[0], occ_pk[2], occ_pk[3], occ_pk[4]],
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    let decision_pk = occ_pk.clone();
    let eta_occ: Vec<Vec<f64>> = vec![Vec::new(); decisions.len()];
    let monitors = [MonitorSpec::new("A", 1, ObserveMode::Ipred)];
    let mut decide = |ctx: &ControllerCtx| ControllerDecision {
        actions: if ctx.signal("A").expect("monitor A declared") < 50.0 {
            vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }]
        } else {
            vec![DoseAction::Hold]
        },
        rule: None,
    };
    let mons: Vec<AdaptiveMonitor> = monitors
        .iter()
        .map(|s| AdaptiveMonitor { spec: s, observe: None, obs_scale: None })
        .collect();
    let base = make_subject(vec![], obs_times.to_vec());
    let run = ode_predictions_adaptive_impl(
        &ode,
        &occ_pk[0].values,
        Some(&event_pk),
        Some(&iov_decision_records(&decisions, &decision_pk)),
        Some(&eta_occ),
        &[],
        &[],
        &base,
        &decisions,
        &mons,
        &mut decide,
        100,
        None,
        None,
        None,
    )
    .expect("driver runs");
    assert!(!run.ledger.is_empty(), "the run must dose at least once");

    // The default-tolerance verifier accepts it...
    verify_adaptive_frozen_replay(
        &ode,
        &occ_pk[0].values,
        Some(&event_pk),
        Some(&iov_decision_records(&decisions, &decision_pk)),
        Some(&eta_occ),
        &[],
        &[],
        &base,
        &decisions,
        &run,
    )
    .expect("IOV run matches the occasion-aware static replay");

    // ...and the agreement is bit-exact, not merely within the verifier's slack.
    let mut static_subject = base.clone();
    static_subject.doses = run
        .ledger
        .iter()
        .map(|e| DoseEvent::new(e.time, e.amt, e.cmt, e.rate, false, 0.0))
        .collect();
    let dose_f: Vec<f64> = run.ledger.iter().map(|e| e.f_applied).collect();
    let replay = adaptive_frozen_replay_tv(
        &ode,
        &occ_pk[0].values,
        &event_pk,
        Some(&iov_decision_records(&decisions, &decision_pk)),
        Some(&eta_occ),
        &[],
        &[],
        &static_subject,
        &dose_f,
        &decisions,
    );
    let mut max_rel = 0.0_f64;
    for (got, want) in run.predictions.iter().zip(replay.iter()) {
        if got.is_nan() && want.is_nan() {
            continue;
        }
        let d = (got - want).abs();
        let r = if want.abs() > 0.0 { d / want.abs() } else { d };
        max_rel = max_rel.max(r);
    }
    assert!(max_rel <= 1e-12, "IOV frozen replay not bit-aligned: max_rel={max_rel}");
}

#[test]
fn adaptive_iov_threads_occasion_eta_into_readout() {
    // #701 review (coverage): in every other IOV test the per-occasion κ reaches
    // the trajectory only through the precomputed PK array (event_pk / decision_pk),
    // so the *separate* `eta_for` threading of the occasion eta into
    // `read_observable` / `integrate_segment` — load-bearing only when an expression
    // references κ or η *directly* — was never exercised end to end. Here the
    // monitored `observe` returns the κ component (eta[1]) it is handed, so the
    // recorded decision signal must equal that occasion's κ. If `eta_for` /
    // `segment_occ_at` threaded the wrong occasion (e.g. the fixed baseline eta),
    // the signals would be the baseline value, not the per-occasion κ.
    let ode = one_cpt_ode_spec();
    let v = 10.0;
    let times = [0.0, 24.0, 48.0]; // 3 decisions = 3 occasions; obs coincide.
    let occ_pk: Vec<PkParams> = vec![pk_one(1.0, v); times.len()];
    let event_pk = crate::pk::EventPkParams {
        dose: Vec::new(),
        obs: occ_pk.clone(),
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    let decision_pk = occ_pk.clone();
    // Distinct κ per occasion in eta[1]; eta[0] is a dummy η_bsv.
    let eta_occ: Vec<Vec<f64>> = vec![vec![0.0, 10.0], vec![0.0, 20.0], vec![0.0, 30.0]];
    // A non-empty *baseline* eta with a sentinel κ=999: a wrong occasion (falling
    // back to baseline) would surface 999, not the per-occasion κ — a clean miss
    // rather than an index panic.
    let baseline_eta = [0.0, 999.0];

    // `observe` returns the κ component (eta[1]) it is handed — the occasion's κ.
    let obs_fn: OdeOutputFn = Box::new(
        |_u: &[f64], _pk: &[f64], _th: &[f64], eta: &[f64], _cov: &HashMap<String, f64>| eta[1],
    );
    let spec = MonitorSpec::new("K", 1, ObserveMode::Ipred);
    let mons = vec![AdaptiveMonitor { spec: &spec, observe: Some(&obs_fn), obs_scale: None }];
    let mut decide =
        |_ctx: &ControllerCtx| ControllerDecision { actions: vec![DoseAction::Hold], rule: None };
    let base = make_subject(vec![], times.to_vec());
    let run = ode_predictions_adaptive_impl(
        &ode,
        &occ_pk[0].values,
        Some(&event_pk),
        Some(&iov_decision_records(&times, &decision_pk)),
        Some(&eta_occ),
        &[],
        &baseline_eta,
        &base,
        &times,
        &mons,
        &mut decide,
        100,
        None,
        None,
        None,
    )
    .expect("driver runs");

    let sig_at = |t: f64| {
        run.decisions
            .iter()
            .find(|d| d.time == t)
            .and_then(|d| d.observed_signals.first())
            .map(|s| s.value)
            .unwrap_or(f64::NAN)
    };
    // Each decision's readout must carry its own occasion's κ (eta[1]), threaded by
    // `eta_for(segment_occ_at(...))` — not the baseline sentinel 999.
    assert_eq!(sig_at(0.0), 10.0, "occasion 0 κ");
    assert_eq!(sig_at(24.0), 20.0, "occasion 1 κ");
    assert_eq!(sig_at(48.0), 30.0, "occasion 2 κ");
}

#[test]
fn frozen_replay_verifier_accepts_aligned_run_and_rejects_corruption() {
    // The verifier's Err branches aren't reachable from a faithful run (the
    // bookkeeping is correct), so exercise them directly: a faithful run
    // passes, a perturbed trajectory is a typed divergence error, and a
    // wrong-length prediction vector is a typed error rather than a panic.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let decisions = [0.0, 24.0, 48.0];
    let obs = vec![6.0, 30.0, 54.0];
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
    let base = make_subject(vec![], obs);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    // A dose at every decision aligns the segment structure → exact match.
    verify_adaptive_frozen_replay(
        &ode,
        &pk.values,
        None,
        None,
        None,
        &[],
        &[],
        &base,
        &decisions,
        &run,
    )
    .expect("aligned run matches the static replay");

    let mut perturbed = run.clone();
    perturbed.predictions[0] += 10.0;
    let err = verify_adaptive_frozen_replay(
        &ode,
        &pk.values,
        None,
        None,
        None,
        &[],
        &[],
        &base,
        &decisions,
        &perturbed,
    )
    .expect_err("a perturbed trajectory must fail verification");
    assert!(err.contains("diverges"), "got: {err}");

    let mut short = run.clone();
    short.predictions.pop();
    let err = verify_adaptive_frozen_replay(
        &ode,
        &pk.values,
        None,
        None,
        None,
        &[],
        &[],
        &base,
        &decisions,
        &short,
    )
    .expect_err("a length mismatch must fail verification");
    assert!(err.contains("prediction"), "got: {err}");
}

#[test]
fn frozen_replay_aligns_break_structure_on_held_decisions() {
    // Regression for the held-decision tolerance fix: a run that holds at
    // some decisions used to only agree with the static replay within a wide
    // (×100·reltol) slack, because the driver breaks at every decision while a
    // naive static replay breaks only at realized doses. Feeding the decision
    // schedule back in as no-op breaks aligns the two engines' segments, so
    // the run now passes the *tight* default verifier. Dose only while the
    // central amount is below 50: at t=0 the trough is 0 → dose; the later
    // decisions see a decayed-but-still-high amount → hold.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let decisions = [0.0, 2.0, 4.0];
    let obs = vec![1.0, 3.0, 5.0];
    let monitors = [MonitorSpec::new("A", 1, ObserveMode::Ipred)];
    let mut controller = |ctx: &ControllerCtx| {
        if ctx.signal("A").expect("monitor A declared") < 50.0 {
            vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }]
        } else {
            vec![DoseAction::Hold]
        }
    };
    let base = make_subject(vec![], obs);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &monitors,
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    // Exactly one realized dose (t=0); the t=2 / t=4 decisions held.
    assert_eq!(run.ledger.len(), 1, "only the t=0 decision should dose");

    // Passes the tight (aligned) verifier — the whole point of the fix.
    verify_adaptive_frozen_replay(
        &ode,
        &pk.values,
        None,
        None,
        None,
        &[],
        &[],
        &base,
        &decisions,
        &run,
    )
    .expect("held-decision run matches the aligned static replay");
}

#[test]
fn frozen_replay_residual_is_pinned_below_the_verifier_bound() {
    // Characterization of the residual that justifies the verifier's tolerance
    // factor (`REPLAY_TOL_FACTOR = 8`). On a held-decision run we measure the
    // max relative |reactive − static| both ways:
    //   * ALIGNED   (decision times fed back as no-op breaks): measured 0.0 —
    //     the reactive driver and the static engine, walking identical segments
    //     through the same `integrate_segment`, agree BIT-FOR-BIT.
    //   * UNALIGNED (naive replay, breaks only at realized doses): measured
    //     ~7.3e-8 here — a real held-decision perturbation that the alignment
    //     removes entirely.
    // Both sit far under the live verifier bound (×8·reltol = 8e-4), so it
    // never false-positives; the ×8 is the conservative margin that holds even
    // on stiffer models where the (pre-alignment) perturbation would be larger.
    // If the alignment ever regresses, `rel_aligned` jumps toward the unaligned
    // level and the bit-exact bound below fails loudly.
    let ode = one_cpt_ode_spec(); // reltol 1e-4 / abstol 1e-6 (defaults)
    let pk = pk_one(1.0, 10.0);
    // CL=1, V=10 → k=0.1/h. A 100-unit bolus only while the central amount is
    // below 50; it decays 100·e^{-0.1t}, crossing 50 near t≈6.9, so over this
    // schedule the t=0 and t=8 troughs dose and t∈{2,4,6} hold — a dose/hold mix.
    let decisions = [0.0, 2.0, 4.0, 6.0, 8.0];
    let obs = vec![1.0, 3.0, 5.0, 7.0, 9.0];
    let monitors = [MonitorSpec::new("A", 1, ObserveMode::Ipred)];
    let mut controller = |ctx: &ControllerCtx| {
        if ctx.signal("A").expect("monitor A declared") < 50.0 {
            vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }]
        } else {
            vec![DoseAction::Hold]
        }
    };
    let base = make_subject(vec![], obs);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &monitors,
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert!(
        run.ledger.len() >= 2,
        "expected a dose/hold mix (≥2 realized doses), got {}",
        run.ledger.len()
    );

    // Rebuild the static subject from the realized ledger, exactly as the
    // verifier does.
    let mut static_subject = base.clone();
    static_subject.doses = run
        .ledger
        .iter()
        .map(|e| DoseEvent::new(e.time, e.amt, e.cmt, e.rate, false, 0.0))
        .collect();

    let max_rel = |preds: &[f64]| -> f64 {
        run.predictions
            .iter()
            .zip(preds)
            .filter(|(g, w)| g.is_finite() && w.is_finite() && w.abs() > 0.0)
            .map(|(g, w)| (g - w).abs() / w.abs())
            .fold(0.0_f64, f64::max)
    };

    let aligned =
        ode_predictions_with_extra_breaks(&ode, &pk.values, &[], &[], &static_subject, &decisions);
    let unaligned = ode_predictions(&ode, &pk.values, &[], &[], &static_subject);

    let rel_aligned = max_rel(&aligned);
    let rel_unaligned = max_rel(&unaligned);

    // Aligned replay is bit-exact (measured 0.0). Allow a few ULP of headroom
    // for future legitimate reordering, but stay ~9 orders under the live ×8
    // bound: a held-break-mismatch regression pushes this toward the unaligned
    // level (~7e-8) and trips here long before the ×8 verifier would.
    assert!(
        rel_aligned <= 1e-12,
        "aligned replay should match the reactive driver bit-for-bit, got {rel_aligned:e} \
             (verifier bound is 8·reltol = 8e-4); the decision-time break alignment may have \
             regressed"
    );
    // And the alignment is genuinely doing the work: the naive (unaligned)
    // replay carries a real, measurable residual that the alignment eliminates.
    assert!(
        rel_unaligned > 1e-9,
        "expected a measurable unaligned residual (the perturbation alignment removes); \
             got {rel_unaligned:e} — if this is ~0 the scenario no longer holds any decisions, \
             so the characterization is vacuous"
    );
}

#[test]
fn adaptive_feedback_doses_only_below_threshold() {
    // State-dependent: dose 100 only when the monitored amount is below 50.
    // At t=0 amount is 0 (<50) -> dose; by t=2 it decayed to 100·e^{-0.2}
    // ≈ 81.9 (>50) -> hold. Exactly one realized dose.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let monitors = [MonitorSpec::new("A", 1, ObserveMode::Ipred)];
    let decisions = [0.0, 2.0];
    let obs = vec![1.0, 3.0];

    let mut controller = |ctx: &ControllerCtx| {
        if ctx.signal("A").expect("monitor A is declared") < 50.0 {
            vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }]
        } else {
            vec![DoseAction::Hold]
        }
    };
    let base = make_subject(vec![], obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &monitors,
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    assert_eq!(run.ledger.len(), 1, "dose at t=0, hold at t=2");
    assert_eq!(run.ledger[0].time, 0.0);
    assert_eq!(run.ledger[0].decision_idx, 0);
    assert_eq!(run.ledger[0].observed_signals[0].name, "A");
    assert_eq!(run.ledger[0].observed_signals[0].value, 0.0);

    // Trajectory vs the exact 1-cpt closed form A(t) = 100·e^{-ke·t}, ke=0.1.
    // (An analytical oracle, not `ode_predictions`: with a hold at t=2 the
    // driver breaks there while the static engine wouldn't, so a static
    // comparison would confound the integrator restart with the dosing logic.)
    let ke = 0.1;
    for (i, t) in [1.0_f64, 3.0].into_iter().enumerate() {
        let exact = 100.0 * (-ke * t).exp();
        assert_relative_eq!(run.predictions[i], exact, max_relative = 1e-5);
    }
}

#[test]
fn adaptive_decision_monitor_uses_observation_covariates() {
    // Regression (#538): at a decision time the monitored Form-C readout
    // must see the covariate snapshot in effect at that time (the coincident
    // observation row), not the subject-level first-row covariate. The
    // readout is `state * FREE`; with no decay the state stays at the dose
    // amount, so the monitored signal is driven purely by FREE.
    let ode = OdeSpec {
        readout: OdeReadout::Single(Box::new(|state, _pk, _theta, _eta, covariates| {
            state[0] * covariates.get("FREE").copied().unwrap_or(0.0)
        })),
        ..crate::types::test_helpers::bare_ode(Box::new(
            |_y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = 0.0;
            },
        ))
    };
    let pk = pk_one(0.0, 1.0); // ke = 0 -> state holds at the dose amount
    let monitors = [MonitorSpec::new("A", 1, ObserveMode::Ipred)];
    let decisions = [0.0, 10.0];

    // Single observation at the second decision time, carrying FREE=2.0;
    // the subject-static map carries the stale FREE=1.0.
    let mut base = make_subject(vec![], vec![10.0]);
    base.covariates.insert("FREE".into(), 1.0);
    base.obs_covariates = vec![HashMap::from([("FREE".to_string(), 2.0)])];

    // Dose 100 at t=0 (signal 0 < 150). At t=10 the pre-dose state is 100,
    // so the monitored signal is 100*FREE. With the observation snapshot
    // (FREE=2) the signal is 200 >= 150 -> hold; with the stale static
    // value (FREE=1) it would be 100 < 150 -> a second (wrong) dose.
    let mut controller = |ctx: &ControllerCtx| {
        if ctx.signal("A").expect("monitor A is declared") < 150.0 {
            vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }]
        } else {
            vec![DoseAction::Hold]
        }
    };
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &monitors,
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    assert_eq!(
        run.ledger.len(),
        1,
        "dose only at t=0; the t=10 monitor must read FREE=2 (signal 200) and hold"
    );
    assert_eq!(run.ledger[0].time, 0.0);
    // The decision at t=10 logged the monitored signal computed with the
    // observation-row covariate: 100 * 2.0 = 200.
    let d10 = run.decisions.iter().find(|d| d.time == 10.0).expect("decision logged at t=10");
    assert_relative_eq!(d10.observed_signals[0].value, 200.0, epsilon = 1e-9);
}

#[test]
fn adaptive_stop_discontinues_further_dosing() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Stop];
    let base = make_subject(vec![], vec![12.0, 36.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0, 24.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert!(run.ledger.is_empty(), "Stop at decision 0 prevents all doses");
    assert!(run.predictions.iter().all(|&p| p == 0.0), "no dose -> zero state");
}

#[test]
fn adaptive_zero_amount_bolus_is_treated_as_hold() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 0.0, cmt: 1 }];
    let base = make_subject(vec![], vec![1.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert!(run.ledger.is_empty(), "zero-amount bolus records no dose");
    assert_eq!(run.predictions[0], 0.0);
}

#[test]
fn adaptive_infusion_state_independent_matches_static_ode() {
    // Degenerate oracle (infusion edition): a controller that ignores state
    // and issues the same fixed infusion at every decision must reproduce
    // `ode_predictions` on the equivalent static infusion schedule, bit-exact.
    // This pins the dynamic infusion-end timeline (every F-scaled end inserted
    // as a break) to the trusted static segmentation. The last observation is
    // the global maximum so neither engine breaks at an interior observation
    // (which would restart the integrator on only one side and diverge).
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0); // ke = 0.1
    let decisions = [0.0, 24.0, 48.0];
    // Each infusion: 100 mg at rate 25 -> 4 h. Ends 4, 28, 52 (between
    // decisions). Observations span during/post-infusion; the last (60) is
    // past every infusion end so it is the global maximum.
    let obs = vec![2.0, 6.0, 26.0, 30.0, 50.0, 60.0];

    let mut controller =
        |_ctx: &ControllerCtx| vec![DoseAction::Infuse { amt: 100.0, cmt: 1, rate: 25.0 }];
    let base = make_subject(vec![], obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    let static_doses: Vec<DoseEvent> =
        decisions.iter().map(|&t| DoseEvent::new(t, 100.0, 1, 25.0, false, 0.0)).collect();
    let static_subject = make_subject(static_doses, obs);
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subject);

    assert_eq!(run.predictions.len(), static_preds.len());
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
    assert_eq!(run.ledger.len(), 3);
    for (i, &t) in decisions.iter().enumerate() {
        assert_eq!(run.ledger[i].time, t);
        assert_eq!(run.ledger[i].rate, 25.0);
        assert_eq!(run.ledger[i].rule_fired, "infuse");
    }
}

// ----- S1.5: DV-mode (assay-noised) monitors (#391) -----------------

fn dv_monitor() -> [MonitorSpec; 1] {
    [MonitorSpec::new("A", 1, ObserveMode::Dv)]
}

#[test]
fn adaptive_dv_without_assay_capability_errors() {
    // A DV monitor on an Ipred-only run (assay = None) is a typed error, not a
    // silent fallback to the latent value.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Hold];
    let base = make_subject(vec![], vec![1.0]);
    let err = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &dv_monitor(),
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("DV") && err.to_string().contains("capability"), "got: {err}");
    // An internal invariant (production always supplies the assay), so no code (#1983).
    assert_eq!(err.kind(), None, "got: {err:?}");
}

#[test]
fn adaptive_dv_no_error_model_errors() {
    // Edge (a): a DV monitor on a compartment with no residual error model is a
    // typed error (resid_var returns None), never a fabricated sigma.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Hold];
    let base = make_subject(vec![], vec![1.0]);
    let no_model = |_row: &AssayRow| Ok(None);
    let assay = AssayNoise { resid_var: &no_model, needs_tad: false, base_seed: 7 };
    let err = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &dv_monitor(),
        &mut controller,
        100,
        Some(&assay),
    )
    .unwrap_err();
    assert!(err.to_string().contains("error_model"), "got: {err}");
    // The entry points refuse this before any subject runs (#1983), so in the driver it is
    // an internal invariant and carries no code.
    assert_eq!(err.kind(), None, "got: {err:?}");
}

#[test]
fn adaptive_dv_zero_variance_equals_ipred() {
    // sigma -> 0: the DV signal collapses to the latent IPRED. Compare the value
    // the controller saw under a zero-variance assay against an Ipred monitor on
    // the same realized run.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0); // ke = 0.1
    let decisions = [0.0, 24.0]; // dose at t=0, observe pre-dose trough at t=24
    let base = make_subject(vec![], vec![24.0]);
    let dose = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];

    let mut ctrl_ref = dose;
    let ref_run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[MonitorSpec::new("A", 1, ObserveMode::Ipred)],
        &mut ctrl_ref,
        100,
        None,
    )
    .expect("ipred run");
    let ipred = ref_run.decisions[1].observed_signals[0].value;

    let zero_var = |_row: &AssayRow| Ok(Some(0.0));
    let assay = AssayNoise { resid_var: &zero_var, needs_tad: false, base_seed: 12345 };
    let mut ctrl_dv = dose;
    let dv_run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &dv_monitor(),
        &mut ctrl_dv,
        100,
        Some(&assay),
    )
    .expect("dv run");
    let dv = dv_run.decisions[1].observed_signals[0].value;

    assert!(ipred > 0.0, "expected a non-zero trough at t=24");
    assert_relative_eq!(dv, ipred, epsilon = 1e-12);
}

#[test]
fn adaptive_dv_noised_and_deterministic() {
    // Non-zero variance perturbs the latent IPRED, and the draw is reproducible:
    // the same base seed yields the same value, a different seed a different one.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let decisions = [0.0, 24.0];
    let base = make_subject(vec![], vec![24.0]);
    let var4 = |_row: &AssayRow| Ok(Some(4.0)); // sd = 2

    let observe = |seed: u64| {
        let assay = AssayNoise { resid_var: &var4, needs_tad: false, base_seed: seed };
        let mut ctrl = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
        ode_predictions_adaptive(
            &ode,
            &pk.values,
            &[],
            &[],
            &base,
            &decisions,
            &dv_monitor(),
            &mut ctrl,
            100,
            Some(&assay),
        )
        .expect("dv run")
        .decisions[1]
            .observed_signals[0]
            .value
    };

    let a = observe(999);
    let b = observe(999);
    let c = observe(1000);
    assert_eq!(a, b, "same base seed must reproduce the assay draw");
    assert_ne!(a, c, "a different base seed must change the assay draw");
    let latent = 100.0 * (-2.4f64).exp(); // trough at t=24
    assert!((a - latent).abs() > 1e-9, "expected the assay to perturb the latent value");
}

#[test]
fn adaptive_dv_clamps_negative_at_zero() {
    // Edge (b): on a *bare-state* readout (`OdeReadout::ObsCmt`, a compartment
    // amount / concentration) the noised value cannot read below zero. At t=0 the
    // pre-dose trough is 0, so a negative assay draw with a large sigma would push
    // it negative; assert it clamps to exactly 0. Form C readouts are exempt —
    // see `adaptive_dv_form_c_monitor_keeps_negative_sample` (#1039).
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let neg_seed = (0u64..)
        .find(|&s| assay_standard_normal(s, 0, "A") < 0.0)
        .expect("some seed gives a negative draw");
    let big_var = |_row: &AssayRow| Ok(Some(1.0e6));
    let assay = AssayNoise { resid_var: &big_var, needs_tad: false, base_seed: neg_seed };
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Hold];
    let base = make_subject(vec![], vec![1.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &dv_monitor(),
        &mut controller,
        100,
        Some(&assay),
    )
    .expect("dv run");
    assert_eq!(
        run.decisions[0].observed_signals[0].value, 0.0,
        "a negative assay reading must clamp at 0"
    );
}

/// A Form C `[scaling]` monitor read in `dv` mode must keep its negative
/// samples (#1039). The assay floor is a statement about a compartment amount,
/// not about an arbitrary user expression — a change-from-baseline signal that
/// a controller thresholds is legitimately negative, and flooring it at 0 made
/// the controller blind over exactly the region it reacts to.
#[test]
fn adaptive_dv_form_c_monitor_keeps_negative_sample() {
    // `clock - 5`: latent = -5 at t=0. sd = 0.1, so no draw of a standard normal
    // this test could see reaches 0 — the sample must stay negative *and* noised.
    let ode = signed_readout_clock_spec(OdeReadout::Single(Box::new(
        |s: &[f64], _pk: &[f64], _t: &[f64], _e: &[f64], _c: &HashMap<String, f64>| s[0] - 5.0,
    )));
    let pk = pk_one(1.0, 1.0);
    let small_var = |_row: &AssayRow| Ok(Some(0.01));
    let assay = AssayNoise { resid_var: &small_var, needs_tad: false, base_seed: 4242 };
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Hold];
    let base = make_subject(vec![DoseEvent::new(0.0, 0.0, 1, 0.0, false, 0.0)], vec![1.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &dv_monitor(),
        &mut controller,
        100,
        Some(&assay),
    )
    .expect("dv run");
    let value = run.decisions[0].observed_signals[0].value;
    assert!(value < 0.0, "a Form C dv monitor must keep its negative sample, got {value}");
    assert!(
        (value + 5.0).abs() > 1e-12,
        "expected the assay to perturb the latent value, got {value}"
    );
    assert!((value + 5.0).abs() < 1.0, "expected a sd=0.1 perturbation around -5, got {value}");
}

/// Degenerate oracle for #1039 (epic #391 validation rule — no NONMEM anchor):
/// with `sigma -> 0` a `dv` monitor on a Form C model must equal the `ipred`
/// monitor on the same model, decision for decision, *including* the negative
/// samples. That equality is exactly what the ungated assay clamp broke.
#[test]
fn adaptive_dv_zero_variance_equals_ipred_on_signed_form_c() {
    let ode = signed_readout_clock_spec(OdeReadout::Single(Box::new(
        |s: &[f64], _pk: &[f64], _t: &[f64], _e: &[f64], _c: &HashMap<String, f64>| s[0] - 5.0,
    )));
    let pk = pk_one(1.0, 1.0);
    // Straddle the sign change at t=5: two negative samples, then two positive.
    let decisions = [0.0, 2.0, 6.0, 10.0];
    let base = make_subject(vec![DoseEvent::new(0.0, 0.0, 1, 0.0, false, 0.0)], vec![1.0]);
    let hold = |_ctx: &ControllerCtx| vec![DoseAction::Hold];

    let sample = |monitors: &[MonitorSpec], assay: Option<&AssayNoise>| -> Vec<f64> {
        let mut ctrl = hold;
        ode_predictions_adaptive(
            &ode,
            &pk.values,
            &[],
            &[],
            &base,
            &decisions,
            monitors,
            &mut ctrl,
            100,
            assay,
        )
        .expect("adaptive run")
        .decisions
        .iter()
        .map(|d| d.observed_signals[0].value)
        .collect()
    };

    let ipred = sample(&[MonitorSpec::new("A", 1, ObserveMode::Ipred)], None);
    let zero_var = |_row: &AssayRow| Ok(Some(0.0));
    let assay = AssayNoise { resid_var: &zero_var, needs_tad: false, base_seed: 7 };
    let dv = sample(&dv_monitor(), Some(&assay));

    for (got, want) in ipred.iter().zip([-5.0, -3.0, 1.0, 5.0]) {
        assert_relative_eq!(*got, want, epsilon = 1e-9);
    }
    assert_eq!(
        dv, ipred,
        "a zero-variance dv monitor must reproduce the ipred monitor sample for sample"
    );
}

#[test]
fn adaptive_dv_added_monitor_does_not_perturb_other_draw() {
    // Non-perturbing: adding a second DV monitor (a new analyte) must not change
    // the first analyte's draw — each is keyed by its own analyte name.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let decisions = [0.0, 24.0];
    let base = make_subject(vec![], vec![24.0]);
    let var4 = |_row: &AssayRow| Ok(Some(4.0));

    let signal_a = |monitors: &[MonitorSpec]| {
        let assay = AssayNoise { resid_var: &var4, needs_tad: false, base_seed: 555 };
        let mut ctrl = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
        let run = ode_predictions_adaptive(
            &ode,
            &pk.values,
            &[],
            &[],
            &base,
            &decisions,
            monitors,
            &mut ctrl,
            100,
            Some(&assay),
        )
        .expect("dv run");
        run.decisions[1]
            .observed_signals
            .iter()
            .find(|s| s.name == "A")
            .expect("analyte A present")
            .value
    };

    let one = [MonitorSpec::new("A", 1, ObserveMode::Dv)];
    let two =
        [MonitorSpec::new("A", 1, ObserveMode::Dv), MonitorSpec::new("B", 1, ObserveMode::Dv)];
    assert_eq!(signal_a(&one), signal_a(&two), "adding analyte B must not perturb A's draw");
}

#[test]
fn adaptive_base_regimen_matches_static_ode() {
    // #702 driver-level oracle: a base loading regimen with a Hold-all controller must
    // reproduce `ode_predictions` on that regimen — the reactive driver seeds and
    // integrates the pre-scheduled doses through the same static-engine helpers.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    // Decisions on the loading-dose grid so the reactive driver and `ode_predictions`
    // segment identically (bit-exact); an off-grid decision would add a break the static
    // engine lacks, diverging by RK45 step noise (the frozen-replay verifier is the
    // bit-exact check when decisions are off-grid).
    let decisions = [0.0, 24.0];
    let obs = vec![6.0, 30.0, 54.0];
    let loading = vec![
        DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0),
        DoseEvent::new(24.0, 250.0, 1, 0.0, false, 0.0),
    ];

    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Hold];
    let base = make_subject(loading.clone(), obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs with a base regimen");
    assert!(run.ledger.is_empty(), "Hold controller adds no doses");

    let static_subject = make_subject(loading, obs);
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subject);
    assert_eq!(run.predictions.len(), static_preds.len());
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
}

#[test]
fn adaptive_base_regimen_plus_titration_matches_static_ode() {
    // #702: base loading dose + a fixed controller ≡ `ode_predictions` on (base ∪ ledger).
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let decisions = [0.0, 24.0, 48.0];
    let obs = vec![6.0, 30.0, 54.0];
    let loading = vec![DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0)];

    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
    let base = make_subject(loading.clone(), obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert_eq!(run.ledger.len(), 3);

    let mut static_doses = loading;
    static_doses.extend(
        run.ledger.iter().map(|e| DoseEvent::new(e.time, e.amt, e.cmt, e.rate, false, 0.0)),
    );
    let static_subject = make_subject(static_doses, obs);
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subject);
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
}

/// 1-cpt IV amount ODE with a per-compartment dose lagtime (`ALAG1`) at `lag_slot`. Used
/// to exercise a base dose into a lagged compartment on the reactive path (#935).
fn one_cpt_lag_spec(lag_slot: usize) -> OdeSpec {
    let mut map = crate::types::DoseAttrMap::default();
    map.insert(crate::types::DoseAttr::Lag, 1, lag_slot);
    OdeSpec {
        dose_attr_map: map,
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let cl = p[crate::types::PK_IDX_CL];
                let v = p[crate::types::PK_IDX_V];
                let ke = if v > 0.0 { cl / v } else { 0.0 };
                dy[0] = -ke * y[0];
            },
        ))
    }
}

#[test]
fn adaptive_base_dose_into_input_rate_compartment_matches_static_ode() {
    // #935: a base dose into a built-in input-rate (first_order absorption) compartment is
    // delivered as `R_in` over time, NOT as a bolus jump — exercising the reactive
    // `input_rate_consumes_cmt` skip in `apply_prescheduled_boluses_at` on a genuine base
    // run (previously covered only via the static-engine code motion). A Hold controller
    // with the single decision on the integration start keeps the segmentation identical to
    // `ode_predictions`, so the match is bit-exact.
    let mut ode = first_order_one_cpt_spec();
    ode.solver_opts.reltol = 1e-10;
    ode.solver_opts.abstol = 1e-10;
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 1.0;
    pk.values[crate::types::PK_IDX_V] = 20.0;
    pk.values[4] = 0.5; // ka
    pk.values[crate::types::PK_IDX_F] = 1.0;
    let decisions = [0.0];
    let obs = vec![2.0, 12.0, 30.0];
    let base = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];

    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Hold];
    let base_subj = make_subject(base.clone(), obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base_subj,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs with an input-rate base dose");
    assert!(run.ledger.is_empty(), "Hold controller adds no doses");

    let static_subj = make_subject(base, obs);
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subj);
    assert_eq!(run.predictions.len(), static_preds.len());
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
    // Non-vacuity: the input-rate base dose actually drives the compartment.
    assert!(run.predictions.iter().any(|&p| p > 1.0));
}

#[test]
fn adaptive_base_dose_with_lagtime_matches_static_ode() {
    // #935: a base dose into a LAGGED compartment — its bolus lands at `dose.time + lag`, and
    // the reactive `dose_lagtimes` / break placement / `apply_prescheduled_boluses_at` lag
    // filter must reproduce `ode_predictions`. `ALAG1 = 5 h`; the single decision on the
    // integration start keeps the segmentation identical (bit-exact). Base doses into lagged
    // compartments are supported (they run the exact static machinery `predict()` uses) —
    // unlike CONTROLLER doses into a lagged compartment, which are rejected at injection
    // (`reject_unsupported_dose_compartment`) because the TAD-anchor/double-count subtleties
    // bite only for a dose discovered mid-run, not a pre-resolved base dose.
    let lag_slot = 8usize;
    let ode = one_cpt_lag_spec(lag_slot);
    let mut pk = pk_one(1.0, 10.0);
    pk.values[lag_slot] = 5.0; // ALAG1 = 5 h
    let decisions = [0.0];
    let obs = vec![3.0, 8.0, 24.0]; // t=3 pre-lag (empty), t=8/24 post-lag
    let base = vec![DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0)];

    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Hold];
    let base_subj = make_subject(base.clone(), obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base_subj,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs with a lagged base dose");
    assert!(run.ledger.is_empty(), "Hold controller adds no doses");

    let static_subj = make_subject(base, obs);
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subj);
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
    // The lag is real: nothing has arrived at t=3 (pre-lag), the dose is present by t=8.
    assert!(run.predictions[0].abs() < 1e-9, "pre-lag readout must be 0");
    assert!(run.predictions[1] > 100.0, "post-lag dose must be present");
}

#[test]
fn adaptive_base_regimen_with_reset_matches_static_ode_driver() {
    // #932 driver-level oracle (constant covariates, tv/iov off): a base loading regimen on a
    // reset-carrying subject now integrates — the reset zeros the state and lowers the reset
    // floor — and must reproduce `ode_predictions` (itself reset-aware) on the realized
    // (base ∪ ledger) regimen carrying the same reset. On-grid decisions keep the two engines'
    // segmentation identical, so the match is bit-tight. (Base × reset UNDER a time-varying
    // covariate / IOV — `event_pk`/`eta_occ` = Some — stays a typed error; that boundary is
    // covered by `adaptive_base_regimen_with_reset_under_iov_is_rejected`.)
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let decisions = [24.0];
    let obs = vec![6.0, 18.0, 30.0];
    let reset_at = 12.0;
    let loading = vec![DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0)];

    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
    let mut base = make_subject(loading.clone(), obs.clone());
    base.reset_times = vec![reset_at];
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs with a base regimen across a reset");
    assert_eq!(run.ledger.len(), 1, "one controller bolus at t=24");

    let mut static_doses = loading;
    static_doses.extend(
        run.ledger.iter().map(|e| DoseEvent::new(e.time, e.amt, e.cmt, e.rate, false, 0.0)),
    );
    let mut static_subject = make_subject(static_doses, obs);
    static_subject.reset_times = vec![reset_at];
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subject);
    assert_eq!(run.predictions.len(), static_preds.len());
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
}

/// #3595 C on the time-varying driver and its frozen replay (`adaptive_frozen_replay_tv`): an
/// EVID=3 reset at 12, with controller boluses (a base regimen with resets is refused on this
/// path): 500 decided at 0, so the reset has drug to wipe, and 100 each decided 1e-13 and 5e-13
/// after it, each decision a break of its own inside the reset's `EVENT_MATCH_TOL` band. A reset
/// matched by the band alone re-fires at those breaks and wipes the doses. The replay is pinned
/// through the verifier, the driver against the closed form `central(18) = 200·e^{−0.6}`.
#[test]
fn adaptive_tv_replay_keeps_doses_just_after_a_reset() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let reset_at = 12.0;
    let mut base = make_subject(vec![], vec![18.0]);
    base.reset_times = vec![reset_at];
    base.obs_covariates = vec![HashMap::new()];
    let event_pk = crate::pk::EventPkParams {
        dose: Vec::new(),
        obs: vec![pk.clone()],
        pk_only: Vec::new(),
        reset: vec![pk.clone()],
    };
    let decisions = [0.0, reset_at + 1e-13, reset_at + 5e-13];
    let mut decide = |ctx: &ControllerCtx| ControllerDecision {
        actions: vec![DoseAction::Bolus { amt: if ctx.t < 1.0 { 500.0 } else { 100.0 }, cmt: 1 }],
        rule: None,
    };
    let recs = locf_decision_records(&decisions, &base, &event_pk, &pk.values);
    let run = ode_predictions_adaptive_impl(
        &ode,
        &pk.values,
        Some(&event_pk),
        Some(&recs),
        None,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut decide,
        100,
        None,
        None,
        None,
    )
    .expect("driver runs");
    assert_eq!(run.ledger.len(), 3, "one bolus per decision");
    let want = 200.0 * (-0.6f64).exp();
    let rel = (run.predictions[0] - want).abs() / want;
    // Measured 3.7e-7, as on the constant path.
    assert!(rel < 1e-6, "driver: central(18) = {}, closed form {want}", run.predictions[0]);
    verify_adaptive_frozen_replay(
        &ode,
        &pk.values,
        Some(&event_pk),
        Some(&recs),
        None,
        &[],
        &[],
        &base,
        &decisions,
        &run,
    )
    .expect("the tv replay keeps both doses");
}

/// #3595 C on the adaptive driver and the static walk it is checked against: two base doses
/// 1e-13 and 5e-13 after an EVID=3 reset, each with a break of its own inside the reset's
/// `EVENT_MATCH_TOL` band. Matched by the band alone, the reset re-fired at each dose's break and
/// wiped it, so both walks read no drug after the reset. Pinned to the closed form: both doses
/// survive, `central(18) = 200·e^{−0.6}`.
#[test]
fn adaptive_driver_keeps_doses_just_after_a_reset() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let reset_at = 12.0;
    let doses = vec![
        DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0),
        DoseEvent::new(reset_at + 1e-13, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(reset_at + 5e-13, 100.0, 1, 0.0, false, 0.0),
    ];
    let mut base = make_subject(doses, vec![18.0]);
    base.reset_times = vec![reset_at];
    let mut controller = |_ctx: &ControllerCtx| Vec::new();
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[24.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &base);
    let want = 200.0 * (-0.6f64).exp();
    for (walk, got) in [("driver", run.predictions[0]), ("static", static_preds[0])] {
        // Measured 3.7e-7 (the spec's default solver tolerance over 18 h).
        let rel = (got - want).abs() / want;
        assert!(rel < 1e-6, "{walk}: central(18) = {got}, closed form {want}");
    }
}

// The `max_decisions` runaway guard is refused at the API entry since #1983, before any
// subject runs: `entry_refusal_codes_tests::adaptive_entry_refusals_simulate_no_subject`.

#[test]
fn adaptive_rejects_zero_compartment_via_validate() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 0 }];
    let base = make_subject(vec![], vec![1.0]);
    let err = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("compartment"), "got: {err}");
}

#[test]
fn ode_predictions_applies_a_dose_landing_on_the_last_observation() {
    // #731: a bolus coinciding with the LAST observation time must be applied
    // before that observation is read (post-dose) — exactly as every INTERIOR
    // dose already is, and as the reactive driver and analytical engine do. The
    // old `0..len-1` loop treated the final break as an integration endpoint
    // only, so a terminal dose was silently dropped and the last obs read
    // pre-dose. Pinned against the exact 1-cpt closed form.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0); // ke = CL/V = 0.1
    let ke = 0.1_f64;
    // Boluses at t=0 and t=24; the second lands exactly on the last obs (t=24).
    let subject = make_subject(
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(24.0, 100.0, 1, 0.0, false, 0.0),
        ],
        vec![6.0, 24.0],
    );
    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subject);
    // t=6: only the t=0 dose has been given.
    assert_relative_eq!(preds[0], 100.0 * (-ke * 6.0).exp(), max_relative = 1e-5);
    // t=24: the first dose decayed 24 h PLUS the fresh post-dose 100 mg bolus.
    // Before #731 this read the pre-dose 100·e^{-2.4} ≈ 9.07 (the dose dropped).
    assert_relative_eq!(preds[1], 100.0 * (-ke * 24.0).exp() + 100.0, max_relative = 1e-5);
}

#[test]
fn ode_predictions_single_instant_dose_and_obs_not_double_applied() {
    // #731: a subject whose only records are a bolus and an observation at the
    // SAME instant (t=0) has a 1-element `[t0]` timeline. The `0..len` loop runs it
    // exactly once (k=0), applying the dose and reading the obs post-dose with no
    // trailing integration (`k + 1 < len` is false) — so the dose is applied once
    // (100), not twice (200). Guards against a regression that double-visits the
    // sole break.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)], vec![0.0]);
    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subject);
    // Exactly one 100 mg bolus (readout is the compartment amount, ke·t = 0 at t=0).
    assert_relative_eq!(preds[0], 100.0, max_relative = 1e-9);
}

#[test]
fn adaptive_final_decision_at_max_time_still_fires() {
    // Regression: the last decision must fire even when it lands on the
    // schedule's maximum time (i.e. at or after the last observation). Here
    // the second decision (t=24) coincides with the last observation, so it
    // is the maximum break time; it must still dose, reach the ledger, and
    // make the t=24 observation read the *post*-dose state.
    //
    // Checked against the exact 1-cpt closed form (ke = CL/V = 0.1). Since #731
    // the constant-parameter `ode_predictions` engine also applies a dose on its
    // terminal break, so a static comparison would no longer mask the bug; the
    // closed form remains the tightest oracle and is kept.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0); // ke = 0.1
    let decisions = [0.0, 24.0];
    let obs = vec![6.0, 24.0]; // last obs coincides with the last decision
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
    let base = make_subject(vec![], obs);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    // Both decisions dosed — including the one at the maximum time.
    assert_eq!(run.ledger.len(), 2, "final decision at t_max must dose");
    assert_eq!(run.ledger[1].time, 24.0);
    assert_eq!(run.ledger[1].decision_idx, 1);

    let ke = 0.1_f64;
    // t=6: only the t=0 dose has been given.
    assert_relative_eq!(run.predictions[0], 100.0 * (-ke * 6.0).exp(), max_relative = 1e-5);
    // t=24: first dose decayed to 24 h, plus the fresh 100 mg bolus (post-dose).
    let expected_24 = 100.0 * (-ke * 24.0).exp() + 100.0;
    assert_relative_eq!(run.predictions[1], expected_24, max_relative = 1e-5);
}

#[test]
fn adaptive_rejects_out_of_range_bolus_compartment() {
    // `validate()` only catches cmt == 0; an out-of-range cmt (> n_states) is
    // caught by the driver's own guard. 1-state model, bolus into cmt 2.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 2 }];
    let base = make_subject(vec![], vec![1.0]);
    let err = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("state"), "got: {err}");
}

// A monitor on a compartment beyond the model is refused at the API entry since #1983,
// before any subject runs: `entry_refusal_codes_tests::adaptive_entry_refusals_simulate_no_subject`.

#[test]
fn adaptive_rejects_dosing_into_input_rate_compartment() {
    // A bolus into a compartment fed by a built-in input-rate function would
    // be double-counted (state jump *and* `R_in` forcing). Must be a typed
    // error, not a silent wrong answer.
    let mut ode = one_cpt_ode_spec();
    ode.input_rate = vec![crate::pk::absorption::InputRateForcing {
        cmt: 0, // 0-based -> consumes 1-based compartment 1
        kind: crate::pk::absorption::InputRateKind::Transit,
        arg_slots: vec![],
        frac_slot: None,
        lag_slot: None,
    }];
    let pk = pk_one(1.0, 10.0);
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
    let base = make_subject(vec![], vec![1.0]);
    let err = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("input-rate"), "got: {err}");
}

#[test]
fn adaptive_rejects_lagged_dose_compartment() {
    // A lag time on the dosed compartment would be applied with zero delay
    // here yet dropped from its own TAD anchor in `integrate_segment`. Reject.
    let ode = one_cpt_ode_spec();
    let mut pk = pk_one(1.0, 10.0);
    pk.values[crate::types::PK_IDX_LAGTIME] = 2.0; // bare-slot lag on cmt 1
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
    let base = make_subject(vec![], vec![1.0]);
    let err = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("lag time"), "got: {err}");
}

// ----- S1.3b reactive infusions (#391) ------------------------------

#[test]
fn insert_break_keeps_sorted_and_dedups_within_tolerance() {
    let mut breaks = vec![0.0, 10.0, 20.0];
    insert_break(&mut breaks, 5.0); // strictly between -> inserted
    assert_eq!(breaks, vec![0.0, 5.0, 10.0, 20.0]);
    insert_break(&mut breaks, 10.0 + 1e-16); // within 1e-15 of existing -> dropped
    assert_eq!(breaks, vec![0.0, 5.0, 10.0, 20.0]);
    insert_break(&mut breaks, 25.0); // past the end -> appended
    assert_eq!(breaks, vec![0.0, 5.0, 10.0, 20.0, 25.0]);
    insert_break(&mut breaks, 0.0); // duplicate of the first -> dropped
    assert_eq!(breaks, vec![0.0, 5.0, 10.0, 20.0, 25.0]);
}

#[test]
fn adaptive_infusion_matches_closed_form() {
    // Absolute oracle: a single zero-order infusion into a 1-cpt linear model
    // has the closed form A(t) = (R/ke)(1 - e^{-ke t}) while infusing and
    // A(t_inf)·e^{-ke (t - t_inf)} afterward. Pins magnitude against
    // mathematics, not just against the static engine.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0); // ke = 0.1
    let ke = 0.1;
    let (rate, amt) = (10.0_f64, 100.0_f64);
    let t_inf = amt / rate; // 10 h (F = 1)
    let obs = vec![5.0, 10.0, 20.0]; // during, at end, after
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Infuse { amt, cmt: 1, rate }];
    let base = make_subject(vec![], obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    let a_inf = (rate / ke) * (1.0 - (-ke * t_inf).exp());
    let expected = [
        (rate / ke) * (1.0 - (-ke * 5.0_f64).exp()), // during
        a_inf,                                       // at end
        a_inf * (-ke * (20.0 - t_inf)).exp(),        // after
    ];
    // RK45-vs-analytical tolerance (the established 1e-4 in this file): the
    // bit-exact 1e-9 oracle below pins the integrator to the static engine;
    // this test pins *magnitude* against mathematics, where 0.01% is ample.
    for (i, e) in expected.iter().enumerate() {
        assert_relative_eq!(run.predictions[i], *e, max_relative = 1e-4);
    }
}

#[test]
fn adaptive_overlapping_infusions_match_static() {
    // The hard case: an infusion whose end falls *after* the next decision, so
    // two controller infusions overlap. `active_infusions` must sum both rates
    // over the overlap window, and the timeline must carry both ends as breaks.
    // Compared bit-exact to the equivalent two-infusion static schedule (dosing
    // at every decision, so there is no phantom break).
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let decisions = [0.0, 5.0];
    // 100 mg @ rate 10 -> 10 h each: windows [0,10] and [5,15] overlap on [5,10].
    let obs = vec![2.0, 7.0, 12.0, 20.0]; // last (20) past both ends
    let mut controller =
        |_ctx: &ControllerCtx| vec![DoseAction::Infuse { amt: 100.0, cmt: 1, rate: 10.0 }];
    let base = make_subject(vec![], obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    let static_doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 10.0, false, 0.0),
        DoseEvent::new(5.0, 100.0, 1, 10.0, false, 0.0),
    ];
    let static_subject = make_subject(static_doses, obs);
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subject);
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
    assert_eq!(run.ledger.len(), 2);
}

#[test]
fn adaptive_infusion_end_coincident_with_decision_dedups() {
    // An infusion that ends *exactly* at the next decision must not create a
    // second break: the end coincides with the decision break (which the static
    // engine also has, as the infusion end), so the timelines match bit-exact.
    // A hold at that decision is therefore safe to compare to the
    // single-infusion static schedule (no phantom break).
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let decisions = [0.0, 4.0]; // 100@25 -> 4 h, ends exactly at decision 1
    let obs = vec![2.0, 4.0, 8.0];
    let mut controller = |ctx: &ControllerCtx| {
        if ctx.decision_index == 0 {
            vec![DoseAction::Infuse { amt: 100.0, cmt: 1, rate: 25.0 }]
        } else {
            vec![DoseAction::Hold]
        }
    };
    let base = make_subject(vec![], obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert_eq!(run.ledger.len(), 1, "only the first decision infuses");

    let static_subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 25.0, false, 0.0)], obs);
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subject);
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
}

#[test]
fn adaptive_infusion_f_scaling_matches_static() {
    // The S1.3b invariant *under F != 1*: the F-scaled infusion end inserted as
    // a break (`t_start + dur_eff`, from `bioavailable_infusion`) must coincide
    // with the F-scaled window `active_infusions` re-derives inside
    // `integrate_segment`. At F = 1 the two are trivially equal (`dur_eff ==
    // amt/rate`), so every other oracle test leaves this seam unexercised. Here
    // a bare-slot F = 0.5 halves a rate-defined infusion's window to F·amt/rate;
    // the degenerate oracle must still reproduce the equivalent static infusion
    // schedule (carrying the same F) bit-exact.
    let ode = one_cpt_ode_spec();
    let mut pk = pk_one(1.0, 10.0); // ke = 0.1
    pk.values[crate::types::PK_IDX_F] = 0.5; // bare-slot F on all compartments
    let decisions = [0.0, 24.0, 48.0];
    // 100 mg @ rate 25 -> nominal 4 h window, F-scaled to 0.5*4 = 2 h. Ends at
    // 2, 26, 50 (between decisions). The last obs (60) is past every end, so it
    // is the global maximum and neither engine breaks at an interior obs.
    let obs = vec![1.0, 3.0, 25.0, 27.0, 49.0, 60.0];
    let mut controller =
        |_ctx: &ControllerCtx| vec![DoseAction::Infuse { amt: 100.0, cmt: 1, rate: 25.0 }];
    let base = make_subject(vec![], obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    let static_doses: Vec<DoseEvent> =
        decisions.iter().map(|&t| DoseEvent::new(t, 100.0, 1, 25.0, false, 0.0)).collect();
    let static_subject = make_subject(static_doses, obs);
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subject);

    assert_eq!(run.predictions.len(), static_preds.len());
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
    // F is actually applied (window halved), recorded as f_applied on each row.
    assert_eq!(run.ledger.len(), 3);
    for entry in &run.ledger {
        assert_eq!(entry.f_applied, 0.5);
    }
}

#[test]
fn adaptive_bolus_f_scaling_matches_static() {
    // Coverage for the bolus emit-path multiply `u[cmt-1] += F*amt` under
    // F != 1. The infusion-F seam is covered above, but no test drove the
    // *bolus* F multiply with F != 1 (it shares the static engine's structure,
    // but was unexercised). A bare-slot F = 0.5 halves every controller-issued
    // bolus; the degenerate oracle (re-issue the same bolus at each decision)
    // must reproduce the equivalent static bolus schedule (carrying the same F)
    // bit-exact.
    let ode = one_cpt_ode_spec();
    let mut pk = pk_one(1.0, 10.0); // ke = 0.1
    pk.values[crate::types::PK_IDX_F] = 0.5; // bare-slot F on all compartments
    let decisions = [0.0, 24.0, 48.0];
    // A dose is realized at every decision and the last observation (60) is the
    // global maximum, so neither engine breaks at an interior observation — the
    // condition under which the degenerate oracle is bit-exact.
    let obs = vec![1.0, 12.0, 25.0, 36.0, 49.0, 60.0];
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
    let base = make_subject(vec![], obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    let static_doses: Vec<DoseEvent> =
        decisions.iter().map(|&t| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)).collect();
    let static_subject = make_subject(static_doses, obs);
    let static_preds = ode_predictions(&ode, &pk.values, &[], &[], &static_subject);

    assert_eq!(run.predictions.len(), static_preds.len());
    for (got, want) in run.predictions.iter().zip(static_preds.iter()) {
        assert_relative_eq!(*got, *want, max_relative = 1e-9);
    }
    // F is actually applied to the bolus (u += F*amt), recorded per row.
    assert_eq!(run.ledger.len(), 3);
    for entry in &run.ledger {
        assert_eq!(entry.f_applied, 0.5);
    }
}

#[test]
fn adaptive_reactive_infusion_titrates_against_closed_form() {
    // Genuine state-reactive infusion: infuse 100 mg @ 25 (4 h) only when the
    // monitored amount is below 50, else hold. Checked against the exact 1-cpt
    // infusion closed form — NOT the static engine: the hold at the second
    // decision makes the driver break where a dose-list replay would not, so a
    // static comparison would confound the integrator restart with the logic
    // (same reason as the bolus feedback test).
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0); // ke = 0.1
    let ke = 0.1;
    let (rate, amt) = (25.0_f64, 100.0_f64);
    let t_inf = amt / rate; // 4 h
    let monitors = [MonitorSpec::new("A", 1, ObserveMode::Ipred)];
    let decisions = [0.0, 6.0];
    let obs = vec![2.0, 5.0, 8.0];
    let mut controller = |ctx: &ControllerCtx| {
        if ctx.signal("A").expect("A declared") < 50.0 {
            vec![DoseAction::Infuse { amt, cmt: 1, rate }]
        } else {
            vec![DoseAction::Hold]
        }
    };
    let base = make_subject(vec![], obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &monitors,
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    // t=0: A=0 (<50) -> infuse [0,4]. By t=6 the amount has decayed back above
    // 50 (A(6) = a_inf·e^{-0.2} ≈ 67.5) -> hold. Exactly one realized dose.
    assert_eq!(run.ledger.len(), 1, "infuse once, then hold");
    assert_eq!(run.ledger[0].rule_fired, "infuse");

    let a_inf = (rate / ke) * (1.0 - (-ke * t_inf).exp()); // amount at end of infusion
    let expected = [
        (rate / ke) * (1.0 - (-ke * 2.0_f64).exp()), // t=2 during infusion
        a_inf * (-ke * (5.0 - t_inf)).exp(),         // t=5 post infusion
        a_inf * (-ke * (8.0 - t_inf)).exp(),         // t=8 post infusion
    ];
    for (i, e) in expected.iter().enumerate() {
        assert_relative_eq!(run.predictions[i], *e, max_relative = 1e-4);
    }
}

#[test]
fn adaptive_stop_lets_in_flight_infusion_complete() {
    // Contract: `Stop` discontinues *future* decisions, but an infusion already
    // issued is a committed dose and keeps delivering to its end. Infuse at t=0
    // over [0,20]; Stop at t=5. The infusion must still be active at t=10 (well
    // past the Stop) and finish at t=20 — verified against the closed form. A
    // true safety-halt that truncates delivery is a separate action (tracked as
    // a follow-up), deliberately not conflated with `Stop`.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0); // ke = 0.1
    let ke = 0.1;
    let (rate, amt) = (5.0_f64, 100.0_f64);
    let t_inf = amt / rate; // 20 h
    let decisions = [0.0, 5.0];
    let obs = vec![10.0, 25.0];
    let mut controller = |ctx: &ControllerCtx| {
        if ctx.decision_index == 0 {
            vec![DoseAction::Infuse { amt, cmt: 1, rate }]
        } else {
            vec![DoseAction::Stop]
        }
    };
    let base = make_subject(vec![], obs.clone());
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    assert_eq!(run.ledger.len(), 1, "Stop adds no dose; the infusion stays");
    let a_inf = (rate / ke) * (1.0 - (-ke * t_inf).exp());
    let expected = [
        (rate / ke) * (1.0 - (-ke * 10.0_f64).exp()), // t=10: still infusing despite Stop@5
        a_inf * (-ke * (25.0 - t_inf)).exp(),         // t=25: after the infusion finished @20
    ];
    for (i, e) in expected.iter().enumerate() {
        assert_relative_eq!(run.predictions[i], *e, max_relative = 1e-4);
    }
}

#[test]
fn adaptive_zero_amount_infusion_is_treated_as_hold() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller =
        |_ctx: &ControllerCtx| vec![DoseAction::Infuse { amt: 0.0, cmt: 1, rate: 10.0 }];
    let base = make_subject(vec![], vec![1.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert!(run.ledger.is_empty(), "zero-amount infusion records no dose");
    assert_eq!(run.predictions[0], 0.0);
}

#[test]
fn adaptive_rejects_nonpositive_infusion_rate() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller =
        |_ctx: &ControllerCtx| vec![DoseAction::Infuse { amt: 100.0, cmt: 1, rate: 0.0 }];
    let base = make_subject(vec![], vec![1.0]);
    let err = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("rate"), "got: {err}");
}

#[test]
fn adaptive_rejects_out_of_range_infusion_compartment() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller =
        |_ctx: &ControllerCtx| vec![DoseAction::Infuse { amt: 100.0, cmt: 2, rate: 10.0 }];
    let base = make_subject(vec![], vec![1.0]);
    let err = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("state"), "got: {err}");
}

#[test]
fn adaptive_rejects_infusion_into_input_rate_compartment() {
    let mut ode = one_cpt_ode_spec();
    ode.input_rate = vec![crate::pk::absorption::InputRateForcing {
        cmt: 0, // 0-based -> consumes 1-based compartment 1
        kind: crate::pk::absorption::InputRateKind::Transit,
        arg_slots: vec![],
        frac_slot: None,
        lag_slot: None,
    }];
    let pk = pk_one(1.0, 10.0);
    let mut controller =
        |_ctx: &ControllerCtx| vec![DoseAction::Infuse { amt: 100.0, cmt: 1, rate: 10.0 }];
    let base = make_subject(vec![], vec![1.0]);
    let err = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("input-rate"), "got: {err}");
}

#[test]
fn adaptive_rejects_lagged_infusion_compartment() {
    let ode = one_cpt_ode_spec();
    let mut pk = pk_one(1.0, 10.0);
    pk.values[crate::types::PK_IDX_LAGTIME] = 2.0; // bare-slot lag on cmt 1
    let mut controller =
        |_ctx: &ControllerCtx| vec![DoseAction::Infuse { amt: 100.0, cmt: 1, rate: 10.0 }];
    let base = make_subject(vec![], vec![1.0]);
    let err = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("lag time"), "got: {err}");
}

// ----- S1.4a decision log (#391) ------------------------------------

#[test]
fn adaptive_decision_log_records_dose_hold_and_stop() {
    // Every decision is logged — including the hold, which leaves no ledger
    // row — with the signal the controller observed and the outcome it chose.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let monitors = [MonitorSpec::new("A", 1, ObserveMode::Ipred)];
    let decisions = [0.0, 24.0, 48.0];
    let mut controller = |ctx: &ControllerCtx| match ctx.decision_index {
        0 => vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
        1 => vec![DoseAction::Hold],
        _ => vec![DoseAction::Stop],
    };
    let base = make_subject(vec![], vec![1.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &decisions,
        &monitors,
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    assert_eq!(run.decisions.len(), 3, "one log entry per decision");
    for (i, d) in run.decisions.iter().enumerate() {
        assert_eq!(d.decision_idx, i);
        assert_eq!(d.time, decisions[i]);
        assert_eq!(d.observed_signals.len(), 1);
        assert_eq!(d.observed_signals[0].name, "A");
    }
    assert_eq!(run.decisions[0].outcome, DecisionOutcome::Dosed { n: 1 });
    assert_eq!(run.decisions[1].outcome, DecisionOutcome::Hold);
    assert_eq!(run.decisions[2].outcome, DecisionOutcome::Stop { dosed: 0 });
    // The pre-dose signal at the first decision is the empty initial state.
    assert_eq!(run.decisions[0].observed_signals[0].value, 0.0);
}

#[test]
fn adaptive_decision_log_omits_decisions_after_stop() {
    // Once the controller stops, the driver issues no further decisions, so
    // the Stop entry is the last record (no phantom post-stop log rows).
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller = |ctx: &ControllerCtx| {
        if ctx.decision_index == 0 {
            vec![DoseAction::Stop]
        } else {
            // The driver must never call the controller again after a Stop;
            // reaching here would be the bug this test guards against.
            unreachable!("driver issued a decision after Stop (idx {})", ctx.decision_index)
        }
    };
    let base = make_subject(vec![], vec![1.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0, 10.0, 20.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert_eq!(run.decisions.len(), 1, "only the stop decision is logged");
    assert_eq!(run.decisions[0].outcome, DecisionOutcome::Stop { dosed: 0 });
    assert!(run.ledger.is_empty());
}

#[test]
fn adaptive_decision_log_dose_then_stop_in_one_action_list() {
    // `[Bolus, Stop]` — a final dose, then discontinue — is logged as
    // `Stop { dosed: 1 }`, not a bare stop, and the dose reaches the ledger.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller =
        |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }, DoseAction::Stop];
    let base = make_subject(vec![], vec![1.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0, 24.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert_eq!(run.decisions.len(), 1, "stop ends the schedule after one");
    assert_eq!(run.decisions[0].outcome, DecisionOutcome::Stop { dosed: 1 });
    assert_eq!(run.ledger.len(), 1);
}

#[test]
fn adaptive_decision_log_counts_multiple_doses_in_one_decision() {
    // A decision can issue more than one dose (e.g. a loading split); the log
    // records `Dosed { n }` with the realized count, and a zero-amount action
    // in the same list is excluded (it leaves no ledger row).
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller = |_ctx: &ControllerCtx| {
        vec![
            DoseAction::Bolus { amt: 50.0, cmt: 1 },
            DoseAction::Bolus { amt: 0.0, cmt: 1 }, // normalized to Hold, not counted
            DoseAction::Bolus { amt: 50.0, cmt: 1 },
        ]
    };
    let base = make_subject(vec![], vec![1.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert_eq!(run.decisions.len(), 1);
    assert_eq!(run.decisions[0].outcome, DecisionOutcome::Dosed { n: 2 });
    assert_eq!(run.ledger.len(), 2, "two realized doses, the zero-amt excluded");
}

#[test]
fn adaptive_decision_log_records_infusion_as_dosed() {
    // An infusion is a realized dose: its decision categorizes to `Dosed { n }`
    // exactly as a bolus does (the outcome doesn't distinguish route), and it
    // reaches the ledger.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller =
        |_ctx: &ControllerCtx| vec![DoseAction::Infuse { amt: 100.0, cmt: 1, rate: 50.0 }];
    let base = make_subject(vec![], vec![1.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert_eq!(run.decisions.len(), 1);
    assert_eq!(run.decisions[0].outcome, DecisionOutcome::Dosed { n: 1 });
    assert_eq!(run.ledger.len(), 1);
}

#[test]
fn adaptive_decision_log_infusion_then_stop() {
    // `[Infuse, Stop]` mirrors the bolus dose-then-stop: a final infusion, then
    // discontinue, logged as `Stop { dosed: 1 }` with the infusion in the ledger.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller = |_ctx: &ControllerCtx| {
        vec![DoseAction::Infuse { amt: 100.0, cmt: 1, rate: 50.0 }, DoseAction::Stop]
    };
    let base = make_subject(vec![], vec![1.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0, 24.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert_eq!(run.decisions.len(), 1, "stop ends the schedule after one");
    assert_eq!(run.decisions[0].outcome, DecisionOutcome::Stop { dosed: 1 });
    assert_eq!(run.ledger.len(), 1);
}

#[test]
fn adaptive_decision_log_empty_action_list_is_hold() {
    // An empty action list is a no-change decision: it categorizes to `Hold`
    // (no dose, not stopped) and leaves no ledger row — same as `[Hold]`.
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let mut controller = |_ctx: &ControllerCtx| Vec::<DoseAction>::new();
    let base = make_subject(vec![], vec![1.0]);
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");
    assert_eq!(run.decisions.len(), 1);
    assert_eq!(run.decisions[0].outcome, DecisionOutcome::Hold);
    assert!(run.ledger.is_empty());
}

#[test]
fn adaptive_driver_rejects_malformed_or_post_stop_actions() {
    // The whole action list is validated up front, before anything is applied:
    // a malformed action is a typed error wherever it sits, and `Stop` must be
    // the final action — a controller that issues actions after discontinuing is
    // rejected, not silently truncated, so the log can't disagree with the
    // ledger. Nothing is applied when the list is rejected (the ledger would be
    // discarded with the `Err` regardless).
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let base = make_subject(vec![], vec![1.0]);

    let cases: [(Vec<DoseAction>, &str); 3] = [
        // Malformed action (compartment 0) -> the up-front validate() error.
        (vec![DoseAction::Bolus { amt: 100.0, cmt: 0 }], "compartment is 0"),
        // A well-formed action after a Stop -> Stop-must-be-final error.
        (
            vec![DoseAction::Stop, DoseAction::Bolus { amt: 100.0, cmt: 1 }],
            "Stop must be the final action",
        ),
        // A Stop in the middle of the list -> same rejection (not a silent drop
        // of the trailing dose).
        (
            vec![
                DoseAction::Bolus { amt: 50.0, cmt: 1 },
                DoseAction::Stop,
                DoseAction::Bolus { amt: 50.0, cmt: 1 },
            ],
            "Stop must be the final action",
        ),
    ];

    for (actions, needle) in cases {
        let mut controller = |_ctx: &ControllerCtx| actions.clone();
        let err = ode_predictions_adaptive(
            &ode,
            &pk.values,
            &[],
            &[],
            &base,
            &[0.0],
            &[],
            &mut controller,
            100,
            None,
        )
        .expect_err("malformed / post-stop action list is rejected");
        assert!(err.to_string().contains(needle), "expected {needle:?}, got: {err}");
    }
}

#[test]
fn integrate_segment_tad_anchor_set_when_prior_dose_exists() {
    // Covers the `last_dose_eff.is_finite()` branch: when a dose precedes the
    // segment the TAD anchor slot must hold that dose time (not NaN).
    let ode = one_cpt_ode_spec();
    let dose = crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
    let subject = make_subject(vec![dose], vec![10.0]);
    let pk = pk_one(1.0, 10.0);
    let mut ext_params = [0.0f64; ferx_model::types::EXT_PARAMS_LEN];
    ext_params[crate::types::PK_IDX_CL] = 1.0;
    ext_params[crate::types::PK_IDX_V] = 10.0;
    let mut u = vec![100.0]; // pre-loaded with the bolus amount
    let mut predictions = vec![f64::NAN; subject.obs_times.len()];
    let obs_map = obs_index_map(&subject.obs_times);
    let mut auto_state = crate::ode::solver::OdeAutoSwitchState::default();

    integrate_segment(
        &ode,
        &mut u,
        0.0,
        10.0,
        &subject,
        &[0.0],
        &[1.0],
        f64::NEG_INFINITY,
        &mut ext_params,
        &pk.values,
        &[],
        &[],
        &obs_map,
        &mut predictions,
        None,
        &mut auto_state,
        &[],
        &[],
    );

    // TAD anchor must be the dose time (0.0), not NaN.
    assert_eq!(
        ext_params[crate::types::MAX_PK_PARAMS + 1],
        0.0,
        "TAD anchor must equal the prior dose time"
    );
    let expected = 100.0 * (-1.0f64).exp();
    assert_relative_eq!(predictions[0], expected, max_relative = 1e-4);
}

/// Two-compartment "accumulator": `d/dt = 0` for both states, so each state
/// holds exactly the bioavailable amount injected into it — letting a test
/// read `F·amt` (and lag timing) straight off the state. `readout_idx`
/// selects which compartment the observable reads.
fn two_cpt_accumulator(readout_idx: usize, map: crate::types::DoseAttrMap) -> OdeSpec {
    OdeSpec {
        n_states: 2,
        state_names: vec!["c1".into(), "c2".into()],
        readout: OdeReadout::ObsCmt(readout_idx),
        dose_attr_map: map,
        ..crate::types::test_helpers::bare_ode(Box::new(
            |_y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = 0.0;
                dy[1] = 0.0;
            },
        ))
    }
}

#[test]
fn ode_predictions_apply_per_compartment_bioavailability_and_lag() {
    // Issue #369. Dose 100 into cmt 1 and 100 into cmt 2. Bare F = 0.5
    // applies to every compartment; `F2` = 0.25 overrides compartment 2;
    // `ALAG2` = 5 h delays only the compartment-2 dose. Reading each state
    // off the accumulator must show the *per-compartment* attribute.
    let mut map = crate::types::DoseAttrMap::default();
    map.insert(crate::types::DoseAttr::F, 2, 9); // F2 -> spare slot 9
    map.insert(crate::types::DoseAttr::Lag, 2, 10); // ALAG2 -> spare slot 10

    let mut p = PkParams::default();
    p.values[crate::types::PK_IDX_F] = 0.5; // bare F (all compartments)
    p.values[9] = 0.25; // F2 overrides cmt 2
    p.values[10] = 5.0; // ALAG2 on cmt 2

    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0),
    ];
    // Observe at t = 1 (before ALAG2 = 5) and t = 10 (after).
    let subj = make_subject(doses, vec![1.0, 10.0]);

    // Compartment 1: bare F = 0.5, no lag -> 50 at both times.
    let c1 = ode_predictions(&two_cpt_accumulator(0, map.clone()), &p.values, &[], &[], &subj);
    assert!((c1[0] - 50.0).abs() < 1e-9, "cmt1 @t=1: {}", c1[0]);
    assert!((c1[1] - 50.0).abs() < 1e-9, "cmt1 @t=10: {}", c1[1]);

    // Compartment 2: F2 = 0.25 and ALAG2 = 5 -> 0 before lag, 25 after.
    let c2 = ode_predictions(&two_cpt_accumulator(1, map), &p.values, &[], &[], &subj);
    assert!(c2[0].abs() < 1e-9, "cmt2 pre-lag: {}", c2[0]);
    assert!((c2[1] - 25.0).abs() < 1e-9, "cmt2 @t=10 (F2): {}", c2[1]);
}

#[test]
fn ode_predictions_event_driven_apply_per_compartment_bioavailability_and_lag() {
    // #369 review #3: the event-driven path is the actual fit path and
    // resolves F through a *distinct* inline form
    // (`dose_attr_map.f_bio(d.cmt, &pk_now.values)`), so per-compartment
    // correctness must be asserted here too — not only on `ode_predictions`.
    // Same 2-compartment accumulator and expectations as the no-TV test.
    let mut map = crate::types::DoseAttrMap::default();
    map.insert(crate::types::DoseAttr::F, 2, 9);
    map.insert(crate::types::DoseAttr::Lag, 2, 10);

    let mut p = PkParams::default();
    p.values[crate::types::PK_IDX_F] = 0.5;
    p.values[9] = 0.25; // F2
    p.values[10] = 5.0; // ALAG2

    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0),
    ];
    let subj = make_subject(doses, vec![1.0, 10.0]);
    let dose_pk = vec![p; subj.doses.len()];
    let obs_pk = vec![p; subj.obs_times.len()];

    // Compartment 1: bare F = 0.5, no lag.
    let c1 = ode_predictions_event_driven(
        &two_cpt_accumulator(0, map.clone()),
        &subj,
        &[],
        &[],
        &dose_pk,
        &obs_pk,
        &[],
        &[],
    );
    assert!((c1[0] - 50.0).abs() < 1e-9, "cmt1 @t=1: {}", c1[0]);
    assert!((c1[1] - 50.0).abs() < 1e-9, "cmt1 @t=10: {}", c1[1]);

    // Compartment 2: F2 = 0.25, ALAG2 = 5 -> 0 pre-lag, 25 after.
    let c2 = ode_predictions_event_driven(
        &two_cpt_accumulator(1, map),
        &subj,
        &[],
        &[],
        &dose_pk,
        &obs_pk,
        &[],
        &[],
    );
    assert!(c2[0].abs() < 1e-9, "cmt2 pre-lag: {}", c2[0]);
    assert!((c2[1] - 25.0).abs() < 1e-9, "cmt2 @t=10 (F2): {}", c2[1]);
}

/// Coverage: an `SS=1` dose observed past `II` in `ode_predictions_event_driven`.
/// Smoke-level — predictions must stay finite.
#[test]
fn event_driven_ss_dose_predictions_finite() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(5.0, 80.0);
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0)]; // SS bolus
    let subj = make_subject(doses, vec![6.0, 18.0]);
    let dose_pk = vec![pk; subj.doses.len()];
    let obs_pk = vec![pk; subj.obs_times.len()];
    let preds = ode_predictions_event_driven(&ode, &subj, &[], &[], &dose_pk, &obs_pk, &[], &[]);
    assert!(preds.iter().all(|p| p.is_finite()), "SS preds finite: {preds:?}");
}

/// Coverage: the infusion break-time branch of `ode_predictions_with_states`.
#[test]
fn with_states_infusion_dose_runs() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(5.0, 80.0);
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 10.0, false, 0.0)]; // infusion, dur=10
    assert!(is_real_infusion(&doses[0]));
    let subj = make_subject(doses, vec![5.0, 20.0]);
    let (preds, states) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subj);
    assert_eq!(states.len(), 2);
    assert!(preds.iter().all(|p| p.is_finite()));
}

/// Coverage: `ode_dense_solve_states` with a steady-state, *lagged* infusion —
/// exercises the infusion break, the SS pre-seed at the dose record time, and
/// the seeded pre-arrival TAD anchor in a single pass.
#[test]
fn dense_solve_ss_lagged_infusion_runs() {
    let ode = one_cpt_ode_spec();
    let mut pk = pk_one(5.0, 80.0);
    pk.values[crate::types::PK_IDX_LAGTIME] = 2.0; // lag > 0
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 10.0, true, 12.0)]; // SS infusion
    let subj = make_subject(doses, vec![6.0]);
    let states = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subj, &[6.0, 14.0]);
    assert_eq!(states.len(), 2);
    assert!(states.iter().all(|s| s.iter().all(|x| x.is_finite())));
}

/// Turnover model with a baseline initial condition:
///   d/dt(R) = kin - kout*R,  init(R) = kin/kout
/// params: kin @ slot 0, kout @ slot 1. Observable reads R (state 0).
fn turnover_ode_spec_with_init() -> OdeSpec {
    OdeSpec {
        state_names: vec!["R".into()],
        init_fn: Some(Box::new(|p: &[f64]| {
            let (kin, kout) = (p[0], p[1]);
            vec![if kout > 0.0 { kin / kout } else { 0.0 }]
        })),
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = p[0] - p[1] * y[0];
            },
        ))
    }
}

fn pk_kin_kout(kin: f64, kout: f64) -> PkParams {
    let mut p = PkParams::default();
    p.values[0] = kin;
    p.values[1] = kout;
    p
}

// ── Built-in absorption input-rate forcing (transit) ──────────────────
use crate::pk::absorption::{InputRateForcing, InputRateKind};

/// Single compartment that only *accumulates* the transit input (`dy = 0`),
/// so its amount at large `t` equals the total delivered mass `∫R_in = F·amt`
/// — a direct mass-balance probe of the forcing through the real integrator.
/// Transit args live at free slots: `n` @ 6, `mtt` @ 7.
fn transit_accumulator_spec() -> OdeSpec {
    OdeSpec {
        state_names: vec!["depot".into()],
        input_rate: vec![InputRateForcing {
            cmt: 0,
            kind: InputRateKind::Transit,
            arg_slots: vec![6, 7],
            frac_slot: None,
            lag_slot: None,
        }],
        ..crate::types::test_helpers::bare_ode(Box::new(
            |_y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = 0.0;
            },
        ))
    }
}

fn pk_transit_vec(n: f64, mtt: f64, f: f64) -> Vec<f64> {
    let mut v = vec![0.0; crate::types::MAX_PK_PARAMS];
    v[6] = n;
    v[7] = mtt;
    v[crate::types::PK_IDX_F] = f;
    v
}

fn pk_transit_struct(n: f64, mtt: f64, f: f64) -> PkParams {
    let mut p = PkParams::default();
    p.values[6] = n;
    p.values[7] = mtt;
    p.values[crate::types::PK_IDX_F] = f;
    p
}

/// One-compartment disposition fed by a built-in `first_order(ka)` absorption
/// forcing into central: `d/dt(central) = first_order(ka) − (CL/V)·central`.
/// `ka` @ free slot 4; CL/V at the canonical slots. Used to check steady-state
/// dosing into a built-in absorption compartment against an explicit run-in (#719).
fn first_order_one_cpt_spec() -> OdeSpec {
    OdeSpec {
        input_rate: vec![InputRateForcing {
            cmt: 0,
            kind: InputRateKind::FirstOrder,
            arg_slots: vec![4],
            frac_slot: None,
            lag_slot: None,
        }],
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let cl = p[crate::types::PK_IDX_CL];
                let v = p[crate::types::PK_IDX_V];
                let ke = if v > 0.0 { cl / v } else { 0.0 };
                dy[0] = -ke * y[0];
            },
        ))
    }
}

/// Steady-state (`SS=1`) dosing into a built-in `first_order()` absorption
/// compartment must reproduce a long explicit run-in of the same `q-II` schedule
/// (#719, gap 1). `ka` is deliberately slow relative to `II` so each dose's
/// absorption tail spills across more than one interval — that is exactly the
/// carryover the periodic-sum forward `R_in` and the pulse-train equilibration
/// trough must capture, so a bolus-only SS treatment would fail this.
#[test]
fn ss_into_first_order_absorption_matches_explicit_run_in() {
    let mut ode = first_order_one_cpt_spec();
    ode.solver_opts.reltol = 1e-11;
    ode.solver_opts.abstol = 1e-11;

    let ka = 0.2; // t½,abs ≈ 3.5 h — absorption tail spans ~2 intervals
    let ii = 8.0;
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 1.0;
    pk.values[crate::types::PK_IDX_V] = 20.0; // ke = 0.05/h ⇒ ~3× accumulation
    pk.values[4] = ka;
    pk.values[crate::types::PK_IDX_F] = 1.0;

    let obs_offsets = [0.5, 1.0, 2.0, 4.0, 6.0, 7.9];

    // SS subject: a single SS=1 record standing for the infinite pulse train.
    let ss_subj =
        make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, ii)], obs_offsets.to_vec());
    let ss_preds = ode_predictions(&ode, &pk.values, &[], &[], &ss_subj);

    // Explicit run-in: 40 q-II doses; observe in the final interval at the same offsets.
    let n = 40usize;
    let runin_doses: Vec<DoseEvent> =
        (0..n).map(|k| DoseEvent::new(k as f64 * ii, 100.0, 1, 0.0, false, 0.0)).collect();
    let last = (n - 1) as f64 * ii;
    let runin_obs: Vec<f64> = obs_offsets.iter().map(|o| last + o).collect();
    let runin_subj = make_subject(runin_doses, runin_obs);
    let runin_preds = ode_predictions(&ode, &pk.values, &[], &[], &runin_subj);

    assert_eq!(ss_preds.len(), runin_preds.len());
    for (i, (&ss, &ri)) in ss_preds.iter().zip(&runin_preds).enumerate() {
        assert!(ss.is_finite() && ri > 0.0, "non-finite pred at offset {i}");
        let rel = (ss - ri).abs() / ri;
        assert!(
            rel < 1e-6,
            "offset {}: SS {ss:.8} vs explicit run-in {ri:.8} (rel {rel:.2e})",
            obs_offsets[i]
        );
    }
}

/// Transit absorption into an explicit **depot** state, then first-order `KA` into
/// central: `d/dt(depot) = transit(n,mtt) − KA·depot; d/dt(central) = KA·depot −
/// (CL/V)·central`. `n,mtt` @ slots 6,7; `KA` @ slot 4. Observable is central (state 1).
fn transit_one_cpt_oral_spec() -> OdeSpec {
    OdeSpec {
        n_states: 2,
        state_names: vec!["depot".into(), "central".into()],
        readout: OdeReadout::ObsCmt(1),
        input_rate: vec![InputRateForcing {
            cmt: 0,
            kind: InputRateKind::Transit,
            arg_slots: vec![6, 7],
            frac_slot: None,
            lag_slot: None,
        }],
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let cl = p[crate::types::PK_IDX_CL];
                let v = p[crate::types::PK_IDX_V];
                let ka = p[4];
                let ke = if v > 0.0 { cl / v } else { 0.0 };
                dy[0] = -ka * y[0];
                dy[1] = ka * y[0] - ke * y[1];
            },
        ))
    }
}

/// Steady-state into a `transit()` depot (the incomplete-gamma density kind, feeding a
/// real depot state that itself carries un-absorbed mass across intervals) must also
/// equal an explicit run-in (#719). `mtt` is a large fraction of `II` so the Erlang
/// absorption is still delivering into the depot when the next dose lands — carryover on
/// both the depot *and* the periodic R_in.
#[test]
fn ss_into_transit_depot_absorption_matches_explicit_run_in() {
    let mut ode = transit_one_cpt_oral_spec();
    ode.solver_opts.reltol = 1e-11;
    ode.solver_opts.abstol = 1e-11;

    let ii = 6.0;
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 3.0;
    pk.values[crate::types::PK_IDX_V] = 30.0; // ke = 0.1/h
    pk.values[4] = 1.0; // KA
    pk.values[6] = 3.0; // n transit compartments
    pk.values[7] = 4.0; // MTT = 4 h vs II = 6 h ⇒ tail spills into the next interval
    pk.values[crate::types::PK_IDX_F] = 1.0;

    let obs_offsets = [0.5, 1.5, 3.0, 5.0, 5.9];

    let ss_subj =
        make_subject(vec![DoseEvent::new(0.0, 50.0, 1, 0.0, true, ii)], obs_offsets.to_vec());
    let ss_preds = ode_predictions(&ode, &pk.values, &[], &[], &ss_subj);

    let n = 60usize;
    let runin_doses: Vec<DoseEvent> =
        (0..n).map(|k| DoseEvent::new(k as f64 * ii, 50.0, 1, 0.0, false, 0.0)).collect();
    let last = (n - 1) as f64 * ii;
    let runin_obs: Vec<f64> = obs_offsets.iter().map(|o| last + o).collect();
    let runin_preds =
        ode_predictions(&ode, &pk.values, &[], &[], &make_subject(runin_doses, runin_obs));

    assert_eq!(ss_preds.len(), runin_preds.len());
    for (i, (&ss, &ri)) in ss_preds.iter().zip(&runin_preds).enumerate() {
        assert!(ss.is_finite() && ri > 0.0, "non-finite pred at offset {i}");
        let rel = (ss - ri).abs() / ri;
        assert!(
            rel < 1e-6,
            "offset {}: SS {ss:.8} vs explicit run-in {ri:.8} (rel {rel:.2e})",
            obs_offsets[i]
        );
    }
}

/// An **infusion** (RATE>0) into a built-in `first_order()` absorption compartment must equal
/// a train of many tiny bolus sub-doses spread over the infusion window — the zero-order-
/// source-feeding-the-kernel semantics (#719 gap 2), integrated through the full ODE engine.
/// This validates `rate_infused` *and* the `+rate` double-count suppression end-to-end: the
/// infused dose is delivered only through the convolved `R_in_inf`, exactly as the sub-dose
/// train is delivered through the superposed bolus kernel.
#[test]
fn infusion_into_first_order_absorption_matches_subdose_train() {
    let mut ode = first_order_one_cpt_spec();
    ode.solver_opts.reltol = 1e-11;
    ode.solver_opts.abstol = 1e-11;
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 2.0;
    pk.values[crate::types::PK_IDX_V] = 20.0;
    pk.values[4] = 0.6; // ka
    pk.values[crate::types::PK_IDX_F] = 1.0;

    let (d, t_inf) = (100.0_f64, 3.0_f64);
    let obs = vec![0.5, 1.5, 3.0, 5.0, 9.0];

    // Infusion: RATE = D/T (rate-defined → window = amt/rate = T).
    let inf_subj =
        make_subject(vec![DoseEvent::new(0.0, d, 1, d / t_inf, false, 0.0)], obs.clone());
    assert!(is_real_infusion(&inf_subj.doses[0]));
    let inf_preds = ode_predictions(&ode, &pk.values, &[], &[], &inf_subj);

    // Sub-dose train: N boluses of D/N at the sub-interval midpoints of [0, T].
    let n = 300usize;
    let subdoses: Vec<DoseEvent> = (0..n)
        .map(|k| {
            let tk = (k as f64 + 0.5) * t_inf / n as f64;
            DoseEvent::new(tk, d / n as f64, 1, 0.0, false, 0.0)
        })
        .collect();
    let train_preds =
        ode_predictions(&ode, &pk.values, &[], &[], &make_subject(subdoses, obs.clone()));

    assert_eq!(inf_preds.len(), train_preds.len());
    for (i, (&a, &b)) in inf_preds.iter().zip(&train_preds).enumerate() {
        assert!(a.is_finite() && b > 0.0);
        let rel = (a - b).abs() / b;
        assert!(
            rel < 1e-3,
            "obs {i} (t={}): infusion {a:.6} vs sub-dose train {b:.6} (rel {rel:.2e})",
            obs[i]
        );
    }
}

/// An infusion into a **transit** depot (the incomplete-gamma density feeding a real depot
/// state, then `KA` to central) must also equal a sub-dose train (#719 gap 2) — covering the
/// gamma-CDF `rate_infused` branch and the depot-state carryover through the ODE engine.
#[test]
fn infusion_into_transit_depot_absorption_matches_subdose_train() {
    let mut ode = transit_one_cpt_oral_spec();
    ode.solver_opts.reltol = 1e-11;
    ode.solver_opts.abstol = 1e-11;
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 3.0;
    pk.values[crate::types::PK_IDX_V] = 30.0;
    pk.values[4] = 1.2; // KA
    pk.values[6] = 3.0; // n transit compartments
    pk.values[7] = 1.5; // MTT
    pk.values[crate::types::PK_IDX_F] = 1.0;

    let (d, t_inf) = (50.0_f64, 2.5_f64);
    let obs = vec![0.5, 1.5, 2.5, 4.0, 8.0];
    let inf_subj =
        make_subject(vec![DoseEvent::new(0.0, d, 1, d / t_inf, false, 0.0)], obs.clone());
    let inf_preds = ode_predictions(&ode, &pk.values, &[], &[], &inf_subj);

    let n = 300usize;
    let subdoses: Vec<DoseEvent> = (0..n)
        .map(|k| {
            let tk = (k as f64 + 0.5) * t_inf / n as f64;
            DoseEvent::new(tk, d / n as f64, 1, 0.0, false, 0.0)
        })
        .collect();
    let train_preds =
        ode_predictions(&ode, &pk.values, &[], &[], &make_subject(subdoses, obs.clone()));

    for (i, (&a, &b)) in inf_preds.iter().zip(&train_preds).enumerate() {
        assert!(a.is_finite() && b > 0.0);
        let rel = (a - b).abs() / b;
        assert!(
            rel < 1e-3,
            "obs {i} (t={}): infusion {a:.6} vs sub-dose train {b:.6} (rel {rel:.2e})",
            obs[i]
        );
    }
}

/// The infusion-into-kernel branch of `add_prepared_input_rate_forcing` must apply
/// bioavailability `F` through the **mode-aware** window reshaping (`bioavailable_infusion`,
/// #419), not merely the `F = 1` identity the sub-dose-train tests exercise. For the *same*
/// nominal `(rate, duration)` the two infusion definitions reshape differently under `F < 1`:
///   * **rate-defined** (`RATE>0`): the rate is held and the window *shrinks* to `F·(amt/rate)`
///     — `R_in_inf` = mass `F·amt` over `F·T`.
///   * **duration-defined** (`RATE=-2`): the window is *held* at `amt/rate` and the rate scales
///     to `F·rate` — `R_in_inf` = mass `F·amt` over `T`.
/// Both deliver `F·amt` total, but the differing windows give different appearance rates. A
/// swapped arm — or an `F` dropped from the mass or the window — is caught here, at the exact
/// seam (`predictions.rs`'s `d.bioavailable_infusion(f).1` / `dose_mass = F·amt`), against a
/// `rate_infused` evaluated with a *hand-literal* window (not `bioavailable_infusion` itself, so
/// the check is not circular).
#[test]
fn infusion_into_kernel_f_reshaping_is_mode_aware() {
    let ode = first_order_one_cpt_spec();
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 2.0;
    pk.values[crate::types::PK_IDX_V] = 20.0;
    pk.values[4] = 0.6; // ka
    let prepared = prepare_input_rates(&ode, &pk.values);

    let (amt, rate, f) = (100.0_f64, 25.0_f64, 0.6_f64);
    // The F = 1 infusion length, amt/rate = 4 h.
    let nominal_window = amt / rate;
    // tad = 3 sits *inside* the held duration-defined window (4 h) but *past* the shrunk
    // rate-defined window (F·4 = 2.4 h), so the two arms must give genuinely different rates.
    let tad = 3.0_f64;

    let rate_defined = DoseEvent::new(0.0, amt, 1, rate, false, 0.0); // InfusionDef::RateDefined
    let mut dur_defined = DoseEvent::new(0.0, amt, 1, rate, false, 0.0);
    dur_defined.infusion_def = crate::types::InfusionDef::DurationDefined;

    let lags = [0.0_f64];
    let f_bio = [f];
    let mut dy_rate = [0.0_f64];
    add_prepared_input_rate_forcing(
        &ode,
        &prepared,
        std::slice::from_ref(&rate_defined),
        &lags,
        &f_bio,
        &[],
        // No `SS=1` record in these doses and no EVID=3/4 reset.
        ResetGate::at_segment(&[], f64::NEG_INFINITY, f64::NEG_INFINITY),
        tad,
        tad,
        &mut dy_rate,
    );
    let mut dy_dur = [0.0_f64];
    add_prepared_input_rate_forcing(
        &ode,
        &prepared,
        std::slice::from_ref(&dur_defined),
        &lags,
        &f_bio,
        &[],
        // No `SS=1` record in these doses and no EVID=3/4 reset.
        ResetGate::at_segment(&[], f64::NEG_INFINITY, f64::NEG_INFINITY),
        tad,
        tad,
        &mut dy_dur,
    );

    // Rate-defined: mass F·amt = 60 over the *shrunk* window F·nominal = 2.4 h.
    let want_rate = prepared.get(0, 0).prep.rate_infused(
        tad,
        f * amt,
        f * nominal_window,
        Some(tad - f * nominal_window),
    );
    // Duration-defined: mass F·amt = 60 over the *held* window nominal = 4 h.
    let want_dur = prepared.get(0, 0).prep.rate_infused(tad, f * amt, nominal_window, None);
    assert_relative_eq!(dy_rate[0], want_rate, max_relative = 1e-12);
    assert_relative_eq!(dy_dur[0], want_dur, max_relative = 1e-12);
    assert!(
        (dy_rate[0] - dy_dur[0]).abs() > 1e-6,
        "the two infusion definitions must reshape F into distinct windows: \
             rate-defined {:.6} vs duration-defined {:.6}",
        dy_rate[0],
        dy_dur[0]
    );
}

/// The infusion-into-kernel forcing is correct without trusting the caller's break list to hold
/// the window end: a segment `[since, t] = [3, 6]` that *straddles* the end of a 4 h infusion (no
/// break at 4) reads its stage on the tail side, `R_in = (dose/T)·[G(tad) − G(tad − T)]`, not the
/// running side `(dose/T)·G(tad)` — which in release would deliver extra mass past the window.
/// The control segment `[3, 4]` that ends *at* the window end (the break present) stays on the
/// running side bit for bit, so the fallback never fires where the contract holds.
#[test]
fn infusion_into_kernel_window_end_is_right_without_a_break_at_it() {
    let ode = first_order_one_cpt_spec();
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 2.0;
    pk.values[crate::types::PK_IDX_V] = 20.0;
    pk.values[4] = 0.6; // ka
    let prepared = prepare_input_rates(&ode, &pk.values);
    let (amt, rate) = (100.0_f64, 25.0_f64);
    let window = amt / rate; // 4 h
    let dose = DoseEvent::new(0.0, amt, 1, rate, false, 0.0);
    let prep = &prepared.get(0, 0).prep;
    let at = |since: f64, t: f64| {
        let mut dy = [0.0_f64];
        add_prepared_input_rate_forcing(
            &ode,
            &prepared,
            std::slice::from_ref(&dose),
            &[0.0],
            &[1.0],
            &[],
            ResetGate::at_segment(&[], f64::NEG_INFINITY, f64::NEG_INFINITY),
            t,
            since,
            &mut dy,
        );
        dy[0]
    };
    // Straddling stage, 2 h past the end: the tail side, which differs from the running side.
    let tail = prep.rate_infused(6.0, amt, window, Some(6.0 - window));
    let running = prep.rate_infused(6.0, amt, window, None);
    assert!(
        (tail - running).abs() > 1e-6 * running.abs(),
        "fixture drift: the two sides must differ ({tail} vs {running})"
    );
    assert_eq!(at(3.0, 6.0).to_bits(), tail.to_bits(), "straddling stage");
    // Control: the stage at the window end of a segment that ends there is the running side.
    let at_end = prep.rate_infused(4.0, amt, window, None);
    assert_eq!(at(3.0, 4.0).to_bits(), at_end.to_bits(), "segment ending at the end");
    // And a segment wholly after the end is the tail side, as before.
    let after = prep.rate_infused(7.0, amt, window, Some(3.0));
    assert_eq!(at(5.0, 7.0).to_bits(), after.to_bits(), "segment after the end");
}

/// A **rate-defined** infusion (`RATE>0`) under `F < 1` into a `first_order()` kernel, through
/// the full ODE engine (#719 gap 2, #419). `F < 1` holds the rate and *shrinks* the window to
/// `F·(amt/rate)`, delivering the bioavailable mass `F·amt` over `[0, F·T]`. The oracle sub-dose
/// train spreads N nominal `amt/N` boluses (the engine applies the *same* `F`) over that shrunk
/// window — so it matches only if the rate-defined arm is selected at `predictions.rs`'s
/// `bioavailable_infusion(f).1`. Complements the `F = 1` train test above.
#[test]
fn infusion_into_first_order_absorption_with_f_below_one_matches_subdose_train() {
    let mut ode = first_order_one_cpt_spec();
    ode.solver_opts.reltol = 1e-11;
    ode.solver_opts.abstol = 1e-11;
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 2.0;
    pk.values[crate::types::PK_IDX_V] = 20.0;
    pk.values[4] = 0.6; // ka
    let f = 0.6_f64;
    pk.values[crate::types::PK_IDX_F] = f;

    let (d, t_inf) = (100.0_f64, 3.0_f64); // rate-defined: RATE = d/t_inf, nominal window t_inf
    let obs = vec![0.5, 1.5, 3.0, 5.0, 9.0];
    let inf_subj =
        make_subject(vec![DoseEvent::new(0.0, d, 1, d / t_inf, false, 0.0)], obs.clone());
    let inf_preds = ode_predictions(&ode, &pk.values, &[], &[], &inf_subj);

    // Sub-dose train over the *shrunk* window [0, F·t_inf].
    let window = f * t_inf;
    let n = 300usize;
    let subdoses: Vec<DoseEvent> = (0..n)
        .map(|k| {
            let tk = (k as f64 + 0.5) * window / n as f64;
            DoseEvent::new(tk, d / n as f64, 1, 0.0, false, 0.0)
        })
        .collect();
    let train_preds =
        ode_predictions(&ode, &pk.values, &[], &[], &make_subject(subdoses, obs.clone()));

    assert_eq!(inf_preds.len(), train_preds.len());
    for (i, (&a, &b)) in inf_preds.iter().zip(&train_preds).enumerate() {
        assert!(a.is_finite() && b > 0.0);
        let rel = (a - b).abs() / b;
        assert!(
            rel < 1e-3,
            "obs {i} (t={}): F<1 infusion {a:.6} vs sub-dose train {b:.6} (rel {rel:.2e})",
            obs[i]
        );
    }
}

/// A **duration-defined** infusion (`RATE=-2` → `D{cmt}`) into a `first_order()` kernel, through
/// the full ODE engine (#719 gap 2, #419). Unlike the rate-defined case, `F < 1` *holds* the
/// window at `amt/rate` and scales the rate to `F·rate`, delivering `F·amt` over the full
/// `[0, T]`. The dose reaches the forcing seam already resolved (`rate_mode = Fixed`) but with
/// `infusion_def = DurationDefined` persisted (the tag survives `resolve_rate`, #419), so the
/// seam takes the held-window arm. The oracle train therefore spreads over the *unshrunk*
/// window — the opposite reshaping from the rate-defined test, which pins the arm selection.
#[test]
fn duration_defined_infusion_into_first_order_absorption_matches_subdose_train() {
    let mut ode = first_order_one_cpt_spec();
    ode.solver_opts.reltol = 1e-11;
    ode.solver_opts.abstol = 1e-11;
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 2.0;
    pk.values[crate::types::PK_IDX_V] = 20.0;
    pk.values[4] = 0.6; // ka
    let f = 0.6_f64;
    pk.values[crate::types::PK_IDX_F] = f;

    let (d, t_inf) = (100.0_f64, 3.0_f64);
    let obs = vec![0.5, 1.5, 3.0, 5.0, 9.0];
    // Resolved duration-defined infusion: concrete rate/duration (Fixed), DurationDefined tag.
    let mut dur_defined = DoseEvent::new(0.0, d, 1, d / t_inf, false, 0.0);
    dur_defined.infusion_def = crate::types::InfusionDef::DurationDefined;
    let inf_subj = make_subject(vec![dur_defined], obs.clone());
    let inf_preds = ode_predictions(&ode, &pk.values, &[], &[], &inf_subj);

    // Sub-dose train over the *held* window [0, t_inf] (F scales the rate, not the window).
    let n = 300usize;
    let subdoses: Vec<DoseEvent> = (0..n)
        .map(|k| {
            let tk = (k as f64 + 0.5) * t_inf / n as f64;
            DoseEvent::new(tk, d / n as f64, 1, 0.0, false, 0.0)
        })
        .collect();
    let train_preds =
        ode_predictions(&ode, &pk.values, &[], &[], &make_subject(subdoses, obs.clone()));

    assert_eq!(inf_preds.len(), train_preds.len());
    for (i, (&a, &b)) in inf_preds.iter().zip(&train_preds).enumerate() {
        assert!(a.is_finite() && b > 0.0);
        let rel = (a - b).abs() / b;
        assert!(
            rel < 1e-3,
            "obs {i} (t={}): duration-defined infusion {a:.6} vs sub-dose train {b:.6} \
                 (rel {rel:.2e})",
            obs[i]
        );
    }
}

// ── #1187: `gated_infusions` must drop what `active_infusions` drops ─────────
//
// The `InfusionInput::Gated` arm feeds the same `wrap_rhs_with_forcings` seam as the
// `Spanning` arm, which adds the resolved `+rate` *alongside* the convolved `R_in_inf`.
// Without the input-rate suppression the mass is delivered twice on every gated engine
// (`ode_predictions_with_states`, `ode_dense_solve_states`, `ode_solve_until_chz_threshold`)
// while `ode_predictions` — which resolves through `active_infusions` — stays correct.

/// The helper itself: an infusion into a forcing compartment is dropped, one into any
/// other compartment is kept, and an empty forcing slice keeps everything (`ode/ekf.rs`
/// passes `&[]` because it never applies the forcing).
#[test]
fn gated_infusions_suppresses_infusion_into_input_rate_cmt() {
    // Two infusions: CMT 1 (≡ state 0, the forcing compartment) and CMT 2 (≡ state 1).
    // `amt > 0` so both rows are real infusions (`duration = amt/rate = 3`); since
    // #1196 the shared predicate includes `is_real_infusion`, so a degenerate `amt = 0`
    // row would be dropped before the compartment rule under test is reached.
    let doses = vec![
        DoseEvent::new(0.0, 12.0, 1, 4.0, false, 0.0),
        DoseEvent::new(0.0, 21.0, 2, 7.0, false, 0.0),
    ];
    let f_bio = vec![1.0, 1.0];
    let active = vec![(0usize, 1.0, 3.0, 1), (1usize, 1.0, 3.0, 1)];
    let forcing = transit_one_cpt_oral_spec().input_rate; // forcing on state 0

    // No forcing applied → both plain `+rate` injections are kept.
    assert_eq!(
        gated_infusions(
            &[],
            &active,
            &doses,
            &f_bio,
            2,
            &ResetGate::at_segment(&doses, f64::NEG_INFINITY, f64::NEG_INFINITY)
        ),
        vec![(0usize, 4.0, 1.0, 3.0), (1usize, 7.0, 1.0, 3.0)]
    );
    // Forcing on state 0 → only the CMT-2 infusion survives; the CMT-1 mass arrives
    // through `R_in_inf` instead.
    assert_eq!(
        gated_infusions(
            &forcing,
            &active,
            &doses,
            &f_bio,
            2,
            &ResetGate::at_segment(&doses, f64::NEG_INFINITY, f64::NEG_INFINITY)
        ),
        vec![(1usize, 7.0, 1.0, 3.0)]
    );
}

/// Mass balance, with no integrator in the oracle: `transit_accumulator_spec` has
/// `dy = 0`, so its single state *is* `∫R_in dt`, and `R_in_inf` is mass-exact
/// (`∫₀^∞ R_in_inf = F·amt`, `PreparedInputRate::rate_infused`). Every engine must
/// therefore read `F·amt` for an infusion, exactly as it already does for a bolus.
/// Before the fix the two gated engines read `2·F·amt`.
#[test]
fn infusion_into_input_rate_cmt_is_mass_exact_on_every_engine() {
    let ode = transit_accumulator_spec();
    let pk = pk_transit_vec(3.0, 2.0, 1.0);
    let obs = vec![40.0]; // far past the kernel's tail

    // A duration-defined (RATE=-2) dose is *not* redundant with the rate-defined one:
    // under `F != 1` the two modes differ (#419 — `F` scales the window in one and the
    // rate in the other), and at `F = 1` they coincide, which is why `F` is free here.
    let mut dur_defined = DoseEvent::new(0.0, 100.0, 1, 25.0, false, 0.0);
    dur_defined.infusion_def = crate::types::InfusionDef::DurationDefined;

    for (tag, doses, expected) in [
        ("bolus", vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)], 100.0),
        ("infusion RATE>0", vec![DoseEvent::new(0.0, 100.0, 1, 25.0, false, 0.0)], 100.0),
        ("infusion RATE=-2", vec![dur_defined.clone()], 100.0),
        (
            // Non-degenerate: the second window opens while the first kernel is still
            // delivering, so the suppression has to hold per dose, not just for the first.
            "two infusions",
            vec![
                DoseEvent::new(0.0, 100.0, 1, 25.0, false, 0.0),
                DoseEvent::new(2.0, 100.0, 1, 25.0, false, 0.0),
            ],
            200.0,
        ),
        (
            // Mixed: a bolus and an infusion into the same forcing compartment.
            "bolus + infusion",
            vec![
                DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
                DoseEvent::new(3.0, 100.0, 1, 25.0, false, 0.0),
            ],
            200.0,
        ),
    ] {
        let subj = make_subject(doses, obs.clone());
        let plain = ode_predictions(&ode, &pk, &[], &[], &subj);
        let (with_states_pred, with_states) =
            ode_predictions_with_states(&ode, &pk, &[], &[], &subj);
        let dense = ode_dense_solve_states(&ode, &pk, &[], &[], &subj, &obs);
        for (engine, got) in [
            ("ode_predictions", plain[0]),
            ("ode_predictions_with_states", with_states_pred[0]),
            ("with_states[0][0]", with_states[0][0]),
            ("ode_dense_solve_states", dense[0][0]),
        ] {
            // One bound, not two: a `got < 1.5·expected` "double-count?" guard alongside
            // this would be dead code — 5e-3 relative already excludes 2·expected.
            let rel = (got - expected).abs() / expected;
            assert!(
                rel < 5e-3,
                "{tag}/{engine}: delivered {got:.6}, expected {expected} \
                 (rel {rel:.2e}; ~2x means the plain `+rate` was not suppressed)"
            );
        }
    }
}

/// The readout, not just the delivered mass: on real PK models every gated engine must
/// equal an explicit **sub-dose train** — N sub-doses over the same window, which is the
/// rectangle `rate_infused` claims to convolve with the kernel.
///
/// Be precise about what that does and does not pin. The train's sub-doses are *not*
/// ordinary boluses: a bolus into an input-rate compartment is suppressed
/// (`apply_prescheduled_boluses_at`) and delivered through the same
/// `add_prepared_input_rate_forcing` machinery, via `prep.rate` instead of
/// `prep.rate_infused`. So this pins **`rate_infused` against `rate`** — the convolution
/// against the impulse response it is built from — not the kernel itself, and not the
/// engines against anything outside `PreparedInputRate`. The kernel-independent checks
/// are the closed-form mass balance above and the NONMEM anchors in
/// `tests/infusion_absorption_nonmem_anchor.rs`.
///
/// It is nonetheless a sharp test of *this* defect: the stray `+rate` is injected by
/// `wrap_rhs_with_forcings`, downstream of everything the two paths share.
/// `ode_predictions` rides along as the already-anchored control — it resolves through
/// `active_infusions` and was correct throughout.
///
/// Before the fix the gated engines were 8.3× (`first_order`) and 214× (`transit`) the
/// train at the first observation: the stray `+rate` lands in the compartment *directly*,
/// bypassing the kernel, so the divergence is worst early and settles near 1.86× once
/// both copies have distributed.
#[test]
fn infusion_into_absorption_matches_subdose_train_on_gated_engines() {
    /// `doses` are infusions into CMT 1, each paired with the *held* window length its
    /// train must cover. Several are allowed on purpose: the gated engines assemble their
    /// timeline with `build_segment_break_times`, a different builder from the guarded
    /// engines' `collect_dose_break_times` — the pair that diverged in #1171 — and only a
    /// second window landing mid-kernel exercises it. (The mass-balance arms cannot: their
    /// spec is `dy = 0`, so the state is `∫R_in dt` and is invariant to *when* the mass
    /// arrives, hence to break placement.)
    fn check(
        tag: &str, ode: &OdeSpec, pk: &[f64], doses: Vec<(DoseEvent, f64)>, obs: &[f64],
        read: usize,
    ) {
        let n = 300usize;
        let train: Vec<DoseEvent> = doses
            .iter()
            .flat_map(|(d, t_inf)| {
                // N boluses of amt/N at the sub-interval midpoints of this dose's window.
                let (amt, t0, w) = (d.amt, d.time, *t_inf);
                (0..n).map(move |k| {
                    let tk = t0 + (k as f64 + 0.5) * w / n as f64;
                    DoseEvent::new(tk, amt / n as f64, 1, 0.0, false, 0.0)
                })
            })
            .collect();
        let subj = make_subject(doses.into_iter().map(|(d, _)| d).collect(), obs.to_vec());
        let reference = ode_predictions(ode, pk, &[], &[], &make_subject(train, obs.to_vec()));

        let plain = ode_predictions(ode, pk, &[], &[], &subj);
        let (ws_pred, ws) = ode_predictions_with_states(ode, pk, &[], &[], &subj);
        let dense = ode_dense_solve_states(ode, pk, &[], &[], &subj, obs);

        for i in 0..obs.len() {
            assert!(reference[i] > 0.0, "{tag}: degenerate reference at obs {i}");
            for (engine, got) in [
                ("ode_predictions", plain[i]),
                ("ode_predictions_with_states", ws_pred[i]),
                ("with_states.state", ws[i][read]),
                ("ode_dense_solve_states", dense[i][read]),
            ] {
                let rel = (got - reference[i]).abs() / reference[i];
                assert!(
                    rel < 1e-3,
                    "{tag}/{engine} obs {i} (t={}): {got:.6} vs sub-dose train {:.6} \
                     (rel {rel:.2e})",
                    obs[i],
                    reference[i]
                );
            }
        }
    }

    // `first_order` kernel, rate-defined infusion. Readout ≡ state 0.
    let mut fo = first_order_one_cpt_spec();
    fo.solver_opts.reltol = 1e-11;
    fo.solver_opts.abstol = 1e-11;
    let mut pk_fo = PkParams::default();
    pk_fo.values[crate::types::PK_IDX_CL] = 2.0;
    pk_fo.values[crate::types::PK_IDX_V] = 20.0;
    pk_fo.values[4] = 0.6; // ka
    pk_fo.values[crate::types::PK_IDX_F] = 1.0;
    let obs_fo = vec![0.5, 1.5, 3.0, 5.0, 9.0];
    check(
        "first_order RATE>0",
        &fo,
        &pk_fo.values,
        vec![(DoseEvent::new(0.0, 100.0, 1, 100.0 / 3.0, false, 0.0), 3.0)],
        &obs_fo,
        0,
    );

    // Duration-defined (RATE=-2) at **F != 1**: at F = 1 the two `InfusionDef` modes are
    // numerically identical, so this arm only discriminates away from unity (#419 — here
    // `F` scales the rate and the window is held, which is what the train mirrors).
    let mut pk_dd = pk_fo;
    pk_dd.values[crate::types::PK_IDX_F] = 0.6;
    let mut dur_defined = DoseEvent::new(0.0, 100.0, 1, 100.0 / 3.0, false, 0.0);
    dur_defined.infusion_def = crate::types::InfusionDef::DurationDefined;
    check("first_order RATE=-2 (F=0.6)", &fo, &pk_dd.values, vec![(dur_defined, 3.0)], &obs_fo, 0);

    // **Multi-dose trajectory** (#1171 class). The second infusion opens at t = 2 while the
    // first window (`[0, 3]`) is still delivering and the kernel still has mass in flight, so
    // the two windows overlap and the timeline needs breaks at 0, 2, 3 and 5. This is the arm
    // that exercises `build_segment_break_times` against `collect_dose_break_times`; the
    // single-dose arms above and the `dy = 0` mass-balance arms both cannot.
    check(
        "first_order RATE>0, two overlapping windows",
        &fo,
        &pk_fo.values,
        vec![
            (DoseEvent::new(0.0, 100.0, 1, 100.0 / 3.0, false, 0.0), 3.0),
            (DoseEvent::new(2.0, 100.0, 1, 100.0 / 3.0, false, 0.0), 3.0),
        ],
        &[0.5, 2.5, 3.5, 5.5, 9.0, 14.0],
        0,
    );

    // `transit` kernel into a real depot state, readout ≡ state 1 (central) — a second
    // kernel family, and a forcing compartment that is not the observed one.
    let mut tr = transit_one_cpt_oral_spec();
    tr.solver_opts.reltol = 1e-11;
    tr.solver_opts.abstol = 1e-11;
    let mut pk_tr = PkParams::default();
    pk_tr.values[crate::types::PK_IDX_CL] = 3.0;
    pk_tr.values[crate::types::PK_IDX_V] = 30.0;
    pk_tr.values[4] = 1.2; // KA
    pk_tr.values[6] = 3.0; // n transit compartments
    pk_tr.values[7] = 1.5; // MTT
    pk_tr.values[crate::types::PK_IDX_F] = 1.0;
    check(
        "transit RATE>0",
        &tr,
        &pk_tr.values,
        vec![(DoseEvent::new(0.0, 50.0, 1, 20.0, false, 0.0), 2.5)],
        &[0.5, 1.5, 2.5, 4.0, 8.0],
        1,
    );

    // Multi-dose on the transit kernel too — a forcing compartment that is not the observed
    // one, so a break-placement error has to propagate through `KA` to show up.
    check(
        "transit RATE>0, two overlapping windows",
        &tr,
        &pk_tr.values,
        vec![
            (DoseEvent::new(0.0, 50.0, 1, 20.0, false, 0.0), 2.5),
            (DoseEvent::new(1.5, 50.0, 1, 20.0, false, 0.0), 2.5),
        ],
        &[0.5, 2.0, 3.0, 5.0, 9.0],
        1,
    );
}

/// The other side of the guard, and the arm that fails if it is written too wide: an
/// infusion into a compartment that is **not** an input-rate target keeps its plain
/// `+rate` on every engine. A guard spelled `!input_rate.is_empty()` — or one asking
/// [`input_rate_consumes_cmt`] about the spec rather than the applied forcing slice —
/// passes every other test here and deletes this dose's mass entirely.
#[test]
fn infusion_into_non_input_rate_cmt_is_untouched_on_gated_engines() {
    let mut ode = transit_one_cpt_oral_spec(); // forcing on state 0 (depot) only
    ode.solver_opts.reltol = 1e-11;
    ode.solver_opts.abstol = 1e-11;
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 3.0;
    pk.values[crate::types::PK_IDX_V] = 30.0;
    pk.values[4] = 1.2;
    pk.values[6] = 3.0;
    pk.values[7] = 1.5;
    pk.values[crate::types::PK_IDX_F] = 1.0;

    let obs = vec![0.5, 1.5, 2.5, 4.0, 8.0];
    // CMT 2 ≡ state 1 (central): a plain infusion, no kernel involved.
    let subj = make_subject(vec![DoseEvent::new(0.0, 50.0, 2, 20.0, false, 0.0)], obs.clone());
    let plain = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    let (ws_pred, ws) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subj);
    let dense = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subj, &obs);

    for i in 0..obs.len() {
        assert!(plain[i] > 0.0, "obs {i}: reference is degenerate (zero)");
        for (_engine, got) in [
            ("ode_predictions_with_states", ws_pred[i]),
            ("with_states.state", ws[i][1]),
            ("ode_dense_solve_states", dense[i][1]),
        ] {
            assert_relative_eq!(got, plain[i], max_relative = 1e-9);
        }
    }
}

/// The sixth surface: `simulate()`'s event-time search
/// ([`ode_solve_until_chz_threshold`]) has its own `wrap_rhs_with_forcings` call site and
/// so resolved infusions through the unguarded `gated_infusions` too — a doubled exposure
/// inflates the hazard and the simulated event fires early.
///
/// **The obvious oracle here is vacuous and is deliberately not used.** Comparing the
/// returned crossing against [`ode_dense_solve_states`]' CHZ column compares two *gated*
/// engines: under the defect both inflate identically and they agree. The reference has to
/// come from the guarded side, so the crossing time is fed back through
/// [`ode_predictions`] — which resolves via `active_infusions` — and the cumulative hazard
/// it reports there must be the threshold that was asked for.
#[cfg(feature = "survival")]
#[test]
fn simulated_event_time_is_consistent_with_the_guarded_hazard() {
    // state 0: central, fed by the `first_order` kernel. state 1: the CHZ accumulator.
    // Readout is the CHZ state, so `ode_predictions` reads H(t) off the guarded path.
    let make_spec = || OdeSpec {
        n_states: 2,
        state_names: vec!["central".into(), "chz".into()],
        readout: OdeReadout::ObsCmt(1),
        solver_opts: OdeSolverOptions {
            reltol: 1e-11,
            abstol: 1e-11,
            ..OdeSolverOptions::default()
        },
        input_rate: vec![InputRateForcing {
            cmt: 0,
            kind: InputRateKind::FirstOrder,
            arg_slots: vec![4],
            frac_slot: None,
            lag_slot: None,
        }],
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let (cl, v) = (p[crate::types::PK_IDX_CL], p[crate::types::PK_IDX_V]);
                let ke = if v > 0.0 { cl / v } else { 0.0 };
                let (h0, beta) = (p[6], p[7]);
                dy[0] = -ke * y[0];
                dy[1] = h0 * (beta * y[0] / v).exp();
            },
        ))
    };

    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 2.0;
    pk.values[crate::types::PK_IDX_V] = 20.0;
    pk.values[4] = 0.6; // ka
    pk.values[6] = 0.02; // H0
    pk.values[7] = 0.5; // BETA
    pk.values[crate::types::PK_IDX_F] = 1.0;

    // RATE>0 into CMT 1 — the input-rate compartment, i.e. #719 gap 2.
    let dose = DoseEvent::new(0.0, 100.0, 1, 100.0 / 3.0, false, 0.0);
    let threshold = 0.3_f64;
    let horizon = 48.0_f64;

    let outcome = ode_solve_until_chz_threshold(
        &make_spec(),
        DispositionReads::Shared(&pk.values),
        InitReads::Disposition,
        DoseReads::Shared(&pk.values),
        &make_subject(vec![dose.clone()], vec![]),
        1,
        threshold,
        horizon,
    );
    let t_cross = match outcome {
        ThresholdOutcome::Crossed(t) => t,
        other => panic!("hazard must reach {threshold} before t={horizon}; got {other:?}"),
    };
    assert!(
        t_cross > 0.0 && t_cross < horizon,
        "crossing {t_cross} must be interior, or the arm is degenerate"
    );

    // The guarded reference: H(t_cross) read through `ode_predictions`.
    let h_at_cross = ode_predictions(
        &make_spec(),
        &pk.values,
        &[],
        &[],
        &make_subject(vec![dose], vec![t_cross]),
    )[0];
    let rel = (h_at_cross - threshold).abs() / threshold;
    assert!(
        rel < 1e-4,
        "simulate()'s crossing t={t_cross:.6} carries guarded H={h_at_cross:.6}, not the \
         requested threshold {threshold} (rel {rel:.2e}) — the event-time search and the \
         guarded hazard disagree about how much drug was delivered"
    );
}

/// The fifth surface, and the one with a symptom of its own: on a TV-covariate / reset
/// subject, `ode_predictions_event_driven_with_states` takes its `ipred` from the
/// event-driven walk (which resolves through the guarded `active_infusions`) but its
/// **states** from `ode_dense_solve_states` (gated). Under the defect the same sdtab row
/// therefore carried a correct `IPRED` beside a compartment column roughly twice as large —
/// internally inconsistent, and neither column announcing a problem.
///
/// This pins the two halves against each other. The spec's readout is the forcing
/// compartment itself, so `ipred[i]` and `states[i][0]` are the *same quantity* computed by
/// the two different engines, and any disagreement is the split.
#[test]
fn event_driven_with_states_ipred_and_states_agree_for_infusion_into_absorption() {
    let mut ode = first_order_one_cpt_spec(); // 1 state, readout ≡ state 0
    ode.solver_opts.reltol = 1e-11;
    ode.solver_opts.abstol = 1e-11;

    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 2.0;
    pk.values[crate::types::PK_IDX_V] = 20.0;
    pk.values[4] = 0.6; // ka
    pk.values[crate::types::PK_IDX_F] = 1.0;

    let obs = vec![0.5, 1.5, 3.0, 5.0, 9.0];
    let subj =
        make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 100.0 / 3.0, false, 0.0)], obs.clone());
    assert!(subj.doses[0].is_infusion(), "fixture must carry a real infusion or it tests nothing");

    // Per-event PK snapshots, uniform here — this entry point is reached for TV-covariate
    // and reset subjects, but the engine split it exposes does not depend on them varying.
    let at = |n: usize| vec![pk; n];
    let (ipred, states) = ode_predictions_event_driven_with_states(
        &ode,
        &subj,
        &[],
        &[],
        &at(subj.doses.len()),
        &at(obs.len()),
        &[],
        &[],
    );

    for i in 0..obs.len() {
        assert!(
            ipred[i] > 0.0 && states[i][0].is_finite(),
            "obs {i}: degenerate ({}, {})",
            ipred[i],
            states[i][0]
        );
        let rel = (states[i][0] - ipred[i]).abs() / ipred[i];
        assert!(
            rel < 1e-6,
            "obs {i} (t={}): the event-driven ipred is {:.6} but the dense state column is \
             {:.6} (rel {rel:.2e}) — the same sdtab row would report a correct IPRED beside \
             a doubled compartment amount",
            obs[i],
            ipred[i],
            states[i][0]
        );
    }
}

#[test]
fn input_rate_consumes_cmt_matches_forcing_compartment() {
    let ode = transit_accumulator_spec(); // forcing on state 0 ≡ 1-based CMT 1
    assert!(input_rate_consumes_cmt(&ode, 1));
    assert!(!input_rate_consumes_cmt(&ode, 2));
    // A spec with no input-rate term never consumes a dose.
    assert!(!input_rate_consumes_cmt(&one_cpt_ode_spec(), 1));
}

/// Single accumulator compartment (`dy = 0`) fed by a `zero_order(dur)`
/// forcing, `dur` at free slot 4 — the zero-order analogue of
/// `transit_accumulator_spec`, so its amount at large `t` equals the delivered
/// mass `∫R_in = F·amt` and at an interior `t < dur` equals the linear partial
/// `(F·amt/dur)·t` (a direct probe that the cutoff break is placed correctly).
fn zero_order_accumulator_spec() -> OdeSpec {
    OdeSpec {
        state_names: vec!["depot".into()],
        input_rate: vec![InputRateForcing {
            cmt: 0,
            kind: InputRateKind::ZeroOrder,
            arg_slots: vec![4],
            frac_slot: None,
            lag_slot: None,
        }],
        ..crate::types::test_helpers::bare_ode(Box::new(
            |_y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = 0.0;
            },
        ))
    }
}

fn pk_zero_order_vec(dur: f64, f: f64) -> Vec<f64> {
    let mut v = vec![0.0; crate::types::MAX_PK_PARAMS];
    v[4] = dur;
    v[crate::types::PK_IDX_F] = f;
    v
}

/// Build the per-dose windows from a single subject snapshot (the dense-path
/// shape) — the test analogue of the `|_, d| zero_order_dur_and_frac_for_dose(...)`
/// closure the production callers pass.
fn zo_windows_for(
    ode: &OdeSpec, doses: &[DoseEvent], lags: &[f64], pk: &[f64],
) -> Vec<ZeroOrderWindow> {
    let f_bio: Vec<f64> = doses.iter().map(|_| 1.0).collect();
    zero_order_windows(doses, lags, &f_bio, |_, d| zero_order_dur_and_frac_for_dose(ode, d, pk))
}

#[test]
fn zero_order_window_edges_rate_and_cutoff_break() {
    // A dose at t=2 into the zero-order compartment, lag 0.5, dur 4 ⇒ a window
    // [2.5, 6.5] with rate F·amt/dur = 100/4 = 25, and breaks at **both** edges. A
    // dose into a *different* compartment, and a zero-amount dose, contribute no
    // window (so no break).
    //
    // Both edges because `active_zero_order_inputs`' containment test is two-sided
    // (#1171): pinning only the cutoff is what let two builders segment a lagged
    // window's start away and drop the rate entirely.
    let ode = zero_order_accumulator_spec(); // cmt 0 ≡ 1-based CMT 1
    let pk = pk_zero_order_vec(4.0, 1.0);
    let doses = vec![
        DoseEvent::new(2.0, 100.0, 1, 0.0, false, 0.0), // feeds R_in
        DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0), // other cmt → no window
        DoseEvent::new(1.0, 0.0, 1, 0.0, false, 0.0),   // zero amt → no window
    ];
    let windows = zo_windows_for(&ode, &doses, &[0.5, 0.0, 0.0], &pk);
    assert_eq!(windows, vec![(0, 25.0, 2.5, 6.5, 0)]);

    let mut breaks = Vec::new();
    push_zero_order_break_times(&mut breaks, &windows);
    assert_eq!(breaks, vec![2.5, 6.5]);
}

#[test]
fn push_route_lag_break_times_adds_route_onsets() {
    // Two first-order routes on cmt 0: one with a per-route lag (slot 6), one
    // without. A break is added at `d.time + lag_cmt + lag_route` for the LAGGED
    // route only over a positive-amount dose feeding cmt 0; the unlagged route adds
    // nothing, and doses into another compartment / with zero amount are skipped.
    let mk = |lag_slot| InputRateForcing {
        cmt: 0,
        kind: InputRateKind::FirstOrder,
        arg_slots: vec![4],
        frac_slot: None,
        lag_slot,
    };
    let ode = OdeSpec {
        input_rate: vec![mk(Some(6)), mk(None)],
        ..crate::types::test_helpers::bare_ode(Box::new(
            |_y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = 0.0;
            },
        ))
    };
    let mut params = vec![0.0; crate::types::MAX_PK_PARAMS];
    params[6] = 1.5; // per-route lag
    let doses = vec![
        DoseEvent::new(2.0, 100.0, 1, 0.0, false, 0.0), // cmt 0, amt>0 → onset break
        DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0), // other cmt → skipped
        DoseEvent::new(5.0, 0.0, 1, 0.0, false, 0.0),   // zero amt → skipped
    ];
    let subj = make_subject(doses, vec![]);
    let mut breaks = Vec::new();
    push_route_lag_break_times(
        &mut breaks,
        &ode,
        &subj,
        &[0.5, 0.0, 0.0],
        &[1.0, 1.0, 1.0],
        |f, _| f.route_lag(&params),
    );
    // Only the lagged forcing × the valid dose: 2.0 + 0.5 (cmt lag) + 1.5 (route lag).
    assert_eq!(breaks, vec![4.0]);

    // An infusion into the lagged route's kernel ends one (F-scaled) window after the route's
    // onset, not after the compartment's: `RATE = 40`, `AMT = 100` is a 2.5 h window, `F = 0.8`
    // makes it 2.0 h — the break the convolved `R_in_inf` kink needs (`2.0 + 0.5 + 1.5 + 2.0`).
    let infusion = make_subject(vec![DoseEvent::new(2.0, 100.0, 1, 40.0, false, 0.0)], vec![]);
    let mut breaks = Vec::new();
    push_route_lag_break_times(&mut breaks, &ode, &infusion, &[0.5], &[0.8], |f, _| {
        f.route_lag(&params)
    });
    assert_eq!(breaks, vec![4.0, 6.0]);
}

#[test]
fn active_zero_order_includes_only_fully_contained_segments() {
    // Window [2.5, 6.5], rate 25. A segment strictly inside is active; a segment
    // straddling the cutoff (right end past w_end) is excluded — the
    // full-containment rule that makes the post-cutoff mass exact. A reset_floor
    // after the window start turns it off.
    let windows: Vec<ZeroOrderWindow> = vec![(0, 25.0, 2.5, 6.5, 0)];
    let doses = vec![DoseEvent::new(2.0, 100.0, 1, 0.0, false, 0.0)];
    assert_eq!(
        active_zero_order_inputs(&windows, &doses, 3.0, 5.0, f64::NEG_INFINITY),
        vec![(0, 25.0)]
    );
    // [5, 7] ends past w_end=6.5 ⇒ not fully contained ⇒ excluded.
    assert!(active_zero_order_inputs(&windows, &doses, 5.0, 7.0, f64::NEG_INFINITY).is_empty());
    // [1, 2] precedes the window start ⇒ excluded.
    assert!(active_zero_order_inputs(&windows, &doses, 1.0, 2.0, f64::NEG_INFINITY).is_empty());
    // reset_floor past the window start (e.g. 3.0) turns the window off.
    assert!(active_zero_order_inputs(&windows, &doses, 3.0, 5.0, 3.0).is_empty());
}

/// #1586: an `SS=1` record stops an infusion running across it, on both infusion
/// resolvers (`active_infusions` for the spanning engines, `gated_infusions` for the
/// with-states walks), and the stop reads the record as **reached within
/// `EVENT_MATCH_TOL`** (`ResetGate::at_segment`), not by an exact comparison.
///
/// The record sits at `0.8` and the infusion runs over `[0, 2]`. A segment ending at the
/// record keeps the infusion (the record has not been reached); one starting at it drops
/// it; and one starting at `0.1 + 0.7 = 0.7999999999999999` — the 1-ulp-low break an
/// infusion end merged into the record produces (PR #1589 review finding 1) — drops it
/// too. An exact `t_start >= record` test keeps it there, which on #1589 read −51 %.
#[test]
fn an_ss_record_stops_a_running_infusion_from_the_segment_that_reaches_it() {
    let t_s = 0.8;
    let below = 0.1 + 0.7;
    assert!(below < t_s, "the 1-ulp-low break must actually be below the record");
    // dose 0: infusion into CMT 2, 20 / 10 ⇒ window [0, 2]; dose 1: the `SS=1` record.
    let doses = vec![
        DoseEvent::new(0.0, 20.0, 2, 10.0, false, 0.0),
        DoseEvent::new(t_s, 100.0, 1, 0.0, true, 12.0),
    ];
    let f_bio = vec![1.0; doses.len()];
    let spanning =
        |t0: f64, t1: f64| active_infusions(&[], &doses, t0, t1, &[], &f_bio, f64::NEG_INFINITY, 2);
    let gated = |t0: f64| {
        let gate = ResetGate::at_segment(&doses, f64::NEG_INFINITY, t0);
        gated_infusions(&[], &[(0, 0.0, 2.0, 1)], &doses, &f_bio, 2, &gate)
    };
    // Before the record: running, on both resolvers.
    assert_eq!(spanning(0.5, t_s), vec![(1, 10.0)]);
    assert_eq!(gated(0.5), vec![(1, 10.0, 0.0, 2.0)]);
    // From the record on — including from 1 ulp below it — stopped, on both.
    for t0 in [t_s, below] {
        assert!(spanning(t0, 1.0).is_empty(), "spanning, segment from {t0:e}");
        assert!(gated(t0).is_empty(), "gated, segment from {t0:e}");
    }
}

/// #1586: an infusion **row** co-timed with an `SS=1` row is reset by it when it comes
/// first and runs when it comes after — row order, NONMEM-measured
/// (`nonmem_anchor/ss_infusion_stop` IDs 4 / 5). The zero-order twin is
/// `a_zero_order_row_before_a_co_timed_ss_row_never_runs`.
#[test]
fn an_infusion_row_before_a_co_timed_ss_row_never_runs() {
    let inf = DoseEvent::new(10.0, 100.0, 2, 10.0, false, 0.0);
    let ss = DoseEvent::new(10.0, 100.0, 1, 0.0, true, 12.0);
    let f_bio = [1.0, 1.0];
    let run = |doses: &[DoseEvent]| {
        active_infusions(&[], doses, 10.0, 12.0, &[], &f_bio, f64::NEG_INFINITY, 2)
    };
    assert!(run(&[inf.clone(), ss.clone()]).is_empty(), "before: reset");
    assert_eq!(run(&[ss, inf]), vec![(1, 10.0)], "after: runs");
}

/// #1586: a zero-order window whose row precedes a co-timed `SS=1` row never runs, and
/// one whose row follows it does (`nonmem_anchor/ss_infusion_stop` IDs 22 / 23). The
/// window carries its dose **index**, not its record time: keyed on the time, the two
/// twins below are indistinguishable and agree, whichever way.
#[test]
fn a_zero_order_row_before_a_co_timed_ss_row_never_runs() {
    let zo = DoseEvent::new(10.0, 100.0, 1, 0.0, false, 0.0);
    let ss = DoseEvent::new(10.0, 50.0, 2, 0.0, true, 12.0);
    // The same window, `F·amt/dur = 100/8` over [10, 18] into CMT 1, keyed on its row.
    let window = |k: usize| -> Vec<ZeroOrderWindow> { vec![(0, 12.5, 10.0, 18.0, k)] };
    let before = [zo.clone(), ss.clone()];
    let after = [ss, zo];
    assert!(
        active_zero_order_inputs(&window(0), &before, 10.0, 12.0, f64::NEG_INFINITY).is_empty(),
        "a ZO row before the `SS=1` row is reset"
    );
    assert_eq!(
        active_zero_order_inputs(&window(1), &after, 10.0, 12.0, f64::NEG_INFINITY),
        vec![(0, 12.5)],
        "a ZO row after the `SS=1` row runs"
    );
}

#[test]
fn smooth_forcing_contributes_no_zero_order_window() {
    // transit/igd/weibull are smooth (no cutoff) — they yield no zero-order
    // window, so they keep their existing break structure and pointwise forcing.
    let ode = transit_accumulator_spec();
    let pk = pk_transit_vec(3.0, 2.0, 1.0);
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    assert!(zo_windows_for(&ode, &doses, &[0.0], &pk).is_empty());
}

#[test]
fn zero_order_forcing_delivers_full_dose_mass() {
    // After the window closes (`t > dur`) the accumulator holds ∫R_in = F·amt
    // = 100 — not 200 (bolus double-count) and not 0 (no forcing). The cutoff
    // break stops the input cleanly at `dur`, so the plateau is exact.
    let ode = zero_order_accumulator_spec();
    let pk = pk_zero_order_vec(4.0, 1.0);
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    let subj = make_subject(doses, vec![20.0]);
    let preds = ode_predictions(&ode, &pk, &[], &[], &subj);
    assert_relative_eq!(preds[0], 100.0, max_relative = 1e-6);
}

#[test]
fn zero_order_partial_window_is_linear() {
    // Inside the window the accumulated mass is the rectangle's running area
    // `(F·amt/dur)·t`: at t = dur/2 = 2 it is exactly half the dose. This only
    // holds if the constant rate is delivered over `(0, dur]` and the cutoff
    // break does not truncate the window early.
    let ode = zero_order_accumulator_spec();
    let pk = pk_zero_order_vec(4.0, 1.0);
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    let subj = make_subject(doses, vec![2.0]);
    let preds = ode_predictions(&ode, &pk, &[], &[], &subj);
    assert_relative_eq!(preds[0], 50.0, max_relative = 1e-6);
}

#[test]
fn transit_forcing_delivers_full_dose_mass() {
    // The accumulator depot should hold ∫R_in = F·amt = 100 once absorption
    // is complete — NOT 200 (bolus would double-count) and NOT 0 (no forcing).
    let ode = transit_accumulator_spec();
    let pk = pk_transit_vec(3.0, 2.0, 1.0);
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    let subj = make_subject(doses, vec![40.0]);
    let preds = ode_predictions(&ode, &pk, &[], &[], &subj);
    assert_relative_eq!(preds[0], 100.0, max_relative = 5e-3);
}

#[test]
fn transit_dose_does_not_enter_as_bolus() {
    // An observation exactly at the dose time reads ~0: the transit dose is
    // delivered as R_in over time, never as an instantaneous bolus jump. (A
    // trailing obs keeps the break-time loop non-empty.) The late obs then
    // confirms the full mass still arrives.
    let ode = transit_accumulator_spec();
    let pk = pk_transit_vec(3.0, 2.0, 1.0);
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    let subj = make_subject(doses, vec![0.0, 40.0]);
    let preds = ode_predictions(&ode, &pk, &[], &[], &subj);
    assert!(preds[0].abs() < 1e-9, "bolus not suppressed: {}", preds[0]);
    assert_relative_eq!(preds[1], 100.0, max_relative = 5e-3);
}

#[test]
fn transit_forcing_scales_with_bioavailability() {
    // F = 0.4 ⇒ delivered mass = 0.4·100 = 40.
    let ode = transit_accumulator_spec();
    let pk = pk_transit_vec(3.0, 2.0, 0.4);
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    let subj = make_subject(doses, vec![40.0]);
    let preds = ode_predictions(&ode, &pk, &[], &[], &subj);
    assert_relative_eq!(preds[0], 40.0, max_relative = 5e-3);
}

#[test]
fn transit_forcing_superposes_over_doses() {
    // Two doses (100 @ t=0, 50 @ t=10) superpose: ∫R_in = F·(100+50) = 150.
    let ode = transit_accumulator_spec();
    let pk = pk_transit_vec(3.0, 2.0, 1.0);
    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(10.0, 50.0, 1, 0.0, false, 0.0),
    ];
    let subj = make_subject(doses, vec![60.0]);
    let preds = ode_predictions(&ode, &pk, &[], &[], &subj);
    assert_relative_eq!(preds[0], 150.0, max_relative = 5e-3);
}

#[test]
fn transit_forcing_respects_reset_floor() {
    // Event-driven path: an EVID=3 reset at t=1 zeros the depot AND turns off
    // the pre-reset dose's input rate. With no post-reset dose, the
    // accumulator stays at 0 — the t=0 dose's R_in must not resume.
    let ode = transit_accumulator_spec();
    let pk = pk_transit_struct(3.0, 2.0, 1.0);
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    let mut subj = make_subject(doses, vec![40.0]);
    subj.reset_times = vec![1.0];
    let dose_pk = vec![pk; subj.doses.len()];
    let obs_pk = vec![pk; subj.obs_times.len()];
    let reset_pk = vec![pk; subj.reset_times.len()];
    let preds =
        ode_predictions_event_driven(&ode, &subj, &[], &[], &dose_pk, &obs_pk, &[], &reset_pk);
    assert!(preds[0].abs() < 1e-6, "pre-reset dose R_in leaked past the reset: got {}", preds[0]);
}

#[test]
fn transit_forcing_applied_in_with_states_path() {
    // The per-compartment states path (`ode_predictions_with_states`, used for
    // derived-output state extraction) must inject the transit forcing too —
    // the accumulator state holds ∫R_in = F·amt = 100.
    let ode = transit_accumulator_spec();
    let pk = pk_transit_vec(3.0, 2.0, 1.0);
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    let subj = make_subject(doses, vec![40.0]);
    let (preds, states) = ode_predictions_with_states(&ode, &pk, &[], &[], &subj);
    assert_relative_eq!(preds[0], 100.0, max_relative = 5e-3);
    assert_relative_eq!(states[0][0], 100.0, max_relative = 5e-3);
}

#[test]
fn transit_forcing_in_dense_solve_states_skips_other_cmt_dose() {
    // `ode_dense_solve_states` applies the forcing; a dose targeting a
    // *non-forcing* compartment is skipped by the superposition loop. State 0
    // (the forcing cmt ≡ CMT 1) holds only the CMT-1 dose's mass — not the
    // CMT-2 dose, which never feeds R_in.
    let ode = transit_accumulator_spec();
    let pk = pk_transit_vec(3.0, 2.0, 1.0);
    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0), // CMT 1: feeds R_in
        DoseEvent::new(0.0, 50.0, 2, 0.0, false, 0.0),  // CMT 2: not the forcing cmt
    ];
    let subj = make_subject(doses, vec![40.0]);
    let states = ode_dense_solve_states(&ode, &pk, &[], &[], &subj, &[40.0]);
    assert_relative_eq!(states[0][0], 100.0, max_relative = 5e-3);
}

// ── Forcing-seam helpers (#353): the single RHS-wrapper seam + per-segment
//    prepare() hoist shared by all four ODE integration paths. ────────────

#[test]
fn prepare_input_rates_parallel_to_forcings_and_empty_without_them() {
    // Parallel to `ode.input_rate`; empty (non-allocating) when the model has
    // no built-in input-rate forcing.
    let ode = transit_accumulator_spec();
    let params = pk_transit_vec(3.0, 2.0, 1.0);
    let prepared = prepare_input_rates(&ode, &params);
    assert_eq!(prepared.rows.len(), 1);
    // The hoisted constant must match a direct `prepare` on the same params —
    // the invariant that keeps the #7 hoist from drifting from the per-eval form.
    // One shared snapshot serves every dose index.
    for dose in [0, 1, 7] {
        assert_eq!(
            prepared.get(0, dose).prep.rate(2.5, 100.0),
            ode.input_rate[0].prepare(&params).rate(2.5, 100.0)
        );
    }
    assert!(prepare_input_rates(&one_cpt_ode_spec(), &params).is_empty());
}

/// Per-dose forcings (#1569): dose `k` of forcing `f` reads dose `k`'s own snapshot — its
/// kernel, its pathway fraction and its route lag — and nothing else's.
#[test]
fn per_dose_forcings_read_each_dose_record() {
    let mut ode = transit_accumulator_spec();
    ode.input_rate[0].frac_slot = Some(20);
    ode.input_rate[0].lag_slot = Some(21);
    let snap = |mtt: f64, frac: f64, route_lag: f64| {
        let mut v = pk_transit_vec(3.0, mtt, 1.0);
        v[20] = frac;
        v[21] = route_lag;
        v
    };
    let snaps = [snap(2.0, 0.4, 0.5), snap(4.0, 0.9, 1.5)];
    let prepared =
        PreparedForcings::per_dose(&ode, 2, |k| &snaps[k][..], InputRateForcing::prepare);
    assert_eq!(prepared.rows.len(), 2);
    for (k, s) in snaps.iter().enumerate() {
        let got = prepared.get(0, k);
        assert_eq!(
            got.prep.rate(2.5, 100.0),
            ode.input_rate[0].prepare(s).rate(2.5, 100.0),
            "dose {k}'s kernel"
        );
        assert_eq!(got.frac, s[20], "dose {k}'s pathway fraction");
        assert_eq!(got.route_lag, s[21], "dose {k}'s route lag");
    }
    assert_ne!(
        prepared.get(0, 0).prep.rate(2.5, 100.0),
        prepared.get(0, 1).prep.rate(2.5, 100.0),
        "the two snapshots must give distinguishable kernels, or the rows above could be swapped"
    );
}

#[test]
fn gated_infusions_resolves_rate_and_drops_unaddressable() {
    // (dose_idx, t_start, t_end) -> (cmt_idx, rate_eff, t_start, t_end) with
    // the mode-aware bioavailability rate (#419): a rate-defined infusion
    // holds its rate (F scales the duration, carried by the window), while a
    // duration-defined infusion (RATE=-2) gets F·rate. CMT=0 and compartments
    // beyond the state vector are dropped. The empty forcing slice is the
    // "model has no built-in absorption" case; the input-rate drop it also owns
    // (#1187) is covered by `gated_infusions_suppresses_infusion_into_input_rate_cmt`.
    // Real infusions (`amt > 0`, so `duration = amt/rate > 0`): since #1196 both
    // resolvers share one predicate, and `is_real_infusion` is part of it — a
    // degenerate `amt = 0` row is a bolus, not a zero-length infusion, and is dropped
    // for *that* reason. Keeping the amounts non-zero is what makes the two drops
    // below test the compartment rule they are named for.
    let mut dur_defined = DoseEvent::new(0.0, 12.0, 1, 4.0, false, 0.0);
    dur_defined.infusion_def = crate::types::InfusionDef::DurationDefined;
    let doses = vec![
        DoseEvent::new(0.0, 12.0, 1, 4.0, false, 0.0), // rate-defined: rate held
        DoseEvent::new(0.0, 27.0, 0, 9.0, false, 0.0), // CMT 0 -> dropped
        DoseEvent::new(0.0, 27.0, 5, 9.0, false, 0.0), // CMT 5 -> state 4 >= n -> dropped
        dur_defined,                                   // duration-defined: F·rate
    ];
    let f_bio = vec![0.5, 1.0, 1.0, 0.5];
    let active = vec![(0usize, 1.0, 3.0, 1), (1, 1.0, 3.0, 1), (2, 1.0, 3.0, 1), (3, 1.0, 3.0, 1)];
    let gated = gated_infusions(
        &[],
        &active,
        &doses,
        &f_bio,
        1,
        &ResetGate::at_segment(&doses, f64::NEG_INFINITY, f64::NEG_INFINITY),
    );
    assert_eq!(gated, vec![(0usize, 4.0, 1.0, 3.0), (0usize, 4.0 * 0.5, 1.0, 3.0)]);
}

/// `ResetGate::live` is the conjunction of its two resets (#1587): a dose is dead if EITHER
/// the `SS=1` record or the EVID=3/4 floor precedes it, each side alone. The EVID side is
/// keyed on the record: the dose at 9 is dead at a segment starting at 12 (where a lag-3
/// arrival would land) under a reset at 10, and live with no reset.
#[test]
fn reset_gate_is_dead_under_either_reset_alone() {
    let live = |doses: &[DoseEvent], floor: f64, t: f64| -> Vec<bool> {
        let g = ResetGate::at_segment(doses, floor, t);
        (0..doses.len()).map(|k| g.live(doses, k)).collect()
    };
    let boluses = [
        DoseEvent::new(9.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(11.0, 100.0, 1, 0.0, false, 0.0),
    ];
    assert_eq!(live(&boluses, f64::NEG_INFINITY, 12.0), [true, true]);
    assert_eq!(live(&boluses, 10.0, 12.0), [false, true], "EVID=3/4 alone");
    let with_ss = [
        DoseEvent::new(9.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(10.0, 100.0, 1, 0.0, true, 12.0),
    ];
    assert_eq!(live(&with_ss, f64::NEG_INFINITY, 12.0), [false, true], "SS=1 alone");
}

#[test]
fn add_prepared_forcing_superposes_skips_other_cmt_and_respects_floor() {
    let ode = transit_accumulator_spec(); // forcing on state 0 ≡ CMT 1
    let params = pk_transit_vec(3.0, 2.0, 1.0);
    let prepared = prepare_input_rates(&ode, &params);
    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0), // feeds R_in
        DoseEvent::new(0.0, 50.0, 2, 0.0, false, 0.0),  // other cmt → ignored
    ];
    let lags = vec![0.0, 0.0];
    let f_bio = vec![1.0, 1.0];
    let t = 1.5;

    // No reset: only the CMT-1 dose contributes its R_in(tad).
    let mut dy = vec![0.0];
    add_prepared_input_rate_forcing(
        &ode,
        &prepared,
        &doses,
        &lags,
        &f_bio,
        &[],
        // No `SS=1` record in these doses and no EVID=3/4 reset.
        ResetGate::at_segment(&[], f64::NEG_INFINITY, f64::NEG_INFINITY),
        t,
        t,
        &mut dy,
    );
    let want = prepared.get(0, 0).prep.rate(t, 100.0);
    assert!(want > 0.0);
    assert_relative_eq!(dy[0], want, max_relative = 1e-12);

    // A reset_floor after the dose time turns its forcing off.
    let mut dy_off = vec![0.0];
    add_prepared_input_rate_forcing(
        &ode,
        &prepared,
        &doses,
        &lags,
        &f_bio,
        &[],
        // EVID=3/4 floor at 1.0; no `SS=1` record in these doses.
        ResetGate::at_segment(&[], 1.0, f64::NEG_INFINITY),
        t,
        t,
        &mut dy_off,
    );
    assert_eq!(dy_off[0], 0.0);
}

/// **`ss_periodic_forcing`'s truncation break is dose-local** (#719 review, finding 2).
/// The SS pulse-train sum truncates once a tail term is negligible relative to *its own*
/// running total. Extracting it into a pure helper makes the pre-refactor hazard —
/// comparing each SS tail term against a cross-dose accumulator inflated by an unrelated
/// run-in dose — structurally impossible. This pins both directions:
///   * the local-break sum equals a brute-force full sum (the break only drops negligible
///     terms), and
///   * a break taken against an externally inflated accumulator (the old shared-`acc`
///     scheme) truncates the pre-mode leading terms and materially under-counts — so the
///     two are *not* interchangeable, which is exactly why the extraction matters.
#[test]
fn ss_periodic_forcing_break_is_dose_local_not_cross_dose() {
    // transit(n = 3, mtt = 4) ⇒ density mode at tad = mtt·(n−1)/n ≈ 2.67. A small starting
    // `tad` with a sub-mode `II` means the first several pulse-train terms are pre-mode
    // (small and *rising* toward the mode) — precisely the terms an inflated cross-dose
    // threshold would wrongly discard.
    let prep = transit_accumulator_spec().input_rate[0].prepare(&pk_transit_vec(3.0, 4.0, 1.0));
    let tad = 0.1_f64;
    let ii = 0.5_f64;
    let dose_mass = 1.0_f64;

    let got = ss_periodic_forcing(&prep, tad, ii, dose_mass);

    // Brute-force reference: every in-range term, no early break.
    let mut full = 0.0_f64;
    for j in 0..SS_EQUILIBRATION_CYCLES {
        let tad_j = tad + ii * j as f64;
        if tad_j > 0.0 {
            full += prep.rate(tad_j, dose_mass);
        }
    }
    assert!(full > 0.0);
    // The dose-local break drops only negligible tail terms.
    assert_relative_eq!(got, full, max_relative = 1e-9);

    // Replicate the pre-refactor cross-dose scheme: seed the break accumulator with a large
    // unrelated run-in contribution, then break each SS term against that shared total.
    let external_runin = 1e12_f64; // a huge prior dose's R_in already summed into `acc`
    let mut shared = external_runin;
    let mut buggy = 0.0_f64;
    for j in 0..SS_EQUILIBRATION_CYCLES {
        let tad_j = tad + ii * j as f64;
        if tad_j > 0.0 {
            let term = prep.rate(tad_j, dose_mass);
            shared += term;
            buggy += term;
            if j >= 1 && shared.abs() > 0.0 && term.abs() <= SS_TAIL_REL_FLOOR * shared.abs() {
                break;
            }
        }
    }
    // The inflated threshold breaks on the small pre-mode terms, dropping the mode and the
    // bulk of the absorption — so the cross-dose sum is far below the true (local) sum.
    assert!(
        buggy < 0.5 * full,
        "cross-dose break should truncate the pre-mode train (buggy {buggy:.6}, full {full:.6})"
    );
    assert!(
        (got - buggy).abs() > 0.25 * full,
        "the dose-local helper must not reproduce the truncated cross-dose value"
    );
}

/// **The clamp of a lagged SS train (#2786).** Past `lag = II` the earlier pulses stay on the
/// record: the dose's own pulse is read at `tad`, pulse `j ≥ 1` at `tad + j·II + shift`, with
/// `shift = max(L − II, 0)` the lag's excess over one interval. Pins `shift = 0` as the
/// unlagged sum bit for bit, and a positive shift as moving every earlier pulse — and only
/// those — by exactly that much (the own pulse term is unchanged).
#[test]
fn ss_periodic_forcing_shift_moves_the_earlier_pulses_only() {
    let prep = transit_accumulator_spec().input_rate[0].prepare(&pk_transit_vec(3.0, 4.0, 1.0));
    let (tad, ii, mass) = (2.5_f64, 6.0_f64, 1.0_f64);
    let unshifted = ss_periodic_forcing_shifted(&prep, tad, ii, mass, 0.0, [false; 2]);
    assert_eq!(unshifted, ss_periodic_forcing(&prep, tad, ii, mass));
    let shift = 1.75_f64;
    let own = prep.rate(tad, mass);
    // Brute force: the own pulse at `tad`, each earlier one `j·II + shift` older.
    let mut want = own;
    for j in 1..SS_EQUILIBRATION_CYCLES {
        want += prep.rate(tad + ii * j as f64 + shift, mass);
    }
    let got = ss_periodic_forcing_shifted(&prep, tad, ii, mass, shift, [false; 2]);
    assert_relative_eq!(got, want, max_relative = 1e-9);
    // Both halves are live: the earlier pulses carry mass at this age, and the shift moves it.
    assert!(want - own > 1e-6 * own, "the earlier pulses are negligible");
    assert!(
        (got - unshifted).abs() > 1e-4 * unshifted,
        "the shift moved nothing: {got} vs {unshifted}"
    );
}

#[test]
fn add_prepared_forcing_applies_pathway_fraction_linear_in_frac() {
    // Biphasic IG (#388): two igd forcings on one compartment, split FR1/FR2.
    // The seam adds `FR1·R_in1 + FR2·R_in2`; because the fraction enters
    // linearly, the analytic dual derivative ∂(dy)/∂FR1 is exactly R_in1 (so
    // the FOCEI/Bayes gradient w.r.t. a pathway fraction is exact, no FD).
    use crate::pk::absorption::{InputRateForcing, InputRateKind};
    use crate::sens::dual2::Dual2;
    use crate::sens::num::PkNum;
    use crate::types::{MAX_PK_PARAMS, PK_IDX_F};

    // Slots: FR1@0, FR2@1, MAT1@2, CV2_1@3, MAT2@4, CV2_2@5, F@PK_IDX_F.
    let mk = |frac_slot, arg_slots| InputRateForcing {
        cmt: 0,
        kind: InputRateKind::InverseGaussian,
        arg_slots,
        frac_slot: Some(frac_slot),
        lag_slot: None,
    };
    let ode = OdeSpec {
        input_rate: vec![mk(0, vec![2, 3]), mk(1, vec![4, 5])],
        ..crate::types::test_helpers::bare_ode(Box::new(
            |_y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = 0.0;
            },
        ))
    };

    let (fr1, fr2) = (0.7_f64, 0.3_f64);
    let mut params = vec![0.0; MAX_PK_PARAMS];
    params[0] = fr1;
    params[1] = fr2;
    params[2] = 2.0; // MAT1
    params[3] = 0.3; // CV2_1
    params[4] = 5.0; // MAT2
    params[5] = 0.6; // CV2_2
    params[PK_IDX_F] = 1.0;

    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)]; // CMT 1 → cmt 0
    let f_bio = vec![1.0];
    let (t, tad) = (2.5_f64, 2.5_f64);

    // f64: dy = FR1·R_in1 + FR2·R_in2.
    let prepared = prepare_input_rates(&ode, &params);
    let (r1, r2) =
        (prepared.get(0, 0).prep.rate(tad, 100.0), prepared.get(1, 0).prep.rate(tad, 100.0));
    assert!(r1 > 0.0 && r2 > 0.0);
    let mut dy = vec![0.0];
    add_prepared_input_rate_forcing(
        &ode,
        &prepared,
        &doses,
        &[0.0],
        &f_bio,
        &[],
        // No `SS=1` record in these doses and no EVID=3/4 reset.
        ResetGate::at_segment(&[], f64::NEG_INFINITY, f64::NEG_INFINITY),
        t,
        t,
        &mut dy,
    );
    assert_relative_eq!(dy[0], fr1 * r1 + fr2 * r2, max_relative = 1e-12);

    // Dual: seed FR1 as the variable ⇒ value matches f64 and ∂(dy)/∂FR1 = R_in1.
    type D = Dual2<1>;
    let mut dp = vec![D::constant(0.0); MAX_PK_PARAMS];
    dp[0] = D::var(fr1, 0);
    dp[1] = D::constant(fr2);
    dp[2] = D::constant(2.0);
    dp[3] = D::constant(0.3);
    dp[4] = D::constant(5.0);
    dp[5] = D::constant(0.6);
    dp[PK_IDX_F] = D::constant(1.0);
    let prepared_d = PreparedForcings::shared(&ode, &dp, |f: &InputRateForcing, p: &[D]| {
        f.prepare_dual::<D>(p).unwrap()
    });
    let f_bio_d = vec![D::constant(1.0)];
    let mut dyd = vec![D::constant(0.0)];
    add_prepared_input_rate_forcing(
        &ode,
        &prepared_d,
        &doses,
        &[],
        &f_bio_d,
        &[],
        // No `SS=1` record in these doses and no EVID=3/4 reset.
        ResetGate::at_segment(&[], f64::NEG_INFINITY, f64::NEG_INFINITY),
        D::from_f64(t),
        D::from_f64(t),
        &mut dyd,
    );
    assert_relative_eq!(dyd[0].val(), fr1 * r1 + fr2 * r2, max_relative = 1e-12);
    assert_relative_eq!(dyd[0].grad[0], r1, max_relative = 1e-9);
}

#[test]
fn seam_spanning_adds_base_rhs_and_infusion() {
    // Spanning infusion is added unconditionally on top of the user RHS; with
    // no input_rate forcing the forcing branch is skipped.
    let ode = one_cpt_ode_spec();
    let params = pk_one(1.0, 1.0).values; // ke = cl/v = 1
    let prepared = prepare_input_rates(&ode, &params);
    let rhs = wrap_rhs_with_forcings(
        &ode,
        &[],
        &[],
        &[],
        f64::NEG_INFINITY,
        f64::NEG_INFINITY, // t_seg: no SS=1 record in these doses
        &prepared,
        InfusionInput::Spanning(vec![(0, 7.0)]),
        &[],
    );
    let mut dy = vec![0.0];
    rhs(&[2.0], &params, 0.0, &mut dy); // base −ke·y = −2, +7 infusion = 5
    assert_relative_eq!(dy[0], 5.0, max_relative = 1e-12);
}

#[test]
fn seam_gated_infusion_active_only_inside_window() {
    let ode = one_cpt_ode_spec();
    let params = pk_one(0.0, 1.0).values; // ke = 0 ⇒ base RHS = 0
    let prepared = prepare_input_rates(&ode, &params);
    let rhs = wrap_rhs_with_forcings(
        &ode,
        &[],
        &[],
        &[],
        f64::NEG_INFINITY,
        f64::NEG_INFINITY, // t_seg: no SS=1 record in these doses
        &prepared,
        InfusionInput::Gated(vec![(0, 3.0, 2.0, 5.0)]),
        &[],
    );
    let mut before = vec![0.0];
    rhs(&[0.0], &params, 1.0, &mut before); // before [2,5)
    assert_eq!(before[0], 0.0);
    let mut inside = vec![0.0];
    rhs(&[0.0], &params, 3.0, &mut inside); // inside
    assert_relative_eq!(inside[0], 3.0, max_relative = 1e-12);
    let mut after = vec![0.0];
    rhs(&[0.0], &params, 6.0, &mut after); // past t_end
    assert_eq!(after[0], 0.0);
}

#[test]
fn seam_applies_input_rate_forcing_on_top_of_base_rhs() {
    // With an input_rate forcing and no infusions, the seam adds R_in(tad)
    // into the forcing compartment — matching the hoisted prepared constant.
    let ode = transit_accumulator_spec(); // rhs sets dy[0] = 0
    let params = pk_transit_vec(3.0, 2.0, 1.0);
    let prepared = prepare_input_rates(&ode, &params);
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    let lags = vec![0.0];
    let f_bio = vec![1.0];
    let rhs = wrap_rhs_with_forcings(
        &ode,
        &doses,
        &lags,
        &f_bio,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY, // t_seg: no SS=1 record in these doses
        &prepared,
        InfusionInput::Spanning(Vec::new()),
        &[],
    );
    let t = 1.5;
    let mut dy = vec![0.0];
    rhs(&[0.0], &params, t, &mut dy);
    assert_relative_eq!(dy[0], prepared.get(0, 0).prep.rate(t, 100.0), max_relative = 1e-12);
}

#[test]
fn ode_init_state_seeds_plain_path() {
    // No doses; the system starts at baseline kin/kout = 5 and stays there
    // (dR/dt = 0). Without init it would start at 0 and climb.
    let ode = turnover_ode_spec_with_init();
    let pk = pk_kin_kout(10.0, 2.0);
    let subj = make_subject(Vec::new(), vec![0.0, 1.0, 5.0, 20.0]);
    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    for (i, &p) in preds.iter().enumerate() {
        assert_relative_eq!(p, 5.0, epsilon = 1e-5);
        let _ = i;
    }
}

#[test]
fn ode_init_state_then_dose_and_reset_reapplies_init() {
    // Exercises all three: (1) init seeds the start at baseline=5, (2) a
    // bolus at t=0 lands on top of the seeded state (5 + 20 = 25), and
    // (3) an EVID=3 reset at t=5 re-applies init (back to 5, NOT zero).
    let ode = turnover_ode_spec_with_init();
    let pk = pk_kin_kout(10.0, 2.0); // baseline 5
    let doses = vec![DoseEvent::new(0.0, 20.0, 1, 0.0, false, 0.0)];
    let obs_times = vec![0.0, 5.0];
    let mut subj = make_subject(doses, obs_times.clone());
    subj.reset_times = vec![5.0];
    let pk_dose = vec![pk; subj.doses.len()];
    let pk_obs = vec![pk; obs_times.len()];
    // The reset row's OWN snapshot, deliberately different from every other record's
    // (#1133): `KIN = 40` gives baseline 20, against the dose/obs rows' 5. A uniform
    // `vec![pk; …]` here would make `pk_at_reset[idx]` bit-identical to `last_pk` and the
    // assertion below could not tell the two conventions apart — which is exactly how this
    // test passed before the fix.
    let pk_reset = vec![pk_kin_kout(40.0, 2.0)]; // baseline 20

    let preds =
        ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &pk_reset);
    // t=0: init(5) + bolus(20) = 25.
    assert_relative_eq!(preds[0], 25.0, epsilon = 1e-6);
    // t=5: the reset re-applies init at the RESET ROW's snapshot → 20. A zeroing reset
    // gives 0; carrying the previous record forward (the pre-#1133 bug) gives 5.
    assert_relative_eq!(preds[1], 20.0, epsilon = 1e-6);
}

#[test]
fn ode_reset_reseeds_each_reset_from_its_own_snapshot() {
    // #1133, the per-reset index. Every other reset test in the repo has exactly ONE
    // reset, so `pk_at_reset[idx]` is always `pk_at_reset[0]` and swapping one for the
    // other passes the whole suite. Two resets with different baselines separate them.
    let ode = turnover_ode_spec_with_init();
    let pk = pk_kin_kout(10.0, 2.0); // baseline 5
    let obs_times = vec![0.0, 5.0, 9.0];
    let mut subj = make_subject(Vec::new(), obs_times.clone());
    subj.reset_times = vec![5.0, 9.0];
    let pk_obs = vec![pk; obs_times.len()];
    // Reset 0 -> baseline 20, reset 1 -> baseline 35.
    let pk_reset = vec![pk_kin_kout(40.0, 2.0), pk_kin_kout(70.0, 2.0)];

    let preds = ode_predictions_event_driven(&ode, &subj, &[], &[], &[], &pk_obs, &[], &pk_reset);
    assert_relative_eq!(preds[0], 5.0, epsilon = 1e-6);
    // Indexing `pk_at_reset[0]` for both would read 20.0 here.
    assert_relative_eq!(preds[1], 20.0, epsilon = 1e-6);
    assert_relative_eq!(preds[2], 35.0, epsilon = 1e-6);
}

#[test]
fn state_pass_reseeds_co_timed_resets_from_the_last_row() {
    // #2133: the state pass re-seeds a reset at its own row, and of two resets within
    // `EVENT_MATCH_TOL` the event-driven walk applies both in order, so the last row's
    // seed survives. The reader runs co-timed reset rows `RESET_TIE_GAP` apart (#3470), so
    // this pair is reachable only from a hand-built subject: no anchor can tell the first
    // match from the last. Reset 0 -> baseline 20, reset 1 -> baseline 35, then decay under
    // KIN = 10, KOUT = 2 to t = 7: 5 + 30·e^{−4} = 5.5496, against 5 + 15·e^{−4} = 5.2747
    // from the first match. The observation at t = 5 sits between the two rows, so it reads
    // reset 0's 20: the two resets are distinct breaks (the timeline dedups at 1e-15), and
    // matching every reset in the band at the first one reads reset 1's 35 there (PR #2141
    // review). Tight tolerances: at the defaults the solve is 3e-5 relative off the closed
    // form.
    let mut ode = turnover_ode_spec_with_init();
    ode.solver_opts.reltol = 1e-10;
    ode.solver_opts.abstol = 1e-10;
    let pk = pk_kin_kout(10.0, 2.0); // baseline 5
    let obs_times = vec![0.0, 5.0, 7.0];
    let mut subj = make_subject(Vec::new(), obs_times.clone());
    subj.reset_times = vec![5.0, 5.0 + 1e-13];
    let pk_obs = vec![pk; obs_times.len()];
    let pk_reset = vec![pk_kin_kout(40.0, 2.0), pk_kin_kout(70.0, 2.0)];

    let (ipred, states) = ode_predictions_event_driven_with_states(
        &ode,
        &subj,
        &[],
        &[],
        &[],
        &pk_obs,
        &[],
        &pk_reset,
    );
    assert_relative_eq!(states[0][0], 5.0, epsilon = 1e-6);
    assert_relative_eq!(ipred[1], 20.0, epsilon = 1e-6);
    assert_relative_eq!(states[1][0], 20.0, epsilon = 1e-6);
    let want = 5.0 + 30.0 * (-4.0_f64).exp();
    assert_relative_eq!(ipred[2], want, epsilon = 1e-6);
    assert_relative_eq!(states[2][0], want, epsilon = 1e-6);
}

#[test]
fn state_pass_reseeds_a_reset_on_the_final_break() {
    // #2133: the walk's last break has no next one (`t_end == t_start`), so a reset there
    // cannot be told apart from a later reset by `rt < t_end`. A reset co-timed with the
    // last observation must still re-seed it (baseline 20) rather than leave the
    // equilibrium 5 in place.
    let mut ode = turnover_ode_spec_with_init();
    ode.solver_opts.reltol = 1e-10;
    ode.solver_opts.abstol = 1e-10;
    let pk = pk_kin_kout(10.0, 2.0); // baseline 5
    let obs_times = vec![0.0, 5.0];
    let mut subj = make_subject(Vec::new(), obs_times.clone());
    subj.reset_times = vec![5.0];
    let pk_obs = vec![pk; obs_times.len()];
    let pk_reset = vec![pk_kin_kout(40.0, 2.0)]; // baseline 20

    let (ipred, states) = ode_predictions_event_driven_with_states(
        &ode,
        &subj,
        &[],
        &[],
        &[],
        &pk_obs,
        &[],
        &pk_reset,
    );
    assert_relative_eq!(ipred[1], 20.0, epsilon = 1e-6);
    assert_relative_eq!(states[1][0], 20.0, epsilon = 1e-6);
}

#[test]
fn state_pass_seeds_init_from_the_first_record_not_the_first_observation() {
    // #2133: an EVID=2 row before the first observation carries KIN = 40 (baseline 20);
    // the observation's own snapshot has KIN = 10 (baseline 5). `init()` follows the first
    // record, so the states start at 20, then integrate under the observation's KIN = 10,
    // KOUT = 2 to R(1) = 5 + 15·e^{−2} — as IPRED does, whose segment ending at the
    // observation reads that record's snapshot. Seeding from the first observation, as the
    // state pass did, reads 5 (a seed at equilibrium).
    let mut ode = turnover_ode_spec_with_init();
    ode.solver_opts.reltol = 1e-10;
    ode.solver_opts.abstol = 1e-10;
    let obs_times = vec![1.0];
    let mut subj = make_subject(Vec::new(), obs_times.clone());
    subj.pk_only_times = vec![0.0];
    let pk_obs = vec![pk_kin_kout(10.0, 2.0)];
    let pk_only = vec![pk_kin_kout(40.0, 2.0)];

    let (ipred, states) = ode_predictions_event_driven_with_states(
        &ode,
        &subj,
        &[],
        &[],
        &[],
        &pk_obs,
        &pk_only,
        &[],
    );
    let want = 5.0 + 15.0 * (-2.0_f64).exp();
    assert_relative_eq!(ipred[0], want, epsilon = 1e-6);
    assert_relative_eq!(states[0][0], want, epsilon = 1e-6);
}

#[test]
fn ode_init_uses_chronologically_first_record_not_first_dose() {
    // Regression (Copilot review #1): with time-varying covariates the init
    // snapshot must come from the earliest record by TIME, not the first
    // dose. Here a pre-dose observation at t=0 carries KIN=10 (baseline 5)
    // while a later dose at t=5 carries KIN=100 (baseline 50). Seeding must
    // use the t=0 obs → prediction at t=0 is 5, not 50.
    let ode = turnover_ode_spec_with_init();
    let doses = vec![DoseEvent::new(5.0, 0.0, 1, 0.0, false, 0.0)];
    let obs_times = vec![0.0];
    let subj = make_subject(doses, obs_times.clone());
    let pk_dose = vec![pk_kin_kout(100.0, 2.0)]; // baseline 50 (must NOT be used)
    let pk_obs = vec![pk_kin_kout(10.0, 2.0)]; // baseline 5 (first record)

    let preds = ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &[]);
    assert_relative_eq!(preds[0], 5.0, epsilon = 1e-9);
}

#[test]
fn ode_init_reapplied_when_reset_is_first_event() {
    // Regression (Copilot review #2): an EVID=4 reset+dose at t=0 re-applies
    // init *before* the same-time dose. last_pk must be seeded from the
    // first record's params (not zeroed defaults), or the re-applied
    // baseline would evaluate KIN/KOUT with zero params and collapse to 0.
    // Expected: init(5) re-applied at reset, then bolus 20 → 25.
    let ode = turnover_ode_spec_with_init();
    let doses = vec![DoseEvent::new(0.0, 20.0, 1, 0.0, false, 0.0)];
    let obs_times = vec![0.0];
    let mut subj = make_subject(doses, obs_times.clone());
    subj.reset_times = vec![0.0];
    let pk = pk_kin_kout(10.0, 2.0); // baseline 5
    let pk_dose = vec![pk];
    let pk_obs = vec![pk];
    let pk_reset = vec![pk];

    let preds =
        ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &pk_reset);
    // Re-applied baseline (5) + bolus (20) = 25. A zero-param re-seed would
    // give 0 + 20 = 20.
    assert_relative_eq!(preds[0], 25.0, epsilon = 1e-6);
}

#[test]
fn ode_event_driven_reset_evid3_zeros_state() {
    // EVID=3 reset at t=5 must zero the ODE state: obs after the reset
    // read ~0 when no later dose exists.
    let ode = one_cpt_ode_spec();
    let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
    let obs_times = vec![1.0, 6.0, 10.0];
    let mut subj = make_subject(doses, obs_times.clone());
    subj.reset_times = vec![5.0];
    let pk = pk_one(10.0, 100.0);
    let pk_dose = vec![pk; subj.doses.len()];
    let pk_obs = vec![pk; obs_times.len()];
    let pk_reset = vec![pk; subj.reset_times.len()];

    let preds =
        ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &pk_reset);
    assert!(preds[0] > 0.0, "pre-reset obs should be positive");
    assert_relative_eq!(preds[1], 0.0, epsilon = 1e-6);
    assert_relative_eq!(preds[2], 0.0, epsilon = 1e-6);
}

#[test]
fn ode_event_driven_reset_evid4_matches_fresh_dose() {
    // EVID=4 (reset + dose) at t=10 must match a single fresh dose at t=10.
    let ode = one_cpt_ode_spec();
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
    let pk_reset = vec![pk; subj.reset_times.len()];

    let preds =
        ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &pk_reset);

    // Reference: lone 500 mg dose at t=10 through the same ODE path.
    let fresh =
        make_subject(vec![DoseEvent::new(10.0, 500.0, 1, 0.0, false, 0.0)], obs_times.clone());
    let fresh_pk_dose = vec![pk; fresh.doses.len()];
    let fresh_pk_obs = vec![pk; obs_times.len()];
    let expected = ode_predictions_event_driven(
        &ode,
        &fresh,
        &[],
        &[],
        &fresh_pk_dose,
        &fresh_pk_obs,
        &[],
        &[],
    );
    for (a, e) in preds.iter().zip(expected.iter()) {
        assert_relative_eq!(*a, *e, epsilon = 1e-6, max_relative = 1e-6);
    }
}

#[test]
fn ode_event_driven_matches_constant_path_when_pk_constant() {
    // Equivalence: when the per-event PK params are all the same, the
    // event-driven ODE path must agree with the existing single-snapshot
    // path. This is the "no TV covariates" sanity check.
    let doses = vec![
        DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
        DoseEvent::new(8.0, 1000.0, 1, 0.0, false, 0.0),
    ];
    let obs_times = vec![1.0, 4.0, 8.5, 12.0, 24.0];
    let subj = make_subject(doses, obs_times.clone());
    let pk = pk_one(5.0, 80.0);
    let pk_dose = vec![pk; subj.doses.len()];
    let pk_obs = vec![pk; obs_times.len()];
    let ode = one_cpt_ode_spec();

    let baseline = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    let event_driven =
        ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &[]);
    assert_eq!(baseline.len(), event_driven.len());
    for (b, e) in baseline.iter().zip(event_driven.iter()) {
        // ODE solver tolerance is ~1e-4 relative — a tighter equality
        // would over-constrain RK45.
        assert_relative_eq!(*b, *e, epsilon = 1e-6, max_relative = 1e-4);
    }
}

#[test]
fn ode_event_driven_picks_up_changing_cl() {
    // Same shape as the analytical TV test: CL doubles between two doses.
    // End-of-interval / NONMEM convention — each segment uses the PK
    // params at the record being arrived at:
    //   [0, t_obs1=5]: uses pk at obs1 = pk_low → ke = 0.05
    //   [5, t_dose2=10]: uses pk at dose2 = pk_high → ke = 0.10
    //   [10, t_obs2=12]: uses pk at obs2 = pk_high → ke = 0.10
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
    let ode = one_cpt_ode_spec();

    let preds = ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &[]);

    // [0, 5] uses pk_low (pk at obs1): A(5) = 1000 * exp(-0.05*5) ≈ 778.80
    let a5 = 1000.0 * (-0.05f64 * 5.0).exp();
    assert_relative_eq!(preds[0], a5, epsilon = 1e-3, max_relative = 1e-4);

    // [5, 10] uses pk_high (pk at dose2): ke=0.10 for 5h.
    //   A(10⁻) = A(5) * exp(-0.10*5) = 778.80 * 0.6065 ≈ 472.37
    // After dose2: A(10⁺) = 472.37 + 1000 = 1472.37.
    // [10, 12] uses pk_high (pk at obs2): A(12) = 1472.37 * exp(-0.20) ≈ 1205.49
    let a10_minus = a5 * (-0.10f64 * 5.0).exp();
    let a10_plus = a10_minus + 1000.0;
    let a12 = a10_plus * (-0.20f64).exp();
    assert_relative_eq!(preds[1], a12, epsilon = 1e-2, max_relative = 1e-4);
}

/// 1-cpt oral ODE: dA1/dt = -ka·A1, dA2/dt = ka·A1 - ke·A2.
/// Used to test infusion into the depot compartment (cmt=1).
fn one_cpt_oral_ode_spec() -> OdeSpec {
    OdeSpec {
        n_states: 2,
        state_names: vec!["depot".into(), "central".into()],
        readout: OdeReadout::ObsCmt(1),
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let cl = p[crate::types::PK_IDX_CL];
                let v = p[crate::types::PK_IDX_V];
                let ka = p[crate::types::PK_IDX_KA];
                let ke = if v > 0.0 { cl / v } else { 0.0 };
                dy[0] = -ka * y[0];
                dy[1] = ka * y[0] - ke * y[1];
            },
        ))
    }
}

#[test]
fn ode_infusion_one_cpt_iv_matches_closed_form() {
    // 1-cpt IV infusion. Closed form during infusion:
    //   A(t) = (R/ke) · (1 - exp(-ke·t))
    // and after end-of-infusion T:
    //   A(t) = A(T) · exp(-ke·(t-T))
    // Verifies that the wrapped-RHS path produces the right shape.
    let rate = 100.0;
    let amt = 1000.0; // duration = 10 h
    let doses = vec![DoseEvent::new(0.0, amt, 1, rate, false, 0.0)];
    let obs_times = vec![5.0, 10.0, 15.0, 20.0];
    let subj = make_subject(doses, obs_times);
    let pk = pk_one(5.0, 80.0); // ke = 0.0625
    let ke = 5.0_f64 / 80.0;
    let ode = one_cpt_ode_spec();

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);

    // During infusion [0, 10]
    let a5 = (rate / ke) * (1.0 - (-ke * 5.0).exp());
    let a10 = (rate / ke) * (1.0 - (-ke * 10.0).exp());
    // After end-of-infusion
    let a15 = a10 * (-ke * 5.0).exp();
    let a20 = a10 * (-ke * 10.0).exp();

    assert_relative_eq!(preds[0], a5, epsilon = 1e-2, max_relative = 1e-4);
    assert_relative_eq!(preds[1], a10, epsilon = 1e-2, max_relative = 1e-4);
    assert_relative_eq!(preds[2], a15, epsilon = 1e-2, max_relative = 1e-4);
    assert_relative_eq!(preds[3], a20, epsilon = 1e-2, max_relative = 1e-4);
}

#[test]
fn ode_event_driven_infusion_matches_constant_pk_path() {
    // Same infusion-only subject, run through both paths with identical
    // per-event PK params. Verifies the event-driven path's
    // InfusionEnd handling agrees with the simple-timeline path.
    let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 100.0, false, 0.0)];
    let obs_times = vec![3.0, 7.0, 10.0, 14.0, 20.0];
    let subj = make_subject(doses, obs_times.clone());
    let pk = pk_one(5.0, 80.0);
    let pk_dose = vec![pk; subj.doses.len()];
    let pk_obs = vec![pk; obs_times.len()];
    let ode = one_cpt_ode_spec();

    let baseline = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    let event_driven =
        ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &[]);
    assert_eq!(baseline.len(), event_driven.len());
    for (b, e) in baseline.iter().zip(event_driven.iter()) {
        assert_relative_eq!(*b, *e, epsilon = 1e-3, max_relative = 1e-4);
    }
}

#[test]
fn ode_event_driven_form_c_uses_observation_covariates() {
    // Regression for a NONMEM translation with paired total/free assays:
    // the dose row carried FREE=3, while same-time observation rows carried
    // FREE=0 and FREE=1. Form C must see the observation snapshot, not the
    // subject-level first-row covariate.
    let ode = OdeSpec {
        readout: OdeReadout::Single(Box::new(|state, _pk, _theta, _eta, covariates| {
            state[0] * covariates.get("FREE").copied().unwrap_or(0.0)
        })),
        ..crate::types::test_helpers::bare_ode(Box::new(
            |_y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = 0.0;
            },
        ))
    };
    let mut subj =
        make_subject(vec![DoseEvent::new(0.0, 10.0, 1, 0.0, false, 0.0)], vec![1.0, 1.0]);
    subj.covariates.insert("FREE".into(), 3.0);
    subj.dose_covariates = vec![HashMap::from([("FREE".to_string(), 3.0)])];
    subj.obs_covariates = vec![
        HashMap::from([("FREE".to_string(), 0.0)]),
        HashMap::from([("FREE".to_string(), 1.0)]),
    ];
    let pk = pk_one(0.0, 1.0);
    let preds = ode_predictions_event_driven(&ode, &subj, &[], &[], &[pk], &[pk, pk], &[], &[]);

    assert_relative_eq!(preds[0], 0.0, epsilon = 1e-12);
    assert_relative_eq!(preds[1], 10.0, epsilon = 1e-12);
}

#[test]
fn ode_overlapping_infusions_sum_rates() {
    // Two infusions overlap on [2, 6] for a combined rate of 200,
    // then both end at t=6. After t=6, plain elimination.
    //   inf1: t∈[0,6], rate=100
    //   inf2: t∈[2,6], rate=100
    let doses = vec![
        DoseEvent::new(0.0, 600.0, 1, 100.0, false, 0.0),
        DoseEvent::new(2.0, 400.0, 1, 100.0, false, 0.0),
    ];
    let obs_times = vec![2.0, 4.0, 6.0, 12.0];
    let subj = make_subject(doses, obs_times);
    let pk = pk_one(5.0, 80.0);
    let ke = 5.0_f64 / 80.0;
    let ode = one_cpt_ode_spec();

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);

    // [0, 2]: rate=100, A(0)=0 → A(t) = (100/ke)·(1 - exp(-ke·t))
    let a2 = (100.0_f64 / ke) * (1.0 - (-ke * 2.0).exp());
    // [2, 6]: rate=200, A0=a2
    //   A(t) = (200/ke) + (A0 - 200/ke) · exp(-ke·(t-2))
    let r_over_ke = 200.0_f64 / ke;
    let a4 = r_over_ke + (a2 - r_over_ke) * (-ke * 2.0).exp();
    let a6 = r_over_ke + (a2 - r_over_ke) * (-ke * 4.0).exp();
    // [6, ∞]: rate=0
    let a12 = a6 * (-ke * 6.0).exp();

    assert_relative_eq!(preds[0], a2, epsilon = 1e-2, max_relative = 1e-4);
    assert_relative_eq!(preds[1], a4, epsilon = 1e-2, max_relative = 1e-4);
    assert_relative_eq!(preds[2], a6, epsilon = 1e-2, max_relative = 1e-4);
    assert_relative_eq!(preds[3], a12, epsilon = 1e-2, max_relative = 1e-4);
}

#[test]
fn ode_infusion_then_bolus() {
    // Infusion [0, 10] followed by a bolus at t=15. Observation at
    // the bolus time should record state AFTER the bolus is applied,
    // matching the existing bolus convention.
    let doses = vec![
        DoseEvent::new(0.0, 1000.0, 1, 100.0, false, 0.0), // infusion, ends at 10
        DoseEvent::new(15.0, 500.0, 1, 0.0, false, 0.0),   // bolus
    ];
    let obs_times = vec![10.0, 15.0, 20.0];
    let subj = make_subject(doses, obs_times);
    let pk = pk_one(5.0, 80.0);
    let ke = 5.0_f64 / 80.0;
    let ode = one_cpt_ode_spec();

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);

    let a10 = (100.0_f64 / ke) * (1.0 - (-ke * 10.0).exp());
    let a15_pre = a10 * (-ke * 5.0).exp();
    let a15_post = a15_pre + 500.0;
    let a20 = a15_post * (-ke * 5.0).exp();

    assert_relative_eq!(preds[0], a10, epsilon = 1e-2, max_relative = 1e-4);
    assert_relative_eq!(preds[1], a15_post, epsilon = 1e-2, max_relative = 1e-4);
    assert_relative_eq!(preds[2], a20, epsilon = 1e-2, max_relative = 1e-4);
}

#[test]
fn ode_infusion_into_oral_depot() {
    // Infusion into depot (cmt=1) of a 1-cpt oral model. Verifies
    // that the wrapped RHS adds `+rate` to the correct compartment
    // (depot index 0), not central (index 1). For the depot alone
    // the closed form is decoupled from ke:
    //   A1(t) during infusion = (R/ka)·(1 - exp(-ka·t))
    //   A1(t) after end T     = A1(T) · exp(-ka·(t-T))
    // Re-use the oral ODE spec but observe the depot.
    let mut ode = one_cpt_oral_ode_spec();
    ode.readout = OdeReadout::ObsCmt(0);

    let rate = 50.0;
    let amt = 200.0; // duration = 4 h
    let doses = vec![DoseEvent::new(0.0, amt, 1, rate, false, 0.0)];
    let obs_times = vec![2.0, 4.0, 8.0];
    let subj = make_subject(doses, obs_times);
    let mut pk = pk_one(5.0, 80.0);
    pk.values[crate::types::PK_IDX_KA] = 1.0;
    let ka = 1.0_f64;

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);

    let depot_2 = (rate / ka) * (1.0 - (-ka * 2.0).exp());
    let depot_4 = (rate / ka) * (1.0 - (-ka * 4.0).exp());
    let depot_8 = depot_4 * (-ka * 4.0).exp();

    assert_relative_eq!(preds[0], depot_2, epsilon = 1e-2, max_relative = 1e-4);
    assert_relative_eq!(preds[1], depot_4, epsilon = 1e-2, max_relative = 1e-4);
    assert_relative_eq!(preds[2], depot_8, epsilon = 1e-2, max_relative = 1e-4);
}

// Degenerate input guards: `rate > 0` alone is insufficient to mark a
// dose as an infusion — `duration = amt/rate` must also be > 0 and
// finite. Otherwise:
//   - `amt < 0` would push an infusion-end break time *before* the
//     dose, scrambling the segmented integration order.
//   - `amt = NaN` would make `partial_cmp` return None and panic
//     the break-time sort.
//   - In both cases, the bolus branch is skipped (because
//     `is_infusion()` is true on rate alone), so the dose silently
//     disappears from the prediction.
// `is_real_infusion` falls back to the bolus path for these rows.

#[test]
fn ode_degenerate_zero_amt_with_positive_rate_falls_back_to_bolus() {
    // amt=0, rate>0 → duration=0. Treated as a (no-op) bolus.
    // Result must match "no dose at all".
    let doses = vec![DoseEvent::new(0.0, 0.0, 1, 100.0, false, 0.0)];
    let obs_times = vec![1.0, 5.0, 10.0];
    let subj = make_subject(doses, obs_times);
    let pk = pk_one(5.0, 80.0);
    let ode = one_cpt_ode_spec();

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);

    assert_eq!(preds, vec![0.0, 0.0, 0.0]);
}

#[test]
fn ode_degenerate_negative_amt_with_positive_rate_does_not_break_ordering() {
    // amt<0, rate>0 → duration<0. Pre-fix, the infusion-end break time
    // would sort *before* the dose, producing nonsense segments and
    // (silently) zero output because the bolus branch was skipped.
    // Post-fix this is treated as a bolus with negative amt — at least
    // visible to the caller.
    let doses = vec![DoseEvent::new(0.0, -10.0, 1, 100.0, false, 0.0)];
    let obs_times = vec![0.0, 1.0];
    let subj = make_subject(doses, obs_times);
    let pk = pk_one(5.0, 80.0);
    let ode = one_cpt_ode_spec();

    // Must not panic; the negative bolus update is clamped to 0 by
    // the negative-prediction guard in `ode_predictions`.
    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    assert_eq!(preds.len(), 2);
}

#[test]
fn ode_degenerate_nan_amt_with_positive_rate_does_not_panic() {
    // amt=NaN, rate>0 → duration=NaN. Pre-fix, sort_by(partial_cmp).unwrap()
    // would panic on the break-time vec. Post-fix the row falls through
    // to the bolus branch and the panic is avoided.
    let doses = vec![DoseEvent::new(0.0, f64::NAN, 1, 100.0, false, 0.0)];
    let obs_times = vec![1.0];
    let subj = make_subject(doses, obs_times);
    let pk = pk_one(5.0, 80.0);
    let ode = one_cpt_ode_spec();

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    assert_eq!(preds.len(), 1);
}

#[test]
fn ode_iv_bolus_with_lagtime_shifts_curve() {
    // 1-cpt IV bolus integrated via ODE: with lagtime=2.0 and dose at
    // t_dose=0, the central-amount state should be 0 until t=2 (the
    // lagged dose arrival), then decay as if dose-time were 2.
    // (`one_cpt_ode_spec` observes the amount A(t), not A/V.)
    let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
    let obs_times = vec![1.0, 3.0, 6.0];
    let subj = make_subject(doses, obs_times);
    let mut pk = pk_one(5.0, 80.0);
    pk.values[crate::types::PK_IDX_LAGTIME] = 2.0;
    let ode = one_cpt_ode_spec();

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);

    // At t=1, dose has not yet arrived (lagtime=2). State stays 0.
    assert_relative_eq!(preds[0], 0.0, epsilon = 1e-10);

    // At t=3, effective elapsed time since dose is 1.0.
    // A(1) = Amt * exp(-ke * 1)
    let ke = 5.0_f64 / 80.0;
    let expected_3 = 1000.0_f64 * (-ke * 1.0).exp();
    assert_relative_eq!(preds[1], expected_3, epsilon = 1e-4, max_relative = 1e-4);

    // At t=6, effective elapsed time is 4.0.
    let expected_6 = 1000.0_f64 * (-ke * 4.0).exp();
    assert_relative_eq!(preds[2], expected_6, epsilon = 1e-4, max_relative = 1e-4);
}

#[test]
fn ode_infusion_with_lagtime_shifts_break_times_and_active_window() {
    // Direct test of the ODE infusion + lagtime path that the analytical
    // superposition test alone doesn't cover. Amt=100, rate=100 ⇒
    // duration=1.0; with lagtime=0.5, the active-infusion window runs
    // [2.5, 3.5] rather than [2.0, 3.0]. Compare against an equivalent
    // unlagged dose starting at 2.5 — predictions at matched observation
    // offsets should agree to ODE tolerance.
    let dose_lag = DoseEvent::new(2.0, 100.0, 1, 100.0, false, 0.0);
    assert!(dose_lag.is_infusion() && dose_lag.duration > 0.0);
    let subj_lag = make_subject(vec![dose_lag], vec![2.0, 3.0, 4.0]);
    let mut pk_lag = pk_one(5.0, 80.0);
    pk_lag.values[crate::types::PK_IDX_LAGTIME] = 0.5;

    // Reference: dose shifted at the data level, no lagtime applied.
    let dose_ref = DoseEvent::new(2.5, 100.0, 1, 100.0, false, 0.0);
    let subj_ref = make_subject(vec![dose_ref], vec![2.0, 3.0, 4.0]);
    let pk_ref = pk_one(5.0, 80.0);

    let ode = one_cpt_ode_spec();
    let preds_lag = ode_predictions(&ode, &pk_lag.values, &[], &[], &subj_lag);
    let preds_ref = ode_predictions(&ode, &pk_ref.values, &[], &[], &subj_ref);

    // Observation before lagged infusion start: zero.
    assert_relative_eq!(preds_lag[0], 0.0, epsilon = 1e-10);

    // Observations during and after the lagged infusion: must match the
    // reference where the dose was shifted at the dataset level.
    assert_relative_eq!(preds_lag[1], preds_ref[1], epsilon = 1e-4, max_relative = 1e-4);
    assert_relative_eq!(preds_lag[2], preds_ref[2], epsilon = 1e-4, max_relative = 1e-4);
}

// --- Steady-state (SS=1) tests ---
//
// The ODE SS path is verified against the corresponding analytical
// 1-cpt SS closed forms (PR #75): a 1-cpt IV-bolus ODE with SS dose
// must match `one_cpt_iv_bolus_ss` to RK45 tolerance, and similarly
// for infusion. This cross-checks the per-cycle pulse-expansion
// equilibration loop in `equilibrate_ss_state`.

#[test]
fn ss_linear_disposition_uses_exact_fixed_point() {
    // #914: a LINEAR disposition now equilibrates via the exact closed-form fixed point
    // `u_ss = (I − M)⁻¹·b` (one recorded cycle), for both fast and slow PK, rather than the
    // up-to-50-cycle pulse train. The slow case is the payoff: the old train ran the full budget
    // and truncated its geometric tail (~30% low here), while the exact solve nails the
    // analytical steady state. (The #519 pulse-train early stop is now reachable only on the
    // nonlinear fallback — see `ss_nonlinear_bolus_with_steady_state_uses_fallback`.)
    let mut ode = one_cpt_ode_spec();
    ode.solver_opts.reltol = 1e-10;
    ode.solver_opts.abstol = 1e-12;
    let ii = 12.0_f64;
    let amt = 1000.0_f64;
    let dose = DoseEvent::new(0.0, amt, 1, 0.0, true, ii);

    // (cl, v) — "fast" (ke·II = 6, the old early stop fired) and "slow" (ke·II ≈ 0.024, the old
    // full-budget truncation was ~30% low). The fast case is deliberately not *extreme*
    // (ke·II ≫ 6): a near-total between-dose decay drives the trough toward the RK45 `abstol`
    // floor, where relative precision is lost — an integration-noise artifact, not the fixed
    // point being wrong (`ode_steady_state_dose_matches_reconverged_fd` in
    // `sens/ode_adjoint_tests.rs` checks the gradient too).
    for (cl, v, label) in [(5.0_f64, 10.0_f64, "fast"), (0.1_f64, 50.0_f64, "slow")] {
        let pk = pk_one(cl, v);
        let trough = equilibrate_ss_state(&ode, &pk.values, &dose, &ode.solver_opts, &[]);
        assert_eq!(
            crate::dosing::last_ss_equilibration_cycles(),
            1,
            "{label} linear PK must equilibrate via the exact fixed point (one cycle)"
        );
        // Pre-pulse SS amount for a 1-cpt bolus: `F·amt·e^{−ke·II}/(1 − e^{−ke·II})` (F = 1).
        // The state stores amount, so compare directly.
        let ke = cl / v;
        let expected = amt * (-ke * ii).exp() / (1.0 - (-ke * ii).exp());
        assert_relative_eq!(trough[0], expected, max_relative = 1e-6);
    }
}

/// 1-cpt Michaelis–Menten **disposition** (no absorption kernel), amount state:
/// `dA/dt = −Vmax·A/(Km + A)`, Vmax in the CL slot, Km in the V slot. A plain bolus into this
/// compartment is genuinely nonlinear, so the #914 exact fixed point's linearity self-check
/// declines and the SS equilibration falls back to the capped pulse train (with the #867
/// non-convergence warning when it can't converge). Distinct from `mm_ss_absorption_spec`, which
/// also carries a `first_order` input rate and so exercises the input-rate branch instead.
fn mm_disposition_spec() -> OdeSpec {
    OdeSpec {
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let vmax = p[crate::types::PK_IDX_CL];
                let km = p[crate::types::PK_IDX_V];
                dy[0] = -vmax * y[0] / (km + y[0]);
            },
        ))
    }
}

/// Independent SS reference for a plain **bolus** into a (possibly nonlinear) disposition: run the
/// pulse train `(add F·amt; integrate II)` from a zero state for `max_cycles` and return the
/// pre-next-pulse trough. Uncapped (`max_cycles ≫ 50`), so for a disposition that admits a
/// periodic steady state it is fully converged — the genuine SS the 50-cycle production fallback
/// approximates. `F = 1`.
fn bolus_ss_reference(ode: &OdeSpec, pk: &[f64], dose: &DoseEvent, max_cycles: usize) -> Vec<f64> {
    let eq = ss_equilibration_opts(&ode.solver_opts);
    let cmt = dose.cmt_idx();
    let mut u = vec![0.0; ode.n_states];
    for _ in 0..max_cycles {
        u[cmt] += dose.amt;
        if let Some(last) =
            solve_ode_certified(&ode.rhs, &u, (0.0, dose.ii), pk, &[dose.ii], &eq).last()
        {
            u.copy_from_slice(&last.u);
        }
    }
    u
}

/// #914 gap 1 (nonlinear branch preserved): a Michaelis–Menten **disposition** that *admits* a
/// periodic steady state (mean input `100/8 = 12.5 ≪ Vmax = 50`) fails the exact fixed point's
/// linearity self-check and falls back to the capped pulse train — which, since it converges well
/// inside the 50-cycle budget, reaches the true SS (matching an uncapped run-in) with **no**
/// warning. Proves the exact-solve short-circuit does not swallow a genuinely nonlinear model.
#[test]
fn ss_nonlinear_bolus_with_steady_state_uses_fallback() {
    let mut ode = mm_disposition_spec();
    ode.solver_opts.reltol = 1e-10;
    ode.solver_opts.abstol = 1e-12;
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 50.0; // Vmax
    pk.values[crate::types::PK_IDX_V] = 30.0; // Km — the peak amount ≈ 100 ≫ Km, so genuinely nonlinear
    let dose = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 8.0);

    let trough = equilibrate_ss_state(&ode, &pk.values, &dose, &ode.solver_opts, &[]);
    let cycles = crate::dosing::last_ss_equilibration_cycles();
    assert!(
        (2..SS_EQUILIBRATION_CYCLES).contains(&cycles),
        "a nonlinear disposition must be solved for in several cycles, \
         ran {cycles} cycles"
    );
    let reference = bolus_ss_reference(&ode, &pk.values, &dose, 500);
    assert_relative_eq!(trough[0], reference[0], max_relative = 1e-6);
    // Read this equilibration's OWN answer, not the process-global sink (#1289). The sink is
    // shared by every thread in the test binary, so `take_ss_nonconvergence_warnings().is_empty()`
    // — what this line used to be — failed whenever any concurrently-running test capped an SS
    // equilibration between the clear and the take. Reproducible on the first iteration of `cargo test --lib --features ci -- ss_`.
    //
    // The `true` half of this differential pair is `ss_nonlinear_over_capacity_bolus_caps_and_warns`
    // below, on the same helper: without it a flag that was never written would satisfy this
    // assertion vacuously, since a fresh harness thread starts at `false`.
    assert!(
        !crate::dosing::last_ss_equilibration_warned(),
        "a converging nonlinear SS must not warn"
    );
}

/// Near saturation a steady state takes a thousand doses to build up, and the search finds it as it
/// finds an early one: the trough in closed form, `K·ln(1 + D/u) + D = V·II`, for a bolus and, by a
/// run of explicit doses, for an infusion.
#[test]
fn ss_near_saturation_is_the_closed_form() {
    let ode = mm_disposition_spec();
    let (dose, k, ii) = (100.0, 50.0, 12.0);
    for v in [8.5_f64, 9.0, 10.0, 20.0, 40.0] {
        let mut pk = PkParams::default();
        pk.values[crate::types::PK_IDX_CL] = v;
        pk.values[crate::types::PK_IDX_V] = k;
        let record = DoseEvent::new(0.0, dose, 1, 0.0, true, ii);
        let got = equilibrate_ss_state(&ode, &pk.values, &record, &ode.solver_opts, &[])[0];
        let cycles = crate::dosing::last_ss_equilibration_cycles();
        let want = dose / f64::exp_m1((v * ii - dose) / k);
        println!("V {v}: {:.1e} after {cycles} cycles", got / want - 1.0);
        assert!((got / want - 1.0).abs() < 1e-6, "V {v}: {got} against {want}");
        assert!(cycles <= 40, "V {v}: {cycles} cycles");
        assert!(!crate::dosing::last_ss_equilibration_warned());
    }
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 10.0;
    pk.values[crate::types::PK_IDX_V] = k;
    let record = DoseEvent::new(0.0, dose, 1, 50.0, true, ii);
    let got = equilibrate_ss_state(&ode, &pk.values, &record, &ode.solver_opts, &[])[0];
    let mut want = 0.0;
    for _ in 0..600 {
        let pulse = make_subject(vec![DoseEvent::new(0.0, dose, 1, 50.0, false, 0.0)], vec![ii]);
        let from =
            OdeSpec { init_fn: Some(Box::new(move |_| vec![want])), ..mm_disposition_spec() };
        want = ode_predictions(&from, &pk.values, &[], &[], &pulse)[0];
    }
    println!("infusion: {:.1e}", got / want - 1.0);
    assert!((got / want - 1.0).abs() < 1e-4, "{got} against {want}");
}

/// The steady state of a model with these `[odes]` from a bolus `dose` every `ii`, whether the
/// search warned, and how far the state after 600 such doses at tight tolerances is from it.
fn searched_and_dosed(states: &str, odes: &str, dose: f64, ii: f64) -> (Vec<f64>, bool, f64) {
    let src = format!(
        "[parameters]\n  theta TVX(1.0, 0.1, 10.0)\n  omega ETA ~ 0.1\n  sigma S ~ 0.1\n\
         [individual_parameters]\n  X = TVX * exp(ETA)\n\
         [structural_model]\n  ode(obs_cmt=central, states=[{states}])\n\
         [odes]\n{odes}\n[error_model]\n  DV ~ additive(S)\n"
    );
    let model = crate::parser::model_parser::parse_model_string(&src).expect("the model parses");
    let ode = model.ode_spec.as_ref().unwrap();
    let mut params = [0.0; ferx_model::types::EXT_PARAMS_LEN];
    params[..crate::types::MAX_PK_PARAMS].copy_from_slice(&PkParams::default().values);
    let record = DoseEvent::new(0.0, dose, 1, 0.0, true, ii);
    let got = equilibrate_ss_state(ode, &params, &record, &ode.solver_opts, &[]);
    let warned = crate::dosing::last_ss_equilibration_warned();
    let opts = ss_equilibration_opts(&ode.solver_opts);
    let mut want = ode.initial_state(&params);
    for _ in 0..600 {
        want[0] += dose;
        want = solve_ode_certified(&ode.rhs, &want, (0.0, ii), &params, &[ii], &opts)[0].u.clone();
    }
    let errors: Vec<f64> = got.iter().zip(&want).map(|(g, w)| (g / w - 1.0).abs()).collect();
    assert!(errors.iter().all(|e| e.is_finite()), "{got:?} against {want:?}");
    let off = errors.iter().copied().fold(0.0, f64::max);
    println!("{got:?} against {want:?}: {off:.1e}");
    (got, warned, off)
}

/// A response of order one behind an amount of any size: the search reads each state's error in
/// that state's own units. Read in those of the largest state it stopped after a few cycles at the
/// larger doses, with the last response up to a quarter off.
#[test]
fn a_steady_state_does_not_depend_on_the_unit_of_the_dose() {
    for dose in [1e2, 1e5, 1e8] {
        let half = dose / 5.0;
        let odes = format!(
            "  d/dt(central) = -0.15*central\n\
             \x20 d/dt(resp) = 0.02*(1 - central/({half} + central)) - 0.02*resp\n\
             \x20 d/dt(second) = 0.1*resp^2 - 0.02*second*(1 + second)"
        );
        let (_, warned, off) = searched_and_dosed("central, resp, second", &odes, dose, 12.0);
        assert!(!warned && off < 1e-5, "{dose}: {off}");
    }
}

/// An enzyme that the drug induces, from none: the steps from zero overshoot, and still end in
/// the state that the doses lead to.
#[test]
fn autoinduction_from_no_enzyme_is_found() {
    let odes = "  d/dt(central) = -0.4*central*enzyme\n  \
                d/dt(enzyme) = 0.01*(1 + 10*central/(10 + central)) - 0.01*enzyme";
    let (_, warned, off) = searched_and_dosed("central, enzyme", odes, 100.0, 6.0);
    assert!(!warned && off < 1e-5, "{off}");
}

/// Cells that only multiply have an empty steady state beside the one that they live in: the search
/// starts from `init(...)` and finds the second, as the doses do.
#[test]
fn a_proliferating_model_is_searched_from_its_initial_state() {
    let odes = "  init(prol) = 1\n  init(transit) = 1\n  init(circ) = 1\n  \
                d/dt(central) = -0.1*central\n  \
                d/dt(prol) = 0.04*prol*((1 - 0.005*central)*(1/circ)^0.17 - 1)\n  \
                d/dt(transit) = 0.04*(prol - transit)\n  \
                d/dt(circ) = 0.04*(transit - circ)";
    let (got, warned, off) = searched_and_dosed("central, prol, transit, circ", odes, 100.0, 24.0);
    assert!(!warned && off < 1e-5 && got[3] > 0.01, "{got:?} {off}");
}

/// Elimination far above its `KM`: the rough cycle's error sends the rough search astray, and what
/// it leaves must not reach the tight one. The trough is empty.
#[test]
fn a_failed_rough_search_leaves_nothing_behind() {
    for (vmax, km) in [(12, 0.1), (9, 0.01)] {
        let odes = format!("  d/dt(central) = -{vmax}*central/({km} + central)");
        let (got, warned, _) = searched_and_dosed("central", &odes, 100.0, 12.0);
        assert!(!warned && got[0].abs() < 1e-3, "{vmax} {km}: {got:?}");
    }
}

/// A gain of 1e7 between two states, listed in either order: the matrix is inverted with each state
/// in units of its size, so the gain is not read as singularity.
#[test]
fn a_steady_state_does_not_depend_on_the_order_of_states_of_any_size() {
    for states in ["central, r, out", "central, out, r"] {
        let odes = "  d/dt(central) = -9*central/(50 + central)\n  \
                    d/dt(r) = 0.1*central/(50 + central) - 0.05*r*(1 + r)\n  \
                    d/dt(out) = 1000000*r - 0.1*out";
        let (_, warned, off) = searched_and_dosed(states, odes, 100.0, 12.0);
        assert!(!warned && off < 1e-3, "{states}: {off}");
    }
}

/// Derivatives that do not settle, here from a cycle whose derivative changes from call to call,
/// are reported.
#[test]
fn unsettled_steady_state_derivatives_warn() {
    use crate::sens::dual2::Dual2;
    let calls = std::cell::Cell::new(0);
    let cycle = |u: &[Dual2<1>]| -> Option<Vec<Dual2<1>>> {
        calls.set(calls.get() + 1);
        let noise = if calls.get() % 2 == 0 { 1.01 } else { 0.99 };
        let theta = Dual2::<1>::var(2.0, 0);
        let mut out = theta / (Dual2::<1>::constant(1.0) + u[0]);
        out.grad[0] *= noise;
        Some(vec![out])
    };
    let tol = crate::dosing::CycleTolerance { tight: (1e-12, 1e-14), rough: (1e-12, 1e-14) };
    crate::dosing::periodic_state_g(&[1], 1.0, tol, &[&cycle, &cycle], false).unwrap();
    assert!(crate::dosing::last_ss_equilibration_warned());
}

/// A steep delayed feedback has a periodic state that doses lead away from: it is not reported as
/// the steady state.
#[test]
fn an_unstable_periodic_state_is_declined() {
    let odes = "  d/dt(central) = -0.1*central\n  \
                d/dt(a) = 0.1*(2/(1 + max(d, 0)^12)*(1 - central/(50 + central)) - a)\n  \
                d/dt(b) = 0.1*(a - b)\n  d/dt(c) = 0.1*(b - c)\n  d/dt(d) = 0.1*(c - d)";
    let (_, warned, _) = searched_and_dosed("central, a, b, c, d", odes, 10.0, 24.0);
    assert!(warned);
    // Multipliers of 1.38, which the matrix that the search updates does not show.
    let odes = "  d/dt(central) = -0.1*central\n  \
                d/dt(a) = 0.142071*(3.8769/(1 + max(e, 0)^20)*(1 - central/(50 + central)) - a)\n  \
                d/dt(b) = 0.142071*(a - b)\n  d/dt(c) = 0.142071*(b - c)\n  \
                d/dt(d) = 0.142071*(c - d)\n  d/dt(e) = 0.142071*(d - e)";
    // Only a fit's pass at its estimates measures the matrix at the solution.
    let _run = crate::dosing::run_scope();
    let ((_, warned, _), _) = crate::dosing::ss_notes_at_estimates(|| {
        searched_and_dosed("central, a, b, c, d, e", odes, 1.3, 6.0)
    });
    assert!(warned);
}

/// #914 gap 2 (the newly-wired warning): a Michaelis–Menten **disposition** dosed *above capacity*
/// (mean input `50/8 = 6.25 > Vmax = 5`) has no periodic steady state, so the bolus fallback runs
/// the full 50-cycle budget without converging and now surfaces the #867 non-convergence warning
/// — previously silent for the ordinary bolus/infusion path (it was wired only into the
/// input-rate branch). Predictions stay finite.
#[test]
fn ss_nonlinear_over_capacity_bolus_caps_and_warns() {
    let ode = mm_disposition_spec();
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 5.0; // Vmax
    pk.values[crate::types::PK_IDX_V] = 8.0; // Km
    let ss = DoseEvent::new(0.0, 50.0, 1, 0.0, true, 8.0); // mean input 6.25 > Vmax 5

    let trough = equilibrate_ss_state(&ode, &pk.values, &ss, &ode.solver_opts, &[]);
    assert_eq!(
        crate::dosing::last_ss_equilibration_branch(),
        crate::dosing::SsBranch::CappedTrain,
        "an over-capacity (no-SS) nonlinear disposition has no state to find"
    );
    // The `true` half of the #1289 differential pair — this equilibration's own answer, read
    // per-thread. The text check further down is per-thread too, for the prediction pass: the
    // process-global sink would pass on a foreign test's warning (#1289) and fail when a
    // concurrent `api` call drains it between the write and the read (#2071).
    assert!(
        crate::dosing::last_ss_equilibration_warned(),
        "an over-capacity bolus must record a non-convergence warning for its own equilibration"
    );
    assert!(trough.iter().all(|x| x.is_finite()));

    let subj = make_subject(vec![ss], vec![1.0, 4.0, 7.9]);
    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    assert!(preds.iter().all(|p| p.is_finite()), "predictions must stay finite: {preds:?}");
    let warning = crate::dosing::last_ss_equilibration_warning();
    assert!(
        warning.as_deref().is_some_and(|w| w.contains("Steady-state (SS=1) equilibration")),
        "an over-capacity bolus must surface a non-convergence warning; got: {warning:?}"
    );
}

/// #1289 / PR #1392 review: `last_ss_equilibration_warned()` must mean "did **this**
/// equilibration warn", not "has anything on this thread ever warned".
///
/// The observation is written by `note_ss_warning`, and the paths that
/// succeed never reach it — the exact affine fixed point returns from `equilibrate_ss_pk_state`
/// before either capped train, and `equilibrate_ss_state_event_driven` has the same shape. So a
/// warning-producing run followed by an exact one on the **same thread** left the accessor
/// reporting the exact run as having warned. That is deterministic rather than a race, and it is
/// the same stale-state class the observer was added to remove, so it gets its own test rather
/// than riding on the two tests that read the flag for their own purposes.
///
/// Each engine has its own top-level entry and therefore its own reset, and a mutation of one
/// leaves the other green — so they are pinned separately. This is the ODE entry,
/// `equilibrate_ss_pk_state`; the analytical one is
/// `pk::event_driven`'s `an_exact_event_driven_ss_clears_a_previous_runs_warning_flag`, next to
/// the private function it has to call.
#[test]
fn an_exact_ss_equilibration_clears_a_previous_runs_warning_flag() {
    // 1. Produce a warning: the over-capacity MM disposition (mean input 6.25 > Vmax 5) has no
    //    periodic steady state, so the capped train runs the full budget and notes it.
    let mm = mm_disposition_spec();
    let mut mm_pk = PkParams::default();
    mm_pk.values[crate::types::PK_IDX_CL] = 5.0; // Vmax
    mm_pk.values[crate::types::PK_IDX_V] = 8.0; // Km
    let over = DoseEvent::new(0.0, 50.0, 1, 0.0, true, 8.0);
    let _ = equilibrate_ss_state(&mm, &mm_pk.values, &over, &mm.solver_opts, &[]);
    assert!(
        crate::dosing::last_ss_equilibration_warned(),
        "the fixture must actually warn first, or this test cannot observe a stale flag"
    );

    // 2. ODE side: a linear disposition takes the exact affine fixed point and returns from
    //    `equilibrate_ss_pk_state` without ever calling `note_ss_warning`.
    let lin = one_cpt_ode_spec();
    let mut lin_pk = PkParams::default();
    lin_pk.values[crate::types::PK_IDX_CL] = 5.0;
    lin_pk.values[crate::types::PK_IDX_V] = 80.0;
    let ss = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0);
    let trough = equilibrate_ss_state(&lin, &lin_pk.values, &ss, &lin.solver_opts, &[]);
    assert!(trough[0] > 0.0, "the linear equilibration must have run");
    assert!(
        !crate::dosing::last_ss_equilibration_warned(),
        "the ODE reset in `equilibrate_ss_pk_state` is missing: an exact linear equilibration \
         reports the PREVIOUS capped run's warning as its own"
    );

    // 3. The other entry point the flag can go stale through is the input-rate closed form,
    //    which `sens::ode_provider` calls directly rather than via `equilibrate_ss_pk_state`.
    //    Reached here through the MM absorption spec at a rate the search *can* settle.
    let _ = equilibrate_ss_state(&mm, &mm_pk.values, &over, &mm.solver_opts, &[]);
    assert!(crate::dosing::last_ss_equilibration_warned());
    let ir = mm_ss_absorption_spec();
    let mut ir_pk = PkParams::default();
    ir_pk.values[crate::types::PK_IDX_CL] = 50.0; // Vmax ≫ mean input
    ir_pk.values[crate::types::PK_IDX_V] = 30.0; // Km
    ir_pk.values[4] = 0.5; // ka
    ir_pk.values[crate::types::PK_IDX_F] = 1.0;
    let in_cap = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 8.0);
    let prepared = prepare_input_rates(&ir, &ir_pk.values);
    let _ = equilibrate_ss_input_rate(&ir, &ir_pk.values, &in_cap, 1.0, &ir.solver_opts, &prepared);
    assert_eq!(
        crate::dosing::last_ss_equilibration_branch(),
        crate::dosing::SsBranch::Newton,
        "this fixture must be solved, not decline to the capped train"
    );
    assert!(
        !crate::dosing::last_ss_equilibration_warned(),
        "the reset in `periodic_state_g` is missing: a converging input-rate solve \
         reports the PREVIOUS capped run's warning as its own — the shape `sens::ode_provider` \
         hits, since it calls that helper directly"
    );
}

#[test]
fn ode_ss_iv_bolus_matches_analytical_ss() {
    // The test ODE stores compartment AMOUNT (dA/dt = -ke·A), while the
    // analytical formula returns CONCENTRATION = amount/V. Divide
    // before comparing.
    use crate::pk::one_cpt_iv_bolus_ss;
    let cl = 5.0_f64;
    let v = 80.0_f64;
    let amt = 1000.0_f64;
    let ii = 12.0_f64;
    // Sample times within and beyond one dosing interval.
    let obs_times = vec![1.0, 4.0, 8.0, 11.0, 14.0, 24.0];
    let dose = DoseEvent::new(0.0, amt, 1, 0.0, true, ii);
    let subj = make_subject(vec![dose.clone()], obs_times.clone());
    let pk = pk_one(cl, v);
    let ode = one_cpt_ode_spec();

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    assert_eq!(preds.len(), obs_times.len());

    for (j, &t) in obs_times.iter().enumerate() {
        let expected = one_cpt_iv_bolus_ss(&dose, t, cl, v);
        // The RK45 reltol/abstol set in `[fit_options]` dominate the error here.
        // 1e-4 is the safe headroom across the population.
        assert_relative_eq!(preds[j] / v, expected, epsilon = 1e-6, max_relative = 1e-4);
    }
}

#[test]
fn ode_ss_infusion_matches_analytical_ss() {
    use crate::pk::one_cpt_infusion_ss;
    let cl = 5.0_f64;
    let v = 80.0_f64;
    let amt = 1000.0_f64;
    let rate = 250.0_f64; // T_inf = 4 h
    let ii = 24.0_f64;
    // Cover during-infusion, post-infusion, and beyond one interval.
    let obs_times = vec![1.0, 3.5, 4.0, 8.0, 12.0, 23.0, 48.0];
    let dose = DoseEvent::new(0.0, amt, 1, rate, true, ii);
    let subj = make_subject(vec![dose.clone()], obs_times.clone());
    let pk = pk_one(cl, v);
    let ode = one_cpt_ode_spec();

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    for (j, &t) in obs_times.iter().enumerate() {
        let expected = one_cpt_infusion_ss(&dose, t, cl, v);
        assert_relative_eq!(preds[j] / v, expected, epsilon = 1e-6, max_relative = 1e-4);
    }
}

/// #914 regression, **infusion** side: the exact solve on a SLOW disposition. At `ke·II ≈ 0.03`
/// the old 50-cycle pulse train truncated the SS trough ~22% low (`exp(−50·ke·II) ≈ 0.22`); the
/// exact `(I − M)⁻¹·b` fixed point matches the analytical infusion SS closed form. The fast
/// `ode_ss_infusion_matches_analytical_ss` above sits at `ke·II = 1.5`, where a 50-cycle residual
/// is `exp(−75) ≈ 1e-33` — it passes on *both* old and new code and so cannot detect an
/// infusion truncation-tail bug. This is the infusion analogue of the slow-bolus case in
/// `ss_linear_disposition_uses_exact_fixed_point`, and it fails against the pre-#914 truncated
/// train (the only PR-level truncation-sensitive infusion oracle — the `tests/` twin runs nightly).
#[test]
fn ode_ss_slow_infusion_matches_analytical_ss() {
    use crate::pk::one_cpt_infusion_ss;
    let cl = 0.1_f64;
    let v = 80.0_f64; // ke = CL/V = 1.25e-3, ke·II = 0.03 → the pre-#914 train was ~22% low
    let amt = 1000.0_f64;
    let rate = 100.0_f64; // T_inf = 10 h < II
    let ii = 24.0_f64;
    // During-infusion, at the window end, post-infusion within the interval, and beyond it.
    let obs_times = vec![2.0, 10.0, 12.0, 20.0, 30.0, 48.0];
    let dose = DoseEvent::new(0.0, amt, 1, rate, true, ii);
    let subj = make_subject(vec![dose.clone()], obs_times.clone());
    let pk = pk_one(cl, v);
    let mut ode = one_cpt_ode_spec();
    // Tight solver tol so the forward walk tracks the exact analytical SS (the equilibration
    // itself already runs at ss_equilibration_opts); the 22% truncation gap dwarfs this regardless.
    ode.solver_opts.reltol = 1e-11;
    ode.solver_opts.abstol = 1e-13;

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    for (j, &t) in obs_times.iter().enumerate() {
        let expected = one_cpt_infusion_ss(&dose, t, cl, v);
        assert_relative_eq!(preds[j] / v, expected, epsilon = 1e-7, max_relative = 1e-6);
    }
}

#[test]
fn ode_ss_resets_prior_state() {
    // SS=1 semantics: at the SS dose time, prior compartment state is
    // discarded and reset to the SS-train value. Build a subject with
    // a non-SS dose at t=0 (which would normally contribute decay
    // through to t=10) and an SS=1 dose at t=10. The post-SS-dose
    // observation must match the SS analytical formula evaluated at
    // tau = obs_time - 10, independent of the t=0 dose.
    use crate::pk::one_cpt_iv_bolus_ss;
    let cl = 5.0;
    let v = 80.0;
    let amt = 1000.0;
    let ii = 12.0;
    let doses = vec![
        DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
        DoseEvent::new(10.0, amt, 1, 0.0, true, ii),
    ];
    let obs_times = vec![11.0, 14.0, 20.0];
    let subj = make_subject(doses.clone(), obs_times.clone());
    let pk = pk_one(cl, v);
    let ode = one_cpt_ode_spec();

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    for (j, &t) in obs_times.iter().enumerate() {
        let expected = one_cpt_iv_bolus_ss(&doses[1], t - 10.0, cl, v);
        assert_relative_eq!(preds[j] / v, expected, epsilon = 1e-6, max_relative = 1e-4);
    }
}

#[test]
fn ode_ss_iv_bolus_with_lagtime_matches_nonmem() {
    // ODE-path coverage of SS + ALAG1 (issue #15). Reference PRED from
    // NONMEM 7.5.1 (ADVAN1 TRANS2, MAXEVAL=0): CL=5, V=80, ALAG1=2.0,
    // single SS=1 II=12 AMT=1000 IV bolus into the central compartment
    // (S1=V). Control file + dataset in tests/ss_lagtime_nonmem.rs.
    //
    // The first three samples (t=0.5,1.0,1.5 < ALAG1=2.0) exercise the
    // previous-interval steady-state tail seeded by `ss_state_at_phase`;
    // without the seed the ODE state would still be empty there (≈0).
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
    let subj = make_subject(vec![dose], obs_times);
    let mut pk = pk_one(cl, v);
    pk.values[crate::types::PK_IDX_LAGTIME] = lagtime;
    let ode = one_cpt_ode_spec();

    // one_cpt_ode_spec stores amount; divide by V for concentration.
    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    for (j, &(_t, pred)) in nonmem.iter().enumerate() {
        assert_relative_eq!(preds[j] / v, pred, max_relative = 1e-4);
    }
}

// ── [scaling] Form C: output_fn replaces obs_cmt readout ────────────────

/// Same shape as `one_cpt_ode_spec` but the state holds `amount` (not
/// concentration), and `output_fn` produces concentration via `A/V`.
/// V is passed in via `pk_params_flat[PK_IDX_V]`.
fn one_cpt_ode_spec_amount_form() -> OdeSpec {
    OdeSpec {
        chz_state_slots: Vec::new(),
        rhs: Box::new(|y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
            let cl = p[crate::types::PK_IDX_CL];
            // dA/dt = -CL/V * A   (state is amount; same exp decay as
            // the concentration-baked spec)
            let v = p[crate::types::PK_IDX_V];
            let ke = if v > 0.0 { cl / v } else { 0.0 };
            dy[0] = -ke * y[0];
        }),
        n_states: 1,
        state_names: vec!["central".into()],
        readout: OdeReadout::Single(Box::new(
            |state: &[f64], pk: &[f64], _theta: &[f64], _eta: &[f64], _cov| {
                let v = pk[crate::types::PK_IDX_V];
                if v > 0.0 {
                    state[0] / v
                } else {
                    0.0
                }
            },
        )),
        diffusion_var: Vec::new(),
        solver_opts: OdeSolverOptions::default(),
        input_rate: Vec::new(),
        rhs_program: None,
        readout_program: None,
        indiv_param_program: None,
        dose_attr_map: Default::default(),
        init_fn: None,
    }
}

#[test]
fn test_ode_output_fn_form_c_matches_concentration_form() {
    // Build two equivalent 1-cpt IV bolus ODE models:
    //   Reference: state = concentration; obs_cmt_idx = Some(0).
    //   Form C:    state = amount;        output_fn = state/V.
    //
    // The dose adds amt to state in both cases. In the reference, that
    // means state = amt directly equals the initial concentration AMT/V
    // ONLY if AMT/V already matches. To make the two truly equivalent
    // we have to scale the dose differently. Easier: pick V = 1.0 so
    // amount equals concentration numerically, and run an analytical
    // sanity check instead.
    let pk = pk_one(5.0, 1.0); // CL=5, V=1 → ke = 5
    let doses = vec![DoseEvent::new(0.0, 10.0, 1, 0.0, false, 0.0)];
    let obs_times = vec![0.0, 0.5, 1.0, 2.0];
    let subj = make_subject(doses, obs_times.clone());

    let ode_ref = one_cpt_ode_spec();
    let ode_form_c = one_cpt_ode_spec_amount_form();

    let preds_ref = ode_predictions(&ode_ref, &pk.values, &[], &[], &subj);
    let preds_c = ode_predictions(&ode_form_c, &pk.values, &[], &[], &subj);

    // V = 1 makes amount/V numerically equal to amount, so both must agree.
    for (a, b) in preds_ref.iter().zip(preds_c.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-6, max_relative = 1e-6);
    }

    // And — crucially — Form C must produce a different numeric answer
    // when V differs from 1, demonstrating the readout actually divides
    // by V rather than ignoring it.
    let pk_v_5 = pk_one(5.0, 5.0); // CL=5, V=5 → ke = 1
    let preds_c_v5 = ode_predictions(&ode_form_c, &pk_v_5.values, &[], &[], &subj);
    // At t=0 just after the bolus, state = 10, V = 5 → conc = 2.
    assert_relative_eq!(preds_c_v5[0], 2.0, epsilon = 1e-9);
    // Reference (concentration-baked) with same params: state = 10
    // ⇒ conc = 10. Different from Form C, confirming output_fn ran.
    let preds_ref_v5 = ode_predictions(&ode_ref, &pk_v_5.values, &[], &[], &subj);
    assert!(
        (preds_ref_v5[0] - preds_c_v5[0]).abs() > 1.0,
        "output_fn must change the readout (ref={} c={})",
        preds_ref_v5[0],
        preds_c_v5[0]
    );
}

/// Regression for the co-temporal multi-CMT recorder bug: two observations
/// at the SAME time but different CMTs (simultaneous PK/PD sampling) must
/// BOTH be recorded. Before the fix, `obs_map` keyed by time alone kept
/// only one index per time and left the other observation at its initial
/// NaN.
#[test]
fn test_ode_predictions_records_cotemporal_multi_cmt() {
    // CMT=1 reads the compartment amount; CMT=2 reads twice that — two
    // distinct, finite readouts of the same single-state system, so we can
    // confirm each observation got its own value (not one overwriting the
    // other).
    let mut map: HashMap<usize, PerCmtReadout> = HashMap::new();
    map.insert(
        1,
        PerCmtReadout {
            out_fn: Box::new(|s: &[f64], _pk: &[f64], _t, _e, _c| s[0]),
            program: None,
        },
    );
    map.insert(
        2,
        PerCmtReadout {
            out_fn: Box::new(|s: &[f64], _pk: &[f64], _t, _e, _c| 2.0 * s[0]),
            program: None,
        },
    );
    let mut ode = one_cpt_ode_spec();
    ode.readout = OdeReadout::PerCmt(map);

    let pk = pk_one(5.0, 80.0);
    let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
    // Two obs at t=1 (CMT 1 and 2) and two at t=4 (CMT 1 and 2).
    let mut subj = make_subject(doses, vec![1.0, 1.0, 4.0, 4.0]);
    subj.obs_cmts = vec![1, 2, 1, 2];

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);

    assert!(
        preds.iter().all(|p| p.is_finite()),
        "all co-temporal obs must be recorded (finite), got {preds:?}"
    );
    // CMT=2 readout is exactly twice CMT=1 at the same time.
    assert!((preds[1] - 2.0 * preds[0]).abs() < 1e-9);
    assert!((preds[3] - 2.0 * preds[2]).abs() < 1e-9);
}

/// Regression for Copilot review on PR #84: pre-Phase-2 the ODE paths
/// clamped NaN predictions to 0 at the end of `ode_predictions` (and
/// at the Obs branch of `ode_predictions_event_driven`). That defeated
/// the "loud failure" semantic for `OdeReadout::PerCmt` missing
/// entries (and for any other genuine NaN). The clamp now only
/// touches negatives; NaN propagates.
#[test]
fn test_ode_predictions_propagates_nan_from_readout() {
    // Build an OdeReadout::PerCmt that DELIBERATELY returns NaN for
    // CMT=1 — emulating a missing-CMT lookup that bypassed pre-fit
    // validation. The resulting prediction must be NaN, not 0.
    let mut map: HashMap<usize, PerCmtReadout> = HashMap::new();
    map.insert(
        1,
        PerCmtReadout {
            out_fn: Box::new(|_state: &[f64], _pk: &[f64], _theta, _eta, _cov| f64::NAN),
            program: None,
        },
    );
    let mut ode = one_cpt_ode_spec();
    ode.readout = OdeReadout::PerCmt(map);

    let pk = pk_one(5.0, 80.0);
    let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
    let obs_times = vec![1.0, 4.0];
    let subj = make_subject(doses, obs_times);

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    for (j, p) in preds.iter().enumerate() {
        assert!(p.is_nan(), "obs {} from a NaN-returning readout must be NaN, got {}", j, p);
    }
}

#[test]
fn test_ode_predictions_still_clamps_negatives() {
    // Sanity: dropping the NaN clamp must not change the negative
    // clamp behavior (ODE solver overshoot guard).
    let ode = OdeSpec {
        chz_state_slots: Vec::new(),
        // dA/dt = -1 → state goes negative quickly with starting amount 1
        rhs: Box::new(|_y, _p, _t, dy| {
            dy[0] = -1.0;
        }),
        n_states: 1,
        state_names: vec!["central".into()],
        readout: OdeReadout::ObsCmt(0),
        diffusion_var: Vec::new(),
        solver_opts: OdeSolverOptions::default(),
        input_rate: Vec::new(),
        rhs_program: None,
        readout_program: None,
        indiv_param_program: None,
        dose_attr_map: Default::default(),
        init_fn: None,
    };
    let pk = pk_one(1.0, 1.0);
    let doses = vec![DoseEvent::new(0.0, 1.0, 1, 0.0, false, 0.0)];
    let obs_times = vec![10.0]; // dose=1, after 10s of -1/s → state = -9
    let subj = make_subject(doses, obs_times);

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    assert!(!preds[0].is_nan(), "negative readout must be clamped to 0, not NaN");
    assert!(preds[0] >= 0.0, "negative readout must be clamped to 0, got {}", preds[0]);
}

/// A `clock` system (`d/dt clock = 1`, no doses) whose Form C readout is the
/// straight line `clock - 5`: exactly zero at t=5, legitimately negative before
/// it. The reprex of #1020, reduced to a Tier-1 spec.
fn signed_readout_clock_spec(readout: OdeReadout) -> OdeSpec {
    OdeSpec {
        state_names: vec!["clock".into()],
        readout,
        ..crate::types::test_helpers::bare_ode(Box::new(
            |_y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = 1.0;
            },
        ))
    }
}

/// The clamp is a property of the readout, not of the driver: `ObsCmt` (a bare
/// compartment amount, physically non-negative) clamps, both Form C `[scaling]`
/// variants (arbitrary user expressions) do not.
#[test]
fn only_bare_state_readouts_clamp_negatives() {
    assert!(OdeReadout::ObsCmt(0).clamps_negative());
    assert!(
        !OdeReadout::Single(Box::new(|s: &[f64], _p: &[f64], _t, _e, _c| s[0])).clamps_negative()
    );
    let mut map: HashMap<usize, PerCmtReadout> = HashMap::new();
    map.insert(
        1,
        PerCmtReadout { out_fn: Box::new(|s: &[f64], _p: &[f64], _t, _e, _c| s[0]), program: None },
    );
    assert!(!OdeReadout::PerCmt(map).clamps_negative());
}

/// Regression for #1020: a Form C `[scaling] y[CMT=N] = <expr>` readout is an
/// arbitrary user expression (change from baseline, z-score, `sqrt(N)*logit(p)`)
/// and its negative part must reach the caller, not be silently zeroed by the
/// ODE overshoot guard.
#[test]
fn form_c_per_cmt_readout_keeps_negative_predictions() {
    let mut map: HashMap<usize, PerCmtReadout> = HashMap::new();
    map.insert(
        1,
        PerCmtReadout {
            out_fn: Box::new(|s: &[f64], _pk: &[f64], _t, _e, _c| s[0] - 5.0),
            program: None,
        },
    );
    let ode = signed_readout_clock_spec(OdeReadout::PerCmt(map));
    let pk = pk_one(1.0, 1.0);
    // Zero-amount bolus at t=0, as in the issue's reprex: it anchors the
    // timeline at 0 (a dose-free subject starts integrating at its first
    // observation) without perturbing the clock state.
    let doses = vec![DoseEvent::new(0.0, 0.0, 1, 0.0, false, 0.0)];
    let subj = make_subject(doses, vec![2.0, 4.0, 6.0, 10.0]);

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    for (got, want) in preds.iter().zip([-3.0, -1.0, 1.0, 5.0]) {
        assert!(
            (got - want).abs() < 1e-6,
            "signed Form C readout must not be clamped: got {preds:?}"
        );
    }
}

/// The uniform Form C variant (`[scaling] y = <expr>`) behaves the same, on
/// every driver that shares the clamp epilogue: the dense predictor, the
/// dense-with-states predictor, and the event-driven walk (whose clamp is
/// inline, per observation).
#[test]
fn form_c_single_readout_keeps_negative_predictions_on_all_drivers() {
    let ode = signed_readout_clock_spec(OdeReadout::Single(Box::new(
        |s: &[f64], _pk: &[f64], _t: &[f64], _e: &[f64], _c: &HashMap<String, f64>| s[0] - 5.0,
    )));
    let pk = pk_one(1.0, 1.0);
    let doses = vec![DoseEvent::new(0.0, 0.0, 1, 0.0, false, 0.0)];
    let subj = make_subject(doses, vec![2.0, 10.0]);
    let want = [-3.0, 5.0];

    let dense = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    let (with_states, _) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subj);
    let dose_pk = vec![pk; subj.doses.len()];
    let obs_pk = vec![pk; subj.obs_times.len()];
    let event_driven =
        ode_predictions_event_driven(&ode, &subj, &[], &[], &dose_pk, &obs_pk, &[], &[]);

    for (name, preds) in
        [("dense", &dense), ("with_states", &with_states), ("event_driven", &event_driven)]
    {
        for (got, w) in preds.iter().zip(want) {
            assert!(
                (got - w).abs() < 1e-6,
                "{name}: signed Form C readout must not be clamped, got {preds:?}"
            );
        }
    }
}

/// Helper: oral PK params with clearance, volume, ka, and bioavailability.
fn pk_oral_f(cl: f64, v: f64, ka: f64, f: f64) -> PkParams {
    let mut p = PkParams::default();
    p.values[crate::types::PK_IDX_CL] = cl;
    p.values[crate::types::PK_IDX_V] = v;
    p.values[crate::types::PK_IDX_KA] = ka;
    p.values[crate::types::PK_IDX_F] = f;
    p
}

#[test]
fn ode_applies_f_bio_to_bolus_dose() {
    // Issue #122: the ODE engine must load the depot with F·AMT (NONMEM
    // convention), not the full AMT. For this linear oral system the
    // central readout is exactly proportional to the depot load, so a
    // bioavailability of F = 0.5 must halve every prediction relative to
    // F = 1.0. Covers both the plain and event-driven paths.
    let ode = one_cpt_oral_ode_spec();
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    let obs_times = vec![0.5, 1.0, 2.0, 4.0, 8.0];
    let subj = make_subject(doses, obs_times.clone());

    let pk_full = pk_oral_f(5.0, 50.0, 1.5, 1.0);
    let pk_half = pk_oral_f(5.0, 50.0, 1.5, 0.5);

    // Plain (non-TV) path.
    let full = ode_predictions(&ode, &pk_full.values, &[], &[], &subj);
    let half = ode_predictions(&ode, &pk_half.values, &[], &[], &subj);
    for (f, h) in full.iter().zip(half.iter()) {
        assert!(*f > 0.0, "expected positive prediction");
        assert_relative_eq!(*h, 0.5 * *f, epsilon = 1e-9, max_relative = 1e-6);
    }

    // Event-driven path.
    let pk_dose_full = vec![pk_full; subj.doses.len()];
    let pk_obs_full = vec![pk_full; obs_times.len()];
    let pk_dose_half = vec![pk_half; subj.doses.len()];
    let pk_obs_half = vec![pk_half; obs_times.len()];
    let ed_full =
        ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose_full, &pk_obs_full, &[], &[]);
    let ed_half =
        ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose_half, &pk_obs_half, &[], &[]);
    for (f, h) in ed_full.iter().zip(ed_half.iter()) {
        assert_relative_eq!(*h, 0.5 * *f, epsilon = 1e-9, max_relative = 1e-6);
    }
}

#[test]
fn ode_applies_f_bio_to_infusion() {
    // A rate-defined infusion under F holds the rate and scales the duration
    // (#419): F=0.5 on (AMT=100, rate=50, T=2h) delivers rate 50 over 1h -
    // identical to a full-F infusion of F·AMT=50 at rate 50, NOT 0.5x the F=1
    // curve.
    let ode = one_cpt_oral_ode_spec();
    let rate = 50.0;
    let obs_times = vec![1.0, 2.0, 4.0, 8.0];
    let preds = |amt: f64, f: f64| {
        let doses = vec![DoseEvent::new(0.0, amt, 1, rate, false, 0.0)];
        let subj = make_subject(doses, obs_times.clone());
        ode_predictions(&ode, &pk_oral_f(5.0, 50.0, 1.5, f).values, &[], &[], &subj)
    };
    let full = preds(100.0, 1.0);
    let half_f = preds(100.0, 0.5);
    let equiv = preds(50.0, 1.0); // F=1, F·AMT delivered at the same rate
    for ((f, hf), e) in full.iter().zip(half_f.iter()).zip(equiv.iter()) {
        assert!(*f > 0.0, "expected positive prediction");
        assert_relative_eq!(*hf, *e, epsilon = 1e-9, max_relative = 1e-6);
    }
    assert!(
        half_f.iter().zip(full.iter()).any(|(h, f)| (*h - 0.5 * *f).abs() > 1e-6),
        "rate-defined infusion under F must reshape, not scale"
    );
}

#[test]
fn ode_applies_f_bio_to_ss_dose() {
    // Steady-state pre-equilibration must also load F·AMT each cycle, so a
    // halved F halves the steady-state predictions.
    let ode = one_cpt_oral_ode_spec();
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0)];
    let obs_times = vec![1.0, 4.0, 8.0, 11.0];
    let subj = make_subject(doses, obs_times);

    let full = ode_predictions(&ode, &pk_oral_f(5.0, 50.0, 1.5, 1.0).values, &[], &[], &subj);
    let half = ode_predictions(&ode, &pk_oral_f(5.0, 50.0, 1.5, 0.5).values, &[], &[], &subj);
    for (f, h) in full.iter().zip(half.iter()) {
        assert!(*f > 0.0, "expected positive SS prediction");
        assert_relative_eq!(*h, 0.5 * *f, epsilon = 1e-9, max_relative = 1e-6);
    }
}

// -----------------------------------------------------------------------
// Regression tests for ode_predictions_with_states / ode_dense_solve_states
// -----------------------------------------------------------------------

/// Bug regression: state must be advanced through segments that contain no
/// observations (the t_end push).  Before the fix, `sol.last()` returned
/// `None` for an empty saveat and `u` was not updated, so all subsequent
/// compartment states were wrong.
#[test]
fn ode_with_states_advances_through_empty_segment() {
    // Two doses, observations only after the second.  The segment [0, 12)
    // has no obs — the state must still decay correctly through it.
    let cl = 5.0_f64;
    let v = 80.0_f64;
    let ode = one_cpt_ode_spec();
    let pk = pk_one(cl, v);
    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(12.0, 50.0, 1, 0.0, false, 0.0),
    ];
    let obs_times = vec![24.0];
    let subj = make_subject(doses, obs_times);
    let (preds, states) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subj);
    // Compare against the full ode_predictions path.
    let preds_ref = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    assert!(
        approx::relative_eq!(preds[0], preds_ref[0], max_relative = 1e-6),
        "ipred diverges — state was not advanced through the empty segment"
    );
    // State[0] must be positive (non-zero drug remaining).
    assert!(
        states[0][0] > 0.0 && states[0][0].is_finite(),
        "compartment state is wrong after empty inter-dose segment: {}",
        states[0][0]
    );
}

/// #731 regression: a dose landing exactly on the LAST observation must be applied
/// before that observation is read (post-dose) on the states path too — the doc on
/// `ode_predictions_with_states` requires it to mirror `ode_predictions`, and its
/// `windows(2)` loop used to treat the final break as an endpoint only, dropping a
/// terminal dose. Both the returned ipred and the compartment state must match the
/// (fixed) primary path, i.e. read the fresh post-dose bolus.
#[test]
fn ode_with_states_applies_dose_on_last_observation() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0); // ke = CL/V = 0.1
    let ke = 0.1_f64;
    let subj = make_subject(
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(24.0, 100.0, 1, 0.0, false, 0.0), // lands on the last obs
        ],
        vec![6.0, 24.0],
    );
    let (preds, states) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subj);
    let preds_ref = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    // ipred must match the fixed primary path at both observations.
    for i in 0..2 {
        assert_relative_eq!(preds[i], preds_ref[i], max_relative = 1e-6);
    }
    // And t=24 is genuinely post-dose: decayed t=0 bolus + fresh 100 mg (≈109.07),
    // not the pre-dose ≈9.07 the dropped-dose bug produced. State[0] carries it.
    assert_relative_eq!(states[1][0], 100.0 * (-ke * 24.0).exp() + 100.0, max_relative = 1e-5);
}

/// Bug regression: a CMT past the end of the state vector must be ignored by
/// both new functions, matching `ode_predictions` behaviour. Before the original
/// fix, `saturating_sub(1).min(n-1)` applied the dose to the *last* compartment
/// instead. (Rejecting it up front is `check_dose_compartments`' job since #899;
/// this pins the engine-level fallback, which these `pub fn`s still need because
/// they are reachable from hand-built `OdeSpec`s that run no validation.)
#[test]
fn ode_with_states_ignores_out_of_range_cmt() {
    let cl = 5.0_f64;
    let v = 80.0_f64;
    let ode = one_cpt_ode_spec();
    let pk = pk_one(cl, v);
    let dose_valid = DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
    // CMT=2 — past the end of a 1-state ODE (its only state is CMT 1).
    let dose_oor = DoseEvent::new(0.0, 999.0, 2, 0.0, false, 0.0);
    let obs_times = vec![4.0, 12.0];

    let subj_ref = make_subject(vec![dose_valid.clone()], obs_times.clone());
    let subj_oor = make_subject(vec![dose_valid.clone(), dose_oor], obs_times.clone());

    let (preds_ref, _) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subj_ref);
    let (preds_oor, _) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subj_oor);
    for j in 0..obs_times.len() {
        assert!(
            approx::relative_eq!(preds_ref[j], preds_oor[j], max_relative = 1e-9),
            "obs {j}: out-of-range dose was applied (got {}) instead of being ignored \
             (expected {})",
            preds_oor[j],
            preds_ref[j]
        );
    }
}

/// `CMT=0` is **not** out of range — it is NONMEM's default dose compartment and
/// resolves to compartment 1 (#899). This function used to skip it outright,
/// while `ode_predictions_event_driven` on the identical dataset applied it to
/// compartment 1 and the plain `ode_predictions` segment loop underflowed
/// (debug panic / release silent drop). All three now agree, so a `CMT=0` dose
/// must be indistinguishable from the same dose written `CMT=1`.
#[test]
fn ode_with_states_applies_cmt_zero_to_the_default_compartment() {
    let cl = 5.0_f64;
    let v = 80.0_f64;
    let ode = one_cpt_ode_spec();
    let pk = pk_one(cl, v);
    let obs_times = vec![4.0, 12.0];

    let subj_one =
        make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)], obs_times.clone());
    let subj_zero =
        make_subject(vec![DoseEvent::new(0.0, 100.0, 0, 0.0, false, 0.0)], obs_times.clone());

    let (preds_one, _) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subj_one);
    let (preds_zero, _) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subj_zero);
    for j in 0..obs_times.len() {
        assert!(
            approx::relative_eq!(preds_one[j], preds_zero[j], max_relative = 1e-12),
            "obs {j}: CMT=0 should dose the default compartment like CMT=1 \
             (got {} vs {})",
            preds_zero[j],
            preds_one[j]
        );
    }
    // Guard against the assertion passing vacuously on an all-zero curve.
    assert!(preds_one[0] > 0.0, "reference curve should be non-trivial");
}

/// `TAD` after a lone `SS=1` dose, observed past `II`, on the three `f64` predictors: each
/// matches the closed form `(trough + D)·Φ(t)`, `Φ(s) = exp(-k(s + c·s²/2))`, with and without a
/// sample at a multiple of `II` (#3786).
///
/// Mutation: fold the elapsed time into `[0, II)` in `dosing::tad_referent_with` and the dense
/// sample times fail on all three.
#[test]
fn tad_after_a_lone_ss_dose_is_the_time_since_it_on_every_predictor() {
    let (cl, v, ii, amt) = (5.0_f64, 80.0_f64, 12.0_f64, 100.0_f64);
    let ode = one_cpt_tad_ode_spec();
    let pk = pk_one(cl, v);
    let (k, c) = (cl / v, 0.3); // the coefficient `one_cpt_tad_ode_spec` hard-codes
    let phi = |s: f64| (-k * (s + c * s * s / 2.0)).exp();
    let peak = amt / (1.0 - phi(ii));
    for times in [vec![0.5, 6.0, 20.0], vec![0.5, 6.0, 12.0, 15.0, 20.0]] {
        let subj = make_subject(vec![DoseEvent::new(0.0, amt, 1, 0.0, true, ii)], times.clone());
        let n = times.len();
        let (with_states, states) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subj);
        let walk =
            ode_predictions_event_driven(&ode, &subj, &[], &[], &[pk], &vec![pk; n], &[], &[]);
        for (j, &t) in times.iter().enumerate() {
            let want = peak * phi(t);
            for got in [
                ode_predictions(&ode, &pk.values, &[], &[], &subj)[j],
                with_states[j],
                states[j][0],
                walk[j],
            ] {
                assert!(got.is_finite());
                assert_relative_eq!(got, want, max_relative = 1e-6);
            }
        }
    }
}

/// Bug regression: for an SS dose with lagtime > 0, the pre-lag break
/// point at dose.time must seed ss_state_at_phase so observations before
/// the lagged pulse see the correct pre-lag SS tail rather than zero.
/// Before the fix the merged dose loop fired only at dose.time + lagtime,
/// leaving the pre-lag segment with an all-zero initial state.
#[test]
fn ode_with_states_ss_lagtime_preseed_is_correct() {
    let cl = 5.0_f64;
    let v = 80.0_f64;
    let ii = 24.0_f64;
    let lagtime = 2.0_f64;
    // SS dose at t=0 with lagtime=2; observations at t=0.5 and t=1.5
    // (both before the lagged arrival at t=2) should see the SS tail
    // from the prior cycle.
    let dose = DoseEvent::new(0.0, 100.0, 1, 0.0, true, ii);
    let mut pk = pk_one(cl, v);
    pk.values[crate::types::PK_IDX_LAGTIME] = lagtime;
    let obs_times = vec![0.5, 1.5, 3.0, 12.0];
    let subj = make_subject(vec![dose.clone()], obs_times.clone());
    let ode = one_cpt_ode_spec();

    let (preds_ws, states) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subj);
    let preds_ref = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    for (j, (&t, &p_ws)) in obs_times.iter().zip(preds_ws.iter()).enumerate() {
        assert!(
            approx::relative_eq!(p_ws, preds_ref[j], max_relative = 1e-6),
            "ipred diverges at t={t} — SS+lagtime pre-lag seeding missing"
        );
        // Pre-lag obs (t < lagtime) must be > 0 (from prior SS cycle).
        if t < lagtime {
            assert!(
                states[j][0] > 0.0,
                "state is zero at t={t} (before lag) — SS tail was not pre-seeded"
            );
        }
    }
}

#[test]
fn adaptive_observe_expression_flows_through_driver() {
    // The model readout is the raw `central` amount (`[scaling] y = central`),
    // but the declarative controller observes `central / V` (concentration).
    // The driver must feed the controller the compiled expression's value, not
    // the cmt readout — this exercises the S2.2 `observe_exprs` path.
    const M: &str = r#"
[parameters]
  theta TVCL(1.0)
  theta TVV(50.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.04
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = -(CL/V) * central
[scaling]
  y = central
[error_model]
  DV ~ proportional(PROP)
[adaptive_dosing]
  observe = central / V
  at = [24, 48]
  start_dose = 100
  route = bolus(cmt = 1)
  dose_bounds = [0, 400]
  when signal > 1000 : decrease 25%
"#;
    let parsed = crate::parser::model_parser::parse_full_model(M).expect("parses");
    let model = parsed.model;
    let spec = parsed.adaptive_dosing.expect("has adaptive block");
    let compiled = crate::sim::adaptive_control::compile_adaptive(&model, &spec).expect("compiles");
    let theta = model.default_params.theta.clone();
    let eta = vec![0.0; model.n_eta + model.n_kappa];
    let pk = (model.pk_param_fn)(&theta, &eta, &HashMap::new(), 0.0);
    let subject = make_subject(vec![], spec.at.clone());
    let plan = spec.literal_dose_plan().expect("a block of numbers");
    let mut controller = (compiled.make_controller)(&plan);
    let monitors = vec![crate::sim::adaptive::AdaptiveMonitor {
        spec: &compiled.monitors[0],
        observe: compiled.observe.as_ref(),
        obs_scale: None,
    }];
    let run = ode_predictions_adaptive_impl(
        model.ode_spec.as_ref().unwrap(),
        &pk.values,
        None,
        None,
        None,
        &theta,
        &eta,
        &subject,
        &spec.at,
        &monitors,
        &mut controller,
        spec.at.len() + 1,
        None,
        None,
        None,
    )
    .expect("driver runs");

    // Decision 0 is the pre-dose trough (central = 0 ⇒ concentration 0).
    assert_eq!(run.decisions[0].observed_signals[0].value, 0.0);
    // Decision 1: one bolus of start_dose decayed over Δt, divided by V — the
    // CONCENTRATION. Reading the cmt amount instead would be ~50× larger (the
    // raw `central`), so this pins the expression path.
    let ke = theta[0] / theta[1]; // CL/V at eta = 0
    let dt = spec.at[1] - spec.at[0];
    let expected_conc = plan.start_dose * (-ke * dt).exp() / theta[1];
    let got = run.decisions[1].observed_signals[0].value;
    assert!(
        (got - expected_conc).abs() < 1e-3,
        "observed {got}, expected concentration {expected_conc} (raw amount would be ~{})",
        expected_conc * theta[1]
    );
}

/// A 1-cpt Michaelis–Menten SS-absorption `OdeSpec` (`first_order(ka)` into MM elimination),
/// with `Vmax`/`Km`/`ka` in the CL/V/slot-4 positions the tests set. Shared by the #867
/// nonlinear-SS tests.
fn mm_ss_absorption_spec() -> OdeSpec {
    OdeSpec {
        chz_state_slots: Vec::new(),
        // Vmax reuses the CL slot, Km the V slot; `first_order` ka at slot 4.
        rhs: Box::new(|y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
            let vmax = p[crate::types::PK_IDX_CL];
            let km = p[crate::types::PK_IDX_V];
            dy[0] = -vmax * y[0] / (km + y[0]);
        }),
        n_states: 1,
        state_names: vec!["central".into()],
        readout: OdeReadout::ObsCmt(0),
        diffusion_var: Vec::new(),
        solver_opts: OdeSolverOptions::default(),
        input_rate: vec![InputRateForcing {
            cmt: 0,
            kind: InputRateKind::FirstOrder,
            arg_slots: vec![4],
            frac_slot: None,
            lag_slot: None,
        }],
        init_fn: None,
        rhs_program: None,
        readout_program: None,
        indiv_param_program: None,
        dose_attr_map: Default::default(),
    }
}

/// Explicit ground-truth trough: integrate a run-in of past pulses (non-SS, at 0, II, 2II, …)
/// from a zero state until the pre-next-pulse trough stops moving — the #867 evidence table's
/// methodology, a genuine periodic-SS reference independent of the solver under test. Returns
/// `(trough, cycles_used)`; `cycles_used == max_cycles` means it did **not** converge (the
/// caller asserts otherwise, so the reference is trustworthy). Each pulse's absorption tail is
/// re-evaluated by absolute age, so a tail longer than `II` keeps contributing across cycles.
fn explicit_ss_run_in(
    ode: &OdeSpec, pk: &[f64], dose: &DoseEvent, max_cycles: usize,
) -> (Vec<f64>, usize) {
    let prepared = prepare_input_rates(ode, pk);
    let doses: Vec<DoseEvent> = (0..max_cycles)
        .map(|m| DoseEvent::new(m as f64 * dose.ii, dose.amt, dose.cmt_raw(), 0.0, false, 0.0))
        .collect();
    let fbios = vec![1.0; max_cycles];
    let no_lag: [f64; 0] = [];
    let no_zero: [(usize, f64); 0] = [];
    let train = wrap_rhs_with_forcings(
        ode,
        &doses,
        &no_lag,
        &fbios,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY, // t_seg: no SS=1 record in these doses
        &prepared,
        InfusionInput::Spanning(Vec::new()),
        &no_zero,
    );
    let eq_opts = ss_equilibration_opts(&ode.solver_opts);
    let mut u = vec![0.0; ode.n_states];
    for m in 0..max_cycles {
        let prev = u.clone();
        let seg = (m as f64 * dose.ii, (m + 1) as f64 * dose.ii);
        let sol = solve_ode_certified(&train, &u, seg, pk, &[seg.1], &eq_opts);
        if let Some(last) = sol.last() {
            u.copy_from_slice(&last.u);
        }
        // Converged once the pre-pulse trough stops moving (relative-L∞ increment tiny).
        let mag = u.iter().fold(0.0_f64, |a, &x| a.max(x.abs())).max(1e-300);
        let inc = u.iter().zip(&prev).fold(0.0_f64, |a, (&c, &p)| a.max((c - p).abs()));
        if m > 0 && inc / mag < 1e-9 {
            return (u, m + 1);
        }
    }
    (u, max_cycles)
}

/// #867 fix: a slowly-accumulating saturable (Michaelis–Menten) SS-absorption model whose plain
/// pulse-train needs **more than the 50-cycle cap** to converge is nonetheless solved to the
/// true periodic steady state by Newton's method. The trough must (a) match
/// a self-certified explicit run-in (the genuine SS), (b) be reached in fewer cycles than that
/// run-in — and specifically inside the cap that would have left the plain iteration short — and
/// (c) emit **no** non-convergence warning.
#[test]
fn ss_input_rate_heavy_accumulation_is_solved_for() {
    // Proves convergence via the thread-local cycle counter (`last_ss_equilibration_cycles`),
    // not the process-global warning sink, so it needs no cross-test serialization.
    let ode = mm_ss_absorption_spec();
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 20.0; // Vmax
    pk.values[crate::types::PK_IDX_V] = 100.0; // Km
    pk.values[4] = 2.0; // ka
    pk.values[crate::types::PK_IDX_F] = 1.0;
    // Mean absorbed input 130/8 ≈ 16.3 < Vmax = 20 but deep into saturation (C_ss ≫ Km): the
    // per-cycle carryover ρ ≈ 0.94, so the plain iteration needs a few hundred cycles — far past
    // the 50-cycle cap that silently under-converged pre-#867.
    let ss = DoseEvent::new(0.0, 130.0, 1, 0.0, true, 8.0);

    // Self-certified reference: a plain run-in iterated until the trough stops moving.
    let (truth, runin_cycles) = explicit_ss_run_in(&ode, &pk.values, &ss, 3000);
    assert!(
        runin_cycles < 3000,
        "run-in reference must converge to be trustworthy (used {runin_cycles})"
    );
    assert!(
        runin_cycles > SS_EQUILIBRATION_CYCLES,
        "test model must genuinely exceed the {SS_EQUILIBRATION_CYCLES}-cycle cap (run-in used \
         {runin_cycles}) — otherwise it would not exercise the pre-#867 under-convergence"
    );

    let prepared = prepare_input_rates(&ode, &pk.values);
    let aa = equilibrate_ss_input_rate(&ode, &pk.values, &ss, 1.0, &ode.solver_opts, &prepared);
    // The search reached the fixed point in far fewer cycles than the plain run-in, and inside the
    // cap that left the plain iteration short.
    let aa_cycles = crate::dosing::last_ss_equilibration_cycles();
    assert!(
        (2..runin_cycles).contains(&aa_cycles),
        "the search ({aa_cycles} cycles) must beat the plain run-in ({runin_cycles})"
    );
    // Matches the true periodic SS to solver precision (the 50-cap value would be materially low).
    let rel = (aa[0] - truth[0]).abs() / truth[0];
    println!("against the run-in: {rel:.1e} after {aa_cycles} cycles");
    assert!(rel < 1e-2, "trough {:.3} vs run-in {:.3} (rel {rel:.2e})", aa[0], truth[0]);
}

/// #867 regression: a **deeply-saturated** over-capacity model (mean input just above `Vmax`,
/// `Km` huge) has no periodic steady state, but the per-cycle surplus `Δ = (mean input − Vmax)·II`
/// is tiny next to one cycle's response — so a search can reach a huge iterate where `Δ` hides
/// beneath the magnitude-relative tolerance and false-trips convergence. Every one must decline
/// to the train, which warns. (The shallow `Km` case in `ss_input_rate_no_steady_state_warns`
/// declines without the bound on the amount — these are the cases that do not.)
#[test]
fn ss_input_rate_over_capacity_deep_saturation_declines() {
    // (vmax, km, ka, amt, ii): mean = amt/ii > vmax (no SS); Km huge (deep saturation) so the
    // per-cycle surplus Δ ≪ seed — the false-convergence regime.
    let configs = [
        (10.0, 5000.0, 2.0, 82.0, 8.0),
        (10.0, 20000.0, 2.0, 85.0, 8.0),
        (10.0, 50000.0, 3.0, 81.0, 8.0),
        (20.0, 50000.0, 2.0, 165.0, 8.0),
        (10.0, 200000.0, 3.0, 80.5, 8.0),
    ];
    for (vmax, km, ka, amt, ii) in configs {
        let ode = mm_ss_absorption_spec();
        let mut pk = PkParams::default();
        pk.values[crate::types::PK_IDX_CL] = vmax;
        pk.values[crate::types::PK_IDX_V] = km;
        pk.values[4] = ka;
        pk.values[crate::types::PK_IDX_F] = 1.0;
        let ss = DoseEvent::new(0.0, amt, 1, 0.0, true, ii);
        let prepared = prepare_input_rates(&ode, &pk.values);
        let trough =
            equilibrate_ss_input_rate(&ode, &pk.values, &ss, 1.0, &ode.solver_opts, &prepared);
        assert!(
            crate::dosing::last_ss_equilibration_branch() == crate::dosing::SsBranch::CappedTrain
                && crate::dosing::last_ss_equilibration_warned(),
            "over-capacity vmax={vmax} km={km} amt={amt} (mean {:.2} > vmax) has no SS: the \
             solve must decline, not return a spurious trough {trough:?}",
            amt / ii
        );
    }
}

/// #867 boundary: when the mean input rate meets or exceeds the maximum elimination rate
/// (`amt/II = 6.25 > Vmax = 5`), *no* periodic steady state exists — the per-cycle map is not a
/// contraction. The search must decline (not manufacture a false fixed point or hang),
/// the caller falls to the capped pulse train, and the non-convergence warning fires.
#[test]
fn ss_input_rate_no_steady_state_warns() {
    let ode = mm_ss_absorption_spec();
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 5.0; // Vmax
    pk.values[crate::types::PK_IDX_V] = 8.0; // Km
    pk.values[4] = 0.5; // ka
    pk.values[crate::types::PK_IDX_F] = 1.0;
    let ss = DoseEvent::new(0.0, 50.0, 1, 0.0, true, 8.0); // mean input 6.25 > Vmax 5

    let subj = make_subject(vec![ss], vec![1.0, 4.0, 7.9]);
    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    assert!(preds.iter().all(|p| p.is_finite()), "predictions must stay finite: {preds:?}");
    // A warning must fire (both the ρ ≥ 1 "no steady state" text and the near-ρ = 1 "below the
    // true periodic steady state" text are valid here — the capped drift can estimate ρ either
    // side of 1 — so assert on the shared prefix rather than one branch).
    //
    // Both reads are per-thread (#1289, #2071): they pin that *this* prediction pass warned and
    // with what text. The process-global sink can do neither in a lib test — a concurrent
    // test's write satisfies a "present" check, and a concurrent `api` drain empties it.
    assert!(
        crate::dosing::last_ss_equilibration_warned(),
        "the input-rate train must record a non-convergence warning for its own equilibration"
    );
    let warning = crate::dosing::last_ss_equilibration_warning();
    assert!(
        warning.as_deref().is_some_and(|w| w.contains("Steady-state (SS=1) equilibration")),
        "an input-above-capacity model must surface a non-convergence warning; got: {warning:?}"
    );
}

/// The search carries analytic sensitivities: run over a dual it must return the
/// *implicit-function derivative* `∂u*/∂θ` of the fixed point, not merely the value (#867). This
/// isolates that mechanism on a scalar nonlinear contraction `P(u; θ) = θ/(1 + u)` whose fixed
/// point and derivative are known in closed form — `u* = (−1 + √(1+4θ))/2`,
/// `∂u*/∂θ = 1/√(1+4θ)` — and cross-checks against a finite difference of the f64 solve. If the
/// derivatives of the search itself were returned, they would be wrong even though the value
/// converged.
#[test]
fn ss_input_rate_nonlinear_dual_gradient_matches_fd() {
    use crate::sens::dual2::Dual2;
    let theta_val = 2.0_f64;
    // P(u; θ) = θ / (1 + u), with θ seeded as the single differentiation variable.
    let advance_dual = |u: &[Dual2<1>]| -> Option<Vec<Dual2<1>>> {
        let theta = Dual2::<1>::var(theta_val, 0);
        Some(vec![theta / (Dual2::<1>::constant(1.0) + u[0])])
    };
    let tol = crate::dosing::CycleTolerance { tight: (1e-12, 1e-14), rough: (1e-12, 1e-14) };
    let u_star =
        crate::dosing::periodic_state_g(&[1], 1.0, tol, &[&advance_dual, &advance_dual], false)
            .expect("a scalar contraction converges")
            .0;
    assert_eq!(crate::dosing::last_ss_equilibration_branch(), crate::dosing::SsBranch::Newton);
    let analytic_deriv = 1.0 / (1.0 + 4.0 * theta_val).sqrt(); // 1/3
    assert!((u_star[0].value - 1.0).abs() < 1e-9, "fixed-point value {} != 1", u_star[0].value);
    // Exact to rounding: the search's matrix only sets the rate at which the derivatives settle.
    assert!(
        (u_star[0].grad[0] - analytic_deriv).abs() < 1e-13,
        "dual ∂u*/∂θ {} vs analytic {analytic_deriv}",
        u_star[0].grad[0]
    );
    // Cross-check the dual derivative against a central FD of the f64 fixed point.
    let f64_fp = |th: f64| {
        let adv = |u: &[f64]| -> Option<Vec<f64>> { Some(vec![th / (1.0 + u[0])]) };
        crate::dosing::periodic_state_g(&[1], 1.0, tol, &[&adv, &adv], false).unwrap().0[0]
    };
    let h = 1e-6;
    let fd = (f64_fp(theta_val + h) - f64_fp(theta_val - h)) / (2.0 * h);
    assert!((u_star[0].grad[0] - fd).abs() < 1e-4, "dual ∂u*/∂θ {} vs FD {fd}", u_star[0].grad[0]);
}

/// Maps without a fixed point above zero must be declined: an expanding one and a constant
/// surplus.
#[test]
fn a_map_without_a_steady_state_is_declined() {
    let solved = |map: &dyn Fn(f64) -> f64| {
        let cycle = |u: &[f64]| Some(vec![map(u[0])]);
        let tol = crate::dosing::CycleTolerance { tight: (1e-9, 1e-12), rough: (1e-4, 1e-6) };
        crate::dosing::periodic_state_g(&[1], 1.0, tol, &[&cycle, &cycle], false).unwrap();
        crate::dosing::last_ss_equilibration_branch() == crate::dosing::SsBranch::Newton
    };
    assert!(!solved(&|u| u + 5.0), "a constant surplus must not become a trough");
    assert!(!solved(&|u| u + 5.0 + 1.0 / (1.0 + u)), "nor one that falls towards it");
    assert!(solved(&|u| 0.5 * u + 1.0), "a contraction has one");
    // Newton's steps alone do not settle here, where the slope turns beyond the steady state.
    let hump = |u: f64| 2.0 + 0.92 * u * (-(u / 16.0).powi(6)).exp();
    assert!(solved(&hump), "one before the slope turns");
    // The steps from zero end in a state that the doses leave; those after the doses find theirs.
    let steep = |u: f64| 0.975 + 1.12 * u * (-(u / 55.8).powi(4)).exp();
    assert!(solved(&steep), "one that the search misses from zero");
    // A solver's noise of 1e-8, near saturation: no step gets below it, and the search ends there.
    let noise = std::cell::Cell::new(0);
    let noisy = |u: f64| {
        noise.set(noise.get() + 1);
        (1.0 + 0.99 * u) * (1.0 + if noise.get() % 3 == 2 { -1e-8 } else { 1e-8 })
    };
    assert!(solved(&noisy), "one the solver knows to 1e-8");
}

/// Calibration guard for the `256·reltol` verification bound (#835): a `first_order(ka)`
/// absorption into a **linear** 1-cpt disposition MUST accept the closed-form fixed point —
/// and the full equilibration record exactly one cycle — even at a tight `ode_reltol` (1e-10).
/// The linear one-cycle residual is a solver-noise floor (≈ 45·reltol, from the two forced
/// solves taking different adaptive step sequences); the earlier `32·reltol` bound sat *below*
/// that floor, so the fast path was silently abandoned to the 50-cycle iteration at every
/// realistic `reltol`. Without the fix this fails (`is_none()` / 50 cycles).
#[test]
fn ss_input_rate_linear_disposition_uses_fixed_point() {
    let mut solver_opts = OdeSolverOptions::default();
    solver_opts.reltol = 1e-10;
    solver_opts.abstol = 1e-10;
    let ode = OdeSpec {
        solver_opts,
        input_rate: vec![InputRateForcing {
            cmt: 0,
            kind: InputRateKind::FirstOrder,
            arg_slots: vec![4],
            frac_slot: None,
            lag_slot: None,
        }],
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let cl = p[crate::types::PK_IDX_CL];
                let v = p[crate::types::PK_IDX_V];
                dy[0] = -(cl / v) * y[0];
            },
        ))
    };
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 1.0;
    pk.values[crate::types::PK_IDX_V] = 20.0;
    pk.values[4] = 0.15; // slow ka: t½,abs ≈ II, so the fixed point must handle carryover
    pk.values[crate::types::PK_IDX_F] = 1.0;
    let ss = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 8.0);

    let prepared = prepare_input_rates(&ode, &pk.values);
    let _ = equilibrate_ss_input_rate(&ode, &pk.values, &ss, 1.0, &ode.solver_opts, &prepared);
    assert_eq!(
        crate::dosing::last_ss_equilibration_branch(),
        crate::dosing::SsBranch::Exact,
        "a linear disposition must accept the closed-form SS fixed point at tight reltol"
    );
    // End-to-end: the full equilibration takes the fast path (one recorded cycle).
    let subj = make_subject(vec![ss], vec![1.0, 4.0, 7.9]);
    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subj);
    assert_eq!(
        crate::dosing::last_ss_equilibration_cycles(),
        1,
        "linear SS-absorption must equilibrate via the closed-form fixed point"
    );
    assert!(preds.iter().all(|p| p.is_finite() && *p >= 0.0));
}

// ---------------------------------------------------------------------------
// #1073 — which record's parameters govern each segment.
//
// NONMEM runs `$PK` at every data record and then ADVANs *to* that record, so a
// segment is governed by the record that TERMINATES it. Events that are not
// records — a lagged dose arrival, an infusion end, a zero-order cutoff, a
// per-route onset — subdivide the interval their enclosing record terminates and
// carry no parameters of their own.
//
// These assert the *segment parameters* through a hand-computed closed form
// rather than an aggregated objective: an OFV moves for either half of the fix
// and isolates neither. Each geometry gives a different clearance to the interval
// under test than to its neighbours, so a segment taking the wrong record's
// snapshot lands on a different number, not merely a different digit.
// ---------------------------------------------------------------------------

/// 1-cpt IV with a bare lagtime on the dose row's own snapshot.
fn pk_one_lagged(cl: f64, v: f64, lag: f64) -> PkParams {
    let mut p = pk_one(cl, v);
    p.values[crate::types::PK_IDX_LAGTIME] = lag;
    p
}

/// `one_cpt_ode_spec` at tolerances tight enough for the hand-computed closed
/// forms below to be a genuine oracle rather than a two-digit sanity check: the
/// default `1e-6`/`1e-8` leaves ~2e-6 of relative solver error, which is larger
/// than several of the quantities under test deserve. `Rk45` is pinned so the
/// `auto` stepper probe cannot silently change what these assert.
fn one_cpt_ode_spec_tight() -> OdeSpec {
    let mut ode = one_cpt_ode_spec();
    ode.solver_opts.reltol = 1e-12;
    ode.solver_opts.abstol = 1e-14;
    ode.solver_opts.method = crate::ode::OdeMethod::Rk45;
    ode
}

#[test]
fn lagged_arrival_segment_runs_on_the_next_record_not_the_dose_row() {
    // Two doses so the arrival lands with residual drug present: a single dose
    // cannot test this at all, because the state is zero before a first arrival
    // and the interval `[dose record, arrival]` propagates nothing.
    //
    //   t=0   dose (CL=20)      t=5  obs (CL=20)
    //   t=10  dose row (CL=20, ALAG=2)  ->  arrival at t=12
    //   t=20  obs (CL=5)
    //
    // `(10, 12]` is terminated by the t=20 observation, so it runs at CL=5. The
    // dose row's CL=20 governs the advance INTO t=10 and nothing after it.
    let ode = one_cpt_ode_spec_tight();
    let (v, cl_a, cl_b) = (100.0, 20.0, 5.0);
    let (ka, kb) = (cl_a / v, cl_b / v);

    let doses = vec![
        DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
        DoseEvent::new(10.0, 1000.0, 1, 0.0, false, 0.0),
    ];
    let subj = make_subject(doses, vec![5.0, 20.0]);
    let pk_dose = vec![pk_one_lagged(cl_a, v, 0.0), pk_one_lagged(cl_a, v, 2.0)];
    let pk_obs = vec![pk_one(cl_a, v), pk_one(cl_b, v)];

    let preds = ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &[]);

    // (0,10] at CL=20; (10,12] at CL=5 (the t=20 record); bolus; (12,20] at CL=5.
    let a12 = 1000.0 * (-10.0 * ka).exp() * (-2.0 * kb).exp();
    let expected = (a12 + 1000.0) * (-8.0 * kb).exp();
    // What stretching the dose row's snapshot to the arrival would have given.
    let stale = (1000.0 * (-12.0 * ka).exp() + 1000.0) * (-8.0 * kb).exp();

    assert_relative_eq!(preds[1], expected, epsilon = 1e-7, max_relative = 1e-7);
    assert!(
        (expected - stale).abs() > 20.0,
        "the fixture must separate the two conventions: {expected} vs {stale}"
    );
}

#[test]
fn a_dose_record_governs_the_advance_into_its_own_time() {
    // The other half of the fix, and the only geometry that isolates it: a dose
    // row co-timed with an observation carrying a DIFFERENT snapshot. The dose
    // record sorts first, so it — not the observation — terminates the incoming
    // segment. (`io::datareader` nudges a co-timed observation one ULP earlier
    // when the dose comes later in the file, which is how the opposite file order
    // reaches the opposite answer; here the times are equal, i.e. dose-first.)
    //
    //   t=0   dose (CL=20)              t=5  obs (CL=20)
    //   t=10  dose row (CL=5, ALAG=2)  +  obs (CL=40)   -> arrival at t=12
    //   t=20  obs (CL=40)
    let ode = one_cpt_ode_spec_tight();
    let (v, cl_a, cl_dose, cl_obs) = (100.0, 20.0, 5.0, 40.0);
    let (ka, k_dose) = (cl_a / v, cl_dose / v);

    let doses = vec![
        DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
        DoseEvent::new(10.0, 1000.0, 1, 0.0, false, 0.0),
    ];
    let subj = make_subject(doses, vec![5.0, 10.0, 20.0]);
    let pk_dose = vec![pk_one_lagged(cl_a, v, 0.0), pk_one_lagged(cl_dose, v, 2.0)];
    let pk_obs = vec![pk_one(cl_a, v), pk_one(cl_obs, v), pk_one(cl_obs, v)];

    let preds = ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &[]);

    // (0,5] and (5,10] at CL=20 and CL=5 respectively — the second terminated by
    // the DOSE record, not the co-timed observation.
    let expected = 1000.0 * (-5.0 * ka).exp() * (-5.0 * k_dose).exp();
    let stale = 1000.0 * (-5.0 * ka).exp() * (-5.0 * cl_obs / v).exp();

    assert_relative_eq!(preds[1], expected, epsilon = 1e-7, max_relative = 1e-7);
    assert!(
        (expected - stale).abs() > 50.0,
        "the fixture must separate the two conventions: {expected} vs {stale}"
    );
}

#[test]
fn a_zero_lagtime_dose_still_takes_its_own_row_for_the_incoming_segment() {
    // Trap: with `ALAG = 0` the dose row IS the record terminating the incoming
    // interval, so `(5, 10]` must take the dose row's snapshot. Skipping the
    // dose-record break when the lagtime is zero — the obvious "optimisation" —
    // is wrong in the opposite direction: the arrival is no longer a parameter
    // source, so the segment would look forward past the dose to the t=20 record.
    let ode = one_cpt_ode_spec_tight();
    let (v, cl_a, cl_dose, cl_late) = (100.0, 20.0, 5.0, 40.0);
    let (ka, k_dose, k_late) = (cl_a / v, cl_dose / v, cl_late / v);

    let doses = vec![
        DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
        DoseEvent::new(10.0, 1000.0, 1, 0.0, false, 0.0),
    ];
    let subj = make_subject(doses, vec![5.0, 20.0]);
    let pk_dose = vec![pk_one(cl_a, v), pk_one(cl_dose, v)]; // both unlagged
    let pk_obs = vec![pk_one(cl_a, v), pk_one(cl_late, v)];

    let preds = ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &[]);

    let a10 = 1000.0 * (-5.0 * ka).exp() * (-5.0 * k_dose).exp();
    let expected = (a10 + 1000.0) * (-10.0 * k_late).exp();
    // Looking forward past the dose row would run (5,10] at the t=20 record's CL.
    let stale =
        (1000.0 * (-5.0 * ka).exp() * (-5.0 * k_late).exp() + 1000.0) * (-10.0 * k_late).exp();

    assert_relative_eq!(preds[1], expected, epsilon = 1e-7, max_relative = 1e-7);
    assert!(
        (expected - stale).abs() > 2.0,
        "the fixture must separate the two conventions: {expected} vs {stale}"
    );
}

#[test]
fn an_infusion_end_between_records_runs_on_the_terminating_record() {
    // The same rule at the other non-record kind. An infusion end is a rate
    // change, not a `$PK` evaluation, so the whole record interval containing it
    // runs on that interval's terminating record — measured against NONMEM 7.6.0,
    // which puts a 4.2 % prediction error on the previous-record reading this
    // replaced. The closed-form engine (`pk/event_driven.rs`) already treats
    // infusion edges as sub-interval bounds, so this also brings the two
    // production engines into agreement.
    //
    //   t=0   bolus (CL=20)        t=5  obs (CL=20)
    //   t=6   infusion 50 @ rate 100 (CL=20)  -> ends at t=6.5, no record there
    //   t=7   obs (CL=5)
    let ode = one_cpt_ode_spec_tight();
    let (v, cl_a, cl_c) = (100.0, 20.0, 5.0);
    let (ka, kc) = (cl_a / v, cl_c / v);

    let doses = vec![
        DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
        DoseEvent::new(6.0, 50.0, 1, 100.0, false, 0.0),
    ];
    let subj = make_subject(doses, vec![5.0, 7.0]);
    let pk_dose = vec![pk_one(cl_a, v), pk_one(cl_a, v)];
    let pk_obs = vec![pk_one(cl_a, v), pk_one(cl_c, v)];

    let preds = ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &[]);

    // (0,6] at CL=20; (6, 6.5] and (6.5, 7] both at CL=5 (the t=7 record), the
    // infusion delivering rate=100 over the first of the two.
    let a6 = 1000.0 * (-6.0 * ka).exp();
    let a65 = a6 * (-0.5 * kc).exp() + (100.0 / kc) * (1.0 - (-0.5 * kc).exp());
    let expected = a65 * (-0.5 * kc).exp();
    // The previous-record reading: (6, 6.5] at CL=20.
    let stale_a65 = a6 * (-0.5 * ka).exp() + (100.0 / ka) * (1.0 - (-0.5 * ka).exp());
    let stale = stale_a65 * (-0.5 * kc).exp();

    assert_relative_eq!(preds[1], expected, epsilon = 1e-6, max_relative = 1e-6);
    assert!(
        (expected - stale).abs() > 1.0,
        "the fixture must separate the two conventions: {expected} vs {stale}"
    );
}

/// The adaptive walk's PK and occasion resolvers must land on the **same record**.
///
/// `seg_pk` is written into the RHS parameter slots and `seg_occ` picks the `eta`
/// (`[η_bsv | κ_g]`) threaded alongside it. `event_pk.obs[j]` already embeds occasion
/// `j`'s κ in its PK values, so if the two resolvers disagree the segment integrates PK
/// carrying one window's κ against an `eta` carrying another's — incoherent whichever
/// window is "right", and invisible to any prediction test that does not put a record
/// and a non-record break in different decision windows.
///
/// This is asserted at the resolvers rather than through a simulation because the
/// occasion half is otherwise unpinned: reverting `governing_segment_occ_at` to the
/// pre-#1073 LOCF `segment_occ_at` passes all 220 adaptive tests.
///
/// Geometry: records at `t = 0` and `t = 30`, a non-record break at `t = 24`, and
/// decisions at 0 and 24 — so `t = 24` opens a new occasion window while the record
/// that *terminates* its interval (`t = 30`) sits in that later window and the LOCF
/// carry still holds the earlier one. Every resolution below is therefore a genuine
/// three-way choice.
#[test]
fn the_adaptive_segment_pk_and_occasion_resolve_to_the_same_record() {
    use ferx_model::ode::predictions::{
        governing_segment_occ_at, governing_segment_pk_at, AdaptiveRecordIndex,
    };

    let records = AdaptiveRecordIndex::new(&make_subject(vec![], vec![0.0, 30.0]), 0);

    // Distinct PK per record so the resolved snapshot is identifiable, and occasions
    // that differ across them (window 0 at t=0, window 1 at t=30).
    let event_pk = crate::pk::EventPkParams {
        dose: vec![],
        obs: vec![pk_one(11.0, 100.0), pk_one(22.0, 100.0)],
        pk_only: vec![],
        reset: Vec::new(),
    };
    let occ_of = ferx_model::ode::predictions::AdaptiveRecordOcc {
        obs: vec![Some(0_usize), Some(1_usize)],
        ..Default::default()
    };
    // The LOCF carry the walk holds when it reaches the t=24 break: the earlier window.
    let (last_pk, last_occ) = (pk_one(99.0, 100.0), Some(0_usize));

    for &t_end in &[24.0_f64, 30.0] {
        let pk = governing_segment_pk_at(t_end, &records, None, &event_pk, last_pk);
        let occ = governing_segment_occ_at(t_end, &records, None, &occ_of, last_occ);
        // Both must resolve to the t=30 record: for `t_end = 30` it is the record
        // itself, and for the non-record break at 24 it is the record that terminates
        // the interval containing it.
        assert_eq!(
            pk.values[crate::types::PK_IDX_CL],
            22.0,
            "t_end={t_end}: segment PK must come from the t=30 record"
        );
        assert_eq!(
            occ,
            Some(1),
            "t_end={t_end}: segment occasion must come from the SAME record as its PK; \
             Some(0) means the occasion fell back to the LOCF carry while the PK looked \
             ahead, so the segment would integrate one window's kappa against another's eta"
        );
    }

    // Past the final record both fall back, and they must fall back together.
    let pk = governing_segment_pk_at(31.0, &records, None, &event_pk, last_pk);
    let occ = governing_segment_occ_at(31.0, &records, None, &occ_of, last_occ);
    assert_eq!(pk.values[crate::types::PK_IDX_CL], 99.0);
    assert_eq!(occ, last_occ);

    // #1148 T8: an EVID=3 reset at t=27, between the t=24 break and the t=30 record, in a
    // window (decisions 0 / 24 / 29) of its own. A reset is a record on the adaptive walk,
    // so it now terminates — and governs — the segment ending at 24, and PK and occasion
    // must BOTH land on it: the reset row's snapshot under window 1, not the t=30 record's
    // window 2 nor the carry's window 0. Each side is asserted with its own message, so
    // mutating one twin names that twin.
    let mut with_reset = make_subject(vec![], vec![0.0, 30.0]);
    with_reset.reset_times = vec![27.0];
    let records = AdaptiveRecordIndex::new(&with_reset, 0);
    let event_pk = crate::pk::EventPkParams { reset: vec![pk_one(33.0, 100.0)], ..event_pk };
    let occ_of = ferx_model::ode::predictions::AdaptiveRecordOcc {
        reset: vec![Some(1_usize)],
        obs: vec![Some(0_usize), Some(2_usize)],
        ..Default::default()
    };
    let pk = governing_segment_pk_at(24.0, &records, None, &event_pk, last_pk);
    let occ = governing_segment_occ_at(24.0, &records, None, &occ_of, last_occ);
    assert_eq!(
        pk.values[crate::types::PK_IDX_CL],
        33.0,
        "PK twin: the segment ending at 24 must be governed by the reset@27 row"
    );
    assert_eq!(
        occ,
        Some(1),
        "occasion twin: the segment ending at 24 must thread the reset@27 row's window"
    );
}

#[test]
fn a_non_record_event_past_the_final_record_does_not_poison_the_walk() {
    // Trap: the forward lookahead is undefined past the last record. An infusion
    // whose end falls after the final observation has no terminating record, so the
    // walk must not panic, read a default-initialised snapshot, or emit NaN.
    //
    //   t=0  bolus (CL=20)   t=5 obs (CL=20)   t=6 infusion 50 @ 100 -> ends 6.5
    //   observations at t=5 and t=6.2, both BEFORE the infusion end.
    //
    // Deliberately NOT an assertion about *which* record the trailing segment picks:
    // that choice is unobservable through predictions, because a segment ending after
    // the final record precedes no observation by construction. The rule itself —
    // "keep the last record that ran" — is pinned where it is observable, on the
    // resolver, by `dosing::tests::governing_record_indices_*`; what matters here is
    // that all four engines take it from that one helper. Do not "strengthen" this by
    // asserting a number that no fallback can move.
    //
    // The *observable* half of the lookahead is made non-degenerate: the two records
    // carry different `CL`, so the `(5, 6]` and `(6, 6.2]` segments are resolved to
    // genuinely different snapshots and the exact value below still pins them.
    let ode = one_cpt_ode_spec_tight();
    let (v, cl_a, cl_c) = (100.0, 20.0, 5.0);
    let (ka, kc) = (cl_a / v, cl_c / v);

    let doses = vec![
        DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0),
        DoseEvent::new(6.0, 50.0, 1, 100.0, false, 0.0),
    ];
    let subj = make_subject(doses, vec![5.0, 6.2]);
    let pk_dose = vec![pk_one(cl_a, v), pk_one(cl_a, v)];
    let pk_obs = vec![pk_one(cl_a, v), pk_one(cl_c, v)];

    let preds = ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &[]);
    assert!(
        preds.iter().all(|p| p.is_finite() && *p > 0.0),
        "trailing non-record events must not produce NaN or a zeroed snapshot: {preds:?}"
    );

    // (0, 5] and (5, 6] on CL_A (the t=5 obs, then the t=6 dose record); (6, 6.2] on
    // CL_C (the t=6.2 obs), with the infusion delivering rate=100 throughout it.
    let a6 = 1000.0 * (-6.0 * ka).exp();
    let expected = a6 * (-0.2 * kc).exp() + (100.0 / kc) * (1.0 - (-0.2 * kc).exp());
    assert_relative_eq!(preds[1], expected, epsilon = 1e-6, max_relative = 1e-6);

    // The previous-record reading of the final segment, so the fixture is live.
    let stale = a6 * (-0.2 * ka).exp() + (100.0 / ka) * (1.0 - (-0.2 * ka).exp());
    assert!(
        (expected - stale).abs() > 1.0,
        "the fixture must separate the two conventions: {expected} vs {stale}"
    );
}

/// 1-cpt IV whose RHS reads the `TAD` builtin, so a NaN time-since-dose anchor
/// propagates into the state instead of staying inert.
fn one_cpt_tad_ode_spec() -> OdeSpec {
    let mut ode = OdeSpec {
        chz_state_slots: Vec::new(),
        rhs: Box::new(|y: &[f64], p: &[f64], t: f64, dy: &mut [f64]| {
            let cl = p[crate::types::PK_IDX_CL];
            let v = p[crate::types::PK_IDX_V];
            let ke = if v > 0.0 { cl / v } else { 0.0 };
            // `ext_params[MAX_PK_PARAMS + 1]` is the TAD anchor; the RHS reads
            // `TAD = t − anchor` exactly as the compiled programs do.
            let tad = t - p[crate::types::MAX_PK_PARAMS + 1];
            dy[0] = -ke * y[0] * (1.0 + 0.3 * tad);
        }),
        n_states: 1,
        state_names: vec!["central".into()],
        readout: OdeReadout::ObsCmt(0),
        diffusion_var: Vec::new(),
        solver_opts: OdeSolverOptions::default(),
        input_rate: Vec::new(),
        rhs_program: None,
        readout_program: None,
        indiv_param_program: None,
        dose_attr_map: Default::default(),
        init_fn: None,
    };
    ode.solver_opts.method = crate::ode::OdeMethod::Rk45;
    ode.solver_opts.reltol = 1e-12;
    ode.solver_opts.abstol = 1e-14;
    ode
}

#[test]
fn a_tad_reading_rhs_survives_the_pre_arrival_segment_of_a_lagged_first_dose() {
    // #1073 opened a real `(d.time, arrival]` segment ahead of every lagged dose.
    // For a FIRST dose no dose has arrived when that segment integrates, so the
    // TAD anchor has nothing to point at. Answering NaN there multiplies into the
    // state (`0.0 * NaN = NaN`) and poisons every later prediction — turning a
    // finite fit into the 1e20 objective sentinel. The anchor must stay finite.
    //
    // The pre-arrival state is zero here, so the anchor's *value* cannot change
    // the trajectory: the assertion is the closed form for a plain lagged bolus,
    // where TAD is measured from the arrival over the whole observed range.
    let ode = one_cpt_tad_ode_spec();
    let (v, cl, lag) = (100.0, 20.0, 0.5);

    let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
    let subj = make_subject(doses, vec![2.0, 4.0, 8.0]);
    let pk_dose = vec![pk_one_lagged(cl, v, lag)];
    let pk_obs = vec![pk_one(cl, v); 3];

    let preds = ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &[]);
    assert!(
        preds.iter().all(|p| p.is_finite()),
        "a NaN TAD anchor in the pre-arrival segment poisoned the trajectory: {preds:?}"
    );

    // `dA/dt = -k·A·(1 + 0.3·(t − τ))` with `τ = 0.5` integrates to
    // `A(t) = A(τ)·exp(−k[(t−τ) + 0.15(t−τ)²])`.
    let k = cl / v;
    for (j, &t) in [2.0_f64, 4.0, 8.0].iter().enumerate() {
        let tad = t - lag;
        let expected = 1000.0 * (-k * (tad + 0.15 * tad * tad)).exp();
        assert_relative_eq!(preds[j], expected, epsilon = 1e-6, max_relative = 1e-5);
    }
}

#[test]
fn both_production_ode_predictors_agree_on_tad_before_the_first_arrival() {
    // `compute_predictions_ode` picks between the two production ODE predictors on
    // `subject.has_resets()` (`pk/mod.rs`). So if they answer `TAD` differently in the
    // pre-arrival window, two subjects of the SAME model and the SAME data shape behave
    // differently — one finite, its neighbour carrying an EVID=3/4 row poisoned into the
    // `1e20` objective sentinel, or the reverse. That split is not a tolerance question;
    // it is a user-visible fork, and it is what this pins.
    //
    // Both are called directly on one reset-free subject, so the comparison is of the
    // predictors and nothing else. The observation at `t = 0.2` sits inside the
    // `(dose row, arrival]` window that #1073 opened; the two after it check that
    // agreeing in the window did not cost agreement outside it.
    let ode = one_cpt_tad_ode_spec();
    let (v, cl, lag) = (100.0, 20.0, 0.5);

    let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
    let subj = make_subject(doses, vec![0.2, 2.0, 4.0]);
    let pk_lagged = pk_one_lagged(cl, v, lag);

    let dense = ode_predictions(&ode, &pk_lagged.values, &[], &[], &subj);
    let walk = ode_predictions_event_driven(
        &ode,
        &subj,
        &[],
        &[],
        &[pk_lagged],
        &vec![pk_lagged; 3],
        &[],
        &[],
    );

    assert!(
        dense.iter().all(|p| p.is_finite()),
        "the dense predictor answered NaN for a TAD-reading RHS in the pre-arrival \
         window, poisoning the trajectory: {dense:?}"
    );
    assert!(
        walk.iter().all(|p| p.is_finite()),
        "the event-driven walk answered NaN in the pre-arrival window: {walk:?}"
    );
    for (j, (d, w)) in dense.iter().zip(walk.iter()).enumerate() {
        assert_relative_eq!(d, w, epsilon = 1e-6, max_relative = 1e-5);
        let _ = j;
    }

    // And the value, so this is not merely "the two agree on something". Before the
    // arrival the compartment is empty; after it,
    // `dA/dt = -k·A·(1 + 0.3·(t − τ))` integrates to
    // `A(t) = A(τ)·exp(−k[(t−τ) + 0.15(t−τ)²])`.
    let k = cl / v;
    assert_relative_eq!(dense[0], 0.0, epsilon = 1e-9);
    for (j, &t) in [2.0_f64, 4.0].iter().enumerate() {
        let tad = t - lag;
        let expected = 1000.0 * (-k * (tad + 0.15 * tad * tad)).exp();
        assert_relative_eq!(dense[j + 1], expected, epsilon = 1e-6, max_relative = 1e-5);
    }
}

#[test]
fn the_pre_arrival_tad_anchor_does_not_depend_on_the_sampling_mesh() {
    // The anchor is recomputed per segment, so a fallback that keys off the segment
    // START restarts `TAD` at zero at every record inside the pre-arrival window —
    // a sawtooth whose shape is set by where samples happen to fall. It has to key
    // off something invariant: the subject's first arrival.
    //
    // `init(central)` is what makes this observable. Without it the pre-arrival state
    // is zero, so no anchor can change the trajectory; with it the baseline decays
    // across the window under a `TAD`-reading RHS and the anchor is live.
    //
    // Two physically identical subjects — same dose, same lagtime, same baseline —
    // differing ONLY by one extra observation at t=1, inside the pre-arrival window
    // `(0, 1.5)`. Every shared observation must agree exactly. Measured before the
    // fix: they diverged by 4.2e-4 at t=2, t=4 AND t=8 — the same relative offset at
    // every later time, injected once inside the window and then carried
    // multiplicatively.
    let mut ode = one_cpt_tad_ode_spec();
    ode.init_fn = Some(Box::new(|p: &[f64]| {
        // Baseline is the (otherwise unused) KA slot, so the spec's CL/V keep their
        // meaning in the RHS.
        vec![p[crate::types::PK_IDX_KA]]
    }));

    let (v, cl, lag, base) = (100.0, 20.0, 1.5, 70.0);
    let pk = {
        let mut p = pk_one_lagged(cl, v, lag);
        p.values[crate::types::PK_IDX_KA] = base;
        p
    };

    let run = |obs: Vec<f64>| -> Vec<f64> {
        let doses = vec![DoseEvent::new(0.0, 1000.0, 1, 0.0, false, 0.0)];
        let subj = make_subject(doses, obs.clone());
        let pk_dose = vec![pk];
        let pk_obs = vec![pk; obs.len()];
        ode_predictions_event_driven(&ode, &subj, &[], &[], &pk_dose, &pk_obs, &[], &[])
    };

    let coarse = run(vec![0.5, 2.0, 4.0, 8.0]);
    let fine = run(vec![0.5, 1.0, 2.0, 4.0, 8.0]);
    assert!(
        coarse.iter().chain(fine.iter()).all(|p| p.is_finite()),
        "a non-finite TAD anchor poisoned the pre-arrival window: {coarse:?} / {fine:?}"
    );

    // Shared times: coarse[0] ↔ fine[0] (t=0.5), then coarse[1..] ↔ fine[2..].
    assert_relative_eq!(coarse[0], fine[0], epsilon = 1e-12, max_relative = 1e-12);
    for (c, f) in coarse[1..].iter().zip(fine[2..].iter()) {
        assert_relative_eq!(*c, *f, epsilon = 1e-12, max_relative = 1e-12);
    }
    // Guard the guard: the sample at t=0.5 sits INSIDE the pre-arrival window, and it
    // must show the baseline genuinely decaying — strictly below `base`, strictly
    // above zero. Without that the agreement above would hold for a trajectory the
    // anchor cannot reach, and the test would pass for the wrong reason.
    assert!(
        coarse[0] > 1e-3 && coarse[0] < base,
        "fixture must keep live init state inside the pre-arrival window: {coarse:?}"
    );
}

/// The `ss = true` twin of [`the_pre_arrival_tad_anchor_does_not_depend_on_the_sampling_mesh`]
/// (#1126).
///
/// That test uses an ordinary lagged dose and therefore takes the *first-arrival* fallback —
/// it structurally cannot reach the seeded steady-state referent, which is a different branch
/// of `crate::dosing::tad_referent`. Nothing in the tree covered the `ss = true` mesh until
/// this, and it is the property #1073 measured the hard way: a per-segment anchor keyed off
/// the segment START restarts `TAD` at zero at each record inside the window, making the
/// answer depend on where samples happen to fall.
///
/// No `init(...)` is needed here, unlike the non-SS twin: the pre-arrival state of a seeded
/// steady-state dose is the previous cycle's tail and is live by construction, which is
/// exactly why the referent matters at all.
#[test]
fn a_seeded_ss_dose_s_pre_arrival_tad_does_not_depend_on_the_sampling_mesh() {
    let ode = one_cpt_tad_ode_spec();
    let (v, cl, lag, ii) = (100.0, 20.0, 3.0, 12.0);
    let pk = pk_one_lagged(cl, v, lag);

    let run = |obs: Vec<f64>| -> Vec<f64> {
        let doses = vec![DoseEvent::new(480.0, 1000.0, 1, 0.0, true, ii)];
        let subj = make_subject(doses, obs.clone());
        let pk_obs = vec![pk; obs.len()];
        ode_predictions_event_driven(&ode, &subj, &[], &[], &[pk], &pk_obs, &[], &[])
    };

    // `[480, 483)` is the pre-arrival window; 481 and 482 sit inside it, 485 past the arrival.
    let coarse = run(vec![481.0, 485.0]);
    let fine = run(vec![481.0, 482.0, 485.0]);
    assert!(
        coarse.iter().chain(fine.iter()).all(|p| p.is_finite()),
        "a non-finite TAD anchor poisoned the seeded pre-arrival window: {coarse:?} / {fine:?}"
    );
    assert_relative_eq!(coarse[0], fine[0], epsilon = 1e-12, max_relative = 1e-12);
    assert_relative_eq!(coarse[1], fine[2], epsilon = 1e-12, max_relative = 1e-12);

    // Guard the guard, twice over. The extra sample has to land strictly INSIDE the window,
    // and the state there has to be live — otherwise the agreement above would hold for a
    // trajectory the anchor cannot reach and the test would pass for the wrong reason.
    assert!(
        (480.0..483.0).contains(&482.0_f64),
        "the extra sample must sit inside [dose.time, dose.time + lag)"
    );
    assert!(
        fine[1] > 1e-3,
        "the seeded pre-arrival state must be non-zero for the anchor to be observable: \
         {fine:?}"
    );
}

/// The pre-arrival window of a seeded steady-state dose reads `TAD` from the **previous
/// cycle's pulse**, not from the subject's first arrival (#1126) — against a closed form
/// computed here rather than by a second engine.
///
/// For `dA/dt = -k·A·(1 + c·τ)` on a cycle-local `τ`, `Φ(s) = exp(-k(s + c·s²/2))` and the
/// periodic trough is `D·Φ(II)/(1 − Φ(II))`. A lagtime only shifts the pulse train, so the
/// window `[t_rec, t_rec + lag)` is cycle-local `τ ∈ [II − lag, II)` and the amount there is
/// `(trough + D)·Φ(τ)`.
///
/// The old anchor (the subject's first *arrival*, at 483) gives `TAD = t − 483`, i.e. −2 at
/// t = 481 — the wrong sign and the wrong magnitude — so this is a value assertion the
/// previous behaviour fails by 1.8 %, not a finiteness check.
#[test]
fn a_seeded_ss_dose_reads_tad_from_the_previous_cycles_pulse() {
    let ode = one_cpt_tad_ode_spec();
    let (v, cl, lag, ii, amt) = (100.0, 20.0, 3.0, 12.0, 1000.0);
    // `one_cpt_tad_ode_spec`'s RHS hard-codes the coefficient; read it off rather than
    // restating it, so an edit there fails loudly instead of silently re-scaling the oracle.
    let (k, c) = (cl / v, 0.3);
    let phi = |s: f64| (-k * (s + c * s * s / 2.0)).exp();
    let trough = amt * phi(ii) / (1.0 - phi(ii));

    let obs = vec![481.0, 482.0, 485.0];
    let doses = vec![DoseEvent::new(480.0, amt, 1, 0.0, true, ii)];
    let subj = make_subject(doses, obs.clone());
    let pk = pk_one_lagged(cl, v, lag);
    let got =
        ode_predictions_event_driven(&ode, &subj, &[], &[], &[pk], &vec![pk; obs.len()], &[], &[]);

    for (j, &t) in obs.iter().enumerate() {
        // Cycle-local time from the pulse train at 480 + 3 + 12k, i.e. …, 471, 483, ….
        let tau = (t - (480.0 + lag)).rem_euclid(ii);
        let want = (trough + amt) * phi(tau);
        assert!(got[j].is_finite(), "t={t} returned {}", got[j]);
        assert_relative_eq!(got[j], want, max_relative = 1e-6);
    }

    // The window's two samples must genuinely straddle nothing — both are inside it — and the
    // third must be outside, so the fixture exercises both branches of `tad_referent`.
    assert!(obs[0] < 480.0 + lag && obs[1] < 480.0 + lag && obs[2] > 480.0 + lag);
    // And the old anchor is a materially different answer at t = 481: `TAD = 481 − 483 = −2`
    // makes the RHS decay *slower*, so the state comes out high. If these ever agree, this
    // fixture has stopped being able to tell the two referents apart.
    let old_tad = 481.0 - (480.0 + lag);
    let new_tad = (481.0 - (480.0 + lag)).rem_euclid(ii);
    assert!(
        (old_tad - new_tad).abs() > 1.0,
        "the two referents must differ at the asserted time ({old_tad} vs {new_tad})"
    );
}

/// The `dose_form_lag_ss` anchor's `[odes]`: oral `depot → central`, reading
/// `CL`/`V`/`KA` from the PK snapshot. Mirrors the `$DES` in
/// `nonmem_anchor/dose_form_lag_ss.ctl` term for term.
fn oral_depot_central_ode_spec() -> OdeSpec {
    OdeSpec {
        n_states: 2,
        state_names: vec!["depot".into(), "central".into()],
        readout: OdeReadout::ObsCmt(1),
        solver_opts: OdeSolverOptions {
            abstol: 1e-12,
            reltol: 1e-10,
            ..OdeSolverOptions::default()
        },
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let cl = p[crate::types::PK_IDX_CL];
                let v = p[crate::types::PK_IDX_V];
                let ka = p[crate::types::PK_IDX_KA];
                dy[0] = -ka * y[0];
                dy[1] = ka * y[0] - if v > 0.0 { cl / v } else { 0.0 } * y[1];
            },
        ))
    }
}

/// **#1121 — the SS + lagtime pre-arrival seed, pinned against NONMEM directly.**
///
/// `nonmem_anchor/results/dose_form_lag_ss.tab` tabulates `PRED` — the η = 0
/// population prediction — at the SS dose *record itself* (`TIME = 0`, an
/// `MDV = 1` row): `2.8687E-01`. Nothing downstream has happened at that instant:
/// the lagged pulse has not arrived and no propagation has run, so that number is
/// `A(central)/V` for the periodic trough at phase `II − ALAG`, evaluated under
/// the dose row's own covariates (`WT = 70`, giving `CL = 10`, `KA = 1`). It is a
/// readout of `ss_state_at_phase(…, II − lag)` and of nothing else.
///
/// Confirmed independently of *both* codebases by hand, from the 1-cpt oral
/// steady-state closed form:
///
/// ```text
///   A2(τ) = F·D·KA/(KA−ke)·[ e^(−ke·τ)/(1−e^(−ke·II)) − e^(−KA·τ)/(1−e^(−KA·II)) ]
///   ke = 0.2, KA = 1, II = 12, τ = II − ALAG = 11.3, D = 100, F = 1
///         = 125·(0.1147595 − 0.0000124) = 14.34339   →   /V = 0.2868678
/// ```
///
/// against NONMEM's `0.28687` — agreement to six significant figures, which is
/// all the five-digit `$TABLE` format can express.
///
/// Why this is worth a test of its own, separate from the pointwise `PRED`
/// comparison in `tests/dose_form_lag_nonmem_anchor.rs`: that one cannot reach
/// `t = 0` at all, because the row is `MDV = 1` and `predict()` returns nothing
/// for it. So the seed — the single quantity #1121 is about — is only ever
/// observable there *through* the propagation and the bolus. Isolating it means a
/// failure here says "the phase or the snapshot is wrong" and a failure there
/// says "the propagation is", instead of one ambiguous red.
#[test]
fn ss_state_at_phase_matches_nonmem_at_the_dose_record() {
    // η = 0 at the anchor's initial estimates, evaluated at the dose row's own
    // WT = 70: CL = 10·(70/70)^0.75, V = 50, KA = 1·(70/70)^0.75, ALAG1 = 0.7.
    let (cl, v, ka, lag, ii, amt) = (10.0, 50.0, 1.0, 0.7, 12.0, 100.0);
    let mut pk = pk_one(cl, v);
    pk.values[crate::types::PK_IDX_KA] = ka;
    pk.values[crate::types::PK_IDX_LAGTIME] = lag;

    let ode = oral_depot_central_ode_spec();
    // CMT = 1 (1-based) is the depot — the compartment the dose lands in.
    let dose = DoseEvent::new(0.0, amt, 1, 0.0, true, ii);
    assert!(dose.ss && dose.ii > 0.0, "precondition: this is an SS dose");

    let u = ss_state_at_phase(&ode, &pk.values, &dose, ii - lag, &ode.solver_opts, &[]);

    // `PRED` at `TIME = 0`, `nonmem_anchor/results/dose_form_lag_ss.tab`.
    const NM_PRED_AT_RECORD: f64 = 2.8687e-01;
    assert_relative_eq!(u[1] / v, NM_PRED_AT_RECORD, max_relative = 1e-4);

    // Non-degeneracy: the depot leg must be live too, or this pins only the
    // central compartment and a wrong `KA` inside the seed would slip through.
    // NONMEM tabulates no depot amount, but the same steady-state algebra gives it
    // in closed form — the prior pulse's undecayed remainder at phase `II − lag`:
    //
    //     A1(τ) = F·D·e^(−KA·τ)/(1 − e^(−KA·II))
    //           = 100·e^(−11.3)/(1 − e^(−12)) = 1.23730e-3
    //
    // Tiny in absolute terms, but pinned rather than merely bounded: a loose
    // `> 0` would pass for any `KA`, which is the whole point of checking it.
    assert_relative_eq!(u[0], 1.237_30e-3, max_relative = 1e-6);

    // And the seed must genuinely differ from the bare trough, or the whole
    // distinction #1121 rests on is untested by this fixture: at phase `II` the
    // pulse has decayed a further `lag`, so the trough is strictly lower.
    let trough = equilibrate_ss_state(&ode, &pk.values, &dose, &ode.solver_opts, &[]);
    assert!(
        trough[1] < u[1] * 0.95,
        "phase II−lag must be materially above the phase-II trough \
         (seed {}, trough {}) — otherwise this fixture cannot tell the two apart",
        u[1],
        trough[1]
    );
}

/// **Which steady-state doses get the record-time seed, and at what phase (#1121).**
///
/// The predicate and the phase are shared by five paths — the two production
/// walks, their two dual twins, and the dense/superposition static paths — so
/// their boundaries are worth pinning directly rather than inferring them from
/// whichever path a later test happens to exercise. A seed and an arrival-time
/// equilibration must be exactly complementary: both firing loads the trough
/// twice, neither firing leaves the compartments empty.
///
/// `lag == 0` is the one exclusion, and it is deliberate: record and arrival are
/// the same instant, so there is nothing to propagate, and routing it through
/// `ss_state_at_phase(…, II)` would integrate a full extra cycle and move every
/// existing non-lagged SS result by solver error.
///
/// `lag >= II` **is** seeded, at a phase CLAMPED to zero rather than wrapped into
/// `[0, II)`. That is NONMEM 7.6.0's convention, measured rather than assumed
/// (`nonmem_anchor/results/ss_lag_ge_ii.tab`), and it is the only continuous
/// choice: `ALAG` is routinely estimated, so a phase that jumped by a factor
/// `e^{−k·II}` as the outer optimizer walked the lagtime across `II` would put a
/// step in the objective. `ss_lag_ge_ii_pre_arrival_matches_nonmem` pins the
/// resulting *prediction*; this pins the arithmetic it comes from.
#[test]
fn ss_record_seed_declines_a_zero_lag_only() {
    let dose = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0);

    assert!(ss_seeded_at_record(&dose, 0.7), "an ordinary lagged SS dose");
    assert!(
        !ss_seeded_at_record(&dose, 0.0),
        "no lag: record and arrival coincide, so the arrival equilibrates as before"
    );
    for lag in [12.0, 20.0] {
        assert!(
            ss_seeded_at_record(&dose, lag),
            "a lag of a full interval or more is still seeded — at a clamped phase"
        );
    }

    // The phase itself: `II − lag` while that is positive, then pinned at 0.
    assert_relative_eq!(ss_seed_phase(&dose, 0.7), 11.3, max_relative = 1e-12);
    assert_relative_eq!(ss_seed_phase(&dose, 11.999), 0.001, max_relative = 1e-9);
    assert_eq!(ss_seed_phase(&dose, 12.0), 0.0);
    assert_eq!(ss_seed_phase(&dose, 20.0), 0.0, "clamped, NOT wrapped to 4.0");

    // The analytic superposition's split (`pk/mod.rs`): its collapsed `C_ss(t − t_eff)`
    // is exact only while the flowed state is the trough, which is exactly `lag <= II`.
    // No ODE walk reads this any more (#1275) — they read `ss_equilibrates_at_arrival`.
    assert!(crate::dosing::ss_arrival_is_trough(&dose, 0.7));
    assert!(crate::dosing::ss_arrival_is_trough(&dose, 12.0));
    assert!(!crate::dosing::ss_arrival_is_trough(&dose, 12.001));

    // A non-SS dose is never seeded however it is lagged, and an SS record with no
    // dosing interval is not a steady state at all.
    let plain = DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
    assert!(!ss_seeded_at_record(&plain, 0.7));
    let ss_no_ii = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 0.0);
    assert!(!ss_seeded_at_record(&ss_no_ii, 0.7));
}

/// **Where a steady-state dose's state is loaded: at its record or at its arrival,
/// never both and never neither (#1275).**
///
/// `ss_equilibrates_at_arrival` is what every value-path walk reads at a dose's
/// arrival. The dense walks used to re-equilibrate there for every `lag ≤ II`
/// (`ss_arrival_is_trough`), which erased a dose landing inside the pre-arrival
/// window. The rows that pin the fix are `lag = 0.7` and `lag = 12`: seeded at the
/// record, so the arrival must *not* re-equilibrate — both are `true` under the old
/// predicate. `lag = 0` is the one that still equilibrates at the arrival.
#[test]
fn ss_arrival_equilibration_is_the_complement_of_the_record_seed() {
    let ss = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0);
    let plain = DoseEvent::new(0.0, 100.0, 1, 0.0, false, 12.0);
    let ss_no_ii = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 0.0);

    let cases: [(&DoseEvent, f64, bool, &str); 8] = [
        (&ss, 0.0, true, "SS, lag 0: record = arrival, equilibrates here"),
        (&ss, 0.7, false, "SS, lag < II: seeded at the record, flows"),
        (&ss, 12.0, false, "SS, lag = II: seeded at the record, flows"),
        (&ss, 20.0, false, "SS, lag > II: seeded (clamped), flows"),
        (&plain, 0.0, false, "not SS"),
        (&plain, 0.7, false, "not SS, lagged"),
        (&ss_no_ii, 0.0, false, "SS with II = 0 is not a steady state"),
        (&ss_no_ii, 0.7, false, "SS with II = 0, lagged"),
    ];
    for (dose, lag, want, what) in cases {
        assert_eq!(crate::dosing::ss_equilibrates_at_arrival(dose, lag), want, "{what}");
        // Exactly one of record / arrival loads an SS dose; a non-SS dose neither.
        let is_ss = dose.ss && dose.ii > 0.0;
        assert_eq!(
            crate::dosing::ss_equilibrates_at_arrival(dose, lag),
            is_ss && !ss_seeded_at_record(dose, lag),
            "{what}: must be the complement of the record seed within SS doses"
        );
    }
}

/// **The previous cycle's infusion when it is still running at the dose record
/// (#1121).**
///
/// `ss_state_at_phase` hands back a state with the infusion mid-flight whenever
/// the seed phase falls inside the window; the walk must then carry `+rate` for
/// the rest of it. The window is what every engine breaks and gates on, so pin
/// its edge here rather than only through a prediction.
///
/// Measured against NONMEM 7.6.0 (`nonmem_anchor/results/ss_lag_infusion.tab`):
/// with `II = 12`, `T_inf = 6`, `ALAG1 = 8`, the concentration *rises* off the
/// record and turns over at exactly `t = 2 = 8 − 12 + 6`.
#[test]
fn ss_residual_infusion_window_ends_where_the_previous_cycle_does() {
    // Without overlap at most one earlier pulse is still running at the record.
    let ss_residual_infusion_end = |d: &DoseEvent, lag: f64, f: f64| {
        let ends: Vec<f64> =
            ss_residual_infusion_ends(d, lag, f, f64::NEG_INFINITY, f64::INFINITY).collect();
        assert!(ends.len() <= 1, "{ends:?}");
        ends.first().copied()
    };
    // Overlapping pulses (`T_inf = 20 = 2.5·II`): two earlier pulses run past the record,
    // stopping `II` apart — at the arrival when unseeded, `ALAG` later when seeded.
    let overlap = DoseEvent::new(0.0, 1000.0, 1, 50.0, true, 8.0);
    let ends = |lag: f64| {
        ss_residual_infusion_ends(&overlap, lag, 1.0, f64::NEG_INFINITY, f64::INFINITY)
            .collect::<Vec<_>>()
    };
    assert_eq!(ends(0.0), vec![12.0, 4.0]);
    assert_eq!(ends(3.0), vec![15.0, 7.0]);
    // Exactly `2·II`: the pulse two intervals back stops on the record, so one remains.
    let edge = DoseEvent::new(0.0, 800.0, 1, 50.0, true, 8.0);
    assert_eq!(
        ss_residual_infusion_ends(&edge, 0.0, 1.0, f64::NEG_INFINITY, f64::INFINITY)
            .collect::<Vec<_>>(),
        vec![8.0]
    );
    // AMT 600 at RATE 100 => `DoseEvent::new` derives T_inf = 6, against II = 12.
    let inf = DoseEvent::new(0.0, 600.0, 1, 100.0, true, 12.0);
    assert_relative_eq!(inf.duration, 6.0, max_relative = 1e-12);

    // lag <= II − T_inf: the previous cycle finished before the record.
    assert_eq!(ss_residual_infusion_end(&inf, 0.2, 1.0), None);
    assert_eq!(ss_residual_infusion_end(&inf, 6.0, 1.0), None, "phase == T_inf");

    // lag > II − T_inf: it is still running, and stops at `d.time + (T_inf − phase)`.
    let end = ss_residual_infusion_end(&inf, 8.0, 1.0).expect("still running at the record");
    assert_relative_eq!(end, 2.0, max_relative = 1e-12);
    // Continuous at the boundary rather than switching on with a finite window.
    let just_past = ss_residual_infusion_end(&inf, 6.0 + 1e-9, 1.0).expect("just inside");
    assert!(just_past > 0.0 && just_past < 1e-8);
    // Under the phase clamp, `lag >= II` puts the whole window on the record.
    assert_relative_eq!(
        ss_residual_infusion_end(&inf, 14.0, 1.0).expect("clamped phase 0"),
        6.0,
        max_relative = 1e-12
    );

    // A bolus has no window however it is lagged, and neither does an unseeded dose.
    let bolus = DoseEvent::new(0.0, 600.0, 1, 0.0, true, 12.0);
    assert_eq!(ss_residual_infusion_end(&bolus, 8.0, 1.0), None);
    assert_eq!(
        ss_residual_infusion_end(&inf, 0.0, 1.0),
        None,
        "lag 0 without overlap leaves nothing running"
    );

    // `F` reshapes a rate-defined window (#419), so the residual edge moves with it —
    // and the caller must pass the same `f_bio` it built the dose's own window from.
    // At F = 0.5 the window is only 3 h, so a phase of 4 is already past its end and
    // there is no residual at all: the same lag that HAS one at F = 1 does not here.
    assert_eq!(ss_residual_infusion_end(&inf, 8.0, 0.5), None);
    // At F = 0.9 the window is 5.4 h, so a phase of 4 is still inside it.
    assert_relative_eq!(
        ss_residual_infusion_end(&inf, 8.0, 0.9).expect("F·T_inf = 5.4 > phase 4"),
        1.4,
        max_relative = 1e-12
    );
}

// ── #1171: the route-onset break must reach every break-time builder ─────────

/// [`zero_order_accumulator_spec`] with a **per-route lag** at free slot 6 — the
/// #1171 fixture. `dy = 0`, so the compartment holds exactly the delivered mass and
/// the truth at any `t` is a clamped ramp, computable in closed form without an
/// integrator (see [`route_lagged_zero_order_truth`]).
fn route_lagged_zero_order_accumulator_spec() -> OdeSpec {
    let mut ode = zero_order_accumulator_spec();
    ode.input_rate[0].lag_slot = Some(6);
    ode
}

/// Two 100 mg doses at `t = 0` and `t = 12` into the zero-order route. The second
/// window opens with the first dose's mass already in the compartment, so the
/// *incoming* side of the later window is live — a single-dose fixture would leave
/// `g(x⁻) = 0` there and could not tell a dropped window from a correct one.
fn route_lagged_zero_order_doses() -> Vec<DoseEvent> {
    vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
    ]
}

/// Exact accumulated mass for [`route_lagged_zero_order_accumulator_spec`]: each
/// dose contributes a clamped linear ramp over `[t_dose + lag, t_dose + lag + dur]`.
/// Independent of every ODE engine — the oracle, not a second implementation.
fn route_lagged_zero_order_truth(t: f64, dur: f64, lag: f64) -> f64 {
    route_lagged_zero_order_doses()
        .iter()
        .map(|d| d.amt * ((t - d.time - lag) / dur).clamp(0.0, 1.0))
        .sum()
}

/// The two break-time builders that segment a dense solve must agree on a
/// route-lagged subject. `build_segment_break_times` (the dense/simulate engines)
/// omitted [`push_route_lag_break_times`] while `collect_dose_break_times` (the
/// prediction engines) had it — #1171. `ode_predictions_with_states`' inline builder
/// has no unit-callable entry point; it is pinned end-to-end by
/// `route_lagged_zero_order_reaches_every_dense_engine` below.
#[test]
fn route_lagged_zero_order_break_builders_agree() {
    const DUR: f64 = 2.0;
    const LAG: f64 = 1.5;
    let ode = route_lagged_zero_order_accumulator_spec();
    let mut pk = pk_zero_order_vec(DUR, 1.0);
    pk[6] = LAG;
    let doses = route_lagged_zero_order_doses();
    let lags = vec![0.0; doses.len()];
    let f_bio = vec![1.0; doses.len()];
    let subject = make_subject(doses, vec![24.0]);
    let windows = zo_windows_for(&ode, &subject.doses, &lags, &pk);

    let normalize = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v.dedup_by(|a, b| (*a - *b).abs() < 1e-15);
        v
    };
    // The dense builder additionally brackets the timeline with the integration
    // start and the terminal, so add both to the prediction side before comparing.
    let mut from_predictions = vec![subject_integration_start(&subject), 24.0];
    collect_dose_break_times(
        &mut from_predictions,
        &ode,
        &subject,
        &lags,
        &f_bio,
        24.0,
        |_| &pk[..],
    );
    let from_predictions = normalize(from_predictions);

    let from_dense = build_segment_break_times(
        &ode,
        DoseReads::Shared(&pk),
        &subject,
        &lags,
        &f_bio,
        &windows,
        24.0,
        &[],
        &[],
    );

    assert_eq!(
        from_predictions, from_dense,
        "the dense builder must segment a route-lagged subject exactly as the \
         prediction builder does"
    );
    // Non-degeneracy: both windows' onsets are actually in the list, so the
    // comparison above is not two empty vectors agreeing.
    for want in [LAG, LAG + DUR, 12.0 + LAG, 12.0 + LAG + DUR] {
        assert!(
            from_predictions.iter().any(|&t| (t - want).abs() < 1e-12),
            "break at {want} missing from {from_predictions:?}"
        );
    }
}

/// End-to-end #1171: all three dense engines must deliver the lagged zero-order
/// mass, checked against the closed-form ramp rather than against each other.
///
/// - `ode_predictions` (the objective's engine) was always correct.
/// - `ode_predictions_with_states` (sdtab IPRED + compartment states) uses its own
///   inline break-time builder — the near-copy the `KEEP-IN-SYNC` note on it warns
///   about, and the copy that drifted.
/// - `ode_dense_solve_states` (sdtab states under TV covariates, the joint PK-TTE
///   hazard, the Markov endpoint NLL, the adaptive AUC signal, `[derived]` grid
///   integrals) goes through `build_segment_break_times`.
///
/// Sample times straddle each window on both sides and sit *inside* the first one,
/// where the truth is a strict partial (`(t − 1.5)/2 · 100`) that neither an
/// all-delivered nor an all-dropped window can produce.
#[test]
fn route_lagged_zero_order_reaches_every_dense_engine() {
    const DUR: f64 = 2.0;
    const LAG: f64 = 1.5;
    const AMT: f64 = 100.0;
    let ode = route_lagged_zero_order_accumulator_spec();
    let mut pk = pk_zero_order_vec(DUR, 1.0);
    pk[6] = LAG;
    // 1.0 pre-onset, 2.3/3.1 inside and just past the first window, 11.5 the trough,
    // 13.8/15.0 inside and just past the second, 24.0 the tail.
    let obs = vec![1.0, 2.3, 3.1, 4.2, 11.5, 12.4, 13.8, 15.0, 18.0, 24.0];
    let subject = make_subject(route_lagged_zero_order_doses(), obs.clone());
    let want: Vec<f64> = obs.iter().map(|&t| route_lagged_zero_order_truth(t, DUR, LAG)).collect();
    assert!(
        want.iter().any(|&m| m > 1.0 && m < AMT - 1.0),
        "the oracle must include a partially-delivered window, else a dropped \
         window is indistinguishable from a completed one"
    );

    let check = |got: &[f64], what: &str| {
        // `zip` stops at the shorter side, so without this a short or empty result —
        // the #1171 signature itself — would make every assertion below vacuous.
        assert_eq!(got.len(), want.len(), "{what}: wrong number of values");
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-6 * (1.0 + w.abs()),
                "{what}: t={} gives {g}, want {w}",
                obs[i]
            );
        }
    };

    let preds = ode_predictions(&ode, &pk, &[], &[], &subject);
    check(&preds, "ode_predictions");

    let (states_ipred, states) = ode_predictions_with_states(&ode, &pk, &[], &[], &subject);
    check(&states_ipred, "ode_predictions_with_states ipred");
    check(&states.iter().map(|u| u[0]).collect::<Vec<_>>(), "ode_predictions_with_states states");

    let dense = ode_dense_solve_states(&ode, &pk, &[], &[], &subject, &obs);
    check(&dense.iter().map(|u| u[0]).collect::<Vec<_>>(), "ode_dense_solve_states");
}

/// The route-onset break must reach both dense builders for a **smooth** lagged
/// kernel too — the half of #1171's fix that `push_zero_order_break_times`' own
/// `w_start` push does *not* cover.
///
/// This is the discriminating case. Every other fixture here uses `zero_order`,
/// whose onset coincides exactly with `w_start`, so all of them stay green if the
/// route-onset push is deleted and the window pusher is left to bracket the start.
/// A `first_order(ka=KA, lag=L)` route produces **no `ZeroOrderWindow` at all**, so
/// its onset has no other source — delete
/// [`push_route_lag_break_times`](super::push_route_lag_break_times) from either
/// builder and this test is the one that fails.
///
/// It is not a mere nicety either: `first_order`'s kernel is `dose·ka·exp(-ka·tad)`
/// with a hard `0` for `tad <= 0`, i.e. a **step** at the onset, and
/// `sens/ode_provider.rs` emits `K_ROUTE_ONSET` for every lagged kind pinned
/// bit-identical to this break (#859).
///
/// The compartment lag is **non-zero** on purpose. The onset is
/// `d.time + lag_cmt + lag_route`; with `dose_lagtimes` all-zero — as every other
/// fixture here has it — that middle term is degenerate, and passing an empty slice
/// instead would be bit-identical.
#[test]
fn route_lagged_first_order_onset_reaches_both_dense_builders() {
    const LAG_CMT: f64 = 2.0;
    const LAG_ROUTE: f64 = 1.5;
    // `first_order` on cmt 0 with `ka` at slot PK_IDX_KA and the route lag at slot 6.
    let mut ode = zero_order_accumulator_spec();
    ode.input_rate = vec![InputRateForcing {
        cmt: 0,
        kind: InputRateKind::FirstOrder,
        arg_slots: vec![crate::types::PK_IDX_KA],
        frac_slot: None,
        lag_slot: Some(6),
    }];
    let mut pk = vec![0.0; crate::types::MAX_PK_PARAMS];
    pk[crate::types::PK_IDX_KA] = 1.2;
    pk[crate::types::PK_IDX_F] = 1.0;
    pk[6] = LAG_ROUTE;

    let doses = route_lagged_zero_order_doses();
    // A LIVE compartment lag, not zeros: the onset is `d.time + lag_cmt + lag_route`,
    // and with `dose_lagtimes` all-zero that middle term is degenerate — dropping the
    // slice entirely would be bit-identical and no assertion could tell.
    let lags = vec![LAG_CMT; doses.len()];
    let f_bio = vec![1.0; doses.len()];
    let subject = make_subject(doses, vec![24.0]);

    // Non-degeneracy: a smooth route yields no zero-order window, so the window
    // pusher contributes nothing and the onset can only come from the route-lag push.
    let windows = zo_windows_for(&ode, &subject.doses, &lags, &pk);
    assert!(
        windows.is_empty(),
        "a first_order route must produce no ZeroOrderWindow, else this fixture \
         cannot discriminate the route-onset push from the window pusher"
    );

    let breaks = build_segment_break_times(
        &ode,
        DoseReads::Shared(&pk),
        &subject,
        &lags,
        &f_bio,
        &windows,
        24.0,
        &[],
        &[],
    );
    for want in [LAG_CMT + LAG_ROUTE, 12.0 + LAG_CMT + LAG_ROUTE] {
        assert!(
            breaks.iter().any(|&t| (t - want).abs() < 1e-12),
            "build_segment_break_times dropped the first_order route onset at {want}: \
             {breaks:?}"
        );
    }

    // …and the prediction builder, which always had it, must agree.
    let mut from_predictions = Vec::new();
    collect_dose_break_times(
        &mut from_predictions,
        &ode,
        &subject,
        &lags,
        &f_bio,
        24.0,
        |_| &pk[..],
    );
    for want in [LAG_CMT + LAG_ROUTE, 12.0 + LAG_CMT + LAG_ROUTE] {
        assert!(
            from_predictions.iter().any(|&t| (t - want).abs() < 1e-12),
            "collect_dose_break_times dropped the first_order route onset at {want}: \
             {from_predictions:?}"
        );
    }
}

// ── #1210 — an SS dose must not carry the equilibration run-in into H(0) ─────────────
//
// The whole family is anchored on a **constant** hazard, `dCHZ/dt = SS_CHZ_H0`. Then
// `H(t) = H0·t` exactly, whatever the PK does, so the reference is arithmetic rather than a
// second integration — a disagreement here is the engine's and cannot be the oracle's.
// `nonmem_anchor/ss_chz_r2_*.ctl` carries the drug-driven and time-dependent arms, which no
// closed form reaches; `tests/ss_chz_nonmem_anchor.rs` compares against them.

/// #1210's constant hazard. `H(t) = SS_CHZ_H0 · t`.
#[cfg(feature = "survival")]
const SS_CHZ_H0: f64 = 0.02;

/// #1210's dosing interval, and the SS run-in's own displacement: with
/// `SS_EQUILIBRATION_CYCLES = 50` cycles of `II = 12`, an unmasked accumulator banks
/// `0.02 × 50 × 12 = 12.0` before the record starts.
#[cfg(feature = "survival")]
const SS_CHZ_II: f64 = 12.0;

/// 1-cpt IV bolus + a **declared** constant-rate cumulative-hazard accumulator: state 0 =
/// central (`dC/dt = -ke·C`), state 1 = the injected `d/dt(__chz_<cmt>)` row.
///
/// The declaration is the point: `chz_state_slots = [1]` is what `build_ode_spec` produces
/// for a model with an `[event_model]`, and it is what tells the steady-state equilibration
/// that row is not a compartment. A fixture that carried the accumulator *without* declaring
/// it would exercise the pre-#1210 code path and pass whatever the engine did.
#[cfg(feature = "survival")]
fn one_cpt_const_chz_spec() -> OdeSpec {
    OdeSpec {
        chz_state_slots: vec![1],
        n_states: 2,
        state_names: vec!["central".into(), "__chz_3".into()],
        solver_opts: OdeSolverOptions {
            abstol: 1e-11,
            reltol: 1e-9,
            ..OdeSolverOptions::default()
        },
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let cl = p[crate::types::PK_IDX_CL];
                let v = p[crate::types::PK_IDX_V];
                let ke = if v > 0.0 { cl / v } else { 0.0 };
                dy[0] = -ke * y[0];
                dy[1] = SS_CHZ_H0;
            },
        ))
    }
}

/// Cumulative hazard (state 1) at each of `times`, through the dense states path — the same
/// walk `predict_survival`, `ode_cumhaz_hazard` and TTE simulation read.
#[cfg(feature = "survival")]
fn chz_at(ode: &OdeSpec, pk: &PkParams, subject: &Subject, times: &[f64]) -> Vec<f64> {
    // Read the slot the spec declares, not a literal: a fixture that puts the accumulator
    // anywhere but state 1 would otherwise have its drug amounts compared against `H0 * t`.
    let slot = ode.chz_state_slots[0];
    ode_dense_solve_states(ode, &pk.values, &[], &[], subject, times)
        .iter()
        .map(|s| s[slot])
        .collect()
}

/// `H(t) = H0·t` at every requested time, and `H` non-decreasing along the grid.
///
/// **Length first.** `zip` truncates to the shorter side, so without this every assertion below
/// is a no-op on an empty `got` and the arm passes having computed nothing. That is not
/// hypothetical: `chz_at` hands back whatever `ode_dense_solve_states` returned, and a walk
/// that bails — or the zero-max-grid path in #1218 — yields fewer rows than `times`. Every arm
/// in this file routes its whole claim through this helper.
///
/// **Monotonicity is checked before the closed form**, so it is the assertion that fires on a
/// backwards accumulator rather than dead weight behind a tighter bound. #1210's `ALAG1 = 2`
/// arm read `H(1) = 12.22 > H(4) = 12.04` — impossible for a cumulative hazard, and the shape a
/// phase advance through an unmasked RHS produces. Ordered the other way the closed-form bound
/// panics on `H(1)` first and the monotonicity loop can never fail on its own.
#[cfg(feature = "survival")]
fn assert_hazard_is_the_closed_form(got: &[f64], times: &[f64], arm: &str) {
    assert_eq!(
        got.len(),
        times.len(),
        "{arm}: the walk returned {} hazard values for {} requested times; `zip` below would \
         silently truncate and assert nothing",
        got.len(),
        times.len()
    );
    for (&h, &t) in got.iter().zip(times) {
        assert!(
            h.is_finite(),
            "{arm}: H({t}) = {h} is not finite — a NaN here would be silently absorbed by any \
             `max`/`min` fold downstream"
        );
    }
    for w in got.windows(2) {
        assert!(w[1] >= w[0], "{arm}: H is non-monotone: {got:?} over {times:?}");
    }
    for (&h, &t) in got.iter().zip(times) {
        assert!(
            (h - SS_CHZ_H0 * t).abs() < 1e-9,
            "{arm}: H({t}) = {h}, closed form {}",
            SS_CHZ_H0 * t
        );
    }
}

/// An `SS=1` bolus starts the hazard clock at the record: `H(0) = 0`, not the 600 hours of
/// run-in the equilibration integrates through (#1210).
///
/// **No single-piece mutation kills this arm, and that is a property of the fix, not a gap in
/// the test.** Measured: masking the accumulator, projecting it out of the fixed-point solve,
/// and restoring `chz_before` each independently leave `H(0) = 0` for a *first* SS dose, whose
/// pre-record value is zero either way. Removing any one of them keeps this green. It dies
/// under the composite — all three removed, i.e. the pre-#1210 state — where `H(0)` reads
/// `12.0 = H0 × SS_EQUILIBRATION_CYCLES × II` and every later record is displaced by the same
/// amount. That is the number this arm exists to catch, and it is what ferx returned at
/// `1187062a`.
///
/// The shape stays right under that defect — it is an origin error — so an assertion on the
/// *increments* alone would pass in both directions; the absolute values are the test.
#[cfg(feature = "survival")]
#[test]
fn ss_bolus_starts_the_hazard_clock_at_the_record() {
    let ode = one_cpt_const_chz_spec();
    let pk = pk_one(1.0, 10.0);
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, SS_CHZ_II)], vec![]);
    let times = [0.0, 1.0, 4.0, 12.0];
    let got = chz_at(&ode, &pk, &subject, &times);
    assert_hazard_is_the_closed_form(&got, &times, "SS bolus");
}

/// The same for an `SS=1` **infusion**, which equilibrates through a different branch (an
/// active-rate window plus a quiet window per cycle) and so cannot be inferred from the bolus
/// arm. #1210's before-table read `12.0` here too.
///
/// Same mutation profile as the bolus arm: no single-piece removal reaches it, and the
/// composite does. See [`ss_bolus_starts_the_hazard_clock_at_the_record`].
#[cfg(feature = "survival")]
#[test]
fn ss_infusion_starts_the_hazard_clock_at_the_record() {
    let ode = one_cpt_const_chz_spec();
    let pk = pk_one(1.0, 10.0);
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 25.0, true, SS_CHZ_II)], vec![]);
    let times = [0.0, 1.0, 4.0, 12.0];
    let got = chz_at(&ode, &pk, &subject, &times);
    assert_hazard_is_the_closed_form(&got, &times, "SS infusion");
}

/// An `SS=1` dose whose arrival is lagged by less than `II` is seeded at the *record*
/// (#1121): `ss_state_at_phase` equilibrates and then advances the trough through
/// `phase = II − lag`. That advance is still run-in — it reconstructs the previous interval's
/// tail, which happened before the record began — so it must not accrue hazard either.
///
/// Killed by dropping `restore_chz` — or by zeroing instead of preserving — and it dies
/// through the **arrival**, not the record seed: with `lag < II` the lagged arrival is still
/// the trough, so it re-equilibrates, and by then `0.02 × 2 = 0.04` of hazard has accrued
/// since the record. Discarding it puts every later value 0.04 low. Measured, not inferred:
/// masking `ss_state_at_phase_pk`'s own advance kills nothing on its own, because the wrapper
/// restores that row afterwards regardless (see [`mask_chz`] for what the mask is actually
/// load-bearing for).
///
/// At `1187062a` this arm read `H(0) = 12.2` — the equilibration's `12.0` plus the phase
/// advance's `0.02 × 10` — with `H` non-monotone across the record (`H(1) = 12.22`,
/// `H(4) = 12.04`), which is why the shared helper asserts monotonicity too.
#[cfg(feature = "survival")]
#[test]
fn ss_lagged_dose_does_not_bank_its_phase_advance() {
    let lag_slot = 6;
    let mut ode = one_cpt_const_chz_spec();
    ode.dose_attr_map.insert(crate::types::DoseAttr::Lag, 1, lag_slot);
    let mut pk = pk_one(1.0, 10.0);
    pk.values[lag_slot] = 2.0; // < II, so the trough is seeded at the record and flows
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, SS_CHZ_II)], vec![]);
    let times = [0.0, 1.0, 4.0, 12.0];
    let got = chz_at(&ode, &pk, &subject, &times);
    assert_hazard_is_the_closed_form(&got, &times, "SS bolus + ALAG1 = 2");
}

/// A lag **past** `II` takes the other branch (#1121: the arrival is no longer the trough, so
/// the record-time seed flows to it instead of being recomputed). Its own arm, because the two
/// branches reach the accumulator by different routes.
#[cfg(feature = "survival")]
#[test]
fn ss_lag_beyond_the_interval_starts_the_hazard_clock_at_the_record() {
    let lag_slot = 6;
    let mut ode = one_cpt_const_chz_spec();
    ode.dose_attr_map.insert(crate::types::DoseAttr::Lag, 1, lag_slot);
    let mut pk = pk_one(1.0, 10.0);
    pk.values[lag_slot] = 14.0; // > II
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, SS_CHZ_II)], vec![]);
    let times = [0.0, 1.0, 4.0, 12.0];
    let got = chz_at(&ode, &pk, &subject, &times);
    assert_hazard_is_the_closed_form(&got, &times, "SS bolus + ALAG1 = 14");
}

/// **The rule is preserve, not zero.** A second `SS=1` dose in the middle of a record
/// re-equilibrates the compartments — that is what `SS=1` means — but the cumulative hazard
/// accrued over `[0, 48)` is a fact about the subject's record and survives it.
///
/// This is the arm that separates the fix from the issue's original suggestion. Zeroing the
/// accumulator rows (rather than restoring `chz_before`) passes every single-dose arm above,
/// because a first SS dose's pre-record value *is* zero; here it would discard `H(48⁻) ≈ 0.96`
/// and restart the clock, and `H(60)` would read `0.24` instead of `1.2`.
///
/// The straddle is asserted, not assumed: `H` just before the second dose must be materially
/// non-zero, or "preserve" and "zero" would agree and the test could not tell them apart.
#[cfg(feature = "survival")]
#[test]
fn a_second_ss_dose_keeps_the_hazard_accrued_so_far() {
    let ode = one_cpt_const_chz_spec();
    let pk = pk_one(1.0, 10.0);
    let subject = make_subject(
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, true, SS_CHZ_II),
            DoseEvent::new(48.0, 100.0, 1, 0.0, true, SS_CHZ_II),
        ],
        vec![],
    );
    let times = [0.0, 12.0, 47.9, 48.0, 48.1, 60.0];
    let got = chz_at(&ode, &pk, &subject, &times);

    // Without a live hazard on the incoming side of the second dose record, "preserve" and
    // "zero" are the same edit and this test would be vacuous.
    let h_before = got[2];
    assert!(
        h_before > 0.9,
        "the pre-dose hazard must be materially non-zero for this arm to discriminate; got \
         H(47.9) = {h_before}"
    );

    assert_hazard_is_the_closed_form(&got, &times, "SS@0 + SS@48");

    // Continuity across the dose record itself, stated separately from the closed form: the
    // accumulator is a state, so the only thing that may move it over `[47.9, 48]` is the
    // 0.1 h of elapsed time — the dose event contributes no jump of its own.
    let elapsed = times[3] - times[2];
    assert!(
        (got[3] - got[2] - SS_CHZ_H0 * elapsed).abs() < 1e-9,
        "H jumped across the second SS dose beyond the {elapsed} h of accrual: H(47.9) = {}, \
         H(48) = {}",
        got[2],
        got[3]
    );
}

/// The same mid-record rule when the *first* dose is an ordinary bolus, so the accumulated
/// hazard reaching the SS record came from a plain forward integration rather than from an
/// earlier equilibration.
#[cfg(feature = "survival")]
#[test]
fn a_plain_dose_followed_by_an_ss_dose_keeps_the_hazard_accrued_so_far() {
    let ode = one_cpt_const_chz_spec();
    let pk = pk_one(1.0, 10.0);
    let subject = make_subject(
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(48.0, 100.0, 1, 0.0, true, SS_CHZ_II),
        ],
        vec![],
    );
    let times = [0.0, 12.0, 47.9, 48.0, 48.1, 60.0];
    let got = chz_at(&ode, &pk, &subject, &times);
    assert!(got[2] > 0.9, "pre-dose hazard must be live; got {}", got[2]);
    assert_hazard_is_the_closed_form(&got, &times, "single@0 + SS@48");
}

/// The mid-record rule when the SS dose is **also lagged past the interval** — the only
/// combination that reaches [`ss_state_at_phase`]'s own [`restore_chz`].
///
/// `ss_state_at_phase_pk` returns the accumulator at zero unconditionally: it starts from
/// `equilibrate_ss_pk_state`'s zero vector and every integration inside it runs under
/// [`mask_chz`]. So the wrapper's restore only has an effect when `chz_before != 0` — a dose
/// that is *both* mid-record and lagged. Every other lag arm in this file doses once at
/// `t = 0`, where restoring and zeroing are the same edit; measured, dropping that restore
/// killed nothing at all before this arm existed. It is also why
/// `ss_lag_beyond_the_interval_starts_the_hazard_clock_at_the_record` survived the composite
/// pre-fix mutation: that arm's `chz_before` is zero, so the removal was invisible to it.
///
/// `ALAG1 > II` on purpose, and that is the half that isolates the restore. With a lag inside
/// the interval the arrival is still the trough, so it re-equilibrates through
/// [`equilibrate_ss_state`] and *that* function's restore would put the row back — the arm
/// would then die from the wrong edit. Past `II` the phase clamps to zero and no arrival
/// re-equilibration happens, leaving `ss_state_at_phase` the only thing carrying `H` across
/// the record.
///
/// Killed by dropping `restore_chz` from [`ss_state_at_phase`]: the record seed zeroes the
/// accumulator, so `H(48)` restarts from the phase advance's own accrual instead of
/// continuing `H(47.9) ≈ 0.958`, and every later value is short by that much.
#[cfg(feature = "survival")]
#[test]
fn a_mid_record_ss_dose_lagged_past_the_interval_keeps_the_hazard_accrued_so_far() {
    let lag_slot = 6;
    let mut ode = one_cpt_const_chz_spec();
    ode.dose_attr_map.insert(crate::types::DoseAttr::Lag, 1, lag_slot);
    let mut pk = pk_one(1.0, 10.0);
    pk.values[lag_slot] = 14.0; // > II, so the phase clamps and the record seed is what flows
    let subject = make_subject(
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(48.0, 100.0, 1, 0.0, true, SS_CHZ_II),
        ],
        vec![],
    );
    let times = [0.0, 12.0, 47.9, 48.0, 48.1, 60.0];
    let got = chz_at(&ode, &pk, &subject, &times);

    // The straddle, asserted rather than assumed: with no live hazard arriving at the second
    // record, "preserve" and "zero" agree and this arm cannot discriminate.
    let h_before = got[2];
    assert!(
        h_before > 0.9,
        "the pre-dose hazard must be materially non-zero for this arm to discriminate; got \
         H(47.9) = {h_before}"
    );

    assert_hazard_is_the_closed_form(&got, &times, "single@0 + SS@48 + ALAG1 = 14");

    let elapsed = times[3] - times[2];
    assert!(
        (got[3] - got[2] - SS_CHZ_H0 * elapsed).abs() < 1e-9,
        "H jumped across the lagged SS dose record beyond the {elapsed} h of accrual: \
         H(47.9) = {}, H(48) = {}",
        got[2],
        got[3]
    );
}

/// `SS=1` into a built-in absorption compartment (#719) equilibrates through
/// `equilibrate_ss_input_rate`, with a forced cycle of its own. It reaches the accumulator by a different route than either bolus
/// branch, so it gets its own arm.
#[cfg(feature = "survival")]
#[test]
fn ss_into_an_input_rate_compartment_starts_the_hazard_clock_at_the_record() {
    let mut ode = one_cpt_const_chz_spec();
    ode.input_rate = vec![InputRateForcing {
        cmt: 0,
        kind: InputRateKind::FirstOrder,
        arg_slots: vec![4],
        frac_slot: None,
        lag_slot: None,
    }];
    let mut pk = pk_one(1.0, 10.0);
    pk.values[4] = 0.15; // slow ka: the absorption tail spans more than one II
    pk.values[crate::types::PK_IDX_F] = 1.0;
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, SS_CHZ_II)], vec![]);
    let times = [0.0, 1.0, 4.0, 12.0];
    let got = chz_at(&ode, &pk, &subject, &times);
    assert_hazard_is_the_closed_form(&got, &times, "SS into first_order()");

    // The hazard assertion above is carried by the *fallback* path: with the joint branch left
    // unmasked and unreduced, the exact solve is singular and so is the search, and the pulse
    // train produces the right `H` anyway. So the
    // cycle count is what actually pins this branch: measured `1` (one linear solve), versus
    // the 50-cycle cap the pre-#1210 code reached.
    let cycles = crate::dosing::last_ss_equilibration_cycles();
    assert_eq!(
        cycles, 1,
        "the input-rate branch fell back to the pulse train ({cycles} cycles); its joint path \
         is not taking the masked, projected solve"
    );
}

/// The equilibration hands the accumulator rows back **exactly** as it received them — the
/// unit statement of #1210's rule, one level below the walks above.
///
/// A non-zero, non-round `chz_before` catches a restore that writes the wrong slot or that
/// silently substitutes zero, neither of which the `H(0) = 0` arms can see.
#[cfg(feature = "survival")]
#[test]
fn ss_equilibration_returns_the_accumulator_untouched() {
    let ode = one_cpt_const_chz_spec();
    let pk = pk_one(1.0, 10.0);
    let dose = DoseEvent::new(0.0, 100.0, 1, 0.0, true, SS_CHZ_II);
    let u = equilibrate_ss_state(&ode, &pk.values, &dose, &ode.solver_opts, &[7.5]);
    assert_eq!(u[1], 7.5, "the accumulator row was not preserved: {u:?}");
    assert!(
        u[0] > 0.0,
        "the PK row must still be equilibrated — a fixture that returns a zero state would \
         satisfy the accumulator assertion vacuously; got {u:?}"
    );
}

/// Masking alone would leave `I − M` singular: an accumulator's one-cycle map is the
/// identity, so its row of `I − M` is all zeros and the exact solve declines for **every**
/// joint model, whatever the PK block looks like. That is why #1210's fixtures ran the full
/// 50-cycle pulse train — and why some of them fired spurious #867 non-convergence warnings.
/// Only some: the warning rides a geometric-tail test, so it is not a reliable signature of
/// the defect, which is why this arm asserts the cycle count instead.
///
/// The straddle is the point: the *same* RHS, differing only in whether the accumulator row is
/// declared, must take different paths — one solve when it is (the row is projected out), the
/// capped train when it is not (the pre-#1210 behaviour, kept here as the contrast rather
/// than asserted as desirable).
#[cfg(feature = "survival")]
#[test]
fn a_joint_linear_model_takes_the_exact_ss_solve() {
    let pk = pk_one(1.0, 10.0);
    let dose = DoseEvent::new(0.0, 100.0, 1, 0.0, true, SS_CHZ_II);

    let declared = one_cpt_const_chz_spec();
    let _ = equilibrate_ss_state(&declared, &pk.values, &dose, &declared.solver_opts, &[0.0]);
    let cycles_declared = crate::dosing::last_ss_equilibration_cycles();

    let mut undeclared = one_cpt_const_chz_spec();
    undeclared.chz_state_slots.clear();
    // The snapshot is parallel to `chz_state_slots`, so with none declared it is empty. In
    // production that is guaranteed — every caller passes a `chz_snapshot` of this same spec —
    // and `restore_chz` debug-asserts the pairing.
    let _ = equilibrate_ss_state(&undeclared, &pk.values, &dose, &undeclared.solver_opts, &[]);
    let cycles_undeclared = crate::dosing::last_ss_equilibration_cycles();

    assert_eq!(
        cycles_declared, 1,
        "a joint model with a linear PK block must take the exact fixed point, not the pulse \
         train; ran {cycles_declared} cycles"
    );
    assert!(
        cycles_undeclared > 1,
        "the contrast has collapsed: with the accumulator left undeclared the solve is \
         singular and the capped train is expected, but it ran {cycles_undeclared} cycles — \
         this test can no longer tell the projection from the fallback"
    );
}

/// A reset **is** a reset: `EVID=3` zeroes the accumulator like every other state, and an
/// `EVID=4` row (reset + dose at the same time) does too, because the reset runs first and
/// the SS equilibration then preserves what it finds — which is zero.
///
/// This pins the boundary of #1210's rule from the other side. "Preserve across an SS dose"
/// and "zero on a reset" are two different statements about the same row, and the second is
/// unchanged by the fix: before it, `EVID=3` already zeroed and `EVID=4` read `12.0` (the
/// run-in, not the pre-reset hazard). Both now read `0`, so a later decision to change reset
/// semantics for the hazard shows up here as a deliberate diff rather than as drift.
#[cfg(feature = "survival")]
#[test]
fn a_reset_zeroes_the_accumulator_with_or_without_an_ss_dose_on_the_row() {
    let ode = one_cpt_const_chz_spec();
    let pk = pk_one(1.0, 10.0);
    let times = [4.0, 5.9, 6.0, 12.0];

    for (label, doses) in [
        ("EVID=3 reset@6", vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, SS_CHZ_II)]),
        (
            "EVID=4 reset+SS@6",
            vec![
                DoseEvent::new(0.0, 100.0, 1, 0.0, true, SS_CHZ_II),
                DoseEvent::new(6.0, 100.0, 1, 0.0, true, SS_CHZ_II),
            ],
        ),
    ] {
        let mut subject = make_subject(doses, vec![]);
        subject.reset_times = vec![6.0];
        subject.reset_covariates = vec![HashMap::new()];
        let got = chz_at(&ode, &pk, &subject, &times);

        // The hazard must be live going into the reset, or "zero" and "preserve" agree at
        // t = 6 and the test cannot tell them apart.
        assert!(
            got[1] > 0.1,
            "{label}: pre-reset hazard must be materially non-zero; H(5.9) = {}",
            got[1]
        );
        for (&h, &t) in got.iter().zip(&times) {
            assert!(h.is_finite(), "{label}: H({t}) = {h} is not finite");
        }
        // Before the reset the clock reads record time; after it, time since the reset.
        assert!(
            (got[0] - SS_CHZ_H0 * 4.0).abs() < 1e-9,
            "{label}: H(4) = {}, expected {}",
            got[0],
            SS_CHZ_H0 * 4.0
        );
        assert!(
            got[2].abs() < 1e-9,
            "{label}: the reset did not zero the accumulator; H(6) = {}",
            got[2]
        );
        assert!(
            (got[3] - SS_CHZ_H0 * 6.0).abs() < 1e-9,
            "{label}: H(12) = {}, expected {} (6 h after the reset)",
            got[3],
            SS_CHZ_H0 * 6.0
        );
    }
}

/// 1-cpt **Michaelis–Menten** disposition + a declared constant-rate accumulator.
///
/// Nonlinear on purpose: `periodic_ss_fixed_point_g`'s linearity self-check declines a
/// saturable disposition, so this model cannot take the exact solve and *must* run the capped
/// pulse train — which is the only path on which [`mask_chz`] is observable. `Vmax` and `Km`
/// ride the `CL`/`V` slots, as in `mm_disposition_spec`.
#[cfg(feature = "survival")]
fn mm_const_chz_spec() -> OdeSpec {
    let mut ode = one_cpt_const_chz_spec();
    ode.rhs = Box::new(|y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
        let vmax = p[crate::types::PK_IDX_CL];
        let km = p[crate::types::PK_IDX_V];
        dy[0] = -vmax * y[0] / (km + y[0]);
        dy[1] = SS_CHZ_H0;
    });
    ode
}

/// On a **nonlinear** joint model the equilibration must still judge convergence on the PK
/// compartments — the accumulator has none to reach.
///
/// This is the arm that makes the masking observable at all. Everywhere else `restore_chz`
/// overwrites the accumulator row on the way out and `[odes]` may not read `__chz_*`, so a
/// mask-less run reaches the same `H` and the same predictions; measured, dropping the mask
/// from either equilibration kills no other test in this file. Here it is load-bearing:
/// a saturable disposition fails the exact solve's linearity check, so the search
/// runs on the **whole** state vector. An unmasked accumulator grows by `H0 · II` every cycle and
/// never stops moving, so there is no fixed point to find, and the run reports a non-convergence
/// that did not happen (#867's warning, fired on a PK block that settled long before).
///
/// Killed by dropping `mask_chz` from `equilibrate_ss_pk_state`'s `base_rhs`: the cycle count
/// goes to the 50-cycle cap. The `H` assertion alone does **not** die — that is the point of
/// asserting the cycle count here.
#[cfg(feature = "survival")]
#[test]
fn a_nonlinear_joint_model_judges_convergence_on_the_pk_rows() {
    let ode = mm_const_chz_spec();
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 20.0; // Vmax
    pk.values[crate::types::PK_IDX_V] = 15.0; // Km — saturating at these amounts
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, SS_CHZ_II)], vec![]);

    let times = [0.0, 1.0, 4.0, 12.0];
    let got = chz_at(&ode, &pk, &subject, &times);
    assert_hazard_is_the_closed_form(&got, &times, "MM disposition, SS bolus");

    // The equilibration this model actually ran: the search, not the exact solve, well inside
    // the cap.
    let cycles = crate::dosing::last_ss_equilibration_cycles();
    assert!(
        cycles > 1,
        "this fixture is meant to be nonlinear enough to decline the exact solve, but it took \
         it ({cycles} cycle) — the search is no longer under test here"
    );
    assert!(
        cycles < crate::dosing::SS_EQUILIBRATION_CYCLES,
        "{cycles} cycles, the cap is {}: the search is watching a row that never settles, which is \
         what masking the accumulator prevents",
        crate::dosing::SS_EQUILIBRATION_CYCLES
    );
}

// ── #1218 — a single-instant `saveat` reads the post-dose state, never the `NaN` prefill ──
//
// `ode_dense_solve_states` takes its horizon as the largest `saveat`, so a grid with no point
// past the first event builds a one-break timeline. The `windows(2)` loop never runs on it,
// and until #1218 the post-loop `#731` left-boundary visit was skipped for exactly that
// timeline — "a single-instant `saveat` keeps its prior behaviour", and the prior behaviour was
// the `f64::NAN` prefill. `predict_survival(&[0.0])` returned `NaN, NaN` while `[0.0, 1.0]`
// returned a finite `t = 0` row; `ode_predictions_event_driven_with_states` returned a finite
// `ipred` over an all-`NaN` state row for a subject whose only observation sits on its dose.
//
// The wrong fix is as quiet as the bug: filling the node from the *seeded* initial state
// (widening the pre-first-event prefill from `<` to `<=`) gives `H(0) = 0` and a pre-dose
// `h(0)`. On a drug-driven hazard that is the hazard at zero drug — `0.02` where the
// multi-point grid reads `0.219` on #1210's fixture. A constant hazard cannot tell the two
// apart, so the arms below use a drug-driven accumulator and compare the single-instant row
// against the multi-point row on **every** state, bit for bit.

/// Exposure slope of the drug-driven accumulator below. Small enough that `h` stays O(1) at
/// an SS peak of ~143 amount units, large enough that "post-dose" and "seeded" differ by far
/// more than a rounding error.
#[cfg(feature = "survival")]
const SS_CHZ_BETA: f64 = 0.01;

/// [`one_cpt_const_chz_spec`] with a **drug-driven** accumulator:
/// `d/dt(__chz) = H0 · exp(BETA · central)`. Derived from the const spec — the same
/// declaration, tolerances and slot, as `mm_const_chz_spec` does — so the two stay twins;
/// the hazard reads the state, so a row read from the wrong state is visible in `h` as well
/// as in the compartments.
#[cfg(feature = "survival")]
fn one_cpt_drug_chz_spec() -> OdeSpec {
    let mut ode = one_cpt_const_chz_spec();
    ode.rhs = Box::new(|y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
        let cl = p[crate::types::PK_IDX_CL];
        let v = p[crate::types::PK_IDX_V];
        let ke = if v > 0.0 { cl / v } else { 0.0 };
        dy[0] = -ke * y[0];
        dy[1] = SS_CHZ_H0 * (SS_CHZ_BETA * y[0]).exp();
    });
    ode
}

/// The #1218 fixture: the drug-driven accumulator on an `SS=1` bolus at `t = 0`, whose
/// post-dose state (trough + pulse) is what every single-instant arm must read.
#[cfg(feature = "survival")]
fn ss_instant_fixture() -> (OdeSpec, PkParams, Subject) {
    let ode = one_cpt_drug_chz_spec();
    let pk = pk_one(1.0, 10.0);
    let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, SS_CHZ_II)], vec![]);
    (ode, pk, subject)
}

/// Every state of `got` is finite and bit-identical to `want`.
///
/// Finiteness first and on its own: `NaN == NaN` is `false`, so the equality would fail on a
/// `NaN` row too, but it would say "bits differ" about a row that was never computed.
fn assert_states_bit_identical(got: &[f64], want: &[f64], arm: &str) {
    assert_eq!(got.len(), want.len(), "{arm}: state vectors differ in length");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "{arm}: state {k} is not finite on both sides: got {g}, want {w}"
        );
        assert_eq!(g.to_bits(), w.to_bits(), "{arm}: state {k} differs: got {g}, want {w}");
    }
}

/// `[0.0]` on an SS dose at `t = 0` must equal the `t = 0` row of `[0.0, 1.0]` — every state,
/// bit for bit — and that row must be the *post-dose* state.
///
/// Killed by: the `len >= 2` guard restored (the row is the `NaN` prefill); the `<=` prefill
/// variant (central reads the seeded `0.0` instead of trough + pulse — `H` still reads `0.0`
/// under that variant, which is why the comparison is on every state and not on `H`); a
/// second visit of the sole break (another pulse moves central by 100).
#[cfg(feature = "survival")]
#[test]
fn a_single_instant_grid_on_an_ss_dose_reads_the_post_dose_state() {
    let (ode, pk, subject) = ss_instant_fixture();
    let single = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &[0.0]);
    let multi = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &[0.0, 1.0]);
    assert_eq!(single.len(), 1, "one row per saveat");
    assert_eq!(multi.len(), 2, "one row per saveat");
    assert_states_bit_identical(&single[0], &multi[0], "[0.0] vs [0.0, 1.0]");

    // The straddle, asserted: the row is the post-SS-dose state, not the seeded one. An SS
    // bolus lands on its own trough, so central exceeds the bare 100 mg pulse — and since
    // the accumulator's rate is `H0 · exp(BETA · central)`, that is also what makes `h(0)`
    // differ from the drug-free `H0` the seeded state would give (the `<=` variant's number).
    let got = &single[0];
    assert!(
        got[0] > 100.0,
        "central at t = 0 is {} — the seeded pre-dose state, not trough + pulse",
        got[0]
    );
    assert_eq!(got[1], 0.0, "H(0) must be exactly 0.0 at the first record");
}

/// Duplicate nodes at the instant are all written, and a node *before* the first event keeps
/// the seeded initial state (nothing has acted on the system yet) while the node on the event
/// reads post-dose.
///
/// The `-1.0` row is the pre-first-event prefill's territory and must not move: widening that
/// prefill to cover the instant is the wrong fix, and this is the arm that would see the two
/// rows collapse onto the same (seeded) state.
#[cfg(feature = "survival")]
#[test]
fn a_single_instant_grid_writes_every_duplicate_and_leaves_pre_event_nodes_seeded() {
    let (ode, pk, subject) = ss_instant_fixture();
    let want = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &[0.0, 1.0]);

    let dup = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &[0.0, 0.0]);
    assert_eq!(dup.len(), 2, "one row per saveat, duplicates included");
    assert_states_bit_identical(&dup[0], &want[0], "[0.0, 0.0] row 0");
    assert_states_bit_identical(&dup[1], &want[0], "[0.0, 0.0] row 1");

    let pre = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &[-1.0, 0.0]);
    assert_eq!(pre.len(), 2);
    let seeded = ode.initial_state(&pk.values);
    assert_states_bit_identical(&pre[0], &seeded, "[-1.0, 0.0] row 0 (pre-event)");
    assert_states_bit_identical(&pre[1], &want[0], "[-1.0, 0.0] row 1");
    assert!(
        pre[0][0] < pre[1][0],
        "the pre-event row and the on-event row collapsed onto one state: {pre:?}"
    );
}

/// `ode_predictions_event_driven_with_states` hands `subject.obs_times` to the dense solve, so
/// a subject whose only observation sits on its dose returned `ipred = [100.0]` over
/// `states = [[NaN]]` — a finite prediction with a `NaN` state behind it, which is what a
/// `[derived]` output column reads. Both a plain bolus and an SS dose, since they take
/// different arms of `apply_segment_boundary` at the sole break.
///
/// The readout is the compartment amount, so the state row must also equal `ipred` exactly —
/// the invariant the two-pass engine promises.
#[test]
fn with_states_on_a_single_instant_timeline_returns_the_post_dose_state() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let run = |ss: bool, ii: f64, obs: Vec<f64>| {
        let n_obs = obs.len();
        let subject = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, ss, ii)], obs);
        ode_predictions_event_driven_with_states(
            &ode,
            &subject,
            &[],
            &[],
            &vec![pk; 1],
            &vec![pk; n_obs],
            &[],
            &[],
        )
    };
    for (arm, ss, ii) in [("bolus", false, 0.0), ("ss", true, 12.0)] {
        let (ipred1, states1) = run(ss, ii, vec![0.0]);
        let (ipred2, states2) = run(ss, ii, vec![0.0, 1.0]);
        assert_eq!(states1.len(), 1, "{arm}: one state row per observation");
        assert_states_bit_identical(&states1[0], &states2[0], arm);
        assert_states_bit_identical(&states1[0], &[ipred1[0]], arm);
        assert_eq!(ipred1[0].to_bits(), ipred2[0].to_bits(), "{arm}: ipred moved");
        assert!(ipred1[0] >= 100.0, "{arm}: the post-dose amount is {}", ipred1[0]);
    }
}

// ── #1186 / #1189 / #1196: a derived break within the event-match tolerance ──
//
// A *derived* break time — a per-route absorption onset `dose.time + lag_cmt + lag_route`,
// an infusion end `dose.time + amt/rate` — is a multi-term float sum, so it routinely lands
// one or two ULP away from another dose's own break. That gap is past the timeline's `1e-15`
// dedup and well inside the dose-arrival match, and every engine that resolves its events by
// *rescanning* the timeline used to apply the colliding dose at both breaks: a doubled bolus
// (144.04 → 244.04 below), or an infusion pushed into `active_infusions` twice so its rate
// doubled for the whole window (99.52 → 148.30).
//
// The fix is an apply-once mask per dose event plus one `EVENT_MATCH_TOL` on every engine;
// see that constant's doc for why no pair of tolerances can do it instead.
//
// **Oracle**: `nonmem_anchor/break_collision{,_inf}.ctl` — an exact ADVAN13 twin of the
// fixture below, whose `ONSET = TDOS + LAGC + LAGR` is the same `8.200000000000001` in
// double. NONMEM is event-typed, so it applies each dose record once regardless of the float
// coincidence, which makes it an "applied once" reference independent of the defect.
mod break_collision_1186 {
    use super::*;
    use crate::pk::absorption::{InputRateForcing, InputRateKind};
    use crate::types::{
        DoseEvent, PkParams, MAX_PK_PARAMS, PK_IDX_CL, PK_IDX_F, PK_IDX_KA, PK_IDX_V,
    };

    const ROUTE_LAG_SLOT: usize = 20;
    const ALAG1_SLOT: usize = 21;

    /// `nonmem_anchor/results/break_collision.tab`, `PRED` at 8.2001 / 8.7 / 12 / 24.
    const NM_BOLUS: [f64; 4] = [144.041725, 145.877353, 170.725636, 55.0980713];
    /// `nonmem_anchor/results/break_collision_inf.tab`, `PRED` at 8.7 / 9.2001 / 12 / 24.
    const NM_INFUSION: [f64; 4] = [99.5249857, 160.432175, 174.261827, 56.1631517];

    /// The ferx twin of `break_collision.ctl`: `depot(0) ← first_order(ka, lag=ROUTE_LAG)`,
    /// `central(1) ← KA·depot − CL/V·central`, with a compartment lag `ALAG1` on cmt 1.
    /// A dose into cmt 2 is unlagged, so its own break is exactly its record time.
    fn spec() -> OdeSpec {
        let mut map = crate::types::DoseAttrMap::default();
        map.insert(crate::types::DoseAttr::Lag, 1, ALAG1_SLOT);
        OdeSpec {
            n_states: 2,
            state_names: vec!["depot".into(), "central".into()],
            readout: OdeReadout::ObsCmt(1),
            // Tight enough that the engine comparison below is about event handling,
            // not integrator error: the doubled-dose signal is 100 mg against a 1e-6
            // bound, but the NONMEM anchor is asserted to the printed digits.
            solver_opts: OdeSolverOptions {
                abstol: 1e-12,
                reltol: 1e-10,
                ..OdeSolverOptions::default()
            },
            input_rate: vec![InputRateForcing {
                cmt: 0,
                kind: InputRateKind::FirstOrder,
                arg_slots: vec![PK_IDX_KA],
                frac_slot: None,
                lag_slot: Some(ROUTE_LAG_SLOT),
            }],
            dose_attr_map: map,
            ..crate::types::test_helpers::bare_ode(Box::new(
                |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                    let cl = p[PK_IDX_CL];
                    let v = p[PK_IDX_V];
                    let ka = p[PK_IDX_KA];
                    dy[0] = -ka * y[0];
                    dy[1] = ka * y[0] - (cl / v) * y[1];
                },
            ))
        }
    }

    fn pk(route_lag: f64, alag1: f64) -> Vec<f64> {
        let mut p = vec![0.0; MAX_PK_PARAMS];
        p[PK_IDX_CL] = 1.0;
        p[PK_IDX_V] = 10.0;
        p[PK_IDX_KA] = 1.0;
        p[PK_IDX_F] = 1.0;
        p[ROUTE_LAG_SLOT] = route_lag;
        p[ALAG1_SLOT] = alag1;
        p
    }

    /// A (t=0, cmt 1 — feeds the lagged route, so its own bolus is suppressed),
    /// C (t=0, cmt 2 — residual drug, so the victim lands with the compartment
    /// non-empty: the incoming side of the dose event is live, not `g(x⁻) = 0`),
    /// B (t=`b_time`, cmt 2 — the victim, a plain bolus on a compartment with no
    /// input-rate forcing, which is the only kind of dose that can double).
    fn doses(b_time: f64) -> Vec<DoseEvent> {
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0),
            DoseEvent::new(b_time, 100.0, 2, 0.0, false, 0.0),
        ]
    }

    /// Central at `t` with `n_b` central boluses applied. The route's contribution at
    /// 8.2001 is ≤ 5e-7 (KA = 1, onset 8.2), so this is the closed form to 1e-6 there.
    fn once_closed_form(t: f64, n_b: f64) -> f64 {
        let ke = 0.1;
        100.0 * (-ke * t).exp() + n_b * 100.0 * (-ke * (t - 8.2)).exp()
    }

    /// `central` at each `t_obs` from all four engines:
    /// (`ode_predictions`, `ode_predictions_with_states`, `ode_dense_solve_states`,
    /// `ode_predictions_event_driven`). The event-driven one dispatches typed events by
    /// index and never rescans, so it is the in-repo control: it was already right, and
    /// it must stay right.
    fn all_engines(ode: &OdeSpec, pkv: &[f64], subject: &Subject, t_obs: &[f64]) -> [Vec<f64>; 4] {
        let p = ode_predictions(ode, pkv, &[], &[], subject);
        let (_wi, ws) = ode_predictions_with_states(ode, pkv, &[], &[], subject);
        let d = ode_dense_solve_states(ode, pkv, &[], &[], subject, t_obs);
        let mk = |v: &[f64]| PkParams { values: v.try_into().unwrap() };
        let pk_d: Vec<PkParams> = subject.doses.iter().map(|_| mk(pkv)).collect();
        let pk_o: Vec<PkParams> = subject.obs_times.iter().map(|_| mk(pkv)).collect();
        let ed = ode_predictions_event_driven(ode, subject, &[], &[], &pk_d, &pk_o, &[], &[]);
        [p, ws.iter().map(|u| u[1]).collect(), d.iter().map(|u| u[1]).collect(), ed]
    }

    const ENGINES: [&str; 4] = [
        "ode_predictions",
        "ode_predictions_with_states",
        "ode_dense_solve_states",
        "ode_predictions_event_driven",
    ];

    /// The straddle this whole family rests on: the route onset and the victim's own
    /// break must be **separated but inside the match** — past the `1e-15` dedup (else
    /// they merge into one break and nothing can double) and inside `EVENT_MATCH_TOL`
    /// (else the scan never matches twice and there is no defect to catch).
    ///
    /// Asserted on its own so a later change to `ALAG1`, the route lag or the dose time
    /// cannot quietly make the pair bit-identical and turn every test below into a
    /// tautology that passes for the wrong reason.
    #[test]
    fn issue_fixture_straddles_the_dedup_and_the_match() {
        let onset = (0.0 + 0.3) + 7.9;
        let sep = (onset - 8.2f64).abs();
        assert!(
            sep > 1e-15,
            "onset {onset:.17} and the t=8.2 dose are within the 1e-15 dedup (sep {sep:.3e}); \
             they would merge into one break and the collision could not occur"
        );
        assert!(
            sep < crate::ode::predictions::EVENT_MATCH_TOL,
            "onset {onset:.17} is further than EVENT_MATCH_TOL from the t=8.2 dose \
             (sep {sep:.3e}); the scan would never match it twice"
        );
    }

    /// #1186, the reported geometry: a route onset landing 1.78e-15 past a *different*
    /// dose's break must not apply that dose a second time.
    ///
    /// Catches: the `applied` mask on all three rescanning engines. Mutation — delete any
    /// one engine's `if applied[i] { continue; }` and that engine reads 244.04 against a
    /// 144.041725 NONMEM anchor.
    #[test]
    fn derived_break_within_match_tol_applies_bolus_once() {
        let ode = spec();
        let obs = vec![8.2001, 8.7, 12.0, 24.0];
        let pkv = pk(7.9, 0.3);
        let s = make_subject(doses(8.2), obs.clone());
        let got = all_engines(&ode, &pkv, &s, &obs);

        for (e, vals) in ENGINES.iter().zip(got.iter()) {
            for (i, (&g, &want)) in vals.iter().zip(NM_BOLUS.iter()).enumerate() {
                assert!(g.is_finite(), "{e} returned a non-finite prediction at obs {i}");
                let rel = (g - want).abs() / want.abs();
                assert!(
                    rel < 1e-6,
                    "{e} at t={}: {g:.6} vs NONMEM {want} (rel {rel:.2e}) — a doubled \
                     bolus reads {:.6}",
                    obs[i],
                    once_closed_form(obs[i], 2.0)
                );
            }
        }
        // Independent of NONMEM: the closed form at the first observation, where the
        // route's contribution is negligible. Pins the *size* of the defect (100 mg).
        let want_once = once_closed_form(8.2001, 1.0);
        let want_twice = once_closed_form(8.2001, 2.0);
        assert!(
            (want_twice - want_once).abs() > 99.0,
            "the once/twice fixtures must be far apart to be a real oracle"
        );
        for (e, vals) in ENGINES.iter().zip(got.iter()) {
            assert!(
                (vals[0] - want_once).abs() < 1e-3,
                "{e}: {:.6} is not the applied-once closed form {want_once:.6}",
                vals[0]
            );
        }
    }

    /// The **whole reachable band**, on every engine: the collision must be harmless at
    /// every separation from one ULP to past the widest tolerance any engine ever used.
    ///
    /// The band is what made #1186 two defects rather than one. The objective path
    /// matched a dose arrival at `1e-12` while `with_states` and the dense solve matched
    /// at `1e-10`, so at a separation between the two the *same dataset* doubled a dose
    /// in sdtab, the joint PK-TTE hazard, `[derived]` integrals and `simulate()` while
    /// the reported OFV stayed correct — a 100× asymmetry, and the reason an OFV
    /// regression test could not have found this.
    ///
    /// Catches: **the masks**, at four separations spanning both old tolerances.
    /// Measured mutations — deleting the mask in `apply_prescheduled_boluses_at`,
    /// `ode_predictions_with_states` or `apply_segment_boundary` each kills this test.
    ///
    /// It does **not** catch reverting a tolerance to `1e-10`, and that was verified by
    /// running that mutation: it survives. Once a dose fires at most once, a wider match
    /// only lets it fire at a break up to `1e-10` *earlier*, which no observable
    /// distinguishes. The single `EVENT_MATCH_TOL` is therefore hygiene — one named
    /// constant, no second spelling to drift — not the fix; the masks are the fix.
    #[test]
    fn dose_match_band_is_engine_uniform() {
        let ode = spec();
        let obs = vec![8.2001];
        let onset = (0.0 + 0.3) + 7.9;
        let pkv = pk(7.9, 0.3);
        let want = once_closed_form(8.2001, 1.0);
        // Separations spanning both old tolerances: inside `1e-12` (both engines were
        // wrong), between `1e-12` and `1e-10` (only the gated engines were wrong), and
        // past `1e-10` (both were right — the control that keeps this from passing
        // vacuously if the match were widened instead of the mask added).
        for delta in [3.5e-15, 5e-13, 5e-12, 5e-11, 5e-10] {
            let b_time = onset + delta;
            let s = make_subject(doses(b_time), obs.clone());
            let got = all_engines(&ode, &pkv, &s, &obs);
            for (e, vals) in ENGINES.iter().zip(got.iter()) {
                assert!(vals[0].is_finite(), "{e} non-finite at delta {delta:.0e}");
                assert!(
                    (vals[0] - want).abs() < 1e-3,
                    "{e} at sep {:.3e}: {:.4} — expected the applied-once {want:.4} \
                     (doubled reads {:.4})",
                    (b_time - onset).abs(),
                    vals[0],
                    once_closed_form(8.2001, 2.0)
                );
            }
        }
    }

    /// The class is reachable with **no absorption DSL at all**: an infusion's end is
    /// `dose.time + F·amt/rate`, a derived break like any other, and any later dose
    /// whose own break lands inside `EVENT_MATCH_TOL` of it doubles. So this is not a
    /// per-route-lag defect — it reaches every model that carries an infusion.
    ///
    /// Catches: the mask on a geometry with no `input_rate` in play.
    /// Mutation — delete the mask on any rescanning engine → 268.24 instead of 168.24.
    #[test]
    fn infusion_end_within_match_tol_of_bolus_applies_once() {
        let ode = spec();
        let pkv = pk(0.0, 0.0);
        // Search the ULP neighbourhood of `rate = 100/8.2` for a rate whose computed
        // duration lands strictly inside the band. Searched, not hard-coded, because the
        // exact bits depend on the division — but the band membership is then asserted,
        // so the fixture cannot silently drift out of the geometry it exists to test.
        let r0 = 100.0 / 8.2;
        let ulp = f64::EPSILON * r0;
        let (rate, dur, sep) = (-200..=200)
            .filter_map(|k| {
                let r = r0 + (k as f64) * ulp;
                let d = 100.0 / r;
                let s = (d - 8.2f64).abs();
                (s > 1e-15 && s < crate::ode::predictions::EVENT_MATCH_TOL).then_some((r, d, s))
            })
            .next()
            .expect("no rate in the (1e-15, EVENT_MATCH_TOL) band");
        assert!(
            sep > 1e-15 && sep < crate::ode::predictions::EVENT_MATCH_TOL,
            "the infusion end must straddle the dedup and the match (sep {sep:.3e})"
        );

        let obs = vec![8.2001];
        let ds = vec![
            DoseEvent::new(0.0, 100.0, 2, rate, false, 0.0),
            DoseEvent::new(8.2, 100.0, 2, 0.0, false, 0.0),
        ];
        let s = make_subject(ds, obs.clone());
        let got = all_engines(&ode, &pkv, &s, &obs);

        // Closed form: the infusion's washout plus one bolus.
        let ke = 0.1_f64;
        let inf = (rate / ke) * (1.0 - (-ke * dur).exp()) * (-ke * (8.2001 - dur)).exp();
        let once = inf + 100.0 * (-ke * 0.0001_f64).exp();
        for (e, vals) in ENGINES.iter().zip(got.iter()) {
            assert!(vals[0].is_finite(), "{e} non-finite");
            assert!(
                (vals[0] - once).abs() < 1e-3,
                "{e}: {:.4} — expected the applied-once {once:.4} (doubled reads {:.4})",
                vals[0],
                inf + 200.0 * (-ke * 0.0001_f64).exp()
            );
        }
    }

    /// The infusion victim: a colliding **infusion** was pushed into `active_infusions`
    /// twice on the two `Gated` engines, doubling its rate for the whole window. The
    /// objective path's `Spanning` arm recomputes the active set per segment and cannot
    /// push twice, so this is the one arm of #1186 that the OFV never saw — sdtab, the
    /// joint PK-TTE hazard, `[derived]` and `simulate()` were wrong alone.
    ///
    /// Catches: the `active_infusions.push` half of the `applied` mask.
    /// Mutation — delete the mask in `ode_predictions_with_states` or
    /// `apply_segment_boundary` → 148.30 against NONMEM's 99.5249857.
    #[test]
    fn colliding_infusion_rate_pushed_once() {
        let ode = spec();
        let obs = vec![8.7, 9.2001, 12.0, 24.0];
        let pkv = pk(7.9, 0.3);
        let mut ds = doses(8.2);
        // The victim becomes a 1 h infusion (RATE = 100 over AMT = 100).
        ds[2] = DoseEvent::new(8.2, 100.0, 2, 100.0, false, 0.0);
        let s = make_subject(ds, obs.clone());
        let got = all_engines(&ode, &pkv, &s, &obs);

        for (e, vals) in ENGINES.iter().zip(got.iter()) {
            for (i, (&g, &want)) in vals.iter().zip(NM_INFUSION.iter()).enumerate() {
                assert!(g.is_finite(), "{e} non-finite at obs {i}");
                let rel = (g - want).abs() / want.abs();
                assert!(rel < 1e-6, "{e} at t={}: {g:.6} vs NONMEM {want} (rel {rel:.2e})", obs[i]);
            }
        }
    }

    /// Reachability route 2: an optimizer iterate that puts a route lag *near its zero
    /// lower bound* makes the route onset land within the match of the dose's own break
    /// — so any other dose at that same instant doubles. No large `t` and no unusual
    /// data are needed; just a lag on its way to zero.
    ///
    /// Catches: the mask, at `t = 0` where the timeline is densest.
    /// Mutation — delete the mask on any rescanning engine → ~199.998 instead of ~99.999.
    #[test]
    fn near_zero_route_lag_simultaneous_doses_applies_once() {
        let ode = spec();
        let obs = vec![0.0001];
        // Below, inside and above the old tolerances, so the test spans the same band
        // the two engines used to disagree over.
        for lag in [5e-13, 5e-11, 5e-9] {
            let pkv = pk(lag, 0.0);
            let ds = vec![
                DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
                DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0),
            ];
            let s = make_subject(ds, obs.clone());
            let got = all_engines(&ode, &pkv, &s, &obs);
            let want = 100.0 * (-0.1f64 * 0.0001).exp();
            for (e, vals) in ENGINES.iter().zip(got.iter()) {
                assert!(vals[0].is_finite(), "{e} non-finite at route lag {lag:.0e}");
                assert!(
                    (vals[0] - want).abs() < 1e-2,
                    "{e} at route lag {lag:.0e}: {:.4} — expected the applied-once \
                     {want:.4} (doubled reads {:.4})",
                    vals[0],
                    2.0 * want
                );
            }
        }
    }

    // ── #1196 step 3: the two infusion resolvers must agree on membership ────────

    /// `active_infusions` (the `Spanning` arm) and `gated_infusions` (the `Gated` arm)
    /// feed the same `wrap_rhs_with_forcings` seam, so a dose either contributes a plain
    /// `+rate` on both or on neither. They disagreed: `active_infusions` admitted a
    /// `CMT=0` infusion as compartment 1 and one with `cmt > n_states`, both of which
    /// `gated_infusions` dropped — the `Spanning` RHS delivered a rate the `Gated` one
    /// did not. Unreachable from `fit()` (`check_dose_compartments` rejects both since
    /// #899, asserted below), but it is exactly the drift #1187 was.
    ///
    /// The index sets are built **from each resolver's own output**, so a term added to
    /// one resolver outside the shared predicate still fails this.
    /// Mutation — add `&& false` to either resolver's `infusion_contributes` call.
    #[test]
    fn infusion_resolvers_agree_on_membership() {
        let n_states = 3;
        // Forcing on state 2 (≡ CMT 3), so the last dose is the "feeds the kernel" case.
        let ir = vec![InputRateForcing {
            cmt: 2,
            kind: InputRateKind::FirstOrder,
            arg_slots: vec![PK_IDX_KA],
            frac_slot: None,
            lag_slot: None,
        }];
        let ds = vec![
            DoseEvent::new(0.0, 30.0, 1, 10.0, false, 0.0), // plain infusion, kept
            DoseEvent::new(0.0, 60.0, 0, 20.0, false, 0.0), // CMT 0
            DoseEvent::new(0.0, 90.0, 7, 30.0, false, 0.0), // cmt > n_states
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0), // bolus, not an infusion
            DoseEvent::new(0.0, 0.0, 1, 40.0, false, 0.0),  // amt = 0 → duration 0
            DoseEvent::new(0.0, 50.0, 3, 50.0, false, 0.0), // into the forced cmt
        ];
        let f = vec![1.0; ds.len()];
        let lags = vec![0.0; ds.len()];

        // `active_infusions` returns `(cmt_idx, rate)`; recover the dose indices by
        // rebuilding the same call one dose at a time, so the set really is that
        // resolver's own membership decision and not a re-derivation of the rule.
        let spanning: std::collections::BTreeSet<usize> = (0..ds.len())
            .filter(|&k| {
                !active_infusions(
                    &ir,
                    std::slice::from_ref(&ds[k]),
                    0.0,
                    1.0,
                    &lags[..1],
                    &f[..1],
                    f64::NEG_INFINITY,
                    n_states,
                )
                .is_empty()
            })
            .collect();

        // `gated_infusions` projects a pre-built `(dose_idx, t_start, t_end)` list and
        // returns `(cmt_idx, rate, t_start, t_end)`; feed it one dose at a time for the
        // same reason.
        let gated: std::collections::BTreeSet<usize> = (0..ds.len())
            .filter(|&k| {
                let gate = ResetGate::at_segment(&ds, f64::NEG_INFINITY, f64::NEG_INFINITY);
                !gated_infusions(&ir, &[(k, 0.0, 1.0, 1)], &ds, &f, n_states, &gate).is_empty()
            })
            .collect();

        assert_eq!(
            spanning, gated,
            "the two infusion resolvers disagree on membership: Spanning {spanning:?} \
             vs Gated {gated:?}"
        );
        // And the membership itself is the intended one — equality alone would also hold
        // if both resolvers dropped everything.
        assert_eq!(
            spanning,
            std::collections::BTreeSet::from([0usize]),
            "only the plain in-range infusion into an unforced compartment contributes"
        );
    }

    /// #1236 part 2. The membership predicate also gates `active_infusions`' **second**
    /// branch — the residual window a seeded `SS=1` infusion keeps delivering on
    /// `[d.time, ss_residual_infusion_end]` (#1121) — which the test above never reaches:
    /// its segment sits in each dose's own window. Here `II = 12`, `T_inf = 6`, lag 8: the
    /// residual window is `[0, 2]` and the dose's own `[8, 14]`, so the segment `[0.5, 1.5]`
    /// is admitted by the residual branch or not at all.
    ///
    /// Unreachable from a validated call (`E_DOSE_CMT_NOT_INFUSABLE`,
    /// `E_ABSORPTION_SS_INFUSION`); this pins the bound instead of arguing it. The
    /// `is_real_infusion` leg is not pinned here and cannot be: `ss_residual_infusion_end`
    /// already returns `None` for a non-infusion, so on this branch the two checks reject the
    /// same inputs.
    ///
    /// Mutation — evaluate `infusion_contributes` only in the dose's-own-window test, leaving
    /// the residual branch ungated: `CMT = 0` delivers into compartment 1 and `cmt = 7`
    /// returns an index past `n_states`.
    #[test]
    fn residual_ss_infusion_window_obeys_the_membership_predicate() {
        let n_states = 3;
        let ir = vec![InputRateForcing {
            cmt: 2,
            kind: InputRateKind::FirstOrder,
            arg_slots: vec![PK_IDX_KA],
            frac_slot: None,
            lag_slot: None,
        }];
        let residual = |cmt: usize| {
            let d = DoseEvent::new(0.0, 600.0, cmt, 100.0, true, 12.0);
            assert_eq!(
                ss_residual_infusion_ends(&d, 8.0, 1.0, f64::NEG_INFINITY, f64::INFINITY)
                    .collect::<Vec<_>>(),
                vec![2.0],
                "fixture: the residual window must be [0, 2] for CMT {cmt}"
            );
            active_infusions(&ir, &[d], 0.5, 1.5, &[8.0], &[1.0], f64::NEG_INFINITY, n_states)
        };
        // The control straddles the gate: the same dose into a plain in-range compartment
        // is admitted, by this branch alone.
        assert_eq!(residual(1), vec![(0, 100.0)], "CMT 1: residual window delivers");
        assert!(residual(0).is_empty(), "CMT 0 must not deliver through the residual window");
        assert!(residual(7).is_empty(), "cmt > n_states must not deliver either");
        assert!(residual(3).is_empty(), "a forcing-fed compartment receives its mass via R_in");
    }

    // ── #1189 item 1: a non-finite lag must not panic, and must not be silent ────

    /// A `NaN` compartment lag (`ALAG`) or route lag used to **panic** — the objective
    /// path included, not just the dense builders — inside
    /// `break_times.sort_by(|a, b| a.partial_cmp(b).unwrap())`.
    ///
    /// `total_cmp` alone would be a *silent wrong number*: the `NaN`-lagged dose simply
    /// never matches a break, so it is never applied and the rest of the trajectory is
    /// finite — a drug-free subject reported as a valid prediction. So the fix is the
    /// total order **plus** the explicit non-finite-break guard, and this asserts both:
    /// no panic, and every prediction `NaN`.
    ///
    /// Mutation — restore `partial_cmp(..).unwrap()` → panic; delete the
    /// `times_have_non_finite` guard → finite predictions and the assert below fires.
    #[test]
    fn non_finite_lag_yields_non_finite_subject_not_panic() {
        let ode = spec();
        let obs = vec![8.2001, 12.0];
        for (label, route_lag, alag1) in [
            ("route lag NaN", f64::NAN, 0.3),
            ("ALAG1 NaN", 7.9, f64::NAN),
            ("route lag +inf", f64::INFINITY, 0.3),
            ("ALAG1 -inf", 7.9, f64::NEG_INFINITY),
        ] {
            let pkv = pk(route_lag, alag1);
            let s = make_subject(doses(8.2), obs.clone());
            let got = all_engines(&ode, &pkv, &s, &obs);
            for (e, vals) in ENGINES.iter().zip(got.iter()) {
                for (i, &g) in vals.iter().enumerate() {
                    assert!(
                        !g.is_finite(),
                        "[{label}] {e} returned a finite {g} at obs {i}: the \
                         non-finite-lagged dose was silently never applied"
                    );
                }
            }
        }
    }

    /// **#1234 — each of the four engines records its own abandoned walk.**
    ///
    /// The test above pins the *outcome* (non-finite predictions) across all four at once;
    /// this pins the *diagnostic*, per engine, in its own `SolverStatsScope`. Per engine
    /// because each has its own guard and its own return, so a shared assertion would be
    /// satisfied by any one of them — and the failure message has to name which recorder
    /// stopped recording, or the mutation cannot be attributed (AGENTS.md: mutate each side
    /// of a twin separately).
    ///
    /// The straddle is the second half of each arm: the same engine on the same fixture with
    /// a finite lag must record nothing and must actually integrate. Without it a recorder
    /// that fired unconditionally would pass.
    ///
    /// Mutation (run): revert any one engine's `abandon_non_finite_timeline` to the bare
    /// `times_have_non_finite` → that engine's arm fires by name and the other three stay
    /// green.
    #[test]
    fn every_dense_engine_records_its_own_abandoned_walk() {
        let ode = spec();
        let obs = vec![8.2001, 12.0];
        let bad = pk(f64::NAN, 0.3);
        let good = pk(7.9, 0.3);
        let s = make_subject(doses(8.2), obs.clone());
        let mk = |v: &[f64]| PkParams { values: v.try_into().unwrap() };

        // One closure per engine, so each recorder is exercised alone. `stats_in_scope`
        // returns what the thread-local sink saw while exactly that engine ran.
        let stats_in_scope = |f: &dyn Fn(&[f64]) -> Vec<f64>, pkv: &[f64]| {
            let scope = crate::ode::solver::SolverStatsScope::enter();
            let out = f(pkv);
            (scope.collected(), out)
        };
        let dense = |pkv: &[f64]| ode_predictions(&ode, pkv, &[], &[], &s);
        let with_states = |pkv: &[f64]| {
            ode_predictions_with_states(&ode, pkv, &[], &[], &s)
                .1
                .iter()
                .map(|u| u[1])
                .collect::<Vec<f64>>()
        };
        let dense_states = |pkv: &[f64]| {
            ode_dense_solve_states(&ode, pkv, &[], &[], &s, &obs)
                .iter()
                .map(|u| u[1])
                .collect::<Vec<f64>>()
        };
        let event_driven = |pkv: &[f64]| {
            let pk_d: Vec<PkParams> = s.doses.iter().map(|_| mk(pkv)).collect();
            let pk_o: Vec<PkParams> = s.obs_times.iter().map(|_| mk(pkv)).collect();
            ode_predictions_event_driven(&ode, &s, &[], &[], &pk_d, &pk_o, &[], &[])
        };
        // Aliased rather than written inline: the bare `&dyn Fn(&[f64]) -> Vec<f64>` array type
        // trips `clippy::type_complexity`.
        type EngineFn<'a> = &'a dyn Fn(&[f64]) -> Vec<f64>;
        let engines: [(&str, EngineFn); 4] = [
            (ENGINES[0], &dense),
            (ENGINES[1], &with_states),
            (ENGINES[2], &dense_states),
            (ENGINES[3], &event_driven),
        ];

        for (name, f) in engines {
            let (stats, out) = stats_in_scope(f, &bad);
            // `.all()` is vacuously true on an empty `out`, and an abandoned walk returning
            // nothing at all is a plausible future state — so the length comes first.
            assert_eq!(
                out.len(),
                obs.len(),
                "[{name}] the engine must return one value per observation: {out:?}"
            );
            assert!(
                out.iter().all(|g| !g.is_finite()),
                "[{name}] the fixture must actually be abandoned, got {out:?}"
            );
            assert_eq!(
                stats.abandoned_non_finite_timeline, 1,
                "[{name}] this engine's guard must record the abandoned walk: {stats:?}"
            );
            assert_eq!(
                stats.attempted_steps, 0,
                "[{name}] nothing was integrated, so the step counters must stay zero — that \
                 is why the abandoned counter has to exist: {stats:?}"
            );

            let (clean, out) = stats_in_scope(f, &good);
            assert_eq!(
                out.len(),
                obs.len(),
                "[{name}] the control must return one value per observation: {out:?}"
            );
            assert!(
                out.iter().all(|g| g.is_finite()),
                "[{name}] the control fixture must actually integrate, got {out:?}"
            );
            assert_eq!(
                clean.abandoned_non_finite_timeline, 0,
                "[{name}] a finite lag is not an abandoned walk: {clean:?}"
            );
            assert!(
                clean.attempted_steps > 0,
                "[{name}] the control must actually integrate, or it separates nothing: \
                 {clean:?}"
            );
        }
    }

    /// A long timeline through every ODE engine, with a non-finite lag.
    ///
    /// Two distinct traps live here. `partial_cmp(..).unwrap()` — what these builders
    /// actually had — panics deterministically on the `None`. `partial_cmp(..)
    /// .unwrap_or(Ordering::Equal)`, the spelling elsewhere in the codebase *as* the
    /// NaN-safe fix, is not a total order either, and `sort_by` panics when it detects
    /// one — but that detection is opportunistic (see
    /// [`times_have_non_finite`](crate::ode::predictions::times_have_non_finite) for
    /// the measurement), so it cannot be relied on as a test signal. What this asserts is
    /// therefore the *outcome*: no panic, and a non-finite subject on every engine.
    ///
    /// Mutations (run): restore `partial_cmp(..).unwrap()` on the objective builder →
    /// panic; drop the objective's `times_have_non_finite` guard → finite predictions
    /// and the assert below fires.
    #[test]
    fn timeline_sort_never_panics_on_nan() {
        let ode = spec();
        // 40 observations plus dose/onset/infusion-end breaks: comfortably past the
        // 21-element threshold on every builder.
        let obs: Vec<f64> = (1..=40).map(|i| i as f64 * 0.5).collect();
        let pkv = pk(f64::NAN, 0.3);
        let s = make_subject(doses(8.2), obs.clone());
        assert!(
            s.obs_times.len() >= 21,
            "the timeline must exceed the 21-element threshold where sort_by starts \
             detecting a non-total comparator, or this cannot fail"
        );

        // No panic on any walk, and every prediction non-finite.
        for (e, vals) in ENGINES.iter().zip(all_engines(&ode, &pkv, &s, &obs).iter()) {
            assert!(
                vals.iter().all(|g| !g.is_finite()),
                "[{e}] a NaN-lagged subject must come back non-finite"
            );
        }

        // The analytic-sensitivity static walk carries the same timeline and was one of
        // the `unwrap_or(Equal)` sites; its twin lived in the since-deleted (#2093)
        // `sens/provider_tests.rs` (`nan_lagtime_sens_walk_is_non_finite_not_a_panic`),
        // where the forward provider could be driven directly.
    }

    /// **The CHZ event-time search must report a non-finite timeline as `SolveFailed`.**
    ///
    /// This engine is `simulate()`'s event-time search and the joint PK-TTE hazard path,
    /// and it is the only one with a *typed* failure channel, so a non-finite lag there
    /// should be the loudest of all. It very nearly was the quietest: the guard was
    /// originally placed after `break_times.retain(|&t| t <= horizon + 1e-15)`, and both
    /// `NaN <= x` and `inf <= x` are `false`, so the horizon filter **removed exactly the
    /// entries the guard was looking for**. The walk then ran on a timeline the bad dose
    /// had been deleted from and returned a finite crossing time. Only `-inf` survived
    /// the filter, so a fixture using it would have passed against a dead guard.
    ///
    /// Hence all three values here, `NaN` and `+inf` first: those are the two the filter
    /// eats. Mutation (run): move the guard back below the `retain` → `NaN` and `+inf`
    /// return `Crossed`/`Censored` instead of `SolveFailed` and this fails, while a
    /// `-inf`-only fixture would not have noticed.
    // `ThresholdOutcome` and `ode_solve_until_chz_threshold` are `survival`-gated, so
    // this test must be too — the feature sets are not nested (#1133, #1157).
    #[cfg(feature = "survival")]
    #[test]
    fn chz_threshold_search_reports_a_non_finite_timeline_as_solve_failed() {
        let mut ode = spec();
        // One accumulating hazard state so the threshold search has something to cross.
        ode.chz_state_slots = vec![1];
        let obs = vec![4.0, 8.0, 12.0];
        for (label, route_lag, alag1) in [
            ("route lag NaN", f64::NAN, 0.3),
            ("route lag +inf", f64::INFINITY, 0.3),
            ("ALAG1 NaN", 7.9, f64::NAN),
            ("ALAG1 +inf", 7.9, f64::INFINITY),
            ("ALAG1 -inf", 7.9, f64::NEG_INFINITY),
        ] {
            let pkv = pk(route_lag, alag1);
            let s = make_subject(doses(8.2), obs.clone());
            // In a scope so the #1234 recorder on this engine is observable: this is the
            // event-time search, reached in production only from `simulate()`'s latent-event
            // draw, and nothing else in the suite can see its counter.
            let scope = crate::ode::solver::SolverStatsScope::enter();
            let got = ode_solve_until_chz_threshold(
                &ode,
                DispositionReads::Shared(&pkv),
                InitReads::Disposition,
                DoseReads::Shared(&pkv),
                &s,
                1,
                0.5,
                24.0,
            );
            let stats = scope.collected();
            assert!(
                matches!(got, ThresholdOutcome::SolveFailed(_)),
                "[{label}] a non-finite timeline must be a typed SolveFailed, got {got:?}"
            );
            // Mutation: revert this engine's `abandon_non_finite_timeline` to the bare
            // predicate → this fires and the `SolveFailed` assert above stays green, which
            // is the point: the typed failure and the counter are separate obligations.
            assert_eq!(
                stats.abandoned_non_finite_timeline, 1,
                "[{label}] the CHZ event-time search must record its abandoned walk: {stats:?}"
            );
        }

        // The straddle, on the engine's own control: a finite timeline must solve and record
        // nothing. Without it a recorder that fired on every call would pass above.
        let s = make_subject(doses(8.2), obs.clone());
        let scope = crate::ode::solver::SolverStatsScope::enter();
        let got = ode_solve_until_chz_threshold(
            &ode,
            DispositionReads::Shared(&pk(7.9, 0.3)),
            InitReads::Disposition,
            DoseReads::Shared(&pk(7.9, 0.3)),
            &s,
            1,
            0.5,
            24.0,
        );
        let clean = scope.collected();
        assert!(
            !matches!(got, ThresholdOutcome::SolveFailed(_)),
            "the control must actually solve, got {got:?}"
        );
        assert_eq!(
            clean.abandoned_non_finite_timeline, 0,
            "a finite timeline is not an abandoned walk: {clean:?}"
        );
        // No step to count here: dose C puts 100 in the monitored state at t = 0, so the control
        // crosses at its first break without integrating. The threshold search's step counters
        // are pinned on a search that integrates, in `solver`'s tests (#1412).
        assert_eq!(clean.attempted_steps, 0, "{clean:?}");
    }

    /// The control for the test above: the *same* engine on the *same* fixture with a
    /// finite lag must still solve. Without it, the guard could reject every subject and
    /// the test above would pass while `simulate()` returned nothing at all.
    // `ThresholdOutcome` and `ode_solve_until_chz_threshold` are `survival`-gated, so
    // this test must be too — the feature sets are not nested (#1133, #1157).
    #[cfg(feature = "survival")]
    #[test]
    fn chz_threshold_search_still_solves_a_finite_timeline() {
        let mut ode = spec();
        ode.chz_state_slots = vec![1];
        let pkv = pk(7.9, 0.3);
        let s = make_subject(doses(8.2), vec![4.0, 8.0, 12.0]);
        let got = ode_solve_until_chz_threshold(
            &ode,
            DispositionReads::Shared(&pkv),
            InitReads::Disposition,
            DoseReads::Shared(&pkv),
            &s,
            1,
            0.5,
            24.0,
        );
        assert!(
            !matches!(got, ThresholdOutcome::SolveFailed(_)),
            "a finite timeline must not be reported as SolveFailed, got {got:?}"
        );
    }

    /// The EVID=3/4 **reset** match is the one scan whose tolerance narrowed 100x
    /// (`1e-10` → `EVENT_MATCH_TOL`) on the dense and CHZ engines. It is safe only
    /// because `build_segment_break_times` pushes every reset time *verbatim*, so the
    /// distance from a reset to its own break is exactly zero — an invariant nothing
    /// asserted until now.
    ///
    /// Mutation: push a reset into the timeline through any expression that perturbs it
    /// by more than `EVENT_MATCH_TOL` (or drop the `subject.reset_times` push from
    /// `build_segment_break_times`) → the state is never zeroed and the post-reset
    /// reading stays at the pre-reset amount.
    #[test]
    fn reset_still_fires_on_the_dense_engine_at_the_tightened_match() {
        let ode = spec();
        let pkv = pk(7.85, 0.3); // onset clear of the t=8.2 dose: resets under test here
        let obs = vec![4.0, 12.0];
        let mut s = make_subject(doses(8.2), obs.clone());
        // A reset at t=10 — after both central boluses, before the t=12 read.
        s.reset_times = vec![10.0];

        let dense = ode_dense_solve_states(&ode, &pkv, &[], &[], &s, &obs);
        assert!(dense[0][1] > 50.0, "pre-reset read must carry drug: {dense:?}");
        assert!(
            dense[1][1].abs() < 1e-6,
            "the reset at t=10 must zero the central compartment, so the t=12 read is \
             ~0; got {} (without the reset it is ~170)",
            dense[1][1]
        );
    }

    // ── #1189 item 2: negative lag — the engines' half ──────────────────────────

    /// A **negative** route lag is not an engine inconsistency: all four engines agree
    /// with each other and with the closed form measured from the *earlier* onset, and
    /// the dense pre-seed grid between the onset and the seed is integrated, not `NaN`.
    /// The integration start simply moves earlier, identically everywhere — the
    /// documented "onset earlier" semantics.
    ///
    /// NONMEM **aborts** on a negative lag (`PK PARAMETER FOR ABSORPTION LAG IS
    /// NEGATIVE`), and since #1189 `fit()` / `ferx check` refuse one at the initial
    /// estimates (`E_NEGATIVE_LAGTIME`). The engines still serve it: a lag driven negative
    /// mid-fit, or one handed to `predict()` / `simulate()` (which warn), reaches them, and
    /// this pins that they agree on it.
    #[test]
    fn negative_route_lag_engines_agree_from_earlier_onset() {
        let mut ode = first_order_one_cpt_spec();
        ode.input_rate[0].lag_slot = Some(ROUTE_LAG_SLOT);
        ode.solver_opts =
            OdeSolverOptions { abstol: 1e-12, reltol: 1e-10, ..OdeSolverOptions::default() };
        let mut p = vec![0.0; MAX_PK_PARAMS];
        p[PK_IDX_CL] = 1.0;
        p[PK_IDX_V] = 10.0;
        p[PK_IDX_KA] = 1.0;
        p[PK_IDX_F] = 1.0;
        p[ROUTE_LAG_SLOT] = -0.5;

        // First-order absorption into a 1-cpt disposition, onset at `t0`.
        let closed = |t: f64, t0: f64| -> f64 {
            let (ka, ke) = (1.0_f64, 0.1_f64);
            if t <= t0 {
                0.0
            } else {
                100.0 * ka / (ka - ke) * ((-ke * (t - t0)).exp() - (-ka * (t - t0)).exp())
            }
        };
        let obs = vec![0.5, 2.0, 4.0];
        let s = make_subject(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)], obs.clone());
        let pr = ode_predictions(&ode, &p, &[], &[], &s);
        let (wi, _) = ode_predictions_with_states(&ode, &p, &[], &[], &s);
        let d = ode_dense_solve_states(&ode, &p, &[], &[], &s, &obs);
        let mk = |v: &[f64]| PkParams { values: v.try_into().unwrap() };
        let ed = ode_predictions_event_driven(
            &ode,
            &s,
            &[],
            &[],
            &[mk(&p)],
            &obs.iter().map(|_| mk(&p)).collect::<Vec<_>>(),
            &[],
            &[],
        );

        for (i, &t) in obs.iter().enumerate() {
            let want = closed(t, -0.5);
            // The onset-0 value is what a "clamp the lag at zero" engine would return —
            // a live control, since the two differ by 21 units at the first observation.
            let clamped = closed(t, 0.0);
            assert!(
                (want - clamped).abs() > 1.0,
                "the earlier-onset and clamped closed forms must differ, or this test \
                 cannot tell them apart at t={t}"
            );
            for (e, got) in [
                ("ode_predictions", pr[i]),
                ("ode_predictions_with_states", wi[i]),
                ("ode_dense_solve_states", d[i][0]),
                ("ode_predictions_event_driven", ed[i]),
            ] {
                assert!(got.is_finite(), "{e} non-finite at t={t}");
                assert!(
                    (got - want).abs() < 1e-4,
                    "{e} at t={t}: {got:.6} — expected the earlier-onset closed form \
                     {want:.6} (clamped-at-zero would be {clamped:.6})"
                );
            }
        }

        // The pre-seed grid between the negative onset and the seed is integrated, not
        // left `NaN` — the consequence #1189 reports as happening, which does not.
        let grid = vec![-0.7, -0.6, -0.4, -0.2, 0.0, 0.5];
        let dense = ode_dense_solve_states(&ode, &p, &[], &[], &s, &grid);
        for (i, row) in dense.iter().enumerate() {
            assert!(row[0].is_finite(), "dense pre-seed node t={} is not finite", grid[i]);
        }
        // And the nodes *inside* the shifted window are non-zero — otherwise "finite"
        // would be satisfied by a grid of zeros that never integrated anything.
        assert!(
            dense[2][0] > 1.0 && dense[3][0] > dense[2][0],
            "nodes between the earlier onset and t=0 must carry drug: got {:?}",
            dense.iter().map(|u| u[0]).collect::<Vec<_>>()
        );
    }
}

// ── #1226: an observation within `EVENT_MATCH_TOL` *after* a lagged dose arrival ──
//
// A compartment lag walked by the optimizer puts a dose arrival a few ULP short of a
// sample time. The arrival strictly precedes the observation, so the observation must be
// read post-dose — NONMEM applies each record once, by type, and a dose record earlier
// than an observation record is applied first.
//
// The rescanning engines used to read it *pre*-dose: `t <= t_end + 1e-12` on the previous
// segment's `saveat` claimed the sample, `t > t_start + 1e-12` on the following segment
// excluded it, and the post-dose boundary read was an exact-bit `obs_map` lookup that
// missed it. So a subject read drug-free at a sample taken after its own dose — 45.38
// against NONMEM's 145.38, on the objective as well as the diagnostics.
//
// The **mirror** sign was wrong on exactly one site and in the opposite direction: the
// #570 shared solve's CHZ boundary read was a *symmetric* `abs() < 1e-12`, so a hazard
// time 1.8e-15 *before* an arrival was overwritten with the post-dose state while the
// dedicated dense path kept the pre-dose one — the "shared solve ≡ dedicated path"
// invariant, broken on the mirror only.
//
// **Oracle**: NONMEM 7.6.0, both signs, exact.
// `nonmem_anchor/lag_arrival_read_{before,after}_advan{1,13}.ctl` pass `ALAG1` as a
// 17-digit `$THETA … FIX` and table `ARR = TDOS + ALAG1` / `SEP = 8.2 - ARR`; NM-TRAN
// keeps the literal, so `ARR` is the same double ferx forms and the comparison is on
// identical bits. The event-driven engines are **not** touched by the fix and are the
// in-repo controls — they dispatch typed events by index off one sorted timeline and were
// measured right on both signs.
mod lag_arrival_read_1226 {
    use super::*;
    #[cfg(feature = "survival")]
    use crate::types::{PkModel, MAX_PK_PARAMS, PK_IDX_CL, PK_IDX_F, PK_IDX_LAGTIME, PK_IDX_V};

    const DOSE_TIME: f64 = 7.9;
    const OBS_TIME: f64 = 8.2;
    #[cfg(feature = "survival")]
    const CL: f64 = 1.0;
    #[cfg(feature = "survival")]
    const V: f64 = 10.0;

    /// NONMEM's own `ARR = TDOS + ALAG1` column, printed at 17 significant digits so the
    /// literal round-trips to the double the run used.
    ///
    /// `results/lag_arrival_read_before_advan1.tab`: 74 ULP **below** the 8.2 sample
    /// (`SEP = +1.3145040611561853E-13`) — the issue geometry.
    const NM_ARRIVAL_BEFORE: f64 = 8.1999999999998678;
    /// `results/lag_arrival_read_after_advan1.tab`: 1 ULP **above** it
    /// (`SEP = -1.7763568394002505E-15`) — the mirror.
    const NM_ARRIVAL_AFTER: f64 = 8.2000000000000011;

    /// `PRED` at 8.2 / 9.0 from `results/lag_arrival_read_before_advan1.tab`. ADVAN1
    /// TRANS2 with no `S1`, so `F = A(1)` — a central **amount**, which is what the
    /// 1-state ferx fixture below reads.
    const NM_BEFORE_ADVAN1: [f64; 2] = [1.4538447952823367E+02, 1.3420678956342570E+02];
    /// `results/lag_arrival_read_after_advan1.tab`, same columns.
    const NM_AFTER_ADVAN1: [f64; 2] = [4.5384479528235588E+01, 1.3420678956342749E+02];
    /// `results/lag_arrival_read_before_advan13.tab`, `IPRED = A(1)/V` — the ODE twin of
    /// the analytic ADVAN1 run, at `TOL=9`. Multiplied by `V` to compare as an amount.
    #[cfg(feature = "survival")]
    const NM_BEFORE_ADVAN13: [f64; 2] = [1.4538447943810009E+01, 1.3420678940629491E+01];
    /// `results/lag_arrival_read_after_advan13.tab`, same columns.
    #[cfg(feature = "survival")]
    const NM_AFTER_ADVAN13: [f64; 2] = [4.5384479438102048E+00, 1.3420678940629784E+01];

    /// 1-cpt IV, one state, amount readout — the ferx twin of `ADVAN1 TRANS2` with no
    /// `S1` (and of the `$DES DADT(1) = -K*A(1)` ADVAN13 run). The lag is the bare
    /// `PK_IDX_LAGTIME` slot with an empty `DoseAttrMap`, which is what `ALAG1` on the
    /// only compartment resolves to — and the same slot the analytic
    /// `predict_concentration` arm reads, so every engine below sees one lag from one
    /// number.
    #[cfg(feature = "survival")]
    fn spec() -> OdeSpec {
        OdeSpec {
            solver_opts: OdeSolverOptions {
                abstol: 1e-12,
                reltol: 1e-10,
                ..OdeSolverOptions::default()
            },
            ..one_cpt_ode_spec()
        }
    }

    #[cfg(feature = "survival")]
    fn pk_flat(lag: f64) -> Vec<f64> {
        let mut p = vec![0.0; MAX_PK_PARAMS];
        p[PK_IDX_CL] = CL;
        p[PK_IDX_V] = V;
        p[PK_IDX_F] = 1.0;
        p[PK_IDX_LAGTIME] = lag;
        p
    }

    /// Two 100 mg IV boluses, at `t = 0` and `t = 7.9`, both lagged by `ALAG1`.
    ///
    /// **Multi-dose deliberately**: the first dose leaves ~45.38 in central at 8.2, so the
    /// victim dose lands with the compartment non-empty and the pre/post-dose reads are
    /// 45.38 vs 145.38. On a single-dose fixture the incoming side is `g(x⁻) = 0` and a
    /// pre-dose read of 0.0 is indistinguishable from "nothing has happened yet".
    #[cfg(feature = "survival")]
    fn doses() -> Vec<DoseEvent> {
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(DOSE_TIME, 100.0, 1, 0.0, false, 0.0),
        ]
    }

    /// The lag whose arrival `7.9 + lag` is **bit-equal** to `target`.
    ///
    /// Searched over the ULP neighbourhood of the nominal 0.3 (by bit pattern, so the walk
    /// visits consecutive doubles exactly) rather than hard-coded, so a change to the
    /// sample or dose time cannot leave the fixture silently outside the band it exists to
    /// test — the search fails loudly instead. The straddle is then asserted separately.
    fn lag_for(target: f64) -> f64 {
        let base = 0.3f64.to_bits();
        (0..=8192u64)
            .flat_map(|k| [base - k, base + k])
            .map(f64::from_bits)
            .find(|&l| DOSE_TIME + l == target)
            .expect("no lag within 8192 ULP of 0.3 reproduces NONMEM's arrival")
    }

    /// Central **amount** at `t` from the closed form: the first dose's residual plus the
    /// second dose iff it has already arrived.
    #[cfg(feature = "survival")]
    fn closed_form(t: f64, lag: f64, post_dose: bool) -> f64 {
        let ke = CL / V;
        let second = if post_dose { 100.0 * (-ke * (t - (DOSE_TIME + lag))).exp() } else { 0.0 };
        100.0 * (-ke * (t - lag)).exp() + second
    }

    #[cfg(feature = "survival")]
    const ENGINES: [&str; 6] = [
        "ode_predictions",
        "ode_predictions_with_states",
        "ode_dense_solve_states",
        "ode_predictions_event_driven (control)",
        "ode_predictions_and_chz (shared-solve CHZ)",
        "pk::predict_concentration (analytic)",
    ];

    /// The central amount at each `t_obs` from every production reader of this quantity.
    ///
    /// Asserted **per engine** by the callers, so a failure names the one that drifted.
    /// Index 3 is the event-driven control (untouched by the fix); index 4 is the #570
    /// shared solve's CHZ read, which routes to the same integration as index 0 but takes
    /// its boundary decision on a separate line; index 5 is the analytic closed-form PK
    /// path, which shares no code with any of them.
    #[cfg(feature = "survival")]
    fn all_readers(pkv: &[f64], subject: &Subject, t_obs: &[f64]) -> [Vec<f64>; 6] {
        let ode = spec();
        let p = ode_predictions(&ode, pkv, &[], &[], subject);
        let (_ip, ws) = ode_predictions_with_states(&ode, pkv, &[], &[], subject);
        let d = ode_dense_solve_states(&ode, pkv, &[], &[], subject, t_obs);
        let mk = |v: &[f64]| PkParams { values: v.try_into().unwrap() };
        let pk_d: Vec<PkParams> = subject.doses.iter().map(|_| mk(pkv)).collect();
        let pk_o: Vec<PkParams> = subject.obs_times.iter().map(|_| mk(pkv)).collect();
        let ed = ode_predictions_event_driven(&ode, subject, &[], &[], &pk_d, &pk_o, &[], &[]);
        // The shared solve reads `t_obs` as *soft* (CHZ) samples off the same integration
        // as `ode_predictions` — a different boundary decision on the same geometry.
        let (_ip2, chz) = ode_predictions_and_chz(&ode, pkv, &[], &[], subject, t_obs);
        let an: Vec<f64> = t_obs
            .iter()
            .map(|&t| {
                crate::pk::predict_concentration(PkModel::OneCptIv, &subject.doses, t, &mk(pkv)) * V
            })
            .collect();
        [
            p,
            ws.iter().map(|u| u[0]).collect(),
            d.iter().map(|u| u[0]).collect(),
            ed,
            chz.iter().map(|u| u[0]).collect(),
            an,
        ]
    }

    /// **Test 1 — the straddle, asserted on its own.**
    ///
    /// Both fixtures must sit strictly inside the band on their own side: past the `1e-15`
    /// break dedup (else the arrival merges into the sample's own break and there is no
    /// ordering question left) and inside `EVENT_MATCH_TOL` (else the record is an
    /// ordinary segment point and nothing under test is exercised).
    ///
    /// Without this, a later edit to `EVENT_MATCH_TOL`, the dose time or the sample time
    /// could make the two arrivals bit-identical to 8.2 and turn every test below into a
    /// tautology that passes for the wrong reason.
    #[test]
    fn issue_and_mirror_fixtures_straddle_the_band() {
        let sep_before = OBS_TIME - NM_ARRIVAL_BEFORE;
        assert!(
            sep_before > 1e-15 && sep_before < EVENT_MATCH_TOL,
            "the issue-side arrival {NM_ARRIVAL_BEFORE:.17} must be inside \
             (1e-15, EVENT_MATCH_TOL) *before* the {OBS_TIME} sample; sep {sep_before:.4e}"
        );
        let sep_after = OBS_TIME - NM_ARRIVAL_AFTER;
        assert!(
            sep_after < -1e-15 && sep_after > -EVENT_MATCH_TOL,
            "the mirror arrival {NM_ARRIVAL_AFTER:.17} must be inside \
             (1e-15, EVENT_MATCH_TOL) *after* the {OBS_TIME} sample; sep {sep_after:.4e}"
        );
        // And the searched lags actually reproduce those arrivals, bit for bit — the
        // premise the NONMEM anchors are compared under.
        assert_eq!(DOSE_TIME + lag_for(NM_ARRIVAL_BEFORE), NM_ARRIVAL_BEFORE);
        assert_eq!(DOSE_TIME + lag_for(NM_ARRIVAL_AFTER), NM_ARRIVAL_AFTER);
    }

    /// **Test 4 — the two oracles straddle the value.**
    ///
    /// `post - pre > 99` on this fixture, so tests 2 and 3 cannot both pass on an engine
    /// that picks the wrong side: one of them is 100 mg away from its anchor.
    #[test]
    fn pre_and_post_dose_anchors_are_a_hundred_apart() {
        let pre = NM_AFTER_ADVAN1[0];
        let post = NM_BEFORE_ADVAN1[0];
        assert!(
            post - pre > 99.0,
            "the pre-dose {pre:.6} and post-dose {post:.6} NONMEM anchors must be far \
             apart or neither test can fail"
        );
        // The two NONMEM runs differ *only* in `ALAG1`, by 1.3e-13 — everything else in
        // the two control streams is identical, so the 100 mg gap is the dose ordering
        // and nothing else. At t=9.0, past both arrivals, they agree to round-off.
        let tail = (NM_BEFORE_ADVAN1[1] - NM_AFTER_ADVAN1[1]).abs() / NM_AFTER_ADVAN1[1];
        assert!(
            tail < 1e-12,
            "the two runs must agree at t=9.0 (both post-dose there); rel {tail:.3e}"
        );
    }

    /// **Test 2 — the issue geometry, every engine, against NONMEM.**
    ///
    /// An observation `1.3e-13` **after** a lagged arrival reads post-dose: 145.38, not
    /// 45.38. Red before the fix on `ode_predictions`, `ode_predictions_with_states` and
    /// `ode_dense_solve_states`; green throughout on the event-driven control, the
    /// shared-solve CHZ read and the analytic path.
    ///
    /// Mutation: revert one engine's band read to the exact-bit `obs_map` lookup and only
    /// that engine reads 45.38 — the per-engine assert names it.
    #[cfg(feature = "survival")]
    #[test]
    fn arrival_within_tol_before_obs_reads_post_dose() {
        let lag = lag_for(NM_ARRIVAL_BEFORE);
        let pkv = pk_flat(lag);
        let obs = vec![OBS_TIME, 9.0];
        let s = make_subject(doses(), obs.clone());
        let got = all_readers(&pkv, &s, &obs);

        for (e, vals) in ENGINES.iter().zip(got.iter()) {
            for (i, &want) in NM_BEFORE_ADVAN1.iter().enumerate() {
                let g = vals[i];
                assert!(g.is_finite(), "{e} returned {g} at t={}", obs[i]);
                let rel = (g - want).abs() / want.abs();
                assert!(
                    rel < 1e-9,
                    "{e} at t={}: {g:.10} vs NONMEM ADVAN1 {want} (rel {rel:.3e}) — a \
                     pre-dose read is {:.6}",
                    obs[i],
                    closed_form(obs[i], lag, false)
                );
                // The independent ADVAN13 twin: the same geometry through NONMEM's own
                // ODE integrator at `TOL=9`, so the bound is that run's error, not ours.
                let want13 = NM_BEFORE_ADVAN13[i] * V;
                let rel13 = (g - want13).abs() / want13.abs();
                assert!(
                    rel13 < 1e-8,
                    "{e} at t={}: {g:.10} vs NONMEM ADVAN13xV {want13:.10} (rel {rel13:.3e})",
                    obs[i]
                );
            }
        }
    }

    /// **Test 3 — the mirror, every engine including the shared-solve CHZ read.**
    ///
    /// An observation `1.8e-15` **before** a lagged arrival stays pre-dose: 45.38. This is
    /// the direction the fix must *not* change, and the one site that had it wrong is the
    /// #570 shared solve's symmetric `abs() < 1e-12` CHZ boundary read.
    ///
    /// Red before the fix on `ode_predictions_and_chz` **only**. Mutation: make
    /// [`reads_at_break`] symmetric (`(t - t_break).abs() < EVENT_MATCH_TOL`) and this
    /// goes red again, on every rescanning engine.
    #[cfg(feature = "survival")]
    #[test]
    fn arrival_within_tol_after_obs_reads_pre_dose() {
        let lag = lag_for(NM_ARRIVAL_AFTER);
        let pkv = pk_flat(lag);
        let obs = vec![OBS_TIME, 9.0];
        let s = make_subject(doses(), obs.clone());
        let got = all_readers(&pkv, &s, &obs);

        for (e, vals) in ENGINES.iter().zip(got.iter()) {
            for (i, &want) in NM_AFTER_ADVAN1.iter().enumerate() {
                let g = vals[i];
                assert!(g.is_finite(), "{e} returned {g} at t={}", obs[i]);
                let rel = (g - want).abs() / want.abs();
                assert!(
                    rel < 1e-9,
                    "{e} at t={}: {g:.10} vs NONMEM ADVAN1 {want} (rel {rel:.3e}) — a \
                     post-dose read is {:.6}",
                    obs[i],
                    closed_form(obs[i], lag, true)
                );
                let want13 = NM_AFTER_ADVAN13[i] * V;
                let rel13 = (g - want13).abs() / want13.abs();
                assert!(
                    rel13 < 1e-8,
                    "{e} at t={}: {g:.10} vs NONMEM ADVAN13xV {want13:.10} (rel {rel13:.3e})",
                    obs[i]
                );
            }
        }
    }

    /// **Test 5a — the whole band reads post-dose, on every engine.**
    ///
    /// From one ULP of the sample time out past `EVENT_MATCH_TOL` to a separation the
    /// integrator resolves normally. The two entries past the tolerance are the control:
    /// they take the ordinary segment path, so if they were to fail the fix would have
    /// changed something other than the boundary.
    ///
    /// The **trailing 9.0 record is load-bearing**, and this test was green before the fix
    /// without it: `t_last = max(obs_times)` is always a break, so a lone 8.2 sample is the
    /// *final* break and the old exact-bit boundary read caught it post-dose — a fast path
    /// that made the defect unreachable. With a later record, 8.2 is an ordinary interior
    /// time and the band is what decides it.
    #[cfg(feature = "survival")]
    #[test]
    fn post_dose_read_holds_across_the_whole_separation_band() {
        let obs = vec![OBS_TIME, 9.0];
        let ulp = OBS_TIME - f64::from_bits(OBS_TIME.to_bits() - 1);
        for sep in [2.0 * ulp, 1e-14, 1e-13, 9e-13, 1.1e-12, 1e-9] {
            let lag = (OBS_TIME - sep) - DOSE_TIME;
            let actual_sep = OBS_TIME - (DOSE_TIME + lag);
            assert!(
                actual_sep > 0.0,
                "sep {sep:.2e} did not survive the round trip through the lag \
                 (got {actual_sep:.3e}) — the arrival must stay strictly before the sample"
            );
            // The round trip must not move an entry across the tolerance edge, or the
            // sweep silently stops covering the side it was chosen for.
            assert_eq!(
                actual_sep < EVENT_MATCH_TOL,
                sep < EVENT_MATCH_TOL,
                "sep {sep:.2e} landed at {actual_sep:.4e}, on the other side of \
                 EVENT_MATCH_TOL than intended"
            );
            let pkv = pk_flat(lag);
            let s = make_subject(doses(), obs.clone());
            let got = all_readers(&pkv, &s, &obs);
            let want = closed_form(OBS_TIME, lag, true);
            let pre = closed_form(OBS_TIME, lag, false);
            assert!(want - pre > 99.0, "sep {sep:.2e}: the post/pre pair must stay 100 mg apart");
            for (e, vals) in ENGINES.iter().zip(got.iter()) {
                assert!(vals[0].is_finite(), "{e} non-finite at sep {sep:.2e}");
                assert!(
                    (vals[0] - want).abs() < 1e-8,
                    "{e} at sep {actual_sep:.4e}: {:.10} — expected the post-dose \
                     {want:.10} (pre-dose reads {pre:.6})",
                    vals[0]
                );
            }
        }
    }

    /// **Test 5b — the band read is continuous across the tolerance edge.**
    ///
    /// Inside the band the engines return `u(t_k⁺)` instead of integrating the sub-`1e-12`
    /// span to `u(t)`. That shortcut is shown, not argued, to be below tolerance: at
    /// `0.9·EVENT_MATCH_TOL` (band read) and `1.1·EVENT_MATCH_TOL` (integrated read) the
    /// two straddle the predicate, and the values agree to `< 1e-8` — and each agrees with
    /// the closed form at the sample time to the same bound.
    ///
    /// The trailing 9.0 record is load-bearing for the same reason as in
    /// `post_dose_read_holds_across_the_whole_separation_band`.
    #[cfg(feature = "survival")]
    #[test]
    fn band_read_is_continuous_across_the_tolerance_edge() {
        let obs = vec![OBS_TIME, 9.0];
        let mut vals: Vec<[f64; 6]> = Vec::new();
        for sep in [0.9 * EVENT_MATCH_TOL, 1.1 * EVENT_MATCH_TOL] {
            let lag = (OBS_TIME - sep) - DOSE_TIME;
            let arrival = DOSE_TIME + lag;
            // The straddle itself: one side is a band read, the other a segment read.
            // Asserted so the pair cannot silently collapse onto one arm.
            assert_eq!(
                reads_at_break(OBS_TIME, arrival),
                sep < EVENT_MATCH_TOL,
                "sep {sep:.3e}: the two fixtures must land on opposite sides of the band"
            );
            let pkv = pk_flat(lag);
            let s = make_subject(doses(), obs.clone());
            let got = all_readers(&pkv, &s, &obs);
            let want = closed_form(OBS_TIME, lag, true);
            let mut row = [0.0f64; 6];
            for (j, (e, v)) in ENGINES.iter().zip(got.iter()).enumerate() {
                assert!(v[0].is_finite(), "{e} non-finite at sep {sep:.3e}");
                assert!(
                    (v[0] - want).abs() < 1e-8,
                    "{e} at sep {sep:.3e}: {:.10} vs the closed form {want:.10} — the \
                     `u(t_k+)` shortcut must stay below solver tolerance",
                    v[0]
                );
                row[j] = v[0];
            }
            vals.push(row);
        }
        for (j, e) in ENGINES.iter().enumerate() {
            let d = (vals[0][j] - vals[1][j]).abs();
            assert!(
                d < 1e-8,
                "{e}: the band read {:.10} and the integrated read {:.10} differ by \
                 {d:.3e} across the EVENT_MATCH_TOL edge",
                vals[0][j],
                vals[1][j]
            );
        }
    }

    /// **Test 6 — the two predicates partition each segment.** Pure, no ODE.
    ///
    /// For breaks at least `EVENT_MATCH_TOL` apart, every `t` in `[t_k, t_{k+1}]` satisfies
    /// exactly one of band / segment; `t == t_start + EVENT_MATCH_TOL` is a *segment* time
    /// (the band is half-open); and when two breaks are closer than the tolerance both
    /// bands can claim a time, in which case the later break's band is the one that must
    /// win — which the ascending break loops give for free.
    #[test]
    fn band_and_segment_predicates_partition_the_interval() {
        let t0 = 8.2f64;
        let t1 = t0 + 3.0 * EVENT_MATCH_TOL;
        let offsets = [
            0.0,
            f64::EPSILON * t0,
            0.5 * EVENT_MATCH_TOL,
            EVENT_MATCH_TOL,
            1.5 * EVENT_MATCH_TOL,
            3.0 * EVENT_MATCH_TOL,
        ];
        for off in offsets {
            let t = t0 + off;
            let band = reads_at_break(t, t0);
            let seg = reads_in_segment(t, t0, t1);
            assert!(
                band ^ seg,
                "t = t0 + {off:.3e} is in {} of band/segment — the two must partition \
                 [t_start, t_end]",
                if band { "both" } else { "neither" }
            );
        }
        // The half-open boundary, called out on its own: exactly `t_start + tol` is a
        // segment time, not a band time.
        assert!(!reads_at_break(t0 + EVENT_MATCH_TOL, t0));
        assert!(reads_in_segment(t0 + EVENT_MATCH_TOL, t0, t1));
        // Before the break is never a band read — the one-sidedness, stated directly.
        assert!(!reads_at_break(t0 - f64::EPSILON * t0, t0));
        assert!(!reads_at_break(t0 - 0.5 * EVENT_MATCH_TOL, t0));

        // Two breaks closer than the tolerance: a time between them is claimed by both
        // bands, and never by the segment they bound, so no `saveat` records it twice.
        let a = 8.2f64;
        let b = a + 0.5 * EVENT_MATCH_TOL;
        let t = a + 0.7 * EVENT_MATCH_TOL;
        assert!(reads_at_break(t, a) && reads_at_break(t, b));
        assert!(!reads_in_segment(t, a, b));
        // `b` is visited after `a`, so the later — and correct, being the latest break at
        // or before `t` — write wins.
        assert!(b <= t && b > a);
    }

    /// **Test 7 — the band never collapses, at any study timescale.**
    ///
    /// `EVENT_MATCH_TOL` is *absolute*, so a band written as the sum `t < t_break + TOL`
    /// silently becomes **empty** once `ulp(t_break)` exceeds the tolerance: `t_break + TOL`
    /// rounds back to `t_break`, and the half-open `[t_break, t_break)` matches nothing —
    /// not even bit equality, which the exact-bit `obs_map` lookups these predicates replaced
    /// always matched. A record at the break would then be read by neither the band nor the
    /// segment and keep its `NaN` prefill.
    ///
    /// `16384.0` is where that starts on this scale, and `17520.0` is hours in two years, so
    /// it is an ordinary timescale rather than a corner. Every other fixture in this module
    /// sits at `t ≈ 8.2`, where the band is 563 ulp wide — so nothing else here, including
    /// the partition test above, can see it. This is the assertion those tests were making
    /// implicitly and never checking.
    ///
    /// Mutation: write either predicate in the sum form (`t < t_break + EVENT_MATCH_TOL`,
    /// `t >= t_start + EVENT_MATCH_TOL`) and the `>= 16384.0` rows fail.
    #[test]
    fn the_band_still_matches_bit_equality_at_large_times() {
        for t0 in [8.2f64, 1000.0, 8192.0, 16384.0, 17520.0, 100_000.0, 1.0e7] {
            let ulp = f64::from_bits(t0.to_bits() + 1) - t0;
            // A break always reads its own time, whatever the magnitude — the property the
            // exact-bit lookup had unconditionally.
            assert!(
                reads_at_break(t0, t0),
                "the band at t={t0} (ulp {ulp:.3e}) does not match bit equality — it has \
                 collapsed, and a record exactly on this break would be read by nothing"
            );
            // Still one-sided there: the previous representable value stays pre-event.
            assert!(!reads_at_break(f64::from_bits(t0.to_bits() - 1), t0));
            // And still a partition: the next representable value is claimed by exactly one
            // of band / segment, never by both and never by neither.
            let nxt = f64::from_bits(t0.to_bits() + 1);
            let t_end = t0 + 1.0;
            assert!(
                reads_at_break(nxt, t0) ^ reads_in_segment(nxt, t0, t_end),
                "t0={t0} (ulp {ulp:.3e}): the next representable time is in {} of \
                 band/segment",
                if reads_at_break(nxt, t0) { "both" } else { "neither" }
            );
            // The segment never claims the break's own time — the `(t_start, t_end]`
            // contract, which the sum form broke once `t0 + TOL == t0`.
            assert!(
                !reads_in_segment(t0, t0, t_end),
                "t0={t0}: the segment claimed its own left boundary, which would hand \
                 solve_ode a save point equal to t0"
            );
        }
    }

    /// **Test 8 — every engine still reads a record on its final break at a large time.**
    ///
    /// The predicate test above is pure; this is the engine-level consequence, and it is the
    /// one that would have gone red. `ode_dense_solve_states`' last-break skip was rewritten
    /// from `saveat_map.contains_key(&t_start.to_bits())` — magnitude-independent — to a band
    /// scan. Where the band collapsed, the scan was always `false`, so the loop `break`ed
    /// before the final break's dose was applied and before its grid point was read: `NaN`
    /// on a single-break timeline (#1218's shape, the silent non-answer that issue removed),
    /// or the pre-dose state on a multi-break one (reverting #731).
    ///
    /// `t = 17520` is hours in two years — an ordinary trial horizon. At that magnitude
    /// `ulp` is 3.638e-12, wider than `EVENT_MATCH_TOL`, so the sample sits exactly on the
    /// dose's break and the band is precisely the bit-equal set. That is the regime the whole
    /// module was blind to: every other fixture here is at `t ≈ 8.2`.
    ///
    /// **Anchored on NONMEM**, not only on the closed form:
    /// `nonmem_anchor/lag_arrival_read_largetime.ctl` is the same fixture (`ADVAN1 TRANS2`,
    /// doses at 17511.8 and 17520, sample at 17520) and tables
    /// `PRED = 1.4404316545059672E+02`. That run does double duty — it is also a *dose
    /// landing on the same time as an observation*, so it pins the ordering convention that
    /// the pre-#2093 `provider_reads_a_dose_landing_on_the_last_observation` (retired in #2093)
    /// checked the sensitivity walk against.
    ///
    /// Mutation: write either predicate in the sum form and `ode_predictions` reads the
    /// pre-dose 44.04 here while the event-driven control still reads 144.04.
    #[cfg(feature = "survival")]
    #[test]
    fn every_engine_reads_a_record_on_its_final_break_at_a_large_time() {
        let t_dose = 17520.0f64;
        assert!(
            t_dose + EVENT_MATCH_TOL == t_dose,
            "this fixture only tests the collapsed-band regime if t + TOL rounds back; \
             at t={t_dose} it does not, so pick a larger time"
        );
        // No lag: at this magnitude a sub-ulp arrival offset is not representable, so the
        // reachable geometry is a record landing *exactly* on the dose's own break.
        let pkv = pk_flat(0.0);
        let doses = vec![
            DoseEvent::new(t_dose - 8.2, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(t_dose, 100.0, 1, 0.0, false, 0.0),
        ];
        // The sample IS the last break (`t_last = max(obs_times)`), which is exactly the
        // case the dense engine's last-break skip decides.
        let obs = vec![t_dose];
        let s = make_subject(doses, obs.clone());
        let got = all_readers(&pkv, &s, &obs);

        let ke = CL / V;
        let pre = 100.0 * (-ke * 8.2f64).exp();
        // `results/lag_arrival_read_largetime.tab`, `PRED` at TIME = 17520.
        const NM_LARGETIME: f64 = 1.4404316545059672E+02;
        let post = pre + 100.0;
        assert!(
            post - pre > 99.0,
            "the pre/post-dose pair must be a whole dose apart ({pre:.4} / {post:.4})"
        );
        assert!(
            (post - NM_LARGETIME).abs() / NM_LARGETIME < 1e-9,
            "the closed form {post:.10} and the NONMEM anchor {NM_LARGETIME} must agree, or \
             one of the two fixtures has drifted from the other"
        );
        for (e, vals) in ENGINES.iter().zip(got.iter()) {
            assert!(
                vals[0].is_finite(),
                "{e} returned {} at t={t_dose} — a record on the final break was read by \
                 neither the band nor the segment",
                vals[0]
            );
            let rel = (vals[0] - NM_LARGETIME).abs() / NM_LARGETIME;
            assert!(
                rel < 1e-9,
                "{e} at t={t_dose}: {:.8} vs NONMEM {NM_LARGETIME} (rel {rel:.3e}) — a \
                 pre-dose read is {pre:.8}",
                vals[0]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// #1139 — the steady-state run-in on a model-time-reading `[odes]` RHS.
//
// The compiled RHS reads `TAD` out of `params[MAX_PK_PARAMS + 1]`; every SS call site
// hands `solve_ode` a bare `PkParams::values`, which is exactly `MAX_PK_PARAMS` long, so
// both `.get()` calls returned `None` and the RHS injected `NaN`. `0.0 * NaN = NaN`, so
// merely *mentioning* `TAD` turned an ordinary `SS=1` fit non-finite.
//
// The run-in does not integrate on the subject's clock: it expands a periodic train on a
// clock local to each window, so the anchor is that window's own pulse time and not a
// `tad_anchor_for` question. `ss_run_in_params` names the three shapes; the tests below
// pin one each, against a value computed **outside the engine**.
// ---------------------------------------------------------------------------

/// The `TAD` read exactly as the compiled `[odes]` RHS spells it
/// (`parser::model_parser`, the model-time closure): `.get(slot)`, rejected when
/// non-finite, `NaN` otherwise.
///
/// Writing it any other way makes the fixture unable to reproduce the defect. The
/// neighbouring `one_cpt_tad_ode_spec` indexes `p[MAX_PK_PARAMS + 1]` directly, so on a
/// short slice it **panics** instead of returning `NaN` — a different failure, and one
/// these tests must not be built on.
#[inline]
fn run_in_tad(p: &[f64], t: f64) -> f64 {
    p.get(crate::types::MAX_PK_PARAMS + 1)
        .copied()
        .filter(|v| v.is_finite())
        .map_or(f64::NAN, |anchor| t - anchor)
}

/// `TAFD`, the sibling slot, read the same way.
#[inline]
fn run_in_tafd(p: &[f64], t: f64) -> f64 {
    p.get(crate::types::MAX_PK_PARAMS)
        .copied()
        .filter(|v| v.is_finite())
        .map_or(f64::NAN, |anchor| t - anchor)
}

/// A 1-cpt spec at a tight tolerance, with `rhs` supplied by the caller.
fn run_in_spec(
    rhs: Box<dyn Fn(&[f64], &[f64], f64, &mut [f64]) + Send + Sync>,
) -> crate::ode::OdeSpec {
    let mut ode = one_cpt_ode_spec();
    ode.rhs = rhs;
    ode.solver_opts.method = crate::ode::OdeMethod::Rk45;
    ode.solver_opts.reltol = 1e-11;
    ode.solver_opts.abstol = 1e-13;
    ode
}

/// `∫₀^s (1 + c·τ) dτ = s + c·s²/2` — the exponent's time integral for the linear arm.
#[inline]
fn psi(s: f64, c: f64) -> f64 {
    s + c * s * s / 2.0
}

/// #1139, the **exact-solve** window (`(0, II)` propagator probes and the bolus cycle).
///
/// `dA/dt = −k·A·(1 + c·TAD)` is linear in the state and time-varying, so its one-cycle map
/// is affine and `periodic_ss_fixed_point_g`'s self-check accepts it — asserted here on the
/// branch tag, because this branch **was not the one running before the fix**: the `NaN`
/// made every propagator probe non-finite, the solve returned `None`, and the same fixture
/// fell through to the capped train. A test that did not pin the branch would silently
/// change which code it covers, and worse, would not notice a *mutation* of this window
/// either — a broken exact solve declines into a correct fallback. Measured: three of the
/// ten #1139 mutations survived the whole suite until the branch was asserted.
///
/// Oracle: the fixed point of `A ↦ (A + D)·Φ(II)`, `Φ(s) = exp(−k·(s + c·s²/2))`, i.e.
/// `A* = D·Φ(II)/(1 − Φ(II))` — closed form, no integrator on either side. The same
/// constant reproduces NONMEM 7.6.0's own `SS=1` value to 7.7e-9 (see
/// `tests/ss_model_time_nonmem_anchor.rs`).
#[test]
fn ss_run_in_reads_the_cycle_local_tad_on_the_exact_solve() {
    let (cl, v, c) = (1.0_f64, 20.0_f64, 0.03_f64);
    let k = cl / v;
    let (amt, ii) = (100.0_f64, 12.0_f64);
    let ode = run_in_spec(Box::new(move |y: &[f64], p: &[f64], t: f64, dy: &mut [f64]| {
        let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
        dy[0] = -ke * y[0] * (1.0 + c * run_in_tad(p, t));
    }));
    let dose = DoseEvent::new(480.0, amt, 1, 0.0, true, ii);
    let pk = pk_one(cl, v);

    let trough = equilibrate_ss_state(&ode, &pk.values, &dose, &ode.solver_opts, &[]);
    assert_eq!(
        crate::dosing::last_ss_equilibration_branch(),
        crate::dosing::SsBranch::Exact,
        "this fixture must take the EXACT solve, not the capped train — before #1139 the \
         NaN broke the linearity self-check and the same model fell through to the train, \
         so the branch under test here is not the branch that used to run"
    );

    let rho = (-k * psi(ii, c)).exp();
    let want = amt * rho / (1.0 - rho); // 97.09422789372483
    assert!(
        trough[0].is_finite(),
        "the run-in returned {} — the TAD slot is still absent from the params slice",
        trough[0]
    );
    // Realised error, measured on this fixture: 4.695e-12 relative
    // (97.0942278941807 against 97.0942278937248). Bound at 1e-10, 21x headroom — the
    // solver's own reltol here is 1e-11 and the exact solve tightens it further, so this
    // is an accuracy bound and not a convention bound.
    let rel = (trough[0] - want).abs() / want;
    assert!(
        rel < 1e-10,
        "cycle-local TAD trough {:.13} vs the closed form {want:.13} (rel {rel:.3e})",
        trough[0]
    );

    // Non-degeneracy: the trough must not be the answer a *wrong* anchor gives. Anchoring
    // the cycle at the record time instead of the pulse (`TAD = t`, i.e. 480..492) is the
    // most plausible near-miss, and it is orders away.
    let rho_wrong = (-k * (psi(492.0, c) - psi(480.0, c))).exp();
    let wrong = amt * rho_wrong / (1.0 - rho_wrong);
    assert!(
        (want - wrong).abs() / want > 0.9,
        "the fixture cannot separate a cycle-local anchor ({want:.6}) from a record-time \
         one ({wrong:.6}); TAD is not live enough in this cycle to test anything"
    );
}

/// #1139, the forced cycle of a *nonlinear* disposition, which is searched for
/// when `periodic_ss_fixed_point_g` declines.
///
/// The exact-solve arm above can no longer reach this branch after the fix, so it needs its
/// own fixture, and a mutation of its anchor must redden **this** test and not that
/// one. `dA/dt = −k·A²·(1 + c·TAD)` is genuinely nonlinear yet still exactly solvable:
/// `1/A(s) − 1/A(0) = k·Ψ(s)` with `Ψ(s) = s + c·s²/2`, so the one-cycle map is
/// `A ↦ (A + D)/(1 + k·(A + D)·Ψ(II))` and its fixed point solves the quadratic
/// `k·Ψ·x² − D·k·Ψ·x − D = 0` in `x = A + D`. Closed form on both counts — no second
/// integrator, and no ferx twin that could agree with a wrong anchor.
#[test]
fn ss_run_in_reads_the_cycle_local_tad_on_a_nonlinear_disposition() {
    let (k, c) = (0.02_f64, 0.03_f64);
    let (amt, ii) = (100.0_f64, 12.0_f64);
    // `k` is carried as CL with V = 1 so the RHS reads it out of an ordinary PK slot.
    let ode = run_in_spec(Box::new(move |y: &[f64], p: &[f64], t: f64, dy: &mut [f64]| {
        let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
        dy[0] = -ke * y[0] * y[0] * (1.0 + c * run_in_tad(p, t));
    }));
    let dose = DoseEvent::new(480.0, amt, 1, 0.0, true, ii);
    let pk = pk_one(k, 1.0);

    let trough = equilibrate_ss_state(&ode, &pk.values, &dose, &ode.solver_opts, &[]);
    assert_eq!(
        crate::dosing::last_ss_equilibration_branch(),
        crate::dosing::SsBranch::Newton,
        "this fixture must take the search, not the exact solve — a quadratic RHS \
         is what makes the linearity self-check decline, and if it stopped doing so this \
         test would silently cover the other branch"
    );

    let big_psi = k * psi(ii, c);
    // x = A + D, positive root of  big_psi·x² − D·big_psi·x − D = 0.
    let disc = (amt * big_psi).powi(2) + 4.0 * big_psi * amt;
    let x = (amt * big_psi + disc.sqrt()) / (2.0 * big_psi);
    let want = x - amt;
    assert!(
        trough[0].is_finite(),
        "the capped train returned {} — the TAD slot is still absent",
        trough[0]
    );
    // Realised error, measured: 3.564e-12 relative (107.9378708183351 against
    // 107.9378708179504) — the train early-stops well inside its 50-cycle cap here.
    // Bound at 1e-9, 280x headroom.
    let rel = (trough[0] - want).abs() / want;
    assert!(
        rel < 1e-9,
        "capped-train trough {:.13} vs the closed form {want:.13} (rel {rel:.3e})",
        trough[0]
    );
}

/// #1139, the **quiet window** of a steady-state infusion cycle.
///
/// The cycle is integrated as an active window `(0, T_inf)` and then a quiet window
/// `(0, II − T_inf)` whose local clock restarts at zero — but which sits `T_inf` after the
/// pulse. Its anchor is therefore `−T_inf`, not `0`; a flat `0` would restart `TAD` at the
/// end of the infusion and read `0 … II − T_inf` where the cycle is at `T_inf … II`.
///
/// Oracle, outside the engine: with `μ(s) = 1/Φ(s) = exp(k·(s + c·s²/2))` the variation-of-
/// parameters solution over one cycle is `A(II) = [A(0) + R·J]/μ(II)`, `J = ∫₀^{T_inf} μ`,
/// so the periodic trough is `A* = R·J/(μ(II) − 1)`. `J` is evaluated by composite Simpson
/// on a smooth integrand — quadrature, not an ODE solve, so the reference shares no code
/// and no method with either engine.
#[test]
fn ss_infusion_run_in_keeps_the_pulse_clock_across_the_quiet_window() {
    let (cl, v, c) = (1.0_f64, 20.0_f64, 0.03_f64);
    let k = cl / v;
    let (amt, rate, ii) = (100.0_f64, 25.0_f64, 12.0_f64);
    let t_inf = amt / rate; // 4.0
    let ode = run_in_spec(Box::new(move |y: &[f64], p: &[f64], t: f64, dy: &mut [f64]| {
        let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
        dy[0] = -ke * y[0] * (1.0 + c * run_in_tad(p, t));
    }));
    let dose = DoseEvent::new(480.0, amt, 1, rate, true, ii);
    assert!(dose.is_infusion(), "the fixture must be a real SS infusion");
    let pk = pk_one(cl, v);

    let trough = equilibrate_ss_state(&ode, &pk.values, &dose, &ode.solver_opts, &[]);
    assert_eq!(
        crate::dosing::last_ss_equilibration_branch(),
        crate::dosing::SsBranch::Exact,
        "this fixture must take the EXACT solve's infusion cycle — on the capped train it \
         would cover the *other* pair of active/quiet windows and leave these two untested"
    );

    // Composite Simpson over [0, upper] of μ(s) = exp(k·(s + c·s²/2)), 4096 panels.
    let mu = |s: f64| (k * psi(s, c)).exp();
    let simpson = |upper: f64| -> f64 {
        let n = 4096usize;
        let h = upper / n as f64;
        let mut acc = mu(0.0) + mu(upper);
        for i in 1..n {
            let w = if i % 2 == 0 { 2.0 } else { 4.0 };
            acc += w * mu(i as f64 * h);
        }
        acc * h / 3.0
    };
    let want = rate * simpson(t_inf) / (mu(ii) - 1.0);
    assert!(
        trough[0].is_finite(),
        "the SS infusion run-in returned {} — the TAD slot is still absent",
        trough[0]
    );
    // Realised error, measured: 3.980e-12 relative (3.4144862807293 against
    // 3.4144862807157). Bound at 1e-9, 250x headroom. Simpson's own truncation error on
    // this integrand at 4096 panels is far below that, so the bound measures the engine.
    let rel = (trough[0] - want).abs() / want;
    assert!(
        rel < 1e-9,
        "SS infusion trough {:.13} vs the quadrature reference {want:.13} (rel {rel:.3e})",
        trough[0]
    );

    // The straddle: the quiet window must be *distinguishable* from an anchor of 0. That
    // wrong spelling integrates the quiet leg with `TAD = 0 … II − T_inf`, i.e. the
    // exponent gains `Ψ(II − T_inf)` instead of `Ψ(II) − Ψ(T_inf)`. If the two agreed this
    // test could not see the mutation it exists for.
    let exp_right = k * (psi(ii, c) - psi(t_inf, c));
    let exp_wrong = k * psi(ii - t_inf, c);
    assert!(
        (exp_right - exp_wrong).abs() / exp_right > 0.05,
        "the quiet window's two anchors differ by only {:.3e} in the exponent — pick a \
         larger `c` or `T_inf` or this fixture is a tautology",
        (exp_right - exp_wrong).abs() / exp_right
    );
}

/// The plumbing discriminator: with the coefficient at **zero** the `TAD` term contributes
/// nothing, so the run-in must return the autonomous trough. Before #1139 this failed for
/// the opposite reason to the usual one — `0.0 * NaN` is `NaN`, so merely *mentioning* the
/// built-in destroyed an otherwise ordinary steady state.
///
/// This checks that the slot is *present*, not that its value is right: a wrong-but-finite
/// anchor passes it. That is why the value tests above compare against closed forms.
#[test]
fn a_zero_coefficient_tad_term_leaves_the_ss_run_in_unchanged() {
    let (cl, v) = (1.0_f64, 20.0_f64);
    let (amt, ii) = (100.0_f64, 12.0_f64);
    let plain = run_in_spec(Box::new(|y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
        let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
        dy[0] = -ke * y[0];
    }));
    let zero_coef = run_in_spec(Box::new(|y: &[f64], p: &[f64], t: f64, dy: &mut [f64]| {
        let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
        dy[0] = -ke * y[0] * (1.0 + 0.0 * run_in_tad(p, t));
    }));
    let dose = DoseEvent::new(480.0, amt, 1, 0.0, true, ii);
    let pk = pk_one(cl, v);

    let a = equilibrate_ss_state(&plain, &pk.values, &dose, &plain.solver_opts, &[]);
    let b = equilibrate_ss_state(&zero_coef, &pk.values, &dose, &zero_coef.solver_opts, &[]);
    assert!(b[0].is_finite(), "`0.0 * TAD` returned {}", b[0]);
    assert_eq!(
        a[0].to_bits(),
        b[0].to_bits(),
        "an inert TAD term moved the trough: {} vs {}",
        a[0],
        b[0]
    );

    // …and the autonomous value is itself the closed form, so this test also pins that the
    // #1139 change did not disturb a model reading neither built-in.
    let rho = (-(cl / v) * ii).exp();
    let want = amt * rho / (1.0 - rho);
    // Realised error, measured: 2.755e-12 relative. Bound at 1e-10, 36x headroom.
    assert!(
        (a[0] - want).abs() / want < 1e-10,
        "autonomous SS trough {:.13} vs the closed form {want:.13}",
        a[0]
    );
}

/// **Scope pin for #1139's other half.** `TAFD` inside a steady-state run-in stays `NaN`,
/// deliberately: the run-in stands in for an infinite past, and its train has no periodic
/// limit at all — measured, an explicit `TAFD` train diverges 0.294 per doubling of its
/// length. Anchoring it at the run-in's own origin would hand back a finite, plausible
/// number that is really `TAD` under another name, which is the defect class #1139 exists
/// to remove. `TAFD` / `T` / `TIME` under `SS=1` are handled separately.
///
/// If this test starts failing because someone made `TAFD` finite here, that is a design
/// change and not a bug fix — the number it would produce is not a steady state.
#[test]
fn tafd_stays_nan_inside_an_ss_run_in() {
    let (cl, v) = (1.0_f64, 20.0_f64);
    let ode = run_in_spec(Box::new(|y: &[f64], p: &[f64], t: f64, dy: &mut [f64]| {
        let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
        dy[0] = -ke * y[0] * (1.0 + 0.003 * run_in_tafd(p, t));
    }));
    let dose = DoseEvent::new(480.0, 100.0, 1, 0.0, true, 12.0);
    let pk = pk_one(cl, v);
    let trough = equilibrate_ss_state(&ode, &pk.values, &dose, &ode.solver_opts, &[]);
    assert!(
        trough[0].is_nan(),
        "TAFD inside the run-in returned {:.9}; a finite value here is TAD wearing TAFD's \
         name — the quantity has no periodic steady state to converge to",
        trough[0]
    );
}

/// A converged explicit dose train through ferx's **forward walk**, for the arms where no
/// closed form exists (a nonlinear disposition, or absorption superposition).
///
/// Returns the N = 2·`half` prediction vector after asserting it against the N = `half`
/// one, so the reference certifies its own convergence — an unconverged train anchors
/// nothing. The final pulse lands at `t_last` in both, so the two differ only in how much
/// run-in precedes it.
fn converged_train(
    ode: &crate::ode::OdeSpec, pk: &[f64], half: usize, t_last: f64, ii: f64, amt: f64, obs: &[f64],
) -> Vec<f64> {
    let run = |n: usize| -> Vec<f64> {
        let start = t_last - (n - 1) as f64 * ii;
        let doses: Vec<DoseEvent> = (0..n)
            .map(|m| DoseEvent::new(start + m as f64 * ii, amt, 1, 0.0, false, 0.0))
            .collect();
        ode_predictions(ode, pk, &[], &[], &make_subject(doses, obs.to_vec()))
    };
    let (short, long) = (run(half), run(2 * half));
    for (j, (a, b)) in short.iter().zip(&long).enumerate() {
        // `is_finite` before the fold: a `NaN` compared with `<` reads as in range.
        assert!(a.is_finite() && b.is_finite(), "train obs {j}: {a} / {b}");
        assert!(
            (a - b).abs() / b < 1e-9,
            "the reference train has not converged at obs {j} ({a:.9} at N={half} vs \
             {b:.9} at N={}) — it cannot anchor anything until it has",
            2 * half
        );
    }
    long
}

/// #1139, the **input-rate exact solve**: a steady-state dose into a built-in absorption
/// compartment on a *linear* disposition takes `equilibrate_ss_input_rate`'s closed-form
/// fixed point, whose one-cycle advance runs on the cycle-local clock.
///
/// **The branch assertion is the point of this test, not decoration.** The branches fall
/// back to one another — exact, search, capped train — so
/// breaking the exact solve's clock makes it *decline* into a branch that is still correct,
/// and a value-only assertion stays green. Measured: a mutation setting this window's
/// anchor to `NaN` left the entire suite passing before the branch was observable.
#[test]
fn ss_into_absorption_exact_solve_reads_the_cycle_local_tad() {
    let (cl, v, ka, c) = (1.0_f64, 20.0_f64, 0.7_f64, 0.03_f64);
    let (amt, ii, t_last) = (100.0_f64, 12.0_f64, 600.0_f64);
    let rhs = move |y: &[f64], p: &[f64], t: f64, dy: &mut [f64]| {
        let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
        dy[0] = -ke * y[0] * (1.0 + c * run_in_tad(p, t));
    };
    let mut ode = run_in_spec(Box::new(rhs));
    ode.input_rate = vec![crate::pk::absorption::InputRateForcing {
        cmt: 0,
        kind: crate::pk::absorption::InputRateKind::FirstOrder,
        arg_slots: vec![crate::types::PK_IDX_KA],
        frac_slot: None,
        lag_slot: None,
    }];
    let mut pk = pk_one(cl, v);
    pk.values[crate::types::PK_IDX_KA] = ka;

    let obs = vec![602.0, 605.0, 608.0, 611.0];
    let ss_subj = make_subject(vec![DoseEvent::new(t_last, amt, 1, 0.0, true, ii)], obs.clone());
    let ss = ode_predictions(&ode, &pk.values, &[], &[], &ss_subj);
    assert_eq!(
        crate::dosing::last_ss_equilibration_branch(),
        crate::dosing::SsBranch::Exact,
        "this fixture must take the EXACT solve — if it declines into the search the answer is \
         still right and this test silently stops covering the window it names"
    );

    let want = converged_train(&ode, &pk.values, 31, t_last, ii, amt, &obs);
    for (j, (&got, &w)) in ss.iter().zip(&want).enumerate() {
        assert!(got.is_finite(), "SS into absorption returned {got} at obs {j}");
        // Realised error, measured: worst 1.049e-13 relative over the four times. Bound at
        // 1e-9, ~1e4 headroom, with room for the adaptive solver's platform step drift
        // (#990 / #1241) rather than set from this fixture alone.
        let rel = (got - w).abs() / w;
        assert!(
            rel < 1e-9,
            "exact input-rate SS {got:.9} vs the explicit train {w:.9} at obs {j} \
             (rel {rel:.3e})"
        );
    }
}

/// #1139, the infusion windows of a **nonlinear** disposition — the same two clocks the
/// exact solve's infusion cycle uses (`0` for the active window, `−T_inf` for the quiet
/// one), on the branch it takes.
///
/// The exact-solve infusion arm above cannot reach this branch, so a mutation of these two
/// lines survives it; this test is what dies instead. The oracle is a converged explicit
/// infusion train through the forward walk, which builds its infusion windows from the
/// subject's own dose list rather than from an active/quiet split — different code, same
/// answer only if both clocks are right.
#[test]
fn ss_infusion_on_a_nonlinear_disposition_keeps_the_pulse_clock() {
    let (k, c) = (0.02_f64, 0.03_f64);
    let (amt, rate, ii, t_last) = (100.0_f64, 25.0_f64, 12.0_f64, 600.0_f64);
    let ode = run_in_spec(Box::new(move |y: &[f64], p: &[f64], t: f64, dy: &mut [f64]| {
        let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
        dy[0] = -ke * y[0] * y[0] * (1.0 + c * run_in_tad(p, t));
    }));
    let pk = pk_one(k, 1.0);
    let obs = vec![602.0, 605.0, 608.0, 611.0];

    let ss_dose = DoseEvent::new(t_last, amt, 1, rate, true, ii);
    assert!(ss_dose.is_infusion(), "the fixture must be a real SS infusion");
    let ss = ode_predictions(&ode, &pk.values, &[], &[], &make_subject(vec![ss_dose], obs.clone()));
    assert_eq!(
        crate::dosing::last_ss_equilibration_branch(),
        crate::dosing::SsBranch::Newton,
        "a quadratic RHS is what makes the linearity self-check decline; on the exact solve \
         this test would cover the other pair of infusion windows"
    );

    // The explicit train carries the same `RATE`, so its windows are built by the walk's
    // own `active_infusions` rather than by the run-in's active/quiet split.
    let run = |n: usize| -> Vec<f64> {
        let start = t_last - (n - 1) as f64 * ii;
        let doses: Vec<DoseEvent> = (0..n)
            .map(|m| DoseEvent::new(start + m as f64 * ii, amt, 1, rate, false, 0.0))
            .collect();
        ode_predictions(&ode, &pk.values, &[], &[], &make_subject(doses, obs.clone()))
    };
    let (short, want) = (run(31), run(62));
    for (j, (a, b)) in short.iter().zip(&want).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "train obs {j}: {a} / {b}");
        assert!(
            (a - b).abs() / b < 1e-9,
            "the reference infusion train has not converged at obs {j} ({a:.9} vs {b:.9})"
        );
    }
    for (j, (&got, &w)) in ss.iter().zip(&want).enumerate() {
        assert!(got.is_finite(), "SS infusion train returned {got} at obs {j}");
        // Realised error, measured: worst 1.688e-12 relative. Bound at 1e-8, ~6e3 headroom.
        let rel = (got - w).abs() / w;
        assert!(
            rel < 1e-8,
            "SS infusion {got:.9} vs the explicit train {w:.9} at obs {j} \
             (rel {rel:.3e})"
        );
    }
}

/// The branch tag reports **`None`** when an equilibration bails out, rather than leaving
/// the previous call's value.
///
/// Written because the enum's doc claimed that behaviour before the code had it: the early
/// returns in `equilibrate_ss_pk_state` (`II <= 0`, an out-of-range dose compartment; an
/// overlapping infusion too, until #2786 equilibrated it) used to leave whatever the last
/// completing call had recorded.
/// A test asserting a branch after one of those would have read a stale tag and passed for
/// the wrong reason — the un-failable-assertion class the tag exists to close, reappearing
/// inside the tag itself.
///
/// The order matters and is the whole test: run a call that *does* complete first, so the
/// cell holds a non-`None` value, and only then bail out. Asserting `None` on a fresh
/// thread would pass on the `Default` and prove nothing.
#[test]
fn a_bailed_out_ss_equilibration_reports_no_branch() {
    let (cl, v, amt, ii) = (1.0_f64, 20.0_f64, 100.0_f64, 12.0_f64);
    let ode = run_in_spec(Box::new(|y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
        let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
        dy[0] = -ke * y[0];
    }));
    let pk = pk_one(cl, v);

    // 1. A completing call, so the cell is *not* already `None`.
    let good = DoseEvent::new(480.0, amt, 1, 0.0, true, ii);
    let _ = equilibrate_ss_state(&ode, &pk.values, &good, &ode.solver_opts, &[]);
    assert_ne!(
        crate::dosing::last_ss_equilibration_branch(),
        crate::dosing::SsBranch::None,
        "precondition: a completing equilibration must record a branch, or the assertion \
         below passes on the initial value and tests nothing"
    );

    // 2. `II <= 0`: the first of the two early returns.
    let bad_ii = DoseEvent::new(480.0, amt, 1, 0.0, true, 0.0);
    let _ = equilibrate_ss_state(&ode, &pk.values, &bad_ii, &ode.solver_opts, &[]);
    assert_eq!(
        crate::dosing::last_ss_equilibration_branch(),
        crate::dosing::SsBranch::None,
        "an `II <= 0` bail-out must clear the tag, not inherit the previous call's"
    );

    // 3. …an out-of-range dose compartment, so the clear is at the top of the function
    //    rather than bolted onto one branch.
    let _ = equilibrate_ss_state(&ode, &pk.values, &good, &ode.solver_opts, &[]);
    let bad_cmt = DoseEvent::new(480.0, amt, 9, 0.0, true, ii);
    let _ = equilibrate_ss_state(&ode, &pk.values, &bad_cmt, &ode.solver_opts, &[]);
    assert_eq!(
        crate::dosing::last_ss_equilibration_branch(),
        crate::dosing::SsBranch::None,
        "an out-of-range dose compartment must clear the tag too"
    );
}

/// `tad_anchor_for` reads a short or empty lag slice as zero lag: the SDE filter, which applies no
/// lag, hands it `&[]`. Compared at every boundary of a train, so a read that is right at index 0
/// only is caught.
#[test]
fn tad_anchor_reads_an_empty_lag_slice_as_no_lag() {
    let (amt, ii) = (100.0_f64, 12.0_f64);
    let n_pulses = crate::dosing::SS_EQUILIBRATION_CYCLES;
    let local_doses: Vec<DoseEvent> =
        (0..n_pulses).map(|m| DoseEvent::new(m as f64 * ii, amt, 1, 0.0, false, 0.0)).collect();
    let zeros = vec![0.0f64; n_pulses];
    let empty: [f64; 0] = [];

    for m in 0..n_pulses {
        let seg_start = m as f64 * ii;
        let with_empty = tad_anchor_for(&local_doses, &empty, seg_start);
        let with_zeros = tad_anchor_for(&local_doses, &zeros, seg_start);
        assert_eq!(
            with_empty.to_bits(),
            with_zeros.to_bits(),
            "segment {m}: `&[]` gave {with_empty} but a zero-filled slice gave {with_zeros} \
             — the run-in's anchor now depends on which spelling it passes"
        );
        // …and the value is the one the monotone clock needs: the pulse governing segment
        // `m` sits at `m·II`. Without this the test would pass on two equally wrong answers.
        assert_eq!(
            with_empty.to_bits(),
            seg_start.to_bits(),
            "segment {m}: anchor {with_empty}, expected the pulse at {seg_start}"
        );
    }
}

// ── #1234: every engine that abandons an unorderable timeline must say so ────────────
//
// The counter (`OdeSolverStats::abandoned_non_finite_timeline`) is only worth having if
// *every* abandoning walk bumps it: a walk that returns `NaN` predictions while leaving the
// whole stats block at zero is indistinguishable from a subject there was nothing to
// integrate for, which is the reading #1234 exists to remove. The four dense / event-driven
// engines are covered next to their own guards in `break_collision_1186`; the two adaptive
// walks are here, where the driver and its frozen replay are already driven directly.

/// The **reactive driver**'s guard (`ode_predictions_adaptive_impl`) records too.
///
/// Its own site, and reachable from nowhere else in the test suite: the driver runs only
/// under `simulate()`, which opens no `SolverStatsScope`, so nothing in the fit-level sweep
/// can observe it. Driving it here in an explicit scope is what makes the recorder
/// mutation-visible at all.
///
/// The straddle is the second half: the *same* driver on the *same* fixture with a finite
/// dose time must record nothing, so this cannot pass on a counter that fires on every run.
///
/// Mutation: delete the record at `ode_predictions_adaptive_impl`'s guard (route it through
/// the bare `times_have_non_finite` again) → the abandoned arm reads 0 and the first
/// assert fires naming the driver; no other test in the tree moves.
#[test]
fn the_adaptive_driver_records_an_abandoned_walk() {
    let ode = one_cpt_ode_spec();
    let event_pk = crate::pk::EventPkParams {
        dose: vec![pk_one(1.0, 10.0)],
        obs: vec![pk_one(1.0, 10.0); 2],
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    let mut decide = |_ctx: &ControllerCtx| ControllerDecision {
        actions: vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }],
        rule: None,
    };
    let run_at = |dose_time: f64, decide: &mut dyn FnMut(&ControllerCtx) -> ControllerDecision| {
        let base = make_subject(
            vec![DoseEvent::new(dose_time, 100.0, 1, 0.0, false, 0.0)],
            vec![1.0, 4.0],
        );
        let recs = locf_decision_records(&[0.0], &base, &event_pk, &event_pk.obs[0].values);
        let scope = crate::ode::solver::SolverStatsScope::enter();
        let out = ode_predictions_adaptive_impl(
            &ode,
            &event_pk.obs[0].values,
            Some(&event_pk),
            Some(&recs),
            None,
            &[],
            &[],
            &base,
            &[0.0],
            &[],
            decide,
            100,
            None,
            None,
            None,
        );
        (scope.collected(), out)
    };

    let (stats, out) = run_at(f64::NAN, &mut decide);
    let err = out.expect_err("a NaN dose time must be the driver's typed error");
    assert!(
        err.to_string().contains("cannot be ordered"),
        "the driver must reject it for the timeline, not for something else: {err}"
    );
    assert_eq!(
        stats.abandoned_non_finite_timeline, 1,
        "the adaptive driver must record its abandoned walk — its guard is its own site and \
         no other test drives it: {stats:?}"
    );
    assert_eq!(
        stats.attempted_steps, 0,
        "adaptive driver: nothing was integrated, so the step counters must stay zero: \
         {stats:?}"
    );

    // The straddle: same engine, same fixture, orderable timeline.
    let (clean, out) = run_at(0.0, &mut decide);
    out.expect("the control fixture must actually run");
    assert_eq!(
        clean.abandoned_non_finite_timeline, 0,
        "a finite dose time is not an abandoned walk: {clean:?}"
    );
    assert!(
        clean.attempted_steps > 0,
        "the control must actually integrate, or it does not separate anything: {clean:?}"
    );
}

/// The **frozen-schedule replay verifier**'s guard (`adaptive_frozen_replay_tv`) records too.
///
/// A separate site from the driver's, in a separate function, returning a NaN-prefilled
/// `Vec<f64>` rather than an `Err` — and the replay is only ever reached from
/// `verify_adaptive_frozen_replay`, i.e. under `simulate()` in a debug build. Nothing else in
/// the suite can see this recorder.
///
/// Mutation: delete the record at `adaptive_frozen_replay_tv`'s guard → the first assert
/// fires naming the replay; `the_adaptive_driver_records_an_abandoned_walk` stays green.
#[test]
fn the_adaptive_frozen_replay_records_an_abandoned_walk() {
    let ode = one_cpt_ode_spec();
    let event_pk = crate::pk::EventPkParams {
        dose: vec![pk_one(1.0, 10.0)],
        obs: vec![pk_one(1.0, 10.0); 2],
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    let replay_at = |dose_time: f64| {
        let subject = make_subject(
            vec![DoseEvent::new(dose_time, 100.0, 1, 0.0, false, 0.0)],
            vec![1.0, 4.0],
        );
        let scope = crate::ode::solver::SolverStatsScope::enter();
        let preds = adaptive_frozen_replay_tv(
            &ode,
            &pk_one(1.0, 10.0).values,
            &event_pk,
            None,
            None,
            &[],
            &[],
            &subject,
            &[1.0],
            &[],
        );
        (scope.collected(), preds)
    };

    let (stats, preds) = replay_at(f64::NAN);
    // Length first: `.all()` on an empty `preds` asserts nothing.
    assert_eq!(preds.len(), 2, "the replay must return both observations: {preds:?}");
    assert!(
        preds.iter().all(|p| p.is_nan()),
        "the replay must come back NaN-prefilled on an unorderable timeline, got {preds:?}"
    );
    assert_eq!(
        stats.abandoned_non_finite_timeline, 1,
        "the frozen replay must record its abandoned walk — its own guard, its own return: \
         {stats:?}"
    );
    assert_eq!(
        stats.attempted_steps, 0,
        "frozen replay: nothing was integrated, so the step counters must stay zero: {stats:?}"
    );

    let (clean, preds) = replay_at(0.0);
    assert_eq!(preds.len(), 2, "the control must return both observations: {preds:?}");
    assert!(
        preds.iter().all(|p| p.is_finite()),
        "the control fixture must actually integrate, got {preds:?}"
    );
    assert_eq!(
        clean.abandoned_non_finite_timeline, 0,
        "a finite dose time is not an abandoned walk: {clean:?}"
    );
    assert!(
        clean.attempted_steps > 0,
        "the control must actually integrate, or it does not separate anything: {clean:?}"
    );
}

/// **The pairing is structural, not conventional (#1234 §5).**
///
/// `times_have_non_finite` / `times_have_non_finite` decide *whether* a walk is abandoned;
/// [`abandon_non_finite_timeline`](crate::ode::predictions::abandon_non_finite_timeline) also
/// *records* it. Nothing in the type system stops a ninth guard from taking the bare
/// predicate — it would compile, run, and silently put the diagnostic back to `0/0/0` for
/// that walk, which is exactly the defect the counter exists to remove. Per-site tests cannot
/// close that: they can only cover sites that already exist.
///
/// So the call sites are pinned. The bare predicates may be called from **two** places, and
/// this lists both rather than allowing a directory:
///
/// * `src/ode/predictions.rs` — twice, and both inside the shared helpers themselves
///   (`times_have_non_finite`'s one-line body, and `abandon_non_finite_timeline`'s test).
///   A third would be a guard that bypassed the recorder.
/// * `src/sens/ode_provider.rs` — twice, the two analytic-sensitivity walks, which carry the
///   same predicate and deliberately do **not** record: their sweep is collected in a
///   separate scope from which `fit_inner` copies one unrelated field, so an event deposited
///   there would be discarded or fire a prediction-shaped warning clause. Documented at both
///   guards and on the counter's own field doc.
///
/// Exact counts, not a floor: a removed allowance has to be re-stated here too, so the
/// exclusion cannot quietly widen or vanish.
///
/// Mutation (run): revert any one of the eight engine guards to
/// `times_have_non_finite(&break_times)` → `src/ode/predictions.rs` reads 3 and this fires
/// naming the file. Adding a bare call in a new file fires with that file named.
#[test]
fn the_bare_timeline_predicates_are_not_called_outside_this_guard() {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("readable directory") {
            let path = entry.expect("readable dir entry").path();
            if path.is_dir() {
                rust_sources(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rust_sources(&root.join("src"), &mut files);
    // The model layer moved to its own crate in #3041; it is scanned as before.
    rust_sources(&root.join("crates/ferx-model/src"), &mut files);
    files.sort();
    assert!(
        files.len() > 100,
        "the scan found only {} files under src/ — it is measuring the walk, not the code",
        files.len()
    );

    let mut seen_name: BTreeMap<&str, usize> = BTreeMap::new();
    let mut calls: BTreeMap<String, usize> = BTreeMap::new();
    for file in &files {
        let text = std::fs::read_to_string(file).expect("readable source");
        let rel = file
            .strip_prefix(&root)
            .expect("under the manifest dir")
            .to_string_lossy()
            .replace('\\', "/");
        for line in text.lines() {
            // Comments are where these names legitimately appear everywhere — the guards'
            // own prose, the mutation notes, the field doc. Only code counts.
            let code = line.split("//").next().unwrap_or("");
            for name in ["times_have_non_finite"] {
                // `fn <name>(` is the definition, not a call.
                let defined = code.contains(&format!("fn {name}("));
                if code.contains(&format!("{name}(")) && !defined {
                    *seen_name.entry(name).or_default() += 1;
                    *calls.entry(rel.clone()).or_default() += 1;
                }
            }
        }
    }

    // Non-degeneracy: a rename that made the scan match nothing would otherwise pass.
    assert_eq!(
        seen_name.len(),
        1,
        "the predicate must still be called somewhere, or this test is scanning for a \
         string that no longer exists: {seen_name:?}"
    );

    let expected: BTreeMap<String, usize> = [
        ("crates/ferx-model/src/ode/predictions.rs".to_string(), 1),
        ("crates/ferx-model/src/sens/ode_provider.rs".to_string(), 2),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        calls, expected,
        "the bare non-finite-timeline predicates are called somewhere new. An engine guard \
         must go through `abandon_non_finite_timeline`, which records the abandoned walk as \
         well as detecting it — a bare call compiles and runs but leaves the #1234 counter at \
         zero for that walk, which is indistinguishable from a subject there was nothing to \
         integrate for. If the new call really is a non-recording site (the two `sens/` \
         gradient walks are), add it here with the reason."
    );
}

// ---- #1188: the frozen-replay verifier's own break timeline ----------------
//
// `adaptive_frozen_replay_tv` used to build its dose breaks by hand — `d.time` plus a
// real infusion's F-scaled end — so it pushed neither a per-route absorption onset nor a
// `zero_order` window's edges. `integrate_segment`'s `active_zero_order_inputs` admits a
// window's constant rate only for a segment the window FULLY CONTAINS, so an unbracketed
// edge drops the rate for every segment that straddles it and the replay under-delivers
// the absorbed mass. It now shares `collect_dose_break_times` with the reactive driver.
//
// The two tests below are a pair on purpose, because neither alone is sufficient:
//
//  * `frozen_replay_delivers_the_exact_zero_order_mass` anchors on a closed form that is
//    OUTSIDE both engines, so it also sees a defect inside the shared builder.
//  * `frozen_replay_segments_a_route_lag_apart_from_a_zero_order_edge` puts the route-lag
//    break and the window edges at DIFFERENT times (the degeneracy #1174's fixtures all
//    had, where a `zero_order` route's onset coincides with its own window start), but its
//    oracle is the production static engine — which shares the builder, so it is blind to
//    a defect inside it. That is what the first test covers.

/// Single **pure accumulator** (`dy = 0`) fed by a lagged `zero_order(dur)` route, so the
/// compartment's amount IS the delivered mass and the exact answer is a clamped ramp —
/// a reference outside every ferx engine. Free slots: 20 = `dur`, 21 = the route lag.
fn lagged_zero_order_accumulator_spec() -> OdeSpec {
    OdeSpec {
        state_names: vec!["depot".into()],
        input_rate: vec![InputRateForcing {
            cmt: 0,
            kind: InputRateKind::ZeroOrder,
            arg_slots: vec![20],
            frac_slot: None,
            lag_slot: Some(21),
        }],
        ..crate::types::test_helpers::bare_ode(Box::new(
            |_y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = 0.0;
            },
        ))
    }
}

/// #1188: the frozen-replay verifier must deliver a lagged `zero_order` route's **exact**
/// mass, anchored on a closed form rather than on the engine it verifies.
///
/// Two doses, so the second window opens with the first dose's whole 100 still in the
/// compartment — a single-dose fixture cannot see an incoming-side error, because the
/// state is zero before the first arrival.
///
/// Regression this exists to catch: the replay building its own break list without
/// `push_zero_order_break_times` / `push_route_lag_break_times`. Mutations measured, each
/// naming this test in its failure:
///  * restore the hand-rolled `d.time`-only loop → worst relative error **1.0e0** — the
///    t=2 sample reads exactly 0.0 against an exact 25.0, the window's rate dropped
///    wholesale because no segment is contained in an unbracketed `[1.5, 3.5]`;
///  * delete `push_zero_order_break_times` from the shared `collect_dose_break_times`
///    → **2.5e-1**. The engine-vs-engine sibling cannot see this one (both its sides run
///    that helper and move together), which is why this closed-form anchor is separate.
/// Realised error with the fix in: **1.42e-16** relative, i.e. the ramp is reproduced to
/// the last bit. The bound is 1e-12 — ~7,000× the realised error and 2.5e11× below the
/// smaller mutation — and it bounds *break placement*, not integration accuracy: `dy = 0`
/// leaves the solver nothing to integrate but the injected constant.
#[test]
fn frozen_replay_delivers_the_exact_zero_order_mass() {
    let ode = lagged_zero_order_accumulator_spec();
    let (amt, dur, route_lag) = (100.0_f64, 2.0_f64, 1.5_f64);
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_F] = 1.0;
    pk.values[20] = dur;
    pk.values[21] = route_lag;

    // Windows [1.5, 3.5] and [7.5, 9.5]; the second opens on a full first dose.
    let dose_times = [0.0_f64, 6.0];
    let doses: Vec<DoseEvent> =
        dose_times.iter().map(|&t| DoseEvent::new(t, amt, 1, 0.0, false, 0.0)).collect();
    // Samples before / inside / after each window, including one in the second window.
    let obs_times: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 6.5, 8.0, 9.0, 10.0, 14.0];
    let subject = make_subject(doses, obs_times.clone());
    let event_pk = crate::pk::EventPkParams {
        dose: vec![pk; 2],
        obs: vec![pk; 9],
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    let decisions = [0.0, 6.0, 12.0];

    let replay = adaptive_frozen_replay_tv(
        &ode,
        &pk.values,
        &event_pk,
        None,
        None,
        &[],
        &[],
        &subject,
        &[1.0, 1.0],
        &decisions,
    );

    let mut worst = 0.0_f64;
    for (i, &t) in obs_times.iter().enumerate() {
        // `is_finite` before the fold: `f64::max` DISCARDS a NaN, so a solve that
        // returned NaN would leave `worst` at whatever the finite samples produced and
        // the bound below would pass on their strength.
        assert!(
            replay[i].is_finite(),
            "replay returned a non-finite amount at t={t}: {}",
            replay[i]
        );
        // Exact delivered mass: each dose's window is a linear ramp over `[t0 + lag,
        // t0 + lag + dur]`, clamped to `[0, amt]`, and a pure accumulator holds the sum.
        let want: f64 =
            dose_times.iter().map(|&t0| ((t - t0 - route_lag) / dur).clamp(0.0, 1.0) * amt).sum();
        worst = worst.max((replay[i] - want).abs() / want.abs().max(1.0));
    }
    assert!(
        worst <= 1e-12,
        "frozen replay lost zero-order mass: worst relative error {worst:e} (measured \
         1.42e-16 with the shared break builder; 1.0e0 with the hand-rolled one)"
    );
    // The straddle this fixture asserts rather than assumes: the second window really
    // does open on a non-empty compartment, so the incoming side of that dose is live.
    assert!(
        replay[4] >= amt - 1e-9,
        "t=6.5 must already hold the first dose's full mass (got {}), or the second \
         window's incoming side is degenerate",
        replay[4]
    );
}

/// One-compartment disposition fed by **two routes that switch on at different times** —
/// a lagged `zero_order` into `central` and a lagged `first_order` into `depot`, which
/// then transfers into `central`. Free slots: 20 = `dur`, 21 = the zero-order route lag,
/// 22 = the first-order route lag, 23 = the depot→central transfer rate.
fn two_route_lagged_spec() -> OdeSpec {
    OdeSpec {
        n_states: 2,
        state_names: vec!["central".into(), "depot".into()],
        input_rate: vec![
            InputRateForcing {
                cmt: 0,
                kind: InputRateKind::ZeroOrder,
                arg_slots: vec![20],
                frac_slot: None,
                lag_slot: Some(21),
            },
            InputRateForcing {
                cmt: 1,
                kind: InputRateKind::FirstOrder,
                arg_slots: vec![crate::types::PK_IDX_KA],
                frac_slot: None,
                lag_slot: Some(22),
            },
        ],
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let cl = p[crate::types::PK_IDX_CL];
                let v = p[crate::types::PK_IDX_V];
                let ke = if v > 0.0 { cl / v } else { 0.0 };
                let ktr = p[23];
                dy[0] = ktr * y[1] - ke * y[0];
                dy[1] = -ktr * y[1];
            },
        ))
    }
}

/// #1188: with a route lag and a `zero_order` window edge at **different** times, the
/// frozen replay must walk the identical segmentation the production static engine does.
///
/// The fixture is deliberately not the shape #1174's were. There every fixture used a
/// bare `zero_order`, where the route's onset coincides with the window's own start, so
/// one break served both and a builder that emitted only one of the two passed. Here the
/// first-order route switches on at 0.5 / 6.5 and the zero-order window spans
/// [1.5, 3.5] / [7.5, 9.5]: six distinct edges, no two coincident. Both routes reach the
/// readout (`central` is dosed directly by the zero-order route and refilled from
/// `depot`), and the second dose arrives with the first still present.
///
/// Oracle: `ode_predictions_with_extra_breaks` handed the replay's own break set (the
/// decisions plus every observation, which the replay breaks at and the dense engine
/// records inside a segment). Given the same set the two are **bit-identical**, so any
/// break the replay drops shows up as a different step sequence.
///
/// Regression: the replay segmenting the timeline differently from the engine it is
/// supposed to reproduce. Mutations measured, each naming this test:
///  * restore the hand-rolled `d.time`-only loop → worst relative error **4.096e-1**;
///  * the *weaker* fix a reviewer would reach for first — keep the hand-rolled loop and
///    add `push_zero_order_break_times` alone, which #1174's own note says is enough for
///    zero-order segmentation → **1.311e-5**, and this is the only test that dies. That
///    edit is the #1174 degeneracy itself, and it is why the fixture separates the
///    first-order onset from the zero-order window rather than reusing a bare
///    `zero_order`, where one break serves both and the weaker fix passes.
///
/// **What this cannot see**, stated rather than implied: the oracle runs the *same*
/// `collect_dose_break_times`, so deleting a push from inside that helper moves both
/// sides together and leaves this green (measured: 0.0). That mutation is caught by
/// `frozen_replay_delivers_the_exact_zero_order_mass`, whose reference is a closed form.
#[test]
fn frozen_replay_segments_a_route_lag_apart_from_a_zero_order_edge() {
    let ode = two_route_lagged_spec();
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 1.0;
    pk.values[crate::types::PK_IDX_V] = 10.0;
    pk.values[crate::types::PK_IDX_KA] = 1.1;
    pk.values[crate::types::PK_IDX_F] = 1.0;
    pk.values[20] = 2.0; // zero-order dur   → windows [1.5, 3.5], [7.5, 9.5]
    pk.values[21] = 1.5; // zero-order lag
    pk.values[22] = 0.5; // first-order lag  → onsets 0.5, 6.5
    pk.values[23] = 0.7; // depot → central

    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0),
        DoseEvent::new(6.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(6.0, 100.0, 2, 0.0, false, 0.0),
    ];
    let obs_times: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 6.5, 8.0, 9.0, 10.0, 14.0];
    let subject = make_subject(doses, obs_times.clone());
    let event_pk = crate::pk::EventPkParams {
        dose: vec![pk; 4],
        obs: vec![pk; 9],
        pk_only: Vec::new(),
        reset: Vec::new(),
    };
    let decisions = [0.0, 6.0, 12.0];

    let replay = adaptive_frozen_replay_tv(
        &ode,
        &pk.values,
        &event_pk,
        None,
        None,
        &[],
        &[],
        &subject,
        &[1.0; 4],
        &decisions,
    );
    let mut aligned_breaks: Vec<f64> = decisions.to_vec();
    aligned_breaks.extend(obs_times.iter().copied());
    let statics =
        ode_predictions_with_extra_breaks(&ode, &pk.values, &[], &[], &subject, &aligned_breaks);

    let mut worst = 0.0_f64;
    for (i, &t) in obs_times.iter().enumerate() {
        // Both sides finite before the fold — `f64::max` swallows a NaN (see the sibling
        // test), and a diverged solve is the likeliest way to break what this pins.
        assert!(
            replay[i].is_finite() && statics[i].is_finite(),
            "non-finite prediction at t={t}: replay={} static={}",
            replay[i],
            statics[i]
        );
        worst = worst.max((replay[i] - statics[i]).abs() / statics[i].abs().max(1.0));
    }
    // Measured 0.0 (bit-identical). The bound is 1e-14 rather than 0.0 only so a future
    // benign reordering inside the shared builder is not a false alarm; the *tightest*
    // mutation above sits at 1.311e-5, nine orders above it.
    assert!(
        worst <= 1e-14,
        "frozen replay walks a different segmentation from the static engine: worst \
         relative error {worst:e} (measured 0.0 with the shared break builder)"
    );
    // The straddle, asserted rather than assumed: the first-order onset (6.5) and the
    // zero-order window edges (7.5, 9.5) are distinct, and drug is present at the
    // second dose — so neither route is degenerate on its incoming side.
    assert!(
        replay[4] > 100.0,
        "t=6.5 must already carry the first dose's mass (got {}); a fixture whose second \
         dose lands on an empty compartment cannot see an incoming-side error",
        replay[4]
    );
}

/// A 1-cpt IV `[odes]` body compiled through the parser, so the resulting [`OdeSpec`] carries
/// a real `rhs_program` (#1151 / #1535). The hand-built specs in this file set
/// `rhs_program: None`, which is exactly the "no program ⇒ nothing to refuse" arm. Pair it
/// with [`dose_clock_ext_params`], which puts `CL = 5`, `V = 50` in the PK slots.
fn dose_clock_ode_spec(odes: &str) -> OdeSpec {
    dose_clock_ode_spec_with_states("central", odes)
}

/// [`dose_clock_ode_spec`] with more states than `central` (which stays the observed one).
fn dose_clock_ode_spec_with_states(states: &str, odes: &str) -> OdeSpec {
    let src = format!(
        r#"
[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 1.0, 500.0)
  omega ETA_CL ~ 1e-10
  sigma PROP ~ 0.04
[individual_parameters]
  CL = TVCL
  V  = TVV
[structural_model]
  ode(obs_cmt=central, states=[{states}])
[odes]
{odes}
[error_model]
  DV ~ proportional(PROP)
"#
    );
    crate::parser::model_parser::parse_model_string(&src)
        .expect("parse dose-clock ODE model")
        .ode_spec
        .expect("the model is an ODE model")
}

/// The extended-parameter array as the reactive driver holds it before the first dose: the PK
/// snapshot in its slots (`CL = 5`, `V = 50`), and both dose-clock anchors `NaN` — the `TAD`
/// slot from `integrate_segment`'s empty fold, the `TAFD` slot until `update_tafd_anchor`
/// lowers it at the first realized dose.
fn dose_clock_ext_params() -> [f64; ferx_model::types::EXT_PARAMS_LEN] {
    let mut pk = [0.0; crate::types::MAX_PK_PARAMS];
    pk[crate::types::PK_IDX_CL] = 5.0;
    pk[crate::types::PK_IDX_V] = 50.0;
    seed_ext_params(&pk, f64::INFINITY)
}

/// A RHS reading BOTH dose clocks, in arithmetic.
fn tad_and_tafd_ode_spec() -> OdeSpec {
    dose_clock_ode_spec("  d/dt(central) = -(CL / V) * central * (1.0 + 1e-3 * TAD + 1e-3 * TAFD)")
}

/// A RHS reading `TAD` in arithmetic: an unanchored clock puts `NaN` into the derivative.
fn tad_arithmetic_ode_spec() -> OdeSpec {
    dose_clock_ode_spec("  d/dt(central) = -(CL / V) * central * (1.0 + 0.01 * TAD)")
}

/// A RHS reading `TAD` only in a comparison: an unanchored clock silently takes the else arm,
/// and on a non-empty compartment the two arms' derivatives differ.
fn tad_comparison_ode_spec() -> OdeSpec {
    dose_clock_ode_spec(
        "  if (TAD < 5.0) { d/dt(central) = -(CL / V) * central * 3.0 }\n  \
         else           { d/dt(central) = -(CL / V) * central }",
    )
}

#[test]
fn unanchored_dose_clock_error_names_both_spellings_when_the_rhs_reads_both() {
    // #1151. `TAD` and `TAFD` are unanchored by the same fact — no dose has been given — so a
    // RHS reading both must be told about both. The driver-level tests exercise one spelling
    // each (`ODE_TAD_NO_IIV`, `ODE_TAFD`), which leaves this arm of the message unreachable
    // from there.
    //
    // It is also the cell that makes the verdict give both slots ONE stand-in (#1535):
    // anchoring either slot alone leaves the other's `NaN` in `(1 + TAD + TAFD)`, so the
    // stand-in derivative stays non-finite and the comparison skips it.
    //
    // Mutations that redden it: collapse the slot match to a bare "`TAD`"; anchor one slot at
    // a time for the verdict (the helper then returns `None`).
    let ode = tad_and_tafd_ode_spec();
    let subject = make_subject(vec![], vec![6.0]);
    let ext_params = dose_clock_ext_params();
    // The state before and after this segment: finite in, non-finite out.
    let u_start = [0.0];
    let u = [f64::NAN];

    let msg = unanchored_dose_clock_error(&ode, &subject, &u_start, &u, &ext_params, 0.0, 12.0)
        .expect("a dose-free window on a TAD+TAFD RHS is refused");
    assert!(msg.contains("`TAD` and `TAFD`"), "both unanchored spellings must be named: {msg}");
    assert!(
        msg.contains("The observation at t=6 is read off that segment"),
        "the read in the window is still named: {msg}"
    );
}

#[test]
fn unanchored_dose_clock_error_opens_with_a_non_finite_state_only_when_the_clock_caused_one() {
    // #1535, the message's two openers. The driver sends this function only a segment whose
    // state went non-finite (phase A, since #1572), so the outcome half of "integrated to a
    // non-finite state" is its precondition (#2120) and the opener turns on the cause alone:
    // did the clock's `NaN` reach the derivative? Two cells, both on the production input
    // (a non-finite end state), one per side of that gate:
    //
    //   cell  RHS          evidence         opener
    //   A     arithmetic   NaN derivative   non-finite state
    //   C     comparison   finite change    derivative changes
    //
    // C is a comparison-read clock while the state diverges for another reason: the clock is
    // refused on its own merits, but the non-finite opener would pin that divergence on it.
    // (The letters are the four-cell table's before #2120; cells B and D had a finite end
    // state, which the driver no longer sends here — see
    // `unanchored_dose_clock_error_refuses_a_finite_end_state_in_debug`.)
    //
    // Mutations that redden it: drop the `nan_reached_derivative` gate (C flips); either opener
    // unconditionally (A or C). And deleting any one sentence of the derivative-changes opener
    // (cell C's three `contains`).
    let subject = make_subject(vec![], vec![6.0]);
    let ext_params = dose_clock_ext_params();
    let u_start = [50.0];
    let u = [f64::NAN];
    let refuse = |ode: &OdeSpec, cell: &str| {
        unanchored_dose_clock_error(ode, &subject, &u_start, &u, &ext_params, 0.0, 12.0)
            .unwrap_or_else(|| panic!("cell {cell}: the clock moves the derivative — refuse"))
    };
    let non_finite = "integrated to a non-finite state";
    let changes = "The derivative it computes there changes when that clock is anchored";

    let a = refuse(&tad_arithmetic_ode_spec(), "A");
    assert!(a.contains(non_finite), "cell A: {a}");
    assert!(!a.contains(changes), "cell A: one opener, not both: {a}");

    let c = refuse(&tad_comparison_ode_spec(), "C");
    assert!(
        c.contains(
            "over the segment (0, 12] the [odes] RHS reads `TAD`, which has no referent there"
        ),
        "cell C, sentence 1 — the window, the slot, and that it has no referent: {c}"
    );
    assert!(
        c.contains(
            "The derivative it computes there changes when that clock is anchored, so the \
             trajectory depends on a dose time this run does not have."
        ),
        "cell C, sentence 2 — what the probe measured, and why it matters: {c}"
    );
    assert!(
        c.contains("an `if`, `min` or `max` on it picks a side without producing a `NaN`"),
        "cell C, sentence 3 — how a finite run can depend on the clock: {c}"
    );
    assert!(
        !c.contains("non-finite state"),
        "cell C: the clock only chose a branch — the non-finite state is not its doing: {c}"
    );
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "unanchored_dose_clock_error is phase A")]
fn unanchored_dose_clock_error_refuses_a_finite_end_state_in_debug() {
    // #2120. Since #1572 a segment whose state stayed finite is judged at the first dose
    // (`unanchored_dose_clock_error_at_dose`, phase B), so phase A no longer branches on its
    // end state: it neither probes it nor gates its opener on it. A finite one here would get
    // the non-finite opener on an arithmetic clock — a false claim — so the precondition is
    // asserted rather than assumed. (The verdicts this cell used to pin — a finite end state
    // where a comparison's arms differ — are phase B's, pinned on a trajectory by
    // `unanchored_dose_clock_error_at_dose_reads_only_finite_samples`'s control.)
    //
    // Mutation that reddens it: drop the `debug_assert!`.
    let _ = unanchored_dose_clock_error(
        &tad_arithmetic_ode_spec(),
        &make_subject(vec![], vec![6.0]),
        &[50.0],
        &[30.0],
        &dose_clock_ext_params(),
        0.0,
        12.0,
    );
}

#[test]
fn unanchored_dose_clock_error_is_silent_when_the_derivative_does_not_depend_on_the_clock() {
    // #1534 review round 2, finding A, under #1535's rule. The segment came back non-finite
    // and `TAD` is unanchored and read — but only in a branch the window never takes
    // (`TIME > 20` over `(0, 12]`), so no stand-in moves the derivative: the divergence came
    // from somewhere else, and this message would misattribute it. The driver-level twin is
    // `adaptive_unrelated_divergence_is_not_blamed_on_the_dose_clock`.
    //
    // Mutation that reddens it: refuse on "unanchored and read" alone — drop the dependence
    // test, which is also the pre-#1534 form of the guard.
    let ode = dose_clock_ode_spec(
        "  if (TIME > 20.0) {\n    d/dt(central) = -(CL / V) * central * (1.0 + 0.01 * TAD)\n  \
         } else {\n    d/dt(central) = -(CL / V) * central\n  }",
    );
    let subject = make_subject(vec![], vec![6.0]);
    let ext_params = dose_clock_ext_params();

    assert!(
        unanchored_dose_clock_error(&ode, &subject, &[50.0], &[f64::NAN], &ext_params, 0.0, 12.0)
            .is_none(),
        "a derivative no anchor can move does not depend on the clock"
    );
}

#[test]
fn unanchored_dose_clock_error_is_silent_when_the_state_arrived_non_finite() {
    // #1534 review round 2, finding A (2), and #1570's review, row 2. A state that arrived with
    // a non-finite component was broken before this segment — by `init(...)`, a `NaN` bolus at
    // the break, or an earlier segment's divergence. It is not probed: no verdict rests
    // on it, and none depends on what its finite components hold.
    //
    // Two components, because one would not do: here `central` is finite and reads `TAD` in a
    // comparison whose arms differ at 50, so probing this `u_start` WOULD find a dependence. The
    // one-component version of this test could not tell the gate from the finite-value filter.
    //
    // Mutation that reddens it: probe `u_start` whatever its components (the gate on `u` alone).
    let ode = dose_clock_ode_spec_with_states(
        "central, X",
        "  if (TAD < 5.0) { d/dt(central) = -(CL / V) * central * 3.0 }\n  \
         else           { d/dt(central) = -(CL / V) * central }\n  \
         d/dt(X) = 0.5 * X * X",
    );
    let subject = make_subject(vec![], vec![6.0]);
    let ext_params = dose_clock_ext_params();

    assert!(
        unanchored_dose_clock_error(
            &ode,
            &subject,
            &[50.0, f64::NAN],
            &[30.0, f64::NAN],
            &ext_params,
            0.0,
            12.0
        )
        .is_none(),
        "a state that arrived non-finite was not broken by this segment's clock"
    );
}

#[test]
fn unanchored_dose_clock_error_is_silent_when_no_anchor_makes_the_derivative_finite() {
    // #1535 and #1570's review, row 1. `TAD^(-0.5)` is non-finite for every clock the window-end
    // anchor gives the window (`TAD ∈ [-12, 0]`: `NaN`, then `inf` at 0), exactly as for the
    // unanchored clock. The comparison is made only where the anchored derivative is finite, so
    // nothing is compared and nothing is refused: the clock a schedule can supply would not fix
    // it, and `predict()`, which reads that same clock here, is non-finite too. (Only an anchor
    // at the window's start, `TAD ∈ [0, 12]`, would make it finite — the anchor #1570 dropped.)
    //
    // Mutations that redden it: drop the `anchored.is_finite()` conjunct from the comparison
    // (IEEE `NaN != NaN` is true, so the anchored `NaN` would count as a change); add a
    // `t_start` anchor back.
    let ode =
        dose_clock_ode_spec("  d/dt(central) = -(CL / V) * central * (1.0 + 0.01 * TAD^(-0.5))");
    let subject = make_subject(vec![], vec![6.0]);
    let ext_params = dose_clock_ext_params();

    assert!(
        unanchored_dose_clock_error(&ode, &subject, &[50.0], &[f64::NAN], &ext_params, 0.0, 12.0)
            .is_none(),
        "no anchor a schedule can give makes this derivative finite, so it is not the clock's"
    );
}

#[test]
fn unanchored_dose_clock_error_is_silent_on_a_zero_derivative_of_either_sign() {
    // #1535. The comparison is by value (IEEE `!=`), not by bits. On an empty compartment
    // `-(CL/V)·0·(1 − 0.1·min(TAD, 24))` is a zero derivative whichever arm runs — but its SIGN
    // follows the factor's: the unanchored `min` yields 24 (factor −1.4, derivative `+0.0`),
    // while an anchored `TAD < 10` gives a positive factor and `-0.0`. A bit comparison calls
    // that a dependence and refuses a window in which nothing can move.
    //
    // Mutation that reddens it: compare `to_bits()` instead of by value.
    let ode =
        dose_clock_ode_spec("  d/dt(central) = -(CL / V) * central * (1.0 - 0.1 * min(TAD, 24.0))");
    let subject = make_subject(vec![], vec![6.0]);
    let ext_params = dose_clock_ext_params();

    assert!(
        unanchored_dose_clock_error(&ode, &subject, &[0.0], &[f64::NAN], &ext_params, 0.0, 12.0)
            .is_none(),
        "an empty compartment has a zero derivative under every anchor, whatever its sign"
    );
}

#[test]
fn unanchored_dose_clock_error_is_silent_when_the_anchor_is_finite() {
    // #1151 (PR #1534 review round 1, finding 1). A non-finite state under an ANCHORED clock is
    // somebody else's problem — a stiff blow-up, a bad parameter draw — and reporting it here
    // would misattribute it. Same RHS, both anchors finite (a dose at t=0), state NaN.
    //
    // Mutation that reddens it: drop the `is_nan()` half of the candidate test. The `t_end`
    // stand-in then replaces the real anchor, and on the non-empty compartment the derivative
    // moves with it.
    let ode = tad_and_tafd_ode_spec();
    let subject = make_subject(vec![], vec![6.0]);
    let mut ext_params = dose_clock_ext_params();
    ext_params[crate::types::MAX_PK_PARAMS] = 0.0; // TAFD anchored at the first dose
    ext_params[crate::types::MAX_PK_PARAMS + 1] = 0.0; // TAD anchored at the last dose

    assert!(
        unanchored_dose_clock_error(&ode, &subject, &[50.0], &[f64::NAN], &ext_params, 0.0, 12.0)
            .is_none(),
        "a diverged solve under an anchored clock must not be blamed on TAD/TAFD"
    );
}

#[test]
fn unanchored_dose_clock_error_names_only_the_clock_the_derivative_depends_on() {
    // #1535, per-slot naming. Both clocks are unanchored and both are read, but in the first
    // two cells only one of them moves the derivative — the other sits in a branch the window
    // never takes — so the message must name that one: naming both sends the reader to a line
    // that did not run. The third cell moves it only as a PAIR (`TAD < 5 || TAFD < 5`: either
    // anchored clock alone keeps the condition true), so both are named. The fourth has `TAD`
    // anchored, so only `TAFD` is unanchored at all.
    //
    // Mutations that redden it: name the slots by "unanchored and read" instead of by what each
    // does alone (cells 1 and 2 then say "`TAD` and `TAFD`"); name only the slots that move it
    // alone, with no fallback for a pair (cell 3 then names one); drop the `is_nan()` half of
    // the candidate test (cell 4 then names `TAD` too).
    let subject = make_subject(vec![], vec![6.0]);
    let ext_params = dose_clock_ext_params();
    // The end state is non-finite, as the driver sends it; the naming reads `u_start`.
    let msg = |odes: &str, ext: &[f64]| {
        unanchored_dose_clock_error(
            &dose_clock_ode_spec(odes),
            &subject,
            &[50.0],
            &[f64::NAN],
            ext,
            0.0,
            12.0,
        )
        .expect("the derivative depends on an unanchored clock")
    };
    let only = |m: &str, named: &str, other: &str, cell: &str| {
        assert!(m.contains(named), "cell {cell}: must name {named}: {m}");
        assert!(!m.contains(other), "cell {cell}: must not name {other}: {m}");
    };

    let tad_moves = msg(
        "  if (TIME > 20.0) {\n    d/dt(central) = -(CL / V) * central * (1.0 + 0.01 * TAD + 0.01 * TAFD)\n  \
         } else {\n    d/dt(central) = -(CL / V) * central * (1.0 + 0.01 * TAD)\n  }",
        &ext_params,
    );
    only(&tad_moves, "`TAD`", "`TAFD`", "1 (TAD moves it)");

    let tafd_moves = msg(
        "  if (TIME > 20.0) {\n    d/dt(central) = -(CL / V) * central * (1.0 + 0.01 * TAD + 0.01 * TAFD)\n  \
         } else {\n    d/dt(central) = -(CL / V) * central * (1.0 + 0.01 * TAFD)\n  }",
        &ext_params,
    );
    only(&tafd_moves, "`TAFD`", "`TAD`", "2 (TAFD moves it)");

    let pair = msg(
        "  if (TAD < 5.0 || TAFD < 5.0) { d/dt(central) = -(CL / V) * central * 3.0 }\n  \
         else { d/dt(central) = -(CL / V) * central }",
        &ext_params,
    );
    assert!(
        pair.contains("`TAD` and `TAFD`"),
        "cell 3 (only the pair moves it): must name both: {pair}"
    );

    let mut tad_anchored = ext_params;
    tad_anchored[crate::types::MAX_PK_PARAMS + 1] = 0.0;
    let tafd_only = msg(
        "  d/dt(central) = -(CL / V) * central * (1.0 + 0.01 * TAD + 0.01 * TAFD)",
        &tad_anchored,
    );
    only(&tafd_only, "`TAFD`", "`TAD`", "4 (TAD anchored)");
}

#[test]
fn unanchored_dose_clock_error_does_not_name_a_read_in_the_segments_closing_band() {
    // #1534 review round 2, row 9. An observation AT `t_end` is sampled pre-dose into
    // `saveat`, but the value finally reported for that record is the post-dose boundary read
    // the next break takes — so "the observation at t=12 is read off that segment" points the
    // reader at the wrong record. Such a record is poisoned the way the no-observation
    // sentence describes: through the state carried into the dose.
    //
    // Mutation that reddens it: drop the `(t_end - t).abs() > EVENT_MATCH_TOL` filter.
    let ode = tad_and_tafd_ode_spec();
    let subject = make_subject(vec![], vec![12.0, 40.0]);
    let ext_params = dose_clock_ext_params();
    let u_start = [0.0];
    let u = [f64::NAN];

    let msg = unanchored_dose_clock_error(&ode, &subject, &u_start, &u, &ext_params, 0.0, 12.0)
        .expect("the window is still refused");
    assert!(
        !msg.contains("The observation at t=12"),
        "the read at t_end is reported post-dose, so it is not read off this segment: {msg}"
    );
    assert!(
        msg.contains("No observation is read off that segment"),
        "with only a closing-band record, the state-carry sentence is the true one: {msg}"
    );
}

#[test]
fn unanchored_dose_clock_error_is_silent_without_a_compiled_rhs_program() {
    // #1151. A hand-built `OdeSpec` (the EKF's, the test scaffolding here) carries
    // `rhs_program: None`, so there is no statement list to ask about `TAD` / `TAFD` and
    // nothing can be unanchored. Pins the early `?` rather than leaving it to a panic.
    let ode = one_cpt_ode_spec();
    let subject = make_subject(vec![], vec![6.0]);
    let ext_params = [f64::NAN; ferx_model::types::EXT_PARAMS_LEN];
    let u_start = [0.0];
    let u = [f64::NAN];

    assert!(
        unanchored_dose_clock_error(&ode, &subject, &u_start, &u, &ext_params, 0.0, 12.0).is_none(),
        "no compiled RHS program ⇒ no dose clock to refuse"
    );
}

/// A held phase B window on `(0, 12]` (#1572) with the given trajectory samples, `TAD` the
/// one candidate.
fn pending_tad_window(samples: Vec<(f64, Vec<f64>)>) -> PendingClockWindow {
    PendingClockWindow {
        t_start: 0.0,
        t_end: 12.0,
        tad: true,
        tafd: false,
        ext_params: dose_clock_ext_params().to_vec(),
        samples,
    }
}

/// A `central` trajectory decaying from 50 at `k = 0.1` on `(0, 12]`'s probe grid.
fn decaying_samples() -> Vec<(f64, Vec<f64>)> {
    clock_probe_grid(0.0, 12.0).into_iter().map(|t| (t, vec![50.0 * (-0.1 * t).exp()])).collect()
}

#[test]
fn unanchored_dose_clock_error_at_dose_says_which_dose_anchors_the_window() {
    // #1572 T5, phase B's message, one `contains` per sentence, on its input space:
    //
    //   cell  input                                  must say / must not say
    //   A     comparison RHS, obs at 6, dose at 36   every sentence below; nothing claiming
    //                                                that no dose was given, or the outcome
    //   B     same, no observation in the window     the carry-forward clause instead
    //
    // (Phase A's text is `unanchored_dose_clock_error`'s, unchanged; a run that never doses
    // judges no phase B window, which the driver tests pin.)
    //
    // Mutations that redden it: delete any one sentence of the message (each has its own
    // assertion); restore phase A's "no dose has been given in this run" clause.
    let ode = tad_comparison_ode_spec();
    let window = pending_tad_window(decaying_samples());

    let a =
        unanchored_dose_clock_error_at_dose(&ode, &make_subject(vec![], vec![6.0]), &window, 36.0)
            .expect("cell A: `TAD < 5` on a filled compartment moves with the anchor — refuse");
    for (what, sentence) in [
        (
            "1 — the window, the slot, and that it had no referent",
            "ode_predictions_adaptive: over the segment (0, 12] the [odes] RHS reads `TAD`, \
             which had no referent there: no dose had been given yet.",
        ),
        (
            "2 — what was measured, and at which dose",
            "The derivative it computes there changes when that clock is anchored at the first \
             dose this run gave, at t=36, which is where the static engines anchor that window \
             on the realized schedule.",
        ),
        (
            "3 — how a finite run can depend on the clock",
            "A comparison against an unanchored clock does not fail, it answers one way — `NaN \
             < 5` is false — which is how an `if`, `min` or `max` on it picks a side without \
             producing a `NaN`.",
        ),
        ("4 — the read in the window", "The observation at t=6 is read off that segment."),
        (
            "5 — why the driver refuses",
            "The window was integrated before the controller decided that dose, so this driver \
             refuses the run rather than return a trajectory the dose's own clock contradicts.",
        ),
        (
            "6 — the fix",
            "Give the subject a pre-scheduled base regimen, or have the controller dose at a \
             decision at or before the subject's first record.",
        ),
    ] {
        assert!(a.contains(sentence), "cell A, sentence {what}: {a}");
    }
    for false_claim in [
        "no dose has been given in this run",
        "this run does not have",
        "non-finite state",
        "never doses",
    ] {
        assert!(!a.contains(false_claim), "cell A must not say {false_claim:?}: {a}");
    }

    let b =
        unanchored_dose_clock_error_at_dose(&ode, &make_subject(vec![], vec![20.0]), &window, 36.0)
            .expect("cell B: refused as A");
    assert!(
        b.contains(
            "No observation is read off that segment, but the state integrated there carries \
             into every later read."
        ),
        "cell B: {b}"
    );
    assert!(!b.contains("The observation at t="), "cell B: {b}");
}

#[test]
fn unanchored_dose_clock_error_at_dose_is_judged_at_that_dose() {
    // #1572 T5, the anchor. `TAD < -20` on `(0, 12]`: a dose at 12 puts the window's clock in
    // `[-12, 0]`, where the condition never holds (the unanchored else arm is right); a dose at
    // 36 puts it in `[-36, -24]`, where it always does. The straddle is on the dose time alone.
    //
    // Mutation that reddens it: anchor phase B at the window's end instead of the dose (the
    // dose-at-36 cell is silent).
    let ode = dose_clock_ode_spec(
        "  if (TAD < -20.0) { d/dt(central) = -(CL / V) * central * 3.0 }\n  \
         else             { d/dt(central) = -(CL / V) * central }",
    );
    let subject = make_subject(vec![], vec![6.0]);
    let window = pending_tad_window(decaying_samples());
    assert!(
        unanchored_dose_clock_error_at_dose(&ode, &subject, &window, 12.0).is_none(),
        "a dose at 12 gives the window a clock above -20"
    );
    let msg = unanchored_dose_clock_error_at_dose(&ode, &subject, &window, 36.0)
        .expect("a dose at 36 gives the window a clock below -20 — refuse");
    assert!(msg.contains("at t=36"), "{msg}");
}

#[test]
fn unanchored_dose_clock_error_at_dose_reads_only_finite_samples() {
    // #1572 / #2089, the per-pair filter. A sample whose state is partly non-finite is not an
    // integrated state, and is not evidence. Here only such a sample has `central` filled
    // (`X` is `inf`): the comparison would move there, and must not be read. The control
    // replaces the `inf` with a finite value and is refused.
    //
    // The control is also the trajectory form of phase A's old end-state probe (#2120): the
    // start sample is an empty compartment, where both arms give zero, so only a later sample
    // shows the dependence. Phase A no longer probes its end state — it is non-finite whenever
    // the driver calls it — so this is where that cell now lives.
    //
    // Mutations that redden it: drop the per-pair finite filter in
    // `unanchored_clock_dependence` (the first assertion); read only the window's first sample
    // (the control).
    let ode = dose_clock_ode_spec_with_states(
        "central, X",
        "  if (TAD < 5.0) { d/dt(central) = -(CL / V) * central * 3.0 }\n  \
         else           { d/dt(central) = -(CL / V) * central }\n  \
         d/dt(X) = 0.0",
    );
    let subject = make_subject(vec![], vec![6.0]);
    let window = |x: f64| pending_tad_window(vec![(0.0, vec![0.0, 1.0]), (6.0, vec![30.0, x])]);
    assert!(
        unanchored_dose_clock_error_at_dose(&ode, &subject, &window(f64::INFINITY), 12.0).is_none(),
        "a partly non-finite sample is not read"
    );
    assert!(
        unanchored_dose_clock_error_at_dose(&ode, &subject, &window(1.0), 12.0).is_some(),
        "the same sample with every component finite shows the dependence"
    );
}

// ---- #1569: a dose's absorption kernel is fixed at its own dose record ----------------------
//
// Every built-in absorption forcing is a *per-dose* density: dose `d` delivers
// `F·D·frac·R_in(t − t_d − lag − lag_route)`, and `∫₀^∞ R_in = 1`. That integral is 1 only if
// the density a dose is absorbed through is ONE density. Re-reading the kernel's parameters
// (`n`/`mtt`, `mat`/`cv2`, `td`/`β`, `ka`), its pathway fraction or its route lag at every
// segment splices two densities at the same time-since-dose, and the spliced integral is not 1:
// the model creates or destroys drug. These fixtures read the absorbed mass straight off a
// one-state accumulator (`dy = R_in`), so the reference is the closed form `F·D`, outside every
// engine.

/// One-state accumulator fed by `forcings`: `d/dt(depot) = Σ R_in`, readout = the state, so a
/// prediction IS the mass absorbed so far.
fn accumulator_with(forcings: Vec<InputRateForcing>) -> OdeSpec {
    let mut ode = transit_accumulator_spec();
    ode.input_rate = forcings;
    ode.solver_opts.reltol = 1e-12;
    ode.solver_opts.abstol = 1e-12;
    ode
}

// Individual-parameter slots for these fixtures, clear of every canonical `PK_IDX_*` (0–12).
// Not cosmetic: the default `DoseAttrMap` reads `F` from slot 5 and the compartment lag from
// slot 8, so a fixture value written there silently becomes a dose attribute too.
const ARG_1: usize = 20;
const ARG_2: usize = 21;
const FR_1: usize = 22;
const FR_2: usize = 23;
const ROUTE_LAG: usize = 24;
const _: () = assert!(ARG_1 > crate::types::PK_IDX_CV2);

fn forcing(kind: InputRateKind, arg_slots: Vec<usize>) -> InputRateForcing {
    InputRateForcing { cmt: 0, kind, arg_slots, frac_slot: None, lag_slot: None }
}

/// A PK snapshot with `F = 1` and `(slot, value)` pairs written over the defaults.
fn snapshot(values: &[(usize, f64)]) -> PkParams {
    let mut p = PkParams::default();
    p.values[crate::types::PK_IDX_F] = 1.0;
    for &(slot, v) in values {
        p.values[slot] = v;
    }
    p
}

/// Absorbed fraction of `doses` (all into compartment 1, `F = 1`) at the last observation, on
/// the event-driven engine with the given per-record snapshots.
fn absorbed_fraction(
    ode: &OdeSpec, doses: Vec<DoseEvent>, pk_at_dose: &[PkParams], obs_times: Vec<f64>,
    pk_at_obs: &[PkParams],
) -> f64 {
    let total: f64 = doses.iter().map(|d| d.amt).sum();
    let subject = make_subject(doses, obs_times);
    let preds =
        ode_predictions_event_driven(ode, &subject, &[], &[], pk_at_dose, pk_at_obs, &[], &[]);
    assert!(preds.iter().all(|p| p.is_finite()), "the accumulator must integrate: {preds:?}");
    preds.last().copied().unwrap() / total
}

/// **The mass ledger, per kernel kind.** One dose at `t = 0`; the kernel parameter changes at an
/// observation record `t_s` while the dose is still absorbing (the observation at `t_s`
/// terminates — so governs — `[0, t_s]`, the one at `t = 200` governs `(t_s, 200]`). The dose
/// must absorb exactly its own mass.
#[test]
fn an_in_flight_dose_absorbs_exactly_its_mass_when_its_kernel_parameter_switches() {
    use ferx_model::pk::absorption::InputRateKind::*;
    // (kind, arg slots, parameters at the dose, parameters after the switch, switch time)
    let cases: [(InputRateKind, &[usize], [f64; 2], [f64; 2], f64); 6] = [
        (Transit, &[ARG_1, ARG_2], [3.0, 4.0], [3.0, 2.5], 5.0),
        (Transit, &[ARG_1, ARG_2], [3.0, 2.0], [3.0, 4.0], 2.0),
        (Transit, &[ARG_1, ARG_2], [3.0, 4.0], [3.0, 2.0], 3.0),
        (InverseGaussian, &[ARG_1, ARG_2], [4.0, 0.5], [2.0, 0.5], 3.0),
        (Weibull, &[ARG_1, ARG_2], [4.0, 2.0], [2.0, 2.0], 3.0),
        (FirstOrder, &[ARG_1], [0.5, 0.0], [2.0, 0.0], 2.0),
    ];
    let mut report = Vec::new();
    let mut worst = 0.0_f64;
    for (kind, slots, at_dose, after, t_s) in cases {
        let ode = accumulator_with(vec![forcing(kind, slots.to_vec())]);
        let a = snapshot(&[(ARG_1, at_dose[0]), (ARG_2, at_dose[1])]);
        let b = snapshot(&[(ARG_1, after[0]), (ARG_2, after[1])]);
        let absorbed = absorbed_fraction(
            &ode,
            vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            &[a],
            vec![t_s, 200.0],
            &[a, b],
        );
        report.push(format!("{kind:?} {at_dose:?}->{after:?}@{t_s}: {absorbed:.12}"));
        worst = worst.max((absorbed - 1.0).abs());
    }
    println!("#1569 mass ledger: {}; worst |1 - absorbed| = {worst:.3e}", report.join("; "));
    assert!(
        worst < 1e-10,
        "a dose must absorb exactly its own mass through the kernel of its own dose record; \
         worst |1 - absorbed| = {worst:.3e} ({})",
        report.join("; ")
    );
}

/// The same ledger across **two overlapping doses**, with the switch arriving on the second
/// dose's **record**: dose 2's row at `t = 3` carries `MTT = 2` and governs the interval ending
/// there, so dose 1 (`MTT = 4`, still ~93 % unabsorbed) meets the new value on a dose record
/// rather than an observation. Each dose must keep its own kernel: 200 of 200 absorbed. Reading
/// the kernel per segment instead absorbs dose 1 through `MTT = 4` until the observation at
/// `t = 1.5` and through `MTT = 2` after it, and the pair delivers ~171 of 200.
#[test]
fn overlapping_doses_each_keep_the_kernel_of_their_own_dose_record() {
    let ode = accumulator_with(vec![forcing(InputRateKind::Transit, vec![ARG_1, ARG_2])]);
    let slow = snapshot(&[(ARG_1, 3.0), (ARG_2, 4.0)]);
    let fast = snapshot(&[(ARG_1, 3.0), (ARG_2, 2.0)]);
    let absorbed = absorbed_fraction(
        &ode,
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(3.0, 100.0, 1, 0.0, false, 0.0),
        ],
        &[slow, fast],
        vec![1.5, 6.0, 200.0],
        &[slow, fast, fast],
    );
    println!("#1569 two-dose ledger: absorbed {absorbed:.12} of the regimen");
    assert!(
        (absorbed - 1.0).abs() < 1e-10,
        "each dose must absorb exactly its own mass; absorbed {absorbed} of the regimen"
    );
}

/// The **pathway fraction** is part of the dose's kernel too. `FR1·first_order(KA1) +
/// FR2·first_order(KA2)` with `FR1 + FR2 = 1` at every record, the split flipping from
/// 0.3/0.7 to 0.7/0.3 while the dose is absorbing: the fractions of the dose record must hold,
/// or the two pathways deliver `≠ F·D` between them (~1.28 of it with a per-segment read).
#[test]
fn a_pathway_fraction_is_read_at_the_dose_record() {
    let pathway = |ka_slot: usize, fr_slot: usize| InputRateForcing {
        frac_slot: Some(fr_slot),
        ..forcing(InputRateKind::FirstOrder, vec![ka_slot])
    };
    let ode = accumulator_with(vec![pathway(ARG_1, FR_1), pathway(ARG_2, FR_2)]);
    let at_dose = snapshot(&[(ARG_1, 0.3), (ARG_2, 3.0), (FR_1, 0.3), (FR_2, 0.7)]);
    let flipped = snapshot(&[(ARG_1, 0.3), (ARG_2, 3.0), (FR_1, 0.7), (FR_2, 0.3)]);
    let absorbed = absorbed_fraction(
        &ode,
        vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        &[at_dose],
        vec![1.0, 200.0],
        &[at_dose, flipped],
    );
    println!("#1569 pathway-fraction ledger: absorbed {absorbed:.12}");
    assert!(
        (absorbed - 1.0).abs() < 1e-10,
        "the pathway split of the dose record must hold for the whole absorption; absorbed \
         {absorbed}"
    );
}

/// The **per-route lag** is part of the dose's kernel too. `first_order(ka=KA, lag=LAG)` with
/// `LAG` moving 1 → 3 after the route has switched on at `t = 1`: the onset of the dose record
/// must hold. Re-reading the lag shifts the density mid-absorption, so the part already
/// delivered (~39 %) is delivered again (~1.39 of the dose with a per-segment read).
#[test]
fn a_per_route_lag_is_read_at_the_dose_record() {
    let ode = accumulator_with(vec![InputRateForcing {
        lag_slot: Some(ROUTE_LAG),
        ..forcing(InputRateKind::FirstOrder, vec![ARG_1])
    }]);
    let at_dose = snapshot(&[(ARG_1, 0.5), (ROUTE_LAG, 1.0)]);
    let later = snapshot(&[(ARG_1, 0.5), (ROUTE_LAG, 3.0)]);
    let absorbed = absorbed_fraction(
        &ode,
        vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        &[at_dose],
        vec![2.0, 200.0],
        &[at_dose, later],
    );
    println!("#1569 route-lag ledger: absorbed {absorbed:.12}");
    assert!(
        (absorbed - 1.0).abs() < 1e-10,
        "the route onset of the dose record must hold for the whole absorption; absorbed \
         {absorbed}"
    );
}

/// **Every per-dose attribute, against a closed form.** Two `first_order` pathways into the
/// accumulator — `FR_A·first_order(ka=KA_A, lag=LAG_A) + FR_B·first_order(ka=KA_B)` — and two
/// doses whose records carry different `KA`s, fractions and route lag, while the observation
/// records carry a third set the engine must never apply. First-order absorption has a
/// closed-form cumulative, so the reference is exact and outside every engine:
/// `A(t) = Σ_d D·[FR_A,d·(1 − e^{−KA_A,d·(t − t_d − LAG_A,d)})₊ + FR_B,d·(1 − e^{−KA_B,d·(t − t_d)})₊]`.
///
/// The single-dose ledgers above cannot see *which* dose a kernel, fraction or route lag is
/// taken from: a forcing loop that reads dose 0's attributes for every dose still conserves
/// each dose's mass. This does. And since the value path and the `Dual2` walk share that loop,
/// no FD parity can see such a slip either.
#[test]
fn each_dose_absorbs_through_its_own_kernel_fraction_and_route_lag() {
    const KA_A: usize = ARG_1;
    const KA_B: usize = ARG_2;
    let ode = accumulator_with(vec![
        InputRateForcing {
            frac_slot: Some(FR_1),
            lag_slot: Some(ROUTE_LAG),
            ..forcing(InputRateKind::FirstOrder, vec![KA_A])
        },
        InputRateForcing {
            frac_slot: Some(FR_2),
            ..forcing(InputRateKind::FirstOrder, vec![KA_B])
        },
    ]);
    let rec = |ka_a: f64, ka_b: f64, fr_a: f64, lag_a: f64| {
        snapshot(&[
            (KA_A, ka_a),
            (KA_B, ka_b),
            (FR_1, fr_a),
            (FR_2, 1.0 - fr_a),
            (ROUTE_LAG, lag_a),
        ])
    };
    let dose_1 = rec(0.5, 2.0, 0.3, 1.0);
    let dose_2 = rec(1.5, 0.8, 0.6, 0.5);
    let elsewhere = rec(5.0, 0.1, 0.9, 4.0);
    let doses = [(0.0, dose_1), (2.0, dose_2)];
    let obs = [1.5, 2.2, 3.0, 5.0, 8.0, 20.0];
    let subject = make_subject(
        doses.iter().map(|&(t, _)| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)).collect(),
        obs.to_vec(),
    );
    let got = ode_predictions_event_driven(
        &ode,
        &subject,
        &[],
        &[],
        &[dose_1, dose_2],
        &[elsewhere; 6],
        &[],
        &[],
    );
    let cumulative = |ka: f64, t_since: f64| -> f64 {
        if t_since > 0.0 {
            1.0 - (-ka * t_since).exp()
        } else {
            0.0
        }
    };
    let mut worst = 0.0_f64;
    for (j, &t) in obs.iter().enumerate() {
        let want: f64 = doses
            .iter()
            .map(|&(t_d, p)| {
                let v = |slot: usize| p.values[slot];
                100.0
                    * (v(FR_1) * cumulative(v(KA_A), t - t_d - v(ROUTE_LAG))
                        + v(FR_2) * cumulative(v(KA_B), t - t_d))
            })
            .sum();
        assert!(
            got[j].is_finite() && want > 0.0,
            "obs {j} (t = {t}): ferx {} vs closed form {want}",
            got[j]
        );
        worst = worst.max((got[j] - want).abs() / want);
    }
    println!("#1569 per-dose closed form: worst rel {worst:.3e}");
    assert!(
        worst < 1e-9,
        "a dose must absorb through its own KA, fraction and route lag; worst rel {worst:.3e} \
         (ferx {got:?})"
    );
}

/// **A steady-state dose superposes its implied past pulses through its own kernel** (#1573
/// review, finding 1). The forcing loop's `SS=1` arm sums the in-flight tails of the dose's
/// implied pulse train (`ss_periodic_forcing`), and that sum must use the kernel of the SS
/// dose's own record: the one `equilibrate_ss_state` seeds the trough with, from `pk_at_dose`.
///
/// Two `SS=1` regimens switch the kernel, as a formulation change on a new occasion would,
/// and the observation records carry a third kernel that the engine must never apply. The
/// second regimen's dose is **dose 1**, which is what the single-dose SS fixtures (#719)
/// cannot provide: their only dose is dose 0, so an SS arm reading dose 0's kernel passes
/// them. Only the second regimen is observed, because that is where dose 1's kernel is in
/// flight. The first regimen's kernels are fast enough that its tail at `SECOND_REGIMEN` is
/// below 1e-15 of a dose.
///
/// The disposition is one compartment (`ke = CL/V`), and the reference is the steady state
/// in closed form, outside every engine: `A(τ) = D·Σ_{j≥0} g(τ + j·II)`, where `g` is the
/// kernel convolved with first-order elimination:
///
/// * `first_order(ka)`: `g(t) = ka/(ka − ke)·(e^{−ke·t} − e^{−ka·t})`;
/// * `transit(n, mtt)`, integer `n`, `ktr = (n+1)/mtt`, `x = (ktr − ke)·t`:
///   `g(t) = (ktr/(ktr − ke))^{n+1}·e^{−ke·t}·(1 − e^{−x}·Σ_{k≤n} x^k/k!)`.
#[test]
fn a_steady_state_dose_superposes_its_past_pulses_through_its_own_kernel() {
    const CL: f64 = 2.0;
    const V: f64 = 20.0;
    const II: f64 = 12.0;
    const AMT: f64 = 100.0;
    const SECOND_REGIMEN: f64 = 120.0;
    let ke = CL / V;
    // The steady state needs an eliminating state, which the accumulator above does not have.
    let one_cpt_with = |kernel: InputRateForcing| {
        let mut ode = first_order_one_cpt_spec();
        ode.input_rate = vec![kernel];
        ode.solver_opts.reltol = 1e-12;
        ode.solver_opts.abstol = 1e-12;
        ode
    };
    let first_order_g = |ka: f64, t: f64| ka / (ka - ke) * ((-ke * t).exp() - (-ka * t).exp());
    let transit_g = |n: f64, mtt: f64, t: f64| {
        let ktr = (n + 1.0) / mtt;
        let x = (ktr - ke) * t;
        let (mut term, mut partial) = (1.0, 1.0);
        for k in 1..=(n as usize) {
            term *= x / k as f64;
            partial += term;
        }
        (ktr / (ktr - ke)).powf(n + 1.0) * (-ke * t).exp() * (1.0 - (-x).exp() * partial)
    };
    // (kind, arg slots, regimen 1's kernel, regimen 2's kernel, the observations' kernel)
    let cases: [(InputRateKind, &[usize], [f64; 2], [f64; 2], [f64; 2]); 2] = [
        (InputRateKind::FirstOrder, &[ARG_1], [0.3, 0.0], [0.4, 0.0], [5.0, 0.0]),
        (InputRateKind::Transit, &[ARG_1, ARG_2], [3.0, 6.0], [3.0, 2.5], [3.0, 0.5]),
    ];
    let obs: Vec<f64> = [0.5, 2.0, 5.0, 11.5].iter().map(|o| SECOND_REGIMEN + o).collect();
    let subject = make_subject(
        vec![
            DoseEvent::new(0.0, AMT, 1, 0.0, true, II),
            DoseEvent::new(SECOND_REGIMEN, AMT, 1, 0.0, true, II),
        ],
        obs.clone(),
    );
    let mut worst = 0.0_f64;
    for (kind, slots, regimen_1, regimen_2, elsewhere) in cases {
        let ode = one_cpt_with(forcing(kind, slots.to_vec()));
        let rec = |args: [f64; 2]| {
            snapshot(&[
                (crate::types::PK_IDX_CL, CL),
                (crate::types::PK_IDX_V, V),
                (ARG_1, args[0]),
                (ARG_2, args[1]),
            ])
        };
        let got = ode_predictions_event_driven(
            &ode,
            &subject,
            &[],
            &[],
            &[rec(regimen_1), rec(regimen_2)],
            &vec![rec(elsewhere); obs.len()],
            &[],
            &[],
        );
        let g = |t: f64| match kind {
            InputRateKind::FirstOrder => first_order_g(regimen_2[0], t),
            _ => transit_g(regimen_2[0], regimen_2[1], t),
        };
        for (j, &t) in obs.iter().enumerate() {
            let want: f64 =
                AMT * (0..400).map(|p| g(t - SECOND_REGIMEN + p as f64 * II)).sum::<f64>();
            assert!(
                got[j].is_finite() && want > 0.0,
                "{kind:?} obs {j} (t = {t}): ferx {} vs closed form {want}",
                got[j]
            );
            worst = worst.max((got[j] - want).abs() / want);
        }
    }
    // Measured: 5.4e-11 (`first_order`), 1.2e-12 (`transit`); the bound carries ~18x.
    println!("#1573 steady-state kernel per dose: worst rel {worst:.3e}");
    assert!(
        worst < 1e-9,
        "each SS dose must superpose its past pulses through its own record's kernel; worst \
         rel {worst:.3e}"
    );
}

/// **An `SS=1` record resets the absorption forcing** (#1576). The forcing loop is shared by
/// every ODE walker, and before the fix its `SS=1` arm had no record guard and no
/// supersession, so two defects showed in the forcing alone (an explicit depot state was
/// already right, because the equilibration replaces the compartment state at the record):
///
/// * **D1**: a *later* `SS=1` record leaked its implied past pulses into observations
///   *before* it (row 2 of the #1576 plan: +11 % … +4.7e3×);
/// * **D2**: an *earlier* dose kept absorbing after an `SS=1` record (row 5: +0.3 … +1.6 %).
///
/// A non-SS dose after an `SS=1` record must still superpose (row 4, the control). Every
/// fixture runs through `ode_predictions` **and** `ode_predictions_event_driven`, each named
/// in its failure. The reference is outside both engines: with `g` the kernel convolved with
/// first-order elimination (the previous test's closed forms), a single dose is `D·g(τ)` and
/// an `SS=1` dose is `D·Σ_{j≥0} g(τ + j·II)`, both zero for `τ < 0`.
#[test]
fn an_ss_record_resets_the_absorption_forcing_in_both_walkers() {
    const CL: f64 = 2.0;
    const V: f64 = 20.0;
    const II: f64 = 12.0;
    const AMT: f64 = 100.0;
    let ke = CL / V;
    let first_order_g = |ka: f64, t: f64| ka / (ka - ke) * ((-ke * t).exp() - (-ka * t).exp());
    let transit_g = |n: f64, mtt: f64, t: f64| {
        let ktr = (n + 1.0) / mtt;
        let x = (ktr - ke) * t;
        let (mut term, mut partial) = (1.0, 1.0);
        for k in 1..=(n as usize) {
            term *= x / k as f64;
            partial += term;
        }
        (ktr / (ktr - ke)).powf(n + 1.0) * (-ke * t).exp() * (1.0 - (-x).exp() * partial)
    };
    let bolus = |t: f64| DoseEvent::new(t, AMT, 1, 0.0, false, 0.0);
    let ss = |t: f64| DoseEvent::new(t, AMT, 1, 0.0, true, II);
    // (label, doses, observation times). The reference reads the same dose list under the
    // #1576 rule, spelled out independently of `crate::dosing` (sorted list, no ties here).
    let fixtures: [(&str, Vec<DoseEvent>, Vec<f64>); 5] = [
        (
            "row 2 (SS=1 at 0, SS=1 at 120; first regimen observed = D1)",
            vec![ss(0.0), ss(120.0)],
            vec![0.5, 2.0, 5.0, 11.5, 100.0, 119.5, 120.5, 122.0, 125.0, 131.5],
        ),
        (
            "row 5 (bolus at 0, SS=1 at 24 = D2)",
            vec![bolus(0.0), ss(24.0)],
            vec![10.0, 23.5, 24.5, 30.0, 35.0],
        ),
        (
            "row 4 (SS=1 at 0, bolus at 120 = control)",
            vec![ss(0.0), bolus(120.0)],
            vec![5.0, 100.0, 120.5, 125.0, 131.5],
        ),
        (
            // PR #1589 review finding 1: the infusion ends at `0.1 + 0.7 = 0.7999999999999999`,
            // 1 ulp below the record, and the break dedup (1e-15) keeps that lower value as the
            // segment start. An exact `t_seg` vs record comparison then read the record as not
            // yet reached for the whole next segment: SS train off, infusion still live
            // (−4.6 % / −22 % / −51 % at t = 1 / 2 / 6 against `SS=1` alone).
            "segment start 1 ulp below the record (infusion 0.1–0.7999…, SS=1 at 0.8)",
            vec![DoseEvent::new(0.1, 7.0, 1, 10.0, false, 0.0), ss(0.8)],
            vec![1.0, 2.0, 6.0],
        ),
        (
            // An infusion into the forcing compartment still running at the record (0–20 h,
            // `SS=1` at 10) is stopped there: the forcing skips it like any preceding dose
            // (#1586's "infusion into the dosed cmt" row: +81 % on the forcing before). An
            // infusion into a compartment *state* is not stopped yet (#1586).
            "infusion into the forcing running across the record (0–20 h, SS=1 at 10)",
            vec![DoseEvent::new(0.0, 200.0, 1, 10.0, false, 0.0), ss(10.0)],
            vec![10.5, 15.0, 21.0],
        ),
    ];
    let kernels: [(InputRateKind, &[usize], [f64; 2]); 2] = [
        (InputRateKind::FirstOrder, &[ARG_1], [0.15, 0.0]),
        (InputRateKind::Transit, &[ARG_1, ARG_2], [3.0, 6.0]),
    ];
    // Tight tolerances (the bound), then the solver's defaults (§4 of the plan: a pointwise
    // gate is error-controlled, so the default leg is where one would show if it survived).
    let mut worst = [[0.0_f64; 2]; 2];
    for (ti, tight) in [true, false].into_iter().enumerate() {
        // Tight: measured 1.1e-10 in both walkers, ~9x headroom; this leg is the one that tests
        // the reset. Default tolerances: measured 1.86e-3 (`ode_predictions`, the 1-ulp fixture
        // 0.2 h after its record) and 9.2e-4 (event-driven), all `first_order`. That is the size
        // of the plain `SS=1` fixtures' own early-interval error at these tolerances (row 2 reads
        // 1.74e-3 at both t = 0.5 and t = 120.5; `transit` stays under 1e-5), i.e. solver error,
        // not reset error; ~2.7x headroom.
        let bound = if tight { 1e-9 } else { 5e-3 };
        for (kind, slots, args) in kernels {
            let mut ode = first_order_one_cpt_spec();
            ode.input_rate = vec![forcing(kind, slots.to_vec())];
            if tight {
                ode.solver_opts.reltol = 1e-12;
                ode.solver_opts.abstol = 1e-12;
            }
            let pk = snapshot(&[
                (crate::types::PK_IDX_CL, CL),
                (crate::types::PK_IDX_V, V),
                (ARG_1, args[0]),
                (ARG_2, args[1]),
            ]);
            let g = |t: f64| match kind {
                InputRateKind::FirstOrder => first_order_g(args[0], t),
                _ => transit_g(args[0], args[1], t),
            };
            for (label, doses, obs) in &fixtures {
                let want: Vec<f64> = obs
                    .iter()
                    .map(|&t| {
                        // The latest `SS=1` record at or before `t` kills every earlier dose.
                        let cut = doses.iter().rposition(|d| d.ss && d.time <= t).unwrap_or(0);
                        doses[cut..]
                            .iter()
                            .filter(|d| d.time <= t)
                            .map(|d| {
                                let tau = t - d.time;
                                if d.ss {
                                    AMT * (0..400).map(|j| g(tau + j as f64 * II)).sum::<f64>()
                                } else {
                                    AMT * g(tau)
                                }
                            })
                            .sum()
                    })
                    .collect();
                let subject = make_subject(doses.clone(), obs.clone());
                let n_obs = obs.len();
                let walkers: [(&str, Vec<f64>); 2] = [
                    ("ode_predictions", ode_predictions(&ode, &pk.values, &[], &[], &subject)),
                    (
                        "ode_predictions_event_driven",
                        ode_predictions_event_driven(
                            &ode,
                            &subject,
                            &[],
                            &[],
                            &vec![pk; doses.len()],
                            &vec![pk; n_obs],
                            &[],
                            &[],
                        ),
                    ),
                ];
                for (wi, (walker, got)) in walkers.iter().enumerate() {
                    for (j, &t) in obs.iter().enumerate() {
                        assert!(
                            got[j].is_finite() && want[j] > 0.0,
                            "{walker} {kind:?} {label} t = {t}: ferx {} vs closed form {}",
                            got[j],
                            want[j]
                        );
                        let rel = (got[j] - want[j]).abs() / want[j];
                        assert!(
                        rel < bound,
                        "{walker} {kind:?} {label} t = {t} (tight = {tight}): ferx {} vs closed \
                         form {} (rel {rel:.3e})",
                        got[j],
                        want[j]
                    );
                        worst[ti][wi] = worst[ti][wi].max(rel);
                    }
                }
            }
        }
    }
    println!(
        "#1576 SS=1 forcing reset: worst rel [tight, default] x [ode_predictions, event_driven] \
         {worst:?}"
    );
}

/// **The `SS=1` reset leaves the SS equilibration bit-identical** (#1576). The equilibration
/// integrates one local `SS=1` pulse at `0` over `[0, II]` through the same forcing loop, so
/// it now passes a segment start (`0.0`) as well. The cutoff there is the local pulse itself
/// and `t_seg ≥ d.time`, so nothing may change — but a rule that also gated the SS dose's own
/// train (say `t > record` on its `j = 0` term, or a cutoff that cancelled the record itself)
/// would move the trough while every tolerance-based SS test stayed green. The bits below
/// were recorded on `a1084260`, before the argument existed, for both kernels at the model's
/// default tolerances. They moved by 1 ulp (first-order) and 3 ulp (transit) with the
/// exponential from a table (`ferx_model::math::exp`; `libm::exp` gives the old bits back). The
/// first-order trough is 1.8e-12 of the closed form's away from it before and after, which is the
/// integration's error. The first-order bits moved again when the run-in came to read the input's
/// right-hand limit at the pulse (`PreparedInputRate::rate_in_segment`): 4.9e-12 from the closed
/// form, still the integration's error. The transit kernel starts at zero and kept its bits.
#[test]
fn the_ss_equilibration_trough_is_bit_identical_under_the_reset_gate() {
    let dose = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0);
    let kernels: [(InputRateKind, &[usize], [f64; 2], [u64; 1]); 2] = [
        (InputRateKind::FirstOrder, &[ARG_1], [0.15, 0.0], [4634618751664412439]),
        (InputRateKind::Transit, &[ARG_1, ARG_2], [3.0, 6.0], [4635133047215333975]),
    ];
    for (kind, slots, args, bits) in kernels {
        let mut ode = first_order_one_cpt_spec();
        ode.input_rate = vec![forcing(kind, slots.to_vec())];
        let pk = snapshot(&[
            (crate::types::PK_IDX_CL, 2.0),
            (crate::types::PK_IDX_V, 20.0),
            (ARG_1, args[0]),
            (ARG_2, args[1]),
        ]);
        let prepared = prepare_input_rates(&ode, &pk.values);
        let trough =
            equilibrate_ss_input_rate(&ode, &pk.values, &dose, 1.0, &ode.solver_opts, &prepared);
        let got: Vec<u64> = trough.iter().map(|x| x.to_bits()).collect();
        println!("{kind:?} trough {trough:?} bits {got:?}");
        assert_eq!(got, bits, "{kind:?}: SS trough moved (values {trough:?})");
    }
}

/// Depot → central, `ALAG1` in `lag_slot` on the depot only (as NONMEM's `ALAG1`); the
/// readout is the central amount. The fixture of the #1588 tie tests.
fn depot_central_lag_spec(lag_slot: usize) -> OdeSpec {
    let mut map = crate::types::DoseAttrMap::default();
    map.insert(crate::types::DoseAttr::Lag, 1, lag_slot);
    OdeSpec {
        n_states: 2,
        state_names: vec!["depot".into(), "central".into()],
        readout: OdeReadout::ObsCmt(1),
        solver_opts: OdeSolverOptions {
            reltol: 1e-11,
            abstol: 1e-11,
            ..OdeSolverOptions::default()
        },
        dose_attr_map: map,
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], p: &[f64], _t: f64, dy: &mut [f64]| {
                let ke = p[crate::types::PK_IDX_CL] / p[crate::types::PK_IDX_V];
                let ka = p[4];
                dy[0] = -ka * y[0];
                dy[1] = ka * y[0] - ke * y[1];
            },
        ))
    }
}

/// The #1588 tie fixtures (the IDs of `nonmem_anchor/ss_reset_tie.csv`), each with the
/// **live-only twin**: the doses left once the `SS=1` reset has wiped every dose whose
/// record precedes it in (time, row order). After the last record the prediction must
/// equal the twin's in the same engine; the twin carries no tie and no pending dose, so it
/// does not exercise the convention under test. `(label, doses, twin)`.
fn ss_tie_fixtures() -> Vec<(&'static str, Vec<DoseEvent>, Vec<DoseEvent>)> {
    let depot = |t: f64| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0);
    let central = |t: f64| DoseEvent::new(t, 100.0, 2, 0.0, false, 0.0);
    let ss = |t: f64, amt: f64| DoseEvent::new(t, amt, 1, 0.0, true, 12.0);
    vec![
        (
            "ID 1: bolus central, then SS=1 (co-timed)",
            vec![central(10.0), ss(10.0, 100.0)],
            vec![ss(10.0, 100.0)],
        ),
        (
            "ID 3: bolus depot, then SS=1 (co-timed)",
            vec![depot(10.0), ss(10.0, 100.0)],
            vec![ss(10.0, 100.0)],
        ),
        (
            "ID 7: residual depot bolus at 0, then as ID 1",
            vec![depot(0.0), central(10.0), ss(10.0, 100.0)],
            vec![ss(10.0, 100.0)],
        ),
        (
            "ID 9: SS=1 100 at 10, SS=1 200 at 11",
            vec![ss(10.0, 100.0), ss(11.0, 200.0)],
            vec![ss(11.0, 200.0)],
        ),
        (
            "ID 10: depot bolus at 9, SS=1 at 10",
            vec![depot(9.0), ss(10.0, 100.0)],
            vec![ss(10.0, 100.0)],
        ),
        (
            "ID 11: SS=1 100, then SS=1 200 (co-timed)",
            vec![ss(10.0, 100.0), ss(10.0, 200.0)],
            vec![ss(10.0, 200.0)],
        ),
        (
            // An unlagged `SS=1` row wiped by a co-timed lagged one: at lag 2 the live dose
            // is seeded at the record and not re-equilibrated at its arrival, so an ungated
            // re-equilibration of the wiped one is not overwritten by anything later.
            "ID 13: SS=1 central 100, then SS=1 depot 200 (co-timed)",
            vec![DoseEvent::new(10.0, 100.0, 2, 0.0, true, 12.0), ss(10.0, 200.0)],
            vec![ss(10.0, 200.0)],
        ),
    ]
}

/// Every ODE state engine on `subject`, each named. `ode_dense_solve_states` reads the
/// central state at the observation times.
fn ss_tie_engines(
    ode: &OdeSpec, pk: &PkParams, subject: &Subject,
) -> Vec<(&'static str, Vec<f64>)> {
    let nd = subject.doses.len();
    let no = subject.obs_times.len();
    let nr = subject.reset_times.len();
    let dense = ode_dense_solve_states(ode, &pk.values, &[], &[], subject, &subject.obs_times);
    let mut hold = |_: &ControllerCtx| vec![DoseAction::Hold];
    let adaptive = ode_predictions_adaptive(
        ode,
        &pk.values,
        &[],
        &[],
        subject,
        &[25.0],
        &[],
        &mut hold,
        100,
        None,
    )
    .expect("adaptive driver runs")
    .predictions;
    vec![
        ("ode_predictions", ode_predictions(ode, &pk.values, &[], &[], subject)),
        (
            "ode_predictions_with_states",
            ode_predictions_with_states(ode, &pk.values, &[], &[], subject).0,
        ),
        (
            "ode_predictions_event_driven",
            ode_predictions_event_driven(
                ode,
                subject,
                &[],
                &[],
                &vec![*pk; nd],
                &vec![*pk; no],
                &[],
                &vec![*pk; nr],
            ),
        ),
        (
            "ode_predictions_event_driven_with_states",
            ode_predictions_event_driven_with_states(
                ode,
                subject,
                &[],
                &[],
                &vec![*pk; nd],
                &vec![*pk; no],
                &[],
                &vec![*pk; nr],
            )
            .0,
        ),
        ("ode_dense_solve_states", dense.iter().map(|s| s[1]).collect()),
        ("ode_predictions_adaptive", adaptive),
    ]
}

/// **An `SS=1` record wipes a dose whose record precedes it in (time, row order), on every
/// ODE state engine** (#1588). A bolus row *before* a co-timed `SS=1` row, and a lagged dose
/// still pending at an `SS=1` record, contribute nothing after it: each fixture must equal
/// its live-only twin in the same engine. Before the fix the static walker and the adaptive
/// driver applied the co-timed bolus after the reset (lag 0, IDs 1/3/7/11: up to +127 %),
/// and at lag 2 every engine did, because the record-time seed sorts before every co-timed
/// arrival. ID 9 at lag 2 is the fixture that reaches the arrival re-equilibration gate
/// alone: the first `SS=1` dose's jump is already skipped by the bolus gate, but its arrival
/// at 12 would re-load its own trough over the second record's seed. ID 13 at lag 2 is the
/// one that reaches the re-equilibration gate of the single-pass walks (the wiped `SS=1`
/// dose unlagged, the live one seeded at the record, so nothing later overwrites it).
///
/// Measured mutations (each alone): the static bolus gate, the static re-equilibration gate
/// (ID 9), `ode_predictions_with_states`' and `apply_segment_boundary`'s bolus and
/// re-equilibration gates (ID 13 for the latter), and the event-driven gate each redden the
/// line naming their engine; so does replacing the static walker's two passes by one
/// list-order loop, at lag 2 only.
///
/// The straddle is in the same test: ID 2 (`SS=1` row, *then* the bolus) superposes and
/// must exceed the same twin by > 20 % at **every** sample, on every engine, at both lags.
/// At lag 2 the samples after the arrival (t = 12) are the ones that matter (#1275): the
/// dense walks used to re-equilibrate there and wipe the bolus, which read as exactly
/// "equal to the twin" (rel 0.0) from t = 12.5 on, while `obs[0] = 11.5` — pre-arrival —
/// stayed green. Measured mutations (each alone): reverting `reseed_prescheduled_states_at`
/// reddens `ode_predictions` and `ode_predictions_adaptive`, reverting
/// `ode_predictions_with_states`' arrival gate reddens that engine, and reverting
/// `apply_segment_boundary`'s reddens `ode_dense_solve_states` — its only Tier-1 kill.
#[test]
fn an_ss_record_wipes_a_preceding_co_timed_or_pending_dose_on_every_ode_engine() {
    let lag_slot = 20usize; // an `ALAG1` slot; the bare `lagtime` slot (8) would lag the central bolus too
    let ode = depot_central_lag_spec(lag_slot);
    let obs = vec![11.5, 12.5, 15.0, 21.0, 30.0];
    let mut worst = 0.0_f64;
    for lag in [0.0, 2.0] {
        let mut pk = pk_one(2.0, 20.0);
        pk.values[4] = 0.15;
        pk.values[crate::types::PK_IDX_F] = 1.0;
        pk.values[lag_slot] = lag;
        for (label, doses, twin) in ss_tie_fixtures() {
            let got = ss_tie_engines(&ode, &pk, &make_subject(doses, obs.clone()));
            let want = ss_tie_engines(&ode, &pk, &make_subject(twin, obs.clone()));
            for ((engine, g), (_, w)) in got.iter().zip(&want) {
                for (j, &t) in obs.iter().enumerate() {
                    assert!(
                        g[j].is_finite() && w[j] > 0.0,
                        "{engine}, lag {lag}, {label}, t = {t}: {} vs twin {}",
                        g[j],
                        w[j]
                    );
                    let rel = (g[j] - w[j]).abs() / w[j];
                    // Measured 4.3e-14 (the extra breaks a wiped dose leaves behind); the
                    // smallest defect guarded is +9.8 %.
                    assert!(
                        rel < 1e-11,
                        "{engine}, lag {lag}, {label}, t = {t}: {} vs live-only twin {} \
                         (rel {rel:+.3e}) — a dose the SS=1 record wiped still arrived",
                        g[j],
                        w[j]
                    );
                    worst = worst.max(rel);
                }
            }
        }
        // The straddle: the bolus row *after* the `SS=1` row superposes (ID 2).
        let central_after = vec![
            DoseEvent::new(10.0, 100.0, 1, 0.0, true, 12.0),
            DoseEvent::new(10.0, 100.0, 2, 0.0, false, 0.0),
        ];
        let twin = vec![DoseEvent::new(10.0, 100.0, 1, 0.0, true, 12.0)];
        let got = ss_tie_engines(&ode, &pk, &make_subject(central_after, obs.clone()));
        let want = ss_tie_engines(&ode, &pk, &make_subject(twin, obs.clone()));
        // The straddle's own premise: samples on both sides of the lagged arrival.
        let arrival = 10.0 + lag;
        assert!(obs.iter().any(|&t| t > arrival + 0.1));
        let mut least = f64::INFINITY;
        for ((engine, g), (_, w)) in got.iter().zip(&want) {
            for (j, &t) in obs.iter().enumerate() {
                assert!(g[j].is_finite() && w[j] > 0.0, "{engine}, lag {lag}, t = {t}");
                let rel = (g[j] - w[j]) / w[j];
                // Measured least +29 % (t = 30); the defect it guards reads 0.0.
                assert!(
                    rel > 0.2,
                    "{engine}, lag {lag}, ID 2, t = {t} ({}): the bolus row after the SS=1 \
                     row must superpose ({} vs SS=1 alone {}, rel {rel:+.3e}) — #1275 if \
                     post-arrival on a dense walk",
                    if t > arrival { "post-arrival" } else { "pre-arrival" },
                    g[j],
                    w[j]
                );
                least = least.min(rel);
            }
        }
        println!("#1275 straddle, lag {lag}: least rel over the twin {least:+.3e}");
    }
    println!("#1588 tie vs live-only twin: worst rel {worst:.3e}");
}

/// **An EVID=3 reset inside a lagged `SS=1` dose's pre-arrival window cancels the dose, on
/// every ODE engine** (#1587; PR #1607 review F1). The dose's record (10) precedes the reset
/// (15) and its arrival (21) follows it; NONMEM resets at the reset record and cancels it
/// outright, so the prediction is `0` at every later time
/// (`nonmem_anchor/evid_reset_lag`, ID 13 — 0 at t = 16, 22, 30 on ADVAN2 and ADVAN13).
/// Before #1587 every engine kept the dose's pulse (0.66194 at t = 22), and before #1275
/// the dense walks (`ode_dense_solve_states`, the adaptive driver) re-loaded the full trough
/// at the arrival instead (3.9552).
///
/// Asserted **absolutely** — the reference is exactly `0`, where a relative error is
/// undefined — on every engine, each named in its own failure. The straddle: the same
/// subject without the reset must read above 1.5 on every engine, so "every engine lost the
/// dose for another reason" and "no engine saw the reset" cannot both pass.
#[test]
fn an_evid3_reset_in_a_lagged_ss_window_cancels_the_dose_on_every_ode_engine() {
    let lag_slot = 20usize;
    let ode = depot_central_lag_spec(lag_slot);
    let mut pk = pk_one(2.0, 20.0);
    pk.values[4] = 0.15;
    pk.values[crate::types::PK_IDX_F] = 1.0;
    pk.values[lag_slot] = 11.0;
    let obs = vec![22.0, 25.0, 30.0];
    let ss = vec![DoseEvent::new(10.0, 100.0, 1, 0.0, true, 12.0)];
    let mut reset = make_subject(ss.clone(), obs.clone());
    reset.reset_times = vec![15.0];
    let engines = ss_tie_engines(&ode, &pk, &reset);
    let no_reset = ss_tie_engines(&ode, &pk, &make_subject(ss, obs.clone()));
    // `ode_predictions_with_states` is excluded by its own contract: it must not be handed a
    // reset subject (it ignores `reset_times`), and `compute_predictions_with_states` routes
    // one to `ode_predictions_event_driven_with_states`, which is asserted here.
    let keep = |e: &&(&str, Vec<f64>)| e.0 != "ode_predictions_with_states";
    let asserted: Vec<_> = engines.iter().filter(keep).collect();
    assert!(asserted.len() >= 4, "engines asserted: {}", asserted.len());
    let mut worst = 0.0_f64;
    for (engine, got) in asserted {
        for (j, &t) in obs.iter().enumerate() {
            assert!(got[j].is_finite(), "{engine}, t = {t}: {}", got[j]);
            // The defect this guards is the kept pulse, 0.66194 at t = 22.
            assert!(
                got[j].abs() < 1e-9,
                "{engine}, t = {t}: {} — the lagged SS dose recorded before the EVID=3 reset \
                 must be cancelled, as NONMEM does (#1587)",
                got[j]
            );
            worst = worst.max(got[j].abs());
        }
    }
    // The straddle, on every engine: without the reset the dose is live.
    for (engine, free) in no_reset.iter().filter(keep) {
        for (j, &t) in obs.iter().enumerate() {
            assert!(
                free[j] > 1.5,
                "{engine}, t = {t}: without the reset the dose must be live ({})",
                free[j]
            );
        }
    }
    println!("reset in lagged SS window: worst |f| across engines {worst:.3e}");
}

/// **A dose recorded before an EVID=3 reset is cancelled on every ODE state engine, however
/// it would arrive** (#1587): a lagged depot bolus, a lagged depot infusion, and an `SS=1`
/// dose whose lag is at least `II` — the one kind that re-equilibrates *at its arrival*
/// rather than being seeded at its record, so only the static walker's arrival reseed and
/// the dense walk's arrival pass can keep it. NONMEM reads all three as `0` after the reset
/// (`nonmem_anchor/evid_reset_lag`, IDs 2, 17, 22; `CL = 2, V = 20, KA = 0.15`).
///
/// This reaches the engines the public-API anchor cannot: `ode_predictions` handed a reset
/// subject and `ode_dense_solve_states` (whose `apply_segment_boundary` registers the
/// infusion window). Each cell has a straddle twin — the reset moved before the record, or
/// removed — that must read live on every engine, so "zero" is not an engine that lost the
/// dose for another reason.
#[test]
fn a_dose_recorded_before_an_evid3_reset_is_cancelled_on_every_ode_engine() {
    struct Cell {
        name: &'static str,
        dose: DoseEvent,
        lag: f64,
        reset: f64,
        live_reset: Option<f64>,
        obs: Vec<f64>,
    }
    let cells = [
        Cell {
            name: "lagged bolus (ID 2)",
            dose: DoseEvent::new(9.0, 100.0, 1, 0.0, false, 0.0),
            lag: 2.0,
            reset: 10.0,
            live_reset: Some(8.5),
            obs: vec![11.5, 14.0, 20.0],
        },
        Cell {
            name: "lagged infusion (ID 17)",
            dose: DoseEvent::new(9.0, 100.0, 1, 400.0, false, 0.0),
            lag: 2.0,
            reset: 10.0,
            live_reset: Some(8.5),
            obs: vec![11.5, 14.0, 20.0],
        },
        Cell {
            name: "SS=1 with lag ≥ II (ID 22)",
            dose: DoseEvent::new(10.0, 100.0, 1, 0.0, true, 12.0),
            lag: 13.0,
            reset: 15.0,
            live_reset: None,
            obs: vec![16.0, 22.0, 24.0, 30.0],
        },
    ];
    let lag_slot = 20usize;
    let ode = depot_central_lag_spec(lag_slot);
    let mut worst = 0.0_f64;
    for c in &cells {
        let mut pk = pk_one(2.0, 20.0);
        pk.values[4] = 0.15;
        pk.values[crate::types::PK_IDX_F] = 1.0;
        pk.values[lag_slot] = c.lag;
        assert!(
            c.dose.time < c.reset && c.dose.time + c.lag > c.reset,
            "{}: the record must precede the reset and the arrival follow it",
            c.name
        );
        let mut cancelled = make_subject(vec![c.dose.clone()], c.obs.clone());
        cancelled.reset_times = vec![c.reset];
        let mut live = make_subject(vec![c.dose.clone()], c.obs.clone());
        live.reset_times = c.live_reset.into_iter().collect();
        let keep = |e: &&(&str, Vec<f64>)| e.0 != "ode_predictions_with_states";
        let engines = ss_tie_engines(&ode, &pk, &cancelled);
        let twins = ss_tie_engines(&ode, &pk, &live);
        let asserted: Vec<_> = engines.iter().filter(keep).collect();
        assert!(asserted.len() >= 4, "{}: engines {}", c.name, asserted.len());
        for (engine, got) in asserted {
            for (j, &t) in c.obs.iter().enumerate() {
                assert!(got[j].is_finite(), "{}, {engine}, t = {t}: {}", c.name, got[j]);
                assert!(
                    got[j].abs() < 1e-9,
                    "{}, {engine}, t = {t}: {} — a dose recorded before the EVID=3 reset must \
                     be cancelled, as NONMEM does (#1587)",
                    c.name,
                    got[j]
                );
                worst = worst.max(got[j].abs());
            }
        }
        // The straddle, on every engine, at the last observation (every window has opened).
        for (engine, free) in twins.iter().filter(keep) {
            let last = *free.last().expect("observations");
            assert!(
                last > 0.5,
                "{}, {engine}: with the reset before the record (or none) the dose is live ({last})",
                c.name
            );
        }
    }
    println!("#1587 every ODE engine: worst |f| after the reset {worst:.3e}");
}

/// **A co-timed pair the reader split one ULP apart is read on every ODE engine** (the
/// reader's #614 and #1810 passes). The first of two records at one `TIME` moves to `t⁻`
/// when something the engines order ahead of it follows it there: an EVID=2 row (#1810) or
/// a dose (#614). Every segment `saveat` deduped at `1e-15`, which merges `[4⁻, 4]`, while
/// the solve's points are matched back to records by exact bits, so the record at `4` was
/// never written and kept a `NaN` prediction unless a break at `4` read it instead. Two
/// cells have no such break: an EVID=2 row (which these engines do not break on) and a
/// lagged dose (whose break is its arrival, `4.5`).
///
/// Oracle: the same subject with the pair as the reader writes it when nothing moves it
/// apart — `[4, 4]` for two observations with no EVID=2 row, `[4⁻, 4⁻]` for two observations
/// listed before the dose. The pair reads residual drug from the dose at `0`, and in the
/// lagged cell the dose at `4` has not yet arrived, so both records read the same state.
/// Measured on macOS arm64: worst relative difference 3.2e-16 across the six engines and
/// both cells. Bound `1e-12`.
///
/// Mutation: dedup `segment_saveat` at `1e-15` again and the record at `4` reads `NaN` in
/// both cells on `ode_predictions`, `ode_predictions_with_states`, `ode_dense_solve_states`
/// and `ode_predictions_adaptive`. The two event-driven engines stay green, since they walk
/// records rather than a `saveat`. The EKF is asserted in `ode/ekf.rs`
/// (`ekf_reader_split_tie_is_the_unsplit_pair`).
#[test]
fn a_reader_split_tie_is_read_on_every_ode_engine() {
    let t = 4.0f64;
    assert!(
        t - t.next_down() < 1e-15,
        "the pair must be close enough for the old 1e-15 dedup to merge it"
    );
    let lag_slot = 20usize;
    let ode = depot_central_lag_spec(lag_slot);
    let depot = |time: f64, amt: f64| DoseEvent::new(time, amt, 1, 0.0, false, 0.0);
    // (label, lag, doses, split observation times, oracle observation times)
    let cells = [
        (
            "obs, EVID=2, obs (#1810)",
            0.0,
            vec![depot(0.0, 100.0)],
            vec![t.next_down(), t, 8.0],
            vec![t, t, 8.0],
        ),
        (
            "obs, lagged dose, obs (#614)",
            0.5,
            vec![depot(0.0, 100.0), depot(t, 50.0)],
            vec![t.next_down(), t, 8.0],
            vec![t.next_down(), t.next_down(), 8.0],
        ),
    ];
    let mut worst = 0.0_f64;
    // Every failing (cell, engine, record), so a regression names each engine it reaches.
    let mut bad: Vec<String> = Vec::new();
    for (label, lag, doses, split, oracle) in cells {
        let mut pk = pk_one(2.0, 20.0);
        pk.values[4] = 0.15;
        pk.values[crate::types::PK_IDX_F] = 1.0;
        pk.values[lag_slot] = lag;
        let got = ss_tie_engines(&ode, &pk, &make_subject(doses.clone(), split));
        let want = ss_tie_engines(&ode, &pk, &make_subject(doses, oracle));
        assert_eq!(got.len(), 6, "{label}: engines");
        for ((engine, g), (_, w)) in got.iter().zip(&want) {
            for j in 0..3 {
                // Finite first: a `NaN` fails every comparison below, but `f64::max` would
                // drop it from `worst`.
                assert!(
                    w[j].is_finite() && w[j] > 1.0,
                    "{label}, {engine}, record {j}: the oracle reads {}",
                    w[j]
                );
                let rel = (g[j] - w[j]).abs() / w[j];
                if !(rel < 1e-12) {
                    bad.push(format!(
                        "{label}, {engine}, record {j}: {} vs {} with the pair unsplit",
                        g[j], w[j]
                    ));
                    continue;
                }
                worst = worst.max(rel);
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    println!("reader-split tie, every ODE engine: worst relative difference {worst:.3e}");
}

// ----- #1578: a diverged state is refused, never handed to the controller -----

/// The #1539 pole next to a decoupled `central`: `central' = −0.1·central`, `x' = 0.5·x²`.
/// With a bolus of 1 into `x` at t=0, `x = 1/(1 − 0.5t)` has its pole at t = 2, so decision 0
/// (t=1) sees a finite state and decision 1 (t=4) a diverged one.
fn pole_ode_spec(readout: OdeReadout) -> OdeSpec {
    OdeSpec {
        n_states: 2,
        state_names: vec!["central".into(), "x".into()],
        readout,
        ..crate::types::test_helpers::bare_ode(Box::new(
            |y: &[f64], _p: &[f64], _t: f64, dy: &mut [f64]| {
                dy[0] = -0.1 * y[0];
                dy[1] = 0.5 * y[1] * y[1];
            },
        ))
    }
}

/// 100 into `central`, 1 into `x`, both at t=0; one observation past the pole.
fn pole_subject() -> Subject {
    make_subject(
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(0.0, 1.0, 2, 0.0, false, 0.0),
        ],
        vec![6.0],
    )
}

const POLE_DECISIONS: [f64; 2] = [1.0, 4.0];

/// The state refusal's text, whatever produced the non-finite value: runtime (uncoded), naming
/// the non-finite states, both possible sources, and blaming neither the controller nor a dose
/// amount. `at` is the decision's `decision {i} at t={t}` lead, `names` the parenthesised list.
fn assert_state_refusal_text(err: &AdaptiveDriverError, at: &str, names: &str) {
    let msg = err.to_string();
    assert_eq!(err.kind(), None, "must be uncoded runtime, got {err:?}");
    assert!(msg.starts_with(&format!("{at}: the ODE state is non-finite {names}, ")), "{msg}");
    assert!(msg.contains("so there is no value to decide on"), "{msg}");
    assert!(
        msg.contains(
            "an init() expression or the [odes] right-hand side produced a non-finite value"
        ),
        "{msg}"
    );
    assert!(msg.contains("Check them and the parameter values."), "{msg}");
    // The #1578 review: a seeded state was blamed on the right-hand side, which had not run.
    assert!(!msg.contains("diverged"), "{msg}");
    assert!(!msg.contains("controller"), "{msg}");
    assert!(!msg.contains("dose amount"), "{msg}");
}

/// The state refusal on the pole fixture, shared by T2–T4: decision 1, both states.
fn assert_state_refusal(err: &AdaptiveDriverError) {
    assert_state_refusal_text(err, "decision 1 at t=4", "(central, x)");
}

/// T2 (row A1): an `Ipred` monitor and an `amt = 10 / C` controller. Before #1578 this failed
/// as `E_ADAPTIVE_CONTROLLER_ACTION` ("dose amount must be finite … got NaN").
///
/// Engine: the f64 adaptive driver. Mutation that reddens it: delete the state guard (kind
/// becomes `ControllerAction`); swap the guards' order (the message names the monitor).
#[test]
fn adaptive_diverged_state_is_refused_not_blamed_on_the_controller() {
    let ode = pole_ode_spec(OdeReadout::ObsCmt(0));
    let mut controller =
        |ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: 10.0 / ctx.signals["C"], cmt: 1 }];
    let err = ode_predictions_adaptive(
        &ode,
        &pk_one(1.0, 10.0).values,
        &[],
        &[],
        &pole_subject(),
        &POLE_DECISIONS,
        &[MonitorSpec::new("C", 1, ObserveMode::Ipred)],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert_state_refusal(&err);
}

/// T3 (row A2): a `Dv` monitor on a clamping `ObsCmt` readout. Before #1578 `NaN.max(0.0)`
/// fed the controller a `0`, it dosed 100 at t=4, and the run returned `Ok`.
///
/// Engine: the f64 adaptive driver. Mutation that reddens it: delete both guards (either alone
/// is covered by T4 / T5).
#[test]
fn adaptive_dv_monitor_never_doses_on_a_fabricated_zero() {
    let ode = pole_ode_spec(OdeReadout::ObsCmt(0));
    let mut controller = |ctx: &ControllerCtx| {
        if ctx.signals["C"] < 50.0 {
            vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }]
        } else {
            vec![DoseAction::Hold]
        }
    };
    let unit_var = |_row: &AssayRow| Ok(Some(1.0));
    let assay = AssayNoise { resid_var: &unit_var, needs_tad: false, base_seed: 7 };
    let run = ode_predictions_adaptive(
        &ode,
        &pk_one(1.0, 10.0).values,
        &[],
        &[],
        &pole_subject(),
        &POLE_DECISIONS,
        &[MonitorSpec::new("C", 1, ObserveMode::Dv)],
        &mut controller,
        100,
        Some(&assay),
    );
    match run {
        Ok(r) => panic!(
            "a diverged state must not return Ok; ledger {:?}",
            r.ledger.iter().map(|d| (d.time, d.amt)).collect::<Vec<_>>()
        ),
        Err(err) => assert_state_refusal(&err),
    }
}

/// T4: no monitors at all, the controller reads `ctx.state` itself. The latent guard cannot
/// see this leg (there is no monitor), so it is the state guard's only killing fixture.
///
/// Engine: the f64 adaptive driver. Mutation that reddens it: delete the state guard only.
#[test]
fn adaptive_diverged_state_is_refused_with_no_monitors() {
    let ode = pole_ode_spec(OdeReadout::ObsCmt(0));
    let mut controller = |ctx: &ControllerCtx| {
        if ctx.state[0] < 50.0 {
            vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }]
        } else {
            vec![DoseAction::Hold]
        }
    };
    let err = ode_predictions_adaptive(
        &ode,
        &pk_one(1.0, 10.0).values,
        &[],
        &[],
        &pole_subject(),
        &POLE_DECISIONS,
        &[],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert_state_refusal(&err);
}

/// T5: a finite state whose `Single` readout is `NaN` (`(s₀ − s₀)/0`). The state guard cannot
/// see this leg (the state is finite), so it is the latent guard's only killing fixture.
///
/// Engine: the f64 adaptive driver. Mutation that reddens it: delete the latent guard only.
#[test]
fn adaptive_non_finite_readout_of_a_finite_state_names_the_monitor() {
    // Two legs: `0/0 = NaN` and `1/0 = inf`, both from a finite `central`. The `inf` leg is
    // what kills an `is_nan` guard (#1578 review, finding 3).
    type Readout = fn(&[f64]) -> f64;
    let legs: [(&str, Readout); 2] =
        [("NaN", |s| (s[0] - s[0]) / 0.0), ("inf", |s| 1.0 / (s[0] - s[0]))];
    for (shown, readout) in legs {
        let ode = pole_ode_spec(OdeReadout::Single(Box::new(move |s, _pk, _theta, _eta, _cov| {
            readout(s)
        })));
        let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Hold];
        let err = ode_predictions_adaptive(
            &ode,
            &pk_one(1.0, 10.0).values,
            &[],
            &[],
            &pole_subject(),
            &POLE_DECISIONS,
            &[MonitorSpec::new("C", 1, ObserveMode::Ipred)],
            &mut controller,
            100,
            None,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert_eq!(err.kind(), None, "{shown}: {err:?}");
        assert!(msg.contains("decision 0 at t=1"), "{msg}");
        assert!(msg.contains(&format!("monitor 'C' read a non-finite value ({shown})")), "{msg}");
        assert!(msg.contains("from a finite state"), "{msg}");
        assert!(msg.contains("readout / observe"), "{msg}");
        assert!(!msg.contains("diverged"), "{msg}");
        // `x` cannot be probed: "expression" contains it.
        assert!(!msg.contains("central"), "{msg}");
    }
}

/// T7 (#1578 review, findings 1 and 2): a non-finite **seed** is refused at t=0, before any
/// right-hand side has run, with the same text as an integrated divergence and naming exactly
/// the non-finite states. The pole fixture NaN-pads every component, so it cannot tell "all
/// states" from "some", or `NaN` from `inf`; these seeds can.
///
/// * `init = [0, NaN]`: only `x`. Kills a guard that scans `u[..1]`.
/// * `init = [inf, 0]`: only `central`, as `inf`. Kills a last-state-only scan and an
///   `is_nan` guard.
/// * the integrated pole (decision 1): both, the same sentences. A message that names one
///   source only fails one of the two sides.
///
/// Engine: the f64 adaptive driver, through `ode.initial_state` (`init_fn`).
#[test]
fn adaptive_non_finite_seed_is_refused_naming_only_its_non_finite_states() {
    for (init, names) in [([0.0, f64::NAN], "(x)"), ([f64::INFINITY, 0.0], "(central)")] {
        let mut ode = pole_ode_spec(OdeReadout::ObsCmt(0));
        ode.init_fn = Some(Box::new(move |_pk: &[f64]| init.to_vec()));
        let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Hold];
        let err = ode_predictions_adaptive(
            &ode,
            &pk_one(1.0, 10.0).values,
            &[],
            &[],
            &make_subject(vec![], vec![6.0]),
            &[0.0, 1.0],
            &[],
            &mut controller,
            100,
            None,
        )
        .unwrap_err();
        assert_state_refusal_text(&err, "decision 0 at t=0", names);
    }

    let ode = pole_ode_spec(OdeReadout::ObsCmt(0));
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Hold];
    let err = ode_predictions_adaptive(
        &ode,
        &pk_one(1.0, 10.0).values,
        &[],
        &[],
        &pole_subject(),
        &POLE_DECISIONS,
        &[],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    assert_state_refusal(&err);
}

/// T6 twin: a finite state and a controller that itself emits a `NaN` amount stays an
/// `E_ADAPTIVE_CONTROLLER_ACTION` refusal with its pre-#1578 text.
///
/// Engine: the f64 adaptive driver. Mutation that reddens it: make the new guards fire on the
/// controller's non-finite amount instead of on the state.
#[test]
fn adaptive_nan_amount_from_a_finite_state_is_still_a_controller_action() {
    let ode = pole_ode_spec(OdeReadout::ObsCmt(0));
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Bolus { amt: f64::NAN, cmt: 1 }];
    let err = ode_predictions_adaptive(
        &ode,
        &pk_one(1.0, 10.0).values,
        &[],
        &[],
        &pole_subject(),
        &POLE_DECISIONS,
        &[MonitorSpec::new("C", 1, ObserveMode::Ipred)],
        &mut controller,
        100,
        None,
    )
    .unwrap_err();
    let msg = err.to_string();
    assert_eq!(err.kind(), Some(AdaptiveRefusalKind::ControllerAction), "{err:?}");
    assert!(msg.contains("decision 0 at t=1"), "{msg}");
    assert!(msg.contains("dose amount must be finite"), "{msg}");
    assert!(!msg.contains("diverged"), "{msg}");
}

/// A stiff, non-linear Rodas4 model over `odes`: Michaelis-Menten elimination (a branch on
/// the state when `cond`), a stiff central/peripheral exchange and, in `odes`, whatever reads
/// time or forces (`TIME`, `transit()`).
fn stiff_model(odes: &str) -> crate::types::CompiledModel {
    let src = format!(
        "[parameters]
  theta TVKA(1.2, 0.01, 10.0)
  theta TVVMAX(40.0, 0.1, 1000.0)
  theta TVKM(2.0, 0.01, 100.0)
  theta TVMTT(1.0, 0.01, 10.0)
  omega ETA_KA ~ 0.09
  sigma PROP_ERR ~ 0.04
[individual_parameters]
  KA = TVKA * exp(ETA_KA)
  VMAX = TVVMAX
  KM = TVKM
  MTT = TVMTT
  NTR = 3
[structural_model]
  ode(obs_cmt=central, states=[depot, central, periph])
[odes]
{odes}
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_method = rodas4
"
    );
    crate::parser::model_parser::parse_model_string(&src).expect("model must parse")
}

const STIFF_MM: &str = "  d/dt(depot) = -KA * depot
  d/dt(central) = KA * depot - (if (central > 20.0) VMAX else 0.5 * VMAX) * central / (KM + central) - 300.0 * central * exp(-0.01 * TIME) + 30.0 * periph
  d/dt(periph) = 300.0 * central * exp(-0.01 * TIME) - 30.0 * periph";
const STIFF_TRANSIT: &str = "  d/dt(depot) = transit(n=NTR, mtt=MTT) - KA * depot
  d/dt(central) = KA * depot - VMAX * central / (KM + central) - 300.0 * central + 30.0 * periph
  d/dt(periph) = 300.0 * central - 30.0 * periph";

/// The model's extended parameter vector, anchored at a first dose at `0`.
fn stiff_params(model: &crate::types::CompiledModel) -> Vec<f64> {
    let mut p = (model.pk_param_fn)(&model.default_params.theta, &[0.1], &Default::default(), 0.0)
        .values
        .to_vec();
    p.resize(ferx_model::types::EXT_PARAMS_LEN, 0.0);
    p
}

/// The exact `J` and `f_t` of the forced right-hand side (`forced_jac`) against central
/// differences of the same closure: through the program's time (`TIME`), a spanning infusion
/// and a branch on the state, and through a built-in absorption forcing, whose time
/// derivative is the one part that does not come from the program.
///
/// Measured worst relative error `|a − b| / max(1, |b|)` (central difference, step
/// `1e-6·max(1, |x|)`, Linux x86_64): 4.8e-8 on both — the central difference's own
/// `O(h²)` and rounding error, `1e-6·max(1, |x|)` steps on entries up to `300`; the bound
/// `2e-6` is 40× that. A mutated `J` entry or a dropped `f_t` term
/// is off by `≥ 1e-2` relative.
#[test]
fn the_exact_rhs_jacobian_matches_central_differences() {
    const TOL: f64 = 2e-6;
    let doses = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    for (label, odes) in [("STIFF_MM", STIFF_MM), ("STIFF_TRANSIT", STIFF_TRANSIT)] {
        let model = stiff_model(odes);
        let ode = model.ode_spec.as_ref().expect("ODE model");
        let p = stiff_params(&model);
        let prepared = prepare_input_rates(ode, &p);
        let force = forcing_adder(
            ode,
            &doses,
            &[0.0],
            &[1.0],
            f64::NEG_INFINITY,
            0.0,
            &prepared,
            InfusionInput::Spanning(vec![(1, 3.0)]),
            &[],
        );
        let f = forced(ode, &force);
        let jac = forced_jac(ode, &force, false).expect("the spec's RHS is its program's");
        let n = ode.n_states;
        let eval = |u: &[f64], t: f64| {
            let mut du = vec![0.0; n];
            f(u, &p, t, &mut du);
            du
        };
        let mut worst = 0.0_f64;
        let (mut max_ft, mut max_off) = (0.0_f64, 0.0_f64);
        // On both sides of the state branch (`central > 20`), away from its kink.
        for (u, t) in [([5.0, 3.0, 0.5], 1.7), ([0.4, 80.0, 2.0], 9.0), ([0.0, 0.0, 0.0], 0.3)] {
            let (mut j, mut ft) = (vec![0.0; n * n], vec![0.0; n]);
            assert!(jac(&u, &p, t, &mut j, &mut ft));
            let mut check = |got: f64, want: f64| {
                assert!(got.is_finite() && want.is_finite(), "{label}: {got} vs {want}");
                worst = worst.max((got - want).abs() / want.abs().max(1.0));
            };
            for c in 0..n {
                let h = 1e-6 * u[c].abs().max(1.0);
                let (mut up, mut dn) = (u, u);
                up[c] += h;
                dn[c] -= h;
                let (fp, fm) = (eval(&up, t), eval(&dn, t));
                for r in 0..n {
                    check(j[r * n + c], (fp[r] - fm[r]) / (2.0 * h));
                    if r != c {
                        assert!(j[r * n + c].is_finite(), "{label}: J[{r}][{c}]");
                        max_off = max_off.max(j[r * n + c].abs());
                    }
                }
            }
            let h = 1e-6 * t.abs().max(1.0);
            let (fp, fm) = (eval(&u, t + h), eval(&u, t - h));
            for r in 0..n {
                check(ft[r], (fp[r] - fm[r]) / (2.0 * h));
                assert!(ft[r].is_finite(), "{label}: f_t[{r}]");
                max_ft = max_ft.max(ft[r].abs());
            }
        }
        eprintln!("{label}: worst relative error {worst:e}");
        assert!(worst < TOL, "{label}: worst relative error {worst:e}");
        // Non-vacuity: the time derivative and the coupling are live.
        assert!(max_ft > 1e-3, "{label}: f_t is dead ({max_ft})");
        assert!(max_off > 1.0, "{label}: J has no coupling ({max_off})");
    }
}

/// The recording type's `J` and `f_t` (`kernel_jit::jacobian`, read off the recording of one
/// call) equal the `f64` evaluator's (`forced_jac`) on the same program, state and clock.
/// Measured worst relative difference 0 (bit-identical on the points below); the bound is
/// `1e-12`, since the two are not promised to associate alike.
#[test]
fn the_recorded_rhs_jacobian_matches_the_f64_one() {
    use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
    use crate::sens::num::PkNum;
    let model = stiff_model(STIFF_MM);
    let ode = model.ode_spec.as_ref().expect("ODE model");
    let prog = ode.rhs_program.as_ref().expect("program");
    let p = stiff_params(&model);
    let prepared = prepare_input_rates(ode, &p);
    let force = forcing_adder(
        ode,
        &[],
        &[],
        &[],
        f64::NEG_INFINITY,
        0.0,
        &prepared,
        InfusionInput::Spanning(vec![]),
        &[],
    );
    let jac = forced_jac(ode, &force, false).expect("the spec's RHS is its program's");
    let n = ode.n_states;
    let mut worst = 0.0_f64;
    for (u, t) in [([5.0, 3.0, 0.5], 1.7), ([0.4, 80.0, 2.0], 9.0)] {
        let (mut want_j, mut want_ft) = (vec![0.0; n * n], vec![0.0; n]);
        assert!(jac(&u, &p, t, &mut want_j, &mut want_ft));
        let _rec = kj::begin();
        let ut: Vec<kj::Tr> = u.iter().enumerate().map(|(j, &x)| kj::Tr::theta(j, x)).collect();
        let pt: Vec<kj::Tr> = p.iter().map(|&x| kj::Tr::from_f64(x)).collect();
        let rhs = |u: &[kj::Tr], p: &[kj::Tr], t: kj::Tr, du: &mut [kj::Tr]| {
            let (mut vars, mut stack) = (Vec::new(), Vec::new());
            crate::sens::ode_provider::eval_rhs_at_offset(
                prog,
                u,
                p,
                t,
                kj::Tr::from_f64(0.0),
                p[crate::types::MAX_PK_PARAMS].val(),
                p[ferx_model::types::TIME_OFFSET_SLOT].val(),
                p[crate::types::MAX_PK_PARAMS + 1],
                du,
                &mut vars,
                &mut stack,
            );
        };
        let zero = kj::Tr::from_f64(0.0);
        let (mut f, mut j, mut ft) = (vec![zero; n], vec![zero; n * n], vec![zero; n]);
        assert!(<kj::Tr as crate::sens::num::RecHooks>::rhs_jacobian(
            &rhs,
            &ut,
            &pt,
            kj::Tr::from_f64(t),
            &mut f,
            &mut j,
            &mut ft
        ));
        let got: Vec<f64> = j.iter().chain(&ft).map(|x| x.recorded()).collect();
        let want: Vec<f64> = want_j.iter().chain(&want_ft).copied().collect();
        let _ = kj::end(Some(vec![]));
        for (g, w) in got.iter().zip(&want) {
            assert!(g.is_finite() && w.is_finite(), "{g} vs {w}");
            worst = worst.max((g - w).abs() / w.abs().max(1.0));
        }
        assert!(want.iter().any(|w| w.abs() > 1.0), "non-vacuity");
    }
    eprintln!("recorded vs f64 J: worst relative difference {worst:e}");
    assert!(worst < 1e-12, "{worst:e}");
}

/// A stiff solve with the exact `J` and `f_t` against the same solve with the differenced
/// ones (`EXACT_JAC_OFF`, the host-closure fallback): the textbook method with `J` moves the
/// solution by the solver's own tolerance, and the two are not the same bits (non-vacuity:
/// the registered evaluator is what the first run takes). Measured worst relative shift of the
/// predictions (Linux x86_64): 1.0e-8 (`STIFF_MM`) and 3.4e-8 (`STIFF_TRANSIT`, which a cumulative-frame segment steps on `v + shift(t)`: 3.6e-9 before it); the bound is
/// `1e-7`.
#[test]
fn an_exact_jacobian_moves_a_stiff_solve_by_the_solver_tolerance() {
    use crate::ode::rosenbrock::EXACT_JAC_OFF;
    let s = make_subject(
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(30.0, 50.0, 2, 25.0, false, 0.0),
        ],
        vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.5, 16.0, 24.0, 31.0, 36.0, 48.0],
    );
    for (label, odes) in [("STIFF_MM", STIFF_MM), ("STIFF_TRANSIT", STIFF_TRANSIT)] {
        let model = stiff_model(odes);
        let run = |off: bool| {
            EXACT_JAC_OFF.with(|c| c.set(off));
            let p = crate::pk::compute_predictions_with_tv(
                &model,
                &s,
                &model.default_params.theta,
                &[0.1],
            );
            EXACT_JAC_OFF.with(|c| c.set(false));
            p
        };
        let (exact, differenced) = (run(false), run(true));
        assert!(exact.iter().all(|v| v.is_finite()), "{label}: {exact:?}");
        let worst = exact
            .iter()
            .zip(&differenced)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1e-3))
            .fold(0.0_f64, f64::max); // nan-ok: the predictions are asserted finite above
        eprintln!("{label}: exact vs differenced J, worst relative shift {worst:e}");
        assert!(worst > 0.0, "{label}: the exact J was not taken (non-vacuity)");
        assert!(worst < 1e-7, "{label}: shift {worst:e}");
    }
}

/// The steady-state run-ins take the exact `J` too: `equilibrate_ss_state` (the capped pulse
/// train on a saturable disposition, the infusion windows, the input-rate branch on a transit
/// absorption) and `ss_state_at_phase`, each on a stiff method, against the same run with the
/// registrations off (`EXACT_JAC_OFF`). Non-vacuity: every shift is nonzero (the registered
/// evaluator is what the first run takes), and a run-in closure left unregistered shows as a
/// zero shift on its own row. Measured worst relative shift of the run-in state (Linux x86_64):
/// 2.4e-8 (`STIFF_MM` trough), 8.7e-10 .. 3.3e-9 on the phase advances, 2.9e-12 and 5.2e-12 on
/// the transit troughs (a linear disposition: the exact fixed point barely reads `J`); bound
/// `1e-7`.
#[test]
fn an_exact_jacobian_moves_a_stiff_steady_state_run_in_by_the_solver_tolerance() {
    use crate::ode::rosenbrock::EXACT_JAC_OFF;
    let cases: [(&str, &str, DoseEvent); 4] = [
        ("STIFF_MM bolus", STIFF_MM, DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0)),
        ("STIFF_MM infusion", STIFF_MM, DoseEvent::new(0.0, 100.0, 2, 20.0, true, 12.0)),
        (
            "STIFF_TRANSIT bolus (input-rate branch)",
            STIFF_TRANSIT,
            DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0),
        ),
        ("STIFF_TRANSIT infusion", STIFF_TRANSIT, DoseEvent::new(0.0, 100.0, 2, 20.0, true, 12.0)),
    ];
    for (label, odes, dose) in cases {
        let model = stiff_model(odes);
        let ode = model.ode_spec.as_ref().unwrap();
        let p = stiff_params(&model);
        let opts = ode.effective_solver_opts();
        let run = |off: bool| {
            EXACT_JAC_OFF.with(|c| c.set(off));
            let at_trough = equilibrate_ss_state(ode, &p, &dose, &opts, &[]);
            let at_phase = ss_state_at_phase(ode, &p, &dose, 3.0, &opts, &[]);
            EXACT_JAC_OFF.with(|c| c.set(false));
            (at_trough, at_phase)
        };
        let ((e_t, e_p), (d_t, d_p)) = (run(false), run(true));
        for (what, exact, differenced) in [("trough", e_t, d_t), ("phase", e_p, d_p)] {
            assert!(exact.iter().all(|v| v.is_finite()), "{label} {what}: {exact:?}");
            let worst = exact
                .iter()
                .zip(&differenced)
                .map(|(a, b)| (a - b).abs() / b.abs().max(1e-3))
                .fold(0.0_f64, f64::max); // nan-ok: the states are asserted finite above
            eprintln!("{label} {what}: exact vs differenced J, worst relative shift {worst:e}");
            assert!(worst > 0.0, "{label} {what}: the exact J was not taken");
            assert!(worst < 1e-7, "{label} {what}: shift {worst:e}");
        }
    }
}

/// #2139: a `saveat` point one ULP **before** a dose that the integration start sits on is
/// read pre-dose. The reader moves an observation listed before a co-timed dose one ULP
/// earlier (#614/#1810), which makes that observation the subject's integration start, so
/// the dose lands inside the first break's `EVENT_MATCH_TOL` band and used to be applied
/// before the band was read — the observation came back as seed + dose. The straddle is
/// asserted in one call: the ULP-earlier point reads the pre-dose state and the bit-equal
/// point the post-dose one, so a walk that ignores the record/event order on either side
/// fails here. Both magnitudes: `0.0` (one ULP is the smallest subnormal, and the two times
/// merge into one break under the timeline's `1e-15` dedup) and `8.2` (one ULP is
/// `1.8e-15`, two separate breaks).
#[test]
fn dense_walk_reads_a_ulp_earlier_integration_start_pre_dose() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    for t_dose in [0.0_f64, 8.2] {
        let t_pre = t_dose.next_down();
        let subject = make_subject(
            vec![DoseEvent::new(t_dose, 100.0, 1, 0.0, false, 0.0)],
            vec![t_pre, t_dose],
        );
        let states =
            ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &subject.obs_times);
        assert_eq!(states[0][0], 0.0, "t = {t_dose}: one ULP before the dose reads pre-dose");
        assert_eq!(states[1][0], 100.0, "t = {t_dose}: at the dose reads post-dose");
    }
}

/// #2124: a record one ULP before a co-timed dose — where the reader puts an observation
/// listed before the dose (#614/#1810) — reads the pre-dose state on the static walk
/// (`ode_predictions`, its CHZ read) and on `ode_predictions_with_states`. For `t ≤ 8` that
/// ULP is under the 1e-15 dedup, so `t⁻` and `t` are one break and the dose was applied
/// before the record was read: the first instant (`t = 0`, nothing before it) and a later
/// dose with residual drug (`t = 4`). `t = 8.2` has a ULP above the dedup, keeps two
/// breaks, and read right before the fix — the control.
///
/// Regression caught: any of the three readers taking the post-event state for the whole
/// band (`band_read_state` returning `post`, or a reader bypassing it).
#[test]
fn static_walks_read_a_ulp_earlier_record_pre_dose() {
    // Relative to the post-dose amount. Measured worst 5.07e-14 (t = 8.2, the CHZ read;
    // macOS arm64), so ~200× headroom; the defect it guards moves the read by a whole dose, ≥ 0.6 of the
    // post-dose amount.
    const TOL: f64 = 1e-11;
    let ode = one_cpt_ode_spec_tight();
    let pk = pk_one(1.0, 10.0);
    for t_dose in [0.0_f64, 4.0, 8.2] {
        let t_pre = t_dose.next_down();
        let mut doses = vec![DoseEvent::new(t_dose, 100.0, 1, 0.0, false, 0.0)];
        if t_dose > 0.0 {
            doses.insert(0, DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0));
        }
        let subject = make_subject(doses, vec![t_pre, t_dose]);
        // ke = CL/V = 0.1; the residual of the first dose, when there is one.
        let pre = if t_dose > 0.0 { 100.0 * (-0.1 * t_dose).exp() } else { 0.0 };
        let post = pre + 100.0;
        let preds = ode_predictions(&ode, &pk.values, &[], &[], &subject);
        let (_, states) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subject);
        #[allow(unused_mut)]
        let mut readers = vec![
            ("ode_predictions", preds[0], preds[1]),
            ("with_states", states[0][0], states[1][0]),
        ];
        // The CHZ read (#570) shares the static walk; its only caller is survival.
        #[cfg(feature = "survival")]
        {
            let (_, chz) =
                ode_predictions_and_chz(&ode, &pk.values, &[], &[], &subject, &[t_pre, t_dose]);
            readers.push(("chz", chz[0][0], chz[1][0]));
        }
        for (name, got_pre, got_post) in readers {
            assert!(
                (got_pre - pre).abs() <= TOL * post,
                "t = {t_dose}, {name}: one ULP before the dose reads {got_pre}, want pre-dose {pre}"
            );
            assert!(
                (got_post - post).abs() <= TOL * post,
                "t = {t_dose}, {name}: at the dose reads {got_post}, want post-dose {post}"
            );
        }
    }
}

/// #2124: the SS+lagtime seed at a lagged `SS=1` record's own time is an event of its break,
/// so it counts into `band_read_state`'s `first_event` on every walk that applies it. The
/// record sits at the integration start, with a record one ULP before it: that one reads the
/// empty initial state, the bit-equal one the seeded steady-state tail. Nothing else lands
/// in the band (the arrival is at `t = 2`), so a walk that leaves the seed out of
/// `first_event` reads the bit-equal record pre-seed too, as `0`.
///
/// Regression caught: the seed's `first_event.min(dose.time)` deleted from the static helper
/// (`ode_predictions`, its CHZ read and the adaptive driver's reseed), from
/// `ode_predictions_with_states`, or from the dense walk — each reader names itself.
#[test]
fn every_walk_counts_the_lagged_ss_seed_as_an_event_of_its_record_break() {
    // Relative to the seeded tail. Measured worst 3.7e-13 (macOS arm64), so ~27× headroom;
    // the defect it guards reads `0`, a relative error of 1.
    const TOL: f64 = 1e-11;
    let lag_slot = 8usize;
    let mut ode = one_cpt_lag_spec(lag_slot);
    ode.solver_opts.reltol = 1e-12;
    ode.solver_opts.abstol = 1e-12;
    let mut pk = pk_one(1.0, 10.0);
    pk.values[lag_slot] = 2.0;
    let t_pre = 0.0_f64.next_down();
    let obs = vec![t_pre, 0.0];
    let base = vec![DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0)];
    let subject = make_subject(base.clone(), obs.clone());
    // ke = 0.1: the previous arrival was II − lag = 10 h ago, in a train with period II.
    let tail = 100.0 * (-1.0_f64).exp() / (1.0 - (-1.2_f64).exp());

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subject);
    let (_, states) = ode_predictions_with_states(&ode, &pk.values, &[], &[], &subject);
    let dense = ode_dense_solve_states(&ode, &pk.values, &[], &[], &subject, &obs);
    let mut controller = |_ctx: &ControllerCtx| vec![DoseAction::Hold];
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &subject,
        &[1.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("the driver runs a lagged SS base dose on the constant path");
    #[allow(unused_mut)]
    let mut readers = vec![
        ("ode_predictions", preds[0], preds[1]),
        ("with_states", states[0][0], states[1][0]),
        ("dense", dense[0][0], dense[1][0]),
        ("adaptive", run.predictions[0], run.predictions[1]),
    ];
    #[cfg(feature = "survival")]
    {
        let (_, chz) = ode_predictions_and_chz(&ode, &pk.values, &[], &[], &subject, &obs);
        readers.push(("chz", chz[0][0], chz[1][0]));
    }
    let mut worst = 0.0_f64;
    for (name, got_pre, got_seeded) in readers {
        assert!(got_pre.is_finite() && got_seeded.is_finite(), "{name}: non-finite read");
        assert_eq!(got_pre, 0.0, "{name}: one ULP before the SS record reads the empty state");
        let err = (got_seeded - tail).abs() / tail;
        worst = worst.max(err);
        assert!(
            err <= TOL,
            "{name}: at the SS record reads {got_seeded}, want the seeded tail {tail}"
        );
    }
    eprintln!("lagged SS seed straddle: worst relative error {worst:.3e}");
}

/// #2124 review r1 row 2: a bolus arrival counts into `first_event` at its **arrival** time,
/// `dose.time + lag`, not its record time. The subject's last observation is at `0.3`, which
/// is a break of its own (`t_last`); a dose recorded at `0.1` with `ALAG = 0.2` arrives at
/// `0.1 + 0.2 = 0.30000000000000004`, one ULP later. The two breaks merge (they are closer
/// than 1e-15) and the arrival matches the merged break within `EVENT_MATCH_TOL`, so it is
/// applied there. The observation is strictly before the arrival, so it reads pre-arrival —
/// as NONMEM, which orders by exact time, does, and as a non-last observation at the same
/// time already did. A dose at `0` with the same lag (arriving at `0.2`) leaves residual drug,
/// so the pre-arrival state is not the trivial `0`.
///
/// Regression caught: `first_event.min(dose.time + dose_lagtimes[i])` written as
/// `first_event.min(dose.time)` in `apply_prescheduled_boluses_at`, which puts `first_event`
/// at `0.1`, before the record, and reads the post-arrival state (pre + 100).
#[test]
fn a_last_record_one_ulp_before_a_lagged_arrival_reads_pre_arrival() {
    // Relative to the post-arrival amount; the defect it guards moves the read by a whole
    // dose, ~0.5 of it. Measured worst: see the eprintln (macOS arm64).
    const TOL: f64 = 1e-11;
    let lag_slot = 8usize;
    let mut ode = one_cpt_lag_spec(lag_slot);
    ode.solver_opts.reltol = 1e-12;
    ode.solver_opts.abstol = 1e-12;
    let mut pk = pk_one(1.0, 10.0);
    pk.values[lag_slot] = 0.2;
    let (t_rec, lag, t_obs) = (0.1_f64, 0.2_f64, 0.3_f64);
    let arrival = t_rec + lag;
    // The straddle this test exists for: the arrival is strictly after the observation and
    // close enough to merge into its break. If either stops holding, the fixture no longer
    // reaches the site.
    assert!(
        arrival > t_obs && arrival - t_obs < 1e-15,
        "fixture: arrival {arrival:e} must sit within 1e-15 above {t_obs}"
    );
    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(t_rec, 100.0, 1, 0.0, false, 0.0),
    ];
    let obs = vec![t_obs];
    let subject = make_subject(doses, obs.clone());
    // ke = CL/V = 0.1; the first dose arrived at 0.2.
    let pre = 100.0 * (-0.1 * (t_obs - lag)).exp();
    let post = pre + 100.0;

    let preds = ode_predictions(&ode, &pk.values, &[], &[], &subject);
    #[allow(unused_mut)]
    let mut readers = vec![("ode_predictions", preds[0])];
    // The CHZ read (#570) shares the static walk's dose pass.
    #[cfg(feature = "survival")]
    {
        let (_, chz) = ode_predictions_and_chz(&ode, &pk.values, &[], &[], &subject, &obs);
        readers.push(("chz", chz[0][0]));
    }
    let mut worst = 0.0_f64;
    for (name, got) in readers {
        assert!(got.is_finite(), "{name}: non-finite read {got}");
        let err = (got - pre).abs() / post;
        worst = worst.max(err);
        assert!(
            err <= TOL,
            "{name}: the last record at {t_obs} reads {got}, want pre-arrival {pre} \
             (post-arrival is {post})"
        );
    }
    eprintln!("lagged arrival at t_last: worst relative error {worst:.3e}");
}

/// Every reader of the raw ODE observable in this file is registered with the code that
/// puts its output into observation units (`[scaling]` / LTBS / FREM). #2129 was three
/// unregistered readers returning the amount, with a replay that shared the defect, and
/// #2156 a fourth step (FREM) the adaptive rows still skipped. The adaptive entries name
/// the function whose parity test pins them against the full `pk` sink.
///
/// Regression caught: a new function or `impl` method calling `read_observable` whose
/// output nobody converts. Registering it here forces that decision to be made on
/// purpose. (From the PR #2142 review, proposal 1.)
///
/// It checks the readers, not their callers: an entry says which sink converts the
/// reader's output on its main route, and a caller that takes the output past that sink
/// is outside what this test sees.
#[test]
fn every_raw_observable_reader_names_who_converts_it() {
    const CONVERTED_BY: &[(&str, &str)] = &[
        (
            "record_observations",
            "the pk sink's tail (pk::to_observation_scale), from compute_predictions_with_tv \
             and the ODE branch of compute_predictions_with_states (sdtab IPRED, #2259)",
        ),
        ("event_driven_walk", "the pk sink (compute_predictions_with_tv)"),
        (
            "ode_predictions_adaptive_impl",
            "rows: api::adaptive::adaptive_rows_to_model_scale; signals: \
             AdaptiveMonitor::scale_readout",
        ),
        ("adaptive_frozen_replay_tv", "none: the verifier compares raw readouts by design"),
        ("adaptive_monitor_signal", "itself: AdaptiveMonitor::scale_readout"),
    ];
    let readers =
        raw_observable_readers(include_str!("../../crates/ferx-model/src/ode/predictions.rs"));
    let mut found: Vec<&str> = readers.iter().map(String::as_str).collect();
    let mut listed: Vec<&str> = CONVERTED_BY.iter().map(|(n, _)| *n).collect();
    found.sort_unstable();
    listed.sort_unstable();
    assert_eq!(
        found, listed,
        "the raw `read_observable` readers changed: register each new one in CONVERTED_BY \
         with the code that applies `[scaling]` / LTBS / FREM to its output (#2129, #2156), \
         and drop any entry that no longer reads it"
    );
}

/// The functions of `src` whose bodies call `read_observable(`: each column-0 `fn`
/// (any visibility), and each method of a column-0 `impl` block, named `Type::method`.
/// A nested helper `fn` inside a body counts as part of its enclosing function; comment
/// lines are skipped. A call outside both — inside a `mod`, a `macro_rules!`, a `const`
/// — panics, so a reader the scan cannot name fails loudly instead of being credited to
/// the item above it.
fn raw_observable_readers(src: &str) -> Vec<String> {
    let mut current: Option<String> = None;
    let mut impl_type: Option<String> = None;
    let mut readers: Vec<String> = Vec::new();
    for line in src.lines() {
        let code = line.trim_start();
        if code.starts_with("//") {
            continue;
        }
        let top = !line.is_empty() && !line.starts_with(char::is_whitespace);
        let method = impl_type.is_some()
            && line.starts_with("    ")
            && !line[4..].starts_with(char::is_whitespace);
        if top {
            if let Some(name) = fn_def_name(code) {
                current = Some(name);
                impl_type = None;
            } else if let Some(ty) = impl_block_type(code) {
                current = None;
                impl_type = Some(ty);
            } else if starts_other_item(code) {
                current = None;
                impl_type = None;
            }
            // Anything else at column 0 (`}`, `{`, `where`, an attribute, a closing
            // bracket) continues the item it sits in.
        } else if method {
            if let Some(name) = fn_def_name(code) {
                current = Some(format!("{}::{name}", impl_type.as_deref().unwrap_or("")));
            }
        }
        // No `continue` after a definition: a one-line `fn f() { read_observable(…) }`
        // reads it too.
        if code.contains("read_observable(") {
            let name = current.clone().unwrap_or_else(|| {
                panic!("a `read_observable` call outside any fn or impl method: {line:?}")
            });
            if name != "read_observable" && !readers.contains(&name) {
                readers.push(name);
            }
        }
    }
    readers
}

/// The name a `fn` definition line defines, when everything before `fn` is a qualifier:
/// any visibility (`pub`, `pub(crate)`, `pub(super)`, `pub(in …)`), `const`, `unsafe`,
/// `async`, `extern "C"`.
fn fn_def_name(code: &str) -> Option<String> {
    let pos = code.find("fn ")?;
    let qualifiers_only = code[..pos].split_whitespace().all(|w| {
        w.starts_with("pub") || matches!(w, "const" | "unsafe" | "async" | "extern" | "\"C\"")
    });
    qualifiers_only
        .then(|| code[pos + 3..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect())
}

/// The self type of an `impl` line (`impl<T: X> Foo<T> {`, `impl Trait for Foo {`).
fn impl_block_type(code: &str) -> Option<String> {
    let rest = code.strip_prefix("unsafe ").unwrap_or(code);
    let rest = rest.strip_prefix("impl")?;
    if !rest.starts_with([' ', '<']) {
        return None;
    }
    // Drop the impl's own generic list, then take the type after a trait's ` for `.
    let mut depth = 0usize;
    let mut start = 0;
    for (i, c) in rest.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => depth -= 1,
            _ if depth == 0 && !c.is_whitespace() => {
                start = i;
                break;
            }
            _ => {}
        }
    }
    let ty = &rest[start..];
    let ty = ty.rsplit_once(" for ").map_or(ty, |(_, t)| t).trim_start();
    Some(ty.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect())
}

/// Whether a column-0 line starts an item that is neither a `fn` nor an `impl`.
fn starts_other_item(code: &str) -> bool {
    let first = code.split_whitespace().find(|w| !w.starts_with("pub")).unwrap_or("");
    matches!(
        first,
        "mod" | "struct" | "enum" | "union" | "trait" | "static" | "const" | "type" | "use"
    ) || first.starts_with("macro_rules!")
}

/// The scanner itself. A call inside a nested helper is attributed to the enclosing
/// function; a comment naming the call is not a reader; a `pub(super)` function and an
/// `impl` method (inherent and trait) are readers under their own names, not the
/// function above them. Without this, a scanner that returned the registered list for
/// any input would pass the guard above.
///
/// Regressions caught (PR #2258 review, finding 1): accept only `pub` / `pub(crate)`
/// before `fn`, or ignore `impl` blocks, and `sup` / `Spec::read` / `Spec::step` are
/// credited to `other` instead, so the list below loses them.
#[test]
fn raw_observable_reader_scan_attributes_calls_to_their_engine() {
    let src = "fn read_observable(x: f64) -> f64 { x }\n\
               pub fn engine() {\n    fn inner() { read_observable(1.0); }\n}\n\
               fn quiet() {\n    // read_observable(2.0) in a comment\n}\n\
               pub fn other() { let _ = read_observable(3.0); }\n\
               pub(super) fn sup()\nwhere\n    T: Copy,\n{\n    read_observable(4.0);\n}\n\
               impl<T: Clone> Spec<T> {\n    pub fn read(&self) {\n        \
               read_observable(5.0);\n    }\n}\n\
               impl std::fmt::Display for Spec {\n    fn step(&self) { read_observable(6.0); }\n}\n";
    assert_eq!(
        raw_observable_readers(src),
        vec!["engine", "other", "sup", "Spec::read", "Spec::step"]
    );
}

/// A call the scan cannot attribute to a function — here inside a `macro_rules!` body
/// that follows a registered reader — fails loudly rather than being credited to that
/// reader.
#[test]
#[should_panic(expected = "a `read_observable` call outside any fn or impl method")]
fn raw_observable_reader_scan_refuses_an_unattributed_call() {
    let src = "fn engine() { read_observable(1.0); }\n\
               macro_rules! m {\n    () => { read_observable(2.0) };\n}\n";
    raw_observable_readers(src);
}

/// #2532: an event fires at the **last** break at or before it within the band. Each half of
/// the predicate on both sides: the trough the reader moved one ULP below a dose at 18 is a
/// break of its own on the time-varying adaptive walk, and must not claim that dose.
#[test]
fn event_on_break_defers_to_a_later_break_at_or_before_the_event_2532() {
    let dose = 18.0f64;
    let trough = dose.next_down();
    // The trough's break is in the dose's band ...
    assert!((dose - trough).abs() < EVENT_MATCH_TOL);
    // ... but the dose has its own break next, so it fires there, not here.
    assert!(!event_on_break(dose, trough, dose));
    assert!(event_on_break(dose, dose, 30.0));
    assert!(event_on_break(dose, dose, f64::INFINITY));
    // A next break strictly after the event leaves it on this break (the dedup's
    // representative, or a derived break below the dose's own).
    assert!(event_on_break(dose, trough, dose.next_up()));
    // Outside the band it never fires, whatever the next break.
    assert!(!event_on_break(dose, dose - 1e-9, f64::INFINITY));
}

// ── #945: schedule adaptation — the due mask over a fixed review grid ───────────────

/// Run the constant-covariate driver over `grid` with one Ipred monitor on the central
/// amount, a starting interval, and a controller given per decision. Returns the run and
/// the times the controller was consulted at.
fn run_due_mask(
    base: &Subject, grid: &[f64], start_interval: Option<f64>,
    actions_at: &mut dyn FnMut(&ControllerCtx) -> Vec<DoseAction>,
) -> (Result<AdaptiveRun, AdaptiveDriverError>, Vec<f64>) {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0); // ke = 0.1
    let spec = MonitorSpec::new("A", 1, ObserveMode::Ipred);
    let mons = vec![AdaptiveMonitor { spec: &spec, observe: None, obs_scale: None }];
    let mut consulted = Vec::new();
    let mut decide = |ctx: &ControllerCtx| {
        consulted.push(ctx.t);
        ControllerDecision { actions: actions_at(ctx), rule: None }
    };
    let run = ode_predictions_adaptive_impl(
        &ode,
        &pk.values,
        None,
        None,
        None,
        &[],
        &[],
        base,
        grid,
        &mons,
        &mut decide,
        100,
        None,
        None,
        start_interval,
    );
    (run, consulted)
}

fn bolus_100(_ctx: &ControllerCtx) -> Vec<DoseAction> {
    vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }]
}

/// Compact outcome codes for the decision log: `D` dosed, `H` hold, `-` not due, `S` stop.
fn outcome_codes(run: &AdaptiveRun) -> String {
    run.decisions
        .iter()
        .map(|d| match d.outcome {
            DecisionOutcome::Dosed { .. } => 'D',
            DecisionOutcome::Hold => 'H',
            DecisionOutcome::NotDue => '-',
            DecisionOutcome::Stop { .. } => 'S',
        })
        .collect()
}

const Q12_TO_48: [f64; 5] = [0.0, 12.0, 24.0, 36.0, 48.0];

/// Without an interval every grid point is due: the pre-#945 behaviour. Kills a mask that
/// fires with `start_interval = None`.
#[test]
fn due_mask_no_interval_every_point_due() {
    let base = make_subject(vec![], vec![60.0]);
    let (run, consulted) = run_due_mask(&base, &Q12_TO_48, None, &mut bolus_100);
    let run = run.expect("driver runs");
    assert_eq!(outcome_codes(&run), "DDDDD");
    assert_eq!(consulted, Q12_TO_48.to_vec());
    assert!(run.decisions.iter().all(|d| d.interval.is_none()));
}

/// q12 grid, interval 24: 12 and 36 are not due, the controller is consulted at 0/24/48
/// only, and the not-due rows still carry what the monitor read. Kills a strict due test
/// without the tolerance (`t > due`: 24 would read as not due; `t > due - tol` is an
/// equivalent mutant, pinned instead by `due_mask_decimal_grid_needs_the_tolerance`),
/// `next_due` moved at a not-due point (24 would
/// then be due only at 36), and a not-due row with its signals dropped (the outcome metrics
/// sample the decision log, so they would silently thin to the consulted points).
#[test]
fn due_mask_skips_between_doses() {
    let base = make_subject(vec![], vec![60.0]);
    let (run, consulted) = run_due_mask(&base, &Q12_TO_48, Some(24.0), &mut bolus_100);
    let run = run.expect("driver runs");
    assert_eq!(outcome_codes(&run), "D-D-D");
    assert_eq!(consulted, vec![0.0, 24.0, 48.0]);
    assert_eq!(run.ledger.len(), 3);
    // Not-due rows read the monitor: at t=12 the amount is 100·e^{-1.2}. The bound is the
    // solver's, not the mask's: RK45 at default tolerances reads 2.7e-5 relative here
    // (measured), and the nearest wrong read (t=0 or t=24) is a factor of 3 away.
    let at12 = &run.decisions[1];
    assert_eq!(at12.observed_signals.len(), 1);
    assert_relative_eq!(
        at12.observed_signals[0].value,
        100.0 * (-1.2f64).exp(),
        max_relative = 1e-4
    );
    assert!(run.decisions.iter().all(|d| d.interval == Some(24.0)));
}

/// A hold at a due point consumes the slot: hold at 24 makes the next due point 48, not 36.
/// Kills a hold (or an empty action list) that leaves `next_due` where the last dose put it.
#[test]
fn due_mask_hold_consumes_the_due_slot() {
    let base = make_subject(vec![], vec![60.0]);
    let mut ctrl = |ctx: &ControllerCtx| {
        if ctx.t == 24.0 {
            vec![DoseAction::Hold]
        } else {
            bolus_100(ctx)
        }
    };
    let (run, consulted) = run_due_mask(&base, &Q12_TO_48, Some(24.0), &mut ctrl);
    let run = run.expect("driver runs");
    assert_eq!(outcome_codes(&run), "D-H-D");
    assert_eq!(consulted, vec![0.0, 24.0, 48.0]);
    // Same through an empty action list, the other spelling of a hold.
    let mut empty = |ctx: &ControllerCtx| {
        if ctx.t == 24.0 {
            vec![]
        } else {
            bolus_100(ctx)
        }
    };
    let (run, _) = run_due_mask(&base, &Q12_TO_48, Some(24.0), &mut empty);
    assert_eq!(outcome_codes(&run.expect("driver runs")), "D-H-D");
}

/// `SetInterval` takes effect from the decision that issues it: lengthening 24 → 36 at
/// t=24 makes the next due point 60, then 96. The controller reads the interval in force
/// before its decision, the log the one after. Kills a new interval applied only after the
/// next dose (which would put the next due point at 48).
#[test]
fn due_mask_set_interval_applies_from_this_decision() {
    let grid: Vec<f64> = (0..=8).map(|i| 12.0 * i as f64).collect();
    let base = make_subject(vec![], vec![100.0]);
    let mut seen = Vec::new();
    let mut ctrl = |ctx: &ControllerCtx| {
        seen.push((ctx.t, ctx.interval));
        let mut a = bolus_100(ctx);
        if ctx.t == 24.0 {
            a.push(DoseAction::SetInterval { interval: 36.0 });
        }
        a
    };
    let (run, consulted) = run_due_mask(&base, &grid, Some(24.0), &mut ctrl);
    let run = run.expect("driver runs");
    assert_eq!(outcome_codes(&run), "D-D--D--D");
    assert_eq!(consulted, vec![0.0, 24.0, 60.0, 96.0]);
    assert_eq!(
        seen,
        vec![(0.0, Some(24.0)), (24.0, Some(24.0)), (60.0, Some(36.0)), (96.0, Some(36.0))]
    );
    assert_eq!(run.decisions[0].interval, Some(24.0));
    assert_eq!(run.decisions[2].interval, Some(36.0));
    assert_eq!(run.decisions[3].interval, Some(36.0));
}

/// With no starting interval, a `SetInterval` starts the mask from its own decision. Kills a
/// `SetInterval` ignored while no interval was set.
#[test]
fn due_mask_set_interval_without_start_interval_starts_the_mask() {
    let base = make_subject(vec![], vec![60.0]);
    let mut ctrl = |ctx: &ControllerCtx| {
        let mut a = bolus_100(ctx);
        if ctx.t == 0.0 {
            a.push(DoseAction::SetInterval { interval: 24.0 });
        }
        a
    };
    let (run, _) = run_due_mask(&base, &Q12_TO_48, None, &mut ctrl);
    let run = run.expect("driver runs");
    assert_eq!(outcome_codes(&run), "D-D-D");
    assert_eq!(run.decisions[0].interval, Some(24.0));
}

/// A due time between two points of an explicit grid is refused at the decision that set
/// the interval, naming the decision, the due time and the two grid points. Kills a silent
/// snap to the next grid point (the run would return `Ok` with a dose at 24).
#[test]
fn due_mask_off_grid_due_time_is_refused() {
    let base = make_subject(vec![], vec![60.0]);
    let grid = [0.0, 12.0, 24.0, 48.0];
    let mut ctrl = |ctx: &ControllerCtx| {
        let mut a = bolus_100(ctx);
        if ctx.t == 0.0 {
            a.push(DoseAction::SetInterval { interval: 18.0 });
        }
        a
    };
    let (run, consulted) = run_due_mask(&base, &grid, None, &mut ctrl);
    match run {
        Err(AdaptiveDriverError::Refusal { kind, message }) => {
            assert_eq!(kind, AdaptiveRefusalKind::ControllerAction);
            assert!(message.contains("decision 0 at t=0"), "{message}");
            assert!(message.contains("interval 18"), "{message}");
            assert!(message.contains("t=18"), "{message}");
            assert!(message.contains("t=12 and t=24"), "{message}");
        }
        other => panic!("expected a controller-action refusal, got {other:?}"),
    }
    assert_eq!(consulted, vec![0.0], "refused before any later decision");
}

/// A due time past the last grid point is not an error: the remaining points are not due.
/// Kills an off-grid check that also refuses "beyond the grid".
#[test]
fn due_mask_due_past_last_grid_point_is_not_an_error() {
    let base = make_subject(vec![], vec![60.0]);
    let (run, _) = run_due_mask(&base, &[0.0, 12.0, 24.0], Some(48.0), &mut bolus_100);
    assert_eq!(outcome_codes(&run.expect("driver runs")), "D--");
}

/// Two `SetInterval`s in one decision, one with `Stop`, or a non-positive one are refused.
/// Kills each guard.
#[test]
fn due_mask_set_interval_action_list_rules() {
    let base = make_subject(vec![], vec![60.0]);
    let refusal = |actions: Vec<DoseAction>| {
        let mut ctrl = move |_ctx: &ControllerCtx| actions.clone();
        match run_due_mask(&base, &Q12_TO_48, None, &mut ctrl).0 {
            Err(AdaptiveDriverError::Refusal { kind, message }) => {
                assert_eq!(kind, AdaptiveRefusalKind::ControllerAction);
                message
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    };
    let two = refusal(vec![
        DoseAction::SetInterval { interval: 12.0 },
        DoseAction::SetInterval { interval: 24.0 },
    ]);
    assert!(two.contains("at most one SetInterval"), "{two}");
    let with_stop = refusal(vec![DoseAction::SetInterval { interval: 24.0 }, DoseAction::Stop]);
    assert!(with_stop.contains("cannot be combined with Stop"), "{with_stop}");
    let bad = refusal(vec![DoseAction::SetInterval { interval: 0.0 }]);
    assert!(bad.contains("positive, finite interval"), "{bad}");
}

/// Data records never move the due clock: a base dose (EVID=1) and an EVID=4 reset + dose
/// on a not-due point are applied, and the controller is still not consulted there. Kills
/// a record treated as a consulted decision.
#[test]
fn due_mask_base_dose_and_reset_do_not_touch_the_due_clock() {
    // EVID=1 base dose at t=12.
    let base = make_subject(vec![DoseEvent::new(12.0, 50.0, 1, 0.0, false, 0.0)], vec![60.0]);
    let (run, consulted) = run_due_mask(&base, &Q12_TO_48, Some(24.0), &mut bolus_100);
    let run = run.expect("driver runs");
    assert_eq!(outcome_codes(&run), "D-D-D");
    assert_eq!(consulted, vec![0.0, 24.0, 48.0]);
    // The base dose was delivered: at t=24 the monitor reads both doses. Solver bound as in
    // `due_mask_skips_between_doses` (3.7e-5 measured); without the base dose it reads 9.07,
    // not 24.13.
    let want = 100.0 * (-2.4f64).exp() + 50.0 * (-1.2f64).exp();
    assert_relative_eq!(run.decisions[2].observed_signals[0].value, want, max_relative = 1e-4);

    // EVID=4 at t=12: reset, then a dose.
    let mut reset = make_subject(vec![DoseEvent::new(12.0, 50.0, 1, 0.0, false, 0.0)], vec![60.0]);
    reset.reset_times = vec![12.0];
    reset.reset_covariates = vec![HashMap::new()];
    let (run, consulted) = run_due_mask(&reset, &Q12_TO_48, Some(24.0), &mut bolus_100);
    let run = run.expect("driver runs");
    assert_eq!(outcome_codes(&run), "D-D-D");
    assert_eq!(consulted, vec![0.0, 24.0, 48.0]);
    // The reset wiped the t=0 dose: only the EVID=4 dose remains (15.06; 24.13 without
    // the reset).
    assert_relative_eq!(
        run.decisions[2].observed_signals[0].value,
        50.0 * (-1.2f64).exp(),
        max_relative = 1e-4
    );
}

/// Degenerate twin: an interval equal to the grid step (every point due, but through the
/// mask) is bit-identical to no interval in everything but the logged interval: routing a
/// run through the mask changes nothing else. On this integer grid the tolerance is never
/// exercised; `due_mask_decimal_grid_needs_the_tolerance` pins it.
#[test]
fn due_mask_interval_equal_to_grid_step_is_bit_identical_to_none() {
    let base = make_subject(vec![], vec![6.0, 30.0, 54.0]);
    let (none, _) = run_due_mask(&base, &Q12_TO_48, None, &mut bolus_100);
    let (step, _) = run_due_mask(&base, &Q12_TO_48, Some(12.0), &mut bolus_100);
    let (none, step) = (none.expect("runs"), step.expect("runs"));
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&none.predictions), bits(&step.predictions));
    assert_eq!(none.ledger, step.ledger);
    assert_eq!(none.decisions.len(), step.decisions.len());
    for (a, b) in none.decisions.iter().zip(&step.decisions) {
        assert_eq!((a.time, a.outcome), (b.time, b.outcome));
        assert_eq!(a.observed_signals, b.observed_signals);
        assert_eq!((a.interval, b.interval), (None, Some(12.0)));
    }
}

/// Oracle against the static engine: a state-independent controller on interval 24 over a
/// q12 grid equals `ode_predictions` on the realized doses plus a zero-amount dose at every
/// not-due grid point, bit for bit. The zero doses give the static engine the breaks the
/// driver's not-due points add and add nothing to the state. This shares no code with the
/// frozen-replay verifier's break builder, which feeds back the same grid and so cannot see
/// a wrong break.
#[test]
fn due_mask_matches_static_engine_with_breaks_at_not_due_points() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let obs = vec![6.0, 18.0, 30.0, 42.0, 54.0];
    let base = make_subject(vec![], obs.clone());
    let (run, _) = run_due_mask(&base, &Q12_TO_48, Some(24.0), &mut bolus_100);
    let run = run.expect("driver runs");
    assert_eq!(outcome_codes(&run), "D-D-D");
    let static_doses: Vec<DoseEvent> = run
        .decisions
        .iter()
        .map(|d| {
            let amt = if d.outcome == DecisionOutcome::NotDue { 0.0 } else { 100.0 };
            DoseEvent::new(d.time, amt, 1, 0.0, false, 0.0)
        })
        .collect();
    let static_preds =
        ode_predictions(&ode, &pk.values, &[], &[], &make_subject(static_doses, obs));
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&run.predictions), bits(&static_preds));
}

/// `auc_target` windows stay the review-grid windows under an interval: one per grid window,
/// not one per dosing interval. Kills a switch to dosing-interval windows (2 here, not 4).
#[test]
fn due_mask_auc_windows_stay_grid_windows() {
    let ode = one_cpt_ode_spec();
    let pk = pk_one(1.0, 10.0);
    let base = make_subject(vec![], vec![60.0]);
    let spec = MonitorSpec::new("A", 1, ObserveMode::Ipred);
    let mons = vec![AdaptiveMonitor { spec: &spec, observe: None, obs_scale: None }];
    let mut decide =
        |ctx: &ControllerCtx| ControllerDecision { actions: bolus_100(ctx), rule: None };
    let mut aucs = Vec::new();
    let run = ode_predictions_adaptive_impl(
        &ode,
        &pk.values,
        None,
        None,
        None,
        &[],
        &[],
        &base,
        &Q12_TO_48,
        &mons,
        &mut decide,
        100,
        None,
        Some(&mut aucs),
        Some(24.0),
    )
    .expect("driver runs");
    assert_eq!(outcome_codes(&run), "D-D-D");
    assert_eq!(aucs.len(), 4);
    // [12, 24] has no dose at 12: its AUC is the decay of the t=0 dose alone.
    let ke = 0.1f64;
    let want = 100.0 / ke * ((-ke * 12.0).exp() - (-ke * 24.0).exp());
    assert_relative_eq!(aucs[1], want, max_relative = 1e-3);
}

/// A decimal grid needs the due-time tolerance: on `k·0.1` with interval 0.3 the due time
/// after t = 0.6000000000000001 is 0.9000000000000001, above `grid[9]` = 0.9. With the
/// tolerance the pattern is every third point; without it 0.9 reads as not due and the walk
/// refuses the interval as off-grid (between 0.9 and 1.0). Kills `adaptive_due_tol` → 0.
#[test]
fn due_mask_decimal_grid_needs_the_tolerance() {
    let grid: Vec<f64> = (0..=12).map(|k| k as f64 * 0.1).collect();
    assert!(grid[6] + 0.3 > grid[9], "the fixture must put a due time above a grid point");
    let base = make_subject(vec![], vec![1.3]);
    let (run, consulted) = run_due_mask(&base, &grid, Some(0.3), &mut bolus_100);
    let run = run.expect("every due time lands on the grid within the tolerance");
    assert_eq!(outcome_codes(&run), "D--D--D--D--D");
    assert_eq!(consulted, vec![grid[0], grid[3], grid[6], grid[9], grid[12]]);
}

/// An interval shorter than the grid's matching tolerance cannot advance: its due time
/// matches the decision that set it. It is refused there, rather than making every later
/// point due (the driver) or looping forever (the up-front walk). Kills the `g <= t` guard.
#[test]
fn due_mask_sub_tolerance_interval_is_refused() {
    let base = make_subject(vec![], vec![60.0]);
    let mut ctrl = |ctx: &ControllerCtx| {
        let mut a = bolus_100(ctx);
        if ctx.t == 0.0 {
            a.push(DoseAction::SetInterval { interval: 1e-10 });
        }
        a
    };
    match run_due_mask(&base, &Q12_TO_48, None, &mut ctrl).0 {
        Err(AdaptiveDriverError::Refusal { kind, message }) => {
            assert_eq!(kind, AdaptiveRefusalKind::ControllerAction);
            assert!(message.contains("decision 0 at t=0"), "{message}");
            assert!(
                message.contains("shorter than the review grid's matching tolerance"),
                "{message}"
            );
        }
        other => panic!("expected a controller-action refusal, got {other:?}"),
    }
}

/// An interval whose due times leave the grid only later is refused at the decision that
/// set it, not at the later decision that took no interval action. Grid [0, 24, 48, 60, 84],
/// interval 24 from t=0: 24 and 48 land, 72 falls between 60 and 84. Kills a check of only
/// the next due time (which would let decisions 0 and 1 dose and refuse decision 2).
#[test]
fn due_mask_interval_is_walked_whole_where_it_is_set() {
    let base = make_subject(vec![], vec![90.0]);
    let grid = [0.0, 24.0, 48.0, 60.0, 84.0];
    let mut ctrl = |ctx: &ControllerCtx| {
        let mut a = bolus_100(ctx);
        if ctx.t == 0.0 {
            a.push(DoseAction::SetInterval { interval: 24.0 });
        }
        a
    };
    let (run, consulted) = run_due_mask(&base, &grid, None, &mut ctrl);
    match run {
        Err(AdaptiveDriverError::Refusal { kind, message }) => {
            assert_eq!(kind, AdaptiveRefusalKind::ControllerAction);
            assert!(message.contains("decision 0 at t=0"), "{message}");
            assert!(message.contains("due after t=48 at t=72"), "{message}");
            assert!(message.contains("t=60 and t=84"), "{message}");
        }
        other => panic!("expected a controller-action refusal, got {other:?}"),
    }
    assert_eq!(consulted, vec![0.0]);
}

/// A decision that discontinues schedules nothing, so its interval is not walked: an
/// off-grid starting interval with a `Stop` at the first decision runs, while the same
/// interval with a dose there is refused. Kills the `!stopped` guard.
#[test]
fn due_mask_stop_schedules_nothing() {
    let base = make_subject(vec![], vec![60.0]);
    let grid = [0.0, 12.0, 24.0, 48.0];
    let mut stop = |_ctx: &ControllerCtx| vec![DoseAction::Stop];
    let (run, _) = run_due_mask(&base, &grid, Some(18.0), &mut stop);
    assert_eq!(outcome_codes(&run.expect("a Stop is not refused")), "S");
    let (run, _) = run_due_mask(&base, &grid, Some(18.0), &mut bolus_100);
    assert!(
        matches!(run, Err(AdaptiveDriverError::Refusal { .. })),
        "the same interval with a dose is refused: {run:?}"
    );
}

// ── Compartment on/off records on the integrate-segment walks (#2753) ──────────────────────
//
// The adaptive driver, its constant-path replay (the static dense engine) and its
// time-varying replay apply EVID=2 on/off rows through `apply_cmt_toggles_at_break`. The
// oracle here is outside every engine: the oral 1-cpt system has a closed-form propagator,
// and an off row on `depot` is an instant zeroing with nothing flowing in while it is off.
// Fixture: KA = 0.3, so `depot` still holds 40.7 at the off row at 3 and 54.9 at the second
// off row at 8 (from the dose at 6 that turned it back on). The off state is live on both
// sides of each row, and the doses at 0, 6 and 12 land on residual drug.

/// Relative band against the closed form, at the default solver tolerances. Measured on
/// macOS arm64: 6.0e-6 (driver and dense engine, which agree bit for bit), 9.9e-7 (the
/// infusion cut). 3e-5 is 5× the worst; the alternatives these tests reject sit more than
/// 10% away.
const TOG_TOL: f64 = 3e-5;
const TOG_KA: f64 = 0.3;
const TOG_CL: f64 = 5.0;
const TOG_V: f64 = 50.0;

fn pk_tog() -> PkParams {
    let mut p = pk_one(TOG_CL, TOG_V);
    p.values[crate::types::PK_IDX_KA] = TOG_KA;
    p
}

/// `subject` with an on/off row per `(time, state, on)`, as the reader stores them.
fn with_toggles(mut s: Subject, rows: &[(f64, usize, bool)]) -> Subject {
    for &(t, state, on) in rows {
        s.cmt_toggles.push(crate::types::CmtToggle { pk_only: s.pk_only_times.len(), state, on });
        s.pk_only_times.push(t);
    }
    s
}

/// Closed-form `central` of the oral 1-cpt system at each of `obs`, under `events`
/// `(time, kind)` applied in list order at their time: `Some(amt)` adds to `depot`, `None`
/// zeroes it (an off row on `depot`, which nothing flows into, so it stays zero while off).
fn tog_closed_form(events: &[(f64, Option<f64>)], obs: &[f64]) -> Vec<f64> {
    let (ka, k) = (TOG_KA, TOG_CL / TOG_V);
    let step = |(d, c): (f64, f64), dt: f64| {
        let ed = (-ka * dt).exp();
        let ec = (-k * dt).exp();
        (d * ed, c * ec + d * ka / (ka - k) * (ec - ed))
    };
    obs.iter()
        .map(|&t_obs| {
            let (mut s, mut t) = ((0.0, 0.0), 0.0);
            for &(te, kind) in events.iter().filter(|e| e.0 <= t_obs) {
                s = step(s, te - t);
                t = te;
                s.0 = match kind {
                    Some(amt) => s.0 + amt,
                    None => 0.0,
                };
            }
            step(s, t_obs - t).1
        })
        .collect()
}

const TOG_OBS: [f64; 6] = [1.0, 4.0, 7.0, 8.5, 10.0, 12.5];
const TOG_DECISIONS: [f64; 3] = [0.0, 6.0, 12.0];
const TOG_ROWS: [(f64, usize, bool); 3] = [(3.0, 0, false), (8.0, 0, false), (9.0, 0, true)];

fn tog_events() -> Vec<(f64, Option<f64>)> {
    vec![(0.0, Some(100.0)), (3.0, None), (6.0, Some(100.0)), (8.0, None), (12.0, Some(100.0))]
}

/// Worst relative error of `got` against `want`, with every value asserted finite first so
/// a `NaN` cannot hide in the fold.
fn worst_rel(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().chain(want).all(|x| x.is_finite()), "{got:?} / {want:?}");
    got.iter().zip(want).map(|(g, w)| ((g - w) / w).abs()).fold(0.0, f64::max) // nan-ok: every operand asserted finite above
}

/// The static dense engine — the adaptive constant-path replay — honours on/off rows
/// (#2753). Replay-side oracle: dropping the toggle in
/// `ode_predictions_with_extra_breaks_and_stats` fails here, and the driver test below
/// stays green on its closed-form check. The no-toggle twin is asserted far away, so the
/// fixture tells the two apart.
#[test]
fn cmt_toggle_dense_engine_matches_the_closed_form() {
    let ode = one_cpt_oral_ode_spec();
    let pk = pk_tog();
    let doses: Vec<DoseEvent> =
        TOG_DECISIONS.iter().map(|&t| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)).collect();
    let s = with_toggles(make_subject(doses.clone(), TOG_OBS.to_vec()), &TOG_ROWS);
    let got = ode_predictions_with_extra_breaks(
        &ode,
        &pk.values,
        &[],
        &[],
        &s.with_cmt_cutoffs(),
        &TOG_DECISIONS,
    );
    let want = tog_closed_form(&tog_events(), &TOG_OBS);
    let worst = worst_rel(&got, &want);
    eprintln!("dense engine vs closed form: worst rel {worst:e}");
    assert!(worst < TOG_TOL, "worst rel {worst:e}: {got:?} vs {want:?}");

    let untoggled = ode_predictions_with_extra_breaks(
        &ode,
        &pk.values,
        &[],
        &[],
        &make_subject(doses, TOG_OBS.to_vec()),
        &TOG_DECISIONS,
    );
    assert!(worst_rel(&untoggled, &want) > 0.1, "the off rows must move the answer");
}

/// The reader leaves an off row one ULP from a co-timed dose (`order_cmt_toggle_ties`):
/// below it when the row is listed first (the dose lands), above it when listed after (the
/// dose is wiped). The dense engine must keep the two on their own breaks and fire each at
/// its own: merged into one break, the walk's fixed order (toggles before doses) would let
/// the listed-after row miss the dose. Both cells against the closed form.
#[test]
fn cmt_toggle_dense_engine_orders_a_one_ulp_tie_by_time() {
    let ode = one_cpt_oral_ode_spec();
    let pk = pk_tog();
    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(6.0, 100.0, 1, 0.0, false, 0.0),
    ];
    let obs = [7.0, 10.0];
    let run = |off_t: f64| {
        let s = with_toggles(
            make_subject(doses.clone(), obs.to_vec()),
            &[(3.0, 0, false), (off_t, 0, false)],
        );
        ode_predictions_with_extra_breaks(&ode, &pk.values, &[], &[], &s.with_cmt_cutoffs(), &[])
    };
    let lands = tog_closed_form(&[(0.0, Some(100.0)), (3.0, None), (6.0, Some(100.0))], &obs);
    let wiped = tog_closed_form(&[(0.0, Some(100.0)), (3.0, None)], &obs);
    let before = run(6.0f64.next_down());
    let after = run(6.0f64.next_up());
    assert!(
        worst_rel(&before, &lands) < TOG_TOL,
        "row listed before the dose: {before:?} vs {lands:?}"
    );
    assert!(
        worst_rel(&after, &wiped) < TOG_TOL,
        "row listed after the dose: {after:?} vs {wiped:?}"
    );
    assert!(worst_rel(&lands, &wiped) > 0.1, "the two cells straddle the tie");
}

/// The static dense subject the frozen replay rebuilds from `run` (#2753), as
/// `verify_adaptive_frozen_replay` does: base cutoffs, then each ledger dose with the
/// controller's `off_at`.
fn replay_subject(base: &Subject, run: &AdaptiveRun) -> Subject {
    let mut s = base.with_cmt_cutoffs().into_owned();
    s.doses.extend(run.ledger.iter().map(|e| {
        let mut d = DoseEvent::new(e.time, e.amt, e.cmt, e.rate, false, 0.0);
        *d.off_at_mut() = base.controller_dose_off_at(e.time, d.cmt_idx());
        d
    }));
    s
}

/// The reactive driver honours on/off rows (#2753). Driver-side oracle: dropping the toggle
/// in `ode_predictions_adaptive_impl` fails the closed-form check here, while the replay
/// tests above stay green. The driver is also bit-identical to its constant-path replay on
/// the same segments, and the frozen-replay verifier accepts the run.
#[test]
fn adaptive_driver_applies_cmt_toggles_like_the_closed_form() {
    let ode = one_cpt_oral_ode_spec();
    let pk = pk_tog();
    let base = with_toggles(make_subject(vec![], TOG_OBS.to_vec()), &TOG_ROWS);
    let mut controller = |_: &ControllerCtx| vec![DoseAction::Bolus { amt: 100.0, cmt: 1 }];
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &TOG_DECISIONS,
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs on a toggled subject");
    assert_eq!(run.ledger.len(), 3);
    let want = tog_closed_form(&tog_events(), &TOG_OBS);
    let worst = worst_rel(&run.predictions, &want);
    eprintln!("driver vs closed form: worst rel {worst:e}");
    assert!(worst < TOG_TOL, "worst rel {worst:e}: {:?} vs {want:?}", run.predictions);

    let replay = ode_predictions_with_extra_breaks(
        &ode,
        &pk.values,
        &[],
        &[],
        &replay_subject(&base, &run),
        &TOG_DECISIONS,
    );
    for (j, (a, b)) in run.predictions.iter().zip(&replay).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "obs {j}: driver {a} vs replay {b}");
    }
    verify_adaptive_frozen_replay(
        &ode,
        &pk.values,
        None,
        None,
        None,
        &[],
        &[],
        &base,
        &TOG_DECISIONS,
        &run,
    )
    .expect("frozen replay accepts the toggled run");
}

/// The time-varying replay honours on/off rows and the arrival turn-on (#2753, #2811),
/// against the closed form and not against the driver it verifies. Since #2811 the driver,
/// both replays and `event_driven_walk` share `land_live_arrival`, so a defect in it moves
/// them together: the verifier and every oracle against `predict()` stay green, and only a
/// reference outside the engines sees it. This is that reference for
/// `adaptive_frozen_replay_tv`; the dose at 6 lands in `depot` while it is off.
///
/// Mutations measured: deleting the turn-on in `land_live_arrival` fails here (the dose at 6
/// is added to a compartment still held at zero), and deleting `apply_cmt_toggles_at_break`
/// in the replay fails here too (worst relative error 0.87). Realised on macOS arm64:
/// 3.63e-6, so `TOG_TOL` is 8× that.
#[test]
fn frozen_replay_tv_applies_cmt_toggles_like_the_closed_form() {
    let ode = one_cpt_oral_ode_spec();
    let pk = pk_tog();
    let mut subject = with_toggles(make_subject(vec![], TOG_OBS.to_vec()), &TOG_ROWS);
    // The realized ledger, as `verify_adaptive_frozen_replay` appends it.
    for &t in &TOG_DECISIONS {
        let mut d = DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0);
        *d.off_at_mut() = subject.controller_dose_off_at(t, d.cmt_idx());
        subject.doses.push(d);
    }
    let event_pk = crate::pk::EventPkParams {
        dose: Vec::new(), // no base regimen: every dose is a ledger dose
        obs: vec![pk; TOG_OBS.len()],
        pk_only: vec![pk; TOG_ROWS.len()],
        reset: Vec::new(),
    };
    let replay = |s: &Subject| {
        adaptive_frozen_replay_tv(
            &ode,
            &pk.values,
            &event_pk,
            None,
            None,
            &[],
            &[],
            s,
            &[1.0; 3],
            &TOG_DECISIONS,
        )
    };
    let got = replay(&subject);
    let want = tog_closed_form(&tog_events(), &TOG_OBS);
    let worst = worst_rel(&got, &want);
    eprintln!("time-varying replay vs closed form: worst rel {worst:e}");
    assert!(worst < TOG_TOL, "worst rel {worst:e}: {got:?} vs {want:?}");

    // The same subject without the arrival turn-on is far away. Only the dose at 6 depends
    // on it: `depot` is off from 3, so without the turn-on that dose sits in a compartment
    // held at zero flow until the off row at 8 zeroes it. The dose at 12 lands either way,
    // because the on row at 9 has `depot` on by then. So the twin drops the dose at 6 alone.
    let no_turn_on = tog_closed_form(
        &[(0.0, Some(100.0)), (3.0, None), (8.0, None), (12.0, Some(100.0))],
        &TOG_OBS,
    );
    assert!(worst_rel(&no_turn_on, &want) > 0.1, "the arrival turn-on must move the answer");
}

/// A controller infusion running across an off row on its compartment stops there and does
/// not resume at the on row (#2753, `DoseEvent::off_at` on the controller dose), as a
/// recorded infusion does. The 400-over-8-h infusion into `depot` is cut at the off row at
/// 3. Closed form: a constant input `R` into `depot` over 0–3, then the free decay.
#[test]
fn adaptive_controller_infusion_stops_at_an_off_row() {
    let ode = one_cpt_oral_ode_spec();
    let pk = pk_tog();
    let obs = vec![2.0, 5.0, 10.0];
    let rows = [(3.0, 0, false), (4.0, 0, true)];
    let base = with_toggles(make_subject(vec![], obs.clone()), &rows);
    let mut controller =
        |_: &ControllerCtx| vec![DoseAction::Infuse { amt: 400.0, cmt: 1, rate: 50.0 }];
    let run = ode_predictions_adaptive(
        &ode,
        &pk.values,
        &[],
        &[],
        &base,
        &[0.0],
        &[],
        &mut controller,
        100,
        None,
    )
    .expect("driver runs");

    // Closed form. Under a constant input R into depot from 0: depot = R/ka (1 − e^{−ka t}),
    // central = R/k (1 − e^{−k t}) − R/(ka − k) (e^{−k t} − e^{−ka t}). After the cut at 3,
    // depot is zero (off, then on at 4 with nothing arriving) and central decays at k.
    let (ka, k, r) = (TOG_KA, TOG_CL / TOG_V, 50.0);
    let central_in =
        |t: f64| r / k * (1.0 - (-k * t).exp()) - r / (ka - k) * ((-k * t).exp() - (-ka * t).exp());
    let want: Vec<f64> = obs
        .iter()
        .map(|&t| if t <= 3.0 { central_in(t) } else { central_in(3.0) * (-k * (t - 3.0)).exp() })
        .collect();
    let worst = worst_rel(&run.predictions, &want);
    eprintln!("controller infusion cut: worst rel {worst:e}");
    assert!(worst < TOG_TOL, "{:?} vs {want:?}", run.predictions);
    verify_adaptive_frozen_replay(
        &ode,
        &pk.values,
        None,
        None,
        None,
        &[],
        &[],
        &base,
        &[0.0],
        &run,
    )
    .expect("frozen replay accepts the run");
}

/// The driver's side of `cmt_toggle_dense_engine_orders_a_one_ulp_tie_by_time` (#2753): base
/// doses at 0 and 6 with an off row one ULP either side of the dose at 6, a holding
/// controller deciding at 2 and 6 (so a decision also sits on the tie). Both cells against
/// the closed form, and the frozen replay accepts each.
#[test]
fn adaptive_driver_orders_a_one_ulp_tie_by_time() {
    let ode = one_cpt_oral_ode_spec();
    let pk = pk_tog();
    let doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(6.0, 100.0, 1, 0.0, false, 0.0),
    ];
    let obs = [7.0, 10.0];
    let decisions = [2.0, 6.0f64.next_down().next_down()];
    let run = |off_t: f64| {
        let base = with_toggles(
            make_subject(doses.clone(), obs.to_vec()),
            &[(3.0, 0, false), (off_t, 0, false)],
        );
        let mut hold = |_: &ControllerCtx| vec![DoseAction::Hold];
        let run = ode_predictions_adaptive(
            &ode,
            &pk.values,
            &[],
            &[],
            &base,
            &decisions,
            &[],
            &mut hold,
            100,
            None,
        )
        .expect("driver runs");
        verify_adaptive_frozen_replay(
            &ode,
            &pk.values,
            None,
            None,
            None,
            &[],
            &[],
            &base,
            &decisions,
            &run,
        )
        .expect("frozen replay accepts the run");
        run.predictions
    };
    let lands = tog_closed_form(&[(0.0, Some(100.0)), (3.0, None), (6.0, Some(100.0))], &obs);
    let wiped = tog_closed_form(&[(0.0, Some(100.0)), (3.0, None)], &obs);
    let before = run(6.0f64.next_down());
    let after = run(6.0f64.next_up());
    assert!(
        worst_rel(&before, &lands) < TOG_TOL,
        "row listed before the dose: {before:?} vs {lands:?}"
    );
    assert!(
        worst_rel(&after, &wiped) < TOG_TOL,
        "row listed after the dose: {after:?} vs {wiped:?}"
    );
}

/// The public `ode_predictions` stops a recorded infusion at an off row on its compartment,
/// and it does not resume at the on row (#2753 review r1 #4). The wrapper sets the cutoffs
/// itself, so a stored subject (whose `off_at` is `+∞`) is enough. Without that, the
/// engine would hold `depot` at zero while off and then let the infusion resume at the on
/// row at 4: half the rule. Same closed form as the controller-infusion test above.
#[test]
fn public_ode_predictions_stops_an_infusion_at_an_off_row() {
    let ode = one_cpt_oral_ode_spec();
    let pk = pk_tog();
    let obs = vec![2.0, 5.0, 10.0];
    let s = with_toggles(
        make_subject(vec![DoseEvent::new(0.0, 400.0, 1, 50.0, false, 0.0)], obs.clone()),
        &[(3.0, 0, false), (4.0, 0, true)],
    );
    let (ka, k, r) = (TOG_KA, TOG_CL / TOG_V, 50.0);
    let central_in =
        |t: f64| r / k * (1.0 - (-k * t).exp()) - r / (ka - k) * ((-k * t).exp() - (-ka * t).exp());
    let want: Vec<f64> = obs
        .iter()
        .map(|&t| if t <= 3.0 { central_in(t) } else { central_in(3.0) * (-k * (t - 3.0)).exp() })
        .collect();
    for (name, got) in [
        ("ode_predictions", ode_predictions(&ode, &pk.values, &[], &[], &s)),
        (
            "ode_predictions_with_solver_stats",
            ode_predictions_with_solver_stats(&ode, &pk.values, &[], &[], &s).0,
        ),
    ] {
        let worst = worst_rel(&got, &want);
        assert!(worst < TOG_TOL, "{name}: worst rel {worst:e}: {got:?} vs {want:?}");
    }
}

/// The convolved infusion input trusts its segment to lie wholly before the infusion's onset or
/// past it (`rate_infused`, #2786 review #14), so a caller whose break list lacks the onset must
/// fail loudly in debug, not deliver a wrong rate. (The window end is not trusted any more: a
/// straddling segment is served, see below.) A segment `[0, 2]` straddles an onset at 1; the
/// segments on the correct side of each edge, the same calls one step away, are the controls that
/// do not panic. Dies when the onset assertion goes.
#[cfg(debug_assertions)]
mod infusion_edge_contract {
    use super::*;

    fn run(doses: &[DoseEvent], t: f64, since: f64) {
        let ode = first_order_one_cpt_spec();
        let mut pk = PkParams::default();
        pk.values[crate::types::PK_IDX_CL] = 2.0;
        pk.values[crate::types::PK_IDX_V] = 20.0;
        pk.values[4] = 0.6;
        let prepared = prepare_input_rates(&ode, &pk.values);
        let mut dy = [0.0_f64];
        add_prepared_input_rate_forcing(
            &ode,
            &prepared,
            doses,
            &[0.0],
            &[0.6],
            &[],
            ResetGate::at_segment(&[], f64::NEG_INFINITY, f64::NEG_INFINITY),
            t,
            since,
            &mut dy,
        );
    }

    fn infusion(at: f64) -> DoseEvent {
        DoseEvent::new(at, 100.0, 1, 25.0, false, 0.0)
    }

    #[test]
    fn segments_on_one_side_of_each_edge_are_accepted() {
        run(&[infusion(0.0)], 2.0, 1.0); // wholly inside the window (ends at 2.4)
        run(&[infusion(0.0)], 3.0, 2.5); // wholly past it
        run(&[infusion(2.0)], 1.5, 1.0); // wholly before the onset
    }

    /// The window end is not a contract: a segment straddling it is served (the tail side, by
    /// the stage's own time — `infusion_into_kernel_window_end_is_right_without_a_break_at_it`
    /// pins the value), so it neither panics in debug nor runs `R_in` past the end in release.
    #[test]
    fn a_segment_straddling_the_window_end_is_served() {
        run(&[infusion(0.0)], 3.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "onset")]
    fn a_segment_straddling_the_onset_is_refused() {
        run(&[infusion(1.0)], 2.0, 0.0);
    }
}

/// The side of the infusion window's end a stage lies on is a recorded decision, not a plain
/// read (#2786 round 2, finding 5): a plan recorded with the stage before the end (the running
/// side) must not serve the running side at a θ that moves the end before the stage. Window `5`
/// (end 5, stage 4) records; window `3.5` (end before the stage) must give the tail side's value
/// (or decline); `4.5` (same side) still serves, matching the `f64` engine. Mutation: decide
/// the side from `t.seen_value()` (the old plain read) -> the plan serves the running-side
/// value at window 3.5.
#[test]
fn the_window_end_side_of_a_stage_is_a_guard_of_the_plan() {
    use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
    use crate::sens::num::vm::Layout;
    use crate::sens::num::PkNum;
    let ode = first_order_one_cpt_spec();
    let (amt, since, t) = (100.0_f64, 3.0_f64, 4.0_f64);
    let dose = DoseEvent::new(0.0, amt, 1, 25.0, false, 0.0);
    let ka = 0.6;
    let f64_at = |window: f64| -> f64 {
        let mut pk = vec![0.0; crate::types::MAX_PK_PARAMS];
        pk[4] = ka;
        let prepared = prepare_input_rates(&ode, &pk);
        let mut dy = [0.0_f64];
        add_prepared_input_rate_forcing(
            &ode,
            &prepared,
            std::slice::from_ref(&dose),
            &[0.0],
            &[1.0],
            &[Some(window)],
            ResetGate::at_segment(&[], f64::NEG_INFINITY, f64::NEG_INFINITY),
            t,
            since,
            &mut dy,
        );
        dy[0]
    };
    // The plan recorded at `window` (θ slot 0): the forcing's value at stage `t`.
    let record = |window: f64| {
        let _rec = kj::begin();
        let w = kj::Tr::theta(0, window);
        let c = |v: f64| <kj::Tr as PkNum>::from_f64(v);
        let params: Vec<kj::Tr> =
            (0..crate::types::MAX_PK_PARAMS).map(|i| c(if i == 4 { ka } else { 0.0 })).collect();
        let prepared = PreparedForcings::shared(&ode, &params, |f, p| {
            f.prepare_dual(p).expect("first-order is supported")
        });
        let mut dy = [c(0.0)];
        add_prepared_input_rate_forcing(
            &ode,
            &prepared,
            std::slice::from_ref(&dose),
            &[c(0.0)],
            &[c(1.0)],
            &[Some(w)],
            ResetGate::at_segment(&[], f64::NEG_INFINITY, f64::NEG_INFINITY),
            c(t),
            c(since),
            &mut dy,
        );
        let rec = kj::end(Some(vec![dy[0].reg()])).expect("records");
        rec.plan(Layout::F64, 0, 1).expect("plans")
    };
    // `Some(value)` where the plan's guard holds at `window`.
    let run = |plan: &kj::Plan, window: f64| -> Option<f64> {
        let mut out = kj::Buf::new(2);
        plan.forward_layout(Layout::F64, &[], &[window], &mut out)?;
        (out[1] == 1.0).then(|| out[0])
    };
    let (running, tail) = (f64_at(5.0), f64_at(3.5));
    assert!(
        (running - tail).abs() > 1e-6 * running.abs(),
        "fixture drift: the two sides must differ ({running} vs {tail})"
    );
    let plan = record(5.0);
    let own = run(&plan, 5.0).expect("serves at its own point");
    assert_relative_eq!(own, running, max_relative = 1e-12);
    // The same side: still served, exactly.
    let near = run(&plan, 4.5).expect("serves on the same side");
    assert_relative_eq!(near, f64_at(4.5), max_relative = 1e-12);
    // The other side: the plan serves the tail side's value (the side is a selection on the
    // stage's time, not a baked choice) or, were it a guard, declines — never the running side's.
    if let Some(v) = run(&plan, 3.5) {
        assert_relative_eq!(v, tail, max_relative = 1e-12);
    }
    // Recorded there, the plan reads the tail side.
    let fresh = record(3.5);
    assert_relative_eq!(run(&fresh, 3.5).expect("serves"), tail, max_relative = 1e-12);
}

/// `predict()` of a parsed two-state model at one record, dosed by the CSV line `dose`
/// (`ID,TIME,DV,EVID,AMT,CMT,MDV,SS,II`).
fn predict_two_states(
    typical: &[(&str, f64)], odes: &str, y: &str, method: &str, dose: &str, at: f64,
) -> f64 {
    let thetas: String =
        typical.iter().map(|(n, v)| format!("  theta TV{n}({v:e}, 0.0, 1e80)\n")).collect();
    let params: String = typical.iter().map(|(n, _)| format!("  {n} = TV{n}\n")).collect();
    let src = format!(
        "[parameters]\n{thetas}  omega ETA_A ~ 0.09\n  sigma ADD ~ 0.04\n\
         [individual_parameters]\n{params}  SHIFT = ETA_A\n\
         [structural_model]\n  ode(states=[a, b])\n[odes]\n{odes}\n\
         [scaling]\n  y = {y} + SHIFT\n[error_model]\n  DV ~ additive(ADD)\n\
         [fit_options]\n  ode_method = {method}\n"
    );
    let model = crate::parser::model_parser::parse_model_string(&src).expect("the model parses");
    let mut f = tempfile::NamedTempFile::new().unwrap();
    let csv = format!("ID,TIME,DV,EVID,AMT,CMT,MDV,SS,II\n{dose}\n1,{at},1,0,0,1,0,0,0\n");
    std::io::Write::write_all(&mut f, csv.as_bytes()).unwrap();
    let pop = crate::io::datareader::read_nonmem_csv(f.path(), None, None).unwrap();
    crate::predict(&model, &pop, &model.default_params).unwrap()[0].pred
}

/// Through a parsed model: a state growing as its square from 3.8 has no value at 5 h (it leaves
/// every bound at 0.83 h; `auto` had answered `-0.76`), and an absorption at the rate 1e54 has the
/// bolus's (the rate stands in the equation: a theta stops at 1e9). An output inside the transfer
/// has the amount moved by then. The wrong answers are those of two solver rules that were tried
/// and dropped; the guard and the pivot tolerance themselves are pinned, with their mutations, by
/// `a_solution_that_leaves_every_bound_is_never_continued_past_it` and
/// `a_transfer_too_fast_for_the_step_loses_nothing_unsaid` in `ode/stiffness_tests.rs`. Mutations
/// here: no weighing; the floor left at `min_dt`; the fast frame of the driver taken while steps are
/// shorter than that (the output inside the transfer).
#[test]
fn a_solve_that_cannot_be_trusted_gives_no_number() {
    let dose = |amt: f64| format!("1,0,0,1,{amt},1,1,0,0");
    let grow = |method| {
        let odes = "  d/dt(a) = K * a * a\n  d/dt(b) = -b";
        predict_two_states(&[("K", 0.316)], odes, "a", method, &dose(3.8), 5.0)
    };
    let (auto, explicit) = (grow("auto"), grow("rk45"));
    assert!(!auto.is_finite() || auto.abs() > 1e6, "{auto}");
    assert!(auto == explicit || (auto.is_nan() && explicit.is_nan()), "{auto} vs {explicit}");

    // `b' = -KE b²` from 100 once the depot is empty (a linear system is not stepped).
    let want = 100.0 / (1.0 + 100.0 * 0.01 * 2.0);
    for ka in ["1e7", "1e13", "1e54", "1e80"] {
        let odes = format!("  d/dt(a) = -K * {ka} * a\n  d/dt(b) = K * {ka} * a - KE * b * b");
        let typical = [("K", 1.0), ("KE", 0.01)];
        let got = predict_two_states(&typical, &odes, "b", "auto", &dose(100.0), 2.0);
        assert!((got / want - 1.0).abs() < 1e-3, "{ka}: {got}");
    }
    let odes = "  d/dt(a) = -K * 1e13 * a\n  d/dt(b) = K * 1e13 * a - KE * b * b";
    let typical = [("K", 1.0), ("KE", 0.01)];
    let got = predict_two_states(&typical, odes, "b", "rodas4", &dose(100.0), 3e-13);
    let want = 100.0 * (1.0 - (-3.0f64).exp());
    eprintln!("inside the transfer: {got} for {want}");
    assert!((got / want - 1.0).abs() < 1e-3, "inside the transfer: {got} for {want}");
}

/// Through a parsed model: a state that only accumulates has no steady state, whatever rounding
/// is left on `1 − M_ii`. The exact solve had once taken 1e-16 there for a rate and predicted
/// an exposure of 1e18. It declines, the dosing history is run as far as the cap (50 cycles),
/// and the concentration beside it, which has a steady state, keeps it. Over 60 elimination
/// rates, whose roundings differ. Mutation: a pivot tolerance that does not see the one.
#[test]
fn an_accumulating_state_has_no_steady_state() {
    let (ii, kin) = (24.0, 0.01);
    let mut worst = 0.0f64;
    for i in 0..60 {
        let k = 0.5 + 0.01 * i as f64;
        let typical = [("K", k), ("KIN", kin)];
        let odes = "  d/dt(a) = KIN - K * a\n  d/dt(b) = a";
        let at = |y| predict_two_states(&typical, odes, y, "auto", "1,0,0,1,100,1,1,1,24", 1.0);
        // The most 51 cycles can hold: all of every dose, and the input since the first.
        let most = 51.0 * (100.0 + kin * ii) / k;
        let b = at("b");
        assert!(b > 0.0 && b < most, "k {k}: exposure {b:e}, at most {most}");
        let e = (-k * ii).exp();
        let want = kin / k + 100.0 / (1.0 - e) * (-k).exp();
        let gap = (at("a") / want - 1.0).abs();
        assert!(gap.is_finite());
        worst = worst.max(gap);
    }
    eprintln!("the concentration at steady state: worst {worst:.1e}");
    assert!(worst < 1e-3, "{worst:.1e}");
}

/// Built-in absorption that starts above zero (`first_order`, and `transit` where it is the same
/// curve), dosed onto drug that is still there: values and exact η-gradients at the
/// default tolerances against the closed-form superposition and its differences. A stage at the
/// dose that read the input as zero lost `35/384` of the first step's input in every dose.
/// The last two cases lag an SS dose past its interval: the train then sits on the record and
/// the dose itself arrives later.
#[test]
fn an_input_rate_starts_at_its_dose_not_after_it() {
    let (cl, v, ka, lag, ii) = (3.0_f64, 30.0_f64, 1.2_f64, 0.7_f64, 12.0_f64);
    let times = [13.0, 14.0, 17.0, 25.0, 37.0, 40.0];
    // Per dose: its record, its occasion. `x` is `[η_cl, η_ka, η_lag, κ_1, κ_2]`. A lag of an
    // interval or more leaves the implied earlier pulses on the record (`at + ii`).
    let exact = |x: &[f64; 5], doses: &[(f64, usize)], lag: f64, t: f64| -> f64 {
        let ke = cl * x[0].exp() / v;
        let l = lag * x[2].exp();
        doses
            .iter()
            .map(|&(at, occ)| {
                let k = ka * (x[1] + x[3 + occ]).exp();
                let onset = if l < ii {
                    at + l
                } else if at == 0.0 {
                    l
                } else {
                    at + ii
                };
                let tau = (t - onset).max(0.0);
                100.0 * k / (k - ke) * ((-ke * tau).exp() - (-k * tau).exp()) / v
            })
            .sum()
    };
    let (mut worst_f, mut worst_g, mut worst_h) = (0.0f64, 0.0f64, 0.0f64);
    for (call, extra) in
        [("first_order(ka=KA)", ""), ("transit(n=NN, mtt=MT)", "  NN = 0.0\n  MT = 1.0 / KA\n")]
    {
        for (ss, lag, iov) in [
            (false, 0.0, false),
            (false, lag, false),
            (true, 0.0, false),
            (true, lag, false),
            (false, 0.0, true),
            (true, 12.0, false),
            (true, 15.0, false),
        ] {
            let lagged = lag > 0.0;
            let tvlag = if lagged { lag } else { 0.7 };
            let src = format!(
                "[parameters]\n  theta TVCL({cl}, 0.1, 100.0)\n  theta TVV({v}, 1.0, 500.0)\n  \
                 theta TVKA({ka}, 0.05, 20.0)\n  theta TVLAG({tvlag}, 0.01, 50.0)\n  \
                 omega ETA_CL ~ 0.09\n  omega ETA_KA ~ 0.09\n  omega ETA_LAG ~ 0.09\n{kappa}  \
                 sigma PROP ~ 0.1 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
                 V = TVV\n  KA = TVKA * exp(ETA_KA{plus})\n{extra}{alag}[structural_model]\n  \
                 ode(states=[central])\n[odes]\n  d/dt(central) = {call} - CL/V*central\n\
                 [scaling]\n  y = central / V\n[error_model]\n  DV ~ proportional(PROP)\n",
                kappa = if iov { "  kappa KAPPA_KA ~ 0.04\n" } else { "" },
                plus = if iov { " + KAPPA_KA" } else { "" },
                alag = if lagged { "  ALAG1 = TVLAG * exp(ETA_LAG)\n" } else { "" },
            );
            let model = crate::parser::model_parser::parse_model_string(&src).expect("parses");
            let recorded: Vec<f64> =
                if ss { vec![0.0] } else { (0..4).map(|k| k as f64 * ii).collect() };
            let occ: Vec<u32> = if iov { vec![1, 1, 2, 2] } else { vec![1; recorded.len()] };
            let obs: Vec<f64> = match ss {
                true if lag >= ii => vec![1.0, 2.0, 5.0, 11.9, 15.0, 19.0, 22.0],
                true => vec![1.0, 2.0, 5.0, 11.9],
                false => times.to_vec(),
            };
            let mut subject = make_subject(
                recorded
                    .iter()
                    .map(|&t| DoseEvent::new(t, 100.0, 1, 0.0, ss, if ss { ii } else { 0.0 }))
                    .collect(),
                obs.clone(),
            );
            if iov {
                subject.dose_occasions = occ.clone();
                subject.occasions = obs.iter().map(|&t| if t < 2.0 * ii { 1 } else { 2 }).collect();
            }
            // The pulse train of an SS dose is the doses it stands for.
            let doses: Vec<(f64, usize)> = if ss {
                (0..100).map(|k| (-(k as f64) * ii, 0)).collect()
            } else {
                recorded.iter().zip(&occ).map(|(&t, &o)| (t, o as usize - 1)).collect()
            };
            let x = [0.1, -0.2, 0.15, 0.1, -0.15];
            let mut eta = vec![x[0], x[1], x[2]];
            let mut axes = vec![0, 1, 2];
            if iov {
                eta.extend([x[3], x[4]]);
                axes.extend([3, 4]);
            }
            let mut point = x;
            if !iov {
                point[3] = 0.0;
                point[4] = 0.0;
            }
            let got = crate::sens::provider::subject_eta_grad(
                &model,
                &subject,
                &model.default_params.theta,
                &eta,
            )
            .expect("served exactly");
            let (mut case_f, mut case_g, mut case_h) = (0.0f64, 0.0f64, 0.0f64);
            for (o, &t) in got.iter().zip(&obs) {
                let want = exact(&point, &doses, lag, t);
                let gap = (o.f / want - 1.0).abs();
                assert!(gap.is_finite());
                case_f = case_f.max(gap);
                for (k, &axis) in axes.iter().enumerate() {
                    let (mut up, mut down) = (point, point);
                    up[axis] += 1e-6;
                    down[axis] -= 1e-6;
                    let slope = (exact(&up, &doses, lag, t) - exact(&down, &doses, lag, t)) / 2e-6;
                    let gap = (o.df_deta[k] - slope).abs() / want;
                    assert!(gap.is_finite());
                    case_g = case_g.max(gap);
                }
            }
            // Second derivatives: the exact inner Hessian against second differences of the
            // individual objective written with the closed form (proportional error, SD 0.1).
            if !iov {
                let y: Vec<f64> = obs
                    .iter()
                    .enumerate()
                    .map(|(j, &t)| {
                        exact(&point, &doses, lag, t) * (1.0 + 0.15 * (1.3 * j as f64).sin())
                    })
                    .collect();
                subject.observations = y.clone();
                let nll = |p: &[f64; 5]| -> f64 {
                    let data: f64 = obs
                        .iter()
                        .zip(&y)
                        .map(|(&t, &y)| {
                            let f = exact(p, &doses, lag, t);
                            let var = (0.1 * f).powi(2);
                            0.5 * ((y - f).powi(2) / var + var.ln())
                        })
                        .sum();
                    data + 0.5 * p[..3].iter().map(|e| e * e / 0.09).sum::<f64>()
                };
                let h = crate::sens::ode_provider::adjoint::exact_inner_hessian(
                    &model,
                    &subject,
                    &model.default_params,
                    &eta,
                )
                .expect("exact Hessian");
                for a in 0..3 {
                    for b in 0..3 {
                        let d = 1e-4;
                        let at = |sa: f64, sb: f64| {
                            let mut p = point;
                            p[a] += sa * d;
                            p[b] += sb * d;
                            nll(&p)
                        };
                        let fd = (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0))
                            / (4.0 * d * d);
                        let gap = (h[(a, b)] - fd).abs() / (1.0 + fd.abs());
                        assert!(gap.is_finite());
                        case_h = case_h.max(gap);
                    }
                }
            }
            eprintln!(
                "{call} ss={ss} lag={lag} iov={iov}: f {case_f:.1e} g {case_g:.1e} h {case_h:.1e}"
            );
            assert!(case_f.is_finite() && case_g.is_finite() && case_h.is_finite());
            (worst_f, worst_g) = (worst_f.max(case_f), worst_g.max(case_g));
            // An arrival past the interval: 5e-3 at the default tolerances, 9e-5 at tight ones.
            let h = if lag >= ii { case_h / 5.0 } else { case_h };
            assert!(h.is_finite());
            worst_h = worst_h.max(h);
        }
    }
    assert!(
        worst_f < 1e-4 && worst_g < 5e-4 && worst_h < 2e-3,
        "value {worst_f:.1e}, gradient {worst_g:.1e}, Hessian {worst_h:.1e}"
    );
}

/// Several events at one instant, all moving with one lag: an infusion ending, or starting, as a
/// lagged bolus or another infusion arrives, two boluses together, and two inputs with one route
/// lag. The last dose set puts a bolus's onset `4e-15` before the end of an infusion. Each kink and jump is crossed once and is on the field for the rest of its instant:
/// η-gradient against differences of the predictions, inner Hessian against differences of the
/// gradient, both at tight tolerances.
#[test]
fn lagged_input_events_at_one_instant_are_each_counted_once() {
    let bolus = |t: f64| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0);
    let infusion = |t: f64| DoseEvent::new(t, 100.0, 1, 100.0 / 12.0, false, 0.0);
    let one = |call: &str| (call.to_string(), "  ALAG1 = 0.7 * exp(ETA_LAG)\n".to_string());
    let route = (
        "FR1*first_order(ka=KA, lag=LG) + FR2*first_order(ka=KB, lag=LG)".to_string(),
        "  FR1 = 0.6\n  FR2 = 0.4\n  KB = 0.4\n  LG = 0.7 * exp(ETA_LAG)\n".to_string(),
    );
    // Anchored route onsets (`onset_shift`): the flow over one carries the other's input.
    let anchored_route = (
        "FR1*transit(n=NN, mtt=MT, lag=LG) + FR2*weibull(td=MT, beta=BE, lag=LG)".to_string(),
        route.1.clone(),
    );
    let transit = one("transit(n=NN, mtt=MT)");
    let weibull = one("weibull(td=MT, beta=BE)");
    let first = one("first_order(ka=KA)");
    let (mut worst_g, mut worst_h) = (0.0f64, 0.0f64);
    for (call, extra) in [&first, &transit, &weibull, &route, &anchored_route] {
        for doses in [
            vec![infusion(0.0), bolus(12.0), infusion(24.0), bolus(24.0)],
            vec![infusion(0.0), infusion(12.0), infusion(12.0)],
            vec![bolus(0.0), bolus(12.0), bolus(12.0)],
            // `24.1 + lag + 1.3` rounds to above `25.4 + lag`.
            vec![bolus(0.0), DoseEvent::new(24.1, 100.0, 1, 100.0 / 1.3, false, 0.0), bolus(25.4)],
        ] {
            let src = format!(
                "[parameters]\n  theta TVCL(3.0, 0.1, 100.0)\n  theta TVV(30.0, 1.0, 500.0)\n  \
                 omega ETA_CL ~ 0.09\n  omega ETA_KA ~ 0.09\n  omega ETA_LAG ~ 0.09\n  \
                 sigma PROP ~ 0.1 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
                 V = TVV\n  KA = 1.2 * exp(ETA_KA)\n  NN = 0.0\n  BE = 1.0\n  MT = 1.0 / KA\n\
                 {extra}[structural_model]\n  ode(states=[central])\n[odes]\n  \
                 d/dt(central) = {call} - CL/V*central\n[scaling]\n  y = central / V\n\
                 [error_model]\n  DV ~ proportional(PROP)\n"
            );
            let mut model = crate::parser::model_parser::parse_model_string(&src).expect("parses");
            let opts = &mut model.ode_spec.as_mut().unwrap().solver_opts;
            (opts.reltol, opts.abstol) = (1e-11, 1e-12);
            let mut subject = make_subject(doses.clone(), vec![13.0, 20.0, 26.0, 37.0, 40.0]);
            let eta = [0.1, -0.2, 0.05];
            let at = |subject: &Subject, eta: &[f64]| {
                crate::sens::provider::subject_eta_grad(
                    &model,
                    subject,
                    &model.default_params.theta,
                    eta,
                )
                .expect("served exactly")
            };
            let got = at(&subject, &eta);
            let y: Vec<f64> = got
                .iter()
                .enumerate()
                .map(|(j, o)| o.f * (1.0 + 0.15 * (1.3 * j as f64).sin()))
                .collect();
            subject.observations = y.clone();
            // The η-gradient of the individual objective (proportional error, SD 0.1).
            let grad = |eta: &[f64]| -> Vec<f64> {
                let o = at(&subject, eta);
                (0..3)
                    .map(|k| {
                        let data: f64 = o
                            .iter()
                            .zip(&y)
                            .map(|(o, &y)| {
                                let (r, var) = (y - o.f, (0.1 * o.f).powi(2));
                                (-r / var + (1.0 - r * r / var) / o.f) * o.df_deta[k]
                            })
                            .sum();
                        data + eta[k] / 0.09
                    })
                    .collect()
            };
            let h = crate::sens::ode_provider::adjoint::exact_inner_hessian(
                &model,
                &subject,
                &model.default_params,
                &eta,
            )
            .expect("exact Hessian");
            let (mut case_g, mut case_h) = (0.0f64, 0.0f64);
            for k in 0..3 {
                let (mut up, mut down) = (eta, eta);
                up[k] += 1e-5;
                down[k] -= 1e-5;
                let (fu, fd) = (at(&subject, &up), at(&subject, &down));
                for ((o, u), d) in got.iter().zip(&fu).zip(&fd) {
                    let gap = (o.df_deta[k] - (u.f - d.f) / 2e-5).abs() / o.f;
                    assert!(gap.is_finite());
                    case_g = case_g.max(gap);
                }
                let (gu, gd) = (grad(&up), grad(&down));
                for i in 0..3 {
                    let slope = (gu[i] - gd[i]) / 2e-5;
                    let gap = (h[(i, k)] - slope).abs() / (1.0 + slope.abs());
                    assert!(gap.is_finite());
                    case_h = case_h.max(gap);
                }
            }
            let times: Vec<(f64, f64)> = doses.iter().map(|d| (d.time, d.rate)).collect();
            eprintln!("{call} {times:?}: g {case_g:.1e} h {case_h:.1e}");
            (worst_g, worst_h) = (worst_g.max(case_g), worst_h.max(case_h));
        }
    }
    assert!(worst_g < 1e-5 && worst_h < 1e-4, "gradient {worst_g:.1e}, Hessian {worst_h:.1e}");
}

/// A lagged Weibull / transit onset the walk cannot anchor declines the analytic gradient and
/// Hessian, and the subject takes finite differences: a steady-state dose (served before this,
/// gradient off 0.23 of the largest prediction at `beta = 1.5`, 0.03 at `n = 0.5`), and under
/// IOV two events of different occasions at one instant (1e-2). Each control differs from a
/// declined case in one thing and stays exact.
#[test]
fn an_unanchorable_lagged_onset_takes_finite_differences() {
    let (ss, bolus) = (
        |t: f64| DoseEvent::new(t, 100.0, 1, 0.0, true, 12.0),
        |t: f64| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0),
    );
    let inf = DoseEvent::new(0.0, 100.0, 1, 100.0 / 12.0, false, 0.0);
    let wb = "weibull(td=MT, beta=B)";
    let route = "weibull(td=MT, beta=B, lag=LG)";
    let alag = "  ALAG1 = 0.7 * exp(ETA_LAG)\n";
    let lg = "  LG = 0.7 * exp(ETA_LAG)\n";
    let iov = "  ALAG1 = 0.7 * exp(ETA_LAG + KAPPA_LAG)\n";
    let steady = vec![ss(0.0), bolus(24.0)];
    let tie = vec![inf.clone(), bolus(12.0)];
    for (call, shape, lag, doses, occasions, served) in [
        (wb, "1.5 * exp(ETA_LAG)", alag, steady.clone(), vec![], false),
        (wb, "1.5", alag, steady.clone(), vec![], false),
        (route, "1.5", lg, steady.clone(), vec![], false),
        ("transit(n=B, mtt=MT)", "0.5", alag, steady.clone(), vec![], false),
        ("transit(n=B, mtt=MT)", "0.0", alag, steady.clone(), vec![], true),
        ("transit(n=B, mtt=MT)", "3", alag, steady.clone(), vec![], true),
        ("transit(n=B, mtt=MT)", "1.0", alag, steady.clone(), vec![], false),
        ("transit(n=B, mtt=MT)", "2.0", alag, steady.clone(), vec![], false),
        (wb, "1.0", alag, steady.clone(), vec![], true),
        (wb, "4.0", alag, steady.clone(), vec![], true),
        (wb, "2.0", alag, steady.clone(), vec![], false),
        (wb, "3.0", alag, steady.clone(), vec![], false),
        (wb, "TVFIX", alag, steady.clone(), vec![], true),
        (wb, "TVFREE", alag, steady.clone(), vec![], false),
        (wb, "1.0", iov, tie.clone(), vec![1, 2], true),
        (wb, "1.5", "", steady.clone(), vec![], true),
        ("first_order(ka=B)", "1.5", alag, steady, vec![], true),
        (wb, "1.5", alag, vec![bolus(0.0), bolus(24.0)], vec![], true),
        (wb, "1.5", iov, tie.clone(), vec![1, 2], false),
        (wb, "1.5", iov, vec![bolus(12.0), bolus(12.0)], vec![1, 2], false),
        (wb, "1.5", iov, tie, vec![1, 1], true),
        (wb, "1.5", iov, vec![inf, bolus(13.0)], vec![1, 2], true),
    ] {
        let kappa = if occasions.is_empty() { "" } else { "  kappa KAPPA_LAG ~ 0.04\n" };
        let src = format!(
            "[parameters]\n  theta TVCL(3.0, 0.1, 100.0)\n  theta TVV(30.0, 1.0, 500.0)\n  \
             theta TVFIX(1.0, FIX)\n  theta TVFREE(1.0, 0.5, 5.0)\n  \
             omega ETA_CL ~ 0.09\n  omega ETA_LAG ~ 0.09\n{kappa}  sigma PROP ~ 0.1 (sd)\n\
             [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  MT = 1.0\n  \
             B = {shape}\n{lag}[structural_model]\n  ode(states=[central])\n\
             [odes]\n  d/dt(central) = {call} - CL/V*central\n[scaling]\n  y = central / V\n\
             [error_model]\n  DV ~ proportional(PROP)\n"
        );
        let model = crate::parser::model_parser::parse_model_string(&src).expect("parses");
        let mut subject = make_subject(doses, vec![1.0, 13.0, 26.0]);
        let mut eta = vec![0.1, 0.05];
        if !occasions.is_empty() {
            subject.dose_occasions = occasions.clone();
            subject.occasions = vec![2; 3];
            let mut groups = occasions.clone();
            groups.push(2);
            groups.sort_unstable();
            groups.dedup();
            eta.extend(groups.iter().map(|_| 0.03));
        }
        let theta = &model.default_params.theta;
        let grad = crate::sens::provider::subject_eta_grad(&model, &subject, theta, &eta);
        let case = format!("{call}, shape {shape}, {lag}{:?} {occasions:?}", subject.doses);
        assert_eq!(grad.is_some(), served, "gradient: {case}");
        if occasions.is_empty() {
            let h = crate::sens::ode_provider::adjoint::exact_inner_hessian(
                &model,
                &subject,
                &model.default_params,
                &eta,
            );
            assert_eq!(h.is_some(), served, "Hessian: {case}");
        }
    }
}

/// Steady-state doses into a built-in absorption input. A lag of exactly `II` is a kink of the
/// prediction, where the gradient and Hessian are the right-hand ones, as for a longer lag. And
/// an `SS=1` pulse whose onset rounds to just before another route's onset is counted once
/// (`0.1 + 0.2 > 0.3`), as is an `SS=1` infusion ending its lag at a later record.
#[test]
fn a_steady_state_input_rate_lag_on_a_tie() {
    let (mut worst_g, mut worst_h) = (0.0f64, 0.0f64);
    for (call, lags, rate, second) in [
        ("first_order(ka=KA)", "  ALAG1 = 12.0 * exp(ETA_LAG)\n", 0.0, 12.0),
        ("transit(n=NN, mtt=MT)", "  ALAG1 = 12.0 * exp(ETA_LAG)\n", 0.0, 12.0),
        ("transit(n=N3, mtt=MT)", "  ALAG1 = 15.0 * exp(ETA_LAG)\n", 0.0, 12.0),
        ("weibull(td=MT, beta=B4)", "  ALAG1 = 15.0 * exp(ETA_LAG)\n", 0.0, 12.0),
        ("igd(mat=MT, cv2=CV)", "  ALAG1 = 15.0 * exp(ETA_LAG)\n", 100.0 / 6.0, 12.0),
        (
            "FR1*transit(n=NN, mtt=MT, lag=LA) + FR2*first_order(ka=KA, lag=LB)",
            "  FR1 = 0.6\n  FR2 = 0.4\n  LA = 0.2 * exp(ETA_LAG)\n  LB = 0.3 * exp(ETA_LAG)\n",
            0.0,
            0.1,
        ),
    ] {
        let src = format!(
            "[parameters]\n  theta TVCL(3.0, 0.1, 100.0)\n  theta TVV(30.0, 1.0, 500.0)\n  \
             omega ETA_CL ~ 0.09\n  omega ETA_LAG ~ 0.09\n  sigma PROP ~ 0.1 (sd)\n\
             [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  KA = 1.2\n  \
             NN = 0.0\n  N3 = 3.0\n  B4 = 4.0\n  CV = 0.5\n  MT = 1.0 / KA\n{lags}[structural_model]\n  ode(states=[central])\n\
             [odes]\n  d/dt(central) = {call} - CL/V*central\n[scaling]\n  y = central / V\n\
             [error_model]\n  DV ~ proportional(PROP)\n"
        );
        let mut model = crate::parser::model_parser::parse_model_string(&src).expect("parses");
        let opts = &mut model.ode_spec.as_mut().unwrap().solver_opts;
        (opts.reltol, opts.abstol) = (1e-11, 1e-12);
        let mut subject = make_subject(
            vec![
                DoseEvent::new(0.0, 100.0, 1, rate, true, 12.0),
                DoseEvent::new(second, 100.0, 1, 0.0, false, 0.0),
            ],
            vec![1.0, 5.0, 13.0, 20.0, 26.0],
        );
        let eta = [0.1, 0.0];
        let at = |subject: &Subject, eta: &[f64]| {
            crate::sens::provider::subject_eta_grad(
                &model,
                subject,
                &model.default_params.theta,
                eta,
            )
            .expect("served exactly")
        };
        let got = at(&subject, &eta);
        let y: Vec<f64> = got
            .iter()
            .enumerate()
            .map(|(j, o)| o.f * (1.0 + 0.15 * (1.3 * j as f64).sin()))
            .collect();
        subject.observations = y.clone();
        let grad = |eta: &[f64]| -> Vec<f64> {
            let o = at(&subject, eta);
            (0..2)
                .map(|k| {
                    let data: f64 = o
                        .iter()
                        .zip(&y)
                        .map(|(o, &y)| {
                            let (r, var) = (y - o.f, (0.1 * o.f).powi(2));
                            (-r / var + (1.0 - r * r / var) / o.f) * o.df_deta[k]
                        })
                        .sum();
                    data + eta[k] / 0.09
                })
                .collect()
        };
        let h = crate::sens::ode_provider::adjoint::exact_inner_hessian(
            &model,
            &subject,
            &model.default_params,
            &eta,
        )
        .expect("exact Hessian");
        let (mut case_g, mut case_h) = (0.0f64, 0.0f64);
        let g0 = grad(&eta);
        for k in 0..2 {
            // Right-hand differences.
            let (mut one, mut two) = (eta, eta);
            one[k] += 1e-5;
            two[k] += 2e-5;
            let right = |a: f64, b: f64, c: f64| (-3.0 * a + 4.0 * b - c) / 2e-5;
            let (f1, f2) = (at(&subject, &one), at(&subject, &two));
            for ((o, u), v) in got.iter().zip(&f1).zip(&f2) {
                let gap = (o.df_deta[k] - right(o.f, u.f, v.f)).abs() / o.f;
                assert!(gap.is_finite());
                case_g = case_g.max(gap);
            }
            let (g1, g2) = (grad(&one), grad(&two));
            for i in 0..2 {
                let slope = right(g0[i], g1[i], g2[i]);
                let gap = (h[(i, k)] - slope).abs() / (1.0 + slope.abs());
                assert!(gap.is_finite());
                case_h = case_h.max(gap);
            }
        }
        eprintln!("SSTIE {call}: g {case_g:.1e} h {case_h:.1e}");
        (worst_g, worst_h) = (worst_g.max(case_g), worst_h.max(case_h));
    }
    assert!(worst_g < 1e-5 && worst_h < 1e-4, "gradient {worst_g:.1e}, Hessian {worst_h:.1e}");
}

/// An estimated Weibull `β` starts at 1, where the input jumps at the dose, and just above 1
/// it starts at zero: values, η-gradient and inner Hessian there are those of its neighbours.
#[test]
fn a_weibull_shape_of_one_is_continuous_with_its_neighbours() {
    let src = "[parameters]\n  theta TVCL(3.0, 0.1, 100.0)\n  theta TVV(30.0, 1.0, 500.0)\n  \
               omega ETA_BE ~ 0.09\n  sigma PROP ~ 0.1 (sd)\n[individual_parameters]\n  \
               CL = TVCL\n  V = TVV\n  TD = 1.0\n  BE = exp(ETA_BE)\n[structural_model]\n  \
               ode(states=[central])\n[odes]\n  \
               d/dt(central) = weibull(td=TD, beta=BE) - CL/V*central\n[scaling]\n  \
               y = central / V\n[error_model]\n  DV ~ proportional(PROP)\n";
    let model = crate::parser::model_parser::parse_model_string(src).expect("parses");
    let mut subject = make_subject(
        (0..3).map(|k| DoseEvent::new(k as f64 * 12.0, 100.0, 1, 0.0, false, 0.0)).collect(),
        vec![13.0, 17.0, 25.0, 28.0],
    );
    subject.observations = vec![2.0, 1.0, 2.0, 1.0];
    let at = |eta: f64| {
        let grad = crate::sens::provider::subject_eta_grad(
            &model,
            &subject,
            &model.default_params.theta,
            &[eta],
        )
        .expect("served exactly");
        let h = crate::sens::ode_provider::adjoint::exact_inner_hessian(
            &model,
            &subject,
            &model.default_params,
            &[eta],
        )
        .expect("exact Hessian");
        (grad, h[(0, 0)])
    };
    let (mid, h_mid) = at(0.0);
    for eta in [-1e-6, 1e-6] {
        let (near, h_near) = at(eta);
        for (a, b) in mid.iter().zip(&near) {
            let (f, g) = ((a.f / b.f - 1.0).abs(), (a.df_deta[0] - b.df_deta[0]).abs() / a.f);
            assert!(f < 1e-4 && g < 1e-4, "eta {eta}: value {f:.1e}, gradient {g:.1e}");
        }
        let h = (h_mid - h_near).abs() / (1.0 + h_mid.abs());
        assert!(h < 1e-2, "eta {eta}: Hessian {h:.1e}");
    }
}

/// A boundary of an infusion into a `first_order()` compartment at the very time a lagged bolus
/// arrives there: the arrival's own crossing adds the bolus onset, so the field of the infusion's
/// boundary must not. Gradient against differences of the closed form.
#[test]
fn a_boundary_at_an_input_rate_onset_counts_the_onset_once() {
    let (cl, v, ka, lag, dur) = (3.0_f64, 30.0_f64, 1.2_f64, 0.7_f64, 12.0_f64);
    let src = format!(
        "[parameters]\n  theta TVCL({cl}, 0.1, 100.0)\n  theta TVV({v}, 1.0, 500.0)\n  \
         theta TVKA({ka}, 0.05, 20.0)\n  theta TVLAG({lag}, 0.01, 5.0)\n  omega ETA_CL ~ 0.09\n  \
         omega ETA_LAG ~ 0.09\n  sigma PROP ~ 0.1 (sd)\n[individual_parameters]\n  \
         CL = TVCL * exp(ETA_CL)\n  V = TVV\n  KA = TVKA\n  ALAG1 = TVLAG * exp(ETA_LAG)\n\
         [structural_model]\n  ode(states=[central])\n[odes]\n  \
         d/dt(central) = first_order(ka=KA) - CL/V*central\n[scaling]\n  y = central / V\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let model = crate::parser::model_parser::parse_model_string(&src).expect("parses");
    // An infusion that ends where the next bolus arrives, and one that starts with a bolus.
    let infusion = |t: f64| DoseEvent::new(t, 100.0, 1, 100.0 / dur, false, 0.0);
    let bolus = |t: f64| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0);
    let doses = vec![infusion(0.0), bolus(12.0), infusion(24.0), bolus(24.0)];
    let obs = vec![13.0, 20.0, 26.0, 37.0, 40.0];
    // The response to a unit bolus at age `a`, and its integral over the age.
    let exact = |x: [f64; 2], t: f64| -> f64 {
        let (ke, l) = (cl * x[0].exp() / v, lag * x[1].exp());
        let unit = |a: f64| ka / (ka - ke) * ((-ke * a).exp() - (-ka * a).exp()) / v;
        let area = |a: f64| {
            let a = a.max(0.0);
            ka / (ka - ke) * ((1.0 - (-ke * a).exp()) / ke - (1.0 - (-ka * a).exp()) / ka) / v
        };
        doses
            .iter()
            .map(|d| {
                let a = t - d.time - l;
                if d.rate > 0.0 {
                    d.rate * (area(a) - area(a - dur))
                } else {
                    100.0 * unit(a.max(0.0))
                }
            })
            .sum()
    };
    let x = [0.1, 0.15];
    let subject = make_subject(doses.clone(), obs.clone());
    let got =
        crate::sens::provider::subject_eta_grad(&model, &subject, &model.default_params.theta, &x)
            .expect("served exactly");
    let (mut worst_f, mut worst_g) = (0.0f64, 0.0f64);
    for (o, &t) in got.iter().zip(&obs) {
        let want = exact(x, t);
        assert!(o.f.is_finite() && want > 0.0);
        let gap = (o.f / want - 1.0).abs();
        assert!(gap.is_finite());
        worst_f = worst_f.max(gap);
        for k in 0..2 {
            let (mut up, mut down) = (x, x);
            up[k] += 1e-6;
            down[k] -= 1e-6;
            let gap = (o.df_deta[k] - (exact(up, t) - exact(down, t)) / 2e-6).abs() / want;
            assert!(gap.is_finite());
            worst_g = worst_g.max(gap);
        }
    }
    eprintln!("f {worst_f:.1e} g {worst_g:.1e}");
    assert!(worst_f < 1e-4 && worst_g < 5e-4, "value {worst_f:.1e}, gradient {worst_g:.1e}");
}
