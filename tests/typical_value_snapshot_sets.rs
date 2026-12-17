//! #1235 — a data-level typical-value check must evaluate at the `$PK` snapshots the
//! **engine** reads that quantity at, not at one frozen `(baseline covariates, TIME = 0)`
//! snapshot per subject.
//!
//! Before this, `check_dose_attr_finiteness` and `check_absorption_dosing` both called
//! `(pk_param_fn)(θ, 0, &subject.covariates, 0.0)` once. **Both arguments were wrong**
//! relative to what the engine does, and they are wrong along two *independent* axes —
//! which is why every arm below is paired with the minimal edit it exists to kill:
//!
//! | arm | escapes the old check via | dies if the fix widens only … |
//! |---|---|---|
//! | A | a time-varying covariate that is benign at dose 1 and overflows at dose 2 | the `TIME` axis |
//! | B | a `TIME`-reading `$PK` on a subject with **no covariates at all** | the covariate axis, or a `has_tv_covariates()` gate |
//!
//! Arm A is also the de-dup mutation: both of its doses are `CMT=1`, and the *finite*
//! one comes first, so the original `seen: BTreeSet<usize>` per-compartment skip would
//! `continue` past the bad one and pass the widened check. Keep `seen` keyed on `cmt`
//! alone and arm A goes green.
//!
//! The false-positive control is the other half of the contract: the engine reads a lag
//! at `pk_at_dose[k]` **only**, so a lag that goes non-finite at an *observation*
//! snapshot is a value the engine never applies and must **not** be rejected.
//!
//! Until #1569 a built-in absorption parameter was the counter-example — rebuilt per
//! segment from the last event's snapshot, read at every record, and so rejected at an
//! observation too. Since #1569 every absorption parameter (kernel, pathway fraction,
//! route lag) is read at the dose record as well, so both checks read **one** snapshot
//! set, and the absorption arms below assert it from both sides: rejected at a dose,
//! not rejected — and predicting bit-identically to an in-domain control — anywhere else.

mod common;

use ferx_core::api::check_model_data;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::{DoseEvent, Population, RateMode, Subject};
use ferx_core::{predict, Diagnostic};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// models
// ---------------------------------------------------------------------------

/// Arm A: the depot lag is `TVLAG · exp(WT)`, finite for a small `WT` and `+inf` once
/// `WT` overflows the exponential. `exp` and `^` are the two DSL operations with no domain
/// guard (`/` by ~0 returns 0, `ln`/`sqrt` floor their argument), so this is one of the
/// two reachable routes to a non-finite attribute at typical values.
const TV_COV_LAG_MODEL: &str = r#"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVLAG(0.3, 0.0, 12.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.15 (sd)
[individual_parameters]
  CL    = TVCL * exp(ETA_CL)
  V     = TVV
  ALAG1 = TVLAG * exp(WT)
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = -CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// Arm B: the same lag driven by the `TIME` built-in, with **no covariate anywhere**.
/// `pk::subject_needs_per_event_pk` fires on `model_uses_time_builtin` alone, so the
/// engine resolves `$PK` per dose while the old check froze it at `TIME = 0`.
const TIME_LAG_MODEL: &str = r#"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVLAG(0.3, 0.0, 12.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.15 (sd)
[individual_parameters]
  CL    = TVCL * exp(ETA_CL)
  V     = TVV
  ALAG1 = TVLAG * exp(TIME)
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = -CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// A modeled infusion **duration** (`RATE=-2` → `D1`, #324) driven by the same
/// overflowing covariate. `D1` is a dose attribute the engine applies at the dose event,
/// read from the same per-dose snapshot as the lag
/// (`resolve_subject_doses_with`'s `pk_for_dose(k)`), and until #1235 nothing checked its
/// **value** — `check_modeled_dose_rates` validates only that the slot exists.
const MODELED_DURATION_MODEL: &str = r#"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVD(2.0, 0.01, 48.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.15 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  D1 = TVD * exp(WT)
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = -CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// The `RATE=-1` mirror: a modeled infusion **rate** `R1`.
const MODELED_RATE_MODEL: &str = r#"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVR(50.0, 0.01, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.15 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  R1 = TVR * exp(WT)
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = -CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// Transit absorption whose mean transit time is `TVMTT − WT`: in domain at `WT = 0`,
/// `≤ 0` once `WT` exceeds it. `WT` reaches nothing else, so a curve that moves with a
/// non-dose `WT` could only have read `MTT` there. Like a lag, the engine reads this
/// forcing at the **dose record** only (#1569).
const TV_COV_TRANSIT_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVKA(1.0, 0.05, 24.0)
  theta TVMTT(1.0, 0.05, 24.0)
  theta TVN(3.0, 0.1, 30.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  KA  = TVKA
  MTT = TVMTT - WT
  NTR = TVN
[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  d/dt(depot)   = transit(n=NTR, mtt=MTT) - KA*depot
  d/dt(central) = KA*depot/V - CL/V*central
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// Parallel dual first-order absorption whose fast-pathway fraction is `TVFR1 + WT`:
/// in `(0, 1]` at `WT = 0`, out of range once `WT` grows. The `E_ABSORPTION_FRACTION`
/// counterpart of the model above, on the same snapshot set.
const TV_COV_PARALLEL_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVFR1(0.6, 0.05, 0.95)
  theta TVKA1(1.5, 0.05, 24.0)
  theta TVKA2(0.3, 0.01, 24.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  FR1 = TVFR1 + WT
  FR2 = 1 - TVFR1
  KA1 = TVKA1
  KA2 = TVKA2
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = FR1*first_order(ka=KA1) + FR2*first_order(ka=KA2) - CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

// ---------------------------------------------------------------------------
// fixtures
// ---------------------------------------------------------------------------

fn wt(v: f64) -> HashMap<String, f64> {
    HashMap::from([("WT".to_string(), v)])
}

fn population(subject: Subject, covariate_names: &[&str]) -> Population {
    Population {
        covariate_names: covariate_names.iter().map(|s| s.to_string()).collect(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
        subjects: vec![subject],
    }
}

/// Two doses into the **same** compartment with per-dose `WT` snapshots, plus two
/// observations. `wt_baseline` is the subject-level fallback the *old* check read, so a
/// fixture can be benign there and bad at a later dose — which is the whole escape.
fn two_dose_tv_subject(wt_baseline: f64, wt_dose: [f64; 2], wt_obs: [f64; 2]) -> Subject {
    let mut s = common::subject(
        "1",
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(24.0, 100.0, 1, 0.0, false, 0.0),
        ],
        vec![1.0, 48.0],
        vec![0.0; 2],
        vec![1; 2],
    );
    s.covariates = wt(wt_baseline);
    s.dose_covariates = wt_dose.iter().map(|&v| wt(v)).collect();
    s.obs_covariates = wt_obs.iter().map(|&v| wt(v)).collect();
    s
}

fn codes(diags: &[Diagnostic]) -> Vec<&str> {
    diags.iter().map(|d| d.code.as_str()).collect()
}

fn find<'a>(diags: &'a [Diagnostic], code: &str) -> &'a Diagnostic {
    diags
        .iter()
        .find(|d| d.code == code)
        .unwrap_or_else(|| panic!("expected {code}, got {:?}", codes(diags)))
}

// ---------------------------------------------------------------------------
// arm A — the covariate axis (and the de-dup mutation)
// ---------------------------------------------------------------------------

/// A lag that is finite at dose 1 and `+inf` at dose 2 — same compartment, and the
/// *baseline* covariate the old check read is the benign one — must be rejected, naming
/// the record.
///
/// Kills three distinct minimal edits: widening only the `TIME` axis (the bad value is
/// reached by a covariate, at `TIME = 24`, and `exp(24)` is finite so the time axis
/// alone finds nothing); keeping the per-compartment `seen` de-dup (dose 1 claims
/// `cmt = 1` and dose 2 is skipped); and evaluating only the *first* dose snapshot.
#[test]
fn arm_a_a_covariate_that_overflows_at_a_later_dose_is_rejected() {
    let model = parse_full_model(TV_COV_LAG_MODEL).expect("the exp-lag model parses").model;
    // The fixture has to be live on both sides: benign where the old check looked,
    // non-finite where the engine actually reads it. Assert both, so this cannot pass
    // on a fixture that was never bad (or was bad everywhere).
    assert!((0.3f64 * 0.5f64.exp()).is_finite());
    assert!((0.3f64 * 1000.0f64.exp()).is_infinite());
    // `exp(TIME)` at the bad dose's own time is finite, so a time-only widening has
    // nothing to find here.
    assert!(24.0f64.exp().is_finite());

    let pop = population(two_dose_tv_subject(0.5, [0.5, 1000.0], [0.5, 0.5]), &["WT"]);
    let diags = check_model_data(&model, &pop);
    let hit = find(&diags, "E_DOSE_ATTR_NONFINITE");
    assert!(hit.message.contains("subject 1"), "must name the subject: {}", hit.message);
    assert!(hit.message.contains("lag time"), "must name the attribute: {}", hit.message);
    assert!(
        hit.message.contains("dose 2 at TIME=24"),
        "must name the record whose snapshot went bad — that is what tells the user \
         where to look: {}",
        hit.message
    );
}

// ---------------------------------------------------------------------------
// arm B — the time axis, with no covariates at all
// ---------------------------------------------------------------------------

/// The same rejection with **no covariate in the model or the data**: the lag reads the
/// `TIME` built-in and the second dose is late enough to overflow it.
///
/// Kills the covariate-only widening, and kills a gate spelled `has_tv_covariates()` —
/// this subject has neither `dose_covariates` nor `obs_covariates`, so that paraphrase
/// drops it to the frozen `TIME = 0` snapshot where `exp(0) = 1` is perfectly finite.
#[test]
fn arm_b_a_time_reading_lag_is_rejected_with_no_covariates_at_all() {
    let model = parse_full_model(TIME_LAG_MODEL).expect("the TIME-lag model parses").model;
    let mut s = common::subject(
        "1",
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(1000.0, 100.0, 1, 0.0, false, 0.0),
        ],
        vec![1.0, 1001.0],
        vec![0.0; 2],
        vec![1; 2],
    );
    s.covariates = HashMap::new();
    // The gate under test is `subject_needs_per_event_pk`, not `has_tv_covariates()`.
    // Assert the discriminator rather than trusting the constructor: if these ever go
    // non-empty the arm stops testing the `TIME` axis.
    assert!(s.dose_covariates.is_empty() && s.obs_covariates.is_empty());
    assert!(!s.has_tv_covariates(), "arm B must have no TV covariates");
    assert!((0.3f64 * 0.0f64.exp()).is_finite());
    assert!((0.3f64 * 1000.0f64.exp()).is_infinite());

    let pop = population(s, &[]);
    let diags = check_model_data(&model, &pop);
    let hit = find(&diags, "E_DOSE_ATTR_NONFINITE");
    assert!(hit.message.contains("dose 2 at TIME=1000"), "must name the record: {}", hit.message);
}

// ---------------------------------------------------------------------------
// the false-positive control — the other side of the contract
// ---------------------------------------------------------------------------

/// A lag that is finite at **every dose** and `+inf` at a later *observation* must
/// **not** be rejected, and the model must still predict finite values.
///
/// Without this the widening would pass its own arms by rejecting everything: the
/// engine resolves a lag from `pk_at_dose[k]` and nowhere else, so an observation
/// snapshot is a value it never applies. This is what pins the dose-only snapshot set for
/// the dose-attribute check — widen it to observations and this test is the one that dies.
#[test]
fn a_lag_non_finite_only_at_an_observation_is_not_rejected_and_still_predicts() {
    let model = parse_full_model(TV_COV_LAG_MODEL).expect("the exp-lag model parses").model;
    // Doses benign, second observation catastrophic.
    let pop = population(two_dose_tv_subject(0.5, [0.5, 0.5], [0.5, 1000.0]), &["WT"]);
    let diags = check_model_data(&model, &pop);
    assert!(
        !diags.iter().any(|d| d.code == "E_DOSE_ATTR_NONFINITE"),
        "a lag the engine never reads there must not be rejected, got {:?}",
        codes(&diags)
    );
    // And it is not merely un-rejected: it still works. If this ever returns NaN, the
    // premise above ("the engine reads a lag at dose snapshots only") is wrong and the
    // snapshot set is the thing to revisit.
    let preds: Vec<f64> =
        predict(&model, &pop, &model.default_params).unwrap().iter().map(|p| p.pred).collect();
    assert!(
        preds.iter().all(|p| p.is_finite()),
        "the subject must still predict finite values, got {preds:?}"
    );
}

// ---------------------------------------------------------------------------
// modeled D{n} / R{n} — the value check, which silently served a bolus
// ---------------------------------------------------------------------------

/// Build the modeled-`RATE` fixture: one coded dose into compartment 1 per entry of
/// `wt_per_dose`, dosed 24 h apart, with that entry's `WT` on the dose record. A
/// single-element slice gives the single-dose shape; two give the multi-dose one.
fn modeled_dose_pop(mode: RateMode, wt_per_dose: &[f64]) -> Population {
    let doses = (0..wt_per_dose.len())
        .map(|k| DoseEvent::modeled(24.0 * k as f64, 100.0, 1, false, 0.0, mode))
        .collect();
    let mut s = common::subject("1", doses, vec![1.0, 4.0, 8.0], vec![0.0; 3], vec![1; 3]);
    s.covariates = wt(0.0);
    s.dose_covariates = wt_per_dose.iter().map(|&v| wt(v)).collect();
    s.obs_covariates = vec![wt(0.0); 3];
    population(s, &["WT"])
}

/// A non-finite modeled infusion duration / rate is rejected — **single dose and multi
/// dose**, because they test different things and neither implies the other.
///
/// *Single dose* pins that the value is read at all: `check_modeled_dose_rates` validated
/// only that the `D1`/`R1` slot **exists**, which this fixture satisfies, so before #1235
/// nothing looked at what the slot held. Unlike a lag it never produced a `NaN` either —
/// `resolve_rate` derives `rate = amt / duration`, so `D1 = +inf` gives `rate = 0`, no
/// longer an infusion at all, and the engine serves an instantaneous bolus.
///
/// *Multi dose* pins that it is read **per dose**: the first dose is finite and the
/// second is not, both into `CMT=1`. That is the shape the original per-compartment
/// de-dup swallowed, and the shape a fix that evaluates only `pk_at_dose[0]` passes. A
/// single-dose fixture alone cannot fail either mutation.
#[test]
fn a_non_finite_modeled_duration_is_rejected_at_one_dose_and_at_a_later_one() {
    let model =
        parse_full_model(MODELED_DURATION_MODEL).expect("the modeled-duration model parses").model;
    for (shape, wts, at) in [
        ("single dose", &[1000.0][..], "dose 1 at TIME=0"),
        ("multi dose", &[0.0, 1000.0][..], "dose 2 at TIME=24"),
    ] {
        let pop = modeled_dose_pop(RateMode::ModeledDuration, wts);
        let diags = check_model_data(&model, &pop);
        let hit = find(&diags, "E_DOSE_ATTR_NONFINITE");
        assert!(
            hit.message.contains("modeled infusion duration"),
            "{shape}: must name the attribute: {}",
            hit.message
        );
        assert!(
            hit.message.contains(at),
            "{shape}: must name the offending record ({at}): {}",
            hit.message
        );
    }
}

/// The `RATE=-1` mirror, on both shapes for the same reasons. `D` and `R` read different
/// slots through different `DoseAttr`s, so neither arm stands in for the other.
#[test]
fn a_non_finite_modeled_rate_is_rejected_at_one_dose_and_at_a_later_one() {
    let model = parse_full_model(MODELED_RATE_MODEL).expect("the modeled-rate model parses").model;
    for (shape, wts, at) in [
        ("single dose", &[1000.0][..], "dose 1 at TIME=0"),
        ("multi dose", &[0.0, 1000.0][..], "dose 2 at TIME=24"),
    ] {
        let pop = modeled_dose_pop(RateMode::ModeledRate, wts);
        let diags = check_model_data(&model, &pop);
        let hit = find(&diags, "E_DOSE_ATTR_NONFINITE");
        assert!(
            hit.message.contains("modeled infusion rate"),
            "{shape}: must name the attribute: {}",
            hit.message
        );
        assert!(
            hit.message.contains(at),
            "{shape}: must name the offending record ({at}): {}",
            hit.message
        );
    }
}

/// The multi-dose control for both: **every** dose finite must not be rejected, and must
/// still predict. Without it the arms above are satisfied by a check that rejects any
/// subject with more than one coded-`RATE` dose.
#[test]
fn a_multi_dose_modeled_regimen_with_every_dose_finite_is_not_rejected() {
    for (name, src, mode) in [
        ("D1", MODELED_DURATION_MODEL, RateMode::ModeledDuration),
        ("R1", MODELED_RATE_MODEL, RateMode::ModeledRate),
    ] {
        let model = parse_full_model(src).expect("parses").model;
        let pop = modeled_dose_pop(mode, &[0.0, 0.0]);
        let diags = check_model_data(&model, &pop);
        assert!(
            !diags.iter().any(|d| d.code == "E_DOSE_ATTR_NONFINITE"),
            "{name}: a finite multi-dose regimen must not be rejected, got {:?}",
            codes(&diags)
        );
        let preds: Vec<f64> =
            predict(&model, &pop, &model.default_params).unwrap().iter().map(|p| p.pred).collect();
        assert!(
            preds.iter().all(|p| p.is_finite()),
            "{name}: must still predict finite values, got {preds:?}"
        );
    }
}

/// The control, and the non-degeneracy proof for the two arms above: a **finite** `D1`
/// is accepted, and the curve it produces is genuinely an infusion — materially
/// different from the bolus curve `100/V · exp(−ke·t)` that the non-finite arms silently
/// served. Without this the two arms could pass on a fixture where infusion and bolus
/// coincide.
#[test]
fn a_finite_modeled_duration_is_accepted_and_is_not_the_bolus_curve() {
    let model =
        parse_full_model(MODELED_DURATION_MODEL).expect("the modeled-duration model parses").model;
    let pop = modeled_dose_pop(RateMode::ModeledDuration, &[0.0]);
    let diags = check_model_data(&model, &pop);
    assert!(
        !diags.iter().any(|d| d.code == "E_DOSE_ATTR_NONFINITE"),
        "a finite modeled duration must not be rejected, got {:?}",
        codes(&diags)
    );
    let preds: Vec<f64> =
        predict(&model, &pop, &model.default_params).unwrap().iter().map(|p| p.pred).collect();
    assert!(
        preds.iter().all(|p| p.is_finite()),
        "the control must predict finite values, got {preds:?}"
    );
    // ke = CL/V = 0.1, V = 10 ⇒ the bolus readout is 10·exp(−0.1·t).
    let bolus_at_1 = 10.0 * (-0.1f64).exp();
    assert!(
        (preds[0] - bolus_at_1).abs() > 1.0,
        "the fixture must distinguish an infusion from a bolus, or the arms above could \
         pass on a degenerate model: infusion {} vs bolus {bolus_at_1}",
        preds[0]
    );
}

// ---------------------------------------------------------------------------
// the absorption pair — the OTHER snapshot set
// ---------------------------------------------------------------------------

/// One dose at `t = 0` into compartment 1 — the one both absorption models' forcings feed
/// — observations at 1 and 8 on `obs_cmt`, with `WT` per record.
fn one_dose_subject(obs_cmt: usize, wt_dose: f64, wt_obs: [f64; 2]) -> Subject {
    let mut s = common::subject(
        "1",
        vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        vec![1.0, 8.0],
        vec![0.0; 2],
        vec![obs_cmt; 2],
    );
    s.covariates = wt(0.0);
    s.dose_covariates = vec![wt(wt_dose)];
    s.obs_covariates = wt_obs.iter().map(|&v| wt(v)).collect();
    s
}

/// A built-in absorption parameter driven out of domain only at an **observation**
/// snapshot is **not** rejected, and the curve is **bit-identical** to the in-domain
/// control: the engine reads every absorption parameter at the dose record (#1569), so
/// that value is never applied. (Until #1569 the kernel was rebuilt per segment, the value
/// *was* applied, and this was rejected.)
///
/// The bit-identity is the load-bearing half — `is_finite()` would pass on a curve that
/// had silently moved. Dies if the check reads observation snapshots again (rejected), and
/// if the engine reads the kernel at an observation again (the curve moves off the
/// control: `MTT = −9` there is clamped, not ignored).
#[test]
fn an_absorption_parameter_out_of_domain_only_at_an_observation_is_not_rejected_and_predicts_identically(
) {
    let model = parse_full_model(TV_COV_TRANSIT_MODEL)
        .expect("the TV-covariate transit model parses")
        .model;
    // MTT = 1 − WT: 1.0 at the dose and observation 1, −9 at observation 2.
    let bad = population(one_dose_subject(2, 0.0, [0.0, 10.0]), &["WT"]);
    let ctl = population(one_dose_subject(2, 0.0, [0.0, 0.0]), &["WT"]);
    let diags = check_model_data(&model, &bad);
    assert!(
        !diags.iter().any(|d| d.code == "E_ABSORPTION_DOMAIN"),
        "an observation snapshot is not a read site for an absorption kernel, got {:?}",
        codes(&diags)
    );
    let (b, c) = (preds(&model, &bad), preds(&model, &ctl));
    assert!(
        b.iter().all(|p| p.is_finite()),
        "the subject must still predict finite values, got {b:?}"
    );
    assert_eq!(
        b.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        c.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        "the observation-row `MTT` is never applied: {b:?} vs {c:?}"
    );
}

/// The other side of the gate: at the **dose** record the engine does read `MTT`, so an
/// out-of-domain value there is still rejected, naming the dose. Without this arm a check
/// that never rejects passes the arm above.
#[test]
fn an_absorption_parameter_out_of_domain_at_the_dose_is_still_rejected() {
    let model = parse_full_model(TV_COV_TRANSIT_MODEL)
        .expect("the TV-covariate transit model parses")
        .model;
    let pop = population(one_dose_subject(2, 10.0, [0.0, 0.0]), &["WT"]);
    let diags = check_model_data(&model, &pop);
    let hit = find(&diags, "E_ABSORPTION_DOMAIN");
    assert!(hit.message.contains("dose 1 at TIME=0"), "must name the dose: {}", hit.message);
}

/// The `E_ABSORPTION_FRACTION` counterpart: a pathway fraction is read at the dose record
/// too (#1569), so one out of range only at an observation is not rejected and predicts
/// bit-identically to the control.
#[test]
fn a_pathway_fraction_out_of_range_only_at_an_observation_is_not_rejected_and_predicts_identically()
{
    let model = parse_full_model(TV_COV_PARALLEL_MODEL)
        .expect("the TV-covariate parallel model parses")
        .model;
    // FR1 = 0.6 + WT: 0.6 at the dose and observation 1, 5.6 at observation 2.
    let bad = population(one_dose_subject(1, 0.0, [0.0, 5.0]), &["WT"]);
    let ctl = population(one_dose_subject(1, 0.0, [0.0, 0.0]), &["WT"]);
    let diags = check_model_data(&model, &bad);
    assert!(
        !diags.iter().any(|d| d.code == "E_ABSORPTION_FRACTION"),
        "an observation snapshot is not a read site for a pathway fraction, got {:?}",
        codes(&diags)
    );
    let (b, c) = (preds(&model, &bad), preds(&model, &ctl));
    assert!(
        b.iter().all(|p| p.is_finite()),
        "the subject must still predict finite values, got {b:?}"
    );
    assert_eq!(
        b.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        c.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        "the observation-row `FR1` is never applied: {b:?} vs {c:?}"
    );
}

/// And at the dose record a fraction out of range is still rejected, naming the dose.
#[test]
fn a_pathway_fraction_out_of_range_at_the_dose_is_still_rejected() {
    let model = parse_full_model(TV_COV_PARALLEL_MODEL)
        .expect("the TV-covariate parallel model parses")
        .model;
    let pop = population(one_dose_subject(1, 5.0, [0.0, 0.0]), &["WT"]);
    let diags = check_model_data(&model, &pop);
    let hit = find(&diags, "E_ABSORPTION_FRACTION");
    assert!(hit.message.contains("dose 1 at TIME=0"), "must name the dose: {}", hit.message);
}

// ---------------------------------------------------------------------------
// the warning half of the same attribute — #1286 review, finding 4
// ---------------------------------------------------------------------------

/// A modeled duration that a covariate can drive **to zero or below**, which
/// `MODELED_DURATION_MODEL`'s `TVD * exp(WT)` cannot: `exp` is strictly positive, so it
/// reaches `W_MODELED_DURATION_NONPOSITIVE` never and `E_DOSE_ATTR_NONFINITE` only by
/// overflowing. The warning and the error are different predicates on the same slot and
/// need different fixtures.
const MODELED_DURATION_SIGNED_MODEL: &str = r#"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVD(2.0, 0.01, 48.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.15 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  D1 = TVD - WT
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = -CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// `W_MODELED_DURATION_NONPOSITIVE` reads `D{n}` out of the same `pk_at_dose[k]` as
/// `E_DOSE_ATTR_NONFINITE`, so it must be evaluated on the same per-dose snapshots.
/// Until #1286's review it memoized one `(subject.covariates, TIME = 0)` snapshot per
/// subject — #1235's exact shape, three hundred lines below the code that fixed it — so a
/// duration positive at the baseline and `≤ 0` at a later dose went unwarned.
///
/// The **first** dose is deliberately benign (`D1 = 2`), so a fix that still reads only
/// the frozen baseline, or only `pk_at_dose[0]`, leaves this red. The in-domain control
/// alongside it is what stops "warn on every modeled-`RATE` subject" from passing.
#[test]
fn a_modeled_duration_nonpositive_only_at_a_later_dose_is_warned() {
    let model = parse_full_model(MODELED_DURATION_SIGNED_MODEL)
        .expect("the signed modeled-duration model parses")
        .model;
    // D1 = 2 − WT: 2.0 at dose 1, −1.0 at dose 2. The subject-level baseline is 0.0, so
    // the frozen snapshot sees D1 = 2 and says nothing.
    let bad = modeled_dose_pop(RateMode::ModeledDuration, &[0.0, 3.0]);
    let warns = ferx_core::api::check_model_data_warnings(&model, &bad, &model.default_params);
    assert!(
        warns.iter().any(|d| d.code == "W_MODELED_DURATION_NONPOSITIVE"),
        "a duration ≤ 0 at dose 2 must be warned, got {:?}",
        codes(&warns)
    );

    let ok = modeled_dose_pop(RateMode::ModeledDuration, &[0.0, 0.5]);
    let warns = ferx_core::api::check_model_data_warnings(&model, &ok, &model.default_params);
    assert!(
        !warns.iter().any(|d| d.code == "W_MODELED_DURATION_NONPOSITIVE"),
        "every dose is positive; must not warn, got {:?}",
        codes(&warns)
    );
}

// ---------------------------------------------------------------------------
// the read set is the dose records — #1286 review, findings 1 and 2; #1569
// ---------------------------------------------------------------------------

/// `zero_order` absorption whose window is `TVDUR − WT`: in domain at `WT = 0`, `≤ 0`
/// once `WT` exceeds it. The engine delivers this kind as a spanning window, outside the
/// pointwise forcing loop, and takes `dur` off the **dose**'s snapshot — as it takes every
/// absorption parameter since #1569.
const TV_COV_ZERO_ORDER_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVDUR(4.0, 0.05, 24.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  DUR = TVDUR - WT
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  d/dt(central) = zero_order(dur=DUR) - CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// One compartment mixing a **zero-order** pathway with a **density** one (#505), the
/// fractions covariate-driven but summing to 1 identically at every record.
const TV_COV_MIXED_FRACTION_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVDUR(4.0, 0.05, 24.0)
  theta TVKA(1.0, 0.05, 24.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  DUR = TVDUR
  KA  = TVKA
  FR1 = 0.4 + WT
  FR2 = 0.6 - WT
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  d/dt(central) = FR1*zero_order(dur=DUR) + FR2*first_order(ka=KA) - CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// One dose at `t = 0`, observations at 1 and 8, `WT` per record; optionally an EVID=3/4
/// reset at `t = 4` and an EVID=2 row at `t = 4`, each with its own `WT`.
fn transit_subject(
    wt_dose: f64, wt_obs: [f64; 2], wt_reset: Option<f64>, wt_pk_only: Option<f64>,
) -> Subject {
    let mut s = common::subject(
        "1",
        vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        vec![1.0, 8.0],
        vec![0.0; 2],
        vec![2; 2],
    );
    s.covariates = wt(0.0);
    s.dose_covariates = vec![wt(wt_dose)];
    s.obs_covariates = wt_obs.iter().map(|&v| wt(v)).collect();
    if let Some(v) = wt_reset {
        s.reset_times = vec![4.0];
        s.reset_covariates = vec![wt(v)];
    }
    if let Some(v) = wt_pk_only {
        s.pk_only_times = vec![4.0];
        s.pk_only_covariates = vec![wt(v)];
    }
    s
}

fn preds(model: &ferx_core::types::CompiledModel, pop: &Population) -> Vec<f64> {
    predict(model, pop, &model.default_params).unwrap().iter().map(|p| p.pred).collect()
}

/// An EVID=2 row is a governing record — `is_record` admits `Kind::PkOnly` — so it sets
/// the disposition of the segment it terminates, but since #1569 it is not a read site
/// for an absorption kernel: a parameter out of domain only there is not rejected, and
/// the curve is bit-identical to the in-domain control. (Until #1569 it was applied, and
/// rejected.)
///
/// The control's row reads an in-domain `MTT` (`WT = 0.5`) that differs from the next
/// record's, so it stops the walk as the bad row does: a row matching the next record would
/// be run through (#2764), and the two would differ in step sequence, not in `MTT`.
#[test]
fn an_absorption_parameter_out_of_domain_only_at_an_evid2_record_is_not_rejected_and_predicts_identically(
) {
    let model = parse_full_model(TV_COV_TRANSIT_MODEL)
        .expect("the TV-covariate transit model parses")
        .model;
    let bad = population(transit_subject(0.0, [0.0, 0.0], None, Some(10.0)), &["WT"]);
    let ctl = population(transit_subject(0.0, [0.0, 0.0], None, Some(0.5)), &["WT"]);
    let diags = check_model_data(&model, &bad);
    assert!(
        !diags.iter().any(|d| d.code == "E_ABSORPTION_DOMAIN"),
        "an EVID=2 snapshot is not a read site for an absorption kernel, got {:?}",
        codes(&diags)
    );
    let (b, c) = (preds(&model, &bad), preds(&model, &ctl));
    assert!(
        b.iter().all(|p| p.is_finite()),
        "the subject must still predict finite values, got {b:?}"
    );
    assert_eq!(
        b.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        c.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        "the EVID=2-row `MTT` is never applied: {b:?} vs {c:?}"
    );
}

/// **Finding 1.** An EVID=3/4 **reset** row's snapshot is not a read site for any
/// input-rate forcing: every forcing is read at its dose record (#1569), and a reset row's
/// own snapshot only re-seeds `init(...)` (#1133). So a parameter out of domain only there
/// must **not** be rejected — and it is not merely un-rejected, the prediction is
/// **bit-identical** to the in-domain control, which is what proves the engine never
/// applied it.
///
/// The bit-identity is the load-bearing half. `is_finite()` would pass on a subject whose
/// curve had silently moved; only equality against the control can fail for the right
/// reason. Dies if the domain check reads the reset row's snapshot, i.e. if
/// `typical_dose_snapshots` yields anything but dose records.
#[test]
fn an_absorption_parameter_out_of_domain_only_at_a_reset_is_not_rejected_and_predicts_identically()
{
    let model = parse_full_model(TV_COV_TRANSIT_MODEL)
        .expect("the TV-covariate transit model parses")
        .model;
    // MTT = 1 − WT: 1.0 everywhere except the reset row, where WT = 10 gives −9.
    let bad = population(transit_subject(0.0, [0.0, 0.0], Some(10.0), None), &["WT"]);
    let ctl = population(transit_subject(0.0, [0.0, 0.0], Some(0.0), None), &["WT"]);
    let diags = check_model_data(&model, &bad);
    assert!(
        !diags.iter().any(|d| d.code == "E_ABSORPTION_DOMAIN"),
        "a reset snapshot is not a read site, got {:?}",
        codes(&diags)
    );
    let (b, c) = (preds(&model, &bad), preds(&model, &ctl));
    assert!(
        b.iter().all(|p| p.is_finite()),
        "the subject must still predict finite values, got {b:?}"
    );
    assert_eq!(
        b.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        c.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        "the reset-row value is never applied, so the curve must be bit-identical to the \
         in-domain control: {b:?} vs {c:?}"
    );
}

/// **Finding 2.** `add_prepared_input_rate_forcing` `continue`s on
/// `InputRateKind::ZeroOrder`, and the window's `dur` comes from
/// `zero_order_dur_and_frac_for_dose` on the dose's snapshot, so a `dur` out of domain
/// only at an *observation* is a value the engine never reads — bit-identical to the
/// in-domain control, and so must not be rejected.
#[test]
fn a_zero_order_duration_out_of_domain_only_at_an_observation_is_not_rejected() {
    let model = parse_full_model(TV_COV_ZERO_ORDER_MODEL)
        .expect("the TV-covariate zero-order model parses")
        .model;
    // DUR = 4 − WT: 4.0 at the dose, −1.0 at observation 2.
    let bad = population(transit_subject(0.0, [0.0, 5.0], None, None), &["WT"]);
    let ctl = population(transit_subject(0.0, [0.0, 0.0], None, None), &["WT"]);
    let diags = check_model_data(&model, &bad);
    assert!(
        !diags.iter().any(|d| d.code == "E_ABSORPTION_DOMAIN"),
        "a zero-order window is a dose-time quantity, got {:?}",
        codes(&diags)
    );
    let (b, c) = (preds(&model, &bad), preds(&model, &ctl));
    assert!(
        b.iter().all(|p| p.is_finite()),
        "the subject must still predict finite values, got {b:?}"
    );
    assert_eq!(
        b.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        c.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        "the observation-row `dur` is never applied: {b:?} vs {c:?}"
    );
}

/// The other side of the same gate: at a **dose** record the engine really does read
/// `dur`, so an out-of-domain value there must still be rejected, naming the dose.
///
/// Without this arm, a domain check that skipped `zero_order` altogether would pass the
/// whole file.
#[test]
fn a_zero_order_duration_out_of_domain_at_the_dose_is_still_rejected() {
    let model = parse_full_model(TV_COV_ZERO_ORDER_MODEL)
        .expect("the TV-covariate zero-order model parses")
        .model;
    // DUR = 4 − WT: −1.0 at the dose itself.
    let pop = population(transit_subject(5.0, [0.0, 0.0], None, None), &["WT"]);
    let diags = check_model_data(&model, &pop);
    let hit = find(&diags, "E_ABSORPTION_DOMAIN");
    assert!(hit.message.contains("dose 1 at TIME=0"), "must name the dose: {}", hit.message);
}

/// The Σ ≈ 1 completeness rule on a compartment mixing a zero-order pathway with a
/// density one. Both fractions are read at the dose record (the zero-order's always, the
/// density's since #1569), so the whole partition is read at one snapshot and a model
/// whose fractions sum to 1 identically must not be rejected. Dies if either fraction is
/// dropped from the sum: `FR1 = FR2 = 0.5` at the dose, 0.5 away from 1 alone.
#[test]
fn a_mixed_zero_order_and_density_compartment_summing_to_one_is_not_rejected() {
    let model = parse_full_model(TV_COV_MIXED_FRACTION_MODEL)
        .expect("the mixed zero-order/density model parses")
        .model;
    let pop = population(transit_subject(0.1, [0.15, 0.2], None, None), &["WT"]);
    let diags = check_model_data(&model, &pop);
    assert!(
        !diags.iter().any(|d| d.code == "E_ABSORPTION_FRACTION"),
        "FR1 + FR2 == 1 at every record, got {:?}",
        codes(&diags)
    );
    let p = preds(&model, &pop);
    assert!(
        p.iter().all(|v| v.is_finite()),
        "the mixed-pathway subject must predict finite values, got {p:?}"
    );
}

/// The in-domain acceptance control across record kinds: a subject carrying **every**
/// record kind — dose, observations, EVID=2 and a reset — with the covariate in domain at
/// all of them must produce no absorption diagnostic at all.
///
/// Without it the arms above are all satisfied by a check that rejects any subject with
/// an EVID=2 or reset row (#1286 review, finding 6).
#[test]
fn every_record_kind_in_domain_is_accepted_and_predicts() {
    let model = parse_full_model(TV_COV_TRANSIT_MODEL)
        .expect("the TV-covariate transit model parses")
        .model;
    let pop = population(transit_subject(0.0, [0.1, 0.2], Some(0.3), Some(0.4)), &["WT"]);
    let diags = check_model_data(&model, &pop);
    assert!(
        !diags
            .iter()
            .any(|d| d.code.starts_with("E_ABSORPTION") || d.code == "E_DOSE_ATTR_NONFINITE"),
        "every snapshot is in domain, got {:?}",
        codes(&diags)
    );
    let p = preds(&model, &pop);
    assert!(p.iter().all(|v| v.is_finite()), "must predict finite values, got {p:?}");
}

/// **A stated behaviour change on a public entry point.** `predict()` / `simulate()` run
/// no `check_model_data`, but they *do* run `check_absorption_dosing`, and return its
/// first error as an `Err` (#898). #1235 widened that check to observation snapshots, so
/// these entry points refused an absorption value reached only at an observation — right
/// then, because the engine rebuilt the kernel per segment and applied it. Since #1569 the
/// engine reads every absorption parameter at the dose record, so that value is never
/// applied and `predict()` returns the in-domain control's curve, bit for bit, instead of
/// an `Err`. Pinned here so neither direction can change again by accident.
#[test]
fn predict_returns_the_control_curve_for_an_absorption_value_reached_only_at_an_observation() {
    let model = parse_full_model(TV_COV_TRANSIT_MODEL)
        .expect("the TV-covariate transit model parses")
        .model;
    // MTT = 1 − WT: −9 at observation 2 only.
    let bad = population(one_dose_subject(2, 0.0, [0.0, 10.0]), &["WT"]);
    let ctl = population(one_dose_subject(2, 0.0, [0.0, 0.0]), &["WT"]);
    let got = predict(&model, &bad, &model.default_params)
        .unwrap_or_else(|e| panic!("predict() must serve this input since #1569, got Err: {e}"));
    let want = predict(&model, &ctl, &model.default_params).expect("the control predicts");
    assert_eq!(
        got.iter().map(|p| p.pred.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|p| p.pred.to_bits()).collect::<Vec<_>>(),
        "the observation-row `MTT` is never applied, so the curve is the control's"
    );
}

// ---------------------------------------------------------------------------
// the states pass reads every dose quantity at its dose record — #1575
// ---------------------------------------------------------------------------
//
// `compute_predictions_with_states` routes a TV-covariate ODE subject through
// `ode_predictions_event_driven_with_states`, whose compartment states come from a second,
// dense pass integrated under the **first observation's** snapshot (the disposition). Until
// #1575 that pass read every dose-record quantity — kernel, pathway fraction, route lag,
// zero-order `dur`, compartment lag, `F`, `D{n}`, the SS run-in — at that snapshot too, so a
// covariate that differed at observation 1 moved the states by up to the whole dose while
// IPRED (read per dose since #1569) stayed bit-identical and no `E_` fired.
//
// Every arm below puts the off value at observation **1**, the one snapshot the pass reads.
// The `…_only_at_an_observation…` arms above put it at observation 2, which `first()` never
// reads — which is why they stayed green through this defect. Every dose record is in domain
// in both arms, and `WT` reaches nothing but the one dose quantity under test, so bad and
// control differ only in a snapshot no dose read takes: their states must be bit-identical.

/// Two doses (0 and 12 — the second lands on residual drug) into compartment 1, observations
/// at 1, 8, 14, 30 on `obs_cmt`, every dose record at `WT = 0`, and `WT = wt_obs1` at
/// observation 1 only.
fn states_subject(doses: Vec<DoseEvent>, obs_cmt: usize, wt_obs1: f64) -> Subject {
    let n_doses = doses.len();
    let mut s =
        common::subject("1", doses, vec![1.0, 8.0, 14.0, 30.0], vec![0.0; 4], vec![obs_cmt; 4]);
    s.covariates = wt(0.0);
    s.dose_covariates = vec![wt(0.0); n_doses];
    s.obs_covariates = vec![wt(wt_obs1), wt(0.0), wt(0.0), wt(0.0)];
    s
}

fn two_bolus_doses() -> Vec<DoseEvent> {
    vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
    ]
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The states arm, shared by S1–S8. Asserts, for `arm`:
///
/// - **the straddle**, through the model's own `$PK` (`pk_param_fn`): `param` at observation
///   1 differs between bad and control, and equals the control's value at the dose records
///   — so the arm cannot silently become a tautology (both arms reading the same value) or a
///   fixture the pass never reads;
/// - no `E_` diagnostic on the bad arm (every dose record is in domain);
/// - IPRED bit-identical (the per-dose engine, the #1569 control);
/// - **the states bit-identical**, which is the #1575 assertion;
/// - the control's states finite and the dosed drug live at every observation, so a pass
///   that lost the dose in both arms cannot pass by agreeing on zero.
///
/// Returns the control's states.
fn states_arm(
    arm: &str, src: &str, doses: Vec<DoseEvent>, obs_cmt: usize, wt_bad: f64, param: &str,
) -> Vec<Vec<f64>> {
    let model =
        parse_full_model(src).unwrap_or_else(|e| panic!("{arm}: model parses: {e:?}")).model;
    let theta = model.default_params.theta.clone();
    let eta = vec![0.0; model.n_eta];
    let slot = model.pk_indices[model
        .indiv_param_names
        .iter()
        .position(|n| n == param)
        .unwrap_or_else(|| panic!("{arm}: no individual parameter {param}"))];
    let at = |w: f64, t: f64| (model.pk_param_fn)(&theta, &eta, &wt(w), t).values[slot];
    let dose_times: Vec<f64> = doses.iter().map(|d| d.time).collect();
    let (bad_obs1, ctl_obs1) = (at(wt_bad, 1.0), at(0.0, 1.0));
    assert_ne!(
        bad_obs1.to_bits(),
        ctl_obs1.to_bits(),
        "{arm}: the straddle is gone — {param} at observation 1 is {bad_obs1} in both arms"
    );
    for &t in &dose_times {
        assert_eq!(
            at(0.0, t).to_bits(),
            ctl_obs1.to_bits(),
            "{arm}: {param} at the dose record must be the control's in-domain value"
        );
    }

    let bad = population(states_subject(doses.clone(), obs_cmt, wt_bad), &["WT"]);
    let ctl = population(states_subject(doses, obs_cmt, 0.0), &["WT"]);
    assert!(
        bad.subjects[0].has_tv_covariates(),
        "{arm}: the subject must take the event-driven (per-dose) path"
    );
    let diags = check_model_data(&model, &bad);
    assert!(
        !diags.iter().any(|d| d.code.starts_with("E_")),
        "{arm}: every dose record is in domain, got {:?}",
        codes(&diags)
    );

    let run = |pop: &Population| {
        ferx_core::pk::compute_predictions_with_states(&model, &pop.subjects[0], &theta, &eta)
    };
    let ((ipred_b, states_b), (ipred_c, states_c)) = (run(&bad), run(&ctl));
    assert_eq!(
        bits(&ipred_b),
        bits(&ipred_c),
        "{arm}: IPRED reads every dose quantity per dose: {ipred_b:?} vs {ipred_c:?}"
    );
    assert_eq!(states_c.len(), 4, "{arm}: one state vector per observation");
    for (i, (b, c)) in states_b.iter().zip(&states_c).enumerate() {
        assert!(
            c.iter().all(|x| x.is_finite()) && c.iter().sum::<f64>() > 0.0,
            "{arm}: the control's dosed drug must be live at observation {i}: {c:?}"
        );
        assert_eq!(
            bits(b),
            bits(c),
            "{arm}: the states pass read {param} at observation 1 instead of at the dose \
             record — observation {i}: {b:?} vs control {c:?}"
        );
    }
    states_c
}

/// S1 — transit kernel. `MTT = 1 − WT` is −9 at observation 1, where the pass once read it:
/// the clamped kernel delivered no mass and every state came back 0 (measured, #1575 P1).
/// Dies if `ode_predictions_event_driven_with_states` hands the dense pass `Shared` reads.
#[test]
fn states_read_the_transit_kernel_at_the_dose_record() {
    states_arm("S1 transit", TV_COV_TRANSIT_MODEL, two_bolus_doses(), 2, 10.0, "MTT");
}

/// [`TV_COV_PARALLEL_MODEL`] at a tolerance tight enough for S2's closed form to outrank the
/// difference it is asked to judge.
const TV_COV_PARALLEL_TIGHT_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVFR1(0.6, 0.05, 0.95)
  theta TVKA1(1.5, 0.05, 24.0)
  theta TVKA2(0.3, 0.01, 24.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  FR1 = TVFR1 + WT
  FR2 = 1 - TVFR1
  KA1 = TVKA1
  KA2 = TVKA2
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = FR1*first_order(ka=KA1) + FR2*first_order(ka=KA2) - CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_reltol = 1e-12
  ode_abstol = 1e-14
  ode_max_steps = 1000000
"#;

/// S2 — pathway fraction, plus the external reference. `FR1 = 0.6 + WT` is 5.6 at
/// observation 1 (once +436…+681 % on central, #1575 P2).
///
/// The control's central amount is then checked **outside both engines**, against the
/// Bateman sum for two first-order pathways into one compartment (`k = CL/V = 0.1`,
/// `0.6·first_order(1.5) + 0.4·first_order(0.3)`, 100 at 0 and 12), computed in 40-digit
/// decimal arithmetic. A bit-identity with the control alone agrees with a wrong answer
/// whenever both arms share it; the closed form is what sees the value itself.
///
/// Measured realised error (macOS arm64), worst point t = 14, two hours after the second
/// dose: 2.020e-9 at `ode_reltol 1e-12 / abstol 1e-14`, 2.061e-7 at `1e-10 / 1e-12`, and
/// 2.3e-3 at the defaults. It falls with the tolerance — a hundredfold per hundredfold — so
/// it is the integrator's, not a defect. Bound 1e-8 at `1e-12`: ~5× headroom over the
/// measurement, and 2e5× under the smallest error the defect produced (+436 %).
///
/// Dies if the input-rate forcings (`PreparedForcings`) stay on the shared snapshot while
/// everything else goes per dose.
#[test]
fn states_read_the_pathway_fraction_at_the_dose_record_and_match_bateman() {
    let ctl =
        states_arm("S2 parallel", TV_COV_PARALLEL_TIGHT_MODEL, two_bolus_doses(), 1, 5.0, "FR1");
    let want = [
        (1.0, 53.665189848309986),
        (8.0, 50.401699072124362),
        (14.0, 95.375986182313731),
        (30.0, 26.453712302623201),
    ];
    let mut worst = 0.0f64;
    for (state, &(t, a)) in ctl.iter().zip(&want) {
        let got = state[0];
        assert!(got.is_finite(), "S2: central at t = {t} is {got}");
        let err = (got - a).abs();
        eprintln!("S2 Bateman: t = {t:>4}: got {got:.15} want {a:.15} |err| {err:.3e}");
        worst = worst.max(err);
    }
    assert!(
        worst < 1e-8,
        "S2: the control's central departs from the Bateman closed form by {worst:.3e}"
    );
}

/// S3 — zero-order `dur`. `DUR = 4 − WT` is −1 at observation 1. Dies if
/// `zero_order_windows` reads `dur` from the disposition snapshot.
#[test]
fn states_read_the_zero_order_duration_at_the_dose_record() {
    states_arm("S3 zero-order", TV_COV_ZERO_ORDER_MODEL, two_bolus_doses(), 1, 5.0, "DUR");
}

/// `first_order` absorption with a per-route lag `LR = 0.5 + WT`.
const TV_COV_ROUTE_LAG_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVKA(1.0, 0.05, 24.0)
  theta TVLR(0.5, 0.0, 12.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA
  LR = TVLR + WT
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  d/dt(central) = first_order(ka=KA, lag=LR) - CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// S4 — the route-lag **break**. `LR = 0.5 + WT` is 1.5 at observation 1, **in domain**:
/// the forcing reads its lag per dose, but a break left on the disposition snapshot lands at
/// `d.time + 1.5` instead of the onset at `d.time + 0.5`, which re-segments the walk and
/// leaves the onset kink inside a step. Dies if `build_segment_break_times` reads the route
/// lag from the disposition snapshot.
#[test]
fn states_break_at_the_route_onset_of_the_dose_record() {
    states_arm("S4 route lag", TV_COV_ROUTE_LAG_MODEL, two_bolus_doses(), 1, 1.0, "LR");
}

/// Depot → central with a compartment lag `ALAG1 = 0.3 + WT`.
const TV_COV_ALAG_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVKA(1.0, 0.05, 24.0)
  theta TVLAG(0.3, 0.0, 12.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL    = TVCL * exp(ETA_CL)
  V     = TVV
  KA    = TVKA
  ALAG1 = TVLAG + WT
[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  d/dt(depot)   = -KA*depot
  d/dt(central) = KA*depot - CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// S5 — compartment lag, **in domain** everywhere: `ALAG1 = 0.3 + WT` is 2.3 at
/// observation 1, a lag that once shifted every dose (−100…+639 %, #1575 P3) with no value
/// out of domain anywhere for a check to see. Dies if `subject_dose_attrs` reads the lag
/// from the disposition snapshot.
#[test]
fn states_read_the_compartment_lag_at_the_dose_record() {
    states_arm("S5 ALAG1", TV_COV_ALAG_MODEL, two_bolus_doses(), 2, 2.0, "ALAG1");
}

/// One-compartment bolus with bioavailability `F1 = 0.8 − WT`.
const TV_COV_F_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVF(0.8, 0.01, 1.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  F1 = TVF - WT
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  d/dt(central) = -CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// S6 — bioavailability. `F1 = 0.8 − WT` is −0.2 at observation 1. Dies if
/// `subject_dose_attrs` reads `F` from the disposition snapshot.
#[test]
fn states_read_the_bioavailability_at_the_dose_record() {
    states_arm("S6 F1", TV_COV_F_MODEL, two_bolus_doses(), 1, 1.0, "F1");
}

/// A modeled infusion duration `D1 = 2 + WT` (`RATE = −2`).
const TV_COV_MODELED_DURATION_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVD(2.0, 0.01, 48.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  D1 = TVD + WT
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  d/dt(central) = -CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// S7 — modeled duration. `D1 = 2 + WT` is 5 at observation 1, in domain. Dies if
/// `resolve_subject_doses` resolves `RATE = −2` against the disposition snapshot.
#[test]
fn states_resolve_a_modeled_duration_at_the_dose_record() {
    let doses = (0..2)
        .map(|k| {
            DoseEvent::modeled(12.0 * k as f64, 100.0, 1, false, 0.0, RateMode::ModeledDuration)
        })
        .collect();
    states_arm("S7 D1", TV_COV_MODELED_DURATION_MODEL, doses, 1, 3.0, "D1");
}

fn steady_state_then_plain_dose() -> Vec<DoseEvent> {
    vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0),
        DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
    ]
}

/// S8 — the steady-state run-in at the arrival. An unlagged `SS = 1, II = 12` dose into the
/// transit compartment at 0, a plain dose at 12: the periodic trough is equilibrated on the
/// SS dose's own snapshot, where `MTT = 1`, not observation 1's `MTT = −9` — as the
/// event-driven engine equilibrates it. Dies if `equilibrate_ss_state` reads the
/// disposition snapshot.
#[test]
fn states_equilibrate_a_steady_state_dose_on_its_own_record() {
    states_arm("S8 SS", TV_COV_TRANSIT_MODEL, steady_state_then_plain_dose(), 2, 10.0, "MTT");
}

/// [`TV_COV_F_MODEL`] with a constant compartment lag, so an `SS = 1` dose is seeded at its
/// **record** (`ss_state_at_phase`, #1121) rather than equilibrated at its arrival. (A lagged
/// SS dose into a built-in absorption compartment takes the absorption seed (#2786), so the
/// seed's dose quantity here is `F`.)
const TV_COV_F_LAGGED_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVF(0.8, 0.01, 1.0)
  theta TVLAG(0.5, 0.0, 12.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL    = TVCL * exp(ETA_CL)
  V     = TVV
  F1    = TVF - WT
  ALAG1 = TVLAG
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  d/dt(central) = -CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// S8b — the steady-state seed at the record. An `SS = 1, II = 12` bolus lagged by 0.5,
/// then a plain dose: the trough is seeded at the SS record from its own snapshot
/// (`F1 = 0.8`), not observation 1's (`F1 = −0.2`). Dies if the record seed
/// `ss_state_at_phase` reads the disposition snapshot — which S8 cannot see, since an
/// unlagged SS dose never takes that branch.
#[test]
fn states_seed_a_lagged_steady_state_dose_on_its_own_record() {
    states_arm(
        "S8b SS lagged",
        TV_COV_F_LAGGED_MODEL,
        steady_state_then_plain_dose(),
        1,
        1.0,
        "F1",
    );
}

/// [`TV_COV_TRANSIT_MODEL`] with a `[derived]` grid integral of `central`, which the
/// `[derived]` engine (`api::output_columns`) computes from its own dense solve over a grid,
/// not from the per-observation states.
///
/// **No ω, deliberately.** With `ETA_CL ~ 0 FIX` the fit's inner solve lands on an EBE of
/// ~2.94e-8 that differs between the bad and control arms by 1.3e-7 relative, and the
/// integral, read at that η, then differs by 9 ULPs: the arms disagree upstream of the
/// grid, in the fit's own IPRED (measured 7e-8 relative at `ipred[1]` even with no η, while
/// `compute_predictions_with_states` is bit-identical on the same arms). That is a
/// separate question from the grid read; without an η the grid read is isolated and the
/// integral is bit-identical.
const TV_COV_TRANSIT_AUC_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVKA(1.0, 0.05, 24.0)
  theta TVMTT(1.0, 0.05, 24.0)
  theta TVN(3.0, 0.1, 30.0)
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL  = TVCL
  V   = TVV
  KA  = TVKA
  MTT = TVMTT - WT
  NTR = TVN
[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  d/dt(depot)   = transit(n=NTR, mtt=MTT) - KA*depot
  d/dt(central) = KA*depot/V - CL/V*central
[error_model]
  DV ~ proportional(PROP_ERR)
[derived]
  AUC = integral(compartments[1], from=0, to=30, step=0.05)
"#;

/// S9 — the `[derived]` grid integral (#1575 review, finding 1). Its ODE arm runs its own
/// dense solve under one snapshot, and until the review it read the transit kernel there
/// too: `MTT = −9` at observation 1 clamped the kernel and the integral of `central` came
/// back 0 against the control's 34.711 (measured on the review's probe), with IPRED and the
/// per-observation states agreeing and no `E_` fired. Dies if `output_columns`' grid arm
/// hands the dense solve `Shared` reads.
#[test]
fn a_derived_grid_integral_reads_the_transit_kernel_at_the_dose_record() {
    use ferx_core::{fit, EstimationMethod, FitOptions};
    let model = parse_full_model(TV_COV_TRANSIT_AUC_MODEL)
        .expect("the TV-covariate transit [derived] model parses")
        .model;
    let theta = model.default_params.theta.clone();
    let eta = vec![0.0; model.n_eta];
    let mtt = |w: f64| {
        let slot =
            model.pk_indices[model.indiv_param_names.iter().position(|n| n == "MTT").expect("MTT")];
        (model.pk_param_fn)(&theta, &eta, &wt(w), 0.0).values[slot]
    };
    // The straddle: observation 1's snapshot is out of domain in the bad arm only; every
    // dose record is at `WT = 0`, `MTT = 1`, in both.
    assert_eq!((mtt(10.0), mtt(0.0)), (-9.0, 1.0));

    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        outer_maxiter: 0,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let auc = |wt_obs1: f64| -> Vec<f64> {
        let pop = population(states_subject(two_bolus_doses(), 2, wt_obs1), &["WT"]);
        let res = fit(&model, &pop, &model.default_params, &opts).expect("maxiter-0 fit runs");
        res.subjects[0]
            .extra_columns
            .iter()
            .find(|(n, _)| n == "AUC")
            .expect("AUC column")
            .1
            .clone()
    };
    let (bad, ctl) = (auc(10.0), auc(0.0));
    assert!(
        !ctl.is_empty() && ctl.iter().all(|a| a.is_finite() && *a > 1.0),
        "the control's AUC must be a live, finite integral of the dosed drug: {ctl:?}"
    );
    assert_eq!(
        bits(&bad),
        bits(&ctl),
        "the [derived] grid integral read MTT at observation 1 instead of the dose record: \
         {bad:?} vs control {ctl:?}"
    );
}

/// Parallel first-order absorption whose two fractions both ride `WT` and sum to 1 at every
/// record (`FR1 = 0.6 + WT`, `FR2 = 0.4 − WT`), at S2's tolerance. Lets two dose records carry
/// different, in-domain partitions.
const TV_COV_PARALLEL_SPLIT_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVFR1(0.6, 0.05, 0.95)
  theta TVKA1(1.5, 0.05, 24.0)
  theta TVKA2(0.3, 0.01, 24.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  FR1 = TVFR1 + WT
  FR2 = 1 - TVFR1 - WT
  KA1 = TVKA1
  KA2 = TVKA2
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = FR1*first_order(ka=KA1) + FR2*first_order(ka=KA2) - CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_reltol = 1e-12
  ode_abstol = 1e-14
  ode_max_steps = 1000000
"#;

/// S10 — the per-dose index itself (#1575 review, finding 2). Every arm above holds every
/// dose record at one value, so a pass that read *some* dose record's snapshot for all of
/// them — `per_dose[0]` — passed them all. Here the two doses carry **different** in-domain
/// partitions (`WT = 0` at dose 1: 0.6 / 0.4; `WT = 0.3` at dose 2: 0.9 / 0.1), the
/// disposition is static, and the central amount is checked against the Bateman sum outside
/// both engines with each dose's own split. A pass reading dose 1's split for dose 2 gives
/// central 95.376 at t = 14 against the correct 107.946 (and 26.454 vs 24.532 at t = 30).
///
/// Measured realised error (macOS arm64) at `ode_reltol 1e-12 / abstol 1e-14`: worst
/// 2.060e-9 (t = 14). Bound 1e-8 as S2's — ~5× over the measurement, and 1.26e9× under the
/// 12.57 a `per_dose[0]` read moves central by at t = 14.
#[test]
fn states_read_each_dose_at_its_own_record_not_the_first() {
    let model = parse_full_model(TV_COV_PARALLEL_SPLIT_MODEL)
        .expect("the split-fraction parallel model parses")
        .model;
    let theta = model.default_params.theta.clone();
    let eta = vec![0.0; model.n_eta];
    let mut s = states_subject(two_bolus_doses(), 1, 0.0);
    s.dose_covariates = vec![wt(0.0), wt(0.3)];
    // The two dose records really differ, and both are in domain.
    let fr1 = |w: f64, t: f64| {
        let slot =
            model.pk_indices[model.indiv_param_names.iter().position(|n| n == "FR1").expect("FR1")];
        (model.pk_param_fn)(&theta, &eta, &wt(w), t).values[slot]
    };
    assert_eq!(fr1(0.0, 0.0), 0.6);
    assert!((fr1(0.3, 12.0) - 0.9).abs() < 1e-15);
    let pop = population(s, &["WT"]);
    let diags = check_model_data(&model, &pop);
    assert!(
        !diags.iter().any(|d| d.code.starts_with("E_")),
        "both dose records are in domain, got {:?}",
        codes(&diags)
    );
    let (_, states) =
        ferx_core::pk::compute_predictions_with_states(&model, &pop.subjects[0], &theta, &eta);
    // 40-digit decimal Bateman sum, two first-order pathways (KA 1.5, 0.3), k = 0.1,
    // dose 1 at 0 split 0.6 / 0.4, dose 2 at 12 split 0.9 / 0.1.
    let want = [
        (1.0, 53.665189848309986),
        (8.0, 50.401699072124362),
        (14.0, 107.94567292657524),
        (30.0, 24.531687024988530),
    ];
    let mut worst = 0.0f64;
    for (state, &(t, a)) in states.iter().zip(&want) {
        let got = state[0];
        assert!(got.is_finite(), "S10: central at t = {t} is {got}");
        let err = (got - a).abs();
        eprintln!("S10 Bateman: t = {t:>4}: got {got:.15} want {a:.15} |err| {err:.3e}");
        worst = worst.max(err);
    }
    assert!(
        worst < 1e-8,
        "S10: central departs from the per-dose Bateman sum by {worst:.3e} — a dose read \
         another dose record's FR1"
    );
}

/// [`TV_COV_F_MODEL`] at S2's tolerance, for a closed-form reference.
const TV_COV_F_TIGHT_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVF(0.8, 0.01, 1.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  F1 = TVF - WT
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  d/dt(central) = -CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_reltol = 1e-12
  ode_abstol = 1e-14
  ode_max_steps = 1000000
"#;

/// S10b — the per-dose index on the **dose-attribute** reads (#1575 review, finding 2). S10's
/// differing quantity is a pathway fraction, which the forcings read; this one is `F`, which
/// `subject_dose_attrs` reads through the same per-dose snapshot as the compartment lag,
/// `D{n}`, the zero-order window and the SS run-in. The doses carry `F1 = 0.8` and `0.5`
/// (`WT = 0`, `0.3`), the disposition is static, and central is checked against the exact
/// bolus sum `Σ F_k·100·exp(−0.1·(t − t_k))`. A pass reading dose 1's snapshot for dose 2
/// gives central 85.226 at t = 14 against the correct 60.664.
///
/// Measured realised error (macOS arm64) at `ode_reltol 1e-12 / abstol 1e-14`: worst
/// 7.113e-12 (t = 14). Bound 1e-8, S2's: no tighter, so one bound serves every closed-form
/// arm, and still 2.5e9× under the 24.56 a `per_dose[0]` read moves central by at t = 14.
#[test]
fn states_read_each_dose_attribute_at_its_own_record_not_the_first() {
    let model =
        parse_full_model(TV_COV_F_TIGHT_MODEL).expect("the TV-covariate F model parses").model;
    let theta = model.default_params.theta.clone();
    let eta = vec![0.0; model.n_eta];
    let mut s = states_subject(two_bolus_doses(), 1, 0.0);
    s.dose_covariates = vec![wt(0.0), wt(0.3)];
    let f1 = |w: f64, t: f64| {
        let slot =
            model.pk_indices[model.indiv_param_names.iter().position(|n| n == "F1").expect("F1")];
        (model.pk_param_fn)(&theta, &eta, &wt(w), t).values[slot]
    };
    assert_eq!(f1(0.0, 0.0), 0.8);
    assert!((f1(0.3, 12.0) - 0.5).abs() < 1e-15);
    let pop = population(s, &["WT"]);
    let (_, states) =
        ferx_core::pk::compute_predictions_with_states(&model, &pop.subjects[0], &theta, &eta);
    // 40-digit decimal: 0.8·100·e^(−0.1t) + 0.5·100·e^(−0.1(t−12)) for t ≥ 12.
    let want = [
        (1.0, 72.386993442876766),
        (8.0, 35.946317129377727),
        (14.0, 60.664294769227611),
        (30.0, 12.247909880508442),
    ];
    let mut worst = 0.0f64;
    for (state, &(t, a)) in states.iter().zip(&want) {
        let got = state[0];
        assert!(got.is_finite(), "S10b: central at t = {t} is {got}");
        let err = (got - a).abs();
        eprintln!("S10b bolus: t = {t:>4}: got {got:.15} want {a:.15} |err| {err:.3e}");
        worst = worst.max(err);
    }
    assert!(
        worst < 1e-8,
        "S10b: central departs from the per-dose bolus sum by {worst:.3e} — a dose read \
         another dose record's F1"
    );
}

/// #1873 — `fit()`'s IPRED for the S9 pair (no `[derived]` block) differed between the
/// arms at integrator tolerance, while `compute_predictions_with_states` on the same two
/// populations agreed bit-for-bit. That is not a `$PK` value leaking into the step control.
/// `fit()` scores the population `fitted_population` prepares, and its
/// `prune_irrelevant_tv_covariates` clears a subject's snapshots when no referenced
/// covariate differs from the baseline. The control (`WT = 0` everywhere) is pruned onto
/// the single-pass ODE engine, which integrates each dose interval in one solve with
/// `saveat` at the observations. The bad arm keeps a varying `WT` and stays on the
/// event-driven walk, which restarts the stepper at every record. Two engines, two step
/// sequences.
///
/// Pinned three ways:
/// - **the straddle**: the prune routes the control off the event-driven path and keeps the
///   bad arm on it. Without this, the next two checks could pass with both arms on one
///   engine.
/// - **`fit()`'s IPRED is `compute_predictions_with_states` on the pruned population** at the
///   fit's own θ, bit-for-bit, per arm. Dies if `fit()` stops pruning, or prunes a subject
///   whose covariate does vary.
/// - **the arms agree to integrator tolerance, and the gap closes with it**: two
///   engines integrating the same system. Bounds come from the Linux reference platform
///   (`tools/linux-test.sh`, Linux/aarch64, glibc 2.41), as the worst relative gap over the
///   four observations: 3.37e-7 at the default 1e-4/1e-6 and 4.78e-11 at 1e-8/1e-10, each
///   bounded at ~10×. At 1e-12/1e-14 Linux measures 4.03e-16. The gap there is roundoff,
///   not truncation, and the libm decides it, so macOS arm64 measures 3.99e-15 (its first
///   two gaps match Linux to every printed digit). The 1e-14 bound is 25× the Linux value
///   and still nine orders below a lost dose. A dose quantity read at observation 1
///   (`MTT = −9` clamps the transit kernel) loses the drug and misses every bound by
///   orders of magnitude.
#[test]
fn fit_ipred_is_the_prediction_of_the_population_fit_scores() {
    use ferx_core::{fit, EstimationMethod, FitOptions};
    let src = TV_COV_TRANSIT_AUC_MODEL.split("[derived]").next().expect("model text");
    let model = parse_full_model(src).expect("model parses").model;
    for (reltol, abstol, bound) in [(1e-4, 1e-6, 3e-6), (1e-8, 1e-10, 5e-10), (1e-12, 1e-14, 1e-14)]
    {
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            outer_maxiter: 0,
            run_covariance_step: false,
            verbose: false,
            ode_reltol: reltol,
            ode_abstol: abstol,
            ..FitOptions::default()
        };
        // `compute_predictions_with_states` reads the spec's own tolerances; `fit()` arms
        // them as a fit-scoped override.
        let mut synced = parse_full_model(src).expect("model parses").model;
        synced.sync_ode_solver_opts(&opts);

        let arm = |wt_obs1: f64| -> (Vec<f64>, bool) {
            let pop = population(states_subject(two_bolus_doses(), 2, wt_obs1), &["WT"]);
            assert!(pop.subjects[0].has_tv_covariates(), "both arms start with snapshots");
            let res = fit(&model, &pop, &model.default_params, &opts).expect("maxiter-0 fit runs");
            let mut pruned = pop.clone();
            pruned.prune_irrelevant_tv_covariates(&model.referenced_covariates);
            let subject = &pruned.subjects[0];
            let (want, _) =
                ferx_core::pk::compute_predictions_with_states(&synced, subject, &res.theta, &[]);
            let got = res.subjects[0].ipred.clone();
            assert_eq!(
                bits(&got),
                bits(&want),
                "rtol {reltol:e}, WT = {wt_obs1} at observation 1: fit()'s IPRED is not the \
                 prediction of the population it scores: {got:?} vs {want:?}"
            );
            (got, subject.has_tv_covariates())
        };
        let ((bad, bad_tv), (ctl, ctl_tv)) = (arm(10.0), arm(0.0));
        assert!(
            bad_tv && !ctl_tv,
            "the straddle is gone: after the prune the bad arm must stay event-driven \
             ({bad_tv}) and the control must take the single-pass path ({ctl_tv})"
        );
        let mut worst = 0.0_f64;
        for (b, c) in bad.iter().zip(&ctl) {
            assert!(b.is_finite() && c.is_finite() && *c > 0.1, "live drug: {bad:?} vs {ctl:?}");
            worst = worst.max(((b - c) / c).abs());
        }
        assert!(
            worst <= bound,
            "rtol {reltol:e}: the two engines disagree by {worst:e} relative, beyond the \
             tolerance-level {bound:e}: {bad:?} vs {ctl:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// #1574 — a dose into another compartment is not a read site for a forcing
// ---------------------------------------------------------------------------

/// `TV_COV_PARALLEL_MODEL` with the two pathways on a **depot** that feeds `central`, so
/// a dose can bypass the forcing's compartment. `TV_COV_PARALLEL_MODEL` has one state and
/// cannot: every dose there feeds the forcing.
const TV_COV_PARALLEL_DEPOT_MODEL: &str = r#"
[parameters]
  theta TVCL(5.0, 0.1, 100.0)
  theta TVV(50.0, 5.0, 500.0)
  theta TVFR1(0.6, 0.05, 0.95)
  theta TVKA1(1.5, 0.05, 24.0)
  theta TVKA2(0.3, 0.01, 24.0)
  theta TVKD(0.8, 0.01, 24.0)
  omega ETA_CL ~ 0.0 FIX
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  FR1 = TVFR1 + WT
  FR2 = 1 - TVFR1
  KA1 = TVKA1
  KA2 = TVKA2
  KD  = TVKD
[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  d/dt(depot)   = FR1*first_order(ka=KA1) + FR2*first_order(ka=KA2) - KD*depot
  d/dt(central) = KD*depot - CL/V*central
[scaling]
  y = central / V
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// Dose 1 into the depot (`CMT=1`, `t = 0`, `WT = 0`), still absorbing when dose 2 arrives
/// at `t = 2` into `cmt2` with `WT = wt2`. Observations on `central` at 1, 4 and 8, all at
/// `WT = 0`, so only dose 2's own snapshot varies between arms.
fn second_dose_subject(id: &str, cmt2: usize, wt2: f64) -> Subject {
    let mut s = common::subject(
        id,
        vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(2.0, 50.0, cmt2, 0.0, false, 0.0),
        ],
        vec![1.0, 4.0, 8.0],
        vec![0.0; 3],
        vec![2; 3],
    );
    s.covariates = wt(0.0);
    s.dose_covariates = vec![wt(0.0), wt(wt2)];
    s.obs_covariates = vec![wt(0.0); 3];
    s
}

fn second_dose_pop(cmt2: usize, wt2: f64) -> Population {
    population(second_dose_subject("1", cmt2, wt2), &["WT"])
}

/// Asserts the bad arm draws no `code` and predicts bit-identically to the control, and
/// that the control is live drug.
fn assert_unread_and_identical(
    model: &ferx_core::types::CompiledModel, bad: &Population, ctl: &Population, code: &str,
) {
    let diags = check_model_data(model, bad);
    assert!(
        !diags.iter().any(|d| d.code == code),
        "a dose into `central` never reads the depot's forcing, got {:?}",
        codes(&diags)
    );
    let (b, c) = (preds(model, bad), preds(model, ctl));
    assert!(c.iter().all(|p| p.is_finite() && *p > 0.0), "live drug in the control: {c:?}");
    assert_eq!(
        bits(&b),
        bits(&c),
        "the IV record's forcing value is never applied: {b:?} vs {c:?}"
    );
}

/// **#1574 row 1.** `MTT = 1 − WT = −9` at dose 2, which goes into `central`: the engine
/// applies the depot's transit kernel only to doses into the depot
/// (`d.cmt_idx() == forcing.cmt`), so the value is never read. Not rejected, and
/// `predict()` is bit-identical to an in-domain **time-varying** control (`WT = 0.5`,
/// `MTT = 0.5`; a static `WT = 0` control would differ by path, not by value).
///
/// Non-degenerate: the control's `t = 4` prediction moves by more than 1 when dose 2 goes
/// into the depot instead, so dose 2 is in the curve the comparison reads.
///
/// Dies if the domain loop in `check_absorption_dosing` loses its compartment filter.
#[test]
fn an_absorption_parameter_out_of_domain_only_at_a_dose_into_another_compartment_is_not_rejected_and_predicts_identically(
) {
    let model = parse_full_model(TV_COV_TRANSIT_MODEL)
        .expect("the TV-covariate transit model parses")
        .model;
    let ctl = second_dose_pop(2, 0.5);
    assert_unread_and_identical(&model, &second_dose_pop(2, 10.0), &ctl, "E_ABSORPTION_DOMAIN");
    let (iv, oral) = (preds(&model, &ctl), preds(&model, &second_dose_pop(1, 0.5)));
    assert!(
        (iv[1] - oral[1]).abs() > 1.0,
        "dose 2's route must move the t = 4 prediction: IV {iv:?} vs depot {oral:?}"
    );
}

/// **#1574 row 2.** The same `MTT = −9` on a dose 2 **into the depot** is read, and still
/// rejected, naming dose 2. Dies if the filter is inverted, or skips doses after the
/// first.
#[test]
fn an_absorption_parameter_out_of_domain_at_a_second_dose_into_its_compartment_is_still_rejected() {
    let model = parse_full_model(TV_COV_TRANSIT_MODEL)
        .expect("the TV-covariate transit model parses")
        .model;
    let diags = check_model_data(&model, &second_dose_pop(1, 10.0));
    let hit = find(&diags, "E_ABSORPTION_DOMAIN");
    assert!(hit.message.contains("dose 2 at TIME=2"), "must name dose 2: {}", hit.message);
}

/// **#1574 row 3.** `FR1 = 0.6 + WT = 5.6` at a dose 2 into `central`: never read, so not
/// rejected, and bit-identical to the in-domain time-varying control (`FR1 = 0.8`).
/// Dies if the fraction loop loses its compartment filter (the range check fires).
#[test]
fn a_pathway_fraction_out_of_range_only_at_a_dose_into_another_compartment_is_not_rejected_and_predicts_identically(
) {
    let model = parse_full_model(TV_COV_PARALLEL_DEPOT_MODEL)
        .expect("the TV-covariate depot-fraction model parses")
        .model;
    assert_unread_and_identical(
        &model,
        &second_dose_pop(2, 5.0),
        &second_dose_pop(2, 0.2),
        "E_ABSORPTION_FRACTION",
    );
}

/// **#1574 row 4.** `WT = −0.1` at a dose 2 into `central`: each fraction is in range
/// (`FR1 = 0.5`, `FR2 = 0.4`) but they sum to 0.9. Never read, so not rejected, and
/// bit-identical to the control. Dies if the Σ is accumulated over unfiltered forcings.
///
/// Row 3 dominates this row: every mutation that reddens it reddens row 3 too (M2, M3
/// measured), because any `FR1` outside `(0, 1]` beside `FR2 = 0.4` also misses Σ = 1.
/// No fixture separates them. This row is kept to pin the Σ path on in-range fractions.
#[test]
fn pathway_fractions_not_summing_to_one_only_at_a_dose_into_another_compartment_are_not_rejected() {
    let model = parse_full_model(TV_COV_PARALLEL_DEPOT_MODEL)
        .expect("the TV-covariate depot-fraction model parses")
        .model;
    assert_unread_and_identical(
        &model,
        &second_dose_pop(2, -0.1),
        &second_dose_pop(2, 0.2),
        "E_ABSORPTION_FRACTION",
    );
}

/// **#1574 row 5.** The same Σ = 0.9 on a dose 2 **into the depot** is read and still
/// rejected, naming the depot (1-based) and dose 2. Dies if the Σ check is skipped or
/// names the compartment 0-based.
#[test]
fn a_pathway_fraction_sum_off_one_at_a_dose_into_its_compartment_is_still_rejected() {
    let model = parse_full_model(TV_COV_PARALLEL_DEPOT_MODEL)
        .expect("the TV-covariate depot-fraction model parses")
        .model;
    let diags = check_model_data(&model, &second_dose_pop(1, -0.1));
    let hit = find(&diags, "E_ABSORPTION_FRACTION");
    for want in ["compartment 1 ", "sum to 0.9 ", "dose 2 at TIME=2"] {
        assert!(hit.message.contains(want), "must contain {want:?}: {}", hit.message);
    }
}

/// **#1574 row 6.** `fit()` on six subjects whose dose 2 goes into `central` at
/// `MTT = −9`: not refused, and OFV, θ and SE are bit-identical to the in-domain
/// time-varying control (`MTT = 0.5`) under FOCEI with the covariance step. The fit runs
/// the analytic inner and outer gradients, so the dual path is the one asserted.
///
/// Tier 2: three outer iterations, no convergence loop. Dies if the domain loop loses its
/// compartment filter (the fit refuses).
#[test]
fn fit_ignores_an_absorption_parameter_out_of_domain_only_at_a_dose_into_another_compartment() {
    use ferx_core::{fit, EstimationMethod, FitOptions};
    let model = parse_full_model(&TV_COV_TRANSIT_MODEL.replace("~ 0.0 FIX", "~ 0.09"))
        .expect("the TV-covariate transit model parses")
        .model;
    let scale = [0.8, 1.1, 0.95, 1.2, 0.9, 1.05];
    let pop_at = |wt2: f64| {
        let subjects = (0..6)
            .map(|i| {
                let mut s = second_dose_subject(&(i + 1).to_string(), 2, wt2);
                s.observations = preds(&model, &second_dose_pop(2, 0.5))
                    .iter()
                    .enumerate()
                    .map(|(j, p)| p * scale[i] * (1.0 + 0.03 * (j as f64 - 1.0)))
                    .collect();
                s
            })
            .collect();
        Population { subjects, ..second_dose_pop(2, wt2) }
    };
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        outer_maxiter: 3,
        run_covariance_step: true,
        ..FitOptions::default()
    };
    let bad = fit(&model, &pop_at(10.0), &model.default_params, &opts)
        .expect("a dose into `central` never reads the depot's `MTT`");
    let ctl = fit(&model, &pop_at(0.5), &model.default_params, &opts).expect("control fits");
    assert_eq!(
        (bad.gradient_method_inner.as_str(), bad.gradient_method_outer.as_str()),
        ("analytic", "analytic"),
        "the assertion is meant to cover the dual path"
    );
    let se = |r: &ferx_core::types::FitResult| r.se_theta.as_deref().map(bits);
    assert!(se(&ctl).is_some(), "the covariance step must run: {:?}", ctl.warnings);
    assert_eq!(
        (bad.ofv.to_bits(), bits(&bad.theta), se(&bad)),
        (ctl.ofv.to_bits(), bits(&ctl.theta), se(&ctl)),
        "OFV/θ/SE must be bit-identical: {} {:?} vs {} {:?}",
        bad.ofv,
        bad.theta,
        ctl.ofv,
        ctl.theta
    );
}
