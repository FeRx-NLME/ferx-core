//! Tier-1 tests for the post-fit ODE-solver diagnostics warning (#1080 Part B item 2).
//!
//! Before this, no production path reported solver statistics at all:
//! `ode_predictions_with_solver_stats` had no caller outside the test suite, so a model whose
//! segments `auto` escalated — or, worse, escalated and then had the escalation *rejected* —
//! finished with a clean-looking fit and no way for the user to know. These tests pin both the
//! message construction and the end-to-end wiring, because the wiring is the part that was
//! missing.
use super::*;
use crate::ode::OdeSolverStats;
use crate::parser::model_parser::parse_model_string;

/// A rapid-equilibrium two-state model: the exchange rate `KFAST` sets `|Re λ|max`, so the
/// same source is a stiff or a benign fixture depending on one theta.
///
/// The elimination saturates at a `Km` (1e6) far above any amount the dose produces, keeping the
/// system structurally nonlinear: these tests observe the *integrator's* decisions, and a linear
/// RHS is propagated exactly by the matrix exponential instead (#852), with no stiffness to
/// detect and no steps to count.
fn two_state_model(kfast: f64) -> CompiledModel {
    let src = format!(
        r#"
[parameters]
  theta TVCL(1.0, 0.1, 50.0)
  theta TVV(10.0, 1.0, 500.0)
  theta KFAST({kfast}, 1e-6, 1e6)
  omega ETA_CL ~ 0.04
  sigma PROP ~ 0.04
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KF = KFAST
[structural_model]
  ode(obs_cmt=central, states=[central, periph])
[odes]
  d/dt(central) = -(CL / V) * central / (1 + central / 1e6) - KF * central + KF * periph
  d/dt(periph)  = KF * central - KF * periph
[error_model]
  DV ~ proportional(PROP)
"#
    );
    parse_model_string(&src).expect("parse")
}

fn subject(id: &str, scale: f64) -> Subject {
    let obs_times = vec![0.5, 2.0, 8.0, 24.0];
    let observations = obs_times.iter().map(|t| scale * 50.0 / (1.0 + t)).collect();
    Subject {
        id: id.into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times,
        observations,
        obs_cmts: vec![1, 1, 1, 1],
        cens: vec![0; 4],
        ..Default::default()
    }
}

fn population() -> Population {
    Population {
        subjects: vec![subject("1", 1.0), subject("2", 1.2)],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

/// One outer iteration is enough — the warning is built from the post-fit prediction pass,
/// not from the optimizer's history.
fn one_iteration_opts() -> FitOptions {
    FitOptions { outer_maxiter: 1, run_covariance_step: false, ..Default::default() }
}

fn ode_solver_entry(result: &FitResult) -> Option<&WarningEntry> {
    result.warnings_structured.iter().find(|e| e.category == WarningCode::OdeSolver)
}

// ── message construction ─────────────────────────────────────────────────────

#[test]
fn a_clean_solve_produces_no_warning() {
    let stats = OdeSolverStats {
        attempted_steps: 400,
        accepted_steps: 380,
        rejected_steps: 20,
        ..Default::default()
    };
    assert!(ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions
    )
    .is_none());
}

#[test]
fn an_escalation_that_worked_is_reported_as_info() {
    let stats = OdeSolverStats {
        attempted_steps: 400,
        accepted_steps: 400,
        auto_stiff_segments: 240,
        ..Default::default()
    };
    let (msg, entry) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a note");
    assert!(msg.contains("240"), "{msg}");
    assert_eq!(entry.severity, WarningSeverity::Info);
    assert_eq!(entry.category, WarningCode::OdeSolver);
    assert_eq!(entry.details.as_ref().unwrap()["auto_stiff_segments"], serde_json::json!(240));
}

/// A mid-segment switch (#1080 Part C) is reported as a clause on the escalation note, not as
/// a problem of its own: `auto` deciding late is what the feature is for on a model whose
/// stiffness only appears after a dose. What the note has to say is that the decision was taken
/// part-way through, because it changes how the step counters above it read.
#[test]
fn a_mid_segment_switch_is_reported_on_the_escalation_note() {
    let stats = OdeSolverStats {
        attempted_steps: 400,
        accepted_steps: 400,
        auto_stiff_segments: 12,
        auto_switched_segments: 9,
        ..Default::default()
    };
    let (msg, entry) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a note");
    assert_eq!(entry.severity, WarningSeverity::Info);
    // Spelled out in full, not by fragment: a line-continuation left unescaped inside the
    // clause's literal collapses into a run of indentation that only the whole sentence sees.
    assert!(
        msg.contains(
            "9 of them changed stepper part-way through the segment, because a mid-segment \
             re-probe disagreed with the verdict the segment started on (ode_auto_switch)."
        ),
        "{msg}"
    );
    assert!(!msg.contains("  "), "no run of blank space may reach a user: {msg}");
    assert_eq!(entry.details.as_ref().unwrap()["auto_switched_segments"], serde_json::json!(9));
}

/// …and a fit that switched *and* did not integrate cleanly says both: the switch clause rides
/// the warning too, so the counters it explains are never presented without it.
///
/// It gets its own wording there. The warning's body is a list of clamped steps and abandoned
/// segments, so the info note's "N of them" would attach to whichever clause happened to come
/// last and read as "9 of the clamped steps".
#[test]
fn a_switch_is_reported_alongside_an_unclean_solve() {
    let stats = OdeSolverStats {
        min_step_clamped_steps: 12,
        auto_stiff_segments: 12,
        auto_switched_segments: 9,
        ..Default::default()
    };
    let (msg, entry) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a warning");
    assert_eq!(entry.severity, WarningSeverity::Warning);
    assert!(
        msg.contains(
            "9 segment(s) changed stepper part-way through, because a mid-segment re-probe \
             disagreed with the verdict the segment started on (ode_auto_switch)."
        ),
        "{msg}"
    );
    assert!(!msg.contains("of them"), "the warning body gives \"of them\" no antecedent: {msg}");
    assert!(!msg.contains("  "), "no run of blank space may reach a user: {msg}");
    assert_eq!(classify_warning(&msg).category, WarningCode::OdeSolver);
}

/// A rejected escalation is the actionable one: the stiff attempt failed and the explicit
/// re-solve repaired it, so the advice names the explicit method and never sends the user to a
/// stiff one, which has no fallback (#3158: it used to recommend `rodas5p`, which fails the same
/// way). Here 237 escalations kept their stiff solution, so pinning `rk45` for the whole run is
/// *not* advised (#3158 review): the message says to keep `auto`. Mutations that redden it:
/// restore the old `rodas5p` recommendation; drop the `kept == 0` gate.
#[test]
fn a_rejected_escalation_is_a_warning_that_names_the_explicit_method() {
    let stats = OdeSolverStats {
        min_step_clamped_steps: 12,
        auto_stiff_segments: 240,
        auto_stiff_rejected: 3,
        ..Default::default()
    };
    let (msg, entry) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a warning");
    assert_eq!(entry.severity, WarningSeverity::Warning);
    assert_eq!(entry.category, WarningCode::OdeSolver);
    assert!(msg.contains("3 of 240"), "{msg}");
    assert!(msg.contains("the stiff method it picked could not integrate them"), "{msg}");
    assert!(msg.contains("rk45, which auto fell back to, integrated them."), "{msg}");
    assert!(msg.contains("Keep ode_method = auto rather than naming rk45"), "{msg}");
    assert!(msg.contains("the stiff solution of the other 237 escalation(s)"), "{msg}");
    assert!(!msg.contains("gives the same result"), "{msg}");
    assert!(msg.contains("is not the remedy"), "{msg}");
    for stiff in ["rodas5p", "rosenbrock23", "rodas4"] {
        assert!(!msg.contains(&format!("ode_method = {stiff}")), "{stiff}: {msg}");
    }
    assert!(!msg.contains("next thing to try"), "{msg}");
    assert!(msg.contains("clamped at the minimum step size"), "{msg}");
    // The free-text classifier must reach the same code, so a caller that only sees
    // `FitResult.warnings` and re-classifies still gets `ode_solver`.
    assert_eq!(classify_warning(&msg).category, WarningCode::OdeSolver);
}

/// The other side of the `kept == 0` gate (#3158 review): when every escalation was rejected,
/// `auto`'s whole result is the `rk45` re-solve, so naming `rk45` reproduces it and the message
/// says so, without the keep-`auto` advice. Mutation that reddens it: drop the gate either way.
#[test]
fn every_escalation_rejected_recommends_pinning_the_explicit_method() {
    let stats =
        OdeSolverStats { auto_stiff_segments: 4, auto_stiff_rejected: 4, ..Default::default() };
    let (msg, _) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a warning");
    assert!(msg.contains("4 of 4"), "{msg}");
    assert!(
        msg.contains("integrated them, so naming ode_method = rk45 gives the same result"),
        "{msg}"
    );
    assert!(!msg.contains("Keep ode_method = auto"), "{msg}");
    for stiff in ["rodas5p", "rosenbrock23", "rodas4"] {
        assert!(!msg.contains(&format!("ode_method = {stiff}")), "{stiff}: {msg}");
    }
}

/// The guard cannot repair a segment when its explicit re-solve fails too. This is more severe
/// than an ordinary rejected escalation: the caller received the failed fallback because there
/// is no third solve, and the warning must say that plainly (#1080 review follow-up).
#[test]
fn a_failed_explicit_fallback_reports_that_both_attempts_failed() {
    let stats = OdeSolverStats {
        auto_stiff_segments: 3,
        auto_stiff_rejected: 1,
        auto_fallback_failed: 1,
        unfinished_segments: 2,
        discarded_unfinished_segments: 1,
        ..Default::default()
    };
    let (msg, entry) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a warning");
    assert_eq!(entry.severity, WarningSeverity::Warning);
    assert!(msg.contains("1 segment(s) had both attempts fail"), "{msg}");
    // Nothing was repaired, so nothing may claim the explicit re-solve integrated it (#3158).
    assert!(!msg.contains("which auto fell back to"), "{msg}");
    // Self-contained: the clause must not lean on the `rejected` clause happening to precede it.
    assert!(!msg.contains("of those explicit re-solves"), "{msg}");
    assert!(msg.contains("1 returned segment(s) stopped"), "{msg}");
    let details = entry.details.as_ref().unwrap();
    assert_eq!(details["auto_fallback_failed"], serde_json::json!(1));
    assert_eq!(details["kept_unfinished_segments"], serde_json::json!(1));
}

#[test]
fn an_unfinished_named_solve_is_warned_without_an_auto_rejection() {
    let stats = OdeSolverStats {
        attempted_steps: 10,
        accepted_steps: 10,
        unfinished_segments: 1,
        ..Default::default()
    };
    let opts = FitOptions { ode_method: crate::ode::OdeMethod::Rk45, ..Default::default() };
    let (msg, entry) =
        ode_solver_diagnostics_warning(&stats, &opts, SolverStatsPhase::PostfitPredictions)
            .expect("a warning");
    assert_eq!(entry.severity, WarningSeverity::Warning);
    assert!(msg.contains("1 returned segment(s) stopped"), "{msg}");
    assert!(!msg.contains("stiff escalation"), "{msg}");
}

/// `stiff_aborted_segments` is a subset of `unfinished_segments` by construction — the budgeted
/// abort only fires while `t < tf`. The warning's clauses must partition the damaged segments,
/// so a reader who adds them up gets the number of segments rather than twice it (#1080 review).
#[test]
fn an_abandoned_segment_is_not_also_reported_as_an_unfinished_one() {
    let stats =
        OdeSolverStats { unfinished_segments: 3, stiff_aborted_segments: 3, ..Default::default() };
    let opts = FitOptions { ode_stiff_abort_after: Some(5), ..Default::default() };
    let (msg, entry) =
        ode_solver_diagnostics_warning(&stats, &opts, SolverStatsPhase::PostfitPredictions)
            .expect("a warning");
    assert!(msg.contains("3 segment(s) were abandoned early"), "{msg}");
    assert!(
        !msg.contains("returned segment(s) stopped"),
        "the abort clause already reports all three: {msg}"
    );
    // The raw roll-up stays in the payload; the docs say it is not disjoint from the abort count.
    let details = entry.details.as_ref().unwrap();
    assert_eq!(details["kept_unfinished_segments"], serde_json::json!(3));
    assert_eq!(details["stiff_aborted_segments"], serde_json::json!(3));
}

/// One unfinished segment beyond the abandoned ones still earns its own clause, and names the
/// causes an abort clause would not explain.
#[test]
fn an_unfinished_segment_beyond_the_abandoned_ones_is_still_reported() {
    let stats =
        OdeSolverStats { unfinished_segments: 3, stiff_aborted_segments: 2, ..Default::default() };
    let (msg, _) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a warning");
    assert!(msg.contains("1 returned segment(s) stopped"), "{msg}");
    assert!(msg.contains("ode_max_steps"), "{msg}");
}

#[test]
fn an_abort_names_the_budget_that_caused_it() {
    let stats = OdeSolverStats {
        min_step_clamped_steps: 8,
        stiff_aborted_segments: 4,
        ..Default::default()
    };
    let opts = FitOptions {
        ode_method: crate::ode::OdeMethod::Rodas4,
        ode_stiff_abort_after: Some(2),
        ..Default::default()
    };
    let (msg, entry) =
        ode_solver_diagnostics_warning(&stats, &opts, SolverStatsPhase::PostfitPredictions)
            .expect("a warning");
    assert!(msg.contains("ode_stiff_abort_after = 2"), "{msg}");
    assert!(msg.contains("4 segment(s)"), "{msg}");
    // The method the user actually asked for is named, so the advice is not about `auto`.
    assert!(msg.contains("ode_method = rodas4"), "{msg}");
    assert_eq!(entry.details.as_ref().unwrap()["stiff_aborted_segments"], serde_json::json!(4));
}

/// Review follow-up (#1080): a rejected escalation must not be reported as clamped steps. The
/// guard re-solved the segment explicitly, so the trajectory the caller received was not the
/// clamped one — and since a stall *is* the rejection trigger, every rejection would otherwise
/// carry that false claim.
#[test]
fn a_rejected_escalations_clamps_are_not_reported_as_the_results() {
    let stats = OdeSolverStats {
        min_step_clamped_steps: 12,
        discarded_clamped_steps: 12,
        auto_stiff_segments: 240,
        auto_stiff_rejected: 3,
        ..Default::default()
    };
    let (msg, entry) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a warning");
    assert!(
        !msg.contains("clamped at the minimum step size"),
        "no clamp survived into a returned trajectory: {msg}"
    );
    assert!(msg.contains("3 of 240"), "{msg}");
    assert_eq!(entry.details.as_ref().unwrap()["kept_clamped_steps"], serde_json::json!(0));

    // …and a clamp in the *kept* solve still is reported, alongside the rejection.
    let with_kept =
        OdeSolverStats { min_step_clamped_steps: 14, discarded_clamped_steps: 12, ..stats };
    let (msg, _) = ode_solver_diagnostics_warning(
        &with_kept,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a warning");
    assert!(msg.contains("2 step(s) clamped"), "{msg}");
}

/// The informational note must re-classify as `Info`, not be promoted to a `Warning`, when a
/// consumer only has the plain message text (reading back a `{model}-fit.yaml`).
#[test]
fn the_escalation_note_keeps_its_severity_through_classification() {
    let stats = OdeSolverStats { auto_stiff_segments: 7, ..Default::default() };
    let (msg, entry) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a note");
    assert_eq!(entry.severity, WarningSeverity::Info);
    let reclassified = classify_warning(&msg);
    assert_eq!(reclassified.severity, WarningSeverity::Info);
    assert_eq!(reclassified.category, WarningCode::OdeSolver);
}

/// The stats scope has to cover the closed-form absorption models too: they carry no
/// `ode_spec`, but their TV-covariate / `TIME` / IOV / SS subjects integrate the ODE twin,
/// which `sync_ode_solver_opts` configures with the same solver options.
#[test]
fn the_solver_scope_gate_covers_the_absorption_ode_twin() {
    let ode = two_state_model(1.0);
    assert!(integrates_odes(&ode));

    let transit = parse_model_string(
        r#"
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV(40.0, 1.0, 500.0)
  theta TVMTT(1.0, 0.01, 24.0)
  theta TVN(3.0, 0.1, 50.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.04
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  MTT = TVMTT
  NN  = TVN
[structural_model]
  pk one_cpt_transit(cl=CL, v=V, n=NN, mtt=MTT)
[error_model]
  DV ~ proportional(PROP)
"#,
    )
    .expect("parse");
    assert!(transit.ode_spec.is_none(), "the fixture must be the closed form, not an ODE model");
    assert!(transit.absorption_ode_equivalent.is_some(), "the fixture must carry a twin");
    assert!(
        integrates_odes(&transit),
        "a model that integrates only through its twin still has solver statistics"
    );
}

// ── end-to-end wiring ────────────────────────────────────────────────────────

/// The wiring test: a stiff ODE model fitted through `fit()` must come back *saying* that
/// `auto` escalated. This is the half that did not exist before #1080 — the counters were
/// already correct, and entirely invisible.
#[test]
fn a_stiff_ode_fit_reports_the_solver_decisions() {
    let model = two_state_model(1000.0);
    let pop = population();
    let result = fit(&model, &pop, &model.default_params, &one_iteration_opts()).expect("fit");

    let entry = ode_solver_entry(&result).expect("an ode_solver warning");
    let escalated = entry.details.as_ref().unwrap()["auto_stiff_segments"].as_u64().unwrap();
    assert!(escalated > 0, "the probe should have escalated: {entry:?}");
    assert!(
        result.warnings.iter().any(|w| w.contains("W_ODE_SOLVER_")),
        "the plain-text warnings must carry it too: {:?}",
        result.warnings
    );
    // #3206: a model file's `ode_reltol` pin, with the caller's options at their default, names
    // the stiff method that tolerance escalates to (rodas5p at 1e-10, not 1e-4's rodas4).
    let mut model = model;
    model.ode_spec.as_mut().unwrap().solver_opts.reltol = 1e-10;
    let result = fit(&model, &pop, &model.default_params, &one_iteration_opts()).expect("fit");
    let note = &ode_solver_entry(&result).expect("an ode_solver warning").message;
    assert!(note.contains("ode_method = rodas5p"), "{note}");
    // …and a caller's own `ode_reltol` wins over the pin, as it does in the integrator.
    let opts = FitOptions { ode_reltol: 1e-6, ..one_iteration_opts() };
    let result = fit(&model, &pop, &model.default_params, &opts).expect("fit");
    let note = &ode_solver_entry(&result).expect("an ode_solver warning").message;
    assert!(note.contains("ode_method = rodas4"), "{note}");
}

/// …and a model the probe reads as non-stiff stays silent, so the diagnostic does not become
/// noise every ODE fit prints.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_benign_ode_fit_reports_nothing() {
    let model = two_state_model(0.1);
    let pop = population();
    let result = fit(&model, &pop, &model.default_params, &one_iteration_opts()).expect("fit");

    assert!(
        ode_solver_entry(&result).is_none(),
        "unexpected solver warning: {:?}",
        result.warnings
    );
}

/// A jet-only rejection gets its own clause, because its remedy is not the one an ordinary
/// rejection carries (#1204). "Name a different stiff method" is useless here — the stiff
/// method integrated fine; what failed is that the trajectory reached a magnitude the
/// sensitivities cannot represent.
#[test]
fn a_jet_rejection_says_the_derivatives_overflowed_not_that_the_method_failed() {
    let stats = OdeSolverStats {
        auto_stiff_segments: 12,
        auto_stiff_rejected: 2,
        auto_stiff_rejected_jets: 2,
        auto_fallback_failed: 2,
        ..Default::default()
    };
    let (msg, entry) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a warning");
    assert_eq!(entry.severity, WarningSeverity::Warning);
    assert!(msg.contains("2 segment(s) of the analytic-sensitivity solve were discarded"), "{msg}");
    assert!(msg.contains("units and scaling"), "{msg}");
    assert!(msg.contains("naming a different ode_method will not help"), "{msg}");
    // The count comes from a different sweep than the escalation counts, so the clause must
    // not phrase itself as a subset of them.
    assert!(!msg.contains("of those"), "{msg}");
    // Beside an ordinary rejection (here also a failed fallback) the solver-knob advice is
    // still true of those segments, so it stays — the other side of the #1347 gate.
    assert!(msg.contains("onsider a different ode_method"), "{msg}");
    // A clause literal wrapped without `\` continuations reaches the user as runs of
    // indentation. This is what caught it (#1207 review); every clause here is checked.
    assert!(!msg.contains("  "), "no run of blank space may reach a user: {msg}");
    let details = entry.details.as_ref().unwrap();
    assert_eq!(details["auto_stiff_rejected_jets"], serde_json::json!(2));
    assert_eq!(classify_warning(&msg).category, WarningCode::OdeSolver);
}

/// A jet rejection on an otherwise clean fit still warns. The prediction pass can be spotless
/// — it is a different solve — so `unclean` has to count this counter or the one failure only
/// a dual sensitivity solve can see would be reported as an `Info` escalation note.
#[test]
fn a_jet_rejection_alone_is_a_warning_not_an_info_note() {
    let stats = OdeSolverStats {
        auto_stiff_segments: 4,
        auto_stiff_rejected_jets: 1,
        ..Default::default()
    };
    let (msg, entry) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a warning");
    assert_eq!(entry.severity, WarningSeverity::Warning, "{msg}");
    assert!(msg.contains("analytic-sensitivity solve"), "{msg}");
    // The jet clause says a different ode_method will not help; the general solver-knob
    // advice must not follow it and say the opposite (#1347).
    assert!(msg.contains("will not help"), "{msg}");
    assert!(!msg.contains("onsider a different ode_method"), "{msg}");
    assert!(!msg.contains("ode_reltol"), "{msg}");
}

/// The clause stays out of the way of an ordinary rejection, which is the common case: a
/// stiff solve the guard threw out on a `min_dt` stall has nothing to do with jets, and
/// telling that user to check their units would be a wrong lead.
#[test]
fn an_ordinary_rejection_carries_no_jet_clause() {
    let stats = OdeSolverStats {
        auto_stiff_segments: 12,
        auto_stiff_rejected: 2,
        min_step_clamped_steps: 5,
        discarded_clamped_steps: 5,
        ..Default::default()
    };
    let (msg, entry) = ode_solver_diagnostics_warning(
        &stats,
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a warning");
    assert!(!msg.contains("analytic-sensitivity solve"), "{msg}");
    assert!(msg.contains("rodas5p"), "{msg}");
    assert!(!msg.contains("will not help"), "the two remedies must never both appear: {msg}");
    assert!(!msg.contains("  "), "no run of blank space may reach a user: {msg}");
    let details = entry.details.as_ref().unwrap();
    assert_eq!(details["auto_stiff_rejected_jets"], serde_json::json!(0));
}

/// Why `fit()` runs no sensitivity sweep for `auto_stiff_rejected_jets` (#3076), stated as a
/// test: the derivative solves are compiled plans, and a plan's ODE loop integrates on the
/// value lane, where the jet clause cannot fire. The fixture is the `stiffness_tests.rs` #1204
/// repro as a model — a fast mode that makes `auto` escalate, and `u' = P·u` driven to
/// `6e303`, whose η-Hessian `(Pt)²·u` overflows while its value does not. The plan's solve
/// escalates and its Hessian is unusable, yet no jet rejection is counted.
///
/// If this ever fails on the counter, a plan has learned to take the jet decision, and
/// `fit_inner` must collect the counter again (the removed sweep ran exactly this solve, per
/// subject, at the estimates). The direct dual solve still takes it:
/// `auto_rejects_an_escalation_whose_jets_overflowed_while_its_values_did_not`.
#[test]
fn the_plan_sensitivity_solve_cannot_take_the_jet_decision() {
    let model = parse_model_string(
        r#"
[parameters]
  theta TVP(3.5, 0.1, 10.0)
  omega ETA_P ~ 0.04
  sigma PROP ~ 0.04
[individual_parameters]
  P = TVP * exp(ETA_P)
[structural_model]
  ode(obs_cmt=grow, states=[fast, grow])
[odes]
  init(fast) = 1
  init(grow) = 1
  d/dt(fast) = -100 * fast / (1 + fast * 1e-12)
  d/dt(grow) = grow * P
[error_model]
  DV ~ proportional(PROP)
[fit_options]
  ode_reltol = 1e-2
  ode_abstol = 1e-2
"#,
    )
    .expect("parse");
    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 0.0, 1, 0.0, false, 0.0)],
        obs_times: vec![200.0],
        observations: vec![1e300],
        obs_cmts: vec![2],
        cens: vec![0],
        ..Default::default()
    };
    let params = model.default_params.clone();
    assert!(crate::sens::provider::analytic_outer_gradient_available(&model));
    let scope = crate::ode::solver::SolverStatsScope::enter();
    let h = crate::sens::ode_provider::adjoint::exact_inner_hessian_or_decline(
        &model,
        &subject,
        &params,
        &[0.0],
    );
    let stats = scope.collected();
    // The premise: the plan's solve ran, escalated, and lost its second derivatives.
    assert!(stats.auto_stiff_segments > 0, "{stats:?}");
    assert!(h.is_err(), "the η-Hessian must overflow: {h:?}");
    let pred = predict(&model, &Population { subjects: vec![subject], ..population() }, &params)
        .expect("predict");
    assert!(pred[0].pred.is_finite() && pred[0].pred > 1e300, "{:?}", pred[0].pred);
    // …and yet nothing on this path can count the jet rejection.
    assert_eq!(stats.auto_stiff_rejected_jets, 0, "{stats:?}");
    assert_eq!(stats.auto_stiff_rejected, 0, "{stats:?}");
}

/// The post-fit passes are parallel over subjects (#1329), and both things that makes fragile
/// are pinned here at once: the **counters** and the **per-subject output**, at one worker and
/// at eight.
///
/// Two assertions, and neither alone is enough:
///
/// * equality across widths would be satisfied by counters that are *zero at both* — which is
///   exactly the bug, since `SolverStatsScope` is thread-local and a caller-side scope reports
///   nothing once the work moves to workers. So the counters are asserted non-zero first, and
///   the test states which ones.
/// * non-zero counters say nothing about whether the merge is order- or width-dependent, which
///   is what the equality half covers, alongside bit-identical IPRED / IWRES / CWRES / per-
///   subject OFV. These are independent per-subject computations with no reduction, so
///   *bit*-identity is the right bar rather than a tolerance: anything looser would pass on a
///   genuine reassociation.
///
/// Eight subjects rather than the fixture's two, so four of the eight workers have real work
/// and a width-dependent merge has somewhere to show up.
#[test]
fn the_parallel_post_fit_pass_is_worker_count_independent() {
    let model = two_state_model(1000.0);
    let pop = Population {
        subjects: (0..8).map(|i| subject(&format!("{i}"), 1.0 + 0.1 * f64::from(i))).collect(),
        ..population()
    };

    let fit_on = |threads: usize| {
        let opts = FitOptions { threads: Some(threads), ..one_iteration_opts() };
        fit(&model, &pop, &model.default_params, &opts).expect("fit")
    };
    let serial = fit_on(1);
    let parallel = fit_on(8);

    let one = ode_solver_entry(&serial).expect("a stiff fixture must carry an ode_solver warning");
    let many = ode_solver_entry(&parallel).expect("…at both widths");
    let (one_details, many_details) = (
        one.details.as_ref().expect("counter payload"),
        many.details.as_ref().expect("counter payload"),
    );

    // The payload carries every `OdeSolverStats` field, so this compares the whole merge in
    // one assertion rather than a hand-picked subset that a new counter would escape.
    assert_eq!(
        one_details, many_details,
        "the merged solver counters must not depend on how many workers ran the post-fit pass"
    );

    // …and they must be counting something. `accepted_steps` is the prediction pass;
    // `auto_stiff_segments` is the escalation decision this fixture exists to trigger. A zero
    // here means the per-subject scopes deposited nothing and the equality above is `0 == 0`.
    for key in ["accepted_steps", "auto_stiff_segments"] {
        assert!(
            one_details[key].as_u64().unwrap_or(0) > 0,
            "{key} is zero, so the equality assertion above compares nothing: {one_details:?}"
        );
    }

    assert_eq!(serial.subjects.len(), parallel.subjects.len());
    for (a, b) in serial.subjects.iter().zip(&parallel.subjects) {
        assert_eq!(a.id, b.id, "subject order must be preserved");
        assert_eq!(a.ipred, b.ipred, "IPRED for subject {}", a.id);
        assert_eq!(a.pred, b.pred, "PRED for subject {}", a.id);
        assert_eq!(a.iwres, b.iwres, "IWRES for subject {}", a.id);
        assert_eq!(a.cwres, b.cwres, "CWRES for subject {}", a.id);
        assert_eq!(
            a.ofv_contribution.to_bits(),
            b.ofv_contribution.to_bits(),
            "per-subject OFV for subject {}",
            a.id
        );
    }
}

// ── abandoned non-finite timelines (#1234) ───────────────────────────────────
//
// Before this, the three states below were one counter reading. Measured at `cf32e1fd` on
// the `two_state_model(1.0)` fixture inside a `SolverStatsScope`: a normal subject read
// `attempted/accepted/rejected = 7/7/0`, while a non-finite timeline, a subject with no
// records, and a subject with one observation at `t = 0` all read `0/0/0` — returning
// `[NaN; 4]`, `[]` and `[0.0]` respectively. The first of those three is a fit whose
// predictions are `NaN` by construction; the other two are ordinary.

/// A subject with a `NaN` dose **time**, which is how this reaches the engines at all:
/// `check_model_data` passes it, because #1286 checks dose *attributes* (`ALAG`/`F`/`D`/`R`)
/// and not record times.
fn nan_dose_time_subject(id: &str) -> Subject {
    let mut s = subject(id, 1.0);
    s.doses = vec![DoseEvent::new(f64::NAN, 100.0, 1, 0.0, false, 0.0)];
    s
}

/// Nothing to integrate: no doses, no observations.
fn no_records_subject() -> Subject {
    let mut s = subject("empty", 1.0);
    s.doses = Vec::new();
    s.obs_times = Vec::new();
    s.observations = Vec::new();
    s.obs_cmts = Vec::new();
    s.cens = Vec::new();
    s
}

/// Nothing to integrate *over*: one observation at the integration start.
fn one_obs_at_zero_subject() -> Subject {
    let mut s = subject("one", 1.0);
    s.doses = Vec::new();
    s.obs_times = vec![0.0];
    s.observations = vec![1.0];
    s.obs_cmts = vec![1];
    s.cens = vec![0];
    s
}

/// Counters collected while `f` runs, through the ordinary thread-local scope production
/// uses (`api::postfit`, one per subject task), not through
/// `ode_predictions_with_solver_stats` — which has no production caller and so could be
/// "fixed" without reaching a user.
fn stats_of<R>(f: impl FnOnce() -> R) -> (OdeSolverStats, R) {
    let scope = crate::ode::solver::SolverStatsScope::enter();
    let out = f();
    (scope.collected(), out)
}

fn static_walk(subj: &Subject) -> (OdeSolverStats, Vec<f64>) {
    let model = two_state_model(1.0);
    let ode = model.ode_spec.as_ref().expect("ode model");
    let theta = &model.default_params.theta;
    let pk = [1.0, 10.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    stats_of(|| crate::ode::ode_predictions(ode, &pk, theta, &[0.0], subj))
}

/// T1 — the three-way straddle on the **static dense** walk
/// (`ode_predictions` → `ode_predictions_with_extra_breaks_and_stats`).
///
/// The straddle is the assertion: an abandoned walk and a walk with nothing to do are
/// different states of the world, so a counter that cannot separate them is not reporting
/// the first one. All three arms are checked in one test because pinning only the abandoned
/// arm would pass just as well on a counter that fires on every subject.
///
/// Mutation (run): delete the `record_abandoned_non_finite_timeline()` call in
/// `ode_predictions_with_extra_breaks_and_stats` → the abandoned arm reads 0 and the first
/// assert fires, naming the static walk. T2 stays green under it.
#[test]
fn the_static_walk_separates_an_abandoned_timeline_from_nothing_to_integrate() {
    let (abandoned, preds) = static_walk(&nan_dose_time_subject("bad"));
    // `.all()` is vacuously true on an empty `preds`, and "the walk bails before recording
    // observations" is the state under test — so the length is asserted before the premise.
    assert_eq!(preds.len(), 4, "the fixture must have observations: {preds:?}");
    assert!(
        preds.iter().all(|p| p.is_nan()),
        "static walk: the fixture must actually be abandoned (NaN predictions), got {preds:?}"
    );
    assert_eq!(
        abandoned.abandoned_non_finite_timeline, 1,
        "static walk: a non-finite timeline must be recorded as abandoned, not left \
         indistinguishable from a subject with nothing to integrate — got {abandoned:?}"
    );
    assert_eq!(
        abandoned.attempted_steps, 0,
        "static walk: nothing was integrated, so the step counters must stay zero — that is \
         the whole reason this counter has to exist: {abandoned:?}"
    );

    let (empty, preds) = static_walk(&no_records_subject());
    assert!(preds.is_empty(), "no-records fixture returned {preds:?}");
    assert_eq!(
        empty.abandoned_non_finite_timeline, 0,
        "static walk: a subject with no records was not abandoned — its timeline is orderable, \
         there is simply nothing on it: {empty:?}"
    );

    let (at_zero, preds) = static_walk(&one_obs_at_zero_subject());
    assert_eq!(preds.len(), 1, "one-obs fixture returned {preds:?}");
    assert!(
        preds[0].is_finite(),
        "one-obs fixture must be a finite reading of the initial state, got {preds:?}"
    );
    assert_eq!(
        at_zero.abandoned_non_finite_timeline, 0,
        "static walk: a single observation at t=0 was not abandoned: {at_zero:?}"
    );
}

/// T2 — the same straddle on the **event-driven** walk (`ode_predictions_event_driven`), the
/// engine a TV-covariate / lagtime / IOV / reset subject routes to.
///
/// Its own site, mutated on its own: a fixture that reaches only the dense engine cannot see
/// this one, and the two guards return through different code (`(predictions, chz_states)`
/// there, a bare `predictions` here) with a differently-spelled predicate
/// (`times_have_non_finite` over `(time, kind, idx)` tuples).
///
/// Mutation (run): delete the `record_abandoned_non_finite_timeline()` call in
/// `ode_predictions_event_driven` → the first assert fires, naming the event-driven walk.
/// T1 stays green under it.
#[test]
fn the_event_driven_walk_separates_an_abandoned_timeline_from_nothing_to_integrate() {
    let model = two_state_model(1.0);
    let ode = model.ode_spec.as_ref().expect("ode model");
    let mut pk = PkParams::default();
    pk.values[crate::types::PK_IDX_CL] = 1.0;
    pk.values[crate::types::PK_IDX_V] = 10.0;

    let run = |subj: &Subject| {
        let dose_pk = vec![pk; subj.doses.len()];
        let obs_pk = vec![pk; subj.obs_times.len()];
        stats_of(|| {
            crate::ode::ode_predictions_event_driven(
                ode,
                subj,
                &[],
                &[],
                &dose_pk,
                &obs_pk,
                &[],
                &[],
            )
        })
    };

    let (abandoned, preds) = run(&nan_dose_time_subject("bad"));
    // As T1: `.all()` on an empty `preds` asserts nothing.
    assert_eq!(preds.len(), 4, "the fixture must have observations: {preds:?}");
    assert!(
        preds.iter().all(|p| p.is_nan()),
        "event-driven walk: the fixture must actually be abandoned, got {preds:?}"
    );
    assert_eq!(
        abandoned.abandoned_non_finite_timeline, 1,
        "event-driven walk: a non-finite timeline must be recorded as abandoned here too — \
         this engine has its own guard and its own return, and a fixture that reaches only \
         the dense engine cannot see it: {abandoned:?}"
    );
    assert_eq!(
        abandoned.attempted_steps, 0,
        "event-driven walk: nothing was integrated, so the step counters must stay zero: \
         {abandoned:?}"
    );

    let (empty, preds) = run(&no_records_subject());
    assert!(preds.is_empty(), "no-records fixture returned {preds:?}");
    assert_eq!(
        empty.abandoned_non_finite_timeline, 0,
        "event-driven walk: a subject with no records was not abandoned: {empty:?}"
    );

    let (at_zero, preds) = run(&one_obs_at_zero_subject());
    assert_eq!(preds.len(), 1, "one-obs fixture returned {preds:?}");
    assert!(
        preds[0].is_finite(),
        "one-obs fixture must be a finite reading of the initial state, got {preds:?}"
    );
    assert_eq!(
        at_zero.abandoned_non_finite_timeline, 0,
        "event-driven walk: a single observation at t=0 was not abandoned: {at_zero:?}"
    );
}

/// T3 — the four counters that describe a segment which *started* must stay zero on an
/// abandoned walk, because no segment did.
///
/// This is the check that the new counter is being set by the guard and not fed from
/// something else: `abandoned_non_finite_timeline == 1` alone is satisfied by any expression
/// that happens to equal 1 here.
///
/// Mutation (run): set the field from `unfinished_segments` (`acc.abandoned_non_finite_timeline
/// += 1` → `= acc.unfinished_segments + 1`, or record inside the driver instead of the guard)
/// → either the count or one of the four controls moves and this fires.
#[test]
fn an_abandoned_walk_leaves_every_started_segment_counter_at_zero() {
    let (stats, _) = static_walk(&nan_dose_time_subject("bad"));
    assert_eq!(stats.abandoned_non_finite_timeline, 1, "{stats:?}");
    // All four describe a segment that began. None can fire on a walk that never called a
    // driver, so a non-zero value here means the counter above is coming from somewhere else.
    assert_eq!(stats.unfinished_segments, 0, "{stats:?}");
    assert_eq!(stats.stiff_aborted_segments, 0, "{stats:?}");
    assert_eq!(stats.discarded_clamped_steps, 0, "{stats:?}");
    assert_eq!(stats.discarded_unfinished_segments, 0, "{stats:?}");
}

/// T4 — the wiring, end to end. `fit()` on a population carrying one `NaN`-dose-time subject
/// must come back *saying so*.
///
/// Measured at `cf32e1fd`, before this change: `ofv = NaN`, five warnings, and the only
/// substantive two were about EPS shrinkage and IWRES autocorrelation. `ode_solver` was
/// `None`. Nothing named the subject, the timeline, or `NaN`.
///
/// Mutation (run): drop `|| abandoned > 0` from `unclean` in `ode_solver_diagnostics_warning`
/// → the warning is `None` again and the first assert fires.
#[test]
fn a_fit_over_an_unorderable_timeline_says_so() {
    let model = two_state_model(1.0);
    let pop = Population {
        subjects: vec![nan_dose_time_subject("bad"), subject("2", 1.2)],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    // The premise: nothing upstream rejects this population, so the diagnostic is the only
    // thing that can report it (#1286 checks dose attributes, not record times).
    assert!(
        crate::api::validation::check_model_data(&model, &pop).is_empty(),
        "the fixture must reach the engines — if a data check now rejects it, this test is \
         pinning the wrong path"
    );

    let result = fit(&model, &pop, &model.default_params, &one_iteration_opts()).expect("fit");
    let entry = ode_solver_entry(&result)
        .expect("a fit whose predictions are NaN by construction must carry an ode_solver warning");
    let abandoned =
        entry.details.as_ref().unwrap()["abandoned_non_finite_timeline"].as_u64().unwrap();
    // Exactly three, not `> 0`, and the difference is the point. Measured inside the fit's own
    // `SolverStatsScope`: the one bad subject is abandoned **three times** in the post-fit
    // sweep — twice at `ode_predictions_with_extra_breaks_and_stats` and once at
    // `ode_predictions_with_states`. A `> 0` assertion is therefore satisfied by either site
    // alone, so deleting either recorder would leave this test green (the redundant-gate hole);
    // pinning the count makes each site load-bearing here too, and it is the measurement behind
    // the message's "counts walks, not subjects" clause.
    //
    // **The count is asserted to be lane-independent**, and the test carries no feature gate
    // because of it. The three walks are `ode_predictions` and `ode_predictions_with_states`,
    // both unconditional in the post-fit sweep. The other five recorders sit on engines this
    // fixture cannot reach: the scopes are opened per subject task inside
    // `compute_subject_results` and nowhere else (#1329),
    // so `ode_dense_solve_states`' reachable callers all need a model feature this fixture does
    // not have (a markov endpoint, a hazard state, a TV-covariate model — its
    // `api/output_columns.rs` caller runs after the scope closes), the adaptive pair is
    // `simulate()`-only, and `ode_solve_until_chz_threshold` needs a `chz` slot. That, not the
    // feature flags themselves, is why `ci` and `ci,markov,nn` both read 3 (checked at
    // `335cb9e5`, both lanes SUCCESS). If a future change routes one of those into the post-fit
    // pass this number becomes lane-dependent, and the failure would read as a broken recorder
    // rather than a feature-sensitive fixture — gate the test then rather than loosening it to
    // `> 0`.
    assert_eq!(
        abandoned, 3,
        "one NaN-timeline subject is abandoned once per prediction walk the post-fit sweep \
         makes over it — measured as 3 (ode_predictions ×2, ode_predictions_with_states ×1). \
         A different number means the sweep changed which engines it drives, or a recorder \
         was dropped: {entry:?}"
    );
    assert!(
        entry.message.contains(&format!("{abandoned} solver walk(s)")),
        "the message must name the count, not only the details payload: {}",
        entry.message
    );
    assert!(
        entry.message.contains("could not be ordered"),
        "the message must say what happened: {}",
        entry.message
    );
    assert_eq!(
        entry.severity,
        WarningSeverity::Warning,
        "NaN predictions are not an informational note: {entry:?}"
    );
    // The controls again, through the real fit rather than a hand-built stats block.
    let d = entry.details.as_ref().unwrap();
    for key in [
        "unfinished_segments",
        "stiff_aborted_segments",
        "discarded_clamped_steps",
        "discarded_unfinished_segments",
    ] {
        assert_eq!(
            d[key].as_u64().unwrap(),
            0,
            "{key} must stay zero on an abandoned walk: {entry:?}"
        );
    }
    assert!(
        result.warnings.iter().any(|w| w.contains("W_ODE_SOLVER_")),
        "the plain-text warnings must carry it too: {:?}",
        result.warnings
    );
}

/// T9 — the **public** getter reports it too.
///
/// `ode_predictions_with_solver_stats` (`src/ode/predictions.rs`) is the only `pub fn` that
/// returns an `OdeSolverStats`, and it is the surface #1234 item 1 was reported against. It
/// opens no `SolverStatsScope`: it hands the engine a `&mut OdeSolverStats` out-parameter and
/// returns it. So a recorder that writes only the thread-local sink leaves *this* function
/// answering `abandoned_non_finite_timeline = 0` for a walk whose predictions are all `NaN` —
/// which is the conflation the counter exists to remove, on the public surface. Measured at
/// `335cb9e5`, before the fix: `preds` all `NaN`, every field of the returned block `0`.
///
/// Deliberately **not** wrapped in a scope: the scope route is T1's, and running this one
/// inside a scope would let the sink supply the answer and hide the out-parameter defect.
///
/// Mutation (run): drop `stats.as_deref_mut()` back to `None` at
/// `ode_predictions_with_extra_breaks_and_stats`' guard → this fires; T1–T4 stay green,
/// because they all collect through the scope.
#[test]
fn the_public_solver_stats_surface_reports_an_abandoned_walk() {
    let model = two_state_model(1.0);
    let ode = model.ode_spec.as_ref().expect("ode model");
    let theta = &model.default_params.theta;
    let pk = [1.0, 10.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];

    let (preds, stats) = crate::ode::ode_predictions_with_solver_stats(
        ode,
        &pk,
        theta,
        &[0.0],
        &nan_dose_time_subject("bad"),
    );
    assert_eq!(preds.len(), 4, "the fixture must have observations: {preds:?}");
    assert!(
        preds.iter().all(|p| p.is_nan()),
        "the fixture must actually be abandoned, got {preds:?}"
    );
    assert_eq!(
        stats.abandoned_non_finite_timeline, 1,
        "the public getter must report the abandoned walk, not hand back an all-zero block \
         that reads like a subject with nothing to integrate: {stats:?}"
    );
    assert_eq!(
        stats.attempted_steps, 0,
        "nothing was integrated, so the step counters must stay zero: {stats:?}"
    );

    // The straddle, through the same public surface: an ordinary subject must integrate and
    // record nothing. Without it a counter wired to fire on every call would pass above.
    let (preds, clean) =
        crate::ode::ode_predictions_with_solver_stats(ode, &pk, theta, &[0.0], &subject("2", 1.0));
    assert_eq!(preds.len(), 4, "the control must have observations: {preds:?}");
    assert!(
        preds.iter().all(|p| p.is_finite()),
        "the control must actually integrate, got {preds:?}"
    );
    assert_eq!(
        clean.abandoned_non_finite_timeline, 0,
        "an ordinary subject is not an abandoned walk: {clean:?}"
    );
    assert!(
        clean.attempted_steps > 0,
        "the control must actually integrate, or it separates nothing: {clean:?}"
    );
}

/// T10 — the advice must not contradict the clause it follows (#1234 review §2).
///
/// The message used to end, unconditionally, with "consider a different ode_method, a looser
/// ode_reltol / ode_abstol, or checking the parameter estimates that produce these dynamics" —
/// the last thing the user reads and the only sentence naming concrete knobs. On an abandoned
/// walk that is wrong, and `docs/model-file/ode-models.qmd` says so in this same change: no
/// solver setting fixes a timeline that cannot be ordered, because nothing was integrated.
///
/// Three arms, because the wording is now a function of *which* counters fired and a
/// single-arm test cannot see a branch:
///
/// * abandoned only → no solver-knob advice, and the lead-in must not claim an integration;
/// * an ordinary unclean integration → the knob advice, unchanged, and no abandoned advice;
/// * both → both, since the mixed case has segments the knobs really do apply to.
///
/// Mutation (run): make `solver_knob_advice` unconditional again → the first arm fires.
/// Delete `abandoned_advice` → the first and third arms fire. Make `lead` unconditional →
/// the first arm's lead-in assert fires.
#[test]
fn the_solver_knob_advice_is_attached_only_to_counters_it_applies_to() {
    const KNOBS: &str = "looser ode_reltol";
    const NOT_A_SOLVER_SETTING: &str = "not an ode_method or tolerance problem";

    let (abandoned_only, _) = ode_solver_diagnostics_warning(
        &OdeSolverStats { abandoned_non_finite_timeline: 3, ..Default::default() },
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("an abandoned walk is a warning");
    assert!(
        !abandoned_only.contains(KNOBS),
        "an abandoned walk never reached the solver, so the message must not end by \
         recommending solver settings — it contradicts the clause above it: {abandoned_only}"
    );
    assert!(
        abandoned_only.contains(NOT_A_SOLVER_SETTING),
        "…and it must say so, rather than merely omitting the advice: {abandoned_only}"
    );
    assert!(
        !abandoned_only.contains("did not integrate cleanly"),
        "the lead-in must not describe a walk that never integrated as an unclean \
         integration: {abandoned_only}"
    );

    // The control: an ordinary unclean integration keeps the advice it always had.
    let (integration_only, _) = ode_solver_diagnostics_warning(
        &OdeSolverStats {
            attempted_steps: 400,
            accepted_steps: 380,
            min_step_clamped_steps: 7,
            ..Default::default()
        },
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a clamped step is a warning");
    assert!(
        integration_only.contains(KNOBS),
        "a segment that did integrate is exactly what the solver knobs are for: \
         {integration_only}"
    );
    assert!(
        !integration_only.contains(NOT_A_SOLVER_SETTING),
        "nothing was abandoned here, so the abandoned advice must not appear: \
         {integration_only}"
    );
    assert!(
        integration_only.contains("did not integrate cleanly"),
        "the lead-in for a genuinely unclean integration is unchanged: {integration_only}"
    );

    // Both: the mixed case has segments the knobs apply to *and* walks they do not.
    let (both, _) = ode_solver_diagnostics_warning(
        &OdeSolverStats {
            attempted_steps: 400,
            accepted_steps: 380,
            min_step_clamped_steps: 7,
            abandoned_non_finite_timeline: 1,
            ..Default::default()
        },
        &FitOptions::default(),
        SolverStatsPhase::PostfitPredictions,
    )
    .expect("a warning");
    assert!(
        both.contains(KNOBS) && both.contains(NOT_A_SOLVER_SETTING),
        "the mixed case must carry both, and scope the knob advice to the segments that ran: \
         {both}"
    );
}

// ── #1539: the diverged clause and its advice gate ───────────────────────────
//
// The text input space (plan §3), one row per test leg:
//
// | input class                                   | leg                                          |
// |-----------------------------------------------|----------------------------------------------|
// | diverged only (the issue repro)               | `…_dropped_only_when_every_…`, leg 1         |
// | diverged + a separate finite unfinished one   | `…_dropped_only_when_every_…`, leg 2         |
// | diverged + a rejection the fallback repaired  | `…_dropped_only_when_every_…`, leg 3         |
// | diverged + a finite budgeted abort            | `…_dropped_only_when_every_…`, leg 4         |
// | diverged + a jet-only rejection               | `…_dropped_only_when_every_…`, leg 5         |
// | finite stop only                              | `a_finite_stop_message_is_pinned_whole`      |
// | entered non-finite, alone and after a stop    | `segments_entered_non_finite_…`              |
// | auto discarded, fallback also diverged        | leg 1 (its stats are exactly that shape)     |
// | pass label                                    | leg 1, over every phase                      |

use super::non_fit_diagnostics_tests::{
    ADVICE_A_DIVERGENCE_MUST_NOT_GET, DIVERGED_CLAUSE_SENTENCES,
};

/// The advice gate, both sides in one test so a gate stuck on either branch fails it.
///
/// Mutations that redden it: drop `only_diverged` from any of the four advice sites (leg 1);
/// make the gate unconditional — `only_diverged = diverged > 0` (legs 2, 3 and 4); drop the
/// `aborted == 0` conjunct (leg 4); add a `rejected_jets == 0` conjunct (leg 5); stop
/// subtracting `diverged` from the unfinished remainder (leg 2's partition); delete any
/// sentence of the diverged clause (leg 1, every phase).
#[test]
fn the_solver_advice_is_dropped_only_when_every_damaged_segment_diverged() {
    // Leg 1 — every damaged segment diverged. The issue's shape under `auto`: the escalation
    // was discarded, its explicit re-solve diverged too, and the steps clamped chasing it.
    let only = OdeSolverStats {
        min_step_clamped_steps: 131,
        auto_stiff_segments: 1,
        auto_stiff_rejected: 1,
        auto_fallback_failed: 1,
        unfinished_segments: 3,
        discarded_unfinished_segments: 1,
        diverged_segments: 2,
        ..Default::default()
    };
    for (phase, at, pass) in [
        (
            SolverStatsPhase::PostfitPredictions,
            "at the final estimates",
            "from the post-fit prediction pass",
        ),
        (SolverStatsPhase::Predict, "at the supplied parameters", "from this predict() pass"),
        (SolverStatsPhase::Simulate, "at the supplied parameters", "from this simulate() pass"),
        (
            SolverStatsPhase::SimulateAdaptive,
            "at the supplied parameters",
            "from this simulate_adaptive() pass",
        ),
        (
            SolverStatsPhase::SimulateUncertainty,
            "at the drawn parameter sets",
            "from this simulate_with_uncertainty() run over all parameter draws",
        ),
    ] {
        let (msg, entry) = ode_solver_diagnostics_warning(&only, &FitOptions::default(), phase)
            .expect("a warning");
        assert_eq!(entry.severity, WarningSeverity::Warning);
        for want in DIVERGED_CLAUSE_SENTENCES {
            assert!(msg.contains(want), "{phase:?}: missing {want:?}: {msg}");
        }
        assert!(msg.contains("2 returned segment(s) had a state"), "{msg}");
        assert!(msg.contains(at) && msg.contains(pass), "{phase:?}: {msg}");
        // Both attempts failing is still said — it is true — beside the divergence.
        assert!(msg.contains("1 segment(s) had both attempts fail"), "{msg}");
        assert!(msg.contains("131 step(s) clamped"), "{msg}");
        for unwanted in ADVICE_A_DIVERGENCE_MUST_NOT_GET {
            assert!(!msg.contains(unwanted), "{phase:?}: must not say {unwanted:?}: {msg}");
        }
        // The two diverged segments are not reported again as ordinary stopped ones.
        assert!(!msg.contains("returned segment(s) stopped"), "{msg}");
        assert_eq!(entry.details.as_ref().unwrap()["diverged_segments"], serde_json::json!(2));
    }

    // Leg 2 — one diverged and one finite unfinished segment: both clauses, counts that
    // partition (1 + 1 = the 2 kept unfinished), and the solver advice back for the finite one.
    let mixed = OdeSolverStats {
        min_step_clamped_steps: 4,
        unfinished_segments: 2,
        diverged_segments: 1,
        ..Default::default()
    };
    let (msg, _) =
        ode_solver_diagnostics_warning(&mixed, &FitOptions::default(), SolverStatsPhase::Predict)
            .expect("a warning");
    assert!(msg.contains("1 returned segment(s) had a state"), "{msg}");
    assert!(msg.contains("1 returned segment(s) stopped"), "{msg}");
    assert!(msg.contains("onsider a different ode_method"), "{msg}");
    assert!(msg.contains("stability-limited"), "{msg}");
    assert!(
        msg.contains("The diverged segment(s) are not an ode_method or tolerance problem"),
        "{msg}"
    );

    // Leg 3 — a divergence beside a rejected escalation that the explicit re-solve *repaired*
    // (2 rejected, 1 fallback failed): the explicit-method advice is true of the repaired one,
    // and says only of that one.
    let repaired = OdeSolverStats {
        auto_stiff_segments: 2,
        auto_stiff_rejected: 2,
        auto_fallback_failed: 1,
        unfinished_segments: 3,
        discarded_unfinished_segments: 2,
        diverged_segments: 1,
        ..Default::default()
    };
    let (msg, _) = ode_solver_diagnostics_warning(
        &repaired,
        &FitOptions::default(),
        SolverStatsPhase::Predict,
    )
    .expect("a warning");
    assert!(msg.contains("1 returned segment(s) had a state"), "{msg}");
    assert!(msg.contains("rk45, which auto fell back to, integrated 1 of them,"), "{msg}");
    assert!(msg.contains("onsider a different ode_method"), "{msg}");
    // The other side of leg 1's diagnosis gate (#1577 review, row 2): with a repaired rejection
    // present, the diagnosis is true again and must still be said.
    assert!(msg.contains("the stiff method it picked could not integrate them"), "{msg}");

    // Leg 4 — a divergence beside a finite segment cut short by `ode_stiff_abort_after`, with
    // no ordinary unfinished remainder (`2 − 1 aborted − 1 diverged = 0`). The aborted segment
    // stopped on a finite state, so the knob advice and the stability-limited reading are
    // true of it and must survive (#1577 review, row 1 — the `aborted == 0` conjunct).
    let aborted = OdeSolverStats {
        min_step_clamped_steps: 5,
        unfinished_segments: 2,
        stiff_aborted_segments: 1,
        diverged_segments: 1,
        ..Default::default()
    };
    let abort_opts = FitOptions { ode_stiff_abort_after: Some(3), ..Default::default() };
    let (msg, _) = ode_solver_diagnostics_warning(&aborted, &abort_opts, SolverStatsPhase::Predict)
        .expect("a warning");
    assert!(msg.contains("1 returned segment(s) had a state"), "{msg}");
    assert!(msg.contains("1 segment(s) were abandoned early"), "{msg}");
    assert!(!msg.contains("returned segment(s) stopped"), "{msg}");
    assert!(msg.contains("onsider a different ode_method"), "{msg}");
    assert!(msg.contains("stability-limited"), "{msg}");

    // Leg 5 — a divergence beside a jet-only rejection from a sensitivity solve. The jet
    // clause itself says a different `ode_method` will not help, so the knob advice is dropped
    // here too rather than contradicting it (#1577 review, row 1: `rejected_jets` is
    // deliberately not a conjunct of the gate).
    let jets = OdeSolverStats {
        unfinished_segments: 1,
        diverged_segments: 1,
        auto_stiff_rejected_jets: 1,
        ..Default::default()
    };
    let (msg, _) =
        ode_solver_diagnostics_warning(&jets, &FitOptions::default(), SolverStatsPhase::Predict)
            .expect("a warning");
    assert!(msg.contains("1 returned segment(s) had a state"), "{msg}");
    assert!(msg.contains("naming a different ode_method will not help"), "{msg}");
    assert!(!msg.contains("onsider a different ode_method"), "{msg}");
}

/// Segments handed a non-finite state were never integrated. Alone they are the finding (a dose
/// or an initial condition that is not finite), with no solver advice and no clamp count; after
/// a segment that ran out of steps they are its consequence, and only that segment is named, as
/// a stop and not as a divergence. Mutations: count them as diverged; subtract them from
/// nothing; report them beside the stop.
#[test]
fn segments_entered_non_finite_are_named_only_when_nothing_stopped_before_them() {
    let warn = |stats: OdeSolverStats| {
        let (opts, phase) = (FitOptions::default(), SolverStatsPhase::Predict);
        ode_solver_diagnostics_warning(&stats, &opts, phase).expect("a warning").0
    };
    let alone = OdeSolverStats {
        unfinished_segments: 3,
        entered_non_finite_segments: 3,
        ..Default::default()
    };
    let msg = warn(alone);
    assert!(msg.contains("3 segment(s) were handed a state that was already non-finite"), "{msg}");
    assert!(!msg.contains("clamped"), "{msg}");
    assert!(!msg.contains("returned segment(s)"), "{msg}");
    for unwanted in ADVICE_A_DIVERGENCE_MUST_NOT_GET {
        assert!(!msg.contains(unwanted), "must not say {unwanted:?}: {msg}");
    }
    let after = warn(OdeSolverStats { unfinished_segments: 4, ..alone });
    assert!(after.contains("1 returned segment(s) stopped"), "{after}");
    assert!(after.contains("a larger ode_max_steps"), "{after}");
    assert!(!after.contains("non-finite"), "{after}");
}

/// The fit's own line: nothing where every solve finished, both counts otherwise, the budget,
/// and what a user can change. A divergence counts on neither side. The text classifies as the
/// entry does.
#[test]
fn the_fits_unfinished_solves_line_gives_both_counts_and_the_remedy() {
    use crate::api::postfit::unfinished_solves_warning;
    let at = |unfinished, diverged| OdeSolverStats {
        unfinished_segments: unfinished,
        diverged_segments: diverged,
        ..Default::default()
    };
    assert!(unfinished_solves_warning(0, &at(0, 0), 500, true).is_none());
    assert!(unfinished_solves_warning(0, &at(2, 2), 500, true).is_none(), "divergences alone");
    for (during, stats, n, says) in [
        (7, at(0, 0), 0, "Every solve at the final estimates finished"),
        (
            7,
            at(3, 1),
            2,
            "some predictions (PRED or IPRED) of the subjects they belong to may be NaN",
        ),
        (0, at(2, 0), 2, "without its individual predictions a subject has no usable objective"),
    ] {
        let (msg, entry) =
            unfinished_solves_warning(during, &stats, 500, false).expect("a warning");
        let head = format!(
            "W_ODE_SOLVE_UNFINISHED: {during} ODE solve(s) during the fit and {n} at the final \
             estimates"
        );
        assert!(msg.starts_with(&head), "{msg}");
        let advice = [
            "ode_max_steps (500)",
            "Raise ode_max_steps",
            "loosen ode_reltol",
            "rodas5p",
            "a state reaches 0",
        ];
        for want in [says].into_iter().chain(advice) {
            assert!(msg.contains(want), "missing {want:?}: {msg}");
        }
        // The advice for FOCE's solve at η = 0 is one more sentence, there and nowhere else.
        let (foce, _) = unfinished_solves_warning(during, &stats, 500, true).expect("a warning");
        let more = " FOCE without interaction also needs the solve at eta = 0; where only that \
                    one stops, method = focei avoids it.";
        assert!(foce.contains(more) && !msg.contains("focei"), "{foce}");
        assert_eq!(foce.replace(more, ""), msg);
        for m in [&msg, &foce] {
            assert!(!m.contains('\n') && !m.contains("  "), "one line: {m}");
        }
        let details = entry.details.as_ref().unwrap();
        assert_eq!(details["unfinished_during_fit"], serde_json::json!(during));
        assert_eq!(details["unfinished_at_estimates"], serde_json::json!(n));
        let read_back = crate::types::classify_warning(&msg);
        assert_eq!(
            (read_back.severity, read_back.category),
            (entry.severity, entry.category),
            "{msg}"
        );
    }
}

/// With no divergence the message carries no divergence clause and no divergence advice. Pinned
/// whole rather than by fragment, so a stray space from the split clamp clause fails it too.
///
/// Mutations that redden it: attach the diverged advice unconditionally; drop the clamp
/// clause's `reading` half when nothing diverged.
#[test]
fn a_finite_stop_message_is_pinned_whole() {
    let stats =
        OdeSolverStats { min_step_clamped_steps: 5, unfinished_segments: 1, ..Default::default() };
    let (msg, entry) =
        ode_solver_diagnostics_warning(&stats, &FitOptions::default(), SolverStatsPhase::Predict)
            .expect("a warning");
    assert_eq!(
        msg,
        "W_ODE_SOLVER_DIAGNOSTICS: the ODE solver did not integrate cleanly at the supplied \
         parameters (ode_method = auto): 5 step(s) clamped at the minimum step size — the \
         local-error test failed and the step was accepted anyway because dt could not shrink \
         further, so those segments are stability-limited rather than accuracy-limited; 1 \
         returned segment(s) stopped before their requested end time, so every output time \
         after that point is NaN — they exhausted ode_max_steps, or could not form a step at \
         the minimum step size; segments abandoned by ode_stiff_abort_after are counted in \
         their own clause instead of this one. Counters are from this predict() pass over all \
         subjects. Consider a different ode_method, a larger ode_max_steps, a looser \
         ode_reltol / ode_abstol, or checking the parameter estimates that produce these dynamics."
    );
    assert!(!msg.contains("non-finite"), "{msg}");
    assert_eq!(entry.details.as_ref().unwrap()["diverged_segments"], serde_json::json!(0));
}

/// The abort and diverged counters are disjoint by construction (the solver counts a budgeted
/// stop on a non-finite state as a divergence), and the unfinished remainder subtracts both, so
/// a reader who adds the three clauses up gets the number of kept unfinished segments.
/// Mutation that reddens it: subtract only `aborted` from the remainder.
#[test]
fn the_unfinished_remainder_subtracts_aborted_and_diverged_segments() {
    let stats = OdeSolverStats {
        unfinished_segments: 4,
        stiff_aborted_segments: 1,
        diverged_segments: 2,
        ..Default::default()
    };
    let opts = FitOptions { ode_stiff_abort_after: Some(3), ..Default::default() };
    let (msg, _) =
        ode_solver_diagnostics_warning(&stats, &opts, SolverStatsPhase::Predict).expect("warn");
    assert!(msg.contains("2 returned segment(s) had a state"), "{msg}");
    assert!(msg.contains("1 segment(s) were abandoned early"), "{msg}");
    assert!(msg.contains("1 returned segment(s) stopped"), "{msg}");
}
