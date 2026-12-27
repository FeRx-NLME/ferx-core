use super::*;
use crate::estimation::outer_optimizer::pop_nll_opts;
use crate::types::{WarningCode, WarningSeverity};
#[allow(unused_imports)]
use ferx_model::internal::*;

fn shift(fit_ofv: f64, tight_ofv: f64) -> OdeToleranceShift {
    OdeToleranceShift {
        fit_reltol: 1e-4,
        fit_abstol: 1e-6,
        tight_reltol: 1e-5,
        tight_abstol: 1e-7,
        fit_ofv,
        tight_ofv,
        inner_tol: 1e-5,
    }
}

/// The gate straddles [`OFV_SHIFT_WARN`] on both signs, and a non-finite side warns: a
/// comparison that measured nothing is not evidence of a settled objective.
#[test]
fn the_gate_warns_past_the_threshold_on_either_side_and_on_a_non_finite_side() {
    assert!(!shift(-100.0, -100.0).not_settled());
    assert!(!shift(-100.0, -100.0 - 0.9 * OFV_SHIFT_WARN).not_settled());
    assert!(!shift(-100.0, -100.0 + 0.9 * OFV_SHIFT_WARN).not_settled());
    assert!(shift(-100.0, -100.0 - 1.1 * OFV_SHIFT_WARN).not_settled());
    assert!(shift(-100.0, -100.0 + 1.1 * OFV_SHIFT_WARN).not_settled());
    assert!(shift(-100.0, f64::NAN).not_settled());
    assert!(shift(f64::INFINITY, -100.0).not_settled());
    assert!(not_settled_warning(&shift(-100.0, -100.05)).is_none());
}

/// Every sentence of the finite-shift message, and the absence of the non-finite one.
#[test]
fn the_finite_shift_message_states_the_tolerances_the_shift_and_the_remedy() {
    let msg = not_settled_warning(&shift(-5165.3135, -5171.4432)).expect("a 6-unit shift warns");
    for clause in [
        "W_ODE_OFV_NOT_SETTLED: ",
        "re-solving the EBEs and the objective at the final estimates",
        "with ode_reltol = 1e-5 / ode_abstol = 1e-7 instead of the fit's 1e-4 / 1e-6",
        "moves the OFV by -6.1297 (-5165.3135 -> -5171.4432), more than 0.1 units",
        "the objective is not settled at the fit's ODE tolerance",
        "OFV differences of that size between models may be integration error",
        "Refit with ode_reltol / ode_abstol at most 1e-5 / 1e-7",
        "tightening until the OFV stops moving (#2994)",
    ] {
        assert!(msg.contains(clause), "missing {clause:?} in {msg}");
    }
    assert!(!msg.contains("non-finite"), "{msg}");
    let classified = crate::types::classify_warning(&msg);
    assert_eq!(classified.category, WarningCode::OdeSolver);
    assert_eq!(classified.severity, WarningSeverity::Warning);
}

/// The non-finite branch says it could not measure, not that the OFV moved.
#[test]
fn the_non_finite_message_says_the_check_could_not_measure() {
    let msg = not_settled_warning(&shift(-100.0, f64::NAN)).expect("a NaN side warns");
    assert!(msg.contains("gives a non-finite objective (-100.0000 -> NaN)"), "{msg}");
    assert!(msg.contains("could not be measured"), "{msg}");
    assert!(!msg.contains("moves the OFV"), "{msg}");
    assert!(msg.contains("Refit with ode_reltol / ode_abstol at most"), "{msg}");
    let classified = crate::types::classify_warning(&msg);
    assert_eq!(classified.category, WarningCode::OdeSolver);
}

#[test]
fn only_the_objectives_pop_nll_opts_scores_are_in_scope() {
    use EstimationMethod::*;
    for m in [Foce, FoceI, FoceGn, FoceGnHybrid, Laplace] {
        assert!(method_in_scope(m), "{m:?}");
    }
    for m in [Saem, Imp, Impmap, Bayes, Vi] {
        assert!(!method_in_scope(m), "{m:?}");
    }
}

fn mm_iv() -> crate::api::PreparedRun {
    crate::api::prepare_run("examples/mm_iv.ferx", Some("data/mm_iv.csv")).expect("prepare mm_iv")
}

/// One decade on each tolerance, ten times the step budget, the caller's method kept; nothing
/// for a closed form or a fit already at the floor.
#[test]
fn the_override_tightens_one_decade_and_keeps_the_callers_method() {
    let prep = mm_iv();
    let model = &prep.parsed.model;
    let base = model.integrator_spec().unwrap().effective_solver_opts();
    let opts = FitOptions { ode_method: crate::ode::OdeMethod::Rodas5P, ..FitOptions::default() };
    let o = tightened_override(model, &opts).expect("an ODE model at the default is checked");
    assert_eq!(o.reltol, Some(base.reltol * 0.1));
    assert_eq!(o.abstol, Some(base.abstol * 0.1));
    assert_eq!(o.max_steps, Some(base.max_steps * 10));
    assert_eq!(o.method, Some(crate::ode::OdeMethod::Rodas5P));

    // #2994 review r2: a `reltol` at its floor still has its `abstol` tightened...
    let mut floored = mm_iv().parsed.model;
    floored.ode_spec.as_mut().unwrap().solver_opts.reltol = RELTOL_FLOOR;
    let o = tightened_override(&floored, &opts).expect("abstol 1e-6 can still be tightened");
    assert_eq!(o.reltol, Some(RELTOL_FLOOR), "reltol stays at its floor");
    assert_eq!(o.abstol, Some(base.abstol * 0.1));
    // ...and the mirror image...
    let mut abs_floored = mm_iv().parsed.model;
    abs_floored.ode_spec.as_mut().unwrap().solver_opts.abstol = ABSTOL_FLOOR;
    let o = tightened_override(&abs_floored, &opts).expect("reltol can still be tightened");
    assert_eq!(o.reltol, Some(base.reltol * 0.1));
    assert_eq!(o.abstol, Some(ABSTOL_FLOOR));
    // ...and only both at their floors skips the check.
    let mut both = mm_iv().parsed.model;
    let so = &mut both.ode_spec.as_mut().unwrap().solver_opts;
    so.reltol = RELTOL_FLOOR;
    so.abstol = ABSTOL_FLOOR;
    assert!(tightened_override(&both, &opts).is_none());
    let mut above = mm_iv().parsed.model;
    above.ode_spec.as_mut().unwrap().solver_opts.reltol = 1e-11;
    assert_eq!(
        tightened_override(&above, &opts).unwrap().reltol,
        Some(RELTOL_FLOOR),
        "the re-solve never goes below the floor"
    );

    let warfarin = crate::api::prepare_run("examples/warfarin.ferx", Some("data/warfarin.csv"))
        .expect("prepare warfarin");
    assert!(tightened_override(&warfarin.parsed.model, &opts).is_none());
}

fn evaluate(prep: &crate::api::PreparedRun, tol: f64) -> crate::types::FitResult {
    let opts = FitOptions {
        verbose: false,
        outer_maxiter: 0,
        run_covariance_step: false,
        ode_reltol: tol,
        ode_abstol: tol,
        ode_method: crate::ode::OdeMethod::Rk45,
        ..prep.parsed.fit_options.clone()
    };
    crate::fit(&prep.parsed.model, &prep.population, &prep.init_params, &opts)
        .expect("the evaluation runs")
}

fn not_settled(r: &crate::types::FitResult) -> Option<&String> {
    r.warnings.iter().find(|w| w.starts_with("W_ODE_OFV_NOT_SETTLED:"))
}

/// End to end, a differential pair straddling the gate: the same evaluation at a tolerance
/// loose enough to leave the objective unsettled warns, typed, with the measured shift in the
/// details; at a tight one it does not. Either half alone is satisfied by a check that always
/// or never fires.
#[test]
fn fit_warns_when_the_ofv_moves_at_a_tighter_tolerance_and_not_when_settled() {
    let prep = mm_iv();

    // Measured on this fixture (macOS arm64): 1e-3 → 1e-4 moves the OFV by +1.414, 1e-10 →
    // 1e-11 by -3.2e-8. So the pair sits 14× above and 3e6× below the threshold.
    let loose = evaluate(&prep, 1e-3);
    let msg = not_settled(&loose)
        .unwrap_or_else(|| panic!("no W_ODE_OFV_NOT_SETTLED in {:?}", loose.warnings));
    assert!(
        msg.contains("ode_reltol = 1e-4 / ode_abstol = 1e-4 instead of the fit's 1e-3 / 1e-3"),
        "{msg}"
    );
    assert!(msg.contains("moves the OFV by"), "{msg}");
    let entry = loose
        .warnings_structured
        .iter()
        .find(|e| e.message.starts_with("W_ODE_OFV_NOT_SETTLED:"))
        .expect("typed at source");
    assert_eq!(entry.category, WarningCode::OdeSolver);
    assert_eq!(entry.severity, WarningSeverity::Warning);
    let details = entry.details.as_ref().expect("details");
    let d = details["shift"].as_f64().expect("a finite shift");
    assert!(d.abs() > OFV_SHIFT_WARN, "shift {d}");
    let fit_ofv = details["fit_ofv"].as_f64().unwrap();
    assert!(
        (fit_ofv - loose.ofv).abs() < 1e-6 * loose.ofv.abs().max(1.0),
        "the fit-tolerance side re-scores the reported OFV: {fit_ofv} vs {}",
        loose.ofv
    );

    let tight = evaluate(&prep, 1e-10);
    assert!(not_settled(&tight).is_none(), "a settled objective warned: {:?}", tight.warnings);
}

/// #3157: `ode_ofv_check = false` skips the check and the fit says so, under the token an
/// unrunnable check uses; the same evaluation with the check on warns and times it. Both sides
/// of the gate in one test, so a gate that is always open or always shut fails. The check's
/// time is zero where it did not run (switched off, or nothing integrates), and the subject
/// results are timed either way.
#[test]
fn switching_the_check_off_skips_it_and_says_so_and_the_phases_are_timed() {
    let prep = mm_iv();
    let at = |on: bool, prep: &crate::api::PreparedRun| {
        let opts = FitOptions {
            verbose: false,
            outer_maxiter: 0,
            run_covariance_step: false,
            ode_reltol: 1e-3,
            ode_abstol: 1e-3,
            ode_method: crate::ode::OdeMethod::Rk45,
            ode_ofv_check: on,
            ..prep.parsed.fit_options.clone()
        };
        crate::fit(&prep.parsed.model, &prep.population, &prep.init_params, &opts).expect("fit")
    };
    let on = at(true, &prep);
    assert!(not_settled(&on).is_some(), "the loose pair must warn: {:?}", on.warnings);
    assert!(on.ofv_settlement_wall_time_secs > 0.0 && on.subject_results_wall_time_secs > 0.0);
    assert!(!on.warnings.iter().any(|w| w.contains("ode_ofv_check")), "{:?}", on.warnings);

    let off = at(false, &prep);
    assert!(not_settled(&off).is_none(), "{:?}", off.warnings);
    let note = off
        .warnings
        .iter()
        .find(|w| {
            w.starts_with("W_ODE_OFV_SETTLEMENT_UNCHECKED:") && w.contains("ode_ofv_check = false")
        })
        .unwrap_or_else(|| panic!("no skip note in {:?}", off.warnings));
    assert_eq!(crate::types::classify_warning(note).category, WarningCode::OdeSolver);
    assert_eq!(off.ofv_settlement_wall_time_secs, 0.0);
    assert!(off.subject_results_wall_time_secs > 0.0);
    assert_eq!(off.ofv, on.ofv, "the check never changes the objective");

    // Nothing integrates: no check to switch off, so no note, and no check time either way.
    let warfarin = crate::api::prepare_run("examples/warfarin.ferx", Some("data/warfarin.csv"))
        .expect("prepare warfarin");
    let closed = at(false, &warfarin);
    assert!(!closed.warnings.iter().any(|w| w.contains("ode_ofv_check")), "{:?}", closed.warnings);
    assert_eq!(closed.ofv_settlement_wall_time_secs, 0.0);
}

/// A Monte-Carlo estimator owning the published OFV is out of scope: it reports an objective
/// `pop_nll_opts` does not compute, so comparing against it would blame the estimator's own
/// noise on the ODE tolerance. A differential pair: the same model and tolerance warn under
/// FOCEI (the gate's other side), and stay silent under an estimating IMP stage.
#[test]
fn an_objective_owned_by_a_monte_carlo_estimator_is_not_checked() {
    let prep = mm_iv();
    let at = |method: EstimationMethod| {
        let opts = FitOptions {
            verbose: false,
            method,
            methods: vec![method],
            outer_maxiter: 0,
            imp_iterations: 1,
            run_covariance_step: false,
            ode_reltol: 1e-3,
            ode_abstol: 1e-3,
            ode_method: crate::ode::OdeMethod::Rk45,
            ..prep.parsed.fit_options.clone()
        };
        crate::fit(&prep.parsed.model, &prep.population, &prep.init_params, &opts)
            .expect("the fit runs")
    };
    let focei = at(EstimationMethod::FoceI);
    assert!(not_settled(&focei).is_some(), "fixture: FOCEI at 1e-3 warns: {:?}", focei.warnings);
    let imp = at(EstimationMethod::Imp);
    assert!(
        !imp.warnings
            .iter()
            .any(|w| w.starts_with("W_ODE_OFV_NOT_SETTLED:") || w.starts_with(NOT_CHECKED_TOKEN)),
        "an IMP-owned OFV was checked: {:?}",
        imp.warnings
    );
}

fn details_of(r: &crate::types::FitResult) -> Option<&serde_json::Value> {
    r.warnings_structured
        .iter()
        .find(|e| e.message.starts_with("W_ODE_OFV_NOT_SETTLED:"))
        .and_then(|e| e.details.as_ref())
}

fn chain(
    prep: &crate::api::PreparedRun, methods: Vec<EstimationMethod>, tol: f64,
) -> crate::types::FitResult {
    let opts = FitOptions {
        verbose: false,
        methods: methods.clone(),
        agq_eval_only: methods.contains(&EstimationMethod::Laplace),
        outer_maxiter: 0,
        vi_iters: 2,
        run_covariance_step: false,
        ode_reltol: tol,
        ode_abstol: tol,
        ode_method: crate::ode::OdeMethod::Rk45,
        ..prep.parsed.fit_options.clone()
    };
    crate::fit(&prep.parsed.model, &prep.population, &prep.init_params, &opts)
        .expect("the chain runs")
}

/// #2994 review r1: a trailing `agq_eval_only` readout publishes its own quadrature marginal
/// while the stored modes stay the estimator's, so the check must re-score the readout's
/// objective. The fit-tolerance side of the check is the published OFV, and that OFV is a
/// different number from the FOCEI objective the check used to score — the straddle is
/// asserted, so the comparison cannot pass on the estimator's objective.
#[test]
fn an_agq_readout_is_checked_on_the_objective_it_publishes() {
    let prep = mm_iv();
    let readout = chain(&prep, vec![EstimationMethod::FoceI, EstimationMethod::Laplace], 1e-3);
    let focei = chain(&prep, vec![EstimationMethod::FoceI], 1e-3);
    let gap = (readout.ofv - focei.ofv).abs();
    assert!(
        gap > 1e-3,
        "fixture: the readout must publish a different objective ({} vs {})",
        readout.ofv,
        focei.ofv
    );
    let d = details_of(&readout)
        .unwrap_or_else(|| panic!("no W_ODE_OFV_NOT_SETTLED in {:?}", readout.warnings));
    let fit_ofv = d["fit_ofv"].as_f64().expect("finite");
    assert!(
        (fit_ofv - readout.ofv).abs() < 1e-3 * gap,
        "the check scored {fit_ofv}, the readout published {} (FOCEI: {})",
        readout.ofv,
        focei.ofv
    );
}

/// #2994 review r1: `[vi, laplace]` + `agq_eval_only` — the recommended way to finish a VI
/// fit — publishes the readout's objective, so it is checked even though the last estimating
/// stage (VI) is out of scope. It used to be skipped.
///
/// Two VI iterations, not one. After one, σ is 148 (from 0.04, its upper guard) and the individual
/// objectives are so flat that the integration error at 1e-3 decides whether 1 or 2 of the 10 EBE
/// searches end unconverged. Two are more than `max_unconverged_frac`, and then the check says it
/// could not run (`W_ODE_OFV_SETTLEMENT_UNCHECKED`) where it otherwise finds a shift of +1.27.
/// Which of the two followed the last bits: with exponentials that differ in 7 % of their last
/// bits, 25 of 42 runs were unchecked. After two iterations σ is 57, and all 480 runs
/// (three exponentials, starts moved by 1e-12 and by 5 %) warn, with a shift of +0.4415 from this
/// start and at least +0.2077 from any of them, against the threshold of 0.1.
#[test]
fn a_vi_fit_finished_by_an_agq_readout_is_checked() {
    let prep = mm_iv();
    let r = chain(&prep, vec![EstimationMethod::Vi, EstimationMethod::Laplace], 1e-3);
    let d =
        details_of(&r).unwrap_or_else(|| panic!("no W_ODE_OFV_NOT_SETTLED in {:?}", r.warnings));
    let fit_ofv = d["fit_ofv"].as_f64().expect("finite");
    assert!(
        (fit_ofv - r.ofv).abs() < 1e-6 * r.ofv.abs().max(1.0),
        "the check scored {fit_ofv}, the readout published {}",
        r.ofv
    );
}

/// A check that applied but could not run says so, typed, and is not the not-settled finding.
#[test]
fn a_check_that_could_not_run_is_reported_not_silent() {
    let msg = not_checked_warning("pool build failed", false);
    for clause in [
        "W_ODE_OFV_SETTLEMENT_UNCHECKED: ",
        "whether the OFV is settled at the fit's ODE tolerance could not be checked",
        "could not be completed, because pool build failed.",
        "The fit and its OFV are unaffected",
        "refit once with tighter ode_reltol / ode_abstol and compare the OFV",
    ] {
        assert!(msg.contains(clause), "missing {clause:?} in {msg}");
    }
    assert!(!msg.contains("W_ODE_OFV_NOT_SETTLED"), "{msg}");
    assert!(!msg.contains("not reliable"), "{msg}");
    let (_, entry) = crate::api::postfit::ode_ofv_not_checked_warning(&Unchecked {
        reason: "pool build failed".into(),
        ofv_unreliable: false,
    });
    assert_eq!(entry.category, WarningCode::OdeSolver);
    assert_eq!(entry.severity, WarningSeverity::Warning);
    assert_eq!(entry.details.as_ref().unwrap()["reason"], "pool build failed");
    assert_eq!(entry.details.as_ref().unwrap()["ofv_unreliable"], false);
    let classified = crate::types::classify_warning(&msg);
    assert_eq!(classified.category, WarningCode::OdeSolver);
    assert_eq!(classified.severity, WarningSeverity::Warning);
}

/// #3154: when the objective itself came from a solve that did not integrate cleanly, the
/// unchecked warning says the OFV is not reliable and drops "unaffected" and the refit-and-
/// compare advice, which would invite comparing models by it. Both sides of the flag in one
/// test, so a wording stuck on either branch fails.
#[test]
fn an_unchecked_warning_over_an_unclean_objective_says_the_ofv_is_not_reliable() {
    let reason = "at the fit's own tolerance, the solve did not integrate cleanly: 3 unfinished \
                  segments";
    let bad = not_checked_warning(reason, true);
    let ok = not_checked_warning(reason, false);
    for clause in [
        "W_ODE_OFV_SETTLEMENT_UNCHECKED: ",
        "could not be completed, because at the fit's own tolerance",
        "is not reliable and must not be used to compare models",
        "named here or in W_ODE_SOLVER_DIAGNOSTICS, then refit",
    ] {
        assert!(bad.contains(clause), "missing {clause:?} in {bad}");
        assert_eq!(
            ok.contains(clause),
            clause.starts_with("W_ODE") || clause.starts_with("could not"),
            "{clause:?} in {ok}"
        );
    }
    for clause in ["The fit and its OFV are unaffected", "compare the OFV before comparing models"]
    {
        assert!(!bad.contains(clause), "{clause:?} in {bad}");
        assert!(ok.contains(clause), "missing {clause:?} in {ok}");
    }
    let (_, entry) = crate::api::postfit::ode_ofv_not_checked_warning(&Unchecked {
        reason: reason.into(),
        ofv_unreliable: true,
    });
    assert_eq!(entry.message, bad);
    assert_eq!(entry.details.as_ref().unwrap()["ofv_unreliable"], true);
    assert_eq!(crate::types::classify_warning(&bad).severity, WarningSeverity::Warning);
    // The unreliable wording prescribes no solver knob: the failure may be a diverged segment
    // or an abandoned timeline, which no ode_method or step budget repairs (#3154 review).
    for knob in ["rodas5p", "ode_max_steps", "freeze-padded"] {
        assert!(!bad.contains(knob), "{knob:?} in {bad}");
    }

    // The switched-off check takes the same two wordings (#3154 review).
    let off_bad = check_off_warning(true);
    let off_ok = check_off_warning(false);
    for m in [&off_bad, &off_ok] {
        assert!(m.contains("was not checked, because `ode_ofv_check = false`"), "{m}");
    }
    assert!(off_bad.contains("is not reliable") && !off_bad.contains("unaffected"), "{off_bad}");
    assert!(off_ok.contains("unaffected") && !off_ok.contains("not reliable"), "{off_ok}");
    let (_, e) = crate::api::postfit::ode_ofv_check_off_warning(true);
    assert_eq!(e.message, off_bad);
    assert_eq!(e.details.as_ref().unwrap()["ofv_unreliable"], true);
    let (_, e) = crate::api::postfit::ode_ofv_check_off_warning(false);
    assert_eq!(e.details.as_ref().unwrap()["ofv_unreliable"], false);
}

/// A kept clamp, a kept unfinished segment or an abandoned walk makes a pass unclean, by name;
/// a clamp or stop in an `auto` attempt the guard discarded does not.
#[test]
fn an_unclean_tight_pass_names_the_counters_that_were_not_clean() {
    use crate::ode::solver::OdeSolverStats;
    assert_eq!(unclean_integration(&OdeSolverStats::default()), None);
    let discarded = OdeSolverStats {
        min_step_clamped_steps: 4,
        discarded_clamped_steps: 4,
        unfinished_segments: 2,
        discarded_unfinished_segments: 2,
        ..Default::default()
    };
    assert_eq!(unclean_integration(&discarded), None, "discarded attempts were re-solved");
    for (st, want) in [
        (
            OdeSolverStats {
                min_step_clamped_steps: 3,
                discarded_clamped_steps: 1,
                ..Default::default()
            },
            "2 steps clamped at the minimum step size",
        ),
        (OdeSolverStats { unfinished_segments: 1, ..Default::default() }, "1 unfinished segments"),
        (
            // A stiff-aborted or diverged segment is an unfinished one too (the driver counts
            // it in both), so it is reported by the roll-up.
            OdeSolverStats {
                unfinished_segments: 3,
                stiff_aborted_segments: 2,
                diverged_segments: 1,
                ..Default::default()
            },
            "3 unfinished segments",
        ),
        (
            // An abandoned walk starts no segment, so it is not among the unfinished ones
            // (#1234): it must be reported on its own.
            OdeSolverStats { abandoned_non_finite_timeline: 2, ..Default::default() },
            "2 abandoned non-finite timelines",
        ),
    ] {
        assert_eq!(unclean_integration(&st).as_deref(), Some(want));
    }
}

/// A linear `[odes]` model over a dose time that cannot be ordered: the check says that it could not
/// run and names the timeline. Its objective comes from a compiled plan, which returns `NaN` without
/// knowing why; the native walk then has to answer. Mutation: a non-finite plan value kept.
#[test]
fn an_unorderable_timeline_of_a_linear_model_is_named_by_the_check() {
    let model = "[parameters]\n  theta TVCL(1.0, 0.1, 50.0)\n  theta TVV(10.0, 1.0, 500.0)\n  \
        theta KFAST(1.0, 1e-6, 1e6)\n  omega ETA_CL ~ 0.04\n  sigma PROP ~ 0.04\n\
        [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  KF = KFAST\n\
        [structural_model]\n  ode(obs_cmt=central, states=[central, periph])\n[odes]\n  \
        d/dt(central) = -(CL / V) * central - KF * central + KF * periph\n  \
        d/dt(periph) = KF * central - KF * periph\n[error_model]\n  DV ~ proportional(PROP)\n";
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV\n");
    for (id, dose, scale) in [(1, "Inf", 50.0), (2, "0", 60.0)] {
        csv += &format!("{id},{dose},0,1,100,1,1\n");
        for t in [0.5, 2.0, 8.0, 24.0] {
            csv += &format!("{id},{t},{},0,0,1,0\n", scale / (1.0 + t));
        }
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
    std::fs::write(&m, model).expect("model");
    std::fs::write(&d, csv).expect("data");
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        outer_maxiter: 1,
        run_covariance_step: false,
        verbose: false,
        ..Default::default()
    };
    let r = crate::fit_from_files(m.to_str().unwrap(), d.to_str(), None, Some(opts)).expect("fit");
    let msg = r.warnings.iter().find(|w| w.starts_with("W_ODE_OFV_SETTLEMENT_UNCHECKED:"));
    let msg = msg.unwrap_or_else(|| panic!("no unchecked warning in {:?}", r.warnings));
    assert!(msg.contains("abandoned non-finite timeline"), "{msg}");
}

/// #2994 review r2, end to end on real solves: a tighter pass that clamps at `min_dt` returns
/// a finite objective that never met its tolerance, so it is reported as unchecked rather than
/// compared. `min_dt = 0.5` is where the fit's own tolerance (1e-6) integrates cleanly — the
/// post-fit solver pass carries no `W_ODE_SOLVER_DIAGNOSTICS`, and the fit-side re-solve, EBE
/// search included, is clean (the reason names the tighter side) — while 1e-7 force-accepts
/// 144 steps there (measured: macOS arm64). At 1e-9 the fit-side re-solve clamps 9,515 steps (Linux
/// x86_64, #3735). Between them it is chance: with steps this long the objective is noise (579 at 1e-6,
/// 2,535 at 3e-8, 9,621 at 1e-9), and the fit side clamped 17 steps at 3e-7, 312 at 3e-8, none at 1e-8
/// or 5e-9 and 598 at 3e-9; 1e-8, used here before, had clamped. The straddle is asserted, so the fixture
/// cannot quietly turn into one where the fit side is unclean.
#[test]
fn a_tight_pass_that_clamped_is_reported_unchecked_not_compared() {
    let mut prep = mm_iv();
    prep.parsed.model.ode_spec.as_mut().unwrap().solver_opts.min_dt = 0.5;
    let r = evaluate(&prep, 1e-6);
    assert!(
        !r.warnings.iter().any(|w| w.starts_with("W_ODE_SOLVER_DIAGNOSTICS")),
        "fixture: the fit's own tolerance must integrate cleanly: {:?}",
        r.warnings
    );
    assert!(not_settled(&r).is_none(), "{:?}", r.warnings);
    let msg = r
        .warnings
        .iter()
        .find(|w| w.starts_with("W_ODE_OFV_SETTLEMENT_UNCHECKED:"))
        .unwrap_or_else(|| panic!("no unchecked warning in {:?}", r.warnings));
    assert!(msg.contains("because at the tighter tolerance, "), "{msg}");
    assert!(msg.contains("the solve did not integrate cleanly:"), "{msg}");
    assert!(msg.contains("steps clamped at the minimum step size"), "{msg}");
    // Only the tighter side was unclean, so the published OFV is not impugned (#3154).
    assert!(msg.contains("The fit and its OFV are unaffected"), "{msg}");
    assert!(!msg.contains("not reliable"), "{msg}");

    // The other side of the pair: at 1e-9 the fit-side re-solve clamps too, so the published
    // objective rests on freeze-padded trajectories and must not be called unaffected (#3154).
    let r = evaluate(&prep, 1e-9);
    let msg = r
        .warnings
        .iter()
        .find(|w| w.starts_with("W_ODE_OFV_SETTLEMENT_UNCHECKED:"))
        .unwrap_or_else(|| panic!("no unchecked warning in {:?}", r.warnings));
    assert!(msg.contains("because at the fit's own tolerance, "), "{msg}");
    assert!(msg.contains("the solve did not integrate cleanly:"), "{msg}");
    assert!(msg.contains("is not reliable"), "{msg}");
    assert!(!msg.contains("unaffected"), "{msg}");

    // With the check switched off, the verdict comes from the post-fit prediction pass
    // (#3154 review). That pass sees fewer integrations than the re-score (no EBE search):
    // measured here (macOS arm64) it is clean at 1e-6 and 1e-8 and clamps at 1e-10, so the
    // pair is 1e-10 / 1e-6, each side's straddle asserted.
    let off = |tol: f64| {
        let opts = FitOptions {
            verbose: false,
            outer_maxiter: 0,
            run_covariance_step: false,
            ode_reltol: tol,
            ode_abstol: tol,
            ode_method: crate::ode::OdeMethod::Rk45,
            ode_ofv_check: false,
            ..prep.parsed.fit_options.clone()
        };
        let r = crate::fit(&prep.parsed.model, &prep.population, &prep.init_params, &opts)
            .expect("the evaluation runs");
        let w = r.warnings.iter().find(|w| w.starts_with("W_ODE_OFV_SETTLEMENT_UNCHECKED:"));
        (w.cloned().expect("the skip note"), r.warnings.clone())
    };
    let (bad, all) = off(1e-10);
    assert!(all.iter().any(|w| w.starts_with("W_ODE_SOLVER_DIAGNOSTICS")), "fixture: {all:?}");
    assert!(bad.contains("is not reliable") && !bad.contains("unaffected"), "{bad}");
    let (ok, all) = off(1e-6);
    assert!(!all.iter().any(|w| w.starts_with("W_ODE_SOLVER_DIAGNOSTICS")), "fixture: {all:?}");
    assert!(ok.contains("unaffected") && !ok.contains("not reliable"), "{ok}");
    let entry = r
        .warnings_structured
        .iter()
        .find(|e| e.message.starts_with("W_ODE_OFV_SETTLEMENT_UNCHECKED:"))
        .expect("typed at source");
    assert_eq!(entry.category, WarningCode::OdeSolver);
}

/// #2994 review r2: an estimating Laplace stage is checked under its own stage options, whose
/// `inner_tol` the stage tightens to at most 1e-8, not under the top-level ones (1e-5 here).
#[test]
fn an_estimating_laplace_stage_is_checked_under_its_own_stage_options() {
    let prep = mm_iv();
    let opts = FitOptions {
        verbose: false,
        method: EstimationMethod::Laplace,
        methods: Vec::new(),
        outer_maxiter: 0,
        inner_tol: 1e-5,
        run_covariance_step: false,
        ode_reltol: 1e-3,
        ode_abstol: 1e-3,
        ode_method: crate::ode::OdeMethod::Rk45,
        ..prep.parsed.fit_options.clone()
    };
    let r = crate::fit(&prep.parsed.model, &prep.population, &prep.init_params, &opts)
        .expect("the evaluation runs");
    let d =
        details_of(&r).unwrap_or_else(|| panic!("no W_ODE_OFV_NOT_SETTLED in {:?}", r.warnings));
    let tol = d["inner_tol"].as_f64().expect("inner_tol recorded");
    assert!(tol <= 1e-8, "checked at inner_tol = {tol}, not the Laplace stage's");
}

/// #2994 review r3: the counters cover every integration that forms the re-scored objective,
/// not a prediction at the mode. Each AGQ node integrates the subject again, so the same
/// re-score counts more accepted steps at 3 nodes than at 2; a mode-only sweep counts the
/// same at both. And the per-subject score is `pop_nll_opts`' objective at the re-found modes.
///
/// 2 nodes, not 1 (#3167): one node seeds the EBE search with the exact Hessian and more
/// than one with Gauss-Newton (`InnerHessianSeed::for_options`), so 1 against 3 compares two
/// different searches as well as the scoring. Measured accepted steps, 1 / 2 / 3 nodes: 5899 /
/// 5291 / 5941 (Linux x86_64, AMD Zen 4, glibc 2.44); a Xeon Platinum 8488C (glibc 2.28) read
/// 5964 at 1 node and 5941 at 3, which failed the old 1-vs-3 comparison. The mutant that
/// collects the counters before scoring (a mode-only sweep) reads 4641 at both 2 and 3.
#[test]
fn the_rescore_counts_the_integrations_behind_every_term() {
    let prep = mm_iv();
    let model = &prep.parsed.model;
    let params = &prep.init_params;
    let n = prep.population.subjects.len();
    let etas: Vec<DVector<f64>> = (0..n).map(|_| DVector::zeros(model.n_eta)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = vec![Vec::new(); n];
    let at = |n_agq: usize| {
        let opts = FitOptions { method: EstimationMethod::Laplace, n_agq, ..FitOptions::default() };
        rescore_counted(model, &prep.population, params, &etas, &kappas, &opts)
    };
    let (ofv1, ebe1, one) = at(1);
    let (_, _, two) = at(2);
    let (_, _, three) = at(3);
    assert_eq!(ebe1.n_start_rejected, 0);
    assert!(one.accepted_steps > 0, "integrations were counted");
    assert!(
        three.accepted_steps > two.accepted_steps,
        "AGQ nodes integrate: {} at 3 nodes vs {} at 2",
        three.accepted_steps,
        two.accepted_steps
    );

    let opts = FitOptions { method: EstimationMethod::Laplace, ..FitOptions::default() };
    let (e, h, k) = {
        let mu_k = compute_mu_k(model, &params.theta, opts.mu_referencing);
        let (e, h, _, k) = crate::estimation::inner_optimizer::run_inner_loop_warm_seeded(
            model,
            &prep.population,
            params,
            opts.inner_maxiter,
            opts.inner_tol,
            Some(&etas),
            Some(&mu_k),
            opts.min_obs_for_convergence_check as usize,
            opts.inner_restarts,
            crate::estimation::inner_optimizer::InnerHessianSeed::for_options(&opts),
            &opts,
            crate::estimation::inner_optimizer::PrevEtas::Solved,
        );
        (e, h, k)
    };
    let pop = 2.0 * pop_nll_opts(model, &prep.population, params, &e, &h, &k, &opts);
    assert!(
        (ofv1 - pop).abs() < 1e-9 * pop.abs().max(1.0),
        "per-subject re-score {ofv1} vs population objective {pop}"
    );
}

/// #2994 review r3: a re-found EBE pass that fails the fit's own convergence guard is not
/// scored. With one inner iteration and `max_unconverged_frac = 0`, the readout's re-solve
/// leaves subjects unconverged, so the check reports itself unchecked instead of a shift.
#[test]
fn an_ebe_pass_failing_the_convergence_guard_is_reported_unchecked() {
    let prep = mm_iv();
    let opts = FitOptions {
        verbose: false,
        methods: vec![EstimationMethod::FoceI, EstimationMethod::Laplace],
        agq_eval_only: true,
        outer_maxiter: 0,
        inner_maxiter: 1,
        max_unconverged_frac: 0.0,
        run_covariance_step: false,
        ode_reltol: 1e-3,
        ode_abstol: 1e-3,
        ode_method: crate::ode::OdeMethod::Rk45,
        ..prep.parsed.fit_options.clone()
    };
    let r = crate::fit(&prep.parsed.model, &prep.population, &prep.init_params, &opts)
        .expect("the chain runs");
    assert!(not_settled(&r).is_none(), "{:?}", r.warnings);
    let msg = r
        .warnings
        .iter()
        .find(|w| w.starts_with("W_ODE_OFV_SETTLEMENT_UNCHECKED:"))
        .unwrap_or_else(|| panic!("no unchecked warning in {:?}", r.warnings));
    assert!(msg.contains("the re-found EBEs fail the fit's own convergence guard"), "{msg}");
    assert!(msg.contains("unconverged, max_unconverged_frac = 0"), "{msg}");
}

/// #2994 review r7: both sides re-find the EBEs the same way, so the extra optimization a
/// re-solve does is not read as tolerance error. On a model propagated exactly (nothing in
/// its objective integrates), starting from modes far from converged — η = 0 — with the inner
/// solve cut to two iterations and every subject allowed to stay unconverged, the two sides
/// still agree to roundoff. The straddle is asserted too: the objective at the stored modes
/// is more than the threshold away from the re-solved one, so a check that scored them on one
/// side, as before, would have warned on this model.
#[test]
fn both_sides_resolve_the_ebes_alike_so_ebe_movement_is_not_a_shift() {
    let prep = crate::api::prepare_run("examples/one_cpt_iv_ode.ferx", Some("data/one_cpt_iv.csv"))
        .expect("prepare one_cpt_iv_ode");
    let model = &prep.parsed.model;
    assert_eq!(
        model.integrator_spec().expect("an ODE model").effective_solver_opts().method,
        crate::ode::OdeMethod::Linear,
        "fixture: the model must be propagated exactly"
    );
    let n = prep.population.subjects.len();
    let etas: Vec<DVector<f64>> = (0..n).map(|_| DVector::zeros(model.n_eta)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = vec![Vec::new(); n];
    let opts = FitOptions {
        method: EstimationMethod::Laplace,
        inner_maxiter: 2,
        max_unconverged_frac: 1.0,
        ..FitOptions::default()
    };
    let s = ofv_tolerance_shift(model, &prep.population, &prep.init_params, &etas, &kappas, &opts)
        .expect("the check applies")
        .expect("the check completes");
    assert!(
        s.shift().is_finite() && s.shift().abs() < 1e-9,
        "an exact objective moved by {} between tolerances",
        s.shift()
    );
    assert!(not_settled_warning(&s).is_none());

    let h: Vec<DMatrix<f64>> =
        (0..n).map(|_| DMatrix::identity(model.n_eta, model.n_eta)).collect();
    let at_stored =
        2.0 * pop_nll_opts(model, &prep.population, &prep.init_params, &etas, &h, &kappas, &opts);
    assert!(
        (at_stored - s.fit_ofv).abs() > OFV_SHIFT_WARN,
        "fixture: the re-solve must move the modes ({at_stored} at the stored modes vs {} \
         re-solved)",
        s.fit_ofv
    );
}

/// #2994 review r6: a model whose PK is routed to the exact matrix exponential is still
/// checked, because its objective can integrate at the tolerance — here a drug-driven
/// (time-inhomogeneous) CTMM likelihood, which solves its occupancy ODE per gap. Measured on
/// this fixture (macOS arm64) at `outer_maxiter = 0`: `5e-2` → `5e-3` moves the OFV by +0.624
/// with every re-solved EBE passing the guard (at `1e-1` and `3e-2` 14 and 12 of 60 do not,
/// and the check reports itself unchecked), and at `1e-6` the OFV is within 1e-4 of its `1e-8`
/// value, so the pair sits ~6× above and far below the threshold. With the old `Linear` early return the loose half is silent.
#[cfg(feature = "markov")]
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_linear_routed_model_with_an_integrated_likelihood_is_checked() {
    let prep =
        crate::api::prepare_run("examples/ctmm_pd_2state.ferx", Some("data/ctmm_pd_2state.csv"))
            .expect("prepare ctmm_pd_2state");
    assert_eq!(
        prep.parsed
            .model
            .integrator_spec()
            .expect("an integrated model")
            .effective_solver_opts()
            .method,
        crate::ode::OdeMethod::Linear,
        "fixture: the PK must be on the exact linear route"
    );
    let at = |tol: f64| {
        let opts = FitOptions {
            verbose: false,
            outer_maxiter: 0,
            run_covariance_step: false,
            ode_reltol: tol,
            ode_abstol: tol,
            ..prep.parsed.fit_options.clone()
        };
        crate::fit(&prep.parsed.model, &prep.population, &prep.init_params, &opts)
            .expect("the evaluation runs")
    };
    let loose = at(5e-2);
    let msg = not_settled(&loose)
        .unwrap_or_else(|| panic!("no W_ODE_OFV_NOT_SETTLED in {:?}", loose.warnings));
    assert!(
        msg.contains("ode_reltol = 5e-3 / ode_abstol = 5e-3 instead of the fit's 5e-2 / 5e-2"),
        "{msg}"
    );
    let settled = at(1e-6);
    assert!(not_settled(&settled).is_none(), "a settled objective warned: {:?}", settled.warnings);
}

/// #2994 review r7: a cancelled fit does not wait for the check. Each subject's task reads
/// the token before solving, so a cancelled pass integrates nothing, and the check is then
/// skipped (`None`), not reported unchecked: the fit is returning "cancelled by user".
#[test]
fn a_cancelled_fit_skips_the_check_without_solving() {
    let prep = mm_iv();
    let model = &prep.parsed.model;
    let n = prep.population.subjects.len();
    let etas: Vec<DVector<f64>> = (0..n).map(|_| DVector::zeros(model.n_eta)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = vec![Vec::new(); n];
    let flag = crate::cancel::CancelFlag::new();
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        cancel: Some(flag.clone()),
        ..FitOptions::default()
    };
    let (_, _, live) =
        rescore_counted(model, &prep.population, &prep.init_params, &etas, &kappas, &opts);
    assert!(live.accepted_steps > 0, "fixture: an uncancelled pass integrates");
    flag.cancel();
    let (_, _, st) =
        rescore_counted(model, &prep.population, &prep.init_params, &etas, &kappas, &opts);
    assert_eq!(st.accepted_steps, 0, "a cancelled pass integrated");
    assert!(ofv_tolerance_shift(model, &prep.population, &prep.init_params, &etas, &kappas, &opts)
        .is_none());
}

/// #3219 T2: the OFV settlement check's re-score runs no kick under the default (`auto`), on
/// a model where the fit's own solves kick (the clipped fixture, flagged, analytic route), on
/// both kick sites: with IOV every subject solves in `find_ebe_iov_seeded`, without it in
/// `find_ebe_solve`. `inner_kick = true` kicks there (the discriminator: the recording sees
/// the re-score's solves). One thread, so every solve is recorded. Mutation: `settling: true`
/// removed from `rescore_counted` (the A2 gate reverted to A) → `auto` kicks every subject.
#[test]
fn the_settlement_rescore_runs_no_kick_by_default_on_a_kinked_model() {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use crate::estimation::inner_optimizer::test_helpers::{clipped_fixture, on_one_thread};
    for iov in [true, false] {
        let (model, pop, opts) = clipped_fixture(iov);
        let n = pop.subjects.len();
        let etas: Vec<DVector<f64>> = (0..n).map(|_| DVector::zeros(model.n_eta)).collect();
        let kappas: Vec<Vec<DVector<f64>>> = if iov {
            pop.subjects
                .iter()
                .map(|s| {
                    let k = crate::stats::stacked_layout::group_count(s);
                    vec![DVector::zeros(model.n_kappa); k]
                })
                .collect()
        } else {
            vec![Vec::new(); n]
        };
        let kicked = |kick: crate::types::InnerKick| {
            let opts = FitOptions { inner_kick: kick, ..opts.clone() };
            let rec = on_one_thread(|| {
                record_inner_solves(|| {
                    rescore_counted(&model, &pop, &model.default_params, &etas, &kappas, &opts)
                })
                .1
            });
            rec.kicked.len()
        };
        assert_eq!(kicked(crate::types::InnerKick::Auto), 0, "iov {iov}: the re-score kicked");
        assert!(kicked(crate::types::InnerKick::Always) >= n, "iov {iov}: premise, `true` kicks");
    }
}
