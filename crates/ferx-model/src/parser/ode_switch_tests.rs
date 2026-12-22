use super::super::{
    assigned_vars_in_order, parse_block_statements, parse_model_string, ParseCtx, StatementMode,
};
use super::*;
use crate::sens::ode_provider::adjoint::{outer_model_in_scope, recorder_in_scope};
use crate::types::CompiledModel;

const STATES: &[&str] = &["a", "tau"];
const PARAMS: &[&str] = &["KE", "LAGT"];

/// Parse an `[odes]` body the way `build_ode_spec` does, then report its conditions.
fn reads(body: &str) -> Vec<ConditionReads> {
    let mut got = analyse(body);
    got.iter_mut().for_each(|c| c.leaves.clear());
    got
}

fn analyse(body: &str) -> Vec<ConditionReads> {
    let states: Vec<String> = STATES.iter().map(|s| s.to_string()).collect();
    let params: Vec<String> = PARAMS.iter().map(|s| s.to_string()).collect();
    let mut defined: Vec<String> = states.iter().chain(&params).cloned().collect();
    let pre = parse_block_statements(body, ParseCtx::ode(&defined), StatementMode::Ode)
        .expect("fixture parses");
    for v in assigned_vars_in_order(&pre) {
        if !defined.contains(&v) {
            defined.push(v);
        }
    }
    let stmts = parse_block_statements(body, ParseCtx::ode(&defined), StatementMode::Ode)
        .expect("fixture parses");
    conditions_reading_params(
        &stmts,
        &SwitchInputs {
            states: &states,
            params: &params,
            dose_params: Vec::new(),
            lag_params: Vec::new(),
            forcing_params: Vec::new(),
            inits: &[],
        },
    )
}

fn lagt(moves: bool) -> Vec<ConditionReads> {
    vec![ConditionReads { params: vec!["LAGT".to_string()], moves, leaves: Vec::new() }]
}

#[test]
fn a_condition_over_a_parameter_and_something_varying_moves() {
    for body in [
        "d/dt(a) = if (tau > LAGT) -KE * a else 0.0\nd/dt(tau) = 1.0",
        "d/dt(a) = if (TIME > LAGT) -KE * a else 0.0\nd/dt(tau) = 1.0",
        "d/dt(a) = if (T > LAGT) -KE * a else 0.0\nd/dt(tau) = 1.0",
        "d/dt(a) = if (TAD > LAGT) -KE * a else 0.0\nd/dt(tau) = 1.0",
        "d/dt(a) = if (TAFD > LAGT) -KE * a else 0.0\nd/dt(tau) = 1.0",
        // Names resolve case-insensitively, and the report keeps the declared one.
        "d/dt(a) = if (TAU > lagt) -KE * a else 0.0\nd/dt(tau) = 1.0",
        // The statement form, in a later arm as well as the first.
        "if (tau > LAGT) {\n  d/dt(a) = -KE * a\n} else {\n  d/dt(a) = 0.0\n}\nd/dt(tau) = 1.0",
        "if (tau > 99.0) {\n  d/dt(a) = 0.0\n} else if (tau > LAGT) {\n  d/dt(a) = -KE * a\n}\n\
         d/dt(tau) = 1.0",
        // Through an intermediate, on either side of the comparison.
        "L = 2.0 * LAGT\nd/dt(a) = if (tau > L) -KE * a else 0.0\nd/dt(tau) = 1.0",
        "X = tau - LAGT\nd/dt(a) = if (X > 0.0) -KE * a else 0.0\nd/dt(tau) = 1.0",
        // Read before its assignment: the previous evaluation's value.
        "d/dt(a) = if (tau > L) -KE * a else 0.0\nL = LAGT\nd/dt(tau) = 1.0",
        // Held by an intermediate only through the arm that assigned it.
        "if (LAGT > 1.0) {\n  G = 1.0\n} else {\n  G = 0.0\n}\n\
         d/dt(a) = if (tau > G) -KE * a else 0.0\nd/dt(tau) = 1.0",
        // Inside a `max`: the select is continuous, the `if` in its operand is not.
        "d/dt(a) = max(if (tau > LAGT) -KE * a else 0.0, -1.0)\nd/dt(tau) = 1.0",
    ] {
        let got = reads(body);
        assert!(
            got.contains(&lagt(true)[0]),
            "expected a moving LAGT condition in:\n{body}\ngot {got:?}"
        );
    }
}

/// `LAGT` alone decides the arm once per subject, so nothing switches mid-integration. The
/// report still names it, because a parameter reading `TIME` changes the answer.
#[test]
fn a_condition_over_parameters_alone_does_not_move() {
    let got = reads("d/dt(a) = if (LAGT > 2.0) -KE * a else 0.0\nd/dt(tau) = 1.0");
    assert_eq!(got, lagt(false));
}

#[test]
fn conditions_without_a_parameter_are_not_reported() {
    for body in [
        "d/dt(a) = if (tau > 2.0) -KE * a else 0.0\nd/dt(tau) = 1.0",
        "d/dt(a) = if (TIME > 2.0) -KE * a else 0.0\nd/dt(tau) = 1.0",
        // `a` has no parameter in its equation either.
        "if (a > 2.0) {\n  d/dt(a) = -1.0\n} else {\n  d/dt(a) = 0.0\n}\nd/dt(tau) = 1.0",
    ] {
        assert_eq!(reads(body), Vec::new(), "{body}");
    }
}

/// With `d/dt(tau) = LAGT`, `if (tau > 2)` switches at `2/LAGT`: no parameter in the condition.
#[test]
fn a_parameter_reaches_a_condition_through_a_state() {
    for body in [
        "d/dt(a) = if (tau > 2.0) -1.0 else 0.0\nd/dt(tau) = LAGT",
        // Whichever line comes first.
        "d/dt(tau) = LAGT\nd/dt(a) = if (tau > 2.0) -1.0 else 0.0",
        // Through a second state, and an intermediate.
        "d/dt(a) = LAGT\nd/dt(tau) = a\nX = tau\nif (X > 2.0) {\n  d/dt(a) = 0.0\n}",
        // The equation's arm is reached through a condition on the parameter.
        "d/dt(a) = if (tau > 2.0) -1.0 else 0.0\nd/dt(tau) = if (LAGT > 1.0) 1.0 else 2.0",
    ] {
        let got = reads(body);
        assert!(got.contains(&lagt(true)[0]), "{body}\ngot {got:?}");
    }
}

/// A select continuous at its switch is reported like any other: the second-order sensitivities
/// jump there (#2713). `min`, `max` and `clamp` desugar to conditionals.
#[test]
fn continuous_selects_are_reported() {
    for (body, n) in [
        ("d/dt(a) = -KE * max(tau - LAGT, 0.0)\nd/dt(tau) = 1.0", 1),
        ("d/dt(a) = -KE * min(tau, LAGT)\nd/dt(tau) = 1.0", 1),
        ("d/dt(a) = -KE * clamp(tau - LAGT, 0.0, 9.0)\nd/dt(tau) = 1.0", 2),
        // Only the upper bound: the lower test `tau <= 0` reads no parameter.
        ("d/dt(a) = -KE * clamp(tau, 0.0, LAGT)\nd/dt(tau) = 1.0", 1),
        ("d/dt(a) = -KE * (if (tau >= LAGT) tau else LAGT)\nd/dt(tau) = 1.0", 1),
        ("d/dt(a) = -KE * (if (tau < LAGT) (LAGT / tau)^0.16 else 1.0)\nd/dt(tau) = 1.0", 1),
        ("d/dt(a) = -KE * (if (TIME > LAGT) TIME - LAGT else 0.0)\nd/dt(tau) = 1.0", 1),
    ] {
        assert_eq!(reads(body), lagt(true), "{body}");
        assert_eq!(switch_leaves(&analyse(body)).len(), n, "{body}");
    }
}

/// The #2649 model with its `[individual_parameters]` and first equation swappable.
fn model(thetas: &str, indiv: &str, rhs: &str) -> crate::types::CompiledModel {
    let src = format!(
        "[parameters]
  theta TVKE(0.2, 0.01, 5.0)
  {thetas}
  omega ETA_KE ~ 0.2
  sigma ADD ~ 0.5 (sd)
[individual_parameters]
  KE = TVKE * exp(ETA_KE)
  {indiv}
[structural_model]
  ode(obs_cmt=a, states=[a, tau])
[odes]
  d/dt(a) = {rhs}
  d/dt(tau) = 1.0
[covariates]
  WT continuous
[error_model]
  DV ~ additive(ADD)
"
    );
    parse_model_string(&src).unwrap_or_else(|e| panic!("{src}\n{e}"))
}

const TLAG: &str = "theta TLAG(1.13, 0.1, 6.0)";
const SWITCH: &str = "if (tau > LAGT) -KE * a else 0.0";

/// #3523: a clock against a literal ends a step at the last time of its old arm, also written
/// the other way round and in a compound condition; a switch a parameter moves does not.
#[test]
fn a_clock_against_a_literal_is_a_step_stop() {
    let stops = |rhs: &str| model("", "", rhs).ode_spec.expect("ode").solver_opts.clock_stops;
    let (inf, below) = (f64::INFINITY, 7.0f64.next_down());
    assert_eq!(stops("if (TIME > 7.0) -KE * a else 0.0")[..2], [7.0, inf]);
    assert_eq!(stops("if (7.0 > T) 0.0 else -KE * a")[..2], [below, inf]);
    assert_eq!(stops("if (TIME >= 7.0 && TIME <= 24.0) -KE * a else 0.0")[..3], [below, 24.0, inf]);
    let lagt = model(TLAG, "LAGT = TLAG", SWITCH);
    assert_eq!(lagt.ode_spec.expect("ode").solver_opts.clock_stops[0], inf);
}

/// #3523: a step straddling `TIME > 7` was accepted at the default tolerance, 2.6 % off after
/// it; on an observation (6) or a dose (0) time the next step read the old arm. With the stop,
/// `>` and `<` are within the tolerance of the closed form. `TIME < 6` with an observation at 6
/// starts its new arm there, and is integrated as before. Mutation: no stops -> 7 and 0 fail.
#[test]
fn a_clock_switch_against_a_literal_is_accurate() {
    let times = [6.0, 8.0, 10.0, 12.0, 16.0, 24.0];
    let s = crate::types::Subject {
        id: "1".to_string(),
        doses: vec![crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: times.to_vec(),
        observations: vec![1.0; times.len()],
        obs_cmts: vec![1; times.len()],
        cens: vec![0; times.len()],
        occasions: vec![1; times.len()],
        ..Default::default()
    };
    let pred = |m: &CompiledModel| {
        crate::pk::compute_predictions_with_tv(m, &s, &m.default_params.theta, &[0.0])
    };
    for (c, rhs) in [(7.0, ">"), (6.0, ">"), (0.0, ">"), (7.0, "<"), (7.0, "both")] {
        let rhs = match rhs {
            ">" => format!("if (TIME > {c:.1}) -KE * a else 0.0"),
            "<" => format!("if (TIME < {c:.1}) 0.0 else -KE * a"),
            // Stops one ulp apart, `7⁻` and `7`: the restart skips both.
            _ => format!("if (TIME < {c:.1}) 0.0 else if (TIME > {c:.1}) -KE * a else 0.0"),
        };
        for (t, p) in times.iter().zip(&pred(&model("", "", &rhs))) {
            let exact = 100.0 * (-0.2 * (t - c).max(0.0)).exp();
            // Worst case measured 5.82e-5 on `TIME > 7` (Linux); bound is 2e-4.
            assert!((p / exact - 1.0).abs() < 2e-4, "{rhs}, t = {t}: {p} vs {exact}");
        }
    }
    let mut m = model("", "", "if (TIME < 6.0) 0.0 else -KE * a");
    let with = pred(&m);
    m.ode_spec.as_mut().expect("ode").solver_opts.clock_stops[0] = f64::INFINITY;
    assert_eq!(with, pred(&m));
}

/// #3523: a piece that stops short of its stop (here its step budget) pads the rest of the
/// span with its last state, as the driver does, instead of the next piece integrating on from
/// it past the stop. Mutation: no pad -> the values after 7 decay from 100.
#[test]
fn a_piece_that_stops_short_pads_the_rest() {
    let mut m = model("", "", "if (TIME > 7.0) -KE * a else 0.0");
    m.ode_spec.as_mut().expect("ode").solver_opts.max_steps = 2;
    let times = [6.0, 8.0];
    let s = crate::types::Subject {
        id: "1".to_string(),
        doses: vec![crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: times.to_vec(),
        observations: vec![1.0; times.len()],
        obs_cmts: vec![1; times.len()],
        cens: vec![0; times.len()],
        occasions: vec![1; times.len()],
        ..Default::default()
    };
    let p = crate::pk::compute_predictions_with_tv(&m, &s, &m.default_params.theta, &[0.0]);
    assert!(p.iter().all(|&v| v == p[0]), "{p:?}");
}

/// How many moving switches the model's integration locates.
fn switches(m: &CompiledModel) -> usize {
    let ode = m.ode_spec.as_ref().expect("an ODE model");
    ode.rhs_program.as_ref().expect("compiled").switch_count()
}

/// Served by the exact derivatives with `n` switches located (#2649): every model is, the
/// switches decide only whether its integration watches for crossings and jumps there.
fn assert_served(m: &CompiledModel, n: usize, why: &str) {
    assert!(recorder_in_scope(m), "{why}: the recorder must serve it");
    assert!(outer_model_in_scope(m), "{why}: the outer must serve it");
    assert_eq!(switches(m), n, "{why}");
    assert!(
        !m.parse_warnings.iter().any(|w| w.contains("`if` condition")),
        "{why}: {:?}",
        m.parse_warnings
    );
}

/// A located switch: the integration watches it.
fn assert_located(m: &CompiledModel, why: &str) {
    assert_served(m, 1, why);
}

/// No switch to locate: the integration is the plain one.
fn assert_analytic(m: &CompiledModel, why: &str) {
    assert_served(m, 0, why);
}

#[test]
fn a_switch_moved_by_an_estimated_parameter_is_located() {
    // The issue's model: a θ reaching the equations only through the condition.
    assert_located(&model(TLAG, "LAGT = TLAG", SWITCH), "θ only");
    // Through an intermediate of `[individual_parameters]`.
    assert_located(&model(TLAG, "TV = 2 * TLAG\n  LAGT = TV", SWITCH), "θ via an intermediate");
    // A condition in the arms as well.
    assert_located(
        &model(TLAG, "LAGT = TLAG", "if (tau > LAGT) -KE * a * LAGT else 0.0"),
        "θ in the condition and an arm",
    );
    // An η on the switch, with no θ behind it.
    assert_located(&model("omega ETA_L ~ 0.1", "LAGT = 2 * exp(ETA_L)", SWITCH), "η only");
    // FIX is the caller's to lift at `fit()`: the switch is located whatever is estimated.
    assert_located(&model("theta TLAG(1.13, FIX)", "LAGT = TLAG", SWITCH), "a FIX θ");
    // Covariates alone place the switch per subject; locating it is exact, with no jump.
    assert_located(&model("", "LAGT = WT / 10", SWITCH), "covariates alone");
}

/// A switch whose arms meet is located as one whose arms jump (#2713).
#[test]
fn a_moving_switch_with_meeting_arms_is_located() {
    for (rhs, why) in [
        ("if (tau > LAGT) KE * (LAGT - tau) else 0.0", "a hinge"),
        ("-KE * a * (if (tau < LAGT) (LAGT / tau)^0.16 else 1.0)", "a feedback ratio"),
        ("-KE * a * max(tau - LAGT, 0.0)", "`max`"),
    ] {
        assert_located(&model(TLAG, "LAGT = TLAG", rhs), why);
    }
}

/// A switch moved through a state: the condition itself names no parameter.
#[test]
fn a_switch_moved_through_a_state_is_located() {
    assert_located(&model("", "", "if (a > 2.0) -KE * a else 0.0"), "the state's own equation");
    let clocked = |rhs_tau: &str, extra: &str, indiv: &str| {
        let src = format!(
            "[parameters]
  theta TR(1.0, 0.1, 6.0)
  omega ETA_R ~ 0.2
  sigma ADD ~ 0.5 (sd)
[individual_parameters]
  R = TR * exp(ETA_R)
  {indiv}
[structural_model]
  ode(obs_cmt=a, states=[a, tau])
[odes]
  d/dt(a) = if (tau > 2.0) -0.1 * a else 0.0
  d/dt(tau) = {rhs_tau}
  {extra}
[error_model]
  DV ~ additive(ADD)
"
        );
        parse_model_string(&src).unwrap_or_else(|e| panic!("{src}\n{e}"))
    };
    assert_located(&clocked("R", "", ""), "the review's d/dt(tau) = RATE");
    assert_located(&clocked("1.0", "init(tau) = R", ""), "init(...)");
    assert_located(&clocked("1.0 + first_order(ka=R)", "", ""), "an input-rate term");
    assert_located(&clocked("1.0", "", "F = R"), "a dose attribute");
    assert_located(&clocked("1.0", "", "ALAG1 = R"), "a lag");
    // The control for all five: the clock is free of `R`.
    assert_analytic(&clocked("1.0", "", ""), "a clock no parameter reaches");
}

/// A dose's arrival anchors `TAD` and `TAFD`, so a lag moves them. `TIME` it does not.
#[test]
fn a_lag_moves_the_dose_clocks_only() {
    let lagged = |clock: &str| {
        let src = format!(
            "[parameters]
  theta TLAG(1.0, 0.1, 6.0)
  sigma ADD ~ 0.5 (sd)
[individual_parameters]
  ALAG1 = TLAG
[structural_model]
  ode(obs_cmt=a, states=[a])
[odes]
  d/dt(a) = if ({clock} > 2.0) -0.1 else 0.0
[error_model]
  DV ~ additive(ADD)
"
        );
        parse_model_string(&src).unwrap_or_else(|e| panic!("{src}\n{e}"))
    };
    assert_located(&lagged("TAD"), "TAD");
    assert_located(&lagged("TAFD"), "TAFD");
    assert_analytic(&lagged("TIME"), "TIME");
}

/// The controls, each differing from a located model in the one thing that decides it.
#[test]
fn a_switch_nothing_can_move_is_not_located() {
    assert_analytic(
        &model("", "", "if (tau > 2.0) -KE * a else 0.0"),
        "a literal threshold on a clock",
    );
    assert_analytic(
        &model(TLAG, "LAGT = TLAG", "if (LAGT > 2.0) -KE * a else 0.0"),
        "a condition that cannot change during the integration",
    );
    // `SW` changes only where the walk re-evaluates `[individual_parameters]`, at records,
    // never inside a segment: its switch is at a data time no parameter moves.
    assert_analytic(
        &model(TLAG, "SW = TLAG * TIME", "if (SW > 0.5) -KE * a else 0.0"),
        "a parameter reading TIME",
    );
}

/// Each moving comparison is one switch, however often it is written, and only the moving
/// comparisons of a compound condition are: `TAD < 24` reads no parameter (no lag here).
///
/// Regression caught: a repeated comparison counted twice (two jumps at one crossing), or a
/// comparison no parameter reaches located at every dose.
#[test]
fn switches_are_counted_per_moving_comparison() {
    let rhs = "if (tau > LAGT && TAD < 24) -KE * a else 0.0 + 0.0 * (if (tau > LAGT) 1.0 else 2.0)";
    assert_located(&model(TLAG, "LAGT = TLAG", rhs), "one comparison, twice");
    let two = "if (tau > LAGT) -KE * a else (if (a < LAGT) 0.0 else -1.0)";
    assert_served(&model(TLAG, "LAGT = TLAG", two), 2, "two comparisons");
}

/// A model without a moving switch takes no new path (#2649): no switch program, its closure
/// is the one built before (served by the direct native call where it has one), and evaluating
/// it tells the integrator of no switch, so the driver never evaluates a switch function and
/// integrates bit for bit as before. The same model with a moving switch differs in each.
///
/// Regression caught: a switch-free model wrapped or noted (paying the closure route, or the
/// driver's switch evaluations), or a switch model that does not note its switches (its
/// crossings go unlocated on the prediction path while the recording locates them).
#[test]
fn a_switch_free_model_takes_no_new_path() {
    let eval_notes = |m: &CompiledModel| {
        let ode = m.ode_spec.as_ref().expect("an ODE model");
        let prog = ode.rhs_program.as_ref().expect("compiled");
        let p = vec![0.3; crate::types::EXT_PARAMS_LEN];
        let mut du = vec![0.0; ode.n_states];
        crate::ode::solver::take_switches();
        (ode.rhs)(&[1.0, 0.5], &p, 0.0, &mut du);
        let direct = prog.direct_f64(&*ode.rhs).is_some();
        (crate::ode::solver::take_switches(), direct, prog.direct_f64_native())
    };
    let free = model(TLAG, "LAGT = TLAG", "-KE * a");
    assert_eq!(switches(&free), 0);
    let (noted, direct, native) = eval_notes(&free);
    assert_eq!(noted, 0, "a switch-free model notes no switch");
    assert_eq!(direct, native, "a switch-free model keeps its direct native call");
    assert!(native, "the fixture has a native function, so the direct path is live");
    let moving = model(TLAG, "LAGT = TLAG", SWITCH);
    assert_eq!(switches(&moving), 1);
    let (noted, direct, _) = eval_notes(&moving);
    assert_eq!(noted, 1, "a switch model notes its switch");
    assert!(!direct, "a switch model runs its closure, which notes it");
}

/// At an exact-zero crossing endpoint, the driver and the unforced RHS must start
/// on the same side. The forced call exposes the arm the driver assigns to zero.
#[test]
fn zero_guard_uses_the_nonpositive_arm_for_every_comparison() {
    use crate::ode::solver::{crossed, switch_side, SWITCH_FORCE};

    for (op, equality) in [("<", 2.0), ("<=", 1.0), (">", 2.0), (">=", 1.0)] {
        let rhs = format!("if (tau {op} LAGT) 1.0 else 2.0");
        let m = model(TLAG, "LAGT = TLAG", &rhs);
        assert_eq!(switches(&m), 1, "{op}");
        let ode = m.ode_spec.as_ref().unwrap();
        let params = vec![0.3; crate::types::EXT_PARAMS_LEN];
        let eval = |tau, bias| {
            let mut du = [0.0; 3];
            (ode.rhs)(&[1.0, tau, bias], &params, 0.0, &mut du);
            (du[0], du[2])
        };
        let (arm, guard) = eval(0.3, 0.0);
        assert_eq!(guard, 0.0, "{op}");
        assert_eq!(arm, equality, "{op}");
        // Supply the exact landing directly so an adaptive step landing one ULP
        // away cannot hide a disagreement between the driver and the RHS.
        for tau in [0.2, 0.4] {
            let (incoming_arm, incoming_guard) = eval(tau, 0.0);
            assert_ne!(incoming_guard, 0.0, "{op}, tau = {tau}");
            assert_eq!(
                crossed(&[incoming_guard], &[guard], None),
                (incoming_arm != arm).then_some(0),
                "{op}, incoming tau = {tau}"
            );
        }
        for tau in [0.2, 0.3, 0.4] {
            let (arm, guard) = eval(tau, 0.0);
            let bias = if switch_side(guard) { SWITCH_FORCE } else { -SWITCH_FORCE };
            let (forced, _) = eval(tau, bias);
            assert_eq!(arm, forced, "{op}, tau = {tau}, guard = {guard}");
        }
        assert_ne!(eval(0.3, SWITCH_FORCE).0, equality, "{op}");
    }
}
