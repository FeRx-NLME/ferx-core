//! [`CompiledModel::jump_axes`]: per source of a jump the random effects it names, and, by
//! quadrature with the engine's own gradient, that no other one has `E[g] ≠ 0`.

use crate::estimation::saem_hmc::{Posterior, Target};
use crate::parser::model_parser::parse_model_string;
use crate::types::{CompiledModel, DoseEvent, FitOptions, RateMode, Subject};
use nalgebra::DVector;

const IV: &str = "pk one_cpt_iv(cl=CL, v=V)";
const IV_S: &str = "pk one_cpt_iv(cl=CL, v=V, f=S)";
const IV_LAG: &str = "pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)";
const ORAL_LAG: &str = "pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=ALAG)";

/// `ETA` is the effect under test, `ETB` sits on CL.
fn model(individual: &str, structural: &str, more: &str) -> String {
    format!(
        "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  theta TVV(20.0, 2.0, 200.0)\n  \
         theta TVX(1.0, 0.1, 20.0)\n  omega ETA ~ 0.09\n  omega ETB ~ 0.09\n  sigma ADD ~ 0.25\n\
         [individual_parameters]\n  CL = TVCL * exp(ETB)\n  V = TVV\n  KA = TVX\n{individual}\n\
         [structural_model]\n  {structural}\n{more}\n[error_model]\n  DV ~ additive(ADD)\n"
    )
}

fn ode(rhs: &str) -> String {
    format!("[odes]\n{rhs}")
}

const CENTRAL: &str = "ode(obs_cmt=central, states=[central])";

fn subject() -> Subject {
    Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.05, 3.0],
        observations: vec![4.6, 2.6],
        obs_cmts: vec![1; 2],
        cens: vec![0; 2],
        occasions: vec![1; 2],
        dose_occasions: vec![1],
        ..Default::default()
    }
}

fn infused(mode: RateMode) -> Subject {
    let mut s = subject();
    let rate = if mode == RateMode::Fixed { 80.0 } else { 0.0 };
    s.doses = vec![DoseEvent::new(0.0, 100.0, 1, rate, false, 0.0)];
    s.doses[0].rate_mode = mode;
    s
}

/// `E[g_j]·sd_j` by quadrature on a grid over the normal approximation, `None` where the engine
/// has no posterior or gradient.
fn score_means(model: &CompiledModel, s: &Subject) -> Option<Vec<f64>> {
    let p = &model.default_params;
    let at = Posterior::at(model, s, p, None, None, &FitOptions::default())?;
    let target = Target::at(model, s, p, None, false);
    let d = at.mode.len();
    let n: usize = match (d, model.ode_spec.is_some()) {
        (1, _) => 4001,
        (2, false) => 241,
        (2, true) => 121,
        _ => 41,
    };
    let lowest = target.nll(&at.mode);
    let sd: Vec<f64> = (&at.l * at.l.transpose()).diagonal().iter().map(|v| v.sqrt()).collect();
    let (mut mass, mut sums) = (0.0, vec![0.0; d]);
    for i in 0..n.pow(d as u32) {
        let x = DVector::from_fn(d, |j, _| {
            -8.0 + 16.0 * (((i / n.pow(j as u32)) % n) as f64 + 0.5) / n as f64
        });
        let z: Vec<f64> = (&at.l * x).iter().zip(&at.mode).map(|(a, b)| a + b).collect();
        let w = (lowest - target.nll(&z)).exp();
        if !(w > 1e-14 && w.is_finite()) {
            continue;
        }
        let g = target.nll_gradient(&z, None)?.gradient;
        mass += w;
        sums.iter_mut().zip(&g).for_each(|(s, g)| *s += w * g);
    }
    Some(sums.iter().zip(&sd).map(|(s, sd)| s / mass * sd).collect())
}

/// The set of `text` for `s` is `want`, and every effect whose score has a mean is in it.
fn check(label: &str, text: &str, s: &Subject, want: [bool; 2], failures: &mut Vec<String>) {
    let mut model = match parse_model_string(text) {
        Ok(m) => m,
        Err(e) => return failures.push(format!("{label}: does not parse: {e}")),
    };
    // A switch in TIME inside `[odes]` is stepped over, not stopped at: tight tolerances keep the
    // solver's error out of `E[g]`.
    if let Some(ode) = model.ode_spec.as_mut() {
        ode.solver_opts.reltol = 1e-10;
        ode.solver_opts.abstol = 1e-12;
    }
    let got = model.jump_axes(s);
    if got != want {
        failures.push(format!("{label}: set {got:?}, want {want:?}"));
    }
    match score_means(&model, s) {
        Some(means) => {
            let shown: Vec<String> = means.iter().map(|m| format!("{m:+.4}")).collect();
            println!("JSET {label}: set {got:?} E[g]·sd {}", shown.join(" "));
            for (j, m) in means.iter().enumerate() {
                if !(m.abs() < 0.01 || got[j]) {
                    failures.push(format!("{label}: E[g_{j}]·sd = {m:+.4} and not in the set"));
                }
            }
        }
        None => println!("JSET {label}: set {got:?} no gradient"),
    }
}

fn run(cases: Vec<(&str, String, Subject, [bool; 2])>) {
    let mut failures = Vec::new();
    for (label, text, s, want) in cases {
        check(label, &text, &s, want, &mut failures);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

const E: [bool; 2] = [true, false];
const NONE: [bool; 2] = [false, false];
const BOTH: [bool; 2] = [true, true];

#[test]
fn a_lag_jumps_for_a_subject_with_a_bolus() {
    let lag = "  ALAG = 1.0*exp(ETA)";
    let ode_lag = "  LAGTIME = 1.0*exp(ETA)";
    let route = format!(
        "{}\n[scaling]\n  obs_scale = V",
        ode("  d/dt(central) = first_order(ka=KA, lag=L) - CL/V*central")
    );
    run(vec![
        ("bolus", model(lag, IV_LAG, ""), subject(), E),
        // On the safe side: a dose that is absorbed first only bends.
        ("absorbed", model(lag, ORAL_LAG, ""), subject(), E),
        ("infusion", model(lag, IV_LAG, ""), infused(RateMode::Fixed), NONE),
        ("ode", model(ode_lag, CENTRAL, &ode("  d/dt(central) = -CL/V*central")), subject(), E),
        ("route lag", model("  L = 1.0*exp(ETA)", CENTRAL, &route), subject(), NONE),
        ("bend", model("  S = max(1.0, exp(ETA))", IV_S, ""), subject(), NONE),
        ("min, abs", model("  S = min(1.0, exp(ETA)) + abs(ETA)", IV_S, ""), subject(), NONE),
        (
            "modeled duration",
            model("  D1 = 1.0*exp(ETA)", IV, ""),
            infused(RateMode::ModeledDuration),
            NONE,
        ),
    ]);
}

#[test]
fn a_lag_jumps_under_an_infusion_where_the_time_since_the_dose_is_read() {
    let lag = "  ALAG = 1.0*exp(ETA)";
    let readout = "[scaling]\n  y = central / V * (1 + TAD)";
    let mut s = infused(RateMode::Fixed);
    s.doses.push(DoseEvent::new(2.0, 100.0, 1, 80.0, false, 0.0));
    s.dose_occasions = vec![1; 2];
    s.obs_times = vec![3.05, 5.0];
    s.observations = vec![9.0, 8.0];
    // ALAG2 is a lag by its name alone, on the second compartment's doses.
    let second = "  d/dt(depot) = -KA*depot\n  d/dt(central) = KA*depot/V - CL/V*central";
    let named = model(
        "  ALAG2 = 1.0*exp(ETA)",
        "ode(obs_cmt=central, states=[depot, central])",
        &ode(second),
    );
    let mut into_second = subject();
    into_second.doses = vec![DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0)];
    // A wide residual leaves mass on both sides of the arrival at the first observation.
    let noisy = model(lag, IV_LAG, readout).replace("sigma ADD ~ 0.25", "sigma ADD ~ 36.0");
    run(vec![("infusions, TAD read", noisy, s, E), ("lag by name", named, into_second, E)]);
}

#[test]
fn a_condition_jumps_through_intermediates_in_every_block() {
    let base = "[scaling]\n  obs_scale = ";
    let named =
        "  X = ETA * 2\n  Y = X + 1\n  if (Y > 1) {\n    S = 1.3\n  } else {\n    S = 1.0\n  }";
    let init = format!(
        "{}\n  init(central) = if (V2 > 1) 100 else 0",
        ode("  d/dt(central) = -CL/V*central")
    );
    let switch = "  d/dt(central) = if (W > 1) -CL/V*central else -0.5*CL/V*central";
    let timed = "  d/dt(central) = if (TIME > 1) -CL/V*central else -0.5*CL/V*central";
    run(vec![
        ("named intermediate", model(named, IV_S, ""), subject(), E),
        ("floor", model("  S = 1 + floor(4*ETA)/4", IV_S, ""), subject(), E),
        ("round", model("  S = 1 + round(4*ETA)/4", IV_S, ""), subject(), E),
        ("present", model("  S = 1 + exp(ETA)", IV_S, ""), subject(), NONE),
        (
            "obs_scale if",
            model("  W = ETA", IV, &format!("{base}if (W > 0) 1.3 else 1.0")),
            subject(),
            E,
        ),
        (
            "scaling intermediate",
            model("  W = ETA", IV, "[scaling]\n  Q = W + 1\n  obs_scale = if (Q > 1) 1.3 else 1.0"),
            subject(),
            E,
        ),
        ("init if", model("  V2 = exp(ETA)", CENTRAL, &init), subject(), E),
        ("ode switch", model("  W = exp(ETA)", CENTRAL, &ode(switch)), subject(), E),
        ("time", model("  S = if (TIME > 1) exp(ETA) else 1.0", IV_S, ""), subject(), NONE),
        ("time, ode", model("  S = exp(0.1*ETA)", CENTRAL, &ode(timed)), subject(), NONE),
        ("covariate", model("  S = if (WT > 70) 1.2 else exp(ETA)", IV_S, ""), subject(), NONE),
    ]);
}

#[test]
fn what_cannot_be_followed_takes_every_effect() {
    let switch = ode("  d/dt(central) = if (central > 2) -CL/V*central else -0.5*CL/V*central");
    let readout = "[scaling]\n  y = if (central / V > 3) 1.3*central/V else central/V";
    let tad = "[scaling]\n  y = if (TAD > 2) 2*central/V else central/V";
    run(vec![
        ("ode state switch", model("  F1 = exp(0.1*ETA)", CENTRAL, &switch), subject(), BOTH),
        ("readout on state", model("  S = exp(0.1*ETA)", IV_S, readout), subject(), BOTH),
        ("since the dose", model("  ALAG = 1.0*exp(ETA)", ORAL_LAG, tad), subject(), BOTH),
        ("mod", model("  S = 1 + (ETA + 5) mod 0.4", IV_S, ""), subject(), BOTH),
    ]);
}

#[test]
fn occasion_effects_are_named_per_occasion() {
    let kappa = |individual: &str, structural: &str| {
        model(individual, structural, "")
            .replace("omega ETB ~ 0.09", "kappa K ~ 0.09")
            .replace("exp(ETB)", "exp(ETA)")
    };
    // z = [ETA, K].
    run(vec![
        ("kappa lag", kappa("  ALAG = 1.0*exp(K)", IV_LAG), subject(), [false, true]),
        ("kappa condition", kappa("  S = if (K > 0) 1.3 else 1.0", IV_S), subject(), [false, true]),
    ]);

    let parsed = parse_model_string(&kappa("  ALAG = 1.0*exp(K)", IV_LAG)).expect("parses");
    let mut s = subject();
    s.doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(24.0, 100.0, 1, 50.0, false, 0.0),
    ];
    s.dose_occasions = vec![1, 2];
    s.obs_times = vec![1.0, 25.0];
    s.occasions = vec![1, 2];
    assert_eq!(parsed.jump_axes(&s), [false, true, true], "one flag per occasion's κ");
}

#[cfg(feature = "survival")]
#[test]
fn event_count_binary_and_markov_blocks() {
    use crate::types::{EventType, ObsRecord};
    let text = |block: &str| {
        format!(
            "[parameters]\n  theta TVL(10.0, 0.1, 100.0)\n  omega ETA ~ 0.25\n  omega ETB ~ 0.25\n{block}\n"
        )
    };
    let tte = |scale: &str| {
        text(&format!("[event_model]\n  cmt = 2\n  family = exponential\n  scale = {scale}"))
    };
    let event = Subject {
        id: "1".into(),
        obs_records: vec![ObsRecord::Event {
            time: 8.0,
            event_type: EventType::Exact,
            entry_time: 0.0,
            cmt: 2,
        }],
        ..Default::default()
    };
    let clocked = model(
        "  LAGTIME = 1.0*exp(ETA)",
        CENTRAL,
        &format!(
            "{}\n[scaling]\n  obs_scale = V\n[event_model]\n  cmt = 2\n  hazard = 0.1 * (1.0 + TAD) * CL / 3.0",
            ode("  d/dt(central) = -CL/V*central")
        ),
    );
    let mut infused_twice = event.clone();
    infused_twice.doses = vec![
        DoseEvent::new(0.0, 100.0, 1, 80.0, false, 0.0),
        DoseEvent::new(2.0, 100.0, 1, 80.0, false, 0.0),
    ];
    infused_twice.dose_occasions = vec![1; 2];
    infused_twice.obs_records = vec![ObsRecord::Event {
        time: 3.05,
        event_type: EventType::Exact,
        entry_time: 0.0,
        cmt: 2,
    }];
    run(vec![
        (
            "tte if",
            tte("if (ETA > -2.1) TVL*1.5*exp(ETA + ETB) else TVL*exp(ETA + ETB)"),
            event.clone(),
            E,
        ),
        ("tte smooth", tte("TVL*exp(ETA + ETB)"), event.clone(), NONE),
        ("tte TAD hazard", clocked, infused_twice, E),
    ]);
    for (label, block) in [
        ("binary", "[binary_model]\n  cmt = 2\n  logit = if (ETA > 0) 1.0 + ETB else ETB"),
        ("count", "[count_model]\n  cmt = 2\n  type = poisson\n  lambda = TVL * exp(ETB) * (1 + floor(ETA))"),
        ("markov", "[markov_model]\n  type = ctmm\n  cmt = 2\n  states = [a=0, b=1]\n  transition a -> b = if (ETA > 0) exp(ETB) else 1.0\n  transition b -> a = 1.0"),
        ("markov smooth", "[markov_model]\n  type = ctmm\n  cmt = 2\n  states = [a=0, b=1]\n  transition a -> b = exp(ETB + ETA)\n  transition b -> a = 1.0"),
    ] {
        if label.starts_with("markov") && !cfg!(feature = "markov") {
            continue;
        }
        let model = parse_model_string(&text(block)).unwrap_or_else(|e| panic!("{label}: {e}"));
        let want = if label == "markov smooth" { NONE } else { E };
        assert_eq!(model.jump_axes(&event), want, "{label}");
    }
}
