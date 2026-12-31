//! The sum over the intervals between a likelihood's jumps: against quadrature, against the
//! ordinary term where a place cannot matter, and its gradient against differences.
use super::*;
use crate::estimation::mixture::{mixture_ofv, mixture_ofv_with_modes, mixture_outer_gradient};
use crate::estimation::outer_optimizer::{outer_fd_fallback_warning, OuterFdDeclineLog};
use crate::parser::model_parser::parse_model_string;
use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
use crate::types::{DoseEvent, OmegaMatrix, Subject};

/// `ETA` moves the jump, `ETB` sits on CL, a block joins them.
fn model(individual: &str, structural: &str, more: &str) -> CompiledModel {
    let text = format!(
        "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  theta TVV(20.0, 2.0, 200.0)\n  \
         theta TVX(1.0, 0.1, 20.0)\n  theta CUT(0.1, -5.0, 5.0)\n  \
         block_omega (ETB, ETA) = [0.09, 0.04, 0.16]\n  sigma ADD ~ 0.25\n\
         [individual_parameters]\n  CL = TVCL * exp(ETB)\n  V = TVV\n{individual}\n\
         [structural_model]\n  {structural}\n{more}\n[error_model]\n  DV ~ additive(ADD)\n"
    );
    parse_model_string(&text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn lagged() -> CompiledModel {
    model("  ALAG = TVX * (WT/70)^CUT * exp(ETA)", "pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)", "")
}

fn conditional() -> CompiledModel {
    model(
        "  S = if (TVX * exp(ETA) > 1 + CUT) 1.25 else 1.0",
        "pk one_cpt_iv(cl=CL, v=V)",
        "[scaling]\n  obs_scale = S",
    )
}

/// The compared quantity is a sum of the two correlated effects, inside an arm.
fn summed() -> CompiledModel {
    model(
        "  if (CL * 2 > TVX * 7 * exp(ETA)) {\n    S = 1.2\n  } else {\n    S = 1.0\n  }",
        "pk one_cpt_iv(cl=CL, v=V)",
        "[scaling]\n  obs_scale = S",
    )
}

/// Two compared quantities, correlated: a lag and a condition on the clearance.
fn two() -> CompiledModel {
    model(
        "  ALAG = TVX * exp(ETA)\n  S = if (ETB > CUT) 1.2 else 1.0",
        "pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)",
        "[scaling]\n  obs_scale = S",
    )
}

fn stepped() -> CompiledModel {
    model("  F = 1 + 0.2 * floor(TVX * exp(ETA))", "pk one_cpt_iv(cl=CL, v=V, f=F)", "")
}

fn jumping() -> [(&'static str, CompiledModel); 5] {
    [
        ("lag", lagged()),
        ("if", conditional()),
        ("floor", stepped()),
        ("sum", summed()),
        ("two", two()),
    ]
}

fn subject(observations: [f64; 5]) -> Subject {
    Subject {
        id: "1".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(3.0, 100.0, 1, 0.0, false, 0.0),
        ],
        obs_times: vec![0.5, 1.0, 1.7, 4.3, 6.0],
        observations: observations.to_vec(),
        obs_cmts: vec![1; 5],
        cens: vec![0; 5],
        occasions: vec![1; 5],
        dose_occasions: vec![1; 2],
        covariates: [("WT".to_string(), 81.0)].into_iter().collect(),
        ..Default::default()
    }
}

fn population() -> Population {
    Population {
        subjects: vec![subject([0.3, -0.2, 4.4, 7.9, 6.0]), subject([0.1, 4.8, 4.0, 8.4, 6.2])],
        covariate_names: vec!["WT".into()],
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

fn options(method: EstimationMethod) -> FitOptions {
    FitOptions { method, methods: vec![method], inner_tol: 1e-10, ..FitOptions::default() }
}

fn classes_of(m: &CompiledModel, p: &Population) -> ModelParameters {
    let split = of_stage(m, p, &m.default_params, &options(EstimationMethod::FoceI));
    assert!(split.warnings.is_empty(), "{:?}", split.warnings);
    split.params.expect("a jump")
}

/// The exact gradient at `at` against central differences of the objective, in every free packed
/// coordinate, and no term of it differenced.
fn check_gradient(name: &str, m: &CompiledModel, pop: &Population, at: &ModelParameters) {
    check_gradient_by(&[EstimationMethod::FoceI, EstimationMethod::Laplace], name, m, pop, at);
}

fn check_gradient_by(
    methods: &[EstimationMethod], name: &str, m: &CompiledModel, pop: &Population,
    at: &ModelParameters,
) {
    let held = packed_fixed_mask(at);
    let _fit = kj::register(m, &pop.subjects);
    let x = pack_params(at);
    let at = unpack_params(&x, at);
    for &method in methods {
        let o = options(method);
        let (eval, modes) = mixture_ofv_with_modes(m, pop, &at, &o, None);
        // What the outer loop hands on is whole: the κ̂ are in the modes, once.
        assert!(modes.kappas.is_empty(), "{name}: κ̂ beside the modes that hold them");
        assert!(eval.etas_by_class[0].iter().all(|m| m.len() > 6), "{name}: no jump was found");
        let value = |x: &[f64]| {
            let warm = Some(&eval.etas_by_class[..]);
            mixture_ofv(m, pop, &unpack_params(x, &at), &o, warm).ofv
        };
        let log = OuterFdDeclineLog::new(pop.subjects.len());
        let g = mixture_outer_gradient(m, pop, &at, &x, &o, &eval, Some(&modes), &log, None);
        let fell = outer_fd_fallback_warning(pop, &log);
        assert!(fell.is_none(), "{name}: {fell:?}");
        for k in (0..x.len()).filter(|&k| !held[k]) {
            let h = 1e-4;
            let step = |s: f64| {
                let mut x = x.clone();
                x[k] += s * h;
                value(&x)
            };
            let d = (8.0 * (step(1.0) - step(-1.0)) - (step(2.0) - step(-2.0))) / (12.0 * h);
            let tol = 1e-6 * (1.0 + d.abs());
            assert!((g[k] - d).abs() < tol, "{name} {method:?} x[{k}]: {} is not {d}", g[k]);
        }
    }
}

/// Each source of a jump (a place moves with θ, a covariate's θ and Ω).
#[test]
fn the_gradient_is_the_difference_of_the_objective() {
    let pop = population();
    for (name, m) in jumping() {
        check_gradient(name, &m, &pop, &classes_of(&m, &pop));
    }
}

/// The classes of a `[mixture]` each hold their own: a lag whose typical value, variance and
/// residual error differ between them.
#[test]
fn a_mixture_of_split_likelihoods_has_its_gradient() {
    let text = "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  theta TVV(20.0, 2.0, 200.0)\n  \
        theta LAG1(1.0, 0.1, 20.0)\n  theta LAG2(1.6, 0.1, 20.0)\n  \
        theta P1(0.4, 0.001, 0.999)\n  omega ETB ~ 0.09\n  omega ETA ~ 0.16\n  \
        sigma ADD ~ 0.25\n[mixture]\n  nsub = 2\n  p(1) = P1\n  omega(2) ETA ~ 0.1\n  \
        sigma(2) ADD ~ 0.4\n[individual_parameters]\n  CL = TVCL * exp(ETB)\n  V = TVV\n  \
        ALAG = (if (MIXNUM == 1) LAG1 else LAG2) * exp(ETA)\n[structural_model]\n  \
        pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)\n[error_model]\n  DV ~ additive(ADD)\n";
    let m = parse_model_string(text).unwrap_or_else(|e| panic!("{e}"));
    let pop = population();
    let split = of_stage(&m, &pop, &m.default_params, &options(EstimationMethod::FoceI));
    assert!(split.splits && split.params.is_none(), "{:?}", split.warnings);
    check_gradient("mixture", &m, &pop, &m.default_params);
}

/// The covariance step's R is the second difference of the objective, its S the scores'.
#[test]
fn the_covariance_step_differentiates_the_sum() {
    let (m, pop) = (lagged(), population());
    let at = classes_of(&m, &pop);
    let _fit = kj::register(&m, &pop.subjects);
    let (x, o) = (pack_params(&at), options(EstimationMethod::FoceI));
    let h = hessian(&m, &pop, &at, &x, &o);
    let warm = mixture_ofv(&m, &pop, &at, &o, None).etas_by_class;
    let value = |j: usize, a: f64, k: usize, b: f64| {
        let mut x = x.clone();
        x[j] += a;
        x[k] += b;
        mixture_ofv(&m, &pop, &unpack_params(&x, &at), &o, Some(&warm)).ofv
    };
    let e = 1e-3;
    for (j, k) in (0..x.len()).flat_map(|j| (0..=j).map(move |k| (j, k))) {
        let d = (value(j, e, k, e) - value(j, e, k, -e) - value(j, -e, k, e) + value(j, -e, k, -e))
            / (4.0 * e * e);
        assert!(
            (h[(j, k)] - d).abs() < 1e-3 * (1.0 + d.abs()),
            "R[{j},{k}]: {} is not {d}",
            h[(j, k)]
        );
    }
    let rows = score_rows(&m, &pop, &at, &x, &o);
    let log = OuterFdDeclineLog::new(2);
    let eval = mixture_ofv(&m, &pop, &at, &o, None);
    let g = mixture_outer_gradient(&m, &pop, &at, &x, &o, &eval, None, &log, None);
    for k in 0..x.len() {
        let sum = 2.0 * (rows[0][k] + rows[1][k]);
        assert!((sum - g[k]).abs() < 1e-6 * (1.0 + sum.abs()), "S[{k}]: {sum} is not {}", g[k]);
    }
}

/// `−2 log L` of the population by a grid of midpoints over both effects.
fn by_quadrature(m: &CompiledModel, pop: &Population, p: &ModelParameters) -> f64 {
    // The first effect's cut, at 0.1, is an edge of its cells of 0.02.
    let (n, reach) = ([210, 4000], 7.0);
    let sd = [0, 1].map(|k| p.omega.matrix[(k, k)].sqrt());
    let h = [0, 1].map(|k| 2.0 * reach * sd[k] / n[k] as f64);
    let at = |k: usize, i: usize| -reach * sd[k] + (i as f64 + 0.5) * h[k];
    let one = |s: &Subject| {
        let nll = |e: &[f64]| {
            crate::stats::likelihood::individual_nll(m, s, &p.theta, e, &p.omega, &p.sigma.values)
        };
        let sum: f64 = (0..n[0])
            .flat_map(|i| (0..n[1]).map(move |j| (i, j)))
            .map(|(i, j)| (-nll(&[at(0, i), at(1, j)])).exp())
            .sum();
        -2.0 * (sum * h[0] * h[1] / std::f64::consts::TAU).ln()
    };
    pop.subjects.iter().map(one).sum()
}

/// With nodes inside the intervals the sum is the integral, a condition whose sides agree
/// included; with one node it is near it, where one normal for the whole line is not.
#[test]
fn the_sum_is_the_integral() {
    let pop = population();
    let nothing = model(
        "  S = if (ETA > 0.1) 1 else 1",
        "pk one_cpt_iv(cl=CL, v=V)",
        "[scaling]\n  obs_scale = S * exp(0.2 * ETA)",
    );
    for (name, m) in jumping().into_iter().chain([("none", nothing)]) {
        let at = classes_of(&m, &pop);
        let _fit = kj::register(&m, &pop.subjects);
        let exact = by_quadrature(&m, &pop, &at);
        let agq = FitOptions { n_agq: 9, ..options(EstimationMethod::Laplace) };
        let by = |o: &FitOptions| mixture_ofv(&m, &pop, &at, o, None).ofv - exact;
        let errors = [
            by(&agq),
            by(&options(EstimationMethod::Laplace)),
            by(&options(EstimationMethod::FoceI)),
        ];
        println!("{name}: {exact} {errors:?}");
        assert!(errors[0].abs() < 5e-3, "{name}: 9 nodes are off by {}", errors[0]);
        // FOCEI leaves out the curvature of a prediction far from its data.
        assert!(errors[1].abs() < 0.3 && errors[2].abs() < 1.0, "{name}: {errors:?}");
    }
}

/// The sum at `at` is the ordinary term: nothing reaches its place.
fn check_ordinary(name: &str, m: &CompiledModel, pop: &Population) {
    let at = classes_of(m, pop);
    for method in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
        let o = options(method);
        let schedules =
            o.agq_nodes().map(|_| crate::estimation::inner_optimizer::build_schedule_cache(m, pop));
        let quad = quadrature(m, &o, schedules.as_deref());
        let plain = |(i, s)| {
            2.0 * class_term(m, s, &m.default_params, None, &o, quad.as_ref().map(|q| (q, i))).0
        };
        let plain: f64 = pop.subjects.iter().enumerate().map(plain).sum();
        let sum = mixture_ofv(m, pop, &at, &o, None).ofv;
        assert!(
            (sum - plain).abs() < 1e-7 * plain.abs(),
            "{name} {method:?}: {sum} is not {plain}"
        );
    }
}

/// A place 12 sd out, in the coordinates of the twin.
#[test]
fn a_place_out_of_reach_changes_nothing() {
    let m = model(
        "  S = if (ETA > 4.8) 9 else 1",
        "pk one_cpt_iv(cl=CL, v=V)",
        "[scaling]\n  obs_scale = S * exp(0.2 * ETA)",
    );
    check_ordinary("eta", &m, &population());
}

/// An effect that the engine reads by its slot keeps its own scale beside a jumping one that is
/// correlated with it.
#[test]
fn a_jump_beside_an_effect_of_the_residual_error() {
    let of = |individual: &str, lag: &str| {
        let text = format!(
            "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  theta TVV(20.0, 2.0, 200.0)\n  \
             theta TVX(1.0, 0.1, 20.0)\n  \
             block_omega (ETB, ER, ETA) = [0.09, 0.03, 0.1, 0.04, 0.05, 0.16]\n  \
             sigma ADD ~ 0.25\n[individual_parameters]\n  CL = TVCL * exp(ETB)\n  V = TVV\n\
             {individual}\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V{lag})\n\
             [error_model]\n  DV ~ additive(ADD)\n  iiv_on_ruv = ER\n"
        );
        parse_model_string(&text).unwrap_or_else(|e| panic!("{e}\n{text}"))
    };
    let pop = population();
    let m = of("  F = if (ETA > 4.8) 2 else exp(0.2 * ETA)", ", f=F");
    check_ordinary("residual", &m, &pop);
    let m = of("  ALAG = TVX * exp(ETA)", ", lagtime=ALAG");
    check_gradient("residual", &m, &pop, &classes_of(&m, &pop));
}

/// No random effect moves a jump: no classes, and the stage keeps its own parameters.
#[test]
fn a_smooth_model_is_left_alone() {
    let m = model("", "pk one_cpt_iv(cl=CL, v=V)", "[scaling]\n  obs_scale = exp(ETA)");
    assert!(m.jumps.as_ref().is_none_or(|j| j.classes(&m, &population().subjects).is_none()));
    let split = of_stage(&m, &population(), &m.default_params, &options(EstimationMethod::FoceI));
    assert!(!split.splits && split.params.is_none() && split.warnings.is_empty());
}

/// Two occasions of one dose each; `lag` is the lag's exponent.
fn over_occasions(lag: &str, more: &str) -> CompiledModel {
    let text = format!(
        "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  theta TVV(20.0, 2.0, 200.0)\n  \
         theta TVX(1.0, 0.1, 20.0)\n  block_omega (ETB, ETA) = [0.09, 0.04, 0.16]\n  \
         block_kappa (KCL, KLAG) = [0.04, 0.02, 0.06]\n  sigma ADD ~ 0.25\n\
         [individual_parameters]\n  CL = TVCL * exp(ETB + KCL)\n  V = TVV\n  \
         ALAG = TVX * exp({lag})\n{more}\n[structural_model]\n  \
         pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)\n[scaling]\n  obs_scale = exp(0.2 * ETA)\n\
         [error_model]\n  DV ~ additive(ADD)\n[fit_options]\n  iov_column = OCC\n"
    );
    parse_model_string(&text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn in_occasions(mut p: Population) -> Population {
    for s in &mut p.subjects {
        s.occasions = vec![1, 1, 1, 2, 2];
        s.dose_occasions = vec![1, 2];
    }
    p
}

/// A lag that moves with the effects between subjects, of an occasion, or both, from one
/// reference class.
#[test]
fn the_gradient_over_occasions_is_the_difference_of_the_objective() {
    let pop = in_occasions(population());
    for lag in ["ETA", "KLAG", "ETA + KLAG"] {
        let m = over_occasions(lag, "");
        check_gradient(lag, &m, &pop, &classes_of(&m, &pop));
    }
}

/// A place out of reach leaves the ordinary term of the occasions' own engine: the twin reads
/// each occasion's effects where that engine does.
#[test]
fn the_twin_over_occasions_is_the_model() {
    let mut pop = in_occasions(population());
    // The dose is there before every record, whatever its lag.
    for s in &mut pop.subjects {
        s.doses.iter_mut().for_each(|d| d.rate = 200.0);
    }
    let m = over_occasions("ETA + KLAG", "  F = if (ETA + KLAG > 3.1) 2 else 1");
    check_ordinary("occasions", &m, &pop);
}

/// One quantity at a time from a reference class against every choice of classes.
#[test]
fn a_reference_class_is_near_the_full_sum() {
    let pop = in_occasions(population());
    let o = options(EstimationMethod::FoceI);
    for lag in ["KLAG", "ETA + KLAG"] {
        let m = over_occasions(lag, "");
        let mut at = classes_of(&m, &pop);
        // Records this noisy leave several classes open in both occasions.
        at.sigma.values[0] = 2.0;
        let twin = Twin::of(&m, &pop, &o).expect("a jump");
        let stage = Stage::new(&twin, &at);
        for i in 0..2 {
            let one = stage.solve(i, None, None).nll;
            let c = stage.coordinates(i).expect("a jump");
            assert!(c.by_axis);
            let sizes = c.stretches();
            let mut at = vec![Vec::new()];
            for &n in &sizes {
                let longer = |a: Vec<usize>| (0..n).map(move |k| [&a[..], &[k]].concat());
                at = at.into_iter().flat_map(longer).collect();
            }
            let f = |at: Vec<usize>| {
                let class = twin.jumps.class(&c, at);
                let p = twin.jumps.in_class(&stage.lowered, &c, &class);
                class_term(&twin.jumps.twin, stage.subject(i), &p, None, &o, None).0 - class.ln_p
            };
            let f: Vec<f64> = at.into_iter().map(f).collect();
            let all = combine(&f, &vec![Some(0); f.len()]).0;
            println!("{lag} {i}: {one} against {all}");
            assert!((one - all).abs() < 0.1, "{lag} {i}: {one} is not {all}");
        }
    }
}

/// `omegas` in place of the joint block, for a lag whose effect is `ETA`.
fn with_priors(omegas: &str, structural: &str, more: &str) -> CompiledModel {
    let text = format!(
        "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  theta TVV(20.0, 2.0, 200.0)\n  \
         theta TVX(1.0, 0.1, 20.0)\n  theta NU(6.0, 2.5, 50.0)\n{omegas}\n  sigma ADD ~ 0.25\n\
         [individual_parameters]\n  CL = TVCL * exp(ETB)\n  V = TVV\n  \
         ALAG = TVX * exp(ETA)\n[structural_model]\n  {structural}\n{more}\n\
         [error_model]\n  DV ~ additive(ADD)\n"
    );
    parse_model_string(&text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

/// A density on the jumping effect is cut on its normal score, with an edge or without; one on
/// another effect stays the prior it is.
#[test]
fn a_density_beside_a_jump_or_on_it_is_summed_too() {
    // A t quantile is a root per evaluation: one subject, and no grid over it.
    let mut pop = population();
    pop.subjects.truncate(1);
    let pk = "pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)";
    for (name, omegas, on) in [
        ("t on it", "  omega ETB ~ 0.09\n  omega ETA ~ 0.16 density t(NU)", true),
        ("laplace on it", "  omega ETB ~ 0.09\n  omega ETA ~ 0.16 density laplace", true),
        ("t beside it", "  omega ETB ~ 0.09 density t(NU)\n  omega ETA ~ 0.16", false),
    ] {
        let m = with_priors(omegas, pk, "");
        let o = options(EstimationMethod::FoceI);
        let at = &m.default_params;
        let scores = crate::estimation::normal_scores::of_stage(&m, at, o.method, &o);
        assert_eq!(scores.is_some(), on, "{name}");
        let lowered = scores.map(|s| s.lower(at));
        let (m, at) = match (scores, &lowered) {
            (Some(s), Some(p)) => (&s.model, p),
            _ => (&m, at),
        };
        let split = of_stage(m, &pop, at, &o);
        assert!(split.warnings.is_empty(), "{name}: {:?}", split.warnings);
        let at = split.params.expect("a jump");
        check_gradient_by(&[EstimationMethod::FoceI], name, m, &pop, &at);
        if name != "laplace on it" {
            continue;
        }
        let exact = by_quadrature(m, &pop, &at);
        let agq = FitOptions { n_agq: 9, ..options(EstimationMethod::Laplace) };
        let error = mixture_ofv(m, &pop, &at, &agq, None).ofv - exact;
        println!("{name}: {exact} {error}");
        assert!(error.abs() < 2e-2, "{name}: 9 nodes are off by {error}");
    }
}

/// A state's diffusion changes the terms, not the intervals.
#[test]
fn a_diffusion_beside_a_jump_is_summed_too() {
    let mut pop = population();
    // The amount is the observation: a readout is not scaled under a diffusion.
    pop.subjects.iter_mut().flat_map(|s| &mut s.doses).for_each(|d| d.amt = 5.0);
    let m = with_priors(
        "  omega ETB ~ 0.09\n  omega ETA ~ 0.16",
        "ode(obs_cmt=central, states=[central])",
        "[odes]\n  d/dt(central) = -CL/V * central\n[diffusion]\n  central ~ 0.5",
    );
    check_gradient("diffusion", &m, &pop, &classes_of(&m, &pop));
}

fn warnings(m: &CompiledModel, pop: &Population) -> Vec<String> {
    of_stage(m, pop, &m.default_params, &options(EstimationMethod::FoceI)).warnings
}

const ODE: &str = "ode(obs_cmt=central, states=[central])";

/// A condition on a parameter in the right-hand side or an initial state splits as the same
/// condition on the parameter itself does; one on a state or the clock bends.
#[test]
fn a_condition_in_the_odes_is_read() {
    let pop = population();
    let o = options(EstimationMethod::FoceI);
    let of = |individual: &str, odes: &str| {
        let more = format!("[odes]\n{odes}\n[scaling]\n  obs_scale = V");
        model(&format!("  X = TVX * exp(ETA)\n{individual}"), ODE, &more)
    };
    let value = |m: &CompiledModel| mixture_ofv(m, &pop, &classes_of(m, &pop), &o, None).ofv;
    let want =
        value(&of("  K = if (X > 1.1) 3 * CL / V else CL / V", "  d/dt(central) = -K * central"));
    for odes in [
        "  d/dt(central) = -CL / V * central * (if (X > 1.1) 3 else 1)",
        "  K = if (X > 1.1) 3 * CL / V else CL / V\n  d/dt(central) = -K * central",
        "  if (X > 1.1) {\n    K = 3 * CL / V\n  } else {\n    K = CL / V\n  }\n  \
         d/dt(central) = -K * central",
    ] {
        let got = value(&of("", odes));
        assert!((got - want).abs() < 1e-5, "{odes}: {got} is not {want}");
    }
    let m =
        of("", "  init(central) = if (X > 1.1) 60 else 10\n  d/dt(central) = -CL / V * central");
    let split = of_stage(&m, &pop, &m.default_params, &o);
    assert!(split.splits && split.warnings.is_empty(), "{:?}", split.warnings);
    let m = of("", "  d/dt(central) = -CL / V * central * (if (central > 40 * X) 3 else 1)");
    let split = of_stage(&m, &pop, &m.default_params, &o);
    assert!(!split.splits && split.warnings.is_empty(), "{:?}", split.warnings);
}

/// A covariate or the time of an `EVID=2` record or a reset decides a condition as one of an
/// observation does.
#[test]
fn a_condition_at_a_record_without_an_observation_is_read() {
    let mut pop = population();
    for s in &mut pop.subjects {
        let wt = |v: f64| std::collections::HashMap::from([("WT".to_string(), v)]);
        s.pk_only_times = vec![2.0];
        s.pk_only_occasions = vec![1];
        s.pk_only_covariates = vec![wt(95.0)];
        s.obs_covariates = vec![wt(60.0); 5];
        s.dose_covariates = vec![wt(60.0); 2];
    }
    let m = model(
        "  if (WT * exp(ETA) > 85) {\n    CL = TVCL * 2 * exp(ETB)\n  }",
        "pk one_cpt_iv(cl=CL, v=V)",
        "",
    );
    let at = classes_of(&m, &pop);
    let agq = FitOptions { n_agq: 9, ..options(EstimationMethod::Laplace) };
    let (got, want) = (mixture_ofv(&m, &pop, &at, &agq, None).ofv, by_quadrature(&m, &pop, &at));
    assert!((got - want).abs() < 2e-2, "{got} is not {want}");
}

/// What the search along the effects cannot settle is said, and what only bends, or moves with
/// an effect that has no slope at 0, is not taken for a step in a θ.
#[test]
fn an_unsettled_jump_is_named_and_a_bend_is_not() {
    let pop = population();
    let pk = "pk one_cpt_iv(cl=CL, v=V)";
    let scaled = |s: &str| model(&format!("  S = {s}"), pk, "[scaling]\n  obs_scale = S");
    for s in ["if (ETA * ETB > 0.02) 1.4 else 1", "if (sin(200 * ETA) > 0.9) 1.6 else 1"] {
        let got = warnings(&scaled(s), &pop);
        assert!(got.iter().any(|w| w.starts_with("W_JUMP_NOT_SPLIT")), "{s}: {got:?}");
    }
    let state = "[odes]\n  d/dt(central) = -CL / V * central\n[scaling]\n  \
                 y = central / V * (if (central > 40 * exp(ETA)) 1.2 else 1)";
    let got = warnings(&model("", "ode(states=[central])", state), &pop);
    assert!(got.iter().any(|w| w.contains("reads a model state")), "{got:?}");
    for s in [
        "min(TVX, 5) * exp(ETA)",
        "clamp(TVX * exp(ETA), CUT, 8)",
        "if (ETA * ETA > CUT) 1.4 else 1",
        "if (abs(ETA - CUT) < 0.004) 1.8 else 1",
        "if (abs(TVX * exp(ETA) - 1.12) < 0.05) 1.8 else 1",
    ] {
        let got = warnings(&scaled(s), &pop);
        assert!(got.is_empty(), "{s}: {got:?}");
    }
    let got = warnings(&scaled("if (TVX > 1.1) 1.4 else 1"), &pop);
    assert!(got.iter().any(|w| w.starts_with("W_JUMP_IN_THETA")), "{got:?}");
}

/// From the modes at other parameters the objective is the one from cold: where a place comes
/// into the searched range or leaves it, and where a class that did not count begins to.
#[test]
fn the_objective_does_not_depend_on_the_modes_it_starts_from() {
    let pop = population();
    for (name, m) in jumping() {
        let first = classes_of(&m, &pop);
        // The pairing of the classes is the methods' in common; one model runs both.
        let both = [EstimationMethod::FoceI, EstimationMethod::Laplace];
        for method in both.into_iter().take(if name == "lag" { 2 } else { 1 }) {
            let o = options(method);
            let at = |sd: f64, x: f64| {
                let mut p = first.clone();
                p.theta[2] = x;
                let omega = first.omega.matrix.map_with_location(|i, j, v| {
                    v * [i, j].iter().filter(|k| **k == 1).map(|_| sd / 0.4).product::<f64>()
                });
                let names = first.omega.eta_names.clone();
                p.omega = OmegaMatrix::from_matrix(omega, names, false);
                parameters(&ModelParameters { mixture: None, ..p }).expect("one class")
            };
            // The first place of a lag at record 0.5 leaves 37 sd between .0187 and .0188.
            let points = [(0.0186, 1.0), (0.0189, 1.0), (0.1, 1.6), (0.4, 2.4), (0.05, 1.0)];
            let mut warm: Option<Vec<Vec<DVector<f64>>>> = None;
            for (sd, x) in points {
                let p = at(sd, x);
                let cold = mixture_ofv(&m, &pop, &p, &o, None).ofv;
                let eval = mixture_ofv(&m, &pop, &p, &o, warm.as_deref());
                let gap = eval.ofv - cold;
                assert!(
                    gap.abs() < 1e-5,
                    "{name} {method:?} at {sd}, {x}: {} is not {cold}",
                    eval.ofv
                );
                warm = Some(eval.etas_by_class);
            }
        }
    }
}

/// The methods that never split say so where the likelihood jumps: a lag before a bolus and a
/// condition, and not a lag before absorption, which only bends it.
#[test]
fn a_method_that_does_not_split_names_the_effects() {
    let pop = population();
    let oral = "pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=ALAG)";
    let oral = model("  KA = 1.2\n  ALAG = TVX * exp(ETA)", oral, "");
    let smooth = model("", "pk one_cpt_iv(cl=CL, v=V)", "[scaling]\n  obs_scale = exp(ETA)");
    use EstimationMethod::{Foce, FoceGn, FoceGnHybrid, Vi};
    for method in [Foce, FoceGn, FoceGnHybrid, Vi] {
        let of = |m: &CompiledModel| of_stage(m, &pop, &m.default_params, &options(method));
        for m in [lagged(), conditional()] {
            let split = of(&m);
            assert!(!split.splits && split.params.is_none(), "{method:?} changed the stage");
            assert_eq!(split.warnings.len(), 1, "{method:?}: {:?}", split.warnings);
            assert!(split.warnings[0].contains("jumps in ETA:"), "{:?}", split.warnings);
        }
        for m in [&oral, &smooth] {
            assert!(of(m).warnings.is_empty(), "{method:?}: {:?}", of(m).warnings);
        }
    }
}

/// The bound on a record is below its likelihood at every prediction, and reached or nearly so.
#[test]
fn the_bound_of_a_record_is_its_largest_likelihood() {
    for y in [-3.0, 0.0, 0.02, 1.0, 40.0] {
        for (a, b) in [(1.0, 0.0), (0.3, 0.1), (0.3, 0.9), (0.0, 0.2), (2.0, 3.0)] {
            if a == 0.0 && y == 0.0 {
                continue;
            }
            let bound = least_of_record(y, a * a, b * b);
            let at = |f: f64| {
                let v: f64 = a * a + b * b * f * f;
                (y - f) * (y - f) / v + v.ln()
            };
            let grid = (-40_000..=40_000).map(|i| at(f64::from(i) * 0.0025));
            let grid: Vec<f64> = grid.filter(|v| !v.is_nan()).collect();
            let least = grid.iter().copied().min_by(f64::total_cmp).expect("a value");
            assert!(
                bound.is_finite() && bound <= least + 1e-9,
                "{y} {a} {b}: {bound} over {least}"
            );
            assert!(least - bound < 2.5, "{y} {a} {b}: {bound} is far below {least}");
        }
    }
}

/// The reviewer's case against a bound that starts at a mode: far from the data the objective
/// is flat in the effects, and the class that turns out lowest looked out of reach.
#[test]
fn a_class_is_not_skipped_for_where_its_mode_was() {
    let text = "[parameters]\n  theta TVCL(3.0, 0.5, 30.0)\n  theta TVV(20.0, 2.0, 200.0)\n  \
        theta TVX(16.0, 0.1, 40.0)\n  omega ETB ~ 0.09\n  omega ETA ~ 0.49\n  sigma ADD ~ 24.5\n\
        [individual_parameters]\n  CL = 0.5\n  V = TVV\n  \
        F = (if (ETB > 0) 0.5 else 1) * TVX * exp(ETA)\n[structural_model]\n  \
        pk one_cpt_iv(cl=CL, v=V, f=F)\n[error_model]\n  DV ~ additive(ADD)\n";
    let m = parse_model_string(text).unwrap_or_else(|e| panic!("{e}"));
    let mut pop = population();
    pop.subjects.truncate(1);
    let s = &mut pop.subjects[0];
    s.doses.truncate(1);
    s.dose_occasions.truncate(1);
    (s.obs_times, s.observations) = (vec![0.05], vec![80.0]);
    (s.obs_cmts, s.cens, s.occasions) = (vec![1], vec![0], vec![1]);
    let far = classes_of(&m, &pop);
    let mut near = far.clone();
    near.theta[2] = 1.0;
    for method in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
        let o = options(method);
        let modes = mixture_ofv(&m, &pop, &far, &o, None).etas_by_class;
        let warm = mixture_ofv(&m, &pop, &near, &o, Some(&modes)).ofv;
        let cold = mixture_ofv(&m, &pop, &near, &o, None).ofv;
        assert!((warm - cold).abs() < 1e-5, "{method:?}: warm {warm}, cold {cold}");
    }
}

/// Steps on several effects multiply: too many parts are refused, and not enumerated.
#[test]
fn too_many_parts_are_refused() {
    let m = model(
        "  S = 1 + 0.01 * floor(ETA * 40) + 0.01 * floor(ETB * 40)",
        "pk one_cpt_iv(cl=CL, v=V)",
        "[scaling]\n  obs_scale = S",
    );
    let got = warnings(&m, &population());
    assert!(got.iter().any(|w| w.contains("more than 1000 parts")), "{got:?}");
}

/// The exact R against differences of the exact gradient: one quantity, two that are
/// correlated, and one per occasion from a reference class.
#[test]
fn the_exact_hessian_is_the_difference_of_the_gradient() {
    let (one, split) = (population(), in_occasions(population()));
    let both = over_occasions("ETA + KLAG", "");
    for (name, m, pop) in
        [("lag", lagged(), &one), ("two", two(), &one), ("occasions", both, &split)]
    {
        let at = classes_of(&m, pop);
        let _fit = kj::register(&m, &pop.subjects);
        let x = pack_params(&at);
        for method in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
            let o = options(method);
            let exact = exact_hessian(&m, pop, &at, &x, &o).expect("every term is served");
            let want = differenced_hessian(&m, pop, &at, &x, &o);
            for j in 0..x.len() {
                for k in 0..x.len() {
                    let (got, d) = (exact[(j, k)], want[(j, k)]);
                    let tol = 1e-4 * (1.0 + d.abs());
                    assert!(
                        (got - d).abs() < tol,
                        "{name} {method:?} R[{j},{k}]: {got} is not {d}"
                    );
                }
            }
        }
    }
}

/// The covariance step after FOCEI is the sum's; after SAEM, IMP, IMPMAP or VI it is not, and
/// says that it ignores the jump.
#[test]
fn standard_errors_that_ignore_a_jump_say_so() {
    let (m, pop) = (lagged(), population());
    let smooth = model("", "pk one_cpt_iv(cl=CL, v=V)", "[scaling]\n  obs_scale = exp(ETA)");
    use EstimationMethod::{FoceI, Imp, Impmap, Saem, Vi};
    for method in [Saem, Imp, Impmap, Vi, FoceI] {
        let of =
            |m: &CompiledModel| for_standard_errors(m, &pop, &m.default_params, &options(method));
        let (at, said) = of(&m);
        assert_eq!(at.is_some(), method == FoceI, "{method:?}");
        let ignores = said.as_ref().is_some_and(|w| w.contains("ignore") && w.contains("ETA"));
        assert_eq!(ignores, method != FoceI, "{method:?}: {said:?}");
        let (at, said) = of(&smooth);
        assert!(at.is_none() && said.is_none(), "{method:?}: {said:?}");
    }
}

/// Forty occasions with five stretches each have more classes than a `usize` counts; the number
/// of a class's plans wraps there.
#[test]
fn the_plans_of_many_occasions_have_a_number() {
    let sizes = vec![5; 40];
    let last = place_of(&[4; 40], &sizes);
    assert_ne!(last, place_of(&[3; 40], &sizes));
    assert_eq!(place_of(&[1, 2], &[3, 4]), 1 * 4 + 2);
}
