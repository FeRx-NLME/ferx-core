//! The sum over the intervals between a likelihood's jumps: against quadrature, against the
//! ordinary term where a place cannot matter, and its gradient against differences.
use super::*;
use crate::estimation::mixture::{mixture_ofv, mixture_outer_gradient};
use crate::parser::model_parser::parse_model_string;
use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
use crate::types::{DoseEvent, Subject};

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
    of_stage(m, p, &m.default_params, EstimationMethod::FoceI).expect("served").expect("a jump")
}

/// Each source of a jump, each method: the exact gradient against central differences of the
/// objective, in every packed coordinate (a place moves with θ, a covariate's θ and Ω).
#[test]
fn the_gradient_is_the_difference_of_the_objective() {
    let pop = population();
    for (name, m) in jumping() {
        let at = classes_of(&m, &pop);
        let _fit = kj::register(&m, &pop.subjects);
        let x = pack_params(&at);
        for method in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
            let o = options(method);
            let value = |x: &[f64]| {
                let p = crate::estimation::parameterization::unpack_params(x, &at);
                mixture_ofv(&m, &pop, &p, &o, None).ofv
            };
            let eval = mixture_ofv(&m, &pop, &at, &o, None);
            assert!(eval.pmix.iter().all(|p| p.len() > 1), "{name}: no jump was found");
            let log = crate::estimation::outer_optimizer::OuterFdDeclineLog::new(2);
            let g = mixture_outer_gradient(&m, &pop, &at, &x, &o, &eval, None, &log, None);
            let fell = crate::estimation::outer_optimizer::outer_fd_fallback_warning(&pop, &log);
            assert!(fell.is_none(), "{name}: {fell:?}");
            for k in 0..x.len() {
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
}

/// `−2 log L` of the population by a grid of midpoints over both effects.
fn by_quadrature(m: &CompiledModel, pop: &Population, p: &ModelParameters) -> f64 {
    let (n, reach) = ([400, 4000], 7.0);
    let sd = [0.3, 0.4];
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
    for (name, m) in
        [("lag", lagged()), ("if", conditional()), ("floor", stepped()), ("none", nothing)]
    {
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
        assert!(errors[1].abs() < 0.2 && errors[2].abs() < 1.0, "{name}: {errors:?}");
    }
}

/// A place nothing reaches (12 sd out) leaves the ordinary term, in the coordinates of the twin.
#[test]
fn a_place_out_of_reach_changes_nothing() {
    let pop = population();
    let m = model(
        "  S = if (ETA > 4.8) 9 else 1",
        "pk one_cpt_iv(cl=CL, v=V)",
        "[scaling]\n  obs_scale = S * exp(0.2 * ETA)",
    );
    let at = classes_of(&m, &pop);
    for method in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
        let o = options(method);
        let schedules = o
            .agq_nodes()
            .map(|_| crate::estimation::inner_optimizer::build_schedule_cache(&m, &pop));
        let quad = quadrature(&m, &o, schedules.as_deref());
        let plain: f64 = (pop.subjects.iter().enumerate())
            .map(|(i, s)| {
                2.0 * class_term(&m, s, &m.default_params, None, &o, quad.as_ref().map(|q| (q, i)))
                    .0
            })
            .sum();
        let sum = mixture_ofv(&m, &pop, &at, &o, None).ofv;
        assert!((sum - plain).abs() < 1e-9 * plain.abs(), "{method:?}: {sum} is not {plain}");
    }
}

/// No random effect moves a jump: no classes, and the stage keeps its own parameters.
#[test]
fn a_smooth_model_is_left_alone() {
    let m = model("", "pk one_cpt_iv(cl=CL, v=V)", "[scaling]\n  obs_scale = exp(ETA)");
    assert!(m.jumps.is_none());
    assert_eq!(
        of_stage(&m, &population(), &m.default_params, EstimationMethod::FoceI)
            .map(|p| p.is_none()),
        Ok(true)
    );
}
