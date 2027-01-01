//! The mode-response step: the marginal it must leave alone, and where it takes a θ.

use super::{fixed_eta_theta_adjoint_cols, joint_jacobian, NoStep, Response, ShiftStep};
use crate::estimation::saem_hmc::Posterior;
use crate::parser::model_parser::parse_model_string;
use crate::types::*;
use nalgebra::DMatrix;

/// Posteriors at `modes`; the step reads nothing else of them.
fn at_modes(modes: &[Vec<f64>]) -> Vec<Posterior> {
    let l = DMatrix::identity(2, 2);
    let of = |m: &Vec<f64>| Posterior {
        mode: m.clone(),
        h: l.clone(),
        l: l.clone(),
        laplace: true,
        others: Vec::new(),
        prior: DMatrix::zeros(2, 2),
    };
    modes.iter().map(of).collect()
}

fn run(
    step: &ShiftStep, x: &mut [f64], etas: &mut [Vec<f64>], at: &mut [Posterior], damping: &mut f64,
) {
    let mut at: Vec<Option<&mut Posterior>> = at.iter_mut().map(Some).collect();
    let mut kept: Vec<_> = etas.iter().map(|_| None).collect();
    step.run(x, etas, &mut at, &mut kept, damping).expect("a response");
    // Every chain's solve is the one at the state it is left in.
    for (i, (solve, z)) in kept.into_iter().zip(etas).enumerate() {
        let mut theta = step.params.theta.clone();
        for &c in step.cols {
            theta[c] = if step.packs_log[c] { x[c].exp() } else { x[c] };
        }
        let (this, _class) = step.of(i);
        let target = this.target(i, &theta);
        let (f, want) = (solve.expect("a solve"), target.nll_kept(z).1.expect("a solve"));
        for (a, b) in f.preds().iter().zip(want.preds()) {
            assert!((a - b).abs() < 1e-12 * b.abs(), "chain {i}: {a}, new {b}");
        }
    }
}

/// The derivatives in η and θ from one forward are those of the two passes it replaces, with
/// occasions and in a FREM model's covariate rows too.
#[test]
fn one_forward_gives_both_jacobians() {
    let iov = EXPONENT_MODEL
        .replace("  sigma PROP", "  kappa KAPPA_V ~ 0.01\n  sigma PROP")
        .replace("exp(ETA_V)", "exp(ETA_V + KAPPA_V)");
    for (text, occasions) in [(EXPONENT_MODEL, 0), (&iov, 2)] {
        let model = parse_model_string(text).expect("parses");
        let (_, population) = exponent_fixture();
        let mut subject = population.subjects[3].clone();
        if occasions > 0 {
            subject.occasions = vec![1, 1, 2, 2];
            subject.dose_occasions = vec![1];
        }
        let theta = &model.default_params.theta;
        let z: Vec<f64> = (0..2 + occasions).map(|d| 0.1 - 0.07 * d as f64).collect();
        let cols = vec![1, 2];
        let (f, jac) = joint_jacobian(&model, &subject, theta, &z, &cols).expect("one forward");
        let (h, g, _) =
            crate::estimation::saem_imh::eta_jacobian_and_preds(&model, &subject, theta, None, &z)
                .expect("η's");
        let none = vec![0.0; f.len()];
        let t = fixed_eta_theta_adjoint_cols(&model, &subject, theta, &z, Some(&cols), &none);
        let t = t.and_then(|t| t.jac).expect("θ's");
        let w = z.len() + 2;
        assert_eq!((f.len(), jac.len()), (4, 4 * w));
        for j in 0..4 {
            assert!((f[j] - g[j]).abs() < 1e-13 * g[j].abs());
            for c in 0..w {
                let want =
                    if c < z.len() { h[(j, c)] } else { t[j * theta.len() + cols[c - z.len()]] };
                let got = jac[j * w + c];
                assert!(
                    (got - want).abs() < 1e-12 * (1.0 + want.abs()),
                    "({j}, {c}): {got}, {want}"
                );
            }
        }
        assert!((0..4).all(|j| (0..w).any(|c| jac[j * w + c].abs() > 1e-3)));
    }
}

/// What every augmentation `η = u + A(x − x̄)` shares, by quadrature over one subject's η at
/// little data: the marginal at another θ, and its slope as the posterior mean of the shifted
/// score. The response the step uses takes most of that score's variance away.
#[test]
fn the_shift_leaves_the_marginal_and_removes_the_missing_information() {
    let (model, population) = exponent_fixture();
    let mut params = model.default_params.clone();
    params.sigma.values = vec![0.4];
    params.theta[2] = 0.75;
    let bounds: Vec<f64> = vec![0.0; 3];
    let step = ShiftStep {
        model: &model,
        population: &population,
        schedules: &vec![None; population.subjects.len()],
        params: &params,
        classes: None,
        cols: &vec![2],
        packs_log: &[true; 3],
        lower: &bounds,
        upper: &bounds,
        gamma: 1.0,
    };
    // `x = ln BWT`, so `dθ/dx = θ`.
    let chain = [params.theta[2]];
    let subject = &population.subjects[0];
    let response = Response::at(&model, subject, &params, &[0.0, 0.0], &vec![2], &chain);
    let response = response.expect("a response").a;
    let other = DMatrix::from_column_slice(2, 1, &[0.3, -0.5]);
    let none = DMatrix::zeros(2, 1);
    let sd = [0.1_f64, 0.05_f64.sqrt()];
    let n = 121;
    let point = |k: usize, d: usize| 9.0 * sd[d] * (2.0 * k as f64 / (n - 1) as f64 - 1.0);
    // −ln ∫ p(y, η = u + A·dx; x̄ + dx) du, and the shifted score's posterior mean and variance.
    let summed = |dx: f64, a: &DMatrix<f64>| {
        let nll = |dx: f64, u: [f64; 2]| {
            let mut theta = params.theta.clone();
            theta[2] *= dx.exp();
            step.target(0, &theta).nll(&[u[0] + a[(0, 0)] * dx, u[1] + a[(1, 0)] * dx])
        };
        let (mut mass, mut mean, mut square) = (0.0, 0.0, 0.0);
        for i in 0..n * n {
            let u = [point(i % n, 0), point(i / n, 1)];
            let w = (-nll(dx, u)).exp();
            let s = (nll(dx + 1e-5, u) - nll(dx - 1e-5, u)) / 2e-5;
            (mass, mean, square) = (mass + w, mean + w * s, square + w * s * s);
        }
        (-mass.ln(), mean / mass, square / mass - (mean / mass).powi(2))
    };
    let (here, slope, variance) = summed(0.0, &none);
    let (there, ..) = summed(0.4, &none);
    assert!((there - here).abs() > 1e-2, "premise: θ does not matter: {here} and {there}");
    for a in [&response, &other] {
        let (l, ..) = summed(0.4, a);
        assert!((l - there).abs() < 1e-8, "the marginal under {a} is {l}, plain {there}");
        let (_, s, _) = summed(0.0, a);
        assert!((s - slope).abs() < 1e-6, "the mean score under {a} is {s}, plain {slope}");
    }
    let (_, _, left) = summed(0.0, &response);
    // 0.21 measured; zero in a linear Gaussian model.
    assert!(left < 0.3 * variance, "the score's variance: {left}, plain {variance}");
}

pub(crate) const EXPONENT_MODEL: &str = r"
[parameters]
  theta TVCL(3.0, 0.5, 30.0)
  theta TVV(20.0, 2.0, 200.0)
  theta BWT(0.4, 0.01, 3.0)
  omega ETA_CL ~ 0.01
  omega ETA_V ~ 0.05
  sigma PROP ~ 0.0025

[covariates]
  WT continuous

[individual_parameters]
  WTN = 1.0
  if (WT > 0) {
    WTN = WT / 70.0
  }
  CL = TVCL * WTN ^ BWT * exp(ETA_CL)
  V  = TVV * exp(ETA_V)

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)
";

/// A weight exponent on CL that no random effect carries, its start half the value (0.75) the
/// noise-free data of 30 subjects were made with.
pub(crate) fn exponent_fixture() -> (CompiledModel, Population) {
    exponent_fixture_with(|_| 1.0)
}

/// [`exponent_fixture`] with every subject's clearance multiplied by `factor`.
pub(crate) fn exponent_fixture_with(factor: impl Fn(usize) -> f64) -> (CompiledModel, Population) {
    let model = parse_model_string(EXPONENT_MODEL).expect("parses");
    assert!(model.covariate_mu_refs.is_empty(), "the exponent must be left to the M-step");
    let n = 30;
    let subjects: Vec<Subject> = (0..n)
        .map(|i| {
            let u = |a: usize| 2.0 * ((i * a % n) as f64 + 0.5) / n as f64 - 1.0;
            let wt = 70.0 * (0.5 * u(7)).exp();
            let (cl, v) = (
                factor(i) * 3.0 * (wt / 70.0).powf(0.75) * (0.1 * u(11)).exp(),
                20.0 * (0.2 * u(13)).exp(),
            );
            let obs_times = vec![1.0, 4.0, 8.0, 16.0];
            let observations =
                obs_times.iter().map(|t: &f64| 100.0 / v * (-cl / v * t).exp()).collect();
            Subject {
                id: i.to_string(),
                doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                obs_cmts: vec![1; 4],
                cens: vec![0; 4],
                covariates: [("WT".to_string(), wt)].into_iter().collect(),
                obs_times,
                observations,
                ..Default::default()
            }
        })
        .collect();
    let population = Population {
        subjects,
        covariate_names: vec!["WT".into()],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    (model, population)
}

/// A step is taken only where the complete-data objective does not rise. From η far off their
/// modes the full step at a wide bound would raise it.
#[test]
fn a_step_does_not_raise_the_complete_data_objective() {
    let (model, population) = exponent_fixture();
    let n = population.subjects.len();
    let mut params = model.default_params.clone();
    let packs_log = [true; 3];
    let log = |v: &[f64]| v.iter().map(|v| v.ln()).collect::<Vec<f64>>();
    let (lower, upper) = (log(&params.theta_lower), log(&params.theta_upper));
    let mut damped = false;
    for start in [0.02, 0.1, 0.4, 1.5, 2.9] {
        for off in [-1.5, -0.7, 0.7, 1.5] {
            params.theta[2] = start;
            let mut x = log(&params.theta);
            // Off along the weight, which is what the exponent answers to.
            let mut etas: Vec<Vec<f64>> = population
                .subjects
                .iter()
                .map(|s| vec![off * (s.covariates["WT"] / 70.0).ln(), 0.0])
                .collect();
            let (modes, mut damping) = (vec![vec![0.0; 2]; n], 0.0);
            let step = ShiftStep {
                model: &model,
                population: &population,
                schedules: &vec![None; n],
                params: &params,
                classes: None,
                cols: &vec![2],
                packs_log: &packs_log,
                lower: &lower,
                upper: &upper,
                gamma: 1.0,
            };
            let objective = |x: &[f64], etas: &[Vec<f64>]| -> f64 {
                let theta: Vec<f64> = x.iter().map(|v| v.exp()).collect();
                (0..n).map(|i| step.target(i, &theta).nll(&etas[i])).sum()
            };
            let before = objective(&x, &etas);
            run(&step, &mut x, &mut etas, &mut at_modes(&modes), &mut damping);
            let after = objective(&x, &etas);
            assert!(after <= before, "from {start}, {off}: {before} to {after}");
            damped |= damping > 0.0;
        }
    }
    assert!(damped, "premise: no start needs a shorter step");
}

/// A chain without a gradient at its draw keeps its η, and the step is taken with the others.
/// Without a score in θ there is no step, and the reason comes back.
#[test]
fn a_chain_without_a_gradient_keeps_its_eta() {
    for (what, taken) in [("no gradient", true), ("no score", false)] {
        let (model, mut population) = exponent_fixture();
        population.subjects[4].id = format!("{what} after 0 in a step");
        let n = population.subjects.len();
        let mut params = model.default_params.clone();
        params.theta[2] = 0.4;
        let log = |v: &[f64]| v.iter().map(|v| v.ln()).collect::<Vec<f64>>();
        let (lower, upper) = (log(&params.theta_lower), log(&params.theta_upper));
        let mut x = log(&params.theta);
        let mut etas: Vec<Vec<f64>> = (population.subjects.iter())
            .map(|s| vec![0.7 * (s.covariates["WT"] / 70.0).ln(), 0.0])
            .collect();
        let step = ShiftStep {
            model: &model,
            population: &population,
            schedules: &vec![None; n],
            params: &params,
            classes: None,
            cols: &vec![2],
            packs_log: &[true; 3],
            lower: &lower,
            upper: &upper,
            gamma: 1.0,
        };
        let mut modes = at_modes(&vec![vec![0.0; 2]; n]);
        let mut at: Vec<Option<&mut Posterior>> = modes.iter_mut().map(Some).collect();
        let mut kept: Vec<_> = etas.iter().map(|_| None).collect();
        let before = (x.clone(), etas.clone());
        let owned = step.run(&mut x, &mut etas, &mut at, &mut kept, &mut 0.0);
        let moved: Vec<usize> = (0..n).filter(|&i| etas[i] != before.1[i]).collect();
        if taken {
            assert_eq!(owned, Ok(vec![2]));
            assert!((x[2] - before.0[2]).abs() > 0.1, "the exponent moved to {}", x[2].exp());
            assert_eq!(moved, (0..n).filter(|&i| i != 4).collect::<Vec<_>>());
        } else {
            assert_eq!(owned, Err(NoStep::NoScore));
            assert!(x == before.0 && moved.is_empty());
        }
    }
}

/// [`EXPONENT_MODEL`] in two classes with a clearance each.
pub(crate) fn exponent_mixture() -> String {
    EXPONENT_MODEL
        .replace(
            "  theta TVV(",
            "  theta TVCL2(10.0, 0.5, 60.0)\n  theta MIXL(0.0, -10.0, 10.0)\n  theta TVV(",
        )
        .replace("[covariates]", "[mixture]\n  nsub = 2\n  logit(1) = MIXL\n\n[covariates]")
        .replace(
            "  CL = TVCL * WTN ^ BWT * exp(ETA_CL)",
            "  CL = if (MIXNUM == 1) TVCL * WTN ^ BWT * exp(ETA_CL) else TVCL2 * WTN ^ BWT * exp(ETA_CL)",
        )
}

/// A chain drawn into the second class moves as in a model that is that class alone.
#[test]
fn a_chain_moves_by_the_class_it_was_drawn_into() {
    let (single, population) = exponent_fixture_with(|_| 4.0);
    let mixture = parse_model_string(&exponent_mixture()).expect("parses");
    let n = population.subjects.len();
    let moved = |model: &CompiledModel, class: Option<usize>| {
        let mut params = model.default_params.clone();
        let at = |name: &str| model.theta_names.iter().position(|t| t == name).expect("a θ");
        params.theta[at(if class.is_some() { "TVCL2" } else { "TVCL" })] = 12.0;
        let cols = vec![at("BWT")];
        let nt = params.theta.len();
        let packs_log = vec![true; nt];
        let mut x: Vec<f64> = params.theta.iter().map(|v| v.ln()).collect();
        let (lower, upper) = (vec![-9.0; nt], vec![9.0; nt]);
        let (classes, by_class) = (vec![class.unwrap_or(0); n], vec![params.clone(); 2]);
        let step = ShiftStep {
            model,
            population: &population,
            schedules: &vec![None; n],
            params: &params,
            classes: class.map(|_| (classes.as_slice(), by_class.as_slice())),
            cols: &cols,
            packs_log: &packs_log,
            lower: &lower,
            upper: &upper,
            gamma: 1.0,
        };
        let mut etas = vec![vec![0.05, -0.02]; n];
        run(&step, &mut x, &mut etas, &mut at_modes(&vec![vec![0.0; 2]; n]), &mut 0.0);
        (x[cols[0]], etas)
    };
    let (want, etas) = moved(&single, None);
    let (got, same) = moved(&mixture, Some(1));
    assert!((want - 0.4_f64.ln()).abs() > 0.1, "premise: the step moves: {want}");
    assert!((got - want).abs() < 1e-9, "the exponent's log {got}, alone {want}");
    for (a, b) in etas.iter().flatten().zip(same.iter().flatten()) {
        assert!((a - b).abs() < 1e-9, "an η {b}, alone {a}");
    }
}

/// A θ stops at its bound and the η with it; at the bound it stays, and comes off it when the data
/// ask for less.
#[test]
fn a_step_stops_at_a_bound() {
    let (model, population) = exponent_fixture();
    let n = population.subjects.len();
    let mut params = model.default_params.clone();
    let packs_log = [true; 3];
    let (lower, upper) = (vec![-9.0; 3], vec![9.0, 9.0, 0.6_f64.ln()]);
    let mut step_from = |population: &Population, start: f64, etas: &mut Vec<Vec<f64>>| {
        params.theta[2] = start;
        let mut x: Vec<f64> = params.theta.iter().map(|v| v.ln()).collect();
        let (modes, mut damping) = (etas.clone(), 0.0);
        let step = ShiftStep {
            model: &model,
            population,
            schedules: &vec![None; n],
            params: &params,
            classes: None,
            cols: &vec![2],
            packs_log: &packs_log,
            lower: &lower,
            upper: &upper,
            gamma: 1.0,
        };
        run(&step, &mut x, etas, &mut at_modes(&modes), &mut damping);
        x[2]
    };
    // The data were made with 0.75: `ln CL` misses `(0.75 − b)·ln(WT/70)`, which η carries.
    let modes = |b: f64| -> Vec<Vec<f64>> {
        let miss = |s: &Subject| (0.75 - b) * (s.covariates["WT"] / 70.0).ln();
        population.subjects.iter().map(|s| vec![miss(s), 0.0]).collect()
    };
    let mut etas = modes(0.55);
    let before = etas.clone();
    assert_eq!(step_from(&population, 0.55, &mut etas), upper[2], "beyond 0.6 without the bound");
    for (s, (a, b)) in population.subjects.iter().zip(etas.iter().zip(&before)) {
        let w = (s.covariates["WT"] / 70.0).ln();
        let drift = 0.05 * w + a[0] - b[0];
        assert!(drift.abs() < 0.01, "ln CL moved by {drift}, η by {}", a[0] - b[0]);
    }
    let held = etas.clone();
    assert_eq!(step_from(&population, 0.6, &mut etas), upper[2]);
    assert_eq!(etas, held, "θ held, η moved");
    // Clearances made with 0.4 ask for less.
    let ln_wt = |i: usize| 0.5 * (2.0 * ((i * 7 % 30) as f64 + 0.5) / 30.0 - 1.0);
    let (_, population) = exponent_fixture_with(|i| (-0.35 * ln_wt(i)).exp());
    let mut etas: Vec<Vec<f64>> = (0..n).map(|i| vec![-0.2 * ln_wt(i), 0.0]).collect();
    assert!(step_from(&population, 0.6, &mut etas) < upper[2]);
}

/// For events the curvature is exact: the joint Hessian of the term is the objective's by
/// central differences, and the response is the derivative of the mode.
#[test]
#[cfg(feature = "survival")]
fn an_event_response_is_the_derivative_of_the_mode() {
    let text = std::fs::read_to_string("examples/tte_gompertz.ferx").expect("reads");
    let model = crate::parser::model_parser::parse_full_model(&text).expect("parses").model;
    let subjects = [(61.16, EventType::Exact), (80.0, EventType::RightCensored)]
        .into_iter()
        .map(|(time, event_type)| Subject {
            id: time.to_string(),
            obs_records: vec![ObsRecord::Event { time, event_type, entry_time: 0.0, cmt: 2 }],
            ..Default::default()
        })
        .collect();
    let population = Population {
        subjects,
        covariate_names: vec![],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let mut params = model.default_params.clone();
    params.omega = OmegaMatrix::from_matrix(
        DMatrix::from_element(1, 1, 0.5),
        params.omega.eta_names.clone(),
        true,
    );
    let theta = params.theta.clone();
    let cols = vec![0, 1];
    let mode = |i: usize, p: &ModelParameters| {
        let s = &population.subjects[i];
        crate::estimation::inner_optimizer::find_ebe(&model, s, p, 500, 1e-12, None, None, 0).eta[0]
    };
    for i in 0..2 {
        let at = mode(i, &params);
        let step = ShiftStep {
            model: &model,
            population: &population,
            schedules: &[None, None],
            params: &params,
            classes: None,
            cols: &cols,
            packs_log: &[true; 2],
            lower: &[-20.0; 2],
            upper: &[5.0; 2],
            gamma: 1.0,
        };
        let nll = |z: &[f64]| step.target(i, &z[1..]).nll(&z[..1]);
        let z = [at, theta[0], theta[1]];
        let h: Vec<f64> = vec![1e-3, 1e-3 * theta[0], 1e-3 * theta[1]];
        let hessian = crate::sens::ode_provider::adjoint::terms::non_gaussian_joint_hessian(
            &model,
            &population.subjects[i],
            &theta,
            &[at],
            &cols,
        )
        .expect("an exact Hessian");
        for a in 0..3 {
            for b in 0..3 {
                let f = |sa: f64, sb: f64| {
                    let mut z = z;
                    z[a] += sa * h[a];
                    z[b] += sb * h[b];
                    nll(&z)
                };
                let fd = (f(1.0, 1.0) - f(1.0, -1.0) - f(-1.0, 1.0) + f(-1.0, -1.0))
                    / (4.0 * h[a] * h[b]);
                let prior = if a + b == 0 { params.omega.inv[(0, 0)] } else { 0.0 };
                let (got, unit) = (hessian[a][b] + prior, 1e-3 / h[a] * (1e-3 / h[b]));
                assert!((got - fd).abs() < 2e-4 * unit, "subject {i} ({a}, {b}): {got}, FD {fd}");
            }
        }
        let subject = &population.subjects[i];
        let r = Response::at(&model, subject, &params, &[at], &cols, &theta).expect("a response");
        for c in 0..2 {
            let moved = |s: f64| {
                let mut p = params.clone();
                p.theta[c] *= (s * 1e-3).exp();
                mode(i, &p)
            };
            let fd = (moved(1.0) - moved(-1.0)) / 2e-3;
            assert!((r.a[(0, c)] - fd).abs() < 1e-3, "subject {i}, θ{c}: {}, FD {fd}", r.a[(0, c)]);
        }
    }
}

/// One subject with one dose into compartment 1 and `values` at `times`.
fn one_subject(times: &[f64], values: &[f64]) -> Subject {
    Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_cmts: vec![1; times.len()],
        cens: vec![0; times.len()],
        obs_times: times.to_vec(),
        obs_raw_times: times.to_vec(),
        observations: values.to_vec(),
        ..Default::default()
    }
}

/// The two claims the step's fixed point rests on, for one subject of a model and the θ `moved`,
/// each along `(η + A·dx, x + dx)` with the step's own `A`: the score it sums at a draw is the
/// slope of the complete-data objective there, and by quadrature the posterior mean of that score
/// is the slope of `−ln p(y)`, so that a zero of the step is a maximum of the likelihood. And `A`
/// is the response: it takes most of the score's variance away.
#[track_caller]
fn check_the_score(what: &str, text: &str, subject: Subject, moved: &[&str]) {
    check_the_score_removing(what, text, subject, moved, 0.5);
}

/// `left`: the most of the plain score's variance that may stay.
#[track_caller]
fn check_the_score_removing(what: &str, text: &str, subject: Subject, moved: &[&str], most: f64) {
    let model = parse_model_string(text).unwrap_or_else(|e| panic!("{what}: {e}"));
    let params = model.default_params.clone();
    let population = Population {
        subjects: vec![subject],
        covariate_names: vec![],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let subject = &population.subjects[0];
    let cols: Vec<usize> =
        moved.iter().map(|m| model.theta_names.iter().position(|t| t == m).expect("a θ")).collect();
    let packs_log: Vec<bool> = params.theta_lower.iter().map(|&l| l > 0.0).collect();
    let chain: Vec<f64> =
        cols.iter().map(|&t| if packs_log[t] { params.theta[t] } else { 1.0 }).collect();
    let bounds = vec![0.0; params.theta.len()];
    let step = ShiftStep {
        model: &model,
        population: &population,
        schedules: &[None],
        params: &params,
        classes: None,
        cols: &cols,
        packs_log: &packs_log,
        lower: &bounds,
        upper: &bounds,
        gamma: 1.0,
    };
    let at = Posterior::at(&model, subject, &params, None, None, &FitOptions::default())
        .unwrap_or_else(|| panic!("{what}: no posterior"));
    let r = Response::at(&model, subject, &params, &at.mode, &cols, &chain)
        .unwrap_or_else(|| panic!("{what}: no response"));
    let n = at.mode.len();
    let theta_at = |k: usize, dx: f64| {
        let mut theta = params.theta.clone();
        let t = cols[k];
        theta[t] = if packs_log[t] { theta[t] * dx.exp() } else { theta[t] + dx };
        theta
    };
    // −ln p(y, z + A·dx; x + dx).
    let shifted = |a: &DMatrix<f64>, k: usize, dx: f64, z: &[f64]| {
        let z: Vec<f64> = z.iter().enumerate().map(|(i, v)| v + a[(i, k)] * dx).collect();
        step.target(0, &theta_at(k, dx)).nll(&z)
    };
    let score = |z: &[f64], a: &Response| {
        let target = step.target(0, &params.theta);
        step.score(&target, z, None, Some(a), &chain).expect("a score").1
    };
    let point = |u: &[f64]| -> Vec<f64> {
        let z = &at.l * nalgebra::DVector::from_column_slice(u);
        at.mode.iter().zip(z.iter()).map(|(m, d)| m + d).collect()
    };
    let draw = point(&[0.8, -0.6, 0.4, -0.3][..n]);
    let s = score(&draw, &r);
    for k in 0..cols.len() {
        let h = 1e-5;
        let fd = (shifted(&r.a, k, h, &draw) - shifted(&r.a, k, -h, &draw)) / (2.0 * h);
        assert!(
            (s[k] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "{what}, {}: score {} at a draw, FD {fd}",
            moved[k],
            s[k]
        );
    }
    let points: usize = [321, 101, 31][n - 1];
    let none = Response { a: DMatrix::zeros(n, cols.len()), gain: r.gain.clone() };
    let h = 1e-4;
    let here = step.target(0, &params.theta).nll(&at.mode);
    let (mut mass, mut up, mut down) = (0.0, vec![0.0; cols.len()], vec![0.0; cols.len()]);
    let mut moments = vec![[0.0; 4]; cols.len()];
    for i in 0..points.pow(n as u32) {
        let u: Vec<f64> = (0..n)
            .map(|d| {
                let at = (i / points.pow(d as u32)) % points;
                10.0 * (2.0 * at as f64 / (points - 1) as f64 - 1.0)
            })
            .collect();
        let z = point(&u);
        let w = (here - step.target(0, &params.theta).nll(&z)).exp();
        // A point without mass: the hazard there may have no finite value.
        if !(w > 1e-30) {
            continue;
        }
        mass += w;
        let (with, without) = (score(&z, &r), score(&z, &none));
        for k in 0..cols.len() {
            // The plain augmentation's marginal at x ± h, on the same grid.
            up[k] += (here - shifted(&none.a, k, h, &z)).exp();
            down[k] += (here - shifted(&none.a, k, -h, &z)).exp();
            let m = &mut moments[k];
            m[0] += w * with[k];
            m[1] += w * with[k] * with[k];
            m[2] += w * without[k];
            m[3] += w * without[k] * without[k];
        }
    }
    assert!(mass.is_finite() && mass > 0.0, "{what}: mass {mass}");
    for k in 0..cols.len() {
        let slope = -(up[k].ln() - down[k].ln()) / (2.0 * h);
        let [mean, square, plain_mean, plain_square] = moments[k].map(|m| m / mass);
        let (left, plain) = (square - mean * mean, plain_square - plain_mean * plain_mean);
        println!(
            "{what}, {}: mean score {mean}, marginal slope {slope}, variance {left:.3e} of {plain:.3e}",
            moved[k]
        );
        assert!(
            (mean - slope).abs() < 2e-4 * (1.0 + slope.abs()),
            "{what}, {}: mean score {mean}, marginal slope {slope}",
            moved[k]
        );
        assert!(slope.abs() > 1e-2, "{what}, {}: premise: at its optimum", moved[k]);
        assert!(
            left <= most * plain + 1e-12,
            "{what}, {}: variance {left}, plain {plain}",
            moved[k]
        );
    }
    // And the step takes them.
    let (lower, upper) = (vec![-20.0; params.theta.len()], vec![20.0; params.theta.len()]);
    let taken = ShiftStep { lower: &lower, upper: &upper, ..step };
    let mut x: Vec<f64> = params
        .theta
        .iter()
        .zip(&packs_log)
        .map(|(&v, &log)| if log { v.ln() } else { v })
        .collect();
    let mut etas = vec![draw];
    let mut at = at.clone();
    let owned = taken.run(&mut x, &mut etas, &mut [Some(&mut at)], &mut [None], &mut 0.0);
    // One subject's one event leaves the exact curvature in (α, γ) indefinite: the plain
    // M-step's.
    if what == "an event" {
        assert_eq!(owned, Err(NoStep::NoResponse), "{what}");
    } else {
        assert_eq!(owned, Ok(cols.clone()), "{what}");
    }
}

/// [`EXPONENT_MODEL`]'s structure with one random effect, so that quadrature is cheap. `V` and the
/// exponent have none.
const ONE_ETA: &str = r"
[parameters]
  theta TVCL(3.0, 0.5, 30.0)
  theta TVV(20.0, 2.0, 200.0)
  theta BWT(0.4, 0.01, 3.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.01

[covariates]
  WT continuous

[individual_parameters]
  CL = TVCL * (WT / 70.0) ^ BWT * exp(ETA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)
";

fn heavy(subject: Subject) -> Subject {
    Subject { covariates: [("WT".to_string(), 95.0)].into_iter().collect(), ..subject }
}

/// Every residual model the step serves: see [`check_the_score`].
#[test]
fn the_score_holds_under_every_residual_model() {
    let times = [1.0, 2.0, 4.0, 8.0, 16.0];
    let plain = || heavy(one_subject(&times, &[4.3, 3.6, 2.6, 1.5, 0.45]));
    let moved = ["TVV", "BWT"];
    let text = |error: &str| ONE_ETA.replace("  DV ~ proportional(PROP)", error);
    let two = |m: String| m.replace("sigma PROP ~ 0.01", "sigma PROP ~ 0.01\n  sigma ADD ~ 0.04");
    check_the_score("proportional", ONE_ETA, plain(), &moved);
    let block =
        ONE_ETA.replace("sigma PROP ~ 0.01", "block_sigma (PROP, ADD) = [0.01, 0.012, 0.04]");
    let block = block.replace("proportional(PROP)", "combined(PROP, ADD)");
    check_the_score("block_sigma", &block, plain(), &moved);
    // Replicate samples, whose σ the block couples across rows: the dense residual.
    let replicates = heavy(one_subject(&[1.0, 1.0, 4.0, 4.0, 16.0], &[4.3, 4.0, 2.6, 2.9, 0.45]));
    check_the_score("block_sigma across rows", &block, replicates, &moved);
    let logged = text("  log(DV) ~ additive(PROP)").replace("PROP ~ 0.01", "PROP ~ 0.04");
    let logged_subject = {
        let s = plain();
        Subject { observations: s.observations.iter().map(|v| v.ln()).collect(), ..s }
    };
    check_the_score("log-transformed", &logged, logged_subject, &moved);
    let m3 = format!("{ONE_ETA}\n[fit_options]\n  bloq_method = m3\n");
    let censored = Subject { cens: vec![0, 0, 0, 1, 1], ..plain() };
    // Behind censored rows the posterior is skew: the mode's response (within 1 % of the mode's
    // derivative here) is then not the matrix that leaves the score least variance (2.0 times the
    // plain one's for `TVV`, measured). The mean is what the fixed point rests on.
    check_the_score_removing("M3", &m3, censored, &moved, 3.0);
    // A magnitude that reads the θ the predictions read too.
    let magnitude = text("  DV ~ proportional(PROP * (TVV / 20.0))");
    check_the_score("a magnitude of θ", &magnitude, plain(), &moved);
    let power = two(text("  DV ~ combined(PROP, ADD)"));
    check_the_score("combined", &power, plain(), &moved);
}

/// An effect on the residual error beside one on a PK parameter, a density, and occasion effects.
#[test]
fn the_score_holds_under_other_random_effects() {
    let times = [1.0, 2.0, 4.0, 8.0, 16.0];
    let plain = || heavy(one_subject(&times, &[4.3, 3.6, 2.6, 1.5, 0.45]));
    let moved = ["TVV", "BWT"];
    let ruv = ONE_ETA
        .replace("  sigma PROP", "  omega ETA_RUV ~ 0.1\n  sigma PROP")
        .replace("  DV ~ proportional(PROP)", "  DV ~ proportional(PROP)\n  iiv_on_ruv = ETA_RUV");
    check_the_score("iiv_on_ruv", &ruv, plain(), &moved);
    let density = ONE_ETA.replace("ETA_CL ~ 0.09", "ETA_CL ~ 0.09 density t(NU)");
    let density = density.replace("  omega", "  theta NU(4.0, 2.5, 100.0) FIX\n  omega");
    check_the_score("a t density", &density, plain(), &moved);
    let iov = ONE_ETA
        .replace("  sigma PROP", "  kappa KAPPA_CL ~ 0.04\n  sigma PROP")
        .replace("exp(ETA_CL)", "exp(ETA_CL + KAPPA_CL)");
    let occasions = Subject { occasions: vec![1, 1, 1, 2, 2], dose_occasions: vec![1], ..plain() };
    check_the_score("occasion effects", &iov, occasions, &moved);
}

/// A FREM covariate row reads its mean θ beside no prediction.
#[test]
fn the_score_holds_for_a_frem_covariate_mean() {
    let text = r"
[parameters]
  theta TVCL(3.0, 0.5, 30.0)
  theta TVV(20.0, 2.0, 200.0)
  theta TV_WT(70.0, 1.0, 200.0)
  block_omega (ETA_CL, ETA_WT_FREM) = [0.09, 1.5, 100.0]
  sigma PROP ~ 0.01
  sigma EPSCOV ~ 1.0 FIX

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)

[fit_options]
  frem_predictions = TV_WT/ETA_WT_FREM:100
  frem_sigma = EPSCOV
";
    let subject = Subject {
        fremtype: vec![100, 0, 0, 0],
        ..one_subject(&[0.0, 1.0, 4.0, 12.0], &[92.0, 4.3, 2.6, 0.8])
    };
    check_the_score("FREM", text, subject, &["TVV", "TV_WT"]);
}

/// Events, counts and Markov states: the θ is read by the record's own term.
#[test]
#[cfg(all(feature = "survival", feature = "markov"))]
fn the_score_holds_for_records_without_a_residual() {
    let records = |obs_records| Subject { id: "1".into(), obs_records, ..Default::default() };
    let event = records(vec![ObsRecord::Event {
        time: 61.0,
        event_type: EventType::Exact,
        entry_time: 0.0,
        cmt: 2,
    }]);
    let tte = std::fs::read_to_string("examples/tte_gompertz.ferx").expect("reads");
    let tte = tte.replace("ETA_GAMMA ~ 0.04", "ETA_GAMMA ~ 0.5");
    check_the_score_removing("an event", &tte, event.clone(), &["TVALPHA", "TVGAMMA"], 1.0);
    check_the_score_removing("an event's scale", &tte, event, &["TVALPHA"], 1.0);
    let count = r"
[parameters]
  theta BASE(3.0, 0.1, 30.0)
  theta BETA(0.4, -3.0, 3.0)
  omega ETA_C ~ 0.25

[covariates]
  WT continuous

[count_model]
  cmt        = 4
  type       = poisson
  log_lambda = log(BASE) + BETA * (WT / 70 - 1) + ETA_C
";
    let counts = records(
        [7, 9, 4, 8]
            .iter()
            .enumerate()
            .map(|(i, &count)| ObsRecord::Count {
                time: i as f64,
                raw_time: i as f64,
                count,
                cmt: 4,
            })
            .collect(),
    );
    check_the_score("counts", count, heavy(counts), &["BASE", "BETA"]);
    let dtmm = std::fs::read_to_string("examples/dtmm_2state.ferx").expect("reads");
    let dtmm = dtmm.replace("  omega ETA_SA ~ 0.3\n", "").replace(" + ETA_SA)", ")");
    let states = records(
        [0, 0, 1, 1, 1, 0, 1, 1, 0, 0]
            .iter()
            .enumerate()
            .map(|(i, &state)| ObsRecord::DiscreteState {
                time: i as f64,
                raw_time: i as f64,
                state,
                cmt: 5,
            })
            .collect(),
    );
    let states =
        Subject { covariates: [("DOSE".to_string(), 1.0)].into_iter().collect(), ..states };
    check_the_score_removing("Markov", &dtmm, states, &["A_AS", "B_DOSE", "A_SA"], 1.01);
}

/// A θ that moves with an η has the information the η's prior holds on it, and nothing else. A
/// density with a kink has no curvature beside it, which is not its information: the response and the
/// gain are those of a normal prior.
#[test]
fn a_kinked_prior_informs_the_theta_that_moves_with_it() {
    let (_, population) = exponent_fixture();
    let subject = &population.subjects[3];
    let declared = EXPONENT_MODEL.lines().find(|l| l.contains("omega ETA_CL")).expect("an ETA");
    let of = |density: &str| {
        let text = EXPONENT_MODEL.replace(declared, &format!("{declared}{density}"));
        let model = parse_model_string(&text).expect("parses");
        let params = &model.default_params;
        let chain = [params.theta[0]];
        Response::at(&model, subject, params, &[0.1, -0.05], &vec![0], &chain).expect("a response")
    };
    let (normal, laplace) = (of(""), of(" density laplace"));
    assert!(normal.gain[(0, 0)] > 1.0, "premise: {}", normal.gain);
    assert!((&laplace.gain - &normal.gain).amax() < 1e-9 * normal.gain.amax(), "{}", laplace.gain);
    assert!((&laplace.a - &normal.a).amax() < 1e-9, "{}", laplace.a);
}

/// Across a jump the gradient's mean is not zero, so the step's zero is not the likelihood's: no
/// joint step where a random effect moves a lag past a bolus or switches a condition. The lag
/// without one is stepped as ever.
#[test]
fn no_joint_step_where_the_likelihood_can_jump() {
    let of = |lag: &str, scale: &str| {
        parse_model_string(&format!(
            "[parameters]\n  theta TVCL(2.0, 0.1, 20.0)\n  theta TVV(20.0, 1.0, 200.0)\n  \
             theta TVLAG(1.0, 0.1, 5.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_X ~ 0.09\n  \
             sigma ADD ~ 1.0\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  \
             {lag}\n{scale}[structural_model]\n  pk one_cpt_iv(cl=CL, v=V, lagtime=ALAG)\n\
             [error_model]\n  DV ~ additive(ADD)\n"
        ))
        .expect("parses")
    };
    let lagged = "ALAG = TVLAG * exp(ETA_X)";
    let cases = [
        ("an effect on the lag", lagged, "", false, 0.0),
        ("the same before an infusion", lagged, "", true, 50.0),
        (
            "a condition",
            "ALAG = TVLAG",
            "[scaling]\n  obs_scale = if (ETA_X > 0) 1.2 else 1.0\n",
            false,
            0.0,
        ),
        (
            "no effect on the lag",
            "ALAG = TVLAG",
            "[scaling]\n  obs_scale = exp(ETA_X)\n",
            true,
            0.0,
        ),
    ];
    for (what, lag, scale, stepped, rate) in cases {
        let model = of(lag, scale);
        let mut subject = one_subject(&[0.5, 1.5, 4.0], &[1.0, 3.0, 2.0]);
        subject.doses = vec![DoseEvent::new(0.0, 100.0, 1, rate, false, 0.0)];
        let population = Population {
            subjects: vec![subject],
            covariate_names: vec![],
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        };
        let params = model.default_params.clone();
        let packs_log = [true; 3];
        let mut x: Vec<f64> = params.theta.iter().map(|v| v.ln()).collect();
        let (lower, upper) = ([-10.0; 3], [10.0; 3]);
        let step = ShiftStep {
            model: &model,
            population: &population,
            schedules: &[None],
            params: &params,
            classes: None,
            cols: &vec![1],
            packs_log: &packs_log,
            lower: &lower,
            upper: &upper,
            gamma: 1.0,
        };
        let mut at = at_modes(&[vec![0.0; 2]]);
        let mut at: Vec<Option<&mut Posterior>> = at.iter_mut().map(Some).collect();
        let (before, mut etas, mut damping) = (x.clone(), vec![vec![0.1, 0.1]], 0.0);
        let moved = step.run(&mut x, &mut etas, &mut at, &mut [None], &mut damping);
        if stepped {
            assert!(moved.is_ok() && x != before, "{what}: {moved:?}");
        } else {
            assert_eq!(moved, Err(NoStep::NoResponse), "{what}");
            assert!(x == before && etas[0] == [0.1, 0.1], "{what}");
        }
    }
}
