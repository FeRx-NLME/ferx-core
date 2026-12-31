//! The mode-response step: the marginal it must leave alone, and where it takes a θ.

use super::{fixed_eta_theta_adjoint_cols, joint_jacobian, NoStep, Response, ShiftStep};
use crate::estimation::saem_hmc::Posterior;
use crate::parser::model_parser::parse_model_string;
use crate::types::*;
use nalgebra::DMatrix;

/// Posteriors at `modes`; the step reads nothing else of them.
fn at_modes(modes: &[Vec<f64>]) -> Vec<Posterior> {
    let l = DMatrix::identity(2, 2);
    modes.iter().map(|m| Posterior { mode: m.clone(), l: l.clone(), laplace: true }).collect()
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
