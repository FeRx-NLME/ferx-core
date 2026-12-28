//! The mode-response step: the marginal it must leave alone, and where it takes a θ.

use super::ShiftStep;
use crate::parser::model_parser::parse_model_string;
use crate::types::*;
use nalgebra::DMatrix;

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
        inner_maxiter: 200,
        inner_tol: 1e-10,
    };
    // `x = ln BWT`, so `dθ/dx = θ`.
    let chain = [params.theta[2]];
    let at = step.at_mode(0, &[0.0, 0.0], &chain).expect("a mode");
    let subject = &population.subjects[0];
    let response = at.response(&model, subject, &params, step.cols, &chain).expect("a response").a;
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

/// A weight exponent on CL that no random effect carries, its start half the value (0.75) the
/// noise-free data of 30 subjects were made with.
pub(crate) fn exponent_fixture() -> (CompiledModel, Population) {
    let model = parse_model_string(
        r"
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
",
    )
    .expect("parses");
    assert!(model.covariate_mu_refs.is_empty(), "the exponent must be left to the M-step");
    let n = 30;
    let subjects: Vec<Subject> = (0..n)
        .map(|i| {
            let u = |a: usize| 2.0 * ((i * a % n) as f64 + 0.5) / n as f64 - 1.0;
            let wt = 70.0 * (0.5 * u(7)).exp();
            let (cl, v) =
                (3.0 * (wt / 70.0).powf(0.75) * (0.1 * u(11)).exp(), 20.0 * (0.2 * u(13)).exp());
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

/// The mode-response step (`saem_shift`) brings a θ that no random effect carries from half its
/// value to its marginal optimum in a few steps, and stays there.
#[test]
fn the_mode_response_moves_a_theta_without_a_random_effect() {
    let (model, population) = exponent_fixture();
    let n = population.subjects.len();
    let mut params = model.default_params.clone();
    let cols = vec![2_usize];
    let packs_log = vec![true; 3];
    let lower: Vec<f64> = params.theta_lower.iter().map(|v| v.ln()).collect();
    let upper: Vec<f64> = params.theta_upper.iter().map(|v| v.ln()).collect();
    let mode_at = |p: &ModelParameters| -> Vec<Vec<f64>> {
        population
            .subjects
            .iter()
            .map(|s| {
                let e = crate::estimation::inner_optimizer::find_ebe(
                    &model, s, p, 200, 1e-10, None, None, 0,
                );
                e.eta.as_slice().to_vec()
            })
            .collect()
    };
    let mut one_step = |start: f64| {
        params.theta[2] = start;
        let mut x: Vec<f64> = params.theta.iter().map(|v| v.ln()).collect();
        let mut etas = mode_at(&params);
        let (mut modes, mut damping) = (etas.clone(), 0.0);
        let before = etas.clone();
        let step = ShiftStep {
            model: &model,
            population: &population,
            schedules: &vec![None; n],
            params: &params,
            classes: None,
            cols: &cols,
            packs_log: &packs_log,
            lower: &lower,
            upper: &upper,
            gamma: 1.0,
            inner_maxiter: 200,
            inner_tol: 1e-8,
        };
        assert_eq!(
            step.run(&mut x, &mut etas, &mut modes.iter_mut().collect::<Vec<_>>(), &mut damping),
            Some(cols.clone())
        );
        // `ln CL_i` before and after: carried by η, not by θ.
        assert!(etas.iter().flatten().chain(&x).all(|v| v.is_finite()));
        let drift: Vec<f64> = population
            .subjects
            .iter()
            .zip(before.iter().zip(&etas))
            .map(|(s, (b, a))| {
                let w = (s.covariates["WT"] / 70.0).ln();
                (w * (x[2].exp() - start) + a[0] - b[0]).abs()
            })
            .collect();
        (x[2].exp(), drift)
    };
    // The data carry no noise, so with η held at the modes the plain M-step would not move at all.
    let (first, _) = one_step(0.4);
    assert!(first > 0.58, "one step from 0.4 to {first}");
    let near = (0..5).fold(first, |at, _| one_step(at).0);
    assert!((near - 0.75).abs() < 0.03, "after six steps at {near}");
    let (next, drift) = one_step(near);
    assert!((next - near).abs() < 1e-3, "still moving from {near} to {next}");
    assert!(drift.iter().all(|d| *d < 1e-3), "individual clearances moved by {drift:?}");
}
