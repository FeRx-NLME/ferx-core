//! `saem_kernel = hmc` samples each subject's exact posterior, and the three things a fit with it
//! rests on: the curvature, the start at the mode and the θ that moves with the η.

use super::{transition, Chain, Posterior, Target, Trajectory};
use crate::estimation::inner_optimizer::find_ebe;
use crate::parser::model_parser::parse_model_string;
use crate::types::*;
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::SeedableRng;

const MODEL: &str = r"
[parameters]
  theta TVCL(3.0, 0.5, 30.0)
  theta TVV(20.0, 2.0, 200.0)
  omega ETA_CL ~ 0.09
  omega ETA_V ~ 0.05
  sigma PROP ~ 0.04

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV * exp(ETA_V)

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)
";

const IOV_MODEL: &str = r"
[parameters]
  theta TVCL(3.0, 0.5, 30.0)
  theta TVV(20.0, 2.0, 200.0)
  omega ETA_CL ~ 0.09
  kappa KAPPA_CL ~ 0.04
  sigma PROP ~ 0.04

[individual_parameters]
  CL = TVCL * exp(ETA_CL + KAPPA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)
";

/// Two observations after one dose: a posterior far from Gaussian in (η_CL, η_V).
fn subject() -> Subject {
    Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 8.0],
        observations: vec![4.1, 1.6],
        obs_cmts: vec![1; 2],
        cens: vec![0; 2],
        ..Default::default()
    }
}

/// Two occasions of two observations each, one dose per occasion.
fn iov_subject() -> Subject {
    Subject {
        id: "1".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(48.0, 100.0, 1, 0.0, false, 0.0),
        ],
        dose_occasions: vec![1, 2],
        obs_times: vec![1.0, 8.0, 49.0, 56.0],
        observations: vec![4.4, 2.0, 4.6, 1.2],
        obs_cmts: vec![1; 4],
        occasions: vec![1, 1, 2, 2],
        cens: vec![0; 4],
        ..Default::default()
    }
}

/// Exact mean and covariance of `exp(−U(x))` by quadrature: a coarse grid over the prior's
/// ±6 sd finds the bulk, then a fine grid over its mean ± 7 sd integrates it.
fn grid_moments(
    dim: usize, prior_sd: &[f64], u: &mut dyn FnMut(&[f64]) -> f64,
) -> (Vec<f64>, DMatrix<f64>) {
    let pass = |centre: &[f64], half: &[f64], n: usize, u: &mut dyn FnMut(&[f64]) -> f64| {
        let total = n.pow(dim as u32);
        let mut pts = Vec::with_capacity(total);
        let mut vals = Vec::with_capacity(total);
        for idx in 0..total {
            let mut r = idx;
            let x: Vec<f64> = (0..dim)
                .map(|d| {
                    let i = r % n;
                    r /= n;
                    centre[d] - half[d] + 2.0 * half[d] * i as f64 / (n - 1) as f64
                })
                .collect();
            vals.push(u(&x));
            pts.push(x);
        }
        assert!(vals.iter().all(|v| v.is_finite()), "the NLL is finite on the grid");
        let umin = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let w: Vec<f64> = vals.iter().map(|v| (umin - v).exp()).collect();
        let sw: f64 = w.iter().sum();
        let mean: Vec<f64> = (0..dim)
            .map(|d| pts.iter().zip(&w).map(|(p, wi)| wi * p[d]).sum::<f64>() / sw)
            .collect();
        let mut cov = DMatrix::<f64>::zeros(dim, dim);
        for (p, wi) in pts.iter().zip(&w) {
            for a in 0..dim {
                for b in 0..dim {
                    cov[(a, b)] += wi * (p[a] - mean[a]) * (p[b] - mean[b]) / sw;
                }
            }
        }
        (mean, cov)
    };
    let zero = vec![0.0; dim];
    let wide: Vec<f64> = prior_sd.iter().map(|s| 6.0 * s).collect();
    let (m0, c0) = pass(&zero, &wide, if dim > 2 { 31 } else { 81 }, u);
    let half: Vec<f64> = (0..dim).map(|d| 7.0 * c0[(d, d)].sqrt()).collect();
    pass(&m0, &half, if dim > 2 { 41 } else { 161 }, u)
}

/// The chain's moments against the exact ones: means within four batch-means standard
/// errors (40 batches), covariances within 10 % of `sqrt(Σ_aa Σ_bb)`.
fn assert_moments(label: &str, draws: &[Vec<f64>], mean: &[f64], cov: &DMatrix<f64>) {
    let dim = mean.len();
    let n = draws.len();
    let m: Vec<f64> =
        (0..dim).map(|d| draws.iter().map(|x| x[d]).sum::<f64>() / n as f64).collect();
    let n_batch = 40;
    let bs = n / n_batch;
    for d in 0..dim {
        let bm: Vec<f64> = (0..n_batch)
            .map(|b| draws[b * bs..(b + 1) * bs].iter().map(|x| x[d]).sum::<f64>() / bs as f64)
            .collect();
        let mb = bm.iter().sum::<f64>() / n_batch as f64;
        let se = (bm.iter().map(|v| (v - mb).powi(2)).sum::<f64>()
            / (n_batch * (n_batch - 1)) as f64)
            .sqrt();
        assert!(
            (m[d] - mean[d]).abs() < 4.0 * se + 1e-3 * cov[(d, d)].sqrt(),
            "{label}: mean[{d}] {} vs exact {} (se {se:.2e})",
            m[d],
            mean[d]
        );
    }
    for a in 0..dim {
        for b in 0..dim {
            let c = draws.iter().map(|x| (x[a] - m[a]) * (x[b] - m[b])).sum::<f64>() / n as f64;
            let scale = (cov[(a, a)] * cov[(b, b)]).sqrt();
            assert!(
                (c - cov[(a, b)]).abs() < 0.1 * scale,
                "{label}: cov[{a},{b}] {c:.4e} vs exact {:.4e}",
                cov[(a, b)]
            );
        }
    }
}

fn target<'a>(model: &'a CompiledModel, s: &'a Subject, p: &'a ModelParameters) -> Target<'a> {
    Target {
        model,
        subject: s,
        theta: &p.theta,
        omega: &p.omega,
        omega_iov: p.omega_iov.as_ref(),
        sigma: &p.sigma.values,
        schedule: None,
    }
}

fn fit_hmc(model: &CompiledModel, subjects: Vec<Subject>, covariates: &[&str]) -> FitResult {
    let population = Population {
        subjects,
        covariate_names: covariates.iter().map(|c| c.to_string()).collect(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let options = FitOptions {
        method: EstimationMethod::Saem,
        saem_kernel: SaemKernel::Hmc,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    crate::fit(model, &population, &model.default_params, &options).expect("fits")
}

/// The number of steps is a quarter turn: on a unit normal the end point does not depend on
/// the start. The count follows `d^¼`, never below two.
#[test]
fn the_trajectory_forgets_its_start_on_a_unit_normal() {
    for (d, want) in [(1, 2), (12, 2), (34, 2), (50, 3), (500, 4)] {
        let Trajectory { step, steps } = Trajectory::unit_normal(d);
        assert_eq!(steps, want, "{d} dimensions");
        let (mut x, mut p) = (1.0, 0.0);
        for _ in 0..steps {
            p -= 0.5 * step * x;
            x += step * p;
            p -= 0.5 * step * x;
        }
        assert!(f64::abs(x) < 1e-12, "{d} dimensions: {x} of the start is left");
        let accept =
            2.0 * crate::stats::special::normal_cdf(-(d as f64).sqrt() * step * step / 8.0);
        assert!(accept > 0.65, "{d} dimensions: acceptance {accept}");
    }
}

/// The step is drawn, not read off the chain: on a normal posterior a trajectory's end is then an
/// affine function of its start, for the same draws.
#[test]
fn the_step_does_not_depend_on_the_state() {
    let model = parse_model_string(MODEL).expect("parses");
    let mut s = subject();
    (s.obs_times, s.observations, s.obs_cmts, s.cens) = (vec![], vec![], vec![], vec![]);
    let p = &model.default_params;
    let target = target(&model, &s, p);
    let l = &p.omega.chol;
    let affine = (0..20)
        .filter(|&seed| {
            let end = |at: f64| {
                let z: Vec<f64> = (0..2).map(|d| at * l[(d, d)]).collect();
                let mut chain = Chain { nll: target.nll(&z), z, gradient: None };
                transition(&mut chain, l, &target, &mut StdRng::seed_from_u64(seed));
                chain.z
            };
            let (a, b, c) = (end(0.0), end(0.3), end(0.6));
            (0..2).all(|d| (a[d] - 2.0 * b[d] + c[d]).abs() < 1e-12)
        })
        .count();
    // The others were rejected from one of the three starts.
    assert!(affine >= 17, "{affine} of 20");
}

/// Far down the tail of a two-compartment posterior, flat in absorption and volume together, the
/// curvature is 30 times the mode's and the first step is unstable. A chain there has to come
/// back at the rate the posterior asks for: with the second try half of them do within 25
/// transitions; without it in about 900.
#[test]
fn a_chain_comes_back_from_a_narrow_tail() {
    let text = std::fs::read_to_string("examples/two_cpt_oral_cov.ferx").expect("reads");
    let model = crate::parser::model_parser::parse_full_model(&text).expect("parses").model;
    let data = std::path::Path::new("data/two_cpt_oral_cov.csv");
    let population = crate::io::datareader::read_nonmem_csv(data, None, None).expect("reads");
    let s = population.subjects.iter().find(|s| s.id == "24").expect("subject 24");
    // Where a long fit had left the parameters and this subject's chain.
    let mut p = model.default_params.clone();
    p.theta = vec![4.9203, 47.092, 9.6739, 94.807, 1.2160, 0.75564, 0.54713];
    let omega = DVector::from_vec(vec![0.11058, 0.12130, 0.049188, 0.034765, 0.21142]);
    p.omega = OmegaMatrix::from_matrix(
        DMatrix::from_diagonal(&omega),
        p.omega.eta_names.clone(),
        p.omega.diagonal,
    );
    p.sigma.values = vec![0.018425];
    let far = vec![-0.4583, -0.56116, -0.091929, -0.17991, -1.13223];
    let target = target(&model, s, &p);
    let at = Posterior::at(&model, s, &p, None, None, &FitOptions::default()).expect("served");
    let ka = 4;
    assert!((at.mode[ka] + 0.613).abs() < 0.02, "the mode is at {:?}", at.mode);
    let back = (0..40)
        .filter(|&seed| {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut chain = Chain { nll: target.nll(&far), z: far.clone(), gradient: None };
            (0..150).any(|_| {
                transition(&mut chain, &at.l, &target, &mut rng);
                chain.z[ka] > 0.5 * (at.mode[ka] + far[ka])
            })
        })
        .count();
    assert!(back >= 35, "{back} of 40 chains came back within 150 transitions");
}

/// The kernel reproduces the posterior's exact moments, by quadrature, on nonlinear models: over
/// two η, and jointly over an η and two occasions' κ.
#[test]
fn hmc_samples_the_exact_posterior() {
    for (label, model, s) in [("eta", MODEL, subject()), ("iov", IOV_MODEL, iov_subject())] {
        let model = parse_model_string(model).expect("parses");
        let p = &model.default_params;
        let target = target(&model, &s, p);
        let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
        let d = at.mode.len();
        let prior_sd: Vec<f64> = (0..d)
            .map(|j| match j.checked_sub(model.n_eta) {
                None => p.omega.matrix[(j, j)].sqrt(),
                Some(_) => p.omega_iov.as_ref().expect("a κ").matrix[(0, 0)].sqrt(),
            })
            .collect();
        let (mean, cov) = grid_moments(d, &prior_sd, &mut |z| target.nll(z));
        let mut rng = StdRng::seed_from_u64(2986);
        let mut chain = Chain { nll: target.nll(&at.mode), z: at.mode.clone(), gradient: None };
        let draws: Vec<Vec<f64>> = (0..20_000)
            .map(|_| {
                transition(&mut chain, &at.l, &target, &mut rng);
                chain.z.clone()
            })
            .collect();
        assert_moments(label, &draws, &mean, &cov);
    }
}

/// A chain does not leave the basin it starts in, so the start is the lowest mode. In the
/// flip-flop model (absorption and elimination exchanged) the descent from the prior's mode ends
/// in the wrong one for some subject.
#[test]
fn the_start_is_the_lowest_mode() {
    let read = |p: &str| std::fs::read_to_string(p).expect("reads");
    let model =
        crate::parser::model_parser::parse_full_model(&read("examples/warfarin_ode_lagtime.ferx"))
            .expect("parses")
            .model;
    let data = std::path::Path::new("data/warfarin_ode_lagtime.csv");
    let population = crate::io::datareader::read_nonmem_csv(data, None, None).expect("reads");
    let p = &model.default_params;
    let gains: Vec<f64> = population
        .subjects
        .iter()
        .map(|s| {
            let target = target(&model, s, p);
            let at = Posterior::at(&model, s, p, None, None, &FitOptions::default());
            let descent = find_ebe(&model, s, p, 200, 1e-8, None, None, 0);
            target.nll(descent.eta.as_slice()) - target.nll(&at.expect("served").mode)
        })
        .collect();
    assert!(gains.iter().all(|g| *g > -1e-6), "a start above the descent's end: {gains:?}");
    assert!(gains.iter().any(|g| *g > 5.0), "premise: no subject has a lower mode: {gains:?}");
}

/// Three random effects of which the data pin two, to 10⁻³ of the prior's sd, and leave the
/// third (`KA`, sampled long after absorption) near its prior.
const SHARP_MODEL: &str = r"
[parameters]
  theta TVCL(0.25, 0.001, 10.0)
  theta TVV(12.0, 0.1, 500.0)
  theta TVKA(1.2, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V ~ 0.04
  omega ETA_KA ~ 0.25
  sigma PROP ~ 0.0003 (sd) FIX

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP)
";

/// Subject `i` of 24, its parameters spread over the prior and its residuals of the model's size.
fn sharp_subject(i: usize) -> Subject {
    let u = |a: usize| 2.0 * ((i * a % 24) as f64 + 0.5) / 24.0 - 1.0;
    let (cl, v, ka) =
        (0.2 * (0.5 * u(5)).exp(), 10.0 * (0.35 * u(7)).exp(), 1.5 * (0.8 * u(11)).exp());
    let k = cl / v;
    let obs_times = vec![4.0, 8.0, 12.0, 24.0, 48.0, 72.0, 96.0, 120.0];
    let observations = obs_times
        .iter()
        .enumerate()
        .map(|(j, t): (usize, &f64)| {
            let c = 100.0 / v * ka / (ka - k) * ((-k * t).exp() - (-ka * t).exp());
            c * (1.0 + 0.0003 * 1.4 * (2.4 * (i * 8 + j) as f64).sin())
        })
        .collect();
    Subject {
        id: i.to_string(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_cmts: vec![1; 8],
        cens: vec![0; 8],
        obs_times,
        observations,
        ..Default::default()
    }
}

/// The curvature is what lets a chain move when the data inform the effects unequally: in Ω's
/// scale hardly any transition is accepted.
#[test]
fn the_curvature_scales_unequally_informed_effects() {
    let model = parse_model_string(SHARP_MODEL).expect("parses");
    let (s, p) = (sharp_subject(3), &model.default_params);
    let target = target(&model, &s, p);
    let at = Posterior::at(&model, &s, p, None, None, &FitOptions::default()).expect("served");
    let moves = |l: &DMatrix<f64>| {
        let mut rng = StdRng::seed_from_u64(1);
        let mut chain = Chain { nll: target.nll(&at.mode), z: at.mode.clone(), gradient: None };
        (0..500).filter(|_| transition(&mut chain, l, &target, &mut rng)).count()
    };
    let (ours, prior) = (moves(&at.l), moves(&p.omega.chol));
    assert!(ours > 250 && prior < 25, "of 500 transitions {ours} moved, in Ω's scale {prior}");
}

/// A model whose assay error is known and small: from the prior's mode the chains start hundreds
/// of posterior standard deviations from the data and do not get there.
#[test]
fn a_known_precise_assay_does_not_strand_the_chains() {
    let model = parse_model_string(SHARP_MODEL).expect("parses");
    let fit = fit_hmc(&model, (0..24).map(sharp_subject).collect(), &[]);
    // Uniform on ±0.5, ±0.35, ±0.8: variances 0.083, 0.041, 0.21.
    for (d, want) in [(0, 0.083), (1, 0.041), (2, 0.21)] {
        let got = fit.omega[(d, d)];
        assert!((got / want - 1.0).abs() < 0.25, "Ω[{d}] {got}, data {want}");
    }
    assert!((fit.theta[0] / 0.2 - 1.0).abs() < 0.05, "CL {}", fit.theta[0]);
    assert_eq!(fit.saem_n_subjects_hmc, Some(24));
}

/// A FREM model: the covariate η is known to 10⁻⁴ of its prior's sd. Scaled by Ω no chain moves,
/// and the residual error takes up part of the spread between subjects.
#[test]
fn a_frem_fit_keeps_its_pk_variability() {
    let model = parse_model_string(
        r"
[parameters]
  theta TVCL(3.0, 0.5, 30.0)
  theta TVV(20.0, 2.0, 200.0)
  theta TV_WT(70.0, 1.0, 200.0) FIX
  block_omega (ETA_CL, ETA_V, ETA_WT_FREM) = [0.09, 0.0, 0.05, 0.0, 0.0, 100.0]
  sigma PROP ~ 0.04
  sigma EPSCOV ~ 1e-6 FIX

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV * exp(ETA_V)

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)

[fit_options]
  frem_predictions = TV_WT/ETA_WT_FREM:100
  frem_sigma = EPSCOV
",
    )
    .expect("parses");
    let n = 20;
    let subjects: Vec<Subject> = (0..n)
        .map(|i| {
            let u = |a: usize| 2.0 * ((i * a % n) as f64 + 0.5) / n as f64 - 1.0;
            let (cl, v) = (3.0 * (0.5 * u(3)).exp(), 20.0 * (0.35 * u(7)).exp());
            let obs_times = vec![0.0, 1.0, 3.0, 6.0, 12.0, 24.0];
            let mut observations: Vec<f64> = obs_times
                .iter()
                .enumerate()
                .map(|(j, t): (usize, &f64)| {
                    let eps = 0.03 * 1.4 * (2.4 * (i * 6 + j) as f64).sin();
                    100.0 / v * (-cl / v * t).exp() * (1.0 + eps)
                })
                .collect();
            observations[0] = 70.0 + 15.0 * u(3);
            Subject {
                id: i.to_string(),
                doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                obs_cmts: vec![1; 6],
                cens: vec![0; 6],
                fremtype: vec![100, 0, 0, 0, 0, 0],
                obs_times,
                observations,
                ..Default::default()
            }
        })
        .collect();
    let fit = fit_hmc(&model, subjects, &[]);
    assert!(fit.sigma[0] < 0.05, "the PK residual error is {}", fit.sigma[0]);
    // Uniform on ±0.5 and ±0.35: variances 0.083 and 0.041.
    for (d, want) in [(0, 0.083), (1, 0.041)] {
        let got = fit.omega[(d, d)];
        assert!((got / want - 1.0).abs() < 0.3, "Ω[{d}] {got}, data {want}");
    }
}

/// The same θ through a fit: with the plain M-step it has hardly left its start at the end.
#[test]
fn a_fit_reaches_a_theta_without_a_random_effect() {
    let (model, population) = crate::estimation::saem_shift::tests::exponent_fixture();
    let fit = fit_hmc(&model, population.subjects, &["WT"]);
    assert!((fit.theta[2] - 0.75).abs() < 0.03, "the exponent is {}", fit.theta[2]);
    assert!(!fit.warnings.iter().any(|w| w.contains("NO associated ETA")), "{:?}", fit.warnings);
}

/// A subject the engine has no curvature for keeps the random walk, and the fit says so: here
/// two with FREM rows in a model with occasions.
#[test]
fn a_subject_without_a_curvature_keeps_the_random_walk() {
    let model = parse_model_string(IOV_MODEL).expect("parses");
    let subjects = (0..6)
        .map(|i| {
            let mut s = iov_subject();
            s.id = format!("{i}");
            if i < 2 {
                s.fremtype = vec![0, 0, 0, 1];
            }
            s
        })
        .collect();
    let fit = fit_hmc(&model, subjects, &[]);
    assert_eq!(fit.saem_n_subjects_hmc, Some(4));
    assert!(fit.warnings.iter().any(|w| w.contains("2 of 6 subjects have no gradient")));
}
