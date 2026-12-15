//! #3495 — parameter-expanded SAEM (`saem_px`).
//!
//! The expansion's three pieces are tested apart: which ETAs it may rescale, the scale
//! step the data choose at a fixed set of draws, and the map back onto η and Ω's
//! statistic. A short fit then checks the option reaches the iteration at all.

use super::*;
use crate::parser::model_parser::parse_model_string;
use crate::types::{DoseEvent, Subject};

/// One-compartment IV with log-normal IIV on clearance only (mu-referenced), noise-free
/// data on a rich design, so each subject's η is pinned by its own data.
fn cl_model() -> CompiledModel {
    parse_model_string(
        r"
[parameters]
  theta TVCL(1.0, 0.05, 20.0)
  theta TVV(10.0, 1.0, 200.0)
  omega ETA_CL ~ 0.09
  sigma ADD_ERR ~ 0.05 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ additive(ADD_ERR)
",
    )
    .expect("#3495 fixture parses")
}

fn lcg(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

const N_SUBJ: usize = 30;

/// The η each subject's data were simulated at.
fn etas_true() -> Vec<Vec<f64>> {
    let mut st = 0x3495_u64;
    (0..N_SUBJ).map(|_| vec![0.5 * lcg(&mut st)]).collect()
}

/// Noise-free observations at TVCL = 1, TVV = 10 and [`etas_true`].
fn cl_population() -> Population {
    let times = [0.5f64, 2.0, 5.0, 10.0, 20.0];
    let subjects = etas_true()
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let cl = e[0].exp();
            Subject {
                id: format!("{}", i + 1),
                doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                dose_occasions: vec![1],
                occasions: vec![1; times.len()],
                obs_times: times.to_vec(),
                observations: times.iter().map(|t| 10.0 * (-(cl / 10.0) * t).exp()).collect(),
                obs_cmts: vec![1; times.len()],
                cens: vec![0; times.len()],
                ..Default::default()
            }
        })
        .collect();
    Population {
        subjects,
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    }
}

/// The total `log a` the expansion settles on from draws `factor ×` the truth, stepping
/// at the full SA step (`γ = 1`) and re-reading the data −log L at the rescaled draws each
/// time, as successive iterations do; plus the size of its first step.
fn settled_log_scale(factor: f64) -> (f64, f64) {
    let model = cl_model();
    let population = cl_population();
    let theta = [1.0, 10.0];
    let sigma = [0.05];
    let h = PX_LOG_SCALE_H;
    let mut curvature = None;
    let (mut total, mut first) = (0.0, f64::NAN);
    for _ in 0..30 {
        let f = |log_a: f64| {
            let draws: Vec<Vec<f64>> =
                etas_true().iter().map(|e| vec![factor * e[0] * (total + log_a).exp()]).collect();
            obs_nll_sum(&model, &population, &theta, &sigma, &draws, &[])
        };
        let step = px_log_scale_step(f(-h), f(0.0), f(h), h, &mut curvature, 1.0)
            .expect("convex in the scale");
        if first.is_nan() {
            first = step;
        }
        total += step;
    }
    (total, first)
}

/// The data choose the scale: draws shrunk to 0.8× the η the data were made at are
/// stretched back to them (`log a → ln 1.25`), and draws inflated to 1.25× are shrunk
/// (`→ ln 0.8`), each from a first step of the right sign. This is the move plain SAEM
/// makes only at the rate `1 − r`; a step that ignores the data, or reads the wrong sign,
/// fails both.
#[test]
fn px_step_rescales_draws_to_the_scale_the_data_were_made_at() {
    let want = 1.25f64.ln();
    let (up, up_first) = settled_log_scale(0.8);
    let (down, down_first) = settled_log_scale(1.25);
    let (at, at_first) = settled_log_scale(1.0);
    eprintln!(
        "px: up {up:.6} (first {up_first:.4}) down {down:.6} (first {down_first:.4}) \
         at {at:.2e} want ±{want:.6}"
    );
    assert!(up_first > 0.0 && down_first < 0.0, "first steps {up_first} {down_first}");
    // Noise-free data and an additive error: the data −log L is smallest at exactly these
    // η, and the step settles off it only by the central difference's O(h²) (see
    // `PX_LOG_SCALE_H`): measured 4.8e-5 for each of the three; 1e-4 is 2× that.
    assert!((up - want).abs() < 1e-4, "up {up}");
    assert!((down + want).abs() < 1e-4, "down {down}");
    assert!(at.abs() < 1e-4 && at_first.abs() < 1e-4, "at the truth {at}");
}

/// The Newton step: exact on a quadratic, clamped, and declined where it cannot be
/// trusted (non-convex, flat, or a non-finite value).
#[test]
fn px_log_scale_step_is_exact_on_a_quadratic_and_declines_outside_its_scope() {
    let h = 0.05;
    let step = |f: &dyn Fn(f64) -> f64| px_log_scale_step(f(-h), f(0.0), f(h), h, &mut None, 1.0);
    let q = |u0: f64, c: f64| move |u: f64| c * (u - u0) * (u - u0) + 7.0;
    let u = step(&q(0.2, 3.0)).unwrap();
    assert!((u - 0.2).abs() < 1e-12, "{u}");
    let u = step(&q(-0.1, 40.0)).unwrap();
    assert!((u + 0.1).abs() < 1e-12, "{u}");
    // Beyond the clamp, either side.
    assert_eq!(step(&q(2.0, 1.0)), Some(PX_MAX_LOG_SCALE));
    assert_eq!(step(&q(-2.0, 1.0)), Some(-PX_MAX_LOG_SCALE));
    // Concave and flat: no step.
    assert_eq!(step(&q(0.2, -3.0)), None);
    assert_eq!(px_log_scale_step(1.0, 1.0, 1.0, h, &mut None, 1.0), None);
    // A non-finite value anywhere: no step, and the averaged curvature is left alone.
    for (a, b, c) in [(f64::NAN, 1.0, 2.0), (2.0, f64::INFINITY, 2.0), (2.0, 1.0, f64::NAN)] {
        let mut curvature = Some(5.0);
        assert_eq!(px_log_scale_step(a, b, c, h, &mut curvature, 0.5), None);
        assert_eq!(curvature, Some(5.0));
    }
}

/// The curvature is the SA average, not this iteration's: the step is the slope over the
/// blended curvature, and the first call seeds it. A step over this draw's own curvature
/// is biased (see `px_log_scale_step`); deleting the average makes the second step 0.1.
#[test]
fn px_log_scale_step_divides_by_the_averaged_curvature() {
    let h = 0.05;
    // Slope −0.2 at u = 0 and curvature 2 (minimum at 0.1), then curvature 6.
    let f1 = |u: f64| (u - 0.1) * (u - 0.1);
    let f2 = |u: f64| 3.0 * (u - 0.1 / 3.0) * (u - 0.1 / 3.0);
    let mut curvature = None;
    let u1 = px_log_scale_step(f1(-h), f1(0.0), f1(h), h, &mut curvature, 0.5).unwrap();
    assert!((u1 - 0.1).abs() < 1e-12, "{u1}");
    assert!((curvature.unwrap() - 2.0).abs() < 1e-9);
    let u2 = px_log_scale_step(f2(-h), f2(0.0), f2(h), h, &mut curvature, 0.5).unwrap();
    // Averaged curvature 0.5·2 + 0.5·6 = 4, slope −0.2: step 0.05 (not 0.2/6).
    assert!((curvature.unwrap() - 4.0).abs() < 1e-9);
    assert!((u2 - 0.05).abs() < 1e-9, "{u2}");
}

/// The map back: η_j and every stored draw's η_j times `a`, Ω's statistic `a²` on the
/// diagonal entry and `a` on its row and column, every other entry untouched.
#[test]
fn px_rescale_eta_maps_the_scale_back_onto_eta_and_the_omega_statistic() {
    let a = 1.5f64;
    let mut etas = vec![vec![1.0, 2.0], vec![-3.0, 4.0]];
    let mut extra = vec![vec![vec![0.5, 6.0], vec![7.0, 8.0]]];
    let mut s2 = DMatrix::from_row_slice(2, 2, &[0.1, 0.02, 0.02, 0.3]);
    px_rescale_eta(&mut etas, &mut extra, &mut s2, 0, a.ln());
    let close = |x: f64, y: f64| (x - y).abs() < 1e-12;
    assert!(close(etas[0][0], 1.5) && close(etas[1][0], -4.5));
    assert_eq!((etas[0][1], etas[1][1]), (2.0, 4.0));
    assert!(close(extra[0][0][0], 0.75) && close(extra[0][1][0], 10.5));
    assert_eq!((extra[0][0][1], extra[0][1][1]), (6.0, 8.0));
    assert!(close(s2[(0, 0)], 0.1 * a * a));
    assert!(close(s2[(0, 1)], 0.02 * a) && close(s2[(1, 0)], 0.02 * a));
    assert_eq!(s2[(1, 1)], 0.3);
}

/// Eligibility: each exclusion leaves exactly its own η out and names it, and a model
/// outside the scope expands nothing and says why.
#[test]
fn px_eligible_etas_keeps_only_free_diagonal_mu_referenced_etas() {
    let names: Vec<String> = ["A", "B", "C", "D", "E"].iter().map(|s| s.to_string()).collect();
    let mut mask = DMatrix::from_element(5, 5, false);
    for j in 0..5 {
        mask[(j, j)] = true;
    }
    // D and E share a block.
    mask[(3, 4)] = true;
    mask[(4, 3)] = true;
    let fixed = [false, true, false, false, false];
    // C is not mu-referenced; B is FIX.
    let mu_ref = [0, 1, 3, 4];
    let (eligible, warning) = px_eligible_etas(&names, &mu_ref, &mask, &fixed, None);
    assert_eq!(eligible, vec![0]);
    let w = warning.expect("four ETAs left out");
    assert!(w.contains("leaves B, C, D, E unexpanded"), "{w}");
    assert!(!w.contains("A,") && !w.contains("leaves A"), "{w}");

    // Everything eligible: no warning.
    let (eligible, warning) =
        px_eligible_etas(&names[..1], &[0], &DMatrix::from_element(1, 1, true), &[false], None);
    assert_eq!((eligible, warning), (vec![0], None));

    // Out of scope: nothing expanded, and the reason named.
    let (eligible, warning) =
        px_eligible_etas(&names, &mu_ref, &mask, &fixed, Some("the model is a FREM model"));
    assert!(eligible.is_empty());
    let w = warning.unwrap();
    assert!(w.contains("`saem_px` is ignored because the model is a FREM model"), "{w}");
}

/// The scope gate names each case in turn, and an ordinary model passes it.
#[test]
fn px_scope_gap_names_mixture_and_passes_an_ordinary_model() {
    let model = cl_model();
    assert_eq!(px_scope_gap(&model, false), None);
    assert_eq!(px_scope_gap(&model, true), Some(MIXTURE_GAP));
}

/// The option reaches the iteration: on the same seed a `saem_px` fit ends at a different
/// Ω from the plain fit (deleting the expansion's call makes them identical), both finite.
#[test]
fn saem_px_changes_the_omega_trajectory_of_a_fit() {
    let model = cl_model();
    let population = cl_population();
    let fit = |px: bool| {
        let mut opts = crate::types::FitOptions::default();
        opts.method = crate::types::EstimationMethod::Saem;
        opts.saem_n_exploration = Some(30);
        opts.saem_n_convergence = 5;
        opts.saem_omega_burnin = 5;
        opts.saem_seed = Some(11);
        opts.run_covariance_step = false;
        opts.saem_px = px;
        run_saem(&model, &population, &model.default_params, &opts).expect("SAEM fit")
    };
    let plain = fit(false);
    let px = fit(true);
    let (w0, w1) = (plain.params.omega.matrix[(0, 0)], px.params.omega.matrix[(0, 0)]);
    eprintln!("omega2 plain {w0:.6} px {w1:.6}");
    assert!(w0.is_finite() && w1.is_finite());
    assert!((w0 - w1).abs() > 1e-6, "saem_px left Ω unchanged: {w0} vs {w1}");
    assert!(!px.warnings.iter().any(|w| w.contains("saem_px")), "{:?}", px.warnings);
}
