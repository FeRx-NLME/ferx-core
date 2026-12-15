//! FD-parity tests for the fixed-η observation-NLL gradients.
//!
//! Each test pins one branch of [`super::obs_nll_subject_grad`] /
//! [`super::obs_nll_subject_grad_iov`] against a forward finite difference of the
//! corresponding NLL evaluator in the same packed `[log_theta | log_sigma]` space.
//! These functions are shared by SAEM's M-step and variational inference, so a
//! wrong entry here is silently wrong in two estimators at once.
#[allow(unused_imports)]
use ferx_model::internal::*;

use super::*;
// The FD reference for the population-level checks: SAEM's M-step objective,
// which sums `obs_nll_subject_into` over subjects at fixed η.
use crate::estimation::saem::obs_nll_sum;
use crate::types::test_helpers::analytical_model;
use crate::types::GradientMethod;
/// `obs_nll_subject_grad` summed over subjects must match the reference
/// forward-FD of `obs_nll_sum` to within 1e-4 relative tolerance for all
/// non-pinned packed parameters (theta + sigma).
#[test]
fn obs_nll_subject_grad_matches_obs_nll_sum_fd() {
    use crate::types::{DoseEvent, Population};

    let model = analytical_model(GradientMethod::Auto);

    let make_subj = |id: &str, obs: f64| Subject {
        id: id.into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 4.0, 8.0],
        observations: vec![obs, obs * 0.6, obs * 0.3],
        obs_cmts: vec![1, 1, 1],
        cens: vec![0, 0, 0],
        ..Default::default()
    };

    let population = Population {
        subjects: vec![make_subj("1", 8.0), make_subj("2", 5.0), make_subj("3", 11.0)],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };

    let theta = vec![1.5f64, 20.0]; // CL, V
    let sigma_values = vec![0.2f64]; // proportional
    let etas: Vec<Vec<f64>> = vec![vec![0.0], vec![0.1], vec![-0.1]];
    let n_theta = 2;
    let n_sigma = 1;
    let n = n_theta + n_sigma;

    // Compute reference gradient via forward-FD of obs_nll_sum.
    let f0 = obs_nll_sum(&model, &population, &theta, &sigma_values, &etas, &[]);
    let h = 1e-5;
    let mut ref_grad = vec![0.0f64; n];
    // Theta perturbations (in natural scale).
    for i in 0..n_theta {
        let mut theta_p = theta.clone();
        theta_p[i] += h;
        let fp = obs_nll_sum(&model, &population, &theta_p, &sigma_values, &etas, &[]);
        // FD in natural scale; convert to log-packed space (d/d_log = theta * d/d_theta)
        ref_grad[i] = theta[i] * (fp - f0) / h;
    }
    // Sigma perturbation (in natural scale; convert to log-packed).
    {
        let mut sigma_p = sigma_values.clone();
        sigma_p[0] += h;
        let fp = obs_nll_sum(&model, &population, &theta, &sigma_p, &etas, &[]);
        ref_grad[n_theta] = sigma_values[0] * (fp - f0) / h;
    }

    // Compute gradient via obs_nll_subject_grad summed over subjects.
    let mask: Vec<bool> = theta.iter().map(|_| true).collect(); // all log-packed
    let lo = vec![-1e30f64; n];
    let hi = vec![1e30f64; n];
    let mut total_nll = 0.0f64;
    let mut total_grad = vec![0.0f64; n];
    let mut scratch = EventPkParams::default();
    for (i, subject) in population.subjects.iter().enumerate() {
        let (nll_i, grad_i) = obs_nll_subject_grad(
            &model,
            subject,
            &theta,
            &sigma_values,
            &etas[i],
            &mask,
            &lo,
            &hi,
            n_theta,
            n_sigma,
            &mut scratch,
        );
        total_nll += nll_i;
        for (g, gi) in total_grad.iter_mut().zip(grad_i.iter()) {
            *g += gi;
        }
    }

    assert!((total_nll - f0).abs() < 1e-10, "nll mismatch: {} vs {}", total_nll, f0);

    for j in 0..n {
        let rel = if ref_grad[j].abs() > 1e-10 {
            (total_grad[j] - ref_grad[j]).abs() / ref_grad[j].abs()
        } else {
            (total_grad[j] - ref_grad[j]).abs()
        };
        assert!(
            rel < 1e-4,
            "grad[{j}]: obs_nll_subject_grad={:.6e}, ref={:.6e}, rel={:.2e}",
            total_grad[j],
            ref_grad[j],
            rel
        );
    }
}

/// IOV M-step gradient (`obs_nll_subject_grad_iov`) must match the forward-FD
/// of `obs_nll_subject_into_iov` in log-packed space. This guards the
/// analytical gradient that the gradient-based M-step would use — it is not
/// exercised by the default BOBYQA M-step (derivative-free), so without this
/// direct test the function is untested. Single subject, 2 occasions, κ on CL.
#[test]
fn obs_nll_subject_grad_iov_matches_fd() {
    use crate::types::{
        CompiledModel, DoseEvent, ErrorModel, ErrorSpec, ModelParameters, OmegaMatrix, PkParams,
        Subject,
    };
    use std::collections::HashMap;

    // Minimal IOV model: CL = TVCL·exp(ETA_CL + KAPPA_CL), V = TVV.
    let model = CompiledModel {
        name: "iov_grad_test".into(),
        error_spec: ErrorSpec::Single(ErrorModel::Proportional),
        pk_param_fn: Box::new(|theta: &[f64], eta: &[f64], _: &HashMap<String, f64>, _t: f64| {
            let mut p = PkParams::default();
            let kappa = if eta.len() > 1 { eta[1] } else { 0.0 };
            p.values[0] = theta[0] * (eta[0] + kappa).exp();
            p.values[1] = theta[1];
            p
        }),
        n_kappa: 1,
        kappa_names: vec!["KAPPA_CL".into()],
        kappa_init_as_sd: vec![false],
        derived_exprs: Vec::new(),
        output_columns: Vec::new(),
        ..crate::types::test_helpers::bare_model(ModelParameters {
            omega_iov: Some(OmegaMatrix::from_diagonal(&[0.04], vec!["KAPPA_CL".into()])),
            kappa_fixed: vec![false],
            ..crate::types::test_helpers::bare_params(OmegaMatrix::from_diagonal(
                &[0.09],
                vec!["ETA_CL".into()],
            ))
        })
    };

    // One subject, 2 occasions (times 1–3 occ 1, 4–6 occ 2), one dose each.
    let subject = Subject {
        id: "S1".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(3.5, 100.0, 1, 0.0, false, 0.0),
        ],
        obs_times: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        obs_raw_times: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        observations: vec![36.0, 28.0, 21.0, 34.0, 26.0, 19.0],
        obs_cmts: vec![1; 6],
        cens: vec![0; 6],
        occasions: vec![1, 1, 1, 2, 2, 2],
        dose_occasions: vec![1, 2],
        ..Default::default()
    };

    let theta = vec![5.0f64, 50.0];
    let sigma = vec![0.05f64];
    let eta = vec![0.1f64];
    let kappas: Vec<Vec<f64>> = vec![vec![0.05], vec![-0.05]]; // one per occasion
    let n_theta = 2;
    let n_sigma = 1;
    let n = n_theta + n_sigma;

    let mut scratch = EventPkParams::default();
    let (nll, grad) = obs_nll_subject_grad_iov(
        &model,
        &subject,
        &theta,
        &sigma,
        &eta,
        &kappas,
        &[true, true, true],
        &[-1e30; 3],
        &[1e30; 3],
        n_theta,
        n_sigma,
        &mut scratch,
    );

    // Reference: forward-FD of obs_nll_subject_into_iov in log-packed space.
    let f0 =
        obs_nll_subject_into_iov(&model, &subject, &theta, &sigma, &eta, &kappas, &mut scratch);
    assert!((nll - f0).abs() < 1e-10, "nll mismatch: {nll} vs {f0}");

    let h = 1e-6;
    let mut ref_grad = vec![0.0f64; n];
    for i in 0..n_theta {
        let mut tp = theta.clone();
        tp[i] += h;
        let fp =
            obs_nll_subject_into_iov(&model, &subject, &tp, &sigma, &eta, &kappas, &mut scratch);
        ref_grad[i] = theta[i] * (fp - f0) / h; // d/d_log = theta · d/d_theta
    }
    {
        let mut sp = sigma.clone();
        sp[0] += h;
        let fp =
            obs_nll_subject_into_iov(&model, &subject, &theta, &sp, &eta, &kappas, &mut scratch);
        ref_grad[n_theta] = sigma[0] * (fp - f0) / h;
    }

    for j in 0..n {
        let rel = if ref_grad[j].abs() > 1e-8 {
            (grad[j] - ref_grad[j]).abs() / ref_grad[j].abs()
        } else {
            (grad[j] - ref_grad[j]).abs()
        };
        assert!(
            rel < 1e-4,
            "grad[{j}]: analytical={:.6e}, fd={:.6e}, rel={:.2e}",
            grad[j],
            ref_grad[j],
            rel
        );
    }
}

/// Per-CMT (multi-endpoint) M-step gradient must match the forward-FD of
/// `obs_nll_sum` — the correctness gate for the per-CMT `dvar_df` /
/// `dvar_dlogsigma` score terms. Two endpoints with *different* error
/// models (proportional PK on CMT=1, additive PD on CMT=2) so a single
/// error model would give the wrong Jacobian for one endpoint.
#[test]
fn obs_nll_subject_grad_per_cmt_matches_fd() {
    use crate::parser::model_parser::parse_model_string;
    use crate::types::{DoseEvent, Population};

    let model = parse_model_string(
        r"
[parameters]
  theta TVCL(1.0, 0.1, 10.0)
  theta TVV(10.0, 1.0, 100.0)
  theta TVKE0(0.5, 0.05, 5.0)
  omega ETA_CL ~ 0.04
  sigma PROP_ERR_PK ~ 0.10 (sd)
  sigma ADD_ERR_PD  ~ 0.50 (sd)

[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  KE0 = TVKE0

[structural_model]
  ode(states=[central, effect])

[odes]
  d/dt(central) = -CL/V * central
  d/dt(effect)  =  KE0 * (central/V - effect)

[scaling]
  y[CMT=1] = central / V
  y[CMT=2] = effect

[error_model]
  CMT=1: DV ~ proportional(PROP_ERR_PK)
  CMT=2: DV ~ additive(ADD_ERR_PD)
",
    )
    .expect("per-CMT ODE model parses");

    // obs at CMT=1 (PK) and CMT=2 (PD), interleaved.
    let make_subj = |id: &str, scale: f64| Subject {
        id: id.into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 1.0, 2.0, 2.0, 4.0, 4.0],
        observations: vec![
            8.0 * scale,
            2.0 * scale,
            6.0 * scale,
            3.0 * scale,
            4.0 * scale,
            3.5 * scale,
        ],
        obs_cmts: vec![1, 2, 1, 2, 1, 2],
        cens: vec![0; 6],
        ..Default::default()
    };
    let population = Population {
        subjects: vec![make_subj("1", 1.0), make_subj("2", 1.1)],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };

    let theta = vec![1.0f64, 10.0, 0.5];
    let sigma_values = vec![0.10f64, 0.50];
    let etas: Vec<Vec<f64>> = vec![vec![0.0], vec![0.05]];
    let n_theta = 3;
    let n_sigma = 2;
    let n = n_theta + n_sigma;

    // Reference gradient: forward-FD of obs_nll_sum, in log-packed space.
    let f0 = obs_nll_sum(&model, &population, &theta, &sigma_values, &etas, &[]);
    let h = 1e-6;
    let mut ref_grad = vec![0.0f64; n];
    for i in 0..n_theta {
        let mut tp = theta.clone();
        tp[i] += h;
        let fp = obs_nll_sum(&model, &population, &tp, &sigma_values, &etas, &[]);
        ref_grad[i] = theta[i] * (fp - f0) / h;
    }
    for k in 0..n_sigma {
        let mut sp = sigma_values.clone();
        sp[k] += h;
        let fp = obs_nll_sum(&model, &population, &theta, &sp, &etas, &[]);
        ref_grad[n_theta + k] = sigma_values[k] * (fp - f0) / h;
    }

    // Analytical gradient: sum of per-subject obs_nll_subject_grad.
    let mask = vec![true; n_theta];
    let lo = vec![-1e30f64; n];
    let hi = vec![1e30f64; n];
    let mut total_nll = 0.0f64;
    let mut total_grad = vec![0.0f64; n];
    let mut scratch = EventPkParams::default();
    for (i, subject) in population.subjects.iter().enumerate() {
        let (nll_i, grad_i) = obs_nll_subject_grad(
            &model,
            subject,
            &theta,
            &sigma_values,
            &etas[i],
            &mask,
            &lo,
            &hi,
            n_theta,
            n_sigma,
            &mut scratch,
        );
        total_nll += nll_i;
        for (g, gi) in total_grad.iter_mut().zip(grad_i.iter()) {
            *g += gi;
        }
    }

    assert!((total_nll - f0).abs() < 1e-8, "nll mismatch: {total_nll} vs {f0}");
    for j in 0..n {
        let rel = if ref_grad[j].abs() > 1e-8 {
            (total_grad[j] - ref_grad[j]).abs() / ref_grad[j].abs()
        } else {
            (total_grad[j] - ref_grad[j]).abs()
        };
        assert!(
            rel < 1e-3,
            "per-CMT grad[{j}]: analytical={:.6e}, fd={:.6e}, rel={:.2e}",
            total_grad[j],
            ref_grad[j],
            rel
        );
    }
}

/// Dense residual-covariance M-step gradient must match FD of the same
/// dense observation NLL. This exercises the `block_sigma` SAEM path, which
/// deliberately routes through full FD because the analytic scalar-RUV score
/// terms do not apply to off-diagonal R blocks.
#[test]
fn obs_nll_subject_grad_block_sigma_cross_endpoint_matches_fd() {
    use crate::parser::model_parser::parse_model_string;
    use crate::types::{DoseEvent, Population};

    let model = parse_model_string(
        r"
[parameters]
  theta TVCL(1.0, 0.1, 10.0)
  theta TVV(10.0, 1.0, 100.0)
  omega ETA_CL ~ 0.04
  block_sigma (PROP_ERR_UNBOUND, PROP_ERR_TOTAL) = [
0.04,
0.01, 0.09
  ]

[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV

[structural_model]
  ode(states=[central])

[odes]
  d/dt(central) = -CL/V * central

[scaling]
  y[CMT=1] = 2.0 * central / V
  y[CMT=2] = central / V

[error_model]
  CMT=1: DV ~ proportional(PROP_ERR_TOTAL)
  CMT=2: DV ~ proportional(PROP_ERR_UNBOUND)
",
    )
    .expect("cross-endpoint block_sigma ODE model parses");

    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 1.0, 2.0, 2.0],
        observations: vec![17.0, 8.0, 15.0, 7.0],
        obs_cmts: vec![1, 2, 1, 2],
        cens: vec![0; 4],
        ..Default::default()
    };
    let population = Population {
        subjects: vec![subject.clone()],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };

    let theta = vec![1.0f64, 10.0];
    let sigma_values = vec![0.20f64, 0.30];
    let etas: Vec<Vec<f64>> = vec![vec![0.05]];
    let n_theta = 2;
    let n_sigma = 2;
    let n = n_theta + n_sigma;

    let f0 = obs_nll_sum(&model, &population, &theta, &sigma_values, &etas, &[]);
    let h = 1e-6;
    let mut ref_grad = vec![0.0f64; n];
    for i in 0..n_theta {
        let mut tp = theta.clone();
        tp[i] += h;
        let fp = obs_nll_sum(&model, &population, &tp, &sigma_values, &etas, &[]);
        ref_grad[i] = theta[i] * (fp - f0) / h;
    }
    for k in 0..n_sigma {
        let mut sp = sigma_values.clone();
        sp[k] += h;
        let fp = obs_nll_sum(&model, &population, &theta, &sp, &etas, &[]);
        ref_grad[n_theta + k] = sigma_values[k] * (fp - f0) / h;
    }

    let mask = vec![true; n_theta];
    let lo = vec![-1e30f64; n];
    let hi = vec![1e30f64; n];
    let mut scratch = EventPkParams::default();
    let (nll, grad) = obs_nll_subject_grad(
        &model,
        &subject,
        &theta,
        &sigma_values,
        &etas[0],
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut scratch,
    );

    assert!((nll - f0).abs() < 1e-8, "nll mismatch: {nll} vs {f0}");
    for j in 0..n {
        let rel = if ref_grad[j].abs() > 1e-8 {
            (grad[j] - ref_grad[j]).abs() / ref_grad[j].abs()
        } else {
            (grad[j] - ref_grad[j]).abs()
        };
        assert!(
            rel < 1e-4,
            "block_sigma grad[{j}]: fd-path={:.6e}, ref={:.6e}, rel={:.2e}",
            grad[j],
            ref_grad[j],
            rel
        );
    }
}

// ── #484/#1029: the residual magnitude reaches the SAEM M-step ──────────
//
// `obs_nll_sum` routes through `likelihood::obs_nll_subject_into`, the same
// magnitude-aware data term FOCE/FOCEI score. So asserting the M-step's own
// `nll` against it *is* the cross-estimator likelihood-agreement check, and
// FD of it pins the θ/σ score terms — including the magnitude's direct-θ
// channel, which the prediction chain rule alone would drop.

/// Shared body: analytic M-step `(nll, grad)` for `model` vs `obs_nll_sum`
/// and its forward difference, in the same log-packed space SAEM optimises.
/// The θ block of a θ-dependent residual magnitude is the exact data score's: with it on,
/// the M-step gradient differs in the bits from the per-θ difference quotient the test
/// switch forces, and agrees with it to the quotient's accuracy. (The FD comparison in
/// [`check_saem_mstep_matches_fd`] passes on either branch; this pins which one ran.)
fn assert_magnitude_takes_the_exact_score(model: &CompiledModel, theta: &[f64], sigma: &[f64]) {
    let subject = Subject {
        id: "1".into(),
        doses: vec![crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 4.0, 8.0],
        observations: vec![8.0, 6.0, 4.0],
        obs_cmts: vec![1; 3],
        cens: vec![0; 3],
        covariates: [("WPSE".to_string(), 0.5)].into_iter().collect(),
        obs_covariates: vec![
            [("WPSE".to_string(), 0.5)].into_iter().collect(),
            [("WPSE".to_string(), 0.75)].into_iter().collect(),
            [("WPSE".to_string(), 1.0)].into_iter().collect(),
        ],
        ..Default::default()
    };
    let (n_theta, n_sigma) = (theta.len(), sigma.len());
    let n = n_theta + n_sigma;
    let (mask, lo, hi) = (vec![true; n_theta], vec![-1e30; n], vec![1e30; n]);
    let mut scratch = EventPkParams::default();
    let mut run = |force: bool| {
        DATA_SCORE_FD_FORCE.with(|c| c.set(force));
        let r = obs_nll_subject_grad(
            model,
            &subject,
            theta,
            sigma,
            &[0.05],
            &mask,
            &lo,
            &hi,
            n_theta,
            n_sigma,
            &mut scratch,
        );
        DATA_SCORE_FD_FORCE.with(|c| c.set(false));
        r
    };
    let (nll_e, g_e) = run(false);
    let (nll_f, g_f) = run(true);
    // A failed plan (#2786) takes the same per-θ quotient as the switch.
    use crate::parser::model_parser::rhs_regcode::kernel_jit::FORCE_PLAN_FAIL;
    FORCE_PLAN_FAIL.set(true);
    let (nll_p, g_p) = run(false);
    FORCE_PLAN_FAIL.set(false);
    assert_eq!(nll_e.to_bits(), nll_p.to_bits());
    assert_eq!(g_f, g_p, "a failed plan takes the forced quotient");
    assert_eq!(nll_e.to_bits(), nll_f.to_bits());
    assert!(
        (0..n_theta).any(|i| g_e[i].to_bits() != g_f[i].to_bits()),
        "the exact θ branch did not run"
    );
    let scale = g_f.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
    for i in 0..n {
        // Measured below 1e-5 of the row: the quotient's forward-step truncation.
        assert!((g_e[i] - g_f[i]).abs() < 1e-4 * scale, "[{i}] {} vs {}", g_e[i], g_f[i]);
    }
}

fn check_saem_mstep_matches_fd(model: &CompiledModel, theta: &[f64], sigma_values: &[f64]) {
    use crate::types::{DoseEvent, Population};

    let make_subj = |id: &str, wpse: f64, scale: f64| Subject {
        id: id.into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 4.0, 8.0],
        observations: vec![8.0 * scale, 6.0 * scale, 4.0 * scale],
        obs_cmts: vec![1; 3],
        cens: vec![0; 3],
        // WPSE varies within the subject: a per-record snapshot, so a
        // magnitude frozen at the subject's first value would be caught.
        covariates: [("WPSE".to_string(), wpse)].into_iter().collect(),
        obs_covariates: vec![
            [("WPSE".to_string(), wpse)].into_iter().collect(),
            [("WPSE".to_string(), wpse * 1.5)].into_iter().collect(),
            [("WPSE".to_string(), wpse * 2.0)].into_iter().collect(),
        ],
        ..Default::default()
    };
    let population = Population {
        subjects: vec![make_subj("1", 0.5, 1.0), make_subj("2", 0.8, 1.1)],
        covariate_names: vec!["WPSE".to_string()],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };

    let etas: Vec<Vec<f64>> = vec![vec![0.0], vec![0.05]];
    let n_theta = theta.len();
    let n_sigma = sigma_values.len();
    let n = n_theta + n_sigma;

    let f0 = obs_nll_sum(model, &population, theta, sigma_values, &etas, &[]);
    let h = 1e-6;
    let mut ref_grad = vec![0.0f64; n];
    for i in 0..n_theta {
        let mut tp = theta.to_vec();
        tp[i] += h;
        ref_grad[i] =
            theta[i] * (obs_nll_sum(model, &population, &tp, sigma_values, &etas, &[]) - f0) / h;
    }
    for k in 0..n_sigma {
        let mut sp = sigma_values.to_vec();
        sp[k] += h;
        ref_grad[n_theta + k] =
            sigma_values[k] * (obs_nll_sum(model, &population, theta, &sp, &etas, &[]) - f0) / h;
    }

    // Plans working, then every plan failing (#2786): the M-step score's per-θ fallback
    // must meet the same reference.
    use crate::parser::model_parser::rhs_regcode::kernel_jit::FORCE_PLAN_FAIL;
    for fail in [false, true] {
        FORCE_PLAN_FAIL.set(fail);
        check_saem_mstep_score(model, &population, theta, sigma_values, &etas, f0, &ref_grad);
        FORCE_PLAN_FAIL.set(false);
    }
}

/// [`check_saem_mstep_matches_fd`]'s comparison of the M-step `(nll, grad)` against `f0` and
/// its forward difference `ref_grad`.
fn check_saem_mstep_score(
    model: &CompiledModel, population: &crate::types::Population, theta: &[f64],
    sigma_values: &[f64], etas: &[Vec<f64>], f0: f64, ref_grad: &[f64],
) {
    let (n_theta, n_sigma) = (theta.len(), sigma_values.len());
    let n = n_theta + n_sigma;
    let mask = vec![true; n_theta];
    let lo = vec![-1e30f64; n];
    let hi = vec![1e30f64; n];
    let mut total_nll = 0.0f64;
    let mut total_grad = vec![0.0f64; n];
    let mut scratch = EventPkParams::default();
    for (i, subject) in population.subjects.iter().enumerate() {
        let (nll_i, grad_i) = obs_nll_subject_grad(
            model,
            subject,
            theta,
            sigma_values,
            &etas[i],
            &mask,
            &lo,
            &hi,
            n_theta,
            n_sigma,
            &mut scratch,
        );
        total_nll += nll_i;
        for (g, gi) in total_grad.iter_mut().zip(grad_i.iter()) {
            *g += gi;
        }
    }

    assert!(
        (total_nll - f0).abs() < 1e-8,
        "M-step NLL disagrees with the shared magnitude-aware data term: \
         {total_nll} vs {f0}"
    );
    for j in 0..n {
        let rel = if ref_grad[j].abs() > 1e-8 {
            (total_grad[j] - ref_grad[j]).abs() / ref_grad[j].abs()
        } else {
            (total_grad[j] - ref_grad[j]).abs()
        };
        assert!(
            rel < 1e-3,
            "weighted M-step grad[{j}]: analytic={:.6e}, fd={:.6e}, rel={:.2e}",
            total_grad[j],
            ref_grad[j],
            rel
        );
    }
}

/// `weight = <covariate>` (#1029): θ-free, so the analytic prediction chain
/// rule stays exact once V / ∂V∂f / ∂V∂logσ take their `_scaled` forms.
#[test]
fn obs_nll_subject_grad_weighted_error_matches_fd() {
    let model = crate::parser::model_parser::parse_model_string(crate::test_models::ONE_CPT_IV_14)
        .expect("weighted model parses");
    assert!(model.has_custom_ruv_magnitude());
    assert!(
        !model.has_theta_dependent_ruv_magnitude(),
        "a covariate weight must not be flagged θ-dependent"
    );
    check_saem_mstep_matches_fd(&model, &[1.0, 10.0], &[0.10, 0.50]);
}

/// θ-*dependent* magnitude (#484): θ now moves the residual variance
/// directly as well as through the prediction. The M-step θ gradient must
/// carry both channels — the analytic `∂nll/∂f · ∂f/∂θ` chain alone fails
/// this test.
#[test]
fn obs_nll_subject_grad_theta_dependent_magnitude_matches_fd() {
    let model = crate::parser::model_parser::parse_model_string(
        r"
[parameters]
  theta TVCL(1.0, 0.1, 10.0)
  theta TVV(10.0, 1.0, 100.0)
  theta RUV_W(0.30, 0.01, 5.0)
  omega ETA_CL ~ 0.04
  sigma PROP_ERR ~ 0.10 (sd)
  sigma ADD_ERR  ~ 0.50 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ combined(PROP_ERR, ADD_ERR * (1.0 + RUV_W * WPSE))
[covariates]
  WPSE continuous
",
    )
    .expect("theta-dependent magnitude model parses");
    assert!(model.has_theta_dependent_ruv_magnitude());
    check_saem_mstep_matches_fd(&model, &[1.0, 10.0, 0.30], &[0.10, 0.50]);
    assert_magnitude_takes_the_exact_score(&model, &[1.0, 10.0, 0.30], &[0.10, 0.50]);
}

/// #1182: the `power(σ, P)` exponent is a θ that moves the residual variance
/// directly; the M-step θ gradient differences the whole magnitude-aware
/// data term, and the σ gradient reads `dvar_dlogsigma_scaled`'s exponent arm.
#[test]
fn obs_nll_subject_grad_power_exponent_matches_fd() {
    let model = crate::parser::model_parser::parse_model_string(
        r"
[parameters]
  theta TVCL(1.0, 0.1, 10.0)
  theta TVV(10.0, 1.0, 100.0)
  theta RUV_POW(1.3, 0.01, 10.0)
  omega ETA_CL ~ 0.04
  sigma PROP_ERR ~ 0.10 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ power(PROP_ERR, RUV_POW)
[covariates]
  WPSE continuous
",
    )
    .expect("power model parses");
    assert!(model.has_ruv_exponent());
    check_saem_mstep_matches_fd(&model, &[1.0, 10.0, 1.3], &[0.10]);
    assert_magnitude_takes_the_exact_score(&model, &[1.0, 10.0, 1.3], &[0.10]);
}

// ── #1458: the expected (Fisher) information of the frozen-η M-step ────────
//
// `obs_nll_subject_grad_fisher` returns `E[∂²(−log L)/∂x_a∂x_b]` for the
// Gaussian observation model at fixed η. That expectation is over the data, so
// it is *not* the observed Hessian of any one dataset — which is exactly what
// makes a naive "compare it to a finite-difference Hessian" check wrong, and
// what the fixture below is built to fix.
//
// Writing the observed Hessian out (r = y − f, V the residual variance):
//
//   ∂²nll/∂a∂b = ½[ V_ab/V − V_aV_b/V² + 2 f_a f_b/V − r²(V_ab/V² − 2V_aV_b/V³)
//                   − 2r f_ab/V + 2r f_a V_b/V² + 2r f_b V_a/V² ]
//
// and the terms that separate it from the information are the ones carrying a
// bare `r` (they vanish under `E[r] = 0`) and the ones carrying `r²` (they need
// `E[r²] = V`). So a dataset in which **every observation time appears twice,
// with residuals `+√V` and `−√V`**, makes the two coincide *exactly*, not in
// expectation: the `r`-linear terms cancel between the twins and each twin
// contributes `r² = V`. A central finite difference of the real objective is
// then an oracle for the information, computed outside the routine under test.

/// Build a subject whose observations are paired `f ± √V` at every time, so the
/// observed Hessian of `obs_nll_sum` equals the expected information exactly.
/// Returns the subject.
fn paired_residual_subject(
    model: &CompiledModel, id: &str, doses: Vec<DoseEvent>, times: &[f64], theta: &[f64],
    sigma_values: &[f64], eta: &[f64],
) -> Subject {
    use crate::types::Subject;
    // First pass: predictions at the *paired* times, with placeholder DVs.
    let mut obs_times = Vec::new();
    for &t in times {
        obs_times.push(t);
        obs_times.push(t);
    }
    let n = obs_times.len();
    let mut subject = Subject {
        id: id.into(),
        doses,
        obs_times: obs_times.clone(),
        observations: vec![0.0; n],
        obs_cmts: vec![1; n],
        cens: vec![0; n],
        ..Default::default()
    };
    let mut scratch = EventPkParams::default();
    let preds =
        crate::pk::compute_predictions_with_tv_into(model, &subject, theta, eta, &mut scratch);
    let keys: Vec<usize> = model.error_spec.obs_keys(&subject).to_vec();
    for j in 0..n {
        let f = preds[j];
        let v = model.residual_variance_at_scaled(keys[j], f, sigma_values, None);
        let s = if j % 2 == 0 { 1.0 } else { -1.0 };
        subject.observations[j] = f + s * v.sqrt();
    }
    subject
}

/// Central-difference Hessian of `obs_nll_sum` in the packed
/// `[log θ | log σ]` space, row-major `n × n`.
fn fd_packed_hessian(
    model: &CompiledModel, population: &Population, theta: &[f64], sigma_values: &[f64],
    etas: &[Vec<f64>], h: f64,
) -> Vec<f64> {
    let n_theta = theta.len();
    let n_sigma = sigma_values.len();
    let n = n_theta + n_sigma;
    let mut x: Vec<f64> = theta.iter().map(|v| v.ln()).collect();
    x.extend(sigma_values.iter().map(|v| v.ln()));
    let at = |x: &[f64]| -> f64 {
        let th: Vec<f64> = x[..n_theta].iter().map(|v| v.exp()).collect();
        let sg: Vec<f64> = x[n_theta..].iter().map(|v| v.exp()).collect();
        obs_nll_sum(model, population, &th, &sg, etas, &[])
    };
    let mut out = vec![0.0f64; n * n];
    for a in 0..n {
        for b in a..n {
            let mut xpp = x.clone();
            xpp[a] += h;
            xpp[b] += h;
            let mut xpm = x.clone();
            xpm[a] += h;
            xpm[b] -= h;
            let mut xmp = x.clone();
            xmp[a] -= h;
            xmp[b] += h;
            let mut xmm = x.clone();
            xmm[a] -= h;
            xmm[b] -= h;
            let v = (at(&xpp) - at(&xpm) - at(&xmp) + at(&xmm)) / (4.0 * h * h);
            out[a * n + b] = v;
            out[b * n + a] = v;
        }
    }
    out
}

fn combined_error_two_cpt_model() -> CompiledModel {
    crate::parser::model_parser::parse_model_string(
        r"
[parameters]
  theta TVCL(1.4, 0.1, 10.0)
  theta TVV(11.0, 1.0, 100.0)
  theta TVQ(2.1, 0.1, 50.0)
  theta TVV2(23.0, 1.0, 300.0)
  omega ETA_CL ~ 0.06
  sigma PROP_ERR ~ 0.15 (sd)
  sigma ADD_ERR  ~ 0.40 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  Q  = TVQ
  V2 = TVV2
[structural_model]
  pk two_cpt_iv(cl=CL, v1=V, q=Q, v2=V2)
[error_model]
  DV ~ combined(PROP_ERR, ADD_ERR)
",
    )
    .expect("fixture model parses")
}

/// The information must equal the observed Hessian on the paired-residual
/// fixture, block for block — including the θσ cross block, which a `∂f∂f/V`
/// implementation that forgot the variance channel would get wrong.
///
/// The realised worst relative disagreement on this fixture is **2.1e-5**,
/// dominated by the forward finite difference the θ derivatives are built from
/// (`h = 1e-5·(1+|θ|)`); the reference's own central second difference is two
/// orders tighter. The bound below is 10× that, measured rather than argued.
#[test]
fn fisher_information_matches_the_observed_hessian_on_paired_residuals() {
    use crate::types::{DoseEvent, Population};
    let model = combined_error_two_cpt_model();
    let theta = vec![1.4f64, 11.0, 2.1, 23.0];
    let sigma_values = vec![0.15f64, 0.40];
    let n_theta = theta.len();
    let n_sigma = sigma_values.len();
    let n = n_theta + n_sigma;

    let times = [0.5f64, 2.0, 6.0, 12.0, 24.0];
    let etas = vec![vec![0.0f64], vec![0.12], vec![-0.08]];
    let subjects: Vec<Subject> = etas
        .iter()
        .enumerate()
        .map(|(i, eta)| {
            paired_residual_subject(
                &model,
                &format!("{}", i + 1),
                vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                &times,
                &theta,
                &sigma_values,
                eta,
            )
        })
        .collect();
    let population = Population {
        subjects,
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };

    let mask = vec![true; n_theta];
    let lo = vec![-1e30f64; n];
    let hi = vec![1e30f64; n];
    let mut scratch = EventPkParams::default();
    let mut info = vec![0.0f64; n * n];
    for (i, subject) in population.subjects.iter().enumerate() {
        let (_, _, fi) = obs_nll_subject_grad_fisher(
            &model,
            subject,
            &theta,
            &sigma_values,
            &etas[i],
            &mask,
            &lo,
            &hi,
            n_theta,
            n_sigma,
            &mut scratch,
        );
        let fi = fi.expect("this fixture is inside the Gaussian scope");
        for (a, v) in fi.iter().enumerate() {
            info[a] += v;
        }
    }

    let href = fd_packed_hessian(&model, &population, &theta, &sigma_values, &etas, 1e-4);

    // Non-degeneracy first: an all-zero information would pass any tolerance
    // against an all-zero Hessian, and a fixture whose cross block is dead
    // cannot see a missing variance channel.
    let scale = href.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(scale > 1.0, "reference Hessian is degenerate: max {scale:.3e}");
    for a in 0..n {
        assert!(
            info[a * n + a].abs() > 1e-6 * scale,
            "coordinate {a} carries no information on this fixture — the check cannot see it"
        );
    }
    // The θσ cross block must be live, or the `½ V_a V_b / V²` term is untested.
    let cross = (0..n_theta)
        .flat_map(|a| (n_theta..n).map(move |b| (a, b)))
        .fold(0.0f64, |m, (a, b)| m.max(info[a * n + b].abs()));
    assert!(
        cross > 1e-3 * scale,
        "theta-sigma cross block is dead ({cross:.3e}) — use a combined error model"
    );

    let mut worst = 0.0f64;
    let mut worst_at = (0usize, 0usize);
    for a in 0..n {
        for b in 0..n {
            let got = info[a * n + b];
            let want = href[a * n + b];
            // `f64::max` would swallow a NaN and leave `worst` at whatever the
            // finite entries produced, so reject non-finite entries outright.
            assert!(
                got.is_finite() && want.is_finite(),
                "non-finite entry at ({a},{b}): info={got}, ref={want}"
            );
            let rel = (got - want).abs() / want.abs().max(1e-3 * scale);
            if rel > worst {
                worst = rel;
                worst_at = (a, b);
            }
        }
    }
    assert!(
        worst < 2.1e-4,
        "expected information disagrees with the paired-residual observed Hessian: \
         worst relative {worst:.3e} at {worst_at:?} (info {:.6e} vs ref {:.6e})",
        info[worst_at.0 * n + worst_at.1],
        href[worst_at.0 * n + worst_at.1]
    );
}

/// The information is symmetric and positive semi-definite by construction —
/// which is the property that makes it usable as Newton curvature where the
/// observed Hessian is not.
#[test]
fn fisher_information_is_symmetric_and_psd() {
    use crate::types::{DoseEvent, Population};
    let model = combined_error_two_cpt_model();
    let theta = vec![1.4f64, 11.0, 2.1, 23.0];
    let sigma_values = vec![0.15f64, 0.40];
    let n_theta = theta.len();
    let n_sigma = sigma_values.len();
    let n = n_theta + n_sigma;
    let eta = vec![0.2f64];
    let subject = paired_residual_subject(
        &model,
        "1",
        vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        &[0.5, 2.0, 6.0, 12.0, 24.0],
        &theta,
        &sigma_values,
        &eta,
    );
    let _ = Population {
        subjects: vec![subject.clone()],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let mask = vec![true; n_theta];
    let lo = vec![-1e30f64; n];
    let hi = vec![1e30f64; n];
    let mut scratch = EventPkParams::default();
    let (_, _, fi) = obs_nll_subject_grad_fisher(
        &model,
        &subject,
        &theta,
        &sigma_values,
        &eta,
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut scratch,
    );
    let fi = fi.expect("in scope");
    for a in 0..n {
        for b in 0..n {
            assert_eq!(fi[a * n + b], fi[b * n + a], "information is not symmetric at ({a},{b})");
        }
    }
    let m = nalgebra::DMatrix::from_fn(n, n, |a, b| fi[a * n + b]);
    let eig = m.symmetric_eigenvalues();
    let min = eig.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let max = eig.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    assert!(max > 1.0, "degenerate fixture: largest eigenvalue {max:.3e}");
    assert!(
        min > -1e-8 * max,
        "information is not PSD: smallest eigenvalue {min:.3e} against largest {max:.3e}"
    );
}

/// A pinned coordinate keeps an all-zero row and column — the property the
/// caller's linear solve relies on to leave a FIXed or mu-referenced θ alone.
#[test]
fn fisher_information_zeroes_a_pinned_coordinate() {
    use crate::types::DoseEvent;
    let model = combined_error_two_cpt_model();
    let theta = vec![1.4f64, 11.0, 2.1, 23.0];
    let sigma_values = vec![0.15f64, 0.40];
    let n_theta = theta.len();
    let n_sigma = sigma_values.len();
    let n = n_theta + n_sigma;
    let eta = vec![0.0f64];
    let subject = paired_residual_subject(
        &model,
        "1",
        vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        &[0.5, 2.0, 6.0, 12.0],
        &theta,
        &sigma_values,
        &eta,
    );
    let mask = vec![true; n_theta];
    let mut lo = vec![-1e30f64; n];
    let mut hi = vec![1e30f64; n];
    // Pin TVQ (index 2) and ADD_ERR (index n_theta + 1).
    lo[2] = 0.0;
    hi[2] = 0.0;
    lo[n_theta + 1] = 0.0;
    hi[n_theta + 1] = 0.0;
    let mut scratch = EventPkParams::default();
    let (_, grad, fi) = obs_nll_subject_grad_fisher(
        &model,
        &subject,
        &theta,
        &sigma_values,
        &eta,
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut scratch,
    );
    let fi = fi.expect("in scope");
    for &p in &[2usize, n_theta + 1] {
        assert_eq!(grad[p], 0.0, "pinned coordinate {p} has a score");
        for b in 0..n {
            assert_eq!(fi[p * n + b], 0.0, "pinned row {p} column {b} is non-zero");
            assert_eq!(fi[b * n + p], 0.0, "pinned column {p} row {b} is non-zero");
        }
    }
    // The free coordinates still carry information — otherwise this test would
    // pass on an implementation that returned an all-zero matrix.
    assert!(
        fi[0] > 0.0 && fi[n_theta * n + n_theta] > 0.0,
        "free coordinates lost their information: {:.3e}, {:.3e}",
        fi[0],
        fi[n_theta * n + n_theta]
    );
}

/// Out of the Gaussian scope the *gradient* is still returned and still exact;
/// only the information is withheld, so the caller falls back loudly instead of
/// stepping on a formula that does not hold. A residual magnitude is the case
/// closest to in-scope — θ reaches `V` through a second channel — so it is the
/// one worth pinning.
#[test]
fn fisher_information_is_withheld_outside_the_gaussian_scope() {
    use crate::types::DoseEvent;
    // A magnitude that reads a θ (#3064): θ reaches `V` directly. (`ONE_CPT_IV_14` itself reads
    // only the covariate, which keeps the information: see the test below.)
    let src = crate::test_models::ONE_CPT_IV_14
        .replace("(1.0 + 0.5 * WPSE)", "(1.0 + TVV / 20.0 * WPSE)");
    let model =
        crate::parser::model_parser::parse_model_string(&src).expect("magnitude fixture parses");
    assert!(model.has_custom_ruv_magnitude() && model.has_theta_dependent_ruv_magnitude());
    let theta = vec![1.0f64, 10.0];
    let sigma_values = vec![0.10f64, 0.50];
    let n_theta = theta.len();
    let n_sigma = sigma_values.len();
    let n = n_theta + n_sigma;
    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 4.0, 8.0],
        observations: vec![8.0, 5.0, 3.0],
        obs_cmts: vec![1; 3],
        cens: vec![0; 3],
        covariates: [("WPSE".to_string(), 0.7)].into_iter().collect(),
        obs_covariates: vec![
            [("WPSE".to_string(), 0.7)].into_iter().collect(),
            [("WPSE".to_string(), 0.9)].into_iter().collect(),
            [("WPSE".to_string(), 1.3)].into_iter().collect(),
        ],
        ..Default::default()
    };
    let mask = vec![true; n_theta];
    let lo = vec![-1e30f64; n];
    let hi = vec![1e30f64; n];
    let mut scratch = EventPkParams::default();
    let (nll, grad, fi) = obs_nll_subject_grad_fisher(
        &model,
        &subject,
        &theta,
        &sigma_values,
        &subject_eta(),
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut scratch,
    );
    assert!(fi.is_none(), "a residual magnitude must withhold the information");
    assert!(nll.is_finite(), "the objective is still returned");
    let (nll_plain, grad_plain) = obs_nll_subject_grad(
        &model,
        &subject,
        &theta,
        &sigma_values,
        &subject_eta(),
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut scratch,
    );
    assert_eq!(nll, nll_plain);
    assert_eq!(grad, grad_plain, "the gradient must be the same one entry point");
}

fn subject_eta() -> Vec<f64> {
    vec![0.05]
}

/// Asking for the information must not change the gradient. `want_fisher` adds
/// a per-observation vector to the θ loop and re-associates its contraction, so
/// this is the check that the re-association stayed inside tolerance and that
/// the two entry points are one implementation.
#[test]
fn fisher_entry_point_returns_the_same_gradient() {
    use crate::types::DoseEvent;
    let model = combined_error_two_cpt_model();
    let theta = vec![1.4f64, 11.0, 2.1, 23.0];
    let sigma_values = vec![0.15f64, 0.40];
    let n_theta = theta.len();
    let n_sigma = sigma_values.len();
    let n = n_theta + n_sigma;
    let eta = vec![0.1f64];
    let subject = paired_residual_subject(
        &model,
        "1",
        vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        &[0.5, 2.0, 6.0, 12.0],
        &theta,
        &sigma_values,
        &eta,
    );
    let mask = vec![true; n_theta];
    let lo = vec![-1e30f64; n];
    let hi = vec![1e30f64; n];
    let mut scratch = EventPkParams::default();
    let (nll_a, grad_a, fi) = obs_nll_subject_grad_fisher(
        &model,
        &subject,
        &theta,
        &sigma_values,
        &eta,
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut scratch,
    );
    assert!(fi.is_some());
    let (nll_b, grad_b) = obs_nll_subject_grad(
        &model,
        &subject,
        &theta,
        &sigma_values,
        &eta,
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut scratch,
    );
    assert_eq!(nll_a, nll_b, "the objective must be bit-identical");
    let worst = grad_a.iter().zip(grad_b.iter()).fold(0.0f64, |m, (a, b)| {
        assert!(a.is_finite() && b.is_finite());
        m.max((a - b).abs() / b.abs().max(1e-8))
    });
    // Realised **3.553e-8** on this fixture. The σ half is bit-identical; the θ
    // half sums the same products in a different order (`Σ dl·(Δf/h)` against
    // `Σ (dl·Δf)/h`), and the forward difference `Δf` is already a cancelling
    // subtraction, so the two orders separate at that scale. The bound is 30×
    // the realised value — enough headroom for another fixture, far below any
    // gradient error that would matter.
    assert!(
        worst < 1e-6,
        "the two entry points disagree on the gradient: worst relative {worst:.3e}"
    );
}

/// #1081 review r1 #2: on the full-FD dense path a θ perturbation must rebuild `R`
/// at the perturbed θ, because a `correlation` line's ρ is a θ. Built at the base θ,
/// ∂NLL/∂ρ is exactly 0. ρ (θ index 2) packs linearly (negative lower bound).
#[test]
fn obs_nll_subject_grad_sees_a_correlation_rho() {
    use crate::types::{DoseEvent, Population};
    use std::collections::HashMap;
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(1.0, 0.01, 10.0)\n  theta TVV(10.0, 0.1, 100.0)\n  \
         theta RHO(0.4, -0.4, 0.95)\n  omega ETA_CL ~ 0.09\n  sigma PROP_ERR ~ 0.2 (sd)\n  \
         sigma ADD_ERR ~ 0.5 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
         V  = TVV\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  \
         DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation ar1(RHO) by ARM\n",
    )
    .expect("parses");
    let mut subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![0.5, 1.0, 2.0, 4.0, 8.0],
        observations: vec![10.5, 8.0, 9.1, 6.2, 3.0],
        obs_cmts: vec![1; 5],
        cens: vec![0; 5],
        obs_covariates: [1.0, 2.0, 1.0, 2.0, 1.0]
            .iter()
            .map(|a| HashMap::from([("ARM".to_string(), *a)]))
            .collect(),
        ..Default::default()
    };
    subject.obs_rgroup = crate::stats::residual_error::residual_groups(&model, &subject);
    let population = Population {
        subjects: vec![subject.clone()],
        covariate_names: vec!["ARM".into()],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let theta = vec![1.0f64, 10.0, 0.4];
    let sigma_values = vec![0.2f64, 0.5];
    let etas: Vec<Vec<f64>> = vec![vec![0.05]];
    let (n_theta, n_sigma) = (3, 2);
    let n = n_theta + n_sigma;
    let f0 = obs_nll_sum(&model, &population, &theta, &sigma_values, &etas, &[]);
    let h = 1e-6;
    let mut tp = theta.clone();
    tp[2] += h;
    let want = (obs_nll_sum(&model, &population, &tp, &sigma_values, &etas, &[]) - f0) / h;
    let mask = vec![true, true, false];
    let (lo, hi) = (vec![-1e30f64; n], vec![1e30f64; n]);
    let (_, grad) = obs_nll_subject_grad(
        &model,
        &subject,
        &theta,
        &sigma_values,
        &etas[0],
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut EventPkParams::default(),
    );
    assert!(want.is_finite() && grad[2].is_finite());
    assert!(want.abs() > 1e-2, "fixture: ρ moves the objective ({want})");
    assert!((grad[2] - want).abs() <= 1e-4 * want.abs(), "∂NLL/∂ρ: {} vs FD {want}", grad[2]);
}

/// A FREM model with a **free** covariate σ (`EPSCOV`) and a separate PK σ
/// (`ADD`), so each σ coordinate is live on exactly one kind of row: `ADD` on the
/// PK observations, `EPSCOV` on the covariate pseudo-observations. `iov` adds a
/// κ on CL for the IOV-path twin.
fn frem_free_cov_sigma_model(iov: bool) -> CompiledModel {
    let (kappa, kappa_term) =
        if iov { ("  kappa KAPPA_CL ~ 0.04\n", " + KAPPA_CL") } else { ("", "") };
    crate::parser::model_parser::parse_model_string(&format!(
        "[parameters]\n  theta TVCL(1.5, 0.1, 10.0)\n  theta TVV(20.0, 1.0, 100.0)\n  \
         theta TV_WT(70.0, 1.0, 200.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_WT_FREM ~ 100.0\n\
         {kappa}  sigma ADD ~ 0.5 (sd)\n  sigma EPSCOV ~ 2.0 (sd)\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL{kappa_term})\n  V  = TVV\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ additive(ADD)\n\
         [fit_options]\n  frem_predictions = TV_WT/ETA_WT_FREM:100\n  frem_sigma = EPSCOV\n"
    ))
    .expect("FREM fixture parses")
}

/// Prepend covariate pseudo-observations (`FREMTYPE = 100`) with the given DVs at
/// `TIME = 0` to `subject`, whose existing rows become PK rows (`FREMTYPE = 0`).
/// In front, as the datareader would order them: the observation times stay
/// sorted, so no predictor fast path has to tolerate a row going back in time.
fn with_frem_rows(mut subject: Subject, dvs: &[f64]) -> Subject {
    let n = dvs.len();
    let n_pk = subject.observations.len();
    subject.fremtype = vec![100u16; n];
    subject.fremtype.extend(std::iter::repeat_n(0u16, n_pk));
    subject.obs_times.splice(0..0, std::iter::repeat_n(0.0, n));
    subject.observations.splice(0..0, dvs.iter().copied());
    subject.obs_cmts.splice(0..0, std::iter::repeat_n(1usize, n));
    subject.cens.splice(0..0, std::iter::repeat_n(0, n));
    if !subject.occasions.is_empty() {
        let first = subject.occasions[0];
        subject.occasions.splice(0..0, std::iter::repeat_n(first, n));
    }
    assert!(
        subject.obs_raw_times.is_empty() && subject.obs_covariates.is_empty(),
        "with_frem_rows does not extend per-row raw times or covariates"
    );
    subject
}

/// Relative agreement of an analytic gradient with its FD reference, naming the
/// coordinate on failure. Non-finite entries fail outright. Returns the worst
/// relative error, so a caller can pin its realised margin.
fn assert_grad_close(grad: &[f64], want: &[f64], tol: f64, what: &str) -> f64 {
    let mut worst = 0.0f64;
    for (j, (&g, &w)) in grad.iter().zip(want).enumerate() {
        assert!(g.is_finite() && w.is_finite(), "{what} grad[{j}]: {g} vs {w}");
        let err = (g - w).abs() / w.abs().max(1e-8);
        assert!(err < tol, "{what} grad[{j}]: analytic={g:.6e}, fd={w:.6e}, rel={err:.2e}");
        worst = worst.max(err);
    }
    eprintln!("{what}: worst relative error {worst:.3e}");
    worst
}

/// #1421: on a FREM covariate row the σ score must be the derivative of the
/// objective that row actually contributes — `½·log σ_cov² + ½·r²/σ_cov²`, which
/// depends on `EPSCOV` alone. The error model knows nothing about FREMTYPE, so
/// asking it for that row's `∂V/∂log σ` charged the PK σ (`ADD`) a `2σ_ADD²`
/// loading against a variance of `σ_cov²`, and gave `EPSCOV` nothing.
///
/// The fixture keeps both halves of that mistake observable: the covariate
/// residuals are deliberately *not* `±σ_cov` (where `1/V − r²/V²` vanishes and
/// the spurious `ADD` term with it), and `EPSCOV` is free, with the covariate
/// rows its only source of score.
///
/// Mutation-checked, each half separately: deferring FREM rows to the error
/// model (the pre-#1421 code) fails `ADD` (`grad[3]` 4.244 against FD 4.651);
/// keeping the FREM arm but returning 0 for `EPSCOV` fails `grad[4]` (0
/// against −6.500). The IOV twin below dies on both the same way.
///
/// Realised worst relative error **1.388e-5** against the forward-difference
/// reference (`h = 1e-6`), so the `1e-4` bound has 7× headroom; the smaller of
/// the two mutations above lands at 8.8e-2, 880× past it.
#[test]
fn obs_nll_subject_grad_scores_frem_rows_against_the_covariate_sigma() {
    use crate::types::{DoseEvent, Population};
    let model = frem_free_cov_sigma_model(false);
    let fc = model.frem_config.as_ref().expect("fixture is FREM");
    assert_eq!(fc.covariate_sigma_index, 1, "EPSCOV is sigma slot 1");
    let theta = vec![1.5f64, 20.0, 70.0];
    let sigma_values = vec![0.5f64, 2.0];
    let pk = |id: &str, scale: f64| Subject {
        id: id.into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 4.0, 8.0],
        observations: vec![4.6 * scale, 3.5 * scale, 2.6 * scale],
        obs_cmts: vec![1; 3],
        cens: vec![0; 3],
        ..Default::default()
    };
    let population = Population {
        // Covariate residuals 5 and −3 (η_WT = 0 / 1) against σ_cov = 2.
        subjects: vec![
            with_frem_rows(pk("1", 1.0), &[75.0]),
            with_frem_rows(pk("2", 1.1), &[68.0]),
        ],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let etas: Vec<Vec<f64>> = vec![vec![0.0, 0.0], vec![0.05, 1.0]];
    let (n_theta, n_sigma) = (theta.len(), sigma_values.len());
    let n = n_theta + n_sigma;

    let f0 = obs_nll_sum(&model, &population, &theta, &sigma_values, &etas, &[]);
    let h = 1e-6;
    let mut want = vec![0.0f64; n];
    for i in 0..n_theta {
        let mut tp = theta.clone();
        tp[i] += h;
        want[i] =
            theta[i] * (obs_nll_sum(&model, &population, &tp, &sigma_values, &etas, &[]) - f0) / h;
    }
    for k in 0..n_sigma {
        let mut sp = sigma_values.clone();
        sp[k] += h;
        want[n_theta + k] =
            sigma_values[k] * (obs_nll_sum(&model, &population, &theta, &sp, &etas, &[]) - f0) / h;
    }
    // Non-degeneracy: EPSCOV must carry score, or a zero from the error model
    // would pass against a zero reference.
    assert!(
        want[n_theta + 1].abs() > 0.1,
        "EPSCOV carries no score on this fixture ({:.3e})",
        want[n_theta + 1]
    );

    let mask = vec![true; n_theta];
    let (lo, hi) = (vec![-1e30f64; n], vec![1e30f64; n]);
    let mut total_nll = 0.0f64;
    let mut grad = vec![0.0f64; n];
    let mut scratch = EventPkParams::default();
    for (i, subject) in population.subjects.iter().enumerate() {
        let (nll_i, g_i) = obs_nll_subject_grad(
            &model,
            subject,
            &theta,
            &sigma_values,
            &etas[i],
            &mask,
            &lo,
            &hi,
            n_theta,
            n_sigma,
            &mut scratch,
        );
        total_nll += nll_i;
        for (g, gi) in grad.iter_mut().zip(&g_i) {
            *g += gi;
        }
    }
    assert!((total_nll - f0).abs() < 1e-8, "{total_nll} vs {f0}");
    assert_grad_close(&grad, &want, 1e-4, "FREM M-step");
}

/// The IOV twin of the test above: `obs_nll_subject_grad_iov` assembles its σ
/// score in its own loop, so it gets its own FREM fixture. Realised worst
/// relative error **7.367e-6**, 14× inside the `1e-4` bound.
#[test]
fn obs_nll_subject_grad_iov_scores_frem_rows_against_the_covariate_sigma() {
    use crate::types::DoseEvent;
    let model = frem_free_cov_sigma_model(true);
    assert_eq!(model.n_kappa, 1, "fixture is IOV");
    let theta = vec![1.5f64, 20.0, 70.0];
    let sigma = vec![0.5f64, 2.0];
    let subject = with_frem_rows(
        Subject {
            id: "1".into(),
            doses: vec![
                DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
                DoseEvent::new(3.5, 100.0, 1, 0.0, false, 0.0),
            ],
            obs_times: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            observations: vec![4.6, 4.0, 3.5, 7.4, 6.3, 5.5],
            obs_cmts: vec![1; 6],
            cens: vec![0; 6],
            occasions: vec![1, 1, 1, 2, 2, 2],
            dose_occasions: vec![1, 2],
            ..Default::default()
        },
        &[75.0],
    );
    let eta = vec![0.1f64, 0.0];
    let kappas: Vec<Vec<f64>> = vec![vec![0.05], vec![-0.05]];
    let (n_theta, n_sigma) = (theta.len(), sigma.len());
    let n = n_theta + n_sigma;
    let mut scratch = EventPkParams::default();
    let (nll, grad) = obs_nll_subject_grad_iov(
        &model,
        &subject,
        &theta,
        &sigma,
        &eta,
        &kappas,
        &[true; 3],
        &vec![-1e30; n],
        &vec![1e30; n],
        n_theta,
        n_sigma,
        &mut scratch,
    );
    let mut at = |th: &[f64], sg: &[f64]| {
        obs_nll_subject_into_iov(&model, &subject, th, sg, &eta, &kappas, &mut scratch)
    };
    let f0 = at(&theta, &sigma);
    assert!((nll - f0).abs() < 1e-10, "nll mismatch: {nll} vs {f0}");
    let h = 1e-6;
    let mut want = vec![0.0f64; n];
    for i in 0..n_theta {
        let mut tp = theta.clone();
        tp[i] += h;
        want[i] = theta[i] * (at(&tp, &sigma) - f0) / h;
    }
    for k in 0..n_sigma {
        let mut sp = sigma.clone();
        sp[k] += h;
        want[n_theta + k] = sigma[k] * (at(&theta, &sp) - f0) / h;
    }
    assert!(
        want[n_theta + 1].abs() > 0.1,
        "EPSCOV carries no score on this fixture ({:.3e})",
        want[n_theta + 1]
    );
    assert_grad_close(&grad, &want, 1e-4, "FREM IOV M-step");
}

/// On the `FREM_VARIANCE_FLOOR` the covariate rows' variance stops depending on
/// `EPSCOV`, so the objective is flat in it there and its score must be exactly
/// zero — not `2σ_cov²·(1/V − r²/V²)`, which at `V = 1e-12` and `r = 5` is of
/// order `1e13`. Both sides of the floor in one test, so a helper stuck on
/// either branch fails it: `σ_cov = 1e-7` (`σ² = 1e-14`, floored) must score 0
/// against an FD reference that is exactly 0, and `σ_cov = 2e-6` (`σ² = 4e-12`,
/// live) must not. Mutation-checked: dropping the floor guard fails the floored
/// half (`a floored EPSCOV scored -2.500e13`) and nothing else.
#[test]
fn obs_nll_subject_grad_gives_a_floored_covariate_sigma_no_score() {
    use crate::types::{DoseEvent, Population};
    let model = frem_free_cov_sigma_model(false);
    let theta = vec![1.5f64, 20.0, 70.0];
    let subject = with_frem_rows(
        Subject {
            id: "1".into(),
            doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            obs_times: vec![1.0, 4.0, 8.0],
            observations: vec![4.6, 3.5, 2.6],
            obs_cmts: vec![1; 3],
            cens: vec![0; 3],
            ..Default::default()
        },
        &[75.0],
    );
    let population = Population {
        subjects: vec![subject.clone()],
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let etas = vec![vec![0.0f64, 0.0]];
    let (n_theta, n_sigma) = (theta.len(), 2usize);
    let n = n_theta + n_sigma;
    let epscov_score = |s_cov: f64| -> (f64, f64) {
        let sigma = [0.5f64, s_cov];
        let mut scratch = EventPkParams::default();
        let (_, grad) = obs_nll_subject_grad(
            &model,
            &subject,
            &theta,
            &sigma,
            &etas[0],
            &[true; 3],
            &vec![-1e30; n],
            &vec![1e30; n],
            n_theta,
            n_sigma,
            &mut scratch,
        );
        // A relative step, so the floored point's FD stays on the floor.
        let h = 1e-3 * s_cov;
        let nll = |sg: &[f64]| obs_nll_sum(&model, &population, &theta, sg, &etas, &[]);
        let fd = s_cov * (nll(&[0.5, s_cov + h]) - nll(&sigma)) / h;
        (grad[n_theta + 1], fd)
    };
    let (floored, fd_floored) = epscov_score(1e-7);
    assert_eq!(fd_floored, 0.0, "the objective is flat in EPSCOV on the floor");
    assert_eq!(floored, 0.0, "a floored EPSCOV scored {floored:.3e}");
    let (live, _) = epscov_score(2e-6);
    assert!(
        live.is_finite() && live.abs() > 1.0,
        "EPSCOV just above the floor carries no score ({live:.3e})"
    );
}

/// #1421 lifted FREM out of the expected-information scope gap. On a
/// paired-residual fixture — PK rows at `f ± √V`, covariate rows at
/// `θ_cov + η_cov ± σ_cov` — the observed Hessian of the M-step objective *is*
/// the expected information, so the closed form must reproduce it on FREM rows
/// too, `EPSCOV`'s diagonal and the `TV_WT` row included.
///
/// Realised worst relative disagreement **1.815e-5**, at `(TVV, TVV)` — the
/// forward-difference θ derivative, as on the PK-only fixture above; the bound
/// is the same 2.1e-4. Mutation-checked: re-adding the pre-#1421 `frem_ov`
/// gate withholds the information (this test alone dies), and dropping
/// `obs_dvar_dlogsigma`'s FREM arm leaves `EPSCOV`'s diagonal at 0 against 8.
#[test]
fn fisher_information_matches_the_observed_hessian_on_frem_rows() {
    use crate::types::{DoseEvent, Population};
    let model = frem_free_cov_sigma_model(false);
    let theta = vec![1.5f64, 20.0, 70.0];
    let sigma_values = vec![0.5f64, 2.0];
    let (n_theta, n_sigma) = (theta.len(), sigma_values.len());
    let n = n_theta + n_sigma;
    let etas = vec![vec![0.0f64, 0.0], vec![0.12, 3.0]];
    let subjects: Vec<Subject> = etas
        .iter()
        .enumerate()
        .map(|(i, eta)| {
            let s = paired_residual_subject(
                &model,
                &format!("{}", i + 1),
                vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                &[0.5, 2.0, 6.0, 12.0],
                &theta,
                &sigma_values,
                eta,
            );
            let f_cov = theta[2] + eta[1];
            with_frem_rows(s, &[f_cov + sigma_values[1], f_cov - sigma_values[1]])
        })
        .collect();
    let population = Population {
        subjects,
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let mask = vec![true; n_theta];
    let (lo, hi) = (vec![-1e30f64; n], vec![1e30f64; n]);
    let mut scratch = EventPkParams::default();
    let mut info = vec![0.0f64; n * n];
    for (i, subject) in population.subjects.iter().enumerate() {
        let (_, _, fi) = obs_nll_subject_grad_fisher(
            &model,
            subject,
            &theta,
            &sigma_values,
            &etas[i],
            &mask,
            &lo,
            &hi,
            n_theta,
            n_sigma,
            &mut scratch,
        );
        let fi = fi.expect("FREM is inside the Gaussian scope (#1421)");
        for (a, v) in fi.iter().enumerate() {
            info[a] += v;
        }
    }
    let href = fd_packed_hessian(&model, &population, &theta, &sigma_values, &etas, 1e-4);
    let scale = href.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    // Both coordinates only the covariate rows inform must be live.
    for a in [2, n_theta + 1] {
        assert!(
            href[a * n + a] > 1e-3 * scale,
            "coordinate {a} carries no information on this fixture"
        );
    }
    let mut worst = 0.0f64;
    let mut worst_at = (0usize, 0usize);
    for a in 0..n {
        for b in 0..n {
            let (got, want) = (info[a * n + b], href[a * n + b]);
            assert!(
                got.is_finite() && want.is_finite(),
                "non-finite entry at ({a},{b}): info={got}, ref={want}"
            );
            let rel = (got - want).abs() / want.abs().max(1e-3 * scale);
            if rel > worst {
                worst = rel;
                worst_at = (a, b);
            }
        }
    }
    assert!(
        worst < 2.1e-4,
        "expected information disagrees with the observed Hessian on FREM rows: \
         worst relative {worst:.3e} at {worst_at:?} (info {:.6e} vs ref {:.6e})",
        info[worst_at.0 * n + worst_at.1],
        href[worst_at.0 * n + worst_at.1]
    );
}

/// `warfarin_iov_bloq` with `V` written as `V = TVV_S / k` (#2187), `TVV_S` identity-packed
/// (bounded at `±100·TVV_S`). `iov` keeps the kappa and `iov_column`; `m3` keeps
/// `bloq_method = m3`. Cut to the first four subjects.
fn scaled_v_fixture(k: f64, iov: bool, m3: bool) -> (CompiledModel, Vec<Subject>) {
    let tvv = 10.0 * k;
    let src = include_str!("../../examples/warfarin_iov_bloq.ferx")
        .replace(
            "theta TVV(10.0, 0.1, 500.0)",
            &format!("theta TVV_S({tvv:e}, {:e}, {:e})", -100.0 * tvv, 100.0 * tvv),
        )
        .replace("V  = TVV  * exp(ETA_V)", &format!("V  = TVV_S / {k:e} * exp(ETA_V)"));
    let src = if iov {
        src
    } else {
        src.replace("  kappa KAPPA_CL ~ 0.01\n", "")
            .replace("exp(ETA_CL + KAPPA_CL)", "exp(ETA_CL)")
            .replace("  iov_column  = OCC\n", "")
    };
    let src = if m3 { src } else { src.replace("  bloq_method = m3\n", "") };
    assert_ne!(
        src,
        include_str!("../../examples/warfarin_iov_bloq.ferx"),
        "fixture: the rewrite applied"
    );
    let (model, pop, _) = crate::estimation::inner_optimizer::test_helpers::load_iov_fixture(
        &src,
        "data/warfarin_iov_bloq.csv",
        4,
    );
    assert_eq!(model.n_kappa > 0, iov, "fixture: IOV {iov}");
    assert_eq!(matches!(model.bloq_in_force(), BloqMethod::M3), m3, "fixture: M3 {m3}");
    assert!(src.contains("TVV_S /"), "fixture: V is rescaled");
    (model, pop.subjects)
}

/// #2187: the θ forward differences of the SAEM M-step (gradient and Fisher information)
/// and the VI ELBO gradient step a small θ relative to its declared magnitude
/// ([`theta_fd_step`]). `TVV_S` enters only through `V = TVV_S / k`, so `k·∂nll/∂TVV_S` at
/// `k = 1e-4` is the same number as `∂nll/∂TVV_S` at `k = 1`; at `k = 1` `|θ₀| = 10` and the
/// floor is 1, so that reference keeps the pre-#2187 step. Every route is asserted
/// separately — the Gaussian chain, the Fisher information's own difference, the M3 full
/// FD, and the IOV twins of the Gaussian and M3 paths — so reverting any one of the five
/// call sites to `h·(1 + |θ|)` (a 1e-5 absolute step, 1.0e-2 relative at θ = 1e-3) reddens
/// its own label. Bounds and measurements are below.
#[test]
fn fixed_eta_theta_steps_are_relative_on_a_small_theta() {
    let iv = 1; // TVV_S
    #[derive(Clone, Copy, Debug)]
    enum Route {
        Gaussian,
        Fisher,
        M3,
        IovGaussian,
        IovM3,
    }
    // Per-subject `k·∂nll/∂TVV_S`, plus for `Fisher` `k²·I[TVV_S, TVV_S]`.
    let run = |route: Route, k: f64| -> Vec<f64> {
        let (iov, m3) = match route {
            Route::Gaussian | Route::Fisher => (false, false),
            Route::M3 => (false, true),
            Route::IovGaussian => (true, false),
            Route::IovM3 => (true, true),
        };
        let (model, subjects) = scaled_v_fixture(k, iov, m3);
        let theta = model.default_params.theta.clone();
        let sigma = model.default_params.sigma.values.clone();
        let n_theta = theta.len();
        let n_sigma = sigma.len();
        let n = n_theta + n_sigma;
        // TVV_S identity-packed; the others log-packed (positive lower bounds).
        let mask: Vec<bool> = (0..n_theta).map(|i| i != iv).collect();
        let lo = vec![-1e30; n];
        let hi = vec![1e30; n];
        let mut scratch = EventPkParams::default();
        let mut out = Vec::new();
        for s in &subjects {
            let eta = vec![0.05; model.n_eta];
            let (g, fisher) = if iov {
                let kappas = vec![
                    vec![0.0; model.n_kappa];
                    crate::stats::likelihood::iov_occasion_groups(s).len()
                ];
                let (_, g) = obs_nll_subject_grad_iov(
                    &model,
                    s,
                    &theta,
                    &sigma,
                    &eta,
                    &kappas,
                    &mask,
                    &lo,
                    &hi,
                    n_theta,
                    n_sigma,
                    &mut scratch,
                );
                (g, None)
            } else {
                let (_, g, f) = obs_nll_subject_grad_fisher(
                    &model,
                    s,
                    &theta,
                    &sigma,
                    &eta,
                    &mask,
                    &lo,
                    &hi,
                    n_theta,
                    n_sigma,
                    &mut scratch,
                );
                (g, f)
            };
            match route {
                Route::Fisher => {
                    let f = fisher.expect("fixture: the information is in scope");
                    out.push(k * k * f[iv * n + iv]);
                }
                _ => out.push(k * g[iv]),
            }
        }
        out
    };
    // Worst relative error over the subjects (macOS arm64): Gaussian and IOV Gaussian 9.3e-6,
    // Fisher 1.5e-5, M3 and IOV M3 2.9e-4 — the M3 routes difference the whole censored NLL
    // forward, so their first-order error is larger. Under the pre-#2187 step: 1.0e-2,
    // 1.6e-2 and 3.2e-1. Each bound is ≥ 3× the fixed error and ≥ 100× below the old one.
    for (route, tol) in [
        (Route::Gaussian, 1e-4),
        (Route::Fisher, 1e-4),
        (Route::M3, 1e-3),
        (Route::IovGaussian, 1e-4),
        (Route::IovM3, 1e-3),
    ] {
        let reference = run(route, 1.0);
        let scaled = run(route, 1e-4);
        let mut worst = 0.0_f64;
        for (r, s) in reference.iter().zip(&scaled) {
            assert!(r.is_finite() && s.is_finite(), "{route:?}: {r} vs {s}");
            assert!(r.abs() > 1e-6, "fixture: {route:?} is live ({r})");
            let rel = (s - r).abs() / r.abs();
            assert!(rel.is_finite(), "{route:?}");
            worst = worst.max(rel);
        }
        eprintln!("MEASURE #2187 {route:?}: worst rel {worst:e}");
        assert!(worst < tol, "{route:?}: worst rel {worst:e} vs {tol:e}");
    }
}

/// #2187: [`fd_theta_step_floor`](crate::estimation::parameterization::fd_theta_step_floor)
/// is `|θ₀|` for `0 < |θ₀| < 1` whatever the packing, and 1 otherwise — including past the
/// declared θ vector — and [`theta_fd_step`] keeps `h·(1 + |θ|)` bit for bit on a floor of 1.
#[test]
fn the_natural_theta_step_floor_ignores_the_packing() {
    use crate::estimation::parameterization::{fd_theta_step_floor, fd_theta_step_floors};
    let (model, _) = scaled_v_fixture(1e-4, false, false);
    let declared = &model.default_params;
    // TVCL 0.2 (log-packed), TVV_S 1e-3 (identity-packed), TVKA 1.5.
    assert_eq!(fd_theta_step_floor(&model, 0), 0.2);
    assert_eq!(fd_theta_step_floor(&model, 1), declared.theta[1].abs());
    assert_eq!(fd_theta_step_floor(&model, 2), 1.0);
    assert_eq!(fd_theta_step_floor(&model, 99), 1.0);
    assert_eq!(
        fd_theta_step_floors(&model),
        (0..3).map(|i| fd_theta_step_floor(&model, i)).collect::<Vec<_>>()
    );
    assert_eq!(
        theta_fd_step(&model, 1e-5, &[0.2, 1e-3, 7.7], 2).to_bits(),
        (1e-5 * (1.0 + 7.7_f64)).to_bits()
    );
    assert_eq!(theta_fd_step(&model, 1e-5, &[0.2, 1e-3, 7.7], 1), 1e-5 * (1e-3 + 1e-3));
}

/// #2406: the forward-differenced σ score of the M3 path (`DATA_SCORE_FD_FORCE`), IOV and
/// non-IOV, against the exact data score, for a σ sd from 0.3 down to 0.003. The step is
/// `h·σ`, so the relative error does not grow as σ shrinks. Under the old `h·(1 + σ)` it was
/// about `1.5e-5/σ`: 5.0e-3 at 0.003, 1.5e-3 at 0.01.
#[test]
fn the_m3_sigma_forward_difference_is_relative_to_sigma() {
    assert_eq!(sigma_fd_step(1e-5, 0.003), 1e-5 * 0.003);
    assert_eq!(sigma_fd_step(1e-5, 0.0), 1e-5);
    for iov in [false, true] {
        let (model, subjects) = scaled_v_fixture(1.0, iov, true);
        let theta = model.default_params.theta.clone();
        let n_theta = theta.len();
        let mask: Vec<bool> = (0..n_theta).map(|i| i != 1).collect();
        let n = n_theta + 1;
        let (lo, hi) = (vec![-1e30; n], vec![1e30; n]);
        let mut scratch = EventPkParams::default();
        for sd in [0.3, 0.1, 0.03, 0.01, 0.003] {
            let sigma = vec![sd];
            let mut worst = 0.0f64;
            for s in &subjects {
                let eta = vec![0.05; model.n_eta];
                let mut score = |force: bool| -> f64 {
                    DATA_SCORE_FD_FORCE.with(|c| c.set(force));
                    let g = if iov {
                        let kappas = vec![
                            vec![0.0; model.n_kappa];
                            crate::stats::likelihood::iov_occasion_groups(s).len()
                        ];
                        obs_nll_subject_grad_iov(
                            &model,
                            s,
                            &theta,
                            &sigma,
                            &eta,
                            &kappas,
                            &mask,
                            &lo,
                            &hi,
                            n_theta,
                            1,
                            &mut scratch,
                        )
                        .1
                    } else {
                        obs_nll_subject_grad(
                            &model,
                            s,
                            &theta,
                            &sigma,
                            &eta,
                            &mask,
                            &lo,
                            &hi,
                            n_theta,
                            1,
                            &mut scratch,
                        )
                        .1
                    };
                    DATA_SCORE_FD_FORCE.with(|c| c.set(false));
                    g[n_theta]
                };
                let (exact, fd) = (score(false), score(true));
                assert!(exact.is_finite() && fd.is_finite(), "iov={iov} sd={sd}");
                assert!(exact.abs() > 1e-3, "fixture: the σ score is live ({exact})");
                let rel = (fd - exact).abs() / exact.abs();
                assert!(rel.is_finite());
                worst = worst.max(rel);
            }
            eprintln!("MEASURE #2406 iov={iov} sd={sd:e}: worst rel {worst:.2e}");
            // Measured 1.50e-5..2.01e-5 at every sd, both paths, on Linux x86_64 and macOS arm64
            // alike; the bound is 2× the worst. Reverting either path's step to `h·(1 + σ)`
            // fails it at sd = 0.3 (8.7e-5).
            assert!(worst < 4e-5, "iov={iov} sd={sd:e}: worst rel {worst:e}");
        }
    }
}

// ── #2440: LTBS + a θ-dependent residual magnitude, below a unit concentration ──

/// LTBS with a θ-dependent per-observation magnitude (`ruv_mult`, #484/#1029). The
/// θ gradient forward-differences `gaussian_obs_nll_scaled` against a base NLL the
/// gradient builds itself; the two must score the same prediction. Before #2440
/// `gaussian_obs_nll_scaled` floored the (log-scale, legitimately negative) prediction
/// at `MIN_VARIANCE` while the base did not, so the difference was the floor over
/// `h` — a θ gradient of ~1e6 against an FD value of order 1.
///
/// Returns `(max relative θ/σ gradient error, saw a negative log prediction)`.
fn ltbs_ruv_mult_grad_error(obs_times: &[f64]) -> (f64, bool) {
    let model = crate::parser::model_parser::parse_model_string(
        r"
[parameters]
  theta TVCL(1.0, 0.1, 10.0)
  theta TVV(10.0, 1.0, 100.0)
  theta RUV_W(0.30, 0.01, 5.0)
  omega ETA_CL ~ 0.04
  sigma ADD_LOG ~ 0.30 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ log_additive(ADD_LOG * (1.0 + RUV_W * WPSE))
[covariates]
  WPSE continuous
",
    )
    .expect("LTBS + theta-dependent magnitude model parses");
    assert!(model.log_transform, "fixture must be LTBS");
    assert!(model.has_theta_dependent_ruv_magnitude());

    let n = obs_times.len();
    let wpse: Vec<f64> = (0..n).map(|j| 0.5 + 0.1 * j as f64).collect();
    let subject = Subject {
        id: "ltbs".into(),
        doses: vec![crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: obs_times.to_vec(),
        observations: obs_times.iter().map(|&t| (10.0 * (-0.1 * t).exp()).ln() + 0.05).collect(),
        obs_cmts: vec![1; n],
        cens: vec![0; n],
        covariates: [("WPSE".to_string(), wpse[0])].into_iter().collect(),
        obs_covariates: wpse
            .iter()
            .map(|&w| [("WPSE".to_string(), w)].into_iter().collect())
            .collect(),
        ..Default::default()
    };
    let theta = [1.0, 10.0, 0.30];
    let sigma = [0.30];
    let eta = [0.0];
    let n_theta = theta.len();
    let n_sigma = sigma.len();
    let nn = n_theta + n_sigma;
    let mut scratch = EventPkParams::default();

    let preds =
        crate::pk::compute_predictions_with_tv_into(&model, &subject, &theta, &eta, &mut scratch);
    let saw_negative = preds.iter().any(|&f| f < 0.0);

    let nll_at = |th: &[f64], sg: &[f64], scratch: &mut EventPkParams| {
        crate::stats::likelihood::obs_nll_subject_into(
            &model,
            &subject,
            th,
            sg,
            crate::stats::residual_error::ResidualCov::block_sigma(&[]),
            &eta,
            scratch,
        )
    };
    let f0 = nll_at(&theta, &sigma, &mut scratch);
    // Central difference on the log scale: an oracle well inside the analytic chain's
    // own (forward-FD prediction) error, so the bound measures the gradient, not this.
    let h = 1e-5_f64;
    let mut fd = vec![0.0f64; nn];
    for i in 0..n_theta {
        let (mut tp, mut tm) = (theta.to_vec(), theta.to_vec());
        tp[i] *= h.exp();
        tm[i] *= (-h).exp();
        fd[i] = (nll_at(&tp, &sigma, &mut scratch) - nll_at(&tm, &sigma, &mut scratch)) / (2.0 * h);
    }
    for k in 0..n_sigma {
        let (mut sp, mut sm) = (sigma.to_vec(), sigma.to_vec());
        sp[k] *= h.exp();
        sm[k] *= (-h).exp();
        fd[n_theta + k] =
            (nll_at(&theta, &sp, &mut scratch) - nll_at(&theta, &sm, &mut scratch)) / (2.0 * h);
    }

    let (nll, grad) = obs_nll_subject_grad(
        &model,
        &subject,
        &theta,
        &sigma,
        &eta,
        &[true; 3],
        &[-1e30; 4],
        &[1e30; 4],
        n_theta,
        n_sigma,
        &mut scratch,
    );
    assert!((nll - f0).abs() < 1e-10, "gradient's NLL {nll} vs obs_nll_subject_into {f0}");
    let mut worst = 0.0f64;
    for j in 0..nn {
        assert!(grad[j].is_finite() && fd[j].is_finite(), "grad[{j}] not finite");
        let err = (grad[j] - fd[j]).abs() / fd[j].abs().max(1.0);
        assert!(err.is_finite(), "grad[{j}]: analytic {} fd {}", grad[j], fd[j]);
        worst = worst.max(err);
    }
    (worst, saw_negative)
}

/// #2440 negative arm: some log predictions below zero. Mutating either side of the
/// old floor back in alone — `f_raw.max(MIN_VARIANCE)` in `gaussian_obs_nll_scaled`,
/// or a prediction floor on the base NLL — puts the floor over `h` into the θ gradient
/// (~1e6 against FD ≈ 4.61, −2.38, 1.07) and reddens this. Realised worst relative error
/// on macOS arm64: 7.5e-4 (θ_CL; the analytic θ chain forward-differences the
/// prediction, the oracle is central), bound 3e-3 — four times that, nine orders of
/// magnitude below the floored gradient.
#[test]
fn obs_nll_subject_grad_ltbs_ruv_mult_matches_fd_below_unit_concentration() {
    let (worst, saw_negative) = ltbs_ruv_mult_grad_error(&[1.0, 4.0, 8.0, 30.0, 40.0, 50.0]);
    assert!(saw_negative, "fixture must reach a negative log prediction");
    assert!(worst < 3e-3, "LTBS ruv_mult gradient vs FD: worst rel err {worst:.3e}");
}

/// #2440 control arm: every log prediction positive, so the floor never bit. Pins
/// that the negative arm's fixture differs from this one only in where `log c` sits.
#[test]
fn obs_nll_subject_grad_ltbs_ruv_mult_matches_fd_above_unit_concentration() {
    let (worst, saw_negative) = ltbs_ruv_mult_grad_error(&[1.0, 4.0, 8.0, 12.0, 20.0]);
    assert!(!saw_negative, "control must keep every log prediction positive");
    // Realised 2.7e-4 on macOS arm64; same bound as the negative arm.
    assert!(worst < 3e-3, "LTBS ruv_mult gradient vs FD: worst rel err {worst:.3e}");
}

/// #2440 review: a finite base whose *forward-perturbed* prediction is NaN. At
/// `TVA = 1` the prediction carries `(1 − TVA)^0.5 = 0`; the forward θ step makes the
/// base negative and the perturbed prediction NaN (`pow` is the one DSL operator with
/// no domain guard — `sqrt`/`ln`/`/` clamp their argument). With a θ-dependent magnitude the
/// θ gradient differences `gaussian_obs_nll_scaled` (perturbed) against the finite base,
/// so before that helper mapped a NaN NLL to the sentinel, `grad[TVA]` came out NaN and
/// would poison SAEM/IMP/IMPMAP/VI. Now it is the full-FD path's `(1e20 − base)/δ`:
/// finite, and repelling (positive, pushing TVA back down).
#[test]
fn obs_nll_subject_grad_ruv_mult_survives_a_nan_forward_prediction() {
    let model = crate::parser::model_parser::parse_model_string(
        r"
[parameters]
  theta TVCL(1.0, 0.1, 10.0)
  theta TVV(10.0, 1.0, 100.0)
  theta TVA(1.0, 0.1, 2.0)
  theta RUV_W(0.30, 0.01, 5.0)
  omega ETA_CL ~ 0.04
  sigma ADD_ERR ~ 0.50 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL) * (1.0 + (1.0 - TVA)^0.5)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ additive(ADD_ERR * (1.0 + RUV_W * WPSE))
[covariates]
  WPSE continuous
",
    )
    .expect("pow fixture parses");
    assert!(model.has_theta_dependent_ruv_magnitude());

    let times = [1.0, 4.0, 8.0];
    let subject = Subject {
        id: "nan-fwd".into(),
        doses: vec![crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: times.to_vec(),
        observations: vec![8.0, 6.0, 4.0],
        obs_cmts: vec![1; 3],
        cens: vec![0; 3],
        covariates: [("WPSE".to_string(), 0.5)].into_iter().collect(),
        obs_covariates: (0..3)
            .map(|j| [("WPSE".to_string(), 0.5 + 0.1 * j as f64)].into_iter().collect())
            .collect(),
        ..Default::default()
    };
    let theta = [1.0, 10.0, 1.0, 0.30];
    let sigma = [0.50];
    let eta = [0.0];
    let mut scratch = EventPkParams::default();

    // Fixture premise: finite base, NaN forward-perturbed prediction on TVA.
    let base =
        crate::pk::compute_predictions_with_tv_into(&model, &subject, &theta, &eta, &mut scratch);
    assert!(base.iter().all(|f| f.is_finite()), "base must be finite: {base:?}");
    let mut tp = theta;
    tp[2] += theta_fd_step(&model, 1e-5, &theta, 2);
    let pert =
        crate::pk::compute_predictions_with_tv_into(&model, &subject, &tp, &eta, &mut scratch);
    assert!(
        pert.iter().any(|f| f.is_nan()),
        "forward TVA step must make a prediction NaN, or the fixture tests nothing: {pert:?}"
    );

    let mut run = |force: bool| {
        DATA_SCORE_FD_FORCE.with(|c| c.set(force));
        let r = obs_nll_subject_grad(
            &model,
            &subject,
            &theta,
            &sigma,
            &eta,
            &[true; 4],
            &[-1e30; 5],
            &[1e30; 5],
            4,
            1,
            &mut scratch,
        );
        DATA_SCORE_FD_FORCE.with(|c| c.set(false));
        r
    };
    // The exact data score takes no step into the NaN side: every entry finite, so nothing
    // downstream is poisoned. (At the domain edge `TVA = 1` the derivative of
    // `(1 − TVA)^0.5` does not exist; the dual `pow` reads it as zero there.)
    let (nll, grad) = run(false);
    assert!(nll.is_finite() && nll < 1e3, "base NLL must score normally: {nll}");
    for (j, g) in grad.iter().enumerate() {
        assert!(g.is_finite(), "exact path grad[{j}] is not finite: {grad:?}");
    }
    // The difference quotient — still the fallback on a decline — must repel there.
    let (nll, grad) = run(true);
    assert!(nll.is_finite() && nll < 1e3, "base NLL must score normally: {nll}");
    for (j, g) in grad.iter().enumerate() {
        assert!(!g.is_nan(), "grad[{j}] is NaN: {grad:?}");
    }
    assert!(
        grad[2] > 1e20,
        "grad[TVA] must be the repelling (1e20 − base)/δ of the full-FD path; got {}",
        grad[2]
    );
    // The other coordinates never see the NaN side and stay ordinary.
    for j in [0, 1, 3, 4] {
        assert!(grad[j].abs() < 1e6, "grad[{j}] = {} should be unaffected", grad[j]);
    }
}

/// The fixed-η data score is the analytic kernel's, taken exactly
/// (`fixed_eta_data_score`), wherever SAEM and VI used to difference the whole NLL.
///
/// - **Gaussian** (`warfarin`): the kernel's score agrees with the closed-form path — itself
///   exact (closed-form `∂nll/∂f`, the θ adjoint, analytic σ) — to rounding: an
///   exact-vs-exact oracle for the kernel route.
/// - **M3 censoring, a dense residual, IOV + M3**: the exact branch runs (it differs in the
///   bits from the whole-NLL forward difference forced by the test switch), and agrees
///   with that quotient to the quotient's own accuracy. The objective is unchanged.
#[test]
fn the_fixed_eta_data_score_is_exact() {
    use crate::sens::ode_provider::adjoint::fixed_eta_data_score;
    let root = env!("CARGO_MANIFEST_DIR");
    let load = |m: &str, d: &str| {
        crate::api::prepare_run(&format!("{root}/{m}"), Some(&format!("{root}/{d}"))).unwrap()
    };
    let packed = |model: &CompiledModel, theta: &[f64], sigma: &[f64], dt: &[f64], ds: &[f64]| {
        let mut g: Vec<f64> =
            (0..theta.len())
                .map(|i| {
                    if model.default_params.theta_lower[i] >= 0.0 {
                        theta[i] * dt[i]
                    } else {
                        dt[i]
                    }
                })
                .collect();
        g.extend((0..sigma.len()).map(|k| sigma[k] * ds[k]));
        g
    };
    // Gaussian: kernel score vs the closed-form path, exact against exact.
    let prep = load("examples/warfarin.ferx", "data/warfarin.csv");
    let model = &prep.parsed.model;
    let theta = model.default_params.theta.clone();
    let sigma = model.default_params.sigma.values.clone();
    let (n_theta, n_sigma) = (theta.len(), sigma.len());
    let mask: Vec<bool> = model.default_params.theta_lower.iter().map(|&l| l >= 0.0).collect();
    let (lo, hi) = (vec![-1e30; n_theta + n_sigma], vec![1e30; n_theta + n_sigma]);
    let mut scratch = EventPkParams::default();
    let mut worst_exact = 0.0f64;
    for s in prep.population.subjects.iter().take(4) {
        let eta = vec![0.05; model.n_eta];
        let (nll, g) = obs_nll_subject_grad(
            model,
            s,
            &theta,
            &sigma,
            &eta,
            &mask,
            &lo,
            &hi,
            n_theta,
            n_sigma,
            &mut scratch,
        );
        let (knll, dt, ds) = fixed_eta_data_score(model, s, &theta, &sigma, &eta).unwrap();
        let kg = packed(model, &theta, &sigma, &dt, &ds);
        let scale = g.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
        for (a, b) in kg.iter().zip(&g) {
            worst_exact = worst_exact.max((a - b).abs() / scale);
        }
        // The kernel drops the data term's constant; its value moves with the parameters
        // as the closed form's does, so only the gradient is compared.
        assert!(knll.is_finite() && nll.is_finite());
    }
    eprintln!("kernel data score vs the closed form: worst {worst_exact:.2e} of the row");
    // Measured 1.8e-16: rounding. 1e-10 bounds the summation-order spread; a dropped
    // censored-row weight or σ chain misses by O(1).
    assert!(worst_exact < 1e-10, "{worst_exact:.2e}");

    // M3, dense residual, IOV + M3: the exact branch against the forced quotient.
    let mut worst = 0.0f64;
    for (m, d) in [
        ("examples/warfarin_bloq.ferx", "data/warfarin_bloq.csv"),
        ("examples/correlated_residual_combined.ferx", "data/correlated_residual_combined.csv"),
        ("examples/warfarin_iov_bloq.ferx", "data/warfarin_iov_bloq.csv"),
    ] {
        let prep = load(m, d);
        let model = &prep.parsed.model;
        let theta = model.default_params.theta.clone();
        let sigma = model.default_params.sigma.values.clone();
        let (n_theta, n_sigma) = (theta.len(), sigma.len());
        let mask: Vec<bool> = model.default_params.theta_lower.iter().map(|&l| l >= 0.0).collect();
        let (lo, hi) = (vec![-1e30; n_theta + n_sigma], vec![1e30; n_theta + n_sigma]);
        for (i, s) in prep.population.subjects.iter().enumerate().take(3) {
            let eta = vec![0.05; model.n_eta];
            let run = |force: bool, scratch: &mut EventPkParams| {
                DATA_SCORE_FD_FORCE.with(|c| c.set(force));
                let r = if model.n_kappa > 0 {
                    let kappas = vec![
                        vec![0.03; model.n_kappa];
                        crate::stats::likelihood::iov_occasion_groups(s).len()
                    ];
                    obs_nll_subject_grad_iov(
                        model, s, &theta, &sigma, &eta, &kappas, &mask, &lo, &hi, n_theta, n_sigma,
                        scratch,
                    )
                } else {
                    obs_nll_subject_grad(
                        model, s, &theta, &sigma, &eta, &mask, &lo, &hi, n_theta, n_sigma, scratch,
                    )
                };
                DATA_SCORE_FD_FORCE.with(|c| c.set(false));
                r
            };
            let (nll_e, g_e) = run(false, &mut scratch);
            let (nll_f, g_f) = run(true, &mut scratch);
            let tag = format!("{m} subject {i}");
            assert_eq!(nll_e.to_bits(), nll_f.to_bits(), "{tag}: objective");
            assert!(
                g_e.iter().zip(&g_f).any(|(a, b)| a.to_bits() != b.to_bits()),
                "{tag}: the exact branch did not run"
            );
            let scale = g_f.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
            for (a, b) in g_e.iter().zip(&g_f) {
                assert!(a.is_finite() && b.is_finite(), "{tag}");
                worst = worst.max((a - b).abs() / scale);
            }
        }
    }
    eprintln!("exact data score vs the whole-NLL quotient: worst {worst:.2e} of the row");
    // Measured 3.3e-4: the forward quotient's own truncation at its `1e-5` step (the
    // `#2187` measure above sees 2.9e-4 on M3 for the same reason). 3× headroom.
    assert!(worst < 1e-3, "{worst:.2e}");
}

/// SAEM's fixed-η score is exact on a model with non-Gaussian endpoints: the Gaussian rows
/// by the kernel, the TTE / binary records by their own term's θ-dual. The oracle is a
/// Richardson-extrapolated central difference of the whole fixed-η NLL
/// (`obs_nll_subject_into`), far more accurate than the forward quotient the exact branch
/// replaces; the test switch pins that the exact branch, not the quotient, ran.
#[test]
#[cfg(feature = "survival")]
fn the_fixed_eta_score_is_exact_with_a_non_gaussian_term() {
    use crate::stats::likelihood::obs_nll_subject_into;
    use crate::types::ObsRecord;
    let root = env!("CARGO_MANIFEST_DIR");
    let mut cases: Vec<(String, CompiledModel, Subject)> = Vec::new();
    for (m, d) in [
        ("examples/pktte_joint.ferx", "data/pktte_joint.csv"),
        ("examples/tte_exponential.ferx", "data/tte_exponential.csv"),
    ] {
        let mut prep =
            crate::api::prepare_run(&format!("{root}/{m}"), Some(&format!("{root}/{d}"))).unwrap();
        if let Some(ode) = prep.parsed.model.ode_spec.as_mut() {
            ode.solver_opts.reltol = 1e-12;
            ode.solver_opts.abstol = 1e-14;
        }
        let s =
            prep.population.subjects.iter().find(|s| !s.obs_records.is_empty()).unwrap().clone();
        cases.push((m.into(), prep.parsed.model, s));
    }
    let binary = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TH0(-0.3, -10.0, 10.0)\n  theta THT(0.2, -10.0, 10.0)\n  \
         omega ETA_I ~ 0.3\n[binary_model]\n  cmt   = 3\n  \
         logit = TH0 + ETA_I + THT * TIME * exp(0.5 * ETA_I)\n",
    )
    .unwrap();
    let rows = [(0.0, 0), (1.0, 1), (2.0, 1), (4.0, 0), (6.0, 1)];
    cases.push((
        "binary".into(),
        binary,
        Subject {
            id: "1".into(),
            obs_records: rows
                .iter()
                .map(|&(time, state)| ObsRecord::DiscreteState {
                    time,
                    raw_time: time,
                    state,
                    cmt: 3,
                })
                .collect(),
            ..Default::default()
        },
    ));
    let mut worst = 0.0f64;
    for (tag, model, s) in &cases {
        let theta = model.default_params.theta.clone();
        let sigma = model.default_params.sigma.values.clone();
        let (n_theta, n_sigma) = (theta.len(), sigma.len());
        let mask: Vec<bool> = model.default_params.theta_lower.iter().map(|&l| l >= 0.0).collect();
        let (lo, hi) = (vec![-1e30; n_theta + n_sigma], vec![1e30; n_theta + n_sigma]);
        let eta = vec![0.05; model.n_eta];
        let mut scratch = EventPkParams::default();
        let run = |force: bool, scratch: &mut EventPkParams| {
            DATA_SCORE_FD_FORCE.with(|c| c.set(force));
            let r = obs_nll_subject_grad(
                model, s, &theta, &sigma, &eta, &mask, &lo, &hi, n_theta, n_sigma, scratch,
            );
            DATA_SCORE_FD_FORCE.with(|c| c.set(false));
            r
        };
        let (_, g) = run(false, &mut scratch);
        let (_, g_fd) = run(true, &mut scratch);
        assert!(
            g.iter().zip(&g_fd).any(|(a, b)| a.to_bits() != b.to_bits()),
            "{tag}: the exact branch did not run"
        );
        // Richardson in the raw parameter, then the packing's chain factor.
        let mut f = |th: &[f64], sg: &[f64]| {
            obs_nll_subject_into(model, s, th, sg, model.residual_cov_theta(th), &eta, &mut scratch)
        };
        let mut oracle = vec![0.0; n_theta + n_sigma];
        for i in 0..n_theta + n_sigma {
            let x0 = if i < n_theta { theta[i] } else { sigma[i - n_theta] };
            let mut d = |h: f64| {
                let (mut tp, mut tm, mut sp, mut sm) =
                    (theta.clone(), theta.clone(), sigma.clone(), sigma.clone());
                if i < n_theta {
                    tp[i] += h;
                    tm[i] -= h;
                } else {
                    sp[i - n_theta] += h;
                    sm[i - n_theta] -= h;
                }
                (f(&tp, &sp) - f(&tm, &sm)) / (2.0 * h)
            };
            let h = 1e-3 * (1.0 + x0.abs());
            let raw = (4.0 * d(h / 2.0) - d(h)) / 3.0;
            oracle[i] = if i >= n_theta || mask[i] { x0 * raw } else { raw };
        }
        let scale = oracle.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
        for (k, (a, b)) in g.iter().zip(&oracle).enumerate() {
            assert!(a.is_finite() && b.is_finite(), "{tag}[{k}]");
            let e = (a - b).abs() / scale;
            eprintln!("{tag}[{k}]: exact {a:.10e} richardson {b:.10e} ({e:.1e})");
            worst = worst.max(e);
        }
        // The hazard / logit θ must actually move the score, or the term was dropped.
        assert!(g.iter().any(|v| v.abs() > 1e-3), "{tag}: a zero score");
    }
    eprintln!("non-Gaussian fixed-η score vs Richardson: worst {worst:.2e}");
    assert!(worst < 1e-6, "{worst:.2e}");
}

/// #2468 review: the exact fixed-η θ score (`exact_theta_score`, the adjoint SAEM's M-step
/// and VI score θ by) against central differences of the `f64` production objective — the
/// predictor those estimators evaluate, not the recorder's own forward tangents — with the
/// exact path asserted to have served every case: an ODE subject, a closed-form transit
/// subject the predictor routes to its ODE twin, FREM covariate rows on the closed form
/// (whose prediction the adjoint overrides to `θ_cov + η_cov`), the same FREM rows under
/// IOV (the stacked `[η | κ_0 | κ_1 …]`), and an IOV subject whose stack (51) is wider than
/// the old widest η-dispatch bucket (48), which no recording needs now.
///
/// The ODE fixtures integrate at `1e-10`/`1e-12`, so the differences of the adaptive
/// solve resolve the score; the bound is relative to the largest component, so a θ whose
/// score is near zero is not held to a relative tolerance it cannot meet. Measured worst
/// 4.9e-10 of the largest component (transit twin, FREM, FREM + IOV; the ODE 2.0e-10, the
/// wide IOV stack 8.1e-12), so the `1e-6` bound has ~2000× headroom.
#[test]
fn the_exact_theta_score_is_the_central_difference_of_the_production_objective() {
    use crate::types::{DoseEvent, Population};
    let parse = |src: &str| {
        let mut m = crate::parser::model_parser::parse_model_string(src).expect("fixture parses");
        // The model's own integrator and a transit twin's alike.
        m.sync_ode_solver_opts(&crate::types::FitOptions {
            ode_reltol: 1e-10,
            ode_abstol: 1e-12,
            ..Default::default()
        });
        m
    };
    let ode = parse(
        "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(30.0, 1.0, 500.0)\n  \
         theta TVKA(1.2, 0.05, 20.0)\n  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.06\n  \
         sigma PROP_ERR ~ 0.1 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
         V = TVV * exp(ETA_V)\n  KA = TVKA\n[structural_model]\n  ode(states=[depot, central])\n\
         [odes]\n  d/dt(depot) = -KA * depot\n  d/dt(central) = KA * depot - (CL/V) * central\n\
         [scaling]\n  y = central / V\n[error_model]\n  DV ~ proportional(PROP_ERR)\n",
    );
    let transit = parse(
        "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVCL_LATE(5.0, 0.1, 100.0)\n  \
         theta TVV(30.0, 1.0, 500.0)\n  theta TVMTT(1.5, 0.1, 20.0)\n  \
         theta TVN(3.0, 0.5, 20.0)\n  theta TVLAG(0.3, 0.01, 5.0)\n  omega ETA_CL ~ 0.09\n  \
         sigma PROP_ERR ~ 0.1 (sd)\n[individual_parameters]\n  if (TIME > 3.0) {\n    \
         CL = TVCL_LATE * exp(ETA_CL)\n  } else {\n    CL = TVCL * exp(ETA_CL)\n  }\n  \
         V = TVV\n  MTT = TVMTT\n  NTR = TVN\n  LAGTIME = TVLAG\n[structural_model]\n  \
         pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT, lagtime=LAGTIME)\n\
         [error_model]\n  DV ~ proportional(PROP_ERR)\n",
    );
    let iov_model = parse(
        "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 5.0, 500.0)\n  \
         omega ETA_CL ~ 0.09\n  kappa KAPPA_CL ~ 0.04\n  sigma PROP_ERR ~ 0.1 (sd)\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL + KAPPA_CL)\n  V = TVV\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\
         [error_model]\n  DV ~ proportional(PROP_ERR)\n",
    );
    let pk = |times: Vec<f64>, obs: Vec<f64>| Subject {
        id: "1".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(3.5, 100.0, 1, 0.0, false, 0.0),
        ],
        obs_cmts: vec![1; times.len()],
        cens: vec![0; times.len()],
        obs_times: times,
        observations: obs,
        ..Default::default()
    };
    let six = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let ode_subject = pk(six.clone(), vec![2.1, 2.6, 2.4, 4.1, 3.9, 3.2]);
    let transit_subject = pk(six.clone(), vec![1.2, 2.0, 2.2, 2.6, 3.0, 2.9]);
    let routed = crate::pk::effective_model_for_eval(
        &transit,
        &transit_subject,
        &transit.default_params.theta,
        &[0.1],
    );
    assert!(
        !std::ptr::eq(routed, &transit),
        "fixture: the transit subject must run on the ODE twin"
    );
    let frem = frem_free_cov_sigma_model(false);
    let frem_subject = with_frem_rows(pk(six.clone(), vec![4.6, 4.0, 3.5, 7.4, 6.3, 5.5]), &[75.0]);
    let frem_iov = frem_free_cov_sigma_model(true);
    let mut iov_subject = pk(six, vec![4.6, 4.0, 3.5, 7.4, 6.3, 5.5]);
    iov_subject.occasions = vec![1, 1, 1, 2, 2, 2];
    iov_subject.dose_occasions = vec![1, 2];
    let iov_subject = with_frem_rows(iov_subject, &[75.0]);
    // 50 occasions, a dose and an observation in each: the stack is 1 + 50 = 51 wide.
    let n_occ = 50usize;
    let wide_subject = Subject {
        id: "1".into(),
        doses: (0..n_occ)
            .map(|k| DoseEvent::new(12.0 * k as f64, 100.0, 1, 0.0, false, 0.0))
            .collect(),
        dose_occasions: (1..=n_occ).map(|k| k as _).collect(),
        obs_times: (0..n_occ).map(|k| 12.0 * k as f64 + 4.0).collect(),
        observations: (0..n_occ).map(|k| 1.5 + 0.1 * (k as f64).sin()).collect(),
        obs_cmts: vec![1; n_occ],
        cens: vec![0; n_occ],
        occasions: (1..=n_occ).map(|k| k as _).collect(),
        ..Default::default()
    };
    let wide_kappas: Vec<Vec<f64>> = (0..n_occ).map(|k| vec![0.05 * (k as f64).cos()]).collect();

    // (label, model, subject, θ, σ, η, κ per occasion)
    #[allow(clippy::type_complexity)]
    let cases: Vec<(
        &str,
        &CompiledModel,
        &Subject,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<Vec<f64>>,
    )> = vec![
        ("ode", &ode, &ode_subject, vec![4.0, 30.0, 1.2], vec![0.1], vec![0.1, -0.05], vec![]),
        (
            "transit_twin",
            &transit,
            &transit_subject,
            vec![4.0, 5.0, 30.0, 1.5, 3.0, 0.3],
            vec![0.1],
            vec![0.1],
            vec![],
        ),
        (
            "frem",
            &frem,
            &frem_subject,
            vec![1.5, 20.0, 70.0],
            vec![0.5, 2.0],
            vec![0.05, 1.0],
            vec![],
        ),
        (
            "frem_iov",
            &frem_iov,
            &iov_subject,
            vec![1.5, 20.0, 70.0],
            vec![0.5, 2.0],
            vec![0.1, 1.0],
            vec![vec![0.05], vec![-0.05]],
        ),
        ("iov_wide", &iov_model, &wide_subject, vec![5.0, 50.0], vec![0.1], vec![0.1], wide_kappas),
    ];
    for (label, model, subject, theta, sigma, eta, kappas) in cases {
        let iov = !kappas.is_empty();
        let (n_theta, n_sigma) = (theta.len(), sigma.len());
        let n = n_theta + n_sigma;
        let mask = vec![true; n_theta];
        let (lo, hi) = (vec![-1e30f64; n], vec![1e30f64; n]);
        let mut scratch = EventPkParams::default();
        let objective = |th: &[f64], scratch: &mut EventPkParams| -> f64 {
            if iov {
                obs_nll_subject_into_iov(model, subject, th, &sigma, &eta, &kappas, scratch)
            } else {
                let pop = Population {
                    subjects: vec![subject.clone()],
                    covariate_names: Vec::new(),
                    dv_column: "DV".into(),
                    input_columns: vec![],
                    exclusions: None,
                    warnings: vec![],
                };
                obs_nll_sum(model, &pop, th, &sigma, std::slice::from_ref(&eta), &[])
            }
        };
        EXACT_THETA_SCORES.with(|c| c.set(0));
        let (nll, grad) = if iov {
            obs_nll_subject_grad_iov(
                model,
                subject,
                &theta,
                &sigma,
                &eta,
                &kappas,
                &mask,
                &lo,
                &hi,
                n_theta,
                n_sigma,
                &mut scratch,
            )
        } else {
            obs_nll_subject_grad(
                model,
                subject,
                &theta,
                &sigma,
                &eta,
                &mask,
                &lo,
                &hi,
                n_theta,
                n_sigma,
                &mut scratch,
            )
        };
        assert_eq!(
            EXACT_THETA_SCORES.with(|c| c.get()),
            1,
            "{label}: the exact θ score must serve the fixture (non-vacuity)"
        );
        assert!(
            (nll - objective(&theta, &mut scratch)).abs() < 1e-9 * (1.0 + nll.abs()),
            "{label}: the score's objective is the production one"
        );
        // Central differences in the packed (log θ) coordinates.
        let mut want = vec![0.0f64; n_theta];
        for (i, w) in want.iter_mut().enumerate() {
            let h = 1e-5 * theta[i];
            let at = |d: f64, scratch: &mut EventPkParams| {
                let mut tp = theta.clone();
                tp[i] += d;
                objective(&tp, scratch)
            };
            *w = theta[i] * (at(h, &mut scratch) - at(-h, &mut scratch)) / (2.0 * h);
        }
        let scale = want.iter().fold(0.0f64, |m, w| m.max(w.abs()));
        assert!(scale > 1e-2, "{label}: a flat θ score tests nothing ({want:?})");
        let worst = grad[..n_theta]
            .iter()
            .zip(&want)
            .map(|(g, w)| {
                assert!(g.is_finite(), "{label}: {g}");
                (g - w).abs() / scale
            })
            .fold(0.0f64, f64::max);
        eprintln!("{label}: exact θ score vs central FD, worst {worst:.2e} of the largest");
        assert!(worst < 1e-6, "{label}: exact {:?} vs FD {want:?}", &grad[..n_theta]);
    }
}

/// With every θ pinned (SAEM's σ-only numerical M-step), the score skips the θ recording
/// and sweep: its θ part is zero and its σ part and value are exactly those of the same call
/// with θ free; with one θ free the sweep runs. The counter tells which side ran, so a
/// mutation that always sweeps, or never does, reddens one of the two.
#[test]
fn a_fully_pinned_theta_block_skips_the_adjoint_and_keeps_the_sigma_score() {
    use crate::types::DoseEvent;
    let model = crate::types::test_helpers::parsed_analytical_model(GradientMethod::Auto);
    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 4.0, 8.0],
        observations: vec![8.0, 4.8, 2.4],
        obs_cmts: vec![1, 1, 1],
        cens: vec![0, 0, 0],
        ..Default::default()
    };
    let (theta, sigma, eta) = ([1.5f64, 20.0, 1.0], [0.2f64], [0.05f64]);
    let mask = [true, true, true];
    let score = |lower: &[f64], upper: &[f64]| {
        let before = EXACT_THETA_SCORES.with(|c| c.get());
        let mut scratch = EventPkParams::default();
        let (v, g) = obs_nll_subject_grad(
            &model,
            &subject,
            &theta,
            &sigma,
            &eta,
            &mask,
            lower,
            upper,
            3,
            1,
            &mut scratch,
        );
        (v, g, EXACT_THETA_SCORES.with(|c| c.get()) - before)
    };
    let (v_free, g_free, swept_free) = score(&[-9.0; 4], &[9.0; 4]);
    let (v_pin, g_pin, swept_pin) = score(&[-9.0; 4], &[-9.0, -9.0, -9.0, 9.0]);
    let (_, g_one, swept_one) = score(&[-9.0; 4], &[-9.0, 9.0, -9.0, 9.0]);
    assert_eq!((swept_free, swept_pin, swept_one), (1, 0, 1));
    assert_eq!(v_free, v_pin);
    assert_eq!(&g_pin[..3], &[0.0, 0.0, 0.0]);
    assert_eq!(g_pin[3], g_free[3], "the σ score must not depend on the θ block");
    assert_eq!(g_one[0], 0.0);
    assert!(g_free[0].abs() > 1e-6 && g_one[1] == g_free[1]);
}

/// #3064 review r1 (finding 1): the IOV information under a θ-free magnitude, against the
/// closed form. `proportional(PROP_ERR * W)` with a per-row `W ≠ 1` gives `V = σ²W²f²`, so
/// `dV/df = 2σ²W²f` and `∂V/∂log σ = 2V`: every term of `f_a f_b / V + ½ V_a V_b / V²` carries
/// `W`. Before the fix the σ row of the IOV information dropped the multiplier (`∂V/∂log σ`
/// read as `2V/W²`), so the σσ entry came out `W⁴` too small and the θσ entries `W²` too small
/// while the θθ block stayed right; `W` varies from 0.5 to 3 here, so neither cancels.
#[test]
fn the_iov_information_is_exact_under_a_theta_free_magnitude() {
    use crate::types::DoseEvent;
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 5.0, 500.0)\n  \
         omega ETA_CL ~ 0.09\n  kappa KAPPA_CL ~ 0.04\n  sigma PROP_ERR ~ 0.1 (sd)\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL + KAPPA_CL)\n  V = TVV\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\
         [error_model]\n  DV ~ proportional(PROP_ERR * W)\n\
         [covariates]\n  W continuous\n",
    )
    .expect("fixture parses");
    assert!(model.has_custom_ruv_magnitude() && !model.has_theta_dependent_ruv_magnitude());
    let w = [0.5f64, 2.0, 3.0, 1.5, 2.5, 0.8];
    let subject = Subject {
        id: "1".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
        ],
        dose_occasions: vec![1, 2],
        occasions: vec![1, 1, 1, 2, 2, 2],
        obs_cmts: vec![1; 6],
        cens: vec![0; 6],
        obs_times: vec![1.0, 3.0, 6.0, 13.0, 16.0, 20.0],
        observations: vec![1.7, 1.2, 0.8, 2.1, 1.6, 1.0],
        covariates: [("W".to_string(), 1.0)].into_iter().collect(),
        obs_covariates: w.iter().map(|&x| [("W".to_string(), x)].into_iter().collect()).collect(),
        ..Default::default()
    };
    let (theta, sigma, eta) = (vec![5.0f64, 50.0], vec![0.1f64], vec![0.1f64]);
    let kappas = vec![vec![0.15f64], vec![-0.1]];
    let (n_theta, n_sigma) = (2usize, 1usize);
    let n = n_theta + n_sigma;
    let mask = vec![true; n_theta];
    let (lo, hi) = (vec![-1e30f64; n], vec![1e30f64; n]);
    let mut scratch = EventPkParams::default();
    let before = EXACT_THETA_SCORES.with(|c| c.get());
    let (_, _, info) = obs_nll_subject_score_iov(
        &model,
        &subject,
        &theta,
        &sigma,
        &eta,
        &kappas,
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut scratch,
        true,
        None,
        None,
    );
    assert_eq!(EXACT_THETA_SCORES.with(|c| c.get()) - before, 1, "the adjoint must serve θ");
    let info = info.expect("a θ-free magnitude keeps the IOV information");

    let f0 = crate::pk::predict_iov(&model, &subject, &theta, &eta, &kappas);
    let mut df = vec![vec![0.0f64; f0.len()]; n_theta];
    for a in 0..n_theta {
        let h = 1e-5 * theta[a];
        let at = |d: f64| {
            let mut t = theta.clone();
            t[a] += d;
            crate::pk::predict_iov(&model, &subject, &t, &eta, &kappas)
        };
        let (up, dn) = (at(h), at(-h));
        for j in 0..f0.len() {
            df[a][j] = theta[a] * (up[j] - dn[j]) / (2.0 * h);
        }
    }
    let s2 = sigma[0] * sigma[0];
    let mut want = vec![0.0f64; n * n];
    for j in 0..f0.len() {
        let m2 = w[j] * w[j];
        let (f, v) = (f0[j], s2 * m2 * f0[j] * f0[j]);
        let dv_df = 2.0 * s2 * m2 * f;
        let dv: Vec<f64> =
            (0..n).map(|a| if a < n_theta { dv_df * df[a][j] } else { 2.0 * v }).collect();
        for a in 0..n {
            for b in 0..n {
                let fa = if a < n_theta { df[a][j] } else { 0.0 };
                let fb = if b < n_theta { df[b][j] } else { 0.0 };
                want[a * n + b] += fa * fb / v + 0.5 * dv[a] * dv[b] / (v * v);
            }
        }
    }
    assert!(want.iter().all(|x| x.is_finite()), "{want:?}");
    assert!(info.iter().all(|x| x.is_finite()), "{info:?}");
    let scale = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(scale > 1.0, "a flat information tests nothing ({scale})");
    // The θσ cross block must be live, or a magnitude-blind `∂V/∂log σ` there is unseen.
    assert!(want[n_theta].abs() > 1e-3 * scale, "θσ cross block is dead: {want:?}");
    let mut worst = 0.0f64;
    for a in 0..n {
        for b in 0..n {
            let err = (info[a * n + b] - want[a * n + b]).abs() / scale;
            assert!(err.is_finite(), "({a},{b}): {} vs {}", info[a * n + b], want[a * n + b]);
            worst = worst.max(err);
        }
    }
    eprintln!("MEASURE IOV θ-free magnitude information vs closed form: worst {worst:.3e}");
    // Measured 1.35e-10 (macOS arm64; the closed form's central differences); before the fix 7.6e-2.
    assert!(worst < 1e-9, "IOV information vs closed form: {info:?} vs {want:?}");
}

/// The IOV score's expected information (`obs_nll_subject_score_iov`) against the closed
/// form of a proportional-error model assembled independently from central differences of
/// `predict_iov` (`V = σ²f²`, so `dV/df = 2σ²f`, `∂V/∂log σ = 2V`):
/// the sum of `f_a f_b / V + ½ V_a V_b / V²` over observations, written out below term by
/// term, including the θσ cross block. The value and gradient are the non-Fisher IOV score's to the bit, the
/// information is symmetric, and an adjoint decline (the stub model) withholds it.
/// Two occasions with a dose in each, so κ acts on a later dose with drug on board.
#[test]
fn the_iov_information_is_the_closed_form_of_the_proportional_model() {
    use crate::types::DoseEvent;
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 5.0, 500.0)\n  \
         omega ETA_CL ~ 0.09\n  kappa KAPPA_CL ~ 0.04\n  sigma PROP_ERR ~ 0.1 (sd)\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL + KAPPA_CL)\n  V = TVV\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\
         [error_model]\n  DV ~ proportional(PROP_ERR)\n",
    )
    .expect("fixture parses");
    let times = vec![1.0, 3.0, 6.0, 13.0, 16.0, 20.0];
    let subject = Subject {
        id: "1".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
        ],
        dose_occasions: vec![1, 2],
        occasions: vec![1, 1, 1, 2, 2, 2],
        obs_cmts: vec![1; 6],
        cens: vec![0; 6],
        obs_times: times,
        observations: vec![1.7, 1.2, 0.8, 2.1, 1.6, 1.0],
        ..Default::default()
    };
    let (theta, sigma, eta) = (vec![5.0f64, 50.0], vec![0.1f64], vec![0.1f64]);
    let kappas = vec![vec![0.15f64], vec![-0.1]];
    let (n_theta, n_sigma) = (2usize, 1usize);
    let n = n_theta + n_sigma;
    let mask = vec![true; n_theta];
    let (lo, hi) = (vec![-1e30f64; n], vec![1e30f64; n]);
    let mut scratch = EventPkParams::default();
    let (v0, g0) = obs_nll_subject_grad_iov(
        &model,
        &subject,
        &theta,
        &sigma,
        &eta,
        &kappas,
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut scratch,
    );
    let (v1, g1, info) = obs_nll_subject_score_iov(
        &model,
        &subject,
        &theta,
        &sigma,
        &eta,
        &kappas,
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut scratch,
        true,
        None,
        None,
    );
    // The objective is the same call; the gradient is the same derivative taken two ways —
    // one reverse sweep seeded with the weights, or (with the information, whose rows it
    // needs anyway) the weights' contraction of the forward-tangent Jacobian — so it agrees
    // to rounding, not in the bits (measured: 7e-15 relative).
    assert_eq!(v0, v1, "the objective is the same call");
    for (a, b) in g0.iter().zip(&g1) {
        assert!(
            (a - b).abs() <= 1e-12 * (1.0 + a.abs()),
            "the score is the same derivative: {g0:?} vs {g1:?}"
        );
    }
    let info = info.expect("a parsed IOV model is inside the information's scope");

    // Independent assembly: ∂f_j/∂(log θ_a) by central differences of the IOV predictions.
    let f0 = crate::pk::predict_iov(&model, &subject, &theta, &eta, &kappas);
    let mut df = vec![vec![0.0f64; f0.len()]; n_theta];
    for a in 0..n_theta {
        let h = 1e-5 * theta[a];
        let at = |d: f64| {
            let mut t = theta.clone();
            t[a] += d;
            crate::pk::predict_iov(&model, &subject, &t, &eta, &kappas)
        };
        let (up, dn) = (at(h), at(-h));
        for j in 0..f0.len() {
            df[a][j] = theta[a] * (up[j] - dn[j]) / (2.0 * h);
        }
    }
    let s2 = sigma[0] * sigma[0];
    let mut want = vec![0.0f64; n * n];
    for j in 0..f0.len() {
        let (f, v) = (f0[j], s2 * f0[j] * f0[j]);
        let dv_df = 2.0 * s2 * f;
        let dv: Vec<f64> =
            (0..n).map(|a| if a < n_theta { dv_df * df[a][j] } else { 2.0 * v }).collect();
        for a in 0..n {
            for b in 0..n {
                let fa = if a < n_theta { df[a][j] } else { 0.0 };
                let fb = if b < n_theta { df[b][j] } else { 0.0 };
                want[a * n + b] += fa * fb / v + 0.5 * dv[a] * dv[b] / (v * v);
            }
        }
    }
    assert!(want.iter().all(|w| w.is_finite()), "{want:?}");
    let scale = want.iter().fold(0.0f64, |m, w| m.max(w.abs()));
    assert!(scale > 1.0, "a flat information tests nothing ({scale})");
    for a in 0..n {
        for b in 0..n {
            let (g, w) = (info[a * n + b], want[a * n + b]);
            assert!(g.is_finite(), "({a},{b}): {g}");
            assert!(
                (g - w).abs() < 1e-6 * scale,
                "({a},{b}): {g} vs closed form {w} (scale {scale})"
            );
            assert_eq!(g, info[b * n + a], "symmetry at ({a},{b})");
        }
    }
    // κ must be live: the occasion-2 rows differ from a κ = 0 evaluation, or the stacked
    // adjoint input could be ignored without this test seeing it.
    let (_, _, flat) = obs_nll_subject_score_iov(
        &model,
        &subject,
        &theta,
        &sigma,
        &eta,
        &[vec![0.0], vec![0.0]],
        &mask,
        &lo,
        &hi,
        n_theta,
        n_sigma,
        &mut scratch,
        true,
        None,
        None,
    );
    let flat = flat.expect("in scope");
    assert!(
        (0..n * n).any(|i| (flat[i] - info[i]).abs() > 1e-3 * scale),
        "κ does not move the information on this fixture"
    );
    // A pinned θ keeps an all-zero row and column.
    let mut hi_pin = hi.clone();
    let mut lo_pin = lo.clone();
    lo_pin[1] = 0.0;
    hi_pin[1] = 0.0;
    let (_, _, pinned) = obs_nll_subject_score_iov(
        &model,
        &subject,
        &theta,
        &sigma,
        &eta,
        &kappas,
        &mask,
        &lo_pin,
        &hi_pin,
        n_theta,
        n_sigma,
        &mut scratch,
        true,
        None,
        None,
    );
    let pinned = pinned.expect("in scope");
    for b in 0..n {
        assert_eq!((pinned[n + b], pinned[b * n + 1]), (0.0, 0.0), "row/col 1 at {b}");
    }
    assert_eq!(pinned[0], info[0], "a free coordinate's own block is unchanged");
}

/// The prediction memo changes no number: the score (value, gradient, information) and the
/// IOV value, with predictions served from a slot, equal the memo-free calls bit for bit across
/// a σ-only sequence, a θ change, and the value-then-score sharing of one slot. The slot really
/// serves: the same θ with *different* η returns the first η's score (a stale slot), and a
/// different θ recomputes. Non-IOV (parsed analytic model) and IOV (κ live on a later dose).
#[test]
fn memoised_predictions_change_no_score_and_are_served_for_an_unchanged_theta() {
    use crate::estimation::pred_memo::{MemoSlot, PredMemo};
    use crate::types::DoseEvent;
    let mk = |iov: bool| {
        let kappa = if iov { "  kappa KAPPA_CL ~ 0.04\n" } else { "" };
        let cl = if iov { "TVCL * exp(ETA_CL + KAPPA_CL)" } else { "TVCL * exp(ETA_CL)" };
        crate::parser::model_parser::parse_model_string(&format!(
            "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 5.0, 500.0)\n  \
             omega ETA_CL ~ 0.09\n{kappa}  sigma PROP_ERR ~ 0.1 (sd)\n\
             [individual_parameters]\n  CL = {cl}\n  V = TVV\n\
             [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\
             [error_model]\n  DV ~ proportional(PROP_ERR)\n"
        ))
        .expect("fixture parses")
    };
    let subject = Subject {
        id: "1".into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
        ],
        dose_occasions: vec![1, 2],
        occasions: vec![1, 1, 1, 2, 2, 2],
        obs_cmts: vec![1; 6],
        cens: vec![0; 6],
        obs_times: vec![1.0, 3.0, 6.0, 13.0, 16.0, 20.0],
        observations: vec![1.7, 1.2, 0.8, 2.1, 1.6, 1.0],
        ..Default::default()
    };
    let (n_theta, n_sigma) = (2usize, 1usize);
    let n = n_theta + n_sigma;
    let mask = vec![true; n_theta];
    let (lo, hi) = (vec![-1e30f64; n], vec![1e30f64; n]);
    let kappas = vec![vec![0.15f64], vec![-0.1]];
    for iov in [false, true] {
        let model = mk(iov);
        let mut scratch = EventPkParams::default();
        let mut score = |theta: &[f64], sigma: f64, eta: f64, memo: Option<MemoSlot<'_>>| {
            if iov {
                obs_nll_subject_score_iov(
                    &model,
                    &subject,
                    theta,
                    &[sigma],
                    &[eta],
                    &kappas,
                    &mask,
                    &lo,
                    &hi,
                    n_theta,
                    n_sigma,
                    &mut scratch,
                    true,
                    memo,
                    None,
                )
            } else {
                obs_nll_subject_score(
                    &model,
                    &subject,
                    theta,
                    &[sigma],
                    &[eta],
                    &mask,
                    &lo,
                    &hi,
                    n_theta,
                    n_sigma,
                    &mut scratch,
                    true,
                    memo,
                    None,
                )
            }
        };
        // θ free under Newton: the memo follows θ, one evaluation per distinct θ.
        let memo = PredMemo::for_solve([1usize], true, true).unwrap();
        let slot = |theta: &[f64]| memo.begin(theta).map(|ev| ev.slot(0, 0));
        let th = [5.0f64, 50.0];
        // σ-only sequence: the first call fills the slot, the rest are served from it.
        for sigma in [0.1, 0.17, 0.3] {
            let plain = score(&th, sigma, 0.1, None);
            let with = score(&th, sigma, 0.1, slot(&th));
            assert_eq!(plain, with, "iov={iov} σ={sigma}");
            assert!(plain.2.is_some(), "iov={iov}: information in scope");
        }
        // Stale on purpose: the slot holds η = 0.1's predictions for this θ, so η = -0.3 through
        // it scores η = 0.1's predictions — and the memo-free η = -0.3 is a different number.
        let first = score(&th, 0.1, 0.1, None);
        let stale = score(&th, 0.1, -0.3, slot(&th));
        let fresh = score(&th, 0.1, -0.3, None);
        assert_eq!(stale.0, first.0, "iov={iov}: served from the slot");
        assert!(fresh.0 != first.0, "iov={iov}: the two η must differ");
        // A different θ recomputes (and now the slot holds that one).
        let th2 = [5.5f64, 48.0];
        assert_eq!(score(&th2, 0.1, -0.3, slot(&th2)), score(&th2, 0.1, -0.3, None), "iov={iov}");
        // One slot shared by the value path and the score path.
        if iov {
            let memo2 = PredMemo::for_solve([1usize], true, true).unwrap();
            let s2 = memo2.begin(&th).map(|ev| ev.slot(0, 0));
            let mut scratch2 = EventPkParams::default();
            let plain_v = obs_nll_subject_into_iov(
                &model,
                &subject,
                &th,
                &[0.1],
                &[0.1],
                &kappas,
                &mut scratch2,
            );
            let memo_v = obs_nll_subject_into_iov_memo(
                &model,
                &subject,
                &th,
                &[0.1],
                &[0.1],
                &kappas,
                &mut scratch2,
                None,
                s2,
            );
            assert_eq!(plain_v, memo_v);
            let via = score(&th, 0.2, 0.1, s2);
            assert_eq!(via, score(&th, 0.2, 0.1, None));
        }
    }
}

/// The Newton M-step's information is the adjoint's or none: `obs_nll_subject_score` (the
/// M-step solves' entry) withholds it from a subject the adjoint declined — whose per-θ rows
/// would be forward differences, a curvature the exact-curvature solve must not step on —
/// while `obs_nll_subject_grad_fisher` (`score_sa`'s) still takes the differenced rows; the
/// gradient is the same either way. Both sides on one declined subject, and the in-scope
/// control, where the two entries agree to the bit.
#[test]
fn the_solve_entry_withholds_a_differenced_information_where_score_sa_takes_it() {
    use crate::types::DoseEvent;
    let src = |ode: bool| {
        let structural = if ode {
            "ode(states=[central])\n[odes]\n  d/dt(central) = -(CL/V) * central\n[scaling]\n  y = central / V"
        } else {
            "pk one_cpt_iv(cl=CL, v=V)"
        };
        format!(
            "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 5.0, 500.0)\n  \
             omega ETA_CL ~ 0.09\n  sigma PROP_ERR ~ 0.1 (sd)\n\
             [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n\
             [structural_model]\n  {structural}\n\
             [error_model]\n  DV ~ proportional(PROP_ERR)\n"
        )
    };
    let subject = Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        dose_occasions: vec![1],
        occasions: vec![1; 3],
        obs_cmts: vec![1; 3],
        cens: vec![0; 3],
        obs_times: vec![1.0, 3.0, 6.0],
        observations: vec![1.7, 1.2, 0.8],
        ..Default::default()
    };
    let (n_theta, n_sigma) = (2usize, 1usize);
    let n = n_theta + n_sigma;
    let mask = vec![true; n_theta];
    let (lo, hi) = (vec![-1e30f64; n], vec![1e30f64; n]);
    let both = |model: &CompiledModel| {
        let th = [5.0f64, 50.0];
        let mut scratch = EventPkParams::default();
        let solve = obs_nll_subject_score(
            model,
            &subject,
            &th,
            &[0.1],
            &[0.1],
            &mask,
            &lo,
            &hi,
            n_theta,
            n_sigma,
            &mut scratch,
            true,
            None,
            None,
        );
        let score_sa = obs_nll_subject_grad_fisher(
            model,
            &subject,
            &th,
            &[0.1],
            &[0.1],
            &mask,
            &lo,
            &hi,
            n_theta,
            n_sigma,
            &mut scratch,
        );
        (solve, score_sa)
    };
    // In scope: the exact rows serve both entries, bit for bit.
    let model = crate::parser::model_parser::parse_model_string(&src(false)).unwrap();
    assert!(crate::sens::ode_provider::adjoint::recorder_in_scope(&model));
    let (solve, score_sa) = both(&model);
    assert!(solve.2.is_some());
    assert_eq!(solve, score_sa);
    // Declined (an ODE readout without its compiled program): the gradient is the same
    // forward difference in both; only `score_sa` has an information, and the solve has none.
    let mut model = crate::parser::model_parser::parse_model_string(&src(true)).unwrap();
    assert!(crate::sens::ode_provider::adjoint::recorder_in_scope(&model));
    model.ode_spec.as_mut().unwrap().readout_program = None;
    assert!(!crate::sens::ode_provider::adjoint::recorder_in_scope(&model));
    let (solve, score_sa) = both(&model);
    assert!(solve.2.is_none(), "the solve entry must not carry a differenced information");
    assert!(score_sa.2.is_some(), "score_sa takes the differenced rows");
    assert_eq!((solve.0, &solve.1), (score_sa.0, &score_sa.1));
}

/// The lean σ-only score (#2986) is the general path's, bit for bit: value, gradient and
/// information with every θ pinned, one σ pinned or both free, with and without the
/// information.
#[test]
fn the_sigma_only_score_is_the_general_path_bit_for_bit() {
    use crate::types::DoseEvent;
    let model = combined_error_two_cpt_model();
    let theta = vec![1.4f64, 11.0, 2.1, 23.0];
    let sigma_values = vec![0.15f64, 0.40];
    let n_theta = theta.len();
    let n_sigma = sigma_values.len();
    let n = n_theta + n_sigma;
    let eta = vec![0.13f64];
    let subject = paired_residual_subject(
        &model,
        "1",
        vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        &[0.5, 2.0, 6.0, 12.0],
        &theta,
        &[0.2, 0.3],
        &eta,
    );
    let mask = vec![true; n_theta];
    for pin_add in [false, true] {
        let mut lo = vec![-1e30f64; n];
        let mut hi = vec![1e30f64; n];
        for t in 0..n_theta {
            lo[t] = theta[t].ln();
            hi[t] = theta[t].ln();
        }
        if pin_add {
            lo[n_theta + 1] = sigma_values[1].ln();
            hi[n_theta + 1] = sigma_values[1].ln();
        }
        let run = |off: bool| {
            SIGMA_ONLY_OFF.with(|c| c.set(off));
            let mut scratch = EventPkParams::default();
            let fisher = obs_nll_subject_grad_fisher(
                &model,
                &subject,
                &theta,
                &sigma_values,
                &eta,
                &mask,
                &lo,
                &hi,
                n_theta,
                n_sigma,
                &mut scratch,
            );
            let plain = obs_nll_subject_grad(
                &model,
                &subject,
                &theta,
                &sigma_values,
                &eta,
                &mask,
                &lo,
                &hi,
                n_theta,
                n_sigma,
                &mut scratch,
            );
            SIGMA_ONLY_OFF.with(|c| c.set(false));
            (fisher, plain)
        };
        let (lean, lean_plain) = run(false);
        let (general, general_plain) = run(true);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(lean.0.to_bits(), general.0.to_bits(), "value, pin_add {pin_add}");
        assert_eq!(bits(&lean.1), bits(&general.1), "gradient, pin_add {pin_add}");
        let (lf, gf) = (lean.2.expect("information"), general.2.expect("information"));
        assert_eq!(bits(&lf), bits(&gf), "information, pin_add {pin_add}");
        assert!(lf[n_theta * n + n_theta] > 0.0, "the free σ carries information");
        assert_eq!(lean_plain.0.to_bits(), general_plain.0.to_bits());
        assert_eq!(
            bits(&lean_plain.1),
            bits(&general_plain.1),
            "plain gradient, pin_add {pin_add}"
        );
    }
}

/// #3064: under a residual magnitude that reads no θ, θ reaches `V` only through `f`, so the
/// expected information stays exact — `Σ[∂f∂fᵀ/V + ½∂V∂Vᵀ/V²]` with the magnitude riding `V`,
/// `dV/df` and `dV/dlog σ` — and Newton serves it. Two fixtures: `weight = WPSE` (the MBMA
/// form, a per-row constant) and the same with an `IPRED` factor (#3121), which is θ-free but
/// not constant — its `m′(f)` must reach `dV/df` (review r1, finding 5). Checked against the
/// observed Hessian on paired residuals (`f ± √V` at each time, so the residual terms of the
/// observed Hessian average out), as the magnitude-free test above. Every subject must take
/// the adjoint (review r1, finding 4): forcing the FD route measured 1.86e-5, which the bound
/// happens to catch, but the engine is asserted rather than left to the bound.
#[test]
fn fisher_information_is_exact_under_a_theta_free_magnitude() {
    let ipred = crate::test_models::ONE_CPT_IV_14
        .replace("(1.0 + 0.5 * WPSE)", "(1.0 + 0.5 * WPSE) * exp(0.3 * IPRED)");
    assert_ne!(ipred, crate::test_models::ONE_CPT_IV_14, "the IPRED edit did not apply");
    for (label, src) in [("WPSE", crate::test_models::ONE_CPT_IV_14), ("WPSE·IPRED", &ipred)] {
        theta_free_magnitude_information_matches_the_observed_hessian(label, src);
    }
}

fn theta_free_magnitude_information_matches_the_observed_hessian(label: &str, src: &str) {
    use crate::types::{DoseEvent, Population};
    let model =
        crate::parser::model_parser::parse_model_string(src).expect("magnitude fixture parses");
    assert!(model.has_custom_ruv_magnitude() && !model.has_theta_dependent_ruv_magnitude());
    assert_eq!(model.ruv_reads_prediction(), label.contains("IPRED"), "{label}");
    let theta = vec![1.0f64, 10.0];
    let sigma_values = vec![0.10f64, 0.50];
    let n_theta = theta.len();
    let n_sigma = sigma_values.len();
    let n = n_theta + n_sigma;
    let times = [0.5f64, 1.0, 2.0, 4.0, 8.0, 12.0];
    let wpse = [0.6f64, 0.8, 1.1, 1.4, 0.9, 1.7];
    let etas = vec![vec![0.0f64], vec![0.15], vec![-0.1]];
    let subjects: Vec<Subject> = etas
        .iter()
        .enumerate()
        .map(|(i, eta)| {
            let mut obs_times = Vec::new();
            let mut obs_cov = Vec::new();
            for (t, w) in times.iter().zip(wpse) {
                for _ in 0..2 {
                    obs_times.push(*t);
                    obs_cov.push([("WPSE".to_string(), w)].into_iter().collect());
                }
            }
            let m = obs_times.len();
            let mut s = Subject {
                id: format!("{}", i + 1),
                doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                obs_times,
                observations: vec![0.0; m],
                obs_cmts: vec![1; m],
                cens: vec![0; m],
                covariates: [("WPSE".to_string(), 1.0)].into_iter().collect(),
                obs_covariates: obs_cov,
                ..Default::default()
            };
            let mut scratch = EventPkParams::default();
            let preds =
                crate::pk::compute_predictions_with_tv_into(&model, &s, &theta, eta, &mut scratch);
            let mult = model.ruv_obs_mult(&s, &theta).expect("a magnitude");
            let keys: Vec<usize> = model.error_spec.obs_keys(&s).to_vec();
            for j in 0..m {
                let v = model.residual_variance_at_scaled(
                    keys[j],
                    preds[j],
                    &sigma_values,
                    Some(mult[j].as_slice()),
                );
                s.observations[j] = preds[j] + if j % 2 == 0 { 1.0 } else { -1.0 } * v.sqrt();
            }
            s
        })
        .collect();
    let population = Population {
        subjects,
        covariate_names: vec!["WPSE".into()],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let mask = vec![true; n_theta];
    let lo = vec![-1e30f64; n];
    let hi = vec![1e30f64; n];
    let mut scratch = EventPkParams::default();
    let mut info = vec![0.0f64; n * n];
    let before = EXACT_THETA_SCORES.with(|c| c.get());
    for (i, subject) in population.subjects.iter().enumerate() {
        let (_, _, fi) = obs_nll_subject_grad_fisher(
            &model,
            subject,
            &theta,
            &sigma_values,
            &etas[i],
            &mask,
            &lo,
            &hi,
            n_theta,
            n_sigma,
            &mut scratch,
        );
        let fi = fi.expect("a θ-free magnitude keeps the information");
        for (a, v) in fi.iter().enumerate() {
            info[a] += v;
        }
    }
    assert_eq!(
        EXACT_THETA_SCORES.with(|c| c.get()) - before,
        population.subjects.len(),
        "{label}: every subject must take the adjoint"
    );
    let href = fd_packed_hessian(&model, &population, &theta, &sigma_values, &etas, 1e-4);
    assert!(href.iter().all(|v| v.is_finite()), "reference Hessian is not finite");
    assert!(info.iter().all(|v| v.is_finite()), "information is not finite");
    let scale = href.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(scale > 1.0, "reference Hessian is degenerate: max {scale:.3e}");
    // The θσ cross block must be live, or the `½ V_a V_b / V²` term is untested.
    let cross = (0..n_theta)
        .flat_map(|a| (n_theta..n).map(move |b| (a, b)))
        .fold(0.0f64, |m, (a, b)| m.max(info[a * n + b].abs())); // nan-ok: `info` asserted finite above
    assert!(cross > 1e-3 * scale, "theta-sigma cross block is dead ({cross:.3e})");
    let mut worst = 0.0f64;
    for a in 0..n {
        assert!(info[a * n + a] > 1e-6 * scale, "coordinate {a} carries no information");
        for b in 0..n {
            let (got, want) = (info[a * n + b], href[a * n + b]);
            let err = (got - want).abs() / want.abs().max(1e-3 * scale);
            assert!(err.is_finite(), "({a},{b}): {got} vs {want}");
            worst = worst.max(err);
        }
    }
    eprintln!(
        "MEASURE {label} θ-free magnitude information vs observed Hessian: worst relative {worst:.3e}"
    );
    // Measured 4.07e-7 (macOS arm64); the bound keeps 5x headroom.
    assert!(worst < 2e-6, "{label}: information vs observed Hessian: worst relative {worst:.3e}");
}
