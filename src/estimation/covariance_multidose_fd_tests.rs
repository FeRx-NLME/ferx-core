//! FD covariance route vs the analytic R-matrix on a multi-dose lagged ODE population (#1526).
//!
//! Two-state depot ODE with an indexed `ALAG1` carrying IIV, 100 mg at `t = 0` and `t = 12`, four
//! subjects. At the default `fd_hessian_step = 1e-2` the FD route's SEs sit ~5 % from the
//! analytic route's on `log TVV` and both σ (#1526). That gap is the stencil's O(h²) truncation,
//! not a defect of either route. Measured worst relative SE difference, FD vs analytic, on this
//! population (macOS):
//!
//! | `fd_hessian_step` | 1e-2 | 5e-3 | 3e-3 | 2e-3 | 1e-3 | 3e-4 |
//! |---|---|---|---|---|---|---|
//! | multi-dose | `5.08e-2` | `1.20e-2` | `4.31e-3` | `2.46e-3` | `4.90e-3` | `1.11e-2` |
//! | single dose (second dose removed) | `7.72e-3` | `2.02e-3` | `1.10e-3` | `2.34e-3` | `1.99e-2` | `2.14e-2` |
//!
//! The usual FD U-curve: the error falls as h² down to ~2e-3, where EBE-reconvergence noise
//! takes over. The multi-dose objective's higher-order curvature in `log TVV` and σ is ~6× the
//! single-dose one's, so its truncation is ~6× larger at the same step. Tightening the FD
//! route's ODE tolerances changes nothing (it already runs at the plateau, `cov_ode_override`),
//! and a sample next to the second lagged arrival barely moves it (`5.5e-2` with one `1e-2` past
//! it, `4.8e-2` without, on the earlier scaffold of this fixture). The analytic route is the default for this model class (every subject in scope).

use super::{analytic_cov_assembly, compute_covariance, AnalyticCovAssembly, CovarianceStepResult};
use crate::estimation::inner_optimizer::find_ebe_for_stage;
use crate::estimation::parameterization::{compute_mu_k, pack_params};
use crate::parser::model_parser::parse_model_string;
use crate::types::{CompiledModel, DoseEvent, FitOptions, Population, Subject};
use nalgebra::DVector;

/// Indexed `ALAG1` keeps the subject on the ODE event walk rather than a closed form.
const DEPOT_LAG: &str = r#"
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV(40.0, 1.0, 500.0)
  theta TVKA(1.2, 0.05, 20.0)
  theta TVLAG(0.5, 0.01, 5.0)
  omega ETA_CL ~ 0.09
  omega ETA_KA ~ 0.09
  omega ETA_LAG ~ 0.04
  sigma PROP_ERR ~ 0.10 (sd)
  sigma ADD_ERR ~ 0.05 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  KA = TVKA * exp(ETA_KA)
  ALAG1 = TVLAG * exp(ETA_LAG)
[structural_model]
  ode(states=[depot, central])
[odes]
  d/dt(depot) = -KA * depot
  d/dt(central) = KA * depot - CL / V * central
[scaling]
  y = central / V
[error_model]
  DV ~ combined(PROP_ERR, ADD_ERR)
"#;

/// 100 mg at 0 and 12 h, nine samples across both intervals; DV is the prediction at `eta_true`
/// under a deterministic ±3 % perturbation.
fn subject(model: &CompiledModel, id: &str, eta_true: &[f64]) -> Subject {
    let times = vec![1.0, 2.0, 4.0, 8.0, 13.0, 14.0, 16.0, 20.0, 24.0];
    let n = times.len();
    let mut s = Subject {
        id: id.into(),
        doses: vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(12.0, 100.0, 1, 0.0, false, 0.0),
        ],
        obs_times: times,
        observations: vec![0.0; n],
        obs_cmts: vec![1; n],
        cens: vec![0; n],
        occasions: vec![1; n],
        dose_occasions: vec![1, 1],
        ..Default::default()
    };
    let preds =
        crate::pk::compute_predictions_with_tv(model, &s, &model.default_params.theta, eta_true);
    s.observations =
        preds.iter().enumerate().map(|(j, p)| p * (0.97 + 0.02 * (j % 4) as f64)).collect();
    s
}

#[test]
fn multidose_lag_fd_covariance_gap_is_stencil_truncation() {
    let model = parse_model_string(DEPOT_LAG).expect("parse");
    let etas_true =
        [[0.15, -0.10, 0.12], [-0.20, 0.05, -0.15], [0.05, 0.20, 0.03], [-0.10, -0.15, 0.20]];
    let population = Population {
        subjects: etas_true
            .iter()
            .enumerate()
            .map(|(i, e)| subject(&model, &format!("{}", i + 1), e))
            .collect(),
        covariate_names: vec![],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };
    let p = &model.default_params;
    let x = pack_params(p);
    let base = FitOptions::default();
    let mu_k = compute_mu_k(&model, &p.theta, base.mu_referencing);
    let etas: Vec<DVector<f64>> = population
        .subjects
        .iter()
        .map(|s| find_ebe_for_stage(&model, s, p, 1000, 1e-12, None, Some(&mu_k), 0, &base).eta)
        .collect();
    assert!(
        matches!(
            analytic_cov_assembly(&model, &population, p, &x, &etas, &[], &base),
            AnalyticCovAssembly::Full(_)
        ),
        "every subject must be on the analytic route (the default for this model class)"
    );
    let se = |analytic: bool, step: f64| -> Vec<f64> {
        let opts = FitOptions {
            analytic_cov_hessian: analytic,
            fd_hessian_step: step,
            fd_hessian_step_set: true,
            ..FitOptions::default()
        };
        match compute_covariance(&x, p, &model, &population, &etas, &[], &[], &opts) {
            CovarianceStepResult::Success(out) => {
                assert!(
                    !out.warnings.iter().any(|w| w.contains("regularized")),
                    "{:?}",
                    out.warnings
                );
                (0..out.matrix.nrows()).map(|i| out.matrix[(i, i)].sqrt()).collect()
            }
            CovarianceStepResult::Unusable(m) => panic!("unusable: {m}"),
            CovarianceStepResult::FailedNonPd { reason, .. } => panic!("non-PD: {reason}"),
        }
    };
    let worst = |a: &[f64], b: &[f64]| -> f64 {
        assert!(a.iter().chain(b).all(|v| v.is_finite() && *v > 0.0), "{a:?} {b:?}");
        a.iter().zip(b).map(|(x, y)| ((x - y) / y).abs()).fold(0.0, f64::max) // nan-ok: every operand asserted finite, b > 0, above
    };
    let analytic = se(true, 1e-2);
    let fd_h = se(false, 1e-2);
    let fd_half = se(false, 5e-3);
    let fd_small = se(false, 3e-3);
    // Richardson: the O(h²) term cancels in (4·SE(h/2) − SE(h)) / 3.
    let richardson: Vec<f64> =
        fd_half.iter().zip(&fd_h).map(|(a, b)| (4.0 * a - b) / 3.0).collect();
    let gap_h = worst(&fd_h, &analytic);
    let gap_half = worst(&fd_half, &analytic);
    let gap_small = worst(&fd_small, &analytic);
    let gap_rich = worst(&richardson, &analytic);
    eprintln!(
        "#1526: FD vs analytic at h = 1e-2 {gap_h:.3e}, 5e-3 {gap_half:.3e}, 3e-3 \
         {gap_small:.3e}, Richardson {gap_rich:.3e}\nanalytic {analytic:?}\nfd 1e-2  {fd_h:?}\n\
         fd 5e-3  {fd_half:?}"
    );
    // The claim: the FD route converges onto the analytic R-matrix, so the default-step gap is
    // the stencil's truncation and the analytic SEs are right. Two independent checks.
    //
    // 1. At a step that balances truncation against EBE-reconvergence noise, FD matches the
    //    analytic SEs (measured 4.31e-3; bound 2.3×). The `2e-1` FD bound #1526 asked to
    //    tighten, on this fixture.
    assert!(gap_small < 1e-2, "FD at h = 3e-3 vs analytic {gap_small:.3e}");
    // 2. With the h² term removed by Richardson, FD lands on the analytic SEs (measured 8.8e-4;
    //    bound 3.4×). A 2 % error in the analytic Hessian reads 1.03e-2 here.
    assert!(gap_rich < 3e-3, "Richardson FD vs analytic {gap_rich:.3e}");
    // Precondition for reading (2) as truncation: the default-step gap sits well above the
    // ~2.5e-3 noise floor (measured 5.08e-2), and halving the step quarters it (measured ratio
    // 4.22), so it is the h² term and not a bias that stays as h → 0.
    assert!(gap_h > 2.5e-2, "FD gap at the default step {gap_h:.3e}");
    let ratio = gap_h / gap_half;
    assert!((3.5..4.6).contains(&ratio), "gap ratio {ratio:.3}");
}
