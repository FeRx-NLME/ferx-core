//! The one-solve gradient against the estimators' separate calls and against central differences,
//! and where it declines.

use super::*;
use crate::estimation::fixed_eta_gradient::{obs_nll_subject_grad, obs_nll_subject_grad_iov};
use crate::estimation::inner_optimizer::{
    analytic_eta_nll_gradient, analytic_eta_nll_gradient_iov, Solve,
};
use crate::parser::model_parser::parse_model_string;
use crate::pk::EventPkParams;
use crate::stats::likelihood::{individual_nll, individual_nll_iov_with_scratch_and_schedule};
use crate::types::DoseEvent;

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

fn subject() -> Subject {
    Subject {
        id: "1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 4.0, 8.0],
        observations: vec![4.1, 3.0, 1.6],
        obs_cmts: vec![1; 3],
        cens: vec![0; 3],
        ..Default::default()
    }
}

fn two_occasions() -> Subject {
    Subject {
        doses: [0.0, 48.0].map(|t| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0)).into(),
        dose_occasions: vec![1, 2],
        obs_times: vec![1.0, 8.0, 49.0, 56.0],
        observations: vec![4.4, 2.0, 4.6, 1.2],
        obs_cmts: vec![1; 4],
        occasions: vec![1, 1, 2, 2],
        cens: vec![0; 4],
        ..subject()
    }
}

/// `MODEL` with each `(from, to)` replaced.
fn with(changes: &[(&str, &str)]) -> String {
    changes.iter().fold(MODEL.to_string(), |text, (from, to)| {
        assert!(text.contains(from), "{from} is in the model");
        text.replace(from, to)
    })
}

const TWO_SIGMA: (&str, &str) = ("sigma PROP ~ 0.04", "sigma PROP ~ 0.04\n  sigma ADD ~ 0.3");
const COMBINED: (&str, &str) = ("proportional(PROP)", "combined(PROP, ADD)");

fn iov() -> String {
    with(&[
        ("  sigma PROP", "  kappa K_CL ~ 0.04\n  sigma PROP"),
        ("exp(ETA_CL)", "exp(ETA_CL + K_CL)"),
    ])
}

fn frem() -> (String, Subject) {
    let text = with(&[
        (
            "  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.05\n",
            "  theta TV_WT(70.0, 1.0, 200.0)\n  \
          block_omega (ETA_CL, ETA_V, ETA_WT) = [0.09, 0.0, 0.05, 0.0, 0.0, 100.0]\n",
        ),
        ("  sigma PROP ~ 0.04", "  sigma PROP ~ 0.04\n  sigma COV ~ 0.01"),
    ]) + "\n[fit_options]\n  frem_predictions = TV_WT/ETA_WT:100\n  frem_sigma = COV\n";
    let s = Subject {
        obs_times: vec![0.0, 1.0, 8.0],
        observations: vec![75.0, 4.1, 1.6],
        fremtype: vec![100, 0, 0],
        ..subject()
    };
    (text, s)
}

/// [`frem`] with an occasion effect on clearance, and a subject of two occasions whose first row
/// is the covariate's.
fn frem_with_occasions() -> (String, Subject) {
    let text = frem()
        .0
        .replace("  sigma PROP", "  kappa K_CL ~ 0.04\n  sigma PROP")
        .replace("exp(ETA_CL)", "exp(ETA_CL + K_CL)");
    let s = Subject {
        observations: vec![75.0, 2.0, 4.6, 1.2],
        fremtype: vec![100, 0, 0, 0],
        ..two_occasions()
    };
    (text, s)
}

/// `−log p(y | z)` by the native objective: the joint value less the prior's.
fn native(model: &CompiledModel, s: &Subject, p: &ModelParameters, z: &[f64]) -> f64 {
    let (eta, kappa) = z.split_at(model.n_eta);
    let half = |o: &crate::types::OmegaMatrix, x: &[f64]| {
        let x = DVector::from_column_slice(x);
        0.5 * (x.dot(&(&o.inv * &x)) + o.log_det)
    };
    let prior = half(&p.omega, eta);
    let Some(iov) = p.omega_iov.as_ref().filter(|_| model.n_kappa > 0) else {
        return individual_nll(model, s, &p.theta, eta, &p.omega, &p.sigma.values) - prior;
    };
    let kappas: Vec<&[f64]> = kappa.chunks(model.n_kappa).collect();
    let prior = prior + kappas.iter().map(|k| half(iov, k)).sum::<f64>();
    let mut pk = EventPkParams::default();
    #[rustfmt::skip]
    let joint = individual_nll_iov_with_scratch_and_schedule(
        model, s, &p.theta, eta, &kappas, &p.omega, Some(iov), &p.sigma.values, &mut pk, None,
    );
    joint - prior
}

/// The two calls the estimators made before: the packed score in `[θ | ln σ]` and the η-gradient,
/// the prior's part taken off.
fn two_calls(
    model: &CompiledModel, s: &Subject, p: &ModelParameters, z: &[f64], log: &[bool],
    lower: &[f64], upper: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let (n_theta, n_sigma) = (p.theta.len(), p.sigma.values.len());
    let (theta, sigma, mut pk) = (&p.theta, &p.sigma.values, EventPkParams::default());
    let (eta, kappa) = z.split_at(model.n_eta);
    let less = |o: &crate::types::OmegaMatrix, x: &[f64], g: &mut [f64]| {
        let prior = &o.inv * DVector::from_column_slice(x);
        g.iter_mut().zip(prior.iter()).for_each(|(g, p)| *g -= p);
    };
    if model.n_kappa == 0 {
        #[rustfmt::skip]
        let (_, score) = obs_nll_subject_grad(
            model, s, theta, sigma, eta, log, lower, upper, n_theta, n_sigma, &mut pk,
        );
        let mut g =
            analytic_eta_nll_gradient(model, s, theta, eta, &p.omega, sigma).expect("served");
        less(&p.omega, eta, &mut g);
        return (score, g);
    }
    let iov = p.omega_iov.as_ref().expect("an Ω of the occasions");
    let kappas: Vec<Vec<f64>> = kappa.chunks(model.n_kappa).map(<[f64]>::to_vec).collect();
    #[rustfmt::skip]
    let (_, score) = obs_nll_subject_grad_iov(
        model, s, theta, sigma, eta, &kappas, log, lower, upper, n_theta, n_sigma, &mut pk,
    );
    #[rustfmt::skip]
    let mut g = analytic_eta_nll_gradient_iov(
        model, s, theta, z, &p.omega, iov, sigma, model.ruv_obs_mult(s, theta).as_deref(),
    ).expect("served");
    less(&p.omega, eta, &mut g[..model.n_eta]);
    for at in (model.n_eta..z.len()).step_by(model.n_kappa) {
        less(iov, &z[at..at + model.n_kappa], &mut g[at..at + model.n_kappa]);
    }
    (score, g)
}

/// One solve gives what the two calls and the native value's differences give, with a θ pinned and
/// a σ pinned in turn.
#[test]
fn one_solve_gives_what_the_two_calls_give() {
    let (frem, frem_subject) = frem();
    let (frem_iov, frem_iov_subject) = frem_with_occasions();
    let frem_iov_ruv = frem_iov
        .replace("  sigma PROP", "  omega ETA_R ~ 0.04\n  sigma PROP")
        .replace("proportional(PROP)", "proportional(PROP)\n  iiv_on_ruv = ETA_R");
    let mut endpoints = subject();
    endpoints.obs_cmts = vec![1, 1, 2];
    let mut weighed = subject();
    weighed.covariates = [("SE".to_string(), 0.7)].into();
    weighed.obs_covariates =
        [0.6, 0.9, 1.4].map(|v| [("SE".to_string(), v)].into_iter().collect()).into();
    let closed_form = "  pk one_cpt_iv(cl=CL, v=V)";
    let ode = "  ode(obs_cmt=central, states=[central])\n\n[odes]\n  \
               d/dt(central) = -CL / V * central";
    let tight = "\n[fit_options]\n  ode_reltol = 1e-11\n  ode_abstol = 1e-13\n";
    let amounts = |s: Subject| Subject { observations: vec![85.0, 60.0, 30.0], ..s };
    let residual_eta = [
        ("  sigma PROP", "  omega ETA_R ~ 0.04\n  sigma PROP"),
        ("proportional(PROP)", "proportional(PROP)\n  iiv_on_ruv = ETA_R"),
    ];
    let per_cmt = "  CMT=1: DV ~ proportional(PROP)\n  CMT=2: DV ~ additive(ADD)";
    let by_cmt = [TWO_SIGMA, (closed_form, ode), ("  DV ~ proportional(PROP)", per_cmt)];
    let weight = [TWO_SIGMA, ("proportional(PROP)", "combined(PROP, ADD) weight = SE")];
    let se = "\n[covariates]\n  SE continuous\n";
    #[allow(unused_mut)]
    let mut cases = vec![
        ("plain", MODEL.to_string(), subject()),
        ("two σ", with(&[TWO_SIGMA, COMBINED]), subject()),
        ("occasions", iov(), two_occasions()),
        ("FREM", frem, frem_subject),
        ("FREM with occasions", frem_iov, frem_iov_subject.clone()),
        ("FREM with occasions and a residual η", frem_iov_ruv, frem_iov_subject),
        ("a residual η", with(&residual_eta), subject()),
        ("two endpoints", with(&by_cmt) + tight, amounts(endpoints)),
        ("a magnitude without θ", with(&weight) + se, weighed),
        ("an ODE", with(&[(closed_form, ode)]) + tight, amounts(subject())),
    ];
    #[cfg(feature = "survival")]
    {
        let text = std::fs::read_to_string("examples/pktte_joint.ferx").expect("reads")
            + "  ode_reltol = 1e-11\n  ode_abstol = 1e-13\n";
        let event = crate::types::ObsRecord::Event {
            time: 30.0,
            event_type: crate::types::EventType::Exact,
            entry_time: 0.0,
            cmt: 3,
        };
        cases.push((
            "an event",
            text,
            Subject { obs_records: vec![event], obs_cmts: vec![2; 3], ..subject() },
        ));
    }
    for (label, text, s) in cases {
        let model = parse_model_string(&text).unwrap_or_else(|e| panic!("{label}: {e}"));
        let p = &model.default_params;
        let (n_theta, n) = (p.theta.len(), p.theta.len() + p.sigma.values.len());
        let occasions = if model.n_kappa > 0 { 2 } else { 0 };
        let z: Vec<f64> = (0..model.n_eta + occasions * model.n_kappa)
            .map(|d| [0.21, -0.13, 0.17][d % 3])
            .collect();
        let got = data_gradient(&model, &s, p, &z).unwrap_or_else(|| panic!("{label}: served"));
        let value = native(&model, &s, p, &z);
        assert!((got.nll - value).abs() < 1e-10 * value.abs(), "{label}: {} for {value}", got.nll);

        let close = |got: f64, want: f64, what: &str| {
            let off = (got - want).abs() / (1.0 + want.abs());
            assert!(off < 1e-10, "{label}, {what}: {got}, two calls {want}");
        };
        // Every coordinate free, then the first θ pinned at its bound and the last σ.
        for pinned in [vec![], vec![0], vec![n - 1]] {
            let log: Vec<bool> = (0..n_theta).map(|i| i % 2 == 0).collect();
            let bound = |to: f64| {
                (0..n).map(|i| if pinned.contains(&i) { 0.0 } else { to }).collect::<Vec<f64>>()
            };
            let (lower, upper) = (bound(f64::NEG_INFINITY), bound(f64::INFINITY));
            let (score, d_z) = two_calls(&model, &s, p, &z, &log, &lower, &upper);
            let packed = got.packed(&p.theta, &log, &lower, &upper);
            assert_eq!((packed.len(), got.d_z.len()), (n, z.len()), "{label}");
            for (i, (a, b)) in packed.iter().zip(&score).enumerate() {
                close(*a, *b, &format!("θ|σ {i}"));
                assert!(!pinned.contains(&i) || *a == 0.0, "{label}: {i} is pinned");
            }
            for (i, (a, b)) in got.d_z.iter().zip(&d_z).enumerate() {
                close(*a, *b, &format!("z {i}"));
            }
        }

        let by_differences = |got: f64, at: &dyn Fn(f64) -> f64, what: String| {
            let fd = (at(1e-5) - at(-1e-5)) / 2e-5;
            let off = (got - fd).abs() / (1.0 + fd.abs());
            assert!(off < 1e-5, "{label}, {what}: {got}, differences {fd}");
        };
        for (i, g) in got.d_z.iter().enumerate() {
            let at = |by: f64| {
                let mut z = z.clone();
                z[i] += by;
                native(&model, &s, p, &z)
            };
            by_differences(*g, &at, format!("z {i}"));
        }
        for (i, g) in got
            .d_theta
            .iter()
            .map(|g| (g, true))
            .chain(got.d_log_sigma.iter().map(|g| (g, false)))
            .enumerate()
        {
            let at = |by: f64| {
                let mut p = p.clone();
                let v = if g.1 { &mut p.theta[i] } else { &mut p.sigma.values[i - n_theta] };
                *v *= by.exp();
                native(&model, &s, &p, &z)
            };
            // In ln θ.
            by_differences(if g.1 { g.0 * p.theta[i] } else { *g.0 }, &at, format!("θ|σ {i}"));
        }
        assert!(
            got.d_z.iter().chain(&got.d_theta).chain(&got.d_log_sigma).all(|g| g.abs() > 1e-6),
            "premise: {label} has no coordinate without a gradient"
        );
    }
}

/// Where one reverse does not carry the whole gradient the caller keeps its own calls.
#[test]
fn what_one_reverse_does_not_carry_is_declined() {
    let censored = Subject { cens: vec![0, 0, 1], ..subject() };
    let sde = std::fs::read_to_string("examples/warfarin_sde.ferx").expect("reads");
    let correlated =
        with(&[("  sigma PROP ~ 0.04", "  block_sigma (PROP, ADD) = [0.04, 0.01, 0.3]"), COMBINED]);
    let magnitude = with(&[
        ("  omega ETA_CL", "  theta TW(0.5, 0.0, 2.0)\n  omega ETA_CL"),
        TWO_SIGMA,
        ("proportional(PROP)", "combined(PROP, ADD) weight = 1 + TW * TIME"),
    ]);
    let m3 = MODEL.to_string() + "\n[fit_options]\n  bloq_method = m3\n";
    for (label, text, s) in [
        ("M3", m3, censored),
        ("correlated residuals", correlated, subject()),
        ("a magnitude that reads θ", magnitude, subject()),
        ("an SDE", sde, subject()),
    ] {
        let model = parse_model_string(&text).unwrap_or_else(|e| panic!("{label}: {e}"));
        let z = vec![0.1; model.n_eta];
        assert!(data_gradient(&model, &s, &model.default_params, &z).is_none(), "{label}");
    }
    // Served, but the value is not finite.
    let model = parse_model_string(MODEL).expect("parses");
    let s = Subject { observations: vec![4.1, f64::NAN, 1.6], ..subject() };
    assert!(data_gradient(&model, &s, &model.default_params, &[0.1, 0.1]).is_none());
}

/// A kept solve weighed again at another σ is a new one there.
#[test]
fn a_kept_solve_weighed_again_is_a_new_one() {
    let model = parse_model_string(&with(&[TWO_SIGMA, COMBINED])).expect("parses");
    let (s, z) = (subject(), [0.21, -0.13]);
    let p = &model.default_params;
    let pass = |sigma: &[f64], solve: Option<Solve>| {
        let mut extras = PassExtras { keep: Keep::Tape, solve, ..Default::default() };
        let (mut a, mut b) = (DVector::zeros(0), DVector::zeros(0));
        #[rustfmt::skip]
        analytic_eta_nll_value_gradient_with_schedule(
            &model, &s, &p.theta, &z, &p.omega, sigma, model.residual_cov_theta(&p.theta), None,
            None, model.error_spec.obs_keys(&s).as_ref(), &mut Vec::new(), &mut a, &mut b, None,
            Some(&mut extras),
        ).expect("served");
        extras.solve.expect("kept")
    };
    let other: Vec<f64> = p.sigma.values.iter().map(|v| 0.6 * v).collect();
    let (again, new) = (pass(&other, Some(pass(&p.sigma.values, None))), pass(&other, None));
    assert_eq!((again.data, &again.d_z, &again.d_theta), (new.data, &new.d_z, &new.d_theta));
    assert_ne!(again.data, pass(&p.sigma.values, None).data, "premise: σ matters");
}

/// A covariate row beside occasions has the curvature, the search and the start of one without
/// them:
/// - the row adds `1/σ_cov²` at its own η to the Gauss–Newton curvature and nothing else;
/// - the search runs on the exact gradient, from the row's own value, and ends where the native
///   objective's differences are zero.
#[test]
fn a_covariate_row_beside_occasions_has_its_curvature_and_its_mode() {
    use crate::estimation::inner_optimizer::{find_ebe_for_stage, iov_inner_subject_route};
    use crate::sens::ode_provider::adjoint::exact_htilde;
    use crate::types::{EstimationMethod, FitOptions};
    let (text, s) = frem_with_occasions();
    let model = parse_model_string(&text).expect("parses");
    let p = &model.default_params;
    let z = [0.21, -0.13, 4.7, 0.17, -0.11];
    let h = exact_htilde(&model, &s, p, &z).expect("a curvature");
    let mut rest = s.clone();
    for rows in [&mut rest.obs_times, &mut rest.observations] {
        rows.remove(0);
    }
    rest.obs_cmts.remove(0);
    rest.occasions.remove(0);
    rest.cens.remove(0);
    rest.fremtype = vec![0; 3];
    let without = exact_htilde(&model, &rest, p, &z).expect("a curvature");
    let own = 1.0 / p.sigma.values[1].powi(2);
    for (at, (a, b)) in h.iter().zip(without.iter()).enumerate() {
        let want = if at == 2 * 5 + 2 { own } else { 0.0 };
        assert!((a - b - want).abs() < 1e-9 * (1.0 + a.abs()), "entry {at}: {a} beside {b}");
    }

    assert!(iov_inner_subject_route(&model, &s, &p.theta).is_some(), "the exact gradient");
    // A covariate four standard deviations out: its row holds the η there from the start.
    let s = Subject { observations: vec![110.0, 2.0, 4.6, 1.2], ..s };
    let options = FitOptions { method: EstimationMethod::Saem, ..FitOptions::default() };
    let (ebe, searches) = crate::estimation::inner_optimizer::record_inner_solves(|| {
        find_ebe_for_stage(&model, &s, p, 200, 1e-8, None, None, 0, &options)
    });
    assert_eq!(searches.starts[0].psi, [0.0, 0.0, 40.0], "the start");
    let mode: Vec<f64> =
        ebe.eta.iter().chain(ebe.kappas.iter().flat_map(|k| k.iter())).copied().collect();
    assert!(ebe.converged && !ebe.used_fallback, "the search settles on the gradient");
    assert!((mode[2] - 40.0).abs() < 0.01, "the covariate's η is at its row: {}", mode[2]);
    let joint = |z: &[f64]| {
        let (eta, kappa) = z.split_at(model.n_eta);
        let kappas: Vec<&[f64]> = kappa.chunks(model.n_kappa).collect();
        let (iov, mut pk) = (p.omega_iov.as_ref(), EventPkParams::default());
        #[rustfmt::skip]
        let nll = individual_nll_iov_with_scratch_and_schedule(
            &model, &s, &p.theta, eta, &kappas, &p.omega, iov, &p.sigma.values, &mut pk, None,
        );
        nll
    };
    for i in 0..mode.len() {
        let at = |by: f64| {
            let mut z = mode.clone();
            z[i] += by;
            joint(&z)
        };
        let slope = (at(1e-5) - at(-1e-5)) / 2e-5;
        assert!(slope.abs() < 1e-4, "z {i}: the native objective's slope at the mode is {slope}");
    }
}
