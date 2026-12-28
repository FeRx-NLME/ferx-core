//! When a multi-start is not run again: the same point, mode and seeds in one fit, and only
//! where it had kept its incumbent.

use super::*;
use crate::estimation::inner_optimizer::{
    arm_inner_settings, cacheable_schedule, find_ebe_cached, EbeResult, EBE_MULTISTARTS_STARTED,
    MULTISTART_MOVES,
};
use crate::parser::model_parser::parse_full_model;
use crate::parser::model_parser::MixtureClassGuard;
use crate::types::{arm_fd_lift, DoseEvent, FitOptions, InnerOptimizer};

const TIMES: [f64; 9] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 24.0, 48.0, 96.0];

/// A noise-free one-compartment oral subject (`V = 10`, `CL = 1`): one mode at `ka = 1`, and a
/// deeper flip-flop twin the plain search from zero misses at `ka = 0.02`.
fn subject(ka: f64) -> Subject {
    let (cl, v) = (1.0, 10.0);
    let k = cl / v;
    let conc = |t: f64| 100.0 * ka / (v * (ka - k)) * ((-k * t).exp() - (-ka * t).exp());
    let n = TIMES.len();
    Subject {
        id: "S1".into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: TIMES.to_vec(),
        observations: TIMES.iter().map(|&t| conc(t)).collect(),
        obs_cmts: vec![1; n],
        cens: vec![0; n],
        occasions: vec![1; n],
        ..Subject::default()
    }
}

fn model() -> (CompiledModel, FitOptions) {
    let parsed = parse_full_model(
        "[parameters]
  theta TVCL(1.0, 0.01, 100)
  theta TVV(10.0, 0.1, 1000)
  theta TVKA(1.0, 0.001, 100)
  omega ETA_CL ~ 0.04
  omega ETA_V ~ 0.1
  omega ETA_KA ~ 1.0
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  method = focei
",
    )
    .expect("model parses");
    (parsed.model, parsed.fit_options)
}

/// A cold solve under the fit's own policy, with the number of multi-starts it ran.
fn solve(
    m: &CompiledModel, s: &Subject, p: &ModelParameters, opts: &FitOptions,
) -> (EbeResult, usize) {
    let before = EBE_MULTISTARTS_STARTED.with(|n| n.get());
    let r = find_ebe_cached(
        m,
        s,
        p,
        opts.inner_maxiter,
        opts.inner_tol,
        None,
        None,
        opts.inner_restarts,
        cacheable_schedule(m, s).as_ref(),
        InnerSolvePolicy::for_stage(opts, m),
    );
    (r, EBE_MULTISTARTS_STARTED.with(|n| n.get()) - before)
}

fn bits(r: &EbeResult) -> Vec<u64> {
    r.eta.iter().chain([&r.nll]).map(|x| x.to_bits()).collect()
}

/// `p` with every number of one kind scaled by `1 + d`.
fn shifted(p: &ModelParameters, kind: &str, d: f64) -> ModelParameters {
    let mut q = p.clone();
    match kind {
        "theta" => q.theta[1] *= 1.0 + d,
        "omega" => {
            let v: Vec<f64> = p.omega.matrix.diagonal().iter().map(|x| x * (1.0 + d)).collect();
            q.omega = OmegaMatrix::from_diagonal(&v, p.omega.eta_names.clone());
        }
        "sigma" => q.sigma.values[0] *= 1.0 + d,
        _ => unreachable!(),
    }
    q
}

/// Within a fit the second cold solve at a point runs no multi-start and returns the same bits
/// as one that did; outside a fit every solve runs its own.
#[test]
fn a_clean_multistart_is_run_once_per_fit() {
    let (m, opts) = model();
    let subjects = [subject(1.0)];
    let p = &m.default_params;
    let (free, n_free) = solve(&m, &subjects[0], p, &opts);
    assert_eq!(n_free, 2, "premise: both searches of the cold pair scan");
    assert_eq!(solve(&m, &subjects[0], p, &opts).1, 2, "no fit, nothing kept");
    for fit in ["first fit", "second fit"] {
        let _fit = kernel_jit::register(&m, &subjects);
        let (a, n) = solve(&m, &subjects[0], p, &opts);
        assert_eq!(n, 1, "{fit}: the pair's second search meets the first one's mode");
        let (b, n) = solve(&m, &subjects[0], p, &opts);
        assert_eq!(n, 0, "{fit}: the second pass scans nothing");
        for r in [&a, &b] {
            assert_eq!(bits(r), bits(&free), "{fit}");
            assert!(r.converged, "{fit}");
        }
    }
}

/// The point is the same within 1e-6 of every parameter, and no further.
#[test]
fn a_moved_parameter_is_scanned_again() {
    let (m, opts) = model();
    let subjects = [subject(1.0)];
    let _fit = kernel_jit::register(&m, &subjects);
    for kind in ["theta", "omega", "sigma"] {
        for (d, scans) in [(0.9e-6, false), (1.1e-6, true)] {
            solve(&m, &subjects[0], &m.default_params, &opts);
            let (_, n) = solve(&m, &subjects[0], &shifted(&m.default_params, kind, d), &opts);
            assert_eq!(n > 0, scans, "{kind} moved by {d}");
        }
    }
}

/// Every setting the multi-start's outcome depends on, one at a time. A looser tolerance and a
/// smaller iteration limit are answered by the harder search; the reverse are not.
#[test]
fn another_setting_is_scanned_again() {
    let (m, opts) = model();
    let subjects = [subject(1.0)];
    let p = &m.default_params;
    let rows: [(&str, fn(&mut FitOptions), bool); 9] = [
        ("nothing", |_| {}, false),
        ("inner_restarts", |o| o.inner_restarts = 2, true),
        ("inner_screen", |o| o.inner_screen = 50, true),
        ("inner_twin_seed", |o| o.inner_twin_seed = !o.inner_twin_seed, true),
        ("inner_kick", |o| o.inner_kick = InnerKick::Never, true),
        ("a tighter inner_tol", |o| o.inner_tol *= 0.1, true),
        ("a looser inner_tol", |o| o.inner_tol *= 10.0, false),
        ("a larger inner_maxiter", |o| o.inner_maxiter += 1, true),
        ("a smaller inner_maxiter", |o| o.inner_maxiter -= 1, false),
    ];
    for (what, edit, scans) in rows {
        let _fit = kernel_jit::register(&m, &subjects);
        solve(&m, &subjects[0], p, &opts);
        let mut other = opts.clone();
        edit(&mut other);
        assert_eq!(solve(&m, &subjects[0], p, &other).1 > 0, scans, "{what}");
    }
    let _fit = kernel_jit::register(&m, &subjects);
    solve(&m, &subjects[0], p, &opts);
    let settings = InnerSettings { mode: InnerOptimizer::NelderMead, warm: false };
    let _armed = arm_inner_settings(settings);
    assert!(solve(&m, &subjects[0], p, &opts).1 > 0, "another inner optimizer");
}

/// A pass at other ODE solver settings scores another objective: the tight re-solve behind a
/// Newton decrement and the covariance step's both run inside the fit.
#[test]
fn another_solver_tolerance_is_scanned_again() {
    use crate::ode::solver::arm_ode_solver_override;
    let (m, opts) = model();
    let subjects = [subject(1.0)];
    let _fit = kernel_jit::register(&m, &subjects);
    let scans = || solve(&m, &subjects[0], &m.default_params, &opts).1;
    let tight = |reltol| OdeSolverOverride { reltol: Some(reltol), ..Default::default() };
    assert_eq!([scans(), scans()], [1, 0], "the fit's own");
    {
        let _tight = arm_ode_solver_override(tight(1e-9));
        assert_eq!([scans(), scans()], [1, 0], "tight");
        let _tighter = arm_ode_solver_override(tight(1e-10));
        assert_eq!(scans(), 1, "tighter");
    }
    assert_eq!(scans(), 1, "the fit's own again");
}

/// A FOCE verification leg of a `gradient = fd` fit takes the exact gradient, and what it found
/// does not answer for a search on finite differences.
#[test]
fn another_gradient_route_is_scanned_again() {
    let (mut m, opts) = model();
    m.gradient_method = GradientMethod::Fd;
    let subjects = [subject(1.0)];
    let _fit = kernel_jit::register(&m, &subjects);
    let scans = || solve(&m, &subjects[0], &m.default_params, &opts).1;
    {
        let _exact = arm_fd_lift(true);
        assert_eq!([scans(), scans()], [1, 0], "exact");
    }
    assert_eq!([scans(), scans()], [1, 0], "finite differences");
}

/// Two mixture classes can share every parameter and differ in `MIXNUM` alone.
#[test]
fn another_mixture_class_is_scanned_again() {
    let (m, opts) = model();
    let subjects = [subject(1.0)];
    let _fit = kernel_jit::register(&m, &subjects);
    for (class, n) in [(1, 1), (2, 1), (1, 0), (2, 0)] {
        let _class = MixtureClassGuard::enter(class);
        let ran = solve(&m, &subjects[0], &m.default_params, &opts).1;
        assert_eq!(ran, n, "class {class}");
    }
}

/// A subject the multi-start moved is searched again on every pass: its cold search still ends
/// in the shallower mode, and only the multi-start takes it out. One row per search that can
/// move it, each the only one that does.
#[test]
fn a_moved_subject_is_scanned_every_time() {
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    let (m, opts) = model();
    let p = &m.default_params;
    // Time-varying covariates have every coordinate seeded.
    let mut axis = subject(0.02);
    axis.obs_covariates =
        TIMES.iter().map(|_| std::collections::HashMap::from([("X".into(), 1.0)])).collect();
    let rows = [
        ("twin seed", subject(0.02), 0, true, [true, false, false]),
        ("screen", subject(0.02), 100, false, [false, true, false]),
        ("axis seeds", axis, 0, false, [false, false, true]),
    ];
    for (what, s, inner_screen, inner_twin_seed, mover) in rows {
        let subjects = [s];
        let on = FitOptions { inner_screen, inner_twin_seed, ..opts.clone() };
        let off = FitOptions { inner_restarts: 0, ..on.clone() };
        let trapped = solve(&m, &subjects[0], p, &off).0.nll;
        let free = solve(&m, &subjects[0], p, &on).0;
        assert!(free.nll < trapped - 1.0, "{what}: premise, {trapped} to {}", free.nll);
        let _fit = kernel_jit::register(&m, &subjects);
        for pass in 0..3 {
            let before = MULTISTART_MOVES.with(|n| n.get());
            let (r, _) = solve(&m, &subjects[0], p, &on);
            let after = MULTISTART_MOVES.with(|n| n.get());
            let moved = [0, 1, 2].map(|k| after[k] > before[k]);
            assert_eq!(moved, mover, "{what}, pass {pass}");
            assert_eq!(bits(&r), bits(&free), "{what}, pass {pass}");
        }
    }
}

/// A search stopped short of its mode is checked by a multi-start every time.
#[test]
fn an_uncertified_mode_is_scanned_again() {
    let (m, opts) = model();
    let subjects = [subject(1.0)];
    let short = FitOptions { inner_maxiter: 1, inner_tol: 1e-14, ..opts.clone() };
    let _fit = kernel_jit::register(&m, &subjects);
    for pass in 0..2 {
        assert!(solve(&m, &subjects[0], &m.default_params, &short).1 > 0, "pass {pass}");
    }
}

/// The parts of a record no fixture above varies alone: the mode, the residual correlations and
/// the variance the search scores.
#[test]
fn a_record_answers_only_its_own_mode_and_objective() {
    let (m, opts) = model();
    let mut p = m.default_params.clone();
    p.residual_correlations =
        vec![crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 0, rho: 0.5 }];
    let policy = InnerSolvePolicy::for_stage(&opts, &m);
    let scan = |p: &ModelParameters, eta: [f64; 3], policy: &InnerSolvePolicy| {
        Scan::new(&m, p, &eta, 1, policy, 100, 1e-5)
    };
    let kept = scan(&p, [0.1, 0.0, 0.0], &policy);
    let answers = |next: Scan| kept.answers(&next, &p.omega);
    // One prior SD of ETA_CL is 0.2, so these are 0.95e-3 and 1.05e-3 away.
    assert!(answers(scan(&p, [0.1 + 1.9e-4, 0.0, 0.0], &policy)));
    assert!(!answers(scan(&p, [0.1 + 2.1e-4, 0.0, 0.0], &policy)));
    assert!(!answers(scan(&p, [f64::NAN, 0.0, 0.0], &policy)));
    let mut q = p.clone();
    q.residual_correlations[0].rho = 0.6;
    assert!(!answers(scan(&q, [0.1, 0.0, 0.0], &policy)));
    q.residual_correlations.clear();
    assert!(!answers(scan(&q, [0.1, 0.0, 0.0], &policy)));
    q = p.clone();
    q.theta[0] = f64::NAN;
    assert!(!answers(scan(&q, [0.1, 0.0, 0.0], &policy)));
    assert_eq!(policy.ebe_variance, EbeVariance::Conditional);
    let population = InnerSolvePolicy { ebe_variance: EbeVariance::Population, ..policy };
    assert!(!answers(scan(&p, [0.1, 0.0, 0.0], &population)));
}
