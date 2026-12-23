use super::*;
use crate::estimation::inner_optimizer::{
    analytic_eta_nll_gradient, analytic_eta_nll_gradient_iov, find_ebe, plain_metric,
};
use crate::stats::likelihood::{individual_nll, individual_nll_iov};

fn load(name: &str, data: &str) -> crate::api::PreparedRun {
    let root = env!("CARGO_MANIFEST_DIR");
    if name == "frem" {
        let dir = tempfile::tempdir().unwrap();
        let out = |f: &str| dir.path().join(f).to_str().unwrap().to_string();
        let f = crate::prepare_frem(
            std::path::Path::new(&format!("{root}/examples/two_cpt_oral_cov.ferx")),
            std::path::Path::new(&format!("{root}/data/{data}.csv")),
            &["WT".to_string()],
            None,
            Some(out("m.ferx").as_ref()),
            Some(out("d.csv").as_ref()),
            None,
            None,
        )
        .expect("prepare_frem");
        let (m, d) = (f.model_path.to_str().unwrap(), f.data_path.to_str().unwrap());
        return crate::api::prepare_run(m, Some(d)).expect("the FREM model");
    }
    crate::api::prepare_run(
        &format!("{root}/examples/{name}.ferx"),
        Some(&format!("{root}/data/{data}.csv")),
    )
    .unwrap_or_else(|e| panic!("{name}: {e:?}"))
}

/// `l` and `∇_η l` of one subject at the stacked `x = [η, κ…]`.
struct Objective<'a> {
    model: &'a CompiledModel,
    params: &'a ModelParameters,
}

impl Objective<'_> {
    fn value(&self, s: &Subject, x: &[f64]) -> f64 {
        let (m, p) = (self.model, self.params);
        let (eta, kappa) = x.split_at(m.n_eta);
        if kappa.is_empty() {
            return individual_nll(m, s, &p.theta, eta, &p.omega, &p.sigma.values);
        }
        let k: Vec<Vec<f64>> = kappa.chunks(m.n_kappa).map(<[f64]>::to_vec).collect();
        let iov = p.omega_iov.as_ref();
        individual_nll_iov(m, s, &p.theta, eta, &k, &p.omega, iov, &p.sigma.values)
    }

    fn gradient(&self, s: &Subject, x: &[f64]) -> Vec<f64> {
        let (m, p) = (self.model, self.params);
        let g = if x.len() == m.n_eta {
            analytic_eta_nll_gradient(m, s, &p.theta, x, &p.omega, &p.sigma.values)
        } else {
            let mult = m.ruv_obs_mult(s, &p.theta);
            let iov = p.omega_iov.as_ref().expect("IOV");
            analytic_eta_nll_gradient_iov(
                m,
                s,
                &p.theta,
                x,
                &p.omega,
                iov,
                &p.sigma.values,
                mult.as_deref(),
            )
        };
        g.expect("an exact gradient")
    }

    /// Central differences of the exact gradient, column-major.
    fn hessian(&self, s: &Subject, x: &[f64]) -> Vec<f64> {
        let h = 1e-5;
        let mut out = Vec::new();
        for j in 0..x.len() {
            let mut p = x.to_vec();
            p[j] = x[j] + h;
            let up = self.gradient(s, &p);
            p[j] = x[j] - h;
            let down = self.gradient(s, &p);
            out.extend(up.iter().zip(&down).map(|(a, b)| (a - b) / (2.0 * h)));
        }
        out
    }

    /// `s` observed at `f ± √R` of `x`, both read off `l`, which is quadratic in each `y`:
    /// `l = c + (y − f)²/2R`.
    fn at_one_sd(&self, s: &Subject, x: &[f64]) -> [Subject; 2] {
        let (mut up, mut down) = (s.clone(), s.clone());
        for j in 0..s.observations.len() {
            let y = s.observations[j];
            let h = 0.1 * (1.0 + y.abs());
            let at = |d: f64| {
                let mut t = s.clone();
                t.observations[j] = y + d;
                self.value(&t, x)
            };
            let (lo, mid, hi) = (at(-h), at(0.0), at(h));
            let inv_r = (hi - 2.0 * mid + lo) / (h * h);
            let f = y - (hi - lo) / (2.0 * h) / inv_r;
            assert!(inv_r > 0.0 && f.is_finite(), "row {j}: 1/R = {inv_r}, f = {f}");
            up.observations[j] = f + inv_r.recip().sqrt();
            down.observations[j] = f - inv_r.recip().sqrt();
        }
        [up, down]
    }
}

/// `M` is the expectation of `∇²_η l` over the observations. `l` is quadratic in each of them, so
/// its Hessian averaged over `y = f ± √R` *is* that expectation, and nothing in the average knows
/// how `M` is assembled. One case per arm of [`GaussNewton::metric`]: the one-weight row, a
/// variance with an η of its own, FREM's pinned rows, a non-normal
/// density, IOV's stack, and a variance that differs per record.
/// Mutations: drop `b·d²` from the one-weight row, `by_ruv`, the pinned variance, or
/// `densities` -> the case of that arm.
#[test]
fn the_metric_is_the_expected_hessian() {
    let mut worst = (0.0_f64, "");
    for (name, data) in [
        ("warfarin", "warfarin"),
        ("iiv_on_ruv", "warfarin"),
        ("frem", "two_cpt_oral_cov"),
        ("warfarin_eta_density", "warfarin"),
        ("warfarin_ruv_magnitude", "warfarin"),
        ("warfarin_iov", "warfarin_iov"),
        ("warfarin_iov_eta_density", "warfarin_iov"),
        ("mm_oral", "mm_oral"),
    ] {
        let mut prep = load(name, data);
        // The differences carry the solver's noise: 7.9e-5 at mm_oral's own tolerances.
        if let Some(ode) = prep.parsed.model.ode_spec.as_mut() {
            (ode.solver_opts.reltol, ode.solver_opts.abstol) = (1e-11, 1e-12);
        }
        let model = &prep.parsed.model;
        let params = &prep.init_params;
        for s in prep.population.subjects.iter().take(2) {
            RECORDED.with(|r| *r.borrow_mut() = Some(Vec::new()));
            let _ = find_ebe(model, s, params, 200, 1e-8, None, None, 0);
            let steps = RECORDED.with(|r| r.borrow_mut().take()).unwrap();
            // One on the way (past a density's far tail, where `M` leaves it out), one at the mode.
            assert!(steps.len() >= 4, "{name}: {} structured steps", steps.len());
            for (x, m) in [&steps[steps.len() / 2], &steps[steps.len() - 1]] {
                let l = Objective { model, params };
                let [up, down] = l.at_one_sd(s, x);
                let (hu, hd) = (l.hessian(&up, x), l.hessian(&down, x));
                // nan-ok: a NaN entry of M fails its own gap below
                let scale = m.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                assert!(scale.is_finite() && scale > 0.0);
                for (k, v) in m.iter().enumerate() {
                    let gap = (v - 0.5 * (hu[k] + hd[k])).abs() / scale;
                    assert!(gap.is_finite(), "{name} entry {k}");
                    if gap > worst.0 {
                        worst = (gap, name);
                    }
                    assert!(gap < METRIC_BOUND, "{name} {}: entry {k} of {x:?}: {gap:.2e}", s.id);
                }
            }
        }
    }
    eprintln!("M vs the expected Hessian: worst {:.2e} ({})", worst.0, worst.1);
}

/// Worst realised 1.5e-8 (mm_oral), SDE 2.1e-6 with its variance rows re-integrated per pattern.
const METRIC_BOUND: f64 = 1e-5;

/// The same expectation where a filter makes each prediction read the observations before it: the
/// rows are taken one at a time, each observed one SD either side of its own prediction, and both
/// `∇²_η l` and `M` (whose rows then differ too) averaged over every pattern of signs.
/// Mutation: drop the variance rows' `∂P/∂η` from `dv` -> red.
#[test]
fn an_sde_subjects_metric_is_the_expected_hessian() {
    use std::io::Write;
    // Four rows: the filter's plan holds the observations, so each of the 2⁴ patterns records.
    let mut data = tempfile::NamedTempFile::with_suffix(".csv").unwrap();
    let csv = include_str!("../../data/warfarin.csv");
    for line in csv.lines().take(6) {
        writeln!(data, "{line}").unwrap();
    }
    let root = env!("CARGO_MANIFEST_DIR");
    let prep = crate::api::prepare_run(
        &format!("{root}/examples/warfarin_sde.ferx"),
        Some(data.path().to_str().unwrap()),
    )
    .expect("prepare");
    let (model, params) = (&prep.parsed.model, &prep.init_params);
    let l = Objective { model, params };
    let s = &prep.population.subjects[0];
    let (n, n_obs) = (model.n_eta, s.observations.len());
    assert_eq!(n_obs, 4);
    let keys = model.error_spec.obs_keys(s);
    let sigma = &params.sigma.values;
    let x: Vec<f64> = (0..n).map(|k| 0.2 - 0.15 * k as f64).collect();
    let rows_of = |t: &Subject| {
        crate::sens::ode_provider::adjoint::exact_obs_grads_in(
            model,
            t,
            None,
            &params.theta,
            Some(sigma),
            &x,
        )
        .expect("the filter's rows")
    };
    let (mut hess, mut metric) = (vec![0.0; n * n], vec![0.0; n * n]);
    for signs in 0..1_u32 << n_obs {
        let mut t = s.clone();
        for j in 0..n_obs {
            let rows = rows_of(&t);
            let (f, p) = (rows[j].f, rows[n_obs + j].f);
            let (r, ..) = crate::stats::residual_error::residual_rd2(
                &model.error_spec,
                keys[j],
                f,
                sigma,
                None,
            );
            let sd = (r + p).sqrt();
            t.observations[j] = f + if signs >> j & 1 == 1 { sd } else { -sd };
        }
        let gauss_newton = GaussNewton {
            model,
            subject: &t,
            params,
            mult: None,
            err_keys: keys.as_ref(),
            frozen: None,
            prior_inv: params.omega.inv.as_slice(),
            densities: &model.eta_densities,
        };
        let mut m = vec![0.0; n * n];
        assert!(gauss_newton.metric(&x, &rows_of(&t), &mut m));
        let h = l.hessian(&t, &x);
        for j in 0..n {
            for i in j..n {
                hess[j * n + i] += h[j * n + i];
                metric[j * n + i] += m[j * n + i];
            }
        }
    }
    // nan-ok: a NaN entry of M fails its own gap below
    let scale = metric.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let gaps: Vec<f64> = hess.iter().zip(&metric).map(|(h, m)| (h - m).abs() / scale).collect();
    eprintln!("SDE: M vs the expected Hessian {gaps:?}");
    assert!(gaps.iter().all(|g| *g < METRIC_BOUND), "{gaps:?}");
}

/// The two searches end at the same mode, the structured one on fewer gradients.
/// Mutation: `false` from `densities` where `M` is indefinite with them -> the last case takes a
/// plain search's steps.
#[test]
fn the_structured_search_ends_at_the_plain_ones_mode_in_fewer_steps() {
    for (name, data) in [
        ("warfarin", "warfarin"),
        ("warfarin_iov", "warfarin_iov"),
        ("warfarin_bloq", "warfarin_bloq"),
        ("iiv_on_ruv", "warfarin"),
        ("two_cpt_iv", "two_cpt_iv"),
        ("warfarin_eta_density", "warfarin"),
        ("warfarin_iov_eta_density", "warfarin_iov"),
    ] {
        let prep = load(name, data);
        let model = &prep.parsed.model;
        let run = || {
            prep.population.subjects.iter().take(10).fold((0.0, 0), |(nll, n), s| {
                STEPS.set(0);
                let e = find_ebe(model, s, &prep.init_params, 200, 1e-8, None, None, 0);
                assert!(e.converged && e.nll.is_finite(), "{name} {}", s.id);
                (nll + e.nll, n + STEPS.get())
            })
        };
        let (structured, steps) = run();
        let (plain, plain_steps) = {
            let _plain = plain_metric();
            run()
        };
        eprintln!("{name}: {steps} vs {plain_steps} steps, Δ {:.2e}", structured - plain);
        assert!((structured - plain).abs() < 1e-8 * (1.0 + plain.abs()), "{name}");
        assert!(steps < plain_steps, "{name}: {steps} vs {plain_steps}");
    }
}

fn direction(
    sm: &mut StructuredMetric, m: &[f64], step: &[f64], y: &[f64], pair: bool, full: bool,
    g: &[f64],
) -> Vec<f64> {
    let prior = [1e-6, 0.0, 0.0, 1e-6];
    let metric = |_: &[f64], h: &mut [f64]| {
        h.copy_from_slice(m);
        Some(&prior[..])
    };
    let mut d = vec![0.0; 2];
    assert!(sm.direction(&metric, &[0.0; 2], step, y, pair, full, g, &mut d));
    d
}

/// `B = M + S` meets the secant condition of a pair that updates it, so the direction from
/// `g = −B·s` is `s`; what it learned stays through a pair that does not, and through a step along
/// which `S` has next to no part.
/// Mutations: size on every pair, or size by `S`'s own share of the curvature (NL2SOL) -> the last
/// two.
#[test]
fn the_remainder_is_learned_from_the_steps_and_kept() {
    let m = [2.0, 0.0, 0.0, 2.0];
    let mut sm = StructuredMetric::new(2);
    // The Hessian is `M + 3·uuᵀ`, `u = (1, −1)`: all of `S` lies across `(1, 1)`.
    let h = |v: &[f64]| [5.0 * v[0] - 3.0 * v[1], -3.0 * v[0] + 5.0 * v[1]];
    let across = [0.1, -0.1];
    let y = h(&across);
    let d = direction(&mut sm, &m, &across, &y, true, true, &[-y[0], -y[1]]);
    assert!((d[0] - 0.1).abs() < 1e-14 && (d[1] + 0.1).abs() < 1e-14, "secant: {d:?}");
    let learned = sm.s.clone();
    assert!((learned[0] - 3.0).abs() < 1e-12 && (learned[1] + 3.0).abs() < 1e-12, "{learned:?}");

    // Noise that updates nothing sizes nothing.
    direction(&mut sm, &m, &[1e-9, -1e-9], &[1e-12, -1e-12], false, true, &[1.0, 1.0]);
    assert_eq!(sm.s, learned);

    // Along `(1, 1)`, off by 1e-6 of the curvature there, all of which NL2SOL's ratio reads.
    let along = [0.1, 0.1 * (1.0 + 1e-3)];
    let y = h(&along).map(|v| v * (1.0 - 1e-6));
    direction(&mut sm, &m, &along, &y, true, true, &[1.0, 1.0]);
    assert!((sm.s[0] - 3.0).abs() < 1e-2, "kept: {:?}", sm.s);
}

/// Full steps that measure no positive curvature double; a shorter one, and one that measures
/// some, go back to a Newton step; and no step passes the runaway bound.
/// Mutations: stretch whatever `full` says, or do not reset -> the third and fourth; drop the
/// bound -> the last.
#[test]
fn steps_double_through_negative_curvature() {
    let m = [4.0, 0.0, 0.0, 4.0];
    let mut sm = StructuredMetric::new(2);
    let g = [4.0, 0.0];
    let mut go =
        |y: f64, full: bool| direction(&mut sm, &m, &[-1.0, 0.0], &[-y, 0.0], y > 0.0, full, &g)[0];
    assert_eq!(go(-1.0, true), -2.0);
    assert_eq!(go(-1.0, true), -4.0);
    assert_eq!(go(-1.0, false), -1.0);
    assert_eq!(go(-1.0, true), -2.0);
    assert!((go(4.0, true) + 1.0).abs() < 1e-14);
    let far = (0..60).map(|_| go(-1.0, true)).last().unwrap();
    let bound = (RUNAWAY_EBE_MAHA_PER_ETA * 2.0 / 1e-6_f64).sqrt();
    assert!((far + bound).abs() < 1e-6 * bound, "{far} vs {bound}");
}

/// `auto` takes the structured search at any dimension: 11 occasions of three κ make 36 stacked
/// effects, over the size at which a search without the metric goes to L-BFGS. Both reach one mode.
/// Mutation: `Auto => n >= INNER_LBFGS_MIN_DIM` -> no dense step is taken.
#[test]
fn a_large_stack_takes_the_structured_search_too() {
    use std::io::Write;
    let src = include_str!("../../examples/warfarin_iov.ferx")
        .replace(
            "  kappa KAPPA_CL ~ 0.01",
            "  kappa KAPPA_CL ~ 0.03\n  kappa KAPPA_V ~ 0.02\n  kappa KAPPA_KA ~ 0.05",
        )
        .replace("exp(ETA_V)", "exp(ETA_V + KAPPA_V)")
        .replace("exp(ETA_KA)", "exp(ETA_KA + KAPPA_KA)");
    let dir = tempfile::tempdir().unwrap();
    let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
    std::fs::write(&m, src).unwrap();
    let mut f = std::fs::File::create(&d).unwrap();
    writeln!(f, "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,OCC").unwrap();
    for k in 0..11 {
        let (t, occ) = (48.0 * k as f64, k + 1);
        writeln!(f, "1,{t},.,1,100,1,0,1,{occ}").unwrap();
        for (dt, c) in [(0.5, 5.0), (2.0, 9.0), (12.0, 8.0), (24.0, 6.0)] {
            let c = c * (1.0 + 0.1 * (k % 3) as f64);
            writeln!(f, "1,{},{c},0,.,2,0,0,{occ}", t + dt).unwrap();
        }
    }
    let prep = crate::api::prepare_run(m.to_str().unwrap(), Some(d.to_str().unwrap())).unwrap();
    let (model, s) = (&prep.parsed.model, &prep.population.subjects[0]);
    assert_eq!(model.n_kappa, 3, "the edits applied");
    let run = || {
        STEPS.set(0);
        let e = find_ebe(model, s, &prep.init_params, 200, 1e-8, None, None, 0);
        assert!(e.converged && e.nll.is_finite());
        (e.nll, STEPS.get())
    };
    let (structured, steps) = run();
    assert!(steps > 0, "the dense search ran");
    let _plain = plain_metric();
    let (plain, steps) = run();
    assert_eq!(steps, 0, "premise: without the metric this size goes to L-BFGS");
    assert!((structured - plain).abs() < 1e-8 * (1.0 + plain.abs()), "{structured} vs {plain}");
}
