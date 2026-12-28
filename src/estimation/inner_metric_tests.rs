use super::*;
use crate::estimation::inner_optimizer::{
    analytic_eta_nll_gradient, analytic_eta_nll_gradient_iov,
    analytic_eta_nll_value_gradient_with_schedule, find_ebe, find_ebe_for_stage,
    inner_minimize_with_grad, note_mode, plain_metric, serves_metric, InnerExit, PassExtras,
};
use crate::sens::focei_kernel::LikCtx;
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
        assert!(gauss_newton.metric(&x, &rows_of(&t), &[], &mut m));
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

/// Under a cross-row residual covariance `M` comes from the gradient pass. With the variance held at
/// `f(η = 0)` it is the expected Hessian, which `∇²l` itself is at `y = f`; with a live one it is
/// `H̃`, which the kernel builds over an η-dual of `R`. The cases: an η on the residual, and
/// occasions whose rows couple within one and across them.
/// The frozen case also runs without the correlation, on the per-row sum.
/// Mutations: build it at the live `f` under `frozen`, or give the residual η a row there -> the
/// FOCE case; drop either term of the variance's part, or the residual η's row -> the live ones.
#[test]
fn a_dense_residuals_metric_is_the_expected_hessian() {
    use crate::sens::focei_kernel::{focei_htilde, ParT};
    let root = env!("CARGO_MANIFEST_DIR");
    let src = std::fs::read_to_string(format!("{root}/examples/correlated_residual_combined.ferx"))
        .unwrap()
        .replace(
            "omega ETA_CL ~ 0.04 FIX",
            "omega ETA_CL ~ 0.04\n  omega ETA_V ~ 0.04\n  omega ETA_RUV ~ 0.05",
        )
        .replace("V  = TVV", "V  = TVV * exp(ETA_V)")
        .replace("[fit_options]", "  iiv_on_ruv = ETA_RUV\n\n[fit_options]");
    let model = crate::parser::model_parser::parse_model_string(&src).expect("parse");
    let params = &model.default_params;
    let mut s = load("warfarin", "warfarin").population.subjects.swap_remove(0);
    let (n, x) = (model.n_eta, [0.2, -0.15, 0.1]);
    let pass =
        |s: &Subject, x: &[f64], frozen: Option<&[f64]>| rows_and_metric(&model, s, x, frozen);
    let f_at = |s: &Subject, x: &[f64]| pass(s, x, None).1.iter().map(|r| r.f).collect::<Vec<_>>();
    let frozen = f_at(&s, &[0.0; 3]);
    s.observations = f_at(&s, &x);
    let diagonal = src.replace(
        "block_sigma (PROP_ERR, ADD_ERR) = [0.04, 0.10, 1.00] FIX",
        "sigma PROP_ERR ~ 0.04\n  sigma ADD_ERR ~ 1.0",
    );
    assert_ne!(diagonal, src);
    let diagonal = crate::parser::model_parser::parse_model_string(&diagonal).expect("parse");
    let h = 1e-5;
    let mut gap = 0.0_f64;
    for model in [&model, &diagonal] {
        let (_, _, m) = rows_and_metric(model, &s, &x, Some(&frozen));
        for j in 0..n {
            let at = |d: f64| {
                let mut p = x;
                p[j] += d;
                rows_and_metric(model, &s, &p, Some(&frozen)).0
            };
            // The per-row sum fills the lower triangle only.
            for (i, (up, down)) in at(h).iter().zip(at(-h)).enumerate().skip(j) {
                let d = ((up - down) / (2.0 * h) - m[(i, j)]).abs() / m.amax();
                assert!(d.is_finite());
                gap = gap.max(d);
            }
        }
    }
    // Without observations only the prior is left.
    let mut none = s.clone();
    none.observations.clear();
    none.obs_times.clear();
    none.obs_raw_times.clear();
    none.obs_cmts.clear();
    none.obs_l2.clear();
    none.occasions.clear();
    none.cens.clear();
    let (g, _, m) = pass(&none, &x, None);
    assert_eq!(m, model.default_params.omega.inv);
    assert_eq!(g, (&m * nalgebra::DVector::from_row_slice(&x)).as_slice());
    let (_, rows, m) = pass(&s, &x, None);
    let (f, g): (Vec<f64>, Vec<Vec<f64>>) = rows.into_iter().map(|r| (r.f, r.df_deta)).unzip();
    let chol = crate::sens::ode_provider::adjoint::stacked_chol(&model, &s, params, n);
    let p = ParT::of_with_omega(&model, &s, params, OmegaT::from_chol_cached(chol).unwrap());
    let ht = focei_htilde(&LikCtx::new(&model, &s, params), &f, &g, &x, &p).expect("H̃");
    let live = worst_gap(&ht, m.as_slice());
    let mut iov = 0.0_f64;
    for kind in ["by OCC", "by ID"] {
        let src = std::fs::read_to_string(format!("{root}/examples/warfarin_iov.ferx"))
            .unwrap()
            .replace("[parameters]", "[parameters]\n  theta RHO(0.4, -0.95, 0.95)")
            .replace("[fit_options]", &format!("  correlation ar1(RHO) {kind}\n\n[fit_options]"));
        let file = tempfile::NamedTempFile::with_suffix(".ferx").unwrap();
        std::fs::write(file.path(), src).unwrap();
        let data = format!("{root}/data/warfarin_iov.csv");
        let prep = crate::api::prepare_run(file.path().to_str().unwrap(), Some(&data));
        let mut prep = prep.expect("prepare");
        crate::stats::residual_error::assign_residual_groups(
            &prep.parsed.model,
            &mut prep.population,
        );
        let (model, params) = (&prep.parsed.model, &prep.init_params);
        let s = &prep.population.subjects[0];
        RECORDED.with(|r| *r.borrow_mut() = Some(Vec::new()));
        let _ = find_ebe(model, s, params, 200, 1e-8, None, None, 0);
        let steps = RECORDED.with(|r| r.borrow_mut().take()).unwrap();
        assert!(steps.len() >= 4, "{kind}: {} structured steps", steps.len());
        for (x, m) in &steps {
            let layout = crate::stats::stacked_layout::StackedLayout::sens_of(model, s);
            let rows = crate::sens::ode_provider::adjoint::exact_obs_grads_in(
                model,
                s,
                layout.as_ref(),
                &params.theta,
                None,
                x,
            )
            .expect("rows");
            let (f, g): (Vec<_>, Vec<_>) = rows.into_iter().map(|r| (r.f, r.df_deta)).unzip();
            let chol = crate::sens::ode_provider::adjoint::stacked_chol(model, s, params, x.len());
            let omega = OmegaT::from_chol_cached(chol).unwrap();
            let p = ParT::of_with_omega(model, s, params, omega);
            let ht = focei_htilde(&LikCtx::new(model, s, params), &f, &g, x, &p).expect("H̃");
            iov = iov.max(worst_gap(&ht, m)); // nan-ok: worst_gap asserts each entry finite
        }
    }
    eprintln!("dense: frozen {gap:.1e}, live {live:.1e}, occasions {iov:.1e}");
    assert!(gap < 1e-8 && live < 1e-10 && iov < 1e-10);
}

/// The gradient, prediction rows and metric of one gradient pass.
fn rows_and_metric(
    model: &CompiledModel, s: &Subject, x: &[f64], frozen: Option<&[f64]>,
) -> (Vec<f64>, Vec<ObsGrad>, DMatrix<f64>) {
    let (params, n) = (&model.default_params, x.len());
    let keys = model.error_spec.obs_keys(s);
    let (mut rows, mut extras) = (Vec::new(), PassExtras::default());
    let g = analytic_eta_nll_value_gradient_with_schedule(
        model,
        s,
        &params.theta,
        x,
        &params.omega,
        &params.sigma.values,
        model.residual_cov_at(params),
        None,
        None,
        &keys,
        &mut rows,
        &mut nalgebra::DVector::zeros(n),
        &mut nalgebra::DVector::zeros(n),
        frozen,
        Some(&mut extras),
    )
    .expect("an exact gradient");
    let gauss_newton = GaussNewton {
        model,
        subject: s,
        params,
        mult: None,
        err_keys: &keys,
        frozen,
        prior_inv: params.omega.inv.as_slice(),
        densities: &[],
    };
    let mut m = vec![0.0; n * n];
    assert!(gauss_newton.metric(x, &rows, &extras.dense_m, &mut m));
    (g, rows, DMatrix::from_vec(n, n, m))
}

/// Correlated rows whose variances a filter adds to: `M` against its definition,
/// `gᵀR⁻¹g + ½tr(R⁻¹R'ₖR⁻¹R'ₗ) + Ω⁻¹`, on the whole residual matrix `e^{2ηᵣ}R₀(f) + diag(P)`
/// differenced in each random effect, the residual one included.
/// Mutations: drop the filter's cross term or its square, or its part of the residual η's row.
#[test]
fn a_dense_residuals_metric_carries_the_filters_variance() {
    let root = env!("CARGO_MANIFEST_DIR");
    let src = std::fs::read_to_string(format!("{root}/examples/warfarin_sde.ferx"))
        .unwrap()
        .replace("central ~ 0.01", "central ~ 0.05")
        .replace("[parameters]", "[parameters]\n  theta RHO(0.4, -0.95, 0.95)")
        .replace("  sigma PROP_ERR", "  omega ETA_RUV ~ 0.05\n  sigma PROP_ERR")
        .replace("PROP_ERR ~ 0.01 (sd)", "PROP_ERR ~ 0.08 (sd)")
        .replace(
            "[fit_options]",
            "  correlation ar1(RHO) by ID\n  iiv_on_ruv = ETA_RUV\n\n[fit_options]",
        );
    let file = tempfile::NamedTempFile::with_suffix(".ferx").unwrap();
    std::fs::write(file.path(), src).unwrap();
    let data = format!("{root}/data/warfarin.csv");
    let prep = crate::api::prepare_run(file.path().to_str().unwrap(), Some(&data));
    let mut prep = prep.expect("prepare");
    let model = &prep.parsed.model;
    crate::stats::residual_error::assign_residual_groups(model, &mut prep.population);
    let (params, s) = (&model.default_params, &prep.population.subjects[0]);
    let (x, n_obs) = ([0.2, -0.15, 0.1, 0.3], s.observations.len());
    let keys = model.error_spec.obs_keys(s);
    let r_at = |x: &[f64]| {
        let (_, rows, _) = rows_and_metric(model, s, x, None);
        assert_eq!(rows.len(), 2 * n_obs, "the filter's variance rows");
        let f: Vec<f64> = rows[..n_obs].iter().map(|r| r.f).collect();
        let mut r = crate::stats::residual_error::compute_r_matrix_with_correlations_cov(
            &model.error_spec,
            &f,
            &keys,
            &s.obs_times,
            &s.obs_raw_times,
            &s.occasions,
            &s.obs_l2,
            &s.obs_rgroup,
            &params.sigma.values,
            model.residual_cov_at(params),
        ) * (2.0 * x[3]).exp();
        for j in 0..n_obs {
            r[(j, j)] += rows[n_obs + j].f;
        }
        r
    };
    let (_, rows, m) = rows_and_metric(model, s, &x, None);
    let r = r_at(&x);
    let corr = |i: usize, j: usize| r[(i, j)] / (r[(i, i)] * r[(j, j)]).sqrt();
    assert!((1..n_obs).any(|j| corr(j - 1, j) > 0.1), "the rows are correlated");
    let p_share = rows[n_obs + 3].f / r[(3, 3)];
    assert!((0.05..0.95).contains(&p_share), "the filter's share of the variance: {p_share}");
    let r_inv = r.try_inverse().unwrap();
    let h = 1e-5;
    let dr: Vec<DMatrix<f64>> = (0..4)
        .map(|k| {
            let at = |d: f64| {
                let mut p = x;
                p[k] += d;
                r_at(&p)
            };
            &r_inv * (at(h) - at(-h)) / (2.0 * h)
        })
        .collect();
    let g = DMatrix::from_fn(n_obs, 4, |j, k| rows[j].df_deta[k]);
    let mean = g.tr_mul(&(&r_inv * &g)) + &params.omega.inv;
    let want: Vec<Vec<f64>> = (0..4)
        .map(|k| (0..4).map(|l| mean[(k, l)] + 0.5 * (&dr[k] * &dr[l]).trace()).collect())
        .collect();
    let gap = worst_gap(&want, m.as_slice());
    eprintln!("dense with a filter: {gap:.1e}, its share {p_share:.2}");
    assert!(gap < 1e-6);
}

/// Only a search with the metric scores its full steps with the pass that also yields the
/// gradient: a plain one rejects many of them, and those gradients would be thrown away.
/// Mutation: pass `prime` on unconditionally -> red.
#[test]
fn a_plain_search_scores_its_steps_by_value() {
    let f = |x: &[f64]| 0.5 * (x[0] * x[0] + 9.0 * x[1] * x[1]);
    let grad = |x: &[f64]| vec![x[0], 9.0 * x[1]];
    let prior = [1.0, 0.0, 0.0, 1.0];
    let metric = |_: &[f64], h: &mut [f64]| {
        h.copy_from_slice(&[1.0, 0.0, 0.0, 9.0]);
        Some(&prior[..])
    };
    let primed = |metric: Option<Metric<'_, '_>>| {
        let calls = std::cell::Cell::new(0);
        let prime = |x: &[f64]| {
            calls.set(calls.get() + 1);
            Some(f(x))
        };
        let mut x = [1.0, 1.0];
        let never = |_: &[f64]| false;
        inner_minimize_with_grad(
            &f,
            Some(&prime),
            &grad,
            &mut x,
            2,
            50,
            1e-8,
            None,
            None,
            None,
            &never,
            false,
            false,
            metric,
        );
        assert!(x.iter().all(|v| v.abs() < 1e-6), "{x:?}");
        calls.get()
    };
    assert_eq!(primed(None), 0);
    assert!(primed(Some(Metric::of(&metric))) > 0);
    // `inner_optimizer = lbfgs` runs without the metric it is offered. Mutation: ask only whether
    // one is offered -> red.
    let _lbfgs = crate::estimation::inner_optimizer::arm_inner_settings(
        crate::estimation::inner_optimizer::InnerSettings {
            mode: crate::types::InnerOptimizer::Lbfgs,
            warm: true,
        },
    );
    assert_eq!(primed(Some(Metric::of(&metric))), 0);
}

/// The worst entry of the lower triangle of `m` (column-major) off `want`, over the largest of `m`.
fn worst_gap(want: &[Vec<f64>], m: &[f64]) -> f64 {
    let n = want.len();
    // nan-ok: a NaN entry of `m` fails its own gap below
    let scale = m.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let mut worst = 0.0_f64;
    for j in 0..n {
        for i in j..n {
            let d = (want[i][j] - m[j * n + i]).abs() / scale;
            assert!(d.is_finite(), "entry ({i}, {j})");
            worst = worst.max(d);
        }
    }
    worst
}

/// Nor is it where a random effect reaches an `[odes]` condition, directly or through a state,
/// which is the same kink by another spelling; a switch at a fixed time, or one only a θ moves,
/// keeps it. Mutations: `random_effect_moves_an_ode_switch` false -> the first four rows; every
/// condition counted -> the last two.
#[test]
fn an_ode_switch_with_a_random_effect_takes_no_metric() {
    let s = load("warfarin", "warfarin").population.subjects.swap_remove(0);
    for (what, cl, x, rhs, moved) in [
        (
            "a hand-written lag",
            "1.0",
            "TVX * exp(ETA_X)",
            "if (TIME > X) -CL/V*central else 0",
            true,
        ),
        ("a threshold", "1.0", "TVX * exp(ETA_X)", "if (central > X) -CL/V*central else 0", true),
        ("a state's", "TVX * exp(ETA_X)", "2.0", "if (central > X) -CL/V*central else 0", true),
        ("a parameter's", "1.0", "TVX * exp(ETA_X)", "if (X > 1) -CL/V*central else 0", true),
        ("a fixed time", "TVX * exp(ETA_X)", "2.0", "if (TIME > 5) -CL/V*central else 0", false),
        ("a population lag", "1.0", "TVX", "if (TIME > X) -CL*exp(0*X)/V*central else 0", false),
    ] {
        let eta_elsewhere = if what == "a population lag" { " * exp(ETA_X)" } else { "" };
        let model = crate::parser::model_parser::parse_model_string(&format!(
            "[parameters]\n  theta TVX(0.8, 0.01, 10.0)\n  omega ETA_X ~ 0.09\n  sigma PROP ~ 0.1 (sd)\n\
             [individual_parameters]\n  CL = {cl}\n  X = {x}\n  V = 10.0{eta_elsewhere}\n\
             [structural_model]\n  ode(states=[central])\n[odes]\n  d/dt(central) = {rhs}\n\
             [scaling]\n  y = central/V\n[error_model]\n  DV ~ proportional(PROP)\n"
        ))
        .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(model.random_effect_moves_an_ode_switch(), moved, "{what}");
        let kick = crate::types::InnerKick::default();
        assert_eq!(serves_metric(&model, &s, true, kick), !moved, "{what}");
    }
}

/// The metric is not served where a random effect moves a dose time, whose crossing of an
/// observation is a kink of the objective, and is where it moves only what the dose carries.
/// Mutation: each clause of `random_effect_moves_a_dose_time` -> its row.
#[test]
fn a_dose_time_with_a_random_effect_takes_no_metric() {
    let cf = |p: &str, bind: &str| {
        format!(
            "[parameters]\n  theta TVX(0.8, 0.01, 10.0)\n  omega ETA_X ~ 0.09\n  sigma PROP ~ 0.1 (sd)\n\
             [individual_parameters]\n  CL = 1.0\n  V = 10.0\n  KA = 1.0\n  {p}\n\
             [structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA{bind})\n\
             [error_model]\n  DV ~ proportional(PROP)\n"
        )
    };
    let ode = |p: &str, input: &str| {
        format!(
            "[parameters]\n  theta TVX(0.8, 0.01, 10.0)\n  omega ETA_X ~ 0.09\n  sigma PROP ~ 0.1 (sd)\n\
             [individual_parameters]\n  CL = 1.0\n  V = 10.0\n  CV = 0.3\n  {p}\n\
             [structural_model]\n  ode(states=[central])\n\
             [odes]\n  d/dt(central) = {input} - CL/V*central\n[scaling]\n  y = central/V\n\
             [error_model]\n  DV ~ proportional(PROP)\n"
        )
    };
    let x = "TVX * exp(ETA_X)";
    let bolus = crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
    let infusion = crate::types::DoseEvent::new(0.0, 100.0, 1, 50.0, false, 0.0);
    let mut coded = bolus.clone();
    coded.rate_mode = crate::types::RateMode::ModeledDuration;
    let mut s = load("warfarin", "warfarin").population.subjects.swap_remove(0);
    for (what, src, dose, moved) in [
        ("a lag", cf(&format!("LAGTIME = {x}"), ", lagtime=LAGTIME"), &bolus, true),
        (
            "a lag through another",
            cf(&format!("Z = {x}\n  L = Z + 0.1"), ", lagtime=L"),
            &bolus,
            true,
        ),
        ("a lag without one", cf(&format!("L = TVX\n  Z = {x}"), ", lagtime=L"), &bolus, false),
        ("an indexed lag", ode(&format!("ALAG1 = {x}"), "0"), &bolus, true),
        ("a modeled duration", ode(&format!("D1 = {x}"), "0"), &coded, true),
        ("its parameter on a bolus", ode(&format!("D1 = {x}"), "0"), &bolus, false),
        ("the F of an infusion", ode(&format!("F1 = {x}"), "0"), &infusion, true),
        ("the F of a bolus", ode(&format!("F1 = {x}"), "0"), &bolus, false),
        ("the bare F of an infusion", cf(&format!("F = {x}"), ", f=F"), &infusion, true),
        ("a zero-order window", ode(&format!("DUR = {x}"), "zero_order(dur=DUR)"), &bolus, true),
        (
            "a route's lag",
            ode(&format!("L = {x}\n  MAT = 1.0"), "igd(mat=MAT, cv2=CV, lag=L)"),
            &bolus,
            true,
        ),
        ("a density's shape", ode(&format!("MAT = {x}"), "igd(mat=MAT, cv2=CV)"), &bolus, false),
    ] {
        let model = crate::parser::model_parser::parse_model_string(&src)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        s.doses = vec![dose.clone()];
        assert_eq!(model.random_effect_moves_a_dose_time(&s), moved, "{what}");
        let kick = crate::types::InnerKick::default();
        assert_eq!(serves_metric(&model, &s, true, kick), !moved, "{what}");
    }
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

/// The rule itself at `B = I`, for a mode at a distance `r` along an axis and a Newton step of
/// `t·r` towards it: `r < ½`, and the step ends nearer the mode than it began, `0 < t < 2`.
/// Never from below the mode. Mutations: any of the three conditions dropped -> red.
#[test]
fn a_search_leads_to_a_mode_its_newton_step_is_bound_to_approach() {
    let prior = [1.0, 0.0, 0.0, 1.0];
    let metric = |_: &[f64], h: &mut [f64]| {
        h.copy_from_slice(&prior);
        Some(&prior[..])
    };
    let leads = |r: f64, t: f64| {
        let (mut sm, zero, x) = (StructuredMetric::new(2), [0.0; 2], [1.0, 2.0]);
        let (g, mut d) = ([-t * r, 0.0], [0.0; 2]);
        assert!(sm.direction(&metric, &x, &zero, &zero, false, false, &g, &mut d));
        let mode = |nll: f64| Mode { at: vec![1.0 + r, 2.0], nll };
        assert!(!sm.leads_to(&x, 3.0, &g, &mode(3.0 + 1e-8)), "from below the mode");
        sm.leads_to(&x, 3.0, &g, &mode(3.0))
    };
    assert!(leads(0.49, 1.0) && !leads(0.51, 1.0));
    assert!(leads(0.1, 1.9) && !leads(0.1, 2.1));
    assert!(leads(0.1, 0.1) && !leads(0.1, -0.1));
}

/// `f = (x² − 1)²/4 + 2y²`, modes at `x = ±1`: a descent into a known mode's basin returns that
/// mode's own bits in fewer steps, and one into the other basin runs to its own mode.
/// A rule on the Newton decrement alone, `λ/(1 − λ)`, handed the descent the mode at `−1`: that
/// bound is vacuous as `λ` nears 1.
/// Mutation: drop the rule's gradient condition and its `½` -> red.
#[test]
fn a_descent_stops_at_a_known_mode_and_only_there() {
    let f = |x: &[f64]| 0.25 * (x[0] * x[0] - 1.0).powi(2) + 2.0 * x[1] * x[1];
    let grad = |x: &[f64]| vec![x[0] * (x[0] * x[0] - 1.0), 4.0 * x[1]];
    let prior = [0.1, 0.0, 0.0, 0.1];
    let metric = |x: &[f64], h: &mut [f64]| {
        h.copy_from_slice(&[2.0 * x[0] * x[0] + 0.1, 0.0, 0.0, 4.0]);
        Some(&prior[..])
    };
    let from = |start: [f64; 2], known: &[Mode]| {
        let mut x = start;
        let before = STEPS.get();
        let exit = inner_minimize_with_grad(
            &f,
            None,
            &grad,
            &mut x,
            2,
            100,
            1e-10,
            None,
            None,
            None,
            &|_| false,
            false,
            false,
            Some(Metric::of(&metric).after(known)),
        );
        assert_eq!(exit, InnerExit::Converged);
        (x, STEPS.get() - before)
    };
    let run = |known: &[Mode]| from([0.4, 0.6], known);
    let (own, steps) = run(&[]);
    assert!((own[0] - 1.0).abs() < 1e-9 && own[1].abs() < 1e-9, "{own:?}");
    let mode = |at: [f64; 2]| Mode { nll: f(&at), at: at.to_vec() };
    let (other, near) = (mode([-1.0, 0.0]), mode([1.0 + 1e-11, 0.0]));
    let (end, short) = run(&[other.clone(), near.clone()]);
    assert_eq!(end[..], near.at[..]);
    assert!(short < steps, "{short} of {steps} steps");
    assert_eq!(run(&[other]), (own, steps));
    // An earlier descent stopped short, at `x = 0.9`. One that is already lower, on the far side of
    // the bottom, heads towards that point and must not be put back on it.
    // Mutation: drop the rule's comparison of the objectives -> 0.9.
    let (end, _) = from([1.06, 0.0], &[mode([0.9, 0.0])]);
    assert!((end[0] - 1.0).abs() < 1e-9, "{end:?}");
}

/// Only a certified end is a mode to stop at, and one is kept once.
#[test]
fn an_uncertified_end_is_no_known_mode() {
    let mut known = Vec::new();
    for exit in [InnerExit::Failed, InnerExit::Stuck, InnerExit::KinkStall] {
        note_mode(&mut known, exit, &[0.5], 2.0);
    }
    assert!(known.is_empty());
    note_mode(&mut known, InnerExit::Converged, &[0.5], 2.0);
    note_mode(&mut known, InnerExit::Converged, &[0.5], 2.0);
    assert_eq!(known, [Mode { at: vec![0.5], nll: 2.0 }]);
}

/// The whole multi-start gives every subject the mode it gives when each descent runs to its own
/// end, on fewer steps: the screen and the axis scan, with and without occasions.
/// Mutations: leave `known` out of the screen's or either axis scan's descents, or the primary's mode out of `known` -> a count.
#[test]
fn the_multi_start_finds_the_same_modes_on_fewer_steps() {
    // Steps measured with the rule; the slack is for another platform's rounding.
    let mut out = Vec::new();
    for (name, data, scan_all, measured) in [
        ("warfarin", "warfarin", false, 539),
        ("warfarin", "warfarin", true, 1152),
        ("mm_oral", "mm_oral", false, 627),
        ("two_cpt_oral_cov", "two_cpt_oral_cov", true, 2106),
        ("kpd_nonlinear_a50", "kpd_nonlinear_a50", false, 261),
        ("warfarin_iov", "warfarin_iov", true, 1130),
    ] {
        let mut prep = load(name, data);
        prep.population.subjects.truncate(8);
        if scan_all {
            // Records with covariates of their own put every coordinate in the axis scan.
            for s in &mut prep.population.subjects {
                s.obs_covariates = vec![s.covariates.clone(); s.obs_times.len()];
            }
        }
        let (model, params) = (&prep.parsed.model, &prep.init_params);
        let options = crate::types::FitOptions::default();
        let solve = |forget: bool| {
            FORGET.set(forget);
            let before = STEPS.get();
            let ends: Vec<_> = prep
                .population
                .subjects
                .iter()
                .map(|s| find_ebe_for_stage(model, s, params, 200, 1e-8, None, None, 2, &options))
                .map(|e| (e.nll, e.eta))
                .collect();
            FORGET.set(false);
            (ends, STEPS.get() - before)
        };
        let ((full, all), (short, fewer)) = (solve(true), solve(false));
        let mut worst = 0.0_f64;
        for ((l0, e0), (l1, e1)) in full.iter().zip(&short) {
            let d = (l0 - l1).abs().max((e0 - e1).amax());
            assert!(l0.is_finite() && l1.is_finite() && d.is_finite());
            worst = worst.max(d);
        }
        eprintln!("{name} {scan_all}: {fewer} of {all} steps, worst {worst:.1e}");
        assert!(worst < 1e-6, "{name}: {worst:e}");
        out.push((name, fewer, measured, all));
    }
    assert!(out.iter().all(|(_, n, m, all)| *n <= m + m / 50 && 4 * n < 3 * all), "{out:?}");
}

/// A `[covariate_nn]` model takes the metric, though the Gauss-Newton *seed* is declined there
/// (`inner_seed_declined`, #1474): seeded, this fit put 23 of 30 subjects in prior-unlikely modes
/// and stalled about 950 OFV above its optimum. The metric is rebuilt at every step and learns
/// the remainder `S`. From three starts it ends where the plain search does; measured
/// -1173.5597 in all six fits, no |eta| over 1.5, 81-133 outer iterations against 114-166.
#[cfg(feature = "nn")]
#[test]
fn a_covariate_nn_fit_reaches_the_same_optimum_with_the_metric() {
    let file = std::fs::read_to_string("tests/nn_fit_convergence.rs").unwrap();
    let src = file.split("r#\"").nth(1).and_then(|t| t.split("\"#").next()).expect("the model");
    let data = std::path::Path::new("data/two_cpt_oral_cov.csv");
    let pop = crate::read_nonmem_csv(data, Some(&["WT", "CRCL"]), None).unwrap();
    for scale in [1.0, 0.8, 1.2] {
        let ofv = |plain: bool| {
            let parsed = crate::parser::model_parser::parse_full_model(src).unwrap();
            let kick = crate::types::InnerKick::default();
            assert!(serves_metric(&parsed.model, &pop.subjects[0], true, kick), "the premise");
            let mut start = parsed.model.default_params.clone();
            start.theta.iter_mut().for_each(|t| *t *= scale);
            let _plain = plain.then(plain_metric);
            let fit = crate::fit(&parsed.model, &pop, &start, &parsed.fit_options).unwrap();
            for s in &fit.subjects {
                assert!(s.eta.iter().all(|e| e.abs() < 1.5), "{}: {:?}", s.id, s.eta);
            }
            fit.ofv
        };
        let (metric, plain) = (ofv(false), ofv(true));
        assert!((metric - plain).abs() < 1e-3, "start x{scale}: {metric} against {plain}");
    }
}

/// Four rows a pass are one row a pass, bit for bit, whatever is left over at the end.
/// Mutation: what is left over dropped.
#[test]
fn rank_one_updates_four_at_a_time_are_the_single_ones() {
    for (n, rows) in [(1, 5), (3, 4), (6, 11), (7, 2), (4, 0)] {
        let g: Vec<Vec<f64>> = (0..rows)
            .map(|r| (0..n).map(|i| ((3 * r + 7 * i + 1) as f64).sin()).collect())
            .collect();
        let start: Vec<f64> = (0..n * n).map(|i| (i as f64 * 0.37).cos()).collect();
        let (mut one, mut four) = (start.clone(), start);
        let mut sum = RankOnes::default();
        for (r, g) in g.iter().enumerate() {
            let w = 0.3 + r as f64;
            rank_one(&mut one, w, g);
            sum.add(&mut four, w, g);
        }
        sum.end(&mut four);
        let bits = |h: &[f64]| h.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&one), bits(&four), "{n} effects, {rows} rows");
    }
}
