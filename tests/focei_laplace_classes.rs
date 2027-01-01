//! FOCEI and Laplace on every model class that once was refused: each combination's fit at a
//! fixed point gives an objective its per-subject terms add up to, an analytic gradient equal to
//! differences of that objective, and a covariance matrix that is the inverse of its Hessian.
//!
//! Differences go through the public `fit()` at `outer_maxiter = 0`, which re-solves every mode,
//! so the comparison covers the mode's response as well.
#![cfg(feature = "survival")]

use ferx_core::api::read_population_for;
use ferx_core::estimation::parameterization::{pack_params, packed_fixed_mask, unpack_params};
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::{
    CompiledModel, EstimationMethod, FitOptions, FitResult, OmegaMatrix, Population,
};
use ferx_core::{SimOutcome, SimulateOptions, SimulationResult};
use nalgebra::DMatrix;

struct Case {
    model: CompiledModel,
    pop: Population,
    options: FitOptions,
    /// Outer iterations before the checks: where they are made.
    steps: usize,
    /// Whether the objective has the second derivative the covariance step takes.
    smooth: bool,
    /// The step of the gradient's differences.
    h: f64,
}

/// Parses `model` and reads `csv` as a fit of the pair does.
fn case(model: &str, csv: &str) -> Case {
    let parsed = parse_full_model(model).unwrap_or_else(|e| panic!("{e}\n{model}"));
    let dir = tempfile::tempdir().expect("a directory");
    let path = dir.path().join("data.csv");
    std::fs::write(&path, csv).expect("writes");
    let iov = parsed.fit_options.iov_column.clone();
    let (pop, _) = read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        path.to_str().expect("utf-8"),
        None,
        iov.as_deref(),
        None,
        &[],
    )
    .unwrap_or_else(|e| panic!("{e}\n{csv}"));
    let options = FitOptions {
        outer_maxiter: 0,
        inner_maxiter: 500,
        inner_tol: 1e-12,
        run_covariance_step: false,
        verbose: false,
        threads: Some(1),
        ..parsed.fit_options
    };
    Case { model: parsed.model, pop, options, steps: 1, smooth: true, h: 1e-3 }
}

impl Case {
    /// The fit after `steps` outer iterations from `x`, or from the declared values.
    fn run(
        &self, method: EstimationMethod, n_agq: usize, x: Option<&[f64]>, steps: usize,
    ) -> FitResult {
        let p = &self.model.default_params;
        let start = x.map_or_else(|| p.clone(), |x| unpack_params(x, p));
        let options = FitOptions {
            method,
            n_agq,
            interaction: true,
            outer_maxiter: steps,
            run_covariance_step: steps > 0 && self.smooth,
            npde_nsim: if steps > 0 { 100 } else { 0 },
            ..self.options.clone()
        };
        ferx_core::fit(&self.model, &self.pop, &start, &options)
            .unwrap_or_else(|e| panic!("{method:?}: {e}"))
    }

    fn at(&self, method: EstimationMethod, n_agq: usize, x: Option<&[f64]>) -> FitResult {
        self.run(method, n_agq, x, 0)
    }

    /// The checks of the module docs, `tol` relative to the size of what is compared.
    fn check(&self, name: &str, method: EstimationMethod, n_agq: usize, tol: f64) -> FitResult {
        let name = format!("{name}, {method:?} at {n_agq}");
        let r = self.run(method, n_agq, None, self.steps);
        assert!(r.ofv.is_finite() && r.ofv.abs() < 1e10, "{name}: {}", r.ofv);
        let fallback = |w: &&String| w.contains("finite-difference") || w.contains("finite diff");
        assert_eq!(r.warnings.iter().find(fallback), None, "{name}");
        if self.model.mixture.is_none() {
            let sum: f64 = r.subjects.iter().map(|s| s.ofv_contribution).sum();
            assert!((sum - r.ofv).abs() <= 1e-9 * r.ofv.abs().max(1.0), "{name}: {sum} {}", r.ofv);
        }
        for s in &r.subjects {
            // The NPDE of a subject with an M3 row is blank by design (#3573), its NPD is not.
            let scores = if s.cens.iter().any(|&c| c != 0) { &s.npd } else { &s.npde };
            let quantified = s.cens.iter().zip(scores).filter(|(&c, _)| c == 0);
            let missing = quantified.filter(|(_, v)| !v.is_finite()).count();
            assert!(!scores.is_empty() && missing == 0, "{name}: {missing} rows without a score");
            let residuals = s.cwres.iter().chain(&s.iwres).filter(|v| !v.is_nan());
            let all_censored = s.cens.iter().all(|&c| c != 0);
            assert!(all_censored || residuals.count() > 0, "{name}: no residual");
        }
        let p = &self.model.default_params;
        let x = r.packed_estimate.clone().unwrap_or_else(|| {
            // A fit in normal scores reports its estimates, not a point of its own.
            let mut at = p.clone();
            at.theta.clone_from(&r.theta);
            at.sigma.values.clone_from(&r.sigma);
            let names = at.omega.eta_names.clone();
            at.omega = OmegaMatrix::from_matrix(r.omega.clone(), names, at.omega.diagonal);
            pack_params(&at)
        });
        let free: Vec<usize> = (0..x.len()).filter(|&k| !packed_fixed_mask(p)[k]).collect();
        let value = |moves: &[(usize, f64)]| {
            let mut y = x.clone();
            moves.iter().for_each(|&(k, h)| y[k] += h);
            self.at(method, n_agq, Some(&y)).ofv
        };
        let g = r.final_gradient.as_ref().unwrap_or_else(|| panic!("{name}: no gradient"));
        let (mut worst, mut bad) = (0.0f64, Vec::new());
        for &k in &free {
            let d = |h: f64| (value(&[(k, h)]) - value(&[(k, -h)])) / (2.0 * h);
            let fd = (4.0 * d(self.h) - d(2.0 * self.h)) / 3.0;
            let gap = (g[k] - fd).abs() / (1.0 + fd.abs());
            if !(gap <= tol) {
                bad.push(format!("coordinate {k}: {} against {fd}", g[k]));
            }
            assert!(gap.is_finite(), "{name}: coordinate {k}");
            worst = worst.max(gap);
        }
        assert!(bad.is_empty(), "{name}: {bad:#?}");
        println!("{name}: ofv {:.6}, gradient {worst:.1e}", r.ofv);
        if let Some(cov) = r.covariance_matrix.as_ref().filter(|_| self.smooth) {
            let n = free.len();
            let h = 3e-4;
            let mut hessian = DMatrix::zeros(n, n);
            for a in 0..n {
                for b in 0..=a {
                    let mixed = |s: f64, t: f64| value(&[(free[a], s * h), (free[b], t * h)]);
                    let of_signs = mixed(1.0, 1.0) - mixed(1.0, -1.0) - mixed(-1.0, 1.0);
                    hessian[(a, b)] = (of_signs + mixed(-1.0, -1.0)) / (4.0 * h * h);
                    hessian[(b, a)] = hessian[(a, b)];
                }
            }
            if hessian.clone().cholesky().is_none() {
                println!("{name}: the Hessian is not positive definite here");
                return r;
            }
            let small = cov.select_rows(&free).select_columns(&free);
            let unit = small * hessian * 0.5;
            let gap = (&unit - DMatrix::identity(n, n)).amax();
            println!("{name}: covariance x Hessian - 1: {gap:.1e}");
            if gap > 1e3 * tol {
                println!("{name}: {unit:.4}");
            }
            assert!(gap <= 1e3 * tol, "{name}: {gap:e}");
        } else {
            println!("{name}: no covariance: {:?}", r.warnings);
        }
        r
    }

    fn both(&self, name: &str, tol: f64) {
        self.check(name, EstimationMethod::FoceI, 1, tol);
        self.check(name, EstimationMethod::Laplace, 1, tol);
    }
}

/// A standard normal number, the same for the same `i`.
fn normal(i: usize) -> f64 {
    let uniform = |i: usize| ((i as f64 * 12.9898).sin() * 43758.5453).fract().abs();
    (-2.0 * uniform(i).ln()).sqrt() * (2.0 * std::f64::consts::PI * uniform(i + 7919)).cos()
}

/// Rows of `n` subjects of an IV bolus of 100, `occasions` of them 24 h apart, with `extra`
/// columns; `rows` appends a subject's own.
fn iv_csv(
    n: usize, occasions: usize, extra: &str, cells: impl Fn(usize, usize, usize) -> String,
    rows: impl Fn(usize) -> String,
) -> String {
    let mut out = format!("ID,TIME,AMT,EVID,MDV,CMT,DV{extra}\n");
    let mut k = 0;
    for id in 1..=n {
        // The effects of the tests' models at their declared variances.
        let effect = |sd: f64, i: usize| sd * normal(i);
        let v = 50.0 * effect(0.2, 100 + id).exp();
        for occ in 0..occasions {
            let t0 = 24.0 * occ as f64;
            out += &format!("{id},{t0},100,1,1,1,0{}\n", cells(id, occ, 0));
            let level = effect(0.17, 1000 + 10 * id + occ / 2) + effect(0.14, 2000 + 10 * id + occ);
            let of_occasion = if occasions > 1 { level } else { 0.0 };
            let cl = 5.0 * (effect(0.3, id) + of_occasion).exp();
            let mut residual = 0.14 * normal(5000 + k);
            for (j, dt) in [0.5, 1.5, 3.0, 5.0, 8.0, 12.0].into_iter().enumerate() {
                k += 1;
                residual = 0.4 * residual + 0.13 * normal(5000 + k);
                let dv = 100.0 / v * (-cl / v * dt).exp() * (1.0 + residual);
                out += &format!("{id},{},0,0,0,1,{dv:.6}{}\n", t0 + dt, cells(id, occ, j + 1));
            }
        }
        out += &rows(id);
    }
    out
}

/// `csv` with an additive error of variance 0.01 on its concentrations, for the models that
/// estimate one.
fn noisy(csv: &str) -> String {
    let row = |(i, line): (usize, &str)| {
        let mut f: Vec<String> = line.split(',').map(String::from).collect();
        if f[3] == "0" && f[5] == "1" && f[1] != "0" {
            let dv: f64 = f[6].parse().expect("a number");
            f[6] = format!("{:.6}", dv + 0.1 * normal(9000 + i));
        }
        f.join(",") + "\n"
    };
    csv.lines().enumerate().map(row).collect()
}

const NONE: fn(usize) -> String = |_| String::new();

/// `[parameters]` lines, the CL and V equations, extra `[error_model]` lines and blocks.
fn iv(parameters: &str, cl: &str, v: &str, error: &str, blocks: &str) -> String {
    format!(
        "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 1.0, 500.0)\n{parameters}\
         [individual_parameters]\n  CL = {cl}\n  V = {v}\n[structural_model]\n  \
         pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n{error}{blocks}"
    )
}

const PROP: &str = "  sigma PROP ~ 0.02\n";
const AR1: &str = "  DV ~ proportional(PROP)\n  correlation ar1(RHO) by ID\n";
const RHO: &str = "  theta RHO(0.4, -0.9, 0.9)\n";
const ETAS: &str = "  omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n";
const BLOCK: &str = "  block_sigma (PROP, ADD) = [0.02, 0.001, 0.01]\n";
const COMBINED: &str = "  DV ~ combined(PROP, ADD)\n";
const KAPPA: &str = "  kappa K_CL ~ 0.02\n";
const LEVELS: &str = "  level STUDY by STUDY in ID\n  level ARM by ARM in STUDY\n  \
                      kappa K_ST ~ 0.03 at STUDY\n  kappa K_ARM ~ 0.02 at ARM\n";
const IOV: &str = "[fit_options]\n  iov_column = OCC\n";
const CL: &str = "TVCL * exp(ETA_CL)";
const CL_NESTED: &str = "TVCL * exp(ETA_CL + K_ST + K_ARM)";
const V: &str = "TVV * exp(ETA_V)";
const FREM: &str = "  theta TV_WT(70.0, 10.0, 200.0)\n  block_omega (ETA_CL, ETA_V, ETA_WT) = \
                    [0.09, 0.0, 0.04, 0.3, 0.1, 90.0]\n";
const EPSCOV: &str = "  sigma EPSCOV ~ 0.01 FIX\n";
const FREM_OPTIONS: &str =
    "[fit_options]\n  frem_predictions = TV_WT/ETA_WT:100\n  frem_sigma = EPSCOV\n";
const MIXTURE: &str = "[mixture]\n  nsub = 2\n  logit(1) = MIXL\n";
const CLASSES: &str = "  theta TVCL2(9.0, 0.1, 50.0)\n  theta MIXL(0.3, -5.0, 5.0)\n";
const CL_CLASSES: &str = "if (MIXNUM == 1) TVCL * exp(ETA_CL) else TVCL2 * exp(ETA_CL)";

fn occ(_: usize, occ: usize, _: usize) -> String {
    format!(",{}", occ + 1)
}

/// Two studies of two arms, a cell per occasion.
fn cells(_: usize, occ: usize, _: usize) -> String {
    format!(",{},{}", occ / 2 + 1, occ % 2 + 1)
}

fn wt(id: usize) -> String {
    format!("{id},0,0,0,0,1,{:.3},100\n", 70.0 + 9.5 * normal(id + 40))
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn laplace_with_a_correlation_line() {
    let csv = iv_csv(12, 1, "", |_, _, _| String::new(), NONE);
    let c = case(&iv(&format!("{RHO}{ETAS}{PROP}"), CL, V, AR1, ""), &csv);
    c.check("ar1", EstimationMethod::Laplace, 1, 1e-6);
    c.check("ar1", EstimationMethod::Laplace, 3, 1e-6);
    c.check("ar1", EstimationMethod::FoceI, 3, 1e-6);
    let csv = iv_csv(12, 2, ",OCC", occ, NONE);
    let line = AR1.replace("by ID", "by OCC");
    let cl = "TVCL * exp(ETA_CL + K_CL)";
    let c = case(&iv(&format!("{RHO}{ETAS}{KAPPA}{PROP}"), cl, V, &line, IOV), &csv);
    c.check("ar1 and occasions", EstimationMethod::Laplace, 1, 1e-6);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn laplace_with_block_sigma_and_occasions() {
    let csv = noisy(&iv_csv(12, 2, ",OCC", occ, NONE));
    let cl = "TVCL * exp(ETA_CL + K_CL)";
    let c = case(&iv(&format!("{ETAS}{KAPPA}{BLOCK}"), cl, V, COMBINED, IOV), &csv);
    c.check("block_sigma and occasions", EstimationMethod::Laplace, 1, 1e-6);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn laplace_with_nested_levels() {
    let csv = iv_csv(12, 4, ",STUDY,ARM", cells, NONE);
    let plain = "  DV ~ proportional(PROP)\n";
    let c = case(&iv(&format!("{ETAS}{LEVELS}{PROP}"), CL_NESTED, V, plain, ""), &csv);
    c.check("nested", EstimationMethod::Laplace, 1, 1e-6);
    let line = AR1.replace("by ID", "by ARM");
    let c = case(&iv(&format!("{RHO}{ETAS}{LEVELS}{PROP}"), CL_NESTED, V, &line, ""), &csv);
    c.check("nested and ar1", EstimationMethod::Laplace, 1, 1e-6);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn nested_levels_with_frem_and_with_a_mixture() {
    let plain = "  DV ~ proportional(PROP)\n";
    let frem_cells = |id, occ, j| format!(",0{}", cells(id, occ, j));
    let csv = iv_csv(12, 4, ",FREMTYPE,STUDY,ARM", frem_cells, |id| {
        wt(id).replace(",100\n", ",100,1,1\n")
    });
    let p = format!("{FREM}{LEVELS}{PROP}{EPSCOV}");
    case(&iv(&p, CL_NESTED, V, plain, FREM_OPTIONS), &csv).both("nested and FREM", 1e-6);
    let csv = iv_csv(12, 4, ",STUDY,ARM", cells, NONE);
    let cl = CL_CLASSES.replace("ETA_CL", "ETA_CL + K_ST + K_ARM");
    let p = format!("{CLASSES}{ETAS}{LEVELS}{PROP}");
    case(&iv(&p, &cl, V, plain, MIXTURE), &csv).both("nested and mixture", 1e-6);
    // The data have one class: the covariance step needs the other's parameters held.
    let held = p.replace("(9.0, 0.1, 50.0)", "(9.0) FIX").replace("(0.3, -5.0, 5.0)", "(0.3) FIX");
    case(&iv(&held, &cl, V, plain, MIXTURE), &csv).both("nested and mixture, held", 1e-6);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_correlated_residual_with_frem_rows() {
    let csv = iv_csv(12, 1, ",FREMTYPE", |_, _, _| ",0".into(), wt);
    let c = case(&iv(&format!("{RHO}{FREM}{PROP}{EPSCOV}"), CL, V, AR1, FREM_OPTIONS), &csv);
    c.both("ar1 and FREM", 1e-6);
    let within = iv(&format!("{FREM}{BLOCK}{EPSCOV}"), CL, V, COMBINED, FREM_OPTIONS);
    let c = case(&within, &noisy(&csv));
    c.both("block_sigma and FREM", 1e-6);
    let ruv = format!("{RHO}{FREM}  omega ETA_RUV ~ 0.05\n{PROP}{EPSCOV}");
    let scaled = format!("{AR1}  iiv_on_ruv = ETA_RUV\n");
    case(&iv(&ruv, CL, V, &scaled, FREM_OPTIONS), &csv)
        .both("ar1, FREM and a residual scale", 1e-6);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_correlated_residual_with_a_mixture() {
    let csv = iv_csv(12, 1, "", |_, _, _| String::new(), NONE);
    let p = format!("{RHO}{CLASSES}{ETAS}{PROP}");
    case(&iv(&p, CL_CLASSES, V, AR1, MIXTURE), &csv).both("ar1 and mixture", 1e-6);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_correlated_residual_beside_events() {
    let event = |id: usize| format!("{id},{},0,0,0,3,{}\n", 2 + 3 * (id % 7), id % 2);
    let csv = iv_csv(12, 1, "", |_, _, _| String::new(), event);
    let hazard = "[event_model]\n  cmt = 3\n  hazard = H0 * exp(BETA * central / V)\n";
    let p = format!("  theta TVH0(0.05, 0.001, 1.0)\n  theta TVBETA(0.3) FIX\n{ETAS}");
    let v = format!("{V}\n  H0 = TVH0\n  BETA = TVBETA");
    let ode = |parameters: String, error: &str, csv: &str| {
        let blocks = format!("{DRIFT}[scaling]\n  obs_scale = V\n{hazard}{TIGHT}");
        let model = iv(&parameters, CL, &v, error, &blocks);
        case(
            &model.replace("pk one_cpt_iv(cl=CL, v=V)", "ode(obs_cmt=central, states=[central])"),
            csv,
        )
    };
    ode(format!("{RHO}{p}{PROP}"), AR1, &csv).both("ar1 and events", 1e-6);
    // Far enough on for a positive definite Hessian.
    let c = ode(format!("{p}{BLOCK}"), COMBINED, &noisy(&csv));
    Case { steps: 12, ..c }.both("block_sigma and events", 1e-6);
}

#[test]
fn a_quadrature_readout_of_a_mixture_is_the_class_marginal() {
    let csv = iv_csv(12, 1, "", |_, _, _| String::new(), NONE);
    let p = format!("{CLASSES}{ETAS}{PROP}");
    let c = case(&iv(&p, CL_CLASSES, V, "  DV ~ proportional(PROP)\n", MIXTURE), &csv);
    let laplace = c.at(EstimationMethod::Laplace, 3, None);
    let options = FitOptions {
        agq_eval_only: true,
        method: EstimationMethod::Laplace,
        n_agq: 3,
        ..c.options.clone()
    };
    let read = ferx_core::fit(&c.model, &c.pop, &c.model.default_params, &options).expect("fits");
    assert_eq!(read.ofv.to_bits(), laplace.ofv.to_bits());
    assert!(read.subjects.iter().all(|s| s.mixest.is_some()));
}

const TIGHT: &str = "[fit_options]\n  ode_reltol = 1e-11\n  ode_abstol = 1e-11\n";
const DRIFT: &str = "[odes]\n  d/dt(central) = -(CL / V) * central\n";

/// [`iv`] on its ODE, with the process noise `q` when given. The amount it observes says
/// nothing about V beside CL, so that is held.
fn sde(parameters: &str, error: &str, q: Option<f64>) -> String {
    let noise = q.map_or(String::new(), |q| format!("[diffusion]\n  central ~ {q}\n"));
    iv(parameters, CL, V, error, &format!("{DRIFT}{noise}{TIGHT}"))
        .replace("TVV(50.0, 1.0, 500.0)", "TVV(50.0) FIX")
        .replace("pk one_cpt_iv(cl=CL, v=V)", "ode(obs_cmt=central, states=[central])")
}

/// The filter conditions each record's residual on the ones before it. Without process noise
/// that is the fit of the dense `R`, at correlation 0 the filter of independent residuals.
/// A steady-state dose replaces the state, so what the records before it said of the state is
/// gone, and only the residuals still correlate across it. The records are close together: the
/// filter's covariance step is of second order in the time between them.
/// Dies under: the state's covariance with the earlier innovations kept across the dose.
#[test]
fn a_steady_state_dose_ends_the_states_memory() {
    let (times, dose) = ([0.002f64, 0.005, 0.01, 0.013, 0.016, 0.025], 0.012);
    let dv = [1.9, 1.2, 1.5, 1.4, 1.9, 0.9];
    let mut csv = String::from("ID,TIME,AMT,EVID,MDV,CMT,DV,SS,II\n1,0,2,1,1,1,0,0,0\n");
    for (t, y) in times.iter().zip(dv) {
        if *t == 0.013 {
            csv += &format!("1,{dose},2,1,1,1,0,1,12\n");
        }
        csv += &format!("1,{t},0,0,0,1,{y},0,0\n");
    }
    let (k, q, s2, rho) = (0.8, 30.0, 0.05, 0.7f64);
    let p = format!(
        "  theta RHO({rho}, 0.0, 0.9)\n  omega ETA_CL ~ 1e-14 FIX\n  \
         omega ETA_V ~ 1e-14 FIX\n  sigma ADD ~ {s2}\n"
    );
    let line = "  DV ~ additive(ADD)\n  correlation ar1(RHO) by ID\n";
    let model = sde(&p, line, Some(q)).replace("TVCL(5.0,", "TVCL(40.0,");
    let got = case(&model, &csv).at(EstimationMethod::FoceI, 1, None).ofv;
    let after = |t: f64| t > dose;
    let v = DMatrix::from_fn(6, 6, |i, j| {
        let (s, t) = (times[i], times[j]);
        let start = if after(s) { 0.0 } else { (-k * (t + s)).exp() };
        let state = q / (2.0 * k) * ((-k * (t - s).abs()).exp() - start);
        (if after(s) == after(t) { state } else { 0.0 }) + s2 * rho.powi(i.abs_diff(j) as i32)
    });
    let r = nalgebra::DVector::from_fn(6, |i, _| {
        let steady = 2.0 / (1.0 - (-k * 12.0f64).exp());
        let since = if after(times[i]) { times[i] - dose } else { times[i] };
        dv[i] - if after(times[i]) { steady } else { 2.0 } * (-k * since).exp()
    });
    let l = v.cholesky().expect("positive definite");
    let want = r.dot(&l.solve(&r)) + 2.0 * l.l().diagonal().map(f64::ln).sum();
    println!("across a steady-state dose: {:.1e}", got - want);
    // Measured 1e-5; with the memory kept the value is 0.030 off.
    assert!((got - want).abs() <= 1e-4, "{got} against {want}");
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_correlated_residual_under_process_noise() {
    let csv = iv_csv(12, 1, "", |_, _, _| String::new(), NONE).replace(",100,1,1,1,", ",2,1,1,1,");
    let method = EstimationMethod::FoceI;
    let p = format!("{RHO}{ETAS}{PROP}");
    let plain = sde(&format!("{ETAS}{PROP}"), "  DV ~ proportional(PROP)\n", Some(0.01));
    case(&plain, &csv).both("process noise alone", 1e-6);
    for kind in ["ar1", "car1", "cs"] {
        let p = if kind == "ar1" { p.clone() } else { p.replace("-0.9, 0.9", "0.0, 0.9") };
        let line = AR1.replace("ar1", kind);
        let c = case(&sde(&p, &line, Some(0.01)), &csv);
        c.both(&format!("{kind} and process noise"), 1e-6);
        // Laplace's exact Hessian: FOCEI's Gauss-Newton form is one of the filter's rows, which
        // is not the dense covariance's where the residual variance moves with the prediction.
        let ofv = |q| case(&sde(&p, &line, q), &csv).at(EstimationMethod::Laplace, 1, None).ofv;
        let (still, dense) = (ofv(Some(1e-14)), ofv(None));
        println!("{kind}: without process noise {:.1e}", still - dense);
        assert!((still - dense).abs() <= 1e-6, "{kind}: {still} against {dense}");
    }
    let zero = p.replace("RHO(0.4, -0.9, 0.9)", "RHO(1e-13, -0.9, 0.9)");
    let near = case(&sde(&zero, AR1, Some(0.01)), &csv).at(method, 1, None).ofv;
    let plain = case(&plain, &csv).at(method, 1, None).ofv;
    assert!((near - plain).abs() <= 1e-9, "{near} against {plain}");
}

/// Against the joint normal density of the records of `dX = -k X dt + sqrt(q) dW` with correlated
/// additive residuals, `Cov(X_s, X_t) = q/(2k) (e^{-k|t-s|} - e^{-k(t+s)})`, at negligible random
/// effects. The process noise and the correlation are both large, so an update leaves the state's
/// error correlated with the next residual. The elimination is slow because the filter's covariance
/// step has a relative error of `(k h)^2/12`.
#[test]
fn a_correlated_residual_under_process_noise_is_the_joint_density() {
    let times = [0.004, 0.009, 0.011, 0.02, 0.028, 0.045];
    let dv = [1.9, 2.3, 2.2, 1.6, 1.4, 2.6];
    let mut csv = String::from("ID,TIME,AMT,EVID,MDV,CMT,DV\n1,0,2,1,1,1,0\n");
    times.iter().zip(dv).for_each(|(t, y)| csv += &format!("1,{t},0,0,0,1,{y}\n"));
    let (k, q, s2) = (0.1 / 50.0, 8.0, 0.05);
    for (kind, rho) in [("ar1", 0.8f64), ("car1", 1e-8), ("cs", 0.8)] {
        let p = format!(
            "  theta RHO({rho}, 0.0, 0.9)\n  omega ETA_CL ~ 1e-14 FIX\n  \
             omega ETA_V ~ 1e-14 FIX\n  sigma ADD ~ {s2}\n"
        );
        let line = format!("  DV ~ additive(ADD)\n  correlation {kind}(RHO) by ID\n");
        let model = sde(&p, &line, Some(q)).replace("TVCL(5.0, 0.1,", "TVCL(0.1, 0.01,");
        let c = case(&model, &csv);
        let got = c.at(EstimationMethod::FoceI, 1, None).ofv;
        let v = DMatrix::from_fn(6, 6, |i, j| {
            let (s, t): (f64, f64) = (times[i], times[j]);
            let state = q / (2.0 * k) * ((-k * (t - s).abs()).exp() - (-k * (t + s)).exp());
            let lag = match kind {
                "ar1" => i.abs_diff(j) as f64,
                "car1" => (t - s).abs(),
                _ => (i != j) as u8 as f64,
            };
            state + s2 * rho.powf(lag)
        });
        let r = nalgebra::DVector::from_fn(6, |i, _| dv[i] - 2.0 * (-k * times[i]).exp());
        let l = v.cholesky().expect("positive definite");
        let want = r.dot(&l.solve(&r)) + 2.0 * l.l().diagonal().map(f64::ln).sum();
        println!("{kind}, joint density: {:.1e}", got - want);
        assert!((got - want).abs() <= 1e-9, "{kind}: {got} against {want}");
    }
}

/// [`iv_csv`] with a `CENS` column: the rows below the limit `at`, and with `high` also those
/// above it.
fn censored(csv: &str, at: f64, high: Option<f64>) -> String {
    let mut out = String::new();
    for (i, line) in csv.lines().enumerate() {
        let dv = line.split(',').nth(6).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
        let dose = line.split(',').nth(3) == Some("1");
        let row = |v: f64| {
            let mut cells: Vec<String> = line.split(',').map(str::to_string).collect();
            cells[6] = v.to_string();
            cells.join(",")
        };
        out += &match high {
            _ if i == 0 => format!("{line},CENS\n"),
            _ if dose => format!("{line},0\n"),
            _ if dv < at => format!("{},1\n", row(at)),
            Some(h) if dv > h => format!("{},-1\n", row(h)),
            _ => format!("{line},0\n"),
        };
    }
    out
}

const M3: &str = "[fit_options]\n  bloq_method = m3\n";

/// The likelihood of a row that is only known to lie below the limit is the integral of its
/// density there. So the fit with the censored rows `S` is the integral over one row of `S` of
/// the fits that quantify it, from the dense likelihood of no censored row at all upward. The
/// random effects are held near zero, where FOCEI is the likelihood itself.
/// Dies under: a censored row not conditioned on the quantified ones, or on the wrong ones.
#[test]
fn a_censored_row_is_the_integral_over_its_values() {
    const LIMIT: f64 = 1.25;
    let base = iv_csv(1, 1, "", |_, _, _| String::new(), NONE);
    let rows: Vec<&str> = base.lines().collect();
    let none = ETAS.replace("0.09", "1e-10 FIX").replace("0.04", "1e-10 FIX");
    let two = format!("  theta RHO(0.6, 0.0, 0.9)\n{none}{PROP}  sigma ADD ~ 0.03\n");
    let one = format!("  theta RHO(0.6, 0.0, 0.9)\n{none}{PROP}");
    let combined = AR1.replace("proportional(PROP)", "combined(PROP, ADD)");
    let block = format!("{none}  block_sigma (PROP, ADD) = [0.02, 0.012, 0.03]\n");
    for (name, parameters, error) in [
        ("ar1", &one, AR1.to_string()),
        ("cs", &one, AR1.replace("ar1", "cs")),
        ("ar1, two sigmas", &two, combined.clone()),
        ("cs, two sigmas", &two, combined.replace("ar1", "cs")),
        ("block_sigma", &block, COMBINED.to_string()),
    ] {
        let model = iv(parameters, CL, V, &error, M3);
        // The rows `below` are censored, `at` gives another's value; the header and the dose are
        // the first two lines.
        let ofv = |below: &[usize], at: Option<(usize, f64)>| {
            let mut csv = format!("{},CENS\n{},0\n", rows[0], rows[1]);
            for (i, row) in rows[2..].iter().enumerate() {
                let (head, dv) = row.rsplit_once(',').expect("fields");
                let (dv, cens) = match at {
                    _ if below.contains(&i) => (LIMIT.to_string(), 1),
                    Some((j, y)) if i == j => (y.to_string(), 0),
                    _ => (dv.to_string(), 0),
                };
                csv += &format!("{head},{dv},{cens}\n");
            }
            case(&model, &csv).at(EstimationMethod::FoceI, 1, None).ofv
        };
        for below in [&[3][..], &[1, 3], &[1, 3, 4]] {
            let (&j, others) = below.split_last().expect("a row");
            let censored = ofv(below, None);
            // Simpson's rule down to more than 7 standard deviations below the prediction.
            let (low, n) = (-1.5, 320);
            let h = (LIMIT - low) / n as f64;
            let part = |k: usize| {
                let w = if k == 0 || k == n { 1.0 } else { 2.0 + 2.0 * (k % 2) as f64 };
                w * (-0.5 * (ofv(others, Some((j, low + h * k as f64))) - censored)).exp()
            };
            let ratio = (0..=n).map(part).sum::<f64>() * h / 3.0;
            // The objective leaves out `ln 2π` of every quantified row.
            let gap = 2.0 * (ratio / (2.0 * std::f64::consts::PI).sqrt()).ln();
            println!("{name}, {} below: {gap:.1e}", below.len());
            assert!(gap.abs() <= 1e-5, "{name}, {below:?}: {gap}");
        }
    }
}

/// The Laplace objective of one random effect from the conditional likelihood alone: that of an
/// effect held near zero at the shifted `TVCL`, minimised with the prior, and its second
/// derivative by differences. The gradient's checks cannot see the curvature: value and
/// gradient would lose it together. FOCEI's curvature is code of its own, which
/// `censored_rows_without_correlation_are_beals_m3` pins.
#[test]
fn laplace_from_the_conditional_likelihood() {
    const OMEGA: f64 = 0.09;
    let base = iv_csv(1, 1, "", |_, _, _| String::new(), NONE);
    let combined = AR1.replace("proportional(PROP)", "combined(PROP, ADD)");
    let two = "  sigma ADD ~ 0.03\n";
    for (name, more, error) in [
        ("ar1", "", AR1.to_string()),
        ("cs", "", AR1.replace("ar1", "cs")),
        ("ar1, two sigmas", two, combined.clone()),
        ("cs, two sigmas", two, combined.replace("ar1", "cs")),
    ] {
        let csv = censored(&base, 1.25, None);
        let ofv = |omega: &str, eta: f64| {
            let p = format!("  theta RHO(0.6, 0.0, 0.9)\n  omega ETA_CL ~ {omega}\n{PROP}{more}");
            let model = iv(&p, CL, "TVV", &error, M3);
            let model = model.replace("TVCL(5.0,", &format!("TVCL({},", 5.0 * eta.exp()));
            case(&model, &csv).at(EstimationMethod::Laplace, 1, None).ofv
        };
        let l = |eta: f64| ofv("1e-10 FIX", eta) + eta * eta / OMEGA;
        let second = |at: f64, h: f64| (l(at + h) - 2.0 * l(at) + l(at - h)) / (h * h);
        let mut mode = 0.0;
        for _ in 0..12 {
            let h = 1e-3;
            mode -= (l(mode + h) - l(mode - h)) / (2.0 * h) / second(mode, h);
        }
        let curvature = (4.0 * second(mode, 5e-3) - second(mode, 1e-2)) / 3.0;
        let want = l(mode) + OMEGA.ln() + (0.5 * curvature).ln();
        let got = ofv("0.09", 0.0);
        println!("{name}: Laplace {got:.6}, rebuilt {:.1e}", got - want);
        assert!((got - want).abs() <= 1e-5, "{name}: {got} against {want}");
    }
}

/// A prediction linear in the effect with an additive error: FOCEI's curvature is Laplace's, and
/// both are the reviewer's 5.2501211 of an independent program (#3839).
/// Dies under: the censored rows' part of FOCEI's curvature left out (5.1770986).
#[test]
fn focei_curvature_of_censored_rows_is_exact_where_the_model_is_linear() {
    let mut csv = String::from("ID,TIME,AMT,EVID,MDV,CMT,DV,CENS\n1,0,100,1,1,1,0,0\n");
    for (t, dv, cens) in [
        (0.5, 1.9453, 0),
        (1.5, 1.46866, 0),
        (3.0, 1.71568, 1),
        (5.0, 1.37269, 1),
        (8.0, 1.20753, 0),
        (12.0, 0.73813, 1),
    ] {
        csv += &format!("1,{t},0,0,0,1,{dv},{cens}\n");
    }
    let p = "  theta RHO(0.7, 0.0, 0.95)\n  omega ETA_B ~ 0.09\n  sigma ADD ~ 0.03\n";
    let error = "  DV ~ additive(ADD)\n  correlation ar1(RHO) by ID\n";
    let blocks = format!("[scaling]\n  y = central/V + B\n{M3}");
    let c = case(&iv(p, "TVCL", "TVV\n  B = ETA_B", error, &blocks), &csv);
    for method in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
        let ofv = c.at(method, 1, None).ofv;
        assert!((ofv - 5.2501211).abs() <= 1e-6, "{method:?}: {ofv}");
    }
}

/// More than three censored rows without a joint probability are refused before the fit, with a
/// `correlation` line and with a `block_sigma` alone; three are fitted.
#[test]
fn censored_rows_without_a_joint_probability_are_refused() {
    let code = |model: &str, csv: &str| {
        let c = case(model, csv);
        let options = FitOptions { method: EstimationMethod::FoceI, ..c.options.clone() };
        let fit = ferx_core::fit(&c.model, &c.pop, &c.model.default_params, &options);
        fit.err().and_then(|e| e.diagnostic().map(|d| d.code.clone()))
    };
    let refused = Some("E_CENSORED_CORRELATION".to_string());
    let four = |censored: usize| {
        let mut csv = String::from("ID,TIME,AMT,EVID,MDV,CMT,DV,L2,CENS\n1,0,100,1,1,1,0,0,0\n");
        for (l2, t) in [1.0, 4.0].into_iter().enumerate() {
            for cmt in 1..=4 {
                let cens = (l2 == 0 && cmt <= censored) as u8;
                csv += &format!("1,{t},0,0,0,{cmt},{},{},{cens}\n", 1.9 / t, l2 + 1);
            }
        }
        csv
    };
    let states = "[odes]\n  d/dt(c1) = -(CL / V) * c1\n  d/dt(c2) = -(CL / V) * c2\n  \
                  d/dt(c3) = -(CL / V) * c3\n  d/dt(c4) = -(CL / V) * c4\n";
    let model = format!(
        "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 1.0, 500.0)\n  \
         omega ETA_CL ~ 0.09\n  block_sigma (S1, S2, S3, S4) = [0.04, 0.02, 0.04, 0.02, 0.02, \
         0.04, 0.02, 0.02, 0.02, 0.04]\n[individual_parameters]\n  CL = {CL}\n  V = TVV\n\
         [structural_model]\n  ode(states=[c1, c2, c3, c4])\n{states}[scaling]\n  \
         y[CMT=1] = c1 / V\n  y[CMT=2] = c1 / V\n  y[CMT=3] = c1 / V\n  y[CMT=4] = c1 / V\n\
         [error_model]\n  CMT=1: DV ~ additive(S1)\n  CMT=2: DV ~ additive(S2)\n  \
         CMT=3: DV ~ additive(S3)\n  CMT=4: DV ~ additive(S4)\n{M3}"
    );
    assert_eq!(code(&model, &four(4)), refused, "block_sigma, four censored");
    assert_eq!(code(&model, &four(3)), None, "block_sigma, three censored");
    let base = iv_csv(1, 1, "", |_, _, _| String::new(), NONE);
    let cs = |low: &str| {
        let p = format!("  theta RHO(0.4, {low}, 0.9)\n{ETAS}{PROP}");
        iv(&p, CL, V, &AR1.replace("ar1", "cs"), M3)
    };
    let many = censored(&base, 2.5, None);
    assert!(many.lines().filter(|l| l.ends_with(",1")).count() > 3, "the premise");
    assert_eq!(code(&cs("-0.1"), &many), refused, "cs that may be negative");
    assert_eq!(code(&cs("0.0"), &many), None, "cs from 0");
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn censored_rows_of_a_correlated_residual() {
    let base = iv_csv(6, 1, "", |_, _, _| String::new(), NONE);
    let p = format!("{RHO}{ETAS}{PROP}");
    let low = censored(&base, 1.35, None);
    let positive = p.replace("-0.9, 0.9", "0.0, 0.9");
    for kind in ["ar1", "car1"] {
        let p = if kind == "car1" { &positive } else { &p };
        let line = AR1.replace("ar1", kind);
        case(&iv(p, CL, V, &line, M3), &low).both(&format!("{kind} and M3"), 1e-6);
    }
    let cs = AR1.replace("ar1", "cs");
    case(&iv(&positive, CL, V, &cs, M3), &low).both("cs and M3", 1e-6);
    case(&iv(&p, CL, V, AR1, M3), &censored(&base, 1.0, Some(1.8))).both("ar1, two limits", 1e-6);
    let ruv = format!("{p}  omega ETA_RUV ~ 0.05\n");
    let scaled = format!("{AR1}  iiv_on_ruv = ETA_RUV\n");
    case(&iv(&ruv, CL, V, &scaled, M3), &low).both("ar1, M3 and a residual scale", 1e-6);
    let combined = format!("{positive}  sigma ADD ~ 0.002\n");
    let many = censored(&base, 1.6, None);
    for kind in ["ar1", "cs"] {
        let line = AR1.replace("proportional(PROP)", "combined(PROP, ADD)").replace("ar1", kind);
        case(&iv(&combined, CL, V, &line, M3), &many)
            .both(&format!("{kind}, M3 and two sigmas"), 1e-6);
    }
    let within = iv(&format!("{ETAS}{BLOCK}"), CL, V, COMBINED, M3);
    case(&within, &censored(&noisy(&base), 1.35, None)).both("block_sigma and M3", 1e-6);
}

/// The mode search of this subject tries an effect at which the predictions are near zero, and
/// with them a proportional error: limits of 1e9 standard deviations. The integral over the common
/// part walked on without end there.
#[test]
fn a_search_through_predictions_near_zero_ends() {
    let csv = "ID,TIME,AMT,EVID,MDV,CMT,DV,CENS\n7,0,100,1,1,1,0,0\n\
               7,0.75,0,0,0,1,2.24650814150162,0\n7,2,0,0,0,1,1.79415474458898,1\n\
               7,4.75,0,0,0,1,1.33342858250736,1\n7,10.25,0,0,0,1,0.825707655535564,1\n\
               7,16.25,0,0,0,1,0.432094867186549,0\n7,21.5,0,0,0,1,0.198742758073853,1\n";
    let parameters = "  theta RHO(0.9, 0.0, 0.995)\n  omega ETA_CL ~ 0.06\n  sigma PROP ~ 0.03\n";
    let cs = AR1.replace("ar1", "cs");
    let c = case(&iv(parameters, CL, "TVV", &cs, M3), csv);
    for m in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
        let ofv = c.at(m, 1, None).ofv;
        println!("{m:?}: {ofv}");
        assert!(ofv.is_finite() && ofv.abs() < 1e10, "{m:?}: {ofv}");
    }
}

/// At correlation 0 the joint probability is the product of the rows' own.
#[test]
fn censored_rows_without_correlation_are_beals_m3() {
    let low = censored(&iv_csv(12, 1, "", |_, _, _| String::new(), NONE), 1.35, None);
    let plain = iv(&format!("{ETAS}{PROP}"), CL, V, "  DV ~ proportional(PROP)\n", M3);
    for kind in ["ar1", "car1", "cs"] {
        let p = format!("  theta RHO(1e-14, 0.0, 0.9)\n{ETAS}{PROP}");
        let c = case(&iv(&p, CL, V, &AR1.replace("ar1", kind), M3), &low);
        for m in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
            let (got, want) = (c.at(m, 1, None).ofv, case(&plain, &low).at(m, 1, None).ofv);
            println!("{kind}, {m:?}: {:.1e}", got - want);
            assert!((got - want).abs() <= 1e-7, "{kind}, {m:?}: {got} against {want}");
        }
    }
}

/// Two sigmas, the additive one negligible, are one process. Prints what each takes.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn two_sigmas_reduce_to_one() {
    let low = censored(&iv_csv(12, 1, "", |_, _, _| String::new(), NONE), 1.6, None);
    for kind in ["ar1", "cs"] {
        let p = format!("  theta RHO(0.4, 0.0, 0.9)\n{ETAS}{PROP}");
        let line = AR1.replace("ar1", kind);
        let c = case(&iv(&p, CL, V, &line, M3), &low);
        let both = line.replace("proportional(PROP)", "combined(PROP, ADD)");
        let two = case(&iv(&format!("{p}  sigma ADD ~ 1e-14 FIX\n"), CL, V, &both, M3), &low);
        for m in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
            let time = |c: &Case| {
                let start = std::time::Instant::now();
                (c.at(m, 1, None).ofv, start.elapsed())
            };
            let ((one, t1), (two, t2)) = (time(&c), time(&two));
            println!("{kind}, {m:?}: {:.1e}, {t1:?} and {t2:?}", two - one);
            assert!((one - two).abs() <= 1e-5, "{kind}, {m:?}: {two} against {one}");
        }
    }
}

/// Every kind FOCEI and Laplace run in normal scores.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn densities_with_an_edge_or_a_kink() {
    let csv = iv_csv(12, 1, "", |_, _, _| String::new(), NONE);
    let plain = "  DV ~ proportional(PROP)\n";
    let v = "  omega ETA_V ~ 0.04\n";
    let line = |omega: &str| format!("  omega ETA_CL ~ {omega}\n{v}{PROP}");
    let direct = "TVCL * ETA_CL";
    for (name, p, cl) in [
        ("uniform", line("0.09 density uniform"), CL),
        ("arcsine", line("0.09 density arcsine"), CL),
        ("laplace", line("0.09 density laplace"), CL),
        ("symtriangular", line("0.09 density symtriangular"), CL),
        ("pgg", format!("  theta P(1.4, 1.1, 5.0)\n{}", line("0.09 density pgg(P)")), CL),
        (
            "loguniform",
            format!(
                "  theta A(0.5, 0.1, 0.9)\n  theta B(2.0, 1.1, 9.0)\n{}",
                line("1 FIX density loguniform(A, B)")
            ),
            direct,
        ),
        ("pareto", line("0.09 density pareto"), direct),
        ("gpd", line("0.6 density gpd"), direct),
        (
            "copula",
            format!(
                "  block_omega (ETA_CL, ETA_V) = [0.09, 0.02, 0.04] density copula(ETA_CL = \
                 uniform, ETA_V = laplace)\n{PROP}"
            ),
            CL,
        ),
    ] {
        // The scale of a log-uniform effect is its bounds' as much as TVCL's.
        let model = iv(&p, cl, V, plain, "");
        let model = match name {
            "loguniform" => model.replace("TVCL(5.0, 0.1, 50.0)", "TVCL(5.0) FIX"),
            _ => model,
        };
        // The gradient has a step where a subject's mode crosses a kink of its density.
        let smooth = !["laplace", "symtriangular", "copula", "pgg"].contains(&name);
        // The third derivative of pgg's quantile is infinite at its peak.
        let (h, tol) = if name == "pgg" { (2e-5, 1e-5) } else { (1e-3, 1e-6) };
        Case { smooth, h, ..case(&model, &csv) }.both(name, tol);
    }
}

/// `-2 log L` of one subject by Simpson's rule over the density of its random effect, written
/// here from the model's formulas, against FOCEI, Laplace and the quadrature.
#[test]
fn densities_against_an_independent_integral() {
    let omega = 0.09f64;
    let (box_, tri, b) = ((3.0 * omega).sqrt(), (6.0 * omega).sqrt(), (omega / 2.0).sqrt());
    let kinds: [(&str, f64, Box<dyn Fn(f64) -> f64>); 3] = [
        ("uniform", box_, Box::new(move |_| 0.5 / box_)),
        ("symtriangular", tri, Box::new(move |e: f64| (1.0 - e.abs() / tri) / tri)),
        ("laplace", 40.0 * b, Box::new(move |e: f64| (-e.abs() / b).exp() / (2.0 * b))),
    ];
    let all = [(2.0, 1.75), (5.0, 1.32), (9.0, 0.66), (12.0, 0.75)];
    for (kind, reach, density) in &kinds {
        for rows in [1, 4] {
            let mut csv = String::from("ID,TIME,AMT,EVID,MDV,CMT,DV\n1,0,100,1,1,1,0\n");
            all[..rows].iter().for_each(|(t, y)| csv += &format!("1,{t},0,0,0,1,{y}\n"));
            let p = format!("  omega ETA_CL ~ {omega} density {kind}\n  sigma ADD ~ 0.04\n");
            let c = case(&iv(&p, CL, "TVV", "  DV ~ additive(ADD)\n", ""), &csv);
            let minus2 = |e: f64| -> f64 {
                let k = 5.0 * e.exp() / 50.0;
                let row = |(t, y): &(f64, f64)| (y - 2.0 * (-k * t).exp()).powi(2) / 0.04;
                all[..rows].iter().map(|r| row(r) + 0.04f64.ln()).sum()
            };
            // Each half by itself: the integrand is smooth there.
            let half = |sign: f64| -> f64 {
                let n = 40_000;
                let h = reach / n as f64;
                let at = |i: usize| {
                    let e = sign * h * i as f64;
                    density(e) * (-0.5 * minus2(e)).exp()
                };
                let inner: f64 = (1..n).map(|i| at(i) * if i % 2 == 1 { 4.0 } else { 2.0 }).sum();
                (at(0) + inner + at(n)) * h / 3.0
            };
            let want = -2.0 * (half(1.0) + half(-1.0)).ln();
            let gap = |m, n| c.at(m, n, None).ofv - want;
            let (f, l) = (gap(EstimationMethod::FoceI, 1), gap(EstimationMethod::Laplace, 1));
            let q = [15, 21].map(|n| gap(EstimationMethod::Laplace, n));
            println!(
                "{kind}, {rows} rows: FOCEI {f:+.1e}, Laplace {l:+.1e}, quadrature {:+.1e} {:+.1e}",
                q[0], q[1]
            );
            assert!(q[1].abs() <= 2e-2, "{kind}: {q:?}");
        }
    }
}

/// How the objective of a kinked density curves (printed): second differences on both sides at
/// several steps, the share of modes near the kink, and the standard errors against those of a
/// quadrature with many nodes.
#[test]
#[ignore = "a diagnosis, printed"]
fn a_kink_and_the_covariance_step() {
    let csv = iv_csv(12, 1, "", |_, _, _| String::new(), NONE);
    let p = format!("  omega ETA_CL ~ 0.09 density laplace\n  omega ETA_V ~ 0.04\n{PROP}");
    let c = case(&iv(&p, CL, V, "  DV ~ proportional(PROP)\n", ""), &csv);
    for (m, n) in [
        (EstimationMethod::FoceI, 1),
        (EstimationMethod::Laplace, 1),
        (EstimationMethod::Laplace, 21),
    ] {
        let r = c.run(m, n, None, 60);
        let modes: Vec<String> = r.subjects.iter().map(|s| format!("{:.1e}", s.eta[0])).collect();
        println!(
            "{m:?} at {n}: ofv {:.6}, theta {:?}, omega {:?}",
            r.ofv,
            r.theta,
            r.omega.diagonal()
        );
        println!("  modes {modes:?}");
        println!("  SE {:?} {:?} {:?}", r.se_theta, r.se_omega, r.se_sigma);
        let mut at = c.model.default_params.clone();
        at.theta.clone_from(&r.theta);
        at.sigma.values.clone_from(&r.sigma);
        at.omega = OmegaMatrix::from_matrix(
            r.omega.clone(),
            at.omega.eta_names.clone(),
            at.omega.diagonal,
        );
        let x = pack_params(&at);
        for k in 0..x.len() {
            let f = |h: f64| {
                let mut y = x.clone();
                y[k] += h;
                c.at(m, n, Some(&y)).ofv
            };
            let f0 = f(0.0);
            let second: Vec<String> = [1e-3, 1e-2, 5e-2, 1e-1]
                .iter()
                .map(|&h| {
                    let side = |s: f64| (f(2.0 * s * h) - 2.0 * f(s * h) + f0) / (h * h);
                    format!(
                        "h {h}: {:.3} | {:.3} | {:.3}",
                        side(-1.0),
                        (f(h) - 2.0 * f0 + f(-h)) / (h * h),
                        side(1.0)
                    )
                })
                .collect();
            println!("  coordinate {k}: {second:?}");
        }
    }
}

/// Simulated residuals have the fitted covariance beside the rows that `R` does not hold: with
/// the random effects held near zero, two records an hour apart have the declared variance and
/// correlation, and a covariate record its own variance and neither. The scores of a fit read
/// the same draws and are standard normal on data of the model.
/// Dies under: a per-row draw for a subject with FREM or event rows, or for an SDE.
#[test]
fn simulation_draws_the_correlated_residuals() {
    let none = ETAS.replace("0.09", "1e-10 FIX").replace("0.04", "1e-10 FIX");
    let frem = "  theta TV_WT(70.0, 10.0, 200.0)\n  block_omega (ETA_CL, ETA_V, ETA_WT) = \
                [1e-10, 0.0, 1e-10, 0.0, 0.0, 1e-10]\n";
    let blank = |_: usize, _: usize, _: usize| String::new();
    let event = |id: usize| format!("{id},20,0,0,0,3,1\n");
    let hazard = "[event_model]\n  cmt = 3\n  hazard = H0\n";
    let h0 = "  theta TVH0(0.05, 0.001, 1.0)\n";
    let rho = "  theta RHO(0.6, 0.0, 0.9)\n";
    let blocks = format!("{DRIFT}[scaling]\n  obs_scale = V\n{hazard}");
    let with_events =
        iv(&format!("{rho}{h0}{none}{PROP}"), CL, &format!("{V}\n  H0 = TVH0"), AR1, &blocks)
            .replace("pk one_cpt_iv(cl=CL, v=V)", "ode(obs_cmt=central, states=[central])");
    let with_frem = iv(&format!("{rho}{frem}{PROP}{EPSCOV}"), CL, V, AR1, FREM_OPTIONS);
    let with_noise = sde(&format!("{rho}{none}{PROP}"), AR1, Some(1e-12));
    for (name, model, csv) in [
        ("events", with_events, iv_csv(1, 1, "", blank, event)),
        ("FREM", with_frem, iv_csv(1, 1, ",FREMTYPE", |_, _, _| ",0".into(), wt)),
        ("process noise", with_noise, iv_csv(1, 1, "", blank, NONE)),
    ] {
        let c = case(&model, &csv);
        let (model, reps) = (&c.model, 20_000);
        // The events need a horizon.
        let options =
            SimulateOptions { seed: Some(7), horizon: Some(30.0), ..SimulateOptions::default() };
        let p = &model.default_params;
        let draws = ferx_core::simulate_with_options(model, &c.pop, p, reps, &options)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let of = |t: f64| -> Vec<f64> {
            let residual = |d: &SimulationResult| match d.outcome {
                SimOutcome::Continuous { value } => Some(value - d.ipred),
                _ => None,
            };
            draws.iter().filter(|d| (d.time - t).abs() < 1e-9).filter_map(residual).collect()
        };
        let cov = |a: &[f64], b: &[f64]| {
            assert_eq!((a.len(), b.len()), (reps, reps), "{name}");
            a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>() / reps as f64
        };
        // An IV bolus of 100 at CL 5 and V 50; the ODE of `sde` reads the amount.
        let scale = if name == "process noise" { 100.0 } else { 2.0 };
        let sd = |t: f64| scale * (-0.1 * t).exp() * 0.02f64.sqrt();
        let (a, b) = (of(1.5), of(3.0));
        // Four standard errors of a correlation of 20 000 pairs.
        for (what, got, want) in [
            ("variance", cov(&a, &a) / (sd(1.5) * sd(1.5)), 1.0),
            ("variance", cov(&b, &b) / (sd(3.0) * sd(3.0)), 1.0),
            ("correlation", cov(&a, &b) / (sd(1.5) * sd(3.0)), 0.6),
        ] {
            println!("{name}: {what} {got:.4}, declared {want}");
            assert!((got - want).abs() < 0.04, "{name}: {what} {got} against {want}");
        }
        if name == "FREM" {
            let w = of(0.0);
            let (own, cross) = (cov(&w, &w) / 0.01, cov(&w, &a) / (0.1 * sd(1.5)));
            assert!((own - 1.0).abs() < 0.04 && cross.abs() < 0.03, "{name}: {own} {cross}");
        }
    }
}
