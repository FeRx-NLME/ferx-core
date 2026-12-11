//! The default `ode_abstol` follows the data's units (#2960): one objective evaluation each,
//! no convergence.
//!
//! The same oral Michaelis–Menten data in mg/L and ×1e-4, with VMAX and KM scaled to match,
//! are the same model. Under proportional error every term of −2LL shifts by `2·ln(1e-4)`, so
//! `OFV_e4 = OFV_mgL + 2·n_obs·ln(1e-4)` exactly, up to integration error.

use ferx_core::estimation::uncertainty_samples::fitted_params_from_result;
use ferx_core::{
    fit, predict, prepare_run, run_covariance, run_sir, simulate_adaptive_from_spec_with_inputs,
    simulate_at_etas_diag, simulate_with_uncertainty, AdaptiveInputs, AdaptiveSimulateOptions,
    FitOptions, FitResult, PreparedRun, SimulateOptions, SimulateUncertaintyOptions, SuppliedEtas,
};

const TIMES: [f64; 8] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
const N_SUBJECTS: usize = 6;
/// The ×1e-4 units.
const UNIT: f64 = 1e-4;

/// Central concentration at `TIMES` for a 20 mg dose, by RK4 at h = 1e-3 in mg/L.
fn profile(vm: f64, v: f64) -> Vec<f64> {
    let (km, ka) = (5.5, 1.3);
    let f = |x: [f64; 2]| [-ka * x[0], ka * x[0] / v - vm * x[1] / (km + x[1])];
    let step = |x: [f64; 2], h: f64, k: [f64; 2]| [x[0] + h * k[0], x[1] + h * k[1]];
    let (mut x, h, mut t) = ([20.0, 0.0], 1e-3, 0usize);
    TIMES
        .iter()
        .map(|&to| {
            while t < (to / h).round() as usize {
                let k1 = f(x);
                let k2 = f(step(x, h / 2.0, k1));
                let k3 = f(step(x, h / 2.0, k2));
                let k4 = f(step(x, h, k3));
                for i in 0..2 {
                    x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                }
                t += 1;
            }
            x[1]
        })
        .collect()
}

/// The model and data at `unit` (1 for mg/L), with `extra` appended to `[fit_options]`.
fn prepared(unit: f64, extra: &str) -> PreparedRun {
    prepared_with(unit, extra, "DV ~ proportional(PROP_ERR)", None)
}

/// [`prepared`] with the error model `error`, and a dose of `trailing` mg to the depot at
/// t = 48, after each subject's last observation, when given.
fn prepared_with(unit: f64, extra: &str, error: &str, trailing: Option<f64>) -> PreparedRun {
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n");
    for i in 0..N_SUBJECTS {
        let spread = i as f64 - 2.5;
        csv += &format!("{},0,.,1,{},1,0,1\n", i + 1, 20.0 * unit);
        let conc = profile(3.5 * (0.15 * spread).exp(), 11.0 * (-0.1 * spread).exp());
        for (j, (t, c)) in TIMES.iter().zip(conc).enumerate() {
            // Deterministic ±15 % residuals, and an LLOQ of 1e-3 mg/L as in the issue.
            let dv = c * (1.0 + 0.15 * (1.0 + (i * 7 + j * 3) as f64).sin());
            if dv >= 1e-3 {
                csv += &format!("{},{t},{:e},0,.,2,0,0\n", i + 1, dv * unit);
            }
        }
        if let Some(amt) = trailing {
            csv += &format!("{},48,.,1,{:e},1,0,1\n", i + 1, amt * unit);
        }
    }
    let model = format!(
        "[parameters]\n  theta TVVMAX({}, {}, {})\n  theta TVKM({}, {}, {})\n  \
         theta TVV(11, 0.5, 500)\n  theta TVKA(1.3, 0.01, 50)\n  omega ETA_VMAX ~ 0.25\n  \
         omega ETA_V ~ 0.20\n  sigma PROP_ERR ~ 0.2 (sd)\n\
         [individual_parameters]\n  VMAX = TVVMAX * exp(ETA_VMAX)\n  KM = TVKM\n  \
         V = TVV * exp(ETA_V)\n  KA = TVKA\n\
         [structural_model]\n  ode(obs_cmt=central, states=[depot, central])\n\
         [odes]\n  d/dt(depot) = -KA * depot\n  \
         d/dt(central) = KA * depot / V - VMAX * central / (KM + central)\n\
         [error_model]\n  {error}\n\
         [fit_options]\n  method = focei\n  maxiter = 0\n  covariance = false\n  \
         ode_ofv_check = false\n  threads = 2\n{extra}",
        3.5 * unit,
        0.01 * unit,
        500.0 * unit,
        5.5 * unit,
        0.01 * unit,
        1000.0 * unit,
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
    std::fs::write(&m, model).expect("write model");
    std::fs::write(&d, csv).expect("write data");
    prepare_run(m.to_str().unwrap(), Some(d.to_str().unwrap())).expect("prepares")
}

fn run(p: &PreparedRun) -> FitResult {
    fit(&p.parsed.model, &p.population, &p.init_params, &p.parsed.fit_options).expect("evaluates")
}

fn recorded_abstol(r: &FitResult) -> f64 {
    r.scoring_settings.as_ref().expect("a FOCEI fit records its settings").ode_abstol
}

/// The default is unit-invariant; `ode_abstol = 1e-6` written out is taken at its word, which
/// is also what the default used to be, so that arm misses the identity.
#[test]
fn the_objective_does_not_depend_on_the_concentration_unit() {
    let mg = run(&prepared(1.0, ""));
    let scaled = run(&prepared(UNIT, ""));
    let pinned = run(&prepared(UNIT, "  ode_abstol = 1e-6\n"));
    assert_eq!(recorded_abstol(&mg), 1e-6);
    assert_eq!(recorded_abstol(&pinned), 1e-6);
    assert!(recorded_abstol(&scaled) < 1e-9, "{:e}", recorded_abstol(&scaled));

    let expected = mg.ofv + 2.0 * mg.n_obs as f64 * UNIT.ln();
    let gap = |r: &FitResult| (r.ofv - expected).abs();
    println!("gap: scaled {:e}, pinned at 1e-6 {:e}", gap(&scaled), gap(&pinned));
    // Measured (macOS arm64): 8.1e-5 and 0.73.
    assert!(gap(&scaled) < 1e-3, "scaled off by {:e}", gap(&scaled));
    assert!(gap(&pinned) > 0.1, "pinned off by only {:e}", gap(&pinned));
}

/// The fit's own PRED is what `predict()` returns on a model synced to the tolerance the fit
/// recorded, as ferx-r does after a fit. Unsynced it is not, so the record is needed.
#[test]
fn predictions_from_the_fit_match_its_table() {
    let mut p = prepared(UNIT, "");
    let result = run(&p);
    let table: Vec<f64> = result.subjects.iter().flat_map(|s| s.pred.iter().copied()).collect();
    let predicted = |p: &PreparedRun| -> Vec<f64> {
        predict(&p.parsed.model, &p.population, &p.init_params)
            .expect("predicts")
            .iter()
            .map(|r| r.pred)
            .collect()
    };
    // The worst relative difference. Both walk the same solver, but round differently.
    let worst = |p: &PreparedRun| -> f64 {
        let pred = predicted(p);
        assert_eq!(pred.len(), table.len());
        let rel = pred.iter().zip(&table).map(|(a, b)| (a / b - 1.0).abs());
        // nan-ok: every value is asserted finite on its way into the fold
        rel.inspect(|r| assert!(r.is_finite())).fold(0.0, f64::max)
    };
    let unsynced = worst(&p);
    let options =
        FitOptions { ode_abstol: recorded_abstol(&result), ..p.parsed.fit_options.clone() };
    p.parsed.model.sync_ode_solver_opts(&options);
    let synced = worst(&p);
    println!("worst relative difference: unsynced {unsynced:e}, synced {synced:e}");
    // Measured (macOS arm64): 6.7e-16 and 0.25.
    assert!(synced < 1e-12, "{synced:e}");
    assert!(unsynced > 1e-4, "no straddle: {unsynced:e}");
}

/// `simulate_with_uncertainty` takes the fit, so it needs no sync: it integrates at the
/// recorded tolerance, and editing the record moves it.
#[test]
fn an_uncertainty_simulation_runs_at_the_fits_tolerance() {
    let p = prepared(UNIT, "");
    let mut result = run(&p);
    // A covariance to draw from; its size is irrelevant to which tolerance integrates.
    let n = ferx_core::estimation::parameterization::pack_params(&p.init_params).len();
    result.covariance_matrix = Some(nalgebra::DMatrix::identity(n, n) * 1e-6);
    let simulate = |p: &PreparedRun, r: &FitResult| -> Vec<u64> {
        let opts = SimulateUncertaintyOptions {
            n_uncertainty_draws: 2,
            n_sim_per_draw: 1,
            seed: Some(1),
            ..Default::default()
        };
        simulate_with_uncertainty(&p.parsed.model, &p.population, r, &opts)
            .expect("simulates")
            .iter()
            .map(|row| row.outcome.continuous_value().to_bits())
            .collect()
    };
    let from_fit = simulate(&p, &result);
    assert_ne!(
        simulate(&p, &unscaled_record(&result)),
        from_fit,
        "the tolerance does not show: no straddle"
    );
    // No record (#3579): the default scaled to this population, here the fit's own.
    let mut no_record = result.clone();
    no_record.scoring_settings = None;
    assert_eq!(simulate(&p, &no_record), from_fit, "no record: not the fit's scaled tolerance");
    let mut synced = prepared(UNIT, "");
    let options =
        FitOptions { ode_abstol: recorded_abstol(&result), ..p.parsed.fit_options.clone() };
    synced.parsed.model.sync_ode_solver_opts(&options);
    result.scoring_settings = None;
    assert_eq!(simulate(&synced, &result), from_fit);
}

/// A non-default `ode_reltol` in the record reaches `simulate_with_uncertainty` too (#3565),
/// not only `ode_abstol`: the run equals one on a model synced to the record's tolerances.
#[test]
fn an_uncertainty_simulation_runs_at_the_fits_reltol() {
    let p = prepared(UNIT, "");
    let mut result = run(&p);
    let n = ferx_core::estimation::parameterization::pack_params(&p.init_params).len();
    result.covariance_matrix = Some(nalgebra::DMatrix::identity(n, n) * 1e-6);
    let simulate = |p: &PreparedRun, r: &FitResult| -> Vec<u64> {
        let opts = SimulateUncertaintyOptions {
            n_uncertainty_draws: 2,
            n_sim_per_draw: 1,
            seed: Some(1),
            ..Default::default()
        };
        simulate_with_uncertainty(&p.parsed.model, &p.population, r, &opts)
            .expect("simulates")
            .iter()
            .map(|row| row.outcome.continuous_value().to_bits())
            .collect()
    };
    let at_fit = simulate(&p, &result);
    let mut tight = result.clone();
    tight.scoring_settings.as_mut().unwrap().ode_reltol = 1e-10;
    let from_tight = simulate(&p, &tight);
    assert_ne!(from_tight, at_fit, "the reltol does not show: no straddle");
    let mut synced = prepared(UNIT, "");
    let options = FitOptions {
        ode_reltol: 1e-10,
        ode_abstol: recorded_abstol(&result),
        ..p.parsed.fit_options.clone()
    };
    synced.parsed.model.sync_ode_solver_opts(&options);
    tight.scoring_settings = None;
    assert_eq!(simulate(&synced, &tight), from_tight);
}

/// The fit's subjects simulated at their EBEs (`SuppliedEtas::from_fit`) get the fit's IPRED: the η
/// carry the fit's ODE settings (#3565), so the rows are the fit's bit for bit. Without the record
/// they integrate at the default scaled to this population (#3579), here the fit's own; a record
/// naming the unscaled `1e-6` is not the fit's on these ×1e-4 units.
#[test]
fn simulating_at_the_fits_etas_reproduces_its_ipred() {
    let p = prepared(UNIT, "");
    let result = run(&p);
    let model = &p.parsed.model;
    let params = fitted_params_from_result(&result, model).expect("params");
    let worst = |r: &FitResult| -> f64 {
        let etas = SuppliedEtas::from_fit(r, model).expect("etas");
        let opts = SimulateOptions { seed: Some(1), ..Default::default() };
        let out = simulate_at_etas_diag(model, &p.population, &params, &etas, 1, &opts)
            .expect("simulates");
        let mut worst = 0.0_f64;
        for s in &r.subjects {
            let got: Vec<f64> =
                out.results.iter().filter(|row| row.id == s.id).map(|row| row.ipred).collect();
            assert_eq!(got.len(), s.ipred.len(), "subject {}: row count", s.id);
            for (g, w) in got.iter().zip(&s.ipred) {
                assert!(g.is_finite() && w.is_finite(), "subject {}: {g} vs {w}", s.id);
                let rel = (g / w - 1.0).abs();
                assert!(rel.is_finite(), "subject {}: {g} vs {w}", s.id);
                worst = worst.max(rel);
            }
        }
        worst
    };
    let with_record = worst(&result);
    let mut legacy = result.clone();
    legacy.scoring_settings = None;
    let without = worst(&legacy);
    // A `.fitrx` that kept its record only in `sir_settings.scoring` (#1806) arms that one.
    let mut sir_only = legacy.clone();
    let scoring = result.scoring_settings.clone().expect("record");
    sir_only.sir_settings =
        Some(ferx_core::estimation::sir::SirSettings { scoring, ..Default::default() });
    let from_sir = worst(&sir_only);
    let loose = worst(&unscaled_record(&result));
    println!(
        "worst relative IPRED difference: with record {with_record:e}, without {without:e}, \
         record at 1e-6 {loose:e}"
    );
    // Measured (macOS arm64): 0, 0 (bit for bit) and 0.48.
    assert_eq!(with_record, 0.0, "{with_record:e}");
    assert_eq!(from_sir, 0.0, "the SIR record was not armed: {from_sir:e}");
    assert_eq!(without, 0.0, "no record: not the fit's scaled tolerance: {without:e}");
    assert!(loose > 1e-4, "no straddle: {loose:e}");
}

/// `fit`, its record naming the unscaled default `ode_abstol = 1e-6`: the record ferx-r
/// synthesised for a fit without one (#3579), and the tolerance a from-fit run used without a
/// record before #3579. On the ×1e-4 data it is not the fit's.
fn unscaled_record(fit: &FitResult) -> FitResult {
    let mut loose = fit.clone();
    loose.scoring_settings.as_mut().expect("a record").ode_abstol = 1e-6;
    loose
}

/// A `[derived]` integral of a from-fit simulation is the fit's: its per-subject fan-out runs
/// on workers that carry the fit's ODE settings (#3565 review, finding 1), with the record or,
/// without one, at the default scaled to this population (#3579).
#[test]
fn derived_columns_at_the_fits_etas_match_the_fit() {
    let p = prepared(UNIT, "[derived]\n  AUC = integral(IPRED, from=0, to=24)\n");
    let result = run(&p);
    let model = &p.parsed.model;
    let params = fitted_params_from_result(&result, model).expect("params");
    let fit_auc: Vec<f64> = result
        .subjects
        .iter()
        .map(|s| {
            let (_, col) = s.extra_columns.iter().find(|(n, _)| n == "AUC").expect("AUC column");
            col[0]
        })
        .collect();
    let worst = |r: &FitResult| -> f64 {
        let etas = SuppliedEtas::from_fit(r, model).expect("etas");
        let opts = SimulateOptions { seed: Some(1), ..Default::default() };
        let out = simulate_at_etas_diag(model, &p.population, &params, &etas, 1, &opts)
            .expect("simulates");
        let k = out.parameters.derived_names.iter().position(|n| n == "AUC").expect("AUC");
        let mut worst = 0.0_f64;
        for (s, want) in r.subjects.iter().zip(&fit_auc) {
            let row = out.parameters.rows.iter().find(|row| row.id == s.id).expect("row");
            let rel = (row.derived[k] / want - 1.0).abs();
            assert!(rel.is_finite(), "subject {}: {} vs {want}", s.id, row.derived[k]);
            worst = worst.max(rel);
        }
        worst
    };
    let with_record = worst(&result);
    let mut legacy = result.clone();
    legacy.scoring_settings = None;
    let without = worst(&legacy);
    let loose = worst(&unscaled_record(&result));
    println!(
        "worst relative AUC difference: with record {with_record:e}, without {without:e}, \
         record at 1e-6 {loose:e}"
    );
    // Measured (macOS arm64): 0, 0 (bit for bit) and 1.0e-4.
    assert_eq!(with_record, 0.0, "{with_record:e}");
    assert_eq!(without, 0.0, "no record: not the fit's scaled tolerance: {without:e}");
    assert!(loose > 1e-5, "no straddle: {loose:e}");
}

/// An adaptive run at the fit's η (`AdaptiveInputs::with_etas(SuppliedEtas::from_fit)`) integrates
/// at the fit's ODE settings (#3565 review, finding 2). The controller holds, so the run is the
/// fit's regimen and its IPRED the fit's, with the record or, without one, at the default scaled
/// to this population (#3579).
#[test]
fn an_adaptive_run_at_the_fits_etas_matches_its_ipred() {
    let hold = format!(
        "[adaptive_dosing]\n  observe = central\n  at = [0]\n  start_dose = {}\n  \
         route = bolus(cmt=1)\n  dose_bounds = [0, 1]\n  when signal >= 0 : hold\n",
        20.0 * UNIT
    );
    let p = prepared(UNIT, &hold);
    let result = run(&p);
    let model = &p.parsed.model;
    let spec = p.parsed.adaptive_dosing.as_ref().expect("[adaptive_dosing] present");
    let params = fitted_params_from_result(&result, model).expect("params");
    let worst = |r: &FitResult| -> f64 {
        let etas = SuppliedEtas::from_fit(r, model).expect("etas");
        let inputs = AdaptiveInputs::new(&params).with_etas(&etas);
        let mut opts = AdaptiveSimulateOptions::default();
        opts.seed = Some(1);
        let out =
            simulate_adaptive_from_spec_with_inputs(model, &p.population, &inputs, 1, spec, &opts)
                .expect("adaptive run");
        assert!(out.ledger.is_empty(), "the controller holds throughout");
        let mut worst = 0.0_f64;
        for s in &r.subjects {
            let got: Vec<f64> =
                out.trajectories.iter().filter(|t| t.id == s.id).map(|t| t.ipred).collect();
            assert_eq!(got.len(), s.ipred.len(), "subject {}: row count", s.id);
            for (g, w) in got.iter().zip(&s.ipred) {
                let rel = (g / w - 1.0).abs();
                assert!(rel.is_finite(), "subject {}: {g} vs {w}", s.id);
                worst = worst.max(rel);
            }
        }
        worst
    };
    let with_record = worst(&result);
    let mut legacy = result.clone();
    legacy.scoring_settings = None;
    let without = worst(&legacy);
    let loose = worst(&unscaled_record(&result));
    println!(
        "worst relative IPRED difference: with record {with_record:e}, without {without:e}, \
         record at 1e-6 {loose:e}"
    );
    // Measured (macOS arm64): 0, 0 (bit for bit) and 0.48.
    assert_eq!(with_record, 0.0, "{with_record:e}");
    assert_eq!(without, 0.0, "no record: not the fit's scaled tolerance: {without:e}");
    assert!(loose > 1e-4, "no straddle: {loose:e}");
}

/// A call-time `ode_abstol` runs as written over a model file that pinned another value, `1e-6`
/// too: compiled into the model is 1e-11, and the fit runs at what the call named.
#[test]
fn a_call_time_default_value_overrides_the_model_files() {
    let p = prepared(UNIT, "  ode_abstol = 1e-11\n");
    let reference = run(&prepared(UNIT, "  ode_abstol = 1e-6\n"));
    let mut options = p.parsed.fit_options.clone();
    ferx_core::parser::model_parser::apply_fit_option(&mut options, "ode_abstol", "1e-6")
        .expect("applies");
    let called = fit(&p.parsed.model, &p.population, &p.init_params, &options).expect("evaluates");
    assert_eq!(recorded_abstol(&called), 1e-6);
    // Not only the label: the objective is the one a model file's own 1e-6 gives.
    assert_eq!(called.ofv.to_bits(), reference.ofv.to_bits());
    assert_ne!(called.ofv.to_bits(), run(&p).ofv.to_bits(), "the tolerance does not show");
}

/// The record names the tolerance that ran, also when it came from the model file and the
/// caller's options are the defaults: a post-fit step that copies it must not loosen the model.
#[test]
fn the_record_names_a_model_files_own_tolerance() {
    let mut p = prepared(UNIT, "  ode_abstol = 1e-11\n");
    p.parsed.fit_options = FitOptions {
        outer_maxiter: 0,
        run_covariance_step: false,
        ode_ofv_check: false,
        threads: Some(2),
        ..FitOptions::default()
    };
    assert_eq!(recorded_abstol(&run(&p)), 1e-11);
}

/// The record names every ODE setting that ran, not only `ode_abstol`: a model file's pinned
/// `ode_reltol` and `ode_method` under default call options (#3565 review, finding 5). A
/// record copied from the options would hold the defaults, and a model synced to it would
/// lose the pins.
#[test]
fn the_record_names_a_model_files_own_ode_settings() {
    let mut p = prepared(UNIT, "  ode_reltol = 1e-9\n  ode_method = rodas5p\n");
    p.parsed.fit_options = FitOptions {
        outer_maxiter: 0,
        run_covariance_step: false,
        ode_ofv_check: false,
        threads: Some(2),
        ..FitOptions::default()
    };
    let default = FitOptions::default();
    assert_ne!(default.ode_reltol, 1e-9, "premise: the pin is not the default");
    assert_ne!(default.ode_method, ferx_core::ode::OdeMethod::Rodas5P, "premise");
    let result = run(&p);
    let record = result.scoring_settings.as_ref().expect("a FOCEI fit records its settings");
    assert_eq!(record.ode_reltol, 1e-9);
    assert_eq!(record.ode_method, ferx_core::ode::OdeMethod::Rodas5P);
}

/// The bits of a post-hoc step's numbers: its covariance matrix, or its SIR's ESS and θ CIs.
fn step_bits(r: &FitResult) -> Vec<u64> {
    let mut bits: Vec<u64> = r.covariance_matrix.iter().flatten().map(|v| v.to_bits()).collect();
    bits.extend(r.sir_ess.map(f64::to_bits));
    bits.extend(r.sir_ci_theta.iter().flatten().flat_map(|(a, b)| [a.to_bits(), b.to_bits()]));
    assert!(!bits.is_empty(), "the step reported nothing");
    bits
}

/// `run_covariance` on `fit` with `options`, on the run's own model and population.
fn covariance(p: &PreparedRun, fit: &FitResult, options: &FitOptions) -> Vec<u64> {
    let out = run_covariance(fit, Some(&p.parsed.model), Some(&p.population), options)
        .expect("run_covariance");
    assert!(out.covariance_matrix.is_some(), "no covariance: {:?}", out.covariance_status);
    step_bits(&out)
}

/// `run_sir` on `fit`, 40 draws resampled to 20, from a small diagonal proposal.
fn sir(p: &PreparedRun, fit: &FitResult) -> Vec<u64> {
    let mut fit = fit.clone();
    let n = ferx_core::estimation::parameterization::pack_params(&p.init_params).len();
    fit.covariance_matrix = Some(nalgebra::DMatrix::identity(n, n) * 1e-4);
    let options = FitOptions {
        sir_samples: 40,
        sir_resamples: 20,
        sir_seed: Some(7),
        verbose: false,
        ..FitOptions::default()
    };
    let out = run_sir(&fit, Some(&p.parsed.model), Some(&p.population), &options).expect("run_sir");
    assert!(out.sir_ess.is_some_and(f64::is_finite), "SIR: ESS {:?}", out.sir_ess);
    step_bits(&out)
}

/// `fit` with neither scoring record.
fn no_record(fit: &FitResult) -> FitResult {
    let mut bare = fit.clone();
    bare.scoring_settings = None;
    bare.sir_settings = None;
    bare
}

/// A post-hoc step on a fit with no scoring record integrates at the `ode_abstol` `fit()` picked
/// for this data (#3579), so it equals the step on the fit with its record, bit for bit. Before
/// #3579 it ran at the unscaled `1e-6`, which on these ×1e-4 units is not the fit's: the run
/// at a record naming `1e-6` shows the straddle.
#[test]
fn a_post_hoc_step_without_a_record_runs_at_the_fits_scaled_tolerance() {
    let p = prepared(UNIT, "");
    let fit = run(&p);
    assert!(recorded_abstol(&fit) < 1e-9, "not scaled: {:e}", recorded_abstol(&fit));
    let d = FitOptions { verbose: false, ..FitOptions::default() };
    let with_record = covariance(&p, &fit, &d);
    assert_eq!(covariance(&p, &no_record(&fit), &d), with_record, "run_covariance");
    assert_ne!(covariance(&p, &unscaled_record(&fit), &d), with_record, "no straddle");

    let with_record = sir(&p, &fit);
    assert_eq!(sir(&p, &no_record(&fit)), with_record, "run_sir");
    assert_ne!(sir(&p, &unscaled_record(&fit)), with_record, "no straddle");
}

/// `p`'s fit with no record re-scores as with its record, in `run_covariance` and `run_sir`.
///
/// `prepared` is the `ode_abstol` the prepared population would scale to. The straddle: a run at
/// that value is not the run with the record, so a scale taken from the prepared population
/// would not pass.
fn assert_no_record_rescored_as_recorded(p: &PreparedRun, label: &str, prepared: f64) {
    let fit = run(p);
    assert_ne!(recorded_abstol(&fit), prepared, "{label}: the two scales agree");
    let d = FitOptions { verbose: false, ..FitOptions::default() };
    let with_record = covariance(p, &fit, &d);
    assert_eq!(covariance(p, &no_record(&fit), &d), with_record, "{label}: run_covariance");
    assert_eq!(sir(p, &no_record(&fit)), sir(p, &fit), "{label}: run_sir");
    let mut at_prepared = fit.clone();
    at_prepared.scoring_settings.as_mut().expect("record").ode_abstol = prepared;
    assert_ne!(covariance(p, &at_prepared, &d), with_record, "{label}: no straddle");
}

/// The scale is taken from the population as `fit()` was given it, before the step prepares it
/// (#3579): an LTBS model's DV is logged in preparation, which puts it on another scale.
#[test]
fn the_scale_is_the_unprepared_populations_under_ltbs() {
    let p = prepared_with(UNIT, "", "log(DV) ~ additive(PROP_ERR)", None);
    // Logged, every |DV| is above the 20·1e-4 mg dose, which then sets the scale.
    assert_no_record_rescored_as_recorded(&p, "LTBS", 1e-6 * 20.0 * UNIT);
}

/// As [`the_scale_is_the_unprepared_populations_under_ltbs`], for a dose after the last
/// observation: it sets the scale, and preparation drops it from the records scored.
#[test]
fn the_scale_is_the_unprepared_populations_with_a_trailing_dose() {
    let p = prepared_with(UNIT, "", "DV ~ proportional(PROP_ERR)", Some(1e-4));
    // Without the trailing dose the data are `prepared(UNIT, "")`'s.
    let without = recorded_abstol(&run(&prepared(UNIT, "")));
    assert_no_record_rescored_as_recorded(&p, "trailing dose", without);
}

/// A model file that sets `ode_abstol` keeps it on a fit with no record: nothing is scaled. The
/// straddle: the run at the scaled default is not the run at the file's `1e-11`.
#[test]
fn a_model_files_own_tolerance_holds_without_a_record() {
    let p = prepared(UNIT, "  ode_abstol = 1e-11\n");
    let fit = run(&p);
    assert_eq!(recorded_abstol(&fit), 1e-11);
    let d = FitOptions { verbose: false, ..FitOptions::default() };
    let with_record = covariance(&p, &fit, &d);
    assert_eq!(covariance(&p, &no_record(&fit), &d), with_record);
    let mut at_scaled = fit.clone();
    at_scaled.scoring_settings.as_mut().expect("record").ode_abstol =
        recorded_abstol(&run(&prepared(UNIT, "")));
    assert_ne!(covariance(&p, &at_scaled, &d), with_record, "no straddle");
}

/// The same for a run from the fit (#3579 plan, T6): at the fit's η, a fit with no record on a
/// model whose file sets `ode_abstol` integrates at the file's value, so its IPRED is the fit's.
#[test]
fn a_model_files_own_tolerance_holds_at_the_fits_etas_without_a_record() {
    let p = prepared(UNIT, "  ode_abstol = 1e-11\n");
    let result = run(&p);
    assert_eq!(recorded_abstol(&result), 1e-11);
    let model = &p.parsed.model;
    let params = fitted_params_from_result(&result, model).expect("params");
    let ipred = |r: &FitResult| -> Vec<u64> {
        let etas = SuppliedEtas::from_fit(r, model).expect("etas");
        let opts = SimulateOptions { seed: Some(1), ..Default::default() };
        let out = simulate_at_etas_diag(model, &p.population, &params, &etas, 1, &opts)
            .expect("simulates");
        out.results.iter().map(|row| row.ipred.to_bits()).collect()
    };
    let with_record = ipred(&result);
    let mut legacy = result.clone();
    legacy.scoring_settings = None;
    assert_eq!(ipred(&legacy), with_record, "no record: not the file's tolerance");
    let mut at_scaled = result.clone();
    at_scaled.scoring_settings.as_mut().expect("record").ode_abstol =
        recorded_abstol(&run(&prepared(UNIT, "")));
    assert_ne!(ipred(&at_scaled), with_record, "no straddle");
}

/// A caller's `ode_abstol` holds on a fit with no record, at an off-default value and at the
/// default named in `user_set_keys`; neither is the scaled default, which would not equal it.
#[test]
fn a_callers_tolerance_holds_without_a_record() {
    let p = prepared(UNIT, "");
    let fit = run(&p);
    let d = FitOptions { verbose: false, ..FitOptions::default() };
    let scaled = covariance(&p, &no_record(&fit), &d);
    let off_default = FitOptions { ode_abstol: 1e-9, ..d.clone() };
    let named = FitOptions { user_set_keys: vec!["ode_abstol".to_string()], ..d.clone() };
    for (label, o) in [("1e-9", &off_default), ("named 1e-6", &named)] {
        let mut at = fit.clone();
        at.scoring_settings.as_mut().expect("record").ode_abstol = o.ode_abstol;
        let caller = covariance(&p, &no_record(&fit), o);
        assert_eq!(caller, covariance(&p, &at, &d), "{label}: not the caller's tolerance");
        assert_ne!(caller, scaled, "{label}: no straddle");
    }
}

/// `examples/pktte_joint.ferx` and its data, PK amounts and concentrations ×1e-4 and the
/// hazard's concentration coefficient ×1e4 to match, so the hazard is unchanged.
#[cfg(feature = "survival")]
fn pktte_small_units() -> PreparedRun {
    let model = std::fs::read_to_string("examples/pktte_joint.ferx")
        .expect("model file")
        .replace("theta TVBETA(0.5, -10.0, 10.0)", "theta TVBETA(5000, -100000, 100000)")
        .replace("maxiter = 50", "maxiter = 0\n  covariance = false\n  threads = 2");
    let csv: String = std::fs::read_to_string("data/pktte_joint.csv")
        .expect("data file")
        .lines()
        .enumerate()
        .map(|(i, line)| {
            let mut f: Vec<String> = line.split(',').map(str::to_string).collect();
            if i > 0 && f[5] != "3" {
                for k in [2, 4] {
                    if let Ok(v) = f[k].parse::<f64>() {
                        f[k] = format!("{:e}", v * UNIT);
                    }
                }
            }
            f.join(",") + "\n"
        })
        .collect();
    let dir = tempfile::tempdir().expect("tempdir");
    let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
    std::fs::write(&m, model).expect("write model");
    std::fs::write(&d, csv).expect("write data");
    prepare_run(m.to_str().unwrap(), Some(d.to_str().unwrap())).expect("prepares")
}

/// Survival curves at a fit's η integrate at the fit's tolerance without a record too (#3579):
/// the default scaled to this population, here the fit's own. A record at the unscaled `1e-6`
/// is not the fit's.
#[cfg(feature = "survival")]
#[test]
fn survival_curves_at_the_fits_etas_run_at_its_tolerance_without_a_record() {
    let p = pktte_small_units();
    let result = run(&p);
    // The largest concentration here is ~8e-3 on the ×1e-4 scale, which sets the scale.
    assert!(recorded_abstol(&result) < 1e-7, "not scaled: {:e}", recorded_abstol(&result));
    let model = &p.parsed.model;
    let params = fitted_params_from_result(&result, model).expect("params");
    let grid = [1.0, 4.0, 9.5, 24.0];
    let curves = |r: &FitResult| -> Vec<u64> {
        let etas = SuppliedEtas::from_fit(r, model).expect("etas");
        let out =
            ferx_core::predict_survival_at_etas_diag(model, &p.population, &params, &etas, &grid)
                .expect("curves");
        let h: Vec<u64> = out.results.iter().map(|row| row.cum_hazard.to_bits()).collect();
        assert!(!h.is_empty(), "no rows");
        h
    };
    let with_record = curves(&result);
    let mut legacy = result.clone();
    legacy.scoring_settings = None;
    assert_eq!(curves(&legacy), with_record, "no record: not the fit's scaled tolerance");
    assert_ne!(curves(&unscaled_record(&result)), with_record, "no straddle");
}

/// An adaptive run drawing from a fit's uncertainty integrates at the fit's tolerance without a
/// record too (#3579): the other arm of the adaptive run's from-fit input.
#[test]
fn an_adaptive_uncertainty_run_runs_at_the_fits_tolerance_without_a_record() {
    let hold = format!(
        "[adaptive_dosing]\n  observe = central\n  at = [0]\n  start_dose = {}\n  \
         route = bolus(cmt=1)\n  dose_bounds = [0, 1]\n  when signal >= 0 : hold\n",
        20.0 * UNIT
    );
    let p = prepared(UNIT, &hold);
    let mut result = run(&p);
    let n = ferx_core::estimation::parameterization::pack_params(&p.init_params).len();
    result.covariance_matrix = Some(nalgebra::DMatrix::identity(n, n) * 1e-6);
    let model = &p.parsed.model;
    let spec = p.parsed.adaptive_dosing.as_ref().expect("[adaptive_dosing] present");
    let params = fitted_params_from_result(&result, model).expect("params");
    let ipred = |r: &FitResult| -> Vec<u64> {
        let inputs = AdaptiveInputs::new(&params)
            .with_uncertainty(r, ferx_core::UncertaintySpec { n_draws: 2, ..Default::default() });
        let mut opts = AdaptiveSimulateOptions::default();
        opts.seed = Some(1);
        let out =
            simulate_adaptive_from_spec_with_inputs(model, &p.population, &inputs, 1, spec, &opts)
                .expect("adaptive run");
        out.trajectories.iter().map(|t| t.ipred.to_bits()).collect()
    };
    let with_record = ipred(&result);
    let mut legacy = result.clone();
    legacy.scoring_settings = None;
    assert_eq!(ipred(&legacy), with_record, "no record: not the fit's scaled tolerance");
    assert_ne!(ipred(&unscaled_record(&result)), with_record, "no straddle");
}
