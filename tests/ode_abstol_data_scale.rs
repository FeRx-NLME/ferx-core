//! The default `ode_abstol` follows the data's units (#2960): one objective evaluation each,
//! no convergence.
//!
//! The same oral Michaelis–Menten data in mg/L and ×1e-4, with VMAX and KM scaled to match,
//! are the same model. Under proportional error every term of −2LL shifts by `2·ln(1e-4)`, so
//! `OFV_e4 = OFV_mgL + 2·n_obs·ln(1e-4)` exactly, up to integration error.

use ferx_core::estimation::uncertainty_samples::fitted_params_from_result;
use ferx_core::{
    fit, predict, prepare_run, simulate_adaptive_from_spec_with_inputs, simulate_at_etas_diag,
    simulate_with_uncertainty, AdaptiveInputs, AdaptiveSimulateOptions, FitOptions, FitResult,
    PreparedRun, SimulateOptions, SimulateUncertaintyOptions, SuppliedEtas,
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
         [error_model]\n  DV ~ proportional(PROP_ERR)\n\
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
    let mut loose = result.clone();
    loose.scoring_settings.as_mut().unwrap().ode_abstol = 1e-6;
    assert_ne!(simulate(&p, &loose), from_fit, "the tolerance does not show: no straddle");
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
/// they integrate at the model's tolerance, which on these ×1e-4 units is not the fit's.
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
    println!("worst relative IPRED difference: with record {with_record:e}, without {without:e}");
    // Measured (macOS arm64): 0 (bit for bit) and 0.48.
    assert_eq!(with_record, 0.0, "{with_record:e}");
    assert_eq!(from_sir, 0.0, "the SIR record was not armed: {from_sir:e}");
    assert!(without > 1e-4, "no straddle: {without:e}");
}

/// A `[derived]` integral of a from-fit simulation is the fit's: its per-subject fan-out runs
/// on workers that carry the fit's ODE settings (#3565 review, finding 1). Without the record
/// it is the model's tolerance's.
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
    println!("worst relative AUC difference: with record {with_record:e}, without {without:e}");
    // Measured (macOS arm64): 0 (bit for bit) and 1.0e-4.
    assert_eq!(with_record, 0.0, "{with_record:e}");
    assert!(without > 1e-5, "no straddle: {without:e}");
}

/// An adaptive run at the fit's η (`AdaptiveInputs::with_etas(SuppliedEtas::from_fit)`) integrates
/// at the fit's ODE settings (#3565 review, finding 2). The controller holds, so the run is the
/// fit's regimen and its IPRED the fit's; without the record it is the model's tolerance's.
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
    println!("worst relative IPRED difference: with record {with_record:e}, without {without:e}");
    // Measured (macOS arm64): 0 (bit for bit) and 0.48.
    assert_eq!(with_record, 0.0, "{with_record:e}");
    assert!(without > 1e-4, "no straddle: {without:e}");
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
