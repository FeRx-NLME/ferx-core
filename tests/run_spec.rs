//! A model and a `.ferxsim` run spec give the run of one file holding both (#948), to the bit.

use ferx_core::{
    bind_theta_levels, read_nonmem_csv, run_model_simulate, simulate_adaptive_run, AdaptiveInputs,
    RunArguments, RunSpec, SimOutcome,
};
use std::path::{Path, PathBuf};

/// Two subjects with every covariate the model reads, and a loading dose where `loading`.
fn dataset(dir: &Path, covariates: &[String], loading: bool) -> PathBuf {
    let mut csv = format!("ID,TIME,DV,AMT,EVID,CMT,{}\n", covariates.join(","));
    for id in 1..=2 {
        let cov: Vec<String> = covariates.iter().map(|_| (50 + 20 * id).to_string()).collect();
        let mut row = |time: f64, amt: f64, evid: u8| {
            csv += &format!("{id},{time},0,{amt},{evid},1,{}\n", cov.join(","));
        };
        if loading {
            row(0.0, 1000.0, 1);
        }
        for t in [1.0, 30.0, 100.0] {
            row(t, 0.0, 0);
        }
    }
    let path = dir.join("d.csv");
    std::fs::write(&path, csv.replace(",\n", "\n")).unwrap();
    path
}

/// The run of `file`, every number of it printed so that equal text is equal bits.
fn adaptive_run(file: &Path, data: &Path) -> String {
    let mut spec = RunSpec::load(file).unwrap_or_else(|e| panic!("{e}"));
    let mut args = RunArguments::default();
    args.data = Some(data.display().to_string());
    let run = spec.resolve_adaptive(&args).unwrap_or_else(|e| panic!("{e}"));
    let mut population = read_nonmem_csv(data, None, None).unwrap();
    bind_theta_levels(&mut spec.parsed, &spec.text, &mut population).unwrap();
    let RunSpec { parsed, .. } = &mut spec;
    run.apply_solver(&mut parsed.model, &parsed.fit_options).unwrap();
    let inputs = AdaptiveInputs::new(&parsed.model.default_params);
    let policy = parsed.adaptive_dosing.as_ref().unwrap();
    let r = simulate_adaptive_run(&run, &parsed.model, &population, &inputs, policy)
        .unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    assert!(!r.ledger.is_empty() && !r.decisions.is_empty() && !r.trajectories.is_empty());
    let rows: Vec<_> = r
        .trajectories
        .iter()
        .map(|t| {
            let SimOutcome::Continuous { value } = t.outcome else { panic!("a continuous row") };
            (t.id.clone(), t.sim, t.time.to_bits(), t.ipred.to_bits(), value.to_bits())
        })
        .collect();
    format!("{rows:?}\n{:?}\n{:?}\n{:?}", r.ledger, r.decisions, r.metrics)
}

/// `text` split before `block`: the model, and a spec naming it from another directory.
fn split(dir: &Path, text: &str, block: &str) -> PathBuf {
    let at = text.find(&format!("\n[{block}]")).expect("the block") + 1;
    std::fs::create_dir_all(dir.join("runs")).unwrap();
    std::fs::write(dir.join("model.ferx"), &text[..at]).unwrap();
    let spec = dir.join("runs/run.ferxsim");
    std::fs::write(&spec, format!("[model]\n  path = ../model.ferx\n\n{}", &text[at..])).unwrap();
    spec
}

/// Every adaptive example, split into a model and a run spec.
#[test]
fn every_adaptive_example_runs_the_same_when_split() {
    let mut examples: Vec<PathBuf> = std::fs::read_dir("examples")
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            let name = p.file_name().unwrap().to_string_lossy();
            name.starts_with("adaptive_") && name.ends_with(".ferx")
        })
        .collect();
    examples.sort();
    assert_eq!(examples.len(), 11, "{examples:?}");
    for example in examples {
        let dir = tempfile::tempdir().unwrap();
        // Two replicates at a stated seed, so `[simulation]` is split off too.
        let text = std::fs::read_to_string(&example).unwrap()
            + "\n[simulation]\n  seed = 5\n  n_sim = 2\n";
        let one = dir.path().join("one.ferx");
        std::fs::write(&one, &text).unwrap();
        let covariates = RunSpec::load(&one).unwrap().parsed.model.referenced_covariates.clone();
        let loading = example.to_string_lossy().contains("loading");
        let data = dataset(dir.path(), &covariates, loading);
        let spec = split(dir.path(), &text, "adaptive_dosing");
        let (whole, parts) = (adaptive_run(&one, &data), adaptive_run(&spec, &data));
        assert!(whole.contains("sim: 2"), "both replicates ran");
        assert_eq!(whole, parts, "{}", example.display());
    }
}

const SIMULATED: &str = "\
[parameters]
  theta TVCL(4.0, 0.1, 50.0)
  theta TVV(80.0, 5.0, 300.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.04

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)

[fit_options]
  maxiter = 0
  covariance = false

[simulation]
  subjects = 4
  dose     = 500
  times    = [1, 6, 24]
  seed     = 9
";

/// The same for a synthetic design, which is simulated and fitted.
#[test]
fn a_synthetic_design_runs_the_same_when_split() {
    let dir = tempfile::tempdir().unwrap();
    let one = dir.path().join("one.ferx");
    std::fs::write(&one, SIMULATED).unwrap();
    let spec = split(dir.path(), SIMULATED, "simulation");
    let run = |path: &Path| {
        let (fit, population) =
            run_model_simulate(path.to_str().unwrap()).unwrap_or_else(|e| panic!("{e}"));
        let dv: Vec<Vec<u64>> = population
            .subjects
            .iter()
            .map(|s| s.observations.iter().map(|y| y.to_bits()).collect())
            .collect();
        (fit.ofv.to_bits(), dv, fit.model_path.unwrap(), fit.model_text.unwrap())
    };
    let (whole, parts) = (run(&one), run(&spec));
    assert_eq!(whole.1.len(), 4);
    assert_eq!((whole.0, &whole.1), (parts.0, &parts.1));
    // The fit is of the model file, so that is the file it records.
    assert!(parts.2.ends_with("model.ferx"), "{}", parts.2);
    assert!(!parts.3.contains("[simulation]"));

    // The solver settings of `[simulation]` are the simulation's; the fit keeps the model's.
    let ode = SIMULATED
        .replace("pk one_cpt_iv(cl=CL, v=V)", "ode(states=[CENT])")
        .replace(
            "[error_model]",
            "[odes]\n  d/dt(CENT) = -(CL / V) * CENT\n\n[scaling]\n  y = CENT / V\n\n[error_model]",
        )
        .replace("  maxiter = 0", "  maxiter = 0\n  ode_method = rk45\n  ode_reltol = 1e-10");
    let coarse = ode.replace("  seed ", "  ode_reltol = 1e-2\n  seed ");
    let simulate = |text: &str| {
        let path = split(dir.path(), text, "simulation");
        run_model_simulate(path.to_str().unwrap()).unwrap_or_else(|e| panic!("{e}"))
    };
    let ((fine_fit, fine), (coarse_fit, coarse)) = (simulate(&ode), simulate(&coarse));
    assert_ne!(fine.subjects[0].observations, coarse.subjects[0].observations);
    assert_eq!(fine_fit.scoring_settings, coarse_fit.scoring_settings);
    let note = |fit: &ferx_core::FitResult| fit.warnings.join("|").contains("is used instead of");
    assert!(note(&coarse_fit) && !note(&fine_fit), "{:?}", coarse_fit.warnings);

    let several = SIMULATED.replace("  seed ", "  n_sim = 2\n  seed ");
    let err = run_model_simulate(split(dir.path(), &several, "simulation").to_str().unwrap());
    let err = err.err().expect("several datasets").to_string();
    assert!(err.contains("`n_sim` above 1"), "{err}");
}
