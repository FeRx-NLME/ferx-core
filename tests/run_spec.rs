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

    // Also a setting the model leaves at its default, from a spec and from one file: the fit is
    // the model's own on the simulated data.
    let default = ode.replace("  ode_method = rk45\n  ode_reltol = 1e-10", "");
    let stated = default
        .replace("  seed ", "  ode_method = rk45\n  ode_reltol = 1e-1\n  ode_abstol = 10\n  seed ");
    let one = dir.path().join("coarse.ferx");
    std::fs::write(&one, &stated).unwrap();
    for path in [split(dir.path(), &stated, "simulation"), one] {
        let (fit, population) = run_model_simulate(path.to_str().unwrap()).unwrap();
        let own = |text: &str| {
            let parsed = ferx_core::parser::model_parser::parse_full_model(text).unwrap();
            let model = &parsed.model;
            let start = &model.default_params;
            ferx_core::fit(model, &population, start, &parsed.fit_options).unwrap().ofv
        };
        assert_eq!(fit.ofv.to_bits(), own(&default).to_bits(), "{}", path.display());
        let solver = "  maxiter = 0\n  ode_method = rk45\n  ode_reltol = 1e-1\n  ode_abstol = 10";
        assert_ne!(fit.ofv, own(&default.replace("  maxiter = 0", solver)), "the settings matter");
    }

    // A policy is never left out in silence: a run spec has no other use for it.
    let policy = "\n[adaptive_dosing]\n  observe = CENT / V\n  at = [24]\n  start_dose = 500\n  \
                  route = bolus(cmt=1)\n  dose_bounds = [250, 4000]\n  \
                  when signal < 10 : increase 25%\n";
    let with_policy = format!("{default}{policy}");
    let path = split(dir.path(), &with_policy, "simulation");
    let err = run_model_simulate(path.to_str().unwrap()).err().expect("a policy");
    assert_eq!(err.code(), Some("E_RUN_SPEC"), "{err}");
    assert!(err.to_string().contains("run it as an adaptive simulation"), "{err}");
    let one = dir.path().join("policy.ferx");
    std::fs::write(&one, with_policy).unwrap();
    let (fit, _) = run_model_simulate(one.to_str().unwrap()).unwrap();
    let note =
        |fit: &ferx_core::FitResult| fit.warnings.join("|").contains("policy is not applied");
    assert!(note(&fit) && !note(&fine_fit), "{:?}", fit.warnings);

    // Nor is a dataset, which a run on that dataset would read.
    let path = split(dir.path(), SIMULATED, "simulation");
    let plain = run_model_simulate(path.to_str().unwrap()).unwrap().0;
    let blocks = std::fs::read_to_string(&path).unwrap()
        + "\n[data]\n  path = none.csv\n[data_selection]\n  ignore_subjects = [2]\n";
    std::fs::write(&path, blocks).unwrap();
    let fit = run_model_simulate(path.to_str().unwrap()).unwrap().0;
    for block in ["data", "data_selection"] {
        let note = format!("the run spec's `[{block}]` is not read");
        assert!(fit.warnings.join("|").contains(&note), "{:?}", fit.warnings);
        assert!(!plain.warnings.join("|").contains(&note), "{:?}", plain.warnings);
    }

    let several = SIMULATED.replace("  seed ", "  n_sim = 2\n  seed ");
    let err = run_model_simulate(split(dir.path(), &several, "simulation").to_str().unwrap());
    let err = err.err().expect("several datasets").to_string();
    assert!(err.contains("`n_sim` above 1"), "{err}");
}

/// `ferx check` of a spec with a synthetic design finds what the run refuses, in the same words.
#[test]
fn a_check_of_a_synthetic_design_reports_what_its_run_refuses() {
    let dir = tempfile::tempdir().unwrap();
    let check = |path: &Path, data: Option<&str>| {
        let report = ferx_core::validate_model_file(path.to_str().unwrap(), data);
        report.diagnostics.into_iter().filter(|d| d.is_error()).collect::<Vec<_>>()
    };
    let weight = SIMULATED.replace("V  = TVV", "V  = TVV * WT / 70");
    let occasions = SIMULATED
        .replace("  sigma PROP", "  kappa KAPPA_CL ~ 0.01\n  sigma PROP")
        .replace("ETA_CL)\n  V", "ETA_CL + KAPPA_CL)\n  V");
    let ode_cmt = SIMULATED
        .replace("pk one_cpt_iv(cl=CL, v=V)", "ode(states=[CENT])")
        .replace(
            "[error_model]",
            "[odes]\n  d/dt(CENT) = -(CL / V) * CENT\n\n[scaling]\n  y = CENT / V\n\n[error_model]",
        )
        .replace("  seed ", "  cmt = 9\n  seed ");
    let mut of_models_line = Vec::new();
    let edited = |from: &str, to: &str| {
        assert!(SIMULATED.contains(from));
        SIMULATED.replace(from, to)
    };
    for (text, word) in [
        (edited("  seed ", "  n_sim = 3\n  seed "), "`n_sim` above 1"),
        (edited("  times    = [1, 6, 24]\n", "  horizon = 24\n"), "has no `times`"),
        (edited("  seed ", "  cmt = 9\n  seed "), "9"),
        (weight, "covariate WT"),
        // The refusal is about `[fit_options]`, which no file has here: there is no line.
        (occasions.replace("[fit_options]\n  maxiter = 0\n  covariance = false\n", ""), "occasion"),
        (occasions, "occasion"),
        (ode_cmt, "dose into compartment 9"),
    ] {
        let path = split(dir.path(), &text, "simulation");
        let run = run_model_simulate(path.to_str().unwrap()).err().expect(word);
        assert!(run.to_string().contains(word), "{run}");
        let refused = run.diagnostic().expect("a coded refusal");
        let found = check(&path, None);
        let [found] = &found[..] else { panic!("{word}: {found:?}") };
        assert_eq!(found.code, refused.code, "{word}");
        // A line of the model file is not one of the spec, so the message says which file.
        let blocks = std::fs::read_to_string(&path).unwrap();
        let in_spec = |block: &String| blocks.contains(&format!("[{block}]"));
        let of_model = found.line.is_some() && !found.block.as_ref().is_some_and(in_spec);
        let named =
            format!("in the model file {}: ", dir.path().join("runs/../model.ferx").display());
        let expected = if of_model { named + &refused.message } else { refused.message.clone() };
        assert_eq!(found.message, expected, "{word}");
        of_models_line.push(of_model);
    }
    assert!(of_models_line.contains(&true) && of_models_line.contains(&false));

    // A sound design, run options without a design, and a design beside a dataset, which such a
    // run does not read.
    let options = SIMULATED.split("  subjects").next().unwrap().to_string() + "  n_sim = 3\n";
    let data = dir.path().join("d.csv");
    std::fs::write(&data, "ID,TIME,DV,AMT,EVID\n1,0,.,100,1\n1,2,1,.,0\n").unwrap();
    let several = edited("  seed ", "  n_sim = 3\n  seed ");
    for (text, data) in [(SIMULATED, None), (&options, None), (&several, data.to_str())] {
        let found = check(&split(dir.path(), text, "simulation"), data);
        assert!(found.is_empty(), "{found:?}");
    }
    // A model with a dataset of its own: the file can run there, so what stops its design is a
    // warning. An argument's dataset leaves no design to check.
    let warned = |text: &str, data: Option<&str>| {
        let text = format!("[data]\n  path = d.csv\n\n{text}");
        let path = split(dir.path(), &text, "simulation");
        let report = ferx_core::validate_model_file(path.to_str().unwrap(), data);
        assert!(!report.diagnostics.iter().any(|d| d.is_error()), "{report:?}");
        let mut notes = report.diagnostics.into_iter().map(|d| d.message);
        notes.find(|m| m.contains("design cannot be simulated"))
    };
    let bad = edited("  seed ", "  cmt = 9\n  seed ");
    assert!(warned(&bad, None).expect("a warning").contains("compartment 9"));
    assert!(warned(&several, None).expect("a warning").contains("`n_sim` above 1"));
    assert_eq!(warned(SIMULATED, None), None);
    assert_eq!(warned(&options, None), None);
    assert_eq!(warned(&bad, data.to_str()), None);
    // A policy runs on a dataset, so its spec has no design to check.
    let policy =
        "\n[adaptive_dosing]\n  observe = central / V\n  at = [24]\n  start_dose = 500\n  \
                  route = bolus(cmt=1)\n  dose_bounds = [250, 4000]\n  \
                  when signal < 10 : increase 25%\n";
    let ode = several.replace("pk one_cpt_iv(cl=CL, v=V)", "ode(states=[central])").replace(
        "[error_model]",
        "[odes]\n  d/dt(central) = -(CL / V) * central\n\n[scaling]\n  y = central / V\n\n[error_model]",
    );
    let found = check(&split(dir.path(), &format!("{ode}{policy}"), "simulation"), None);
    assert!(found.is_empty(), "{found:?}");
}

/// The resolved spec of a model with `[priors] from_fit` names the bundle in full, so it loads
/// from any directory (#948).
#[test]
fn a_relative_prior_bundle_is_written_in_full() {
    // Below the working directory, so the model can also be given by a relative path.
    let cwd = std::env::current_dir().unwrap();
    let dir = tempfile::tempdir_in(&cwd).unwrap();
    let source = SIMULATED.split("[simulation]").next().unwrap();
    let one = dir.path().join("parent.ferx");
    std::fs::write(&one, SIMULATED).unwrap();
    let (mut fit, population) = run_model_simulate(one.to_str().unwrap()).unwrap();
    // An import refuses an estimate without a standard error.
    fit.se_theta = Some(fit.theta.iter().map(|t| 0.01 * t).collect());
    fit.se_omega = Some(vec![1e-3; 1]);
    fit.se_sigma = Some(vec![1e-3; 1]);
    let bundle = dir.path().join("parent.fitrx");
    ferx_core::io::fitrx::save_fit(&fit, &population, source, &bundle, Default::default()).unwrap();

    let child = dir.path().join("child.ferx");
    let priors = "[priors]\n  from_fit = \"parent.fitrx\"\n";
    std::fs::write(&child, format!("{SIMULATED}\n{priors}")).unwrap();
    let again = dir.path().join("elsewhere/again.ferx");
    std::fs::create_dir(dir.path().join("elsewhere")).unwrap();
    let relative = child.strip_prefix(&cwd).unwrap();
    assert!(relative.is_relative());
    for path in [child.as_path(), relative] {
        let mut spec = RunSpec::load(path).unwrap_or_else(|e| panic!("{e}"));
        assert!(!spec.parsed.model.priors.is_empty());
        let run = spec.resolve_static(&RunArguments::default()).unwrap();
        std::fs::write(&again, run.record.resolved_text.unwrap()).unwrap();
        let again = RunSpec::load(&again).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(again.parsed.model.priors.len(), spec.parsed.model.priors.len());
    }
}
