//! The `.ferxsim` run spec (#948): loading, refusals, options, overrides, resolved text.

use super::*;
use crate::api::validate_model_file;
use crate::types::ReaderSettings;

const MODEL: &str = "\
[parameters]
  theta TVCL(4.0, 0.1, 50.0)
  theta TVV(80.0, 5.0, 300.0)
  omega ETA_CL ~ 0.09
  sigma ADD ~ 1.0

[covariates]
  WT continuous

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV

[structural_model]
  ode(states=[CENT])

[odes]
  d/dt(CENT) = -(CL / V) * CENT

[scaling]
  y = CENT / V

[error_model]
  DV ~ additive(ADD)
";

/// Reads `WT`, which only the model declares.
const POLICY: &str = "\
[adaptive_dosing]
  observe     = CENT / V * WT / 70
  at          = every 24 from 0 to 72
  start_dose  = 500
  route       = bolus(cmt=1)
  dose_bounds = [250, 4000]
  when signal < 10 : increase 25%
";

const DATA: &str = "\
ID,TIME,DV,AMT,EVID,CMT,WT
1,0,0,0,0,1,60
1,12,0,0,0,1,60
1,90,0,0,0,1,60
2,0,0,0,0,1,80
2,12,0,0,0,1,80
2,90,0,0,0,1,80
";

struct Files(tempfile::TempDir);

impl Files {
    /// A model in `models/`, its data beside the spec in `runs/`.
    fn new(model: &str) -> Self {
        let files = Self(tempfile::tempdir().unwrap());
        files.write("models/m.ferx", model);
        files.write("runs/d.csv", DATA);
        files
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let path = self.0.path().join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        path
    }

    fn spec(&self, text: &str) -> PathBuf {
        self.write("runs/s.ferxsim", text)
    }
}

const HEAD: &str = "[model]\n  path = ../models/m.ferx\n[data]\n  path = d.csv\n";

fn load(files: &Files, blocks: &str) -> RunSpec {
    RunSpec::load(files.spec(&format!("{HEAD}{blocks}"))).unwrap_or_else(|e| panic!("{e}"))
}

/// Read, bind and simulate `spec` as its caller does.
fn run(mut spec: RunSpec, args: &RunArguments) -> (ResolvedRun, AdaptiveSimulationResult) {
    let run = spec.resolve_adaptive(args).unwrap_or_else(|e| panic!("{e}"));
    let result = simulate(spec, &run).unwrap_or_else(|e| panic!("{e}"));
    (run, result)
}

fn simulate(mut spec: RunSpec, run: &ResolvedRun) -> Result<AdaptiveSimulationResult, EngineError> {
    let r = ReaderSettings::from_parsed(&spec.parsed);
    let (mut population, _) = crate::api::run::read_population_for_simulation(
        &spec.parsed.model,
        &r.covariate_decls,
        run.data.as_deref().expect("a dataset"),
        None,
        None,
        None,
        &r.column_map,
    )
    .unwrap();
    crate::bind_theta_levels(&mut spec.parsed, &spec.text, &mut population).unwrap();
    let RunSpec { parsed, .. } = &mut spec;
    run.apply_solver(&mut parsed.model, &parsed.fit_options).unwrap();
    let model = &parsed.model;
    let inputs = AdaptiveInputs::new(&model.default_params);
    let policy = parsed.adaptive_dosing.as_ref().unwrap();
    simulate_adaptive_run(run, model, &population, &inputs, policy)
}

/// Every number a run returns, to the bit.
fn bits(r: &AdaptiveSimulationResult) -> String {
    let rows: Vec<_> = r
        .trajectories
        .iter()
        .map(|t| (&t.id, t.sim, t.time.to_bits(), t.ipred.to_bits()))
        .collect();
    // `Debug` prints a float in the shortest form that reads back to the same bits.
    format!("{rows:?}{:?}{:?}{:?}", r.ledger, r.decisions, r.metrics)
}

fn arguments(options: &[(&str, &str)]) -> RunArguments {
    let mut args = RunArguments::default();
    for (key, value) in options {
        args.options.set(key, value).unwrap();
    }
    args
}

fn overrides(run: &ResolvedRun) -> Vec<(String, Option<String>, Option<String>)> {
    run.record
        .verification
        .iter()
        .filter(|r| matches!(r.check, VerificationCheck::Override(_)))
        .map(|r| (r.check.to_string(), r.expected.clone(), r.found.clone()))
        .collect()
}

/// Every refusal of a spec: its code, the spec's own line, and what the message must and must
/// not say. `ferx check` reports the same code and line.
#[test]
fn each_refusal_names_the_spec_its_line_and_its_cause() {
    let head = "[model]\n  path = ../models/m.ferx\n";
    let both = format!("{MODEL}\n[simulation]\n  times = [1]\n");
    // (model text, spec text, code, line, says, never says)
    type Row<'a> = (&'a str, String, &'a str, Option<usize>, &'a [&'a str], &'a [&'a str]);
    let table: Vec<Row> = vec![
        (MODEL, POLICY.into(), "E_RUN_SPEC", None, &["add `[model]`"], &["unknown"]),
        (MODEL, "[model]\n".into(), "E_RUN_SPEC", Some(1), &["add `[model]`"], &["unknown"]),
        (
            MODEL,
            "[model]\n  file = m.ferx\n".into(),
            "E_RUN_SPEC",
            Some(2),
            &["unknown `[model]` key `file`"],
            &["add `[model]`"],
        ),
        (MODEL, "[model]\n  m.ferx\n".into(), "E_RUN_SPEC", Some(2), &["`m.ferx` is not"], &[]),
        (MODEL, "[model]\n  path =\n".into(), "E_RUN_SPEC", Some(2), &["takes one `path"], &[]),
        (
            MODEL,
            format!("{head}  path = other.ferx\n"),
            "E_RUN_SPEC",
            Some(3),
            &["takes one `path"],
            &[],
        ),
        (
            MODEL,
            "[model]\n  path = gone.ferx\n".into(),
            "E_MODEL_READ",
            Some(2),
            &["cannot read the model file", "gone.ferx"],
            &["parsing"],
        ),
        (
            MODEL,
            format!("{head}[fit_options]\n  ode_reltol = 1e-6\n"),
            "E_RUN_SPEC",
            Some(3),
            &["cannot hold `[fit_options]`", "`ode_reltol`"],
            &["unknown"],
        ),
        (
            MODEL,
            format!("{head}[odes]\n"),
            "E_RUN_SPEC",
            Some(3),
            &["`[odes]` belongs to the model file"],
            &["unknown", "fit_options"],
        ),
        (
            MODEL,
            format!("{head}[simulatoin]\n"),
            "E_RUN_SPEC",
            Some(3),
            &["unknown block `[simulatoin]`"],
            &["belongs to the model file"],
        ),
        (
            MODEL,
            format!("{head}[data one]\n"),
            "E_RUN_SPEC",
            Some(3),
            &["does not take an instance name"],
            &["unknown"],
        ),
        (
            MODEL,
            format!("{head}[data]\n[data]\n"),
            "E_RUN_SPEC",
            Some(4),
            &["already on line 3"],
            &["model file"],
        ),
        (MODEL, format!("seed = 1\n{head}"), "E_RUN_SPEC", Some(1), &["outside any block"], &[]),
        (
            &both,
            format!("{head}\n[simulation]\n  seed = 1\n"),
            "E_RUN_SPEC",
            Some(4),
            &["`[simulation]` is also in the model file", "m.ferx (line 26)", "s.ferxsim:4"],
            &["unknown"],
        ),
        (
            MODEL,
            format!("{head}# a comment\n{POLICY}[simulation]\n  seed = 1\n  sede = 2\n"),
            "E_PARSE",
            Some(13),
            &["[simulation]", "sede"],
            &["m.ferx"],
        ),
        (
            MODEL,
            format!("{head}{}", POLICY.replace("= 500", "= 5")),
            "E_PARSE",
            Some(6),
            &["[adaptive_dosing]", "start_dose"],
            &["m.ferx"],
        ),
        // The message has the word "at", which is also a key, on line 5.
        (
            MODEL,
            format!("{head}{POLICY}  reference = other\n"),
            "E_PARSE",
            Some(10),
            &["reference must be `fixed`", "at every due point"],
            &["m.ferx"],
        ),
        (
            MODEL,
            format!("{head}[data_selection]\n  ignore = WT ~~ 3\n"),
            "E_PARSE",
            Some(4),
            &["[data_selection]"],
            &["m.ferx"],
        ),
        (
            MODEL,
            format!("{head}[data]\n  path = \"\"\n"),
            "E_PARSE",
            Some(4),
            &["[data]", "empty `path`"],
            &["m.ferx"],
        ),
        (
            MODEL,
            format!("{head}[simulation]\n  times = [1]\n  verify = false\n"),
            "E_PARSE",
            Some(5),
            &["`verify` steers an adaptive run only"],
            &["m.ferx"],
        ),
    ];
    for (model, text, code, line, says, never) in table {
        let files = Files::new(model);
        let path = files.spec(&text);
        let err = RunSpec::load(&path).err().unwrap_or_else(|| panic!("accepted:\n{text}"));
        let shown = err.to_string();
        assert_eq!(err.code(), Some(code), "{shown}");
        let d = err.diagnostic().unwrap();
        assert_eq!(d.line, line, "{shown}\n{text}");
        assert!(shown.starts_with(&path.display().to_string()), "{shown}");
        for s in says {
            assert!(shown.contains(s), "`{s}` not in: {shown}");
        }
        for s in never {
            assert!(!shown.contains(s), "`{s}` in: {shown}");
        }
        let report = validate_model_file(path.to_str().unwrap(), None);
        let found: Vec<_> =
            report.diagnostics.iter().map(|d| (d.code.as_str(), d.line, &d.message)).collect();
        assert_eq!(found, [(code, line, &d.message)], "ferx check");
    }
}

/// The other side of the refusals: a spec whose blocks are in no other file loads, reads its
/// paths from its own directory, reads a covariate only the model declares, and checks clean.
#[test]
fn a_valid_spec_loads_and_checks_clean() {
    let files = Files::new(MODEL);
    let spec = load(&files, POLICY);
    let data = spec.parsed.data_path.clone().unwrap();
    assert_eq!(std::fs::read_to_string(&data).unwrap(), DATA);
    assert_eq!(spec.model_text, MODEL);
    assert_eq!(spec.model_hash, sha256_bytes(MODEL.as_bytes()));
    assert_eq!(spec.parsed.block_lines["adaptive_dosing"], 5, "the spec's line");
    assert_eq!(spec.parsed.block_lines["odes"], 17, "the model's line");
    let codes = |blocks: &str| -> Vec<String> {
        let path = files.spec(&format!("{HEAD}{blocks}"));
        let report = validate_model_file(path.to_str().unwrap(), None);
        report.diagnostics.into_iter().map(|d| d.code).collect()
    };
    // The policy gives the doses, so a dataset without any is no finding; a static run on it is.
    assert_eq!(codes(POLICY), Vec::<String>::new());
    assert_eq!(codes("[simulation]\n  seed = 1\n"), ["W_NO_DOSES"]);
}

/// A fault in the model file is reported as that file's, by a run and by `ferx check`.
#[test]
fn a_fault_of_the_model_file_names_that_file() {
    let files = Files::new(&MODEL.replace("[scaling]", "[scalling]"));
    let path = files.spec(&format!("{HEAD}{POLICY}"));
    let err = RunSpec::load(&path).err().unwrap();
    assert_eq!(err.code(), Some("E_UNKNOWN_BLOCK"), "{err}");
    let report = validate_model_file(path.to_str().unwrap(), None);
    // The check prints the line beside the message; the run's message holds it.
    let line = 1 + MODEL.lines().position(|l| l == "[scaling]").unwrap();
    assert_eq!(report.diagnostics[0].line, Some(line));
    assert!(err.to_string().contains(&format!("(line {line})")), "{err}");
    for message in [err.to_string(), report.diagnostics[0].message.clone()] {
        assert_eq!(message.matches("m.ferx").count(), 1, "{message}");
        assert!(message.contains("[scalling]"), "{message}");
    }
}

/// Each `resolve_*` starts from the files, whatever an earlier one was given.
#[test]
fn resolving_again_starts_from_the_files() {
    let own =
        "\n[data]\n  path = ../runs/d.csv\n  WT = KG\n[data_selection]\n  ignore = TIME == 12\n";
    let files = Files::new(&format!("{MODEL}{own}"));
    let mut other = RunArguments::default();
    other.data = Some(files.write("one.csv", DATA).display().to_string());
    let mut same = RunArguments::default();
    same.data = Some(files.0.path().join("runs/d.csv").display().to_string());
    let none = RunArguments::default();
    let path = files.spec(&format!("[model]\n  path = ../models/m.ferx\n{POLICY}"));
    let mut spec = RunSpec::load(path).unwrap();
    for (args, rules, rows) in
        [(&none, 1, 0), (&other, 0, 1), (&same, 1, 0), (&other, 0, 1), (&none, 1, 0)]
    {
        let run = spec.resolve_adaptive(args).unwrap();
        let reader = ReaderSettings::from_parsed(&spec.parsed);
        assert_eq!((reader.column_map.len(), reader.ignore_exprs.len()), (rules, rules));
        assert_eq!(overrides(&run).len(), rows);
        assert!(run.data.is_some());
    }
}

/// A `[data]` block of the spec that names no dataset still replaces the model's, and says so
/// unless an argument names one.
#[test]
fn a_data_block_without_a_path_is_reported() {
    let files = Files::new(&format!("{MODEL}\n[data]\n  path = ../runs/d.csv\n"));
    let path =
        files.spec(&format!("[model]\n  path = ../models/m.ferx\n[data]\n  WT = KG\n{POLICY}"));
    let mut args = RunArguments::default();
    let run = RunSpec::load(&path).unwrap().resolve_adaptive(&args).unwrap();
    assert_eq!(run.data, None);
    assert!(run.warnings.join("|").contains("the run has no dataset"), "{:?}", run.warnings);
    args.data = Some(files.write("one.csv", DATA).display().to_string());
    let run = RunSpec::load(&path).unwrap().resolve_adaptive(&args).unwrap();
    assert!(!run.warnings.join("|").contains("no dataset"), "{:?}", run.warnings);
    // Without a dataset in the model file nothing is replaced.
    let files = Files::new(MODEL);
    let path =
        files.spec(&format!("[model]\n  path = ../models/m.ferx\n[data]\n  WT = KG\n{POLICY}"));
    let run = RunSpec::load(path).unwrap().resolve_adaptive(&RunArguments::default()).unwrap();
    assert!(!run.warnings.join("|").contains("no dataset"), "{:?}", run.warnings);
}

/// The spec's `[data]` renames and `[data_selection]` reach the data read.
#[test]
fn the_specs_data_blocks_reach_the_reader() {
    let files = Files::new(MODEL);
    let blocks = format!("  DV = conc\n[data_selection]\n  ignore = WT > 70\n{POLICY}");
    let reader = ReaderSettings::from_parsed(&load(&files, &blocks).parsed);
    assert_eq!(reader.column_map, [("DV".to_string(), "conc".to_string())]);
    assert_eq!(reader.ignore_exprs, ["WT > 70"]);
}

/// A dataset's renames and selection belong to that dataset: the model's reach the read only
/// when the run is on the model's own data, and each rule left out is reported.
#[test]
fn a_models_data_rules_stay_with_the_models_data() {
    let own =
        "\n[data]\n  path = ../runs/d.csv\n  WT = KG\n[data_selection]\n  ignore = TIME == 12\n";
    let model = format!("{MODEL}{own}");
    let files = Files::new(&model);
    files.write("runs/d.csv", &DATA.replace("WT", "KG"));
    let one = DATA.lines().take(4).collect::<Vec<_>>().join("\n");
    let one = files.write("runs/one.csv", &one).display().to_string();
    let same = files.0.path().join("runs/d.csv").display().to_string();
    let named = "[data]\n  path = one.csv\n";
    let rule = "[data_selection]\n  ignore = TIME == 90\n";
    let copied = "[data_selection]\n  ignore=TIME==12\n";
    let twelve: &[&str] = &["TIME == 12"];
    // (case, spec blocks, `data` argument, renamed, rules read, rules reported)
    type Row<'a> = (&'a str, String, Option<&'a String>, bool, &'a [&'a str], &'a [&'a str]);
    let table: Vec<Row> = vec![
        ("the model's data", String::new(), None, true, twelve, &[]),
        ("the model's data as an argument", String::new(), Some(&same), true, twelve, &[]),
        ("the spec's data", named.into(), None, false, &[], &["[data]", "[data_selection]"]),
        (
            "an argument's data",
            String::new(),
            Some(&one),
            false,
            &[],
            &["[data]", "[data_selection]"],
        ),
        (
            "the spec's data and rule",
            format!("{named}{rule}"),
            None,
            false,
            &["TIME == 90"],
            &["[data]", "[data_selection]"],
        ),
        ("the spec's rule", rule.into(), None, true, &["TIME == 90"], &["[data_selection]"]),
        (
            "the spec's rule, an argument's data",
            rule.into(),
            Some(&one),
            false,
            &["TIME == 90"],
            &["[data]", "[data_selection]"],
        ),
        (
            "the model's rule repeated",
            format!("{named}{copied}"),
            None,
            false,
            &["TIME==12"],
            &["[data]"],
        ),
    ];
    for (case, blocks, data, renamed, rules, reported) in table {
        let text = format!("[model]\n  path = ../models/m.ferx\n{blocks}{POLICY}");
        let mut args = RunArguments::default();
        args.data = data.cloned();
        let mut spec = RunSpec::load(files.spec(&text)).unwrap_or_else(|e| panic!("{case}: {e}"));
        let run = spec.resolve_adaptive(&args).unwrap();
        let reader = ReaderSettings::from_parsed(&spec.parsed);
        assert_eq!(!reader.column_map.is_empty(), renamed, "{case}");
        let read: Vec<String> = reader.ignore_exprs.iter().map(|e| e.replace(' ', "")).collect();
        let want: Vec<String> = rules.iter().map(|e| e.replace(' ', "")).collect();
        assert_eq!(read, want, "{case}");
        let notes: Vec<&String> =
            run.warnings.iter().filter(|w| w.contains("does not use the model file's")).collect();
        assert_eq!(notes.len(), reported.len(), "{case}: {notes:?}");
        for (note, block) in notes.iter().zip(reported) {
            let rule = if *block == "[data]" { "`WT = KG`" } else { "`ignore = TIME == 12`" };
            assert!(note.contains(&format!("model file's `{block}`")), "{case}: {note}");
            assert!(note.contains(rule) && !note.contains("d.csv"), "{case}: {note}");
            assert!(note.contains(&format!("run spec's `{block}`")), "{case}: {note}");
        }
        // The resolved text reads the same records.
        let text = run.record.resolved_text.clone().unwrap();
        let mut again = RunSpec::load(files.write("elsewhere/r.ferxsim", &text)).unwrap();
        let rerun = again.resolve_adaptive(&RunArguments::default()).unwrap();
        assert!(overrides(&rerun).is_empty(), "{case}");
        let same_file = |d: &Option<String>| std::fs::canonicalize(d.as_ref().unwrap()).unwrap();
        assert_eq!(same_file(&rerun.data), same_file(&run.data), "{case}");
        let read = ReaderSettings::from_parsed(&again.parsed);
        assert_eq!(read.column_map, reader.column_map, "{case}");
        assert_eq!(read.ignore_exprs, reader.ignore_exprs, "{case}");
    }

    // With the policy in the model file the resolved text is a model file, which keeps none of
    // the rules left out.
    let files = Files::new(&format!("{model}{POLICY}"));
    files.write("runs/one.csv", &std::fs::read_to_string(&one).unwrap());
    let path = files.spec(&format!("[model]\n  path = ../models/m.ferx\n{named}"));
    let run = RunSpec::load(&path).unwrap().resolve_adaptive(&RunArguments::default()).unwrap();
    let text = run.record.resolved_text.unwrap();
    assert!(!text.contains("[model]") && !text.contains("TIME == 12") && !text.contains("KG"));

    // A model file run on its own keeps its rules on any dataset (ferx-r#905).
    let mut alone = RunSpec::load(files.0.path().join("models/m.ferx")).unwrap();
    let mut args = RunArguments::default();
    args.data = Some(one.clone());
    let run = alone.resolve_adaptive(&args).unwrap();
    assert_eq!(ReaderSettings::from_parsed(&alone.parsed).ignore_exprs, ["TIME == 12"]);
    assert!(run.warnings.is_empty(), "{:?}", run.warnings);

    // `ferx check --data` checks the run on that dataset: `one.csv` has no `KG`.
    let path = files.spec("[model]\n  path = ../models/m.ferx\n");
    let report = validate_model_file(path.to_str().unwrap(), Some(&one));
    let codes: Vec<_> = report.diagnostics.iter().map(|d| d.code.as_str()).collect();
    assert!(!report.diagnostics.iter().any(|d| d.is_error()), "{:?}", report.diagnostics);
    assert!(codes.contains(&"W_DATA_PATH_OVERRIDE") && codes.contains(&"W_RUN_SPEC"), "{codes:?}");
}

/// A selection rule in the model's `[fit_options]` stays with the model's data as one in its
/// `[data_selection]` does; the options beside it go with the model.
#[test]
fn selection_rules_of_fit_options_stay_with_the_models_data() {
    let options = "\n[data]\n  PATH = ../runs/d.csv\n[fit_options]\n  ignore = TIME == 12\n  \
                   maxiter = 7\n  accept = WT > 1\n  ignore_subjects = [2] # why\n";
    let files = Files::new(&format!("{MODEL}{options}"));
    let one = files.write("runs/one.csv", DATA).display().to_string();
    let named = "[data]\n  path = one.csv\n";
    let rule = "[data_selection]\n  ignore = TIME == 90\n";
    let copied = "[data_selection]\n  ignore_subjects=[2]\n  ignore=TIME==12\n  accept=WT>1\n";
    // (spec blocks, `data` argument, rules read, rules reported)
    type Row<'a> = (String, Option<&'a String>, [usize; 3], bool);
    let table: [Row; 5] = [
        (String::new(), None, [1, 1, 1], false),
        (named.into(), None, [0, 0, 0], true),
        (String::new(), Some(&one), [0, 0, 0], true),
        (rule.into(), None, [1, 0, 0], true),
        (format!("{named}{copied}"), None, [1, 1, 1], false),
    ];
    for (blocks, data, rules, reported) in table {
        let text = format!("[model]\n  path = ../models/m.ferx\n{blocks}{POLICY}");
        let mut args = RunArguments::default();
        args.data = data.cloned();
        let mut spec = RunSpec::load(files.spec(&text)).unwrap_or_else(|e| panic!("{e}"));
        let run = spec.resolve_adaptive(&args).unwrap();
        let read = ReaderSettings::from_parsed(&spec.parsed);
        let count = [read.ignore_exprs.len(), read.accept_exprs.len(), read.ignore_subjects.len()];
        assert_eq!(count, rules, "{blocks}");
        assert_eq!(spec.parsed.fit_options.outer_maxiter, 7);
        let notes = run.warnings.join("|");
        for rule in ["`ignore = TIME == 12`", "`accept = WT > 1`", "`ignore_subjects = [2]`"] {
            assert_eq!(notes.contains(rule), reported, "{blocks}: {notes}");
        }
        assert_eq!(notes.contains("model file's `[fit_options]`"), reported, "{notes}");
        // The dataset's path is no rule to repeat, however the key is written.
        assert!(!notes.contains("maxiter") && !notes.contains("PATH"), "{notes}");
    }
}

/// A line of the spec is read as the same line of a model file is, comments included.
#[test]
fn a_data_path_is_read_as_in_a_model_file() {
    let files = Files::new(MODEL);
    for path in ["pat's.csv # note", "\"a#b.csv\"", "'d.csv'", "d.csv // note"] {
        let blocks = format!("[data]\n  path = {path}\n{POLICY}");
        let one = files.write("runs/one.ferx", &format!("{MODEL}\n{blocks}"));
        let spec = files.spec(&format!("[model]\n  path = ../models/m.ferx\n{blocks}"));
        let data = |file: PathBuf| RunSpec::load(file).unwrap().parsed.data_path.unwrap();
        assert_eq!(data(spec), data(one), "{path}");
    }
}

/// A run spec is known by its extension, in any case, before it can be read.
#[test]
fn the_extension_ignores_case() {
    for (name, is_spec) in [("a.ferxsim", true), ("a.FERXSIM", true), ("a.ferx", false)] {
        assert_eq!(is_run_spec_path(Path::new(name)), is_spec, "{name}");
    }
}

/// `ferx check` reports what needs the model or the data, at the spec's line.
#[test]
fn a_check_reports_the_refusals_of_a_run() {
    let files = Files::new(MODEL);
    let errors = |blocks: &str| -> Vec<(String, Option<usize>)> {
        let path = files.spec(&format!("{HEAD}{blocks}"));
        let report = validate_model_file(path.to_str().unwrap(), None);
        let errors = report.diagnostics.into_iter().filter(|d| d.is_error());
        errors.map(|d| (d.code, d.line)).collect()
    };
    let unread = POLICY.replace("WT / 70", "AGE / 70");
    assert_eq!(errors(&unread), [("E_MISSING_COVARIATE".to_string(), Some(5))]);
    let no_cmt = POLICY.replace("cmt=1", "cmt=3");
    assert_eq!(errors(&no_cmt), [("E_ADAPTIVE_SPEC".to_string(), Some(5))]);
    let capped = format!("{POLICY}[simulation]\n  max_decisions = 3\n");
    assert_eq!(errors(&capped), [("E_ADAPTIVE_OPTIONS".to_string(), None)]);

    // Without a dataset the policy is still compiled against the model, and a covariate is
    // not yet missing.
    let assay = POLICY.replace("observe     = CENT / V * WT / 70", "with_assay_error = true");
    let assay = assay.replace("  when", "  assay_cmt = 3\n  when");
    for (policy, want) in [(&assay, 1), (&unread, 0)] {
        let path = files.spec(&format!("[model]\n  path = ../models/m.ferx\n{policy}"));
        let report = validate_model_file(path.to_str().unwrap(), None);
        let errors: Vec<_> = report.diagnostics.iter().filter(|d| d.is_error()).collect();
        assert_eq!(errors.len(), want, "{errors:?}");
    }

    // A static run: the checks of its data.
    let covariate = MODEL.replace("V  = TVV", "V  = TVV * AGE");
    // Declared, the reader refuses the missing column; undeclared, only those checks see it.
    let declared = covariate.replace("  WT continuous", "  WT continuous\n  AGE continuous");
    let undeclared = covariate.replace("[covariates]\n  WT continuous\n", "");
    assert!(!undeclared.contains("[covariates]"));
    for model in [declared, undeclared] {
        let static_run = Files::new(&model);
        let path = static_run.spec(HEAD);
        let report = validate_model_file(path.to_str().unwrap(), None);
        let codes: Vec<_> =
            report.diagnostics.iter().filter(|d| d.is_error()).map(|d| d.code.as_str()).collect();
        assert_eq!(codes, ["E_MISSING_COVARIATE"]);
    }

    // A level block binds to the run's dataset, which has no `STUDY`.
    let levels = MODEL.replace("theta TVV(80.0,", "theta TVV[STUDY](80.0,");
    let path = Files::new(&levels);
    let report = validate_model_file(path.spec(HEAD).to_str().unwrap(), None);
    let found: Vec<_> = report.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(found.iter().any(|d| d.code == "E_THETA_LEVEL_BINDING"), "{found:?}");

    // A warning of the model's own parse.
    let deprecated = Files::new(&format!("{MODEL}\n[initial_values]\n  x = 1\n"));
    let report = validate_model_file(deprecated.spec(HEAD).to_str().unwrap(), None);
    let codes: Vec<_> = report.diagnostics.iter().map(|d| d.code.as_str()).collect();
    assert!(codes.contains(&"W_DEPRECATED_BLOCK"), "{codes:?}");

    // A line number in the message is the spec's own.
    let path = files.spec("[model]\n  path = ../models/m.ferx\n[simulation]\n  model = foo\n");
    let report = validate_model_file(path.to_str().unwrap(), None);
    let [found] = &report.diagnostics[..] else { panic!("{report:?}") };
    assert!(found.message.contains("`model foo` (line 4) is inside"), "{}", found.message);

    // A selection that leaves no subject, with a policy and without: that alone, not what no
    // subject is left to carry. One subject is enough.
    for policy in [POLICY, ""] {
        let files = Files::new(&MODEL.replace("V  = TVV", "V  = TVV * WT / 70"));
        for (ids, want) in [("1, 2", Some(("E_NO_SCORED_OBSERVATIONS", Some(5)))), ("1", None)] {
            let rule = format!("[data_selection]\n  ignore_subjects = [{ids}]\n");
            let path = files.spec(&format!("{HEAD}{rule}{policy}"));
            let report = validate_model_file(path.to_str().unwrap(), None);
            let errors = report.diagnostics.iter().filter(|d| d.is_error());
            let errors: Vec<_> = errors.map(|d| (d.code.as_str(), d.line)).collect();
            assert_eq!(errors, Vec::from_iter(want), "{report:?}");
        }
    }

    // A note of the run is a warning of the check.
    let path = files.spec(&format!("{HEAD}{POLICY}[simulation]\n  times = [1]\n"));
    let report = validate_model_file(path.to_str().unwrap(), None);
    assert!(report.diagnostics.iter().any(|d| d.code == "W_RUN_SPEC"), "{report:?}");

    let path = files.spec(&format!("{HEAD}{POLICY}"));
    let overridden = crate::api::validate_model_file_with(
        path.to_str().unwrap(),
        None,
        &[("ode_reltol".to_string(), "1e-6".to_string())],
    );
    assert_eq!(overridden.diagnostics[0].code, "E_FIT_OPTION");
}

/// A model file does not take the spec's block, and the block is offered to nobody there.
#[test]
fn a_model_file_refuses_the_model_block() {
    let files = Files::new(MODEL);
    let model = files.write("m2.ferx", &format!("{MODEL}\n[model]\n  path = m.ferx\n"));
    let err = crate::parse_full_model_file(&model).err().unwrap();
    assert!(err.contains("names the model of a run spec"), "{err}");
    assert!(!known_block_names().contains(&RUN_SPEC_MODEL_BLOCK));
}

#[test]
fn a_run_without_a_policy_names_both_files() {
    let files = Files::new(MODEL);
    let err = load(&files, "").resolve_adaptive(&RunArguments::default()).unwrap_err();
    let shown = err.to_string();
    assert_eq!(err.code(), Some("E_RUN_SPEC"));
    assert!(shown.contains("s.ferxsim") && shown.contains("m.ferx"), "{shown}");
    let mut alone = RunSpec::load(files.0.path().join("models/m.ferx")).unwrap();
    let shown = alone.resolve_adaptive(&RunArguments::default()).unwrap_err().to_string();
    assert!(shown.contains("the model file has none") && !shown.contains("spec"), "{shown}");
    // A static run of the same spec has all it needs; one with a policy would drop it.
    assert!(load(&files, "").resolve_static(&RunArguments::default()).is_ok());
    let err = load(&files, POLICY).resolve_static(&RunArguments::default()).unwrap_err();
    assert!(err.to_string().contains("run it as an adaptive simulation"), "{err}");
}

#[test]
fn a_static_run_refuses_an_adaptive_argument() {
    let files = Files::new(MODEL);
    for (key, value) in [("n_reps", "2"), ("verify", "false"), ("max_decisions", "9")] {
        let err = load(&files, "").resolve_static(&arguments(&[(key, value)])).unwrap_err();
        assert!(err.to_string().contains(&format!("`{key}` steers an adaptive")), "{err}");
    }
    let mut args = RunArguments::default();
    args.reference = Some(AdaptiveReference::default());
    let err = load(&files, "").resolve_static(&args).unwrap_err();
    assert!(err.to_string().contains("`reference` steers an adaptive"), "{err}");
    let run = load(&files, "").resolve_static(&arguments(&[("n_sim", "3")])).unwrap();
    assert_eq!((run.options.n_sim, run.options.n_reps), (Some(3), None));
}

/// A run of `[simulation]` holding one key.
fn run_with(line: &str) -> AdaptiveSimulationResult {
    let files = Files::new(MODEL);
    run(load(&files, &format!("{POLICY}[simulation]\n  {line}\n")), &RunArguments::default()).1
}

#[test]
fn the_specs_seed_reaches_the_run() {
    assert_eq!(run_with("seed = 7").manifest.seed, Some(7));
    assert_eq!(run_with("n_sim = 1").manifest.seed, Some(42), "the default");
}

#[test]
fn the_specs_n_sim_reaches_the_run() {
    assert_eq!(run_with("n_sim = 3").ledger.iter().map(|e| e.sim).max(), Some(3));
}

#[test]
fn the_specs_n_reps_reaches_the_run() {
    assert_eq!(run_with("n_reps = 2").ledger.iter().map(|e| e.rep).max(), Some(2));
}

#[test]
fn the_specs_verify_reaches_the_run() {
    let files = Files::new(MODEL);
    for (line, want) in [("verify = false", false), ("verify = true", true), ("seed = 1", true)] {
        let mut spec = load(&files, &format!("{POLICY}[simulation]\n  {line}\n"));
        let run = spec.resolve_adaptive(&RunArguments::default()).unwrap();
        assert_eq!(adaptive_options(&run.options).verify, want, "{line}");
    }
}

#[test]
fn the_specs_max_decisions_reaches_the_run() {
    let files = Files::new(MODEL);
    let mut spec = load(&files, &format!("{POLICY}[simulation]\n  max_decisions = 3\n"));
    let resolved = spec.resolve_adaptive(&RunArguments::default()).unwrap();
    let err = simulate(spec, &resolved).unwrap_err();
    assert_eq!(err.code(), Some("E_ADAPTIVE_OPTIONS"), "{err}");
    assert_eq!(run_with("max_decisions = 4").decisions.len(), 8, "4 decisions, 2 subjects");
}

/// The solver options of the model a run integrates, for one `[simulation]` line.
fn solver_with(line: &str) -> (String, f64, f64) {
    let files = Files::new(MODEL);
    let mut spec = load(&files, &format!("{POLICY}[simulation]\n  {line}\n"));
    let run = spec.resolve_adaptive(&RunArguments::default()).unwrap();
    run.apply_solver(&mut spec.parsed.model, &spec.parsed.fit_options).unwrap();
    let s = &spec.parsed.model.ode_spec.as_ref().unwrap().solver_opts;
    (s.method.as_str().to_string(), s.reltol, s.abstol)
}

#[test]
fn the_specs_ode_method_reaches_the_solver() {
    assert_eq!(solver_with("ode_method = rodas5p").0, "rodas5p");
}

#[test]
fn the_specs_ode_reltol_reaches_the_solver() {
    assert_eq!(solver_with("ode_reltol = 3e-9").1, 3e-9);
}

#[test]
fn the_specs_ode_abstol_reaches_the_solver() {
    assert_eq!(solver_with("ode_abstol = 5e-11").2, 5e-11);
}

/// A run whose model kept its own solver settings is refused, not integrated at them.
#[test]
fn a_model_without_the_runs_solver_settings_is_refused() {
    let files = Files::new(MODEL);
    for setting in ["ode_reltol = 3e-9", "ode_abstol = 3e-9", "ode_method = rodas4"] {
        let mut spec = load(&files, &format!("{POLICY}[simulation]\n  {setting}\n"));
        let run = spec.resolve_adaptive(&RunArguments::default()).unwrap();
        let population = crate::read_nonmem_csv(Path::new(run.data.as_ref().unwrap()), None, None);
        let model = &spec.parsed.model;
        let policy = spec.parsed.adaptive_dosing.as_ref().unwrap();
        let inputs = AdaptiveInputs::new(&model.default_params);
        let err = simulate_adaptive_run(&run, model, &population.unwrap(), &inputs, policy);
        assert!(err.expect_err(setting).to_string().contains("apply_solver"), "{setting}");
    }
}

/// η from a fit bring the fit's solver settings, so a run that states its own is refused
/// rather than integrated at the fit's. η from elsewhere bring none.
#[test]
fn a_solver_setting_beside_a_fits_etas_is_refused() {
    let files = Files::new(MODEL);
    let run_with = |options: &str, from_fit: bool| {
        let mut spec = load(&files, &format!("{POLICY}[simulation]\n{options}"));
        let run = spec.resolve_adaptive(&RunArguments::default()).unwrap();
        run.apply_solver(&mut spec.parsed.model, &spec.parsed.fit_options).unwrap();
        let data = run.data.as_ref().unwrap();
        let population = crate::read_nonmem_csv(Path::new(data), None, None).unwrap();
        let model = &spec.parsed.model;
        let ids: Vec<String> = population.subjects.iter().map(|s| s.id.clone()).collect();
        let rows = vec![vec![0.1; model.eta_names.len()]; ids.len()];
        let mut etas =
            crate::api::SuppliedEtas::from_table(ids, model.eta_names.clone(), rows).unwrap();
        etas.fit_ode = from_fit.then_some(None);
        let inputs = AdaptiveInputs::new(&model.default_params).with_etas(&etas);
        let policy = spec.parsed.adaptive_dosing.as_ref().unwrap();
        simulate_adaptive_run(&run, model, &population, &inputs, policy)
    };
    for line in
        ["ode_method = auto", "ode_method = vern7", "ode_reltol = 3e-9", "ode_abstol = 5e-11"]
    {
        let err = run_with(&format!("  {line}\n"), true).unwrap_err();
        assert_eq!(err.code(), Some("E_RUN_SPEC"), "{err}");
        let key = line.split(' ').next().unwrap();
        assert!(err.to_string().contains(&format!("`{key}` cannot be used here")), "{err}");
        run_with(&format!("  {line}\n"), false).unwrap();
    }
    // Without one it runs, and no file can state it.
    for from_fit in [true, false] {
        let result = run_with("  seed = 3\n", from_fit).unwrap();
        assert_eq!(result.manifest.run.unwrap().resolved_text, None);
    }
}

/// The same for parameter draws from a fit.
#[test]
fn a_solver_setting_beside_a_fits_draws_is_refused() {
    let files = Files::new(MODEL);
    let run_with = |options: &str| {
        let mut spec = load(&files, &format!("{POLICY}[simulation]\n{options}"));
        let run = spec.resolve_adaptive(&RunArguments::default()).unwrap();
        assert!(run.record.resolved_text.is_some());
        run.apply_solver(&mut spec.parsed.model, &spec.parsed.fit_options).unwrap();
        let data = run.data.as_ref().unwrap();
        let population = crate::read_nonmem_csv(Path::new(data), None, None).unwrap();
        let model = &spec.parsed.model;
        let fit = crate::api::simulate_with_uncertainty_tests::synthetic_fit(&model.default_params);
        let draws =
            crate::UncertaintySpec { method: crate::UncertaintyMethod::Asymptotic, n_draws: 2 };
        let inputs = AdaptiveInputs::new(&model.default_params).with_uncertainty(&fit, draws);
        let policy = spec.parsed.adaptive_dosing.as_ref().unwrap();
        simulate_adaptive_run(&run, model, &population, &inputs, policy)
    };
    let err = run_with("  ode_reltol = 3e-9\n").unwrap_err();
    assert!(err.to_string().contains("`ode_reltol` cannot be used here"), "{err}");
    let result = run_with("  seed = 3\n").unwrap();
    assert_eq!(result.manifest.run.unwrap().resolved_text, None);
}

/// Only a setting the run states is marked as set. `ode_abstol` left to its default stays
/// scalable: a simulation from a fit without a scoring record scales it to the fit's data.
#[test]
fn an_unstated_abstol_stays_scalable() {
    let files = Files::new(MODEL);
    let scaled = |options: &str| {
        let mut spec = load(&files, &format!("{POLICY}[simulation]\n{options}"));
        let run = spec.resolve_adaptive(&RunArguments::default()).unwrap();
        run.apply_solver(&mut spec.parsed.model, &spec.parsed.fit_options).unwrap();
        let population =
            crate::read_nonmem_csv(Path::new(run.data.as_ref().unwrap()), None, None).unwrap();
        crate::api::ode_abstol::scaled_ode_abstol(
            &spec.parsed.model,
            &population,
            &spec.parsed.fit_options,
        )
    };
    assert!(scaled("  seed = 3\n").is_some());
    assert!(scaled("  ode_reltol = 1e-9\n").is_some());
    assert_eq!(scaled("  ode_abstol = 1e-6\n"), None);
}

/// `[simulation]` and `[fit_options]` read a solver setting with one parser: both take the
/// alias, and both refuse a bad value with the same words.
#[test]
fn both_spellings_of_a_solver_setting_share_one_parser() {
    for (key, good, bad) in [
        ("ode_method", "dopri5", "euler"),
        ("ode_reltol", "1e-7", "-1"),
        ("ode_abstol", "1e-8", "x"),
    ] {
        let mut run = RunOptions::default();
        let mut fit = FitOptions::default();
        run.set(key, good).unwrap();
        apply_fit_option(&mut fit, key, good).unwrap();
        assert!(solver_conflicts(&run, &fit).is_empty(), "{key} = {good}");
        let from_run = run.set(key, bad).unwrap_err();
        assert_eq!(from_run, apply_fit_option(&mut fit, key, bad).unwrap_err());
    }
}

/// The spec's solver setting wins over a different one the model states, and says so; one the
/// model does not state, or states alike, is no conflict.
#[test]
fn a_solver_setting_that_wins_over_the_models_is_reported() {
    let note = |model_line: &str| {
        let files = Files::new(&format!("{MODEL}\n[fit_options]\n  {model_line}\n"));
        let spec = load(&files, &format!("{POLICY}[simulation]\n  ode_reltol = 3e-9\n"));
        run(spec, &RunArguments::default()).1.warnings.join("|")
    };
    let conflict = note("ode_reltol = 1e-5");
    assert!(conflict.contains("`ode_reltol = 3e-9` is used instead of"), "{conflict}");
    assert!(conflict.contains("ode_reltol = 1e-5"), "{conflict}");
    assert!(!note("ode_reltol = 3e-9").contains("is used instead of"));
    assert!(!note("ode_abstol = 1e-5").contains("is used instead of"));
}

#[test]
fn an_argument_wins_and_writes_one_row() {
    let files = Files::new(MODEL);
    let blocks = format!("{POLICY}[simulation]\n  seed = 7\n  n_sim = 2\n");
    let some = |s: &str| Some(s.to_string());
    let (resolved, result) = run(load(&files, &blocks), &arguments(&[("seed", "9")]));
    assert_eq!(result.manifest.seed, Some(9));
    assert_eq!(overrides(&resolved), [("override:seed".to_string(), some("7"), some("9"))]);

    let none = load(&files, &blocks).resolve_adaptive(&RunArguments::default()).unwrap();
    assert_eq!(overrides(&none), []);
    let same = load(&files, &blocks).resolve_adaptive(&arguments(&[("seed", "7")])).unwrap();
    assert_eq!(overrides(&same), [], "nothing was replaced");
    let unstated = load(&files, &blocks).resolve_adaptive(&arguments(&[("n_reps", "2")])).unwrap();
    assert_eq!(overrides(&unstated), [("override:n_reps".to_string(), None, some("2"))]);

    let mut args = RunArguments::default();
    let other = files.write("other.csv", DATA).display().to_string();
    args.data = Some(other.clone());
    let moved = load(&files, &blocks).resolve_adaptive(&args).unwrap();
    let rows = overrides(&moved);
    assert_eq!((rows.len(), rows[0].0.as_str()), (1, "override:data"));
    assert_eq!(moved.data, Some(other));

    let mut args = RunArguments::default();
    args.options.n_sim = Some(0);
    let err = load(&files, &blocks).resolve_adaptive(&args).unwrap_err();
    assert!(err.to_string().contains("argument `n_sim`"), "{err}");
}

/// The hash rows, and the record on the manifest.
#[test]
fn the_manifest_keeps_the_files_and_their_hashes() {
    let files = Files::new(MODEL);
    let (_, result) = run(load(&files, POLICY), &RunArguments::default());
    let record = result.manifest.run.unwrap();
    let spec_hash = sha256_bytes(format!("{HEAD}{POLICY}").as_bytes());
    assert_eq!(record.spec_hash.as_ref(), Some(&spec_hash));
    assert!(record.spec_path.unwrap().ends_with("s.ferxsim"));
    assert!(record.model_path.ends_with("m.ferx"));
    let rows: Vec<_> =
        record.verification.iter().map(|r| (r.check.to_string(), r.found.clone())).collect();
    let model_hash = sha256_bytes(MODEL.as_bytes());
    assert_eq!(
        rows,
        [("spec_hash".into(), Some(spec_hash)), ("model_hash".into(), Some(model_hash))]
    );
}

/// A run written out as its resolved text and rerun without arguments is the same run, for a
/// spec, a model file holding everything, and a spec whose policy sits in the model file.
#[test]
fn the_resolved_text_repeats_the_run_without_arguments() {
    let options = "[simulation]\n  seed = 7\n  covariate WT = 70\n";
    let data = "\n[data]\n  path = ../runs/d.csv\n";
    let head = "[model]\n  path = ../models/m.ferx\n";
    let cases: [(&str, String, Option<String>); 4] = [
        ("spec", MODEL.into(), Some(format!("{HEAD}{POLICY}{options}"))),
        ("one file", format!("{MODEL}{data}{POLICY}{options}"), None),
        ("policy in the model", format!("{MODEL}\n{POLICY}"), Some(format!("{HEAD}{options}"))),
        ("data in the model", format!("{MODEL}{data}"), Some(format!("{head}{POLICY}{options}"))),
    ];
    // Every option away from its default, so one left out of the text changes the rerun.
    let args = arguments(&[
        ("seed", "11"),
        ("n_sim", "2"),
        ("n_reps", "2"),
        ("verify", "false"),
        ("max_decisions", "50"),
        ("ode_method", "vern7"),
        ("ode_reltol", "1e-9"),
        ("ode_abstol", "1e-10"),
    ]);
    for (case, model, spec) in cases {
        let files = Files::new(&model);
        let load = || match &spec {
            Some(text) => RunSpec::load(files.spec(text)).unwrap(),
            None => RunSpec::load(files.0.path().join("models/m.ferx")).unwrap(),
        };
        let (first, result) = run(load(), &args);
        let text = result.manifest.run.as_ref().unwrap().resolved_text.clone().unwrap();
        let is_spec = text.contains("[model]");
        assert_eq!(is_spec, matches!(case, "spec" | "data in the model"), "{case}");
        // The policy's defaults are written out: a later default does not change the rerun.
        for line in ["with_assay_error = false", "confirm = 1"] {
            assert!(text.contains(line), "{case}: no `{line}` in\n{text}");
        }
        let ext = if is_spec { "ferxsim" } else { "ferx" };
        let again = RunSpec::load(files.write(&format!("elsewhere/r.{ext}"), &text));
        let (second, rerun) = run(again.unwrap(), &RunArguments::default());
        assert_eq!(second.options, first.options, "{case}");
        assert_eq!(bits(&rerun), bits(&result), "{case}");
        assert_eq!(overrides(&second), [], "{case}");
        assert_eq!(second.record.resolved_text, Some(text), "{case}: resolving is idempotent");
    }
}

/// The dataset an argument names is in the resolved text, also when the model names another.
#[test]
fn the_resolved_text_holds_the_dataset_of_an_argument() {
    for in_model in [false, true] {
        let data = "\n[data]\n  path = ../runs/d.csv\n";
        let (model, head) = if in_model {
            (format!("{MODEL}{data}"), "[model]\n  path = ../models/m.ferx\n")
        } else {
            (MODEL.to_string(), HEAD)
        };
        let files = Files::new(&model);
        let mut args = RunArguments::default();
        let one = DATA.lines().take(4).collect::<Vec<_>>().join("\n");
        args.data = Some(files.write("one.csv", &one).display().to_string());
        let spec = RunSpec::load(files.spec(&format!("{head}{POLICY}"))).unwrap();
        let (_, result) = run(spec, &args);
        let text = result.manifest.run.as_ref().unwrap().resolved_text.clone().unwrap();
        let again = RunSpec::load(files.write("elsewhere/r.txt", &text)).unwrap();
        assert_eq!(bits(&run(again, &RunArguments::default()).1), bits(&result));
        assert!(result.ledger.iter().all(|e| e.subject == "1"));
    }
}

/// A run no file can state has no resolved text.
#[test]
fn a_run_at_other_parameters_has_no_resolved_text() {
    let files = Files::new(MODEL);
    let mut spec = load(&files, POLICY);
    let run = spec.resolve_adaptive(&RunArguments::default()).unwrap();
    let data = run.data.as_ref().unwrap();
    let population = crate::read_nonmem_csv(Path::new(data), None, None).unwrap();
    let model = &spec.parsed.model;
    let policy = spec.parsed.adaptive_dosing.as_ref().unwrap();
    let mut params = model.default_params.clone();
    let text = |params: &ModelParameters| {
        let inputs = AdaptiveInputs::new(params);
        let r = simulate_adaptive_run(&run, model, &population, &inputs, policy).unwrap();
        r.manifest.run.unwrap().resolved_text
    };
    assert!(text(&params).is_some());
    params.theta[0] = 4.5;
    assert_eq!(text(&params), None);
}

/// The reference arm: from the block, from an argument (written out and reported), and
/// refused from both, since it is policy.
#[test]
fn the_reference_arm_comes_from_one_place() {
    let files = Files::new(MODEL);
    // The outer spaces are part of the label: the arms of a rerun have the same names.
    let labels = Some((" titrated ".to_string(), "flat".to_string()));
    let arm = "  reference = fixed\n  arm_labels = [\" titrated \", \"flat\"]\n";
    let with_arm = format!("{POLICY}{arm}");
    let run = load(&files, &with_arm).resolve_adaptive(&RunArguments::default()).unwrap();
    assert_eq!(run.reference.unwrap().arm_labels, labels);
    let policy = load(&files, &with_arm).parsed.adaptive_dosing.unwrap();
    assert_eq!(policy.fixed_reference().reference, None, "the reference arm has none itself");

    let mut args = RunArguments::default();
    args.reference = Some(AdaptiveReference::default());
    args.reference.as_mut().unwrap().arm_labels.clone_from(&labels);
    let run = load(&files, POLICY).resolve_adaptive(&args).unwrap();
    let keys: Vec<_> = overrides(&run).into_iter().map(|r| r.0).collect();
    assert_eq!(keys, ["override:reference", "override:arm_labels"]);
    let text = run.record.resolved_text.unwrap();
    let mut again = RunSpec::load(files.write("r.ferxsim", &text)).unwrap();
    let again = again.resolve_adaptive(&RunArguments::default()).unwrap();
    assert_eq!(again.reference.unwrap().arm_labels, labels);

    let err = load(&files, &with_arm).resolve_adaptive(&args).unwrap_err();
    assert_eq!(err.code(), Some("E_ADAPTIVE_OPTIONS"), "{err}");

    for (lines, says) in [
        ("  reference = other\n", "reference must be `fixed`"),
        ("  arm_labels = [\"a\", \"b\"]\n", "needs `reference = fixed`"),
        ("  reference = fixed\n  arm_labels = [\"a\"]\n", "two quoted, non-empty labels"),
        ("  reference = fixed\n  arm_labels = [\"a\", \" \"]\n", "two quoted, non-empty labels"),
    ] {
        let err = RunSpec::load(files.spec(&format!("{HEAD}{POLICY}{lines}"))).err().unwrap();
        assert!(err.to_string().contains(says), "{err}");
    }
}

/// A static run on a dataset needs run options alone, and says which design keys it does not
/// read; without a dataset the design is read.
#[test]
fn a_static_run_on_a_dataset_needs_no_design() {
    let files = Files::new(MODEL);
    let options = "[simulation]\n  seed = 7\n  n_sim = 3\n";
    let run = load(&files, options).resolve_static(&RunArguments::default()).unwrap();
    assert_eq!((run.options.seed, run.options.n_sim), (Some(7), Some(3)));
    assert_eq!(run.warnings, Vec::<String>::new());
    let design = "[simulation]\n  times = [1]\n";
    let run = load(&files, design).resolve_static(&RunArguments::default()).unwrap();
    assert!(run.warnings[0].contains("does not read `times`"), "{:?}", run.warnings);
    let path = files.spec(&format!("[model]\n  path = ../models/m.ferx\n{design}"));
    let run = RunSpec::load(path).unwrap().resolve_static(&RunArguments::default()).unwrap();
    assert_eq!(run.warnings, Vec::<String>::new());
    // The synthetic run needs the design, and says so.
    let path = files.spec(&format!("{HEAD}{options}").replace("  n_sim = 3\n", ""));
    let err = crate::run_model_simulate(path.to_str().unwrap()).err().unwrap();
    assert!(err.to_string().contains("has no `times`"), "{err}");
    // A design without `times` or `horizon` is still incomplete.
    let path = files.spec(&format!("{HEAD}[simulation]\n  subjects = 3\n"));
    let err = RunSpec::load(path).err().expect("no times");
    assert!(err.to_string().contains("requires 'times"), "{err}");
}

/// A value no block can hold leaves the run without a resolved text, and says why; the run
/// itself goes on.
#[test]
fn a_run_that_cannot_be_written_still_runs() {
    let files = Files::new(MODEL);
    let mut data = RunArguments::default();
    data.data = Some(files.write("a#b.csv", DATA).display().to_string());
    let mut labels = RunArguments::default();
    labels.reference = Some(AdaptiveReference::default());
    labels.reference.as_mut().unwrap().arm_labels = Some(("a \"b\"".into(), "c".into()));
    // `d.csv` exists, and is what the path would read back as.
    let mut quoted = RunArguments::default();
    quoted.data = Some(files.write("runs/d.csv'", DATA).display().to_string());
    for (args, why) in [
        (&data, "comment marker"),
        (&labels, "holds a quote"),
        (&quoted, "ends in a quote or a space"),
    ] {
        let (run, result) = run(load(&files, POLICY), args);
        assert_eq!(run.record.resolved_text, None);
        let warnings = result.warnings.join("|");
        assert!(warnings.contains("no resolved spec") && warnings.contains(why), "{warnings}");
        assert!(!warnings.contains("ferx-core::edit"), "{warnings}");
        assert!(!result.ledger.is_empty());
    }
    // A model file run by itself asked for no resolved spec, so it is not told of one.
    let one = RunSpec::load(files.write("one.ferx", &format!("{MODEL}{POLICY}"))).unwrap();
    let (run, result) = run(one, &data);
    assert_eq!(run.record.resolved_text, None);
    assert!(!result.warnings.join("|").contains("resolved spec"), "{:?}", result.warnings);
}

/// Every simulation refuses a dataset its selection emptied, by the rule `ferx check` has. A
/// population that was empty without the selection is simulated as before.
#[test]
fn a_selection_that_leaves_no_subject_is_refused() {
    let files = Files::new(MODEL);
    let mut spec = load(&files, POLICY);
    let run = spec.resolve_adaptive(&RunArguments::default()).unwrap();
    let read = |ids: &[&str]| {
        let mut opts = FitOptions::default();
        opts.ignore_subjects = ids.iter().map(|id| id.to_string()).collect();
        let filter = crate::api::run::build_selection_filter(&opts).unwrap();
        crate::api::run::read_population_for_simulation(
            &spec.parsed.model,
            &spec.parsed.covariate_decls,
            run.data.as_deref().unwrap(),
            None,
            None,
            filter.as_ref(),
            &[],
        )
        .unwrap()
        .0
    };
    let model = &spec.parsed.model;
    let policy = spec.parsed.adaptive_dosing.as_ref().unwrap();
    let inputs = AdaptiveInputs::new(&model.default_params);
    let adaptive = |p: &Population| simulate_adaptive_run(&run, model, p, &inputs, policy);
    let fixed = |p: &Population| crate::simulate_with_seed(model, p, &model.default_params, 1, 7);

    let mut empty = read(&["1", "2"]);
    assert!(empty.subjects.is_empty());
    for err in [adaptive(&empty).unwrap_err(), fixed(&empty).unwrap_err()] {
        assert_eq!(err.code(), Some("E_NO_SCORED_OBSERVATIONS"), "{err}");
        assert!(err.to_string().contains("it removed 2 subject(s)"), "{err}");
    }
    let one = read(&["1"]);
    assert_eq!(one.subjects.len(), 1);
    assert!(!adaptive(&one).unwrap().ledger.is_empty() && !fixed(&one).unwrap().is_empty());
    // No subject to begin with: the selection removed none.
    empty.exclusions.as_mut().unwrap().excluded_subject_ids.clear();
    assert!(fixed(&empty).unwrap().is_empty());
}

/// An adaptive run says which `[simulation]` keys it does not read.
#[test]
fn unread_design_keys_are_reported() {
    let warnings = run_with("times = [1, 2]").warnings.join("|");
    assert!(warnings.contains("does not read `times`"), "{warnings}");
    assert!(!run_with("seed = 3").warnings.join("|").contains("does not read"));
    // Also before the run has a dataset: its policy says that it will run on one.
    let files = Files::new(MODEL);
    let text = format!("[model]\n  path = ../models/m.ferx\n{POLICY}[simulation]\n  times = [1]\n");
    let run = RunSpec::load(files.spec(&text)).unwrap().resolve_adaptive(&RunArguments::default());
    let run = run.unwrap();
    assert!(run.data.is_none() && run.warnings.join("|").contains("does not read `times`"));
}

/// The documentation's table lists every kind of row, and no other.
#[test]
fn the_docs_list_every_kind_of_verification_row() {
    let page = include_str!("../../../docs/model-file/run-spec.qmd");
    let listed: Vec<&str> = page
        .lines()
        .skip_while(|l| !l.starts_with("| `check`"))
        .skip(2)
        .map_while(|l| l.strip_prefix("| `")?.split('`').next())
        .collect();
    assert_eq!(listed, VerificationCheck::KINDS);
    let shown: Vec<String> = [
        VerificationCheck::SpecHash,
        VerificationCheck::ModelHash,
        VerificationCheck::Override("<key>".to_string()),
    ]
    .iter()
    .map(|c| c.to_string())
    .collect();
    assert_eq!(shown, VerificationCheck::KINDS);
}
