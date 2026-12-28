// SPDX-License-Identifier: LGPL-3.0-or-later
//! Tier-2 end-to-end checks for covsearch and allometry (#1180), on a real
//! model and dataset but never to convergence: every fit is an evaluation
//! (`maxiter = 0`, ferx's `MAXEVAL=0`).
//!
//! The unit tests in `src/covsearch/mod_tests.rs` script the fitter, so they
//! test the step logic and never compile a candidate. This file is the other
//! half: from a `.ferxsearch` file through symbol resolution, the edits, the
//! runner, `fit()` and the files on disk.
//!
//! Its oracle is **degenerate**, the issue's third validation bullet: a
//! search space that contains a single point — every effect already in the
//! base model — must return the base fit *bit for bit*, the OFV `fit()`
//! gives on the same model and population. Anything the search's own path
//! changes — an edit applied to the base, a fit option dropped, a seeded
//! initial estimate — moves that number.

use std::path::{Path, PathBuf};

use ferx_core::fit;
use ferx_search::allometry::{run_allometry, AllometryOptions, AllometryRun};
use ferx_search::covsearch::{run_covsearch, CovsearchEvent, CovsearchRun, Phase};
use ferx_search::search::{RunOptions, SearchConfig};

const DATA: &str = "../../data/two_cpt_oral_cov.csv";

/// A two-compartment oral base model that evaluates rather than fits.
/// `covariance = false` so no covariance step runs, and every gate that an
/// evaluation would trip is off in the config below.
fn base_model(relations: &str) -> String {
    format!(
        "[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV1(40.0, 1.0, 500.0)
  theta TVQ(8.0, 0.1, 100.0)
  theta TVV2(80.0, 1.0, 500.0)
  theta TVKA(1.0, 0.01, 10.0)
  omega ETA_CL ~ 0.15
  omega ETA_V1 ~ 0.15
  sigma PROP_ERR ~ 0.04 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V1 = TVV1 * exp(ETA_V1)
  Q  = TVQ
  V2 = TVV2
  KA = TVKA

[structural_model]
  pk two_cpt_oral(cl=CL, v1=V1, q=Q, v2=V2, ka=KA)

[covariates]
  WT   continuous
  CRCL continuous
{relations}
[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method     = focei
  maxiter    = 0
  covariance = false
  checkpoint = false
"
    )
}

/// Write a base model and a `.ferxsearch` beside it in a temp dir.
fn write_config(dir: &Path, relations: &str, mfl: &str, extra: &str) -> PathBuf {
    std::fs::write(dir.join("base.ferx"), base_model(relations)).unwrap();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join(DATA);
    let config = format!(
        "base = \"base.ferx\"\ndata = \"{}\"\n\n[space]\nmfl = \"{mfl}\"\n\n\
         [strictness]\nrequire_converged = false\nreject_init_stall = false\n\
         reject_on_boundary = false\n\n[run]\nretries = 0\nthreads = 2\n{extra}",
        data.display()
    );
    let path = dir.join("search.ferxsearch");
    std::fs::write(&path, config).unwrap();
    path
}

const IN_BASE: &str = "
[covariate_model]
  CL ~ WT   power(center = median)
  CL ~ CRCL power(center = median)
";

#[test]
fn a_single_point_space_returns_the_base_fit_bit_for_bit() {
    let dir = tempfile::tempdir().unwrap();
    // Both exploratory effects are already in the base model, so the space
    // has exactly one point.
    let path = write_config(dir.path(), IN_BASE, "COVARIATE?(CL, [WT,CRCL], pow)", "");
    let config = SearchConfig::load(&path).unwrap();
    let base = config.load_base().unwrap();

    let direct =
        fit(&base.prepared.parsed.model, &base.prepared.population, &base.prepared.init_params, &{
            let mut o = base.prepared.parsed.fit_options.clone().quiet();
            o.threads = Some(2);
            o
        })
        .expect("direct evaluation");

    let result = run_covsearch(
        &config,
        &base,
        CovsearchRun { dir: Some(dir.path().join("run")), ..CovsearchRun::default() },
    )
    .expect("search");

    assert!(result.steps.is_empty(), "{:?}", result.steps);
    assert_eq!(result.final_step, 0);
    assert_eq!(
        result.final_ofv.to_bits(),
        direct.ofv.to_bits(),
        "search OFV {} vs direct {}",
        result.final_ofv,
        direct.ofv
    );
    assert_eq!(result.base_model.render(), base.text.render());
    assert_eq!(result.final_model.render(), base.text.render());
    let fit = result.final_fit.as_ref().expect("the base fit");
    assert_eq!(fit.n_parameters, direct.n_parameters);
    assert_eq!(result.included.len(), 2);
    assert_eq!(result.notes.len(), 2, "{:?}", result.notes);
    assert!(result.notes[0].contains("not explored: CL-WT-power"));

    // The files: an empty step table (header only) and the base model as
    // the final one, with its own estimates written in.
    let steps = std::fs::read_to_string(dir.path().join("run/steps.csv")).unwrap();
    assert_eq!(steps.lines().count(), 1);
    let final_model = std::fs::read_to_string(dir.path().join("run/final.ferx")).unwrap();
    assert!(final_model.contains("CL ~ WT   power(center = median)"));
    assert!(dir.path().join("run/base/candidates.csv").exists());
}

#[test]
fn a_forward_step_compiles_every_candidate_and_reports_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_config(
        dir.path(),
        "",
        "COVARIATE?(@IIV, @CONTINUOUS, [pow,lin])",
        "[covsearch]\nalgorithm = \"scm-forward\"\n",
    );
    let config = SearchConfig::load(&path).unwrap();
    let base = config.load_base().unwrap();
    let events: std::sync::Mutex<Vec<CovsearchEvent>> = std::sync::Mutex::new(Vec::new());
    let sink = |e: CovsearchEvent| events.lock().unwrap().push(e);
    let result = run_covsearch(
        &config,
        &base,
        CovsearchRun {
            dir: Some(dir.path().join("run")),
            progress: Some(&sink),
            ..CovsearchRun::default()
        },
    )
    .expect("search");

    // One `CandidateFinished` per candidate, tagged with its step and carrying
    // the OFV the step's row reports, all before that step's `StepFinished`
    // (#2512).
    let events = events.into_inner().unwrap();
    let step_done = events
        .iter()
        .position(|e| matches!(e, CovsearchEvent::StepFinished { step: 1, .. }))
        .expect("step 1 finished");
    let finished: Vec<(usize, &ferx_search::search::CandidateFinished)> = events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| match e {
            CovsearchEvent::CandidateFinished(c) => Some((i, c)),
            _ => None,
        })
        .collect();
    let forward: Vec<_> = finished.iter().filter(|(_, c)| c.step == "forward-1").collect();
    assert_eq!(forward.len(), 8, "{finished:?}");
    assert_eq!(
        finished.iter().filter(|(_, c)| c.step == "base").count(),
        1,
        "the base fit is reported too"
    );
    for (i, c) in &forward {
        assert!(*i < step_done, "{} reported after its step finished", c.id);
        let row = result
            .step_rows(1)
            .find(|r| r.candidate == c.id)
            .unwrap_or_else(|| panic!("no row for {}", c.id));
        assert_eq!(c.ofv.map(f64::to_bits), row.ofv.map(f64::to_bits), "{}", c.id);
        assert_eq!(c.passed, row.passed, "{c:?}");
        assert!(c.failed_gate.is_none(), "{c:?}");
        assert!(!c.description.is_empty(), "{c:?}");
    }

    // Two η-parameters × two covariates × two forms = eight candidates, all
    // evaluated at their initial estimates: none is significant, so the
    // search stops after one step on the base model.
    let rows: Vec<_> = result.step_rows(1).collect();
    assert_eq!(rows.len(), 8);
    assert_eq!(result.n_steps(), 1);
    assert_eq!(result.final_step, 0);
    assert!(rows.iter().all(|r| r.phase == Phase::Forward && !r.selected));
    for r in &rows {
        let ofv = r.ofv.expect("every candidate compiled and evaluated");
        assert!(ofv.is_finite());
        // The relation reached the engine: a θ of 0.001 on a centred factor
        // moves the objective, if only slightly.
        assert_ne!(ofv.to_bits(), result.base_ofv.to_bits(), "{}", r.effect.label());
        let t = r.lrt.expect("a comparison was made");
        assert_eq!(t.df, 1, "{}", r.effect.label());
        assert!(!t.significant);
        assert!(t.p_value.is_finite());
        assert_eq!(r.converged, Some(false));
        assert!(r.passed, "{:?}", r.failures);
    }
    let forms: Vec<&str> = rows.iter().map(|r| r.effect.form_label()).collect();
    assert!(forms.contains(&"power") && forms.contains(&"linear"));

    let steps = std::fs::read_to_string(dir.path().join("run/steps.csv")).unwrap();
    assert_eq!(steps.lines().count(), 9);
    assert!(steps.contains("f1-CL-WT-power"));
    assert!(dir.path().join("run/forward-1/candidates.csv").exists());
    assert!(dir.path().join("run/forward-1/search_journal.jsonl").exists());
}

/// #3768: with retries, the extra starts moved a `FIX` theta, so the search reported an OFV
/// and a "fixed" value that belong to no model it wrote. Each start must hold the declared
/// value, and `final.ferx` must score the reported OFV.
#[test]
fn a_search_with_retries_reports_the_fixed_theta_of_its_final_model() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_config(dir.path(), "", "COVARIATE?(CL, WT, pow)", "");
    let config = std::fs::read_to_string(&path).unwrap().replace("retries = 0", "retries = 2");
    std::fs::write(&path, config).unwrap();
    let model = base_model("")
        .replace("theta TVKA(1.0, 0.01, 10.0)", "theta TVKA(1.0, 0.01, 10.0, FIX)")
        .replace("theta TVV2(80.0, 1.0, 500.0)", "theta TVV2(80.0, 1.0, 500.0, FIX)");
    std::fs::write(dir.path().join("base.ferx"), &model).unwrap();

    let config = SearchConfig::load(&path).unwrap();
    let base = config.load_base().unwrap();
    let run = dir.path().join("run");
    let result = run_covsearch(
        &config,
        &base,
        CovsearchRun { dir: Some(run.clone()), ..CovsearchRun::default() },
    )
    .expect("search");

    let final_fit = result.final_fit.as_ref().expect("the final fit");
    assert_eq!(final_fit.starts.len(), 3, "premise: the search ran its retries");
    assert_ne!(
        final_fit.starts[1].theta[0], final_fit.starts[0].theta[0],
        "premise: a retry moves the free thetas"
    );
    for (name, value) in [("TVV2", 80.0), ("TVKA", 1.0)] {
        let i = final_fit.theta_names.iter().position(|n| n == name).unwrap();
        assert!(final_fit.theta_fixed[i]);
        // Packing goes through a log: 3.3e-16 measured, so 1e-14 leaves a factor of 30.
        let holds = |theta: &[f64]| (theta[i] / value - 1.0).abs() < 1e-14;
        assert!(holds(&final_fit.theta), "{name}: {:?}", final_fit.theta);
        for s in &final_fit.starts {
            assert!(holds(&s.theta), "{name}, start {}: {:?}", s.start, s.theta);
        }
    }

    // `final.ferx` declares the same values, and evaluating it gives the reported OFV.
    let text = std::fs::read_to_string(run.join("final.ferx")).unwrap();
    let parsed = ferx_core::parser::model_parser::parse_full_model(&text).unwrap();
    let mut options = parsed.fit_options.clone().quiet();
    options.threads = Some(2);
    let refit =
        fit(&parsed.model, &base.prepared.population, &parsed.model.default_params, &options)
            .expect("refit of final.ferx");
    // Measured: 0. The file prints its initials to 15 digits, hence not bit equality; the
    // moved values were 517.7 off.
    assert!(
        (refit.ofv - result.final_ofv).abs() < 1e-8,
        "final.ferx scores {} and the search reported {}",
        refit.ofv,
        result.final_ofv
    );
}

/// `data/two_cpt_oral_cov.csv` with every dose coded `RATE=-2`, so its infusion
/// duration comes from `D1` and from nowhere else.
fn write_modeled_duration_data(dir: &Path) -> PathBuf {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join(DATA);
    let mut out = String::new();
    let mut coded = 0;
    for line in std::fs::read_to_string(source).unwrap().lines() {
        let mut cols: Vec<&str> = line.split(',').collect();
        if cols[3] == "1" {
            cols[6] = "-2";
            coded += 1;
        }
        out.push_str(&cols.join(","));
        out.push('\n');
    }
    assert!(coded > 0);
    let path = dir.join("modeled_duration.csv");
    std::fs::write(&path, out).unwrap();
    path
}

/// #2789: the shape that lost its backward phase. `D1` is on no `pk` line and
/// is read by name for `RATE=-2` doses. The levels are set so that an
/// evaluation-only search still adds a relation and then removes it: anything
/// that lowers the OFV at all is added, and any removal is accepted.
#[test]
fn a_backward_step_removes_a_relation_and_refits_a_model_with_a_modeled_duration() {
    let dir = tempfile::tempdir().unwrap();
    let model = base_model("")
        .replace(
            "  theta TVKA(1.0, 0.01, 10.0)\n",
            "  theta TVKA(1.0, 0.01, 10.0)\n  theta TVD1(0.5, 0.01, 10.0)\n",
        )
        .replace("  omega ETA_V1 ~ 0.15\n", "  omega ETA_V1 ~ 0.15\n  omega ETA_D1 ~ 0.1\n")
        .replace("  KA = TVKA\n", "  KA = TVKA\n  D1 = TVD1 * exp(ETA_D1)\n");
    std::fs::write(dir.path().join("base.ferx"), &model).unwrap();
    let data = write_modeled_duration_data(dir.path());
    let path = dir.path().join("search.ferxsearch");
    std::fs::write(
        &path,
        format!(
            "base = \"base.ferx\"\ndata = \"{}\"\n\n[space]\n\
             mfl = \"COVARIATE?(CL, [WT,CRCL], pow)\"\n\n\
             [strictness]\nrequire_converged = false\nreject_init_stall = false\n\
             reject_on_boundary = false\n\n[run]\nretries = 0\nthreads = 2\n\n\
             [covsearch]\np_forward = 0.99\np_backward = 0.0001\n",
            data.display()
        ),
    )
    .unwrap();

    let config = SearchConfig::load(&path).unwrap();
    let base = config.load_base().unwrap();
    let result = run_covsearch(
        &config,
        &base,
        CovsearchRun { dir: Some(dir.path().join("run")), ..CovsearchRun::default() },
    )
    .expect("search");

    let backward: Vec<_> = result.steps.iter().filter(|r| r.phase == Phase::Backward).collect();
    assert!(!backward.is_empty(), "{:?}", result.steps);
    for r in &backward {
        assert!(r.passed && r.lrt.is_some(), "{} was not refitted: {:?}", r.candidate, r.failures);
        assert!(r.ofv.expect("a refit").is_finite());
    }
    assert!(backward.iter().any(|r| r.selected), "{backward:?}");
    assert!(result.backward_incomplete.is_none(), "{:?}", result.backward_incomplete);
    assert!(result.included.is_empty(), "{:?}", result.included);

    // Every removal was taken, and the modeled duration came through them all.
    let final_model = result.final_model.render();
    assert!(final_model.contains("D1 = TVD1 * exp(ETA_D1)"), "{final_model}");
    assert!(final_model.contains("theta TVD1("), "{final_model}");
    assert!(final_model.contains("omega ETA_D1"), "{final_model}");
}

#[test]
fn allometry_scales_clearances_and_volumes_and_fits_both_models() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_config(dir.path(), "", "ALLOMETRY(WT, 70)", "");
    let config = SearchConfig::load(&path).unwrap();
    let base = config.load_base().unwrap();
    let options = AllometryOptions::from_config(&config).unwrap();
    let result = run_allometry(
        &base,
        &options,
        AllometryRun {
            dir: Some(dir.path().join("allometry")),
            threads: Some(2),
            cancel: None,
            run_options: RunOptions {
                strictness: ferx_core::Strictness::none(),
                n_starts: 1,
                ..RunOptions::default()
            },
        },
    )
    .expect("allometry");

    let scaled: Vec<&str> = result.scalings.iter().map(|s| s.parameter.as_str()).collect();
    assert_eq!(scaled, vec!["CL", "Q", "V1", "V2"]);
    let base_ofv = result.base.ofv.expect("base fit");
    let scaled_ofv = result.scaled.ofv.expect("scaled fit");
    assert!(base_ofv.is_finite() && scaled_ofv.is_finite());
    assert_ne!(base_ofv.to_bits(), scaled_ofv.to_bits());
    assert_eq!(result.dofv(), Some(base_ofv - scaled_ofv));
    // Fixed exponents add no free parameter.
    let fit = result.scaled.fit.as_ref().unwrap();
    assert_eq!(fit.n_parameters, result.base.fit.as_ref().unwrap().n_parameters);
    let relations: Vec<(String, f64)> = fit
        .covariate_relations
        .iter()
        .map(|r| (r.parameter.clone(), r.thetas[0].estimate))
        .collect();
    assert_eq!(
        relations,
        vec![("CL".into(), 0.75), ("Q".into(), 0.75), ("V1".into(), 1.0), ("V2".into(), 1.0)]
    );
    assert!(fit.covariate_relations.iter().all(|r| r.thetas[0].fixed));
    assert!(dir.path().join("allometry/candidates.csv").exists());
}
