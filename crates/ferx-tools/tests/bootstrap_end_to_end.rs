//! Tier-2 end-to-end checks for the bootstrap (#1140), on a real model and
//! dataset but never to convergence: every fit here is capped at a handful of
//! outer iterations, or is an evaluation (`outer_maxiter = 0`).
//!
//! The interesting one is the **degenerate oracle**: a "resample" that draws
//! every subject exactly once must be bit-for-bit indistinguishable from an
//! ordinary fit on the original population. That is what pins the replicate
//! population against the engine — a dropped covariate map, a lost occasion
//! column or a mishandled dose record would change the objective, and nothing
//! else in the bootstrap would notice, because there is no second copy of the
//! reconstruction to disagree with it.

use std::path::Path;

use ferx_core::{fit, prepare_run, CancelFlag, FitOptions, PreparedRun};
use ferx_tools::bootstrap::{
    flatten_estimates, params_from_estimates, resample, run_bootstrap, run_bootstrap_with_progress,
    BootstrapError, BootstrapEvent, BootstrapOptions, Replicate, ReplicateOutcome, SampleSize,
};

const MODEL: &str = "../../examples/warfarin.ferx";
const DATA: &str = "../../data/warfarin.csv";

fn prepared() -> PreparedRun {
    prepare_run(MODEL, Some(DATA)).expect("warfarin model + data load")
}

/// An evaluation, not a fit: `outer_maxiter = 0` is ferx's `MAXEVAL=0`.
fn eval_options(base: &FitOptions) -> FitOptions {
    let mut o = base.clone();
    o.outer_maxiter = 0;
    o.run_covariance_step = false;
    o.verbose = false;
    o.threads = Some(1);
    o.checkpoint = false;
    o
}

#[test]
fn an_identity_resample_reproduces_the_original_fit_exactly() {
    let p = prepared();
    let options = eval_options(&p.parsed.fit_options);

    let direct = fit(&p.parsed.model, &p.population, &p.init_params, &options)
        .expect("evaluation on the original population");

    let identity = Replicate { index: 1, keys: (0..p.population.subjects.len()).collect() };
    let rebuilt = resample::build_population(&p.population, &identity);
    let via_resample = fit(&p.parsed.model, &rebuilt, &p.init_params, &options)
        .expect("evaluation on the rebuilt population");

    assert_eq!(
        rebuilt.subjects.len(),
        p.population.subjects.len(),
        "the identity replicate changed the subject count"
    );
    // Bit-for-bit. Anything less would let a reconstruction that is merely
    // close pass, and "merely close" is exactly what a lost covariate looks
    // like at this scale.
    assert_eq!(
        via_resample.ofv.to_bits(),
        direct.ofv.to_bits(),
        "identity resample gave OFV {} vs {}",
        via_resample.ofv,
        direct.ofv
    );
    assert_eq!(via_resample.n_obs, direct.n_obs);
    assert_eq!(via_resample.n_subjects, direct.n_subjects);
}

#[test]
fn a_duplicated_subject_contributes_twice() {
    // The other side of the oracle: drawing one subject twice must add its
    // likelihood contribution again, as an independent individual. If the
    // duplicate were silently merged (or dropped as a repeated ID), the
    // observation count would not move.
    let p = prepared();
    let options = eval_options(&p.parsed.fit_options);

    let mut keys: Vec<usize> = (0..p.population.subjects.len()).collect();
    keys.push(0);
    keys.sort_unstable();
    let doubled =
        resample::build_population(&p.population, &Replicate { index: 1, keys: keys.clone() });
    assert_eq!(doubled.subjects.len(), p.population.subjects.len() + 1);

    let base = fit(&p.parsed.model, &p.population, &p.init_params, &options).expect("base eval");
    let with_dup =
        fit(&p.parsed.model, &doubled, &p.init_params, &options).expect("duplicated eval");

    assert_eq!(
        with_dup.n_obs,
        base.n_obs + p.population.subjects[0].observations.len(),
        "the duplicate's observations did not enter the fit"
    );
    assert_eq!(with_dup.n_subjects, base.n_subjects + 1);

    // The two copies are the same data under different labels, so the engine
    // must give them identical individual results. If the duplicate had been
    // merged into one subject with twice the records, or dropped as a repeated
    // ID, this is where it shows.
    assert_eq!(with_dup.subjects[0].id, p.population.subjects[0].id);
    assert_eq!(with_dup.subjects[1].id, format!("{}#2", p.population.subjects[0].id));
    assert_eq!(
        with_dup.subjects[0].ofv_contribution.to_bits(),
        with_dup.subjects[1].ofv_contribution.to_bits(),
    );
    assert_eq!(with_dup.subjects[0].eta, with_dup.subjects[1].eta);

    // Each additional identical copy must move the objective by the *same*
    // amount. At fixed parameters the individual contributions are independent,
    // so the increments are equal by construction — and comparing increments
    // sidesteps whatever constant terms `ofv_contribution` does or does not
    // carry, which is a convention this test has no business pinning.
    let tripled = resample::build_population(
        &p.population,
        &Replicate {
            index: 2,
            keys: {
                let mut k = keys.clone();
                k.push(0);
                k.sort_unstable();
                k
            },
        },
    );
    let with_two_dups =
        fit(&p.parsed.model, &tripled, &p.init_params, &options).expect("tripled eval");

    let first = with_dup.ofv - base.ofv;
    let second = with_two_dups.ofv - with_dup.ofv;
    assert!(
        first.abs() > 1.0,
        "duplicating a subject did not change the objective at all ({first})"
    );
    assert!(
        (first - second).abs() < 1e-9 * first.abs(),
        "the 2nd and 3rd copies of the same subject contributed {first} and {second}"
    );
}

/// A replicate whose Ω **collapsed onto the optimizer's lower rail** must still
/// get a Δofv (#1229 / PR #1246 review, finding 1).
///
/// `compute_delta_ofv` re-enters `fit()` with each replicate's own estimates at
/// `outer_maxiter = 0` and maps any `Err` to `None`, so a rejection here is
/// **silent** — and it would drop precisely the replicates the Δofv
/// distribution exists to characterise, biasing the diagnostic.
///
/// The rail value is not arbitrary and the round-trip is not near-miss: an
/// optimizer clamped to the `-6` bound reports `L = exp(-6)`, hence
/// `variance = exp(-6)² = exp(-12)`, and `variance → chol → ln(L)` gives back
/// **bit-exactly** `-6.0` — so the free-variance check's `packed <= lower`
/// predicate matches, and only its evaluation-only scoping keeps this working.
///
/// This walks the same three calls `compute_delta_ofv` does
/// (`flatten_estimates` → `params_from_estimates` → `fit`) rather than testing
/// the check in isolation: the existing `--dofv` tests all use ordinary models
/// that never rail, so they pass whether or not the scoping is right.
#[test]
fn a_replicate_that_railed_still_gets_a_delta_ofv() {
    let p = prepared();
    let options = eval_options(&p.parsed.fit_options);
    assert_eq!(options.outer_maxiter, 0, "premise: the Δofv sweep is an evaluation, not a fit");

    let evaluated = fit(&p.parsed.model, &p.population, &p.init_params, &options).expect("eval");
    let mut flat = flatten_estimates(&p.init_params, &evaluated);

    // Overwrite the first Ω variance with what a collapsed coordinate reports.
    // `coordinates()` lays the flat vector out as [theta…, Ω lower-tri…, …], so
    // the first Ω entry is at `theta.len()`.
    let railed = (-6.0f64).exp() * (-6.0f64).exp();
    let omega_0 = p.init_params.theta.len();
    flat[omega_0] = railed;

    let rebuilt = params_from_estimates(&p.init_params, &flat);
    assert_eq!(
        rebuilt.omega.matrix[(0, 0)],
        railed,
        "the railed variance must survive the rebuild, or this tests nothing"
    );

    let out = fit(&p.parsed.model, &p.population, &rebuilt, &options);
    assert!(
        out.is_ok(),
        "a railed replicate must still be evaluated — `compute_delta_ofv` turns \
         this Err into a silent `None`: {:?}",
        out.err()
    );
    assert!(out.expect("evaluated").ofv.is_finite(), "and the Δofv it feeds must be a real number");

    // The differential half: the same parameters *are* refused by a run that
    // actually optimises, so the exemption above is the evaluation-only scoping
    // and not something about these values being acceptable everywhere.
    let mut fitting = options.clone();
    fitting.outer_maxiter = 5;
    let err = fit(&p.parsed.model, &p.population, &rebuilt, &fitting)
        .expect_err("a fitting run must still reject a start on the rail")
        .to_string();
    assert!(err.contains("ETA_CL"), "{err}");
}

#[test]
fn the_flat_parameter_vector_round_trips_through_a_real_model() {
    // `--update-inits` and `--dofv` both rebuild `ModelParameters` from the flat
    // vector rather than from a `FitResult`. Evaluating the rebuilt parameters
    // must give back exactly the OFV they came from — the Δofv of a fit against
    // itself is 0, which is the `--dofv` sanity check.
    let p = prepared();
    let options = eval_options(&p.parsed.fit_options);

    let evaluated = fit(&p.parsed.model, &p.population, &p.init_params, &options).expect("eval");
    let flat = flatten_estimates(&p.init_params, &evaluated);
    let rebuilt = params_from_estimates(&p.init_params, &flat);
    let again = fit(&p.parsed.model, &p.population, &rebuilt, &options).expect("re-eval");

    assert_eq!(
        again.ofv.to_bits(),
        evaluated.ofv.to_bits(),
        "delta-ofv against the same parameters must be exactly 0, got {}",
        again.ofv - evaluated.ofv
    );
}

#[test]
fn a_small_bootstrap_runs_end_to_end_and_writes_every_artefact() {
    let mut p = prepared();
    // Tier 2: a handful of outer iterations, no convergence loop.
    p.parsed.fit_options.outer_maxiter = 2;

    let dir = tempfile::tempdir().expect("temp dir");
    let options = BootstrapOptions {
        samples: 3,
        seed: 42,
        threads: Some(1),
        directory: Some(dir.path().to_path_buf()),
        ..BootstrapOptions::default()
    };
    let result = run_bootstrap(&p, &options).expect("bootstrap runs");

    assert_eq!(result.replicates.len(), 3);
    assert_eq!(result.draws.len(), 3);
    assert!(result.original.is_some(), "the base model should have run");
    assert_eq!(result.subject_ids.len(), p.population.subjects.len());

    // Warfarin: 3 thetas + 3 diagonal omegas + 1 sigma.
    assert_eq!(result.parameter_names.len(), 7);
    assert_eq!(result.parameter_names[0], "TVCL");
    assert!(result.parameter_names.iter().any(|n| n == "OMEGA(ETA_CL,ETA_CL)"));
    assert_eq!(result.n_estimated_parameters, 7);

    for r in &result.replicates {
        assert!(r.error.is_none(), "replicate {} failed: {:?}", r.index, r.error);
        assert_eq!(r.estimates.len(), result.parameter_names.len());
        assert!(r.ofv.is_finite());
        // No covariance step by default, so no per-replicate SEs.
        assert!(r.standard_errors.is_none());
    }

    for name in [
        "raw_results.csv",
        "bootstrap_results.csv",
        "bootstrap_diagnostics.csv",
        "all_individuals1.csv",
        "included_individuals1.csv",
        "included_keys1.csv",
        "sample_keys1.csv",
    ] {
        let path = dir.path().join(name);
        assert!(path.exists(), "{name} was not written");
        assert!(std::fs::metadata(&path).unwrap().len() > 0, "{name} is empty");
    }
    assert!(!dir.path().join("delta_ofv.csv").exists());
}

#[test]
fn the_drawn_datasets_do_not_depend_on_the_thread_count() {
    // The reproducibility claim, on the real model: the same seed must give the
    // same replicates whether the run is serial or parallel.
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 1;

    let base = BootstrapOptions {
        samples: 4,
        seed: 7,
        directory: None,
        run_base_model: false,
        ..BootstrapOptions::default()
    };
    let serial = run_bootstrap(&p, &BootstrapOptions { threads: Some(1), ..base.clone() })
        .expect("serial bootstrap");
    let parallel = run_bootstrap(&p, &BootstrapOptions { threads: Some(4), ..base })
        .expect("parallel bootstrap");

    assert_eq!(serial.draws, parallel.draws);
    // And the results come back in replicate order regardless of who finished
    // first, so row j of raw_results is replicate j either way.
    let indices: Vec<usize> = parallel.replicates.iter().map(|r| r.index).collect();
    assert_eq!(indices, vec![1, 2, 3, 4]);
}

// ── --resume (#1143) ────────────────────────────────────────────────────────

/// A run directory's `raw_results.csv`, with the wall-clock column removed.
///
/// `seconds` is the one cell that legitimately differs between two runs of the
/// same fit, so it is dropped rather than compared; everything else — estimates,
/// OFV, every termination diagnostic — must match exactly.
fn raw_results_without_timings(dir: &Path) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_path(dir.join("raw_results.csv"))
        .expect("raw_results.csv is readable")
        .records()
        .map(|r| r.expect("record").iter().map(str::to_string).collect())
        .collect();
    let seconds = rows[0].iter().position(|h| h == "seconds").expect("a seconds column");
    for row in rows.iter_mut() {
        row.remove(seconds);
    }
    rows
}

fn resume_options(dir: &Path) -> BootstrapOptions {
    BootstrapOptions {
        samples: 3,
        seed: 42,
        threads: Some(1),
        directory: Some(dir.to_path_buf()),
        ..BootstrapOptions::default()
    }
}

/// The whole claim of #1143: a resumed run is the uninterrupted one, not merely
/// something statistically like it.
///
/// It is assertable rather than approximate because a replicate's draw is a pure
/// function of `(seed, index)` — replicate 3 of the resumed run is fitted on
/// exactly the dataset replicate 3 of the uninterrupted run saw, from exactly
/// the same starting estimates, because the base fit is reused rather than
/// repeated. PsN cannot make the same promise: its guide documents one shared,
/// order-dependent RNG.
#[test]
fn a_resumed_run_equals_an_uninterrupted_one() {
    let mut p = prepared();
    // Tier 2: a handful of outer iterations, no convergence loop.
    p.parsed.fit_options.outer_maxiter = 2;

    let whole_dir = tempfile::tempdir().expect("temp dir");
    let uninterrupted =
        run_bootstrap(&p, &resume_options(whole_dir.path())).expect("the uninterrupted run");
    assert_eq!(uninterrupted.n_reused, 0);

    // Now the same run, killed after the base fit and sample 1: chop
    // raw_results.csv back to those rows, exactly as an interrupted process
    // would have left it.
    let part_dir = tempfile::tempdir().expect("temp dir");
    run_bootstrap(&p, &resume_options(part_dir.path())).expect("the first pass");
    let raw = part_dir.path().join("raw_results.csv");
    let text = std::fs::read_to_string(&raw).expect("read");
    let kept: Vec<&str> = text.lines().take(3).collect();
    std::fs::write(&raw, kept.join("\n") + "\n").expect("truncate");

    let resumed =
        run_bootstrap(&p, &BootstrapOptions { resume: true, ..resume_options(part_dir.path()) })
            .expect("the resumed run");

    assert_eq!(resumed.n_reused, 1, "sample 1 was already on disk");
    assert_eq!(resumed.replicates.len(), 3);
    assert_eq!(
        raw_results_without_timings(part_dir.path()),
        raw_results_without_timings(whole_dir.path()),
        "a resumed run must reproduce the uninterrupted run's raw_results.csv"
    );

    // The three per-replicate draw files are rewritten in index order too, so
    // they are byte-identical — #1141's row-order guarantee survives a resume.
    for name in ["included_individuals1.csv", "included_keys1.csv", "sample_keys1.csv"] {
        assert_eq!(
            std::fs::read(part_dir.path().join(name)).expect(name),
            std::fs::read(whole_dir.path().join(name)).expect(name),
            "{name} differs after a resume"
        );
    }
}

/// A hard kill lands mid-write, not on a row boundary. The partial row is
/// dropped and its sample refitted — the alternative, erroring out, would make
/// `--resume` useless in exactly the case it exists for.
#[test]
fn a_run_cut_mid_row_resumes_by_refitting_that_sample() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 2;

    let dir = tempfile::tempdir().expect("temp dir");
    run_bootstrap(&p, &resume_options(dir.path())).expect("the first pass");
    let raw = dir.path().join("raw_results.csv");
    let text = std::fs::read_to_string(&raw).expect("read");
    // Cut the last row partway through a field.
    std::fs::write(&raw, &text[..text.len() - 12]).expect("truncate");

    let resumed =
        run_bootstrap(&p, &BootstrapOptions { resume: true, ..resume_options(dir.path()) })
            .expect("a truncated tail must not be fatal");

    assert_eq!(resumed.n_reused, 2, "only the cut sample is refitted");
    assert_eq!(resumed.replicates.len(), 3);
    assert!(resumed.replicates.iter().all(|r| r.error.is_none()));
}

/// Resuming a finished run refits nothing and rewrites the summary — the
/// "nothing to do" case, which must be a no-op rather than an error.
#[test]
fn resuming_a_complete_run_refits_nothing() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 2;

    let dir = tempfile::tempdir().expect("temp dir");
    let first = run_bootstrap(&p, &resume_options(dir.path())).expect("the first pass");
    let resumed =
        run_bootstrap(&p, &BootstrapOptions { resume: true, ..resume_options(dir.path()) })
            .expect("resuming a complete run");

    assert_eq!(resumed.n_reused, 3);
    assert_eq!(resumed.summary.n_included, first.summary.n_included);
    assert!(dir.path().join("bootstrap_results.csv").exists());
}

/// The guard against the silent corruption: resuming into a directory another
/// run wrote would label one model's estimates with another's parameter names.
#[test]
fn resuming_a_directory_from_a_different_seed_is_refused() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 1;

    let dir = tempfile::tempdir().expect("temp dir");
    run_bootstrap(&p, &resume_options(dir.path())).expect("the first pass");

    let err = run_bootstrap(
        &p,
        &BootstrapOptions { resume: true, seed: 4242, ..resume_options(dir.path()) },
    )
    .expect_err("a different seed must refuse the resume");
    assert!(err.to_string().contains("--seed"), "{err}");
}

/// The mismatch that passes every other check: interrupt a default run and
/// resume it with `--no-update-inits`, and the reused replicates were started
/// from the base fit while the refitted ones start from the model file. Both
/// halves are valid fits, the file holding them is a bootstrap of neither, and
/// nothing about it looks wrong.
#[test]
fn resuming_with_a_different_replicate_starting_point_is_refused() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 1;

    let dir = tempfile::tempdir().expect("temp dir");
    run_bootstrap(&p, &resume_options(dir.path())).expect("the first pass");

    let err = run_bootstrap(
        &p,
        &BootstrapOptions { resume: true, update_inits: false, ..resume_options(dir.path()) },
    )
    .expect_err("changing where the replicates start must refuse the resume");
    assert!(err.to_string().contains("--update-inits"), "{err}");

    // `--no-run-base-model` moves the starting point too, and changes whether a
    // `sample = 0` row belongs in the file at all.
    let err = run_bootstrap(
        &p,
        &BootstrapOptions {
            resume: true,
            run_base_model: false,
            update_inits: false,
            ..resume_options(dir.path())
        },
    )
    .expect_err("dropping the base model must refuse the resume");
    assert!(err.to_string().contains("--run-base-model"), "{err}");
}

// ── cancellation (#1161) ────────────────────────────────────────────────────

/// A run cancelled before it starts must not touch the directory it was aimed
/// at.
///
/// Opening the journal rewrites the four per-replicate files, so the check that
/// makes this pass is the one *before* the journal is opened. Get the order
/// wrong and cancelling a mistyped command destroys the artefacts of the run
/// that is already there — the run the user would otherwise have resumed.
#[test]
fn a_run_cancelled_before_it_starts_leaves_the_directory_untouched() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 2;

    let dir = tempfile::tempdir().expect("temp dir");
    run_bootstrap(&p, &resume_options(dir.path())).expect("a completed run to protect");
    let before = raw_results_without_timings(dir.path());

    let flag = CancelFlag::new();
    flag.cancel();
    let err =
        run_bootstrap(&p, &BootstrapOptions { cancel: Some(flag), ..resume_options(dir.path()) })
            .expect_err("a pre-cancelled run must not report success");
    assert_eq!(err, BootstrapError::Cancelled);

    assert_eq!(
        raw_results_without_timings(dir.path()),
        before,
        "the cancelled run truncated the artefacts of the run already in the directory"
    );
}

/// The whole point of #1161: a cancelled run stops fitting, says it was
/// cancelled rather than that everything failed, and leaves a directory that
/// resumes into exactly the run that was interrupted.
#[test]
fn a_cancelled_run_stops_scheduling_and_resumes_into_the_uninterrupted_run() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 2;

    let whole_dir = tempfile::tempdir().expect("temp dir");
    run_bootstrap(&p, &resume_options(whole_dir.path())).expect("the uninterrupted run");

    // Cancel from the progress sink, the moment the first replicate lands. On
    // one thread that is a hard boundary: replicate 1 is journaled, replicates
    // 2 and 3 are never fitted.
    let part_dir = tempfile::tempdir().expect("temp dir");
    let flag = CancelFlag::new();
    let sink = |event: BootstrapEvent| {
        if matches!(event, BootstrapEvent::ReplicateDone { .. }) {
            flag.cancel();
        }
    };
    let err = run_bootstrap_with_progress(
        &p,
        &BootstrapOptions { cancel: Some(flag.clone()), ..resume_options(part_dir.path()) },
        Some(&sink),
    )
    .expect_err("a cancelled run must not report success");
    assert_eq!(err, BootstrapError::Cancelled, "a cancelled run reported as a failure: {err}");

    // Header, the base fit, and exactly one replicate. The two draws that were
    // never fitted are absent rather than recorded as failures — recorded, a
    // resume would carry them forward instead of fitting them.
    let rows = raw_results_without_timings(part_dir.path());
    assert_eq!(rows.len(), 3, "expected header + base + 1 replicate, got {} rows", rows.len());

    let resumed =
        run_bootstrap(&p, &BootstrapOptions { resume: true, ..resume_options(part_dir.path()) })
            .expect("the cancelled run resumes");
    assert_eq!(
        resumed.n_reused, 1,
        "the resume should reuse the single replicate the cancelled run finished"
    );
    assert!(
        resumed.replicates.iter().all(|r| r.error.is_none()),
        "a cancelled replicate was carried forward as a failed one"
    );
    assert_eq!(
        raw_results_without_timings(part_dir.path()),
        raw_results_without_timings(whole_dir.path()),
        "a cancelled-and-resumed run is not the uninterrupted run"
    );
}

/// Each `ReplicateDone` names its sample and carries that sample's OFV and
/// outcome, and each `DeltaOfvDone` its sample's Δofv (#2512) — the detail a
/// line-per-sample log prints.
///
/// Run as a resume of a run cancelled after its first replicate, so the
/// samples this run fits (2 and 3) are not its completion counts (1 and 2): a
/// `sample` that reported the count instead of the index fails here, where on
/// a fresh single-threaded run the two coincide.
#[test]
fn replicate_events_carry_the_sample_its_ofv_and_its_outcome() {
    let mut p = prepared();
    // Three iterations: the replicates must move off their start without converging. Under
    // `trust_region` (`auto` since #2976) the first step from the base estimates is the exact
    // model's full Newton step, which overshoots there and is refused, and so is the next,
    // a quarter of it; at two iterations the replicates had not moved (`Stalled`).
    p.parsed.fit_options.outer_maxiter = 3;

    let dir = tempfile::tempdir().expect("temp dir");
    let flag = CancelFlag::new();
    let stop = |event: BootstrapEvent| {
        if matches!(event, BootstrapEvent::ReplicateDone { .. }) {
            flag.cancel();
        }
    };
    let _ = run_bootstrap_with_progress(
        &p,
        &BootstrapOptions { cancel: Some(flag.clone()), dofv: true, ..resume_options(dir.path()) },
        Some(&stop),
    )
    .expect_err("cancelled");

    let seen: std::sync::Mutex<Vec<BootstrapEvent>> = std::sync::Mutex::new(Vec::new());
    let sink = |event: BootstrapEvent| seen.lock().unwrap().push(event);
    let resumed = run_bootstrap_with_progress(
        &p,
        &BootstrapOptions { resume: true, dofv: true, ..resume_options(dir.path()) },
        Some(&sink),
    )
    .expect("the resume runs");
    assert_eq!(resumed.n_reused, 1, "premise: sample 1 is reused");
    let by_sample = |sample: usize| {
        resumed
            .replicates
            .iter()
            .find(|r| r.index == sample)
            .unwrap_or_else(|| panic!("no replicate {sample}"))
    };

    let seen = seen.lock().unwrap().clone();
    let replicates: Vec<_> = seen
        .iter()
        .filter_map(|e| match *e {
            BootstrapEvent::ReplicateDone { completed, sample, ofv, outcome, skipped, .. } => {
                Some((completed, sample, ofv, outcome, skipped))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        replicates.iter().map(|r| (r.0, r.1)).collect::<Vec<_>>(),
        [(1, 2), (2, 3)],
        "one event per fitted sample, named by index rather than by count"
    );
    for &(_, sample, ofv, outcome, skipped) in &replicates {
        let r = by_sample(sample);
        assert!(r.error.is_none(), "premise: sample {sample} fitted");
        let ofv = ofv.expect("a fitted replicate reports its OFV");
        assert!(ofv.is_finite());
        assert_eq!(ofv.to_bits(), r.ofv.to_bits(), "sample {sample}");
        // The outcome agrees with the row `raw_results.csv` writes: a
        // three-iteration fit has not converged, and has moved off its start.
        assert!(!r.converged, "premise: sample {sample} did not converge");
        assert_eq!(outcome, ReplicateOutcome::NotConverged, "sample {sample}");
        // …and the default `skip_minimization_terminated` leaves it out of the
        // summary, which the event says rather than leaving the sink to guess.
        assert_eq!(skipped, Some("minimization terminated"), "sample {sample}");
    }

    let mut deltas: Vec<(usize, Option<f64>)> = seen
        .iter()
        .filter_map(|e| match *e {
            BootstrapEvent::DeltaOfvDone { sample, dofv, .. } => Some((sample, dofv)),
            _ => None,
        })
        .collect();
    deltas.sort_by_key(|d| d.0);
    // The Δofv sweep covers every replicate, the reused one included.
    assert_eq!(deltas.iter().map(|d| d.0).collect::<Vec<_>>(), [1, 2, 3]);
    for (sample, dofv) in deltas {
        let want = by_sample(sample).delta_ofv.expect("a Δofv");
        let got = dofv.expect("an evaluated replicate reports its Δofv");
        assert!(got.is_finite());
        assert_eq!(got.to_bits(), want.to_bits(), "sample {sample}");
    }
}

/// A cancel that lands *during* the base fit is a cancellation, not a failure.
///
/// The gap the first round of this change left open. `fit` reports a cancelled
/// fit with an ordinary `Err("cancelled by user")`, so a bare `?` on the base
/// fit made the run return `Failed("cancelled by user")` — `is_cancelled()`
/// false — and the check between the base fit and the replicates was never
/// reached. That is the worst place to lose the distinction: the base fit is
/// the longest single fit in the run, and with `--update-inits` it is the one
/// a user waits through.
///
/// `BootstrapEvent::Started` is emitted before the base fit begins, and `fit`
/// polls the flag at the top of its method chain, so this is exact rather than
/// a race.
#[test]
fn a_cancel_during_the_base_fit_is_a_cancellation_not_a_failure() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 2;

    let dir = tempfile::tempdir().expect("temp dir");
    let flag = CancelFlag::new();
    let sink = |event: BootstrapEvent| {
        if matches!(event, BootstrapEvent::Started { .. }) {
            flag.cancel();
        }
    };
    let err = run_bootstrap_with_progress(
        &p,
        &BootstrapOptions { cancel: Some(flag.clone()), ..resume_options(dir.path()) },
        Some(&sink),
    )
    .expect_err("a run cancelled during its base fit must not report success");
    assert_eq!(
        err,
        BootstrapError::Cancelled,
        "a cancel during the base fit was reported as a failure: {err}"
    );
    assert!(err.is_cancelled(), "the caller cannot tell the abort apart from a failed base fit");

    // Header only: the base fit never produced a row, and no replicate ran.
    assert_eq!(
        raw_results_without_timings(dir.path()).len(),
        1,
        "something was fitted after the run was cancelled"
    );
}

/// The same on a thread pool, where a cancel lands while other replicates are
/// mid-fit.
///
/// Those fits unwind with an `Err` of their own, which is indistinguishable
/// from a genuine failure — so the property asserted here is that none of them
/// reaches the journal. A recorded failure is one `--resume` carries forward
/// rather than refits, which would quietly cost the run a replicate.
#[test]
fn replicates_unwound_by_a_cancel_are_never_recorded_as_failures() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 2;

    let dir = tempfile::tempdir().expect("temp dir");
    let flag = CancelFlag::new();
    let sink = |event: BootstrapEvent| {
        if matches!(event, BootstrapEvent::ReplicateDone { .. }) {
            flag.cancel();
        }
    };
    let err = run_bootstrap_with_progress(
        &p,
        &BootstrapOptions {
            samples: 6,
            threads: Some(4),
            cancel: Some(flag.clone()),
            ..resume_options(dir.path())
        },
        Some(&sink),
    )
    .expect_err("a cancelled run must not report success");
    assert_eq!(err, BootstrapError::Cancelled);

    let rows = raw_results_without_timings(dir.path());
    let error_at = rows[0].iter().position(|h| h == "error").expect("an error column");
    for row in rows.iter().skip(1) {
        assert_eq!(
            row[error_at], "",
            "a replicate the cancel unwound was journaled as a failure: {row:?}"
        );
    }

    // Deliberately no assertion on *how many* replicates got through. On a pool
    // that is a timing property, not a contract: every fit already past the
    // entry check when the flag is set runs to completion, and the flag itself
    // is a relaxed atomic, so a loaded machine can let the whole run finish
    // before the first completion is observed. Asserting a bound here failed
    // roughly one run in three under load. Where stopping *is* a contract is on
    // one thread, and
    // `a_cancelled_run_stops_scheduling_and_resumes_into_the_uninterrupted_run`
    // pins it there, exactly.
}

/// A cancel that lands before the first replicate stops the run without fitting
/// one — the check between the base fit and the replicate loop.
///
/// Unlike the mid-loop case this is exact on any number of threads: the flag is
/// read on the thread that is about to build the pool, so there is no in-flight
/// fit to finish and nothing racing the read.
#[test]
fn a_cancel_between_the_base_fit_and_the_replicates_fits_no_replicate() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 2;

    let dir = tempfile::tempdir().expect("temp dir");
    let flag = CancelFlag::new();
    let sink = |event: BootstrapEvent| {
        if matches!(event, BootstrapEvent::BaseFitDone) {
            flag.cancel();
        }
    };
    let err = run_bootstrap_with_progress(
        &p,
        &BootstrapOptions {
            samples: 6,
            threads: Some(4),
            cancel: Some(flag.clone()),
            ..resume_options(dir.path())
        },
        Some(&sink),
    )
    .expect_err("a cancelled run must not report success");
    assert_eq!(err, BootstrapError::Cancelled);

    // Header and the base fit, and nothing else: the run never reached a
    // replicate. The base fit is still journaled, so a resume reuses it rather
    // than refitting it — which is what keeps the resumed run identical.
    assert_eq!(
        raw_results_without_timings(dir.path()).len(),
        2,
        "a replicate was fitted after the run was cancelled"
    );
}

/// The Δofv sweep is a second pass over every replicate that roughly doubles
/// the run time, so it is its own cancellation point rather than a stretch of
/// the run that ignores the flag.
#[test]
fn a_cancel_during_the_delta_ofv_sweep_ends_the_run() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 2;

    let dir = tempfile::tempdir().expect("temp dir");
    let flag = CancelFlag::new();
    let sink = |event: BootstrapEvent| {
        if matches!(event, BootstrapEvent::DeltaOfvDone { .. }) {
            flag.cancel();
        }
    };
    let err = run_bootstrap_with_progress(
        &p,
        &BootstrapOptions {
            samples: 2,
            dofv: true,
            cancel: Some(flag.clone()),
            ..resume_options(dir.path())
        },
        Some(&sink),
    )
    .expect_err("a cancel during the Δofv sweep must not report success");
    assert_eq!(err, BootstrapError::Cancelled);

    // The fits themselves finished, so the replicates are on disk and resumable
    // - it is the Δofv column that the cancelled run does not get to write.
    assert!(!dir.path().join("delta_ofv.csv").exists());
    assert_eq!(raw_results_without_timings(dir.path()).len(), 4);
}

/// A fresh run writes its manifest before the first fit, so a process killed at
/// any point leaves a directory the next `--resume` can check itself against.
#[test]
fn a_run_records_what_it_was_created_from() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 1;

    let dir = tempfile::tempdir().expect("temp dir");
    run_bootstrap(&p, &resume_options(dir.path())).expect("bootstrap runs");

    let manifest = ferx_tools::bootstrap::RunManifest::read(&dir.path().join("bootstrap_run.json"))
        .expect("the manifest is written");
    assert_eq!(manifest.seed, 42);
    assert_eq!(manifest.samples, 3);
    assert_eq!(manifest.sample_size, "original");
    assert_eq!(manifest.parameter_names.len(), 7);
    assert!(
        manifest.model_hash.is_some() && manifest.data_hash.is_some(),
        "the model and data hashes come from prepare_run"
    );
}

/// The shipped warfarin dataset carries no grouping column, so write a copy with
/// one: `STUDY` alternates by ID, and is constant within each subject.
///
/// Deriving it from the real file rather than hand-writing three rows is the
/// point — the strata have to be matched against the same IDs the reader
/// produced, through the same header conventions.
fn warfarin_with_study_column() -> tempfile::NamedTempFile {
    use std::io::Write;
    let src = std::fs::read_to_string(DATA).expect("warfarin data");
    let mut lines = src.lines();
    let header = lines.next().expect("header row");
    let id_col =
        header.split(',').position(|h| h.trim().eq_ignore_ascii_case("ID")).expect("an ID column");

    let mut out = tempfile::Builder::new().suffix(".csv").tempfile().expect("temp file");
    writeln!(out, "{header},STUDY").expect("write header");
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let id: u64 =
            line.split(',').nth(id_col).and_then(|s| s.trim().parse().ok()).expect("numeric ID");
        writeln!(out, "{line},{}", 1001 + id % 2).expect("write row");
    }
    out.flush().expect("flush");
    out
}

#[test]
fn a_stratified_run_keeps_every_replicate_at_the_stratum_sizes() {
    let p = prepared();
    let data = warfarin_with_study_column();
    let strata = ferx_tools::bootstrap::strata_from_csv(
        data.path().to_str().expect("utf-8 path"),
        &p.parsed.column_map,
        &p.population,
        "STUDY",
    )
    .expect("STUDY is constant within each subject");

    // Non-vacuity: the split has to be a real one, or "composition preserved"
    // is trivially true.
    assert_eq!(strata.groups.len(), 2, "expected two strata");
    assert!(strata.groups.values().all(|g| !g.is_empty()));
    assert_eq!(strata.groups.values().map(|g| g.len()).sum::<usize>(), p.population.subjects.len());

    let allocation = strata.allocation(&SampleSize::Original).unwrap();
    assert_eq!(
        allocation.iter().map(|(_, n)| *n).collect::<Vec<_>>(),
        strata.groups.values().map(|g| g.len()).collect::<Vec<_>>()
    );

    for index in 1..=10 {
        let replicate = resample::draw(&strata, &allocation, 11, index);
        for (label, group) in &strata.groups {
            let n = replicate.keys.iter().filter(|k| group.contains(k)).count();
            assert_eq!(
                n,
                group.len(),
                "replicate {index}: stratum `{label}` drew {n}, expected {}",
                group.len()
            );
        }
    }
}

#[test]
fn a_stratification_column_that_varies_within_a_subject_is_refused_on_real_data() {
    use std::io::Write;
    // Same dataset, but the column now changes between records of one subject —
    // a subject with more than one stratum value must be refused.
    let src = std::fs::read_to_string(DATA).expect("warfarin data");
    let mut lines = src.lines();
    let header = lines.next().expect("header row");
    let mut file = tempfile::Builder::new().suffix(".csv").tempfile().expect("temp file");
    writeln!(file, "{header},STUDY").expect("write header");
    for (i, line) in lines.filter(|l| !l.trim().is_empty()).enumerate() {
        writeln!(file, "{line},{}", 1001 + (i as u64 % 2)).expect("write row");
    }
    file.flush().expect("flush");

    let p = prepared();
    let err = ferx_tools::bootstrap::strata_from_csv(
        file.path().to_str().expect("utf-8 path"),
        &p.parsed.column_map,
        &p.population,
        "STUDY",
    )
    .unwrap_err();
    assert!(err.contains("more than one value"), "{err}");
}

#[test]
fn a_missing_model_file_is_an_error_not_a_panic() {
    assert!(prepare_run("does-not-exist.ferx", Some(DATA)).is_err());
    assert!(Path::new(MODEL).exists(), "the fixture moved");
}

// ── option validation ───────────────────────────────────────────────────────

/// A prepared run capped at one outer iteration, for the option-validation
/// checks below. Most of them reject before any fit happens.
fn quick() -> PreparedRun {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 1;
    p
}

fn err_of(options: BootstrapOptions) -> String {
    match run_bootstrap(&quick(), &options) {
        Ok(_) => panic!("expected an error"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn zero_samples_is_refused() {
    let err =
        err_of(BootstrapOptions { samples: 0, directory: None, ..BootstrapOptions::default() });
    assert!(err.contains("--samples"), "{err}");
}

#[test]
fn a_confidence_level_outside_zero_to_a_hundred_is_refused() {
    for level in [0.0, 100.0, 150.0, -5.0] {
        let err = err_of(BootstrapOptions {
            confidence_level: level,
            samples: 1,
            directory: None,
            ..BootstrapOptions::default()
        });
        assert!(err.contains("--ci"), "level {level}: {err}");
    }
}

#[test]
fn a_covstep_filter_without_the_covariance_step_is_refused() {
    // The filter reads a diagnostic that only exists when the step ran. Silently
    // ignoring it would drop a filter the user asked for.
    for options in [
        BootstrapOptions { skip_covariance_step_terminated: true, ..BootstrapOptions::default() },
        BootstrapOptions { skip_with_covstep_warnings: true, ..BootstrapOptions::default() },
    ] {
        let err = err_of(BootstrapOptions { samples: 1, directory: None, ..options });
        assert!(err.contains("--keep-covariance"), "{err}");
    }
}

#[test]
fn an_allocation_that_draws_nothing_is_refused() {
    let err = err_of(BootstrapOptions {
        samples: 1,
        sample_size: SampleSize::Total(0),
        directory: None,
        ..BootstrapOptions::default()
    });
    assert!(err.contains("0 subjects"), "{err}");
}

#[test]
fn a_missing_stratification_column_stops_the_run() {
    let err = err_of(BootstrapOptions {
        samples: 1,
        stratify_on: Some("NO_SUCH_COLUMN".to_string()),
        directory: None,
        ..BootstrapOptions::default()
    });
    assert!(err.contains("NO_SUCH_COLUMN"), "{err}");
}

#[test]
fn dofv_without_a_base_fit_is_refused() {
    // Δofv is measured against the original fit's OFV; there is no reference
    // without it.
    let err = err_of(BootstrapOptions {
        samples: 1,
        dofv: true,
        run_base_model: false,
        directory: None,
        ..BootstrapOptions::default()
    });
    assert!(err.contains("--no-run-base-model"), "{err}");
}

// ── the optional paths ──────────────────────────────────────────────────────

#[test]
fn keep_covariance_populates_the_per_replicate_standard_errors() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 1;

    let plain = run_bootstrap(
        &p,
        &BootstrapOptions {
            samples: 1,
            threads: Some(1),
            run_base_model: false,
            directory: None,
            ..BootstrapOptions::default()
        },
    )
    .expect("bootstrap");
    assert!(plain.replicates[0].standard_errors.is_none());

    let with_cov = run_bootstrap(
        &p,
        &BootstrapOptions {
            samples: 1,
            threads: Some(1),
            keep_covariance: true,
            run_base_model: false,
            directory: None,
            ..BootstrapOptions::default()
        },
    )
    .expect("bootstrap with covariance");
    let se =
        with_cov.replicates[0].standard_errors.as_ref().expect("covariance step ran, so SEs exist");
    assert_eq!(se.len(), with_cov.parameter_names.len());
    // Warfarin has a diagonal Omega and no IOV, so core reports an SE for every
    // coordinate — none of them may be absent here.
    assert!(se.iter().all(|v| v.is_some_and(|v| v.is_finite() && v >= 0.0)), "{se:?}");
}

#[test]
fn no_run_base_model_leaves_bias_and_the_normal_interval_undefined() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 1;
    let result = run_bootstrap(
        &p,
        &BootstrapOptions {
            samples: 2,
            threads: Some(1),
            run_base_model: false,
            directory: None,
            // These fits are capped at one outer iteration, so none of them
            // converges. Keeping the default filter on would exclude every
            // sample and leave the statistics NaN — correct behaviour, but it
            // would make this test vacuous about the thing it is checking.
            skip_minimization_terminated: false,
            skip_estimate_near_boundary: false,
            ..BootstrapOptions::default()
        },
    )
    .expect("bootstrap");

    assert!(result.original.is_none());
    assert_eq!(result.summary.n_included, 2);
    for p in &result.summary.parameters {
        assert!(p.original.is_none());
        assert!(p.bias.is_none(), "bias needs a reference fit");
        assert!(p.ci_standard_error.is_none());
        // The bootstrap's own statistics are still there.
        assert!(p.mean.is_finite());
    }
}

#[test]
fn a_run_whose_samples_all_terminate_reports_nothing_included() {
    // The complement of the test above, and the reason the CLI exits non-zero
    // on it: with the default filters and fits that cannot converge, every
    // sample is excluded and there is no interval to report. That must show up
    // as `n_included == 0` rather than as a plausible-looking table.
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 1;
    let result = run_bootstrap(
        &p,
        &BootstrapOptions {
            samples: 2,
            threads: Some(1),
            run_base_model: false,
            directory: None,
            ..BootstrapOptions::default()
        },
    )
    .expect("bootstrap");

    assert_eq!(result.summary.n_completed, 2, "the fits themselves ran");
    assert_eq!(result.summary.n_included, 0);
    assert!(!result.summary.excluded_by.is_empty());
    assert!(result.summary.parameters.iter().all(|p| p.mean.is_nan()));
}

// ── IOV and block Omega ─────────────────────────────────────────────────────

const IOV_MODEL: &str = "../../examples/warfarin_iov.ferx";
const IOV_DATA: &str = "../../data/warfarin_iov.csv";
const BLOCK_MODEL: &str = "../../examples/warfarin_block_omega.ferx";

#[test]
fn an_iov_model_carries_its_kappa_through_the_whole_flat_vector() {
    // Regression for the first review finding: `parameter_names` /
    // `flatten_estimates` stopped after theta, BSV Omega and sigma, so KAPPA got
    // no bootstrap SE or CI, `--update-inits` did not carry the base fit's
    // KAPPA, and `--dofv` evaluated a parameter vector that was not the
    // replicate's. All three failures were silent — the run succeeded and simply
    // did not mention the parameter.
    let mut p = prepare_run(IOV_MODEL, Some(IOV_DATA)).expect("IOV model + data load");
    p.parsed.fit_options.outer_maxiter = 2;

    assert!(p.init_params.omega_iov.is_some(), "the fixture stopped being an IOV model");

    let names = ferx_tools::bootstrap::parameter_names(&p.init_params);
    assert!(
        names.iter().any(|n| n == "OMEGA_IOV(KAPPA_CL,KAPPA_CL)"),
        "KAPPA is missing from the parameter vector: {names:?}"
    );

    let dir = tempfile::tempdir().expect("temp dir");
    let result = run_bootstrap(
        &p,
        &BootstrapOptions {
            samples: 2,
            seed: 3,
            threads: Some(1),
            dofv: true,
            skip_minimization_terminated: false,
            skip_estimate_near_boundary: false,
            directory: Some(dir.path().to_path_buf()),
            ..BootstrapOptions::default()
        },
    )
    .expect("IOV bootstrap");

    let kappa = result
        .parameter_names
        .iter()
        .position(|n| n == "OMEGA_IOV(KAPPA_CL,KAPPA_CL)")
        .expect("KAPPA is a bootstrap parameter");

    // It is estimated, summarised, and written out — not merely named.
    for r in &result.replicates {
        assert!(
            r.estimates[kappa].is_finite() && r.estimates[kappa] > 0.0,
            "replicate {} has no KAPPA estimate",
            r.index
        );
    }
    let summary = &result.summary.parameters[kappa];
    assert_eq!(summary.name, "OMEGA_IOV(KAPPA_CL,KAPPA_CL)");
    assert!(summary.mean.is_finite());
    assert!(summary.bias.is_some(), "bias needs the base fit's KAPPA");

    let header = std::fs::read_to_string(dir.path().join("raw_results.csv")).expect("raw_results");
    assert!(header.lines().next().unwrap().contains("OMEGA_IOV"));

    // `--update-inits` must hand the replicates the base fit's KAPPA, not the
    // model file's starting value.
    let base = result.original.as_ref().expect("base fit");
    let rebuilt = params_from_estimates(&p.init_params, &base.estimates);
    let rebuilt_kappa =
        rebuilt.omega_iov.as_ref().expect("the rebuild keeps the IOV block").matrix[(0, 0)];
    assert!(
        (rebuilt_kappa - base.estimates[kappa]).abs() < 1e-12,
        "the round trip lost KAPPA: {rebuilt_kappa} vs {}",
        base.estimates[kappa]
    );
}

#[test]
fn a_block_omega_lines_its_standard_errors_up_with_its_names() {
    // Regression for the third review finding. `FitResult::se_omega` is the
    // *column-major* lower triangle and carries structural zeros; the flat
    // vector here is row-major and omits them. Concatenating the two produced a
    // longer vector than there are names, so from the block's third element on
    // every SE was labelled with someone else's parameter and the sigma SE was
    // pushed off the end entirely.
    //
    // `warfarin_block_omega.ferx` is the case that shows it: a 2x2 block over
    // (ETA_CL, ETA_V) plus a standalone ETA_KA, so the lower triangle has six
    // slots of which two are structural zeros.
    let mut p = prepare_run(BLOCK_MODEL, Some(DATA)).expect("block-omega model loads");
    p.parsed.fit_options.outer_maxiter = 2;

    let names = ferx_tools::bootstrap::parameter_names(&p.init_params);
    let omega_names: Vec<&String> = names.iter().filter(|n| n.starts_with("OMEGA(")).collect();
    assert_eq!(
        omega_names,
        vec![
            "OMEGA(ETA_CL,ETA_CL)",
            "OMEGA(ETA_V,ETA_CL)",
            "OMEGA(ETA_V,ETA_V)",
            "OMEGA(ETA_KA,ETA_KA)",
        ],
        "the free lower triangle must skip the two structural zeros"
    );

    let result = run_bootstrap(
        &p,
        &BootstrapOptions {
            samples: 1,
            seed: 2,
            threads: Some(1),
            keep_covariance: true,
            skip_minimization_terminated: false,
            skip_estimate_near_boundary: false,
            directory: None,
            ..BootstrapOptions::default()
        },
    )
    .expect("block-omega bootstrap");

    let base = result.original.as_ref().expect("base fit");
    let se = base.standard_errors.as_ref().expect("the base fit runs its covariance step");

    // The decisive check: one SE per name. The old concatenation produced ten
    // entries against eight names on exactly this model.
    assert_eq!(
        se.len(),
        result.parameter_names.len(),
        "SE vector length {} does not match {} parameters",
        se.len(),
        result.parameter_names.len()
    );
    assert_eq!(se.len(), base.estimates.len());
    // And every one of them is a real, reported SE — no structural-zero slot
    // leaked in, and the sigma SE is still on the end rather than shifted off it.
    for (name, value) in result.parameter_names.iter().zip(se) {
        let v = value.unwrap_or_else(|| panic!("no SE reported for {name}"));
        assert!(v.is_finite() && v >= 0.0, "{name} has SE {v}");
    }
}

#[test]
fn dofv_is_non_negative_and_written_out() {
    // Evaluating any other parameter vector on the original data must score
    // worse than the original fit's own optimum, so every Δofv is ≥ 0. That is
    // the cheapest real check on the whole evaluation path.
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 2;

    let dir = tempfile::tempdir().expect("temp dir");
    let result = run_bootstrap(
        &p,
        &BootstrapOptions {
            samples: 2,
            seed: 9,
            threads: Some(1),
            dofv: true,
            directory: Some(dir.path().to_path_buf()),
            ..BootstrapOptions::default()
        },
    )
    .expect("bootstrap with dofv");

    for r in &result.replicates {
        let delta = r.delta_ofv.expect("every completed replicate has a Δofv");
        assert!(
            delta >= -1e-6,
            "replicate {} has a negative Δofv ({delta}), which would mean the base fit \
             was not at its own optimum",
            r.index
        );
    }
    let written = std::fs::read_to_string(dir.path().join("delta_ofv.csv")).expect("delta_ofv.csv");
    assert!(written.starts_with("sample,delta_ofv"));
    assert_eq!(written.lines().count(), 3, "header + one row per replicate");
}

/// #2506: a bootstrap replicate started at the base fit's estimates (`update_inits`,
/// PsN's default) that sits at the optimum itself must be kept, not dropped as
/// "minimization terminated". The identity resample is that replicate exactly: its
/// population is the original, so the base estimates are its MLE and the fit cannot
/// move. Before #2506 the warm BOBYQA fit came back `converged = false` (its plateau
/// check required the fit to have left its start), so `skip_minimization_terminated`
/// threw it out. The replicate is built the way `run_bootstrap` builds one — the
/// start through `flatten_estimates` → `params_from_estimates`, the population through
/// `resample::build_population` — and judged by the bootstrap's own filter.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: two FOCEI fits to convergence; opt in with --features slow-tests"
)]
fn a_replicate_started_at_its_own_optimum_is_not_excluded() {
    use ferx_core::Optimizer;
    use ferx_tools::bootstrap::{summary::exclusion_reason, ReplicateResult};

    let p = prepare_run("../../examples/two_cpt_iv.ferx", Some("../../data/two_cpt_iv.csv"))
        .expect("two_cpt_iv model + data load");
    let mut options = p.parsed.fit_options.clone();
    options.optimizer = Optimizer::Bobyqa;
    options.run_covariance_step = false;
    options.verbose = false;
    options.threads = Some(1);
    options.checkpoint = false;

    let base = fit(&p.parsed.model, &p.population, &p.init_params, &options).expect("base fit");
    assert!(base.converged, "fixture precondition: the base fit converges");

    let start = params_from_estimates(&p.init_params, &flatten_estimates(&p.init_params, &base));
    let identity = Replicate { index: 1, keys: (0..p.population.subjects.len()).collect() };
    let population = resample::build_population(&p.population, &identity);
    let warm = fit(&p.parsed.model, &population, &start, &options).expect("replicate fit");

    assert_eq!(
        warm.left_init,
        Some(false),
        "fixture precondition: a replicate started at its own optimum does not move"
    );
    assert!(warm.stationary_start, "{:?}", warm.warnings);
    assert!((warm.ofv - base.ofv).abs() < 1e-3, "replicate {} vs base {}", warm.ofv, base.ofv);
    let replicate = ReplicateResult {
        index: 1,
        estimates: flatten_estimates(&p.init_params, &warm),
        standard_errors: None,
        ofv: warm.ofv,
        converged: warm.converged,
        estimate_near_boundary: ferx_core::estimate_near_boundary(&warm),
        covariance_step_successful: false,
        covariance_step_warnings: false,
        seconds: 0.0,
        error: None,
        delta_ofv: None,
    };
    assert_eq!(
        exclusion_reason(&replicate, &BootstrapOptions::default()),
        None,
        "the replicate must be kept; warnings {:?}",
        warm.warnings
    );
}

/// The other side of the `skipped` gate: the same non-converged replicate,
/// under options that keep non-converged fits, is not skipped. Without this
/// half, an event that always said "minimization terminated" for an
/// unconverged fit would pass the test above.
#[test]
fn a_replicate_is_skipped_only_when_the_exclusion_filters_say_so() {
    let mut p = prepared();
    p.parsed.fit_options.outer_maxiter = 2;
    let dir = tempfile::tempdir().expect("temp dir");
    let seen: std::sync::Mutex<Vec<BootstrapEvent>> = std::sync::Mutex::new(Vec::new());
    let sink = |event: BootstrapEvent| seen.lock().unwrap().push(event);
    run_bootstrap_with_progress(
        &p,
        &BootstrapOptions {
            samples: 1,
            run_base_model: false,
            skip_minimization_terminated: false,
            ..resume_options(dir.path())
        },
        Some(&sink),
    )
    .expect("the run succeeds");
    let done: Vec<_> = seen
        .lock()
        .unwrap()
        .iter()
        .filter_map(|e| match *e {
            BootstrapEvent::ReplicateDone { outcome, skipped, .. } => Some((outcome, skipped)),
            _ => None,
        })
        .collect();
    assert_eq!(done, [(ReplicateOutcome::NotConverged, None)]);
}

/// #2960: every replicate integrates at the `ode_abstol` the original data gives, not at one
/// scaled to its own draw. Subject 1 alone has a DV at or above 1, so a draw without it would
/// give the replicate 1e-10 in place of the parent's 1e-6.
#[test]
fn replicates_integrate_at_the_parent_fits_tolerance() {
    let model = "\
[parameters]
  theta TVVM(1e-5, 1e-8, 1)
  theta TVV(1e5, 1, 1e8)
  omega ETA_V ~ 0.1
  sigma PROP_ERR ~ 0.2 (sd)
[individual_parameters]
  VM = TVVM
  V = TVV * exp(ETA_V)
[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  d/dt(depot) = -1.3 * depot
  d/dt(central) = 1.3 * depot / V - VM * central / (1e-4 + central)
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  method = focei
  maxiter = 0
  covariance = false
  ode_ofv_check = false
";
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT\n");
    for (id, scale) in [(1, 1e4), (2, 1.0), (3, 1.1), (4, 0.9)] {
        csv += &format!("{id},0,.,1,20,1\n");
        for (t, dv) in [(1, 1.3e-4), (4, 1.1e-4), (12, 4e-5)] {
            csv += &format!("{id},{t},{:e},0,.,2\n", dv * scale);
        }
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
    std::fs::write(&m, model).expect("write model");
    std::fs::write(&d, csv).expect("write data");
    let p = prepare_run(m.to_str().unwrap(), Some(d.to_str().unwrap())).expect("prepares");

    let options = BootstrapOptions {
        samples: 6,
        seed: 7,
        run_base_model: false,
        update_inits: false,
        ..Default::default()
    };
    let result = run_bootstrap(&p, &options).expect("bootstrap runs");

    let strata = resample::Strata::unstratified(p.population.subjects.len());
    let allocation = strata.allocation(&SampleSize::Original).expect("allocation");
    let base = eval_options(&p.parsed.fit_options);
    let mut parent = base.clone();
    ferx_core::pin_ode_abstol(&p.parsed.model, &p.population, &mut parent);
    assert_eq!(parent.ode_abstol, 1e-6);
    let mut straddled = 0;
    for r in &result.replicates {
        let drawn = resample::draw(&strata, &allocation, options.seed, r.index);
        let pop = resample::build_population(&p.population, &drawn);
        let at = |o: &FitOptions| fit(&p.parsed.model, &pop, &p.init_params, o).expect("eval").ofv;
        assert_eq!(r.ofv.to_bits(), at(&parent).to_bits(), "replicate {}", r.index);
        straddled += usize::from(at(&base).to_bits() != at(&parent).to_bits());
    }
    assert!(straddled > 0, "no draw left subject 1 out: the test cannot fail");
}
