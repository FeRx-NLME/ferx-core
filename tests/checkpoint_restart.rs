//! Integration tests for checkpoint / restart of a stopped run (#755).
//!
//! These drive the public `fit()` with an absolute `checkpoint_path` (so nothing
//! is written into the working directory) and either a hand-built checkpoint
//! (to exercise the resume path deterministically) or a short real fit with a
//! zero-second interval (to exercise the write + delete-on-success wiring across
//! estimators). All fits are eval-only or a handful of iterations — no
//! convergence loops (Tier-2 rules).

use ferx_core::estimation::parameterization::{coordinate_names, pack_params};
use ferx_core::io::checkpoint::{self, Checkpoint, SCHEMA_VERSION};
use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::{
    fit, read_nonmem_csv, CompiledModel, EstimationMethod, FitOptions, Optimizer, Population,
};
use std::path::Path;

const MODEL_SRC: &str = r"
[parameters]
  theta TVCL(0.13, 0.001, 10.0)
  theta TVV(8.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.09
  omega ETA_KA ~ 0.20
  sigma PROP_ERR ~ 0.01 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method = focei
";

fn load_model_and_pop() -> (CompiledModel, Population) {
    let model = parse_model_string(MODEL_SRC).expect("model parses");
    let pop = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("data loads");
    (model, pop)
}

/// Absolute temp path unique to this process + tag (no working-dir pollution).
fn tmp_path(tag: &str) -> String {
    format!("/tmp/ferx_ckpt_it_{}_{}.tmp", tag, std::process::id())
}

fn base_opts(path: &str) -> FitOptions {
    let mut o = FitOptions::default();
    o.method = EstimationMethod::FoceI;
    o.run_covariance_step = false;
    o.verbose = false;
    o.checkpoint = true;
    o.checkpoint_path = Some(path.to_string());
    o.checkpoint_model_hash = Some("MODELHASH".to_string());
    o.checkpoint_data_hash = Some("DATAHASH".to_string());
    o
}

/// A checkpoint whose hashes/layout match this model but whose packed TVCL is
/// moved to `tvcl`, so a successful resume is observable as `theta[0] == tvcl`.
fn checkpoint_with_tvcl(model: &CompiledModel, tvcl: f64) -> Checkpoint {
    let mut packed = pack_params(&model.default_params);
    packed[0] = tvcl.ln(); // TVCL is packed as log (positive lower bound)
    Checkpoint {
        schema_version: SCHEMA_VERSION,
        ferx_version: "test".to_string(),
        model_hash: Some("MODELHASH".to_string()),
        data_hash: Some("DATAHASH".to_string()),
        method_chain: vec!["focei".to_string()],
        stage_idx: 0,
        packed,
        coord_names: coordinate_names(&model.default_params),
        iter: 11,
        ofv: 123.4,
        unix_time: 0,
    }
}

/// Serializes these tests. Every one drives a real `fit()`, and `fit()` runs
/// the checkpoint sink lifecycle (`init` / `maybe_write` / `finish_success`)
/// inside the process-shared rayon pool. The sink is thread-local, so two fits
/// interleaved onto the same pool worker (rayon work-stealing) would clobber
/// each other's sink and delete the wrong checkpoint file — a schedule-dependent
/// flake. Holding this lock for the whole test keeps a single active sink in
/// flight at a time.
static FIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn fit_guard() -> std::sync::MutexGuard<'static, ()> {
    // Ignore poisoning: a panicking test still leaves the lock usable so the
    // remaining tests report their own result rather than a lock error.
    FIT_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn resume_seeds_params_and_emits_banner() {
    let _guard = fit_guard();
    let (model, pop) = load_model_and_pop();
    let path = tmp_path("resume");
    checkpoint::remove(&path);
    checkpoint::save_atomic(&path, &checkpoint_with_tvcl(&model, 0.25)).unwrap();

    let mut opts = base_opts(&path);
    opts.outer_maxiter = 0; // eval-only: resumed params are returned unchanged

    let result = fit(&model, &pop, &model.default_params, &opts).expect("resumed fit runs");

    // The resumed TVCL (0.25), not the model default (0.13), is what the fit used.
    assert!(
        (result.theta[0] - 0.25).abs() < 1e-6,
        "resume should seed TVCL from the checkpoint (got {})",
        result.theta[0]
    );
    assert!(
        result.warnings.iter().any(|w| w.contains("Resuming from checkpoint")),
        "a resume banner should be recorded in warnings: {:?}",
        result.warnings
    );
    checkpoint::remove(&path);
}

#[test]
fn hash_mismatch_starts_fresh() {
    let _guard = fit_guard();
    let (model, pop) = load_model_and_pop();
    let path = tmp_path("mismatch");
    checkpoint::remove(&path);
    checkpoint::save_atomic(&path, &checkpoint_with_tvcl(&model, 0.25)).unwrap();

    let mut opts = base_opts(&path);
    opts.outer_maxiter = 0;
    // Model hash differs from the checkpoint's → integrity check fails.
    opts.checkpoint_model_hash = Some("A_DIFFERENT_MODEL".to_string());

    let result = fit(&model, &pop, &model.default_params, &opts).expect("fresh fit runs");

    assert!(
        (result.theta[0] - 0.13).abs() < 1e-6,
        "hash mismatch must ignore the checkpoint and use the model default TVCL (got {})",
        result.theta[0]
    );
    assert!(
        result.warnings.iter().any(|w| w.contains("Ignoring checkpoint")),
        "an 'ignoring checkpoint' warning should be recorded: {:?}",
        result.warnings
    );
    // The stale checkpoint was removed by the reject path.
    assert!(checkpoint::load(&path).is_none(), "stale checkpoint should be deleted");
    checkpoint::remove(&path);
}

/// #3768: a file written before it can hold a moved `FIX` value. It is refused with the
/// parameter's name, for a θ and for an ω; a file that holds the model's values is resumed.
#[test]
fn a_checkpoint_with_a_moved_fixed_value_is_refused() {
    let _guard = fit_guard();
    let src = MODEL_SRC
        .replace("TVKA(1.0, 0.01, 50.0)", "TVKA(1.0, 0.01, 50.0, FIX)")
        .replace("ETA_KA ~ 0.20", "ETA_KA ~ 0.20 FIX");
    let model = parse_model_string(&src).expect("model parses");
    let (_, pop) = load_model_and_pop();
    let path = tmp_path("moved_fix");
    let names = coordinate_names(&model.default_params);
    let omega_ka = names.iter().position(|n| n.contains("ETA_KA")).expect("ω(KA) coordinate");
    let mut opts = base_opts(&path);
    opts.outer_maxiter = 0;

    // Coordinate 2 is TVKA. A move far below the tolerance stands for optimizer round-off.
    for (moved, by, resumed) in [(2, 1e-12, true), (2, -0.11, false), (omega_ka, -0.15, false)] {
        let mut cp = checkpoint_with_tvcl(&model, 0.25);
        cp.packed[moved] += by;
        checkpoint::save_atomic(&path, &cp).unwrap();
        let result = fit(&model, &pop, &model.default_params, &opts).expect("fit runs");

        let tvcl = if resumed { 0.25 } else { 0.13 };
        let case = format!("{} moved by {by}: {:?}", names[moved], result.warnings);
        assert!((result.theta[0] - tvcl).abs() < 1e-6, "TVCL {}, {case}", result.theta[0]);
        assert!((result.theta[2] - 1.0).abs() < 1e-11, "TVKA {}, {case}", result.theta[2]);
        assert!((result.omega[(2, 2)] - 0.20).abs() < 1e-11, "ω {}, {case}", result.omega[(2, 2)]);
        let said = |text: &str| result.warnings.iter().any(|w| w.contains(text));
        assert_eq!(said("Resuming from checkpoint"), resumed, "{case}");
        let refusal = format!("another value for the `FIX` parameter {} than", names[moved]);
        assert_eq!(said(&refusal), !resumed, "{case}");
    }
    checkpoint::remove(&path);
}

/// There is one checkpoint file, so only start 0 of a multi-start fit resumes it: the other
/// starts begin where they do without a checkpoint. All of them used to load it, which put
/// every start on one point (review of #3775).
#[test]
fn only_start_0_of_a_multi_start_fit_resumes_the_checkpoint() {
    let _guard = fit_guard();
    let (model, pop) = load_model_and_pop();
    let path = tmp_path("multi_start");
    let mut opts = base_opts(&path);
    opts.outer_maxiter = 0; // each start's row holds the point it began at
    opts.n_starts = 3;
    let starts = || {
        let r = fit(&model, &pop, &model.default_params, &opts).expect("fit runs");
        r.starts.iter().map(|s| s.theta.clone()).collect::<Vec<_>>()
    };

    checkpoint::remove(&path);
    let fresh = starts();
    checkpoint::save_atomic(&path, &checkpoint_with_tvcl(&model, 0.25)).unwrap();
    let resumed = starts();

    assert!((fresh[0][0] - 0.13).abs() < 1e-6, "{fresh:?}");
    assert!((resumed[0][0] - 0.25).abs() < 1e-6, "{resumed:?}");
    assert_eq!(resumed[1..], fresh[1..]);
    assert_ne!(fresh[1], fresh[2]);
    assert!(checkpoint::load(&path).is_none(), "a finished fit leaves no checkpoint");
}

/// Start 0 alone reads the checkpoint, so what it said about the file must reach the result
/// when another start wins, for a resumed file and for a refused one, and once when start 0
/// wins itself (round 2 of the review of #3775).
#[test]
fn a_multi_start_fit_says_what_it_did_with_the_checkpoint_whichever_start_wins() {
    let _guard = fit_guard();
    let (model, pop) = load_model_and_pop();
    let path = tmp_path("multi_start_note");
    let notes = |tvcl: f64, hash: &str| {
        checkpoint::save_atomic(&path, &checkpoint_with_tvcl(&model, tvcl)).unwrap();
        let mut opts = base_opts(&path);
        opts.outer_maxiter = 0;
        opts.n_starts = 3;
        opts.checkpoint_model_hash = Some(hash.to_string());
        // A poor TVCL, so that a perturbed start beats start 0 when that starts fresh.
        let mut init = model.default_params.clone();
        init.theta[0] = 1.0;
        let r = fit(&model, &pop, &init, &opts).expect("fit runs");
        let winner = r.starts.iter().position(|s| s.selected).expect("a winner");
        let said = |text: &str| r.warnings.iter().filter(|w| w.starts_with(text)).count();
        (winner, said("Resuming from checkpoint"), said("Ignoring checkpoint"))
    };
    // TVCL 9.0 is a worse start than any perturbed one, 0.13 a better one.
    let (winner, resuming, ignoring) = notes(9.0, "MODELHASH");
    assert!(winner != 0 && (resuming, ignoring) == (1, 0), "{winner} {resuming} {ignoring}");
    let (winner, resuming, ignoring) = notes(9.0, "ANOTHER_MODEL");
    assert!(winner != 0 && (resuming, ignoring) == (0, 1), "{winner} {resuming} {ignoring}");
    assert_eq!(notes(0.13, "MODELHASH"), (0, 1, 0));
    checkpoint::remove(&path);
}

#[test]
fn disabled_ignores_existing_checkpoint() {
    let _guard = fit_guard();
    let (model, pop) = load_model_and_pop();
    let path = tmp_path("disabled");
    checkpoint::remove(&path);
    checkpoint::save_atomic(&path, &checkpoint_with_tvcl(&model, 0.25)).unwrap();

    let mut opts = base_opts(&path);
    opts.outer_maxiter = 0;
    opts.checkpoint = false; // whole checkpoint subsystem off

    let result = fit(&model, &pop, &model.default_params, &opts).expect("fit runs");

    assert!(
        (result.theta[0] - 0.13).abs() < 1e-6,
        "checkpoint = false must not resume (got TVCL {})",
        result.theta[0]
    );
    assert!(
        !result.warnings.iter().any(|w| w.contains("Resuming")),
        "no resume banner when checkpointing is disabled: {:?}",
        result.warnings
    );
    // The file is left untouched (neither read nor deleted).
    assert!(checkpoint::load(&path).is_some(), "disabled run must not touch the file");
    checkpoint::remove(&path);
}

#[test]
fn hashless_options_do_not_resume() {
    let _guard = fit_guard();
    // A checkpoint carrying hashes, but options with none: integrity can't be
    // verified, so the run must NOT resume (None == None must not count as a
    // match). It starts fresh from the model default.
    let (model, pop) = load_model_and_pop();
    let path = tmp_path("hashless");
    checkpoint::remove(&path);
    checkpoint::save_atomic(&path, &checkpoint_with_tvcl(&model, 0.25)).unwrap();

    let mut opts = base_opts(&path);
    opts.outer_maxiter = 0;
    opts.checkpoint_model_hash = None;
    opts.checkpoint_data_hash = None;

    let result = fit(&model, &pop, &model.default_params, &opts).expect("fit runs");

    assert!(
        (result.theta[0] - 0.13).abs() < 1e-6,
        "must not resume without an integrity check (got TVCL {})",
        result.theta[0]
    );
    assert!(
        !result.warnings.iter().any(|w| w.contains("Resuming")),
        "no resume without verifiable hashes: {:?}",
        result.warnings
    );
    checkpoint::remove(&path);
}

/// A real FOCEI fit with a zero-second interval writes at least one checkpoint
/// during the run, then deletes it on success. Exercises the NLopt objective
/// write site and `finish_success` end to end.
#[test]
fn focei_fit_writes_then_removes_checkpoint() {
    let _guard = fit_guard();
    let (model, pop) = load_model_and_pop();
    let path = tmp_path("focei_run");
    checkpoint::remove(&path);

    let mut opts = base_opts(&path);
    opts.outer_maxiter = 2; // a couple of iterations, not to convergence
    opts.checkpoint_interval_secs = 0; // every eval is "due"

    let result = fit(&model, &pop, &model.default_params, &opts).expect("short fit runs");
    assert!(result.theta[0].is_finite());
    assert!(checkpoint::load(&path).is_none(), "checkpoint must be removed after a successful fit");
    checkpoint::remove(&path);
}

/// Same for the Gauss-Newton estimator, which owns its own loop and writes at a
/// different site.
#[test]
fn gauss_newton_fit_checkpoints_and_cleans_up() {
    let _guard = fit_guard();
    let (model, pop) = load_model_and_pop();
    let path = tmp_path("gn_run");
    checkpoint::remove(&path);

    let mut opts = base_opts(&path);
    opts.method = EstimationMethod::FoceGn;
    opts.outer_maxiter = 2;
    opts.checkpoint_interval_secs = 0;

    let result = fit(&model, &pop, &model.default_params, &opts).expect("short GN fit runs");
    assert!(result.theta[0].is_finite());
    assert!(
        checkpoint::load(&path).is_none(),
        "checkpoint must be removed after a successful GN fit"
    );
    checkpoint::remove(&path);
}

/// And for SAEM, whose write site snapshots the sampler state.
#[test]
fn saem_fit_checkpoints_and_cleans_up() {
    let _guard = fit_guard();
    let (model, pop) = load_model_and_pop();
    let path = tmp_path("saem_run");
    checkpoint::remove(&path);

    let mut opts = base_opts(&path);
    opts.method = EstimationMethod::Saem;
    opts.saem_n_exploration = 2;
    opts.saem_n_convergence = 2;
    opts.checkpoint_interval_secs = 0;

    let result = fit(&model, &pop, &model.default_params, &opts).expect("short SAEM fit runs");
    assert!(result.theta[0].is_finite());
    assert!(
        checkpoint::load(&path).is_none(),
        "checkpoint must be removed after a successful SAEM fit"
    );
    checkpoint::remove(&path);
}

/// The built-in BFGS/L-BFGS outer loop owns a third write site (the NLopt driver
/// and Gauss-Newton are the other two), so it needs its own run: the tests above
/// route to NLopt and to GN and never enter it.
#[test]
fn builtin_bfgs_fit_checkpoints_and_cleans_up() {
    let _guard = fit_guard();
    let (model, pop) = load_model_and_pop();
    let path = tmp_path("bfgs_run");
    checkpoint::remove(&path);

    let mut opts = base_opts(&path);
    opts.optimizer = Optimizer::Lbfgs; // the built-in loop, not NLopt's L-BFGS
    opts.outer_maxiter = 2;
    opts.checkpoint_interval_secs = 0;

    let result = fit(&model, &pop, &model.default_params, &opts).expect("short BFGS fit runs");
    assert!(result.theta[0].is_finite());
    assert!(
        checkpoint::load(&path).is_none(),
        "checkpoint must be removed after a successful built-in BFGS fit"
    );
    checkpoint::remove(&path);
}

/// #1317 guard: the outer drivers must checkpoint through
/// `BestPoint::write_checkpoint`, never at the eval that happens to be current
/// when the interval elapses. The unit tests around `BestPoint` pin the
/// tracker's behaviour but cannot see the call sites, so reverting one driver to
/// a direct `maybe_write` of its current point — the exact defect #1317 reports,
/// an L-BFGS line-search probe recorded as the fit's position — leaves them all
/// green. Counting the direct callers per file is what dies on that edit.
///
/// The permitted direct callers are `BestPoint::write_checkpoint` itself and
/// SAEM, whose current iterate *is* the state being checkpointed (there is no
/// "probe" to confuse it with: the stochastic approximation has no line search).
#[test]
fn optimizer_loops_checkpoint_through_the_best_point_tracker() {
    for (file, allowed, why) in [
        (
            "src/estimation/outer_optimizer.rs",
            1usize,
            "only BestPoint::write_checkpoint may call maybe_write",
        ),
        ("src/estimation/gauss_newton.rs", 0, "GN must checkpoint via BestPoint::write_checkpoint"),
        ("src/estimation/saem.rs", 1, "SAEM's current iterate is its state, so it writes directly"),
    ] {
        let src = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("read {file}: {e}"));
        let n = src.matches("maybe_write(").count();
        assert_eq!(
            n, allowed,
            "{file}: {n} direct `maybe_write(` call(s), expected {allowed} — {why}"
        );
    }
}
