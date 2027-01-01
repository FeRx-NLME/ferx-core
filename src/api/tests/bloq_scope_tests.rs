//! Tier-1 tests for #1824: `fit()` honours `FitOptions::bloq_method` per call.
//!
//! **The gap.** Every censored-likelihood, gradient, Hessian and diagnostic path read
//! `model.bloq_method`, which only the parser and the file entry points stamped from the
//! options. `fit` takes `&CompiledModel` (not `Clone`), so it could not stamp, and a direct
//! `fit()` with `bloq_method = M3` in the options on a `drop` model scored the censored rows
//! as ordinary observations, reported `drop`, and warned nothing. Measured at `d43afca9`: the
//! M3 request and the `Drop` control were bit-identical.
//!
//! **The rule.** `FitOptions::bloq_method` is an `Option`: `Some(m)` runs this call under `m`,
//! `None` under the model's own method. `fit` arms it (`types::arm_bloq_override`, carried to
//! the workers by `pool::FitScope::bloq`) and every reader asks
//! `CompiledModel::bloq_in_force` (pinned by `tests/bloq_in_force_is_the_one_reader.rs`).
//!
//! Every case reads **which method the fit reports** (`FitResult::bloq_method`, built from
//! `bloq_in_force`) and the objective, against a reference run where the model itself carries
//! the method and the options set no override — the pre-#1824 stamped path.
#[allow(unused_imports)]
use ferx_model::internal::*;

use super::*;
use crate::types::BloqMethod;

const MODEL: &str = "examples/warfarin_bloq.ferx";
const DATA: &str = "data/warfarin_bloq.csv";

/// `examples/warfarin_bloq.ferx` on `data/warfarin_bloq.csv` (an `m3` file with `CENS = 1`
/// rows), with the model's own method set to `own`.
fn warfarin_bloq(own: BloqMethod) -> (CompiledModel, Population) {
    let mut parsed = crate::parser::model_parser::parse_full_model_file(Path::new(MODEL))
        .expect("parse warfarin_bloq");
    let (population, _) = read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        DATA,
        None,
        None,
        None,
        &parsed.column_map,
    )
    .expect("read warfarin_bloq");
    parsed.model.bloq_method = own;
    (parsed.model, population)
}

/// An evaluation at the initial estimates: `outer_maxiter = 0`, FOCEI (the file's method, so
/// M3 runs with interaction and raises no FOCE-M3 note), no covariance step.
fn opts(bloq: Option<BloqMethod>, threads: usize) -> FitOptions {
    FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        bloq_method: bloq,
        outer_maxiter: 0,
        run_covariance_step: false,
        verbose: false,
        threads: Some(threads),
        ..Default::default()
    }
}

fn run_on(own: BloqMethod, bloq: Option<BloqMethod>, threads: usize) -> FitResult {
    let (model, population) = warfarin_bloq(own);
    fit(&model, &population, &model.default_params, &opts(bloq, threads)).expect("fit")
}

fn run(own: BloqMethod, bloq: Option<BloqMethod>) -> FitResult {
    run_on(own, bloq, 1)
}

/// The fixture must carry censored rows, and the two methods must reach different
/// objectives on it, or every bit-equality below holds whether the override is read or not.
fn straddle(m3: &FitResult, drop: &FitResult) {
    let (_, population) = warfarin_bloq(BloqMethod::Drop);
    assert!(
        population.subjects.iter().any(|s| s.has_censored_observation()),
        "the fixture carries no censored rows"
    );
    assert!(m3.ofv.is_finite() && drop.ofv.is_finite());
    assert_eq!(m3.bloq_method, "m3", "reference M3 run reports m3");
    assert_eq!(drop.bloq_method, "drop", "reference drop run reports drop");
    assert_ne!(
        m3.ofv.to_bits(),
        drop.ofv.to_bits(),
        "M3 and drop agree on this fixture ({:.17e})",
        m3.ofv
    );
}

/// **B1 — the reported defect: `Some(M3)` on a `drop` model scores M3.** At `d43afca9` this
/// reported `drop` with the drop objective bit for bit.
///
/// Mutations: arm `None` in `fit_unstamped` and drop `FitScope::bloq` (the override never
/// reaches a reader) → label and OFV; revert one likelihood reader to the field → OFV only
/// (and the reader guard).
#[test]
fn a_direct_fit_with_m3_in_the_options_scores_m3_on_a_drop_model() {
    let m3 = run(BloqMethod::M3, None);
    let drop = run(BloqMethod::Drop, None);
    straddle(&m3, &drop);

    let direct = run(BloqMethod::Drop, Some(BloqMethod::M3));
    assert_eq!(direct.bloq_method, "m3", "reported method");
    assert_eq!(
        direct.ofv.to_bits(),
        m3.ofv.to_bits(),
        "direct fit() OFV {:.17e} vs the M3 path {:.17e} (drop {:.17e})",
        direct.ofv,
        m3.ofv,
        drop.ofv
    );
}

/// **B2 — the other direction, which a union rule (#1613's) could not express: an explicit
/// `Some(Drop)` turns M3 off on an `m3` model.**
///
/// Mutation: `bloq_in_force` as "M3 from either side wins" → this test and B7 (whose `None`
/// call pins `Drop` on an `m3` model).
#[test]
fn an_explicit_drop_in_the_options_overrides_an_m3_model() {
    let m3 = run(BloqMethod::M3, None);
    let drop = run(BloqMethod::Drop, None);
    straddle(&m3, &drop);

    let direct = run(BloqMethod::M3, Some(BloqMethod::Drop));
    assert_eq!(direct.bloq_method, "drop", "reported method");
    assert_eq!(direct.ofv.to_bits(), drop.ofv.to_bits(), "drop objective");
}

/// **B3 — `None` defers to the model, both ways: a caller who parses an `m3` file and passes
/// `FitOptions::default()` stays on M3** (the failure #1824 warned "options win" would cause),
/// **and agreeing options change nothing** (what every file entry point passes).
///
/// Mutation: `bloq_in_force` as "the options win, `None` is `Drop`" → the `None` half.
#[test]
fn no_override_defers_to_the_model_and_agreeing_options_change_nothing() {
    let m3 = run(BloqMethod::M3, None);
    let drop = run(BloqMethod::Drop, None);
    straddle(&m3, &drop);

    let (model, population) = warfarin_bloq(BloqMethod::M3);
    let defaulted = fit(
        &model,
        &population,
        &model.default_params,
        &FitOptions { bloq_method: None, ..opts(None, 1) },
    )
    .expect("fit");
    assert_eq!(defaulted.bloq_method, "m3", "None on an m3 model");

    for (own, want) in [(BloqMethod::M3, &m3), (BloqMethod::Drop, &drop)] {
        let agreeing = run(own, Some(own));
        assert_eq!(agreeing.bloq_method, want.bloq_method, "{own:?}: label");
        assert_eq!(agreeing.ofv.to_bits(), want.ofv.to_bits(), "{own:?}: objective");
    }
}

/// **B4 — the pool's workers carry the override.** On four threads the per-subject solves run
/// on workers that never saw `fit_unstamped`'s guard; only `FitScope` reaches them.
///
/// Mutation: delete the `bloq` install in `FitScope::install_on_worker` and the arm in
/// `FitScope::armed` → the workers score drop and the objective moves.
#[test]
fn the_fit_pool_workers_score_the_override() {
    let m3 = run_on(BloqMethod::M3, None, 4);
    let drop = run_on(BloqMethod::Drop, None, 4);
    straddle(&m3, &drop);

    let direct = run_on(BloqMethod::Drop, Some(BloqMethod::M3), 4);
    assert_eq!(direct.bloq_method, "m3", "reported method");
    assert_eq!(
        direct.ofv.to_bits(),
        m3.ofv.to_bits(),
        "four-thread direct fit() OFV {:.17e} vs M3 {:.17e}",
        direct.ofv,
        m3.ofv
    );
}

/// **B5 — the override ends with the call.** Neither the calling thread nor a later default
/// `fit()` on the same model sees it; and a nested `None` reads its own model, not the
/// enclosing override.
///
/// Mutation: make `BloqOverrideGuard::drop` a no-op → the thread still reads M3 afterwards.
#[test]
fn the_override_does_not_outlive_the_call() {
    let (model, population) = warfarin_bloq(BloqMethod::Drop);
    let _ = fit(&model, &population, &model.default_params, &opts(Some(BloqMethod::M3), 1))
        .expect("fit");
    assert_eq!(model.bloq_in_force(), BloqMethod::Drop, "calling thread after the fit");
    let after = fit(&model, &population, &model.default_params, &opts(None, 1)).expect("fit");
    assert_eq!(after.bloq_method, "drop", "a later default fit");

    let outer = crate::types::arm_bloq_override(Some(BloqMethod::M3));
    assert_eq!(model.bloq_in_force(), BloqMethod::M3, "armed");
    {
        let _inner = crate::types::arm_bloq_override(None);
        assert_eq!(model.bloq_in_force(), BloqMethod::Drop, "nested None reads the model");
    }
    assert_eq!(model.bloq_in_force(), BloqMethod::M3, "restored after the nested call");
    drop(outer);
    assert_eq!(model.bloq_in_force(), BloqMethod::Drop, "restored after the outer call");
}

/// **B6 — the post-hoc steps score the fit's recorded method.** `run_covariance` is handed the
/// `drop` model the direct fit ran on with an M3 override, and default options: it must
/// differentiate the M3 objective the estimates minimise, as it does for the stamped fit.
///
/// Mutation: delete the `bloq_method` lines in `fitted_marginal_options` → the step runs under
/// drop and the standard errors move.
#[test]
fn run_covariance_scores_the_method_the_fit_recorded() {
    let (drop_model, population) = warfarin_bloq(BloqMethod::Drop);
    let (m3_model, _) = warfarin_bloq(BloqMethod::M3);
    let direct =
        fit(&drop_model, &population, &drop_model.default_params, &opts(Some(BloqMethod::M3), 1))
            .expect("direct fit");
    let stamped =
        fit(&m3_model, &population, &m3_model.default_params, &opts(None, 1)).expect("stamped fit");
    assert_eq!(direct.ofv.to_bits(), stamped.ofv.to_bits(), "same estimates");

    let defaults = FitOptions { verbose: false, threads: Some(1), ..Default::default() };
    let se = |fit: &FitResult, model: &CompiledModel| -> Vec<f64> {
        crate::run_covariance(fit, Some(model), Some(&population), &defaults)
            .expect("run_covariance")
            .se_theta
            .expect("standard errors")
    };
    let want = se(&stamped, &m3_model);
    let got = se(&direct, &drop_model);
    // The straddle: the same fit's step under drop lands elsewhere.
    let mut as_drop = direct.clone();
    as_drop.bloq_method = "drop".to_string();
    let under_drop = se(&as_drop, &drop_model);
    assert!(want.iter().chain(&got).chain(&under_drop).all(|v| v.is_finite()));
    assert_ne!(
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        under_drop.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "the drop and M3 covariance steps agree on this fixture"
    );
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "SE(θ) of the direct fit {got:?} vs the stamped fit {want:?}"
    );
}

/// The resolver alone, both sides of its gate: a recorded label wins over the caller's
/// override; an empty label (a result that recorded none) leaves the caller's.
#[test]
fn fitted_marginal_options_takes_the_recorded_method_when_there_is_one() {
    let mut fit = FitResult {
        bloq_method: "m3".to_string(),
        ..crate::types::test_helpers::minimal_fit_result()
    };
    let caller = FitOptions { bloq_method: Some(BloqMethod::Drop), ..Default::default() };
    let resolved = crate::estimation::fit_inputs::fitted_marginal_options(&fit, &caller);
    assert_eq!(resolved.bloq_method, Some(BloqMethod::M3), "recorded m3");
    fit.bloq_method = String::new();
    let resolved = crate::estimation::fit_inputs::fitted_marginal_options(&fit, &caller);
    assert_eq!(resolved.bloq_method, Some(BloqMethod::Drop), "nothing recorded");
}

/// **B7 — `fit_from_files` is bit-identical to before #1824.** It ignores the file's
/// `[fit_options]` by design, so on an `m3` file a caller with no `bloq_method` opinion gets
/// `drop` (the old `model.bloq_method = opts.bloq_method` stamp of a `Drop` default), and one
/// asking for M3 gets M3.
///
/// Mutation: delete the options-side pin in `fit_from_files` → the `None` call scores M3.
#[test]
fn fit_from_files_keeps_ignoring_the_files_bloq_method() {
    let eval = |bloq: Option<BloqMethod>| {
        crate::fit_from_files(MODEL, Some(DATA), None, Some(opts(bloq, 1))).expect("fit")
    };
    let m3 = run(BloqMethod::M3, None);
    let drop = run(BloqMethod::Drop, None);
    straddle(&m3, &drop);

    let none = eval(None);
    assert_eq!(none.bloq_method, "drop", "no opinion on an m3 file");
    assert_eq!(none.ofv.to_bits(), drop.ofv.to_bits(), "no opinion: drop objective");
    let asked = eval(Some(BloqMethod::M3));
    assert_eq!(asked.bloq_method, "m3", "asked for m3");
    assert_eq!(asked.ofv.to_bits(), m3.ofv.to_bits(), "asked: M3 objective");
}

/// **B8 — the standalone `check_model_options` honours `options.bloq_method` (review r1 #1).**
/// It is `pub` and takes the options, but its M3 gates read `bloq_in_force`, which only `fit()`
/// armed: `Some(M3)` on a `drop` + `block_sigma` model returned no error while `fit()` on the
/// same inputs refused. Both sides of the gate in one test: `Some(M3)` → the code, `None` →
/// none.
///
/// Mutation: delete the arm at the top of `check_model_options` → the `Some(M3)` half.
#[test]
fn check_model_options_reads_the_options_bloq_method() {
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(1.0, 0.1, 10.0)\n  theta TVV(10.0, 1.0, 100.0)\n  \
         omega ETA_CL ~ 0.04\n  block_sigma (PROP_ERR, ADD_ERR) = [0.01, 0.02, 0.25]\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V  = TVV\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  \
         DV ~ combined(PROP_ERR, ADD_ERR)\n",
    )
    .expect("block_sigma model parses");
    assert_eq!(model.bloq_method, BloqMethod::Drop, "fixture: a drop model");
    let codes = |bloq: Option<BloqMethod>| -> Vec<String> {
        crate::api::check_model_options(
            &model,
            &FitOptions {
                bloq_method: bloq,
                // FOCEI and Laplace fit the combination.
                method: EstimationMethod::Foce,
                ..Default::default()
            },
        )
        .into_iter()
        .map(|d| d.code.to_string())
        .collect()
    };
    const CODE: &str = "E_BLOCK_SIGMA_M3_UNSUPPORTED";
    let with_m3 = codes(Some(BloqMethod::M3));
    let without = codes(None);
    assert!(with_m3.iter().any(|c| c == CODE), "Some(M3): {with_m3:?}");
    assert!(!without.iter().any(|c| c == CODE), "None on a drop model: {without:?}");
    assert_eq!(model.bloq_in_force(), BloqMethod::Drop, "nothing outlives the call");
}

/// #3149: each subject's `ofv_contribution` is a term of the published objective, so they
/// sum to the OFV under every quadrature objective as under FOCEI. On this M3 fixture
/// Laplace used to report the FOCEI scores, 0.0831 off its OFV (the sign differs from
/// the uncensored `one_cpt_iv`, where it was 0.0444).
#[test]
fn the_contributions_sum_to_every_quadrature_objective() {
    let (model, population) = warfarin_bloq(BloqMethod::M3);
    use EstimationMethod::{FoceI, Laplace};
    for (method, n_agq) in [(FoceI, 1), (Laplace, 1), (Laplace, 2), (FoceI, 2)] {
        let o = FitOptions { method, n_agq, ..opts(None, 1) };
        let r = fit(&model, &population, &model.default_params, &o).expect("fit");
        let sum: f64 = r.subjects.iter().map(|s| s.ofv_contribution).sum();
        assert!((sum - r.ofv).abs() < 1e-9, "{method:?}, n_agq {n_agq}: Σ {sum} vs OFV {}", r.ofv);
    }
}

/// #3149: a chained `agq_eval_only` readout publishes the quadrature OFV, so the
/// contributions must sum to it whatever estimator produced the EBEs it follows (the
/// post-fit pass re-solves them as conditional modes). Measured |Σ − OFV| on Linux x86_64 (macOS
/// arm64 agrees to the printed digits): 2.74e-9 after FOCEI, 7.42e-10 after SAEM, whose EBEs are
/// re-found at the post-fit tolerance; the bound is 3.6× over the larger.
#[test]
fn the_contributions_sum_to_a_chained_quadrature_readout() {
    let (model, population) = warfarin_bloq(BloqMethod::M3);
    for first in [EstimationMethod::FoceI, EstimationMethod::Saem] {
        let o = FitOptions {
            method: first,
            methods: vec![first, EstimationMethod::Laplace],
            agq_eval_only: true,
            outer_maxiter: 8,
            ..opts(None, 1)
        };
        let r = fit(&model, &population, &model.default_params, &o).expect("fit");
        let sum: f64 = r.subjects.iter().map(|s| s.ofv_contribution).sum();
        assert!((sum - r.ofv).abs() < 1e-8, "[{first:?}, laplace]: Σ {sum} vs OFV {}", r.ofv);
    }
}

/// #3149 on the IOV path: the κ̂ reach the quadrature term, so the contributions of an
/// IOV Laplace fit sum to its OFV. Measured |Σ − OFV| is 0 (exact) on Linux x86_64 and macOS
/// arm64: the same term is summed in the same order.
#[test]
fn the_contributions_sum_to_an_iov_laplace_objective() {
    let mut parsed = crate::parser::model_parser::parse_full_model_file(Path::new(
        "examples/warfarin_iov_bloq.ferx",
    ))
    .expect("parse warfarin_iov_bloq");
    let (population, _) = read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        "data/warfarin_iov_bloq.csv",
        None,
        Some("OCC"),
        None,
        &parsed.column_map,
    )
    .expect("read warfarin_iov_bloq");
    parsed.model.bloq_method = BloqMethod::M3;
    let o = FitOptions { method: EstimationMethod::Laplace, ..opts(None, 1) };
    let r = fit(&parsed.model, &population, &parsed.model.default_params, &o).expect("fit");
    assert!(!r.ebe_kappas.is_empty(), "premise: an IOV fit");
    let sum: f64 = r.subjects.iter().map(|s| s.ofv_contribution).sum();
    assert!((sum - r.ofv).abs() < 1e-9, "Σ {sum} vs OFV {}", r.ofv);
}

// --- W_FOCEI_M3_PREDICTION_DEPENDENT_VARIANCE (#2647) --------------------------------------

const FOCEI_M3: &str = "W_FOCEI_M3_PREDICTION_DEPENDENT_VARIANCE";

/// The warning's one positive configuration: FOCEI at one node, `m3`, proportional error.
/// Each negative below changes exactly one of these.
fn focei_m3_case() -> (CompiledModel, FitOptions) {
    let mut model = crate::types::test_helpers::analytical_model(GradientMethod::Fd);
    model.error_spec = crate::types::ErrorSpec::Single(crate::types::ErrorModel::Proportional);
    let options = FitOptions {
        methods: vec![EstimationMethod::FoceI],
        interaction: true,
        bloq_method: Some(BloqMethod::M3),
        ..Default::default()
    };
    (model, options)
}

fn warns_focei_m3(model: &CompiledModel, options: &FitOptions) -> bool {
    check_model_options(model, options).iter().any(|d| d.code == FOCEI_M3)
}

#[test]
fn focei_m3_warns_under_proportional_and_combined_error() {
    let (mut model, options) = focei_m3_case();
    let diags = check_model_options(&model, &options);
    let hit = diags.iter().find(|d| d.code == FOCEI_M3).expect("focei + m3 + proportional");
    // A warning: `ferx check` stays valid and `fit()` still runs.
    assert_eq!(hit.severity, crate::diagnostics::Severity::Warning);
    assert!(hit.message.contains("n_agq > 1"), "{}", hit.message);
    // The estimates message, not SAEM's OFV-only one.
    assert!(hit.message.contains("biases omega"), "{}", hit.message);
    assert!(!hit.message.contains("SAEM"), "{}", hit.message);

    model.error_spec = crate::types::ErrorSpec::Single(crate::types::ErrorModel::Combined);
    assert!(warns_focei_m3(&model, &options), "combined error depends on the prediction");

    // FOCEI-anchored quadrature scales its grid by the same shrunken H̃.
    let (model, mut options) = focei_m3_case();
    options.n_agq = 5;
    assert!(warns_focei_m3(&model, &options), "focei with n_agq > 1 must warn");

    // An evaluation-only IMP stage does not produce the estimates: FOCEI still does.
    let (model, mut options) = focei_m3_case();
    options.methods = vec![EstimationMethod::FoceI, EstimationMethod::Imp];
    options.imp_eval_only = true;
    assert!(warns_focei_m3(&model, &options), "[focei, imp] + imp_eval_only must warn");
    options.imp_eval_only = false;
    assert!(!warns_focei_m3(&model, &options), "an estimating imp stage must not warn");
}

/// An additive error form whose magnitude reads `IPRED` (#3121) still has a variance that
/// depends on the prediction: the model-level predicate, not the error form's, must gate.
#[test]
fn focei_m3_warns_for_an_additive_magnitude_that_reads_ipred() {
    let src = |magnitude: &str| {
        format!(
            "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(30.0, 1.0, 500.0)\n  \
             theta TVKA(1.2, 0.05, 20.0)\n  theta TH_B(0.4, 0.01, 5.0)\n  omega ETA_CL ~ 0.09\n  \
             sigma ADD_ERR ~ 0.05 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
             V = TVV\n  KA = TVKA\n[structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n\
             [error_model]\n  DV ~ additive({magnitude})\n"
        )
    };
    let options = focei_m3_case().1;
    let reads =
        crate::parser::model_parser::parse_model_string(&src("ADD_ERR * exp(-TH_B * IPRED)"))
            .expect("parse IPRED magnitude");
    assert!(!reads.error_spec.has_f_dependent_variance(), "the error form itself is additive");
    assert!(warns_focei_m3(&reads, &options), "an IPRED-reading magnitude must warn");
    let plain = crate::parser::model_parser::parse_model_string(&src("ADD_ERR * TH_B"))
        .expect("parse theta magnitude");
    assert!(!warns_focei_m3(&plain, &options), "a theta-only magnitude must not warn");
}

#[test]
fn focei_m3_warning_is_silent_when_one_condition_fails() {
    // Additive error: the censored curvature stays positive.
    let (mut model, options) = focei_m3_case();
    model.error_spec = crate::types::ErrorSpec::Single(crate::types::ErrorModel::Additive);
    assert!(!warns_focei_m3(&model, &options), "additive error must not warn");

    // No M3: no censored term.
    let (model, mut options) = focei_m3_case();
    options.bloq_method = Some(BloqMethod::Drop);
    assert!(!warns_focei_m3(&model, &options), "bloq_method = drop must not warn");

    // The recommended methods: Laplace and AGQ, anchored on the exact Hessian.
    let (model, mut options) = focei_m3_case();
    options.methods = vec![EstimationMethod::Laplace];
    assert!(!warns_focei_m3(&model, &options), "laplace must not warn");
    options.n_agq = 5;
    assert!(!warns_focei_m3(&model, &options), "AGQ must not warn");

    // A later Laplace stage produces the estimates.
    let (model, mut options) = focei_m3_case();
    options.methods = vec![EstimationMethod::FoceI, EstimationMethod::Laplace];
    assert!(!warns_focei_m3(&model, &options), "[focei, laplace] must not warn");

    // Non-interaction FOCE has its own censored term (the FOCE-M3 note covers it).
    let (model, mut options) = focei_m3_case();
    options.methods = vec![EstimationMethod::Foce];
    assert!(!warns_focei_m3(&model, &options), "foce must not warn");
}

#[test]
fn focei_m3_warning_follows_the_gn_interaction_flag() {
    // `gn` / `gn_hybrid` score the FOCEI marginal under `interaction`, the SB one without.
    for gn in [EstimationMethod::FoceGn, EstimationMethod::FoceGnHybrid] {
        let (model, mut options) = focei_m3_case();
        options.methods = vec![gn];
        assert!(warns_focei_m3(&model, &options), "{gn:?} with interaction must warn");
        options.interaction = false;
        assert!(!warns_focei_m3(&model, &options), "{gn:?} without interaction must not warn");
    }
}

/// The warning reaches `FitResult::warnings` on the shipped BLOQ example, which runs this
/// combination (`focei`, `m3`, proportional error).
#[test]
fn focei_m3_warning_reaches_the_fit_result() {
    let m3 = run(BloqMethod::M3, None);
    let hits: Vec<_> = m3.warnings.iter().filter(|w| w.contains("inner Hessian (#2647)")).collect();
    assert_eq!(hits.len(), 1, "{:?}", m3.warnings);
    let drop = run(BloqMethod::Drop, None);
    assert!(
        !drop.warnings.iter().any(|w| w.contains("inner Hessian (#2647)")),
        "{:?}",
        drop.warnings
    );
}

fn focei_m3_message(model: &CompiledModel, options: &FitOptions) -> Option<String> {
    check_model_options(model, options).into_iter().find(|d| d.code == FOCEI_M3).map(|d| d.message)
}

/// SAEM's estimates do not use the FOCEI `H̃`, but `saem_ofv = focei` reports its marginal
/// as the OFV, so the warning fires with the OFV-only message, and only then.
#[test]
fn focei_m3_warning_covers_saem_ofv_focei_only() {
    let saem = || {
        let (model, mut options) = focei_m3_case();
        options.methods = vec![EstimationMethod::Saem];
        options.saem_ofv = crate::types::SaemOfv::Focei;
        (model, options)
    };
    let (model, options) = saem();
    let msg = focei_m3_message(&model, &options).expect("saem_ofv = focei must warn");
    assert!(msg.contains("SAEM estimates are not affected"), "{msg}");
    assert!(!msg.contains("biases omega"), "{msg}");

    // The default SAEMOBJ, and the quadrature / IS readouts, do not use H̃.
    for ofv in [crate::types::SaemOfv::Saem, crate::types::SaemOfv::Agq, crate::types::SaemOfv::Imp]
    {
        let (model, mut options) = saem();
        options.saem_ofv = ofv;
        assert!(focei_m3_message(&model, &options).is_none(), "saem_ofv = {ofv:?} must not warn");
    }
    // Without interaction the FOCE (Sheiner–Beal) objective is reported.
    let (model, mut options) = saem();
    options.interaction = false;
    assert!(focei_m3_message(&model, &options).is_none(), "non-interaction SAEM must not warn");
    // An evaluator stage after SAEM owns the OFV; `saem_ofv` is not read.
    let (model, mut options) = saem();
    options.methods = vec![EstimationMethod::Saem, EstimationMethod::Imp];
    options.imp_eval_only = true;
    assert!(focei_m3_message(&model, &options).is_none(), "[saem, imp] eval-only must not warn");
    // Additive error: no bias to report.
    let (mut model, options) = saem();
    model.error_spec = crate::types::ErrorSpec::Single(crate::types::ErrorModel::Additive);
    assert!(focei_m3_message(&model, &options).is_none(), "additive SAEM must not warn");
}
