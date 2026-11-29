//! The parameter-scale correlation is chosen from each ETA's type (#3256),
//! and a pair with no closed form warns, naming each ETA's actual scale
//! (#3249; a shaped ETA reads `custom`, not "additive"). Evaluation-only fits
//! (`outer_maxiter = 0`): the warning is computed from the reported matrix,
//! whatever the optimizer did.

use std::path::Path;

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::FitResult;
use ferx_core::{fit, read_nonmem_csv, FitOptions};

/// `examples/warfarin_block_omega.ferx` with `ETA_CL` Box-Cox shaped: the
/// known repro (FeRx-NLME/ferx-r#806).
const BSV_SRC: &str = "
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  block_omega (ETA_CL, ETA_V) = [0.09, 0.02, 0.04]
  omega ETA_KA ~ 0.30
  sigma PROP_ERR ~ 0.02 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

[eta_shape]
  ETA_CL ~ boxcox()

[fit_options]
  method = foce
";

/// A block kappa whose `KAPPA_CL` sits in a Box-Cox sum (`custom`), beside a
/// log-normal `KAPPA_V`.
const IOV_SRC: &str = "
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  theta LAM(0.5, -3.0, 3.0, FIX)
  omega ETA_CL ~ 0.09
  omega ETA_KA ~ 0.30
  block_kappa (KAPPA_CL, KAPPA_V) = [0.01, 0.002, 0.01]
  sigma PROP_ERR ~ 0.2 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL + (exp(KAPPA_CL)^LAM - 1) / LAM)
  V  = TVV  * exp(KAPPA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method = foce
";

fn evaluate(src: &str, data: &str, occ: Option<&str>) -> FitResult {
    let parsed = parse_full_model(src).expect("the model must parse");
    let pop = read_nonmem_csv(Path::new(data), None, occ).expect("the dataset must load");
    let options =
        FitOptions { outer_maxiter: 0, run_covariance_step: false, ..parsed.fit_options.clone() };
    fit(&parsed.model, &pop, &parsed.model.default_params, &options).expect("the evaluation runs")
}

/// The one warning carrying `prefix`, asserted to be the only one.
fn corr_warning(r: &FitResult, prefix: &str) -> String {
    let hits: Vec<&String> = r.warnings.iter().filter(|w| w.starts_with(prefix)).collect();
    assert_eq!(hits.len(), 1, "one {prefix} warning expected, got {:?}", r.warnings);
    hits[0].clone()
}

/// Dies under: the pre-#3249 "mixed lognormal/additive" text; dropping the
/// per-ETA types at the BSV call site (the types read `unknown`).
#[test]
fn a_shaped_eta_is_named_custom_not_additive() {
    let r = evaluate(BSV_SRC, "data/warfarin_block_omega.csv", None);
    let w = corr_warning(&r, "omega_param_corr:");
    assert_eq!(
        w,
        "omega_param_corr: ETA_V × ETA_CL are not both log-normal \
         (ETA_V is log_normal, ETA_CL is custom); falling back to eta-level correlation",
    );
    assert!(!w.contains("additive"), "{w}");
}

/// The kappa call site reads `kappa_param_types`.
/// Dies under: passing no kappa types (the types read `unknown`).
#[test]
fn a_shaped_kappa_is_named_custom_not_additive() {
    let r = evaluate(IOV_SRC, "data/warfarin_iov.csv", Some("OCC"));
    let w = corr_warning(&r, "omega_iov_param_corr:");
    assert_eq!(
        w,
        "omega_iov_param_corr: KAPPA_V × KAPPA_CL are not both log-normal \
         (KAPPA_V is log_normal, KAPPA_CL is custom); falling back to eta-level correlation",
    );
}

/// #3256: kappas inside `exp(ETA + KAPPA)` are typed `log_normal` but carry
/// no mu-ref log flag, so the old flag-keyed choice reported the eta-level
/// 0.2 without a warning.
const IOV_SHARED_EXP_SRC: &str = "
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V ~ 0.04
  omega ETA_KA ~ 0.30
  block_kappa (KAPPA_CL, KAPPA_V) = [0.01, 0.002, 0.01]
  sigma PROP_ERR ~ 0.2 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL + KAPPA_CL)
  V  = TVV  * exp(ETA_V + KAPPA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method = foce
";

/// The log-normal formula at `[0.01, 0.002, 0.01]`, against a 2-D trapezoid
/// quadrature of `corr(e^{κ_1}, e^{κ_2})` (`python3
/// ~/ferx-probes/3256/oracle.py`): 0.199200801098, realised gap 3e-11 to the
/// closed form; bound 1e-10. Eta-level is 0.2.
/// Dies under: keying the kappa formula on the mu-ref flag again (0.2).
#[test]
fn kappa_in_shared_exp_takes_lognormal() {
    let r = evaluate(IOV_SHARED_EXP_SRC, "data/warfarin_iov.csv", Some("OCC"));
    let corr = r.omega_iov_param_corr.as_ref().expect("a block kappa reports a correlation");
    let c = corr[(1, 0)];
    assert!((c - 0.199200801098).abs() < 1e-10, "{c}");
    let hits: Vec<_> = r.warnings.iter().filter(|w| w.contains("param_corr")).collect();
    assert!(hits.is_empty(), "{hits:?}");
}

/// `BSV_SRC` with `V` additive: a shaped (`custom`) ETA beside an additive
/// one has no closed form, so it warns and reports eta-level
/// `0.02/√(0.09·0.04)`.
/// Dies under: the old silent arm for two non-log-normal ETAs coming back.
#[test]
fn a_shaped_eta_beside_an_additive_eta_warns() {
    let src = BSV_SRC.replace("V  = TVV  * exp(ETA_V)", "V  = TVV  + ETA_V");
    assert_ne!(src, BSV_SRC, "the replace must hit");
    let r = evaluate(&src, "data/warfarin_block_omega.csv", None);
    let w = corr_warning(&r, "omega_param_corr:");
    assert_eq!(
        w,
        "omega_param_corr: ETA_V × ETA_CL are not both log-normal \
         (ETA_V is additive, ETA_CL is custom); falling back to eta-level correlation",
    );
    let c = r.omega_param_corr.as_ref().expect("a block reports a correlation")[(1, 0)];
    assert!((c - 1.0 / 3.0).abs() < 1e-12, "{c}");
}

/// #3262 review r1 finding 5: the signs reach both `compute_param_corr`
/// calls, in `postfit::param_corrs` (which `fit()` calls). BSV slots 0 and 1 are `+`, the block pair (`ETA_V` +,
/// `ETA_KA` −) has product −, and the κ pair (`KAPPA_CL` +, `KAPPA_V` −) has
/// product −, so a κ read from the BSV slots (`[+, +]`) or either call site
/// fed `+1` turns its pair positive.
const SIGNED_SRC: &str = "
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  block_omega (ETA_V, ETA_KA) = [0.04, 0.02, 0.30]
  block_kappa (KAPPA_CL, KAPPA_V) = [0.01, 0.002, 0.01]
  sigma PROP_ERR ~ 0.2 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL + KAPPA_CL)
  V  = TVV  * exp(ETA_V - KAPPA_V)
  KA = TVKA / exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method = foce
";

/// The log-normal closed forms with `s_i·s_j = −1`: BSV
/// `(e^{−0.02}−1)/√((e^{0.04}−1)(e^{0.30}−1))` = −0.165714483092 (unsigned
/// +0.169062), κ `(e^{−0.002}−1)/(e^{0.01}−1)` = −0.198802797599 (unsigned
/// +0.199201). The closed forms are checked against quadrature in
/// `tests_param_corr.rs`; this pins the wiring. Bound 1e-10.
/// Dies under: `kappa_signs` reading `random_effect_signs[k]`; `vec![Some(1)]`
/// for either matrix in `postfit::param_corrs`, which `fit()` calls.
#[test]
fn signs_reach_both_param_corr_calls() {
    let r = evaluate(SIGNED_SRC, "data/warfarin_iov.csv", Some("OCC"));
    let bsv = r.omega_param_corr.as_ref().expect("a block reports a correlation");
    let kappa = r.omega_iov_param_corr.as_ref().expect("a block kappa reports a correlation");
    let (b, k) = (bsv[(2, 1)], kappa[(1, 0)]);
    assert!((b - -0.165714483092).abs() < 1e-10, "BSV {b}");
    assert!((k - -0.198802797599).abs() < 1e-10, "kappa {k}");
    let hits: Vec<_> = r.warnings.iter().filter(|w| w.contains("param_corr")).collect();
    assert!(hits.is_empty(), "{hits:?}");
}
