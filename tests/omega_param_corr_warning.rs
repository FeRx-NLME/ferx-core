//! The parameter-correlation fallback warning names each ETA's actual scale
//! (#3249). A pair that is not both log-normal falls back to the eta-level
//! correlation; the warning used to call every non-log-normal ETA "additive",
//! so a shaped (`custom`) ETA was misdescribed. Evaluation-only fits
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
/// log-normal `KAPPA_V`. `KAPPA_V` stands alone in its `exp` so it is
/// mu-referenced (log-normal flag set); inside `exp(ETA_V + KAPPA_V)` it is
/// not, and both kappas would take the eta-level formula without a warning.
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
/// per-ETA types at the BSV call site (the parenthetical disappears).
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
/// Dies under: passing no kappa types (the parenthetical disappears).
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
