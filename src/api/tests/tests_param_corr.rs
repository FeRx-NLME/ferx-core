use super::compute_param_corr;
use crate::types::EtaParamType;
use nalgebra::DMatrix;

fn names(ns: &[&str]) -> Vec<String> {
    ns.iter().map(|s| s.to_string()).collect()
}

/// Lognormal pair: uses the bivariate lognormal formula.
#[test]
fn lognormal_pair() {
    // ω = [[0.09, 0.045], [0.045, 0.09]]
    let w11 = 0.09_f64;
    let w12 = 0.045_f64;
    let mut omega = DMatrix::zeros(2, 2);
    omega[(0, 0)] = w11;
    omega[(1, 1)] = w11;
    omega[(0, 1)] = w12;
    omega[(1, 0)] = w12;

    let mut warnings = Vec::new();
    let corr = compute_param_corr(
        &omega,
        &[true, true],
        &[None, None],
        &names(&["ETA_CL", "ETA_V"]),
        "test",
        &mut warnings,
    )
    .expect("should return Some for block omega");

    assert!(warnings.is_empty());
    // diagonal must be 1
    assert!((corr[(0, 0)] - 1.0).abs() < 1e-12);
    assert!((corr[(1, 1)] - 1.0).abs() < 1e-12);
    // lognormal formula: (exp(w12) - 1) / sqrt((exp(w11)-1)*(exp(w11)-1))
    let expected = (w12.exp() - 1.0) / (w11.exp() - 1.0);
    assert!(
        (corr[(0, 1)] - expected).abs() < 1e-10,
        "lognormal corr {:.6} != expected {:.6}",
        corr[(0, 1)],
        expected
    );
}

/// Additive pair: falls back to eta-level formula (cov/sqrt(var_i*var_j)).
#[test]
fn additive_pair() {
    let w11 = 4.0_f64;
    let w12 = 1.0_f64;
    let mut omega = DMatrix::zeros(2, 2);
    omega[(0, 0)] = w11;
    omega[(1, 1)] = w11;
    omega[(0, 1)] = w12;
    omega[(1, 0)] = w12;

    let mut warnings = Vec::new();
    let corr = compute_param_corr(
        &omega,
        &[false, false],
        &[None, None],
        &names(&["ETA_CL", "ETA_V"]),
        "test",
        &mut warnings,
    )
    .expect("should return Some");

    assert!(warnings.is_empty());
    let expected = w12 / w11;
    assert!((corr[(0, 1)] - expected).abs() < 1e-12);
}

/// Mixed pair (one lognormal, one additive) falls back to eta-level and emits a warning.
#[test]
fn mixed_pair_warns_and_falls_back() {
    let w11 = 0.09_f64;
    let w12 = 0.03_f64;
    let mut omega = DMatrix::zeros(2, 2);
    omega[(0, 0)] = w11;
    omega[(1, 1)] = w11;
    omega[(0, 1)] = w12;
    omega[(1, 0)] = w12;

    let mut warnings = Vec::new();
    let corr = compute_param_corr(
        &omega,
        &[true, false],
        &[None, None],
        &names(&["ETA_CL", "ETA_V"]),
        "test",
        &mut warnings,
    )
    .expect("should return Some");

    assert_eq!(
        warnings,
        ["test: ETA_V × ETA_CL are not both log-normal; falling back to eta-level correlation"]
    );
    // eta-level fallback
    let expected = w12 / w11;
    assert!((corr[(0, 1)] - expected).abs() < 1e-12);
}

/// The mixed-pair warning for a two-ETA block with these types.
fn mixed_warning(types: [Option<EtaParamType>; 2]) -> Vec<String> {
    let omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.03, 0.03, 0.09]);
    let mut warnings = Vec::new();
    compute_param_corr(
        &omega,
        &[true, false],
        &types,
        &names(&["ETA_V", "ETA_CL"]),
        "test",
        &mut warnings,
    );
    warnings
}

/// #3249: the warning names each ETA's type, so a shaped ETA reads `custom`
/// and an additive one `additive`. Dies under: the old "mixed
/// lognormal/additive" text; swapping `name_i`/`name_j` or their types.
#[test]
fn mixed_pair_names_each_eta_type() {
    use EtaParamType::{Additive, Custom, LogNormal};
    let tail = "; falling back to eta-level correlation";
    assert_eq!(
        mixed_warning([Some(LogNormal), Some(Custom)]),
        [format!(
            "test: ETA_CL × ETA_V are not both log-normal (ETA_CL is custom, ETA_V is log_normal){tail}"
        )]
    );
    assert_eq!(
        mixed_warning([Some(LogNormal), Some(Additive)]),
        [format!(
            "test: ETA_CL × ETA_V are not both log-normal (ETA_CL is additive, ETA_V is log_normal){tail}"
        )]
    );
}

/// The types are named only when both are known and agree with the flag that
/// chose the formula; otherwise the warning says only "not both log-normal".
/// Dies under: dropping either side of the agreement check in `named_scale`.
#[test]
fn mixed_pair_omits_unknown_or_contradicting_types() {
    use EtaParamType::{Custom, LogNormal};
    let bare =
        "test: ETA_CL × ETA_V are not both log-normal; falling back to eta-level correlation";
    // One unknown.
    assert_eq!(mixed_warning([Some(LogNormal), None]), [bare]);
    assert_eq!(mixed_warning([None, Some(Custom)]), [bare]);
    // ETA_V is log-normal by its flag but typed custom; ETA_CL is not by its
    // flag but typed log-normal.
    assert_eq!(mixed_warning([Some(Custom), Some(Custom)]), [bare]);
    assert_eq!(mixed_warning([Some(LogNormal), Some(LogNormal)]), [bare]);
}

/// Diagonal omega returns None (no off-diagonals to report).
#[test]
fn diagonal_returns_none() {
    let mut omega = DMatrix::zeros(2, 2);
    omega[(0, 0)] = 0.09;
    omega[(1, 1)] = 0.04;
    let mut warnings = Vec::new();
    let result = compute_param_corr(
        &omega,
        &[true, true],
        &[None, None],
        &names(&["A", "B"]),
        "test",
        &mut warnings,
    );
    assert!(result.is_none());
    assert!(warnings.is_empty());
}
