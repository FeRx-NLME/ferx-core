//! The `practically_unidentifiable` warning (#3657): its detector over a synthetic
//! covariance, both sides of each gate, and its exact text in each of its forms.
//!
//! The message's input space: no weak direction (no warning); one THETA alone (`Fix it`);
//! several THETAs each alone (`Fix them`, no reparameterization); a direction naming several
//! THETAs (`a combination of`, or `N combinations of` for several directions over one set,
//! with `Fix one of them` and the reparameterization sentence), beside any lone THETAs; and
//! `largest standard error` once there is more than one direction. The tail (limit form,
//! design) holds in every case. The detector's gates:
//! the log-SE threshold, the loading share that names a THETA, and the THETAs it examines
//! (free, log-packed, finite block, the THETA block only).

use crate::types::{
    test_helpers::bare_params, ModelParameters, OmegaMatrix, ThetaTransform, WarningCode,
    WarningEntry,
};
use nalgebra::{DMatrix, DVector};

use super::postfit::practically_unidentifiable_warning;

/// The warning for a model that uses every THETA on its natural scale.
fn warn(cov: Option<&DMatrix<f64>>, p: &ModelParameters) -> Option<(String, WarningEntry)> {
    practically_unidentifiable_warning(cov, p, &[])
}

/// `n` free, log-packed THETAs `TH1..THn`.
fn params(n: usize) -> ModelParameters {
    ModelParameters {
        theta: vec![1.0; n],
        theta_names: (1..=n).map(|i| format!("TH{i}")).collect(),
        theta_lower: vec![0.0; n],
        theta_upper: vec![100.0; n],
        theta_fixed: vec![false; n],
        ..bare_params(OmegaMatrix::from_diagonal(&[0.1], vec!["ETA".into()]))
    }
}

/// `λ v vᵀ + 0.01 I`: one direction `v` (normalised here) with variance `λ`, the rest well
/// determined (log SE 0.1).
fn one_direction(lambda: f64, v: &[f64]) -> DMatrix<f64> {
    let v = DVector::from_column_slice(v).normalize();
    &v * v.transpose() * lambda + DMatrix::identity(v.len(), v.len()) * 0.01
}

#[test]
fn single_theta_message_is_exact() {
    let cov = DMatrix::from_diagonal(&DVector::from_vec(vec![0.01, 4.0]));
    let (msg, entry) = warn(Some(&cov), &params(2)).expect("TH2 has log SE 2");
    assert_eq!(
        msg,
        "Practically unidentifiable: the data do not determine TH2 (standard error 2.00 on the \
         log scale; above 1, not determined to within a factor of e). Fix it at a value from \
         the literature or an earlier study; replace a process the fit drives toward a limit \
         by that limit (for example a binding rate running toward infinity by a \
         quasi-equilibrium or quasi-steady-state form); or change the design or the observed \
         quantity so the data inform it."
    );
    assert_eq!(entry.category, WarningCode::PracticallyUnidentifiable);
    let d = entry.details.expect("details");
    assert_eq!(d["log_se_threshold"], 1.0);
    assert_eq!(d["parameters"], serde_json::json!(["TH2"]));
    assert_eq!(d["directions"][0]["log_se"], 2.0);
    assert_eq!(d["directions"][0]["loadings"][0]["parameter"], "TH2");
    // The text is what the classifier keys on when a warning is re-read as a string.
    assert_eq!(
        crate::types::classify_warning(&msg).category,
        WarningCode::PracticallyUnidentifiable
    );
}

#[test]
fn combination_message_is_exact() {
    // log TH1 and log TH2 move together at log SE 10; their ratio is determined.
    let cov = one_direction(100.0, &[1.0, 1.0]);
    let (msg, entry) = warn(Some(&cov), &params(2)).expect("one weak direction");
    assert_eq!(
        msg,
        "Practically unidentifiable: the data do not determine a combination of TH1, TH2 \
         (standard error 10.00 on the log scale; above 1, not determined to within a factor \
         of e). Fix one of them at a value from the literature or an earlier study; \
         reparameterize so the model estimates what the data do determine (for example their \
         ratio or product); replace a process the fit drives toward a limit by that limit (for \
         example a binding rate running toward infinity by a quasi-equilibrium or \
         quasi-steady-state form); or change the design or the observed quantity so the data \
         inform it."
    );
    let d = entry.details.expect("details");
    assert_eq!(d["parameters"], serde_json::json!(["TH1", "TH2"]));
    assert_eq!(d["directions"].as_array().unwrap().len(), 1);
}

/// Two weak directions over the same two THETAs (what the floored covariance gave on the
/// two-target binding fit): each is counted, the THETAs are named once, and the reported
/// standard error is the largest, whichever order the eigensolver returns them in.
#[test]
fn several_directions_are_counted_and_names_deduplicated() {
    for (a, b) in [(17.0, 8.0), (17.0, -8.0)] {
        // Variance 25 along one diagonal of (log TH1, log TH2), 9 along the other.
        let cov = DMatrix::from_row_slice(2, 2, &[a, b, b, a]);
        let (msg, entry) = warn(Some(&cov), &params(2)).expect("two weak directions");
        assert!(
            msg.contains(
                "do not determine 2 combinations of TH1, TH2 (largest standard error 5.00"
            ),
            "{msg}"
        );
        let d = entry.details.expect("details");
        assert_eq!(d["parameters"], serde_json::json!(["TH1", "TH2"]));
        let se = |k: usize| d["directions"][k]["log_se"].as_f64().unwrap();
        assert!((se(0) - 5.0).abs() < 1e-12 && (se(1) - 3.0).abs() < 1e-12, "{d}");
    }
    // Largest in the middle: the eigensolver's own order does not put it first. Three
    // independent THETAs are not a combination: no ratio of them is determined (#3659 review
    // r1).
    let cov = DMatrix::from_diagonal(&DVector::from_vec(vec![4.0, 25.0, 9.0]));
    let (msg, _) = warn(Some(&cov), &params(3)).expect("three weak directions");
    assert_eq!(
        msg,
        "Practically unidentifiable: the data do not determine TH1, TH2, TH3 (largest standard \
         error 5.00 on the log scale; above 1, not determined to within a factor of e). Fix \
         them at values from the literature or an earlier study; replace a process the fit \
         drives toward a limit by that limit (for example a binding rate running toward \
         infinity by a quasi-equilibrium or quasi-steady-state form); or change the design or \
         the observed quantity so the data inform it."
    );
}

/// A THETA undetermined alone beside a pair undetermined together: the lone one is named
/// apart from the combination, and the combination's remedies apply (#3659 review r1).
#[test]
fn a_lone_theta_is_named_apart_from_a_combination() {
    let mut cov = DMatrix::from_diagonal(&DVector::from_vec(vec![4.0, 0.01, 0.01]));
    cov.view_mut((1, 1), (2, 2)).copy_from(&one_direction(100.0, &[1.0, 1.0]));
    let (msg, entry) = warn(Some(&cov), &params(3)).expect("two weak directions");
    assert!(
        msg.starts_with(
            "Practically unidentifiable: the data do not determine TH1; a combination of TH2, \
             TH3 (largest standard error 10.00 on the log scale"
        ),
        "{msg}"
    );
    assert!(msg.contains("Fix one of them") && msg.contains("their ratio or product"), "{msg}");
    let d = entry.details.expect("details");
    assert_eq!(d["parameters"], serde_json::json!(["TH1", "TH2", "TH3"]));
}

/// The threshold, straddled: log SE 0.99 is silent, 1.01 warns.
#[test]
fn threshold_is_straddled() {
    let at = |se: f64| DMatrix::from_diagonal(&DVector::from_vec(vec![0.01, se * se]));
    assert!(warn(Some(&at(0.99)), &params(2)).is_none());
    assert!(warn(Some(&at(1.01)), &params(2)).is_some());
    assert!(warn(None, &params(2)).is_none(), "no covariance, no warning");
}

/// A THETA is named while the ones before it make up less than 90 % of the direction.
/// Squared loadings 0.49, 0.49, 0.02 name two; 0.64, 0.25, 0.11 (0.89 after two) name three.
#[test]
fn loading_share_names_the_theta_that_make_up_the_direction() {
    let named = |v: &[f64]| {
        let (_, e) = warn(Some(&one_direction(100.0, v)), &params(3)).expect("weak");
        e.details.unwrap()["parameters"].clone()
    };
    assert_eq!(named(&[0.7, 0.7, 0.02f64.sqrt()]), serde_json::json!(["TH1", "TH2"]));
    assert_eq!(named(&[0.8, 0.5, 0.11f64.sqrt()]), serde_json::json!(["TH1", "TH2", "TH3"]));
}

/// Coordinates outside the examined block never warn, however large their variance: an
/// identity-packed THETA (negative lower bound) not used on the log scale, a fixed one, and a coordinate past the
/// THETAs (here Ω's). A non-finite entry in the block silences the whole detector rather
/// than reporting from a spectrum it cannot compute.
#[test]
fn only_free_log_packed_theta_with_finite_variance_are_examined() {
    let big = DMatrix::from_diagonal(&DVector::from_vec(vec![0.01, 100.0, 0.01]));
    let (_, e) = warn(Some(&big), &params(2)).expect("the control: TH2 is weak");
    assert_eq!(e.details.unwrap()["parameters"], serde_json::json!(["TH2"]));

    let mut p = params(2);
    p.theta_lower[1] = -1.0;
    assert!(warn(Some(&big), &p).is_none(), "identity-packed");

    let mut p = params(2);
    p.theta_fixed[1] = true;
    assert!(warn(Some(&big), &p).is_none(), "fixed");
    p.theta_fixed[0] = true;
    assert!(warn(Some(&big), &p).is_none(), "every THETA fixed: an empty block");

    // An identity-packed THETA the model uses on the log scale (`exp(THETA)`) is examined:
    // its coordinate is already a log (#3659 review r1). A logit-scale one is not.
    let mut p = params(2);
    p.theta_lower[1] = f64::NEG_INFINITY;
    let log_scale = [ThetaTransform::Identity, ThetaTransform::Log];
    let (_, e) = practically_unidentifiable_warning(Some(&big), &p, &log_scale)
        .expect("a log-scale THETA is examined");
    assert_eq!(e.details.unwrap()["parameters"], serde_json::json!(["TH2"]));
    let logit = [ThetaTransform::Identity, ThetaTransform::Logit];
    assert!(practically_unidentifiable_warning(Some(&big), &p, &logit).is_none(), "logit");

    let omega = DMatrix::from_diagonal(&DVector::from_vec(vec![0.01, 0.01, 100.0]));
    assert!(warn(Some(&omega), &params(2)).is_none(), "Ω's coordinate is past the THETAs");

    // TH2 alone would warn; a NaN anywhere in the block silences the detector.
    let mut nan = big.clone();
    nan[(0, 0)] = f64::NAN;
    assert!(warn(Some(&nan), &params(2)).is_none(), "non-finite block");
}

/// The warfarin model with clearance written as `{cl} * TVF`, fitted with a covariance step,
/// and the THETAs its `practically_unidentifiable` warning names.
fn warfarin_times_tvf_names(cl_theta: &str, cl: &str) -> serde_json::Value {
    let text = std::fs::read_to_string("examples/warfarin.ferx")
        .unwrap()
        .replace("theta TVCL(0.2, 0.001, 10.0)", cl_theta)
        .replace("CL = TVCL * exp(ETA_CL)", &format!("CL = {cl} * TVF * exp(ETA_CL)"))
        .replace(
            "theta TVKA(1.5, 0.01, 50.0)",
            "theta TVKA(1.5, 0.01, 50.0)\n  theta TVF(1.0, 0.1, 10.0)",
        );
    let model = crate::parser::model_parser::parse_full_model(&text).expect("parses").model;
    let pop = crate::io::datareader::read_nonmem_csv(
        std::path::Path::new("data/warfarin.csv"),
        None,
        None,
    )
    .unwrap();
    let opts = crate::types::FitOptions {
        verbose: false,
        run_covariance_step: true,
        ..crate::types::FitOptions::default()
    };
    let r = crate::api::fit(&model, &pop, &model.default_params, &opts).expect("fit");
    let w = r
        .warnings_structured
        .iter()
        .find(|w| w.category == WarningCode::PracticallyUnidentifiable)
        .unwrap_or_else(|| panic!("no warning in {:#?}", r.warnings));
    w.details.as_ref().unwrap()["parameters"].clone()
}

/// The fit pushes the warning (a deleted call site kills this one, not the helper tests): the
/// warfarin model with clearance written as `TVCL * TVF`, so only the product is determined.
/// Release, Linux: converges in 0.06 s with `TVCL ~ TVF` at r = −1.00 and the covariance
/// floored; TVV and TVKA are well determined (RSE 3 % and 17 %) and must not be named.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn fit_warns_on_a_product_only_the_data_determine() {
    let names = warfarin_times_tvf_names("theta TVCL(0.2, 0.001, 10.0)", "TVCL");
    assert_eq!(names, serde_json::json!(["TVCL", "TVF"]));
}

/// The same product with clearance's THETA on the log scale and unbounded below, so it is
/// identity-packed: `fit_inner` hands the model's `theta_transform` to the detector, which
/// names it beside `TVF` (#3659 review r1; passing no transform names `TVF` alone).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn fit_names_a_log_scale_theta_beside_its_partner() {
    let names = warfarin_times_tvf_names("theta LCL(-1.6, -10.0, 5.0)", "exp(LCL)");
    assert_eq!(names, serde_json::json!(["LCL", "TVF"]));
}

/// `run_covariance` replaces the matrix, so the fit's SE-derived warnings describe one that is
/// gone (#3659 review r1): the refresh drops every one of them, keeps every other warning,
/// and re-derives them from the matrix and SEs now on the result.
#[test]
fn se_derived_warnings_are_rederived_from_the_current_matrix() {
    use super::postfit::{rebuild_warnings_structured, refresh_se_derived_warnings};
    let p = params(3);
    let model = crate::types::test_helpers::bare_model(p.clone());
    let stale = [
        "Practically unidentifiable: the data do not determine TH9 (stale).",
        "High relative standard error (RSE > 50%): TH9 (900.0%). Stale.",
        "Highly correlated parameter pair(s) (|r| >= 0.95): TH8 ~ TH9 (0.99). Stale.",
    ];
    let other = "An unrelated note the refresh must keep.";
    let mut fit = crate::types::test_helpers::minimal_fit_result();
    fit.warnings = stale.iter().map(|s| s.to_string()).chain([other.to_string()]).collect();
    rebuild_warnings_structured(&mut fit);
    let codes = |f: &crate::types::FitResult| {
        f.warnings_structured.iter().map(|e| e.category).collect::<Vec<_>>()
    };
    assert!(codes(&fit).contains(&WarningCode::PracticallyUnidentifiable), "the control");

    // A well-determined matrix: all three stale ones go, nothing new comes, the note stays.
    fit.covariance_matrix = Some(DMatrix::identity(3, 3) * 0.01);
    fit.se_theta = Some(vec![0.1, 0.2, 0.05]);
    refresh_se_derived_warnings(&model, &p, &mut fit);
    rebuild_warnings_structured(&mut fit);
    assert_eq!(fit.warnings, vec![other.to_string()]);
    assert_eq!(fit.warnings_structured.len(), 1, "{:?}", codes(&fit));

    // A matrix with TH2 undetermined and TH1 ~ TH3 at r = 0.99, and TH1 at RSE 90 %: each
    // of the three is derived from what is on the result now.
    fit.covariance_matrix = Some(DMatrix::from_row_slice(
        3,
        3,
        &[0.01, 0.0, 0.0099, 0.0, 100.0, 0.0, 0.0099, 0.0, 0.01],
    ));
    fit.se_theta = Some(vec![0.9, 0.2, 0.05]);
    refresh_se_derived_warnings(&model, &p, &mut fit);
    rebuild_warnings_structured(&mut fit);
    for code in [
        WarningCode::InflatedRse,
        WarningCode::HighCorrelation,
        WarningCode::PracticallyUnidentifiable,
    ] {
        let n = codes(&fit).iter().filter(|&&c| c == code).count();
        assert_eq!(n, 1, "{code:?} in {:?}", fit.warnings);
    }
    let e = fit
        .warnings_structured
        .iter()
        .find(|e| e.category == WarningCode::PracticallyUnidentifiable)
        .expect("checked above");
    assert_eq!(e.details.as_ref().unwrap()["parameters"], serde_json::json!(["TH2"]));
    assert_eq!(fit.warnings.len(), 4, "the three and the note: {:?}", fit.warnings);
    assert!(fit.warnings.iter().any(|w| w == other));
}
