use super::*;
use crate::estimation::parameterization::packed_fixed_mask;
use crate::parser::model_parser::parse_model_string;
use crate::types::test_helpers::minimal_fit_result;
use crate::types::{WarningEntry, WarningSeverity};
use nalgebra::DMatrix;

// ── BIC variants ────────────────────────────────────────────────────────────

/// A 59-subject, 155-observation fit: three θ, all reaching an η-bearing
/// parameter, two diagonal Ω, one σ. The same tally is anchored against an
/// external BIC oracle in `crates/ferx-search/tests/bic_pharmpy_anchor.rs`.
fn pheno_like() -> FitResult {
    let mut r = minimal_fit_result();
    r.ofv = 586.27605628188053;
    r.ofv_data = r.ofv;
    r.n_subjects = 59;
    r.n_obs = 155;
    r.n_parameters = 6;
    r.bic_inputs = BicInputs {
        n_obs: 155,
        theta_random: 3,
        theta_fixed: 0,
        omega: 2,
        kappa: 0,
        sigma: 1,
        sigma_random: false,
    };
    r
}

#[test]
fn bic_variants_match_hand_computed_penalties() {
    // ofv 100; 20 subjects, 200 obs; θ 2 random + 1 fixed-class, Ω 3 (block),
    // κ 1, σ 2 with iiv_on_ruv → σ joins the random class.
    let mut r = minimal_fit_result();
    r.ofv = 100.0;
    r.ofv_data = r.ofv;
    r.n_subjects = 20;
    r.n_parameters = 9;
    r.bic_inputs = BicInputs {
        n_obs: 200,
        theta_random: 2,
        theta_fixed: 1,
        omega: 3,
        kappa: 1,
        sigma: 2,
        sigma_random: true,
    };
    let ls = 20f64.ln();
    let lo = 200f64.ln();
    let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
    assert!(close(bic(&r, BicType::Mixed), 100.0 + 8.0 * ls + 1.0 * lo));
    assert!(close(bic(&r, BicType::Iiv), 100.0 + 3.0 * ls));
    assert!(close(bic(&r, BicType::Random), 100.0 + 9.0 * ls));
    assert!(close(bic(&r, BicType::Fixed), 100.0 + 9.0 * lo));

    // Without the RUV eta, σ moves back to the ln(n_obs) class.
    r.bic_inputs.sigma_random = false;
    assert!(close(bic(&r, BicType::Mixed), 100.0 + 6.0 * ls + 3.0 * lo));
}

#[test]
fn bic_fixed_reproduces_fit_result_bic_bit_for_bit() {
    // The same expression `fit()` evaluates, so `Fixed` is not merely close.
    let mut r = pheno_like();
    r.bic = Some(r.ofv_data + r.n_parameters as f64 * (r.bic_inputs.n_obs as f64).ln());
    assert_eq!(bic(&r, BicType::Fixed).to_bits(), r.bic.unwrap().to_bits());
}

/// #3399: on a priored fit every variant adds its penalty to the data half of the
/// objective, as `fit()` does for `FitResult::bic`, not to the penalized total.
/// Mutation: `result.ofv` in `bic()`.
#[test]
fn bic_variants_leave_out_the_prior_penalty() {
    let mut r = pheno_like();
    r.ofv = 110.0;
    r.ofv_data = 100.0;
    r.ofv_prior = 10.0;
    let ls = 59f64.ln();
    let lo = 155f64.ln();
    for (kind, want) in [
        (BicType::Mixed, 100.0 + 5.0 * ls + lo),
        (BicType::Iiv, 100.0 + 2.0 * ls),
        (BicType::Random, 100.0 + 6.0 * ls),
        (BicType::Fixed, 100.0 + 6.0 * lo),
    ] {
        let got = bic(&r, kind);
        assert!((got - want).abs() < 1e-12, "{kind:?}: {got} vs {want}");
    }
}

/// #3399: an infinite prior penalty leaves the BIC at its data value, as it leaves
/// `FitResult::bic`. Mutations: `result.ofv` (infinite) and `ofv - ofv_prior` (NaN).
#[test]
fn bic_of_a_fit_with_an_infinite_prior_penalty_is_its_data_value() {
    let mut r = pheno_like();
    let data_only = bic(&r, BicType::Fixed);
    assert!(data_only.is_finite());
    r.ofv_prior = f64::INFINITY;
    r.ofv = f64::INFINITY;
    assert_eq!(bic(&r, BicType::Fixed), data_only);
}

#[test]
fn bic_is_nan_when_the_tally_is_missing_or_degenerate() {
    // A pre-#1177 bundle: all-zero tally against a non-zero parameter count.
    let mut r = pheno_like();
    r.bic_inputs = BicInputs::default();
    for kind in [BicType::Mixed, BicType::Iiv, BicType::Random, BicType::Fixed] {
        assert!(bic(&r, kind).is_nan(), "{kind:?} must be NaN without a tally");
    }
    // A tally that does not partition n_parameters is refused too.
    let mut r = pheno_like();
    r.n_parameters = 7;
    assert!(bic(&r, BicType::Mixed).is_nan());
    // Zero subjects cannot take a log …
    let mut r = pheno_like();
    r.n_subjects = 0;
    assert!(bic(&r, BicType::Random).is_nan());
    assert!(bic(&r, BicType::Mixed).is_nan());
    // … but a convention that never needs that log still works.
    assert!(bic(&r, BicType::Fixed).is_finite());
}

#[test]
fn bic_mixed_needs_only_the_logs_its_classes_use() {
    // Every free parameter random-class and n_obs = 0 (a TTE-only fit whose
    // record count went unrecorded): ln(n_obs) is never taken.
    let mut r = minimal_fit_result();
    r.ofv = 50.0;
    r.ofv_data = r.ofv;
    r.n_subjects = 10;
    r.n_parameters = 2;
    r.bic_inputs = BicInputs {
        n_obs: 0,
        theta_random: 1,
        theta_fixed: 0,
        omega: 1,
        kappa: 0,
        sigma: 0,
        sigma_random: false,
    };
    assert!((bic(&r, BicType::Mixed) - (50.0 + 2.0 * 10f64.ln())).abs() < 1e-12);
    assert!(bic(&r, BicType::Fixed).is_nan());
}

/// A fit with no free parameter has penalty 0 under every convention, whatever
/// `n_subjects` / `n_obs` say — so `Fixed` stays `FitResult::bic` on an old
/// all-FIX bundle that recorded neither count, rather than NaN while the other
/// three return `ofv_data`. A prior penalty (`ofv` 52) stays out of it, as it does
/// with free parameters (#3399).
#[test]
fn bic_of_a_fit_with_no_free_parameter_is_the_data_ofv_under_every_convention() {
    let mut r = minimal_fit_result();
    r.ofv = 52.0;
    r.ofv_data = 42.0;
    r.ofv_prior = 10.0;
    r.n_parameters = 0;
    r.bic_inputs = BicInputs::default(); // n_obs = 0
    r.n_subjects = 0;
    for kind in [BicType::Mixed, BicType::Iiv, BicType::Random, BicType::Fixed] {
        assert_eq!(bic(&r, kind), 42.0, "{kind:?}");
    }
}

#[test]
fn bic_type_serde_uses_snake_case_tokens() {
    assert_eq!(serde_json::to_string(&BicType::Mixed).unwrap(), "\"mixed\"");
    assert_eq!(serde_json::from_str::<BicType>("\"iiv\"").unwrap(), BicType::Iiv);
    assert_eq!(BicType::default(), BicType::Mixed);
}

// ── bic_inputs_for: the tally fit() records ─────────────────────────────────

const WARFARIN_TAIL: &str = r#"
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)
"#;

fn model_free_dim(model_text: &str) -> usize {
    parse_model_string(model_text).expect("model parses").free_packed_dim()
}

fn tally(model_text: &str, n_obs: usize) -> BicInputs {
    let model = parse_model_string(model_text).expect("model parses");
    let template = &model.default_params;
    let mask = packed_fixed_mask(template);
    let out = bic_inputs_for(&model, template, &mask, n_obs);
    assert_eq!(
        out.n_free(),
        mask.iter().filter(|&&f| !f).count(),
        "tally must partition the free packed parameters"
    );
    out
}

#[test]
fn tally_splits_theta_by_eta_linkage_and_honours_fix() {
    let text = format!(
        r#"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  theta TVF(0.8, 0.1, 1.0) FIX
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  sigma PROP_ERR ~ 0.02 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * TVF
{WARFARIN_TAIL}"#
    );
    let t = tally(&text, 123);
    assert_eq!(
        t,
        BicInputs {
            n_obs: 123,
            theta_random: 2,
            theta_fixed: 1, // TVKA: no eta reaches KA; TVF is FIX and uncounted
            omega: 2,
            kappa: 0,
            sigma: 1,
            sigma_random: false,
        }
    );
}

#[test]
fn tally_counts_block_omega_elements_and_iov_kappas() {
    let text = format!(
        r#"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  block_omega (ETA_CL, ETA_V) = [0.09, 0.02, 0.04]
  omega ETA_KA ~ 0.30
  kappa KAPPA_CL ~ 0.01
  sigma PROP_ERR ~ 0.2 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL + KAPPA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)
{WARFARIN_TAIL}"#
    );
    let t = tally(&text, 10);
    assert_eq!(t.theta_random, 3);
    assert_eq!(t.theta_fixed, 0);
    // 2×2 block → 3 Cholesky elements, plus the diagonal ETA_KA; the two
    // cross-block structural zeros are not parameters.
    assert_eq!(t.omega, 4);
    assert_eq!(t.n_free(), model_free_dim(&text));
    assert_eq!(t.kappa, 1);
    assert_eq!(t.sigma, 1);
}

#[test]
fn tally_moves_sigma_to_the_random_class_under_iiv_on_ruv() {
    let text = r#"
[parameters]
  theta TVCL(0.13, 0.001, 10.0)
  theta TVV(8.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.30
  omega ETA_RUV ~ 0.05
  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)
  iiv_on_ruv = ETA_RUV
"#;
    let t = tally(text, 10);
    assert!(t.sigma_random);
    assert_eq!(t.sigma, 1);
    assert_eq!(t.omega, 4);
    assert_eq!(t.n_random_class(), 3 + 4 + 1);
    assert_eq!(t.n_fixed_class(), 0);
}

// ── Strictness ──────────────────────────────────────────────────────────────

fn clean_fit() -> FitResult {
    // `minimal_fit_result` has converged = true, a 3×3 identity covariance
    // (condition number 5.0 recorded), no warnings — and, so the init-stall
    // gate has something to compare, estimates that have moved off their inits.
    let mut r = minimal_fit_result();
    r.theta_init = r.theta.iter().map(|t| t * 0.5).collect();
    r
}

fn boundary_warning(with_details: bool) -> WarningEntry {
    WarningEntry {
        severity: WarningSeverity::Warning,
        category: WarningCode::BoundaryEstimate,
        message: "Parameter estimate(s) pinned to an optimizer bound: TVKA (50.0000 at upper bound)."
            .into(),
        source_method: None,
        details: with_details.then(|| {
            serde_json::json!({
                "parameters": [{"parameter": "TVKA", "estimate": 50.0, "bound": 50.0, "side": "upper"}]
            })
        }),
    }
}

#[test]
fn default_strictness_passes_a_clean_fit_with_no_skips() {
    let v = check_strictness(&clean_fit(), &Strictness::default());
    assert!(v.passed, "{v:?}");
    assert!(v.failures.is_empty());
    assert!(v.skipped.is_empty(), "{v:?}");
}

#[test]
fn strictness_none_passes_everything() {
    let mut r = clean_fit();
    r.converged = false;
    r.covariance_matrix = None;
    r.cov_condition_number = Some(f64::INFINITY);
    r.warnings_structured.push(boundary_warning(true));
    r.theta_init = r.theta.clone();
    let v = check_strictness(&r, &Strictness::none());
    assert!(v.passed);
    assert!(v.failures.is_empty() && v.skipped.is_empty());
}

#[test]
fn require_converged_fails_an_unconverged_fit() {
    let mut r = clean_fit();
    r.converged = false;
    let s = Strictness { require_converged: true, ..Strictness::none() };
    let v = check_strictness(&r, &s);
    assert!(!v.passed);
    assert_eq!(v.failures.len(), 1);
    assert!(v.failures[0].contains("did not converge"), "{v:?}");
    r.converged = true;
    assert!(check_strictness(&r, &s).passed);
}

#[test]
fn require_covariance_names_each_non_computed_status() {
    let s = Strictness { require_covariance: true, ..Strictness::none() };
    let mut r = clean_fit();
    assert!(check_strictness(&r, &s).passed);

    r.covariance_status = CovarianceStatus::NotRequested;
    let v = check_strictness(&r, &s);
    assert!(!v.passed);
    assert!(v.failures[0].contains("not requested"), "{v:?}");

    r.covariance_status = CovarianceStatus::Failed;
    assert!(check_strictness(&r, &s).failures[0].contains("failed"));

    // A SIR fallback delivered the uncertainty the user configured it for:
    // accepted, and with no matrix stored the threshold gates would skip.
    r.covariance_status = CovarianceStatus::SirFallback;
    r.covariance_matrix = None;
    r.sir_ess = Some(120.0);
    let v = check_strictness(&r, &s);
    assert!(v.passed, "{v:?}");
    r.covariance_matrix = Some(DMatrix::<f64>::identity(3, 3));
    r.sir_ess = None;

    r.covariance_status = CovarianceStatus::Computed;
    r.covariance_matrix = None;
    assert!(check_strictness(&r, &s).failures[0].contains("no matrix"));
}

/// SIR returns `Ok` with a single finite importance weight (`sir.rs`), so a
/// fallback whose weights collapsed onto one draw reports `SirFallback` with
/// zero-width intervals. `require_covariance` reads the ESS it recorded.
#[test]
fn require_covariance_rejects_a_collapsed_sir_fallback() {
    let s = Strictness { require_covariance: true, ..Strictness::none() };
    let mut r = clean_fit();
    r.covariance_status = CovarianceStatus::SirFallback;
    r.covariance_matrix = None;
    r.cov_condition_number = None;

    r.sir_ess = Some(1.0); // one effective draw: every CI is (x, x)
    let v = check_strictness(&r, &s);
    assert!(!v.passed);
    assert!(
        v.failures[0].starts_with("SIR fallback collapsed") && v.failures[0].contains("1.00"),
        "{v:?}"
    );
    r.sir_ess = Some(f64::NAN);
    assert!(!check_strictness(&r, &s).passed);
    r.sir_ess = None;
    let v = check_strictness(&r, &s);
    assert!(!v.passed);
    assert!(v.failures[0].contains("no effective sample size"), "{v:?}");

    // At the floor it is accepted; the matrix-based gates then skip.
    r.sir_ess = Some(MIN_SIR_FALLBACK_ESS);
    let v = check_strictness(
        &r,
        &Strictness {
            require_covariance: true,
            max_condition_number: Some(1000.0),
            ..Strictness::none()
        },
    );
    assert!(v.passed, "{v:?}");
    assert_eq!(v.skipped.len(), 1);
}

#[test]
fn max_condition_number_fails_above_threshold_and_skips_without_one() {
    let s = Strictness { max_condition_number: Some(1000.0), ..Strictness::none() };
    let mut r = clean_fit();
    r.cov_condition_number = Some(999.0);
    assert!(check_strictness(&r, &s).passed);

    r.cov_condition_number = Some(1.4e6);
    let v = check_strictness(&r, &s);
    assert!(!v.passed);
    assert!(v.failures[0].starts_with("condition number 1.4000e6"), "{v:?}");

    // Singular correlation matrix → +∞, which exceeds any finite threshold.
    r.cov_condition_number = Some(f64::INFINITY);
    assert!(!check_strictness(&r, &s).passed);

    r.cov_condition_number = Some(f64::NAN);
    assert!(check_strictness(&r, &s).failures[0].contains("NaN"));

    r.cov_condition_number = None;
    let v = check_strictness(&r, &s);
    assert!(v.passed, "an untestable gate is skipped, not failed");
    assert_eq!(v.skipped.len(), 1);
    assert!(v.skipped[0].starts_with("condition number"), "{v:?}");
}

/// 3×3 covariance whose (0,1) correlation is exactly `r01`, the rest 0.
fn cov_with_corr(r01: f64) -> DMatrix<f64> {
    // var = 4, 9, 1 → sd = 2, 3, 1 → cov01 = r·6
    DMatrix::from_row_slice(3, 3, &[4.0, r01 * 6.0, 0.0, r01 * 6.0, 9.0, 0.0, 0.0, 0.0, 1.0])
}

#[test]
fn max_abs_correlation_reads_the_whole_matrix() {
    let mut r = clean_fit();
    r.covariance_matrix = Some(cov_with_corr(-0.97));
    assert!((max_abs_correlation(&r).unwrap() - 0.97).abs() < 1e-12);

    // A coordinate with zero variance (a FIXed parameter's row) is skipped.
    let mut m = cov_with_corr(0.5);
    m[(1, 1)] = 0.0;
    m[(0, 1)] = 0.0;
    m[(1, 0)] = 0.0;
    r.covariance_matrix = Some(m);
    assert_eq!(max_abs_correlation(&r), Some(0.0));

    r.covariance_matrix = Some(DMatrix::from_element(1, 1, 2.0));
    assert_eq!(max_abs_correlation(&r), None);
    r.covariance_matrix = None;
    assert_eq!(max_abs_correlation(&r), None);
}

#[test]
fn max_correlation_fails_above_threshold_naming_the_pair() {
    let s = Strictness { max_correlation: Some(0.95), ..Strictness::none() };
    let mut r = clean_fit();
    r.covariance_matrix = Some(cov_with_corr(0.94));
    assert!(check_strictness(&r, &s).passed);

    r.covariance_matrix = Some(cov_with_corr(-0.96));
    let v = check_strictness(&r, &s);
    assert!(!v.passed);
    assert!(v.failures[0].contains("0.9600") && v.failures[0].contains("(CL and V)"), "{v:?}");

    r.covariance_matrix = None;
    let v = check_strictness(&r, &s);
    assert!(v.passed);
    assert!(v.skipped[0].starts_with("parameter correlation"), "{v:?}");
}

/// The covariance matrix is the full packed n×n — θ, then Ω, then σ — so a pair
/// past the θ block is named by its coordinate, not by `theta_names[k]` (which
/// does not exist) or a bare index. The correlation is read on the natural scale,
/// so the name is the natural one (#3241); a result that does not record its layout
/// keeps the packed name, the only one it can give without guessing.
#[test]
fn max_correlation_names_an_omega_coordinate_by_its_natural_name() {
    let s = Strictness { max_correlation: Some(0.95), ..Strictness::none() };
    let mut r = clean_fit();
    assert_eq!(r.omega_is_diagonal, Some(true));
    // 3 θ + 2 diagonal Ω + 1 σ = 6 packed coordinates; (0, 3) is CL ~ Ω_CL.
    let mut cov = DMatrix::<f64>::identity(6, 6);
    cov[(0, 3)] = 0.97;
    cov[(3, 0)] = 0.97;
    r.covariance_matrix = Some(cov);
    let v = check_strictness(&r, &s);
    assert!(!v.passed);
    assert!(v.failures[0].ends_with("(CL and eta_CL)"), "{v:?}");

    r.omega_is_diagonal = None;
    let v = check_strictness(&r, &s);
    assert!(v.failures[0].ends_with("(CL and log_chol_eta_CL)"), "{v:?}");
    assert!(!v.failures[0].contains("packed coordinate"), "{v:?}");
}

/// A `block_omega` fit whose covariance matrix is on the packed (Cholesky)
/// scale: `L₂₁` and `ln L₂₂` correlate at 0.99 there, but the natural
/// `ω₂₁`/`ω₂₂` they map onto — what pyDarwin and Pharmpy read off a NONMEM
/// `.cor` — barely correlate. Chosen so the two readings straddle the 0.95
/// gate, and the straddle itself is asserted so the fixture cannot silently
/// become a tautology.
fn block_omega_fit() -> FitResult {
    let mut r = clean_fit();
    // L = [[0.3, 0], [-0.04, 0.2]] → Ω = L Lᵀ.
    r.omega = DMatrix::from_row_slice(2, 2, &[0.09, -0.012, -0.012, 0.0416]);
    r.omega_is_diagonal = Some(false);
    r.omega_init = r.omega.clone() * 0.5;
    // 3 θ + 3 Cholesky + 1 σ; packed variances 0.01, one 0.99 correlation
    // between packed coordinates 4 (L₂₁) and 5 (ln L₂₂).
    let mut cov = DMatrix::<f64>::identity(7, 7) * 0.01;
    cov[(4, 5)] = 0.99 * 0.01;
    cov[(5, 4)] = 0.99 * 0.01;
    r.covariance_matrix = Some(cov);
    r
}

fn max_abs_corr_of(cov: &DMatrix<f64>) -> f64 {
    let n = cov.nrows();
    let mut worst = 0.0f64;
    for a in 0..n {
        for b in (a + 1)..n {
            let r = (cov[(a, b)] / (cov[(a, a)].sqrt() * cov[(b, b)].sqrt())).abs();
            assert!(r.is_finite());
            worst = worst.max(r);
        }
    }
    worst
}

#[test]
fn max_correlation_reads_block_omega_on_the_natural_scale() {
    let r = block_omega_fit();
    let packed = max_abs_corr_of(r.covariance_matrix.as_ref().unwrap());
    let natural = natural_scale_covariance(&r).unwrap();
    let natural_r = max_abs_corr_of(&natural);
    // The straddle: the packed reading fails the gate, the natural one passes.
    assert!(packed > 0.95, "packed |r| = {packed}");
    assert!(natural_r < 0.95, "natural |r| = {natural_r}");
    assert!((max_abs_correlation(&r).unwrap() - natural_r).abs() < 1e-12);

    let s = Strictness { max_correlation: Some(0.95), ..Strictness::none() };
    assert!(check_strictness(&r, &s).passed);

    // The transform is the delta method with the same Jacobian `se_omega`
    // uses: the natural variance of ω₁₁ = L₁₁² from x = ln L₁₁ is (2·ω₁₁)²·var(x).
    let want = (2.0 * 0.09_f64).powi(2) * 0.01;
    assert!((natural[(3, 3)] - want).abs() < 1e-12, "{}", natural[(3, 3)]);
}

/// The layout is read from the result, never inferred from the matrix size:
/// the packed vector also carries `block_sigma` ρ (and mixture-override)
/// coordinates after κ, so "coordinates left after θ and σ" is not the Ω
/// count. Two diagonal η plus one free ρ leaves three — a guess would embed a
/// 3×3 Cholesky Jacobian over the two Ω coordinates and the ρ.
#[test]
fn natural_scale_covariance_is_not_fooled_by_trailing_rho_coordinates() {
    let mut r = clean_fit();
    r.omega_is_diagonal = Some(true);
    // 3 θ + 2 diagonal Ω + 1 σ + 1 ρ = 7, with a strong correlation between
    // the second Ω coordinate and the ρ.
    let mut cov = DMatrix::<f64>::identity(7, 7) * 0.01;
    cov[(4, 6)] = 0.99 * 0.01;
    cov[(6, 4)] = 0.99 * 0.01;
    r.covariance_matrix = Some(cov.clone());
    assert_eq!(natural_scale_covariance(&r).unwrap(), cov);
    assert!((max_abs_correlation(&r).unwrap() - 0.99).abs() < 1e-12);
    // Without the recorded layout the matrix is also left as stored — an old
    // bundle is never transformed on a guess.
    r.omega_is_diagonal = None;
    assert_eq!(natural_scale_covariance(&r).unwrap(), cov);
}

/// Diagonal Ω with a same-size block κ: the size-based guess (Ω assumed to be
/// the block) would transform the Ω coordinates and leave κ on the Cholesky
/// scale. With the layout recorded, the κ segment — after θ, Ω and σ — is the
/// one transformed, with the same straddle as the block-Ω fixture.
#[test]
fn natural_scale_covariance_transforms_a_block_kappa_beside_a_diagonal_omega() {
    let mut r = clean_fit();
    r.omega_is_diagonal = Some(true);
    r.kappa_names = vec!["KAPPA_CL".into(), "KAPPA_V".into()];
    r.kappa_fixed = vec![false, false];
    r.omega_iov = Some(DMatrix::from_row_slice(2, 2, &[0.09, -0.012, -0.012, 0.0416]));
    r.kappa_is_diagonal = Some(false);
    // 3 θ + 2 Ω + 1 σ + 3 κ Cholesky = 9; κ coordinates 6, 7, 8.
    let mut cov = DMatrix::<f64>::identity(9, 9) * 0.01;
    cov[(7, 8)] = 0.99 * 0.01;
    cov[(8, 7)] = 0.99 * 0.01;
    r.covariance_matrix = Some(cov.clone());
    let natural = natural_scale_covariance(&r).unwrap();
    // θ / Ω / σ untouched …
    assert_eq!(natural.view((0, 0), (6, 6)), cov.view((0, 0), (6, 6)));
    // … κ transformed: the straddle from the block-Ω fixture, on κ.
    let packed = max_abs_corr_of(&cov);
    let natural_r = max_abs_corr_of(&natural);
    assert!(packed > 0.95 && natural_r < 0.95, "{packed} vs {natural_r}");
    let want = (2.0 * 0.09_f64).powi(2) * 0.01;
    assert!((natural[(6, 6)] - want).abs() < 1e-12);
    let s = Strictness { max_correlation: Some(0.95), ..Strictness::none() };
    // Unrecorded κ layout with a non-zero κ off-diagonal: the block cannot be put on the
    // natural scale, so the gate is skipped, not failed on the packed 0.99 (#3605).
    r.covariance_matrix = Some(cov);
    r.kappa_is_diagonal = None;
    assert!(natural_scale_covariance(&r).is_none());
    let v = check_strictness(&r, &s);
    assert!(v.passed && v.failures.is_empty(), "{v:?}");
    assert!(v.skipped[0].contains("does not record the block layout"), "{v:?}");
    // Unrecorded layout but every κ off-diagonal exactly zero: the stored matrix is the
    // natural one, so its 0.99 fails the gate, named by the κ packed name.
    r.omega_iov = Some(DMatrix::from_row_slice(2, 2, &[0.09, 0.0, 0.0, 0.0416]));
    let v = check_strictness(&r, &s);
    assert!(!v.passed && v.failures[0].contains("KAPPA_V"), "{v:?}");
}

/// `cov2cor` of a matrix, without the held / clip rules of `parameter_correlation`.
fn raw_corr(cov: &DMatrix<f64>) -> DMatrix<f64> {
    DMatrix::from_fn(cov.nrows(), cov.ncols(), |a, b| {
        cov[(a, b)] / (cov[(a, a)].sqrt() * cov[(b, b)].sqrt())
    })
}

/// Largest |r| over the finite off-diagonals of a correlation matrix.
fn max_finite_offdiag(corr: &DMatrix<f64>) -> f64 {
    let mut worst = 0.0f64;
    for a in 0..corr.nrows() {
        for b in (a + 1)..corr.ncols() {
            let r = corr[(a, b)].abs();
            if r.is_finite() {
                worst = worst.max(r); // nan-ok: NaN marks a held row; skipping it is the definition
            }
        }
    }
    worst
}

/// T1 (#3605): `parameter_correlation` is the correlation of the natural-scale matrix,
/// not of the stored packed one. Mutation: read `covariance_matrix` → the (4, 5) entry
/// becomes the packed 0.99.
#[test]
fn parameter_correlation_reads_block_omega_on_the_natural_scale() {
    let r = block_omega_fit();
    let packed = raw_corr(r.covariance_matrix.as_ref().unwrap());
    let natural = raw_corr(&natural_scale_covariance(&r).unwrap());
    let corr = parameter_correlation(&r).unwrap();
    // The straddle the fixture exists for, on the pair it moves.
    assert!(packed[(4, 5)] > 0.95 && natural[(4, 5)].abs() < 0.95, "{packed} vs {natural}");
    for a in 0..7 {
        for b in 0..7 {
            let want = if a == b { 1.0 } else { natural[(a, b)] };
            assert!((corr[(a, b)] - want).abs() < 1e-12, "({a},{b}): {} vs {want}", corr[(a, b)]);
        }
    }
}

/// M6 of the #3605 plan: a 2×2 block with `L₁₁ = 0.3`, `L₂₁ = −0.04` and `ln L₂₂` held on
/// the guard (`L₂₂ = e⁻⁶`, its packed row zero), packed variance 0.01 for `ln L₁₁` and
/// `L₂₁` with correlation 0.3 between them. The transform gives the held `ω₂₂` a positive
/// variance through `L₂₁`, so its natural correlation with `ω₂₁` is −0.999255 (closed
/// form, `~/ferx-probes/3605/held_l22.py`) — an artifact of the hold.
fn held_l22_fit() -> FitResult {
    let mut r = clean_fit();
    let l = DMatrix::from_row_slice(2, 2, &[0.3, 0.0, -0.04, (-6.0_f64).exp()]);
    r.omega = &l * l.transpose();
    r.omega_is_diagonal = Some(false);
    r.omega_init = r.omega.clone() * 0.5;
    // 3 θ + (ln L₁₁, L₂₁, ln L₂₂) + 1 σ = 7.
    let mut cov = DMatrix::<f64>::identity(7, 7) * 0.01;
    cov[(3, 4)] = 0.3 * 0.01;
    cov[(4, 3)] = 0.3 * 0.01;
    cov[(5, 5)] = 0.0;
    r.covariance_matrix = Some(cov);
    r.cov_fixed = vec![false, false, false, false, false, true, false];
    r
}

/// The plan's straddle for `held_l22_fit`, asserted so the fixture cannot drift into a
/// tautology: the held `ω₂₂` has a positive natural variance and a near-±1 correlation.
fn assert_held_l22_straddle(r: &FitResult) {
    let natural = natural_scale_covariance(r).unwrap();
    assert!(natural[(5, 5)] > 0.0 && natural[(5, 5)].is_finite(), "{}", natural[(5, 5)]);
    let r45 = raw_corr(&natural)[(4, 5)];
    assert!((r45 - -0.999255).abs() < 1e-6, "r(ω21, ω22) = {r45}");
}

/// T2 (#3605): a coordinate the step held is NaN, even where the transform gives it a
/// positive variance, and `max_abs_correlation` drops from ≈0.999 to the largest unheld
/// value. Mutation: replace the held rule by `diag > 0` → row 5 finite, max ≈ 0.999.
#[test]
fn parameter_correlation_drops_a_held_block_diagonal() {
    let r = held_l22_fit();
    assert_held_l22_straddle(&r);
    let corr = parameter_correlation(&r).unwrap();
    for k in 0..7 {
        assert!(corr[(5, k)].is_nan() && corr[(k, 5)].is_nan(), "row 5: {corr}");
    }
    let mut unheld = raw_corr(&natural_scale_covariance(&r).unwrap());
    assert!(unheld.iter().all(|x| x.is_finite()), "natural oracle: {unheld}");
    unheld.row_mut(5).fill(f64::NAN);
    unheld.column_mut(5).fill(f64::NAN);
    let want = max_finite_offdiag(&unheld);
    let got = max_abs_correlation(&r).unwrap();
    assert!(got < 0.9, "max |r| = {got}");
    assert!((got - want).abs() < 1e-12, "{got} vs {want}");
}

/// T3 (#3605): without a matching `cov_fixed` (an older bundle, a hand-built result) the
/// held coordinate is read off its zero packed variance (`step_held`). Mutation: drop that fallback →
/// row 5 finite again.
#[test]
fn parameter_correlation_reads_a_zero_packed_row_as_held_without_cov_fixed() {
    let mut r = held_l22_fit();
    // Empty, too short to reach row 5, and too long (r1 #2: `get(5)` succeeds there, so only
    // the length guard sends it to the fallback). Mutation: drop the guard → the long mask
    // reads row 5 as free.
    for mask in [vec![], vec![false; 3], vec![false; 8]] {
        r.cov_fixed = mask;
        assert_held_l22_straddle(&r);
        let corr = parameter_correlation(&r).unwrap();
        assert!(corr[(5, 5)].is_nan() && corr[(4, 5)].is_nan(), "{corr}");
        assert!(max_abs_correlation(&r).unwrap() < 0.9);
    }
}

/// T4 (#3605): an unrecorded layout is read as stored only where that is exact (every
/// off-diagonal zero); with a non-zero off-diagonal, or a block whose Cholesky fails,
/// there is no natural scale and the answer is `None`, never the packed reading.
/// Mutations: return the stored matrix on `None` → first block reds; always `None` on
/// an unrecorded layout → second block reds; skip a failed Cholesky → third reds.
#[test]
fn natural_scale_covariance_is_none_where_a_block_cannot_be_transformed() {
    let mut r = block_omega_fit();
    r.omega_is_diagonal = None;
    assert!(natural_scale_covariance(&r).is_none());
    assert!(parameter_correlation(&r).is_none());
    assert!(max_abs_correlation(&r).is_none());

    r.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.0, 0.0, 0.0416]);
    let stored = r.covariance_matrix.clone().unwrap();
    assert_eq!(natural_scale_covariance(&r).unwrap(), stored);
    assert_eq!(parameter_correlation(&r).unwrap()[(4, 5)], raw_corr(&stored)[(4, 5)]);

    let mut r = block_omega_fit();
    r.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.3, 0.3, 0.0416]); // not PD
    assert!(r.omega.clone().cholesky().is_none());
    assert!(natural_scale_covariance(&r).is_none());
    assert!(max_abs_correlation(&r).is_none());

    // A block κ behind an Ω of unrecorded layout: Ω needs no transform (diagonal values),
    // but κ's offset depends on Ω's packed length, which is unknown (r1 #1). Mutation:
    // `omega_is_diagonal.unwrap_or(true)` → transformed on a guess.
    let mut r = clean_fit();
    r.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.0, 0.0, 0.0416]);
    r.kappa_names = vec!["KAPPA_CL".into(), "KAPPA_V".into()];
    r.kappa_fixed = vec![false, false];
    r.omega_iov = Some(DMatrix::from_row_slice(2, 2, &[0.09, -0.012, -0.012, 0.0416]));
    r.kappa_is_diagonal = Some(false);
    r.covariance_matrix = Some(DMatrix::<f64>::identity(9, 9) * 0.01);
    r.omega_is_diagonal = Some(true);
    assert!(natural_scale_covariance(&r).is_some(), "the twin with Ω's layout recorded");
    r.omega_is_diagonal = None;
    assert!(natural_scale_covariance(&r).is_none());

    // A block that straddles the end of the matrix cannot be transformed; one entirely
    // past it is not in the matrix, which is then exact as stored (r1 #5). Mutations:
    // always skip the block → the first reds; always `None` → the second reds.
    let mut r = block_omega_fit();
    let full = r.covariance_matrix.clone().unwrap();
    r.covariance_matrix = Some(full.view((0, 0), (5, 5)).into_owned()); // 3 θ + 2 of 3 L
    assert!(natural_scale_covariance(&r).is_none());
    let theta_only = full.view((0, 0), (3, 3)).into_owned();
    r.covariance_matrix = Some(theta_only.clone());
    assert_eq!(natural_scale_covariance(&r).unwrap(), theta_only);
}

/// T5 (#3605): a non-positive natural variance is a NaN row, an off-diagonal past ±1 by
/// rounding is clipped, and a usable diagonal is exactly 1.0. Mutations: drop the `> 0`
/// test → the (2, 2) entry is 1.0; drop the clip → (0, 1) exceeds 1; compute the diagonal
/// → (1, 1) for variance 2 is 0.9999999999999998.
#[test]
fn parameter_correlation_clips_and_marks_unusable_rows() {
    let mut r = clean_fit();
    let mut cov = DMatrix::from_row_slice(3, 3, &[4.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, -0.01]);
    let over = 2.0 * 2.0_f64.sqrt() * (1.0 + 4e-15);
    cov[(0, 1)] = over;
    cov[(1, 0)] = over;
    assert!(raw_corr(&cov)[(0, 1)] > 1.0, "the clip straddle");
    assert!(2.0 / (2.0_f64.sqrt() * 2.0_f64.sqrt()) != 1.0, "the diagonal straddle");
    r.covariance_matrix = Some(cov);
    let corr = parameter_correlation(&r).unwrap();
    assert_eq!(corr[(0, 1)], 1.0);
    assert_eq!(corr[(1, 0)], 1.0);
    assert_eq!(corr[(0, 0)], 1.0);
    assert_eq!(corr[(1, 1)], 1.0);
    for k in 0..3 {
        assert!(corr[(2, k)].is_nan() && corr[(k, 2)].is_nan(), "{corr}");
    }
}

/// T6 (#3605): `max_abs_correlation` is the largest finite off-diagonal of
/// `parameter_correlation`, one reading for the gate and the matrix. Mutation: any second
/// loop that disagrees (e.g. ignores the held rule) reds on the held fixture.
#[test]
fn max_abs_correlation_is_the_largest_entry_of_parameter_correlation() {
    let mut plain = clean_fit();
    plain.covariance_matrix = Some(cov_with_corr(-0.97));
    for r in [block_omega_fit(), held_l22_fit(), plain] {
        let want = max_finite_offdiag(&parameter_correlation(&r).unwrap());
        assert_eq!(max_abs_correlation(&r), Some(want));
    }
}

/// T8 (#3605): each skip cause gets a sentence that is true of it and only of it.
/// Mutations: delete either clause of the layout sentence, or route a cause to another
/// cause's sentence → the matching block reds.
#[test]
fn max_correlation_skip_names_its_cause() {
    let s = Strictness { max_correlation: Some(0.95), ..Strictness::none() };
    let skip = |r: &FitResult| {
        let v = check_strictness(r, &s);
        assert!(v.passed && v.failures.is_empty(), "{v:?}");
        v.skipped[0].clone()
    };

    let mut r = clean_fit();
    r.covariance_matrix = None;
    let m = skip(&r);
    assert!(m.starts_with("parameter correlation"), "{m}");
    assert!(m.contains("no covariance matrix (covariance step not run or failed)"), "{m}");
    assert!(!m.contains("layout") && !m.contains("positive variance"), "{m}");

    r.covariance_matrix = Some(DMatrix::from_element(1, 1, 2.0));
    let m = skip(&r);
    assert!(m.contains("fewer than two estimated parameters with a positive variance"), "{m}");
    assert!(!m.contains("no covariance matrix") && !m.contains("layout"), "{m}");

    let mut r = block_omega_fit();
    r.omega_is_diagonal = None;
    let layout = skip(&r);
    assert!(layout.contains("cannot be put on the natural scale"), "{layout}");
    assert!(layout.contains("does not record the block layout"), "{layout}");
    assert!(!layout.contains("no covariance matrix"), "{layout}");

    let mut r = block_omega_fit();
    r.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.3, 0.3, 0.0416]);
    let m = skip(&r);
    assert_eq!(m, layout);
    assert!(m.contains("the block is not positive definite"), "{m}");

    // A block that straddles the end of the matrix (r2 follow-up).
    let mut r = block_omega_fit();
    let full = r.covariance_matrix.clone().unwrap();
    r.covariance_matrix = Some(full.view((0, 0), (5, 5)).into_owned());
    let m = skip(&r);
    assert_eq!(m, layout);
    assert!(m.contains("or it does not fit the covariance matrix"), "{m}");
}

#[test]
fn natural_scale_covariance_is_the_stored_matrix_without_a_block_omega() {
    // Diagonal Ω: every coordinate is a monotone function of one packed
    // coordinate, so nothing is transformed and correlations are unchanged.
    let mut r = clean_fit();
    r.omega_is_diagonal = Some(true);
    let mut cov = DMatrix::<f64>::identity(6, 6) * 0.02;
    cov[(0, 3)] = 0.01;
    cov[(3, 0)] = 0.01;
    cov[(4, 5)] = -0.015;
    cov[(5, 4)] = -0.015;
    r.covariance_matrix = Some(cov.clone());
    assert_eq!(natural_scale_covariance(&r).unwrap(), cov);
    r.covariance_matrix = None;
    assert!(natural_scale_covariance(&r).is_none());
}

#[test]
fn reject_on_boundary_is_the_bootstrap_predicate() {
    let s = Strictness { reject_on_boundary: true, ..Strictness::none() };
    let mut r = clean_fit();
    assert!(!estimate_near_boundary(&r));
    assert!(check_strictness(&r, &s).passed);

    r.warnings_structured.push(boundary_warning(true));
    assert!(estimate_near_boundary(&r));
    let v = check_strictness(&r, &s);
    assert!(!v.passed);
    assert_eq!(v.failures[0], "estimate pinned to a declared bound: TVKA");

    // Without the structured payload (string-classified warning) the message
    // itself is the reason.
    r.warnings_structured = vec![boundary_warning(false)];
    let v = check_strictness(&r, &s);
    assert!(v.failures[0].contains("TVKA (50.0000 at upper bound)"), "{v:?}");

    // A runaway-guard hit is not a boundary estimate; `converged` covers it.
    r.warnings_structured = vec![WarningEntry {
        category: WarningCode::ParameterAtRunawayGuard,
        ..boundary_warning(false)
    }];
    assert!(!estimate_near_boundary(&r));
}

#[test]
fn stalled_at_init_reads_free_theta_omega_sigma_displacement() {
    let mut r = minimal_fit_result();
    // Everything on its initial value → stalled.
    r.theta_init = r.theta.clone();
    r.omega_init = r.omega.clone();
    r.sigma_init = r.sigma.clone();
    assert_eq!(stalled_at_init(&r), Some(true));

    // #751's own measurement: 1.4e-4 relative on one theta is still a stall.
    r.theta[0] = r.theta_init[0] * (1.0 + 1.4e-4);
    assert_eq!(stalled_at_init(&r), Some(true));

    // A 2% move on a single free coordinate is enough to have left init.
    r.theta[0] = r.theta_init[0] * 1.02;
    assert_eq!(stalled_at_init(&r), Some(false));
    r.theta[0] = r.theta_init[0];
    r.omega[(1, 1)] = r.omega_init[(1, 1)] * 1.02;
    assert_eq!(stalled_at_init(&r), Some(false));
    r.omega[(1, 1)] = r.omega_init[(1, 1)];
    r.sigma[0] = r.sigma_init[0] * 0.98;
    assert_eq!(stalled_at_init(&r), Some(false));
    r.sigma[0] = r.sigma_init[0];

    // A FIXed coordinate that "moved" does not count.
    r.theta_fixed[1] = true;
    r.theta[1] = r.theta_init[1] * 2.0;
    assert_eq!(stalled_at_init(&r), Some(true));
    r.omega_fixed[0] = true;
    r.omega[(0, 0)] = r.omega_init[(0, 0)] * 2.0;
    assert_eq!(stalled_at_init(&r), Some(true));
}

#[test]
fn stalled_at_init_uses_an_absolute_tolerance_for_a_zero_init() {
    let mut r = minimal_fit_result();
    r.theta_init = r.theta.clone();
    r.omega_init = r.omega.clone();
    r.sigma_init = r.sigma.clone();
    // An identity-packed theta (covariate exponent) initialised at exactly 0.
    r.theta_init[2] = 0.0;
    r.theta[2] = 0.005;
    assert_eq!(stalled_at_init(&r), Some(true));
    r.theta[2] = 0.02;
    assert_eq!(stalled_at_init(&r), Some(false));
}

/// Nothing free cannot stall. Every loop skipping on `is_fixed` used to fall
/// through to `Some(true)`, so an all-FIX evaluation run was rejected as
/// "no free parameter moved".
#[test]
fn stalled_at_init_reports_a_fully_fixed_fit_as_not_stalled() {
    let mut r = minimal_fit_result();
    r.theta_init = r.theta.clone();
    r.omega_init = r.omega.clone();
    r.sigma_init = r.sigma.clone();
    r.theta_fixed = vec![true; 3];
    r.omega_fixed = vec![true; 2];
    r.sigma_fixed = vec![true];
    r.n_parameters = 0;
    assert_eq!(stalled_at_init(&r), Some(false));
    // The optimizer's own test reads "did not move" on an empty vector; the
    // free-parameter check comes first.
    r.left_init = Some(false);
    assert_eq!(stalled_at_init(&r), Some(false));
    let v = check_strictness(&r, &Strictness::default());
    assert!(v.passed, "{v:?}");
}

/// The θ/Ω/σ masks are not the whole packed vector: a model can fix all of
/// them and still estimate a κ, a mixture override or a `block_sigma`
/// correlation. The no-free shortcut must read `n_parameters`, and with no
/// initials for those segments the optimizer's verdict is the only reading.
#[test]
fn stalled_at_init_with_free_parameters_outside_the_base_masks_defers_to_the_optimizer() {
    let mut r = minimal_fit_result();
    r.theta_init = r.theta.clone();
    r.omega_init = r.omega.clone();
    r.sigma_init = r.sigma.clone();
    r.theta_fixed = vec![true; 3];
    r.omega_fixed = vec![true; 2];
    r.sigma_fixed = vec![true];
    r.n_parameters = 1; // one free κ
    r.left_init = Some(false);
    assert_eq!(stalled_at_init(&r), Some(true));
    let v = check_strictness(&r, &Strictness::default());
    assert!(!v.passed, "{v:?}");
    r.left_init = Some(true);
    assert_eq!(stalled_at_init(&r), Some(false));
    // No verdict recorded and nothing comparable: skipped, not passed.
    r.left_init = None;
    assert_eq!(stalled_at_init(&r), None);
    let v = check_strictness(&r, &Strictness::default());
    assert!(v.passed && v.skipped.len() == 1, "{v:?}");
}

/// #2506: a fit the optimizer says did not move, but whose start it verified to be
/// an optimum (a restart from a perturbation converged back), is a warm start and
/// not a stall — it passes the default strictness. Without the verification the
/// displacement verdict stands, and the verification is read only for a fit that
/// carries the optimizer's own escape verdict.
#[test]
fn stalled_at_init_clears_a_start_the_optimizer_verified() {
    let mut r = minimal_fit_result();
    r.theta_init = r.theta.clone();
    r.omega_init = r.omega.clone();
    r.sigma_init = r.sigma.clone();
    r.left_init = Some(false);
    r.stationary_start = true;
    assert_eq!(stalled_at_init(&r), Some(false));
    let v = check_strictness(&r, &Strictness::default());
    assert!(v.passed, "{v:?}");

    r.stationary_start = false;
    assert_eq!(stalled_at_init(&r), Some(true));
    let v = check_strictness(&r, &Strictness::default());
    assert!(!v.passed, "{v:?}");

    // No optimizer verdict: the natural-scale fallback has no verification to read,
    // so the flag alone does not clear it.
    r.left_init = None;
    r.stationary_start = true;
    assert_eq!(stalled_at_init(&r), Some(true));
}

/// The optimizer's `INIT_ESCAPE_STEP_S` test runs in its scaled packed space,
/// where a log-packed coordinate is normalised by |ln θ₀|, so its 1 % and the
/// natural-scale 1 % disagree on borderline fits (V₀ = 100 → 103: a stall to
/// the optimizer, a move on the natural scale). When the result carries the
/// optimizer's verdict, that verdict wins.
#[test]
fn stalled_at_init_prefers_the_optimizers_own_verdict() {
    let mut r = minimal_fit_result();
    r.theta_init = r.theta.clone();
    r.omega_init = r.omega.clone();
    r.sigma_init = r.sigma.clone();
    // Natural scale says "moved 3 %"; the optimizer says it never left.
    r.theta[1] = r.theta_init[1] * 1.03;
    assert_eq!(stalled_at_init(&r), Some(false));
    r.left_init = Some(false);
    assert_eq!(stalled_at_init(&r), Some(true));
    let v = check_strictness(&r, &Strictness { reject_init_stall: true, ..Strictness::none() });
    assert!(!v.passed);
    assert!(v.failures[0].starts_with("stalled at the initial estimates"), "{v:?}");

    // And the reverse: a sub-1 % natural move the optimizer counted as escape.
    r.theta[1] = r.theta_init[1] * 1.005;
    r.left_init = None;
    assert_eq!(stalled_at_init(&r), Some(true));
    r.left_init = Some(true);
    assert_eq!(stalled_at_init(&r), Some(false));

    // Missing initials still yield `None`, whatever the optimizer recorded.
    r.theta_init.clear();
    assert_eq!(stalled_at_init(&r), None);
}

#[test]
fn stalled_at_init_is_none_without_comparable_initials() {
    let mut r = minimal_fit_result();
    r.theta_init.clear();
    assert_eq!(stalled_at_init(&r), None);

    let mut r = minimal_fit_result();
    r.theta_init = r.theta.clone();
    r.sigma_init = r.sigma.clone();
    r.omega_init = DMatrix::zeros(1, 1);
    assert_eq!(stalled_at_init(&r), None);
}

#[test]
fn reject_init_stall_names_the_751_signature() {
    let s = Strictness { reject_init_stall: true, ..Strictness::none() };
    // A candidate that never left its initial estimates.
    let mut r = minimal_fit_result();
    r.converged = true; // #751 before the fix: reported converged at init
    r.theta_init = r.theta.clone();
    r.omega_init = r.omega.clone();
    r.sigma_init = r.sigma.clone();
    let v = check_strictness(&r, &s);
    assert!(!v.passed);
    assert_eq!(v.failures.len(), 1);
    assert!(
        v.failures[0].starts_with("stalled at the initial estimates")
            && v.failures[0].contains("#751"),
        "{v:?}"
    );

    r.theta[0] *= 1.5;
    assert!(check_strictness(&r, &s).passed);

    r.theta_init.clear();
    let v = check_strictness(&r, &s);
    assert!(v.passed);
    assert!(v.skipped[0].starts_with("init stall"), "{v:?}");
}

#[test]
fn verdict_lists_every_failed_gate_in_field_order() {
    let mut r = minimal_fit_result();
    r.converged = false;
    r.covariance_status = CovarianceStatus::Failed;
    r.covariance_matrix = Some(cov_with_corr(0.99));
    r.cov_condition_number = Some(5e4);
    r.se_theta = Some(vec![0.01, 100.0, 0.005]); // V: 5000 %
    r.warnings_structured.push(boundary_warning(true));
    r.theta_init = r.theta.clone();
    r.omega_init = r.omega.clone();
    r.sigma_init = r.sigma.clone();
    let s = Strictness { require_covariance: true, ..Strictness::default() };
    let v = check_strictness(&r, &s);
    assert!(!v.passed);
    let heads: Vec<&str> =
        v.failures.iter().map(|f| f.split_whitespace().next().unwrap()).collect();
    assert_eq!(
        heads,
        ["did", "covariance", "condition", "parameter", "relative", "estimate", "stalled"],
        "{v:?}"
    );
    assert!(v.skipped.is_empty());
}

#[test]
fn strictness_serde_fills_missing_keys_from_default() {
    // A `.ferxsearch` `[strictness]` table lists only what it changes.
    let s: Strictness = serde_json::from_str(r#"{"require_covariance": true}"#).unwrap();
    assert!(s.require_covariance);
    assert!(s.require_converged);
    assert_eq!(s.max_condition_number, Some(1000.0));
    assert_eq!(s.max_correlation, Some(0.95));
    assert_eq!(s.max_rse_pct, Some(1000.0));
    let none: Strictness = serde_json::from_str("{}").unwrap();
    assert_eq!(none, Strictness::default());
}

/// The `covariance_regularized` entry the covariance step leaves on a fit whose Hessian
/// eigenvalue floor fired.
///
/// Built the way a real fit builds it, not by hand: the covariance step's own formatter
/// (with warfarin `run1`'s measured spectrum), behind the `[FOCEI]` prefix a chained fit adds,
/// through `classify_warning` — the function `fit()`, `run_covariance`'s rebuild and a
/// `.fitrx` reload all use to turn the stored message back into an entry. So the gate is
/// tested against the emitter, the chain prefix and the classifier together.
fn regularized_warning() -> WarningEntry {
    use crate::estimation::cov_diagnostics::{
        format_regularized_warning, CovHessianSource, CovRegularizationFacts,
    };
    let msg = format_regularized_warning(&CovRegularizationFacts {
        source: CovHessianSource::AnalyticRMatrix,
        n_clipped: 1,
        n_free: 9,
        min_eigenvalue: 2.028e-7,
        max_eigenvalue: 2.285e3,
        floor: 2.285e-7,
        variance_inflation: 1.190e3,
        declines: &[],
        ode: None,
    });
    let entry = crate::types::classify_warning(&format!("[FOCEI] {msg}"));
    assert_eq!(entry.category, WarningCode::CovarianceRegularized);
    assert_eq!(entry.source_method.as_deref(), Some("FOCEI"));
    entry
}

/// The failure reason, pinned whole: every clause of it is a claim a search report prints.
const REGULARIZED_FAILURE: &str = "covariance matrix regularized: the Hessian had a direction \
     of negative or near-zero curvature that the covariance step's eigenvalue floor replaced, \
     so the condition number, correlations and standard errors read from it describe the \
     floored matrix, not the fit (see the `covariance_regularized` warning)";

/// #1512: a collapsed peripheral compartment (V2 → 0, Q free) leaves one flat Hessian
/// direction, the eigenvalue floor replaces it, and the matrix the condition-number and
/// correlation gates read no longer shows it — warfarin's one-peripheral candidate measured
/// condition number 2.98 next to a TVQ RSE of 293519%, and passed.
///
/// The fixture is built so the straddle is explicit: its own condition number (5.0) and
/// correlations (0) pass both thresholds, so the only thing that can fail it is the
/// regularization. Both gates own the check — each alone must fail it — and a strictness
/// with neither enabled must not, since then nothing reads the floored matrix.
///
/// Mutations: dropping the check, or gating it on only one of the two thresholds, reddens
/// the matching `enabled` arm; matching any category instead of `CovarianceRegularized`
/// reddens the `other_category` arm, and matching the category without the floor message's
/// opening token reddens the `offdiag_note` arm.
#[test]
fn a_regularized_covariance_fails_the_matrix_reading_gates() {
    let mut r = clean_fit();
    let cond_only = Strictness { max_condition_number: Some(1000.0), ..Strictness::none() };
    let corr_only = Strictness { max_correlation: Some(0.95), ..Strictness::none() };
    let rse_only = Strictness { max_rse_pct: Some(1000.0), ..Strictness::none() };
    // The premise: without the warning, every numeric gate passes this matrix.
    assert!(check_strictness(&r, &cond_only).passed);
    assert!(check_strictness(&r, &corr_only).passed);
    assert!(check_strictness(&r, &rse_only).passed);
    assert!(check_strictness(&r, &Strictness::default()).passed);

    // A different covariance-step note is not a floored Hessian — including the non-finite
    // cross-partial note, which shares the `CovarianceRegularized` code but floors nothing.
    r.warnings_structured
        .push(WarningEntry { category: WarningCode::CovarianceStep, ..regularized_warning() });
    r.warnings_structured.push(WarningEntry {
        message: "Covariance step: off-diagonal FD stencil(s) non-finite for TVCL, TVV. \
                  SE for these parameter(s) may be over-optimistic."
            .into(),
        ..regularized_warning()
    });
    assert!(check_strictness(&r, &Strictness::default()).passed, "other_category / offdiag_note");

    r.warnings_structured.push(regularized_warning());
    for (label, s) in [
        ("cond_only", &cond_only),
        ("corr_only", &corr_only),
        ("rse_only", &rse_only),
        ("default", &Strictness::default()),
    ] {
        let v = check_strictness(&r, s);
        assert!(!v.passed, "{label} enabled: {v:?}");
        assert_eq!(v.failures.len(), 1, "{label}: {v:?}");
        assert_eq!(v.failures[0], REGULARIZED_FAILURE, "{label}");
    }

    // No covariance-reading gate enabled: nothing reads the floored matrix.
    let others_on = Strictness {
        max_condition_number: None,
        max_correlation: None,
        max_rse_pct: None,
        ..Strictness::default()
    };
    assert!(check_strictness(&r, &others_on).passed);
}

/// #1557: a collapsed peripheral whose covariance step did **not** floor leaves a
/// well-conditioned matrix (measured on warfarin's one-peripheral candidate: condition
/// number 12.5, max |r| 0.84) and RSEs of 64 087 % (TVQ) and 27 005 % (TVV2); before the RSE
/// gate, `Strictness::default()` passed it with `failures = []`.
///
/// The fixture keeps `clean_fit`'s condition number (5.0) and zero correlations, so only the
/// RSE gate can fail it. Straddle: V's RSE at exactly 1000 % passes (the bound is strict), at
/// the measured 27 005 % fails, under the default. Mutations: dropping the gate or the
/// default reddens the `collapsed` arm; `>=` for `>` reddens the `at_bound` arm; reading a
/// fixed θ or a θ at zero (`theta_rses_above`'s skips) reddens those arms; failing instead of
/// skipping when there are no SEs reddens the `no_se` arm.
#[test]
fn max_rse_pct_fails_an_unfloored_collapse_the_matrix_gates_pass() {
    let base = clean_fit();
    // clean_fit: V = 2.0, se 0.02 → RSE 1 %.
    assert_eq!(base.theta_names[1], "V");
    assert_eq!(base.theta[1], 2.0);
    let with_v_se = |se: f64| {
        let mut r = clean_fit();
        r.se_theta.as_mut().unwrap()[1] = se;
        r
    };
    let rse_only = Strictness { max_rse_pct: Some(1000.0), ..Strictness::none() };
    let matrix_gates = Strictness { max_rse_pct: None, ..Strictness::default() };
    assert_eq!(Strictness::default().max_rse_pct, Some(1000.0));

    // 100·20/2 = 1000 % exactly.
    let at_bound = with_v_se(20.0);
    assert!(check_strictness(&at_bound, &Strictness::default()).passed, "at_bound");

    // 27 005 %.
    let collapsed = with_v_se(540.1);
    // The premise: the matrix-reading gates pass it, as they did on the measured fit.
    assert!(check_strictness(&collapsed, &matrix_gates).passed, "premise");
    for (label, s) in [("rse_only", &rse_only), ("default", &Strictness::default())] {
        let v = check_strictness(&collapsed, s);
        assert!(!v.passed, "collapsed / {label}: {v:?}");
        assert_eq!(
            v.failures,
            vec!["relative standard error exceeds 1000.0%: V (27005.0%)".to_string()],
            "{label}"
        );
        assert!(v.skipped.is_empty(), "{label}: {v:?}");
    }

    // Free θ only, and only a θ with an RSE.
    let mut fixed = collapsed.clone();
    fixed.theta_fixed[1] = true;
    assert!(check_strictness(&fixed, &rse_only).passed, "fixed");
    let mut at_zero = collapsed.clone();
    at_zero.theta[1] = 0.0;
    assert!(check_strictness(&at_zero, &rse_only).passed, "at_zero");

    // No SEs: nothing to read — skipped, not failed or silently passed.
    let mut no_se = collapsed;
    no_se.se_theta = None;
    let v = check_strictness(&no_se, &rse_only);
    assert!(v.passed, "no_se: {v:?}");
    assert_eq!(v.skipped.len(), 1, "no_se: {v:?}");
    assert!(v.skipped[0].starts_with("relative standard error:"), "{v:?}");
}

/// #2973: a fit with no information criterion (`FitResult::bic` is `None`) has no BIC of any
/// type, whatever its `ofv` holds. Mutation: drop the `bic.is_none()` arm of `bic()`.
#[test]
fn bic_variants_are_nan_without_a_likelihood() {
    let mut r = pheno_like();
    r.bic = None;
    for kind in [BicType::Mixed, BicType::Iiv, BicType::Random, BicType::Fixed] {
        assert!(bic(&r, kind).is_nan(), "{kind:?}");
    }
    r.bic = Some(100.0);
    assert!(bic(&r, BicType::Fixed).is_finite());
}

/// #3241 T9: the %RSE the `InflatedRse` warning and `max_rse_pct` gate on is the one the
/// fit tables print (`rse_pct`), to the bit. `100·se/|θ|` and `(se/|θ|)·100` differ by
/// 1 ULP on about a third of pairs (measured: 35 437 of 100 000); (0.7, 0.1) is one.
#[test]
fn theta_rses_above_reports_the_tables_rse_to_the_bit() {
    let (est, se) = (0.7_f64, 0.1_f64);
    // The straddle: the two spellings differ on this pair.
    assert_ne!((100.0 * se / est).to_bits(), ((se / est) * 100.0).to_bits());
    let hits = theta_rses_above(&[est], &[false], &["A".into()], &[se], 10.0);
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!(hits[0].3.to_bits(), crate::io::output::rse_pct(est, se).to_bits(), "{hits:?}");
}

/// #3241 T11: a `block_omega` fit failing `max_correlation` on the natural scale names
/// the pair by its natural coordinates (`eta_V ~ eta_CL` is ω₂₁), never by the packed
/// Cholesky coordinate (`chol_eta_V_eta_CL`) the correlation was mapped off.
#[test]
fn max_correlation_names_a_block_omega_pair_by_its_natural_coordinates() {
    let mut r = block_omega_fit();
    // θ CL against L₂₁ at 0.99, with ln L₁₁'s variance small: ω₂₁ = L₂₁·L₁₁ carries the
    // correlation onto the natural scale.
    let mut cov = DMatrix::<f64>::identity(7, 7) * 0.01;
    cov[(3, 3)] = 1e-6;
    cov[(0, 4)] = 0.99 * 0.01;
    cov[(4, 0)] = 0.99 * 0.01;
    r.covariance_matrix = Some(cov);
    let natural = max_abs_correlation(&r).unwrap();
    assert!(natural > 0.95, "natural |r| = {natural}");

    let s = Strictness { max_correlation: Some(0.95), ..Strictness::none() };
    let v = check_strictness(&r, &s);
    assert!(!v.passed, "{v:?}");
    let msg = &v.failures[0];
    assert!(msg.ends_with("(CL and eta_V ~ eta_CL)"), "{msg}");
    assert!(!msg.contains("chol_"), "{msg}");
}
