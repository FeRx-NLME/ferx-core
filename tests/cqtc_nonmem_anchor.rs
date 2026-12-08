//! NONMEM `$PRED` and nlme anchors for the concentration-QTc models of
//! `docs/examples/concentration-qtc.qmd` (#3163).
//!
//! ## The kit (`nonmem_anchor/`)
//!
//! - `cqtc_prep.R` builds the three datasets from PhysioNet ECGRDVQ (doi:10.13026/C2HP45,
//!   ODC-By 1.0): `cqtc_eq1_{dofetilide,verapamil}.csv` (drug and placebo periods, ΔQTcF)
//!   and `cqtc_dd_dofetilide.csv` (placebo-subtracted ΔΔQTcF).
//! - `cqtc_eq1_fit.ferx` / `cqtc_eq1_{dofetilide,verapamil}.ctl`: Garnett 2018 Eq. 1, with
//!   categorical TIME as 14 indicator covariates, IIV on intercept and slope with their
//!   covariance (18 θ, a 2×2 Ω block, additive σ).
//! - `cqtc_dd_fit.ferx` / `cqtc_dd.ctl`: the ΔΔQTcF crossover variant (3 θ, diagonal Ω).
//! - `cqtc_nlme.R`: the same three models in nlme (`lme`, `method = "ML"`), the third engine.
//! - NONMEM 7.5.1 outputs in `results/cqtc_*.{ext,cov,phi,nm.json}`.
//!
//! Every model is linear in η with an additive residual, so FO, FOCE and the exact marginal
//! likelihood coincide and all three engines minimise the same −2 log-likelihood. NONMEM
//! (FOCE, `SLOW`: plain FOCE stops at iteration 0 with a non-positive-definite numerical
//! η-Hessian) ends every run with `ROUNDING ERRORS (ERROR=134)` at gradients ≤ 6e-3, i.e.
//! at the optimum with fewer significant digits than nlme's closed-form solve.
//!
//! ## Results (macOS aarch64; nlme 3.1.168 ML; NONMEM 7.5.1 `$COV MATRIX=R`)
//!
//! ΔΔQTcF at the geometric-mean Cmax, delta method with the covariance term, 90% CI:
//!
//! | model                  | engine | OFV        | ΔΔQTcF (90% CI)            |
//! |------------------------|--------|------------|----------------------------|
//! | Eq. 1, dofetilide      | ferx   | 3700.2346  | 71.147 (64.966, 77.329)    |
//! |                        | nlme   | 3700.2346  | 71.147 (64.967, 77.327)    |
//! |                        | NONMEM | 3700.2346  | 71.141 (64.961, 77.322)    |
//! | Eq. 1, verapamil       | ferx   | 3090.9101  | 4.369 (1.241, 7.498)       |
//! |                        | nlme   | 3090.9100  | 4.369 (1.246, 7.492)       |
//! |                        | NONMEM | 3090.9109  | 4.368 (1.231, 7.504)       |
//! | ΔΔQTcF, dofetilide     | ferx   | 2028.7943  | 73.659 (67.645, 79.672)    |
//! |                        | nlme   | 2028.7943  | 73.659 (67.646, 79.671)    |
//! |                        | NONMEM | 2028.7943  | 73.658 (67.645, 79.671)    |
//!
//! (nlme's OFV is its `-2*logLik` minus `N·log(2π)`, the constant NONMEM and ferx omit. Its
//! CI uses the expected information for the fixed effects, ferx's and NONMEM's the observed
//! one, so the bounds differ in the third decimal while the point estimates agree.)
//!
//! Two tests:
//!
//! - **per PR** (Tier 2, no fit): ferx evaluated at NONMEM's final estimates
//!   (`outer_maxiter = 0`, NONMEM's `MAXEVAL=0`) must reproduce NONMEM's OFV, and its
//!   covariance step there must reproduce the CI NONMEM's `.cov` gives;
//! - **slow** (Tier 3): ferx fitted from the shipped initial estimates must land on nlme's
//!   ML optimum (θ, Ω, σ, OFV, CI) and on NONMEM's to NONMEM's own precision.

use ferx_core::parser::model_parser::parse_full_model_file;
use ferx_core::{fit, read_nonmem_csv, FitOptions, FitResult, OmegaMatrix};
use std::collections::HashMap;
use std::path::Path;

/// z for a two-sided 90% interval.
const Z90: f64 = 1.644_853_626_951_472_2;

struct Case {
    label: &'static str,
    model: &'static str,
    data: &'static str,
    /// NONMEM run stem under `nonmem_anchor/results/`.
    stem: &'static str,
    /// Geometric-mean Cmax over subjects, in the dataset's concentration unit
    /// (printed by `cqtc_prep.R`).
    cmax: f64,
    /// 0-based θ indices of the treatment intercept and the concentration slope:
    /// ΔΔQTcF(C) = θ[int] + θ[slope]·C.
    i_int: usize,
    i_slope: usize,
    /// nlme ML (`cqtc_nlme.R`): OFV without the 2π constant, and the CI triple.
    nlme_ofv: f64,
    nlme_ci: [f64; 3],
    /// nlme ML estimates: θ, Ω lower triangle (row-wise), σ² — the exact optimum.
    nlme_theta: &'static [f64],
    nlme_omega: [f64; 3],
    nlme_sigma2: f64,
}

const CASES: [Case; 3] = [
    Case {
        label: "Eq. 1 dofetilide",
        model: "nonmem_anchor/cqtc_eq1_fit.ferx",
        data: "nonmem_anchor/cqtc_eq1_dofetilide.csv",
        stem: "cqtc_eq1_dofetilide",
        cmax: 2.709871,
        i_int: 1,
        i_slope: 2,
        // -2LL 4909.5577 − 658·log(2π)
        nlme_ofv: 4909.5577 - 658.0 * LOG_2PI,
        nlme_ci: [71.1474, 64.9673, 77.3274],
        nlme_theta: &[
            -13.108705, -1.6916494, 26.879151, -0.2811574, 0.4124058, 6.2797081, 10.707499,
            14.182497, 10.542271, 5.9089774, 6.8798391, 6.2263324, 5.603671, 5.1343956, 4.2904221,
            0.5900311, 0.8234918, 8.1473659,
        ],
        nlme_omega: [33.8012, -1.09, 37.48209],
        nlme_sigma2: 85.795192,
    },
    Case {
        label: "Eq. 1 verapamil",
        model: "nonmem_anchor/cqtc_eq1_fit.ferx",
        data: "nonmem_anchor/cqtc_eq1_verapamil.csv",
        stem: "cqtc_eq1_verapamil",
        cmax: 1.135909,
        i_int: 1,
        i_slope: 2,
        nlme_ofv: 4303.9089 - 660.0 * LOG_2PI,
        nlme_ci: [4.3693, 1.2464, 7.4923],
        nlme_theta: &[
            -8.9145462, 2.2095524, 1.9013503, -0.6767089, 3.9418059, 2.0660161, 6.4857914,
            5.5409835, 3.112378, -0.1298495, 1.5920591, -0.3029333, 1.3286998, 0.1957011,
            -0.5656672, -3.673034, -2.5625571, 1.8097736,
        ],
        nlme_omega: [112.02, -24.35942, 44.98633],
        nlme_sigma2: 32.153787,
    },
    Case {
        label: "ddQTcF dofetilide",
        model: "nonmem_anchor/cqtc_dd_fit.ferx",
        data: "nonmem_anchor/cqtc_dd_dofetilide.csv",
        stem: "cqtc_dd",
        cmax: 2.709871,
        i_int: 0,
        i_slope: 1,
        nlme_ofv: 2631.6179 - 328.0 * LOG_2PI,
        nlme_ci: [73.6585, 67.6457, 79.6713],
        nlme_theta: &[-3.8131132, 28.588674, 0.05760147],
        nlme_omega: [35.45953, 0.0, 30.70962],
        nlme_sigma2: 145.737515,
    },
];

// Tolerances. Each comment gives the worst gap measured over the three cases (macOS
// aarch64; the per-PR evaluation is not a fit, so platform libm cannot move it).
//
// Evaluation at NONMEM's estimates: both engines see the same printed parameters, so the
// gaps are arithmetic. OFV 4.2e-8 (bound 24×); CI bounds 5.2e-6 ms (NONMEM prints the
// covariance to 6 significant figures; bound 10×).
const TOL_EVAL_OFV: f64 = 1e-6;
const TOL_EVAL_CI: f64 = 5e-5;
// Full fit against nlme's closed-form ML optimum, printed to 4 decimals (OFV, ΔΔQTcF) and
// 7-8 significant figures (θ, Ω, σ²). OFV 4.5e-5, ΔΔQTcF 4.3e-5 ms, worst relative θ/Ω/σ²
// gap 2.5e-5 (relative to max(|x|, 1)). The CI bounds differ by construction (see the
// test), measured 5.7e-3 ms.
const TOL_OFV_VS_NLME: f64 = 3e-4;
const TOL_EST_VS_NLME: f64 = 3e-4;
const TOL_PARAMS_VS_NLME: f64 = 2e-4;
const TOL_CI_VS_NLME: f64 = 1.5e-2;
// Full fit against NONMEM, which stops at ERROR=134 short of the optimum (verapamil 8.1e-4
// above it in OFV). Measured: OFV 8.1e-4, θ/Ω/σ² 6.6e-3 relative, CI bounds 9.4e-3 ms.
const TOL_OFV_VS_NONMEM: f64 = 2e-3;
const TOL_PARAMS_VS_NONMEM: f64 = 1e-2;
const TOL_CI_VS_NONMEM: f64 = 2e-2;

const LOG_2PI: f64 = 1.837_877_066_409_345_5;

/// `(estimate, lower, upper)` of θ[int] + θ[slope]·C from a θ covariance matrix `v`,
/// plus the SE the same interval would have without the covariance term.
fn delta_ci(theta: &[f64], v: impl Fn(usize, usize) -> f64, c: &Case) -> ([f64; 3], f64, f64) {
    let (i, j, x) = (c.i_int, c.i_slope, c.cmax);
    let est = theta[i] + theta[j] * x;
    let var = v(i, i) + x * x * v(j, j) + 2.0 * x * v(i, j);
    let var_nocov = v(i, i) + x * x * v(j, j);
    assert!(var.is_finite() && var > 0.0, "{}: delta-method variance {var}", c.label);
    let se = var.sqrt();
    ([est, est - Z90 * se, est + Z90 * se], se, var_nocov.sqrt())
}

/// NONMEM's final-estimate row of `results/<stem>.ext`, keyed by column name.
fn nm_final(stem: &str) -> HashMap<String, f64> {
    let path = format!("nonmem_anchor/results/{stem}.ext");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let header: Vec<&str> = text
        .lines()
        .find(|l| l.trim_start().starts_with("ITERATION"))
        .expect("ext header")
        .split_whitespace()
        .collect();
    let row = text
        .lines()
        .find(|l| l.split_whitespace().next() == Some("-1000000000"))
        .unwrap_or_else(|| panic!("{path}: no final-estimate row"));
    header
        .iter()
        .zip(row.split_whitespace())
        .map(|(h, v)| (h.to_string(), v.parse().unwrap()))
        .collect()
}

/// NONMEM's covariance matrix of the estimates (`results/<stem>.cov`), keyed by row/column.
fn nm_cov(stem: &str) -> HashMap<(String, String), f64> {
    let path = format!("nonmem_anchor/results/{stem}.cov");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut lines = text.lines().filter(|l| !l.starts_with("TABLE"));
    let names: Vec<String> =
        lines.next().expect("cov header").split_whitespace().skip(1).map(String::from).collect();
    let mut out = HashMap::new();
    for line in lines {
        let mut t = line.split_whitespace();
        let row = t.next().expect("row name").to_string();
        for (col, v) in names.iter().zip(t) {
            out.insert((row.clone(), col.clone()), v.parse().unwrap());
        }
    }
    out
}

fn theta_col(i: usize) -> String {
    format!("THETA{}", i + 1)
}

/// ferx on `case`. With `outer_maxiter = Some(0)` this is an evaluation at NONMEM's final
/// estimates (σ: NONMEM reports the variance, ferx holds the SD); with `None`, a full fit
/// from the model file's initial estimates.
fn run(case: &Case, outer_maxiter: Option<usize>) -> FitResult {
    let parsed = parse_full_model_file(Path::new(case.model)).expect("anchor model parses");
    let model = parsed.model;
    assert!(model.is_algebraic(), "{}: must be a compartment-free model", case.label);
    let pop = read_nonmem_csv(Path::new(case.data), None, None).expect("anchor data loads");
    let mut params = model.default_params.clone();
    if outer_maxiter == Some(0) {
        let nm = nm_final(case.stem);
        for (i, t) in params.theta.iter_mut().enumerate() {
            *t = nm[&theta_col(i)];
        }
        let n = params.omega.matrix.nrows();
        let mut m = params.omega.matrix.clone();
        for i in 0..n {
            for j in 0..=i {
                let v = nm[&format!("OMEGA({},{})", i + 1, j + 1)];
                m[(i, j)] = v;
                m[(j, i)] = v;
            }
        }
        params.omega = OmegaMatrix::from_matrix_with_mask(
            m,
            params.omega.eta_names.clone(),
            params.omega.diagonal,
            params.omega.free_mask.clone(),
        );
        params.sigma.values[0] = nm["SIGMA(1,1)"].sqrt();
    }
    let opts = FitOptions {
        outer_maxiter: outer_maxiter.unwrap_or(parsed.fit_options.outer_maxiter),
        run_covariance_step: true,
        verbose: false,
        ..parsed.fit_options.clone()
    };
    let r = fit(&model, &pop, &params, &opts).expect("anchor fit runs");
    assert!(r.ofv.is_finite(), "{}: OFV {}", case.label, r.ofv);
    r
}

/// ferx's θ covariance (natural scale: every θ here has a negative lower bound, so the
/// optimizer packs it on the identity scale and the leading block of
/// `covariance_matrix` is the θ covariance itself).
fn ferx_ci(r: &FitResult, case: &Case) -> ([f64; 3], f64, f64) {
    let cov = r
        .covariance_matrix
        .as_ref()
        .unwrap_or_else(|| panic!("{}: no covariance matrix: {:?}", case.label, r.warnings));
    delta_ci(&r.theta, |i, j| cov[(i, j)], case)
}

fn nonmem_ci(case: &Case) -> [f64; 3] {
    let nm = nm_final(case.stem);
    let cov = nm_cov(case.stem);
    let theta: Vec<f64> = (0..=case.i_slope.max(case.i_int)).map(|i| nm[&theta_col(i)]).collect();
    delta_ci(&theta, |i, j| cov[&(theta_col(i), theta_col(j))], case).0
}

fn worst_abs(label: &str, got: &[f64], want: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        let d = (g - w).abs();
        assert!(d.is_finite(), "{label}[{k}]: ferx {g} vs {w}");
        worst = worst.max(d);
    }
    eprintln!("{label}: worst |Δ| {worst:.3e}");
    worst
}

/// Worst gap relative to max(|want|, 1), so a parameter estimated near zero (a time effect,
/// the Ω covariance) is compared on an absolute scale.
fn worst_rel(label: &str, got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "{label}: lengths");
    let mut worst = 0.0_f64;
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        let d = (g - w).abs() / w.abs().max(1.0);
        assert!(d.is_finite(), "{label}[{k}]: ferx {g} vs {w}");
        worst = worst.max(d);
    }
    eprintln!("{label}: worst rel {worst:.3e}");
    worst
}

/// Per PR: ferx evaluated at NONMEM's final estimates gives NONMEM's OFV and, from its own
/// covariance step there, NONMEM's delta-method CI. Also pins the page's claim that the
/// covariance term matters: leaving it out widens every interval by more than 15%.
#[test]
fn cqtc_ofv_and_ci_match_nonmem_at_its_estimates() {
    for case in &CASES {
        let r = run(case, Some(0));
        let nm_ofv = nm_final(case.stem)["OBJ"];
        let d_ofv = (r.ofv - nm_ofv).abs();
        eprintln!("{}: ferx OFV {:.6} NONMEM {nm_ofv:.6} |Δ| {d_ofv:.3e}", case.label, r.ofv);
        assert!(
            d_ofv < TOL_EVAL_OFV,
            "{}: OFV ferx {:.6} vs NONMEM {nm_ofv:.6}",
            case.label,
            r.ofv
        );

        let (ci, se, se_nocov) = ferx_ci(&r, case);
        let want = nonmem_ci(case);
        let worst = worst_abs(&format!("{} CI vs NONMEM", case.label), &ci, &want);
        assert!(worst < TOL_EVAL_CI, "{}: CI ferx {ci:?} vs NONMEM {want:?}", case.label);

        eprintln!("{}: SE {se:.5} without the covariance term {se_nocov:.5}", case.label);
        assert!(se_nocov > 1.15 * se, "{}: SE {se} vs {se_nocov} without cov", case.label);
    }
}

/// Slow: the full fit from the shipped initial estimates reaches nlme's exact ML optimum,
/// and NONMEM's to the precision NONMEM stopped at.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: NONMEM/nlme-anchored C-QTc fits (#3163): opt in with --features slow-tests"
)]
fn cqtc_fit_matches_nlme_and_nonmem() {
    for case in &CASES {
        let r = run(case, None);
        assert!(r.converged, "{}: not converged: {:?}", case.label, r.warnings);

        let d = (r.ofv - case.nlme_ofv).abs();
        eprintln!("{}: ferx OFV {:.6} nlme {:.6} |Δ| {d:.3e}", case.label, r.ofv, case.nlme_ofv);
        assert!(
            d < TOL_OFV_VS_NLME,
            "{}: OFV ferx {:.6} vs nlme {:.6}",
            case.label,
            r.ofv,
            case.nlme_ofv
        );
        let nm_ofv = nm_final(case.stem)["OBJ"];
        assert!(
            (r.ofv - nm_ofv).abs() < TOL_OFV_VS_NONMEM,
            "{}: OFV ferx {} vs NONMEM {nm_ofv}",
            case.label,
            r.ofv
        );

        // θ, then the Ω lower triangle, then σ², in both engines' layout.
        let mut got = r.theta.clone();
        got.extend([r.omega[(0, 0)], r.omega[(1, 0)], r.omega[(1, 1)], r.sigma[0] * r.sigma[0]]);
        let mut want_nlme = case.nlme_theta.to_vec();
        want_nlme.extend(case.nlme_omega);
        want_nlme.push(case.nlme_sigma2);
        let worst = worst_rel(&format!("{} θ/Ω/σ² vs nlme", case.label), &got, &want_nlme);
        assert!(worst < TOL_PARAMS_VS_NLME, "{}: θ/Ω/σ² vs nlme worst rel {worst:.3e}", case.label);

        let nm = nm_final(case.stem);
        let mut want_nm: Vec<f64> = (0..r.theta.len()).map(|i| nm[&theta_col(i)]).collect();
        want_nm.extend(["OMEGA(1,1)", "OMEGA(2,1)", "OMEGA(2,2)", "SIGMA(1,1)"].map(|k| nm[k]));
        let worst = worst_rel(&format!("{} θ/Ω/σ² vs NONMEM", case.label), &got, &want_nm);
        assert!(
            worst < TOL_PARAMS_VS_NONMEM,
            "{}: θ/Ω/σ² vs NONMEM worst rel {worst:.3e}",
            case.label
        );

        // Against nlme only the point estimate is pinned tightly: nlme's fixed-effect
        // covariance is the expected information (XᵀV⁻¹X)⁻¹, ferx's (like `MATRIX=R`) the
        // observed Hessian, whose θ–variance cross terms are not zero at the optimum, so the
        // bounds differ by a few thousandths of a ms by construction.
        let (ci, _, _) = ferx_ci(&r, case);
        eprintln!(
            "{}: ferx OFV {:.4} ΔΔQTcF {:.3} ({:.3}, {:.3})",
            case.label, r.ofv, ci[0], ci[1], ci[2]
        );
        let d_est = (ci[0] - case.nlme_ci[0]).abs();
        eprintln!(
            "{}: ΔΔQTcF ferx {:.5} nlme {:.5} |Δ| {d_est:.3e}",
            case.label, ci[0], case.nlme_ci[0]
        );
        assert!(
            d_est < TOL_EST_VS_NLME,
            "{}: ΔΔQTcF ferx {} vs nlme {}",
            case.label,
            ci[0],
            case.nlme_ci[0]
        );
        let w = worst_abs(&format!("{} CI vs nlme", case.label), &ci, &case.nlme_ci);
        assert!(w < TOL_CI_VS_NLME, "{}: CI ferx {ci:?} vs nlme {:?}", case.label, case.nlme_ci);
        let w = worst_abs(&format!("{} CI vs NONMEM", case.label), &ci, &nonmem_ci(case));
        assert!(w < TOL_CI_VS_NONMEM, "{}: CI ferx {ci:?} vs NONMEM", case.label);
    }
}
