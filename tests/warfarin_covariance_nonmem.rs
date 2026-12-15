//! NONMEM `$COVARIANCE MATRIX=R` cross-check for the FOCE/FOCEI covariance
//! step — issues #209 / #196 / #129 / #224 / #2201.
//!
//! Guards the covariance-step rewrite that:
//!   1. reconverges the inner EBE loop at every FD perturbation point (NONMEM's
//!      behaviour) — holding the EBEs fixed gave an *indefinite* Hessian on this
//!      well-conditioned surface, which clipped eigenvalues (#129) and inflated
//!      the theta/sigma SEs 30–90×;
//!   2. builds the Hessian as a central finite difference of the analytical
//!      population gradient (#209), whose θ part reuses H-matrix columns for the
//!      mu-referenced parameters (#196);
//!   3. returns `cov = 2·H⁻¹` — the objective is −2·logL, so its Hessian is twice
//!      the observed information (without the factor of two every SE is 1/√2 too
//!      small).
//!
//! Both methods take the covariance OFV as `2·pop_nll` (no separate omega-prior
//! add-back):
//!   - **FOCEI** (`interaction = true`): the Almquist–Laplace marginal carries
//!     `ηᵀΩ⁻¹η + log|Ω|` explicitly.
//!   - **FOCE** (`interaction = false`): the Sheiner–Beal marginal carries the Ω
//!     penalty via `R̃ = HΩHᵀ + R` (equivalent by Woodbury to the conditional form
//!     with `ηᵀΩ⁻¹η + log|Ω|`). An earlier covariance step added that prior again
//!     for FOCE, double-counting Ω and under-stating the FOCE omega SEs ~31%;
//!     removing the add-back is the fix in issue #243.
//!
//! ## NONMEM reference
//!
//! NONMEM 7.6.0 on `data/warfarin.csv` (10 subjects, 1-cpt oral, proportional
//! error) and `data/warfarin_iov.csv` (IOV on CL, 2 occasions), `$COVARIANCE
//! MATRIX=R SIGL=12` (#2201; see `docs/estimation/foce.qmd#nonmem-cov-precision`).
//! Each reference is `nonmem_anchor/wf_{focei,foce,iov}_cov_r12.ctl`: NONMEM's own MLE
//! (`wf_*_est.ctl`) printed to six significant figures, evaluated with `MAXEVAL=0`.
//! The SEs are read from `nonmem_anchor/results/wf_*_cov_r12.ext`, row
//! `ITERATION = -1000000001`. The proportional error is `Y = IPRED·(1 + θ₄·ε)` with
//! `$SIGMA 1 FIX`, so θ₄'s SE is on the SD scale, like ferx's `sigma PROP_ERR ~ … (sd)`.
//!
//! These tests are `#[ignore]`d outside the `slow-tests` feature (they run a fit to
//! convergence). ferx converges to NONMEM's OBJ on all three (FOCEI −286.0042195,
//! FOCE −280.3595066, IOV 308.8304648, each within 1e-6), so the SEs are compared at
//! the same optimum. Measured worst relative gaps (macOS arm64 and Linux aarch64, identical; each is
//! SE(TVKA)) and the band each gets, ~1.6–1.8× headroom:
//!
//! | fit   | worst gap | band   |
//! |-------|-----------|--------|
//! | FOCEI | 1.21e-3   | 2e-3   |
//! | FOCE  | 4.36e-3   | 7e-3   |
//! | IOV   | 8.48e-3   | 1.5e-2 |
//!
//! The gaps are NONMEM's: its `SIGL=12` finite-difference R moves SE(TVKA) away from its
//! own default-precision R (1.48665e-1 → 1.48819e-1 FOCEI, 1.24465e-1 → 1.25022e-1 FOCE,
//! 9.35364e-2 → 9.24597e-2 IOV), which ferx's analytic R matches to ≤ 3.1e-3, and
//! ferx's own reconverged-FD R agrees with its analytic R to ≤ 2e-4. A tighter
//! `$ESTIMATION SIGL=12` leaves NONMEM's numbers unchanged. Every other SE is within
//! 4.1e-3. The bands were 20% (40% on κ) against NONMEM 7.5.1 at default precision,
//! where ferx and NONMEM's IOV fits sat at different optima (OFV 307.9 vs 308.8).

mod common;

use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::types::omega_se_at;
use ferx_core::{fit, read_nonmem_csv, EstimationMethod, FitOptions, Optimizer};
use std::path::Path;

const MODEL_SRC: &str = r"
[parameters]
  theta TVCL(0.15, 0.001, 10.0)
  theta TVV(8.0, 0.1, 500.0)
  theta TVKA(1.2, 0.01, 50.0)
  omega ETA_CL ~ 0.07
  omega ETA_V  ~ 0.02
  omega ETA_KA ~ 0.10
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
  mu_referencing = true
";

/// One parameter's NONMEM SE and the relative band ferx must fall within.
struct SeRef {
    name: &'static str,
    nm: f64,
    tol: f64,
}

const NAMES: [&str; 7] = ["TVCL", "TVV", "TVKA", "PROP_ERR", "omega_CL", "omega_V", "omega_KA"];

/// Assert each ferx SE is within `tol` (relative) of NONMEM's `$COV MATRIX=R SIGL=12` SE in
/// `nonmem_anchor/results/<stem>.ext`, printing every gap.
fn assert_within(label: &str, names: &[&str], ferx: &[f64], stem: &str, iov: bool, tol: f64) {
    let nm = common::warfarin_nonmem_ses(stem, iov);
    let mut worst = 0.0f64;
    for ((n, &f), &w) in names.iter().zip(ferx).zip(&nm) {
        let rel = (f - w).abs() / w;
        assert!(f.is_finite() && rel.is_finite(), "{label} SE({n}) = {f} vs NONMEM {w}");
        eprintln!("{label} SE({n}): ferx {f:.6e} NONMEM {w:.6e} rel {rel:.3e}");
        worst = worst.max(rel);
        assert!(
            rel < tol,
            "{label} SE({n}) = {f:.6e} vs NONMEM {w:.6e}: rel {rel:.3e} ≥ {tol:.0e}"
        );
    }
    eprintln!("{label}: worst rel {worst:.3e}");
}

/// Fit warfarin with the requested conditional method and assert every covariance SE
/// matches NONMEM 7.6.0 `$COV MATRIX=R SIGL=12` at NONMEM's MLE (`wf_{stem}_cov_r12`)
/// within `tol`.
fn assert_covariance_se_matches_nonmem(
    method: EstimationMethod, interaction: bool, stem: &str, tol: f64,
) {
    let model = parse_model_string(MODEL_SRC).expect("warfarin model parses");
    assert!(
        model.residual_correlations.is_empty(),
        "Warfarin covariance NONMEM fixture must remain a diagonal-RUV anchor"
    );
    let pop =
        read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("warfarin data loads");

    let mut opts = FitOptions::default();
    opts.method = method;
    opts.interaction = interaction;
    opts.outer_maxiter = 300;
    opts.run_covariance_step = true;
    opts.verbose = false;

    let result = fit(&model, &pop, &model.default_params, &opts).expect("warfarin fit runs");
    eprintln!("{stem}: ferx OFV {:.8}", result.ofv);

    // The covariance step must succeed (the indefinite fixed-EBE Hessian used to
    // fail or clip here).
    assert!(result.covariance_matrix.is_some(), "covariance step must produce a matrix");
    let se_theta = result.se_theta.as_ref().expect("theta SEs present");
    let se_omega = result.se_omega.as_ref().expect("omega SEs present");
    let se_sigma = result.se_sigma.as_ref().expect("sigma SEs present");

    let ferx =
        [se_theta[0], se_theta[1], se_theta[2], se_sigma[0], se_omega[0], se_omega[1], se_omega[2]];
    assert_within(stem, &NAMES, &ferx, &format!("{stem}_cov_r12"), false, tol);
}

#[test]
// Re-enabled (#960): mode 1 fixed by the L-BFGS first-step overshoot cap
// (`cap_scaled_gradient` now fires on the opening L-BFGS gradient eval), so the
// `Auto` default converges warfarin FOCEI to the true optimum instead of staying
// at init; mode 2 (the FD-of-OFV knife-edge, SE(TVCL) 0.0071↔121 on a ~3e-5 θ
// shift) is cured by the analytic covariance Hessian (#436, default-on), which
// has no FD step to condition. Back on the standard slow-tests gate.
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow + NONMEM-anchored covariance SE cross-check (#209/#196/#129/#960): opt in with --features slow-tests"
)]
fn covariance_se_matches_nonmem() {
    assert_covariance_se_matches_nonmem(EstimationMethod::FoceI, true, "wf_focei", 2e-3);
}

/// FOCE (non-interaction) covariance: regression guard for issue #243 — the
/// FOCE omega SEs sat ~31% below NONMEM until the Ω double-count was removed from
/// the covariance step; they now match to ≤ 2e-4 (the unit test `test_covariance_gradient_foce_matches_fd_ofv_fixed`
/// checks the gradient in isolation).
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow + NONMEM-anchored covariance SE cross-check (#209/#196/#129): opt in with --features slow-tests"
)]
fn covariance_se_matches_nonmem_foce() {
    assert_covariance_se_matches_nonmem(EstimationMethod::Foce, false, "wf_foce", 7e-3);
}

// ── Block + diagonal omega covariance (structural-zero exclusion) ────────────

/// The block-omega anchor's band, still against NONMEM 7.5.1 at default `$COV` precision
/// (#2201 re-ran only the diagonal FOCEI/FOCE and IOV references at `SIGL=12`).
const BLOCK_TOL: f64 = 0.20;

/// Warfarin with a 2×2 BLOCK omega on (CL,V) plus a separate diagonal omega on
/// KA. The cross-block elements ω(KA,CL) and ω(KA,V) are structural zeros
/// (`free_mask == false`): they are not estimated, so the covariance step must
/// exclude them from the free set. Before #243 the FOCE omega-prior add-back
/// iterated all lower-triangle entries and gave these a spurious curvature that
/// kept the Hessian non-singular; removing the add-back exposed that the
/// covariance step never excluded structural zeros, so the Hessian had flat
/// diagonals and the step failed. #243 excludes them explicitly (matching how
/// NONMEM omits non-estimated off-diagonals), fixing the step for **both** FOCE
/// and FOCEI (FOCEI had no add-back, so block+diagonal covariance failed on it
/// too).
const BLOCK_MODEL_SRC: &str = r"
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

[fit_options]
  method        = foce
  mu_referencing = true
";

/// FOCE covariance with a mixed block+diagonal omega — regression guard for the
/// #243 structural-zero exclusion. Asserts the step succeeds and the diagonal
/// SEs match NONMEM FOCE (`$EST METHOD=1`, no INTER, `$OMEGA BLOCK(2)` + diag),
/// `$COVARIANCE MATRIX=R`. For a block omega `se_omega` is the full
/// column-major lower triangle (#226), so the diagonal variance SEs are read
/// by `(i, i)` via `omega_se_at`; the CL–V covariance SE is exposed but not
/// asserted here.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow + NONMEM-anchored covariance SE cross-check (#209/#196/#129/#243): opt in with --features slow-tests"
)]
fn covariance_se_matches_nonmem_foce_block_omega() {
    let model = parse_model_string(BLOCK_MODEL_SRC).expect("block-omega model parses");
    let pop = read_nonmem_csv(Path::new("data/warfarin_block_omega.csv"), None, None)
        .expect("block-omega data loads");

    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::Foce;
    opts.interaction = false;
    // Gradient outer optimizer (analytic Dual2 gradient): derivative-free BOBYQA
    // (the outer default before #490) stalls on the weakly identified ω²(KA)
    // direction, leaving both ω²(KA) and its SE off NONMEM (#423); the gradient
    // optimizer converges it to the NONMEM-matching optimum where the SE
    // cross-check holds. Pinned rather than left on `auto` so the arm cannot drift
    // back to BOBYQA if `auto`'s resolution rule changes — BOBYQA is
    // known-divergent here (#423) and the SE cross-check below would no longer
    // reach the NONMEM optimum, silently losing the regression signal.
    opts.optimizer = Optimizer::Lbfgs;
    opts.outer_maxiter = 300;
    opts.run_covariance_step = true;
    opts.verbose = false;

    let result = fit(&model, &pop, &model.default_params, &opts).expect("block-omega fit runs");

    // The covariance step must SUCCEED — before #243 it failed here on the
    // structural-zero cross-block off-diagonals (flat Hessian diagonal).
    assert!(
        result.covariance_matrix.is_some(),
        "block+diagonal omega covariance step must produce a matrix"
    );
    let se_theta = result.se_theta.as_ref().expect("theta SEs present");
    let se_sigma = result.se_sigma.as_ref().expect("sigma SEs present");
    // Block omega ⇒ `se_omega` is the full column-major lower triangle
    // (len n·(n+1)/2, #226); read the diagonal variance SEs by `(i, i)`. Derive
    // `n_eta` from the fitted model (not a literal) so the column-major offset math
    // follows the model if its random-effect count ever changes — otherwise the
    // test would silently read the wrong offsets rather than failing loudly.
    let n_eta = result.eta_names.len();
    let omega_diag_se =
        |i: usize| omega_se_at(&result.se_omega, n_eta, i, i).expect("omega diagonal SE present");

    // NONMEM 7.5.1 FOCE (METHOD=1, no INTER), $OMEGA BLOCK(2) on (CL,V) + diag KA,
    // $COVARIANCE MATRIX=R; SEs from the .ext row at ITERATION = -1000000001.
    let refs = [
        SeRef { name: "TVCL", nm: 6.68028e-3, tol: BLOCK_TOL },
        SeRef { name: "TVV", nm: 2.35936e-1, tol: BLOCK_TOL },
        SeRef { name: "TVKA", nm: 1.24451e-1, tol: BLOCK_TOL },
        SeRef { name: "PROP_ERR", nm: 9.46602e-4, tol: BLOCK_TOL },
        SeRef { name: "omega_CL", nm: 1.27995e-2, tol: BLOCK_TOL },
        SeRef { name: "omega_V", nm: 4.29739e-3, tol: BLOCK_TOL },
        SeRef {
            name: "omega_KA",
            nm: 1.60542e-1,
            // Before #1018 this component carried a 30% band: ferx reported
            // ~0.120 against NONMEM's 0.160, a ~25% gap read as an FD
            // flat-direction limitation (#432). It was the bug — the cross-block
            // covariances this model does not declare were being estimated, and
            // the extra freedom flattened ω²KA's curvature. With the structural
            // zeros held, ferx reports 0.160862 against NONMEM's 1.60542e-1:
            // a 0.2% difference, so this component takes the same band as the
            // rest.
            tol: BLOCK_TOL,
        },
    ];
    let ferx = [
        se_theta[0],
        se_theta[1],
        se_theta[2],
        se_sigma[0],
        omega_diag_se(0),
        omega_diag_se(1),
        omega_diag_se(2),
    ];

    for (r, &ferx_se) in refs.iter().zip(ferx.iter()) {
        let rel = (ferx_se - r.nm).abs() / r.nm;
        assert!(
            ferx_se.is_finite() && rel < r.tol,
            "SE({}) = {ferx_se:.6} vs NONMEM {:.6} — relative diff {:.1}% exceeds {:.0}% band",
            r.name,
            r.nm,
            rel * 100.0,
            r.tol * 100.0
        );
    }

    // A two-sided absolute window around the measured post-#1018 value, so a
    // ferx-internal drift is caught even when it stays inside the relative band
    // above. Realised on CI at the fix: 0.160862 (NONMEM 0.160542). The window
    // is that value ±7%, wide enough for platform/profile FD-step differences
    // and far tighter than the pre-#1018 [0.105, 0.135] it replaces — that
    // window sat around ferx's 0.120, which this fix showed to be the bug and
    // not the FD flat-direction gap #432 describes.
    let se_omega_ka = omega_diag_se(2);
    assert!(
        (0.150..=0.172).contains(&se_omega_ka),
        "SE(ω²KA) = {se_omega_ka:.6} left ferx's known-good window [0.150, 0.172] \
         (measured 0.160862 with the #1018 structural zeros held)"
    );
}

// ── IOV covariance (the `is_iov` second-difference Hessian branch) ───────────

/// Warfarin with inter-occasion variability on CL (one κ per occasion sharing a
/// single variance). Mirrors `examples/warfarin_iov.ferx` and the NONMEM
/// reference `tests/nonmem/warfarin_iov.ctl`.
const IOV_MODEL_SRC: &str = r"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.30
  kappa KAPPA_CL ~ 0.01
  sigma PROP_ERR ~ 0.2 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL + KAPPA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method     = focei
  iov_column = OCC
";

/// FOCEI covariance with IOV: an end-to-end guard for the IOV covariance step,
/// κ SE included.
///
/// Reference: `wf_iov_cov_r12` (see the module docs); ω and κ SEs are on the variance
/// scale in both engines.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow + NONMEM-anchored covariance SE cross-check (#209/#196/#129): opt in with --features slow-tests"
)]
fn covariance_se_matches_nonmem_iov() {
    let model = parse_model_string(IOV_MODEL_SRC).expect("warfarin IOV model parses");
    let pop = read_nonmem_csv(Path::new("data/warfarin_iov.csv"), None, Some("OCC"))
        .expect("warfarin_iov data loads");

    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceI;
    opts.interaction = true;
    opts.outer_maxiter = 300;
    opts.run_covariance_step = true;
    opts.verbose = false;

    let result = fit(&model, &pop, &model.default_params, &opts).expect("warfarin IOV fit runs");
    eprintln!("wf_iov: ferx OFV {:.8}", result.ofv);

    assert!(result.covariance_matrix.is_some(), "IOV covariance step must produce a matrix");
    // This well-identified IOV fit has a PD Hessian, so the real covariance must
    // be returned — not the `covariance_fallback = sir` path (#223). Guards that
    // the SIR fallback stays inert when the covariance step succeeds.
    assert_eq!(
        result.covariance_status,
        ferx_core::CovarianceStatus::Computed,
        "well-identified IOV model must produce a real covariance, not a SIR fallback"
    );
    let se_theta = result.se_theta.as_ref().expect("theta SEs present");
    let se_omega = result.se_omega.as_ref().expect("omega SEs present");
    let se_sigma = result.se_sigma.as_ref().expect("sigma SEs present");
    let se_kappa = result.se_kappa.as_ref().expect("kappa SEs present");

    let ferx = [
        se_theta[0],
        se_theta[1],
        se_theta[2],
        se_sigma[0],
        se_omega[0],
        se_omega[1],
        se_omega[2],
        se_kappa[0],
    ];
    let names = [NAMES.as_slice(), &["kappa_CL"]].concat();
    assert_within("wf_iov", &names, &ferx, "wf_iov_cov_r12", true, 1.5e-2);
}
