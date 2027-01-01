use super::*;
use crate::estimation::inner_optimizer::run_inner_loop_warm;
use crate::estimation::inner_optimizer::test_helpers::{
    kappa_correlation_fixture, load_iov_fixture, nested_levels_fixture, on_one_thread,
    warfarin_iov_fixture, warfarin_iov_ode_fixture,
};
#[allow(unused_imports)]
use ferx_model::internal::*;
// Cov helpers moved to `estimation::covariance` (refactor T4); the unit tests
// below still live here and reach them across the module boundary.
use crate::estimation::covariance::covariance_steps_run_on;
use crate::estimation::covariance::{
    assemble_score_cross_product, build_non_pd_fallback_proposal, combine_covariance,
    cov_progress_eta, cov_progress_should_print, cov_progress_step, extract_eigenvalues,
    format_non_pd_warning, invert_psd_with_floor, packed_param_label, select_fd_step, CoordUnits,
    FALLBACK_PROPOSAL_MAX_COND,
};
use crate::estimation::parameterization::{compute_bounds, pack_params};

/// Terminal-curvature capture is an input to each inner solve, not mutable process state.
/// Opposing objective-only and fused-gradient fits may therefore overlap without changing
/// each other's policy.
#[test]
fn concurrent_laplace_evaluations_keep_opposing_capture_policies() {
    let model = make_model();
    let mut options = FitOptions::default();
    options.method = EstimationMethod::Laplace;
    let barrier = std::sync::Barrier::new(2);

    std::thread::scope(|scope| {
        let objective = scope.spawn(|| {
            barrier.wait();
            (0..1_000)
                .all(|_| agq_inner_solve_policy(&model, &options, false).capture_terminal_hessian)
        });
        let gradient = scope.spawn(|| {
            barrier.wait();
            (0..1_000)
                .all(|_| !agq_inner_solve_policy(&model, &options, true).capture_terminal_hessian)
        });

        assert!(objective.join().expect("objective policy thread"));
        assert!(gradient.join().expect("gradient policy thread"));
    });
}

#[path = "focei_pipeline_tests.rs"]
mod pipeline;

/// The guard-rejected objective (`guard_penalty_value`) must **integrate** the
/// center-push gradient `g[i] = 100·(xs[i] − c[i])` the closures return alongside it —
/// otherwise NLopt's More-Thuente line search cannot reconcile `f` and `∇f` and fails on
/// a first-step overshoot (#486, the ODE + `iiv_on_ruv` LBFGS failure). Pin the
/// consistency (central FD of the value matches the center-push) and the wall height.
#[test]
fn guard_penalty_value_integrates_the_center_push_gradient() {
    let lower = vec![-2.0, -1.0, 0.0, -5.0];
    let upper = vec![2.0, 3.0, 4.0, 1.0];
    let xs = vec![0.5, -0.3, 1.7, -2.1];
    let n = xs.len();
    let centers: Vec<f64> = (0..n).map(|i| (lower[i] + upper[i]) / 2.0).collect();
    for i in 0..n {
        // The center-push gradient the closures pair with the penalty value.
        let analytic = 100.0 * (xs[i] - centers[i]);
        // Central FD of the exactly-quadratic penalty is exact at any step; use a large
        // `h` so the penalty change clears the f64 ULP floor of the `1e12` base
        // (a tiny `h` would lose the derivative to catastrophic cancellation).
        let h = 0.25;
        let mut xp = xs.clone();
        xp[i] += h;
        let mut xm = xs.clone();
        xm[i] -= h;
        let fd = (guard_penalty_value(&xp, &lower, &upper)
            - guard_penalty_value(&xm, &lower, &upper))
            / (2.0 * h);
        approx::assert_relative_eq!(analytic, fd, max_relative = 1e-3, epsilon = 1e-2);
    }
    // A wall: far above any feasible OFV, so a guarded point is never mistaken for best.
    assert!(guard_penalty_value(&xs, &lower, &upper) > 1e11);
    // Minimised at the bound midpoint (the center-push fixed point).
    assert!(
        guard_penalty_value(&centers, &lower, &upper) < guard_penalty_value(&xs, &lower, &upper)
    );
}

/// #603 review #1/#2/#8: the centralised EBE guard. A hard reject forces rejection
/// unconditionally; otherwise the fraction trigger behaves as before.
#[test]
fn ebe_guard_rejects_on_hard_reject_and_fraction() {
    let stats = |n_unconverged, n_start_rejected| InnerLoopStats {
        n_unconverged,
        n_fallback: 0,
        n_nm_polished: 0,
        n_start_rejected,
        iov_scan_moved: Vec::new(),
    };

    // A single hard reject forces rejection even with a finite OFV, zero unconverged
    // fraction, and the fraction trigger disabled (negative threshold).
    assert!(ebe_guard_rejects(&stats(0, 1), 100, 1234.5, -1.0));

    // No hard reject, fraction below threshold → not rejected.
    assert!(!ebe_guard_rejects(&stats(5, 0), 100, 1234.5, 0.1)); // 0.05 <= 0.10

    // No hard reject, fraction above threshold with finite OFV → rejected.
    assert!(ebe_guard_rejects(&stats(20, 0), 100, 1234.5, 0.1)); // 0.20 > 0.10

    // Fraction trigger needs a finite OFV (non-finite is handled by the caller's
    // `!raw.is_finite()` branch), and a negative threshold disables it.
    assert!(!ebe_guard_rejects(&stats(20, 0), 100, f64::NAN, 0.1));
    assert!(!ebe_guard_rejects(&stats(99, 0), 100, 1234.5, -1.0));
}

/// `outer_ftol` auto-selection (#469): pure-TTE tightens to 1e-8; ODE/PK/LTBS
/// and TTE-on-ODE keep 1e-6; an explicit override always wins.
#[test]
fn resolve_outer_ftol_auto_and_override() {
    // Pure-TTE (exact objective) → tighten.
    assert_eq!(resolve_outer_ftol(true, false, None), 1e-8);
    // TTE carried on an ODE disposition (noisy) → safe floor.
    assert_eq!(resolve_outer_ftol(true, true, None), 1e-6);
    // Non-TTE analytical/LTBS and ODE-PK → safe floor.
    assert_eq!(resolve_outer_ftol(false, false, None), 1e-6);
    assert_eq!(resolve_outer_ftol(false, true, None), 1e-6);
    // Explicit override wins regardless of model shape.
    assert_eq!(resolve_outer_ftol(true, false, Some(1e-5)), 1e-5);
    assert_eq!(resolve_outer_ftol(false, false, Some(1e-10)), 1e-10);
}

/// `ofv_is_valid` separates a real population objective from the clamped
/// divergence sentinel. The point of the helper is that `is_finite()` alone does
/// **not**: the inner objective clamps a blown-up value to `1e20`, which is
/// perfectly finite, so an optimizer that guards its convergence verdict with
/// `is_finite()` will happily report `Converged: YES` on a diverged run.
#[test]
fn ofv_is_valid_rejects_the_clamped_sentinel_not_just_non_finite() {
    // Real population OFVs, both signs, and the extremes of the valid range.
    assert!(ofv_is_valid(-286.0));
    assert!(ofv_is_valid(0.0));
    assert!(ofv_is_valid(12_345.678));
    assert!(ofv_is_valid(DIVERGENCE_OFV - 1.0));

    // The sentinel is finite — this is the case `is_finite()` misses.
    assert!(1e20_f64.is_finite());
    assert!(!ofv_is_valid(1e20));
    assert!(!ofv_is_valid(DIVERGENCE_OFV));

    // ...and the ordinary non-finite cases are still rejected.
    assert!(!ofv_is_valid(f64::NAN));
    assert!(!ofv_is_valid(f64::INFINITY));
    // A large *negative* OFV is legitimate (the cutoff is one-sided).
    assert!(ofv_is_valid(-1e15));
    assert!(!ofv_is_valid(f64::NEG_INFINITY));
}

/// Covariance progress reporter math (the pure pieces behind `cov_progress`).
/// Stride caps output at ~20 lines but never zero; the print predicate fires
/// every `step` items plus the final one; the ETA extrapolates wall-clock
/// throughput and degrades to 0 (not Inf/NaN) before any item/elapsed.
#[test]
fn test_cov_progress_math() {
    // Stride: total/20, floored at 1 for small loops.
    assert_eq!(cov_progress_step(40), 2);
    assert_eq!(cov_progress_step(100), 5);
    assert_eq!(cov_progress_step(5), 1); // < 20 → every item
    assert_eq!(cov_progress_step(0), 1); // never zero (no modulo-by-zero)

    // Print predicate: every `step`, plus always the final item.
    let step = cov_progress_step(40); // 2
    assert!(cov_progress_should_print(2, 40, step));
    assert!(!cov_progress_should_print(3, 40, step));
    assert!(cov_progress_should_print(40, 40, step)); // final, even off-stride
    assert!(cov_progress_should_print(39, 39, 2)); // final == total wins

    // ETA = elapsed · (total − n) / n. Halfway through 100 items after 10 s
    // ⇒ ~10 s remaining.
    assert!((cov_progress_eta(100, 50, 10.0) - 10.0).abs() < 1e-9);
    // Near the end the estimate shrinks.
    assert!((cov_progress_eta(100, 99, 9.9) - 0.1).abs() < 1e-9);
    // Degenerate inputs return 0, never Inf/NaN.
    assert_eq!(cov_progress_eta(100, 0, 5.0), 0.0); // no item done yet
    assert_eq!(cov_progress_eta(100, 10, 0.0), 0.0); // no wall-clock yet
    assert_eq!(cov_progress_eta(40, 40, 8.0), 0.0); // done → 0 remaining
}

/// `freeze_flat_thetas` freezes a genuinely-unmapped theta (`TVFLAT`, declared
/// but never used) — the perturbation probe confirms moving it leaves the
/// objective unchanged — while leaving the mapped, identifiable thetas free.
/// This exercises the probe machinery (#826 follow-up) at the lib level; the
/// complementary "identifiable-but-flat-at-init is NOT frozen" case is pinned
/// end-to-end by the nightly `joint_pktte_sse_recovers_pk_and_omega`.
#[test]
fn freeze_flat_thetas_freezes_only_the_unmapped_theta() {
    use crate::parser::model_parser::parse_model_file;
    use crate::{read_nonmem_csv, EstimationMethod, FitOptions};
    use std::path::Path;

    let model = parse_model_file(Path::new("examples/flat_theta_warfarin.ferx"))
        .expect("flat_theta_warfarin parses");
    let pop =
        read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("warfarin data loads");
    let opts =
        FitOptions { method: EstimationMethod::FoceI, interaction: true, ..FitOptions::default() };

    let (frozen, warnings) = freeze_flat_thetas(
        &model,
        &pop,
        &model.default_params,
        &opts,
        &OuterFdDeclineLog::new(pop.subjects.len()),
        false,
    )
    .frozen
    .expect("the unmapped TVFLAT must be detected and frozen");
    let idx = |name: &str| {
        model
            .default_params
            .theta_names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("theta {name} not found"))
    };
    assert!(frozen.theta_fixed[idx("TVFLAT")], "TVFLAT must be frozen");
    for name in ["TVCL", "TVV", "TVKA"] {
        assert!(!frozen.theta_fixed[idx(name)], "identifiable {name} must stay free");
    }
    assert!(
        warnings.iter().any(|w| w.contains("TVFLAT") && w.contains("no effect")),
        "a flat-theta warning must name TVFLAT: {warnings:?}"
    );
}

/// `resolve_scaling` maps `Auto` to `Abs` (magnitude scaling) for the
/// gradient-based optimizers (incl. `Slsqp`) and to `None` for the
/// derivative-free `Bobyqa` (and `Mma`/`TrustRegion`); explicit
/// non-`Auto` values pass through unchanged. Guards the gradient-optimizer
/// preconditioner routing (Rescale2 → Abs, the fix that recovers warfarin /
/// tvcov / two_cpt_oral_cov convergence while preserving #335).
#[test]
fn resolve_scaling_routes_auto_by_optimizer() {
    use crate::types::ParameterScaling::{Abs, Auto, None as PsNone, Rescale2};
    for opt in [Optimizer::Bfgs, Optimizer::Lbfgs, Optimizer::NloptLbfgs, Optimizer::Slsqp] {
        assert_eq!(resolve_scaling(Auto, opt), Abs, "{opt:?} should be Abs under Auto");
    }
    for opt in [Optimizer::Bobyqa, Optimizer::Mma, Optimizer::TrustRegion] {
        assert_eq!(resolve_scaling(Auto, opt), PsNone, "{opt:?} should be unscaled under Auto");
    }
    // Explicit values pass through regardless of optimizer.
    assert_eq!(resolve_scaling(Rescale2, Optimizer::Bobyqa), Rescale2);
    assert_eq!(resolve_scaling(PsNone, Optimizer::Bfgs), PsNone);
    assert_eq!(resolve_scaling(Abs, Optimizer::Slsqp), Abs);
}

// ── invert_psd_with_floor: regularised PD inversion ──────────────────────

/// A genuinely PD matrix is inverted unchanged (n_clipped == 0) and the
/// result satisfies `H · H⁻¹ ≈ I` to high precision.
#[test]
fn test_invert_psd_with_floor_pd_matrix_unchanged() {
    // 3×3 SPD: build as Lᵀ·L with L lower-triangular so eigenvalues are O(1).
    let l = DMatrix::from_row_slice(3, 3, &[2.0, 0.0, 0.0, 0.5, 1.5, 0.0, 0.3, 0.2, 1.2]);
    let h = l.transpose() * &l;
    let r = invert_psd_with_floor(&h).expect("PD input inverts");
    assert_eq!(r.n_clipped, 0, "PD input should not trigger clipping");
    assert!(r.min_eigenvalue > 0.0);

    let prod = &h * &r.inverse;
    let eye = DMatrix::<f64>::identity(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (prod[(i, j)] - eye[(i, j)]).abs() < 1e-9,
                "H·H⁻¹ deviates at ({i},{j}): {:.3e}",
                (prod[(i, j)] - eye[(i, j)]).abs()
            );
        }
    }
}

/// Helper: assert two matrices agree element-wise.
#[cfg(test)]
fn assert_mat_close(a: &DMatrix<f64>, b: &DMatrix<f64>, tol: f64, ctx: &str) {
    assert_eq!(a.shape(), b.shape(), "{ctx}: shape mismatch");
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            assert!(
                (a[(i, j)] - b[(i, j)]).abs() < tol,
                "{ctx}: ({i},{j}) {:.6e} vs {:.6e}",
                a[(i, j)],
                b[(i, j)]
            );
        }
    }
}

/// Information-matrix equality: when `S = R`, all three estimators collapse
/// to the model-based `R⁻¹` (`R⁻¹SR⁻¹ = R⁻¹RR⁻¹ = R⁻¹`, and `S⁻¹ = R⁻¹`). This
/// is the asymptotic behaviour at the MLE of a correctly-specified model.
#[test]
fn test_combine_covariance_collapses_when_s_equals_r() {
    let l = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.5, 1.3]);
    let r = l.transpose() * &l; // SPD
    let r_inv = invert_psd_with_floor(&r).expect("R PD").inverse;
    for m in [CovarianceMethod::Hessian, CovarianceMethod::CrossProduct, CovarianceMethod::Sandwich]
    {
        let cov = combine_covariance(m, r_inv.clone(), &r, &[CoordUnits::Dimensionless; 2])
            .unwrap_or_else(|| panic!("{m:?} should produce a covariance"));
        assert_mat_close(&cov, &r_inv, 1e-9, &format!("{m:?} with S=R"));
    }
}

/// With `S ≠ R`, the sandwich is exactly `R⁻¹ S R⁻¹`.
#[test]
fn test_combine_covariance_sandwich_matches_explicit_product() {
    let l = DMatrix::from_row_slice(2, 2, &[1.7, 0.0, 0.3, 1.1]);
    let r = l.transpose() * &l;
    let r_inv = invert_psd_with_floor(&r).expect("R PD").inverse;
    let s = DMatrix::from_row_slice(2, 2, &[3.0, 0.4, 0.4, 2.0]);
    let sandwich = combine_covariance(
        CovarianceMethod::Sandwich,
        r_inv.clone(),
        &s,
        &[CoordUnits::Dimensionless; 2],
    )
    .expect("sandwich");
    let expected = &r_inv * &s * &r_inv;
    assert_mat_close(&sandwich, &expected, 1e-12, "sandwich = R⁻¹SR⁻¹");
    // Sandwich must stay symmetric (S and R⁻¹ are symmetric).
    assert_mat_close(&sandwich, &sandwich.transpose(), 1e-12, "sandwich symmetric");
}

/// A rank-deficient `S` (here a single score's outer product) is singular, so
/// `S⁻¹` (cross-product) is unavailable — but the sandwich, which never
/// inverts `S`, is still defined.
#[test]
fn test_combine_covariance_singular_s() {
    let l = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.2, 1.0]);
    let r = l.transpose() * &l;
    let r_inv = invert_psd_with_floor(&r).expect("R PD").inverse;
    let g = DVector::from_column_slice(&[1.0, 2.0]);
    let s_rank1 = &g * g.transpose(); // rank-1, singular 2×2
    assert!(
        combine_covariance(
            CovarianceMethod::CrossProduct,
            r_inv.clone(),
            &s_rank1,
            &[CoordUnits::Dimensionless; 2]
        )
        .is_none(),
        "S⁻¹ must report singular S"
    );
    assert!(
        combine_covariance(
            CovarianceMethod::Sandwich,
            r_inv,
            &s_rank1,
            &[CoordUnits::Dimensionless; 2]
        )
        .is_some(),
        "sandwich must tolerate rank-deficient S"
    );
}

/// A near-singular symmetric matrix with one tiny-negative eigenvalue
/// (the exact failure mode reported in issue #129) is regularised: the
/// helper flags the clip and returns a PD inverse with positive
/// diagonals — what the old code rejected as "negative diagonal".
#[test]
fn test_invert_psd_with_floor_clips_negative_eigenvalue() {
    // H = Q diag(λ) Qᵀ with λ = [1.0, 0.5, -1e-9]. The tiny-negative
    // eigenvalue is the kind of FD noise the issue calls out.
    let q = {
        // Any orthogonal 3×3 will do. Use a Householder reflector built
        // from v = (1, 1, 1)/√3:  Q = I - 2 v vᵀ.
        let v = DVector::from_column_slice(&[1.0, 1.0, 1.0]) / (3.0_f64).sqrt();
        let mut m = DMatrix::<f64>::identity(3, 3);
        m -= 2.0 * &v * v.transpose();
        m
    };
    let lambdas = DMatrix::from_diagonal(&DVector::from_column_slice(&[1.0, 0.5, -1e-9]));
    let h = &q * lambdas * q.transpose();

    let r = invert_psd_with_floor(&h).expect("near-PD input must regularise");
    assert_eq!(r.n_clipped, 1, "exactly one eigenvalue should clip");
    assert!(
        r.min_eigenvalue < 0.0 && r.min_eigenvalue.abs() < 1e-6,
        "min_eigenvalue should record the raw (pre-clip) value: {:.3e}",
        r.min_eigenvalue
    );

    // Inverse is PD ⇒ all diagonal entries positive. This is the assertion
    // the old neg-diag check used to fail on for the warfarin FD Hessian.
    for i in 0..3 {
        assert!(
            r.inverse[(i, i)] > 0.0,
            "regularised inverse diag[{i}] = {:.3e} should be positive",
            r.inverse[(i, i)]
        );
    }
    // Inverse is also numerically symmetric.
    for i in 0..3 {
        for j in i + 1..3 {
            assert!(
                (r.inverse[(i, j)] - r.inverse[(j, i)]).abs() < 1e-12,
                "inverse not symmetric at ({i},{j})",
            );
        }
    }
}

/// Hopelessly indefinite input (all eigenvalues ≤ 0) returns None. Because
/// the eigenvalues are finite, `compute_covariance` surfaces this as
/// `CovarianceStepResult::FailedNonPd` — carrying the eigenvalue-list warning
/// and a usable fallback proposal — rather than `Unusable`.
#[test]
fn test_invert_psd_with_floor_rejects_negative_definite() {
    let h = DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, -2.0]);
    assert!(invert_psd_with_floor(&h).is_none());
    // The eigenvalues are finite, so the fallback path is taken (not Unusable):
    // extract_eigenvalues succeeds and the proposal is all-finite and PD.
    let eigs = extract_eigenvalues(&h).expect("finite eigenvalues");
    assert!(eigs.iter().all(|e| e.is_finite()));
    let proposal =
        build_non_pd_fallback_proposal(&h, &[0, 1], 2, 4.0, &[CoordUnits::Dimensionless; 2]);
    assert!(
        proposal.iter().all(|v| v.is_finite()),
        "fallback proposal must be finite for a finite non-PD Hessian"
    );
}

/// extract_eigenvalues returns eigenvalues sorted descending and returns None
/// for inputs with non-finite entries.
#[test]
fn test_extract_eigenvalues_sorts_descending() {
    let h = DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, -2.0]);
    let ev = extract_eigenvalues(&h).expect("finite eigenvalues for this input");
    assert_eq!(ev.len(), 2);
    assert!(ev[0] >= ev[1], "eigenvalues must be sorted descending");
    assert!(ev.iter().all(|&e| e < 0.0), "both eigenvalues must be negative");
}

/// format_non_pd_warning produces a message with the expected structure and
/// includes the eigenvalue list.
#[test]
fn test_format_non_pd_warning_structure() {
    let ev = vec![8.4, 2.1, 0.3, -0.01];
    let msg = format_non_pd_warning(&ev);
    assert!(msg.contains("Hessian is not positive definite"), "message must flag non-PD Hessian");
    assert!(msg.contains("Eigenvalues:"), "message must include eigenvalue list");
    assert!(
        msg.contains("SE estimates not available"),
        "message must indicate SEs are unavailable"
    );
    // Most-negative eigenvalue appears in the output.
    assert!(msg.contains("-0.0100"), "negative eigenvalue must appear: {msg}");
}

/// extract_eigenvalues returns None when the matrix contains a NaN entry.
#[test]
fn test_extract_eigenvalues_none_on_nan() {
    let mut h = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
    h[(0, 0)] = f64::NAN;
    assert!(extract_eigenvalues(&h).is_none(), "NaN entry must cause None return");
}

/// extract_eigenvalues returns None — rather than panicking — for a 0x0 matrix.
///
/// A model with no random effects has a 0x0 Omega, and the non-finite-objective diagnostic
/// in `compute_covariance` inspects exactly that matrix when a fit has already gone wrong.
/// `nalgebra`'s `SymmetricEigen::new` panics on an empty input, so before this guard an
/// `n_eta = 0` fit whose objective went non-finite aborted with "Unable to compute the
/// symmetric tridiagonal decomposition of an empty matrix" instead of reporting the
/// objective. Both conjuncts are required to reach it — measured: `n_eta = 1` with a
/// non-finite objective returns the `1e20` sentinel and does not panic, and `n_eta = 0`
/// with a finite objective never enters this branch.
#[test]
fn test_extract_eigenvalues_none_on_empty_matrix() {
    let h: DMatrix<f64> = DMatrix::zeros(0, 0);
    assert!(extract_eigenvalues(&h).is_none(), "a 0x0 matrix must return None, not panic");
}

/// packed_param_label decodes the lower-triangular block-omega index correctly.
/// Packing order (column-major lower triangle): (0,0), (1,0), (1,1).
/// With n_theta=2, packed_idx=3 → omega_idx=1 → (row=1, col=0).
#[test]
fn test_packed_param_label_block_omega() {
    use crate::types::{OmegaMatrix, SigmaVector};
    let mut mat = DMatrix::zeros(2, 2);
    mat[(0, 0)] = 0.04;
    mat[(1, 1)] = 0.04;
    mat[(0, 1)] = 0.01;
    mat[(1, 0)] = 0.01;
    let free_mask = DMatrix::from_element(2, 2, true);
    let omega = OmegaMatrix::from_matrix_with_mask(
        mat,
        vec!["ETA_CL".into(), "ETA_V".into()],
        false,
        free_mask,
    );
    let template = ModelParameters {
        omega_fixed: vec![false, false, false],
        sigma: SigmaVector { values: vec![0.1], names: vec!["ERR".into()] },
        ..crate::types::test_helpers::bare_params(omega)
    };

    // n_theta=2, so: idx=2 → omega[ETA_CL, ETA_CL], idx=3 → omega[ETA_V, ETA_CL] (off-diag),
    // idx=4 → omega[ETA_V, ETA_V].
    let label_diag = packed_param_label(2, &template);
    assert_eq!(label_diag, "omega[ETA_CL, ETA_CL]", "diagonal 0,0");

    let label_off = packed_param_label(3, &template);
    assert_eq!(label_off, "omega[ETA_V, ETA_CL]", "off-diagonal 1,0");

    let label_diag2 = packed_param_label(4, &template);
    assert_eq!(label_diag2, "omega[ETA_V, ETA_V]", "diagonal 1,1");
}

/// `format_non_pd_warning` is a pure formatting function: it embeds whatever
/// eigenvalue list it receives, regardless of sign. This test exercises the
/// fixed-4 and scientific-3 branches of `fmt_eig` without needing an actual
/// non-PD Hessian.
///
/// Note: in production `format_non_pd_warning` is only reached when
/// `invert_psd_with_floor` returns `None` (all eigenvalues ≤ 0), so the
/// "all-positive" input below is a formatter unit test, not a semantic one.
#[test]
fn test_format_non_pd_warning_all_positive() {
    let ev = vec![5.0, 0.01, 1e-9];
    let msg = format_non_pd_warning(&ev);
    assert!(
        msg.contains("Hessian is not positive definite"),
        "message must flag non-PD Hessian even for all-positive inputs: {msg}"
    );
    assert!(msg.contains("5.0000"), "largest eigenvalue in output: {msg}");
    assert!(msg.contains("0.0100"), "medium eigenvalue in output: {msg}");
    // Tiny eigenvalue formatted in scientific notation.
    assert!(msg.contains("e-"), "tiny eigenvalue in scientific: {msg}");
}

/// packed_param_label — sigma[1] and sigma[2] paths (1-indexed by convention).
#[test]
fn test_packed_param_label_sigma() {
    use crate::types::SigmaVector;
    // n_theta=1 (diagonal omega), n_omega=1 (diagonal), n_sigma=2
    let template = ModelParameters {
        theta: vec![5.0],
        theta_names: vec!["CL".into()],
        theta_lower: vec![0.1],
        theta_upper: vec![50.0],
        theta_fixed: vec![false],
        sigma: SigmaVector { values: vec![0.1, 0.2], names: vec!["ADD".into(), "PROP".into()] },
        sigma_fixed: vec![false, false],
        ..crate::types::test_helpers::bare_params(crate::types::OmegaMatrix::from_diagonal(
            &[0.04],
            vec!["ETA_CL".into()],
        ))
    };
    // packed layout: [theta(0), omega(1), sigma(2), sigma(3)]
    assert_eq!(packed_param_label(2, &template), "sigma[1]");
    assert_eq!(packed_param_label(3, &template), "sigma[2]");
}

/// packed_param_label — kappa[1] path (IOV diagonal omega).
#[test]
fn test_packed_param_label_kappa() {
    use crate::types::SigmaVector;
    let template = ModelParameters {
        theta: vec![5.0],
        theta_names: vec!["CL".into()],
        theta_lower: vec![0.1],
        theta_upper: vec![50.0],
        theta_fixed: vec![false],
        sigma: SigmaVector { values: vec![0.1], names: vec!["ERR".into()] },
        omega_iov: Some(crate::types::OmegaMatrix::from_diagonal(&[0.02], vec!["KAPPA_CL".into()])),
        kappa_fixed: vec![false],
        ..crate::types::test_helpers::bare_params(crate::types::OmegaMatrix::from_diagonal(
            &[0.04],
            vec!["ETA_CL".into()],
        ))
    };
    // packed layout: [theta(0), omega(1), sigma(2), kappa(3)]
    assert_eq!(packed_param_label(3, &template), "kappa[1]");
}

/// invert_psd_with_floor severity thresholds: 1-of-3 clipped → pct=33 → "minor".
#[test]
fn test_regularization_severity_minor() {
    // Build a matrix with exactly one eigenvalue near-zero so exactly 1 of 3 is clipped.
    // Diagonal 3×3: eigenvalues are the diagonal entries.
    let h = DMatrix::from_diagonal(&nalgebra::DVector::from_row_slice(&[
        1.0, 1.0, 1e-20, // this one will be clipped
    ]));
    let r = invert_psd_with_floor(&h).expect("should succeed");
    assert_eq!(r.n_clipped, 1, "exactly one eigenvalue should be clipped");
    // pct = 1*100/3 = 33 → "minor" threshold
    let pct = r.n_clipped * 100 / 3;
    assert_eq!(pct, 33, "33% → minor severity bucket");
}

/// fd_hessian_step = 0.0 triggers Unusable early return in compute_covariance.
#[test]
fn test_compute_covariance_invalid_eps() {
    use crate::types::{FitOptions, OmegaMatrix, SigmaVector};
    let model = make_model();
    let population = make_population(1);
    let template = ModelParameters {
        theta_names: vec!["CL".into(), "V".into()],
        theta_lower: vec![0.1, 1.0],
        theta_fixed: vec![false, false],
        sigma: SigmaVector { values: vec![0.1], names: vec!["ERR".into()] },
        kappa_fixed: vec![],
        ..crate::types::test_helpers::bare_params(OmegaMatrix::from_diagonal(
            &[0.04],
            vec!["ETA_CL".into()],
        ))
    };
    let x_hat: Vec<f64> = vec![5.0_f64.ln(), 50.0_f64.ln(), 0.04_f64.sqrt().ln(), 0.1_f64.ln()];
    let eta_hats = vec![nalgebra::DVector::zeros(1)];
    let h_mats = vec![DMatrix::zeros(1, 1)];
    let kappas = vec![vec![]];
    let mut opts = FitOptions::default();
    opts.fd_hessian_step = 0.0;

    let result = compute_covariance(
        &x_hat,
        &template,
        &model,
        &population,
        &eta_hats,
        &h_mats,
        &kappas,
        &opts,
    );
    assert!(matches!(result, CovarianceStepResult::Unusable(_)), "eps=0.0 must return Unusable");
    if let CovarianceStepResult::Unusable(msg) = result {
        assert!(msg.contains("fd_hessian_step"), "message names the option: {msg}");
    }
}

/// A cancel flag set during the covariance step short-circuits the
/// finite-difference Hessian loop and returns `Unusable` (cooperative abort)
/// instead of running the perturbed-point sweep to completion. `verbose` is
/// on so the drained points also exercise the progress reporter's closure.
#[test]
fn test_compute_covariance_cancelled() {
    use crate::cancel::CancelFlag;
    use crate::types::FitOptions;
    let model = make_model();
    // Same near-optimum synthetic data as the reconverged-FD test, so the
    // base OFV is finite and the function reaches the (short-circuited)
    // Hessian loop rather than failing earlier.
    let mut population = make_population(8);
    for s in &mut population.subjects {
        s.observations = vec![1.80967, 1.34064, 0.89866];
    }
    let mut template = model.default_params.clone();
    template.omega_fixed = vec![true];
    template.sigma_fixed = vec![true];
    let x = pack_params(&template);

    let n_subj = 8;
    let n_eta = 1;
    let n_obs = 3;
    let eta_hats: Vec<DVector<f64>> = (0..n_subj).map(|_| DVector::zeros(n_eta)).collect();
    let h_matrices: Vec<DMatrix<f64>> =
        (0..n_subj).map(|_| DMatrix::from_element(n_obs, n_eta, 0.1)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![]; n_subj];

    let flag = CancelFlag::new();
    flag.cancel(); // pre-cancel: every perturbed point short-circuits

    let mut options = FitOptions::default();
    options.interaction = true; // FOCEI → analytical FD Hessian path
    options.verbose = true; // also drive the progress reporter closure
    options.cancel = Some(flag);

    let result = compute_covariance(
        &x,
        &template,
        &model,
        &population,
        &eta_hats,
        &h_matrices,
        &kappas,
        &options,
    );
    // A cancelled step must be `Unusable` and name the cancellation — never
    // `Success`/`FailedNonPd`. A single `matches!` assertion keeps the
    // not-supposed-to-happen variants from becoming dead (uncoverable) arms.
    assert!(
        matches!(&result, CovarianceStepResult::Unusable(msg) if msg.contains("cancelled")),
        "cancelled covariance must be Unusable(cancelled)"
    );
}

/// `assemble_score_cross_product` honours the cancel flag: each subject's
/// score short-circuits to a zero vector, so the assembled S-matrix is
/// all-zero and finite (no panic). The caller discards it via the
/// post-assembly cancel bail in `compute_covariance`.
#[test]
fn test_assemble_score_cross_product_cancelled() {
    use crate::cancel::CancelFlag;
    use crate::types::FitOptions;
    let model = make_model();
    let population = make_population(4);
    let template = model.default_params.clone();
    let x = pack_params(&template);
    let bounds = compute_bounds(&template);

    let n_subj = 4;
    let n_eta = 1;
    let eta_hats: Vec<DVector<f64>> = (0..n_subj).map(|_| DVector::zeros(n_eta)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![]; n_subj];
    let free_idx: Vec<usize> = (0..x.len()).collect();

    let flag = CancelFlag::new();
    flag.cancel();
    let mut options = FitOptions::default();
    options.cancel = Some(flag);

    let (s, _) = assemble_score_cross_product(
        &x,
        &template,
        &model,
        &population,
        &eta_hats,
        &kappas,
        &bounds,
        &options,
        &free_idx,
        None,
    )
    .expect("cancelled score assembly returns a discarded zero matrix");
    assert!(s.iter().all(|v| v.is_finite()), "cancelled S must be finite");
    assert!(
        s.iter().all(|v| *v == 0.0),
        "cancelled S must be all-zero (per-subject scores short-circuited)"
    );
}

/// Empty matrix is a valid zero-dimensional input (all-FIX parameter
/// case). Returns a 0×0 inverse without clipping.
#[test]
fn test_invert_psd_with_floor_empty() {
    let r = invert_psd_with_floor(&DMatrix::<f64>::zeros(0, 0)).expect("0×0 input must succeed");
    assert_eq!(r.inverse.nrows(), 0);
    assert_eq!(r.n_clipped, 0);
}

// ── detect_stagnation: NLopt stagnation-guard unit tests ─────────────────

/// Build a minimal `NloptState` for `detect_stagnation` unit tests.
/// The non-stagnation fields (`cached_etas`, `cached_h_mats`, `prev_x`)
/// are left empty because `detect_stagnation` reads only the
/// `*_evals` / `*_improvement` / `stagnation_stopped` fields.
fn fresh_state() -> NloptState {
    NloptState {
        cached_etas: Vec::new(),
        cached_etas_kind: PrevEtas::Placeholder,
        kappa_seeded: Vec::new(),
        cached_h_mats: Vec::new(),
        cached_etas_by_class: Vec::new(),
        best_ofv: 0.0,
        n_evals: 0,
        n_grad_evals: 0,
        prev_x: Vec::new(),
        last_improvement_eval: 0,
        best_at_last_improvement: f64::INFINITY,
        recent_steps: std::collections::VecDeque::new(),
        stagnation_stopped: false,
        vetoed_at_best_ofv: None,
        latch_overrode_veto: false,
        salvage_guard: SalvageGuardState::new(SalvageGuardPolicy::Off),
        pred_jac: None,
        pred_anchor: Vec::new(),
        seed_hessians: None,
    }
}

/// `detect_stagnation(enabled=false)` is a no-op: it never latches, never
/// fires, even after a window of zero improvement.  Replaces the
/// end-to-end `stagnation_guard_toggle_runs_to_natural_termination` test
/// (removed from `tests/new_optimizers.rs`), which became unreliable
/// after SLSQP's own xtol fires before the guard window elapses on the
/// warfarin example (both guard-on and guard-off now exit at exactly
/// 100 evals via NLopt `XtolReached`, so the e2e toggle comparison no
/// longer discriminates).
#[test]
fn test_detect_stagnation_disabled_never_fires() {
    let mut state = fresh_state();
    state.best_ofv = -100.0;
    state.best_at_last_improvement = -100.0;
    // Far past the stagnation window (n=7 → window = max(3*8, 50) = 50)
    // with zero improvement: still must not fire when disabled.
    for n_evals in 0..200 {
        state.n_evals = n_evals;
        assert!(
            !detect_stagnation(&mut state, 7, false, false, || false),
            "enabled=false must never fire (n_evals={n_evals})"
        );
    }
    assert!(!state.stagnation_stopped, "disabled path must not latch `stagnation_stopped`");
}

/// `detect_stagnation(enabled=true)` fires once `n_evals - last_improvement`
/// reaches the stagnation window and latches sticky thereafter.
#[test]
fn test_detect_stagnation_enabled_fires_at_window_and_latches() {
    let mut state = fresh_state();
    state.best_ofv = -100.0;
    state.best_at_last_improvement = -100.0; // identical → no improvement
    state.last_improvement_eval = 0;

    let n = 7usize;
    let window = (3 * (n + 1)).max(50); // = 50

    // Within the window, no firing.
    for n_evals in 1..window {
        state.n_evals = n_evals;
        assert!(
            !detect_stagnation(&mut state, n, true, false, || false),
            "must not fire inside window (n_evals={n_evals}, window={window})"
        );
        assert!(!state.stagnation_stopped);
    }

    // At the window, fires and latches.
    state.n_evals = window;
    assert!(
        detect_stagnation(&mut state, n, true, false, || false),
        "must fire at window (n_evals={window})"
    );
    assert!(state.stagnation_stopped, "first firing must latch `stagnation_stopped`");

    // Latched: subsequent calls keep returning `true` without re-checking
    // the window arithmetic.  Drop n_evals well below the window to prove
    // the short-circuit is on `stagnation_stopped`, not on the counter.
    state.n_evals = 1;
    assert!(
        detect_stagnation(&mut state, n, true, false, || false),
        "latched state must stay sticky-true regardless of n_evals"
    );
}

/// `detect_stagnation` resets the improvement counter when OFV moves down
/// by more than the 1e-3 threshold — so a long run of fruitful descent
/// never triggers the guard.
#[test]
fn test_detect_stagnation_resets_on_improvement() {
    let mut state = fresh_state();
    state.best_ofv = -100.0;
    state.best_at_last_improvement = -100.0;
    state.last_improvement_eval = 0;

    let n = 7usize;
    // Walk almost up to the window with zero improvement…
    state.n_evals = 49;
    assert!(!detect_stagnation(&mut state, n, true, false, || false));

    // …then improve OFV by > 1e-3.  Improvement must reset the
    // last-improvement counter so the next 50 evals start fresh.
    state.best_ofv = -100.5;
    state.n_evals = 50;
    assert!(
        !detect_stagnation(&mut state, n, true, false, || false),
        "improvement must reset the counter"
    );
    assert_eq!(
        state.last_improvement_eval, 50,
        "last_improvement_eval must advance to the improving eval"
    );
    assert_eq!(
        state.best_at_last_improvement, -100.5,
        "best_at_last_improvement must update to the new best"
    );

    // Now we need another full window of zero improvement before firing.
    state.n_evals = 99;
    assert!(!detect_stagnation(&mut state, n, true, false, || false));
    state.n_evals = 100;
    assert!(detect_stagnation(&mut state, n, true, false, || false));
}

/// Improvement *below* the 1e-3 threshold counts as stagnation — the
/// guard is deliberately noise-tolerant.  Without this, OFV noise of a
/// few ULPs would constantly reset the counter and the guard would
/// never fire.
#[test]
fn test_detect_stagnation_subthreshold_improvement_does_not_reset() {
    let mut state = fresh_state();
    state.best_ofv = -100.0;
    state.best_at_last_improvement = -100.0;
    state.last_improvement_eval = 0;

    let n = 7usize;
    // Improve OFV by 5e-4 — below the 1e-3 threshold.  Counter must
    // NOT reset.
    state.best_ofv = -100.0005;
    state.n_evals = 25;
    assert!(!detect_stagnation(&mut state, n, true, false, || false));
    assert_eq!(
        state.last_improvement_eval, 0,
        "sub-threshold improvement must not advance the counter"
    );

    // 50 evals after the original last_improvement_eval (= 0), it fires.
    state.n_evals = 50;
    assert!(detect_stagnation(&mut state, n, true, false, || false));
}

/// Both windows, on both sides of each floor (#1530).
#[test]
fn test_stagnation_window_sizes() {
    // Long: 3*(n+1) floored at 50.
    assert_eq!(stagnation_window(7, false), 50);
    assert_eq!(stagnation_window(20, false), 63);
    // Short: n+1 floored at 10.
    assert_eq!(stagnation_window(7, true), 10);
    assert_eq!(stagnation_window(20, true), 21);
}

/// #2597: the window is sized in the coordinates the optimizer can move. The issue's model —
/// 9 θ, a `2 × 2` `block_omega` beside four diagonal ω (two `0 FIX`), four σ — packs 34
/// coordinates (the 6 × 6 lower triangle is 21) of which 18 are free, so its short window was
/// 35 evaluations instead of 19. This fixture has the same Ω and a `FIX` θ, with two σ: the 14
/// structural-zero Cholesky entries off the block, the two `FIX` diagonals and the `FIX` θ are
/// held at `lower == upper`. Dies if the dimension counts held coordinates again.
#[test]
fn stagnation_window_is_sized_in_free_coordinates() {
    let src = "[parameters]\n\
        theta T1(1.0, 0.01, 100.0)\n  theta T2(1.0, 0.01, 100.0)\n\
        theta T3(1.0, 0.01, 100.0)\n  theta T4(1.0, 0.01, 100.0)\n\
        theta T5(1.0, 0.01, 100.0)\n  theta T6(1.0, 0.01, 100.0)\n\
        theta T7(1.0, 0.01, 100.0)\n  theta T8(1.0, 0.01, 100.0)\n\
        theta T9(1.0, 0.5, 2.0) FIX\n\
        block_omega (E1, E2) = [0.2, 0.05, 0.2]\n\
        omega E3 ~ 0.1\n  omega E4 ~ 0.1\n  omega E5 ~ 0 FIX\n  omega E6 ~ 0 FIX\n\
        sigma S1 ~ 0.2 (sd)\n  sigma S2 ~ 0.1 (sd)\n\
        [individual_parameters]\n\
        CL = T1 * T9 * exp(E1)\n  V = T2 * T6 * exp(E2)\n  KA = T3 * exp(E3 + E6)\n\
        Q = T4 * T7 * exp(E4)\n  V2 = T5 * T8 * exp(E5)\n\
        [structural_model]\n  pk two_cpt_oral(cl=CL, v1=V, q=Q, v2=V2, ka=KA)\n\
        [error_model]\n  DV ~ combined(S1, S2)\n";
    // The packed layout of a model that carries `0 FIX` diagonals (#3150: the parser would drop them).
    let _keep = crate::parser::model_parser::KeepZeroFixEtas::on();
    let model = crate::parser::model_parser::parse_model_string(src).expect("model parses");
    let start = pack_with_bounds(&model.default_params);
    assert_eq!(start.packed.len(), 9 + 21 + 2, "every packed coordinate");
    // 8 free θ + the block's 3 entries + 2 free diagonals + 2 σ.
    assert_eq!(stagnation_dimension(&start.fixed), 15);
    assert_eq!(stagnation_window(stagnation_dimension(&start.fixed), true), 16);
    assert_eq!(stagnation_window(start.packed.len(), true), 33, "the padded window");
}

/// The short window needs all three parts of its gate: a gradient optimizer,
/// unreachable stops (not Laplace/AGQ), and a significant feasible improvement *after*
/// the first feasible eval (#1530).
#[test]
fn test_use_short_stagnation_window_gate() {
    for algo in [nlopt::Algorithm::Lbfgs, nlopt::Algorithm::Slsqp, nlopt::Algorithm::Mma] {
        assert!(use_short_stagnation_window(algo, false, 2), "{algo:?} after descent");
        // Feasible eval 1 only sets the baseline; 0 = no feasible eval yet.
        assert!(!use_short_stagnation_window(algo, false, 1), "{algo:?} at init");
        assert!(!use_short_stagnation_window(algo, false, 0), "{algo:?} before any");
        // Reachable xtol/ftol stops (Laplace/AGQ) are left to do their job.
        assert!(!use_short_stagnation_window(algo, true, 2), "{algo:?} with reachable stops");
    }
    // BOBYQA's interpolation rebuilds legitimately run flat: never short.
    assert!(!use_short_stagnation_window(nlopt::Algorithm::Bobyqa, false, 30));
}

/// The reachable-stops predicate is the quadrature dispatch: Laplace and FOCEI with
/// `n_agq > 1` have reachable stops; plain FOCE/FOCEI do not.
#[test]
fn test_gradient_run_has_reachable_stops() {
    let with = |method, n_agq| FitOptions { method, n_agq, ..FitOptions::default() };
    assert!(!gradient_run_has_reachable_stops(&with(EstimationMethod::FoceI, 1)));
    assert!(!gradient_run_has_reachable_stops(&with(EstimationMethod::Foce, 1)));
    assert!(gradient_run_has_reachable_stops(&with(EstimationMethod::FoceI, 3)));
    assert!(gradient_run_has_reachable_stops(&with(EstimationMethod::Laplace, 1)));
}

/// With the short window, `detect_stagnation` fires at `last_improvement + (n+1).max(10)`,
/// not one eval sooner, while the long window is still open (#1530).
#[test]
fn test_detect_stagnation_short_window_fires_early() {
    let n = 9usize; // clofarabine_brooks: 9 packed parameters → short window 10
    let mut short = fresh_state();
    short.best_ofv = -100.0;
    short.best_at_last_improvement = -100.0;
    short.last_improvement_eval = 30;
    let mut long = fresh_state();
    long.best_ofv = -100.0;
    long.best_at_last_improvement = -100.0;
    long.last_improvement_eval = 30;

    short.n_evals = 39;
    assert!(!detect_stagnation(&mut short, n, true, true, || false));
    short.n_evals = 40;
    assert!(detect_stagnation(&mut short, n, true, true, || false));
    assert!(short.stagnation_stopped);

    long.n_evals = 40;
    assert!(!detect_stagnation(&mut long, n, true, false, || false));
    assert!(!long.stagnation_stopped);
}

/// `(ofv, scaled step norm)` per eval of the `clofarabine_brooks` FOCEI / `nlopt_lbfgs`
/// fit from #1530, read from its `optimizer_trace` on main `2e04abba` (`NA` steps as 0).
/// 61 evals, every one feasible, 9 packed parameters. Flat to 0.0014 from eval 30; the
/// fit ran to eval 61 and an NLopt line-search failure.
const CLOFARABINE_TRACE: [(f64, f64); 61] = [
    (17990.667633, 0.0),
    (18459.283108, 1.134849),
    (17976.589768, 1.123500),
    (19157.512025, 1.869058),
    (18113.645072, 1.480319),
    (17920.132433, 0.290089),
    (17894.007167, 0.044576),
    (17832.506699, 0.275337),
    (17808.607629, 0.048530),
    (17792.214995, 0.113916),
    (17790.841382, 0.031535),
    (17793.521502, 0.105289),
    (17789.336208, 0.063489),
    (17787.553795, 0.040820),
    (17786.172738, 0.041357),
    (17784.412186, 0.073424),
    (17925.745383, 0.539693),
    (17783.614723, 0.485724),
    (17781.381487, 0.074410),
    (17783.518788, 0.070670),
    (17780.778915, 0.048350),
    (17780.429143, 0.040987),
    (17780.226663, 0.013838),
    (17779.413337, 0.113517),
    (17778.970408, 0.072937),
    (17778.742839, 0.031301),
    (17778.314832, 0.124304),
    (17777.781459, 0.075016),
    (17777.286086, 0.175438),
    (17777.280048, 0.011104),
    (17777.280108, 0.000798),
    (17777.280081, 0.000694),
    (17777.280028, 0.000099),
    (17777.282205, 0.010758),
    (17777.280067, 0.009100),
    (17777.280070, 0.001300),
    (17777.280014, 0.000326),
    (17777.280091, 0.001059),
    (17777.280049, 0.000860),
    (17777.279989, 0.000177),
    (17777.279942, 0.000751),
    (17777.279791, 0.001947),
    (17777.279493, 0.004020),
    (17777.279269, 0.001119),
    (17777.278695, 0.002336),
    (17777.279003, 0.001471),
    (17777.278885, 0.001410),
    (17777.278700, 0.000060),
    (17777.278695, 0.000001),
    (17777.278695, 0.000000),
    (25802.815749, 1.088310),
    (17777.994920, 1.077427),
    (17777.279024, 0.010774),
    (17777.279008, 0.000103),
    (17777.278707, 0.000006),
    (17777.278696, 0.000000),
    (17777.278695, 0.000000),
    (17777.278695, 0.000000),
    (17777.278695, 0.000000),
    (17777.278695, 0.000000),
    (17777.278695, 0.0),
];

/// As [`CLOFARABINE_TRACE`], for `examples/bioavailability.ferx` on
/// `data/bioavailability.csv` (7 packed parameters, 126 evals). Evals 71–83 sit at
/// 648.8203 while the L-BFGS line search expands off a saddle (step 3e-6 → 1.4,
/// ×2.7 per eval); eval 84 then starts a 1.48-unit descent to 647.3434.
const BIOAVAILABILITY_TRACE: [(f64, f64); 126] = [
    (7194954.375378, 0.0),
    (24603.218200, 0.651129),
    (2388.845089, 3.387715),
    (4405.265301, 1.256067),
    (1250.926264, 0.492779),
    (1254.062244, 0.157309),
    (1234.682589, 0.077346),
    (1218.987599, 0.078114),
    (1195.982797, 0.353085),
    (1192.868004, 0.069534),
    (1192.535864, 0.008502),
    (1191.571728, 0.053948),
    (1189.392841, 0.063636),
    (1175.039467, 0.818094),
    (1174.712194, 0.721230),
    (1164.380941, 0.099467),
    (1157.766975, 0.603248),
    (1107.699257, 2.729534),
    (28751.057789, 1.437420),
    (2283.534362, 0.756844),
    (1131.131055, 0.536730),
    (1104.543113, 0.109858),
    (1103.546663, 0.012976),
    (1103.261876, 0.006934),
    (1101.605027, 0.048923),
    (1097.969187, 0.121442),
    (1085.897735, 0.422991),
    (1067.307502, 0.605056),
    (56964667.362342, 1.640905),
    (313533.178793, 0.643596),
    (8735.498316, 0.442285),
    (1260.760855, 0.308131),
    (1024.330384, 0.145518),
    (1020.377795, 0.021776),
    (1016.926778, 0.067611),
    (1013.793945, 0.020275),
    (1009.515136, 0.040843),
    (993.491882, 0.176862),
    (988.073641, 0.199732),
    (981.293780, 0.222371),
    (889.391145, 2.144753),
    (815.389083, 1.103504),
    (229143.294360, 2.347156),
    (8842.837808, 1.103094),
    (1070.502832, 0.814383),
    (811.613393, 0.365302),
    (808.445836, 0.031705),
    (772.984511, 1.130481),
    (52214533.142078, 1.482683),
    (363943.632393, 0.588146),
    (10873.786644, 0.404851),
    (1068.795239, 0.284761),
    (739.921721, 0.135451),
    (736.163907, 0.015004),
    (720.307787, 0.077882),
    (9185.797556, 1.062082),
    (969.430221, 0.653822),
    (700.981181, 0.291883),
    (696.966697, 0.032153),
    (696.372999, 0.005170),
    (670.746106, 0.254412),
    (656.239799, 0.389544),
    (970110.895780, 1.661986),
    (1904.154253, 0.942657),
    (692.914624, 0.321838),
    (653.596792, 0.223161),
    (651.402145, 0.077124),
    (649.231194, 0.035006),
    (648.832486, 0.015209),
    (648.820380, 0.007231),
    (648.820316, 0.000349),
    (648.820316, 0.000003),
    (648.820316, 0.000006),
    (648.820316, 0.000027),
    (648.820316, 0.000068),
    (648.820316, 0.000200),
    (648.820314, 0.000535),
    (648.820311, 0.001449),
    (648.820302, 0.003866),
    (648.820278, 0.010420),
    (648.820211, 0.028893),
    (648.819996, 0.088876),
    (648.817903, 0.459542),
    (648.671826, 1.378626),
    (801.662790, 5.514505),
    (648.370057, 4.963054),
    (20817.263104, 3.522368),
    (648.218840, 3.487144),
    (648.299335, 0.015971),
    (648.174996, 0.009979),
    (648.167436, 0.006270),
    (648.165116, 0.001905),
    (648.089218, 0.208349),
    (647.837089, 0.128936),
    (647.440696, 0.444675),
    (647.503860, 0.294599),
    (647.353521, 0.177406),
    (647.344261, 0.018511),
    (647.343451, 0.002370),
    (647.343445, 0.000415),
    (647.343445, 0.000040),
    (647.343445, 0.000004),
    (647.343446, 0.000001),
    (647.343445, 0.000001),
    (647.343445, 0.000000),
    (647.343445, 0.000000),
    (647.343445, 0.000000),
    (647.343445, 0.000000),
    (647.343446, 0.000025),
    (647.343444, 0.000025),
    (647.343445, 0.000000),
    (647.343444, 0.000000),
    (647.343444, 0.000000),
    (647.343444, 0.000000),
    (647.343444, 0.000000),
    (647.343794, 0.000431),
    (647.343445, 0.000427),
    (647.343445, 0.000004),
    (647.343444, 0.000000),
    (647.343444, 0.000000),
    (647.343444, 0.000000),
    (647.343444, 0.000000),
    (647.343444, 0.000000),
    (647.343444, 0.000000),
    (647.343444, 0.0),
    (647.343444, 0.0),
];

/// As [`CLOFARABINE_TRACE`], for `ferx-testdata/busulfan_shukla/ferx/run1.ferx` (FOCEI with
/// IOV, 13 packed parameters, 84 evals). The last significant improvement is at eval
/// 34; the fit then alternates between two points 1.6e-5 apart with steady steps of
/// ~1e-4 until the long window latched it at eval 84.
const BUSULFAN_TRACE: [(f64, f64); 84] = [
    (39620.376276, 0.0),
    (50582.252303, 1.480839),
    (39727.117463, 0.651783),
    (39154.501232, 0.298220),
    (39615.247888, 0.528136),
    (39117.746573, 0.443170),
    (38960.778761, 0.162857),
    (38568.649254, 0.697336),
    (38456.381201, 0.312746),
    (38307.613137, 0.293622),
    (38383.101434, 0.877396),
    (38196.180863, 0.444121),
    (38146.355340, 0.314339),
    (38126.319009, 0.054384),
    (38115.734341, 0.100069),
    (38066.478737, 0.326709),
    (38064.253253, 0.219353),
    (38049.587441, 0.080372),
    (38044.755060, 0.041977),
    (38038.193804, 0.127458),
    (38037.504646, 0.060224),
    (38036.938234, 0.024123),
    (38036.484800, 0.011203),
    (38036.282389, 0.010758),
    (38035.829021, 0.039463),
    (38035.319956, 0.038455),
    (38034.539306, 0.099171),
    (38034.271978, 0.037982),
    (38034.079359, 0.036486),
    (38033.913445, 0.028963),
    (38033.626548, 0.054934),
    (38033.466518, 0.046241),
    (38033.450479, 0.011248),
    (38033.448854, 0.002655),
    (38033.448380, 0.000860),
    (38033.448411, 0.000204),
    (38033.448375, 0.000188),
    (38033.448394, 0.000380),
    (38033.448369, 0.000307),
    (38033.448388, 0.000200),
    (38033.448366, 0.000184),
    (38033.448382, 0.000225),
    (38033.448363, 0.000202),
    (38033.448382, 0.000182),
    (38033.448362, 0.000169),
    (38033.448380, 0.000179),
    (38033.448361, 0.000166),
    (38033.448378, 0.000167),
    (38033.448359, 0.000156),
    (38033.448376, 0.000160),
    (38033.448358, 0.000150),
    (38033.448374, 0.000159),
    (38033.448357, 0.000149),
    (38033.448373, 0.000146),
    (38033.448356, 0.000138),
    (38033.448371, 0.000140),
    (38033.448355, 0.000133),
    (38033.448370, 0.000134),
    (38033.448354, 0.000127),
    (38033.448369, 0.000129),
    (38033.448353, 0.000123),
    (38033.448368, 0.000124),
    (38033.448352, 0.000118),
    (38033.448368, 0.000119),
    (38033.448351, 0.000114),
    (38033.448367, 0.000115),
    (38033.448351, 0.000111),
    (38033.448367, 0.000111),
    (38033.448350, 0.000107),
    (38033.448366, 0.000107),
    (38033.448349, 0.000104),
    (38033.448366, 0.000104),
    (38033.448349, 0.000101),
    (38033.448366, 0.000101),
    (38033.448349, 0.000098),
    (38033.448365, 0.000098),
    (38033.448348, 0.000096),
    (38033.448365, 0.000096),
    (38033.448348, 0.000094),
    (38033.448365, 0.000094),
    (38033.448347, 0.000091),
    (38033.448365, 0.000092),
    (38033.448347, 0.000090),
    (38033.448365, 0.000089),
];

/// Drive the guard through a recorded trace exactly as the objective closure does —
/// running best, the feasible plateau tracker, the step history, then
/// `detect_stagnation` — and return `(eval, incumbent)` at the latch, if any.
fn replay_stagnation(
    trace: &[(f64, f64)], n: usize, algo: nlopt::Algorithm,
) -> Option<(usize, f64)> {
    let mut state = fresh_state();
    state.best_ofv = f64::INFINITY;
    // (baseline OFV, last significant feasible eval) — the plateau tracker.
    let (mut pt_ofv, mut pt_idx) = (f64::INFINITY, 0usize);
    for (i, &(ofv, step)) in trace.iter().enumerate() {
        let k = i + 1;
        state.n_evals = k;
        state.best_ofv = state.best_ofv.min(ofv);
        if k == 1 || pt_ofv - ofv > PLATEAU_OFV_THRESHOLD {
            pt_ofv = ofv;
            pt_idx = k;
        }
        if stagnation_after_eval(&mut state, n, true, algo, false, pt_idx, step, || false) {
            return Some((k, state.best_ofv));
        }
    }
    None
}

/// The short window stops the spinning `clofarabine_brooks` fit at eval 40, 21 evals
/// early, on an incumbent 0.0013 above the eventual best-seen — the 1e-3 improvement
/// threshold's own resolution. The long window (what BOBYQA gets, and every optimizer
/// got before #1530) does not close inside the recording.
#[test]
fn test_detect_stagnation_replays_clofarabine_plateau() {
    let (at, best) = replay_stagnation(&CLOFARABINE_TRACE, 9, nlopt::Algorithm::Lbfgs)
        .expect("short window must latch");
    assert_eq!(at, 40, "L-BFGS latched at eval {at}");
    let final_best = CLOFARABINE_TRACE.iter().map(|t| t.0).fold(f64::INFINITY, f64::min);
    assert!(best - final_best < 2e-3, "latched incumbent {best} vs eventual best {final_best}");
    assert_eq!(replay_stagnation(&CLOFARABINE_TRACE, 9, nlopt::Algorithm::Bobyqa), None);
}

/// The expansion veto is what keeps the short window off a fit creeping off a
/// saddle. Without it the guard latched `bioavailability` at eval 80 on 648.820 — 1.48
/// OFV units above the optimum it went on to find (measured end to end before the
/// veto existed). With it, the latch waits for the real plateau at 647.3434.
#[test]
fn test_detect_stagnation_replay_does_not_cut_off_saddle_escape() {
    let (at, best) = replay_stagnation(&BIOAVAILABILITY_TRACE, 7, nlopt::Algorithm::Lbfgs)
        .expect("the final plateau must still latch");
    assert!(at > 100, "latched at eval {at}, before the descent that starts at eval 84");
    assert!((best - 647.343444).abs() < 1e-5, "latched incumbent {best}");
}

/// A steady-step tail is not an expansion, so the short window takes it: busulfan
/// latches at eval 48 instead of 84, on an incumbent within 2e-5 of the eventual best.
#[test]
fn test_detect_stagnation_replays_busulfan_steady_tail() {
    let (at, best) = replay_stagnation(&BUSULFAN_TRACE, 13, nlopt::Algorithm::Lbfgs)
        .expect("short window must latch");
    assert_eq!(at, 48, "L-BFGS latched at eval {at}");
    let final_best = BUSULFAN_TRACE.iter().map(|t| t.0).fold(f64::INFINITY, f64::min);
    assert!(best - final_best < 2e-5, "latched incumbent {best} vs eventual best {final_best}");
}

/// Two consecutive ×1.5 growths are an expansion; one, a steady or shrinking tail,
/// or an erratic one is not; nor is a short history, a run of zero steps, or a `NaN`.
#[test]
fn test_step_is_expanding() {
    use std::collections::VecDeque;
    let h = |v: &[f64]| v.iter().copied().collect::<VecDeque<f64>>();
    // bioavailability evals 76–78: 2.00e-4, 5.35e-4, 1.449e-3.
    assert!(step_is_expanding(&h(&[2.00e-4, 5.35e-4, 1.449e-3])));
    // Exactly at the ratio counts; just under it does not, on either ratio.
    assert!(step_is_expanding(&h(&[1.0, 1.5, 2.25])));
    assert!(!step_is_expanding(&h(&[1.0, 1.49, 2.25])));
    assert!(!step_is_expanding(&h(&[1.0, 1.5, 2.24])));
    // busulfan_shukla evals 82–84: steady.
    assert!(!step_is_expanding(&h(&[9.2e-5, 9.0e-5, 8.9e-5])));
    // clofarabine_brooks evals 38–40: erratic.
    assert!(!step_is_expanding(&h(&[1.059e-3, 8.60e-4, 1.77e-4])));
    // From a zero step, growth to a positive one counts; zero to zero does not.
    assert!(step_is_expanding(&h(&[0.0, 1e-6, 1e-5])));
    assert!(!step_is_expanding(&h(&[0.0, 0.0, 0.0])));
    assert!(!step_is_expanding(&h(&[1e-6, 1e-5])));
    assert!(!step_is_expanding(&h(&[1e-6, 1e-5, f64::NAN])));
}

/// Only a stop the stagnation guard forced is re-examined — a `Success`, or a
/// `MaxEvalReached` from a latch on the last permitted eval; a stop NLopt reached on
/// its own stands, and nothing else is upgraded here (#1530).
#[test]
fn test_latched_stop_needs_plateau_check() {
    // (converged, max_eval_reached, latched)
    assert!(latched_stop_needs_plateau_check(true, false, true));
    assert!(latched_stop_needs_plateau_check(false, true, true));
    assert!(!latched_stop_needs_plateau_check(true, false, false));
    assert!(!latched_stop_needs_plateau_check(false, true, false));
    assert!(!latched_stop_needs_plateau_check(false, false, true));
    assert!(!latched_stop_needs_plateau_check(false, false, false));
}

/// #1782: only a BOBYQA *tolerance* stop is polished — `FtolReached`, `XtolReached`,
/// or the bare `Success` its trust radius reaching `rhoend` returns. Each `false` row names a stop
/// the polish must leave alone: a gradient method (whose default stops are the
/// unreachable 1e-12 ones), a spent budget, a bare `Failure` (the plateau check's),
/// a stagnation latch (forced, also the plateau check's), and a cancelled run.
#[test]
fn test_bobyqa_stop_needs_polish() {
    use nlopt::{Algorithm, FailState, SuccessState};
    let ok = |s| Ok((s, 0.0));
    let bob = Algorithm::Bobyqa;
    assert!(bobyqa_stop_needs_polish(bob, &ok(SuccessState::FtolReached), false, false));
    assert!(bobyqa_stop_needs_polish(bob, &ok(SuccessState::XtolReached), false, false));
    // `rho` reaching `rhoend` — BOBYQA's ordinary trust-radius stop.
    assert!(bobyqa_stop_needs_polish(bob, &ok(SuccessState::Success), false, false));
    assert!(!bobyqa_stop_needs_polish(bob, &ok(SuccessState::StopValReached), false, false));
    for algo in [Algorithm::Lbfgs, Algorithm::Slsqp, Algorithm::Mma] {
        assert!(!bobyqa_stop_needs_polish(algo, &ok(SuccessState::FtolReached), false, false));
    }
    assert!(!bobyqa_stop_needs_polish(bob, &ok(SuccessState::MaxEvalReached), false, false));
    assert!(!bobyqa_stop_needs_polish(bob, &Err((FailState::Failure, 0.0)), false, false));
    assert!(!bobyqa_stop_needs_polish(bob, &ok(SuccessState::FtolReached), true, false));
    assert!(!bobyqa_stop_needs_polish(bob, &ok(SuccessState::FtolReached), false, true));
}

/// The BOBYQA trust radius: 0.5 in scaled space, capped at half a narrow box and
/// floored at 1e-6 for a degenerate (fixed) one.
#[test]
fn test_bobyqa_initial_step() {
    let step = bobyqa_initial_step(&[-10.0, 0.0, 1.0], &[10.0, 0.4, 1.0]);
    assert_eq!(step, vec![0.5, 0.2, 1e-6]);
}

/// Every exit of the #1782 polish loop, on fake legs. `R` is a status code: `1` is
/// a tolerance stop (needs polish), anything else is not. Each leg returns a fresh
/// code so the test can see *which* leg's return came back — the last one's.
#[test]
fn test_drive_polish_legs_exits() {
    let tol = |r: &u32| *r == 1;
    let big = || 1000u32;

    // Not a tolerance stop: nothing runs.
    let mut calls = 0;
    let (r, end) = drive_polish_legs(7u32, POLISH_MIN_GAIN, tol, big, |_| {
        calls += 1;
        None
    });
    assert_eq!((r, end, calls), (7, PolishEnd::NotNeeded, 0));

    // One leg that stops on something else: *its* return decides, not the first's.
    let (r, end) = drive_polish_legs(1u32, POLISH_MIN_GAIN, tol, big, |_| Some((5, 0.3)));
    assert_eq!((r, end), (5, PolishEnd::Settled));

    // A leg that stops on tolerance but gained ≤ POLISH_MIN_GAIN: settled; a NaN gain
    // settles too rather than counting as descent.
    for gain in [POLISH_MIN_GAIN, 0.0, f64::NAN] {
        let mut calls = 0;
        let (r, end) = drive_polish_legs(1u32, POLISH_MIN_GAIN, tol, big, |_| {
            calls += 1;
            Some((1, gain))
        });
        assert_eq!((r, end, calls), (1, PolishEnd::Settled, 1), "gain {gain}");
    }

    // Still improving after MAX_POLISH_LEGS: the cap, with the last gain.
    let mut calls = 0;
    let (_, end) = drive_polish_legs(1u32, POLISH_MIN_GAIN, tol, big, |_| {
        calls += 1;
        Some((1, 0.5 + calls as f64))
    });
    assert_eq!(calls, MAX_POLISH_LEGS);
    assert_eq!(end, PolishEnd::LegCapReached { last_gain: 0.5 + MAX_POLISH_LEGS as f64 });

    // A tolerance stop with no budget left: not settled, and no leg runs.
    let mut calls = 0;
    let (r, end) = drive_polish_legs(
        1u32,
        POLISH_MIN_GAIN,
        tol,
        || 0,
        |_| {
            calls += 1;
            None
        },
    );
    assert_eq!((r, end, calls), (1, PolishEnd::BudgetSpent, 0));

    // A leg that improves, then the budget runs out with a tolerance stop pending.
    let left = std::cell::Cell::new(10u32);
    let (_, end) = drive_polish_legs(
        1u32,
        POLISH_MIN_GAIN,
        tol,
        || left.get(),
        |l| {
            assert_eq!(l, 10, "the leg is handed what is left");
            left.set(0);
            Some((1, 2.0))
        },
    );
    assert_eq!(end, PolishEnd::BudgetSpent);

    // A leg that cannot start (#1617: nothing feasible): left to the other paths.
    let (r, end) = drive_polish_legs(1u32, POLISH_MIN_GAIN, tol, big, |_| None);
    assert_eq!((r, end), (1, PolishEnd::Skipped));
}

/// The leg-cap warning names the cap and the gain, and says what to do.
#[test]
fn test_polish_leg_cap_warning() {
    let w = polish_leg_cap_warning(0.25);
    assert!(w.contains(&format!("{MAX_POLISH_LEGS} polish legs")), "{w}");
    assert!(w.contains("2.500e-1"), "{w}");
    assert!(w.contains("not reported as converged"), "{w}");
    assert!(w.contains("gradient-based optimizer"), "{w}");
}

/// End to end through `optimize_nlopt_once`, the production wiring of #1782. On
/// `examples/one_cpt_iv.ferx` FOCEI / BOBYQA the first leg stops on a tolerance and
/// the polish runs. Then the same fit is re-run with the evaluation budget ending
/// (a) exactly where the first leg stopped, so no polish leg can start, and (b) a few
/// evaluations later, so a polish leg starts and runs out (BOBYQA needs `2n + 1`
/// evaluations just to rebuild its model). Neither may report `converged`: (a) is
/// the `BudgetSpent` override, (b) is the last leg's status deciding — a call site
/// that kept the first leg's tolerance stop would report both as converged.
#[test]
fn test_polish_is_wired_and_an_unfinished_polish_is_not_converged() {
    use crate::estimation::outer_optimizer::{
        optimize_nlopt_once, OuterFdDeclineLog, EVAL_BUDGET_OVERRIDE, FIRST_LEG_EVALS,
        POLISH_MIN_GAIN_OVERRIDE,
    };
    use crate::parser::model_parser::parse_model_file;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_file(Path::new("examples/one_cpt_iv.ferx")).expect("model parses");
    let pop = read_nonmem_csv(Path::new("data/one_cpt_iv.csv"), None, None).expect("data loads");
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer: Optimizer::Bobyqa,
        run_covariance_step: false,
        report_final_gradient: false,
        verbose: false,
        threads: Some(1),
        ..FitOptions::default()
    };
    let run_with = |opts: &FitOptions, budget: Option<u32>| {
        EVAL_BUDGET_OVERRIDE.with(|o| o.set(budget));
        FIRST_LEG_EVALS.with(|c| c.set(None));
        let out = optimize_nlopt_once(
            &model,
            &pop,
            &model.default_params,
            opts,
            false,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            None,
            None,
            &[],
        );
        EVAL_BUDGET_OVERRIDE.with(|o| o.set(None));
        (out.0, FIRST_LEG_EVALS.with(|c| c.get()).expect("first leg ran"))
    };
    let run = |budget: Option<u32>| run_with(&opts, budget);

    let (full, first_leg) = run(None);
    eprintln!(
        "full: converged {} OFV {:.6} evals {} (first leg {first_leg})",
        full.converged, full.ofv, full.n_iterations
    );
    assert!(full.converged, "the unconstrained fit converges");
    assert!(
        full.n_iterations > first_leg,
        "a polish leg must run after the first tolerance stop ({} evals, first leg {first_leg})",
        full.n_iterations
    );

    for (label, budget) in [("no polish budget", first_leg), ("polish runs out", first_leg + 3)] {
        let (r, again) = run(Some(budget as u32));
        assert_eq!(again, first_leg, "{label}: same first leg under a larger-or-equal budget");
        eprintln!(
            "{label}: converged {} OFV {:.6} evals {} warnings {:?}",
            r.converged, r.ofv, r.n_iterations, r.warnings
        );
        assert!(!r.converged, "{label}: an unfinished polish is not converged");
        assert!(
            r.warnings.iter().any(|w| w.contains("evaluation budget")),
            "{label}: the budget is named: {:?}",
            r.warnings
        );
    }
    // (c) The leg cap: with every leg counted as still descending, the polish stops at
    // `MAX_POLISH_LEGS` and the fit must say so rather than report its tolerance stop.
    POLISH_MIN_GAIN_OVERRIDE.with(|o| o.set(Some(f64::NEG_INFINITY)));
    // The stagnation guard is off for this run: on this model it latches a polish leg
    // (measured: the fit settles at 247 evals with it on), and a latched stop belongs
    // to the plateau check, not to the polish loop.
    let unguarded = FitOptions { stagnation_guard: false, ..opts.clone() };
    let (capped, _) = run_with(&unguarded, None);
    POLISH_MIN_GAIN_OVERRIDE.with(|o| o.set(None));
    eprintln!(
        "leg cap: converged {} evals {} warnings {:?}",
        capped.converged, capped.n_iterations, capped.warnings
    );
    assert!(!capped.converged, "a polish stopped by the leg cap is not converged");
    assert!(
        capped.warnings.iter().any(|w| w.contains(&format!("after {MAX_POLISH_LEGS} polish legs"))),
        "the leg cap is named: {:?}",
        capped.warnings
    );
}

/// End to end through `optimize_nlopt_once`, the production wiring of #1530: on
/// `examples/one_cpt_iv.ferx` FOCEI / L-BFGS the short window latches, and the
/// latched stop's `converged` comes from the plateau check, not NLopt's forced
/// `Success`. With the guard off the same fit runs to its own termination, which
/// before #1530 the 50-eval window never cut short on this model (measured: no
/// latch on main `2e04abba`) — so the eval-count straddle fails if the closure
/// goes back to the long window, and `plateau_checked` fails if the verdict
/// override is dropped.
#[test]
fn test_short_window_latch_is_wired_and_plateau_checked() {
    use crate::estimation::outer_optimizer::{optimize_nlopt_once, OuterFdDeclineLog};
    use crate::parser::model_parser::parse_model_file;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_file(Path::new("examples/one_cpt_iv.ferx")).expect("model parses");
    let pop = read_nonmem_csv(Path::new("data/one_cpt_iv.csv"), None, None).expect("data loads");
    // Without #2549's EBE warm-start predictor, which lets this fit converge (45 evals)
    // before the window can latch — on every one of eight examples measured (`one_cpt_iv`,
    // `two_cpt_iv`, `one_cpt_infusion`, `warfarin`, `three_cpt_iv`, `mm_iv`, `emax_pkpd`,
    // `bioavailability`). The guard's wiring is what this pins, on the trajectory it latches on.
    let _off = WarmPredictorOff::new();
    let run = |guard: bool| {
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            optimizer: Optimizer::NloptLbfgs,
            stagnation_guard: guard,
            run_covariance_step: false,
            report_final_gradient: false,
            verbose: false,
            ..FitOptions::default()
        };
        optimize_nlopt_once(
            &model,
            &pop,
            &model.default_params,
            &opts,
            false,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            None,
            None,
            &[],
        )
    };
    let (on, on_outcome) = run(true);
    let (off, off_outcome) = run(false);

    assert!(on_outcome.stagnation_latched, "the guard must latch");
    assert!(on_outcome.plateau_checked, "a latched stop must be decided by the plateau check");
    assert!(on.converged, "one_cpt_iv's latched optimum is consistent");
    assert!(!off_outcome.stagnation_latched, "guard off never latches");
    assert!(
        on.n_iterations < off.n_iterations,
        "short-window latch must stop before natural termination: {} vs {}",
        on.n_iterations,
        off.n_iterations
    );
    assert!(
        (on.ofv - off.ofv).abs() < 1e-3,
        "early stop within the guard's resolution: {} vs {}",
        on.ofv,
        off.ofv
    );
}

#[test]
fn test_reconverge_this_eval_schedule() {
    let mut opts = FitOptions::default();

    // Interval 0 (the default): never reconverge, and never a
    // divide-by-zero from the modulo (the `!= 0` guard short-circuits).
    opts.reconverge_gradient_interval = 0;
    for idx in 0..7 {
        assert!(!reconverge_this_eval(&opts, idx), "idx {idx}");
    }

    // Interval 1: every eval reconverges (the always-on case).
    opts.reconverge_gradient_interval = 1;
    for idx in 0..7 {
        assert!(reconverge_this_eval(&opts, idx), "idx {idx}");
    }

    // Interval 5: reconverge only on 0, 5, 10, …
    opts.reconverge_gradient_interval = 5;
    let got: Vec<usize> = (0..12).filter(|&i| reconverge_this_eval(&opts, i)).collect();
    assert_eq!(got, vec![0, 5, 10]);
}

use crate::types::{
    CompiledModel, DoseEvent, FitOptions, ModelParameters, OmegaMatrix, PkParams, Population,
    SigmaVector, Subject,
};
use nalgebra::DVector;
use std::collections::HashMap;

fn make_model() -> CompiledModel {
    let omega = OmegaMatrix::from_diagonal(&[0.04], vec!["ETA_CL".into()]);
    let default_params = ModelParameters {
        sigma: SigmaVector { values: vec![0.1], names: vec!["PROP_ERR".into()] },
        ..crate::types::test_helpers::bare_params(omega)
    };
    CompiledModel {
        name: "outer_test".into(),
        pk_param_fn: Box::new(|theta: &[f64], eta: &[f64], _: &HashMap<String, f64>, _t: f64| {
            let mut p = PkParams::default();
            p.values[0] = theta[0] * eta[0].exp();
            p.values[1] = theta[1];
            p
        }),
        ..crate::types::test_helpers::bare_model(default_params)
    }
}

fn make_population(n_subj: usize) -> Population {
    let subjects = (0..n_subj)
        .map(|_| Subject {
            id: "S1".into(),
            doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            obs_times: vec![1.0, 4.0, 8.0],
            observations: vec![25.0, 15.0, 9.0],
            obs_cmts: vec![1, 1, 1],
            cens: vec![0, 0, 0],
            occasions: vec![1, 1, 1],
            dose_occasions: vec![1],
            ..Default::default()
        })
        .collect();
    Population {
        subjects,
        covariate_names: Vec::new(),
        dv_column: "DV".to_string(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    }
}

fn check_gradient(model: &CompiledModel, population: &Population, n_eta: usize) {
    let template = &model.default_params;
    let n_subj = population.subjects.len();
    let n_obs = population.subjects[0].observations.len();

    let x = pack_params(template);
    let bounds = compute_bounds(template);
    let n = x.len();
    // FOCE non-interaction: the AD/analytical population-gradient path is the
    // Sheiner–Beal-derived closed form for the SB NLL. FOCEI INTER now uses
    // the Almquist Laplace NLL, whose gradient takes the FD fallback in
    // `subject_nll_pop_grad`; under INTER this test would be vacuous
    // (FD-vs-FD). Set interaction=false to exercise the analytical path.
    let mut options = FitOptions::default();
    options.interaction = false;

    let eta_hats: Vec<DVector<f64>> = (0..n_subj).map(|_| DVector::zeros(n_eta)).collect();
    // Use a non-zero H-matrix so r_tilde = R + H·Ω·Hᵀ depends on Ω and
    // the omega/off-diagonal Cholesky gradients are non-trivially exercised.
    let h_matrices: Vec<nalgebra::DMatrix<f64>> =
        (0..n_subj).map(|_| nalgebra::DMatrix::from_element(n_obs, n_eta, 0.1)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![]; n_subj];

    let ad_grad = ad_population_gradient(
        &x,
        n_subj,
        template,
        model,
        population,
        &eta_hats,
        &h_matrices,
        &kappas,
        &bounds,
        &options,
    );

    let ofv_at = |xp: &[f64]| -> f64 {
        let p = unpack_params(xp, template);
        2.0 * pop_nll(model, population, &p, &eta_hats, &h_matrices, &kappas, options.interaction)
    };
    let eps = 1e-4;
    let fd_grad: Vec<f64> = (0..n)
        .map(|j| {
            let h = eps * (1.0 + x[j].abs());
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[j] += h;
            xm[j] -= h;
            (ofv_at(&xp) - ofv_at(&xm)) / (2.0 * h)
        })
        .collect();

    for j in 0..n {
        let tol = 1e-4 * (1.0 + fd_grad[j].abs());
        assert!(
            (ad_grad[j] - fd_grad[j]).abs() < tol,
            "grad[{j}]: AD={:.6e}, FD={:.6e}",
            ad_grad[j],
            fd_grad[j],
        );
    }
}

/// IIV (diagonal omega, 1 ETA): analytical path.
#[test]
fn test_outer_ad_gradient_iiv() {
    check_gradient(&make_model(), &make_population(3), 1);
}

/// Pre-flight flat-theta guard (#826): a model whose second theta (TVV) is
/// structurally flat — V no longer reads it — is detected and frozen, while the
/// active TVCL is left free. A single unmapped theta must not kill the fit.
#[test]
fn preflight_freezes_flat_theta() {
    let mut model = make_model();
    // Drop theta[1] from the structural model: V becomes a constant, so TVV
    // never reaches the objective (identically-zero outer gradient).
    model.pk_param_fn =
        Box::new(|theta: &[f64], eta: &[f64], _: &HashMap<String, f64>, _t: f64| {
            let mut p = PkParams::default();
            p.values[0] = theta[0] * eta[0].exp();
            p.values[1] = 50.0;
            p
        });
    let pop = make_population(3);
    let mut options = FitOptions::default();
    options.interaction = false;

    let (frozen, warnings) = freeze_flat_thetas(
        &model,
        &pop,
        &model.default_params,
        &options,
        &OuterFdDeclineLog::new(pop.subjects.len()),
        false,
    )
    .frozen
    .expect("flat TVV must be detected");
    assert!(!frozen.theta_fixed[0], "active TVCL stays free");
    assert!(frozen.theta_fixed[1], "flat TVV is frozen (FIX)");
    assert!(
        warnings.iter().any(|w| w.contains("TVV") && w.contains("no effect")),
        "warning must name the flat param: {warnings:?}"
    );
}

/// Negative case: every theta of the baseline model reaches the objective, so
/// the pre-flight freezes nothing (returns `None`, leaving `init_params` alone).
#[test]
fn preflight_no_freeze_when_all_thetas_active() {
    let model = make_model();
    let pop = make_population(3);
    let mut options = FitOptions::default();
    options.interaction = false;
    assert!(
        freeze_flat_thetas(
            &model,
            &pop,
            &model.default_params,
            &options,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            false,
        )
        .frozen
        .is_none(),
        "no theta is flat — nothing to freeze"
    );
}

/// An out-of-bounds initial value for a flat theta must be frozen (and reported)
/// at the *clamped* value the gradient was evaluated at — never pinned outside its
/// declared bounds, and never reported as the raw out-of-bounds init.
#[test]
fn preflight_freezes_out_of_bounds_flat_theta_at_clamped_value() {
    let mut model = make_model();
    model.pk_param_fn =
        Box::new(|theta: &[f64], eta: &[f64], _: &HashMap<String, f64>, _t: f64| {
            let mut p = PkParams::default();
            p.values[0] = theta[0] * eta[0].exp();
            p.values[1] = 50.0; // TVV (theta[1]) is flat
            p
        });
    // Push TVV's initial well above its declared upper bound (500).
    model.default_params.theta[1] = 1000.0;
    let upper = model.default_params.theta_upper[1];
    let pop = make_population(3);
    let mut options = FitOptions::default();
    options.interaction = false;

    let (frozen, warnings) = freeze_flat_thetas(
        &model,
        &pop,
        &model.default_params,
        &options,
        &OuterFdDeclineLog::new(pop.subjects.len()),
        false,
    )
    .frozen
    .expect("flat TVV must be detected");
    assert!(frozen.theta_fixed[1], "flat TVV is frozen");
    assert!(
        frozen.theta[1].is_finite() && frozen.theta[1] <= upper + 1e-6,
        "frozen value {} must sit within the declared upper bound {upper}",
        frozen.theta[1]
    );
    assert!(
        frozen.theta[1] < 1000.0,
        "must not pin at the out-of-bounds init (1000): {}",
        frozen.theta[1]
    );
    assert!(
        !warnings.iter().any(|w| w.contains("1000")),
        "warning must report the clamped value, not the out-of-bounds init: {warnings:?}"
    );
}

/// Block omega (2×2 with off-diagonal): tests Cholesky-param gradient.
#[test]
fn test_outer_ad_gradient_block_omega() {
    use crate::types::{OmegaMatrix, PkParams};
    // 2-ETA model: CL and V both random with correlation.
    // Build 2×2 omega with variance 0.04 on diagonal and covariance 0.01.
    let mut mat = nalgebra::DMatrix::zeros(2, 2);
    mat[(0, 0)] = 0.04;
    mat[(1, 1)] = 0.04;
    mat[(0, 1)] = 0.01;
    mat[(1, 0)] = 0.01;
    let free_mask = nalgebra::DMatrix::from_element(2, 2, true);
    let omega = OmegaMatrix::from_matrix_with_mask(
        mat,
        vec!["ETA_CL".into(), "ETA_V".into()],
        false,
        free_mask,
    );
    let default_params = ModelParameters {
        omega_fixed: vec![false, false, false],
        sigma: SigmaVector { values: vec![0.1], names: vec!["PROP_ERR".into()] },
        ..crate::types::test_helpers::bare_params(omega)
    };
    let model = CompiledModel {
        name: "block_test".into(),
        pk_param_fn: Box::new(|theta: &[f64], eta: &[f64], _: &HashMap<String, f64>, _t: f64| {
            let mut p = PkParams::default();
            p.values[0] = theta[0] * eta[0].exp();
            p.values[1] = theta[1] * eta[1].exp();
            p
        }),
        n_eta: 2,
        eta_names: vec!["ETA_CL".into(), "ETA_V".into()],
        omega_init_as_sd: vec![false; 2],
        eta_map: vec![0, 1],
        ..crate::types::test_helpers::bare_model(default_params)
    };
    check_gradient(&model, &make_population(3), 2);
}

/// With omega_iov=None but non-empty kappas, subject_nll_pop_grad falls
/// through to central FD (no analytical IOV path without omega_iov).
/// The population-sum must still match the population-level FD reference.
///
/// Note: with omega_iov=None the IOV NLL formula is not exercised here —
/// this test covers the FD *code path*, not IOV NLL correctness.
#[test]
fn test_outer_ad_gradient_fd_fallback_path() {
    // `subject_nll_at` only enters the IOV NLL branch when kappas is
    // non-empty AND omega_iov is Some. With omega_iov=None and non-empty
    // kappas the function falls through to standard FOCE; without
    // omega_iov the dispatch in subject_nll_pop_grad also falls through to
    // central FD — the code path this test exercises.
    let model = make_model();

    let template = &model.default_params;
    let n_subj = 3;
    let n_eta = 1;
    let n_obs = 3;
    let population = make_population(n_subj);

    let x = pack_params(template);
    let bounds = compute_bounds(template);
    let n = x.len();
    let options = FitOptions::default();

    let eta_hats: Vec<DVector<f64>> = (0..n_subj).map(|_| DVector::zeros(n_eta)).collect();
    let h_matrices: Vec<nalgebra::DMatrix<f64>> =
        (0..n_subj).map(|_| nalgebra::DMatrix::zeros(n_obs, n_eta)).collect();
    // Non-empty kappas trigger the FD fallback path.
    let kappas: Vec<Vec<DVector<f64>>> = (0..n_subj).map(|_| vec![DVector::zeros(1)]).collect();

    let ad_grad = ad_population_gradient(
        &x,
        n_subj,
        template,
        &model,
        &population,
        &eta_hats,
        &h_matrices,
        &kappas,
        &bounds,
        &options,
    );

    let ofv_at = |xp: &[f64]| -> f64 {
        let p = unpack_params(xp, template);
        2.0 * pop_nll(&model, &population, &p, &eta_hats, &h_matrices, &kappas, options.interaction)
    };
    let eps = 1e-4;
    let fd_grad: Vec<f64> = (0..n)
        .map(|j| {
            let h = eps * (1.0 + x[j].abs());
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[j] += h;
            xm[j] -= h;
            (ofv_at(&xp) - ofv_at(&xm)) / (2.0 * h)
        })
        .collect();

    for j in 0..n {
        let tol = 1e-3 * (1.0 + fd_grad[j].abs());
        assert!(
            (ad_grad[j] - fd_grad[j]).abs() < tol,
            "IOV grad[{j}]: AD={:.6e}, FD={:.6e}",
            ad_grad[j],
            fd_grad[j],
        );
    }
}

// ── covariance_gradient (issue #209 / #243) ─────────────────────────────

/// `covariance_gradient` (FOCE path, interaction=false) must match FD of
/// `ofv_fixed = 2·pop_nll`. The Sheiner–Beal marginal already carries the Ω
/// penalty via R̃ = HΩHᵀ + R, so there is no separate omega-prior add-back
/// (issue #243 — adding one double-counted Ω and under-stated the FOCE
/// omega SEs).
#[test]
fn test_covariance_gradient_foce_matches_fd_ofv_fixed() {
    let model = make_model();
    let template = &model.default_params;
    let population = make_population(3);
    let n_subj = 3;
    let n_obs = 3;
    let n_eta = 1;

    let x = pack_params(template);
    let bounds = compute_bounds(template);
    let n = x.len();
    let mut options = FitOptions::default();
    options.interaction = false; // FOCE: Sheiner–Beal marginal

    let eta_hats: Vec<DVector<f64>> = (0..n_subj).map(|_| DVector::zeros(n_eta)).collect();
    let h_matrices: Vec<nalgebra::DMatrix<f64>> =
        (0..n_subj).map(|_| nalgebra::DMatrix::from_element(n_obs, n_eta, 0.1)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![]; n_subj];

    // FOCE ofv_fixed = 2·pop_nll (Ω penalty already inside the SB marginal).
    let ofv_fixed = |xv: &[f64]| -> f64 {
        let p = unpack_params(xv, template);
        2.0 * pop_nll(
            &model,
            &population,
            &p,
            &eta_hats,
            &h_matrices,
            &kappas,
            false, // FOCE
        )
    };

    let grad = covariance_gradient(
        &x,
        template,
        &model,
        &population,
        &eta_hats,
        &h_matrices,
        &kappas,
        &bounds,
        &options,
    );

    let eps = 1e-4;
    for j in 0..n {
        let h = eps * (1.0 + x[j].abs());
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[j] += h;
        xm[j] -= h;
        let fd = (ofv_fixed(&xp) - ofv_fixed(&xm)) / (2.0 * h);
        let tol = 1e-3 * (1.0 + fd.abs());
        assert!(
            (grad[j] - fd).abs() < tol,
            "covariance_gradient FOCE [{j}]: grad={:.6e}, FD_ofv={:.6e}",
            grad[j],
            fd,
        );
    }
}

/// `covariance_gradient` (FOCEI path, interaction=true) must match FD of
/// `2·pop_nll` only — pop_nll already contains ηᵀΩ⁻¹η + log|Ω| per subject.
#[test]
fn test_covariance_gradient_focei_matches_fd_2pop_nll() {
    let model = make_model();
    let template = &model.default_params;
    let population = make_population(3);
    let n_subj = 3;
    let n_obs = 3;
    let n_eta = 1;

    let x = pack_params(template);
    let bounds = compute_bounds(template);
    let n = x.len();
    let mut options = FitOptions::default();
    options.interaction = true; // FOCEI: omega prior inside pop_nll

    let eta_hats: Vec<DVector<f64>> = (0..n_subj).map(|_| DVector::zeros(n_eta)).collect();
    let h_matrices: Vec<nalgebra::DMatrix<f64>> =
        (0..n_subj).map(|_| nalgebra::DMatrix::from_element(n_obs, n_eta, 0.1)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![]; n_subj];

    // FOCEI ofv_fixed = 2·pop_nll (omega prior already inside)
    let ofv_fixed_focei = |xv: &[f64]| -> f64 {
        let p = unpack_params(xv, template);
        2.0 * pop_nll(
            &model,
            &population,
            &p,
            &eta_hats,
            &h_matrices,
            &kappas,
            true, // FOCEI
        )
    };

    let grad = covariance_gradient(
        &x,
        template,
        &model,
        &population,
        &eta_hats,
        &h_matrices,
        &kappas,
        &bounds,
        &options,
    );

    let eps = 1e-4;
    for j in 0..n {
        let h = eps * (1.0 + x[j].abs());
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[j] += h;
        xm[j] -= h;
        let fd = (ofv_fixed_focei(&xp) - ofv_fixed_focei(&xm)) / (2.0 * h);
        let tol = 1e-3 * (1.0 + fd.abs());
        assert!(
            (grad[j] - fd).abs() < tol,
            "covariance_gradient FOCEI [{j}]: grad={:.6e}, FD_ofv={:.6e}",
            grad[j],
            fd,
        );
    }
}

/// End-to-end guard for `compute_covariance` (#209 factor-of-2, #256 flatten,
/// #274 Δ correction): the reconverging point-flatten gradient-FD covariance
/// must (a) compute without regularization on a well-conditioned surface,
/// (b) be positive-definite, and (c) equal `2·H⁻¹` of an *independently*
/// reconverged scalar-FD Hessian of the same FOCEI objective. Because the
/// model has proportional error, the reference (a second difference of the
/// reconverged OFV) carries the `log|H̃|` EBE-response curvature `Δ`; the
/// gradient-FD path only matches it because the #274 correction adds `Δ` back —
/// so this also guards the Δ correction. A missing factor of two would be ~29%
/// off (caught by the 15% band); a broken reconvergence would diverge wildly.
#[test]
fn test_compute_covariance_reconverged_matches_scalar_fd_with_factor_two() {
    let model = make_model();
    // Put the model at a near-optimum: set observations to the η=0
    // predictions of the 1-cpt IV model (CL=5, V=50, dose=100):
    // conc(t) = (100/50)·exp(−(5/50)·t) at t = 1, 4, 8.
    let mut population = make_population(8);
    for s in &mut population.subjects {
        s.observations = vec![1.80967, 1.34064, 0.89866];
    }
    // Fix ω and σ so the free block is the θ Hessian, which is positive
    // definite at this near-optimum (ω/σ would otherwise be pulled toward
    // their boundaries by the noise-free residuals, an artefact of the
    // synthetic data, not of the covariance code).
    let mut template = model.default_params.clone();
    template.omega_fixed = vec![true];
    template.sigma_fixed = vec![true];
    let template = &template;

    let n_subj = 8;
    let n_eta = 1;
    let n_obs = 3;
    let x = pack_params(template);
    let n = x.len();
    let mut options = FitOptions::default();
    options.interaction = true;

    // Warm-start EBEs (compute_covariance reconverges from these; the passed
    // h_matrices are intentionally ignored and recomputed).
    let eta_hats: Vec<DVector<f64>> = (0..n_subj).map(|_| DVector::zeros(n_eta)).collect();
    let h_matrices: Vec<DMatrix<f64>> =
        (0..n_subj).map(|_| DMatrix::from_element(n_obs, n_eta, 0.1)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![]; n_subj];

    let out = match compute_covariance(
        &x,
        template,
        &model,
        &population,
        &eta_hats,
        &h_matrices,
        &kappas,
        &options,
    ) {
        CovarianceStepResult::Success(out) => out,
        CovarianceStepResult::Unusable(msg) => {
            panic!("covariance must compute on the synthetic 1-cpt model: {msg}")
        }
        CovarianceStepResult::FailedNonPd { reason, .. } => {
            panic!("covariance must be PD on synthetic 1-cpt model: {reason}")
        }
    };

    // (a) No eigenvalue clipping on this well-conditioned surface.
    //
    // Asserted on the regularization warning specifically, not on "no warnings at all"
    // (#1514). The two are not the same claim, and the difference is not hypothetical: the
    // covariance step also emits purely informational notes — the per-subject salvage note is
    // one — and an `is_empty()` written under a message about *regularization* turns any of
    // those into a failure of this test, which is a factor-of-two check whose numeric
    // assertions sit below this line and would never be reached.
    let regularizations: Vec<&String> =
        out.warnings.iter().filter(|w| w.contains("Covariance step regularized")).collect();
    assert!(
        regularizations.is_empty(),
        "unexpected covariance regularization: {regularizations:?}"
    );

    let fixed = packed_fixed_mask(template);
    let free_idx: Vec<usize> = (0..n).filter(|&i| !fixed[i]).collect();

    // (b) Positive-definite: every free diagonal is positive and finite.
    for &i in &free_idx {
        let v = out.matrix[(i, i)];
        assert!(v.is_finite() && v > 0.0, "covariance diagonal [{i}] = {v} is not positive-finite");
    }

    // (c) Independent reference: 2·inv(reconverged scalar-FD Hessian).
    // Mirrors the production `ofv` closure (interaction=true → 2·pop_nll,
    // reconverging EBEs from the same warm start).
    let ofv = |xv: &[f64]| -> f64 {
        let params = unpack_params(xv, template);
        let mu_k = compute_mu_k(&model, &params.theta, options.mu_referencing);
        let (ehs, hms, _s, kaps) = run_inner_loop_warm(
            &model,
            &population,
            &params,
            options.inner_maxiter,
            options.inner_tol,
            Some(&eta_hats),
            Some(&mu_k),
            options.min_obs_for_convergence_check as usize,
            options.inner_restarts,
        );
        2.0 * pop_nll(&model, &population, &params, &ehs, &hms, &kaps, true)
    };

    let eps = 1e-2;
    let f0 = ofv(&x);
    let nf = free_idx.len();
    let mut h = DMatrix::zeros(nf, nf);
    let mut x_ij = x.clone();
    for (a, &i) in free_idx.iter().enumerate() {
        let hi = eps * (1.0 + x[i].abs());
        x_ij[i] = x[i] + hi;
        let fp = ofv(&x_ij);
        x_ij[i] = x[i] - hi;
        let fm = ofv(&x_ij);
        x_ij[i] = x[i];
        h[(a, a)] = (fp - 2.0 * f0 + fm) / (hi * hi);
        for (b, &j) in free_idx.iter().enumerate() {
            if j <= i {
                continue;
            }
            let hj = eps * (1.0 + x[j].abs());
            x_ij[i] = x[i] + hi;
            x_ij[j] = x[j] + hj;
            let fpp = ofv(&x_ij);
            x_ij[j] = x[j] - hj;
            let fpm = ofv(&x_ij);
            x_ij[i] = x[i] - hi;
            let fmm = ofv(&x_ij);
            x_ij[j] = x[j] + hj;
            let fmp = ofv(&x_ij);
            x_ij[i] = x[i];
            x_ij[j] = x[j];
            let v = (fpp - fpm - fmp + fmm) / (4.0 * hi * hj);
            h[(a, b)] = v;
            h[(b, a)] = v;
        }
    }
    let h_sym = (&h + h.transpose()) * 0.5;
    let ref_cov = invert_psd_with_floor(&h_sym).expect("reference Hessian inverts").inverse * 2.0;

    // SE (sqrt of diagonal) must agree within 15%: catches a missing factor
    // of two (~29%) and any reconvergence/scale break, while tolerating the
    // gradient-FD-vs-scalar-FD truncation difference at eps=1e-2.
    for (a, &i) in free_idx.iter().enumerate() {
        let se_prod = out.matrix[(i, i)].sqrt();
        let se_ref = ref_cov[(a, a)].sqrt();
        let rel = (se_prod - se_ref).abs() / se_ref;
        assert!(
                rel < 0.15,
                "SE[{i}]: compute_covariance {se_prod:.6e} vs scalar-FD reference {se_ref:.6e} (rel {:.1}%)",
                rel * 100.0
            );
    }
}

/// Coverage + smoke guard for the **IOV** covariance branch (#256 flatten +
/// the #298 perturbation-spec memory rewrite): an IOV model routes through
/// the scalar-`OFV`-2nd-difference `serial_ofv` stencil — subjects
/// reconverged via the shared `reconverge_point`, points built from the
/// lightweight `Pert` specs rather than materialised x-vectors. ω/κ/σ are
/// fixed so the free block is the θ Hessian (positive-definite at the
/// near-optimum where observations equal the η=κ=0 predictions); the test
/// asserts the branch runs and returns positive-finite θ SEs.
#[test]
fn test_compute_covariance_iov_runs_and_is_pd() {
    // 1-cpt IV, CL = θ₀·exp(η); IOV κ on CL. Predictions at η=κ=0:
    // conc(t) = (100/50)·exp(−(5/50)·t) = 2·exp(−0.1·t).
    let preds: Vec<f64> = (1..=6).map(|t| 2.0 * (-0.1 * t as f64).exp()).collect();

    let omega = OmegaMatrix::from_diagonal(&[0.09], vec!["ETA_CL".into()]);
    let omega_iov = OmegaMatrix::from_diagonal(&[0.04], vec!["KAPPA_CL".into()]);
    let default_params = ModelParameters {
        omega_fixed: vec![true],
        // fix ω/κ/σ → free block is the θ Hessian
        sigma: SigmaVector { values: vec![0.1], names: vec!["PROP_ERR".into()] },
        sigma_fixed: vec![true],
        omega_iov: Some(omega_iov),
        kappa_fixed: vec![true],
        ..crate::types::test_helpers::bare_params(omega)
    };
    let model = CompiledModel {
        name: "iov_cov_test".into(),
        pk_param_fn: Box::new(|theta: &[f64], eta: &[f64], _: &HashMap<String, f64>, _t: f64| {
            let mut p = PkParams::default();
            p.values[0] = theta[0] * eta[0].exp();
            p.values[1] = theta[1];
            p
        }),
        n_kappa: 1,
        kappa_names: vec!["KAPPA_CL".into()],
        kappa_init_as_sd: vec![false],
        ..crate::types::test_helpers::bare_model(default_params)
    };

    let n_subj = 6;
    let subjects = (0..n_subj)
        .map(|_| Subject {
            id: "S".into(),
            doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            obs_times: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            observations: preds.clone(),
            obs_cmts: vec![1; 6],
            cens: vec![0; 6],
            occasions: vec![1, 1, 1, 2, 2, 2],
            dose_occasions: vec![1],
            ..Default::default()
        })
        .collect();
    let population = Population {
        subjects,
        covariate_names: Vec::new(),
        dv_column: "DV".to_string(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    };

    let template = &model.default_params;
    let x = pack_params(template);
    let n = x.len();
    let mut options = FitOptions::default();
    options.interaction = true;

    let eta_hats: Vec<DVector<f64>> = (0..n_subj).map(|_| DVector::zeros(1)).collect();
    let h_matrices: Vec<DMatrix<f64>> =
        (0..n_subj).map(|_| DMatrix::from_element(6, 1, 0.1)).collect();
    // Non-empty per-occasion kappas → is_iov = true → exercises the IOV
    // scalar-FD stencil (serial_ofv + Pert specs + reconverge_point kaps).
    let kappas: Vec<Vec<DVector<f64>>> =
        (0..n_subj).map(|_| vec![DVector::zeros(1), DVector::zeros(1)]).collect();

    let out = match compute_covariance(
        &x,
        template,
        &model,
        &population,
        &eta_hats,
        &h_matrices,
        &kappas,
        &options,
    ) {
        CovarianceStepResult::Success(out) => out,
        CovarianceStepResult::Unusable(msg) => panic!("IOV covariance unusable: {msg}"),
        CovarianceStepResult::FailedNonPd { reason, .. } => {
            panic!("IOV covariance not PD: {reason}")
        }
    };

    let fixed = packed_fixed_mask(template);
    let free_idx: Vec<usize> = (0..n).filter(|&i| !fixed[i]).collect();
    assert!(!free_idx.is_empty(), "θ block must be free");
    for &i in &free_idx {
        let v = out.matrix[(i, i)];
        assert!(
            v.is_finite() && v > 0.0,
            "IOV covariance diagonal [{i}] = {v} is not positive-finite"
        );
    }
}

// ── SLSQP overshoot guard tests (issue #55) ────────────────────────────
//
// NLopt LD_SLSQP starts every fit with its quasi-Newton Hessian set to
// identity; the QP's unconstrained first step is therefore d = -∇f. The
// AD/analytical FOCE gradient introduced in PR #48 has inf-norm ≈ 10²–10³
// on standard PK models, while the scaled bound width is ≈ 3–9, so the
// projected step lands at a corner of the box and the OFV explodes. The
// `cap_scaled_gradient` helper rescales `g` by a single scalar so the
// would-be Newton step fits inside the box on every dimension.

/// Cap fires when the gradient inf-norm exceeds the per-dimension
/// step budget, and the cap is a uniform rescale (preserves direction
/// and relative magnitudes between components).
#[test]
fn test_cap_scaled_gradient_uniformly_rescales_when_huge() {
    // Bounds chosen so each dimension's budget = clamp(half-width, 0.1, 1.0).
    //   i=0: width=2.0 → budget = clamp(1.0, …) = 1.0
    //   i=1: width=4.0 → budget = clamp(2.0, …) = 1.0 (clamped to 1.0)
    //   i=2: width=0.2 → budget = clamp(0.1, …) = 0.1 (clamped to 0.1)
    let lower = vec![-1.0, -2.0, -0.1];
    let upper = vec![1.0, 2.0, 0.1];

    // Gradient with inf-norm 200 at the third component → worst_ratio = 200/0.1 = 2000.
    let mut g = vec![10.0, 100.0, 200.0];
    let g_before = g.clone();
    let fired = cap_scaled_gradient(&mut g, &lower, &upper);
    assert!(fired, "cap should have fired for huge gradient");

    // Direction preserved: g[i] / g_before[i] is the same scalar across i.
    let scalar0 = g[0] / g_before[0];
    let scalar1 = g[1] / g_before[1];
    let scalar2 = g[2] / g_before[2];
    assert!(
        (scalar0 - scalar1).abs() < 1e-12 && (scalar1 - scalar2).abs() < 1e-12,
        "cap should be a uniform rescale: scalars {scalar0}, {scalar1}, {scalar2}",
    );

    // Inf-norm relative to per-dim budget should be exactly 1.0 after capping
    // (the dimension that drove the rescale is now at its budget).
    let after_inf_ratio = (g[0].abs() / 1.0).max(g[1].abs() / 1.0).max(g[2].abs() / 0.1);
    assert!(
        (after_inf_ratio - 1.0).abs() < 1e-12,
        "post-cap inf-norm ratio should equal 1.0, got {after_inf_ratio}",
    );
}

/// Cap is a no-op when the gradient is already within budget — preserves
/// SLSQP convergence behaviour once it's in the basin of the optimum.
#[test]
fn test_cap_scaled_gradient_noop_when_within_budget() {
    let lower = vec![-1.0, -2.0];
    let upper = vec![1.0, 2.0];
    // Per-dim budgets are both clamped to 1.0; gradient inf-norm = 0.5 < 1.0.
    let mut g = vec![0.5, -0.3];
    let g_before = g.clone();
    let fired = cap_scaled_gradient(&mut g, &lower, &upper);
    assert!(!fired, "cap should not fire for in-budget gradient");
    assert_eq!(g, g_before, "in-budget gradient must be untouched");
}

/// [`cap_factor`] is the one scalar the cap divides by (#3153): the worst per-dimension
/// ratio of `|g|` to its budget, and 1 when the gradient is within budget (no cap).
#[test]
fn test_cap_factor_is_the_scalar_cap_scaled_gradient_divides_by() {
    let (lower, upper) = (vec![-1.0, -2.0, -0.1], vec![1.0, 2.0, 0.1]);
    // Budgets 1.0, 1.0, 0.1: the third dimension drives it, 200 / 0.1.
    let g = vec![10.0, 100.0, 200.0];
    assert!((cap_factor(&g, &lower, &upper) - 2000.0).abs() < 1e-9);
    let mut capped = g.clone();
    assert!(cap_scaled_gradient(&mut capped, &lower, &upper));
    for (c, g) in capped.iter().zip(&g) {
        assert!((c - g / 2000.0).abs() < 1e-15);
    }
    // Within budget: the factor is exactly 1, so the objective is left alone.
    assert_eq!(cap_factor(&[0.5, -0.3, 0.05], &lower, &upper), 1.0);
}

/// Even when one dimension has very wide bounds (a typical pattern in
/// log-Cholesky omega/sigma packing, where bounds span 10+ units), the
/// budget is clamped to 1.0 so the cap still fires.
#[test]
fn test_cap_scaled_gradient_clamps_wide_bounds_to_unit_budget() {
    // Wide bounds: half-width = 5 → budget clamped to 1.0.
    let lower = vec![-10.0, -10.0];
    let upper = vec![10.0, 10.0];
    let mut g = vec![5.0, 0.0];
    let fired = cap_scaled_gradient(&mut g, &lower, &upper);
    assert!(fired, "cap should fire: budget clamped to 1.0, |g_max| = 5");
    // Worst ratio = 5/1 = 5 → divide all by 5 → g[0] becomes 1.0.
    assert!((g[0] - 1.0).abs() < 1e-12, "g[0] post-cap should be 1.0, got {}", g[0]);
    assert_eq!(g[1], 0.0);
}

/// [`resolve_stall_retry`] decides whether a finished fit is re-run with the
/// identity-Hessian cap held on, and which of the two attempts is reported
/// (#751). Driven here with `T = f64` (the OFV itself) so every branch is
/// exercised without running two NLopt fits.
#[test]
fn test_stall_retry_only_fires_for_a_stalled_lbfgs_fit() {
    use crate::estimation::outer_optimizer::resolve_stall_retry;

    let ofv = |x: &f64| *x;
    // Retry must never run for a fit that left its initial estimates.
    let out = resolve_stall_retry(
        Optimizer::NloptLbfgs,
        false,
        (-286.0, true),
        || panic!("retry must not run for a fit that left init"),
        ofv,
    );
    assert_eq!(out, -286.0);

    // ...nor for the other optimizers: SLSQP is capped on every eval already,
    // and BOBYQA never takes an identity-Hessian step.
    for optimizer in [Optimizer::Slsqp, Optimizer::Bobyqa, Optimizer::Mma] {
        let out = resolve_stall_retry(
            optimizer,
            false,
            (-250.87, false),
            || panic!("retry is L-BFGS-only"),
            ofv,
        );
        assert_eq!(out, -250.87);
    }
}

#[test]
fn test_stall_retry_keeps_the_better_attempt() {
    use crate::estimation::outer_optimizer::resolve_stall_retry;

    let ofv = |x: &f64| *x;
    // The #751 case: the default attempt stalled at -250.87, the held-cap retry
    // escaped and reached the true optimum. Report the retry. `verbose = true`
    // also covers the reporting line.
    assert_eq!(
        resolve_stall_retry(
            Optimizer::NloptLbfgs,
            true,
            (-250.87, false),
            || (-286.0042, true),
            ofv
        ),
        -286.0042
    );

    // Retry escaped but landed *worse*: keep the first result.
    assert_eq!(
        resolve_stall_retry(
            Optimizer::NloptLbfgs,
            false,
            (-286.0042, false),
            || (-250.87, true),
            ofv
        ),
        -286.0042
    );

    // Retry stalled too, even at a nominally lower OFV: keep the first result,
    // so a genuinely stuck fit reports as stuck instead of as a second stall.
    assert_eq!(
        resolve_stall_retry(
            Optimizer::NloptLbfgs,
            false,
            (-250.87, false),
            || (-260.0, false),
            ofv
        ),
        -250.87
    );

    // Ties do not displace the first attempt.
    assert_eq!(
        resolve_stall_retry(
            Optimizer::NloptLbfgs,
            false,
            (-250.87, false),
            || (-250.87, true),
            ofv
        ),
        -250.87
    );
}

/// [`resolve_mid_descent_restart`] decides whether a run that quit while still
/// descending is restarted from the point it reached, and which of the two
/// attempts is reported (#1277). Driven with `T = f64` (the penalized objective
/// itself) so every branch runs without two NLopt fits.
///
/// The regression each assertion exists to catch, since a restart that fires too
/// eagerly costs a whole extra optimization and one that fires too rarely leaves
/// the #1277 fit 3886 OFV units short:
/// - a converged / plateaued fit must not pay for a restart at all — the
///   `restart` closure panics, so a gate that lets one through is a failure, not
///   a silently slower suite;
/// - a cancelled run must not be restarted, however stalled it looks: it stopped
///   through the objective's 1e20 short-circuit, not at a minimum; and
/// - the restart is adopted only on a *strictly* lower objective, so it can
///   never make the reported fit worse, and a tie leaves the first attempt (with
///   its warnings) standing.
#[test]
fn test_mid_descent_restart_only_fires_for_a_live_stall() {
    use crate::estimation::outer_optimizer::{resolve_mid_descent_restart, RestartCause};

    let ofv = |x: &f64| *x;

    // Not a mid-descent stall (converged, or a `Failure` the plateau check
    // accepted): no second optimization.
    assert_eq!(
        resolve_mid_descent_restart(
            false,
            false,
            (-286.0042, None),
            |_: &f64, _| panic!("restart must not run for a fit that did not stall mid-descent"),
            ofv,
        ),
        -286.0042
    );

    // Stalled mid-descent, but the user cancelled: still no second optimization.
    assert_eq!(
        resolve_mid_descent_restart(
            false,
            true,
            (3209.8087, Some(RestartCause::MidDescent)),
            |_: &f64, _| panic!("restart must not run on a cancelled fit"),
            ofv,
        ),
        3209.8087
    );
}

#[test]
fn test_mid_descent_restart_keeps_the_better_attempt() {
    use crate::estimation::outer_optimizer::{resolve_mid_descent_restart, RestartCause};

    let ofv = |x: &f64| *x;

    // The #1277 case, measured on `tests/fixtures/two_cpt_dcm_regularized.ferx`
    // at `nn_l2 = 0` without its `init` line (added for #1561): L-BFGS quit at eval 12 with the trace still falling, and a
    // restart from that point ran to convergence 3886 OFV units lower. The
    // restart is handed the stalled result — here the objective itself — so the
    // assertion also pins that it starts from the reported point rather than
    // from `x₀`. `verbose = true` covers the reporting line.
    assert_eq!(
        resolve_mid_descent_restart(
            true,
            false,
            (3209.8087, Some(RestartCause::MidDescent)),
            |stalled: &f64, cause| {
                assert_eq!(*stalled, 3209.8087, "restart must start from the stalled point");
                assert_eq!(cause, RestartCause::MidDescent, "the cause reaches the restart");
                -676.7746
            },
            ofv,
        ),
        -676.7746
    );

    // A restart that lands worse keeps the first attempt.
    assert_eq!(
        resolve_mid_descent_restart(
            false,
            false,
            (-676.7746, Some(RestartCause::MidDescent)),
            |_: &f64, _| 3209.8087,
            ofv
        ),
        -676.7746
    );

    // Ties do not displace the first attempt.
    assert_eq!(
        resolve_mid_descent_restart(
            false,
            false,
            (-676.7746, Some(RestartCause::MidDescent)),
            |_: &f64, _| -676.7746,
            ofv
        ),
        -676.7746
    );
}

/// A restart whose own objective is not a usable number must never displace a
/// finite incumbent — the successor is screened, not just compared (#1277
/// review).
///
/// `NaN` and `+inf` are rejected by the `<` comparison on their own, but
/// **`−inf` is not**: `-inf < 3209.8` is `true`, so before the `ofv_is_valid`
/// screen a restart that diverged to `−inf` was adopted, and the fit's usable
/// estimates and diagnostics went with it. That is reachable the same way any
/// non-finite objective is — `gate_converged_on_objective` exists precisely
/// because the final cold solve can hand back a non-finite number after a trace
/// that looked healthy — and demoting *that* run's `converged` does not stop it
/// being ranked here.
///
/// The `−inf` row is the one that fails without the screen; `NaN` and `+inf` are
/// held so that a later edit flipping the comparison cannot quietly re-open the
/// other two.
#[test]
fn test_mid_descent_restart_rejects_a_non_finite_successor() {
    use crate::estimation::outer_optimizer::{resolve_mid_descent_restart, RestartCause};

    let ofv = |x: &f64| *x;
    for bad in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        assert_eq!(
            resolve_mid_descent_restart(
                false,
                false,
                (3209.8087, Some(RestartCause::MidDescent)),
                |_: &f64, _| bad,
                ofv
            ),
            3209.8087,
            "a restart scoring {bad:?} must not displace a finite incumbent"
        );
    }
    // The sentinel `DIVERGENCE_OFV` band is screened too — `ofv_is_valid` is the
    // rule, not `is_finite`, so a repelled subject's 1e20 cannot be adopted as an
    // improvement either. (It would not be, being larger; asserted so the screen
    // is the documented one.)
    assert_eq!(
        resolve_mid_descent_restart(
            false,
            false,
            (3209.8087, Some(RestartCause::MidDescent)),
            |_: &f64, _| 1e20,
            ofv
        ),
        3209.8087
    );
}

/// The same screen on the #751 sibling. `resolve_stall_retry` shares the
/// adoption rule and had the same `−inf` hole; latent, because it only runs on a
/// fit that never left its start, but two resolvers with one rule and only one
/// screen is how they drift (#1277 review).
#[test]
fn test_stall_retry_rejects_a_non_finite_retry() {
    use crate::estimation::outer_optimizer::resolve_stall_retry;

    let ofv = |x: &f64| *x;
    for bad in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        assert_eq!(
            resolve_stall_retry(
                Optimizer::NloptLbfgs,
                false,
                (-250.87, false),
                || (bad, true),
                ofv,
            ),
            -250.87,
            "a retry scoring {bad:?} must not displace a finite first attempt"
        );
    }
}

/// [`worth_restarting_mid_descent`] is the guard that keeps the #1277 restart off
/// a run demoted by [`gate_converged_on_objective`] instead of by a stall.
///
/// Without it, every fit whose objective goes non-finite reads as a mid-descent
/// stall — `converged` is false and the NLopt `Failure` verdict was deferred —
/// and pays for a second optimization from the very estimates that poisoned the
/// objective. The `NaN`/`±inf` rows are the ones that fail if the objective
/// argument is dropped.
#[test]
fn test_mid_descent_restart_skips_a_non_finite_objective() {
    use crate::estimation::outer_optimizer::worth_restarting_mid_descent;

    assert!(worth_restarting_mid_descent(true, 3209.8087, true, false));
    assert!(worth_restarting_mid_descent(true, -676.7746, true, false));
    assert!(!worth_restarting_mid_descent(true, f64::NAN, true, false));
    assert!(!worth_restarting_mid_descent(true, f64::INFINITY, true, false));
    assert!(!worth_restarting_mid_descent(true, f64::NEG_INFINITY, true, false));
    // A finite objective is not on its own a reason to restart.
    assert!(!worth_restarting_mid_descent(false, 3209.8087, true, false));
}

/// A stall on the last permitted evaluation is not restarted (#1428): the
/// restart continues the fit on the *remaining* `outer_maxiter` budget, and with
/// none left there is nothing to continue with — `set_maxeval(0)` would give
/// NLopt an unlimited budget, the opposite of what the user's `maxiter` said.
/// The `budget_left = false` rows are the ones that fail if the argument is
/// dropped or OR-ed instead of AND-ed.
#[test]
fn test_mid_descent_restart_needs_budget_left() {
    use crate::estimation::outer_optimizer::worth_restarting_mid_descent;

    assert!(worth_restarting_mid_descent(true, 3209.8087, true, false));
    assert!(!worth_restarting_mid_descent(true, 3209.8087, false, false));
    assert!(!worth_restarting_mid_descent(false, 3209.8087, false, false));
    assert!(!worth_restarting_mid_descent(true, f64::NAN, false, false));
}

/// A leg with **no feasible evaluation** is not restarted (#1617 review round 1 #1).
///
/// After the #1617 restore such a leg reports the point it was handed, so the restart
/// would begin exactly where this leg began, with the same `hold_cap_at_init = false` and
/// the same empty `(s, y)` memory — a deterministic replay of a prefix of the leg that
/// just failed, which cannot find a feasible evaluation the first leg missed.
///
/// The verdict's *position* in `optimize_nlopt_once` does not provide this. The first
/// version of #1617 claimed it did — the demotion sits after `stalled_mid_descent` is
/// read — but `stalled_mid_descent` is already `true` for an all-infeasible leg that ends
/// in a bare NLopt `Failure` rather than `Success`: `stationarity_check_pending` is set,
/// and `failure_is_converged_plateau` cannot promote a run whose `last_sig_feasible_eval`
/// is 0. The issue's own reproduction ends in `Success`, so no test reached the other
/// branch. The `no_feasible_eval = true` rows below are the ones that fail if the fourth
/// argument is dropped or OR-ed instead of AND-ed.
#[test]
fn test_mid_descent_restart_skips_a_run_with_no_feasible_evaluation() {
    use crate::estimation::outer_optimizer::worth_restarting_mid_descent;

    // The #1277 case: a real stall, on a real objective, with budget left.
    assert!(worth_restarting_mid_descent(true, 3209.8087, true, false));
    // The same run, except nothing it evaluated was feasible.
    assert!(!worth_restarting_mid_descent(true, 3209.8087, true, true));
    // And it stays off whatever the other three say — the finite-objective row is the
    // one an OR would let through.
    assert!(!worth_restarting_mid_descent(true, -676.7746, true, true));
    assert!(!worth_restarting_mid_descent(true, f64::NAN, true, true));
    assert!(!worth_restarting_mid_descent(false, 3209.8087, true, true));
}

/// The restart leg's evaluation budget is the fit's budget less what the
/// stalled leg spent, from the one formula both legs read (#1428). Measured on
/// the #1277 fixture before this: `maxiter = 1` is 44 evals at `n = 43`, the
/// stalled leg spent 12, and the restart was given a fresh 44 — 56 in all.
#[test]
fn test_outer_eval_budget_is_shared_by_both_legs() {
    use crate::estimation::outer_optimizer::outer_eval_budget;

    // Gradient methods: outer_maxiter × (n + 1).
    assert_eq!(outer_eval_budget(nlopt::Algorithm::Lbfgs, 43, 1), 44);
    assert_eq!(outer_eval_budget(nlopt::Algorithm::Slsqp, 3, 200), 800);
    // BOBYQA carries its 40 × (n + 1) triangulation headroom on top.
    assert_eq!(outer_eval_budget(nlopt::Algorithm::Bobyqa, 3, 200), 800 + 160);
    // What the restart leg is left with after the stalled leg's 12 evals.
    assert_eq!(outer_eval_budget(nlopt::Algorithm::Lbfgs, 43, 1).saturating_sub(12), 32);
}

/// The published escape verdict is measured against the **original** initial
/// estimates, not against wherever the attempt that produced it started (#1277
/// review).
///
/// The #1277 restart begins at a stalled fit's estimates. Measuring
/// `OuterResult::left_init` against *that* start reports a fit which recovered
/// thousands of OFV units as having never moved, whenever the restart's own step
/// is small — and `model_selection::stalled_at_init` prefers this flag over its
/// own `theta_init` comparison (`src/model_selection.rs`), so the recovered fit
/// would carry `W_STALLED_AT_INIT` and be thrown out by the default
/// `Strictness::reject_init_stall`. The estimates would be right and the fit
/// rejected.
///
/// The #1277 DCM fixture cannot catch this: its restart moves a long way
/// (‖W‖² 287.9 → 15340.6), so both references agree. This drives the geometry the
/// fixture lacks — `outer_maxiter = 1`, so the leg barely moves — and asserts the
/// **straddle**: the same run must read `false` against its own start and `true`
/// against the distant origin. Without the straddle assertion the test would pass
/// against an implementation that answered `true` unconditionally.
#[test]
fn test_published_escape_verdict_uses_the_original_start() {
    use crate::estimation::outer_optimizer::{optimize_nlopt_once, RestartLeg};

    let model = make_model();
    let population = make_population(4);
    let options = FitOptions {
        run_covariance_step: false,
        report_final_gradient: false,
        verbose: false,
        ..Default::default()
    };

    // The straddle is built the *inverse* way round from the production case, for
    // a reason worth stating: the production geometry (own start near, reference
    // far) cannot be constructed deterministically on this fixture. A small
    // `outer_maxiter` does not hold BOBYQA still — its setup phase alone is
    // `40 * (n + 1)` evaluations regardless of the budget — and neither does
    // starting at the optimum, because with 4 free parameters on 4 identical
    // subjects the optimum is flat and the optimizer wanders off it by more than
    // `INIT_ESCAPE_STEP_S`. FIXing everything does not work either: fixed
    // parameters get degenerate bounds, and the reference is clamped to them, so
    // it collapses onto the start.
    //
    // So the leg runs from the default start and is handed *its own converged
    // estimates* as the reference. Displacement from its own start is then large
    // and displacement from the reference ~0 — the same two verdicts, opposite
    // signs. An implementation that ignores `escape_from` reports `true` here,
    // which is exactly the bug.
    let start = model.default_params.clone();
    let declines =
        crate::estimation::outer_optimizer::OuterFdDeclineLog::new(population.subjects.len());
    let reference = optimize_nlopt_once(
        &model,
        &population,
        &start,
        &options,
        false,
        &declines,
        None,
        None,
        &[],
    )
    .0
    .params;

    let (own, own_outcome) = optimize_nlopt_once(
        &model,
        &population,
        &start,
        &options,
        false,
        &declines,
        None,
        None,
        &[],
    );
    let (from_reference, reference_outcome) = optimize_nlopt_once(
        &model,
        &population,
        &start,
        &options,
        false,
        &declines,
        Some(RestartLeg { escape_from: &reference, spent_evals: 0, start_eval: None }),
        None,
        &[],
    );

    // The straddle itself, asserted so it cannot silently become a tautology: the
    // two references must disagree about this one run.
    assert_eq!(
        own.left_init,
        Some(true),
        "fixture precondition: the leg must escape its OWN start, or this test \
         cannot tell the two references apart"
    );
    assert_eq!(
        from_reference.left_init,
        Some(false),
        "the published verdict must be measured against `escape_from`, which this \
         leg ends on top of — not against the start it happened to run from"
    );

    // The *internal* verdict — what the #751 stall retry and
    // `failure_is_converged_plateau` read — stays relative to this attempt's own
    // start in both cases. Those ask "did this leg descend, or twitch and die?",
    // which is a question about the leg, not about the pair.
    assert!(own_outcome.left_init);
    assert!(
        reference_outcome.left_init,
        "escape_from must not move the internal displacement test"
    );
}

/// [`max_scaled_deviation`] is the L∞ "how far has the fit moved?" measure both
/// the cap gate and the plateau verdict key off.
#[test]
fn test_max_scaled_deviation_is_l_infinity() {
    use crate::estimation::outer_optimizer::max_scaled_deviation;

    assert_eq!(max_scaled_deviation(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
    // Largest single-coordinate move wins, sign-independent.
    assert_eq!(max_scaled_deviation(&[1.0, 2.0], &[1.5, -3.0]), 5.0);
    // The stalled user-ODE fit's displacement (~1e-4) is below the escape step;
    // a real first step (O(0.1)) is above it.
    use crate::estimation::outer_optimizer::INIT_ESCAPE_STEP_S;
    assert!(max_scaled_deviation(&[1.0], &[1.000_14]) < INIT_ESCAPE_STEP_S);
    assert!(max_scaled_deviation(&[1.0], &[1.2]) >= INIT_ESCAPE_STEP_S);
}

/// The degenerate inputs return `NaN`, which every caller reads as "not
/// established" because both `< INIT_ESCAPE_STEP_S` and `>= INIT_ESCAPE_STEP_S`
/// are false for it — the conservative answer in each direction. A `f64::max`
/// fold would instead swallow a NaN coordinate and report a poisoned iterate as
/// sitting exactly on the initial estimates, which would let
/// `failure_is_converged_plateau` call it converged.
#[test]
fn test_max_scaled_deviation_reports_degenerate_input_as_nan() {
    use crate::estimation::outer_optimizer::max_scaled_deviation;
    use crate::estimation::outer_optimizer::INIT_ESCAPE_STEP_S;

    for (a, b) in [
        (vec![1.0, f64::NAN], vec![1.0, 2.0]),
        (vec![1.0, 2.0], vec![1.0, f64::INFINITY]),
        (vec![f64::NEG_INFINITY], vec![f64::NEG_INFINITY]),
    ] {
        let deviation = max_scaled_deviation(&a, &b);
        assert!(deviation.is_nan(), "expected NaN, got {deviation}");
        // Neither the "left init" nor the "still at init" reading is granted.
        assert!(!(deviation >= INIT_ESCAPE_STEP_S));
        assert!(!(deviation < INIT_ESCAPE_STEP_S));
    }

    // A length mismatch is a bug, not a shorter comparison: it reports NaN rather
    // than silently comparing the common prefix (which here would read 0.0 —
    // "still at init" — and hide the real 9.0 deviation).
    //
    // Both behaviours are correct and which one you get is a property of the
    // profile: the `debug_assert_eq!` guarding the same invariant fires where it is
    // live, and the NaN fallback is what a release build (and a user) gets. This
    // was `#[cfg(not(debug_assertions))]` until #1248 pointed the coverage jobs at
    // `ci-cov`, where the guards ARE live — a cfg-gated assertion does not fail
    // there, it silently stops existing in the only jobs that ran it
    // (`outer_optimizer.rs:692` went from 1 hit to 0). Assert whichever the current
    // build promises instead.
    //
    // The panic hook is left alone deliberately, so the expected panic prints under
    // a guarded profile. Swapping in a silent hook and restoring it is process-
    // global and races with the parallel harness — see `guard_fired` in
    // `src/types_tests.rs` for the interleaving that silences the whole process.
    let mismatched = std::panic::catch_unwind(|| max_scaled_deviation(&[1.0, 10.0], &[1.0]));
    if cfg!(debug_assertions) {
        assert!(
            mismatched.is_err(),
            "the `debug_assert_eq!` on the length invariant did not fire, even \
             though this build has debug-assertions on"
        );
    } else {
        assert!(
            mismatched.expect("no guard in a release-derived build").is_nan(),
            "a length mismatch must report NaN once the guard is compiled out"
        );
    }
}

/// Regression test for the original issue #55 symptom: SLSQP optimizing
/// a multi-theta mu-referenced FOCEI fit terminated with theta byte-
/// identical to init. The cap doesn't restore SLSQP to LBFGS's optimum
/// (the QP is still less aggressive than a line-search method on this
/// objective), but it does guarantee meaningful movement and a real OFV
/// improvement — the failure mode of "looks converged, didn't run".
///
/// Gated under `slow-tests` because it calls fit() to convergence.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn test_slsqp_moves_on_mu_referenced_two_cpt_oral_cov() {
    use crate::api::fit_from_files;
    use crate::types::{EstimationMethod, FitOptions, Optimizer};

    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        optimizer: Optimizer::Slsqp,
        outer_maxiter: 200,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let model_path = "examples/two_cpt_oral_cov.ferx";
    let data_path = "data/two_cpt_oral_cov.csv";
    let result =
        fit_from_files(model_path, Some(data_path), None, Some(opts)).expect("fit should succeed");

    // Initial theta from the .ferx file: [4.0, 40.0, 8.0, 80.0, 1.0, 0.6, 0.3].
    let init = [4.0, 40.0, 8.0, 80.0, 1.0, 0.6, 0.3];
    let max_rel_delta = result
        .theta
        .iter()
        .zip(init.iter())
        .map(|(t, i)| ((t - i) / i).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_rel_delta > 0.01,
        "SLSQP didn't move (max relative theta change = {:.4e}); \
             this is the issue #55 byte-identical-theta regression.\n\
             theta = {:?}\ninit  = {:?}",
        max_rel_delta,
        result.theta,
        init,
    );

    // OFV at init on this model + data is around -1040; LBFGS finds
    // ≈ -1198. SLSQP-with-cap reaches ≈ -1182. Assert at least a
    // 100-unit OFV improvement so we catch silent regressions where
    // SLSQP only moves by a hair.
    assert!(
        result.ofv < -1140.0,
        "SLSQP OFV = {:.2} is too close to init (-1040); cap may be \
             overly aggressive and throttling convergence.",
        result.ofv,
    );
}

// ── built-in BFGS optimizer (non-NLopt path) ─────────────────────────────

/// Drives the `Optimizer::Bfgs` branch of `optimize_population` for a few
/// outer iterations. Exercises `optimize_bfgs`, `bfgs_update`, and
/// `backtracking_line_search_probing` end-to-end on a tiny 1-cpt IV problem
/// without running to convergence (fast, Tier-1).
#[test]
fn bfgs_optimizer_runs_and_improves_ofv() {
    use crate::types::{EstimationMethod, FitOptions, Optimizer};
    let model = make_model();
    let population = make_population(4);
    let opts = FitOptions {
        method: EstimationMethod::Foce,
        optimizer: Optimizer::Bfgs,
        outer_maxiter: 5,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };

    // OFV at the initial point, for an improvement comparison.
    let init_ofv = {
        let init = optimize_population(
            &model,
            &population,
            &model.default_params,
            &FitOptions {
                optimizer: Optimizer::Bfgs,
                outer_maxiter: 0,
                run_covariance_step: false,
                ..opts.clone()
            },
        );
        init.ofv
    };

    let result = optimize_population(&model, &population, &model.default_params, &opts);
    assert!(result.ofv.is_finite(), "BFGS produced non-finite OFV");
    assert_eq!(result.eta_hats.len(), population.subjects.len());
    // Built-in BFGS does not export a final gradient (NLopt-only field).
    assert!(result.final_gradient.is_none());
    // A handful of iterations should not make the OFV worse.
    assert!(
        result.ofv <= init_ofv + 1e-6,
        "BFGS worsened OFV: init={init_ofv:.4} final={:.4}",
        result.ofv
    );
}

/// Built-in BFGS with the optimizer trace active must emit the per-parameter
/// `val:*` / `grad:*` columns (#640) via the second `write_foce` call site,
/// and the gradient columns must reconstruct the `grad_norm` column.
#[test]
fn bfgs_trace_emits_per_param_columns() {
    use crate::types::{EstimationMethod, FitOptions, Optimizer};
    let model = make_model();
    let population = make_population(4);
    let coord_names = crate::estimation::parameterization::coordinate_names(&model.default_params);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = format!("/tmp/ferx_trace_bfgs_param_{}_{}.csv", std::process::id(), nanos);
    crate::estimation::trace::init(path.clone(), &coord_names).unwrap();
    let opts = FitOptions {
        method: EstimationMethod::Foce,
        optimizer: Optimizer::Bfgs,
        outer_maxiter: 3,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let _ = optimize_population(&model, &population, &model.default_params, &opts);
    crate::estimation::trace::finish();

    let contents = std::fs::read_to_string(&path).unwrap();
    let mut lines = contents.lines();
    let header = lines.next().unwrap();
    assert!(header.contains("val:"), "header missing val columns: {header}");
    assert!(header.contains("grad:"), "header missing grad columns");
    let n_coords = coord_names.len();
    let fixed = 17;
    // Find a data row with a finite grad_norm and check the invariant.
    let cols_of = |l: &str| l.split(',').map(String::from).collect::<Vec<_>>();
    let hdr = cols_of(header);
    let gn_idx = hdr.iter().position(|c| c == "grad_norm").unwrap();
    let mut checked = false;
    for row in lines {
        let c = cols_of(row);
        assert_eq!(c.len(), fixed + 2 * n_coords, "row column count");
        if c[gn_idx] == "NA" {
            continue;
        }
        let gn: f64 = c[gn_idx].parse().unwrap();
        let mut sq = 0.0;
        for i in (fixed + n_coords)..(fixed + 2 * n_coords) {
            if let Ok(v) = c[i].parse::<f64>() {
                sq += v * v;
            }
        }
        assert!(
            (sq.sqrt() - gn).abs() <= 1e-6 * gn.abs().max(1.0),
            "grad cols must reconstruct grad_norm: recon={} grad_norm={}",
            sq.sqrt(),
            gn
        );
        checked = true;
        break;
    }
    assert!(checked, "expected at least one row with a finite grad_norm");
    std::fs::remove_file(&path).ok();
}

/// Gradient-mode NLopt (SLSQP) with the trace active must emit the
/// per-parameter columns via the *nlopt* `write_foce` call site — the branch
/// that snapshots `grad_vec_for_trace` (now guarded by `is_active`). The
/// built-in-BFGS test above covers a different site; SLSQP is otherwise only
/// reached by slow fits, so this registers PR coverage for the nlopt path.
#[test]
fn nlopt_gradient_trace_emits_per_param_columns() {
    use crate::types::{EstimationMethod, FitOptions, Optimizer};
    let model = make_model();
    let population = make_population(4);
    let coord_names = crate::estimation::parameterization::coordinate_names(&model.default_params);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = format!("/tmp/ferx_trace_slsqp_param_{}_{}.csv", std::process::id(), nanos);
    crate::estimation::trace::init(path.clone(), &coord_names).unwrap();
    let opts = FitOptions {
        method: EstimationMethod::Foce,
        optimizer: Optimizer::Slsqp,
        outer_maxiter: 3,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let _ = optimize_population(&model, &population, &model.default_params, &opts);
    crate::estimation::trace::finish();

    let contents = std::fs::read_to_string(&path).unwrap();
    let mut lines = contents.lines();
    let header: Vec<String> = lines.next().unwrap().split(',').map(String::from).collect();
    assert!(header.iter().any(|c| c.starts_with("val:")));
    assert!(header.iter().any(|c| c.starts_with("grad:")));
    let n_coords = coord_names.len();
    let fixed = 17;
    let gn_idx = header.iter().position(|c| c == "grad_norm").unwrap();
    let mut checked = false;
    for row in lines {
        let c: Vec<String> = row.split(',').map(String::from).collect();
        assert_eq!(c.len(), fixed + 2 * n_coords, "row column count");
        if c[gn_idx] == "NA" {
            continue;
        }
        let gn: f64 = c[gn_idx].parse().unwrap();
        let mut sq = 0.0;
        for i in (fixed + n_coords)..(fixed + 2 * n_coords) {
            if let Ok(v) = c[i].parse::<f64>() {
                sq += v * v;
            }
        }
        assert!(
            (sq.sqrt() - gn).abs() <= 1e-6 * gn.abs().max(1.0),
            "grad cols must reconstruct grad_norm: recon={} grad_norm={}",
            sq.sqrt(),
            gn
        );
        checked = true;
        break;
    }
    assert!(checked, "expected at least one row with a finite grad_norm");
    std::fs::remove_file(&path).ok();
}

/// The `method` column every row of an unprofiled fit's trace carries, under `method`,
/// `n_agq` and `optimizer` (which picks the `write_foce` call site: SLSQP the NLopt one,
/// built-in BFGS the other).
fn traced_methods(
    method: crate::types::EstimationMethod, n_agq: usize, optimizer: crate::types::Optimizer,
) -> Vec<String> {
    // A parsed model in the analytic scope: `focei, n_agq > 1` needs it (`fit` rejects it
    // outside with `E_FOCEI_NAGQ_UNSUPPORTED`), and the hand-built `make_model` routes to
    // FD, where that objective returns the sentinel and BFGS writes no row.
    let model = crate::parser::model_parser::parse_model_file(std::path::Path::new(
        "examples/warfarin.ferx",
    ))
    .expect("warfarin parses");
    let mut population =
        crate::read_nonmem_csv(std::path::Path::new("data/warfarin.csv"), None, None)
            .expect("warfarin data loads");
    population.subjects.truncate(4);
    let coord_names = crate::estimation::parameterization::coordinate_names(&model.default_params);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
        "ferx_trace_label_{method:?}_{n_agq}_{optimizer:?}_{}_{nanos}.csv",
        std::process::id()
    ));
    let path_s = path.to_str().unwrap().to_string();
    crate::estimation::trace::init(path_s, &coord_names).unwrap();
    let opts = crate::types::FitOptions {
        method,
        n_agq,
        interaction: crate::types::interaction_for(method, true),
        optimizer,
        outer_maxiter: 2,
        run_covariance_step: false,
        ..crate::types::FitOptions::default()
    };
    let _ = optimize_population(&model, &population, &model.default_params, &opts);
    crate::estimation::trace::finish();
    let contents = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).ok();
    let mut lines = contents.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let col = header.iter().position(|c| *c == "method").unwrap();
    lines.map(|l| l.split(',').nth(col).unwrap().to_string()).collect()
}

/// #2552: an unprofiled fit's trace names the objective it scores, at both `write_foce`
/// sites. Both sites used to match only `FoceI`, so `laplace` was traced `foce` and
/// `focei, n_agq = 3` (AGQ) `focei`. Each case asserts its own label on every row, so a
/// site writing the wrong name — or a helper collapsing two estimators onto one label —
/// fails here.
#[test]
fn an_unprofiled_fit_traces_the_objective_it_scores() {
    use crate::types::{EstimationMethod as M, Optimizer as O};
    for optimizer in [O::Slsqp, O::Bfgs] {
        for (method, n_agq, want) in [
            (M::Foce, 1, "foce"),
            (M::FoceI, 1, "focei"),
            (M::Laplace, 1, "laplace"),
            (M::FoceI, 3, "agq"),
        ] {
            let rows = traced_methods(method, n_agq, optimizer);
            let case = format!("{method:?}, n_agq = {n_agq}, {optimizer:?}");
            assert!(!rows.is_empty(), "{case}: no trace rows");
            assert!(rows.iter().all(|r| r == want), "{case}: {rows:?}, want {want}");
        }
    }
}

// ── global pre-search (CRS2-LM) ──────────────────────────────────────────

/// Exercises the `run_global_presearch` branch. CRS2-LM may be absent from
/// the linked NLopt build; in that case the pre-search returns `Err` and a
/// `global_search disabled` warning is recorded. Either way the run must
/// finish with a finite OFV — this test just ensures the branch is taken
/// and handled gracefully (small `global_maxeval` keeps it fast).
#[test]
fn global_presearch_branch_runs_or_warns() {
    use crate::types::{EstimationMethod, FitOptions, Optimizer};
    let model = make_model();
    let population = make_population(4);
    let opts = FitOptions {
        method: EstimationMethod::Foce,
        optimizer: Optimizer::Bobyqa,
        outer_maxiter: 3,
        global_search: true,
        global_maxeval: 8,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let result = optimize_population(&model, &population, &model.default_params, &opts);
    assert!(result.ofv.is_finite(), "presearch run produced non-finite OFV");
    // #713: with `run_covariance_step = false` the covariance block never
    // runs, so its timer must report exactly 0.0, not a stray near-zero
    // `Instant::now()` reading.
    assert_eq!(result.covariance_wall_time_secs, 0.0);
}

/// #2014 review: every global pre-search solve starts from all-zero EBEs, which the
/// inner loop treats as cold, so without `presearch_probe_options` each CRS2-LM probe
/// runs the guarded multi-start (10× the pre-search on `examples/schnider.ferx`). The
/// pre-search must run none. The other side of the gate is the same all-zero solve
/// under the fit's own options, which must multi-start on this fixture; otherwise the
/// zero count would hold for a fixture that never reaches the gate.
#[test]
fn global_presearch_probes_skip_the_inner_multistart() {
    use crate::estimation::inner_optimizer::{EBE_MULTISTARTS_STARTED, EBE_SOLVES_STARTED};
    use crate::types::{EstimationMethod, FitOptions};
    let model = make_model();
    let population = make_population(4);
    let opts = FitOptions {
        method: EstimationMethod::Foce,
        global_search: true,
        global_maxeval: 8,
        inner_restarts: 1,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let init = &model.default_params;
    let x0 = pack_params(init);
    let bounds = compute_bounds(init);
    let scale = vec![1.0; x0.len()];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(crate::FIT_RAYON_STACK_SIZE)
        .build()
        .unwrap();
    let counts =
        || (EBE_SOLVES_STARTED.with(|n| n.get()), EBE_MULTISTARTS_STARTED.with(|n| n.get()));

    let (pre, solves, multistarts) = pool.install(|| {
        let (s0, m0) = counts();
        let pre = run_global_presearch(
            &model,
            &population,
            init,
            &opts,
            &scale,
            &bounds.lower,
            &bounds.upper,
            &x0,
        );
        let (s1, m1) = counts();
        (pre, s1 - s0, m1 - m0)
    });
    if let Err(e) = pre {
        // The linked NLopt has no CRS2-LM; `global_presearch_branch_runs_or_warns`
        // covers that arm.
        eprintln!("skipped: {e}");
        return;
    }
    // The initial-point evaluation plus 8 probes, one solve per subject each.
    assert_eq!(solves, 9 * population.subjects.len(), "pre-search solve count");
    assert_eq!(multistarts, 0, "a pre-search probe ran the inner multi-start");

    let fit_side = pool.install(|| {
        let (_, m0) = counts();
        let zeros = vec![DVector::zeros(model.n_eta); population.subjects.len()];
        let mu_k = compute_mu_k(&model, &init.theta, opts.mu_referencing);
        let _ = run_inner_loop_and_nll(
            &model,
            &population,
            init,
            &opts,
            Some(&zeros),
            PrevEtas::Placeholder,
            Some(&mu_k),
            None,
            None,
        );
        counts().1 - m0
    });
    assert_eq!(
        fit_side,
        population.subjects.len(),
        "an all-zero solve under the fit's own options must multi-start every subject"
    );
}

// ── Covariance Hessian throughput benchmark (issue #209) ─────────────────
//
// Run with:  cargo test --lib --no-default-features --features ci \
//              bench_cov_hessian -- --ignored --nocapture

#[test]
#[ignore = "benchmark: optimized serial-vs-Rayon population NLL"]
fn bench_small_population_nll_dispatch() {
    use rayon::prelude::*;
    use std::hint::black_box;
    use std::time::Instant;

    let model = make_model();
    let params = &model.default_params;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    pool.install(|| {
        for n_subj in [1usize, 2, 4, 8, 16, 32] {
            let population = make_population(n_subj);
            let eta_hats: Vec<DVector<f64>> =
                (0..n_subj).map(|_| DVector::zeros(1)).collect();
            let h_matrices: Vec<DMatrix<f64>> = (0..n_subj)
                .map(|_| DMatrix::from_element(3, 1, 0.1))
                .collect();
            let eval = |i: usize| {
                subject_nll(
                    &model,
                    &population.subjects[i],
                    params,
                    &eta_hats[i],
                    &h_matrices[i],
                    &[],
                    true,
                )
            };
            let serial_once = || -> f64 {
                let values: Vec<f64> = (0..n_subj).map(&eval).collect();
                values.iter().sum()
            };
            let parallel_once = || -> f64 {
                let values: Vec<f64> = (0..n_subj).into_par_iter().map(&eval).collect();
                values.iter().sum()
            };
            assert_eq!(serial_once().to_bits(), parallel_once().to_bits());
            for _ in 0..20 {
                black_box(serial_once());
                black_box(parallel_once());
            }
            let mut serial = Vec::with_capacity(31);
            let mut parallel = Vec::with_capacity(31);
            for rep in 0..31 {
                if rep % 2 == 0 {
                    let start = Instant::now();
                    black_box(serial_once());
                    serial.push(start.elapsed());
                    let start = Instant::now();
                    black_box(parallel_once());
                    parallel.push(start.elapsed());
                } else {
                    let start = Instant::now();
                    black_box(parallel_once());
                    parallel.push(start.elapsed());
                    let start = Instant::now();
                    black_box(serial_once());
                    serial.push(start.elapsed());
                }
            }
            serial.sort_unstable();
            parallel.sort_unstable();
            eprintln!(
                "n={n_subj}: serial median={:?} range={:?}..{:?}; parallel median={:?} range={:?}..{:?}; serial/parallel={:.3}x",
                serial[15], serial[0], serial[30], parallel[15], parallel[0], parallel[30],
                serial[15].as_secs_f64() / parallel[15].as_secs_f64(),
            );
        }
    });
}

/// Measures wall time for the gradient-FD Hessian (new path, issue #209) vs
/// the legacy scalar-FD Hessian (reconstructed inline) on the same setup.
///
/// n_free = 4 (2 theta + 1 omega + 1 sigma).
/// Old: ~2·n_free² = 32 OFV evaluations.
/// New: n_free+1 = 5 gradient evaluations.
#[test]
#[ignore = "benchmark: run with -- --ignored --nocapture"]
fn bench_cov_hessian_throughput() {
    use std::time::Instant;

    let model = make_model();
    let template = &model.default_params;
    let population = make_population(30);
    let n_subj = 30;
    let n_obs = 3;
    let n_eta = 1;
    let x = pack_params(template);
    let bounds = compute_bounds(template);
    let n = x.len();
    let options = FitOptions::default();

    let eta_hats: Vec<DVector<f64>> = (0..n_subj).map(|_| DVector::zeros(n_eta)).collect();
    let h_matrices: Vec<nalgebra::DMatrix<f64>> =
        (0..n_subj).map(|_| nalgebra::DMatrix::from_element(n_obs, n_eta, 0.1)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![]; n_subj];

    let fixed_mask = packed_fixed_mask(template);
    let free_idx: Vec<usize> = (0..n).filter(|&i| !fixed_mask[i]).collect();
    let eps = 1e-2;

    // ── Scalar-FD Hessian (old path, reconstructed inline) ────────────
    let ofv_at = |xv: &[f64]| -> f64 {
        let p = unpack_params(xv, template);
        let foce =
            pop_nll(&model, &population, &p, &eta_hats, &h_matrices, &kappas, options.interaction);
        let omega_inv = p.omega.matrix.clone().cholesky().unwrap().inverse();
        let n_e = p.omega.dim();
        let log_det = 2.0 * (0..n_e).map(|i| p.omega.chol[(i, i)].ln()).sum::<f64>();
        let om_terms: f64 = eta_hats.iter().map(|eta| eta.dot(&(&omega_inv * eta)) + log_det).sum();
        2.0 * foce + om_terms
    };
    let f0 = ofv_at(&x);

    const REPS: u32 = 20;
    let t0 = Instant::now();
    for _ in 0..REPS {
        let mut hess = DMatrix::zeros(n, n);
        let mut xij = x.clone();
        for &i in &free_idx {
            let hi = eps * (1.0 + x[i].abs());
            xij[i] = x[i] + hi;
            let fp = ofv_at(&xij);
            xij[i] = x[i] - hi;
            let fm = ofv_at(&xij);
            xij[i] = x[i];
            if ((fp - 2.0 * f0 + fm) / (hi * hi)).is_finite() {
                hess[(i, i)] = (fp - 2.0 * f0 + fm) / (hi * hi);
            }
            for &j in &free_idx {
                if j <= i {
                    continue;
                }
                let hj = eps * (1.0 + x[j].abs());
                xij[i] = x[i] + hi;
                xij[j] = x[j] + hj;
                let fpp = ofv_at(&xij);
                xij[j] = x[j] - hj;
                let fpm = ofv_at(&xij);
                xij[i] = x[i] - hi;
                let fmm = ofv_at(&xij);
                xij[j] = x[j] + hj;
                let fmp = ofv_at(&xij);
                xij[i] = x[i];
                xij[j] = x[j];
                let v = (fpp - fpm - fmp + fmm) / (4.0 * hi * hj);
                if v.is_finite() {
                    hess[(i, j)] = v;
                    hess[(j, i)] = v;
                }
            }
        }
        std::hint::black_box(hess);
    }
    let scalar_ms = t0.elapsed().as_secs_f64() * 1000.0 / REPS as f64;

    // ── Gradient-FD Hessian (new path) ───────────────────────────────
    let t1 = Instant::now();
    for _ in 0..REPS {
        let mut hess = DMatrix::zeros(n, n);
        let g0 = covariance_gradient(
            &x,
            template,
            &model,
            &population,
            &eta_hats,
            &h_matrices,
            &kappas,
            &bounds,
            &options,
        );
        for &k in &free_idx {
            let hk = eps * (1.0 + x[k].abs());
            let mut xp = x.clone();
            xp[k] += hk;
            let gp = covariance_gradient(
                &xp,
                template,
                &model,
                &population,
                &eta_hats,
                &h_matrices,
                &kappas,
                &bounds,
                &options,
            );
            for &j in &free_idx {
                let v = (gp[j] - g0[j]) / hk;
                if v.is_finite() {
                    hess[(j, k)] = v;
                }
            }
        }
        std::hint::black_box(hess);
    }
    let grad_ms = t1.elapsed().as_secs_f64() * 1000.0 / REPS as f64;

    println!(
        "\n── Covariance Hessian throughput (n_free={}, n_subj={}) ──────────",
        free_idx.len(),
        n_subj
    );
    println!("  scalar-FD (old): {:.2}ms/Hessian", scalar_ms);
    println!("  gradient-FD (new): {:.2}ms/Hessian", grad_ms);
    println!("  speedup: {:.1}×", scalar_ms / grad_ms);
}

// ── build_non_pd_fallback_proposal ───────────────────────────────────────

/// Diagonal 2×2 Hessian with one negative eigenvalue (-2) and one positive
/// (4). The proposal covariance should have eigenvalues inflation / |λ_i|,
/// inflated by factor 4: so 4/2 = 2.0 and 4/4 = 1.0.
#[test]
fn build_fallback_proposal_is_pd_and_inflated() {
    let hess = DMatrix::from_row_slice(2, 2, &[-2.0_f64, 0.0, 0.0, 4.0]);
    let free_idx = [0usize, 1];
    let proposal =
        build_non_pd_fallback_proposal(&hess, &free_idx, 2, 4.0, &[CoordUnits::Dimensionless; 2]);
    // Result must be symmetric PD.
    assert!(proposal[(0, 0)] > 0.0, "diagonal must be positive");
    assert!(proposal[(1, 1)] > 0.0, "diagonal must be positive");
    assert!((proposal[(0, 1)] - proposal[(1, 0)]).abs() < 1e-12, "must be symmetric");
    // Eigenvalues of the proposal should be inflation / |original eigenvalue|.
    let eig = SymmetricEigen::new(proposal.clone());
    let mut evs: Vec<f64> = eig.eigenvalues.iter().cloned().collect();
    evs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // Expected: [4/4, 4/2] = [1.0, 2.0]
    assert!((evs[0] - 1.0).abs() < 1e-10, "smaller eigenvalue should be 1.0: {:?}", evs);
    assert!((evs[1] - 2.0).abs() < 1e-10, "larger eigenvalue should be 2.0: {:?}", evs);
}

/// Fixed parameter (index 2 absent from free_idx) stays zero in full matrix.
#[test]
fn build_fallback_proposal_zeros_fixed_params() {
    let hess = DMatrix::from_row_slice(1, 1, &[2.0_f64]);
    let free_idx = [0usize];
    let proposal =
        build_non_pd_fallback_proposal(&hess, &free_idx, 3, 4.0, &[CoordUnits::Dimensionless; 1]);
    assert_eq!(proposal.nrows(), 3);
    assert_eq!(proposal.ncols(), 3);
    assert!(proposal[(0, 0)] > 0.0, "free param row/col must be non-zero");
    assert_eq!(proposal[(1, 1)], 0.0, "fixed param row/col must be zero");
    assert_eq!(proposal[(2, 2)], 0.0, "fixed param row/col must be zero");
}

/// A near-zero eigenvalue must be floored *relative* to the largest, capping
/// the proposal's condition number at `FALLBACK_PROPOSAL_MAX_COND`. With the
/// old absolute `1e-10` floor a 1e-9 eigenvalue would give a variance of
/// 4/1e-9 = 4e9 (and a 1e12 condition number) — far enough to scatter every
/// SIR draw out of bounds. The relative floor caps it at 4/(λ_max/1e8).
#[test]
fn build_fallback_proposal_caps_condition_number() {
    // diag(1000, 1e-9): one well-determined direction, one near-flat.
    let hess = DMatrix::from_row_slice(2, 2, &[1000.0_f64, 0.0, 0.0, 1e-9]);
    let free_idx = [0usize, 1];
    let proposal =
        build_non_pd_fallback_proposal(&hess, &free_idx, 2, 4.0, &[CoordUnits::Dimensionless; 2]);
    let eig = SymmetricEigen::new(proposal.clone());
    let max_var = eig.eigenvalues.iter().cloned().fold(f64::MIN, f64::max);
    let min_var = eig.eigenvalues.iter().cloned().fold(f64::MAX, f64::min);
    // floor = 1000 / 1e8 = 1e-5 ⇒ largest variance = 4 / 1e-5 = 4e5,
    // well below the un-floored 4e9.
    assert!(
        max_var < 1e6,
        "near-zero direction variance must be capped by the relative floor, got {max_var:e}"
    );
    // Condition number of the proposal must not exceed the cap (allow a
    // little slack for the inflation/eigen round-trip).
    assert!(
        max_var / min_var <= FALLBACK_PROPOSAL_MAX_COND * 1.01,
        "proposal condition number {} exceeds cap {}",
        max_var / min_var,
        FALLBACK_PROPOSAL_MAX_COND
    );
}

/// #2179: the fallback proposal's relative floor must not see an identity-packed θ's units.
/// Writing coordinate 1 in units `k` times smaller divides its row and column of the Hessian by
/// `k`. Unflagged, at `k = 1e6` its curvature (`2e-12`) falls under `|λ|_max / 1e8 = 4e-8`, and at
/// `k = 1e-6` its `2e12` lifts the floor to `2e4` over both other directions. Flagged, the
/// proposal at every `k` is the `k = 1` one with row and column 1 scaled by `k`, each entry
/// relative to `sqrt(Pᵢᵢ Pⱼⱼ)`. The straddle: unflagged, the same Hessians miss it by orders
/// of magnitude.
#[test]
fn build_fallback_proposal_is_unit_free_for_an_identity_theta() {
    let hess = DMatrix::from_row_slice(3, 3, &[4.0, 0.5, 0.2, 0.5, 2.0, 0.3, 0.2, 0.3, -1.0]);
    let units = [CoordUnits::Dimensionless, CoordUnits::IdentityTheta, CoordUnits::Dimensionless];
    let f = |k: f64, i: usize| if i == 1 { k } else { 1.0 };
    let reference = build_non_pd_fallback_proposal(&hess, &[0, 1, 2], 3, 4.0, &units);
    let worst_gap = |p: &DMatrix<f64>, k: f64| {
        let mut worst = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                assert!(p[(i, j)].is_finite(), "k = {k}: P({i},{j}) = {}", p[(i, j)]);
                let want = reference[(i, j)] * f(k, i) * f(k, j);
                let scale = (reference[(i, i)] * reference[(j, j)]).sqrt() * f(k, i) * f(k, j);
                worst = worst.max((p[(i, j)] - want).abs() / scale);
            }
        }
        worst
    };
    for k in [1e6, 1e-6] {
        let hess_k = DMatrix::from_fn(3, 3, |i, j| hess[(i, j)] / (f(k, i) * f(k, j)));
        let flagged = build_non_pd_fallback_proposal(&hess_k, &[0, 1, 2], 3, 4.0, &units);
        let worst = worst_gap(&flagged, k);
        eprintln!("k = {k:e}: worst rel {worst:.3e}");
        // Measured: 4.7e-16 (k = 1e6), 5.8e-16 (k = 1e-6); bound 1e-12. Unflagged: ~1.0 at both.
        assert!(worst < 1e-12, "k = {k}: worst rel {worst}");

        let unflagged = build_non_pd_fallback_proposal(
            &hess_k,
            &[0, 1, 2],
            3,
            4.0,
            &[CoordUnits::Dimensionless; 3],
        );
        let miss = worst_gap(&unflagged, k);
        eprintln!("k = {k:e}: unflagged worst rel {miss:.3e}");
        assert!(miss > 1e-2, "k = {k}: the fixture no longer reaches the floor unflagged");
    }
}

// ── select_fd_step ───────────────────────────────────────────────────────

/// When all stencils are finite from the start, no halvings occur and the
/// initial step is returned unchanged.
#[test]
fn select_fd_step_no_halving_needed() {
    let ofv = |x: &[f64]| x[0] * x[0] + x[1] * x[1];
    let x_hat = [1.0f64, 2.0];
    let free_idx = [0usize, 1];
    let f0 = ofv(&x_hat);
    let step = select_fd_step(&x_hat, &free_idx, &[1.0; 2], 0.01, f0, &ofv, &FitOptions::default());
    let (eps, halvings) = (step.eps, step.n_halvings);
    assert_eq!(eps, 0.01, "step should be unchanged");
    assert_eq!(halvings, 0, "no halvings expected");
}

/// When the initial step causes overflow (NaN stencils), the function halves
/// until stencils are finite and returns the reduced step.
#[test]
fn select_fd_step_halves_on_overflow() {
    // Returns NaN whenever |x[0]| >= 0.5 — simulates model overflow.
    let ofv = |x: &[f64]| {
        if x[0].abs() >= 0.5 {
            f64::NAN
        } else {
            x[0] * x[0]
        }
    };
    let x_hat = [0.0f64];
    let free_idx = [0usize];
    let f0 = 0.0f64;
    // initial_eps=1.0 → hi=1.0 → x=1.0 ≥ 0.5 → NaN → halve
    // eps=0.5 → hi=0.5 → x=0.5 ≥ 0.5 → NaN → halve
    // eps=0.25 → hi=0.25 → x=0.25 < 0.5 → 0.0625 → OK
    let step = select_fd_step(&x_hat, &free_idx, &[1.0], 1.0, f0, &ofv, &FitOptions::default());
    let (eps, halvings) = (step.eps, step.n_halvings);
    assert_eq!(eps, 0.25, "should have halved twice");
    assert_eq!(halvings, 2);
    // Verify the chosen step actually produces finite stencils.
    let hi = eps * (1.0 + x_hat[0].abs());
    let fp = ofv(&[x_hat[0] + hi]);
    let fm = ofv(&[x_hat[0] - hi]);
    assert!(fp.is_finite() && fm.is_finite());
}

/// Empty free_idx — vacuously all OK, returns initial eps without halvings.
#[test]
fn select_fd_step_empty_free_idx() {
    let ofv = |_x: &[f64]| f64::NAN; // would fail any real stencil
    let step = select_fd_step(&[1.0], &[], &[1.0], 0.01, 0.0, &ofv, &FitOptions::default());
    let (eps, halvings) = (step.eps, step.n_halvings);
    assert_eq!(eps, 0.01);
    assert_eq!(halvings, 0);
}

/// Regression: a stencil whose *numerator* (fp − 2·f0 + fm) is finite but
/// whose *quotient* (÷ hi²) overflows must not be accepted at halvings == 0.
/// The old numerator-only check declared this step usable, then the FD loop —
/// which divides — rejected the diagonal and the covariance step failed
/// without ever halving. select_fd_step now applies the same quotient the FD
/// loop does, so it recognises the step as unusable (and exhausts its
/// halvings rather than falsely reporting success on the first try).
#[test]
fn select_fd_step_rejects_finite_numerator_infinite_quotient() {
    // f0 = 0; any non-zero perturbation returns 1e200, so the numerator is a
    // finite 2e200 but hi² is ~1e-200, making the quotient overflow to +inf.
    let ofv = |x: &[f64]| if x[0] == 0.0 { 0.0 } else { 1e200 };
    let x_hat = [0.0f64];
    let free_idx = [0usize];
    let f0 = 0.0f64;
    let initial_eps = 1e-100;
    // Numerator is finite (the old check would accept immediately) …
    let hi = initial_eps * (1.0 + x_hat[0].abs());
    let numerator = ofv(&[hi]) - 2.0 * f0 + ofv(&[-hi]);
    assert!(numerator.is_finite(), "test setup: numerator must be finite");
    assert!(!(numerator / (hi * hi)).is_finite(), "test setup: quotient must overflow");
    // … but the quotient overflows, so the step is not accepted on the first
    // pass: halvings > 0 (smaller steps can't rescue this pathological case,
    // so it exhausts the budget — the point is it did not return 0).
    let halvings =
        select_fd_step(&x_hat, &free_idx, &[1.0], initial_eps, f0, &ofv, &FitOptions::default())
            .n_halvings;
    assert!(
        halvings > 0,
        "finite-numerator/infinite-quotient step must not be accepted at halvings == 0"
    );
}

/// `outer_maxiter == 0` is evaluation-only (NONMEM `MAXEVAL=0`): every
/// optimizer must report the *initial*-point objective with zero iterations,
/// and the value must be identical across optimizers. Regression for #562:
/// the gradient NLopt path set `set_maxeval(0)` — which NLopt reads as "no
/// limit" — so `NloptLbfgs`/`Slsqp`/`Mma` silently ran a full fit on a
/// `maxiter = 0` request, making the reported "init" OFV optimizer- and
/// platform-dependent.
#[test]
fn outer_maxiter_zero_is_eval_only_and_optimizer_independent() {
    let model = make_model();
    let population = make_population(3);
    let template = &model.default_params;

    // Reference init objective, computed through the same pack/unpack/clamp
    // round-trip the optimizer entry uses, so the comparison is exact.
    let mut x = pack_params(template);
    clamp_to_bounds(&mut x, &compute_bounds(template));
    let init_params = unpack_params(&x, template);
    let mu_k = compute_mu_k(&model, &init_params.theta, true);
    let cold: Vec<DVector<f64>> =
        (0..population.subjects.len()).map(|_| DVector::zeros(model.n_eta)).collect();
    let (ehs, hms, _, kappas) = run_inner_loop_warm(
        &model,
        &population,
        &init_params,
        200,
        1e-6,
        Some(&cold),
        Some(&mu_k),
        0,
        0,
    );
    let init_ofv = 2.0 * pop_nll(&model, &population, &init_params, &ehs, &hms, &kappas, true);
    assert!(init_ofv.is_finite(), "test setup: init OFV must be finite");

    let base = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        outer_maxiter: 0,
        run_covariance_step: false,
        mu_referencing: true,
        ..FitOptions::default()
    };

    // The buggy path was `NloptLbfgs`; check it alongside the others (incl.
    // `Auto`, which resolves per-model) — all must agree and not iterate.
    for opt in [
        Optimizer::NloptLbfgs,
        Optimizer::Slsqp,
        Optimizer::Bobyqa,
        Optimizer::Bfgs,
        Optimizer::Auto,
    ] {
        let o = FitOptions { optimizer: opt, ..base.clone() };
        let r = optimize_population(&model, &population, template, &o);
        assert_eq!(r.n_iterations, 0, "maxiter=0 must not iterate ({opt:?})");
        assert!(!r.converged, "maxiter=0 must not claim convergence ({opt:?})");
        assert!(
            (r.ofv - init_ofv).abs() < 1e-9,
            "maxiter=0 OFV must equal the init objective for {opt:?}: got {} vs {init_ofv}",
            r.ofv
        );
    }

    // Counter-check: given a real budget, `NloptLbfgs` actually moves — so the
    // eval-only result above is a genuine skip, not a coincidence.
    let run = FitOptions { optimizer: Optimizer::NloptLbfgs, outer_maxiter: 50, ..base.clone() };
    let r = optimize_population(&model, &population, template, &run);
    assert!(
        r.ofv < init_ofv - 1e-6,
        "with a budget the optimizer should improve the OFV: {} vs init {init_ofv}",
        r.ofv
    );
}

// The end-to-end #960 convergence fix (analytic-gradient L-BFGS leaving init on
// warfarin FOCEI / the SS-oral fit) is guarded by the re-enabled slow tests
// (`warfarin_covariance_nonmem`, `ss_fit_smoke`, `covariance_method_sandwich`).
// It is deliberately *not* reproduced as a fast unit test: the synthetic
// `make_model()` is structurally FD-only (`indiv_param_partials::empty()` ⇒
// `analytic_outer_gradient_available` is false even under `GradientMethod::Auto`),
// and its scaled first-step gradient never overshoots, so the cap does not change
// its outcome — a unit "convergence" test here would pass with or without the fix
// and guard nothing. The cap's *mechanism* is covered fast instead by
// the `cap_scaled_gradient_*` rescale tests above and the #3153 turnover fits
// (`tests/opening_step_scale.rs`); the L-BFGS call site is exercised by the non-SLSQP fit in
// `non_convergence_reports_directly_without_second_optimization` below.

/// A non-SLSQP gradient primary that stops **non-converged** runs exactly one
/// outer optimization — there is no automatic SLSQP retry from the stop point
/// (issue #657, which removed `should_run_slsqp_fallback` and the second
/// `nlopt::Nlopt` run). Two invariants, both on the non-converged shape the
/// pre-#657 fallback actually fired on:
///   1. Non-convergence surfaces the "did not converge" warning directly.
///   2. Only one optimization runs; a re-added fallback would launch a *second*
///      full nlopt run from the endpoint, ~doubling the eval count.
///
/// Non-convergence is forced by the **evaluation budget**: the fit under test is
/// still descending when `maxeval` runs out, so NLopt returns `MaxEvalReached`,
/// which is not one of the statuses `optimize_nlopt_once` counts as converged.
/// That needs a start the model descends from steadily, which is what the
/// throwaway stage-1 fit produces; from `model.default_params` this model's
/// opening line search fails and the resulting long flat tail is reclassified as
/// a converged plateau (#751).
///
/// This setup has now been repaired three times, each because a fix elsewhere
/// removed the failure it was riding and left the test green but empty. The third is
/// #3153: with the opening step's objective scale a stage-1 fit of 8 iterations reaches the
/// optimum (28.6168) and a stage-2 fit of 8 converges inside its budget, so the stages are
/// now 1 and 3 iterations (88.9 → 29.4, cut off mid-descent). Pre-#960
/// it relied on the L-BFGS first-step stall. It then moved to a starved inner
/// loop (`inner_maxiter = 1`, `max_unconverged_frac = 0.0`), which turned out to
/// starve nothing once #1290 stopped the EBE cache from adopting a
/// guard-rejected eval's estimates: the guard fired on eval 1 only and the fit
/// converged at 59.79. Both shapes were *side effects* of defects, which is why
/// the asserts below now pin the mechanism (`evaluation budget`) and not only
/// the verdict.
#[test]
fn non_convergence_reports_directly_without_second_optimization() {
    let model = make_model();
    let population = make_population(3);
    let n = pack_params(&model.default_params).len();

    let outer_maxiter = 3;
    let base = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer: Optimizer::NloptLbfgs,
        outer_maxiter,
        run_covariance_step: false,
        mu_referencing: true,
        ..FitOptions::default()
    };

    // Stage 1 exists only to produce a start the fit under test descends from
    // steadily. From `model.default_params` this model's opening line search
    // fails almost immediately and NLopt returns `Failure` on a long flat tail,
    // which #751 reclassifies as a converged plateau — the one shape stage 2
    // must not have.
    let first = FitOptions { outer_maxiter: 1, ..base.clone() };
    let stage1 = optimize_population(&model, &population, &model.default_params, &first);
    let r = optimize_population(&model, &population, &stage1.params, &base);
    assert!(
        r.ofv < stage1.ofv - 1.0,
        "test setup: stage 2 must be mid-descent when the budget runs out \
         (stage 1 OFV {}, stage 2 OFV {})",
        stage1.ofv,
        r.ofv,
    );

    assert!(
        !r.converged,
        "test setup: a fit cut off mid-descent must not converge (OFV = {})",
        r.ofv
    );
    // Pin the mechanism, not just the verdict: this run is non-converged because
    // it spent its evaluation budget. Without this, a future change that turned
    // the shape back into a `Failure`-on-a-plateau would keep the test green for
    // a different reason — which is how this fixture has silently emptied twice
    // before (pre-#960 it rode the L-BFGS first-step stall; then a starved inner
    // loop, which #1290's warm-start anchoring stopped starving).
    assert!(
        r.warnings.iter().any(|w| w.contains("evaluation budget")),
        "expected the maxeval shape; got {:?}",
        r.warnings
    );
    assert!(
        r.warnings.iter().any(|w| w.contains("did not converge")),
        "non-convergence must surface the warning directly; got {:?}",
        r.warnings
    );
    // One optimization only. NLopt LD_LBFGS checks `maxeval` only between line
    // searches, so a single run can overrun `outer_maxiter * (n + 1)` (budget 15
    // on this model); a re-added fallback would add a *second* full nlopt run
    // from the endpoint, pushing the total toward ~2× that. Bound at
    // `2 * budget` cleanly separates the single run from a doubling.
    let single_budget = outer_maxiter as usize * (n + 1);
    assert!(
        r.n_iterations < 2 * single_budget,
        "expected a single optimization (< {} evals), got {} — a second \
         optimization (SLSQP fallback) appears to have run",
        2 * single_budget,
        r.n_iterations
    );
}

// ── #751: reclassifying a bare NLopt `Failure` at a plateaued optimum ──────────
//
// `failure_is_converged_plateau` is the pure decision behind treating a generic
// `NLOPT_FAILURE`/`FORCED_STOP` (returned by the analytic-gradient L-BFGS default
// once its line search can no longer beat an already-flat OFV) as convergence.
// It must accept a genuine plateau and reject a real early stall.

// Signature: (feasible_evals, last_sig_feasible_eval, best_seen, final,
// left_init).
// Every eval count/index is over *feasible* (unguarded) evals only, 1-based;
// `last_sig_feasible_eval == 1` means the last significant improvement was the
// first feasible eval (the baseline), i.e. the fit never descended.

#[test]
fn plateau_with_flat_tail_and_consistent_ofv_is_converged() {
    // Long flat tail (npde/schnider shape): last significant improvement was many
    // feasible evals before termination, and the cold-restart final OFV
    // reproduces best-seen.
    assert!(failure_is_converged_plateau(
        44, // feasible evals
        36, // last significant improvement → flat tail of 8 (≥ 5)
        Some(-286.004247),
        -286.004205, // ties best-seen to ~4e-5
        true,        // best point is far from init
    ));
}

#[test]
fn short_descending_tail_is_not_converged() {
    // SS-oral shape: the fit quits after ~5 evals still plunging — the last
    // improvement is the final feasible eval, so there is no flat tail at all.
    assert!(!failure_is_converged_plateau(5, 5, Some(83.26), 83.26, true));
    // Even one eval short of the minimum flat tail must stay unconverged.
    assert!(!failure_is_converged_plateau(
        10,
        10 - (PLATEAU_MIN_FLAT_EVALS - 1),
        Some(-100.0),
        -100.0,
        true,
    ));
}

// ── #2506: a fit that did not move because its start was already an optimum ───
//
// `failure_is_converged_plateau` measures displacement (`progress`, `left_init`), so it
// rejects a warm start at the MLE, which by construction has none: the issue's verbose
// trace is `flat_tail = 19, feasible_evals = 20, left init = false → converged = false`.
// The start probe asks the optimizer instead, and a start it verifies is reported as the
// probe's own result, with the probe's own verdict.

#[test]
fn the_start_probe_verdict_reads_the_probes_objective_against_the_starts() {
    let tol = START_PROBE_TOL;
    // A probe that found materially lower: the start was a stall, converged or not.
    assert_eq!(start_probe_verdict(100.0, 100.0 - 2.0 * tol, false), Some(false));
    assert_eq!(start_probe_verdict(100.0, 100.0 - 2.0 * tol, true), Some(false));
    // A probe that converged back to the start's objective, from either side of it.
    assert_eq!(start_probe_verdict(100.0, 100.0 - 0.5 * tol, true), Some(true));
    assert_eq!(start_probe_verdict(100.0, 100.0 + 0.5 * tol, true), Some(true));
    // The same objectives from a probe that did not converge say nothing.
    assert_eq!(start_probe_verdict(100.0, 100.0 - 0.5 * tol, false), None);
    assert_eq!(start_probe_verdict(100.0, 100.0 + 0.5 * tol, false), None);
    // A probe that converged higher went somewhere else: no evidence either way.
    assert_eq!(start_probe_verdict(100.0, 100.0 + 2.0 * tol, true), None);
    // An unusable objective on either side is never a verdict — `-inf` in particular
    // must not read as "found lower".
    assert_eq!(start_probe_verdict(100.0, f64::NEG_INFINITY, true), None);
    assert_eq!(start_probe_verdict(100.0, f64::NAN, true), None);
    assert_eq!(start_probe_verdict(f64::NAN, 100.0, true), None);
    assert_eq!(start_probe_verdict(1e20, 100.0, true), None);
}

#[test]
fn the_probe_start_moves_every_free_coordinate_inside_the_box() {
    let step = START_PROBE_STEP_S;
    let inf = f64::INFINITY;
    // Interior coordinates alternate in sign; a fixed one stays.
    let x = [0.0, 0.0, 0.0, 0.0];
    let fixed = [false, true, false, false];
    let p = perturbed_start(&x, &fixed, &[-inf; 4], &[inf; 4]).unwrap();
    assert_eq!(p, vec![step, 0.0, -step, step]);
    // A coordinate on a bound its turn would cross turns around: up on its upper bound,
    // down on its lower one.
    let p = perturbed_start(&[1.0], &[false], &[-inf], &[1.0]).unwrap();
    assert_eq!(p, vec![1.0 - step], "turned around on its upper bound");
    let p = perturbed_start(&[5.0, 0.0], &[false; 2], &[-inf, 0.0], &[inf, inf]).unwrap();
    assert_eq!(p, vec![5.0 + step, step], "turned around on its lower bound");
    // A coordinate with less than the step either way moves half the larger room and
    // stays inside the box.
    let p = perturbed_start(&[0.0, 0.0], &[false; 2], &[-0.02, -inf], &[0.06, inf]).unwrap();
    assert_eq!(p, vec![0.03, -step]);
    // That partial move alone is a probe, as long as it is an escape: 0.03 is, …
    assert_eq!(
        perturbed_start(&[0.0], &[false], &[-0.02], &[0.06]),
        Some(vec![0.03]),
        "a tight box that still leaves room for an escape"
    );
    // … 0.0075 is not, and neither is a sum of such moves: no probe.
    assert!(0.0075 < INIT_ESCAPE_STEP_S);
    assert_eq!(
        perturbed_start(&[0.0, 0.0], &[false; 2], &[-0.01; 2], &[0.015; 2]),
        None,
        "a box too tight for an escape"
    );
    assert_eq!(perturbed_start(&[0.0], &[true], &[-inf], &[inf]), None, "all fixed");
    // The step is the probe's own escape: one that converges back leaves *its* start.
    assert!(step >= INIT_ESCAPE_STEP_S);
}

// ── #833: which of the final inner loop's EBE candidates is reported ──────────

#[test]
fn the_lowest_objective_candidate_is_the_one_reported() {
    // Candidates are passed [cold, warm re-solve, incumbent-as-held].
    // FREM warfarin, measured: cold -167.95, the warm re-solve -174.91.
    assert_eq!(reported_candidate(&[-167.95, -174.91, -174.90]), 1);
    // The incumbent is a real candidate, not just a seed: `run_inner_loop_warm` is not
    // monotone from its seed (the FREM NM arm, #1365), so the re-solve can score above
    // the EBEs it started from — and then the held state has to win (review of #1386).
    assert_eq!(reported_candidate(&[-100.0, -20.0, -174.91]), 2);
    // And the cold solve wins when it is simply the best of the three.
    assert_eq!(reported_candidate(&[-300.0, -174.91, -174.90]), 0);
    // The held candidate is absent when it belongs to a different point than the one
    // restored; two candidates then, same rule.
    assert_eq!(reported_candidate(&[-167.95, -174.91]), 1);
}

#[test]
fn a_tie_reports_the_cold_solve() {
    // The unimodal case — most fits. Ties break by index and the caller passes the cold
    // solve first, which is what keeps those fits bit-identical to the pre-#833
    // behaviour.
    assert_eq!(reported_candidate(&[-286.004205, -286.004205, -286.004205]), 0);
}

#[test]
fn a_diverged_candidate_never_displaces_a_finite_one() {
    // Every comparison against `NaN` is false, so a plain `<` chain gets this half right
    // and the other half wrong. Both halves are asserted: a diverged warm solve must not
    // win, *and* a diverged cold solve must not pin the fit to itself.
    assert_eq!(reported_candidate(&[42.0, 50.0, f64::NAN]), 0);
    assert_eq!(reported_candidate(&[42.0, 50.0, f64::INFINITY]), 0);
    assert_eq!(reported_candidate(&[f64::NAN, 50.0, 42.0]), 2);
    assert_eq!(reported_candidate(&[f64::NEG_INFINITY, 50.0, 42.0]), 2);
    // All three unusable: index 0 comes back, so the caller reports the cold solve and
    // `gate_converged_on_objective` (#1303) demotes the fit rather than this function
    // inventing a verdict.
    assert_eq!(reported_candidate(&[f64::NAN, f64::NAN, f64::NAN]), 0);
}

#[test]
fn the_cold_verdict_separates_reproduction_from_a_material_gap() {
    // Measured FREM gap: 6.96 on a reported -174.91, well over `BASIN_SHIFT_ABS_TOL`.
    match cold_solve_verdict(-167.95, -174.91) {
        ColdSolveVerdict::Worse(gap) => assert!((gap - 6.96).abs() < 1e-9, "gap = {gap}"),
        other => panic!("expected a material gap, got {other:?}"),
    }
    // A cold solve that ties (or beats) the reference reproduces it.
    assert_eq!(cold_solve_verdict(-174.91, -174.91), ColdSolveVerdict::Reproduces);
    assert_eq!(cold_solve_verdict(-200.0, -174.91), ColdSolveVerdict::Reproduces);
    // A gap inside the bound is noise, and 0.5 is not.
    assert_eq!(cold_solve_verdict(-99.96, -100.0), ColdSolveVerdict::Reproduces);
    assert!(matches!(cold_solve_verdict(-99.5, -100.0), ColdSolveVerdict::Worse(_)));
    // `missed()` is what gates the extra candidates.
    assert!(!cold_solve_verdict(-174.91, -174.91).missed());
    assert!(cold_solve_verdict(-99.5, -100.0).missed());
}

/// #2646: the bound is absolute. A differential pair straddling it at the OFV magnitudes
/// the issue measured, each of which a relative `1e-3·(1 + |OFV|)` calls a reproduction:
/// that rule's tolerance is 4.3 at CJ's OFV and 186 at VE's.
#[test]
fn a_cold_gap_is_material_at_the_same_size_at_any_ofv() {
    let tol = BASIN_SHIFT_ABS_TOL;
    for best in [-3038.980203, 4309.773713, 186184.281524] {
        let (above, below) = (best + tol + 1e-6, best + tol - 1e-6);
        assert!(above - best > tol && below - best < tol, "the straddle");
        assert!(
            matches!(cold_solve_verdict(above, best), ColdSolveVerdict::Worse(_)),
            "a gap just above {tol} at OFV {best} is material"
        );
        assert_eq!(
            cold_solve_verdict(below, best),
            ColdSolveVerdict::Reproduces,
            "a gap just below {tol} at OFV {best} is noise"
        );
    }
    // The issue's three rows.
    for (best, cold) in
        [(4309.773713, 4312.092713), (186184.281524, 186184.649359), (-3038.980203, -3038.866194)]
    {
        assert!(cold_solve_verdict(cold, best).missed(), "{cold} vs {best}");
    }
}

/// `lowest_per_subject` on three subjects and two candidates: each candidate wins one
/// subject, one subject ties, and the winner's η̂, `H` and κ̂ all travel together.
#[test]
fn each_subject_takes_its_own_lowest_candidate_whole() {
    let candidate = |tag: f64| -> EbeCandidate {
        (
            vec![DVector::from_element(1, tag); 3],
            vec![DMatrix::from_element(1, 1, tag + 0.5); 3],
            vec![vec![DVector::from_element(1, tag + 0.25)]; 3],
            0.0,
        )
    };
    let candidates = [candidate(1.0), candidate(2.0)];
    let terms = [vec![5.0, 7.0, 3.0], vec![6.0, 4.0, 3.0]];
    let ((etas, h_mats, kappas), source) = lowest_per_subject(&candidates, &terms, 0);
    assert_eq!(source, [0, 1, 0], "a tie stays on the base");
    let tags: Vec<f64> = etas.iter().map(|e| e[0]).collect();
    assert_eq!(tags, [1.0, 2.0, 1.0]);
    let hs: Vec<f64> = h_mats.iter().map(|h| h[(0, 0)]).collect();
    assert_eq!(hs, [1.5, 2.5, 1.5], "`H` stays with its η̂");
    let ks: Vec<f64> = kappas.iter().map(|k| k[0][0]).collect();
    assert_eq!(ks, [1.25, 2.25, 1.25], "κ̂ stays with its η̂");
    assert_eq!(
        lowest_per_subject(&candidates, &terms, 1).1,
        [0, 1, 1],
        "a tie stays on whichever candidate is the base"
    );

    // A subject moves only for a material gain. Terms are `nll`s and the bound is on `−2LL`,
    // so the pair straddles it at half its size.
    let half = BASIN_SHIFT_ABS_TOL / 2.0;
    let terms = [vec![10.0 + half + 1e-6, 10.0 + half - 1e-6, 10.0], vec![10.0, 10.0, 10.0]];
    assert_eq!(lowest_per_subject(&candidates, &terms, 0).1, [1, 0, 0]);

    // A non-finite term never wins, and a non-finite base term always gives way.
    let terms = [vec![f64::NAN, 1.0, f64::NEG_INFINITY], vec![2.0, f64::NAN, 3.0]];
    assert_eq!(lowest_per_subject(&candidates, &terms, 0).1, [1, 0, 1]);

    // No κ̂ at all stays no κ̂ at all: postfit branches on `kappas.is_empty()`.
    let bare = |tag: f64| -> EbeCandidate {
        let (etas, h_mats, _, ofv) = candidate(tag);
        (etas, h_mats, Vec::new(), ofv)
    };
    let terms = [vec![1.0, 2.0, 3.0], vec![3.0, 1.0, 1.0]];
    let ((_, _, kappas), _) = lowest_per_subject(&[bare(1.0), bare(2.0)], &terms, 0);
    assert!(kappas.is_empty());
}

/// Terms are `nll`s and the bound is on `−2LL`, so the pair straddles it at half its size.
/// A subject the cold solve wins is never named, and the largest gap comes first.
#[test]
fn the_subjects_a_cold_solve_lost_are_the_material_ones_largest_first() {
    let population = Population {
        subjects: ["small", "big", "noise", "cold-wins", "nan"]
            .map(|id| Subject { id: id.into(), ..Subject::default() })
            .to_vec(),
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let half = BASIN_SHIFT_ABS_TOL / 2.0;
    let cold = [10.0 + half + 1e-6, 12.0, 10.0 + half - 1e-6, 9.0, f64::NAN];
    let other = [10.0, 10.0, 10.0, 11.0, 1.0];
    assert_eq!(subjects_cold_lost(&population, &cold, &other), ["big", "small"]);
}

/// #2646: the message names who the cold solve missed on, and only when there is someone
/// to name. Each clause is pinned by the assertion beside it.
#[test]
fn the_start_dependence_warning_names_the_subjects() {
    let ids: Vec<String> = ["53", "250"].map(String::from).to_vec();
    let w = ebe_start_dependence_warning(4312.0927, 4309.7737, &ids, 0).expect("2.3 is material");
    assert!(w.contains("2.3190 OFV units worse"), "{w}");
    assert!(w.contains("(4312.0927 vs the reported 4309.7737), on 2 subjects (53, 250)."), "{w}");
    assert!(w.contains("lowest-scoring candidate, subject by subject"), "{w}");

    let one = ebe_start_dependence_warning(4312.0927, 4309.7737, &ids[..1], 0).unwrap();
    assert!(one.contains("on 1 subject (53)."), "{one}");

    let nobody = ebe_start_dependence_warning(4312.0927, 4309.7737, &[], 0).unwrap();
    assert!(nobody.contains("4309.7737). The reported fit"), "{nobody}");
    assert!(!nobody.contains(", on "), "{nobody}");

    // The list is capped, and the count still covers everyone.
    let many: Vec<String> = (0..12).map(|i| i.to_string()).collect();
    let w = ebe_start_dependence_warning(4312.0927, 4309.7737, &many, 0).unwrap();
    assert!(w.contains("on 12 subjects (0, 1, 2, 3, 4, 5, 6, 7, 8, 9 and 2 more)."), "{w}");

    // A reproduction stays silent even with names in hand.
    assert!(ebe_start_dependence_warning(4309.7737, 4309.7737, &ids, 0).is_none());

    // #3588: subjects given back their held EBEs are said, and only when there are some.
    assert!(w.contains("re-solving them cold scores 2.3190"), "{w}");
    assert!(!w.contains("giving"), "{w}");
    let one = ebe_start_dependence_warning(4312.0927, 4309.7737, &ids, 1).unwrap();
    assert!(
        one.contains(
            "re-solving them cold (after giving 1 subject back the optimizer's EBE on the same \
             mode) scores 2.3190"
        ),
        "{one}"
    );
    let three = ebe_start_dependence_warning(4312.0927, 4309.7737, &ids, 3).unwrap();
    assert!(
        three.contains("(after giving 3 subjects back the optimizer's EBEs on the same modes)"),
        "{three}"
    );
    let nf = ebe_start_dependence_warning(f64::NAN, 4309.7737, &ids, 3).unwrap();
    assert!(!nf.contains("giving"), "a non-finite cold solve kept nobody it can speak of: {nf}");
}

/// The #2013 warning names EBEs the cold solve moved. A subject another candidate
/// materially beat is dropped; one that merely came from another candidate by solver noise
/// keeps its name, since `cold_lost_ids` does not list it. Under AGQ a whole other
/// candidate's win drops everyone, and with no win nobody.
#[test]
fn the_screen_warning_keeps_every_subject_still_on_its_cold_ebes() {
    let pick = |lost: &[&str], cold_replaced: bool| FinalPick {
        reported: (Vec::new(), Vec::new(), Vec::new(), 0.0),
        cold_lost_ids: lost.iter().map(|s| s.to_string()).collect(),
        cold_replaced,
        warm_kink_stall_ids: Vec::new(),
    };
    let moved = || vec!["53".to_string(), "504".to_string()];
    let mut ids = moved();
    pick(&["53", "250"], false).retain_cold_reported(&mut ids);
    assert_eq!(ids, ["504"]);
    let mut ids = moved();
    pick(&[], false).retain_cold_reported(&mut ids);
    assert_eq!(ids, ["53", "504"]);
    let mut ids = moved();
    pick(&[], true).retain_cold_reported(&mut ids);
    assert!(ids.is_empty());
}

/// #3205: `W_EBE_NOT_STATIONARY` names a cold stall where the cold EBE is still reported, and a
/// warm one where the warm re-solve's replaced it, in population order; a subject the cold
/// solve lost is not named for its cold stall.
#[test]
fn the_unchecked_stall_names_follow_the_reported_ebes() {
    let mut population = make_population(4);
    for (s, id) in population.subjects.iter_mut().zip(["1", "2", "3", "4"]) {
        s.id = id.to_string();
    }
    let strings = |v: &[&str]| -> Vec<String> { v.iter().map(|s| s.to_string()).collect() };
    let pick = |lost: &[&str], cold_replaced: bool, warm: &[&str]| FinalPick {
        reported: (Vec::new(), Vec::new(), Vec::new(), 0.0),
        cold_lost_ids: strings(lost),
        cold_replaced,
        warm_kink_stall_ids: strings(warm),
    };
    let cold = strings(&["3", "1"]);
    // 1 lost its cold EBE to a warm one that stalled too; 3 is still on its cold EBE; 4's warm
    // replacement stalled.
    assert_eq!(
        pick(&["1", "4"], false, &["4", "1"]).reported_kink_stall_ids(&population, &cold),
        ["1", "3", "4"]
    );
    // 1's cold EBE lost to one that did not stall: not named.
    assert_eq!(pick(&["1"], false, &[]).reported_kink_stall_ids(&population, &cold), ["3"]);
    // AGQ, a whole other candidate won: only its stalls.
    assert_eq!(pick(&[], true, &["2"]).reported_kink_stall_ids(&population, &cold), ["2"]);
}

/// #3205: which of the warm re-solve's stalls the reported EBEs carry. Candidates are cold (0),
/// warm (1), held (2) and the per-subject one (3). Subjects 1-3 stalled in the warm solve.
#[test]
fn the_warm_stalls_named_are_those_of_subjects_it_reports_for_a_lost_cold_ebe() {
    let mut population = make_population(4);
    for (s, id) in population.subjects.iter_mut().zip(["1", "2", "3", "4"]) {
        s.id = id.to_string();
    }
    let warm: Vec<String> = ["1", "2", "3"].iter().map(|s| s.to_string()).collect();
    let lost: Vec<String> = ["1", "3", "4"].iter().map(|s| s.to_string()).collect();
    let named = |pick, per_subject: Option<&[usize]>, cold_lost: Option<&[String]>| {
        warm_reported_stalls(&population, pick, per_subject, cold_lost, &warm)
    };
    // The warm candidate won whole: its stalls on subjects whose cold EBE lost (2 did not).
    assert_eq!(named(1, None, Some(&lost)), ["1", "3"]);
    // Cold or held won whole: none of the warm solve's.
    assert!(named(0, None, Some(&lost)).is_empty());
    assert!(named(2, None, Some(&lost)).is_empty());
    // Per subject: 1 from warm, 2 from warm (cold not lost), 3 from held, 4 from warm (no stall).
    assert_eq!(named(3, Some(&[1, 1, 2, 1]), Some(&lost)), ["1"]);
    // AGQ (no per-subject terms): the warm candidate's win replaces every subject.
    assert_eq!(named(1, None, None), ["1", "2", "3"]);
}

#[test]
fn a_non_finite_cold_solve_is_its_own_verdict() {
    // The reason this is not a gap test: `NaN - x > tol` is false, so `Worse` would
    // decline both the retry and the warning in the one case where the cold EBEs are
    // certainly not the ones to report (review of #1386).
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            cold_solve_verdict(bad, -174.91),
            ColdSolveVerdict::NonFinite,
            "{bad} must not be classified by the gap test"
        );
        assert!(cold_solve_verdict(bad, -174.91).missed());
    }
}

#[test]
fn the_start_dependence_warning_reports_what_was_measured() {
    // Silent when the cold solve reproduces the reported objective — this is what keeps
    // the warning off ordinary fits.
    assert!(ebe_start_dependence_warning(-174.91, -174.91, &[], 0).is_none());
    assert!(ebe_start_dependence_warning(-200.0, -174.91, &[], 0).is_none());

    let w = ebe_start_dependence_warning(-167.95, -174.91, &[], 0).expect("6.96 is material");
    assert!(w.contains("6.9600"), "the gap belongs in the message: {w}");
    assert!(w.contains("-167.9500") && w.contains("-174.9100"), "{w}");
    // It must not diagnose multimodality on its own: the regression fixture for this
    // code path has a gap that comes from the inner *budget*, not from a second mode
    // (review of #1386). Both causes are named, and the wording stays conditional.
    assert!(w.contains("or the inner loop cannot reach it"), "{w}");
    assert!(
        !w.contains("means the individual objective has more than one mode"),
        "the message must not assert multimodality as the cause: {w}"
    );

    // The non-finite arm gets its own message, and it is not silent.
    let nf = ebe_start_dependence_warning(f64::NAN, -174.91, &[], 0).expect("NaN must be reported");
    assert!(nf.contains("non-finite objective"), "{nf}");

    // Both arms carry the token that classifies them, so a consumer branching on
    // `warnings_structured[].category` sees the same code for either.
    for msg in [w, nf] {
        let entry = crate::types::classify_warning(&msg);
        assert_eq!(entry.category, crate::types::WarningCode::EbeStartDependent);
        assert_eq!(entry.severity, crate::types::WarningSeverity::Warning);
    }
}

/// #1565: the gate that catches a fit optimized under trapped EBEs. A differential pair
/// straddling the tolerance, at two OFV magnitudes — the bound is absolute, and the
/// large-OFV pair is the one a relative tolerance like `PLATEAU_CONSISTENCY_REL_TOL`
/// (65 units at OFV 65,000) would fail: it would call a 1-unit basin shift noise.
#[test]
fn a_cold_solve_materially_below_best_seen_is_a_basin_shift() {
    let tol = BASIN_SHIFT_ABS_TOL;
    for best in [-141.731784, 65_000.0] {
        let above = best - (tol + 1e-6);
        let below = best - (tol - 1e-6);
        // Assert the straddle itself, so the pair cannot silently collapse onto one side.
        assert!(best - above > tol && best - below < tol);
        let gap = cold_solve_beats_best_seen(Some(above), Some(best))
            .unwrap_or_else(|| panic!("a gap just above {tol} at OFV {best} must fire"));
        assert!((gap - (best - above)).abs() < 1e-9, "returns the gap itself: {gap}");
        assert_eq!(
            cold_solve_beats_best_seen(Some(below), Some(best)),
            None,
            "a gap just below {tol} at OFV {best} is solve-to-solve noise"
        );
    }
    // A 1-unit shift at OFV 65,000: fires.
    assert!(cold_solve_beats_best_seen(Some(64_999.0), Some(65_000.0)).is_some());
    // The #1565 fixture's own numbers.
    let gap = cold_solve_beats_best_seen(Some(784.332427), Some(872.699765)).unwrap();
    assert!((gap - 88.367338).abs() < 1e-6);

    // Never in the other direction — that is #833's `Worse`, owned by
    // `cold_solve_verdict` — nor on a tie.
    assert_eq!(cold_solve_beats_best_seen(Some(121.36), Some(83.26)), None);
    assert_eq!(cold_solve_beats_best_seen(Some(83.26), Some(83.26)), None);

    // Not a comparison at all: a missing side (mixture: no cold solve; no feasible
    // evaluation: no best-seen) or a non-finite one. `-inf` is the case a bare `>` on
    // the gap would get wrong — `best - (-inf)` is `+inf`, which exceeds any tolerance.
    assert_eq!(cold_solve_beats_best_seen(None, Some(83.26)), None);
    assert_eq!(cold_solve_beats_best_seen(Some(80.0), None), None);
    for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(cold_solve_beats_best_seen(Some(bad), Some(83.26)), None, "cold {bad}");
        assert_eq!(cold_solve_beats_best_seen(Some(80.0), Some(bad)), None, "best {bad}");
    }
}

/// #1565: a run that both stalled mid-descent and shows a basin shift is filed as the
/// stall, so that path keeps its strictly-lower rule and its warning unchanged.
#[test]
fn a_mid_descent_stall_takes_precedence_over_a_basin_shift() {
    let outcome = |mid_descent_stall, basin_shift| AttemptOutcome {
        left_init: true,
        mid_descent_stall,
        basin_shift,
        stagnation_latched: false,
        plateau_checked: false,
    };
    assert_eq!(outcome(false, false).restart_cause(), None);
    assert_eq!(outcome(true, false).restart_cause(), Some(RestartCause::MidDescent));
    assert_eq!(outcome(false, true).restart_cause(), Some(RestartCause::BasinShift));
    assert_eq!(outcome(true, true).restart_cause(), Some(RestartCause::MidDescent));
}

/// #1565: the basin-shift restart goes through the #1277 resolver, with one difference
/// — a tie goes to the restart. The trapped leg's `converged` was demoted for the gap; a
/// restart that starts at that point and cannot improve on it is evidence the point is
/// a minimum of the reported objective, and its own verdict is the one to report. The
/// tie rows are the pair that pins the difference: the same tie under `MidDescent`
/// keeps the first attempt (`test_mid_descent_restart_keeps_the_better_attempt`).
#[test]
fn a_basin_shift_restart_is_adopted_on_a_tie_but_never_on_a_worse_objective() {
    let ofv = |x: &f64| *x;
    let first = -143.472619;

    // The fixture's numbers: the restart from the trapped point reaches −148.6799, and
    // it is handed both the trapped result and the cause.
    assert_eq!(
        resolve_mid_descent_restart(
            true,
            false,
            (first, Some(RestartCause::BasinShift)),
            |trapped: &f64, cause| {
                assert_eq!(*trapped, first, "restart starts from the trapped point");
                assert_eq!(cause, RestartCause::BasinShift);
                -148.679924
            },
            ofv,
        ),
        -148.679924
    );

    // Tie: adopted under `BasinShift`, not under `MidDescent`. Told apart by a payload
    // the objective cannot see.
    let tagged = |x: f64, tag: u8| (x, tag);
    let by_ofv = |t: &(f64, u8)| t.0;
    for (cause, winner) in [(RestartCause::BasinShift, 2), (RestartCause::MidDescent, 1)] {
        let got = resolve_mid_descent_restart(
            false,
            false,
            (tagged(first, 1), Some(cause)),
            |_, _| tagged(first, 2),
            by_ofv,
        );
        assert_eq!(got.1, winner, "a tie under {cause:?}");
    }

    // A worse or unusable restart never displaces the trapped leg's (honest, demoted)
    // result.
    for bad in [first + 1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e20] {
        assert_eq!(
            resolve_mid_descent_restart(
                false,
                false,
                (first, Some(RestartCause::BasinShift)),
                |_, _| bad,
                ofv,
            ),
            first,
            "a basin restart scoring {bad:?} must not be adopted"
        );
    }

    // Cancelled: no restart, whatever the cause.
    assert_eq!(
        resolve_mid_descent_restart(
            false,
            true,
            (first, Some(RestartCause::BasinShift)),
            |_, _| panic!("restart must not run on a cancelled fit"),
            ofv,
        ),
        first
    );
}

/// #1565: both messages, and where they are filed. Each assertion names a sentence a
/// reader acts on: the direction (*lower*, which is what separates it from #833's
/// worse-cold arm under the same code), the two objectives and the gap, how many
/// subjects, the verdict, and the remedy.
#[test]
fn the_basin_shift_messages_report_what_was_measured() {
    use BasinShiftReport::{Cold, ColdRestartable, Warm};
    let w =
        ebe_basin_shift_warning(-143.472619, -141.731784, 1.740835, Some(1), ColdRestartable, 0);
    assert!(w.contains("1.7408 OFV units *lower*"), "{w}");
    assert!(w.contains("(-143.4726 vs -141.7318)"), "{w}");
    assert!(w.contains("1 subject's EBEs stayed in a higher"), "{w}");
    assert!(w.contains("not reported as converged"), "{w}");
    assert!(w.contains("Refit starting from these estimates"), "{w}");
    assert!(w.contains("raise `maxiter`"), "{w}");
    assert!(
        ebe_basin_shift_warning(784.33, 872.70, 88.37, Some(4), ColdRestartable, 0)
            .contains("4 subjects' EBEs"),
        "plural count"
    );
    // The count is unavailable (AGQ, or a held state from another point): the sentence
    // still parses, and does not invent a number.
    let unknown = ebe_basin_shift_warning(784.33, 872.70, 88.37, None, ColdRestartable, 0);
    assert!(unknown.contains("some subjects' EBEs stayed"), "{unknown}");
    // #2097: the two paths with no restart. Neither offers `maxiter` as a remedy, and each
    // names the objective it actually reports: the trust region the cold one, Gauss–Newton
    // its own warm one.
    let cold = ebe_basin_shift_warning(784.33, 872.70, 88.37, Some(4), Cold, 0);
    assert!(cold.contains("not the objective now reported"), "{cold}");
    assert!(cold.ends_with("starts in the lower modes."), "{cold}");
    let warm = ebe_basin_shift_warning(784.33, 872.70, 88.37, Some(4), Warm, 0);
    assert!(!warm.contains("not the objective now reported"), "{warm}");
    assert!(warm.contains("the reported OFV and EBEs are still that surrogate's"), "{warm}");
    assert!(warm.ends_with("starts in the lower modes."), "{warm}");
    assert!(w.contains("not the objective now reported"), "{w}");
    let entry = crate::types::classify_warning(&w);
    assert_eq!(entry.category, crate::types::WarningCode::EbeStartDependent);
    assert_eq!(entry.severity, crate::types::WarningSeverity::Warning);

    // #3588: subjects given back their held EBEs are said, and only when there are some.
    assert!(w.contains("cold at the final parameters scores 1.7408"), "{w}");
    let kept = |n| ebe_basin_shift_warning(784.33, 872.70, 88.37, Some(4), Warm, n);
    assert!(
        kept(1).contains(
            "cold at the final parameters (after giving 1 subject back the optimizer's EBE on \
             the same mode) scores 88.3700"
        ),
        "{}",
        kept(1)
    );
    assert!(kept(2).contains("giving 2 subjects back the optimizer's EBEs"), "{}", kept(2));

    let r = basin_shift_restart_warning(-143.472619, 47, false);
    assert!(r.contains("cold OFV = -143.472619 after 47 evaluations"), "{r}");
    assert!(r.contains("higher individual mode"), "{r}");
    assert!(r.contains("reported estimates are from the resumed run"), "{r}");
    let entry = crate::types::classify_warning(&r);
    assert_eq!(entry.category, crate::types::WarningCode::OptimizerHealth);
}

/// #2707: both restart notices name where the reported estimates come from — the resumed
/// run, or, when that run did not leave its start and its start probe reported a lower point
/// (`settle_restart_probe`), the probe. Each clause is asserted with the other's absence, on
/// both notices, so a notice stuck on either clause fails; the category is the same either
/// way (`classify_warning` keys on "resumed from the best point seen").
#[test]
fn a_restart_notice_names_the_run_its_estimates_come_from() {
    let resumed = "the reported estimates are from the resumed run.";
    let probe = "the resumed run did not leave its start, and the reported estimates are from \
                 a restart from a perturbation of that point, which reached a lower objective.";
    for from_probe in [false, true] {
        for w in [
            basin_shift_restart_warning(-143.472619, 47, from_probe),
            mid_descent_restart_warning(
                crate::types::Optimizer::NloptLbfgs,
                -143.472619,
                47,
                from_probe,
            ),
        ] {
            assert!(w.ends_with(if from_probe { probe } else { resumed }), "{w}");
            assert!(!w.contains(if from_probe { resumed } else { probe }), "{w}");
            assert_eq!(
                crate::types::classify_warning(&w).category,
                crate::types::WarningCode::OptimizerHealth,
                "{w}"
            );
        }
    }
}

/// #2013 / #2095: the screen's and twin seed's warning, one assertion per sentence a reader acts on — what moved
/// and where, who, the two causes it does not choose between, what depends on it, and the
/// switch — plus its count, its cap and its silence.
#[test]
fn the_screen_moved_warning_names_the_subjects_and_the_switch() {
    let ids = |n: usize| -> Vec<String> { (1..=n).map(|i| format!("S{i}")).collect() };
    assert!(ebe_screen_moved_warning(&[]).is_none());

    let one = ebe_screen_moved_warning(&ids(1)).unwrap();
    assert!(one.starts_with("W_EBE_START_DEPENDENT: "), "{one}");
    assert!(
        one.contains(
            "at the final parameters, the inner loop's Sobol screen (`inner_screen`) or \
             flip-flop twin seed (`inner_twin_seed`) moved"
        ),
        "{one}"
    );
    assert!(one.contains("estimates of 1 subject (S1) to a lower"), "{one}");
    assert!(
        one.contains("lower individual objective than the descent from η = 0 reached"),
        "{one}"
    );
    assert!(one.contains("more than one mode there, or that descent stopped short of it"), "{one}");
    assert!(
        one.contains("(IPRED, IWRES, CWRES, shrinkage), depend on where the inner loop starts"),
        "{one}"
    );
    assert!(
        one.ends_with(
            "`inner_screen = 0` turns the screen off, and `inner_twin_seed = false` the twin seed."
        ),
        "{one}"
    );
    let entry = crate::types::classify_warning(&one);
    assert_eq!(entry.category, crate::types::WarningCode::EbeStartDependent);
    assert_eq!(entry.severity, crate::types::WarningSeverity::Warning);

    let two = ebe_screen_moved_warning(&ids(2)).unwrap();
    assert!(two.contains("of 2 subjects (S1, S2) to"), "{two}");

    // At the cap every ID is listed; one past it, the last is counted instead.
    let cap = WARNING_ID_LIST_CAP;
    let at = ebe_screen_moved_warning(&ids(cap)).unwrap();
    assert!(at.contains(&format!("S{cap})")) && !at.contains(" more)"), "{at}");
    let past = ebe_screen_moved_warning(&ids(cap + 2)).unwrap();
    assert!(
        past.contains(&format!("{} subjects (S1, ", cap + 2))
            && past.contains(&format!("S{cap} and 2 more)"))
            && !past.contains(&format!("S{}", cap + 1)),
        "{past}"
    );
}

/// #3205: the unchecked-stall warning, one assertion per sentence a reader acts on (what was
/// accepted and why it is suspect, what depends on it, the two causes, and when the escape that
/// would have checked it runs), plus its count, its cap, its silence and its category.
#[test]
fn the_unchecked_stall_warning_names_the_subjects_and_when_the_escape_runs() {
    let ids = |n: usize| -> Vec<String> { (1..=n).map(|i| format!("S{i}")).collect() };
    assert!(ebe_not_stationary_warning(&[]).is_none());

    let one = ebe_not_stationary_warning(&ids(1)).unwrap();
    assert!(one.starts_with("W_EBE_NOT_STATIONARY: "), "{one}");
    assert!(
        one.contains("estimates of 1 subject (S1) were accepted where the inner search stalled"),
        "{one}"
    );
    assert!(
        one.contains(
            "at a gradient norm of 1 or more, and the point was not checked for a minimum"
        ),
        "{one}"
    );
    assert!(one.contains("objective contributions and the diagnostics built on them"), "{one}");
    assert!(one.contains("(a clipped prediction) the stall is a kink"), "{one}");
    assert!(
        one.contains("under `gradient = fd` on a smooth one it can be the gradient's"),
        "{one}"
    );
    assert!(one.contains("only on an analytic inner gradient, where the model supports"), "{one}");
    assert!(one.contains("no detected kink only with `inner_kick = true`"), "{one}");
    assert!(one.ends_with("and at most 25 times per solve."), "{one}");
    let entry = crate::types::classify_warning(&one);
    assert_eq!(entry.category, crate::types::WarningCode::EbeNotStationary);
    assert_eq!(entry.severity, crate::types::WarningSeverity::Warning);

    let two = ebe_not_stationary_warning(&ids(2)).unwrap();
    assert!(two.contains("of 2 subjects (S1, S2) were"), "{two}");

    // At the cap every ID is listed; one past it, the last is counted instead.
    let cap = WARNING_ID_LIST_CAP;
    let at = ebe_not_stationary_warning(&ids(cap)).unwrap();
    assert!(at.contains(&format!("S{cap})")) && !at.contains(" more)"), "{at}");
    let past = ebe_not_stationary_warning(&ids(cap + 2)).unwrap();
    assert!(
        past.contains(&format!("{} subjects (S1, ", cap + 2))
            && past.contains(&format!("S{cap} and 2 more)"))
            && !past.contains(&format!("S{}", cap + 1)),
        "{past}"
    );
}

#[test]
fn plateau_but_inconsistent_cold_restart_is_not_converged() {
    // SS-oral warm-start artifact: the OFV trace could look flat, yet the cold
    // inner-loop restart lands far worse (best-seen 83.3 vs final 121.4) — the
    // "optimum" was an EBE warm-start artifact, so it is rejected.
    assert!(!failure_is_converged_plateau(50, 40, Some(83.26), 121.36, true));
}

/// #2194: a stop the plateau check rejects on consistency says so, with both OFVs and the
/// inner-loop advice, and files under `convergence` (not `ebe_start_dependent`). The pair
/// straddles the consistency tolerance (`1e-3·(1 + 280.567) = 0.2816`): the issue's 0.4218
/// gap is reported, a 0.2 gap is not; so is a cold solve below best-seen and a run with no
/// best-seen objective. Dies if the helper ignores `cold_solve_is_consistent`, or if the
/// message drops the convergence phrase or names the start-dependence token.
#[test]
fn a_plateau_rejected_on_consistency_says_why() {
    let best = -280.567_495;
    assert!(!failure_is_converged_plateau(149, 99, Some(best), -280.145_717, true));
    let w = cold_consistency_rejection_warning(Some(best), -280.145_717).expect("rejected");
    for part in
        ["-280.1457", "-280.5675", "0.4218", "0.2816", "`inner_maxiter`", "`inner_restarts`"]
    {
        assert!(w.contains(part), "{part:?} missing: {w}");
    }
    let entry = crate::types::classify_warning(&w);
    assert_eq!(
        (entry.severity, entry.category),
        (crate::types::WarningSeverity::Critical, crate::types::WarningCode::Convergence),
        "{w}"
    );
    assert!(failure_is_converged_plateau(149, 99, Some(best), best + 0.2, true));
    assert_eq!(cold_consistency_rejection_warning(Some(best), best + 0.2), None);
    assert_eq!(cold_consistency_rejection_warning(Some(best), best - 1.0), None);
    assert_eq!(cold_consistency_rejection_warning(None, best), None);
}

/// #2713: the probe sees a discontinuity within its step, and only there. CL doubles as TVCL
/// falls through 4.0, so a move down from just above it crosses the jump and a move up does not.
/// Dies if the two ends are scored at one point, or if the step ignores the gradient's sign.
#[test]
fn objective_jumps_sees_a_discontinuity_the_step_crosses() {
    let (_, pop) = two_cpt_iv_fixture();
    let model = crate::parse_model_string(
        "[parameters]
  theta TVCL(4.0000001, 0.1, 100.0)
  theta TVV(20.0, 1.0, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.1 (sd)
[individual_parameters]
  CL = (if (TVCL < 4.0) 2.0 * TVCL else TVCL) * exp(ETA_CL)
  V = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(PROP)
",
    )
    .unwrap();
    let init = &model.default_params;
    let x = pack_params(init);
    let modes = vec![DVector::zeros(1); pop.subjects.len()];
    let changes = |slope: f64| {
        let mut g = vec![0.0; x.len()];
        g[0] = slope;
        objective_jumps(
            &model,
            &pop,
            init,
            &x,
            &g,
            &modes,
            &compute_bounds(init),
            &FitOptions::default(),
        )
    };
    let (down, up) = (changes(5.0).unwrap(), changes(-5.0).unwrap());
    assert_eq!((down.len(), up.len()), (pop.subjects.len(), pop.subjects.len()));
    assert!(down.iter().any(|c| c.abs() > JUMP_MIN), "{down:?}");
    assert!(up.iter().all(|c| c.abs() < 1e-3), "{up:?}");
    assert!(changes(0.0).is_none());
    assert!(changes(f64::NAN).is_none());
}

/// Both sides of the warning's gate; a non-finite change counts as a jump.
#[test]
fn the_objective_jump_warning_names_jumps_only_where_there_are_some() {
    let jumped = objective_jump_warning(&[0.001, -1.7, f64::NAN, 0.0]);
    let smooth = objective_jump_warning(&[0.001, -0.009]);
    assert!(jumped.contains("2 of 4 subjects") && jumped.contains("1e-6"), "{jumped}");
    assert!(jumped.contains("`ode_reltol`") && !jumped.contains("do not explain"), "{jumped}");
    assert!(smooth.contains("do not explain it") && !smooth.contains("`ode_reltol`"), "{smooth}");
    assert!(objective_jump_warning(&[0.5, 1.7]).contains("largest 1.7000"));
    for w in [&jumped, &smooth] {
        let entry = crate::types::classify_warning(w);
        assert_eq!(entry.category, crate::types::WarningCode::Convergence, "{w}");
    }
}

/// #2713, the wiring: an unconverged NLopt `Failure` reports on jumps, a stop by another
/// status does not.
#[test]
fn an_unconverged_line_search_failure_reports_on_objective_jumps() {
    let (mut model, pop) = two_cpt_iv_fixture();
    let opts = options_2506(crate::types::Optimizer::NloptLbfgs);
    let init = model.default_params.clone();
    for failure in [true, false] {
        model.name = format!("objective_jump_report_2713_{failure}");
        forced_stop_at_start::set(&model.name, None, false);
        FORCED_STOP_PLATEAU.with(|c| c.set(failure.then_some(0.0)));
        let (result, _) = optimize_nlopt_attempt_probed(
            &model,
            &pop,
            &init,
            &opts,
            false,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            None,
            None,
            &[],
            false,
            None,
        );
        FORCED_STOP_PLATEAU.with(|c| c.set(None));
        assert!(!result.converged, "fixture precondition");
        let n = result.warnings.iter().filter(|w| w.contains("line search failed")).count();
        assert_eq!(n, usize::from(failure), "{:?}", result.warnings);
    }
}

#[test]
fn plateau_with_better_cold_restart_is_converged() {
    // A cold restart that ties or *improves* on best-seen passes the plateau check —
    // only the materially-worse direction signals a warm-start artifact there. A
    // material improvement is #1565's basin shift, which is caught separately and on
    // every termination path (`a_cold_solve_materially_below_best_seen_is_a_basin_shift`).
    assert!(failure_is_converged_plateau(50, 40, Some(-286.0), -286.5, true));
}

#[test]
fn plateau_check_reaches_min_flat_tail_boundary() {
    // Exactly `PLATEAU_MIN_FLAT_EVALS` flat feasible evals is enough (inclusive).
    assert!(failure_is_converged_plateau(20, 20 - PLATEAU_MIN_FLAT_EVALS, Some(1.0), 1.0, true,));
}

#[test]
fn plateau_pinned_at_init_is_not_converged() {
    // The user-ODE warfarin twin (#751): its line search died at feasible eval 4
    // having improved the OFV by 0.028 — enough to clear `PLATEAU_OFV_THRESHOLD`
    // and register as "progress" — then went flat for the rest of the budget.
    // Progress + plateau + consistency all hold, yet the fit never left its
    // initial estimates, so it must not be reported converged (it would publish
    // standard errors for the initial point).
    assert!(!failure_is_converged_plateau(
        15,
        4,
        Some(-250.866184),
        -250.866178,
        false, // never left init
    ));
    // Same trace, but the fit did move: that is a genuine plateau.
    assert!(failure_is_converged_plateau(15, 4, Some(-250.866184), -250.866178, true,));
}

#[test]
fn plateau_check_handles_missing_best_seen() {
    // No best-seen point recorded → consistency cannot fail; the plateau length
    // alone decides.
    assert!(failure_is_converged_plateau(30, 10, None, -50.0, true));
    assert!(!failure_is_converged_plateau(3, 3, None, -50.0, true));
}

#[test]
fn stuck_at_initial_estimate_is_not_converged() {
    // NLopt L-BFGS whose first step overshoots and whose line search fails
    // (warfarin FOCEI): the only significant improvement is the first feasible
    // eval registering OFV₀, so `last_sig_feasible_eval == 1`. The objective is
    // then flat for the remaining line-search probes (a long flat tail) and
    // self-consistent (the fit never left the initial point), but it never
    // descended — it must NOT be reported as converged.
    assert!(!failure_is_converged_plateau(12, 1, Some(-250.838), -250.838, false));
    // No feasible eval at all (`feasible_evals == 0`): not converged.
    assert!(!failure_is_converged_plateau(0, 0, None, -250.838, false));
}

#[test]
fn guard_rejected_first_eval_does_not_fake_progress() {
    // #751 regression: initial estimates marginally violate the EBE guard, so the
    // early evals are guard-penalised and never counted. The first *feasible*
    // point is feasible-eval 1 (the baseline) regardless of how many guarded evals
    // preceded it, so `last_sig_feasible_eval == 1`. A long flat tail and a
    // consistent cold restart follow, but the fit never descended past a real
    // objective. Counting over feasible evals keeps this `converged = false`; the
    // earlier total-eval basis let the first feasible point land at index ≥ 2 and
    // wrongly satisfy `>= 2`.
    assert!(!failure_is_converged_plateau(20, 1, Some(83.26), 83.26, true));
}

#[test]
fn guarded_tail_does_not_pad_plateau() {
    // Copilot review: a tail of guard-rejected boundary probes must not inflate
    // the plateau length. Because the classifier counts feasible evals only, a run
    // with a real improvement at feasible-eval 3 and then only 1 further feasible
    // eval (feasible_evals = 4) has a flat tail of 1 — NOT converged — even if
    // dozens of guarded evals followed. The guarded tail is invisible here by
    // construction (it never advances `feasible_evals`).
    assert!(!failure_is_converged_plateau(4, 3, Some(-100.0), -100.0, true));
    // The same real improvement followed by ≥ 5 *feasible* flat evals does plateau.
    assert!(failure_is_converged_plateau(
        3 + PLATEAU_MIN_FLAT_EVALS,
        3,
        Some(-100.0),
        -100.0,
        true
    ));
}

#[test]
fn genuine_progress_after_guarded_start_is_converged() {
    // Guard-rejected early evals (invisible to the feasible counter), but the fit
    // then genuinely descends: a significant improvement lands at feasible-eval 5,
    // after the baseline, followed by a flat tail of 15. Real progress-then-plateau
    // — must be accepted.
    assert!(failure_is_converged_plateau(20, 5, Some(-286.0), -286.0, true));
}

// ── EBE warm-start anchoring (#1290) ─────────────────────────────────────────

/// `adopt_warm_start` gates the EBE cache on *improvement*, and a guarded eval
/// never passes the gate however small its number.
///
/// The `!guarded` half is the part that is invisible on a negative-OFV fixture:
/// a guarded eval's `ofv` is `guard_penalty_value`, a distance-to-center penalty
/// on its own scale, so on a model whose objective is positive (the common case —
/// this repo's covariate examples happen to sit around −1000) it lands *below*
/// `best_ofv` and would otherwise adopt EBEs from a point the EBE guard has
/// already rejected. Dropping `!guarded` from the predicate reddens the fourth
/// case below.
#[test]
fn adopt_warm_start_takes_only_feasible_improvements() {
    // Feasible and better than the incumbent: adopt.
    assert!(adopt_warm_start(false, -1026.0, -1002.0));
    // Feasible but no better: keep the incumbent's EBEs.
    assert!(!adopt_warm_start(false, -1002.0, -1026.0));
    assert!(!adopt_warm_start(false, -1026.0, -1026.0));
    // Guarded, and its penalty happens to undercut a positive incumbent OFV.
    assert!(!adopt_warm_start(true, 3.0, 286.0));
    // First eval (`best_ofv` starts at +∞) seeds the cache.
    assert!(adopt_warm_start(false, 286.0, f64::INFINITY));
}

/// Regression test for #1290: a model with covariate thetas came back at its
/// initial estimates, unchanged to the last decimal, with NLopt L-BFGS reporting
/// `Failure` on evaluation 1.
///
/// The cause was the EBE warm-start cache, not scaling. L-BFGS's first trial
/// step drove `TVV2` onto its upper bound; ten of the thirty subjects fell back
/// to Nelder-Mead there, and the EBEs that came back put the cache in a
/// different basin of the (multimodal, #864/#891) inner problem. Every later
/// eval inherited it, so the *initial point itself* re-evaluated at −1002.76
/// instead of the −1026.35 the line search was trying to beat: no step could
/// show a decrease, and NLopt gave up. `adopt_warm_start` anchors the cache to
/// the best point seen, which makes the incumbent's objective reproducible.
///
/// Fast enough for Tier 1 (1.2 s under the dev profile) — the evaluation budget
/// is capped at `outer_maxiter` = 3, i.e. 45 evals for this model's 14
/// coordinates, nowhere near convergence but far past the point where the old
/// behaviour had already frozen. Under the pre-fix code every theta below is
/// identical to its init and the OFV is exactly the initial −1026.350403.
#[test]
fn covariate_model_leaves_its_initial_estimates_1290() {
    use crate::api::fit_from_files;
    use crate::types::{EstimationMethod, FitOptions, Optimizer};

    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        // `Auto` is what a model file naming no optimizer gets, and it is the
        // configuration the issue reports: it resolves to NLopt L-BFGS. Note
        // `Optimizer::Lbfgs` is a *different* path (the built-in BFGS), and the
        // defect is invisible from there — an earlier draft of this test used it
        // and passed under the pre-fix code.
        optimizer: Optimizer::Auto,
        // 3 × (14 coordinates + 1) = 45 evals. The stall shows up on eval 1, so
        // this budget is far past it while keeping the test at ~0.1 s (release) /
        // ~1.2 s (dev).
        outer_maxiter: 3,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let result = fit_from_files(
        "examples/two_cpt_oral_covmodel.ferx",
        Some("data/two_cpt_oral_cov.csv"),
        None,
        Some(opts),
    )
    .expect("fit should succeed");

    // Initial theta: the five `[parameters]` thetas followed by the three
    // `[covariate_model]` thetas the desugar appends.
    let init = [4.0, 40.0, 8.0, 80.0, 1.0, 0.6, 0.3, 0.6];
    assert_eq!(result.theta.len(), init.len());
    let max_rel_delta = result
        .theta
        .iter()
        .zip(init.iter())
        .map(|(t, i)| ((t - i) / i).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_rel_delta > 0.01,
        "fit stalled at its initial estimates (max relative theta change = \
         {max_rel_delta:.4e}); this is the #1290 warm-start regression.\n\
         theta = {:?}\ninit  = {:?}",
        result.theta,
        init,
    );

    // Measured on the fixed code at this budget: −1195.399628. The stall reports
    // the initial point's −1026.350403 exactly. The bound below sits 95.0 units
    // above the realised value and 73.7 units below the stall, so it is clear of
    // both by a comparable margin. `is_finite` first: a diverged solve would make
    // the `<` comparison false anyway, but says so with a useful message.
    assert!(result.ofv.is_finite(), "OFV is not finite: {:?}", result.ofv);
    assert!(
        result.ofv < -1100.0,
        "OFV = {:.6} barely left the initial −1026.350403; the warm-start cache \
         is poisoning the objective again (#1290).",
        result.ofv,
    );
}

// ─── BestPoint: checkpoint the best point, not the current eval (#1317) ──────

/// Absolute temp path unique to this process + tag (no working-dir pollution).
fn best_point_tmp_path(tag: &str) -> String {
    format!("/tmp/ferx_bestpoint_{}_{}.tmp", tag, std::process::id())
}

/// Arm a checkpoint sink with a zero-second interval, so every write is due.
/// The sink is a thread-local and each `#[test]` owns its thread, so these
/// tests do not interfere with each other.
fn arm_checkpoint_sink(path: &str) {
    crate::io::checkpoint::remove(path);
    crate::io::checkpoint::init(
        path.to_string(),
        "test".to_string(),
        None,
        None,
        vec!["focei".to_string()],
        vec!["c0".to_string()],
        0,
    );
}

/// The #1317 regression in the shape the issue reports it: the optimizer
/// evaluates 100, then 50, then an L-BFGS line-search probe at 1e6, and the
/// checkpoint write lands on the probe. The `.tmp` must hold the 50 point — the
/// pre-fix code wrote the probe, putting an OFV five orders of magnitude off
/// into a file that a resume, a scorer or a progress monitor reads as "where the
/// fit is".
#[test]
fn checkpoint_holds_the_best_point_not_the_line_search_probe() {
    let path = best_point_tmp_path("probe");
    arm_checkpoint_sink(&path);

    let mut best = BestPoint::new();
    for (iter, x, ofv) in [(1usize, 1.0, 100.0), (2, 2.0, 50.0), (3, 3.0, 1.0e6)] {
        best.observe(iter, &[x], ofv, ofv);
    }
    assert!(crate::io::checkpoint::is_due(), "interval 0 → always due");
    best.write_checkpoint(|x| x.to_vec());

    let cp = crate::io::checkpoint::load(&path).expect("a due write produces a file");
    assert_eq!(cp.packed, vec![2.0], "checkpoint must hold the best point, not eval 3's probe");
    assert_eq!(cp.ofv, 50.0, "and the OFV at that point, not the probe's 1e6");
    assert_eq!(cp.iter, 2, "iter is the eval at which the best was seen");

    crate::io::checkpoint::abandon();
    crate::io::checkpoint::remove(&path);
}

/// Ranking is on `ofv` — the objective the optimizer minimises, penalized under
/// NN regularization — while the checkpoint reports `ofv_clean`. A point that
/// fits the data better but carries a worse penalty must not displace the
/// incumbent, or a heavier-λ optimum could lose to a start that merely overfits.
#[test]
fn best_point_ranks_on_the_penalized_objective_and_reports_the_clean_one() {
    let mut best = BestPoint::new();
    assert!(best.observe(1, &[1.0], 10.0, 100.0));
    assert!(
        !best.observe(2, &[2.0], 20.0, 1.0),
        "a lower clean OFV must not win on a worse penalized objective"
    );
    let b = best.get().expect("an eval was observed");
    assert_eq!(b.x, vec![1.0]);
    assert_eq!(b.ofv_clean, 100.0, "the clean OFV travels with its own point");
    assert_eq!(best.ofv(), 10.0, "ranking exposes the penalized objective");
}

/// NaN handling in both directions. `5.0 < NaN` and `NaN < 5.0` are both false,
/// so a naive `<` leaves a NaN first eval as a permanent incumbent — which is
/// also what the #59 restore would then land on.
#[test]
fn best_point_swaps_a_nan_incumbent_out_but_never_back_in() {
    let mut best = BestPoint::new();
    assert_eq!(best.ofv(), f64::INFINITY, "an empty tracker ranks as +inf");
    assert!(best.get().is_none());
    assert!(best.observe(1, &[1.0], f64::NAN, f64::NAN), "the first eval is always kept");
    assert!(best.observe(2, &[2.0], 5.0, 5.0), "a finite eval must displace a NaN incumbent");
    assert!(
        !best.observe(3, &[3.0], f64::NAN, f64::NAN),
        "a NaN eval must never displace a finite incumbent"
    );
    assert_eq!(best.get().expect("finite incumbent").x, vec![2.0]);
}

/// The NLopt driver tracks *scaled* `xs`, but a checkpoint stores the packed
/// (log-theta / Cholesky-omega / log-sigma) vector that `unpack_params` reads on
/// resume. `write_checkpoint` maps through the caller's unscale, so a driver
/// working in scaled space cannot silently persist scaled coordinates.
#[test]
fn checkpoint_write_maps_the_tracked_point_into_packed_space() {
    let path = best_point_tmp_path("scale");
    arm_checkpoint_sink(&path);

    let scale = [10.0, 0.5];
    let mut best = BestPoint::new();
    best.observe(7, &[0.3, 4.0], 1.0, 2.0);
    best.write_checkpoint(|xs| xs.iter().zip(scale).map(|(v, s)| v * s).collect());

    let cp = crate::io::checkpoint::load(&path).expect("a due write produces a file");
    assert_eq!(cp.packed, vec![3.0, 2.0], "packed = xs · scale");
    assert_eq!(cp.iter, 7);

    crate::io::checkpoint::abandon();
    crate::io::checkpoint::remove(&path);
}

/// Nothing observed yet → nothing to record. Reachable when the write interval
/// elapses before the first eval of a stage completes; writing a fabricated
/// point there would be worse than leaving the previous stage's checkpoint in
/// place.
#[test]
fn write_checkpoint_is_a_noop_before_the_first_eval() {
    let path = best_point_tmp_path("empty");
    arm_checkpoint_sink(&path);

    BestPoint::new().write_checkpoint(|x| x.to_vec());
    assert!(crate::io::checkpoint::load(&path).is_none(), "an empty tracker must not write");

    crate::io::checkpoint::abandon();
    crate::io::checkpoint::remove(&path);
}

// ═══════════════════════════════════════════════════════════════════════════
//  #997 §1 — a gradient at the solution for derivative-free fits
// ═══════════════════════════════════════════════════════════════════════════

/// `reporting_fd_gradient` on an unpenalized model must reproduce
/// [`reconverged_fd_gradient`] **exactly**.
///
/// The two share `central_diff_packed`, so this is not a test of the stencil —
/// it is a test of the *objective inside it*. `reconverged_fd_gradient` is the
/// established definition (`2 · pop_nll`, EBEs re-solved warm-started at every
/// perturbed point, `1e20` on a guard rejection); the new function has to be
/// that plus the penalties, and on a model with no NN regularizer and no priors
/// "plus the penalties" is plus exactly zero. Any drift in the re-typed
/// objective — a dropped `2 ·`, a cold instead of warm inner solve, a different
/// guard — shows up here as a difference rather than as a plausible-looking
/// number nothing can check.
///
/// Bit-equality, not a tolerance: both sides evaluate the identical expression
/// at the identical points, so anything but `==` would be hiding something.
#[test]
fn reporting_fd_gradient_equals_the_reconverged_one_when_nothing_is_penalized() {
    let model = make_model();
    let population = make_population(3);
    let template = &model.default_params;
    let options = FitOptions { run_covariance_step: false, ..Default::default() };
    let x = pack_params(template);
    let bounds = compute_bounds(template);
    let warm: Vec<DVector<f64>> =
        (0..population.subjects.len()).map(|_| DVector::zeros(model.n_eta)).collect();

    let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(&model, &population, &options);
    let priors = build_prior_set(&model, template);
    assert!(!priors.is_active(), "fixture precondition: this model declares no priors");

    let established =
        reconverged_fd_gradient(&x, template, &model, &population, &warm, &[], &bounds, &options);
    let reporting = reporting_fd_gradient(
        &x,
        template,
        &model,
        &population,
        &warm,
        &[],
        &bounds,
        &options,
        &nn_reg,
        &priors,
    );

    // The comparison is worthless if both are zero — that is the shape a
    // "return vec![0.0; n]" mutation takes, and it would pass `==` happily.
    assert!(
        established.iter().any(|g| g.abs() > 1e-6),
        "fixture precondition: the reference gradient must be non-degenerate, got {established:?}"
    );
    assert_eq!(
        reporting, established,
        "the reporting gradient must differentiate the same objective the optimizer's own \
         FD gradient does when there is no penalty to add"
    );
}

/// The penalties go **inside** the stencil, not next to it.
///
/// `FitResult::final_gradient` is documented as the gradient of the objective
/// the fit *minimised*, which under a prior (or an NN regularizer) is
/// `∇(OFV + penalty)` — the gradient of the reported, unpenalized OFV is not ≈ 0
/// at a regularized optimum by design. The optimizer's own path splices the
/// analytic penalty gradient into the likelihood gradient afterwards; the
/// reporting path has no caller to splice anything, so the penalty has to be
/// differenced along with everything else.
///
/// Pinned against the analytic `∂penalty/∂x = 2(x−m)/s²` that
/// `PriorSet::add_gradient` supplies to the optimizer, so the two paths agree on
/// what the penalty contributes. Deleting `priors.penalty(xv)` from the eval
/// leaves the difference at zero and fails here.
#[test]
fn reporting_fd_gradient_differentiates_the_prior_penalty_too() {
    let mut model = make_model();
    let population = make_population(3);
    let options = FitOptions { run_covariance_step: false, ..Default::default() };
    let template = &model.default_params;
    let x = pack_params(template);
    let bounds = compute_bounds(template);
    let warm: Vec<DVector<f64>> =
        (0..population.subjects.len()).map(|_| DVector::zeros(model.n_eta)).collect();
    let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(&model, &population, &options);

    let unpenalized = reporting_fd_gradient(
        &x,
        template,
        &model,
        &population,
        &warm,
        &[],
        &bounds,
        &options,
        &nn_reg,
        &build_prior_set(&model, template),
    );

    // A prior deliberately *away* from the initial value (TVCL starts at 5.0),
    // so `2(x−m)/s²` is far from zero and the assertion can distinguish
    // "differenced the penalty" from "differenced nothing".
    model.priors = vec![crate::types::ParameterPrior {
        name: "TVCL".into(),
        value: 2.0,
        spread: crate::types::PriorSpread::Rse(0.2),
        kind: Some(crate::types::ParameterKind::Theta),
    }];
    let template = &model.default_params;
    let priors = build_prior_set(&model, template);
    assert!(priors.is_active(), "the prior must have resolved");

    let penalized = reporting_fd_gradient(
        &x,
        template,
        &model,
        &population,
        &warm,
        &[],
        &bounds,
        &options,
        &nn_reg,
        &priors,
    );

    // What the optimizer's own path adds for the same prior at the same point.
    let mut analytic_penalty_grad = vec![0.0; x.len()];
    priors.add_gradient(&x, &mut analytic_penalty_grad);
    assert!(
        analytic_penalty_grad[0].abs() > 1.0,
        "fixture precondition: the prior must pull hard enough to be visible above FD noise, \
         got {}",
        analytic_penalty_grad[0]
    );

    for k in 0..x.len() {
        let observed = penalized[k] - unpenalized[k];
        let want = analytic_penalty_grad[k];
        assert!(
            observed.is_finite() && want.is_finite(),
            "coordinate {k}: non-finite gradient (observed {observed}, want {want})"
        );
        // Measured, not argued: the worst realised |observed − want| over the four
        // coordinates is 4.03e-9 (all of it on the priored coordinate 0; the other
        // three are exactly 0, the penalty not touching them). That residue is the
        // FD truncation error of the quadratic penalty at `h = 1e-4·(1+|x|)`. The
        // bound is 1e-7 — 25× the realised error, and eight orders below the
        // ≈ 33 the assertion is trying to see, so a dropped penalty cannot pass.
        assert!(
            (observed - want).abs() < 1e-7,
            "coordinate {k}: the reporting gradient must pick up the prior penalty \
             analytically-equivalently — differenced {observed}, analytic {want}"
        );
    }
}

/// End to end: a **derivative-free** fit must come back carrying a gradient, and
/// it must be the gradient at the point the fit actually reported.
///
/// This is the defect #997 was filed on — `converged = TRUE` with
/// `final_gradient = NULL` for exactly the optimizer where a premature stop is
/// most likely. The point assertion is the substantive half: a gradient computed
/// at the *initial* estimates, or at the last probe NLopt happened to evaluate
/// rather than the restored best point, would be finite, plausible and wrong, and
/// no "is_some" check could tell. `packed_estimate` is the exact vector the
/// reported estimates and the covariance step were built from, so recomputing the
/// gradient there and requiring equality pins the point.
///
/// `make_model` is built in Rust without a parameter program, so it is outside the exact
/// gradient's scope and this is the finite-difference fallback; the parsed twin below
/// (`a_derivative_free_fit_reports_the_exact_gradient_at_its_own_estimates`) takes the exact
/// one.
#[test]
fn a_derivative_free_fit_reports_a_finite_difference_gradient_at_its_own_estimates() {
    let model = make_model();
    let population = make_population(6);
    let options = FitOptions {
        optimizer: crate::types::Optimizer::Bobyqa,
        outer_maxiter: 12,
        run_covariance_step: false,
        ..Default::default()
    };
    let result =
        crate::api::fit(&model, &population, &model.default_params, &options).expect("fit");

    assert_eq!(
        result.final_gradient_source.as_deref(),
        Some("finite_difference"),
        "a derivative-free run has no gradient of its own to report"
    );
    let reported = result
        .final_gradient
        .as_ref()
        .expect("the source says finite_difference, so there must be a gradient");
    assert!(
        reported.iter().all(|g| g.is_finite()),
        "a reporting gradient that is NaN/inf is worse than none: {reported:?}"
    );

    let packed =
        result.packed_estimate.as_ref().expect("the NLopt path records the exact packed estimate");
    let bounds = compute_bounds(&model.default_params);
    let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(&model, &population, &options);
    let priors = build_prior_set(&model, &model.default_params);
    // The warm start the production path used: the final inner-loop EBEs, which
    // the result carries per subject.
    let ebes: Vec<DVector<f64>> = result.subjects.iter().map(|s| s.eta.clone()).collect();
    let recomputed = reporting_fd_gradient(
        packed,
        &model.default_params,
        &model,
        &population,
        &ebes,
        &[],
        &bounds,
        &options,
        &nn_reg,
        &priors,
    );
    assert_eq!(
        reported.len(),
        packed.len(),
        "the gradient is reported in packed space, one entry per coordinate"
    );
    // Measured: the realised difference is exactly 0.0 on every coordinate — the
    // same deterministic stencil over the same objective at the same point, so
    // there is nothing for it to be. The bound is a relative 1e-12 rather than
    // `==` only to leave room for a platform whose parallel reduction order in
    // `pop_nll_opts` differs; anything larger would stop discriminating the
    // wrong-point failure this test exists for: measured on this fixture, the same
    // gradient taken at the *initial* estimates instead differs by 1.2e3 to 2.5e5
    // per coordinate, so the bound has fifteen orders of margin over the mistake.
    for (k, (got, want)) in reported.iter().zip(&recomputed).enumerate() {
        assert!(
            (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
            "coordinate {k}: the reported gradient must be the one at the reported estimates \
             — got {got}, recomputed at `packed_estimate` {want}"
        );
    }
}

/// The same derivative-free fit on the **parsed** twin of `make_model` (inside the exact
/// gradient's scope) reports the exact gradient, labelled `"analytic"`, at the reported
/// estimates: it equals the adjoint gradient at `packed_estimate` with every EBE re-solved
/// there to 1e-12 — the point, and modes that are the modes at that point. (The adjoint's
/// exactness itself is pinned per subject against Richardson differences of the re-solved
/// objective in `sens::ode_provider::adjoint::tests`.) A gradient at the initial estimates,
/// or at stale EBEs, misses by orders of magnitude.
#[test]
fn a_derivative_free_fit_reports_the_exact_gradient_at_its_own_estimates() {
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 5.0, 500.0)\n  \
         omega ETA_CL ~ 0.04\n  sigma PROP_ERR ~ 0.1\n[individual_parameters]\n  \
         CL = TVCL * exp(ETA_CL)\n  V = TVV\n[structural_model]\n  \
         pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(PROP_ERR)\n",
    )
    .unwrap();
    let population = make_population(6);
    let options = FitOptions {
        optimizer: crate::types::Optimizer::Bobyqa,
        outer_maxiter: 12,
        run_covariance_step: false,
        ..Default::default()
    };
    let result =
        crate::api::fit(&model, &population, &model.default_params, &options).expect("fit");
    assert_eq!(result.final_gradient_source.as_deref(), Some("analytic"));
    let reported = result.final_gradient.as_ref().unwrap();
    let packed = result.packed_estimate.as_ref().unwrap();
    let p = crate::estimation::parameterization::unpack_params(packed, &model.default_params);
    let mut fresh = vec![0.0; packed.len()];
    for s in &population.subjects {
        let e =
            crate::estimation::inner_optimizer::find_ebe(&model, s, &p, 500, 1e-12, None, None, 0);
        let g = crate::sens::ode_provider::adjoint::subject_adjoint_packed_gradient(
            &model,
            s,
            &model.default_params,
            packed,
            e.eta.as_slice(),
            true,
        )
        .unwrap();
        for (a, b) in fresh.iter_mut().zip(&g) {
            *a += 2.0 * b;
        }
    }
    let scale = fresh.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
    let mut worst = 0.0f64;
    for (got, want) in reported.iter().zip(&fresh) {
        assert!(got.is_finite() && want.is_finite());
        worst = worst.max((got - want).abs() / scale);
    }
    eprintln!("reported vs exact at re-solved modes: {worst:.2e}");
    // Measured: equal to every printed digit (the fit's EBEs are converged modes); the bound
    // leaves room for the inner tolerance's O(|∇l|) residue.
    assert!(worst < 1e-8, "{worst:.2e}");
}

/// A gradient-based run keeps reporting the gradient it actually used, labelled
/// as such. The two labels are what let a consumer tell a stationarity claim the
/// optimizer acted on from an after-the-fact check on a run that had none — so a
/// change that relabelled everything `"finite_difference"` (or recomputed a
/// perfectly good optimizer gradient for the sake of uniformity) must fail here.
#[test]
fn a_gradient_based_fit_reports_the_optimizers_own_gradient() {
    let model = make_model();
    let population = make_population(6);
    let options = FitOptions {
        optimizer: crate::types::Optimizer::NloptLbfgs,
        outer_maxiter: 12,
        run_covariance_step: false,
        ..Default::default()
    };
    let result =
        crate::api::fit(&model, &population, &model.default_params, &options).expect("fit");
    assert_eq!(
        result.final_gradient_source.as_deref(),
        Some("optimizer"),
        "L-BFGS computes a gradient at every iteration; there is nothing to recompute"
    );
    assert!(result.final_gradient.is_some());
}

/// `report_final_gradient = false` opts out of the `2·n_free` evaluations and
/// restores the pre-#997 shape: no gradient, and — this is the part worth
/// pinning — no *label* either, so `final_gradient_source` cannot claim a
/// provenance for a gradient that does not exist.
#[test]
fn report_final_gradient_false_leaves_a_derivative_free_fit_with_no_gradient() {
    let model = make_model();
    let population = make_population(6);
    let options = FitOptions {
        optimizer: crate::types::Optimizer::Bobyqa,
        outer_maxiter: 12,
        run_covariance_step: false,
        report_final_gradient: false,
        ..Default::default()
    };
    let result =
        crate::api::fit(&model, &population, &model.default_params, &options).expect("fit");
    assert!(result.final_gradient.is_none(), "the caller opted out of computing one");
    assert!(result.final_gradient_source.is_none(), "no gradient means no provenance to report");
}

/// End to end (#997 §2): a fit that never left its initial estimates must *say
/// so on the result*, not merely be diagnosable by a caller who knows to call
/// `stalled_at_init` themselves. The predicate predates this; the wiring is what
/// was missing, so the wiring is what this test exists for — delete the emit
/// site in `api::fit` and it reddens.
///
/// A one-evaluation budget is the deterministic way to produce the condition:
/// NLopt returns after evaluating the start, so the reported estimates are the
/// initial ones exactly and the optimizer's own escape test records
/// `left_init = Some(false)`. `fit()` runs the optimizer on a pool worker, so the
/// budget is set through `forced_stop_at_start`, keyed by the model's name.
///
/// Since #2506 a fit that does not leave its start is probed from a perturbation of it,
/// so the stall has to be one the probe cannot examine: the whole fit's budget is the
/// one evaluation (`whole_fit`), and the warning must say the start could not be
/// verified rather than claim it is not an optimum. This used to run on
/// [`pinned_at_init_model`], whose prior-pinned start *is* the optimum of the penalized
/// objective and is now (correctly) verified and not flagged — see
/// [`a_prior_pinned_start_is_verified_on_a_non_analytic_model`].
#[test]
fn a_fit_that_never_left_its_initial_estimates_says_so_on_the_result() {
    let mut model = make_model();
    model.name = "stall_2506_wiring".into();
    forced_stop_at_start::set(&model.name, None, true);
    let template = model.default_params.clone();
    let population = make_population(6);
    let options = FitOptions {
        optimizer: crate::types::Optimizer::Bobyqa,
        outer_maxiter: 30,
        run_covariance_step: false,
        ..Default::default()
    };
    let result = crate::api::fit(&model, &population, &template, &options).expect("fit");

    assert_eq!(
        result.left_init,
        Some(false),
        "fixture precondition: a one-eval budget must not let the fit escape its start"
    );
    let entry = result
        .warnings_structured
        .iter()
        .find(|e| e.category == crate::types::WarningCode::StalledAtInit)
        .unwrap_or_else(|| {
            panic!(
                "a fit pinned to its initial estimates must carry the warning; got {:?}",
                result.warnings_structured.iter().map(|e| e.category).collect::<Vec<_>>()
            )
        });
    assert!(
        entry.details.is_some(),
        "the structured entry must survive `rebuild_warnings_structured` with its payload \
         intact — a re-classified copy would have none"
    );
    assert!(
        result.warnings.iter().any(|w| w.contains("W_STALLED_AT_INIT")),
        "the flat warning list the CLI prints must carry it too: {:?}",
        result.warnings
    );
    assert!(!result.stationary_start);
    assert!(entry.message.contains("which this fit could not verify"), "{}", entry.message);
}

/// #2506, the verified half per PR, on a model with no analytic outer gradient
/// ([`make_model`] is built from closures). [`pinned_at_init_model`]'s start is the
/// optimum of the penalized objective (each θ under a 0.01 %-RSE prior centred on its
/// init, Ω and Σ fixed), so the fit does not move, the probe converges back to it, and
/// the fit must come back verified, converged and unflagged — before #2506 it carried
/// `W_STALLED_AT_INIT`. The other half, a stall the probe cannot examine on the same
/// model, is [`a_fit_that_never_left_its_initial_estimates_says_so_on_the_result`].
#[test]
fn a_prior_pinned_start_is_verified_on_a_non_analytic_model() {
    let (model, template) = pinned_at_init_model();
    let population = make_population(6);
    let options = FitOptions {
        optimizer: crate::types::Optimizer::Bobyqa,
        outer_maxiter: 30,
        run_covariance_step: false,
        ..Default::default()
    };
    let result = crate::api::fit(&model, &population, &template, &options).expect("fit");
    assert_eq!(result.left_init, Some(false), "fixture precondition");
    assert!(result.stationary_start, "{:?}", result.warnings);
    assert!(result.converged, "{:?}", result.warnings);
    assert!(
        !result.warnings.iter().any(|w| w.contains("W_STALLED_AT_INIT")),
        "{:?}",
        result.warnings
    );
}

/// The negative arm of the same wiring, on the same model and data: a fit given
/// a real budget moves, and must not be flagged. Without this the test above is
/// satisfied by an implementation that warns unconditionally.
#[test]
fn a_fit_with_a_real_budget_is_not_flagged_as_stalled() {
    let model = make_model();
    let population = make_population(6);
    let options = FitOptions {
        optimizer: crate::types::Optimizer::Bobyqa,
        outer_maxiter: 60,
        run_covariance_step: false,
        ..Default::default()
    };
    let result =
        crate::api::fit(&model, &population, &model.default_params, &options).expect("fit");

    assert_eq!(
        result.left_init,
        Some(true),
        "fixture precondition: this budget must actually let the fit move, or the assertion \
         below passes for the wrong reason"
    );
    assert!(
        !result
            .warnings_structured
            .iter()
            .any(|e| e.category == crate::types::WarningCode::StalledAtInit),
        "a fit that moved must not be flagged: {:?}",
        result.warnings
    );
}

/// A model that genuinely cannot leave its initial estimates, built without
/// reaching into the optimizer.
///
/// The obvious way to produce a stall — a tiny evaluation budget — does not
/// work: BOBYQA's budget is `outer_maxiter · (n+1) + 40 · (n+1)` evaluations, so
/// even `outer_maxiter = 1` buys it 205 on this model and it moves freely. So
/// pin the objective instead of the budget: FIX Ω and Σ, and put a prior on each
/// free θ centred exactly on its own initial value with a 0.01 % RSE. The
/// penalized objective is then a quadratic well of curvature ~2/(1e-4·ln θ₀)²
/// centred at the start, which no likelihood improvement this dataset can offer
/// comes close to paying for — the fit converges normally, and converges where
/// it began.
fn pinned_at_init_model() -> (CompiledModel, ModelParameters) {
    let mut model = make_model();
    let mut template = model.default_params.clone();
    template.omega_fixed = vec![true];
    template.sigma_fixed = vec![true];
    model.priors = template
        .theta_names
        .iter()
        .zip(&template.theta)
        .map(|(name, value)| crate::types::ParameterPrior {
            name: name.clone(),
            value: *value,
            spread: crate::types::PriorSpread::Rse(1e-4),
            kind: Some(crate::types::ParameterKind::Theta),
        })
        .collect();
    model.default_params = template.clone();
    (model, template)
}

/// A `[mixture]` model's objective is the K-fold log-sum-exp, not any one
/// class's likelihood, and the reporting stencil has to difference *that*.
///
/// The check needs a second implementation, or it proves nothing: comparing the
/// reported gradient against a recomputation by the same function agrees with a
/// wrong answer by construction. `mixture::mixture_gradient_fd` is that second
/// implementation — an independent central difference of `mixture_ofv` with its
/// own absolute step (`1e-5`), no bounds clamping and no fixed mask — so a
/// reporting stencil that fell through to the single-class path would disagree
/// with it by the whole class-mixing term.
#[test]
fn reporting_fd_gradient_differences_the_mixture_objective() {
    let src = r"
[parameters]
  theta TVCL1(1.2, 0.01, 100.0)
  theta TVCL2(2.5, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  theta MIXL(0.0, -10.0, 10.0)
  omega ETA_CL ~ 0.05
  sigma EPS ~ 0.01

[mixture]
  nsub = 2
  logit(1) = MIXL

[individual_parameters]
  CL = if (MIXNUM == 1) TVCL1 * exp(ETA_CL) else TVCL2 * exp(ETA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(EPS)
";
    let model = crate::parser::model_parser::parse_model_string(src).unwrap();
    let population = make_population(4);
    let template = &model.default_params;
    assert!(
        template.mixture.is_some(),
        "fixture precondition: the template must carry a mixture, or this test runs the \
         single-class branch and proves nothing"
    );
    let options = FitOptions { run_covariance_step: false, ..Default::default() };
    let x = pack_params(template);
    let bounds = compute_bounds(template);
    let warm: Vec<DVector<f64>> =
        (0..population.subjects.len()).map(|_| DVector::zeros(model.n_eta)).collect();
    let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(&model, &population, &options);
    let priors = build_prior_set(&model, template);

    let ours = reporting_fd_gradient(
        &x,
        template,
        &model,
        &population,
        &warm,
        &[],
        &bounds,
        &options,
        &nn_reg,
        &priors,
    );
    let independent = crate::estimation::mixture::mixture_gradient_fd(
        &model,
        &population,
        &x,
        template,
        &options,
        None,
    );

    for (k, (got, want)) in ours.iter().zip(&independent).enumerate() {
        assert!(
            got.is_finite() && want.is_finite(),
            "coordinate {k}: non-finite ({got} vs {want}) — a diverged solve must not be \
             folded away as agreement"
        );
        // Measured on this fixture: worst realised relative gap 1.18e-7 over the six
        // coordinates, set by the two stencils' different steps (`1e-4·(1+|x|)` here
        // against a flat `1e-5` there). The bound is 1e-5, ~85x that.
        //
        // Measured for the failure it exists to catch, too: forcing the single-class
        // branch leaves coordinates 0-2 within 1.2e-7 (the class-shared θ and Ω are
        // barely affected) and moves **coordinate 3, the mixing logit `MIXL`, to
        // 8.0e-1** — five orders above the bound. So it is the mixing coordinate
        // that does the discriminating here, which is why the fixture declares a
        // free `logit(1) = MIXL`; a mixture fixture with the mixing probability
        // FIXed would pass this test with the branch deleted.
        let rel = (got - want).abs() / (1.0 + want.abs());
        assert!(
            rel < 1e-5,
            "coordinate {k}: the reporting stencil must difference the mixture objective — \
             got {got}, independent mixture FD {want} (relative {rel:.3e})"
        );
    }
    assert!(
        independent.iter().any(|g| g.abs() > 1e-3),
        "fixture precondition: the reference gradient must be non-degenerate, got {independent:?}"
    );
}

/// #1154 — the outer FD-fallback diagnostic.
///
/// A per-subject decline of the analytic outer gradient is salvaged onto
/// `subject_reconverged_fd_gradient`: correct, several times slower on that subject, and
/// invisible — no count, and `gradient_method_outer` keeps reporting `analytic`
/// because it reads a **model**-level predicate.
///
/// These pin the *recording*, which is what makes the report honest. An earlier revision
/// probed the provider at `η = 0` instead, and PR #1418's review showed that reports
/// fallbacks that never happen: the provider's own declines are parameter-dependent
/// (they depend on the point the gradient is evaluated at), so a
/// subject can decline at the probe point and be served at its EBE. Both halves of that
/// are pinned below.
pub(crate) mod outer_fd_fallback {
    use super::*;
    use std::path::Path;

    /// Warfarin with a bioavailability `F < 1`, where a **rate-defined** (`RATE > 0`)
    /// infusion reshapes the dosing window in a way the closed-form walk cannot express,
    /// so the adjoint outer gradient (`subject_adjoint_packed_gradient`) declines that subject while every bolus-dosed one stays
    /// analytic (#419). Unlike a parameter-dependent decline, this one was a property of the
    /// records — which is what made it a stable fixture.
    const WARFARIN_F: &str = r#"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  theta TVF(0.7, 0.05, 1.0)
  theta TVLAG(0.5, 0.01, 5.0)

  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.30

  sigma PROP_ERR ~ 0.02 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)
  F  = TVF
  ALAG = TVLAG

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA, f=F, lagtime=ALAG)

[error_model]
  DV ~ proportional(PROP_ERR)
"#;

    pub(crate) fn mk_pop(subjects: Vec<Subject>) -> Population {
        Population {
            subjects,
            covariate_names: Vec::new(),
            dv_column: "DV".into(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
        }
    }

    /// The analytic subject, and a twin whose bolus is replaced by a steady-state
    /// infusion into the depot, every plan of which fails (`kernel_jit::fail_plans_of`; no
    /// regular-path shape declines since #2786), so the twin falls back while its sibling
    /// stays exact.
    pub(crate) fn analytic_and_declining() -> (CompiledModel, Subject, Subject) {
        let model =
            crate::parser::model_parser::parse_model_string(WARFARIN_F).expect("model parses");
        let pop = crate::read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
            .expect("warfarin data loads");
        let mut analytic = pop.subjects[0].clone();
        analytic.id = "IN_SCOPE".into();
        let mut declining = pop.subjects[0].clone();
        declining.id = "OUT_OF_SCOPE".into();
        declining.doses = vec![DoseEvent::new(0.0, 100.0, 1, 50.0, true, 24.0)];
        crate::parser::model_parser::rhs_regcode::kernel_jit::fail_plans_of(&declining);
        (model, analytic, declining)
    }

    /// Run one real outer-gradient evaluation over `pop` through the same mixed assembly
    /// the optimizer uses, and return the log it filled.
    fn record_one_gradient_eval(model: &CompiledModel, pop: &Population) -> OuterFdDeclineLog {
        let params = &model.default_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(params);
        let ehs: Vec<DVector<f64>> =
            (0..pop.subjects.len()).map(|_| DVector::zeros(model.n_eta)).collect();
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let log = OuterFdDeclineLog::new(pop.subjects.len());
        let hms: Vec<DMatrix<f64>> = pop
            .subjects
            .iter()
            .map(|s| DMatrix::zeros(s.observations.len(), model.n_eta))
            .collect();
        let _ = population_gradient_sens_mixed(
            &x,
            params,
            model,
            pop,
            &ehs,
            &hms,
            &bounds,
            &opts,
            OuterTrial::unknown(),
            &log,
        );
        log
    }

    /// The warning counts the subjects the assembly actually salvaged, and names one.
    /// Mutations that must redden it: dropping the `declines.record(i)` call, or reporting
    /// the first subject rather than the first *declining* one.
    #[test]
    fn warns_with_count_and_example_subject() {
        let (model, analytic, declining) = analytic_and_declining();
        let pop = mk_pop(vec![analytic, declining]);
        let log = record_one_gradient_eval(&model, &pop);
        let w = outer_fd_fallback_warning(&pop, &log).expect("a declining subject must warn");
        assert!(w.contains("1 of 2"), "got: {w}");
        assert!(w.contains("could not be given the exact analytic outer gradient"), "got: {w}");
        // #2713: the decline is named by its cause. The walk declines this subject's SS
        // infusion under a lag in its recording, so the recording clause and not the
        // mode-system one.
        assert!(
            w.contains("(1 with a shape no analytic recorder serves, or a recording that failed"),
            "a recorder decline must be named as one; got: {w}"
        );
        assert!(!w.contains("inner Hessian"), "got: {w}");
        assert!(
            w.contains("OUT_OF_SCOPE"),
            "must name the declining subject, not the in-scope one; got: {w}"
        );
        assert!(!w.contains("IN_SCOPE"), "got: {w}");
        assert!(
            w.contains("model-level route, not the per-subject one"),
            "must reconcile the warning with `gradient_method_outer`; got: {w}"
        );
    }

    /// #2713: the warning breaks the declined subjects down by cause, one clause per cause
    /// some subject declined for, so a fit with a large fallback share says which remedy
    /// applies. Each clause is asserted present exactly when its cause was recorded, count
    /// included; a subject that declined for both causes counts in both; and a log no route
    /// stamped a cause on (the quadrature's) keeps the generic sentence.
    #[test]
    fn warning_names_each_decline_cause() {
        let (_, analytic, declining) = analytic_and_declining();
        let pop = mk_pop(vec![analytic, declining]);
        const MODE: &str = "with an inner Hessian at the EBE that was singular, or indefinite \
             at an EBE that was not stationary (an EBE off a strict mode), at some trial point";
        const RECORDING: &str = "with a shape no analytic recorder serves, or a recording \
             that failed or came back non-finite at some trial point";
        const GENERIC: &str = "a trial point where it could not be formed";
        let warn = |causes: &[(usize, DeclineCause)]| {
            let log = OuterFdDeclineLog::new(2);
            for &(i, c) in causes {
                log.record(i);
                log.record_cause(i, c);
            }
            outer_fd_fallback_warning(&pop, &log).expect("must warn")
        };
        let only = |w: &str, present: &[&str]| {
            for clause in [MODE, RECORDING, GENERIC] {
                assert_eq!(
                    w.contains(clause),
                    present.contains(&clause),
                    "clause {clause:?}; got: {w}"
                );
            }
        };
        let w = warn(&[(0, DeclineCause::ModeSystem), (1, DeclineCause::ModeSystem)]);
        only(&w, &[MODE]);
        assert!(w.contains(&format!("(2 {MODE})")), "got: {w}");

        let w = warn(&[(1, DeclineCause::Recording)]);
        only(&w, &[RECORDING]);
        assert!(w.contains(&format!("(1 {RECORDING})")), "got: {w}");

        // Subject 0 declined at its mode system on one trial point and in its recording on
        // another: it counts in both, beside subject 1's recording.
        let w = warn(&[
            (0, DeclineCause::ModeSystem),
            (0, DeclineCause::Recording),
            (1, DeclineCause::Recording),
        ]);
        only(&w, &[MODE, RECORDING]);
        assert!(w.contains(&format!("(1 {MODE}; 2 {RECORDING})")), "got: {w}");

        let log = OuterFdDeclineLog::new(2);
        log.record(1);
        let w = outer_fd_fallback_warning(&pop, &log).expect("must warn");
        only(&w, &[GENERIC]);
    }

    /// #2713: the per-subject gate reads the adjoint's mode-system flag. The analytic
    /// fixture subject, at a grid point where the exact `H` is indefinite, declines as
    /// `ModeSystem`; the out-of-scope twin declines as `Recording` at the same point, so a
    /// gate that maps every decline to one cause reddens one leg.
    #[test]
    fn the_gate_reports_the_adjoints_cause() {
        let (model, analytic, declining) = analytic_and_declining();
        let params = &model.default_params;
        let x = pack_params(params);
        let pt = crate::sens::ode_provider::adjoint::PackedPoint::new(params, &x).expect("pt");
        let grid = [-2.5, -1.5, -0.75, 0.75, 1.5, 2.5];
        let mut points = Vec::new();
        for &a in &grid {
            for &b in &grid {
                for &c in &grid {
                    points.push([a, b, c]);
                }
            }
        }
        let eta = points
            .into_iter()
            .find(|e| {
                crate::sens::ode_provider::adjoint::exact_inner_hessian(
                    &model, &analytic, params, e,
                )
                .is_some_and(|h| h.cholesky().is_none())
            })
            .expect("a point where the exact H is indefinite");
        let cause = |s: &Subject| {
            subject_analytic_outer_gradient_dx(&model, s, &pt, &eta, true, false).0.err()
        };
        // The polish walks an off-mode `η̂` to the mode (G11, G15), so the decline is read with
        // it off; with it on the same subject is served, not declined.
        {
            let _off = crate::sens::ode_provider::adjoint::PolishOff::new();
            assert_eq!(cause(&analytic), Some(DeclineCause::ModeSystem));
        }
        assert_eq!(cause(&analytic), None, "the polish serves it");
        assert_eq!(cause(&declining), Some(DeclineCause::Recording));
    }

    /// #2713: the assembly records the cause it was handed. A forced decline is a
    /// mode-system one, so on the fixture where subject 1 also declines in its recording
    /// the warning counts one of each; unforced, only the recording. Mutation that reddens
    /// it: dropping `record_cause` from the non-IOV assembly.
    #[test]
    fn the_assembly_records_each_decline_cause() {
        let (model, analytic, declining) = analytic_and_declining();
        let pop = mk_pop(vec![analytic, declining]);
        let log = record_one_gradient_eval(&model, &pop);
        assert_eq!(
            (log.n_cause(DeclineCause::ModeSystem), log.n_cause(DeclineCause::Recording)),
            (0, 1),
            "unforced: subject 1 declines in its recording"
        );
        let params = &model.default_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(params);
        let ehs: Vec<DVector<f64>> = (0..2).map(|_| DVector::zeros(model.n_eta)).collect();
        let hms: Vec<DMatrix<f64>> = pop
            .subjects
            .iter()
            .map(|s| DMatrix::zeros(s.observations.len(), model.n_eta))
            .collect();
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let log = OuterFdDeclineLog::new(2);
        log.force_decline(0);
        let _ = population_gradient_sens_mixed(
            &x,
            params,
            &model,
            &pop,
            &ehs,
            &hms,
            &bounds,
            &opts,
            OuterTrial::unknown(),
            &log,
        );
        assert_eq!(
            (log.n_cause(DeclineCause::ModeSystem), log.n_cause(DeclineCause::Recording)),
            (1, 1),
            "forced: subject 0 at its mode system, subject 1 in its recording"
        );
    }

    /// A declined subject's gradient is one of four kinds, worst case over the fit: reconverged
    /// finite differences because no recorder serves it (structural), reconverged because the
    /// exact route failed, zero (repelled, or dropped by the #1520 guard: two sentences, one per
    /// producer), or exact at its re-solved EBE. The
    /// warning names each non-empty group with its count and the sentence true of it — never
    /// another's: "exact" for a subject that was not. Each cell asserts the sentence that
    /// must appear and the others that must not, so forcing any group reddens it; a subject
    /// flagged in two groups counts in the worse one. A population served exactly throughout
    /// has no fallback to report, so no warning at all.
    #[test]
    fn consequence_sentence_names_each_salvage_group() {
        let (model, analytic, declining) = analytic_and_declining();
        assert_eq!(model.n_kappa, 0, "fixture precondition: non-IOV");
        let pop = mk_pop(vec![analytic, declining]);
        const STRUCT: &str = "used reconverged finite-difference outer gradients because \
             no analytic recorder serves them: recording their exact derivatives failed, as it \
             will at every parameter point. Those gradients include the EBE-response term but \
             are slower.";
        const RECON: &str = "used reconverged finite-difference outer gradients; their \
             results are correct but slower.";
        const EXACT: &str = "were re-solved to their EBEs at the trial point and given the \
             exact analytic gradient there.";
        const REPELLED: &str = "contributed no gradient at some of the trial points where \
             they declined: their objective there was non-finite or at the failed-subject \
             sentinel, so the population objective carries it and the optimizer rejects those \
             points.";
        const GUARDED: &str = "contributed no gradient at some of the trial points where they \
             declined: the incumbent guard dropped them where the objective had blown up past \
             the incumbent's, points the optimizer rejects.";
        const SKIPPED: &str = "1 of their salvage gradients were skipped";
        let warn_opt = |flags: &dyn Fn(&OuterFdDeclineLog), skipped: bool| {
            let log = OuterFdDeclineLog::new(2);
            log.record(0);
            log.record(1);
            flags(&log);
            if skipped {
                log.record_skipped_salvage();
            }
            outer_fd_fallback_warning(&pop, &log)
        };
        let warn = |flags: &dyn Fn(&OuterFdDeclineLog), skipped: bool| {
            warn_opt(flags, skipped).expect("declines warn")
        };
        let only = |w: &str, present: &str| {
            for (name, sentence) in [
                ("STRUCT", STRUCT),
                ("RECON", RECON),
                ("EXACT", EXACT),
                ("REPELLED", REPELLED),
                ("GUARDED", GUARDED),
            ] {
                assert_eq!(w.contains(sentence), sentence == present, "group {name}; got: {w}");
            }
        };
        // A decline nothing recorded a route for took no gradient: zero, never the held-EBE
        // sentence (#3009 review: the old fall-through said "held" for a zero-filled subject).
        // (Unreachable in a fit, every route records its kind; read as repelled.)
        only(&warn(&|_| {}, false), REPELLED);
        only(
            &warn(
                &|l| {
                    l.record_repelled(0);
                    l.record_repelled(1);
                },
                false,
            ),
            REPELLED,
        );
        // The guard's drop is its own sentence: it names the guard, not the sentinel, and
        // never claims an objective that was non-finite.
        only(
            &warn(
                &|l| {
                    l.record_guarded(0);
                    l.record_guarded(1);
                },
                true,
            ),
            GUARDED,
        );
        // Zero on one evaluation, exact on another is a zero-contributing subject, and the
        // sentence says "some of the trial points", not all.
        only(
            &warn(
                &|l| {
                    l.record_exact(0);
                    l.record_exact(1);
                    l.record_repelled(0);
                    l.record_repelled(1);
                },
                false,
            ),
            REPELLED,
        );
        only(
            &warn(
                &|l| {
                    l.record_exact(0);
                    l.record_exact(1);
                    l.record_guarded(0);
                    l.record_guarded(1);
                },
                false,
            ),
            GUARDED,
        );
        // A subject both repelled and guard-dropped is reported repelled (the worse: the
        // sentinel is a property of the point, the guard's drop a choice at a rejected one).
        only(
            &warn(
                &|l| {
                    l.record_guarded(0);
                    l.record_guarded(1);
                    l.record_repelled(0);
                    l.record_repelled(1);
                },
                false,
            ),
            REPELLED,
        );
        // Each subject reports what it got: one repelled, one guard-dropped.
        let two = warn(
            &|l| {
                l.record_repelled(0);
                l.record_guarded(1);
            },
            false,
        );
        assert!(two.contains(&format!("of these, 1 {REPELLED} Another 1 {GUARDED}")), "{two}");
        // Every decline served exactly: no fallback ran, so nothing to warn about.
        assert!(
            warn_opt(
                &|l| {
                    l.record_exact(0);
                    l.record_exact(1);
                },
                false
            )
            .is_none(),
            "an all-exact population has no fallback to report"
        );
        only(
            &warn(
                &|l| {
                    l.record_reconverged(0);
                    l.record_reconverged(1);
                },
                false,
            ),
            RECON,
        );
        only(
            &warn(
                &|l| {
                    l.record_structural(0);
                    l.record_structural(1);
                },
                false,
            ),
            STRUCT,
        );
        // Worst wins: exact on one evaluation, reconverged on another is a reconverged subject.
        only(
            &warn(
                &|l| {
                    l.record_exact(0);
                    l.record_exact(1);
                    l.record_reconverged(0);
                    l.record_reconverged(1);
                },
                false,
            ),
            RECON,
        );
        let split = warn(
            &|l| {
                l.record_structural(1);
                l.record_exact(0);
            },
            false,
        );
        assert!(
            split.contains(&format!("of these, 1 {STRUCT} Another 1 {EXACT}")),
            "a split population names both groups with their counts; got: {split}"
        );
        assert!(!split.contains(SKIPPED), "{split}");
        let skipped = warn(
            &|l| {
                l.record_structural(0);
                l.record_structural(1);
            },
            true,
        );
        assert!(skipped.contains(STRUCT) && skipped.contains(SKIPPED), "{skipped}");
    }

    /// Which declined subjects a gradient assembled over them is exact for: every one served at
    /// its re-solved EBE (or none declined), not one that took a finite-difference or held
    /// salvage. [`exact_reporting_gradient`] reads it to decide the label. Mutations that
    /// redden it: reading `declined_indices` alone (every decline reads as inexact), or
    /// ignoring the structural / reconverged flags.
    #[test]
    fn a_gradient_is_exact_when_every_decline_was_served_exactly() {
        let log = OuterFdDeclineLog::new(3);
        assert!(log.all_declines_exact(), "no decline");
        log.record(0);
        assert!(!log.all_declines_exact(), "declined, no salvage recorded");
        log.record_exact(0);
        assert!(log.all_declines_exact(), "served exactly");
        log.record(1);
        log.record_exact(1);
        log.record_reconverged(1);
        assert!(!log.all_declines_exact(), "one reconverged");
        let log = OuterFdDeclineLog::new(2);
        log.record(0);
        log.record_exact(0);
        log.record_structural(0);
        assert!(!log.all_declines_exact(), "one structural");
    }

    /// Worst `|a − b| / (1 + |b|)` over the coordinates, every operand asserted finite first
    /// (a `NaN` would otherwise be folded away).
    fn worst_rel_gap(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut worst = 0.0_f64;
        for (x, y) in a.iter().zip(b) {
            assert!(x.is_finite() && y.is_finite(), "{x} / {y}");
            worst = worst.max((x - y).abs() / (1.0 + y.abs()));
        }
        worst
    }

    /// #3004 (B2.7): a subject the analytic outer gradient declines at runtime — here forced,
    /// the numerical decline of a mode system that would not solve — is served by the adjoint at
    /// its EBE re-solved at the trial point, so its gradient carries the EBE response. The
    /// held-EBE gradient it replaced omits `½·∂log|H̃|/∂η · dη̂/dx` and is biased by an `O(1)`
    /// amount on the Ω/σ coordinates, where this one agrees with the reconverged
    /// finite-difference oracle. The held gradient is computed here beside it, so the test fails
    /// on a salvage that returns it (measured, Linux x86_64: served 1.1e-7 from the oracle, held 0.50; bounds 3e-6 and 1000x).
    ///
    /// Engine: the forced decline replaces only the assembly's own call; the salvage's call is
    /// the real adjoint, so the exact leg runs on the recorder plans, not on FD. Non-degenerate:
    /// the EBE is a mode away from η = 0 (asserted), where the response term is non-zero.
    #[test]
    fn a_runtime_decline_is_served_at_the_resolved_ebe_not_the_held_one() {
        use crate::estimation::inner_optimizer::find_ebe_for_stage;
        let prep = crate::prepare_run("examples/warfarin.ferx", Some("data/warfarin.csv"))
            .expect("prepare");
        let model = &prep.parsed.model;
        let pop = mk_pop(vec![prep.population.subjects[0].clone()]);
        let params = &prep.init_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(params);
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let at = unpack_params(&x, params);
        let ebe =
            find_ebe_for_stage(&model, &pop.subjects[0], &at, 500, 1e-12, None, None, 0, &opts);
        assert!(
            ebe.eta.iter().any(|e| e.abs() > 1e-2),
            "fixture: the EBE is off zero, {:?}",
            ebe.eta
        );
        let (ehs, hms) = (vec![ebe.eta.clone()], vec![ebe.h_matrix.clone()]);
        let run = |force: bool| {
            let log = OuterFdDeclineLog::new(1);
            if force {
                log.force_decline(0);
            }
            let g = population_gradient_sens_mixed(
                &x,
                params,
                &model,
                &pop,
                &ehs,
                &hms,
                &bounds,
                &opts,
                OuterTrial::unknown(),
                &log,
            );
            (g, log)
        };
        let (analytic_g, quiet) = run(false);
        assert!(quiet.declined_indices().is_empty(), "control: no decline");
        let (served, log) = run(true);
        assert_eq!(log.declined_indices(), vec![0]);
        assert!(log.all_declines_exact(), "served exactly, not by FD");
        let oracle: Vec<f64> = subject_reconverged_fd_gradient(
            &x,
            params,
            &model,
            &pop.subjects[0],
            &ebe.eta,
            &bounds,
            &opts,
        )
        .iter()
        .map(|g| 2.0 * g)
        .collect();
        let held: Vec<f64> = subject_fixed_ebe_gradient(
            &x,
            params,
            &model,
            &pop,
            0,
            &ebe.eta,
            &ebe.h_matrix,
            &[],
            &bounds,
            &opts,
        )
        .1
        .iter()
        .map(|g| 2.0 * g)
        .collect();
        let to_analytic = worst_rel_gap(&served, &analytic_g);
        let to_oracle = worst_rel_gap(&served, &oracle);
        let held_to_oracle = worst_rel_gap(&held, &oracle);
        eprintln!(
            "MEASURE served vs analytic {to_analytic:.3e}, served vs reconverged FD \
             {to_oracle:.3e}, held-EBE vs reconverged FD {held_to_oracle:.3e}"
        );
        assert!(to_analytic < 1e-6, "served vs analytic: {to_analytic:e}");
        assert!(to_oracle < 3e-6, "served vs reconverged FD: {to_oracle:e}");
        assert!(
            held_to_oracle > 1e3 * to_oracle,
            "straddle: the held-EBE gradient must be visibly biased, {held_to_oracle:e}"
        );
    }

    /// #3009 review 1: a served decline hands its re-solved mode back as a polished one, so
    /// the EBE store adopts it. The subject's held `η̂` is moved off the mode; the exact route
    /// re-solves and differentiates at the mode, and without the hand-back the store would keep
    /// the off-mode `η̂` (the subject then declines and pays the re-solve at every evaluation,
    /// scored at the held `η̂` while its gradient is the mode's).
    ///
    /// Asserted: the polished mode is the tight EBE and not the held one (a straddle: the two
    /// are 0.2 apart in every η); after [`adopt_polished_modes`] the store holds it and the
    /// objective scored there equals the objective at the EBE and not the held `η̂`'s; and the
    /// served gradient is the central difference of that re-solved objective (the oracle the
    /// optimizer's objective is, `subject_reconverged_fd_gradient`). Mutation: returning
    /// `None` for the mode in [`declined_salvage`] reddens the `expect`.
    #[test]
    fn a_served_decline_hands_its_resolved_mode_to_the_store() {
        use crate::estimation::inner_optimizer::find_ebe_for_stage;
        let prep = crate::prepare_run("examples/warfarin.ferx", Some("data/warfarin.csv"))
            .expect("prepare");
        let model = &prep.parsed.model;
        let pop = mk_pop(vec![prep.population.subjects[0].clone()]);
        let params = &prep.init_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(params);
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let at = unpack_params(&x, params);
        let ebe =
            find_ebe_for_stage(model, &pop.subjects[0], &at, 500, 1e-12, None, None, 0, &opts);
        let held = &ebe.eta + DVector::from_element(model.n_eta, 0.2);
        let mut ehs = vec![held.clone()];
        let mut hms = vec![ebe.h_matrix.clone()];
        let log = OuterFdDeclineLog::new(1);
        log.force_decline(0);
        let (g, _, polished, _) = population_gradient_sens_mixed_dx(
            &x,
            params,
            model,
            &pop,
            &ehs,
            &hms,
            &bounds,
            &opts,
            OuterTrial::unknown(),
            &log,
            false,
        );
        assert!(log.all_declines_exact(), "served exactly, not by FD");
        let mode = polished[0].clone().expect("a served decline hands its mode back");
        assert!(mode.iter().all(|v| v.is_finite()));
        let mut to_ebe = 0.0f64;
        let mut to_held = 0.0f64;
        for ((m, e), h) in mode.iter().zip(ebe.eta.iter()).zip(held.iter()) {
            to_ebe = to_ebe.max((m - e).abs()); // nan-ok: every operand asserted finite above
            to_held = to_held.max((m - h).abs()); // nan-ok: every operand asserted finite above
        }
        eprintln!(
            "MEASURE polished mode: {to_ebe:.3e} from the EBE, {to_held:.3e} from the held eta"
        );
        assert!(to_ebe < 1e-5, "the mode is the re-solved EBE: {to_ebe:e}");
        assert!(to_held > 0.1, "straddle: the held eta is off the mode: {to_held:e}");

        let mut kappas = vec![Vec::new()];
        adopt_polished_modes(model, &pop, params, &x, &polished, &mut ehs, &mut hms, &mut kappas);
        let nll_at = |eta: &DVector<f64>, h: &DMatrix<f64>| {
            crate::stats::likelihood::foce_subject_nll(
                model,
                &pop.subjects[0],
                &at.theta,
                eta,
                h,
                &at.omega,
                &at.sigma.values,
                &at.residual_correlations,
                true,
            )
        };
        let adopted = nll_at(&ehs[0], &hms[0]);
        let at_ebe = nll_at(&ebe.eta, &ebe.h_matrix);
        let stale = nll_at(&held, &ebe.h_matrix);
        eprintln!(
            "MEASURE nll adopted {adopted:.9}, at the EBE {at_ebe:.9}, at the held eta {stale:.9}"
        );
        assert!((adopted - at_ebe).abs() < 1e-6 * (1.0 + at_ebe.abs()), "{adopted} vs {at_ebe}");
        assert!(
            (stale - at_ebe).abs() > 1e-3,
            "straddle: the held eta scores differently, {stale} vs {at_ebe}"
        );

        let oracle: Vec<f64> = subject_reconverged_fd_gradient(
            &x,
            params,
            model,
            &pop.subjects[0],
            &held,
            &bounds,
            &opts,
        )
        .iter()
        .map(|g| 2.0 * g)
        .collect();
        let gap = worst_rel_gap(&g, &oracle);
        eprintln!("MEASURE served vs central difference of the re-solved objective {gap:.3e}");
        assert!(gap < 3e-6, "{gap:e}");
    }

    /// #3009 review 3: the exact route returns the mode its gradient was taken at. A re-solve
    /// left above `POLISH_TARGET_TOL` (here `inner_tol = 0.1`, so the tight twin stops at
    /// 1e-3) is polished to the mode inside the adjoint pass, and the store must adopt that
    /// polished mode, not the unpolished re-solve the pass started from: the gradient and the
    /// stored `η̂` would then sit at different points.
    ///
    /// Asserted: the loose re-solve is off the true EBE (the premise, a straddle: a re-solve
    /// the pass does not polish would pass the check below), the returned mode is the true EBE
    /// to within the polish target, and the gradient is the exact one at the true EBE.
    /// Mutation: returning the re-solve's own `η̂` (dropping the third element of
    /// `subject_analytic_outer_gradient_dx`) puts the mode 1e-3 off, which reddens the mode
    /// check and the premise's gap is what it is measured against.
    #[test]
    fn the_exact_route_returns_the_polished_mode_it_differentiated_at() {
        use crate::estimation::inner_optimizer::find_ebe_for_stage;
        let prep = crate::prepare_run("examples/warfarin.ferx", Some("data/warfarin.csv"))
            .expect("prepare");
        let model = &prep.parsed.model;
        let subject = &prep.population.subjects[0];
        let params = &prep.init_params;
        let PackedStart { packed: x, .. } = pack_with_bounds(params);
        let at = unpack_params(&x, params);
        let gap = |a: &[f64], b: &[f64]| {
            let mut w = 0.0f64;
            for (u, v) in a.iter().zip(b) {
                assert!(u.is_finite() && v.is_finite(), "{u} / {v}");
                w = w.max((u - v).abs()); // nan-ok: every operand asserted finite above
            }
            w
        };
        // The inner solver finishes quadratically from a nearby start, so a loose tolerance does
        // not by itself leave the re-solve off the mode: sweep tolerances and offsets, and test
        // every case where it does (at least one must).
        let mut straddled = 0;
        for tol in [1.0, 100.0, 1e4, 1e6] {
            for off in [0.5, 1.0, 2.0, 4.0] {
                let loose = FitOptions {
                    method: EstimationMethod::FoceI,
                    interaction: true,
                    inner_tol: tol,
                    ..FitOptions::default()
                };
                let truth =
                    find_ebe_for_stage(model, subject, &at, 500, 1e-12, None, None, 0, &loose);
                let held = &truth.eta + DVector::from_element(model.n_eta, off);
                let (_, resolve) = resolve_subject_ebe(
                    &x,
                    params,
                    model,
                    subject,
                    held.as_slice(),
                    crate::estimation::fd_resolution::tight_tol(loose.inner_tol),
                    &loose,
                );
                if !crate::estimation::fd_resolution::ebe_resolved(&resolve) {
                    continue;
                }
                let unpolished = gap(resolve.eta.as_slice(), truth.eta.as_slice());
                let Some((g, mode)) =
                    exact_at_resolved_ebe(&x, params, model, subject, &held, &loose)
                else {
                    continue;
                };
                let polished = gap(&mode, truth.eta.as_slice());
                eprintln!(
                    "MEASURE tol {tol} off {off}: unpolished re-solve {unpolished:.3e}, returned mode {polished:.3e}"
                );
                // Straddle: the pass polished this re-solve (it moved the mode), which a
                // re-solve already within the polish target never triggers.
                if gap(&mode, resolve.eta.as_slice()) == 0.0 {
                    continue;
                }
                straddled += 1;
                assert!(
                    polished < unpolished * 0.1,
                    "the returned mode is the polished one: {polished:e} vs unpolished {unpolished:e}"
                );
                let pt =
                    crate::sens::ode_provider::adjoint::PackedPoint::new(params, &x).expect("pt");
                let at_truth = subject_analytic_outer_gradient(
                    model,
                    subject,
                    &pt,
                    truth.eta.as_slice(),
                    true,
                )
                .expect("served at the EBE");
                let to_exact = worst_rel_gap(&g, &at_truth);
                eprintln!("MEASURE gradient vs the exact one at the EBE {to_exact:.3e}");
                assert!(to_exact < 1e-4, "{to_exact:e}");
            }
        }
        assert!(straddled > 0, "premise: some loose re-solve is off the EBE");
    }

    /// #3009 review 1, IOV: the joint `[η̂, κ̂]` mode comes back at the full stacked width,
    /// from an off-mode joint start, and is the re-solved one.
    #[test]
    fn an_iov_served_decline_hands_back_the_joint_mode() {
        use crate::estimation::inner_optimizer::find_ebe_for_stage;
        let stage = FitOptions {
            method: EstimationMethod::Foce,
            interaction: false,
            ..FitOptions::default()
        };
        let prep = crate::prepare_run("examples/warfarin_iov.ferx", Some("data/warfarin_iov.csv"))
            .expect("prepare");
        let (model, s) = (&prep.parsed.model, &prep.population.subjects[0]);
        let p = &prep.init_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(p);
        let at = unpack_params(&x, p);
        let ebe = find_ebe_for_stage(model, s, &at, 500, 1e-12, None, None, 0, &stage);
        let mode_true = joint_warm_start(&ebe.eta, &ebe.kappas);
        let held = &mode_true + DVector::from_element(mode_true.len(), 0.2);
        let log = OuterFdDeclineLog::new(1);
        log.record(0);
        let (_, mode) =
            declined_salvage(false, 0, &x, p, model, s, &held, &bounds, &stage, &log, None);
        let mode = mode.expect("an exact salvage hands its mode back");
        assert_eq!(mode.len(), mode_true.len(), "eta and every occasion's kappa");
        let (mut to_true, mut to_held) = (0.0f64, 0.0f64);
        for ((m, t), h) in mode.iter().zip(mode_true.iter()).zip(held.iter()) {
            assert!(m.is_finite());
            to_true = to_true.max((m - t).abs()); // nan-ok: m asserted finite in this loop
            to_held = to_held.max((m - h).abs()); // nan-ok: m asserted finite in this loop
        }
        eprintln!(
            "MEASURE IOV joint mode: {to_true:.3e} from the mode, {to_held:.3e} from the held start"
        );
        assert!(to_true < 1e-4, "re-solved: {to_true:e}");
        assert!(to_held > 0.1, "straddle: the held start is off the mode: {to_held:e}");
    }

    /// #3009 review 2: a repelled declined subject (objective at the sentinel at the held
    /// `η̂`) contributes zero and is recorded as such. The warning then says that, with the
    /// discriminator (the zero sentence) and its negatives (not the held-EBE remedy, not
    /// a reconverged difference). Without the flag the same log reads as exact and is silent
    /// (second half), so dropping `record_repelled` in [`non_iov_declined_salvage`] reddens it.
    #[test]
    fn a_repelled_declined_subject_is_recorded_and_worded_as_zero() {
        let (model, _analytic, declining) = analytic_and_declining();
        let params = &model.default_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(params);
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let pop = mk_pop(vec![declining.clone(), declining.clone()]);
        let n_obs = declining.observations.len();
        let eta = DVector::from_element(model.n_eta, 0.1);
        let h_repelled = DMatrix::from_element(n_obs, model.n_eta, f64::NAN);
        let log = OuterFdDeclineLog::new(2);
        log.record(0);
        log.record(1);
        // Both were served exactly at an earlier evaluation (recorded as the salvage does);
        // subject 0 is then repelled, which must outrank that.
        log.record_exact(0);
        log.record_exact(1);
        let (g, mode) = non_iov_declined_salvage(
            false,
            &x,
            params,
            &model,
            &pop,
            0,
            &eta,
            &h_repelled,
            &bounds,
            &opts,
            &log,
            None,
        );
        assert_eq!((g, mode), (vec![0.0; x.len()], None));
        let w = outer_fd_fallback_warning(&pop, &log).expect("a zeroed decline warns");
        assert!(
            w.contains(
                "of these, 1 were re-solved to their EBEs at the trial point and given the exact analytic gradient there. Another 1 contributed no gradient at some of the trial points where they declined: their objective there was non-finite or at the failed-subject sentinel"
            ) && !w.contains("incumbent guard"),
            "{w}"
        );
        assert!(
            !w.contains("held-EBE")
                && !w.contains("reconverge_gradient_interval")
                && !w.contains("finite-difference"),
            "a zero-filled subject is not a held-EBE or reconverged one: {w}"
        );
        // The flag is what makes it zero: the exact-only log is silent, and gains the
        // warning exactly when the subject is also recorded as zeroed.
        let log2 = OuterFdDeclineLog::new(2);
        log2.record(0);
        log2.record_exact(0);
        assert!(outer_fd_fallback_warning(&pop, &log2).is_none());
        log2.record_repelled(0);
        assert!(outer_fd_fallback_warning(&pop, &log2).is_some());
    }

    /// #3004 (B2.7) under IOV, through [`declined_salvage`] directly (the IOV assembly does not
    /// read the forced flags): the salvage at the re-solved joint mode equals the analytic IOV
    /// gradient and the reconverged oracle, and is recorded exact.
    #[test]
    fn an_iov_decline_is_served_at_the_resolved_joint_mode() {
        use crate::estimation::inner_optimizer::find_ebe_for_stage;
        let stage = FitOptions {
            method: EstimationMethod::Foce,
            interaction: false,
            ..FitOptions::default()
        };
        let prep = crate::prepare_run("examples/warfarin_iov.ferx", Some("data/warfarin_iov.csv"))
            .expect("prepare");
        let (model, s) = (&prep.parsed.model, &prep.population.subjects[0]);
        let p = &prep.init_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(p);
        let at = unpack_params(&x, p);
        let ebe = find_ebe_for_stage(model, s, &at, 500, 1e-12, None, None, 0, &stage);
        let stacked = joint_warm_start(&ebe.eta, &ebe.kappas);
        assert!(stacked.iter().any(|e| e.abs() > 1e-2), "fixture: off zero, {stacked:?}");
        let log = OuterFdDeclineLog::new(1);
        log.record(0);
        let (served, mode) =
            declined_salvage(false, 0, &x, p, model, s, &stacked, &bounds, &stage, &log, None);
        assert!(log.all_declines_exact(), "served exactly");
        // The joint mode the gradient was taken at flows back like a polished one: the full
        // stacked [η̂, κ̂] width, so `adopt_polished_modes` takes the κ̂ cells too.
        assert_eq!(mode.expect("an exact salvage hands its mode back").len(), stacked.len());
        let analytic = crate::estimation::sens_outer_gradient::subject_packed_gradient_foce_iov(
            model,
            s,
            p,
            &x,
            stacked.as_slice(),
        )
        .expect("in scope");
        let oracle = subject_reconverged_fd_gradient(&x, p, model, s, &stacked, &bounds, &stage);
        let (to_analytic, to_oracle) =
            (worst_rel_gap(&served, &analytic), worst_rel_gap(&served, &oracle));
        eprintln!("MEASURE IOV served vs analytic {to_analytic:.3e}, vs oracle {to_oracle:.3e}");
        assert!(to_analytic < 1e-6, "{to_analytic:e}");
        assert!(to_oracle < 3e-6, "{to_oracle:e}");
    }

    /// #3004: where the exact route fails too (every plan of this subject fails), a
    /// non-structural decline takes the reconverged difference — bit for bit the oracle — and
    /// is recorded as such, so the warning and the reporting gradient do not call it exact.
    /// The structural flag is *not* set (it is the caller's claim about the subject).
    #[test]
    fn a_decline_the_exact_route_cannot_serve_is_reconverged_and_recorded() {
        let (model, _, declining) = analytic_and_declining();
        let pop = mk_pop(vec![declining.clone()]);
        let params = &model.default_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(params);
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let eta = DVector::from_element(model.n_eta, 0.1);
        let log = OuterFdDeclineLog::new(1);
        log.record(0);
        let (got, mode) = declined_salvage(
            false,
            0,
            &x,
            params,
            &model,
            &pop.subjects[0],
            &eta,
            &bounds,
            &opts,
            &log,
            None,
        );
        assert!(mode.is_none(), "a reconverged salvage has no single mode");
        let oracle =
            subject_reconverged_fd_gradient(&x, params, &model, &declining, &eta, &bounds, &opts);
        assert_eq!(got, oracle);
        assert!(!log.all_declines_exact(), "reconverged FD is not exact");
        assert_eq!(log.n_structural_for_test(), 0);
    }

    /// An all-analytic population is silent.
    #[test]
    fn silent_when_every_subject_is_analytic() {
        let (model, analytic, _) = analytic_and_declining();
        let pop = mk_pop(vec![analytic]);
        let log = record_one_gradient_eval(&model, &pop);
        assert!(outer_fd_fallback_warning(&pop, &log).is_none());
    }

    /// The case the *inner* warning deliberately suppresses and this one must not: a
    /// population where **every** subject declines while the model-level report still says
    /// analytic. That is the mismatch `gradient_method_outer` gets wrong, so an all-FD
    /// population is exactly when the warning is most needed.
    #[test]
    fn warns_when_every_subject_declines_on_an_in_scope_model() {
        let (model, _, declining) = analytic_and_declining();
        assert_eq!(
            crate::build_info::gradient_method_outer(
                &crate::build_info::BUILD_INFO,
                EstimationMethod::FoceI,
                Optimizer::NloptLbfgs,
                &model,
            ),
            crate::build_info::GradientMethodKind::Analytic,
            "fixture precondition: the model-level report must say analytic, or there is \
             no mismatch to warn about"
        );
        let pop = mk_pop(vec![declining.clone(), declining]);
        let log = record_one_gradient_eval(&model, &pop);
        let w =
            outer_fd_fallback_warning(&pop, &log).expect("an all-FD in-scope population must warn");
        assert!(w.contains("2 of 2"), "got: {w}");
    }

    /// A log nobody wrote to is silent. This is the property that makes every route gate
    /// unnecessary: BOBYQA (including a mixture's `Auto` off the analytic gradient), GN, trust-region,
    /// `reconverge_gradient_interval = 1` and `outer_maxiter = 0` all reach the end
    /// without touching the analytic branch, so there is nothing to report.
    #[test]
    fn an_untouched_log_says_nothing() {
        let (_, analytic, declining) = analytic_and_declining();
        let pop = mk_pop(vec![analytic, declining]);
        let log = OuterFdDeclineLog::new(pop.subjects.len());
        assert!(
            outer_fd_fallback_warning(&pop, &log).is_none(),
            "a fit that never evaluated an analytic outer gradient must not warn — even \
             with a subject the provider would decline"
        );
    }

    /// #1537 review: a structural decline keys on the held-EBE objective exactly as the
    /// held-EBE salvage does — zero when repelled — but its usable arm is the reconverged
    /// gradient, never the held-EBE one it exists to replace. Both arms pinned, and the
    /// sentinel boundary on both sides.
    #[test]
    fn structural_fill_zeroes_a_repelled_subject_and_reconverges_a_real_one() {
        for nll in [12.3, 9.99e19] {
            assert_eq!(structural_fill(nll), DeclinedFill::Reconverge, "nll = {nll}");
        }
        for nll in [1e20, 2e20, f64::INFINITY, f64::NAN] {
            assert_eq!(structural_fill(nll), DeclinedFill::Zero, "nll = {nll}");
        }
    }

    /// #1537 review, end to end through [`non_iov_declined_salvage`]: a structural subject
    /// whose held-EBE objective is the `1e20` sentinel contributes zero, while the
    /// unguarded reconverged gradient it used to take is large and non-zero at the very
    /// same inputs. A NaN held Jacobian is what repels the subject here: it poisons `R̃`,
    /// whose failed Cholesky returns the sentinel (asserted, not assumed). The usable twin
    /// — same subject, same point, a finite Jacobian — must still take the reconverged
    /// gradient bit-for-bit, so a guard that zeroes every structural subject also reddens.
    #[test]
    fn structural_salvage_zeroes_a_repelled_subject() {
        let (model, _analytic, declining) = analytic_and_declining();
        let params = &model.default_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(params);
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let pop = mk_pop(vec![declining.clone()]);
        let n_obs = declining.observations.len();
        let eta = DVector::from_element(model.n_eta, 0.1);
        let h_repelled = DMatrix::from_element(n_obs, model.n_eta, f64::NAN);
        let h_usable = DMatrix::zeros(n_obs, model.n_eta);

        let p = unpack_params(&x, params);
        let nll_at = |h: &DMatrix<f64>| {
            crate::stats::likelihood::foce_subject_nll(
                &model,
                &declining,
                &p.theta,
                &eta,
                h,
                &p.omega,
                &p.sigma.values,
                &p.residual_correlations,
                true,
            )
        };
        assert_eq!(nll_at(&h_repelled), 1e20, "fixture must hit the sentinel");
        assert!(
            crate::stats::likelihood::is_usable_subject_nll(nll_at(&h_usable)),
            "twin must be a real objective"
        );

        // The straddle: what the unguarded structural branch returned at these inputs.
        let unguarded =
            subject_reconverged_fd_gradient(&x, params, &model, &declining, &eta, &bounds, &opts);
        assert!(
            unguarded.iter().any(|g| g.abs() > 1.0),
            "unguarded reconverge must be non-trivial here, else the zero below is vacuous: \
             {unguarded:?}"
        );

        let salvage = |h: &DMatrix<f64>| {
            non_iov_declined_salvage(
                true,
                &x,
                params,
                &model,
                &pop,
                0,
                &eta,
                h,
                &bounds,
                &opts,
                &OuterFdDeclineLog::new(1),
                None,
            )
        };
        assert_eq!(salvage(&h_repelled).0, vec![0.0; x.len()]);
        assert_eq!(salvage(&h_usable).0, unguarded);
    }

    /// #1722 review finding 1: the per-subject FD salvage re-solves the subject's EBE under
    /// the stage's convention, so for a FOCE stage with proportional error it is a central
    /// difference of the *frozen-variance* FOCE objective — and therefore agrees with the
    /// analytic FOCE packed gradient at the frozen EBE, non-IOV and IOV. Re-solving
    /// conditionally instead differentiates a different function. Measured (macOS arm64):
    /// worst relative error 4.1e-5 non-IOV / 2.5e-6 IOV; with either call site re-solving
    /// conditionally, 9.4e-3 / 1.7e-2. The bound `3e-4` sits 7× above the first and 31×
    /// below the second.
    #[test]
    fn foce_fd_salvage_differentiates_the_frozen_objective() {
        use crate::estimation::inner_optimizer::find_ebe_for_stage;
        let stage = FitOptions {
            method: EstimationMethod::Foce,
            interaction: false,
            ..FitOptions::default()
        };
        let worst_rel = |a: &[f64], b: &[f64]| {
            a.iter().zip(b).fold(0.0_f64, |m, (x, y)| {
                assert!(x.is_finite() && y.is_finite(), "{x} / {y}");
                m.max((x - y).abs() / (1.0 + y.abs()))
            })
        };
        // Non-IOV.
        let prep = crate::prepare_run(
            "nonmem_anchor/foce_ebe_freeze_noiov_fit.ferx",
            Some("data/warfarin_iov.csv"),
        )
        .expect("prepare");
        let (model, s) = (&prep.parsed.model, &prep.population.subjects[0]);
        let p = &prep.init_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(p);
        let at = unpack_params(&x, p);
        let eta = find_ebe_for_stage(model, s, &at, 500, 1e-12, None, None, 0, &stage).eta;
        let salvage = subject_reconverged_fd_gradient(&x, p, model, s, &eta, &bounds, &stage);
        let analytic = crate::estimation::sens_outer_gradient::subject_packed_gradient_foce(
            model,
            s,
            p,
            &x,
            eta.as_slice(),
        )
        .expect("in scope");
        let err = worst_rel(&salvage, &analytic);
        eprintln!("MEASURE non-IOV salvage vs analytic FOCE gradient: {err:.3e}");
        assert!(err < 3e-4, "non-IOV FD salvage vs analytic FOCE gradient: {err:e}");
        // IOV.
        let prep = crate::prepare_run("examples/warfarin_iov.ferx", Some("data/warfarin_iov.csv"))
            .expect("prepare");
        let (model, s) = (&prep.parsed.model, &prep.population.subjects[0]);
        let p = &prep.init_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(p);
        let at = unpack_params(&x, p);
        let ebe = find_ebe_for_stage(model, s, &at, 500, 1e-12, None, None, 0, &stage);
        let mut stacked = ebe.eta.as_slice().to_vec();
        for k in &ebe.kappas {
            stacked.extend_from_slice(k.as_slice());
        }
        let warm = DVector::from_column_slice(&stacked);
        let salvage = subject_reconverged_fd_gradient(&x, p, model, s, &warm, &bounds, &stage);
        let analytic = crate::estimation::sens_outer_gradient::subject_packed_gradient_foce_iov(
            model, s, p, &x, &stacked,
        )
        .expect("in scope");
        let err = worst_rel(&salvage, &analytic);
        eprintln!("MEASURE IOV salvage vs analytic FOCE gradient: {err:.3e}");
        assert!(err < 3e-4, "IOV FD salvage vs analytic FOCE gradient: {err:e}");
    }

    /// #1537 review, #2378: the `1e20` sentinel is finite, so differenced as a value a
    /// repelled side gives a component of ~1e24. `central_diff_packed` treats it as missing
    /// itself, for every caller (the IOV salvage never masked it): the coordinate takes the
    /// one-sided difference on the usable side, which has slope 2 in x0 here — so only that
    /// rule gives 2, where the old drop-to-zero gave 0 and the unmasked difference 5e23. A
    /// sentinel centre makes the one-sided arm unusable too, and the component is zero; a
    /// coordinate with both sides usable keeps its central derivative.
    #[test]
    fn central_diff_packed_treats_the_sentinel_as_missing() {
        let x = [0.0, 1.0];
        let fixed = [false, false];
        let bounds = PackedBounds { lower: vec![-10.0; 2], upper: vec![10.0; 2] };
        let h = 1e-4;
        for sentinel in [1e20, 3e20, f64::INFINITY] {
            // Repelled for x0 > 0; otherwise linear with d/dx0 = 2 and d/dx1 = 3.
            let raw = |v: &[f64]| {
                if v[0] > 0.0 {
                    sentinel
                } else {
                    2.0 * v[0] + 3.0 * v[1]
                }
            };
            assert!(raw(&[h, 1.0]) >= 1e20, "fixture: the plus side is repelled");
            let g = central_diff_packed(&x, &fixed, &[1.0; 2], &bounds, raw);
            assert!((g[0] - 2.0).abs() < 1e-8, "sentinel {sentinel}: {g:?}");
            assert!((g[1] - 3.0).abs() < 1e-8, "sentinel {sentinel}: {g:?}");
        }
        // The centre at the sentinel too: no usable one-sided difference.
        let raw = |v: &[f64]| {
            if v[0] >= 0.0 {
                1e20
            } else {
                2.0 * v[0] + 3.0 * v[1]
            }
        };
        let g = central_diff_packed(&x, &fixed, &[1.0; 2], &bounds, raw);
        assert_eq!(g[0], 0.0, "{g:?}");
        // Just under the sentinel is a value, differenced as one.
        let raw = |v: &[f64]| if v[0] > 0.0 { 9.99e19 } else { 0.0 };
        assert!(central_diff_packed(&x, &fixed, &[1.0; 2], &bounds, raw)[0] > 1e20);
    }

    /// #2378: a reconverged FD probe the EBE guard rejects scores the objective's finite
    /// `1e20` wall, and `central_diff_packed` must treat it as missing, not difference it
    /// as a value. On `warfarin_iov_ode_bloq` at its initial estimates with a small
    /// `inner_maxiter`, probes solved at the stencil tolerance hit the iteration cap, more
    /// than `max_unconverged_frac` of the subjects come back unconverged, and the guard
    /// trips. With `1e20` differenced as a value the gradient's worst component is ~2e23;
    /// the clean components reach 9.0e2. `reporting_fd_gradient` runs the same probes, so
    /// both stencils are bounded.
    ///
    /// The straddle needs a coordinate whose two probes leave different numbers of subjects
    /// unconverged, with `max_unconverged_frac` between them. Which cap gives that depends on
    /// the platform's libm, the M3 objective's last digits and the inner search's stop rules,
    /// and the default fraction 0.1 rarely falls between the two counts: a cap of 8–10 at the
    /// default did until #3282, whose gradient-verified ODE steps made the two probes of every
    /// coordinate converge alike at every cap from 3 to 12 but one. So the test looks for a cap
    /// (3–12) whose probes differ in their counts on some coordinate, puts the fraction halfway
    /// between, and still fails if no cap leaves such a coordinate.
    #[test]
    fn a_guarded_reconverged_probe_is_not_differenced_as_a_value() {
        const N_SUBJ: usize = 10;
        let mut found = false;
        for cap in 3usize..=12 {
            let (model, pop, base) = load_iov_fixture(
                include_str!("../../examples/warfarin_iov_ode_bloq.ferx"),
                "data/warfarin_iov_bloq.csv",
                N_SUBJ,
            );
            let d = FitOptions::default();
            let opts = FitOptions {
                inner_maxiter: cap,
                inner_tol: d.inner_tol,
                ode_reltol: d.ode_reltol,
                ode_abstol: d.ode_abstol,
                ..base
            };
            let params = &model.default_params;
            let x = pack_params(params);
            let bounds = compute_bounds(params);
            let fixed = packed_fixed_mask(params);
            let probe = |k: usize, step: f64| {
                let mut xw = x.clone();
                xw[k] = (x[k] + step).clamp(bounds.lower[k], bounds.upper[k]);
                xw
            };
            let (one_sided, worst) = crate::pool::with_fit_scope(&opts, || {
                let mu = compute_mu_k(&model, &params.theta, opts.mu_referencing);
                let (ehs, _, _, kappas) =
                    run_inner_loop_warm(&model, &pop, params, 500, 1e-8, None, Some(&mu), 0, 0);
                let warm = joint_warm_starts(&ehs, &kappas);
                let tol = stencil_inner_tol(opts.inner_tol);
                // The fraction halfway between the first coordinate's two unconverged counts
                // that differ: a guard on the side with more of them only.
                let split = (0..x.len()).filter(|&k| !fixed[k]).find_map(|k| {
                    let h = 1e-4 * (1.0 + x[k].abs());
                    let [a, b] = [h, -h].map(|step| {
                        reconverged_probe_ofv(
                            &probe(k, step),
                            params,
                            &model,
                            &pop,
                            &warm,
                            &opts,
                            tol,
                        )
                        .1
                        .n_unconverged
                    });
                    (a != b).then(|| (a.min(b) as f64 + 0.5) / N_SUBJ as f64)
                });
                let Some(frac) = split else {
                    return (Vec::new(), [0.0; 2]);
                };
                let opts = FitOptions { max_unconverged_frac: frac, ..opts.clone() };
                // The straddle: a coordinate with exactly **one** guarded side. A coordinate
                // guarded on both sides takes the both-missing arm, where the old wall gave
                // `1e20 − 1e20 = 0` too, so it cannot see the mutation (review r1 #2). A
                // guard is counted by the probe's own value, so a mutation of
                // `central_diff_packed`'s missing-probe gate dies on the magnitude bound
                // below and not here.
                let mut one_sided = Vec::new();
                for k in (0..x.len()).filter(|&k| !fixed[k]) {
                    let h = 1e-4 * (1.0 + x[k].abs());
                    let guarded = [h, -h]
                        .iter()
                        .filter(|&&step| {
                            let (f, _) = reconverged_probe_ofv(
                                &probe(k, step),
                                params,
                                &model,
                                &pop,
                                &warm,
                                &opts,
                                tol,
                            );
                            !(f.is_finite() && f < 1e19)
                        })
                        .count();
                    if guarded == 1 {
                        one_sided.push(k);
                    }
                }
                if one_sided.is_empty() {
                    return (one_sided, [0.0; 2]);
                }
                let worst = |label: &str, g: Vec<f64>| {
                    assert!(g.iter().all(|v| v.is_finite()), "{label}: {g:?}");
                    g.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
                };
                let fed = worst(
                    "reconverged",
                    reconverged_fd_gradient(
                        &x, params, &model, &pop, &ehs, &kappas, &bounds, &opts,
                    ),
                );
                // The reported gradient's stencil runs the same probes, with the (inactive)
                // penalties inside its eval.
                let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(&model, &pop, &opts);
                let priors = build_prior_set(&model, params);
                let reported = worst(
                    "reporting",
                    reporting_fd_gradient(
                        &x, params, &model, &pop, &ehs, &kappas, &bounds, &opts, &nn_reg, &priors,
                    ),
                );
                (one_sided, [fed, reported])
            })
            .unwrap();
            if one_sided.is_empty() {
                continue;
            }
            found = true;
            // Both worst components: 9.035e2 at cap 10 on Linux aarch64 and macOS, 45.4 at cap 9
            // on Linux x86_64 (before #3282, at the default fraction); 9.035e2 at cap 5 on macOS
            // since. The bound is 11× the larger and 19 orders below the 3.1e23 a differenced
            // `1e20` produces at cap 9 (1.9e23 at cap 5; the mutation, measured).
            eprintln!(
                "MEASURE #2378 cap {cap}: one-sided coordinates {one_sided:?}, worst |g| {worst:?}"
            );
            for (label, w) in ["reconverged", "reporting"].iter().zip(worst) {
                assert!(w < 1e4, "{label}: worst |g| {w:e}, a guarded probe was differenced");
            }
            break;
        }
        assert!(found, "fixture: no cap in 3–12 leaves a coordinate with exactly one guarded side");
    }

    /// #2378: a missing probe (NaN) takes the one-sided difference against the centre, on
    /// whichever side survives; both sides missing is zero; and the centre is evaluated only
    /// when a coordinate needs it. `f = (x0 − 1)² + 3·x1`: at x0 = 2 the exact slope is 2,
    /// a one-sided difference of step `h` is `2 ± h`, and the old drop-to-zero would be 0.
    #[test]
    fn central_diff_packed_falls_back_to_one_side_for_a_missing_probe() {
        let x = [2.0, 1.0];
        let fixed = [false, false];
        let bounds = PackedBounds { lower: vec![-10.0; 2], upper: vec![10.0; 2] };
        let f = |v: &[f64]| (v[0] - 1.0).powi(2) + 3.0 * v[1];
        let h = 1e-4 * (1.0 + x[0]);
        let calls = std::cell::Cell::new(0usize);
        let counted = |v: &[f64]| {
            if v == x {
                calls.set(calls.get() + 1);
            }
            f(v)
        };
        // Both sides present: central, and the centre is never evaluated.
        let g = central_diff_packed(&x, &fixed, &[1.0; 2], &bounds, counted);
        assert!((g[0] - 2.0).abs() < 1e-9 && (g[1] - 3.0).abs() < 1e-9, "{g:?}");
        assert_eq!(calls.get(), 0, "no coordinate needed the centre");

        for (side, want) in [("plus missing", 2.0 - h), ("minus missing", 2.0 + h)] {
            calls.set(0);
            let g = central_diff_packed(&x, &fixed, &[1.0; 2], &bounds, |v: &[f64]| {
                let missing = if side == "plus missing" { v[0] > x[0] } else { v[0] < x[0] };
                if missing {
                    f64::NAN
                } else {
                    counted(v)
                }
            });
            assert!((g[0] - want).abs() < 1e-9, "{side}: {} vs {want}", g[0]);
            assert!((g[1] - 3.0).abs() < 1e-9, "{side}: the other coordinate is central");
            assert_eq!(calls.get(), 1, "{side}: the centre is evaluated once");
        }

        let g = central_diff_packed(&x, &fixed, &[1.0; 2], &bounds, |v: &[f64]| {
            if v[0] != x[0] {
                f64::NAN
            } else {
                f(v)
            }
        });
        assert_eq!(g[0], 0.0, "both sides missing");
        assert!((g[1] - 3.0).abs() < 1e-9, "{g:?}");
    }

    /// #2187: `central_diff_packed` steps coordinate `k` by `fd_step(1e-4, xₖ, floor[k])`.
    /// A small identity-packed θ (floor `|θ₀|`) is stepped relative to that floor, where the
    /// pre-#2187 `1e-4·(1 + |x|)` was 1.3 % of 0.0077; a coordinate with floor 1 keeps that
    /// step bit for bit. Every probe's offset is recorded, so either half of the mutation
    /// (the floor ignored, or applied to the unit coordinate) reddens it.
    #[test]
    fn central_diff_packed_steps_a_small_identity_theta_relative_to_its_floor() {
        let x = [0.0077, 7.7];
        let floor = [0.0077, 1.0];
        let fixed = [false, false];
        let bounds = PackedBounds { lower: vec![-100.0; 2], upper: vec![100.0; 2] };
        let steps = std::cell::RefCell::new(vec![Vec::new(); 2]);
        let _ = central_diff_packed(&x, &fixed, &floor, &bounds, |v: &[f64]| {
            for k in 0..2 {
                if v[k] != x[k] {
                    steps.borrow_mut()[k].push(v[k] - x[k]);
                }
            }
            v[0] + v[1]
        });
        let steps = steps.into_inner();
        let small = 1e-4 * (0.0077 + 0.0077);
        assert_eq!(steps[0].len(), 2, "{steps:?}");
        for d in &steps[0] {
            assert!((d.abs() - small).abs() < 1e-15, "small θ step {d:e}");
        }
        let unit = 1e-4 * (1.0 + 7.7);
        assert_eq!(
            steps[1].iter().map(|d| d.abs()).collect::<Vec<_>>(),
            vec![(7.7 + unit) - 7.7, 7.7 - (7.7 - unit)],
            "a unit-floor coordinate keeps the pre-#2187 step bit for bit"
        );
    }

    /// #2187 review: the stencil skips a coordinate only when its probes collapse onto one
    /// point, never on the size of their span. A θ declared at 1e-14 is stepped by
    /// `1e-4·2e-14`, a span of 4e-18 — under the absolute `1e-16` cutoff that once returned an
    /// exact 0 there. The slope `1e14` of `1e14·x` must come back; a box pinned to `x` (a FIX) must
    /// still read 0 with no probe evaluated.
    #[test]
    fn central_diff_packed_differences_a_tiny_theta_and_skips_only_a_collapsed_box() {
        let x = [1e-14, 1e-14];
        let floor = [1e-14, 1e-14];
        let bounds = PackedBounds { lower: vec![-1e-12, 1e-14], upper: vec![1e-12, 1e-14] };
        let evals = std::cell::Cell::new(0usize);
        let g = central_diff_packed(&x, &[false, false], &floor, &bounds, |v: &[f64]| {
            if v[1] != x[1] {
                evals.set(evals.get() + 1);
            }
            1e14 * v[0] + 1e14 * v[1]
        });
        // Measured (macOS arm64): 7.1e-14 relative.
        let rel = (g[0] / 1e14 - 1.0).abs();
        assert!(rel < 1e-9, "tiny θ slope {:e} (want 1e14), rel {rel:e}", g[0]);
        assert_eq!(g[1], 0.0, "a collapsed box reads 0");
        assert_eq!(evals.get(), 0, "a collapsed box evaluates no probe");
    }

    /// Warfarin's FOCEI model with `V` written as `V = TVV_S / k` (the #2187 reproduction),
    /// `TVV_S` identity-packed (bounded at `±100·TVV_S`) and started 5 % off the estimate.
    fn warfarin_scaled_v(k: f64) -> (CompiledModel, Population) {
        let tvv = 8.124591 * k;
        let src = format!(
            "[parameters]
  theta TVCL(0.132695, 0.001, 10.0)
  theta TVV_S({tvv:e}, {lo:e}, {hi:e})
  theta TVKA(0.810796, 0.01, 50.0)
  omega ETA_CL ~ 0.028590
  omega ETA_V  ~ 0.009592
  omega ETA_KA ~ 0.335871
  sigma PROP_ERR ~ 0.010565 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV_S / {k:e} * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[error_model]
  DV ~ proportional(PROP_ERR)
",
            lo = -100.0 * tvv,
            hi = 100.0 * tvv,
        );
        let model = crate::parser::model_parser::parse_model_string(&src).expect("model parses");
        let mut pop = crate::read_nonmem_csv(std::path::Path::new("data/warfarin.csv"), None, None)
            .expect("warfarin data loads");
        pop.subjects.truncate(8);
        (model, pop)
    }

    /// #2187: the reconverged FD gradients — population, reporting and per-subject — on a
    /// small identity-packed θ. `TVV_S` enters only through `V = TVV_S / k`, so
    /// `k·∂OFV/∂TVV_S` at scale `k` is the same number as `∂OFV/∂TVV_S` at `k = 1`. Before
    /// #2187 the `1e-4·(1 + |x|)` step was 12 % of `TVV_S` at `k = 1e-4`; the
    /// measurements before and after are below.
    #[test]
    fn reconverged_fd_gradients_step_a_small_identity_theta_relatively() {
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let iv = 1; // TVV_S's packed coordinate
        let grads = |k: f64| -> [f64; 3] {
            let (model, pop) = warfarin_scaled_v(k);
            let params = &model.default_params;
            let x = pack_params(params);
            assert_eq!(x[iv], params.theta[1], "fixture: TVV_S is identity-packed");
            let bounds = compute_bounds(params);
            crate::pool::with_fit_scope(&opts, || {
                let mu = compute_mu_k(&model, &params.theta, opts.mu_referencing);
                let (ehs, _, _, kappas) =
                    run_inner_loop_warm(&model, &pop, params, 500, 1e-8, None, Some(&mu), 0, 0);
                let pop_g = reconverged_fd_gradient(
                    &x, params, &model, &pop, &ehs, &kappas, &bounds, &opts,
                );
                let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(&model, &pop, &opts);
                let priors = build_prior_set(&model, params);
                let rep_g = reporting_fd_gradient(
                    &x, params, &model, &pop, &ehs, &kappas, &bounds, &opts, &nn_reg, &priors,
                );
                let sub_g = subject_reconverged_fd_gradient(
                    &x,
                    params,
                    &model,
                    &pop.subjects[0],
                    &ehs[0],
                    &bounds,
                    &opts,
                );
                [k * pop_g[iv], k * rep_g[iv], k * sub_g[iv]]
            })
            .unwrap()
        };
        let reference = grads(1.0);
        let scaled = grads(1e-4);
        // Measured (macOS arm64): population and reporting 2.0e-7, subject 8.4e-7. Under
        // the pre-#2187 step: population and reporting 1.1e-1, subject 4.7e-1. Every leg is
        // printed before any is asserted, so a reverted caller names itself.
        let rels: Vec<f64> = ["population", "reporting", "subject"]
            .iter()
            .zip(reference.iter().zip(scaled.iter()))
            .map(|(label, (r, s))| {
                assert!(r.is_finite() && s.is_finite(), "{label}: {r} vs {s}");
                assert!(r.abs() > 1e-3, "fixture: {label} gradient in TVV is live ({r})");
                let rel = (s - r).abs() / r.abs();
                eprintln!("MEASURE #2187 {label}: k=1 {r:e}, k=1e-4 scaled {s:e}, rel {rel:e}");
                rel
            })
            .collect();
        for (label, rel) in ["population", "reporting", "subject"].iter().zip(&rels) {
            assert!(*rel < 1e-5, "{label}: rel {rel:e}");
        }
    }

    /// #2406: the production reconverged-FD gradient of a `[covariate_nn]` weight declared
    /// at `1e-4`, against the exact adjoint gradient at the same point and EBEs. Before
    /// #2406 the weight took the `|θ₀|` floor, a step of about `1e-8` in its own units; it
    /// now keeps the unit floor. `TVKA`, outside the network, is the control: the two
    /// gradients must agree there too, or the comparison is in the wrong units.
    #[cfg(feature = "nn")]
    #[test]
    fn a_small_covariate_nn_weight_gets_its_exact_gradient_from_the_fd_route() {
        let mut model = crate::parser::model_parser::parse_model_string(
            "[parameters]
  theta TVQ(6.0, 0.1, 50.0)
  theta TVKA(0.5, 0.05, 10.0)
  omega ETA_CL ~ 0.1
  sigma PROP ~ 0.1 (sd)

[covariate_nn TYPICAL_PK]
  inputs     = [CRCL, WT]
  center     = [90, 70]
  scale      = [30, 15]
  outputs    = [CL, V1, V2]
  layers     = [3]
  activation = tanh
  output     = softplus
  init       = [4.0, 40.0, 80.0]

[individual_parameters]
  CL = TYPICAL_PK.CL * exp(ETA_CL)
  V1 = TYPICAL_PK.V1
  Q  = TVQ
  V2 = TYPICAL_PK.V2
  KA = TVKA

[structural_model]
  pk two_cpt_oral(cl=CL, v1=V1, q=Q, v2=V2, ka=KA)

[error_model]
  DV ~ proportional(PROP)
",
        )
        .expect("model parses");
        // The output layer's zero init leaves every first-layer weight's gradient at 0, so
        // each weight gets a fixed non-zero value first; the one under test is then set to
        // 1e-4, a first-layer weight drawn small.
        let ranges = model.nn_weight_theta_ranges();
        for i in ranges.iter().flat_map(|r| r.clone()) {
            model.default_params.theta[i] = 0.3 * (1.7 * i as f64).sin();
        }
        let w = ranges.first().expect("the network has weights").start;
        model.default_params.theta[w] = 1e-4;
        let mut pop =
            crate::read_nonmem_csv(std::path::Path::new("data/two_cpt_oral_cov.csv"), None, None)
                .expect("data loads");
        pop.subjects.truncate(8);
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let params = &model.default_params;
        let x = pack_params(params);
        assert_eq!(x[w], 1e-4, "fixture: the weight is identity-packed at its θ₀");
        let bounds = compute_bounds(params);
        let (fd, exact) = crate::pool::with_fit_scope(&opts, || {
            let mu = compute_mu_k(&model, &params.theta, opts.mu_referencing);
            let (ehs, _, _, kappas) =
                run_inner_loop_warm(&model, &pop, params, 500, 1e-10, None, Some(&mu), 0, 0);
            let fd =
                reconverged_fd_gradient(&x, params, &model, &pop, &ehs, &kappas, &bounds, &opts);
            let mut exact = vec![0.0; x.len()];
            for (s, eh) in pop.subjects.iter().zip(&ehs) {
                let g = crate::estimation::sens_outer_gradient::subject_packed_gradient(
                    &model,
                    s,
                    params,
                    &x,
                    eh.as_slice(),
                )
                .expect("the adjoint serves every subject of this fixture");
                // `subject_packed_gradient` is of the subject's −log L; the reconverged FD is of
                // the OFV, −2 log L (the control coordinate pins the factor: both legs off by
                // exactly 2 without it).
                for (e, gi) in exact.iter_mut().zip(&g) {
                    *e += 2.0 * gi;
                }
            }
            (fd, exact)
        })
        .unwrap();
        for (label, k) in [("weight", w), ("TVKA (control)", 1)] {
            let (f, e) = (fd[k], exact[k]);
            assert!(f.is_finite() && e.is_finite(), "{label}: fd {f} exact {e}");
            assert!(e.abs() > 1e-3, "fixture: the {label} gradient is live ({e})");
            let rel = (f - e).abs() / e.abs();
            eprintln!("MEASURE #2406 {label}: fd {f:e} exact {e:e} rel {rel:e}");
            // Measured (Linux x86_64): weight 1.1e-8, TVKA 4.7e-9; 1e-7 is 9× the weight's.
            // Under the pre-#2406 |θ₀| floor the weight is 6.4e-3 off.
            assert!(rel < 1e-7, "{label}: fd {f:e} vs exact {e:e}, rel {rel:e}");
        }
    }

    /// #2406: the resolution gate is entered only for a coordinate whose floor is below 1 —
    /// a floor-1 coordinate takes the ungated difference bit for bit and never calls the tight
    /// twin — and a floored coordinate whose twin agrees keeps its #2187 step: on a clean
    /// objective it is accepted at the first step, from two twin probes, and takes the twin's
    /// difference there. The twin's slope in `x₀` is the objective's plus 1e-5, well inside
    /// `RESOLVED_REL` but a different number, so the difference shows which side it came from.
    /// #3097: a coordinate whose difference overflows with both probes usable is zeroed and
    /// reported, gated or not. Coordinate 0 is declared at `1e-300`, so its span is `2e-304`
    /// and a jump of `2e19` (each side below the `1e20` wall) gives `1e323`; the twin never
    /// resolves, so the gate keeps its first step's difference. Coordinate 1 is an ordinary
    /// difference and is not reported. Dies when the helper drops the report on either path.
    #[test]
    fn the_gradient_helper_reports_a_coordinate_zeroed_for_a_non_finite_difference() {
        let x = [0.0, 1.5];
        let fixed = [false, false];
        let bounds = PackedBounds { lower: vec![-10.0; 2], upper: vec![10.0; 2] };
        let f = |v: &[f64]| 1e19 * v[0].signum() * f64::from(v[0] != 0.0) + v[1] * v[1];
        let floor = [1e-300, 1.0];
        let unresolved = |_: &[f64]| -> Option<f64> { None };
        for tight in [None, Some(&unresolved as &dyn Fn(&[f64]) -> Option<f64>)] {
            let d = central_diff_packed_gated(&x, &fixed, &floor, &bounds, f, tight);
            assert_eq!(d.nonfinite, vec![0], "gated: {}", tight.is_some());
            assert_eq!(d.grad[0], 0.0);
            assert!((d.grad[1] - 3.0).abs() < 1e-6, "{}", d.grad[1]);
        }
        // The straddle: a jump the span does not overflow is a value, not a report.
        let small = |v: &[f64]| f(v) * 1e-30;
        let d = central_diff_packed_gated(&x, &fixed, &floor, &bounds, small, None);
        assert!(d.nonfinite.is_empty() && d.grad[0] > 1e200, "{:?} {:?}", d.nonfinite, d.grad);
    }

    /// #3718: a coordinate with no usable probe is left at 0 and listed in `missing`. The four
    /// coordinates are: both sides rejected; one side rejected, which takes the one-sided
    /// difference and is not listed; both usable; and fixed, which is never probed. With the
    /// centre rejected too, the one-sided coordinate has nothing to difference and is listed.
    #[test]
    fn the_gradient_helper_lists_a_coordinate_no_probe_could_form() {
        let x = [0.0; 4];
        let fixed = [false, false, false, true];
        let bounds = PackedBounds { lower: vec![-10.0; 4], upper: vec![10.0; 4] };
        let at = |v: &[f64], centre: f64| {
            if v[0] != 0.0 || v[1] < 0.0 || v[3] != 0.0 {
                1e20
            } else if v.iter().all(|c| *c == 0.0) {
                centre
            } else {
                1.0 + 2.0 * v[1] + 3.0 * v[2]
            }
        };
        let floor = [1.0; 4];
        let d = central_diff_packed_gated(&x, &fixed, &floor, &bounds, |v| at(v, 1.0), None);
        assert_eq!(d.missing, vec![0]);
        assert_eq!(d.grad[0], 0.0);
        assert!((d.grad[1] - 2.0).abs() < 1e-8 && (d.grad[2] - 3.0).abs() < 1e-8, "{:?}", d.grad);
        let d = central_diff_packed_gated(&x, &fixed, &floor, &bounds, |v| at(v, 1e20), None);
        assert_eq!(d.missing, vec![0, 1]);
        assert!((d.grad[2] - 3.0).abs() < 1e-8, "{:?}", d.grad);
    }

    #[test]
    fn the_gradient_gate_leaves_floor_one_and_resolved_coordinates_alone() {
        use crate::estimation::parameterization::fd_step;
        let x = [2e-3, 1.5];
        let fixed = [false, false];
        let bounds = PackedBounds { lower: vec![-10.0; 2], upper: vec![10.0; 2] };
        let f = |v: &[f64]| 3.0 * v[0] + 5.0 * v[0] * v[0] + 0.5 * v[1] * v[1] + v[0] * v[1];
        let bits = |g: &[f64]| g.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let panics = |_: &[f64]| -> Option<f64> { panic!("a floor-1 coordinate reached the gate") };
        let gated =
            central_diff_packed_gated(&x, &fixed, &[1.0; 2], &bounds, f, Some(&panics)).grad;
        let ungated = central_diff_packed(&x, &fixed, &[1.0; 2], &bounds, f);
        assert_eq!(bits(&gated), bits(&ungated));

        let floor = [2e-3, 1.0];
        let calls = std::cell::Cell::new(0usize);
        let shifted = |v: &[f64]| f(v) + 0.25 + 1e-5 * v[0];
        let twin = |v: &[f64]| {
            calls.set(calls.get() + 1);
            Some(shifted(v))
        };
        let gated = central_diff_packed_gated(&x, &fixed, &floor, &bounds, f, Some(&twin)).grad;
        let ungated = central_diff_packed(&x, &fixed, &floor, &bounds, f);
        assert_eq!(calls.get(), 2, "accepted at the first step, on its two twin probes");
        let h = fd_step(1e-4, x[0], floor[0]);
        let at = |x0: f64| shifted(&[x0, x[1]]);
        let twin_diff = (at(x[0] + h) - at(x[0] - h)) / ((x[0] + h) - (x[0] - h));
        assert_eq!(gated[0].to_bits(), twin_diff.to_bits());
        assert_ne!(
            twin_diff.to_bits(),
            ungated[0].to_bits(),
            "fixture: the twin's difference is distinguishable from the stencil's"
        );
        assert!((gated[0] - ungated[0]).abs() < 2e-5, "{gated:?} vs {ungated:?}");
        assert_eq!(gated[1].to_bits(), ungated[1].to_bits());
    }

    /// #2406: a floored coordinate whose τ probes *stall* — warm-started at the mode, they stop
    /// inside the tolerance ball when the perturbation is small — is grown until its twin agrees,
    /// and takes the twin's difference there. The stall is modelled as a flat spot of
    /// half-width `s = 1e-12` in the τ objective: it biases the τ slope by `s/h`, i.e. 1.7e-3 at
    /// the #2187 step `h = 2e-10`, 3.3e-5 at floor 1e-4, and 3.3e-6 at floor 1e-3, the first
    /// inside `RESOLVED_REL`. The τ/100 twin is the exact objective. The other coordinate,
    /// floor 1, keeps its ungated difference bit for bit.
    #[test]
    fn the_gradient_gate_grows_a_stalled_step_and_returns_the_twin_difference() {
        use crate::estimation::fd_resolution::{RESOLVED_REL, STEP_GROWTH};
        use crate::estimation::parameterization::fd_step;

        let x = [1e-6, 1.5];
        let floor = [1e-6, 1.0];
        let fixed = [false, false];
        let bounds = PackedBounds { lower: vec![-10.0; 2], upper: vec![10.0; 2] };
        let g = |v: &[f64]| 3.0 * v[0] + 5.0 * v[0] * v[0] + 0.5 * v[1] * v[1];
        let s = 1e-12;
        let stalled = |v: &[f64]| g(v) - (v[0] - x[0]).clamp(-s, s);
        let twin = |v: &[f64]| Some(g(v));
        let want = 3.0 + 10.0 * x[0];

        let gated =
            central_diff_packed_gated(&x, &fixed, &floor, &bounds, stalled, Some(&twin)).grad;
        let ungated = central_diff_packed(&x, &fixed, &floor, &bounds, stalled);
        let (rel_gated, rel_ungated) =
            ((gated[0] - want).abs() / want, (ungated[0] - want).abs() / want);
        eprintln!("MEASURE #2406 stalled slope: gated {rel_gated:e}, ungated {rel_ungated:e}");
        // The straddle: ungated, the stall is the 1.7e-3 the docstring derives.
        assert!(rel_ungated > 1e-3, "fixture: the τ probes stall ({rel_ungated:e})");
        // The value is the twin's difference at floor 1e-3, bit for bit — not the τ one there
        // (3.3e-6 off), and not the twin's at any other floor.
        let accepted = floor[0] * STEP_GROWTH * STEP_GROWTH * STEP_GROWTH;
        let h = fd_step(1e-4, x[0], accepted);
        let at = |x0: f64| g(&[x0, x[1]]);
        let twin_diff = (at(x[0] + h) - at(x[0] - h)) / ((x[0] + h) - (x[0] - h));
        assert_eq!(gated[0].to_bits(), twin_diff.to_bits(), "{} vs {twin_diff}", gated[0]);
        assert!(rel_gated < RESOLVED_REL, "{rel_gated:e}");
        assert_eq!(gated[1].to_bits(), ungated[1].to_bits());
    }

    /// #2406: a floored coordinate whose τ probe is missing at every step up to the cap leaves
    /// the gate with nothing, and takes the ungated difference at its own floor, with its
    /// one-sided fallback — the covariance gate's fallback too — not the one at floor 1, the
    /// largest step there is (review r1, row 2: on a `TVV/k` volume that step is the one
    /// through `V ≤ 0`). `f = (x0 − 1)²` is missing below `x0`; one-sided at step `h` it reads
    /// `2(x0 − 1) + h`.
    #[test]
    fn the_gradient_gate_falls_back_to_its_own_floor_when_a_side_stays_missing() {
        let x = [1e-3];
        let fixed = [false];
        let bounds = PackedBounds { lower: vec![-10.0], upper: vec![10.0] };
        let f = |v: &[f64]| {
            if v[0] < x[0] {
                f64::NAN
            } else {
                (v[0] - 1.0).powi(2)
            }
        };
        let twin = |v: &[f64]| Some(f(v));
        let gated = central_diff_packed_gated(&x, &fixed, &[1e-3], &bounds, f, Some(&twin)).grad;
        let at_floor_one = central_diff_packed(&x, &fixed, &[1.0], &bounds, f);
        let at_own_floor = central_diff_packed(&x, &fixed, &[1e-3], &bounds, f);
        assert_eq!(gated[0].to_bits(), at_own_floor[0].to_bits(), "{gated:?} vs {at_own_floor:?}");
        assert_ne!(at_floor_one[0], at_own_floor[0], "fixture: the two steps differ");
    }

    /// The #2406 reproduction: `examples/two_cpt_oral_cov.ferx`'s model with a covariate
    /// exponent `BETA` on CRCL, declared at `t0` (identity-packed, bounded `±5`; packed
    /// coordinate 6) and entering as `(CRCL/100)^(BETA + c)`. Its sensitivity is O(1), not
    /// `1/t0`, so the #2187 step `1e-4·t0` is the wrong one for it.
    fn two_cpt_cov_beta(t0: f64, c: f64) -> (CompiledModel, Population) {
        let src = format!(
            "[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV1(40.0, 1.0, 500.0)
  theta TVQ(8.0, 0.1, 100.0)
  theta TVV2(80.0, 1.0, 500.0)
  theta TVKA(1.0, 0.01, 10.0)
  theta THETA_WT(0.6, 0.01, 5.0)
  theta BETA({t0:e}, -5.0, 5.0)
  omega ETA_CL ~ 0.15
  omega ETA_V1 ~ 0.15
  omega ETA_Q  ~ 0.08
  omega ETA_V2 ~ 0.08
  omega ETA_KA ~ 0.20
  sigma PROP_ERR ~ 0.04 (sd)
[individual_parameters]
  CL = TVCL * (WT / 70)^THETA_WT * (CRCL / 100)^(BETA + {c:e}) * exp(ETA_CL)
  V1 = TVV1 * (WT / 70)^THETA_WT * exp(ETA_V1)
  Q  = TVQ  * exp(ETA_Q)
  V2 = TVV2 * exp(ETA_V2)
  KA = TVKA * exp(ETA_KA)
[structural_model]
  pk two_cpt_oral(cl=CL, v1=V1, q=Q, v2=V2, ka=KA)
[error_model]
  DV ~ proportional(PROP_ERR)
"
        );
        let model = crate::parser::model_parser::parse_model_string(&src).expect("model parses");
        let mut pop = crate::read_nonmem_csv(Path::new("data/two_cpt_oral_cov.csv"), None, None)
            .expect("data loads");
        pop.subjects.truncate(8);
        (model, pop)
    }

    /// #2406: the R-matrix side of the gate, end to end through the covariance step, on
    /// fixture A at its FOCEI estimate (`β̂ = 0.6798`; `THETA_WT` sits on its lower bound
    /// there). The estimate is moved to `BETA = δ = 1e-4` by shifting the exponent,
    /// `c = β̂ − δ`, so it is the same objective with `BETA` declared at `1e-4`. Under the
    /// #2187 step its FD SE(BETA) was 96 % from the analytic one; the gate grows that
    /// diagonal's step until the τ/100 re-solve agrees. SE(TVCL), floor 1, is the fixture's
    /// own FD-vs-analytic gap, which the gate does not touch.
    #[test]
    fn the_covariance_gate_resolves_a_small_covariate_exponents_se() {
        let beta_hat = 0.6797630658491339;
        let delta = 1e-4;
        let (m, p) = two_cpt_cov_beta(delta, beta_hat - delta);
        let mut est = m.default_params.clone();
        est.theta = vec![
            5.2731892416136725,
            44.80341226071577,
            9.584412470148976,
            92.16535593441313,
            1.4074112031924877,
            0.010000000000000005,
            delta,
        ];
        est.omega = crate::types::OmegaMatrix::from_matrix(
            DMatrix::from_diagonal(&DVector::from_vec(vec![
                0.04468165236754428,
                0.12184225657519575,
                0.05501817239402348,
                0.060478622240645215,
                0.1913558297443002,
            ])),
            est.omega.eta_names.clone(),
            true,
        );
        est.sigma.values = vec![0.0160462218419714];
        let se = |analytic: bool| -> Vec<f64> {
            let opts = FitOptions {
                method: EstimationMethod::FoceI,
                interaction: true,
                outer_maxiter: 0,
                run_covariance_step: true,
                covariance_method: crate::types::CovarianceMethod::Hessian,
                covariance_method_set: true,
                analytic_cov_hessian: analytic,
                ..FitOptions::default()
            };
            let r = crate::fit(&m, &p, &est, &opts).unwrap();
            r.se_theta.clone().expect("fixture: the covariance step succeeds")
        };
        let (exact, fd) = (se(true), se(false));
        let rel = |k: usize| (fd[k] - exact[k]).abs() / exact[k];
        let (rel_beta, rel_cl) = (rel(6), rel(0));
        eprintln!(
            "MEASURE #2406 cov SE(BETA) {:e} vs {:e}: {rel_beta:e}; SE(TVCL) {rel_cl:e}",
            fd[6], exact[6]
        );
        assert!(exact[6] > 0.1, "fixture: SE(BETA) {}", exact[6]);
        // Measured (macOS arm64): SE(BETA) 4.1e-5, SE(TVCL) 3.9e-4.
        assert!(rel_beta < 2e-4, "SE(BETA): rel {rel_beta:e}");
        assert!(rel_cl < 2e-3, "SE(TVCL): rel {rel_cl:e}");
    }

    /// One coordinate `ib` of the reconverged population gradient through
    /// [`central_diff_packed_gated`] at the default point, with the number of population
    /// re-solves it took, its ungated twin, and the exact gradient at a 1e-12 inner solve.
    fn gated_gradient_cell(
        model: &CompiledModel, pop: &Population, opts: &FitOptions, ib: usize,
    ) -> (f64, usize, f64, f64) {
        gated_gradient_cell_twin(model, pop, opts, ib, true)
    }

    /// [`gated_gradient_cell`], with `twin_resolves = false` making every τ/100 re-solve read
    /// as unresolved: what `inner_resolved` gives when one subject falls to Nelder–Mead or
    /// stops unconverged there. The re-solves still run and are counted.
    fn gated_gradient_cell_twin(
        model: &CompiledModel, pop: &Population, opts: &FitOptions, ib: usize, twin_resolves: bool,
    ) -> (f64, usize, f64, f64) {
        let params = &model.default_params;
        let x = pack_params(params);
        let bounds = compute_bounds(params);
        let floors = fd_step_floors(params, model);
        let mut only = vec![true; x.len()];
        only[ib] = false;
        crate::pool::with_fit_scope(opts, || {
            let mu = compute_mu_k(model, &params.theta, opts.mu_referencing);
            let (ehs, _, _, kappas) =
                run_inner_loop_warm(model, pop, params, 500, 1e-8, None, Some(&mu), 0, 0);
            let warm = joint_warm_starts(&ehs, &kappas);
            let n = std::cell::Cell::new(0usize);
            let probe = |xv: &[f64], tol: f64| {
                n.set(n.get() + 1);
                reconverged_probe_ofv(xv, params, model, pop, &warm, opts, tol)
            };
            let tol = stencil_inner_tol(opts.inner_tol);
            let tight = |xv: &[f64]| {
                let (v, st) = probe(xv, crate::estimation::fd_resolution::tight_tol(tol));
                (twin_resolves && crate::estimation::fd_resolution::inner_resolved(&st))
                    .then_some(v)
            };
            let gated = central_diff_packed_gated(
                &x,
                &only,
                &floors,
                &bounds,
                |xv| probe(xv, tol).0,
                Some(&tight),
            )
            .grad[ib];
            let evals = n.replace(0);
            let ungated =
                central_diff_packed(&x, &only, &floors, &bounds, |xv| probe(xv, tol).0)[ib];
            let (ehs_t, hms_t, _, kappas_t) =
                run_inner_loop_warm(model, pop, params, 2000, 1e-12, None, Some(&mu), 0, 0);
            let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(model, pop, opts);
            let priors = build_prior_set(model, params);
            let exact = exact_reporting_gradient(
                &x, params, model, pop, &ehs_t, &hms_t, &kappas_t, &bounds, opts, &nn_reg, &priors,
            )
            .expect("fixture: exact gradient in scope")[ib];
            (gated, evals, ungated, exact)
        })
        .unwrap()
    }

    /// #2406: the gate on fixture A's `BETA`, against the exact gradient. Under the #2187 step
    /// the reconverged difference was 53 % off at `t0 = 1e-10` and 0.28 % at `1e-4`; the gate
    /// grows the step until the τ/100 twin agrees. A `V = TVV_S/k` volume, whose sensitivity
    /// *does* scale as `1/k`, is accepted at its first step: two τ probes and two twins.
    #[test]
    fn the_gradient_gate_resolves_a_small_covariate_exponent_and_keeps_a_scaled_volume_step() {
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        for t0 in [1e-10, 1e-4] {
            let (m, p) = two_cpt_cov_beta(t0, 0.0);
            let (gated, evals, ungated, exact) = gated_gradient_cell(&m, &p, &opts, 6);
            assert!(gated.is_finite() && exact.abs() > 1.0, "fixture A: {gated} vs {exact}");
            let (rel, rel_ungated) =
                ((gated - exact).abs() / exact.abs(), (ungated - exact).abs() / exact.abs());
            eprintln!("MEASURE #2406 A t0={t0:e}: gated {rel:e} [{evals} re-solves], ungated {rel_ungated:e}");
            assert!(
                rel_ungated > 1e-3,
                "fixture A at t0={t0:e}: the #2187 step is off ({rel_ungated:e})"
            );
            assert!(rel < 1e-7, "A t0={t0:e}: rel {rel:e}");
        }
        let (m, p) = warfarin_scaled_v(1e-6);
        let (gated, evals, ungated, exact) = gated_gradient_cell(&m, &p, &opts, 1);
        let rel = (gated - exact).abs() / exact.abs();
        eprintln!(
            "MEASURE #2406 B k=1e-6: gated {rel:e} [{evals} re-solves], ungated {:e}",
            (ungated - exact).abs() / exact.abs()
        );
        assert_eq!(evals, 4, "B is accepted at its first step");
        assert!(rel < 1e-5, "B: rel {rel:e}");
    }

    /// #2406 review r1, row 1: fixture B at its stationary point, where the gradient is too
    /// small for the relative test or the noise guard ever to pass. The gate grew the step until
    /// truncation error made the difference large enough to pass them, and accepted
    /// `k·g = −1.11e-2` at `k = 1e-4…1e-8` (`−2.2e-4` at `1e-2`) after 12 re-solves, where the
    /// ungated difference is `−4.37e-6`; the truncation test now stops at floor 1 and keeps floor
    /// 0's difference, 8 re-solves. `TVV_S = 7.611829143·k` is the stationary value (a secant on
    /// the exact gradient gives it for every `k`), checked here by the exact gradient itself.
    /// Measured (Linux x86_64): gated `k·g = −4.3571e-6` and ungated `−4.3577e-6` against an
    /// exact `1.1e-8`, at both `k`, against an off-optimum `k·g` of 13.3.
    #[test]
    fn the_gradient_gate_keeps_a_scaled_volumes_step_at_its_stationary_point() {
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        for k in [1e-2, 1e-6] {
            let (mut m, p) = warfarin_scaled_v(k);
            m.default_params.theta[1] = 7.611829143 * k;
            let (gated, evals, ungated, exact) = gated_gradient_cell(&m, &p, &opts, 1);
            let (gated, ungated, exact) = (gated * k, ungated * k, exact * k);
            eprintln!(
                "MEASURE #2406 B stationary k={k:e}: gated {gated:e} [{evals} re-solves], \
                 ungated {ungated:e}, exact {exact:e}"
            );
            // At the stationary point to well inside the FD error under test (4.4e-6): the
            // ten-digit TVV_S leaves an exact k·g of 1.1e-8 at both k (Linux x86_64).
            assert!(exact.abs() < 1e-7, "fixture: not at the stationary point ({exact:e})");
            assert!(gated.is_finite() && ungated.is_finite());
            // Floor 0, then floor 1 to see the move: τ and τ/100 at each.
            assert_eq!(evals, 8, "k={k:e}: stopped on the truncation test at floor 1");
            // No worse than the ungated step, 4.37e-6 from the exact gradient here; the gate
            // without the truncation test was 2550× worse at k = 1e-6.
            assert!(
                (gated - exact).abs() <= 1.01 * (ungated - exact).abs(),
                "k={k:e}: gated {gated:e} vs ungated {ungated:e}, exact {exact:e}"
            );
        }
    }

    /// #2406 review r2: fixture B at `k = 1e-6` with the τ/100 twin unresolved at every floor,
    /// off the optimum and at the stationary point. The gate learned nothing, so it must keep
    /// the ungated difference, bit for bit: the same two τ probes at `floor0`. Returning the
    /// cap's τ difference instead gave `k·g = −2.85e13` at both points, against an exact 13.3
    /// and 1.1e-8 (TeunP, macOS arm64). Measured with the fix (macOS arm64): gated = ungated =
    /// 13.339523609018514 off the optimum and −4.357688762219833e-6 at the stationary point,
    /// 21 re-solves each (τ at all seven floors, and the first τ/100 probe at each).
    #[test]
    fn the_gradient_gate_without_a_resolved_twin_keeps_the_ungated_step() {
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let k = 1e-6;
        for stationary in [false, true] {
            let (mut m, p) = warfarin_scaled_v(k);
            if stationary {
                m.default_params.theta[1] = 7.611829143 * k;
            }
            let (gated, evals, ungated, exact) = gated_gradient_cell_twin(&m, &p, &opts, 1, false);
            let (gated, ungated, exact) = (gated * k, ungated * k, exact * k);
            eprintln!(
                "MEASURE #2406 B no-twin stationary={stationary} k={k:e}: gated {gated:e} \
                 [{evals} re-solves], ungated {ungated:e}, exact {exact:e}"
            );
            assert!(gated.is_finite() && ungated.is_finite());
            assert_eq!(
                gated.to_bits(),
                ungated.to_bits(),
                "stationary={stationary}: gated {gated:e} vs ungated {ungated:e}, exact {exact:e}"
            );
        }
    }

    /// #2406: every production caller of the reconverged FD gradient hands
    /// [`central_diff_packed_gated`] its tight twin — population, reporting, and per-subject.
    /// Fixture A at `t0 = 1e-4`, where the #2187 step is 0.28 % off. The reference is the same
    /// model declared at `BETA = 1` with the exponent shifted back by `c = t0 − 1`: one function
    /// of the same exponent, stepped at floor 1, which the gate does not touch. A caller passing
    /// no twin reads the #2187 error and names itself.
    #[test]
    fn every_reconverged_fd_gradient_caller_takes_the_gate() {
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let ib = 6;
        let t0 = 1e-4;
        let grads = |m: &CompiledModel, p: &Population| -> [f64; 3] {
            let params = &m.default_params;
            let x = pack_params(params);
            let bounds = compute_bounds(params);
            crate::pool::with_fit_scope(&opts, || {
                let mu = compute_mu_k(m, &params.theta, opts.mu_referencing);
                let (ehs, _, _, kappas) =
                    run_inner_loop_warm(m, p, params, 500, 1e-8, None, Some(&mu), 0, 0);
                let pop_g =
                    reconverged_fd_gradient(&x, params, m, p, &ehs, &kappas, &bounds, &opts);
                let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(m, p, &opts);
                let priors = build_prior_set(m, params);
                let rep_g = reporting_fd_gradient(
                    &x, params, m, p, &ehs, &kappas, &bounds, &opts, &nn_reg, &priors,
                );
                let sub_g = subject_reconverged_fd_gradient(
                    &x,
                    params,
                    m,
                    &p.subjects[0],
                    &ehs[0],
                    &bounds,
                    &opts,
                );
                [pop_g[ib], rep_g[ib], sub_g[ib]]
            })
            .unwrap()
        };
        let (m, p) = two_cpt_cov_beta(t0, 0.0);
        let small = grads(&m, &p);
        let (m1, p1) = two_cpt_cov_beta(1.0, t0 - 1.0);
        let reference = grads(&m1, &p1);
        let rels: Vec<f64> = ["population", "reporting", "subject"]
            .iter()
            .zip(small.iter().zip(reference.iter()))
            .map(|(label, (s, r))| {
                assert!(s.is_finite() && r.is_finite(), "{label}: {s} vs {r}");
                assert!(r.abs() > 1e-2, "fixture: {label} gradient in BETA is live ({r})");
                let rel = (s - r).abs() / r.abs();
                eprintln!(
                    "MEASURE #2406 callers {label}: t0=1e-4 {s:e}, floor-1 twin {r:e}, rel {rel:e}"
                );
                rel
            })
            .collect();
        // Measured (macOS arm64): population and reporting 2.0e-7, subject 3.8e-6 — the
        // floor-1 reference's own error, since the gated population leg is 5.8e-9 from the
        // exact gradient (above). With a caller's twin removed that leg reads the #2187 step.
        for ((label, rel), bound) in
            ["population", "reporting", "subject"].iter().zip(&rels).zip([1e-6, 1e-6, 2e-5])
        {
            assert!(*rel < bound, "{label}: rel {rel:e}");
        }
    }

    /// [`subject_analytic_outer_gradient`] — the gate `population_gradient_sens_mixed`
    /// dispatches on — must follow `interaction`: FOCE is a different entry point
    /// (`subject_packed_gradient_foce`, the Sheiner–Beal marginal) from FOCEI
    /// (`subject_packed_gradient`, the Almquist Laplace marginal), and hard-coding either
    /// would hand a `method = foce` fit the gradient of the other objective.
    ///
    /// Asserted on the returned *values*, not on `is_some()`: both marginals serve the
    /// same subjects on this fixture, so an `is_some()` test passes under a hard-coded
    /// flag and would be a tautology. The non-degeneracy assert below pins that the two
    /// marginals really do disagree here, so this cannot quietly become one either.
    #[test]
    fn follows_the_interaction_flag() {
        let (model, analytic, _) = analytic_and_declining();
        let x = pack_params(&model.default_params);
        // A FOCE EBE, not η = 0: the FOCE gradient's EBE response is the frozen-variance
        // objective's (#1722), whose inner Hessian is only guaranteed SPD at its mode — at
        // η = 0 on this fixture it is not, and the FOCE entry point declines.
        let foce_stage = FitOptions {
            method: EstimationMethod::Foce,
            interaction: false,
            ..FitOptions::default()
        };
        let eta = crate::estimation::inner_optimizer::find_ebe_for_stage(
            &model,
            &analytic,
            &model.default_params,
            200,
            1e-10,
            None,
            None,
            0,
            &foce_stage,
        )
        .eta;
        let eta = eta.as_slice();
        let focei = crate::estimation::sens_outer_gradient::subject_packed_gradient(
            &model,
            &analytic,
            &model.default_params,
            &x,
            eta,
        )
        .expect("FOCEI entry point serves the in-scope subject");
        let foce = crate::estimation::sens_outer_gradient::subject_packed_gradient_foce(
            &model,
            &analytic,
            &model.default_params,
            &x,
            eta,
        )
        .expect("FOCE entry point serves the in-scope subject");
        assert!(
            focei
                .iter()
                .zip(&foce)
                .any(|(a, b)| (a - b).abs() > 1e-8 * a.abs().max(b.abs()).max(1.0)),
            "fixture precondition: the two marginals must disagree on this subject, or \
             this test cannot see which entry point was taken. focei = {focei:?}, \
             foce = {foce:?}"
        );
        assert_eq!(
            subject_analytic_outer_gradient(
                &model,
                &analytic,
                &crate::sens::ode_provider::adjoint::PackedPoint::new(&model.default_params, &x)
                    .expect("packed point"),
                eta,
                true
            ),
            Some(focei),
            "interaction = true must take the FOCEI entry point"
        );
        assert_eq!(
            subject_analytic_outer_gradient(
                &model,
                &analytic,
                &crate::sens::ode_provider::adjoint::PackedPoint::new(&model.default_params, &x)
                    .expect("packed point"),
                eta,
                false
            ),
            Some(foce),
            "interaction = false must take the FOCE entry point"
        );
    }

    // ── #1520: the FD-salvage guard ────────────────────────────────────────────────

    /// The warning's #1520 sentence is present exactly when a salvage was skipped, and
    /// carries the count. Both sides in one test so a counter that never increments
    /// (or a sentence that is always emitted) reddens it.
    #[test]
    fn warning_names_skipped_salvages_only_when_there_were_any() {
        let (_, analytic, declining) = analytic_and_declining();
        let pop = mk_pop(vec![analytic, declining]);
        let log = OuterFdDeclineLog::new(pop.subjects.len());
        log.record(1);
        let before = outer_fd_fallback_warning(&pop, &log).expect("a decline warns");
        assert!(
            !before.contains("skipped"),
            "no skipped salvage, no sentence about one; got: {before}"
        );
        log.record_skipped_salvage();
        log.record_skipped_salvage();
        assert_eq!(log.skipped_salvages(), 2);
        let after = outer_fd_fallback_warning(&pop, &log).expect("a decline warns");
        assert!(
            after.contains("2 of their salvage gradients were skipped"),
            "the sentence must carry the count; got: {after}"
        );
        assert!(
            after.starts_with(&before),
            "the #1520 sentence is appended, the original warning is unchanged"
        );
    }

    /// The predicate alone, with fixtures on both sides of **each** gate, and the straddle
    /// asserted on the constant so the fixture pair cannot drift onto one side. Mutations
    /// that must redden it: `>` → `>=` (the boundary rows), dropping the `n_obs`
    /// multiplier (the row whose excess sits between `τ` and `τ·n_obs`), dropping the
    /// `max(1)` floor (the zero-observation rows), dropping either gate (its "under" row).
    #[test]
    fn skip_fd_salvage_straddles_both_gates() {
        let tau = BLOWN_UP_EXCESS_PER_OBS;
        // The constant's value against the gap it was measured into (see its doc comment):
        // the largest ordinary per-observation excess seen at a rejected trial, and the
        // smallest blown-up one, over the bundled examples. Moving the line outside that
        // gap — the mutation the rest of this test cannot see, since it reads `tau` —
        // reddens this before any fit does.
        assert!(
            6.0 < tau && tau < 21.8,
            "BLOWN_UP_EXCESS_PER_OBS = {tau} must sit inside the measured gap (6.0, 21.8)"
        );
        // Subject 0: 4 observations; subject 1: 6. Population: 10 observations.
        let best = [30.0, 50.0];
        let n_obs = [4usize, 6];
        let n_total = 10usize;
        let best_ofv = 80.0;
        // A trial where the population is blown up by 2τ per observation and subject 0
        // by 2τ per observation of its own.
        let blown = [best[0] + 2.0 * tau * 4.0, best[1] + 2.0 * tau * 6.0];
        let ofv_blown = best_ofv + 2.0 * tau * n_total as f64;
        let trial = |ofv: f64, contribs: &[f64], incumbent: bool| -> bool {
            let t = OuterTrial {
                ofv,
                contribs,
                incumbent: incumbent.then_some((best_ofv, &best[..])),
                rejected_step: None,
            };
            skip_fd_salvage(&t, 0, n_obs[0], n_total)
        };
        assert!(trial(ofv_blown, &blown, true), "both gates over the line: fires");
        assert!(!trial(ofv_blown, &blown, false), "no incumbent: cannot fire");

        // Subject gate. Exactly on the line does not fire (strict `>`); just over does.
        let on_line = [best[0] + tau * 4.0, blown[1]];
        let just_over = [best[0] + tau * 4.0 + 1e-9, blown[1]];
        assert!(!trial(ofv_blown, &on_line, true), "subject excess == τ·n_obs: no");
        assert!(trial(ofv_blown, &just_over, true), "subject excess > τ·n_obs: yes");
        // Between τ and τ·n_obs: an excess that would fire without the per-observation
        // normalisation must not.
        let unnormalised = [best[0] + 2.0 * tau, blown[1]];
        assert!(2.0 * tau < tau * n_obs[0] as f64, "fixture: sits below τ·n_obs");
        assert!(!trial(ofv_blown, &unnormalised, true), "τ < excess < τ·n_obs: no");

        // Population gate. Subject blown up, population exactly on / just over the line.
        let ofv_on = best_ofv + tau * n_total as f64;
        assert!(!trial(ofv_on, &blown, true), "population excess == τ·N: no");
        assert!(trial(ofv_on + 1e-9, &blown, true), "population excess > τ·N: yes");
        // A subject blown up at a point *better* than the incumbent — the accepted-point
        // cell — never fires, whatever the subject did.
        assert!(!trial(best_ofv - 1.0, &blown, true), "improving point: no");

        // Zero observations: judged on the whole excess (floor of one).
        let t = OuterTrial {
            ofv: ofv_blown,
            contribs: &[best[0] + tau + 1e-9, blown[1]],
            incumbent: Some((best_ofv, &best[..])),
            rejected_step: None,
        };
        assert!(skip_fd_salvage(&t, 0, 0, n_total), "n_obs = 0: excess > τ fires");
        let t = OuterTrial {
            ofv: ofv_blown,
            contribs: &[best[0] + tau - 1e-9, blown[1]],
            incumbent: Some((best_ofv, &best[..])),
            rejected_step: None,
        };
        assert!(!skip_fd_salvage(&t, 0, 0, n_total), "n_obs = 0: excess < τ does not");

        // Non-finite inputs never fire, and a mismatched incumbent disarms the guard.
        let nan_c = [f64::NAN, blown[1]];
        assert!(!trial(ofv_blown, &nan_c, true), "NaN contribution: no");
        assert!(!trial(f64::NAN, &blown, true), "NaN objective: no");
        let t = OuterTrial {
            ofv: ofv_blown,
            contribs: &blown,
            incumbent: Some((best_ofv, &best[..1])),
            rejected_step: None,
        };
        assert!(!skip_fd_salvage(&t, 0, n_obs[0], n_total), "length mismatch: no");
    }

    /// Per-subject `2·nllᵢ` and the inner solution at packed `x`, the way the optimizer
    /// closures produce them.
    fn solve_at(
        model: &CompiledModel, pop: &Population, template: &ModelParameters, x: &[f64],
        opts: &FitOptions,
    ) -> (Vec<DVector<f64>>, Vec<DMatrix<f64>>, Vec<f64>) {
        let params = unpack_params(x, template);
        let mu_k = compute_mu_k(model, &params.theta, opts.mu_referencing);
        let (ehs, hms, _, kappas) = run_inner_loop_warm(
            model,
            pop,
            &params,
            opts.inner_maxiter,
            opts.inner_tol,
            None,
            Some(&mu_k),
            0,
            0,
        );
        let contribs: Vec<f64> = pop
            .subjects
            .iter()
            .enumerate()
            .map(|(i, s)| {
                2.0 * subject_nll(model, s, &params, &ehs[i], &hms[i], &kappas[i], opts.interaction)
            })
            .collect();
        (ehs, hms, contribs)
    }

    /// The assembly-level straddle, on the fixture's real declining subject: at an ordinary
    /// point the guard leaves the assembly bit-identical to the unguarded one and the
    /// salvage runs; at a blown-up rejected point that subject contributes nothing —
    /// asserted as bit-equality with the analytic subject's term alone, and as inequality
    /// with the salvaged assembly, so the two arms are provably distinguishable on this
    /// fixture. Then each gate's own cell: the same blown-up subject at a point claimed
    /// *better* than the incumbent (population gate) and a mildly-worse subject at the
    /// blown-up point (subject gate) both keep the salvage. Deleting either gate leaves the
    /// other cell green and reddens its own.
    #[test]
    fn guard_drops_the_subject_only_at_a_blown_up_rejected_point() {
        let (model, analytic, declining) = analytic_and_declining();
        let pop = mk_pop(vec![analytic, declining]);
        let template = &model.default_params;
        let PackedStart { packed: x_inc, bounds, .. } = pack_with_bounds(template);
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        // The incumbent: the model's own starting point.
        let (ehs_inc, hms_inc, c_inc) = solve_at(&model, &pop, template, &x_inc, &opts);
        let ofv_inc: f64 = c_inc.iter().sum();
        // The blown-up trial: the proportional residual variance at 1/2500 of its value
        // (a 50× smaller SD), so every standardised residual is 50× larger. A θ move
        // alone does not do it — the inner loop absorbs a five-fold TVV change into
        // `ETA_V` at 1.6 units per observation, measured — but no EBE can absorb σ.
        let mut bad = template.clone();
        bad.sigma.values[0] /= 2500.0;
        let x_bad = pack_params(&bad);
        let (ehs_bad, hms_bad, c_bad) = solve_at(&model, &pop, template, &x_bad, &opts);
        let ofv_bad: f64 = c_bad.iter().sum();
        let n_obs_1 = pop.subjects[1].observations.len();
        let n_total = population_n_obs(&pop);
        let tau = BLOWN_UP_EXCESS_PER_OBS;

        // Fixture preconditions, asserted: the straddle on both gates with stated
        // margin, and the same subject declining at both points (the provider's decline
        // is a property of the records, not of θ) while the other stays analytic.
        let subj_excess_per_obs = (c_bad[1] - c_inc[1]) / n_obs_1 as f64;
        let pop_excess_per_obs = (ofv_bad - ofv_inc) / n_total as f64;
        assert!(
            subj_excess_per_obs > 10.0 * tau,
            "the trial must blow the declining subject up by well over τ per observation; \
             got {subj_excess_per_obs:.3e} against τ = {tau}"
        );
        assert!(
            pop_excess_per_obs > 10.0 * tau,
            "the trial must blow the population up by well over τ per observation; got \
             {pop_excess_per_obs:.3e}"
        );
        for (x, ehs) in [(&x_inc, &ehs_inc), (&x_bad, &ehs_bad)] {
            assert!(
                subject_analytic_outer_gradient(
                    &model,
                    &pop.subjects[0],
                    &crate::sens::ode_provider::adjoint::PackedPoint::new(template, x)
                        .expect("packed point"),
                    ehs[0].as_slice(),
                    true
                )
                .is_some(),
                "the analytic subject must be served at both points"
            );
            assert!(
                subject_analytic_outer_gradient(
                    &model,
                    &pop.subjects[1],
                    &crate::sens::ode_provider::adjoint::PackedPoint::new(template, x)
                        .expect("packed point"),
                    ehs[1].as_slice(),
                    true
                )
                .is_none(),
                "the infusion subject must decline at both points"
            );
        }

        let assemble = |x: &[f64], (ehs, hms): (&[DVector<f64>], &[DMatrix<f64>]), trial| {
            let log = OuterFdDeclineLog::new(pop.subjects.len());
            let g = population_gradient_sens_mixed(
                x, template, &model, &pop, ehs, hms, &bounds, &opts, trial, &log,
            );
            (g, log)
        };
        let at_inc = (ehs_inc.as_slice(), hms_inc.as_slice());
        let at_bad = (ehs_bad.as_slice(), hms_bad.as_slice());

        // 1. Ordinary point (the incumbent itself): bit-identical to the unguarded
        //    assembly, salvage run, nothing skipped.
        let (g_plain, log_plain) = assemble(&x_inc, at_inc, OuterTrial::unknown());
        let (g_same, log_same) = assemble(
            &x_inc,
            at_inc,
            OuterTrial {
                ofv: ofv_inc,
                contribs: &c_inc,
                incumbent: Some((ofv_inc, &c_inc)),
                rejected_step: None,
            },
        );
        assert_eq!(bits(&g_plain), bits(&g_same), "an ordinary point is untouched");
        assert_eq!(log_plain.declined_indices(), vec![1]);
        assert_eq!(log_same.declined_indices(), vec![1]);
        assert_eq!(log_plain.skipped_salvages(), 0);
        assert_eq!(log_same.skipped_salvages(), 0);

        // 2. Blown-up rejected point: the declining subject contributes nothing.
        let blown = OuterTrial {
            ofv: ofv_bad,
            contribs: &c_bad,
            incumbent: Some((ofv_inc, &c_inc)),
            rejected_step: None,
        };
        let (g_unguarded, _) = assemble(&x_bad, at_bad, OuterTrial::unknown());
        let (g_guarded, log_guarded) = assemble(&x_bad, at_bad, blown);
        assert_eq!(log_guarded.declined_indices(), vec![1], "still a decline");
        assert_eq!(log_guarded.skipped_salvages(), 1, "exactly one salvage skipped");
        // The dropped subject is recorded as a guard-dropped contribution (its worst kind is
        // still structural, the worse of the two, so the sentence is the structural one), and
        // not as repelled: the guard's drop is not a sentinel objective.
        assert!(
            log_guarded.guarded[1].load(Ordering::Relaxed),
            "the guard's drop is recorded as guarded"
        );
        assert!(!log_guarded.repelled[1].load(Ordering::Relaxed), "and not as repelled");
        assert!(!log_plain.guarded[1].load(Ordering::Relaxed), "and only the guard's");
        let g0 = subject_analytic_outer_gradient(
            &model,
            &pop.subjects[0],
            &crate::sens::ode_provider::adjoint::PackedPoint::new(template, &x_bad)
                .expect("packed point"),
            ehs_bad[0].as_slice(),
            true,
        )
        .expect("served");
        // The assembly's exact summation order: 0 + 2·g₀ + 2·0, then fixed coordinates
        // zeroed — replicated so the comparison is bit-exact rather than tolerance-based.
        let fixed = packed_fixed_mask(template);
        let expected: Vec<f64> = (0..x_bad.len())
            .map(|k| {
                if fixed[k] {
                    0.0
                } else {
                    let mut acc = 0.0f64;
                    acc += 2.0 * g0[k];
                    acc += 2.0 * 0.0;
                    acc
                }
            })
            .collect();
        assert_eq!(
            bits(&g_guarded),
            bits(&expected),
            "the guarded assembly is the analytic subject's term alone"
        );
        assert_ne!(
            bits(&g_guarded),
            bits(&g_unguarded),
            "fixture: the salvaged subject's gradient is non-zero here, or this test \
             could not tell the arms apart"
        );

        // 3. Population gate: the same blown-up subject at a point claimed better than
        //    the incumbent keeps the salvage.
        let improving = OuterTrial {
            ofv: ofv_inc - 1.0,
            contribs: &c_bad,
            incumbent: Some((ofv_inc, &c_inc)),
            rejected_step: None,
        };
        let (g_improving, log_improving) = assemble(&x_bad, at_bad, improving);
        assert_eq!(log_improving.skipped_salvages(), 0, "population gate holds");
        assert_eq!(bits(&g_improving), bits(&g_unguarded));

        // 4. Subject gate: a subject only mildly worse (half the line) at the blown-up
        //    point keeps the salvage.
        let mut c_mild = c_bad.clone();
        c_mild[1] = c_inc[1] + 0.5 * tau * n_obs_1 as f64;
        let mild = OuterTrial {
            ofv: ofv_bad,
            contribs: &c_mild,
            incumbent: Some((ofv_inc, &c_inc)),
            rejected_step: None,
        };
        let (g_mild, log_mild) = assemble(&x_bad, at_bad, mild);
        assert_eq!(log_mild.skipped_salvages(), 0, "subject gate holds");
        assert_eq!(bits(&g_mild), bits(&g_unguarded));
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    // ── #1520 review: the per-optimizer reference ──────────────────────────────────

    /// One scripted NLopt SLSQP evaluation sequence, exactly as `slsqp.c` drives ferx's
    /// objective closure with bounds only, including the review's case — the eleventh
    /// line-search trial accepted **without** sufficient decrease (`L200`: `line > 10`,
    /// then `L240` requests `mode = −1` at that point). What the bookkeeping must return:
    ///
    /// | evaluation | `mode` | gradient | fresh | reference |
    /// |---|---|---|---|---|
    /// | `x0` | 0 → 1, then −1 at the same `x0` | yes, twice | yes / no | `None` (nothing yet) / `None` (not fresh) |
    /// | first trial `x1`, blown up, rejected | −2 | yes | yes | **`x0`**, the iterate |
    /// | trials `x2 … x11`, all rejected on `h1 <= h3/10` | 1 | no | — | `None` (no gradient) |
    /// | `x11` again, accepted on `line > 10`, worse than `x0` | −1 | yes | **no** | **`None`** — the review's hole, closed |
    /// | next line search's first trial `x12` | −2 | yes | yes | **`x11`**, the new iterate — not `x0`, which is the *best evaluation* |
    ///
    /// The last row is the one a "best evaluation" reference gets wrong, and the fourth
    /// is the one a reference that ignores freshness gets wrong; each is asserted
    /// against the value the other policy would have produced, so either mutation
    /// reddens this on its own row.
    #[test]
    fn slsqp_reference_is_the_iterate_and_only_at_a_fresh_first_trial() {
        let mut st = SalvageGuardState::new(SalvageGuardPolicy::LastGradientPointIfFresh);
        let x0 = [1.0, 2.0];
        let c0 = vec![40.0, 60.0];
        // mode 0 → 1: first evaluation, gradient formed (`want_grad` starts at 1).
        assert!(st.reference(&x0).is_none(), "nothing seen yet");
        st.observe(&x0, 100.0, c0.clone(), true, true);
        // mode −1 at the same x0: SLSQP re-requests f and g at the start point.
        assert!(st.reference(&x0).is_none(), "same xs as the previous evaluation");
        st.observe(&x0, 100.0, c0.clone(), true, false);
        // mode −2: first trial, blown up, rejected. Reference must be the iterate x0.
        let x1 = [1.5, 2.5];
        let r = st.reference(&x1).expect("fresh first trial gets a reference");
        assert_eq!(r.0, 100.0);
        assert_eq!(r.1, &c0[..]);
        st.observe(&x1, 1.0e5, vec![5.0e4, 5.0e4], true, false);
        // mode 1 ×10: objective-only backtracking trials — no gradient is formed, so the
        // closure never asks for a reference there; they are only recorded.
        let mut x = x1;
        for k in 2..=11 {
            x = [1.0 + 0.5 / k as f64, 2.0 + 0.5 / k as f64];
            st.observe(&x, 100.0 + 30.0 / k as f64, vec![55.0, 45.0], false, false);
        }
        let x11 = x;
        // mode −1 at x11: accepted on `line > 10` although worse than x0 (102.7 > 100),
        // and also worse than the best evaluation. The gradient here feeds SLSQP's BFGS
        // update — the guard must be off. A reference ignoring freshness would return
        // x0's (100.0), and the population gate would then be live at an accepted point.
        assert!(
            st.reference(&x11).is_none(),
            "a gradient request at the previous evaluation's xs is the accepted iterate"
        );
        st.observe(&x11, 100.0 + 30.0 / 11.0, vec![55.0, 45.0], true, false);
        // mode −2 of the next line search: fresh, so a reference — and it must be x11,
        // the iterate SLSQP's merit test compares against, not x0, the best evaluation.
        let x12 = [3.0, 3.0];
        let r = st.reference(&x12).expect("fresh first trial");
        assert_eq!(r.0, 100.0 + 30.0 / 11.0, "the last gradient point, i.e. the iterate");
        assert_ne!(r.0, 100.0, "not the best evaluation");
        assert_eq!(r.1, &[55.0, 45.0][..]);
    }

    /// The other two policies on the same kind of sequence: MMA measures against the best
    /// evaluation whether or not the point is fresh (its acceptance test is `fcur < minf`),
    /// and L-BFGS never gets a reference. Both asserted on the row where they differ from
    /// the SLSQP policy, so a `for_optimizer` mutation that swaps policies dies here.
    #[test]
    fn mma_measures_against_the_best_evaluation_and_lbfgs_never_fires() {
        let mut mma = SalvageGuardState::new(SalvageGuardPolicy::BestEvaluation);
        let mut lbfgs = SalvageGuardState::new(SalvageGuardPolicy::Off);
        let x0 = [1.0];
        for st in [&mut mma, &mut lbfgs] {
            st.observe(&x0, 100.0, vec![100.0], true, true);
            st.observe(&[1.5], 500.0, vec![500.0], true, false); // rejected, worse
            st.observe(&[1.2], 90.0, vec![90.0], true, true); // accepted, new best
            st.observe(&[1.4], 95.0, vec![95.0], true, false); // rejected but better than x0
        }
        // MMA: the best evaluation (90), at a fresh point and at a repeated one alike.
        let r = mma.reference(&[1.9]).expect("MMA always has a reference once seen");
        assert_eq!(r.0, 90.0, "best evaluation, not the last gradient point (95)");
        let r = mma.reference(&[1.4]).expect("freshness is irrelevant to MMA");
        assert_eq!(r.0, 90.0);
        // L-BFGS: nothing, ever.
        assert!(lbfgs.reference(&[1.9]).is_none());
        assert!(lbfgs.reference(&[1.4]).is_none());
    }

    /// A guard-rejected evaluation (EBE guard, non-finite objective) forms no gradient
    /// and is not adopted: it must neither become the last gradient point nor the best,
    /// but it *is* the previous evaluation for the freshness test.
    #[test]
    fn a_guarded_evaluation_advances_freshness_only() {
        let mut st = SalvageGuardState::new(SalvageGuardPolicy::LastGradientPointIfFresh);
        st.observe(&[1.0], 100.0, vec![100.0], true, true);
        st.observe(&[2.0], 1e12, Vec::new(), false, false); // guarded: sentinel, no gradient
        let r = st.reference(&[3.0]).expect("fresh");
        assert_eq!(r.0, 100.0, "the sentinel evaluation is not a gradient point");
        assert!(st.reference(&[2.0]).is_none(), "but it was an evaluation, so its xs is not fresh");
    }

    /// L-BFGS alone, and only after the start of a run. Mutations: the algorithm not asked; the
    /// start not asked; `begin_run` left out.
    #[test]
    fn lbfgs_reads_no_gradient_at_a_step_without_an_objective() {
        for (policy, applies) in [
            (SalvageGuardPolicy::Off, true),
            (SalvageGuardPolicy::LastGradientPointIfFresh, false),
            (SalvageGuardPolicy::BestEvaluation, false),
        ] {
            let mut st = SalvageGuardState::new(policy);
            assert!(!st.undefined_step(2e20), "the start");
            st.observe(&[1.0], 100.0, vec![100.0], true, true);
            assert!(st.undefined_step(2e20) == applies && !st.undefined_step(1e19), "{policy:?}");
            st.begin_run();
            assert!(!st.undefined_step(2e20), "the start of a leg");
        }
    }

    /// A trial above the run's start is rejected by L-BFGS whatever its iterate, and only then is
    /// the gradient's slope all that is read. The step is measured from the run's lowest point,
    /// and a new run knows nothing of the last. Mutations: the lowest objective as the bound; the
    /// start as the origin; `begin_run` left out; the algorithm not asked.
    #[test]
    fn lbfgs_rejects_a_trial_above_the_start_of_its_run() {
        let mut st = SalvageGuardState::new(SalvageGuardPolicy::Off);
        assert!(st.rejected_step(&[1.0, 1.0], 2e20).is_none(), "the start");
        st.observe(&[1.0, 1.0], 100.0, vec![100.0], true, true);
        st.observe(&[2.0, 1.0], 60.0, vec![60.0], true, true);
        assert_eq!(st.rejected_step(&[5.0, 0.0], 101.0), Some(vec![3.0, -1.0]));
        assert_eq!(st.rejected_step(&[5.0, 0.0], 99.0), None, "above the iterate only");
        assert_eq!(st.rejected_step(&[5.0, 0.0], f64::NAN), None);
        st.begin_run();
        assert!(st.rejected_step(&[5.0, 0.0], 1e9).is_none());
        st.observe(&[2.0, 1.0], 60.0, vec![60.0], true, false);
        assert_eq!(st.rejected_step(&[5.0, 0.0], 99.0), Some(vec![3.0, -1.0]));
        for policy in
            [SalvageGuardPolicy::LastGradientPointIfFresh, SalvageGuardPolicy::BestEvaluation]
        {
            let mut st = SalvageGuardState::new(policy);
            st.observe(&[1.0, 1.0], 100.0, vec![100.0], true, true);
            assert_eq!(st.rejected_step(&[5.0, 0.0], 101.0), None, "{policy:?}");
        }
    }

    /// [`slope_along`]: the slope of the whole gradient along the step for two evaluations, one
    /// side where the other is missing, nothing where both are. Mutations: `/ dd` left out; a
    /// failed side taken as a value; the step of the largest coordinate rather than the smallest.
    #[test]
    fn a_slope_along_the_step_is_the_gradients() {
        let f = |x: &[f64]| x[0].powi(3) + 2.0 * x[0] * x[1] - (0.3 * x[2]).sin();
        let (x, d) = ([1.2f64, -0.7, 30.0], [0.5f64, 0.0, -4.0]);
        let grad = [3.0 * x[0] * x[0] + 2.0 * x[1], 2.0 * x[0], -0.3 * (0.3 * x[2]).cos()];
        let dot = |a: &[f64]| a.iter().zip(&d).map(|(a, d)| a * d).sum::<f64>();
        let wide = PackedBounds { lower: vec![-99.0; 3], upper: vec![99.0; 3] };
        let floor = [1.0; 3];
        let n = std::cell::Cell::new(0);
        let counted = |v: &[f64]| {
            n.set(n.get() + 1);
            for k in 0..3 {
                assert!((v[k] - x[k]).abs() <= 1.0001e-4 * (1.0 + x[k].abs()), "{v:?}");
            }
            f(v)
        };
        let g = slope_along(&x, &d, &floor, &wide, counted);
        assert_eq!((n.get(), g[1]), (2, 0.0));
        // Measured: 2.0e-7 two-sided, 1.4e-3 one-sided.
        let gap = |g: &[f64]| (dot(g) / dot(&grad) - 1.0).abs();
        assert!(gap(&g) < 2e-6, "{:e}", gap(&g));
        for sign in [1.0, -1.0] {
            let half = |v: &[f64]| if sign * (v[0] - x[0]) > 0.0 { 1e20 } else { f(v) };
            let g = slope_along(&x, &d, &floor, &wide, half);
            eprintln!("MEASURE one-sided {:e}", gap(&g));
            assert!(gap(&g) < 1e-2, "{sign}: {:e}", gap(&g));
        }
        let tight = PackedBounds { lower: vec![-99.0; 3], upper: vec![x[0], 99.0, 99.0] };
        let inside = |v: &[f64]| {
            assert!(v[0] <= x[0]);
            f(v)
        };
        assert!(gap(&slope_along(&x, &d, &floor, &tight, inside)) < 1e-2);
        assert_eq!(slope_along(&x, &d, &floor, &wide, |_| f64::NAN), [0.0; 3]);
        assert_eq!(slope_along(&x, &[0.0; 3], &floor, &wide, f), [0.0; 3]);
    }

    /// A subject declined at a trial that is rejected is re-solved twice, not `2·n_free` times,
    /// for the slope its whole reconverged gradient has along the step. Mutation: the step not
    /// passed on.
    #[test]
    fn a_declined_subject_at_a_rejected_trial_gives_the_slope() {
        let (model, _, declining) = analytic_and_declining();
        let params = &model.default_params;
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(params);
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let eta = DVector::from_element(model.n_eta, 0.1);
        let d: Vec<f64> = (0..x.len()).map(|k| 0.3 - 0.2 * k as f64).collect();
        let run = |step: Option<&[f64]>| {
            let log = OuterFdDeclineLog::new(1);
            log.record(0);
            crate::estimation::inner_optimizer::record_inner_solves(|| {
                declined_salvage(
                    true, 0, &x, params, &model, &declining, &eta, &bounds, &opts, &log, step,
                )
                .0
            })
            .0
        };
        let (whole, slope) = (run(None), run(Some(&d)));
        let dot = |g: &[f64]| g.iter().zip(&d).map(|(g, d)| g * d).sum::<f64>();
        let gap = (dot(&slope) / dot(&whole) - 1.0).abs();
        eprintln!("MEASURE slope {} of {}, gap {gap:.2e}", dot(&slope), dot(&whole));
        assert!(gap < 1e-4, "{gap:e}");
        let along = slope[0] / d[0];
        assert!(slope.iter().zip(&d).all(|(g, d)| (g - along * d).abs() <= 1e-12 * along.abs()));
        assert_ne!(whole, slope);
    }

    /// The same under IOV, through the assembly: a population of one declined subject has its
    /// slope for a gradient. Mutation: the step not passed on by the IOV assembly.
    #[test]
    fn a_declined_iov_subject_at_a_rejected_trial_gives_the_slope() {
        let prep = crate::prepare_run("examples/warfarin_iov.ferx", Some("data/warfarin_iov.csv"))
            .expect("prepare");
        let (model, p) = (&prep.parsed.model, &prep.init_params);
        // Its own subject: the seam is process-wide and goes by content.
        let mut subject = prep.population.subjects[0].clone();
        subject.doses[0].amt *= 1.01;
        let pop = mk_pop(vec![subject]);
        crate::parser::model_parser::rhs_regcode::kernel_jit::fail_plans_of(&pop.subjects[0]);
        let PackedStart { packed: x, bounds, .. } = pack_with_bounds(p);
        let stage = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        let ebe = crate::estimation::inner_optimizer::find_ebe_for_stage(
            model,
            &pop.subjects[0],
            &unpack_params(&x, p),
            500,
            1e-10,
            None,
            None,
            0,
            &stage,
        );
        let d: Vec<f64> = (0..x.len()).map(|k| 0.3 - 0.07 * k as f64).collect();
        let run = |rejected_step: Option<&[f64]>| {
            let trial = OuterTrial { rejected_step, ..OuterTrial::unknown() };
            let log = OuterFdDeclineLog::new(1);
            let g = population_gradient_sens_iov_mixed(
                &x,
                p,
                model,
                &pop,
                std::slice::from_ref(&ebe.eta),
                std::slice::from_ref(&ebe.kappas),
                &bounds,
                &stage,
                trial,
                &log,
            );
            g.iter().zip(&d).map(|(g, d)| g * d).sum::<f64>()
        };
        let before = SLOPE_SALVAGES.load(Ordering::Relaxed);
        let whole = run(None);
        let slope = run(Some(&d));
        assert!(SLOPE_SALVAGES.load(Ordering::Relaxed) > before);
        let gap = (slope / whole - 1.0).abs();
        eprintln!("MEASURE iov slope {slope} of {whole}, gap {gap:.2e}");
        assert!(gap < 1e-3, "{gap:e}");
    }

    /// `for_optimizer` maps each outer optimizer to the policy its acceptance test
    /// justifies; everything not listed is `Off`.
    #[test]
    fn policy_per_optimizer() {
        use SalvageGuardPolicy::*;
        assert_eq!(SalvageGuardPolicy::for_optimizer(Optimizer::Slsqp), LastGradientPointIfFresh);
        assert_eq!(SalvageGuardPolicy::for_optimizer(Optimizer::Mma), BestEvaluation);
        for o in [
            Optimizer::NloptLbfgs,
            Optimizer::Bobyqa,
            Optimizer::Auto,
            Optimizer::Bfgs,
            Optimizer::Lbfgs,
            Optimizer::TrustRegion,
        ] {
            assert_eq!(SalvageGuardPolicy::for_optimizer(o), Off, "{o:?}");
        }
    }

    /// #2776: once the fit is cancelled, the reconverged FD gradients' probes are missing,
    /// not solved. Their re-solves do not poll the flag, so before this the #2406 gate grew a
    /// floored step through every one of them. On fixture A (`BETA` declared at `1e-4`, so
    /// the gate runs), each of the three gradients returns the live gradient with no flag,
    /// solves nothing (an all-zero gradient) with the flag already set, and, with the cancel
    /// landing between coordinates (`trip_after(6)`, coordinate 3), keeps the coordinates it
    /// finished bit for bit and zeroes the rest: none is made up from one live probe and one
    /// missing one.
    ///
    /// A cancel landing *inside* a floored coordinate's gate growth does not zero it
    /// (#2776 review r1 §2): the gate runs on with every probe missing and returns what it
    /// had, the last τ/100 difference or else the first floor's τ one — a difference of two
    /// live probes, at a floor the gate had not accepted yet (measured: cuts 14–31 land in
    /// `BETA`'s growth, `g[6]` = 2.81717 at 14 against the live 2.83145). The ungated
    /// fallback can likewise return a one-sided difference against a centre cached before
    /// the cancel. Either way the gradient is discarded: `fit()` returns `Err` on a cancel,
    /// and the covariance step takes no reading on one (the test below). `trip_after(14)`
    /// pins that shape: every coordinate before `BETA` kept, every one after it 0, and
    /// `BETA` itself finite, non-zero, and not the live value.
    #[test]
    fn a_cancelled_fd_gradient_solves_no_probe() {
        let (model, pop) = two_cpt_cov_beta(1e-4, 0.68 - 1e-4);
        let params = &model.default_params;
        let x = pack_params(params);
        let bounds = compute_bounds(params);
        let live = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            ..FitOptions::default()
        };
        // A fresh flag per gradient: `trip_after(0)` is cancelled from the first poll, and
        // `trip_after(6)` after six probes.
        let with = |flag: Option<fn() -> crate::cancel::CancelFlag>| FitOptions {
            cancel: flag.map(|f| f()),
            ..live.clone()
        };
        crate::pool::with_fit_scope(&live, || {
            let mu = compute_mu_k(&model, &params.theta, live.mu_referencing);
            let (ehs, _, _, kappas) =
                run_inner_loop_warm(&model, &pop, params, 500, 1e-8, None, Some(&mu), 0, 0);
            let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(&model, &pop, &live);
            let priors = build_prior_set(&model, params);
            let grads = |flag: Option<fn() -> crate::cancel::CancelFlag>| {
                [
                    reconverged_fd_gradient(
                        &x,
                        params,
                        &model,
                        &pop,
                        &ehs,
                        &kappas,
                        &bounds,
                        &with(flag),
                    ),
                    reporting_fd_gradient(
                        &x,
                        params,
                        &model,
                        &pop,
                        &ehs,
                        &kappas,
                        &bounds,
                        &with(flag),
                        &nn_reg,
                        &priors,
                    ),
                    subject_reconverged_fd_gradient(
                        &x,
                        params,
                        &model,
                        &pop.subjects[0],
                        &ehs[0],
                        &bounds,
                        &with(flag),
                    ),
                ]
            };
            let names = ["population", "reporting", "per-subject"];
            let (lives, cuts, parts, gated) = (
                grads(None),
                grads(Some(|| crate::cancel::CancelFlag::trip_after(0))),
                grads(Some(|| crate::cancel::CancelFlag::trip_after(6))),
                grads(Some(|| crate::cancel::CancelFlag::trip_after(14))),
            );
            const BETA: usize = 6;
            for (k, name) in names.iter().enumerate() {
                let (g, c, p, q) = (&lives[k], &cuts[k], &parts[k], &gated[k]);
                // The cut inside `BETA`'s gate: what the gate had, never a missing probe.
                assert!(
                    q[..BETA].iter().zip(&g[..BETA]).all(|(a, b)| a.to_bits() == b.to_bits())
                        && q[BETA + 1..].iter().all(|v| *v == 0.0),
                    "{name}: a cut inside BETA's gate touched another coordinate: {q:?} vs {g:?}"
                );
                assert!(
                    q[BETA].is_finite() && q[BETA] != 0.0 && q[BETA] != g[BETA],
                    "fixture: the cut lands inside {name}'s BETA growth: {} vs live {}",
                    q[BETA],
                    g[BETA]
                );
                assert!(g.iter().any(|v| *v != 0.0), "fixture: {name} gradient is live");
                assert!(c.iter().all(|v| *v == 0.0), "{name}: a probe ran after the cancel: {c:?}");
                let kept = |a: &f64, b: &f64| a.to_bits() == b.to_bits();
                assert!(
                    p.iter().zip(g).all(|(a, b)| kept(a, b) || *a == 0.0),
                    "{name}: a value made up after the cancel: {p:?} vs {g:?}"
                );
                assert!(
                    p.iter().zip(g).any(|(a, b)| *b != 0.0 && kept(a, b))
                        && p.iter().zip(g).any(|(a, b)| *b != 0.0 && *a == 0.0),
                    "fixture: the cancel lands partway through {name}: {p:?} vs {g:?}"
                );
            }
        })
        .expect("the fit scope runs");
    }

    /// #2776 review r1 §1: a cancel that lands *inside* the covariance step's stationarity
    /// gradient takes no reading. Standalone `run_covariance` returns its result under a
    /// cancel (only `fit()` turns one into an `Err`), and the reconverged-FD reporting
    /// gradient now comes back part-zero once the flag trips, so a reading taken on it would
    /// be a made-up Newton decrement. Fixture A at its FOCEI estimate, the reporting gradient
    /// forced onto the FD arm (`reconverge_gradient_interval = 1`). The run's total poll count
    /// is measured first; the cuts land in its last `2·n_free` polls, which the gradient's
    /// `≥ 2·n_free` probes cover, after the matrix (asserted: the SEs are still there).
    #[test]
    fn a_cancel_inside_the_stationarity_gradient_takes_no_reading() {
        let beta_hat = 0.6797630658491339;
        let delta = 1e-4;
        let (m, p) = two_cpt_cov_beta(delta, beta_hat - delta);
        let mut est = m.default_params.clone();
        est.theta = vec![
            5.2731892416136725,
            44.80341226071577,
            9.584412470148976,
            92.16535593441313,
            1.4074112031924877,
            0.010000000000000005,
            delta,
        ];
        est.omega = crate::types::OmegaMatrix::from_matrix(
            DMatrix::from_diagonal(&DVector::from_vec(vec![
                0.04468165236754428,
                0.12184225657519575,
                0.05501817239402348,
                0.060478622240645215,
                0.1913558297443002,
            ])),
            est.omega.eta_names.clone(),
            true,
        );
        est.sigma.values = vec![0.0160462218419714];
        let base = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            covariance_method: crate::types::CovarianceMethod::Hessian,
            covariance_method_set: true,
            reconverge_gradient_interval: 1,
            ..FitOptions::default()
        };
        let fit = crate::fit(
            &m,
            &p,
            &est,
            &FitOptions { outer_maxiter: 0, run_covariance_step: false, ..base.clone() },
        )
        .expect("fixture: the evaluation fit runs");
        let cov = |polls: usize| {
            let flag = crate::cancel::CancelFlag::trip_after(polls);
            let opts = FitOptions { cancel: Some(flag.clone()), ..base.clone() };
            let r = crate::run_covariance(&fit, Some(&m), Some(&p), &opts)
                .expect("run_covariance returns under a cancel");
            (r, polls - flag.polls_left().expect("a countdown flag"))
        };
        let (live, used) = cov(1 << 40);
        let decrement = live.newton_decrement.expect("fixture: the live step takes a reading");
        let n_free = pack_params(&est).len();
        eprintln!("MEASURE #2776 stationarity: {used} polls, decrement {decrement:e}");
        for back in [3, 9] {
            assert!(back < 2 * n_free, "fixture: cut {back} back lands in the gradient");
            let (cut, _) = cov(used - back);
            assert!(cut.se_theta.is_some(), "fixture: cut {back} back lands after the matrix");
            assert_eq!(
                cut.newton_decrement, None,
                "cut {back} polls from the end: a reading taken on a part-cancelled gradient \
                 (live decrement {decrement:e})"
            );
        }
    }

    // ── #1081: a `correlation` line's ρ is a direct-θ channel into `R` ─────────────
}

// ── #1934: the BHHH Newton decrement and the latch-time veto ───────────────────────

/// `bhhh_newton_decrement` with no penalty, everything free and no bound in reach.
fn decrement_free(per_subject: &[Vec<f64>]) -> Option<f64> {
    let n = per_subject[0].len();
    bhhh_newton_decrement(
        per_subject,
        &vec![0.0; n],
        &DMatrix::zeros(n, n),
        &vec![0.0; n],
        &PackedBounds { lower: vec![-10.0; n], upper: vec![10.0; n] },
        &vec![false; n],
    )
}

/// The decrement is `sᵀS⁻¹s` with `s = Σgᵢ`, `S = Σgᵢgᵢᵀ` — on one coordinate,
/// `(Σg)²/Σg²` — and a penalty enters halved on both sides, since its gradient and
/// Hessian are in OFV units and `s`, `S` in nll units. Hand-computed values, so a
/// dropped `0.5`, a dropped penalty term or a `2×` on `s` each move the number.
#[test]
fn bhhh_newton_decrement_matches_its_closed_form() {
    let g = vec![vec![1.0], vec![2.0], vec![-0.5]];
    let plain = decrement_free(&g).unwrap();
    assert!((plain - 6.25 / 5.25).abs() < 1e-12, "got {plain}");

    // Penalty gradient 2 and Hessian 4 (OFV units): s = 2.5 + 1, curvature = 5.25 + 2.
    let with_penalty = bhhh_newton_decrement(
        &g,
        &[2.0],
        &DMatrix::from_element(1, 1, 4.0),
        &[0.0],
        &PackedBounds { lower: vec![-10.0], upper: vec![10.0] },
        &[false],
    )
    .unwrap();
    assert!((with_penalty - 12.25 / 7.25).abs() < 1e-12, "got {with_penalty}");
}

/// Scale-free: rescaling a coordinate by `c` divides every subject's gradient component
/// by `c`, and the decrement does not move. A raw gradient norm moves by `1/c`.
#[test]
fn bhhh_newton_decrement_is_invariant_to_rescaling() {
    let g = vec![vec![0.3, -1.2], vec![0.8, 0.4], vec![-0.1, 0.9], vec![0.5, 0.2]];
    let base = decrement_free(&g).unwrap();
    for c in [1e-3, 0.5, 40.0] {
        let scaled: Vec<Vec<f64>> = g.iter().map(|gi| vec![gi[0] / c, gi[1]]).collect();
        let got = decrement_free(&scaled).unwrap();
        assert!((got - base).abs() < 1e-9 * base, "c = {c}: {got} vs {base}");
    }
}

/// Which coordinates count: a fixed one never; one on a bound only when the gradient
/// does not push it through that bound. Each bound is tested with the gradient on both
/// sides of the sign test in the same test, so a predicate stuck either way fails.
#[test]
fn bhhh_newton_decrement_keeps_only_movable_coordinates() {
    // Coordinate 0's summed gradient is positive (+1.5): descent wants it lower.
    let up = vec![vec![1.0, 0.5], vec![0.5, -0.2], vec![0.0, 0.4]];
    let down: Vec<Vec<f64>> = up.iter().map(|g| vec![-g[0], g[1]]).collect();
    let only_1 = |g: &[Vec<f64>]| {
        decrement_free(&g.iter().map(|gi| vec![gi[1]]).collect::<Vec<_>>()).unwrap()
    };
    let bounds = PackedBounds { lower: vec![0.0, -10.0], upper: vec![1.0, 10.0] };
    let run = |g: &[Vec<f64>], x0: f64, fixed0: bool| {
        bhhh_newton_decrement(
            g,
            &[0.0, 0.0],
            &DMatrix::zeros(2, 2),
            &[x0, 0.0],
            &bounds,
            &[fixed0, false],
        )
        .unwrap()
    };
    let close = |a: f64, b: f64| (a - b).abs() < 1e-12 * (1.0 + b.abs());

    // On the lower bound: dropped when descent points out (s₀ > 0), kept when it points in.
    assert!(close(run(&up, 0.0, false), only_1(&up)));
    assert!(close(run(&down, 0.0, false), decrement_free(&down).unwrap()));
    // On the upper bound: the mirror image.
    assert!(close(run(&down, 1.0, false), only_1(&down)));
    assert!(close(run(&up, 1.0, false), decrement_free(&up).unwrap()));
    // Interior: kept either way, so the two cases above are the bound's doing.
    assert!(close(run(&up, 0.5, false), decrement_free(&up).unwrap()));
    // Fixed: dropped wherever it sits.
    assert!(close(run(&down, 0.5, true), only_1(&down)));
    assert!(
        decrement_free(&up).unwrap() > only_1(&up) * (1.0 + 1e-6),
        "fixture: coordinate 0 must carry part of the decrement, or dropping it is unobservable"
    );

    // Unbounded (±∞, how the parser packs a θ with no limit): never "on" its bound,
    // whichever way the gradient points — `∞ <= ∞` must not read as binding. `up`
    // points coordinate 0 toward −∞ and `down` toward +∞, so each infinite side is
    // exercised by the case that would drop it.
    let unbounded =
        PackedBounds { lower: vec![f64::NEG_INFINITY, -10.0], upper: vec![f64::INFINITY, 10.0] };
    for g in [&up, &down] {
        let got = bhhh_newton_decrement(
            g,
            &[0.0, 0.0],
            &DMatrix::zeros(2, 2),
            &[0.5, 0.0],
            &unbounded,
            &[false, false],
        )
        .unwrap();
        assert!(
            close(got, decrement_free(g).unwrap()),
            "an infinite bound dropped coordinate 0: {got} vs {}",
            decrement_free(g).unwrap()
        );
    }

    // Nothing movable → no decrement at all.
    assert_eq!(
        bhhh_newton_decrement(
            &up,
            &[0.0, 0.0],
            &DMatrix::zeros(2, 2),
            &[0.0, 0.0],
            &bounds,
            &[false, true],
        ),
        None
    );
}

/// A direction no subject's gradient spans has a zero eigenvalue — which in floating
/// point is a rounding residue, not `0.0`, once that direction is not a coordinate axis.
/// It is left out rather than divided by. A non-finite input gives `None`, never a number.
#[test]
fn bhhh_newton_decrement_survives_singular_and_non_finite_input() {
    // Every subject's gradient lies along the unit direction d = (1, √2)/√3; a penalty
    // gradient along the orthogonal n = (−√2, 1)/√3, with no curvature, puts part of `s`
    // in the curvature's null space. Only `s`'s component along `d` (3, from subjects
    // 1·d and 2·d) may count: 3²/(1² + 2²).
    let d = [1.0 / 3.0_f64.sqrt(), (2.0_f64 / 3.0).sqrt()];
    let nrm = [-d[1], d[0]];
    let g = vec![vec![d[0], d[1]], vec![2.0 * d[0], 2.0 * d[1]]];
    let got = bhhh_newton_decrement(
        &g,
        &[6.0 * nrm[0], 6.0 * nrm[1]],
        &DMatrix::zeros(2, 2),
        &[0.0, 0.0],
        &PackedBounds { lower: vec![-10.0; 2], upper: vec![10.0; 2] },
        &[false, false],
    )
    .unwrap();
    assert!((got - 9.0 / 5.0).abs() < 1e-9, "got {got}");

    assert_eq!(decrement_free(&[vec![f64::NAN], vec![1.0]]), None);
    assert_eq!(decrement_free(&[vec![0.0], vec![0.0]]), None);
}

/// The property #1934 needs and a raw gradient norm lacks: two populations with the
/// *same* summed gradient, `|g|` = 1.14 in OFV units as at the #1934 false stop. In one
/// every subject pulls the same way (a creep: the data agree there is more to gain); in
/// the other the subjects pull hard in opposite directions and only a residue survives
/// the sum, the shape of #1530's flat `clofarabine_brooks` optimum. Any threshold on the
/// norm passes or fails both; the decrement puts them on opposite sides of the gate.
#[test]
fn bhhh_newton_decrement_separates_a_creep_from_a_flat_optimum_of_equal_norm() {
    let n_subj = 15;
    let s_target = 0.57; // nll units: |∂OFV/∂x| = 2·0.57 = 1.14
    let creep: Vec<Vec<f64>> = (0..n_subj)
        .map(|i| vec![s_target / n_subj as f64 * (1.0 + 0.1 * ((i % 3) as f64 - 1.0))])
        .collect();
    let flat: Vec<Vec<f64>> = (0..n_subj)
        .map(|i| {
            let swing = if i % 2 == 0 { 3.0 } else { -3.0 };
            vec![swing + s_target / n_subj as f64 - if i == n_subj - 1 { 3.0 } else { 0.0 }]
        })
        .collect();
    let sum = |g: &[Vec<f64>]| g.iter().map(|gi| gi[0]).sum::<f64>();
    assert!((sum(&creep) - s_target).abs() < 1e-12);
    assert!((sum(&flat) - s_target).abs() < 1e-12);

    let creep_gain = decrement_free(&creep).unwrap();
    let flat_gain = decrement_free(&flat).unwrap();
    assert!(!gain_is_negligible(Some(creep_gain)), "creep: {creep_gain}");
    assert!(gain_is_negligible(Some(flat_gain)), "flat: {flat_gain}");
}

/// The gate's three inputs: no decrement latches as before #1934; the threshold itself
/// latches; anything above it does not.
#[test]
fn gain_is_negligible_at_and_around_the_threshold() {
    assert!(gain_is_negligible(None));
    assert!(gain_is_negligible(Some(0.0)));
    assert!(gain_is_negligible(Some(LATCH_MAX_PREDICTED_GAIN)));
    assert!(!gain_is_negligible(Some(LATCH_MAX_PREDICTED_GAIN * (1.0 + 1e-12))));
    assert!(!gain_is_negligible(Some(14.8)));
}

/// The veto (#1934): asked only when a window has elapsed; a `true` re-arms the window
/// at the current eval and keeps the improvement baseline; a later `false` latches one
/// full window after the re-arm, not before.
#[test]
fn detect_stagnation_veto_rearms_the_window() {
    let n = 7usize;
    let window = stagnation_window(n, true);
    let mut state = fresh_state();
    state.best_ofv = -204.4111;
    state.best_at_last_improvement = -204.4102;
    state.last_improvement_eval = 50;

    for k in 51..50 + window {
        state.n_evals = k;
        assert!(!detect_stagnation(&mut state, n, true, true, || {
            panic!("veto consulted inside the window at eval {k}")
        }));
    }
    state.n_evals = 50 + window;
    let mut asked = 0;
    assert!(!detect_stagnation(&mut state, n, true, true, || {
        asked += 1;
        true
    }));
    assert_eq!(asked, 1);
    assert!(!state.stagnation_stopped, "a vetoed window must not latch");
    assert_eq!(state.last_improvement_eval, 50 + window, "window re-armed");
    assert_eq!(
        state.best_at_last_improvement, -204.4102,
        "the baseline is kept, so the creep's progress keeps counting"
    );

    // The re-armed window runs its full length before the veto is asked again.
    state.n_evals = 50 + 2 * window - 1;
    assert!(!detect_stagnation(&mut state, n, true, true, || panic!(
        "veto consulted before the re-armed window elapsed"
    )));
    state.n_evals = 50 + 2 * window;
    assert!(detect_stagnation(&mut state, n, true, true, || false));
    assert!(state.stagnation_stopped);
}

/// A veto that always says "still descending" cannot disable the guard (#1934 review):
/// once a window expires with the incumbent where the last veto left it, the guard
/// latches without asking again and records that it overrode the veto. An incumbent
/// that did move gets asked afresh.
#[test]
fn detect_stagnation_latches_when_the_vetoed_incumbent_never_moves() {
    let n = 7usize;
    let window = stagnation_window(n, true);
    let mut state = fresh_state();
    state.best_ofv = -204.4111;
    state.best_at_last_improvement = -204.4102;
    state.last_improvement_eval = 50;

    state.n_evals = 50 + window;
    assert!(!detect_stagnation(&mut state, n, true, true, || true));
    assert!(!state.latch_overrode_veto);

    // The incumbent moved (by less than the 1e-3 threshold): ask again, veto again.
    state.best_ofv -= 1e-5;
    state.n_evals = 50 + 2 * window;
    let mut asked = 0;
    assert!(!detect_stagnation(&mut state, n, true, true, || {
        asked += 1;
        true
    }));
    assert_eq!(asked, 1, "a moved incumbent is asked afresh");

    // It did not move this time: latch without consulting the veto.
    state.n_evals = 50 + 3 * window;
    assert!(detect_stagnation(&mut state, n, true, true, || panic!(
        "veto re-asked at an unchanged incumbent"
    )));
    assert!(state.stagnation_stopped);
    assert!(state.latch_overrode_veto);
}

#[test]
fn veto_override_warning_reports_the_predicted_gain() {
    let w = veto_override_warning(Some(14.83));
    assert!(w.contains("14.8300"), "{w}");
    assert!(w.contains("check the final gradient"), "{w}");
}

/// The #1934 fixture: `data/two_cpt_iv.csv`, 2-cpt IV, BLOCK(2) η on CL/V1, additive
/// error, FOCEI. The θ, Ω and σ values are filled in per point.
fn issue_1934_model(cl: f64, v1: f64, q: f64, v2: f64, om: [f64; 3], sig: f64) -> String {
    issue_1934_model_with_q_prior(cl, v1, q, v2, om, sig, "")
}

/// [`issue_1934_model`] with `q_prior` appended to the TVQ declaration.
fn issue_1934_model_with_q_prior(
    cl: f64, v1: f64, q: f64, v2: f64, om: [f64; 3], sig: f64, q_prior: &str,
) -> String {
    format!(
        "[parameters]
  theta TVCL({cl}, 0.01, 100.0)
  theta TVV1({v1}, 0.1, 500.0)
  theta TVQ({q}, 0.0001, 100.0) {q_prior}
  theta TVV2({v2}, 0.1, 5000.0)
  block_omega (ETA_CL, ETA_V1) = [{}, {}, {}]
  sigma ADD_ERR ~ {sig}
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V1 = TVV1 * exp(ETA_V1)
  Q  = TVQ
  V2 = TVV2
[structural_model]
  pk two_cpt_iv(cl=CL, v1=V1, q=Q, v2=V2)
[error_model]
  DV ~ additive(ADD_ERR)
",
        om[0], om[1], om[2]
    )
}

/// [`issue_1934_model`] as an `[odes]` model solved by `ode_method` (#2001): the same
/// two-compartment structure written as a linear ODE, so `auto` takes the exact
/// matrix-exponential path and `rk45` integrates it.
fn issue_1934_ode_model(
    cl: f64, v1: f64, q: f64, v2: f64, om: [f64; 3], sig: f64, ode_method: &str,
) -> String {
    issue_1934_model(cl, v1, q, v2, om, sig).replace(
        "  pk two_cpt_iv(cl=CL, v1=V1, q=Q, v2=V2)\n",
        &format!(
            "  ode(states=[central, peripheral])
[odes]
  d/dt(central)    = -(CL/V1) * central - (Q/V1) * central + (Q/V2) * peripheral
  d/dt(peripheral) =  (Q/V1) * central  - (Q/V2) * peripheral
[scaling]
  y = central / V1
[fit_options]
  ode_method = {ode_method}
"
        ),
    )
}

/// `examples/two_cpt_iv_ode.ferx` with its initial estimates replaced by `theta` (TVCL,
/// TVV1, TVQ, TVV2), the diagonal `omega` and the `sigma` SD, solved by `ode_method`.
fn two_cpt_iv_ode_at(theta: [f64; 4], omega: [f64; 4], sigma: f64, ode_method: &str) -> String {
    let src = std::fs::read_to_string("examples/two_cpt_iv_ode.ferx").expect("example reads");
    let mut out = String::new();
    for line in src.lines() {
        let t = line.trim_start();
        let theta_at = |name: &str, k: usize| {
            let (_, bounds) = t.split_once(',').expect("theta has bounds");
            format!("  theta {name}({},{bounds}", theta[k])
        };
        let replaced = match () {
            _ if t.starts_with("theta TVCL(") => theta_at("TVCL", 0),
            _ if t.starts_with("theta TVV1(") => theta_at("TVV1", 1),
            _ if t.starts_with("theta TVQ(") => theta_at("TVQ", 2),
            _ if t.starts_with("theta TVV2(") => theta_at("TVV2", 3),
            _ if t.starts_with("omega ETA_CL ") => format!("  omega ETA_CL ~ {}", omega[0]),
            _ if t.starts_with("omega ETA_V1 ") => format!("  omega ETA_V1 ~ {}", omega[1]),
            _ if t.starts_with("omega ETA_Q ") => format!("  omega ETA_Q  ~ {}", omega[2]),
            _ if t.starts_with("omega ETA_V2 ") => format!("  omega ETA_V2 ~ {}", omega[3]),
            _ if t.starts_with("sigma PROP_ERR ") => format!("  sigma PROP_ERR ~ {sigma} (sd)"),
            _ if t.starts_with("[fit_options]") => {
                format!("[fit_options]\n  ode_method = {ode_method}")
            }
            _ => line.to_string(),
        };
        out.push_str(&replaced);
        out.push('\n');
    }
    out
}

/// The decrement BHHH forms from the per-subject gradients at the fit's own solver
/// settings, at the fit's own EBEs, with no penalty: what `predicted_remaining_gain`
/// would return on an ODE model without the tight re-solve (#2001).
fn decrement_at_fit_tolerance(model: &CompiledModel, pop: &Population, opts: &FitOptions) -> f64 {
    let p = &model.default_params;
    let (x, ehs, _, kappas) = ebes_at(model, p, pop, opts);
    let per_subject =
        per_subject_outer_gradients(model, pop, p, &x, &ehs, &kappas, opts).expect("in scope");
    let n = x.len();
    bhhh_newton_decrement(
        &per_subject,
        &vec![0.0; n],
        &DMatrix::zeros(n, n),
        &x,
        &compute_bounds(p),
        &packed_fixed_mask(p),
    )
    .expect("decrement forms")
}

/// #2001: on an integrated ODE model the decrement is formed at a tight tolerance, and
/// agrees with the exact one. The fixture is the issue's: `two_cpt_iv_ode` at the point
/// #1999's guard latched (OFV −885.388, 4.1 short of the optimum; the fit YAML at
/// `6138e201`, 6 figures) and at the optimum rk45 L-BFGS reaches on `main` (−889.520). The
/// model is linear, so `ode_method = auto` solves it exactly by matrix exponential (#852)
/// — a third way, outside the integrator, that says what the decrement *is*.
///
/// Measured on Linux x86_64. Exact: 9.29607 at the latch, 0.0083236 at the optimum, a
/// straddle of the 0.1 threshold — 93× above it and 12× below. rk45 at the fit's default
/// tolerance reads 1.85 at the optimum, which is why #1999 withheld the check: the guard
/// could never have stopped there. With the tight re-solve rk45 reads 9.296079 and
/// 0.0083207, within 1.3e-5 and 2.9e-6 of exact. The bound is 1e-3: 75× the worse
/// realised error, 100× under the threshold, and 1.85 short of the fit-tolerance value.
#[test]
fn predicted_remaining_gain_on_an_integrated_ode_model_is_the_exact_one() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    type Point = ([f64; 4], [f64; 4], f64);
    let latch: Point = (
        [4.410713, 15.131981, 3.056503, 30.547907],
        [0.106304, 0.125207, 0.200885, 0.155107],
        0.010190,
    );
    let optimum: Point = (
        [4.414254, 15.508273, 3.141432, 29.322428],
        [0.075612, 0.101558, 0.100074, 0.156294],
        0.010136,
    );
    let pop = read_nonmem_csv(Path::new("data/two_cpt_iv.csv"), None, None).expect("data loads");
    let opts = focei_options();
    let model = |(theta, omega, sigma): Point, method: &str| {
        let m = parse_model_string(&two_cpt_iv_ode_at(theta, omega, sigma, method))
            .expect("fixture parses");
        assert!(m.is_ode_based(), "fixture is an [odes] model");
        m
    };
    let gain = |m: &CompiledModel| gain_at(m, &pop, &opts).expect("an ODE model has a gain");

    let exact_latch = gain(&model(latch, "auto"));
    let exact_optimum = gain(&model(optimum, "auto"));
    let rk45_latch = gain(&model(latch, "rk45"));
    let rk45_optimum = gain(&model(optimum, "rk45"));
    let loose_optimum = decrement_at_fit_tolerance(&model(optimum, "rk45"), &pop, &opts);
    eprintln!(
        "exact {exact_latch:e} / {exact_optimum:e}; rk45 {rk45_latch:e} / {rk45_optimum:e}; \
         rk45 at the fit tolerance, optimum: {loose_optimum:e}"
    );
    for v in [exact_latch, exact_optimum, rk45_latch, rk45_optimum, loose_optimum] {
        assert!(v.is_finite(), "{v}");
    }
    // The straddle, on the exact path: the latch is a creep, the optimum may stop.
    assert!(!gain_is_negligible(Some(exact_latch)), "latch: {exact_latch}");
    assert!(gain_is_negligible(Some(exact_optimum)), "optimum: {exact_optimum}");
    // At the fit's own tolerance this read 1.85 at the optimum before #2093 — a creep, which
    // is why #2001 re-solves tightly. Since #2093 it reads 0.0083989 (exact 0.0083205): the
    // noise was in the fit-tolerance EBEs' stationarity, which the ODE noise-floor exit now
    // carries past the objective's resolution when the gradient can still see the mode
    // (`gradient_verified_step`). So on this fixture the tight re-solve is no longer what
    // makes the decrement right, and skipping it no longer fails this test; the agreement
    // rows below still pin that the tight re-solve itself returns the exact value.
    assert!(
        gain_is_negligible(Some(loose_optimum)) && (loose_optimum - exact_optimum).abs() < 1e-3,
        "fit-tolerance optimum: {loose_optimum} vs exact {exact_optimum}"
    );
    for (label, got, want) in
        [("latch", rk45_latch, exact_latch), ("optimum", rk45_optimum, exact_optimum)]
    {
        assert!((got - want).abs() < 1e-3, "{label}: rk45 decrement {got} vs exact {want}");
    }
}

/// The tight re-solve's solver settings (#2001): `reltol` capped at 1e-9 and never loosened,
/// `abstol` moved by the same factor (so the abstol/reltol ratio — the state scale the
/// model was written for — is kept), the step budget raised, every other field the fit's.
/// An exact (matrix-exponential) model and a closed form without an integrated twin get
/// none; a closed form whose absorption twin integrates some subjects gets the twin's.
#[test]
fn decrement_ode_override_tightens_and_keeps_the_fits_other_settings() {
    use crate::ode::OdeMethod;
    use crate::parser::model_parser::{parse_model_file, parse_model_string};
    use std::path::Path;

    let opts = focei_options();
    let at = |method: &str| {
        let src = issue_1934_ode_model(4.0, 12.0, 0.01, 25.0, [0.1, 0.01, 0.1], 0.01, method);
        parse_model_string(&src).expect("parses")
    };
    let rk45 = at("rk45");
    let ov = decrement_ode_override(&rk45, &opts).expect("an integrated model is tightened");
    assert_eq!(ov.reltol, Some(1e-9));
    let abstol = ov.abstol.expect("abstol moved");
    assert!((abstol - 1e-11).abs() < 1e-24, "1e-6 × (1e-9 / 1e-4): {abstol}");
    assert_eq!(ov.max_steps, Some(10_000 * 100));
    assert_eq!(ov.method, None, "the method is the model's");

    // A fit-scoped override the caller expressed is kept, not dropped for the re-solve.
    let ros = FitOptions { ode_method: OdeMethod::Rosenbrock23, ..focei_options() };
    let ov = decrement_ode_override(&rk45, &ros).expect("tightened");
    assert_eq!(ov.method, Some(OdeMethod::Rosenbrock23));

    // A fit already tighter than the cap is not loosened.
    let tight = parse_model_string(&issue_1934_ode_model(
        4.0,
        12.0,
        0.01,
        25.0,
        [0.1, 0.01, 0.1],
        0.01,
        "rk45\n  ode_reltol = 1e-11\n  ode_abstol = 1e-13",
    ))
    .expect("parses");
    let ov = decrement_ode_override(&tight, &opts).expect("tightened");
    assert_eq!((ov.reltol, ov.abstol), (Some(1e-11), Some(1e-13)));

    assert_eq!(decrement_ode_override(&at("auto"), &opts), None, "exact path");
    let closed = parse_model_file(Path::new("examples/two_cpt_iv.ferx")).expect("parses");
    assert_eq!(decrement_ode_override(&closed, &opts), None, "closed form");
    let transit = parse_model_file(Path::new("examples/one_cpt_transit.ferx")).expect("parses");
    assert!(transit.ode_spec.is_none() && transit.absorption_ode_equivalent.is_some());
    assert!(
        decrement_ode_override(&transit, &opts).is_some(),
        "a closed form's integrated absorption twin"
    );
}

/// [`predicted_remaining_gain`] on `model` at packed `x` with EBEs `ehs` / `kappas`, no
/// penalty beyond the model's own priors.
fn gain_with(
    model: &CompiledModel, pop: &Population, params: &ModelParameters, x: &[f64],
    ehs: &[DVector<f64>], kappas: &[Vec<DVector<f64>>], opts: &FitOptions,
) -> Option<f64> {
    predicted_remaining_gain(
        model,
        pop,
        params,
        x,
        ehs,
        kappas,
        &compute_bounds(params),
        opts,
        &crate::estimation::nn_reg::NnRegularizer::build(model, pop, opts),
        &build_prior_set(model, params),
    )
}

/// #2001 review: the tight re-solve is warm-started from the incumbent's whole conditional
/// mode, κ̂ included. The fixture is `warfarin_iov_ode_bloq` under rk45 (its `auto` is
/// exact and would skip the re-solve), at its initial estimates, where 10 subjects carry a
/// non-zero κ̂. Measured on Linux x86_64 with `inner_maxiter = 5`: seeded with η̂ and κ̂,
/// every subject converges (from `inner_maxiter = 1` up); seeded with η̂ alone (κ = 0), all
/// 10 are unconverged, and stay so up to 5 iterations (7 at 10, none at 50). So at 5 the
/// joint seed gives a decrement and the η̂-only one cannot.
#[test]
fn predicted_remaining_gain_seeds_the_tight_re_solve_with_the_kappas() {
    let src = std::fs::read_to_string("examples/warfarin_iov_ode_bloq.ferx")
        .expect("example reads")
        .replace("[fit_options]", "[fit_options]\n  ode_method = rk45");
    let path = std::env::temp_dir().join(format!(
        "ferx_2001_iov_seed_{}_{:?}.ferx",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&path, src).expect("writes the fixture");
    let prep = crate::api::prepare_run(
        path.to_str().expect("utf-8 path"),
        Some("data/warfarin_iov_bloq.csv"),
    );
    let _ = std::fs::remove_file(&path);
    let prep = prep.expect("prepares");
    let (model, pop, params) = (&prep.parsed.model, &prep.population, &prep.init_params);
    let opts = FitOptions { bloq_method: prep.parsed.fit_options.bloq_method, ..focei_options() };
    assert!(model.n_kappa > 0, "fixture has IOV");
    assert!(decrement_ode_override(model, &opts).is_some(), "fixture integrates");
    let (x, ehs, _, kappas) = ebes_at(model, params, pop, &opts);
    let live = kappas.iter().filter(|k| k.iter().any(|v| v.norm() > 1e-6)).count();
    assert!(live >= 5, "κ̂ must be non-zero, or seeding it is unobservable: {live}");

    let budget = FitOptions { inner_maxiter: 5, ..opts.clone() };
    let got = gain_with(model, pop, params, &x, &ehs, &kappas, &budget);
    eprintln!("IOV ODE, inner_maxiter = 5: {got:?}");
    assert!(
        got.is_some_and(f64::is_finite),
        "seeded from the incumbent's κ̂ the re-solve converges in 5 iterations: {got:?}"
    );
}

/// #2143 review: a tight integration that stops short of its horizon gives no decrement. The
/// driver pads a budget-exhausted segment with its last (finite) state, so the EBEs still
/// converge and the gradient is still finite — of a trajectory that was never integrated.
/// The fixture is the #1934 model's ODE twin under rk45 at the false stop with a baked
/// `ode_max_steps = 1`, so the tight re-solve gets 100 steps. Measured on Linux x86_64:
/// every tight EBE converges and the gradients form without the completeness check, so the
/// check is the only thing between that state and a decrement; the control at the default
/// budget forms one (14.83). A budget of 2 behaves like 1 and 3 already completes.
#[test]
fn predicted_remaining_gain_is_withheld_when_the_tight_integration_is_unfinished() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let pop = read_nonmem_csv(Path::new("data/two_cpt_iv.csv"), None, None).expect("data loads");
    let opts = focei_options();
    let at = |method: &str| {
        let m = parse_model_string(&issue_1934_ode_model(
            6.735588,
            16.155540,
            0.011638,
            23.488333,
            [0.061883, -0.018713, 0.101651],
            0.043717,
            method,
        ))
        .expect("fixture parses");
        let (x, ehs, _, kappas) = ebes_at(&m, &m.default_params, &pop, &opts);
        (m, x, ehs, kappas)
    };

    let (m, x, ehs, kappas) = at("rk45\n  ode_max_steps = 1");
    let p = &m.default_params;
    let ov = decrement_ode_override(&m, &opts).expect("integrated");
    assert_eq!(ov.max_steps, Some(100), "fixture's tight budget");
    let (unchecked, checked) = crate::pool::with_fit_scope_ode(&opts, ov, || {
        let pp = unpack_params(&x, p);
        let mu_k = compute_mu_k(&m, &pp.theta, opts.mu_referencing);
        let warm = joint_warm_starts(&ehs, &kappas);
        let (e, _, _, k) = run_inner_loop_warm_seeded(
            &m,
            &pop,
            &pp,
            opts.inner_maxiter,
            opts.inner_tol,
            Some(&warm),
            Some(&mu_k),
            0,
            0,
            InnerHessianSeed::for_options(&opts),
            &opts,
            PrevEtas::Solved,
        );
        let gradients = |strict| {
            per_subject_outer_gradients_checked(&m, &pop, p, &x, &e, &k, &opts, strict, None)
                .is_some()
        };
        (gradients(false), gradients(true))
    })
    .expect("scope builds");
    assert!(!unchecked && !checked, "an unfinished integration must not form gradients");
    assert_eq!(gain_with(&m, &pop, p, &x, &ehs, &kappas, &opts), None);

    let (m, x, ehs, kappas) = at("rk45");
    let full = gain_with(&m, &pop, &m.default_params, &x, &ehs, &kappas, &opts);
    assert!(
        full.is_some_and(|g| g.is_finite() && !gain_is_negligible(Some(g))),
        "default budget: {full:?}"
    );
}

/// #2143 review: which solver counters disqualify a subject's integration from backing a
/// decrement — one cell per counter, and the discarded-and-re-solved stop that does not.
#[test]
fn integration_backs_a_decrement_only_when_every_segment_was_solved() {
    use crate::ode::solver::OdeSolverStats;
    let clean = OdeSolverStats::default();
    assert!(integration_backs_a_decrement(&clean), "no counters");
    let cells = [
        ("kept unfinished", OdeSolverStats { unfinished_segments: 1, ..clean }, false),
        (
            "unfinished, discarded and re-solved",
            OdeSolverStats { unfinished_segments: 1, discarded_unfinished_segments: 1, ..clean },
            true,
        ),
        ("diverged", OdeSolverStats { diverged_segments: 1, ..clean }, false),
        ("linear segment declined", OdeSolverStats { linear_declined_segments: 1, ..clean }, false),
    ];
    for (label, st, want) in cells {
        assert_eq!(integration_backs_a_decrement(&st), want, "{label}");
    }
}

/// #2143 review: on the exact (matrix-exponential) path, a segment the propagator declines is
/// integrated at the fit's tolerance, outside the tight re-solve, so it withholds the
/// decrement. The decline is forced through the solver's test seam
/// (`FORCE_LINEAR_DECLINE`), set on the one worker of a one-thread pool so every subject's
/// integration sees it and no other test does. The fixture is the #1934 model's exact ODE
/// twin at the false stop, both sides in one pool: without the seam the decrement forms
/// (14.83); with it every segment is declined and integrated, and the decrement is `None`.
/// The declined pass is otherwise well formed (its gradient is the fit-tolerance
/// integrated one): with the exact path left unchecked, or the decline clause dropped from
/// `integration_backs_a_decrement`, it forms a decrement and this test fails.
#[test]
fn predicted_remaining_gain_is_withheld_when_the_exact_path_declines_a_segment() {
    use crate::ode::solver::FORCE_LINEAR_DECLINE;
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let pop = read_nonmem_csv(Path::new("data/two_cpt_iv.csv"), None, None).expect("data loads");
    let opts = focei_options();
    let m = parse_model_string(&issue_1934_ode_model(
        6.735588,
        16.155540,
        0.011638,
        23.488333,
        [0.061883, -0.018713, 0.101651],
        0.043717,
        "auto",
    ))
    .expect("fixture parses");
    assert_eq!(decrement_ode_override(&m, &opts), None, "fixture takes the exact path");
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("one-thread pool");
    let (exact, declined) = pool.install(|| {
        let p = &m.default_params;
        let (x, ehs, _, kappas) = ebes_at(&m, p, &pop, &opts);
        let exact = gain_with(&m, &pop, p, &x, &ehs, &kappas, &opts);
        FORCE_LINEAR_DECLINE.set(true);
        // The seam is no value a compiled plan's guard reads (#2786): the plans recorded on
        // the exact path go, so the declined pass records its own.
        crate::parser::model_parser::rhs_regcode::kernel_jit::reset_model(&m);
        let declined = gain_with(&m, &pop, p, &x, &ehs, &kappas, &opts);
        FORCE_LINEAR_DECLINE.set(false);
        (exact, declined)
    });
    eprintln!("exact path {exact:?}, every segment declined {declined:?}");
    assert!(
        exact.is_some_and(|g| g.is_finite() && !gain_is_negligible(Some(g))),
        "exact path: {exact:?}"
    );
    assert_eq!(declined, None, "a declined segment must withhold the decrement");
}

/// #2143 review: a model the decrement cannot be formed for skips the tight re-solve
/// instead of paying for it (up to a 100× step budget) and then returning `None`. Both
/// sides on one integrated fixture, the #1934 model's ODE twin under rk45: FOCEI and AGQ
/// each start one re-solve and form a decrement; the same model under `gradient = fd`
/// starts none and forms none.
#[test]
fn predicted_remaining_gain_skips_the_tight_re_solve_out_of_scope() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let pop = read_nonmem_csv(Path::new("data/two_cpt_iv.csv"), None, None).expect("data loads");
    let parse = || {
        parse_model_string(&issue_1934_ode_model(
            6.735588,
            16.155540,
            0.011638,
            23.488333,
            [0.061883, -0.018713, 0.101651],
            0.043717,
            "rk45",
        ))
        .expect("fixture parses")
    };
    let m = parse();
    let opts = focei_options();
    let (x, ehs, _, kappas) = ebes_at(&m, &m.default_params, &pop, &opts);
    let agq = FitOptions { n_agq: 3, ..focei_options() };
    let mut fd = parse();
    fd.gradient_method = crate::types::GradientMethod::Fd;
    let resolves = || super::TIGHT_RESOLVES.with(|n| n.get());
    for (label, model, o, in_scope) in
        [("FOCEI", &m, &opts, true), ("AGQ", &m, &agq, true), ("gradient = fd", &fd, &opts, false)]
    {
        let before = resolves();
        let got = gain_with(model, &pop, &m.default_params, &x, &ehs, &kappas, o);
        assert_eq!(got.is_some(), in_scope, "{label}: {got:?}");
        assert_eq!(resolves() - before, usize::from(in_scope), "{label}: tight re-solves started");
    }
}

/// #2001 review: a tight re-solve that leaves a subject unconverged gives no decrement — the
/// gradient formula assumes every η̂ is a mode, and an unconverged one still yields a
/// finite gradient. Both sides of the gate in one test: the #1934 model's ODE twin under
/// rk45 at the false stop, its EBEs replaced by zeros (so the re-solve has real work), is
/// `None` with `inner_maxiter = 1` and `Some` at the default budget — the false stop's
/// 14.83, measured on Linux x86_64.
#[test]
fn predicted_remaining_gain_is_withheld_when_the_tight_re_solve_does_not_converge() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let pop = read_nonmem_csv(Path::new("data/two_cpt_iv.csv"), None, None).expect("data loads");
    let m = parse_model_string(&issue_1934_ode_model(
        6.735588,
        16.155540,
        0.011638,
        23.488333,
        [0.061883, -0.018713, 0.101651],
        0.043717,
        "rk45",
    ))
    .expect("fixture parses");
    let params = &m.default_params;
    let x = pack_params(params);
    let zeros = vec![DVector::zeros(m.n_eta); pop.subjects.len()];
    let opts = focei_options();
    let starved = FitOptions { inner_maxiter: 1, ..focei_options() };
    let full = gain_with(&m, &pop, params, &x, &zeros, &[], &opts);
    let cut = gain_with(&m, &pop, params, &x, &zeros, &[], &starved);
    eprintln!("default budget {full:?}, inner_maxiter = 1 {cut:?}");
    assert!(
        full.is_some_and(|g| g.is_finite() && !gain_is_negligible(Some(g))),
        "default budget: {full:?}"
    );
    assert_eq!(cut, None, "an unconverged re-solve must not form a decrement");
}

/// #2001: tightening the gradient alone is not enough; the EBEs are re-solved at the tight
/// tolerance too. An η̂ solved under the integrator's error is not stationary for the
/// tight objective, and the outer gradient, formed as if it were, carries the difference.
/// On the #1934 model's ODE twin at NONMEM's optimum (the `.ext` final row of
/// `predicted_remaining_gain_straddles_the_issue_1934_false_stop`) under `rosenbrock23`,
/// measured on Linux x86_64: 1.7e-4 at the fit's tolerance, **2.14** with only the
/// gradient tightened, 5.74e-7 with both — the closed form reads 5.8e-7. The bound is 1e-3:
/// 1700× the realised value, and 2000× under what the gradient-only re-solve returns.
#[test]
fn predicted_remaining_gain_re_solves_the_ebes_at_the_tight_tolerance() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let pop = read_nonmem_csv(Path::new("data/two_cpt_iv.csv"), None, None).expect("data loads");
    let m = parse_model_string(&issue_1934_ode_model(
        4.80976,
        15.4816,
        2.94425,
        19.0347,
        [0.0973620, -0.00531834, 0.101737],
        0.00666718,
        "rosenbrock23",
    ))
    .expect("fixture parses");
    let got = gain_at(&m, &pop, &focei_options()).expect("an ODE model has a gain");
    eprintln!("rosenbrock23 at NONMEM's optimum: {got:e}");
    assert!(got.is_finite() && got < 1e-3, "NONMEM's optimum: {got}");
}

fn focei_options() -> FitOptions {
    FitOptions { method: EstimationMethod::FoceI, interaction: true, ..FitOptions::default() }
}

/// The packed point and its EBEs `(x, η̂, H, κ̂)` at `params`, the way the objective
/// closure gets them.
#[allow(clippy::type_complexity)]
fn ebes_at(
    model: &CompiledModel, params: &ModelParameters, pop: &Population, opts: &FitOptions,
) -> (Vec<f64>, Vec<DVector<f64>>, Vec<DMatrix<f64>>, Vec<Vec<DVector<f64>>>) {
    let mu_k = compute_mu_k(model, &params.theta, opts.mu_referencing);
    let (ehs, hms, _, kappas) = run_inner_loop_warm(
        model,
        pop,
        params,
        opts.inner_maxiter,
        opts.inner_tol,
        None,
        Some(&mu_k),
        0,
        0,
    );
    (pack_params(params), ehs, hms, kappas)
}

fn gain_at(model: &CompiledModel, pop: &Population, opts: &FitOptions) -> Option<f64> {
    let (x, ehs, _, kappas) = ebes_at(model, &model.default_params, pop, opts);
    predicted_remaining_gain(
        model,
        pop,
        &model.default_params,
        &x,
        &ehs,
        &kappas,
        &compute_bounds(&model.default_params),
        opts,
        &crate::estimation::nn_reg::NnRegularizer::build(model, pop, opts),
        &build_prior_set(model, &model.default_params),
    )
}

/// The straddle on the real fixture (#1934). At the point the short window latched on
/// `main` (`c25832ca`; OFV −204.4111, TVQ 0.011638) the predicted gain is far above the
/// threshold; at NONMEM 7.6's FOCEI optimum of the same model and data (−432.16683,
/// `MINIMIZATION SUCCESSFUL` from TVQ = 2; the `.ext` final row) it is far below. Both
/// points are this file's own 6-figure rounding of the reported estimates. Measured on
/// Linux x86_64: 14.83 and 5.8e-7 — a regression to a norm-free gate, or to a decrement
/// that drops the curvature, cannot keep both sides.
#[test]
fn predicted_remaining_gain_straddles_the_issue_1934_false_stop() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let pop = read_nonmem_csv(Path::new("data/two_cpt_iv.csv"), None, None).expect("data loads");
    let opts = focei_options();
    let false_stop = parse_model_string(&issue_1934_model(
        6.735588,
        16.155540,
        0.011638,
        23.488333,
        [0.061883, -0.018713, 0.101651],
        0.043717,
    ))
    .expect("false-stop model parses");
    let nonmem_optimum = parse_model_string(&issue_1934_model(
        4.80976,
        15.4816,
        2.94425,
        19.0347,
        [0.0973620, -0.00531834, 0.101737],
        0.00666718,
    ))
    .expect("optimum model parses");

    let at_stop = gain_at(&false_stop, &pop, &opts).expect("closed-form fixture has a gain");
    let at_optimum = gain_at(&nonmem_optimum, &pop, &opts).expect("closed-form fixture has a gain");
    eprintln!("predicted gain: false stop {at_stop:e}, NONMEM optimum {at_optimum:e}");
    assert!(
        at_stop > 10.0 && !gain_is_negligible(Some(at_stop)),
        "the #1934 creep must veto the latch: {at_stop}"
    );
    assert!(
        at_optimum < 1e-3 && gain_is_negligible(Some(at_optimum)),
        "NONMEM's optimum must be allowed to latch: {at_optimum}"
    );
}

/// #2001: an ODE model solved exactly by matrix exponential (#852) gets the closed form's
/// decrement, with no tight re-solve. #1999 withheld the check from every ODE model, so
/// SLSQP on the #1934 model's ODE twin (`ode_method = auto`) from TVQ = 0.01 latched at
/// −204.41 and reported converged, 227.8 short of NONMEM's −432.17 — the #1934 false stop
/// again, one model block over. At both of #1934's points the decrement is the closed
/// form's, to the decrement's own floating-point floor, which is why the bound is relative.
/// At the false stop (TVQ 0.011638) Q is nearly unidentified and the BHHH system
/// ill-conditioned: re-evaluating the *closed form* with every EBE scaled by `1 ± k·ε`,
/// k ≤ 8, spreads its gain over 2.37e-7 on Linux aarch64 (2.41e-7 on macOS arm64) — 1.6e-8
/// relative — so any reordering of the arithmetic moves it by ~1e-7 (#2160: the former
/// 1e-7 absolute bound, set in #2143 from a 1.7e-9 Linux x86_64 reading, went red on
/// macOS at `c5e78b48` and sat at 3.2e-8 on Linux aarch64 at `badfdd5e`). Measured on Linux
/// aarch64 at `badfdd5e`: 14.832907827586 vs 14.832907859785 at the false stop (3.2e-8,
/// 2.2e-9 relative) and 5.77066912164e-7 vs 5.77066912252e-7 at NONMEM's optimum (8.7e-17,
/// 1.5e-10 relative; floor 9.6e-18). The bound is 1e-6 relative — 60× the false stop's
/// floor, 450× its reading — which is 1.5e-5 at the false stop, still four orders below the
/// 0.1 threshold, so the straddle carries over unchanged.
#[test]
fn predicted_remaining_gain_on_an_exact_ode_model_is_the_closed_forms() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let pop = read_nonmem_csv(Path::new("data/two_cpt_iv.csv"), None, None).expect("data loads");
    let opts = focei_options();
    let points: [(f64, f64, f64, f64, [f64; 3], f64); 2] = [
        (6.735588, 16.155540, 0.011638, 23.488333, [0.061883, -0.018713, 0.101651], 0.043717),
        (4.80976, 15.4816, 2.94425, 19.0347, [0.0973620, -0.00531834, 0.101737], 0.00666718),
    ];
    let mut gains = Vec::new();
    for (cl, v1, q, v2, om, sig) in points {
        let closed = parse_model_string(&issue_1934_model(cl, v1, q, v2, om, sig)).unwrap();
        let ode =
            parse_model_string(&issue_1934_ode_model(cl, v1, q, v2, om, sig, "auto")).unwrap();
        assert_eq!(
            ode.ode_spec.as_ref().map(|s| s.effective_solver_opts().method),
            Some(crate::ode::OdeMethod::Linear),
            "fixture takes the exact path"
        );
        assert_eq!(decrement_ode_override(&ode, &opts), None, "nothing to tighten");
        let want = gain_at(&closed, &pop, &opts).expect("closed form");
        let got = gain_at(&ode, &pop, &opts).expect("exact ODE");
        eprintln!("closed {want:e}, exact ODE {got:e}");
        assert!(
            got.is_finite() && (got - want).abs() <= 1e-6 * want.abs(),
            "exact ODE {got} vs closed form {want}"
        );
        gains.push(got);
    }
    assert!(!gain_is_negligible(Some(gains[0])), "false stop: {}", gains[0]);
    assert!(gain_is_negligible(Some(gains[1])), "NONMEM optimum: {}", gains[1]);
}

/// The decrement serves the quadrature and mixture objectives too, each from its own exact
/// per-subject gradients: twice their sum is the optimizer's gradient of that objective — the
/// AGQ gradient (`agq_population_gradient`) and the mixture's (`mixture_gradient_with_modes`)
/// — on every free coordinate, and the decrement formed from them is finite. A regression to
/// FOCEI rows on an AGQ fit, or to one class's marginal on a mixture, misses the sum; one that
/// withholds the rows again leaves the decrement `None`.
#[test]
fn per_subject_outer_gradients_serve_agq_and_mixtures() {
    use crate::parser::model_parser::parse_model_file;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let sums_to = |label: &str, rows: &[Vec<f64>], want: &[f64], params: &ModelParameters| {
        let fixed = packed_fixed_mask(params);
        let mut free = 0;
        for k in (0..want.len()).filter(|&k| !fixed[k]) {
            let ours = 2.0 * rows.iter().map(|g| g[k]).sum::<f64>();
            assert!(ours.is_finite() && want[k].is_finite(), "{label} [{k}]");
            assert!(
                (ours - want[k]).abs() <= 1e-9 * (1.0 + want[k].abs()),
                "{label} coordinate {k}: {ours} vs {}",
                want[k]
            );
            free += usize::from(want[k] != 0.0);
        }
        assert!(free > 1, "{label}: the gradient must be live on several coordinates");
    };

    // AGQ (3 nodes, FOCEI anchor) on the closed-form two-compartment model.
    let pop = read_nonmem_csv(Path::new("data/two_cpt_iv.csv"), None, None).expect("data loads");
    let model = parse_model_file(Path::new("examples/two_cpt_iv.ferx")).expect("parses");
    let params = &model.default_params;
    let agq = FitOptions { n_agq: 3, ..focei_options() };
    let (x, ehs, _, kappas) = ebes_at(&model, params, &pop, &agq);
    let rows = per_subject_outer_gradients(&model, &pop, params, &x, &ehs, &kappas, &agq)
        .expect("AGQ rows");
    let want = crate::estimation::agq::agq_population_gradient(
        &model,
        &pop,
        params,
        params,
        &x,
        &ehs,
        &kappas,
        3,
        agq.hessian_anchor(),
    )
    .expect("AGQ gradient");
    sums_to("AGQ", &rows, &want, params);
    let gain = gain_at(&model, &pop, &agq).expect("AGQ decrement");
    assert!(gain.is_finite() && gain >= 0.0, "AGQ decrement {gain}");

    // A two-class mixture: the class log-sum-exp, every class at its own mode.
    let mix = crate::parser::model_parser::parse_model_string(
        "[parameters]
  theta TVCL1(1.2, 0.01, 100.0)
  theta TVCL2(2.5, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  theta MIXL(0.3, -10.0, 10.0)
  omega ETA_CL ~ 0.09
  sigma EPS ~ 0.04
[mixture]
  nsub = 2
  logit(1) = MIXL
[individual_parameters]
  CL = if (MIXNUM == 1) TVCL1 * exp(ETA_CL) else TVCL2 * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(EPS)
",
    )
    .expect("parses");
    let mix_pop = read_nonmem_csv(Path::new("tests/nonmem/mixture_iv.csv"), Some(&["WT"]), None)
        .expect("mixture data loads");
    let opts = focei_options();
    let params = &mix.default_params;
    let (x, ehs, _, kappas) = ebes_at(&mix, params, &mix_pop, &opts);
    let rows = per_subject_outer_gradients(&mix, &mix_pop, params, &x, &ehs, &kappas, &opts)
        .expect("mixture rows");
    let (eval, modes) =
        crate::estimation::mixture::mixture_ofv_with_modes(&mix, &mix_pop, params, &opts, None);
    assert!(
        eval.pmix.iter().any(|p| p.iter().all(|&w| w > 1e-3)),
        "a subject must carry both classes, or the log-sum-exp is one class's marginal"
    );
    let want = crate::estimation::mixture::mixture_gradient_with_modes(
        &mix,
        &mix_pop,
        params,
        &opts,
        &eval,
        Some(&modes),
    )
    .expect("mixture gradient");
    sums_to("mixture", &rows, &want, params);
    let gain = gain_at(&mix, &mix_pop, &opts).expect("mixture decrement");
    assert!(gain.is_finite() && gain >= 0.0, "mixture decrement {gain}");
}

/// `per_subject_outer_gradients` is the optimizer's own gradient taken apart: twice its
/// sum is what `population_gradient_sens_mixed` / `_iov_mixed` hand NLopt, on every free
/// coordinate. Run on a non-IOV and an IOV fixture, so the stacked `[η, κ…]` arm is
/// checked too — drop the κ from the stack and the IOV half fails.
#[test]
fn per_subject_outer_gradients_sum_to_the_optimizer_gradient() {
    for (model_file, data_file, iov) in [
        ("examples/two_cpt_iv.ferx", "data/two_cpt_iv.csv", false),
        ("examples/warfarin_iov.ferx", "data/warfarin_iov.csv", true),
    ] {
        let prep = crate::api::prepare_run(model_file, Some(data_file)).expect("prepares");
        let (model, pop, params) = (&prep.parsed.model, &prep.population, &prep.init_params);
        let opts = focei_options();
        let (x, ehs, hms, kappas) = ebes_at(model, params, pop, &opts);
        assert_eq!(model.n_kappa > 0, iov, "{model_file}: fixture's IOV status");
        if iov {
            assert!(
                kappas.iter().any(|k| k.iter().any(|v| v.norm() > 1e-6)),
                "{model_file}: κ̂ must be non-zero, or dropping it is unobservable"
            );
        }
        let bounds = compute_bounds(params);
        let per_subject = per_subject_outer_gradients(model, pop, params, &x, &ehs, &kappas, &opts)
            .expect("in analytic scope");
        let declines = OuterFdDeclineLog::new(pop.subjects.len());
        let population = if iov {
            population_gradient_sens_iov_mixed(
                &x,
                params,
                model,
                pop,
                &ehs,
                &kappas,
                &bounds,
                &opts,
                OuterTrial::unknown(),
                &declines,
            )
        } else {
            population_gradient_sens_mixed(
                &x,
                params,
                model,
                pop,
                &ehs,
                &hms,
                &bounds,
                &opts,
                OuterTrial::unknown(),
                &declines,
            )
        };
        let fixed = packed_fixed_mask(params);
        for k in (0..x.len()).filter(|&k| !fixed[k]) {
            let ours = 2.0 * per_subject.iter().map(|g| g[k]).sum::<f64>();
            assert!(
                (ours - population[k]).abs() <= 1e-9 * (1.0 + population[k].abs()),
                "{model_file} coordinate {k}: {ours} vs {}",
                population[k]
            );
        }
    }
}

/// The decrement is that of the objective the optimizer minimises, prior included. At
/// NONMEM's unpenalized optimum the data gradient is ~0, so a prior pulling TVQ toward
/// 1.0 is the whole of what is left to gain — the gain must be material, and must be
/// exactly the decrement with the prior's gradient *and* curvature (a fixture where
/// dropping the curvature moves the number, checked). A prior centred on the estimate
/// pulls nothing and must leave the gain negligible: the other side of the gate.
#[test]
fn predicted_remaining_gain_includes_the_prior_penalty() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let pop = read_nonmem_csv(Path::new("data/two_cpt_iv.csv"), None, None).expect("data loads");
    let opts = focei_options();
    let at_optimum = |q_prior: &str| {
        parse_model_string(&issue_1934_model_with_q_prior(
            4.80976,
            15.4816,
            2.94425,
            19.0347,
            [0.0973620, -0.00531834, 0.101737],
            0.00666718,
            q_prior,
        ))
        .expect("model parses")
    };

    let pulled = at_optimum("prior(1.0, rse = 10%)");
    let got = gain_at(&pulled, &pop, &opts).expect("closed form");

    let params = &pulled.default_params;
    let (x, ehs, _, kappas) = ebes_at(&pulled, params, &pop, &opts);
    let per_subject =
        per_subject_outer_gradients(&pulled, &pop, params, &x, &ehs, &kappas, &opts).unwrap();
    let priors = build_prior_set(&pulled, params);
    let n = x.len();
    let mut grad = vec![0.0; n];
    let mut hess = DMatrix::zeros(n, n);
    priors.add_gradient(&x, &mut grad);
    priors.add_hessian(&mut |i, j, v| hess[(i, j)] += v);
    let decrement = |h: &DMatrix<f64>| {
        bhhh_newton_decrement(
            &per_subject,
            &grad,
            h,
            &x,
            &compute_bounds(params),
            &packed_fixed_mask(params),
        )
        .unwrap()
    };
    let full = decrement(&hess);
    let no_curvature = decrement(&DMatrix::zeros(n, n));
    assert!((got - full).abs() <= 1e-9 * full, "gain {got} vs decrement with the prior {full}");
    assert!(
        (full - no_curvature).abs() > 1e-3 * full,
        "fixture: the prior's curvature must move the decrement ({full} vs {no_curvature})"
    );
    assert!(!gain_is_negligible(Some(got)), "pulled: {got}");

    let centred = at_optimum("prior(2.94425, rse = 10%)");
    let still = gain_at(&centred, &pop, &opts).expect("closed form");
    assert!(gain_is_negligible(Some(still)), "centred: {still}");
}

/// The veto is wired into the objective closure (#1934). The #1934 SLSQP run latched at
/// eval 60 on an incumbent of −204.4111; with the veto it carries on along TVQ. A budget of
/// `outer_maxiter = 10` (90 evals for 8 packed parameters) stops it well short of
/// convergence (−432.17, at 221 evals), so this is not a fit to convergence. Without the
/// wiring the guard latches at eval 60 and both assertions fail.
///
/// The budget was 8 (72 evals) until #2549's EBE warm-start predictor moved SLSQP's path:
/// the escape now starts a few evaluations later. Measured on Linux x86_64 with it: −206.58
/// at eval 72, −396.24 at eval 90 (closed form); −205.99 and −389.22 (exact ODE). The bound
/// is −300 for both, 96 past the false stop and 89 short of the slower run.
///
/// The second fixture is the same model as an `[odes]` block solved exactly (#2001): before
/// #2001 the veto was withheld from every ODE model, and this run latched at eval 66 on
/// −204.4130 and reported converged.
#[test]
fn latch_veto_is_wired_into_the_objective() {
    use crate::parser::model_parser::parse_model_string;

    for (label, src, escaped_below) in [
        ("closed form", issue_1934_model(4.0, 12.0, 0.01, 25.0, [0.1, 0.01, 0.1], 0.01), -300.0),
        (
            "exact ODE",
            issue_1934_ode_model(4.0, 12.0, 0.01, 25.0, [0.1, 0.01, 0.1], 0.01, "auto"),
            -300.0,
        ),
    ] {
        let model = parse_model_string(&src).expect("model parses");
        latch_veto_is_wired_on(label, &model, escaped_below);
    }
}

fn latch_veto_is_wired_on(label: &str, model: &CompiledModel, escaped_below: f64) {
    use crate::read_nonmem_csv;
    use std::path::Path;

    let pop = read_nonmem_csv(Path::new("data/two_cpt_iv.csv"), None, None).expect("data loads");
    let opts = FitOptions {
        optimizer: Optimizer::Slsqp,
        outer_maxiter: 10,
        run_covariance_step: false,
        report_final_gradient: false,
        verbose: false,
        ..focei_options()
    };
    let (result, outcome) = optimize_nlopt_once(
        model,
        &pop,
        &model.default_params,
        &opts,
        false,
        &OuterFdDeclineLog::new(pop.subjects.len()),
        None,
        None,
        &[],
    );
    eprintln!("{label}: OFV {}", result.ofv);
    assert!(!outcome.stagnation_latched, "{label}: the creep must not latch (OFV {})", result.ofv);
    assert!(
        result.ofv < escaped_below,
        "{label}: the escape must be under way by the budget's end: OFV {}",
        result.ofv
    );
}

/// One nested fixture's analytic packed gradient (FOCEI when `interaction`, else FOCE) at
/// its EBE, with the per-cell stacked EBE it was taken at and the stage it used.
fn nested_packed_gradient(
    model: &CompiledModel, s: &Subject, interaction: bool, inner_tol: f64,
) -> (Vec<f64>, Vec<f64>, FitOptions) {
    use crate::estimation::inner_optimizer::find_ebe_for_stage;
    use crate::estimation::parameterization::{pack_with_bounds, unpack_params, PackedStart};
    let p = &model.default_params;
    let PackedStart { packed: x, .. } = pack_with_bounds(p);
    let stage = FitOptions {
        method: if interaction { EstimationMethod::FoceI } else { EstimationMethod::Foce },
        interaction,
        inner_tol,
        inner_maxiter: 2000,
        ..FitOptions::default()
    };
    let at = unpack_params(&x, p);
    let ebe = find_ebe_for_stage(model, s, &at, 2000, inner_tol, None, None, 0, &stage);
    let mut stacked = ebe.eta.as_slice().to_vec();
    for k in &ebe.kappas {
        stacked.extend_from_slice(k.as_slice());
    }
    let g = if interaction {
        crate::estimation::sens_outer_gradient::subject_packed_gradient(model, s, p, &x, &stacked)
    } else {
        crate::estimation::sens_outer_gradient::subject_packed_gradient_foce_iov(
            model, s, p, &x, &stacked,
        )
    }
    .expect("the analytic packed gradient declined");
    assert!(g.iter().all(|v| v.is_finite()));
    (g, stacked, stage)
}

/// The packed block `[θ, Ω, σ, Ω_IOV]` coordinate `i` lies in, for failure messages.
fn nested_packed_block(p: &ModelParameters, i: usize) -> &'static str {
    let n_theta = p.theta.len();
    let n_omega =
        crate::estimation::parameterization::omega_packed_len(p.omega.dim(), p.omega.diagonal);
    let ends = [n_theta, n_theta + n_omega, n_theta + n_omega + p.sigma.values.len()];
    ["θ", "Ω", "σ", "Ω_IOV"][ends.iter().take_while(|&&e| i >= e).count()]
}

/// #1082 PR3: the analytic FOCEI and FOCE packed gradients of a nested-level subject —
/// the walks' compact jets assembled over the compact prior, with each `Ω_IOV` entry
/// summed over the groups of its own level — against the per-subject reconverged-FD
/// gradient, which re-solves the EBE and differences the objective `pop_nll` sums. That
/// oracle shares no assembly with the analytic path, so a per-cell prior, a study κ summed
/// once per arm, or a lost off-diagonal of the study block reddens it.
///
/// Measured (macOS arm64), worst `|a − fd| / (1 + |fd|)`: algebraic FOCEI 2.9e-6, closed
/// form FOCEI 2.5e-6 / FOCE 1.8e-6. The bound `2e-5` is 7× above the worst. The ODE
/// fixture is the closed-form model written as `[odes]`; its reconverged-FD stencil is
/// ODE-noise-limited (7.8e-4 on `Ω`, measured) and slow, so the ODE assembly is checked
/// against the closed-form one instead — a computation outside both engines' FD — where
/// they agree to 1.7e-9 (bound `1e-6`).
#[test]
fn nested_packed_gradients_match_the_reconverged_fd_gradient() {
    use crate::estimation::parameterization::{pack_with_bounds, PackedStart};
    use crate::stats::nested_levels::test_helpers as fx;
    // The oracle re-solves the EBE at every stencil point, so its error is the EBE
    // tolerance over the step: at the default `inner_tol` it measured itself (worst 4.5e-4,
    // on θ and σ as much as on Ω_IOV). Tighter is not free: past the tolerance BFGS can
    // certify from a cold start, every re-solve falls back to Nelder–Mead (2–4 s each).
    // These are the tightest that never did on this fixture (measured per stencil point).
    const CF_TOL: f64 = 1e-8;
    const ALG_TOL: f64 = 1e-7;
    let (cf_model, cf_pop) = fx::prepared(&fx::closed_form(), 1);
    let (ode_model, ode_pop) = fx::prepared(&fx::ode(), 1);
    let (alg_model, alg_pop) = fx::prepared(&fx::algebraic(), 1);
    for m in [&cf_model, &ode_model, &alg_model] {
        assert!(
            crate::sens::ode_provider::adjoint::model_in_scope(m)
                && crate::sens::provider::analytic_outer_gradient_available(m),
            "the outer gradient must be analytic"
        );
    }
    assert!(ode_model.ode_spec.is_some() && cf_model.ode_spec.is_none());
    // The algebraic model has additive error, where the FOCE and FOCEI objectives coincide
    // (their analytic gradients agree to every printed digit), so it runs once.
    for (label, model, s, interaction, tol) in [
        ("algebraic", &alg_model, &alg_pop.subjects[0], true, ALG_TOL),
        ("closed form", &cf_model, &cf_pop.subjects[0], true, CF_TOL),
        ("closed form", &cf_model, &cf_pop.subjects[0], false, CF_TOL),
    ] {
        let stage_label = if interaction { "FOCEI" } else { "FOCE" };
        {
            let p = &model.default_params;
            let PackedStart { packed: x, bounds, .. } = pack_with_bounds(p);
            let (analytic, stacked, stage) = nested_packed_gradient(model, s, interaction, tol);
            // A cold start (prior mode) at every stencil point: warm-started at the EBE,
            // BFGS cannot certify `inner_tol` from a point already there and every re-solve
            // falls back to Nelder–Mead (2.5 s each, measured), to the same mode.
            let warm = DVector::zeros(stacked.len());
            let fd = subject_reconverged_fd_gradient(&x, p, model, s, &warm, &bounds, &stage);
            assert_eq!(analytic.len(), fd.len());
            let mut worst = 0.0_f64;
            for (i, (a, f)) in analytic.iter().zip(&fd).enumerate() {
                assert!(f.is_finite(), "{label} {stage_label} x{i}");
                let e = (a - f).abs() / (1.0 + f.abs());
                worst = worst.max(e);
                assert!(
                    e < 2e-5,
                    "{label} {stage_label}: packed x{i} ({}) analytic {a} vs reconverged FD {f}",
                    nested_packed_block(p, i)
                );
            }
            // Every free Ω_IOV coordinate must be live, or the per-level sum is untested —
            // the study block's off-diagonal included. The cross-level entries are
            // structural zeros (no κ pair spans two levels): exactly zero on both sides.
            let structural = crate::estimation::parameterization::omega_structural_zero_mask(p);
            let mut free = 0;
            for i in (0..fd.len()).filter(|&i| nested_packed_block(p, i) == "Ω_IOV") {
                if structural[i] {
                    assert_eq!((analytic[i], fd[i]), (0.0, 0.0), "{label} x{i}");
                } else {
                    free += 1;
                    assert!(fd[i].abs() > 1e-3, "{label} {stage_label}: x{i} is not live");
                }
            }
            assert_eq!(free, 4, "{label}: the study pair's three entries and the arm variance");
            eprintln!(
                "MEASURE nested {label} {stage_label} packed gradient: worst rel {worst:.3e}"
            );
        }
    }
    for interaction in [true, false] {
        let stage_label = if interaction { "FOCEI" } else { "FOCE" };
        let (cf, _, _) =
            nested_packed_gradient(&cf_model, &cf_pop.subjects[0], interaction, CF_TOL);
        let (ode, _, _) =
            nested_packed_gradient(&ode_model, &ode_pop.subjects[0], interaction, CF_TOL);
        let mut worst = 0.0_f64;
        for (i, (o, c)) in ode.iter().zip(&cf).enumerate() {
            let e = (o - c).abs() / (1.0 + c.abs());
            worst = worst.max(e);
            assert!(
                e < 1e-6,
                "ode vs closed form {stage_label}: packed x{i} ({}) {o} vs {c}",
                nested_packed_block(&cf_model.default_params, i)
            );
        }
        eprintln!(
            "MEASURE nested ode vs closed form {stage_label} packed gradient: worst rel {worst:.3e}"
        );
    }
}

/// #1082 PR5 / #2101: on a nested-level model with a residual `correlation ar1(RHO) by
/// ARM` line, the outer gradient handed to the optimizer is the adjoint's — every subject
/// served by it, no FD salvage — and matches central differences of the reconverged OFV on
/// FOCE and FOCEI, ρ included (∂OFV/∂ρ ≈ 20.7, so a gradient that ignored the dense `R`'s
/// off-diagonal, as the diagonal IOV assemblies would, is far off). FOCE and FOCEI give the
/// same number here: with additive error the Gauss–Newton Laplace marginal is the
/// Sheiner–Beal one (Woodbury).
#[test]
fn iov_correlation_outer_gradient_matches_fd_of_ofv() {
    use crate::stats::nested_levels::test_helpers as fx;
    let plain = fx::algebraic();
    let src = plain
        .replace("  sigma ADD ~ 0.5\n", "  sigma ADD ~ 0.5\n  theta RHO(0.6, -0.9, 0.9)\n")
        .replace("  DV ~ additive(ADD)\n", "  DV ~ additive(ADD)\n  correlation ar1(RHO) by ARM\n");
    let (m, mut pop) = fx::prepared(&src, 1);
    crate::stats::residual_error::assign_residual_groups(&m, &mut pop);
    let (m_plain, _) = fx::prepared(&plain, 1);
    assert!(crate::sens::provider::analytic_outer_gradient_available(&m));
    assert!(crate::sens::provider::analytic_outer_gradient_available(&m_plain));

    let params = &m.default_params;
    let crate::estimation::parameterization::PackedStart { packed: x, bounds, .. } =
        crate::estimation::parameterization::pack_with_bounds(params);
    let rho = params.theta.len() - 1;
    assert_eq!(m.residual_serial.as_ref().unwrap().rho_theta, rho);
    let n = pop.subjects.len();
    // At the default `inner_tol` the gap measured 4.5e-6 (FOCE = FOCEI here). It does not
    // shrink at 1e-8 or 1e-10 (1.2e-5, 5.3e-6): it is the stencil's truncation, as the
    // Richardson oracle on the same subject without the line shows (#2101,
    // `cov_hessian_matches_profile_fd_nested_residual_correlation`). Bound: ~2× the worst.
    let inner_tol = FitOptions::default().inner_tol;
    for method in [EstimationMethod::Foce, EstimationMethod::FoceI] {
        let opts = FitOptions {
            method,
            interaction: method == EstimationMethod::FoceI,
            inner_tol,
            inner_maxiter: 2000,
            ..FitOptions::default()
        };
        let (ehs, hms, _, kappas) = run_inner_loop_warm(
            &m,
            &pop,
            params,
            opts.inner_maxiter,
            opts.inner_tol,
            None,
            None,
            0,
            0,
        );
        let g = population_gradient(
            &x,
            n,
            params,
            &m,
            &pop,
            &ehs,
            &hms,
            &kappas,
            &bounds,
            &opts,
            &mut 0,
            OuterTrial::unknown(),
            &OuterFdDeclineLog::new(n),
        );
        // Every subject on the adjoint, so the comparison below is of its gradient.
        for (i, s) in pop.subjects.iter().enumerate() {
            let mut b = ehs[i].as_slice().to_vec();
            for k in &kappas[i] {
                b.extend(k.iter());
            }
            assert!(
                crate::sens::ode_provider::adjoint::subject_adjoint_packed_gradient(
                    &m,
                    s,
                    params,
                    &x,
                    &b,
                    opts.interaction,
                )
                .is_some(),
                "{method:?}: subject {} declined the adjoint",
                s.id
            );
        }
        let fd = reconverged_fd_gradient(&x, params, &m, &pop, &ehs, &kappas, &bounds, &opts);
        assert_eq!(g.len(), fd.len());
        eprintln!("{method:?}: ∂OFV/∂ρ(packed) = {:.6}", fd[rho]);
        assert!(fd[rho].is_finite() && fd[rho].abs() > 0.1, "{method:?}: ρ is live");
        let mut worst = 0.0f64;
        for (k, (a, b)) in g.iter().zip(&fd).enumerate() {
            assert!(a.is_finite() && b.is_finite(), "{method:?}[{k}]");
            worst = worst.max((a - b).abs() / (1.0 + b.abs()));
        }
        eprintln!("{method:?}: worst {worst:.2e} at inner_tol {inner_tol:e}");
        assert!(worst <= 1e-5, "{method:?}: handed vs FD of the OFV {worst:.2e}");
    }
}

/// The mid-leg basin probe's schedule (#2093): 32, 64, 128, … feasible evaluations, so a
/// leg pays a logarithmic number of cold passes and none before its 32nd evaluation.
#[test]
fn the_basin_probe_runs_on_a_geometric_schedule() {
    let due: Vec<usize> = (1..=600).filter(|&n| basin_probe_due(n)).collect();
    assert_eq!(due, vec![32, 64, 128, 256, 512]);
}

/// The mid-leg probe's restart-or-absorb gate (#2600), on both sides of
/// `BASIN_PROBE_RESTART_SHARE` and at the sizes that motivated it.
///
/// - The `tests/ebe_basin_shift.rs` fixture: one of 10 subjects switches, a tenth of the
///   objective, and the leg restarts as it did under #2093.
/// - The #2600 JV fit: 19 / 9 / 3 / 5 / 4 of 5,937 subjects (0.32 % at most) — every leg was
///   cut at evaluation 32; each of those is now absorbed.
/// - The boundary itself: 1 % of 5,000 is 50, so 49 absorbs and 50 restarts; a population
///   under 100 restarts on its first switched subject, and absorbs a gap no subject carries
///   (a gap spread thinly over the population is noise-like, not a trap).
/// - No count (AGQ, or no held state at the incumbent) restarts, the pre-#2600 behaviour.
#[test]
fn the_basin_probe_restarts_on_a_material_share_and_absorbs_a_handful() {
    use BasinProbeAction::{Absorb, Restart};
    assert_eq!(basin_probe_action(Some(1), 10, false), Restart);
    for k in [19, 9, 3, 5, 4] {
        assert_eq!(basin_probe_action(Some(k), 5937, false), Absorb, "{k} of 5937");
    }
    assert_eq!(basin_probe_action(Some(49), 5000, false), Absorb);
    assert_eq!(basin_probe_action(Some(50), 5000, false), Restart);
    assert_eq!(basin_probe_action(Some(1), 99, false), Restart);
    assert_eq!(basin_probe_action(Some(0), 99, false), Absorb);
    assert_eq!(basin_probe_action(Some(0), 5937, false), Absorb);
    assert_eq!(basin_probe_action(None, 5937, false), Restart);
    assert_eq!(basin_probe_action(None, 10, false), Restart);
}

/// A cold probe solve the EBE guard rejects is never absorbed (#2600 review r3): it would
/// become the incumbent every later valid evaluation must beat. The case: 5,937 subjects,
/// 4 switched (absorbed when the solve is valid), and a finite, lower cold objective with
/// 1,000 unconverged subjects (17 %, over the default `max_unconverged_frac` of 10 %) — or one start
/// rejected, which the guard rejects whatever the fraction.
#[test]
fn a_guard_rejected_cold_probe_solve_is_not_absorbed() {
    use crate::estimation::inner_optimizer::InnerLoopStats;
    use BasinProbeAction::{Absorb, Restart};
    let n = 5937;
    let frac = FitOptions::default().max_unconverged_frac;
    let unconverged = InnerLoopStats { n_unconverged: 1000, ..Default::default() };
    let start_rejected = InnerLoopStats { n_start_rejected: 1, ..Default::default() };
    let clean = InnerLoopStats::default();
    let cold = 66_533.28;
    assert!(ebe_guard_rejects(&unconverged, n, cold, frac), "1000 of 5937 trips {frac}");
    assert!(ebe_guard_rejects(&start_rejected, n, cold, frac));
    assert!(!ebe_guard_rejects(&clean, n, cold, frac));
    for stats in [&unconverged, &start_rejected] {
        let rejected = ebe_guard_rejects(stats, n, cold, frac);
        assert_eq!(basin_probe_action(Some(4), n, rejected), Restart, "{stats:?}");
    }
    // The straddle: the same count, a valid solve, absorbs.
    assert_eq!(basin_probe_action(Some(4), n, ebe_guard_rejects(&clean, n, cold, frac)), Absorb);
}

/// Inside a #2462 verification leg the basin probe scores against the leg's own incumbent,
/// not the pre-leg `best_seen` (#2600 review round 2), and outside one against `best_seen`.
/// The two hold different objectives on purpose (the leg's is at a tighter inner tolerance),
/// so each side names the tracker it must read.
#[test]
fn the_basin_probe_reads_the_active_legs_incumbent() {
    let mut leg = BestPoint::new();
    let mut seen = BestPoint::new();
    assert_eq!(basin_probe_reference(true, &leg, &seen), None);
    seen.observe(1, &[0.0], 100.0, 99.0);
    assert_eq!(basin_probe_reference(true, &leg, &seen), None, "not best_seen in a leg");
    leg.observe(2, &[0.1], 101.0, 100.5);
    assert_eq!(basin_probe_reference(true, &leg, &seen), Some(100.5), "the leg's own");
    assert_eq!(basin_probe_reference(false, &leg, &seen), Some(99.0), "best_seen outside");
}

/// The absorb arm records the cold solve as the incumbent (#2600 review): a warm incumbent
/// at 100 whose cold re-solve scores 90, then a trial at 95, between the two. Before the
/// fix only the warm-start cache moved, so `state.best_ofv` and `best_seen` stayed at 100,
/// the 95 trial counted as an improvement, overwrote the held EBE state and became the
/// restored point although 90 had been scored. Each tracker is asserted on its own, so a
/// mutation dropping any one of the updates names it.
#[test]
fn an_absorbed_cold_incumbent_is_not_displaced_by_a_point_between_the_two() {
    let xs_inc = vec![0.1, 0.2, 0.3];
    let mut state = new_nlopt_state(2, 2, &xs_inc, SalvageGuardPolicy::Off);
    state.best_ofv = 100.0;
    state.n_evals = 32;
    state.pred_jac = Some(vec![vec![DVector::zeros(2); 3]; 2]);
    let mut best = BestPoint::new();
    assert!(best.observe(31, &xs_inc, 100.0, 100.0));
    let warm = |v: f64| IncumbentSolve {
        xs: xs_inc.clone(),
        etas: vec![DVector::from_element(2, v); 2],
        h_mats: vec![DMatrix::identity(2, 2); 2],
        kappas: vec![Vec::new(); 2],
        class_etas: Vec::new(),
        scores: None,
        kappa_seeded: vec![true; 2],
    };
    let mut held = Some(warm(1.0));
    let mut last_gradient = Some(vec![1.0, 2.0, 3.0]);
    // Feasible baseline 100 last moved at feasible eval 20; 32 feasible evaluations so far.
    let mut plateau = (100.0, 20usize, 32usize);
    // The cold solve carries a κ cell per subject, so its warm starts (η then κ, #2674)
    // differ from its bare η: the cache must be built from this solve, κ included.
    // Subject 1 differs from subject 0 in both η and κ, so cross-wiring subjects reddens it.
    let cold = IncumbentSolve {
        etas: vec![DVector::from_element(2, -0.5), DVector::from_vec(vec![-0.4, -0.3])],
        kappas: vec![vec![DVector::from_element(1, 0.7)], vec![DVector::from_element(1, 0.8)]],
        ..warm(-0.5)
    };
    let cold_modes =
        vec![DVector::from_vec(vec![-0.5, -0.5, 0.7]), DVector::from_vec(vec![-0.4, -0.3, 0.8])];
    let model = make_model();
    absorb_cold_incumbent(
        &mut state,
        &mut best,
        &mut held,
        &mut last_gradient,
        &mut plateau,
        (90.0, 90.0),
        &model,
        cold,
    );
    assert_eq!(state.cached_etas, cold_modes, "warm starts are the cold solve's η then κ");
    assert_eq!(
        state.cached_etas_kind,
        PrevEtas::Solved,
        "the cold solve's modes are a solve's output, an exactly-zero one included (#2688)"
    );
    assert!(state.pred_jac.is_none(), "the warm modes' response goes with them");
    assert_eq!(state.best_ofv, 90.0, "the adoption bar is the cold objective");
    assert!(!adopt_warm_start(false, 95.0, state.best_ofv), "95 does not beat 90");
    assert_eq!(best.ofv(), 90.0, "best-seen is the cold objective");
    assert!(!best.observe(33, &[0.4, 0.5, 0.6], 95.0, 95.0), "95 is not restored");
    assert_eq!(best.get().map(|b| b.x.clone()), Some(xs_inc.clone()));
    assert_eq!(
        held.as_ref().map(|h| h.etas[0][0]),
        Some(-0.5),
        "the held EBE state is the cold solve's"
    );
    assert!(last_gradient.is_none(), "the warm modes' gradient is stale");
    assert_eq!(plateau, (90.0, 32, 32), "the drop is progress");
    // A point below the cold incumbent still wins, as any improvement does.
    assert!(adopt_warm_start(false, 89.0, state.best_ofv));
}

/// The basin probe's absorb arm on a real fit, fast enough for every PR (#2674): the
/// 10-subject Michaelis–Menten trap `tests/fixtures/mm_basin_shift/mm_basin10.csv` with the
/// warm-start predictor off, once at the shipped share and once at 30 %. The
/// probe at the 32nd evaluation finds 1 or 2 of 10 subjects in a lower cold mode (which, the
/// trajectory's last bits decide): at the shipped 1 % it restarts (a second attempt), at 30 % it absorbs and the leg runs on. This is the
/// fast per-PR twin of the 200-subject A/B below: it pins that the absorb arm is wired into
/// the probe (making the arm a no-op re-traps the leg, a second probe fires and the end-of-leg
/// check files a restart: red on the no-restart assertion). What the arm does to the cache and
/// trackers is pinned by `an_absorbed_cold_incumbent_is_not_displaced_by_a_point_between_the_two`:
/// dropping the cache hand-off or the best-point update leaves this test green (measured on
/// Linux).
///
/// Measured on Linux x86-64 (#3702): probe gap 16.0896 from 2 subjects; restart -43.185832 in
/// 125 evaluations over 2 attempts, absorb -43.185844 in 73 over 1. With #3704 as well: gap
/// 17.0912 from 1 subject; restart
/// -43.185974 in 85 evaluations over 2 attempts, absorb -43.185850 in 89 over 1. Mutation, on an earlier
/// subset of the data: the absorb arm a no-op → absorb arm 2 attempts, a second probe, red.
///
/// It fits to convergence yet is ungated: it is seconds, `tests/ebe_basin_shift.rs` already
/// fits this fixture ungated, and it has to be a lib test because the share override and
/// the probe's decision log are `cfg(test)` thread-locals. It is the only per-PR test that
/// reaches the absorb arm; without it the arm is covered only by the slow A/B below.
#[test]
fn the_basin_probe_absorbs_a_small_share_of_switched_subjects() {
    // The trapped subjects are a plain search's: the structured one traps none here.
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    use crate::parser::model_parser::parse_full_model;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let text = std::fs::read_to_string("tests/fixtures/mm_basin_shift/mm.ferx").unwrap();
    let parsed = parse_full_model(&text).unwrap();
    let pop =
        read_nonmem_csv(Path::new("tests/fixtures/mm_basin_shift/mm_basin10.csv"), None, None)
            .unwrap();
    let opts = FitOptions { verbose: false, ..parsed.fit_options.clone() };
    let _off = WarmPredictorOff::new();
    let run = |share: Option<f64>| {
        BASIN_PROBE_RESTART_SHARE_TEST.with(|c| c.set(share));
        BASIN_PROBE_DECISIONS.with(|d| d.borrow_mut().clear());
        NLOPT_ATTEMPTS.with(|c| c.set(0));
        let r = optimize_population(&parsed.model, &pop, &parsed.model.default_params, &opts);
        BASIN_PROBE_RESTART_SHARE_TEST.with(|c| c.set(None));
        let decisions = BASIN_PROBE_DECISIONS.with(|d| d.borrow_mut().split_off(0));
        (r, decisions, NLOPT_ATTEMPTS.with(|c| c.get()))
    };
    let (restart, restart_probes, restart_attempts) = run(None);
    let (absorb, absorb_probes, absorb_attempts) = run(Some(0.3));
    eprintln!(
        "restart arm: OFV {:.6} converged {} evals {} attempts {restart_attempts} probes \
         {restart_probes:?}\nabsorb arm: OFV {:.6} converged {} evals {} attempts \
         {absorb_attempts} probes {absorb_probes:?}",
        restart.ofv,
        restart.converged,
        restart.n_iterations,
        absorb.ofv,
        absorb.converged,
        absorb.n_iterations,
    );
    let restarted =
        |r: &OuterResult| r.warnings.iter().any(|w| w.contains("resumed from the best point seen"));
    // The straddle: both arms' first probe sees the same switched subjects, 10 or 20 % of the
    // population: over the shipped 1 %, under the raised 30 %.
    let first = |p: &[(f64, Option<usize>)]| p.first().and_then(|d| d.1);
    assert!(
        matches!(first(&restart_probes), Some(1 | 2)),
        "the probe must see one or two subjects switch: {restart_probes:?}"
    );
    assert_eq!(first(&absorb_probes), first(&restart_probes), "{absorb_probes:?}");
    assert!(restarted(&restart), "at 1 % the probe restarts");
    assert_eq!(restart_attempts, 2, "the restart is a second attempt");
    assert!(!restarted(&absorb), "at 30 % the probe absorbs: {:?}", absorb.warnings);
    assert_eq!(absorb_attempts, 1, "absorbing keeps the one leg");
    assert!(absorb.converged, "the absorbing leg reaches its own stop");
    assert!(absorb.ofv.is_finite() && restart.ofv.is_finite());
    // Measured 1.2e-4 on Linux x86-64; −1.5e-4 on an earlier subset, on Linux and macOS both.
    // 2e-3 is ~13× that, far below the 16.09 gap.
    assert!(
        (absorb.ofv - restart.ofv).abs() < 2e-3,
        "absorbing must reach the restart's optimum: {} vs {}",
        absorb.ofv,
        restart.ofv
    );
}

/// The absorb arm end to end (#2600), as an A/B on one fit: the full 200-subject
/// Michaelis–Menten population of `tests/ebe_basin_shift.rs`, warm-start predictor off (the
/// trap is the unpredicted start's), once at a share one
/// subject exceeds and once with the share
/// raised so the same probe absorbs.
///
/// At 0.1 % the probe at the 32nd evaluation finds a few of 200 subjects in a lower
/// cold mode and restarts, as under #2093. Raised to 5 %, the same probe absorbs those modes
/// and the leg continues on its own L-BFGS memory. The arm under test must reach the restart
/// arm's optimum with no basin-shift restart filed, and pass its own end-of-leg check
/// (`converged`). The JV fit the issue reports is private; this is the closest committed
/// fixture whose probe sees a switch at all.
///
/// Measured on Linux x86_64 with #3702 and #3704: both probes at a 61.682 gap from 3 subjects;
/// restart arm 775.394183 in 96 evaluations over 2 attempts, absorb arm 775.394072 in 140 over 1.
/// Before them, on Linux (`ci-test`, aarch64 via `tools/linux-test.sh` and x86_64 in
/// `slow-tests.yml`, identical digits): both probes at an 18.654 gap from 2 subjects (1 %);
/// restart arm 775.394696 converged in 137 evaluations over 2 attempts; absorb arm
/// 775.394591 converged in 193 evaluations over 1 attempt. Native macOS arm64 takes another
/// trajectory (a 44.857 gap from 5 subjects; restart 102 evaluations, absorb 76), which is
/// why the evaluation count is not asserted: the shipped version asserted `absorb < restart`
/// from the macOS figures and was red on every Linux run (#2610).
///
/// What this test does not see on Linux: absorbing without handing the cold modes to the
/// warm-start cache (`absorb_cold_incumbent`'s `cached_etas = modes`) re-trapped on macOS and
/// reddened the no-restart assertion, but on Linux it still finishes in one leg (169
/// evaluations to 775.394259). That hand-off is pinned at Tier 1 instead, by
/// `an_absorbed_cold_incumbent_is_not_displaced_by_a_point_between_the_two`: the helper
/// builds the warm starts from the solve it records, so the call site passes no
/// separate modes to get wrong (#2674). Note also that on Linux the probe's 2 of 200 sits
/// exactly on the 1 % boundary: a one-subject drift would flip the restart arm.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_handful_of_switched_subjects_is_absorbed_into_the_running_leg() {
    // The trapped subjects are a plain search's: with #3702 and #3704 the structured one traps
    // none, and the fit ends at 775.394354 in 51 evaluations with no probe finding a gap.
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    use crate::parser::model_parser::parse_full_model;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let text = std::fs::read_to_string("tests/fixtures/mm_basin_shift/mm.ferx").unwrap();
    let parsed = parse_full_model(&text).unwrap();
    let pop = read_nonmem_csv(Path::new("tests/fixtures/mm_basin_shift/mm_n200.csv"), None, None)
        .unwrap();
    let opts = FitOptions { verbose: false, ..parsed.fit_options.clone() };
    let _off = WarmPredictorOff::new();
    let run = |share: Option<f64>| {
        BASIN_PROBE_RESTART_SHARE_TEST.with(|c| c.set(share));
        BASIN_PROBE_DECISIONS.with(|d| d.borrow_mut().clear());
        NLOPT_ATTEMPTS.with(|c| c.set(0));
        let r = optimize_population(&parsed.model, &pop, &parsed.model.default_params, &opts);
        BASIN_PROBE_RESTART_SHARE_TEST.with(|c| c.set(None));
        let decisions = BASIN_PROBE_DECISIONS.with(|d| d.borrow_mut().split_off(0));
        (r, decisions, NLOPT_ATTEMPTS.with(|c| c.get()))
    };
    let (restart, restart_probes, restart_attempts) = run(Some(0.001));
    let (absorb, absorb_probes, absorb_attempts) = run(Some(0.05));
    eprintln!(
        "restart arm: OFV {:.6} converged {} evals {} attempts {restart_attempts} probes \
         {restart_probes:?}\nabsorb arm: OFV {:.6} converged {} evals {} attempts \
         {absorb_attempts} probes {absorb_probes:?}",
        restart.ofv,
        restart.converged,
        restart.n_iterations,
        absorb.ofv,
        absorb.converged,
        absorb.n_iterations,
    );
    let restarted =
        |r: &OuterResult| r.warnings.iter().any(|w| w.contains("resumed from the best point seen"));
    // The straddle: both arms see the same probe, a switched share between 0.1 % and 5 %.
    let first = |p: &[(f64, Option<usize>)]| p.first().and_then(|d| d.1);
    assert!(
        first(&restart_probes).is_some_and(|k| (1..10).contains(&k)),
        "the restart arm's probe must see 0.1–5 % of 200 switch: {restart_probes:?}"
    );
    assert_eq!(first(&restart_probes), first(&absorb_probes));
    assert!(restarted(&restart), "at 0.1 % the probe restarts");
    assert!(!restarted(&absorb), "at 5 % the probe absorbs: {:?}", absorb.warnings);
    assert!(absorb.converged, "the absorbing leg reaches its own stop");
    assert!(absorb.ofv.is_finite() && restart.ofv.is_finite());
    // Measured −1.05e-4 on Linux (absorb lower; −2.9e-5 on macOS); 1e-3 is ~10× that, and
    // far below the probe's 18.65 gap.
    assert!(
        (absorb.ofv - restart.ofv).abs() < 1e-3,
        "absorbing must reach the restart's optimum: {} vs {}",
        absorb.ofv,
        restart.ofv
    );
    // One leg, no second attempt. The evaluation count is deliberately not compared: it is
    // trajectory-dependent, and on Linux the absorb arm takes more (193 against 137).
    assert_eq!(absorb_attempts, 1, "no second attempt");
}

/// End to end on `examples/warfarin_dcm.ferx`: the DCM fit converges below the covariate-free
/// model's −1185 with no start-dependence gap left (#2204, #3153).
///
/// The example declares `init` (#3153). Before, its bare head made the outcome path-dependent
/// (#2549): from the own start `main` converged at −1173.559691, and the #3153 fix at −231.5,
/// a worse basin both reported as converged. Measured at the `init` example on Linux x86_64,
/// `ci-test` profile: own start −1219.092774 in 1823 evaluations. Over 42 starts near it
/// (omega and sigma × 0.95 to 1.05) every fit ends between −1194.8 and −1284.6. With CI's
/// libm digits emulated (`GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA,-AVX512F,...`) the own
/// start ends at −1230.4537 in 4752 evaluations, converged, and the 42 range is −1275.5 to
/// −1194.6 (41 of 42 converge, against 42). CI's own `slow-tests.yml` runner ends the own
/// start at −1242.676698 in 1933 evaluations, converged. The bound below sits under the worst
/// of them and under −1185; −231.5 and the −1154.59 unconverged trap #2093 fixed both fail it.
///
/// A gap survives from about one nearby start in four: over 120 starts (omega and sigma × 0.95
/// to 1.05, macOS arm64) 28 ended with one before the portable math library (#1688) and 35 with
/// it (exact test p = 0.38), and every one of the 240 fits ended below −1194. Which start has one
/// is up to the last bits: of 40 starts moved by 1e-12 `main` reached a converged fit
/// without a gap from 32 with `libm::exp` and from 33 with the exponential from a table, and with
/// the closed forms as steps of their modes it was 48 and 50 of 60 (all 200 below −1209).
/// So three fits without one are asked for, from at most ten starts around omega × 0.98 that
/// differ by 1e-9: at a share of 0.8 fewer than three have a chance of 8e-5, at 0.1 one of 93 %.
/// Every one of them must end below the bound.
///
/// The gap this test is about is the cold re-solve scoring worse than the optimizer's EBEs
/// (#833), the trace a trapped basin leaves. On CI the final point also has one subject (7)
/// whose EBE the Sobol screen moves to a lower individual objective (#2013's notice, filed
/// under the same code). That is a per-subject second mode, reported at its lower EBE, not a
/// gap, so it is allowed.
///
/// The basin probe is owned end to end by `tests/ebe_basin_shift.rs` (a subset re-picked to
/// trap on both platforms) and by
/// `the_restart_chain_repeats_basin_shifts_and_stops_on_rejection_cap_or_stall`; this
/// test pins the fit's outcome. A basin-shift restart notice is allowed.
#[cfg(feature = "nn")]
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn the_warfarin_dcm_fit_converges_with_no_start_dependence_left() {
    use crate::types::WarningCode;
    let example = std::fs::read_to_string("examples/warfarin_dcm.ferx").expect("example");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("warfarin_dcm.ferx");
    let (mut clean, mut seen) = (0, Vec::new());
    for i in 0..10 {
        let factor = 0.98 * (1.0 + 1e-9 * f64::from(i));
        let src: String = example
            .lines()
            .map(|l| match l.trim_start().strip_prefix("omega ") {
                Some(decl) => {
                    let (name, value) = decl.split_once('~').expect("omega NAME ~ value");
                    let value: f64 =
                        value.split_whitespace().next().unwrap().parse().expect("value");
                    format!("  omega {name}~ {}\n", factor * value)
                }
                None => format!("{l}\n"),
            })
            .collect();
        std::fs::write(&path, src).expect("write model");
        let r = crate::fit_from_files(
            path.to_str().expect("utf-8 path"),
            Some("data/warfarin_dcm.csv"),
            None,
            None,
        )
        .expect("warfarin_dcm fits");
        assert!(
            r.ofv.is_finite() && r.ofv < -1190.0,
            "start {i}: OFV {} — measured −1219.092774 on Linux x86_64 (−231.5 was the bare \
             head's basin, −1154.59 unconverged the #2093 failure)",
            r.ofv
        );
        let gap = r.warnings_structured.iter().any(|w| {
            w.category == WarningCode::EbeStartDependent
                && !w.message.contains("Sobol screen (`inner_screen`)")
        });
        println!("start {i}: OFV {:.6}, converged {}, gap {gap}", r.ofv, r.converged);
        seen.push((r.ofv, r.converged, gap));
        clean += usize::from(r.converged && !gap);
        if clean == 3 {
            return;
        }
    }
    panic!("three converged fits with no start-dependence gap: {seen:?} (OFV, converged, gap)");
}

/// The restart chain (#2093): a basin-shift restart repeats while each one is adopted and
/// its own leg ends in a basin shift, at most `MAX_BASIN_RESTARTS` more; a rejected restart
/// ends the chain on the result it already had; a mid-descent stall's restart may be followed
/// by a basin-shift one, but a second stall is not restarted again.
#[test]
fn the_restart_chain_repeats_basin_shifts_and_stops_on_rejection_cap_or_stall() {
    use crate::estimation::outer_optimizer::{
        resolve_restart_chain, RestartCause, MAX_BASIN_RESTARTS,
    };
    use std::cell::Cell;
    let ofv = |x: &f64| *x;

    // Three basin shifts, then a clean leg: four legs, the last one reported.
    let calls = Cell::new(0);
    let legs = [
        (-20.0, Some(RestartCause::BasinShift), false),
        (-30.0, Some(RestartCause::BasinShift), false),
        (-40.0, None, false),
    ];
    let got = resolve_restart_chain(
        false,
        false,
        (-10.0, Some(RestartCause::BasinShift)),
        |_: &f64, c| {
            assert_eq!(c, RestartCause::BasinShift);
            let k = calls.get();
            calls.set(k + 1);
            legs[k]
        },
        ofv,
    );
    assert_eq!((got, calls.get()), (-40.0, 3));

    // Every leg traps again: the chain stops after the first restart plus the cap.
    let calls = Cell::new(0);
    let got = resolve_restart_chain(
        false,
        false,
        (0.0, Some(RestartCause::BasinShift)),
        |prev: &f64, _| {
            calls.set(calls.get() + 1);
            (prev - 1.0, Some(RestartCause::BasinShift), false)
        },
        ofv,
    );
    assert_eq!(calls.get(), 1 + MAX_BASIN_RESTARTS);
    assert_eq!(got, -((1 + MAX_BASIN_RESTARTS) as f64));

    // A restart that ends higher is rejected, and nothing is retried from it.
    let calls = Cell::new(0);
    let got = resolve_restart_chain(
        false,
        false,
        (-10.0, Some(RestartCause::BasinShift)),
        |_: &f64, _| {
            calls.set(calls.get() + 1);
            (-5.0, Some(RestartCause::BasinShift), false)
        },
        ofv,
    );
    assert_eq!((got, calls.get()), (-10.0, 1));

    // A mid-descent restart whose leg ends in a basin shift gets one basin restart…
    let causes = std::cell::RefCell::new(Vec::new());
    let got = resolve_restart_chain(
        false,
        false,
        (-10.0, Some(RestartCause::MidDescent)),
        |prev: &f64, c| {
            causes.borrow_mut().push(c);
            let next =
                if c == RestartCause::MidDescent { Some(RestartCause::BasinShift) } else { None };
            (prev - 1.0, next, false)
        },
        ofv,
    );
    assert_eq!(got, -12.0);
    assert_eq!(*causes.borrow(), vec![RestartCause::MidDescent, RestartCause::BasinShift]);

    // …but a second mid-descent stall is reported as a stall, not restarted again.
    let calls = Cell::new(0);
    let got = resolve_restart_chain(
        false,
        false,
        (-10.0, Some(RestartCause::MidDescent)),
        |prev: &f64, _| {
            calls.set(calls.get() + 1);
            (prev - 1.0, Some(RestartCause::MidDescent), false)
        },
        ofv,
    );
    assert_eq!((got, calls.get()), (-11.0, 1));
}

/// #2821 review r1: a mid-descent restart its start probe verified is adopted when it ties
/// the stalled leg, as a basin-shift restart is; an unverified one still needs a strictly
/// lower objective. The pair differs only in the verified flag, so it straddles the rule.
#[test]
fn a_verified_mid_descent_restart_is_adopted_on_a_tie() {
    use crate::estimation::outer_optimizer::{resolve_restart_chain, RestartCause};
    let ofv = |x: &(f64, &str)| x.0;
    let run = |verified: bool| {
        resolve_restart_chain(
            false,
            false,
            ((-10.0, "stalled"), Some(RestartCause::MidDescent)),
            |_: &(f64, &str), c| {
                assert_eq!(c, RestartCause::MidDescent);
                ((-10.0, "restart"), None, verified)
            },
            ofv,
        )
    };
    assert_eq!(run(true).1, "restart", "a verified tie is adopted");
    assert_eq!(run(false).1, "stalled", "an unverified tie is not");
    // Verified or not, a higher restart is never adopted.
    let got = resolve_restart_chain(
        false,
        false,
        ((-10.0, "stalled"), Some(RestartCause::MidDescent)),
        |_: &(f64, &str), _| ((-9.0, "restart"), None, true),
        ofv,
    );
    assert_eq!(got.1, "stalled");
}

/// Runs `f` on a one-thread pool and returns its result with the number of inner
/// multi-starts it entered (#2076). The counter is thread-local, so the pool must be
/// single-threaded for every solve to land on the thread that reads it.
fn count_multistarts<R: Send>(f: impl FnOnce() -> R + Send) -> (R, usize) {
    use crate::estimation::inner_optimizer::EBE_MULTISTARTS_STARTED;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(crate::FIT_RAYON_STACK_SIZE)
        .build()
        .unwrap();
    pool.install(|| {
        let m0 = EBE_MULTISTARTS_STARTED.with(|n| n.get());
        let r = f();
        (r, EBE_MULTISTARTS_STARTED.with(|n| n.get()) - m0)
    })
}

/// The `make_model` twin whose `TVV` never reaches the objective, so the flat-theta
/// pre-flight freezes it (as in `preflight_freezes_flat_theta`).
fn make_flat_tvv_model() -> CompiledModel {
    let mut model = make_model();
    model.pk_param_fn =
        Box::new(|theta: &[f64], eta: &[f64], _: &HashMap<String, f64>, _t: f64| {
            let mut p = PkParams::default();
            p.values[0] = theta[0] * eta[0].exp();
            p.values[1] = 50.0;
            p
        });
    model
}

/// #2076: the flat-theta pre-flight's cold solve and the optimizer's first evaluation are
/// the same EBE problem, so the first evaluation is seeded from the pre-flight's EBEs and
/// runs no multi-start of its own. Measured on the leg itself: the cold first evaluation
/// costs exactly the pre-flight's multi-starts, the seeded one none, and both reach the
/// same objective. The final cold re-solve multi-starts on both legs and cancels in the
/// difference.
#[test]
fn first_evaluation_seeded_from_preflight_skips_the_multistart() {
    use crate::types::{EstimationMethod, FitOptions, Optimizer};
    let model = make_model();
    let pop = make_population(4);
    let opts = FitOptions {
        method: EstimationMethod::Foce,
        optimizer: Optimizer::Bobyqa,
        outer_maxiter: 1,
        inner_restarts: 1,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let init = &model.default_params;
    let (preflight, pre) = count_multistarts(|| {
        freeze_flat_thetas(
            &model,
            &pop,
            init,
            &opts,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            false,
        )
    });
    assert!(preflight.frozen.is_none(), "every theta of make_model is live");
    let etas = preflight.etas.expect("the pre-flight solved");
    // The fixture must reach the gate: at least one multi-start per subject.
    assert!(
        pre >= pop.subjects.len(),
        "pre-flight ran {pre} multi-starts on {} subjects",
        pop.subjects.len()
    );
    let leg = |seed: Option<&PreflightModes>| {
        count_multistarts(|| {
            optimize_nlopt_once(
                &model,
                &pop,
                init,
                &opts,
                false,
                &OuterFdDeclineLog::new(pop.subjects.len()),
                None,
                seed,
                &[],
            )
            .0
        })
    };
    let (cold, cold_n) = leg(None);
    let (seeded, seeded_n) = leg(Some(&etas));
    assert_eq!(
        cold_n - seeded_n,
        pre,
        "the seeded first evaluation must skip exactly the pre-flight's multi-starts \
         (cold leg {cold_n}, seeded leg {seeded_n}, pre-flight {pre})"
    );
    assert!(cold.ofv.is_finite() && seeded.ofv.is_finite());
    assert!(
        (cold.ofv - seeded.ofv).abs() < 1e-6 * (1.0 + cold.ofv.abs()),
        "seeding moved the objective: cold {} vs seeded {}",
        cold.ofv,
        seeded.ofv
    );
}

/// One #2076 measurement: the flat-theta pre-flight on its own, `optimize_population`,
/// and the same optimizer run directly from a cold cache on the parameters
/// `optimize_population` hands it, each with the multi-starts it ran.
struct PreflightReuse {
    preflight: FlatThetaPreflight,
    pre_n: usize,
    fit_n: usize,
    cold_n: usize,
}

fn measure_preflight_reuse(
    model: &CompiledModel, pop: &Population, optimizer: Optimizer, inner_maxiter: usize,
) -> PreflightReuse {
    use crate::types::{EstimationMethod, FitOptions};
    let opts = FitOptions {
        method: EstimationMethod::Foce,
        optimizer,
        outer_maxiter: 1,
        inner_maxiter,
        inner_restarts: 1,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let declines = || OuterFdDeclineLog::new(pop.subjects.len());
    let (preflight, pre_n) = count_multistarts(|| {
        freeze_flat_thetas(model, pop, &model.default_params, &opts, &declines(), false)
    });
    let (fit, fit_n) =
        count_multistarts(|| optimize_population(model, pop, &model.default_params, &opts));
    assert!(fit.ofv.is_finite(), "{optimizer:?}: non-finite OFV");
    let init = preflight.frozen.as_ref().map_or(&model.default_params, |(p, _)| p);
    let cold_n = count_multistarts(|| match optimizer {
        Optimizer::Bobyqa => optimize_nlopt(model, pop, init, &opts, &declines(), None, &[]),
        Optimizer::Bfgs => optimize_bfgs(model, pop, init, &opts, &declines(), None),
        _ => crate::estimation::trust_region::optimize_trust_region(model, pop, init, &opts),
    })
    .1;
    assert!(
        pre_n >= pop.subjects.len(),
        "{optimizer:?}: the pre-flight must reach the multi-start gate ({pre_n})"
    );
    PreflightReuse { preflight, pre_n, fit_n, cold_n }
}

const REUSE_OPTIMIZERS: [Optimizer; 3] =
    [Optimizer::Bobyqa, Optimizer::Bfgs, Optimizer::TrustRegion];

/// #2076, both sides of the "same point" gate end to end, per optimizer family. With
/// nothing frozen the pre-flight's multi-starts stand in for the first evaluation's, so
/// the fit costs exactly the cold run; with a theta frozen the pre-flight's EBEs are
/// dropped, and the fit costs the pre-flight on top of the cold run.
#[test]
fn optimize_population_reuses_preflight_etas_only_when_nothing_is_frozen() {
    let pop = make_population(4);
    for optimizer in REUSE_OPTIMIZERS {
        let m = measure_preflight_reuse(&make_model(), &pop, optimizer, 200);
        assert!(m.preflight.frozen.is_none(), "every theta of make_model is live");
        assert!(m.preflight.etas.is_some(), "{optimizer:?}: seed withheld");
        assert_eq!(
            m.fit_n, m.cold_n,
            "{optimizer:?}: the first evaluation re-ran the multi-start \
             (pre-flight {}, fit {}, cold run {})",
            m.pre_n, m.fit_n, m.cold_n
        );

        let m = measure_preflight_reuse(&make_flat_tvv_model(), &pop, optimizer, 200);
        assert!(m.preflight.frozen.is_some(), "the flat TVV must be frozen");
        assert_eq!(
            m.fit_n,
            m.pre_n + m.cold_n,
            "{optimizer:?}: a frozen fit must solve its first evaluation cold \
             (pre-flight {}, fit {}, cold run {})",
            m.pre_n,
            m.fit_n,
            m.cold_n
        );
    }
}

/// #2076 review: a subject with no observations has the prior's mode, η̂ = 0 exactly,
/// which the value test alone reads as the cold placeholder. The pre-flight certifies it
/// as a mode (`InnerSolvePolicy::init_is_mode`), so the first evaluation does not re-scan
/// it either, and the fit still costs exactly the cold run.
#[test]
fn an_exactly_zero_preflight_mode_still_skips_the_first_eval_multistart() {
    let mut pop = make_population(4);
    let empty = &mut pop.subjects[3];
    empty.id = "EMPTY".into();
    empty.obs_times.clear();
    empty.observations.clear();
    empty.obs_cmts.clear();
    empty.cens.clear();
    empty.occasions.clear();
    for optimizer in REUSE_OPTIMIZERS {
        let m = measure_preflight_reuse(&make_model(), &pop, optimizer, 200);
        let etas = &m.preflight.etas.as_ref().expect("every subject converged").etas;
        assert!(
            etas[3].iter().all(|&v| v == 0.0),
            "fixture: the empty subject's mode must be exactly zero, got {:?}",
            etas[3]
        );
        assert!(
            etas[0].iter().any(|&v| v != 0.0),
            "fixture: an informed subject's mode must be nonzero"
        );
        assert_eq!(
            m.fit_n, m.cold_n,
            "{optimizer:?}: the zero-mode subject was re-scanned on the first evaluation \
             (pre-flight {}, fit {}, cold run {})",
            m.pre_n, m.fit_n, m.cold_n
        );
    }
}

/// `make_population(4)` with distinct ids and its last subject, `EMPTY`, stripped of every
/// observation, so its mode is exactly η = 0. Returns the population and an informed
/// subject's id.
fn population_with_an_empty_subject() -> (Population, String) {
    let mut pop = make_population(4);
    // `make_population` names every subject alike; the tests count per subject.
    for (i, s) in pop.subjects.iter_mut().enumerate() {
        s.id = format!("S{}", i + 1);
    }
    let empty = &mut pop.subjects[3];
    empty.id = "EMPTY".into();
    empty.obs_times.clear();
    empty.observations.clear();
    empty.obs_cmts.clear();
    empty.cens.clear();
    empty.occasions.clear();
    let informed = pop.subjects[0].id.clone();
    (pop, informed)
}

/// An EBE a solve returned as exactly zero — the prior mode of a subject with no
/// observations, or of an η the model never reads — is that subject's warm start like any
/// other: once one pass has solved it, the next pass does not run its cold multi-start
/// again. The value test alone reads it as the cold placeholder, so before the cache kind
/// ([`PrevEtas`]) every outer evaluation re-ran it: on `examples/mm_iv.ferx` with an inert
/// `ETA_DUMMY` as the only η, 920 multi-starts against 60.
///
/// Per driver, from a cold cache: the empty subject is multi-started exactly as often as
/// an informed one, whose nonzero mode is warm after its first solve. The straddle: the
/// empty subject is solved more often than that, so the old behaviour (a multi-start at
/// every solve) cannot pass.
#[test]
fn an_exactly_zero_solved_ebe_is_not_multistarted_at_every_evaluation() {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use crate::types::{EstimationMethod, FitOptions};
    let (pop, informed) = population_with_an_empty_subject();
    let model = make_model();
    let init = &model.default_params;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(crate::FIT_RAYON_STACK_SIZE)
        .build()
        .unwrap();
    for (label, optimizer, method) in [
        ("nlopt bobyqa", Optimizer::Bobyqa, EstimationMethod::Foce),
        ("nlopt slsqp", Optimizer::Slsqp, EstimationMethod::Foce),
        ("built-in bfgs", Optimizer::Bfgs, EstimationMethod::Foce),
        ("trust region", Optimizer::TrustRegion, EstimationMethod::Foce),
        ("gauss-newton", Optimizer::Bobyqa, EstimationMethod::FoceGn),
    ] {
        let opts = FitOptions {
            method,
            optimizer,
            outer_maxiter: 4,
            inner_restarts: 1,
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let declines = OuterFdDeclineLog::new(pop.subjects.len());
        let (ofv, rec) = pool.install(|| {
            record_inner_solves(|| {
                match (method, optimizer) {
                    (EstimationMethod::FoceGn, _) => {
                        crate::estimation::gauss_newton::run_foce_gn(&model, &pop, init, &opts)
                    }
                    (_, Optimizer::Bfgs) => {
                        optimize_bfgs(&model, &pop, init, &opts, &declines, None)
                    }
                    (_, Optimizer::TrustRegion) => {
                        crate::estimation::trust_region::optimize_trust_region(
                            &model, &pop, init, &opts,
                        )
                    }
                    _ => optimize_nlopt(&model, &pop, init, &opts, &declines, None, &[]),
                }
                .ofv
            })
        });
        assert!(ofv.is_finite(), "{label}: OFV {ofv}");
        let count =
            |ids: &mut dyn Iterator<Item = &String>, id: &str| ids.filter(|s| *s == id).count();
        let (ms_empty, ms_informed) = (
            count(&mut rec.multistarts.iter(), "EMPTY"),
            count(&mut rec.multistarts.iter(), &informed),
        );
        let solves_empty = count(&mut rec.solve_tols.iter().map(|(id, _)| id), "EMPTY");
        assert!(ms_informed >= 1, "{label}: fixture must reach the multi-start gate");
        assert!(
            solves_empty > ms_informed,
            "{label}: fixture must solve the empty subject warm at least once \
             ({solves_empty} solves, {ms_informed} cold passes)"
        );
        assert_eq!(
            ms_empty, ms_informed,
            "{label}: the exactly-zero EBE was multi-started as a cold start \
             ({ms_empty} times, the informed subject {ms_informed}, in {solves_empty} solves)"
        );
    }
}

/// #2682's warm re-solve of a guard-rejected start swaps the cache to the cold solve's modes
/// and back, and the cache kind ([`PrevEtas`]) has to travel with it, in both directions:
///
/// - **in:** the re-solve reads its start as `Solved`, so the empty subject's exactly-zero
///   mode is warm there like an informed subject's nonzero one. Kept as the cold
///   `Placeholder`, the re-solve multi-starts the empty subject once more than the informed
///   one (measured 6 vs 5 accepted, 21 vs 20 rejected; Linux x86_64);
/// - **out:** the cold solve's cache is restored as `Placeholder`. Left `Solved`, every later
///   evaluation of a start that stays rejected — still at the zero fill, since nothing was
///   adopted — takes the zeros for a solve's modes and skips its cold multi-start: measured 2
///   multi-starts of the informed subject in 29 solves, against 20 restored.
///
/// Two fixtures on the same population, `max_unconverged_frac = 0`: at `inner_maxiter = 1`
/// the re-solve converges the start and is accepted, at `0` it stays rejected.
#[test]
fn the_start_warm_resolve_carries_the_cache_kind_both_ways() {
    use crate::estimation::inner_optimizer::{record_inner_solves, InnerLoopStats};
    use crate::types::FitOptions;
    let (pop, informed) = population_with_an_empty_subject();
    let n_subj = pop.subjects.len();
    let model = make_model();
    let init = &model.default_params;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(crate::FIT_RAYON_STACK_SIZE)
        .build()
        .unwrap();
    let fit = |inner_maxiter: usize| {
        let opts = FitOptions {
            outer_maxiter: 1,
            inner_maxiter,
            max_unconverged_frac: 0.0,
            inner_restarts: 1,
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let declines = OuterFdDeclineLog::new(n_subj);
        // The #2709 stop would leave a rejected pass's later subjects unsolved: switched off
        // inside the pool, where the objective runs.
        let (r, rec) = pool.install(|| {
            GUARD_STOP_DISABLED.with(|c| c.set(true));
            let out = record_inner_solves(|| {
                optimize_nlopt(&model, &pop, init, &opts, &declines, None, &[])
            });
            GUARD_STOP_DISABLED.with(|c| c.set(false));
            out
        });
        let start = r.start_eval.expect("the unprofiled loop records its start");
        let ms = |id: &str| rec.multistarts.iter().filter(|s| *s == id).count();
        let solves_of = |id: &str| rec.solve_tols.iter().filter(|(i, _)| i == id).count();
        // `multistarts` and `solve_tols` are pushed from the rayon worker that ran the solve,
        // and `record_inner_solves` sees only the recording thread's, so a pass spread over
        // several workers records a subset — per subject, by scheduling. Measured on this
        // 4-subject fixture: at one thread every subject records 218 solves, at two threads
        // two of them record 0, at four threads 4 / 218 / 8 / 5. The pool above is one thread
        // so the recording is complete, and this asserts that rather than trusting it: a
        // partial recording would otherwise read as a difference in multi-starts and send the
        // next reader after a defect that is not there (#2691 CI).
        let counts: Vec<(String, usize, usize)> =
            pop.subjects.iter().map(|s| (s.id.clone(), solves_of(&s.id), ms(&s.id))).collect();
        let complete = counts.iter().all(|(_, n, _)| *n == counts[0].1);
        assert!(
            complete,
            "the recording is incomplete, so its per-subject counts cannot be compared: \
             (id, solves, multi-starts) = {counts:?}. Every subject must record the same \
             number of solves; `record_inner_solves` keeps only the recording thread's."
        );
        // Per pass, the multi-starts of each subject (#2691 CI trace): the property is
        // per-pass — a solved zero mode is not multi-started where a nonzero one is taken as
        // warm — and counting over the whole fit hides which pass broke it. `multistart_passes`
        // is parallel to `multistarts`.
        let per_pass = |id: &str| -> std::collections::BTreeMap<Option<usize>, usize> {
            let mut m = std::collections::BTreeMap::new();
            for (s, p) in rec.multistarts.iter().zip(&rec.multistart_passes) {
                if s == id {
                    *m.entry(*p).or_insert(0) += 1;
                }
            }
            m
        };
        let empty_by_pass = per_pass("EMPTY");
        let informed_by_pass = per_pass(&informed);
        // Every pass, not a chosen few: a pass either starts cold (every subject at the zero
        // placeholder, so both are multi-started alike) or from modes an earlier pass returned
        // (so neither is), and a pass where EMPTY alone is multi-started has read its
        // exactly-zero mode as the placeholder. How many passes a fit runs differs by platform
        // (#1688, CI 219 against 218 locally), which is why this is asked per pass and not as
        // a count over the fit. CI's pass 210 was such a pass: the final solve seeded from the
        // incumbent's modes, which carried no kind (#2691 review row 1) and runs only when
        // the cold final solve misses the incumbent.
        let offending: Vec<(Option<usize>, usize, usize)> = empty_by_pass
            .keys()
            .chain(informed_by_pass.keys())
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|p| {
                (
                    p,
                    empty_by_pass.get(&p).copied().unwrap_or(0),
                    informed_by_pass.get(&p).copied().unwrap_or(0),
                )
            })
            .filter(|&(_, e, i)| e > i)
            .collect();
        (start, ms("EMPTY"), ms(&informed), solves_of(&informed), counts, offending)
    };

    let (start, _ms_empty, ms_informed, _, counts, offending) = fit(1);
    assert!(
        !start.guard_rejected && start.warm_rescored_from.is_some_and(|n| n > 0),
        "fixture: the cold start must be rejected and its warm re-solve accepted: {start:?}"
    );
    assert!(ms_informed >= 1, "fixture must reach the multi-start gate");
    // Per pass, not over the whole fit: the property — the exactly-zero mode is never
    // multi-started on a pass where an informed subject's nonzero mode is taken as warm — is a
    // per-pass one, and a count over the fit mixes passes whose number differs by platform
    // (#1688). `offending` is the passes where EMPTY exceeds the informed subject. Mutation A
    // (the re-solve reads `Placeholder`) makes EMPTY cold on the re-solve pass, which lands
    // there.
    assert!(
        offending.is_empty(),
        "accepted re-solve: on (pass, EMPTY, informed) = {offending:?} the exactly-zero mode was \
         multi-started as a cold start where the informed subject's was taken as warm; \
         (id, solves, multi-starts) = {counts:?}"
    );

    let (start, _ms_empty, ms_informed, solves, counts, offending) = fit(0);
    let cold = InnerLoopStats {
        n_unconverged: start.n_unconverged,
        n_start_rejected: start.n_start_rejected,
        ..Default::default()
    };
    assert!(
        start.guard_rejected
            && start.warm_rescored_from.is_none()
            && start.ofv.is_finite()
            && wants_start_warm_rescore(&cold, n_subj, start.ofv, 0.0),
        "fixture: the start must earn the warm re-solve and stay rejected after it: {start:?}"
    );
    assert!(
        offending.is_empty(),
        "rejected re-solve: on (pass, EMPTY, informed) = {offending:?} the exactly-zero mode was \
         multi-started as a cold start where the informed subject's was taken as warm; \
         (id, solves, multi-starts) = {counts:?}"
    );
    assert!(
        2 * ms_informed > solves,
        "rejected start: the zero fill was restored as a solve's modes, so later evaluations \
         skipped their cold multi-start ({ms_informed} multi-starts in {solves} solves)"
    );
}

/// `restart_from_modes` is the one place a cold incumbent's and a verification leg's held
/// modes enter the cache, and it has to label them: `Solved` with the modes, or an
/// exactly-zero one among them is multi-started at the next evaluation while the nonzero
/// ones are warm (#2691 review row 3). Without modes, or with a count that is not one per
/// subject, the start is the cold placeholder and must say so, or the next evaluation
/// skips the multi-start a cold start owes.
#[test]
fn a_restart_from_held_modes_labels_the_cache() {
    let xs = vec![0.1, 0.2, 0.3];
    let state_with_a_solved_cache = || {
        let mut state = new_nlopt_state(2, 2, &xs, SalvageGuardPolicy::Off);
        state.cached_etas = vec![DVector::from_element(2, 0.3); 2];
        state.cached_etas_kind = PrevEtas::Solved;
        state
    };
    // Subject 1's held mode is exactly zero: the case the label exists for.
    let held = vec![DVector::from_element(2, -0.5), DVector::zeros(2)];

    let mut state = state_with_a_solved_cache();
    state.restart_from_modes(Some((held.clone(), vec![true, false])));
    assert_eq!(state.cached_etas, held);
    assert_eq!(state.kappa_seeded, [true, false], "the seeds come with the modes, not their width");
    assert_eq!(state.cached_etas_kind, PrevEtas::Solved);

    for (label, modes) in [("none", None), ("one subject short", Some(held[..1].to_vec()))] {
        let mut state = state_with_a_solved_cache();
        state.kappa_seeded = vec![true; 2];
        state.restart_from_modes(modes.map(|m| (m, vec![true; 2])));
        assert!(state.kappa_seeded.is_empty(), "{label}: a cold start holds no seed");
        assert!(
            state.cached_etas.iter().all(|e| e.iter().all(|&v| v == 0.0)),
            "{label}: a cold start is the zero placeholder, got {:?}",
            state.cached_etas
        );
        assert_eq!(state.cached_etas.len(), 2, "{label}: one start per subject");
        assert_eq!(state.cached_etas_kind, PrevEtas::Placeholder, "{label}");
    }
}

/// A final solve seeded from modes an earlier pass returned ([`best_final_candidate`]'s, the
/// trust region's readout) takes an exactly-zero one among them as warm, like the nonzero
/// ones beside it: no subject is multi-started. Unlabelled, the seed read as the cold
/// placeholder and `EMPTY` alone was multi-started (#2691 review row 1) — one pass, and only
/// on a fit whose cold final solve missed the incumbent, which is why it showed as one extra
/// multi-start on one platform. The straddle: the cold solve of the same fixture does
/// multi-start both subjects, so the gate is reachable here.
#[test]
fn a_seeded_final_solve_takes_an_exactly_zero_mode_as_warm() {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use crate::types::FitOptions;
    let (pop, informed) = population_with_an_empty_subject();
    let model = make_model();
    let params = &model.default_params;
    let opts = FitOptions { inner_restarts: 1, verbose: false, ..FitOptions::default() };
    let mu_k = compute_mu_k(&model, &params.theta, opts.mu_referencing);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(crate::FIT_RAYON_STACK_SIZE)
        .build()
        .unwrap();
    let solve = |seed: Option<&[DVector<f64>]>| {
        pool.install(|| {
            record_inner_solves(|| final_inner_solve(&model, &pop, params, &mu_k, seed, &opts))
        })
    };

    let (cold, cold_rec) = solve(None);
    assert!(
        cold.etas[3].iter().all(|&v| v == 0.0) && cold.etas[0].iter().any(|&v| v != 0.0),
        "fixture: the empty subject's mode must be exactly zero and an informed one's not: \
         {:?} / {:?}",
        cold.etas[3],
        cold.etas[0]
    );
    for id in ["EMPTY", informed.as_str()] {
        assert!(
            cold_rec.multistarts.iter().any(|s| s == id),
            "fixture: the cold solve must multi-start {id}, got {:?}",
            cold_rec.multistarts
        );
    }

    let (_, seeded_rec) = solve(Some(&cold.etas));
    assert_eq!(
        seeded_rec.solve_tols.len(),
        pop.subjects.len(),
        "the seeded pass must solve every subject on the recording thread"
    );
    assert!(
        seeded_rec.multistarts.is_empty(),
        "a final solve seeded from a solve's modes multi-started {:?}",
        seeded_rec.multistarts
    );
}

/// The two re-solving FD stencils warm every probe from the modes the gradient is taken at,
/// so an exactly-zero mode among them is no cold start either: no probe multi-starts any
/// subject. Both `2·n_free` probes deep — the reconverged gradient at every outer
/// evaluation of an IOV or TTE model, the reporting one once per derivative-free fit.
#[test]
fn the_fd_stencils_take_an_exactly_zero_mode_as_warm() {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use crate::types::FitOptions;
    let (pop, _) = population_with_an_empty_subject();
    let model = make_model();
    let init = &model.default_params;
    let opts = FitOptions { inner_restarts: 1, ..FitOptions::default() };
    let PackedStart { packed: x, bounds, .. } = pack_with_bounds(init);
    let params = unpack_params(&x, init);
    let mu_k = compute_mu_k(&model, &params.theta, opts.mu_referencing);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(crate::FIT_RAYON_STACK_SIZE)
        .build()
        .unwrap();
    let (ehs, _, _, kappas) = pool.install(|| {
        run_inner_loop_warm_seeded(
            &model,
            &pop,
            &params,
            opts.inner_maxiter,
            opts.inner_tol,
            None,
            Some(&mu_k),
            opts.min_obs_for_convergence_check as usize,
            opts.inner_restarts,
            InnerHessianSeed::for_options(&opts),
            &opts,
            PrevEtas::Placeholder,
        )
    });
    assert!(
        ehs[3].iter().all(|&v| v == 0.0) && ehs[0].iter().any(|&v| v != 0.0),
        "fixture: the empty subject's mode is exactly zero, an informed one's is not"
    );
    let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(&model, &pop, &opts);
    let priors = build_prior_set(&model, init);
    for label in ["reconverged_fd_gradient", "reporting_fd_gradient"] {
        let (g, rec) = pool.install(|| {
            record_inner_solves(|| match label {
                "reconverged_fd_gradient" => {
                    reconverged_fd_gradient(&x, init, &model, &pop, &ehs, &kappas, &bounds, &opts)
                }
                _ => reporting_fd_gradient(
                    &x, init, &model, &pop, &ehs, &kappas, &bounds, &opts, &nn_reg, &priors,
                ),
            })
        });
        assert!(g.iter().all(|v| v.is_finite()), "{label}: gradient {g:?}");
        let empty_solves = rec.solve_tols.iter().filter(|(id, _)| id == "EMPTY").count();
        assert!(
            empty_solves >= 2,
            "{label}: fixture must re-solve the empty subject ({empty_solves} solves)"
        );
        assert!(
            rec.multistarts.is_empty(),
            "{label}: a probe warm from the modes ran a cold multi-start: {:?}",
            rec.multistarts
        );
    }
}

/// #2076 review: a pre-flight subject that exhausts `inner_maxiter` stopped on a partial
/// descent, not a mode. Handing it over would make the first evaluation warm — no second
/// Hessian metric, no multi-start, a fresh iteration budget — and change the first
/// objective. So the pre-flight withholds every EBE, and the fit pays the pre-flight on
/// top of the cold run, as before #2076. The converged side of the same gate is
/// `optimize_population_reuses_preflight_etas_only_when_nothing_is_frozen`.
#[test]
fn an_unconverged_preflight_hands_no_etas_to_the_first_evaluation() {
    let pop = make_population(4);
    for optimizer in REUSE_OPTIMIZERS {
        let m = measure_preflight_reuse(&make_model(), &pop, optimizer, 1);
        assert!(m.preflight.frozen.is_none());
        assert!(
            m.preflight.etas.is_none(),
            "{optimizer:?}: an unconverged pre-flight must not seed the first evaluation"
        );
        assert_eq!(
            m.fit_n,
            m.pre_n + m.cold_n,
            "{optimizer:?}: the first evaluation must solve cold \
             (pre-flight {}, fit {}, cold run {})",
            m.pre_n,
            m.fit_n,
            m.cold_n
        );
    }
}

// ── #2217: the pre-flight hands an IOV subject's whole mode (η̂, κ̂) ──────

/// The pre-flight's cold solve, repeated outside it at the same packed, clamped start.
struct PreflightStart {
    params: ModelParameters,
    mu_k: Vec<f64>,
    /// Each subject's `η̂`.
    ehs: Vec<DVector<f64>>,
    /// Each subject's per-cell `κ̂` (empty for a subject with no κ).
    kappas: Vec<Vec<DVector<f64>>>,
}

fn preflight_start_modes(
    model: &CompiledModel, pop: &Population, opts: &FitOptions,
) -> PreflightStart {
    let PackedStart { packed: mut x, bounds, .. } = pack_with_bounds(&model.default_params);
    clamp_to_bounds(&mut x, &bounds);
    let params = unpack_params(&x, &model.default_params);
    let mu_k = compute_mu_k(model, &params.theta, opts.mu_referencing);
    let cold = vec![DVector::zeros(model.n_eta); pop.subjects.len()];
    let (ehs, _, _, kappas) = on_one_thread(|| {
        run_inner_loop_warm_seeded(
            model,
            pop,
            &params,
            opts.inner_maxiter,
            opts.inner_tol,
            Some(&cold),
            Some(&mu_k),
            opts.min_obs_for_convergence_check as usize,
            opts.inner_restarts,
            InnerHessianSeed::for_options(opts),
            opts,
            PrevEtas::Placeholder,
        )
    });
    PreflightStart { params, mu_k, ehs, kappas }
}

/// How [`assert_first_eval_starts_at_preflight_mode`] reaches the first evaluation.
enum FirstEval {
    /// `optimize_population` end to end: the pre-flight, the hand-over, the optimizer.
    ThroughOptimizer,
    /// The pre-flight, then the first evaluation's own call with its EBEs certified — for
    /// a fixture whose objective is too slow in debug for a whole optimizer leg.
    Direct,
}

/// #2217: the first outer evaluation's start for every IOV subject is the pre-flight's
/// (η̂, κ̂), bit for bit. Before the fix the κ block was 0.
fn assert_first_eval_starts_at_preflight_mode(
    label: &str, (model, pop, opts): (CompiledModel, Population, FitOptions), first_eval: FirstEval,
) {
    use crate::estimation::inner_optimizer::record_inner_solves;
    let PreflightStart { params, mu_k, ehs, kappas } = preflight_start_modes(&model, &pop, &opts);
    // The fixture must make a dropped κ̂ visible: κ = 0 has to differ from the mode.
    assert!(
        kappas.iter().flatten().flatten().any(|&v| v != 0.0),
        "{label}: fixture: every κ̂ is 0, so a dropped κ block cannot show"
    );
    let starts = on_one_thread(|| {
        record_inner_solves(|| match first_eval {
            FirstEval::ThroughOptimizer => {
                let fit = optimize_population(&model, &pop, &model.default_params, &opts);
                assert!(fit.ofv.is_finite(), "{label}: OFV {}", fit.ofv);
            }
            FirstEval::Direct => {
                let declines = OuterFdDeclineLog::new(pop.subjects.len());
                let etas = freeze_flat_thetas(
                    &model,
                    &pop,
                    &model.default_params,
                    &opts,
                    &declines,
                    false,
                )
                .etas
                .unwrap_or_else(|| panic!("{label}: every subject converged"))
                .etas;
                let nll = run_inner_loop_and_nll_prepared(
                    &model,
                    &pop,
                    &params,
                    &opts,
                    Some(&etas),
                    None,
                    Some(&mu_k),
                    None,
                    None,
                    PrevEtas::ModesHere,
                    None,
                    None,
                )
                .4;
                assert!(nll.is_finite(), "{label}: NLL {nll}");
            }
        })
        .1
        .starts
    });
    let mut n_iov = 0;
    for (i, subject) in pop.subjects.iter().enumerate() {
        let mine: Vec<_> =
            starts.iter().filter(|s| s.certified && s.subject == subject.id).collect();
        if kappas[i].is_empty() {
            assert!(mine.is_empty(), "{label}: subject {} has no κ", subject.id);
            continue;
        }
        n_iov += 1;
        assert_eq!(
            mine.len(),
            1,
            "{label}: subject {}: expected one certified start (the first evaluation's)",
            subject.id
        );
        let (psi, mu, cells) = (&mine[0].psi, &mine[0].mu, &mine[0].kappas);
        let want_psi: Vec<u64> = ehs[i].iter().zip(mu).map(|(e, m)| (e + m).to_bits()).collect();
        let got_psi: Vec<u64> = psi.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            got_psi, want_psi,
            "{label}: subject {}: η block of the first evaluation's start {psi:?} is not the \
             pre-flight's η̂ {:?} + μ {mu:?}",
            subject.id, ehs[i]
        );
        let want: Vec<Vec<u64>> =
            kappas[i].iter().map(|c| c.iter().map(|v| v.to_bits()).collect()).collect();
        let got: Vec<Vec<u64>> =
            cells.iter().map(|c| c.iter().map(|v| v.to_bits()).collect()).collect();
        assert_eq!(
            got, want,
            "{label}: subject {}: κ block of the first evaluation's start {cells:?} is not the \
             pre-flight's κ̂ {:?}",
            subject.id, kappas[i]
        );
    }
    assert!(n_iov > 0, "{label}: fixture has no IOV subject");
}

#[test]
fn first_eval_starts_at_preflight_iov_mode_one_level() {
    assert_first_eval_starts_at_preflight_mode(
        "warfarin_iov",
        warfarin_iov_fixture(),
        FirstEval::ThroughOptimizer,
    );
}

#[test]
fn first_eval_starts_at_preflight_iov_mode_nested_levels() {
    assert_first_eval_starts_at_preflight_mode(
        "nested_levels_3",
        nested_levels_fixture(),
        FirstEval::ThroughOptimizer,
    );
}

#[test]
fn first_eval_starts_at_preflight_iov_mode_kappa_correlation() {
    assert_first_eval_starts_at_preflight_mode(
        "warfarin_iov ar1",
        kappa_correlation_fixture(),
        FirstEval::Direct,
    );
}

/// #2217, both sides of the "subject has κ cells" gate in one test: an IOV subject's
/// pre-flight entry is `η̂` then every cell's `κ̂`; a subject with no κ — the no-occasion
/// subject of an IOV model, and every subject of a model with no kappa — is its `η̂`
/// alone, bit for bit as before.
#[test]
fn preflight_etas_stack_kappa_only_for_subjects_with_kappa_cells() {
    let preflight = |model: &CompiledModel, pop: &Population, opts: &FitOptions| {
        let declines = OuterFdDeclineLog::new(pop.subjects.len());
        on_one_thread(|| {
            freeze_flat_thetas(model, pop, &model.default_params, opts, &declines, false)
                .etas
                .map(|m| m.etas)
        })
    };
    let bits = |v: &DVector<f64>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    // The expected side re-runs the pre-flight's solve with a copy of its inner policy, so
    // a legitimate change to that policy also reddens this test.
    const POLICY_NOTE: &str = "(or the pre-flight's inner policy no longer matches \
                               `preflight_start_modes`)";

    let (model, pop, opts) = warfarin_iov_fixture();
    let PreflightStart { ehs, kappas, .. } = preflight_start_modes(&model, &pop, &opts);
    let got = preflight(&model, &pop, &opts).expect("warfarin_iov: every subject converged");
    let (mut with_kappa, mut without) = (0, 0);
    for (i, s) in pop.subjects.iter().enumerate() {
        let want: Vec<u64> =
            ehs[i].iter().chain(kappas[i].iter().flatten()).map(|x| x.to_bits()).collect();
        if kappas[i].is_empty() {
            without += 1;
        } else {
            with_kappa += 1;
        }
        assert_eq!(
            bits(&got[i]),
            want,
            "warfarin_iov: subject {} ({} κ cells): pre-flight entry is not (η̂, κ̂) \
             {POLICY_NOTE}",
            s.id,
            kappas[i].len()
        );
    }
    assert!(
        with_kappa > 0 && without == 1,
        "fixture: needs IOV subjects ({with_kappa}) and the one no-occasion subject ({without})"
    );

    let (model, pop, opts) =
        load_iov_fixture(include_str!("../../examples/warfarin.ferx"), "data/warfarin.csv", 3);
    assert_eq!(model.n_kappa, 0, "fixture: warfarin has no kappa");
    let PreflightStart { ehs, .. } = preflight_start_modes(&model, &pop, &opts);
    let got = preflight(&model, &pop, &opts).expect("warfarin: every subject converged");
    for (i, s) in pop.subjects.iter().enumerate() {
        assert_eq!(
            bits(&got[i]),
            bits(&ehs[i]),
            "warfarin (no kappa): subject {}: pre-flight entry is not η̂ alone {POLICY_NOTE}",
            s.id
        );
    }
}

// ── identity_theta_scales: near-zero identity-packed θ (#2159) ───────────

/// A fake objective, quadratic in each θ separately: `f = base + w·k·(v − m)²` minus
/// its value at the start, with `k` a replication factor. Its Newton step from the
/// three probes is exact, so the decision is pinned without solver noise.
fn quadratic_probe(
    theta: &[f64], minimizers: &[f64], weight: f64, k: f64, base: f64,
) -> impl Fn(usize, f64) -> f64 {
    let theta = theta.to_vec();
    let minimizers = minimizers.to_vec();
    move |i, v| {
        let m = minimizers[i];
        base + k * weight * ((v - m).powi(2) - (theta[i] - m).powi(2))
    }
}

/// The candidate filter and the decision. θ in order: `[TVCL 0.2 (log-packed),
/// NEAR 1e-5 (minimizer 7.74e-6), FAR 0.001 (minimizer 0.65), HELD 1e-5, ZERO 0,
/// AT_GATE 0.1, NEG_NEAR -2e-3 (minimizer -3e-3), NEG_FAR -0.05 (minimizer 2.0)]`.
///
/// `NEAR` and `NEG_NEAR` have their minimizers within a few `|θ₀|` (0.23 and 0.5), so
/// only they are scaled, by `|θ₀|` (the `abs` pinned by `NEG_NEAR`). `FAR` (649 `|θ₀|`)
/// and `NEG_FAR` (41) keep scale 1. Each candidate is probed at `θ₀ ∓ ½|θ₀|`, lower
/// point first;
/// `TVCL`, `HELD`, `ZERO` and `AT_GATE` are never probed.
#[test]
fn identity_theta_scales_scales_a_theta_whose_minimizer_is_within_its_own_size() {
    let theta = [0.2, 1e-5, 0.001, 1e-5, 0.0, 0.1, -2e-3, -0.05];
    let minimizers = [f64::NAN, 7.74e-6, 0.65, f64::NAN, f64::NAN, f64::NAN, -3e-3, 2.0];
    let lower = [0.001, -5e-4, -5.0, -5e-4, -1.0, -1.0, -1.0, -5.0];
    let upper = [10.0, 5e-4, 5.0, 5e-4, 1.0, 1.0, 1.0, 5.0];
    // Weight 1e12: halving `NEAR` costs 25 OFV units, well above the noise floor.
    let f = quadratic_probe(&theta, &minimizers, 1e12, 1.0, -180.0);
    let mut probed = Vec::new();
    let got = identity_theta_scales(
        &theta,
        &lower,
        &upper,
        |i| i == 3,
        || -180.0,
        |_| None,
        |_, _| true,
        |i, v| {
            probed.push((i, v));
            f(i, v)
        },
    );
    assert_eq!(got, vec![(1, 1e-5), (6, 2e-3)]);
    let want = [
        (1, 0.5e-5),
        (1, 1.5e-5),
        (2, 0.0005),
        (2, 0.0015),
        (6, -3e-3),
        (6, -1e-3),
        (7, -0.075),
        (7, -0.025),
    ];
    assert_eq!(probed.len(), want.len(), "{probed:?}");
    for ((i, v), (wi, wv)) in probed.iter().zip(want) {
        assert_eq!(*i, wi);
        assert!((v - wv).abs() <= 1e-12 * wv.abs(), "θ{i}: probed {v:e}, want {wv:e}");
    }
}

/// The exact arm makes the probes' decision from `(f′, f″)` at θ₀ and never probes: for a
/// quadratic the Newton step is the minimizer's distance (9.9 vs 10.1 |θ₀| either side of
/// the bar), the curvature floor is the probes' second difference `f″·δ²` with δ = ½|θ₀|,
/// and a non-finite or wrongly sized answer falls back to the probes.
#[test]
fn identity_theta_scales_exact_arm() {
    let never = |_: usize, _: f64| -> f64 { panic!("the exact arm probed") };
    // The decision and how many held-EBE feasibility checks it ran; `wall` is the probe
    // point (if any) whose move the optimizer could not take.
    let decide_with = |g: f64, h: f64, wall: Option<f64>| {
        let mut checks = 0;
        let got = identity_theta_scales(
            &[1e-3],
            &[-1.0],
            &[1.0],
            |_| false,
            || 50.0,
            |c: &[usize]| {
                assert_eq!(c, [0]);
                Some(vec![(g, h)])
            },
            |_, v| {
                checks += 1;
                wall.is_none_or(|w| (v - w).abs() > 1e-15)
            },
            never,
        );
        (got, checks)
    };
    let decide = |g: f64, h: f64| decide_with(g, h, None).0;
    // f = w(θ − m)²: f′(θ₀) = 2w(θ₀ − m), f″ = 2w.
    let w = 1e6;
    let at = |m: f64| decide(2.0 * w * (1e-3 - m), 2.0 * w);
    assert_eq!(at(1e-3 + 9.9e-3), vec![(0, 1e-3)], "within the bar");
    assert_eq!(at(1e-3 - 9.9e-3), vec![(0, 1e-3)], "either side of θ₀");
    assert_eq!(at(1e-3 + 10.1e-3), vec![], "past the bar");
    // δ = 5e-4, so f″·δ² = f″·2.5e-7 against the floor 1e-6·51 = 5.1e-5: f″ = 204.
    assert_eq!(decide(0.0, 205.0), vec![(0, 1e-3)], "just above the floor");
    assert_eq!(decide(0.0, 203.0), vec![], "just below the floor");
    assert_eq!(decide(0.0, -1e6), vec![], "negative curvature keeps the unit scale");
    // The infeasible-move arm (#2291 review): a θ the derivatives leave on the unit scale is
    // scaled when either probe point is a move the optimizer cannot take — checked with the
    // EBEs held, at both points, and only for a θ the derivatives did not already scale.
    for wall in [0.5e-3, 1.5e-3] {
        assert_eq!(
            decide_with(0.0, 203.0, Some(wall)).0,
            vec![(0, 1e-3)],
            "flat, wall at {wall:e}"
        );
        assert_eq!(
            decide_with(0.0, -1e6, Some(wall)).0,
            vec![(0, 1e-3)],
            "negative curvature, wall at {wall:e}"
        );
    }
    assert_eq!(decide_with(0.0, 203.0, None), (vec![], 2), "feasible: unit, two checks");
    assert_eq!(
        decide_with(0.0, 205.0, Some(1.5e-3)),
        (vec![(0, 1e-3)], 0),
        "scaled by the derivatives: no check"
    );
    // A free θ whose bounds coincide is no candidate: its neighbour is still decided by the
    // exact arm, which is asked about the neighbour alone (#3689 review).
    let pinned = identity_theta_scales(
        &[-0.01, 1e-3],
        &[-0.01, -1.0],
        &[-0.01, 1.0],
        |_| false,
        || 50.0,
        |c: &[usize]| {
            assert_eq!(c, [1]);
            Some(vec![(0.0, 205.0)])
        },
        |_, _| true,
        never,
    );
    assert_eq!(pinned, vec![(1, 1e-3)]);
    // Falls back to the probes: a quadratic with its minimizer at θ₀ is scaled.
    let f = quadratic_probe(&[1e-3], &[1e-3], 1e6, 1.0, 50.0);
    for (label, answer) in [
        ("non-finite", Some(vec![(f64::NAN, 1.0)])),
        ("wrong length", Some(vec![])),
        ("unavailable", None),
    ] {
        let mut probes = 0;
        let got = identity_theta_scales(
            &[1e-3],
            &[-1.0],
            &[1.0],
            |_| false,
            || 50.0,
            |_: &[usize]| answer.clone(),
            |_, _| panic!("the probe route checks feasibility itself"),
            |i, v| {
                probes += 1;
                f(i, v)
            },
        );
        assert_eq!(got, vec![(0, 1e-3)], "{label}");
        assert_eq!(probes, 2, "{label}");
    }
}

/// The decision's edges, on one candidate θ₀ = 1e-3 in `(-1, 1)`.
#[test]
fn identity_theta_scales_edges() {
    let decide = |minimizer: f64| {
        let f = quadratic_probe(&[1e-3], &[minimizer], 1e6, 1.0, 50.0);
        identity_theta_scales(
            &[1e-3],
            &[-1.0],
            &[1.0],
            |_| false,
            || 50.0,
            |_| None,
            |_, _| true,
            f,
        )
    };
    // The predicted step is the exact distance for a quadratic: 9.9 vs 10.1 |θ₀|.
    assert_eq!(decide(1e-3 + 9.9e-3), vec![(0, 1e-3)], "within the bar");
    assert_eq!(decide(1e-3 - 9.9e-3), vec![(0, 1e-3)], "either side of θ₀");
    assert_eq!(decide(1e-3 + 10.1e-3), vec![], "past the bar");

    let with = |f_minus: f64, f_plus: f64| {
        identity_theta_scales(
            &[1e-3],
            &[-1.0],
            &[1.0],
            |_| false,
            || 50.0,
            |_| None,
            |_, _| true,
            |_, v| if v < 1e-3 { f_minus } else { f_plus },
        )
    };
    assert_eq!(with(f64::NAN, 50.0), vec![(0, 1e-3)], "a NaN probe scales");
    assert_eq!(with(50.0, 2e20), vec![(0, 1e-3)], "a diverged probe scales");
    assert_eq!(with(49.0, 49.0), vec![], "concave: no step to trust");
    assert_eq!(with(49.0, 51.0), vec![], "linear: no curvature");
    // A curvature at the tolerance, 1e-6·(1 + 50), is noise; twice it is not — and
    // with no gradient the predicted step is zero.
    let tol = 1e-6 * 51.0;
    assert_eq!(with(50.0 + tol / 2.0, 50.0 + tol / 2.0), vec![]);
    assert_eq!(with(50.0 + tol, 50.0 + tol), vec![(0, 1e-3)]);

    // No room on either side for a spacing of 0.05·|θ₀|: nothing is probed.
    let mut probed = Vec::new();
    let boxed = identity_theta_scales(
        &[1e-3],
        &[0.99e-3],
        &[1.01e-3],
        |_| false,
        || 50.0,
        |_| None,
        |_, _| true,
        |_, v| {
            probed.push(v);
            f64::NAN
        },
    );
    assert_eq!((boxed, probed.len()), (vec![], 0));
}

/// `identity_probe_points` keeps every probe inside the declared box, equally spaced
/// and through θ₀, over a grid of starts and boxes that includes a negative-only box,
/// a positive-only one, θ₀ on either bound, and boxes tight on one side (#2159
/// review: the first version probed `θ₀·(1 − h)`, above a negative upper bound).
#[test]
fn identity_probe_points_stay_in_the_box() {
    let cases = [
        // (θ₀, lower, upper, central?)
        (1e-3, -1.0, 1.0, true),
        (-1e-3, -1.0, 1.0, true),
        (-1e-3, -5.0, -0.0009, false), // negative-only, near its upper bound
        (1e-3, -5.0, 1e-3, false),     // at its upper (outward) bound
        (-1e-3, -1e-3, 5.0, false),    // at its lower (outward) bound
        (1e-3, 0.99e-3, 5.0, false),   // tight below
        (1e-5, -5e-4, 5e-4, true),
        (0.05, -0.06, 0.051, false),
    ];
    for (t, lo, hi, central) in cases {
        let p = identity_probe_points(t, lo, hi).unwrap_or_else(|| panic!("{t} in [{lo}, {hi}]"));
        assert!(p.iter().all(|&x| (lo..=hi).contains(&x)), "{p:?} outside [{lo}, {hi}]");
        assert!(p.contains(&t), "{p:?} misses θ₀ = {t}");
        let (d0, d1) = (p[1] - p[0], p[2] - p[1]);
        assert!(d0 > 0.0 && (d0 - d1).abs() <= 1e-12 * d0, "{p:?} not equally spaced");
        assert!(d0 >= IDENTITY_PROBE_MIN_FRACTION * t.abs(), "{p:?}");
        assert_eq!(p[1] == t, central, "{p:?} for {t} in [{lo}, {hi}]");
    }
    assert_eq!(identity_probe_points(1e-3, 0.99e-3, 1.01e-3), None);
}

/// The two boxes the review named, end to end through the decision: a negative-only
/// box (`theta X(-0.001, -5, -0.0009)`) whose minimizer is at -1.2e-3, and a θ
/// started on its outward bound (`(0.001, -5, 0.001)`) whose minimizer is inward at
/// 8e-4. Both are scaled, and no probe leaves the box.
#[test]
fn identity_theta_scales_handles_one_sided_boxes() {
    for (t, lo, hi, m) in [(-1e-3, -5.0, -0.0009, -1.2e-3), (1e-3, -5.0, 1e-3, 8e-4)] {
        let f = quadratic_probe(&[t], &[m], 1e9, 1.0, 50.0);
        let mut probed = Vec::new();
        let got = identity_theta_scales(
            &[t],
            &[lo],
            &[hi],
            |_| false,
            || 50.0,
            |_| None,
            |_, _| true,
            |i, v| {
                probed.push(v);
                f(i, v)
            },
        );
        assert_eq!(got, vec![(0, t.abs())], "θ₀ = {t} in [{lo}, {hi}]");
        assert_eq!(probed.len(), 2);
        assert!(probed.iter().all(|&v| (lo..=hi).contains(&v)), "{probed:?}");
    }
}

/// `identity_probe_objective` is the objective the optimizer sees: the value, or the
/// `1e20` wall when the EBE guard rejects the point — more than
/// `max_unconverged_frac` of the subjects unconverged, or any hard-rejected start —
/// or the value is not finite.
#[test]
fn identity_probe_objective_applies_the_ebe_guard() {
    let stats = |n_unconverged: usize, n_start_rejected: usize| InnerLoopStats {
        n_unconverged,
        n_fallback: 0,
        n_nm_polished: 0,
        n_start_rejected,
        iov_scan_moved: Vec::new(),
    };
    let at = |raw: f64, s: InnerLoopStats| identity_probe_objective(raw, &s, 20, 0.1);
    assert_eq!(at(-100.0, stats(2, 0)), -100.0, "2 of 20 is the bar, not past it");
    assert_eq!(at(-100.0, stats(3, 0)), 1e20, "3 of 20 crosses 0.1");
    assert_eq!(at(-100.0, stats(0, 1)), 1e20, "a hard-rejected start");
    assert_eq!(at(f64::NAN, stats(0, 0)), 1e20);
}

/// A probe point only the EBE guard rejects decides the scale as the optimizer would
/// see it. The objective is a slope whose minimizer is 649 `|θ₀|` away — unit scale
/// on its likelihood alone — but at the upper probe 3 of 20 subjects fail to
/// converge (`max_unconverged_frac = 0.1`): the optimizer could not take that move,
/// so the θ is scaled. With 2 of 20 unconverged (at the bar) it keeps scale 1.
#[test]
fn a_probe_the_ebe_guard_rejects_scales_the_theta() {
    let f = quadratic_probe(&[1e-3], &[0.65], 13.8, 1.0, -1000.0);
    for (unconverged_at_upper, want) in [(2usize, vec![]), (3, vec![(0, 1e-3)])] {
        let got = identity_theta_scales(
            &[1e-3],
            &[-5.0],
            &[5.0],
            |_| false,
            || -1000.0,
            |_| None,
            |_, _| true,
            |i, v| {
                let n_unconverged = if v > 1e-3 { unconverged_at_upper } else { 0 };
                let s = InnerLoopStats {
                    n_unconverged,
                    n_fallback: 0,
                    n_nm_polished: 0,
                    n_start_rejected: 0,
                    iov_scan_moved: Vec::new(),
                };
                identity_probe_objective(f(i, v), &s, 20, 0.1)
            },
        );
        assert_eq!(got, want, "{unconverged_at_upper} unconverged at the upper probe");
    }
}

/// The base objective is evaluated only when there is a candidate, and a start whose
/// objective is the divergence sentinel (or `NaN`) probes nothing.
#[test]
fn identity_theta_scales_skips_the_base_without_a_candidate_and_a_diverged_start() {
    let no_probe = |_: usize, _: f64| -> f64 { panic!("nothing may be probed") };
    let none = identity_theta_scales(
        &[0.2, 0.5],
        &[0.001, -1.0],
        &[1.0, 1.0],
        |_| false,
        || panic!("no candidate, so no base"),
        |_| None,
        |_, _| true,
        no_probe,
    );
    assert_eq!(none, vec![]);
    for base in [2e20, f64::NAN] {
        let got = identity_theta_scales(
            &[1e-3],
            &[-1.0],
            &[1.0],
            |_| false,
            || base,
            |_| None,
            |_, _| true,
            no_probe,
        );
        assert_eq!(got, vec![], "base {base}");
    }
}

/// Repeating every likelihood contribution `k` times — whole subjects, or each
/// observation within a subject — multiplies the objective, and every difference
/// of it, by `k` and leaves the minimizer where it was, so it must not change which
/// θ are scaled (#2159 review, both rounds). The two θ are the issue's: a volume
/// whose minimizer is 0.23 `|θ₀|` away and a slope whose is 649 `|θ₀|` away, with
/// curvatures giving warfarin- and `two_cpt_oral_cov`-sized ΔOFVs at `k = 1`. A cut
/// on a ΔOFV's size, total or per subject, flips the slope at some `k`: at `k = 1e4`
/// its halving ΔOFV is ~90.
#[test]
fn identity_theta_scales_is_invariant_to_replicating_likelihood_contributions() {
    let theta = [1e-5, 0.001];
    let minimizers = [7.74e-6, 0.65];
    let lower = [-5e-4, -5.0];
    let upper = [5e-4, 5.0];
    for k in [1.0, 200.0, 1e4, 1e7] {
        let base = -1033.3637 * k;
        // Weights: halving the volume and the slope costs ~30 and ~0.009 OFV units at k = 1.
        let volume = quadratic_probe(&theta, &minimizers, 3e11, k, base);
        let slope = quadratic_probe(&theta, &minimizers, 13.8, k, base);
        let f = |i: usize, v: f64| if i == 0 { volume(i, v) } else { slope(i, v) };
        let got = identity_theta_scales(
            &theta,
            &lower,
            &upper,
            |_| false,
            || base,
            |_| None,
            |_, _| true,
            f,
        );
        assert_eq!(got, vec![(0, 1e-5)], "k = {k}");
    }
}

/// The issue's warfarin fixture with `V = TVV_S / 1e-6`, `TVV_S` started at 1e-5
/// (the minimum is at 7.7377e-6). Shared by the two #2159 pre-flight tests below.
#[cfg(test)]
const NEAR_ZERO_V_WARFARIN: &str = r#"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV_S(1e-05, -0.0005, 0.0005)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.30
  sigma PROP_ERR ~ 0.02 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV_S / 1e-6 * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// The pre-flight probe on real objectives, both sides of the decision (#2159).
///
/// Warfarin's `TVV_S` at 1e-5 is a volume in units of 1e-6 L: halving it moves the
/// OFV by tens of units, so it is scaled by 1e-5. `two_cpt_oral_cov`'s covariate
/// exponents started at 0.001 are O(1) slopes (0.65 and 0.3 at the minimum): halving
/// either moves the OFV by under 0.01, so neither is scaled — scaling them by 0.001
/// is the rule the issue measured costing BOBYQA 14 OFV units. And with the probe
/// switched off (an explicit `none` / `rescale2`, or a non-NLopt optimizer) nothing
/// is probed.
#[test]
fn preflight_scales_a_near_zero_volume_theta_but_not_a_near_zero_slope() {
    use crate::parser::model_parser::{parse_model_file, parse_model_string};
    use crate::read_nonmem_csv;
    use std::path::Path;

    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer: Optimizer::Bobyqa,
        threads: Some(1),
        ..FitOptions::default()
    };
    let preflight = |model: &CompiledModel, pop: &Population, probe: bool| {
        freeze_flat_thetas(
            model,
            pop,
            &model.default_params,
            &opts,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            probe,
        )
    };

    let model = parse_model_string(NEAR_ZERO_V_WARFARIN).expect("model parses");
    let pop =
        read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("warfarin data loads");
    let on = preflight(&model, &pop, true);
    assert!(on.frozen.is_none());
    assert_eq!(on.identity_scales, vec![(1, 1e-5)], "TVV_S is scaled");
    assert_eq!(preflight(&model, &pop, false).identity_scales, vec![]);

    let mut model = parse_model_file(Path::new("examples/two_cpt_oral_cov.ferx"))
        .expect("two_cpt_oral_cov parses");
    let (wt, crcl) = (5, 6);
    assert_eq!(model.default_params.theta_names[wt], "THETA_WT");
    assert_eq!(model.default_params.theta_names[crcl], "THETA_CRCL");
    for i in [wt, crcl] {
        model.default_params.theta[i] = 0.001;
        model.default_params.theta_lower[i] = -5.0;
    }
    let pop = read_nonmem_csv(Path::new("data/two_cpt_oral_cov.csv"), None, None)
        .expect("two_cpt_oral_cov data loads");
    assert_eq!(
        preflight(&model, &pop, true).identity_scales,
        vec![],
        "a near-zero slope keeps scale 1"
    );
}

/// The pre-flight reads the #2159 decision off the exact gradient and its difference, and runs
/// no probe re-solve when every subject is served; the probes, switched on alone, reach the same
/// decisions on both of the issue's fixtures. The count is the regression guard: two cold
/// population inner solves per candidate made the pre-flight grow with the θ count (a 1317-θ
/// network spent 78% of its fit there).
///
/// `TVV_S` started at 2e-5 tells the two routes apart (#3619): the curvature at θ₀ is small
/// enough that the Newton step exceeds 10·|θ₀|, while the probes' quadratic over ±½|θ₀| still
/// has its minimizer inside. A curvature differenced over the probes' spacing, or the probes
/// themselves, would scale it.
#[test]
fn preflight_decides_identity_scales_from_exact_derivatives_without_probe_solves() {
    use crate::estimation::outer_optimizer::{IDENTITY_EXACT_OFF, IDENTITY_PROBE_SOLVES};
    use crate::parser::model_parser::{parse_model_file, parse_model_string};
    use crate::read_nonmem_csv;
    use std::path::Path;

    let opts = |method| FitOptions {
        method,
        interaction: true,
        optimizer: Optimizer::Bobyqa,
        threads: Some(1),
        ..FitOptions::default()
    };
    let preflight = |model: &CompiledModel, pop: &Population, method, exact_off: bool| {
        IDENTITY_EXACT_OFF.with(|c| c.set(exact_off));
        IDENTITY_PROBE_SOLVES.with(|c| c.set(0));
        let scales = freeze_flat_thetas(
            model,
            pop,
            &model.default_params,
            &opts(method),
            &OuterFdDeclineLog::new(pop.subjects.len()),
            true,
        )
        .identity_scales;
        IDENTITY_EXACT_OFF.with(|c| c.set(false));
        (scales, IDENTITY_PROBE_SOLVES.with(std::cell::Cell::get))
    };

    let warfarin = parse_model_string(NEAR_ZERO_V_WARFARIN).expect("model parses");
    let warfarin_pop =
        read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("warfarin data loads");
    let mut cov = parse_model_file(Path::new("examples/two_cpt_oral_cov.ferx"))
        .expect("two_cpt_oral_cov parses");
    for i in [5, 6] {
        cov.default_params.theta[i] = 0.001;
        cov.default_params.theta_lower[i] = -5.0;
    }
    let cov_pop = read_nonmem_csv(Path::new("data/two_cpt_oral_cov.csv"), None, None)
        .expect("two_cpt_oral_cov data loads");
    let mut far = parse_model_string(NEAR_ZERO_V_WARFARIN).expect("model parses");
    far.default_params.theta[1] = 2e-5;
    let (focei, laplace) = (EstimationMethod::FoceI, EstimationMethod::Laplace);
    let scaled = vec![(1, 1e-5)];
    for (label, model, pop, method, want, want_probed, candidates) in [
        ("warfarin TVV_S", &warfarin, &warfarin_pop, focei, scaled.clone(), scaled, 1),
        ("two_cpt_oral_cov slopes", &cov, &cov_pop, focei, vec![], vec![], 2),
        ("TVV_S at 2e-5, FOCEI", &far, &warfarin_pop, focei, vec![], vec![(1, 2e-5)], 1),
        ("TVV_S at 2e-5, Laplace", &far, &warfarin_pop, laplace, vec![], vec![(1, 2e-5)], 1),
    ] {
        let (exact, exact_solves) = preflight(model, pop, method, false);
        let (probed, probe_solves) = preflight(model, pop, method, true);
        assert_eq!(exact, want, "{label}: exact rule");
        assert_eq!(probed, want_probed, "{label}: probes");
        assert_eq!(exact_solves, 0, "{label}: the exact rule re-solved");
        assert_eq!(probe_solves, 2 * candidates, "{label}: two probes per candidate");
    }
}

/// The exact rule's inputs against the objective the probes evaluate: along each
/// candidate, `identity_exact_derivatives`' slope and curvature match a Richardson central
/// difference of the penalized objective with the EBEs re-solved (tight, warm from the
/// start's modes) at every point. On the issue's warfarin volume, and on
/// `two_cpt_oral_cov` with one exponent under a tight prior (the penalties' gradient and
/// curvature both enter) and one without, under FOCEI; and on the volume again under Laplace
/// with inter-occasion variability, the fit #3619 is about.
#[test]
fn identity_exact_derivatives_match_fd_of_the_probed_objective() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let cov_src = std::fs::read_to_string("examples/two_cpt_oral_cov.ferx")
        .expect("example reads")
        .replace(
            "theta THETA_WT(0.6, 0.01, 5.0)",
            "theta THETA_WT(0.001, -5.0, 5.0) prior(0.0012, rse = 10%)",
        )
        .replace("theta THETA_CRCL(0.3, 0.01, 5.0)", "theta THETA_CRCL(0.001, -5.0, 5.0)");
    let iov_src = std::fs::read_to_string("examples/warfarin_iov.ferx")
        .expect("example reads")
        .replace("theta TVV(10.0, 0.1, 500.0)", "theta TVV(1e-05, -0.0005, 0.0005)")
        .replace("V  = TVV  * exp", "V  = TVV / 1e-6 * exp");
    let mut worst = (0.0f64, 0.0f64);
    // The FD step per fixture: small against the volume's own size (2% of 1e-5), and for
    // the O(1) exponents large enough that the second difference (f″·h² ≈ 4e-5 for
    // THETA_CRCL) clears the inner solve's 1e-10 tolerance by orders of magnitude.
    let (focei, laplace) = (EstimationMethod::FoceI, EstimationMethod::Laplace);
    let warfarin = NEAR_ZERO_V_WARFARIN.to_string();
    for (label, src, (data, occ), method, candidates, h) in [
        ("warfarin TVV_S", warfarin, ("data/warfarin.csv", None), focei, vec![1], 2e-7),
        (
            "two_cpt_oral_cov, prior on THETA_WT",
            cov_src,
            ("data/two_cpt_oral_cov.csv", None),
            focei,
            vec![5, 6],
            1e-3,
        ),
        (
            "warfarin_iov TVV, Laplace",
            iov_src,
            ("data/warfarin_iov.csv", Some("OCC")),
            laplace,
            vec![1],
            2e-7,
        ),
    ] {
        let opts = FitOptions {
            method,
            interaction: true,
            optimizer: Optimizer::Bobyqa,
            threads: Some(1),
            ..FitOptions::default()
        };
        let model = parse_model_string(&src).expect("model parses");
        assert_eq!(model.n_kappa > 0, occ.is_some(), "{label}: the occasions are live");
        let pop = read_nonmem_csv(Path::new(data), None, occ).expect("data loads");
        let n = pop.subjects.len();
        let params = model.default_params.clone();
        let PackedStart { packed: x, .. } = pack_with_bounds(&params);
        let solve = |p: &ModelParameters, from: &[DVector<f64>], tol: f64| {
            let mu = compute_mu_k(&model, &p.theta, opts.mu_referencing);
            run_inner_loop_warm_seeded(
                &model,
                &pop,
                p,
                opts.inner_maxiter,
                tol,
                Some(from),
                Some(&mu),
                opts.min_obs_for_convergence_check as usize,
                opts.inner_restarts,
                InnerHessianSeed::for_options(&opts),
                &opts,
                PrevEtas::Placeholder,
            )
        };
        // The production input: the pre-flight's cold solve at the fit's own `inner_tol`.
        // `identity_exact_derivatives` reconverges from it itself (#2291 review).
        let (ehs, _, _, _) = solve(&params, &vec![DVector::zeros(model.n_eta); n], opts.inner_tol);
        let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(&model, &pop, &opts);
        let priors = build_prior_set(&model, &params);
        let exact = identity_exact_derivatives(
            &model,
            &pop,
            &params,
            &params.theta,
            &x,
            &ehs,
            &opts,
            (&nn_reg, &priors),
            &candidates,
        )
        .expect("every subject is served");
        let f = |i: usize, v: f64| {
            let mut p = params.clone();
            p.theta[i] = v;
            let (e, h, _, k) = solve(&p, &ehs, 1e-10);
            2.0 * pop_nll_opts(&model, &pop, &p, &e, &h, &k, &opts)
                + identity_probe_penalty(&p, &nn_reg, &priors)
        };
        for (c, &i) in candidates.iter().enumerate() {
            let t = params.theta[i];
            let f0 = f(i, t);
            let diffs = |h: f64| {
                let (fp, fm) = (f(i, t + h), f(i, t - h));
                ((fp - fm) / (2.0 * h), (fp - 2.0 * f0 + fm) / (h * h))
            };
            let ((g1, c1), (g2, c2)) = (diffs(h), diffs(2.0 * h));
            let (g_fd, c_fd) = ((4.0 * g1 - g2) / 3.0, (4.0 * c1 - c2) / 3.0);
            let (g, curv) = exact[c];
            assert!(
                [g, curv, g_fd, c_fd].iter().all(|v| v.is_finite()),
                "{label} θ{i}: {g} {curv} {g_fd} {c_fd}"
            );
            let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-300);
            let (eg, ec) = (rel(g, g_fd), rel(curv, c_fd));
            eprintln!(
                "{label} θ{i}: f′ {g:.8e} vs FD {g_fd:.8e} ({eg:.2e}); \
                 f″ {curv:.8e} vs FD {c_fd:.8e} ({ec:.2e})"
            );
            worst = (worst.0.max(eg), worst.1.max(ec));
        }
    }
    eprintln!("worst relative error: slope {:.2e}, curvature {:.2e}", worst.0, worst.1);
    // Measured worst on Linux: slope 1.7e-6 (TVV, IOV) and curvature 1.2e-4 (THETA_CRCL). The
    // curvature is a difference of gradients at modes the route reconverges itself, at the
    // covariance tolerance (`cov_inner_tol`, the fit's `inner_tol` = 1e-5 here), against FD
    // re-solved at 1e-10. Its step of 0.5% of θ sits between that tolerance (2.2e-4 on
    // THETA_CRCL at 0.1%) and truncation (8.5e-4 on TVV_S at 2%; both macOS). The decision it
    // feeds is a factor of 10 on |f′/f″|. ~6× / ~4× headroom. THETA_WT's curvature is the
    // prior's 2/sd² = 1.39e8, so a dropped penalty Hessian misses by ~100%.
    assert!(worst.0 < 1e-5 && worst.1 < 5e-4, "{worst:?}");
}

/// The exact route declines, and the pre-flight probes instead, wherever its two
/// derivatives would not be one objective's exact slope and curvature at a mode (#2291
/// review):
/// - a subject that does not converge at the covariance tolerance. The fixture is chosen so
///   the adjoint *would* serve it: warm-started 0.2 off the converged modes with one inner
///   iteration, the recorders accept the modes and return a slope 1.7% off the converged
///   one (measured: 1.2957e7 against 1.2742e7), so only the convergence gate refuses it;
/// - the exact R-matrix switched off (`analytic_cov_hessian = false`);
/// - a cancelled fit, before any subject is recorded (counted).
///
/// The default fit, warm-started at the converged modes, is served, so each decline is its
/// gate, not the fixture. It sweeps every subject three times, at θ₀ and on either side: the
/// gradient kernels the fit needs anyway. One sweep would be the R-matrix's, whose kernels set
/// the peak memory of a Laplace fit with IOV (#3619).
#[test]
fn exact_candidate_derivatives_decline_off_the_mode_and_when_switched_off() {
    use crate::estimation::covariance::{exact_candidate_derivatives, SUBJECT_SWEEP_WATCH};
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_string(NEAR_ZERO_V_WARFARIN).expect("model parses");
    let pop =
        read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("warfarin data loads");
    let params = model.default_params.clone();
    let x = pack_params(&params);
    let base = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        threads: Some(1),
        ..FitOptions::default()
    };
    let mu = compute_mu_k(&model, &params.theta, base.mu_referencing);
    let (modes, _, _, _) = run_inner_loop_warm_seeded(
        &model,
        &pop,
        &params,
        base.inner_maxiter,
        1e-10,
        Some(&vec![DVector::zeros(model.n_eta); pop.subjects.len()]),
        Some(&mu),
        0,
        base.inner_restarts,
        InnerHessianSeed::for_options(&base),
        &base,
        PrevEtas::Placeholder,
    );
    let off_mode: Vec<DVector<f64>> = modes.iter().map(|e| e.map(|v| v + 0.2)).collect();
    let at = |opts: &FitOptions, warm: &[DVector<f64>]| {
        exact_candidate_derivatives(&model, &pop, &params, &x, warm, opts, &[1])
    };
    let key = &params as *const ModelParameters as usize;
    let swept = |opts: &FitOptions| {
        *SUBJECT_SWEEP_WATCH.lock().unwrap() = Some((key, 0));
        let got = at(opts, &modes);
        (got, SUBJECT_SWEEP_WATCH.lock().unwrap().take().map_or(0, |(_, n)| n))
    };
    let (served, n) = swept(&base);
    assert!(served.is_some(), "the default fit is served");
    assert_eq!(n, 3 * pop.subjects.len(), "one gradient sweep at θ₀ and one on either side");
    let starved = FitOptions { inner_maxiter: 1, ..base.clone() };
    assert!(at(&starved, &off_mode).is_none(), "unconverged modes decline");
    let off = FitOptions { analytic_cov_hessian: false, ..base.clone() };
    assert!(at(&off, &modes).is_none(), "analytic_cov_hessian = false declines");
    let flag = crate::cancel::CancelFlag::new();
    flag.cancel();
    let cancelled = FitOptions { cancel: Some(flag), ..base.clone() };
    let (got, n) = swept(&cancelled);
    assert!(got.is_none(), "a cancelled fit declines");
    assert_eq!(n, 0, "a cancelled fit records no subject");
}

/// The curvature's difference stays inside the θ's box (#3619): `TVV_S` starts 0.1% from its
/// outward bound, under the step of 0.5%, and the model doubles the volume from 0.15% past the
/// start. Cut at the bound, the step reads the plain model's curvature; with the bound out of
/// the way the same step crosses the jump and does not. Once per bound: the lower one on the
/// mirrored model, `V = −TVV_S / 1e-6` (a positive lower bound would pack the θ as a log).
#[test]
fn the_candidate_curvature_step_stays_inside_the_box() {
    use crate::estimation::covariance::exact_candidate_derivatives;
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    const VOLUME: &str = "  V  = TVV_S / 1e-6 * exp(ETA_V)";
    assert!(NEAR_ZERO_V_WARFARIN.contains(VOLUME));
    let pop =
        read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("warfarin data loads");
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        threads: Some(1),
        ..FitOptions::default()
    };
    let curvature = |volume: &str, start: f64, (lower, upper): (f64, f64)| {
        let mut model = parse_model_string(&NEAR_ZERO_V_WARFARIN.replace(VOLUME, volume))
            .expect("model parses");
        let params = &mut model.default_params;
        (params.theta[1], params.theta_lower[1], params.theta_upper[1]) = (start, lower, upper);
        let (params, n) = (&model.default_params, pop.subjects.len());
        let (x, warm) = (pack_params(params), vec![DVector::zeros(model.n_eta); n]);
        let d = exact_candidate_derivatives(&model, &pop, params, &x, &warm, &opts, &[1]);
        d.expect("every subject is served")[0].1
    };
    let open = (-5e-4, 5e-4);
    for (side, v, past, start, cut_box) in [
        ("upper", "TVV_S", "TVV_S > 1.0015e-05", 1e-5, (-5e-4, 1.001e-5)),
        ("lower", "(0 - TVV_S)", "TVV_S < -1.0015e-05", -1e-5, (-1.001e-5, 5e-4)),
    ] {
        let volume = format!("V = {v} / 1e-6 * exp(ETA_V)");
        let jump = format!("  if ({past}) {{\n    V = 2 * {v} / 1e-6 * exp(ETA_V)\n  }} else {{\n    {volume}\n  }}");
        let plain = curvature(&format!("  {volume}"), start, open);
        let rel = |c: f64| (c - plain).abs() / plain.abs();
        let cut = rel(curvature(&jump, start, cut_box));
        let crossed = rel(curvature(&jump, start, open));
        eprintln!("{side}: curvature off the plain model's: cut {cut:.2e}, crossed {crossed:.2e}");
        assert!(cut < 0.05, "{side}: cut at the bound: {cut}");
        assert!(crossed > 1.0, "{side}: the fixture can fail: {crossed}");
    }
}

/// Under an NN smoothness penalty the exact route declines to the probes: that penalty's
/// Hessian (`NnRegularizer::add_packed_hessian`) is its Gauss–Newton part only, so the
/// curvature would not be the penalized objective's (#2291 review, Copilot). The L2
/// penalty's Hessian is exact, so with L2 alone the route serves. On a covariate network
/// over `two_cpt_oral_cov`'s `WT`/`CRCL`, candidates a network weight.
#[cfg(feature = "nn")]
#[test]
fn the_exact_identity_route_declines_under_nn_smoothing() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_string(
        "[parameters]
  theta TVQ(6.0, 0.1, 50.0)
  theta TVKA(1.2, 0.05, 10.0)
  omega ETA_CL ~ 0.1
  omega ETA_V1 ~ 0.1
  sigma PROP ~ 0.1 (sd)

[covariate_nn TYPICAL_PK]
  inputs     = [CRCL, WT]
  center     = [90, 70]
  scale      = [30, 15]
  outputs    = [CL, V1, V2]
  layers     = [3]
  activation = tanh
  output     = softplus
  init       = [4.0, 40.0, 80.0]

[individual_parameters]
  CL = TYPICAL_PK.CL * exp(ETA_CL)
  V1 = TYPICAL_PK.V1 * exp(ETA_V1)
  Q  = TVQ
  V2 = TYPICAL_PK.V2
  KA = TVKA

[structural_model]
  pk two_cpt_oral(cl=CL, v1=V1, q=Q, v2=V2, ka=KA)

[error_model]
  DV ~ proportional(PROP)
",
    )
    .expect("model parses");
    let pop = read_nonmem_csv(Path::new("data/two_cpt_oral_cov.csv"), None, None)
        .expect("two_cpt_oral_cov data loads");
    let mut params = model.default_params.clone();
    for (i, t) in params.theta.iter_mut().enumerate() {
        *t += 0.05 * ((i as f64) * 0.7).sin();
    }
    let x = pack_params(&params);
    let w = model.covariate_nns[0].weights_offset;
    let warm = vec![DVector::zeros(model.n_eta); pop.subjects.len()];
    let priors = build_prior_set(&model, &params);
    let at = |l2: f64, smooth: f64| {
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            threads: Some(1),
            nn_l2_lambda: l2,
            nn_smooth_lambda: smooth,
            ..FitOptions::default()
        };
        let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(&model, &pop, &opts);
        assert!(nn_reg.is_active(), "λ = ({l2}, {smooth}) must activate the regularizer");
        identity_exact_derivatives(
            &model,
            &pop,
            &params,
            &params.theta,
            &x,
            &warm,
            &opts,
            (&nn_reg, &priors),
            &[w],
        )
    };
    assert!(at(1e-2, 0.0).is_some(), "L2 alone: exact penalty Hessian, served");
    assert!(at(0.0, 1e-1).is_none(), "smoothing: Gauss–Newton Hessian, probes");
}

/// The scale reaches the optimizer (#2159): `optimize_nlopt_once` on the warfarin
/// fixture, BOBYQA, a short evaluation budget, with and without `TVV_S`'s entry.
/// Without it BOBYQA's first probes put the volume at ±5e-4 (V = ±500 L, the negative
/// side infeasible); with it they stay at half and one and a half times θ₀.
#[test]
fn bobyqa_reads_the_identity_theta_scale() {
    use crate::estimation::outer_optimizer::EVAL_BUDGET_OVERRIDE;
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_string(NEAR_ZERO_V_WARFARIN).expect("model parses");
    let pop =
        read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("warfarin data loads");
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer: Optimizer::Bobyqa,
        run_covariance_step: false,
        report_final_gradient: false,
        verbose: false,
        threads: Some(1),
        ..FitOptions::default()
    };
    let run = |scales: &[(usize, f64)]| {
        EVAL_BUDGET_OVERRIDE.with(|o| o.set(Some(BUDGET)));
        let out = optimize_nlopt_once(
            &model,
            &pop,
            &model.default_params,
            &opts,
            false,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            None,
            None,
            scales,
        );
        EVAL_BUDGET_OVERRIDE.with(|o| o.set(None));
        out.0
    };
    // Measured (macOS arm64) after 40 evaluations: scaled OFV −264.85 with `TVV_S` at
    // 9.0e-6; unit OFV +2725.78 with `TVV_S` at 3.9e-4. The start is −182.67 and the
    // minimum −286.00, so the scaled arm must have descended well past the start and
    // the unit arm must not have — each bound sits ≥ 15 units from its measurement.
    const BUDGET: u32 = 40;
    let scaled = run(&[(1, 1e-5)]);
    let unit = run(&[]);
    assert!(scaled.ofv.is_finite() && scaled.ofv < -250.0, "scaled: OFV {}", scaled.ofv);
    let tvv_s = scaled.params.theta[1];
    assert!(
        (5e-6..1.5e-5).contains(&tvv_s),
        "scaled: TVV_S {tvv_s:e} left the region the scaled probes cover"
    );
    assert!(!(unit.ofv < -200.0), "unit: OFV {} — the fixture no longer needs the scale", unit.ofv);
}

/// `two_cpt_oral_cov` with both exponents at 0.001 and every subject repeated 200
/// times (6000 subjects): the same minimizer, so the slopes must still keep scale 1
/// (#2159 review). Under the absolute 1.0-unit bar the first version used, the
/// replicated ΔOFVs (≈ 1.8 and 1.1) both crossed it and the slopes got the 0.001
/// scale the issue measured costing BOBYQA 14 OFV units. ~40 s in a debug build
/// (6000 cold inner solves per evaluation), so nightly; the per-PR twin is
/// `identity_theta_scales_is_invariant_to_replicating_likelihood_contributions`.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn preflight_keeps_a_near_zero_slope_unscaled_on_a_replicated_population() {
    use crate::parser::model_parser::parse_model_file;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let mut model = parse_model_file(Path::new("examples/two_cpt_oral_cov.ferx"))
        .expect("two_cpt_oral_cov parses");
    for i in [5, 6] {
        model.default_params.theta[i] = 0.001;
        model.default_params.theta_lower[i] = -5.0;
    }
    let mut pop = read_nonmem_csv(Path::new("data/two_cpt_oral_cov.csv"), None, None)
        .expect("two_cpt_oral_cov data loads");
    let originals = pop.subjects.clone();
    const K: usize = 200;
    pop.subjects = (0..K)
        .flat_map(|r| {
            originals.iter().map(move |s| {
                let mut s = s.clone();
                s.id = format!("{}_{r}", s.id);
                s
            })
        })
        .collect();
    assert_eq!(pop.subjects.len(), 30 * K);
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer: Optimizer::Bobyqa,
        ..FitOptions::default()
    };
    let got = freeze_flat_thetas(
        &model,
        &pop,
        &model.default_params,
        &opts,
        &OuterFdDeclineLog::new(pop.subjects.len()),
        true,
    );
    assert_eq!(got.identity_scales, vec![], "a replicated slope keeps scale 1");
}

/// The issue's small-unit volume inside a two-class mixture
/// (`tests/nonmem/mixture_iv.csv`, 30 subjects), next to a weight exponent started
/// at 0.001. The flat-θ pre-flight never runs for a mixture, so the probe has its own
/// path on the mixture objective: `TVV_S` is scaled, the exponent is not.
#[cfg(test)]
const NEAR_ZERO_V_MIXTURE: &str = r"
[parameters]
  theta TVCL1(1.2, 0.01, 100.0)
  theta TVCL2(2.5, 0.01, 100.0)
  theta TVV_S(1e-05, -0.0005, 0.0005)
  theta MIXL(0.0, -10.0, 10.0)
  theta BWT(0.001, -5.0, 5.0)
  omega ETA_CL ~ 0.09 FIX
  sigma EPS ~ 0.04 FIX

[mixture]
  nsub = 2
  logit(1) = MIXL

[individual_parameters]
  CL = if (MIXNUM == 1) TVCL1 * exp(ETA_CL) else TVCL2 * exp(ETA_CL)
  V  = TVV_S / 1e-6 * (WT / 70)^BWT

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(EPS)
";

#[test]
fn a_mixture_is_probed_on_its_own_objective() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_string(NEAR_ZERO_V_MIXTURE).expect("model parses");
    let pop = read_nonmem_csv(Path::new("tests/nonmem/mixture_iv.csv"), None, None)
        .expect("mixture data loads");
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer: Optimizer::Bobyqa,
        threads: Some(1),
        ..FitOptions::default()
    };
    let p = &model.default_params;
    assert!(p.mixture.is_some());
    assert_eq!(p.theta_names[2], "TVV_S");
    assert_eq!(
        mixture_identity_theta_scales(&model, &pop, p, &opts),
        vec![(2, 1e-5)],
        "TVV_S is scaled, BWT and the zero MIXL are not"
    );
}

/// The probe sees the objective the optimizer minimises, priors included (#2159
/// review). `two_cpt_oral_cov`'s `THETA_WT` started at 0.001 keeps scale 1 on the
/// clean −2LL (`preflight_scales_a_near_zero_volume_theta_but_not_a_near_zero_slope`);
/// with a `prior(0.0012, rse = 10%)` (sd 1.2e-4) its penalized minimizer sits 0.2
/// `|θ₀|` away and the halving probes' second difference is ≈ 35, so it is scaled.
/// `THETA_CRCL`, with no prior, is not.
#[test]
fn preflight_probes_the_penalized_objective() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let src = std::fs::read_to_string("examples/two_cpt_oral_cov.ferx").expect("example reads");
    let src = src
        .replace(
            "theta THETA_WT(0.6, 0.01, 5.0)",
            "theta THETA_WT(0.001, -5.0, 5.0) prior(0.0012, rse = 10%)",
        )
        .replace("theta THETA_CRCL(0.3, 0.01, 5.0)", "theta THETA_CRCL(0.001, -5.0, 5.0)");
    let model = parse_model_string(&src).expect("model parses");
    let pop = read_nonmem_csv(Path::new("data/two_cpt_oral_cov.csv"), None, None)
        .expect("two_cpt_oral_cov data loads");
    assert!(build_prior_set(&model, &model.default_params).is_active());
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer: Optimizer::Bobyqa,
        threads: Some(1),
        ..FitOptions::default()
    };
    let got = freeze_flat_thetas(
        &model,
        &pop,
        &model.default_params,
        &opts,
        &OuterFdDeclineLog::new(pop.subjects.len()),
        true,
    );
    assert_eq!(got.identity_scales, vec![(5, 0.001)], "THETA_WT is scaled");
}

/// The mixture path adds the penalties too: the mixture fixture's `BWT`, unscaled on
/// the clean objective (`a_mixture_is_probed_on_its_own_objective`), is scaled under
/// the same tight prior.
#[test]
fn a_mixture_probe_sees_the_penalized_objective() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let src = NEAR_ZERO_V_MIXTURE.replace(
        "theta BWT(0.001, -5.0, 5.0)",
        "theta BWT(0.001, -5.0, 5.0) prior(0.0012, rse = 10%)",
    );
    let model = parse_model_string(&src).expect("model parses");
    let pop = read_nonmem_csv(Path::new("tests/nonmem/mixture_iv.csv"), None, None)
        .expect("mixture data loads");
    assert!(build_prior_set(&model, &model.default_params).is_active());
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer: Optimizer::Bobyqa,
        threads: Some(1),
        ..FitOptions::default()
    };
    assert_eq!(
        mixture_identity_theta_scales(&model, &pop, &model.default_params, &opts),
        vec![(2, 1e-5), (4, 0.001)]
    );
}

/// The pre-flight hands the inner loop's statistics to the guard (#2159 review). On
/// the warfarin fixture with the inner solve starved to one iteration, some subjects
/// stop unconverged at the start: with `max_unconverged_frac = 0` the optimizer
/// would refuse the start itself, so nothing is probed and `TVV_S` keeps scale 1;
/// with the guard off (`1.0`) the same starved solves still scale it.
#[test]
fn preflight_reads_the_ebe_guard_on_real_solves() {
    use crate::parser::model_parser::parse_model_string;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_string(NEAR_ZERO_V_WARFARIN).expect("model parses");
    let pop =
        read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("warfarin data loads");
    let scales = |max_unconverged_frac: f64| {
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            optimizer: Optimizer::Bobyqa,
            inner_maxiter: 1,
            max_unconverged_frac,
            threads: Some(1),
            ..FitOptions::default()
        };
        freeze_flat_thetas(
            &model,
            &pop,
            &model.default_params,
            &opts,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            true,
        )
        .identity_scales
    };
    assert_eq!(scales(1.0), vec![(1, 1e-5)], "guard off");
    assert_eq!(scales(0.0), vec![], "guard rejects the start");
}

/// Which pass [`assert_next_pass_starts_at_previous_mode`] takes as the one whose EBEs the
/// next pass must start from.
enum WarmAnchor {
    /// The first pass handed certified modes: the first evaluation of an optimizer that
    /// takes the pre-flight's EBEs (NLopt, the built-in BFGS).
    FirstCertified,
    /// The first pass: Gauss–Newton's cold initial solve, which no pre-flight precedes.
    FirstPass,
}

/// How many subjects of a [`assert_next_pass_starts_at_previous_mode`] check had κ cells,
/// and how many had none.
#[derive(Debug, PartialEq)]
struct WarmCounts {
    iov: usize,
    plain: usize,
}

/// #2261: the pass after `anchor` starts every IOV subject at the anchor pass's whole mode,
/// bit for bit — the BSV block at `η̂ + μ` and every cell at its κ̂ — and hands every subject
/// `η̂` then every cell's κ̂ in the per-occasion layout; a subject with no κ is handed its
/// `η̂` alone, as before. Before the fix the κ block of every start after the first was 0.
fn assert_next_pass_starts_at_previous_mode(
    label: &str, (model, pop, opts): (CompiledModel, Population, FitOptions), anchor: WarmAnchor,
    run: impl FnOnce(&CompiledModel, &Population, &FitOptions) + Send,
) -> WarmCounts {
    assert_next_pass_starts_at_previous_mode_or_prediction(
        label,
        (model, pop, opts),
        anchor,
        run,
        false,
    )
}

/// [`assert_next_pass_starts_at_previous_mode`], where with `predicted` (the optimizers that
/// predict, #2549) every subject is handed the whole mode *predicted* for the new point,
/// `[η̂, κ̂] + (d[η̂, κ̂]/dx)(x − x₀)`, not the mode itself: in the same layout, bit for bit the
/// first-order expansion of the recorded response about the previous pass's mode, its `η̂` and
/// its `κ̂` both moved for some subject that has them (else the prediction is not live and the
/// check is the plain one in disguise), and the search started exactly there.
fn assert_next_pass_starts_at_previous_mode_or_prediction(
    label: &str, (model, pop, opts): (CompiledModel, Population, FitOptions), anchor: WarmAnchor,
    run: impl FnOnce(&CompiledModel, &Population, &FitOptions) + Send, predicted: bool,
) -> WarmCounts {
    use crate::estimation::inner_optimizer::record_inner_solves;
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let rec = on_one_thread(|| record_inner_solves(|| run(&model, &pop, &opts)).1);
    let a = match anchor {
        WarmAnchor::FirstCertified => {
            rec.passes
                .iter()
                .find(|p| p.certified)
                .unwrap_or_else(|| panic!("{label}: no pass was handed the pre-flight's modes"))
                .pass
        }
        WarmAnchor::FirstPass => 0,
    };
    let b = a + 1;
    let pass = |k: usize| -> Vec<_> { rec.passes.iter().filter(|p| p.pass == k).collect() };
    let (prev, next) = (pass(a), pass(b));
    assert_eq!(prev.len(), pop.subjects.len(), "{label}: pass {a}");
    assert_eq!(next.len(), pop.subjects.len(), "{label}: no pass after pass {a}");
    assert!(!next[0].certified, "{label}: pass {b} is certified");
    let mut counts = WarmCounts { iov: 0, plain: 0 };
    // Whether a prediction moved some `η̂`, and some `κ̂`.
    let mut moved = [false; 2];
    let predictions = predicted.then(|| {
        let pred = rec.predictions.iter().find(|r| r.pass == b);
        let pred = pred.unwrap_or_else(|| panic!("{label}: pass {b} was handed no prediction"));
        let starts = crate::estimation::sens_outer_gradient::predict_warm_etas(
            &pred.modes,
            &pred.jac,
            &pred.anchor,
            &pred.x,
        );
        (&pred.modes, starts)
    });
    for (i, subject) in pop.subjects.iter().enumerate() {
        let (p, n) = (prev[i], next[i]);
        assert_eq!((&p.subject, &n.subject), (&subject.id, &subject.id), "{label}: pass order");
        let mode: Vec<f64> = p.eta.iter().chain(p.kappas.iter().flatten()).copied().collect();
        let want = match &predictions {
            Some((modes, starts)) => {
                assert_eq!(
                    bits(modes[i].as_slice()),
                    bits(&mode),
                    "{label}: subject {}: the prediction is not about pass {a}'s mode",
                    subject.id
                );
                starts[i].as_slice().to_vec()
            }
            None => mode.clone(),
        };
        let got = n
            .init
            .as_deref()
            .unwrap_or_else(|| panic!("{label}: subject {}: pass {b} is cold", subject.id));
        assert!(got.iter().all(|v| v.is_finite()), "{label}: subject {}: {got:?}", subject.id);
        assert_eq!(
            bits(got),
            bits(&want),
            "{label}: subject {}: pass {b} was handed {got:?}, not {want:?} (pass {a}'s mode \
             {mode:?}, predicted: {predicted})",
            subject.id
        );
        for (k, (g, m)) in got.iter().zip(&mode).enumerate() {
            moved[usize::from(k >= p.eta.len())] |= g != m;
        }
        if p.kappas.is_empty() {
            counts.plain += 1;
            continue;
        }
        counts.iov += 1;
        // The fixture must make a dropped κ̂ visible: κ = 0 has to differ from the mode.
        assert!(
            p.kappas.iter().flatten().any(|&v| v != 0.0),
            "{label}: subject {}: fixture: every κ̂ is 0, so a dropped κ block cannot show",
            subject.id
        );
        let mut starts = rec.starts.iter().filter(|s| s.pass == Some(b) && s.subject == subject.id);
        let (start, more) = (starts.next().expect("a recorded IOV start"), starts.next());
        // A predicted solve that ends where the objective is undefined is retried from the mode.
        assert!(more.is_none() || predicted, "{label}: subject {}: one start", subject.id);
        let (eta, kappas) = want.split_at(p.eta.len());
        let psi: Vec<f64> = eta.iter().zip(&start.mu).map(|(e, m)| e + m).collect();
        assert_eq!(bits(&start.psi), bits(&psi), "{label}: subject {}: the η block", subject.id);
        assert_eq!(
            bits(&start.kappas.concat()),
            bits(kappas),
            "{label}: subject {}: the κ block",
            subject.id
        );
    }
    let live = [predicted, predicted && counts.iov > 0];
    assert_eq!(moved, live, "{label}: whether a prediction moved some start's [η̂, κ̂]");
    counts
}

/// The NLopt objective (`state.cached_etas`): its second evaluation starts at the first's.
fn nlopt_second_eval(model: &CompiledModel, pop: &Population, opts: &FitOptions) {
    let opts = FitOptions { optimizer: Optimizer::NloptLbfgs, outer_maxiter: 3, ..opts.clone() };
    let fit = optimize_population(model, pop, &model.default_params, &opts);
    assert!(fit.ofv.is_finite(), "OFV {}", fit.ofv);
}

/// The built-in BFGS (`cached_etas`): its first line-search probe starts at the first
/// evaluation's EBEs.
fn bfgs_first_probe(model: &CompiledModel, pop: &Population, opts: &FitOptions) {
    let opts = FitOptions { optimizer: Optimizer::Bfgs, outer_maxiter: 1, ..opts.clone() };
    let fit = optimize_population(model, pop, &model.default_params, &opts);
    assert!(fit.ofv.is_finite(), "OFV {}", fit.ofv);
}

/// Gauss–Newton: its first trial step starts at the initial solve's EBEs.
fn gn_first_trial(model: &CompiledModel, pop: &Population, opts: &FitOptions) {
    let opts = FitOptions { method: EstimationMethod::FoceGn, outer_maxiter: 1, ..opts.clone() };
    let fit =
        crate::estimation::gauss_newton::run_foce_gn(model, pop, &model.default_params, &opts);
    assert!(fit.ofv.is_finite(), "OFV {}", fit.ofv);
}

#[test]
fn nlopt_eval_starts_at_the_predicted_iov_mode_one_level() {
    let counts = assert_next_pass_starts_at_previous_mode_or_prediction(
        "warfarin_iov nlopt",
        warfarin_iov_fixture(),
        WarmAnchor::FirstCertified,
        nlopt_second_eval,
        true,
    );
    // Both sides of the "subject has κ cells" gate: the `NO_OCC` subject is handed `η̂`
    // alone.
    assert_eq!(counts, WarmCounts { iov: 2, plain: 1 }, "warfarin_iov nlopt");
}

#[test]
fn nlopt_eval_starts_at_the_predicted_iov_mode_nested_levels() {
    let counts = assert_next_pass_starts_at_previous_mode_or_prediction(
        "nested_levels_3 nlopt",
        nested_levels_fixture(),
        WarmAnchor::FirstCertified,
        nlopt_second_eval,
        true,
    );
    assert_eq!(counts.plain, 0, "nested_levels_3 nlopt: {counts:?}");
}

#[test]
fn nlopt_eval_starts_at_the_predicted_iov_mode_kappa_correlation() {
    let counts = assert_next_pass_starts_at_previous_mode_or_prediction(
        "warfarin_iov ar1 nlopt",
        kappa_correlation_fixture(),
        WarmAnchor::FirstCertified,
        nlopt_second_eval,
        true,
    );
    assert_eq!(counts.plain, 0, "warfarin_iov ar1 nlopt: {counts:?}");
}

#[test]
fn bfgs_probe_starts_at_the_predicted_iov_mode() {
    let counts = assert_next_pass_starts_at_previous_mode_or_prediction(
        "warfarin_iov bfgs",
        warfarin_iov_fixture(),
        WarmAnchor::FirstCertified,
        bfgs_first_probe,
        true,
    );
    assert_eq!(counts, WarmCounts { iov: 2, plain: 1 }, "warfarin_iov bfgs");
}

/// Where no response predicts them (here switched off, as for an optimizer that asks for no
/// gradient), both outer caches still hand on the whole mode.
#[test]
fn unpredicted_evals_start_at_previous_iov_mode() {
    let runs: [(&str, fn(&CompiledModel, &Population, &FitOptions)); 2] =
        [("nlopt", nlopt_second_eval), ("bfgs", bfgs_first_probe)];
    for (label, run) in runs {
        let counts = assert_next_pass_starts_at_previous_mode(
            label,
            warfarin_iov_fixture(),
            WarmAnchor::FirstCertified,
            |m, p, o| {
                let _off = WarmPredictorOff::new();
                run(m, p, o)
            },
        );
        assert_eq!(counts, WarmCounts { iov: 2, plain: 1 }, "warfarin_iov {label}");
    }
}

/// On `[odes]` too the next start is the predicted whole mode: the κ seed below is held only
/// where nothing predicts κ̂.
#[test]
fn an_ode_iov_model_starts_at_the_predicted_mode() {
    let runs: [(&str, fn(&CompiledModel, &Population, &FitOptions)); 2] =
        [("nlopt", nlopt_second_eval), ("bfgs", bfgs_first_probe)];
    for (label, run) in runs {
        let counts = assert_next_pass_starts_at_previous_mode_or_prediction(
            label,
            warfarin_iov_ode_fixture(),
            WarmAnchor::FirstCertified,
            |m, p, o| {
                GUARD_STOP_DISABLED.with(|c| c.set(true));
                run(m, p, o);
                GUARD_STOP_DISABLED.with(|c| c.set(false));
            },
            true,
        );
        assert_eq!(counts, WarmCounts { iov: 2, plain: 1 }, "warfarin_iov_ode {label}");
    }
}

#[test]
fn gauss_newton_trial_starts_at_previous_iov_mode() {
    let counts = assert_next_pass_starts_at_previous_mode(
        "warfarin_iov gn",
        warfarin_iov_fixture(),
        WarmAnchor::FirstPass,
        gn_first_trial,
    );
    assert_eq!(counts, WarmCounts { iov: 2, plain: 1 }, "warfarin_iov gn");
}

/// #2508, #3176, #3386: on an ODE + IOV model the FOCE/FOCEI outer caches hand the next
/// evaluation `η̂` with the κ seed the pass itself was handed, never the pass's own κ̂, and
/// only to a subject whose cold, scanned solve moved it — the other side of
/// `outer_cache_warm_starts`'s gate from the closed-form tests above, which run the same
/// optimizers on the same data and must see κ̂ carried. Pass `a` is handed the pre-flight's
/// joint modes, whose κ̂ is the seed; the pre-flight's own pass says which subjects its scan
/// moved. A moved subject's seed must be non-zero, or a held seed would read as a restart
/// at 0 (the pre-#3176 behaviour); every other IOV subject starts `b` at η̂ alone, κ at 0
/// (#3386). That is where no mode response predicts the subject: with `declined` the response of
/// that one is dropped, and every other starts `b` at a whole predicted mode; without it nothing
/// predicts. Returns `(seeded, unseeded)` unpredicted IOV subjects, so a caller can pin both
/// sides.
fn assert_next_pass_holds_the_kappa_seed(
    label: &str, (model, pop, opts): (CompiledModel, Population, FitOptions),
    declined: Option<usize>, run: impl FnOnce(&CompiledModel, &Population, &FitOptions) + Send,
) -> (usize, usize) {
    use crate::estimation::inner_optimizer::record_inner_solves;
    // Every subject's start in pass `b` is the object under test, so the pass must be solved
    // in full. On this fixture NLopt's second evaluation is a trial the EBE guard rejects,
    // and the #2709 stop would leave its later subjects unsolved: switched off here (inside
    // the pool, where the objective runs).
    let rec = on_one_thread(|| {
        GUARD_STOP_DISABLED.with(|c| c.set(true));
        let _off = declined.is_none().then(WarmPredictorOff::new);
        DECLINED_RESPONSE.with(|c| c.set(declined));
        let rec = record_inner_solves(|| run(&model, &pop, &opts)).1;
        DECLINED_RESPONSE.with(|c| c.set(None));
        GUARD_STOP_DISABLED.with(|c| c.set(false));
        rec
    });
    let a = rec
        .passes
        .iter()
        .find(|p| p.certified)
        .unwrap_or_else(|| panic!("{label}: no pass was handed the pre-flight's modes"))
        .pass;
    let b = a + 1;
    let (mut seeded, mut unseeded) = (0, 0);
    for (i, subject) in pop.subjects.iter().enumerate() {
        let of = |k: usize| {
            rec.passes
                .iter()
                .find(|p| p.pass == k && p.subject == subject.id)
                .unwrap_or_else(|| panic!("{label}: subject {} missing from pass {k}", subject.id))
        };
        let (prev, next) = (of(a), of(b));
        let held = prev
            .init
            .as_deref()
            .unwrap_or_else(|| panic!("{label}: subject {}: pass {a} is cold", subject.id));
        let init = next
            .init
            .as_deref()
            .unwrap_or_else(|| panic!("{label}: subject {}: pass {b} is cold", subject.id));
        let n_eta = prev.eta.len();
        if prev.kappas.is_empty() {
            assert_eq!(init.len(), n_eta, "{label}: subject {}: no κ, η̂ alone", subject.id);
            continue;
        }
        if declined.is_some_and(|d| d != i) {
            assert_eq!(init.len(), held.len(), "{label}: subject {}: whole mode", subject.id);
            continue;
        }
        // The pre-flight's pass: the one whose modes pass `a` was handed whole.
        let preflight = rec
            .passes
            .iter()
            .find(|p| {
                p.pass < a
                    && p.subject == subject.id
                    && p.eta.iter().chain(p.kappas.iter().flatten()).eq(held.iter())
            })
            .unwrap_or_else(|| panic!("{label}: subject {}: no pre-flight pass", subject.id));
        let kept = if preflight.scan_moved { &held[n_eta..] } else { &[][..] };
        let expected: Vec<u64> = prev.eta.iter().chain(kept).map(|x| x.to_bits()).collect();
        let init_bits: Vec<u64> = init.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            init_bits, expected,
            "{label}: subject {} (scan moved: {}): pass {b} was handed {init:?}, not pass {a}'s \
             η̂ {:?} with the κ seed of {held:?} where the scan moved it",
            subject.id, preflight.scan_moved, prev.eta
        );
        // Every later warm pass too, the gradient at an accepted probe among them, which starts
        // at what the probe leaves.
        let later = rec.passes.iter().filter(|p| p.pass > b && p.subject == subject.id);
        for (pass, init) in later.map_while(|p| Some((p.pass, p.init.as_deref()?))) {
            assert_eq!(&init[n_eta..], kept, "{label}: subject {}: pass {pass}", subject.id);
        }
        let start = rec
            .starts
            .iter()
            .find(|s| s.pass == Some(b) && s.subject == subject.id)
            .unwrap_or_else(|| panic!("{label}: subject {}: no IOV start in pass {b}", subject.id));
        let start_kappas: Vec<f64> = start.kappas.iter().flatten().copied().collect();
        if preflight.scan_moved {
            seeded += 1;
            assert!(
                held[n_eta..].iter().any(|&v| v != 0.0),
                "{label}: subject {}: fixture: the κ seed is 0, so a restart at 0 cannot show",
                subject.id
            );
            assert_eq!(
                start_kappas,
                held[n_eta..],
                "{label}: subject {}: pass {b} started κ at {:?}, not at the seed",
                subject.id,
                start.kappas
            );
        } else {
            unseeded += 1;
            assert!(
                held[n_eta..].iter().any(|&v| v != 0.0) && start_kappas.iter().all(|&v| v == 0.0),
                "{label}: subject {}: pass {b} must restart a non-zero κ̂ {:?} at 0, started at \
                 {:?}",
                subject.id,
                &held[n_eta..],
                start.kappas
            );
        }
    }
    (seeded, unseeded)
}

/// `iov_kappa_two_mode` (#2730) written as `[odes]`, on its subject 1 (the pre-flight's scan
/// moves its second occasion's κ to the deep mode) and subject 2 (unimodal).
fn two_mode_ode_fixture() -> (CompiledModel, Population, FitOptions) {
    let src = include_str!("../../nonmem_anchor/iov_kappa_two_mode.ferx");
    let pk = "  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n";
    assert_eq!(src.matches(pk).count(), 1, "anchor {pk:?} moved");
    let src = src.replacen(
        pk,
        "  ode(obs_cmt=central, states=[depot, central])\n\n[odes]\n  d/dt(depot) = -KA * depot\n  \
         d/dt(central) = KA * depot - (CL/V) * central\n\n[scaling]\n  y = central / V\n",
        1,
    );
    let (model, pop, opts) = load_iov_fixture(&src, "nonmem_anchor/iov_kappa_two_mode.csv", 2);
    assert!(model.ode_spec.is_some() && model.n_kappa > 0, "fixture: must be an ODE + IOV model");
    assert_eq!(pop.subjects.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["1", "2"]);
    (model, pop, opts)
}

#[test]
fn nlopt_eval_holds_the_kappa_seed_on_an_ode_iov_model() {
    let label = "warfarin_iov_ode nlopt";
    let got = assert_next_pass_holds_the_kappa_seed(
        label,
        warfarin_iov_ode_fixture(),
        None,
        nlopt_second_eval,
    );
    assert_eq!(got, (0, 2), "{label}: no subject's scan moves, both stay η̂ alone (#3386)");
    let label = "iov_kappa_two_mode ode nlopt";
    let got = assert_next_pass_holds_the_kappa_seed(
        label,
        two_mode_ode_fixture(),
        None,
        nlopt_second_eval,
    );
    assert_eq!(got, (1, 1), "{label}: subject 1 seeded, subject 2 not (#3176, #3386)");
}

#[test]
fn bfgs_probe_holds_the_kappa_seed_on_an_ode_iov_model() {
    let label = "warfarin_iov_ode bfgs";
    let got = assert_next_pass_holds_the_kappa_seed(
        label,
        warfarin_iov_ode_fixture(),
        None,
        bfgs_first_probe,
    );
    assert_eq!(got, (0, 2), "{label}: no subject's scan moves, both stay η̂ alone (#3386)");
    let label = "iov_kappa_two_mode ode bfgs";
    let got = assert_next_pass_holds_the_kappa_seed(
        label,
        two_mode_ode_fixture(),
        None,
        bfgs_first_probe,
    );
    assert_eq!(got, (1, 1), "{label}: subject 1 seeded, subject 2 not (#3176, #3386)");
}

/// Under IOV a fit is predicted only where no random effect moves a jump or a kink: a lag time,
/// of an oral dose (a kink) or of a bolus into the observed compartment (a jump), takes it out,
/// whether its effect is an η or a κ; a lag without an effect, or without κ in the model, does
/// not.
#[test]
fn a_kappa_model_with_a_moving_lag_is_not_predicted() {
    let serves = |lag: &str, kappa: bool, iv: bool| {
        let mut src = include_str!("../../examples/warfarin_iov.ferx").to_string();
        let mut swap = |from: &str, to: &str| {
            assert_eq!(src.matches(from).count(), 1, "anchor {from:?} moved");
            src = src.replace(from, to);
        };
        swap("  omega ETA_CL ~ 0.09\n", "  theta TVLAG(0.4, 0.01, 5.0)\n  omega ETA_CL ~ 0.09\n");
        swap("  KA = TVKA * exp(ETA_KA)\n", &format!("  KA = TVKA * exp(ETA_KA)\n  LAG = {lag}\n"));
        swap(
            "pk one_cpt_oral(cl=CL, v=V, ka=KA)",
            if iv {
                "pk one_cpt_iv(cl=CL, v=V, lagtime=LAG)"
            } else {
                "pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=LAG)"
            },
        );
        if !kappa {
            swap("  kappa KAPPA_CL ~ 0.01\n", "");
            swap("\n  CL = TVCL * exp(ETA_CL + KAPPA_CL)", "\n  CL = TVCL * exp(ETA_CL)");
            swap("  iov_column = OCC\n", "");
        }
        let (model, pop, opts) = load_iov_fixture(&src, "data/warfarin_iov.csv", 2);
        let opts = FitOptions { method: EstimationMethod::FoceI, interaction: true, ..opts };
        warm_predictor_serves(&model, &pop, &model.default_params, &opts)
    };
    for iv in [false, true] {
        assert!(serves("TVLAG", true, iv), "iv {iv}: no effect moves the lag");
        assert!(!serves("TVLAG * exp(ETA_V)", true, iv), "iv {iv}: an η does");
        assert!(!serves("TVLAG * exp(KAPPA_CL)", true, iv), "iv {iv}: a κ does");
        assert!(serves("TVLAG * exp(ETA_V)", false, iv), "iv {iv}: no κ in the model");
    }
}

/// The rule is per subject: one whose response is missing keeps the κ seed, or none, beside one
/// that is predicted.
#[test]
fn a_declined_subject_of_a_predicted_ode_iov_fit_holds_its_kappa_seed() {
    let runs: [(&str, fn(&CompiledModel, &Population, &FitOptions)); 2] =
        [("nlopt", nlopt_second_eval), ("bfgs", bfgs_first_probe)];
    for (label, run) in runs {
        for (declined, want) in [(0, (1, 0)), (1, (0, 1))] {
            let fixture = two_mode_ode_fixture();
            let got = assert_next_pass_holds_the_kappa_seed(label, fixture, Some(declined), run);
            assert_eq!(got, want, "{label}: subject {declined} declined");
        }
    }
}

/// #2261, the other side of the gate on a whole model: with no κ declared anywhere, every
/// optimizer hands each subject its `η̂` alone, bit for bit as before the change.
#[test]
fn non_iov_model_is_handed_eta_hat_alone() {
    let fixture =
        || load_iov_fixture(include_str!("../../examples/warfarin.ferx"), "data/warfarin.csv", 3);
    assert_eq!(fixture().0.n_kappa, 0, "fixture: no κ");
    let runs: [(&str, WarmAnchor, fn(&CompiledModel, &Population, &FitOptions)); 3] = [
        ("nlopt", WarmAnchor::FirstCertified, nlopt_second_eval),
        ("bfgs", WarmAnchor::FirstCertified, bfgs_first_probe),
        ("gn", WarmAnchor::FirstPass, gn_first_trial),
    ];
    for (label, anchor, run) in runs {
        // NLopt and the built-in BFGS (its line-search probes, #3638) predict a BSV-only model's
        // next start (#2549); Gauss-Newton does not.
        let counts = assert_next_pass_starts_at_previous_mode_or_prediction(
            label,
            fixture(),
            anchor,
            run,
            label != "gn",
        );
        assert_eq!(counts, WarmCounts { iov: 0, plain: 3 }, "warfarin {label}");
    }
}

/// #2261: the off-width debug assertion covers the nested-level path too, which compacts
/// a joint warm start and before cut any other width to `η̂`.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "is neither η̂")]
fn nested_level_warm_start_of_another_width_panics_in_debug() {
    let (model, pop, _) = nested_levels_fixture();
    let subject = &pop.subjects[0];
    let off = vec![0.0; model.n_eta + 1];
    assert_ne!(
        off.len(),
        crate::stats::stacked_layout::stacked_width(
            model.n_eta,
            model.n_kappa,
            crate::stats::stacked_layout::group_count(subject)
        ),
        "fixture: n_eta + 1 must be off-width"
    );
    crate::estimation::inner_optimizer::find_ebe(
        &model,
        subject,
        &model.default_params,
        200,
        1e-5,
        Some(&off),
        None,
        0,
    );
}

// ── #2261 PR 2: the reconverged finite-difference gradients start at (η̂, κ̂) ──────

/// The fixture's EBEs at its default parameters, cold and converged: the mode a gradient
/// is handed.
fn modes_at_default(
    model: &CompiledModel, pop: &Population,
) -> (Vec<DVector<f64>>, Vec<Vec<DVector<f64>>>) {
    let (ehs, _, _, kappas) =
        run_inner_loop_warm(model, pop, &model.default_params, 200, 1e-8, None, None, 0, 0);
    (ehs, kappas)
}

/// A reconverged-FD gradient of `fixture` handed its default-parameter modes: every IOV
/// probe of the stencil starts at them, κ̂ included. `label` names the call site.
fn assert_fd_probes_start_at_mode(
    label: &str, (model, pop, opts): (CompiledModel, Population, FitOptions),
    gradient: impl FnOnce(
            &CompiledModel,
            &Population,
            &FitOptions,
            &[DVector<f64>],
            &[Vec<DVector<f64>>],
        ) -> Vec<f64>
        + Send,
) {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use crate::estimation::inner_optimizer::test_helpers::assert_starts_at_modes;
    let (ehs, kappas) = modes_at_default(&model, &pop);
    let (g, rec) =
        on_one_thread(|| record_inner_solves(|| gradient(&model, &pop, &opts, &ehs, &kappas)));
    assert!(g.iter().all(|v| v.is_finite()), "{label}: gradient {g:?}");
    assert!(!rec.passes.is_empty(), "{label}: no probe pass ran");
    assert_starts_at_modes(label, &rec, |_| true, &pop, &ehs, &kappas);
    crate::estimation::inner_optimizer::test_helpers::assert_solves_at_stencil_tol(
        label,
        &rec,
        |_| true,
        opts.inner_tol,
    );
}

/// Through the dispatcher, so its own `reconverged_fd_gradient` call is the one under test:
/// `reconverge_gradient_interval = 1` routes this evaluation there, the IOV route when the
/// analytic gradient is overridden.
fn run_reconverged(
    model: &CompiledModel, pop: &Population, opts: &FitOptions, ehs: &[DVector<f64>],
    kappas: &[Vec<DVector<f64>>],
) -> Vec<f64> {
    let p = &model.default_params;
    let opts = FitOptions { reconverge_gradient_interval: 1, ..opts.clone() };
    let hms: Vec<DMatrix<f64>> = Vec::new();
    population_gradient(
        &pack_params(p),
        pop.subjects.len(),
        p,
        model,
        pop,
        ehs,
        &hms,
        kappas,
        &compute_bounds(p),
        &opts,
        &mut 0,
        OuterTrial::unknown(),
        &OuterFdDeclineLog::new(pop.subjects.len()),
    )
}

fn run_reporting(
    model: &CompiledModel, pop: &Population, opts: &FitOptions, ehs: &[DVector<f64>],
    kappas: &[Vec<DVector<f64>>],
) -> Vec<f64> {
    let p = &model.default_params;
    reporting_fd_gradient(
        &pack_params(p),
        p,
        model,
        pop,
        ehs,
        kappas,
        &compute_bounds(p),
        opts,
        &crate::estimation::nn_reg::NnRegularizer::build(model, pop, opts),
        &build_prior_set(model, p),
    )
}

#[test]
fn reconverged_fd_gradient_probes_start_at_iov_mode_one_level() {
    assert_fd_probes_start_at_mode(
        "reconverged_fd_gradient warfarin_iov",
        warfarin_iov_fixture(),
        run_reconverged,
    );
}

#[test]
fn reconverged_fd_gradient_probes_start_at_iov_mode_nested_levels() {
    assert_fd_probes_start_at_mode(
        "reconverged_fd_gradient nested_levels_3",
        nested_levels_fixture(),
        run_reconverged,
    );
}

#[test]
fn reconverged_fd_gradient_probes_start_at_iov_mode_kappa_correlation() {
    assert_fd_probes_start_at_mode(
        "reconverged_fd_gradient warfarin_iov ar1",
        kappa_correlation_fixture(),
        run_reconverged,
    );
}

/// The fit-level caller of [`reporting_fd_gradient`]: a derivative-free NLopt run reports a
/// gradient computed after its readout, and every probe of it starts at the EBEs the fit
/// reports, κ̂ included. The readout is the last pass that returned exactly those EBEs; every
/// pass after it is a probe.
fn assert_reported_gradient_starts_at_final_mode(
    label: &str, (model, pop, opts): (CompiledModel, Population, FitOptions),
) {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use crate::estimation::inner_optimizer::test_helpers::assert_starts_at_modes;
    // `reconverge_gradient_interval = 1` keeps the reported gradient on the reconverged
    // fallback these probes belong to: the exact reporting gradient declines under it.
    let opts = FitOptions {
        optimizer: Optimizer::Bobyqa,
        outer_maxiter: 3,
        report_final_gradient: true,
        reconverge_gradient_interval: 1,
        ..opts
    };
    let (fit, rec) = on_one_thread(|| {
        record_inner_solves(|| optimize_population(&model, &pop, &model.default_params, &opts))
    });
    assert_eq!(
        fit.final_gradient_source.as_deref(),
        Some("finite_difference"),
        "{label}: fixture: the gradient must be the reporting one"
    );
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let n_passes = rec.passes.iter().map(|p| p.pass + 1).max().unwrap_or(0);
    let readout = (0..n_passes)
        .rev()
        .find(|&k| {
            let pass: Vec<_> = rec.passes.iter().filter(|p| p.pass == k).collect();
            pass.len() == pop.subjects.len()
                && pass.iter().zip(&fit.eta_hats).all(|(p, e)| bits(&p.eta) == bits(e.as_slice()))
        })
        .unwrap_or_else(|| panic!("{label}: no pass returned the reported EBEs"));
    assert!(readout + 1 < n_passes, "{label}: no probe pass after the readout");
    assert_starts_at_modes(
        label,
        &rec,
        |s| s.pass.is_some_and(|k| k > readout),
        &pop,
        &fit.eta_hats,
        &fit.kappas,
    );
}

#[test]
fn reported_gradient_starts_at_final_iov_mode_one_level() {
    assert_reported_gradient_starts_at_final_mode(
        "nlopt reporting gradient warfarin_iov",
        warfarin_iov_fixture(),
    );
}

#[test]
fn reported_gradient_starts_at_final_iov_mode_nested_levels() {
    assert_reported_gradient_starts_at_final_mode(
        "nlopt reporting gradient nested_levels_3",
        nested_levels_fixture(),
    );
}

#[test]
fn reporting_fd_gradient_probes_start_at_iov_mode_one_level() {
    assert_fd_probes_start_at_mode(
        "reporting_fd_gradient warfarin_iov",
        warfarin_iov_fixture(),
        run_reporting,
    );
}

#[test]
fn reporting_fd_gradient_probes_start_at_iov_mode_nested_levels() {
    assert_fd_probes_start_at_mode(
        "reporting_fd_gradient nested_levels_3",
        nested_levels_fixture(),
        run_reporting,
    );
}

#[test]
fn reporting_fd_gradient_probes_start_at_iov_mode_kappa_correlation() {
    assert_fd_probes_start_at_mode(
        "reporting_fd_gradient warfarin_iov ar1",
        kappa_correlation_fixture(),
        run_reporting,
    );
}

// ── #2261 PR 2: the NLopt readout's incumbent-seeded re-solve starts at (η̂, κ̂) ──────

/// #2261 (#2271 review, row 4): when the readout's cold re-solve misses the incumbent
/// (#833), the re-solve seeded from it starts every IOV subject at the incumbent's η̂ and
/// κ̂. A one-iteration inner budget with the EBE guard opened reaches that arm: every
/// evaluation is adopted, so the warm trajectory improves across evaluations while the
/// cold re-solve, one BFGS step from 0, cannot follow (measured on macOS arm64: the cold
/// re-solve 0.13 OFV above the incumbent on `warfarin_iov`, 3752 on `nested_levels_3`).
/// Which evaluation budget ends on such an incumbent is a matter of the objective's last bits,
/// so the fixture takes the first of a range that does: the readout's two passes are cold, then
/// seeded. None doing so fails as a fixture.
fn assert_seeded_readout_starts_at_incumbent(
    label: &str, (model, pop, opts): (CompiledModel, Population, FitOptions),
) {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use crate::estimation::inner_optimizer::test_helpers::assert_starts_at_modes;
    let run = |outer_maxiter: usize| {
        let opts = FitOptions {
            optimizer: Optimizer::NloptLbfgs,
            outer_maxiter,
            inner_maxiter: 1,
            max_unconverged_frac: 1.0,
            ..opts.clone()
        };
        let (fit, rec) = on_one_thread(|| {
            record_inner_solves(|| optimize_population(&model, &pop, &model.default_params, &opts))
        });
        assert!(fit.ofv.is_finite(), "{label}: OFV {}", fit.ofv);
        // The objective-jump report on a failed line search (#2713) runs two passes after the
        // readout.
        let after = 2 * usize::from(fit.warnings.iter().any(|w| w.contains("line search failed")));
        let seeded = rec.passes.iter().map(|p| p.pass).max().expect("passes ran") - after;
        let handed = |k: usize, init: bool| {
            rec.passes.iter().filter(|p| p.pass == k).all(|p| p.init.is_some() == init)
        };
        (handed(seeded - 1, false) && handed(seeded, true)).then_some((rec, seeded))
    };
    let (rec, seeded) = (3..=30).rev().find_map(run).unwrap_or_else(|| {
        panic!("{label}: fixture: no readout ran cold and then seeded (the #833 arm)")
    });
    let pass = |k: usize| -> Vec<_> { rec.passes.iter().filter(|p| p.pass == k).collect() };
    let warm = pass(seeded);
    // The incumbent: the evaluation whose η̂ the seed carries.
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let n_eta = model.n_eta;
    let incumbent = (0..seeded - 1)
        .rev()
        .map(pass)
        .find(|p| {
            p.len() == pop.subjects.len()
                && p.iter()
                    .zip(&warm)
                    .all(|(a, w)| bits(&a.eta) == bits(&w.init.as_ref().unwrap()[..n_eta]))
        })
        .unwrap_or_else(|| panic!("{label}: no evaluation's η̂ is the readout's seed"));
    let etas: Vec<DVector<f64>> =
        incumbent.iter().map(|p| DVector::from_column_slice(&p.eta)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = incumbent
        .iter()
        .map(|p| p.kappas.iter().map(|k| DVector::from_column_slice(k)).collect())
        .collect();
    assert_starts_at_modes(label, &rec, |s| s.pass == Some(seeded), &pop, &etas, &kappas);
}

#[test]
fn nlopt_seeded_readout_starts_at_incumbent_iov_mode_one_level() {
    assert_seeded_readout_starts_at_incumbent(
        "nlopt seeded readout warfarin_iov",
        warfarin_iov_fixture(),
    );
}

#[test]
fn nlopt_seeded_readout_starts_at_incumbent_iov_mode_nested_levels() {
    assert_seeded_readout_starts_at_incumbent(
        "nlopt seeded readout nested_levels_3",
        nested_levels_fixture(),
    );
}

// ── nlopt_scale_vector: large-magnitude identity-packed θ (#2146) ────────

/// θ in order: `TVCL` 0.2 (log-packed), `BIG` 1e6, `NEG_BIG` −1e6, `SMALL` −0.01,
/// `AT_GATE` 10, `PAST_GATE` 10.5 — every one but `TVCL` identity-packed.
#[cfg(test)]
const LARGE_IDENTITY_THETA_MODEL: &str = r#"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta BIG(1000000.0, -50000000.0, 50000000.0)
  theta NEG_BIG(-1000000.0, -50000000.0, 50000000.0)
  theta SMALL(-0.01, -1.0, 1.0)
  theta AT_GATE(10.0, -100.0, 100.0)
  theta PAST_GATE(10.5, -100.0, 100.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.02 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL) + 0 * (BIG + NEG_BIG + SMALL + AT_GATE + PAST_GATE)
  V  = 10.0
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// The scale vector `optimize_nlopt_once` builds for `params` under `options`.
#[cfg(test)]
fn scale_vector_for(
    params: &ModelParameters, options: &FitOptions, identity_scales: &[(usize, f64)],
) -> Vec<f64> {
    let PackedStart { packed: mut x0, bounds, .. } = pack_with_bounds(params);
    clamp_to_bounds(&mut x0, &bounds);
    nlopt_scale_vector(&x0, params, &bounds, options, false, identity_scales)
}

/// An identity-packed θ above 10 in magnitude is divided by |θ₀|, both signs, while
/// one at the gate and the near-zero covariate effect keep 1.0, as does every other
/// coordinate of a model with an identity θ — under `auto` for both the gradient
/// optimizers (resolved `abs`) and BOBYQA (resolved unscaled), and under an explicit
/// `abs` (#2146). Before the fix `BIG`, `NEG_BIG` and `PAST_GATE` read 1.0.
#[test]
fn nlopt_scale_vector_divides_a_large_identity_theta_by_its_magnitude() {
    use crate::parser::model_parser::parse_model_string;
    let model = parse_model_string(LARGE_IDENTITY_THETA_MODEL).expect("model parses");
    let params = &model.default_params;
    let n_theta = params.theta.len();
    let expected_theta = [1.0, 1e6, 1e6, 1.0, 1.0, 10.5];
    for (scaling, optimizer) in [
        (ParameterScaling::Auto, Optimizer::NloptLbfgs),
        (ParameterScaling::Auto, Optimizer::Slsqp),
        (ParameterScaling::Auto, Optimizer::Bobyqa),
        (ParameterScaling::Auto, Optimizer::Mma),
        (ParameterScaling::Abs, Optimizer::NloptLbfgs),
        (ParameterScaling::Abs, Optimizer::Bobyqa),
    ] {
        let options = FitOptions { parameter_scaling: scaling, optimizer, ..FitOptions::default() };
        let scale = scale_vector_for(params, &options, &[]);
        assert_eq!(&scale[..n_theta], &expected_theta, "{scaling:?} / {optimizer:?}");
        assert!(
            scale[n_theta..].iter().all(|&s| s == 1.0),
            "{scaling:?} / {optimizer:?}: Ω/Σ stay unscaled beside an identity θ: {scale:?}"
        );
        // A probed near-zero entry (#2159) still lands on its own coordinate.
        let probed = scale_vector_for(params, &options, &[(3, 0.01)]);
        assert_eq!(probed[3], 0.01, "{scaling:?} / {optimizer:?}");
        assert_eq!(probed[1], 1e6, "{scaling:?} / {optimizer:?}");
    }
}

/// A restart leg (#2272) is handed the identity scales probed at the first leg's start
/// but builds its scale vector at the stalled estimates. A probed θ's scale is then a
/// floor under its current magnitude: probed at 0.001 and grown to ±2000 it takes 2000
/// — the large-θ rule's scale — where before the fix the probe overwrote it back to
/// 0.001, a coordinate of 2e6 in scaled units; grown to 5, under the large-θ gate, it
/// takes 5 (was 0.001, a coordinate of 5000). At its first-leg value, or shrunk toward
/// zero, it keeps the probed scale. A θ the probe did not scale keeps the large-θ rule
/// alone: 1 at 5, |θ| at 5000. Every case under each optimizer `auto` resolves to.
#[test]
fn nlopt_scale_vector_restart_floors_a_probed_theta_scale_at_its_magnitude() {
    use crate::parser::model_parser::parse_model_string;
    let model = parse_model_string(LARGE_IDENTITY_THETA_MODEL).expect("model parses");
    // Widen `SMALL`'s box so the stalled values below are not clamped back into it.
    let mut base = model.default_params.clone();
    base.theta_lower[3] = -1e4;
    base.theta_upper[3] = 1e4;
    let probed = [(3usize, 0.001)];
    for optimizer in [Optimizer::NloptLbfgs, Optimizer::Slsqp, Optimizer::Bobyqa] {
        let options = FitOptions {
            parameter_scaling: ParameterScaling::Auto,
            optimizer,
            ..FitOptions::default()
        };
        for (stalled, with_probe, without_probe) in [
            (2000.0, 2000.0, 2000.0),
            (-2000.0, 2000.0, 2000.0),
            (5.0, 5.0, 1.0),
            (0.001, 0.001, 1.0),
            (1e-5, 0.001, 1.0),
        ] {
            let mut params = base.clone();
            params.theta[3] = stalled;
            let scale = scale_vector_for(&params, &options, &probed);
            assert_eq!(
                scale[3], with_probe,
                "{optimizer:?}: probed θ restarted at {stalled}: {scale:?}"
            );
            let scale = scale_vector_for(&params, &options, &[]);
            assert_eq!(
                scale[3], without_probe,
                "{optimizer:?}: unprobed θ restarted at {stalled}: {scale:?}"
            );
        }
    }
}

/// An explicit `none` keeps meaning no scaling — `scale_params` included, which an
/// identity θ switches off — and `rescale2` keeps its box-width vector (#2146).
#[test]
fn nlopt_scale_vector_leaves_explicit_none_and_rescale2_alone() {
    use crate::parser::model_parser::parse_model_string;
    let model = parse_model_string(LARGE_IDENTITY_THETA_MODEL).expect("model parses");
    let params = &model.default_params;
    for scale_params in [false, true] {
        let options = FitOptions {
            parameter_scaling: ParameterScaling::None,
            optimizer: Optimizer::Bobyqa,
            scale_params,
            ..FitOptions::default()
        };
        let scale = scale_vector_for(params, &options, &[]);
        assert!(scale.iter().all(|&s| s == 1.0), "none, scale_params = {scale_params}: {scale:?}");
    }
    let options = FitOptions {
        parameter_scaling: ParameterScaling::Rescale2,
        optimizer: Optimizer::NloptLbfgs,
        ..FitOptions::default()
    };
    let bounds = pack_with_bounds(params).bounds;
    assert_eq!(scale_vector_for(params, &options, &[]), compute_rescale2_scale(&bounds));
}

/// A model with no identity θ keeps `compute_scale_packed` under `abs` (#2146 leaves
/// it alone).
#[test]
fn nlopt_scale_vector_keeps_magnitude_scaling_without_identity_theta() {
    use crate::parser::model_parser::parse_model_string;
    let model = parse_model_string(
        NEAR_ZERO_V_WARFARIN
            .replace("theta TVV_S(1e-05, -0.0005, 0.0005)", "theta TVV_S(1e-05, 1e-07, 0.0005)")
            .as_str(),
    )
    .expect("model parses");
    let params = &model.default_params;
    let options = FitOptions { optimizer: Optimizer::NloptLbfgs, ..FitOptions::default() };
    let PackedStart { packed: mut x0, bounds, .. } = pack_with_bounds(params);
    clamp_to_bounds(&mut x0, &bounds);
    let scale = scale_vector_for(params, &options, &[]);
    assert_eq!(scale, compute_scale_packed(&x0, params));
    assert!(scale[1] > 1.0, "log-packed TVV_S is magnitude-scaled: {scale:?}");
}

/// #1778: an `[event_model]` / `[binary_model]` model with η hands the outer optimizer the
/// exact gradient (the term folded into the adjoint's objective, with its EBE response),
/// not the fixed-EBE score `ad_population_gradient` assembles — formerly the reconverged FD
/// gradient, which approximates the same derivative at 2·n_x inner loops per evaluation.
///
/// The fixed-EBE score drops `∂_η log|H̃| · dη̂/dθ`, which a non-Gaussian data term makes
/// non-zero (`gauss_newton::fixed_ebe_score_drops_ebe_response`). Each in-scope case
/// asserts both sides of the dispatch: bit-equality with `reconverged_fd_gradient` (the
/// arm it must take) and a measured gap to `ad_population_gradient` (the arm it took
/// before), so a dispatcher that ignored the predicate fails on the equality, and a
/// fixture on which the two arms agree fails on the gap. The η-free TTE control takes
/// the fixed-EBE arm bit-for-bit: with no η there is no H̃ and nothing to reconverge.
///
/// Measured at the default parameters (macOS arm64), `‖reconverged − fixed-EBE‖∞`: TTE
/// with η 2.345e-1, binary with η 4.746e-1, η-free control 6.501e-11 (FD noise; its
/// fixed-EBE score is exact). The `5e-2` precondition sits 4.7× under the smaller
/// in-scope gap. With the predicate removed from the dispatcher, the TTE case fails on
/// the equality.
#[cfg(feature = "survival")]
#[test]
fn a_non_gaussian_model_with_eta_takes_the_exact_outer_gradient() {
    let tte = std::fs::read_to_string("examples/tte_exponential.ferx").expect("model file");
    let tte_eta_free = tte
        .replace("  omega ETA_LAMBDA ~ 0.09\n", "")
        .replace("TVLAMBDA * exp(ETA_LAMBDA)", "TVLAMBDA");
    let binary_eta = std::fs::read_to_string("examples/binary_logistic.ferx")
        .expect("model file")
        .replace("  theta THT(", "  omega ETA_I ~ 0.25\n  theta THT(")
        .replace(
            "logit = TH0 + THX * X + THT * TIME",
            "logit = TH0 + THX * X + THT * TIME + ETA_I",
        );
    let cases = [
        ("TTE with η", tte.as_str(), "data/tte_exponential.csv", true),
        ("binary with η", binary_eta.as_str(), "data/binary_logistic.csv", true),
        ("η-free TTE", tte_eta_free.as_str(), "data/tte_exponential.csv", false),
    ];
    for (label, src, data, in_scope) in cases {
        let model = crate::parser::model_parser::parse_model_string(src).expect("parse");
        assert_eq!(
            crate::estimation::gauss_newton::fixed_ebe_score_drops_ebe_response(&model),
            in_scope,
            "{label}: fixture precondition (n_eta = {})",
            model.n_eta
        );
        let (pop, _) = crate::api::read_population_for(&model, &None, data, None, None, None, &[])
            .expect("data");
        let params = &model.default_params;
        let crate::estimation::parameterization::PackedStart { packed: x, bounds, .. } =
            crate::estimation::parameterization::pack_with_bounds(params);
        let opts = FitOptions::default();
        let n = pop.subjects.len();
        let (ehs, hms, _, kappas) = run_inner_loop_warm(
            &model,
            &pop,
            params,
            opts.inner_maxiter,
            opts.inner_tol,
            None,
            None,
            0,
            0,
        );
        let g = population_gradient(
            &x,
            n,
            params,
            &model,
            &pop,
            &ehs,
            &hms,
            &kappas,
            &bounds,
            &opts,
            &mut 0,
            OuterTrial::unknown(),
            &OuterFdDeclineLog::new(n),
        );
        let reconverged =
            reconverged_fd_gradient(&x, params, &model, &pop, &ehs, &kappas, &bounds, &opts);
        let fixed_ebe = ad_population_gradient(
            &x, n, params, &model, &pop, &ehs, &hms, &kappas, &bounds, &opts,
        );
        for (name, v) in
            [("dispatched", &g), ("reconverged", &reconverged), ("fixed-EBE", &fixed_ebe)]
        {
            assert!(
                v.iter().all(|t| t.is_finite()),
                "{label}: the {name} gradient is not finite: {v:?}"
            );
        }
        let gap =
            reconverged.iter().zip(&fixed_ebe).map(|(r, f)| (r - f).abs()).fold(0.0_f64, f64::max);
        eprintln!("[#1778] {label}: ‖reconverged − fixed-EBE‖∞ = {gap:.3e}");
        if in_scope {
            // The exact analytic gradient (the non-Gaussian term folded into the adjoint's
            // objective): the derivative the reconverged quotient approximates, so within
            // that quotient's own error of it, and as far from the biased fixed-EBE score.
            let exact_gap =
                g.iter().zip(&reconverged).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            eprintln!("[#1778] {label}: ‖dispatched − reconverged‖∞ = {exact_gap:.3e}");
            // Measured (Linux x86_64): TTE 1.1e-6, binary 2.4e-7 — the reconverged quotient's
            // own error — against fixed-EBE gaps of 2.2e-1 / 3.3e-1. A dispatcher that drops
            // an endpoint-only subject's term (the zero-gradient shortcut this caught) misses
            // by the whole gradient.
            assert!(
                exact_gap < 1e-3 * gap,
                "{label}: the outer gradient must be the exact one (gap {exact_gap:.3e} to the \
                 reconverged quotient, {gap:.3e} between the quotient and the fixed-EBE score)"
            );
            assert!(
                gap > 5e-2,
                "{label}: fixture precondition — the fixed-EBE score must be visibly biased \
                 here, or the comparison above cannot tell the arms apart (gap {gap:.3e})"
            );
        } else {
            assert_eq!(g, fixed_ebe, "{label}: an η-free model keeps the fixed-EBE outer gradient");
        }
    }
}

/// Converged EBEs (and κ̂ under IOV) for `examples/<name>.ferx` on `data/<name>.csv` at the
/// model's own estimates: the exact adjoint requires a stationary mode and declines anything
/// else, so the loops below only reach the gate they are counted through at real modes.
fn modes_for(
    name: &str,
) -> (CompiledModel, Population, Vec<DVector<f64>>, Vec<DMatrix<f64>>, Vec<Vec<DVector<f64>>>) {
    let model = crate::parser::model_parser::parse_model_file(std::path::Path::new(&format!(
        "examples/{name}.ferx"
    )))
    .unwrap();
    let pop = crate::read_nonmem_csv(std::path::Path::new(&format!("data/{name}.csv")), None, None)
        .expect("data loads");
    let (ehs, hms, _, kappas) = crate::estimation::inner_optimizer::run_inner_loop_warm(
        &model,
        &pop,
        &model.default_params,
        200,
        1e-10,
        None,
        None,
        0,
        0,
    );
    (model, pop, ehs, hms, kappas)
}

/// The fit's per-subject population loops unpack the packed point once per evaluation, not once
/// per subject: each builds one `PackedPoint` and hands it to every subject's adjoint. Before,
/// they reached the adjoint through the per-subject entry points, each of which unpacked `x`
/// into a fresh `ModelParameters` — on a 147-parameter network model, 12% of a whole FOCEI fit.
/// All three loops, each on its own count: `population_gradient_sens_mixed` (warfarin's ten
/// subjects), its IOV twin `population_gradient_sens_iov_mixed` (warfarin_iov), and the
/// BHHH decrement's `per_subject_outer_gradients_checked` (warfarin), every subject on the
/// exact gradient.
/// Mutations, run: unpacking per subject again in each loop separately reddens exactly that
/// loop's assertion (counts 11 on warfarin, one plus one per subject).
#[test]
fn the_fit_population_gradients_unpack_the_packed_point_once() {
    use crate::estimation::parameterization::{pack_with_bounds, PackedStart};
    use crate::sens::ode_provider::adjoint::watch_packed_points;
    let opts =
        FitOptions { method: EstimationMethod::FoceI, interaction: true, ..FitOptions::default() };
    // Non-IOV loop, and the BHHH decrement's.
    let (model, pop, ehs, hms, kappas) = modes_for("warfarin");
    let params = &model.default_params;
    let PackedStart { packed: x, bounds, .. } = pack_with_bounds(params);
    let log = OuterFdDeclineLog::new(pop.subjects.len());
    let n = watch_packed_points(params, &|| {
        let g = population_gradient_sens_mixed(
            &x,
            params,
            &model,
            &pop,
            &ehs,
            &hms,
            &bounds,
            &opts,
            OuterTrial::unknown(),
            &log,
        );
        assert!(g.iter().all(|v| v.is_finite()), "gradient {g:?}");
    });
    assert!(log.declined_indices().is_empty(), "every subject exact");
    assert_eq!(n, 1, "population_gradient_sens_mixed: one unpack, not one per subject");
    let n = watch_packed_points(params, &|| {
        per_subject_outer_gradients_checked(
            &model, &pop, params, &x, &ehs, &kappas, &opts, true, None,
        )
        .expect("every subject served");
    });
    assert_eq!(n, 1, "per_subject_outer_gradients_checked: one unpack");
    // IOV loop.
    let (iov, ipop, iehs, _, ikappas) = modes_for("warfarin_iov");
    let ip = &iov.default_params;
    let PackedStart { packed: ix, bounds: ib, .. } = pack_with_bounds(ip);
    let ilog = OuterFdDeclineLog::new(ipop.subjects.len());
    let n = watch_packed_points(ip, &|| {
        let g = population_gradient_sens_iov_mixed(
            &ix,
            ip,
            &iov,
            &ipop,
            &iehs,
            &ikappas,
            &ib,
            &opts,
            OuterTrial::unknown(),
            &ilog,
        );
        assert!(g.iter().all(|v| v.is_finite()), "IOV gradient {g:?}");
    });
    assert!(ilog.declined_indices().is_empty(), "every IOV subject exact");
    assert_eq!(n, 1, "population_gradient_sens_iov_mixed: one unpack");
}

/// A subject with no observations takes the zero gradient even when the packed point cannot
/// be unpacked (`x` not the template's packed length): the adjoint gives such a subject zeros
/// before it ever reads `x`, and the loops keep that rather than routing it to a salvage that
/// would index the short `x` unchecked.
/// Mutation, run: dropping the empty-subject arm (declining instead) reddens it.
#[test]
fn an_empty_subject_keeps_the_zero_gradient_at_an_unpackable_point() {
    use crate::estimation::parameterization::{pack_with_bounds, PackedStart};
    let (model, mut pop, ehs, hms, _) = modes_for("warfarin");
    pop.subjects.truncate(1);
    let s = &mut pop.subjects[0];
    s.observations.clear();
    s.obs_times.clear();
    s.obs_cmts.clear();
    s.cens.clear();
    let params = &model.default_params;
    let PackedStart { packed: mut x, bounds, .. } = pack_with_bounds(params);
    x.pop();
    assert!(
        crate::sens::ode_provider::adjoint::PackedPoint::new(params, &x).is_none(),
        "fixture premise: the short x does not unpack"
    );
    let log = OuterFdDeclineLog::new(1);
    let g = population_gradient_sens_mixed(
        &x,
        params,
        &model,
        &pop,
        &ehs[..1],
        &hms[..1],
        &bounds,
        &FitOptions { method: EstimationMethod::FoceI, interaction: true, ..FitOptions::default() },
        OuterTrial::unknown(),
        &log,
    );
    assert!(log.declined_indices().is_empty(), "the empty subject is not declined");
    assert!(g.iter().all(|&v| v == 0.0), "zero gradient {g:?}");
}

// ---- #2462: the unprofiled verification leg ----

/// The settle threshold straddles the gap measured on A2's unprofiled twin (Linux
/// aarch64, 80 starts): a first leg from a stop already in band gained at most 5.9e-6, one
/// from a stuck stop at least 1.70e-4. Each side of the pair is one measured value. The
/// pair is asserted on a later leg (`first_leg = false`), where it is the whole gain test;
/// a first leg also settles below the noise floor (#2507, below).
/// #2645: the cold-mode pass runs only from a stop the legs settled. A leg cap or a spent
/// budget is no verified incumbent, a stop that took no leg has none to compare, and one the
/// #2093 probe ended belongs to the basin-shift restart.
#[test]
fn leg_passes_run_only_from_a_settled_stop() {
    let start = LegStart::ColdModes;
    assert!(leg_pass_applies(start, PolishEnd::Settled, false, false));
    assert!(!leg_pass_applies(start, PolishEnd::Settled, true, false));
    assert!(!leg_pass_applies(start, PolishEnd::Settled, false, true));
    for end in [
        PolishEnd::NotNeeded,
        PolishEnd::Skipped,
        PolishEnd::BudgetSpent,
        PolishEnd::LegCapReached { last_gain: 1.0 },
    ] {
        assert!(!leg_pass_applies(start, end, false, false), "{end:?}");
    }
}

/// #2645: a subject counts as off the held modes in **either** direction. Lower-only would
/// miss the benchmark cases, where the cold modes score worse at the incumbent and lead to a
/// lower optimum. `2·Δ` against `PLATEAU_OFV_THRESHOLD`.
#[test]
fn subjects_off_the_held_modes_counts_both_directions_above_the_threshold() {
    let t = PLATEAU_OFV_THRESHOLD;
    let held = [10.0, 10.0, 10.0, 10.0, 10.0];
    // Worse cold, better cold, within the threshold on each side of it, and a `NaN`.
    let cold = [10.0 + t, 10.0 - t, 10.0 + 0.4 * t, 10.0 - 0.4 * t, f64::NAN];
    assert_eq!(subjects_off_the_held_modes(&held, &cold), 2);
    assert_eq!(subjects_off_the_held_modes(&held, &held), 0);
}

/// #2645: the step and the decrement are one computation. With `sᵀS⁻¹s` the decrement and
/// `−S⁻¹s` the step, the decrement is `−sᵀ·step`, and on a diagonal `S` each component is
/// `−s_k / S_kk` by hand. A `fixed` coordinate and one pushed through its bound take no step.
#[test]
fn bhhh_newton_step_is_the_step_the_decrement_predicts_from() {
    // Three subjects, four coordinates. Coordinates 0 and 1 are the live ones: the subjects'
    // gradients on them are orthogonal, so `S` is diagonal there.
    let per_subject =
        vec![vec![2.0, 0.0, 1.0, -1.0], vec![0.0, 1.0, 1.0, -1.0], vec![0.0, 0.0, 1.0, -1.0]];
    let n = 4;
    let x = vec![0.0, 0.0, 0.0, 5.0];
    let bounds = PackedBounds { lower: vec![-10.0; n], upper: vec![10.0, 10.0, 10.0, 5.0] };
    let fixed = [false, false, true, false];
    let zeros = vec![0.0; n];
    let hess = DMatrix::zeros(n, n);
    let (decrement, step) =
        bhhh_newton_step(&per_subject, &zeros, &hess, &x, &bounds, &fixed).expect("formed");
    // s = (2, 1), S = diag(4, 1): step (−0.5, −1), decrement 2·0.5 + 1·1 = 2.
    assert_eq!(step, vec![-0.5, -1.0, 0.0, 0.0]);
    assert!((decrement - 2.0).abs() < 1e-12, "{decrement}");
    assert_eq!(
        bhhh_newton_decrement(&per_subject, &zeros, &hess, &x, &bounds, &fixed),
        Some(decrement),
    );
}

/// #2645: both halves of the gate, each on its own side. `NaN` is no gain; one subject per
/// moved coordinate is the rank-deficient `S` whose decrement is no distance.
#[test]
fn a_newton_leg_needs_a_real_gain_and_more_subjects_than_moved_coordinates() {
    let step = [0.1, -0.2, 0.0];
    assert!(newton_gain_warrants_a_leg(7.9, 3, &step));
    assert!(!newton_gain_warrants_a_leg(7.9, 2, &step), "rank-deficient");
    assert!(!newton_gain_warrants_a_leg(1.0, 1, &[0.1]), "one subject reads 1");
    assert!(!newton_gain_warrants_a_leg(LATCH_MAX_PREDICTED_GAIN, 3, &step));
    assert!(!newton_gain_warrants_a_leg(f64::NAN, 3, &step));
}

/// #2645: a short step is taken whole; a long one keeps its direction at the cap, whichever
/// coordinate is the long one; and a bound clips only the coordinate it binds.
#[test]
fn newton_start_caps_the_step_then_holds_the_bounds() {
    let n = 2;
    let bounds = PackedBounds { lower: vec![-1.0; n], upper: vec![1.0, 0.05] };
    let at = |step: &[f64]| newton_start(&[0.0, 0.0], step, &bounds);
    assert_eq!(at(&[0.1, 0.01]), vec![0.1, 0.01]);
    let cap = NEWTON_START_MAX_STEP;
    assert_eq!(at(&[-30.0, 0.0]), vec![-cap, 0.0]);
    let capped = at(&[-3.0, -1.5]);
    assert!((capped[0] + cap).abs() < 1e-15 && (capped[1] + cap / 2.0).abs() < 1e-15);
    assert_eq!(at(&[0.1, 0.2]), vec![0.1, 0.05], "the bound binds only its own");
}

#[test]
fn unprofiled_leg_settles_straddles_the_measured_gap() {
    assert!(UNPROFILED_VERIFY_GAIN > 5.9e-6 && UNPROFILED_VERIFY_GAIN < 1.70e-4);
    assert!(unprofiled_leg_settles(5.9e-6, None, None, false), "an in-band leg settles");
    assert!(!unprofiled_leg_settles(1.70e-4, None, None, false), "a stuck leg does not");
    assert!(unprofiled_leg_settles(UNPROFILED_VERIFY_GAIN, None, None, false));
    assert!(
        !unprofiled_leg_settles(f64::NAN, None, None, false),
        "a leg with no feasible evaluation verified nothing"
    );
    assert!(!unprofiled_leg_settles(f64::NAN, None, None, true));
    // The net-change test, on MM's measured noise: a leg that ended no lower than the last
    // one settles whatever its own gain; one that ended lower does not.
    assert!(unprofiled_leg_settles(2.4e-3, Some(-5.9e-4), None, false));
    assert!(unprofiled_leg_settles(2.4e-3, Some(0.0), None, false));
    assert!(!unprofiled_leg_settles(2.4e-3, Some(6.5e-4), None, false));
    assert!(!unprofiled_leg_settles(f64::NAN, Some(f64::NAN), None, false));
    // The resolution test (#2482), on ctmm_pd_2state's measured second leg: it ended 7.5e-5
    // below the first where its start's two scores differed by 9.1e-5, so it settles; the
    // same net change against a sharper objective (resolution 1e-5) is a descent.
    assert!(unprofiled_leg_settles(1.66e-4, Some(7.5e-5), Some(9.1e-5), false));
    assert!(!unprofiled_leg_settles(1.66e-4, Some(7.5e-5), Some(1e-5), false));
    assert!(!unprofiled_leg_settles(1.66e-4, Some(7.5e-5), None, false));
    assert!(!unprofiled_leg_settles(f64::NAN, Some(f64::NAN), Some(1.0), false));
}

/// #2507: a first leg that gained no more than the noise floor settles, whatever the
/// `UNPROFILED_VERIFY_GAIN` test says. The pair straddles both thresholds with the measured
/// first-leg gains: the rifapentine benchmark's 8.4e-5 and A2's stuck stops' 4.1e-4 settle
/// on the first leg and did not before; the same gains on a later leg still do not; and a
/// first leg above the floor (MM's 2.4e-3) still asks for another.
#[test]
fn a_first_leg_below_the_noise_floor_settles() {
    assert_eq!(UNPROFILED_FIRST_LEG_GAIN, POLISH_MIN_GAIN);
    for gain in [8.4e-5, 4.1e-4, UNPROFILED_FIRST_LEG_GAIN] {
        assert!(unprofiled_leg_settles(gain, None, None, true), "first leg {gain}");
        assert!(!unprofiled_leg_settles(gain, None, None, false), "later leg {gain}");
    }
    assert!(!unprofiled_leg_settles(2.4e-3, None, None, true));
}

#[test]
fn unprofiled_stop_needs_verify_takes_every_stop_that_could_be_reported_converged() {
    use nlopt::{FailState as F, SuccessState as S};
    for s in [S::Success, S::FtolReached, S::XtolReached, S::StopValReached] {
        let r: NloptReturn = Ok((s, 1.0));
        assert!(unprofiled_stop_needs_verify(&r, false, false, false), "{s:?}");
        assert!(!unprofiled_stop_needs_verify(&r, true, true, true), "{s:?} cancelled");
    }
    for s in [S::MaxEvalReached, S::MaxTimeReached] {
        assert!(!unprofiled_stop_needs_verify(&Ok((s, 1.0)), false, true, true), "{s:?}");
    }
    let roundoff: NloptReturn = Err((F::RoundoffLimited, 1.0));
    assert!(unprofiled_stop_needs_verify(&roundoff, false, true, false));
    assert!(!unprofiled_stop_needs_verify(&roundoff, false, false, true));
    for f in [F::Failure, F::ForcedStop] {
        let r: NloptReturn = Err((f, 1.0));
        assert!(unprofiled_stop_needs_verify(&r, false, true, true), "{f:?}");
        assert!(!unprofiled_stop_needs_verify(&r, false, false, true), "{f:?} at init");
        assert!(
            !unprofiled_stop_needs_verify(&r, false, true, false),
            "{f:?} without the plateau shape goes to the #1277 restart"
        );
    }
    assert!(!unprofiled_stop_needs_verify(&Err((F::InvalidArgs, 1.0)), false, true, true));
}

#[test]
fn unprofiled_verify_applies_to_foce_gradient_fits_only() {
    use nlopt::Algorithm as A;
    for fixed_ebe in [false, true] {
        assert!(unprofiled_verify_applies(A::Lbfgs, false, fixed_ebe));
        assert!(unprofiled_verify_applies(A::Slsqp, false, fixed_ebe));
        assert!(!unprofiled_verify_applies(A::Bobyqa, false, fixed_ebe));
        assert!(!unprofiled_verify_applies(A::Lbfgs, true, fixed_ebe), "AGQ");
        assert!(!unprofiled_verify_applies(A::Mma, true, fixed_ebe), "AGQ");
    }
    // MMA's own stop stands on an exact gradient, and is verified on the biased one.
    assert!(!unprofiled_verify_applies(A::Mma, false, false));
    assert!(unprofiled_verify_applies(A::Mma, false, true));
}

/// A verification leg changes the gradient exactly where the fit's own is the fixed-EBE one,
/// whatever interval the user set: to the exact one when only `gradient = fd` keeps the model
/// from it (#3721), else to the reconverged one. The negatives keep the user's interval: an
/// exact gradient, which an interval of 1 would replace by finite differences, and a model
/// whose FD gradient already reconverges (IOV; a TTE endpoint, #1778).
#[test]
fn a_verification_leg_replaces_only_a_fixed_ebe_gradient() {
    let read = |name: &str| {
        std::fs::read_to_string(format!("examples/{name}.ferx")).expect("the example reads")
    };
    // (the leg's interval, whether it runs on the exact gradient's pool)
    let interval = |src: &str, fd: bool, user: usize| {
        let mut model = crate::parser::model_parser::parse_model_string(src).expect("parses");
        if fd {
            model.gradient_method = crate::types::GradientMethod::Fd;
        }
        let options = FitOptions { reconverge_gradient_interval: user, ..FitOptions::default() };
        let leg = VerifyLegSetup::new(&model, &options);
        assert_eq!(leg.options.inner_tol, UNPROFILED_VERIFY_INNER_TOL);
        (leg.options.reconverge_gradient_interval, leg.pool.is_some())
    };
    let closed_form = read("one_cpt_infusion");
    let iov = read("warfarin_iov");
    let sde = read("warfarin_sde");
    for user in [0, 10] {
        assert_eq!(interval(&closed_form, true, user), (0, true), "gradient = fd");
        assert_eq!(interval(&closed_form, false, user), (user, false), "exact");
        assert_eq!(interval(&sde, false, user), (user, false), "SDE");
        assert_eq!(interval(&iov, true, user), (user, false), "IOV");
        #[cfg(feature = "survival")]
        assert_eq!(interval(&read("tte_exponential"), true, user), (user, false), "TTE");
    }
    // Neither of these holds the EBEs fixed, so MMA gets no leg on them: a user interval of 1
    // reconverges every gradient already, and a mixture's finite differences re-solve every
    // class's modes.
    let serves = |src: &str, user: usize| {
        let mut model = crate::parser::model_parser::parse_model_string(src).expect("parses");
        model.gradient_method = crate::types::GradientMethod::Fd;
        let options = FitOptions { reconverge_gradient_interval: user, ..FitOptions::default() };
        serves_fixed_ebe_gradient(&model, &options)
    };
    let mixture = std::fs::read_to_string("nonmem_anchor/mixture_laplace.ferx").expect("reads");
    assert!(serves(&closed_form, 0) && serves(&closed_form, 10));
    assert!(!serves(&closed_form, 1), "interval 1");
    assert!(!serves(&mixture, 0), "mixture");
}

/// `gradient = fd` with an explicit gradient optimizer. The fixed-EBE gradient omits the EBE
/// response, so L-BFGS, SLSQP and MMA stop tens of OFV units above the optimum of
/// `one_cpt_infusion` (+38.9, +34.4 and +30.0 on macOS arm64 and on CI's Linux alike), and a
/// leg on the same gradient stayed there (L-BFGS's gained 0.11) and called the stop converged.
/// The leg's reconverged gradient carries each to the exact-gradient optimum. The covariance step is off, so no Newton
/// decrement or eigenvalue can be what tells the two apart.
///
/// The stall is asserted above 5 OFV units (smallest measured 30.0) and the verified fit within
/// 1e-3 of the optimum (largest measured 6.5e-10).
///
/// The controls: without the leg the same fit still stops high and reports converged, so the
/// pair straddles the fix; and the exact-gradient fit stays converged at the optimum.
#[test]
fn a_fixed_ebe_gradient_stall_is_not_reported_converged() {
    let prep =
        crate::prepare_run("examples/one_cpt_infusion.ferx", Some("data/one_cpt_infusion.csv"))
            .expect("prepares");
    let mut model = prep.parsed.model;
    let mut fit = |method, optimizer, leg: bool| {
        model.gradient_method = method;
        let opts = FitOptions {
            verbose: false,
            run_covariance_step: false,
            optimizer,
            ..prep.parsed.fit_options.clone()
        };
        with_verify_leg(leg, || {
            optimize_population(&model, &prep.population, &prep.init_params, &opts)
        })
    };
    use crate::types::GradientMethod::{Auto, Fd};
    let (exact, _) = fit(Auto, Optimizer::NloptLbfgs, true);
    assert!(exact.converged && exact.ofv.is_finite(), "{:?}", exact.warnings);
    for optimizer in [Optimizer::NloptLbfgs, Optimizer::Slsqp, Optimizer::Mma] {
        let (stalled, _) = fit(Fd, optimizer, false);
        let (verified, legs) = fit(Fd, optimizer, true);
        eprintln!(
            "{optimizer:?}: without the leg {:+.4} converged {}; with it {:+.3e} converged {}, \
             leg gains {:?}",
            stalled.ofv - exact.ofv,
            stalled.converged,
            verified.ofv - exact.ofv,
            verified.converged,
            legs.iter().map(|l| l.gain).collect::<Vec<_>>(),
        );
        assert!(
            stalled.converged && stalled.ofv - exact.ofv > 5.0,
            "{optimizer:?}: the fixture must still stall without the leg"
        );
        assert!(
            verified.converged && (verified.ofv - exact.ofv).abs() < 1e-3,
            "{optimizer:?}: ends {:+.4} from the optimum, converged {}: {:?}",
            verified.ofv - exact.ofv,
            verified.converged,
            verified.warnings
        );
    }
}

/// MMA's legs run L-BFGS (#3718). `two_cpt_iv` under `gradient = fd` stops at its optimum, so
/// the leg must leave it converged there. An MMA leg gained 5e-8 and then ran to `maxeval`,
/// which reported this fit not converged after 107 s against 0.1 s without a leg.
#[test]
fn an_mma_leg_stops_at_the_optimum() {
    let prep = crate::prepare_run("examples/two_cpt_iv.ferx", Some("data/two_cpt_iv.csv"))
        .expect("prepares");
    let mut model = prep.parsed.model;
    model.gradient_method = crate::types::GradientMethod::Fd;
    let opts = FitOptions {
        verbose: false,
        run_covariance_step: false,
        optimizer: Optimizer::Mma,
        ..prep.parsed.fit_options.clone()
    };
    let fit = |leg| {
        with_verify_leg(leg, || {
            optimize_population(&model, &prep.population, &prep.init_params, &opts)
        })
    };
    let ((before, _), (after, legs)) = (fit(false), fit(true));
    eprintln!("MEASURE two_cpt_iv mma: {} -> {}, {legs:?}", before.ofv, after.ofv);
    assert!(before.converged, "fixture: MMA alone converges here");
    assert!(!legs.is_empty(), "fixture: the stop is verified");
    assert!(after.converged, "{:?}", after.warnings);
    assert!((after.ofv - before.ofv).abs() < 1e-3, "{} vs {}", after.ofv, before.ofv);
}

/// A leg that could not form its gradient, or not evaluate the point it was to verify, does
/// not verify a stop (#3718). Both Michaelis–Menten ODE models stall far above their optimum
/// from these starts under `gradient = fd`: the inner solves, finite-differenced too, often
/// miss the leg's tolerance, and the EBE guard then rejects the probes. Before, both were
/// reported converged (macOS arm64): `mm_iv` 121 above; `mm_oral` 192 above, its last leg
/// started on a rejected point and ended higher; and `mm_oral` 224 above, no probe usable, so
/// its one leg saw a zero gradient and gained nothing.
///
/// Which way a fit goes from such a start turns on small changes, so the assertion is on the
/// verdict: converged only at the optimum. That takes 14 s on macOS arm64 and 1029 s in the
/// `Tests + coverage` job, so it runs nightly;
/// [`a_leg_that_cannot_judge_a_stop_does_not_verify_it_per_pr`] is the per-PR copy.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn a_leg_that_cannot_judge_a_stop_does_not_verify_it() {
    converges_only_at_the_optimum("mm_iv", [1.3, 0.7, 1.2, 1.0], Optimizer::NloptLbfgs, None);
    converges_only_at_the_optimum("mm_oral", [0.75, 0.75, 1.4, 1.4], Optimizer::Slsqp, None);
    converges_only_at_the_optimum("mm_oral", [1.3, 0.7, 1.2, 0.8], Optimizer::Slsqp, None);
}

/// Per PR: the case whose leg starts on a rejected point, and the one whose gradient cannot be
/// formed. The budget bounds the time on a platform that goes another way.
#[test]
fn a_leg_that_cannot_judge_a_stop_does_not_verify_it_per_pr() {
    converges_only_at_the_optimum("mm_iv", [1.3, 0.7, 1.2, 1.0], Optimizer::NloptLbfgs, Some(20));
    converges_only_at_the_optimum("mm_oral", [1.3, 0.7, 1.2, 0.8], Optimizer::Slsqp, Some(20));
}

/// Fit `examples/{name}` under `gradient = fd` from its initial θ times `scale`: converged only
/// within 0.01 of the exact gradient's optimum.
///
/// The leg takes the reconverged gradient, as on a model without an exact one: on the exact
/// one these fits reach the optimum (`a_leg_on_the_exact_gradient_reaches_the_optimum`).
fn converges_only_at_the_optimum(
    name: &str, scale: [f64; 4], optimizer: Optimizer, fd_maxiter: Option<usize>,
) {
    use crate::types::GradientMethod::{Auto, Fd};
    let prep =
        crate::prepare_run(&format!("examples/{name}.ferx"), Some(&format!("data/{name}.csv")))
            .expect("prepares");
    let mut model = prep.parsed.model;
    let mut init = prep.init_params.clone();
    for (t, s) in init.theta.iter_mut().zip(scale) {
        *t *= s;
    }
    let mut fit = |method, optimizer, maxiter| {
        model.gradient_method = method;
        let file = prep.parsed.fit_options.clone();
        let opts = FitOptions {
            verbose: false,
            run_covariance_step: false,
            optimizer,
            outer_maxiter: Option::unwrap_or(maxiter, file.outer_maxiter),
            ..file
        };
        VERIFY_LEG_NO_EXACT_GRADIENT.with(|c| c.set(true));
        let r =
            with_verify_leg(true, || optimize_population(&model, &prep.population, &init, &opts));
        VERIFY_LEG_NO_EXACT_GRADIENT.with(|c| c.set(false));
        r
    };
    let (exact, _) = fit(Auto, Optimizer::NloptLbfgs, None);
    assert!(exact.converged && exact.ofv.is_finite(), "{name}: {:?}", exact.warnings);
    let (fd, legs) = fit(Fd, optimizer, fd_maxiter);
    let above = fd.ofv - exact.ofv;
    eprintln!("MEASURE {name}: {above:+.4}, converged {}, {legs:?}", fd.converged);
    assert!(above.is_finite());
    // A capped fit can spend its budget before a leg.
    assert!(fd_maxiter.is_some() || !legs.is_empty(), "{name}: fixture runs a leg");
    assert!(!fd.converged || above < 1e-2, "{name}: converged {above:+.4} above the optimum");
}

/// Under `gradient = fd` the verification leg takes the exact gradient where the model has one
/// (#3721), inner solves included. From these starts, 121 to 224 above the optimum on the
/// reconverged gradient, every fit ends at it, converged, and every coordinate is formed.
#[test]
fn a_leg_on_the_exact_gradient_reaches_the_optimum() {
    use crate::types::GradientMethod::{Auto, Fd};
    for (name, scale, optimizer) in [
        ("mm_iv", [1.3, 0.7, 1.2, 1.0], Optimizer::NloptLbfgs),
        ("mm_oral", [0.75, 0.75, 1.4, 1.4], Optimizer::Slsqp),
        ("mm_oral", [1.3, 0.7, 1.2, 0.8], Optimizer::Slsqp),
    ] {
        let prep =
            crate::prepare_run(&format!("examples/{name}.ferx"), Some(&format!("data/{name}.csv")))
                .expect("prepares");
        let mut model = prep.parsed.model;
        let mut init = prep.init_params.clone();
        for (t, s) in init.theta.iter_mut().zip(scale) {
            *t *= s;
        }
        let mut fit = |method, optimizer, leg| {
            model.gradient_method = method;
            let opts = FitOptions {
                verbose: false,
                run_covariance_step: false,
                optimizer,
                ..prep.parsed.fit_options.clone()
            };
            with_verify_leg(leg, || optimize_population(&model, &prep.population, &init, &opts))
        };
        let (exact, _) = fit(Auto, Optimizer::NloptLbfgs, true);
        assert!(exact.converged && exact.ofv.is_finite(), "{name}: {:?}", exact.warnings);
        let (stalled, _) = fit(Fd, optimizer, false);
        let (fd, legs) = fit(Fd, optimizer, true);
        eprintln!(
            "MEASURE {name}: {:+.4} without the leg, {:+.3e} with it",
            stalled.ofv - exact.ofv,
            fd.ofv - exact.ofv
        );
        assert!(stalled.ofv - exact.ofv > 5.0, "{name}: the main search stays on fd");
        assert!(legs.iter().all(|l| l.unformed == 0), "{name}: {legs:?}");
        assert!(fd.converged, "{name}: {:?}", fd.warnings);
        assert!((fd.ofv - exact.ofv).abs() < 1e-2, "{name}: {} vs {}", fd.ofv, exact.ofv);
    }
}

/// The population gradient reports how many of its own coordinates no probe could form
/// (#3718), and nothing of an earlier one's. With an unreachable inner tolerance, no iterations
/// to spend and no unconverged subject allowed, the EBE guard rejects the probes that move the
/// modes, so the reconverged gradient at interval 2's first evaluation misses coordinates: all
/// but σ's. Its second evaluation takes the exact gradient, which misses none, and neither
/// does the reconverged one at the ordinary inner settings.
#[test]
fn the_population_gradient_reports_its_own_unformed_coordinates() {
    let log = OuterFdDeclineLog::new(1);
    log.record_unformed(&GatedDiff { grad: vec![0.0; 4], nonfinite: vec![1], missing: vec![0, 3] });
    assert_eq!(log.unformed.load(std::sync::atomic::Ordering::Relaxed), 3, "both kinds");

    let prep = crate::prepare_run("examples/one_cpt_iv.ferx", Some("data/one_cpt_iv.csv"))
        .expect("prepares");
    let (model, pop, params) = (&prep.parsed.model, &prep.population, &prep.init_params);
    let n = pop.subjects.len();
    let crate::estimation::parameterization::PackedStart { packed: x, bounds, .. } =
        crate::estimation::parameterization::pack_with_bounds(params);
    let base = FitOptions { reconverge_gradient_interval: 2, ..prep.parsed.fit_options.clone() };
    let (ehs, hms, _, kappas) = run_inner_loop_warm(
        model,
        pop,
        params,
        base.inner_maxiter,
        base.inner_tol,
        None,
        None,
        0,
        0,
    );
    let starved = FitOptions {
        inner_tol: 1e-300,
        inner_maxiter: 0,
        max_unconverged_frac: 0.0,
        min_obs_for_convergence_check: 0,
        ..base.clone()
    };
    let free = packed_fixed_mask(params).iter().filter(|f| !**f).count();
    let declines = OuterFdDeclineLog::new(n);
    let mut idx = 0;
    let mut unformed = |opts: &FitOptions| {
        let g = population_gradient(
            &x,
            n,
            params,
            model,
            pop,
            &ehs,
            &hms,
            &kappas,
            &bounds,
            opts,
            &mut idx,
            OuterTrial::unknown(),
            &declines,
        );
        (g.iter().filter(|v| **v != 0.0).count(), declines.unformed.load(Ordering::Relaxed))
    };
    let (formed, missing) = unformed(&starved);
    assert!(missing > 0 && formed + missing == free, "{formed} formed, {missing} not");
    assert_eq!(unformed(&starved), (free, 0), "exact");
    assert_eq!(unformed(&base), (free, 0), "reconverged, every probe scored");
}

/// The two vetoes on a leg that passed the settle test (#3718), scripted, each beside the same
/// leg without its cause.
#[test]
fn a_settled_leg_with_no_gradient_or_no_start_is_not_verified() {
    use nlopt::{FailState as F, SuccessState as S};
    let fail: NloptReturn = Err((F::Failure, 0.0));
    let leg = |ret, best: f64, first: Option<f64>, unformed| UnprofiledLeg {
        ret,
        gain: first.map_or(f64::NAN, |f| f - best),
        best: Some(best),
        first,
        unformed,
    };
    let run = |legs: Vec<UnprofiledLeg>| {
        let mut it = legs.into_iter();
        let (_, end, verified, _) = unprofiled_verify_legs(
            fail,
            true,
            |r| unprofiled_stop_needs_verify(r, false, true, true),
            || 100,
            |_| it.next(),
        );
        (end, verified)
    };
    assert_eq!(run(vec![leg(fail, 1.0, Some(1.0), 0)]), (PolishEnd::Settled, true));
    assert_eq!(
        run(vec![leg(fail, 1.0, Some(1.0), 3)]),
        (PolishEnd::GradientUnformed { coordinates: 3 }, false)
    );
    // Only the last leg's gradient counts: a later leg formed its own.
    let recovered = vec![leg(fail, 1.0, Some(9.0), 3), leg(fail, 1.0, Some(1.0), 0)];
    assert_eq!(run(recovered), (PolishEnd::Settled, true));
    // `mm_oral`'s measured legs: the second, off a rejected start, ended 1670 higher.
    let first = || leg(fail, -261.095, Some(-256.998), 0);
    assert_eq!(run(vec![first(), leg(fail, 1409.077, None, 0)]), (PolishEnd::StartRejected, false));
    assert_eq!(
        run(vec![first(), leg(fail, 1409.077, Some(1410.0), 0)]),
        (PolishEnd::Settled, true)
    );
    // Every leg's start rejected, each ending lower: the cap, for the same reason.
    let falling = (0..MAX_POLISH_LEGS).map(|k| leg(fail, -(k as f64), None, 0)).collect();
    assert_eq!(run(falling), (PolishEnd::StartRejected, false));
    // A leg the budget ended keeps its budget verdict.
    let spent = leg(Ok((S::MaxEvalReached, 0.0)), 1.0, None, 3);
    assert_eq!(run(vec![spent]), (PolishEnd::Settled, false));
}

/// Legs that never scored the stop, because the EBE guard rejected the first one's start, do
/// not replace it by a worse point (#3722): the fit reports the stop, its gradient and its EBEs,
/// as not converged. `mm_oral` with `gradient = fd`, `slsqp` and a budget of 20 went from
/// −340.69 to 371.97 on macOS arm64 and improved on Linux (before #1688), so the loss is forced here
/// (`UNPROFILED_VERIFY_LOSE_THE_STOP`).
#[test]
fn legs_that_never_scored_the_stop_do_not_replace_it_by_a_worse_point() {
    let prep =
        crate::prepare_run("examples/one_cpt_infusion.ferx", Some("data/one_cpt_infusion.csv"))
            .expect("prepares");
    let opts = FitOptions {
        verbose: false,
        run_covariance_step: false,
        optimizer: Optimizer::NloptLbfgs,
        ..prep.parsed.fit_options.clone()
    };
    let fit = |leg| {
        with_verify_leg(leg, || {
            optimize_population(&prep.parsed.model, &prep.population, &prep.init_params, &opts)
        })
    };
    let (stop, _) = fit(false);
    let lose = |rejected| {
        HELD_SOLVE_AT_RESTORED.with(|c| c.set(None));
        UNPROFILED_VERIFY_LOSE_THE_STOP.with(|c| c.set(Some(rejected)));
        let r = fit(true);
        UNPROFILED_VERIFY_LOSE_THE_STOP.with(|c| c.set(None));
        r
    };
    // The same legs behind a first one that did score its start replace the stop.
    let (replaced, legs) = lose(false);
    assert!(legs[0].first.is_some() && replaced.ofv > stop.ofv + 0.1, "{}", replaced.ofv);
    let (after, legs) = lose(true);
    let held_at_restored = HELD_SOLVE_AT_RESTORED.with(|c| c.get());
    assert_eq!(held_at_restored, Some(true), "the stop's own EBE state");
    eprintln!("MEASURE lost stop: {} -> {}, {legs:?}", stop.ofv, after.ofv);
    assert!(legs[0].first.is_none(), "fixture: its start was rejected");
    let lowest = legs.iter().filter_map(|l| l.best).fold(f64::INFINITY, |a, b| {
        assert!(b.is_finite());
        a.min(b)
    });
    assert!(lowest > stop.ofv + 0.1, "fixture: the legs ended above the stop: {lowest}");
    assert!(stop.converged && !after.converged);
    assert_eq!(after.params.theta, stop.params.theta);
    assert_eq!(after.ofv, stop.ofv);
    assert_eq!(after.final_gradient, stop.final_gradient, "the stop's own gradient");
    assert_eq!(after.eta_hats, stop.eta_hats, "the stop's own EBEs");
    let warned = |w: &String| w.contains("stopped at a point that could not be verified");
    assert!(after.warnings.iter().any(warned), "{:?}", after.warnings);

    let lost = |end, scored, legs| legs_lost_the_stop(end, scored, -340.69, legs);
    let (settled, rejected) = (PolishEnd::Settled, Some(PolishEnd::StartRejected));
    let capped = PolishEnd::LegCapReached { last_gain: 1.0 };
    assert_eq!(lost(settled, false, Some(371.97)), rejected);
    assert_eq!(lost(capped, false, Some(371.97)), rejected);
    // Its gradient is missing at the legs' end, not at the stop the fit reports.
    let unformed = PolishEnd::GradientUnformed { coordinates: 7 };
    assert_eq!(lost(unformed, false, Some(371.97)), rejected);
    assert_eq!(lost(unformed, false, Some(-440.79)), None);
    assert_eq!(lost(PolishEnd::BudgetSpent, false, Some(371.97)), Some(PolishEnd::BudgetSpent));
    // Lower, or within the scoring's own spread; no leg; a leg that did score the stop.
    assert_eq!(lost(settled, false, Some(-440.79)), None);
    assert_eq!(lost(settled, false, Some(-340.65)), None);
    assert_eq!(lost(settled, false, None), None);
    assert_eq!(lost(settled, true, Some(371.97)), None);
}

/// The unformed-coordinate count is read at the leg's best point, also where that point was
/// first scored without a gradient and scores a little higher with one, as under SLSQP. A
/// gradient at another, higher point leaves it alone.
#[test]
fn a_leg_counts_unformed_coordinates_at_its_best_point() {
    let mut best = BestPoint::new();
    assert!(gradient_is_at_the_incumbent(best.get(), &[1.0, 2.0], 5.0), "the first point");
    best.observe(1, &[1.0, 2.0], 5.0, 5.0);
    assert!(gradient_is_at_the_incumbent(best.get(), &[1.5, 2.0], 4.9), "a lower one");
    assert!(gradient_is_at_the_incumbent(best.get(), &[1.0, 2.0], 5.01), "the same one again");
    assert!(!gradient_is_at_the_incumbent(best.get(), &[1.5, 2.0], 5.0), "another one");
}

/// The same through a fit with `slsqp`, whose line search scores the points it accepts without
/// a gradient first: a leg's count comes from the last gradient at its best point. It came
/// from an earlier one, so a leg could report 0 where seven coordinates had no gradient
/// (`mm_oral`, `gradient = fd`).
#[test]
fn an_slsqp_leg_counts_unformed_coordinates_at_its_best_point() {
    let prep =
        crate::prepare_run("examples/one_cpt_infusion.ferx", Some("data/one_cpt_infusion.csv"))
            .expect("prepares");
    let mut model = prep.parsed.model;
    model.gradient_method = crate::types::GradientMethod::Fd;
    let opts = FitOptions {
        verbose: false,
        run_covariance_step: false,
        optimizer: Optimizer::Slsqp,
        ..prep.parsed.fit_options.clone()
    };
    LEG_COUNT_AT_BEST.with(|c| c.borrow_mut().clear());
    LEG_GRADIENT_POINTS.with(|p| *p.borrow_mut() = Some(Vec::new()));
    with_verify_leg(true, || {
        optimize_population(&model, &prep.population, &prep.init_params, &opts)
    });
    LEG_GRADIENT_POINTS.with(|p| *p.borrow_mut() = None);
    let counts = LEG_COUNT_AT_BEST.with(|c| c.take());
    eprintln!("MEASURE slsqp counts: {counts:?}");
    let at_best: Vec<_> = counts.iter().filter_map(|&(n, at)| Some((n, at?))).collect();
    assert!(at_best.iter().any(|&(_, at)| at > 1), "fixture: a leg moved: {counts:?}");
    assert!(at_best.iter().all(|&(n, at)| n == at), "{counts:?}");
}

/// A verification leg whose exact gradient is not finite takes the reconverged gradient, not
/// the fixed-EBE one it verifies a stop of (#3718).
#[test]
fn a_leg_without_a_finite_exact_gradient_reconverges() {
    use crate::types::GradientMethod::Fd;
    let prep =
        crate::prepare_run("examples/one_cpt_infusion.ferx", Some("data/one_cpt_infusion.csv"))
            .expect("prepares");
    let mut model = prep.parsed.model;
    model.gradient_method = Fd;
    let (model, pop, init) = (&model, &prep.population, &prep.init_params);
    let options = prep.parsed.fit_options.clone();
    let x = pack_params(init);
    let bounds = compute_bounds(init);
    let mu_k = compute_mu_k(model, &init.theta, options.mu_referencing);
    let solve = inner_solve_polled(model, pop, init, &mu_k, None, &options, None);
    let gradient = |interval: usize| {
        let o = FitOptions { reconverge_gradient_interval: interval, ..options.clone() };
        let log = OuterFdDeclineLog::new(pop.subjects.len());
        population_gradient(
            &x,
            pop.subjects.len(),
            init,
            model,
            pop,
            &solve.etas,
            &solve.h_mats,
            &solve.kappas,
            &bounds,
            &o,
            &mut 0,
            OuterTrial::unknown(),
            &log,
        )
    };
    let (fixed_ebe, reconverged) = (gradient(0), gradient(1));
    let far = |a: &[f64], b: &[f64]| {
        a.iter().zip(b).fold(0.0, |m: f64, (a, b)| {
            assert!(a.is_finite() && b.is_finite());
            m.max((a - b).abs())
        })
    };
    assert!(far(&fixed_ebe, &reconverged) > 1.0, "fixture: the two gradients differ");
    let pool = crate::pool::ExactGradientPool::lease(&options).expect("a pool");
    let in_leg = pool.run(|| {
        EXACT_GRADIENT_NOT_FINITE.with(|c| c.set(true));
        let g = gradient(0);
        EXACT_GRADIENT_NOT_FINITE.with(|c| c.set(false));
        g
    });
    let gap = far(&in_leg, &reconverged);
    eprintln!(
        "MEASURE fallback: to reconverged {gap:.3e}, to fixed-EBE {:.3e}",
        far(&in_leg, &fixed_ebe)
    );
    assert!(gap < 1e-2, "{gap}");
}

/// The fallback warning of a `gradient = fd` fit is about its re-run, and does not deny the
/// reported method; any other fit's keeps its own sentence.
#[test]
fn a_restart_only_fallback_warning_says_so() {
    let prep =
        crate::prepare_run("examples/warfarin.ferx", Some("data/warfarin.csv")).expect("prepares");
    let log = OuterFdDeclineLog::new(prep.population.subjects.len());
    log.record(0);
    let warn = |restart| {
        outer_fd_fallback_warning_in(&prep.population, &log, restart).expect("a decline warns")
    };
    let (restart, fit) = (warn(true), warn(false));
    assert!(restart.contains("during the re-run that verified the optimizer's stop"), "{restart}");
    assert!(restart.contains("The search before it ran on finite differences"), "{restart}");
    assert!(!restart.contains("model-level route"), "{restart}");
    assert!(fit.contains("held during this fit") && fit.contains("model-level route"), "{fit}");
    assert!(!fit.contains("re-run"), "{fit}");
}

/// A fit picks the re-run's wording under `gradient = fd` only.
#[test]
fn a_fd_fits_fallback_warning_is_about_its_restart() {
    use crate::types::GradientMethod::{Auto, Fd};
    let prep =
        crate::prepare_run("examples/one_cpt_infusion.ferx", Some("data/one_cpt_infusion.csv"))
            .expect("prepares");
    let (mut model, mut pop) = (prep.parsed.model, prep.population);
    // A dose no other test has: the seam matches a subject by content, for the whole process.
    pop.subjects[0].doses = vec![DoseEvent::new(0.0, 100.5, 1, 100.0, false, 0.0)];
    pop.subjects[0].id = "DECLINES_IN_THE_RESTART".into();
    crate::parser::model_parser::rhs_regcode::kernel_jit::fail_plans_of(&pop.subjects[0]);
    let opts = FitOptions {
        verbose: false,
        run_covariance_step: false,
        optimizer: Optimizer::NloptLbfgs,
        ..prep.parsed.fit_options.clone()
    };
    let mut about_the_restart = |method| {
        model.gradient_method = method;
        let (r, legs) =
            with_verify_leg(true, || optimize_population(&model, &pop, &prep.init_params, &opts));
        assert!(!legs.is_empty(), "fixture: a leg ran");
        let w = r.warnings.iter().find(|w| w.contains("exact analytic outer gradient at the EBE"));
        w.expect("the declined subject is reported").contains("during the re-run")
    };
    assert!(about_the_restart(Fd));
    assert!(!about_the_restart(Auto));
}

/// The slow re-run of a wide model's stop is announced once (#3721), above 64 free
/// parameters, and only on the reconverged gradient.
#[test]
fn a_restart_says_what_it_cost_or_that_it_was_exact() {
    assert_eq!(costly_restart_warning(64), None);
    let w = costly_restart_warning(65).expect("above the limit");
    assert!(w.contains("re-solves every subject's EBEs 130 times"), "{w}");
    assert!(w.contains("twice for each of 65 free parameters"), "{w}");
    assert!(w.contains("can take most of the fit's time"), "{w}");
    assert!(w.contains("This model has no exact gradient"), "{w}");

    let prep =
        crate::prepare_run("examples/one_cpt_infusion.ferx", Some("data/one_cpt_infusion.csv"))
            .expect("prepares");
    let mut model = prep.parsed.model;
    let opts = FitOptions {
        verbose: false,
        run_covariance_step: false,
        optimizer: Optimizer::NloptLbfgs,
        ..prep.parsed.fit_options.clone()
    };
    let mut announced = |method, limit, no_exact| {
        model.gradient_method = method;
        VERIFY_LEG_NO_EXACT_GRADIENT.with(|c| c.set(no_exact));
        COSTLY_RESTART_ABOVE.with(|o| o.set(limit));
        let (r, legs) = with_verify_leg(true, || {
            optimize_population(&model, &prep.population, &prep.init_params, &opts)
        });
        COSTLY_RESTART_ABOVE.with(|o| o.set(None));
        VERIFY_LEG_NO_EXACT_GRADIENT.with(|c| c.set(false));
        assert!(!legs.is_empty(), "fixture: a leg ran");
        let count = |text| r.warnings.iter().filter(|w| w.contains(text)).count();
        (
            count("which can take most of the fit's time"),
            count("was verified by a re-run on the exact analytic gradient"),
        )
    };
    use crate::types::GradientMethod::{Auto, Fd};
    // (slow re-run, re-run on the exact gradient)
    assert_eq!(announced(Fd, Some(0), true), (1, 0));
    assert_eq!(announced(Fd, None, true), (0, 0), "a small model");
    assert_eq!(announced(Fd, Some(0), false), (0, 1), "the leg takes the exact gradient");
    assert_eq!(announced(Auto, Some(0), true), (0, 0), "the fit is on the exact gradient");
}

/// Each veto's warning names its own cause and not the other's, the verdict, and the way out.
#[test]
fn the_unverified_stop_warnings_name_their_cause() {
    let gradient = gradient_unformed_warning(3);
    let start = verify_start_rejected_warning();
    assert!(gradient.contains("gradient could not be formed for 3 parameter(s)"), "{gradient}");
    assert!(gradient.contains("could not be evaluated on either side"), "{gradient}");
    assert!(gradient.contains("may be far from the optimum"), "{gradient}");
    assert!(start.contains("could not be verified"), "{start}");
    assert!(start.contains("too many subjects' EBEs did not converge"), "{start}");
    assert!(!gradient.contains("EBEs") && !start.contains("could not be formed"));
    for w in [gradient, start] {
        assert!(w.contains("not reported as converged"), "{w}");
        assert!(w.contains("Remove `gradient = fd` if it is set"), "{w}");
        assert!(w.contains("or use `optimizer = bobyqa`"), "{w}");
    }
}

/// Every exit of the #2462 loop, with the legs scripted.
#[test]
fn unprofiled_verify_legs_settle_cap_and_budget() {
    use nlopt::{FailState as F, SuccessState as S};
    let fail: NloptReturn = Err((F::Failure, 0.0));
    let run = |first_needs: bool, budget: u32, legs: Vec<(NloptReturn, f64, Option<f64>)>| {
        let mut it = legs.into_iter();
        let mut ran = 0usize;
        let (last, end, verified, net) = unprofiled_verify_legs(
            fail,
            first_needs,
            |r| unprofiled_stop_needs_verify(r, false, true, true),
            || budget,
            |_| {
                ran += 1;
                it.next().map(|(ret, gain, best)| UnprofiledLeg {
                    ret,
                    gain,
                    best,
                    first: best.map(|b: f64| b + gain),
                    unformed: 0,
                })
            },
        );
        (last, end, verified, ran, net)
    };
    // A genuine stop: one leg, settled on its gain, verified although it ended `Failure`.
    let (last, end, verified, ran, net) = run(true, 100, vec![(fail, 5.9e-6, Some(1.0))]);
    assert_eq!((end, verified, ran, net), (PolishEnd::Settled, true, 1, None));
    assert!(matches!(last, Err((F::Failure, _))));
    // A stuck stop (#2507): the first leg descends 4e-4, under the noise floor, and settles
    // there; the second, scripted, never runs.
    let (_, end, verified, ran, _) =
        run(true, 100, vec![(fail, 4.0e-4, Some(1.0)), (fail, 2.2e-7, Some(1.0))]);
    assert_eq!((end, verified, ran), (PolishEnd::Settled, true, 1));
    // A first leg above the floor is followed by one that settles on its gain.
    let (_, end, verified, ran, _) =
        run(true, 100, vec![(fail, 2.0e-3, Some(1.0)), (fail, 2.2e-7, Some(1.0))]);
    assert_eq!((end, verified, ran), (PolishEnd::Settled, true, 2));
    // ctmm_pd_2state's measured legs (#2482). Its first leg gained 9.1e-5, under the
    // noise floor, so since #2507 it settles there and the second never runs.
    let ctmm = |first_gain: f64| {
        vec![
            (fail, first_gain, Some(709.032_639_6)),
            (fail, 1.657e-4, Some(709.032_564_7)),
            (fail, 1.635e-4, Some(709.032_574_4)),
        ]
    };
    let (_, end, verified, ran, _) = run(true, 100, ctmm(9.102e-5));
    assert_eq!((end, verified, ran), (PolishEnd::Settled, true, 1));
    // The same legs behind a first leg above the floor reach #2482's resolution test: the
    // second ended 7.5e-5 below the first, inside the 9.1e-5 between its start's two
    // scores, so it settles there; under the `net ≤ 0` test alone a third leg ran.
    let (_, end, verified, ran, net) = run(true, 100, ctmm(2.0e-3));
    assert_eq!((end, verified, ran), (PolishEnd::Settled, true, 2));
    assert!(net.is_some_and(|d| (d - 7.49e-5).abs() < 1e-7), "{net:?}");
    // A creeper whose every leg descends further: the cap, not verified. The net change
    // returned is the last leg's (5e-3 below the third), not an earlier one's (1e-3, 3e-3).
    let creeper: Vec<_> = (0..MAX_POLISH_LEGS + 1)
        .map(|k| {
            let gain = if k == 0 { 2.0e-3 } else { 1.0e-4 };
            (fail, gain, Some(10.0 - 1e-3 * (k * k) as f64))
        })
        .collect();
    let (_, end, verified, ran, net) = run(true, 100, creeper);
    assert_eq!(end, PolishEnd::LegCapReached { last_gain: 1.0e-4 });
    assert!(!verified);
    assert_eq!(ran, MAX_POLISH_LEGS);
    let net = net.expect("a net change after four legs");
    assert!((net - 5.0e-3).abs() < 1e-12, "the last leg's net, 9e-3 − 4e-3: {net}");
    // MM's noise: in-leg gains of 2e-3, but the second leg ends above the first.
    let (_, end, verified, ran, _) =
        run(true, 100, vec![(fail, 2.2e-3, Some(10.0)), (fail, 2.0e-3, Some(10.0006))]);
    assert_eq!((end, verified, ran), (PolishEnd::Settled, true, 2));
    // #2507: the net change is against the lowest feasible leg so far, the point the fit
    // restores. A leg with no feasible evaluation in between does not erase it: the third
    // leg ends 5e-4 above the first and settles on that, although its own gain is MM-sized.
    let (_, end, verified, ran, net) = run(
        true,
        100,
        vec![
            (fail, 2.0e-3, Some(10.0)),
            (fail, f64::NAN, None),
            (fail, 2.0e-3, Some(10.0005)),
            (fail, 1e-9, Some(9.0)),
        ],
    );
    assert_eq!((end, verified, ran), (PolishEnd::Settled, true, 3));
    assert!(net.is_some_and(|d| (d + 5e-4).abs() < 1e-9), "{net:?}");
    // A leg with no feasible evaluation does not settle, nor give itself a `net`.
    let (_, end, _, ran, _) = run(
        true,
        100,
        vec![(fail, f64::NAN, None), (fail, 2.0e-3, Some(10.0)), (fail, 1e-9, Some(10.0))],
    );
    assert_eq!((end, ran), (PolishEnd::Settled, 3));
    // A leg the budget ended: settled on its status, not verified.
    let (last, end, verified, _, _) =
        run(true, 100, vec![(Ok((S::MaxEvalReached, 0.0)), 1e-2, Some(1.0))]);
    assert_eq!((end, verified), (PolishEnd::Settled, false));
    assert!(matches!(last, Ok((S::MaxEvalReached, _))));
    // Nothing to verify, no budget to verify with, and a leg that could not start.
    let (_, end, verified, ran, _) = run(false, 100, vec![]);
    assert_eq!((end, verified, ran), (PolishEnd::NotNeeded, false, 0));
    assert_eq!(run(true, 0, vec![]).1, PolishEnd::BudgetSpent);
    assert_eq!(run(true, 100, vec![]).1, PolishEnd::Skipped);
}

/// #2462 review: each number in the cap warning is attributed to what it measures, so a
/// swap of the two, or a gain sold as the leg-to-leg change, fails here.
#[test]
fn unprofiled_verify_cap_warning_names_the_last_gain() {
    let w = unprofiled_verify_cap_warning(1.234e-4, Some(5.678e-5));
    assert!(w.contains("ended 5.678e-5 below the leg before it"), "{w}");
    assert!(w.contains("lowered the objective by 1.234e-4 from its own first evaluation"), "{w}");
    assert!(w.contains(&format!("{MAX_POLISH_LEGS} verification legs")), "{w}");
    assert!(w.contains("not reported as converged"), "{w}");
    assert!(w.contains("re-run from these estimates"), "{w}");
    // With no net change (a leg with no feasible evaluation) the clause is left out, not
    // filled with a made-up number.
    let w = unprofiled_verify_cap_warning(1.234e-4, None);
    assert!(!w.contains("below the leg before it"), "{w}");
    assert!(w.contains("the last lowered the objective by 1.234e-4"), "{w}");
}

/// #2462 review: a verified stop keeps the `left_init` guard only where the verdict before
/// the leg had it, the plateau rule's stops.
#[test]
fn verified_stop_needs_left_init_only_where_the_plateau_rule_did() {
    use nlopt::{FailState as F, SuccessState as S};
    for s in [S::Success, S::FtolReached, S::XtolReached, S::StopValReached] {
        assert!(!verified_stop_needs_left_init(&Ok((s, 0.0)), false), "{s:?}");
        assert!(verified_stop_needs_left_init(&Ok((s, 0.0)), true), "latched {s:?}");
    }
    assert!(!verified_stop_needs_left_init(&Err((F::RoundoffLimited, 0.0)), false));
    assert!(verified_stop_needs_left_init(&Err((F::Failure, 0.0)), false));
    assert!(verified_stop_needs_left_init(&Err((F::ForcedStop, 0.0)), false));
}

/// #2462 review: under the verification a spent budget is final even on a latched stop,
/// which the leg never got to unlatch; the BOBYQA polish keeps #1530's plateau check.
#[test]
fn a_spent_verification_budget_is_not_sent_to_the_plateau_check() {
    use PolishEnd as P;
    // The latched, budget-spent stop: final under the leg, judged without it.
    assert!(!stop_needs_plateau_check_after_legs(true, P::BudgetSpent, false, true, true));
    assert!(stop_needs_plateau_check_after_legs(false, P::BudgetSpent, false, true, true));
    // Nor does a stop no leg scored.
    assert!(!stop_needs_plateau_check_after_legs(true, P::StartRejected, false, true, true));
    // Every other end leaves #1530's rule as it was.
    for end in [P::NotNeeded, P::Settled, P::Skipped, P::LegCapReached { last_gain: 1.0 }] {
        assert!(stop_needs_plateau_check_after_legs(true, end, false, true, true));
        assert!(!stop_needs_plateau_check_after_legs(true, end, false, true, false));
    }
}

/// A2's unprofiled twin (`nonmem_anchor/profile_mbma_fit.ferx` with the block declared
/// `(0.0, -50.0, 50.0)`), prepared from a temporary file, and NONMEM's objective.
fn a2_unprofiled() -> (crate::PreparedRun, f64) {
    let ext = std::fs::read_to_string("nonmem_anchor/results/profile_mbma.ext").expect("ext");
    let nm: f64 = ext
        .lines()
        .find(|l| l.trim_start().starts_with("-1000000000"))
        .and_then(|l| l.split_whitespace().last())
        .expect("final row")
        .parse()
        .expect("objective");
    let text = std::fs::read_to_string("nonmem_anchor/profile_mbma_fit.ferx").expect("model");
    assert!(text.contains("](0.0) profile"), "fixture moved");
    let path = std::env::temp_dir().join(format!(
        "ferx_2462_a2_{}_{:?}.ferx",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&path, text.replace("](0.0) profile", "](0.0, -50.0, 50.0)"))
        .expect("writes the fixture");
    let prep = crate::api::prepare_run(
        path.to_str().expect("utf-8 path"),
        Some("nonmem_anchor/profile_mbma.csv"),
    );
    let _ = std::fs::remove_file(&path);
    (prep.expect("prepares"), nm)
}

/// Runs `f` with the #2462 leg on or off on this thread, and the legs it ran.
fn with_verify_leg<R>(on: bool, f: impl FnOnce() -> R) -> (R, Vec<UnprofiledLeg>) {
    UNPROFILED_VERIFY_OFF.with(|o| o.set(!on));
    UNPROFILED_VERIFY_LEGS.with(|v| v.borrow_mut().clear());
    let r = f();
    UNPROFILED_VERIFY_OFF.with(|o| o.set(false));
    (r, UNPROFILED_VERIFY_LEGS.with(|v| v.borrow_mut().split_off(0)))
}

/// #2462, the stuck side. From (TVE0, EMAX, ET50) = (60, 6, 3.2) at `inner_tol = 1e-3`, A2's
/// unprofiled fit stops converged 1.94e-4 above NONMEM, and a warm-seeded leg from that
/// incumbent descends the gap. With the leg the fit ends in NONMEM's band; with it switched off
/// the same fit still reports the stuck stop converged, so the pair straddles the leg.
///
/// The start was (55, 5, 3.2) until #2549's EBE warm-start predictor carried that start's
/// leg-less fit into the band (+2.76e-7), then (55, 4, 3.2) until #2597 sized the
/// stagnation window in free coordinates and that start's leg-less fit landed in the band
/// too (+3.08e-7), then (60, 6, 3.2) at the default `inner_tol` (+4.101e-4 stuck, through
/// #2460's floor restart). #3153's opening-step scale moved every start of a 7 × 6 × 5 scan
/// (θ₁ 20–80, θ₂ 2–14, θ₃ 2–6) to within 1.3e-5 of NONMEM without the leg, and no first attempt
/// ends on the floor any more, so there is no restart to hang the leg on. The noise floor that
/// makes a stop stick is the EBE solve's, so the test loosens `inner_tol` to 1e-3 (the leg runs
/// at 1e-10 regardless): of a 3 × 3 scan of starts at that tolerance (θ₁ 40–80, θ₂ 4–8, θ₃ 3.2),
/// 4 of 9 stop above 5e-5 without the leg, and (60, 6, 3.2) is +1.936e-4 without it and −1.9e-5 with it
/// (below NONMEM's value: the loose-tolerance objective is not NONMEM's to 1e-5), Linux x86_64.
#[test]
fn a_stuck_unprofiled_stop_is_verified_into_the_band() {
    // The stuck first stop is a plain search's: on the structured one the leg gains 2.7e-7 only.
    // And an unpredicted one's: with κ̂ predicted the leg-less fit reaches the optimum.
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    let _unpredicted = WarmPredictorOff::new();
    let (prep, nm) = a2_unprofiled();
    let mut init = prep.init_params.clone();
    init.theta[..3].copy_from_slice(&[60.0, 6.0, 3.2]);
    let opts = FitOptions {
        verbose: false,
        run_covariance_step: false,
        inner_tol: 1e-3,
        ..prep.parsed.fit_options.clone()
    };
    let fit = |on: bool| {
        with_verify_leg(on, || {
            optimize_population(&prep.parsed.model, &prep.population, &init, &opts)
        })
    };
    let (with, legs) = fit(true);
    let (without, none) = fit(false);
    eprintln!(
        "A2 (60, 6, 3.2) at inner_tol 1e-3: with the leg Δ {:+.3e} converged {} (leg gains \
         {:?}); without Δ {:+.3e} converged {}",
        with.ofv - nm,
        with.converged,
        legs.iter().map(|l| l.gain).collect::<Vec<_>>(),
        without.ofv - nm,
        without.converged
    );
    assert!(none.is_empty(), "the switch turns the leg off");
    // The leg itself does the work: its gain is the stuck gap, measured 2.14e-4.
    assert!(
        legs.first().is_some_and(|l| l.gain > 1e-4),
        "the first leg must descend from the stuck stop: {legs:?}"
    );
    // Measured −1.9e-5 (Linux x86_64); the profiled A2 anchor's band is 1e-5.
    assert!(
        with.converged && with.ofv - nm < 1e-5,
        "a stuck stop is verified into the band: Δ {:+.3e}, converged {}, {:?}",
        with.ofv - nm,
        with.converged,
        with.warnings
    );
    // The control: without the leg the stop is the 1.94e-4 one, reported converged.
    assert!(
        without.converged && without.ofv - nm > 1e-4,
        "the fixture must still stop stuck without the leg: Δ {:+.3e}, converged {}",
        without.ofv - nm,
        without.converged
    );
}

/// #2462, the leg's own incumbent. From (42, 8, 3.2), which never reaches the floor, A2's
/// unprofiled fit stops converged 3.6e-6 above NONMEM. Its leg gains a few 1e-6 at the
/// tight tolerance, but its first evaluation there sits about 3e-6 *above* the loose
/// best-seen objective at the same point, so a leg ranked in the shared tracker keeps the
/// loose point, ends where no leg at all does, and the stop settles there. With its own
/// incumbent it lands at +2.7e-7.
///
/// The start was (42, 7, 3.2) until #2549 seeded the warm IOV inner solve: its more
/// precise modes carry that start's leg-less fit to +3.7e-7, inside the band, so the
/// control no longer stopped short. Re-measured (Linux x86_64) from a scan of nearby starts:
/// (42, 8, 3.2) +2.747e-7 with the leg, +3.568e-6 without. And again for #3153, whose opening
/// step's objective scale moved that fit to +9.4e-7 without the leg, inside the 1e-6 bound: of
/// the 60 starts scanned (θ₁ 40–46, θ₂ 6–10, θ₃ 3.0–3.4), (40, 7, 3.2) is +2.747e-7 with the
/// leg and +3.430e-6 without.
#[test]
fn an_unprofiled_leg_ranks_its_own_incumbent() {
    // The grid holds a start that stops short under a plain search; under the structured one
    // every fit ends 2.0e-6 to 2.3e-6 above NONMEM, with the leg or without. Nor under a
    // predicted joint mode: there all 60 starts reach +2.7e-7 without the leg.
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    let _unpredicted = WarmPredictorOff::new();
    let (prep, nm) = a2_unprofiled();
    let opts = FitOptions {
        verbose: false,
        run_covariance_step: false,
        ..prep.parsed.fit_options.clone()
    };
    // Whether the leg-less fit stops short of 1e-6 is a round-off-level property of the start
    // (it moves with the CPU's libm: +3.4e-6 here, +2.9e-7 at the first start on CI's), so the
    // premise is searched for over a fixed grid of 60 starts (θ₁ 40–46, θ₂ 6–10, θ₃ 3.0–3.4),
    // in order, like `cold_mode_pair`'s jitters; the claims are asserted on the first start
    // that meets it.
    let mut tried = Vec::new();
    let grid = [40.0, 42.0, 44.0, 46.0].into_iter().flat_map(|a| {
        [7.0, 6.0, 8.0, 9.0, 10.0]
            .into_iter()
            .flat_map(move |b| [3.2, 3.0, 3.4].into_iter().map(move |c| [a, b, c]))
    });
    for st in grid {
        let mut init = prep.init_params.clone();
        init.theta[..3].copy_from_slice(&st);
        let fit = |on| {
            with_verify_leg(on, || {
                optimize_population(&prep.parsed.model, &prep.population, &init, &opts)
            })
        };
        let (with, legs) = fit(true);
        let (without, _) = fit(false);
        eprintln!(
            "A2 {st:?}: with the leg Δ {:+.3e} (leg gains {:?}); without Δ {:+.3e}",
            with.ofv - nm,
            legs.iter().map(|l| l.gain).collect::<Vec<_>>(),
            without.ofv - nm,
        );
        // The claims, at the first start that shows both: the leg's own incumbent reaches the
        // optimum (+2.7e-7 here), and without the leg the fit stops short of it.
        if with.converged && without.converged && with.ofv - nm < 1e-6 && without.ofv - nm > 1e-6 {
            return;
        }
        tried.push((st, with.ofv - nm, without.ofv - nm));
    }
    panic!(
        "no start shows the leg reaching the optimum where the leg-less fit stops short \
         ((start, Δ with the leg, Δ without it)): {tried:?}"
    );
}

/// #2462, the genuine side: warfarin FOCEI / L-BFGS stops at its optimum. A leg from there
/// gains at most 6.3e-11 (Linux aarch64), so it settles on the first and the fit stays
/// converged at the objective it reports without the leg.
#[test]
fn a_genuine_unprofiled_plateau_stays_converged_after_one_leg() {
    use crate::parser::model_parser::parse_model_file;
    let model = parse_model_file(std::path::Path::new("examples/warfarin.ferx")).expect("model");
    let pop = crate::read_nonmem_csv(std::path::Path::new("data/warfarin.csv"), None, None)
        .expect("data");
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer: Optimizer::NloptLbfgs,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let fit = |on| {
        with_verify_leg(on, || optimize_population(&model, &pop, &model.default_params, &opts))
    };
    let (with, legs) = fit(true);
    let (without, _) = fit(false);
    eprintln!(
        "warfarin: with the leg {:.9} converged {} (leg gains {:?}); without {:.9} \
         converged {}",
        with.ofv,
        with.converged,
        legs.iter().map(|l| l.gain).collect::<Vec<_>>(),
        without.ofv,
        without.converged
    );
    assert!(with.converged, "{:?}", with.warnings);
    assert!(without.converged, "{:?}", without.warnings);
    assert_eq!(legs.len(), 1, "one leg settles a genuine stop: {legs:?}");
    assert!(legs[0].gain <= UNPROFILED_VERIFY_GAIN, "{legs:?}");
    assert!((with.ofv - without.ofv).abs() < 1e-6, "{} vs {}", with.ofv, without.ofv);
}

/// A leg from a genuine optimum ends at its first point: warfarin FOCEI / L-BFGS, the
/// fixture above, whose leg gains nothing. The BHHH prediction there is far below
/// [`UNPROFILED_LEG_SETTLED_PREDICTION`], so the leg scores one point instead of running
/// its line searches at `UNPROFILED_VERIFY_INNER_TOL`, and the fit reports the same
/// objective. Mutation (`LEG_SETTLE_OFF`): the leg runs to its own stop.
#[test]
fn a_leg_predicted_to_gain_nothing_ends_at_its_first_point() {
    use crate::parser::model_parser::parse_model_file;
    let model = parse_model_file(std::path::Path::new("examples/warfarin.ferx")).expect("model");
    let pop = crate::read_nonmem_csv(std::path::Path::new("data/warfarin.csv"), None, None)
        .expect("data");
    let opts = FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer: Optimizer::NloptLbfgs,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let fit = |settle: bool| {
        LEG_SETTLE_OFF.with(|o| o.set(!settle));
        LEG_FEASIBLE_EVALS.with(|c| c.set(0));
        let (r, legs) = with_verify_leg(true, || {
            optimize_population(&model, &pop, &model.default_params, &opts)
        });
        LEG_SETTLE_OFF.with(|o| o.set(false));
        (r, legs, LEG_FEASIBLE_EVALS.with(|c| c.get()))
    };
    let (settled, legs, evals) = fit(true);
    let (ran, ran_legs, ran_evals) = fit(false);
    eprintln!(
        "warfarin: settled {:.10} in {evals} leg evaluation(s) {legs:?}; ran {:.10} in \
         {ran_evals} {ran_legs:?}",
        settled.ofv, ran.ofv
    );
    assert!(settled.converged, "{:?}", settled.warnings);
    assert_eq!(legs.len(), 1, "{legs:?}");
    assert_eq!(evals, 1, "the leg scores its first point only");
    assert!(ran_evals > 1, "the fixture's leg must search when not settled: {ran_evals}");
    // The leg the rule cuts short gains nothing: the two fits report one objective.
    assert!((settled.ofv - ran.ofv).abs() < 1e-9, "{} vs {}", settled.ofv, ran.ofv);
}

/// The same on an integrated model, where the leg's own stop is far below what the objective
/// resolves: a joint PK-TTE fit's leg starts where its gradient is zero and ends there. From a
/// first leg that stopped short, at a loose `inner_tol`, the leg descends and ends at a later
/// point, one that scores no lower than its best and is not adopted: every point is asked, with
/// the rows of a gradient the warm-start cache does not take. Both report the objective of the
/// leg left to run.
#[test]
#[cfg(feature = "survival")]
fn an_ode_leg_ends_where_its_own_gradient_is_zero() {
    let src = include_str!("../../examples/pktte_joint.ferx");
    let (model, pop, opts) = load_iov_fixture(src, "data/pktte_joint.csv", usize::MAX);
    for (method, inner_tol) in [(EstimationMethod::FoceI, 1e-5), (EstimationMethod::Foce, 1e-2)] {
        let opts = FitOptions {
            method,
            interaction: method == EstimationMethod::FoceI,
            inner_tol,
            optimizer: Optimizer::NloptLbfgs,
            outer_maxiter: 200,
            ..opts.clone()
        };
        let fit = |settle: bool| {
            LEG_SETTLE_OFF.with(|o| o.set(!settle));
            LEG_FEASIBLE_EVALS.with(|c| c.set(0));
            let (r, legs) = with_verify_leg(true, || {
                optimize_population(&model, &pop, &model.default_params, &opts)
            });
            LEG_SETTLE_OFF.with(|o| o.set(false));
            (r, legs, LEG_FEASIBLE_EVALS.with(|c| c.get()))
        };
        let (settled, legs, evals) = fit(true);
        let (ran, _, ran_evals) = fit(false);
        eprintln!(
            "{method:?}: {:.10} in {evals} leg evaluation(s); ran {:.10} in {ran_evals}",
            settled.ofv, ran.ofv
        );
        assert!(
            settled.converged && legs.len() == 1,
            "{method:?}: {legs:?} {:?}",
            settled.warnings
        );
        // Measured 1 of 12 (FOCEI) and 11 of 14 (FOCE), Linux x86_64.
        assert_eq!(evals > 1, method == EstimationMethod::Foce, "{method:?}: {evals} evaluations");
        assert!(evals < ran_evals, "{method:?}: {evals}, and {ran_evals} when left to run");
        assert!((settled.ofv - ran.ofv).abs() < 1e-9, "{} vs {}", settled.ofv, ran.ofv);
    }
}

/// [`leg_settles_on_prediction`]: at or below the threshold, never without a prediction or
/// on a `NaN` one, and not at A2's worst-predicted leg (1.6e-9 predicted, 1.2e-6 gained).
#[test]
fn a_leg_settles_only_on_a_small_finite_prediction() {
    assert!(leg_settles_on_prediction(Some(0.0)));
    assert!(leg_settles_on_prediction(Some(UNPROFILED_LEG_SETTLED_PREDICTION)));
    assert!(!leg_settles_on_prediction(Some(1.6e-9)));
    assert!(!leg_settles_on_prediction(Some(f64::NAN)));
    assert!(!leg_settles_on_prediction(None));
}

/// #1564: an NLopt fit runs its covariance step once, on the attempt it reports, not once per
/// attempt of its retry and restart chain. A warfarin FOCE refit from its own optimum under
/// L-BFGS never leaves its start, so the #751 held-cap retry runs a second attempt (asserted:
/// two attempts). Each attempt used to finish with its own covariance step, so the fit paid
/// for two and reported one; deferring them leaves exactly one, and the reported fit still
/// carries its matrix and its estimator. Mutation (attempts run their own step again): 3.
#[test]
fn a_retried_nlopt_fit_runs_one_covariance_step() {
    use crate::estimation::covariance::COV_STEPS_RUN;
    use crate::parser::model_parser::parse_model_file;
    let model = parse_model_file(std::path::Path::new("examples/warfarin.ferx")).expect("model");
    let pop = crate::read_nonmem_csv(std::path::Path::new("data/warfarin.csv"), None, None)
        .expect("data");
    let opts = FitOptions {
        method: EstimationMethod::Foce,
        interaction: false,
        optimizer: Optimizer::NloptLbfgs,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let first = optimize_population(&model, &pop, &model.default_params, &opts);
    assert!(first.converged, "{:?}", first.warnings);
    COV_STEPS_RUN.with(|c| c.set(0));
    NLOPT_ATTEMPTS.with(|c| c.set(0));
    let refit = optimize_population(
        &model,
        &pop,
        &first.params,
        &FitOptions { run_covariance_step: true, ..opts.clone() },
    );
    let (steps, attempts) = (COV_STEPS_RUN.with(|c| c.get()), NLOPT_ATTEMPTS.with(|c| c.get()));
    eprintln!("warfarin L-BFGS refit: {attempts} attempts, {steps} covariance steps");
    assert!(attempts >= 2, "the fixture must retry: {attempts} attempt(s)");
    assert_eq!(steps, 1, "one covariance step for {attempts} attempts");
    assert!(
        refit.covariance_matrix.is_some() && refit.covariance_method.is_some(),
        "the reported fit carries its matrix and estimator: {:?}",
        refit.warnings
    );
}

/// #2462 review, finding 1: a refit from a fit's own estimates never leaves its initial
/// estimates, and its success-class stop was converged on its status before the leg. The
/// leg verifies it at the same objective and must not then reject it on `left_init`. Since
/// #2506 the reported refit is the start probe's restart, which the leg verifies the same
/// way.
/// Warfarin FOCE / SLSQP, with the leg-off refit as the control.
#[test]
fn a_refit_from_its_own_optimum_stays_converged_after_the_leg() {
    use crate::parser::model_parser::parse_model_file;
    let model = parse_model_file(std::path::Path::new("examples/warfarin.ferx")).expect("model");
    let pop = crate::read_nonmem_csv(std::path::Path::new("data/warfarin.csv"), None, None)
        .expect("data");
    let opts = FitOptions {
        method: EstimationMethod::Foce,
        interaction: false,
        optimizer: Optimizer::Slsqp,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    };
    let (first, _) =
        with_verify_leg(true, || optimize_population(&model, &pop, &model.default_params, &opts));
    assert!(first.converged, "{:?}", first.warnings);
    let refit =
        |on| with_verify_leg(on, || optimize_population(&model, &pop, &first.params, &opts));
    let (with, legs) = refit(true);
    let (without, _) = refit(false);
    eprintln!(
        "warfarin refit: with the leg {:.9} converged {} (legs {legs:?}); without {:.9} \
         converged {}",
        with.ofv, with.converged, without.ofv, without.converged
    );
    assert!(without.converged, "{:?}", without.warnings);
    // The fixture must reach the leg: a refit with no leg cannot see the verdict.
    assert!(!legs.is_empty(), "the refit's stop must be verified");
    assert!(with.converged, "a verified refit at its optimum stays converged: {:?}", with.warnings);
    // Neither refit leaves its start, so each is the #2506 start probe's restart, reported
    // as its own fit; the two restarts stop at the optimizer's tolerance of the optimum,
    // measured 6.67e-5 apart (Linux x86_64 CI and aarch64 alike). 1e-3 is 15× that and
    // 10× inside the probe's own `START_PROBE_TOL`.
    assert!((with.ofv - without.ofv).abs() < 1e-3, "{} vs {}", with.ofv, without.ofv);
}

/// #2461: [`above_start_warning`] demotes a run that reports an objective materially above
/// its own start, and says why when the EBE guard rejected that start.
mod above_start {
    use super::*;
    use crate::types::{classify_warning, WarningCode};

    fn start(ofv: f64, guard_rejected: bool) -> StartEval {
        StartEval {
            ofv,
            guard_rejected,
            n_unconverged: if guard_rejected { 1 } else { 0 },
            n_start_rejected: 0,
            rescored: None,
            warm_rescored_from: None,
        }
    }

    /// The bound the rule uses, `PLATEAU_CONSISTENCY_REL_TOL·(1 + |start|)`.
    fn tol(ofv: f64) -> f64 {
        PLATEAU_CONSISTENCY_REL_TOL * (1.0 + ofv.abs())
    }

    /// The issue's numbers: started at −228.81 with one of four subjects unconverged, the
    /// run reported −215.687. Demoted, both numbers and the guard's counts in the message,
    /// classified with the convergence failures.
    #[test]
    fn a_report_above_a_guarded_start_is_demoted_and_names_the_guard() {
        let mut converged = true;
        let w = above_start_warning(&mut converged, Some(start(-228.81, true)), -215.687, 4, 0.1)
            .expect("12.9 above the start is material");
        assert!(!converged);
        assert!(w.starts_with(ABOVE_START_TOKEN), "{w}");
        assert!(w.contains("-215.687000") && w.contains("-228.810000"), "{w}");
        assert!(w.contains("13.1230 above"), "{w}");
        assert!(
            w.contains("1 of 4 subjects' inner loops did not converge there")
                && w.contains("`max_unconverged_frac` = 0.1"),
            "{w}"
        );
        assert_eq!(classify_warning(&w).category, WarningCode::Convergence, "{w}");
    }

    /// Both sides of the guard clause in one test: the sentence about the guard appears
    /// exactly when the start was guard-rejected.
    #[test]
    fn the_guard_sentence_follows_the_start_s_guard_flag() {
        let guard = "EBE convergence guard rejected";
        let (mut a, mut b) = (true, true);
        let rejected = above_start_warning(&mut a, Some(start(10.0, true)), 20.0, 4, 0.1).unwrap();
        let accepted = above_start_warning(&mut b, Some(start(10.0, false)), 20.0, 4, 0.1).unwrap();
        assert!(rejected.contains(guard), "{rejected}");
        assert!(!accepted.contains(guard), "{accepted}");
        assert!(!a && !b);
        assert_eq!(classify_warning(&accepted).category, WarningCode::Convergence);
    }

    /// #2619: a start re-scored after its own evaluation failed says so, naming both inner
    /// budgets, and only then; the guard sentence still follows the re-score's own guard flag.
    /// The figures are the profile tests' F2 at `inner_maxiter = 1` (start re-scored 26.465827,
    /// reported 66.022863).
    #[test]
    fn a_rescored_start_names_both_budgets_and_only_a_rescored_one_does() {
        let rescore = "failed outright";
        let rescored = |guard_rejected: bool| StartEval {
            rescored: Some(StartRescore { run_inner_maxiter: 1, rescore_inner_maxiter: 200 }),
            ..start(26.465827, guard_rejected)
        };
        let (mut a, mut b, mut c) = (true, true, true);
        let w = above_start_warning(&mut a, Some(rescored(false)), 66.022863, 2, 0.0).unwrap();
        let both = above_start_warning(&mut b, Some(rescored(true)), 66.022863, 2, 0.0).unwrap();
        let plain =
            above_start_warning(&mut c, Some(start(26.465827, false)), 66.022863, 2, 0.0).unwrap();
        assert!(!a && !b && !c);
        assert!(
            w.contains("failed outright at `inner_maxiter` = 1")
                && w.contains("re-scored once, evaluation-only, at `inner_maxiter` = 200"),
            "{w}"
        );
        assert!(w.contains("66.022863") && w.contains("26.465827"), "{w}");
        assert!(!w.contains("guard"), "the re-score was not guard-rejected: {w}");
        assert!(
            both.contains(rescore) && both.contains("EBE convergence guard rejected"),
            "{both}"
        );
        assert!(!plain.contains(rescore), "{plain}");
        let entry = classify_warning(&w);
        assert_eq!(entry.category, WarningCode::Convergence, "{w}");
        assert_eq!(entry.severity, crate::types::WarningSeverity::Critical, "{w}");
    }

    /// A differential pair straddling the bound: a solver's noise above the start keeps the
    /// verdict, the same distance just past the bound does not.
    #[test]
    fn the_bound_is_the_plateau_tolerance() {
        let s = -228.81;
        let mut inside = true;
        assert!(above_start_warning(&mut inside, Some(start(s, true)), s + 0.99 * tol(s), 4, 0.1)
            .is_none());
        assert!(inside, "a report within the bound keeps its verdict");
        let mut outside = true;
        assert!(above_start_warning(&mut outside, Some(start(s, true)), s + 1.01 * tol(s), 4, 0.1)
            .is_some());
        assert!(!outside);
        // Below the start is the ordinary case.
        let mut below = true;
        assert!(above_start_warning(&mut below, Some(start(s, false)), s - 5.0, 4, 0.1).is_none());
        assert!(below);
    }

    /// No comparison without a usable start or report: none recorded, a non-finite one, or
    /// a start scored on a hard-rejected subject's placeholder `(η, H)`.
    #[test]
    fn an_unusable_start_or_report_is_not_compared() {
        let hard = StartEval { n_start_rejected: 1, ..start(10.0, true) };
        for (label, s, reported) in [
            ("no start", None, 20.0),
            ("NaN start", Some(start(f64::NAN, false)), 20.0),
            ("NaN report", Some(start(10.0, false)), f64::NAN),
            ("inf report", Some(start(10.0, false)), f64::INFINITY),
            ("hard-rejected start", Some(hard), 20.0),
        ] {
            let mut converged = true;
            assert!(above_start_warning(&mut converged, s, reported, 4, 0.1).is_none(), "{label}");
            assert!(converged, "{label}");
        }
    }

    fn one_cpt_iv() -> (CompiledModel, Population, FitOptions) {
        use crate::parser::model_parser::parse_model_file;
        use std::path::Path;
        let model = parse_model_file(Path::new("examples/one_cpt_iv.ferx")).expect("model parses");
        let pop = crate::read_nonmem_csv(Path::new("data/one_cpt_iv.csv"), None, None)
            .expect("data loads");
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            optimizer: Optimizer::Bobyqa,
            run_covariance_step: false,
            report_final_gradient: false,
            verbose: false,
            threads: Some(1),
            ..FitOptions::default()
        };
        (model, pop, opts)
    }

    fn run_once(
        model: &CompiledModel, pop: &Population, opts: &FitOptions, budget: Option<u32>,
        restart: Option<RestartLeg<'_>>,
    ) -> OuterResult {
        EVAL_BUDGET_OVERRIDE.with(|o| o.set(budget));
        let (r, _) = optimize_nlopt_once(
            model,
            pop,
            &model.default_params,
            opts,
            false,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            restart,
            None,
            &[],
        );
        EVAL_BUDGET_OVERRIDE.with(|o| o.set(None));
        r
    }

    /// `optimize_nlopt_once` publishes its first evaluation — the start's objective, as an
    /// evaluation-only fit there scores it — and does not judge its own report against it:
    /// the one check runs in `escape_floor`, on the run `fit` reports.
    #[test]
    fn optimize_nlopt_once_publishes_its_first_evaluation() {
        let (model, pop, opts) = one_cpt_iv();
        let plain = run_once(&model, &pop, &opts, None, None);
        let seen = plain.start_eval.expect("the first evaluation is recorded");
        assert!(seen.ofv.is_finite() && !seen.guard_rejected, "{seen:?}");
        assert!(plain.converged, "{:?}", plain.warnings);
        assert!(plain.ofv < seen.ofv, "the fit descends from its start");
        let at_start = crate::fit(
            &model,
            &pop,
            &model.default_params,
            &FitOptions { outer_maxiter: 0, ..opts.clone() },
        )
        .expect("evaluation-only fit");
        eprintln!("recorded start {:.9} vs evaluation-only {:.9}", seen.ofv, at_start.ofv);
        assert!(
            (seen.ofv - at_start.ofv).abs() < 1e-6 * (1.0 + at_start.ofv.abs()),
            "recorded start {} vs evaluation-only {}",
            seen.ofv,
            at_start.ofv
        );
    }

    /// A #1277 / #2093 restart leg publishes the start it was handed, not its own first
    /// evaluation, so the check in `escape_floor` measures it against the fit's start. The
    /// handed start is 1000 below anything this fit reaches, so it cannot coincide with the
    /// leg's own.
    #[test]
    fn a_restart_leg_publishes_the_fits_start_not_its_own() {
        let (model, pop, opts) = one_cpt_iv();
        let mut stalled = run_once(&model, &pop, &opts, None, None);
        let own = stalled.start_eval.expect("the first evaluation is recorded");
        let handed = StartEval { ofv: own.ofv - 1000.0, ..own };
        // `continuing` is how `optimize_nlopt` builds the leg: it hands on the stalled
        // leg's published start, which is already the fit's.
        stalled.start_eval = Some(handed);
        let built = RestartLeg::continuing(&model.default_params, &stalled);
        assert_eq!(built.start_eval, Some(handed));
        assert_eq!(built.spent_evals, stalled.n_iterations);
        let leg = run_once(
            &model,
            &pop,
            &opts,
            None,
            Some(RestartLeg {
                escape_from: &model.default_params,
                spent_evals: 0,
                start_eval: Some(handed),
            }),
        );
        assert_eq!(leg.start_eval, Some(handed));
    }

    /// The hand-off that joins the two tests above, inside `optimize_nlopt` (#2518): a
    /// restart leg the chain builds and adopts publishes the **first** leg's start, not its
    /// own first evaluation (which sits at the first leg's converged estimates, far below).
    /// The hook makes the first attempt report a basin shift; one is adopted on a tie, so
    /// the restart from a converged point is reported. Building the leg with
    /// `start_eval: None` publishes `None`; with the leg's own start, its converged OFV.
    #[test]
    fn an_adopted_restart_in_optimize_nlopt_publishes_the_first_legs_start() {
        // The adopted restart follows a plain search's trap; the structured one restarts nothing here.
        let _plain = crate::estimation::inner_optimizer::plain_metric();
        let (model, pop, opts) = one_cpt_iv();
        let first = run_once(&model, &pop, &opts, None, None);
        let fits_start = first.start_eval.expect("the first evaluation is recorded");
        assert!(first.converged, "{:?}", first.warnings);
        NLOPT_ATTEMPTS.with(|c| c.set(0));
        FORCE_BASIN_SHIFT_ONCE.with(|f| f.set(true));
        let r = optimize_population(&model, &pop, &model.default_params, &opts);
        let hook_left = FORCE_BASIN_SHIFT_ONCE.with(|f| f.replace(false));
        assert!(!hook_left, "optimize_nlopt consumed the hook");
        assert!(NLOPT_ATTEMPTS.with(|c| c.get()) >= 2, "a restart leg ran");
        assert!(
            r.warnings.iter().any(|w| w.contains("resumed from the best point seen")),
            "the restart was adopted: {:?}",
            r.warnings
        );
        let published = r.start_eval.expect("an adopted restart publishes the fit's start");
        eprintln!(
            "fit's start {:.9}, published {:.9}, reported {:.9}",
            fits_start.ofv, published.ofv, r.ofv
        );
        assert_eq!(published, fits_start);
        assert!(published.ofv > r.ofv + 1.0, "the leg's own start would be its converged OFV");
    }

    /// The wiring end to end on a real fit, through `fit`'s own composition
    /// (`escape_floor` around `optimize_population`): the same converged fit, with only the
    /// published start moved 1000 below its result, is demoted and carries the warning;
    /// unmoved, it is neither. Off the floor, so `escape_floor` runs once.
    #[test]
    fn escape_floor_compares_the_report_with_the_fits_start() {
        let (model, pop, opts) = one_cpt_iv();
        let has = |r: &OuterResult| r.warnings.iter().any(|w| w.starts_with(ABOVE_START_TOKEN));
        let fit_shifted = |shift: f64| {
            crate::estimation::floor_escape::escape_floor_unsettled(
                &model.default_params,
                &opts,
                pop.subjects.len(),
                |p, o| {
                    let mut r = optimize_population(&model, &pop, p, o);
                    if let Some(s) = r.start_eval.as_mut() {
                        s.ofv += shift;
                    }
                    r
                },
                |_| 0.0,
            )
        };
        let plain = fit_shifted(0.0);
        assert!(plain.converged, "{:?}", plain.warnings);
        assert!(!has(&plain), "{:?}", plain.warnings);
        let start = plain.start_eval.expect("published").ofv;
        let moved = fit_shifted(plain.ofv - start - 1000.0);
        assert_eq!(moved.ofv, plain.ofv, "the shift must not change the run");
        assert!(!moved.converged, "{:?}", moved.warnings);
        assert!(has(&moved), "{:?}", moved.warnings);
    }

    /// The recorded start carries the guard's verdict and counts: with
    /// `max_unconverged_frac = 0` and no inner budget, the first evaluation leaves subjects
    /// unconverged and is guard-rejected, with a finite objective. The budget was 1 until
    /// #2682, whose warm re-solve of a rejected start spends a second iteration there and
    /// converges every subject; at 0 neither solve moves the start.
    #[test]
    fn the_recorded_start_carries_the_guard_verdict() {
        let (model, pop, opts) = one_cpt_iv();
        let starved = FitOptions { inner_maxiter: 0, max_unconverged_frac: 0.0, ..opts };
        let seen = run_once(&model, &pop, &starved, Some(1), None)
            .start_eval
            .expect("the first evaluation is recorded");
        assert!(seen.guard_rejected && seen.n_unconverged > 0, "{seen:?}");
        assert!(seen.ofv.is_finite(), "{seen:?}");
    }
}

/// The final estimates of `result` as a fresh start on `template`: the warm start a
/// bootstrap sample or a refit of a search winner makes (#2506).
fn warm_start_from(
    template: &ModelParameters, result: &crate::types::FitResult,
) -> ModelParameters {
    let mut warm = template.clone();
    warm.theta = result.theta.clone();
    warm.omega = OmegaMatrix::from_matrix(
        result.omega.clone(),
        template.omega.eta_names.clone(),
        template.omega.diagonal,
    );
    warm.sigma.values = result.sigma.clone();
    warm
}

/// `examples/two_cpt_iv.ferx` on its data, one of the issue's own rows. Its BOBYQA warm
/// refit is the one that reaches the plateau rule: measured on macOS arm64 (and confirmed
/// on Linux aarch64), it stops on `Success` at 51 feasible evaluations, the plateau check
/// runs with `left init = false`, and without the stationary-start arm it is reported
/// `converged = false`. `one_cpt_iv`'s warm refits converge on NLopt's own status and
/// never reach that check, so they cannot see the fix.
fn two_cpt_iv_fixture() -> (CompiledModel, Population) {
    let model = crate::parser::model_parser::parse_model_file(std::path::Path::new(
        "examples/two_cpt_iv.ferx",
    ))
    .expect("model parses");
    let pop = crate::read_nonmem_csv(std::path::Path::new("data/two_cpt_iv.csv"), None, None)
        .expect("data loads");
    (model, pop)
}

/// #3153 review r1 row 8: NLopt's first leg sees `f / c` and `∇f / c` for one scalar `c`
/// ([`take_first_leg_scale_probe`]), not the gradient divided alone. Mutation: skipping the
/// objective divide (`ofv / c` -> `ofv`, keeping `g.iter_mut().for_each(|gi| *gi /= c)`) makes
/// `scaled_ofv == raw_ofv` while the gradient still shrinks, so the ratio check below fails;
/// the four `tests/opening_step_scale.rs` tests TeunP's round-1 review ran this mutation
/// against all stay green, which is why they cannot stand in for this test.
#[test]
fn nlopt_first_leg_scales_the_objective_and_gradient_by_the_same_factor() {
    let (model, pop) = two_cpt_iv_fixture();
    let opts = FitOptions {
        optimizer: crate::types::Optimizer::NloptLbfgs,
        outer_maxiter: 1,
        run_covariance_step: false,
        verbose: false,
        threads: Some(1),
        ..options_2506(crate::types::Optimizer::NloptLbfgs)
    };
    let _ = take_first_leg_scale_probe();
    let _ = optimize_population(&model, &pop, &model.default_params, &opts);
    let probe = take_first_leg_scale_probe();
    assert!(!probe.is_empty(), "the opening step's cap must fire on this fixture");
    for (raw_ofv, scaled_ofv, raw_grad_norm, scaled_grad_norm) in probe {
        let ofv_ratio = scaled_ofv / raw_ofv;
        let grad_ratio = scaled_grad_norm / raw_grad_norm;
        assert!(
            (ofv_ratio - grad_ratio).abs() < 1e-9 * grad_ratio.max(1.0),
            "objective and gradient must share one scale: ofv {raw_ofv} -> {scaled_ofv} \
             (ratio {ofv_ratio:e}), |g| {raw_grad_norm} -> {scaled_grad_norm} (ratio {grad_ratio:e})"
        );
    }
}

fn options_2506(optimizer: crate::types::Optimizer) -> FitOptions {
    FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer,
        run_covariance_step: false,
        report_final_gradient: false,
        threads: Some(1),
        ..FitOptions::default()
    }
}

/// #2506, the wiring inside the attempt, per PR and with no convergence loop: a first leg
/// stopped at its start (one evaluation) hands the probe a perturbed start, the objective
/// at the unmoved start and the evaluations spent, exactly once — and publishes no
/// `stationary_start` of its own, which only the probe's result carries
/// (`settle_start_probe`). The probe here is a stub; the real one is exercised through
/// `fit()` below.
#[test]
fn the_attempt_hands_an_unmoved_start_to_the_probe() {
    let (mut model, pop) = two_cpt_iv_fixture();
    model.name = "probe_wiring_2506".into();
    forced_stop_at_start::set(&model.name, None, false);
    let opts = options_2506(crate::types::Optimizer::NloptLbfgs);
    let init = model.default_params.clone();
    let init_packed = pack_params(&init);
    let calls = std::cell::RefCell::new(Vec::new());
    let probe = |start: &ModelParameters, start_ofv: f64, spent: usize| {
        calls.borrow_mut().push((pack_params(start), start_ofv, spent));
    };
    let (result, outcome) = optimize_nlopt_attempt_probed(
        &model,
        &pop,
        &init,
        &opts,
        false,
        &OuterFdDeclineLog::new(pop.subjects.len()),
        None,
        None,
        &[],
        false,
        Some((&probe, ProbeWhen::Unmoved)),
    );
    assert!(!outcome.left_init, "fixture precondition — one evaluation cannot leave the start");
    let calls = calls.into_inner();
    assert_eq!(calls.len(), 1, "the probe runs once");
    let (start, start_ofv, spent) = &calls[0];
    assert_eq!(*spent, 1, "the stopped leg spent one evaluation");
    assert!(
        (start_ofv - result.ofv).abs() < 1e-9,
        "the unmoved start's objective (no penalty on this model): {start_ofv} vs {}",
        result.ofv
    );
    assert!(start.iter().zip(&init_packed).any(|(a, b)| a != b), "the probe starts off the start");
    assert!(!result.stationary_start);
    // A leg that has no budget left for the probe does not run it.
    model.name = "probe_wiring_2506_starved".into();
    forced_stop_at_start::set(&model.name, None, true);
    let ran = std::cell::Cell::new(false);
    let probe = |_: &ModelParameters, _: f64, _: usize| ran.set(true);
    let (result, _) = optimize_nlopt_attempt_probed(
        &model,
        &pop,
        &init,
        &opts,
        false,
        &OuterFdDeclineLog::new(pop.subjects.len()),
        None,
        None,
        &[],
        false,
        Some((&probe, ProbeWhen::Unmoved)),
    );
    assert!(!ran.get() && !result.stationary_start);
    // Nor does a leg that left its start with budget to spare — the guard the budget one
    // would otherwise stand in for. Started 10 % off `two_cpt_iv`'s FOCEI optimum (L-BFGS
    // from the model-file inits, macOS arm64, OFV −889.493644), it walks back in a few
    // dozen evaluations of its 90.
    let (mut model, pop) = two_cpt_iv_fixture();
    model.name = "probe_wiring_2506_moving".into();
    let mut near_optimum = model.default_params.clone();
    near_optimum.theta =
        [4.414381, 15.532451, 3.137725, 29.347620].iter().map(|t| 1.1 * t).collect();
    near_optimum.omega = OmegaMatrix::from_diagonal(
        &[0.0758052, 0.1038978, 0.1011922, 0.1555683],
        model.default_params.omega.eta_names.clone(),
    );
    near_optimum.sigma.values = vec![0.01013468];
    let (result, outcome) = optimize_nlopt_attempt_probed(
        &model,
        &pop,
        &near_optimum,
        &opts,
        false,
        &OuterFdDeclineLog::new(pop.subjects.len()),
        None,
        None,
        &[],
        false,
        Some((&probe, ProbeWhen::Unmoved)),
    );
    assert!(outcome.left_init, "fixture precondition: the leg moves");
    assert!(
        (result.n_iterations as u32)
            < outer_eval_budget(nlopt::Algorithm::Lbfgs, 9, opts.outer_maxiter),
        "fixture precondition: budget is left, so only the left-init guard holds the probe \
         back ({} evaluations)",
        result.n_iterations
    );
    assert!(!ran.get() && !result.stationary_start);
}

/// #2506 for the optimizers outside NLopt, per PR and with no convergence loop:
/// [`verify_unmoved_start`] hands a run that did not move to `rerun` once, from a start
/// perturbed in the rerun optimizer's **scaled** space and on `budget`, and acts on each
/// verdict. A verified start reports **the probe's own verdict and warnings**, none of the
/// unmoved run's, at the lower of the two points — the probe's estimates and objective, or
/// the start's when the probe ended above it — and one still within the escape step of the
/// start is published `left_init = Some(false)` with `stationary_start`. A lower probe reports the unmoved run, published a stall
/// (`left_init = Some(false)`) with the warning naming the probe's objective. No verdict
/// reports the unmoved run, left to the displacement check. The rerun is a stub whose
/// result is tagged with a warning of its own, so which run is reported is read off the
/// result. It does not run for a run that moved, has no budget, or has no valid
/// objective; "moved" is in scaled space, so a raw move above the escape step on a
/// coordinate scaled down below it is still probed.
#[test]
fn an_unmoved_run_off_nlopt_is_probed_and_reported_by_its_verdict() {
    let (model, pop) = two_cpt_iv_fixture();
    let opts = options_2506(crate::types::Optimizer::Bfgs);
    let init = model.default_params.clone();
    let init_packed = pack_params(&init);
    let at = |p: &ModelParameters| evaluate_at_initial_params(&model, &pop, p, &opts);
    let (run_tag, probe_tag) = ("the unmoved run's own warning", "the probe's own warning");
    let unmoved = || OuterResult {
        converged: false,
        n_iterations: 2,
        warnings: vec![run_tag.to_string()],
        ..at(&init)
    };
    let start_ofv = unmoved().ofv;
    let tol = START_PROBE_TOL;
    // The BFGS scale: `Abs` under `auto`, so a log-θ far from 0 is divided by |x|.
    let scale_of = |x: &[f64], b: &PackedBounds| bfgs_scale(x, b, &init, &opts);
    let scale = scale_of(&init_packed, &pack_with_bounds(&init).bounds);
    assert!(
        scale.iter().any(|&s| s > 1.2),
        "fixture precondition: some coordinate is scaled: {scale:?}"
    );
    // (probe ofv, probe converged, probe ends back at the start) → verdict, and whether
    // the reported result is published a stationary start.
    for (probe_ofv, probe_converged, back_at_start, verdict, stationary) in [
        (start_ofv + 0.5 * tol, true, true, Some(true), true),
        // Lower, but within the tolerance: verified, and the lower result is reported.
        (start_ofv - 0.5 * tol, true, true, Some(true), true),
        // Verified, and the probe's lower estimates ended off the start: they left it.
        (start_ofv - 0.5 * tol, true, false, Some(true), false),
        // Verified, the probe ended off the start but above it: the start's point is
        // reported, so it did not leave.
        (start_ofv + 0.5 * tol, true, false, Some(true), true),
        // A tie goes to the start.
        (start_ofv, true, false, Some(true), true),
        (start_ofv - 2.0 * tol, false, false, Some(false), false),
        (start_ofv + 0.5 * tol, false, true, None, false),
    ] {
        let label = format!(
            "{verdict:?}, probe back at start = {back_at_start}, probe − start = {:+.0e}",
            probe_ofv - start_ofv
        );
        let calls = std::cell::RefCell::new(Vec::new());
        let result =
            verify_unmoved_start(&model, &pop, &init, &opts, unmoved(), 7, scale_of, |p, o| {
                calls.borrow_mut().push((pack_params(p), o.outer_maxiter));
                OuterResult {
                    ofv: probe_ofv,
                    converged: probe_converged,
                    n_iterations: 5,
                    warnings: vec![probe_tag.to_string()],
                    ..at(if back_at_start { &init } else { p })
                }
            });
        let calls = calls.into_inner();
        assert_eq!(calls.len(), 1, "{label}: the probe runs once");
        let (start, maxiter) = &calls[0];
        assert_eq!(*maxiter, 7, "{label}: the probe runs on the budget");
        let scaled_move =
            max_scaled_deviation(&apply_scale(start, &scale), &apply_scale(&init_packed, &scale));
        assert!(
            (scaled_move - START_PROBE_STEP_S).abs() < 1e-12,
            "{label}: the probe starts the probe step off the start in scaled space, \
             not raw: {scaled_move}"
        );
        assert_eq!(result.n_iterations, 7, "{label}: both runs' iterations count");
        let reports_probe = verdict == Some(true);
        assert_eq!(
            (
                result.warnings.iter().any(|w| w == probe_tag),
                result.warnings.iter().any(|w| w == run_tag),
            ),
            (reports_probe, !reports_probe),
            "{label}: which run is reported: {:?}",
            result.warnings
        );
        if reports_probe {
            assert_eq!(
                result.ofv,
                probe_ofv.min(start_ofv),
                "{label}: the lower point's objective"
            );
            assert_eq!(
                pack_params(&result.params) == init_packed,
                back_at_start || start_ofv <= probe_ofv,
                "{label}: the lower point's estimates"
            );
            assert_eq!(result.converged, probe_converged, "{label}: the probe's verdict");
        } else {
            assert!(!result.converged, "{label}: the unmoved run's verdict");
        }
        let stall_warning = result.warnings.iter().any(|w| {
            w.contains("stalled on its initial estimates")
                && w.contains("2 iterations")
                && w.contains(&format!("reached OFV = {probe_ofv:.6}"))
                && w.contains("not an optimum")
        });
        assert_eq!(stall_warning, verdict == Some(false), "{label}: {:?}", result.warnings);
        assert_eq!(result.stationary_start, stationary, "{label}");
        assert_eq!(
            result.left_init,
            verdict.map(|v| v && !stationary),
            "{label}: a verdict publishes `left_init`; a lower probe flags the stall"
        );
    }
    // Moved raw by more than the escape step on a scaled coordinate, but not in the
    // optimizer's scaled space: still unmoved, so it is probed.
    let k = (0..scale.len()).max_by(|&a, &b| scale[a].total_cmp(&scale[b])).unwrap();
    let raw_step = 1.2 * INIT_ESCAPE_STEP_S;
    assert!(raw_step / scale[k] < INIT_ESCAPE_STEP_S, "fixture precondition");
    let mut nudged = init_packed.clone();
    nudged[k] += raw_step;
    let ran = std::cell::Cell::new(false);
    verify_unmoved_start(
        &model,
        &pop,
        &init,
        &opts,
        OuterResult { n_iterations: 2, ..at(&unpack_params(&nudged, &init)) },
        7,
        scale_of,
        |p, _| {
            ran.set(true);
            at(p)
        },
    );
    assert!(ran.get(), "a scaled move under the escape step is probed");
    // No probe: a run that moved, one with no budget, one with no valid objective.
    let mut moved = init.clone();
    moved.theta = init.theta.iter().map(|t| 1.1 * t).collect();
    for (label, result, budget) in [
        ("moved", OuterResult { converged: true, ..at(&moved) }, 7),
        ("no budget", unmoved(), 0),
        ("invalid objective", OuterResult { ofv: f64::NAN, ..unmoved() }, 7),
    ] {
        let ran = std::cell::Cell::new(false);
        let result =
            verify_unmoved_start(&model, &pop, &init, &opts, result, budget, scale_of, |p, _| {
                ran.set(true);
                at(p)
            });
        assert!(!ran.get() && result.left_init.is_none(), "{label}");
    }
}

/// #2506: what the NLopt fit carries out of a probed first attempt, and whether the
/// #751 held-cap retry still runs. A verified start reports the probe's own verdict and
/// warnings and skips the retry — there is no stall to retry — at the probe's point when
/// it is lower, published a stationary start while that point is still within the escape
/// step of the user's start. A verified probe that ended *above* the start reports the
/// start's point instead, always stationary: a fit never publishes a point worse than one
/// it evaluated. A probe lower by more than the tolerance reports the first attempt,
/// still a stall, with the warning naming the probe's objective, and leaves the retry to
/// `left_init` like no verdict does. The probe's evaluations count every time.
#[test]
fn a_verified_start_reports_the_probe_and_skips_the_stall_retry() {
    let (model, pop) = two_cpt_iv_fixture();
    let opts = options_2506(crate::types::Optimizer::NloptLbfgs);
    let init = model.default_params.clone();
    let mut off = init.clone();
    off.theta = init.theta.iter().map(|t| 1.1 * t).collect();
    let at = |p: &ModelParameters, n: usize, left: bool| OuterResult {
        left_init: Some(left),
        n_iterations: n,
        ..evaluate_at_initial_params(&model, &pop, p, &opts)
    };
    let init_packed = pack_params(&init);
    let (first_tag, probe_tag) = ("the first attempt's own warning", "the probe's own warning");
    let first = || OuterResult {
        converged: false,
        warnings: vec![first_tag.to_string()],
        ..at(&init, 1, false)
    };
    let start_ofv = first().ofv;
    // (verdict, probe left the user's start, probe − start) → retry skipped, the probe's
    // point reported, stationary. Within `START_PROBE_TOL` of the start either way, as a
    // verified probe is.
    for (verdict, probe_left, probe_delta, skip_retry, reports_probe, stationary) in [
        (Some(true), false, -1e-3, true, true, true),
        (Some(true), true, -1e-3, true, true, false),
        // Verified but higher: the start's point, whether or not the probe left it.
        (Some(true), false, 1e-3, true, false, true),
        (Some(true), true, 1e-3, true, false, true),
        // A tie goes to the start: the probe left it, yet the fit did not.
        (Some(true), true, 0.0, true, false, true),
        (Some(false), true, -1e-3, false, false, false),
        (None, false, -1e-3, false, false, false),
    ] {
        let label =
            format!("{verdict:?}, probe left = {probe_left}, probe − start = {probe_delta:+e}");
        let probe_ofv = start_ofv + probe_delta;
        let probe = OuterResult {
            ofv: probe_ofv,
            converged: true,
            warnings: vec![probe_tag.to_string()],
            ..at(&off, 4, probe_left)
        };
        let ((result, _), skip) =
            settle_start_probe((first(), None), false, Some((probe, verdict)), |r| r.ofv);
        assert_eq!(skip, skip_retry, "{label}: retry skipped");
        assert_eq!(
            pack_params(&result.params) != init_packed,
            reports_probe,
            "{label}: which point is reported"
        );
        assert_eq!(
            result.ofv,
            if reports_probe { probe_ofv } else { start_ofv },
            "{label}: the reported point's own objective"
        );
        let verified = verdict == Some(true);
        assert_eq!(
            (
                result.converged,
                result.warnings.iter().any(|w| w == probe_tag),
                result.warnings.iter().any(|w| w == first_tag),
            ),
            (verified, verified, !verified),
            "{label}: a verified start carries the probe's verdict and warnings, whichever \
             point it reports: {:?}",
            result.warnings
        );
        assert_eq!(result.n_iterations, 5, "{label}: both legs count");
        assert_eq!(
            result.warnings.iter().any(|w| {
                w.contains("stalled on its initial estimates")
                    && w.contains("after 1 evaluations")
                    && w.contains(&format!("reached OFV = {probe_ofv:.6}"))
            }),
            verdict == Some(false),
            "{label}: {:?}",
            result.warnings
        );
        assert_eq!(result.stationary_start, stationary, "{label}");
        assert_eq!(result.left_init, Some(!stationary && reports_probe), "{label}");
    }
    // The comparison is on the objective `penalized` returns, not the clean OFV: a probe
    // above the start by the clean OFV but below it once penalized is the point reported.
    let probe = OuterResult { ofv: start_ofv + 1e-3, converged: true, ..at(&off, 4, true) };
    let ((result, _), _) =
        settle_start_probe((first(), None), false, Some((probe, Some(true))), |r| {
            r.ofv - if pack_params(&r.params) == init_packed { 0.0 } else { 1.0 }
        });
    assert_eq!(
        result.ofv,
        start_ofv + 1e-3,
        "the penalized objective decides which point is reported"
    );
    // No verdict: the probe's spent budget and its advice (and only that, of its warnings)
    // are the first attempt's when the budget cut it (#2902), and nothing when it did not.
    let budget_tag = eval_budget_warning(3);
    for budget in [false, true] {
        let mut warnings = vec![probe_tag.to_string()];
        if budget {
            warnings.push(budget_tag.clone());
        }
        let probe = OuterResult { eval_budget_spent: budget, warnings, ..at(&off, 4, false) };
        let ((result, _), skip) =
            settle_start_probe((first(), None), false, Some((probe, None)), |r| r.ofv);
        assert!(!skip, "budget = {budget}: no verdict, retried");
        assert_eq!(result.eval_budget_spent, budget, "budget = {budget}");
        let mut expected = vec![first_tag.to_string()];
        if budget {
            expected.push(budget_tag.clone());
        }
        assert_eq!(result.warnings, expected, "budget = {budget}");
    }
    // Unprobed, the retry follows `left_init` alone.
    for left in [false, true] {
        let (_, skip) = settle_start_probe((at(&init, 1, left), None), left, None, |r| r.ofv);
        assert_eq!(skip, left);
    }
}

/// #2506 (PR #2625 review): which fields a verified start takes from which run. Every
/// field tied to the reported **point** — estimates, objective, EBEs and their Hessians,
/// κ, the covariance step's output, the final gradient, the conditional distribution,
/// the packed estimate, the mixture posteriors — is the unmoved run's when the start wins
/// and the probe's otherwise; every field describing the **run** — its verdict, warnings
/// and EBE counters — is the probe's either way. Each run carries its own tag in every
/// field, so a field left out of the copy (or copied when it should not be) is named by
/// the failure.
#[test]
fn a_verified_start_takes_every_point_field_from_the_lower_run() {
    let (model, pop) = two_cpt_iv_fixture();
    let opts = options_2506(crate::types::Optimizer::NloptLbfgs);
    let base = evaluate_at_initial_params(&model, &pop, &model.default_params, &opts);
    let tagged = |tag: f64, method: crate::types::CovarianceMethod| {
        let m = DMatrix::from_element(1, 1, tag);
        let v = DVector::from_element(1, tag);
        OuterResult {
            ofv: tag,
            eta_hats: vec![v.clone()],
            h_matrices: vec![m.clone()],
            kappas: vec![vec![v]],
            covariance_matrix: Some(m.clone()),
            covariance_method: Some(method),
            covariance_wall_time_secs: tag,
            sir_fallback_proposal: Some(m),
            final_gradient: Some(vec![tag]),
            final_gradient_source: Some(format!("{tag}")),
            cond_dist: Some(crate::types::CondDist {
                cond_mean: vec![vec![tag]],
                cond_sd: vec![],
                samples: vec![],
                shrinkage: vec![],
                nsamp: 0,
                burnin: 0,
            }),
            packed_estimate: Some(vec![tag]),
            mixture_posteriors: Some(MixturePosteriors {
                pmix: vec![vec![tag]],
                mixest: vec![],
                n_fd_h_redone: 0,
                class_nll: vec![],
            }),
            converged: tag == 2.0,
            warnings: vec![format!("{tag}")],
            ebe_convergence_warnings: tag as u32,
            max_unconverged_subjects: tag as u32,
            total_ebe_fallbacks: tag as u32,
            total_ebe_nm_polished: tag as u32,
            n_iterations: 1,
            ..evaluate_at_initial_params(&model, &pop, &model.default_params, &opts)
        }
    };
    // (field, tag read off the result) for every field the test pins.
    let point = |r: &OuterResult| {
        vec![
            ("ofv", r.ofv),
            ("eta_hats", r.eta_hats[0][0]),
            ("h_matrices", r.h_matrices[0][(0, 0)]),
            ("kappas", r.kappas[0][0][0]),
            ("covariance_matrix", r.covariance_matrix.as_ref().unwrap()[(0, 0)]),
            (
                "covariance_method",
                if r.covariance_method == Some(crate::types::CovarianceMethod::Hessian) {
                    1.0
                } else {
                    2.0
                },
            ),
            ("covariance_wall_time_secs", r.covariance_wall_time_secs),
            ("sir_fallback_proposal", r.sir_fallback_proposal.as_ref().unwrap()[(0, 0)]),
            ("final_gradient", r.final_gradient.as_ref().unwrap()[0]),
            ("final_gradient_source", r.final_gradient_source.as_ref().unwrap().parse().unwrap()),
            ("cond_dist", r.cond_dist.as_ref().unwrap().cond_mean[0][0]),
            ("packed_estimate", r.packed_estimate.as_ref().unwrap()[0]),
            ("mixture_posteriors", r.mixture_posteriors.as_ref().unwrap().pmix[0][0]),
        ]
    };
    let run = |r: &OuterResult| {
        vec![
            ("converged", if r.converged { 2.0 } else { 1.0 }),
            ("warnings", r.warnings[0].parse().unwrap()),
            ("ebe_convergence_warnings", f64::from(r.ebe_convergence_warnings)),
            ("max_unconverged_subjects", f64::from(r.max_unconverged_subjects)),
            ("total_ebe_fallbacks", f64::from(r.total_ebe_fallbacks)),
            ("total_ebe_nm_polished", f64::from(r.total_ebe_nm_polished)),
        ]
    };
    let mut off = base.params.clone();
    off.theta = base.params.theta.iter().map(|t| 1.1 * t).collect();
    for start_wins in [true, false] {
        let unmoved = tagged(1.0, crate::types::CovarianceMethod::Hessian);
        let probe = OuterResult {
            params: off.clone(),
            ..tagged(2.0, crate::types::CovarianceMethod::Sandwich)
        };
        let result = verified_start_result(probe, !start_wins, unmoved, start_wins);
        let want = if start_wins { 1.0 } else { 2.0 };
        for (field, got) in point(&result) {
            assert_eq!(got, want, "start wins = {start_wins}: `{field}`");
        }
        assert_eq!(
            result.params.theta == base.params.theta,
            start_wins,
            "start wins = {start_wins}: `params`"
        );
        for (field, got) in run(&result) {
            assert_eq!(got, 2.0, "start wins = {start_wins}: `{field}` is the probe's");
        }
        assert_eq!(result.n_iterations, 2, "both runs' evaluations count");
        assert_eq!(result.stationary_start, start_wins);
        assert_eq!(result.left_init, Some(!start_wins));
    }
}

/// #2904: a start-dependence warning names the EBEs of the point it was raised at, so under
/// `verified_start_result` it follows the reported point; every other warning (the verdict,
/// the budget, the covariance step's) stays the probe's. Measured on the ODE twin of
/// `tests/fixtures/flip_flop_pop`, whose restart leg's probe loses to its restart: the restart's
/// own warning names 8 subjects at the point reported, the probe's names 7.
#[test]
fn a_verified_start_keeps_the_reported_points_own_ebe_start_dependence_warning() {
    let (model, pop) = two_cpt_iv_fixture();
    let opts = options_2506(crate::types::Optimizer::NloptLbfgs);
    let run = |warnings: Vec<String>| OuterResult {
        warnings,
        ..evaluate_at_initial_params(&model, &pop, &model.default_params, &opts)
    };
    let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    // The real texts: #833's cold re-solve worse, #2013's screen moved, #1565's basin shift.
    let worse = |who: &[&str]| ebe_start_dependence_warning(-90.0, -100.0, &ids(who), 0).unwrap();
    let moved = |who: &[&str]| ebe_screen_moved_warning(&ids(who)).unwrap();
    let shift = ebe_basin_shift_warning(-110.0, -100.0, 10.0, Some(1), BasinShiftReport::Cold, 0);
    let verdict = "Outer optimization did not converge".to_string();
    let sorted = |mut v: Vec<String>| {
        v.sort();
        v
    };
    for start_wins in [true, false] {
        let (unmoved_point, probe_point) = (worse(&["A", "B"]), worse(&["A"]));
        let result = verified_start_result(
            run(vec![probe_point.clone(), verdict.clone()]),
            !start_wins,
            run(vec![unmoved_point.clone()]),
            start_wins,
        );
        let want = if start_wins { &unmoved_point } else { &probe_point };
        assert_eq!(
            sorted(result.warnings),
            sorted(vec![want.clone(), verdict.clone()]),
            "start wins = {start_wins}: the reported point's own warning, the probe's verdict"
        );
    }
    // The unmoved point wins and raised none (its cold re-solve reproduces): the probe's, about
    // its own point, is dropped; the screen-moved form follows the point like the other.
    let result = verified_start_result(
        run(vec![worse(&["A"]), moved(&["A"]), verdict.clone()]),
        false,
        run(vec![moved(&["A", "B"])]),
        true,
    );
    assert_eq!(sorted(result.warnings), sorted(vec![moved(&["A", "B"]), verdict.clone()]));
    let result = verified_start_result(run(vec![worse(&["A"])]), false, run(vec![]), true);
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
    // The basin-shift warning states the verdict ("not reported as converged"), which is the
    // probe's, so the unmoved run's is not carried in whichever point wins. (A verified probe
    // never carries one of its own: `start_probe_verdict` needs `probe.converged`, and the
    // basin shift demotes it.)
    for start_wins in [true, false] {
        let result = verified_start_result(run(vec![]), true, run(vec![shift.clone()]), start_wins);
        assert!(result.warnings.is_empty(), "start wins = {start_wins}: {:?}", result.warnings);
    }
}

/// #2707, the gate inside the attempt, per PR and with no convergence loop: one leg stopped
/// at its start, handed the same probe under each gate. Under `Unmoved` (the first attempt)
/// the probe runs; under `DisplacementAloneRejects` (a restart leg) it does not, because a
/// one-evaluation leg's stop is not one its acceptance rule decides — displacement is not
/// what rejects it. Both arms run on one fixture, so the test straddles the gate.
#[test]
fn an_unmoved_leg_rejected_on_other_grounds_is_not_probed_as_a_restart() {
    let (mut model, pop) = two_cpt_iv_fixture();
    let opts = options_2506(crate::types::Optimizer::NloptLbfgs);
    let init = model.default_params.clone();
    for (when, runs) in [(ProbeWhen::Unmoved, true), (ProbeWhen::DisplacementAloneRejects, false)] {
        model.name = format!("restart_probe_gate_2707_{when:?}");
        forced_stop_at_start::set(&model.name, None, false);
        let calls = std::cell::Cell::new(0);
        let probe = |_: &ModelParameters, _: f64, _: usize| calls.set(calls.get() + 1);
        let (result, outcome) = optimize_nlopt_attempt_probed(
            &model,
            &pop,
            &init,
            &opts,
            false,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            None,
            None,
            &[],
            false,
            Some((&probe, when)),
        );
        assert!(
            !outcome.left_init && !result.converged,
            "{when:?}: fixture precondition — one evaluation neither leaves the start nor \
             converges"
        );
        assert_eq!(calls.get(), usize::from(runs), "{when:?}: probe calls");
    }
}

/// #2903, the restart gate's basin-shift condition as wired at the call site: a leg stopped
/// at its start on a bare `Failure` after a plateau (`FORCED_STOP_PLATEAU`) is one that
/// displacement alone rejects, so as a restart it is probed — unless its cold re-solve beats
/// the best seen (#1565), which restarts it on a basin shift instead and costs no probe.
/// Raising the best seen by 0 and by 1 (> `BASIN_SHIFT_ABS_TOL`) straddles that condition on
/// one fixture; the gap is asserted through `basin_shift`, the stop through
/// `mid_descent_stall`. Dies if `basin_gap.is_some()` at the call site is pinned either way.
#[test]
fn a_restart_leg_restarted_on_a_basin_shift_is_not_probed() {
    let (mut model, pop) = two_cpt_iv_fixture();
    let opts = options_2506(crate::types::Optimizer::NloptLbfgs);
    let init = model.default_params.clone();
    for (raise, gap) in [(0.0, false), (1.0, true)] {
        model.name = format!("restart_probe_basin_gate_2903_{gap}");
        forced_stop_at_start::set(&model.name, None, false);
        FORCED_STOP_PLATEAU.with(|c| c.set(Some(raise)));
        let calls = std::cell::Cell::new(0);
        let probe = |_: &ModelParameters, _: f64, _: usize| calls.set(calls.get() + 1);
        let (result, outcome) = optimize_nlopt_attempt_probed(
            &model,
            &pop,
            &init,
            &opts,
            false,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            None,
            None,
            &[],
            false,
            Some((&probe, ProbeWhen::DisplacementAloneRejects)),
        );
        FORCED_STOP_PLATEAU.with(|c| c.set(None));
        assert!(
            !outcome.left_init && outcome.plateau_checked && outcome.mid_descent_stall,
            "gap = {gap}: fixture precondition — an unmoved plateau `Failure`, rejected \
             on displacement alone"
        );
        assert_eq!(outcome.basin_shift, gap, "gap = {gap}: the basin gap: {:?}", result.warnings);
        assert_eq!(calls.get(), usize::from(!gap), "gap = {gap}: probe calls");
    }
}

/// #2707: the first attempt is probed whenever it did not leave its start; a restart leg
/// only when displacement is the one thing its acceptance rule rejects it on. From the one
/// input set where the restart gate opens, each condition flipped alone closes it — so the
/// test dies if any of the four is dropped — while the first attempt's gate stays open on
/// every input.
#[test]
fn a_restart_is_probed_only_when_displacement_alone_rejects_it() {
    // (decided here, accepted without displacement, accepted with it, basin shift)
    let open = (true, false, true, false);
    let flips = [
        ("converged not decided by the acceptance rule", (false, false, true, false)),
        ("accepted without displacement", (true, true, true, false)),
        ("rejected with displacement too", (true, false, false, false)),
        ("a basin shift restarts it instead", (true, false, true, true)),
    ];
    let due = |when, (decided, without, with, basin): (bool, bool, bool, bool)| {
        start_probe_due(when, decided, |left| if left { with } else { without }, basin)
    };
    assert!(due(ProbeWhen::DisplacementAloneRejects, open), "the restart gate opens");
    for (label, inputs) in flips {
        assert!(
            !due(ProbeWhen::DisplacementAloneRejects, inputs),
            "{label}: no probe on a restart"
        );
        assert!(due(ProbeWhen::Unmoved, inputs), "{label}: the first attempt is probed regardless");
    }
}

/// #2707: what a restart leg reports once its probe has answered. A verified restart reports
/// the probe's verdict, warnings and restart cause through `verified_start_result`, at the
/// lower of the two points; any other verdict reports the restart as its own rule left it —
/// unconverged, its own warnings and cause, and **no** "stalled on its initial estimates"
/// warning, since a restart starts at the previous leg's estimates, not the user's. A probe
/// that went lower (`Some(false)`) is reported as it is — its verdict, warnings, cause and
/// displacement — since the restart was not finished and this is no stall at the user's
/// inits to keep flagged. The probe's evaluations count every time it ran; with no probe the
/// restart is untouched.
#[test]
fn a_restart_probe_reports_a_verified_or_lower_probe_and_leaves_any_other_restart_as_it_was() {
    let (model, pop) = two_cpt_iv_fixture();
    let opts = options_2506(crate::types::Optimizer::NloptLbfgs);
    let init = model.default_params.clone();
    let mut off = init.clone();
    off.theta = init.theta.iter().map(|t| 1.1 * t).collect();
    let init_packed = pack_params(&init);
    let (restart_tag, probe_tag) = ("the restart's own warning", "the probe's own warning");
    let restarted_at = |left: bool| OuterResult {
        converged: false,
        warnings: vec![restart_tag.to_string()],
        left_init: Some(left),
        n_iterations: 7,
        ..evaluate_at_initial_params(&model, &pop, &init, &opts)
    };
    let restarted = || restarted_at(true);
    let restart_ofv = restarted().ofv;
    let restart_cause = Some(RestartCause::MidDescent);
    let budget_tag = "Outer optimization hit the evaluation budget (maxiter = 9) before \
                      converging; increase maxiter for a tighter fit.";
    for (verdict, probe_delta, reports_probe, restart_left, probe_converged, probe_left, budget) in [
        (Some(true), -1e-3, true, true, true, true, false),
        (Some(true), -1e-3, true, false, true, true, false),
        // The probe's own displacement, not a constant: a reported probe that never left the
        // user's start publishes that (#2821 review r1).
        (Some(true), -1e-3, true, true, true, false, false),
        // Verified but higher: the restart's own point, with the probe's verdict.
        (Some(true), 1e-3, false, true, true, true, false),
        (Some(true), 1e-3, false, false, true, true, false),
        // Lower: the probe's result, whatever its own verdict.
        (Some(false), -1.0, true, true, true, true, false),
        (Some(false), -1.0, true, false, false, true, false),
        (Some(false), -1.0, true, true, true, false, false),
        (None, -1e-3, false, true, true, true, false),
        // No verdict because the budget ran out: the restart, with the spent budget and the
        // advice the probe was given, and none of the probe's other warnings.
        (None, -1e-3, false, true, false, true, true),
    ] {
        let label = format!(
            "{verdict:?}, probe − restart = {probe_delta:+e}, restart left the user's start \
             = {restart_left}, probe left it = {probe_left}, probe spent the budget = {budget}"
        );
        let mut probe_warnings = vec![probe_tag.to_string()];
        if budget {
            probe_warnings.push(budget_tag.to_string());
        }
        let probe = OuterResult {
            ofv: restart_ofv + probe_delta,
            converged: probe_converged,
            warnings: probe_warnings,
            left_init: Some(probe_left),
            eval_budget_spent: budget,
            n_iterations: 4,
            ..evaluate_at_initial_params(&model, &pop, &off, &opts)
        };
        let (result, cause, from_probe, verified) = settle_restart_probe(
            (restarted_at(restart_left), restart_cause),
            Some((probe, verdict)),
            |r| r.ofv,
        );
        assert_eq!(
            pack_params(&result.params) != init_packed,
            reports_probe,
            "{label}: which point is reported"
        );
        assert_eq!(from_probe, reports_probe, "{label}: the notice's provenance");
        // The probe's run stands whenever its verdict is not `None`: verified, or lower.
        let probe_run = verdict.is_some();
        assert_eq!(
            (
                result.converged,
                result.warnings.iter().any(|w| w == probe_tag),
                result.warnings.iter().any(|w| w == restart_tag),
                cause,
            ),
            (
                if probe_run { probe_converged } else { false },
                probe_run,
                !probe_run,
                if probe_run { None } else { restart_cause }
            ),
            "{label}: whose verdict, warnings and restart cause: {:?}",
            result.warnings
        );
        assert!(
            !result.warnings.iter().any(|w| w.contains("stalled on its initial estimates")),
            "{label}: a restart is never reported as a stall at the user's inits: {:?}",
            result.warnings
        );
        assert_eq!(result.n_iterations, 11, "{label}: both legs count");
        // The published displacement is the reported point's own, from the user's start:
        // the probe's when it is reported, else the restart's. A verified restart whose own
        // point wins is not read as a start the fit never left (`Some(false)`, stationary).
        let left = if reports_probe { probe_left } else { restart_left };
        assert_eq!(result.left_init, Some(left), "{label}");
        assert_eq!(verified, verdict == Some(true), "{label}: verified");
        if verdict.is_none() {
            assert_eq!(
                (result.eval_budget_spent, result.warnings.iter().any(|w| w == budget_tag)),
                (budget, budget),
                "{label}: the probe's spent budget and its advice: {:?}",
                result.warnings
            );
        }
        assert_eq!(result.stationary_start, verdict == Some(true) && !left, "{label}");
    }
    let (result, cause, from_probe, verified) =
        settle_restart_probe((restarted(), restart_cause), None, |r| r.ofv);
    assert!(!from_probe, "no probe: the restart's own notice");
    assert!(!verified, "no probe: nothing verified");
    assert_eq!(
        (result.n_iterations, result.converged, result.ofv, result.warnings.clone(), cause),
        (7, false, restart_ofv, vec![restart_tag.to_string()], restart_cause),
        "no probe: the restart as it was"
    );
}

/// #2506, the stall half end to end, per PR: a fit whose first leg stops on the model-file
/// inits is probed from a perturbation of them, the probe reaches a far lower objective,
/// and the fit is **still reported as the stall** — the inits, `left_init = Some(false)`,
/// `W_STALLED_AT_INIT`, failing `Strictness::default()` — with a warning naming the
/// objective the probe reached. That holds whichever status the stop returned, the
/// **success** one included (BOBYQA meeting `xtol` at its start, which a bootstrap's
/// `converged` filter would otherwise keep): a stall is flagged however far a restart got.
/// `outer_maxiter = 3` bounds the probe to a few iterations: no convergence loop, and the
/// probe still ends hundreds of OFV units below the inits.
#[test]
fn a_stall_at_the_inits_stays_flagged_when_the_probe_finds_lower() {
    let (mut model, pop) = two_cpt_iv_fixture();
    let opts = FitOptions { outer_maxiter: 3, ..options_2506(crate::types::Optimizer::NloptLbfgs) };
    for status in [None, Some(nlopt::SuccessState::Success)] {
        model.name = format!("stall_probe_2506_{status:?}");
        // The same stop with no budget left for the probe: the fit unprobed.
        forced_stop_at_start::set(&model.name, status, true);
        let at_inits = crate::api::fit(&model, &pop, &model.default_params, &opts).expect("inits");
        assert_eq!(at_inits.left_init, Some(false), "{status:?}: precondition");
        forced_stop_at_start::set(&model.name, status, false);
        let result = crate::api::fit(&model, &pop, &model.default_params, &opts).expect("fit");
        assert_eq!(
            result.ofv, at_inits.ofv,
            "{status:?}: the stalled fit is reported, not the probe's"
        );
        assert_eq!(result.left_init, Some(false), "{status:?}");
        assert!(!result.stationary_start, "{status:?}");
        let reached: f64 = result
            .warnings
            .iter()
            .find(|w| w.contains("stalled on its initial estimates"))
            .and_then(|w| w.split("reached OFV = ").nth(1))
            .and_then(|t| t.split(',').next())
            .and_then(|t| t.parse().ok())
            .unwrap_or_else(|| panic!("{status:?}: no probe warning: {:?}", result.warnings));
        assert!(
            reached < at_inits.ofv - 10.0 * START_PROBE_TOL,
            "{status:?}: the warning names the probe's lower objective: {reached} vs the \
             inits' {}",
            at_inits.ofv
        );
        assert!(
            result.n_iterations > at_inits.n_iterations,
            "{status:?}: the probe's evaluations count"
        );
        assert_eq!(crate::model_selection::stalled_at_init(&result), Some(true), "{status:?}");
        assert!(
            result.warnings.iter().any(|w| w.contains("W_STALLED_AT_INIT")),
            "{status:?}: {:?}",
            result.warnings
        );
        let v = crate::model_selection::check_strictness(
            &result,
            &crate::model_selection::Strictness::default(),
        );
        assert!(!v.passed, "{status:?}: a stall fails the default strictness: {v:?}");
    }
}

/// #2902, end to end through `fit()`, per PR: a first attempt stopped at its start on
/// `xtol` (not on its budget: a status-less forced stop is a one-evaluation `maxeval`, which
/// already carries the budget signal itself) hands the probe the rest of the budget, and a
/// budget too small for the probe to return from its perturbed start cuts it before a
/// verdict. The first attempt is reported, and the budget the probe spent is the fit's:
/// `eval_budget_spent` and exactly one "increase maxiter" advice, as the restart probe's
/// (#2821). Started at `two_cpt_iv`'s FOCEI optimum, so the cut probe ends above the start,
/// not below it (which would be the `Some(false)` stall verdict instead).
#[test]
fn a_first_attempt_probe_cut_by_the_budget_hands_on_the_spent_budget() {
    let (mut model, pop) = two_cpt_iv_fixture();
    model.name = "start_probe_budget_2902".into();
    forced_stop_at_start::set(&model.name, Some(nlopt::SuccessState::XtolReached), false);
    let opts = FitOptions { outer_maxiter: 2, ..options_2506(crate::types::Optimizer::NloptLbfgs) };
    let mut at_optimum = model.default_params.clone();
    at_optimum.theta = vec![4.414381, 15.532451, 3.137725, 29.347620];
    at_optimum.omega = OmegaMatrix::from_diagonal(
        &[0.0758052, 0.1038978, 0.1011922, 0.1555683],
        model.default_params.omega.eta_names.clone(),
    );
    at_optimum.sigma.values = vec![0.01013468];
    let result = crate::api::fit(&model, &pop, &at_optimum, &opts).expect("fit");
    eprintln!(
        "MEASURE #2902: {} evaluations, ofv {}, converged {}, left_init {:?}, stationary {}, \
         warnings {:?}",
        result.n_iterations,
        result.ofv,
        result.converged,
        result.left_init,
        result.stationary_start,
        result.warnings
    );
    // The straddle: the probe ran, spent the budget, and returned no verdict.
    let budget = 2 * (pack_params(&at_optimum).len() + 1);
    assert!(result.n_iterations >= budget, "the probe spent the budget: {}", result.n_iterations);
    assert!(!result.stationary_start, "no verdict: not verified");
    assert!(
        !result.warnings.iter().any(|w| w.contains("stalled on its initial estimates")),
        "no verdict: not the stall verdict either: {:?}",
        result.warnings
    );
    assert!(result.eval_budget_spent, "a budget spent by the probe is the fit's");
    let advice: Vec<_> =
        result.warnings.iter().filter(|w| w.contains("increase maxiter")).collect();
    assert_eq!(advice.len(), 1, "the budget advice, once: {:?}", result.warnings);
    assert!(advice[0].contains("(maxiter = 2)"), "{}", advice[0]);
}

/// #2506, end to end through `fit()`: a refit at a converged fit's estimates comes
/// back converged, verified as a warm start at the optimum, without `W_STALLED_AT_INIT`,
/// at the cold fit's objective, and passes `Strictness::default()` — the gate a search's
/// refit of its winner meets (the bootstrap's own filter is pinned by `ferx-tools`'
/// `a_replicate_started_at_its_own_optimum_is_not_excluded`). Before #2506 it carried the
/// stall flag (which the default strictness fails), and BOBYQA's came back
/// `converged = false`. Gated: it fits to convergence, the probe included.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: FOCEI fits to convergence; opt in with --features slow-tests"
)]
fn a_warm_refit_at_a_converged_fit_is_converged_and_not_flagged() {
    let (model, pop) = two_cpt_iv_fixture();
    for optimizer in [crate::types::Optimizer::NloptLbfgs, crate::types::Optimizer::Bobyqa] {
        let opts = options_2506(optimizer);
        let cold = crate::api::fit(&model, &pop, &model.default_params, &opts).expect("cold fit");
        assert!(
            cold.converged && cold.left_init == Some(true),
            "{optimizer:?}: fixture precondition — the cold fit converges away from its start"
        );
        let warm_start = warm_start_from(&model.default_params, &cold);
        let warm = crate::api::fit(&model, &pop, &warm_start, &opts).expect("warm fit");
        assert_warm_refit_verified(&format!("{optimizer:?}"), &cold, &warm);
    }
}

/// #2506 on the outer optimizers that are not NLopt's — the built-in BFGS loop,
/// `trust_region`, and `method = gn` — which publish no `left_init`, so before the
/// probe reached them ([`verify_unmoved_start`]) their warm refit fell to the
/// displacement check and carried `W_STALLED_AT_INIT`. Gated: fits to convergence.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: FOCEI fits to convergence; opt in with --features slow-tests"
)]
fn a_warm_refit_on_a_non_nlopt_optimizer_is_converged_and_not_flagged() {
    let (model, pop) = two_cpt_iv_fixture();
    // Measured on macOS arm64, the warm refits end within 3.3e-8 (BFGS), 1.7e-7
    // (trust-region) and 2.0e-4 (GN) of their cold fits: inside the helper's 1e-3.
    for (label, opts) in [
        ("bfgs", options_2506(crate::types::Optimizer::Bfgs)),
        ("trust_region", options_2506(crate::types::Optimizer::TrustRegion)),
        (
            "gn",
            FitOptions {
                method: EstimationMethod::FoceGn,
                ..options_2506(crate::types::Optimizer::Auto)
            },
        ),
    ] {
        let cold = crate::api::fit(&model, &pop, &model.default_params, &opts).expect("cold fit");
        assert!(
            cold.converged && crate::model_selection::stalled_at_init(&cold) == Some(false),
            "{label}: fixture precondition — the cold fit converges away from its start: {:?}",
            cold.warnings
        );
        let warm_start = warm_start_from(&model.default_params, &cold);
        let warm = crate::api::fit(&model, &pop, &warm_start, &opts).expect("warm fit");
        assert_warm_refit_verified(label, &cold, &warm);
    }
}

/// What a verified warm refit (#2506) must look like next to the cold fit it restarts.
pub(crate) fn assert_warm_refit_verified(
    label: &str, cold: &crate::types::FitResult, warm: &crate::types::FitResult,
) {
    eprintln!(
        "{label}: cold OFV {:.6}, warm OFV {:.6} (Δ {:.3e}), warm evaluations {}",
        cold.ofv,
        warm.ofv,
        warm.ofv - cold.ofv,
        warm.n_iterations
    );
    assert_eq!(warm.left_init, Some(false), "{label}: fixture precondition");
    assert!(warm.stationary_start, "{label}: {:?}", warm.warnings);
    assert!(warm.converged, "{label}: {:?}", warm.warnings);
    // One-sided: a verified warm refit never reports an objective above the cold fit's
    // (#2506, PR #2625). It may report one below it. The cold fit's OFV is scored on EBEs
    // warm-started along its whole path, and a fresh EBE solve at the same estimates can
    // land lower: `gn` measured −1.283e-3 on Linux x86_64 and aarch64 alike, with the start
    // winning over the probe. Upward, the largest realised gap over every warm-refit row
    // (L-BFGS, BOBYQA, BFGS, trust-region, AGQ, mixture, profiled) is +5.7e-10; the bound
    // is 1e-6, over 1000× that.
    assert!(
        warm.ofv - cold.ofv <= 1e-6,
        "{label}: the warm refit reports a point no worse than the cold fit's: {} vs {}",
        warm.ofv,
        cold.ofv
    );
    assert!(
        !warm.warnings.iter().any(|w| w.contains("W_STALLED_AT_INIT")),
        "{label}: {:?}",
        warm.warnings
    );
    // The run's own non-convergence verdict goes with the stall flag: a verified start
    // is converged, and nothing on the result may say otherwise.
    assert!(
        !warm.warnings.iter().any(|w| w.contains("did not converge")),
        "{label}: {:?}",
        warm.warnings
    );
    assert_eq!(crate::model_selection::stalled_at_init(warm), Some(false));
    let v = crate::model_selection::check_strictness(
        warm,
        &crate::model_selection::Strictness::default(),
    );
    assert!(v.passed, "{label}: {v:?}");
}

/// `mixture_iv`: the two-class FOCEI mixture of `tests/nonmem/mixture_iv.ctl` (Ω and Σ
/// fixed), on its data — a K-fold objective with no per-subject analytic gradient.
fn mixture_iv_fixture() -> (CompiledModel, Population) {
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]
  theta TVCL1(1.2, 0.01, 100.0)
  theta TVCL2(2.5, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  theta MIXL(0.0, -10.0, 10.0)
  omega ETA_CL ~ 0.09 FIX
  sigma EPS ~ 0.04 FIX
[mixture]
  nsub = 2
  logit(1) = MIXL
[individual_parameters]
  CL = if (MIXNUM == 1) TVCL1 * exp(ETA_CL) else TVCL2 * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(EPS)
",
    )
    .expect("parses");
    let pop = crate::read_nonmem_csv(
        std::path::Path::new("tests/nonmem/mixture_iv.csv"),
        Some(&["WT"]),
        None,
    )
    .expect("mixture data loads");
    (model, pop)
}

/// #2506 outside the analytic scope: a full refit from an AGQ (`n_agq = 3`) or mixture
/// fit's own estimates is verified, converged, unflagged, and passes
/// `Strictness::default()`. The probe asks the optimizer, so these objectives need nothing
/// of their own. Gated: it fits to convergence.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: AGQ and mixture fits to convergence; opt in with --features slow-tests"
)]
fn a_warm_refit_of_an_agq_or_mixture_fit_is_converged_and_not_flagged() {
    let (agq_model, agq_pop) = two_cpt_iv_fixture();
    let agq_options = FitOptions { n_agq: 3, ..options_2506(crate::types::Optimizer::Bobyqa) };
    let (mix_model, mix_pop) = mixture_iv_fixture();
    for (label, model, pop, opts) in [
        ("agq", agq_model, agq_pop, agq_options),
        ("mixture", mix_model, mix_pop, options_2506(crate::types::Optimizer::Bobyqa)),
    ] {
        let cold = crate::api::fit(&model, &pop, &model.default_params, &opts).expect("cold");
        assert!(cold.converged && cold.left_init == Some(true), "{label}: precondition");
        let warm_start = warm_start_from(&model.default_params, &cold);
        let warm = crate::api::fit(&model, &pop, &warm_start, &opts).expect("warm");
        assert_warm_refit_verified(label, &cold, &warm);
    }
}

/// #2507: the fit keeps the lowest verification leg, and the optimizer gradient that goes with
/// it. Each leg rewrites the live gradient from its own first improving evaluation, so a leg
/// that ends higher must hand the kept leg's gradient back — scripted here with the rifapentine
/// benchmark's two leg incumbents, then a leg with no feasible evaluation, then a lower one.
#[test]
fn the_lowest_verify_leg_is_kept_with_its_gradient() {
    let mut kept = None;
    let mut kept_grad = None;
    // Leg 1: the first feasible leg is kept, whatever it scored.
    let mut grad = vec![1.0];
    assert!(keep_verify_leg(&mut kept, &mut kept_grad, Some(1378.1047252), &mut grad));
    assert_eq!((kept, grad.clone()), (Some(1378.1047252), vec![1.0]));
    // Leg 2 ends higher: not kept, and the gradient it wrote is replaced by leg 1's.
    grad = vec![2.0];
    assert!(!keep_verify_leg(&mut kept, &mut kept_grad, Some(1378.1047474), &mut grad));
    assert_eq!((kept, grad.clone()), (Some(1378.1047252), vec![1.0]));
    // A leg with no feasible evaluation is not kept either.
    grad = vec![3.0];
    assert!(!keep_verify_leg(&mut kept, &mut kept_grad, None, &mut grad));
    assert_eq!(grad, vec![1.0]);
    // A tie is not an improvement.
    grad = vec![4.0];
    assert!(!keep_verify_leg(&mut kept, &mut kept_grad, Some(1378.1047252), &mut grad));
    assert_eq!(grad, vec![1.0]);
    // A lower leg is kept with its own gradient, which later legs then fall back to.
    grad = vec![5.0];
    assert!(keep_verify_leg(&mut kept, &mut kept_grad, Some(1378.1), &mut grad));
    assert_eq!((kept, grad.clone()), (Some(1378.1), vec![5.0]));
    grad = vec![6.0];
    assert!(!keep_verify_leg(&mut kept, &mut kept_grad, Some(1378.2), &mut grad));
    assert_eq!(grad, vec![5.0]);
    // Before any leg is kept there is nothing to restore: a first leg with no feasible
    // evaluation leaves the gradient alone.
    let (mut k, mut kg) = (None, None::<Vec<f64>>);
    let mut g = vec![7.0];
    assert!(!keep_verify_leg(&mut k, &mut kg, None, &mut g));
    assert_eq!(g, vec![7.0]);
}

/// #2507 review: end to end, a verification leg that ends above the kept one must hand back
/// the kept leg's whole EBE state, not only its point. Every leg's improving evaluations
/// republish `best_solve`, so without the hand-back the final restore reads the kept point
/// with the discarded leg's η̂ / `H` / κ, whose `xs` no longer matches and so is never scored.
/// The legs are forced to the cap (`UNPROFILED_VERIFY_NEVER_SETTLE`) so several run. The
/// straddle: a leg that is not kept must actually occur, or the hand-back is never exercised.
#[test]
fn a_leg_that_is_not_kept_hands_back_the_kept_ebe_state() {
    use crate::parser::model_parser::parse_full_model;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let text = std::fs::read_to_string("tests/fixtures/mm_basin_shift/mm.ferx")
        .expect("fixture model exists");
    let parsed = parse_full_model(&text).expect("fixture model parses");
    let model = parsed.model;
    let pop =
        read_nonmem_csv(Path::new("tests/fixtures/mm_basin_shift/mm_basin10.csv"), None, None)
            .expect("fixture data loads");
    let opts = FitOptions {
        optimizer: Optimizer::NloptLbfgs,
        run_covariance_step: false,
        report_final_gradient: false,
        verbose: false,
        threads: Some(1),
        ..parsed.fit_options.clone()
    };
    // Whether a forced leg ends no lower than the kept one is a 1e-9-level coin: the legs of
    // this fit all end at −43.18585 and only the last digits order them, and which way they
    // fall moves with the CPU's libm. So the start is jittered (relative 1e-3 steps on the
    // first θ) until a leg is not kept, as `cold_mode_pair` jitters its starts; the claims are
    // asserted on that fit. Under FOCEI this fixture no longer traps since #2549's predicted
    // warm start (see `tests/ebe_basin_shift.rs`), so the first attempt is the one reported
    // and takes the legs; the hand-back does not depend on which attempt that is.
    let mut tried = Vec::new();
    let mut found = None;
    for k in 0..16 {
        let mut start = model.default_params.clone();
        start.theta[0] *= 1.0 + 1e-3 * f64::from(k);
        UNPROFILED_VERIFY_NEVER_SETTLE.with(|c| c.set(true));
        UNPROFILED_VERIFY_LEGS.with(|v| v.borrow_mut().clear());
        HELD_SOLVE_AT_RESTORED.with(|c| c.set(None));
        // Recorded on this thread: the leg switches above are thread-locals of the caller.
        let (result, rec) = crate::estimation::inner_optimizer::record_inner_solves(|| {
            optimize_nlopt(
                &model,
                &pop,
                &start,
                &opts,
                &OuterFdDeclineLog::new(pop.subjects.len()),
                None,
                &[],
            )
        });
        UNPROFILED_VERIFY_NEVER_SETTLE.with(|c| c.set(false));
        let legs = UNPROFILED_VERIFY_LEGS.with(|v| v.borrow_mut().split_off(0));
        let held_at_restored = HELD_SOLVE_AT_RESTORED.with(|c| c.get());
        let mut kept = f64::INFINITY;
        let mut not_kept = 0;
        for b in legs.iter().filter_map(|l| l.best) {
            if b < kept {
                kept = b;
            } else {
                not_kept += 1;
            }
        }
        eprintln!("jitter {k}: {} legs, {not_kept} not kept, OFV {}", legs.len(), result.ofv);
        if not_kept > 0 {
            found = Some((rec, held_at_restored));
            break;
        }
        tried.push(legs.iter().map(|l| l.best).collect::<Vec<_>>());
    }
    let (rec, held_at_restored) = found.unwrap_or_else(|| {
        panic!("no jittered start runs a leg that ends no lower than the kept one: {tried:?}")
    });
    assert_eq!(
        held_at_restored,
        Some(true),
        "the final restore holds the kept leg's EBE state, at the restored point"
    );
    // #2549 review r2 #1: a leg starts cold, and its cold start drops the mode response with
    // the modes, so no warm start is ever predicted from the zero-filled leg seed (which,
    // being non-zero after `0 + J·Δx`, was taken for a warm start and skipped the cold
    // solve's screens). The straddle: predictions do run in this fit.
    assert!(!rec.predictions.is_empty(), "the predictor is live in this fit");
    for p in &rec.predictions {
        assert!(
            p.modes.iter().any(|m| m.iter().any(|&v| v != 0.0)),
            "pass {}: a warm start was predicted from the zero-filled leg seed",
            p.pass
        );
    }
}

/// Both #2645 passes, for `LEG_PASSES_OFF`.
const BOTH_PASSES: &[LegStart] = &[LegStart::ColdModes, LegStart::NewtonStep];

/// One fit of a `tests/fixtures/cold_mode_leg` dataset with the #2645 cold-mode pass on or
/// off, and the legs it ran, from the model's start with its thetas moved by a relative 1e-9
/// in a pattern fixed by `jitter` (`0`: the start itself).
fn cold_mode_fit(
    csv: &str, off: &'static [LegStart], jitter: usize,
) -> (OuterResult, Vec<UnprofiledLeg>) {
    use crate::parser::model_parser::parse_full_model;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let text = std::fs::read_to_string("tests/fixtures/cold_mode_leg/model.ferx")
        .expect("fixture model exists");
    let parsed = parse_full_model(&text).expect("fixture model parses");
    let pop =
        read_nonmem_csv(Path::new(&format!("tests/fixtures/cold_mode_leg/{csv}")), None, None)
            .expect("fixture data loads");
    let opts = FitOptions {
        optimizer: Optimizer::NloptLbfgs,
        run_covariance_step: false,
        report_final_gradient: false,
        verbose: false,
        threads: Some(1),
        ..parsed.fit_options.clone()
    };
    let mut start = parsed.model.default_params.clone();
    if jitter > 0 {
        for (i, t) in start.theta.iter_mut().enumerate() {
            *t *= 1.0 + 1e-9 * ((jitter as f64) * (i as f64 + 1.3)).sin();
        }
    }
    LEG_PASSES_OFF.with(|o| o.set(off));
    UNPROFILED_VERIFY_LEGS.with(|v| v.borrow_mut().clear());
    let result = optimize_nlopt(
        &parsed.model,
        &pop,
        &start,
        &opts,
        &OuterFdDeclineLog::new(pop.subjects.len()),
        None,
        &[],
    );
    LEG_PASSES_OFF.with(|o| o.set(&[]));
    (result, UNPROFILED_VERIFY_LEGS.with(|v| v.borrow_mut().split_off(0)))
}

/// Whether a [`cold_mode_fit`] ground to the evaluation cap: no verified stop (no legs), or
/// a leg that ran out of evaluations, leaving none for the passes.
fn ground(legs: &[UnprofiledLeg]) -> bool {
    legs.is_empty()
        || legs.iter().any(|l| matches!(l.ret, Ok((nlopt::SuccessState::MaxEvalReached, _))))
}

/// The pair a #2645 slow test compares — the fit with the passes `off` and the fit with the
/// passes `on` — from the first of twelve fixed starts ([`cold_mode_fit`]) where neither fit
/// grinds (a kept leg may, and is then rightly not verified: one of 24 starts of
/// `newton_wins.csv`, while 10 of 24 ground in the `off` fit before #3735) and on which the test's `premise` (its straddle: the kind of leg it is about
/// actually ran) holds; the claims are then asserted on that pair. These fixtures have subjects with second EBE modes, so which trajectory a
/// start takes is chaotic: measured (#2706) over starts moved by a relative 1e-9, 3 of 10
/// grind on `both_rounds.csv` and 31 of 50 on `cold_loses.csv` on unchanged code (22 of 50
/// under #2706's round-off-level gradient change, which moved `cold_loses.csv`'s own start
/// onto one). Start 0 is the model's start, so a pair that does
/// not grind there is the one it always compared.
fn cold_mode_pair(
    csv: &str, off: &'static [LegStart], on: &'static [LegStart],
    premise: impl Fn(&[UnprofiledLeg], &[UnprofiledLeg]) -> bool,
) -> ((OuterResult, Vec<UnprofiledLeg>), (OuterResult, Vec<UnprofiledLeg>)) {
    let mut tried = Vec::new();
    for jitter in 0..12 {
        let (off_fit, off_legs) = cold_mode_fit(csv, off, jitter);
        if ground(&off_legs) {
            tried.push((off_fit.ofv, off_legs.len()));
            continue;
        }
        // The `on` fit's final restore is the one a test reads the probe of.
        HELD_SOLVE_AT_RESTORED.with(|c| c.set(None));
        let (on_fit, on_legs) = cold_mode_fit(csv, on, jitter);
        if ground(&on_legs) || !premise(&off_legs, &on_legs) {
            tried.push((on_fit.ofv, on_legs.len()));
            continue;
        }
        return ((off_fit, off_legs), (on_fit, on_legs));
    }
    panic!(
        "{csv}: no start both stops short of the evaluation cap and meets the test's premise \
         ((OFV, legs): {tried:?})"
    );
}

/// #2645, the one fit a PR runs: both rounds open and run legs of their own, on the simulated
/// dataset that did so most steadily of twelve tried on both platforms (20 subjects, six legs
/// and 196.7247 on Linux aarch64 and macOS arm64; ~22 s one-threaded on x86_64, measured
/// 2026-11-19, the same before #2939). What the rounds gain, and what a
/// losing round leaves, is pinned by the `slow-tests` pairs below.
///
/// The fixture's subjects have second EBE modes, so which trajectory a start takes is
/// chaotic: measured (#2706) over ten starts moved by a relative 1e-9, 3 of 10 grind to the
/// evaluation cap near OFV 198.8 with no verified stop (and so no rounds) and the rest stop
/// at 196.72 — on unchanged code; 4 of 10 under #2706's round-off-level gradient change,
/// which moved the start itself onto a trajectory whose warm leg exhausts the cap at 198.12.
/// A stop can also settle so well that no Newton step is due: with #3702 and #3704 together the
/// start itself ends at 196.724711 with two legs, on either alone with three.
/// So the claim is that one of twelve fixed starts opens both rounds, not that whichever
/// trajectory the start's last bits pick does. Mutation: either round never opens -> red.
#[test]
fn a_verified_stop_runs_both_rounds() {
    let mut tried = Vec::new();
    for jitter in 0..12 {
        LEG_ROUNDS_RUN.with(|r| r.borrow_mut().clear());
        let (fit, legs) = cold_mode_fit("both_rounds.csv", &[], jitter);
        assert!(fit.ofv.is_finite(), "{}", fit.ofv);
        let rounds = LEG_ROUNDS_RUN.with(|r| r.borrow_mut().split_off(0));
        if !ground(&legs) && rounds == [LegStart::ColdModes, LegStart::NewtonStep] {
            return;
        }
        tried.push((fit.ofv, legs.len(), rounds));
    }
    panic!("no start ran both rounds ((OFV, legs, rounds): {tried:?})");
}

/// A [`drive_leg_passes`] pass of the test below: which starts ran, and what each one does.
struct FakePasses<'a> {
    ran: std::cell::RefCell<Vec<LegStart>>,
    probe: &'a std::cell::Cell<bool>,
    latched: &'a std::sync::atomic::AtomicBool,
    kept: &'a std::cell::Cell<Option<f64>>,
}

impl FakePasses<'_> {
    /// `start` runs: it fires the probe and the latch, and lowers the incumbent if `wins`.
    fn run(&self, start: LegStart, wins: bool) -> PolishEnd {
        self.ran.borrow_mut().push(start);
        self.probe.set(true);
        self.latched.store(true, Ordering::Relaxed);
        if wins {
            self.kept.set(Some(1.0));
        }
        PolishEnd::Settled
    }
}

/// #2645 review: a discarded round leaves nothing behind. A cold round that lost, its probe
/// fired, must not stop the Newton round, and neither its probe nor its latch outlives it.
/// The straddle: the same probe from a round that *won* does stop the Newton round.
#[test]
fn a_discarded_round_leaves_its_probe_and_latch_behind() {
    let run = |cold_wins: bool| {
        let (probe, latched) =
            (std::cell::Cell::new(false), std::sync::atomic::AtomicBool::new(false));
        let kept = std::cell::Cell::new(Some(2.0));
        let fake =
            FakePasses { ran: Default::default(), probe: &probe, latched: &latched, kept: &kept };
        drive_leg_passes(
            PolishEnd::Settled,
            |v| *v,
            || false,
            PassState {
                basin_probe_fired: &probe,
                stagnation_latched: &latched,
                kept_best: &kept,
                mixture: false,
            },
            || true,
            |start, _| fake.run(start, start == LegStart::ColdModes && cold_wins),
        );
        let ran = fake.ran.borrow().clone();
        (ran, probe.get(), latched.load(Ordering::Relaxed))
    };
    let both = vec![LegStart::ColdModes, LegStart::NewtonStep];
    assert_eq!(run(false), (both, false, false), "both rounds lost");
    assert_eq!(
        run(true),
        (vec![LegStart::ColdModes], true, true),
        "a kept round's probe stands, and goes to the restart"
    );
}

/// #2645 review r2: a stop that owes a restart takes no round, and the question costs its
/// cold solve only where a round would otherwise run: not on a stop the legs did not settle.
#[test]
fn a_stop_that_owes_a_restart_takes_no_round() {
    let run = |end: PolishEnd, free: bool| {
        let (probe, latched) =
            (std::cell::Cell::new(false), std::sync::atomic::AtomicBool::new(false));
        let kept = std::cell::Cell::new(None);
        let (asked, ran) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
        drive_leg_passes(
            end,
            |v| *v,
            || false,
            PassState {
                basin_probe_fired: &probe,
                stagnation_latched: &latched,
                kept_best: &kept,
                mixture: false,
            },
            || {
                asked.set(asked.get() + 1);
                free
            },
            |_, v| {
                ran.set(ran.get() + 1);
                *v
            },
        );
        (asked.get(), ran.get())
    };
    assert_eq!(run(PolishEnd::Settled, true), (1, 2), "asked once, both rounds");
    assert_eq!(run(PolishEnd::Settled, false), (1, 0));
    assert_eq!(run(PolishEnd::BudgetSpent, true), (0, 0));
}

/// #2645 review r2: the two restarts the final check can file, each on its own side, at the
/// `restart_wins.csv` numbers and at the rules' own edges.
#[test]
fn verified_stop_owes_a_restart_reads_both_restart_causes() {
    // #1277: a cold solve materially worse, on the consistency check's relative bound.
    assert!(verified_stop_owes_a_restart(778.06, 781.31));
    let bound = PLATEAU_CONSISTENCY_REL_TOL * (1.0 + 778.06);
    assert!(!verified_stop_owes_a_restart(778.06, 778.06 + 0.9 * bound));
    assert!(verified_stop_owes_a_restart(778.06, 778.06 + 1.1 * bound));
    // #1565: a cold solve better by more than the basin tolerance.
    assert!(!verified_stop_owes_a_restart(778.06, 778.06 - 0.9 * BASIN_SHIFT_ABS_TOL));
    assert!(verified_stop_owes_a_restart(778.06, 778.06 - 1.1 * BASIN_SHIFT_ABS_TOL));
    // The stop nothing would restart.
    assert!(!verified_stop_owes_a_restart(778.06, 778.06));
    // A cold solve with no usable objective is the final check's, not a round's.
    assert!(verified_stop_owes_a_restart(778.06, f64::NAN));
}

/// #2645 review: a cancel stops the rounds, between them as at the first. The flag is read
/// per round: it is raised by the cold round here, and the Newton round does not start.
#[test]
fn a_cancel_starts_no_further_round() {
    let (probe, latched) = (std::cell::Cell::new(false), std::sync::atomic::AtomicBool::new(false));
    let kept = std::cell::Cell::new(None);
    let cancelled = std::cell::Cell::new(false);
    let ran = std::cell::RefCell::new(Vec::new());
    drive_leg_passes(
        PolishEnd::Settled,
        |v| *v,
        || cancelled.get(),
        PassState {
            basin_probe_fired: &probe,
            stagnation_latched: &latched,
            kept_best: &kept,
            mixture: false,
        },
        || true,
        |start, v| {
            ran.borrow_mut().push(start);
            cancelled.set(true);
            *v
        },
    );
    assert_eq!(*ran.borrow(), vec![LegStart::ColdModes]);
}

/// #2645 review r2, "a round improves, the restart improves more". Rounds would take this
/// stop from 778.06 (cold 781.31) to 777.17 and report that converged, suppressing the
/// restarts that reach 775.45. A stop that owes a restart takes no round, so the fit with them
/// on ends no higher than the fit with them off. Not equal: once the restart has run, its own
/// stop is free to take rounds, which on Linux end 0.91 lower. Without the gate this reads
/// +0.79 (Linux aarch64) and +1.72 (macOS arm64).
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: two fits to convergence; opt in with --features slow-tests"
)]
fn a_round_does_not_take_a_stop_from_its_restart() {
    let ((off, off_legs), (on, on_legs)) =
        cold_mode_pair("restart_wins.csv", BOTH_PASSES, &[], |_, _| true);
    eprintln!("off {} on {}", off.ofv, on.ofv);
    assert!(on.ofv.is_finite(), "{}", on.ofv);
    assert!(
        on.ofv <= off.ofv,
        "a round must not cost the fit its restart: on {} off {} ({} and {} legs)",
        on.ofv,
        off.ofv,
        on_legs.len(),
        off_legs.len()
    );
}

/// #2645, the side where the cold modes win. Warm legs alone verify the stop on the modes the
/// fit holds; the pass finds the lower optimum another mode leads to. Re-picked for #3153,
/// whose opening-step scale moved the original `cold_wins.csv` fit to the optimum without
/// needing the pass: this data is the original with each observation given 8% multiplicative
/// Gaussian noise (seed 33 of 60 tried, the fastest to meet the premise), simulated, not
/// measured. Gain 0.2468 on Linux x86_64; the bound is under a fourth of that.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: two fits to convergence; opt in with --features slow-tests"
)]
fn a_cold_mode_leg_below_the_verified_incumbent_is_kept() {
    // A start where the pass has legs to run: since polished modes are adopted into the EBE
    // store (#2786), the warm fit can already sit on the cold modes' optimum, leaving the pass
    // nothing to do; the test is about a pass that does run.
    let ((off, off_legs), (on, on_legs)) =
        cold_mode_pair("cold_wins.csv", BOTH_PASSES, &[LegStart::NewtonStep], |off, on| {
            on.len() > off.len()
        });
    eprintln!("off {} ({} legs), on {} ({} legs)", off.ofv, off_legs.len(), on.ofv, on_legs.len());
    assert!(on.ofv.is_finite() && off.ofv.is_finite());
    assert!(on_legs.len() > off_legs.len(), "the pass must run legs of its own: {on_legs:?}");
    assert!(
        on.ofv < off.ofv - 1e-3,
        "the cold modes reach a lower optimum: on {} off {}",
        on.ofv,
        off.ofv
    );
    assert!(on.converged, "a kept pass still verifies the stop");
}

/// #2645, the Newton pass: the legs settle on a stop that is no minimum, and a leg from the
/// capped BHHH step leaves it. Re-picked for #3153 alongside `cold_wins.csv` above, same
/// noise: seed 37's `newton_wins.csv` gains 1.6988 (2 legs off, 4 on) both on a Linux x86_64
/// host and on CI's `slow-tests.yml` runner, scanned over all 60 seeds on both. Seed 33, the
/// first pick, gained 1.2673 on the host and nothing on CI. The bound is under a fourth of
/// that.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: two fits to convergence; opt in with --features slow-tests"
)]
fn a_newton_leg_leaves_a_verified_stop_that_is_no_minimum() {
    // A start whose warm fit stops short of the lower optimum: many reach it on their
    // own (10 of 24 starts moved by k·1e-9, before #3700 and after), leaving the pass nothing to
    // gain.
    let best = |legs: &[UnprofiledLeg]| {
        legs.iter().filter_map(|l| l.best).fold(f64::INFINITY, f64::min) // nan-ok: `filter_map` keeps only a feasible leg's best
    };
    let ((off, off_legs), (on, on_legs)) =
        cold_mode_pair("newton_wins.csv", BOTH_PASSES, &[LegStart::ColdModes], |off, on| {
            best(on) < best(off) - 0.4
        });
    eprintln!("off {} on {}", off.ofv, on.ofv);
    assert!(on.ofv.is_finite() && off.ofv.is_finite());
    assert!(on_legs.len() > off_legs.len(), "the pass must run legs of its own: {on_legs:?}");
    assert!(
        on.ofv < off.ofv - 0.4,
        "the Newton leg reaches a lower optimum: on {} off {}",
        on.ofv,
        off.ofv
    );
    assert!(on.converged, "a kept pass still verifies the stop");
}

/// #2645, the side where they lose: the leg from the cold modes ends far above the verified
/// incumbent, so the fit reports exactly what it reports without the pass. The straddle is
/// that such a leg actually ran. This is what makes the cold start safe to try on the case
/// #2549 stopped it for.
#[test]
#[cfg_attr(
    not(feature = "slow-tests"),
    ignore = "slow: two fits to convergence; opt in with --features slow-tests"
)]
fn a_cold_mode_leg_above_the_verified_incumbent_changes_nothing() {
    // `cold_mode_pair` clears the probe before the `on` fit, which it runs last.
    let ((off, off_legs), (on, on_legs)) = cold_mode_pair(
        "cold_loses.csv",
        BOTH_PASSES,
        &[LegStart::NewtonStep],
        |off_legs, on_legs| {
            let verified = off_legs.iter().filter_map(|l| l.best).fold(f64::INFINITY, f64::min); // nan-ok: `filter_map` keeps only a feasible leg's best
            on_legs.iter().filter_map(|l| l.best).any(|b| b > verified + 1.0)
        },
    );
    let held_at_restored = HELD_SOLVE_AT_RESTORED.with(|c| c.get());
    let verified = off_legs.iter().filter_map(|l| l.best).fold(f64::INFINITY, f64::min); // nan-ok: `filter_map` keeps only a feasible leg's best
    assert!(verified.is_finite(), "the warm legs ran: {off_legs:?}");
    assert!(
        on_legs.iter().filter_map(|l| l.best).any(|b| b > verified + 1.0),
        "the fixture must run a cold-mode leg that loses: {on_legs:?}"
    );
    assert_eq!(on.ofv, off.ofv, "a losing pass leaves the OFV alone");
    assert_eq!(on.params.theta, off.params.theta, "and the estimates");
    assert_eq!(on.converged, off.converged, "and the verdict");
    assert_eq!(
        held_at_restored,
        Some(true),
        "the final restore holds the verified incumbent's EBE state"
    );
}

/// #2507 / #1564: `optimize_nlopt` runs its attempts with the covariance step deferred and
/// runs it once on the result it reports. On a fit that never restarts, that must reproduce
/// the inline step an undeferred attempt computes, bit for bit — the step reads the attempt's
/// published packed estimate and final EBEs, `H` and κ, the same inputs the inline step had.
/// The straddle: the same attempt with the step off carries no matrix.
#[test]
fn the_reported_covariance_step_reproduces_the_inline_one() {
    use crate::parser::model_parser::parse_model_file;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_file(Path::new("examples/one_cpt_iv.ferx")).expect("model parses");
    let pop = read_nonmem_csv(Path::new("data/one_cpt_iv.csv"), None, None).expect("data loads");
    let opts = |run_cov: bool| FitOptions {
        method: EstimationMethod::FoceI,
        interaction: true,
        optimizer: Optimizer::NloptLbfgs,
        run_covariance_step: run_cov,
        report_final_gradient: false,
        verbose: false,
        threads: Some(1),
        ..FitOptions::default()
    };
    let declines = || OuterFdDeclineLog::new(pop.subjects.len());
    let once = |run_cov: bool| {
        optimize_nlopt_once(
            &model,
            &pop,
            &model.default_params,
            &opts(run_cov),
            false,
            &declines(),
            None,
            None,
            &[],
        )
    };
    let (inline, inline_outcome) = once(true);
    assert_eq!(inline_outcome.restart_cause(), None, "this fixture converges without a restart");
    assert!(
        once(false).0.covariance_matrix.is_none(),
        "with the step off the attempt carries no matrix"
    );
    let want = inline.covariance_matrix.clone().expect("the inline step produces a matrix");

    let before = covariance_steps_run_on(&pop);
    let reported =
        optimize_nlopt(&model, &pop, &model.default_params, &opts(true), &declines(), None, &[]);
    assert_eq!(covariance_steps_run_on(&pop) - before, 1, "one covariance step for the fit");
    let got = reported.covariance_matrix.expect("the reported result carries the matrix");
    assert_eq!(got.shape(), want.shape());
    assert!(
        got.iter().zip(want.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
        "reported {got} vs inline {want}"
    );
    assert_eq!(reported.covariance_method, inline.covariance_method);
    assert!(reported.covariance_wall_time_secs > 0.0);
}

/// #2507 end to end: on the #1565 trapped fixture the first leg ends on the basin probe and
/// is restarted. That leg used to run a full covariance step that the adopted restart then
/// discarded, so the fit ran two; now every attempt defers it and the fit runs one, on the
/// reported leg (the restart-chain twin of `a_retried_nlopt_fit_runs_one_covariance_step`). The straddle:
/// the restart must actually have run (its notice is on the result), or one step is what
/// any fit runs.
#[test]
fn a_restarted_fit_runs_one_covariance_step() {
    // The trap that restarts the fit is a plain search's; the structured one falls in none here.
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    use crate::parser::model_parser::parse_full_model;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let text = std::fs::read_to_string("tests/fixtures/mm_basin_shift/mm.ferx")
        .expect("fixture model exists");
    let parsed = parse_full_model(&text).expect("fixture model parses");
    let pop =
        read_nonmem_csv(Path::new("tests/fixtures/mm_basin_shift/mm_basin10.csv"), None, None)
            .expect("fixture data loads");
    // `fit()` rather than `optimize_nlopt` alone: the fixture traps on the trajectory the
    // full entry point takes (its preflight seeds the first evaluation), as
    // `tests/ebe_basin_shift.rs` measures it — with the unpredicted warm start the trap
    // belongs to, as there (#2549; the fit pool carries the switch onto its thread).
    let _off = WarmPredictorOff::new();
    let opts = FitOptions {
        run_covariance_step: true,
        verbose: false,
        threads: Some(1),
        ..parsed.fit_options.clone()
    };
    // Diffed, not read absolute: an earlier test's population may have had this address.
    let before = covariance_steps_run_on(&pop);
    let result = crate::fit(&parsed.model, &pop, &parsed.model.default_params, &opts)
        .expect("the fixture fit returns a result");
    let steps = covariance_steps_run_on(&pop) - before;
    assert!(
        result.warnings.iter().any(|w| w.contains("higher individual mode")),
        "the fixture must trap and restart, or this tests nothing (OFV {}, warnings {:?})",
        result.ofv,
        result.warnings
    );
    assert_eq!(steps, 1, "one covariance step, on the reported leg");
    assert!(
        result.covariance_matrix.is_some(),
        "the reported leg carries its matrix: {:?}",
        result.warnings
    );
}

/// `subjects_in_a_lower_cold_mode` counts exactly the subjects whose held EBEs score worse
/// than their cold ones by more than `PLATEAU_OFV_THRESHOLD` (#1565). Since #2549 the Tier-2
/// basin-shift fixture traps only under Laplace, whose per-subject term is not the one this
/// counts, so the count that names "1 subject's EBEs" in the FOCE(I) warning is pinned here:
/// the cold modes against themselves count none, one subject moved off its mode counts one,
/// and a `NaN` held state is never counted.
#[test]
fn the_lower_cold_mode_count_is_the_subjects_the_held_state_scores_worse() {
    use crate::parser::model_parser::parse_model_file;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_file(Path::new("examples/warfarin.ferx")).expect("warfarin parses");
    let pop = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("data loads");
    let params = &model.default_params;
    let mu = compute_mu_k(&model, &params.theta, true);
    let (cold, cold_h, _, cold_k) =
        run_inner_loop_warm(&model, &pop, params, 500, 1e-8, None, Some(&mu), 0, 0);
    let count = |held: &[DVector<f64>]| {
        subjects_in_a_lower_cold_mode(
            &model,
            &pop,
            params,
            (held, &cold_h, &cold_k),
            &cold,
            &cold_h,
            &cold_k,
            true,
        )
    };

    assert_eq!(count(&cold), 0, "the cold modes are not below themselves");
    let mut held = cold.clone();
    held[3][0] += 1.0;
    assert_eq!(count(&held), 1, "one subject held one unit of η off its mode");
    held[5][0] = f64::NAN;
    assert_eq!(count(&held), 1, "a NaN held state is never counted as a shift");
}

/// #2549 review r2 #1: a cold start drops the mode response with the modes. The response
/// belongs to the modes it was taken at, so a start that zero-fills them and kept it would
/// predict `0 + (dη̂/dx)·Δx`, which is no prediction of anything and, being non-zero, is
/// taken for a warm start.
#[test]
fn a_cold_start_drops_the_mode_response() {
    let mut state = new_nlopt_state(2, 2, &[0.0; 3], SalvageGuardPolicy::Off);
    state.cached_etas = vec![DVector::from_vec(vec![0.3, -0.1]); 2];
    state.cached_etas_kind = PrevEtas::Solved;
    state.pred_jac = Some(vec![vec![DVector::from_vec(vec![1.0, 2.0]); 3]; 2]);
    state.pred_anchor = vec![0.5; 3];
    state.reset_to_cold_start();
    assert!(state.cached_etas.iter().all(|e| e.len() == 2 && e.iter().all(|&v| v == 0.0)));
    // The zero fill is the cold placeholder again: kept as `Solved`, the next pass would
    // take it for a solve's output and skip every subject's cold multi-start.
    assert_eq!(state.cached_etas_kind, PrevEtas::Placeholder);
    assert!(state.pred_jac.is_none(), "the response went with the modes");
    assert!(state.pred_anchor.is_empty());
}

/// #2549: a quadrature fit's gradient tolerance stop, or its bare `Failure` /
/// `RoundoffLimited`, is a polish candidate — its stops are the reachable relative ones, met
/// mid-descent on a slow creep, and it has no verification legs — while a FOCE/FOCEI gradient
/// fit's (unreachable stops, verification legs) is not, and neither a latched stop, a spent
/// budget, a forced stop nor a cancelled run is. BOBYQA keeps its tolerance stops only.
#[test]
fn a_quadrature_tolerance_stop_is_polished() {
    use nlopt::{Algorithm, FailState, SuccessState};
    let ok = |s| Ok((s, 0.0));
    for algo in [Algorithm::Lbfgs, Algorithm::Slsqp] {
        for s in [SuccessState::FtolReached, SuccessState::XtolReached, SuccessState::Success] {
            assert!(tolerance_stop_needs_polish(algo, true, &ok(s), false, false));
            assert!(!tolerance_stop_needs_polish(algo, false, &ok(s), false, false));
        }
        assert!(!tolerance_stop_needs_polish(
            algo,
            true,
            &ok(SuccessState::FtolReached),
            true,
            false
        ));
        assert!(!tolerance_stop_needs_polish(
            algo,
            true,
            &ok(SuccessState::FtolReached),
            false,
            true
        ));
        assert!(!tolerance_stop_needs_polish(
            algo,
            true,
            &ok(SuccessState::MaxEvalReached),
            false,
            false
        ));
        for f in [FailState::Failure, FailState::RoundoffLimited] {
            assert!(tolerance_stop_needs_polish(algo, true, &Err((f, 0.0)), false, false));
            assert!(!tolerance_stop_needs_polish(algo, false, &Err((f, 0.0)), false, false));
        }
        assert!(!tolerance_stop_needs_polish(
            algo,
            true,
            &Err((FailState::ForcedStop, 0.0)),
            false,
            false
        ));
    }
    assert!(!tolerance_stop_needs_polish(
        Algorithm::Bobyqa,
        false,
        &Err((FailState::Failure, 0.0)),
        false,
        false
    ));
    // MMA never had reachable stops to begin with; BOBYQA is polished either way.
    assert!(!tolerance_stop_needs_polish(
        Algorithm::Mma,
        true,
        &ok(SuccessState::FtolReached),
        false,
        false
    ));
    assert!(tolerance_stop_needs_polish(
        Algorithm::Bobyqa,
        false,
        &ok(SuccessState::FtolReached),
        false,
        false
    ));
}

/// A quadrature polish whose last leg settles on its gain test, on a line-search `Failure`,
/// while the stop's Newton decrement still asks for a polish is not verified (#2585): on
/// pk2_big under Laplace (`PERT=0.3`, seed 4) L-BFGS stopped with a predicted gain of 38.3,
/// the leg failed without gaining, and the fit was reported converged 238 above the optimum.
/// A leg ending on its tolerance is not a stall, whatever the decrement says (seed 2: 0.41
/// predicted 0.003 from the optimum), and every other ending passes through.
#[test]
fn a_quadrature_polish_that_cannot_take_its_predicted_gain_is_stalled() {
    use nlopt::{FailState, SuccessState};
    let failure: NloptReturn = Err((FailState::Failure, 0.0));
    assert_eq!(
        quadrature_polish_end(PolishEnd::Settled, Some(38.3), &failure),
        PolishEnd::Stalled { predicted: 38.3 }
    );
    assert_eq!(quadrature_polish_end(PolishEnd::Settled, None, &failure), PolishEnd::Settled);
    for last in [
        Ok((SuccessState::FtolReached, 0.0)),
        Ok((SuccessState::XtolReached, 0.0)),
        Err((FailState::RoundoffLimited, 0.0)),
        Err((FailState::ForcedStop, 0.0)),
    ] {
        assert_eq!(
            quadrature_polish_end(PolishEnd::Settled, Some(0.41), &last),
            PolishEnd::Settled,
            "{last:?}"
        );
    }
    for end in [
        PolishEnd::NotNeeded,
        PolishEnd::BudgetSpent,
        PolishEnd::Skipped,
        PolishEnd::LegCapReached { last_gain: 0.5 },
    ] {
        assert_eq!(quadrature_polish_end(end, Some(38.3), &failure), end);
        assert_eq!(quadrature_polish_end(end, None, &failure), end);
    }
}

/// The stalled-polish warning asks for the tolerances to refit with where the fit integrates an ODE,
/// 100 times below its own and not below the engine's floors, and blames a switching mode where
/// nothing integrates or nothing is left to tighten. Mutations: the matrix exponential not asked;
/// the floors dropped; the tolerances of the options in place of the model's.
#[test]
fn the_stalled_polish_warning_names_the_tolerances_of_a_model_that_integrates() {
    let with = |structure: &str, options: &str| {
        let model = crate::parser::model_parser::parse_model_string(&format!(
            "[parameters]\n  theta TVCL(5, 0.1, 50)\n  theta TVV(50, 5, 500)\n  omega ETA_CL ~ 0.09\n  \
             sigma S ~ 0.1 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n\
             [structural_model]\n  {structure}\n[error_model]\n  DV ~ proportional(S)\n\
             [fit_options]\n  method = laplace\n{options}"
        ))
        .expect("parses");
        let w = polish_stalled_warning(38.3, &model);
        assert!(w.contains("3.830e1") && w.contains("not reported as converged"), "{w}");
        w
    };
    let ode = "ode(obs_cmt=central, states=[central])\n[odes]\n  \
               d/dt(central) = -CL/V * central / (1 + 0.01 * central)";
    let linear =
        "ode(obs_cmt=central, states=[central])\n[odes]\n  d/dt(central) = -CL/V * central";
    for (structure, options, named) in [
        (ode, "  ode_reltol = 1e-4\n  ode_abstol = 1e-8\n", Some(("1e-6", "1e-10"))),
        (ode, "  ode_reltol = 1e-11\n  ode_abstol = 1e-14\n", Some(("1e-12", "1e-14"))),
        (ode, "  ode_reltol = 1e-12\n  ode_abstol = 1e-14\n", None),
        (linear, "  ode_method = linear\n", None),
        ("pk one_cpt_iv(cl=CL, v=V)", "", None),
    ] {
        let w = with(structure, options);
        match named {
            Some((r, a)) => {
                let want = format!("`ode_reltol = {r}` and `ode_abstol = {a}`");
                assert!(w.contains(&want), "{options}: {w}");
            }
            None => assert!(!w.contains("ode_") && w.contains("switch"), "{options}: {w}"),
        }
    }
}

/// #2675, #3176, #3386: `outer_cache_warm_starts` hands every model the joint `η̂ ++ κ̂`
/// start (#2261), except that on ODE + IOV a subject's κ part is a seed or nothing (#2508):
/// the seed `held` carries, or this pass's `κ̂` where `held` is `None`, and only for a
/// subject whose cold scan moved it (`scan_moved`, or a seed in `held` when it is `None`).
/// Three models differ only in the structural engine — same ω/κ/σ, same κ on CL — and
/// cover both engine disjuncts of `is_ode_iov` plus its negative: a user `[odes]` model
/// (`ode_spec`), a closed-form transit model whose IOV routes to an ODE twin
/// (`absorption_ode_equivalent`, #814), and a closed-form oral model (neither). Each
/// leg's routing is asserted, so the set cannot silently collapse onto one arm.
/// Mutations this kills: the ODE + IOV arm ignoring `held` (`joint_warm_starts`); the
/// closed-form arm reading `held` or `scan_moved`; the seed taken from this pass's `κ̂`; an
/// η̂-only `held` read as a seed, or as a licence to hand this pass's `κ̂` (the #3359 rule);
/// `scan_moved` ignored (every subject seeded, #3386) or read off the wrong subject; and the
/// helper's `is_ode_iov(model)` narrowed to `n_kappa > 0 && ode_spec.is_some()` (transit
/// leg).
#[test]
fn outer_cache_warm_starts_hold_the_kappa_seed_only_on_an_ode_iov_model() {
    use crate::estimation::inner_optimizer::is_ode_iov;
    use crate::parser::model_parser::parse_model_string;

    const THETAS: &str = "[parameters]\n\
        theta TVCL(0.2, 0.001, 10.0)\n  theta TVV(10.0, 0.1, 500.0)\n\
        theta TVKA(1.5, 0.01, 50.0)\n";
    const HEAD: &str = "\
        omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n  omega ETA_KA ~ 0.30\n\
        kappa KAPPA_CL ~ 0.01\n\
        sigma PROP_ERR ~ 0.1 (sd)\n\
        [individual_parameters]\n\
        CL = TVCL * exp(ETA_CL + KAPPA_CL)\n  V = TVV * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)\n";
    const TAIL: &str = "[error_model]\n  DV ~ proportional(PROP_ERR)\n\
        [fit_options]\n  iov_column = OCC\n";
    let ode = parse_model_string(&format!(
        "{THETAS}{HEAD}[structural_model]\n  ode(obs_cmt=central, states=[depot, central])\n\
         [odes]\n  d/dt(depot) = -KA * depot\n\
         d/dt(central) = KA * depot / V - (CL/V) * central\n{TAIL}"
    ))
    .expect("ODE + IOV model parses");
    // Transit: KA's slot carries the mean transit time; the extra θ is the chain length.
    let transit = parse_model_string(&format!(
        "{THETAS}  theta TVN(3.0, 0.5, 20.0)\n{HEAD}  NTR = TVN\n\
         [structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=KA)\n{TAIL}"
    ))
    .expect("transit + IOV model parses");
    let closed = parse_model_string(&format!(
        "{THETAS}{HEAD}[structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n{TAIL}"
    ))
    .expect("closed-form IOV model parses");

    // The routing of each leg: κ live on all three; `ode` reaches `is_ode_iov` through
    // `ode_spec`, `transit` only through `absorption_ode_equivalent`, `closed` through neither.
    assert_eq!((ode.n_kappa, transit.n_kappa, closed.n_kappa), (1, 1, 1), "κ live on every leg");
    assert!(
        ode.ode_spec.is_some() && is_ode_iov(&ode),
        "ODE + κ model must be ODE + IOV via `ode_spec`"
    );
    assert!(
        transit.ode_spec.is_none()
            && transit.absorption_ode_equivalent.is_some()
            && is_ode_iov(&transit),
        "transit + κ model must be ODE + IOV via `absorption_ode_equivalent` alone"
    );
    assert!(!is_ode_iov(&closed), "closed-form + κ model must not be ODE + IOV");

    // Distinct per subject and per cell, so a dropped, reordered or misattributed κ
    // cell cannot coincide with the right answer; subject 1 has two occasions.
    let ehs = vec![
        DVector::from_vec(vec![0.11, -0.12, 0.13]),
        DVector::from_vec(vec![-0.21, 0.22, -0.23]),
    ];
    let kappas = vec![
        vec![DVector::from_vec(vec![0.31])],
        vec![DVector::from_vec(vec![-0.41]), DVector::from_vec(vec![0.42])],
    ];

    let joint = vec![
        DVector::from_vec(vec![0.11, -0.12, 0.13, 0.31]),
        DVector::from_vec(vec![-0.21, 0.22, -0.23, -0.41, 0.42]),
    ];
    // The seed a cold pass left: other η, other κ in every cell.
    let held = vec![
        DVector::from_vec(vec![9.1, 9.2, 9.3, 5.1]),
        DVector::from_vec(vec![9.4, 9.5, 9.6, -5.2, 5.3]),
    ];
    let seeded = vec![
        DVector::from_vec(vec![0.11, -0.12, 0.13, 5.1]),
        DVector::from_vec(vec![-0.21, 0.22, -0.23, -5.2, 5.3]),
    ];
    let bare = ehs.clone();
    for (name, m) in [("ODE + IOV", &ode), ("transit + IOV (ODE twin)", &transit)] {
        let warm = |held: Option<&[DVector<f64>]>, moved: Option<&[bool]>| {
            outer_cache_warm_starts(m, &ehs, &kappas, held, moved, None)
        };
        // A response serves its own subject only: no columns, no κ̂ (here a seed, and nothing).
        let dx = [Vec::new(), vec![DVector::zeros(5)]];
        for (moved, first) in [(true, &seeded[0]), (false, &ehs[0])] {
            assert_eq!(
                outer_cache_warm_starts(
                    m,
                    &ehs,
                    &kappas,
                    Some(&held),
                    Some(&[moved, false]),
                    Some(&dx)
                ),
                vec![first.clone(), joint[1].clone()],
                "{name}: κ̂ for the predicted subject, the held rule for the other"
            );
        }
        assert_eq!(warm(Some(&held), None), seeded, "{name}: η̂ from this pass, κ from the seed");
        assert_eq!(
            warm(Some(&ehs), None),
            bare,
            "{name}: a held start without κ stays η̂ alone, not this pass's κ̂ (#3386)"
        );
        assert_eq!(
            warm(Some(&[held[0].clone(), ehs[1].clone()]), None),
            vec![seeded[0].clone(), ehs[1].clone()],
            "{name}: the held rule is per subject (#3386)"
        );
        assert_eq!(
            warm(None, Some(&[true, false])),
            vec![joint[0].clone(), ehs[1].clone()],
            "{name}: a cold pass seeds with its own κ̂ only where its scan moved (#3386)"
        );
        assert_eq!(
            warm(None, Some(&[false, true])),
            vec![ehs[0].clone(), joint[1].clone()],
            "{name}: the scan's flags are read per subject (#3386)"
        );
        assert_eq!(warm(None, None), bare, "{name}: no flags and nothing held seeds no one");
        assert_eq!(warm(None, Some(&[])), bare, "{name}: a subject no flag covers is unseeded");
        assert_eq!(
            warm(Some(&held), Some(&[false, true])),
            vec![ehs[0].clone(), seeded[1].clone()],
            "{name}: pre-flight modes held whole keep the κ of the subjects its scan moved"
        );
    }
    assert_eq!(
        outer_cache_warm_starts(&closed, &ehs, &kappas, Some(&held), Some(&[false, false]), None),
        joint,
        "closed-form IOV: warm start is η̂ then every cell's κ̂, whatever was held (#2261)"
    );

    // A mixture's cache goes class by class through the same rule (#3176 review): class 0 is
    // held with a seed, class 1 was held without κ, so it stays η̂ alone; from a cold pass each
    // class reads its own scan's flags. Swapping the classes' `held`, `kappas` or
    // `scan_moved` reddens this.
    let other_kappas = vec![
        vec![DVector::from_vec(vec![0.61])],
        vec![DVector::from_vec(vec![-0.71]), DVector::from_vec(vec![0.72])],
    ];
    let modes = crate::estimation::mixture::MixtureClassModes {
        kappas: vec![kappas.clone(), other_kappas],
        scan_moved: vec![vec![true, false], vec![false, true]],
    };
    let by_class = vec![ehs.clone(), ehs.clone()];
    let held_by_class = vec![held.clone(), ehs.clone()];
    let class_1 = vec![
        DVector::from_vec(vec![0.11, -0.12, 0.13, 0.61]),
        DVector::from_vec(vec![-0.21, 0.22, -0.23, -0.71, 0.72]),
    ];
    assert_eq!(
        mixture_cache_warm_starts(&ode, &by_class, &modes, Some(&held_by_class)),
        vec![seeded.clone(), bare.clone()],
        "ODE + IOV mixture: each class keeps its own held seed, or none"
    );
    assert_eq!(
        mixture_cache_warm_starts(&ode, &by_class, &modes, None),
        vec![vec![joint[0].clone(), ehs[1].clone()], vec![ehs[0].clone(), class_1[1].clone()]],
        "ODE + IOV mixture from a cold pass: each class's own κ̂ where its own scan moved"
    );
    assert_eq!(
        mixture_cache_warm_starts(&closed, &by_class, &modes, Some(&held_by_class)),
        vec![joint, class_1],
        "closed-form IOV mixture: each class carries its κ̂ (#2261)"
    );
}

/// #2682: a first evaluation the EBE guard rejects on its unconverged fraction is solved
/// again warm from its own EBEs before it is judged ([`wants_start_warm_rescore`]).
mod start_warm_rescore {
    use super::*;

    fn stats(n_unconverged: usize, n_start_rejected: usize) -> InnerLoopStats {
        InnerLoopStats { n_unconverged, n_start_rejected, ..Default::default() }
    }

    /// Only the fraction trigger earns a re-solve: a hard start rejection holds a placeholder
    /// `(η, H)`, a non-finite objective is not an inner-budget problem, and an accepted start
    /// needs nothing. Each row is the one input that flips the answer from the first.
    #[test]
    fn only_the_fraction_trigger_is_rescored() {
        assert!(wants_start_warm_rescore(&stats(17, 0), 30, -1000.0, 0.1));
        assert!(!wants_start_warm_rescore(&stats(17, 1), 30, -1000.0, 0.1));
        assert!(!wants_start_warm_rescore(&stats(17, 0), 30, f64::NAN, 0.1));
        assert!(!wants_start_warm_rescore(&stats(17, 0), 30, -1000.0, 1.0));
        assert!(!wants_start_warm_rescore(&stats(3, 0), 30, -1000.0, 0.1));
    }

    /// A warm re-solve replaces the cold one only when the guard accepts it **and** its
    /// objective is finite (#2682 review r3). `ebe_guard_rejects` answers `false` for a
    /// non-finite objective, so the `NaN` / `∞` rows straddle the guard: accepted by it,
    /// refused here. Mutation: drop `raw_ofv.is_finite()` → those two rows go `true`.
    #[test]
    fn a_non_finite_warm_resolve_is_not_accepted() {
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(
                !ebe_guard_rejects(&stats(0, 0), 30, bad, 0.1),
                "premise: the guard alone accepts a non-finite objective ({bad})"
            );
            assert!(
                !warm_rescore_accepted(&stats(0, 0), 30, bad, 0.1),
                "a {bad} re-solve must not replace the cold solve"
            );
        }
        assert!(warm_rescore_accepted(&stats(0, 0), 30, -1040.0, 0.1));
        assert!(!warm_rescore_accepted(&stats(6, 0), 30, -1040.0, 0.1));
        assert!(!warm_rescore_accepted(&stats(0, 1), 30, -1040.0, 0.1));
    }

    /// The verbose line for a guarded evaluation names its trigger and the count behind it,
    /// one arm per trigger, and never prints the penalty as an `OFV =` (the issue's
    /// `Eval 1: OFV = 1000000050451.003662`).
    #[test]
    fn a_guarded_eval_line_names_its_trigger() {
        let frac = guarded_eval_line(&stats(17, 0), 30, -1040.5, 0.1);
        assert!(
            frac.contains("17 of 30 subjects' inner loops did not converge")
                && frac.contains("`max_unconverged_frac` = 0.1")
                && frac.contains("-1040.500000")
                && !frac.contains("OFV ="),
            "{frac}"
        );
        let hard = guarded_eval_line(&stats(17, 2), 30, -1040.5, 0.1);
        assert!(
            hard.contains("2 of 30 subjects rejected at their inner start")
                && !hard.contains("did not converge"),
            "{hard}"
        );
        let nonfinite = guarded_eval_line(&stats(17, 0), 30, f64::INFINITY, 0.1);
        assert!(
            nonfinite.contains("not finite") && !nonfinite.contains("EBE convergence guard"),
            "{nonfinite}"
        );
    }

    fn run(inner_maxiter: usize) -> (StartEval, usize) {
        let prep = crate::api::prepare_run(
            "examples/two_cpt_oral_cov.ferx",
            Some("data/two_cpt_oral_cov.csv"),
        )
        .expect("prepare two_cpt_oral_cov");
        let n_subj = prep.population.subjects.len();
        let opts = FitOptions {
            inner_maxiter,
            outer_maxiter: 1,
            run_covariance_step: false,
            verbose: false,
            ..prep.parsed.fit_options.clone()
        };
        let r = optimize_nlopt(
            &prep.parsed.model,
            &prep.population,
            &prep.init_params,
            &opts,
            &OuterFdDeclineLog::new(n_subj),
            None,
            &[],
        );
        (r.start_eval.expect("the unprofiled loop records its start"), n_subj)
    }

    /// The straddle, on `two_cpt_oral_cov` at `inner_maxiter = 3`: the cold first solve
    /// leaves 17 of 30 subjects unconverged, over `max_unconverged_frac = 0.1`, and before
    /// #2682 the guard rejected the start and every trial after it re-solved from the same
    /// zero cache. Re-solved warm, all 30 converge and the start is accepted at the
    /// objective the default inner budget gives it with no re-solve at all — measured
    /// −1040.033385 against −1040.033394 (Linux x86_64), a 9.1e-6 gap, bounded at 1e-4.
    ///
    /// Mutations: `wants_start_warm_rescore` → `false` reddens the `warm_rescored_from`
    /// assertion (the start is then `guard_rejected` with 17); the control's
    /// `is_none()` dies if the re-solve runs on an accepted start.
    #[test]
    fn a_start_rejected_cold_is_accepted_when_its_warm_resolve_converges() {
        let (start, n_subj) = run(3);
        let cold = start.warm_rescored_from.unwrap_or_else(|| {
            panic!("the cold start must be rejected and then re-solved warm: {start:?}")
        });
        assert!(
            cold as f64 / n_subj as f64 > 0.1,
            "non-degeneracy: the cold solve must exceed the guard's fraction ({cold} of \
             {n_subj}), or this fixture tests an accepted start"
        );
        assert!(
            !start.guard_rejected && start.n_unconverged == 0,
            "the warm re-solve is what is judged: {start:?}"
        );
        let (control, _) = run(200);
        assert!(
            control.warm_rescored_from.is_none() && !control.guard_rejected,
            "an accepted cold start is not re-solved: {control:?}"
        );
        assert!(start.ofv.is_finite() && control.ofv.is_finite());
        assert!(
            (start.ofv - control.ofv).abs() < 1e-4,
            "the warm re-solve scores the start the converged inner loop does: {} vs {}",
            start.ofv,
            control.ofv
        );
    }

    /// At `inner_maxiter = 2` the warm re-solve still leaves 6 of 30 unconverged, so the
    /// start stays rejected — and it is the **cold** solve that is reported (27), as before
    /// #2682, not the re-solve. Mutation: break with the re-solve when it is rejected too →
    /// `n_unconverged` reads 6.
    #[test]
    fn a_start_still_rejected_warm_keeps_its_cold_solve() {
        // The unconverged count pinned below is a plain search's (28 on the structured one).
        let _plain = crate::estimation::inner_optimizer::plain_metric();
        let (start, _) = run(2);
        assert!(start.guard_rejected, "{start:?}");
        assert_eq!(start.warm_rescored_from, None, "{start:?}");
        assert_eq!(start.n_unconverged, 27, "{start:?}");
    }
}

/// #2709: an outer evaluation whose inner pass the EBE guard is certain to reject stops
/// solving subjects ([`GuardStop`]).
mod guard_stop {
    use super::*;
    use crate::estimation::inner_optimizer::record_inner_solves;

    /// `examples/mm_iv.ferx` with every θ bound widened to (0, 1e5) and `inner_maxiter = 5`.
    /// The wide box lets the L-BFGS line search probe points far from the data, where 5 to
    /// 10 of the 10 subjects' inner loops do not converge in 5 iterations, so the guard
    /// rejects them. Measured on Linux x86_64 at `b9867c13`: 29 guard-rejected evaluations
    /// after the first feasible one at the default `max_unconverged_frac = 0.1`, and the
    /// fit still ends at OFV −336.6017.
    fn fixture() -> (CompiledModel, Population, ModelParameters, FitOptions) {
        let src = std::fs::read_to_string("examples/mm_iv.ferx").expect("example exists");
        let src = src
            .replace("theta TVVMAX(5.0,  0.1, 100.0)", "theta TVVMAX(5.0, 0, 100000)")
            .replace("theta TVKM(2.0,   0.01, 50.0)", "theta TVKM(2.0, 0, 100000)")
            .replace("theta TVV(10.0,   0.5, 200.0)", "theta TVV(10.0, 0, 100000)");
        assert_eq!(src.matches("100000").count(), 3, "the bound edit must apply");
        let parsed = crate::parser::model_parser::parse_full_model(&src).expect("parses");
        let population = crate::read_nonmem_csv(std::path::Path::new("data/mm_iv.csv"), None, None)
            .expect("data loads");
        let opts = FitOptions {
            inner_maxiter: 5,
            outer_maxiter: 12,
            run_covariance_step: false,
            verbose: false,
            ..parsed.fit_options.clone()
        };
        let init = parsed.model.default_params.clone();
        (parsed.model, population, init, opts)
    }

    /// One fit on one thread, so the solve count is deterministic: its result, the solves
    /// it ran and how many evaluations the stop cut short.
    fn fit(
        method: crate::types::EstimationMethod, stop_disabled: bool,
    ) -> (OuterResult, usize, usize) {
        let (model, population, init, opts) = fixture();
        let opts = FitOptions { method, ..opts };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .stack_size(crate::FIT_RAYON_STACK_SIZE)
            .build()
            .unwrap();
        // The objective runs on the pool's worker, so the thread-locals are set and read
        // there, inside `install`.
        let ((result, rec), stops) = pool.install(|| {
            GUARD_STOP_DISABLED.with(|c| c.set(stop_disabled));
            GUARD_STOPS.with(|c| c.set(0));
            let out = record_inner_solves(|| {
                optimize_nlopt(
                    &model,
                    &population,
                    &init,
                    &opts,
                    &OuterFdDeclineLog::new(population.subjects.len()),
                    None,
                    &[],
                )
            });
            let stops = GUARD_STOPS.with(std::cell::Cell::get);
            GUARD_STOP_DISABLED.with(|c| c.set(false));
            (out, stops)
        });
        (result, rec.solve_tols.len(), stops)
    }

    /// The stop changes nothing the optimizer sees: the same objective at every point, so
    /// the same path, bit for bit. Only the solve count drops. Under FOCEI and under
    /// Laplace, which are the two arms of `run_inner_loop_and_nll_prepared`; Laplace's
    /// stopped pass skips its quadrature and reports an infinite objective.
    ///
    /// Mutations:
    /// - stopping below the threshold (`>=` for `>` in the fraction test) stops passes the
    ///   guard would accept: the path changes and the equalities fail;
    /// - never stopping fails `stops > 0` and the solve count;
    /// - dropping the forced guard verdict on a stopped pass files Laplace's stopped
    ///   evaluations, with their infinite objective, as non-finite rejections: the
    ///   `ebe_convergence_warnings` equality fails.
    #[test]
    fn a_fit_is_bit_identical_with_the_stop_and_solves_fewer_subjects() {
        use crate::types::EstimationMethod;
        for method in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
            let (off, solves_off, stops_off) = fit(method, true);
            let (on, solves_on, stops_on) = fit(method, false);
            assert_eq!(stops_off, 0, "{method:?}: the switch must disable the stop");
            assert!(
                stops_on > 0,
                "{method:?}: fixture: the stop must fire on a guard-rejected evaluation"
            );
            assert!(off.ofv.is_finite() && on.ofv.is_finite());
            assert_eq!(
                on.ofv.to_bits(),
                off.ofv.to_bits(),
                "{method:?}: {} vs {}",
                on.ofv,
                off.ofv
            );
            assert_eq!(on.n_iterations, off.n_iterations, "{method:?}");
            assert_eq!(on.converged, off.converged, "{method:?}");
            // A stopped evaluation is still a guard rejection, not a non-finite one: the
            // count of guard-rejected evaluations is the same either way.
            assert_eq!(
                on.ebe_convergence_warnings, off.ebe_convergence_warnings,
                "{method:?}: a stopped evaluation must be counted as a guard rejection"
            );
            let bits = |p: &ModelParameters| -> Vec<u64> {
                p.theta
                    .iter()
                    .chain(p.omega.matrix.iter())
                    .chain(p.sigma.values.iter())
                    .map(|v| v.to_bits())
                    .collect()
            };
            assert_eq!(bits(&on.params), bits(&off.params), "{method:?}: the estimates differ");
            assert!(
                solves_on < solves_off,
                "{method:?}: the stopped passes must solve fewer subjects \
                 ({solves_on} vs {solves_off})"
            );
            eprintln!(
                "guard stop {method:?}: {stops_on} stopped evaluations, {solves_on} solves vs \
                 {solves_off}"
            );
        }
    }

    /// A stopped Laplace/AGQ pass does not run its quadrature over the placeholders: its
    /// objective is infinite. Without the skip every fit result is the same (the caller
    /// rejects the evaluation either way), so this pins the work it saves where it is done:
    /// removing the skip returns the quadrature's finite sum instead.
    #[test]
    fn a_stopped_quadrature_pass_skips_the_quadrature() {
        use crate::estimation::inner_optimizer::{build_schedule_cache, EbeResult, GuardStop};
        let (model, population, init, opts) = fixture();
        let opts = FitOptions { method: crate::types::EstimationMethod::Laplace, ..opts };
        let schedules = build_schedule_cache(&model, &population);
        let run = |stop: Option<&GuardStop>| {
            run_inner_loop_and_nll_prepared(
                &model,
                &population,
                &init,
                &opts,
                None,
                None,
                None,
                None,
                Some(&schedules),
                PrevEtas::Placeholder,
                None,
                stop,
            )
            .4
        };
        let full = run(None);
        assert!(full.is_finite(), "premise: the unstopped quadrature is finite ({full})");
        // A token already stopped by a hard rejection: every subject gets a placeholder.
        let stop = GuardStop::new(population.subjects.len(), 1, 0.1);
        let rejected = EbeResult {
            eta: DVector::zeros(model.n_eta),
            h_matrix: DMatrix::zeros(1, model.n_eta),
            fd_h_redone: false,
            terminal_hessian: None,
            converged: false,
            used_fallback: false,
            nm_polished: false,
            nll: f64::INFINITY,
            kappas: Vec::new(),
            hard_reject: true,
            screen_moved: false,
            twin_moved: false,
            kink_stall: false,
            iov_scan_moved: false,
            ipreds: None,
        };
        stop.record(&population.subjects[0], &rejected);
        assert!(stop.stopped(), "premise: the token is stopped");
        let stopped = run(Some(&stop));
        assert!(
            stopped == f64::INFINITY,
            "a stopped quadrature pass must not be summed ({stopped})"
        );
    }

    /// A run with no feasible evaluation never stops a pass, so its `W_NO_FEASIBLE_EVAL`
    /// reports the worst unconverged count over full passes, as before #2709. The same gate
    /// keeps the stop off the first evaluation, which #2682 re-solves from its own EBEs
    /// (killed there by `start_warm_rescore::a_start_rejected_cold_is_accepted_when_its_warm_resolve_converges`).
    ///
    /// `two_cpt_oral_cov` at `inner_maxiter = 1` is never feasible: every evaluation leaves
    /// most of the 30 subjects unconverged. Mutation: arming the stop on an infeasible run
    /// (`>= 0` for `> 0` on the feasible count) stops every pass after 4 subjects, and the
    /// warning's "at worst" count drops.
    #[test]
    fn a_run_with_no_feasible_evaluation_never_stops_a_pass() {
        let prep = crate::api::prepare_run(
            "examples/two_cpt_oral_cov.ferx",
            Some("data/two_cpt_oral_cov.csv"),
        )
        .expect("prepare two_cpt_oral_cov");
        let opts = FitOptions {
            inner_maxiter: 1,
            outer_maxiter: 5,
            run_covariance_step: false,
            verbose: false,
            ..prep.parsed.fit_options.clone()
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .stack_size(crate::FIT_RAYON_STACK_SIZE)
            .build()
            .unwrap();
        let run = |disabled: bool| {
            pool.install(|| {
                GUARD_STOP_DISABLED.with(|c| c.set(disabled));
                GUARD_STOPS.with(|c| c.set(0));
                let r = optimize_nlopt(
                    &prep.parsed.model,
                    &prep.population,
                    &prep.init_params,
                    &opts,
                    &OuterFdDeclineLog::new(prep.population.subjects.len()),
                    None,
                    &[],
                );
                let stops = GUARD_STOPS.with(std::cell::Cell::get);
                GUARD_STOP_DISABLED.with(|c| c.set(false));
                (r, stops)
            })
        };
        let (off, _) = run(true);
        let (on, stops) = run(false);
        let no_feasible =
            |r: &OuterResult| r.warnings.iter().any(|w| w.contains("W_NO_FEASIBLE_EVAL"));
        assert!(
            no_feasible(&off),
            "fixture: the run must have no feasible evaluation: {:?}",
            off.warnings
        );
        assert_eq!(stops, 0, "a run with no feasible evaluation must not stop a pass");
        assert_eq!(on.max_unconverged_subjects, off.max_unconverged_subjects);
        assert_eq!(on.warnings, off.warnings);
    }

    /// A stopped pass is reported on the subjects it solved, not on its end-of-pass
    /// statistics, which also count every unsolved placeholder as a hard rejection and as
    /// unconverged; an unstopped pass, or none, keeps its own.
    #[test]
    fn a_stopped_pass_reports_the_counts_of_the_subjects_it_solved() {
        use crate::estimation::inner_optimizer::{EbeResult, GuardStop};
        let unconverged = EbeResult {
            eta: DVector::zeros(1),
            h_matrix: DMatrix::zeros(1, 1),
            fd_h_redone: false,
            terminal_hessian: None,
            converged: false,
            used_fallback: true,
            nm_polished: false,
            nll: 0.0,
            kappas: Vec::new(),
            hard_reject: false,
            screen_moved: false,
            twin_moved: false,
            kink_stall: false,
            iov_scan_moved: false,
            ipreds: None,
        };
        let subject = Subject { id: "1".into(), observations: vec![1.0; 4], ..Default::default() };
        // The placeholders' end-of-pass picture: 8 more unconverged and hard-rejected.
        let pass = InnerLoopStats {
            n_unconverged: 10,
            n_fallback: 2,
            n_nm_polished: 0,
            n_start_rejected: 8,
            iov_scan_moved: Vec::new(),
        };
        let stop = GuardStop::new(10, 1, 0.1);
        stop.record(&subject, &unconverged);
        let (stats, solved) = stopped_pass_stats(Some(&stop), pass.clone());
        assert_eq!(solved, None, "1 of 10 does not stop");
        assert_eq!(stats.n_start_rejected, 8, "an unstopped pass keeps its own");
        stop.record(&subject, &unconverged);
        let (stats, solved) = stopped_pass_stats(Some(&stop), pass.clone());
        assert_eq!(solved, Some(2));
        assert_eq!(
            (stats.n_unconverged, stats.n_fallback, stats.n_start_rejected),
            (2, 2, 0),
            "{stats:?}"
        );
        let (stats, solved) = stopped_pass_stats(None, pass);
        assert_eq!((stats.n_start_rejected, solved), (8, None));
    }

    /// The verbose line of a stopped evaluation names its trigger, the counts it stopped on
    /// and the subjects it left unsolved. Each arm is asserted with the other's text absent.
    #[test]
    fn the_stopped_line_names_its_trigger_and_the_unsolved_subjects() {
        let stats = |n_unconverged, n_start_rejected| InnerLoopStats {
            n_unconverged,
            n_start_rejected,
            ..Default::default()
        };
        let frac = stopped_eval_line(&stats(2, 0), 3, 10, 0.1);
        assert!(
            frac.contains("after 3 of 10 subjects")
                && frac.contains("2 subjects' inner loops did not converge")
                && frac.contains("`max_unconverged_frac` = 0.1")
                && frac.contains("the other 7 were not solved")
                && !frac.contains("rejected at their inner start")
                && !frac.contains("not finite"),
            "{frac}"
        );
        let hard = stopped_eval_line(&stats(1, 1), 1, 10, 0.1);
        assert!(
            hard.contains("after 1 of 10 subjects")
                && hard.contains("1 subjects rejected at their inner start")
                && hard.contains("the other 9 were not solved")
                && !hard.contains("did not converge"),
            "{hard}"
        );
    }
}

/// #2799: `eval_budget_spent` is the budget state *after* a stagnation latch that the last
/// permitted evaluation falls inside has been attributed to the guard. On `one_cpt_iv` / SLSQP
/// with the #2462 verification leg off (the rule BOBYQA's polish keeps; under the verification
/// a spent budget is final and never reset), a budget that ends inside the latch makes NLopt
/// return `MaxEvalReached`, the plateau check takes the stop, and the fit is converged with
/// `eval_budget_spent == false`. The guard-off twin at the same budget runs out on its own
/// descent: `MaxEvalReached` and `true`. The budget is found, not fixed (#2901): the window
/// moves with the build by more than its own width, so the test takes the fewer of the two
/// runs' unbudgeted evaluation counts, minus one. That can be the window's bottom (Linux
/// x86_64 in #2901: latch at 107, budget 107) or its middle (macOS arm64). Mutation: fill
/// `eval_budget_spent` from
/// `max_eval_reached` as it stood *before* the latch reset → the latched run reads `true`.
#[test]
fn eval_budget_spent_is_read_after_the_latch_reset() {
    use crate::estimation::outer_optimizer::{
        optimize_nlopt_once, OuterFdDeclineLog, EVAL_BUDGET_OVERRIDE, UNPROFILED_VERIFY_OFF,
    };
    use crate::parser::model_parser::parse_model_file;
    use crate::read_nonmem_csv;
    use std::path::Path;

    let model = parse_model_file(Path::new("examples/one_cpt_iv.ferx")).expect("model parses");
    let pop = read_nonmem_csv(Path::new("data/one_cpt_iv.csv"), None, None).expect("data loads");
    let _off = WarmPredictorOff::new();
    let run = |guard: bool, budget: Option<u32>| {
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            optimizer: Optimizer::Slsqp,
            stagnation_guard: guard,
            run_covariance_step: false,
            report_final_gradient: false,
            verbose: false,
            ..FitOptions::default()
        };
        UNPROFILED_VERIFY_OFF.with(|o| o.set(true));
        EVAL_BUDGET_OVERRIDE.with(|o| o.set(budget));
        let out = optimize_nlopt_once(
            &model,
            &pop,
            &model.default_params,
            &opts,
            false,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            None,
            None,
            &[],
        );
        EVAL_BUDGET_OVERRIDE.with(|o| o.set(None));
        UNPROFILED_VERIFY_OFF.with(|o| o.set(false));
        out
    };
    // Both runs left to stop by themselves, then one evaluation fewer than either took
    // (`n_iterations` counts NLopt's objective evaluations): the unguarded run is still
    // descending there, and the guarded one has latched, which is asserted below. Why the
    // guarded run has latched by then: a latch takes effect from the *next* evaluation, which
    // answers with the incumbent and a zero gradient (`state.stagnation_stopped`), and that
    // answer is what ends SLSQP, so a latched run stops at least one evaluation after its
    // latch. Both runs share one trajectory up to the latch, so the unguarded count cannot
    // fall below it either.
    let (free, free_outcome) = run(true, None);
    let (free_off, _) = run(false, None);
    let by_itself = |r: &OuterResult| r.optimizer_stop.as_deref() != Some("MaxEvalReached");
    assert!(
        free_outcome.stagnation_latched && by_itself(&free) && by_itself(&free_off),
        "premise: both runs stop by themselves and the guarded one latches, got {:?} / {:?}",
        free.optimizer_stop,
        free_off.optimizer_stop
    );
    let evals = free.n_iterations.min(free_off.n_iterations);
    let budget = evals.checked_sub(1).and_then(|b| u32::try_from(b).ok());
    assert!(budget.is_some(), "premise: an evaluation count ({evals})");
    let (on, on_outcome) = run(true, budget);
    let (off, off_outcome) = run(false, budget);
    // Every message names the free stops and counts it was derived from: the premise only
    // rules out `MaxEvalReached`, so a free run that ended otherwise shows up here.
    let ctx = format!(
        "free evals {} / {} ({:?} / {:?}), budget {budget:?}",
        free.n_iterations, free_off.n_iterations, free.optimizer_stop, free_off.optimizer_stop
    );
    // The straddle: both runs end on the budget, one inside the latch and one outside it.
    assert!(on_outcome.stagnation_latched, "the guarded run must latch; {ctx}");
    assert!(!off_outcome.stagnation_latched, "guard off never latches; {ctx}");
    assert_eq!(on.optimizer_stop.as_deref(), Some("MaxEvalReached"), "{ctx}");
    assert_eq!(off.optimizer_stop.as_deref(), Some("MaxEvalReached"), "{ctx}");
    assert!(
        !on.eval_budget_spent,
        "a latch on the last permitted eval is the guard's stop, not the budget's; {ctx}"
    );
    assert!(on.converged, "the plateau check accepts the latched stop; {ctx}");
    assert!(off.eval_budget_spent, "the unguarded run spent its budget; {ctx}");
    assert!(!off.converged, "{ctx}");
}

/// #2799 r1 #2: the internal BFGS (`optimizer = bfgs`) publishes `eval_budget_spent` when its
/// loop runs off the end of `outer_maxiter`, and not when it converges. `one_cpt_iv` with a
/// 2-iteration budget cannot reach either stop rule; a 500-iteration budget converges on it
/// through the relative-change stop, and a 1-iteration budget with a tolerance every gradient
/// meets converges through the gradient-norm stop on its last permitted iteration. Mutation:
/// drop the `exited_early = true` on either convergence `break` → its run reads `true`;
/// fill `false` → the short run.
#[test]
fn internal_bfgs_reports_a_spent_iteration_budget() {
    use crate::estimation::outer_optimizer::{optimize_bfgs, OuterFdDeclineLog};
    use crate::parser::model_parser::parse_model_file;
    use crate::read_nonmem_csv;
    use std::path::Path;
    let model = parse_model_file(Path::new("examples/one_cpt_iv.ferx")).expect("model parses");
    let pop = read_nonmem_csv(Path::new("data/one_cpt_iv.csv"), None, None).expect("data loads");
    let run_gtol = |maxiter: usize, gtol: f64| {
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            interaction: true,
            optimizer: Optimizer::Bfgs,
            outer_maxiter: maxiter,
            outer_gtol: gtol,
            run_covariance_step: false,
            report_final_gradient: false,
            verbose: false,
            ..FitOptions::default()
        };
        optimize_bfgs(
            &model,
            &pop,
            &model.default_params,
            &opts,
            &OuterFdDeclineLog::new(pop.subjects.len()),
            None,
        )
    };
    let run = |maxiter: usize| run_gtol(maxiter, FitOptions::default().outer_gtol);
    let short = run(2);
    assert!(!short.converged);
    assert!(short.eval_budget_spent, "{:?}", short.warnings);
    let long = run(500);
    assert!(long.converged, "the straddle needs a converging twin: {:?}", long.warnings);
    assert!(!long.eval_budget_spent);
    // The gradient-norm stop on the last permitted iteration: a budget of 1 with a tolerance
    // every gradient meets converges on iteration 1, inside the range, so it is not spent.
    let gtol = run_gtol(1, 1e12);
    assert!(gtol.converged, "{:?}", gtol.warnings);
    assert_eq!(gtol.n_iterations, 1);
    assert!(!gtol.eval_budget_spent);
}

/// The Newton step from a verified incumbent (`predicted_newton_step`) is gated on
/// `analytic_outer_gradient_available`, which since #2786 includes AGQ and `[mixture]` models
/// as well as the FOCE-family scope the gate used to name. Both now form a step, with the
/// objective's own per-subject scores: AGQ's at `n_agq = 3`, a mixture's K-class marginal rows.
/// A model forced onto finite differences (`gradient = fd`) forms none, the control that shows
/// the gate and not the fixture decides. Dies when the gate narrows back (AGQ or the mixture
/// returns `None`, so those fits lose the Newton-start leg and report a different convergence
/// path) or stops honouring `gradient = fd`.
#[test]
fn the_newton_step_is_formed_for_agq_and_mixture_models_and_withheld_under_fd() {
    let base = r"
[parameters]
  theta TVCL1(1.2, 0.01, 100.0)
  theta TVCL2(2.5, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  omega ETA_CL ~ 0.05
  sigma EPS ~ 0.01
";
    let tail = r"
[individual_parameters]
  CL = if (MIXNUM == 1) TVCL1 * exp(ETA_CL) else TVCL2 * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(EPS)
";
    let mixture = format!(
        "{base}  theta MIXL(0.0, -10.0, 10.0)\n[mixture]\n  nsub = 2\n  logit(1) = MIXL\n{tail}"
    );
    let plain = format!("{base}{tail}").replace("MIXNUM == 1", "TVCL1 > 0.0");
    let pop = make_population(6);
    let step_for = |model: &CompiledModel, opts: &FitOptions| {
        let params = &model.default_params;
        let x = pack_params(params);
        let warm: Vec<DVector<f64>> =
            (0..pop.subjects.len()).map(|_| DVector::zeros(model.n_eta)).collect();
        let kappas = vec![Vec::new(); pop.subjects.len()];
        let ehs =
            if params.mixture.is_some() { warm } else { ebes_at(model, params, &pop, opts).1 };
        predicted_newton_step(
            model,
            &pop,
            params,
            &x,
            &ehs,
            &kappas,
            &compute_bounds(params),
            opts,
            &crate::estimation::nn_reg::NnRegularizer::build(model, &pop, opts),
            &build_prior_set(model, params),
        )
    };
    let finite = |label: &str, r: Option<(f64, Vec<f64>)>| {
        let (gain, step) = r.unwrap_or_else(|| panic!("{label}: the Newton step forms"));
        assert!(
            gain.is_finite() && step.iter().all(|d| d.is_finite()),
            "{label}: gain {gain}, step {step:?}"
        );
        eprintln!("{label}: predicted gain {gain:.4e}");
    };
    let agq = FitOptions {
        method: EstimationMethod::Laplace,
        n_agq: 3,
        run_covariance_step: false,
        ..FitOptions::default()
    };
    let m_plain = crate::parser::model_parser::parse_model_string(&plain).unwrap();
    let m_mix = crate::parser::model_parser::parse_model_string(&mixture).unwrap();
    assert!(m_mix.default_params.mixture.is_some(), "the mixture fixture is one");
    finite("AGQ (n_agq = 3)", step_for(&m_plain, &agq));
    finite("mixture", step_for(&m_mix, &focei_options()));
    for (label, src, o) in [("AGQ", &plain, &agq), ("mixture", &mixture, &focei_options())] {
        let mut fd = crate::parser::model_parser::parse_model_string(src).unwrap();
        fd.gradient_method = crate::types::GradientMethod::Fd;
        assert!(step_for(&fd, o).is_none(), "{label}: gradient = fd forms no Newton step");
    }
}

/// #3004 review: whether a decline is structural does not depend on the trial point, so a
/// subject that declines at every evaluation pays the recording once, not once per evaluation.
/// `OuterFdDeclineLog::is_structural` keeps the negative answer (which cannot change the gradient
/// the subject gets: the exact re-solve it routes to falls back to the same reconverged
/// difference) and asks again for a structural one. Mutation: drop the early return -> the
/// second ask probes again and the count reads 2; keep a positive answer too -> the structural
/// subject stops probing and its count reads 1.
#[test]
fn a_declined_subject_is_probed_for_structure_once_per_fit() {
    let log = OuterFdDeclineLog::new(2);
    let probes = || log.structural_probes.load(Ordering::Relaxed);
    assert!(!log.is_structural(0, || false));
    assert_eq!(probes(), 1);
    assert!(!log.is_structural(0, || panic!("asked again after a negative answer")));
    assert_eq!(probes(), 1, "the second decline of the same subject does not re-record");
    // Another subject is its own question.
    assert!(!log.is_structural(1, || false));
    assert_eq!(probes(), 2);
}

/// The other half: a structural answer is asked every time, and the subject keeps the
/// structural gradient.
#[test]
fn a_structural_decline_is_asked_every_evaluation() {
    let log = OuterFdDeclineLog::new(1);
    for k in 1..=3 {
        assert!(log.is_structural(0, || true));
        assert_eq!(log.structural_probes.load(Ordering::Relaxed), k);
    }
}

/// #3025: the quadrature tolerance stop's predicted remaining gain, formed on a Laplace
/// mixture, must read the mixture's own per-subject gradients. It used to form the
/// single-population quadrature score of each subject at the MIXEST class's mode and
/// predicted a gain of 5.43 OFV at the anchor optimum (`nonmem_anchor/mixture_laplace.ferx`,
/// OFV 301.7730, which BOBYQA, L-BFGS and a 2000-evaluation BOBYQA all reach), sending an
/// already-converged fit through polish legs. At the optimum (estimates to 5 digits) the
/// decrement is the size of the rounding of those digits.
///
/// Mutation that must redden this: dropping the mixture branch of
/// `quadrature_predicted_remaining_gain` (the single-population `score_routed` rows).
#[test]
fn quadrature_remaining_gain_of_a_laplace_mixture_is_zero_at_its_optimum() {
    let (model, pop) = mixture_iv_fixture();
    let opts = FitOptions { method: EstimationMethod::Laplace, ..Default::default() };
    let gain_at = |theta: [f64; 4]| {
        let mut params = model.default_params.clone();
        params.theta = theta.to_vec();
        let x = crate::estimation::parameterization::pack_params(&params);
        // The incumbent's class modes at `x` and the fit's schedule cache: the warm solve.
        let class_etas =
            crate::estimation::mixture::mixture_ofv(&model, &pop, &params, &opts, None)
                .etas_by_class;
        let schedules = crate::estimation::mixture::hoisted_schedules(&model, &pop, &opts)
            .expect("a quadrature objective");
        quadrature_predicted_remaining_gain(
            &model,
            &pop,
            &params,
            &x,
            &[],
            &[],
            None,
            &class_etas,
            &schedules,
            &compute_bounds(&params),
            &opts,
            &crate::estimation::nn_reg::NnRegularizer::build(&model, &pop, &opts),
            &build_prior_set(&model, &params),
        )
        .expect("the mixture's exact per-subject gradients form")
    };
    let gain = gain_at([0.94985, 2.81959, 10.01103, -0.11795]);
    assert!(gain < 0.05, "predicted gain {gain} at the optimum");
    // Moved off the optimum the same call predicts a real gain, so the number is live.
    let gain_off = gain_at([1.2, 2.81959, 10.01103, -0.11795]);
    assert!(gain_off > 1.0, "off-optimum gain {gain_off}");
}

/// A built-in optimizer that does not carry the mixture objective (`bfgs`, `lbfgs`,
/// `trust_region`) is replaced by what `auto` resolves to (#3034 review r2): NLopt L-BFGS on
/// the exact mixture gradient, BOBYQA where the loop has no analytic outer gradient
/// (`gradient = fd`, out of scope) — never a gradient-based optimizer on a gradient the loop
/// does not form. Both sides in one test, and the warning names what ran. Mutation: replace the
/// built-ins with `NloptLbfgs` unconditionally -> the no-gradient row reads L-BFGS.
#[test]
fn a_replaced_mixture_optimizer_follows_the_gradient_the_loop_forms() {
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(1.5, 0.01, 100.0)\n  theta TVV(10.0, 0.1, 1000.0)\n\
         omega ETA_CL ~ 0.06\n  sigma EPS ~ 0.02\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(EPS)\n",
    )
    .expect("model parses");
    for requested in [Optimizer::Bfgs, Optimizer::Lbfgs, Optimizer::TrustRegion] {
        let (with, w_with) = resolve_outer_optimizer(requested, &model, true, true);
        assert_eq!(with, Optimizer::NloptLbfgs, "{requested:?} with the exact gradient");
        let w_with = w_with.expect("an explicit replaced choice warns");
        assert!(
            w_with.contains("replaced by NLopt L-BFGS") && !w_with.contains("BOBYQA ("),
            "{w_with}"
        );
        let (without, w_without) = resolve_outer_optimizer(requested, &model, true, false);
        assert_eq!(without, Optimizer::Bobyqa, "{requested:?} without an analytic gradient");
        let w_without = w_without.expect("an explicit replaced choice warns");
        assert!(
            w_without.contains("replaced by BOBYQA") && !w_without.contains("replaced by NLopt"),
            "{w_without}"
        );
    }
    assert_eq!(
        resolve_outer_optimizer(Optimizer::Auto, &model, true, false),
        (Optimizer::Bobyqa, None),
        "auto without a gradient: BOBYQA, silently"
    );
}

// #2745: the #2462 verification leg on a mixture fit.

const MIXTURE_IV_MODEL: &str = r"
[parameters]
  theta TVCL1(1.2, 0.01, 100.0)
  theta TVCL2(2.5, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  theta MIXL(0.0, -10.0, 10.0)
  omega ETA_CL ~ 0.09 FIX
  sigma EPS ~ 0.04 FIX

[mixture]
  nsub = 2
  logit(1) = MIXL

[individual_parameters]
  CL = if (MIXNUM == 1) TVCL1 * exp(ETA_CL) else TVCL2 * exp(ETA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(EPS)
";

#[cfg(feature = "slow-tests")]
const MIXTURE_IV_IOV_MODEL: &str = r"
[parameters]
  theta TVCL1(1.0, 0.01, 100.0)
  theta TVCL2(3.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  theta P1(0.5, 0.001, 0.999)
  omega ETA_CL ~ 0.05 FIX
  kappa KAPPA_CL ~ 0.02 FIX
  sigma EPS ~ 0.04 FIX

[mixture]
  nsub = 2
  p(1) = P1

[individual_parameters]
  CL = if (MIXNUM == 1) TVCL1 * exp(ETA_CL + KAPPA_CL) else TVCL2 * exp(ETA_CL + KAPPA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(EPS)
";

/// A public mixture fixture under `optimizer = auto` (L-BFGS since #3025), FOCEI, with the
/// verification leg switched `on` or off.
fn mixture_fit(
    model: &str, csv: &str, occ: Option<&str>, on: bool,
) -> (OuterResult, Vec<UnprofiledLeg>) {
    let model = crate::parser::model_parser::parse_model_string(model).unwrap();
    let pop = crate::read_nonmem_csv(std::path::Path::new(csv), Some(&["WT"]), occ).unwrap();
    let opts = FitOptions {
        verbose: false,
        run_covariance_step: false,
        interaction: true,
        ..FitOptions::default()
    };
    with_verify_leg(on, || optimize_population(&model, &pop, &model.default_params, &opts))
}

/// The fixtures a fit-level #2745 test runs: `mixture_iv` per PR, both under `slow-tests`, as
/// each is a converged fit.
const MIXTURE_FIXTURES: &[(&str, &str, Option<&str>)] = &[
    (MIXTURE_IV_MODEL, "tests/nonmem/mixture_iv.csv", None),
    #[cfg(feature = "slow-tests")]
    (MIXTURE_IV_IOV_MODEL, "tests/nonmem/mixture_iv_iov.csv", Some("OCC")),
];

/// #2745: a mixture's L-BFGS stop gets the verification leg. Measured on `mixture_iv` /
/// `mixture_iv_iov` (Linux aarch64, with the leg at its own tolerance): one leg each, gaining
/// 9.1e-13 and 1.1e-13, its first evaluation 1.9e-7 and 3.3e-8 from the loose fit's OFV, and
/// the leg-on fit 1.4e-12 and 0 from the leg-off one (301.582018391 / 470.814251781, both
/// converged); 25 against 21 evaluations and 36 against 30. macOS arm64 (re-measured on
/// `main` after #3025) reads the same first evaluations and evaluation counts, gains of 3.2e-12
/// and 1.1e-13, and 6.9e-12 and 0 between the fits. The bounds below are 10× the worst first
/// evaluation and 145× the worst fit difference. The leg finds
/// nothing on either, so this pins that it ran, started at the incumbent and did not disturb
/// the fit; the straddle is two tests down. Since #3153 a mixture's first leg takes the
/// opening-step cap too (it never did: the mixture gradient does not count in `n_grad_evals`),
/// and on `mixture_iv` (Linux x86_64) the leg gains 1.9e-8 and the two fits differ by 1.7e-8, at
/// 31 against 22 evaluations. On the structured inner search the leg on `mixture_iv_iov` gains
/// 2.1e-7; the fit bound is 1e-6. It does not pin the per-class seed: clearing
/// `cached_etas_by_class` at the leg's start leaves it green, because a cold class solve
/// reaches the same modes here.
#[test]
fn a_mixture_stop_gets_one_verification_leg() {
    for &(model, csv, occ) in MIXTURE_FIXTURES {
        LEG_PASSES_APPLIED.with(|c| c.set(0));
        let (on, legs) = mixture_fit(model, csv, occ, true);
        let passes = LEG_PASSES_APPLIED.with(|c| c.get());
        let (off, none) = mixture_fit(model, csv, occ, false);
        assert!(none.is_empty(), "the switch turns the leg off: {none:?}");
        assert_eq!(legs.len(), 1, "{csv}: one leg, no pass: {legs:?}");
        assert_eq!(passes, 0, "{csv}: a mixture fit reaches no LegStart pass");
        let first = legs[0].first.expect("the leg's first evaluation is feasible");
        assert!(
            (first - off.ofv).abs() < 2e-6,
            "{csv}: the leg starts at the incumbent, first {first} vs {}",
            off.ofv
        );
        assert!(legs[0].gain.is_finite() && legs[0].gain < UNPROFILED_VERIFY_GAIN, "{legs:?}");
        assert!(on.converged && off.converged, "{csv}");
        assert!(on.ofv.is_finite() && off.ofv.is_finite());
        eprintln!(
            "#2745 {csv}: leg gain {:.3e}, first-vs-off {:.3e}, on-vs-off {:.3e}, ofv {:.9} evals {} vs {}",
            legs[0].gain,
            first - off.ofv,
            on.ofv - off.ofv,
            on.ofv,
            on.n_iterations,
            off.n_iterations
        );
        assert!((on.ofv - off.ofv).abs() < 1e-6, "{csv}: {} vs {}", on.ofv, off.ofv);
    }
}

/// #2745 review round 1 #1/#2: a mixture's leg solves every class at the leg tolerance. The
/// mixture branch of the objective was handed the fit's options, not the leg's, so the leg was
/// a restart at the fit's own `inner_tol` — the configuration that gains exactly 0 from a stuck
/// stop (#2462) — and every other `a_mixture_*` test stayed green. Read where the tolerance is
/// consumed (`mixture_ofv_impl`), not where it is chosen. With the leg off, or with the
/// mixture calls handed `options` again, no evaluation runs at `UNPROFILED_VERIFY_INNER_TOL`.
#[test]
fn a_mixture_leg_solves_its_classes_at_the_leg_tolerance() {
    use crate::estimation::mixture::MIXTURE_OFV_INNER_TOLS;
    let fit_tol = FitOptions::default().inner_tol;
    assert!(
        fit_tol > UNPROFILED_VERIFY_INNER_TOL,
        "the two tolerances must differ for this test to tell them apart"
    );
    for &(model, csv, occ) in MIXTURE_FIXTURES {
        let tols_of = |on: bool| {
            MIXTURE_OFV_INNER_TOLS.with(|t| t.borrow_mut().clear());
            let (_, legs) = mixture_fit(model, csv, occ, on);
            (MIXTURE_OFV_INNER_TOLS.with(|t| t.borrow_mut().split_off(0)), legs.len())
        };
        let (on, n_legs) = tols_of(true);
        let (off, _) = tols_of(false);
        let at = |tols: &[f64], tol: f64| tols.iter().filter(|t| **t == tol).count();
        assert_eq!(n_legs, 1, "{csv}");
        assert!(
            at(&on, UNPROFILED_VERIFY_INNER_TOL) > 0,
            "{csv}: the leg's evaluations run at the leg tolerance: {on:?}"
        );
        assert!(at(&on, fit_tol) > 0, "{csv}: the fit before the leg runs at its own: {on:?}");
        assert_eq!(
            at(&on, UNPROFILED_VERIFY_INNER_TOL) + at(&on, fit_tol),
            on.len(),
            "{csv}: no third tolerance: {on:?}"
        );
        assert!(
            !off.is_empty() && at(&off, fit_tol) == off.len(),
            "{csv}: with the leg off every evaluation is at the fit's tolerance: {off:?}"
        );
    }
}

/// #2745: the other side of the pass gate at fit level. The same data fitted as one population
/// (no `[mixture]`) reaches the `LegStart` passes, so the zero counted for the mixture fits above
/// is the `mixture` flag's doing and not a stop that never settles. Without this, replacing
/// `init_params.mixture.is_some()` at the `PassState` call site by `false` left every test green.
#[test]
fn the_single_population_twin_of_a_mixture_fixture_reaches_the_leg_passes() {
    const TWIN: &str = r"
[parameters]
  theta TVCL(1.8, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  omega ETA_CL ~ 0.09 FIX
  sigma EPS ~ 0.04 FIX

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(EPS)
";
    LEG_PASSES_APPLIED.with(|c| c.set(0));
    let (fit, legs) = mixture_fit(TWIN, "tests/nonmem/mixture_iv.csv", None, true);
    let passes = LEG_PASSES_APPLIED.with(|c| c.get());
    assert!(fit.ofv.is_finite(), "ofv {}", fit.ofv);
    assert!(passes > 0, "a single population takes passes: {legs:?}");
}

/// #2745, the straddle: a mixture stop the leg does not settle is not reported converged,
/// while the same fit with the leg off, or with a leg that settles, is. `NEVER_SETTLE` makes
/// the leg's verdict the only difference.
#[test]
fn a_mixture_stop_its_leg_does_not_settle_is_not_converged() {
    let (model, csv, occ) = MIXTURE_FIXTURES[0];
    let (settled, _) = mixture_fit(model, csv, occ, true);
    let (off, _) = mixture_fit(model, csv, occ, false);
    UNPROFILED_VERIFY_NEVER_SETTLE.with(|c| c.set(true));
    let (stuck, legs) = mixture_fit(model, csv, occ, true);
    UNPROFILED_VERIFY_NEVER_SETTLE.with(|c| c.set(false));
    assert!(settled.converged && off.converged);
    assert!(legs.len() > 1, "legs run to the cap: {}", legs.len());
    assert!(!stuck.converged, "an unsettled leg must not report converged");
}

/// #2837 review round 1 #5, at fit level: a mixture leg that follows one the fit did not keep
/// starts from the kept incumbent's per-class modes, not the dropped leg's. The legs are
/// forced to the cap and every leg after the first is dropped
/// (`UNPROFILED_VERIFY_DROP_LATER_LEGS`), because whether a leg is kept otherwise turns on
/// the last digit of the objective: unforced, `mixture_iv` drops legs 1 to 3 on macOS arm64
/// and only leg 3 on Linux aarch64. Leg 1 starts from the kept leg's modes, so every later
/// leg must too.
#[test]
fn a_mixture_leg_after_a_dropped_one_starts_from_the_kept_class_modes() {
    for &(model, csv, occ) in MIXTURE_FIXTURES {
        MIXTURE_LEG_START_MODES.with(|m| m.borrow_mut().clear());
        UNPROFILED_VERIFY_NEVER_SETTLE.with(|c| c.set(true));
        UNPROFILED_VERIFY_DROP_LATER_LEGS.with(|c| c.set(true));
        let (_, legs) = mixture_fit(model, csv, occ, true);
        UNPROFILED_VERIFY_DROP_LATER_LEGS.with(|c| c.set(false));
        UNPROFILED_VERIFY_NEVER_SETTLE.with(|c| c.set(false));
        let starts = MIXTURE_LEG_START_MODES.with(|m| m.borrow_mut().split_off(0));
        assert_eq!(starts.len(), legs.len(), "{csv}: one start per leg");
        assert!(starts.len() > 2, "{csv}: a dropped leg is followed: {legs:?}");
        assert!(starts.iter().all(|s| !s.is_empty()), "{csv}: per-class modes");
        for i in 2..starts.len() {
            assert!(
                starts[i] == starts[1],
                "{csv}: leg {i} follows a dropped leg and must start from the kept modes"
            );
        }
    }
}

/// #2745: a mixture takes its legs but neither leg pass (the cold-modes restart, the Newton
/// step); a single population takes both passes.
#[test]
fn a_mixture_takes_no_leg_pass() {
    for (mixture, want) in
        [(false, vec![LegStart::ColdModes, LegStart::NewtonStep]), (true, vec![])]
    {
        let (probe, latched) =
            (std::cell::Cell::new(false), std::sync::atomic::AtomicBool::new(false));
        let kept = std::cell::Cell::new(None);
        let ran = std::cell::RefCell::new(Vec::new());
        drive_leg_passes(
            PolishEnd::Settled,
            |v| *v,
            || false,
            PassState {
                basin_probe_fired: &probe,
                stagnation_latched: &latched,
                kept_best: &kept,
                mixture,
            },
            || true,
            |start, v| {
                ran.borrow_mut().push(start);
                *v
            },
        );
        assert_eq!(*ran.borrow(), want, "mixture = {mixture}");
    }
}

// ── predicted line-search probes in the built-in BFGS loop (#3638) ───────

/// `optimize_bfgs` on a fixture to convergence, with the probes' predicted starts on or off:
/// the result and `(probes, predicted probes, reused accepted probes)`.
fn bfgs_probe_run(
    model: &CompiledModel, pop: &Population, opts: &FitOptions, predict: bool,
) -> (OuterResult, (usize, usize, usize)) {
    let opts = FitOptions { outer_maxiter: 60, ..opts.clone() };
    let _off = (!predict).then(ProbePredictOff::new);
    BFGS_PROBE_STATS.with(|c| c.set((0, 0, 0)));
    let declines = OuterFdDeclineLog::new(pop.subjects.len());
    let result = optimize_bfgs(model, pop, &model.default_params, &opts, &declines, None);
    (result, BFGS_PROBE_STATS.with(|c| c.get()))
}

/// Where the warm-start predictor serves, the probes start from a prediction and the
/// gradient pass reuses the accepted probe's modes; the `Optimizer::Bfgs` fit lands where the
/// old path does. (`bfgs_gradient_pass_starts_at_the_accepted_probes_modes` covers L-BFGS.)
#[test]
fn bfgs_line_search_predicts_probes_and_reuses_the_accepted_one() {
    for (src, data, label) in [
        (include_str!("../../examples/warfarin.ferx"), "data/warfarin.csv", "closed form"),
        (include_str!("../../examples/warfarin_ode.ferx"), "data/warfarin.csv", "ode"),
        (include_str!("../../examples/warfarin_iov.ferx"), "data/warfarin_iov.csv", "IOV"),
    ] {
        let (model, pop, opts) = load_iov_fixture(src, data, 12);
        let opts = FitOptions { method: EstimationMethod::FoceI, interaction: true, ..opts };
        assert_eq!(model.n_kappa > 0, label == "IOV", "{label}: fixture precondition");
        let (old, old_stats) = bfgs_probe_run(&model, &pop, &opts, false);
        let (new, (probes, predicted, reused)) = bfgs_probe_run(&model, &pop, &opts, true);
        assert_eq!(old_stats.1 + old_stats.2, 0, "{label}: the switch off predicts nothing");
        assert!(old.converged && new.converged, "{label}: {:?} {:?}", old.warnings, new.warnings);
        // A converging last iteration stops before its line search, so it runs no probe; and
        // a probe has no prediction while the incumbent has no mode response.
        assert!(probes + 1 >= new.n_iterations, "{label}: a probe per accepted step at least");
        assert!(predicted > 0 && predicted <= probes, "{label}: predicted {predicted} of {probes}");
        assert!(reused > 0 && reused <= new.n_iterations, "{label}: reused {reused}");
        assert!(
            (old.ofv - new.ofv).abs() < 1e-5 * (1.0 + old.ofv.abs()),
            "{label}: OFV {} vs {}",
            old.ofv,
            new.ofv
        );
        for (a, b) in old.params.theta.iter().zip(&new.params.theta) {
            assert!((a - b).abs() < 1e-3 * (1.0 + a.abs()), "{label}: theta {a} vs {b}");
        }
    }
}

/// The mechanism behind the reuse counter: after an accepted predicted probe, the gradient
/// pass at that step starts at the probe's own returned modes, bit for bit, for every subject,
/// once per reuse, under both `Optimizer::Bfgs` and `Optimizer::Lbfgs`. A gradient pass started
/// from a fresh prediction or from the incumbent's modes fails it. Under IOV the modes are the
/// joint `[η̂, κ̂]`.
#[test]
fn bfgs_gradient_pass_starts_at_the_accepted_probes_modes() {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use std::collections::BTreeSet;
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let bsv = (include_str!("../../examples/warfarin.ferx"), "data/warfarin.csv");
    let iov = (include_str!("../../examples/warfarin_iov.ferx"), "data/warfarin_iov.csv");
    for (optimizer, (src, data)) in
        [(Optimizer::Bfgs, bsv), (Optimizer::Lbfgs, bsv), (Optimizer::Bfgs, iov)]
    {
        let (model, pop, opts) = load_iov_fixture(src, data, 8);
        let opts = FitOptions {
            optimizer,
            method: EstimationMethod::FoceI,
            interaction: true,
            outer_maxiter: 6,
            ..opts.clone()
        };
        let ((_, (_, predicted, reused)), rec) = on_one_thread(|| {
            record_inner_solves(|| {
                BFGS_PROBE_STATS.with(|c| c.set((0, 0, 0)));
                let declines = OuterFdDeclineLog::new(pop.subjects.len());
                let r = optimize_bfgs(&model, &pop, &model.default_params, &opts, &declines, None);
                (r, BFGS_PROBE_STATS.with(|c| c.get()))
            })
        });
        assert!(
            predicted > 0 && reused > 0,
            "{optimizer:?}: predicted {predicted}, reused {reused}"
        );
        let probe_passes: BTreeSet<usize> = rec.predictions.iter().map(|p| p.pass).collect();
        let pass = |k: usize| -> Vec<_> { rec.passes.iter().filter(|p| p.pass == k).collect() };
        let mut started_at_probe = 0;
        for &p in &probe_passes {
            let q = p + 1;
            if probe_passes.contains(&q) {
                continue; // the probe was rejected: the next pass is the next probe
            }
            let (probe, next) = (pass(p), pass(q));
            if next.len() != pop.subjects.len() {
                continue;
            }
            assert_eq!(probe.len(), pop.subjects.len(), "{optimizer:?}: probe pass {p}");
            if probe.iter().zip(&next).all(|(a, b)| {
                let mode = [a.eta.as_slice(), a.kappas.concat().as_slice()].concat();
                b.init.as_deref().map(bits) == Some(bits(&mode))
            }) {
                started_at_probe += 1;
            }
        }
        assert_eq!(
            started_at_probe, reused,
            "{optimizer:?}: gradient passes started at the accepted probe's modes"
        );
    }
}

/// Outside the predictor's scope (AGQ with more than one node) the probes start from the
/// previous mode and nothing is reused: the same fit bit for bit with the switch on or off.
#[test]
fn bfgs_line_search_is_unchanged_where_the_predictor_does_not_serve() {
    let src = include_str!("../../examples/warfarin.ferx");
    let (model, pop, opts) = load_iov_fixture(src, "data/warfarin.csv", 6);
    let opts = FitOptions { outer_maxiter: 8, method: EstimationMethod::Laplace, n_agq: 3, ..opts };
    assert_eq!(opts.agq_nodes(), Some(3), "fixture precondition");
    let (off, off_stats) = bfgs_probe_run(&model, &pop, &opts, false);
    let (on, on_stats) = bfgs_probe_run(&model, &pop, &opts, true);
    assert!(on_stats.0 > 0, "probes ran");
    assert_eq!((on_stats.1, on_stats.2), (0, 0), "no prediction, no reuse");
    assert_eq!(on_stats, off_stats);
    assert_eq!(on.ofv.to_bits(), off.ofv.to_bits());
}

/// The NLopt path never reaches the BFGS loop's probes: its counters stay untouched.
#[test]
fn nlopt_does_not_touch_the_bfgs_probe_counters() {
    let (model, pop, opts) =
        load_iov_fixture(include_str!("../../examples/warfarin.ferx"), "data/warfarin.csv", 6);
    let opts = FitOptions { optimizer: Optimizer::NloptLbfgs, outer_maxiter: 5, ..opts };
    BFGS_PROBE_STATS.with(|c| c.set((7, 7, 7)));
    let off = {
        let _off = ProbePredictOff::new();
        optimize_population(&model, &pop, &model.default_params, &opts)
    };
    let on = optimize_population(&model, &pop, &model.default_params, &opts);
    assert_eq!(BFGS_PROBE_STATS.with(|c| c.get()), (7, 7, 7));
    assert_eq!(on.ofv.to_bits(), off.ofv.to_bits());
}

/// The accepted probe's own EBEs come back with its step, and a rejected probe's do not.
#[test]
fn line_search_returns_the_accepted_probes_solved_modes() {
    let bounds = PackedBounds { lower: vec![-10.0], upper: vec![10.0] };
    // f(x) = x², from x = 1 along d = -4: α = 1 lands at -3 and α = 0.5 at -1 (both rejected),
    // α = 0.25 at 0 (accepted).
    let mut seen = Vec::new();
    let (alpha, solved) = backtracking_line_search_probing(
        &[1.0],
        &[-4.0],
        &[2.0],
        1.0,
        &bounds,
        &mut |x: &[f64]| {
            seen.push(x[0]);
            (x[0] * x[0], Some(vec![DVector::from_element(1, x[0])]))
        },
    );
    assert_eq!(alpha, 0.25);
    assert_eq!(seen, vec![-3.0, -1.0, 0.0]);
    assert_eq!(solved.expect("kept")[0][0], 0.0);
    // No descent: no probe runs.
    let (alpha, solved) =
        backtracking_line_search_probing(&[1.0], &[4.0], &[2.0], 1.0, &bounds, &mut |_| {
            panic!("no probe at a non-descent direction")
        });
    assert_eq!((alpha, solved.is_none()), (0.0, true));
}

/// With several κ per occasion a segment has fewer inputs than its subject has random effects,
/// and its steps run along the inputs' own directions (`ode_loop::Basis`): the FOCEI packed
/// gradient of such a subject against the reconverged differences. A nonlinear elimination, a lag time and a switch time a κ moves, an infusion, a
/// steady-state dose, and a dose into what the occasion before left. The stiff steppers' bodies
/// are `a_segment_along_its_own_directions_is_the_one_along_the_etas`'s.
///
/// Measured worst `|a − fd| / (1 + |fd|)` at `ode_reltol = 1e-10`: 3.2e-6 (`rk45`), 3.7e-6
/// (`rodas5p`, 100 s of differences, so not run here).
///
/// Mutations, each red here: `run_loop_rev` without `Jᵀȳ_η`, without `gather`, or without the
/// curvature's `expand`; `run_loop` without `expand`.
#[test]
fn a_kappa_rich_ode_subjects_gradient_matches_the_reconverged_differences() {
    use crate::estimation::parameterization::{pack_with_bounds, PackedStart};
    const MODEL: &str = r#"
[parameters]
  theta TVVM(8.0, 0.1, 100.0)
  theta TVKM(3.0, 0.1, 50.0)
  theta TVV(20.0, 1.0, 200.0)
  theta TVKA(1.1, 0.05, 10.0)
  theta TVLAG(0.4, 0.01, 2.0)
  theta TVSW(3.2, 0.5, 6.0)
  omega ETA_VM ~ 0.09
  omega ETA_V ~ 0.05
  kappa K_VM ~ 0.04
  kappa K_KM ~ 0.03
  kappa K_V ~ 0.02
  kappa K_KA ~ 0.05
  kappa K_LAG ~ 0.02
  kappa K_SW ~ 0.01
  sigma PROP ~ 0.02
[individual_parameters]
  VM = TVVM * exp(ETA_VM + K_VM)
  KM = TVKM * exp(K_KM)
  V = TVV * exp(ETA_V + K_V)
  KA = TVKA * exp(K_KA)
  LAGTIME = TVLAG * exp(K_LAG)
  SW = TVSW * exp(K_SW)
[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  IND = if (TAD > SW) 1.4 else 1.0
  d/dt(depot) = -KA * depot
  d/dt(central) = KA * depot - IND * VM * (central / V) / (KM + central / V)
[scaling]
  obs_scale = V
[error_model]
  DV ~ proportional(PROP)
[fit_options]
  method = focei
  iov_column = OCC
  ode_method = rk45
  ode_reltol = 1e-10
  ode_abstol = 1e-12
"#;
    // A steady-state oral dose; an infusion into the central state; an oral dose on top.
    const DATA: &str = "\
ID,TIME,DV,EVID,AMT,CMT,RATE,II,SS,OCC
1,0,.,1,60,1,0,12,1,1
1,1,3.1,0,.,2,.,.,.,1
1,5,2.0,0,.,2,.,.,.,1
1,12,.,1,50,2,25,.,.,2
1,13.5,3.4,0,.,2,.,.,.,2
1,18,1.2,0,.,2,.,.,.,2
1,24,.,1,80,1,0,.,.,3
1,26,3.3,0,.,2,.,.,.,3
1,30,1.9,0,.,2,.,.,.,3
";
    let file = std::env::temp_dir().join(format!("ferx_kappa_rich_{}.csv", std::process::id()));
    std::fs::write(&file, DATA).expect("writes");
    let model = crate::parser::model_parser::parse_model_string(MODEL).expect("parses");
    let pop = crate::read_nonmem_csv(&file, None, Some("OCC")).expect("reads");
    let _ = std::fs::remove_file(&file);
    assert!(crate::sens::provider::analytic_outer_gradient_available(&model));
    let (p, s) = (&model.default_params, &pop.subjects[0]);
    let PackedStart { packed: x, bounds, .. } = pack_with_bounds(p);
    use crate::parser::model_parser::rhs_regcode::kernel_jit::OWN_SEGMENTS;
    OWN_SEGMENTS.with(|c| c.set(0));
    let (g, stacked, stage) = nested_packed_gradient(&model, s, true, 1e-8);
    assert!(OWN_SEGMENTS.with(std::cell::Cell::get) > 0, "no segment ran along its own inputs");
    assert_eq!(stacked.len(), 2 + 3 * 6);
    let warm = DVector::zeros(stacked.len());
    let fd = subject_reconverged_fd_gradient(&x, p, &model, s, &warm, &bounds, &stage);
    assert_eq!(g.len(), fd.len());
    for (i, (a, f)) in g.iter().zip(&fd).enumerate() {
        assert!(a.is_finite() && f.is_finite(), "x{i}: {a} vs {f}");
        let e = (a - f).abs() / (1.0 + f.abs());
        assert!(e < 2e-5, "x{i} ({}): {a} vs {f}, {e:.1e}", nested_packed_block(p, i));
    }
}
