//! `parameter_correlation` of a `block_omega` fit against NONMEM's `.cor` (#3605).
//!
//! The stored covariance matrix is on the packed (Cholesky) scale, and a block ω element
//! mixes several Cholesky entries, so the correlation of the stored matrix is not the ω
//! correlation NONMEM reports. `parameter_correlation` reads the natural-scale matrix.
//!
//! ## NONMEM reference
//!
//! NONMEM 7.6.0 on `data/warfarin.csv`, FOCE-I, `$OMEGA BLOCK(2)` on CL, V and a diagonal
//! KA variance, proportional error `Y = IPRED·(1 + θ₄·ε)` with `$SIGMA 1 FIX`.
//! `nonmem_anchor/wf_block_est.ctl` estimates the MLE (MINIMIZATION SUCCESSFUL, OFV
//! −286.136338753); `wf_block_cov_r12.ctl` evaluates it at six significant figures with
//! `MAXEVAL=0` and `$COV MATRIX=R SIGL=12 PRINT=E` (OFV −286.136338748). The reference is
//! `nonmem_anchor/results/wf_block_cov_r12.cor`. ferx evaluates the same point with
//! `outer_maxiter = 0` and its analytic R, so it is not gated: it evaluates once.
//!
//! The per-pair bands and the gaps they come from are at `CLASSES`. Every pair with an Ω
//! coordinate is within 1.15e-5. The θ/σ pairs carry NONMEM's finite-difference noise,
//! worst on TVKA, the same gap `warfarin_covariance_nonmem.rs` records for SE(TVKA).

use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::{fit, parameter_correlation, read_nonmem_csv, EstimationMethod, FitOptions};
use nalgebra::DMatrix;
use std::path::Path;

const MODEL_SRC: &str = r"
[parameters]
  theta TVCL(0.132696, 0.001, 10.0)
  theta TVV(7.73771, 0.1, 500.0)
  theta TVKA(0.810794, 0.01, 50.0)
  block_omega (ETA_CL, ETA_V) = [0.0285928, 0.00190131, 0.00959341]
  omega ETA_KA ~ 0.335851
  sigma PROP_ERR ~ 0.0105650 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)
";

/// ferx's packed coordinates (θ, the 3×3 Ω lower triangle column-major, σ) and the NONMEM
/// `.cor` label each maps to. `None`: a structural zero of the block-plus-diagonal Ω, held.
const COORDS: [Option<&str>; 10] = [
    Some("THETA1"),
    Some("THETA2"),
    Some("THETA3"),
    Some("OMEGA(1,1)"),
    Some("OMEGA(2,1)"),
    None, // ω31
    Some("OMEGA(2,2)"),
    None, // ω32
    Some("OMEGA(3,3)"),
    Some("THETA4"),
];

/// NONMEM's `.cor` table: labels and the matrix (diagonal = SE, as NONMEM writes it).
fn read_cor(path: &str) -> (Vec<String>, DMatrix<f64>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut lines = text.lines().skip_while(|l| !l.trim_start().starts_with("NAME"));
    let labels: Vec<String> =
        lines.next().expect("header").split_whitespace().skip(1).map(String::from).collect();
    let n = labels.len();
    let mut m = DMatrix::zeros(n, n);
    for (i, line) in lines.take(n).enumerate() {
        let mut cols = line.split_whitespace();
        assert_eq!(cols.next(), Some(labels[i].as_str()), "{path}: row {i}");
        for (j, v) in cols.enumerate() {
            m[(i, j)] = v.parse::<f64>().unwrap_or_else(|e| panic!("{path} ({i},{j}): {e}"));
        }
    }
    (labels, m)
}

/// The bound for one pair (`CLASSES`, chosen by `class`): any pair with an Ω coordinate
/// (packed 3..=8, what the block transform moves), then the θ/σ pairs with TVKA, then the
/// other θ/σ pairs. The last two carry NONMEM's finite-difference noise in its `SIGL=12` R
/// on the fixed effects (TVKA worst). Measured worst gap → band (~2× headroom), macOS arm64
/// and Linux aarch64 alike:
///
/// | class          | worst gap | pair              | band   |
/// |----------------|-----------|-------------------|--------|
/// | with an Ω      | 1.15e-5   | ω21 ~ ω22         | 2.5e-5 |
/// | θ/σ with TVKA  | 2.42e-3   | TVKA ~ PROP_ERR   | 5e-3   |
/// | other θ/σ      | 2.61e-4   | TVCL ~ PROP_ERR   | 5e-4   |
const CLASSES: [(&str, f64); 3] =
    [("with an Ω", 2.5e-5), ("θ/σ with TVKA", 5e-3), ("other θ/σ", 5e-4)];

/// The index into `CLASSES` of the pair `(a, b)`.
fn class(a: usize, b: usize) -> usize {
    let omega = |k: usize| (3..=8).contains(&k);
    if omega(a) || omega(b) {
        0
    } else if a == 2 || b == 2 {
        1
    } else {
        2
    }
}

#[test]
fn block_omega_parameter_correlation_matches_nonmem_cor() {
    let model = parse_model_string(MODEL_SRC).expect("model parses");
    let pop = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None).expect("data loads");
    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceI;
    opts.interaction = true;
    opts.outer_maxiter = 0;
    opts.run_covariance_step = true;
    opts.verbose = false;
    let r = fit(&model, &pop, &model.default_params, &opts).expect("fit runs");
    eprintln!("ferx OFV {:.9} (NONMEM −286.136338748)", r.ofv);
    assert!((r.ofv - -286.136338748).abs() < 1e-5, "OFV {}", r.ofv);

    // Engine: the exact adjoint plans and the analytic R, no FD fallback.
    let fd: Vec<&String> = r
        .warnings
        .iter()
        .filter(|w| {
            w.starts_with("W_PLAN_FD_FALLBACK")
                || w.contains("could not be given the exact analytic outer gradient")
        })
        .collect();
    assert!(fd.is_empty(), "{fd:?}");
    eprintln!("routes: inner {}, outer {}", r.gradient_method_inner, r.gradient_method_outer);
    assert_eq!(r.omega_is_diagonal, Some(false), "fixture: block layout recorded");

    let corr = parameter_correlation(&r).expect("a natural-scale correlation");
    let packed = r.covariance_matrix.clone().expect("a covariance matrix");
    assert_eq!(corr.nrows(), COORDS.len(), "packed layout: 3 θ + 6 Ω + 1 σ");
    let (labels, nm) = read_cor("nonmem_anchor/results/wf_block_cov_r12.cor");
    let idx = |name: &str| labels.iter().position(|l| l == name).expect(name);

    // The structural zeros ω31, ω32 are held: NaN rows.
    for (i, c) in COORDS.iter().enumerate() {
        if c.is_none() {
            assert!((0..10).all(|k| corr[(i, k)].is_nan()), "held row {i}: {corr}");
        }
    }

    let mut worst = [0.0f64; 3];
    for a in 0..10 {
        for b in (a + 1)..10 {
            let (Some(na), Some(nb)) = (COORDS[a], COORDS[b]) else { continue };
            let want = nm[(idx(na), idx(nb))];
            let got = corr[(a, b)];
            let gap = (got - want).abs();
            assert!(gap.is_finite(), "{na}~{nb}: ferx {got} NONMEM {want}");
            eprintln!("{na:>10} ~ {nb:<10} ferx {got:+.6} NONMEM {want:+.6} gap {gap:.2e}");
            let k = class(a, b);
            let band = CLASSES[k].1;
            worst[k] = worst[k].max(gap);
            assert!(gap < band, "{na}~{nb}: gap {gap:.3e} ≥ {band:.1e}");
        }
    }
    for ((name, band), w) in CLASSES.iter().zip(worst) {
        eprintln!("worst gap, {name}: {w:.3e} (band {band:.1e})");
    }

    // The packed reading (what `cov2cor(covariance_matrix)` gives) misses r(ω11, ω21) by
    // far more than the band: a `parameter_correlation` that read the stored matrix dies.
    let packed_r = packed[(3, 4)] / (packed[(3, 3)].sqrt() * packed[(4, 4)].sqrt());
    let want = nm[(idx("OMEGA(1,1)"), idx("OMEGA(2,1)"))];
    eprintln!("packed r(ω11, ω21) = {packed_r:.6} vs NONMEM {want:.6}");
    assert!((packed_r - want).abs() > 0.07, "the packed/natural straddle");
}
