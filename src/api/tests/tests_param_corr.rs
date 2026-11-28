use super::compute_param_corr;
use crate::types::EtaParamType;
use crate::types::EtaParamType::{Additive, Custom, LogNormal, Logit, LogitProbability};
use nalgebra::DMatrix;

fn names(ns: &[&str]) -> Vec<String> {
    ns.iter().map(|s| s.to_string()).collect()
}

/// `(corr[(1,0)], warnings)` for a two-ETA block `[w11, w12, w22]` named
/// `ETA_CL`, `ETA_V` with these types.
fn pair(w: [f64; 3], types: [Option<EtaParamType>; 2]) -> (f64, Vec<String>) {
    let omega = DMatrix::from_row_slice(2, 2, &[w[0], w[1], w[1], w[2]]);
    let mut warnings = Vec::new();
    let corr =
        compute_param_corr(&omega, &types, &names(&["ETA_CL", "ETA_V"]), "test", &mut warnings)
            .expect("a block returns Some");
    assert_eq!(corr[(0, 1)], corr[(1, 0)], "symmetric");
    assert_eq!((corr[(0, 0)], corr[(1, 1)]), (1.0, 1.0), "unit diagonal");
    (corr[(1, 0)], warnings)
}

/// Log-normal pair: the bivariate log-normal formula, against the 2-D
/// trapezoid quadrature of `corr(A·e^{η_i}, B·e^{η_j})` (as in
/// `ln_add_pair_matches_quadrature`). Realised gap 2e-12; bound 5e-11.
#[test]
fn ln_ln_pair() {
    let (c, w) = pair([0.09, 0.03, 0.16], [Some(LogNormal), Some(LogNormal)]);
    assert!(w.is_empty(), "{w:?}");
    assert!((c - 0.238244262257).abs() < 5e-11, "{c} vs quadrature 0.238244262257");
}

/// Additive pair: eta-level, no warning.
#[test]
fn add_add_pair() {
    let (c, w) = pair([4.0, 1.0, 4.0], [Some(Additive), Some(Additive)]);
    assert!(w.is_empty(), "{w:?}");
    assert_eq!(c, 0.25);
}

/// Log-normal × additive: `ω_ij / √(ω_jj (e^{ω_ii} − 1))` with the
/// log-normal index in the exponent, against a 2-D trapezoid quadrature of
/// `corr(A·e^{η_i}, B + η_j)` (801² nodes, ±10 SD; `python3
/// ~/ferx-probes/3256/oracle.py`). Realised gap to the closed form ≤ 6e-12;
/// bound 5e-11 (8× headroom).
/// Dies under: eta-level for this pair (0.25, 0.4); the exponent on the
/// additive index (0.2401 for 0.2444); the orientation arms swapped.
#[test]
fn ln_add_pair_matches_quadrature() {
    let cases = [
        ([0.09, 0.03, 0.16], [Some(LogNormal), Some(Additive)], 0.244396566688),
        ([0.09, 0.03, 0.16], [Some(Additive), Some(LogNormal)], 0.240069315992),
        ([1.0, 0.4, 1.0], [Some(LogNormal), Some(Additive)], 0.305149591346),
    ];
    for (w, types, quad) in cases {
        let (c, warnings) = pair(w, types);
        assert!(warnings.is_empty(), "{types:?}: {warnings:?}");
        let eta = w[1] / (w[0] * w[2]).sqrt();
        assert!((c - quad).abs() < 5e-11, "{types:?}: {c} vs quadrature {quad}");
        assert!((c - eta).abs() > 4e-3, "{types:?}: must differ from eta-level {eta}");
    }
}

/// NONMEM 7.6.0 `$SIM` anchor `nonmem_anchor/param_corr_sim.ctl`: the
/// empirical Pearson correlation of the simulated parameters, mean of 20
/// subproblems of 100 000 subjects (`results/param_corr_sim.summary.txt`).
/// Per row: NONMEM mean (SE of the mean), realised gap to
/// `compute_param_corr`, bound (about 4 SE):
/// - LN × Add at `[[1, 0.4], [0.4, 1]]`: 0.303720 (8.9e-4), 1.4e-3, 4e-3;
/// - LN × LN at the same ω: 0.284278 (2.3e-3), 2.0e-3, 1e-2;
/// - LN × Add at `[[0.5, 0.3], [0.3, 1.5]]`: 0.303593 (6.0e-4), 5.3e-4,
///   2.5e-3. The swapped orientation (0.2274) and eta-level (0.3464) are 71 SE
///   or more away, so this row pins the orientation.
///
/// Each row also asserts the fixture separates the formula from eta-level
/// (and, for LN × Add, from the swapped orientation) by more than its bound.
/// Dies under: eta-level for any pair; the exponent on the additive index
/// (third row).
#[test]
fn ln_pairs_match_nonmem_sim() {
    let cases = [
        ([1.0, 0.4, 1.0], [Some(LogNormal), Some(Additive)], 0.303720, 4e-3),
        ([1.0, 0.4, 1.0], [Some(LogNormal), Some(LogNormal)], 0.284278, 1e-2),
        ([0.5, 0.3, 1.5], [Some(LogNormal), Some(Additive)], 0.303593, 2.5e-3),
    ];
    for (w, types, nonmem, bound) in cases {
        let (c, warnings) = pair(w, types);
        assert!(warnings.is_empty(), "{types:?}: {warnings:?}");
        assert!((c - nonmem).abs() < bound, "{types:?}: {c} vs NONMEM {nonmem}");
        let eta = w[1] / (w[0] * w[2]).sqrt();
        assert!((nonmem - eta).abs() > 3.0 * bound, "{w:?}: must separate from eta-level");
        if types[1] == Some(Additive) && w[0] != w[2] {
            let swapped = w[1] / (w[0] * w[2].exp_m1()).sqrt();
            assert!((nonmem - swapped).abs() > 3.0 * bound, "{w:?}: must separate orientations");
        }
    }
}

/// Every pair with no closed form: eta-level, one warning naming both types
/// (`unknown` for an untyped ETA).
/// Dies under: such a pair taking a closed-form arm silently (the old
/// `!lt_i && !lt_j` arm); a type name dropped or swapped; `None` not named.
#[test]
fn non_closed_form_pairs_warn() {
    let cases = [
        ([Some(Custom), Some(Custom)], "custom", "custom"),
        ([Some(Logit), Some(Additive)], "logit", "additive"),
        ([Some(LogitProbability), Some(LogNormal)], "logit_probability", "log_normal"),
        ([Some(Custom), Some(Additive)], "custom", "additive"),
        ([None, Some(LogNormal)], "unknown", "log_normal"),
        ([None, None], "unknown", "unknown"),
    ];
    for (types, s_cl, s_v) in cases {
        let (c, w) = pair([0.09, 0.03, 0.16], types);
        assert!((c - 0.25).abs() < 1e-15, "{types:?}: eta-level, got {c}");
        assert_eq!(
            w,
            [format!(
                "test: ETA_V × ETA_CL are not both log-normal (ETA_V is {s_v}, ETA_CL is \
                 {s_cl}); falling back to eta-level correlation"
            )],
            "{types:?}"
        );
        if !types.contains(&Some(LogNormal)) {
            assert!(!w[0].contains("log_normal"), "{w:?}");
        }
    }
}

/// `(corr(V, CL), warnings)` for `block_omega (ETA_CL, ETA_V) = [0.09, 0.03,
/// 0.16]` under these `[individual_parameters]`, with the ETA types read the
/// way `fit()` reads them.
fn geometry(indiv: &str) -> (f64, Vec<String>) {
    let src = format!(
        "[parameters]\n  theta TVCL(1.0, 0.001, 100.0)\n  theta TVV(10.0, 0.1, 1000.0)\n  \
         theta TH_WT(0.75, -10.0, 10.0)\n  block_omega (ETA_CL, ETA_V) = [0.09, 0.03, 0.16]\n  \
         kappa K ~ 0.04\n  sigma EPS ~ 0.01\n\n[individual_parameters]\n{indiv}\n\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\n\
         [error_model]\n  DV ~ proportional(EPS)\n"
    );
    let m = crate::parser::model_parser::parse_model_string(&src)
        .unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
    let names = names(&["ETA_CL", "ETA_V"]);
    assert_eq!(m.eta_names, names);
    let types = crate::api::postfit::eta_types(&m, &names);
    pair([0.09, 0.03, 0.16], [types[0], types[1]])
}

/// A1 (#3256): every geometry the pre-#3256 mu-ref flag classified apart
/// from the ETA's type, found by a probe over every parsed model in the lib
/// tests and every `.ferx` file (`~/ferx-probes/3256/a1groups.txt`). Each
/// row's number moved; the old value is in the row.
/// Dies under: keying any ETA's formula on the mu-ref flag again; reading the
/// types anywhere but `eta_types`.
#[test]
fn param_corr_follows_the_eta_type_per_geometry() {
    let v = "  V = TVV * exp(ETA_V)";
    let ln_ln = 0.238244262257; // quadrature, as in `ln_add_pair_matches_quadrature`
    let ln_add = 0.244396566688;
    let cases: [(&str, String, f64, bool); 7] = [
        // Typical value not one bare θ (covariate): old 0.25 + warning.
        ("covariate", format!("  CL = TVCL * (WT / 70)^TH_WT * exp(ETA_CL)\n{v}"), ln_ln, false),
        // Log-θ form: old 0.25 + warning.
        ("log theta", format!("  CL = exp(TVCL + ETA_CL)\n{v}"), ln_ln, false),
        // Several random effects in one `exp`: old 0.25 + warning.
        ("shared exp", format!("  CL = TVCL * exp(ETA_CL + K)\n{v}"), ln_ln, false),
        // Conditional typical value: old 0.25 + warning.
        (
            "conditional",
            format!("  CL = if (WT > 70) TVCL * exp(ETA_CL) else 2 * TVCL * exp(ETA_CL)\n{v}"),
            ln_ln,
            false,
        ),
        // Both flags false, so old 0.25 silently.
        (
            "covariate x additive",
            "  CL = TVCL * (WT / 70)^TH_WT * exp(ETA_CL)\n  V = TVV + ETA_V".to_string(),
            ln_add,
            false,
        ),
        // One ETA at two scales: flag true, type custom. Old 0.238 silently.
        ("two scales", format!("  CL = TVCL * exp(ETA_CL)\n  Q = TVCL + ETA_CL\n{v}"), 0.25, true),
        // One ETA twice in a product: flag true, type custom. Old 0.238 silently.
        ("twice in a product", format!("  CL = TVCL * exp(ETA_CL) * exp(ETA_CL)\n{v}"), 0.25, true),
    ];
    for (label, indiv, want, warns) in cases {
        let (c, w) = geometry(&indiv);
        assert!((c - want).abs() < 5e-11, "{label}: {c} vs {want}");
        assert_eq!(w.len(), usize::from(warns), "{label}: {w:?}");
        if warns {
            assert!(w[0].contains("ETA_CL is custom"), "{label}: {w:?}");
        }
    }
}

/// Diagonal omega returns None (no off-diagonals to report).
#[test]
fn diagonal_returns_none() {
    let mut omega = DMatrix::zeros(2, 2);
    omega[(0, 0)] = 0.09;
    omega[(1, 1)] = 0.04;
    let mut warnings = Vec::new();
    let result =
        compute_param_corr(&omega, &[None, None], &names(&["A", "B"]), "test", &mut warnings);
    assert!(result.is_none());
    assert!(warnings.is_empty());
}
