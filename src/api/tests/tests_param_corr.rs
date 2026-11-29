use super::compute_param_corr;
use crate::types::EtaParamType::{Additive, Custom, LogNormal, Logit, LogitProbability};
use crate::types::{EtaParamType, RandomEffectSign};
use nalgebra::DMatrix;

fn names(ns: &[&str]) -> Vec<String> {
    ns.iter().map(|s| s.to_string()).collect()
}

/// `(corr[(1,0)], warnings)` for a two-ETA block `[w11, w12, w22]` named
/// `ETA_CL`, `ETA_V` with these types, both entering with `+η`.
fn pair(w: [f64; 3], types: [Option<EtaParamType>; 2]) -> (f64, Vec<String>) {
    pair_signed(w, types, [Some(1), Some(1)])
}

/// [`pair`] with each ETA's η sign (#3262), both factors positive.
fn pair_signed(
    w: [f64; 3], types: [Option<EtaParamType>; 2], signs: [Option<i8>; 2],
) -> (f64, Vec<String>) {
    let sign = |eta| Some(RandomEffectSign { eta, factor: Some(1) });
    pair_full(w, types, [sign(signs[0]), sign(signs[1])])
}

/// [`pair`] with each ETA's full signs (η and factor).
fn pair_full(
    w: [f64; 3], types: [Option<EtaParamType>; 2], signs: [Option<RandomEffectSign>; 2],
) -> (f64, Vec<String>) {
    let omega = DMatrix::from_row_slice(2, 2, &[w[0], w[1], w[1], w[2]]);
    let mut warnings = Vec::new();
    let corr = compute_param_corr(
        &omega,
        &types,
        &signs,
        &names(&["ETA_CL", "ETA_V"]),
        "test",
        &mut warnings,
    )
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

/// NONMEM 7.6.0 `$SIM` anchor `nonmem_anchor/param_corr_neg_sim.ctl` (#3262),
/// as [`ln_pairs_match_nonmem_sim`] (`results/param_corr_neg_sim.summary.txt`).
/// Per row: NONMEM mean (SE of the mean), realised gap to `compute_param_corr`,
/// bound (about 4 SE):
/// - D, LN × negated LN: −0.191347 (7.6e-4), 5.2e-4, 3e-3;
/// - E, LN × negated additive: −0.303275 (9.2e-4), 1.9e-3, 3.7e-3;
/// - F, LN × LN with a negative factor (#3274 review r1 finding 4): −0.284604
///   (1.2e-3), 1.6e-3, 4.6e-3.
///
/// The unsigned values (+0.2862, +0.3051, +0.2862) are more than 3 bounds away.
/// Dies under: the η sign dropped (D, E); the factor sign dropped (F).
#[test]
fn negated_pairs_match_nonmem_sim() {
    let w = [1.0, 0.4, 1.0];
    let (ln, add) = (Some(LogNormal), Some(Additive));
    let s = |eta, factor| Some(RandomEffectSign { eta: Some(eta), factor: Some(factor) });
    let plain = s(1, 1);
    let cases = [
        ("D", [ln, ln], [plain, s(-1, 1)], -0.191347, 3e-3),
        ("E", [ln, add], [plain, s(-1, 1)], -0.303275, 3.7e-3),
        ("F", [ln, ln], [plain, s(1, -1)], -0.284604, 4.6e-3),
    ];
    for (label, types, signs, nonmem, bound) in cases {
        let (c, warnings) = pair_full(w, types, signs);
        assert!(warnings.is_empty(), "{label}: {warnings:?}");
        assert!((c - nonmem).abs() < bound, "{label}: {c} vs NONMEM {nonmem}");
        let (unsigned, _) = pair(w, types);
        assert!((nonmem - unsigned).abs() > 3.0 * bound, "{label}: must separate");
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
/// 0.16]` under these `[individual_parameters]`, with the ETA types and signs
/// read the way `fit()` reads them.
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
    let signs = crate::api::postfit::eta_signs(&m, &names);
    pair_full([0.09, 0.03, 0.16], [types[0], types[1]], [signs[0], signs[1]])
}

/// #3262: a negated ETA's parameter factor is `e^{−η}` or `−η`, whose
/// covariance with the other factor is `−ω_ij`, so each closed form reads
/// `s_i·s_j·ω_ij`. Expected values: 2-D trapezoid quadrature of the
/// parameter-scale correlation at this `geometry()` ω (801² nodes, ±10 SD;
/// `python3 ~/ferx-probes/3262/neg.py ~/ferx-probes/3256` and `neg2.py`),
/// printed to 10 digits; R5 is the exact `−ω_ij/√(ω_ii ω_jj)` = −0.25, since
/// the quadrature's own error there (1.1e-10) exceeds its rounding. Realised
/// worst gap 4.5e-11 (the 10-digit rounding); bound 1e-10.
/// Each closed form has its own row (LN × LN R1, R4, R6; LN × additive R2;
/// additive × additive R5), and the sign is applied once, before the arms.
/// Dies under: the sign dropped (every row but R3); `s_i·s_j` replaced by `−1`
/// whenever either is negated (R3); unary minus not flipping in `Sum` (R1,
/// R3); the right operand of `/` not flipping in `Product` (R4); the right
/// operand of `-` not flipping in `Sum` (R5, R6).
#[test]
fn param_corr_carries_the_eta_sign() {
    let cases = [
        ("R1", "  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(-ETA_V)", -0.2312030802),
        ("R2", "  CL = TVCL + ETA_CL\n  V = TVV * exp(-ETA_V)", -0.2400693160),
        ("R3", "  CL = TVCL * exp(-ETA_CL)\n  V = TVV * exp(-ETA_V)", 0.2382442623),
        ("R4", "  CL = TVCL * exp(ETA_CL)\n  V = TVV / exp(ETA_V)", -0.2312030802),
        ("R5", "  CL = TVCL - ETA_CL\n  V = TVV + ETA_V", -0.25),
        ("R6", "  CL = exp(TH_WT - ETA_CL)\n  V = TVV * exp(ETA_V)", -0.2312030802),
    ];
    let mut worst: f64 = 0.0;
    for (label, indiv, want) in cases {
        let (c, w) = geometry(indiv);
        assert!(w.is_empty(), "{label}: {w:?}");
        assert!(c.is_finite(), "{label}: {c}");
        worst = worst.max((c - want).abs()); // nan-ok: c asserted finite above
        assert!((c - want).abs() < 1e-10, "{label}: {c} vs quadrature {want}");
    }
    eprintln!("param_corr_carries_the_eta_sign: worst gap {worst:.1e}");
}

/// #3262 R7 and audit row 4: an ETA with no single sign has no parameter-scale
/// correlation (`+η` in one `if` arm or parameter, `−η` in another), so the
/// pair falls back to eta-level (0.25) with the sign warning. The other side
/// of the gate in the same test: the same shapes with one sign keep the
/// closed form, silently.
/// Dies under: `common_scale` taking the first leaf's sign (the inline `if`);
/// the signs of an ETA's uses not merged (two parameters); and either side
/// under a gate stuck on one branch.
#[test]
fn an_eta_with_both_signs_falls_back_to_eta_level() {
    let cl = "  CL = TVCL * exp(ETA_CL)";
    let mixed = [
        (
            "if arms",
            format!("{cl}\n  V = if (WT > 70) TVV * exp(ETA_V) else TVV * exp(-ETA_V)"),
            "ETA_V",
        ),
        (
            "two parameters",
            format!("{cl}\n  Q = TVCL * exp(-ETA_CL)\n  V = TVV * exp(ETA_V)"),
            "ETA_CL",
        ),
    ];
    for (label, indiv, eta) in mixed {
        let (c, w) = geometry(&indiv);
        assert!((c - 0.25).abs() < 1e-15, "{label}: eta-level, got {c}");
        assert_eq!(
            w,
            [format!(
                "test: ETA_V × ETA_CL: {eta} enters with both signs (+η and −η); \
                 falling back to eta-level correlation"
            )],
            "{label}"
        );
    }
    let one_sign = [
        ("if arms", format!("{cl}\n  V = if (WT > 70) TVV * exp(ETA_V) else 2 * TVV * exp(ETA_V)")),
        ("two parameters", format!("{cl}\n  Q = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)")),
    ];
    for (label, indiv) in one_sign {
        let (c, w) = geometry(&indiv);
        assert!(w.is_empty(), "{label}: {w:?}");
        assert!((c - 0.238244262257).abs() < 5e-11, "{label}: {c}");
    }
}

/// #3262 audit row 10, the input space of the fallback warning. A pair has one
/// reason, the type checked first: a non-closed-form type gives the type
/// sentence and nothing about a sign, even when a sign is mixed; two
/// closed-form types with a mixed sign give the sign sentence, naming every
/// mixed ETA, and never "not both log-normal". Known signs, either way, warn
/// nothing.
/// Dies under: the sign check placed before the type check (rows 2, 3); the
/// type sentence reused for the sign case (rows 4–6); a mixed ETA dropped from
/// the list or the verb not agreeing (row 6).
#[test]
fn param_corr_warning_names_one_reason() {
    let w = [0.09, 0.03, 0.16];
    let (ln, add) = (Some(LogNormal), Some(Additive));
    let type_text = "are not both log-normal";
    let sign_text = "with both signs";
    // (types, signs, discriminating phrase, absent phrase)
    let cases: [([Option<EtaParamType>; 2], [Option<i8>; 2], &str, &str); 9] = [
        // Review r1 finding 1: a known, opposite sign beside a non-closed type
        // is still the plain eta-level value the warning names (+0.25, not
        // −0.25). Dies under: the sign applied before the type check.
        (
            [Some(Custom), ln],
            [Some(-1), Some(1)],
            "(ETA_V is log_normal, ETA_CL is custom)",
            sign_text,
        ),
        (
            [Some(Logit), ln],
            [Some(1), Some(-1)],
            "(ETA_V is log_normal, ETA_CL is logit)",
            sign_text,
        ),
        ([ln, add], [Some(-1), Some(-1)], "", ""),
        ([Some(Custom), ln], [Some(1), None], "(ETA_V is log_normal, ETA_CL is custom)", sign_text),
        ([Some(Logit), add], [None, None], "(ETA_V is additive, ETA_CL is logit)", sign_text),
        ([ln, ln], [Some(1), None], "ETA_V × ETA_CL: ETA_V enters with both signs", type_text),
        ([add, ln], [None, Some(-1)], "ETA_V × ETA_CL: ETA_CL enters with both signs", type_text),
        (
            [add, add],
            [None, None],
            "ETA_V × ETA_CL: ETA_V and ETA_CL enter with both signs",
            type_text,
        ),
        (
            [Some(Custom), Some(Custom)],
            [Some(1), Some(1)],
            "(ETA_V is custom, ETA_CL is custom)",
            sign_text,
        ),
    ];
    for (types, signs, says, not) in cases {
        let (c, warnings) = pair_signed(w, types, signs);
        if says.is_empty() {
            assert!(warnings.is_empty(), "{types:?} {signs:?}: {warnings:?}");
            continue;
        }
        assert!((c - 0.25).abs() < 1e-15, "{types:?} {signs:?}: eta-level, got {c}");
        assert_eq!(warnings.len(), 1, "{types:?} {signs:?}: {warnings:?}");
        assert!(warnings[0].contains(says), "{types:?} {signs:?}: {warnings:?}");
        assert!(!warnings[0].contains(not), "{types:?} {signs:?}: {warnings:?}");
    }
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

/// #3274 review r1 finding 4: a log-normal `P = A·e^{±η}` with `A < 0` flips
/// the whole correlation, so the closed form is multiplied by the factor
/// signs of its log-normal members; an additive `A ± η` correlates as `±η`
/// whatever `A`. A log-normal factor with no single sign falls back to
/// eta-level with its own sentence; the type, then the η sign, are checked
/// first. Values: the closed forms of `ln_ln_pair` / `ln_add_pair_matches_quadrature`
/// (quadrature-checked there), negated.
/// Dies under: the factor not applied (rows 1, 3, 7); applied to an additive
/// member (rows 4, 5); `fa·fb` replaced by `fa` (row 2); the factor check
/// before the η-sign check (row 9); the factor sentence for an additive
/// member (row 5); one name dropped or the verb not agreeing (row 8).
#[test]
fn a_negative_factor_flips_the_log_normal_correlation() {
    let w = [0.09, 0.03, 0.16];
    let (ln, add) = (Some(LogNormal), Some(Additive));
    let s = |eta, factor| Some(RandomEffectSign { eta, factor });
    let ln_ln = 0.238244262257;
    let ln_add = 0.244396566688; // ETA_CL log-normal, ETA_V additive
    let factor_text = "not of one sign";
    // (types, signs, value, warning phrase or "")
    let cases: [([Option<EtaParamType>; 2], [Option<RandomEffectSign>; 2], f64, &str); 9] = [
        ([ln, ln], [s(Some(1), Some(-1)), s(Some(1), Some(1))], -ln_ln, ""),
        ([ln, ln], [s(Some(1), Some(-1)), s(Some(1), Some(-1))], ln_ln, ""),
        ([ln, add], [s(Some(1), Some(-1)), s(Some(1), Some(1))], -ln_add, ""),
        ([add, add], [s(Some(1), Some(-1)), s(Some(1), Some(1))], 0.25, ""),
        ([ln, add], [s(Some(1), Some(1)), s(Some(1), None)], ln_add, ""),
        // Both η and factor negated: the two flips are independent.
        ([ln, ln], [s(Some(-1), Some(-1)), s(Some(1), Some(1))], 0.231203080199, ""),
        (
            [ln, ln],
            [s(Some(1), None), s(Some(1), Some(1))],
            0.25,
            "the parameter of ETA_CL is not of one sign",
        ),
        (
            [ln, ln],
            [s(Some(1), None), s(Some(1), None)],
            0.25,
            "the parameters of ETA_V and ETA_CL are not of one sign",
        ),
        ([ln, ln], [s(None, None), s(Some(1), Some(1))], 0.25, "ETA_CL enters with both signs"),
    ];
    for (types, signs, want, says) in cases {
        let (c, warnings) = pair_full(w, types, signs);
        assert!(c.is_finite(), "{types:?} {signs:?}: {c}");
        assert!((c - want).abs() < 1e-11, "{types:?} {signs:?}: {c} vs {want}");
        if says.is_empty() {
            assert!(warnings.is_empty(), "{types:?} {signs:?}: {warnings:?}");
        } else {
            assert_eq!(warnings.len(), 1, "{types:?} {signs:?}: {warnings:?}");
            assert!(warnings[0].contains(says), "{types:?} {signs:?}: {warnings:?}");
            let other = if says.contains(factor_text) { "both signs" } else { factor_text };
            assert!(!warnings[0].contains(other), "{types:?} {signs:?}: {warnings:?}");
        }
    }
}

/// #3274 review r1 finding 4, end to end through the parser: a minus on the
/// θ, a sibling of the η path, flips the correlation; a covariate that
/// changes the parameter's sign warns.
/// Dies under: the measured factor not reaching `eta_signs`.
#[test]
fn a_negative_typical_value_flips_the_correlation() {
    let cl = "  CL = TVCL * exp(ETA_CL)";
    let (c, w) = geometry(&format!("{cl}\n  V = -TVV * exp(ETA_V)"));
    assert!(w.is_empty(), "{w:?}");
    assert!((c + 0.238244262257).abs() < 5e-11, "{c}");
    let (c, w) = geometry(&format!("{cl}\n  V = (WT - 1.5) * exp(ETA_V)"));
    assert!((c - 0.25).abs() < 1e-15, "{c}");
    assert_eq!(
        w,
        ["test: ETA_V × ETA_CL: the parameter of ETA_V is not of one sign (its factor besides \
          exp(η) is positive in some cases, negative in others); falling back to eta-level \
          correlation"]
    );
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
        &[None, None],
        &[None, None],
        &names(&["A", "B"]),
        "test",
        &mut warnings,
    );
    assert!(result.is_none());
    assert!(warnings.is_empty());
}
