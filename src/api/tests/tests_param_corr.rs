use crate::api::postfit::{compute_param_corr, RandomEffectSign};
use crate::types::EtaParamType;
use crate::types::EtaParamType::{Additive, Custom, LogNormal, Logit, LogitProbability};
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
    let signs = crate::api::postfit::eta_signs(&m, &names, &[]);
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
    let factor_text = "no single parameter sign";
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
            "ETA_CL has no single parameter sign",
        ),
        (
            [ln, ln],
            [s(Some(1), None), s(Some(1), None)],
            0.25,
            "ETA_V and ETA_CL have no single parameter sign",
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

/// `(corr(V, CL), warnings, factor signs by slot)` for `[individual_parameters]`
/// `indiv` under `block_omega (ETA_CL, ETA_V) = [0.09, 0.03, 0.16]`, through
/// [`crate::api::postfit::param_corrs`] at the initial θ on
/// `data/covmuref_power.csv` (60 subjects, WT 46.8–109.3, each subject's WT
/// constant; #3274 review r2).
fn on_data(indiv: &str, th_small: f64) -> (f64, Vec<String>, Vec<Option<i8>>) {
    on_population(indiv, th_small, "", |_| {})
}

/// [`on_data`] with extra `[parameters]` lines and blocks (`extra`, appended
/// to the source) and the population edited by `edit` first.
fn on_population(
    indiv: &str, th_small: f64, extra: &str, edit: impl Fn(&mut crate::types::Population),
) -> (f64, Vec<String>, Vec<Option<i8>>) {
    let src = format!(
        "[parameters]\n  theta TVCL(1.0, 0.0001, 100.0)\n  theta TVV(10.0, 0.0001, 1000.0)\n  \
         theta TH_WT({th_small}, -10.0, 10.0)\n  block_omega (ETA_CL, ETA_V) = [0.09, 0.03, 0.16]\n  \
         sigma EPS ~ 0.01\n\n[individual_parameters]\n{indiv}\n\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\n\
         [error_model]\n  DV ~ proportional(EPS)\n{extra}"
    );
    let m = crate::parser::model_parser::parse_model_string(&src)
        .unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
    let mut pop =
        crate::read_nonmem_csv(std::path::Path::new("data/covmuref_power.csv"), None, None)
            .expect("the dataset loads");
    edit(&mut pop);
    let mut warnings = Vec::new();
    let (bsv, _) = crate::api::postfit::param_corrs(&m, &m.default_params, &pop, &mut warnings);
    let c = bsv.expect("a block reports a correlation")[(1, 0)];
    let factors = crate::api::postfit::factor_signs(&m, &m.default_params.theta, &pop);
    (c, warnings, factors)
}

/// #3274 review r1 finding 4, as decided in r2: the factor sign is the sign of
/// each of the ETA's log-normal parameters' values (the walk's parameters) at the fitted θ, η = 0 and every
/// subject's covariates, so a minus anywhere in the η-free factor (a θ, a
/// literal, an intermediate, an `if` branch) flips the correlation, and a
/// covariate that changes the sign on the data warns. The r2 regressions are
/// rows "small θ" and "centred covariate": the #1724 probe points read both as
/// changing sign, on this data neither does.
/// Dies under: the factor not measured (every `-1` row); measured on every
/// assigned name, not only the parameters ("negative intermediate, positive
/// parameter"); on the consumed names only ("a variable nothing reads");
/// the log-normal test at η = 0.5 only (`-1 + ETA_V`) or at η = 0 only
/// (`-1.5 + ETA_V`); decided at the first record whatever its value, or the
/// `P ≠ 0` filter dropped (the "zero at the first record" rows); the subjects
/// not all read ("WT − 70", WT constant per subject); `agreed_sign` replaced by
/// the first record; the parameter set not the walk's (the unread derived
/// `K`, `THALF` rows, the condition-read row, P11 and P12, review r4). The
/// per-record covariates and the mixture classes have
/// their own tests below. `fit()` passes the fitted θ (`&result.params`) to
/// `param_corrs`; every end-to-end fixture here runs at the initial θ.
#[test]
fn the_factor_sign_is_measured_on_the_data() {
    let cl = "  CL = TVCL * exp(ETA_CL)";
    let (ln_ln, flipped) = (0.238244262257, -0.238244262257);
    let not_one_sign = "ETA_V has no single parameter sign";
    // (label, V lines, TH_WT init, corr, warning phrase or "", ETA_V factor)
    let cases: [(&str, &str, f64, f64, &str, Option<i8>); 28] = [
        // Review r5: a variable assigned in an `if` without an `else` that
        // nothing reads is dead code, not an unevaluated parameter, so it does
        // not stop the measurement. Dies under: the dead-code filter dropped.
        (
            "dead code in an if without else",
            "  V = TVV * exp(ETA_V)\n  if (WT > 70) {\n    DBG = -TVV * exp(ETA_V)\n  }",
            0.1,
            ln_ln,
            "",
            Some(1),
        ),
        // Review r5 finding 1: two parameters of one ETA reached through one
        // intermediate (`EV`, memoised once): both are the ETA's, `V` + and
        // the unread `Q` −. Dies under: the memo deduplicating on (type, sign)
        // and so keeping one parameter.
        (
            "two parameters through one intermediate",
            "  EV = exp(ETA_V)\n  V = TVV * EV\n  Q = -TVV * EV",
            0.1,
            0.25,
            "ETA_V has no single parameter sign",
            None,
        ),
        // `V` reads the consumed `CL`, so it is log-normal on ETA_CL too, but
        // it is ETA_V's parameter, not ETA_CL's: ETA_CL stays `+` (checked on
        // `f[0]` below). Dies under: each slot measured on every slot's
        // parameters.
        (
            "another slot's parameter reading this ETA",
            "  V = -TVV * exp(ETA_V) * CL / TVCL",
            0.1,
            flipped,
            "",
            Some(-1),
        ),
        // Review r4 finding 1: an unread derived parameter is not the ETA's
        // parameter (the walk stops at the consumed `CL`), so it is not measured.
        ("K = CL / V, unread", "  V = -TVV * exp(ETA_V)\n  K = CL / V", 0.1, flipped, "", Some(-1)),
        ("THALF, unread", "  V = -TVV * exp(ETA_V)\n  THALF = 0.693 * V / CL", 0.1, flipped, "", Some(-1)),
        // Review r4 finding 2: read only in an inline-`if` condition, `X` is a
        // parameter to the walk (a condition is no scale position).
        (
            "read only in a condition",
            "  X = -TVV * exp(ETA_V)\n  V = if (X < 0) TVV else 2 * TVV",
            0.1,
            flipped,
            "",
            Some(-1),
        ),
        // Review r4 finding 3: a consumed V read by an unread V2 is still V's
        // (P11); a reassigned variable nothing reads is a parameter (P12).
        ("consumed V read by an unread V2", "  V = -TVV * exp(ETA_V)\n  V2 = V + 1", 0.1, flipped, "", Some(-1)),
        ("a reassigned variable nothing reads", "  X = -TVV * exp(ETA_V)\n  X = X * 2\n  V = TVV", 0.1, flipped, "", Some(-1)),
        // Review r3 finding 1: `V` is 0 at every subject's first two
        // observations (TIME 0.5 and 1), where `ln|V|` has no slope; it is
        // decided at the third.
        (
            "zero at the first record",
            "  V = TVV * max(TIME - 1, 0) * exp(ETA_V)",
            0.1,
            ln_ln,
            "",
            Some(1),
        ),
        (
            "zero at the first record, negative after",
            "  V = -TVV * max(TIME - 1, 0) * exp(ETA_V)",
            0.1,
            flipped,
            "",
            Some(-1),
        ),
        // Review r3 finding 2: a variable nothing reads is a parameter, as the
        // type walk has it.
        ("a variable nothing reads", "  X = -TVV * exp(ETA_V)\n  V = TVV", 0.1, flipped, "", Some(-1)),
        // Review r3 finding 4: `d log|V|/dη` is −1 at η = 0.5 only.
        ("additive with A = −1.5", "  V = -1.5 + ETA_V", 0.1, 0.0, "", Some(1)),
        // A minus on the type's parameter, with a non-parameter intermediate.
        ("an intermediate read on", "  E = TVV * exp(ETA_V)\n  V = -E", 0.1, flipped, "", Some(-1)),
        ("plain", "  V = TVV * exp(ETA_V)", 0.1, ln_ln, "", Some(1)),
        ("a minus on the θ", "  V = -TVV * exp(ETA_V)", 0.1, flipped, "", Some(-1)),
        ("a literal −1", "  V = TVV * -1 * exp(ETA_V)", 0.1, flipped, "", Some(-1)),
        ("a negated product", "  V = -(TVV * exp(ETA_V))", 0.1, flipped, "", Some(-1)),
        ("a minus on the exp factor", "  V = TVV * -exp(ETA_V)", 0.1, flipped, "", Some(-1)),
        ("a negative intermediate", "  A = -TVV\n  V = A * exp(ETA_V)", 0.1, flipped, "", Some(-1)),
        ("two minus signs", "  V = -TVV * -exp(ETA_V)", 0.1, ln_ln, "", Some(1)),
        ("a negative θ", "  V = TH_WT * exp(ETA_V)", -0.5, flipped, "", Some(-1)),
        ("small θ (r2 regression)", "  V = TH_WT * exp(ETA_V)", 0.01, ln_ln, "", Some(1)),
        (
            "centred covariate (r2 regression)",
            "  V = TVV * (1 + TH_WT * (WT - 70)) * exp(ETA_V)",
            0.005,
            ln_ln,
            "",
            Some(1),
        ),
        ("WT − 70 changes sign on the data", "  V = (WT - 70) * exp(ETA_V)", 0.1, 0.25, not_one_sign, None),
        ("WT − 40 does not", "  V = (WT - 40) * exp(ETA_V)", 0.1, ln_ln, "", Some(1)),
        (
            "negative intermediate, positive parameter",
            "  E = -TVV * exp(ETA_V)\n  V = -E",
            0.1,
            ln_ln,
            "",
            Some(1),
        ),
        (
            "inside an if",
            "  if (WT > 70) {\n    V = -TVV * exp(ETA_V)\n  } else {\n    V = -2 * TVV * exp(ETA_V)\n  }",
            0.1,
            flipped,
            "",
            Some(-1),
        ),
        // Additive, |A| = 1: `d log|V|/dη` is −1 at η = 0 but −2 at η = 0.5,
        // so V is not log-normal on ETA_V and no factor is read.
        ("additive with A = −1", "  V = -1 + ETA_V", 0.1, 0.0, "", Some(1)),
    ];
    let mut wrong = Vec::new();
    for (label, v, th, want, says, factor) in cases {
        let (c, w, f) = on_data(&format!("{cl}\n{v}"), th);
        if f[1] != factor || f[0] != Some(1) {
            wrong.push(format!("{label}: factors {f:?}, want [Some(1), {factor:?}]"));
        }
        if label.starts_with("additive") {
            continue; // the additive pair's value is checked in `ln_add_pair_matches_quadrature`
        }
        if !c.is_finite() || (c - want).abs() > 5e-11 {
            wrong.push(format!("{label}: corr {c}, want {want}"));
        }
        let ok = if says.is_empty() { w.is_empty() } else { w.len() == 1 && w[0].contains(says) };
        if !ok {
            wrong.push(format!("{label}: warnings {w:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// #3283: an intermediate named like a `[structural_model]` keyword (`PK`, `ONE_CPT_IV`) is
/// not a parameter, so ETA_V has the one parameter `V`, negative: −0.238244 and no warning,
/// as for the control name `VX`. Before, the walk stopped at the keyword-named variable and
/// measured it as ETA_V's parameter: factor `+`, and the correlation's sign lost.
/// Dies under: the consumer set built from every token of the block.
#[test]
fn a_variable_named_like_a_keyword_is_not_a_parameter() {
    for name in ["VX", "PK", "ONE_CPT_IV"] {
        let (c, w, f) = on_data(
            &format!("  CL = TVCL * exp(ETA_CL)\n  {name} = TVV * exp(ETA_V)\n  V = -{name}"),
            0.1,
        );
        assert_eq!(f, [Some(1), Some(-1)], "{name}");
        assert!((c + 0.238244262257).abs() < 5e-11, "{name}: {c}");
        assert!(w.is_empty(), "{name}: {w:?}");
    }
}

/// Review r4 finding 4: one ETA on two parameters with opposite factor signs
/// (`CL` positive, an unread `Q` negative) has no single factor sign either;
/// the message names parameters as well as subjects and records.
/// Dies under: a slot measured on its first parameter only.
#[test]
fn two_parameters_of_opposite_sign_have_no_single_sign() {
    let (c, w, f) = on_data(
        "  CL = TVCL * exp(ETA_CL)\n  Q = -TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)",
        0.1,
    );
    assert_eq!(f[0], None, "{f:?}");
    assert!((c - 0.25).abs() < 1e-15, "{c}");
    assert_eq!(
        w,
        ["omega_param_corr: ETA_V × ETA_CL: ETA_CL has no single parameter sign on the data \
          (the factor besides exp(η) differs in sign between parameters, subjects, records or \
          mixture classes, or a parameter is not evaluated); falling back to eta-level \
          correlation"]
    );
}

/// Review r3 finding 4: each observation record's covariates are read, not
/// only the subject's baseline. Every subject's baseline and first WT are 90
/// and its later WTs 50, so `(WT - 70)` is positive then negative within
/// every subject: no single sign. The control (every WT 90) is `+`.
/// Dies under: the baseline covariates used for every record.
#[test]
fn a_covariate_that_changes_within_a_subject_has_no_single_sign() {
    let v = "  CL = TVCL * exp(ETA_CL)\n  V = (WT - 70) * exp(ETA_V)";
    let set_wt = |later: f64| {
        move |pop: &mut crate::types::Population| {
            for s in &mut pop.subjects {
                s.covariates.insert("WT".into(), 90.0);
                s.obs_covariates = (0..s.obs_times.len())
                    .map(|j| {
                        let mut c = s.covariates.clone();
                        c.insert("WT".into(), if j == 0 { 90.0 } else { later });
                        c
                    })
                    .collect();
            }
        }
    };
    let (c, w, f) = on_population(v, 0.1, "", set_wt(50.0));
    assert_eq!(f[1], None, "{f:?}");
    assert!((c - 0.25).abs() < 1e-15, "{c}");
    assert!(w.len() == 1 && w[0].contains("ETA_V has no single parameter sign"), "{w:?}");
    let (c, w, f) = on_population(v, 0.1, "", set_wt(90.0));
    assert_eq!(f[1], Some(1), "{f:?}");
    assert!((c - 0.238244262257).abs() < 5e-11 && w.is_empty(), "{c} {w:?}");
}

/// Review r3 finding 4: every mixture class is read. `V` is positive in class
/// 1 and negative in class 2: no single sign; the control, negative in both,
/// is `−`.
/// Dies under: one class read (the unclassed evaluation).
#[test]
fn every_mixture_class_is_read() {
    let mix = "\n[mixture]\n  nsub = 2\n  logit(1) = TH_WT\n";
    let cl = "  CL = TVCL * exp(ETA_CL)";
    let (c, w, f) = on_population(
        &format!("{cl}\n  V = if (MIXNUM == 1) TVV * exp(ETA_V) else -TVV * exp(ETA_V)"),
        0.1,
        mix,
        |_| {},
    );
    assert_eq!(f[1], None, "{f:?}");
    assert!((c - 0.25).abs() < 1e-15, "{c}");
    assert!(w.len() == 1 && w[0].contains("no single parameter sign"), "{w:?}");
    let (c, _, f) = on_population(
        &format!("{cl}\n  V = if (MIXNUM == 1) -TVV * exp(ETA_V) else -2 * TVV * exp(ETA_V)"),
        0.1,
        mix,
        |_| {},
    );
    assert_eq!(f[1], Some(-1), "{f:?}");
    assert!((c + 0.238244262257).abs() < 5e-11, "{c}");
}

/// Review r5 finding 2: a parameter assigned in both branches of an `if` and
/// read only by `[binary_model]` is not evaluated (`indiv_param_names` does not
/// promote it), so its sign cannot be measured: eta-level with the warning,
/// never a silent `+`. The control, the same `S` at top level, is measured
/// (`−`): `−ω_ij/√(ω_ii(e^{ω_jj}−1))` = −0.240069316 with ETA_S log-normal on
/// ω 0.16 and ETA_0 additive on ω 0.09.
/// The lowercase twin pins the upper-cased consumer lookup of the parse-time
/// filter (review r6). `[binary_model]` needs the `survival` feature, the only
/// build in which this path exists (`[markov_model]` needs `markov`).
/// Dies under: an unevaluated parameter skipped (the slot then reads `+`); the
/// filter's consumer lookup not upper-cased (the lowercase `s` is then dropped
/// as dead code and reads `+`).
#[cfg(feature = "survival")]
#[test]
fn an_unevaluated_parameter_has_no_single_sign() {
    let corr = |indiv: &str, slope: &str| {
        let src = format!(
            "[parameters]\n  theta TH0(0.0, -10.0, 10.0)\n  theta TVS(0.5, 0.0001, 10.0)\n  \
             theta TVCL(1.0, 0.01, 10.0)\n  theta TVV(10.0, 0.1, 100.0)\n  \
             block_omega (ETA_0, ETA_S) = [0.09, 0.03, 0.16]\n  sigma EPS ~ 0.01\n\n\
             [covariates]\n  X continuous\n\n\
             [individual_parameters]\n  CL = TVCL\n  V = TVV\n{indiv}\n\n\
             [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\n\
             [error_model]\n  DV ~ proportional(EPS)\n\n\
             [binary_model]\n  cmt   = 3\n  logit = B0 + {slope} * TIME\n"
        );
        let m = crate::parser::model_parser::parse_full_model(&src)
            .unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"))
            .model;
        let pop =
            crate::read_nonmem_csv(std::path::Path::new("data/binary_logistic.csv"), None, None)
                .expect("the dataset loads");
        let mut w = Vec::new();
        let (bsv, _) = crate::api::postfit::param_corrs(&m, &m.default_params, &pop, &mut w);
        (bsv.expect("a block reports a correlation")[(1, 0)], w)
    };
    for name in ["S", "s"] {
        let (c, w) = corr(
            &format!(
                "  B0 = TH0 + ETA_0\n  if (X > -1000) {{\n    {name} = -TVS * exp(ETA_S)\n  }} \
                 else {{\n    {name} = -2 * TVS * exp(ETA_S)\n  }}"
            ),
            name,
        );
        assert!((c - 0.25).abs() < 1e-15, "{name}: {c}");
        assert!(
            w.len() == 1 && w[0].contains("ETA_S has no single parameter sign"),
            "{name}: {w:?}"
        );
    }
    let (c, w) = corr("  B0 = TH0 + ETA_0\n  S = -TVS * exp(ETA_S)", "S");
    assert!(w.is_empty(), "{w:?}");
    assert!((c + 0.240069316).abs() < 1e-9, "{c}");
}

/// A kappa's factor is measured on its own slot, after the BSV ETAs.
/// Dies under: the kappa slots not measured.
#[test]
fn a_kappa_factor_is_measured_on_its_slot() {
    let src =
        "[parameters]\n  theta TVCL(1.0, 0.0001, 100.0)\n  theta TVV(10.0, 0.0001, 1000.0)\n  \
               omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.16\n  kappa K ~ 0.04\n  sigma EPS ~ 0.01\n\n\
               [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = -TVV * exp(ETA_V + K)\n\n\
               [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\n\
               [error_model]\n  DV ~ proportional(EPS)\n";
    let m = crate::parser::model_parser::parse_model_string(src).expect("parses");
    let pop = crate::read_nonmem_csv(std::path::Path::new("data/covmuref_power.csv"), None, None)
        .expect("the dataset loads");
    let f = crate::api::postfit::factor_signs(&m, &m.default_params.theta, &pop);
    assert_eq!(f, [Some(1), Some(-1), Some(-1)]);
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
