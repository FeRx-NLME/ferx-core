//! `correlation <kind>(RHO) by COL[, COL…]` in `[error_model]` (#1081): what it
//! compiles to, and every refusal, each pinned on its message.

use crate::parser::model_parser::parse_model_string;
use crate::types::{ResidualSerial, ResidualSerialKind};

/// A one-compartment model; `error` is the whole `[error_model]` body and `params`
/// is appended to `[parameters]`.
fn text(params: &str, indiv_extra: &str, error: &str) -> String {
    format!(
        "[parameters]\n  theta TVCL(1.0, 0.01, 10.0)\n  theta TVV(10.0, 0.1, 100.0)\n{params}  \
         omega ETA_CL ~ 0.09\n  sigma PROP_ERR ~ 0.2 (sd)\n  sigma ADD_ERR ~ 1.0 (sd)\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V  = TVV{indiv_extra}\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n{error}\n"
    )
}

const RHO: &str = "  theta RHO(0.3, -0.4, 0.95)\n";

fn err(params: &str, error: &str) -> String {
    match parse_model_string(&text(params, "", error)) {
        Ok(_) => panic!("expected a parse error for:\n{error}"),
        Err(e) => e,
    }
}

#[test]
fn a_correlation_line_compiles_to_its_structure() {
    for (kind, want) in [
        ("cs", ResidualSerialKind::Cs),
        ("AR1", ResidualSerialKind::Ar1),
        ("car1", ResidualSerialKind::Car1),
    ] {
        let m = parse_model_string(&text(
            RHO,
            "",
            &format!("  DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation {kind}(RHO) by ARM  # arm"),
        ))
        .expect("parses");
        assert_eq!(
            m.residual_serial,
            Some(ResidualSerial { kind: want, rho_theta: 2, by: vec!["ARM".into()] })
        );
        // `by` columns are required data columns, and ρ counts as used.
        assert!(m.referenced_covariates.contains(&"ARM".to_string()));
        assert!(m.parse_warnings.iter().all(|w| !w.contains("RHO")), "{:?}", m.parse_warnings);
        assert!(m.residual_is_dense());
    }
}

#[test]
fn several_by_columns_parse_with_or_without_parentheses() {
    for by in ["(STUDY, ARM)", "STUDY, ARM", "STUDY,ARM"] {
        let m = parse_model_string(&text(
            RHO,
            "",
            &format!("  DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation cs(RHO) by {by}"),
        ))
        .expect("parses");
        assert_eq!(
            m.residual_serial.unwrap().by,
            vec!["STUDY".to_string(), "ARM".to_string()],
            "{by}"
        );
    }
}

/// `ρ` FIXed at 0 drops the line, as a `FIX` zero `block_sigma` off-diagonal is:
/// the model is the independent one. Any other FIX value keeps it.
#[test]
fn rho_fixed_at_zero_drops_the_line() {
    let line = "  DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation cs(RHO) by ARM";
    let dropped = parse_model_string(&text("  theta RHO(0.0) FIX\n", "", line)).expect("parses");
    assert_eq!(dropped.residual_serial, None);
    assert!(!dropped.residual_is_dense());
    // still not reported unused: the user wrote it for the line
    assert!(
        dropped.parse_warnings.iter().all(|w| !w.contains("RHO")),
        "{:?}",
        dropped.parse_warnings
    );
    let kept = parse_model_string(&text("  theta RHO(0.2) FIX\n", "", line)).expect("parses");
    assert!(kept.residual_serial.is_some());
    let free_zero =
        parse_model_string(&text("  theta RHO(0.0, -0.4, 0.9)\n", "", line)).expect("parses");
    assert!(free_zero.residual_serial.is_some(), "a free ρ at 0 is kept");
}

#[test]
fn an_unknown_structure_lists_the_supported_ones() {
    let e = err(RHO, "  DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation car2(RHO) by ARM");
    assert_eq!(
        e,
        "[error_model] `correlation car2(…)`: unknown structure `car2`. Supported: `cs`, `ar1`, \
         `car1`."
    );
}

#[test]
fn a_malformed_line_shows_the_expected_form() {
    for bad in [
        "correlation cs(RHO)",
        "correlation cs RHO by ARM",
        "correlation cs(RHO) by",
        "correlation cs(RHO, 0.5) by ARM",
    ] {
        let e = err(RHO, &format!("  DV ~ combined(PROP_ERR, ADD_ERR)\n  {bad}"));
        assert_eq!(
            e,
            format!(
                "[error_model]: cannot read `{bad}`. Expected `correlation <structure>(THETA) by \
                 COLUMN`, e.g. `correlation cs(RHO) by ARM`, where <structure> is one of: `cs`, \
                 `ar1`, `car1`."
            )
        );
    }
}

#[test]
fn a_second_correlation_line_is_refused() {
    let e = err(
        RHO,
        "  DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation cs(RHO) by ARM\n  correlation ar1(RHO) by ARM",
    );
    assert_eq!(
        e,
        "[error_model] has more than one `correlation` line; a model takes one residual \
         correlation structure"
    );
}

#[test]
fn rho_must_be_a_declared_theta() {
    let e = err(RHO, "  DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation cs(R0) by ARM");
    assert_eq!(
        e,
        "[error_model] `correlation cs(R0)`: `R0` is not a theta declared in [parameters]. The \
         correlation is an ordinary theta, e.g. `theta R0(0.3, -0.2, 0.95)`."
    );
}

/// The ρ θ read by a model expression too would carry a second gradient channel.
#[test]
fn rho_used_elsewhere_is_refused() {
    let src = text(
        RHO,
        " * (1 + RHO)",
        "  DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation cs(RHO) by ARM",
    );
    let e = parse_model_string(&src).expect_err("refused");
    assert_eq!(
        e,
        "[error_model] `correlation cs(RHO)`: theta `RHO` is also used by a model expression. \
         The correlation of a `correlation` line is a parameter of its own; declare a separate \
         theta for it."
    );
    // the same model without the second use parses
    assert!(parse_model_string(&src.replace(" * (1 + RHO)", "")).is_ok());
}

#[test]
fn per_cmt_and_selected_error_models_are_refused() {
    let line = "\n  correlation cs(RHO) by ARM";
    let e = err(RHO, &format!("  CMT=1: DV ~ additive(ADD_ERR){line}"));
    assert_eq!(
        e,
        "[error_model] `correlation cs(RHO)` is not supported with per-CMT (multi-endpoint) error \
         models: the correlation applies to one endpoint's rows."
    );
    let e = err(
        RHO,
        &format!(
            "  if (FREE == 0) {{ DV ~ additive(ADD_ERR) }} else {{ DV ~ additive(PROP_ERR) }}{line}"
        ),
    );
    assert_eq!(
        e,
        "[error_model] `correlation cs(RHO)` is not supported with a covariate-selected \
         (`if … else`) error model."
    );
}

/// `iiv_on_ruv` scales `R` as a whole and leaves its correlations alone, so it sits next
/// to a `correlation` line in either order (#2656), both resolved to what they name.
#[test]
fn a_correlation_line_composes_with_iiv_on_ruv_in_either_order() {
    let corr = "  correlation ar1(RHO) by ARM";
    let ruv = "  iiv_on_ruv = ETA_RUV";
    let statement = "  DV ~ combined(PROP_ERR, ADD_ERR)";
    for body in [format!("{statement}\n{corr}\n{ruv}"), format!("{statement}\n{ruv}\n{corr}")] {
        let m = parse_model_string(&text(&format!("{RHO}  omega ETA_RUV ~ 0.1\n"), "", &body))
            .expect("parses");
        assert_eq!(m.residual_error_eta, Some(0), "{body}");
        assert_eq!(
            m.residual_serial.as_ref().map(|c| c.kind),
            Some(ResidualSerialKind::Ar1),
            "{body}"
        );
    }
}

/// `iiv_on_ruv` is a block-level modifier, so it sits beside an `if … else` selected
/// error model too (#2656), before or after it. That is the only way a `block_sigma`
/// across paired rows, whose two rows take different sigmas, can carry it.
#[test]
fn iiv_on_ruv_sits_beside_a_selected_error_model() {
    let selected = "  if (FREE == 0) {\n    DV ~ proportional(PROP_ERR)\n  } else {\n    \
                    DV ~ proportional(ADD_ERR)\n  }";
    let ruv = "  iiv_on_ruv = ETA_RUV  # on both branches";
    for body in [format!("{selected}\n{ruv}"), format!("{ruv}\n{selected}")] {
        let src = text("  omega ETA_RUV ~ 0.1\n", "", &body).replace(
            "  sigma PROP_ERR ~ 0.2 (sd)\n  sigma ADD_ERR ~ 1.0 (sd)\n",
            "  block_sigma (PROP_ERR, ADD_ERR) = [0.04, 0.01, 1.0]\n",
        );
        let m = parse_model_string(&src).expect("parses");
        assert_eq!(m.residual_error_eta, Some(0), "{body}");
        assert!(matches!(m.error_spec, crate::types::ErrorSpec::Selected { .. }), "{body}");
        assert_eq!(m.residual_correlations.len(), 1, "{body}");
    }
    let twice = format!("{selected}\n{ruv}\n  iiv_on_ruv = ETA_CL");
    assert_eq!(
        err("  omega ETA_RUV ~ 0.1\n", &twice),
        "[error_model] has more than one `iiv_on_ruv = ...` entry"
    );
    // A name that is no omega is refused the same way on this form.
    assert_eq!(
        err("", &format!("{selected}\n{ruv}")),
        "[error_model] iiv_on_ruv = ETA_RUV: no `omega ETA_RUV ~ ...` declared in [parameters] \
         (the residual-error random effect must be a declared omega)"
    );
}

/// #2656 review: the line scales every branch, so inside one branch it would fit a model
/// other than the one written. Refused in the `if` branch, the `else` branch and a nested
/// `else if`, each naming the η, with the same line after the closing brace still accepted.
#[test]
fn iiv_on_ruv_inside_a_selected_branch_is_refused() {
    let want = "[error_model] `iiv_on_ruv = ETA_RUV` is inside an `if/else` branch. It scales \
                every branch, so write it after the closing `}`.";
    let (a, b) = ("    DV ~ proportional(PROP_ERR)\n", "    DV ~ proportional(ADD_ERR)\n");
    let ruv = "    iiv_on_ruv = ETA_RUV  # meant for this branch\n";
    for (label, body) in [
        ("if", format!("  if (FREE == 0) {{\n{a}{ruv}  }} else {{\n{b}  }}")),
        ("else", format!("  if (FREE == 0) {{\n{a}  }} else {{\n{b}{ruv}  }}")),
        (
            "else if",
            format!(
                "  if (FREE == 0) {{\n{a}  }} else if (FREE == 1) {{\n{ruv}{b}  }} else {{\n{a}  }}"
            ),
        ),
    ] {
        assert_eq!(err("  omega ETA_RUV ~ 0.1\n", &body), want, "{label}");
    }
    // The depth returns to 0 at the closing brace, so the same line right after it parses.
    let beside = format!("  if (FREE == 0) {{\n{a}  }} else {{\n{b}  }}\n{ruv}");
    let src = text("  omega ETA_RUV ~ 0.1\n", "", &beside);
    assert_eq!(parse_model_string(&src).expect("beside").residual_error_eta, Some(0));
}

#[test]
fn a_correlation_line_next_to_block_sigma_is_refused() {
    let src = text(RHO, "", "  DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation ar1(RHO) by ARM")
        .replace(
            "  sigma PROP_ERR ~ 0.2 (sd)\n  sigma ADD_ERR ~ 1.0 (sd)\n",
            "  block_sigma (PROP_ERR, ADD_ERR) = [0.04, 0.01, 1.0]\n",
        );
    assert_eq!(
        parse_model_string(&src).expect_err("refused"),
        "[error_model] `correlation ar1(RHO)` is not supported in a model that also declares \
         `block_sigma`: the two are different residual correlations, and a model takes one."
    );
}

/// #1081 follow-up: a `by` column the model expressions do not read is not reported
/// as an undeclared covariate "used in model expressions" — its type changes
/// nothing. The same column read by an expression too still is. Both sides, and the
/// column is a required data column either way.
#[test]
fn a_by_column_alone_is_not_an_undeclared_expression_covariate() {
    let line = "  DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation cs(RHO) by ARM";
    let with_block = |indiv_extra: &str| {
        parse_model_string(&format!(
            "{}[covariates]\n  WT continuous\n",
            text(RHO, indiv_extra, line)
        ))
        .expect("parses")
    };
    let undeclared = |m: &crate::types::CompiledModel| {
        m.parse_warnings
            .iter()
            .find(|w| w.starts_with("Covariate(s) used in model expressions"))
            .cloned()
    };
    let by_only = with_block("");
    assert_eq!(undeclared(&by_only), None, "{:?}", by_only.parse_warnings);
    assert!(by_only.referenced_covariates.contains(&"ARM".to_string()));
    let also_read = with_block(" * (1 + 0 * ARM)");
    let w = undeclared(&also_read).expect("an expression read is reported");
    assert!(w.contains(": ARM."), "{w}");
}

/// #2912: the `abpm_keizer` block verbatim — an `if (DVID == 1) … else …` with an additive
/// sigma per branch, two *independent* sigmas (no `block_sigma`), and `iiv_on_ruv` on the
/// line after the closing brace. #2656's test above pairs the form with a `block_sigma`;
/// this is the plain two-readout case, and a `[data]` block ahead of `[parameters]` as the
/// shipped file has. Reported as a regression from a ferx-r build that predates #2656.
#[test]
fn iiv_on_ruv_after_an_if_else_with_independent_sigmas_parses() {
    let block = "  if (DVID == 1) {\n    DV ~ additive(PROP_ERR)\n  } else {\n    \
                 DV ~ additive(ADD_ERR)\n  }\n  iiv_on_ruv = ETA_RUV";
    let body = text("  omega ETA_RUV ~ 0.1\n", "", block);
    for src in [body.clone(), format!("[data]\n  path = data.csv\n\n{body}")] {
        let m = parse_model_string(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        assert_eq!(m.residual_error_eta, Some(0), "ETA_RUV is declared ahead of ETA_CL");
        let crate::types::ErrorSpec::Selected { .. } = m.error_spec else {
            panic!("expected a selected error model, got {:?}", m.error_spec);
        };
        assert!(m.residual_correlations.is_empty());
        assert!(m.referenced_covariates.contains(&"DVID".to_string()));
    }
}

/// `CompiledModel::etas_additive_in_y` of a compartment-free model whose `[individual_parameters]`
/// body is `indiv` and whose `y` readout is `y` (#2928).
fn additive_etas(indiv: &str, y: &str) -> Vec<String> {
    let src = format!(
        "[parameters]\n  theta TVE0(10.0, 0.1, 100.0)\n  theta TVSL(0.5, -10.0, 10.0)\n  \
         theta RHO(0.3, 0.0, 0.95)\n  theta NEG(-1.0, -2.0, -0.5)\n  \
         theta ZERO(0.0, -1.0, 1.0)\n  theta HELD(2.0, FIX)\n  omega ETA_E0 ~ 1.0\n  omega ETA_SL ~ 0.1\n  sigma ADD_ERR ~ 0.5 (sd)\n[individual_parameters]\n{indiv}\n[structural_model]\n  \
         y = {y}\n[error_model]\n  DV ~ additive(ADD_ERR)\n  correlation cs(RHO) by ID\n"
    );
    let m = parse_model_string(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    m.etas_additive_in_y
}

/// #2928: which random effects move `y` by a constant multiple of themselves. Each row
/// pins one arm of `etas_additive_in_y`'s `coef`; the negatives are the arms that must
/// decline (a product, `exp`, a conditional assignment, an η-dependent `if`).
/// Dies under: `coef`'s `Add`/`Sub` arm returning `None` (every positive row), either
/// scaling arm declining or ignoring the factor (the literal and θ rows; the `cancelled by`
/// rows need the factor), `value` accepting `TIME` or another η as a population constant
/// (the `scaled by TIME` / `another η` rows), the variable arm taking the first reaching definition's coefficient (the
/// one-branch and two-coefficient `if` rows) or skipping the conditions (the η-condition row),
/// or declining every conditional definition (the two "alike" rows). Review round 5: `PopConst`
/// comparing by value at one θ (the `S` / `sqrt(S * S)` row), dropping the call's name from an
/// atom (the `exp` / `sqrt` row), not expanding a whole-number power (the three-ways row), or
/// calling a coefficient with a `sqrt` nonzero that is zero at the θ initial values (the
/// positive-`S` row). Review round 6: `is_nonzero` reading the initial value of a θ-only
/// coefficient (the starts-at-zero row), or a FIXed θ read as free (the two FIXed rows).
/// Review round 7: `value` declining a supported function (the `ln` and `abs` rows), or the
/// atom key keeping the alias (the `ln` row).
#[test]
fn an_eta_is_additive_in_y_when_only_plus_and_minus_reach_it() {
    let sl = "  SL = TVSL * exp(ETA_SL)";
    let e0 = "  E0 = TVE0 + ETA_E0";
    let cases: &[(&str, String, &str, &[&str])] = &[
        ("the issue's model", format!("{e0}\n{sl}"), "E0 + SL * TIME", &["ETA_E0"]),
        ("subtracted", format!("{e0}\n{sl}"), "SL * TIME - E0", &["ETA_E0"]),
        (
            "through an intermediate",
            format!("  B = ETA_E0 + TVE0\n  E0 = B - 1\n{sl}"),
            "E0 + SL * TIME",
            &["ETA_E0"],
        ),
        ("read in y directly", format!("  E0 = TVE0\n{sl}"), "E0 + ETA_E0 + SL * TIME", &["ETA_E0"]),
        (
            "an inline if with the same η in both arms",
            format!("{e0}\n{sl}"),
            "if (TIME > 1) E0 + SL * TIME else E0",
            &["ETA_E0"],
        ),
        ("log-normal", format!("  E0 = TVE0 * exp(ETA_E0)\n{sl}"), "E0 + SL * TIME", &[]),
        ("scaled by a literal in y", format!("{e0}\n{sl}"), "2 * E0 + SL * TIME", &["ETA_E0"]),
        ("a literal multiple", format!("  E0 = TVE0 + 2 * ETA_E0\n{sl}"), "E0 + SL * TIME", &["ETA_E0"]),
        ("divided by a literal", format!("{e0}\n{sl}"), "E0 / 4 + SL * TIME", &["ETA_E0"]),
        ("scaled by a θ", format!("{e0}\n{sl}"), "TVSL * E0 + SL * TIME", &["ETA_E0"]),
        (
            "a θ-scaled η (review round 4)",
            format!("  E0 = TVE0 + TVSL * ETA_E0\n{sl}"),
            "E0 + SL * TIME",
            &["ETA_E0"],
        ),
        (
            "a factor of θ through a variable",
            format!("  SC = exp(TVSL) / 2\n  E0 = TVE0 + SC * ETA_E0\n{sl}"),
            "E0 + SL * TIME",
            &["ETA_E0"],
        ),
        (
            "`S` and `sqrt(S * S)` on two branches, opposite for a negative `S` (review round 5)",
            format!(
                "  if (TIME > 1) {{\n    E0 = TVE0 + NEG * ETA_E0\n  }} else {{\n    \
                 E0 = TVE0 + sqrt(NEG * NEG) * ETA_E0\n  }}\n{sl}"
            ),
            "E0 + SL * TIME",
            &[],
        ),
        (
            "`sqrt(S * S) - S`, nonzero for a negative `S` (review round 5)",
            format!("  E0 = TVE0 + (sqrt(NEG * NEG) - NEG) * ETA_E0\n{sl}"),
            "E0 + SL * TIME",
            &["ETA_E0"],
        ),
        (
            "`sqrt(S * S) - S`, zero for a positive `S`",
            format!("  E0 = TVE0 + (sqrt(TVE0 * TVE0) - TVE0) * ETA_E0\n{sl}"),
            "E0 + SL * TIME",
            &[],
        ),
        (
            "a θ coefficient that starts at zero (review round 6)",
            format!("  E0 = TVE0 + ZERO * ETA_E0\n{sl}"),
            "E0 + SL * TIME",
            &["ETA_E0"],
        ),
        (
            "a FIXed θ is the number it is held at",
            format!(
                "  if (TIME > 1) {{\n    E0 = TVE0 + HELD * ETA_E0\n  }} else {{\n    \
                 E0 = TVE0 + 2 * ETA_E0\n  }}\n{sl}"
            ),
            "E0 + SL * TIME",
            &["ETA_E0"],
        ),
        ("a FIXed θ that cancels", format!("  E0 = TVE0 + (HELD - 2) * ETA_E0\n{sl}"), "E0 + SL * TIME", &[]),
        (
            "`ln` is `log` (review round 7)",
            format!(
                "  if (TIME > 1) {{\n    E0 = TVE0 + ln(TVE0) * ETA_E0\n  }} else {{\n    \
                 E0 = TVE0 + log(TVE0) * ETA_E0\n  }}\n{sl}"
            ),
            "E0 + SL * TIME",
            &["ETA_E0"],
        ),
        ("an `abs` of a θ", format!("  E0 = TVE0 + abs(NEG) * ETA_E0\n{sl}"), "E0 + SL * TIME", &["ETA_E0"]),
        (
            "`abs(S)` and `S` on two branches, `S` free to change sign",
            format!(
                "  if (TIME > 1) {{\n    E0 = TVE0 + abs(TVSL) * ETA_E0\n  }} else {{\n    \
                 E0 = TVE0 + TVSL * ETA_E0\n  }}\n{sl}"
            ),
            "E0 + SL * TIME",
            &[],
        ),
        (
            "`exp(θ)` and `sqrt(θ)` on two branches",
            format!(
                "  if (TIME > 1) {{\n    E0 = TVE0 + exp(TVSL) * ETA_E0\n  }} else {{\n    \
                 E0 = TVE0 + sqrt(TVSL) * ETA_E0\n  }}\n{sl}"
            ),
            "E0 + SL * TIME",
            &[],
        ),
        (
            "one θ coefficient spelt three ways on branches",
            format!(
                "  if (TIME > 1) {{\n    E0 = TVE0 + TVSL ^ 2 * ETA_E0 / (TVE0 + TVSL)\n  \
                 }} else if (TIME > 2) {{\n    E0 = TVE0 + ETA_E0 * TVSL * TVSL / (TVSL + TVE0)\n  \
                 }} else {{\n    E0 = TVE0 + TVSL * (1 / (TVE0 + TVSL)) * ETA_E0 * TVSL\n  }}\n{sl}"
            ),
            "E0 + SL * TIME",
            &["ETA_E0"],
        ),
        ("cancelled by θ", format!("{e0}\n{sl}"), "TVSL * E0 - E0 * TVSL + TVE0 + SL * TIME", &[]),
        ("scaled by TIME", format!("{e0}\n{sl}"), "TIME * E0 + SL * TIME", &[]),
        ("scaled by another η", format!("{e0}\n{sl}"), "ETA_SL * E0 + SL * TIME", &[]),
        ("divided by a θ", format!("{e0}\n{sl}"), "E0 / TVSL + SL * TIME", &["ETA_E0"]),
        ("cancelled by literals", format!("{e0}\n{sl}"), "E0 - 2 * E0 / 2 + TVE0 + SL * TIME", &[]),
        ("multiplying in y", format!("{e0}\n{sl}"), "E0 * (1 + SL * TIME)", &[]),
        ("cancelled", format!("{e0}\n{sl}"), "E0 - E0 + TVE0 + SL * TIME", &[]),
        (
            "a conditional assignment, η on one branch",
            format!("  if (TIME > 1) {{\n    E0 = TVE0 + ETA_E0\n  }} else {{\n    E0 = TVE0\n  }}\n{sl}"),
            "E0 + SL * TIME",
            &[],
        ),
        (
            "a conditional assignment, η alike on both branches",
            format!(
                "  if (TIME > 1) {{\n    E0 = TVE0 * 2 + ETA_E0\n  }} else {{\n    \
                 E0 = TVE0 + ETA_E0\n  }}\n{sl}"
            ),
            "E0 + SL * TIME",
            &["ETA_E0"],
        ),
        (
            "a conditional assignment, two coefficients",
            format!(
                "  if (TIME > 1) {{\n    E0 = TVE0 + 2 * ETA_E0\n  }} else {{\n    \
                 E0 = TVE0 + ETA_E0\n  }}\n{sl}"
            ),
            "E0 + SL * TIME",
            &[],
        ),
        (
            "a reassignment in an if without else, η alike",
            format!("{e0}\n  if (TIME > 1) {{\n    E0 = TVE0 * 2 + ETA_E0\n  }}\n{sl}"),
            "E0 + SL * TIME",
            &["ETA_E0"],
        ),
        (
            "η alike on both branches of an η condition",
            format!(
                "  if (ETA_E0 > 0) {{\n    E0 = TVE0 * 2 + ETA_E0\n  }} else {{\n    \
                 E0 = TVE0 + ETA_E0\n  }}\n{sl}"
            ),
            "E0 + SL * TIME",
            &[],
        ),
        (
            "η in an inline if's condition",
            format!("{e0}\n{sl}"),
            "if (ETA_E0 > 0) E0 + SL * TIME else E0",
            &[],
        ),
    ];
    for (label, indiv, y, want) in cases {
        assert_eq!(additive_etas(indiv, y), *want, "{label}: {indiv} / y = {y}");
    }
}

/// #2928: a random effect that also reaches `y` through a state is never additive, even
/// where the readout adds it, and one that reaches `y` only through a state is not either.
/// Dies under: `etas_additive_in_y` ignoring `states.feeds` (the first row).
#[test]
fn an_eta_through_a_state_is_not_additive() {
    let error = "  DV ~ additive(PROP_ERR)\n  correlation cs(RHO) by ID";
    for (label, scaling) in
        [("added in y, and on CL", "[scaling]\n  y = central / V + ETA_CL\n"), ("on CL only", "")]
    {
        let src = format!("{}{scaling}", text(RHO, "", error));
        let m = parse_model_string(&src).unwrap_or_else(|e| panic!("{label}: {e}\n{src}"));
        assert_eq!(m.etas_additive_in_y, Vec::<String>::new(), "{label}");
    }
}

/// #2928 review: per-CMT readouts must share one nonzero coefficient. An η added to the
/// CMT-1 readout only correlates CMT-1 rows, while `cs` over the subject correlates every
/// pair, so the two are told apart; so are two different coefficients.
/// Dies under: the classifier accepting any nonzero readout coefficient (the `[1, 0]` and
/// `[1, -1]` rows), or requiring a nonzero one on the first readout only.
#[test]
fn per_cmt_readouts_need_one_common_coefficient() {
    let odes = |y1: &str, y2: &str| {
        format!(
            "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 5.0, 500.0)\n  \
             theta RHO(0.3, 0.0, 0.95)\n  omega ETA_CL ~ 0.09\n  omega ETA_E0 ~ 1.0\n  \
             sigma ADD_ERR ~ 1.0 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
             V = TVV\n[structural_model]\n  ode(states=[central, effect])\n[odes]\n  \
             d/dt(central) = -CL/V * central\n  d/dt(effect) = central/V - effect\n\
             [scaling]\n  y[CMT=1] = {y1}\n  y[CMT=2] = {y2}\n[error_model]\n  \
             DV ~ additive(ADD_ERR)\n  correlation cs(RHO) by ID\n"
        )
    };
    let cases: &[(&str, &str, &str, &[&str])] = &[
        ("both", "central / V + ETA_E0", "effect + ETA_E0", &["ETA_E0"]),
        ("CMT 1 only", "central / V + ETA_E0", "effect", &[]),
        ("CMT 2 only", "central / V", "effect + ETA_E0", &[]),
        ("opposite signs", "central / V + ETA_E0", "effect - ETA_E0", &[]),
        (
            "one coefficient spelt two ways",
            "central / V + 2 * ETA_E0",
            "effect + ETA_E0 + ETA_E0",
            &["ETA_E0"],
        ),
        ("two literal coefficients", "central / V + 2 * ETA_E0", "effect + ETA_E0", &[]),
        (
            "one θ coefficient spelt two ways",
            "central / V + TVV * ETA_E0",
            "effect + ETA_E0 * TVV",
            &["ETA_E0"],
        ),
        ("a θ coefficient and a literal one", "central / V + TVV * ETA_E0", "effect + ETA_E0", &[]),
    ];
    for (label, y1, y2, want) in cases {
        let src = odes(y1, y2);
        let m = parse_model_string(&src).unwrap_or_else(|e| panic!("{label}: {e}\n{src}"));
        assert_eq!(m.etas_additive_in_y, *want, "{label}");
    }
}

/// #2928 review round 6: a correlation θ that the mean also reads would identify ρ apart from
/// the line, but no such model reaches the gate: the parser refuses a correlation θ that any
/// model expression reads.
#[test]
fn a_correlation_theta_read_by_the_mean_is_refused_at_parse() {
    let src = "[parameters]\n  theta TVE0(10.0, 0.1, 100.0)\n  theta RHO(0.3, 0.0, 0.95)\n  \
               omega ETA_E0 ~ 1.0\n  sigma ADD_ERR ~ 0.5 (sd)\n[individual_parameters]\n  \
               E0 = TVE0 + ETA_E0\n[structural_model]\n  y = E0 + RHO * TIME\n[error_model]\n  \
               DV ~ additive(ADD_ERR)\n  correlation cs(RHO) by ID\n";
    let err = parse_model_string(src).expect_err("RHO in the mean");
    assert!(err.contains("theta `RHO` is also used by a model expression"), "{err}");
}
