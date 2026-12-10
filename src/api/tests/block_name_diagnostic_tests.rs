//! `parse_error_to_diagnostic` mapping for the closed-world `[block]`-name
//! errors (#1040).
//!
//! A parse failure is terminal — `validate_model_file` returns before it has a
//! `ParsedModel` to read `block_lines` from — so the block and line in the
//! check report are recovered from the message text itself. These pin that
//! recovery, and the codes, against the exact strings `check_block_names`
//! emits (the parser side pins the strings themselves).

use super::{parse_error_to_diagnostic, parse_warning_to_diagnostic};

#[test]
fn unknown_block_maps_to_e_unknown_block_with_block_line_and_suggestion() {
    let err = "Unknown block `[fit_option]` (line 16) — did you mean `[fit_options]`. \
               Valid blocks: adaptive_dosing, fit_options.";
    let d = parse_error_to_diagnostic(err);
    assert_eq!(d.code, "E_UNKNOWN_BLOCK");
    assert_eq!(d.block.as_deref(), Some("fit_option"));
    assert_eq!(d.line, Some(16));
    assert_eq!(d.suggestion.as_deref(), Some("did you mean `[fit_options]`?"));
    // The line moved into the structured field, so it is gone from the message:
    // the renderer already prints `fit_option:16` ahead of it.
    assert_eq!(
        d.message,
        "Unknown block `[fit_option]` — did you mean `[fit_options]`. \
         Valid blocks: adaptive_dosing, fit_options."
    );
}

/// With more than one offending header the structured `line` would have to pick
/// one and mislocate the rest, so none is attached and every parenthetical
/// stays in the message.
#[test]
fn several_unknown_blocks_keep_their_lines_in_the_message() {
    let err = "Unknown block `[scalings]` (line 16) — did you mean `[scaling]`; \
               `[outputs]` (line 20) — did you mean `[output]`. Valid blocks: output, scaling.";
    let d = parse_error_to_diagnostic(err);
    assert_eq!(d.code, "E_UNKNOWN_BLOCK");
    assert_eq!(d.block.as_deref(), Some("scalings"));
    assert!(d.line.is_none());
    assert_eq!(d.message, err);
}

/// An unknown header written with an instance name is echoed as written, so the
/// text can be grepped for in the user's file — but `block` is still the type.
#[test]
fn unknown_named_block_keeps_its_instance_name_in_the_message() {
    let err = "Unknown block `[foo BAR]` (line 9). Valid blocks: parameters.";
    let d = parse_error_to_diagnostic(err);
    assert_eq!(d.code, "E_UNKNOWN_BLOCK");
    assert_eq!(d.block.as_deref(), Some("foo"));
    assert_eq!(d.line, Some(9));
    assert!(d.message.contains("`[foo BAR]`"), "{}", d.message);
}

/// A malformed parenthetical is not a line: the block still transfers, the
/// message is left alone, and nothing is mis-parsed into `line`.
#[test]
fn unparseable_line_parenthetical_is_ignored() {
    let err = "Unknown block `[foo]` (line later). Valid blocks: parameters.";
    let d = parse_error_to_diagnostic(err);
    assert_eq!(d.code, "E_UNKNOWN_BLOCK");
    assert_eq!(d.block.as_deref(), Some("foo"));
    assert!(d.line.is_none());
    assert_eq!(d.message, err);
}

/// A deprecated block is a parse *warning* (#2913); `ferx check` still lifts its
/// block and line out of the message, as it does for the block-header errors.
#[test]
fn deprecated_block_warning_maps_to_w_deprecated_block() {
    let w = "Deprecated block `[initial_values]` (line 25) is ignored: \
             initial estimates are declared inline in `[parameters]` — delete it. \
             (W_DEPRECATED_BLOCK)";
    let d = parse_warning_to_diagnostic(w);
    assert_eq!(d.code, "W_DEPRECATED_BLOCK");
    assert_eq!(d.severity, crate::diagnostics::Severity::Warning);
    assert_eq!(d.block.as_deref(), Some("initial_values"));
    assert_eq!(d.line, Some(25));
    assert!(!d.message.contains("(line 25)"), "{}", d.message);
    // Any other warning keeps its text and gets no block / line lifted out.
    let other = parse_warning_to_diagnostic("Deprecated block `[x]` (line 3) unrelated");
    assert_eq!(other.code, "W_PARSE");
    assert!(other.block.is_none() && other.line.is_none());
}

#[test]
fn unknown_block_with_no_near_match_carries_no_suggestion() {
    let err = "Unknown block `[qqqqqqqq]` (line 4). Valid blocks: parameters.";
    let d = parse_error_to_diagnostic(err);
    assert_eq!(d.code, "E_UNKNOWN_BLOCK");
    assert_eq!(d.block.as_deref(), Some("qqqqqqqq"));
    assert_eq!(d.line, Some(4));
    assert!(d.suggestion.is_none());
}

#[test]
fn wrong_instance_name_form_maps_to_e_block_instance_name() {
    // Instance name on a block that takes none: `block` is the block *type*,
    // not `fit_options DOSE`, so it matches every other block-scoped diagnostic.
    let err = "Block `[fit_options DOSE]` (line 16) does not take an instance name \
               — write `[fit_options]`.";
    let d = parse_error_to_diagnostic(err);
    assert_eq!(d.code, "E_BLOCK_INSTANCE_NAME");
    assert_eq!(d.block.as_deref(), Some("fit_options"));
    assert_eq!(d.line, Some(16));

    // The mirror case: a named-only block written without one.
    let err = "Block `[covariate_nn]` (line 9) requires an instance name \
               — write `[covariate_nn NAME]`.";
    let d = parse_error_to_diagnostic(err);
    assert_eq!(d.code, "E_BLOCK_INSTANCE_NAME");
    assert_eq!(d.block.as_deref(), Some("covariate_nn"));
    assert_eq!(d.line, Some(9));
}

#[test]
fn disabled_feature_block_maps_to_e_block_feature_disabled() {
    let err = "Block `[event_model]` (line 16) requires building ferx-core with \
               `--features survival`.";
    let d = parse_error_to_diagnostic(err);
    assert_eq!(d.code, "E_BLOCK_FEATURE_DISABLED");
    assert_eq!(d.block.as_deref(), Some("event_model"));
    assert_eq!(d.line, Some(16));
}

/// `[covariate_nn]` keeps its own, more specific code — the generic
/// feature-disabled branch must not swallow it.
#[test]
fn covariate_nn_feature_gate_keeps_its_dedicated_code() {
    let err = "[covariate_nn] blocks require building ferx-core with `--features nn`. \
               See plans/dcm-and-low-dim-node.md for the design and roadmap.";
    let d = parse_error_to_diagnostic(err);
    assert_eq!(d.code, "E_NN_FEATURE_DISABLED");
}

/// `E_BLOCK_FEATURE_DISABLED` is matched on its own sentinel, not taken as the
/// `else` of the instance-name branch: a future ``Block `[…]`` message that is
/// neither shape must fall through to `E_PARSE` rather than be mis-coded.
#[test]
fn other_block_prefixed_errors_fall_through_to_e_parse() {
    let d = parse_error_to_diagnostic("Block `[odes]` (line 3) has something else wrong.");
    assert_eq!(d.code, "E_PARSE");
    assert!(d.block.is_none());
    assert!(d.line.is_none());
}

/// Anything else still falls through to the catch-all.
#[test]
fn unrelated_parse_error_stays_e_parse() {
    let d = parse_error_to_diagnostic("Unknown PK model: one_cpt");
    assert_eq!(d.code, "E_PARSE");
    assert!(d.block.is_none());
    assert!(d.line.is_none());
}

// ── parse-warning → check-report code (`parse_warning_to_code`) ─────────────

/// #1008: a declined absorption ODE twin reaches the check report under its own
/// code, not the generic `W_PARSE`.
///
/// Driven by the message the **parser actually produces** rather than a pasted
/// copy: the mapping keys on the `W_ABSORPTION_TWIN_DECLINED` token the warning
/// text carries, so a reworded warning that dropped the token would silently
/// fall through to `W_PARSE` — and a hand-written string here would not notice.
#[test]
fn declined_absorption_twin_warning_maps_to_its_own_code() {
    // A parameter named after the twin's own `central` state — the twin's parse
    // rejects the collision, so the model keeps no ODE fallback.
    let src = "
[parameters]
  theta TVCL(5.0, 0.0, 1e15)
  theta TVV(50.0, 0.0, 1e15)
  theta TVN(3.0, 1.0, 20.0)
  theta TVMTT(1.5, 0.01, 100.0)
  theta TVX(1.0, 0.0, 10.0)
  omega ETA_CL ~ 0.09
  sigma EPS1 ~ 0.1 (sd)

[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  N   = TVN
  MTT = TVMTT
  CENTRAL = TVX

[structural_model]
  pk one_cpt_transit(cl=CL, v=V, n=N, mtt=MTT)

[error_model]
  DV ~ proportional(EPS1)
";
    let model = crate::parser::model_parser::parse_model_string(src).expect("the primary parses");
    let warning = model
        .parse_warnings
        .iter()
        .find(|w| w.contains("ODE equivalent could not be built"))
        .unwrap_or_else(|| {
            panic!("the declined twin must warn; warnings: {:?}", model.parse_warnings)
        });
    assert_eq!(super::parse_warning_to_code(warning), "W_ABSORPTION_TWIN_DECLINED");
}

/// The pre-existing arms and the catch-all, so the chain's ordering is pinned
/// rather than only its newest arm.
#[test]
fn parse_warning_codes_cover_their_arms_and_fall_through() {
    use super::parse_warning_to_code;
    assert_eq!(
        parse_warning_to_code("`TVX` is declared in [parameters] but not referenced anywhere"),
        "W_UNUSED_PARAM"
    );
    assert_eq!(
        parse_warning_to_code(
            "[derived] name `WT` shadows a covariate (W_DERIVED_COVARIATE_SHADOW)"
        ),
        "W_DERIVED_COVARIATE_SHADOW"
    );
    assert_eq!(
        parse_warning_to_code("[derived] `AUC`: step= ignored (W_DERIVED_STEP_IGNORED)"),
        "W_DERIVED_STEP_IGNORED"
    );
    assert_eq!(
        parse_warning_to_code("[derived] `A`: reads `CMT` … (W_DERIVED_GRID_CMT_NAN)"),
        "W_DERIVED_GRID_CMT_NAN"
    );
    assert_eq!(parse_warning_to_code("some unrelated parse-time note"), "W_PARSE");
}

// ── #1001: single-endpoint sigma order ──────────────────────────────────────
//
// These two run the *parser* and feed it its own error string, rather than
// asserting a hand-written literal: the mapping keys off a prose substring that
// is split across a `\` line continuation at the emitting site in
// `build_error_spec`, so a copy pasted here could agree with itself while
// disagreeing with what the parser actually emits. Re-wrapping the message
// breaks the mapping, and these are what fail.

/// A mis-ordered single-endpoint `[error_model]` earns its own code, so a
/// consumer can offer the (mechanical) reorder without matching prose.
#[test]
fn sigma_order_mismatch_maps_to_its_own_code() {
    let parsed = crate::parser::model_parser::parse_full_model(
        "
[parameters]
  theta TVCL(0.2)
  theta TVV(10.0)
  omega ETA_CL ~ 0.09
  sigma S_BIG ~ 2.0 (sd)
  sigma S_SMALL ~ 0.05 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(S_SMALL)
",
    );
    let err = match parsed {
        Ok(_) => panic!("a mis-ordered single-endpoint [error_model] must be rejected"),
        Err(e) => e,
    };
    let d = parse_error_to_diagnostic(&err);
    assert_eq!(d.code, "E_SIGMA_ORDER_MISMATCH", "{err}");
    // The message already opens with `[error_model] `, and the renderer prefixes
    // whatever block it is given — setting both would print it twice.
    assert!(d.block.is_none(), "{:?}", d.block);
}

/// A *repeated* argument is deliberately not the same code: no reordering can
/// fix it, so it must not reach a consumer as the reorder-shaped
/// `E_SIGMA_ORDER_MISMATCH`. Pins the split, which is the whole reason the two
/// messages are worded differently.
#[test]
fn repeated_sigma_argument_is_not_coded_as_an_order_mismatch() {
    let parsed = crate::parser::model_parser::parse_full_model(
        "
[parameters]
  theta TVCL(0.2)
  theta TVV(10.0)
  omega ETA_CL ~ 0.09
  sigma S_A ~ 0.05 (sd)
  sigma S_B ~ 1.0 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ combined(S_A, S_A)
",
    );
    let err = match parsed {
        Ok(_) => panic!("a repeated sigma argument must be rejected"),
        Err(e) => e,
    };
    let d = parse_error_to_diagnostic(&err);
    assert_eq!(d.code, "E_PARSE", "{err}");
}

/// `E_BLOCK_VARIANCE_ONLY` keys on the message's own head, never on the quoted
/// user line (#1388 review round 3 #9).
///
/// The sentinel used to be a substring of the whole message, which quotes the
/// offending line, so an unrecognized line whose *text* read `is variance-only`
/// was raised to the block-tag code and handed a "delete the tag" suggestion for
/// a tag it did not have. The control row is the real block tag, through the
/// same `parse_full_model` path, so a sentinel that stops matching at all
/// reddens too.
///
/// Reddens if the mapping goes back to `err.contains("is variance-only")`.
#[test]
fn a_quoted_line_cannot_claim_the_block_variance_only_code() {
    let model = |omega_line: &str| {
        format!(
            "
[parameters]
  theta TVCL(0.2)
  theta TVV(10.0)
  block_omega (ETA_CL, ETA_V) = [0.09, 0.02, 0.04]
  {omega_line}
  sigma S_A ~ 0.05 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV * exp(ETA_V + ETA_KA)
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(S_A)
"
        )
    };
    let err_for = |omega_line: &str| match crate::parser::model_parser::parse_full_model(&model(
        omega_line,
    )) {
        Ok(_) => panic!("`{omega_line}` must be rejected"),
        Err(e) => e,
    };

    for line in [
        "omega ETA_KA ~ 0.30 is variance-only",
        "omega ETA_KA ~ 0.30 `block_omega` is variance-only — the scale tag `(sd)`",
    ] {
        let err = err_for(line);
        let d = parse_error_to_diagnostic(&err);
        assert_eq!(d.code, "E_PARSE", "`{line}` has no block tag: {err}");
        assert!(d.suggestion.is_none(), "`{line}`: {:?}", d.suggestion);
    }

    // The control: a real tag on the real block still gets the code, and the
    // `(sd)` repair.
    let parsed = crate::parser::model_parser::parse_full_model(
        &model("omega ETA_KA ~ 0.30").replace("0.04]", "0.04] (sd)"),
    );
    let err = match parsed {
        Ok(_) => panic!("a scale tag on a block must be rejected"),
        Err(e) => e,
    };
    let d = parse_error_to_diagnostic(&err);
    assert_eq!(d.code, "E_BLOCK_VARIANCE_ONLY", "{err}");
    assert!(
        d.suggestion.as_deref().is_some_and(|s| s.contains("square each SD")),
        "{:?}",
        d.suggestion
    );
}

/// `ferx check` reports a dropped `0 FIX` placeholder under its own code, `W_ZERO_FIX_ETA_DROPPED`
/// (#3150), and the same model written without the placeholder reports nothing of the kind.
#[test]
fn check_reports_a_dropped_zero_fix_placeholder() {
    use std::io::Write;
    let codes = |placeholder: &str| {
        let src = format!(
            "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(12.0, 1.0, 500.0)\n  \
             omega ETA_CL ~ 0.15\n{placeholder}  sigma PROP ~ 0.1 (sd)\n[individual_parameters]\n  \
             CL = TVCL * exp(ETA_CL{})\n  V = TVV\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\
             [error_model]\n  DV ~ proportional(PROP)\n",
            if placeholder.is_empty() { "" } else { " + ETA_Z" }
        );
        let mut f = tempfile::Builder::new().suffix(".ferx").tempfile().unwrap();
        f.write_all(src.as_bytes()).unwrap();
        let report = crate::api::validate_model_file(f.path().to_str().unwrap(), None);
        report.diagnostics.into_iter().map(|d| (d.code, d.severity)).collect::<Vec<_>>()
    };
    let with = codes("  omega ETA_Z ~ 0.0 FIX\n");
    assert!(
        with.iter().any(|(c, s)| c == "W_ZERO_FIX_ETA_DROPPED" && *s == crate::Severity::Warning),
        "{with:?}"
    );
    let without = codes("");
    assert!(!without.iter().any(|(c, _)| c == "W_ZERO_FIX_ETA_DROPPED"), "{without:?}");
}

/// A `0 FIX` placeholder that carries a `prior(...)` is not removed (#3201 review r3): the prior
/// on a fixed parameter reaches the prior checks and is refused as `E_PRIOR_UNRESOLVED`, for a κ
/// next to a live one and for an η alike, instead of vanishing with the declaration. The same
/// placeholders without the prior are dropped. Mutation: drop the prior condition from the pass
/// and both rows report only `W_ZERO_FIX_ETA_DROPPED`.
#[test]
fn check_refuses_a_prior_on_a_zero_fix_placeholder_instead_of_dropping_it() {
    use std::io::Write;
    let codes = |placeholder: &str| {
        let src = format!(
            "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(12.0, 1.0, 500.0)\n  \
             omega ETA_CL ~ 0.15\n  kappa KAPPA_CL ~ 0.01\n{placeholder}  sigma PROP ~ 0.1 (sd)\n\
             [individual_parameters]\n  CL = TVCL * exp(ETA_CL + KAPPA_CL + Z)\n  V = TVV\n\
             [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\
             [error_model]\n  DV ~ proportional(PROP)\n[fit_options]\n  iov_column = OCC\n",
        );
        let mut f = tempfile::Builder::new().suffix(".ferx").tempfile().unwrap();
        f.write_all(src.as_bytes()).unwrap();
        let report = crate::api::validate_model_file(f.path().to_str().unwrap(), None);
        report.diagnostics.into_iter().map(|d| d.code).collect::<Vec<_>>()
    };
    for kind in ["kappa", "omega"] {
        let with = codes(&format!("  {kind} Z ~ 0.0 FIX prior(0.1, rse = 20%)\n"));
        assert!(with.iter().any(|c| c == "E_PRIOR_UNRESOLVED"), "{kind}: {with:?}");
        assert!(!with.iter().any(|c| c == "W_ZERO_FIX_ETA_DROPPED"), "{kind}: {with:?}");
        let without = codes(&format!("  {kind} Z ~ 0.0 FIX\n"));
        assert!(without.iter().any(|c| c == "W_ZERO_FIX_ETA_DROPPED"), "{kind}: {without:?}");
        assert!(!without.iter().any(|c| c == "E_PRIOR_UNRESOLVED"), "{kind}: {without:?}");
    }
}

/// #3533: `theta TVCL` beside `theta tvcl` reports `E_PARAMETERS_CASE_TWINS` on block
/// `parameters`, the code stripped from the message. Dies under: the prefix dropped
/// from `parse_error_to_diagnostic`'s list (the code reads `E_PARSE`).
#[test]
fn parameter_case_twins_map_to_their_code() {
    let model = "[parameters]\n  theta TVCL(0.2)\n  theta tvcl(0.3)\n  omega ETA_CL ~ 0.09\n  \
                 sigma PROP_ERR ~ 0.02\n\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
                 V = tvcl\n\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\n\
                 [error_model]\n  DV ~ proportional(PROP_ERR)\n";
    let err = match crate::parser::model_parser::parse_full_model(model) {
        Ok(_) => panic!("case-twin θ names must be refused"),
        Err(e) => e,
    };
    let d = parse_error_to_diagnostic(&err);
    assert_eq!(d.code, "E_PARAMETERS_CASE_TWINS", "{err}");
    assert_eq!(d.block.as_deref(), Some("parameters"));
    assert!(d.message.starts_with("[parameters] declares theta `TVCL`"), "{}", d.message);
}
