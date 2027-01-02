//! Unit tests for `ferx-core::edit` (#1176).
//!
//! Every [`ModelEdit`] variant is pinned twice: once on the text it renders,
//! here, and once on the *fit* it produces, in
//! `tests/model_edit_equivalence.rs`. The rendered-text assertion is the one
//! that localises a defect (it says which character moved); the fit assertion
//! is the one that says the edited model is the model the user would have
//! written by hand.

use super::*;
use crate::types::{CovariateForm, CovariateOp, CovariateStat};

/// The model every edit test starts from: one-compartment oral, three θ, three
/// η, a proportional error model — deliberately comment- and alignment-heavy,
/// so an edit that reflows the file fails loudly.
const BASE: &str = "\
# One-compartment oral PK model
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)

  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.30

  sigma PROP_ERR ~ 0.02 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[covariates]
  WT continuous

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method     = foce
  maxiter    = 300
";

/// The two-compartment model the narrowing tests start from. `SetStructural`
/// to `one_cpt_oral` must take `Q`, `V2`, `TVQ`, `TVV2`, `ETA_Q` and `ETA_V2`
/// with it.
const TWO_CPT: &str = "\
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV1(40.0, 1.0, 500.0)
  theta TVQ(8.0, 0.1, 100.0)
  theta TVV2(80.0, 1.0, 500.0)
  theta TVKA(1.0, 0.01, 10.0)
  omega ETA_CL ~ 0.15
  omega ETA_V1 ~ 0.15
  omega ETA_Q  ~ 0.08
  omega ETA_V2 ~ 0.08
  omega ETA_KA ~ 0.20
  sigma PROP_ERR ~ 0.04 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V1 = TVV1 * exp(ETA_V1)
  Q  = TVQ  * exp(ETA_Q)
  V2 = TVV2 * exp(ETA_V2)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk two_cpt_oral(cl=CL, v1=V1, q=Q, v2=V2, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)
";

/// Narrow a two-compartment model to `one_cpt_oral` — the edit every pruning
/// test is about.
fn narrow_to_one_cpt() -> ModelEdit<'static> {
    ModelEdit::SetStructural(StructuralSpec::new(
        "one_cpt_oral",
        vec![("cl".into(), "CL".into()), ("v".into(), "V1".into()), ("ka".into(), "KA".into())],
        vec![],
    ))
}

/// [`BASE`] with `ETA_CL` and `ETA_V` blocked, written over several lines the
/// way `examples/warfarin_frem.ferx` writes its block.
fn multi_line_block_base() -> String {
    BASE.replace("  omega ETA_CL ~ 0.09\n", "").replace(
        "  omega ETA_V  ~ 0.04\n",
        "  block_omega (ETA_CL, ETA_V) = [\n    0.09,\n    0.006, 0.04\n  ]\n",
    )
}

fn base() -> ModelText {
    ModelText::parse(BASE).expect("the base model must parse")
}

fn apply(text: &mut ModelText, edit: ModelEdit<'_>) {
    text.apply(edit).expect("edit must apply");
}

// ── ModelText: the round-trip that makes everything else safe ───────────────

#[test]
fn render_is_byte_identical_when_unedited() {
    assert_eq!(base().render(), BASE);
}

#[test]
fn render_preserves_crlf_and_a_missing_final_newline() {
    let src = "[parameters]\r\n  theta TVCL(1.0)\r\n\r\n[structural_model]\r\n  pk one_cpt_iv(cl=CL, v=V)";
    assert_eq!(ModelText::parse(src).unwrap().render(), src);
}

#[test]
fn a_source_with_no_block_header_is_rejected() {
    let err = ModelText::parse("theta TVCL(1.0)\n").unwrap_err();
    assert!(err.contains("no `[block]` header"), "{err}");
}

#[test]
fn block_headers_are_found_through_comments_and_case() {
    let text = ModelText::parse("[Parameters]   # the block\n  theta TVCL(1.0)\n").unwrap();
    assert_eq!(text.block_names(), vec!["parameters".to_string()]);
    assert_eq!(text.block_lines("parameters"), vec!["theta TVCL(1.0)"]);
}

#[test]
fn a_bracketed_expression_is_not_mistaken_for_a_block_header() {
    // `states=[central]` sits inside a line; only a whole-line `[name]` opens a
    // block. Getting this wrong would put every ODE line in a phantom block.
    let src = "[structural_model]\n  ode(obs_cmt=1, states=[central])\n";
    let text = ModelText::parse(src).unwrap();
    assert_eq!(text.block_names(), vec!["structural_model".to_string()]);
}

#[test]
fn appending_to_the_last_block_does_not_glue_onto_a_missing_final_newline() {
    // `[fit_options]` is very often the block that ends the file, and a file
    // may end without a terminator — appending straight after that line would
    // render `method = focei  seed = 1` as one line.
    let src = "[parameters]\n  theta TVCL(1.0)\n\n[fit_options]\n  method = focei";
    let mut text = ModelText::parse(src).unwrap();
    apply(&mut text, ModelEdit::SetFitOption { key: "seed".into(), value: "1".into() });
    assert_eq!(
        text.render(),
        "[parameters]\n  theta TVCL(1.0)\n\n[fit_options]\n  method = focei\n  seed = 1\n"
    );
}

// ── canonical_hash ─────────────────────────────────────────────────────────

#[test]
fn canonical_hash_ignores_comments_blank_lines_and_spacing() {
    let reflowed = "\
[parameters]

    # a different comment entirely
    theta TVCL(0.2,0.001,10.0)
    theta TVV(10.0, 0.1, 500.0)
    theta TVKA(1.5, 0.01, 50.0)
    omega ETA_CL~0.09
    omega ETA_V ~ 0.04
    omega ETA_KA ~ 0.30
    sigma PROP_ERR ~ 0.02 (sd)
[INDIVIDUAL_PARAMETERS]
    CL = TVCL*exp(ETA_CL)
    V = TVV*exp(ETA_V)
    KA = TVKA*exp(ETA_KA)
[structural_model]
    pk one_cpt_oral(cl=CL, v=V, ka=KA)
[covariates]
    WT continuous
[error_model]
    DV ~ proportional(PROP_ERR)
[fit_options]
    method = foce
    maxiter = 300
";
    assert_eq!(base().canonical_hash(), ModelText::parse(reflowed).unwrap().canonical_hash());
}

#[test]
fn canonical_hash_changes_for_every_semantic_edit() {
    let base_hash = base().canonical_hash();
    let mut seen = std::collections::HashSet::new();
    seen.insert(base_hash);

    let edits: Vec<ModelEdit<'static>> = vec![
        ModelEdit::DropIiv { param: "KA".into() },
        ModelEdit::SetFitOption { key: "maxiter".into(), value: "301".into() },
        ModelEdit::SetOmegaBlock(vec!["ETA_CL".into(), "ETA_V".into()]),
        ModelEdit::AddCovariateRelation(Relation {
            parameter: "CL".into(),
            covariate: "WT".into(),
            form: CovariateForm::Power,
            op: CovariateOp::Multiply,
            center: Some(CovariateStat::Literal(70.0)),
            fix: None,
            thetas: vec![],
        }),
    ];
    for edit in edits {
        let mut text = base();
        apply(&mut text, edit);
        assert!(
            seen.insert(text.canonical_hash()),
            "an edit left the canonical hash unchanged:\n{}",
            text.canonical_form()
        );
    }
}

#[test]
fn canonical_form_keeps_a_space_between_two_words() {
    // `theta TVCL` must not collapse to `thetaTVCL`, or a declaration and a
    // typo'd identifier would hash alike.
    let text = ModelText::parse("[parameters]\n  theta   TVCL( 1.0 , 0.1 )\n").unwrap();
    assert_eq!(text.canonical_form(), "[parameters]\ntheta TVCL(1.0,0.1)\n");
}

#[test]
fn canonical_hash_keeps_the_bytes_inside_a_quoted_value() {
    // Whitespace inside quotes is content, not spacing: these name two
    // different files, and one canonical form for both would have the fit
    // cache answer one candidate with the other's result.
    let spaced = ModelText::parse("[data]\n  path = \"cohort / A.csv\"\n").unwrap();
    let tight = ModelText::parse("[data]\n  path = \"cohort/A.csv\"\n").unwrap();
    assert_ne!(spaced.canonical_hash(), tight.canonical_hash());
    // Spacing *outside* the quotes still normalises away.
    let reflowed = ModelText::parse("[data]\n  path=\"cohort / A.csv\"\n").unwrap();
    assert_eq!(spaced.canonical_hash(), reflowed.canonical_hash());
}

#[test]
fn canonical_hash_keeps_a_comment_marker_inside_a_quoted_value() {
    // `squeeze` copies a quoted string byte for byte, but it never sees one
    // that `code_of` already cut: a naive "cut at the first `#` or `//`" ends
    // both of these at `path = "s3:`, and the search then fits one candidate
    // and reports its criterion for the other under `duplicate_of`.
    for (a, b) in [
        ("\"s3://bucket/a.csv\"", "\"s3://bucket/b.csv\""),
        ("\"cohort#A.csv\"", "\"cohort#B.csv\""),
        ("'s3://bucket/a.csv'", "'s3://bucket/b.csv'"),
    ] {
        let one = ModelText::parse(&format!("[data]\n  path = {a}\n")).unwrap();
        let two = ModelText::parse(&format!("[data]\n  path = {b}\n")).unwrap();
        assert_ne!(
            one.canonical_hash(),
            two.canonical_hash(),
            "`{a}` and `{b}` canonicalised alike:\n{}",
            one.canonical_form()
        );
        // And the straddle the pair exists to test: the marker must actually be
        // past the opening quote, or both spellings survive a naive cut too.
        assert!(a.find("//").or_else(|| a.find('#')).unwrap() > 0);
    }
}

#[test]
fn code_of_still_strips_a_comment_that_follows_a_quoted_value() {
    // The quote closes before the marker, so the marker is a comment again —
    // otherwise the fix would trade a wrong hash for an uncommentable line.
    let with = ModelText::parse("[data]\n  path = \"a.csv\"  # the cohort\n").unwrap();
    let without = ModelText::parse("[data]\n  path = \"a.csv\"\n").unwrap();
    assert_eq!(with.canonical_hash(), without.canonical_hash());
    let slashes = ModelText::parse("[data]\n  path = \"a.csv\"  // the cohort\n").unwrap();
    assert_eq!(slashes.canonical_hash(), without.canonical_hash());
}

// ── SetFitOption ───────────────────────────────────────────────────────────

#[test]
fn set_fit_option_replaces_a_value_and_keeps_the_alignment() {
    let mut text = base();
    apply(&mut text, ModelEdit::SetFitOption { key: "method".into(), value: "focei".into() });
    assert!(text.render().contains("  method     = focei\n"), "{}", text.render());
}

#[test]
fn set_fit_option_appends_an_absent_key() {
    let mut text = base();
    apply(&mut text, ModelEdit::SetFitOption { key: "gradient".into(), value: "fd".into() });
    assert_eq!(
        text.block_lines("fit_options"),
        vec!["method     = foce", "maxiter    = 300", "gradient = fd"]
    );
}

#[test]
fn set_fit_option_creates_the_block_when_it_is_missing() {
    let mut text = ModelText::parse("[parameters]\n  theta TVCL(1.0)\n").unwrap();
    apply(&mut text, ModelEdit::SetFitOption { key: "method".into(), value: "focei".into() });
    assert_eq!(
        text.render(),
        "[parameters]\n  theta TVCL(1.0)\n\n[fit_options]\n  method = focei\n"
    );
}

#[test]
fn set_fit_option_refuses_a_comment_marker() {
    // `code_of` strips the comment before the parser sees the line, so an
    // option written with one would read back truncated.
    for value in ["1 # nope", "1 // nope"] {
        let err = base()
            .apply(ModelEdit::SetFitOption { key: "seed".into(), value: value.into() })
            .unwrap_err();
        assert!(err.contains("comment marker"), "{err}");
    }
}

// ── AddIiv / DropIiv ───────────────────────────────────────────────────────

#[test]
fn drop_iiv_removes_the_factor_and_the_omega_line() {
    let mut text = base();
    apply(&mut text, ModelEdit::DropIiv { param: "KA".into() });
    assert!(text.block_lines("individual_parameters").contains(&"KA = TVKA".to_string()));
    assert!(!text.render().contains("ETA_KA"));
    // …and nothing else moved.
    assert!(text.render().contains("  CL = TVCL * exp(ETA_CL)\n"));
    assert!(text.render().contains("  omega ETA_V  ~ 0.04\n"));
}

#[test]
fn add_iiv_is_the_inverse_of_drop_iiv() {
    let mut text = base();
    apply(&mut text, ModelEdit::DropIiv { param: "KA".into() });
    apply(
        &mut text,
        ModelEdit::AddIiv {
            param: "KA".into(),
            form: IivForm::Exponential { eta: "ETA_KA".into(), variance: 0.30 },
        },
    );
    // The η comes back at the end of [parameters] rather than in its original
    // slot, so the files differ — but the *model* is the same one.
    assert!(text
        .block_lines("individual_parameters")
        .contains(&"KA = TVKA * exp(ETA_KA)".to_string()));
    assert!(text.block_lines("parameters").contains(&"omega ETA_KA ~ 0.3".to_string()));
}

#[test]
fn add_iiv_rejects_a_parameter_that_already_has_one() {
    let err = base()
        .apply(ModelEdit::AddIiv {
            param: "CL".into(),
            form: IivForm::Exponential { eta: "ETA_CL2".into(), variance: 0.1 },
        })
        .unwrap_err();
    assert!(err.contains("already carries the random effect `ETA_CL`"), "{err}");
}

#[test]
fn drop_iiv_on_a_non_canonical_expression_is_a_hard_error_naming_the_parameter() {
    let src = BASE.replace("  CL = TVCL * exp(ETA_CL)", "  CL = TVCL * (1 + ETA_CL) + 0.5");
    let err = ModelText::parse(&src)
        .unwrap()
        .apply(ModelEdit::DropIiv { param: "CL".into() })
        .unwrap_err();
    assert!(err.contains("`CL ="), "{err}");
    assert!(err.contains("canonical form"), "{err}");
}

#[test]
fn drop_iiv_shrinks_a_block_omega_around_the_survivors() {
    // Pharmpy's `remove_iiv` on a joint distribution drops the row and
    // column; the same rewrite the pruner applies (`shrink_block`).
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetOmegaBlock(vec!["ETA_CL".into(), "ETA_V".into(), "ETA_KA".into()]),
    );
    apply(&mut text, ModelEdit::DropIiv { param: "V".into() });
    let params = text.block_lines("parameters");
    assert!(
        params
            .contains(&"block_omega (ETA_CL, ETA_KA) = [0.09, 0.016431676725155, 0.3]".to_string()),
        "{params:?}"
    );
    assert!(!text.render().contains("ETA_V"));
    // Down to one survivor: a diagonal declaration again.
    apply(&mut text, ModelEdit::DropIiv { param: "KA".into() });
    let params = text.block_lines("parameters");
    assert!(params.contains(&"omega ETA_CL ~ 0.09".to_string()), "{params:?}");
    assert!(!text.render().contains("block_omega"));
}

#[test]
fn split_omega_block_returns_each_eta_to_its_own_line() {
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetOmegaBlock(vec!["ETA_CL".into(), "ETA_V".into(), "ETA_KA".into()]),
    );
    // One out: the other two stay blocked, the leaver is diagonal at its
    // block variance.
    apply(&mut text, ModelEdit::SplitOmegaBlock(vec!["ETA_V".into()]));
    let params = text.block_lines("parameters");
    assert!(
        params
            .contains(&"block_omega (ETA_CL, ETA_KA) = [0.09, 0.016431676725155, 0.3]".to_string()),
        "{params:?}"
    );
    assert!(params.contains(&"omega ETA_V ~ 0.04".to_string()), "{params:?}");
    // Every remaining member out: no block is left, and an already-diagonal
    // name is left as it is.
    apply(
        &mut text,
        ModelEdit::SplitOmegaBlock(vec!["ETA_CL".into(), "ETA_KA".into(), "ETA_V".into()]),
    );
    let params = text.block_lines("parameters");
    assert!(!text.render().contains("block_omega"));
    assert!(params.contains(&"omega ETA_CL ~ 0.09".to_string()), "{params:?}");
    assert!(params.contains(&"omega ETA_KA ~ 0.3".to_string()), "{params:?}");
    // The model still reads back as three diagonal η.
    let v = VariabilityText::read(&text).unwrap();
    assert_eq!(v.omegas.len(), 3);
    assert!(v.omega_blocks.is_empty());
    let err = text.apply(ModelEdit::SplitOmegaBlock(vec!["ETA_NOPE".into()])).unwrap_err();
    assert!(err.contains("ETA_NOPE"), "{err}");
}

#[test]
fn a_rejected_edit_leaves_the_text_untouched() {
    let mut text = base();
    let before = text.render();
    assert!(text.apply(ModelEdit::DropIiv { param: "NOPE".into() }).is_err());
    assert_eq!(text.render(), before);
}

#[test]
fn add_iiv_refuses_an_eta_a_block_omega_already_declares() {
    // The duplicate guard reads `omega NAME ~ …`, which does not match a
    // `block_omega` line — without a second look the same η is declared twice.
    let mut text = base();
    apply(&mut text, ModelEdit::SetOmegaBlock(vec!["ETA_CL".into(), "ETA_V".into()]));
    apply(&mut text, ModelEdit::DropIiv { param: "KA".into() });
    let err = text
        .apply(ModelEdit::AddIiv {
            param: "KA".into(),
            form: IivForm::Exponential { eta: "ETA_CL".into(), variance: 0.1 },
        })
        .unwrap_err();
    assert!(err.contains("already declared by `block_omega"), "{err}");
}

#[test]
fn add_iiv_tells_a_float_exponent_from_an_identifier_that_ends_in_e() {
    // `TVCL_BASE-1` is a difference, not a product: appending `* exp(η)` to it
    // re-associates the arithmetic silently. Reading one character back turns
    // the `E` into a float exponent and lets exactly that through.
    let src = BASE.replace("CL = TVCL * exp(ETA_CL)", "CL = TVCL_BASE-1");
    let err = ModelText::parse(&src)
        .unwrap()
        .apply(ModelEdit::AddIiv {
            param: "CL".into(),
            form: IivForm::Exponential { eta: "ETA_X".into(), variance: 0.1 },
        })
        .unwrap_err();
    assert!(err.contains("not a top-level product"), "{err}");

    // A real exponent is still part of the number.
    let src = BASE.replace("CL = TVCL * exp(ETA_CL)", "CL = TVCL * 1e-5");
    let mut text = ModelText::parse(&src).unwrap();
    apply(
        &mut text,
        ModelEdit::AddIiv {
            param: "CL".into(),
            form: IivForm::Exponential { eta: "ETA_X".into(), variance: 0.1 },
        },
    );
    assert!(
        text.block_lines("individual_parameters")
            .contains(&"CL = TVCL * 1e-5 * exp(ETA_X)".to_string()),
        "{:?}",
        text.block_lines("individual_parameters")
    );
}

#[test]
fn drop_iiv_keeps_an_omega_a_second_parameter_still_uses() {
    // Two parameters may legally share one η. Dropping it from `CL` must not
    // take the declaration with it, or `V` is left reading a random effect the
    // model never declares.
    let src = BASE
        .replace("V  = TVV  * exp(ETA_V)", "V  = TVV  * exp(ETA_CL)")
        .replace("  omega ETA_V  ~ 0.04\n", "");
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, ModelEdit::DropIiv { param: "CL".into() });
    let params = text.block_lines("parameters");
    assert!(params.contains(&"omega ETA_CL ~ 0.09".to_string()), "{params:?}");
    let indiv = text.block_lines("individual_parameters");
    assert!(indiv.contains(&"CL = TVCL".to_string()), "{indiv:?}");
    assert!(indiv.contains(&"V  = TVV  * exp(ETA_CL)".to_string()), "{indiv:?}");
    // The last user of the η does take the declaration with it.
    apply(&mut text, ModelEdit::DropIiv { param: "V".into() });
    assert!(
        !text.block_lines("parameters").iter().any(|l| l.contains("ETA_CL")),
        "{:?}",
        text.block_lines("parameters")
    );
}

#[test]
fn a_multi_line_block_omega_is_one_declaration_to_the_duplicate_guards() {
    // `examples/warfarin_frem.ferx` writes its block over seven lines, and the
    // parser rejoins it before matching. An editor reading physical lines sees
    // no `block_omega` at all.
    let mut text = ModelText::parse(&multi_line_block_base()).unwrap();
    let mut dropped = text.clone();
    dropped.apply(ModelEdit::DropIiv { param: "CL".into() }).unwrap();
    assert!(
        dropped.block_lines("parameters").contains(&"omega ETA_V ~ 0.04".to_string()),
        "{:?}",
        dropped.block_lines("parameters")
    );
    assert!(!dropped.render().contains("block_omega"));
    let err = text
        .apply(ModelEdit::AddIiv {
            param: "KA".into(),
            form: IivForm::Exponential { eta: "ETA_V".into(), variance: 0.1 },
        })
        .unwrap_err();
    assert!(err.contains("already declared by `block_omega"), "{err}");
}

/// The editor folds an own-line `FIX` or scale tag exactly where the parser
/// does (#1388 review round 3 #10).
///
/// `logical_lines` kept a private copy of the fold — `FIX` only, keyed on the
/// previous line containing `]` — under a comment saying it folded "exactly as
/// `join_bracketed_lines`". The parser had since moved to the block keyword and
/// learned scale tags, so the two disagreed on both rows below. Both are
/// invalid input, but an editor that addresses a different line than the
/// parser reads rewrites the wrong one.
///
/// Reddens if `logical_lines` goes back to its own predicate: the level-block
/// `FIX` folds onto the theta, and the `(sd)` stays a separate line.
#[test]
fn logical_lines_fold_an_own_line_tag_the_way_the_parser_does() {
    let src = "[parameters]\n  theta PLACEBO[3](0.1, -1.0, 1.0)\n  FIX\n  \
               block_omega (ETA_CL, ETA_V) = [\n    0.09,\n    0.02, 0.04\n  ]\n  (sd)\n";
    let text = ModelText::parse(src).unwrap();
    assert_eq!(
        text.block_lines("parameters"),
        vec![
            "theta PLACEBO[3](0.1, -1.0, 1.0)".to_string(),
            "FIX".to_string(),
            "block_omega (ETA_CL, ETA_V) = [ 0.09, 0.02, 0.04 ] (sd)".to_string(),
        ]
    );
}

// ── SetOmegaBlock ──────────────────────────────────────────────────────────

#[test]
fn set_omega_block_replaces_the_diagonal_declarations_in_place() {
    let mut text = base();
    apply(&mut text, ModelEdit::SetOmegaBlock(vec!["ETA_CL".into(), "ETA_V".into()]));
    let params = text.block_lines("parameters");
    // 0.1 × sqrt(0.09 × 0.04) = 0.006.
    assert!(
        params.contains(&"block_omega (ETA_CL, ETA_V) = [0.09, 0.006, 0.04]".to_string()),
        "{params:?}"
    );
    assert!(!params.iter().any(|l| l.starts_with("omega ETA_CL")));
    assert!(!params.iter().any(|l| l.starts_with("omega ETA_V ")));
    // The η that was not blocked is untouched.
    assert!(params.contains(&"omega ETA_KA ~ 0.30".to_string()));
}

#[test]
fn set_omega_block_reads_an_sd_declaration_on_its_own_scale() {
    let src = BASE.replace("omega ETA_CL ~ 0.09", "omega ETA_CL ~ 0.3 (sd)");
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, ModelEdit::SetOmegaBlock(vec!["ETA_CL".into(), "ETA_V".into()]));
    assert!(
        text.block_lines("parameters")
            .contains(&"block_omega (ETA_CL, ETA_V) = [0.09, 0.006, 0.04]".to_string()),
        "{:?}",
        text.block_lines("parameters")
    );
}

#[test]
fn set_omega_block_rejects_a_single_eta_and_an_unknown_one() {
    assert!(base()
        .apply(ModelEdit::SetOmegaBlock(vec!["ETA_CL".into()]))
        .unwrap_err()
        .contains("at least two"));
    assert!(base()
        .apply(ModelEdit::SetOmegaBlock(vec!["ETA_CL".into(), "ETA_NOPE".into()]))
        .unwrap_err()
        .contains("no `omega ETA_NOPE"));
}

#[test]
fn set_omega_block_lists_the_eta_in_declaration_order() {
    // The block takes the place of the *first* declaration, so writing the η
    // in the caller's order would permute the omega matrix against the
    // `eta_names` the model had before the edit.
    let mut text = base();
    apply(&mut text, ModelEdit::SetOmegaBlock(vec!["ETA_V".into(), "ETA_CL".into()]));
    assert!(
        text.block_lines("parameters")
            .contains(&"block_omega (ETA_CL, ETA_V) = [0.09, 0.006, 0.04]".to_string()),
        "{:?}",
        text.block_lines("parameters")
    );
}

#[test]
fn set_omega_block_carries_fix_and_refuses_a_mixed_block() {
    // `FIX` is a block-level flag. Dropping it silently would turn two fixed
    // variances into estimated ones — a different model, with two parameters
    // the search does not know it added.
    let src = BASE
        .replace("omega ETA_CL ~ 0.09", "omega ETA_CL ~ 0.09 FIX")
        .replace("omega ETA_V  ~ 0.04", "omega ETA_V  ~ 0.04 FIX");
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, ModelEdit::SetOmegaBlock(vec!["ETA_CL".into(), "ETA_V".into()]));
    assert!(
        text.block_lines("parameters")
            .contains(&"block_omega (ETA_CL, ETA_V) = [0.09, 0.006, 0.04] FIX".to_string()),
        "{:?}",
        text.block_lines("parameters")
    );

    // One flag cannot say "fix these two and estimate that one".
    let src = BASE.replace("omega ETA_CL ~ 0.09", "omega ETA_CL ~ 0.09 FIX");
    let err = ModelText::parse(&src)
        .unwrap()
        .apply(ModelEdit::SetOmegaBlock(vec!["ETA_CL".into(), "ETA_V".into()]))
        .unwrap_err();
    assert!(err.contains("FIX"), "{err}");
    assert!(err.contains("ETA_V"), "{err}");
}

// ── [covariate_model] ──────────────────────────────────────────────────────

fn power_on_wt() -> Relation {
    Relation {
        parameter: "CL".into(),
        covariate: "WT".into(),
        form: CovariateForm::Power,
        op: CovariateOp::Multiply,
        center: Some(CovariateStat::Median),
        fix: None,
        thetas: vec![RelationTheta {
            name: "THETA_CL_WT".into(),
            init: 0.75,
            lower: 0.01,
            upper: 5.0,
        }],
    }
}

#[test]
fn add_covariate_relation_creates_the_block_and_writes_the_line() {
    let mut text = base();
    apply(&mut text, ModelEdit::AddCovariateRelation(power_on_wt()));
    assert_eq!(
        text.block_lines("covariate_model"),
        vec!["CL ~ WT power(center = median) => THETA_CL_WT(0.75, 0.01, 5.0)"]
    );
}

#[test]
fn relation_rendering_uses_the_keyword_each_form_actually_takes() {
    let mut hockey = power_on_wt();
    hockey.form = CovariateForm::Hockey;
    hockey.thetas.clear();
    assert_eq!(hockey.render(), "CL ~ WT hockey(breakpoint = median)");

    let mut categorical = power_on_wt();
    categorical.form = CovariateForm::Categorical;
    categorical.center = Some(CovariateStat::Mode);
    categorical.thetas.clear();
    assert_eq!(categorical.render(), "CL ~ WT categorical(ref = mode)");

    // #1312: `categorical2` centres on `ref` as well — rendering it with
    // `center` would be a parse error on the way back in.
    let mut categorical2 = power_on_wt();
    categorical2.form = CovariateForm::Categorical2;
    categorical2.center = Some(CovariateStat::Mode);
    categorical2.thetas.clear();
    assert_eq!(categorical2.render(), "CL ~ WT categorical2(ref = mode)");

    let mut none = power_on_wt();
    none.form = CovariateForm::None;
    none.thetas.clear();
    assert_eq!(none.render(), "CL ~ WT none");

    let mut expr = power_on_wt();
    expr.form = CovariateForm::Expr("(WT/70)^0.75".into());
    expr.thetas.clear();
    assert_eq!(expr.render(), "CL ~ WT expr(\"(WT/70)^0.75\")");

    let mut fixed = power_on_wt();
    fixed.fix = Some(0.75);
    fixed.thetas.clear();
    assert_eq!(fixed.render(), "CL ~ WT power(center = median, fix = 0.75)");
}

#[test]
fn adding_the_same_relation_twice_is_rejected() {
    let mut text = base();
    apply(&mut text, ModelEdit::AddCovariateRelation(power_on_wt()));
    let err = text.apply(ModelEdit::AddCovariateRelation(power_on_wt())).unwrap_err();
    assert!(err.contains("already declares `CL ~ WT`"), "{err}");
}

#[test]
fn drop_covariate_relation_removes_the_line_and_its_orphaned_theta() {
    let mut text = base();
    apply(&mut text, ModelEdit::AddCovariateRelation(power_on_wt()));
    // A θ the block would defer to, declared classically.
    apply(&mut text, ModelEdit::SetFitOption { key: "maxiter".into(), value: "1".into() });
    apply(&mut text, ModelEdit::DropCovariateRelation { param: "CL".into(), cov: "WT".into() });
    assert!(text.block_lines("covariate_model").is_empty());
    // The rest of the model is intact.
    assert!(text
        .block_lines("individual_parameters")
        .contains(&"CL = TVCL * exp(ETA_CL)".to_string()));
}

/// covsearch's backward step removes a whole relation rather than zeroing its
/// θ, so it is indifferent to which categorical form the relation carries
/// (#1312).
///
/// That is worth pinning rather than assuming, because the null moved with the
/// form: an elimination implemented as "set θ to 0" would be correct for
/// `categorical` and would leave a `categorical2` relation at a factor of
/// *zero*. `DropCovariateRelation` is keyed on the `(parameter, covariate)`
/// pair and deletes the line, which is why the new form needs no change there.
#[test]
fn dropping_a_categorical2_relation_removes_it_like_any_other() {
    let src = BASE
        .replace(
            "[covariates]\n  WT continuous",
            "[covariate_model]\n  CL ~ SEX categorical2(ref = mode)\n  V ~ WT power(center = \
             median)\n\n[covariates]\n  WT continuous\n  SEX categorical(levels = [0, 1])",
        )
        .replace(
            "  theta TVKA(1.5, 0.01, 50.0)",
            "  theta TVKA(1.5, 0.01, 50.0)\n  theta THETA_CL_SEX_1(0.999, 0.0, 6.0)\n  theta \
             THETA_V_WT(0.75, 0.01, 5.0)",
        );
    let mut text = ModelText::parse(&src).expect("the seeded model must parse");
    // Non-degeneracy: the relation and its θ are there to start with, so the
    // assertions below are not passing on an empty block.
    assert_eq!(text.block_lines("covariate_model").len(), 2);
    assert!(text.block_lines("parameters").iter().any(|l| l.contains("THETA_CL_SEX_1")));

    apply(&mut text, ModelEdit::DropCovariateRelation { param: "CL".into(), cov: "SEX".into() });

    // The line is gone — not neutralised by a `fix`, which for this form would
    // have to be `fix = 1` and not the `fix = 0` an offset form would take.
    assert_eq!(text.block_lines("covariate_model"), vec!["V ~ WT power(center = median)"]);
    let params = text.block_lines("parameters");
    assert!(
        !params.iter().any(|l| l.contains("THETA_CL_SEX_1")),
        "the orphaned θ must go with the relation: {params:?}"
    );
    // …and the other relation is untouched.
    assert!(params.iter().any(|l| l.starts_with("theta THETA_V_WT(")), "{params:?}");
}

#[test]
fn dropping_a_relation_that_is_not_there_names_the_pair() {
    let err = base()
        .apply(ModelEdit::DropCovariateRelation { param: "CL".into(), cov: "WT".into() })
        .unwrap_err();
    assert!(err.contains("no `CL ~ WT` relation"), "{err}");
}

#[test]
fn dropping_a_relation_prunes_only_its_own_generated_theta_family() {
    // `THETA_CL_WT2` starts with `THETA_CL_WT` but belongs to a different
    // covariate: a raw prefix test keeps it alive after its own relation is
    // dropped, and the candidate reports a parameter it never estimates.
    let src = BASE
        .replace(
            "[covariates]",
            "[covariate_model]\n  CL ~ WT power(center = median)\n  CL ~ WT2 power(center = \
             median)\n\n[covariates]",
        )
        .replace(
            "  theta TVKA(1.5, 0.01, 50.0)",
            "  theta TVKA(1.5, 0.01, 50.0)\n  theta THETA_CL_WT(0.75, 0.01, 5.0)\n  theta \
             THETA_CL_WT2(0.5, 0.01, 5.0)",
        );
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, ModelEdit::DropCovariateRelation { param: "CL".into(), cov: "WT2".into() });
    let params = text.block_lines("parameters");
    assert!(params.iter().any(|l| l.starts_with("theta THETA_CL_WT(")), "{params:?}");
    assert!(!params.iter().any(|l| l.contains("THETA_CL_WT2")), "{params:?}");
}

// ── SetStructural ──────────────────────────────────────────────────────────

#[test]
fn set_structural_widens_to_two_compartments_and_declares_the_new_parameters() {
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetStructural(StructuralSpec::new(
            "two_cpt_oral",
            vec![
                ("cl".into(), "CL".into()),
                ("v1".into(), "V".into()),
                ("q".into(), "Q".into()),
                ("v2".into(), "V2".into()),
                ("ka".into(), "KA".into()),
            ],
            vec![
                NewParameter {
                    name: "Q".into(),
                    theta: "TVQ".into(),
                    init: 2.0,
                    lower: 0.01,
                    upper: 100.0,
                    iiv: None,
                    fixed: false,
                },
                NewParameter {
                    name: "V2".into(),
                    theta: "TVV2".into(),
                    init: 20.0,
                    lower: 0.1,
                    upper: 500.0,
                    iiv: Some(("ETA_V2".into(), 0.1)),
                    fixed: false,
                },
            ],
        )),
    );
    assert_eq!(
        text.block_lines("structural_model"),
        vec!["pk two_cpt_oral(cl=CL, v1=V, q=Q, v2=V2, ka=KA)"]
    );
    let indiv = text.block_lines("individual_parameters");
    assert!(indiv.contains(&"Q = TVQ".to_string()), "{indiv:?}");
    assert!(indiv.contains(&"V2 = TVV2 * exp(ETA_V2)".to_string()), "{indiv:?}");
    let params = text.block_lines("parameters");
    assert!(params.contains(&"theta TVQ(2.0, 0.01, 100.0)".to_string()), "{params:?}");
    assert!(params.contains(&"theta TVV2(20.0, 0.1, 500.0)".to_string()), "{params:?}");
    assert!(params.contains(&"omega ETA_V2 ~ 0.1".to_string()), "{params:?}");
}

#[test]
fn set_structural_declares_a_fixed_new_parameter_with_fix() {
    // A structural constant stated as a parameter — modelsearch's
    // `TRANSITS(3)` (#1181) — so the count has a name the ODE twin can bind,
    // unlike a literal `n=3`. `SeedInits` skips `FIX` lines, so a later
    // carry-over cannot turn the constant into an estimate.
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetStructural(StructuralSpec::new(
            "one_cpt_transit",
            vec![
                ("cl".into(), "CL".into()),
                ("v".into(), "V".into()),
                ("n".into(), "NTR".into()),
                ("mtt".into(), "MTT".into()),
            ],
            vec![
                NewParameter {
                    name: "NTR".into(),
                    theta: "TVNTR".into(),
                    init: 3.0,
                    lower: 0.0,
                    upper: 64.0,
                    iiv: None,
                    fixed: true,
                },
                NewParameter {
                    name: "MTT".into(),
                    theta: "TVMTT".into(),
                    init: 0.5,
                    lower: 0.0,
                    upper: 100.0,
                    iiv: None,
                    fixed: false,
                },
            ],
        )),
    );
    let params = text.block_lines("parameters");
    assert!(params.contains(&"theta TVNTR(3.0, 0.0, 64.0) FIX".to_string()), "{params:?}");
    assert!(params.contains(&"theta TVMTT(0.5, 0.0, 100.0)".to_string()), "{params:?}");
    // The mutation this pins: dropping the `FIX` suffix makes the count a
    // free θ, which an evaluation would not notice but a fit would estimate.
    assert!(!params.iter().any(|l| l == "theta TVNTR(3.0, 0.0, 64.0)"));
}

#[test]
fn set_structural_prunes_the_parameters_the_new_template_no_longer_uses() {
    // Start from the two-compartment model and narrow it: `Q`, `V2`, `TVQ`,
    // `TVV2`, `ETA_Q` and `ETA_V2` must all go — three blocks, one edit.
    let mut text = ModelText::parse(TWO_CPT).unwrap();
    apply(&mut text, narrow_to_one_cpt());
    let params = text.block_lines("parameters");
    let indiv = text.block_lines("individual_parameters");
    for gone in ["TVQ", "TVV2", "ETA_Q", "ETA_V2"] {
        assert!(!params.iter().any(|l| l.contains(gone)), "`{gone}` survived: {params:?}");
    }
    assert_eq!(
        indiv,
        vec!["CL = TVCL * exp(ETA_CL)", "V1 = TVV1 * exp(ETA_V1)", "KA = TVKA * exp(ETA_KA)",]
    );
    // σ is untouched by structural pruning — it belongs to the error model.
    assert!(params.contains(&"sigma PROP_ERR ~ 0.04 (sd)".to_string()));
}

#[test]
fn set_structural_rejects_an_unknown_template_and_an_undeclared_binding() {
    assert!(base()
        .apply(ModelEdit::SetStructural(StructuralSpec::new(
            "four_cpt_oral",
            vec![("cl".into(), "CL".into())],
            vec![],
        )))
        .unwrap_err()
        .contains("not a known `pk` template"));

    let err = base()
        .apply(ModelEdit::SetStructural(StructuralSpec::new(
            "two_cpt_oral",
            vec![
                ("cl".into(), "CL".into()),
                ("v1".into(), "V".into()),
                ("q".into(), "Q".into()),
                ("v2".into(), "V2".into()),
                ("ka".into(), "KA".into()),
            ],
            vec![],
        )))
        .unwrap_err();
    assert!(err.contains("`Q`"), "{err}");
    assert!(err.contains("new_parameters"), "{err}");
}

#[test]
fn set_structural_needs_a_pk_line() {
    let ode = "[structural_model]\n  ode(obs_cmt=1, states=[central])\n";
    let err = ModelText::parse(ode)
        .unwrap()
        .apply(ModelEdit::SetStructural(StructuralSpec::new(
            "one_cpt_iv",
            vec![("cl".into(), "CL".into())],
            vec![],
        )))
        .unwrap_err();
    assert!(err.contains("pk NAME(...)"), "{err}");
}

#[test]
fn set_structural_shrinks_a_block_omega_around_the_eta_that_survive() {
    // A blocked η is declared nowhere else, so a block left whole after its
    // parameter is pruned leaves a random effect nothing uses: a flat omega
    // direction and one parameter too many in the BIC the search ranks on.
    let src = TWO_CPT
        .replace("  omega ETA_CL ~ 0.15\n", "")
        .replace("  omega ETA_V1 ~ 0.15\n", "")
        .replace(
            "  omega ETA_V2 ~ 0.08\n",
            "  block_omega (ETA_CL, ETA_V1, ETA_V2) = [0.15, 0.05, 0.15, 0.02, 0.03, 0.08]\n",
        );
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, narrow_to_one_cpt());
    let params = text.block_lines("parameters");
    // The surviving 2×2 sub-block, variances and covariance unchanged.
    assert!(
        params.contains(&"block_omega (ETA_CL, ETA_V1) = [0.15, 0.05, 0.15]".to_string()),
        "{params:?}"
    );
    assert!(!params.iter().any(|l| l.contains("ETA_V2")), "{params:?}");
}

#[test]
fn set_structural_collapses_a_block_omega_with_one_survivor_to_a_diagonal_omega() {
    let src = TWO_CPT.replace("  omega ETA_CL ~ 0.15\n", "").replace(
        "  omega ETA_V2 ~ 0.08\n",
        "  block_omega (ETA_CL, ETA_V2) = [0.15, 0.03, 0.08]\n",
    );
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, narrow_to_one_cpt());
    let params = text.block_lines("parameters");
    // A 1×1 block is not a form the parser accepts, so the survivor goes back
    // to the diagonal declaration it came from.
    assert!(params.contains(&"omega ETA_CL ~ 0.15".to_string()), "{params:?}");
    assert!(!params.iter().any(|l| l.contains("block_omega")), "{params:?}");
}

#[test]
fn set_structural_deletes_a_block_omega_whose_eta_all_die() {
    let src = TWO_CPT
        .replace("  omega ETA_Q  ~ 0.08\n", "")
        .replace("  omega ETA_V2 ~ 0.08\n", "  block_omega (ETA_Q, ETA_V2) = [0.08, 0.01, 0.08]\n");
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, narrow_to_one_cpt());
    let params = text.block_lines("parameters");
    assert!(!params.iter().any(|l| l.contains("ETA_Q") || l.contains("ETA_V2")), "{params:?}");
}

#[test]
fn set_structural_refuses_to_prune_through_a_conditional_individual_parameters_block() {
    // Reading a branch's assignments as roots instead would keep `TVQ` and
    // `ETA_Q` alive for ever — an orphaned θ and a phantom η. Removing a line
    // from inside a branch is a guess about the branch, so the edit is refused
    // and the text left exactly as it was found.
    let src = TWO_CPT.replace(
        "  Q  = TVQ  * exp(ETA_Q)\n",
        "  if (WT > 70) {\n    Q = TVQ * 1.2 * exp(ETA_Q)\n  } else {\n    Q = TVQ * exp(ETA_Q)\n  }\n",
    );
    let mut text = ModelText::parse(&src).unwrap();
    let before = text.render();
    let err = text.apply(narrow_to_one_cpt()).unwrap_err();
    assert!(err.contains("`Q`"), "{err}");
    assert!(err.contains("if"), "{err}");
    assert_eq!(text.render(), before);
}

#[test]
fn set_structural_shrinks_a_multi_line_block_omega() {
    // The shipped multi-line form, narrowed: the block is one declaration, so
    // it is rewritten as one and its continuation lines go with it.
    let src = TWO_CPT
        .replace("  omega ETA_CL ~ 0.15\n", "")
        .replace("  omega ETA_V1 ~ 0.15\n", "")
        .replace("  omega ETA_Q  ~ 0.08\n", "")
        .replace(
            "  omega ETA_V2 ~ 0.08\n",
            "  block_omega (ETA_CL, ETA_V1, ETA_Q, ETA_V2) = [\n    0.15,\n    0.05, 0.15,\n              0.0, 0.0, 0.08,\n    0.0, 0.0, 0.02, 0.08\n  ]\n",
        );
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, narrow_to_one_cpt());
    let params = text.block_lines("parameters");
    assert!(
        params.contains(&"block_omega (ETA_CL, ETA_V1) = [0.15, 0.05, 0.15]".to_string()),
        "{params:?}"
    );
    // No orphaned continuation line survives anywhere in the file.
    let rendered = text.render();
    for gone in ["ETA_Q", "ETA_V2", "0.02"] {
        assert!(!rendered.contains(gone), "`{gone}` survived:\n{rendered}");
    }
}

// ── SetErrorModel ──────────────────────────────────────────────────────────

#[test]
fn set_error_model_swaps_the_statement_and_reconciles_the_sigmas() {
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetErrorModel(ErrorSpecText::new(
            "DV",
            ErrorForm::Combined,
            vec![
                SigmaDecl { name: "ADD_ERR".into(), init: 0.1, as_sd: true },
                SigmaDecl { name: "PROP_ERR".into(), init: 0.02, as_sd: true },
            ],
        )),
    );
    assert_eq!(text.block_lines("error_model"), vec!["DV ~ combined(ADD_ERR, PROP_ERR)"]);
    let params = text.block_lines("parameters");
    // The σ that already existed keeps its own declaration verbatim…
    assert!(params.contains(&"sigma PROP_ERR ~ 0.02 (sd)".to_string()), "{params:?}");
    // …and the new one is declared *before* it, because a single-endpoint
    // [error_model] consumes its σ positionally from the declaration order.
    let sigmas: Vec<&String> = params.iter().filter(|l| l.starts_with("sigma ")).collect();
    assert_eq!(
        sigmas,
        vec!["sigma ADD_ERR ~ 0.1 (sd)", "sigma PROP_ERR ~ 0.02 (sd)"],
        "the σ declarations must be in the order `combined(...)` names them"
    );
}

#[test]
fn set_error_model_drops_a_sigma_nothing_references_any_more() {
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetErrorModel(ErrorSpecText::new(
            "DV",
            ErrorForm::Additive,
            vec![SigmaDecl { name: "ADD_ERR".into(), init: 0.5, as_sd: true }],
        )),
    );
    assert!(!text.render().contains("PROP_ERR"), "{}", text.render());
}

#[test]
fn set_error_model_refuses_a_per_cmt_block() {
    let src = BASE.replace(
        "  DV ~ proportional(PROP_ERR)",
        "  CMT=1: DV ~ proportional(PROP_ERR)\n  CMT=2: DV ~ additive(PROP_ERR)",
    );
    let err = ModelText::parse(&src)
        .unwrap()
        .apply(ModelEdit::SetErrorModel(ErrorSpecText::new(
            "DV",
            ErrorForm::Additive,
            vec![SigmaDecl { name: "ADD_ERR".into(), init: 0.5, as_sd: true }],
        )))
        .unwrap_err();
    assert!(err.contains("per-CMT"), "{err}");
}

#[test]
fn set_error_model_checks_the_sigma_count() {
    let err = base()
        .apply(ModelEdit::SetErrorModel(ErrorSpecText::new(
            "DV",
            ErrorForm::Combined,
            vec![SigmaDecl { name: "ADD_ERR".into(), init: 0.5, as_sd: true }],
        )))
        .unwrap_err();
    assert!(err.contains("takes 2 sigma(s), 1 given"), "{err}");
}

#[test]
fn set_error_model_refuses_a_block_sigma() {
    // σ are reconciled positionally against `sigma NAME ~ …` declarations; a
    // correlated block matches none of them, so the new σ would be appended
    // beside it and the model would carry more σ than the error model names.
    let src = BASE.replace(
        "  sigma PROP_ERR ~ 0.02 (sd)",
        "  block_sigma (PROP_ERR, ADD_ERR) = [0.02, 0.0, 0.1]",
    );
    let err = ModelText::parse(&src)
        .unwrap()
        .apply(ModelEdit::SetErrorModel(ErrorSpecText::new(
            "DV",
            ErrorForm::Additive,
            vec![SigmaDecl { name: "ADD_ERR".into(), init: 0.5, as_sd: true }],
        )))
        .unwrap_err();
    assert!(err.contains("block_sigma"), "{err}");
}

// ── SetErrorModel: the #1182 residual-error features ────────────────────────

fn sd(name: &str, init: f64) -> SigmaDecl {
    SigmaDecl { name: name.into(), init, as_sd: true }
}

#[test]
fn set_error_model_power_writes_the_statement_and_declares_the_exponent() {
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetErrorModel(
            ErrorSpecText::new("DV", ErrorForm::Power, vec![sd("PROP_ERR", 0.02)])
                .with_exponent(ThetaDecl::new("RUV_POW", 1.0, 0.01, 10.0)),
        ),
    );
    assert_eq!(text.block_lines("error_model"), vec!["DV ~ power(PROP_ERR, RUV_POW)"]);
    let params = text.block_lines("parameters");
    assert!(params.contains(&"theta RUV_POW(1.0, 0.01, 10.0)".to_string()), "{params:?}");
    // The σ the model already had keeps its own line.
    assert!(params.contains(&"sigma PROP_ERR ~ 0.02 (sd)".to_string()));
    // Applying the edit again leaves the file unchanged: no duplicate θ.
    let before = text.render();
    apply(
        &mut text,
        ModelEdit::SetErrorModel(
            ErrorSpecText::new("DV", ErrorForm::Power, vec![sd("PROP_ERR", 0.02)])
                .with_exponent(ThetaDecl::new("RUV_POW", 1.0, 0.01, 10.0)),
        ),
    );
    assert_eq!(text.render(), before);
}

#[test]
fn set_error_model_back_to_proportional_prunes_the_exponent_theta() {
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetErrorModel(
            ErrorSpecText::new("DV", ErrorForm::Power, vec![sd("PROP_ERR", 0.02)])
                .with_exponent(ThetaDecl::new("RUV_POW", 1.0, 0.01, 10.0)),
        ),
    );
    apply(
        &mut text,
        ModelEdit::SetErrorModel(ErrorSpecText::new(
            "DV",
            ErrorForm::Proportional,
            vec![sd("PROP_ERR", 0.02)],
        )),
    );
    assert_eq!(text.render(), BASE, "power → proportional must restore the base");
}

#[test]
fn set_error_model_adds_and_removes_iiv_on_ruv() {
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetErrorModel(
            ErrorSpecText::new("DV", ErrorForm::Proportional, vec![sd("PROP_ERR", 0.02)])
                .with_iiv_on_ruv(EtaDecl::new("ETA_RUV", 0.09)),
        ),
    );
    assert_eq!(
        text.block_lines("error_model"),
        vec!["DV ~ proportional(PROP_ERR)", "iiv_on_ruv = ETA_RUV"]
    );
    assert!(
        text.block_lines("parameters").contains(&"omega ETA_RUV ~ 0.09".to_string()),
        "{:?}",
        text.block_lines("parameters")
    );
    // Changing the form keeps the η line and rewrites the statement.
    apply(
        &mut text,
        ModelEdit::SetErrorModel(
            ErrorSpecText::new(
                "DV",
                ErrorForm::Combined,
                vec![sd("PROP_ERR", 0.02), sd("ADD_ERR", 0.5)],
            )
            .with_iiv_on_ruv(EtaDecl::new("ETA_RUV", 0.09)),
        ),
    );
    assert_eq!(
        text.block_lines("error_model"),
        vec!["DV ~ combined(PROP_ERR, ADD_ERR)", "iiv_on_ruv = ETA_RUV"]
    );
    // Dropping it removes both the line and the ω nothing else uses.
    apply(
        &mut text,
        ModelEdit::SetErrorModel(ErrorSpecText::new(
            "DV",
            ErrorForm::Proportional,
            vec![sd("PROP_ERR", 0.02)],
        )),
    );
    assert_eq!(text.render(), BASE);
}

#[test]
fn set_error_model_time_varying_writes_the_canonical_magnitude_on_every_sigma() {
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetErrorModel(
            ErrorSpecText::new(
                "DV",
                ErrorForm::Combined,
                vec![sd("PROP_ERR", 0.02), sd("ADD_ERR", 0.5)],
            )
            .with_time_varying(TimeVaryingDecl::new(
                12.0,
                ThetaDecl::new("RUV_TV", 1.0, 0.01, 10.0),
            )),
        ),
    );
    assert_eq!(
        text.block_lines("error_model"),
        vec![
            "DV ~ combined(PROP_ERR * (if (TAD < 12.0) RUV_TV else 1.0), ADD_ERR * (if (TAD < \
             12.0) RUV_TV else 1.0))"
        ]
    );
    assert!(text.block_lines("parameters").contains(&"theta RUV_TV(1.0, 0.01, 10.0)".to_string()));
}

#[test]
fn set_error_model_read_round_trips_every_feature() {
    let mut text = base();
    let spec = ErrorSpecText::new("DV", ErrorForm::Power, vec![sd("PROP_ERR", 0.02)])
        .with_exponent(ThetaDecl::new("RUV_POW", 1.2, 0.01, 10.0))
        .with_iiv_on_ruv(EtaDecl::new("ETA_RUV", 0.09))
        .with_time_varying(TimeVaryingDecl::new(6.5, ThetaDecl::new("RUV_TV", 1.0, 0.01, 10.0)));
    apply(&mut text, ModelEdit::SetErrorModel(spec.clone()));
    assert_eq!(
        text.block_lines("error_model"),
        vec![
            "DV ~ power(PROP_ERR * (if (TAD < 6.5) RUV_TV else 1.0), RUV_POW)",
            "iiv_on_ruv = ETA_RUV"
        ]
    );
    let read = ErrorSpecText::read(&text).unwrap().unwrap();
    assert_eq!(read, spec);
    // The plain base reads back as the plain spec, with the σ's own init.
    let plain = ErrorSpecText::read(&base()).unwrap().unwrap();
    assert_eq!(
        plain,
        ErrorSpecText::new("DV", ErrorForm::Proportional, vec![sd("PROP_ERR", 0.02)])
    );
    // And the edited model compiles.
    crate::parser::model_parser::parse_full_model(&text.render())
        .unwrap_or_else(|e| panic!("{e}\n{}", text.render()));
}

#[test]
fn set_error_model_read_refuses_what_it_cannot_represent() {
    let cases = [
        (
            "  DV ~ proportional(PROP_ERR)",
            "  DV ~ proportional(PROP_ERR * (1.0 + TIME))",
            "magnitude expression this cannot read",
        ),
        (
            "  DV ~ proportional(PROP_ERR)",
            "  CMT=1: DV ~ proportional(PROP_ERR)\n  CMT=2: DV ~ additive(PROP_ERR)",
            "more than one statement",
        ),
        (
            "  DV ~ proportional(PROP_ERR)",
            "  log(DV) ~ additive(PROP_ERR)",
            "is not `DV ~ form(...)`",
        ),
        (
            "  DV ~ proportional(PROP_ERR)",
            "  DV ~ proportional(PROP_ERR)\n  iiv_on_ruv = ETA_NOPE",
            "which [parameters] does not declare",
        ),
        (
            "  sigma PROP_ERR ~ 0.02 (sd)",
            "  block_sigma (PROP_ERR, ADD_ERR) = [0.02, 0.0, 0.1]",
            "block_sigma",
        ),
        (
            "  DV ~ proportional(PROP_ERR)",
            "  DV ~ proportional(PROP_ERR)\n  iiv_on_ruv = ETA_CL\n  iiv_on_ruv = ETA_V",
            "more than one `iiv_on_ruv =` line",
        ),
        (
            "  DV ~ proportional(PROP_ERR)",
            "  iiv_on_ruv = ETA_CL",
            "has no `DV ~ form(...)` statement",
        ),
        (
            "  DV ~ proportional(PROP_ERR)",
            "  DV ~ additive(PROP_ERR) weight = WT",
            "carries a `weight =` modifier",
        ),
        (
            "  DV ~ proportional(PROP_ERR)",
            "  DV ~ power(PROP_ERR, TVKA + 1.0)",
            "is an expression, not a theta name",
        ),
        (
            "  DV ~ proportional(PROP_ERR)",
            "  DV ~ combined(PROP_ERR)",
            "has 1 argument(s) where 2 σ are expected",
        ),
        (
            "  DV ~ proportional(PROP_ERR)",
            "  DV ~ combined(PROP_ERR, PROP_ERR * (if (TAD < 2.0) TVKA else 1.0))",
            "on some σ but not the first",
        ),
        (
            "  DV ~ proportional(PROP_ERR)",
            "  DV ~ combined(PROP_ERR * (if (TAD < 2.0) TVKA else 1.0), PROP_ERR * (if (TAD < \
             3.0) TVKA else 1.0))",
            "different time-varying magnitudes",
        ),
        (
            "  DV ~ proportional(PROP_ERR)",
            "  DV ~ combined(PROP_ERR * (if (TAD < 2.0) TVKA else 1.0), PROP_ERR)",
            "on some σ but not all",
        ),
    ];
    for (from, to, expect) in cases {
        let text = ModelText::parse(&BASE.replace(from, to)).unwrap();
        let err = ErrorSpecText::read(&text).unwrap_err();
        assert!(err.contains(expect), "for `{to}` got: {err}");
    }
    // An `iiv_on_ruv` η inside a `block_omega` cannot be re-declared on its own.
    let blocked = BASE
        .replace(
            "  omega ETA_CL ~ 0.09\n  omega ETA_V  ~ 0.04\n",
            "  block_omega (ETA_CL, ETA_V) = [0.09, 0.01, 0.04]\n",
        )
        .replace(
            "  DV ~ proportional(PROP_ERR)",
            "  DV ~ proportional(PROP_ERR)\n  iiv_on_ruv = ETA_CL",
        );
    let err = ErrorSpecText::read(&ModelText::parse(&blocked).unwrap()).unwrap_err();
    assert!(err.contains("declared in a `block_omega`"), "{err}");
    let no_block = ModelText::parse("[parameters]\n  theta A(1.0)\n").unwrap();
    assert_eq!(ErrorSpecText::read(&no_block).unwrap(), None);
}

/// A θ bound that cannot be written as a `.ferx` number is refused before
/// anything is edited: `NaN` on either side, or one finite and one infinite
/// bound (a declaration takes both or neither).
#[test]
fn set_error_model_refuses_unwritable_exponent_bounds() {
    let power = |lower: f64, upper: f64| {
        ModelEdit::SetErrorModel(
            ErrorSpecText::new("DV", ErrorForm::Power, vec![sd("PROP_ERR", 0.02)])
                .with_exponent(ThetaDecl::new("RUV_POW", 1.0, lower, upper)),
        )
    };
    let err = base().apply(power(f64::NAN, 10.0)).unwrap_err();
    assert!(err.contains("lower bound is NaN"), "{err}");
    let err = base().apply(power(0.01, f64::NAN)).unwrap_err();
    assert!(err.contains("upper bound is NaN"), "{err}");
    let err = base().apply(power(0.01, f64::INFINITY)).unwrap_err();
    assert!(err.contains("one finite and one infinite bound"), "{err}");
    // Both infinite is "no bounds" and writes `theta RUV_POW(1.0)`.
    let mut text = base();
    text.apply(power(f64::NEG_INFINITY, f64::INFINITY)).unwrap();
    assert!(text.block_lines("parameters").contains(&"theta RUV_POW(1.0)".to_string()));
}

#[test]
fn set_error_model_checks_the_exponent_against_the_form() {
    let err = base()
        .apply(ModelEdit::SetErrorModel(ErrorSpecText::new(
            "DV",
            ErrorForm::Power,
            vec![sd("PROP_ERR", 0.02)],
        )))
        .unwrap_err();
    assert!(err.contains("needs its exponent"), "{err}");
    let err = base()
        .apply(ModelEdit::SetErrorModel(
            ErrorSpecText::new("DV", ErrorForm::Proportional, vec![sd("PROP_ERR", 0.02)])
                .with_exponent(ThetaDecl::new("RUV_POW", 1.0, 0.01, 10.0)),
        ))
        .unwrap_err();
    assert!(err.contains("belongs to a power error model"), "{err}");
}

// ── num ─────────────────────────────────────────────────────────────────────

#[test]
fn num_drops_last_ulp_packing_noise_and_keeps_every_typed_value() {
    use super::spec::num;
    // The noise a log/exp round trip leaves on an evaluation's estimates
    // (measured on #1256's vancomycin dry run).
    assert_eq!(num(3.0000000000000004), "3.0");
    assert_eq!(num(49.99999999999999), "50.0");
    assert_eq!(num(0.19999999999999998), "0.2");
    assert_eq!(num(0.1 + 0.2), "0.3");
    // Values a user types are untouched.
    assert_eq!(num(0.2), "0.2");
    assert_eq!(num(1e-5), "0.00001");
    assert_eq!(num(1e6), "1000000.0");
    assert_eq!(num(0.132695), "0.132695");
    assert_eq!(num(-286.00421948870667), "-286.004219488707");
    assert_eq!(num(0.0), "0.0");
    assert_eq!(num(-0.5), "-0.5");
    // Fifteen significant digits, not fewer: the mutation this pins is a
    // rounding coarse enough to move a real estimate.
    assert_eq!(num(0.123456789012345), "0.123456789012345");
    assert_ne!(num(0.1234567890123456), "0.123456789012346".to_string() + "0");
    // Non-finite values pass through to `finite()`'s rejection unchanged.
    assert_eq!(num(f64::INFINITY), "inf");
    // A finite value must stay finite. Rounding `f64::MAX` to 15 significant
    // digits rounds it *up* past the maximum, and Rust's parser answers
    // `Ok(inf)` rather than `Err`, so an unguarded `unwrap_or` wrote `inf`
    // into the file — a bound the reader would then take literally.
    assert_eq!(num(f64::MAX), format!("{}.0", f64::MAX));
    assert_eq!(num(-f64::MAX), format!("-{}.0", f64::MAX));
    assert!(num(f64::MAX).parse::<f64>().unwrap().is_finite());
}

// ── SeedInits ──────────────────────────────────────────────────────────────

/// A minimal `FitResult` carrying only what `SeedInits` reads.
fn fit_with(
    theta_names: &[&str], theta: &[f64], eta_names: &[&str], omega_diag: &[f64],
    sigma_names: &[&str], sigma: &[f64],
) -> crate::types::FitResult {
    let n = eta_names.len();
    let mut omega = nalgebra::DMatrix::zeros(n, n);
    for (i, v) in omega_diag.iter().enumerate() {
        omega[(i, i)] = *v;
    }
    crate::types::FitResult {
        ofv_data: 0.0,
        ofv_prior: 0.0,
        prior_summary: Vec::new(),
        theta: theta.to_vec(),
        theta_names: theta_names.iter().map(|s| s.to_string()).collect(),
        eta_names: eta_names.iter().map(|s| s.to_string()).collect(),
        omega,
        sigma: sigma.to_vec(),
        sigma_names: sigma_names.iter().map(|s| s.to_string()).collect(),
        ..crate::types::test_helpers::empty_fit_result()
    }
}

#[test]
fn seed_inits_carries_estimates_over_by_name_not_position() {
    // The fit's θ are in a different order from the file's, and it carries one
    // the model does not have — the exact mismatch a candidate model creates.
    let fit = fit_with(
        &["TVKA", "TVCL", "TVQ"],
        &[2.5, 0.35, 9.9],
        &["ETA_V", "ETA_CL"],
        &[0.11, 0.22],
        &["PROP_ERR"],
        &[0.05],
    );
    let mut text = base();
    apply(&mut text, ModelEdit::SeedInits(&fit));
    let params = text.block_lines("parameters");
    assert!(params.contains(&"theta TVCL(0.35, 0.001, 10.0)".to_string()), "{params:?}");
    assert!(params.contains(&"theta TVKA(2.5, 0.01, 50.0)".to_string()), "{params:?}");
    // Untouched: the fit says nothing about TVV.
    assert!(params.contains(&"theta TVV(10.0, 0.1, 500.0)".to_string()), "{params:?}");
    assert!(params.contains(&"omega ETA_CL ~ 0.22".to_string()), "{params:?}");
    assert!(params.contains(&"omega ETA_V  ~ 0.11".to_string()), "{params:?}");
    assert!(params.contains(&"omega ETA_KA ~ 0.30".to_string()), "{params:?}");
    // σ is stored on the SD scale and the declaration says `(sd)`, so it is
    // written through unchanged.
    assert!(params.contains(&"sigma PROP_ERR ~ 0.05 (sd)".to_string()), "{params:?}");
}

/// #2864: a `[covariate_model]` coefficient has no `[parameters]` line, so `SeedInits` left
/// it at the form's default (`0.001` for `power`) and the seeded model was not the fit's
/// optimum (19.85 OFV off on `examples/two_cpt_oral_covmodel.ferx` with its clauses
/// stripped). Now each fitted coefficient is written into its relation as `NAME(estimate)`,
/// keeping the default bounds, or with the bounds its clause states; a categorical relation
/// gets one part per level, each naming its level (#3228), and a `level = v` the clause
/// already carries is replaced, not repeated. A `FIX` relation, one whose θ `[parameters]`
/// declares, one with a non-finite estimate and one of another form are left alone.
/// Re-parsed, every coefficient starts at its exact estimate (`1/29`, which 15 digits would
/// round past a default bound of that value) with the bounds it had. On a stated bound it
/// starts at that bound: `exp(ln(10))` is above 10, `exp(ln(5))` below 5, and a
/// full-precision bound survives.
#[test]
fn seed_inits_writes_covariate_model_coefficients_2864() {
    // A name ending in a digit is a categorical θ of that level, as the fit reports it.
    let rel = |p: &str, cov: &str, form: &str, names: &[(&str, f64)], fixed: bool| {
        crate::types::CovariateRelationEstimate {
            parameter: p.into(),
            covariate: cov.into(),
            form: form.into(),
            center_source: None,
            center: None,
            expression: None,
            thetas: names
                .iter()
                .map(|(n, v)| crate::types::CovariateThetaEstimate {
                    name: n.to_string(),
                    estimate: *v,
                    se: None,
                    fixed,
                    level: (form == "categorical").then(|| match *n {
                        "A" | "C" => 1.0,
                        "B" | "D" => 2.0,
                        n => n[n.len() - 1..].parse().unwrap(),
                    }),
                })
                .collect(),
        }
    };
    let mut fit = fit_with(&[], &[], &[], &[], &[], &[]);
    fit.covariate_relations = vec![
        rel("CL", "WT", "power", &[("THETA_CL_WT", 1.0 / 29.0)], false),
        rel("V", "WT", "power", &[("THETA_V_WT", 0.91)], false),
        rel("KA", "WT", "power", &[("THETA_KA_WT", 0.3)], true),
        rel("CL", "SEX", "categorical", &[("THETA_CL_SEX_1", 0.1), ("THETA_CL_SEX_2", 0.2)], false),
        rel("CL", "AGE", "power", &[("THETA_CL_AGE", 0.7)], false),
        rel("KA", "AGE", "power", &[("THETA_KA_AGE", f64::NAN)], false),
        rel("V", "AGE", "linear", &[("THETA_V_AGE", 0.01)], false),
        rel("KA", "SEX", "categorical", &[("A", 10.000000000000002), ("B", 1.0 / 29.0)], false),
        rel("V", "SEX", "categorical", &[("C", 4.999999999999999), ("D", 0.3)], false),
    ];
    let untouched = [
        "KA ~ WT power(center = 70, fix = 0.3)",
        "CL ~ AGE power(center = 40)",
        "KA ~ AGE power(center = 40)",
        "V ~ AGE power(center = 40)",
    ];
    let src = format!(
        "{}\n[covariate_model]\n  CL ~ WT power(center = 70)\n  \
         V ~ WT power(center = 70) => THETA_V_WT(0.5, 0.01, 5.0)\n  {}\n  \
         CL ~ SEX categorical(ref = 0)\n  {}\n  \
         KA ~ SEX categorical(ref = 0) => A(1.0, 0.01, 10.0, level = 1), B(0.0, -0.02, 0.034482758620689655)\n  \
         V ~ SEX categorical(ref = 0) => C(6.0, 5.0, 10.0), D(0.1, -1.0, 5.0)\n",
        BASE.replace(
            "  WT continuous",
            "  WT continuous\n  AGE continuous\n  SEX categorical(levels = [0, 1, 2])"
        )
        .replace("  theta TVKA", "  theta THETA_CL_AGE(0.5, -5.0, 5.0)\n  theta TVKA"),
        untouched[0],
        untouched[1..].join("\n  ")
    );
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, ModelEdit::SeedInits(&fit));
    assert_eq!(
        text.block_lines("covariate_model"),
        [
            "CL ~ WT power(center = 70) => THETA_CL_WT(0.034482758620689655)",
            "V ~ WT power(center = 70) => THETA_V_WT(0.91, 0.01, 5.0)",
            untouched[0],
            "CL ~ SEX categorical(ref = 0) => THETA_CL_SEX_1(0.1, level = 1), \
             THETA_CL_SEX_2(0.2, level = 2)",
            untouched[1],
            untouched[2],
            untouched[3],
            "KA ~ SEX categorical(ref = 0) => A(10.0, 0.01, 10.0, level = 1), \
             B(0.034482758620689655, -0.02, 0.034482758620689655, level = 2)",
            "V ~ SEX categorical(ref = 0) => C(5.0, 5.0, 10.0, level = 1), D(0.3, -1.0, 5.0, level = 2)",
        ]
    );
    let m = crate::parser::model_parser::parse_full_model(&text.render()).unwrap().model;
    let at = |n: &str| {
        let i = m.theta_names.iter().position(|x| x == n).unwrap();
        let p = &m.default_params;
        (p.theta[i], p.theta_lower[i], p.theta_upper[i])
    };
    assert_eq!(at("THETA_CL_WT"), (1.0 / 29.0, -100.0, 1e6));
    assert_eq!(at("THETA_V_WT"), (0.91, 0.01, 5.0));
    assert_eq!(at("THETA_CL_SEX_2"), (0.2, -1.0, 5.0));
    assert_eq!(at("B"), (1.0 / 29.0, -0.02, 1.0 / 29.0));
    let ka_sex = &m.covariate_model.as_ref().unwrap().relations[7];
    let levels: Vec<_> = ka_sex.thetas.iter().map(|t| (t.name.as_str(), t.level)).collect();
    assert_eq!(levels, [("A", Some(1.0)), ("B", Some(2.0))]);
}

#[test]
fn seed_inits_writes_a_collapsed_variance_verbatim() {
    // `SeedInits` reproduces the fit it is given, including an η that
    // collapsed onto the optimizer's rail (6.1e-6, measured on #1181). It
    // does *not* floor: a floor here would make the written model disagree
    // with the `-fit.yaml` beside it, and the search that cannot start a
    // child from a collapsed parent floors the *fit* it seeds from instead
    // (`ferx_search::search::seed_from`).
    let fit = fit_with(
        &["TVCL"],
        &[0.35],
        &["ETA_CL", "ETA_V", "ETA_KA"],
        &[6.14421235332821e-6, 0.11, 1e-9],
        &[],
        &[],
    );
    let src = BASE.replace("omega ETA_KA ~ 0.30", "omega ETA_KA ~ 0.5477 (sd)");
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, ModelEdit::SeedInits(&fit));
    let params = text.block_lines("parameters");
    assert!(params.contains(&"omega ETA_CL ~ 0.00000614421235332821".to_string()), "{params:?}");
    assert!(params.contains(&"omega ETA_V  ~ 0.11".to_string()), "{params:?}");
    // `(sd)`: the estimate is a variance, written as its square root.
    let ka = params.iter().find(|l| l.starts_with("omega ETA_KA")).unwrap();
    assert_eq!(ka, "omega ETA_KA ~ 0.0000316227766016838 (sd)", "{params:?}");
    assert!(params.contains(&"theta TVCL(0.35, 0.001, 10.0)".to_string()), "{params:?}");
    // A block is written verbatim too, diagonal and off-diagonal alike.
    let src = BASE.replace(
        "omega ETA_CL ~ 0.09\n  omega ETA_V  ~ 0.04",
        "block_omega (ETA_CL, ETA_V) = [0.09, 0.01, 0.04]",
    );
    let mut fit = fit_with(&[], &[], &["ETA_CL", "ETA_V"], &[1e-9, 0.11], &[], &[]);
    fit.omega[(1, 0)] = 1e-7;
    fit.omega[(0, 1)] = 1e-7;
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, ModelEdit::SeedInits(&fit));
    let params = text.block_lines("parameters");
    assert!(
        params
            .contains(&"block_omega (ETA_CL, ETA_V) = [0.000000001, 0.0000001, 0.11]".to_string()),
        "{params:?}"
    );
}

#[test]
fn seed_inits_writes_each_declaration_on_the_scale_it_was_written_in() {
    let src = BASE.replace("sigma PROP_ERR ~ 0.02 (sd)", "sigma PROP_ERR ~ 0.0004");
    let src = src.replace("omega ETA_CL ~ 0.09", "omega ETA_CL ~ 0.3 (sd)");
    let fit = fit_with(&[], &[], &["ETA_CL"], &[0.25], &["PROP_ERR"], &[0.05]);
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, ModelEdit::SeedInits(&fit));
    let params = text.block_lines("parameters");
    // ω 0.25 (variance) written into an `(sd)` declaration is 0.5.
    assert!(params.contains(&"omega ETA_CL ~ 0.5 (sd)".to_string()), "{params:?}");
    // σ 0.05 (SD) written into a variance declaration is 0.0025 — and not
    // `0.0025000000000000005`, the floating-point square: `num` writes 15
    // significant digits.
    assert!(params.contains(&"sigma PROP_ERR ~ 0.0025".to_string()), "{params:?}");
}

#[test]
fn seed_inits_leaves_a_fixed_parameter_alone() {
    let src = BASE.replace("theta TVCL(0.2, 0.001, 10.0)", "theta TVCL(0.2, FIX)");
    let fit = fit_with(&["TVCL"], &[9.9], &[], &[], &[], &[]);
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, ModelEdit::SeedInits(&fit));
    assert!(text.block_lines("parameters").contains(&"theta TVCL(0.2, FIX)".to_string()));
}

#[test]
fn seed_inits_fills_a_block_omega_from_the_fitted_submatrix() {
    let mut text = base();
    apply(&mut text, ModelEdit::SetOmegaBlock(vec!["ETA_CL".into(), "ETA_V".into()]));
    let mut fit = fit_with(&[], &[], &["ETA_CL", "ETA_V"], &[0.5, 0.6], &[], &[]);
    fit.omega[(1, 0)] = 0.25;
    fit.omega[(0, 1)] = 0.25;
    apply(&mut text, ModelEdit::SeedInits(&fit));
    assert!(
        text.block_lines("parameters")
            .contains(&"block_omega (ETA_CL, ETA_V) = [0.5, 0.25, 0.6]".to_string()),
        "{:?}",
        text.block_lines("parameters")
    );
}

#[test]
fn seed_inits_fills_a_multi_line_block_omega() {
    let mut text = ModelText::parse(&multi_line_block_base()).unwrap();
    let mut fit = fit_with(&[], &[], &["ETA_CL", "ETA_V"], &[0.5, 0.6], &[], &[]);
    fit.omega[(1, 0)] = 0.25;
    fit.omega[(0, 1)] = 0.25;
    apply(&mut text, ModelEdit::SeedInits(&fit));
    assert!(
        text.block_lines("parameters")
            .contains(&"block_omega (ETA_CL, ETA_V) = [0.5, 0.25, 0.6]".to_string()),
        "{:?}",
        text.block_lines("parameters")
    );
    // The old triangle's continuation lines are gone, not left below the
    // rewritten declaration.
    assert!(!text.render().contains("0.006"), "{}", text.render());
}

#[test]
fn a_rewritten_line_keeps_its_end_of_line_comment() {
    // #3229: `set_span` kept a line's indentation but dropped its trailing
    // comment, so every rewrite (here, `SeedInits` over `[parameters]`)
    // silently deleted the author's annotation. Both markers, with the
    // author's spacing before them.
    let src = BASE
        .replace("theta TVCL(0.2, 0.001, 10.0)", "theta TVCL(0.2, 0.001, 10.0)   # clearance")
        .replace("omega ETA_V  ~ 0.04", "omega ETA_V  ~ 0.04 // volume IIV");
    let fit = fit_with(&["TVCL"], &[0.35], &["ETA_V"], &[0.11], &[], &[]);
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, ModelEdit::SeedInits(&fit));
    let out = text.render();
    assert!(out.contains("  theta TVCL(0.35, 0.001, 10.0)   # clearance\n"), "{out}");
    assert!(out.contains("  omega ETA_V  ~ 0.11 // volume IIV\n"), "{out}");

    // A `[covariate_model]` line through the same primitive, and a CRLF file:
    // the comment goes before the terminator, not after it.
    let src = "[parameters]\r\n  theta TVCL(1, 0, 10)\r\n[covariate_model]\r\n  CL ~ WT \
               power(center = 70)  # allometry\r\n";
    let mut text = ModelText::parse(src).unwrap();
    let (span, _) = text.logical_lines("covariate_model").remove(0);
    let stale = text.set_span(&span, "CL ~ WT power(center = 70) => B_WT(0.75)");
    assert!(stale.is_empty());
    assert!(
        text.render().ends_with("  CL ~ WT power(center = 70) => B_WT(0.75)  # allometry\r\n"),
        "{:?}",
        text.render()
    );
    // A marker inside a quoted value is content, not a comment to carry.
    let src = "[data]\n  path = \"s3://bucket/a.csv\"\n";
    let mut text = ModelText::parse(src).unwrap();
    text.set_code(1, "path = \"b.csv\"");
    assert_eq!(text.render(), "[data]\n  path = \"b.csv\"\n");
}

// ── Number formatting ──────────────────────────────────────────────────────

#[test]
fn a_non_finite_initial_value_is_refused_rather_than_written() {
    let err = base()
        .apply(ModelEdit::AddIiv {
            param: "CL".into(),
            form: IivForm::Exponential { eta: "ETA_X".into(), variance: f64::NAN },
        })
        .unwrap_err();
    assert!(err.contains("cannot be written as a `.ferx` number"), "{err}");
}

// ── AddIov / DropIov / SetKappaBlock (#1183) ───────────────────────────────

fn add_iov(param: &str, kappa: &str) -> ModelEdit<'static> {
    ModelEdit::AddIov { param: param.into(), kappa: kappa.into(), variance: 0.009 }
}

#[test]
fn add_iov_joins_the_eta_inside_exp_and_declares_the_kappa() {
    let mut text = base();
    apply(&mut text, add_iov("CL", "KAPPA_CL"));
    assert!(
        text.block_lines("individual_parameters")
            .contains(&"CL = TVCL * exp(ETA_CL + KAPPA_CL)".to_string()),
        "{:?}",
        text.block_lines("individual_parameters")
    );
    assert!(text.block_lines("parameters").contains(&"kappa KAPPA_CL ~ 0.009".to_string()));
    // Nothing else on the line or in the file moved.
    assert!(text.render().contains("  V  = TVV  * exp(ETA_V)\n"));
    assert!(text.render().contains("  omega ETA_CL ~ 0.09\n"));
}

#[test]
fn add_iov_on_a_parameter_without_an_eta_appends_the_factor() {
    let mut text = base();
    apply(&mut text, ModelEdit::DropIiv { param: "KA".into() });
    apply(&mut text, add_iov("KA", "KAPPA_KA"));
    assert!(text
        .block_lines("individual_parameters")
        .contains(&"KA = TVKA * exp(KAPPA_KA)".to_string()));
}

#[test]
fn drop_iov_is_the_inverse_of_add_iov() {
    let mut text = base();
    let before = text.render();
    apply(&mut text, add_iov("CL", "KAPPA_CL"));
    apply(&mut text, ModelEdit::DropIov { param: "CL".into() });
    assert_eq!(text.render(), before);
}

#[test]
fn drop_iiv_keeps_the_kappa_and_drop_iov_keeps_the_eta() {
    let mut text = base();
    apply(&mut text, add_iov("CL", "KAPPA_CL"));
    let mut a = text.clone();
    apply(&mut a, ModelEdit::DropIiv { param: "CL".into() });
    assert!(a
        .block_lines("individual_parameters")
        .contains(&"CL = TVCL * exp(KAPPA_CL)".to_string()));
    assert!(!a.render().contains("ETA_CL"));
    assert!(a.render().contains("kappa KAPPA_CL ~ 0.009"));

    let mut b = text.clone();
    apply(&mut b, ModelEdit::DropIov { param: "CL".into() });
    assert!(b
        .block_lines("individual_parameters")
        .contains(&"CL = TVCL * exp(ETA_CL)".to_string()));
    assert!(!b.render().contains("KAPPA_CL"));

    // And the κ-only parameter takes its η back *inside* the exp, so the
    // line is the canonical one again rather than `exp(κ) * exp(η)`.
    apply(
        &mut a,
        ModelEdit::AddIiv {
            param: "CL".into(),
            form: IivForm::Exponential { eta: "ETA_CL".into(), variance: 0.09 },
        },
    );
    assert!(a
        .block_lines("individual_parameters")
        .contains(&"CL = TVCL * exp(ETA_CL + KAPPA_CL)".to_string()));
}

#[test]
fn add_iov_refuses_a_second_kappa_a_declared_name_and_a_non_canonical_eta() {
    let mut text = base();
    apply(&mut text, add_iov("CL", "KAPPA_CL"));
    let err = text.clone().apply(add_iov("CL", "KAPPA_CL2")).unwrap_err();
    assert!(err.contains("already carries the inter-occasion"), "{err}");
    let err = text.clone().apply(add_iov("V", "KAPPA_CL")).unwrap_err();
    assert!(err.contains("already declared"), "{err}");

    let src = BASE.replace("  V  = TVV  * exp(ETA_V)", "  V  = TVV  * (1 + ETA_V)");
    let err = ModelText::parse(&src).unwrap().apply(add_iov("V", "KAPPA_V")).unwrap_err();
    assert!(err.contains("`ETA_V`"), "{err}");
    assert!(err.contains("canonical form"), "{err}");

    // A κ removed from a parameter that has none is refused by name.
    let err = base().apply(ModelEdit::DropIov { param: "V".into() }).unwrap_err();
    assert!(err.contains("carries no κ"), "{err}");
}

#[test]
fn drop_iov_keeps_a_kappa_a_second_parameter_still_uses() {
    let src = BASE
        .replace("  CL = TVCL * exp(ETA_CL)", "  CL = TVCL * exp(ETA_CL + KAPPA_SIZE)")
        .replace("  V  = TVV  * exp(ETA_V)", "  V  = TVV  * exp(ETA_V + KAPPA_SIZE)")
        .replace("  sigma PROP_ERR", "  kappa KAPPA_SIZE ~ 0.01\n  sigma PROP_ERR");
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, ModelEdit::DropIov { param: "CL".into() });
    assert!(text.render().contains("kappa KAPPA_SIZE ~ 0.01"));
    apply(&mut text, ModelEdit::DropIov { param: "V".into() });
    assert!(!text.render().contains("KAPPA_SIZE"));
}

#[test]
fn set_kappa_block_replaces_the_diagonal_declarations_and_refuses_a_weight() {
    let mut text = base();
    apply(&mut text, add_iov("CL", "KAPPA_CL"));
    apply(&mut text, add_iov("V", "KAPPA_V"));
    apply(&mut text, ModelEdit::SetKappaBlock(vec!["KAPPA_V".into(), "KAPPA_CL".into()]));
    let params = text.block_lines("parameters");
    // 0.1 × sqrt(0.009 × 0.009) = 0.0009, and declaration order is kept.
    assert!(
        params.contains(&"block_kappa (KAPPA_CL, KAPPA_V) = [0.009, 0.0009, 0.009]".to_string()),
        "{params:?}"
    );
    assert!(!params.iter().any(|l| l.starts_with("kappa ")));
    // A blocked κ dropped: the block shrinks to the survivor's diagonal line.
    let mut dropped = text.clone();
    apply(&mut dropped, ModelEdit::DropIov { param: "CL".into() });
    assert!(
        dropped.block_lines("parameters").contains(&"kappa KAPPA_V ~ 0.009".to_string()),
        "{:?}",
        dropped.block_lines("parameters")
    );
    assert!(!dropped.render().contains("block_kappa"));
    // And split: both back on their own lines.
    let mut split = text.clone();
    apply(&mut split, ModelEdit::SplitKappaBlock(vec!["KAPPA_CL".into()]));
    let params = split.block_lines("parameters");
    assert!(params.contains(&"kappa KAPPA_V ~ 0.009".to_string()), "{params:?}");
    assert!(params.contains(&"kappa KAPPA_CL ~ 0.009".to_string()), "{params:?}");

    let src = BASE
        .replace("  CL = TVCL * exp(ETA_CL)", "  CL = TVCL * exp(ETA_CL + KAPPA_CL)")
        .replace("  V  = TVV  * exp(ETA_V)", "  V  = TVV  * exp(ETA_V + KAPPA_V)")
        .replace(
            "  sigma PROP_ERR",
            "  kappa KAPPA_CL ~ 0.01 weight = NARM\n  kappa KAPPA_V ~ 0.01\n  sigma PROP_ERR",
        );
    let err = ModelText::parse(&src)
        .unwrap()
        .apply(ModelEdit::SetKappaBlock(vec!["KAPPA_CL".into(), "KAPPA_V".into()]))
        .unwrap_err();
    assert!(err.contains("weight"), "{err}");
}

#[test]
fn set_structural_shrinks_a_block_kappa_around_the_kappa_that_survive() {
    let src = TWO_CPT
        .replace("  CL = TVCL * exp(ETA_CL)", "  CL = TVCL * exp(ETA_CL + KAPPA_CL)")
        .replace("  Q  = TVQ  * exp(ETA_Q)", "  Q  = TVQ  * exp(ETA_Q + KAPPA_Q)")
        .replace(
            "  sigma PROP_ERR",
            "  block_kappa (KAPPA_CL, KAPPA_Q) = [0.02, 0.001, 0.03]\n  sigma PROP_ERR",
        );
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, narrow_to_one_cpt());
    let params = text.block_lines("parameters");
    assert!(params.contains(&"kappa KAPPA_CL ~ 0.02".to_string()), "{params:?}");
    assert!(!text.render().contains("KAPPA_Q"), "{}", text.render());
    assert!(!text.render().contains("block_kappa"), "{}", text.render());
}

#[test]
fn seed_inits_writes_kappa_and_block_kappa_from_omega_iov() {
    let mut text = base();
    apply(&mut text, add_iov("CL", "KAPPA_CL"));
    apply(&mut text, add_iov("V", "KAPPA_V"));
    apply(&mut text, add_iov("KA", "KAPPA_KA"));
    apply(&mut text, ModelEdit::SetKappaBlock(vec!["KAPPA_CL".into(), "KAPPA_V".into()]));
    let mut fit = fit_with(&[], &[], &[], &[], &[], &[]);
    fit.kappa_names = vec!["KAPPA_KA".into(), "KAPPA_CL".into(), "KAPPA_V".into()];
    let mut iov =
        nalgebra::DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![0.7, 0.5, 0.6]));
    iov[(1, 2)] = 0.25;
    iov[(2, 1)] = 0.25;
    fit.omega_iov = Some(iov);
    apply(&mut text, ModelEdit::SeedInits(&fit));
    let params = text.block_lines("parameters");
    assert!(
        params.contains(&"block_kappa (KAPPA_CL, KAPPA_V) = [0.5, 0.25, 0.6]".to_string()),
        "{params:?}"
    );
    assert!(params.contains(&"kappa KAPPA_KA ~ 0.7".to_string()), "{params:?}");
    // Without an IOV matrix on the fit, the κ lines are left alone.
    let plain = fit_with(&[], &[], &[], &[], &[], &[]);
    let before = text.render();
    apply(&mut text, ModelEdit::SeedInits(&plain));
    assert_eq!(text.render(), before);
}

// ── VariabilityText::read ─────────────────────────────────────────────────

#[test]
fn variability_text_reads_etas_kappas_blocks_and_the_canonical_flag() {
    let src = BASE
        .replace("  CL = TVCL * exp(ETA_CL)", "  CL = TVCL * exp(ETA_CL + KAPPA_CL)")
        .replace("  V  = TVV  * exp(ETA_V)", "  V  = TVV  * (1 + ETA_V)")
        .replace("  omega ETA_KA ~ 0.30", "  omega ETA_KA ~ 0.5 (sd) FIX")
        .replace("  sigma PROP_ERR", "  kappa KAPPA_CL ~ 0.01\n  sigma PROP_ERR");
    let text = ModelText::parse(&src).unwrap();
    let v = VariabilityText::read(&text).unwrap();
    let cl = v.parameter("CL").unwrap();
    assert_eq!(cl.eta.as_deref(), Some("ETA_CL"));
    assert_eq!(cl.kappa.as_deref(), Some("KAPPA_CL"));
    assert!(cl.canonical);
    let vv = v.parameter("V").unwrap();
    assert_eq!(vv.eta.as_deref(), Some("ETA_V"));
    assert!(!vv.canonical, "a proportional η is not the canonical form");
    assert_eq!(vv.mentions, vec!["ETA_V".to_string()]);
    let ka = v.parameter("KA").unwrap();
    assert!(ka.canonical && ka.kappa.is_none());
    assert!(v.is_fixed("ETA_KA"));
    assert!(!v.is_fixed("ETA_CL"));
    assert!((v.variance("ETA_KA").unwrap() - 0.25).abs() < 1e-12);
    assert_eq!(v.kappas.len(), 1);
    assert_eq!(v.with_eta().count(), 3);
    assert_eq!(v.with_kappa().count(), 1);
    assert!(v.omega_block_of("ETA_CL").is_none());

    // A block reads as one, with its flag, and a parameter with no random
    // effect at all is canonical when it is a product.
    let mut text = base();
    apply(&mut text, ModelEdit::SetOmegaBlock(vec!["ETA_CL".into(), "ETA_V".into()]));
    apply(&mut text, ModelEdit::DropIiv { param: "KA".into() });
    let v = VariabilityText::read(&text).unwrap();
    assert_eq!(
        v.omega_block_of("ETA_V").map(|b| b.names.clone()),
        Some(vec!["ETA_CL".to_string(), "ETA_V".to_string()])
    );
    assert!(v.variance("ETA_CL").is_none(), "a blocked η has no diagonal init");
    let ka = v.parameter("KA").unwrap();
    assert!(ka.canonical && ka.eta.is_none() && ka.mentions.is_empty());
    // Two η on one line: neither is *the* η, and the line is not canonical.
    let src = BASE.replace("  CL = TVCL * exp(ETA_CL)", "  CL = TVCL * exp(ETA_CL + ETA_V)");
    let v = VariabilityText::read(&ModelText::parse(&src).unwrap()).unwrap();
    let cl = v.parameter("CL").unwrap();
    assert!(!cl.canonical);
    assert_eq!(cl.mentions.len(), 2);
}

// ── The ODE engine (#1257) ──────────────────────────────────────────────────

/// Michaelis-Menten elimination: the disposition line becomes an
/// `ode_template`, `[odes]` carries exactly the one equation the variant
/// changes, and the Michaelis constant is declared even though no binding
/// names it.
#[test]
fn set_structural_ode_writes_the_template_line_and_one_override() {
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetStructural(
            StructuralSpec::new(
                "one_cpt_oral",
                vec![
                    ("cl".into(), "CL".into()),
                    ("v".into(), "V".into()),
                    ("ka".into(), "KA".into()),
                ],
                vec![NewParameter::new("KM", "TVKM", 5.0, 0.0, 100.0)],
            )
            .ode(InputForm::Template, EliminationForm::MichaelisMenten { km: "KM".into() }),
        ),
    );
    let out = text.render();
    assert!(out.contains("ode_template one_cpt_oral(cl=CL, v=V, ka=KA)"), "{out}");
    assert!(!out.contains("pk one_cpt_oral"), "{out}");
    assert!(out.contains("[odes]"), "{out}");
    // Only `central` changes: the depot equation is the template's own and
    // must not be repeated as an override.
    assert_eq!(text.block_lines("odes").len(), 1, "{out}");
    assert_eq!(
        text.block_lines("odes")[0],
        "d/dt(central) = KA * depot - ((CL * KM / (KM + central / V)) / V) * central"
    );
    assert!(out.contains("KM = TVKM"), "{out}");
    assert!(out.contains("theta TVKM(5.0, 0.0, 100.0)"), "{out}");
}

/// The default variant is the generated disposition unchanged, so it writes
/// no override — and therefore no `[odes]` block at all.
#[test]
fn set_structural_ode_default_variant_writes_no_override() {
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetStructural(
            StructuralSpec::new(
                "one_cpt_oral",
                vec![
                    ("cl".into(), "CL".into()),
                    ("v".into(), "V".into()),
                    ("ka".into(), "KA".into()),
                ],
                vec![],
            )
            .ode(InputForm::Template, EliminationForm::FirstOrder),
        ),
    );
    let out = text.render();
    assert!(out.contains("ode_template one_cpt_oral"), "{out}");
    assert!(!out.contains("[odes]"), "{out}");
}

/// Zero-order absorption drops the depot: the template is the `*_iv` one, the
/// input function feeds `central`, and `KA` — now bound by nothing — is
/// pruned with its θ and η.
#[test]
fn set_structural_ode_zero_order_absorption_prunes_the_absorption_rate() {
    let mut text = base();
    apply(
        &mut text,
        ModelEdit::SetStructural(
            StructuralSpec::new(
                "one_cpt_iv",
                vec![("cl".into(), "CL".into()), ("v".into(), "V".into())],
                vec![NewParameter::new("DUR", "TVDUR", 2.0, 0.0, 24.0)],
            )
            .ode(InputForm::ZeroOrder { dur: "DUR".into() }, EliminationForm::FirstOrder),
        ),
    );
    let out = text.render();
    assert_eq!(
        text.block_lines("odes"),
        vec!["d/dt(central) = zero_order(dur=DUR) - (CL/V) * central"],
        "{out}"
    );
    assert!(!out.contains("KA"), "the absorption rate is gone: {out}");
    assert!(!out.contains("ETA_KA"), "{out}");
}

/// Moving back to an analytic template clears the `[odes]` block: an ODE-only
/// input function beside a `pk` line is a hard parse error, so a stale
/// override would make the candidate uncompilable rather than analytic.
#[test]
fn set_structural_back_to_pk_clears_the_odes_block() {
    let mut text = base();
    let ode = StructuralSpec::new(
        "one_cpt_iv",
        vec![("cl".into(), "CL".into()), ("v".into(), "V".into())],
        vec![NewParameter::new("DUR", "TVDUR", 2.0, 0.0, 24.0)],
    )
    .ode(InputForm::ZeroOrder { dur: "DUR".into() }, EliminationForm::FirstOrder);
    apply(&mut text, ModelEdit::SetStructural(ode));
    assert!(!text.block_lines("odes").is_empty());
    apply(
        &mut text,
        ModelEdit::SetStructural(StructuralSpec::new(
            "one_cpt_iv",
            vec![("cl".into(), "CL".into()), ("v".into(), "V".into())],
            vec![],
        )),
    );
    let out = text.render();
    assert!(out.contains("pk one_cpt_iv(cl=CL, v=V)"), "{out}");
    assert!(!out.contains("[odes]"), "{out}");
    assert!(!out.contains("zero_order"), "{out}");
    // The duration is unreferenced now and goes with the override.
    assert!(!out.contains("DUR"), "{out}");
}

/// `ode_template` takes only the disposition roles, so a bound lag time is
/// carried as the reserved-name alias the ODE engine reads it off — and only
/// when the bound variable is not already spelled that way.
#[test]
fn set_structural_ode_aliases_a_non_reserved_lagtime_binding() {
    let with_lag = BASE.replace(
        "  pk one_cpt_oral(cl=CL, v=V, ka=KA)",
        "  pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=TLAG)",
    );
    let with_lag = with_lag
        .replace("  KA = TVKA * exp(ETA_KA)", "  KA   = TVKA * exp(ETA_KA)\n  TLAG = TVLAG");
    let with_lag = with_lag.replace(
        "  theta TVKA(1.5, 0.01, 50.0)",
        "  theta TVKA(1.5, 0.01, 50.0)\n  theta TVLAG(0.5, 0.0, 5.0)",
    );
    let mut text = ModelText::parse(&with_lag).unwrap();
    apply(
        &mut text,
        ModelEdit::SetStructural(
            StructuralSpec::new(
                "one_cpt_oral",
                vec![
                    ("cl".into(), "CL".into()),
                    ("v".into(), "V".into()),
                    ("ka".into(), "KA".into()),
                    ("lagtime".into(), "TLAG".into()),
                ],
                vec![],
            )
            .ode(InputForm::Template, EliminationForm::FirstOrder),
        ),
    );
    let out = text.render();
    assert!(
        out.contains("ode_template one_cpt_oral(cl=CL, v=V, ka=KA)"),
        "the lag time is not a template role: {out}"
    );
    assert!(out.contains("lagtime = TLAG"), "{out}");
    // …and the alias keeps the parameter alive through the pruner, which sees
    // no other reference to it.
    assert!(out.contains("TLAG = TVLAG"), "{out}");
    assert!(out.contains("theta TVLAG("), "{out}");

    // Back to analytic: the alias goes, or the model would declare a
    // parameter named `lagtime` beside the `pk` line's own role.
    apply(
        &mut text,
        ModelEdit::SetStructural(StructuralSpec::new(
            "one_cpt_oral",
            vec![
                ("cl".into(), "CL".into()),
                ("v".into(), "V".into()),
                ("ka".into(), "KA".into()),
                ("lagtime".into(), "TLAG".into()),
            ],
            vec![],
        )),
    );
    let out = text.render();
    assert!(out.contains("pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=TLAG)"), "{out}");
    assert!(!out.contains("lagtime = TLAG"), "{out}");
    assert!(out.contains("TLAG = TVLAG"), "{out}");
}

/// A binding already spelled `ALAG` routes to the lag slot by itself;
/// aliasing it would declare the slot twice, which the parser rejects.
#[test]
fn set_structural_ode_does_not_alias_a_reserved_spelling() {
    let with_lag = BASE
        .replace(
            "  pk one_cpt_oral(cl=CL, v=V, ka=KA)",
            "  pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=ALAG)",
        )
        .replace("  KA = TVKA * exp(ETA_KA)", "  KA   = TVKA * exp(ETA_KA)\n  ALAG = TVLAG")
        .replace(
            "  theta TVKA(1.5, 0.01, 50.0)",
            "  theta TVKA(1.5, 0.01, 50.0)\n  theta TVLAG(0.5, 0.0, 5.0)",
        );
    let mut text = ModelText::parse(&with_lag).unwrap();
    apply(
        &mut text,
        ModelEdit::SetStructural(
            StructuralSpec::new(
                "one_cpt_oral",
                vec![
                    ("cl".into(), "CL".into()),
                    ("v".into(), "V".into()),
                    ("ka".into(), "KA".into()),
                    ("lagtime".into(), "ALAG".into()),
                ],
                vec![],
            )
            .ode(InputForm::Template, EliminationForm::FirstOrder),
        ),
    );
    let out = text.render();
    assert!(!out.contains("lagtime = ALAG"), "{out}");
    // The reserved name is what keeps it alive — nothing else mentions it.
    assert!(out.contains("ALAG = TVLAG"), "{out}");
}

/// The one-implementation check at the edit layer: an `ode_template` swap
/// that changes nothing about the disposition writes byte-identical text to
/// the `pk` swap, apart from the keyword and the absent `[odes]` block.
#[test]
fn set_structural_ode_and_pk_agree_on_everything_but_the_keyword() {
    let mut a = base();
    let mut b = base();
    let bindings = vec![
        ("cl".into(), "CL".into()),
        ("v1".into(), "V".into()),
        ("q".into(), "Q".into()),
        ("v2".into(), "V2".into()),
        ("ka".into(), "KA".into()),
    ];
    let new = || {
        vec![
            NewParameter::new("Q", "TVQ", 2.0, 0.01, 100.0),
            NewParameter::new("V2", "TVV2", 20.0, 0.1, 1000.0),
        ]
    };
    apply(
        &mut a,
        ModelEdit::SetStructural(StructuralSpec::new("two_cpt_oral", bindings.clone(), new())),
    );
    apply(
        &mut b,
        ModelEdit::SetStructural(
            StructuralSpec::new("two_cpt_oral", bindings, new())
                .ode(InputForm::Template, EliminationForm::FirstOrder),
        ),
    );
    assert_eq!(a.render().replace("pk two_cpt", "ode_template two_cpt"), b.render());
}

/// Applying the same ODE swap twice must not consume the model's lag time
/// (review of #1292).
///
/// The alias cleanup deletes a reserved-name *bridge*; `ALAG = TVLAG` is not
/// one — it is the lag time itself, declared under a spelling the engine
/// routes. Deleting it on the second edit left the model with no lag
/// declaration at all (the rewrite loop skips a binding already spelled
/// `ALAG`), and the pruner then took `TVLAG` with it: a silent reset to zero
/// on any stepwise search that moved twice.
#[test]
fn a_second_ode_swap_keeps_a_canonical_reserved_declaration() {
    let with_lag = BASE
        .replace(
            "  pk one_cpt_oral(cl=CL, v=V, ka=KA)",
            "  pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=ALAG)",
        )
        .replace("  KA = TVKA * exp(ETA_KA)", "  KA   = TVKA * exp(ETA_KA)\n  ALAG = TVLAG")
        .replace(
            "  theta TVKA(1.5, 0.01, 50.0)",
            "  theta TVKA(1.5, 0.01, 50.0)\n  theta TVLAG(0.5, 0.0, 5.0)",
        );
    let mut text = ModelText::parse(&with_lag).unwrap();
    let spec = || {
        StructuralSpec::new(
            "one_cpt_oral",
            vec![
                ("cl".into(), "CL".into()),
                ("v".into(), "V".into()),
                ("ka".into(), "KA".into()),
                ("lagtime".into(), "ALAG".into()),
            ],
            vec![],
        )
        .ode(InputForm::Template, EliminationForm::FirstOrder)
    };
    apply(&mut text, ModelEdit::SetStructural(spec()));
    let once = text.render();
    assert!(once.contains("ALAG = TVLAG"), "{once}");
    // The second edit is the one that used to eat it.
    apply(&mut text, ModelEdit::SetStructural(spec()));
    let twice = text.render();
    assert!(twice.contains("ALAG = TVLAG"), "{twice}");
    assert!(twice.contains("theta TVLAG("), "{twice}");
    assert_eq!(once, twice, "an idempotent edit must be idempotent");
}

/// The same for bioavailability, in the shape that makes the discrimination
/// load-bearing: `F = THETA_F` reads exactly like an alias — a reserved name
/// assigned a bare identifier — and is a declaration, because what it names
/// is a θ rather than another individual parameter.
#[test]
fn an_ode_swap_keeps_a_bioavailability_declaration() {
    let with_f = BASE
        .replace(
            "  pk one_cpt_oral(cl=CL, v=V, ka=KA)",
            "  pk one_cpt_oral(cl=CL, v=V, ka=KA, f=F)",
        )
        .replace("  KA = TVKA * exp(ETA_KA)", "  KA = TVKA * exp(ETA_KA)\n  F  = THETA_F")
        .replace(
            "  theta TVKA(1.5, 0.01, 50.0)",
            "  theta TVKA(1.5, 0.01, 50.0)\n  theta THETA_F(0.7, 0.001, 0.999)",
        );
    let mut text = ModelText::parse(&with_f).unwrap();
    let spec = || {
        StructuralSpec::new(
            "one_cpt_oral",
            vec![
                ("cl".into(), "CL".into()),
                ("v".into(), "V".into()),
                ("ka".into(), "KA".into()),
                ("f".into(), "F".into()),
            ],
            vec![],
        )
        .ode(InputForm::Template, EliminationForm::FirstOrder)
    };
    apply(&mut text, ModelEdit::SetStructural(spec()));
    apply(&mut text, ModelEdit::SetStructural(spec()));
    let out = text.render();
    assert!(out.contains("F  = THETA_F"), "{out}");
    assert!(out.contains("theta THETA_F("), "{out}");
    // …and no alias was invented for a name that already routes.
    assert!(!out.contains("\n  f = F"), "{out}");
}

/// An alias *is* still dropped when it has to be — the property the narrowed
/// rule must not have given up. Here the second swap moves the lag time to a
/// freshly declared `ALAG`, so the stale bridge has to go: left behind, the
/// model would declare the lag slot twice and `ode_param_slots` would reject
/// it.
#[test]
fn a_stale_alias_is_still_dropped_when_the_binding_moves() {
    let with_lag = BASE
        .replace(
            "  pk one_cpt_oral(cl=CL, v=V, ka=KA)",
            "  pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=TLAG)",
        )
        .replace("  KA = TVKA * exp(ETA_KA)", "  KA   = TVKA * exp(ETA_KA)\n  TLAG = TVLAG")
        .replace(
            "  theta TVKA(1.5, 0.01, 50.0)",
            "  theta TVKA(1.5, 0.01, 50.0)\n  theta TVLAG(0.5, 0.0, 5.0)",
        );
    let mut text = ModelText::parse(&with_lag).unwrap();
    let ode = |var: &str, new: Vec<NewParameter>| {
        StructuralSpec::new(
            "one_cpt_oral",
            vec![
                ("cl".into(), "CL".into()),
                ("v".into(), "V".into()),
                ("ka".into(), "KA".into()),
                ("lagtime".into(), var.to_string()),
            ],
            new,
        )
        .ode(InputForm::Template, EliminationForm::FirstOrder)
    };
    apply(&mut text, ModelEdit::SetStructural(ode("TLAG", vec![])));
    assert!(text.render().contains("lagtime = TLAG"));
    apply(
        &mut text,
        ModelEdit::SetStructural(ode(
            "ALAG",
            vec![NewParameter::new("ALAG", "TVALAG", 0.25, 0.0, 5.0)],
        )),
    );
    let out = text.render();
    assert!(out.contains("ALAG = TVALAG"), "{out}");
    assert!(
        !out.contains("lagtime = TLAG"),
        "the stale bridge would declare the lag slot twice: {out}"
    );
    // The parameter it bridged to is unreferenced now and goes with it.
    assert!(!out.contains("TLAG"), "{out}");
    assert!(!out.contains("TVLAG("), "{out}");
}

#[test]
fn the_additive_operator_is_rendered_as_a_trailing_token_and_parses_back() {
    // The operator has to survive an edit → text → parse round trip: a search
    // that proposes an additive relation writes the line here and reads the
    // relation back off the parsed model.
    let mut add = power_on_wt();
    add.op = CovariateOp::Add;
    add.center = Some(CovariateStat::Literal(70.0));
    assert_eq!(add.render(), "CL ~ WT power(center = 70) + => THETA_CL_WT(0.75, 0.01, 5.0)");
    // `*` is the default and is left unwritten, so an edit passing a
    // multiplicative relation through does not rewrite the line.
    let mut mul = add.clone();
    mul.op = CovariateOp::Multiply;
    assert_eq!(mul.render(), "CL ~ WT power(center = 70) => THETA_CL_WT(0.75, 0.01, 5.0)");

    let mut text = base();
    apply(&mut text, ModelEdit::AddCovariateRelation(add.clone()));
    let parsed = crate::parser::model_parser::parse_full_model(&text.render())
        .unwrap_or_else(|e| panic!("the edited model must parse: {e}"));
    let relations =
        parsed.model.covariate_model.as_ref().expect("the block is recorded").relations.clone();
    assert_eq!(relations.len(), 1);
    assert_eq!(relations[0].op, CovariateOp::Add);
    // …and back out again: `From<&CovariateRelation>` is what a search uses to
    // re-propose a relation it found in the parent model.
    assert_eq!(Relation::from(&relations[0]).op, CovariateOp::Add);
}

// ── names the engine reads without any equation mentioning them (#2789) ─────

/// A dose route's model around one parameter under test: `{name} = TVX *
/// exp(KAPPA_X)`, which nothing in the file reads, beside a `CL ~ WT` relation
/// to drop. The κ is the shape #2789 was reported on; the θ and κ are what the
/// pruner takes with the name when it wrongly calls it dead.
fn model_around(structural: &str, name: &str) -> ModelText {
    ModelText::parse(&format!(
        "\
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV(40.0, 1.0, 500.0)
  theta TVKA(1.0, 0.01, 10.0)
  theta TVX(1.0, 0.01, 10.0)
  omega ETA_CL ~ 0.09
  kappa KAPPA_X ~ 0.04
  sigma PROP_ERR ~ 0.02 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA
  {name} = TVX * exp(KAPPA_X)

[structural_model]
{structural}

[covariates]
  WT continuous

[covariate_model]
  CL ~ WT power(center = median)

[error_model]
  DV ~ proportional(PROP_ERR)
"
    ))
    .unwrap()
}

const ANALYTIC_ROUTE: &str = "  pk one_cpt_oral(cl=CL, v=V, ka=KA)";
const ODE_ROUTE: &str = "  ode(states=[depot, central])

[odes]
  d/dt(depot)   = -KA * depot
  d/dt(central) = KA * depot - CL/V * central

[scaling]
  y = central / V";
const TEMPLATE_ROUTE: &str = "  ode_template one_cpt_oral(cl=CL, v=V, ka=KA)";
const NO_ROUTE: &str = "  y = CL + V + KA";

fn drop_relation(text: &mut ModelText) {
    apply(text, ModelEdit::DropCovariateRelation { param: "CL".into(), cov: "WT".into() });
    assert!(text.block_lines("covariate_model").is_empty());
}

fn assert_survives(structural: &str, name: &str) {
    let mut text = model_around(structural, name);
    drop_relation(&mut text);
    let indiv = text.block_lines("individual_parameters");
    let params = text.block_lines("parameters");
    assert!(
        indiv.contains(&format!("{name} = TVX * exp(KAPPA_X)")),
        "`{name}` was pruned under {structural:?}: {indiv:?}"
    );
    for kept in ["theta TVX(", "kappa KAPPA_X"] {
        assert!(
            params.iter().any(|l| l.starts_with(kept)),
            "`{kept}` was pruned with `{name}` under {structural:?}: {params:?}"
        );
    }
}

fn assert_pruned(structural: &str, name: &str) {
    let mut text = model_around(structural, name);
    drop_relation(&mut text);
    let indiv = text.block_lines("individual_parameters");
    let params = text.block_lines("parameters");
    assert!(
        !indiv.iter().any(|l| l.starts_with(&format!("{name} ="))),
        "`{name}` survived under {structural:?}: {indiv:?}"
    );
    assert!(
        !params.iter().any(|l| l.contains("TVX") || l.contains("KAPPA_X")),
        "`{name}`'s θ or κ survived under {structural:?}: {params:?}"
    );
    // The control: the pruner ran on a model that kept everything else.
    assert!(indiv.contains(&"KA = TVKA".to_string()), "{indiv:?}");
}

#[test]
fn dropping_a_relation_keeps_a_modeled_duration_and_its_theta_and_kappa() {
    // The #2789 report: `D1` feeds `RATE=-2` doses and appears on no `pk` line.
    assert_survives(ANALYTIC_ROUTE, "D1");
}

#[test]
fn every_attribute_the_analytic_engine_reads_by_name_survives_a_prune() {
    for name in ["D1", "D2", "R1", "R2", "d1", "r1"] {
        assert_survives(ANALYTIC_ROUTE, name);
    }
}

#[test]
fn every_attribute_the_ode_engine_reads_by_name_survives_a_prune() {
    for route in [ODE_ROUTE, TEMPLATE_ROUTE] {
        for name in [
            "D1", "D2", "R1", "R2", "F1", "F2", "ALAG1", "LAGTIME2", "F", "ALAG", "LAGTIME",
            "lagtime", "f",
        ] {
            assert_survives(route, name);
        }
    }
}

/// The differential half: each of these sits one character or one route from
/// a name that survives above, and each is really unused where it stands.
#[test]
fn a_parameter_nothing_reads_is_still_pruned() {
    for name in ["UNUSED", "D0", "R0", "DUR1", "D1X"] {
        for route in [ANALYTIC_ROUTE, ODE_ROUTE, TEMPLATE_ROUTE] {
            assert_pruned(route, name);
        }
    }
    // A bare analytic F / lag reaches the dose only through the `pk` line's
    // roles, so one the line does not bind is dead. An indexed name is read by
    // name since #3620, so it survives.
    for name in ["F", "ALAG", "LAGTIME"] {
        assert_pruned(ANALYTIC_ROUTE, name);
    }
    for name in ["F1", "ALAG1", "LAGTIME1", "F2", "ALAG2"] {
        assert_survives(ANALYTIC_ROUTE, name);
    }
    // Nothing is dosed on a compartment-free model, so no name is load-bearing.
    for name in ["D1", "R1", "F1", "ALAG1", "F", "ALAG"] {
        assert_pruned(NO_ROUTE, name);
    }
}

/// The engine looks these names up among individual parameters only, so a θ, or
/// a κ, spelled like a dose attribute dies with the last thing that read it.
#[test]
fn a_theta_or_kappa_named_like_a_dose_attribute_is_still_pruned() {
    for (route, theta, kappa) in [
        (ANALYTIC_ROUTE, "D1", "R1"),
        (ODE_ROUTE, "D1", "R1"),
        (ODE_ROUTE, "F1", "ALAG1"),
        (ODE_ROUTE, "F", "ALAG"),
        (TEMPLATE_ROUTE, "D1", "R1"),
    ] {
        let src =
            model_around(route, "UNUSED").render().replace("TVX", theta).replace("KAPPA_X", kappa);
        let mut text = ModelText::parse(&src).unwrap();
        drop_relation(&mut text);
        let params = text.block_lines("parameters");
        assert!(
            !params.iter().any(|l| l.starts_with(&format!("theta {theta}("))
                || l.starts_with(&format!("kappa {kappa} "))),
            "`{theta}` or `{kappa}` survived under {route:?}: {params:?}"
        );
        // The control: the pruner reached them through `UNUSED`, and stopped.
        assert!(params.iter().any(|l| l.starts_with("theta TVKA(")), "{params:?}");
    }
}

#[test]
fn an_analytic_f_the_pk_line_binds_survives_because_the_line_reads_it() {
    assert_survives("  pk one_cpt_oral(cl=CL, v=V, ka=KA, f=F1)", "F1");
}

/// An edited model has to reach the fitter, not only look right: this is the
/// step #2789's backward candidates died on.
#[test]
fn a_pruned_model_keeps_its_modeled_duration_through_the_parser() {
    let mut text = model_around(ANALYTIC_ROUTE, "D1");
    drop_relation(&mut text);
    let model = crate::parser::model_parser::parse_model_string(&text.render()).unwrap();
    assert!(model.indiv_param_names.iter().any(|n| n == "D1"));
    assert!(model
        .active_dose_attr_map()
        .indexed_slot(crate::types::DoseAttr::Duration, 1)
        .is_some());
}

/// The other caller of the pruner. `D1` sits on no `pk` line, so a swap that
/// rewrites the line has to leave it alone while it still takes `Q` and `V2`.
#[test]
fn set_structural_keeps_a_modeled_duration_while_it_prunes_the_rest() {
    let src = TWO_CPT.replace("[structural_model]", "  D1 = TVD1\n\n[structural_model]");
    let src = src.replacen("[parameters]\n", "[parameters]\n  theta TVD1(1.0, 0.01, 10.0)\n", 1);
    let mut text = ModelText::parse(&src).unwrap();
    apply(&mut text, narrow_to_one_cpt());
    let indiv = text.block_lines("individual_parameters");
    assert!(indiv.contains(&"D1 = TVD1".to_string()), "{indiv:?}");
    assert!(!indiv.iter().any(|l| l.starts_with("V2 =")), "{indiv:?}");
    let params = text.block_lines("parameters");
    assert!(params.iter().any(|l| l.contains("TVD1")), "{params:?}");
}

/// `DropIiv` / `DropIov` delete only the random effect they name and never run
/// the pruner, so a by-name attribute keeps its line and θ. Pinned because the
/// issue asked, and because routing them through the pruner would be natural.
#[test]
fn dropping_a_random_effect_off_a_modeled_duration_keeps_the_duration() {
    let mut text = model_around(ANALYTIC_ROUTE, "D1");
    apply(&mut text, ModelEdit::DropIov { param: "D1".into() });
    let indiv = text.block_lines("individual_parameters");
    assert!(indiv.contains(&"D1 = TVX".to_string()), "{indiv:?}");

    apply(
        &mut text,
        ModelEdit::AddIiv {
            param: "D1".into(),
            form: IivForm::Exponential { eta: "ETA_D1".into(), variance: 0.1 },
        },
    );
    apply(&mut text, ModelEdit::DropIiv { param: "D1".into() });
    let indiv = text.block_lines("individual_parameters");
    assert!(indiv.contains(&"D1 = TVX".to_string()), "{indiv:?}");
}

// ── [eta_shape] (#1721 review) ─────────────────────────────────────────────

const SHAPED: &str = "[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  sigma PROP_ERR ~ 0.02

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)

[eta_shape]
  ETA_CL ~ boxcox()

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP_ERR)
";

/// Dropping a shaped ETA removes its `[eta_shape]` line with its omega, and the edited
/// model parses. Dies under: the shape line left behind ("not a declared ETA"), or kept
/// alive as a reader so the omega stays.
#[test]
fn drop_iiv_takes_the_eta_shape_line_with_it() {
    let mut text = ModelText::parse(SHAPED).unwrap();
    apply(&mut text, ModelEdit::DropIiv { param: "CL".into() });
    let out = text.render();
    assert!(!out.contains("ETA_CL"), "{out}");
    crate::parser::model_parser::parse_model_string(&out).unwrap_or_else(|e| panic!("{e}\n{out}"));
}

/// `SeedInits` carries an auto-declared shape θ over: the `[eta_shape]` line names it and
/// `[parameters]` declares it at the fitted value, so a warm start does not restart λ at
/// 0.01. Dies under: the auto-declared θ skipped.
#[test]
fn seed_inits_carries_an_auto_declared_shape_theta() {
    let fit = fit_with(&["TVCL", "LAMBDA_ETA_CL"], &[0.3, -0.42], &["ETA_CL"], &[0.1], &[], &[]);
    let mut text = ModelText::parse(SHAPED).unwrap();
    apply(&mut text, ModelEdit::SeedInits(&fit));
    assert!(text.block_lines("eta_shape").contains(&"ETA_CL ~ boxcox(LAMBDA_ETA_CL)".to_string()));
    assert!(
        text.block_lines("parameters").contains(&"theta LAMBDA_ETA_CL(-0.42, -3, 3)".to_string()),
        "{:?}",
        text.block_lines("parameters")
    );
    let m = crate::parser::model_parser::parse_model_string(&text.render()).unwrap();
    let k = m.theta_names.iter().position(|n| n == "LAMBDA_ETA_CL").unwrap();
    assert_eq!(m.default_params.theta[k], -0.42);
}

/// `set_option` writes the line the parser reads: the last one that states the key, with its
/// comment kept. A missing key or block is added, and a value that would be cut is refused.
#[test]
fn set_option_edits_the_line_the_parser_reads() {
    let mut text = ModelText::parse("[simulation]\n  seed = 1\n  seed = 2  # last wins\n").unwrap();
    text.set_option("simulation", "seed", "9").unwrap();
    text.set_option("simulation", "n_sim", "3").unwrap();
    text.set_option("data", "path", "a b.csv").unwrap();
    assert_eq!(
        text.render(),
        "[simulation]\n  seed = 1\n  seed = 9  # last wins\n  n_sim = 3\n\n[data]\n  path = a b.csv\n"
    );
    assert!(text.set_option("data", "path", "a#b.csv").unwrap_err().contains("comment marker"));
    // `[data]` reads `PATH` too, and its last line wins.
    let mut text = ModelText::parse("[data]\n  path = a.csv\n  PATH = b.csv\n").unwrap();
    text.set_option("data", "path", "c.csv").unwrap();
    assert_eq!(text.render(), "[data]\n  path = a.csv\n  PATH = c.csv\n");
    // So does `[priors]` its `FROM_FIT`, and it refuses a second one.
    let mut text = ModelText::parse("[priors]\n  FROM_FIT = a.fitrx\n").unwrap();
    text.set_option("priors", "from_fit", "b.fitrx").unwrap();
    assert_eq!(text.render(), "[priors]\n  FROM_FIT = b.fitrx\n");
}
