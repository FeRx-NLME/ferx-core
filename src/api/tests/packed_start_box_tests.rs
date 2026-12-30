//! `check_packed_start_in_box` — an initial estimate that packs **strictly**
//! outside its own box and is silently clamped onto it (#1251).
//!
//! Each test names the regression it exists to catch, and the mutation that
//! must redden it is recorded in the PR. Four shapes AGENTS.md warns about are
//! handled explicitly here:
//!
//! * The equality case asserts the **mechanism** (`packed == bound`, so the
//!   clamp is a no-op) alongside the verdict, so widening either comparison to
//!   `<=` / `>=` reddens it for the stated reason rather than by coincidence.
//! * The `FIX` case likewise asserts `lower == upper == packed`, which is *why*
//!   a FIX-ed coordinate is never out of box — there is deliberately no mask
//!   consult in the predicate to mutate.
//! * The partition test asserts two **sets** of `(index, side)` — disjoint and
//!   together exhaustive over the out-of-box coordinates — not `len() == 1` on
//!   a one-coordinate fixture, which would stay green if a whole kind moved
//!   from one consumer to the other.
//! * The eval-only test asserts the straddle: the same start with
//!   `outer_maxiter = 0` and with `= 1`, so it cannot become a tautology if the
//!   predicate stops firing altogether.

use super::*;
use crate::diagnostics::Severity;
use crate::estimation::parameterization::{
    coordinate_kinds, coordinates_outside_bounds, pack_params, pack_with_bounds, BoxSide,
    PackedCoordKind,
};

/// A minimal one-compartment IV model whose `[parameters]` block is spliced in
/// whole, so each test declares exactly the shape it is about. Mirrors the
/// sibling `variance_init_rail_tests.rs` helper.
fn model_with_parameters(params_block: &str) -> CompiledModel {
    let src = format!(
        "[parameters]\n{params_block}\n\
         \n\
         [individual_parameters]\n\
         CL = TVCL * exp(ETA_CL)\n\
         V  = TVV\n\
         \n\
         [structural_model]\n\
         pk one_cpt_iv(cl=CL, v=V)\n\
         \n\
         [error_model]\n\
         DV ~ proportional(PROP_ERR)\n"
    );
    crate::parser::model_parser::parse_model_string(&src)
        .unwrap_or_else(|e| panic!("model must parse: {e}\n--- source ---\n{src}"))
}

/// The default `[parameters]` block with the `theta TVCL` line substituted in.
fn params_with_theta(theta_line: &str) -> String {
    format!(
        "  {theta_line}\n\
         \x20 theta TVV(50.0, 0.1, 500.0)\n\
         \x20 omega ETA_CL ~ 0.09\n\
         \x20 sigma PROP_ERR ~ 0.04\n"
    )
}

/// The default `[parameters]` block with the `omega ETA_CL` line substituted in.
fn params_with_omega(omega_line: &str) -> String {
    format!(
        "  theta TVCL(5.0, 0.001, 100.0)\n\
         \x20 theta TVV(50.0, 0.1, 500.0)\n\
         \x20 {omega_line}\n\
         \x20 sigma PROP_ERR ~ 0.04\n"
    )
}

/// The default `[parameters]` block with the `sigma PROP_ERR` line substituted in.
fn params_with_sigma(sigma_line: &str) -> String {
    format!(
        "  theta TVCL(5.0, 0.001, 100.0)\n\
         \x20 theta TVV(50.0, 0.1, 500.0)\n\
         \x20 omega ETA_CL ~ 0.09\n\
         \x20 {sigma_line}\n"
    )
}

/// A two-eta model, so a `block_omega` has an off-diagonal to be out of box on.
/// `model_with_parameters`' one-eta model cannot express one at all, which is
/// why the `OmegaOffDiagonal` arm had no fixture until #1309's review.
fn block_omega_model(omega_line: &str) -> CompiledModel {
    let src = format!(
        "[parameters]\n\
         \x20 theta TVCL(5.0, 0.001, 100.0)\n\
         \x20 theta TVV(50.0, 0.1, 500.0)\n\
         \x20 {omega_line}\n\
         \x20 sigma PROP_ERR ~ 0.04\n\
         \n\
         [individual_parameters]\n\
         CL = TVCL * exp(ETA_CL)\n\
         V  = TVV * exp(ETA_V)\n\
         \n\
         [structural_model]\n\
         pk one_cpt_iv(cl=CL, v=V)\n\
         \n\
         [error_model]\n\
         DV ~ proportional(PROP_ERR)\n"
    );
    crate::parser::model_parser::parse_model_string(&src)
        .unwrap_or_else(|e| panic!("model must parse: {e}\n--- source ---\n{src}"))
}

/// The check as an ordinary fit would run it (`outer_maxiter` > 0, so the
/// eval-only exemption does not apply).
fn box_diags(params_block: &str) -> Vec<Diagnostic> {
    let model = model_with_parameters(params_block);
    check_packed_start_in_box(&model.default_params, &FitOptions::default())
}

/// An evaluation-only run: `maxiter = 0` and no stage that searches anyway.
fn eval_only() -> FitOptions {
    FitOptions { outer_maxiter: 0, ..FitOptions::default() }
}

/// The check on an evaluation-only run.
fn eval_only_diags(theta_line: &str) -> Vec<Diagnostic> {
    let model = model_with_parameters(&params_with_theta(theta_line));
    check_packed_start_in_box(&model.default_params, &eval_only())
}

fn only_message(diags: &[Diagnostic]) -> String {
    assert_eq!(
        diags.len(),
        1,
        "expected exactly one diagnostic, got {:#?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    diags[0].message.clone()
}

// ── T3: a θ strictly outside its own declared range is an error ─────────────

/// Regression: the shape #1251 is about, and the one
/// `docs/model-file/parameters.qmd` used to describe as untracked — a start
/// below its own declared lower bound is clamped onto it and the fit runs from
/// a value the user never wrote.
///
/// Three arms, each varying **one** thing against the same baseline: below the
/// lower, above the upper, and the identity-packed branch (a negative lower
/// bound opts out of log packing, so `compute_bounds` passes the declared
/// numbers through untouched and the comparison happens on a different scale).
#[test]
fn a_theta_start_strictly_outside_its_declared_range_is_an_error() {
    // Below the declared lower: `0.05 < 0.1`, and the clamp moves the start by
    // a factor of two — the plan's measured example.
    let below = box_diags(&params_with_theta("theta TVCL(0.05, 0.1, 10.0)"));
    let msg = only_message(&below);
    assert_eq!(below[0].code, "E_THETA_INIT_OUTSIDE_BOUNDS");
    assert!(below[0].is_error(), "a declared bound is the user's own: {msg}");
    assert!(msg.contains("TVCL"), "{msg}");
    assert!(msg.contains("below"), "{msg}");

    // Above the declared upper — the same coordinate, one number changed.
    let above = box_diags(&params_with_theta("theta TVCL(500.0, 0.1, 10.0)"));
    assert_eq!(above.len(), 1, "{above:#?}");
    assert_eq!(above[0].code, "E_THETA_INIT_OUTSIDE_BOUNDS");
    assert!(above[0].is_error());
    assert!(above[0].message.contains("above"), "{}", above[0].message);

    // Identity packing: a negative lower bound opts out of `ln`, so the packed
    // coordinate *is* the declared value and the box *is* the declared range.
    // Without its own arm a predicate written only for the log branch passes.
    let ident = box_diags(&params_with_theta("theta TVCL(-5.0, -1.0, 10.0)"));
    assert_eq!(ident.len(), 1, "{ident:#?}");
    assert_eq!(ident[0].code, "E_THETA_INIT_OUTSIDE_BOUNDS");
    assert!(ident[0].is_error());
    assert!(ident[0].message.contains("below"), "{}", ident[0].message);

    // And the baseline the three vary from reports nothing at all.
    assert!(
        box_diags(&params_with_theta("theta TVCL(5.0, 0.1, 10.0)")).is_empty(),
        "an in-range start must be silent"
    );
}

// ── T16 (#1309 review round 2): a declared lower bound of `0` ──────────────

/// Regression: judging the declared question on the **packed** scale, which
/// `pack_with_bounds` has already made unanswerable.
///
/// `pack_params` floors the *value* at `LOG_PACK_FLOOR` and `unpinned_bounds`
/// floors the *bound* at the same constant, so `theta TVCL(-5.0, 0.0, 10.0)`
/// arrives with `packed == lower == ln(1e-10)` and the packed comparison sees a
/// start sitting exactly on its bound. Measured at `9ed38f6c`: **zero**
/// diagnostics, while the fit begins from `1e-10` — neither the declared `-5`
/// nor the declared `0`. NM-TRAN rejects `$THETA (0, -5, 10)` with the same
/// error 24 the message cites.
///
/// A declared lower of `0` is not a corner: `theta TVLAG(0.0, 0.0, 12.0)` is
/// one of T3b's own live fixtures and T3's identity arm is
/// `theta TVCL(-5.0, -1.0, 10.0)`, so the fixture set was literally one number
/// away from this case and never crossed the two.
///
/// The **premise** is asserted first — that the packed comparison really is
/// blind here — so this cannot quietly become a test of the packed predicate
/// if the flooring ever changes.
///
/// The differential control is the second arm: `theta TVCL(1e-12, 0.0, 10.0)`
/// is *inside* its declared range (`1e-12 >= 0`) and must stay silent, even
/// though it too is moved to `1e-10` by the floor. Without it a predicate that
/// simply reported every sub-floor θ would pass. (That second move is the
/// `1e-10` invisibility deferred to #1307 — a different object, and not this
/// error's.)
#[test]
fn a_theta_below_a_declared_lower_bound_of_zero_is_still_an_error() {
    let params = params_with_theta("theta TVCL(-5.0, 0.0, 10.0)");
    let model = model_with_parameters(&params);
    let p = &model.default_params;

    // Premise: the packed walk cannot see this, because both sides floor.
    let start = pack_with_bounds(p);
    assert_eq!(
        start.packed[0].to_bits(),
        start.bounds.lower[0].to_bits(),
        "premise: value and bound both floor to ln(1e-10), so the packed          comparison is an equality — packed {} vs lower {}",
        start.packed[0],
        start.bounds.lower[0],
    );
    let kinds = coordinate_kinds(p);
    assert_eq!(
        coordinates_outside_bounds(&start, &kinds).count(),
        0,
        "premise: nothing is outside the packed box"
    );

    // …and the declared question is answered anyway.
    let diags = box_diags(&params);
    let msg = only_message(&diags);
    assert_eq!(diags[0].code, "E_THETA_INIT_OUTSIDE_BOUNDS");
    assert!(diags[0].is_error(), "{msg}");
    assert!(msg.contains("starts at -5e0"), "{msg}");
    assert!(msg.contains("below its own declared lower bound of 0e0"), "{msg}");
    // The message names where the fit really begins — the floor, not the
    // declared bound. `1e-10` formats as `1e-10` under `{:e}`.
    assert!(
        msg.contains("the fit begins from 1e-10"),
        "the start is clamped into the packed box, whose lower is the floor and          not the declared 0 — {msg}"
    );

    // Differential control: inside the declared range, so **this** error does
    // not fire. The floor still moves it, and since #1307 that is reported —
    // by its own code, which is what keeps the two facts separable.
    let control = box_diags(&params_with_theta("theta TVCL(1e-12, 0.0, 10.0)"));
    assert!(
        crate::diagnostics::first_error(&control).is_ok(),
        "1e-12 is inside [0, 10]; nothing here is an error — {control:#?}"
    );
    assert_eq!(
        control.iter().map(|d| d.code.as_str()).collect::<Vec<_>>().as_slice(),
        ["W_INIT_NOT_REPRESENTABLE"],
        "the floor moving 1e-12 to 1e-10 is #1307's object, not this error's"
    );
}

/// A **FIX**-ed θ outside its own declared range is not reported, and the
/// reason is not the reason it holds for every other coordinate.
///
/// T5 pins the Ω case, where the exclusion is structural: `pack_with_bounds`
/// sets `lower == upper == packed[i]`, so a strict inequality against the box
/// is false by construction and there is deliberately no mask consult to
/// mutate. `theta_outside_declared_range` never looks at that box — it compares
/// the declared numbers — so the pin is invisible to it and it needs an
/// explicit `theta_fixed` consult. Without one this fixture is refused with
/// `E_THETA_INIT_OUTSIDE_BOUNDS` while the fit would have run at exactly the
/// declared `0.05`, moving nothing: a false positive on a working model.
///
/// The premise is asserted first — the box really is pinned to the declared
/// value, so nothing is silently moved and there is nothing to report.
#[test]
fn a_fixed_theta_outside_its_declared_range_is_left_alone() {
    let params = params_with_theta("theta TVCL(0.05, 0.1, 10.0, FIX)");
    let model = model_with_parameters(&params);
    let p = &model.default_params;

    assert!(p.theta_fixed[0], "premise: the declaration is FIX-ed");
    let start = pack_with_bounds(p);
    assert_eq!(
        (start.bounds.lower[0].to_bits(), start.bounds.upper[0].to_bits()),
        (start.packed[0].to_bits(), start.packed[0].to_bits()),
        "premise: the box is pinned to the packed start, so the fit runs at \
         the declared 0.05 and the clamp moves nothing"
    );

    assert!(
        box_diags(&params).is_empty(),
        "a FIX-ed θ is fitted at its declared value; refusing it would break a \
         model that works"
    );
    // And the un-FIX-ed twin — one token changed — *is* refused, so this test
    // cannot pass by the check having stopped firing.
    let free = box_diags(&params_with_theta("theta TVCL(0.05, 0.1, 10.0)"));
    assert_eq!(free.len(), 1, "{free:#?}");
    assert_eq!(free[0].code, "E_THETA_INIT_OUTSIDE_BOUNDS");
}

// ── T17 (#1309 review round 2): the remedy must be representable ───────────

/// Regression: advertising a range ferx cannot pack.
///
/// `theta TVCL(0.05, 0.1, 1e12)` used to suggest `inside (1e-1, 1e12)`; obeying
/// it with `1e10` then trips `W_INIT_OUTSIDE_BOUNDS` for exceeding the hidden
/// `1e9` cap, so the remedy sent the user from one diagnostic to another. Every
/// other arm already clamps its advice to `(LOG_PACK_FLOOR, THETA_PACK_CEIL)`.
///
/// Asserted as a **straddle**: the same declaration with an upper below the cap
/// keeps quoting the user's own number, so this cannot go green by the advice
/// always naming the cap.
#[test]
fn the_theta_remedy_never_advertises_a_bound_ferx_cannot_represent() {
    let capped = box_diags(&params_with_theta("theta TVCL(0.05, 0.1, 1e12)"));
    let suggestion = capped[0]
        .suggestion
        .clone()
        .unwrap_or_else(|| panic!("the error carries a remedy: {capped:#?}"));
    assert!(
        suggestion.contains("inside (1e-1, 1e9)"),
        "the advice must be the intersection of the declared range with what          the packer can represent — {suggestion}"
    );

    // Straddle: an upper *below* the cap is quoted verbatim.
    let uncapped = box_diags(&params_with_theta("theta TVCL(0.05, 0.1, 1e8)"));
    let suggestion = uncapped[0].suggestion.clone().unwrap();
    assert!(
        suggestion.contains("inside (1e-1, 1e8)"),
        "a declared upper the packer can represent is the user's own number —          {suggestion}"
    );
}

// ── T3b: exactly on a bound is left alone, and the test says why ────────────

/// Regression: an inclusive (`<=` / `>=`) rule. NM-TRAN rejects `init == bound`
/// too (errors 627 / 628), and ferx deliberately does not, because there the
/// clamp is a **no-op** — nothing is silently moved, which is this issue's whole
/// premise.
///
/// Both arms are shapes that live in this repo today: `theta TVF(1.0, 0.01,
/// 1.0)` (`crates/ferx-search/src/iivsearch/mod_tests.rs`) and `theta TVLAG(0.0,
/// 0.0, 12.0)` (`tests/per_route_lag.rs`). An inclusive rule would reject both
/// to catch nothing.
///
/// Each arm asserts `packed == bound` **bit-exactly** as well as the verdict,
/// so the test states the mechanism. Without that it would pass for a predicate
/// that had simply stopped firing.
#[test]
fn a_theta_start_exactly_on_a_declared_bound_is_left_alone() {
    for (line, on_upper) in
        [("theta TVCL(1.0, 0.01, 1.0)", true), ("theta TVCL(0.0, 0.0, 12.0)", false)]
    {
        let params = params_with_theta(line);
        let model = model_with_parameters(&params);
        let p = &model.default_params;
        let start = pack_with_bounds(p);
        let bound = if on_upper { start.bounds.upper[0] } else { start.bounds.lower[0] };
        assert_eq!(
            start.packed[0].to_bits(),
            bound.to_bits(),
            "{line}: the premise is that the clamp is a no-op here — \
             packed {} vs bound {}",
            start.packed[0],
            bound
        );
        // Nothing is moved *by the box*, so this check has nothing to report.
        // Scoped to its own codes rather than `is_empty()`: the second arm's
        // declared `0.0` is below the log floor, so since #1307 the packer
        // reports it — a different fact, under a different code, and asserting
        // emptiness here would have made this test fail for the right thing.
        let diags = box_diags(&params);
        assert!(
            crate::diagnostics::first_error(&diags).is_ok(),
            "{line}: nothing the box does here is an error — {diags:#?}"
        );
        assert!(
            !diags.iter().any(|d| d.code == START_OUT_OF_BOX_TOKEN),
            "{line}: the clamp is a no-op, so the box moves nothing — {diags:#?}"
        );
    }
}

// ── T4: the hidden 1e9 cap is ferx's bound, not the user's ─────────────────

/// Regression: reporting a start that is **inside the user's declared box** as
/// if the user had got their own bounds wrong.
///
/// `theta TVCL(1e11, 0.001, 1e12)` is a perfectly consistent declaration.
/// `compute_bounds` substitutes its own `min(1e9)` cap for the declared upper,
/// so the packed start (`ln 1e11 = 25.33`) lands above the packed bound
/// (`ln 1e9 = 20.72`) — a ferx limit, hence a **warning**, and a message that
/// does not tell the user to widen a range they already widened.
#[test]
fn a_theta_start_past_the_hidden_upper_cap_is_a_warning_not_an_error() {
    let diags = box_diags(&params_with_theta("theta TVCL(1e11, 0.001, 1e12)"));
    let msg = only_message(&diags);
    assert!(!diags[0].is_error(), "the cap is ferx's, not the user's: {msg}");
    assert_eq!(diags[0].code, "W_INIT_OUTSIDE_BOUNDS");
    assert!(msg.contains("internal"), "the message must say whose bound this is: {msg}");
    assert!(!msg.contains("its own declared"), "must not blame the declaration: {msg}");

    // The premise, stated rather than assumed: the start really is inside the
    // declared box, and it is the cap that excludes it.
    let model = model_with_parameters(&params_with_theta("theta TVCL(1e11, 0.001, 1e12)"));
    let p = &model.default_params;
    assert!(p.theta[0] < p.theta_upper[0], "inside the declared box");
    assert!(pack_params(p)[0] > pack_with_bounds(p).bounds.upper[0]);
}

// ── T5: the Ω upper rail, free and FIX-ed ──────────────────────────────────

/// Regression: #1229's predicate is `p > lo → continue`, i.e. **lower-rail
/// only**, so `omega ETA_CL ~ 1e8` packs at `+9.21` against the `+6` rail, is
/// clamped to a variance of `1.6e5`, and today says nothing at all.
///
/// A warning and not an error, measured: across all eight optimizer × method
/// arms on `examples/warfarin.ferx` the clamped start recovers the base
/// optimum (|ΔOFV| ≤ 0.14, θ and ω to 5–6 significant figures). See
/// `check_packed_start_in_box`'s doc comment.
#[test]
fn a_free_omega_start_above_the_upper_rail_is_reported_as_a_warning() {
    let diags = box_diags(&params_with_omega("omega ETA_CL ~ 1e8"));
    let msg = only_message(&diags);
    assert!(!diags[0].is_error(), "the rail recovers, so: warning — {msg}");
    assert_eq!(diags[0].code, "W_INIT_OUTSIDE_BOUNDS");
    assert!(msg.contains("ETA_CL"), "{msg}");
    assert!(msg.contains("above"), "{msg}");
    // The rail variance the message quotes is exp(2·6) ≈ 1.63e5, not the
    // declared 1e8 — the coordinate that gets clamped, not the declaration.
    assert!(msg.contains("1.6"), "must quote the rail variance: {msg}");
}

/// Regression: a `FIX`-ed coordinate reported as out of box.
///
/// There is deliberately **no** `packed_fixed_mask` consult in
/// `coordinates_outside_bounds`, because `pack_with_bounds` pins a FIX-ed
/// coordinate to `lower == upper == packed[i]` from the same packed vector, so
/// a strict inequality is structurally false for it. A mask test would be a
/// second gate rejecting exactly what the first already rejects — the shape
/// that cannot fail. This test therefore asserts the **pin** as well as the
/// silence, so it pins the reason the consult is unnecessary.
#[test]
fn a_fixed_omega_start_is_never_out_of_box_because_the_box_is_pinned_to_it() {
    let params = params_with_omega("omega ETA_CL ~ 1e8 FIX");
    let model = model_with_parameters(&params);
    let p = &model.default_params;
    let start = pack_with_bounds(p);
    let i = coordinate_kinds(p)
        .iter()
        .position(|k| *k == PackedCoordKind::OmegaDiagonal)
        .expect("the model has one Ω diagonal");

    assert!(start.fixed[i], "premise: the coordinate is FIX-ed");
    assert_eq!(start.bounds.lower[i].to_bits(), start.packed[i].to_bits());
    assert_eq!(start.bounds.upper[i].to_bits(), start.packed[i].to_bits());
    assert!(box_diags(&params).is_empty(), "a pinned box cannot be strictly escaped");
    // The same declaration *without* `FIX` is reported — so the silence above
    // is the pin, not the predicate having stopped working.
    assert_eq!(box_diags(&params_with_omega("omega ETA_CL ~ 1e8")).len(), 1);
}

// ── T6: Σ is a warning, and `fit()` is not refused ─────────────────────────

/// Regression: promoting Σ to an error "for symmetry" with #1229's Ω rail.
///
/// #1229 measured that a free `sigma ~ 0.0` clamped onto its `-8` rail
/// *recovers the base optimum exactly*, which is why the rail check excludes Σ
/// entirely. Both Σ rails stay warnings here for the same reason.
///
/// `first_error(..).is_ok()` is the exact predicate `fit()` applies, so this
/// pins "the fit is not refused" without running one.
#[test]
fn a_sigma_start_outside_either_rail_is_a_warning_that_does_not_refuse_the_fit() {
    // Four arms, and the last two are the point: `(sd)` keeps the declared
    // number, a plain `sigma X ~ v` declares the **variance** and
    // `model_parser` square-roots it, so the number the message quotes is an
    // SD that appears nowhere in the model file. `~ 1e6` reports `1.000e3`.
    // Round 1's review fixed exactly this trap on the `block_omega` arm (L vs
    // L²); Σ was the one arm that kept a scale-free noun (#1309 review).
    for (line, quoted) in [
        // packs to ln(1e-10) = -23.03, below -8
        ("sigma PROP_ERR ~ 0.0 (sd)", "an SD of 1.000e-10"),
        // packs to +13.8, above +5
        ("sigma PROP_ERR ~ 1e6 (sd)", "an SD of 1.000e6"),
        // the plain spelling: sqrt(1e6) = 1e3, and sqrt(1e-9) = 3.162e-5
        ("sigma PROP_ERR ~ 1e6", "an SD of 1.000e3"),
        ("sigma PROP_ERR ~ 1e-9", "an SD of 3.162e-5"),
    ] {
        let diags = box_diags(&params_with_sigma(line));
        let msg = only_message(&diags);
        assert!(!diags[0].is_error(), "{line}: Σ recovers from its rails — {msg}");
        assert_eq!(diags[0].code, "W_INIT_OUTSIDE_BOUNDS");
        assert!(msg.contains("PROP_ERR"), "{msg}");
        // The number itself, so a change of scale or of format reddens this.
        // Nothing anywhere read this arm's number before (#1309 review
        // finding 3): `hit.packed.exp()` → `hit.packed` was a silent
        // regression across the whole corpus.
        assert!(msg.contains(quoted), "{line}: must quote {quoted} — {msg}");
        // …and say which scale it is on, since the plain spelling's declared
        // number is a variance.
        assert!(
            msg.contains("SD rail of"),
            "{line}: the rail is an SD too, and must say so — {msg}"
        );
        // The remedy quotes the interval `unpinned_bounds` actually pushed.
        // Before #1309's review it carried its own `(-8.0).exp()` / `5.0.exp()`
        // literals, so moving the rail would have left the message naming the
        // old one with nothing to catch it: these are `SIGMA_PACK_LOWER` and
        // `SIGMA_PACK_UPPER` read back, at three digits.
        assert!(
            msg.contains("at an SD inside (3.355e-4, 1.484e2)"),
            "{line}: the remedy must quote the rails the box uses, on the scale \
             they are on — {msg}"
        );
        assert!(
            crate::diagnostics::first_error(&diags).is_ok(),
            "{line}: `fit()` must not refuse this"
        );
    }
}

// ── T7: the eval-only exemption, asserted as a straddle ───────────────────

/// Regression: removing the `outer_search_runs` gate, in either direction.
///
/// An eval-only run clamps too — it just does not *hold* the clamped value
/// through a search, which is the stickiness the **error** exists for.
/// `tests/check_command.rs::an_eval_only_fit_reports_the_rail_not_the_declared_zero`
/// pins that `fit()` succeeds at `outer_maxiter = 0`, so an eval-only error
/// reddens it too. Since #2865 the same start is a **warning** there, because
/// the one OFV such a run reports is the OFV of the bound.
///
/// Asserted as a **straddle** — the same start under `= 0` and under `= 1`,
/// with the code and the severity on both sides — so neither verdict can take
/// over the other's side, and it cannot go green by the predicate never firing.
#[test]
fn an_eval_only_run_warns_where_a_searching_run_refuses() {
    let model = model_with_parameters(&params_with_theta("theta TVCL(0.05, 0.1, 10.0)"));
    let p = &model.default_params;

    let searching = FitOptions { outer_maxiter: 1, ..FitOptions::default() };
    let at_zero = check_packed_start_in_box(p, &eval_only());
    assert_eq!(
        at_zero.iter().map(|d| (d.code.as_str(), d.severity)).collect::<Vec<_>>(),
        [("W_THETA_INIT_OUTSIDE_BOUNDS", Severity::Warning)],
        "an eval-only run is warned, not refused"
    );
    let with_search = check_packed_start_in_box(p, &searching);
    assert_eq!(
        with_search.iter().map(|d| (d.code.as_str(), d.severity)).collect::<Vec<_>>(),
        [("E_THETA_INIT_OUTSIDE_BOUNDS", Severity::Error)],
        "and one outer iteration is enough to make it a refusal"
    );
}

// ── T8: the partition against `check_variance_init_rails` ─────────────────

/// Regression: a whole coordinate kind + side falling between the two checks,
/// or being claimed by both.
///
/// Asserted as **sets of `(index, side)`** — not as `diags.len() == 1` on a
/// single-coordinate fixture, which stays green when a kind moves from one
/// consumer to the other.
///
/// The property asserted is generic over the kinds, but the fixture is **not
/// exhaustive over them** and must not be read as though it were: it carries
/// θ-Below-declared, Ω-diagonal-Below, Ω-diagonal-Above and Σ-Below. Absent are
/// the Ω off-diagonal (T13), a `block_omega` diagonal (T14), Σ-Above, the θ
/// internal cap (T4), Ω_IOV and both mixture segments. Widening this fixture is
/// welcome; believing it already covers them is what to avoid (#1309 review).
///
/// The two claims must be **disjoint** (nothing double-reported) and together
/// **exhaustive** (nothing dropped) over `coordinates_outside_bounds`.
#[test]
fn the_two_start_checks_partition_the_out_of_box_coordinates() {
    // θ below its declared lower, Ω diagonal below the −6 rail (#1229's), Ω
    // diagonal above the +6 rail, and Σ below the −8 rail. `TVV` stays in range
    // so at least one θ is *not* claimed by either.
    let params = "  theta TVCL(0.05, 0.1, 10.0)\n\
                  \x20 theta TVV(50.0, 0.1, 500.0)\n\
                  \x20 omega ETA_CL ~ 0.0\n\
                  \x20 omega ETA_V ~ 1e8\n\
                  \x20 sigma PROP_ERR ~ 0.0 (sd)\n";
    let src = format!(
        "[parameters]\n{params}\n\
         [individual_parameters]\n\
         CL = TVCL * exp(ETA_CL)\n\
         V  = TVV * exp(ETA_V)\n\
         \n\
         [structural_model]\n\
         pk one_cpt_iv(cl=CL, v=V)\n\
         \n\
         [error_model]\n\
         DV ~ proportional(PROP_ERR)\n"
    );
    let model = crate::parser::model_parser::parse_model_string(&src)
        .unwrap_or_else(|e| panic!("model must parse: {e}\n{src}"));
    let p = &model.default_params;
    let opts = FitOptions::default();

    let start = pack_with_bounds(p);
    let kinds = coordinate_kinds(p);
    let all: Vec<(usize, BoxSide)> =
        coordinates_outside_bounds(&start, &kinds).map(|h| (h.index, h.side)).collect();
    // Four kinds+sides, or the fixture has stopped exercising the partition.
    // Four of the nine reachable combinations, not all of them — see the doc
    // comment.
    assert_eq!(
        all.len(),
        4,
        "fixture must carry the four kinds and sides it is built for: {all:?}"
    );

    // What #1229 claims: `packed <= lower` on the Ω / Ω_IOV / mixture-Ω
    // diagonals, i.e. the `Below` half of the out-of-box set on those.
    let rails = check_variance_init_rails(p, &opts);
    let boxed = check_packed_start_in_box(p, &opts);
    assert_eq!(rails.len(), 1, "ETA_CL below its rail, and only that: {rails:#?}");
    assert_eq!(
        boxed.len(),
        3,
        "TVCL below its declared lower, ETA_V above its rail, PROP_ERR below \
         the Σ rail: {boxed:#?}"
    );

    // Disjoint: no coordinate name appears in both sets.
    for r in &rails {
        for b in &boxed {
            let shared = ["TVCL", "ETA_CL", "ETA_V", "PROP_ERR"]
                .iter()
                .filter(|n| r.message.contains(**n) && b.message.contains(**n))
                .count();
            assert_eq!(
                shared, 0,
                "a coordinate is claimed twice:\n  rail: {}\n  box:  {}",
                r.message, b.message
            );
        }
    }
    // Exhaustive: every out-of-box coordinate is named by exactly one of them.
    let names = crate::estimation::parameterization::coordinate_names(p);
    for (i, side) in &all {
        let n = &names[*i];
        let in_rails = rails.iter().any(|d| d.message.contains(n.as_str()));
        let in_boxed = boxed.iter().any(|d| d.message.contains(n.as_str()));
        assert!(
            in_rails ^ in_boxed,
            "{n} ({side:?}) must be claimed by exactly one check \
             (rails: {in_rails}, box: {in_boxed})"
        );
    }
    // …and the partition falls where it is documented to: `Below` on a variance
    // diagonal to #1229, everything else here.
    assert_eq!(
        rails.len() + boxed.len(),
        all.len(),
        "the two claims together must count the whole out-of-box set"
    );
}

// ── T12: the blast-radius ratchet over every shipped model file ───────────

/// Regression: widening the predicate until it catches something ferx itself
/// ships, or adding an example whose start is silently clamped.
///
/// Named, not counted. A count would stay green if one fixture drifted out of
/// the box while another drifted in — this fails on the *identity* of the
/// coordinate, so either direction reddens.
///
/// The sixteen entries below are all `OmegaDiagonal` / `Below`, i.e. all already
/// in #1229's scope: thirteen simulate-only adaptive-dosing models declaring
/// `omega ~ 1e-10` (the ninth is the #945 mrgsolve kit's model, the tenth #944's
/// mg/kg example, the eleventh its `round_to` twin, the
/// last two the #948 models of the vanco and platelet run specs), two `reset_init_snapshot_*` anchors declaring `~ 0.0`, and
/// `tests/fixtures/iov_scaling.ferx` declaring `kappa KAPPA_V ~ 0.000001`.
/// **Zero** θ, Σ, off-diagonal or upper-rail hits — which is what makes this
/// change safe for everything shipped.
///
/// The walk is over the **whole tree**, not `examples/` + `nonmem_anchor/`.
/// Round 1's review verified the wider scope by hand and the committed test did
/// not inherit it: `.ferx` files also live in `tests/fixtures/`, `tests/nonmem/`,
/// `tests/reference/` and `tools/`, and `tests/fixtures/` is where the next
/// fixture lands. The `tests/fixtures/` entry is exactly what the narrower sweep missed
/// (#1309 review).
///
/// Both start-side predicates are ratcheted here, not just the out-of-box one.
/// `coordinates_with_inverted_bounds` is the newest arm, it is an **error**, and
/// it is the one arm with no `maxiter = 0` exemption — so it refuses a model in
/// strictly more situations than anything else in this file, and it shipped with
/// no corpus guard at all. The corpus carries **zero** inverted boxes; this is
/// what keeps that true.
#[test]
fn no_shipped_model_file_starts_outside_its_box_except_the_known_sixteen() {
    let allowed: std::collections::BTreeSet<&str> = [
        "examples/adaptive_platelet_ladder.ferx::ETA_CL",
        "examples/adaptive_vanco_auc.ferx::ETA_CL",
        "examples/adaptive_vanco_iov.ferx::ETA_CL",
        "examples/adaptive_vanco_iov_loading.ferx::ETA_CL",
        "examples/adaptive_vanco_loading.ferx::ETA_CL",
        "examples/adaptive_vanco_mgkg.ferx::ETA_CL",
        "examples/adaptive_vanco_mgkg_rounded.ferx::ETA_CL",
        "examples/adaptive_vanco_renal.ferx::ETA_CL",
        "examples/adaptive_vanco_renal_iov.ferx::ETA_CL",
        "examples/adaptive_vanco_renal_loading.ferx::ETA_CL",
        "examples/platelet_ladder.ferx::ETA_CL",
        "examples/vanco_tdm.ferx::ETA_CL",
        "nonmem_anchor/reset_init_snapshot_fit.ferx::ETA_CL",
        "nonmem_anchor/reset_init_snapshot_occ.ferx::ETA_CL",
        "tests/fixtures/iov_scaling.ferx::KAPPA_V",
        "tests/reference/vanco_interval_mrgsolve/vanco_interval.ferx::ETA_CL",
    ]
    .into_iter()
    .collect();

    // Every `.ferx` in the repository, `target/` and the git plumbing aside.
    fn collect(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            let path = e.path();
            let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
            if path.is_dir() {
                // `target/` holds build output, `.claude/worktrees/` holds
                // whole other checkouts of this repo — neither is this tree.
                if matches!(name.as_str(), "target" | ".git" | ".claude" | "_site") {
                    continue;
                }
                collect(&path, out);
            } else if path.extension().and_then(|s| s.to_str()) == Some("ferx") {
                out.push(path);
            }
        }
    }
    let mut files = Vec::new();
    collect(std::path::Path::new("."), &mut files);
    files.sort();

    let mut found = std::collections::BTreeSet::new();
    let mut inverted = Vec::new();
    let mut declared = Vec::new();
    let mut parsed_files = 0usize;
    for path in &files {
        let Ok(src) = std::fs::read_to_string(path) else {
            continue;
        };
        // A file this build cannot parse (a feature-gated block) is not
        // evidence either way; the count below keeps that from silently
        // becoming "no files were checked".
        let Ok(model) = crate::parser::model_parser::parse_model_string(&src) else {
            continue;
        };
        parsed_files += 1;
        let p = &model.default_params;
        let start = pack_with_bounds(p);
        let kinds = coordinate_kinds(p);
        let names = crate::estimation::parameterization::coordinate_names(p);
        let file = path.strip_prefix("./").unwrap_or(path).to_string_lossy().to_string();
        for hit in coordinates_outside_bounds(&start, &kinds) {
            assert_eq!(
                (hit.kind, hit.side),
                (PackedCoordKind::OmegaDiagonal, BoxSide::Below),
                "{file}: a shipped model may only be out of box on the \
                 variance rail #1229 already owns, got {:?} {:?} on {}",
                hit.kind,
                hit.side,
                names[hit.index],
            );
            found.insert(format!("{file}::{}", names[hit.index]));
        }
        for hit in
            crate::estimation::parameterization::coordinates_with_inverted_bounds(&start, &kinds)
        {
            inverted.push(format!("{file}::{}", names[hit.index]));
        }
        // The declared-scale θ predicate is strictly stronger than the packed
        // one on the declared sides (#1309 review finding 1), so it gets its
        // own row rather than riding on the sweep above: a shipped θ outside
        // its declaration would be an *error* at fit time.
        declared.extend(
            crate::estimation::parameterization::theta_outside_declared_range(p)
                .map(|hit| format!("{file}::{} starts at {:e}", names[hit.index], hit.value)),
        );
    }

    // Guard against the walk finding nothing because the paths moved: this is a
    // positive count, so an empty sweep fails rather than passing vacuously.
    // 154 parsed at the time of writing, over 176 found.
    assert!(
        parsed_files >= 150,
        "expected the shipped model corpus, parsed only {parsed_files} files — \
         has the working directory or the layout changed?"
    );
    assert!(
        inverted.is_empty(),
        "no shipped model may have an empty optimizer box — \
         `E_INIT_BOUNDS_INVERTED` refuses these even at `maxiter = 0`: {inverted:?}"
    );
    assert!(
        declared.is_empty(),
        "no shipped model may start a theta outside its declared range — \
         `E_THETA_INIT_OUTSIDE_BOUNDS` refuses these: {declared:?}"
    );
    let found_refs: std::collections::BTreeSet<&str> = found.iter().map(String::as_str).collect();
    assert_eq!(found_refs, allowed, "the set of shipped out-of-box coordinates changed");
}

// ── T15 (#1309 review): an EMPTY box, which used to abort the process ──────

/// Regression: `coordinates_outside_bounds` returning `None` for `lower >
/// upper` and nothing else claiming it.
///
/// That is not a benign skip. `clamp_to_bounds` calls `f64::clamp`, which
/// **panics** on `min > max`, and every optimizer entry clamps the start before
/// its first evaluation — so an empty box aborted the process with
/// `min > max, or either was NaN` from `core/src/num/f64.rs` instead of
/// producing a diagnostic. Measured on all three arms below at `d8ae4412`.
///
/// Three causes, one variable each, and the third is the one that makes this
/// more than a typo guard: `theta TVCL(1e-12, 1e-13, 1e-11)` is an ordinary
/// declaration of a small parameter, with its own lower bound below its own
/// upper, and it is ferx's `1e-10` packing floor — substituted for the declared
/// lower — that empties the box.
#[test]
fn a_theta_whose_packed_box_is_empty_is_an_error_not_a_panic() {
    for (line, cause) in [
        // The declaration itself is empty: bounds swapped.
        ("theta TVCL(1.0, 5.0, 2.0)", "declared range is empty"),
        // Legal declaration, entirely above ferx's 1e9 cap.
        ("theta TVCL(5e9, 2e9, 1e12)", "entirely above"),
        // Legal declaration, entirely below ferx's 1e-10 floor.
        ("theta TVCL(1e-12, 1e-13, 1e-11)", "entirely below"),
    ] {
        let params = params_with_theta(line);
        let model = model_with_parameters(&params);
        let p = &model.default_params;

        // The premise: the box really is empty. Asserted so the test cannot go
        // green by the predicate having stopped firing.
        let start = pack_with_bounds(p);
        assert!(
            start.bounds.lower[0] > start.bounds.upper[0],
            "{line}: premise — packed lower {} must exceed upper {}",
            start.bounds.lower[0],
            start.bounds.upper[0]
        );

        let diags = check_packed_start_in_box(p, &FitOptions::default());
        let msg = only_message(&diags);
        assert_eq!(diags[0].code, "E_INIT_BOUNDS_INVERTED");
        assert!(diags[0].is_error(), "{line}: {msg}");
        assert!(msg.contains("TVCL"), "{line}: {msg}");
        assert!(msg.contains("empty optimizer box"), "{line}: {msg}");
        assert!(
            msg.contains(cause),
            "{line}: the message must name *which* of the three causes, got {msg}"
        );
        // And `fit()` refuses, which is the whole point — `first_error` is the
        // exact predicate it applies.
        assert!(
            crate::diagnostics::first_error(&diags).is_err(),
            "{line}: the fit must stop here rather than in the clamp"
        );
    }

    // The differential half, on the arm closest to a working declaration: one
    // number moved so the box is non-empty, and the **empty-box error** goes
    // away. The start is still below the log floor, which #1307 reports as a
    // warning under its own code — so this asserts the error is gone rather
    // than that nothing at all is said, which would confuse the two.
    let control = box_diags(&params_with_theta("theta TVCL(1e-12, 1e-13, 1e-9)"));
    assert!(
        crate::diagnostics::first_error(&control).is_ok(),
        "an upper bound above the 1e-10 floor leaves a representable box — {control:#?}"
    );
    assert!(!control.iter().any(|d| d.code == "E_INIT_BOUNDS_INVERTED"), "{control:#?}");
}

/// The empty-box error is **not** exempt at `outer_maxiter = 0`, unlike every
/// other verdict this check ships.
///
/// The eval-only exemption exists because a clamped start does not *stick*
/// without a search. An empty box is not clamped at all — it panics — and
/// `evaluate_at_initial_params` clamps as well, so exempting it would leave
/// exactly the aborting case unreported. Asserted as a straddle against the
/// out-of-box error on the same fixture shape, which *is* exempt.
#[test]
fn the_empty_box_error_survives_the_eval_only_exemption() {
    let eval_only = FitOptions { outer_maxiter: 0, ..FitOptions::default() };

    let empty = model_with_parameters(&params_with_theta("theta TVCL(1.0, 5.0, 2.0)"));
    let d = check_packed_start_in_box(&empty.default_params, &eval_only);
    assert_eq!(d.len(), 1, "an empty box is reported even at maxiter = 0");
    assert_eq!(d[0].code, "E_INIT_BOUNDS_INVERTED");

    // The other side of the straddle: a merely out-of-box start on the same
    // model shape is not an **error** at `maxiter = 0` (it is a warning since
    // #2865), so this test pins the *difference* rather than the exemption
    // having been deleted wholesale.
    let outside = model_with_parameters(&params_with_theta("theta TVCL(0.05, 0.1, 10.0)"));
    let d = check_packed_start_in_box(&outside.default_params, &eval_only);
    assert!(
        d.iter().all(|x| x.severity != Severity::Error),
        "a clamped-but-orderable start is never refused at maxiter = 0: {d:#?}"
    );
}

// ── T13 (#1309 review): the Ω off-diagonal arm ─────────────────────────────

/// Regression: the `PackedCoordKind::OmegaOffDiagonal` arm of
/// `check_packed_start_in_box`, which no test at any tier reached when this PR
/// was first reviewed. Replacing its body with `unreachable!()` left the whole
/// suite green — 203 binaries, 5893 tests — and Codecov independently reported
/// ten uncovered lines in `api/validation.rs`.
///
/// `block_omega (ETA_CL, ETA_V) = [1.0, 15.0, 400.0]` is positive definite
/// (`det = 400 − 225 = 175`) and its Cholesky is `L₁₁ = 1`, `L₂₁ = 15`,
/// `L₂₂ = √175 ≈ 13.2`. Only `L₂₁` is out of box: both diagonals pack to
/// `ln(1) = 0` and `ln(13.2) = 2.58`, comfortably inside `±6`, so the single
/// diagnostic is the off-diagonal and the fixture cannot pass by accident.
#[test]
fn an_omega_off_diagonal_above_its_rail_is_reported_as_a_warning() {
    let model = block_omega_model("block_omega (ETA_CL, ETA_V) = [1.0, 15.0, 400.0]");
    let p = &model.default_params;

    // The premise, measured rather than assumed: exactly one coordinate is out
    // of box and it is the off-diagonal.
    let start = pack_with_bounds(p);
    let kinds = coordinate_kinds(p);
    let hits: Vec<_> =
        coordinates_outside_bounds(&start, &kinds).map(|h| (h.kind, h.side)).collect();
    assert_eq!(
        hits,
        vec![(PackedCoordKind::OmegaOffDiagonal, BoxSide::Above)],
        "the fixture must isolate the off-diagonal: {hits:?}"
    );

    let diags = check_packed_start_in_box(p, &FitOptions::default());
    let msg = only_message(&diags);
    assert!(!diags[0].is_error(), "either rail is a runaway, not a collapse");
    assert_eq!(diags[0].code, "W_INIT_OUTSIDE_BOUNDS");
    assert!(
        msg.contains("Cholesky element"),
        "the off-diagonal arm names the coordinate it clamps: {msg}"
    );
    assert!(msg.contains("1.500e1"), "the element, at three digits: {msg}");
    assert!(msg.contains("rail of 1e1"), "the rail: {msg}");
    assert!(msg.contains("covariances"), "the remedy: {msg}");

    // The differential half: the same block with a covariance inside the rail
    // is silent, so the assertions above cannot be passing on a blanket
    // rejection of `block_omega`.
    let ok = block_omega_model("block_omega (ETA_CL, ETA_V) = [1.0, 5.0, 400.0]");
    assert!(
        check_packed_start_in_box(&ok.default_params, &FitOptions::default()).is_empty(),
        "L₂₁ = 5 is inside ±10"
    );
}

// ── T14 (#1309 review): a block Ω diagonal is not a declared variance ──────

/// Regression: the Ω-diagonal arm printing `exp(2·packed)` as "a variance".
///
/// On a **diagonal** Ω that is exactly the variance. On a `block_omega` the
/// packed coordinate is `ln(L_ii)`, and `L_ii²` is what is left of the eta's
/// variance once the off-diagonals are accounted for — a number that appears
/// nowhere in the model file. Measured before the fix, on this fixture: the
/// message read *"ETA_V starts at a variance of 2.8888888888888864e5"* while
/// the declaration says `4e5`.
///
/// `block_omega (ETA_CL, ETA_V) = [0.09, 100.0, 4e5]` is positive definite
/// (`det = 36000 − 10000 = 26000`); `L₂₂ = √(4e5 − 100²/0.09) ≈ 537.5`, which
/// packs to `6.29` against the `+6` rail. `L₂₁ = 333` is over its own rail too,
/// so the test asserts on the diagonal entry specifically rather than on
/// `only_message`.
#[test]
fn a_block_omega_diagonal_is_reported_as_a_cholesky_diagonal_not_a_variance() {
    let model = block_omega_model("block_omega (ETA_CL, ETA_V) = [0.09, 100.0, 4e5]");
    let p = &model.default_params;
    let diags = check_packed_start_in_box(p, &FitOptions::default());

    let diag =
        diags.iter().find(|d| d.message.contains("Cholesky diagonal")).unwrap_or_else(|| {
            panic!(
                "a block Ω diagonal must be described as one: {:#?}",
                diags.iter().map(|d| &d.message).collect::<Vec<_>>()
            )
        });
    assert_eq!(diag.code, "W_INIT_OUTSIDE_BOUNDS");
    assert!(diag.message.contains("`block_omega`"), "{}", diag.message);
    // The mechanism, not just the wording: the number quoted is L₂₂², and the
    // message says so rather than calling it ETA_V's variance.
    assert!(diag.message.contains("L² = 2.889e5"), "quote L², at three digits: {}", diag.message);
    assert!(
        !diag.message.contains("a variance of"),
        "must not claim the declared variance on a block: {}",
        diag.message
    );
    assert!(
        diag.message.contains("not the variance declared for it"),
        "and must say why: {}",
        diag.message
    );

    // The control: the identical rail hit on a **diagonal** Ω, where `L_ii²`
    // really is the declared variance, keeps the plain wording. Without this
    // arm the assertion above passes for a fix that dropped "a variance of"
    // everywhere.
    let diagonal = box_diags(&params_with_omega("omega ETA_CL ~ 1e8"));
    let dmsg = only_message(&diagonal);
    assert!(
        dmsg.contains("a variance of 1.000e8"),
        "a diagonal Ω keeps the variance wording, and there L_ii² *is* the \
         declared 1e8: {dmsg}"
    );
    assert!(!dmsg.contains("Cholesky diagonal"), "and does not borrow the block wording: {dmsg}");
    // #1309 review: every computed number is at three digits. `{:e}` printed
    // this rail as `1.6275479141900392e5`.
    assert!(dmsg.contains("rail of 1.628e5"), "the rail, at three digits: {dmsg}");
}

// ── T18 (#1309 review round 2): an empty box silences one coordinate ───────

/// Regression: `if !diags.is_empty() { return diags; }` — one inverted box
/// suppressing every verdict on every *other* coordinate in the file.
///
/// The comment justifying the early return read "an empty box makes every other
/// verdict on **that coordinate** meaningless", which is true and is narrower
/// than what the code did. `fit()` stops at the first error either way, so the
/// loss was entirely in `ferx check`, whose job is to report a whole model in
/// one pass: a file with a swapped `TVCL` bound *and* an `omega ~ 1e8` reported
/// only the first.
///
/// Asserted as a **pair**: the same `omega ~ 1e8` with and without the inverted
/// θ beside it. Without the second half a fix that simply stopped reporting the
/// inverted box would pass.
#[test]
fn an_empty_box_silences_its_own_coordinate_and_no_other() {
    let both = box_diags(
        "  theta TVCL(1.0, 5.0, 2.0)\n\
         \x20 theta TVV(50.0, 0.1, 500.0)\n\
         \x20 omega ETA_CL ~ 1e8\n\
         \x20 omega ETA_V ~ 0.09\n\
         \x20 sigma PROP_ERR ~ 0.04 (sd)\n",
    );
    let codes: Vec<&str> = both.iter().map(|d| d.code.as_str()).collect();
    assert_eq!(
        codes,
        ["E_INIT_BOUNDS_INVERTED", "W_INIT_OUTSIDE_BOUNDS"],
        "both coordinates must be reported in one pass: {both:#?}"
    );
    assert!(both[0].message.contains("TVCL"), "{:?}", both[0].message);
    assert!(both[1].message.contains("ETA_CL"), "{:?}", both[1].message);
    // The inverted coordinate itself gets exactly one verdict — `packed < lower`
    // and `packed > upper` are both true on an empty box, so the second walk
    // must not pile on.
    assert!(
        !both[1].message.contains("TVCL"),
        "the inverted coordinate is claimed once: {:?}",
        both[1].message
    );

    // The control: the same Ω on a model whose θ is fine. Identical verdict, so
    // the pair above is measuring the suppression and not the Ω arm.
    let omega_only = box_diags(
        "  theta TVCL(5.0, 0.1, 10.0)\n\
         \x20 theta TVV(50.0, 0.1, 500.0)\n\
         \x20 omega ETA_CL ~ 1e8\n\
         \x20 omega ETA_V ~ 0.09\n\
         \x20 sigma PROP_ERR ~ 0.04 (sd)\n",
    );
    assert_eq!(omega_only.len(), 1, "{omega_only:#?}");
    assert_eq!(omega_only[0].message, both[1].message);
}

/// A θ whose box is empty is claimed by the empty-box arm **only** — the
/// declared-range walk must not report it a second time.
///
/// `theta TVCL(1.0, 5.0, 2.0)` has `1.0 < 5.0`, so
/// `theta_outside_declared_range` fires on it in isolation; what keeps the user
/// from seeing two contradictory messages about one declaration is the
/// `inverted` consult, and this is the assertion that consult can fail.
#[test]
fn an_inverted_theta_is_not_also_reported_against_its_declared_range() {
    let params = params_with_theta("theta TVCL(1.0, 5.0, 2.0)");
    let model = model_with_parameters(&params);
    let p = &model.default_params;

    // Premise: the declared-range walk *does* claim this coordinate on its own.
    assert_eq!(
        crate::estimation::parameterization::theta_outside_declared_range(p).count(),
        1,
        "premise: 1.0 is below the declared lower of 5.0, so the walk fires \
         and the `inverted` consult is what suppresses it"
    );
    let diags = box_diags(&params);
    assert_eq!(diags.len(), 1, "{diags:#?}");
    assert_eq!(diags[0].code, "E_INIT_BOUNDS_INVERTED");
}

// ── T19 (#1309 review round 2): the clamp's precondition ───────────────────

/// Regression: `clamp_to_bounds` silently accepting an empty box in debug.
///
/// `f64::clamp` panics on `min > max` deep inside `core::num`, with a message
/// that names neither the coordinate nor the guarantor. Every call site is
/// downstream of `fit_inner` today, so the panic is unreachable — but that is a
/// property of the call graph, not of the function, and a future producer of a
/// *narrowed* box reopens it. The `debug_assert!` names
/// `check_packed_start_in_box` so such a caller learns where the invariant
/// comes from.
///
/// Asserted across **both** profiles rather than under `#[should_panic]`, which
/// pins one message and so can only hold in one of them. The `Tests (release
/// semantics)` job builds `--profile ci-fast` with `debug_assertions = false`,
/// where the `debug_assert!` is compiled out and `f64::clamp` panics with
/// `core`'s own `min > max, or either was NaN` — a real panic, but not the
/// string the guarantor arm names. Measured: `should_panic(expected =
/// "E_INIT_BOUNDS_INVERTED")` failed that job with `panic did not contain
/// expected string` at `core/src/num/f64.rs:1643`.
///
/// A `#[cfg(debug_assertions)]` gate would have turned that red into silence —
/// the test would stop *existing* in the one job that disagreed, which is the
/// trap `outer_optimizer_tests.rs:2194` documents. So assert whichever the
/// current build promises, and assert the panic **itself** in both: the
/// precondition is violated either way, only the message differs.
///
/// The panic hook is left alone deliberately, following that same sibling:
/// swapping in a silent one is process-global and races the parallel harness.
#[test]
fn clamping_into_an_empty_box_names_its_guarantor() {
    let bounds =
        crate::estimation::parameterization::PackedBounds { lower: vec![5.0], upper: vec![2.0] };
    let caught = std::panic::catch_unwind(|| {
        let mut x = [3.0];
        crate::estimation::parameterization::clamp_to_bounds(&mut x, &bounds);
    });
    let payload = caught.expect_err("an empty box must panic in either profile");
    let msg = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("<non-string panic payload>");
    if cfg!(debug_assertions) {
        assert!(
            msg.contains("E_INIT_BOUNDS_INVERTED"),
            "the guard must name the check that is supposed to have stopped the \
             fit first — got {msg:?}"
        );
        assert!(msg.contains("coordinate 0"), "…and which coordinate — got {msg:?}");
    } else {
        assert!(
            msg.contains("min > max"),
            "with the guard compiled out the clamp still panics, from `core` and \
             without the guarantor's name — got {msg:?}"
        );
    }
}

// ── T9: a value the PACKER moved, which the box predicate cannot see (#1307) ─

/// A two-sigma model carrying a `block_sigma` line, spliced in whole. The
/// one-eta helper above declares a single `sigma`, which cannot express a
/// residual correlation at all.
fn block_sigma_model(sigma_line: &str) -> CompiledModel {
    let src = format!(
        "[parameters]\n\
         \x20 theta TVCL(5.0, 0.001, 100.0)\n\
         \x20 theta TVV(50.0, 0.1, 500.0)\n\
         \x20 omega ETA_CL ~ 0.09\n\
         \x20 {sigma_line}\n\
         \n\
         [individual_parameters]\n\
         CL = TVCL * exp(ETA_CL)\n\
         V  = TVV\n\
         \n\
         [structural_model]\n\
         pk one_cpt_iv(cl=CL, v=V)\n\
         \n\
         [error_model]\n\
         DV ~ combined(PROP_ERR, ADD_ERR)\n"
    );
    crate::parser::model_parser::parse_model_string(&src)
        .unwrap_or_else(|e| panic!("model must parse: {e}\n--- source ---\n{src}"))
}

/// Regression: #1307's headline. A `block_sigma ... FIX` above ρ ≈ 0.995 was
/// held at `tanh(3) = 0.995055` instead of the declared value, and **nothing**
/// reported it.
///
/// The assertion is on the packed start rather than on a diagnostic, because
/// after the fix there is no diagnostic to make: the declared ρ is represented
/// exactly. The straddle — the same ρ free, which still takes the rail and now
/// *does* warn — is what keeps this from passing for the wrong reason. Both
/// arms declare the identical covariance; only `FIX` differs, so the pair is a
/// differential on the one predicate `pack_params_with_moves` branches on, and
/// under the old behaviour **both** arms landed on 0.995055.
#[test]
fn a_fixed_block_sigma_correlation_reaches_the_optimizer_unchanged() {
    // [0.04, cov, 0.09] with cov = 0.999 * sqrt(0.04 * 0.09) = 0.05994.
    const DECLARED_RHO: f64 = 0.999;
    let line = "block_sigma (PROP_ERR, ADD_ERR) = [0.04, 0.05994, 0.09]";

    let held = block_sigma_model(&format!("{line} FIX"));
    let free = block_sigma_model(line);
    for m in [&held, &free] {
        let declared = m.default_params.residual_correlations[0].rho;
        assert!(
            (declared - DECLARED_RHO).abs() < 1e-9,
            "both arms must declare the same ρ; got {declared}"
        );
    }

    // Held: exact, and no warning, because there is nothing to warn about.
    let start = pack_with_bounds(&held.default_params);
    let seen =
        crate::estimation::parameterization::unpack_params(&start.packed, &held.default_params)
            .residual_correlations[0]
            .rho;
    assert!(
        (seen - DECLARED_RHO).abs() < 1e-9,
        "a FIX-ed ρ must reach the optimizer as declared; got {seen}"
    );
    assert!(start.moves.is_empty());
    assert!(
        check_packed_start_in_box(&held.default_params, &FitOptions::default()).is_empty(),
        "a value that survives the pack has nothing to report"
    );

    // Free: still railed — the rail is about what may be *searched* — and now
    // says so where before it was silent.
    let free_start = pack_with_bounds(&free.default_params);
    let free_seen = crate::estimation::parameterization::unpack_params(
        &free_start.packed,
        &free.default_params,
    )
    .residual_correlations[0]
        .rho;
    assert!(
        (free_seen - 0.995_054_753_686_730_5).abs() < 1e-12,
        "a free ρ must still take the tanh(3) rail; got {free_seen}"
    );
    let diags = check_packed_start_in_box(&free.default_params, &FitOptions::default());
    let msg = only_message(&diags);
    assert_eq!(diags[0].code, "W_INIT_NOT_REPRESENTABLE");
    assert!(msg.contains("9.99e-1"), "must quote the declared ρ — {msg}");
    assert!(
        msg.contains("FIX"),
        "the remedy for a declared assertion is `FIX`, and must be named — {msg}"
    );
    assert!(
        crate::diagnostics::first_error(&diags).is_ok(),
        "a railed free ρ is a warning, not a refusal"
    );
}

/// Regression: the `1e-10` log floor on a **held** coordinate — the half of
/// #1307 that is structural (`ln(0)` is `−inf`, so the floor cannot simply be
/// dropped the way the ρ rail was) and is therefore reported rather than fixed.
///
/// `theta TVBETA(0.0, FIX)` is NONMEM's `$THETA 0.0 FIX`, and it ships in this
/// repo (`nonmem_anchor/ss_chz_const_fit.ferx`). It runs at `1e-10`, which is
/// numerically immaterial in that model and wrong in principle; before #1307 no
/// check said so, and the assertion below is that no *other* check says so now
/// either — this one is the sole reporter.
#[test]
fn a_fixed_theta_at_zero_is_reported_because_the_log_packing_cannot_hold_it() {
    let params = params_with_theta("theta TVCL(0.0, FIX)");
    let model = model_with_parameters(&params);
    let p = &model.default_params;

    // The mechanism, asserted rather than assumed: the bare `theta X(v, FIX)`
    // spelling takes a default lower bound of 1e-9, which selects log packing.
    assert!(p.theta_fixed[0]);
    assert_eq!(p.theta[0], 0.0);
    assert!(crate::estimation::parameterization::theta_packs_log(p.theta_lower[0]));

    let start = pack_with_bounds(p);
    assert_eq!(start.moves.len(), 1);
    assert_eq!(start.packed[0], 1e-10f64.ln());

    // Why nothing else can see it, asserted so a future change that *does* make
    // one of the box walks claim this coordinate reddens here rather than
    // silently turning this check off.
    let kinds = coordinate_kinds(p);
    assert_eq!(
        coordinates_outside_bounds(&start, &kinds).count(),
        0,
        "the FIX pin puts the moved value exactly on its own bounds"
    );
    assert_eq!(
        crate::estimation::parameterization::theta_outside_declared_range(p).count(),
        0,
        "that walk skips a FIX-ed θ, deliberately"
    );

    let diags = box_diags(&params);
    let msg = only_message(&diags);
    assert_eq!(diags[0].code, "W_INIT_NOT_REPRESENTABLE");
    assert!(msg.contains("TVCL"), "{msg}");
    assert!(msg.contains("0e0"), "must quote the declared 0 — {msg}");
    assert!(msg.contains("1e-10"), "must quote what is used — {msg}");
    assert!(
        msg.contains(START_OUT_OF_BOX_TOKEN),
        "a held coordinate's message must say why the box check is silent — {msg}"
    );
    assert!(crate::diagnostics::first_error(&diags).is_ok());
}

/// Regression: the free-θ blind spot the #1309 doc records — `theta TVCL(0.0,
/// 0.0, 10.0)` packs to `packed == lower == ln(1e-10)`, so the box comparison
/// sees a start sitting exactly *on* its bound, and the declared-range walk
/// sees `0 < 0` and says nothing, while the fit begins from `1e-10`.
///
/// Not a duplicate of the FIX case above: there the silence comes from the pin,
/// here from the two floors landing on the same number. Both had to be checked,
/// because a fix that only consulted the FIX mask would leave this one silent.
#[test]
fn a_free_theta_below_the_log_floor_is_reported_where_both_box_walks_are_blind() {
    let params = params_with_theta("theta TVCL(0.0, 0.0, 10.0)");
    let model = model_with_parameters(&params);
    let p = &model.default_params;
    assert!(!p.theta_fixed[0], "this arm is the *free* one");

    let start = pack_with_bounds(p);
    let kinds = coordinate_kinds(p);
    assert_eq!(
        start.bounds.lower[0].to_bits(),
        start.packed[0].to_bits(),
        "the floor is applied to the value and to the bound identically — that \
         equality is the blind spot"
    );
    assert_eq!(coordinates_outside_bounds(&start, &kinds).count(), 0);
    assert_eq!(crate::estimation::parameterization::theta_outside_declared_range(p).count(), 0);

    let diags = box_diags(&params);
    assert_eq!(only_message(&diags).is_empty(), false);
    assert_eq!(diags[0].code, "W_INIT_NOT_REPRESENTABLE");
}

/// Regression: reporting a coordinate the **box** also moves, which would name
/// a number the fit never uses.
///
/// `sigma PROP_ERR ~ 0.0 (sd)` is moved twice — floored to an SD of `1e-10` by
/// the packer, then clamped onto the `exp(-8) = 3.355e-4` rail by the box — so
/// the packer's output is not what any objective evaluation sees. The box
/// check owns that coordinate and says the more useful thing; this one stands
/// down, which is what makes the two a partition rather than two opinions.
///
/// The pair is the point: the same declaration is *reported* by the pack walk
/// (`start.moves` is non-empty) and *not emitted*, so this stays green only
/// because the skip is doing its job and not because the guard stopped firing.
#[test]
fn a_coordinate_the_box_also_moves_is_left_to_the_box_check() {
    let params = params_with_sigma("sigma PROP_ERR ~ 0.0 (sd)");
    let model = model_with_parameters(&params);
    let start = pack_with_bounds(&model.default_params);
    assert_eq!(
        start.moves.len(),
        1,
        "the packer did floor it — the skip below must be a skip, not a miss"
    );

    let diags = box_diags(&params);
    let msg = only_message(&diags);
    assert_eq!(diags[0].code, START_OUT_OF_BOX_TOKEN);
    assert!(
        msg.contains("3.355e-4"),
        "the surviving message must name the value the fit actually uses — {msg}"
    );
}

/// Regression: the eval-only exemption swallowing this arm.
///
/// A start the box clamps does not *stick* without a search, which is what the
/// exemption below the arm is for. A value the packer cannot represent is a
/// different thing: `evaluate_at_initial_params` unpacks the same vector, so
/// there is no run of any length — `outer_maxiter = 0` included — in which the
/// declared number is used. Asserted as a straddle against a coordinate that
/// *is* exempt, so it cannot pass by the predicate having stopped firing.
#[test]
fn a_value_the_packer_moved_is_reported_even_at_maxiter_zero() {
    let eval_only = FitOptions { outer_maxiter: 0, ..FitOptions::default() };

    let held_zero = model_with_parameters(&params_with_theta("theta TVCL(0.0, FIX)"));
    let d = check_packed_start_in_box(&held_zero.default_params, &eval_only);
    assert_eq!(d.len(), 1, "not exempt: the packer's substitution is used");
    assert_eq!(d[0].code, "W_INIT_NOT_REPRESENTABLE");

    // The straddle: an ordinary out-of-box start, which *is* exempt.
    let railed = model_with_parameters(&params_with_omega("omega ETA_CL ~ 1e8"));
    assert!(
        check_packed_start_in_box(&railed.default_params, &eval_only).is_empty(),
        "a clamped start stays exempt at maxiter = 0"
    );
    assert!(
        !check_packed_start_in_box(&railed.default_params, &FitOptions::default()).is_empty(),
        "…and fires with a search, or the arm above is not a straddle"
    );
}

/// Regression: `classify_warning` reading the new token as the old one.
///
/// The two codes drive different conclusions — `InitOutsideBounds` means "your
/// start was clamped into its box", `InitNotRepresentable` means "the box was
/// built around a substituted value" — and `classify_warning` matches on
/// **substrings**, while this message names the sibling token when it explains
/// why the box check is silent. Ordered the wrong way the sibling arm claims it.
#[test]
fn the_not_representable_warning_classifies_as_its_own_code() {
    use crate::types::{classify_warning, WarningCode};

    let diags = box_diags(&params_with_theta("theta TVCL(0.0, FIX)"));
    let msg = only_message(&diags);
    assert!(
        msg.contains(START_OUT_OF_BOX_TOKEN),
        "the collision this test is about must actually be present — {msg}"
    );
    assert_eq!(classify_warning(&msg).category, WarningCode::InitNotRepresentable);
}

/// Regression: this check becoming noise.
///
/// It fires on a *declaration*, not on a fit, so a rule that is a hair too
/// broad warns on every run of every model that uses an idiom — and the
/// idioms are easy to hit. `theta TVLAG(0.0, 0.0, 12.0)` ships in this repo:
/// its declared `0` is below the log floor, and the fit really does start from
/// `1e-10` — but it is **free**, and `theta_lower = 0` selects log packing, so
/// there is no start it could have had instead. That one is reported; what
/// must not happen is a rule that also claims, say, the identity-packed
/// `theta THETA_WT(0.0, -5.0, 5.0) FIX`, whose declared `0` reaches the
/// optimizer exactly.
///
/// Measured over the whole tree — 179 `.ferx` files that parse under
/// `--features survival`, 161 under the default build — exactly **one**
/// declaration is claimed. Asserted as a subset rather than an equality so the
/// smaller default-build corpus passes too, plus a file count so "no files were
/// checked" cannot masquerade as a clean result.
#[test]
fn only_one_shipped_model_file_declares_a_value_the_packer_cannot_hold() {
    // `theta TVBETA(0.0, FIX)` — NONMEM's `$THETA 0.0 FIX`, the constant-hazard
    // arm of the SS chained-hazard anchor. The fit runs it at `1e-10`, which is
    // numerically indistinguishable from `0` in `exp(TVBETA · conc)` and is why
    // the anchor was green without anyone noticing (#1307).
    let allowed: std::collections::BTreeSet<String> =
        ["./nonmem_anchor/ss_chz_const_fit.ferx::TVBETA".to_string()].into_iter().collect();

    fn collect(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            let path = e.path();
            let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
            if path.is_dir() {
                if matches!(name.as_str(), "target" | ".git" | ".claude" | "_site") {
                    continue;
                }
                collect(&path, out);
            } else if path.extension().and_then(|s| s.to_str()) == Some("ferx") {
                out.push(path);
            }
        }
    }
    let mut files = Vec::new();
    collect(std::path::Path::new("."), &mut files);
    files.sort();

    let mut found = std::collections::BTreeSet::new();
    let mut parsed_files = 0usize;
    for path in &files {
        let Ok(src) = std::fs::read_to_string(path) else {
            continue;
        };
        let Ok(model) = crate::parser::model_parser::parse_model_string(&src) else {
            continue;
        };
        parsed_files += 1;
        let p = &model.default_params;
        let names = crate::estimation::parameterization::coordinate_names(p);
        for mv in &pack_with_bounds(p).moves {
            let name = names.get(mv.index).cloned().unwrap_or_else(|| format!("#{}", mv.index));
            found.insert(format!("{}::{name}", path.display()));
        }
    }

    assert!(
        parsed_files > 100,
        "the corpus walk found only {parsed_files} parseable model files — a clean \
         result here would mean nothing"
    );
    let unexpected: Vec<_> = found.difference(&allowed).collect();
    assert!(
        unexpected.is_empty(),
        "a shipped model declares a value the packer cannot represent: {unexpected:#?}"
    );
    // …and the known one is genuinely found, not merely allowed, whenever the
    // build parses it. `survival` is what gates that file.
    #[cfg(feature = "survival")]
    assert_eq!(found.len(), 1, "{found:#?}");
}

/// Regression: the `RhoUnit` arm's message, which nothing had ever rendered.
///
/// `|ρ| = 1` has no Fisher-z coordinate at all (`atanh(±1)` is `±inf`), so
/// `RHO_CLAMP` backs it off the unit boundary on **both** spellings — including
/// the `FIX`ed one whose estimation rail #1307 removed. The parser rejects
/// `|ρ| >= 1` at declaration time, so the only way in is a hand-built
/// `ModelParameters`; this mutates a parsed one, which is the same thing a
/// `ferx-tools` caller assembling parameters programmatically would produce.
///
/// Worth a test rather than an `unreachable!()`: dropping `RHO_CLAMP` along with
/// `RHO_Z_BOUND` would have put `±inf` in the packed vector, which
/// `compute_scale` divides a coordinate by. The Tier-1 twin
/// (`a_fixed_rho_at_the_unit_boundary_is_still_finite`) pins the *packing*; this
/// pins that the user is told.
#[test]
fn a_correlation_at_the_unit_boundary_is_reported_with_its_own_remedy() {
    let model = block_sigma_model("block_sigma (PROP_ERR, ADD_ERR) = [0.04, 0.05994, 0.09] FIX");
    let mut params = model.default_params.clone();
    params.residual_correlations[0].rho = 1.0;

    // The premise: `FIX`ed, so the rail arm cannot also fire and this is a
    // single-guard fixture. A free ρ = 1 would report the chain
    // (1 → 0.999999 → 0.995055) as two moves, which is truthful but is not
    // what this test is about.
    assert_eq!(params.residual_correlation_fixed, vec![true]);

    let start = pack_with_bounds(&params);
    let idx = start.packed.len() - 1;
    assert!(start.packed[idx].is_finite(), "atanh(1) is +inf and must not reach the optimizer");
    assert_eq!(start.moves.len(), 1, "one guard, not the rail as well");

    let diags = check_packed_start_in_box(&params, &FitOptions::default());
    let msg = only_message(&diags);
    assert_eq!(diags[0].code, "W_INIT_NOT_REPRESENTABLE");
    assert!(msg.contains("1e0"), "must quote the declared ±1 — {msg}");
    assert!(
        msg.contains("no Fisher-z coordinate"),
        "the cause is the unit boundary, not the estimation rail — {msg}"
    );
    assert!(
        msg.contains("strictly inside (−1, 1)"),
        "the remedy must be the unit-boundary one — {msg}"
    );
    // Not the rail's remedy: a `FIX` is already written here, so telling the
    // user to write `FIX` would be advice they have already taken.
    assert!(
        !msg.contains("with no rail"),
        "the rail remedy must not leak into the unit-boundary arm — {msg}"
    );
    assert!(crate::diagnostics::first_error(&diags).is_ok());
}

// ── #1307 review round 1: two gaps the first pass left ──────────────────────

/// Regression: a **second**, much narrower rail on the path #1307 had just
/// cleared. `pack_rho_fixed` kept `RHO_CLAMP = 0.999999` as an unconditional
/// clamp, so a parser-accepted `ρ = 0.999_999_9` was held at `0.999_999` — and
/// reported with the unit-boundary message, telling the user to declare it
/// strictly inside `(-1, 1)`, which it already was.
///
/// The guarantee is the **whole** open interval the parser accepts, not most of
/// it: a promise with an undocumented edge is a promise the user has to know the
/// edge of. `atanh` is finite across all of `(-1, 1)` — `atanh` of the largest
/// `f64` below 1 is 18.71, asserted below — so nothing short of `|ρ| = 1` needs
/// backing off.
///
/// The `> RHO_CLAMP` assertion is what stops this becoming a tautology: at
/// `0.999999` exactly the old clamp was a no-op and the test would pass either
/// way.
#[test]
fn a_fixed_correlation_above_the_old_unit_clamp_is_still_held_exactly() {
    // atanh is finite right up to the boundary, which is why only |ρ| = 1 is
    // guarded. Measured, not recalled.
    let largest_below_one = 1.0_f64 - f64::EPSILON / 2.0;
    assert!(largest_below_one < 1.0);
    assert!(largest_below_one.atanh().is_finite());

    // 0.059999994 = 0.999_999_9 * sqrt(0.04 * 0.09) — the reviewer's repro.
    const DECLARED_RHO: f64 = 0.999_999_9;
    let model =
        block_sigma_model("block_sigma (PROP_ERR, ADD_ERR) = [0.04, 0.059999994, 0.09] FIX");
    let p = &model.default_params;
    let declared = p.residual_correlations[0].rho;
    assert!(
        (declared - DECLARED_RHO).abs() < 1e-12,
        "the parser must accept and store ρ = {DECLARED_RHO}; got {declared}"
    );
    assert!(
        declared > 0.999_999,
        "the fixture must sit above the old `RHO_CLAMP`, or this cannot fail"
    );

    let start = pack_with_bounds(p);
    let idx = start.packed.len() - 1;
    assert!(start.packed[idx].is_finite());
    let seen = crate::estimation::parameterization::unpack_params(&start.packed, p)
        .residual_correlations[0]
        .rho;
    assert!(
        (seen - DECLARED_RHO).abs() < 1e-12,
        "a FIX-ed ρ must be held exactly across the whole open interval; got {seen} \
         (the pre-review value was 0.999999)"
    );
    assert!(start.moves.is_empty(), "an admissible ρ is not a guard hit: {:#?}", start.moves);
    assert!(
        check_packed_start_in_box(p, &FitOptions::default()).is_empty(),
        "nothing was moved, so nothing is reported"
    );
}

/// Regression: a coordinate two arms can see being reported by neither, or by
/// both.
///
/// `theta TVCL(-5.0, 0.0, 10.0)` has both a `ValueFloor` move and a
/// declared-range violation. `claimed` once held the declared-range walk
/// unconditionally while that walk sat *after* the eval-only early return, so at
/// `maxiter = 0` the move was filtered as "someone else will report it" and then
/// nobody did — `ferx check` and `fit()` said **nothing at all** about a run
/// that scores `1e-10` rather than the declared `-5` (#1307 review round 1).
///
/// Since #2865 the declared-range walk emits on every run, so it claims the
/// coordinate on every run and the report is exactly one diagnostic either way:
/// the warning at `maxiter = 0`, the error with a search. The eval-only message
/// has to carry what the not-representable one used to say there — the value
/// scored is the `1e-10` floor, which is neither the declared start nor the
/// declared bound.
///
/// The rail walk is the arm that is still silent at `maxiter = 0`;
/// `a_double_move_names_the_value_the_fit_actually_uses` is where the
/// not-representable arm speaks for it.
#[test]
fn a_doubly_claimed_coordinate_is_reported_exactly_once_on_every_run() {
    let params = params_with_theta("theta TVCL(-5.0, 0.0, 10.0)");
    let model = model_with_parameters(&params);
    let p = &model.default_params;

    // Premise: this coordinate really is claimed by the declared-range walk, so
    // the suppression path is the one under test.
    assert_eq!(crate::estimation::parameterization::theta_outside_declared_range(p).count(), 1);
    assert_eq!(pack_with_bounds(p).moves.len(), 1);

    // Eval-only: the declared-range warning speaks, once, and names the floor.
    let d = check_packed_start_in_box(p, &eval_only());
    assert_eq!(
        d.iter().map(|x| x.code.as_str()).collect::<Vec<_>>(),
        ["W_THETA_INIT_OUTSIDE_BOUNDS"],
        "an eval-only run scores 1e-10 and must say so, once — {d:#?}"
    );
    assert!(
        d[0].message.contains("those of TVCL = 1e-10,"),
        "the value scored is the floor, not the declared bound of 0: {}",
        d[0].message
    );

    // With a search: the declared-range error is emitted, so this arm stands
    // down and the coordinate is reported exactly once.
    let searching = check_packed_start_in_box(p, &FitOptions::default());
    assert_eq!(
        searching.iter().map(|x| x.code.as_str()).collect::<Vec<_>>(),
        ["E_THETA_INIT_OUTSIDE_BOUNDS"],
        "a searching run reports the declared violation, once — {searching:#?}"
    );
}

/// Regression: naming the packer's intermediate rather than the value the fit
/// uses, on a coordinate that is moved **twice**.
///
/// `sigma PROP_ERR ~ 0.0 (sd)` is floored to an SD of `1e-10` by the packer and
/// then clamped onto the `exp(-8)` rail by the box. At `maxiter = 0` the box
/// walk is exempt, so this arm now speaks — and it must quote that rail,
/// **3.354626e-4** (the realised value, not the `3.355e-4` the prose elsewhere
/// rounds it to), rather than the `1e-10` no objective evaluation ever sees. The number is
/// taken by running the real unpacker over the clamped vector, so it cannot
/// drift from the packing convention.
#[test]
fn a_double_move_names_the_value_the_fit_actually_uses() {
    let params = params_with_sigma("sigma PROP_ERR ~ 0.0 (sd)");
    let model = model_with_parameters(&params);
    let p = &model.default_params;

    let eval_only = FitOptions { outer_maxiter: 0, ..FitOptions::default() };
    let d = check_packed_start_in_box(p, &eval_only);
    let msg = only_message(&d);
    assert_eq!(d[0].code, "W_INIT_NOT_REPRESENTABLE");
    assert!(msg.contains("3.354626e-4"), "must quote the rail the fit lands on — {msg}");
    assert!(
        msg.contains("clamps to"),
        "and must name the second move rather than blaming the floor for a \
         number the floor did not produce — {msg}"
    );
    // The intermediate still appears, as the floor's own output, so the cause
    // explains the chain instead of skipping a step.
    assert!(msg.contains("floor of 1e-10"), "{msg}");
}

// ── #2865: the evaluation-only half of the declared-range verdict ──────────
//
// `W_THETA_INIT_OUTSIDE_BOUNDS` is a user-facing message, so every sentence of
// it is pinned below and the PR records which test dies when each is deleted.
// Its input space, enumerated before the prose was written:
//
// | input | cells | test |
// |---|---|---|
// | side | below the lower / above the upper | `…names_the_theta_its_start_the_bound_and_the_value_scored` |
// | value scored | the declared bound / ferx's floor / ferx's cap | `…says_when_the_value_scored_is_not_the_declared_bound` |
// | how many θ | one / several | `…is_one_warning_per_theta` |
// | held | free / `FIX` | `…is_silent_where_nothing_is_moved` |
// | position | outside / exactly on a bound / inside / no finite bound | same |
// | run | `maxiter = 0` / `maxiter > 0` / `maxiter = 0` under saem, imp, impmap, bayes | `an_eval_only_run_warns_where_a_searching_run_refuses`, `a_stage_that_searches_at_maxiter_zero_is_still_refused` |
// | box | orderable / empty | `at_maxiter_zero_an_empty_box_stays_an_error_and_gets_no_warning` |

/// Regression: a message that names the wrong side, the wrong number, or no
/// number — the #2846 failure, where every figure in a bug report was taken at
/// a bound nobody had declared as the start.
///
/// Two arms that differ in the side only. Each asserts its own side **and the
/// absence of the other's words**, so a message hardcoding one side, or naming
/// both, fails the arm it is wrong for.
#[test]
fn the_eval_only_warning_names_the_theta_its_start_the_bound_and_the_value_scored() {
    let below = only_message(&eval_only_diags("theta TVCL(0.05, 0.1, 10.0)"));
    assert!(
        below.contains("`theta TVCL` starts at 5e-2, below its own declared lower bound of 1e-1."),
        "{below}"
    );
    assert!(!below.contains("above") && !below.contains("upper"), "{below}");
    assert!(
        below.contains("those of TVCL = 1e-1, not of the declared 5e-2."),
        "must name the value scored and the value declared: {below}"
    );

    let above = only_message(&eval_only_diags("theta TVCL(0.5, 0.001, 0.2)"));
    assert!(
        above.contains("`theta TVCL` starts at 5e-1, above its own declared upper bound of 2e-1."),
        "{above}"
    );
    assert!(!above.contains("below") && !above.contains("lower"), "{above}");
    assert!(above.contains("those of TVCL = 2e-1, not of the declared 5e-1."), "{above}");

    for msg in [&below, &above] {
        // Why the number is the bound's: nothing searches, and the clamp runs.
        assert!(
            msg.contains("does not search (`maxiter = 0`)")
                && msg.contains("the start is clamped into its box first"),
            "{msg}"
        );
        // What is affected: the OFV first, since that is what such a run is for.
        assert!(
            msg.contains("so the OFV and every prediction and estimate reported are those of"),
            "{msg}"
        );
    }

    // The remedy, both ways, with this fixture's own numbers on each.
    assert!(below.contains("To score 5e-2, widen the declared range to include it;"), "{below}");
    assert!(below.contains("to score 1e-1, declare that as the start."), "{below}");
    assert!(above.contains("To score 5e-1, widen the declared range to include it;"), "{above}");
    assert!(above.contains("to score 2e-1, declare that as the start."), "{above}");
}

/// Regression: the last sentence of the message going stale.
///
/// It tells the reader what the same file does once `maxiter` is raised, and
/// names the code. Asserted against the check itself, so the sentence is
/// compared with the behaviour it describes and not with a string: if the
/// searching verdict is renamed or downgraded, this fails.
#[test]
fn the_eval_only_warning_names_the_refusal_a_searching_run_gives() {
    let model = model_with_parameters(&params_with_theta("theta TVCL(0.5, 0.001, 0.2)"));
    let p = &model.default_params;
    let warned = only_message(&check_packed_start_in_box(p, &eval_only()));
    let refused = check_packed_start_in_box(p, &FitOptions::default());
    assert_eq!(refused.len(), 1, "{refused:#?}");
    assert_eq!(refused[0].severity, Severity::Error);
    assert!(
        warned.contains(&format!(
            "A run that searches refuses this declaration with {}.",
            refused[0].code
        )),
        "{warned}"
    );
}

/// Regression: quoting a declared bound and a scored value that do not match,
/// with no reason given — or giving the reason when they do match.
///
/// The value scored is the declared bound unless ferx cannot represent that
/// bound: a declared lower at or below the `1e-10` log floor, or a declared
/// upper above the `1e9` cap. Both sides of that gate are asserted here, in one
/// test, so a gate stuck on either branch fails.
#[test]
fn the_eval_only_warning_says_when_the_value_scored_is_not_the_declared_bound() {
    const STAND_IN: &str = "is the nearest value to that bound that ferx can represent.";

    // Declared lower of 0: scored at the floor.
    let floor = only_message(&eval_only_diags("theta TVCL(-5.0, 0.0, 10.0)"));
    assert!(floor.contains("below its own declared lower bound of 0e0."), "{floor}");
    assert!(floor.contains("those of TVCL = 1e-10, not of the declared -5e0."), "{floor}");
    assert!(floor.contains(&format!(" 1e-10 {STAND_IN}")), "{floor}");
    // The remedy's second half names the value scored, not the declared bound:
    // declaring `0` as the start would be scored at `1e-10` again.
    assert!(floor.contains("to score 1e-10, declare that as the start."), "{floor}");
    assert!(!floor.contains("to score 0e0"), "{floor}");

    // Declared upper of 1e12: scored at the cap.
    let cap = only_message(&eval_only_diags("theta TVCL(1e13, 0.001, 1e12)"));
    assert!(cap.contains("above its own declared upper bound of 1e12."), "{cap}");
    assert!(cap.contains("those of TVCL = 1e9, not of the declared 1e13."), "{cap}");
    assert!(cap.contains(&format!(" 1e9 {STAND_IN}")), "{cap}");
    assert!(cap.contains("to score 1e9, declare that as the start."), "{cap}");
    assert!(!cap.contains("to score 1e12"), "{cap}");

    // The ordinary case: the value scored *is* the declared bound.
    let plain = only_message(&eval_only_diags("theta TVCL(0.5, 0.001, 0.2)"));
    assert!(!plain.contains("nearest value"), "{plain}");
}

/// Regression: one warning for the whole file, or one θ's numbers on another's
/// line.
#[test]
fn the_eval_only_warning_is_one_warning_per_theta() {
    let params = "  theta TVCL(0.5, 0.001, 0.2)\n\
                  \x20 theta TVV(0.01, 0.1, 500.0)\n\
                  \x20 omega ETA_CL ~ 0.09\n\
                  \x20 sigma PROP_ERR ~ 0.04\n";
    let model = model_with_parameters(params);
    let d = check_packed_start_in_box(&model.default_params, &eval_only());
    assert_eq!(
        d.iter().map(|x| x.code.as_str()).collect::<Vec<_>>(),
        ["W_THETA_INIT_OUTSIDE_BOUNDS", "W_THETA_INIT_OUTSIDE_BOUNDS"],
        "{d:#?}"
    );
    assert!(
        d[0].message.contains("`theta TVCL` starts at 5e-1, above")
            && d[0].message.contains("those of TVCL = 2e-1,")
            && !d[0].message.contains("TVV"),
        "{}",
        d[0].message
    );
    assert!(
        d[1].message.contains("`theta TVV` starts at 1e-2, below")
            && d[1].message.contains("those of TVV = 1e-1,")
            && !d[1].message.contains("TVCL"),
        "{}",
        d[1].message
    );
}

/// Regression: warning on a run that scores exactly what the file declares.
///
/// Four shapes where nothing is moved: a `FIX`ed θ outside its range (its box
/// is pinned to its own value, so the run scores the declared number), a start
/// exactly on a bound (the clamp is a no-op), a start inside its range, and a
/// θ with no finite bound.
///
/// Each silent shape sits next to the same declaration made to fire, so the
/// silence cannot be the check having stopped firing at `maxiter = 0`.
#[test]
fn the_eval_only_warning_is_silent_where_nothing_is_moved() {
    for quiet in [
        "theta TVCL(0.5, 0.001, 0.2, FIX)",
        "theta TVCL(0.2, 0.001, 0.2)",
        "theta TVCL(0.1, 0.001, 0.2)",
        "theta TVCL(0.5)",
    ] {
        let d = eval_only_diags(quiet);
        assert!(d.is_empty(), "`{quiet}` moves nothing: {d:#?}");
    }
    let d = eval_only_diags("theta TVCL(0.5, 0.001, 0.2)");
    assert_eq!(d.len(), 1, "the free, strictly-outside twin fires: {d:#?}");
}

/// Regression: reading "`maxiter = 0`" as "nothing searches".
///
/// `saem`, `imp`, `impmap`, `bayes` and `vi` carry their own iteration counts,
/// so under each of them a start outside its range is held through a search at
/// `maxiter = 0` too. They keep the refusal; the warning's "does not search"
/// would be false there. The first version of the gate listed four of them by
/// hand and warned on `vi` (#2865 review, row 1). The Gauss–Newton hybrid used
/// to search here too (its polish ran at `maxiter = 0`); since #3261 it skips
/// the polish and evaluates once, so it warns.
///
/// Both sides in one test: the five estimators that read `maxiter = 0` as
/// `MAXEVAL=0` warn, the five that search refuse, and a chain refuses as soon
/// as one of its stages searches.
#[test]
fn a_stage_that_searches_at_maxiter_zero_is_still_refused() {
    use EstimationMethod::*;
    let model = model_with_parameters(&params_with_theta("theta TVCL(0.5, 0.001, 0.2)"));
    let codes = |methods: &[EstimationMethod]| {
        let opts = FitOptions {
            method: methods[methods.len() - 1],
            methods: if methods.len() > 1 { methods.to_vec() } else { Vec::new() },
            ..eval_only()
        };
        check_packed_start_in_box(&model.default_params, &opts)
            .iter()
            .map(|x| x.code.clone())
            .collect::<Vec<_>>()
    };
    for method in [Saem, Imp, Impmap, Bayes, Vi] {
        assert_eq!(
            codes(&[method]),
            ["E_THETA_INIT_OUTSIDE_BOUNDS"],
            "{method:?} searches at maxiter = 0"
        );
    }
    for method in [Foce, FoceI, FoceGn, FoceGnHybrid, Laplace] {
        assert_eq!(
            codes(&[method]),
            ["W_THETA_INIT_OUTSIDE_BOUNDS"],
            "{method:?} evaluates once at maxiter = 0"
        );
    }
    assert_eq!(
        codes(&[Saem, FoceI]),
        ["E_THETA_INIT_OUTSIDE_BOUNDS"],
        "one searching stage is enough"
    );
    assert_eq!(
        codes(&[FoceGnHybrid, FoceI]),
        ["W_THETA_INIT_OUTSIDE_BOUNDS"],
        "the hybrid evaluates once at maxiter = 0 (#3261)"
    );
    assert_eq!(
        codes(&[Foce, FoceI]),
        ["W_THETA_INIT_OUTSIDE_BOUNDS"],
        "a chain of evaluators is still an evaluation"
    );
}

/// Regression: advising a widening that does not score the declared start, in
/// the message or in the help line (#2865 review, rows 2 and 3).
///
/// "Widen the range to include it" is true only if ferx can hold the number
/// once the range admits it. Following that advice on
/// `theta TVCL(1e13, 0.001, 1e12)` gives `theta TVCL(1e13, 0.001, 1e14)`, which
/// is in range, unreported at `maxiter = 0`, and scored at `1e9`.
///
/// Both sides of the gate, in one test. Each side asserts its own sentence and
/// the absence of the other's, in the message and in the help line.
#[test]
fn the_eval_only_warning_offers_a_widening_only_where_it_scores_the_start() {
    let one = |line: &str| {
        let d = eval_only_diags(line);
        assert_eq!(d.len(), 1, "`{line}`: {d:#?}");
        (d[0].message.clone(), d[0].suggestion.clone().expect("a help line"))
    };
    const NO: &str = "cannot be scored while the lower bound is 0 or more: such a theta is \
                      held on the log scale, between 1e-10 and 1e9;";

    // Widening works: an ordinary start, a negative start under a lower bound
    // of 0 (admitting it selects identity packing), and an identity-packed
    // theta above the cap.
    for (line, value, help) in [
        (
            "theta TVCL(0.5, 0.001, 0.2)",
            "5e-1",
            "move TVCL's initial estimate inside (1e-3, 2e-1), or widen the declared range",
        ),
        (
            "theta TVCL(-5.0, 0.0, 10.0)",
            "-5e0",
            "move TVCL's initial estimate inside (1e-10, 1e1), or widen the declared range",
        ),
        (
            "theta TVCL(1e13, -1.0, 1e12)",
            "1e13",
            "move TVCL's initial estimate inside (-1e0, 1e12), or widen the declared range",
        ),
    ] {
        let (msg, got_help) = one(line);
        assert!(
            msg.contains(&format!("To score {value}, widen the declared range to include it;")),
            "`{line}`: {msg}"
        );
        assert!(!msg.contains("cannot be scored"), "`{line}`: {msg}");
        assert_eq!(got_help, help, "`{line}`");
    }

    // Widening does not: above the cap, exactly zero, and below the floor, each
    // under a lower bound that keeps log packing.
    for (line, value, help) in [
        (
            "theta TVCL(1e13, 0.001, 1e12)",
            "1e13",
            "move TVCL's initial estimate inside (1e-3, 1e9)",
        ),
        ("theta TVCL(0.0, 0.1, 10.0)", "0e0", "move TVCL's initial estimate inside (1e-1, 1e1)"),
        (
            "theta TVCL(1e-12, 0.1, 10.0)",
            "1e-12",
            "move TVCL's initial estimate inside (1e-1, 1e1)",
        ),
    ] {
        let (msg, got_help) = one(line);
        assert!(msg.contains(&format!("{value} {NO}")), "`{line}`: {msg}");
        assert!(!msg.contains("widen"), "`{line}`: {msg}");
        assert_eq!(got_help, help, "`{line}`");
    }
}

/// Regression: an empty box picking up the eval-only warning as well.
///
/// `theta TVCL(1.0, 5.0, 2.0)` is below its declared lower *and* has an empty
/// box. There is no bound to be scored at — the clamp has no interval — so the
/// warning's claim would be false; the empty-box error is the whole report.
#[test]
fn at_maxiter_zero_an_empty_box_stays_an_error_and_gets_no_warning() {
    let d = eval_only_diags("theta TVCL(1.0, 5.0, 2.0)");
    assert_eq!(
        d.iter().map(|x| x.code.as_str()).collect::<Vec<_>>(),
        ["E_INIT_BOUNDS_INVERTED"],
        "{d:#?}"
    );
}

/// Regression: the warning being filed as a boundary **estimate**, or under no
/// start-side category at all.
///
/// `classify_warning` matches substrings of the flat message. This one quotes
/// a "bound", and the "optimizer bound" prose arm is `BoundaryEstimate`, whose
/// category drops bootstrap replicates and rejects search candidates by
/// default. The token is not a substring of `W_INIT_OUTSIDE_BOUNDS` either, so
/// it needs its own arm; without one the message falls through.
#[test]
fn the_eval_only_warning_classifies_as_a_start_side_finding() {
    use crate::types::{classify_warning, WarningCode, WarningSeverity};
    for line in [
        "theta TVCL(0.5, 0.001, 0.2)",
        "theta TVCL(0.05, 0.1, 10.0)",
        "theta TVCL(-5.0, 0.0, 10.0)",
    ] {
        let msg = only_message(&eval_only_diags(line));
        assert!(msg.starts_with("W_THETA_INIT_OUTSIDE_BOUNDS: "), "{msg}");
        let c = classify_warning(&msg);
        assert_eq!(c.category, WarningCode::InitOutsideBounds, "{msg}");
        assert_eq!(c.severity, WarningSeverity::Warning, "{msg}");
    }
}

/// #2896: a fit's own estimate at a declared bound is not a start outside it. A log-packed θ
/// at a bound packs onto `ln(bound)` and unpacks as `exp(ln(bound))`, which is not the
/// identity: 10 comes back as 10.000000000000002 and 500 as 499.99999999999983. Passed back
/// as a start, each read as outside its own declared range, so a search refused it
/// (`E_THETA_INIT_OUTSIDE_BOUNDS`) and an eval-only run warned on it. The estimates here
/// come from a real `fit()` at `maxiter = 0` started on the bounds, which reports exactly
/// that round trip; one ULP past it is still outside.
#[test]
fn a_fit_estimate_on_a_log_packed_bound_is_not_a_start_outside_it_2896() {
    let model = model_with_parameters(
        "  theta TVCL(10.0, 0.001, 10.0)\n  theta TVV(500.0, 500.0, 1e4)\n  \
         omega ETA_CL ~ 0.09\n  sigma PROP_ERR ~ 0.04\n",
    );
    let csv = "ID,TIME,DV,EVID,AMT,MDV\n1,0,0,1,100,1\n1,1,0.2,0,0,0\n1,4,0.15,0,0,0\n";
    let mut f = tempfile::NamedTempFile::new().unwrap();
    std::io::Write::write_all(&mut f, csv.as_bytes()).unwrap();
    let pop = crate::io::datareader::read_nonmem_csv(f.path(), None, None).unwrap();
    let fitted = crate::api::fit(&model, &pop, &model.default_params, &eval_only()).unwrap();
    let mut p = model.default_params.clone();
    p.theta = fitted.theta.clone();
    // Premise: the fit reports each bound's round trip `exp(ln(b))`: 10.000000000000002 and
    // 499.99999999999983 on every platform.
    let ln = ferx_model::math::ln;
    let rt = |b: f64| ferx_model::math::exp(ln(b));
    assert_eq!(p.theta, [rt(10.0), rt(500.0)]);
    for opts in [eval_only(), FitOptions::default()] {
        let d = check_packed_start_in_box(&p, &opts);
        assert!(d.is_empty(), "a fit's own estimates are a valid start: {d:#?}");
    }
    // End to end: neither the eval-only warning nor the search's refusal.
    let again = crate::api::fit(&model, &pop, &p, &eval_only()).unwrap();
    assert!(!again.warnings.iter().any(|w| w.contains("OUTSIDE_BOUNDS")), "{:?}", again.warnings);
    let search = FitOptions { outer_maxiter: 1, ..FitOptions::default() };
    crate::api::fit(&model, &pop, &p, &search).expect("a search from a fit's own estimates");
    // One ULP past the bound or its round trip, whichever is further, is still outside.
    let mut q = p.clone();
    q.theta = vec![10f64.max(rt(10.0)).next_up(), 500f64.min(rt(500.0)).next_down()];
    let out: Vec<_> =
        crate::estimation::parameterization::theta_outside_declared_range(&q).collect();
    assert_eq!(out.len(), 2, "both sides are still judged: {out:?}");
    // An identity-packed θ (negative lower) unpacks exactly, so its bound gets no round trip.
    let rest = "  theta TVV(10.0, 1.0, 100.0)\n  omega ETA_CL ~ 0.09\n  sigma PROP_ERR ~ 0.04\n";
    let mut r = model_with_parameters(&format!("  theta TVCL(1.0, -1.0, 10.0)\n{rest}"));
    r.default_params.theta[0] = 10f64.next_up();
    let hits = crate::estimation::parameterization::theta_outside_declared_range(&r.default_params);
    assert_eq!(hits.count(), 1, "identity θ one ULP past 10");
    // Where the round trip moves `ln b` (#3053 review), only the packed walk sees the start,
    // and no cap is involved: no diagnostic. Which bounds do that is up to the last bits of `ln`
    // and `exp` (1.990401, once written here, stopped when `exp` became more accurate; about one
    // in 25,000 between 1.9 and 2 still does), so the fixture looks for them.
    let bound = |moved: fn(f64, f64) -> bool| {
        (0..2_000_000)
            .map(|i| 1.9 + 5e-8 * f64::from(i))
            .find(|&b| moved(rt(b), b) && ln(rt(b)) != ln(b))
            .expect("fixture: some round trip moves `ln b`")
    };
    let b = bound(|there_and_back, b| there_and_back > b);
    let mut s = model_with_parameters(&format!("  theta TVCL(1.0, 0.001, {b:?})\n{rest}"));
    s.default_params.theta[0] = rt(b);
    let d = check_packed_start_in_box(&s.default_params, &FitOptions::default());
    assert!(d.is_empty(), "{d:#?}");
    // The mirror on a lower bound (#3053 review r2).
    let b = bound(|there_and_back, b| there_and_back < b);
    let mut s = model_with_parameters(&format!("  theta TVCL(5.0, {b:?}, 10.0)\n{rest}"));
    s.default_params.theta[0] = rt(b);
    let d = check_packed_start_in_box(&s.default_params, &FitOptions::default());
    assert!(d.is_empty(), "lower {b:?}: {d:#?}");
}
