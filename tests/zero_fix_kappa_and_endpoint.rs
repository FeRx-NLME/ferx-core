//! #3201: the two kinds of `0 FIX` placeholder #3150 left in the model, a `kappa NAME ~ 0 FIX`
//! and an η read by an endpoint block, are held at 0 and removed too. Each pair below is one
//! model once the placeholders are gone: the OFV at the initials and every subject's EBEs are
//! those of the model written without them, bit for bit, and one `W_ZERO_FIX_ETA_DROPPED` note
//! names what went.
//!
//! On `main` before this change, the κ pair differed by 2.7e-4 in the OFV at the initials
//! (332.2645799208 with the placeholders, 332.2648517377 without; Linux x86_64, from the issue),
//! because each κ was carried per occasion at variance `1e-8`.
use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::FitResult;
use ferx_core::{fit, FitOptions};

/// One evaluation at the initials (`maxiter = 0`): the model's parse warnings and the fit.
fn evaluate(model: &str, data: &str) -> (Vec<String>, FitResult) {
    let parsed = parse_full_model(model).expect("the model parses");
    let (pop, _) = read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        data,
        None,
        parsed.fit_options.iov_column.as_deref(),
        None,
        &parsed.column_map,
    )
    .expect("the data load");
    let options =
        FitOptions { outer_maxiter: 0, run_covariance_step: false, ..parsed.fit_options.clone() }
            .quiet();
    let r = fit(&parsed.model, &pop, &parsed.model.default_params, &options).expect("evaluates");
    (parsed.model.parse_warnings.clone(), r)
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The OFV and the η EBEs agree bit for bit.
fn assert_same_fit(with: &FitResult, without: &FitResult) {
    assert_eq!(with.ofv.to_bits(), without.ofv.to_bits(), "OFV {} vs {}", with.ofv, without.ofv);
    assert_eq!(with.eta_names, without.eta_names);
    assert!(!with.subjects.is_empty());
    for (a, b) in with.subjects.iter().zip(&without.subjects) {
        assert_eq!(bits(a.eta.as_slice()), bits(b.eta.as_slice()), "EBEs of subject {}", a.id);
    }
}

fn dropped_note(warnings: &[String]) -> Option<&String> {
    warnings.iter().find(|w| w.starts_with("W_ZERO_FIX_ETA_DROPPED"))
}

/// `examples/warfarin_iov.ferx` with the issue's two placeholders, `KAPPA_Z1` on `V` and
/// `KAPPA_Z2` on `KA`, equals the example as written. Mutation: leave κ out of the pass and the
/// κ count is 3 and the OFV moves by 2.7e-4.
#[test]
fn zero_fix_kappa_placeholders_leave_the_model_written_without_them() {
    let without = std::fs::read_to_string("examples/warfarin_iov.ferx").unwrap();
    let with = without
        .replace(
            "  kappa KAPPA_CL ~ 0.01\n",
            "  kappa KAPPA_CL ~ 0.01\n  kappa KAPPA_Z1 ~ 0.0 FIX\n  kappa KAPPA_Z2 ~ 0.0 FIX\n",
        )
        .replace("TVV  * exp(ETA_V)", "TVV  * exp(ETA_V + KAPPA_Z1)")
        .replace("TVKA * exp(ETA_KA)", "TVKA * exp(ETA_KA + KAPPA_Z2)");
    assert!(with.contains("KAPPA_Z1)") && with.contains("KAPPA_Z2)"), "the fixture took");
    let data = "data/warfarin_iov.csv";
    let ((w_with, with), (w_without, without)) = (evaluate(&with, data), evaluate(&without, data));
    assert_eq!(with.kappa_names, ["KAPPA_CL"], "the inner problem's κ");
    assert_same_fit(&with, &without);
    assert!(!with.ebe_kappas.is_empty());
    for (s, (a, b)) in with.ebe_kappas.iter().zip(&without.ebe_kappas).enumerate() {
        let occ = |k: &Vec<nalgebra::DVector<f64>>| -> Vec<Vec<u64>> {
            k.iter().map(|o| bits(o.as_slice())).collect()
        };
        assert_eq!(occ(a), occ(b), "κ EBEs of subject {s}");
    }
    let note = dropped_note(&w_with).expect("the dropped κ are named");
    assert!(note.contains("kappa KAPPA_Z1, KAPPA_Z2 ~ 0 FIX are held at 0"), "{note}");
    assert!(!note.contains("omega KAPPA") && !note.contains("FIX and"), "{note}");
    assert!(dropped_note(&w_without).is_none());
}

/// An η read only by an `[event_model]` hazard is a placeholder like any other: the TTE model
/// with `ETA_Z` in its `scale` equals `examples/tte_exponential.ferx`. Mutation: take
/// `event_model` out of `ZERO_ETA_EXPRESSION_BLOCKS` and `ETA_Z` stays in the inner problem.
#[cfg(feature = "survival")]
#[test]
fn an_eta_placeholder_read_by_an_endpoint_block_is_dropped() {
    let without = std::fs::read_to_string("examples/tte_exponential.ferx").unwrap();
    let with = without
        .replace(
            "  omega ETA_LAMBDA ~ 0.09\n",
            "  omega ETA_LAMBDA ~ 0.09\n  omega ETA_Z ~ 0.0 FIX\n",
        )
        .replace(
            "scale  = TVLAMBDA * exp(ETA_LAMBDA)",
            "scale  = TVLAMBDA * exp(ETA_LAMBDA + ETA_Z)",
        );
    assert!(with.contains("ETA_LAMBDA + ETA_Z)"), "the fixture took");
    let data = "data/tte_exponential.csv";
    let ((w_with, with), (_, without)) = (evaluate(&with, data), evaluate(&without, data));
    assert_eq!(with.eta_names, ["ETA_LAMBDA"]);
    assert_same_fit(&with, &without);
    let note = dropped_note(&w_with).expect("the dropped η is named");
    assert!(note.contains("omega ETA_Z ~ 0 FIX is held at 0"), "{note}");
}

/// A level whose only κ is a placeholder is left with none, and the model still evaluates as the
/// one written without that κ (#3201 review): `nonmem_anchor/nested_levels_3.ferx` with
/// `K_ARM ~ 0 FIX` equals it with `K_ARM` deleted and `level ARM` kept. Mutation: keep a level's
/// last κ and `K_ARM` stays in the inner problem.
#[test]
fn a_levels_only_kappa_placeholder_goes_and_leaves_the_level_empty() {
    let base = std::fs::read_to_string("nonmem_anchor/nested_levels_3.ferx").unwrap();
    let k_arm = "  kappa K_ARM ~ 3.75478 at ARM weight = NARM\n";
    assert!(base.contains(k_arm) && base.contains("ETA_SP + K_ST + K_ARM"), "the fixture took");
    let with = base.replace(k_arm, "  kappa K_ARM ~ 0.0 FIX at ARM\n");
    let without = base.replace(k_arm, "").replace("ETA_SP + K_ST + K_ARM", "ETA_SP + K_ST");
    let data = "nonmem_anchor/nested_levels_3.csv";
    let ((w_with, with), (_, without)) = (evaluate(&with, data), evaluate(&without, data));
    assert_eq!(with.kappa_names, ["K_ST"]);
    assert!(with.ofv.is_finite(), "{}", with.ofv);
    assert_same_fit(&with, &without);
    let note = dropped_note(&w_with).expect("the dropped κ is named");
    assert!(note.contains("kappa K_ARM ~ 0 FIX is held at 0"), "{note}");
}
