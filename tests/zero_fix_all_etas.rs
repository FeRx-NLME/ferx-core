//! #3381: a model whose every η is an `omega NAME ~ 0 FIX` placeholder loses them all, as NONMEM
//! ignores `$OMEGA 0 FIX`, when its own method chain has no method that requires a random effect.
//! It is then the model written without them, and fits as `examples/one_cpt_iv_pooled.ferx` does.
//!
//! **Tier 2** (every PR): six evaluations and six fits (three methods, each with and without the
//! placeholders) of a 10-subject one-compartment model, and four refusals before any stage runs;
//! about 0.1 s in all.

use ferx_core::*;
use std::path::Path;

/// `examples/one_cpt_iv_pooled.ferx` (no η) under `method`, or the same model with CL and V each
/// written `TV * exp(ETA)` on a `0 FIX` placeholder.
fn model(placeholders: bool, method: &str) -> CompiledModel {
    let (omegas, cl, v) = if placeholders {
        (
            "  omega ETA_CL ~ 0 FIX\n  omega ETA_V ~ 0 FIX\n",
            "TVCL * exp(ETA_CL)",
            "TVV * exp(ETA_V)",
        )
    } else {
        ("", "TVCL", "TVV")
    };
    let src = format!(
        "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(40.0, 1.0, 500.0)\n{omegas}  \
         sigma PROP_ERR ~ 0.02 (sd)\n[individual_parameters]\n  CL = {cl}\n  V = {v}\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  \
         DV ~ proportional(PROP_ERR)\n[fit_options]\n  method = {method}\n"
    );
    parser::model_parser::parse_model_string(&src).unwrap_or_else(|e| panic!("{method}: {e}"))
}

fn population() -> Population {
    read_nonmem_csv(Path::new("data/one_cpt_iv.csv"), None, None).expect("data loads")
}

fn options(method: EstimationMethod, maxiter: usize) -> FitOptions {
    FitOptions {
        method,
        interaction: method != EstimationMethod::Foce,
        outer_maxiter: maxiter,
        run_covariance_step: false,
        verbose: false,
        ..FitOptions::default()
    }
}

/// Under `focei`, `foce` and `laplace` the placeholder model is the η-free one: no η, no EBE, and
/// the evaluation, the fit, its θ and its predictions bit for bit. Mutation: restore the
/// `dropped.len() >= declared` guard and the model keeps two ηs (and the OFVs differ by the
/// `1e-8` floor's residue).
#[test]
fn every_placeholder_goes_and_the_fit_is_the_eta_free_one() {
    let pop = population();
    for (label, method) in [
        ("focei", EstimationMethod::FoceI),
        ("foce", EstimationMethod::Foce),
        ("laplace", EstimationMethod::Laplace),
    ] {
        let (with, without) = (model(true, label), model(false, label));
        assert_eq!(with.n_eta, 0, "{label}: every placeholder goes");
        let note = with.parse_warnings.iter().find(|w| w.starts_with("W_ZERO_FIX_ETA_DROPPED"));
        let note = note.unwrap_or_else(|| panic!("{label}: no note in {:?}", with.parse_warnings));
        assert!(note.contains("ETA_CL, ETA_V") && note.contains("no random effect left"), "{note}");
        for maxiter in [0, 300] {
            let fit = |m: &CompiledModel| {
                ferx_core::fit(m, &pop, &m.default_params, &options(method, maxiter))
                    .unwrap_or_else(|e| panic!("{label}: {e}"))
            };
            let (a, b) = (fit(&with), fit(&without));
            assert_eq!(a.ofv.to_bits(), b.ofv.to_bits(), "{label} maxiter {maxiter}: OFV");
            assert_eq!(a.theta, b.theta, "{label} maxiter {maxiter}: θ");
            assert!(a.subjects.iter().all(|s| s.eta.is_empty()), "{label}: an EBE dimension");
            let preds = |f: &FitResult| -> Vec<Vec<f64>> {
                f.subjects.iter().map(|s| [s.ipred.clone(), s.pred.clone()].concat()).collect()
            };
            assert_eq!(preds(&a), preds(&b), "{label} maxiter {maxiter}: predictions");
        }
    }
}

/// A method that integrates over the random effects refuses the model, as it refuses one written
/// without them, and names the placeholders it lost; a file whose own method chain names one keeps
/// its placeholders.
#[test]
fn a_method_that_requires_random_effects_refuses_and_names_the_placeholders() {
    let pop = population();
    let with = model(true, "focei");
    for (method, code) in [
        (EstimationMethod::Saem, "E_SAEM_NO_RANDOM_EFFECTS"),
        (EstimationMethod::Imp, "E_METHOD_NO_RANDOM_EFFECTS"),
        (EstimationMethod::Impmap, "E_METHOD_NO_RANDOM_EFFECTS"),
        (EstimationMethod::Bayes, "E_METHOD_NO_RANDOM_EFFECTS"),
    ] {
        let err = ferx_core::fit(&with, &pop, &with.default_params, &options(method, 2))
            .expect_err("refused before any stage");
        assert_eq!(err.code(), Some(code), "{method:?}: {err}");
        let text = err.to_string();
        assert!(
            text.contains("ETA_CL, ETA_V") && text.contains("declare an estimated omega"),
            "{method:?}: {text}"
        );
    }
    let saem = model(true, "saem");
    assert_eq!(saem.eta_names, ["ETA_CL", "ETA_V"], "a SAEM file keeps its placeholders");
    assert!(!saem.parse_warnings.iter().any(|w| w.starts_with("W_ZERO_FIX_ETA_DROPPED")));
}
