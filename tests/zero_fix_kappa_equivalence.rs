//! #3201: a `kappa NAME ~ 0 FIX` placeholder is held at 0 and dropped, like #3150's `omega`
//! placeholder: carried per occasion through every subject's inner problem it moved the OFV by
//! 2.7e-4 at the initials and cost about 20% of a fit on this fixture. With the placeholders gone
//! the model is the one written without them, so the OFV, every subject's η̂ and κ̂ are its bit
//! for bit.
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{fit, read_nonmem_csv, FitOptions};
use std::path::Path;

const IOV: &str = include_str!("../examples/warfarin_iov.ferx");

/// `examples/warfarin_iov.ferx` with a zero `FIX` κ on `V` and one on `KA`.
fn with_placeholders() -> String {
    IOV.replace(
        "  sigma PROP_ERR",
        "  kappa KAPPA_Z1 ~ 0.0 FIX\n  kappa KAPPA_Z2 ~ 0.0 FIX\n  sigma PROP_ERR",
    )
    .replace("exp(ETA_V)", "exp(ETA_V + KAPPA_Z1)")
    .replace("exp(ETA_KA)", "exp(ETA_KA + KAPPA_Z2)")
}

fn run(model: &str) -> (usize, ferx_core::FitResult) {
    let parsed = parse_full_model(model).expect("the model parses");
    let pop = read_nonmem_csv(Path::new("data/warfarin_iov.csv"), None, Some("OCC")).unwrap();
    let o =
        FitOptions { outer_maxiter: 0, run_covariance_step: false, ..parsed.fit_options.clone() }
            .quiet();
    let r = fit(&parsed.model, &pop, &parsed.model.default_params, &o).expect("evaluates");
    (parsed.model.n_kappa, r)
}

#[test]
fn zero_fix_kappa_placeholders_are_the_reduced_models_bit_for_bit() {
    let source = with_placeholders();
    assert!(source.contains("KAPPA_Z2 ~ 0.0 FIX") && source.contains("exp(ETA_KA + KAPPA_Z2)"));
    let ((k_with, with), (k_null, null)) = (run(&source), run(IOV));
    assert_eq!((k_with, k_null), (1, 1), "the inner problem's κ dimension");
    assert_eq!(with.ofv.to_bits(), null.ofv.to_bits(), "OFV");
    assert!(!with.subjects.is_empty() && with.ebe_kappas.len() == null.ebe_kappas.len());
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (i, (a, b)) in with.subjects.iter().zip(&null.subjects).enumerate() {
        assert_eq!(bits(a.eta.as_slice()), bits(b.eta.as_slice()), "η̂ of subject {}", a.id);
        for (ka, kb) in with.ebe_kappas[i].iter().zip(&null.ebe_kappas[i]) {
            assert_eq!(bits(ka.as_slice()), bits(kb.as_slice()), "κ̂ of subject {}", a.id);
        }
    }
}
