//! #3201: a `kappa NAME ~ 0 FIX` placeholder is held at 0 and dropped, like #3150's `omega`
//! placeholder: carried per occasion through every subject's inner problem it moved the OFV by
//! 2.7e-4 at the initials and cost about 20% of a fit on this fixture. With the placeholders gone
//! the model is the one written without them, so the OFV, every subject's η̂ and κ̂ are its bit
//! for bit. NONMEM 7.5.1 (`nonmem_anchor/iov_zero_fix_kappa.ctl` and `_null.ctl`, `METHOD=1
//! MAXEVAL=0 POSTHOC`, `data/warfarin_iov.csv`) holds an `$OMEGA BLOCK(1) 0 FIX` IOV placeholder at
//! 0 and gives the same objective with and without them, 332.26485163709236 to every digit.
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

/// The `OBJ` of the `ITERATION = -1000000000` row of a NONMEM `.ext`.
fn nonmem_ofv(run: &str) -> f64 {
    let text = std::fs::read_to_string(format!("nonmem_anchor/results/{run}.ext")).unwrap();
    let last = text.lines().find(|l| l.split_whitespace().next() == Some("-1000000000"));
    last.and_then(|l| l.split_whitespace().last()).expect("final row").parse().unwrap()
}

/// ferx's OFV with the placeholders is NONMEM's, with and without them.
///
/// Measured (Linux x86_64, `ci-test`): NONMEM 332.26485163709236 both ways; ferx 332.2648517377 both
/// ways (identical), 1.0e-7 from NONMEM (the closed form's own rounding). Before the change the
/// placeholders moved ferx's OFV to 332.2645799208 (2.7e-4 below); the bound is 270x under that and
/// 10x over the measured gap.
#[test]
fn zero_fix_kappa_placeholders_do_not_move_the_objective_and_match_nonmem() {
    let (nm_with, nm_null) =
        (nonmem_ofv("iov_zero_fix_kappa"), nonmem_ofv("iov_zero_fix_kappa_null"));
    assert_eq!(nm_with, nm_null, "NONMEM: a `0 FIX` IOV placeholder changes nothing");
    let (with, null) = (run(&with_placeholders()).1.ofv, run(IOV).1.ofv);
    assert_eq!(with.to_bits(), null.to_bits());
    assert!((with - nm_with).abs() < 1e-6, "ferx {with} vs NONMEM {nm_with}");
}
