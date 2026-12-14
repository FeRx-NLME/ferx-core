//! `W_OBS_CMT_UNREAD` (#3621) through `fit()`: a PK+PD dataset fitted with a PK-only
//! model is reported, and the shipped per-CMT models on the same data are not.
//!
//! Tier 2: every fit here evaluates once (`outer_maxiter = 0`). The rule's unit tests
//! are in `src/api/tests/obs_cmt_unread_tests.rs`.
use ferx_core::{fit, parse_full_model_file, read_nonmem_csv, FitOptions, FitResult};
use std::path::Path;

const CODE: &str = "W_OBS_CMT_UNREAD";

fn eval(model: &str, data: &str) -> FitResult {
    let root = env!("CARGO_MANIFEST_DIR");
    let parsed = parse_full_model_file(Path::new(&format!("{root}/{model}"))).expect("parses");
    let pop = read_nonmem_csv(Path::new(&format!("{root}/{data}")), None, None).expect("reads");
    let opts = FitOptions { outer_maxiter: 0, run_covariance_step: false, ..parsed.fit_options };
    fit(&parsed.model, &pop, &parsed.model.default_params, &opts).expect("evaluates")
}

#[test]
fn a_pk_only_model_on_pkpd_data_is_reported() {
    // T8: `examples/warfarin.ferx` is `pk one_cpt_oral` with one error model;
    // `emax_pkpd.csv` observes PK on CMT 2 (15 rows) and PD on CMT 3 (12 rows).
    // Mutation: remove the `check_obs_cmt_unread` call from the bundle.
    let res = eval("examples/warfarin.ferx", "data/emax_pkpd.csv");
    let hits: Vec<_> =
        res.warnings_structured.iter().filter(|w| w.message.contains(CODE)).collect();
    assert_eq!(hits.len(), 1, "{:?}", res.warnings);
    assert!(hits[0].message.contains("2 (15 rows), 3 (12 rows)"), "{}", hits[0].message);
    assert_eq!(hits[0].category.as_str(), "data_quality");
}

#[test]
fn the_shipped_per_cmt_models_are_silent() {
    // T9: the same datasets with the models written for them, which declare
    // `CMT=N:` error models. Mutation: drop the `declared_cmts` clause.
    for (model, data) in [
        ("examples/emax_pkpd.ferx", "data/emax_pkpd.csv"),
        ("examples/pkpd_nonmem.ferx", "data/pkpd_nonmem.csv"),
    ] {
        let res = eval(model, data);
        assert!(!res.warnings.iter().any(|w| w.contains(CODE)), "{model}: {:?}", res.warnings);
    }
}
