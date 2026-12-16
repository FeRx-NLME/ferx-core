//! Tier-1 tests for #2960: the value `fit()` runs at when `ode_abstol` is not set.
use super::*;
use crate::api::ReaderSettings;
use crate::parser::model_parser::parse_full_model;
use crate::types::ParsedModel;

/// A one-compartment `[odes]` model; `rest` is the error model and what follows it.
fn model(rest: &str) -> ParsedModel {
    parse_full_model(&format!(
        "[parameters]\n  theta TVCL(1, 0.01, 10)\n  theta TVV(10, 0.1, 100)\n  \
         omega ETA_CL ~ 0.1\n  sigma EPS ~ 0.1\n  sigma EPS2 ~ 0.1\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n\
         [structural_model]\n  ode(obs_cmt=central, states=[central, effect])\n\
         [odes]\n  d/dt(central) = -CL/V * central\n  d/dt(effect) = central - effect\n{rest}"
    ))
    .expect("model parses")
}

const PROPORTIONAL: &str = "[error_model]\n  DV ~ proportional(EPS)\n";
const PER_CMT: &str =
    "[error_model]\n  CMT=1: DV ~ proportional(EPS)\n  CMT=2: DV ~ additive(EPS2)\n";

/// One subject: a dose of `amt`, then `rows` of `DV,CMT,CENS`.
fn population(parsed: &ParsedModel, amt: &str, rows: &[&str]) -> Population {
    let mut csv = format!("ID,TIME,EVID,AMT,DV,CMT,CENS\n1,0,1,{amt},.,1,0\n");
    for (i, row) in rows.iter().enumerate() {
        csv += &format!("1,{},0,.,{row}\n", i + 1);
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("data.csv");
    std::fs::write(&path, csv).expect("write data");
    crate::api::read_population_with(
        &parsed.model,
        &ReaderSettings::from_parsed(parsed),
        path.to_str().expect("utf-8 path"),
    )
    .expect("data reads")
    .0
}

/// The tolerance a fit of `rest`'s model to the data runs at, over options left at default.
fn abstol(rest: &str, amt: &str, rows: &[&str]) -> f64 {
    let parsed = model(rest);
    let pop = population(&parsed, amt, rows);
    let mut options = FitOptions::default();
    pin_ode_abstol(&parsed.model, &pop, &mut options);
    options.ode_abstol
}

#[track_caller]
fn assert_rel(got: f64, want: f64) {
    assert!((got / want - 1.0).abs() < 1e-12, "got {got:e}, want {want:e}");
}

/// The largest DV sets the scale, not the smallest or the last; never looser than 1e-6, and
/// bit-identical to it on data at or above 1.
#[test]
fn the_largest_dv_sets_the_scale_and_the_default_is_never_loosened() {
    assert_rel(abstol(PROPORTIONAL, "100", &["1e-4,1,0", "4e-4,1,0", "2e-4,1,0"]), 4e-10);
    assert_eq!(abstol(PROPORTIONAL, "100", &["1,1,0", "50,1,0"]).to_bits(), 1e-6f64.to_bits());
}

/// A change-from-baseline DV is signed; its magnitude is what counts.
#[test]
fn a_negative_dv_counts_by_its_magnitude() {
    assert_rel(abstol(PROPORTIONAL, "100", &["-5e-3,1,0", "1e-3,1,0"]), 5e-9);
}

/// A PD endpoint in the hundreds does not hide a PK endpoint at 1e-4.
#[test]
fn the_smallest_endpoint_wins() {
    assert_rel(abstol(PER_CMT, "100", &["1e-4,1,0", "300,2,0"]), 1e-10);
}

/// An all-zero endpoint says nothing about scale; it must not drive the tolerance to its floor.
#[test]
fn an_all_zero_endpoint_is_skipped() {
    assert_rel(abstol(PER_CMT, "100", &["1e-2,1,0", "0,2,0", "0,2,0"]), 1e-8);
    assert_eq!(abstol(PER_CMT, "100", &["5,1,0", "0,2,0"]), 1e-6);
}

/// A censored row holds the LOQ. Here it is the only large value, so counting it would leave
/// the tolerance at 1e-6.
#[test]
fn a_censored_row_is_skipped() {
    assert_rel(abstol(PROPORTIONAL, "100", &["1e-3,1,0", "7,1,1"]), 1e-9);
    // An endpoint with nothing but censored rows does not qualify at all.
    assert_eq!(abstol(PROPORTIONAL, "100", &["1e-3,1,1"]), 1e-6);
}

/// `DV ~ log_additive` data are already logged: ln(1e-4) = -9.2 is a concentration of 1e-4.
/// `log(DV) ~ additive` data are on the natural scale, so the same number is 9.2 and no
/// tightening; the pair dies on dropping the `exp` and on applying it to both.
#[test]
fn a_pre_logged_dv_is_exponentiated_and_a_natural_one_is_not() {
    let pre_logged = "[error_model]\n  DV ~ log_additive(EPS)\n";
    let natural = "[error_model]\n  log(DV) ~ additive(EPS)\n";
    let ln = format!("{},1,0", 1e-4f64.ln());
    assert_rel(abstol(pre_logged, "100", &[&ln]), 1e-10);
    assert_rel(abstol(natural, "100", &["1e-4,1,0"]), 1e-10);
    assert_eq!(abstol(natural, "100", &["9.2,1,0"]), 1e-6);
}

/// Dose in mg, DV in ng/mL (`C = central / V * 1000`): the DV is near 1 while the states are
/// not, and only the dose says so.
#[test]
fn a_small_dose_beside_a_large_dv_tightens() {
    assert_rel(abstol(PROPORTIONAL, "0.05", &["1.2,1,0"]), 5e-8);
    // A zero-amount dose record is no scale.
    assert_eq!(abstol(PROPORTIONAL, "0", &["1.2,1,0"]), 1e-6);
}

/// The scaled value stops at the tightest tolerance the solver can use.
#[test]
fn the_result_is_floored() {
    assert_eq!(abstol(PROPORTIONAL, "1e-30", &["1,1,0"]), ABSTOL_FLOOR);
}

/// FREM covariate rows carry covariate values (a 0.02 here), not a state.
#[test]
fn a_frem_covariate_row_is_skipped() {
    let parsed = model(PROPORTIONAL);
    let mut pop = population(&parsed, "100", &["5,1,0", "0.02,2,0"]);
    let run = |pop: &Population| {
        let mut options = FitOptions::default();
        pin_ode_abstol(&parsed.model, pop, &mut options);
        options.ode_abstol
    };
    assert_rel(run(&pop), 2e-8);
    pop.subjects[0].fremtype = vec![0, 100];
    assert_eq!(run(&pop), 1e-6);
}

/// A binary endpoint beside a PK one: its rows are 0/1 codes, with no event in this data.
#[cfg(feature = "survival")]
#[test]
fn a_binary_endpoint_does_not_set_the_scale() {
    let rest = "[error_model]\n  DV ~ proportional(EPS)\n\
                [binary_model]\n  cmt = 3\n  logit = TVCL\n";
    assert_eq!(abstol(rest, "100", &["50,1,0", "0,3,0", "0,3,0"]), 1e-6);
    assert_rel(abstol(rest, "100", &["1e-3,1,0", "1,3,0"]), 1e-9);
}

/// An explicit `ode_abstol` is kept, however it reached the fit, and `1e-6` most of all: it is
/// the one value that cannot be told from "not set" by looking at it.
#[test]
fn an_explicit_tolerance_is_kept_on_every_path() {
    let small = &["1e-4,1,0"][..];
    let run = |parsed: &ParsedModel, mut options: FitOptions| {
        pin_ode_abstol(&parsed.model, &population(parsed, "100", small), &mut options);
        options.ode_abstol
    };
    let unset = model(PROPORTIONAL);
    let keyed = |v: &str| {
        let mut o = FitOptions::default();
        crate::parser::model_parser::apply_fit_option(&mut o, "ode_abstol", v).expect("applies");
        o
    };
    // The straddle: unset is scaled.
    assert_rel(run(&unset, FitOptions::default()), 1e-10);
    // A call-time setting (ferx-r's `settings`, the merged `[fit_options]`).
    assert_eq!(run(&unset, keyed("1e-6")), 1e-6);
    // A value assigned in code, with no key recorded.
    assert_eq!(run(&unset, FitOptions { ode_abstol: 1e-5, ..Default::default() }), 1e-5);
    // The model file's, under a caller's default options (`fit_from_files`).
    for (text, baked) in [("1e-6", 1e-6), ("1e-5", 1e-5)] {
        let file = model(&format!("{PROPORTIONAL}[fit_options]\n  ode_abstol = {text}\n"));
        let options = FitOptions::default();
        assert_eq!(run(&file, options), 1e-6, "left alone, so the spec's {baked:e} applies");
        assert_eq!(file.model.integrator_spec().expect("ode").solver_opts.abstol, baked);
    }
    // ferx-r's unconditional `sync_ode_solver_opts`, with the key and without it.
    let mut synced = model(PROPORTIONAL);
    synced.model.sync_ode_solver_opts(&keyed("1e-6"));
    assert_eq!(run(&synced, FitOptions::default()), 1e-6);
    synced.model.sync_ode_solver_opts(&FitOptions::default());
    assert_rel(run(&synced, FitOptions::default()), 1e-10);
}

/// A tool pins on the original population; a replicate's `fit()` pins again on its own and
/// must not move the value, in either direction.
#[test]
fn a_pinned_tolerance_survives_a_refit_on_other_data() {
    let parsed = model(PROPORTIONAL);
    let large = population(&parsed, "100", &["50,1,0"]);
    let small = population(&parsed, "100", &["1e-4,1,0"]);
    for (first, second, want) in [(&large, &small, 1e-6), (&small, &large, 1e-10)] {
        let mut options = FitOptions::default();
        pin_ode_abstol(&parsed.model, first, &mut options);
        pin_ode_abstol(&parsed.model, second, &mut options);
        assert_rel(options.ode_abstol, want);
    }
}

/// A closed form integrates nothing: its options, and so its worker pool, are untouched.
#[test]
fn a_closed_form_is_left_alone() {
    let parsed = parse_full_model(
        "[parameters]\n  theta TVCL(1, 0.01, 10)\n  theta TVV(10, 0.1, 100)\n  \
         omega ETA_CL ~ 0.1\n  sigma EPS ~ 0.1\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\
         [error_model]\n  DV ~ proportional(EPS)\n",
    )
    .expect("model parses");
    let mut options = FitOptions::default();
    pin_ode_abstol(&parsed.model, &population(&parsed, "100", &["1e-4,1,0"]), &mut options);
    assert_eq!(options.ode_abstol, 1e-6);
    assert!(options.user_set_keys.is_empty());
}
