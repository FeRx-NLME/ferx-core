//! #3469: a subject id that names two subjects is refused wherever the run uses the id
//! string as a key, and accepted everywhere else.
//!
//! The data reader starts a new subject wherever `ID` changes (as NONMEM does), so IDs
//! `1, 2, 1` are three subjects, two of them with id "1". An adaptive run draws η (#947),
//! assay noise, κ and the mixture class per id, `simulate*` on a `[mixture]` model draws the
//! class per id, and supplied η are matched by id: there the two "1" subjects would share
//! draws or a row. A plain `simulate()` draws η and ε from the sequential stream, which
//! keys nothing on the id, so it keeps accepting (as does `fit()`).
//!
//! Every population is read through the CSV reader, so the straddle (`1, 2, 1` against
//! `1, 1, 2`: the same rows, reordered) is the reader's own subject split.
//!
//! | Test | Mutation it kills |
//! |---|---|
//! | `an_adaptive_spec_run_refuses_a_repeated_id` | delete the check in `reject_unsupported_adaptive` |
//! | `contiguous_rows_of_one_id_are_one_subject_and_accepted` | a check that counts rows (or ids in the file) instead of subjects |
//! | `a_programmatic_adaptive_run_refuses_a_repeated_id` | the check moved to the spec entry only |
//! | `simulate_on_a_mixture_model_refuses_a_repeated_id` | delete the `[mixture]`-gated check in `DrawIndependentChecked::run` |
//! | `simulate_without_a_mixture_accepts_a_repeated_id` | the `[mixture]` gate dropped |
//! | `simulate_at_etas_refuses_a_repeated_id` | delete the check in `resolve_supplied_etas` |
//! | `supplied_etas_on_a_mixture_model_are_refused_for_the_mixture_first` | that check moved above the `[mixture]` refusal |
//!
//! Each refusal's text is pinned whole: its first and last sentences are shared, so
//! deleting either reddens every refusal test; the middle sentence is the entry's own, so
//! deleting it (or swapping two entries' sentences) reddens only that entry's test.

use super::*;
use crate::parser::model_parser::{parse_full_model, parse_model_string};
use crate::sim::adaptive::{ControllerCtx, DoseAction};

/// One subject block per id, in the order given: two observations each.
fn population(ids: &[u32]) -> Population {
    use std::io::Write;
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT\n");
    for id in ids {
        for t in [1.0, 2.0] {
            csv.push_str(&format!("{id},{t},1.0,0,0,1\n"));
        }
    }
    let mut f = tempfile::NamedTempFile::new().expect("temp csv");
    f.write_all(csv.as_bytes()).expect("write csv");
    crate::read_nonmem_csv(f.path(), None, None).expect("data must load")
}

fn ids(pop: &Population) -> Vec<&str> {
    pop.subjects.iter().map(|s| s.id.as_str()).collect()
}

/// The TDM example: an ODE model with an `[adaptive_dosing]` spec.
fn tdm() -> (CompiledModel, crate::sim::adaptive::AdaptiveDosingSpec) {
    let src = std::fs::read_to_string("examples/adaptive_tdm_titration.ferx").expect("example");
    let spec = parse_full_model(&src).expect("parse").adaptive_dosing.expect("has a spec");
    (parse_model_string(&src).expect("parse"), spec)
}

fn adaptive_opts() -> AdaptiveSimulateOptions {
    AdaptiveSimulateOptions { seed: Some(1), ..Default::default() }
}

/// A one-compartment IV model, with a two-class `[mixture]` on CL when `mixture`.
fn iv_model(mixture: bool) -> CompiledModel {
    let (mix_theta, mix_block, cl) = if mixture {
        (
            "  theta MIXL(0.0, -10.0, 10.0, FIX)\n",
            "[mixture]\n  nsub = 2\n  logit(1) = MIXL\n",
            "if (MIXNUM == 1) TVCL * exp(ETA_CL) else 4 * TVCL * exp(ETA_CL)",
        )
    } else {
        ("", "", "TVCL * exp(ETA_CL)")
    };
    parse_model_string(&format!(
        "[parameters]\n  theta TVCL(1.0, 0.01, 100.0)\n  theta TVV(10.0, 0.1, 1000.0)\n\
         {mix_theta}  omega ETA_CL ~ 0.09\n  sigma EPS ~ 0.04\n{mix_block}\
         [individual_parameters]\n  CL = {cl}\n  V  = TVV\n[structural_model]\n  \
         pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(EPS)\n"
    ))
    .expect("parse")
}

/// The refusal's text for subject id 1 at positions 1 and 3, with the entry's sentence.
fn refusal_text(why: &str) -> String {
    format!(
        "subject id 1 is used by subjects 1 and 3 of the population (the data reader starts \
         a new subject wherever ID changes). {why} Give each subject a unique ID."
    )
}

const ADAPTIVE_WHY: &str = "An adaptive run keys each subject's random draws (assay noise, κ, \
                            mixture class) by subject id, so the two subjects would draw the \
                            same values.";

fn assert_refused<T>(got: Result<T, crate::EngineError>, why: &str) {
    let Err(e) = got else { panic!("a repeated id must be refused") };
    assert_eq!(e.code(), Some("E_DUPLICATE_SUBJECT_ID"), "{e}");
    assert_eq!(e.block(), None, "{e}");
    assert_eq!(e.to_string(), refusal_text(why));
}

/// Mutation: delete the check in `reject_unsupported_adaptive` (the run goes ahead, and
/// the two "1" subjects draw identical assay noise).
#[test]
fn an_adaptive_spec_run_refuses_a_repeated_id() {
    let (m, spec) = tdm();
    let pop = population(&[1, 2, 1]);
    assert_eq!(ids(&pop), ["1", "2", "1"]);
    assert_refused(
        simulate_adaptive_from_spec(&m, &pop, &m.default_params, 1, &spec, &adaptive_opts()),
        ADAPTIVE_WHY,
    );
}

/// The straddle: `1, 1, 2` is the same rows as `1, 2, 1` in another order, but the rows of
/// id 1 are contiguous, so the reader makes one subject of them and the run goes ahead.
///
/// Mutation: a check that counts rows, or ids as they appear in the file, instead of
/// subjects; it refuses this population too.
#[test]
fn contiguous_rows_of_one_id_are_one_subject_and_accepted() {
    let (m, spec) = tdm();
    let split = population(&[1, 2, 1]);
    let joined = population(&[1, 1, 2]);
    // The pair straddles the check: the same 6 rows, 3 subjects against 2.
    let rows = |p: &Population| p.subjects.iter().map(|s| s.obs_times.len()).sum::<usize>();
    assert_eq!((rows(&split), rows(&joined)), (6, 6));
    assert_eq!((split.subjects.len(), joined.subjects.len()), (3, 2));
    assert_eq!(ids(&joined), ["1", "2"]);
    assert!(split.repeated_id().is_some() && joined.repeated_id().is_none());
    let run =
        simulate_adaptive_from_spec(&m, &joined, &m.default_params, 1, &spec, &adaptive_opts())
            .expect("one subject per id is accepted");
    assert!(run.metrics.iter().any(|r| r.subject == "1"));
    assert!(run.metrics.iter().any(|r| r.subject == "2"));
}

/// Mutation: the check moved from `run_adaptive_population`'s first check to the spec
/// entry only; `simulate_adaptive` then runs.
#[test]
fn a_programmatic_adaptive_run_refuses_a_repeated_id() {
    let (m, _) = tdm();
    let pop = population(&[1, 2, 1]);
    let o = AdaptiveSimulateOptions { decision_times: vec![0.0], ..adaptive_opts() };
    let hold = || |_: &ControllerCtx| vec![DoseAction::Hold];
    assert_refused(simulate_adaptive(&m, &pop, &m.default_params, 1, hold, &o), ADAPTIVE_WHY);
}

/// Mutation: delete the `[mixture]`-gated check in `DrawIndependentChecked::run`; the two
/// "1" subjects then draw the same class.
#[test]
fn simulate_on_a_mixture_model_refuses_a_repeated_id() {
    let m = iv_model(true);
    let pop = population(&[1, 2, 1]);
    assert_refused(
        simulate_with_seed(&m, &pop, &m.default_params, 1, 7),
        "On a [mixture] model each subject's mixture class is drawn per subject id, so the \
         two subjects would draw the same class.",
    );
}

/// The negative: without `[mixture]`, `simulate()` keys nothing on the id (η and ε come
/// from the sequential stream), so the same population runs, one row set per subject.
///
/// Mutation: the `[mixture]` gate dropped from the check in `DrawIndependentChecked::run`.
#[test]
fn simulate_without_a_mixture_accepts_a_repeated_id() {
    let m = iv_model(false);
    let pop = population(&[1, 2, 1]);
    assert!(pop.repeated_id().is_some(), "the population must carry the repeated id");
    let rows = simulate_with_seed(&m, &pop, &m.default_params, 1, 7)
        .expect("a plain simulate() accepts a repeated id");
    assert_eq!(rows.iter().filter(|r| r.id == "1").count(), 4);
    assert_eq!(rows.iter().filter(|r| r.id == "2").count(), 2);
}

/// Mutation: delete the check in `resolve_supplied_etas`; both "1" subjects then take the
/// one supplied row for id 1.
#[test]
fn simulate_at_etas_refuses_a_repeated_id() {
    let m = iv_model(false);
    let pop = population(&[1, 2, 1]);
    let etas = SuppliedEtas::from_table(
        vec!["1".into(), "2".into()],
        m.eta_names.clone(),
        vec![vec![0.1], vec![-0.1]],
    )
    .expect("table");
    let opts = SimulateOptions { seed: Some(7), ..Default::default() };
    assert_refused(
        simulate_at_etas_diag(&m, &pop, &m.default_params, &etas, 1, &opts),
        "Supplied η are matched to subjects by id, so both subjects would take the same row.",
    );
}

/// On a `[mixture]` model supplied η are refused for the mixture, whatever the ids: that
/// refusal comes first, so the user is not sent to fix ids for a run that still cannot go.
/// Mutation: move the repeated-id check above the `[mixture]` refusal in
/// `resolve_supplied_etas`.
#[test]
fn supplied_etas_on_a_mixture_model_are_refused_for_the_mixture_first() {
    let m = iv_model(true);
    let pop = population(&[1, 2, 1]);
    let etas = SuppliedEtas::from_table(
        vec!["1".into(), "2".into()],
        m.eta_names.clone(),
        vec![vec![0.1], vec![-0.1]],
    )
    .expect("table");
    let opts = SimulateOptions { seed: Some(7), ..Default::default() };
    let Err(e) = simulate_at_etas_diag(&m, &pop, &m.default_params, &etas, 1, &opts) else {
        panic!("supplied η on a [mixture] model must be refused");
    };
    assert_eq!(e.code(), Some("E_SUPPLIED_ETAS"), "{e}");
    assert!(e.to_string().contains("not supported on a [mixture] model"), "{e}");
}
