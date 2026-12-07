//! Tier-1 tests for #3476: `validate_output_columns` matches a covariate or individual
//! parameter as the echo reads it (`derived_match`, the `[derived]` rule), and
//! `check_simulation_data` runs it too.
//!
//! | Row | Input | Outcome |
//! |---|---|---|
//! | O1 | covariates `{Wt, wT}`, `[output] WT` | `E_OUTPUT_AMBIGUOUS_COLUMN`, data columns |
//! | O1r | the same pair in one `obs_covariates` map only | as O1 |
//! | O1s | O1 plus an individual parameter `WT` | as O1: no fall-through |
//! | O2 | individual parameters `Ka`, `kA`, `[output] KA` | ambiguous, individual parameters |
//! | O2r | O2 with data `KA` on one subject of two | as O2: the other subject reads them |
//! | O3 | covariates `{Wt, wT, wt}`, `[output] WT` | ambiguous, the three names sorted |
//! | W1–W3 | a name matching only in case | `E_OUTPUT_UNKNOWN_COLUMN`, wrong-case text |
//! | U1 | `[output] NOPE` | `E_OUTPUT_UNKNOWN_COLUMN`, "Known:" text |
//! | N1–N7 | exact or single match, per-map uniqueness, a `[derived]` shadow, data resolving on every map | nothing |
//! | S1, S2 | U1 and O1 through `check_simulation_data` | the fit's code and text |

use super::*;
use crate::parser::model_parser::parse_model_string;
use crate::types::{DoseEvent, Population, Subject};
use std::collections::HashMap;

/// An analytical model (ODE models refuse individual parameters that differ only in
/// case at parse) with extra `[individual_parameters]` lines `indiv`, a `[derived]`
/// body `derived` (none when empty) and the `[output]` names `output`.
fn model(indiv: &str, derived: &str, output: &str) -> CompiledModel {
    let derived =
        if derived.is_empty() { String::new() } else { format!("[derived]\n  {derived}\n") };
    parse_model_string(&format!(
        "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(40.0, 1.0, 500.0)\n  \
         omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.02\n[individual_parameters]\n  \
         CL = TVCL * exp(ETA_CL)\n  V  = TVV\n  {indiv}\n[structural_model]\n  \
         pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(PROP)\n\
         {derived}[output]\n  {output}\n"
    ))
    .expect("parse")
}

fn covs(names: &[&str]) -> HashMap<String, f64> {
    names.iter().enumerate().map(|(i, n)| (n.to_string(), 70.0 + i as f64)).collect()
}

/// A subject whose baseline covariates are `names`.
fn subject(id: &str, names: &[&str]) -> Subject {
    Subject {
        id: id.to_string(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 4.0],
        observations: vec![2.0, 1.5],
        obs_cmts: vec![1; 2],
        cens: vec![0; 2],
        covariates: covs(names),
        ..Default::default()
    }
}

fn population(subjects: Vec<Subject>) -> Population {
    let mut names: Vec<String> = subjects
        .iter()
        .flat_map(|s| std::iter::once(&s.covariates).chain(s.record_maps()))
        .flat_map(|m| m.keys().cloned())
        .collect();
    names.sort();
    names.dedup();
    Population {
        subjects,
        covariate_names: names,
        dv_column: "DV".to_string(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

/// Both subjects carry the covariates `names`.
fn pop(names: &[&str]) -> Population {
    population(vec![subject("1", names), subject("2", names)])
}

fn errors(m: &CompiledModel, p: &Population) -> Vec<Diagnostic> {
    validate_output_columns(m, p).into_iter().filter(|d| d.code.starts_with("E_")).collect()
}

/// The one error; its message.
fn one(m: &CompiledModel, p: &Population, code: &str) -> String {
    let e = errors(m, p);
    assert_eq!(e.len(), 1, "{e:?}");
    assert_eq!(e[0].code, code, "{e:?}");
    e[0].message.clone()
}

const NONE_AS_WRITTEN: &str = "but none of them as written";
const SPELT: &str = "Write one of them as it is spelt";
const ONLY_CASE: &str =
    "only in case: a name reads a column as written, in all upper case or in all lower case";

#[test]
fn ambiguous_output_name_is_refused_per_subject_map() {
    // O1: two data columns, one subject map, neither `WT` as written.
    let m = one(&model("", "", "WT"), &pop(&["Wt", "wT"]), "E_OUTPUT_AMBIGUOUS_COLUMN");
    assert!(m.starts_with("[output] column `WT` at subject `1`"), "{m}");
    assert!(m.contains("the data columns `Wt` and `wT`") && m.contains(NONE_AS_WRITTEN), "{m}");
    assert!(m.contains(SPELT) && !m.contains("individual parameter"), "{m}");
    assert!(!m.contains("Known:") && !m.contains("only in case"), "{m}");
    let d = &errors(&model("", "", "WT"), &pop(&["Wt", "wT"]))[0];
    assert_eq!(d.block.as_deref(), Some("output"));
    assert_eq!(d.suggestion.as_deref(), Some("write one of `Wt` and `wT` as it is spelt"));

    // O1r: the pair only in an observation record's map.
    let mut s = subject("1", &["Wt"]);
    s.obs_covariates = vec![covs(&["Wt"]), covs(&["Wt", "wT"])];
    let m = one(&model("", "", "WT"), &population(vec![s]), "E_OUTPUT_AMBIGUOUS_COLUMN");
    assert!(m.contains("the data columns `Wt` and `wT`"), "{m}");

    // O1s: an individual parameter `WT` is not read instead (no fall-through).
    let m = one(&model("WT = 5", "", "WT"), &pop(&["Wt", "wT"]), "E_OUTPUT_AMBIGUOUS_COLUMN");
    assert!(m.contains("data columns") && !m.contains("individual parameter"), "{m}");

    // O2: two individual parameters.
    let m = one(&model("Ka = 1\n  kA = 2", "", "KA"), &pop(&[]), "E_OUTPUT_AMBIGUOUS_COLUMN");
    assert!(m.starts_with("[output] column `KA`, which matches"), "{m}");
    assert!(m.contains("the individual parameters `Ka` and `kA`"), "{m}");
    assert!(!m.contains("data column") && !m.contains("at subject"), "{m}");
    let d = &errors(&model("Ka = 1\n  kA = 2", "", "KA"), &pop(&[]))[0];
    assert_eq!(d.suggestion.as_deref(), Some("write one of `Ka` and `kA` as it is spelt"));

    // O2r: the data resolve `KA` on subject 1 only; subject 2 reads the parameters.
    let partial = population(vec![subject("1", &["KA"]), subject("2", &[])]);
    let m = one(&model("Ka = 1\n  kA = 2", "", "KA"), &partial, "E_OUTPUT_AMBIGUOUS_COLUMN");
    assert!(m.contains("the individual parameters `Ka` and `kA`"), "{m}");

    // O3: every key `WT` is the upper-case spelling of, sorted, on fresh maps.
    for _ in 0..32 {
        let m = one(&model("", "", "WT"), &pop(&["wt", "wT", "Wt"]), "E_OUTPUT_AMBIGUOUS_COLUMN");
        assert!(m.contains("the data columns `Wt`, `wT` and `wt`"), "{m}");
    }

    // One diagnostic per distinct set of names, naming the first subject carrying it.
    let two_sets = population(vec![
        subject("1", &["Wt", "wT"]),
        subject("2", &["Wt", "wT"]),
        subject("3", &["wt", "Wt"]),
    ]);
    let e = errors(&model("", "", "WT"), &two_sets);
    assert_eq!(e.len(), 2, "{e:?}");
    assert!(e[0].message.contains("at subject `1`") && e[1].message.contains("at subject `3`"));
}

#[test]
fn unambiguous_output_names_pass() {
    // N1: both spelt as written.
    assert!(errors(&model("", "", "WT wt"), &pop(&["WT", "wt"])).is_empty());
    // N2: `Wt` on one subject, `wT` on the other: each map has one match.
    let split = population(vec![subject("1", &["Wt"]), subject("2", &["wT"])]);
    assert!(errors(&model("", "", "WT"), &split).is_empty());
    // N3: exact spelling among an ambiguous pair.
    assert!(errors(&model("", "", "Wt"), &pop(&["Wt", "wT"])).is_empty());
    // N4: individual parameters spelt as written.
    assert!(errors(&model("cl = 2 * TVCL", "", "CL cl"), &pop(&[])).is_empty());
    // N5: a `[derived]` column of that name is written instead of the echo.
    assert!(errors(&model("", "WT = 1", "WT"), &pop(&["Wt", "wT"])).is_empty());
    // N6: an all-lower read of an upper-case column.
    assert!(errors(&model("", "", "wt"), &pop(&["WT"])).is_empty());
    // N7: every map resolves `WT`, so the echo never reaches the parameters `Wt`, `wT`.
    for data in [&["WT"][..], &["wt"]] {
        assert!(errors(&model("Wt = 1\n  wT = 2", "", "WT"), &pop(data)).is_empty());
    }
}

#[test]
fn wrong_case_output_name_is_refused_with_its_spelling() {
    // W1: one data column.
    let m = one(&model("", "", "Wt"), &pop(&["WT"]), "E_OUTPUT_UNKNOWN_COLUMN");
    assert!(m.starts_with("[output] column `Wt` matches the data column `WT` "), "{m}");
    assert!(m.contains(ONLY_CASE) && m.ends_with("Write `WT`."), "{m}");
    assert!(!m.contains("not recognised") && !m.contains("Known:"), "{m}");
    assert!(!m.contains("individual parameter"), "{m}");
    let d = &errors(&model("", "", "Wt"), &pop(&["WT"]))[0];
    assert_eq!(d.suggestion.as_deref(), Some("write `WT`"));
    assert_eq!(d.block.as_deref(), Some("output"));

    // W2: one individual parameter.
    let m = one(&model("", "", "Cl"), &pop(&[]), "E_OUTPUT_UNKNOWN_COLUMN");
    assert!(m.contains("matches the individual parameter `CL` only in case"), "{m}");
    assert!(m.ends_with("Write `CL`.") && !m.contains("data column"), "{m}");

    // W3: two data columns.
    let m = one(&model("", "", "Wt"), &pop(&["WT", "wt"]), "E_OUTPUT_UNKNOWN_COLUMN");
    assert!(m.contains("matches the data columns `WT` and `wt` only in case"), "{m}");
    assert!(m.ends_with(&format!("{SPELT}.")) && !m.contains("ambiguous"), "{m}");

    // Both sources, joined.
    let m = one(&model("wt = 1", "", "Wt"), &pop(&["WT"]), "E_OUTPUT_UNKNOWN_COLUMN");
    assert!(
        m.contains("the data column `WT` and the individual parameter `wt` only in case"),
        "{m}"
    );

    // U1: no spelling at all keeps the old text, without the case sentence.
    let m = one(&model("", "", "NOPE"), &pop(&["WT"]), "E_OUTPUT_UNKNOWN_COLUMN");
    assert!(m.contains("is not recognised") && m.contains("Known: WT"), "{m}");
    assert!(!m.contains("only in case"), "{m}");
}

/// S1, S2: the simulation's entry check refuses what the fit's does, in the same words.
#[test]
fn fit_and_simulate_refuse_the_same_output_names() {
    for (m, p, code) in [
        (model("", "", "NOPE"), pop(&["WT"]), "E_OUTPUT_UNKNOWN_COLUMN"),
        (model("", "", "WT"), pop(&["Wt", "wT"]), "E_OUTPUT_AMBIGUOUS_COLUMN"),
    ] {
        let fit: Vec<_> = check_model_data(&m, &p).into_iter().filter(|d| d.code == code).collect();
        let sim: Vec<_> =
            check_simulation_data(&m, &p).into_iter().filter(|d| d.code == code).collect();
        assert_eq!(fit.len(), 1, "{code} fit: {fit:?}");
        assert_eq!(sim.len(), 1, "{code} simulate: {sim:?}");
        assert_eq!(fit[0].message, sim[0].message);
    }
}

/// The entry with no parameter table, which never echoes `[output]`, refuses it too.
#[test]
fn simulate_without_a_parameter_table_refuses_an_unknown_output_name() {
    let m = model("", "", "NOPE");
    let params = m.default_params.clone();
    let err = crate::api::simulate(&m, &pop(&["WT"]), &params, 1).expect_err("refused");
    assert_eq!(err.code(), Some("E_OUTPUT_UNKNOWN_COLUMN"), "{err}");
    assert!(err.to_string().contains("`NOPE`"), "{err}");
}
