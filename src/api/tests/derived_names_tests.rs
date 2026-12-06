//! Tier-1 tests for #3445: a `[derived]` name that resolves to nothing is refused
//! (`E_DERIVED_UNKNOWN_NAME`), naming the column and the name. Before, evaluation read
//! it as 0, so `if (FOO == 2) …` gave a plausible wrong value with no warning.
//!
//! One test per input class of the message, each asserting its own clause **and** the
//! absence of the others' (the discriminators):
//!
//! | Class | Read | Says |
//! |---|---|---|
//! | a. unknown | `FOO` | not a parameter, …, data column; no suggestion |
//! | b. near miss | `WTT` | (a) + did you mean `WT` |
//! | c. wrong case | `Wt`, `Ipred` | matches only as written / UPPER / lower + did you mean |
//! | d1. record column | `AMT` | record column; never `[covariates]` |
//! | d2. unread column | `XCOV` | declare it in `[covariates]`; never record column |
//! | negatives | carried `WT`; `WT` on one subject only; no subjects | no refusal |

use super::*;
use crate::parser::model_parser::parse_model_string;
use crate::types::{DoseEvent, Population, Subject};

fn model(derived: &str) -> CompiledModel {
    parse_model_string(&format!(
        "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(40.0, 1.0, 500.0)\n  \
         omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.02\n[individual_parameters]\n  \
         CL = TVCL * exp(ETA_CL)\n  V  = TVV\n[structural_model]\n  \
         pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(PROP)\n\
         [derived]\n  {derived}\n"
    ))
    .expect("parse")
}

fn subject(id: &str, wt: Option<f64>) -> Subject {
    let mut s = Subject {
        id: id.to_string(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: vec![1.0, 4.0],
        observations: vec![2.0, 1.5],
        obs_cmts: vec![1; 2],
        cens: vec![0; 2],
        ..Default::default()
    };
    if let Some(w) = wt {
        s.covariates.insert("WT".to_string(), w);
    }
    s
}

/// Two subjects carrying `WT`, read from a file whose header also has `AMT` and an
/// unread `XCOV`.
fn population(wt: [Option<f64>; 2]) -> Population {
    Population {
        subjects: vec![subject("1", wt[0]), subject("2", wt[1])],
        covariate_names: vec!["WT".to_string()],
        dv_column: "DV".to_string(),
        input_columns: ["ID", "TIME", "DV", "AMT", "CMT", "WT", "XCOV"].map(String::from).to_vec(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

/// The one refusal of `derived` on the carried population; its message.
fn refusal(derived: &str) -> String {
    let diags = check_derived_names(&model(derived), &population([Some(70.0), Some(80.0)]));
    assert_eq!(diags.len(), 1, "{derived}: {diags:?}");
    assert_eq!(diags[0].code, "E_DERIVED_UNKNOWN_NAME");
    assert_eq!(diags[0].block.as_deref(), Some("derived"));
    diags[0].message.clone()
}

const UNKNOWN: &str = "which is not an individual parameter, compartment, built-in";
const WRONG_CASE: &str = "a name matches only as written, in all upper case or in all lower case";

#[test]
fn a_unknown_name_names_the_column_and_the_name() {
    let m = refusal("F2 = max(IPRED, FOO == 2)");
    assert!(m.starts_with("[derived] `F2` reads `FOO`"), "{m}");
    assert!(m.contains(UNKNOWN) && m.contains("every row would read 0"), "{m}");
    assert!(!m.contains("Did you mean") && !m.contains("column of the data"), "{m}");
    // A one-letter name is one edit from every one-letter name (`V`): no suggestion.
    let m = refusal("X = Q");
    assert!(m.contains(UNKNOWN) && !m.contains("Did you mean"), "{m}");
}

#[test]
fn b_near_miss_suggests_the_name() {
    let m = refusal("X = WTT");
    assert!(m.contains(UNKNOWN) && m.ends_with("Did you mean `WT`?"), "{m}");
    assert!(!m.contains(WRONG_CASE), "{m}");
}

#[test]
fn c_wrong_case_says_how_names_match() {
    // One per candidate source: covariate, built-in, individual parameter, compartment.
    for (read, want) in [("Wt", "WT"), ("Ipred", "IPRED"), ("Cl", "CL"), ("Central", "central")] {
        let m = refusal(&format!("X = {read}"));
        assert!(m.contains(WRONG_CASE), "{m}");
        assert!(m.ends_with(&format!("Did you mean `{want}`?")), "{m}");
        assert!(!m.contains(UNKNOWN), "{m}");
    }
}

/// An earlier `[derived]` column is a candidate; a later one is not, since it does not
/// resolve there (#3450 review row 1).
#[test]
fn c_wrong_case_of_an_earlier_column_only() {
    let m = refusal("KE = CL / V\n  X = Ke");
    assert!(m.contains(WRONG_CASE) && m.ends_with("Did you mean `KE`?"), "{m}");
    let m = refusal("X = Ke\n  KE = CL / V");
    assert!(m.contains(UNKNOWN) && !m.contains("Did you mean"), "{m}");
}

#[test]
fn d1_record_column_is_not_readable() {
    let m = refusal("X = AMT");
    assert!(m.contains("a record column of the data") && m.contains("`AMT`"), "{m}");
    assert!(!m.contains("[covariates]") && !m.contains(UNKNOWN), "{m}");
}

#[test]
fn d2_unread_column_is_declared_in_covariates() {
    let m = refusal("X = XCOV");
    assert!(m.contains("not read as a covariate: declare `XCOV` in `[covariates]`"), "{m}");
    assert!(!m.contains("record column") && !m.contains(UNKNOWN), "{m}");
}

#[test]
fn a_name_some_subject_carries_is_not_refused() {
    let m = model("X = WT + wt\n  Y = CMT + central + CL");
    assert!(check_derived_names(&m, &population([Some(70.0), Some(80.0)])).is_empty());
    // Missing from one subject is `W_COVARIATE_MISSING`'s case, not this refusal.
    assert!(check_derived_names(&m, &population([Some(70.0), None])).is_empty());
    // Carried only in the per-observation snapshots, which `[derived]` reads per row
    // (`Subject::obs_cov`): an in-memory subject may have no static entry.
    let mut snapshots = population([None, None]);
    for subj in &mut snapshots.subjects {
        subj.obs_covariates = vec![[("WT".to_string(), 70.0)].into(); 2];
    }
    assert!(check_derived_names(&model("X = WT"), &snapshots).is_empty(), "snapshot carries it");
    let unknown = model("X = FOO");
    let mut empty = population([None, None]);
    empty.subjects.clear();
    assert!(check_derived_names(&unknown, &empty).is_empty(), "no subject evaluates nothing");
}

/// Both entry checks carry it: the fit's (`check_model_data`) and the simulation's.
#[test]
fn fit_and_simulate_checks_refuse_an_unknown_name() {
    let m = model("X = FOO");
    let pop = population([Some(70.0), Some(80.0)]);
    for (entry, diags) in
        [("fit", check_model_data(&m, &pop)), ("simulate", check_simulation_data(&m, &pop))]
    {
        assert!(diags.iter().any(|d| d.code == "E_DERIVED_UNKNOWN_NAME"), "{entry}: {diags:?}");
    }
}
