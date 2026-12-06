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
//! | d1. record column | `AMT` | the reader's rule, no remedy (#3454 review); never `[covariates]` |
//! | d2. unread column | `XCOV` | declare it in `[covariates]`; never "renames" |
//! | e. `[data]` rename | `CONC` (`DV = CONC`), `DOSE`, `weight` | renamed to …: write the new name |
//! | f. `iov_column` | `OCC` | declare it in `[covariates]` (#3452: that reads it) |
//! | negatives | carried `WT`; `WT` on one subject only; no subjects | no refusal |

use super::*;
use crate::parser::model_parser::parse_model_string;
use crate::types::{DoseEvent, Population, Subject};

fn model(derived: &str) -> CompiledModel {
    model_with("", derived)
}

/// `model` with a `[data]` block whose body is `data` (its renames), when not empty.
fn model_with(data: &str, derived: &str) -> CompiledModel {
    let data = if data.is_empty() { String::new() } else { format!("[data]\n  {data}\n") };
    parse_model_string(&format!(
        "{data}[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(40.0, 1.0, 500.0)\n  \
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

/// Two subjects carrying `WT`, read from a file whose header also has `AMT`, an unread
/// `XCOV` and an `OCC` occasion column. The headers are the ones the reader writes,
/// after any `[data]` rename (`DV`, never `CONC`).
fn population(wt: [Option<f64>; 2]) -> Population {
    Population {
        subjects: vec![subject("1", wt[0]), subject("2", wt[1])],
        covariate_names: vec!["WT".to_string()],
        dv_column: "DV".to_string(),
        input_columns: ["ID", "TIME", "DV", "AMT", "CMT", "WT", "XCOV", "OCC"]
            .map(String::from)
            .to_vec(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

/// The one refusal of `derived` on the carried population; its message.
fn refusal(derived: &str) -> String {
    refusal_with("", derived)
}

/// `refusal` of a model with the `[data]` body `data`.
fn refusal_with(data: &str, derived: &str) -> String {
    let diags =
        check_derived_names(&model_with(data, derived), &population([Some(70.0), Some(80.0)]));
    assert_eq!(diags.len(), 1, "{derived}: {diags:?}");
    assert_eq!(diags[0].code, "E_DERIVED_UNKNOWN_NAME");
    assert_eq!(diags[0].block.as_deref(), Some("derived"));
    diags[0].message.clone()
}

const UNKNOWN: &str = "which is not an individual parameter, compartment, built-in";
const DECLARE: &str = "a column of the data that was not read as a covariate: declare";
const WRONG_CASE: &str = "a name matches only as written, in all upper case or in all lower case";

#[test]
fn a_unknown_name_names_the_column_and_the_name() {
    let m = refusal("F2 = max(IPRED, FOO == 2)");
    assert!(m.starts_with("[derived] `F2` reads `FOO`"), "{m}");
    assert!(m.contains(UNKNOWN) && m.contains("every row would read 0"), "{m}");
    assert!(!m.contains("Did you mean") && !m.contains("column of the data"), "{m}");
    assert!(!m.contains("renames"), "{m}");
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

/// A record column states the reader's rule and gives no remedy (#3454 review). #3445's
/// "`[derived]` cannot read it" is false, since `[covariates] AMT continuous` reads it.
/// When this test was written, declaring it read each subject's first dose on every
/// observation row. The cause was `prune_irrelevant_tv_covariates` clearing the per-row
/// snapshots of a column no individual parameter reads, not blank `AMT` cells. Since
/// #3456 a declared `AMT` reads the last dose carried forward, as NONMEM's
/// `IF (AMT.GT.0) LDOSE = AMT` does (`tests/derived_reads_unpruned_values.rs`). The
/// message text is #3455's to change. Mutations: drop the record-column branch (the
/// declare text); put "cannot read it" back.
#[test]
fn d1_record_column_states_the_rule_without_a_remedy() {
    assert_eq!(
        refusal("X = AMT"),
        "[derived] `X` reads `AMT`, a record column of the data: the reader keeps `AMT` in \
         the dose and observation records, not as a covariate."
    );
}

#[test]
fn d2_unread_column_is_declared_in_covariates() {
    let m = refusal("X = XCOV");
    assert!(m.contains(&format!("{DECLARE} `XCOV` in `[covariates]`")), "{m}");
    assert!(!m.contains("renames") && !m.contains(UNKNOWN), "{m}");
}

/// A header `[data]` renames is read under its new name only, so declaring the old
/// one finds nothing (#3452, measured: `E_MISSING_COVARIATE`). Before, `CONC` under
/// `DV = CONC` got "not … data column", which is false. Both spellings: the reader
/// matches a rename's header case-insensitively. Mutations: drop the parser's
/// `data_renames` assignment, drop the branch, match the header with `==`, or swap
/// the pair in the message.
#[test]
fn e1_role_rename_tells_the_new_name() {
    for read in ["CONC", "conc"] {
        // The whole text: every clause pinned (#3454 review row 2).
        assert_eq!(
            refusal_with("DV = CONC", &format!("X = {read}")),
            format!(
                "[derived] `X` reads `{read}`, which `[data]` renames to `DV`: the column is \
                 read as `DV` only, so write `DV`."
            )
        );
    }
    let diags =
        check_derived_names(&model_with("DV = CONC", "X = CONC"), &population([Some(70.0); 2]));
    let want = "write `DV` (`[data]` renames `CONC` to it)";
    assert_eq!(diags[0].suggestion.as_deref(), Some(want), "{diags:?}");
}

/// Another role, one that is not a `[derived]` built-in (`TAFD` is one, so it never
/// reaches the check): the message names that rename's new name, not `DV`. A read of
/// `AMT` then gets the class-d1 text.
#[test]
fn e2_rename_of_another_role() {
    let m = refusal_with("AMT = DOSE", "X = DOSE");
    assert!(m.contains("which `[data]` renames to `AMT`") && !m.contains("`DV`"), "{m}");
}

/// `[data]` renames any column, not only a role (`docs/model-file/data.qmd`): the same
/// class. Mutation: restrict the branch to renames onto a record column.
#[test]
fn e3_non_role_rename() {
    let m = refusal_with("WT = weight", "X = weight");
    assert!(m.contains("which `[data]` renames to `WT`") && m.ends_with("write `WT`."), "{m}");
}

/// A name that is still a header of the data is that column, not a rename's old header
/// (#3454 review row 1): `AMT = amt` maps a lower-case file header onto the role, and a
/// swap leaves an `XCOV` column (from `B`) though `XCOV` itself is renamed to `A`. Each
/// gets the class-d text for the column that exists (d1 for `AMT`, d2 for `XCOV`).
/// Mutation: test the renames before `input_columns`.
#[test]
fn e4_a_surviving_header_is_not_a_rename() {
    let m = refusal_with("AMT = amt", "X = AMT");
    assert!(m.contains("a record column of the data") && !m.contains("renames"), "{m}");
    let m = refusal_with("A = XCOV\n  XCOV = B", "X = XCOV");
    assert!(m.contains(&format!("{DECLARE} `XCOV` in `[covariates]`")), "{m}");
    assert!(!m.contains("renames"), "{m}");
}

/// The `iov_column` keeps the `[covariates]` advice: declaring it reads it (#3452,
/// measured: `[covariates] OCC categorical` with `iov_column = OCC` passes `ferx check`).
/// No IOV-specific code exists to mutate; this pins the measured behaviour against the
/// record-column text #3452 first proposed for it.
#[test]
fn f_iov_column_is_declared_in_covariates() {
    let m = refusal("X = OCC");
    assert!(m.contains(&format!("{DECLARE} `OCC` in `[covariates]`")), "{m}");
    assert!(!m.contains("cannot read") && !m.contains("renames"), "{m}");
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
