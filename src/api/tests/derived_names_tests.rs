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
//! | g1. hand-written compartment read | `__cmt_03`, `__cmt_00`, `__CMT_1` | write `compartments[i]` (#3462) |
//! | g2. past the bound | `__cmt_300`, `__cmt_0300`, 23 digits | index exceeds 255; never `compartments[300]` |
//! | g3. no index | `__cmt_`, `__cmt_x`, `__cmt_1x` | not a compartment read; no specific index |
//! | h. ambiguous (#3474, `E_DERIVED_AMBIGUOUS_NAME`) | `WT` over `Wt`, `wT` in one map | matches the data columns … but none as written; never wrong case |
//! | negatives | carried `WT`; `WT` on one subject only; no subjects; `__cmt_1`; carried `__cmt_03` | no refusal |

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
    // A canonical compartment read is never refused, nor is a carried column whose
    // name happens to be in the `__cmt_` spelling: it resolves to the column (#3462).
    assert!(check_derived_names(&model("X = __cmt_1"), &population([None, None])).is_empty());
    let mut odd = population([None, None]);
    odd.subjects[0].covariates.insert("__cmt_03".to_string(), 1.0);
    assert!(check_derived_names(&model("X = __cmt_03"), &odd).is_empty(), "carried column");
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

const HAND_WRITTEN: &str = "a compartment read written by hand";
const NO_INDEX: &str = "which is not a compartment read";

/// The other classes' texts, none of which a `__cmt_` read may carry: it is not an
/// unknown name, a near miss, a wrong-case spelling or a column to declare.
fn assert_only_cmt_class(m: &str) {
    for other in [UNKNOWN, WRONG_CASE, DECLARE, "Did you mean", "renames", "record column"] {
        assert!(!m.contains(other), "{other}: {m}");
    }
}

/// #3462: a hand-written `__cmt_<i>` that `compartments[i]` would not emit, with an index
/// it accepts: write `compartments[i]`. A leading zero is dropped (`00` is index 0); a
/// wrong-case prefix gets the same text, never the wrong-case class, which would advise
/// writing `__cmt_1`. Mutations: delete the branch (generic text); match the prefix
/// case-sensitively (`__CMT_1` generic); skip the leading-zero strip
/// (`compartments[03]`); `<= MAX` to `< MAX` (`__cmt_0255` reads "exceeds").
#[test]
fn g1_hand_written_compartment_read_names_compartments_i() {
    assert_eq!(
        refusal("X = __cmt_03"),
        "[derived] `X` reads `__cmt_03`, a compartment read written by hand: write \
         `compartments[3]`."
    );
    for (read, want) in [
        ("__cmt_00", "compartments[0]"),
        ("__CMT_1", "compartments[1]"),
        ("__cmt_0255", "compartments[255]"),
    ] {
        let m = refusal(&format!("X = {read}"));
        assert!(m.contains(HAND_WRITTEN) && m.ends_with(&format!("write `{want}`.")), "{m}");
        assert!(!m.contains("exceeds") && !m.contains(NO_INDEX), "{m}");
        assert_only_cmt_class(&m);
    }
    let diags = check_derived_names(&model("X = __cmt_03"), &population([Some(70.0); 2]));
    assert_eq!(diags[0].suggestion.as_deref(), Some("write `compartments[3]`"));
}

/// Past `MAX_CMT_INDEX`: the bound, never `compartments[300]` as a spelling to write
/// (it is refused at parse). The index is the digits with leading zeros dropped, and
/// an index too large for `usize` reaches the text intact. Mutation: flip the bound
/// (g1 text).
#[test]
fn g2_index_past_the_bound_names_the_range() {
    assert_eq!(
        refusal("X = __cmt_300"),
        "[derived] `X` reads `__cmt_300`, a compartment read written by hand whose index 300 \
         exceeds the maximum (255): use `compartments[0]` through `compartments[255]`."
    );
    let huge = "99999999999999999999999";
    for (read, index) in
        [("__cmt_256", "256"), ("__cmt_0300", "300"), (&format!("__cmt_{huge}"), huge)]
    {
        let m = refusal(&format!("X = {read}"));
        assert!(m.contains(&format!("whose index {index} exceeds the maximum (255)")), "{m}");
        assert!(!m.contains(&format!("`compartments[{index}]`")), "{m}");
        assert!(!m.contains("write `compartments"), "{m}");
        assert_only_cmt_class(&m);
    }
    let diags = check_derived_names(&model("X = __cmt_300"), &population([Some(70.0); 2]));
    assert_eq!(diags[0].suggestion.as_deref(), Some("use an index from 0 to 255"));
}

/// No index at all: the text names no specific compartment (`__cmt_1x` is not index
/// 1). Mutations: drop the all-digits test (`__cmt_1x` reaches the index arm); drop
/// the empty test (`__cmt_` reaches it and reads index 0).
#[test]
fn g3_no_index_names_no_compartment() {
    for read in ["__cmt_", "__cmt_x", "__cmt_1x"] {
        let m = refusal(&format!("X = {read}"));
        assert_eq!(
            m,
            format!(
                "[derived] `X` reads `{read}`, which is not a compartment read: the `__cmt_` \
                 prefix names one by its index, and `{read}` carries none. Read a compartment \
                 as `compartments[i]`, with `i` a literal integer from 0 to 255."
            )
        );
        assert!(!m.contains(HAND_WRITTEN), "{m}");
        assert_only_cmt_class(&m);
    }
    let diags = check_derived_names(&model("X = __cmt_x"), &population([Some(70.0); 2]));
    assert_eq!(diags[0].suggestion.as_deref(), Some("write `compartments[i]`"));
}

/// A population of one subject per entry of `maps`: its covariates, and its two
/// observation-row maps when `rows` (the subject-level map then empty).
fn case_population(maps: &[&[(&str, f64)]], rows: bool) -> Population {
    let subjects = maps
        .iter()
        .enumerate()
        .map(|(i, pairs)| {
            let mut s = subject(&(i + 1).to_string(), None);
            let map: std::collections::HashMap<String, f64> =
                pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect();
            if rows {
                s.obs_covariates = vec![map.clone(), map];
            } else {
                s.covariates = map;
            }
            s
        })
        .collect();
    Population { subjects, ..population([None, None]) }
}

const AMBIGUOUS: &str = "but none of them as written: a name reads the key spelt exactly as \
                         written, otherwise the single key it is the all-upper- or \
                         all-lower-case spelling of. Write one of them as it is spelt.";

/// The one refusal of `derived` on `pop`, which must be `E_DERIVED_AMBIGUOUS_NAME`
/// at subject `id` with the given sorted `names`, and none of the other classes' text.
fn ambiguous_refusal(derived: &str, pop: &Population, read: &str, id: &str, names: &str) {
    let diags = check_derived_names(&model(derived), pop);
    assert_eq!(diags.len(), 1, "{derived}: {diags:?}");
    let d = &diags[0];
    assert_eq!(
        (d.code.as_str(), d.block.as_deref()),
        ("E_DERIVED_AMBIGUOUS_NAME", Some("derived"))
    );
    assert_eq!(
        d.message,
        format!(
            "[derived] reads `{read}` at subject `{id}`, which matches the data columns \
             {names} {AMBIGUOUS}"
        )
    );
    assert_eq!(
        d.suggestion.as_deref(),
        Some(format!("write one of {names} as it is spelt").as_str())
    );
    for other in [
        UNKNOWN,
        WRONG_CASE,
        "resolves to nothing",
        "Did you mean",
        "individual parameters",
        "[derived] columns",
    ] {
        assert!(!d.message.contains(other), "{other:?}: {}", d.message);
    }
}

/// Class h (#3474): a read that two columns of one subject map resolve only by case.
/// Mutations, each reddening this test: drop the check (A1); check the union of the
/// population's keys, not each map (N2 refused); covariates only, no `record_maps`
/// (A1r); `derived_data_names` instead of `derived_reads` (A1s, which an individual
/// parameter `CL` resolves at parse); names unsorted (A1 and A4 text, over 32 fresh maps);
/// the subject named is the first carrying the names, not the population's first (`2`).
#[test]
fn h_ambiguous_read_is_refused_per_subject_map() {
    for _ in 0..32 {
        let pair: &[(&str, f64)] = &[("Wt", 1.0), ("wT", 2.0)];
        ambiguous_refusal("X = WT", &case_population(&[pair], false), "WT", "1", "`Wt` and `wT`");
        ambiguous_refusal("X = WT", &case_population(&[pair], true), "WT", "1", "`Wt` and `wT`");
        let three: &[(&str, f64)] = &[("Wt", 1.0), ("wT", 2.0), ("wt", 3.0)];
        let names = "`Wt`, `wT` and `wt`";
        ambiguous_refusal("X = WT", &case_population(&[three], false), "WT", "1", names);
    }
    // The subject that carries the names: the second of three, only once.
    let one: &[(&str, f64)] = &[("Wt", 1.0)];
    let pop = case_population(&[one, &[("Wt", 1.0), ("wT", 2.0)], one], false);
    ambiguous_refusal("X = WT", &pop, "WT", "2", "`Wt` and `wT`");
    // A1s: the covariate source comes before the individual parameter `CL`.
    let cl: &[(&str, f64)] = &[("Cl", 1.0), ("cL", 2.0)];
    ambiguous_refusal("X = CL", &case_population(&[cl], false), "CL", "1", "`Cl` and `cL`");

    // Negatives: N1 an exact spelling each; N2 one spelling per subject; N3 the read
    // spelt as one key; N5 no read of either.
    let both: &[(&str, f64)] = &[("WT", 70.0), ("wt", 80.0)];
    let pair: &[(&str, f64)] = &[("Wt", 1.0), ("wT", 2.0)];
    let cases: [(&str, Population); 4] = [
        ("X = WT\n  Y = wt", case_population(&[both], false)),
        ("X = WT", case_population(&[&[("Wt", 1.0)], &[("wT", 2.0)]], false)),
        ("X = Wt\n  Y = wT", case_population(&[pair], true)),
        ("X = CL", case_population(&[pair], false)),
    ];
    for (derived, pop) in &cases {
        let diags = check_derived_names(&model(derived), pop);
        assert!(diags.is_empty(), "{derived}: {diags:?}");
    }
}
