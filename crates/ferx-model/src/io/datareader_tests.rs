use super::*;
use crate::types::CovariateKind;
use std::io::Write;
use tempfile::NamedTempFile;

fn write_csv(content: &str) -> NamedTempFile {
    let mut f = NamedTempFile::new().unwrap();
    f.write_all(content.as_bytes()).unwrap();
    f
}

// ── "no happy paths": malformed-input rejection ──────────────────────────
// The reader's validation surface — branches where a bug silently corrupts
// (or crashes on) real NONMEM datasets. All deterministic and fit-free:
// feed malformed CSV, assert the exact error or warning. These error paths
// are otherwise exercised only indirectly, if at all.

#[test]
fn missing_required_columns_are_rejected() {
    // ID / TIME / DV are mandatory; each missing one is a hard error that
    // names the absent column.
    let f = write_csv("TIME,DV,EVID,AMT\n0,.,1,100\n");
    let err = read_nonmem_csv(f.path(), None, None).unwrap_err();
    assert!(err.contains("Missing ID column"), "{err}");

    let f = write_csv("ID,DV,EVID,AMT\n1,.,1,100\n");
    let err = read_nonmem_csv(f.path(), None, None).unwrap_err();
    assert!(err.contains("Missing TIME column"), "{err}");

    let f = write_csv("ID,TIME,EVID,AMT\n1,0,1,100\n");
    let err = read_nonmem_csv(f.path(), None, None).unwrap_err();
    assert!(err.contains("Missing DV column"), "{err}");
}

#[test]
fn dose_rows_without_amt_column_are_rejected() {
    // #753: EVID=1 dose rows but the amount column is named `DOSE`, not `AMT`.
    // Every dose parses to amt=0 → flat objective → fit pinned at init. This is
    // a hard error naming the fix, not a silent bad fit.
    let f = write_csv("ID,TIME,DV,EVID,DOSE\n1,0,.,1,100\n1,1,5.0,0,.\n");
    let err = read_nonmem_csv(f.path(), None, None).unwrap_err();
    assert!(err.contains("E_DOSE_NO_AMT"), "{err}");
}

#[test]
fn dose_free_dataset_without_amt_column_is_ok() {
    // The E_DOSE_NO_AMT guard must be scoped to *dose rows present*: a dataset
    // with only observations (EVID=0) and no AMT column is a legitimate
    // dose-free fit (#262) and must not error.
    let f = write_csv("ID,TIME,DV,EVID\n1,0,1.0,0\n1,1,2.0,0\n");
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(pop.subjects.iter().all(|s| s.doses.is_empty()));
}

#[test]
fn all_zero_amt_doses_warn() {
    // #753: an `AMT` column exists (so E_DOSE_NO_AMT does not fire) but every
    // dose amount is 0 → flat objective. Warn rather than error.
    let f = write_csv("ID,TIME,DV,EVID,AMT\n1,0,.,1,0\n1,1,5.0,0,.\n");
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(pop.warnings.iter().any(|w| w.contains("W_ALL_DOSES_ZERO")), "{:?}", pop.warnings);
}

#[test]
fn nonzero_amt_doses_do_not_warn_all_zero() {
    // Guard against a false-positive W_ALL_DOSES_ZERO on a normal dataset.
    let f = write_csv("ID,TIME,DV,EVID,AMT\n1,0,.,1,100\n1,1,5.0,0,.\n");
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(!pop.warnings.iter().any(|w| w.contains("W_ALL_DOSES_ZERO")), "{:?}", pop.warnings);
}

#[test]
fn ss2_dose_row_is_rejected() {
    // An `SS=2` dose (superimpose steady state without reset) must not load
    // silently as `SS=1` (reset) — reading the dataset fails end-to-end with a
    // message that identifies the row and points at the tracking issue. This
    // is the wiring test for `validate_ss` on the real parse path.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,SS,II\n\
                   1,0,.,1,100,1,0,1,2,24\n\
                   1,1,5.0,0,.,1,0,0,0,0\n";
    let f = write_csv(csv);
    let err = read_nonmem_csv(f.path(), None, None).unwrap_err();
    assert!(err.contains("SS=2") && err.contains("#694"), "{err}");

    // SS=1 on the same layout still loads (the regimen ferx does support).
    let ok = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,SS,II\n\
                  1,0,.,1,100,1,0,1,1,24\n\
                  1,1,5.0,0,.,1,0,0,0,0\n";
    let f = write_csv(ok);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(pop.subjects[0].doses[0].ss);
}

#[test]
fn unknown_iov_column_is_rejected() {
    // A requested IOV column that isn't in the header is a hard error, not a
    // silent "no occasions" — otherwise an IOV model would quietly collapse.
    let f = write_csv("ID,TIME,DV,EVID,AMT\n1,0,.,1,100\n1,1,5.0,0,.\n");
    let err = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap_err();
    assert!(err.contains("iov_column 'OCC'") && err.contains("not found"), "{err}");
}

#[test]
fn declared_covariate_column_missing_is_rejected() {
    // `[covariates]` declares WT but the dataset has no WT column → hard
    // error (a silently-vanished covariate would evaluate to nothing).
    let f = write_csv("ID,TIME,DV,EVID,AMT\n1,0,.,1,100\n1,1,5.0,0,.\n");
    let decls = vec![CovariateDecl {
        levels: None,
        name: "WT".to_string(),
        kind: CovariateKind::Continuous,
    }];
    let err = read_nonmem_csv_with_covariates(f.path(), &decls, &[], None).unwrap_err();
    assert!(err.contains(ERR_COV_MISSING_COLUMNS), "{err}");
    assert!(err.contains("WT"), "missing column should be named: {err}");
}

#[test]
fn a_wholly_missing_covariate_reads_as_nan_not_zero() {
    // The column exists (so `check_covariates` passes) but subject 2 has `.`
    // in every row. Leaving the key absent made it resolve to the covariate
    // map's `0.0` default at every evaluation site, so `(WT/70)^0.75` silently
    // contributed `0` for that subject — and `present(WT)`, which is `!is_nan`,
    // read it as present. `NaN` is what makes both of those correct.
    let f = write_csv(
        "ID,TIME,DV,EVID,AMT,WT\n\
         1,0,.,1,100,70\n\
         1,1,5.0,0,.,70\n\
         2,0,.,1,100,.\n\
         2,1,4.0,0,.,.\n",
    );
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert_eq!(pop.subjects[0].covariates["WT"], 70.0);
    assert!(
        pop.subjects[1].covariates["WT"].is_nan(),
        "a subject with no finite value must not read as 0.0"
    );
    // The whole message, so its spacing is pinned: the format string once kept
    // its continuation lines' indentation, two runs of 14 spaces (#2041).
    let want = "W_COVARIATE_MISSING: covariate WT has no value for 1 of 2 subjects (2), so it \
                is NaN for them. A relation that reads it is then NaN, which makes the \
                objective non-finite, or, through `log`, `sqrt`, `min`, `max` or a \
                comparison, a finite value with no further warning. Impute the column, \
                exclude the subjects, or guard the relation with `present(WT)`.";
    let got: Vec<&String> = pop.warnings.iter().filter(|w| w.contains("covariate WT")).collect();
    assert_eq!(got, [want], "the gap must be reported once: {:?}", pop.warnings);
    assert!(!want.contains("  "), "no run of two spaces: {want:?}");
}

/// Five missing subjects are listed in full; a sixth elides the list with `...`.
#[test]
fn covariate_missing_warning_lists_five_ids_then_elides() {
    let five = covariate_missing_warning("CRCL", &["1", "2", "3", "4", "5"], 10);
    assert!(five.contains("has no value for 5 of 10 subjects (1, 2, 3, 4, 5), so"), "{five}");
    let six = covariate_missing_warning("CRCL", &["1", "2", "3", "4", "5", "6"], 10);
    assert!(six.contains("has no value for 6 of 10 subjects (1, 2, 3, 4, 5, ...), so"), "{six}");
    assert!(!six.contains("5, 6"), "the sixth ID must be elided: {six}");
}

#[test]
fn declared_covariate_non_numeric_value_is_rejected() {
    // A declared covariate must be numerically coded; a text value is a hard
    // error rather than a silent 0.0 that would bias the fit.
    let f = write_csv("ID,TIME,DV,EVID,AMT,WT\n1,0,.,1,100,heavy\n1,1,5.0,0,.,heavy\n");
    let decls = vec![CovariateDecl {
        levels: None,
        name: "WT".to_string(),
        kind: CovariateKind::Continuous,
    }];
    let err = read_nonmem_csv_with_covariates(f.path(), &decls, &[], None).unwrap_err();
    assert!(err.contains(ERR_COV_NON_NUMERIC), "{err}");
    assert!(err.contains("WT"), "offending covariate should be named: {err}");
}

#[test]
fn unparseable_iov_occasion_values_warn_not_fail() {
    // A non-numeric occasion value doesn't abort the read: the row is
    // assigned occ=0 and surfaced as a W_IOV_OCC_MISSING population warning
    // so the user can clean the data (a hard error here would be too brittle).
    let f = write_csv("ID,TIME,DV,EVID,AMT,OCC\n1,0,.,1,100,x\n1,1,5.0,0,.,x\n");
    let pop = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap();
    assert!(
        pop.warnings.iter().any(|w| w.contains("W_IOV_OCC_MISSING")),
        "expected an IOV-occasion warning, got {:?}",
        pop.warnings
    );
}

#[test]
fn test_obs_cmt_dot_defaults_to_compartment_one() {
    // Regression: a "." (missing) CMT on an observation row must default to
    // compartment 1, not 0. The observation arm once read the cell with a bare
    // `parse::<usize>()` falling back to 0 — an invalid compartment — so it must
    // guard "." / blank exactly like the dose arm does; both now share
    // `resolve_row_cmt`.
    let csv = "ID,TIME,DV,EVID,AMT,CMT\n\
                   1,0,.,1,100,1\n\
                   1,1,5.0,0,.,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.obs_cmts, vec![1], "obs CMT='.' must default to compartment 1, not 0");
}

#[test]
fn test_occ_absent_gives_empty_occasions() {
    let csv = "ID,TIME,DV,EVID,AMT\n1,0,.,1,100\n1,1,5.0,0,.\n1,2,3.0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(pop.subjects[0].occasions.is_empty());
    assert!(pop.subjects[0].dose_occasions.is_empty());
}

// ── #262: EVID-absent dose inference + dose-coverage warnings ─────────────

#[test]
fn no_evid_column_infers_dose_from_amt() {
    // No EVID column: NONMEM infers a dose from a nonzero AMT. Dose rows here
    // carry AMT>0 with MDV=1 (the #154 shape), which without inference are
    // neither dose (needs EVID 1/4) nor obs (needs EVID 0 & MDV 0) — silently
    // dropped. With inference they administer and the fit is non-degenerate.
    let csv = "ID,TIME,DV,MDV,AMT\n\
                   1,0,.,1,100\n\
                   1,1,9.5,0,.\n\
                   1,2,7.3,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.doses.len(), 1, "AMT>0 row should be inferred as a dose");
    assert_eq!(subj.doses[0].amt, 100.0);
    assert_eq!(subj.observations, vec![9.5, 7.3]);
    // The dataset "just works" — no dose-coverage warnings.
    assert!(
        !pop.warnings.iter().any(|w| w.contains("W_AMT_NOT_DOSED") || w.contains("W_NO_DOSES")),
        "inferred-dose dataset must not warn, got {:?}",
        pop.warnings
    );
}

#[test]
fn no_evid_column_infers_multiple_doses_across_subjects() {
    // Two subjects, each with an AMT-coded dose and observations; no EVID.
    let csv = "ID,TIME,DV,MDV,AMT\n\
                   1,0,.,1,10000\n\
                   1,1,4.2,0,.\n\
                   2,0,.,1,5000\n\
                   2,1,2.1,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert_eq!(pop.subjects.len(), 2);
    assert_eq!(pop.subjects[0].doses.len(), 1);
    assert_eq!(pop.subjects[0].doses[0].amt, 10000.0);
    assert_eq!(pop.subjects[1].doses[0].amt, 5000.0);
}

#[test]
fn no_evid_zero_amt_all_observations_warns_no_doses() {
    // No EVID column and no nonzero AMT anywhere: nothing to infer, so the
    // population parses zero doses. With scored observations present this is
    // almost always a data error — surface the generic W_NO_DOSES backstop.
    let csv = "ID,TIME,DV,MDV,AMT\n\
                   1,0,1.0,0,.\n\
                   1,1,5.0,0,0\n\
                   1,2,3.0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(pop.subjects[0].doses.is_empty());
    assert_eq!(pop.subjects[0].observations.len(), 3);
    assert!(
        pop.warnings.iter().any(|w| w.contains("W_NO_DOSES")),
        "zero-dose population with observations should warn, got {:?}",
        pop.warnings
    );
    // Generic only — no AMT was ignored, so the specific warning stays silent.
    assert!(!pop.warnings.iter().any(|w| w.contains("W_AMT_NOT_DOSED")));
}

#[test]
fn evid_present_amt_on_nondose_row_warns_amt_not_dosed() {
    // EVID column present (so no inference), but a dose row is mistyped
    // EVID=0 with AMT=5000 and MDV=1 — dropped entirely (not dose, not obs).
    // Its AMT is silently ignored; W_AMT_NOT_DOSED must catch it. The real
    // EVID=1 dose still administers.
    let csv = "ID,TIME,DV,EVID,AMT,MDV\n\
                   1,0,.,1,100,1\n\
                   1,0,.,0,5000,1\n\
                   1,1,5.0,0,.,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.doses.len(), 1, "the mistyped AMT=5000 row is not a dose");
    assert_eq!(subj.doses[0].amt, 100.0);
    assert!(
        pop.warnings.iter().any(|w| w.contains("W_AMT_NOT_DOSED")),
        "ignored-AMT row should warn, got {:?}",
        pop.warnings
    );
    // Specific wins — the generic backstop must not also fire.
    assert!(!pop.warnings.iter().any(|w| w.contains("W_NO_DOSES")));
}

#[test]
fn wellformed_evid_dataset_emits_no_dose_warnings() {
    // Regression: a normal EVID dataset (dose EVID=1, obs EVID=0) is wholly
    // unaffected — neither dose-coverage warning fires.
    let csv = "ID,TIME,DV,EVID,AMT\n\
                   1,0,.,1,100\n\
                   1,1,9.5,0,.\n\
                   1,2,7.3,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert_eq!(pop.subjects[0].doses.len(), 1);
    assert!(
        !pop.warnings.iter().any(|w| w.contains("W_AMT_NOT_DOSED") || w.contains("W_NO_DOSES")),
        "well-formed EVID data must not warn, got {:?}",
        pop.warnings
    );
}

#[test]
fn no_evid_inference_mirrored_in_covariate_table() {
    // The covariate table's per-row EVID must agree with how parse_subject
    // classified the row, including AMT-based inference when EVID is absent.
    let csv = "ID,TIME,DV,AMT,MDV,WT\n\
                   1,0,.,100,1,70\n\
                   1,1,5.0,.,0,70\n";
    let f = write_csv(csv);
    let decls = vec![CovariateDecl {
        levels: None,
        name: "WT".to_string(),
        kind: CovariateKind::Continuous,
    }];
    let (pop, table) = read_nonmem_csv_with_covariates(f.path(), &decls, &[], None).unwrap();
    assert_eq!(pop.subjects[0].doses.len(), 1, "dose inferred on table path too");
    assert_eq!(table.rows[0].evid, 1, "AMT>0 row's table EVID should be 1");
    assert_eq!(table.rows[1].evid, 0, "obs row's table EVID should be 0");
}

#[test]
fn amt_not_dosed_counted_after_data_selection_filter() {
    // The AMT-ignored count is taken post-filter: a mistyped AMT row that the
    // data-selection filter removes must NOT trip W_AMT_NOT_DOSED, while the
    // same dataset read unfiltered does trip it. Locks the post-filter
    // placement so deliberately excluded dose rows don't cause false alarms.
    let csv = "ID,TIME,DV,EVID,AMT,MDV,STUDY\n\
                   1,0,.,1,100,1,1\n\
                   1,0,.,0,5000,1,2\n\
                   1,1,5.0,0,.,0,1\n";
    let f = write_csv(csv);

    // Unfiltered: the EVID=0/AMT=5000 row is dropped and its AMT flagged.
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(
        pop.warnings.iter().any(|w| w.contains("W_AMT_NOT_DOSED")),
        "unfiltered read should flag the ignored AMT, got {:?}",
        pop.warnings
    );

    // Filtered to exclude that row (STUDY==2): nothing is silently dropped,
    // so no warning.
    let filter = SelectionFilter::from_opts(&["STUDY == 2".to_string()], &[], &[]).unwrap();
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &filter).unwrap();
    assert!(
        !pop.warnings.iter().any(|w| w.contains("W_AMT_NOT_DOSED")),
        "a filter-excluded AMT row must not warn, got {:?}",
        pop.warnings
    );
    assert_eq!(pop.subjects[0].doses.len(), 1);
}

#[test]
fn scored_obs_carrying_amt_does_not_warn_amt_not_dosed() {
    // A *scored* observation (EVID=0, MDV=0) that carries a nonzero AMT —
    // e.g. a pipeline that forward-fills / LOCFs the AMT column across all
    // rows — must NOT trip W_AMT_NOT_DOSED: it is a real observation, not a
    // dropped dose (a NONMEM dose row is MDV=1). The EVID=1 dose administers
    // and both observations are recorded.
    let csv = "ID,TIME,DV,EVID,AMT,MDV\n\
                   1,0,.,1,100,1\n\
                   1,1,5.0,0,100,0\n\
                   1,2,3.0,0,100,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.doses.len(), 1);
    assert_eq!(subj.observations, vec![5.0, 3.0]);
    assert!(
        !pop.warnings.iter().any(|w| w.contains("W_AMT_NOT_DOSED")),
        "a scored obs carrying a forward-filled AMT must not warn, got {:?}",
        pop.warnings
    );
}

#[test]
fn nonfinite_amt_is_not_inferred_as_a_dose() {
    // Robustness: a stray non-finite AMT ('inf'/'nan') must not become an
    // infinite/NaN-amount dose. parse_f64 accepts 'inf' (Rust FromStr), so
    // without the is_dosing_amt finiteness guard `amt != 0.0` would be true
    // and the row would infer a bogus dose. With no EVID column it is
    // instead rejected, leaving zero doses.
    let csv = "ID,TIME,DV,MDV,AMT\n\
                   1,0,.,1,inf\n\
                   1,1,5.0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(
        pop.subjects[0].doses.is_empty(),
        "a non-finite AMT must not be inferred as a dose, got {:?}",
        pop.subjects[0].doses
    );
    // The non-finite AMT is also not counted as an ignored dose-like AMT.
    assert!(!pop.warnings.iter().any(|w| w.contains("W_AMT_NOT_DOSED")));
}

// ── NONMEM coded RATE values (#324) ──────────────────────────────────────
// `RATE` is overloaded: 0 = bolus, >0 = infusion rate, -1 = modeled rate
// (R{n} in $PK), -2 = modeled duration (D{n} in $PK). `-1`/`-2` are accepted
// as `ModeledRate`/`ModeledDuration` (the R{cmt}/D{cmt} existence + engine
// check happens later at the model+data join); other negatives and malformed
// values are still rejected loudly. `validate_dose_rate` is the unit under test.

#[test]
fn validate_dose_rate_classifies_coded_and_malformed_values() {
    // -2 → modeled duration, -1 → modeled rate: both accepted here; the
    // R{cmt}/D{cmt} existence + engine check happens later at the model+data
    // join, where the model is known.
    assert_eq!(validate_dose_rate(-2.0, "7", 0.0).unwrap(), RateMode::ModeledDuration);
    assert_eq!(validate_dose_rate(-1.0, "7", 0.0).unwrap(), RateMode::ModeledRate);

    // Other negatives are not recognised NONMEM codes; the message echoes
    // the offending value so the bad row is identifiable. `-1.5`/`-2.5` are
    // the regression guard for the integer-match: a non-integer must NOT be
    // rounded into the -1/-2 codes (it is rejected, not silently accepted as
    // modeled duration).
    for r in [-0.5, -1.5, -2.5, -3.0, -100.0] {
        let e = validate_dose_rate(r, "1", 0.0).unwrap_err();
        assert!(e.contains(&format!("RATE={r}")) && e.contains("negative value"), "r={r}: {e}");
    }

    // Non-finite RATE on a dose row is malformed.
    for r in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let e = validate_dose_rate(r, "1", 0.0).unwrap_err();
        assert!(e.contains("not finite"), "r={r}: {e}");
    }

    // Ordinary data-driven rates classify as Fixed.
    assert_eq!(validate_dose_rate(0.0, "1", 0.0).unwrap(), RateMode::Fixed);
    assert_eq!(validate_dose_rate(50.0, "1", 0.0).unwrap(), RateMode::Fixed);
}

// ── NONMEM SS codes: only 0/1 supported ──────────────────────────────────
// The engine stores steady state as a single `DoseEvent.ss: bool`. `SS=1`
// (reset then equilibrate) and `SS=2` (superimpose without reset) are
// *different* regimens, but both used to collapse to `ss = true` (`SS >= 0.5`)
// and run with SS=1 semantics — so an SS=2 record silently produced a wrong
// (reset) profile. `validate_ss` is the unit under test: 0/1 pass, everything
// else (SS=2, other codes, non-integers, non-finite) is rejected loudly.
#[test]
fn validate_ss_accepts_0_and_1_rejects_others() {
    // The only supported codes: 0 = not steady state, 1 = reset then dose to
    // steady state.
    assert!(!validate_ss(0.0, "1", 0.0).unwrap());
    assert!(validate_ss(1.0, "1", 0.0).unwrap());

    // SS=2 (superimpose without reset) is not supported — rejected loudly,
    // not silently collapsed to SS=1. The message names the value, the row,
    // and the tracking issue so the offending record is identifiable.
    let e = validate_ss(2.0, "7", 12.0).unwrap_err();
    assert!(e.contains("SS=2") && e.contains("#694") && e.contains("subject 7"), "{e}");

    // Other codes and non-integers are not rounded into 0/1 — a stray SS is
    // malformed, not a silent steady-state regimen.
    for s in [3.0, -1.0, 0.5, 1.5] {
        let e = validate_ss(s, "1", 0.0).unwrap_err();
        assert!(e.contains(&format!("SS={s}")), "s={s}: {e}");
    }

    // Non-finite SS on a dose row is malformed (old code: `inf >= 0.5` was a
    // silent steady-state dose).
    for s in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let e = validate_ss(s, "1", 0.0).unwrap_err();
        assert!(e.contains("not finite"), "s={s}: {e}");
    }
}

#[test]
fn coded_rate_minus_one_on_dose_row_loads_as_modeled_rate() {
    // A RATE=-1 dose loads as a modeled-rate dose (the R{cmt} existence +
    // engine check happens later at the model+data join, where the model is
    // known). It must NOT be silently treated as a bolus — `is_infusion()`
    // reports true from the mode even before `resolve_rate` fills the rate.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n\
                   1,0,.,1,100,1,-1,1\n\
                   1,1,5.0,0,.,.,.,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let dose = &pop.subjects[0].doses[0];
    assert_eq!(dose.rate_mode, RateMode::ModeledRate);
    assert_eq!(dose.amt, 100.0);
    assert_eq!(dose.cmt_raw(), 1);
    assert!(dose.is_infusion() && !dose.is_fixed(), "modeled, not a bolus");
}

#[test]
fn addl_expansion_preserves_coded_rate_mode() {
    // Regression (ADDL + coded RATE): every ADDL-expanded dose of a coded
    // `RATE=-2` (modeled-duration) row must stay modeled, not collapse to a
    // `Fixed` bolus. The additional doses used to be built via
    // `DoseEvent::new` with the raw `-2` sentinel → `rate_mode = Fixed`,
    // `duration = 0` (since `rate <= 0`), so `is_infusion()` was false and
    // each additional dose silently became an instantaneous bolus (and
    // `check_modeled_dose_rates` skips `Fixed` doses, so the missing
    // `D{cmt}` slot was never caught). One modeled infusion followed by N
    // boluses is a silently-wrong regimen on fit/predict/simulate.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,II,ADDL\n\
                   1,0,.,1,100,1,-2,1,24,2\n\
                   1,1,5.0,0,.,.,.,0,.,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let doses = &pop.subjects[0].doses;
    assert_eq!(doses.len(), 3, "primary + 2 ADDL doses");
    for (k, d) in doses.iter().enumerate() {
        assert_eq!(
            d.rate_mode,
            RateMode::ModeledDuration,
            "dose {k} must stay modeled-duration, not Fixed"
        );
        assert!(d.is_infusion() && !d.is_fixed(), "dose {k} modeled, not a bolus");
        assert_eq!(d.amt, 100.0);
        assert_eq!(d.cmt_raw(), 1);
    }
    // Additional doses land at time + k*II.
    assert_eq!(doses[1].time, 24.0);
    assert_eq!(doses[2].time, 48.0);
}

#[test]
fn addl_expansion_preserves_modeled_rate() {
    // Mirror of `addl_expansion_preserves_coded_rate_mode` for the OTHER
    // coded mode, `RATE=-1` (modeled rate → `R{cmt}`). Both modes share the
    // single `DoseEvent::modeled(...)` ADDL arm, so this locks in that the
    // `ModeledRate` branch (which `modeled()` tags `InfusionDef::RateDefined`,
    // vs `DurationDefined` for `RATE=-2`) is preserved across ADDL expansion,
    // not just `ModeledDuration`. Without the fix these collapsed to `Fixed`
    // boluses via `DoseEvent::new` with the raw `-1` sentinel.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,II,ADDL\n\
                   1,0,.,1,100,1,-1,1,24,2\n\
                   1,1,5.0,0,.,.,.,0,.,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let doses = &pop.subjects[0].doses;
    assert_eq!(doses.len(), 3, "primary + 2 ADDL doses");
    for (k, d) in doses.iter().enumerate() {
        assert_eq!(
            d.rate_mode,
            RateMode::ModeledRate,
            "dose {k} must stay modeled-rate, not Fixed"
        );
        assert!(d.is_infusion() && !d.is_fixed(), "dose {k} modeled, not a bolus");
        assert_eq!(d.amt, 100.0);
        assert_eq!(d.cmt_raw(), 1);
    }
    assert_eq!(doses[1].time, 24.0);
    assert_eq!(doses[2].time, 48.0);
}

#[test]
fn positive_and_zero_rate_doses_still_parse() {
    // Don't break normal infusions/boluses: RATE=50 → duration = amt/rate,
    // RATE=0 → bolus (duration 0).
    let csv = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n\
                   1,0,.,1,500,1,50,1\n\
                   2,0,.,1,500,1,0,1\n\
                   1,1,5.0,0,.,.,.,0\n\
                   2,1,5.0,0,.,.,.,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let inf = &pop.subjects[0].doses[0];
    assert!(inf.is_infusion() && (inf.duration - 10.0).abs() < 1e-12);
    let bolus = &pop.subjects[1].doses[0];
    assert!(!bolus.is_infusion() && bolus.duration == 0.0);
}

#[test]
fn coded_rate_on_observation_row_is_ignored() {
    // NONMEM only interprets RATE on dose records. A coded RATE on an EVID=0
    // observation row must not error (it is never administered).
    let csv = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n\
                   1,0,.,1,100,1,0,1\n\
                   1,1,5.0,0,.,.,-1,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert_eq!(pop.subjects[0].doses.len(), 1);
}

#[test]
fn coded_rate_on_filtered_out_dose_row_does_not_error() {
    // The RATE check runs in the dose arm, after the data-selection filter
    // (`continue` on an excluded row). A coded RATE on a row the user IGNOREs
    // must not error — only administered doses are validated.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,FLAG\n\
                   1,0,.,1,100,1,0,1,1\n\
                   1,0.5,.,1,100,1,-2,1,9\n\
                   1,1,5.0,0,.,.,.,0,1\n";
    let f = write_csv(csv);
    let filter = SelectionFilter::from_opts(&["FLAG == 9".to_string()], &[], &[]).unwrap();
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &filter).unwrap();
    // The coded-RATE dose row was filtered out; the normal dose survives.
    assert_eq!(pop.subjects[0].doses.len(), 1);
    assert!(!pop.subjects[0].doses[0].is_infusion());
}

#[test]
fn filter_referencing_absent_column_warns() {
    // A filter on a column the data does not have (typo / bare-shorthand on a
    // missing column) can never match. It must surface a W_FILTER_COLUMN_ABSENT
    // warning rather than silently fitting unfiltered data.
    let csv = "ID,TIME,DV,EVID,AMT,FLAG\n\
                   1,0,.,1,100,1\n\
                   1,1,5.0,0,.,1\n";
    let f = write_csv(csv);
    // `COMENT` (typo of a non-existent column) — no such column in the data.
    let filter = SelectionFilter::from_opts(&["COMENT == X".to_string()], &[], &[]).unwrap();
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &filter).unwrap();
    assert!(
        pop.warnings.iter().any(|w| w.contains("W_FILTER_COLUMN_ABSENT") && w.contains("COMENT")),
        "absent filter column must warn, got {:?}",
        pop.warnings
    );
    // An `ignore`-only typo says nothing about `accept`, which excludes nothing here (#1492).
    assert!(!pop.warnings.iter().any(|w| w.contains("`accept`")), "{:?}", pop.warnings);
    // No rows excluded (the clause never fires): both records survive.
    assert_eq!(pop.subjects[0].observations, vec![5.0]);
}

/// #1492: what a condition on an absent column costs depends on its key, and the warning says
/// which: an `ignore` excludes nothing, an `accept` every record. It used to say "no rows are
/// excluded" for both, over a read that had excluded all of them. Mutation: swap the two
/// sentences -> both asserts on the text fail.
#[test]
fn an_absent_column_warning_says_what_each_key_excludes() {
    let f = write_csv("ID,TIME,DV,EVID,AMT\n1,0,.,1,100\n1,1,5.0,0,.\n");
    let filter = SelectionFilter::from_opts(
        &["COMENT == X".into(), "BETA == 1".into()],
        &["STUDY == 7".into()],
        &[],
    )
    .unwrap();
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &filter).unwrap();
    assert!(pop.subjects.is_empty(), "the accept clause excludes every record");
    let w = pop.warnings.iter().find(|w| w.contains("W_FILTER_COLUMN_ABSENT")).expect("warns");
    // The column list keeps its place after the colon, in first-appearance order (`BETA`
    // after `COMENT`, not sorted), each spelt as written (#3493).
    assert!(w.contains("not found in the data: COMENT, BETA, STUDY. The `ignore`"), "{w}");
    assert!(
        w.contains("`ignore` conditions on COMENT, BETA never match, so they exclude nothing"),
        "{w}"
    );
    assert!(
        w.contains("`accept` conditions on STUDY never match, so they exclude every record"),
        "{w}"
    );
}

/// #1492: a column absent under both keys is listed once and named in both sentences.
/// Mutation: drop the de-dup when merging the two keys' lists -> `study, study`.
#[test]
fn an_absent_column_under_both_keys_is_listed_once() {
    let f = write_csv("ID,TIME,DV,EVID,AMT\n1,0,.,1,100\n1,1,5.0,0,.\n");
    let filter =
        SelectionFilter::from_opts(&["STUDY == 1".into()], &["STUDY == 7".into()], &[]).unwrap();
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &filter).unwrap();
    let w = pop.warnings.iter().find(|w| w.contains("W_FILTER_COLUMN_ABSENT")).expect("warns");
    assert!(w.contains("not found in the data: STUDY. The `ignore`"), "{w}");
    assert!(w.contains("`ignore` conditions on STUDY never match"), "{w}");
    assert!(w.contains("`accept` conditions on STUDY never match"), "{w}");
}

#[test]
fn filter_on_present_column_does_not_warn_absent() {
    // Control: a filter naming a real column must NOT emit the absent warning.
    let csv = "ID,TIME,DV,EVID,AMT,FLAG\n\
                   1,0,.,1,100,1\n\
                   1,1,5.0,0,.,9\n";
    let f = write_csv(csv);
    let filter = SelectionFilter::from_opts(&["FLAG == 9".to_string()], &[], &[]).unwrap();
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &filter).unwrap();
    assert!(
        !pop.warnings.iter().any(|w| w.contains("W_FILTER_COLUMN_ABSENT")),
        "a present filter column must not warn, got {:?}",
        pop.warnings
    );
}

#[test]
fn test_evid3_reset_recorded_not_dose_or_obs() {
    // EVID=3 is a pure system reset: it must land in `reset_times` and
    // must NOT be parsed as a dose or an observation.
    let csv = "ID,TIME,DV,EVID,AMT\n\
                   1,0,.,1,100\n\
                   1,1,5.0,0,.\n\
                   1,5,.,3,.\n\
                   1,6,2.0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    // Also the no-shift guard for a *forward* reset (TIME=5 advances past
    // the prior obs at TIME=1): the occasion-segmentation shift must only
    // fire on a restarting clock, so reset_times and obs_times keep their
    // raw values here (a spurious shift would push the reset past 5 and
    // move the t=6 obs).
    assert_eq!(subj.reset_times, vec![5.0]);
    assert!(subj.has_resets());
    // One dose (t=0), two observations (t=1, t=6) — the reset row is neither.
    assert_eq!(subj.doses.len(), 1);
    assert_eq!(subj.doses[0].time, 0.0);
    assert_eq!(subj.obs_times, vec![1.0, 6.0]);
}

#[test]
fn test_filter_on_undeclared_covariate_via_declared_path() {
    // Regression: a `[data_selection]` condition on a covariate that the
    // `[covariates]` block did NOT declare must still fire on the declared
    // read path. Here only WT is declared; `ignore = STUDY == 2` references
    // the undeclared STUDY column. `referenced_covariate_columns()` must
    // pull STUDY into the read union so it lands in each subject's covariate
    // map — otherwise the condition would silently never match.
    // STUDY is a covariate independent of ID: subjects 1 & 2 are in STUDY 1,
    // subjects 3 & 4 in STUDY 2. Filtering on STUDY (not ID) must drop a whole
    // study (3 and 4) while keeping the other (1 and 2). The not-1:1 mapping
    // ensures the test exercises covariate filtering, not ID matching.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,WT,STUDY\n\
                   1,0,.,1,100,1,70,1\n\
                   1,1,5.0,0,.,1,70,1\n\
                   2,0,.,1,100,1,72,1\n\
                   2,1,4.5,0,.,1,72,1\n\
                   3,0,.,1,100,1,80,2\n\
                   3,1,4.0,0,.,1,80,2\n\
                   4,0,.,1,100,1,85,2\n\
                   4,1,3.5,0,.,1,85,2\n";
    let f = write_csv(csv);
    let decls = vec![CovariateDecl {
        levels: None,
        name: "WT".to_string(),
        kind: CovariateKind::Continuous,
    }];
    let filter = SelectionFilter::from_opts(&["STUDY == 2".to_string()], &[], &[]).unwrap();
    let (pop, _table) =
        read_nonmem_csv_with_covariates_filtered(f.path(), &decls, &[], None, &filter).unwrap();
    // Both STUDY==2 subjects (3 and 4) are excluded; STUDY==1 subjects remain.
    let ids: Vec<&str> = pop.subjects.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, vec!["1", "2"], "only STUDY==1 subjects should remain");
    let excl = pop.exclusions.as_ref().expect("exclusions present");
    assert_eq!(excl.excluded_subject_ids, vec!["3".to_string(), "4".to_string()]);
    assert!(excl.fired_ignore.iter().any(|s| s.contains("STUDY == 2")));
}

/// `ignore = ID > 1200` (NONMEM `IGNORE=(ID.GT.1200)`, #3641) drops the subjects
/// above 1200, compared as numbers (`999` < `1200` though it sorts after it as
/// text), and the summary lists them as excluded subjects. Mutation: comparing the
/// ID as a string drops `999` and keeps `10000`.
#[test]
fn an_ordered_id_filter_compares_ids_as_numbers() {
    let mut csv = String::from("ID,TIME,DV,EVID,AMT\n");
    for id in ["5", "999", "1200", "1201", "10000"] {
        csv += &format!("{id},0,.,1,100\n{id},1,5.0,0,.\n");
    }
    let f = write_csv(&csv);
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &ignoring("ID > 1200")).unwrap();
    let ids: Vec<&str> = pop.subjects.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["5", "999", "1200"]);
    let excl = pop.exclusions.as_ref().expect("exclusions present");
    assert_eq!(excl.excluded_subject_ids, ["1201", "10000"]);
    assert_eq!(excl.fired_ignore, ["ignore: ID > 1200"]);
    let accept = SelectionFilter::from_opts(&[], &["ID <= 999".to_string()], &[]).unwrap();
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &accept).unwrap();
    let ids: Vec<&str> = pop.subjects.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["5", "999"]);
}

/// An ordered ID comparison on data with a non-numeric ID is refused before any
/// subject is built, under either key, naming the key, the clause and the first
/// non-numeric ID; an equality on the same data reads it. Mutation: deleting the
/// `check_numeric_ids` call reads the data and silently keeps `A7`.
#[test]
fn an_ordered_id_filter_refuses_a_non_numeric_id() {
    let f = write_csv(
        "ID,TIME,DV,EVID,AMT\n\
         1,0,.,1,100\n1,1,5.0,0,.\n\
         A7,0,.,1,100\nA7,1,5.0,0,.\n\
         B8,0,.,1,100\nB8,1,5.0,0,.\n",
    );
    let err = read_nonmem_csv_filtered(f.path(), None, None, &ignoring("ID > 0")).unwrap_err();
    assert_eq!(
        err,
        "E_FILTER_ID_NOT_NUMERIC: [data_selection] ignore condition \"ID > 0\" compares ID as \
         a number, but ID 'A7' in the data is not a number. Ordered comparisons (<, <=, >, >=) \
         on ID need every ID to be numeric; use == / != or ignore_subjects."
    );
    let accept = SelectionFilter::from_opts(&[], &["ID < 5".to_string()], &[]).unwrap();
    let err = read_nonmem_csv_filtered(f.path(), None, None, &accept).unwrap_err();
    assert!(err.contains("accept condition \"ID < 5\""), "{err}");
    assert!(!err.contains("ignore condition"), "{err}");
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &ignoring("ID == A7")).unwrap();
    assert_eq!(pop.subjects.len(), 2);
}

/// Reads `csv` under `[data_selection] ignore = FLAG == 1` with the given endpoint routing.
fn read_ignoring_flag(csv: &str, routing: &ObsRouting) -> Population {
    let f = write_csv(csv);
    let filter = SelectionFilter::from_opts(&["FLAG == 1".to_string()], &[], &[]).unwrap();
    read_nonmem_csv_routed(f.path(), None, None, &[], None, Some(&filter), routing, &[]).unwrap().0
}

#[test]
fn a_filter_that_excludes_one_endpoint_record_keeps_the_subject() {
    // #3148: a subject made only of endpoint records (binary and count here; TTE below) has no
    // Gaussian observations and no doses, so "both empty" read as "the filter emptied it" and
    // one excluded record dropped the subject with its survivors. Subject 1 loses one record
    // of four, subject 2 loses all four (the control: it is still dropped), subjects 3 and 4
    // are untouched.
    for routing in [
        ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() },
        ObsRouting { count: [3].into_iter().collect(), ..Default::default() },
    ] {
        let mut csv = String::from("ID,TIME,DV,EVID,MDV,AMT,CMT,FLAG\n");
        for (id, flags) in [(1, [0, 1, 0, 0]), (2, [1, 1, 1, 1]), (3, [0; 4]), (4, [0; 4])] {
            for (t, flag) in flags.iter().enumerate() {
                csv += &format!("{id},{t},{},0,0,.,3,{flag}\n", t % 2);
            }
        }
        let pop = read_ignoring_flag(&csv, &routing);
        let ids: Vec<&str> = pop.subjects.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["1", "3", "4"], "subject 1 keeps its three records");
        let n: Vec<usize> = pop.subjects.iter().map(|s| s.obs_records.len()).collect();
        assert_eq!(n, [3, 4, 4]);
        let excl = pop.exclusions.as_ref().expect("exclusions present");
        assert_eq!(excl.excluded_subject_ids, ["2"], "only the subject with no record left");
        assert_eq!(excl.n_obs_excluded, 5);
    }
}

#[cfg(feature = "survival")]
#[test]
fn a_filter_that_excludes_one_event_row_keeps_the_subject() {
    // The TTE twin of the test above (#3148): the event row at t = 2 is excluded and the
    // censoring row at t = 4 survives, so subject 1 stays with one record.
    let routing = ObsRouting { tte: [2].into_iter().collect(), ..Default::default() };
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT,FLAG\n\
               1,2,1,0,0,.,2,1\n1,4,0,0,0,.,2,0\n\
               2,3,1,0,0,.,2,0\n";
    let pop = read_ignoring_flag(csv, &routing);
    let n: Vec<usize> = pop.subjects.iter().map(|s| s.obs_records.len()).collect();
    assert_eq!(n, [1, 1]);
    assert!(pop.exclusions.as_ref().unwrap().excluded_subject_ids.is_empty());
}

#[test]
fn a_subject_with_endpoint_rows_left_is_warned_about_what_the_filter_took() {
    // #3148, the joint case. Subject 1: the dose and the binary rows survive, every PK
    // concentration is flagged. It is kept and, since it still scores its binary rows, is not
    // warned that it "contributes nothing to the likelihood". Subject 2: the dose and the
    // concentration are flagged and only the binary row survives; it is kept and warned that
    // its predictions are undefined, which only a `has_obs` that counts endpoint records says.
    let routing = ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() };
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT,FLAG\n\
               1,0,.,1,1,100,1,0\n\
               1,1,5.0,0,0,.,1,1\n\
               1,2,4.0,0,0,.,1,1\n\
               1,1,1,0,0,.,3,0\n\
               1,2,0,0,0,.,3,0\n\
               2,0,.,1,1,100,1,1\n\
               2,1,5.0,0,0,.,1,1\n\
               2,1,1,0,0,.,3,0\n";
    let pop = read_ignoring_flag(csv, &routing);
    assert_eq!(pop.subjects.len(), 2);
    let s = &pop.subjects[0];
    assert_eq!((s.doses.len(), s.observations.len(), s.obs_records.len()), (1, 0, 2));
    assert!(pop.exclusions.as_ref().unwrap().excluded_subject_ids.is_empty());
    let warned = |frag: &str| pop.warnings.iter().filter(|w| w.contains(frag)).count();
    assert_eq!(warned("contributes nothing"), 0, "{:?}", pop.warnings);
    assert_eq!(warned("subject 2: all dose records were excluded"), 1, "{:?}", pop.warnings);
}

#[test]
fn a_subject_left_with_one_markov_record_is_warned_it_contributes_nothing() {
    // #3207: the dose survives, every concentration is flagged, and `n` discrete-state rows
    // on CMT 3 survive. A Markov chain scores transitions, so one record scores nothing and
    // is warned; two score one transition and are not. The same single record on a binary
    // endpoint (CMT 3 not Markov) scores, so it is not warned either.
    let warned = |n: usize, markov: bool| {
        let routing = ObsRouting {
            discrete: [3].into_iter().collect(),
            markov: if markov { [3].into_iter().collect() } else { HashSet::new() },
            ..Default::default()
        };
        let states: String = (0..n).map(|k| format!("1,{},{},0,0,.,3,0\n", k + 1, k % 2)).collect();
        let csv = format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,FLAG\n1,0,.,1,1,100,1,0\n1,1,5.0,0,0,.,1,1\n{states}"
        );
        let pop = read_ignoring_flag(&csv, &routing);
        let s = &pop.subjects[0];
        assert_eq!((s.doses.len(), s.observations.len(), s.obs_records.len()), (1, 0, n));
        pop.warnings.iter().filter(|w| w.contains("subject 1: all observation records")).count()
    };
    assert_eq!(warned(1, true), 1, "one Markov record scores nothing");
    assert_eq!(warned(2, true), 0, "two Markov records score a transition");
    assert_eq!(warned(1, false), 0, "one binary record scores");
}

#[test]
fn test_no_filter_keeps_subject_with_only_other_events() {
    // Regression: without a [data_selection] filter, a subject made up solely
    // of EVID=2 (other-event) rows has empty doses+observations but must
    // still be retained — matching the pre-feature reader, which pushed every
    // subject unconditionally. The empty-subject skip must be gated on the
    // filter actually having excluded records.
    let csv = "ID,TIME,DV,EVID,AMT,CMT\n\
                   1,0,.,1,100,1\n\
                   1,1,5.0,0,.,1\n\
                   2,0,.,2,.,1\n\
                   2,1,.,2,.,1\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let ids: Vec<&str> = pop.subjects.iter().map(|s| s.id.as_str()).collect();
    assert!(
        ids.contains(&"2"),
        "subject with only EVID=2 rows must be retained when no filter is active; got {ids:?}"
    );
    assert!(pop.exclusions.is_none(), "no filter → no exclusion summary");
}

#[test]
fn test_evid4_reset_plus_dose_recorded_as_both() {
    // EVID=4 is reset + dose: it records both a reset time and a dose.
    let csv = "ID,TIME,DV,EVID,AMT\n\
                   1,0,.,1,100\n\
                   1,1,5.0,0,.\n\
                   1,10,.,4,200\n\
                   1,11,3.0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.reset_times, vec![10.0]);
    // Two doses: the t=0 dose and the EVID=4 dose at t=10.
    assert_eq!(subj.doses.len(), 2);
    assert!(subj.doses.iter().any(|d| d.time == 10.0 && d.amt == 200.0));
    assert_eq!(subj.obs_times, vec![1.0, 11.0]);
}

/// #2104: only an `EVID=4` row's dose is flagged `evid4`, so the degenerate-CL/V
/// warning can count that row once while still counting an `EVID=3` row co-timed with an
/// `EVID=1` dose as two records — the two layouts build the same reset and dose times.
///
/// Mutation (run): set `evid4 = true` on every dose → the `EVID=1` doses' flags die;
/// drop the assignment → the `EVID=4` dose's flag dies.
#[test]
fn only_an_evid4_rows_dose_is_flagged_evid4() {
    let csv = "ID,TIME,DV,EVID,AMT\n\
                   1,0,.,1,100\n\
                   1,1,5.0,0,.\n\
                   1,10,.,4,200\n\
                   1,11,3.0,0,.\n\
                   1,20,.,3,.\n\
                   1,20,.,1,300\n\
                   1,21,3.0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    // The straddle: both layouts put a reset and a dose at one time.
    assert_eq!(subj.reset_times, vec![10.0, 20.0]);
    let flags: Vec<(f64, bool)> = subj.doses.iter().map(|d| (d.time, d.evid4)).collect();
    assert_eq!(flags, vec![(0.0, false), (10.0, true), (20.0, false)]);
}

#[test]
fn test_obs_before_same_time_dose_is_pre_dose_trough() {
    // NONMEM record order: an observation listed BEFORE a dose at the same
    // TIME is a pre-dose trough and must sort strictly before that dose.
    // The reader nudges its engine-clock time one ULP below the dose time;
    // the raw user-clock time is preserved for diagnostics.
    let csv = "ID,TIME,DV,EVID,AMT\n\
                   1,0,.,1,100\n\
                   1,14,5.0,0,.\n\
                   1,14,.,1,100\n\
                   1,28,3.0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert!(subj.doses.iter().any(|d| d.time == 14.0));
    // First obs nudged just below the coincident dose at t=14.
    assert_eq!(subj.obs_times[0], 14.0_f64.next_down());
    assert!(subj.obs_times[0] < 14.0);
    // Raw user-clock time is untouched.
    assert_eq!(subj.obs_raw_times[0], 14.0);
    // A non-coincident obs is left exactly as-is.
    assert_eq!(subj.obs_times[1], 28.0);
}

#[test]
fn test_dose_before_same_time_obs_stays_post_dose() {
    // Reverse record order: the dose row precedes the obs row at t=14, so the
    // observation is a post-dose sample and its time is NOT nudged.
    let csv = "ID,TIME,DV,EVID,AMT\n\
                   1,0,.,1,100\n\
                   1,14,.,1,100\n\
                   1,14,5.0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.obs_times, vec![14.0]);
}

#[test]
fn test_trough_after_a_co_timed_reset_moves_with_it() {
    // #2728: EVID=3, obs, dose at one TIME. NONMEM scores the observation on the reset
    // state. The trough moves one ULP below the dose, so the reset moves with it, staying
    // ahead of it at that ULP; alone, the observation would read the pre-reset state.
    let csv = "ID,TIME,DV,EVID,AMT\n\
                   1,0,.,1,100\n\
                   1,29,1.0,0,.\n\
                   1,30,.,3,.\n\
                   1,30,5.0,0,.\n\
                   1,30,.,1,100\n\
                   1,31,13.0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    let below = 30.0_f64.next_down();
    assert_eq!(subj.obs_times, vec![29.0, below, 31.0]);
    assert_eq!(subj.reset_times, vec![below], "the reset moves with the trough");
    assert!(subj.doses.iter().any(|d| d.time == 30.0), "doses are never moved");
    // Each keeps the TIME it was written at, and the dose at the tie is not read one ULP
    // late through the reset's offset.
    assert_eq!(subj.param_time_at(below), 30.0);
    assert_eq!(subj.param_time_at(30.0), 30.0);
    assert_eq!(subj.param_time_at(31.0), 31.0);
    assert_eq!(subj.obs_raw_times[1], 30.0);
}

#[test]
fn test_reset_co_timed_with_a_post_dose_obs_stays() {
    // The control for `test_trough_after_a_co_timed_reset_moves_with_it`: with the dose
    // listed before the observation nothing moves, the reset included.
    let csv = "ID,TIME,DV,EVID,AMT\n\
                   1,0,.,1,100\n\
                   1,30,.,3,.\n\
                   1,30,.,1,100\n\
                   1,30,5.0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.obs_times, vec![30.0]);
    assert_eq!(subj.reset_times, vec![30.0]);
    assert!(subj.reset_period_times.is_empty());
}

#[test]
fn test_trough_before_a_co_timed_reset_reads_the_pre_reset_state() {
    // The other file order: obs, EVID=3, dose. The reset ties with the observation, so it
    // and the dose after it run `RESET_TIE_GAP` later (#3470): the observation is
    // pre-reset, nothing at its time needs the #614 move, and the dose follows the reset.
    let csv = "ID,TIME,DV,EVID,AMT\n\
                   1,0,.,1,100\n\
                   1,30,5.0,0,.\n\
                   1,30,.,3,.\n\
                   1,30,.,1,100\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.obs_times, vec![30.0]);
    assert_eq!(subj.reset_times, vec![30.0 + RESET_TIE_GAP]);
    assert_eq!(dose_times(subj), vec![0.0, 30.0 + RESET_TIE_GAP]);
}

#[test]
fn test_obs_before_ss_dose_is_nudged() {
    // #2510: an observation listed before a same-TIME SS dose reads the amounts carried from
    // the previous record, as before any other dose (NONMEM 7.5.1,
    // `nonmem_anchor/dtmm_ss_record_order.ctl`), so it is nudged like one. Until #2510 SS
    // doses were excluded and the observation read the steady state.
    let csv = "ID,TIME,DV,EVID,AMT,SS,II\n\
                   1,0,.,1,100,1,24\n\
                   1,24,5.0,0,.,.,.\n\
                   1,24,.,1,100,1,24\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.obs_times, vec![24.0_f64.next_down()]);
    assert_eq!(subj.obs_raw_times, vec![24.0], "the written TIME is kept");
}

#[test]
fn test_obs_after_ss_dose_is_not_nudged() {
    // The control for `test_obs_before_ss_dose_is_nudged`: the dose row comes first, so the
    // observation reads the steady state and stays at the tie.
    let csv = "ID,TIME,DV,EVID,AMT,SS,II\n\
                   1,0,.,1,100,1,24\n\
                   1,24,.,1,100,1,24\n\
                   1,24,5.0,0,.,.,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert_eq!(pop.subjects[0].obs_times, vec![24.0]);
}

// ── #1810: the first record at a shared TIME, when a pk-only row is in the tie ──────────
// NONMEM advances into a shared TIME at the first record there in file order; the engines
// order co-timed records by kind (DoseRecord < Dose < PkOnly < Obs). The reader moves the
// first record one ULP below the tie when the engines would not reach it first. Every
// fixture carries a varying `X` so the EVID=2 rows have snapshots (the case that matters),
// except the constant-covariate one, which pins that the rule does not depend on it.

/// Read a one-subject CSV with columns `ID,TIME,DV,EVID,MDV,AMT,X` (+ `SS,II` if given).
fn tie_subject(rows: &str) -> crate::types::Subject {
    let header = if rows.lines().next().is_some_and(|l| l.split(',').count() > 7) {
        "ID,TIME,DV,EVID,MDV,AMT,X,SS,II\n"
    } else {
        "ID,TIME,DV,EVID,MDV,AMT,X\n"
    };
    let f = write_csv(&format!("{header}{rows}"));
    read_nonmem_csv(f.path(), None, None).unwrap().subjects.remove(0)
}

#[test]
fn test_obs_before_cotimed_evid2_is_nudged_below_it() {
    // #1810 case 1: obs (X=1) then EVID=2 (X=2) at t=4. The observation is the first
    // record, so it, not the EVID=2 row, governs (0, 4].
    let s = tie_subject("1,0,.,1,1,100,1\n1,4,5,0,0,.,1\n1,4,.,2,1,.,2\n1,8,5,0,0,.,2\n");
    assert_eq!(s.obs_times, vec![4.0_f64.next_down(), 8.0]);
    assert_eq!(s.obs_raw_times, vec![4.0, 8.0], "the written TIME is kept");
    assert_eq!(s.pk_only_times, vec![4.0], "the later record is not moved");
}

#[test]
fn test_evid2_before_cotimed_obs_is_not_nudged() {
    // #1810 case 2, the must-stay-green side: EVID=2 then obs. The engines already reach
    // the EVID=2 row first (PkOnly < Obs), so nothing moves.
    let s = tie_subject("1,0,.,1,1,100,1\n1,4,.,2,1,.,2\n1,4,5,0,0,.,1\n1,8,5,0,0,.,2\n");
    assert_eq!(s.obs_times, vec![4.0, 8.0]);
    assert_eq!(s.pk_only_times, vec![4.0]);
}

#[test]
fn test_evid2_before_cotimed_dose_is_nudged_below_it() {
    // #1810 case 6: EVID=2 (X=2) then dose (X=3) at t=4. The EVID=2 row is the first
    // record; the engines put the dose ahead of it (DoseRecord < PkOnly), so the EVID=2
    // row moves. The dose never moves.
    let s = tie_subject("1,0,.,1,1,100,1\n1,4,.,2,1,.,2\n1,4,.,1,1,50,3\n1,8,5,0,0,.,3\n");
    assert_eq!(s.pk_only_times, vec![4.0_f64.next_down()]);
    assert_eq!(s.doses.iter().map(|d| d.time).collect::<Vec<_>>(), vec![0.0, 4.0]);
    assert_eq!(s.obs_times, vec![8.0]);
}

#[test]
fn test_dose_before_cotimed_evid2_is_not_nudged() {
    // #1810 case 5, the must-stay-green side: dose then EVID=2. The dose is the first
    // record and the engines already reach it first.
    let s = tie_subject("1,0,.,1,1,100,1\n1,4,.,1,1,50,3\n1,4,.,2,1,.,2\n1,8,5,0,0,.,3\n");
    assert_eq!(s.pk_only_times, vec![4.0]);
    assert_eq!(s.obs_times, vec![8.0]);
}

#[test]
fn test_only_the_first_record_of_a_tie_moves() {
    // #1810 case 4: obs1, EVID=2, obs2 at t=4. obs1 is the first record and moves; the
    // EVID=2 row and obs2 advance by zero in NONMEM, so they stay at 4 — a second obs
    // nudged too would also be correct, but is not needed.
    let s = tie_subject("1,0,.,1,1,100,1\n1,4,5,0,0,.,1\n1,4,.,2,1,.,2\n1,4,5,0,0,.,3\n");
    assert_eq!(s.obs_times, vec![4.0_f64.next_down(), 4.0]);
    assert_eq!(s.pk_only_times, vec![4.0]);
    // Two co-timed observations with no pk-only row are #1810's case 7 control: the stable
    // sort keeps them in file order, and nothing moves.
    let s7 = tie_subject("1,0,.,1,1,100,1\n1,4,5,0,0,.,1\n1,4,5,0,0,.,3\n");
    assert_eq!(s7.obs_times, vec![4.0, 4.0]);
}

#[test]
fn test_three_way_ties_need_one_ulp() {
    // obs, EVID=2, dose: the observation is first. It moves one ULP (the dose would have
    // moved it anyway, #614); the EVID=2 row stays, since after the observation it
    // advances by zero.
    let s = tie_subject("1,0,.,1,1,100,1\n1,4,5,0,0,.,1\n1,4,.,2,1,.,2\n1,4,.,1,1,50,3\n");
    assert_eq!(s.obs_times, vec![4.0_f64.next_down()]);
    assert_eq!(s.pk_only_times, vec![4.0]);
    // EVID=2, obs, dose: the EVID=2 row is first and moves below the dose; #614 moves the
    // pre-dose observation to the same ULP. Engine order there is PkOnly < Obs, so the
    // EVID=2 row still goes first without a second ULP.
    let s = tie_subject("1,0,.,1,1,100,1\n1,4,.,2,1,.,2\n1,4,5,0,0,.,1\n1,4,.,1,1,50,3\n");
    assert_eq!(s.pk_only_times, vec![4.0_f64.next_down()]);
    assert_eq!(s.obs_times, vec![4.0_f64.next_down()]);
    // dose, obs, EVID=2: the dose is first and nothing moves — in particular the
    // observation is a post-dose sample and must not drop below the dose.
    let s = tie_subject("1,0,.,1,1,100,1\n1,4,.,1,1,50,3\n1,4,5,0,0,.,1\n1,4,.,2,1,.,2\n");
    assert_eq!(s.obs_times, vec![4.0]);
    assert_eq!(s.pk_only_times, vec![4.0]);
}

#[test]
fn test_an_mdv1_row_is_a_pk_only_record_in_a_tie() {
    // An EVID=0/MDV=1 row is a pk-only record (#1809), so it takes part in the tie rule
    // exactly as an EVID=2 row does.
    let s = tie_subject("1,0,.,1,1,100,1\n1,4,5,0,0,.,1\n1,4,.,0,1,.,2\n1,8,5,0,0,.,2\n");
    assert_eq!(s.obs_times, vec![4.0_f64.next_down(), 8.0]);
    assert_eq!(s.pk_only_times, vec![4.0]);
}

#[test]
fn test_a_tie_with_an_ss_dose_follows_record_order() {
    // #2510: an SS=1 dose takes part in the tie rule like any other dose. A record listed
    // before it reads the state carried from the previous record (NONMEM 7.5.1), so the
    // record that advances the system into the tie matters. obs, EVID=2, SS dose: the
    // observation is first and moves; the EVID=2 row advances by zero and stays.
    let s = tie_subject(
        "1,0,.,1,1,100,1,1,24\n1,24,5,0,0,.,1,.,.\n1,24,.,2,1,.,2,.,.\n1,24,.,1,1,100,2,1,24\n",
    );
    assert_eq!(s.obs_times, vec![24.0_f64.next_down()]);
    assert_eq!(s.pk_only_times, vec![24.0]);
    // EVID=2 before an SS dose: the EVID=2 row is first, and moves below the dose.
    let s = tie_subject("1,0,.,1,1,100,1,1,24\n1,24,.,2,1,.,2,.,.\n1,24,.,1,1,100,2,1,24\n");
    assert_eq!(s.pk_only_times, vec![24.0_f64.next_down()]);
    // SS dose before EVID=2: the dose is first, nothing moves.
    let s = tie_subject("1,0,.,1,1,100,1,1,24\n1,24,.,1,1,100,2,1,24\n1,24,.,2,1,.,2,.,.\n");
    assert_eq!(s.pk_only_times, vec![24.0]);
}

#[test]
fn test_a_dose_after_a_cotimed_observation_runs_the_tie_before_it_earlier() {
    // #2568: dose, obs, dose, obs at 12, then a dose at 24. The first observation sees the
    // first dose only, so the first dose and it run the tie gap below 12; the second dose
    // and the observation after it stay at 12. Down, not up: no dose then arrives later
    // than its written TIME plus a lagtime (`nonmem_anchor/lagged_tie`).
    let s = tie_subject(
        "1,0,.,1,1,100,1\n1,12,.,1,1,100,1\n1,12,5,0,0,.,1\n1,12,.,1,1,50,1\n1,12,7,0,0,.,1\n\
         1,24,.,1,1,100,1\n",
    );
    let down = 12.0 - RESET_TIE_GAP;
    assert_eq!(dose_times(&s), vec![0.0, down, 12.0, 24.0]);
    assert_eq!(s.obs_times, vec![down, 12.0]);
    assert_eq!(s.obs_raw_times, vec![12.0, 12.0], "the written TIME is kept");
    // `$PK` reads the moved dose at its written TIME, and the doses at and after the tie
    // at theirs: the offset the move introduced ends at the tie.
    assert_eq!(s.param_time_at(down), 12.0);
    assert_eq!(s.param_time_at(12.0), 12.0);
    assert_eq!(s.param_time_at(24.0), 24.0);
    // A trough listed before every dose goes one ULP below the moved part, and an EVID=2
    // row at the tie moves with that part, where the kind order had it.
    let s = tie_subject(
        "1,0,.,1,1,100,1\n1,12,3,0,0,.,1\n1,12,.,1,1,100,1\n1,12,.,2,1,.,2\n1,12,5,0,0,.,1\n\
         1,12,.,1,1,50,1\n",
    );
    assert_eq!(dose_times(&s), vec![0.0, down, 12.0]);
    assert_eq!(s.obs_times, vec![down.next_down(), down]);
    assert_eq!(s.pk_only_times, vec![down]);
    assert_eq!(s.param_time_at(down.next_down()), 12.0);
    // The two groups are not one instant, so the implicit `(time, occasion)` residual
    // pairing keeps them apart; the trough below pairs with the first group, one ULP
    // above it (#3545 review, finding 3; `data-format.qmd`).
    assert!(s.same_instant(0, 1));
    let s3 = tie_subject(
        "1,0,.,1,1,100,1\n1,12,3,0,0,.,1\n1,12,.,1,1,100,1\n1,12,5,0,0,.,1\n\
         1,12,.,1,1,50,1\n1,12,7,0,0,.,1\n",
    );
    assert_eq!(s3.obs_times, vec![down.next_down(), down, 12.0]);
    assert!(s3.same_instant(0, 1) && !s3.same_instant(1, 2) && !s3.same_instant(0, 2));
    // A reset listed first at the tie moves with the part before the second dose, so the
    // first dose does not run before it.
    let s = tie_subject(
        "1,0,.,1,1,100,1\n1,12,.,3,1,.,1\n1,12,.,1,1,100,1\n1,12,5,0,0,.,1\n1,12,.,1,1,50,1\n",
    );
    assert_eq!(s.reset_times, vec![down]);
    assert_eq!(dose_times(&s), vec![0.0, down, 12.0]);
    // An observation between a dose and an EVID=2 row moves nothing: the EVID=2 row does
    // not read the state.
    let s = tie_subject("1,0,.,1,1,100,1\n1,12,.,1,1,100,1\n1,12,5,0,0,.,1\n1,12,.,2,1,.,2\n");
    assert_eq!(dose_times(&s), vec![0.0, 12.0]);
    assert_eq!(s.obs_times, vec![12.0]);
}

#[test]
fn test_a_tie_with_a_reset_is_left_alone() {
    // A reset zeroes the state at the tie, so the advance into it does not matter. A
    // reset is always the first record at its effective time (a reset co-timed with an
    // earlier record is shifted past it), and the engines reach it first.
    let s = tie_subject(
        "1,0,.,1,1,100,1\n1,2,5,0,0,.,1\n1,4,.,3,1,.,2\n1,4,.,2,1,.,2\n1,4,.,1,1,50,3\n",
    );
    assert_eq!(s.reset_times, vec![4.0]);
    assert_eq!(s.pk_only_times, vec![4.0]);
}

#[test]
fn test_constant_covariate_tie_is_nudged_alike() {
    // Pinned one way so #1809 (which keeps a constant-covariate subject's EVID=2 times)
    // and #1810 do not leave it unspecified: the rule reads file order only, never the
    // snapshots. On such a subject every snapshot is the subject-static map, so the move
    // changes no prediction by more than the state's change over one ULP.
    let s = tie_subject("1,0,.,1,1,100,1\n1,4,5,0,0,.,1\n1,4,.,2,1,.,1\n1,8,5,0,0,.,1\n");
    assert!(!s.has_tv_covariates());
    assert_eq!(s.obs_times, vec![4.0_f64.next_down(), 8.0]);
}

#[test]
fn test_cotimed_evid2_nudge_holds_at_large_time() {
    // The #1226 regime: at t = 17520 one ULP is 3.6e-12, above `EVENT_MATCH_TOL` and the
    // 1e-15 dedup bands, so the moved record is a distinct instant and its sub-ULP interval
    // is integrated explicitly. The order must still be strict.
    let t = 17520.0_f64;
    let s = tie_subject(&format!(
        "1,0,.,1,1,100,1\n1,{t},5,0,0,.,1\n1,{t},.,2,1,.,2\n1,{t},.,2,1,.,2\n1,{t},.,1,1,50,3\n"
    ));
    assert_eq!(s.obs_times, vec![t.next_down()]);
    assert!(s.obs_times[0] < s.pk_only_times[0]);
    assert_eq!(s.pk_only_times, vec![t, t]);
    let s = tie_subject(&format!("1,0,.,1,1,100,1\n1,{t},.,2,1,.,2\n1,{t},.,1,1,50,3\n"));
    assert_eq!(s.pk_only_times, vec![t.next_down()]);
    assert!(s.pk_only_times[0] < s.doses[1].time);
}

// ── #1909: an ADDL-implied dose takes the snapshot of the record that ends its interval ──
// NONMEM runs no `$PK` at an implied dose; the advance across it runs under the first
// event record at or after it in (TIME, file order). `nonmem_anchor/addl_tie` measures it.

/// Read a one-subject CSV with columns `ID,TIME,DV,EVID,MDV,AMT,ADDL,II,X`.
fn addl_subject(rows: &str) -> crate::types::Subject {
    let f = write_csv(&format!("ID,TIME,DV,EVID,MDV,AMT,ADDL,II,X\n{rows}"));
    read_nonmem_csv(f.path(), None, None).unwrap().subjects.remove(0)
}

/// `(time, X)` of each dose, in the engines' order.
fn dose_x(s: &crate::types::Subject) -> Vec<(f64, f64)> {
    s.doses.iter().zip(&s.dose_covariates).map(|(d, c)| (d.time, c["X"])).collect()
}

#[test]
fn an_implied_dose_takes_the_next_records_snapshot() {
    // `addl_tie` case 4: X steps to 2 at the observation at 18, nothing at 12. The dose at
    // 12 is governed by that observation; the one at 24 by the observation at 30. The
    // explicit dose keeps its own row's X.
    let s = addl_subject(
        "1,0,.,1,1,100,3,12,1\n1,6,5,0,0,.,.,.,1\n1,18,5,0,0,.,.,.,2\n1,30,5,0,0,.,.,.,3\n\
         1,40,5,0,0,.,.,.,4\n",
    );
    assert_eq!(dose_x(&s), vec![(0.0, 1.0), (12.0, 2.0), (24.0, 3.0), (36.0, 4.0)]);
}

#[test]
fn an_implied_dose_co_timed_with_a_record_takes_that_records_snapshot() {
    // Cases 1 and 3: an EVID=2 row, and then an observation, at the implied dose's TIME.
    // The tie is `>=`: a `>` would hand the dose at 12 the snapshot of the record at 18.
    for row12 in ["1,12,.,2,1,.,.,.,2", "1,12,5,0,0,.,.,.,2"] {
        let s = addl_subject(&format!("1,0,.,1,1,100,1,12,1\n{row12}\n1,18,5,0,0,.,.,.,3\n"));
        assert_eq!(dose_x(&s), vec![(0.0, 1.0), (12.0, 2.0)], "{row12}");
    }
}

#[test]
fn co_timed_candidates_resolve_by_file_order() {
    // Two records at 12, an observation (X=3) then an EVID=2 row (X=2): the first in file
    // order governs, whatever its kind.
    let s = addl_subject(
        "1,0,.,1,1,100,1,12,1\n1,12,5,0,0,.,.,.,3\n1,12,.,2,1,.,.,.,2\n1,18,5,0,0,.,.,.,4\n",
    );
    assert_eq!(dose_x(&s), vec![(0.0, 1.0), (12.0, 3.0)]);
    // The reverse order picks the EVID=2 row.
    let s = addl_subject(
        "1,0,.,1,1,100,1,12,1\n1,12,.,2,1,.,.,.,2\n1,12,5,0,0,.,.,.,3\n1,18,5,0,0,.,.,.,4\n",
    );
    assert_eq!(dose_x(&s), vec![(0.0, 1.0), (12.0, 2.0)]);
}

#[test]
fn an_explicit_dose_or_a_reset_can_govern_an_implied_dose() {
    // An explicit dose at 20 (X=5) is the next record after the implied dose at 12.
    let s = addl_subject("1,0,.,1,1,100,1,12,1\n1,20,.,1,1,50,.,.,5\n1,30,5,0,0,.,.,.,6\n");
    assert_eq!(dose_x(&s), vec![(0.0, 1.0), (12.0, 5.0), (20.0, 5.0)]);
    // So is a reset (EVID=3, X=7) at 20.
    let s = addl_subject("1,0,.,1,1,100,1,12,1\n1,20,.,3,1,.,.,.,7\n1,30,5,0,0,.,.,.,6\n");
    assert_eq!(dose_x(&s), vec![(0.0, 1.0), (12.0, 7.0)]);
    // Another implied dose is not a record: the doses at 12 and 24 both look past each
    // other to the observation at 30.
    let s = addl_subject("1,0,.,1,1,100,2,12,1\n1,30,5,0,0,.,.,.,6\n");
    assert_eq!(dose_x(&s), vec![(0.0, 1.0), (12.0, 6.0), (24.0, 6.0)]);
}

#[test]
fn an_implied_dose_after_the_last_record_keeps_its_parents_snapshot() {
    // Nothing at or after 24 or 36, so nothing observes those doses; they keep X=1.
    let s = addl_subject("1,0,.,1,1,100,3,12,1\n1,18,5,0,0,.,.,.,2\n");
    assert_eq!(dose_x(&s), vec![(0.0, 1.0), (12.0, 2.0), (24.0, 1.0), (36.0, 1.0)]);
}

#[test]
fn an_endpoint_row_is_a_record_that_can_govern_an_implied_dose() {
    // #2368: NONMEM has no endpoint kinds, so a TTE, count or discrete-state row is a record
    // like any other. The endpoint row at 2 (X=2) governs the interval ending at it, so it
    // is a pk-only record with its own snapshot, and the first record after the implied
    // dose at 1. Before, the dose took the Gaussian observation's X=3.
    for routing in [
        ObsRouting { count: [3].into_iter().collect(), ..Default::default() },
        ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() },
        #[cfg(feature = "survival")]
        ObsRouting { tte: [3].into_iter().collect(), ..Default::default() },
    ] {
        let f = write_csv(
            "ID,TIME,DV,EVID,MDV,AMT,ADDL,II,CMT,X\n1,0,.,1,1,100,1,1,1,1\n\
             1,2,1,0,0,.,.,.,3,2\n1,4,5,0,0,.,.,.,1,3\n",
        );
        let s = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap().subjects.remove(0);
        assert_eq!(s.obs_records.len(), 1, "{routing:?}");
        assert_eq!(s.pk_only_times, vec![2.0], "{routing:?}");
        assert_eq!(s.pk_only_cov(0)["X"], 2.0, "{routing:?}");
        assert_eq!(dose_x(&s), vec![(0.0, 1.0), (1.0, 2.0)], "{routing:?}");
        // Ahead of every other record it is still a record, since the subject has another
        // one (#3095): file position decides nothing, so the unsorted twin, the same rows in
        // the other order, reads the same.
        for csv in [
            "ID,TIME,DV,EVID,MDV,AMT,CMT\n1,2,1,0,0,.,3\n1,4,5,0,0,.,1\n",
            "ID,TIME,DV,EVID,MDV,AMT,CMT\n1,4,5,0,0,.,1\n1,2,1,0,0,.,3\n",
        ] {
            let f = write_csv(csv);
            let s = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
            assert_eq!(s.subjects[0].pk_only_times, vec![2.0], "{routing:?} {csv}");
        }
        // A subject of endpoint rows only keeps none of them: it integrates from 0.
        let f = write_csv("ID,TIME,DV,EVID,MDV,AMT,CMT\n1,2,1,0,0,.,3\n1,4,1,0,0,.,3\n");
        let s = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
        assert!(s.subjects[0].pk_only_times.is_empty(), "{routing:?}");
    }
    // A leading TTE row with DV `.` (never skipped for its DV) is a record by the same rule
    // (#2943 review r1, #3095).
    #[cfg(feature = "survival")]
    {
        let routing = ObsRouting { tte: [3].into_iter().collect(), ..Default::default() };
        let f = write_csv("ID,TIME,DV,EVID,MDV,AMT,CMT\n1,2,.,0,0,.,3\n1,4,5,0,0,.,1\n");
        let s = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
        assert_eq!(s.subjects[0].pk_only_times, vec![2.0]);
    }
    // A missing-DV count row is read as MDV=1, an ordinary record, so it alone keeps the
    // endpoint rows of the subject too.
    let routing = ObsRouting { count: [3].into_iter().collect(), ..Default::default() };
    // The dropped rows take their filled cells (`Subject::filled_cells`) with them: the
    // endpoint-only subject reads none, its twin with a later observation reads the one at 4.
    let filled = |csv: &str| {
        let f = write_csv(csv);
        let (pop, _) =
            read_nonmem_csv_routed(f.path(), Some(&["WT"]), None, &[], None, None, &routing, &[])
                .unwrap();
        pop.subjects[0].filled_cells.clone()
    };
    let head = "ID,TIME,DV,EVID,MDV,AMT,CMT,WT\n1,2,1,0,0,.,3,70\n1,4,1,0,0,.,3,.\n";
    assert!(filled(head).is_empty());
    assert_eq!(filled(&format!("{head}1,6,5,0,0,.,1,70\n")), vec![("WT".to_string(), 4.0)]);
    let f = write_csv("ID,TIME,DV,EVID,MDV,AMT,CMT\n1,2,1,0,0,.,3\n1,4,.,0,0,.,3\n");
    let s = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
    assert_eq!(s.subjects[0].pk_only_times, vec![2.0, 4.0]);
}

/// `(parent, TIME $PK reads)` of each dose; `None` for a dose record. Every parent the
/// reader writes passes `implied_dose_parent`'s check.
fn implied(s: &crate::types::Subject) -> Vec<Option<(usize, f64)>> {
    let out: Vec<_> = s.doses.iter().map(|d| d.implied.map(|i| (i.parent, i.param_time))).collect();
    for (k, i) in out.iter().enumerate() {
        assert_eq!(s.implied_dose_parent(k), i.map(|i| i.0), "dose {k}");
    }
    out
}

#[test]
fn an_implied_dose_reads_the_governing_records_time_and_names_its_parent() {
    // The case-4 subject above, with a second dose row whose own train follows it: each
    // implied dose names its own row's explicit dose, and reads the TIME of the record that
    // governs it (18, 30, 40), not its own.
    let s = addl_subject(
        "1,0,.,1,1,100,2,12,1\n1,18,5,0,0,.,.,.,2\n1,30,5,0,0,.,.,.,3\n\
         1,31,.,1,1,50,1,6,3\n1,40,5,0,0,.,.,.,4\n",
    );
    assert_eq!(implied(&s), vec![None, Some((0, 18.0)), Some((0, 30.0)), None, Some((3, 40.0))]);
    for (k, want) in [(0, 0.0), (1, 18.0), (2, 30.0), (3, 31.0), (4, 40.0)] {
        assert_eq!(s.dose_param_time(k), want, "dose {k}");
    }
    // Nothing at or after 36: the TIME is the parent row's, like its covariates.
    let s = addl_subject("1,0,.,1,1,100,3,12,1\n1,18,5,0,0,.,.,.,2\n");
    assert_eq!(implied(&s), vec![None, Some((0, 18.0)), Some((0, 0.0)), Some((0, 0.0))]);
}

#[test]
fn an_implied_dose_is_marked_without_a_time_varying_covariate() {
    // `X` constant: the covariate copy is skipped, but a `TIME`-dependent `$PK` still reads
    // the governing record's TIME and the lag still comes from the parent.
    let s = addl_subject("1,0,.,1,1,100,1,12,1\n1,18,5,0,0,.,.,.,1\n");
    assert_eq!(implied(&s), vec![None, Some((0, 18.0))]);
}

/// `ImpliedDose::gov_time` of each dose; `None` for a dose record.
fn gov_times(s: &crate::types::Subject) -> Vec<Option<f64>> {
    s.doses.iter().map(|d| d.implied.map(|i| i.gov_time)).collect()
}

#[test]
fn an_implied_dose_records_its_governing_records_engine_time() {
    // #2371: the adaptive path picks an implied dose's decision window at this time, so it
    // is the engine clock the walks order records on, not the written `TIME`.
    // An observation governs the dose at 12, the observation co-timed at 24 the dose there,
    // and nothing the dose at 36, which keeps its parent's time.
    let s = addl_subject("1,0,.,1,1,100,3,12,1\n1,18,5,0,0,.,.,.,2\n1,24,5,0,0,.,.,.,3\n");
    assert_eq!(gov_times(&s), vec![None, Some(18.0), Some(24.0), Some(0.0)]);
    // Each governing time is that record's engine time as the subject finally holds it.
    assert_eq!(s.dose_occasion_time(1).to_bits(), s.obs_times[0].to_bits());
    assert_eq!(s.dose_occasion_time(2).to_bits(), s.obs_times[1].to_bits());
    assert_eq!(s.dose_occasion_time(0), 0.0, "a dose record is its own");
    // An explicit dose and an EVID=2 row govern with their own times.
    let s = addl_subject("1,0,.,1,1,100,1,12,1\n1,20,.,1,1,50,.,.,5\n1,30,5,0,0,.,.,.,6\n");
    assert_eq!(gov_times(&s), vec![None, Some(20.0), None]);
    let s = addl_subject("1,0,.,1,1,100,1,12,1\n1,15,.,2,1,.,.,.,5\n1,30,5,0,0,.,.,.,6\n");
    assert_eq!(gov_times(&s), vec![None, Some(15.0)]);
    // A governing record listed before a co-timed dose row is moved one ULP below the tie
    // (#614 for an observation, #1810 for an EVID=2 row) after the #1909 pass chose it;
    // `gov_time` follows it there rather than keeping the written 18. The straddle is
    // asserted: the record really moved.
    for (row18, label) in
        [("1,18,5,0,0,.,.,.,2", "observation"), ("1,18,.,2,1,.,.,.,2", "EVID=2 row")]
    {
        let s = addl_subject(&format!(
            "1,0,.,1,1,100,1,12,1\n{row18}\n1,18,.,1,1,50,.,.,2\n1,30,5,0,0,.,.,.,6\n"
        ));
        let moved = if label == "observation" { s.obs_times[0] } else { s.pk_only_times[0] };
        assert_eq!(moved, 18.0f64.next_down(), "{label}: moved below the dose row");
        assert_eq!(
            s.dose_occasion_time(1).to_bits(),
            moved.to_bits(),
            "{label}: gov_time is the record's time after the move"
        );
    }
    // A reset that restarts TIME is moved past the train's end on the engine clock (the
    // occasion shift), so the train's last dose (12), the only one it can govern, records the
    // reset's engine time — not its written 0, which `param_time` keeps. (A reset written
    // inside a train after every record stays put and cancels the doses still due, #1609.)
    let s = addl_subject("1,0,.,1,1,100,1,12,1\n1,5,5,0,0,.,.,.,1\n1,0,.,3,1,.,.,.,7\n");
    assert_eq!(s.doses[1].time, 12.0);
    let i = s.doses[1].implied.expect("implied");
    assert_eq!(i.param_time, 0.0);
    assert_eq!(s.reset_times, vec![13.0], "the shift moved the reset past the train");
    assert_eq!(i.gov_time.to_bits(), s.reset_times[0].to_bits());
}

#[test]
fn an_implied_dose_takes_the_governing_records_occasion() {
    // OCC is a covariate of the governing record in NONMEM. The implied dose at 12 runs
    // under the observation at 18 (OCC 2); the one at 36 has no record after it and keeps
    // its parent's OCC 1.
    let f = write_csv(
        "ID,TIME,DV,EVID,MDV,AMT,ADDL,II,OCC\n1,0,.,1,1,100,3,12,1\n1,6,5,0,0,.,.,.,1\n\
         1,18,5,0,0,.,.,.,2\n1,24,5,0,0,.,.,.,3\n",
    );
    let s = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap().subjects.remove(0);
    // The observation at 24 ties with the implied dose there and governs it.
    assert_eq!(s.dose_occasions, vec![1, 2, 3, 1]);
    // Every other kind of governing record hands over its own OCC, too: an EVID=2 row, an
    // explicit dose and a reset at 15 (OCC 2), ahead of an observation at 20 (OCC 3). A
    // lookup that fell back to the parent would leave the implied dose at 12 on OCC 1.
    for (row15, want) in [
        ("1,15,.,2,1,.,.,.,2", vec![1, 2]),
        ("1,15,.,1,1,50,.,.,2", vec![1, 2, 2]),
        ("1,15,.,3,1,.,.,.,2", vec![1, 2]),
    ] {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,ADDL,II,OCC\n1,0,.,1,1,100,1,12,1\n{row15}\n\
             1,20,5,0,0,.,.,.,3\n"
        ));
        let s = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap().subjects.remove(0);
        assert_eq!(s.dose_occasions, want, "{row15}");
    }
}

#[test]
fn test_no_resets_leaves_reset_times_empty() {
    let csv = "ID,TIME,DV,EVID,AMT\n1,0,.,1,100\n1,1,5.0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(pop.subjects[0].reset_times.is_empty());
    assert!(!pop.subjects[0].has_resets());
}

#[test]
fn test_l2_column_populates_obs_l2_and_is_not_a_covariate() {
    // Two paired draws: each L2 id tags a total (FREE=0) + unbound (FREE=1)
    // row of the same sample. obs_l2 is parallel to obs_times.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,FREE,L2\n\
                   1,0,.,1,1,100,0,0\n\
                   1,1,30.0,0,0,.,0,10\n\
                   1,1,3.0,0,0,.,1,10\n\
                   1,5,20.0,0,0,.,0,11\n\
                   1,5,2.0,0,0,.,1,11\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.obs_l2, vec![10, 10, 11, 11]);
    assert_eq!(subj.obs_l2.len(), subj.obs_times.len());
    // L2 is a recognized data item, never surfaced as a covariate.
    assert!(!pop.covariate_names.contains(&"L2".to_string()));
}

#[test]
fn test_no_l2_column_leaves_obs_l2_empty() {
    let csv = "ID,TIME,DV,EVID,MDV,AMT\n1,0,.,1,1,100\n1,1,5.0,0,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(pop.subjects[0].obs_l2.is_empty());
}

#[test]
fn test_off_zero_time_origin_keeps_raw_clock() {
    // Regression #573: data may use calendar/clock TIME values that do not
    // start at zero for each subject. The data reader keeps every TIME on the
    // raw data clock (no per-subject origin shift); the off-zero start is
    // handled by the ODE drivers, which begin integration at the first event
    // (NONMEM semantics) rather than at an artificial t=0. So `obs_times`,
    // `doses[].time`, and `obs_raw_times` all carry the user's TIME values.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CR\n\
                   1,10,.,1,1,100,1.0\n\
                   1,11,5.0,0,0,.,1.0\n\
                   1,14,.,2,1,0,2.0\n\
                   1,15,3.0,0,0,.,2.0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];

    assert_eq!(subj.doses.len(), 1);
    assert_eq!(subj.doses[0].time, 10.0);
    assert_eq!(subj.obs_times, vec![11.0, 15.0]);
    assert_eq!(subj.obs_raw_times, vec![11.0, 15.0]);
    assert_eq!(subj.pk_only_times, vec![14.0]);
}

#[cfg(feature = "survival")]
#[test]
fn test_tte_entry_time_is_raw_not_origin_shifted() {
    // Regression #573 / left-truncation: a survival subject whose risk-set
    // entry (TENTRY) precedes its first observed record must keep the raw
    // entry time. An earlier subject-relative-origin shift subtracted the
    // first row's TIME and clamped to 0, which silently defeated left
    // truncation (entry is always before the event row, so it collapsed to
    // t=0 and the cumulative hazard integrated from 0 instead of TENTRY).
    use crate::types::{EventType, ObsRecord};
    let tte_cmts: std::collections::HashSet<usize> = [1].into_iter().collect();
    // TIME starts at 100; TENTRY=90 is before the first record.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT,TENTRY\n\
                   1,100,1,0,0,.,1,90\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv_routed(
        f.path(),
        None,
        None,
        &[],
        None,
        None,
        &ObsRouting::tte_and_discrete(&tte_cmts, &HashSet::new()),
        &[],
    )
    .map(|(pop, _)| pop)
    .unwrap();
    let recs = &pop.subjects[0].obs_records;
    assert_eq!(recs.len(), 1);
    let ObsRecord::Event { time, event_type, entry_time, .. } = &recs[0] else {
        panic!("expected a TTE Event record");
    };
    assert_eq!(*time, 100.0, "event time stays on the raw data clock");
    assert_eq!(
        *entry_time, 90.0,
        "TENTRY must be the raw value, not shifted to first-row origin or clamped to 0"
    );
    assert!(matches!(event_type, EventType::Exact));
}

// ── Phase 4.0: discrete-state / count observation routing ────────────────
// The reader routes EVID=0 rows on a declared discrete/count CMT into
// `obs_records` as `DiscreteState` / `Count`, with an integer + non-negative
// guard (mirrors the TTE integer-code rule). No endpoint math yet — these
// exercise only the plumbing, via the `_routed` entry point (no parser
// populates the discrete/count sets in Phase 4.0). Default-features tests so
// the per-PR coverage gate measures them.

#[test]
fn discrete_state_cmt_routes_integer_dv_into_obs_records() {
    use crate::types::ObsRecord;
    let routing = ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() };
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n\
                   1,0,0,0,0,.,3\n\
                   1,1,2,0,0,.,3\n\
                   1,2,1,0,0,.,3\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
    let subj = &pop.subjects[0];
    assert!(
        subj.observations.is_empty(),
        "discrete rows must route to obs_records, not the Gaussian observation vec"
    );
    let states: Vec<(f64, usize)> = subj
        .obs_records
        .iter()
        .map(|r| match r {
            ObsRecord::DiscreteState { time, state, cmt, .. } => {
                assert_eq!(*cmt, 3);
                (*time, *state)
            }
            other => panic!("expected DiscreteState, got {other:?}"),
        })
        .collect();
    assert_eq!(states, vec![(0.0, 0), (1.0, 2), (2.0, 1)]);
}

#[test]
fn count_cmt_routes_nonneg_integer_dv_into_obs_records() {
    use crate::types::ObsRecord;
    let routing = ObsRouting { count: [4].into_iter().collect(), ..Default::default() };
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n\
                   1,0,5,0,0,.,4\n\
                   1,1,0,0,0,.,4\n\
                   1,2,12,0,0,.,4\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
    let counts: Vec<(f64, u32)> = pop.subjects[0]
        .obs_records
        .iter()
        .map(|r| match r {
            ObsRecord::Count { time, count, cmt, .. } => {
                assert_eq!(*cmt, 4);
                (*time, *count)
            }
            other => panic!("expected Count, got {other:?}"),
        })
        .collect();
    assert_eq!(counts, vec![(0.0, 5), (1.0, 0), (2.0, 12)]);
}

#[test]
fn discrete_state_endpoint_rejects_noninteger_dv() {
    let routing = ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() };
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n1,0,1.5,0,0,.,3\n";
    let f = write_csv(csv);
    let err = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap_err();
    assert!(err.contains("non-integer"), "got: {err}");
    assert!(err.contains("discrete-state"), "got: {err}");
}

#[test]
fn discrete_state_endpoint_rejects_negative_dv() {
    let routing = ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() };
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n1,0,-1,0,0,.,3\n";
    let f = write_csv(csv);
    let err = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap_err();
    assert!(err.contains("negative"), "got: {err}");
}

#[test]
fn count_endpoint_rejects_noninteger_dv() {
    let routing = ObsRouting { count: [4].into_iter().collect(), ..Default::default() };
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n1,0,2.5,0,0,.,4\n";
    let f = write_csv(csv);
    let err = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap_err();
    assert!(err.contains("non-integer"), "got: {err}");
    assert!(err.contains("count"), "got: {err}");
}

#[test]
fn count_endpoint_rejects_negative_or_overflow_dv() {
    let routing = ObsRouting { count: [4].into_iter().collect(), ..Default::default() };
    // Below 0 and above u32::MAX both fail the count range check.
    for bad in ["-3", "5000000000"] {
        let csv = format!("ID,TIME,DV,EVID,MDV,AMT,CMT\n1,0,{bad},0,0,.,4\n");
        let f = write_csv(&csv);
        let err = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap_err();
        assert!(err.contains("out-of-range"), "DV={bad} got: {err}");
    }
}

#[test]
fn obs_routing_rejects_cmt_in_two_endpoint_kinds() {
    // A CMT declared under two endpoint kinds is ambiguous; rejected before
    // any row is read (ObsRouting::validate). Cover all three pairings.
    let cases = [
        ObsRouting {
            tte: [3].into_iter().collect(),
            discrete: [3].into_iter().collect(),
            ..Default::default()
        },
        ObsRouting {
            tte: [3].into_iter().collect(),
            count: [3].into_iter().collect(),
            ..Default::default()
        },
        ObsRouting {
            discrete: [3].into_iter().collect(),
            count: [3].into_iter().collect(),
            ..Default::default()
        },
    ];
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n1,0,1,0,0,.,3\n";
    for routing in cases {
        let f = write_csv(csv);
        let err = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap_err();
        assert!(err.contains("only one endpoint type"), "got: {err}");
    }
}

// ── Phase 4.0 regression: DV guard gaps on discrete/count endpoints ───────
// A missing / non-finite DV must NOT silently become a phantom record. The
// integer guard `(dv - dv.round()).abs() > 1e-9` can't reject a non-finite
// `dv` (every NaN/inf comparison is false), and `parse_f64` coerces a missing
// cell to `0.0`; without the finiteness guard and the shared missing-DV skip,
// `.` → `state:0`/`count:0`, `inf` → saturated `usize::MAX`, `NaN` → `0`.

#[test]
fn discrete_and_count_endpoints_skip_missing_dv() {
    // A missing DV on a discrete/count row is treated as MDV=1 (#258): the row
    // is skipped (no phantom `state:0`/`count:0`) and folded into the single
    // W_MISSING_DV summary, exactly like the Gaussian path. `.`, `NA`, and
    // `NaN` (case-insensitive) are all missing tokens (`is_missing_cell`).
    use crate::types::ObsRecord;
    for set_name in ["discrete", "count"] {
        for missing in [".", "NA", "NaN", "na", "nan"] {
            let routing = match set_name {
                "discrete" => {
                    ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() }
                }
                _ => ObsRouting { count: [3].into_iter().collect(), ..Default::default() },
            };
            // Row at t=1 is missing; the t=0 and t=2 rows are valid.
            let csv = format!(
                "ID,TIME,DV,EVID,MDV,AMT,CMT\n\
                     1,0,2,0,0,.,3\n\
                     1,1,{missing},0,0,.,3\n\
                     1,2,1,0,0,.,3\n"
            );
            let f = write_csv(&csv);
            let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
            let subj = &pop.subjects[0];
            // Exactly the two valid rows survive — the missing one is dropped,
            // not recorded as a spurious zero at t=1.
            let times: Vec<f64> = subj
                .obs_records
                .iter()
                .map(|r| match r {
                    ObsRecord::DiscreteState { time, .. } | ObsRecord::Count { time, .. } => *time,
                    // Reachable only when non-default endpoint features add
                    // more `ObsRecord` variants; unreachable under default features.
                    #[allow(unreachable_patterns)]
                    other => panic!("{set_name}/{missing}: unexpected record {other:?}"),
                })
                .collect();
            assert_eq!(
                times,
                vec![0.0, 2.0],
                "{set_name}/{missing}: missing-DV row must be skipped, not a phantom zero"
            );
            let warns = pop.warnings.iter().filter(|w| w.starts_with("W_MISSING_DV")).count();
            assert_eq!(warns, 1, "{set_name}/{missing}: expected one W_MISSING_DV summary");
        }
    }
}

#[test]
fn discrete_state_endpoint_rejects_nonfinite_dv() {
    // `±inf` (including an overflow like `1e999`) must be rejected, not cast:
    // `inf as usize` saturates to usize::MAX and `-inf as usize` is 0. The
    // integer guard alone misses these because comparisons against a
    // non-finite value are always false. (A literal `NaN`/`NA` cell is a
    // *missing* token — covered by the skip test above, not here.)
    let routing = ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() };
    for bad in ["inf", "-inf", "1e999"] {
        let csv = format!("ID,TIME,DV,EVID,MDV,AMT,CMT\n1,0,{bad},0,0,.,3\n");
        let f = write_csv(&csv);
        let err = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap_err();
        assert!(err.contains("non-finite"), "DV={bad} got: {err}");
        assert!(err.contains("discrete-state"), "DV={bad} got: {err}");
    }
}

#[test]
fn count_endpoint_rejects_nonfinite_dv() {
    let routing = ObsRouting { count: [4].into_iter().collect(), ..Default::default() };
    for bad in ["inf", "-inf", "1e999"] {
        let csv = format!("ID,TIME,DV,EVID,MDV,AMT,CMT\n1,0,{bad},0,0,.,4\n");
        let f = write_csv(&csv);
        let err = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap_err();
        assert!(err.contains("non-finite"), "DV={bad} got: {err}");
        assert!(err.contains("count"), "DV={bad} got: {err}");
    }
}

#[test]
fn discrete_state_endpoint_rejects_dv_above_usize_range() {
    // A finite but astronomically large integer-valued DV (`1e300`) is beyond
    // usize; without the upper-bound check `1e300 as usize` saturates to
    // usize::MAX silently. Count already had this guard (via `> u32::MAX`);
    // discrete now mirrors it (via the shared exclusive_max bound).
    let routing = ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() };
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n1,0,1e300,0,0,.,3\n";
    let f = write_csv(csv);
    let err = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap_err();
    assert!(err.contains("out-of-range"), "got: {err}");
}

#[test]
fn count_endpoint_accepts_u32_max() {
    // The upper bound is exclusive at `u32::MAX + 1`, so the full u32 range —
    // including `u32::MAX` itself — is accepted, not rejected. (Locks the
    // boundary against a future "tighten `>=`" that would drop `u32::MAX`.)
    use crate::types::ObsRecord;
    let routing = ObsRouting { count: [4].into_iter().collect(), ..Default::default() };
    let csv = format!("ID,TIME,DV,EVID,MDV,AMT,CMT\n1,0,{},0,0,.,4\n", u32::MAX);
    let f = write_csv(&csv);
    let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
    assert!(
        matches!(
            pop.subjects[0].obs_records.as_slice(),
            [ObsRecord::Count { count, .. }] if *count == u32::MAX
        ),
        "u32::MAX must be an accepted count, got {:?}",
        pop.subjects[0].obs_records
    );
}

#[test]
fn discrete_state_endpoint_accepts_large_valid_index() {
    // A large but in-`usize` state index (`1e18` < 2^64) is a legitimate value
    // and must be recorded exactly, not rejected by the overflow guard.
    use crate::types::ObsRecord;
    let routing = ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() };
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n1,0,1e18,0,0,.,3\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
    assert!(
        matches!(
            pop.subjects[0].obs_records.as_slice(),
            [ObsRecord::DiscreteState { state, .. }] if *state == 1_000_000_000_000_000_000
        ),
        "1e18 must be an accepted state index, got {:?}",
        pop.subjects[0].obs_records
    );
}

#[test]
fn test_evid4_restart_shifts_second_occasion_onto_monotonic_timeline() {
    // Two dosing occasions stacked under one ID, each opened by an EVID=4
    // reset whose TIME column restarts at 0 (NONMEM processes records
    // sequentially, so this is a fresh occasion sharing the first's clock).
    // The reader must shift the second occasion past the first so the two
    // don't collide on the sorted absolute timeline — otherwise both doses
    // land at t=0 and the subject is double-dosed (issue #195).
    let csv = "ID,TIME,DV,EVID,AMT\n\
                   1,0,.,4,100\n\
                   1,2,5.0,0,.\n\
                   1,8,2.0,0,.\n\
                   1,0,.,4,100\n\
                   1,2,4.0,0,.\n\
                   1,8,1.5,0,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];

    // Two distinct reset times (the second shifted past the first occasion).
    assert_eq!(subj.reset_times.len(), 2);
    assert_eq!(subj.reset_times[0], 0.0);
    assert!(
        subj.reset_times[1] > 8.0,
        "second reset must be shifted past the first occasion's last event (t=8), got {}",
        subj.reset_times[1]
    );

    // Two doses, no longer colliding at t=0.
    assert_eq!(subj.doses.len(), 2);
    assert_eq!(subj.doses[0].time, 0.0);
    assert_eq!(subj.doses[1].time, subj.reset_times[1]);

    // Observation times are strictly increasing across the occasion
    // boundary (the second occasion's relative spacing is preserved).
    assert_eq!(subj.obs_times.len(), 4);
    for w in subj.obs_times.windows(2) {
        assert!(w[1] > w[0], "obs times must be monotonic: {:?}", subj.obs_times);
    }
    // Within-occasion spacing is unchanged: second occasion's two obs are
    // still 6 time units apart (raw t=2 and t=8).
    let gap2 = subj.obs_times[3] - subj.obs_times[2];
    assert!((gap2 - 6.0).abs() < 1e-9, "second occasion spacing preserved");
}

#[test]
fn test_addl_train_advances_occasion_watermark() {
    // Regression for the issue #195 review: occasion 1 carries an ADDL dose
    // train (II=10, ADDL=3 → boluses at 0,10,20,30) but its only observation
    // is at t=5. A following EVID=4 occasion restarts at TIME=0. The
    // occasion shift must place the new reset past the *whole* ADDL train,
    // not just past the last observation — otherwise the later ADDL boluses
    // would land after the shifted reset and contaminate occasion 2. (A reset
    // the reader leaves in place cancels them instead, #1609.)
    let csv = "ID,TIME,DV,EVID,AMT,II,ADDL\n\
                   1,0,.,1,100,10,3\n\
                   1,5,5.0,0,.,.,.\n\
                   1,0,.,4,100,0,0\n\
                   1,5,4.0,0,.,.,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];

    // Occasion 1 doses: 0,10,20,30 (raw). The single reset (occasion 2)
    // must be shifted strictly past the last ADDL dose at t=30.
    assert_eq!(subj.reset_times.len(), 1);
    let reset = subj.reset_times[0];
    assert!(
        reset > 30.0,
        "occasion-2 reset must be shifted past the ADDL train (last dose t=30), got {reset}"
    );
    // No occasion-1 dose lands at or after the reset (which would inject it
    // into occasion 2). Exactly one dose — occasion 2's own — is >= reset.
    let after_reset = subj.doses.iter().filter(|d| d.time >= reset - 1e-9).count();
    assert_eq!(
        after_reset,
        1,
        "only occasion 2's own dose may sit at/after its reset; doses={:?}",
        subj.doses.iter().map(|d| d.time).collect::<Vec<_>>()
    );
}

/// The `nonmem_anchor/reset_window.csv` columns (#1609), one subject per call.
fn reset_window_subject(rows: &str) -> Subject {
    let csv = format!("ID,TIME,DV,EVID,AMT,CMT,MDV,II,ADDL,RATE\n{rows}");
    let f = write_csv(&csv);
    read_nonmem_csv(f.path(), None, None).unwrap().subjects.remove(0)
}

fn dose_times(s: &Subject) -> Vec<f64> {
    s.doses.iter().map(|d| d.time).collect()
}

/// An infusion into the depot running at 9–13 (rate 25), and its control ending at 9.5
/// (rate 200), with an in-order EVID=3 at 10 and a bolus at 16 (anchor IDs 12 / 13).
fn infusion_at_reset(rate: u32) -> Subject {
    reset_window_subject(&format!(
        "1,0,0,1,100,1,1,0,0,0\n1,2,1,0,0,2,0,0,0,0\n1,9,0,1,100,1,1,0,0,{rate}\n\
         1,9.5,1,0,0,2,0,0,0,0\n1,10,0,3,0,1,1,0,0,0\n1,11,1,0,0,2,0,0,0,0\n\
         1,16,0,1,100,1,1,0,0,0\n1,17,1,0,0,2,0,0,0,0\n"
    ))
}

#[test]
fn test_a_reset_inside_a_running_infusion_stays_at_its_written_time() {
    // #1609: the reset's TIME follows every earlier record, so it stays at 10, whether the
    // infusion is still running (rate 25, ends 13) or not (rate 200, ends 9.5). Until #1609
    // the first was moved to 14 (the infusion end + `RESET_SEGMENT_GAP`), and every later row
    // with it. The engines cut the running infusion at the reset (`evid_reset_live`).
    for rate in [25, 200] {
        let s = infusion_at_reset(rate);
        assert_eq!(s.reset_times, vec![10.0], "rate {rate}");
        assert_eq!(s.obs_times, vec![2.0, 9.5, 11.0, 17.0], "rate {rate}");
        assert_eq!(
            s.obs_times, s.obs_raw_times,
            "rate {rate}: the engine clock is the written one"
        );
        assert_eq!(dose_times(&s), vec![0.0, 9.0, 16.0], "rate {rate}");
        assert!(s.reset_period_times.is_empty(), "rate {rate}: nothing is shifted");
    }
}

/// A 100 q12h train from 0 with `addl` extra doses, a reset row at 18 and a bolus at 24
/// (anchor IDs 1 / 2 / 4).
fn train_at_reset(addl: u32, reset: &str) -> Subject {
    reset_window_subject(&format!(
        "1,0,0,1,100,1,1,12,{addl},0\n1,17,1,0,0,2,0,0,0,0\n{reset}\n\
         1,19,1,0,0,2,0,0,0,0\n1,24,0,1,100,1,1,0,0,0\n1,26,1,0,0,2,0,0,0,0\n"
    ))
}

#[test]
fn test_a_reset_inside_an_addl_train_cancels_the_doses_still_due() {
    // #1609: a reset at 18 inside a train 0/12/24/36 stays at 18 and cancels the implied
    // doses at 24 and 36, as NONMEM does. What remains equals the control whose train ended
    // at 12. Until #1609 the reset was moved to 37, past the train. Keeping the reset in
    // place without the prune would leave 24 and 36 live after it.
    for (addl, evid4) in [(3, false), (1, false), (3, true)] {
        let reset = if evid4 { "1,18,0,4,50,1,1,0,0,0" } else { "1,18,0,3,0,1,1,0,0,0" };
        let s = train_at_reset(addl, reset);
        let label = format!("ADDL={addl} EVID={}", if evid4 { 4 } else { 3 });
        assert_eq!(s.reset_times, vec![18.0], "{label}");
        assert_eq!(s.obs_times, s.obs_raw_times, "{label}");
        let want = if evid4 { vec![0.0, 12.0, 18.0, 24.0] } else { vec![0.0, 12.0, 24.0] };
        assert_eq!(dose_times(&s), want, "{label}");
        let amts: Vec<f64> = s.doses.iter().map(|d| d.amt).collect();
        let want = if evid4 { vec![100.0, 100.0, 50.0, 100.0] } else { vec![100.0; 3] };
        assert_eq!(amts, want, "{label}: the bolus at 24 is the record's, not the train's");
    }
}

#[test]
fn test_a_reset_inside_a_running_dose_keeps_the_sdtab_tad_on_the_written_clock() {
    // #1609: the sdtab `TAD` (`time_after_dose_at_or_before`) after a reset inside a running
    // infusion or `ADDL` train equals its control's, where the dose ended before the reset.
    // While the reader moved the reset, the infusion subject read 6 at 11 (its control 2),
    // and the train subject 2 at 19 (the cancelled dose at engine 36; its control 7).
    let tad = |s: &Subject| -> Vec<f64> {
        (0..s.obs_times.len()).map(|j| s.time_after_dose_at_or_before(j)).collect()
    };
    for rate in [25, 200] {
        assert_eq!(tad(&infusion_at_reset(rate)), vec![2.0, 0.5, 2.0, 1.0], "rate {rate}");
    }
    for addl in [3, 1] {
        let s = train_at_reset(addl, "1,18,0,3,0,1,1,0,0,0");
        assert_eq!(tad(&s), vec![5.0, 7.0, 2.0], "ADDL={addl}");
    }
}

#[test]
fn test_a_reset_on_an_implied_dose_cancels_it() {
    // #1609: a reset row at 24, after the train's parent, lands on the implied dose at 24.
    // NONMEM cancels it (anchor ID 5); the bolus at 30.5 is the record's own.
    let s = reset_window_subject(
        "1,0,0,1,100,1,1,12,3,0\n1,17,1,0,0,2,0,0,0,0\n1,24,0,3,0,1,1,0,0,0\n\
         1,26,1,0,0,2,0,0,0,0\n1,30.5,0,1,100,1,1,0,0,0\n1,36.5,1,0,0,2,0,0,0,0\n",
    );
    assert_eq!(s.reset_times, vec![24.0]);
    assert_eq!(dose_times(&s), vec![0.0, 12.0, 30.5]);
}

/// #3762: an `SS=1` row cancels the `ADDL` doses due after its `TIME` of every row before
/// it, whatever the compartment and lag (`nonmem_anchor/addl_ss1`); all else stays. One due
/// at that `TIME` stays ahead of the `SS=1` dose, for a record listed between the two.
/// Rows are `TIME,AMT,CMT,II,SS,ADDL`, in file order.
#[test]
fn test_a_steady_state_row_cancels_the_addl_doses_still_due() {
    let train = "0,1000,2,24,0,4";
    #[rustfmt::skip]
    let cases: &[(&str, &[&str], &[(f64, f64)])] = &[
        ("inside a train", &[train, "30,100,2,12,1,0"],
            &[(0.0, 1000.0), (24.0, 1000.0), (30.0, 100.0)]),
        ("on an implied dose", &[train, "48,100,2,12,1,0"],
            &[(0.0, 1000.0), (24.0, 1000.0), (48.0, 1000.0), (48.0, 100.0)]),
        ("into the other compartment", &[train, "30,100,1,12,1,0"],
            &[(0.0, 1000.0), (24.0, 1000.0), (30.0, 100.0)]),
        ("an SS train; the later SS row keeps its own", &["0,1000,2,24,1,4", "30,100,2,12,1,2"],
            &[(0.0, 1000.0), (24.0, 1000.0), (30.0, 100.0), (42.0, 100.0), (54.0, 100.0)]),
        ("two trains, whose doses interleave", &["0,1000,2,24,0,2", "6,500,1,24,0,2", "30,100,2,12,1,0"],
            &[(0.0, 1000.0), (6.0, 500.0), (24.0, 1000.0), (30.0, 500.0), (30.0, 100.0)]),
        ("tied train row before it", &["30,1000,2,24,0,1", "30,100,2,12,1,0"],
            &[(30.0, 1000.0), (30.0, 100.0)]),
        ("tied train row after it", &["30,100,2,12,1,0", "30,1000,2,24,0,1"],
            &[(30.0, 100.0), (30.0, 1000.0), (54.0, 1000.0)]),
        ("a later train", &["30,100,2,12,1,0", "35,1000,2,24,0,1"],
            &[(30.0, 100.0), (35.0, 1000.0), (59.0, 1000.0)]),
        ("a later train written first (NONMEM refuses the file)", &["35,1000,2,24,0,1", "30,100,2,12,1,0"],
            &[(30.0, 100.0), (35.0, 1000.0), (59.0, 1000.0)]),
        ("an earlier train written last, a dose due on the SS row (NONMEM refuses the file)",
            &["48,100,2,12,1,0", "0,1000,2,24,0,4"],
            &[(0.0, 1000.0), (24.0, 1000.0), (48.0, 100.0)]),
        ("no SS", &["0,1000,2,24,0,2", "30,100,2,12,0,0"],
            &[(0.0, 1000.0), (24.0, 1000.0), (30.0, 100.0), (48.0, 1000.0)]),
        ("SS without II is an ordinary dose", &["0,1000,2,24,0,2", "30,100,2,0,1,0"],
            &[(0.0, 1000.0), (24.0, 1000.0), (30.0, 100.0), (48.0, 1000.0)]),
    ];
    for (label, rows, want) in cases {
        let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV,II,SS,ADDL,X,OCC\n");
        for row in *rows {
            let c: Vec<&str> = row.split(',').collect();
            // X and OCC tag the dose row, so a snapshot out of step with its dose shows.
            let occ = if c[1] == "100" { 2 } else { 1 };
            csv += &format!(
                "1,{},.,1,{},{},1,{},{},{},{occ},{occ}\n",
                c[0], c[1], c[2], c[3], c[4], c[5]
            );
        }
        csv += "1,200,1,0,.,2,0,0,0,0,9,9\n";
        let f = write_csv(&csv);
        let s = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap().subjects.remove(0);
        let got: Vec<(f64, f64)> = s.doses.iter().map(|d| (d.time, d.amt)).collect();
        assert_eq!(got, *want, "{label}");
        assert_eq!((s.dose_covariates.len(), s.dose_occasions.len()), (got.len(), got.len()));
        for (k, d) in s.doses.iter().enumerate().filter(|(_, d)| d.implied.is_none()) {
            let occ = if d.amt == 100.0 { 2 } else { 1 };
            assert_eq!(
                (s.dose_covariates[k]["X"], s.dose_occasions[k]),
                (occ as f64, occ),
                "{label}"
            );
        }
    }
}

/// #3769: an `ADDL` dose's computed time is rounded once, and one that lands just below a
/// written record's `TIME` moves onto it (`nonmem_anchor/addl_round`), except at a reset,
/// which must still cancel it. `36.3 + 181.1` is 3e-14 below 217.4; `8.7 + 7*90.9` is 645
/// rounded once and one step above it rounded twice.
#[test]
fn test_an_addl_dose_that_rounds_off_a_records_time_moves_onto_it() {
    let at = |rows: &str, k: usize| reset_window_subject(rows).doses[k].time;
    let train = "1,36.3,0,1,100,1,1,181.1,4,0\n";
    let computed = 1.0_f64.mul_add(181.1, 36.3);
    assert!(computed < 217.4, "the fixture rounds below");
    for record in ["1,217.4,1,0,0,2,0,0,0,0", "1,217.4,0,2,0,2,1,0,0,0", "1,217.4,0,1,50,1,1,0,0,0"]
    {
        assert_eq!(at(&format!("{train}{record}\n1,230,1,0,0,2,0,0,0,0\n"), 1), 217.4, "{record}");
    }
    let free = at(&format!("{train}1,230,1,0,0,2,0,0,0,0\n"), 1);
    assert_eq!(free, computed, "no record there");
    let reset = at(&format!("{train}1,217.4,0,3,0,1,1,0,0,0\n1,217.4,1,0,0,2,0,0,0,0\n"), 1);
    assert_eq!(reset, computed, "a reset cancels it, so it stays below");

    assert!(8.7 + 7.0 * 90.9 > 645.0, "the fixture differs by the rounding");
    assert_eq!(at("1,8.7,0,1,100,1,1,90.9,8,0\n1,900,1,0,0,2,0,0,0,0\n", 7), 645.0);
}

/// #3769: after a clock restart the written times decide, since the offset can absorb the
/// rounding: `0.1 + 2*24.1` is above 48.3, so the dose follows the record there. The reset at
/// 1.5 first drops the doses of another train.
#[test]
fn test_an_addl_dose_that_rounds_above_a_records_time_follows_it_on_a_restarted_clock() {
    let s = reset_window_subject(
        "1,0,0,1,100,1,1,1,5,0\n1,1.5,0,3,0,1,1,0,0,0\n1,250,1,0,0,2,0,0,0,0\n\
         1,0.1,0,4,100,1,1,24.1,3,0\n1,48.3,1,0,0,2,0,0,0,0\n",
    );
    let (dose, obs) = (s.doses[4].time, s.obs_times[1]);
    let offset = s.doses[2].time - 0.1;
    assert_eq!(2.0_f64.mul_add(24.1, 0.1) + offset, 48.3 + offset, "the offset absorbs it");
    assert_eq!(dose, obs.next_up());
}

/// #3769: `W_CMT_DEFAULTED` counts the doses given, not those an `SS=1` row or a reset cancels.
#[test]
fn test_the_cmt_default_warning_leaves_out_cancelled_addl_doses() {
    for (label, row, given) in [
        ("SS=1", "1,30,.,1,100,1,1,12,1,0", "2 doses"),
        ("EVID=3", "1,30,.,3,.,1,1,0,0,0", "2 doses"),
        ("none", "1,30,.,1,100,1,1,0,0,0", "6 doses"),
    ] {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,AMT,CMT,MDV,II,SS,ADDL\n1,0,.,1,1000,.,1,24,0,5\n{row}\n\
             1,200,1,0,.,1,0,0,0,0\n"
        ));
        let warnings = read_nonmem_csv(f.path(), None, None).unwrap().warnings;
        let w = warnings.iter().find(|w| w.contains("W_CMT_DEFAULTED")).expect("the warning");
        let want = format!("1 dose row(s) ({given} after ADDL expansion)");
        assert!(w.contains(&want), "{label}: {w}");
    }
}

#[test]
fn test_a_reset_prunes_each_cancelled_doses_covariates_and_occasion_with_it() {
    // #1609: a q12h train from 0 at X = 1, OCC = 1, then a record dose at 13 at X = 5,
    // OCC = 2, then an in-order EVID=3 at 18. The reset cancels the implied doses at 24 / 36,
    // which were pushed *before* the record dose at 13. Their `dose_covariates` and
    // `dose_occasions` snapshots must go with them, or the snapshots fall out of step with
    // the doses (measured: dropping either prune changes the dose at 12 or 13). The implied
    // dose at 12 takes its governing record's (the dose at 13) X = 5 / OCC = 2.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV,II,ADDL,X,OCC\n\
               1,0,0,1,100,1,1,12,3,1,1\n1,6,1,0,0,2,0,0,0,1,1\n\
               1,13,0,1,100,1,1,0,0,5,2\n1,15,1,0,0,2,0,0,0,5,2\n\
               1,18,0,3,0,1,1,0,0,5,2\n1,20,1,0,0,2,0,0,0,5,2\n";
    let f = write_csv(csv);
    let s = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap().subjects.remove(0);
    assert_eq!(s.reset_times, vec![18.0]);
    let got: Vec<(f64, f64, u32)> = (0..s.doses.len())
        .map(|k| (s.doses[k].time, s.dose_covariates[k]["X"], s.dose_occasions[k]))
        .collect();
    assert_eq!(got, vec![(0.0, 1.0, 1), (12.0, 5.0, 2), (13.0, 5.0, 2)]);
    assert_eq!(s.dose_covariates.len(), s.doses.len());
    assert_eq!(s.dose_occasions.len(), s.doses.len());
}

/// #1609 with a restarting period: period 2 restarts TIME at 0 (EVID=4, moved by 7) and
/// runs a q12h train. An in-order EVID=3 at written 18 (engine 25) stays and cancels the
/// doses at written 24 / 36 (engine 31 / 43). Then a dose at written 20 (engine 27), an
/// observation at written 22 (engine 29), the `last_reset` row, and an observation at
/// written 23.
fn restart_then_reset(last_reset: &str) -> Subject {
    reset_window_subject(&format!(
        "1,0,0,1,100,1,1,0,0,0\n1,2,1,0,0,2,0,0,0,0\n1,6,1,0,0,2,0,0,0,0\n\
         1,0,0,4,100,1,1,12,3,0\n1,2,1,0,0,2,0,0,0,0\n1,14,1,0,0,2,0,0,0,0\n\
         1,18,0,3,0,1,1,0,0,0\n1,20,0,1,100,1,1,0,0,0\n1,22,1,0,0,2,0,0,0,0\n\
         {last_reset}\n1,23,1,0,0,2,0,0,0,0\n"
    ))
}

#[test]
fn test_a_reset_after_a_restart_prunes_the_period_clock_and_the_watermark() {
    // A second restart, at written 21, moves past the latest event, engine 29, to 30. The
    // cancelled doses' `reset_period_times` rows go with them, and were the pruned train's
    // end (43) kept in the watermark, this restart would move past it to 44 instead.
    let s = restart_then_reset("1,21,0,3,0,1,1,0,0,0");
    assert_eq!(s.reset_times, vec![7.0, 25.0, 30.0]);
    assert_eq!(dose_times(&s), vec![0.0, 7.0, 19.0, 27.0]);
    for pruned in [31.0, 43.0] {
        assert!(
            s.reset_period_times.iter().all(|&(e, _)| e != pruned),
            "a pruned dose's row at engine {pruned} survives: {:?}",
            s.reset_period_times
        );
    }
    // The observation at written 23 sits at engine 32 (offset 9 after the restart): it
    // reads its own written time.
    assert_eq!(s.obs_times.last(), Some(&32.0));
    assert_eq!(crate::types::period_written_time(&s.reset_period_times, 32.0), 23.0);
}

#[test]
fn test_a_reset_tied_after_a_restart_runs_just_after_the_tied_record() {
    // #3470: an EVID=3 at written 22, after the observation at written 22 (engine 29), is a
    // tie, not a restart: it runs `RESET_TIE_GAP` after engine 29, still in period 2. Taken
    // by the restart branch it would move past the latest event to 30. The observation at
    // written 23 follows it on the same offset and reads its own written time.
    let s = restart_then_reset("1,22,0,3,0,1,1,0,0,0");
    let tie = s.reset_times[2];
    assert_eq!(&s.reset_times[..2], &[7.0, 25.0]);
    assert!(tie > 29.0 && (tie - 29.0 - RESET_TIE_GAP).abs() < 1e-12, "tie at {tie}");
    assert!(s.obs_times.contains(&29.0), "the tied observation stays at engine 29");
    let last = *s.obs_times.last().unwrap();
    assert!((last - 30.0 - RESET_TIE_GAP).abs() < 1e-12, "last obs at {last}");
    assert_eq!(crate::types::period_written_time(&s.reset_period_times, last), 23.0);
}

#[test]
fn test_a_reset_co_timed_with_a_dose_row_runs_just_after_it() {
    // #3470: a dose row then an EVID=3 row at the same TIME is a tie. The reset runs
    // `RESET_TIE_GAP` after the dose and zeros it, as NONMEM does (`reset_tie` ID 5); the
    // dose is a record before the reset, so the reader keeps it.
    let s = reset_window_subject(
        "1,0,0,1,100,1,1,0,0,0\n1,2,1,0,0,2,0,0,0,0\n1,30,0,1,100,1,1,0,0,0\n\
         1,30,0,3,0,1,1,0,0,0\n1,32,1,0,0,2,0,0,0,0\n",
    );
    assert_eq!(s.reset_times, vec![30.0 + RESET_TIE_GAP]);
    assert_eq!(dose_times(&s), vec![0.0, 30.0]);
}

#[test]
fn test_tafd_keeps_records_tied_before_a_reset_in_their_occasion() {
    // #3470: a tied reset runs `RESET_TIE_GAP` (1e-10) after the record it ties with, so
    // `occasion_first_dose_time` must compare exactly; 1e-9 of slack put a trough tied
    // with an EVID=4 in the next occasion (TAFD -1e-10, not 12), and kept a dose tied
    // before an EVID=3 as the first dose of the occasion it starts (TAFD 6, not NaN).
    let evid4 = reset_window_subject(
        "1,0,0,1,100,1,1,0,0,0\n1,12,1,0,0,2,0,0,0,0\n1,12,0,4,50,1,1,0,0,0\n\
         1,18,1,0,0,2,0,0,0,0\n",
    );
    assert_eq!(evid4.reset_times, vec![12.0 + RESET_TIE_GAP], "premise");
    assert_eq!(evid4.occasion_first_dose_time(12.0), 0.0, "the trough reads occasion 1");
    let after = evid4.obs_times[1];
    assert_eq!(evid4.occasion_first_dose_time(after), 12.0 + RESET_TIE_GAP);

    let evid3 = reset_window_subject(
        "1,0,0,1,100,1,1,0,0,0\n1,12,0,1,100,1,1,0,0,0\n1,12,0,3,0,1,1,0,0,0\n\
         1,18,1,0,0,2,0,0,0,0\n",
    );
    assert_eq!(dose_times(&evid3), vec![0.0, 12.0], "premise");
    assert_eq!(evid3.reset_times, vec![12.0 + RESET_TIE_GAP], "premise");
    let obs = evid3.obs_times[0];
    assert_eq!(evid3.occasion_first_dose_time(obs), f64::INFINITY, "the reset wiped the dose");
}

#[test]
fn test_a_reset_tied_inside_a_running_train_stays_at_its_time() {
    // #3470, the issue's case: a q12h train from 0 (`ADDL=3`), an observation at 18, then
    // EVID=3 at 18. The reset runs `RESET_TIE_GAP` after the observation and cancels the
    // implied doses at 24 and 36; every later row moves by the same gap. The old reader
    // moved it past the train's last dose, to 37. The control writes the observation at 17,
    // so the reset follows every record and stays at 18 exactly (#1609).
    let rows = |obs: &str| {
        format!(
            "1,0,0,1,100,1,1,12,3,0\n1,6,1,0,0,2,0,0,0,0\n1,{obs},1,0,0,2,0,0,0,0\n\
             1,18,0,3,0,1,1,0,0,0\n1,19,1,0,0,2,0,0,0,0\n1,30,0,1,100,1,1,0,0,0\n"
        )
    };
    let tied = reset_window_subject(&rows("18"));
    assert_eq!(tied.reset_times, vec![18.0 + RESET_TIE_GAP]);
    assert_eq!(tied.obs_times, vec![6.0, 18.0, 19.0 + RESET_TIE_GAP]);
    assert_eq!(dose_times(&tied), vec![0.0, 12.0, 30.0 + RESET_TIE_GAP]);
    assert_eq!(tied.obs_raw_times, vec![6.0, 18.0, 19.0], "the written TIMEs are kept");
    let control = reset_window_subject(&rows("17"));
    assert_eq!(control.reset_times, vec![18.0]);
    assert_eq!(dose_times(&control), vec![0.0, 12.0, 30.0]);
}

#[test]
fn test_tied_resets_at_zero_at_large_time_and_back_to_back() {
    // #3470's edges. At TIME 0 the tie still runs `RESET_TIE_GAP` later, the EVID=4 dose
    // with it.
    let zero =
        reset_window_subject("1,0,0,1,100,1,1,0,0,0\n1,0,0,4,50,1,1,0,0,0\n1,2,1,0,0,2,0,0,0,0\n");
    assert_eq!(zero.reset_times, vec![RESET_TIE_GAP]);
    assert_eq!(dose_times(&zero), vec![0.0, RESET_TIE_GAP]);
    // At 4e6 one ULP (9.3e-10) is above twice the gap, so `t + RESET_TIE_GAP` rounds back to
    // `t`: the reset takes the float two ULPs up instead, still after the tied observation
    // and far enough that `same_instant` does not pair it with a record after the reset.
    let t = 4e6_f64;
    assert_eq!(t + RESET_TIE_GAP, t, "premise: the gap is below half an ULP here");
    let large = reset_window_subject(&format!(
        "1,0,0,1,100,1,1,0,0,0\n1,{t},1,0,0,2,0,0,0,0\n1,{t},0,3,0,1,1,0,0,0\n"
    ));
    assert_eq!(large.reset_times, vec![t.next_up().next_up()]);
    // Two resets tied at one TIME run in file order, one gap apart.
    let twice = reset_window_subject(
        "1,0,0,1,100,1,1,0,0,0\n1,18,1,0,0,2,0,0,0,0\n1,18,0,3,0,1,1,0,0,0\n\
         1,18,0,3,0,1,1,0,0,0\n1,19,1,0,0,2,0,0,0,0\n",
    );
    let (a, b) = (twice.reset_times[0], twice.reset_times[1]);
    assert_eq!(a, 18.0 + RESET_TIE_GAP);
    assert!(b > a && (b - a - RESET_TIE_GAP).abs() < 1e-12, "{a} then {b}");
}

#[test]
fn test_a_tie_after_a_restart_at_large_time_lands_after_the_tied_record() {
    // Audit A1 of #3470. After a restart the offset is rounded, so `time + offset` can miss
    // its target. In the first case, at engine 4.5e6, the old one-ULP target rounded back
    // onto the tied observation. In the second (#3597 review r1, row 1) the restart offset
    // sits just below the binade 2^22, and `t + (target − t)` ties down one ULP from the
    // two-ULP target, onto the floor: only the loop moves the reset off it. Either way the
    // observation at the same written TIME after the reset must not sort before it or be
    // the same instant as the tied one.
    for (p, t) in
        [(4499983.997922942_f64, 21.65026708925143_f64), (4194302.9999999986, 21.00000000046566)]
    {
        let s = reset_window_subject(&format!(
            "1,0,0,1,100,1,1,0,0,0\n1,{p},1,0,0,2,0,0,0,0\n1,0,0,4,100,1,1,0,0,0\n\
             1,{t},1,0,0,2,0,0,0,0\n1,{t},0,3,0,1,1,0,0,0\n1,{t},1,0,0,2,0,0,0,0\n"
        ));
        let tied = s.obs_times[1];
        let reset = s.reset_times[1];
        assert_eq!(tied, t + (p + 1.0), "premise: the restart offset");
        assert!(reset > tied, "reset {reset} must follow the tied record {tied}");
        assert!(s.obs_times[2] >= reset, "row after the reset at {} < {reset}", s.obs_times[2]);
        assert!(!s.same_instant(1, 2), "{tied} and {} straddle the reset", s.obs_times[2]);
    }
}

#[test]
fn test_parse_subject_reads_occ_column() {
    let csv = "ID,TIME,DV,EVID,AMT,OCC\n\
                   1,0,.,1,100,1\n\
                   1,1,5.0,0,.,1\n\
                   1,2,3.0,0,.,1\n\
                   1,7,.,1,100,2\n\
                   1,8,4.0,0,.,2\n\
                   1,9,2.5,0,.,2\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap();
    let subj = &pop.subjects[0];
    // Two obs in occ 1, two in occ 2 (dose rows are stripped from occasions)
    assert_eq!(subj.occasions, vec![1, 1, 2, 2]);
    assert_eq!(subj.dose_occasions, vec![1, 2]);
}

#[test]
fn test_occ_column_excluded_from_covariates() {
    let csv = "ID,TIME,DV,EVID,AMT,OCC,WT\n\
                   1,0,.,1,100,1,70\n\
                   1,1,5.0,0,.,1,70\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap();
    // OCC should NOT appear as a covariate; WT should
    assert!(!pop.covariate_names.contains(&"OCC".to_string()));
    assert!(pop.covariate_names.contains(&"WT".to_string()));
}

#[test]
fn test_missing_iov_column_errors() {
    let csv = "ID,TIME,DV,EVID,AMT\n1,0,.,1,100\n";
    let f = write_csv(csv);
    let result = read_nonmem_csv(f.path(), None, Some("OCC"));
    assert!(result.is_err());
    assert!(result.unwrap_err().contains("iov_column"));
}

#[test]
fn test_parse_occ_recognizes_missing_sentinels() {
    // NONMEM-style "." plus blanks/NAs should parse as None.
    assert_eq!(parse_occ(""), None);
    assert_eq!(parse_occ("."), None);
    assert_eq!(parse_occ("  "), None);
    assert_eq!(parse_occ("NA"), None);
    assert_eq!(parse_occ("nan"), None);
    // Non-integer or signed values that u32 can't parse
    assert_eq!(parse_occ("1.5"), None);
    assert_eq!(parse_occ("-1"), None);
    // Valid u32 round-trips
    assert_eq!(parse_occ("1"), Some(1));
    assert_eq!(parse_occ("42"), Some(42));
}

#[test]
fn test_missing_occ_value_does_not_break_load_but_falls_back_to_zero() {
    // Row with OCC = "." gets occ=0; load still succeeds (warning is
    // emitted to stderr, not asserted here).
    let csv = "ID,TIME,DV,EVID,AMT,OCC\n\
                   1,0,.,1,100,1\n\
                   1,1,5.0,0,.,1\n\
                   1,2,3.0,0,.,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap();
    let subj = &pop.subjects[0];
    // Two obs: first has OCC=1, second had "." → 0
    assert_eq!(subj.occasions, vec![1, 0]);
}

#[test]
fn test_no_tv_covariates_leaves_per_event_snapshots_empty() {
    // WT is constant — no per-event snapshots should be allocated.
    let csv = "ID,TIME,DV,EVID,AMT,WT\n\
                   1,0,.,1,100,70\n\
                   1,1,5.0,0,.,70\n\
                   1,2,3.0,0,.,70\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert!(!subj.has_tv_covariates());
    assert!(subj.dose_covariates.is_empty());
    assert!(subj.obs_covariates.is_empty());
    // Static covariate map still populated.
    assert_eq!(subj.covariates["WT"], 70.0);
    // Fallback helpers return the static map.
    assert_eq!(subj.dose_cov(0)["WT"], 70.0);
    assert_eq!(subj.obs_cov(0)["WT"], 70.0);
}

#[test]
fn test_tv_covariate_locf_per_event_snapshot() {
    // CR changes mid-subject. Each event must see the LOCF value at its
    // own row's time (NONMEM $PK semantics).
    let csv = "ID,TIME,DV,EVID,AMT,WT,CR\n\
                   1,0,.,1,100,70,1.0\n\
                   1,1,5.0,0,.,70,1.0\n\
                   1,2,3.0,0,.,70,1.5\n\
                   1,3,.,1,100,70,1.5\n\
                   1,4,2.5,0,.,70,2.0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert!(subj.has_tv_covariates());
    // 2 doses, 3 obs.
    assert_eq!(subj.dose_covariates.len(), 2);
    assert_eq!(subj.obs_covariates.len(), 3);
    // Static covariate map is the *first* CR value (1.0), kept for
    // the AD fast-path / fallback.
    assert_eq!(subj.covariates["CR"], 1.0);
    // Dose 1 (t=0): CR=1.0; Dose 2 (t=3): CR=1.5
    assert_eq!(subj.dose_covariates[0]["CR"], 1.0);
    assert_eq!(subj.dose_covariates[1]["CR"], 1.5);
    // Obs at t=1: CR=1.0; t=2: CR=1.5; t=4: CR=2.0
    assert_eq!(subj.obs_covariates[0]["CR"], 1.0);
    assert_eq!(subj.obs_covariates[1]["CR"], 1.5);
    assert_eq!(subj.obs_covariates[2]["CR"], 2.0);
    // WT is constant — but appears in every snapshot at its constant value.
    assert_eq!(subj.dose_covariates[0]["WT"], 70.0);
    assert_eq!(subj.obs_covariates[2]["WT"], 70.0);
}

#[test]
fn test_tv_covariate_snapshot_keeps_dose_sort_alignment() {
    // Doses arrive in non-time order in the CSV. After sorting doses by
    // time, dose_covariates must follow the same permutation so each
    // dose still pairs with its own snapshot.
    let csv = "ID,TIME,DV,EVID,AMT,CR\n\
                   1,5,.,1,100,2.0\n\
                   1,0,.,1,100,1.0\n\
                   1,6,5.0,0,.,2.0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert!(subj.has_tv_covariates());
    // After sorting: dose 0 = t=0 (CR=1.0), dose 1 = t=5 (CR=2.0).
    assert_eq!(subj.doses[0].time, 0.0);
    assert_eq!(subj.doses[1].time, 5.0);
    assert_eq!(subj.dose_covariates[0]["CR"], 1.0);
    assert_eq!(subj.dose_covariates[1]["CR"], 2.0);
}

#[test]
fn test_evid2_rows_captured_with_locf_covariates() {
    // EVID=2 ("other event") rows with TV covariates should be
    // captured into pk_only_times / pk_only_covariates so the
    // event-driven propagator can refresh the rate matrix at the
    // EVID=2 time. NONMEM/nlmixr2 equivalent: $PK runs at every
    // record (including EVID=2), so a covariate change marker
    // should switch CL/V immediately at its time.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CR\n\
                   1,0,.,1,1,100,1.0\n\
                   1,5,.,2,1,0,1.5\n\
                   1,10,5.0,0,0,.,1.5\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];

    // 1 dose, 1 obs, 1 pk-only event.
    assert_eq!(subj.doses.len(), 1);
    assert_eq!(subj.obs_times.len(), 1);
    assert_eq!(subj.pk_only_times.len(), 1);
    assert_eq!(subj.pk_only_times[0], 5.0);
    // EVID=2 row carries CR=1.5 — must end up in the snapshot.
    assert_eq!(subj.pk_only_covariates[0]["CR"], 1.5);
    // Subsequent obs sees the LOCF value.
    assert_eq!(subj.obs_covariates[0]["CR"], 1.5);
}

#[test]
fn test_evid2_record_time_kept_without_tv_covariates() {
    // #1809: with time-constant covariates an EVID=2 row re-evaluates `$PK` to the same
    // values, so no snapshot is built for it, but it is still a record. NONMEM starts the
    // system at a subject's first record of any type, and `subject_integration_start`
    // reads that from `pk_only_times`. So the time is kept and only the snapshot is
    // skipped. Before #1809 the time was dropped with the snapshot, and an ODE subject's
    // clock started at its first observation.
    //
    // The two subjects separate "time kept" from "first record": subject 1's EVID=2 row
    // sits between a dose and an observation, subject 2's precedes everything else.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,WT\n\
                   1,0,.,1,1,100,70\n\
                   1,5,.,2,1,0,70\n\
                   1,10,5.0,0,0,.,70\n\
                   2,0,.,2,1,0,80\n\
                   2,2,4.0,0,0,.,80\n\
                   2,5,.,2,1,0,80\n\
                   2,8,3.0,0,0,.,80\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();

    let s1 = &pop.subjects[0];
    assert!(!s1.has_tv_covariates());
    assert_eq!(s1.pk_only_times, vec![5.0]);
    assert!(s1.pk_only_covariates.is_empty());
    // The fallback, not an empty map, is what a consumer of the record reads.
    assert_eq!(s1.pk_only_cov(0)["WT"], 70.0);

    let s2 = &pop.subjects[1];
    assert!(!s2.has_tv_covariates());
    assert_eq!(s2.pk_only_times, vec![0.0, 5.0]);
    assert!(s2.pk_only_covariates.is_empty());
    assert_eq!(s2.obs_times, vec![2.0, 8.0]);
    assert_eq!(crate::ode::predictions::subject_integration_start(s2), 0.0);
}

#[test]
fn test_evid0_mdv1_row_is_a_record_on_both_paths() {
    // #1809 (option A2): an EVID=0 row with MDV=1 is a record. NONMEM 7.6.0 starts the
    // clock at it (#1809 triage, subjects 3 and 4), and NONMEM 7 turns a non-dose MDV=1
    // record into EVID=2 when no EVID is supplied. Before #1809 no reader arm took it, so
    // it reached neither `obs_times` nor `pk_only_times`, on the constant-covariate path
    // and on the time-varying path alike. Subject 1 is constant (no snapshot), subject 2
    // has `EXPO` varying (snapshot = the row's own value). Both keep the time as their
    // first record.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,EXPO\n\
                   1,0,.,0,1,.,3\n\
                   1,2,4.0,0,0,.,3\n\
                   1,4,5.0,0,0,.,3\n\
                   2,0,.,0,1,.,0\n\
                   2,2,4.0,0,0,.,3\n\
                   2,4,5.0,0,0,.,3\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();

    let s1 = &pop.subjects[0];
    assert!(!s1.has_tv_covariates());
    assert_eq!(s1.pk_only_times, vec![0.0]);
    assert!(s1.pk_only_covariates.is_empty());
    assert_eq!(s1.obs_times, vec![2.0, 4.0]);
    assert_eq!(crate::ode::predictions::subject_integration_start(s1), 0.0);

    let s2 = &pop.subjects[1];
    assert!(s2.has_tv_covariates());
    assert_eq!(s2.pk_only_times, vec![0.0]);
    assert_eq!(s2.pk_only_covariates.len(), 1);
    assert_eq!(s2.pk_only_cov(0)["EXPO"], 0.0);
    assert_eq!(s2.obs_times, vec![2.0, 4.0]);
    assert_eq!(crate::ode::predictions::subject_integration_start(s2), 0.0);
}

#[test]
fn test_reset_rows_captured_with_their_own_covariates() {
    // #1133: an EVID=3/4 row is a data record — `$PK` runs at it — so its own covariate
    // values must be captured, not just the reset time. Two resets, each carrying a `CR`
    // that differs from both its predecessor and its successor, so a snapshot taken one
    // row early or one row late is visible in the assertion rather than coincidentally
    // equal.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CR\n\
                   1,0,.,1,1,100,1.0\n\
                   1,2,5.0,0,0,.,1.0\n\
                   1,4,.,3,1,0,2.5\n\
                   1,6,5.0,0,0,.,4.0\n\
                   1,8,.,4,1,50,7.5\n\
                   1,10,5.0,0,0,.,9.0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];

    assert_eq!(subj.reset_times, vec![4.0, 8.0]);
    assert_eq!(subj.reset_covariates.len(), 2);
    // Parallel to `reset_times`, so the accessor pairs each reset with its own row.
    assert_eq!(subj.reset_cov(0)["CR"], 2.5);
    assert_eq!(subj.reset_cov(1)["CR"], 7.5);
    // EVID=4 also records its dose; that dose row's snapshot is the same row's values.
    assert_eq!(subj.doses.len(), 2);
    assert_eq!(subj.doses[1].time, 8.0);
    assert_eq!(subj.dose_covariates[1]["CR"], 7.5);
}

#[test]
fn test_reset_covariates_skipped_when_no_tv_covariates() {
    // Mirrors `test_evid2_record_time_kept_without_tv_covariates`: with time-constant
    // covariates every snapshot is the subject-static map, so the reader builds none and
    // `reset_cov` falls back to it, while the record's time is kept. Locks in that the
    // allocation is skipped and that the fallback — not an empty map — is what consumers
    // see.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,WT\n\
                   1,0,.,1,1,100,70\n\
                   1,4,.,3,1,0,70\n\
                   1,10,5.0,0,0,.,70\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];

    assert!(!subj.has_tv_covariates());
    assert_eq!(subj.reset_times, vec![4.0]);
    assert!(subj.reset_covariates.is_empty());
    assert_eq!(subj.reset_cov(0)["WT"], 70.0);
}

#[test]
fn test_reset_rows_capture_their_own_occasion() {
    // #1133: an EVID=3/4 row is a data record, so NONMEM runs `$PK` at it under THAT
    // row's `OCC` — measured in `nonmem_anchor/reset_init_snapshot_J.ctl`, where a reset
    // carrying `OCC = 2` between `OCC = 1` records seeds `A_0` under occasion 2 (42.0)
    // and not under the preceding record's occasion 1 (14.0).
    //
    // The reset row's `OCC` differs from BOTH its predecessor (1) and its successor (3),
    // so a snapshot taken one row early or one row late is visible here rather than
    // coincidentally equal — the same non-degeneracy the covariate test above uses. The
    // second reset repeats an occasion already seen, which is the ordinary case.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,OCC\n\
                   1,0,.,1,1,100,1\n\
                   1,2,5.0,0,0,.,1\n\
                   1,4,.,3,1,0,2\n\
                   1,6,5.0,0,0,.,3\n\
                   1,8,.,4,1,50,3\n\
                   1,10,5.0,0,0,.,3\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap();
    let subj = &pop.subjects[0];

    assert_eq!(subj.reset_times, vec![4.0, 8.0]);
    // Parallel to `reset_times`, and each reset carries its OWN row's label.
    assert_eq!(subj.reset_occasions, vec![2, 3]);
    // The neighbours differ, so this is not the predecessor's or the successor's value:
    // the record before the first reset is OCC=1 and the one after is OCC=3.
    assert_eq!(subj.occasions[0], 1);
    assert_eq!(subj.occasions[1], 3);
    // EVID=4 records its dose from the same row, so the two labels agree there.
    assert_eq!(subj.dose_occasions.len(), 2);
    assert_eq!(subj.dose_occasions[1], 3);
}

#[test]
fn test_reset_occasions_skipped_without_an_iov_column() {
    // Gated exactly like `occasions` / `dose_occasions`: with no `iov_column` the reader
    // stores no occasion labels at all, and `reset_occasions` must be empty rather than a
    // vector of zeros — `pk::reset_row_occasion` distinguishes "no label stored" (κ = 0)
    // from "label is 0" by emptiness, so a zero-filled vector would silently pin every
    // reset to occasion 0.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,OCC\n\
                   1,0,.,1,1,100,1\n\
                   1,4,.,3,1,0,2\n\
                   1,6,.,2,1,.,4\n\
                   1,10,5.0,0,0,.,3\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];

    assert_eq!(subj.reset_times, vec![4.0]);
    assert!(subj.reset_occasions.is_empty());
    assert!(subj.occasions.is_empty());
    assert!(subj.dose_occasions.is_empty());
    // A pk-only row is gated the same way (#1876): `pk::pk_only_row_occasion` also reads
    // emptiness as "no label stored".
    assert_eq!(subj.pk_only_times, vec![6.0]);
    assert!(subj.pk_only_occasions.is_empty());
}

#[test]
fn test_pk_only_rows_capture_their_own_occasion() {
    // #1876: NONMEM runs `$PK` at an EVID=2 or EVID=0/MDV=1 row under that row's `OCC`,
    // measured in `nonmem_anchor/iov_pk_only_*_X.ctl`. Each pk-only label differs from
    // the records on both sides, so a label taken one row early or late shows here.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,OCC\n\
                   1,0,.,1,1,100,1\n\
                   1,2,5.0,0,0,.,1\n\
                   1,4,.,2,1,.,2\n\
                   1,6,.,0,1,.,3\n\
                   1,8,5.0,0,0,.,4\n";
    let f = write_csv(csv);
    let subj = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap().subjects.remove(0);
    assert_eq!(subj.pk_only_times, vec![4.0, 6.0]);
    assert_eq!(subj.pk_only_occasions, vec![2, 3]);
    assert_eq!(subj.occasions, vec![1, 4]);
}

#[test]
fn test_a_nudged_pk_only_row_keeps_its_own_occasion() {
    // The #1810 tie pass moves an EVID=2 row listed before a co-timed dose one ULP down,
    // in place. Its label must stay with it, not take the dose's, and the labels after it
    // must stay aligned.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,OCC\n\
                   1,0,.,1,1,100,1\n\
                   1,4,.,2,1,.,2\n\
                   1,4,.,1,1,50,3\n\
                   1,6,.,2,1,.,4\n\
                   1,8,5.0,0,0,.,3\n";
    let f = write_csv(csv);
    let subj = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap().subjects.remove(0);
    assert_eq!(subj.pk_only_times, vec![4.0_f64.next_down(), 6.0]);
    assert_eq!(subj.pk_only_occasions, vec![2, 4]);
    assert_eq!(subj.dose_occasions, vec![1, 3]);
}

#[test]
fn test_missing_dv_obs_skipped_and_warned() {
    // Issue #258: an EVID=0 row with a missing DV and no MDV=1 must be
    // skipped (not scored as DV=0), and a single W_MISSING_DV warning fires.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n\
                   1,0,.,1,1,100,1\n\
                   1,1,5.0,0,0,.,1\n\
                   1,2,.,0,0,.,1\n\
                   1,3,7.0,0,0,.,1\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];

    // Only the two valid observations are scored; the missing-DV row at t=2
    // is skipped (no phantom 0.0 observation, no t=2 entry).
    assert_eq!(subj.observations, vec![5.0, 7.0]);
    assert_eq!(subj.obs_times, vec![1.0, 3.0]);

    // Exactly one summary warning, reporting a single skipped row.
    let warns: Vec<&String> =
        pop.warnings.iter().filter(|w| w.starts_with("W_MISSING_DV")).collect();
    assert_eq!(warns.len(), 1, "expected one W_MISSING_DV summary warning");
    assert!(warns[0].contains("1 observation row"), "got: {}", warns[0]);
}

#[test]
fn test_missing_dv_row_is_read_as_mdv1() {
    // #2368: the row `W_MISSING_DV` skips is read as MDV=1, and since #1809 an MDV=1 row is a
    // record that starts the clock and carries its own covariate and occasion. NONMEM, which
    // reads the cell as 0, keeps it as a record too. So both spellings of the leading t = 0
    // row give the same records, and only the warning tells them apart.
    let read = |mdv: u32| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,WT,OCC\n\
             1,0,.,0,{mdv},.,1,70,1\n\
             1,1,.,1,1,100,1,80,2\n\
             1,2,5.0,0,0,.,1,80,2\n"
        ));
        read_nonmem_csv(f.path(), Some(&["WT"][..]), Some("OCC")).unwrap()
    };
    let (skipped, kept) = (read(0), read(1));
    for s in [&skipped.subjects[0], &kept.subjects[0]] {
        assert_eq!((&s.pk_only_times, &s.obs_times), (&vec![0.0], &vec![2.0]));
        assert_eq!(s.pk_only_cov(0)["WT"], 70.0);
        assert_eq!(s.pk_only_occasions, vec![1]);
    }
    let warn = skipped
        .warnings
        .iter()
        .find(|w| w.starts_with("W_MISSING_DV"))
        .expect("the skipped row warns");
    // Every clause, so a reworded half of the message fails (#2943 review r1 row 3).
    for clause in [
        "they were skipped (not scored as DV=0) and read as MDV=1 rows, which are kept as records.",
        "Setting MDV=1 on intentionally-missing observations silences this.",
        "Otherwise, check for data errors.",
    ] {
        assert!(warn.contains(clause), "{clause}: {warn}");
    }
    assert!(
        !kept.warnings.iter().any(|w| w.starts_with("W_MISSING_DV")),
        "the message says MDV=1 silences it"
    );
}

#[test]
fn test_missing_dv_with_mdv1_no_warning() {
    // The same missing-DV row marked MDV=1 is the documented convention and
    // must NOT trigger the W_MISSING_DV warning (it's already handled).
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n\
                   1,0,.,1,1,100,1\n\
                   1,1,5.0,0,0,.,1\n\
                   1,2,.,0,1,.,1\n\
                   1,3,7.0,0,0,.,1\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.observations, vec![5.0, 7.0]);
    assert!(
        !pop.warnings.iter().any(|w| w.starts_with("W_MISSING_DV")),
        "MDV=1 missing-DV row should not warn"
    );
}

#[test]
fn test_cens_negative_one_preserved_and_missing_defaults_zero() {
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
                   1,0,.,1,1,100,1,.\n\
                   1,1,5.0,0,0,.,1,-1\n\
                   1,2,7.0,0,0,.,1,\n\
                   1,3,9.0,0,0,.,1,1\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];

    assert_eq!(subj.observations, vec![5.0, 7.0, 9.0]);
    assert_eq!(subj.cens, vec![-1, 0, 1]);
    assert!(subj.has_censored_observation());
    assert!(
        !pop.warnings.iter().any(|w| w.starts_with("W_CENS_UNEXPECTED")),
        "valid CENS values (-1/0/1) must not warn"
    );
}

#[test]
fn test_cens_unexpected_value_warns_once() {
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
                   1,0,.,1,1,100,1,0\n\
                   1,1,5.0,0,0,.,1,2\n\
                   1,2,7.0,0,0,.,1,3\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();

    // Value is preserved verbatim (no silent coercion in the reader)...
    assert_eq!(pop.subjects[0].cens, vec![2, 3]);
    // ...but the out-of-range flag is reported exactly once per subject.
    let n = pop.warnings.iter().filter(|w| w.starts_with("W_CENS_UNEXPECTED")).count();
    assert_eq!(n, 1, "expected one W_CENS_UNEXPECTED per subject");
}

#[test]
fn test_missing_dv_count_aggregates_across_subjects() {
    // Issue #258: the per-subject missing-DV counts are summed into ONE
    // population warning. Two subjects, one skipped row each → a single
    // W_MISSING_DV reporting two rows (plural), not two warnings.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n\
                   1,0,.,1,1,100,1\n\
                   1,1,.,0,0,.,1\n\
                   1,2,7.0,0,0,.,1\n\
                   2,0,.,1,1,100,1\n\
                   2,1,5.0,0,0,.,1\n\
                   2,2,.,0,0,.,1\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();

    // Each subject keeps only its single valid observation.
    assert_eq!(pop.subjects[0].observations, vec![7.0]);
    assert_eq!(pop.subjects[1].observations, vec![5.0]);

    let warns: Vec<&String> =
        pop.warnings.iter().filter(|w| w.starts_with("W_MISSING_DV")).collect();
    assert_eq!(warns.len(), 1, "expected one aggregated W_MISSING_DV");
    assert!(
        warns[0].contains("2 observation row"),
        "expected aggregated count of 2, got: {}",
        warns[0]
    );
}

#[test]
fn test_missing_dv_recognizes_na_nan_and_blank_sentinels() {
    // `is_missing_cell` treats `.`, `NA`/`na`, `NaN`/`nan`, and blank as
    // missing — all of these on a scored obs row must be skipped and counted,
    // not just the `.` sentinel exercised by the other tests.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n\
                   1,0,.,1,1,100,1\n\
                   1,1,NA,0,0,.,1\n\
                   1,2,nan,0,0,.,1\n\
                   1,3,,0,0,.,1\n\
                   1,4,6.0,0,0,.,1\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];

    // Only the single numeric observation survives.
    assert_eq!(subj.observations, vec![6.0]);
    assert_eq!(subj.obs_times, vec![4.0]);

    let warns: Vec<&String> =
        pop.warnings.iter().filter(|w| w.starts_with("W_MISSING_DV")).collect();
    assert_eq!(warns.len(), 1);
    assert!(
        warns[0].contains("3 observation row"),
        "expected 3 skipped (NA, nan, blank), got: {}",
        warns[0]
    );
}

#[test]
fn test_missing_dv_and_amt_not_dosed_warnings_coexist() {
    // The missing-DV summary (#258) and the dose-coverage summary (#262) are
    // independent population warnings and must both fire when a dataset trips
    // both: a missing-DV scored obs row AND a nonzero-AMT row that is not a
    // dose (EVID=2, MDV=1) so its AMT is ignored.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n\
                   1,0,.,1,1,100,1\n\
                   1,1,.,0,0,.,1\n\
                   1,2,5.0,0,0,.,1\n\
                   1,3,.,2,1,5000,1\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();

    assert_eq!(pop.subjects[0].observations, vec![5.0]);
    assert!(
        pop.warnings.iter().any(|w| w.starts_with("W_MISSING_DV")),
        "missing-DV warning should fire; warnings: {:?}",
        pop.warnings
    );
    assert!(
        pop.warnings.iter().any(|w| w.starts_with("W_AMT_NOT_DOSED")),
        "AMT-not-dosed warning should fire; warnings: {:?}",
        pop.warnings
    );
}

fn decl(name: &str, kind: CovariateKind) -> CovariateDecl {
    CovariateDecl { levels: None, name: name.to_string(), kind }
}

#[test]
fn test_covariate_table_one_row_per_input_record() {
    // 1 dose + 2 obs = 3 input rows → 3 table rows, including the dose row.
    let csv = "ID,TIME,DV,EVID,AMT,WT,SEX\n\
                   1,0,.,1,100,70,1\n\
                   1,1,5.0,0,.,70,1\n\
                   1,2,3.0,0,.,70,1\n";
    let f = write_csv(csv);
    let decls =
        vec![decl("WT", CovariateKind::Continuous), decl("SEX", CovariateKind::Categorical)];
    let (_pop, table) = read_nonmem_csv_with_covariates(f.path(), &decls, &[], None).unwrap();
    assert_eq!(table.names, vec!["WT", "SEX"]);
    assert_eq!(table.kinds, vec![CovariateKind::Continuous, CovariateKind::Categorical]);
    assert_eq!(table.rows.len(), 3);
    // Dose row preserved with EVID=1.
    assert_eq!(table.rows[0].evid, 1);
    assert_eq!(table.rows[0].time, 0.0);
    assert_eq!(table.rows[0].values, vec![70.0, 1.0]);
    assert_eq!(table.rows[1].evid, 0);
    assert_eq!(table.rows[2].time, 2.0);
}

#[test]
fn test_covariate_table_missing_value_is_nan() {
    let csv = "ID,TIME,DV,EVID,AMT,WT,SEX\n\
                   1,0,.,1,100,70,.\n\
                   1,1,5.0,0,.,,1\n";
    let f = write_csv(csv);
    let decls =
        vec![decl("WT", CovariateKind::Continuous), decl("SEX", CovariateKind::Categorical)];
    let (_pop, table) = read_nonmem_csv_with_covariates(f.path(), &decls, &[], None).unwrap();
    // Row 0: SEX is "." → NaN. Row 1: WT is blank → NaN.
    assert!(table.rows[0].values[1].is_nan());
    assert!(table.rows[1].values[0].is_nan());
    assert_eq!(table.rows[0].values[0], 70.0);
}

#[test]
fn test_covariate_strict_numeric_errors_on_non_numeric() {
    let csv = "ID,TIME,DV,EVID,AMT,WT,SEX\n\
                   1,0,.,1,100,70,M\n\
                   1,1,5.0,0,.,70,M\n";
    let f = write_csv(csv);
    let decls =
        vec![decl("WT", CovariateKind::Continuous), decl("SEX", CovariateKind::Categorical)];
    let err = read_nonmem_csv_with_covariates(f.path(), &decls, &[], None).unwrap_err();
    assert!(err.contains("non-numeric"), "got: {err}");
    assert!(err.contains("SEX"), "got: {err}");
}

#[test]
fn test_covariate_declared_column_missing_errors() {
    let csv = "ID,TIME,DV,EVID,AMT,WT\n\
                   1,0,.,1,100,70\n";
    let f = write_csv(csv);
    let decls =
        vec![decl("WT", CovariateKind::Continuous), decl("CRCL", CovariateKind::Continuous)];
    let err = read_nonmem_csv_with_covariates(f.path(), &decls, &[], None).unwrap_err();
    assert!(err.contains("not found"), "got: {err}");
    assert!(err.contains("CRCL"), "got: {err}");
}

#[test]
fn test_parse_evid_defaults_to_observation() {
    // A blank / missing / unparseable EVID cell is 0 (observation), NONMEM's
    // default.
    assert_eq!(parse_evid("1"), 1);
    assert_eq!(parse_evid("0"), 0);
    assert_eq!(parse_evid(""), 0);
    assert_eq!(parse_evid("."), 0);
    assert_eq!(parse_evid("NA"), 0);
    assert_eq!(parse_evid("x"), 0);
}

#[test]
fn test_parse_l2_id_accepts_integer_and_float_formats() {
    // Plain integer ids.
    assert_eq!(parse_l2_id("10"), Some(10));
    assert_eq!(parse_l2_id(" 11 "), Some(11));
    // #830: a pandas export float-formats the whole column when any row is
    // blank ("10.0"); a strict i64 parse would ungroup everything.
    assert_eq!(parse_l2_id("10.0"), Some(10));
    assert_eq!(parse_l2_id("11.0"), Some(11));
    // A genuinely non-integer value is left ungrouped, NOT rounded into a
    // group — silently mis-grouping would change the correlation pairing.
    assert_eq!(parse_l2_id("2.4"), None);
    assert_eq!(parse_l2_id("10.5"), None);
    // Out-of-range magnitude is rejected rather than saturated.
    assert_eq!(parse_l2_id("1e30"), None);
    // Blank / missing / non-finite / unparseable → ungrouped.
    assert_eq!(parse_l2_id(""), None);
    assert_eq!(parse_l2_id("."), None);
    assert_eq!(parse_l2_id("NA"), None);
    assert_eq!(parse_l2_id("NaN"), None);
    assert_eq!(parse_l2_id("x"), None);
}

#[test]
fn test_covtab_blank_evid_is_observation_not_dose() {
    // A blank EVID cell on an observation row must be EVID=0 in the covtab, as
    // it is in the population: both read the cell through `effective_evid`.
    let csv = "ID,TIME,DV,EVID,AMT,WT\n\
                   1,0,.,1,100,70\n\
                   1,1,5.0,,.,70\n";
    let f = write_csv(csv);
    let decls = vec![decl("WT", CovariateKind::Continuous)];
    let (_pop, table) = read_nonmem_csv_with_covariates(f.path(), &decls, &[], None).unwrap();
    assert_eq!(table.rows[0].evid, 1); // explicit dose row
    assert_eq!(table.rows[1].evid, 0); // blank EVID → observation
}

#[test]
fn test_absent_extra_covariate_excluded_from_covariate_names() {
    // A referenced-but-undeclared covariate passed in `extra` that is NOT a
    // real column must not appear in covariate_names — otherwise the fit's
    // E_MISSING_COVARIATE guard would be masked and it would silently read
    // as 0.0. (Regression test for the masking bug.)
    let csv = "ID,TIME,DV,EVID,AMT,WT,CRCL\n\
                   1,0,.,1,100,70,80\n\
                   1,1,5.0,0,.,70,80\n";
    let f = write_csv(csv);
    let decls = vec![decl("WT", CovariateKind::Continuous)];
    let extra = vec!["GHOST".to_string()]; // not a column in the CSV
    let (pop, table) = read_nonmem_csv_with_covariates(f.path(), &decls, &extra, None).unwrap();
    assert!(!pop.covariate_names.contains(&"GHOST".to_string()));
    assert!(pop.covariate_names.contains(&"WT".to_string()));
    // The table still reflects only declared columns.
    assert_eq!(table.names, vec!["WT"]);
}

#[test]
fn test_column_map_renames_canonical_roles() {
    // `[data]` remapping (#730): a dataset using TAFD/CONC headers is read
    // by mapping them to TIME/DV. Values land on the right roles and the
    // mapped headers do NOT leak into covariate auto-detection.
    let csv = "ID,TAFD,CONC,EVID,AMT,WT\n\
                   1,0,.,1,100,70\n\
                   1,1,5.0,0,.,70\n\
                   1,2,3.0,0,.,70\n";
    let f = write_csv(csv);
    let map =
        vec![("time".to_string(), "TAFD".to_string()), ("dv".to_string(), "CONC".to_string())];
    let pop = read_nonmem_csv_mapped(f.path(), None, None, &map).unwrap();
    let subj = &pop.subjects[0];
    assert_eq!(subj.obs_times, vec![1.0, 2.0]);
    assert_eq!(subj.observations, vec![5.0, 3.0]);
    // WT is still a covariate; the mapped headers are not.
    assert!(pop.covariate_names.contains(&"WT".to_string()));
    assert!(!pop.covariate_names.contains(&"TAFD".to_string()));
    assert!(!pop.covariate_names.contains(&"CONC".to_string()));
}

#[test]
fn test_column_map_is_case_insensitive_on_header() {
    // A lone header matches its all-lower spelling (`column_match`, #3530):
    // `time = tafd` finds a `TAFD` header.
    let csv = "ID,TAFD,DV,EVID,AMT\n\
                   1,0,.,1,100\n\
                   1,7,2.0,0,.\n";
    let f = write_csv(csv);
    let map = vec![("time".to_string(), "tafd".to_string())];
    let pop = read_nonmem_csv_mapped(f.path(), None, None, &map).unwrap();
    assert_eq!(pop.subjects[0].obs_times, vec![7.0]);
}

#[test]
fn test_column_map_missing_header_errors() {
    // Mapping a role to a header the dataset lacks is a hard error, not a
    // silent no-op (TIME would otherwise still be reported missing).
    let csv = "ID,TIME,DV,EVID,AMT\n\
                   1,0,.,1,100\n\
                   1,1,5.0,0,.\n";
    let f = write_csv(csv);
    let map = vec![("dv".to_string(), "CONC".to_string())];
    let err = read_nonmem_csv_mapped(f.path(), None, None, &map).unwrap_err();
    assert!(err.contains("mapped column `CONC`"), "{err}");
    assert!(err.contains("renamed to `dv`"), "{err}");
}

#[test]
fn test_column_map_conflicts_with_existing_canonical_column_errors() {
    // Dataset has BOTH a real TIME and a TAFD column; mapping TIME=TAFD is
    // ambiguous and must error rather than silently pick one.
    let csv = "ID,TIME,TAFD,DV,EVID,AMT\n\
                   1,0,0,.,1,100\n\
                   1,1,2,5.0,0,.\n";
    let f = write_csv(csv);
    let map = vec![("TIME".to_string(), "TAFD".to_string())];
    let err = read_nonmem_csv_mapped(f.path(), None, None, &map).unwrap_err();
    assert!(err.contains("already has a `TIME` column"), "{err}");
}

#[test]
fn test_column_map_renames_arbitrary_column() {
    // #742: a `[data]` target need not be a canonical role — an arbitrary
    // column can be renamed (e.g. a covariate). `weight` → `WT` and the new
    // name is the one that surfaces as a covariate.
    let csv = "ID,TIME,DV,EVID,AMT,weight\n\
                   1,0,.,1,100,70\n\
                   1,1,5.0,0,.,70\n";
    let f = write_csv(csv);
    let map = vec![("WT".to_string(), "weight".to_string())];
    let pop = read_nonmem_csv_mapped(f.path(), None, None, &map).unwrap();
    assert!(pop.covariate_names.contains(&"WT".to_string()));
    assert!(!pop.covariate_names.contains(&"weight".to_string()));
    assert_eq!(pop.subjects[0].covariates["WT"], 70.0);
}

#[test]
fn test_column_map_frees_renamed_away_column_for_role() {
    // #742: the dataset's raw `dv` is renamed aside to `ODV`, freeing the DV
    // role for the log-DV column `lndv`. Both renames must succeed — the old
    // `dv` no longer collides with the `DV` target because it is being
    // renamed away in the same block.
    let csv = "ID,TIME,dv,lndv,EVID,AMT\n\
                   1,0,.,.,1,100\n\
                   1,1,5.0,1.609,0,.\n";
    let f = write_csv(csv);
    let map = vec![("ODV".to_string(), "dv".to_string()), ("DV".to_string(), "lndv".to_string())];
    let pop = read_nonmem_csv_mapped(f.path(), None, None, &map).unwrap();
    let subj = &pop.subjects[0];
    // DV now carries the log-DV values.
    assert_eq!(subj.observations, vec![1.609]);
    // The raw DV survives as the `ODV` covariate.
    assert!(pop.covariate_names.contains(&"ODV".to_string()));
    assert_eq!(subj.covariates["ODV"], 5.0);
}

#[test]
fn test_column_map_target_collides_with_surviving_column_errors() {
    // #742 boundary: promoting `lndv` to DV without renaming the existing
    // `dv` away leaves two DV columns — ambiguous, so it must error.
    let csv = "ID,TIME,dv,lndv,EVID,AMT\n\
                   1,0,.,.,1,100\n\
                   1,1,5.0,1.609,0,.\n";
    let f = write_csv(csv);
    let map = vec![("DV".to_string(), "lndv".to_string())];
    let err = read_nonmem_csv_mapped(f.path(), None, None, &map).unwrap_err();
    assert!(err.contains("already has a `dv` column"), "{err}");
}

#[test]
fn test_column_map_conflicts_with_iov_column_errors() {
    // Mapping a role onto the header used as the IOV occasion column is a
    // clear error (renaming it would break the occasion lookup).
    let csv = "ID,TIME,DV,EVID,AMT,OCC\n\
                   1,0,.,1,100,1\n\
                   1,1,5.0,0,.,1\n";
    let f = write_csv(csv);
    let map = vec![("tentry".to_string(), "OCC".to_string())];
    let err = read_nonmem_csv_mapped(f.path(), None, Some("OCC"), &map).unwrap_err();
    assert!(err.contains("iov_column `OCC`"), "{err}");
}

#[test]
fn test_legacy_read_still_succeeds_with_non_numeric_covariate() {
    // The legacy auto-detect path must remain unchanged (no strict numeric
    // check): a non-numeric covariate column loads without erroring.
    let csv = "ID,TIME,DV,EVID,AMT,SEX\n\
                   1,0,.,1,100,M\n\
                   1,1,5.0,0,.,M\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(pop.covariate_names.contains(&"SEX".to_string()));
}

#[test]
fn test_tv_covariate_locf_handles_missing_intermediate() {
    // Missing CR values are filled forward (LOCF), matching NONMEM.
    let csv = "ID,TIME,DV,EVID,AMT,CR\n\
                   1,0,.,1,100,1.0\n\
                   1,1,5.0,0,.,.\n\
                   1,2,3.0,0,.,2.0\n\
                   1,3,2.0,0,.,.\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let subj = &pop.subjects[0];
    // Obs 0 (t=1, CR missing) → LOCF → 1.0.
    assert_eq!(subj.obs_covariates[0]["CR"], 1.0);
    // Obs 1 (t=2, CR=2.0) → 2.0.
    assert_eq!(subj.obs_covariates[1]["CR"], 2.0);
    // Obs 2 (t=3, CR missing) → LOCF → 2.0.
    assert_eq!(subj.obs_covariates[2]["CR"], 2.0);
}

#[test]
fn test_input_columns_preserves_full_header_order() {
    // input_columns must carry every column in original order and case,
    // including standard columns (ID, TIME, DV, …) that are excluded from
    // covariate_names, and IOV columns.
    let csv = "ID,TIME,DV,EVID,AMT,OCC,WT\n\
                   1,0,.,1,100,1,70\n\
                   1,1,5.0,0,.,1,70\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, Some("OCC")).unwrap();
    assert_eq!(pop.input_columns, vec!["ID", "TIME", "DV", "EVID", "AMT", "OCC", "WT"]);
    // Standard and IOV columns must not appear in covariate_names.
    assert_eq!(pop.covariate_names, vec!["WT"]);
}

#[test]
fn tte_aware_readers_route_through_gaussian_path_with_empty_tte_cmts() {
    // `read_nonmem_csv_routed` (used by api::read_population_for) carries the
    // TTE routing for [event_model] models, but its column-augmentation / union
    // lines are shared with the Gaussian path. With an empty tte_cmts set it
    // reads exactly like the Gaussian reader; drive it directly with both
    // covariate shapes to cover the augmentation / union / delegation lines.
    // (The cfg(survival) row-routing inside the impl is exercised by the
    // survival job, not here.)
    let no_tte = std::collections::HashSet::new();
    let csv = "ID,TIME,DV,EVID,AMT,WT,STUDY,AGE\n\
                   1,0,.,1,100,70,1,30\n\
                   1,1,5.0,0,.,70,1,30\n\
                   2,0,.,1,100,80,2,40\n\
                   2,1,4.0,0,.,80,2,40\n";
    let f = write_csv(csv);

    // filtered_tte: explicit covariate list, augmented by a filter that
    // references an out-of-list column (STUDY) — exercises the augmentation
    // branch; the filter then drops STUDY==2 (subject 2).
    let cols: &[&str] = &["WT"];
    let filter = SelectionFilter::from_opts(&["STUDY == 2".to_string()], &[], &[]).unwrap();
    let (pop, table_none) = read_nonmem_csv_routed(
        f.path(),
        Some(cols),
        None,
        &[],
        None,
        Some(&filter),
        &ObsRouting::tte_and_discrete(&no_tte, &HashSet::new()),
        &[],
    )
    .unwrap();
    assert!(table_none.is_none(), "no [covariates] declaration ⇒ no covariate table");
    assert_eq!(
        pop.subjects.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
        vec!["1"],
        "STUDY==2 subject should be filtered out via the augmented column"
    );

    // with_covariates_tte: declared WT + an undeclared `extra` (STUDY) + a
    // filter referencing a *third* column (AGE) — exercises BOTH the
    // extra-columns dedup loop and the filter-referenced-column merge, and
    // *validates* the merge: AGE==40 can only drop subject 2 if AGE was
    // actually pulled into the read union, so the assertion fails if the
    // merge regresses.
    let decls = vec![CovariateDecl {
        levels: None,
        name: "WT".to_string(),
        kind: CovariateKind::Continuous,
    }];
    let extra = ["STUDY".to_string()];
    let drop_age40 = SelectionFilter::from_opts(&["AGE == 40".to_string()], &[], &[]).unwrap();
    let (pop2, table) = read_nonmem_csv_routed(
        f.path(),
        None,
        Some(&decls),
        &extra,
        None,
        Some(&drop_age40),
        &ObsRouting::tte_and_discrete(&no_tte, &HashSet::new()),
        &[],
    )
    .unwrap();
    assert!(table.is_some(), "a [covariates] declaration ⇒ a covariate table");
    // Subject 2 (AGE=40) is dropped via the merged AGE column; subject 1 remains.
    assert_eq!(
        pop2.subjects.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
        vec!["1"],
        "AGE==40 must drop subject 2 — proving AGE was pulled into the read union"
    );
}

// ── Missing DV on the simulation path (#957) ─────────────────────────────
// `MissingDvPolicy::KeepAsDesign` reads a `DV = .` row as a design point (a
// sampling time whose observation has not been generated yet) instead of as a
// forgotten `MDV=1` (#258). The default `Skip` behaviour is unchanged; the two
// policies are asserted against the same CSV so a regression in either shows up
// as a diff between them.

/// The canonical simulation template: dosing plus sampling times, `DV = .`
/// everywhere because the DV is what the run is about to produce.
const SIM_TEMPLATE_CSV: &str = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
                                1,0,.,1,1.0,1,1\n\
                                1,0.25,.,0,.,1,0\n\
                                1,1,.,0,.,1,0\n\
                                1,4,.,0,.,1,0\n";

#[test]
fn keep_as_design_retains_missing_dv_rows_as_sampling_times() {
    let f = write_csv(SIM_TEMPLATE_CSV);
    let routing = ObsRouting::default().with_missing_dv(MissingDvPolicy::KeepAsDesign);
    let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
    let subj = &pop.subjects[0];

    assert_eq!(
        subj.obs_times,
        vec![0.25, 1.0, 4.0],
        "every sampling time of the template must survive"
    );
    assert_eq!(subj.doses.len(), 1, "the dose row is unaffected");
    assert!(
        subj.observations.iter().all(|v| v.is_nan()),
        "a design point carries a NaN placeholder, never a measured 0.0: {:?}",
        subj.observations
    );
    assert!(
        !pop.warnings.iter().any(|w| w.starts_with("W_MISSING_DV")),
        "nothing was skipped, so the skip warning must not fire: {:?}",
        pop.warnings
    );
}

#[test]
fn keep_as_design_reports_the_rows_it_kept() {
    // The rows are read either way, just differently — and either reading
    // changes how many rows the dataset contributes. Reporting only the `Skip`
    // side left a simulation off an observed dataset silently carrying rows the
    // fit had excluded (#957 review).
    let f = write_csv(SIM_TEMPLATE_CSV);
    let routing = ObsRouting::default().with_missing_dv(MissingDvPolicy::KeepAsDesign);
    let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
    let design: Vec<_> = pop.warnings.iter().filter(|w| w.starts_with("W_DESIGN_DV")).collect();
    assert_eq!(design.len(), 1, "exactly one summary: {:?}", pop.warnings);
    assert!(
        design[0].contains("3 observation row(s)"),
        "the count must be the rows kept as design points: {}",
        design[0]
    );
}

#[test]
fn keep_as_design_uses_the_registered_placeholder_state_code() {
    use crate::types::ObsRecord;
    // A `state_codes` table need not be 0-based — CTMM states are commonly coded
    // `1`/`2`. A hard `0` placeholder is then a code no `state_codes` lookup can
    // map to a generator index, so a mis-routed design population would score as
    // an out-of-range state instead of failing (#957 review). The reader writes
    // the endpoint's first declared code instead.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n\
                   1,1,.,0,0,.,3\n";
    let routing = ObsRouting {
        discrete: [3].into_iter().collect(),
        design_states: [(3usize, 1usize)].into_iter().collect(),
        ..Default::default()
    }
    .with_missing_dv(MissingDvPolicy::KeepAsDesign);
    let f = write_csv(csv);
    let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
    assert!(
        matches!(pop.subjects[0].obs_records[0], ObsRecord::DiscreteState { state: 1, cmt: 3, .. }),
        "got {:?}",
        pop.subjects[0].obs_records[0]
    );

    // An unregistered CMT keeps the `0` default (Binary is `{0,1}`; counts start
    // at 0), so the builder is opt-in per endpoint.
    let unregistered = ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() }
        .with_missing_dv(MissingDvPolicy::KeepAsDesign);
    let pop = read_nonmem_csv_filtered_routed(f.path(), &unregistered).unwrap();
    assert!(matches!(pop.subjects[0].obs_records[0], ObsRecord::DiscreteState { state: 0, .. }));
}

#[test]
fn skip_policy_still_drops_every_row_of_the_same_template() {
    // The fitting reading of the exact CSV above — unchanged by #957.
    let f = write_csv(SIM_TEMPLATE_CSV);
    let pop = read_nonmem_csv_filtered_routed(f.path(), &ObsRouting::default()).unwrap();
    assert!(pop.subjects[0].obs_times.is_empty(), "under Skip a DV-less template scores nothing");
    assert_eq!(
        pop.warnings.iter().filter(|w| w.starts_with("W_MISSING_DV")).count(),
        1,
        "…and says so exactly once: {:?}",
        pop.warnings
    );
}

#[test]
fn keep_as_design_still_excludes_mdv1_rows() {
    // MDV=1 is the user explicitly saying "this record is not an observation",
    // which is unambiguous on either path; only the *forgotten* MDV is reread.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
                   1,0,.,1,1.0,1,1\n\
                   1,0.25,.,0,.,1,1\n\
                   1,1,.,0,.,1,0\n";
    let f = write_csv(csv);
    let routing = ObsRouting::default().with_missing_dv(MissingDvPolicy::KeepAsDesign);
    let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
    assert_eq!(pop.subjects[0].obs_times, vec![1.0], "the MDV=1 sampling time stays excluded");
}

#[test]
fn keep_as_design_leaves_present_dvs_alone() {
    // A template that already carries values (the placeholder-number workaround
    // users resorted to) must read identically under both policies.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
                   1,0,.,1,1.0,1,1\n\
                   1,1,5.0,0,.,1,0\n\
                   1,4,7.0,0,.,1,0\n";
    let f = write_csv(csv);
    let keep = read_nonmem_csv_filtered_routed(
        f.path(),
        &ObsRouting::default().with_missing_dv(MissingDvPolicy::KeepAsDesign),
    )
    .unwrap();
    let skip = read_nonmem_csv_filtered_routed(f.path(), &ObsRouting::default()).unwrap();
    assert_eq!(keep.subjects[0].observations, vec![5.0, 7.0]);
    assert_eq!(keep.subjects[0].observations, skip.subjects[0].observations);
    assert_eq!(keep.subjects[0].obs_times, skip.subjects[0].obs_times);
}

#[test]
fn keep_as_design_places_integer_endpoint_rows_with_a_zero_placeholder() {
    use crate::types::ObsRecord;
    // Discrete-state and count endpoints route to `obs_records`; their design
    // rows need the same treatment, with an integer placeholder (`NaN` is not a
    // state index) that the simulated outcome replaces.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n\
                   1,1,.,0,0,.,3\n\
                   1,2,.,0,0,.,4\n";
    let routing = ObsRouting {
        discrete: [3].into_iter().collect(),
        count: [4].into_iter().collect(),
        ..Default::default()
    }
    .with_missing_dv(MissingDvPolicy::KeepAsDesign);
    let f = write_csv(csv);
    let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
    let recs = &pop.subjects[0].obs_records;
    assert_eq!(recs.len(), 2, "both design rows are kept: {recs:?}");
    assert!(
        matches!(recs[0], ObsRecord::DiscreteState { state: 0, cmt: 3, .. }),
        "got {:?}",
        recs[0]
    );
    assert!(matches!(recs[1], ObsRecord::Count { count: 0, cmt: 4, .. }), "got {:?}", recs[1]);

    // Under the fitting policy the same rows are still skipped and counted.
    let skipped = read_nonmem_csv_filtered_routed(
        f.path(),
        &ObsRouting {
            discrete: [3].into_iter().collect(),
            count: [4].into_iter().collect(),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(skipped.subjects[0].obs_records.is_empty());
    assert!(skipped.warnings.iter().any(|w| w.starts_with("W_MISSING_DV")));
}

#[test]
fn keep_as_design_still_rejects_an_out_of_range_integer_dv() {
    // Only a *missing* DV becomes a placeholder — a present but invalid integer
    // DV is still the user's data error, on either policy.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT\n\
                   1,1,-2,0,0,.,4\n";
    let routing = ObsRouting { count: [4].into_iter().collect(), ..Default::default() }
        .with_missing_dv(MissingDvPolicy::KeepAsDesign);
    let f = write_csv(csv);
    let err = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap_err();
    assert!(err.contains("out-of-range DV"), "{err}");
}

/// The invariant `api::validation::check_endpoint_routing` (#1199) stands on: a
/// routed CMT never reaches the Gaussian grid. With no routing every event row is
/// a Gaussian observation on its CMT; with the CMT routed, every one of them is an
/// `obs_records` entry and none is in `obs_cmts`. If a reader change ever blurs
/// this, the `E_ENDPOINT_UNROUTED` guard goes blind — this is the test that says so.
#[cfg(feature = "survival")]
#[test]
fn routed_reader_never_places_an_endpoint_cmt_in_the_gaussian_grid() {
    use std::collections::HashSet;
    let path =
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/pktte_joint.csv"));
    let read = |routing: &ObsRouting| -> (usize, usize) {
        let (pop, _) = read_nonmem_csv_routed(path, None, None, &[], None, None, routing, &[])
            .expect("fixture reads");
        let events: usize = pop.subjects.iter().map(|s| s.obs_records.len()).sum();
        let gaussian_on_3: usize =
            pop.subjects.iter().map(|s| s.obs_cmts.iter().filter(|&&c| c == 3).count()).sum();
        (events, gaussian_on_3)
    };
    let (ev_unrouted, g3_unrouted) = read(&ObsRouting::default());
    let tte: HashSet<usize> = [3].into_iter().collect();
    let (ev_routed, g3_routed) = read(&ObsRouting::tte_and_discrete(&tte, &HashSet::new()));

    assert!(g3_unrouted > 0, "the fixture has event rows on CMT 3");
    assert_eq!(ev_unrouted, 0, "no routing ⇒ no event records");
    assert_eq!(g3_routed, 0, "routed ⇒ CMT 3 is never a Gaussian observation");
    assert_eq!(
        ev_routed, g3_unrouted,
        "every CMT-3 row moves from the Gaussian grid to obs_records, none is lost"
    );
}

/// #2569: the trailing right-censored rows are flushed in the order of each CMT's
/// *last* DV=0 row in the file — not hash order, not CMT order. CMT 3 is pended at
/// t=5 (ahead of 4 and 2) and re-pended at t=10 (behind them), so the flush must read
/// 4, 2, 3: a `swap_remove` in `take_tte_pending` would move 2 into 3's old slot and
/// give 2, 4, 3, and a CMT sort gives 2, 3, 4. The t=5 row is flushed mid-subject
/// when CMT 3 re-pends. Read 30 times, since a hash-order flush can land right by luck.
#[cfg(feature = "survival")]
#[test]
fn trailing_censored_tte_rows_flush_in_file_row_order() {
    use crate::types::{EventType, ObsRecord};
    use std::collections::HashSet;
    let mut f = NamedTempFile::new().expect("tempfile");
    write!(f, "ID,TIME,DV,EVID,CMT\n1,5,0,0,3\n1,10,0,0,4\n1,10,0,0,2\n1,10,0,0,3\n")
        .expect("write csv");
    let tte: HashSet<usize> = [2, 3, 4].into_iter().collect();
    let routing = ObsRouting::tte_and_discrete(&tte, &HashSet::new());
    for read in 0..30 {
        let (pop, _) = read_nonmem_csv_routed(f.path(), None, None, &[], None, None, &routing, &[])
            .expect("fixture reads");
        let got: Vec<(usize, f64)> = pop.subjects[0]
            .obs_records
            .iter()
            .map(|r| match r {
                ObsRecord::Event { cmt, time, event_type: EventType::RightCensored, .. } => {
                    (*cmt, *time)
                }
                other => panic!("expected a right-censored Event, got {other:?}"),
            })
            .collect();
        assert_eq!(
            got,
            vec![(3, 5.0), (4, 10.0), (2, 10.0), (3, 10.0)],
            "read {read}: trailing censored records must follow each CMT's last DV=0 row"
        );
    }
}

/// A DV=2 right bound takes only its *own* CMT's pending DV=0 row: with a DV=0
/// pending on CMT 3 alone, a DV=2 on CMT 2 has no left bound and is an error naming
/// CMT 2. A `take_tte_pending` that ignored the CMT would pair it with CMT 3's row
/// and silently read an interval-censored event on the wrong cause.
#[cfg(feature = "survival")]
#[test]
fn interval_right_bound_without_its_own_cmt_left_bound_is_rejected() {
    use std::collections::HashSet;
    let mut f = NamedTempFile::new().expect("tempfile");
    write!(f, "ID,TIME,DV,EVID,CMT\n1,5,0,0,3\n1,10,2,0,2\n").expect("write csv");
    let tte: HashSet<usize> = [2, 3].into_iter().collect();
    let routing = ObsRouting::tte_and_discrete(&tte, &HashSet::new());
    let err = read_nonmem_csv_routed(f.path(), None, None, &[], None, None, &routing, &[])
        .expect_err("a DV=2 with no DV=0 on its own CMT must be rejected");
    assert!(
        err.contains("DV=2 row at TIME=10 on CMT=2")
            && err.contains("not preceded by a DV=0 row on the same CMT"),
        "error must name the orphan DV=2 row and its CMT, got: {err}"
    );
}

/// The discrete half of the same invariant: a CMT in the `discrete` routing set
/// (binary / CTMM) never reaches the Gaussian grid either — the `integer_kind` arm
/// precedes the Gaussian push, and `ObsRouting::validate` forbids a CMT in two sets.
#[cfg(feature = "survival")]
#[test]
fn routed_reader_never_places_a_discrete_endpoint_cmt_in_the_gaussian_grid() {
    use std::collections::HashSet;
    let path = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/binary_logistic.csv"
    ));
    let read = |routing: &ObsRouting| -> (usize, usize) {
        let (pop, _) = read_nonmem_csv_routed(path, None, None, &[], None, None, routing, &[])
            .expect("fixture reads");
        let records: usize = pop.subjects.iter().map(|s| s.obs_records.len()).sum();
        let gaussian_on_3: usize =
            pop.subjects.iter().map(|s| s.obs_cmts.iter().filter(|&&c| c == 3).count()).sum();
        (records, gaussian_on_3)
    };
    let (rec_unrouted, g3_unrouted) = read(&ObsRouting::default());
    let discrete: HashSet<usize> = [3].into_iter().collect();
    let (rec_routed, g3_routed) = read(&ObsRouting::tte_and_discrete(&HashSet::new(), &discrete));

    assert!(g3_unrouted > 0, "the fixture has binary rows on CMT 3");
    assert_eq!(rec_unrouted, 0, "no routing ⇒ no discrete records");
    assert_eq!(g3_routed, 0, "routed ⇒ CMT 3 is never a Gaussian observation");
    assert_eq!(
        rec_routed, g3_unrouted,
        "every CMT-3 row moves from the Gaussian grid to obs_records, none is lost"
    );
}

// ── #1009: the compartment the reader chooses when the dataset does not say ──
// Three sites used to spell the fallback `.unwrap_or(1)` by hand, and a
// float-formatted cell (`"2.0"`) fell through all three and silently dosed
// compartment 1. `parse_cmt_cell` is now the single reader of the cell, and every
// row the reader has to choose for is counted into one `W_CMT_DEFAULTED` summary.

#[test]
fn float_formatted_cmt_cell_reads_as_its_integer() {
    // T1a. The #830 `L2` bug in a second column: pandas float-formats a whole
    // integer column once any cell in it is blank, so `2.0` is how a real export
    // spells compartment 2. Before the fix `parse::<usize>()` failed on it and
    // the dose landed in compartment 1 with no warning at all.
    //
    // Neither cell may be compartment **1**, and they must differ from each other.
    // The first draft wrote `1.0` on the observation row and asserted
    // `obs_cmts == [1]` — which the *broken* reader also produces, because the
    // strict parse fails and `.unwrap_or(1)` lands on the same answer. Mutating
    // the observation site alone left that assertion green, so the obs half of
    // the fix was untested by the test written for it. Distinct non-1 values also
    // mean a site-swap (obs reading the dose's cell, or vice versa) cannot pass.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
               1,0,.,1,100,2.0,1\n\
               1,1,5.0,0,.,3.0,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert_eq!(
        pop.subjects[0].doses[0].cmt_1based(),
        2,
        "`2.0` is compartment 2, not the compartment-1 fallback"
    );
    assert_eq!(pop.subjects[0].obs_cmts, vec![3], "`3.0` is compartment 3");
    // A cell the reader could read is not a cell it chose.
    assert!(
        !pop.warnings.iter().any(|w| w.contains("W_CMT_DEFAULTED")),
        "a readable float cell must not be reported as defaulted, got {:?}",
        pop.warnings
    );
}

#[test]
fn missing_and_unparseable_cmt_cells_default_to_1_and_are_counted() {
    // T1b. With the column present, the summary separates the two causes and
    // quotes the offending spellings — `-1` (NONMEM's observation off-switch),
    // `2.5` (genuinely fractional, which must NOT be rounded to 2) and `x`.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
               1,0,.,1,100,.,1\n\
               1,1,.,1,100,,1\n\
               1,2,.,1,100,NA,1\n\
               1,3,.,1,100,-1.5,1\n\
               1,4,.,1,100,2.5,1\n\
               1,5,.,1,100,x,1\n\
               1,6,5.0,0,.,1,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    // All six defaulted to compartment 1 — `2.5` included, which a rounding parse
    // would have sent to 2.
    assert_eq!(
        pop.subjects[0].doses.iter().map(|d| d.cmt_1based()).collect::<Vec<_>>(),
        vec![1; 6]
    );
    let w = pop
        .warnings
        .iter()
        .find(|w| w.starts_with("W_CMT_DEFAULTED"))
        .unwrap_or_else(|| panic!("no W_CMT_DEFAULTED in {:?}", pop.warnings));
    assert!(
        w.contains("3 row(s) had a missing CMT cell"),
        "missing-cell count must be 3 (`.`, blank, `NA`), got: {w}"
    );
    assert!(
        w.contains("3 row(s) had a CMT cell that is not a compartment index"),
        "unparseable count must be 3 (`-1.5`, `2.5`, `x`), got: {w}"
    );
    for quoted in ["\"-1.5\"", "\"2.5\"", "\"x\""] {
        assert!(w.contains(quoted), "summary must quote {quoted}, got: {w}");
    }
    assert!(
        w.contains("6 dose row(s) and 0 observation row(s)"),
        "row split must be 6 dose / 0 obs, got: {w}"
    );
    // The column IS present, so the absent-column wording must not appear: the
    // two causes are reported by different clauses and T1c pins the other one.
    assert!(
        !w.contains("no CMT column"),
        "a present column must not be reported as absent, got: {w}"
    );
}

#[test]
fn absent_cmt_column_warns_once_with_dose_and_obs_counts() {
    // T1c. The absent-column case, with a decoy `COMPT` header — the misspelling
    // the issue was filed from. The per-row cause counters cannot tell an absent
    // column from a column of missing cells (there is no cell to classify), so
    // the summary reads `cmt_col` directly; this pins that wording.
    let csv = "ID,TIME,DV,EVID,AMT,COMPT,MDV\n\
               1,0,.,1,100,2,1\n\
               1,1,5.0,0,.,1,0\n\
               1,2,4.0,0,.,1,0\n\
               2,0,.,1,100,2,1\n\
               2,1,6.0,0,.,1,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let hits: Vec<&String> =
        pop.warnings.iter().filter(|w| w.starts_with("W_CMT_DEFAULTED")).collect();
    assert_eq!(hits.len(), 1, "one summary, not one per row: {hits:?}");
    let w = hits[0];
    assert!(w.contains("the dataset has no CMT column"), "must name the absent column, got: {w}");
    assert!(
        w.contains("2 dose row(s) and 3 observation row(s)"),
        "counts must sum across subjects (2 doses, 3 obs), got: {w}"
    );
    // The remedy has to be actionable: both spellings of the fix, and the way to
    // silence it deliberately.
    assert!(w.contains("ordered like the model's compartments"), "{w}");
    assert!(w.contains("CMT = <header>"), "{w}");
    assert!(w.contains("CMT=1"), "{w}");
    // The reader is model-blind, so one message reaches every model class this
    // warning is shown to — and after review round 3 that includes analytical `pk`
    // models. It must therefore not name anything only an `[odes]` model has. The
    // earlier text said "ordered like the model's `states = [...]`" and blamed a
    // NONMEM `DEFDOSE` that is not the first state; measured on
    // `examples/schnider.ferx` (a `pk three_cpt_iv`, no `[odes]` block anywhere) that
    // advice named a block the model does not have, and the DEFDOSE rationale is
    // false there — ADVAN11's DEFDOSE *is* compartment 1.
    for odes_only in ["states = [...]", "DEFDOSE"] {
        assert!(
            !w.contains(odes_only),
            "the message reaches analytical models too, so it must not name \
             `{odes_only}`: {w}"
        );
    }
    // The decoy column is not a CMT column: its `2` must not have been read.
    assert_eq!(pop.subjects[0].doses[0].cmt_1based(), 1);
}

#[test]
fn explicit_integer_cmt_column_including_zero_warns_nothing() {
    // T1d, control. A literal `CMT=0` is NONMEM's own "default compartment"
    // spelling and `check_dose_compartments` accepts it for a bolus; counting it
    // as defaulted would warn on `nonmem_anchor/dose_cmt_ss_cmt0.csv`. The
    // reader reports what the *dataset* did not say, and this one said 0.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
               1,0,.,1,100,0,1\n\
               1,1,.,1,100,2,1\n\
               1,2,5.0,0,.,1,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert!(
        !pop.warnings.iter().any(|w| w.contains("W_CMT_DEFAULTED")),
        "an explicit CMT column (0 included) is not a default, got {:?}",
        pop.warnings
    );
    // `0` still resolves to compartment 1 downstream (#912); that convention is
    // untouched here — only whether it is *reported* was at stake.
    assert_eq!(pop.subjects[0].doses[0].cmt_1based(), 1);
    assert_eq!(pop.subjects[0].doses[1].cmt_1based(), 2);
}

#[test]
fn filter_context_cmt_resolves_like_the_dose_site() {
    // T1e. The `[data]` selection filter built its `RowContext.cmt` with a bare
    // `parse::<usize>()` falling back to 0, which maps both `.` and `2.0` to **0**
    // — so `ignore = CMT == 1` failed to drop a dotted row the dose arm assigns to
    // compartment 1. One resolver now serves both, so the filter sees the
    // compartment the row is actually given.
    // The ignore clause is narrowed to dose rows (`EVID == 1 && CMT == 1`) so a
    // dotted *observation* survives — without a surviving defaulted row the warning never
    // fires at all and any assertion about its wording passes by absence. The
    // first revision of this test had that shape: it asserted
    // `!contains("no CMT column")` on a population that emitted no warning
    // whatsoever, so it survived deleting the entire summary block.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
               1,0,.,1,100,2.0,1\n\
               1,1,.,1,50,.,1\n\
               1,2,5.0,0,.,.,0\n";
    let f = write_csv(csv);
    let filter = SelectionFilter::from_opts(&["EVID == 1 && CMT == 1".to_string()], &[], &[])
        .unwrap_or_else(|e| panic!("filter: {e}"));
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &filter).unwrap();
    let cmts: Vec<usize> = pop.subjects[0].doses.iter().map(|d| d.cmt_1based()).collect();
    assert_eq!(
        cmts,
        vec![2],
        "the dotted dose resolves to 1 and is ignored; the `2.0` dose is compartment 2 and stays"
    );
    // The surviving dotted *observation* is a defaulted row, so the summary does
    // fire — and because the column is present it must use the cell wording, not
    // the absent-column one. Both halves are now load-bearing.
    let w = pop.warnings.iter().find(|w| w.starts_with("W_CMT_DEFAULTED")).unwrap_or_else(|| {
        panic!(
            "the surviving dotted observation must be reported, else the wording \
                 assertion below is vacuous; got {:?}",
            pop.warnings
        )
    });
    assert!(
        w.contains("0 dose row(s) and 1 observation row(s)"),
        "the excluded dose row is not counted, the kept observation is: {w}"
    );
    assert!(
        !w.contains("no CMT column"),
        "the column is present, so the cause must be the cell one: {w}"
    );
}

#[test]
fn cmt_less_dataset_routes_addl_and_evid_3_4_consistently() {
    // Review follow-up: with no `CMT` column, do the *other* dose-bearing record
    // kinds still work — ADDL expansion, EVID=4 (reset + dose), EVID=3 (pure
    // reset)? They share one resolver with the plain dose row, so the answer
    // should be yes, but "should" is not a measurement and the counting site moved
    // during this review round.
    //
    // Two properties, and they are different: every dose the reader *produces*
    // lands in compartment 1 (routing), while the summary counts dose **rows**
    // (reporting). ADDL is exactly where those two numbers diverge.
    let csv = "ID,TIME,DV,EVID,AMT,MDV,II,ADDL\n\
               1,0,.,1,100,1,12,3\n\
               1,1,5.0,0,.,0,0,0\n\
               1,48,.,3,0,1,0,0\n\
               1,48,.,4,100,1,0,0\n\
               1,49,6.0,0,.,0,0,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let s = &pop.subjects[0];

    // Routing: 1 primary + 3 ADDL + 1 EVID=4 dose = 5 doses, all compartment 1.
    // A single mis-routed expansion would show up as a stray value here.
    assert_eq!(
        s.doses.iter().map(|d| d.cmt_1based()).collect::<Vec<_>>(),
        vec![1; 5],
        "every dose — ADDL expansions and the EVID=4 dose included — defaults alike"
    );
    // EVID=3 is a pure reset: it is neither dose nor observation, so it must not
    // be counted as a compartment the reader chose.
    assert_eq!(s.reset_times.len(), 2, "EVID=3 and EVID=4 both reset");

    let w = pop
        .warnings
        .iter()
        .find(|w| w.starts_with("W_CMT_DEFAULTED"))
        .unwrap_or_else(|| panic!("no W_CMT_DEFAULTED in {:?}", pop.warnings));
    // Reporting: 2 dose *rows* (the ADDL parent and the EVID=4 row), but 5 dose
    // *events*, because the parent carries `ADDL = 3`. Both numbers appear: the
    // row count is how many cells to fix, the event count how much drug reached
    // the guessed compartment. The EVID=3 reset is absent from both.
    assert!(
        w.contains("2 dose row(s) (5 doses after ADDL expansion) and 2 observation row(s)"),
        "the row count and the ADDL-expanded dose count must both appear: {w}"
    );
}

#[test]
fn addl_expansion_note_is_absent_when_no_row_expands() {
    // Control for the clause above: it must be a straddle, not decoration. With no
    // ADDL column the event count equals the row count, and the parenthetical is
    // suppressed entirely — otherwise every message would carry a redundant
    // "(1 doses after ADDL expansion)".
    let csv = "ID,TIME,DV,EVID,AMT,MDV\n\
               1,0,.,1,100,1\n\
               1,1,5.0,0,.,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let w = pop
        .warnings
        .iter()
        .find(|w| w.starts_with("W_CMT_DEFAULTED"))
        .unwrap_or_else(|| panic!("no W_CMT_DEFAULTED in {:?}", pop.warnings));
    assert!(
        w.contains("1 dose row(s) and 1 observation row(s)"),
        "unexpanded rows read plainly: {w}"
    );
    assert!(!w.contains("ADDL"), "no ADDL note when nothing expanded: {w}");
}

#[test]
fn negative_zero_is_reported_like_every_other_negative() {
    // Review finding. `(0.0..=usize::MAX as f64).contains(&-0.0)` is `true` (IEEE
    // `-0.0 == 0.0`) and `(-0.0f64) as usize` is `0`, so `-0` used to read as
    // compartment 0 — the *default dose compartment*, silently accepted — while
    // `-1.5` one row below was reported. The straddle is the point: all three
    // spellings are negative, so all three must be reported alike — while the
    // literal `0` on row four must **not** be, even though it doses the same
    // compartment they do. `CMT=0` is NONMEM's default dose compartment and
    // resolves to 1 (#899, `DoseEvent::cmt_1based`), so the two cases are
    // indistinguishable downstream and only the *report* separates them: the
    // reader says what it had to guess at, and `0` was authored. Without this row
    // the comment named a control the fixture did not contain (review round 2).
    let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
               1,0,.,1,100,-0,1\n\
               1,1,.,1,100,-0.0,1\n\
               1,2,.,1,100,-1.5,1\n\
               1,3,.,1,100,0,1\n\
               1,4,5.0,0,.,1,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let w = pop
        .warnings
        .iter()
        .find(|w| w.starts_with("W_CMT_DEFAULTED"))
        .unwrap_or_else(|| panic!("no W_CMT_DEFAULTED in {:?}", pop.warnings));
    assert!(
        w.contains("3 row(s) had a CMT cell that is not a compartment index"),
        "all three negatives are reported, `-0` included: {w}"
    );
    for quoted in ["\"-0\"", "\"-0.0\"", "\"-1.5\""] {
        assert!(w.contains(quoted), "must quote {quoted}: {w}");
    }
    assert!(
        !w.contains("\"0\""),
        "the authored `0` is NONMEM's default dose compartment, not a guess: {w}"
    );
    assert_eq!(
        pop.subjects[0].doses.iter().map(|d| d.cmt_1based()).collect::<Vec<_>>(),
        vec![1; 4],
        "all four dose compartment 1 — which is why only the report distinguishes them"
    );
}

#[test]
fn a_capped_example_list_says_it_was_capped() {
    // Five distinct unreadable spellings, three retained. Without the ellipsis the
    // message reads `5 row(s) … ("a", "b", "c")`, presenting three spellings as if
    // they were all five — a count and a list that contradict each other.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
               1,0,.,1,100,aa,1\n\
               1,1,.,1,100,bb,1\n\
               1,2,.,1,100,cc,1\n\
               1,3,.,1,100,dd,1\n\
               1,4,.,1,100,ee,1\n\
               1,5,5.0,0,.,1,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let w = pop
        .warnings
        .iter()
        .find(|w| w.starts_with("W_CMT_DEFAULTED"))
        .unwrap_or_else(|| panic!("no W_CMT_DEFAULTED in {:?}", pop.warnings));
    assert!(w.contains("5 row(s) had a CMT cell"), "{w}");
    assert!(
        w.contains("\"aa\", \"bb\", \"cc\", …"),
        "three examples then an ellipsis, so the list is not read as exhaustive: {w}"
    );
    // Straddle: the exactly-three case must NOT carry the ellipsis.
    let csv3 = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
                1,0,.,1,100,aa,1\n\
                1,1,.,1,100,bb,1\n\
                1,2,.,1,100,cc,1\n\
                1,3,5.0,0,.,1,0\n";
    let f3 = write_csv(csv3);
    let pop3 = read_nonmem_csv(f3.path(), None, None).unwrap();
    let w3 = pop3.warnings.iter().find(|w| w.starts_with("W_CMT_DEFAULTED")).unwrap();
    assert!(
        w3.contains("\"aa\", \"bb\", \"cc\"") && !w3.contains('…'),
        "a complete list must not claim to be truncated: {w3}"
    );
}

#[test]
fn a_long_or_quoted_example_cell_is_truncated_and_escaped() {
    // The cell is arbitrary user text that reaches `FitResult.warnings`, the fit
    // YAML and the check report. A mis-mapped free-text column would otherwise put
    // a whole sentence in each, and a cell containing `"` would produce `"a"b"`.
    let long = "x".repeat(60);
    // Row three carries U+2028 LINE SEPARATOR. `char::is_control()` is the Cc
    // category only, so U+2028 passes that test — and this string lands in a
    // one-line warning and in the fit YAML, either of which a line break would
    // split (review round 2, nit 9).
    //
    // Exactly `MAX_CMT_EXAMPLES` distinct spellings: a fourth would be withheld and
    // the assertion about it would pass for the wrong reason.
    let csv = format!(
        "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
         1,0,.,1,100,{long},1\n\
         1,1,.,1,100,a\"b,1\n\
         1,2,.,1,100,p\u{2028}q,1\n\
         1,3,5.0,0,.,1,0\n"
    );
    let f = write_csv(&csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let w = pop
        .warnings
        .iter()
        .find(|w| w.starts_with("W_CMT_DEFAULTED"))
        .unwrap_or_else(|| panic!("no W_CMT_DEFAULTED in {:?}", pop.warnings));
    assert!(!w.contains(&long), "the full 60-char cell must not reach the warning: {w}");
    assert!(
        w.contains(&format!("{}…", "x".repeat(24))),
        "truncated at 24 chars with an ellipsis: {w}"
    );
    assert!(!w.contains("a\"b"), "an embedded quote must not survive verbatim: {w}");
    // The standalone `!w.contains('\u{2028}')` that used to sit here was deleted: the
    // loop below already rejects that character, and two gates excluding the same
    // input are a test hole rather than belt-and-braces — deleting either left the
    // suite green, so neither could fail alone (AGENTS.md, "two redundant gates cover
    // for each other").
    assert!(
        w.contains("p\u{fffd}q"),
        "it is replaced in place rather than dropped, so the cell stays recognisable: {w}"
    );
    // The property the escaping exists for: no character that breaks a line survives
    // into the message. Asserted over the character set rather than via
    // `w.lines().count()`, which cannot observe this fix at all — `str::lines` splits
    // on `\n` only, so a raw U+2028 leaves the count at 1 and that assertion is green
    // with or without the arm it was written to guard (review round 3).
    for bad in ['\n', '\r', '\u{2028}', '\u{2029}', '\u{85}'] {
        assert!(
            !w.contains(bad),
            "a line-breaking character U+{:04X} reached the warning: {w:?}",
            bad as u32
        );
    }
}

#[test]
fn a_row_shorter_than_its_header_is_a_missing_cell_not_an_absent_column() {
    // The reader is `.flexible(true)`, so a ragged row is accepted and never
    // padded. `row.get(cmt_col)` is then `None` on a dataset that *does* declare
    // CMT. Treating that as `NoColumn` left both cause counters at zero while the
    // summary picked its clause from `cmt_col.is_some()`, so the message came out
    // as `W_CMT_DEFAULTED: , so 1 dose row(s) …` — an empty cause clause. The two
    // sources of "why" must agree.
    let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
               1,0,.,1,100\n\
               1,1,5.0,0,.,2,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    let w = pop
        .warnings
        .iter()
        .find(|w| w.starts_with("W_CMT_DEFAULTED"))
        .unwrap_or_else(|| panic!("no W_CMT_DEFAULTED in {:?}", pop.warnings));
    assert!(w.contains("1 row(s) had a missing CMT cell"), "a short row is a missing cell: {w}");
    assert!(!w.contains("no CMT column"), "the header does declare CMT: {w}");
    // The bug this pins is a *malformed* message, so assert its shape directly:
    // no empty cause clause between the code and the counts.
    assert!(!w.contains("W_CMT_DEFAULTED: ,"), "empty cause clause: {w}");
    assert_eq!(pop.subjects[0].doses[0].cmt_1based(), 1);
}

#[test]
fn emitted_cmt_defaulted_message_classifies_as_data_quality() {
    // T1g. Classified against the string the reader *actually builds*, not a
    // paraphrase: `classify_warning` is a long else-if chain of substring arms,
    // and the summary quotes user cell text, so the only honest guard is to feed
    // it the real message. Both spellings — absent column and bad cells — since
    // they are different sentences.
    let absent = write_csv(
        "ID,TIME,DV,EVID,AMT,MDV\n\
         1,0,.,1,100,1\n\
         1,1,5.0,0,.,0\n",
    );
    let cells = write_csv(
        "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
         1,0,.,1,100,.,1\n\
         1,1,.,1,100,-1.5,1\n\
         1,2,5.0,0,.,1,0\n",
    );
    for f in [&absent, &cells] {
        let pop = read_nonmem_csv(f.path(), None, None).unwrap();
        let w = pop
            .warnings
            .iter()
            .find(|w| w.starts_with("W_CMT_DEFAULTED"))
            .unwrap_or_else(|| panic!("no W_CMT_DEFAULTED in {:?}", pop.warnings));
        let classified = crate::types::classify_warning(w);
        assert_eq!(classified.severity, crate::types::WarningSeverity::Warning, "message was: {w}");
        assert_eq!(
            classified.category.as_str(),
            "data_quality",
            "the emitted message must reach the DataQuality arm, not an earlier \
             prose arm or the `general` fallback; message was: {w}"
        );
    }
}

/// Review round 2, finding 4: the observation count's *move* was untested.
///
/// The count used to sit before the endpoint branch behind
/// `!skip_missing_dv || routing.tte.contains(&cmt)`; it now sits after all four
/// arms, so "reaching this line" *is* "the row became an observation". The only
/// behavioural difference between the two placements is a TTE row that the
/// `TENTRY > TIME` guard drops as malformed — the old guard's `routing.tte`
/// disjunct deliberately kept such a row, the new placement cannot. No fixture had
/// a defaulted CMT on one, so the mutation that puts the count back survived the
/// whole suite while this PR's own mutation table claimed it killed five tests.
///
/// The straddle is the point: the same two rows, differing only in `TENTRY`, must
/// give different counts. Either half alone passes for an implementation that
/// counts every `EVID=0` row.
#[cfg(feature = "survival")]
#[test]
fn a_tte_row_dropped_for_entry_after_event_is_not_counted_as_an_observation() {
    use std::collections::HashSet;
    let tte: HashSet<usize> = [1].into_iter().collect();
    let routing = ObsRouting::tte_and_discrete(&tte, &HashSet::new());

    // `x` is unparseable, so every row defaults to compartment 1 *and* is reported.
    let read = |tentry_first: &str| -> String {
        let csv = format!(
            "ID,TIME,DV,EVID,AMT,CMT,MDV,TENTRY\n\
             1,20,1,0,.,x,0,{tentry_first}\n\
             1,30,0,0,.,x,0,0\n"
        );
        let f = write_csv(&csv);
        let (pop, _) = read_nonmem_csv_routed(f.path(), None, None, &[], None, None, &routing, &[])
            .expect("fixture reads");
        pop.warnings
            .iter()
            .find(|w| w.starts_with("W_CMT_DEFAULTED"))
            .unwrap_or_else(|| panic!("no W_CMT_DEFAULTED in {:?}", pop.warnings))
            .clone()
    };

    // Control: both rows are well-formed TTE observations, so both count.
    let both_valid = read("0");
    assert!(
        both_valid.contains("0 dose row(s) and 2 observation row(s)"),
        "control: two well-formed TTE rows are two observations: {both_valid}"
    );

    // TENTRY=50 > TIME=20: the reader warns about the row and `continue`s before it
    // becomes an `obs_records` entry, so it is not a compartment the fit ever used
    // (whether it is a record of the PK model is the next test's question).
    let one_dropped = read("50");
    assert!(
        one_dropped.contains("0 dose row(s) and 1 observation row(s)"),
        "a TENTRY > TIME row is not scored, so it is not counted: {one_dropped}"
    );
}

/// #2943 review r2: the `TENTRY > TIME` warning says whether the unscored row is a record of
/// the PK model, and that turns on `has_record` (a record other than endpoint rows, #3095), as
/// the push does. Both sides in one test, so a message stuck on either branch, or a push that
/// stops following `has_record`, fails here.
#[cfg(feature = "survival")]
#[test]
fn a_tte_row_with_entry_after_event_is_a_record_only_beside_another_record() {
    let routing = ObsRouting { tte: [3].into_iter().collect(), ..Default::default() };
    let read = |csv: &str| {
        let f = write_csv(csv);
        let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
        let warn = pop
            .warnings
            .iter()
            .find(|w| w.contains("TENTRY=50 > TIME=20"))
            .unwrap_or_else(|| panic!("no TENTRY warning in {:?}", pop.warnings))
            .clone();
        (pop.subjects[0].pk_only_times.clone(), warn)
    };
    let (stays, not_a) = (
        "stays a record of the PK model, as in NONMEM",
        "is not a record of the PK model either, since the subject has no record other than \
         endpoint rows",
    );

    // Beside a dose, before or after it: a record, and the warning says so.
    for csv in [
        "ID,TIME,DV,EVID,MDV,AMT,CMT,TENTRY\n1,0,.,1,1,100,1,0\n1,20,1,0,0,.,3,50\n",
        "ID,TIME,DV,EVID,MDV,AMT,CMT,TENTRY\n1,20,1,0,0,.,3,50\n1,30,.,1,1,100,1,0\n",
    ] {
        let (times, warn) = read(csv);
        assert_eq!(times, vec![20.0], "beside a dose the row is a record: {csv}");
        assert!(warn.contains(stays) && !warn.contains(not_a), "beside a dose: {warn}");
    }

    // Endpoint rows only: no record, and the warning does not claim one.
    let (times, warn) =
        read("ID,TIME,DV,EVID,MDV,AMT,CMT,TENTRY\n1,20,1,0,0,.,3,50\n1,30,0,0,0,.,3,0\n");
    assert!(times.is_empty(), "an endpoint-only subject keeps no record: {times:?}");
    assert!(warn.contains(not_a) && !warn.contains(stays), "endpoint-only: {warn}");
}

/// The other half of the same move, on the Gaussian arm: a missing-DV row skipped
/// under #258 routes nowhere and is already reported by `W_MISSING_DV`, so counting
/// it here would report one row as two findings.
///
/// Separate from the TTE case because the two take different `continue`s — this one
/// fires before the endpoint branch, that one inside it — so a placement that fixes
/// only one reddens only one.
#[test]
fn a_missing_dv_row_skipped_by_the_reader_is_not_counted_as_an_observation() {
    let csv = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
               1,0,.,1,100,x,1\n\
               1,1,.,0,.,x,0\n\
               1,2,5.0,0,.,x,0\n";
    let f = write_csv(csv);
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();

    assert!(
        pop.warnings.iter().any(|w| w.starts_with("W_MISSING_DV")),
        "control: the skipped row is reported by its own code: {:?}",
        pop.warnings
    );
    let w = pop
        .warnings
        .iter()
        .find(|w| w.starts_with("W_CMT_DEFAULTED"))
        .unwrap_or_else(|| panic!("no W_CMT_DEFAULTED in {:?}", pop.warnings));
    assert!(
        w.contains("1 dose row(s) and 1 observation row(s)"),
        "the missing-DV row is skipped, so only the scored row counts: {w}"
    );
}

/// Review round 2, finding 5: the ellipsis compared **rows** against **spellings**.
///
/// `n_unparseable_cell > examples.len()` is true whenever one bad spelling repeats,
/// so five rows all saying `x` printed `("x", …)` — implying spellings it had not
/// withheld. The gate is now the cap itself, and these two halves differ in exactly
/// the variable the old predicate could not see: the number of *rows* is 5 in both,
/// which is why the earlier straddle (5 spellings vs 3) could not separate them.
#[test]
fn the_ellipsis_marks_a_withheld_spelling_not_a_repeated_one() {
    let read = |cells: [&str; 5]| -> String {
        let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,MDV\n");
        for (i, c) in cells.iter().enumerate() {
            csv.push_str(&format!("1,{},{}.0,0,.,{},0\n", i + 1, i + 1, c));
        }
        let f = write_csv(&csv);
        let pop = read_nonmem_csv(f.path(), None, None).unwrap();
        pop.warnings
            .iter()
            .find(|w| w.starts_with("W_CMT_DEFAULTED"))
            .unwrap_or_else(|| panic!("no W_CMT_DEFAULTED in {:?}", pop.warnings))
            .clone()
    };

    // Five rows, one spelling. Nothing was withheld, so nothing may be implied.
    let one_spelling = read(["x"; 5]);
    assert!(one_spelling.contains("(\"x\")"), "one spelling is listed in full: {one_spelling}");
    assert!(
        !one_spelling.contains('…'),
        "five rows of one spelling withhold nothing, so no ellipsis: {one_spelling}"
    );

    // Five rows, five spellings, cap of three. Two were withheld.
    let five_spellings = read(["a", "b", "c", "d", "e"]);
    assert!(
        five_spellings.contains("(\"a\", \"b\", \"c\", …)"),
        "a capped list says so: {five_spellings}"
    );
}

// ── #1496: a float-formatted whole number in an integer column ──────────────
// pandas float-formats a whole integer column once any cell in it is blank, and
// ferx's own sdtab writes `CENS` as `1.000000`. `L2` (#830) and `CMT` (#1009)
// were each taught that alone; seven other integer sites went on reading `"1.0"`
// as 0 — all but `EVID` and the occasion column with no warning at all. They now
// share one classification, `parse_whole_number_cell`; each caller keeps its own
// range and its own fallback for a cell that is not a whole number.

/// A1. The cell table, through the shared classification and every cell-level
/// reader. Each row is a spelling an exporter or a hand edit produces.
#[test]
fn integer_columns_read_a_float_formatted_whole_number_as_that_number() {
    use WholeCell::{Missing, NotWhole, Value};
    // (cell, class, CENS as a `[data_selection]` rule compares it, EVID, OCC,
    // MDV/ADDL/filter-SS as usize, FREMTYPE as u16)
    #[allow(clippy::type_complexity)]
    let table: &[(&str, WholeCell, i8, u32, Option<u32>, Option<usize>, Option<u16>)] = &[
        // Integer spellings: the old parse accepted these, and they read as before.
        ("1", Value(1.0), 1, 1, Some(1), Some(1), Some(1)),
        ("+1", Value(1.0), 1, 1, Some(1), Some(1), Some(1)),
        // The defect: each of these read as 0 / None at every site before #1496.
        ("1.0", Value(1.0), 1, 1, Some(1), Some(1), Some(1)),
        ("1e0", Value(1.0), 1, 1, Some(1), Some(1), Some(1)),
        ("0.0", Value(0.0), 0, 0, Some(0), Some(0), Some(0)),
        // A negative whole number is a value only for the signed CENS; every
        // unsigned column keeps its old fallback, `-0.0` included.
        ("-1.0", Value(-1.0), -1, 0, None, None, None),
        ("-0.0", Value(-0.0), 0, 0, None, None, None),
        // Outside `i8`, CENS saturates and keeps its sign — a cast through `i64`
        // wraps 200 to -56 and flips the tail. The unsigned columns read 200.
        ("200", Value(200.0), 127, 200, Some(200), Some(200), Some(200)),
        ("-200", Value(-200.0), -128, 0, None, None, None),
        // Not a whole number: the old fallback at every site. For `CENS` that is
        // now only the `[data_selection]` context; an observation row the fit
        // scores rejects the cell (#1496 PR B, see `a_cens_cell_that_is_not_a_whole_number_*`).
        ("1.5", NotWhole, 0, 0, None, None, None),
        ("abc", NotWhole, 0, 0, None, None, None),
        ("inf", NotWhole, 0, 0, None, None, None),
        // The NONMEM missing spellings.
        ("", Missing, 0, 0, None, None, None),
        (".", Missing, 0, 0, None, None, None),
        ("NA", Missing, 0, 0, None, None, None),
        ("NaN", Missing, 0, 0, None, None, None),
    ];
    for &(cell, class, cens, evid, occ, count, fremtype) in table {
        assert_eq!(parse_whole_number_cell(cell), class, "class of {cell:?}");
        assert_eq!(parse_cens(cell).selection_flag(), cens, "CENS {cell:?}");
        assert_eq!(parse_evid(cell), evid, "EVID {cell:?}");
        assert_eq!(parse_occ(cell), occ, "OCC {cell:?}");
        assert_eq!(parse_unsigned_cell::<usize>(cell), count, "usize {cell:?}");
        assert_eq!(parse_unsigned_cell::<u16>(cell), fremtype, "u16 {cell:?}");
    }
}

/// A1, the range edges of the unsigned read: one past a type's end is the
/// fallback, never a wrap or a saturation, and an integer literal never detours
/// through `f64`.
#[test]
fn unsigned_integer_cells_keep_their_type_range_and_exact_literals() {
    assert_eq!(parse_unsigned_cell::<u16>("65535.0"), Some(u16::MAX));
    assert_eq!(parse_unsigned_cell::<u16>("65536.0"), None);
    assert_eq!(parse_unsigned_cell::<u32>("4294967295.0"), Some(u32::MAX));
    assert_eq!(parse_unsigned_cell::<u32>("4294967296.0"), None);
    // 2^64 is the first `f64` past `u64`, and `f as u64` would saturate it to
    // `u64::MAX`.
    assert_eq!(parse_unsigned_cell::<u64>("18446744073709551616"), None);
    // Read by the integer parse, exactly. Through `f64` this rounds to
    // 9007199254740992.
    assert_eq!(parse_unsigned_cell::<u64>("9007199254740993"), Some(9_007_199_254_740_993));
}

/// A2. The `CENS` observation site. A pandas-shaped export: the dose row's cell is
/// blank, so the exporter float-formats the whole column. It must read exactly as
/// its integer twin — both tails — and warn about nothing.
#[test]
fn a_float_formatted_cens_column_reads_like_its_integer_twin() {
    let read = |minus: &str, zero: &str, plus: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
             1,0,.,1,1,100,1,\n\
             1,1,50.0,0,0,.,1,{minus}\n\
             1,2,7.0,0,0,.,1,{zero}\n\
             1,3,2.0,0,0,.,1,{plus}\n"
        ));
        read_nonmem_csv(f.path(), None, None).unwrap()
    };
    let integer = read("-1", "0", "1");
    let float = read("-1.0", "0.0", "1.0");
    // The integer leg is not trivial: both tails and a quantified row.
    assert_eq!(integer.subjects[0].cens, vec![-1, 0, 1]);
    assert_eq!(
        float.subjects[0].cens, integer.subjects[0].cens,
        "`-1.0` / `0.0` / `1.0` are the flags -1 / 0 / 1"
    );
    for (leg, pop) in [("integer", &integer), ("float", &float)] {
        assert!(
            pop.warnings.is_empty(),
            "{leg}: a well-formed dataset warns about nothing, got {:?}",
            pop.warnings
        );
    }
}

/// A3. The `CENS` read inside `[data_selection]`. A rule on `CENS` must remove the
/// rows the likelihood would score as censored, whichever way the flag is spelled.
/// Paired with A2 so each of the two sites is pinned by its own test: taking the
/// filter context off the shared resolver leaves A2 green and kills this one.
#[test]
fn a_cens_rule_in_data_selection_removes_the_same_rows_on_both_spellings() {
    let read = |one: &str, zero: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
             1,0,.,1,1,100,1,\n\
             1,1,7.0,0,0,.,1,{zero}\n\
             1,2,2.0,0,0,.,1,{one}\n\
             1,3,2.0,0,0,.,1,{one}\n"
        ));
        let filter = SelectionFilter::from_opts(&["CENS == 1".to_string()], &[], &[])
            .unwrap_or_else(|e| panic!("filter: {e}"));
        read_nonmem_csv_filtered(f.path(), None, None, &filter).unwrap()
    };
    let integer = read("1", "0");
    let float = read("1.0", "0.0");
    // The integer leg removes something: two of its three observations.
    assert_eq!(integer.subjects[0].observations, vec![7.0]);
    assert_eq!(
        float.subjects[0].observations, integer.subjects[0].observations,
        "`ignore = CENS == 1` must remove the `1.0` rows too"
    );
}

/// A4. `EVID`. A float-formatted `1.0` is a dose. Before #1496 it read as 0, so
/// every dose became an unscored `MDV=1` observation and the fit ran without drug.
#[test]
fn a_float_formatted_evid_column_reads_like_its_integer_twin() {
    let read = |dose: &str, obs: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
             1,0,.,{dose},100,1,1\n\
             1,1,5.0,{obs},.,1,0\n\
             1,12,.,{dose},100,1,1\n\
             1,13,4.0,{obs},.,1,0\n"
        ));
        read_nonmem_csv(f.path(), None, None).unwrap()
    };
    let integer = read("1", "0");
    let float = read("1.0", "0.0");
    let times = |p: &Population| p.subjects[0].doses.iter().map(|d| d.time).collect::<Vec<_>>();
    assert_eq!(times(&integer), vec![0.0, 12.0], "the integer leg has two doses");
    assert_eq!(times(&float), times(&integer), "`1.0` is EVID 1, a dose");
    assert_eq!(float.subjects[0].observations, integer.subjects[0].observations);
    assert!(
        float.warnings.is_empty(),
        "no dose may be reported as not dosed, got {:?}",
        float.warnings
    );
}

/// A5. `MDV`. The fixture needs an *observation* row carrying `MDV=1` and a real
/// `DV`: on a dose row the flag decides nothing, which is why float-formatting the
/// stock warfarin file's whole `MDV` column changes no number at all. The straddle
/// is asserted, so the row cannot quietly stop being the one the flag excludes.
#[test]
fn a_float_formatted_mdv_flag_excludes_the_row_its_integer_twin_excludes() {
    let read = |one: &str, zero: &str, flagged: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
             1,0,.,1,100,1,{one}\n\
             1,1,5.0,0,.,1,{zero}\n\
             1,2,4.0,0,.,1,{flagged}\n\
             1,3,3.0,0,.,1,{zero}\n"
        ));
        read_nonmem_csv(f.path(), None, None).unwrap()
    };
    let integer = read("1", "0", "1");
    let float = read("1.0", "0.0", "1.0");
    let unflagged = read("1", "0", "0");
    // The straddle: the flag on that row is what excludes it.
    assert_eq!(unflagged.subjects[0].observations, vec![5.0, 4.0, 3.0]);
    assert_eq!(integer.subjects[0].observations, vec![5.0, 3.0]);
    assert_eq!(
        float.subjects[0].observations, integer.subjects[0].observations,
        "`MDV=1.0` must exclude the row as `MDV=1` does"
    );
}

/// A6. `ADDL`. `ADDL=2.0` is two additional doses. Before #1496 it read as 0 and
/// the train collapsed to its first dose, with no warning.
#[test]
fn a_float_formatted_addl_expands_like_its_integer_twin() {
    let read = |addl: &str, zero: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,AMT,CMT,MDV,II,ADDL\n\
             1,0,.,1,100,1,1,24,{addl}\n\
             1,1,5.0,0,.,1,0,0,{zero}\n\
             1,50,4.0,0,.,1,0,0,{zero}\n"
        ));
        read_nonmem_csv(f.path(), None, None).unwrap()
    };
    let integer = read("2", "0");
    let float = read("2.0", "0.0");
    let times = |p: &Population| p.subjects[0].doses.iter().map(|d| d.time).collect::<Vec<_>>();
    // More doses than dose rows: the expansion is live on the integer leg.
    assert_eq!(times(&integer), vec![0.0, 24.0, 48.0]);
    assert_eq!(times(&float), times(&integer), "`ADDL=2.0` is two additional doses");
}

/// A7. The occasion column. `1.0` / `2.0` are occasions 1 and 2, not two rows of
/// occasion 0 reported as `W_IOV_OCC_MISSING`.
#[test]
fn a_float_formatted_occasion_column_reads_like_its_integer_twin() {
    let read = |first: &str, second: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,AMT,CMT,MDV,OCC\n\
             1,0,.,1,100,1,1,{first}\n\
             1,1,5.0,0,.,1,0,{first}\n\
             1,7,.,1,100,1,1,{second}\n\
             1,8,4.0,0,.,1,0,{second}\n"
        ));
        read_nonmem_csv(f.path(), None, Some("OCC")).unwrap()
    };
    let integer = read("1", "2");
    let float = read("1.0", "2.0");
    assert_eq!(integer.subjects[0].occasions, vec![1, 2]);
    assert_eq!(float.subjects[0].occasions, integer.subjects[0].occasions);
    assert_eq!(float.subjects[0].dose_occasions, integer.subjects[0].dose_occasions);
    assert!(
        !float.warnings.iter().any(|w| w.contains("W_IOV_OCC_MISSING")),
        "a readable occasion is not a missing one, got {:?}",
        float.warnings
    );
}

/// A8. `SS` inside `[data_selection]`. On the dose row itself `SS=1.0` already read
/// as steady state (it goes through `validate_ss` as a float); the filter context
/// read it as `0`, so `ignore = SS == 1` removed nothing.
#[test]
fn an_ss_rule_in_data_selection_removes_the_same_doses_on_both_spellings() {
    let read = |one: &str, zero: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,AMT,CMT,MDV,II,SS\n\
             1,0,.,1,100,1,1,24,{one}\n\
             1,1,5.0,0,.,1,0,0,{zero}\n\
             1,24,.,1,100,1,1,0,{zero}\n\
             1,25,4.0,0,.,1,0,0,{zero}\n"
        ));
        let filter = SelectionFilter::from_opts(&["SS == 1".to_string()], &[], &[])
            .unwrap_or_else(|e| panic!("filter: {e}"));
        read_nonmem_csv_filtered(f.path(), None, None, &filter).unwrap()
    };
    let integer = read("1", "0");
    let float = read("1.0", "0.0");
    let times = |p: &Population| p.subjects[0].doses.iter().map(|d| d.time).collect::<Vec<_>>();
    // The integer leg removes the steady-state dose and keeps the other.
    assert_eq!(times(&integer), vec![24.0]);
    assert_eq!(times(&float), times(&integer), "`ignore = SS == 1` must remove `SS=1.0`");
}

/// `FREMTYPE`, the last integer site: `1.0` / `2.0` are FREM covariate types 1
/// and 2, not two rows of type 0 (an ordinary observation).
#[test]
fn a_float_formatted_fremtype_column_reads_like_its_integer_twin() {
    let read = |pk: &str, cov1: &str, cov2: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,AMT,CMT,MDV,FREMTYPE\n\
             1,0,.,1,100,1,1,{pk}\n\
             1,1,5.0,0,.,1,0,{pk}\n\
             1,1,70.0,0,.,1,0,{cov1}\n\
             1,1,30.0,0,.,1,0,{cov2}\n"
        ));
        read_nonmem_csv(f.path(), None, None).unwrap()
    };
    let integer = read("0", "1", "2");
    let float = read("0.0", "1.0", "2.0");
    assert_eq!(integer.subjects[0].fremtype, vec![0, 1, 2]);
    assert_eq!(float.subjects[0].fremtype, integer.subjects[0].fremtype);
}

// ── #1496 PR B: a `CENS` cell that holds no flag, and one outside -1/0/1 ──────
// A cell that is not a whole number (`1.5`, `abc`, `inf`) on an observation row
// the fit scores is an error: NONMEM 7.6.0 rejects `abc` there too, and the old
// silent 0 scored a possibly below-LLOQ row as a measurement at the LLOQ. A whole
// number other than -1, 0 or 1 stays a warning, which now quotes the cell and
// names the tail its sign is scored on.

/// Subject 7: a dose row with a blank `CENS`, a quantified row, and the row under
/// test at `TIME 2.5` carrying `cell`.
fn cens_cell_csv(cell: &str) -> String {
    format!(
        "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
         7,0,.,1,1,100,1,\n\
         7,1,5.0,0,0,.,1,0\n\
         7,2.5,4.0,0,0,.,1,{cell}\n"
    )
}

/// The whole error for subject 7's cell, as the user reads it. A literal rather
/// than a second call to the producer: an equality between two outputs of
/// `cens_not_whole_error` would pin the routing and none of the text.
fn cens_not_whole_message(time: &str, quoted: &str) -> String {
    format!(
        "subject 7, time {time}: CENS=\"{quoted}\" is not a whole number; expected -1 \
         (above the ULOQ), 0 (quantified) or 1 (below the LLOQ), and a blank or \".\" \
         cell reads as 0. Correct the cell, or, if this column is not a censoring flag, \
         rename it in the dataset or in the model's [data] block."
    )
}

/// B6. A `CENS` cell that is not a whole number, on an observation row the fit
/// scores, is an error. The message is asserted whole, so deleting any part of it —
/// the subject and written time, the cell, the accepted values, the remedy —
/// reddens this test. Each claim the message makes is checked against the reader
/// here as well: a blank or `.` cell reads as 0, and a column renamed in the dataset
/// or aside in `[data]` is no longer read as the flag. The time is the one the user
/// wrote: an `EVID=4` restart shifts the engine's clock under the second fixture.
#[test]
fn a_cens_cell_that_is_not_a_whole_number_is_an_error_on_a_scored_row() {
    let read = |csv: &str| {
        let f = write_csv(csv);
        read_nonmem_csv(f.path(), None, None)
    };
    for cell in ["abc", "1.5", "inf"] {
        let err = read(&cens_cell_csv(cell)).expect_err(cell);
        assert_eq!(err, cens_not_whole_message("2.5", cell));
        // A cell that holds no flag is scored on no tail, under any method.
        for word in ["tail", "m3", "M3"] {
            assert!(!err.contains(word), "{cell}: the error says {word:?}: {err}");
        }
    }

    // The cell is quoted safely: a quote inside it cannot close the quote.
    let err = read(&cens_cell_csv("\"ab\"\"c\"")).unwrap_err();
    assert_eq!(err, cens_not_whole_message("2.5", "ab\u{fffd}c"));

    // The time as written. The `EVID=4` restart at `TIME 0` moves every later row
    // past the first segment on the engine's clock; the error still says 2.5.
    let restarted = |cell: &str| {
        format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
             7,0,.,1,1,100,1,\n\
             7,1,5.0,0,0,.,1,0\n\
             7,0,.,4,1,100,1,\n\
             7,2.5,4.0,0,0,.,1,{cell}\n"
        )
    };
    let shifted = read(&restarted("0")).unwrap();
    assert_eq!(shifted.subjects[0].obs_raw_times, vec![1.0, 2.5]);
    assert!(
        shifted.subjects[0].obs_times[1] > 2.5,
        "the restart must shift the row, or this leg tests nothing: {:?}",
        shifted.subjects[0].obs_times
    );
    assert_eq!(read(&restarted("abc")).unwrap_err(), cens_not_whole_message("2.5", "abc"));

    // "a blank or "." cell reads as 0".
    for missing in ["", "."] {
        let pop = read(&cens_cell_csv(missing)).unwrap_or_else(|e| panic!("{missing:?}: {e}"));
        assert_eq!(pop.subjects[0].cens, vec![0, 0], "{missing:?}");
    }

    // "rename it in the dataset or in the model's [data] block": either way the
    // column is no longer the flag, and the same file reads.
    let renamed = cens_cell_csv("abc").replacen("CENS", "CENSNOTE", 1);
    let pop = read(&renamed).unwrap_or_else(|e| panic!("renamed in the dataset: {e}"));
    assert_eq!(pop.subjects[0].cens, vec![0, 0]);
    let f = write_csv(&cens_cell_csv("abc"));
    let aside = [("CENSNOTE".to_string(), "CENS".to_string())];
    let pop = read_nonmem_csv_mapped(f.path(), None, None, &aside)
        .unwrap_or_else(|e| panic!("renamed aside in [data]: {e}"));
    assert_eq!(pop.subjects[0].cens, vec![0, 0]);
}

/// B6b. The error is raised only where the flag is read: a Gaussian observation row
/// that the `[data_selection]` filter keeps. The same `abc` cell on a dose row (with
/// and without an active filter), on an observation row the filter removes, on a row
/// the reader skips for its missing `DV`, and on a discrete-endpoint row reads without
/// error; on the kept Gaussian row it is an error. One test, so moving the check
/// across any of these boundaries reddens it: raised in the filter context, (ii)
/// dies; raised on every row, (i) dies; raised on every row an active filter keeps,
/// (i) under the filter dies; raised before the missing-`DV` skip, (iv) dies; raised
/// whatever the endpoint, (v) dies. The simulation reader's side of (iv) is
/// `a_cens_cell_holding_no_flag_is_not_read_on_a_simulation_design_row`.
#[test]
fn a_cens_cell_holding_no_flag_is_an_error_only_on_a_row_that_reads_it() {
    let csv = |dose: &str, dv: &str, cmt: &str, obs: &str| {
        format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
             1,0,.,1,1,100,1,{dose}\n\
             1,1,5.0,0,0,.,1,0\n\
             1,2,{dv},0,0,.,{cmt},{obs}\n"
        )
    };
    let plain = |csv: &str| {
        let f = write_csv(csv);
        read_nonmem_csv(f.path(), None, None)
    };

    // (iii) The kept Gaussian observation row: an error. Every other leg is this
    // fixture with one thing changed.
    let err = plain(&csv("0", "4.0", "1", "abc")).expect_err("the scored row rejects `abc`");
    assert!(err.contains("time 2: CENS=\"abc\""), "{err}");

    // (i) On the dose row, which never reads the cell.
    let dose = plain(&csv("abc", "4.0", "1", "0")).unwrap_or_else(|e| panic!("dose row: {e}"));
    assert_eq!(dose.subjects[0].observations, vec![5.0, 4.0]);

    // (ii) On the row `ignore = TIME == 2` removes. NONMEM likewise accepts `abc` on
    // a record its `IGNORE` removes.
    let f = write_csv(&csv("0", "4.0", "1", "abc"));
    let filter = SelectionFilter::from_opts(&["TIME == 2".to_string()], &[], &[])
        .unwrap_or_else(|e| panic!("filter: {e}"));
    let removed = read_nonmem_csv_filtered(f.path(), None, None, &filter)
        .unwrap_or_else(|e| panic!("removed row: {e}"));
    assert_eq!(removed.subjects[0].observations, vec![5.0], "the rule removes the row");

    // (i) again, under (ii)'s active filter. The filter keeps the dose row at TIME 0,
    // and a kept dose row still never reads the cell. Raising the error on every row
    // an active filter keeps survived every other test (#1506 review, finding 4).
    let f = write_csv(&csv("abc", "4.0", "1", "0"));
    let dose_filtered = read_nonmem_csv_filtered(f.path(), None, None, &filter)
        .unwrap_or_else(|e| panic!("dose row under an active filter: {e}"));
    assert_eq!(dose_filtered.subjects[0].doses.len(), 1, "the filter keeps the dose row");
    assert_eq!(dose_filtered.subjects[0].observations, vec![5.0]);

    // (iv) On a row the reader skips because its `DV` is missing (#258).
    let skipped = plain(&csv("0", ".", "1", "abc")).unwrap_or_else(|e| panic!("missing DV: {e}"));
    assert_eq!(skipped.subjects[0].observations, vec![5.0]);
    assert!(
        skipped.warnings.iter().any(|w| w.starts_with("W_MISSING_DV")),
        "the row was skipped as a missing DV: {:?}",
        skipped.warnings
    );

    // (v) On a discrete-endpoint row: the non-Gaussian arms never read `CENS`. Under
    // the same routing the row on the Gaussian compartment is an error, so the
    // endpoint is what decides it.
    let routing = ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() };
    let routed = |cmt: &str| {
        let f = write_csv(&csv("0", "1", cmt, "abc"));
        read_nonmem_csv_filtered_routed(f.path(), &routing)
    };
    let discrete = routed("3").unwrap_or_else(|e| panic!("discrete row: {e}"));
    assert_eq!(discrete.subjects[0].obs_records.len(), 1);
    assert!(
        routed("1").is_err(),
        "the same row on the Gaussian compartment is scored, so it is rejected"
    );
}

/// B6b, the simulation reader (#1506 review, finding 1). Under
/// `MissingDvPolicy::KeepAsDesign` a row whose `DV` is missing is kept as a design
/// point instead of skipped. It has no observation to censor, so it does not read
/// `CENS` either. Otherwise a file the fit reader accepts could not be simulated or
/// predicted from. Two assertions keep the legs honest:
/// - the `Ok` leg asserts the design row was **kept**, so it cannot pass because the
///   row is absent;
/// - the same row with a real `DV` is still an error under the same routing, so the
///   missing `DV` is what exempts it.
#[test]
fn a_cens_cell_holding_no_flag_is_not_read_on_a_simulation_design_row() {
    let routing = ObsRouting::default().with_missing_dv(MissingDvPolicy::KeepAsDesign);
    let read = |dv: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
             1,0,.,1,1,100,1,0\n\
             1,1,5.0,0,0,.,1,0\n\
             1,2,{dv},0,0,.,1,abc\n"
        ));
        read_nonmem_csv_filtered_routed(f.path(), &routing)
    };
    let design = read(".").unwrap_or_else(|e| panic!("design row: {e}"));
    assert_eq!(design.subjects[0].obs_times, vec![1.0, 2.0], "the design row is kept, not skipped");
    assert!(design.subjects[0].observations[1].is_nan(), "a design point carries no DV");
    assert_eq!(design.subjects[0].cens, vec![0, 0]);
    let err = read("4.0").expect_err("the same row with a DV reads the flag");
    assert!(err.contains("time 2: CENS=\"abc\""), "{err}");
}

/// `W_CENS_UNEXPECTED` is not raised on a simulation design row (the Codex review of
/// #1509, which applies here too). The warning says how the row is scored under `m3`
/// and under `drop`, and a design row with no `DV` is scored under neither, so every
/// claim would be false there. The same row with a real `DV`, under the same routing,
/// still warns. The gate is asserted from both sides in one test.
#[test]
fn w_cens_unexpected_is_not_raised_on_a_simulation_design_row() {
    let routing = ObsRouting::default().with_missing_dv(MissingDvPolicy::KeepAsDesign);
    let warnings = |dv: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
             1,0,.,1,1,100,1,0\n\
             1,1,5.0,0,0,.,1,0\n\
             1,2,{dv},0,0,.,1,7\n"
        ));
        let pop = read_nonmem_csv_filtered_routed(f.path(), &routing)
            .unwrap_or_else(|e| panic!("DV {dv:?}: {e}"));
        assert_eq!(pop.subjects[0].obs_times, vec![1.0, 2.0], "DV {dv:?}");
        pop.warnings.iter().filter(|w| w.starts_with("W_CENS_UNEXPECTED")).count()
    };
    assert_eq!(warnings("."), 0, "a design row is never scored");
    assert_eq!(warnings("4.0"), 1, "the same row with a DV is");
}

/// B6b, the time-to-event arm, which exists only under `survival`: a TTE row never
/// reads `CENS` either, so the same `abc` cell reads without error there. Under the
/// same routing the row on the Gaussian compartment is an error, so the endpoint is
/// what decides it.
#[cfg(feature = "survival")]
#[test]
fn a_cens_cell_holding_no_flag_is_not_read_on_a_time_to_event_row() {
    use crate::types::ObsRecord;
    let routing = ObsRouting::tte_and_discrete(&[2].into_iter().collect(), &HashSet::new());
    let read = |cmt: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
             1,0,.,1,1,100,1,0\n\
             1,5,1,0,0,.,{cmt},abc\n"
        ));
        read_nonmem_csv_filtered_routed(f.path(), &routing)
    };
    let tte = read("2").unwrap_or_else(|e| panic!("TTE row: {e}"));
    assert!(
        matches!(tte.subjects[0].obs_records.as_slice(), [ObsRecord::Event { .. }]),
        "{:?}",
        tte.subjects[0].obs_records
    );
    assert!(
        read("1").is_err(),
        "the same row on the Gaussian compartment is scored, so it is rejected"
    );
}

/// B4 + B5. `W_CENS_UNEXPECTED` quotes the cell as written and names the tail the
/// engines score it on. Every engine routes on `cens < 0` alone — pinned per site
/// by `m3_logcdf_scores_an_out_of_domain_flag_by_its_sign` and its two siblings
/// in `stats::special` (a third, in `estimation::sens_cov_hessian`, was deleted with
/// that module in #2093), and on the objective by
/// `an_out_of_domain_cens_flag_scores_by_sign_under_m3_and_as_quantified_under_drop`
/// — so a positive flag is the lower tail, like 1, and a negative one the upper
/// tail, like -1. Both signs in one test, so a sign gate stuck on either branch
/// reddens it; the line is asserted whole, so deleting any clause reddens it too.
/// Before #1496 PR B, `200` was reported as `CENS=127` and every negative flag as
/// "(left tail)".
#[test]
fn w_cens_unexpected_quotes_the_cell_and_names_the_tail_its_sign_is_scored_on() {
    let positive = |cell: &str| {
        format!(
            "W_CENS_UNEXPECTED subject 1: CENS={cell} is not -1, 0, or 1; under \
             bloq_method = m3 a positive flag is scored on the lower tail, like CENS=1 \
             (below the LLOQ), and under bloq_method = drop the row is scored as an \
             ordinary observation"
        )
    };
    let negative = |cell: &str| {
        format!(
            "W_CENS_UNEXPECTED subject 1: CENS={cell} is not -1, 0, or 1; under \
             bloq_method = m3 a negative flag is scored on the upper tail, like CENS=-1 \
             (above the ULOQ), and under bloq_method = drop the row is scored as an \
             ordinary observation"
        )
    };
    // The flag as read, and the one `W_CENS_UNEXPECTED` line.
    let read = |cell: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
             1,0,.,1,1,100,1,\n\
             1,1,5.0,0,0,.,1,{cell}\n"
        ));
        let pop = read_nonmem_csv(f.path(), None, None).unwrap();
        let lines: Vec<&String> =
            pop.warnings.iter().filter(|w| w.starts_with("W_CENS_UNEXPECTED")).collect();
        assert_eq!(lines.len(), 1, "{cell}: {:?}", pop.warnings);
        (pop.subjects[0].cens[0], lines[0].clone())
    };
    // `200` saturates to 127 in the flag, and the line still says 200.
    for (cell, flag) in [("7", 7), ("7.0", 7), ("+7", 7), ("200", i8::MAX)] {
        let (read_flag, line) = read(cell);
        assert_eq!(read_flag, flag, "{cell}");
        assert_eq!(line, positive(cell));
        assert!(!line.contains("upper"), "{line}");
    }
    for (cell, flag) in [("-2", -2), ("-2.0", -2), ("-200", i8::MIN)] {
        let (read_flag, line) = read(cell);
        assert_eq!(read_flag, flag, "{cell}");
        assert_eq!(line, negative(cell));
        assert!(!line.contains("lower") && !line.contains("left"), "{line}");
    }
    // Under `drop` the flag is still read — by `[data_selection]` and
    // `suggest_start` — so the line must not call it ignored.
    for line in [read("7").1, read("-2").1] {
        assert!(!line.contains("ignor"), "{line}");
    }
    // Quoted as every cell a message quotes is: a whole number written with 30
    // leading zeros is cut after 24 characters rather than copied whole.
    let long = format!("{}7", "0".repeat(30));
    assert_eq!(read(&long).1, positive(&format!("{}…", "0".repeat(24))));
}

/// B7. One `W_CENS_UNEXPECTED` per subject for each sign: the two signs are scored
/// on different tails, so a subject holding `7` and then `-2` hears about both,
/// each line quoting that sign's first cell. Same-sign repeats (`8`, `-3`) add
/// nothing — which is why `test_cens_unexpected_value_warns_once` (`2` then `3`)
/// still sees one.
#[test]
fn w_cens_unexpected_is_reported_once_per_subject_for_each_sign() {
    let f = write_csv(
        "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
         1,0,.,1,1,100,1,\n\
         1,1,5.0,0,0,.,1,7\n\
         1,2,4.0,0,0,.,1,-2\n\
         1,3,3.0,0,0,.,1,8\n\
         1,4,2.0,0,0,.,1,-3\n",
    );
    let pop = read_nonmem_csv(f.path(), None, None).unwrap();
    assert_eq!(pop.subjects[0].cens, vec![7, -2, 8, -3]);
    let lines: Vec<&String> =
        pop.warnings.iter().filter(|w| w.starts_with("W_CENS_UNEXPECTED")).collect();
    assert_eq!(lines.len(), 2, "one line per sign: {lines:?}");
    assert!(
        lines[0].starts_with("W_CENS_UNEXPECTED subject 1: CENS=7 ")
            && lines[0].contains("lower tail"),
        "{}",
        lines[0]
    );
    assert!(
        lines[1].starts_with("W_CENS_UNEXPECTED subject 1: CENS=-2 ")
            && lines[1].contains("upper tail"),
        "{}",
        lines[1]
    );
}

/// B6b, the leg that `a_cens_cell_holding_no_flag_is_an_error_only_on_a_row_that_reads_it`
/// cannot reach: the row an **active** `[data_selection]` filter *keeps* (#1496).
///
/// That test pairs an unfiltered read that rejects with a filtered read whose clause
/// removes the offending row — two reads that differ by the clause *and* by whether a
/// filter is compiled at all. Both `CENS` sites sit after the filter's `continue`, so
/// "the filter kept this row" is the condition they are meant to run under, and nothing
/// pinned that: `CensCell::NotWhole(cell) if dv_missing || filter.is_some()` on the
/// reject, and `filter.is_none() &&` on the warning's `if`, each leave the whole suite
/// green (measured, 137 `io::datareader` tests). A dataset that fits with an `ignore`
/// clause — which is most of them — would then be back to the silent `0` this issue is
/// about.
///
/// So both legs here hold the filter fixed and vary only **which row the clause names**:
/// `TIME == 2` removes the offending row, `TIME == 1` removes its clean neighbour and
/// leaves the offending one in. The removing leg asserts the row really went, or the
/// pair collapses to two reads of the same population. The message text itself is
/// pinned by `cens_not_whole_message` and
/// `w_cens_unexpected_quotes_the_cell_and_names_the_tail_its_sign_is_scored_on`; what is
/// asserted here is only that the filter does not suppress it.
#[test]
fn a_cens_cell_is_still_read_on_an_observation_row_an_active_filter_keeps() {
    let read = |cell: &str, clause: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
             1,0,.,1,1,100,1,\n\
             1,1,5.0,0,0,.,1,0\n\
             1,2,4.0,0,0,.,1,{cell}\n"
        ));
        let filter = SelectionFilter::from_opts(&[clause.to_string()], &[], &[])
            .unwrap_or_else(|e| panic!("filter {clause:?}: {e}"));
        read_nonmem_csv_filtered(f.path(), None, None, &filter)
    };

    // The reject. `TIME == 2` removes the cell, `TIME == 1` keeps it.
    let removed = read("abc", "TIME == 2").unwrap_or_else(|e| panic!("removed row: {e}"));
    assert_eq!(
        removed.subjects[0].observations,
        vec![5.0],
        "the clause must remove the offending row, or the two legs read the same rows"
    );
    let err = read("abc", "TIME == 1").expect_err("the kept row is scored, so it is read");
    assert!(err.contains("time 2: CENS=\"abc\""), "{err}");

    // The warning, on the same pair of clauses.
    let lines = |cell: &str, clause: &str| {
        let pop = read(cell, clause).unwrap_or_else(|e| panic!("{cell} under {clause:?}: {e}"));
        let lines: Vec<String> =
            pop.warnings.iter().filter(|w| w.starts_with("W_CENS_UNEXPECTED")).cloned().collect();
        (pop.subjects[0].cens.clone(), lines)
    };
    let (cens, quiet) = lines("7", "TIME == 2");
    assert_eq!(cens, vec![0], "the clause must remove the flagged row");
    assert!(quiet.is_empty(), "{quiet:?}");
    let (cens, warned) = lines("7", "TIME == 1");
    assert_eq!(cens, vec![7], "the clause must keep the flagged row");
    assert_eq!(warned.len(), 1, "{warned:?}");
    assert!(warned[0].starts_with("W_CENS_UNEXPECTED subject 1: CENS=7 "), "{}", warned[0]);
}

// ── #1501: a present cell that is not a number is an error, where it is read ──

/// One row of [`an_unreadable_cell_is_an_error_on_a_kept_record_that_reads_it`].
struct UnreadableCase {
    /// Column the cell sits in.
    col: &'static str,
    /// 0-based record the cell poisons: 0 = the dose at TIME 0, 2 = the
    /// observation at TIME 2.
    rec: usize,
    /// A record that does **not** read the column, to carry the same cell. `None`
    /// when every record reads it.
    unread_rec: Option<usize>,
    /// The cell under test.
    cell: &'static str,
    /// Expected `is not …` phrase on the record.
    what: &'static str,
    /// The row label the message opens with.
    at: &'static str,
    /// A clause that removes `rec` without reading `col`.
    remove: &'static str,
}

const UNREADABLE_HEADER: [&str; 12] =
    ["ID", "TIME", "DV", "EVID", "MDV", "AMT", "CMT", "RATE", "II", "SS", "ADDL", "FREMTYPE"];

/// A dose, then two Gaussian observations, with `cell` written into `(rec, col)`.
fn unreadable_fixture(col: &str, rec: usize, cell: &str) -> String {
    let mut rows = [
        ["1", "0", ".", "1", "1", "100", "1", "0", "0", "0", "0", "."],
        ["1", "1", "5.0", "0", "0", ".", "1", ".", ".", ".", ".", "0"],
        ["1", "2", "4.0", "0", "0", ".", "1", ".", ".", ".", ".", "0"],
    ];
    let c = UNREADABLE_HEADER
        .iter()
        .position(|h| *h == col)
        .unwrap_or_else(|| panic!("no column {col}"));
    rows[rec][c] = cell;
    let mut s = UNREADABLE_HEADER.join(",");
    for r in rows {
        s.push('\n');
        s.push_str(&r.join(","));
    }
    s.push('\n');
    s
}

fn read_unreadable(csv: &str, clause: Option<&str>) -> Result<Population, String> {
    let f = write_csv(csv);
    match clause {
        None => read_nonmem_csv(f.path(), None, None),
        Some(c) => {
            let filter = SelectionFilter::from_opts(&[c.to_string()], &[], &[])
                .unwrap_or_else(|e| panic!("filter {c:?}: {e}"));
            read_nonmem_csv_filtered(f.path(), None, None, &filter)
        }
    }
}

/// #1501. Each column that used to read an unparseable cell as `0`, silently, on
/// the record that reads it. Per case, five legs of one fixture, so the check
/// cannot move across a boundary unseen:
///
/// 1. the cell on a kept record that reads it is an error, with the exact message;
/// 2. a missing cell (`.`) in the same place keeps its documented default;
/// 3. a `[data_selection]` clause that removes the record without reading the
///    column removes it without error — NONMEM 7.6.0 only checks the records its
///    `IGNORE` keeps — which is what the message's second sentence promises;
/// 4. a clause that reads the column, and keeps the record, is refused by name: it
///    decided the record on the reader's fallback;
/// 5. where one exists, a record that does not read the column accepts the cell.
#[test]
fn an_unreadable_cell_is_an_error_on_a_kept_record_that_reads_it() {
    use UnreadableCase as C;
    let num = "a number";
    let u32_ = "a whole number from 0 to 4294967295";
    let u16_ = "a whole number from 0 to 65535";
    let usize_ = "a whole number from 0 to 18446744073709551615";
    #[rustfmt::skip]
    let cases = [
        C { col: "TIME", rec: 2, unread_rec: None, cell: "abc", what: num, at: "record 3 of the subject", remove: "DV == 4" },
        C { col: "EVID", rec: 2, unread_rec: None, cell: "abc", what: u32_, at: "time 2", remove: "TIME == 2" },
        C { col: "EVID", rec: 2, unread_rec: None, cell: "1.5", what: u32_, at: "time 2", remove: "TIME == 2" },
        // Past `u32`, which EVID is read as.
        C { col: "EVID", rec: 2, unread_rec: None, cell: "4294967296", what: u32_, at: "time 2", remove: "TIME == 2" },
        C { col: "EVID", rec: 2, unread_rec: None, cell: "-1", what: u32_, at: "time 2", remove: "TIME == 2" },
        C { col: "MDV", rec: 2, unread_rec: Some(0), cell: "abc", what: usize_, at: "time 2", remove: "TIME == 2" },
        C { col: "MDV", rec: 2, unread_rec: Some(0), cell: "1.5", what: usize_, at: "time 2", remove: "TIME == 2" },
        C { col: "DV", rec: 2, unread_rec: Some(0), cell: "abc", what: num, at: "time 2", remove: "TIME == 2" },
        C { col: "FREMTYPE", rec: 2, unread_rec: Some(0), cell: "abc", what: u16_, at: "time 2", remove: "TIME == 2" },
        // Past `u16`, which FREMTYPE is read as: a whole number that read as 0.
        C { col: "FREMTYPE", rec: 2, unread_rec: Some(0), cell: "70000", what: u16_, at: "time 2", remove: "TIME == 2" },
        C { col: "AMT", rec: 0, unread_rec: Some(2), cell: "abc", what: num, at: "time 0", remove: "TIME == 0" },
        C { col: "RATE", rec: 0, unread_rec: Some(2), cell: "abc", what: num, at: "time 0", remove: "TIME == 0" },
        C { col: "II", rec: 0, unread_rec: Some(2), cell: "abc", what: num, at: "time 0", remove: "TIME == 0" },
        C { col: "SS", rec: 0, unread_rec: Some(2), cell: "abc", what: num, at: "time 0", remove: "TIME == 0" },
        C { col: "ADDL", rec: 0, unread_rec: Some(2), cell: "abc", what: usize_, at: "time 0", remove: "TIME == 0" },
        C { col: "ADDL", rec: 0, unread_rec: Some(2), cell: "1.5", what: usize_, at: "time 0", remove: "TIME == 0" },
    ];
    for case in &cases {
        let UnreadableCase { col, rec, cell, .. } = *case;
        let tag = format!("{col}={cell:?} on record {rec}");
        let csv = unreadable_fixture(col, rec, cell);

        // 1. Rejected, word for word.
        let err = read_unreadable(&csv, None).expect_err(&tag);
        assert_eq!(
            err,
            format!(
                "subject 1, {}: {col}=\"{cell}\" is not {}. Correct the cell, or remove the \
                 record with a [data_selection] rule that does not read {col}.",
                case.at, case.what
            ),
            "{tag}"
        );

        // 2. A missing cell keeps its default, in every missing spelling: each
        //    reads exactly as `.` does. `NaN` used to parse to IEEE NaN, so
        //    `RATE=NaN` was rejected as non-finite (#1501 review).
        let dot = read_unreadable(&unreadable_fixture(col, rec, "."), None)
            .unwrap_or_else(|e| panic!("{tag}: `.` must read as missing: {e}"));
        for missing in ["", "NA", "NaN", "nan"] {
            let pop = read_unreadable(&unreadable_fixture(col, rec, missing), None)
                .unwrap_or_else(|e| panic!("{tag}: {missing:?} must read as missing: {e}"));
            assert_eq!(
                format!("{:?}", pop.subjects),
                format!("{:?}", dot.subjects),
                "{tag}: {missing:?} must read as `.` does"
            );
        }

        // 3. Removed by a clause that does not read the column: no error, and the
        //    record really went.
        let pop = read_unreadable(&csv, Some(case.remove))
            .unwrap_or_else(|e| panic!("{tag} under `ignore = {}`: {e}", case.remove));
        let s = &pop.subjects[0];
        if rec == 0 {
            assert!(s.doses.is_empty(), "{tag}: the dose must be removed");
        } else {
            assert_eq!(s.observations, vec![5.0], "{tag}: record 3 must be removed");
        }

        // 5. A record that does not read the column accepts the cell.
        if let Some(other) = case.unread_rec {
            read_unreadable(&unreadable_fixture(col, other, cell), None)
                .unwrap_or_else(|e| panic!("{col}={cell:?} on record {other} is not read: {e}"));
        }

        // 4. A clause that reads the column and keeps the record decided it on the
        //    fallback. `SS` in the filter context is read as a count, where the dose
        //    record leaves `1.5` / `2` to `validate_ss`; its message names the codes
        //    `validate_ss` accepts (#1541 review). `FREMTYPE` has no
        //    `RowContext` field; a clause reads it from the covariate map, where the
        //    unparseable cell leaves the previous record's value (#1501 review).
        //    `ADDL` is a documented inert filter target: a clause on it never fires.
        if col == "ADDL" {
            continue;
        }
        let clause = format!("{col} == 12345");
        let err = read_unreadable(&csv, Some(&clause)).expect_err(&tag);
        assert_eq!(
            err,
            format!(
                "subject 1, {}: the [data_selection] rule \"ignore: {clause}\" decides \
                 this record on {col}=\"{cell}\", which is not {}. Correct the cell.",
                case.at,
                if col == "SS" { NOT_AN_SS_CODE } else { case.what }
            ),
            "{tag}"
        );
    }
}

/// #1501, the discussion's table: a `[data_selection]` rule about a `CENS` cell
/// that holds no flag. Before, the filter context read `abc` as 0, so `ignore =
/// CENS == 0` removed the record as an ordinary exclusion. Both branches of the
/// decider are pinned — a rule that *removes* the record (`ignore = CENS == 0`) and
/// one that *keeps* it (`accept = CENS == 0`) — plus the straddle (`1`, a real flag,
/// kept) and a removal decided by another column while a `CENS` clause sits beside
/// it: only the rule that fired is asked, so the record goes without error.
#[test]
fn a_data_selection_rule_does_not_decide_a_record_on_an_unreadable_cell() {
    let read = |cell: &str, ignore: &[&str], accept: &[&str]| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,CENS\n\
             1,0,.,1,1,100,1,0\n\
             1,1,5.0,0,0,.,1,0\n\
             1,2,4.0,0,0,.,1,{cell}\n"
        ));
        let own = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let filter = SelectionFilter::from_opts(&own(ignore), &own(accept), &[])
            .unwrap_or_else(|e| panic!("filter: {e}"));
        read_nonmem_csv_filtered(f.path(), None, None, &filter)
    };
    let refused = |rule: &str| {
        format!(
            "subject 1, time 2: the [data_selection] rule \"{rule}\" decides this record on \
             CENS=\"abc\", which is not a whole number. Correct the cell."
        )
    };

    // The rule fires on the fallback 0.
    assert_eq!(read("abc", &["CENS == 0"], &[]).unwrap_err(), refused("ignore: CENS == 0"));
    // The rule keeps the record on the fallback 0.
    assert_eq!(read("abc", &[], &["CENS == 0"]).unwrap_err(), refused("accept: CENS == 0"));
    // `1.5` is a number but not a flag: the filter context reads it as 0 too.
    assert_eq!(
        read("1.5", &["CENS == 0"], &[]).unwrap_err(),
        refused("ignore: CENS == 0").replace("\"abc\"", "\"1.5\"")
    );
    // Straddle: a real flag of 1 is kept by `ignore = CENS == 0`, and read.
    let kept = read("1", &["CENS == 0"], &[]).unwrap_or_else(|e| panic!("CENS=1: {e}"));
    assert_eq!(kept.subjects[0].cens, vec![1]);
    // `TIME == 2` fires first and reads no CENS.
    let removed = read("abc", &["TIME == 2", "CENS == 1"], &[])
        .unwrap_or_else(|e| panic!("removed by TIME: {e}"));
    assert_eq!(removed.subjects[0].observations, vec![5.0]);
    // Reversed: `CENS == 1` is evaluated first and does not fire on the fallback,
    // then `TIME == 2` removes the record. The record would have gone whatever the
    // cell held, so it goes without error.
    let removed = read("abc", &["CENS == 1", "TIME == 2"], &[])
        .unwrap_or_else(|e| panic!("removed by TIME after CENS: {e}"));
    assert_eq!(removed.subjects[0].observations, vec![5.0]);
}

/// #1501 review, finding 1: a clause is a conjunction, so it decides a record on an
/// unreadable cell only when every *other* sub-expression holds. Before, the check
/// asked whether the clause *named* the column, and refused `EVID == 2 && RATE == 0`
/// on an observation whose `RATE` is `abc` — a record `EVID` alone decides.
///
/// Each branch of the decider gets a twin pair that differs only in the guard, so
/// the dependency test is straddled: the kept branch through `ignore`, the fired
/// branch through `accept`.
#[test]
fn a_compound_rule_decides_on_an_unreadable_cell_only_when_its_other_terms_hold() {
    // RATE is written 0 on the dose and the first observation, so the only cell the
    // conjunct can trip on is the `abc` at TIME 2.
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT,RATE\n\
               1,0,.,1,1,100,1,0\n\
               1,1,5.0,0,0,.,1,0\n\
               1,2,4.0,0,0,.,1,abc\n";
    let read = |ignore: &[&str], accept: &[&str]| {
        let f = write_csv(csv);
        let own = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let filter = SelectionFilter::from_opts(&own(ignore), &own(accept), &[])
            .unwrap_or_else(|e| panic!("filter: {e}"));
        read_nonmem_csv_filtered(f.path(), None, None, &filter)
    };
    let refused = |rule: &str| {
        format!(
            "subject 1, time 2: the [data_selection] rule \"{rule}\" decides this record on \
             RATE=\"abc\", which is not a number. Correct the cell."
        )
    };

    // Kept branch. `EVID == 2` is false on the record, so RATE cannot matter: kept.
    let kept =
        read(&["EVID == 2 && RATE == 0"], &[]).unwrap_or_else(|e| panic!("guard false, kept: {e}"));
    assert_eq!(kept.subjects[0].observations, vec![5.0, 4.0]);
    // Twin: `EVID == 0` holds, so RATE decides whether the record goes.
    assert_eq!(
        read(&["EVID == 0 && RATE == 0"], &[]).unwrap_err(),
        refused("ignore: EVID == 0 && RATE == 0")
    );

    // Fired branch. `TIME != 2` is false on the record: `accept` removes it on TIME.
    let removed = read(&[], &["TIME != 2 && RATE == 0"])
        .unwrap_or_else(|e| panic!("guard false, removed: {e}"));
    assert_eq!(removed.subjects[0].observations, vec![5.0]);
    // Twin: `TIME != 1` holds, so the record goes on RATE's fallback.
    assert_eq!(
        read(&[], &["TIME != 1 && RATE == 0"]).unwrap_err(),
        refused("accept: TIME != 1 && RATE == 0")
    );
}

/// #1501 review, finding 2: `TENTRY` has no `RowContext` field. On the declared
/// `[covariates]` path a clause on it injects it into the covariate map, where an
/// unparseable cell leaves the previous record's value in place. Off a TTE row the
/// reader never reads `TENTRY`, so without the filter check `ignore = TENTRY == 0`
/// removed the `abc` record on the previous record's `0`, silently. (On the
/// auto-detect path `TENTRY` is a reserved column and a clause on it never fires.)
#[test]
fn a_rule_does_not_decide_a_record_on_an_unreadable_tentry() {
    let read = |cell: &str, clause: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,TENTRY,WT\n\
             1,0,.,1,1,100,1,0,70\n\
             1,1,5.0,0,0,.,1,0,70\n\
             1,2,4.0,0,0,.,1,{cell},70\n"
        ));
        let decls = vec![CovariateDecl {
            name: "WT".to_string(),
            kind: CovariateKind::Continuous,
            levels: None,
        }];
        let filter = SelectionFilter::from_opts(&[clause.to_string()], &[], &[])
            .unwrap_or_else(|e| panic!("filter: {e}"));
        read_nonmem_csv_with_covariates_filtered(f.path(), &decls, &[], None, &filter)
            .map(|(pop, _)| pop)
    };
    // Not a TTE row, so the cell is not read without a clause on it.
    let plain = read("abc", "TIME == 99").unwrap_or_else(|e| panic!("plain: {e}"));
    assert_eq!(plain.subjects[0].observations, vec![5.0, 4.0]);
    assert_eq!(
        read("abc", "TENTRY == 0").unwrap_err(),
        "subject 1, time 2: the [data_selection] rule \"ignore: TENTRY == 0\" decides this \
         record on TENTRY=\"abc\", which is not a number. Correct the cell."
    );
    // Straddle: the clause is live on this path — a real `1` is kept, a real `0`
    // removed with the others.
    let one = read("1", "TENTRY == 0").unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(one.subjects[0].observations, vec![4.0]);
    let zero = read("0", "TENTRY == 0").unwrap_or_else(|e| panic!("{e}"));
    assert!(zero.subjects.is_empty(), "every record has TENTRY 0");
}

/// #1501 review, finding 3: the covariate table echoes every input record, one the
/// filter removed included, and the reader does not check a removed record. Its
/// unreadable `TIME` is echoed as `NaN`, the table's missing encoding, not as a
/// fabricated `0`. The readable twin on the same removed record is echoed as written.
#[test]
fn the_covariate_table_echoes_an_unreadable_time_on_a_removed_record_as_nan() {
    let read = |time: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,WT,STUDY\n\
             1,0,.,1,1,100,1,70,1\n\
             1,1,5.0,0,0,.,1,70,1\n\
             1,{time},4.0,0,0,.,1,70,2\n"
        ));
        let decls = vec![CovariateDecl {
            name: "WT".to_string(),
            kind: CovariateKind::Continuous,
            levels: None,
        }];
        let filter = SelectionFilter::from_opts(&["STUDY == 2".to_string()], &[], &[])
            .unwrap_or_else(|e| panic!("filter: {e}"));
        read_nonmem_csv_with_covariates_filtered(f.path(), &decls, &[], None, &filter)
            .unwrap_or_else(|e| panic!("TIME={time}: {e}"))
    };
    let (pop, table) = read("abc");
    assert_eq!(pop.subjects[0].observations, vec![5.0], "STUDY 2 is removed");
    let times: Vec<f64> = table.rows.iter().map(|r| r.time).collect();
    assert_eq!(times.len(), 3, "the table echoes the removed record too");
    assert_eq!(&times[..2], &[0.0, 1.0]);
    assert!(times[2].is_nan(), "unreadable TIME echoed as {}", times[2]);
    let (_, table) = read("2");
    assert_eq!(table.rows[2].time, 2.0);
}

/// #1501 review, finding 5: the range each message names is the type the column is
/// read in, so `70000` in `FREMTYPE` is not told it "is not a non-negative whole
/// number". Tied to the type maxima so a type change reddens here.
#[test]
fn unsigned_range_phrases_name_the_type_maximum() {
    assert_eq!(NOT_A_U32, format!("a whole number from 0 to {}", u32::MAX));
    assert_eq!(NOT_A_U16, format!("a whole number from 0 to {}", u16::MAX));
    assert_eq!(NOT_A_USIZE, format!("a whole number from 0 to {}", usize::MAX));
    // The largest value in range reads; one past it is unreadable.
    for (spec, max) in [(&EVID_CELL, u64::from(u32::MAX)), (&FREMTYPE_CELL, u64::from(u16::MAX))] {
        assert!((spec.holds)(&max.to_string()), "{} {max}", spec.name);
        assert!(!(spec.holds)(&(max + 1).to_string()), "{} {max}+1", spec.name);
    }
}

/// #1501, `SS` in the `[data_selection]` context, which reads it as a count: `1.5`
/// read there as 0 (not steady state). On an observation record, which never
/// reads `SS`, the cell is accepted; a clause that reads `SS` is refused.
#[test]
fn a_fractional_ss_is_not_decided_on_by_a_data_selection_rule() {
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT,SS\n\
               1,0,.,1,1,100,1,0\n\
               1,1,5.0,0,0,.,1,1.5\n";
    let pop = read_unreadable(csv, None).unwrap_or_else(|e| panic!("unfiltered: {e}"));
    assert_eq!(pop.subjects[0].observations, vec![5.0]);
    assert_eq!(
        read_unreadable(csv, Some("SS == 1")).unwrap_err(),
        "subject 1, time 1: the [data_selection] rule \"ignore: SS == 1\" decides this \
         record on SS=\"1.5\", which is not a supported steady-state code; expected 0 (not \
         steady state) or 1 (reset then dose to steady state). Correct the cell."
    );
}

/// #1541 review, finding 2: on a *dose* record the filter-context `SS` check runs
/// before `validate_ss` whenever a rule reads `SS`, so its message must tell the
/// user what `SS` accepts, as `validate_ss` does — not the type the context reads
/// the cell in (`a whole number from 0 to 18446744073709551615`). Both sides of
/// the gate in one test: the same cell with no rule reaches `validate_ss`, and
/// the two messages name the codes in the same words, pinned to one constant.
#[test]
fn the_filter_context_ss_message_names_the_codes_validate_ss_accepts() {
    assert_eq!(SS_FILTER_CELL.what, NOT_AN_SS_CODE);
    assert!(NOT_AN_SS_CODE.ends_with(SS_CODES), "{NOT_AN_SS_CODE:?}");
    for cell in ["1.5", "-1"] {
        let csv = format!(
            "ID,TIME,DV,EVID,MDV,AMT,CMT,SS\n\
             1,0,.,1,1,100,1,{cell}\n\
             1,1,5.0,0,0,.,1,0\n"
        );
        // With a rule that reads SS: the filter-context check, naming the codes.
        assert_eq!(
            read_unreadable(&csv, Some("SS == 1")).unwrap_err(),
            format!(
                "subject 1, time 0: the [data_selection] rule \"ignore: SS == 1\" decides \
                 this record on SS=\"{cell}\", which is not {NOT_AN_SS_CODE}. Correct the cell."
            ),
            "SS={cell}"
        );
        // Without one: `validate_ss`, in the same words.
        assert_eq!(
            read_unreadable(&csv, None).unwrap_err(),
            format!("subject 1, time 0: SS={cell} is not {NOT_AN_SS_CODE}."),
            "SS={cell}"
        );
    }
}

/// #1541 review, finding 3: a record removed by a rule that does not read the cell
/// its record type rests on is tallied in the catch-all bucket, not as the reader's
/// fallback says. `EVID=abc` and `MDV=abc` both read as 0, so the record used to
/// count as an excluded observation; `AMT=abc` on a dataset with no `EVID` column
/// likewise. One leg per cell, each with its readable control, so a regression
/// names its cell.
#[test]
fn a_removed_record_of_unreadable_type_is_tallied_as_other() {
    let tally = |csv: &str, tag: &str| {
        let pop = read_unreadable(csv, Some("TIME == 1")).unwrap_or_else(|e| panic!("{tag}: {e}"));
        assert_eq!(pop.subjects[0].observations, vec![4.0], "{tag}: record 2 must be removed");
        let e = pop.exclusions.as_ref().expect(tag);
        (e.n_obs_excluded, e.n_dose_excluded, e.n_other_excluded)
    };
    let no_evid = |amt: &str| {
        format!(
            "ID,TIME,DV,MDV,AMT\n\
             1,0,.,1,100\n\
             1,1,5.0,0,{amt}\n\
             1,2,4.0,0,.\n"
        )
    };
    for (tag, csv, want) in [
        ("EVID=0 control", unreadable_fixture("EVID", 1, "0"), (1, 0, 0)),
        ("EVID=abc", unreadable_fixture("EVID", 1, "abc"), (0, 0, 1)),
        ("MDV=0 control", unreadable_fixture("MDV", 1, "0"), (1, 0, 0)),
        ("MDV=abc", unreadable_fixture("MDV", 1, "abc"), (0, 0, 1)),
        ("no EVID, AMT=. control", no_evid("."), (1, 0, 0)),
        ("no EVID, AMT=abc", no_evid("abc"), (0, 0, 1)),
    ] {
        assert_eq!(tally(&csv, tag), want, "{tag}: (obs, dose, other)");
    }
}

/// #1501 review of #1502: `data-selection.qmd` claimed a missing cell "never matches
/// a comparison on that column". True for `DV`, `AMT`, `RATE` and `II`, which the
/// filter context reads as `NaN`; false for `TIME`, `EVID`, `MDV`, `SS` and `CENS`,
/// which read a missing cell as their default `0`. Pinned both ways, per column, on
/// the observation record at TIME 2, so the corrected page cannot drift: each clause
/// `COL == 0` removes the record when the cell is `.` for the second group, and
/// keeps it for the first.
#[test]
fn missing_cells_in_defaulted_columns_match_a_zero_clause() {
    for (col, matches) in [
        ("TIME", true),
        ("EVID", true),
        ("MDV", true),
        ("SS", true),
        ("CENS", true),
        ("DV", false),
        ("AMT", false),
        ("RATE", false),
        ("II", false),
    ] {
        let mut header: Vec<&str> = UNREADABLE_HEADER.to_vec();
        header.push("CENS");
        let mut csv = header.join(",");
        // The dose sits at TIME 1 so a `TIME == 0` clause can only match the
        // record under test.
        csv.push_str("\n1,1,.,1,1,100,1,0,0,0,0,.,0");
        csv.push_str("\n1,2,5.0,0,0,.,1,.,.,.,.,0,0");
        csv.push_str("\n1,3,4.0,0,0,.,1,.,.,.,.,0,0\n");
        // Blank the column on the record at TIME 2 (the third line).
        let c = header.iter().position(|h| *h == col).unwrap();
        let mut lines: Vec<String> = csv.lines().map(str::to_string).collect();
        let mut cells: Vec<&str> = lines[2].split(',').collect();
        cells[c] = ".";
        lines[2] = cells.join(",");
        let csv = lines.join("\n") + "\n";

        let clause = format!("{col} == 0");
        let pop = read_unreadable(&csv, Some(&clause)).unwrap_or_else(|e| panic!("{col}: {e}"));
        // Counted as the filter excluded them, not as observations left: a blank DV
        // row is skipped by the reader (`W_MISSING_DV`) whether or not a clause
        // matched it. For EVID/MDV/SS/CENS the clause also matches the other
        // observation's written `0`.
        let excluded = pop.exclusions.as_ref().map_or(0, |e| e.n_obs_excluded);
        let want = match (matches, matches!(col, "EVID" | "MDV" | "SS" | "CENS")) {
            (true, true) => 2,
            (true, false) => 1,
            (false, _) => 0,
        };
        assert_eq!(excluded, want, "{col}: `{clause}` on a missing cell");
    }
}

/// #1501, a dataset with no `EVID` column: the record type is inferred from `AMT`
/// (#262), so every record reads `AMT`, and a clause on `EVID` reads it too. The
/// straddle is the `EVID`-carrying twin, where only a dose record reads `AMT` and
/// the same cell on an observation record is accepted.
#[test]
fn an_unreadable_amt_is_read_by_every_record_when_evid_is_inferred_from_it() {
    let no_evid = "ID,TIME,DV,MDV,AMT\n\
                   1,0,.,1,100\n\
                   1,1,5.0,0,abc\n\
                   1,2,4.0,0,.\n";
    assert_eq!(
        read_unreadable(no_evid, None).unwrap_err(),
        "subject 1, time 1: AMT=\"abc\" is not a number. Correct the cell, or remove the \
         record with a [data_selection] rule that does not read AMT or EVID (inferred from \
         AMT, as this dataset has no EVID column)."
    );
    assert_eq!(
        read_unreadable(no_evid, Some("EVID == 1")).unwrap_err(),
        "subject 1, time 1: the [data_selection] rule \"ignore: EVID == 1\" decides this \
         record on AMT=\"abc\", which is not a number. Correct the cell."
    );
    let pop =
        read_unreadable(no_evid, Some("TIME == 1")).unwrap_or_else(|e| panic!("removed: {e}"));
    assert_eq!(pop.subjects[0].observations, vec![4.0]);

    let with_evid = "ID,TIME,DV,EVID,MDV,AMT\n\
                     1,0,.,1,1,100\n\
                     1,1,5.0,0,0,abc\n\
                     1,2,4.0,0,0,.\n";
    let pop = read_unreadable(with_evid, None).unwrap_or_else(|e| panic!("with EVID: {e}"));
    assert_eq!(pop.subjects[0].observations, vec![5.0, 4.0]);
}

/// #1501, `TENTRY` on a TTE row: an unparseable cell read as 0 — no left
/// truncation. A missing cell still does.
#[cfg(feature = "survival")]
#[test]
fn an_unreadable_tentry_is_an_error_on_a_tte_row() {
    use std::collections::HashSet;
    let tte: HashSet<usize> = [1].into_iter().collect();
    let routing = ObsRouting::tte_and_discrete(&tte, &HashSet::new());
    let read = |tentry: &str| {
        let f = write_csv(&format!(
            "ID,TIME,DV,EVID,AMT,CMT,MDV,TENTRY\n\
             1,20,1,0,.,1,0,{tentry}\n"
        ));
        read_nonmem_csv_routed(f.path(), None, None, &[], None, None, &routing, &[])
            .map(|(pop, _)| pop)
    };
    assert_eq!(
        read("abc").unwrap_err(),
        "subject 1, time 20: TENTRY=\"abc\" is not a number. Correct the cell, or remove \
         the record with a [data_selection] rule that does not read TENTRY."
    );
    read(".").unwrap_or_else(|e| panic!("missing TENTRY: {e}"));
}

/// #1969: a pk-only row the reader moves one ULP below a co-timed dose keeps the TIME it was
/// written with, which is what `[individual_parameters]` reads there.
#[test]
fn a_moved_pk_only_row_keeps_its_written_time() {
    // EVID=2 at t=4 listed before the dose there: the #1810 pass moves it to 4⁻.
    let s = tie_subject("1,0,.,1,1,100,1\n1,4,.,2,1,.,2\n1,4,.,1,1,100,2\n1,8,5,0,0,.,2\n");
    assert_eq!(s.pk_only_times, vec![4.0_f64.next_down()], "moved");
    assert_eq!(s.pk_only_raw_times, vec![4.0], "the written TIME is kept");
    assert_eq!(s.param_time_pk_only(0), 4.0);
    assert!(s.reset_period_times.is_empty(), "no reset period");
}

/// #1969: every dose and reset row of a period that restarts `TIME` keeps its written time,
/// exactly, across two restarts and an `ADDL` train; a pk-only row there does too. Decimal
/// times, so `engine − offset` would round for some of them (asserted, so the fixture keeps
/// testing the stored table).
#[test]
fn a_reset_period_keeps_the_written_time_of_its_dose_and_reset_rows() {
    let f = write_csv(
        "ID,TIME,DV,EVID,MDV,AMT,CMT,II,ADDL\n\
         1,0,.,1,1,100,1,.,.\n\
         1,72.1,5,0,0,.,1,.,.\n\
         1,0.1,.,4,1,100,1,.,.\n\
         1,10.7,.,2,1,.,1,.,.\n\
         1,24.3,.,1,1,100,1,12.1,1\n\
         1,30.7,4,0,0,.,1,.,.\n\
         1,2,.,3,1,.,1,.,.\n\
         1,5.2,.,1,1,100,1,.,.\n\
         1,6.9,3,0,0,.,1,.,.\n",
    );
    let s = read_nonmem_csv(f.path(), None, None).unwrap().subjects.remove(0);
    // Both restarts shift: every later row runs past the period before it.
    assert_eq!(s.reset_times.len(), 2);
    assert!(s.reset_times[0] > 72.1 && s.reset_times[1] > s.doses[3].time);

    let doses: Vec<f64> = s.doses.iter().map(|d| s.param_time_at(d.time)).collect();
    assert_eq!(doses, vec![0.0, 0.1, 24.3, 24.3 + 12.1, 5.2]);
    let resets: Vec<f64> = s.reset_times.iter().map(|&t| s.param_time_at(t)).collect();
    assert_eq!(resets, vec![0.1, 2.0]);
    // #1909: the train's implied dose runs under the next record, the reset at written 2.
    assert_eq!(s.doses[3].implied.map(|i| (i.parent, i.param_time)), Some((2, 2.0)));
    assert_eq!(s.dose_param_time(3), 2.0);
    assert_eq!(s.pk_only_raw_times, vec![10.7]);
    assert_eq!(s.param_time_pk_only(0), 10.7);
    assert_eq!(s.obs_raw_times, vec![72.1, 30.7, 6.9]);

    // The table is load-bearing: for at least one row the subtraction is not the written time.
    let offset = s.reset_times[0] - 0.1;
    assert!(
        s.doses[1..4].iter().zip(&doses[1..4]).any(|(d, &w)| d.time - offset != w),
        "every row round-trips through the subtraction; pick times that do not"
    );
}

/// #1854: an endpoint row's covariate is kept as an `endpoint_covariates` snapshot — one
/// per kept row, in reading order — so a covariate that changes **only** on endpoint rows
/// is time-varying. The dose carries `WT = 70` and the change to `90` is on endpoint rows
/// alone, for a discrete-state CMT (3) and, under `survival`, a TTE CMT (4). Each arm
/// asserts its own snapshots, so dropping either reader push reddens the arm that names
/// it. The constant-`WT` control keeps the field empty, like the other snapshots.
#[test]
fn endpoint_rows_keep_their_covariate_snapshot() {
    let wt = |v: f64| HashMap::from([("WT".to_string(), v)]);
    // Only the `survival`-gated arm below pushes to it.
    #[cfg_attr(not(feature = "survival"), allow(unused_mut))]
    let mut arms: Vec<(&str, ObsRouting, &str)> = vec![(
        "discrete",
        ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() },
        "ID,TIME,DV,EVID,MDV,AMT,CMT,WT\n\
         1,0,.,1,1,100,1,70\n\
         1,1,0,0,0,.,3,70\n\
         1,2,1,0,0,.,3,90\n",
    )];
    #[cfg(feature = "survival")]
    arms.push((
        "tte",
        ObsRouting { tte: [3].into_iter().collect(), ..Default::default() },
        "ID,TIME,DV,EVID,MDV,AMT,CMT,WT\n\
         1,0,.,1,1,100,1,70\n\
         1,1,0,0,0,.,3,70\n\
         1,2,1,0,0,.,3,90\n",
    ));
    for (name, routing, csv) in arms {
        let f = write_csv(csv);
        let pop = read_nonmem_csv_filtered_routed(f.path(), &routing).unwrap();
        let subj = &pop.subjects[0];
        assert_eq!(
            subj.endpoint_covariates,
            vec![wt(70.0), wt(90.0)],
            "{name}: one LOCF snapshot per endpoint row"
        );
        assert_eq!(subj.time_varying_covariate_names(), vec!["WT".to_string()], "{name}");
        let constant = write_csv(&csv.replace(",90\n", ",70\n"));
        let pop = read_nonmem_csv_filtered_routed(constant.path(), &routing).unwrap();
        assert!(
            pop.subjects[0].endpoint_covariates.is_empty(),
            "{name}: no TV covariate, no snapshots"
        );
    }
}

// ── compartment on/off records (#2732) ───────────────────────────────────

const TOGGLE_HEAD: &str = "ID,TIME,DV,EVID,AMT,CMT,MDV\n";

fn toggled(rows: &str) -> crate::types::Subject {
    let f = write_csv(&format!("{TOGGLE_HEAD}{rows}"));
    read_nonmem_csv(f.path(), None, None).unwrap().subjects.remove(0)
}

#[test]
fn a_negative_cmt_on_an_evid2_row_is_an_off_record() {
    let s = toggled("1,0,.,1,100,1,1\n1,4,.,2,.,-2,1\n1,6,.,2,.,2,1\n1,8,10,0,.,2,0\n");
    assert_eq!(s.pk_only_times, [4.0, 6.0]);
    let got: Vec<_> = s.cmt_toggles.iter().map(|c| (c.pk_only, c.state, c.on)).collect();
    assert_eq!(got, [(0, 1, false), (1, 1, true)]);
    assert!(s.has_cmt_toggles() && s.has_state_events() && !s.has_resets());
}

#[test]
fn a_float_formatted_negative_cmt_is_an_off_record() {
    let s = toggled("1,0,.,1,100,1,1\n1,4,.,2,.,-2.0,1\n1,8,10,0,.,1,0\n");
    assert_eq!(s.cmt_toggles[0].state, 1);
    assert!(!s.cmt_toggles[0].on);
}

/// The covariate marker every older dataset carries must keep its engine: a positive `CMT`
/// on an `EVID=2` row is only a record when something is off to turn on.
#[test]
fn an_on_row_with_no_off_row_is_a_plain_marker() {
    let s = toggled("1,0,.,1,100,1,1\n1,4,.,2,.,1,1\n1,8,10,0,.,1,0\n");
    assert!(s.cmt_toggles.is_empty());
    assert!(!s.has_state_events());
    assert_eq!(s.doses[0].off_at, f64::INFINITY);
}

#[test]
fn cmt_zero_and_minus_zero_are_not_toggles() {
    let s =
        toggled("1,0,.,1,100,1,1\n1,3,.,2,.,-2,1\n1,4,.,2,.,0,1\n1,5,.,2,.,-0,1\n1,8,10,0,.,1,0\n");
    assert_eq!(s.cmt_toggles.len(), 1, "{:?}", s.cmt_toggles);
}

/// NONMEM 7.5.1 stops on each of these (`nonmem_anchor/cmt_toggle_gen.py` for what it
/// accepts). Each row names its own record, so a shared arm cannot pass for all of them.
#[test]
fn a_negative_cmt_off_an_evid2_row_is_refused() {
    for (row, evid) in [
        ("1,4,30,0,.,-2,0", 0),
        ("1,4,.,0,.,-2,1", 0),
        ("1,4,.,1,50,-2,1", 1),
        ("1,4,.,3,.,-2,1", 3),
        ("1,4,.,4,50,-2,1", 4),
    ] {
        let f = write_csv(&format!("{TOGGLE_HEAD}1,0,.,1,100,1,1\n{row}\n1,8,10,0,.,1,0\n"));
        let err = read_nonmem_csv(f.path(), None, None).unwrap_err();
        assert!(err.starts_with("E_NEGATIVE_CMT"), "{err}");
        assert!(err.contains(&format!("`CMT=-2` on an `EVID={evid}` record")), "{err}");
        assert!(err.contains("only valid on an `EVID=2` row"), "{err}");
    }
}

/// An observation before the off row reads the amount and one after it reads zero, so
/// their order has to survive onto the engines' timeline, where a tie sorts by kind.
#[test]
fn an_observation_before_an_off_row_stays_before_it() {
    let s =
        toggled("1,0,.,1,100,1,1\n1,4,30,0,.,2,0\n1,4,.,2,.,-2,1\n1,4,.,2,.,2,1\n1,4,0,0,.,2,0\n");
    let (first, second) = (s.obs_times[0], s.obs_times[1]);
    let (off, on) = (s.pk_only_times[0], s.pk_only_times[1]);
    assert!(first < off, "{first} {off}");
    assert!(off <= on && on <= second, "{off} {on} {second}");
    assert_eq!(s.obs_raw_times, [4.0, 4.0]);
}

#[test]
fn an_off_row_before_a_dose_goes_below_it_and_keeps_the_dose_live() {
    let s = toggled("1,0,.,1,100,1,1\n1,4,.,2,.,-2,1\n1,4,.,1,20,2,1\n1,6,10,0,.,2,0\n");
    assert!(s.pk_only_times[0] < 4.0);
    assert_eq!(s.doses[1].time, 4.0);
    assert_eq!(s.with_cmt_cutoffs().doses[1].off_at, f64::INFINITY);
}

#[test]
fn an_off_row_after_a_dose_goes_above_it_and_stops_the_dose() {
    let s = toggled("1,0,.,1,100,1,1\n1,4,.,1,20,2,1\n1,4,.,2,.,-2,1\n1,4,5,0,.,1,0\n");
    assert!(s.pk_only_times[0] > 4.0);
    assert_eq!(s.doses[1].time, 4.0);
    assert_eq!(s.with_cmt_cutoffs().doses[1].off_at, s.pk_only_times[0]);
    // The observation listed after the row stays after it.
    assert!(s.obs_times[0] >= s.pk_only_times[0]);
}

#[test]
fn an_off_row_only_stops_doses_into_its_own_compartment() {
    let s = toggled("1,0,.,1,100,1,1\n1,1,.,1,50,2,1\n1,3,.,2,.,-2,1\n1,8,10,0,.,1,0\n");
    let cut = s.with_cmt_cutoffs();
    assert_eq!(cut.doses[0].off_at, f64::INFINITY);
    assert_eq!(cut.doses[1].off_at, 3.0);
}

/// An off row past an implied dose counts from the row that scheduled the train.
#[test]
fn an_off_row_stops_the_rest_of_an_addl_train() {
    let f = write_csv(
        "ID,TIME,DV,EVID,AMT,CMT,MDV,II,ADDL\n1,0,.,1,10,2,1,2,3\n1,3,.,2,.,-2,1,0,0\n1,9,1,0,.,1,0,0,0\n",
    );
    let s = read_nonmem_csv(f.path(), None, None).unwrap().subjects.remove(0);
    let cut = s.with_cmt_cutoffs();
    let got: Vec<(f64, f64)> = cut.doses.iter().map(|d| (d.time, d.off_at)).collect();
    assert_eq!(got, [(0.0, 3.0), (2.0, 3.0), (4.0, 3.0), (6.0, 3.0)]);
}

/// Reads `rows` (under [`TOGGLE_HEAD`]) with CMT 3 routed to a count endpoint.
fn toggled_count(rows: &str) -> crate::types::Subject {
    let f = write_csv(&format!("{TOGGLE_HEAD}{rows}"));
    let routing = ObsRouting { count: [3].into_iter().collect(), ..Default::default() };
    read_nonmem_csv_routed(f.path(), None, None, &[], None, None, &routing, &[])
        .unwrap()
        .0
        .subjects
        .remove(0)
}

fn count_times(s: &crate::types::Subject) -> Vec<f64> {
    s.obs_records
        .iter()
        .map(|r| match r {
            crate::types::ObsRecord::Count { time, .. } => *time,
            other => panic!("{other:?}"),
        })
        .collect()
}

/// #2568: a non-Gaussian record reads the state as an observation does, so a count row
/// listed before a co-timed dose goes below it when an on/off row shares the tie too.
#[test]
fn a_count_record_before_a_dose_at_a_toggle_tie_stays_before_it() {
    let s = toggled_count("1,0,.,1,100,1,1\n1,4,1,0,.,3,0\n1,4,.,1,20,2,1\n1,4,.,2,.,-2,1\n");
    assert_eq!(s.doses[1].time, 4.0);
    assert!(count_times(&s)[0] < 4.0, "{:?}", count_times(&s));
    // Listed after the dose, it reads the dose, and stays before the off row after it.
    let s = toggled_count("1,0,.,1,100,1,1\n1,4,.,1,20,2,1\n1,4,1,0,.,3,0\n1,4,.,2,.,-2,1\n");
    assert_eq!(count_times(&s), [4.0]);
    assert!(s.pk_only_times.iter().any(|&t| t > 4.0), "the off row goes above the tie");
}

/// #2568 outside a toggle tie: a count row before every co-timed dose goes one ULP below
/// the tie, and one between two doses runs with the first the tie gap below the second.
#[test]
fn a_count_record_follows_file_order_at_a_dose_tie() {
    let s = toggled_count("1,0,.,1,100,1,1\n1,4,1,0,.,3,0\n1,4,.,1,20,1,1\n");
    assert_eq!(count_times(&s), [4.0_f64.next_down()]);
    assert_eq!(s.doses[1].time, 4.0, "no dose moves for a record before every dose");
    let s = toggled_count("1,0,.,1,100,1,1\n1,4,.,1,20,1,1\n1,4,1,0,.,3,0\n1,4,.,1,20,1,1\n");
    assert_eq!(count_times(&s), [4.0 - RESET_TIE_GAP]);
    assert_eq!(dose_times(&s), [0.0, 4.0 - RESET_TIE_GAP, 4.0]);
    // One before every dose goes one ULP below the part that moves.
    let s = toggled_count(
        "1,0,.,1,100,1,1\n1,4,1,0,.,3,0\n1,4,.,1,20,1,1\n1,4,1,0,.,3,0\n1,4,.,1,20,1,1\n",
    );
    let down = 4.0 - RESET_TIE_GAP;
    assert_eq!(count_times(&s), [down.next_down(), down]);
}

/// Reads `rows` (under [`TOGGLE_HEAD`]) with CMT 3 routed by `routing`.
fn routed(rows: &str, routing: &ObsRouting) -> Result<crate::types::Subject, String> {
    let f = write_csv(&format!("{TOGGLE_HEAD}{rows}"));
    read_nonmem_csv_routed(f.path(), None, None, &[], None, None, routing, &[])
        .map(|(mut pop, _)| pop.subjects.remove(0))
}

fn record_times(s: &crate::types::Subject) -> Vec<f64> {
    s.obs_records.iter().map(record_time).collect()
}

/// #3593: a non-Gaussian record listed after a co-timed reset and before a dose reads
/// the reset. The record and the reset run `RESET_TIE_GAP` below the tie and the dose
/// stays at it. On `main` the reset stayed at the tie, after the record. One ULP below
/// would not do: the engines read a hazard there from the state after the dose.
/// With a Gaussian observation listed first, the observation and the reset go one ULP
/// below the record; on `main` all three shared the record's time.
#[test]
fn a_record_between_a_reset_and_a_dose_reads_the_reset() {
    let down = 4.0 - RESET_TIE_GAP;
    for routing in [
        ObsRouting { count: [3].into_iter().collect(), ..Default::default() },
        ObsRouting { discrete: [3].into_iter().collect(), ..Default::default() },
        #[cfg(feature = "survival")]
        ObsRouting { tte: [3].into_iter().collect(), ..Default::default() },
    ] {
        let rows = "1,0,.,1,100,1,1\n1,4,.,3,.,1,1\n1,4,1,0,.,3,0\n1,4,.,1,20,1,1\n\
                    1,6,10,0,.,1,0\n";
        let s = routed(rows, &routing).unwrap();
        assert_eq!(record_times(&s), [down], "{routing:?}");
        assert_eq!(s.reset_times, [down], "{routing:?}");
        assert_eq!(dose_times(&s), [0.0, 4.0], "{routing:?}");
        // The moved reset keeps its written `TIME` for `$PK`, and so does the tie.
        for row in [(down, 4.0), (4.0, 4.0)] {
            assert!(s.reset_period_times.contains(&row), "{routing:?} {:?}", s.reset_period_times);
        }
        let rows = "1,0,.,1,100,1,1\n1,4,.,3,.,1,1\n1,4,0.5,0,.,1,0\n1,4,1,0,.,3,0\n\
                    1,4,.,1,20,1,1\n";
        let s = routed(rows, &routing).unwrap();
        assert_eq!(record_times(&s), [down], "{routing:?}");
        assert_eq!(s.obs_times, [down.next_down()], "{routing:?}");
        assert_eq!(s.reset_times, [down.next_down()], "{routing:?}");
    }
}

/// #3593: a dose of amount 0 without `SS` delivers no mass, so it does not hold a record
/// listed after it at the tie: the record goes one ULP below the tie, as before a dose,
/// and no dose moves. An `EVID=4` row with an empty `AMT` adds such a dose: after a
/// trough, the #3470 shift puts the reset and the rows after it at `T`, and an observation
/// between the reset and a dose then goes one ULP below `T` with the reset. A count there
/// would go `RESET_TIE_GAP` below `T` with the reset, onto the trough, so it is refused, as
/// is the observation once the reset row carries mass.
#[test]
fn a_zero_amount_dose_is_not_a_dose_before_the_record() {
    let count = ObsRouting { count: [3].into_iter().collect(), ..Default::default() };
    for cmt in [1, 3] {
        let times = |s: &crate::types::Subject| match cmt {
            1 => s.obs_times.clone(),
            _ => record_times(s),
        };
        let rows = format!("1,0,.,1,100,1,1\n1,4,.,1,0,1,1\n1,4,6,0,.,{cmt},0\n1,4,.,1,20,1,1\n");
        let s = routed(&rows, &count).unwrap_or_else(|e| panic!("CMT {cmt}: {e}"));
        assert_eq!(times(&s), [4.0_f64.next_down()], "CMT {cmt}");
        assert_eq!(dose_times(&s), [0.0, 4.0, 4.0], "CMT {cmt}");
        let rows = |amt: &str| {
            format!(
                "1,0,.,1,100,1,1\n1,4,5,0,.,{cmt},0\n1,4,.,4,{amt},1,1\n1,4,6,0,.,{cmt},0\n\
                 1,4,.,1,20,1,1\n"
            )
        };
        if cmt == 1 {
            let s = routed(&rows("."), &count).unwrap();
            let t = *dose_times(&s).last().unwrap();
            assert_eq!(t, 4.0 + ((4.0 + RESET_TIE_GAP) - 4.0), "the #3470 shift");
            assert_eq!(times(&s), [4.0, t.next_down()]);
            assert_eq!(s.reset_times, [t.next_down()]);
        } else {
            let err = routed(&rows("."), &count).unwrap_err();
            assert!(err.starts_with("E_TIE_TOO_CLOSE"), "{err}");
        }
        let err = routed(&rows("20"), &count).unwrap_err();
        assert!(err.starts_with("E_TIE_TOO_CLOSE"), "CMT {cmt}: {err}");
    }
    // A steady-state dose of 0 resets the system, so it still counts before the
    // observation: the observation runs with it, the tie gap below the later dose.
    let f = write_csv(
        "ID,TIME,DV,EVID,AMT,CMT,MDV,SS,II\n1,0,.,1,100,1,1,0,0\n1,4,.,1,0,1,1,1,12\n\
         1,4,5,0,.,1,0,0,0\n1,4,.,1,20,1,1,0,0\n",
    );
    let s = read_nonmem_csv(f.path(), None, None).unwrap().subjects.remove(0);
    assert_eq!(s.obs_times, [4.0 - RESET_TIE_GAP]);
    assert_eq!(dose_times(&s), [0.0, 4.0 - RESET_TIE_GAP, 4.0]);
}

/// #3593: from `TIME` 2^19 one ULP exceeds `RESET_TIE_GAP`, so the gap below a group
/// rounds to one ULP, and `same_instant` paired the observations of two groups. The
/// groups are now at least two ULPs apart.
#[test]
fn interleaved_groups_stay_two_ulps_apart_at_large_times() {
    for t in [524_288.0_f64, 1e6] {
        let rows =
            format!("1,0,.,1,100,1,1\n1,{t},.,1,20,1,1\n1,{t},5,0,.,1,0\n1,{t},.,1,20,1,1\n1,{t},6,0,.,1,0\n");
        let f = write_csv(&format!("{TOGGLE_HEAD}{rows}"));
        let s = read_nonmem_csv(f.path(), None, None).unwrap().subjects.remove(0);
        assert!(t.next_up() - t > RESET_TIE_GAP, "premise at {t}: one ULP exceeds the gap");
        assert_eq!(s.obs_times, [t.next_down().next_down(), t], "{t}");
        assert!(!s.same_instant(0, 1), "{t}");
    }
}

/// Asserts the `E_TIE_TOO_CLOSE` text for an event written within the gap before the tie
/// at `TIME` 4, and not the reset text.
fn assert_too_close_before(err: &str) {
    assert!(err.starts_with("E_TIE_TOO_CLOSE"), "{err}");
    assert!(err.contains("at `TIME` 4 a dose is listed after a co-timed record"), "{err}");
    assert!(err.contains("runs the records before that dose up to 1.0e-10 earlier"), "{err}");
    assert!(err.contains("was written within 1.0e-10 before 4."), "{err}");
    assert!(err.contains("Round the two `TIME`s apart or onto one value."), "{err}");
    assert!(!err.contains("either side") && !err.contains("reset"), "{err}");
}

/// The part of a #2568 tie that moves down may not reach another event of the subject:
/// an observation 5e-11 before the tie would then run after the moved dose. Nothing
/// moves above the tie, so one 5e-11 after it is read where it is written (#3593).
#[test]
fn a_tie_whose_moved_part_would_pass_another_event_is_refused() {
    let tie = "1,4,.,1,20,1,1\n1,4,5,0,.,1,0\n1,4,.,1,20,1,1\n";
    let rows = format!("1,0,.,1,100,1,1\n1,3.99999999995,6,0,.,1,0\n{tie}");
    let f = write_csv(&format!("{TOGGLE_HEAD}{rows}"));
    assert_too_close_before(&read_nonmem_csv(f.path(), None, None).unwrap_err());
    let rows = format!("1,0,.,1,100,1,1\n{tie}1,4.00000000005,6,0,.,1,0\n");
    let f = write_csv(&format!("{TOGGLE_HEAD}{rows}"));
    let s = read_nonmem_csv(f.path(), None, None).unwrap().subjects.remove(0);
    assert_eq!(s.obs_times, [4.0 - RESET_TIE_GAP, 4.00000000005]);
    assert_eq!(dose_times(&s), [0.0, 4.0 - RESET_TIE_GAP, 4.0]);
    // In a period that restarts `TIME`, the message names the `TIME` as written, not the
    // engine time the restart shifted it to.
    let rows =
        format!("1,0,.,1,100,1,1\n1,5,1,0,.,1,0\n1,0,.,3,.,1,1\n1,3.99999999995,6,0,.,1,0\n{tie}");
    let f = write_csv(&format!("{TOGGLE_HEAD}{rows}"));
    assert_too_close_before(&read_nonmem_csv(f.path(), None, None).unwrap_err());
}

/// #3593: a trough, then a reset at the same `TIME`, puts the reset and the rows after it
/// `RESET_TIE_GAP` later (#3470). Records between the reset and a later dose there would
/// have to run that gap earlier again, back onto the trough. That is refused with its own
/// text: the two rows are written at one `TIME`, so rounding them apart is no advice.
#[test]
fn a_tie_that_would_reach_back_past_a_shifted_reset_is_refused_as_such() {
    let count = ObsRouting { count: [3].into_iter().collect(), ..Default::default() };
    for (cmt, amt) in [(1, "20"), (3, "20"), (3, ".")] {
        let rows = format!(
            "1,0,.,1,100,1,1\n1,4,5,0,.,{cmt},0\n1,4,.,4,{amt},1,1\n1,4,6,0,.,{cmt},0\n\
             1,4,.,1,20,1,1\n"
        );
        let err = routed(&rows, &count).unwrap_err();
        let case = format!("CMT {cmt} AMT {amt}: {err}");
        assert!(err.starts_with("E_TIE_TOO_CLOSE"), "{case}");
        assert!(err.contains("at `TIME` 4 a reset is listed after another record"), "{case}");
        assert!(err.contains("runs the reset and the rows after it 1.0e-10 later."), "{case}");
        assert!(err.contains("would have to run 1.0e-10 earlier, back onto the"), "{case}");
        assert!(err.contains("cannot order the rows between the reset and the dose."), "{case}");
        assert!(err.contains("Give the reset its own `TIME`."), "{case}");
        assert!(!err.contains("Round the two"), "{case}");
    }
    // A dose with an amount between the reset and the observation refuses it as well: the
    // reset row adds no dose and the record is Gaussian (#3597 review r2, row 3).
    let rows = "1,0,.,1,100,1,1\n1,4,5,0,.,1,0\n1,4,.,3,.,1,1\n1,4,.,1,20,1,1\n1,4,6,0,.,1,0\n\
                1,4,.,1,20,1,1\n";
    let err = routed(rows, &count).unwrap_err();
    assert!(err.contains("at `TIME` 4 a reset is listed after another record"), "{err}");
    // From `TIME` 2^19 the shift is two ULPs, not the gap, and the message says so
    // (#3597 review r1, row 4).
    let t = 1e6_f64;
    let rows = format!(
        "1,0,.,1,100,1,1\n1,{t},5,0,.,3,0\n1,{t},.,4,.,1,1\n1,{t},6,0,.,3,0\n1,{t},.,1,20,1,1\n"
    );
    let err = routed(&rows, &count).unwrap_err();
    assert!(err.contains("runs the reset and the rows after it 2.3e-10 later."), "{err}");
    assert!(err.contains("would have to run 3.5e-10 earlier, back onto the"), "{err}");
}

/// The span `E_TIE_TOO_CLOSE` names is the one the groups move: one gap per group, at
/// least two ULPs each, so with two groups below the tie an event 1.5e-10 before it is
/// refused, and the message says 2.0e-10, not the single gap (#3597 review r1, row 2).
#[test]
fn a_tie_too_close_names_the_span_its_groups_move() {
    let tie = "1,4,.,1,20,1,1\n1,4,5,0,.,1,0\n1,4,.,1,20,1,1\n1,4,6,0,.,1,0\n1,4,.,1,20,1,1\n";
    let rows = format!("1,0,.,1,100,1,1\n1,3.99999999985,7,0,.,1,0\n{tie}");
    let f = write_csv(&format!("{TOGGLE_HEAD}{rows}"));
    let err = read_nonmem_csv(f.path(), None, None).unwrap_err();
    assert!(err.contains("runs the records before that dose up to 2.0e-10 earlier"), "{err}");
    assert!(err.contains("was written within 2.0e-10 before 4."), "{err}");
}

/// An observation between two doses at a tie that also holds an on/off row is refused:
/// the on/off pass cannot place it between the doses, and the #2568 pass would move a
/// dose away from the off row's place, so it would read both doses (#3545 review,
/// finding 2). Listed after both doses, nothing needs a group and the tie is read.
#[test]
fn an_interleaved_tie_with_an_off_row_is_refused() {
    let tie = |mid: &str, last: &str| {
        format!(
            "{TOGGLE_HEAD}1,0,.,1,100,1,1\n1,4,.,1,20,2,1\n{mid}1,4,.,1,20,2,1\n{last}\
             1,4,.,2,.,-2,1\n1,6,10,0,.,1,0\n"
        )
    };
    let f = write_csv(&tie("1,4,5,0,.,1,0\n", ""));
    let err = read_nonmem_csv(f.path(), None, None).unwrap_err();
    assert!(err.starts_with("E_CMT_TOGGLE_TIE"), "{err}");
    assert!(err.contains("at `TIME` 4 a dose is listed after"), "{err}");
    assert!(err.contains("Give the on/off row its own `TIME`"), "{err}");
    let f = write_csv(&tie("", "1,4,5,0,.,1,0\n"));
    let s = read_nonmem_csv(f.path(), None, None).unwrap().subjects.remove(0);
    assert_eq!(dose_times(&s), [0.0, 4.0, 4.0]);
}

#[test]
fn a_toggle_no_timeline_can_place_is_refused() {
    let between_doses = "1,4,.,1,20,1,1\n1,4,.,2,.,-2,1\n1,4,.,1,20,2,1\n1,8,10,0,.,1,0\n";
    let f = write_csv(&format!("{TOGGLE_HEAD}1,0,.,1,100,1,1\n{between_doses}"));
    let err = read_nonmem_csv(f.path(), None, None).unwrap_err();
    assert!(err.starts_with("E_CMT_TOGGLE_TIE"), "{err}");
    assert!(err.contains("Give the on/off row its own `TIME`"), "{err}");
    // A reset, the row, then a dose: the row would have to go below the reset.
    let after_reset = "1,4,.,3,.,1,1\n1,4,.,2,.,-2,1\n1,4,.,1,20,2,1\n1,8,10,0,.,1,0\n";
    let f = write_csv(&format!("{TOGGLE_HEAD}1,0,.,1,100,1,1\n{after_reset}"));
    let err = read_nonmem_csv(f.path(), None, None).unwrap_err();
    assert!(err.starts_with("E_CMT_TOGGLE_TIE"), "{err}");
}

/// A reset row sorts ahead of every co-timed record on the engines, so the file order of an
/// off row and a reset has to reach them another way: the reset goes past the off row, as a
/// reset goes past anything recorded before it at its own `TIME`.
#[test]
fn an_off_row_and_a_reset_keep_their_file_order() {
    let off_first = toggled("1,0,.,1,100,1,1\n1,4,.,2,.,-2,1\n1,4,.,3,.,1,1\n1,6,10,0,.,2,0\n");
    assert!(off_first.pk_only_times[0] < off_first.reset_times[0]);
    let reset_first = toggled("1,0,.,1,100,1,1\n1,4,.,3,.,1,1\n1,4,.,2,.,-2,1\n1,6,10,0,.,1,0\n");
    assert_eq!(reset_first.pk_only_times[0], reset_first.reset_times[0]);
}

/// #3369: the covariate table marks each record the fit did not use — one an
/// `ignore` clause removed, every record of an `ignore_subjects` subject, and every
/// record of a subject the filter emptied of doses and observations, the EVID=2
/// record the filter kept included — and only those. Subject 4 follows the
/// removed subjects, so a wrong row offset reddens its marks.
#[test]
fn the_covariate_table_marks_records_the_fit_did_not_use() {
    let f = write_csv(
        "ID,TIME,DV,EVID,MDV,AMT,CMT,WT,STUDY\n\
         1,0,.,1,1,100,1,70,1\n\
         1,1,5.0,0,0,.,1,70,1\n\
         1,2,4.0,0,0,.,1,70,2\n\
         2,0,.,1,1,100,1,80,1\n\
         2,1,6.0,0,0,.,1,80,1\n\
         3,0,.,1,1,100,1,90,2\n\
         3,1,7.0,0,0,.,1,90,2\n\
         3,2,.,2,1,.,1,90,1\n\
         4,0,.,1,1,100,1,60,1\n\
         4,1,8.0,0,0,.,1,60,2\n\
         4,2,9.0,0,0,.,1,60,1\n",
    );
    let decls = vec![decl("WT", CovariateKind::Continuous)];
    let filter = SelectionFilter::from_opts(&["STUDY == 2".to_string()], &[], &["2".to_string()])
        .unwrap_or_else(|e| panic!("filter: {e}"));
    let (pop, table) =
        read_nonmem_csv_with_covariates_filtered(f.path(), &decls, &[], None, &filter)
            .unwrap_or_else(|e| panic!("{e}"));
    let ids: Vec<&str> = pop.subjects.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["1", "4"], "premise: subjects 2 and 3 are dropped");
    let used: Vec<bool> = table.rows.iter().map(|r| r.used).collect();
    assert_eq!(
        used,
        [true, true, false, false, false, false, false, false, true, false, true],
        "rows: {:?}",
        table.rows
    );
}

/// #3369: with no `[data_selection]`, every record is used.
#[test]
fn the_covariate_table_marks_every_record_used_without_a_filter() {
    let f = write_csv(
        "ID,TIME,DV,EVID,AMT,WT\n\
         1,0,.,1,100,70\n\
         1,1,5.0,0,.,70\n",
    );
    let decls = vec![decl("WT", CovariateKind::Continuous)];
    let (_pop, table) = read_nonmem_csv_with_covariates(f.path(), &decls, &[], None).unwrap();
    assert!(table.rows.iter().all(|r| r.used), "{:?}", table.rows);
}

// ── #3493: a filter reads one of two columns spelt alike by the `[derived]` rule ──

/// `n` subjects, each a dose and an observation, under `headers` (after the
/// standard `ID,TIME,DV,EVID,AMT`) with every row carrying `cells`.
fn case_twin_csv(n: usize, headers: &str, cells: &str) -> NamedTempFile {
    let mut csv = format!("ID,TIME,DV,EVID,AMT,{headers}\n");
    for id in 1..=n {
        csv += &format!("{id},0,.,1,100,{cells}\n{id},1,5.0,0,.,{cells}\n");
    }
    write_csv(&csv)
}

fn ignoring(clause: &str) -> SelectionFilter {
    SelectionFilter::from_opts(&[clause.to_string()], &[], &[]).expect("clause parses")
}

/// T3: a string comparison reads the header spelt as written, in either header
/// order. Before #3493 the raw-cell map was keyed lowercased, so the later header
/// won: `FLAG,flag` read `flag`, `flag,FLAG` read `FLAG`. Here `FLAG` holds `C`
/// in both orders, so `FLAG == C` drops every record. Mutation: key the map by
/// `name.to_lowercase()` again (the first order keeps every subject).
#[test]
fn a_string_filter_reads_the_header_spelt_as_written_in_either_order() {
    for (headers, cells) in [("FLAG,flag", "C,D"), ("flag,FLAG", "D,C")] {
        let f = case_twin_csv(4, headers, cells);
        let pop = read_nonmem_csv_filtered(f.path(), None, None, &ignoring("FLAG == C"))
            .unwrap_or_else(|e| panic!("{headers}: {e}"));
        assert!(pop.subjects.is_empty(), "{headers}: reads `FLAG` (C), so drops all");
        let pop = read_nonmem_csv_filtered(f.path(), None, None, &ignoring("flag == C"))
            .unwrap_or_else(|e| panic!("{headers}: {e}"));
        assert_eq!(pop.subjects.len(), 4, "{headers}: `flag` (D) keeps every subject");
    }
}

/// T4: a read two headers match only by case, neither as written, is refused
/// before any row is read, under each key, naming the key, the clause, the read
/// as written and both headers sorted. Mutations: the `Ambiguous` arm returning
/// the first match; deleting any sentence of the message.
#[test]
fn an_ambiguous_filter_column_is_refused_naming_the_key_and_both_headers() {
    let f = case_twin_csv(2, "bW,Bw", "20,40");
    let err = read_nonmem_csv_filtered(f.path(), None, None, &ignoring("BW >= 30")).unwrap_err();
    assert_eq!(
        err,
        "E_FILTER_AMBIGUOUS_COLUMN: [data_selection] ignore condition \"BW >= 30\" reads \
         `BW`, which matches the data columns `Bw` and `bW` but none of them as written: a \
         name reads the key spelt exactly as written, otherwise the single key it is the \
         all-upper- or all-lower-case spelling of. Write one of them as it is spelt."
    );
    assert!(!err.contains("[derived]") && !err.contains("E_DERIVED"), "{err}");
    let accept = SelectionFilter::from_opts(&[], &["BW < 30".to_string()], &[]).unwrap();
    let err = read_nonmem_csv_filtered(f.path(), None, None, &accept).unwrap_err();
    assert!(err.contains("accept condition \"BW < 30\" reads `BW`"), "{err}");
    assert!(!err.contains("ignore"), "{err}");
    // Resolved against the headers after the `[data]` remap: renaming `bW` away
    // leaves `Bw` the one match, read without a refusal (40, so `BW >= 30` drops all).
    let map = [("WT".to_string(), "bW".to_string())];
    let pop = read_nonmem_csv_filtered_mapped(f.path(), None, None, &ignoring("BW >= 30"), &map)
        .unwrap_or_else(|e| panic!("remapped: {e}"));
    assert!(pop.subjects.is_empty(), "`BW` reads `Bw` once `bW` is renamed to `WT`");
}

/// T5: the `[covariates]` declaration does not decide which twin a filter reads.
/// `BW = 20`, `bw = 40`, and each clause fires only on the column it names, so a
/// read of the twin or of no column at all keeps every subject. R4 shape:
/// declared `bw`, `ignore = BW < 30` reads `BW` and drops all, where the
/// case-insensitive dedup of the read set used to read `bw`. R5 shape: declared
/// `BW`, `ignore = bw >= 30` reads `bw` and drops all. Mutations: resolve against
/// the declared names instead of the headers; keep the case-insensitive read-set
/// dedup.
#[test]
fn the_covariates_declaration_does_not_choose_the_twin_a_filter_reads() {
    let f = case_twin_csv(16, "BW,bw", "20,40");
    let decl = |name: &str| {
        vec![CovariateDecl {
            name: name.to_string(),
            kind: CovariateKind::Continuous,
            levels: None,
        }]
    };
    let read = |declared: &str, clause: &str| {
        read_nonmem_csv_with_covariates_filtered(
            f.path(),
            &decl(declared),
            &[],
            None,
            &ignoring(clause),
        )
        .map(|(pop, _)| pop.subjects.len())
        .unwrap_or_else(|e| panic!("{declared} / {clause}: {e}"))
    };
    assert_eq!(read("bw", "BW < 30"), 0, "declared `bw`, filter `BW` reads `BW`");
    assert_eq!(read("BW", "bw >= 30"), 0, "declared `BW`, filter `bw` reads `bw`");
    // The explicit-list path the same way (an empty list used to read `bw`).
    let pop = read_nonmem_csv_filtered(f.path(), Some(&[]), None, &ignoring("BW < 30")).unwrap();
    assert!(pop.subjects.is_empty(), "an empty list, filter `BW` reads `BW`");
    let pop = read_nonmem_csv_filtered(f.path(), Some(&[]), None, &ignoring("TIME > 99")).unwrap();
    assert!(pop.covariate_names.is_empty(), "control: the list adds nothing by itself");
}

/// T6: a mixed-case read matching no header is absent, and the warning names it
/// as written. `Bw` against header `BW` is neither spelling of it; `BW` against
/// header `bw` is (all-upper), so it reads `bw` without a warning. Mutations:
/// the absent check falling back to a case-insensitive header match; lowercasing
/// the column at parse (the warning would say `bw`).
#[test]
fn a_mixed_case_read_of_one_header_is_absent_and_named_as_written() {
    let f = case_twin_csv(2, "BW", "40");
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &ignoring("Bw >= 30")).unwrap();
    let w = pop.warnings.iter().find(|w| w.contains("W_FILTER_COLUMN_ABSENT")).expect("warns");
    assert!(w.contains("not found in the data: Bw."), "{w}");
    assert!(w.contains("Available columns: ID, TIME, DV, EVID, AMT, BW."), "{w}");
    assert_eq!(pop.subjects.len(), 2, "the clause never fires");

    let f = case_twin_csv(2, "bw", "40");
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &ignoring("BW >= 30")).unwrap();
    assert!(
        !pop.warnings.iter().any(|w| w.contains("W_FILTER_COLUMN_ABSENT")),
        "{:?}",
        pop.warnings
    );
    assert!(pop.subjects.is_empty(), "`BW` reads `bw` (40)");
    // A standard column in any case is no covariate read and never absent.
    let pop = read_nonmem_csv_filtered(f.path(), None, None, &ignoring("Time > 99")).unwrap();
    assert!(
        !pop.warnings.iter().any(|w| w.contains("W_FILTER_COLUMN_ABSENT")),
        "{:?}",
        pop.warnings
    );
}

/// A record column a filter reads as a covariate (`FREMTYPE`, `TENTRY`, `L2`) is a
/// resolution candidate too: on the declared path `fremtype == 0` against header
/// `FREMTYPE` reads it and drops every record. Mutation: resolve over the headers
/// outside `RECORD_COLUMNS` (then `fremtype` stays unresolved, is reported absent
/// and never fires).
#[test]
fn a_filter_resolves_a_record_column_it_reads_as_a_covariate() {
    let f = case_twin_csv(3, "FREMTYPE,WT", "0,70");
    let decls = vec![CovariateDecl {
        name: "WT".to_string(),
        kind: CovariateKind::Continuous,
        levels: None,
    }];
    let (pop, _) = read_nonmem_csv_with_covariates_filtered(
        f.path(),
        &decls,
        &[],
        None,
        &ignoring("fremtype == 0"),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(
        !pop.warnings.iter().any(|w| w.contains("W_FILTER_COLUMN_ABSENT")),
        "{:?}",
        pop.warnings
    );
    assert!(pop.subjects.is_empty(), "`fremtype` reads `FREMTYPE` (0) on every record");
}

// ── #3529: case twins of a record column; `iov_column` through `column_match` ──

/// Reads `csv` through the model-blind reader, with `iov_column` and a `[data]` map.
fn read_twins(csv: &str, iov: Option<&str>, map: &[(&str, &str)]) -> Result<Population, String> {
    let f = write_csv(csv);
    let map: Vec<(String, String)> =
        map.iter().map(|(t, a)| (t.to_string(), a.to_string())).collect();
    read_nonmem_csv_mapped(f.path(), None, iov, &map)
}

#[test]
fn lower_case_time_before_time_is_refused_not_read() {
    // Regression (#3529): `time,TIME` read `time`, the first case-insensitive
    // match, so header order decided the time axis (OFV −76.49 vs −200.25 for
    // `TIME,time`). Mutation: restore `col_idx_ci("time")` → reads `time` → `Ok`.
    let err = read_twins("ID,time,TIME,DV,EVID,AMT\n1,0,0,.,1,100\n1,3,2,5.0,0,.\n", None, &[])
        .unwrap_err();
    assert!(err.starts_with("E_DATA_AMBIGUOUS_RECORD_COLUMN:"), "{err}");
    assert!(err.contains("`time` and `TIME`") && err.contains("record column `TIME`"), "{err}");
}

#[test]
fn exact_duplicate_record_headers_are_refused_without_claiming_a_case_difference() {
    // #3548 review r1, finding 6: `ID,ID` was refused as "differing only in case".
    // Mutation: drop the `alike` branch -> the old wording -> red.
    let err = read_twins("ID,ID,TIME,DV\n1,1,0,5.0\n", None, &[]).unwrap_err();
    assert!(err.starts_with("E_DATA_AMBIGUOUS_RECORD_COLUMN:"), "{err}");
    assert!(err.contains("`ID` and `ID`") && err.contains("spelt identically"), "{err}");
    assert!(!err.contains("differing only in case"), "{err}");
    // Negative: case twins keep their wording.
    let err = read_twins("ID,id,TIME,DV\n1,1,0,5.0\n", None, &[]).unwrap_err();
    assert!(err.contains("differing only in case") && !err.contains("identically"), "{err}");
}

#[test]
fn upper_case_time_before_time_is_refused_too() {
    // An upper-case twin is not preferred: nobody wrote these names.
    let err = read_twins("ID,TIME,time,DV,EVID,AMT\n1,0,0,.,1,100\n1,2,3,5.0,0,.\n", None, &[])
        .unwrap_err();
    assert!(err.starts_with("E_DATA_AMBIGUOUS_RECORD_COLUMN:"), "{err}");
    assert!(err.contains("`TIME` and `time`"), "{err}");
}

#[test]
fn dv_twins_are_refused_naming_dv_not_time() {
    // One helper serves every role, so the message must name the role it refused.
    let err = read_twins("ID,TIME,DV,dv,EVID,AMT\n1,0,.,.,1,100\n1,1,5.0,6.0,0,.\n", None, &[])
        .unwrap_err();
    assert!(err.contains("`DV`") && !err.contains("`TIME`"), "{err}");
    assert!(err.contains("`dv`"), "{err}");
}

#[test]
fn a_remap_that_creates_time_twins_is_refused() {
    // The check runs after the `[data]` remap: `A` and `B` both become TIME,
    // spelt differently, so neither the raw headers nor the remap alone shows twins.
    let err = read_twins(
        "ID,A,B,DV,EVID,AMT\n1,0,0,.,1,100\n1,2,3,5.0,0,.\n",
        None,
        &[("TIME", "A"), ("time", "B")],
    )
    .unwrap_err();
    assert!(err.starts_with("E_DATA_AMBIGUOUS_RECORD_COLUMN:"), "{err}");
    assert!(err.contains("`TIME` and `time`"), "{err}");
}

#[test]
fn a_lone_record_column_of_any_casing_still_reads() {
    // Negative (agrees with the old code): one header of any casing reads its role.
    for h in ["time", "Time", "tIME"] {
        let csv = format!("ID,{h},DV,EVID,AMT\n1,0,.,1,100\n1,4,5.0,0,.\n");
        let pop = read_twins(&csv, None, &[]).unwrap_or_else(|e| panic!("{h}: {e}"));
        assert_eq!(pop.subjects[0].obs_times, vec![4.0], "{h}");
    }
}

#[test]
fn iov_column_reads_the_header_spelt_as_written_over_its_twin() {
    // `iov_column = OCC` over `OCC,occ` (#3529): `OCC` is spelt as written, so
    // it reads; `occ` is then an ordinary covariate, not dropped as standard.
    for csv in [
        "ID,TIME,DV,EVID,AMT,OCC,occ\n1,0,.,1,100,1,7\n1,1,5.0,0,.,2,8\n",
        "ID,TIME,DV,EVID,AMT,occ,OCC\n1,0,.,1,100,7,1\n1,1,5.0,0,.,8,2\n",
    ] {
        let pop = read_twins(csv, Some("OCC"), &[]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(pop.subjects[0].occasions, vec![2], "{csv}");
        assert!(pop.covariate_names.contains(&"occ".to_string()), "{csv}");
        assert!(!pop.covariate_names.contains(&"OCC".to_string()), "{csv}");
    }
}

#[test]
fn iov_column_in_mixed_case_no_longer_reads_an_upper_case_header() {
    // `Occ` is neither `OCC` as written nor its all-upper or all-lower spelling
    // (#3529); the old case-insensitive lookup read it.
    let err =
        read_twins("ID,TIME,DV,EVID,AMT,OCC\n1,0,.,1,100,1\n1,1,5.0,0,.,2\n", Some("Occ"), &[])
            .unwrap_err();
    assert!(err.contains("iov_column 'Occ'") && err.contains("not found"), "{err}");
    assert!(err.contains("The header `OCC` matches `Occ` only by case"), "{err}");
}

#[test]
fn iov_column_matching_two_headers_by_case_alone_is_refused() {
    let err = read_twins(
        "ID,TIME,DV,EVID,AMT,Occ,occ\n1,0,.,1,100,1,7\n1,1,5.0,0,.,2,8\n",
        Some("OCC"),
        &[],
    )
    .unwrap_err();
    assert!(err.starts_with("E_DATA_AMBIGUOUS_COLUMN:"), "{err}");
    assert!(err.contains("iov_column `OCC`") && err.contains("`Occ` and `occ`"), "{err}");
}

#[test]
fn remapping_the_iov_column_is_refused_by_resolved_header() {
    // The remap source and `iov_column` are compared by the header each resolves
    // to (#3529): `occ` (resolving `OCC`) is the iov column, `OCC` over a lone
    // `OCC` is too; renaming it is refused.
    let csv = "ID,TIME,DV,EVID,AMT,OCC\n1,0,.,1,100,1\n1,1,5.0,0,.,2\n";
    let err = read_twins(csv, Some("OCC"), &[("L2", "occ")]).unwrap_err();
    assert!(err.contains("is also the iov_column `OCC`"), "{err}");
    // A remap of another column leaves the iov column reading.
    let csv = "ID,TIME,DV,EVID,AMT,OCC,GRP\n1,0,.,1,100,1,3\n1,1,5.0,0,.,2,3\n";
    let pop = read_twins(csv, Some("OCC"), &[("L2", "GRP")]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(pop.subjects[0].occasions, vec![2]);
}

#[test]
fn renaming_the_twin_iov_column_does_not_read_is_allowed() {
    // By index, not by name (#3529): `iov_column = occ` reads `occ` as written,
    // so renaming its twin `OCC` to `L2` clobbers nothing. The old name check
    // (`"OCC".eq_ignore_ascii_case("occ")`) refused it.
    let csv = "ID,TIME,DV,EVID,AMT,OCC,occ\n1,0,.,1,100,5,1\n1,1,5.0,0,.,6,2\n";
    let pop = read_twins(csv, Some("occ"), &[("L2", "OCC")]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(pop.subjects[0].occasions, vec![2], "occasions read `occ`, not `OCC`");
}

#[test]
fn renaming_one_of_two_iov_column_candidates_is_refused() {
    // `iov_column = OCC` matches `Occ` and `oCC` by case alone before the remap;
    // renaming one of them would leave the other to read as the occasion
    // column, chosen by the rename, so it is refused as a clobber.
    let csv = "ID,TIME,DV,EVID,AMT,Occ,oCC\n1,0,.,1,100,5,1\n1,1,5.0,0,.,6,2\n";
    let err = read_twins(csv, Some("OCC"), &[("L2", "oCC")]).unwrap_err();
    assert!(err.contains("is also the iov_column `OCC`"), "{err}");
}

// ── #3530: the `[data]` remap source through `column_match` ──

#[test]
fn remap_source_reads_the_header_spelt_as_written_over_an_earlier_twin() {
    // Regression (#3530): `WT = Bw` over `bW,Bw` renamed `bW`, the first
    // case-insensitive match, although `Bw` is spelt as written (OFV −194.52 vs
    // −203.47 for `Bw,bW`). Mutation: restore
    // `headers.iter().position(|h| h.eq_ignore_ascii_case(actual))` → renames `bW`
    // → WT reads 71, not 42.
    let csv = "ID,TIME,DV,EVID,AMT,bW,Bw\n1,0,.,1,100,71,42\n1,1,5.0,0,.,71,42\n";
    let pop = read_twins(csv, None, &[("WT", "Bw")]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(pop.subjects[0].covariates["WT"], 42.0, "WT reads `Bw`, not `bW`");
    assert_eq!(pop.subjects[0].covariates["bW"], 71.0, "`bW` survives under its own name");
    assert!(!pop.covariate_names.contains(&"Bw".to_string()));
}

#[test]
fn remap_source_spelt_as_written_ahead_of_its_twin_reads_it() {
    // Negative (agrees with the old code, which took the first match): `Bw,bW`.
    let csv = "ID,TIME,DV,EVID,AMT,Bw,bW\n1,0,.,1,100,42,71\n1,1,5.0,0,.,42,71\n";
    let pop = read_twins(csv, None, &[("WT", "Bw")]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(pop.subjects[0].covariates["WT"], 42.0);
    assert_eq!(pop.subjects[0].covariates["bW"], 71.0);
}

#[test]
fn remap_source_matching_two_headers_by_case_alone_is_refused() {
    // `BW` is spelt as neither `bW` nor `Bw`, and is the upper spelling of both,
    // so which one it renames is ambiguous; the old code renamed the first.
    for csv in [
        "ID,TIME,DV,EVID,AMT,bW,Bw\n1,0,.,1,100,71,42\n1,1,5.0,0,.,71,42\n",
        "ID,TIME,DV,EVID,AMT,Bw,bW\n1,0,.,1,100,42,71\n1,1,5.0,0,.,42,71\n",
    ] {
        let err = read_twins(csv, None, &[("WT", "BW")]).unwrap_err();
        assert!(err.starts_with("E_DATA_AMBIGUOUS_COLUMN:"), "{err}");
        assert!(err.contains("mapped column `BW` (renamed to `WT`)"), "{err}");
        assert!(err.contains("`Bw` and `bW`"), "{err}");
    }
}

#[test]
fn mixed_case_remap_source_no_longer_reads_an_upper_case_header() {
    // The narrowing (#3530): a name reads the header spelt as written, or one it is
    // the all-upper or all-lower spelling of. Mixed-case `Bw` is neither spelling of
    // `BW`, so it reads only a `Bw` header; the old case-insensitive lookup renamed
    // the lone `BW`.
    let csv = "ID,TIME,DV,EVID,AMT,BW\n1,0,.,1,100,70\n1,1,5.0,0,.,70\n";
    let err = read_twins(csv, None, &[("WT", "Bw")]).unwrap_err();
    assert!(err.contains("mapped column `Bw` (renamed to `WT`) not found"), "{err}");
    assert!(!err.starts_with("E_DATA_AMBIGUOUS_COLUMN"), "{err}");
    // The error names the case-only match and what to write (`case_only_hint`).
    assert!(err.contains("The header `BW` matches `Bw` only by case"), "{err}");
    assert!(err.contains("so write `BW`"), "{err}");
}

#[test]
fn not_found_remap_source_names_every_case_only_match() {
    // `Bw` resolves neither `BW` nor `bW`, so it is not found (not ambiguous), and
    // the hint names both, sorted.
    let csv = "ID,TIME,DV,EVID,AMT,bW,BW\n1,0,.,1,100,71,42\n1,1,5.0,0,.,71,42\n";
    let err = read_twins(csv, None, &[("WT", "Bw")]).unwrap_err();
    assert!(err.contains("not found"), "{err}");
    assert!(err.contains("The headers `BW` and `bW` match `Bw` only by case"), "{err}");
}

#[test]
fn not_found_without_a_case_match_carries_no_hint() {
    // The other side of the hint's gate: no header matches by case, so no hint.
    let csv = "ID,TIME,DV,EVID,AMT,BW\n1,0,.,1,100,70\n1,1,5.0,0,.,70\n";
    let err = read_twins(csv, None, &[("WT", "weight")]).unwrap_err();
    assert!(err.contains("mapped column `weight` (renamed to `WT`) not found"), "{err}");
    assert!(err.ends_with("dataset headers: ID, TIME, DV, EVID, AMT, BW"), "{err}");
    let err = read_twins(csv, Some("OCC"), &[]).unwrap_err();
    assert_eq!(err, "iov_column 'OCC' not found in dataset headers");
}

#[test]
fn all_lower_remap_source_still_reads_a_lone_upper_case_header() {
    // Negative (agrees with the old code): `bw` is the all-lower spelling of `BW`.
    let csv = "ID,TIME,DV,EVID,AMT,BW\n1,0,.,1,100,70\n1,1,5.0,0,.,70\n";
    let pop = read_twins(csv, None, &[("WT", "bw")]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(pop.subjects[0].covariates["WT"], 70.0);
    assert!(!pop.covariate_names.contains(&"BW".to_string()));
}

#[test]
fn remap_target_collision_is_found_whatever_the_header_order() {
    // The collision check tests every surviving header (#3530). Over `WT,wt,Bw`
    // with `XW = WT` and `WT = Bw`, the first case match of `WT` is the source
    // `WT`, which stopped the old search and let the surviving `wt` through; over
    // `wt,WT,Bw` it was refused. Mutation: restore `position` → the first order is
    // `Ok`.
    for csv in [
        "ID,TIME,DV,EVID,AMT,WT,wt,Bw\n1,0,.,1,100,1,2,3\n1,1,5.0,0,.,1,2,3\n",
        "ID,TIME,DV,EVID,AMT,wt,WT,Bw\n1,0,.,1,100,2,1,3\n1,1,5.0,0,.,2,1,3\n",
    ] {
        let err = read_twins(csv, None, &[("XW", "WT"), ("WT", "Bw")]).unwrap_err();
        assert!(
            err.contains("renaming to `WT` collides") && err.contains("a `wt` column"),
            "{err}"
        );
    }
}

#[test]
fn remap_onto_a_surviving_exact_target_is_refused() {
    // `WT = wt` over `wt,WT` (r1 review): the first case match of `WT` was the
    // source `wt` itself, so the old search stopped there and the read went on
    // with two `WT` headers. Mutation: restore `position` → `Ok`.
    let csv = "ID,TIME,DV,EVID,AMT,wt,WT\n1,0,.,1,100,1,2\n1,1,5.0,0,.,1,2\n";
    let err = read_twins(csv, None, &[("WT", "wt")]).unwrap_err();
    assert!(
        err.contains("renaming to `WT` collides — the dataset already has a `WT` column"),
        "{err}"
    );
}

// ── #3531: a listed covariate name through `column_match` ──

fn read_listed(csv: &str, cols: &[&str]) -> Result<Population, String> {
    let f = write_csv(csv);
    read_nonmem_csv(f.path(), Some(cols), None)
}

#[test]
fn listed_covariate_matching_two_headers_by_case_alone_is_refused() {
    // Regression (#3531): `Some(["WT"])` over `Wt,wT` bound `Wt`, and over `wT,Wt`
    // bound `wT`: the first case-insensitive match, so header order chose the
    // column. `WT` is the upper spelling of both, spelt as neither. Mutation:
    // restore `col_idx_cs(name).or_else(col_idx_ci(name))` → `Ok`, WT read from
    // the first header → red.
    for csv in [
        "ID,TIME,DV,EVID,AMT,Wt,wT\n1,0,.,1,100,70,80\n1,1,5.0,0,.,70,80\n",
        "ID,TIME,DV,EVID,AMT,wT,Wt\n1,0,.,1,100,80,70\n1,1,5.0,0,.,80,70\n",
    ] {
        let err = read_listed(csv, &["WT"]).unwrap_err();
        assert!(err.starts_with("E_DATA_AMBIGUOUS_COLUMN:"), "{err}");
        assert!(err.contains("covariate column `WT`"), "{err}");
        assert!(err.contains("`Wt` and `wT`"), "{err}");
    }
}

#[test]
fn listed_covariate_spelt_as_written_reads_its_header_over_a_twin() {
    // Negatives (agree with the old code): `WT` is spelt as written in both header
    // orders, so it reads `WT`'s values, never `wt`'s.
    for csv in [
        "ID,TIME,DV,EVID,AMT,WT,wt\n1,0,.,1,100,70,80\n1,1,5.0,0,.,70,80\n",
        "ID,TIME,DV,EVID,AMT,wt,WT\n1,0,.,1,100,80,70\n1,1,5.0,0,.,80,70\n",
    ] {
        let pop = read_listed(csv, &["WT"]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(pop.subjects[0].covariates["WT"], 70.0, "{csv}");
        assert!(!pop.subjects[0].covariates.contains_key("wt"), "{csv}");
    }
}

#[test]
fn mixed_case_listed_covariate_no_longer_reads_an_upper_case_header() {
    // The narrowing (#3531, rule (a), decision D1): `Wt` is neither the all-upper
    // nor the all-lower spelling of `WT` or `wt`, so over `WT,wt` it reads no
    // header and is dropped. The old case-insensitive fallback bound `WT`.
    let csv = "ID,TIME,DV,EVID,AMT,WT,wt\n1,0,.,1,100,70,80\n1,1,5.0,0,.,70,80\n";
    let pop = read_listed(csv, &["Wt"]).unwrap_or_else(|e| panic!("{e}"));
    let cov = &pop.subjects[0].covariates;
    assert!(!cov.contains_key("WT") && !cov.contains_key("wt") && !cov.contains_key("Wt"));
    assert!(pop.covariate_names.is_empty(), "{:?}", pop.covariate_names);

    // An all-upper name still reads a lone mixed-case header.
    let lone = "ID,TIME,DV,EVID,AMT,Wt\n1,0,.,1,100,70\n1,1,5.0,0,.,70\n";
    let pop = read_listed(lone, &["WT"]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(pop.subjects[0].covariates["Wt"], 70.0, "`WT` reads the lone `Wt`");
}

#[test]
fn model_extra_the_caller_did_not_list_still_binds_only_its_exact_case() {
    // #1946 kept under #3531: an `extra_columns` name the caller did not list is
    // exact-only, so `WT` does not read a lone `wt`, although `column_match` would
    // resolve it. Mutation: send extras through `header_match` → binds `wt` → red.
    let csv = "ID,TIME,DV,EVID,AMT,AGE,wt\n1,0,.,1,100,40,70\n1,1,5.0,0,.,40,70\n";
    let f = write_csv(csv);
    let read = |listed: &[&str]| {
        read_nonmem_csv_routed_from(
            CsvInput::Path(f.path()),
            Some(listed),
            None,
            &["WT".to_string()],
            None,
            None,
            &ObsRouting::default(),
            &[],
        )
        .map(|(pop, _)| pop)
        .unwrap_or_else(|e| panic!("{e}"))
    };
    let pop = read(&["AGE"]);
    let cov = &pop.subjects[0].covariates;
    assert_eq!(cov["AGE"], 40.0);
    assert!(!cov.contains_key("wt") && !cov.contains_key("WT"), "{cov:?}");

    // Listed by the caller, the same name reads by the rule.
    assert_eq!(read(&["AGE", "WT"]).subjects[0].covariates["wt"], 70.0);
}

#[test]
fn declared_covariate_over_case_twins_keeps_the_strict_missing_column_error() {
    // #3551 review r1 finding 1: a declared `[covariates]` name is exact-only, so
    // `WT` over `Wt,wT` is refused by the strict table check
    // (`ERR_COV_MISSING_COLUMNS`, coded `E_MISSING_COVARIATE`), the same as over a
    // lone `wt` — not by `E_DATA_AMBIGUOUS_COLUMN`. Mutation: drop the declared
    // clause from `exact_only` → `E_DATA_AMBIGUOUS_COLUMN` → red.
    let decls = vec![CovariateDecl {
        levels: None,
        name: "WT".to_string(),
        kind: CovariateKind::Continuous,
    }];
    for csv in [
        "ID,TIME,DV,EVID,AMT,Wt,wT\n1,0,.,1,100,70,80\n1,1,5.0,0,.,70,80\n",
        "ID,TIME,DV,EVID,AMT,wt\n1,0,.,1,100,70\n1,1,5.0,0,.,70\n",
    ] {
        let f = write_csv(csv);
        let err = read_nonmem_csv_with_covariates(f.path(), &decls, &[], None).unwrap_err();
        assert!(err.starts_with(ERR_COV_MISSING_COLUMNS), "{err}");
        assert!(!err.contains("E_DATA_AMBIGUOUS_COLUMN"), "{err}");
    }
}

/// A reset tied with an earlier record runs `RESET_TIE_GAP` after it (#3470). From `TIME`
/// 2^19 that gap rounds to one ULP, where `same_instant` would pair the record before the
/// reset with one after it, across the reset; the shift is at least two ULPs (#3593).
#[test]
fn a_reset_shifted_past_its_tie_is_not_the_same_instant_at_large_times() {
    for t in [4.0_f64, 524_288.0, 1e6] {
        let rows = format!("1,0,.,1,100,1,1\n1,{t},5,0,.,1,0\n1,{t},.,3,.,1,1\n1,{t},6,0,.,1,0\n");
        let f = write_csv(&format!("{TOGGLE_HEAD}{rows}"));
        let s = read_nonmem_csv(f.path(), None, None).unwrap().subjects.remove(0);
        let after = (t + RESET_TIE_GAP).max(t.next_up().next_up());
        assert_eq!(s.obs_times, [t, after], "{t}");
        assert_eq!(s.reset_times, [after], "{t}");
        assert!(!s.same_instant(0, 1), "{t}");
    }
    assert_eq!(524_288.0_f64 + RESET_TIE_GAP, 524_288.0_f64.next_up(), "premise: one ULP");
}

/// #3586: each endpoint record carries the `OCC` of its own data row, parallel to
/// `obs_records`: an interval-censored event the right bound's (not the left's), a
/// right-censor flushed at the end its own row's, and no labels without the column.
///
/// Dies on: the labels read from a neighbouring row; the interval read at its left
/// bound; the column ignored.
#[cfg(feature = "survival")]
#[test]
fn endpoint_records_carry_their_own_rows_occasion() {
    use crate::types::ObsRecord;
    let tte: HashSet<usize> = [5].into_iter().collect();
    let binary: HashSet<usize> = [3].into_iter().collect();
    let csv = "ID,TIME,DV,EVID,MDV,AMT,CMT,OCC\n\
               1,0,.,1,1,100,1,1\n\
               1,1,5.0,0,0,.,1,1\n\
               1,2,1,0,0,.,3,1\n\
               1,4,0,0,0,.,5,2\n\
               1,6,2,0,0,.,5,3\n\
               1,7,0,0,0,.,3,4\n\
               1,8,0,0,0,.,5,5\n";
    let f = write_csv(csv);
    let read = |iov: Option<&str>| {
        read_nonmem_csv_routed(
            f.path(),
            None,
            None,
            &[],
            iov,
            None,
            &ObsRouting::tte_and_discrete(&tte, &binary),
            &[],
        )
        .unwrap()
        .0
    };
    let pop = read(Some("OCC"));
    let s = &pop.subjects[0];
    let kinds: Vec<(usize, f64)> = s.obs_records.iter().map(ObsRecord::cmt_and_time).collect();
    assert_eq!(kinds, [(3, 2.0), (5, 6.0), (3, 7.0), (5, 8.0)], "premise: record order");
    assert_eq!(s.endpoint_occasions, [1, 3, 4, 5]);
    assert!(read(None).subjects[0].endpoint_occasions.is_empty());
}

/// #3612, #3611: the clocks across a restart at every tie order. An `EVID=3` or `EVID=4` restart
/// at written 0 after a period ending at 24, followed by every ordered subset of the other tie
/// rows (observation, dose, another reset) at written 0, then a sample, a dose and a sample.
/// The oracle reads only file positions and written times: `[odes]` `TAFD` counts from the
/// restart period's first dose (`NaN` when it has none); the sdtab `TAD` from the period's last
/// dose listed before the sample (`NaN` when none); the sdtab `TAFD` per occasion. Mutations:
/// `period_bounds` comparing `Lt` (a tied dose falls out of its period); the restart flag not
/// permuted with the resets.
#[test]
fn restart_tie_orders_match_a_file_order_oracle() {
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum R {
        Obs,
        Dose,
        Reset,
        ResetDose,
    }
    fn row(r: R, t: f64) -> String {
        match r {
            R::Obs => format!("1,{t},1,0,0,2,0\n"),
            R::Dose => format!("1,{t},0,1,100,1,1\n"),
            R::Reset => format!("1,{t},0,3,0,1,1\n"),
            R::ResetDose => format!("1,{t},0,4,100,1,1\n"),
        }
    }
    fn perms(items: &[R], k: usize) -> Vec<Vec<R>> {
        if k == 0 {
            return vec![vec![]];
        }
        let mut out = vec![];
        for (i, &x) in items.iter().enumerate() {
            let rest: Vec<R> =
                items.iter().enumerate().filter(|&(j, _)| j != i).map(|(_, &y)| y).collect();
            for mut p in perms(&rest, k - 1) {
                p.insert(0, x);
                out.push(p);
            }
        }
        out
    }
    let is_reset = |r: R| matches!(r, R::Reset | R::ResetDose);
    let is_dose = |r: R| matches!(r, R::Dose | R::ResetDose);
    let (mut files, mut refused, mut checked) = (0, 0, 0);
    for opener in [R::Reset, R::ResetDose] {
        let others: Vec<R> = [R::Obs, R::Dose, R::Reset, R::ResetDose]
            .into_iter()
            .filter(|&r| r != opener)
            .collect();
        for k in 0..=3 {
            for tail in perms(&others, k) {
                let mut rows: Vec<(R, f64)> = vec![(R::Dose, 0.0), (R::Obs, 12.0), (R::Obs, 24.0)];
                rows.push((opener, 0.0));
                rows.extend(tail.iter().map(|&r| (r, 0.0)));
                rows.extend([(R::Obs, 6.0), (R::Dose, 9.0), (R::Obs, 10.0)]);
                let csv: String = rows.iter().map(|&(r, t)| row(r, t)).collect();
                files += 1;
                let mut f = tempfile::NamedTempFile::new().unwrap();
                use std::io::Write;
                write!(f, "ID,TIME,DV,EVID,AMT,CMT,MDV\n{csv}").unwrap();
                let s = match read_nonmem_csv(f.path(), None, None) {
                    Ok(mut p) => p.subjects.remove(0),
                    Err(e) => {
                        assert!(e.to_string().contains("E_TIE"), "{e}\n{csv}");
                        refused += 1;
                        continue;
                    }
                };
                assert_eq!(s.restart_times.len(), 1, "one restart:\n{csv}");
                let restart = 3; // file position of the opener
                let obs_rows: Vec<usize> =
                    (0..rows.len()).filter(|&i| rows[i].0 == R::Obs).collect();
                assert_eq!(s.obs_times.len(), obs_rows.len());
                for (j, &i) in obs_rows.iter().enumerate() {
                    let w = rows[i].1;
                    let (ps, pe) = if i >= restart { (restart, rows.len()) } else { (0, restart) };
                    let pdoses: Vec<usize> = (ps..pe).filter(|&p| is_dose(rows[p].0)).collect();
                    // [odes] TAFD: the period's first dose (any position), NaN if none.
                    let o_tafd = pdoses.first().map_or(f64::NAN, |&p| w - rows[p].1);
                    // sdtab TAFD: the occasion's first dose, searched from the latest reset at or
                    // before the sample to the end of its restart period. Not bounded at a later
                    // non-restart reset: before an occasion's first dose the sdtab reads the next
                    // occasion's dose in the same period, as before #3612 (2 cells here, a sample
                    // between the restarting `EVID=3` and a tied non-restart `EVID=4`).
                    let os = (0..=i).rev().find(|&p| is_reset(rows[p].0)).unwrap_or(0);
                    let s_tafd =
                        (os..pe).find(|&p| is_dose(rows[p].0)).map_or(f64::NAN, |p| w - rows[p].1);
                    // sdtab TAD: last period dose listed before the sample, NaN if none.
                    let s_tad = pdoses
                        .iter()
                        .filter(|&&p| p < i)
                        .last()
                        .map_or(f64::NAN, |&p| w - rows[p].1);
                    let t = s.obs_times[j];
                    for (got, want, what) in [
                        (t - s.segment_tafd_anchor(t), o_tafd, "[odes] TAFD"),
                        (s.sdtab_tafd_at(t), s_tafd, "sdtab TAFD"),
                        (s.sdtab_tad_at(t), s_tad, "sdtab TAD"),
                    ] {
                        let ok =
                            if want.is_nan() { got.is_nan() } else { (got - want).abs() <= 1e-9 };
                        checked += 1;
                        assert!(ok, "{what} row {i}: got {got}, oracle {want}\n{csv}");
                    }
                }
            }
        }
    }
    // 32 files (two openers × every ordered subset of the other three tie rows); the one
    // `E_TIE` refusal is the reader's own (#3470). 435 values checked, measured.
    assert_eq!((files, refused, checked), (32, 1, 435));
}

/// #3612: `Subject::restart_times` is taken from the final `reset_times`. In
/// `reset_trough_tie.csv` subject 6 restarts at a reset tied with a sample, which a later pass
/// moves one ULP (#2728); a restart time captured when the row was read misses it. The sample
/// listed between the restarting `EVID=3` and the period's first dose has no `TAD` (main read
/// 32 h, counted back across the gap into period 1).
#[test]
fn restart_times_track_a_moved_reset() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../nonmem_anchor/reset_trough_tie.csv");
    let pop = read_nonmem_csv(&path, None, None).expect("reads");
    let s = pop.subjects.iter().find(|s| s.id == "6").expect("subject 6");
    assert_eq!(s.restart_times.len(), 1, "one restart: {:?}", s.reset_times);
    assert!(s.reset_times.iter().any(|r| r.to_bits() == s.restart_times[0].to_bits()));
    assert!(s.sdtab_tad_at(s.obs_times[3]).is_nan(), "row 3: {}", s.sdtab_tad_at(s.obs_times[3]));
    assert_eq!(s.sdtab_tad_at(s.obs_times[4]), 1.0, "after the period's dose");
}
