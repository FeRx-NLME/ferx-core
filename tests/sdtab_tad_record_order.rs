//! The sdtab `TAD` column follows record order at a same-`TIME` tie (#3422).
//!
//! NONMEM has no `TAD` column, so the oracle is the record order itself plus the `PRED` on
//! the same row: a sample listed before its co-timed dose sees the pre-dose state (the
//! trough), so its `TAD` is the time since the previous dose, never `0⁻` or `II`.
//!
//! `fixtures/tad_record_order/data.csv`, doses of 100 at `0` and `120` unless noted:
//!
//! | ID | Layout at the tie |
//! |---|---|
//! | 1 | obs@120 listed **before** dose@120 |
//! | 2 | dose@120 listed before obs@120 |
//! | 3 | obs@0 listed before the **first** dose@0 |
//! | 4 | obs@120 listed before an `SS=1 II=12` dose@120 |
//! | 5 | `ADDL=9 II=0.1` from 0; obs written `0.3`, implied dose at `3·0.1 = 0.30000000000000004` |
//! | 6 | `SS=1 II=12` dose@120 listed before obs@120 |
//! | 7 | control: obs@119.9999999, no tie |
//!
//! Three models: `base` (sdtab fallback, `Subject::time_after_dose_at_or_before`),
//! `derived` (`[derived]` present, so `per_obs_tad` via `dosing::tad_at`, lag 0) and `lag`
//! (`ALAG = 2`, `per_obs_tad`, the seeded `SS` pre-arrival branch). Each is evaluated at
//! `maxiter = 0`: Tier 2, no convergence loop.

use ferx_core::io::output::sdtab;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{fit, read_nonmem_csv};
use std::collections::HashMap;
use std::path::PathBuf;

const PARAMS_IV: &str = "\
[parameters]
  theta TVCL(1.0, 0.01, 50.0)
  theta TVV(10.0, 0.5, 200.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP_ERR)
";

const FIT: &str = "
[fit_options]
  method = foce
  maxiter = 0
  covariance = false
";

const LAG: &str = "\
[parameters]
  theta TVCL(1.0, 0.01, 50.0)
  theta TVV(10.0, 0.5, 200.0)
  theta TVKA(1.0, 0.01, 50.0)
  theta TVLAG(2.0, 0.0, 10.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA
  LAGTIME = TVLAG

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=LAGTIME)

[error_model]
  DV ~ proportional(PROP_ERR)
";

/// sdtab rows per subject, in record order: `ID → [column name → value]`.
type Rows = HashMap<u32, Vec<HashMap<String, f64>>>;

fn run(src: &str) -> Rows {
    let parsed = parse_full_model(src).expect("model parses");
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/fixtures/tad_record_order/data.csv");
    let pop = read_nonmem_csv(&p, None, None).expect("fixture reads");
    let res = fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options)
        .expect("maxiter = 0 evaluation");
    let cols = sdtab(&res, &pop);
    let col = |name: &str| &cols.iter().find(|(n, _)| n == name).expect(name).1;
    let mut out: Rows = HashMap::new();
    for (r, &id) in col("ID").iter().enumerate() {
        let row = cols.iter().map(|(n, v)| (n.clone(), v[r])).collect();
        out.entry(id as u32).or_default().push(row);
    }
    out
}

fn at(rows: &Rows, id: u32, j: usize, col: &str) -> f64 {
    rows[&id][j][col]
}

fn rel(a: f64, b: f64) -> f64 {
    assert!(a.is_finite() && b.is_finite(), "{a} vs {b}");
    (a - b).abs() / b.abs()
}

/// T10 (a): no `TAD` row is negative, on any path; `NaN` (before the first dose) is allowed.
fn assert_no_negative_tad(rows: &Rows, model: &str) {
    for (id, rs) in rows {
        for (j, r) in rs.iter().enumerate() {
            let tad = r["TAD"];
            assert!(tad.is_nan() || tad >= 0.0, "{model}: subject {id} row {j} TAD = {tad:e}");
        }
    }
}

/// T10 (b): subjects 1 and 4 (sample listed first) read the control subject 7's history at
/// the tie: the same `PRED` (the trough) and the same `TAD` (time since the dose at `0`).
/// Subjects 1 and 4 share every dose before the tie, so their `PRED` is compared bit for bit.
fn assert_ties_read_the_control(rows: &Rows, model: &str) {
    let (p1, p4, p7) = (at(rows, 1, 1, "PRED"), at(rows, 4, 1, "PRED"), at(rows, 7, 1, "PRED"));
    assert_eq!(p1.to_bits(), p4.to_bits(), "{model}: PRED at the tie, subjects 1 and 4");
    let (t1, t4, t7) = (at(rows, 1, 1, "TAD"), at(rows, 4, 1, "TAD"), at(rows, 7, 1, "TAD"));
    assert_eq!(t1.to_bits(), t4.to_bits(), "{model}: TAD at the tie, subjects 1 and 4");
    // Subject 7's sample is 1e-7 h before 120, so it decays 1e-7·CL/V = 1e-8 less.
    // Realised worst relative gaps over the three models (macOS, 2026-12-07): PRED
    // 1.0e-8, TAD 8.5e-10. Bounds at 10x.
    for (what, a, b, tol) in [("PRED", p1, p7, 1e-7), ("TAD", t1, t7, 1e-8)] {
        let g = rel(a, b);
        assert!(g < tol, "{model}: {what} subject 1 vs control 7: {a} vs {b} (rel {g:e})");
    }
}

/// T10 on the sdtab fallback (no `[derived]`, no lag): `Subject::time_after_dose_at_or_before`.
///
/// Mutation: restore `+ 1e-12` on the `RecordOrder` arm of `Subject::data_tad_at`; subjects
/// 1, 3 and 5 go negative and subject 4 reads `12`.
#[test]
fn the_sdtab_fallback_tad_follows_record_order() {
    let rows = run(&format!("{PARAMS_IV}{FIT}"));
    check_lag_free(&rows, "base");
}

/// T10 on the `per_obs_tad` path with lag 0 (`[derived]` present): `dosing::tad_at`.
///
/// Mutation: pass `TAD_EPS` from `tad_at`; subjects 1, 3 and 5 go negative and subject 4
/// reads `12`.
#[test]
fn the_per_obs_tad_column_follows_record_order() {
    let rows = run(&format!("{PARAMS_IV}\n[derived]\n  KE = CL / V\n{FIT}"));
    check_lag_free(&rows, "derived");
}

fn check_lag_free(rows: &Rows, model: &str) {
    assert_no_negative_tad(rows, model);
    assert_ties_read_the_control(rows, model);
    assert_eq!(at(rows, 1, 1, "TAD").to_bits(), 120f64.next_down().to_bits(), "{model}: 1");
    // (c) the dose record came first: the tie row is the dose's own time.
    assert_eq!(at(rows, 2, 1, "TAD"), 0.0, "{model}: subject 2");
    assert_eq!(at(rows, 6, 1, "TAD"), 0.0, "{model}: subject 6");
    assert!(at(rows, 3, 0, "TAD").is_nan(), "{model}: sample before the first dose");
    assert_eq!(at(rows, 5, 0, "TAD").to_bits(), (0.3f64 - 0.2).to_bits(), "{model}: ADDL");
}

/// T10 on the lagged `per_obs_tad` path (`ALAG = 2`): the seeded `SS` pre-arrival branch.
///
/// Mutation: keep the slack in `tad_referent_with`'s seeded comparison; subject 4 reads
/// `10` (`120 − ss_seed_phase(2, 12)`), not `118⁻`.
#[test]
fn the_lagged_tad_column_waits_for_a_seeded_ss_record() {
    let rows = run(&format!("{LAG}{FIT}"));
    assert_no_negative_tad(&rows, "lag");
    assert_ties_read_the_control(&rows, "lag");
    assert_eq!(at(&rows, 4, 1, "TAD").to_bits(), (120f64.next_down() - 2.0).to_bits());
    // (c) the dose at 120 arrives at 122, so subject 2 reads the previous arrival at 2;
    // subject 6's `SS` record seeds the previous cycle's pulse at `120 + 2 − 12 = 110`.
    assert_eq!(at(&rows, 2, 1, "TAD"), 118.0, "lag: subject 2");
    assert_eq!(at(&rows, 6, 1, "TAD"), 10.0, "lag: subject 6");
    assert!(at(&rows, 3, 0, "TAD").is_nan(), "lag: before the first arrival");
}

/// T11: the two `[derived]` trough recipes the docs describe, on the same data.
///
/// (a) The row idiom `min(PRED, TAD < 1e-10)` finds a sample at the dose time only when the
/// dose record comes first: subject 2 reads its post-dose row; subject 1 (trough listed
/// before the dose) and subject 5 (`ADDL` residual above the sample) have no such row and
/// read `NaN`. Mutation: pass `TAD_EPS` from `dosing::tad_at` (the `[derived]` row `TAD`)
/// and subject 1 reads its trough through `TAD = −1.42e-14`, subject 5 its pre-dose row
/// through `−5.5e-17`.
///
/// (b) The grid trough `min(PRED, window=120, step=0.5)` does not depend on record order:
/// on the first window (`[0, 120)`, the `12 h` rows) subjects 1, 2, 4, 6 and 7 agree.
/// `PRED`, not `IPRED`, because `IPRED` differs per subject through the EBE. The second
/// window is not asserted here: its level at `240⁻` equals the first trough on this data
/// (both intervals are 120 h), so it cannot tell the windows apart.
#[test]
fn the_row_idiom_needs_the_dose_first_and_the_grid_trough_does_not() {
    let rows = run(&format!(
        "{PARAMS_IV}\n[derived]\n  CMIN = min(PRED, TAD < 1e-10)\n  \
         CMIN_GRID = min(PRED, window=120, step=0.5)\n{FIT}"
    ));
    assert_eq!(at(&rows, 2, 1, "CMIN").to_bits(), at(&rows, 2, 1, "PRED").to_bits());
    assert!(at(&rows, 1, 1, "CMIN").is_nan(), "trough listed before the dose");
    assert!(at(&rows, 5, 0, "CMIN").is_nan(), "ADDL residual above the sample");

    // Realised worst relative gap 6.6e-16 (subjects 1 and 4; macOS, 2026-12-07): the grids
    // join different observation times, so the bits differ. Bound at 15x.
    let first = at(&rows, 7, 0, "CMIN_GRID");
    for id in [1, 2, 4, 6] {
        let g = rel(at(&rows, id, 0, "CMIN_GRID"), first);
        assert!(g < 1e-14, "subject {id}: CMIN_GRID rel {g:e} from the control");
    }
}

/// `at(expr, tad = X)` (#3423) reads `X` after the dose the row's `TAD` is measured from, so
/// a trough listed before its dose reads `X` after the **previous** dose: subject 1's tie row
/// reads `PRED` at `0 + 12`, its own `12 h` row; subject 2's (dose first) reads it at
/// `120 + 12`. The two differ (`3.011942` vs `3.011961`), so the pair straddles the tie.
///
/// Mutation: pass `TAD_EPS` from `dosing::tad_at` and subject 1's tie row reads at `132`.
#[test]
fn at_tad_reads_from_the_dose_the_row_tad_is_measured_from() {
    let rows = run(&format!("{PARAMS_IV}\n[derived]\n  CT12 = at(PRED, tad=12)\n{FIT}"));
    let (own, at_132) = (at(&rows, 1, 0, "PRED"), at(&rows, 2, 1, "CT12"));
    // Measured equal to the bit (no dose at 12, so the left limit is the row's value).
    assert_eq!(at(&rows, 1, 1, "CT12").to_bits(), own.to_bits(), "subject 1 tie row");
    // Realised 6.1e-6.
    assert!(rel(own, at_132) > 1e-6, "the fixture must tell 12 and 132 apart");
}
