//! The sdtab `TAD` column follows record order at a dose time (#3422).
//!
//! The reader encodes file order for co-timed records by moving an observation listed before a
//! dose one ULP below it (#614/#1810), and the predictors apply a dose only once the engine clock
//! has reached it (#1226). So `PRED` at a trough listed before its dose is the trough; `TAD` on
//! the same row must be the time since the previous dose, not `−1 ULP`. NONMEM has no `TAD`
//! column, so the oracle is the record order plus the `PRED` on the same row, and a control
//! subject sampled `1e-7` before the dose, where no tie exists.
//!
//! Both sdtab `TAD` kernels are covered: `base` takes the data fallback
//! (`Subject::time_after_dose_at_or_before`); `derived` and `lag` take the lag-aware
//! `per_obs_tad` path (`dosing::tad_at`), the latter through the seeded `SS` pre-arrival branch.
//!
//! Tier 2: every fit is `maxiter = 0` without a covariance step.

use ferx_core::io::output::sdtab;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{fit, read_nonmem_csv, FitOptions, Population};
use std::io::Write;

/// Doses are 100 into CMT 1 at 0 and at 120 unless stated. Subject:
/// 1. obs@120 listed **before** dose@120 (the NONMEM trough layout);
/// 2. dose@120 listed before obs@120;
/// 3. obs@0 listed before the **first** dose;
/// 4. obs@120 listed before an `SS=1 II=12` dose@120;
/// 5. `ADDL=9 II=0.1` from 0; obs written `0.3`, implied dose at `3·0.1 = 0.30000000000000004`;
/// 6. `SS=1 II=12` dose@120 listed before obs@120;
/// 7. control: obs@119.9999999, no tie.
const CSV: &str = "\
ID,TIME,DV,EVID,AMT,CMT,MDV,SS,II,ADDL
1,0,.,1,100,1,1,0,0,0
1,12,1,0,.,1,0,0,0,0
1,120,1,0,.,1,0,0,0,0
1,120,.,1,100,1,1,0,0,0
1,124,1,0,.,1,0,0,0,0
2,0,.,1,100,1,1,0,0,0
2,12,1,0,.,1,0,0,0,0
2,120,.,1,100,1,1,0,0,0
2,120,1,0,.,1,0,0,0,0
2,124,1,0,.,1,0,0,0,0
3,0,1,0,.,1,0,0,0,0
3,0,.,1,100,1,1,0,0,0
3,12,1,0,.,1,0,0,0,0
4,0,.,1,100,1,1,0,0,0
4,12,1,0,.,1,0,0,0,0
4,120,1,0,.,1,0,0,0,0
4,120,.,1,100,1,1,1,12,0
4,124,1,0,.,1,0,0,0,0
5,0,.,1,100,1,1,0,0.1,9
5,0.3,1,0,.,1,0,0,0,0
5,2,1,0,.,1,0,0,0,0
6,0,.,1,100,1,1,0,0,0
6,12,1,0,.,1,0,0,0,0
6,120,.,1,100,1,1,1,12,0
6,120,1,0,.,1,0,0,0,0
6,124,1,0,.,1,0,0,0,0
7,0,.,1,100,1,1,0,0,0
7,12,1,0,.,1,0,0,0,0
7,119.9999999,1,0,.,1,0,0,0,0
7,120,.,1,100,1,1,0,0,0
7,124,1,0,.,1,0,0,0,0
";

const FIT_OPTIONS: &str = "[fit_options]\n  method = focei\n  maxiter = 0\n  covariance = false\n";

const BASE: &str = "\
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV(40.0, 1.0, 500.0)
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

const LAG: &str = "\
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV(40.0, 1.0, 500.0)
  theta TVKA(1.0, 0.01, 10.0)
  theta TVLAG(2.0, 0.1, 5.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  KA  = TVKA
  LAG = TVLAG
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA, lagtime=LAG)
[error_model]
  DV ~ proportional(PROP_ERR)
";

fn population() -> Population {
    let mut f = tempfile::NamedTempFile::new().expect("temp file");
    f.write_all(CSV.as_bytes()).expect("write csv");
    read_nonmem_csv(f.path(), None, None).expect("the fixture reads")
}

/// Per subject (in data order): `(TAD, PRED, named extra column)` for each observation row.
type Rows = Vec<Vec<(f64, f64, f64)>>;

fn sdtab_rows(model_src: &str, extra: &str) -> Rows {
    let src = format!("{model_src}{FIT_OPTIONS}");
    let parsed = parse_full_model(&src).expect("the model parses");
    let pop = population();
    let opts = FitOptions { outer_maxiter: 0, run_covariance_step: false, ..parsed.fit_options };
    let result = fit(&parsed.model, &pop, &parsed.model.default_params, &opts).expect("evaluates");
    let cols = sdtab(&result, &pop);
    let col =
        |name: &str| -> Option<&Vec<f64>> { cols.iter().find(|(n, _)| n == name).map(|(_, v)| v) };
    let (ids, tad, pred) = (col("ID").unwrap(), col("TAD").unwrap(), col("PRED").unwrap());
    let ex = col(extra);
    let mut rows: Rows = vec![Vec::new(); 7];
    for i in 0..ids.len() {
        let e = ex.map_or(f64::NAN, |v| v[i]);
        rows[ids[i] as usize - 1].push((tad[i], pred[i], e));
    }
    rows
}

fn rel(a: f64, b: f64) -> f64 {
    assert!(a.is_finite() && b.is_finite(), "{a} vs {b}");
    (a - b).abs() / b.abs()
}

/// The tie row of subjects 1, 2, 4, 6, 7 is their second observation (index 1); subject 3's and
/// subject 5's is their first.
fn check_tad(rows: &Rows, model: &str, lag: f64) {
    for (s, subj) in rows.iter().enumerate() {
        for &(tad, _, _) in subj {
            assert!(tad.is_nan() || tad >= 0.0, "{model} subject {}: TAD {tad:e}", s + 1);
        }
    }
    let (s1, s4, s7) = (rows[0][1], rows[3][1], rows[6][1]);
    // The trough listed before its dose reads the previous interval: `120⁻ − lag`.
    assert_eq!(s1.0.to_bits(), (120f64.next_down() - lag).to_bits(), "{model}: subject 1");
    // Subjects 1 and 4 share their history up to the tie, so PRED and TAD agree.
    assert_eq!(s1.1.to_bits(), s4.1.to_bits(), "{model}: PRED subject 1 vs 4");
    assert_eq!(s1.0.to_bits(), s4.0.to_bits(), "{model}: TAD subject 1 vs 4");
    // Against the control `1e-7` h before the dose: realised relative gaps 8.5e-10 on TAD
    // (`1e-7 / 118`) and 1.0e-8 on PRED (`CL/V · 1e-7`), over all three models.
    assert!(rel(s1.0, s7.0) < 2e-9, "{model}: TAD {} vs control {}", s1.0, s7.0);
    assert!(rel(s1.1, s7.1) < 2e-8, "{model}: PRED {} vs control {}", s1.1, s7.1);
    // The dose record first: `0`, or the time since the previous arrival under a lag.
    let (s2, s6) = (rows[1][1].0, rows[5][1].0);
    if lag == 0.0 {
        assert_eq!(s2, 0.0, "{model}: subject 2");
        assert_eq!(s6, 0.0, "{model}: subject 6");
        // Before the first dose, and an implied dose computed past the sample.
        assert!(rows[2][0].0.is_nan(), "{model}: subject 3 reads {:e}", rows[2][0].0);
        assert_eq!(rows[4][0].0.to_bits(), (0.3f64 - 0.2).to_bits(), "{model}: subject 5");
    } else {
        assert_eq!(s2, 120.0 - lag, "{model}: subject 2 (dose@120 arrives at 122)");
        // The seeded `SS` pre-arrival referent: `120 − ss_seed_phase(2, 12) = 110`.
        assert_eq!(s6, 10.0, "{model}: subject 6");
    }
}

/// T10: both sdtab `TAD` kernels, end to end. Regression: the `1e-12` record-side slack in either
/// kernel, which reads subjects 1, 3 and 5 negative and subject 4 as `12` (base, derived) or `10`
/// (lag).
#[test]
fn sdtab_tad_follows_record_order_on_both_kernels() {
    check_tad(&sdtab_rows(BASE, ""), "base", 0.0);
    check_tad(&sdtab_rows(&format!("{BASE}[derived]\n  KE = CL / V\n"), ""), "derived", 0.0);
    check_tad(&sdtab_rows(LAG, ""), "lag", 2.0);
}

/// T11: the documented `[derived]` trough recipes after #3422. The row idiom
/// `min(PRED, TAD < 1e-10)` catches a sample at the dose time only when the dose record comes
/// first (subject 2); a trough listed before its dose (subject 1) and an implied dose computed past
/// the sample (subject 5) are `NaN`. The grid trough does not depend on record order: subjects 1,
/// 2, 4, 6 and 7 read the same `CMIN_GRID` over `[0, 120)`.
#[test]
fn derived_trough_recipes_reach_as_documented() {
    let idiom = format!("{BASE}[derived]\n  CMIN = min(PRED, TAD < 1e-10)\n");
    let rows = sdtab_rows(&idiom, "CMIN");
    assert_eq!(rows[1][0].2.to_bits(), rows[1][1].1.to_bits(), "subject 2: its post-dose row");
    assert!(rows[0][0].2.is_nan(), "subject 1 reads {}", rows[0][0].2);
    assert!(rows[4][0].2.is_nan(), "subject 5 reads {}", rows[4][0].2);

    let grid = format!("{BASE}[derived]\n  CMIN_GRID = min(PRED, window=120, step=0.5)\n");
    let rows = sdtab_rows(&grid, "CMIN_GRID");
    // The 12 h rows (index 0) sit in the window [0, 120). Realised worst relative gap 3.3e-15:
    // subject 7's grid joins an observation at 119.9999999 where the others join 120⁻ or none.
    let reference = rows[0][0].2;
    for s in [1usize, 3, 5, 6] {
        let v = rows[s][0].2;
        assert!(rel(v, reference) < 1e-13, "subject {}: {v} vs subject 1 {reference}", s + 1);
    }
}
