//! NONMEM anchors for #1809 and #1810: the records that are neither a dose nor a scored
//! observation (`EVID=2`, and `EVID=0` with `MDV=1`).
//!
//! * `evid2_clock` (#1809): such a row at `TIME 0` starts the subject's clock, as NONMEM's
//!   first record of any type does. An `[odes]` model whose state moves on its own
//!   (`PLB·exp(−TF·T)` in the right-hand side) must integrate from 0, not from the first
//!   observation. IDs 1 and 3 have constant covariates, the subjects the reader used to drop
//!   the row on; IDs 2 and 4 change `EXPO` at the first observation; ID 5 adds a dose.
//! * `tied_evid2`, `tied_evid2_advan1` (#1810): #1810's seven co-timed cases on an `[odes]`
//!   model and on `ADVAN1`. The interval ending at a tie runs on the first record's `X` in
//!   file order.
//!
//! The control streams are the drafts NONMEM 7.6.0 ran (`nonmem:7.6.0-anchor`, `METHOD=0
//! MAXEVAL=0`), identical to each run's echo (`control_stream_as_run`); @TeunP ran them on PR #1875 and posted the
//! `results/` files and the `_fit.ferx` twins. The comparison is `PRED` (η = 0) against the
//! `.tab`, printed to 11 significant figures, so the `$ESTIMATION` method does not enter.
//! On the merge-base `9a12c915`, TeunP measured the worst `PRED` error as 3.90, 4.00 and 2.47,
//! so each anchor is red without the fixes.
//!
//! * `addl_tie` (#1909): an `ADDL`-implied dose is not an event record in NONMEM. The advance
//!   across it runs under the next record at or after it, so the implied dose takes that
//!   record's covariates, not its parent row's. Fourteen cases on `ADVAN1` with
//!   `CL = TVCL·X`. IDs 1–9: an `EVID=2` or `MDV=1` row, an observation, or nothing at the
//!   implied dose's time; a constant-`X` control; explicit doses tied with an `EVID=2` row
//!   in either order; an `ADDL` infusion; and a train whose next record is two doses away.
//!   IDs 10–14 give the record at the implied dose's time a different `X` from the record
//!   after it, so each rule of the selection is visible in `PRED`: a co-timed record
//!   governs (10); co-timed records resolve by file order, in both orders (11, 12); and
//!   an explicit dose governs, after the implied one (13) or tied with it (14). Each case
//!   is multi-dose, so each implied dose lands on residual drug. The analytic and ODE twins
//!   run against the same `.tab`. NONMEM 7.5.1, `METHOD=0 MAXEVAL=0`, `.tab` at 17
//!   significant figures. The control stream equals the run's echo up to layout. A
//!   closed form outside both engines, a sum of exponentials over the records,
//!   reproduces the `.tab` to rounding under this rule. Under the parent-row rule it
//!   reproduces ferx before the fix: a worst error of 2.34 (30 %, ID 9 at `TIME 30`).
//! * `addl_f`, `addl_lag`, `addl_ftime` (#1909): which of an implied dose's attributes
//!   follow the governing record. `ADVAN2` on one dataset of four subjects, X stepping
//!   1 → 2 → 4: the implied dose at 12 falls between records (ID 1), ties with an `EVID=2`
//!   row (2) or with an observation (3), and ID 4 holds X constant. `F1 = 1/X` and
//!   `F1 = 0.5 from TIME 13` follow the governing record; `ALAG1 = 0.25·X` stays the parent
//!   row's. Under the parent-row rule ferx was off by 11.8 on `addl_f` and 4.05 on
//!   `addl_ftime`. Under a governing-record lag it is off by 1.67 on `addl_lag` (13 %, ID 1
//!   at `TIME 14`). Analytic and ODE twins, NONMEM 7.5.1, `.tab` at 17 significant figures.
//!   A third twin, `addl_lag_route` (#2367), writes ALAG1 as the route's own lag,
//!   `first_order(ka=KA, lag=0.25·X)` on a dose into central. A first-order route lagged by
//!   L is a depot dosed with ALAG = L, so it is the same model and is checked against the
//!   same `.tab`. Reading the route lag at the governing record is 1.67 off at the same row.
//! * `addl_lagt`, `addl_dx`, `addl_dt` (#1909): the `TIME` each attribute sees.
//!   `ALAG1 = 0.25 + 0.05·TIME` on the same data reads the parent row's `TIME`; reading
//!   the governing `TIME` instead is 3.78 off. On `addl_inf`, an implied `RATE=-2` dose
//!   takes `D1 = X` and `D1 = 0.5 + 0.1·TIME` from the governing record, where the
//!   parent-row rule is 6.50 and 6.97 off. Its `RATE=-1` subjects are left out (see the
//!   test).
//! * `addl_endpoint` (#2368): an endpoint row, or a row skipped for its missing DV, is a
//!   record of the PK model, so it governs an implied dose as `addl_tie`'s rows do. The
//!   `addl_tie` model with a binary endpoint on CMT 3 (see the `.ctl` for the seven cases);
//!   NONMEM reads those rows as `MDV=1` records. Both twins match the `.tab` exactly (macOS
//!   arm64). With those rows not records, a closed form is up to 2.03 off. NONMEM 7.5.1,
//!   `.tab` at 17 significant figures.
//! * `addl_trough` (#2369, folded in from PR #3453): an observation listed before an explicit
//!   dose at an `ADDL`-implied dose's time sees the implied dose and not the explicit one. The
//!   `addl_tie` model, nine cases (see the `.ctl`): that layout, its mirror, observations on
//!   both sides of the explicit dose, the layout in a period whose `TIME` restarts, X changing
//!   at the tie, the layout at `II = 6` (a tie below `TIME 8`, where two events one ULP apart
//!   merge in the `[odes]` walks), and an `EVID=2` row at the tie in three orders. On `main`
//!   ferx gave the observation both doses: 10.0 off at `TIME 12`. NONMEM 7.6.0, `.tab` at 17
//!   significant figures.
//!
//! Tier 2: one `predict()` per anchor.

use ferx_core::api::read_population_for;
use ferx_core::{parse_model_file, predict};
use std::path::Path;

/// `(ID, TIME, PRED)` of every scored observation in `nonmem_anchor/results/<name>.tab`.
fn nonmem_preds(name: &str) -> Vec<(String, f64, f64)> {
    let path = format!("nonmem_anchor/results/{name}.tab");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut lines = text.lines().skip_while(|l| !l.trim_start().starts_with("ID"));
    let header: Vec<&str> = lines.next().expect(".tab header").split_whitespace().collect();
    let col = |name: &str| header.iter().position(|h| *h == name);
    let (id, time, evid, pred) =
        (col("ID").unwrap(), col("TIME").unwrap(), col("EVID").unwrap(), col("PRED").unwrap());
    let mdv = col("MDV");
    lines
        .map(|l| {
            l.split_whitespace()
                .map(|v| v.parse::<f64>().unwrap_or_else(|e| panic!("{path}: {v}: {e}")))
                .collect::<Vec<f64>>()
        })
        .filter(|r| r[evid] == 0.0 && mdv.is_none_or(|m| r[m] == 0.0))
        .map(|r| (format!("{}", r[id] as u32), r[time], r[pred]))
        .collect()
}

/// Runs the `_fit.ferx` twin's `predict()` on `csv` and returns the worst `|PRED − NONMEM|`
/// against `results/<anchor>.tab`; `twin` names the `nonmem_anchor/<twin>_fit.ferx` model
/// (the anchor's own name but for a second engine's twin of one `.ctl`). `pk_only` is each
/// subject's expected pk-only record times: the rows must reach the engine, or the anchor
/// would pass on a reader that drops them only where `PRED` cannot see it.
fn worst_pred_error(anchor: &str, twin: &str, csv: &str, pk_only: &[(&str, &[f64])]) -> f64 {
    worst_pred_error_on(anchor, twin, csv, pk_only, None)
}

/// [`worst_pred_error`] restricted to the subjects in `only` when it is `Some`.
fn worst_pred_error_on(
    anchor: &str, twin: &str, csv: &str, pk_only: &[(&str, &[f64])], only: Option<&[&str]>,
) -> f64 {
    let keep = |id: &str| only.is_none_or(|ids| ids.contains(&id));
    let model_path = format!("nonmem_anchor/{twin}_fit.ferx");
    let model = parse_model_file(Path::new(&model_path)).unwrap_or_else(|e| panic!("{e}"));
    let csv = format!("nonmem_anchor/{csv}.csv");
    // Routed, so an endpoint's rows reach `obs_records` (#2368).
    let (pop, _) = read_population_for(&model, &None, &csv, None, None, None, &[])
        .unwrap_or_else(|e| panic!("{e}"));
    for &(id, want) in pk_only {
        let s = pop.subjects.iter().find(|s| s.id == id).expect("subject");
        let got = &s.pk_only_times;
        assert!(
            got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-9),
            "{anchor} subject {id}: pk-only records at {got:?}, the file has them at {want:?}"
        );
    }
    let mut ferx = predict(&model, &pop, &model.default_params).expect("predict");
    ferx.retain(|r| keep(&r.id));
    let mut nm = nonmem_preds(anchor);
    nm.retain(|(id, _, _)| keep(id));
    assert!(!nm.is_empty(), "{anchor}: no observations kept");
    assert_eq!(ferx.len(), nm.len(), "{anchor}: observation count");
    let tol = pred_tol(anchor, twin);
    let mut worst = 0.0_f64;
    for (r, (id, t, want)) in ferx.iter().zip(&nm) {
        assert!(
            r.id == *id && (r.time - t).abs() < 1e-9,
            "{anchor}: ferx row ({}, {}) is NONMEM's ({id}, {t})",
            r.id,
            r.time
        );
        // Finite first: `f64::max` would discard a NaN.
        assert!(r.pred.is_finite(), "{anchor} ID {id} TIME {t}: PRED {}", r.pred);
        let err = (r.pred - want).abs();
        assert!(
            err < tol,
            "{anchor} ID {id} TIME {t}: ferx PRED {} vs NONMEM {want} (|error| {err:.3e})",
            r.pred
        );
        worst = worst.max(err);
    }
    println!("{anchor}: worst |PRED − NONMEM| {worst:.3e} over {} observations", nm.len());
    worst
}

#[test]
fn a_leading_evid2_or_mdv1_record_starts_the_clock_matches_nonmem() {
    worst_pred_error(
        "evid2_clock",
        "evid2_clock",
        "evid2_clock",
        &[("1", &[0.0]), ("2", &[0.0]), ("3", &[0.0]), ("4", &[0.0]), ("5", &[0.0])],
    );
}

#[test]
fn co_timed_records_follow_file_order_matches_nonmem() {
    // Case 3's row is 1e-6 after the tie, so it is not moved; cases 1 and 4 move the
    // observation one ULP below 4, and case 6 the EVID=2 row.
    let at4: &[f64] = &[4.0];
    let pk_only: &[(&str, &[f64])] = &[
        ("1", at4),
        ("2", at4),
        ("3", &[4.000001]),
        ("4", at4),
        ("5", at4),
        ("6", at4),
        ("7", &[]),
    ];
    worst_pred_error("tied_evid2", "tied_evid2", "tied_evid2", pk_only);
    worst_pred_error("tied_evid2_advan1", "tied_evid2_advan1", "tied_evid2", pk_only);
}

#[test]
fn an_addl_implied_dose_runs_under_the_record_that_ends_its_interval_matches_nonmem() {
    // ID 6 lists its EVID=2 row before the co-timed dose, so #1810 moves it one ULP below 12.
    let at12: &[f64] = &[12.0];
    let pk_only: &[(&str, &[f64])] = &[
        ("1", at12),
        ("2", at12),
        ("3", &[]),
        ("4", &[]),
        ("5", &[]),
        ("6", at12),
        ("7", at12),
        ("8", at12),
        ("9", &[24.0]),
        ("10", at12),
        ("11", at12),
        ("12", at12),
        ("13", &[]),
        ("14", &[]),
    ];
    worst_pred_error("addl_tie", "addl_tie", "addl_tie", pk_only);
    worst_pred_error("addl_tie", "addl_tie_ode", "addl_tie", pk_only);
}

#[test]
fn an_implied_dose_at_a_trough_before_an_explicit_dose_matches_nonmem() {
    // #2369: the observation listed before the explicit dose sees the implied dose only.
    worst_pred_error("addl_trough", "addl_trough", "addl_trough", &[]);
    worst_pred_error("addl_trough", "addl_trough_ode", "addl_trough", &[]);
}

#[cfg(feature = "survival")]
#[test]
fn an_endpoint_or_missing_dv_row_governs_an_addl_implied_dose_matches_nonmem() {
    // ID 7's endpoint row at 0 leads every other record and is still one, as in NONMEM
    // (#3095): the subject has other records. Listed before the co-timed dose, it sits one
    // ULP below 0 (#1810).
    let at15: &[f64] = &[15.0];
    let pk_only: &[(&str, &[f64])] = &[
        ("1", &[12.0]),
        ("2", at15),
        ("3", at15),
        ("4", at15),
        ("5", at15),
        ("6", &[15.0, 24.0]),
        ("7", &[0.0, 15.0]),
    ];
    worst_pred_error("addl_endpoint", "addl_endpoint", "addl_endpoint", pk_only);
    worst_pred_error("addl_endpoint", "addl_endpoint_ode", "addl_endpoint", pk_only);
}

#[test]
fn an_addl_implied_dose_takes_f_and_time_from_the_governing_record_and_lag_from_its_parent_matches_nonmem(
) {
    let pk_only: &[(&str, &[f64])] = &[("1", &[]), ("2", &[12.0]), ("3", &[]), ("4", &[])];
    for anchor in ["addl_f", "addl_lag", "addl_ftime", "addl_lagt"] {
        worst_pred_error(anchor, anchor, "addl_dose", pk_only);
        worst_pred_error(anchor, &format!("{anchor}_ode"), "addl_dose", pk_only);
    }
}

#[test]
fn an_addl_implied_dose_takes_its_route_lag_from_its_parent_matches_nonmem() {
    // `addl_lag` again, with ALAG1 on a depot spelled as a route lag on a dose into central:
    // `first_order(ka=KA, lag=0.25·X)`. One model, so one `.tab`.
    let pk_only: &[(&str, &[f64])] = &[("1", &[]), ("2", &[12.0]), ("3", &[]), ("4", &[])];
    worst_pred_error("addl_lag", "addl_lag_route", "addl_dose", pk_only);
}

#[test]
fn an_addl_implied_infusion_takes_its_modelled_duration_from_the_governing_record_matches_nonmem() {
    // IDs 3, 4 and 6 code RATE=-1. NONMEM re-reads R1 on every advance, which ferx does
    // not do for any modelled-rate infusion, implied or not. That defect predates #1909
    // and is tracked in #2332, so only the D1 subjects are compared here.
    let at12_24: &[f64] = &[12.0, 24.0];
    let pk_only: &[(&str, &[f64])] = &[("1", &[]), ("2", at12_24), ("5", &[])];
    let d1: &[&str] = &["1", "2", "5"];
    for anchor in ["addl_dx", "addl_dt"] {
        worst_pred_error_on(anchor, anchor, "addl_inf", pk_only, Some(d1));
        worst_pred_error_on(anchor, &format!("{anchor}_ode"), "addl_inf", pk_only, Some(d1));
    }
}

// Measured on Linux x86_64 (the reference platform) at 2f826b90: worst |PRED − NONMEM| 2.79e-9
// (evid2_clock; 4.7e-11 on tied_evid2_advan1, 0 on tied_evid2), so 36× headroom. The `.tab`
// prints 11 significant figures, about 1e-9 at these magnitudes.
const PRED_TOL: f64 = 1e-7;

// The #1909 anchors print 17 significant figures, so they get their own bound. Worst
// |PRED − NONMEM| over both twins: 1.1e-14 on addl_tie and addl_{f,lag,ftime} (Linux x86_64
// at 5998edf2, macOS arm64 alike), 3.2e-14 on addl_{lagt,dx,dt} (addl_dt; Linux x86_64
// at ccf042db, macOS arm64 alike). 1e-12 leaves about 30× over the worst. The
// smallest regression these anchors catch moves a PRED by 8.3e-2 (the governing record
// taken strictly after the dose, on addl_dt), so the bound is not what catches it; it is
// what keeps a 1e-8 drift in either engine from passing.
const PRED_TOL_17: f64 = 1e-12;

// `addl_lag_route` integrates the absorbed input as a forcing. The other ODE twins carry it as
// a state. On the time-varying-X subjects (IDs 1–3) the forcing's RK error shows at the
// `.tab`'s precision. The worst |PRED − NONMEM| is 9.588e-10, at ID 1 `TIME 40` (Linux
// x86_64, ode_reltol = abstol = 1e-12); IDs 2 and 3 reach 3.8e-10 and 3.7e-10. It is
// integration error, because every subject's worst scales with the tolerance: ID 1 is
// 9.73e-8 at 1e-10 and 1.03e-11 at 1e-14 (IDs 2–3: 3.9e-8 and 4.3e-12). ID 4 (constant X)
// is 1.8e-15 at all three. A bound of 1e-8 leaves 10× headroom over the worst. Reading the route lag at the governing record
// moves a PRED by 1.67 (ID 1 at `TIME 14`), and no affected row by less than 8.9e-2.
const PRED_TOL_ROUTE_FORCING: f64 = 1e-8;

/// `addl_trough` (#2369): the reader moves the explicit dose listed after a trough up
/// `RESET_TIE_GAP` (1e-10), so `PRED` after it is off by the decay over 1e-10. Measured worst
/// 7.7e-11 on both twins (macOS arm64, 29 observations); bound 2e-10.
const PRED_TOL_TIE_GAP: f64 = 2e-10;

/// The bound for `twin` against `anchor`'s `.tab`. It is set by how many significant figures
/// the `.tab` prints, except for a twin whose own integration error is larger than that.
fn pred_tol(anchor: &str, twin: &str) -> f64 {
    if twin == "addl_lag_route" {
        return PRED_TOL_ROUTE_FORCING;
    }
    match anchor {
        "evid2_clock" | "tied_evid2" | "tied_evid2_advan1" => PRED_TOL,
        "addl_tie" | "addl_f" | "addl_lag" | "addl_ftime" | "addl_lagt" | "addl_dx" | "addl_dt"
        | "addl_endpoint" => PRED_TOL_17,
        "addl_trough" => PRED_TOL_TIE_GAP,
        other => panic!("{other}: no PRED bound; name its `.tab` precision in `pred_tol`"),
    }
}
