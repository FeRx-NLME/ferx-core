//! NONMEM anchor for #2568: an observation listed between two co-timed doses sees the
//! first dose and not the second.
//!
//! The reader's #614 pass moves an observation one ULP below a tie only when every
//! co-timed dose follows it, so an observation between two doses sorted after both
//! (`Dose < Obs`) and read them both. The records before the later dose now move
//! down instead (`order_dose_after_record_ties`), keeping their written `TIME` for `$PK`.
//!
//! `nonmem_anchor/interleaved_tie.ctl` (`ADVAN1 TRANS2`, CL = 2, V = 20 fixed,
//! `METHOD=1 INTER MAXEVAL=0 POSTHOC`), each case paired with a control that lists the
//! observation after both doses:
//!
//! * ID 1 / 2: dose 100, obs, dose 50 at the first instant (NONMEM 5 / control 7.5).
//! * ID 3 / 4: the same tie at `TIME 12`, on residual drug (6.506 / 9.006).
//! * ID 5 / 6: an `ADDL`-implied dose at 12, obs, an `SS=1` dose (6.506 / 3.578): the
//!   implied dose lands before the observation, the `SS=1` row after it.
//! * ID 7: an `ADDL`-implied dose, obs, a plain dose (6.506).
//! * ID 8: dose, obs, dose, obs at 12: the second observation sees both (9.006).
//!
//! On the merge-base `e99c6322`, IDs 1, 3, 5, 7 and the first observation of ID 8 read the
//! controls' values (ID 5: 3.578, the steady state) and the objective was far off.
//!
//! `nonmem_anchor/lagged_tie.ctl` (the same model with `ALAG1 = 1`) holds the same tie
//! with lagged doses: dose 100 / obs / dose 100 at the first instant (ID 1) and at `TIME
//! 12` on residual drug (ID 3), each with a control (IDs 2, 4), and a record at the
//! lagged arrival `t + 1`. That record reads both doses (NONMEM 10.0 at ID 1). Moving the
//! second dose up the tie gap moved its arrival past the record, which then read 5.0:
//! the reader moves the part of the tie before that dose down instead.
//!
//! Tier 2: one `predict()`, one dual walk per subject and one `fit()` at `maxiter = 0`, on
//! the closed form and on an `[odes]` twin of each anchor.

use ferx_core::pk::compute_predictions_with_states;
use ferx_core::sens::provider::subject_eta_grad;
use ferx_core::{
    fit, parse_full_model_file, predict, read_nonmem_csv, CompiledModel, FitOptions, Population,
};
use std::path::Path;

/// Each anchor with its closed-form and `[odes]` twins.
const ANCHORS: [(&str, [&str; 2]); 2] = [
    ("interleaved_tie", ["interleaved_tie_fit", "interleaved_tie_ode_fit"]),
    ("lagged_tie", ["lagged_tie_fit", "lagged_tie_ode_fit"]),
];

/// Every `(anchor, twin)` pair.
fn twins() -> impl Iterator<Item = (&'static str, &'static str)> {
    ANCHORS.iter().flat_map(|&(name, twins)| twins.map(move |t| (name, t)))
}

/// `(ID, TIME, PRED)` of every observation (EVID = 0) row in the NONMEM `.tab`.
fn nonmem_pred(name: &str) -> Vec<(String, f64, f64)> {
    let path = format!("nonmem_anchor/results/{name}.tab");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut lines = text.lines().skip_while(|l| !l.trim_start().starts_with("ID"));
    let header: Vec<&str> = lines.next().expect("header").split_whitespace().collect();
    let col = |c: &str| header.iter().position(|h| *h == c).expect(c);
    let (id, time, evid, pred) = (col("ID"), col("TIME"), col("EVID"), col("PRED"));
    lines
        .map(|l| {
            l.split_whitespace()
                .map(|v| v.parse::<f64>().unwrap_or_else(|e| panic!("{path}: {v}: {e}")))
                .collect::<Vec<f64>>()
        })
        .filter(|r| r[evid] == 0.0)
        .map(|r| (format!("{}", r[id] as i64), r[time], r[pred]))
        .collect()
}

/// The final `#OBJV` in the NONMEM `.ext` (the `-1000000000` row).
fn nonmem_objv(name: &str) -> f64 {
    let path = format!("nonmem_anchor/results/{name}.ext");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let row = text
        .lines()
        .find(|l| l.split_whitespace().next() == Some("-1000000000"))
        .expect("final-estimate row");
    row.split_whitespace().last().unwrap().parse().unwrap()
}

fn setup(name: &str, twin: &str) -> (CompiledModel, FitOptions, Population) {
    let parsed = parse_full_model_file(Path::new(&format!("nonmem_anchor/{twin}.ferx")))
        .unwrap_or_else(|e| panic!("{twin}: {e}"));
    let pop = read_nonmem_csv(Path::new(&format!("nonmem_anchor/{name}.csv")), None, None)
        .unwrap_or_else(|e| panic!("{twin}: {e}"));
    (parsed.model, parsed.fit_options, pop)
}

/// Compare `got` with NONMEM's rows one by one; returns the worst absolute error. Each
/// value is checked finite before the fold (`f64::max` would drop a NaN).
fn assert_matches(name: &str, leg: &str, got: &[(String, f64, f64)], bound: f64) -> f64 {
    let nm = nonmem_pred(name);
    assert_eq!(got.len(), nm.len(), "{leg}: observation count");
    let mut worst = 0.0_f64;
    for ((id, t, v), (nid, nt, want)) in got.iter().zip(&nm) {
        assert!(
            id == nid && (t - nt).abs() < 1e-9,
            "{leg}: ferx row ({id}, {t}) is NONMEM's ({nid}, {nt})"
        );
        assert!(v.is_finite(), "{leg} ID {id} TIME {t}: {v}");
        let err = (v - want).abs();
        assert!(err.is_finite(), "{leg} ID {id} TIME {t}: NONMEM {want}");
        assert!(
            err < bound,
            "{leg} ID {id} TIME {t}: ferx {v} vs NONMEM {want} (|error| {err:.3e})"
        );
        worst = worst.max(err);
    }
    println!("{leg}: worst |ferx − NONMEM| {worst:.3e} over {} observations", nm.len());
    worst
}

fn via_predict(m: &CompiledModel, pop: &Population) -> Vec<(String, f64, f64)> {
    predict(m, pop, &m.default_params)
        .expect("predict")
        .into_iter()
        .map(|p| (p.id, p.time, p.pred))
        .collect()
}

// Measured worst |ferx − NONMEM PRED|: see each test's printout; the smallest defect it
// guards is the observation reading the second dose, 2.5 away (ID 1/3/7: 50 / 20), or
// a lagged record missing it, 5 away (`lagged_tie` ID 1/3: 100 / 20).
const PRED_BOUND: f64 = 1e-6;

/// The `nth` NONMEM `PRED` of `id` at `t` in anchor `name`.
fn nm_at(name: &str, id: &str, t: f64, nth: usize) -> f64 {
    let nm = nonmem_pred(name);
    nm.iter().filter(|r| r.0 == id && r.1 == t).nth(nth).map(|r| r.2).unwrap()
}

/// `predict()` at η = 0 against NONMEM's `PRED`, on both twins of each anchor. The
/// controls (IDs 2, 4, 6) list the observation after both doses, so a fix that hid every
/// co-timed dose fails.
#[test]
fn predict_scores_an_obs_between_two_co_timed_doses_after_the_first() {
    for (name, twin) in twins() {
        let (m, _, pop) = setup(name, twin);
        assert_matches(name, &format!("{twin} predict"), &via_predict(&m, &pop), PRED_BOUND);
    }
    // The straddle itself, on NONMEM's own table: each case and its control differ.
    let at = |id, t, nth| nm_at("interleaved_tie", id, t, nth);
    for (case, control, t) in [("1", "2", 0.0), ("3", "4", 12.0), ("5", "6", 12.0)] {
        assert!((at(case, t, 0) - at(control, t, 0)).abs() > 1.0, "ID {case}/{control}");
    }
    assert!((at("8", 12.0, 0) - at("8", 12.0, 1)).abs() > 1.0, "ID 8's two observations");
    // Lagged: the record at the arrival reads both doses, as its control does, and not
    // the first alone (5.0 at ID 1, which the up-move gave).
    let at = |id, t| nm_at("lagged_tie", id, t, 0);
    for (case, control, t) in [("1", "2", 1.0), ("3", "4", 13.0)] {
        assert!((at(case, t) - at(control, t)).abs() < 1e-12, "ID {case}/{control}");
    }
    assert!((at("1", 1.0) - 10.0).abs() < 1e-12, "ID 1 at the arrival: {}", at("1", 1.0));
}

/// The dual walk (the adjoint's recorder) at η = 0, rows labelled with `predict()`'s.
#[test]
fn dual_walk_scores_an_obs_between_two_co_timed_doses_after_the_first() {
    for (name, twin) in twins() {
        let (m, _, pop) = setup(name, twin);
        let eta = vec![0.0; m.n_eta];
        let labels = via_predict(&m, &pop);
        let mut got = Vec::new();
        for s in &pop.subjects {
            let obs = subject_eta_grad(&m, s, &m.default_params.theta, &eta).unwrap_or_else(|| {
                panic!("{twin} ID {}: routed to FD, the dual walk is not exercised", s.id)
            });
            assert_eq!(obs.len(), s.obs_times.len(), "{twin} ID {}: dual rows", s.id);
            got.extend(obs.iter().map(|o| (s.id.clone(), o.f)));
        }
        assert_eq!(got.len(), labels.len(), "{twin}: dual vs predict row count");
        let got: Vec<_> = got
            .into_iter()
            .zip(labels)
            .map(|((id, f), (pid, t, _))| {
                assert_eq!(id, pid, "dual and predict rows are in one subject order");
                (id, t, f)
            })
            .collect();
        assert_matches(name, &format!("{twin} dual"), &got, PRED_BOUND);
    }
}

// Measured worst |dual − FD| / (1 + |FD|) of ∂f/∂η at η = 0.1, h = 1e-5: 2.7e-11 on the
// closed form, 2.8e-11 on the ODE twin (macOS arm64), so ~35× headroom.
const FD_TOL: f64 = 1e-9;

/// The dual walk's `∂f/∂η` against central finite differences of the `f64` production
/// predictor, on every subject of both twins (the tied doses included), at a non-zero η.
#[test]
fn dual_eta_gradient_matches_fd_on_the_tied_fixture() {
    let h = 1e-5;
    for (name, twin) in twins() {
        let (m, _, pop) = setup(name, twin);
        let theta = &m.default_params.theta;
        let mut worst = 0.0_f64;
        for s in &pop.subjects {
            let eta = vec![0.1; m.n_eta];
            let dual = subject_eta_grad(&m, s, theta, &eta)
                .unwrap_or_else(|| panic!("{twin} ID {}: routed to FD", s.id));
            for k in 0..m.n_eta {
                let (mut ep, mut em) = (eta.clone(), eta.clone());
                ep[k] += h;
                em[k] -= h;
                let fp = compute_predictions_with_states(&m, s, theta, &ep).0;
                let fm = compute_predictions_with_states(&m, s, theta, &em).0;
                assert_eq!(fp.len(), dual.len(), "{twin} ID {}: rows", s.id);
                for (j, o) in dual.iter().enumerate() {
                    let fd = (fp[j] - fm[j]) / (2.0 * h);
                    let got = o.df_deta[k];
                    assert!(fd.is_finite() && got.is_finite(), "{twin} ID {} obs {j}", s.id);
                    let err = (got - fd).abs() / (1.0 + fd.abs());
                    assert!(err.is_finite(), "{twin} ID {} obs {j}: {err}", s.id);
                    assert!(
                        err < FD_TOL,
                        "{twin} ID {} obs {j}: dual {got} vs FD {fd} (rel {err:.3e})",
                        s.id
                    );
                    worst = worst.max(err);
                }
            }
        }
        println!("{twin}: worst dual-vs-FD ∂f/∂η {worst:.3e}");
    }
}

const OFV_BOUND: f64 = 1e-5;

/// `fit()` at `maxiter = 0` against NONMEM's `#OBJV`, η live, on both twins.
#[test]
fn fit_objective_with_an_obs_between_two_co_timed_doses_matches_nonmem() {
    for (name, twin) in twins() {
        let want = nonmem_objv(name);
        let (m, opts, pop) = setup(name, twin);
        let r = fit(&m, &pop, &m.default_params, &opts).expect("fit");
        assert!(r.ofv.is_finite(), "{twin}: OFV {}", r.ofv);
        let err = (r.ofv - want).abs();
        println!("{twin}: ferx OFV {:.10}, NONMEM {want:.10}, |Δ| {err:.3e}", r.ofv);
        assert!(err < OFV_BOUND, "{twin}: ferx OFV {} vs NONMEM {want} (|Δ| {err:.3e})", r.ofv);
        assert!(
            !r.warnings.iter().any(|w| w.contains("finite-difference inner gradients")),
            "{twin}: a subject routed to FD: {:?}",
            r.warnings
        );
    }
}
