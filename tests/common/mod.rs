//! Shared test helpers for the integration tests.
//!
//! Integration tests live in separate crates and can only see the *public* API,
//! so this lives in `tests/common/` (a subdirectory, which Cargo does not treat
//! as its own test binary) and is pulled in with `mod common;`. Not every test
//! uses every helper, hence the crate-level `allow(dead_code)`.

#![allow(dead_code)]

use ferx_core::types::{DoseEvent, Subject};

/// Build a [`Subject`] from the fields tests usually vary, defaulting the
/// boilerplate vectors (covariates, occasions, …) to empty and `cens` to
/// all-uncensored (`vec![0; obs_times.len()]`). Set any remaining field on the
/// returned value, e.g.
///
/// ```ignore
/// let mut s = common::subject("1", doses, obs_times, observations, obs_cmts);
/// s.reset_times = vec![12.0];
/// ```
///
/// Centralizing the full-field literal means a new `Subject` field is added in
/// one place here rather than in every integration-test file.
pub fn subject(
    id: &str, doses: Vec<DoseEvent>, obs_times: Vec<f64>, observations: Vec<f64>,
    obs_cmts: Vec<usize>,
) -> Subject {
    let n = obs_times.len();
    Subject {
        id: id.into(),
        doses,
        obs_times,
        observations,
        obs_cmts,
        cens: vec![0; n],
        ..Default::default()
    }
}

/// Build a TTE-only [`Population`](ferx_core::types::Population) from `(time, dv)`
/// pairs: `dv == 1` is an exact event, anything else is right-censored. Every row
/// is a single `Event` record on CMT 2 (entry time 0). Shared by the TTE smoke
/// (`tte_smoke.rs`) and convergence (`tte_convergence.rs`) integration tests so the
/// one-record-per-subject construction lives in a single place.
#[cfg(feature = "survival")]
pub fn tte_pop_from_pairs(data: &[(f64, u8)]) -> ferx_core::types::Population {
    use ferx_core::types::{EventType, ObsRecord, Population};
    let subjects = data
        .iter()
        .enumerate()
        .map(|(i, &(t, dv))| {
            let event_type = if dv == 1 { EventType::Exact } else { EventType::RightCensored };
            let mut s = subject(&format!("{}", i + 1), vec![], vec![], vec![], vec![]);
            s.obs_records = vec![ObsRecord::Event { time: t, event_type, entry_time: 0.0, cmt: 2 }];
            s
        })
        .collect();

    Population {
        covariate_names: vec![],
        dv_column: "DV".to_string(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
        subjects,
    }
}

/// Build a two-cause competing-risks TTE population on CMTs 2 and 3 from
/// `(time, cause)` rows. `cause == 2` or `3` is an exact event on that CMT with
/// the *other* cause right-censored at the same time (the cause-specific layout
/// of §3.6); `cause == 0` (or any other value) is right-censored on both. One
/// subject per row, entry time 0.
#[cfg(feature = "survival")]
pub fn tte_competing_pop(rows: &[(f64, u8)]) -> ferx_core::types::Population {
    use ferx_core::types::{EventType, ObsRecord, Population};
    let subjects = rows
        .iter()
        .enumerate()
        .map(|(i, &(t, cause))| {
            let rec = |cmt: usize| ObsRecord::Event {
                time: t,
                event_type: if cause == cmt as u8 {
                    EventType::Exact
                } else {
                    EventType::RightCensored
                },
                entry_time: 0.0,
                cmt,
            };
            let mut s = subject(&format!("{}", i + 1), vec![], vec![], vec![], vec![]);
            s.obs_records = vec![rec(2), rec(3)];
            s
        })
        .collect();

    Population {
        covariate_names: vec![],
        dv_column: "DV".to_string(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
        subjects,
    }
}

/// Build a binary / logistic population (#760): `subjects[i] = (x, &[(time, state)])`
/// is one subject with baseline covariate `X = x` and the given binary observations
/// on `cmt` (`state ∈ {0,1}`, though the state validation is exercised separately by
/// passing a `2`). Times feed the per-record `TIME` builtin in the logit predictor.
/// One `DiscreteState` `ObsRecord` per observation; no doses.
#[cfg(feature = "survival")]
pub fn binary_pop(subjects: &[(f64, Vec<(f64, u8)>)], cmt: usize) -> ferx_core::types::Population {
    use ferx_core::types::{ObsRecord, Population};
    let subjects = subjects
        .iter()
        .enumerate()
        .map(|(i, (x, obs))| {
            let mut s = subject(&format!("{}", i + 1), vec![], vec![], vec![], vec![]);
            s.covariates.insert("X".to_string(), *x);
            s.obs_records = obs
                .iter()
                .map(|&(t, st)| ObsRecord::DiscreteState {
                    time: t,
                    raw_time: t,
                    state: st as usize,
                    cmt,
                })
                .collect();
            s
        })
        .collect();

    Population {
        covariate_names: vec!["X".to_string()],
        dv_column: "DV".to_string(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
        subjects,
    }
}

/// Each window AUC of an adaptive run matches `refs[i]` to `tol` relative (#943).
///
/// `windows_in(band)` runs the scenario with `auc_target = band` and returns how many
/// realized windows fall in it — the only view of the window AUCs the public API gives.
/// The bands are first checked pairwise disjoint, so a count of 1 in band `i` is window `i`
/// and no other; tightening the reference spacing or widening the band past that point
/// fails here, by name, instead of quietly letting two windows swap.
pub fn assert_window_aucs_match(
    windows_in: &dyn Fn((f64, f64)) -> usize, refs: &[f64], tol: f64, label: &str,
) {
    let band_of = |r: f64| (r * (1.0 - tol), r * (1.0 + tol));
    for (i, &a) in refs.iter().enumerate() {
        for (j, &b) in refs.iter().enumerate().skip(i + 1) {
            let (ba, bb) = (band_of(a), band_of(b));
            assert!(
                ba.1 < bb.0 || bb.1 < ba.0,
                "{label}: windows {i} and {j}: references {a} and {b} are closer than the \
                 band ({tol:e}), so a count of 1 no longer identifies the window"
            );
        }
    }
    assert_eq!(windows_in((0.0, f64::MAX)), refs.len(), "{label}: number of realized windows");
    for (i, &r) in refs.iter().enumerate() {
        assert_eq!(
            windows_in(band_of(r)),
            1,
            "{label}: window {i}: ferx's AUC24 is not within {tol:e} of mrgsolve's {r}"
        );
    }
}

/// The number of realized windows `res` scores in its `auc_target` band.
pub fn windows_in_band(res: &ferx_core::AdaptiveSimulationResult) -> usize {
    let n_windows = res.decisions.len() - 1;
    let attain = res.metrics[0].auc_target_attainment.expect("auc_target declared");
    let n = attain * n_windows as f64;
    assert!((n - n.round()).abs() < 1e-9, "attainment {attain} is k/{n_windows}");
    n.round() as usize
}

/// η = 0 for every subject of `pop` (#2580, #2583): the typical-value patient an mrgsolve
/// kit simulates. A model's `omega ~ 1e-10` still draws an η of order 1e-5, which offsets
/// every trough and AUC one-sidedly against such a kit — the whole of the gap the vanco
/// anchors once attributed to the solvers. The one η = 0 builder: every adaptive kit anchor
/// that runs at η = 0 uses it, whichever entry point it then calls. The renal and platelet
/// anchors still draw η (#2580's out-of-scope table): renal CL never reads `ETA_CL`, and
/// the platelet gap has another cause.
///
/// η only: on an IOV model κ is still drawn, so the run is not the typical-value patient
/// there. None of its callers (the vanco, vanco-loading and vanco-interval anchors) has κ.
pub fn typical_value_etas(
    model: &ferx_core::CompiledModel, pop: &ferx_core::types::Population,
) -> ferx_core::SuppliedEtas {
    let ids: Vec<String> = pop.subjects.iter().map(|s| s.id.clone()).collect();
    let n = ids.len();
    ferx_core::SuppliedEtas::from_table(
        ids,
        model.eta_names.clone(),
        vec![vec![0.0; model.n_eta]; n],
    )
    .expect("η = 0 table")
}

/// Run `spec` at [`typical_value_etas`]. Seed 1, as every kit run uses.
pub fn simulate_from_spec_at_typical_value(
    model: &ferx_core::CompiledModel, pop: &ferx_core::types::Population,
    spec: &ferx_core::sim::adaptive::AdaptiveDosingSpec,
) -> ferx_core::AdaptiveSimulationResult {
    let etas = typical_value_etas(model, pop);
    let inputs = ferx_core::AdaptiveInputs::new(&model.default_params).with_etas(&etas);
    // `AdaptiveSimulateOptions` is `#[non_exhaustive]`: build from `default()`.
    let mut opts = ferx_core::AdaptiveSimulateOptions::default();
    opts.seed = Some(1);
    ferx_core::simulate_adaptive_from_spec_with_inputs(model, pop, &inputs, 1, spec, &opts)
        .expect("adaptive run at η = 0 passes the default verifier")
}

/// The warfarin anchors' NONMEM SEs, from the `-1000000001` row of
/// `nonmem_anchor/results/<stem>.ext`: θ1..θ4, the Ω diagonal, and with `iov` the first
/// IOV block. Shared by the eval-only (`covariance_s_nonmem_eval_anchor.rs`) and converged
/// (`warfarin_covariance_nonmem.rs`) covariance anchors, which read the same runs.
pub fn warfarin_nonmem_ses(stem: &str, iov: bool) -> Vec<f64> {
    let path = format!("nonmem_anchor/results/{stem}.ext");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let header: Vec<&str> = text
        .lines()
        .find(|l| l.trim_start().starts_with("ITERATION"))
        .expect("header")
        .split_whitespace()
        .collect();
    let row: Vec<f64> = text
        .lines()
        .find(|l| l.split_whitespace().next() == Some("-1000000001"))
        .unwrap_or_else(|| panic!("{path}: no SE row"))
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let mut cols =
        vec!["THETA1", "THETA2", "THETA3", "THETA4", "OMEGA(1,1)", "OMEGA(2,2)", "OMEGA(3,3)"];
    if iov {
        cols.push("OMEGA(4,4)");
    }
    cols.iter()
        .map(|c| row[header.iter().position(|h| h == c).unwrap_or_else(|| panic!("{c}"))])
        .collect()
}

/// Rows of a committed NONMEM output under `nonmem_anchor/results/` (`.phi`, `.tab`, `.ext`), as
/// `header → value` maps. The first line (`TABLE NO. …`) is skipped and the next is the header;
/// a later `TABLE NO.` line (a second table in the same file) is dropped.
pub fn nonmem_rows(file: &str) -> Vec<std::collections::HashMap<String, f64>> {
    let text = std::fs::read_to_string(std::path::Path::new("nonmem_anchor/results").join(file))
        .unwrap_or_else(|e| panic!("{file} must be readable: {e}"));
    let mut lines = text.lines().skip(1);
    let header: Vec<String> =
        lines.next().expect("a header line").split_whitespace().map(str::to_string).collect();
    lines
        .filter(|l| !l.trim_start().starts_with("TABLE"))
        .map(|l| {
            header
                .iter()
                .cloned()
                .zip(l.split_whitespace().map(|v| v.parse().expect("a number")))
                .collect()
        })
        .collect()
}
