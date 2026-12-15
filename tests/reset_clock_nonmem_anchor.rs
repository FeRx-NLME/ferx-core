//! NONMEM measurement for #1978: what `TIME` reads inside `[odes]` and in a non-Gaussian
//! record's predictor after an `EVID=3/4` row restarts `TIME`.
//!
//! The reader shifts a reset period that restarts `TIME` past the previous one
//! (`RESET_SEGMENT_GAP`, `src/io/datareader.rs`), so the engine clock of period 2 runs at
//! `t + offset` while the record was written at `t`. Three surfaces read that engine clock:
//! the `[odes]` right-hand side (the integrator's `t`), a `[binary_model]` linear predictor
//! (`for_each_binary_lp`, `src/categorical/mod.rs`), and an `[event_model] hazard`
//! (integrated in ODE time, and read at an exact event). #1978 asked what NONMEM reads there
//! before changing anything. This file holds the answer.
//!
//! # The measurement
//!
//! Three fixtures, `nonmem_anchor/reset_clock_{ode,cat,tte}.ctl`, each on two-period data
//! whose period 2 restarts `TIME` at 0 on a reset row (`make_reset_clock_fixtures.py`). Each
//! is fitted by NONMEM; then, at NONMEM's optimum and with `MAXEVAL=0`
//! (`make_reset_clock_arms.py`):
//!
//! * `shifted`: the same model on the data moved exactly as ferx's reader moves it. This is
//!   the objective NONMEM reports *if the clock keeps running*.
//! * `control`: the time term zeroed. Nothing reads the clock, so ferx and NONMEM must agree
//!   whatever clock either uses; a gap anywhere else is then the clock and nothing else.
//!
//! The TTE arms run at η = 0 (see `make_reset_clock_arms.py` for the unrelated Laplace-level
//! gap that motivates it), so the written data has an evaluation arm of its own, `eval`.
//!
//! NONMEM 7.5.1 (`nmfe75`, `pmx` image `872eb1f3b96d`), 2026-10-14. ADVAN6 for the ODE
//! fixtures: in that image ADVAN13 aborts with `LSODA CODE -3` whenever an ETA is live.
//! ADVAN14 gives the same objectives to <= 2e-5.
//!
//! # The answer
//!
//! **NONMEM reads `TIME` as written on all three surfaces.** Directly, from its tables:
//! `$DES`'s `T` restarts at the reset row (a compartment integrating `T` holds `TIME²/2` in
//! both periods); the binary log-odds and the TTE hazard in `$ERROR` read the written
//! `TIME`; and the TTE cumulative hazard is the hazard integrated on the restarted clock.
//! ferx before #1978 scored each written dataset at NONMEM's *`shifted`* objective, so the engine
//! clock was a defect, not a documented difference:
//!
//! | fixture | NONMEM written | ferx before #1978 | NONMEM shifted | ΔOFV (ferx − NONMEM) |
//! |---|---|---|---|---|
//! | `ode` (`[odes]` reads `TIME`) | −1442.1814208 | 6205.4986098 | 6205.4986098 | 7647.68 |
//! | `cat` (`[binary_model]` reads `TIME`) | 779.5259695 | 914.1576717 | 914.1576675 | 134.63 |
//! | `tte` (`hazard` reads `TIME`, η = 0) | 4032.7939587 | 4271.4439361 | 4271.4439368 | 238.65 |
//!
//! ferx on Linux aarch64; macOS arm64 differs only in the cat cell's 8th significant figure
//! (finite-difference Laplace). With the time term removed (`control`), ferx and NONMEM
//! agree to 4.7e-8 (ode), 6.6e-5 (cat) and 4.5e-7 (tte). Since #2437's exact η-Hessian
//! the cat control agrees to 7.4e-10 on Linux and macOS alike.
//!
//! #1978 fixed the clock: ferx now reads the written `TIME` on all three surfaces, and the
//! `*_matches_nonmem_written` tests assert NONMEM's written objective (measured |ΔOFV| on
//! macOS arm64: ode 7.6e-11, cat 5.8e-10, tte 4.6e-7), each still ≥ `CLOCK_GAP_MIN` from the
//! shifted arm. The `*_reads_the_engine_clock` tests that pinned the old clock are gone.
//!
//! Tier 2: `maxiter = 0`, one objective evaluation per cell, no convergence loop.

use std::path::PathBuf;

use ferx_core::{fit, prepare_run};

fn anchor(name: &str) -> String {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("nonmem_anchor");
    p.push(name);
    p.to_string_lossy().into_owned()
}

/// Header + numeric rows of a NONMEM output file under `nonmem_anchor/results/`, skipping
/// the `TABLE NO.` line.
fn table(name: &str) -> (Vec<String>, Vec<Vec<f64>>) {
    let text = std::fs::read_to_string(anchor(&format!("results/{name}")))
        .unwrap_or_else(|e| panic!("results/{name}: {e}"));
    let mut lines = text.lines().filter(|l| !l.starts_with("TABLE NO."));
    let header: Vec<String> =
        lines.next().expect("header").split_whitespace().map(str::to_string).collect();
    let rows = lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().map(|x| x.parse().expect("numeric cell")).collect())
        .collect();
    (header, rows)
}

fn col(header: &[String], name: &str) -> usize {
    header.iter().position(|h| h == name).unwrap_or_else(|| panic!("column {name} in {header:?}"))
}

/// The objective at NONMEM's final row (`-1000000000`) of `results/<stem>.ext`.
fn nm_ofv(stem: &str) -> f64 {
    let (h, rows) = table(&format!("{stem}.ext"));
    let obj = col(&h, "OBJ");
    rows.iter()
        .find(|r| r[0] == -1_000_000_000.0)
        .map(|r| r[obj])
        .unwrap_or_else(|| panic!("{stem}.ext: no final row"))
}

/// ferx's objective for `nonmem_anchor/<model>.ferx` on `nonmem_anchor/<data>.csv`, evaluated
/// once (`maxiter = 0` in every model file).
fn ferx_ofv(model: &str, data: &str) -> f64 {
    let run = prepare_run(&anchor(&format!("{model}.ferx")), Some(&anchor(&format!("{data}.csv"))))
        .unwrap_or_else(|e| panic!("{model}: the anchor model and dataset load: {e}"));
    let r = fit(&run.parsed.model, &run.population, &run.init_params, &run.parsed.fit_options)
        .unwrap_or_else(|e| panic!("{model}: the evaluation runs: {e}"));
    assert!(r.ofv.is_finite(), "{model}: OFV {}", r.ofv);
    r.ofv
}

/// The ferx-vs-NONMEM bound per fixture. Measured on main, worst over each fixture's
/// control and running-clock cells, Linux aarch64 (`tools/linux-test.sh`) / macOS arm64:
/// ode 4.9e-8 / 4.4e-8, tte 6.2e-7 / 6.2e-7. Each bound sits ≥ 10× above both. The clock
/// gaps they separate are 134 to 7648.
///
/// cat is the binary endpoint's Laplace, so it carries the data-term η-Hessian: 6.6e-5 /
/// 7.8e-5 on the Shi (2021) ε^⅓ finite difference, 1.5e-6 on #2437's posterior-SD finite
/// difference (Linux x86_64 / macOS arm64, cat/control), and 7.4e-10 on the exact η-Hessian
/// that replaced both (7.399e-10 / 7.396e-10). The bound sits 13× above the exact gap and
/// 150× below the finite difference's, so a binary endpoint falling back to a stencil fails
/// here.
const OFV_TOL_ODE: f64 = 5e-7;
/// `reset_clock_tad` (#3612): measured |ΔOFV| 6.646e-9 and worst relative IPRED gap 4.516e-9,
/// the same on macOS arm64 and Linux aarch64 (`tools/linux-test.sh`); each bound sits ≥ 15×
/// above. Before #3612 (per-subject clocks): ΔOFV 9.68,
/// IPRED 0.124.
const OFV_TOL_TAD: f64 = 1e-7;
const IPRED_TOL_TAD: f64 = 1e-7;
#[cfg(feature = "survival")]
const OFV_TOL_CAT: f64 = 1e-8;
#[cfg(feature = "survival")]
const OFV_TOL_TTE: f64 = 5e-6;

/// The clock gap the fixtures were built to produce: any reading of `TIME` that is not the
/// written one moves the objective by far more than this.
const CLOCK_GAP_MIN: f64 = 100.0;

fn report(label: &str, ferx: f64, nm: f64) -> f64 {
    let d = (ferx - nm).abs();
    eprintln!("{label}: ferx {ferx:.10} NONMEM {nm:.10} |dOFV| {d:.3e}");
    d
}

// ---------------------------------------------------------------------------------------
// What NONMEM reads, from its own tables. No ferx involved.
// ---------------------------------------------------------------------------------------

/// `$DES`'s `T` restarts with `TIME` at an `EVID=4` row. Compartment 2 of
/// `reset_clock_ode.ctl` integrates `DADT(2) = T` and is zeroed by the reset, so it holds
/// `TIME²/2` if `T` is the written `TIME`, and `((t + 73)² − 73²)/2` if it keeps running past
/// period 1 (73 = ferx's offset). The `shifted` arm, where the data's `TIME` itself runs on,
/// holds the latter: the probe distinguishes the two.
#[test]
fn nonmem_des_t_restarts_at_the_reset_row() {
    let (h, rows) = table("reset_clock_ode.tab");
    let (id, time, evid, probe) =
        (col(&h, "ID"), col(&h, "TIME"), col(&h, "EVID"), col(&h, "PROBE"));
    let (mut cur, mut in_p2, mut period2_obs) = (f64::NAN, false, 0);
    for r in &rows {
        if r[id] != cur {
            (cur, in_p2) = (r[id], false);
        }
        in_p2 |= r[evid] == 4.0;
        let want = r[time] * r[time] / 2.0;
        assert!(
            (r[probe] - want).abs() <= 1e-8 * want.max(1.0),
            "TIME {} PROBE {} want {want}",
            r[time],
            r[probe]
        );
        if in_p2 && r[evid] == 0.0 {
            period2_obs += 1;
        }
    }
    assert_eq!(period2_obs, 20 * 11, "period-2 observations checked");

    // the running-clock arm, for contrast: the integral of T since the reset row's TIME
    let (h, rows) = table("reset_clock_ode_shifted.tab");
    let (id, time, evid, probe) =
        (col(&h, "ID"), col(&h, "TIME"), col(&h, "EVID"), col(&h, "PROBE"));
    let (mut cur, mut reset) = (f64::NAN, 0.0);
    for r in &rows {
        if r[id] != cur {
            (cur, reset) = (r[id], 0.0);
        }
        if r[evid] == 4.0 {
            reset = r[time];
        }
        let want = (r[time] * r[time] - reset * reset) / 2.0;
        assert!(
            (r[probe] - want).abs() <= 1e-8 * want.max(1.0),
            "shifted: TIME {} PROBE {} want {want}",
            r[time],
            r[probe]
        );
    }
}

/// `$ERROR` reads the written `TIME` at a binary record and at a TTE record after the
/// restart: the tabled log-odds and hazard are the model evaluated at the written `TIME`.
#[test]
fn nonmem_error_reads_the_written_time() {
    // reset_clock_cat.ctl: LP = THETA(1) + THETA(2)*TIME + ETA(1)
    let (th0, tht) = (-1.0125653067216978, 0.028349473864571983);
    let (h, rows) = table("reset_clock_cat.tab");
    let (time, evid, lp, eta) = (col(&h, "TIME"), col(&h, "EVID"), col(&h, "LP"), col(&h, "ETA1"));
    let mut n = 0;
    for r in rows.iter().filter(|r| r[evid] == 0.0) {
        let want = th0 + tht * r[time] + r[eta];
        assert!((r[lp] - want).abs() <= 1e-12, "cat: TIME {} LP {}", r[time], r[lp]);
        n += 1;
    }
    assert_eq!(n, 50 * 12, "cat: binary records checked");

    // reset_clock_tte_eval.ctl: HAZ = H0*EXP(GAM*TIME)*EXP(BETA*CONC), every TTE record in
    // period 2
    let (h0, beta, gam) = (0.019846376447344233, 0.14887686935395772, 0.041821685439565881);
    let (h, rows) = table("reset_clock_tte_eval.tab");
    let (time, cmt, evid, ipred, haz) =
        (col(&h, "TIME"), col(&h, "CMT"), col(&h, "EVID"), col(&h, "IPRED"), col(&h, "HAZ"));
    let mut n = 0;
    for r in rows.iter().filter(|r| r[cmt] == 2.0 && r[evid] == 0.0) {
        let want = h0 * (gam * r[time]).exp() * (beta * r[ipred]).exp();
        assert!(
            (r[haz] / want - 1.0).abs() <= 1e-12,
            "tte: TIME {} HAZ {} want {want}",
            r[time],
            r[haz]
        );
        n += 1;
    }
    assert_eq!(n, 40, "tte: one TTE record per subject");
}

// ---------------------------------------------------------------------------------------
// [odes] reading TIME
// ---------------------------------------------------------------------------------------

#[test]
fn ode_control_matches_nonmem() {
    let d = report(
        "ode/control",
        ferx_ofv("reset_clock_ode_control", "reset_clock_ode"),
        nm_ofv("reset_clock_ode_control"),
    );
    assert!(d <= OFV_TOL_ODE, "ode/control |dOFV| {d:.3e}");
}

#[test]
fn ode_matches_nonmem_written() {
    let ferx = ferx_ofv("reset_clock_ode", "reset_clock_ode");
    let d = report("ode/written", ferx, nm_ofv("reset_clock_ode"));
    assert!(d <= OFV_TOL_ODE, "ode |dOFV| {d:.3e}");
    // Non-degenerate: the engine clock's objective (NONMEM's shifted arm) is far away.
    let gap = report("ode/written-vs-shifted", ferx, nm_ofv("reset_clock_ode_shifted"));
    assert!(gap >= CLOCK_GAP_MIN, "ode: clock gap {gap:.3e}");
}

// ---------------------------------------------------------------------------------------
// [odes] reading TAFD and TAD across a restart (#3612, #3611)
// ---------------------------------------------------------------------------------------

/// `TAFD` and `TAD` restart with a reset that restarts `TIME`: inside a restart period both
/// read only that period's doses (`reset_clock_tad.ctl` spells them from per-record anchor
/// columns, `$DES`'s `T` restarting at the reset row). Two doses per period; IDs 1–10 restart
/// with an `EVID=4` dose, IDs 11–20 with an `EVID=3` row and the period's first dose 3 h later,
/// so both clocks are read negative in a restarted pre-dose window. Asserts the objective
/// and every observation's IPRED against NONMEM's table.
#[test]
fn tad_matches_nonmem_across_a_restart() {
    let run = prepare_run(&anchor("reset_clock_tad.ferx"), Some(&anchor("reset_clock_tad.csv")))
        .expect("the anchor model and dataset load");
    let r = fit(&run.parsed.model, &run.population, &run.init_params, &run.parsed.fit_options)
        .expect("the evaluation runs");
    let d = report("tad/written", r.ofv, nm_ofv("reset_clock_tad"));
    let (h, rows) = table("reset_clock_tad.tab");
    let (evid, ipred) = (col(&h, "EVID"), col(&h, "IPRED"));
    let nm_ipred: Vec<f64> = rows.iter().filter(|r| r[evid] == 0.0).map(|r| r[ipred]).collect();
    let ferx_ipred: Vec<f64> = r.subjects.iter().flat_map(|s| s.ipred.iter().copied()).collect();
    assert_eq!(ferx_ipred.len(), nm_ipred.len(), "observation count");
    let mut worst = 0.0_f64;
    for (k, (f, n)) in ferx_ipred.iter().zip(&nm_ipred).enumerate() {
        assert!(f.is_finite() && n.is_finite(), "row {k}: ferx {f} NONMEM {n}");
        worst = worst.max((f - n).abs() / n.abs().max(1e-3));
    }
    eprintln!("tad/written: worst IPRED relative gap {worst:.3e}");
    assert!(d <= OFV_TOL_TAD, "tad |dOFV| {d:.3e}");
    assert!(worst <= IPRED_TOL_TAD, "tad: worst IPRED relative gap {worst:.3e}");
}

// ---------------------------------------------------------------------------------------
// [binary_model] and [event_model] reading TIME
// ---------------------------------------------------------------------------------------

#[cfg(feature = "survival")]
#[test]
fn cat_control_matches_nonmem() {
    let d = report(
        "cat/control",
        ferx_ofv("reset_clock_cat_control", "reset_clock_cat"),
        nm_ofv("reset_clock_cat_control"),
    );
    assert!(d <= OFV_TOL_CAT, "cat/control |dOFV| {d:.3e}");
}

#[cfg(feature = "survival")]
#[test]
fn cat_matches_nonmem_written() {
    let ferx = ferx_ofv("reset_clock_cat", "reset_clock_cat");
    let d = report("cat/written", ferx, nm_ofv("reset_clock_cat"));
    assert!(d <= OFV_TOL_CAT, "cat |dOFV| {d:.3e}");
    // Non-degenerate: the engine clock's objective (NONMEM's shifted arm) is far away.
    let gap = report("cat/written-vs-shifted", ferx, nm_ofv("reset_clock_cat_shifted"));
    assert!(gap >= CLOCK_GAP_MIN, "cat: clock gap {gap:.3e}");
}

#[cfg(feature = "survival")]
#[test]
fn tte_control_matches_nonmem() {
    let d = report(
        "tte/control",
        ferx_ofv("reset_clock_tte_control", "reset_clock_tte"),
        nm_ofv("reset_clock_tte_control"),
    );
    assert!(d <= OFV_TOL_TTE, "tte/control |dOFV| {d:.3e}");
}

#[cfg(feature = "survival")]
#[test]
fn tte_matches_nonmem_written() {
    let ferx = ferx_ofv("reset_clock_tte_eval", "reset_clock_tte");
    let d = report("tte/written", ferx, nm_ofv("reset_clock_tte_eval"));
    assert!(d <= OFV_TOL_TTE, "tte |dOFV| {d:.3e}");
    // Non-degenerate: the engine clock's objective (NONMEM's shifted arm) is far away.
    let gap = report("tte/written-vs-shifted", ferx, nm_ofv("reset_clock_tte_shifted"));
    assert!(gap >= CLOCK_GAP_MIN, "tte: clock gap {gap:.3e}");
}

/// `predict_survival`'s f64 hazard readout reads the written `TIME` (#3609 re-check, note 1):
/// the `tte_eval` model (hazard `∝ exp(GAM·TIME)`) on two identical periods, the second
/// restarting `TIME` at an `EVID=4` row, gives period 2 the `H` and `h` of period 1. The
/// fit's objective takes the dual path, so the anchors above cannot see this readout.
/// Mutations: an offset of `0.0` in `apply_segment_boundary` moves `H`; one in
/// `rhs_ext_params_at` moves `h`.
#[cfg(feature = "survival")]
#[test]
fn predict_survival_reads_the_written_time_after_a_restart() {
    let mut csv = String::from("ID,TIME,DV,AMT,EVID,CMT,MDV\n");
    for evid in [1, 4] {
        csv.push_str(&format!("1,0,.,100,{evid},1,1\n"));
        for t in [1, 6, 12] {
            csv.push_str(&format!("1,{t},5.0,.,0,1,0\n"));
        }
        csv.push_str("1,20,0,.,0,2,0\n");
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("d.csv");
    std::fs::write(&data, csv).unwrap();
    let run = prepare_run(&anchor("reset_clock_tte_eval.ferx"), Some(data.to_str().unwrap()))
        .expect("the model and the two-period data load");
    let s = &run.population.subjects[0];
    assert_eq!(s.reset_times.len(), 1, "premise: one restarting reset");
    let r = s.reset_times[0];
    assert!(r > 20.0, "premise: period 2 runs on a shifted engine clock ({r})");
    let p1 = [0.5, 3.0, 9.0, 15.0];
    let grid: Vec<f64> = p1.iter().copied().chain(p1.iter().map(|t| r + t)).collect();
    let rows =
        ferx_core::predict_survival(&run.parsed.model, &run.population, &run.init_params, &grid)
            .expect("predict_survival");
    let at = |t: f64| rows.iter().find(|x| x.time == t).unwrap_or_else(|| panic!("row at {t}"));
    let mut worst = 0.0f64;
    for t in p1 {
        let (a, b) = (at(t), at(r + t));
        assert!(a.cum_hazard > 0.0 && a.hazard > 0.0, "at {t}");
        for (x, y) in [(a.cum_hazard, b.cum_hazard), (a.hazard, b.hazard)] {
            let err = ((y - x) / x).abs();
            assert!(err.is_finite(), "both periods at {t}: {x} vs {y}");
            worst = worst.max(err);
        }
    }
    eprintln!("predict_survival period 2 vs 1: worst relative gap {worst:.3e}");
    // Measured 9.5e-16 (macOS arm64); the mutations below move it to O(1).
    assert!(worst <= 1e-13, "period 2 vs period 1: {worst:.3e}");
}

/// #3612, #3611: a hazard reading `TAFD` or `TAD` restarts with the clock too. The same
/// two-period data and model as above, with `GAM * TIME` read as `GAM * TAFD` or
/// `GAM * TAD`: period 2 predicts what period 1 does. Mutation: drop the restart period's
/// `TAFD` write in `write_segment_clocks` and seed the hazard readout's `TAFD` with the
/// subject's first dose (`rhs_ext_params_at`).
#[cfg(feature = "survival")]
#[test]
fn predict_survival_reads_the_dose_clocks_after_a_restart() {
    let mut csv = String::from("ID,TIME,DV,AMT,EVID,CMT,MDV\n");
    for evid in [1, 4] {
        csv.push_str(&format!("1,0,.,100,{evid},1,1\n"));
        for t in [1, 6, 12] {
            csv.push_str(&format!("1,{t},5.0,.,0,1,0\n"));
        }
        csv.push_str("1,20,0,.,0,2,0\n");
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let data = dir.path().join("d.csv");
    std::fs::write(&data, csv).unwrap();
    let base = std::fs::read_to_string(anchor("reset_clock_tte_eval.ferx")).unwrap();
    for clock in ["TAFD", "TAD"] {
        let src = base.replace("exp(GAM * TIME)", &format!("exp(GAM * {clock})"));
        assert_ne!(src, base, "premise: the hazard reads the clock");
        let m = dir.path().join(format!("{clock}.ferx"));
        std::fs::write(&m, src).unwrap();
        let run = prepare_run(m.to_str().unwrap(), Some(data.to_str().unwrap())).expect("loads");
        let r = run.population.subjects[0].reset_times[0];
        let p1 = [0.5, 3.0, 9.0, 15.0];
        let grid: Vec<f64> = p1.iter().copied().chain(p1.iter().map(|t| r + t)).collect();
        let rows = ferx_core::predict_survival(
            &run.parsed.model,
            &run.population,
            &run.init_params,
            &grid,
        )
        .expect("predict_survival");
        let at = |t: f64| rows.iter().find(|x| x.time == t).unwrap_or_else(|| panic!("row {t}"));
        let mut worst = 0.0f64;
        for t in p1 {
            let (a, b) = (at(t), at(r + t));
            for (x, y) in [(a.cum_hazard, b.cum_hazard), (a.hazard, b.hazard)] {
                let err = ((y - x) / x).abs();
                assert!(err.is_finite() && x > 0.0, "{clock} at {t}: {x} vs {y}");
                worst = worst.max(err);
            }
        }
        eprintln!("predict_survival `{clock}` period 2 vs 1: worst relative gap {worst:.3e}");
        assert!(worst <= 1e-13, "{clock}: period 2 vs period 1: {worst:.3e}");
    }
}
