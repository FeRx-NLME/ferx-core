//! `SS=1` infusions whose duration exceeds the dosing interval (overlapping pulses).
//!
//! At steady state an infusion of length `T_inf = m·II + r` (`0 < r ≤ II`) has `m + 1` pulses
//! running on `[0, r)` of every cycle and `m` on `[r, II)`, and at the record `m` previous
//! pulses are still infusing — they stop at `T_inf − II`, `T_inf − 2·II`, … after it. Every
//! engine used to drop the whole steady state for such a dose except the analytic
//! superposition: the closed-form event walk, its recorded dual, and the ODE engine and its
//! recorded dual returned a zero state at the record.
//!
//! Reference: `nonmem_anchor/ss_infusion_overlap_ref_{1cpt,2cpt}.csv`, an exact pulse-train
//! superposition outside ferx (`ss_infusion_overlap_ref.py`: modal matrix exponential, every
//! virtual pulse summed until it underflows, exact piecewise propagation after the record).
//! NONMEM: `ss_infusion_overlap_{1cpt,2cpt}.ctl` (`ADVAN1 TRANS2` / `ADVAN3 TRANS4`,
//! `MAXEVAL=0`), run with NONMEM 7.6.0 (beta 1, native Windows gfortran build) at `4339dde5`;
//! tables in `nonmem_anchor/results/ss_infusion_overlap_{1cpt,2cpt}.tab`. NONMEM's PRED
//! agrees with the reference to 6.1e-16 (1-cpt) and 1.2e-14 (2-cpt, ADVAN3's own round-off,
//! uniform over IDs), so it places the still-running SS pulses, the lag on an SS infusion and
//! the record-time `WT` exactly as the reference does. ferx is compared with both.
//!
//! Dataset (`ss_infusion_overlap_gen.py`), `II = 8`, `RATE = 50`: `T_inf = 1.5·II` (ID 1),
//! `2.5·II` (IDs 2, 4, 5), exactly `2·II` (ID 3, the `r = II` edge); `ALAG = 3` (IDs 4, 6,
//! the record-seeded state); `WT` stepping at `t = 10` (IDs 5, 6 — the closed-form *event
//! walk*; the flat IDs take the superposition). Every subject gets a non-SS infusion at
//! `t = 24` landing on residual drug.

use std::path::PathBuf;

fn anchor(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("nonmem_anchor");
    p.push(name);
    p
}

fn reference(m: &str) -> std::collections::HashMap<(String, u64), f64> {
    let text = std::fs::read_to_string(anchor(&format!("ss_infusion_overlap_ref_{m}.csv")))
        .expect("the reference table is committed");
    text.lines()
        .skip(1)
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let t: f64 = f[1].parse().unwrap();
            ((f[0].to_string(), t.to_bits()), f[2].parse().unwrap())
        })
        .collect()
}

type Table = std::collections::HashMap<(String, u64), f64>;

/// NONMEM's `PRED` column from `results/ss_infusion_overlap_{m}.tab`, keyed like [`reference`].
fn nonmem(m: &str) -> Table {
    let text = std::fs::read_to_string(anchor(&format!("results/ss_infusion_overlap_{m}.tab")))
        .expect("the NONMEM table is committed");
    let mut lines = text.lines().skip(1);
    let head: Vec<&str> = lines.next().expect("header").split_whitespace().collect();
    let col = |name: &str| head.iter().position(|h| *h == name).expect("column");
    let (id, time, pred) = (col("ID"), col("TIME"), col("PRED"));
    lines
        .map(|l| {
            let f: Vec<f64> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
            (((f[id] as u64).to_string(), f[time].to_bits()), f[pred])
        })
        .collect()
}

/// Worst relative error of `predict()` against the reference, per ID group.
fn worst(model: &str, m: &str, ids: &[&str]) -> f64 {
    worst_against(model, &reference(m), ids)
}

/// Worst relative error of `predict()` against `want`, per ID group.
fn worst_against(model: &str, want: &Table, ids: &[&str]) -> f64 {
    let parsed = ferx_core::parse_full_model_file(&anchor(model)).expect("model parses");
    let (population, _) = ferx_core::read_nonmem_csv_with_covariates(
        &anchor("ss_infusion_overlap.csv"),
        parsed.covariate_decls.as_deref().unwrap_or(&[]),
        &[],
        None,
    )
    .expect("dataset loads");
    let preds = ferx_core::predict(&parsed.model, &population, &parsed.model.default_params)
        .expect("predict");
    let mut worst = 0.0_f64;
    let mut n = 0;
    for p in preds.iter().filter(|p| ids.contains(&p.id.as_str())) {
        let w = want[&(p.id.clone(), p.time.to_bits())];
        let rel = (p.pred - w).abs() / w.abs();
        assert!(rel.is_finite(), "{model} ID {} t={}: {} vs {w}", p.id, p.time, p.pred);
        worst = worst.max(rel);
        n += 1;
    }
    assert!(n > 0, "{model}: no row of {ids:?} compared");
    eprintln!("{model} {ids:?}: worst relative error {worst:.3e} over {n} rows");
    worst
}

const FLAT: &[&str] = &["1", "2", "3", "4"];
const STEPPED: &[&str] = &["5", "6"];
const ALL: &[&str] = &["1", "2", "3", "4", "5", "6"];
/// Closed forms vs NONMEM: the measured worst is 8.3e-15 (2-cpt), so 1e-13 is ~12x headroom.
const BOUND_CLOSED: f64 = 1e-13;

/// Closed form: superposition (flat IDs) and the event walk (`WT`-stepped IDs).
#[test]
fn overlapping_ss_infusion_matches_the_reference_on_the_closed_forms() {
    for m in ["1cpt", "2cpt"] {
        let model = format!("ss_infusion_overlap_{m}_fit.ferx");
        // Measured on Linux: superposition 5.1e-16 / 3.6e-15 (1-/2-cpt), event walk
        // 5.0e-16 / 1.6e-15; before #2786 the event walk read 9.8e-1 (an empty state).
        assert!(worst(&model, m, FLAT) < 1e-13, "{model} superposition");
        assert!(worst(&model, m, STEPPED) < 1e-13, "{model} event walk");
    }
}

/// The ODE engine, every ID.
#[test]
fn overlapping_ss_infusion_matches_the_reference_on_the_ode_engine() {
    for m in ["1cpt", "2cpt"] {
        let model = format!("ss_infusion_overlap_{m}_ode_fit.ferx");
        // Measured on Linux at `ode_reltol = ode_abstol = 1e-12`: 5.8e-13 / 3.0e-13 (1-/2-cpt);
        // before #2786, 9.8e-1 (an empty state).
        assert!(worst(&model, m, ALL) < 1e-11, "{model}");
    }
}

/// NONMEM's own PRED, every engine. The reference above is what NONMEM was checked against;
/// this pins ferx to NONMEM directly, so a change to the reference script cannot move both.
#[test]
fn overlapping_ss_infusion_matches_nonmem() {
    for m in ["1cpt", "2cpt"] {
        let want = nonmem(m);
        let closed = format!("ss_infusion_overlap_{m}_fit.ferx");
        let ode = format!("ss_infusion_overlap_{m}_ode_fit.ferx");
        // Measured on Linux x86_64: superposition 6.1e-16 / 8.3e-15 (1-/2-cpt), event walk
        // 0 / 6.7e-15, ODE 5.8e-13 / 3.1e-13 — the 2-cpt floor is ADVAN3's own round-off.
        let w_flat = worst_against(&closed, &want, FLAT);
        let w_step = worst_against(&closed, &want, STEPPED);
        let w_ode = worst_against(&ode, &want, ALL);
        assert!(w_flat < BOUND_CLOSED, "{closed} superposition vs NONMEM: {w_flat:.3e}");
        assert!(w_step < BOUND_CLOSED, "{closed} event walk vs NONMEM: {w_step:.3e}");
        assert!(w_ode < 1e-11, "{ode} vs NONMEM: {w_ode:.3e}");
    }
}

/// The one-subject example of #3761: an estimated duration with an eta, whose inner search tries
/// durations up to 2.7e20 h.
const ESTIMATED_DURATION: &str = "
[parameters]
  theta TVCL(3.0, 0.01, 100)
  theta TVV(30, 0.1, 1000)
  theta TVP(3.0, 0.05, 1000)
  omega E1 ~ 0.1
  omega E2 ~ 0.1
  omega E3 ~ 0.2
  sigma PROP ~ 0.15 (sd)
[individual_parameters]
  CL = TVCL*exp(E1)
  V = TVV*exp(E2)
  D1 = TVP*exp(E3)
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(PROP)
";

const ESTIMATED_DURATION_DATA: &str = "ID,TIME,DV,EVID,AMT,CMT,RATE,II,SS,MDV
1,0,.,1,100,1,-2,12,1,1
1,0.5,0.8945,0,0,1,0,0,0,0
1,1,1.5268,0,0,1,0,0,0,0
1,2,2.5718,0,0,1,0,0,0,0
1,4,2.1861,0,0,1,0,0,0,0
1,6,1.5050,0,0,1,0,0,0,0
1,9,0.4756,0,0,1,0,0,0,0
1,11.9,0.2973,0,0,1,0,0,0,0
";

/// A fit with an estimated steady-state infusion duration ends (#3761): the pulses still running
/// were summed one by one, 2e19 of them at a duration the inner search tries. The fits run on
/// their own thread, so that sum fails here at the limit instead of holding the suite; they take
/// under 0.1 s. FOCEI at the initial estimates, the objective of the version before the event walk
/// read that sum (`125919947`), and one outer iteration of FOCEI and Laplace.
#[test]
fn a_fit_with_an_estimated_ss_infusion_duration_ends() {
    use ferx_core::{fit, EstimationMethod, FitOptions};
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let dir = tempfile::tempdir().expect("tmp");
        let csv = dir.path().join("d.csv");
        std::fs::write(&csv, ESTIMATED_DURATION_DATA).expect("write");
        let model =
            ferx_core::parser::model_parser::parse_full_model(ESTIMATED_DURATION).expect("parse");
        let data = ferx_core::read_nonmem_csv(&csv, None, None).expect("data");
        for (method, outer_maxiter) in [
            (EstimationMethod::FoceI, 0),
            (EstimationMethod::FoceI, 1),
            (EstimationMethod::Laplace, 1),
        ] {
            let options = FitOptions {
                method,
                outer_maxiter,
                run_covariance_step: false,
                threads: Some(1),
                verbose: false,
                ..FitOptions::default()
            };
            let ofv = fit(&model.model, &data, &model.model.default_params, &options)
                .map(|f| f.ofv)
                .map_err(|e| e.to_string());
            let _ = tx.send(ofv);
        }
    });
    let next = || {
        rx.recv_timeout(std::time::Duration::from_secs(60))
            .expect("the fit is still running after 60 s")
            .expect("fit")
    };
    let (start, focei, laplace) = (next(), next(), next());
    eprintln!("FOCEI {start} -> {focei}, Laplace {laplace}");
    assert!((start - -6.8588).abs() < 1e-3, "FOCEI at the initial estimates: {start}");
    assert!(focei.is_finite() && focei < start, "FOCEI after one iteration: {focei}");
    assert!(laplace.is_finite() && laplace < start, "Laplace after one iteration: {laplace}");
}

/// Twelve simulated subjects of [`ESTIMATED_DURATION`]'s model and design.
#[rustfmt::skip]
const TWELVE: [[f64; 7]; 12] = [
    [2.0336, 1.9598, 3.3129, 2.8413, 1.9221, 2.0643, 1.6679],
    [1.8865, 1.5281, 2.919, 4.1504, 3.434, 2.1205, 0.9792],
    [1.5873, 2.2317, 3.6318, 4.0674, 2.8068, 1.6469, 1.0439],
    [1.1397, 1.058, 2.0815, 2.5811, 1.5986, 1.3483, 0.9878],
    [0.9791, 1.3247, 1.7763, 2.8795, 2.6594, 1.2596, 0.5],
    [2.598, 2.6666, 2.5121, 3.3049, 3.0134, 2.5451, 2.0905],
    [2.1201, 3.62, 3.7855, 3.9908, 4.6847, 3.0787, 1.9796],
    [2.2103, 2.806, 4.5889, 4.3226, 3.3018, 2.5536, 2.0705],
    [2.149, 2.7605, 4.4302, 3.2032, 2.3267, 2.0137, 1.6772],
    [4.8619, 4.4479, 5.3884, 5.8158, 4.0371, 5.6057, 2.9625],
    [2.2715, 2.1412, 4.9096, 4.2005, 3.119, 1.9949, 1.6372],
    [3.1389, 4.2033, 5.925, 4.3506, 4.2689, 2.0643, 3.6477],
];

/// A Laplace fit of [`ESTIMATED_DURATION`] to [`TWELVE`] improves on its start (#3774). Two of
/// the subjects have their mode where the infusion ends at a sample. They counted as
/// unconverged, so the start (-0.196) was rejected, and the first trial that was not, at the
/// lower bounds of `TVCL` and `TVV`, became the best: 316.2 after these iterations, 338.3 at the
/// end of the fit. The full fit ends at -2.787.
#[test]
fn a_laplace_fit_starts_from_modes_at_which_an_infusion_ends_at_a_sample() {
    use ferx_core::{fit, EstimationMethod, FitOptions};
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,RATE,II,SS,MDV\n");
    for (i, dv) in TWELVE.iter().enumerate() {
        csv += &format!("{},0,.,1,100,1,-2,12,1,1\n", i + 1);
        for (t, y) in [0.5, 1.0, 2.0, 4.0, 6.0, 9.0, 11.9].iter().zip(dv) {
            csv += &format!("{},{t},{y},0,0,1,0,0,0,0\n", i + 1);
        }
    }
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("d.csv");
    std::fs::write(&path, csv).expect("write");
    let model =
        ferx_core::parser::model_parser::parse_full_model(ESTIMATED_DURATION).expect("parse");
    let data = ferx_core::read_nonmem_csv(&path, None, None).expect("data");
    let options = FitOptions {
        method: EstimationMethod::Laplace,
        outer_maxiter: 5,
        run_covariance_step: false,
        threads: Some(1),
        verbose: false,
        ..FitOptions::default()
    };
    let r = fit(&model.model, &data, &model.model.default_params, &options).expect("fit");
    eprintln!("Laplace after 5 iterations: {}", r.ofv);
    assert!(r.ofv < -0.3, "no better than the start: {}", r.ofv);
}
