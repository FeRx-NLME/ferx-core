//! NONMEM anchor for the dense `[derived]` grid (#3423): `IPRED` between records under a
//! time-varying covariate.
//!
//! NONMEM 7.6.0 (`nonmem:7.6.0-anchor` image), `nonmem_anchor/derived_dense_grid.ctl`,
//! `ADVAN2 TRANS2`, FOCE-I `MAXEVAL=0 POSTHOC` at fixed parameters, on six sparse q12h subjects
//! whose `WT` goes 70 → 100 at the t = 30 sample. Its dataset adds an `EVID=2` row every 0.5 h
//! carrying the next record's `WT` (NOCB): such a row repeats the parameters NONMEM already
//! propagates that interval with, so its `IPRED` is the model's between records — the quantity
//! ferx's grid readouts compute without any row. ferx reads the records only
//! (`derived_dense_grid_ferx.csv`). Regenerate: from `nonmem_anchor/`,
//! `python3 derived_dense_grid_gen.py`, then run the control stream (numbers in
//! `results/derived_dense_grid.{tab,ext,phi,nm.json}`).
//!
//! One evaluation, so Tier 2 (not gated). Compared: ferx's `integral(IPRED, window=12,
//! step=0.5)` with the trapezoid of NONMEM's grid `IPRED` on the same 0.5 h points, and
//! `max(IPRED, step=0.5)` with the maximum over NONMEM's grid and sample rows. Over (25, 30]
//! the t = 30 sample governs (`WT` = 100); a readout under the previous record (the t = 25
//! sample, `WT` = 70) moves the third window's AUC by 4.2 % (measured), far outside the bounds below.

use ferx_core::io::datareader::read_nonmem_csv;
use ferx_core::parser::model_parser::parse_full_model_file;
use std::path::Path;

/// NONMEM's `.tab`: per subject, `(TIME, EVID, IPRED)` rows and the POSTHOC η.
fn nonmem_table() -> Vec<(Vec<(f64, f64, f64)>, [f64; 3])> {
    let text = std::fs::read_to_string("nonmem_anchor/results/derived_dense_grid.tab").unwrap();
    let mut subjects: Vec<(Vec<(f64, f64, f64)>, [f64; 3])> = Vec::new();
    for line in text.lines().skip(2) {
        let v: Vec<f64> = line.split(',').map(|x| x.trim().parse().unwrap()).collect();
        let id = v[0] as usize;
        if subjects.len() < id {
            subjects.push((Vec::new(), [v[4], v[5], v[6]]));
        }
        subjects[id - 1].0.push((v[1], v[2], v[3]));
    }
    subjects
}

#[test]
fn dense_grid_ipred_matches_nonmem_between_records() {
    let parsed = parse_full_model_file(Path::new("nonmem_anchor/derived_dense_grid_fit.ferx"))
        .expect("anchor model parses");
    let pop = read_nonmem_csv(Path::new("nonmem_anchor/derived_dense_grid_ferx.csv"), None, None)
        .expect("anchor data reads");
    let res =
        ferx_core::fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options)
            .expect("maxiter = 0 fit runs");
    let nm = nonmem_table();
    assert_eq!(nm.len(), res.subjects.len());

    let (mut eta_gap, mut auc_gap, mut cmax_gap) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (sr, (rows, nm_eta)) in res.subjects.iter().zip(&nm) {
        for (e, n) in sr.eta.iter().zip(nm_eta) {
            let gap = (e - n).abs();
            assert!(gap.is_finite(), "η {e} vs {n}");
            eta_gap = eta_gap.max(gap);
        }
        // NONMEM's grid rows (EVID=2; at a dose time the row sorts after the dose).
        let grid: Vec<(f64, f64)> =
            rows.iter().filter(|r| r.1 == 2.0).map(|r| (r.0, r.2)).collect();
        assert_eq!(grid.len(), 121);
        let col = |name: &str| &sr.extra_columns.iter().find(|(n, _)| n == name).unwrap().1;
        let obs_times = &pop.subjects.iter().find(|s| s.id == sr.id).unwrap().obs_times;
        for (&t, &got) in obs_times.iter().zip(col("AUC")) {
            let a = (t / 12.0).floor() * 12.0;
            let pts: Vec<&(f64, f64)> =
                grid.iter().filter(|(x, _)| *x >= a - 1e-9 && *x <= a + 12.0 + 1e-9).collect();
            assert_eq!(pts.len(), 25);
            let want: f64 =
                pts.windows(2).map(|w| (w[1].0 - w[0].0) * (w[0].1 + w[1].1) * 0.5).sum();
            let gap = ((got - want) / want).abs();
            assert!(gap.is_finite(), "AUC at {t}: {got} vs {want}");
            auc_gap = auc_gap.max(gap);
        }
        // ferx's grid runs from the first dose to the last sample, joined with the samples.
        assert!(obs_times.iter().all(|t| t.is_finite()));
        let last = obs_times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let cands: Vec<f64> = rows
            .iter()
            .filter(|r| (r.1 == 2.0 || r.1 == 0.0) && r.0 <= last)
            .map(|r| r.2)
            .collect();
        assert!(cands.iter().all(|c| c.is_finite()));
        let want = cands.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let gap = ((col("CMAX")[0] - want) / want).abs();
        assert!(gap.is_finite(), "CMAX {} vs {want}", col("CMAX")[0]);
        cmax_gap = cmax_gap.max(gap);
    }
    eprintln!("ferx vs NONMEM: η {eta_gap:e}, window AUC {auc_gap:e}, CMAX {cmax_gap:e}");
    // Measured on macOS arm64: η 3.6e-8, AUC 6.7e-9, CMAX 4.8e-9 — the two EBE searches' own
    // convergence; the readouts add nothing beyond it. Bounds at about 10× the realised gaps.
    assert!(eta_gap < 4e-7, "POSTHOC η gap {eta_gap:e}");
    assert!(auc_gap < 7e-8, "window AUC gap {auc_gap:e}");
    assert!(cmax_gap < 5e-8, "CMAX gap {cmax_gap:e}");
    // NONMEM's objective of the same evaluation (`results/derived_dense_grid.ext`).
    assert!((res.ofv - 49.558_669_434_693_93).abs() < 1e-5, "OFV {}", res.ofv);
}
