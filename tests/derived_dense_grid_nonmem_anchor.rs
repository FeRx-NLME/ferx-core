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
//!
//! The second test (#3442, `derived_dense_formc.ctl`) runs the same grid through a Form C output
//! whose `$ERROR` reads the depot amount, `TIME` and `WT`; its dataset (`derived_dense_formc.csv`)
//! also has an `EVID=2` row ahead of each dose, the left limit an `integral` window closes on.

use ferx_core::io::datareader::read_nonmem_csv;
use ferx_core::parser::model_parser::parse_full_model_file;
use std::path::Path;

/// NONMEM's `.tab` `results/<stem>.tab`: per subject, `(TIME, EVID, IPRED)` rows and the
/// POSTHOC η.
fn nonmem_table(stem: &str) -> Vec<(Vec<(f64, f64, f64)>, [f64; 3])> {
    let text = std::fs::read_to_string(format!("nonmem_anchor/results/{stem}.tab")).unwrap();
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

/// ferx's `nonmem_anchor/<model>_fit.ferx` on the records against NONMEM's
/// `results/<stem>.tab`: the worst POSTHOC η, window-AUC and CMAX gaps, and ferx's OFV.
/// `n_grid` is the number of `EVID=2` rows per subject.
fn grid_gaps(model: &str, stem: &str, n_grid: usize) -> ([f64; 3], f64) {
    let path = format!("nonmem_anchor/{model}_fit.ferx");
    let parsed = parse_full_model_file(Path::new(&path)).expect("anchor model parses");
    let pop = read_nonmem_csv(Path::new("nonmem_anchor/derived_dense_grid_ferx.csv"), None, None)
        .expect("anchor data reads");
    let res =
        ferx_core::fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options)
            .expect("maxiter = 0 fit runs");
    let nm = nonmem_table(stem);
    assert_eq!(nm.len(), res.subjects.len());

    let (mut eta_gap, mut auc_gap, mut cmax_gap) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (sr, (rows, nm_eta)) in res.subjects.iter().zip(&nm) {
        for (e, n) in sr.eta.iter().zip(nm_eta) {
            let gap = (e - n).abs();
            assert!(gap.is_finite(), "η {e} vs {n}");
            eta_gap = eta_gap.max(gap);
        }
        // NONMEM's grid rows (EVID=2; at a dose time the grid row sorts after the dose, and
        // a pre-dose row, when the dataset has one, ahead of it).
        let grid: Vec<(f64, f64)> =
            rows.iter().filter(|r| r.1 == 2.0).map(|r| (r.0, r.2)).collect();
        assert_eq!(grid.len(), n_grid);
        let col = |name: &str| &sr.extra_columns.iter().find(|(n, _)| n == name).unwrap().1;
        let obs_times = &pop.subjects.iter().find(|s| s.id == sr.id).unwrap().obs_times;
        for (&t, &got) in obs_times.iter().zip(col("AUC")) {
            let a = (t / 12.0).floor() * 12.0;
            let mut pts: Vec<&(f64, f64)> =
                grid.iter().filter(|(x, _)| *x >= a - 1e-9 && *x <= a + 12.0 + 1e-9).collect();
            // The window opens on the post-dose row and closes on the pre-dose one (ferx's
            // right edge is the left limit).
            if pts.len() > 1 && pts[0].0 == pts[1].0 {
                pts.remove(0);
            }
            if pts.len() > 1 && pts[pts.len() - 1].0 == pts[pts.len() - 2].0 {
                pts.pop();
            }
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
    ([eta_gap, auc_gap, cmax_gap], res.ofv)
}

#[test]
fn dense_grid_ipred_matches_nonmem_between_records() {
    let ([eta_gap, auc_gap, cmax_gap], ofv) =
        grid_gaps("derived_dense_grid", "derived_dense_grid", 121);
    eprintln!("ferx vs NONMEM: η {eta_gap:e}, window AUC {auc_gap:e}, CMAX {cmax_gap:e}");
    // Measured on macOS arm64: η 3.6e-8, AUC 6.7e-9, CMAX 4.8e-9 — the two EBE searches' own
    // convergence; the readouts add nothing beyond it. Bounds at about 10× the realised gaps.
    assert!(eta_gap < 4e-7, "POSTHOC η gap {eta_gap:e}");
    assert!(auc_gap < 7e-8, "window AUC gap {auc_gap:e}");
    assert!(cmax_gap < 5e-8, "CMAX gap {cmax_gap:e}");
    // NONMEM's objective of the same evaluation (`results/derived_dense_grid.ext`).
    assert!((ofv - 49.558_669_434_693_93).abs() < 1e-5, "OFV {ofv}");
}

/// #3442: the same grid with a Form C output (`nonmem_anchor/derived_dense_formc.ctl`, on the
/// same data), whose `$ERROR` reads the depot amount `A(1)`, the row's `TIME` and its `WT`. Each
/// grid readout reads the depot and `TIME` at the readout, and `WT` of the
/// governing record (an `EVID=2` row carries the next record's, NOCB).
#[test]
fn dense_grid_form_c_output_matches_nonmem_between_records() {
    let ([eta_gap, auc_gap, cmax_gap], ofv) =
        grid_gaps("derived_dense_formc", "derived_dense_formc", 126);
    eprintln!("Form C ferx vs NONMEM: η {eta_gap:e}, window AUC {auc_gap:e}, CMAX {cmax_gap:e}");
    // Measured on macOS arm64: η 3.2e-7, AUC 4.7e-8, CMAX 1.1e-8, against 9.5e-3 window AUC
    // when the window's right edge read NONMEM's post-dose row (the depot term's jump). Bounds
    // at about 10× the realised gaps.
    assert!(eta_gap < 3e-6, "POSTHOC η gap {eta_gap:e}");
    assert!(auc_gap < 5e-7, "window AUC gap {auc_gap:e}");
    assert!(cmax_gap < 1e-7, "CMAX gap {cmax_gap:e}");
    // NONMEM's objective of the same evaluation (`results/derived_dense_formc.ext`).
    assert!((ofv - 52.230_509_554_418_88).abs() < 1e-5, "OFV {ofv}");
}

/// #3423 `at()`: `at(IPRED, time = 27.5)` and `at(IPRED, tad = 5.5)` against NONMEM's grid
/// `IPRED` at those times (`EVID=2` rows of `results/derived_dense_grid.tab`). 27.5 lies in
/// (25, 30], governed by the t = 30 sample (`WT` = 100); each sample's `tad = 5.5` target is
/// its referent dose + 5.5, a 0.5 h grid point. The model is the anchor's, with the two columns
/// added to its `[derived]` block.
#[test]
fn at_matches_nonmem_grid_ipred() {
    let src = std::fs::read_to_string("nonmem_anchor/derived_dense_grid_fit.ferx").unwrap();
    let src = src.replace(
        "[derived]\n",
        "[derived]\n  C275 = at(IPRED, time = 27.5)\n  CT55 = at(IPRED, tad = 5.5)\n",
    );
    assert!(src.contains("C275"));
    let parsed = ferx_core::parser::model_parser::parse_full_model(&src).expect("model parses");
    let pop = read_nonmem_csv(Path::new("nonmem_anchor/derived_dense_grid_ferx.csv"), None, None)
        .expect("anchor data reads");
    let res =
        ferx_core::fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options)
            .expect("maxiter = 0 fit runs");
    let nm = nonmem_table("derived_dense_grid");
    let mut worst = 0.0_f64;
    for (sr, (rows, _)) in res.subjects.iter().zip(&nm) {
        // NONMEM's grid IPRED at `t`. Every target here is a time the oral level is continuous
        // at, so the side of a co-timed dose does not matter.
        let nm_at = |t: f64| {
            let r = rows.iter().find(|r| r.1 == 2.0 && (r.0 - t).abs() < 1e-9);
            r.unwrap_or_else(|| panic!("no NONMEM grid row at {t}")).2
        };
        let col = |name: &str| &sr.extra_columns.iter().find(|(n, _)| n == name).unwrap().1;
        let subject = pop.subjects.iter().find(|s| s.id == sr.id).unwrap();
        let mut pairs: Vec<(f64, f64)> = col("C275").iter().map(|&c| (c, nm_at(27.5))).collect();
        for (j, &c) in col("CT55").iter().enumerate() {
            let referent = subject.obs_times[j] - sr.per_obs_tad[j];
            assert_eq!(referent % 12.0, 0.0, "the referent is a dose time");
            pairs.push((c, nm_at(referent + 5.5)));
        }
        for (got, want) in pairs {
            let gap = ((got - want) / want).abs();
            assert!(gap.is_finite(), "{got} vs {want}");
            worst = worst.max(gap);
        }
    }
    eprintln!("at() ferx vs NONMEM grid IPRED: worst |rel| {worst:e}");
    // Measured on macOS arm64: 7.0e-9; a readout branch propagated with the previous record's
    // parameters (mutant) gave 0.167. The CMAX bound of
    // `dense_grid_ipred_matches_nonmem_between_records`: both compare single grid readouts with
    // NONMEM's grid `IPRED`.
    assert!(worst < 5e-8, "at() gap {worst:e}");
}
