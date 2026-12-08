//! NONMEM anchor for dense `[derived]` readouts on a closed form with `[initial_conditions]`
//! (#3441): `IPRED` between records with an `A_0` baseline, across an `EVID=4` reset.
//!
//! NONMEM 7.6.0 (`nonmem:7.6.0-anchor` image), `nonmem_anchor/derived_dense_init.ctl`,
//! `ADVAN2 TRANS2` with `A_0(2) = CONC0 * V`, FOCE-I `MAXEVAL=0 POSTHOC` at fixed parameters, on
//! the six sparse q12h subjects of the #3423 anchor, each with its own static `CONC0`; the t = 36
//! dose is `EVID=4`, which empties the system and re-lays `A_0`. Its dataset adds an `EVID=2` row
//! every 0.5 h carrying the subject's static `CONC0`, so its `IPRED` (and `PRED`, at zero η) is
//! the model's between records; at a dose time one grid row sorts before the dose (the left
//! limit, ferx's `Before` side) and one after it (`After`). ferx reads the records only (`derived_dense_init_ferx.csv`).
//! Regenerate: from `nonmem_anchor/`, `python3 derived_dense_init_gen.py`, then `nm3` the control
//! stream (numbers in `results/derived_dense_init.{tab,ext,phi,nm.json}`).
//!
//! One evaluation, so Tier 2 (not gated). Compared per observation row: ferx's
//! `integral(IPRED, window=12, step=0.5)` with the trapezoid of NONMEM's grid `IPRED` over the
//! window (the post-dose row at its left edge, the pre-dose row at its right edge), and
//! `min(IPRED, window=12, step=0.5)` with the minimum over the same rows. The window `[24, 36)`
//! ends on the reset: its right edge is the residue plus the first `A_0` decayed over 36 h,
//! not the fresh `A_0` (the side rule, `init_origin_side`). The same comparison on `PRED`
//! (`PAUC`, `PMIN`) is η-free, so it bounds the init and side arithmetic to the table's 13
//! digits, apart from either tool's EBE search.

use ferx_core::io::datareader::read_nonmem_csv;
use ferx_core::parser::model_parser::parse_full_model_file;
use std::path::Path;

/// One subject's NONMEM grid of one column: `(TIME, value before the events there, value after
/// them)`, and its POSTHOC η.
type Grid = (Vec<(f64, f64, f64)>, [f64; 3]);

/// NONMEM's `.tab`, grid rows (`EVID=2`) only, column `col` (3 `IPRED`, 7 `PRED`): the first
/// row at a time is the `Before` side, the last the `After` side (equal away from a dose).
fn nonmem_grid(col: usize) -> Vec<Grid> {
    let text = std::fs::read_to_string("nonmem_anchor/results/derived_dense_init.tab").unwrap();
    let mut subjects: Vec<Grid> = Vec::new();
    for line in text.lines().skip(2) {
        let v: Vec<f64> = line.split(',').map(|x| x.trim().parse().unwrap()).collect();
        let id = v[0] as usize;
        if subjects.len() < id {
            subjects.push((Vec::new(), [v[4], v[5], v[6]]));
        }
        if v[2] != 2.0 {
            continue;
        }
        let grid = &mut subjects[id - 1].0;
        match grid.last_mut() {
            Some(last) if last.0 == v[1] => last.2 = v[col],
            _ => grid.push((v[1], v[col], v[col])),
        }
    }
    subjects
}

/// The window `[a, a + 12]` on a subject's grid: the `After` value at `a`, the `Before` value
/// at `a + 12` (or the `After` one when `after_edge`), every grid point between.
fn window(grid: &[(f64, f64, f64)], a: f64, after_edge: bool) -> Vec<(f64, f64)> {
    grid.iter()
        .filter(|g| g.0 >= a && g.0 <= a + 12.0)
        .map(|&(t, before, after)| (t, if t == a + 12.0 && !after_edge { before } else { after }))
        .collect()
}

fn trapezoid(pts: &[(f64, f64)]) -> f64 {
    pts.windows(2).map(|w| (w[1].0 - w[0].0) * (w[0].1 + w[1].1) * 0.5).sum()
}

#[test]
fn dense_grid_with_initial_amounts_matches_nonmem_across_a_reset() {
    let parsed = parse_full_model_file(Path::new("nonmem_anchor/derived_dense_init_fit.ferx"))
        .expect("anchor model parses");
    let pop = read_nonmem_csv(Path::new("nonmem_anchor/derived_dense_init_ferx.csv"), None, None)
        .expect("anchor data reads");
    let res =
        ferx_core::fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options)
            .expect("maxiter = 0 fit runs");
    assert!(
        !res.warnings.iter().any(|w| w.contains("W_DERIVED_DENSE_UNSUPPORTED")),
        "{:?}",
        res.warnings
    );
    let ipred = nonmem_grid(3);
    let pred = nonmem_grid(7);
    assert_eq!(ipred.len(), res.subjects.len());

    let mut eta_gap = 0.0_f64;
    // Per readout pair (`AUC`/`CMIN` on IPRED, `PAUC`/`PMIN` on PRED): worst AUC gap, worst
    // min gap, and the least the wrong side moves the [24, 36) AUC.
    let mut gaps = [[0.0_f64, 0.0, 1.0]; 2];
    for (i, sr) in res.subjects.iter().enumerate() {
        for (e, n) in sr.eta.iter().zip(&ipred[i].1) {
            let gap = (e - n).abs();
            assert!(gap.is_finite(), "η {e} vs {n}");
            eta_gap = eta_gap.max(gap);
        }
        let col = |name: &str| &sr.extra_columns.iter().find(|(n, _)| n == name).unwrap().1;
        let obs_times = &pop.subjects.iter().find(|s| s.id == sr.id).unwrap().obs_times;
        for (g, (grid, auc_name, min_name)) in
            gaps.iter_mut().zip([(&ipred[i].0, "AUC", "CMIN"), (&pred[i].0, "PAUC", "PMIN")])
        {
            assert_eq!(grid.len(), 121);
            // The reset is live in NONMEM's grid: the two sides at 36 differ.
            let at36 = grid.iter().find(|g| g.0 == 36.0).unwrap();
            assert!((at36.1 - at36.2).abs() > 0.1, "{auc_name} sides at the reset: {at36:?}");
            for ((&t, &auc), &cmin) in obs_times.iter().zip(col(auc_name)).zip(col(min_name)) {
                let a = (t / 12.0).floor() * 12.0;
                let pts = window(grid, a, false);
                assert_eq!(pts.len(), 25);
                let want = trapezoid(&pts);
                let gap = ((auc - want) / want).abs();
                assert!(gap.is_finite(), "{auc_name} at {t}: {auc} vs {want}");
                g[0] = g[0].max(gap);
                let vals: Vec<f64> = pts.iter().map(|p| p.1).collect();
                assert!(vals.iter().all(|v| v.is_finite()));
                let want_min = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let gap = ((cmin - want_min) / want_min).abs();
                assert!(gap.is_finite(), "{min_name} at {t}: {cmin} vs {want_min}");
                g[1] = g[1].max(gap);
                if a == 24.0 {
                    // The same window read with the fresh `A_0` at its right edge.
                    let wrong = trapezoid(&window(grid, a, true));
                    let moved = ((wrong - want) / want).abs();
                    assert!(moved.is_finite(), "{auc_name}[24, 36) after the reset: {wrong}");
                    g[2] = g[2].min(moved);
                }
            }
        }
    }
    let [[auc_gap, min_gap, side], [pauc_gap, pmin_gap, pside]] = gaps;
    eprintln!(
        "ferx vs NONMEM: η {eta_gap:e}; IPRED window AUC {auc_gap:e}, CMIN {min_gap:e}, wrong \
         side moves AUC[24,36) by ≥ {side:e}; PRED window AUC {pauc_gap:e}, min {pmin_gap:e}, \
         wrong side ≥ {pside:e}"
    );
    // Measured on Linux aarch64 (`tools/linux-test.sh`) and macOS arm64 alike: η 1.6e-8, AUC
    // 3.4e-9, CMIN 3.5e-9 (the two EBE searches' own convergence); the wrong side moves the [24, 36) AUC by ≥ 3.3e-3. Bounds about 10× the gaps.
    assert!(eta_gap < 2e-7, "POSTHOC η gap {eta_gap:e}");
    assert!(auc_gap < 4e-8, "window AUC gap {auc_gap:e}");
    assert!(min_gap < 4e-8, "CMIN gap {min_gap:e}");
    assert!(side > 100.0 * auc_gap, "anchor blind to the side: {side:e} vs {auc_gap:e}");
    // PRED, η-free: measured AUC 2.5e-14, min 2.2e-13, against the table's `1PE20.12` rounding
    // (half a unit in the 13th digit, 5e-13); bound 1e-12. The wrong side moves PAUC by 1.9e-3.
    assert!(pauc_gap < 1e-12, "PRED window AUC gap {pauc_gap:e}");
    assert!(pmin_gap < 1e-12, "PRED min gap {pmin_gap:e}");
    assert!(pside > 100.0 * pauc_gap, "PRED anchor blind to the side: {pside:e}");
    // NONMEM's objective of the same evaluation (`results/derived_dense_init.ext`).
    assert!((res.ofv - 137.717_392_606_486_27).abs() < 1e-5, "OFV {}", res.ofv);
}
