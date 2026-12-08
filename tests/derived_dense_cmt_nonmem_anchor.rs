//! NONMEM anchor for the dense `[derived]` grid on two observed compartments (#3443): each
//! column naming `cmt = N` reads compartment N's `IPRED` between records.
//!
//! NONMEM 7.6.0 (`nonmem:7.6.0-anchor` image), `nonmem_anchor/derived_dense_cmt.ctl`,
//! `ADVAN13 TOL=12`, depot → parent (CMT 2) → metabolite (CMT 3), FOCE-I `MAXEVAL=0 POSTHOC` at
//! fixed parameters, on six q12h oral subjects whose samples alternate between the parent and
//! the metabolite and whose `WT` (on the parent's clearance) goes 70 → 100 at the t = 30
//! sample. Its dataset adds, for each of CMT 2 and CMT 3, an `EVID=2` row every 0.5 h carrying
//! the next record's `WT` (NOCB): such a row changes nothing NONMEM propagates, so its `IPRED`
//! (`A(2)/V`, or `A(3)/VM` when `CMT = 3`) is the model's readout of that compartment between
//! records — the quantity ferx's `cmt = N` grid readouts compute without any row. ferx reads the
//! records only (`derived_dense_cmt_ferx.csv`). Regenerate: from `nonmem_anchor/`,
//! `python3 derived_dense_cmt_gen.py`, then run the control stream (numbers in
//! `results/derived_dense_cmt.{tab,ext,phi,nm.json}`).
//!
//! One evaluation, so Tier 2 (not gated). Compared per compartment: ferx's
//! `integral(IPRED, window=12, step=0.5, cmt=N)` with the trapezoid of NONMEM's CMT-N grid
//! `IPRED` on the same 0.5 h points, and `max(IPRED, step=0.5, cmt=N)` with the maximum of
//! NONMEM's CMT-N grid rows up to the last sample (every sample time is on the 0.5 h grid, so
//! the points ferx joins in are among them). Reading the other compartment instead moves every
//! value by far more than the bounds below (asserted).

use ferx_core::io::datareader::read_nonmem_csv;
use ferx_core::parser::model_parser::parse_full_model_file;
use std::path::Path;

/// NONMEM's `.tab`: per subject, `(TIME, EVID, CMT, IPRED)` rows and the POSTHOC η.
type NmSubject = (Vec<(f64, f64, f64, f64)>, [f64; 3]);

fn nonmem_table() -> Vec<NmSubject> {
    let text = std::fs::read_to_string("nonmem_anchor/results/derived_dense_cmt.tab").unwrap();
    let mut subjects: Vec<NmSubject> = Vec::new();
    for line in text.lines().skip(2) {
        let v: Vec<f64> = line.split(',').map(|x| x.trim().parse().unwrap()).collect();
        let id = v[0] as usize;
        if subjects.len() < id {
            subjects.push((Vec::new(), [v[5], v[6], v[7]]));
        }
        subjects[id - 1].0.push((v[1], v[2], v[3], v[4]));
    }
    subjects
}

#[test]
fn dense_grid_on_each_named_compartment_matches_nonmem() {
    let parsed = parse_full_model_file(Path::new("nonmem_anchor/derived_dense_cmt_fit.ferx"))
        .expect("anchor model parses");
    let pop = read_nonmem_csv(Path::new("nonmem_anchor/derived_dense_cmt_ferx.csv"), None, None)
        .expect("anchor data reads");
    let res =
        ferx_core::fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options)
            .expect("maxiter = 0 fit runs");
    assert!(
        !res.warnings.iter().any(|w| w.contains("W_DERIVED_DENSE_UNSUPPORTED")),
        "{:?}",
        res.warnings
    );
    let nm = nonmem_table();
    assert_eq!(nm.len(), res.subjects.len());

    let (mut eta_gap, mut auc_gap, mut cmax_gap) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut other_gap = f64::INFINITY;
    for (sr, (rows, nm_eta)) in res.subjects.iter().zip(&nm) {
        for (e, n) in sr.eta.iter().zip(nm_eta) {
            let gap = (e - n).abs();
            assert!(gap.is_finite(), "η {e} vs {n}");
            eta_gap = eta_gap.max(gap);
        }
        let col = |name: &str| &sr.extra_columns.iter().find(|(n, _)| n == name).unwrap().1;
        let subj = pop.subjects.iter().find(|s| s.id == sr.id).unwrap();
        assert!(subj.obs_cmts.contains(&2) && subj.obs_cmts.contains(&3));
        assert!(subj.obs_times.iter().all(|t| t.is_finite()));
        let last = subj.obs_times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // NONMEM's grid rows of `cmt` (EVID=2; at a dose time the row sorts after the dose).
        let grid = |cmt: f64| -> Vec<(f64, f64)> {
            rows.iter().filter(|r| r.1 == 2.0 && r.2 == cmt).map(|r| (r.0, r.3)).collect()
        };
        let window_auc = |g: &[(f64, f64)], a: f64| -> f64 {
            let pts: Vec<&(f64, f64)> =
                g.iter().filter(|(x, _)| *x >= a - 1e-9 && *x <= a + 12.0 + 1e-9).collect();
            assert_eq!(pts.len(), 25);
            pts.windows(2).map(|w| (w[1].0 - w[0].0) * (w[0].1 + w[1].1) * 0.5).sum()
        };
        let peak = |g: &[(f64, f64)]| -> f64 {
            assert!(g.iter().all(|p| p.1.is_finite()));
            let upto = g.iter().filter(|p| p.0 <= last).map(|p| p.1);
            upto.fold(f64::NEG_INFINITY, f64::max) // nan-ok: every value asserted finite above
        };
        for (cmt, other, auc_col, cmax_col) in
            [(2.0, 3.0, "AUC_P", "CMAX_P"), (3.0, 2.0, "AUC_M", "CMAX_M")]
        {
            let (g, g_other) = (grid(cmt), grid(other));
            assert_eq!(g.len(), 121);
            for (&t, &got) in subj.obs_times.iter().zip(col(auc_col)) {
                let a = (t / 12.0).floor() * 12.0;
                let want = window_auc(&g, a);
                let gap = ((got - want) / want).abs();
                assert!(gap.is_finite(), "{auc_col} at {t}: {got} vs {want}");
                auc_gap = auc_gap.max(gap);
                let off = ((got - window_auc(&g_other, a)) / want).abs();
                assert!(off.is_finite(), "{auc_col} at {t}: the other compartment");
                other_gap = other_gap.min(off);
            }
            let (got, want) = (col(cmax_col)[0], peak(&g));
            let gap = ((got - want) / want).abs();
            assert!(gap.is_finite(), "{cmax_col} {got} vs {want}");
            cmax_gap = cmax_gap.max(gap);
            let off = ((got - peak(&g_other)) / want).abs();
            assert!(off.is_finite(), "{cmax_col}: the other compartment");
            other_gap = other_gap.min(off);
        }
    }
    eprintln!(
        "ferx vs NONMEM: η {eta_gap:e}, window AUC {auc_gap:e}, CMAX {cmax_gap:e}; \
         the other compartment {other_gap:e}"
    );
    // Measured on macOS arm64: η 2.9e-8, AUC 3.1e-8, CMAX 2.0e-8 — the two EBE searches' own
    // convergence; the readouts add nothing beyond it. Bounds at about 10× the realised gaps.
    // The other compartment's grid is 8.2e-2 away at the closest, so a readout of the wrong
    // compartment cannot pass.
    assert!(eta_gap < 4e-7, "POSTHOC η gap {eta_gap:e}");
    assert!(auc_gap < 3e-7, "window AUC gap {auc_gap:e}");
    assert!(cmax_gap < 2e-7, "CMAX gap {cmax_gap:e}");
    assert!(other_gap > 1e-2, "the compartments must differ: {other_gap:e}");
    // NONMEM's objective of the same evaluation (`results/derived_dense_cmt.ext`).
    assert!((res.ofv - 80.766_158_273_409_715).abs() < 1e-5, "OFV {}", res.ofv);
}
