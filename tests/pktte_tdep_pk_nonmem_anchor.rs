//! NONMEM anchor for a joint PK-TTE model whose ODE-accumulated hazard integrates a
//! **`TIME`-dependent disposition** (#1920): `CL = TVCL·(1 + KT·TIME)` read by the `[odes]`
//! RHS the hazard depends on.
//!
//! Reference: `nonmem_anchor/pktte_tdep_pk.ctl`, NONMEM 7.5.1 `ADVAN13 TOL=10`, `$OMEGA 0 FIX`,
//! `MAXEVAL=0 POSTHOC`, on `nonmem_anchor/pktte_tdep_pk.csv`. `#OBJV = 37.326`. Outputs in
//! `nonmem_anchor/results/`. NONMEM runs `$PK` at every record and advances to it under that
//! record's values, the TTE row and an `EVID=2` row included; until #1920 ferx's hazard pass
//! held `CL` at `TIME = 0` (and #1853 refused the model). Subject 1 is the closed form of
//! `tests/survival_time_dependent_pk.rs` (NONMEM `H(20)` = 0.577304587502, closed form
//! 0.577304587464); 2 has a second dose on residual drug, 3 an `EVID=2` record, 4 no
//! Gaussian observation.
//!
//! Compared: `A(2)` (`H`) and `HAZ` (`h`) at every record, and per-subject `OBJ` from the
//! `.phi` against `2 × individual_nll` (the constant measured zero on `pktte_tdep.ctl`).

#![cfg(feature = "survival")]

use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::predict_survival;
use ferx_core::stats::likelihood::individual_nll;

const MODEL: &str = "nonmem_anchor/pktte_tdep_pk_fit.ferx";
const DATA: &str = "nonmem_anchor/pktte_tdep_pk.csv";
const TAB: &str = "nonmem_anchor/results/pktte_tdep_pk.tab";
const PHI: &str = "nonmem_anchor/results/pktte_tdep_pk.phi";

/// `(id, time, H, h)` at every record after the dose (where `H > 0`).
fn nonmem_rows() -> Vec<(i64, f64, f64, f64)> {
    std::fs::read_to_string(TAB)
        .expect("NONMEM table")
        .lines()
        .skip(2)
        .filter_map(|l| {
            let f: Vec<f64> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            // ID TIME CMT DV EVID IPRED CHZ HAZ MDV
            (f.len() >= 9 && f[1] > 0.0).then(|| (f[0] as i64, f[1], f[6], f[7]))
        })
        .collect()
}

fn nonmem_obj() -> Vec<f64> {
    std::fs::read_to_string(PHI)
        .expect("NONMEM .phi")
        .lines()
        .skip(2)
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().nth(4).expect("OBJ column").parse().expect("numeric"))
        .collect()
}

#[test]
fn the_hazard_pass_matches_nonmem_under_a_time_dependent_disposition() {
    let src = std::fs::read_to_string(MODEL).expect("anchor model file");
    let m = parse_model_string(&src).expect("anchor model must parse");
    let (pop, _) = read_population_for(&m, &None, DATA, None, None, None, &[])
        .expect("endpoint-routed load must succeed");

    let rows = nonmem_rows();
    assert_eq!(rows.len(), 12, "12 post-dose records in the reference table");
    let mut grid: Vec<f64> = rows.iter().map(|r| r.1).collect();
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    let sv = predict_survival(&m, &pop, &m.default_params, &grid).expect("predict_survival");
    let (mut worst_h, mut worst_haz) = (0.0f64, 0.0f64);
    for (id, t, chz, haz) in &rows {
        let r = sv
            .iter()
            .find(|r| r.id == id.to_string() && r.time == *t)
            .expect("every record time is on the grid");
        assert!(r.cum_hazard.is_finite() && r.hazard.is_finite(), "subject {id} at {t}");
        worst_h = worst_h.max(((r.cum_hazard - chz) / chz).abs()); // nan-ok: ferx asserted finite above; NONMEM's values parsed as numbers
        worst_haz = worst_haz.max(((r.hazard - haz) / haz).abs()); // nan-ok: as above
    }

    let objs = nonmem_obj();
    assert_eq!(objs.len(), pop.subjects.len());
    let mut worst_obj = 0.0f64;
    for (s, nm) in pop.subjects.iter().zip(&objs) {
        let p = &m.default_params;
        let ofv = 2.0 * individual_nll(&m, s, &p.theta, &[], &p.omega, &p.sigma.values);
        assert!(ofv.is_finite() && ofv.abs() < 1e6, "subject {}: {ofv}", s.id);
        worst_obj = worst_obj.max((ofv - nm).abs()); // nan-ok: `ofv` asserted finite above; `nm` parsed from the .phi
    }
    eprintln!("H {worst_h:.3e}, h {worst_haz:.3e}, per-subject OBJ {worst_obj:.3e}");
    // Measured on macOS arm64 at the model's reltol 1e-10 against NONMEM's TOL=10: H 1.4e-10,
    // h 4.2e-11 relative, per-subject OBJ 2.0e-9 absolute. The bounds sit ~10x above; the
    // frozen pass missed H(20) of subject 1 by 10 %.
    assert!(worst_h < 2e-9, "H vs NONMEM A(2): worst relative error {worst_h:.3e}");
    assert!(worst_haz < 2e-9, "h vs NONMEM HAZ: worst relative error {worst_haz:.3e}");
    assert!(worst_obj < 2e-8, "per-subject OBJ: worst absolute error {worst_obj:.3e}");
}
