//! NONMEM anchor for #3095: an endpoint row ahead of every other record of a subject starts
//! the integration clock, when the subject has another record.
//!
//! NONMEM has no endpoint kinds: a count row is a record like any other, and `A_0` is laid
//! down at the subject's first record. ferx used to keep a leading endpoint row out of the
//! record list by file position, so a subject with a count row at `TIME 0` and a dose at
//! `TIME 2` integrated from 2. Since #3095 only a subject of endpoint rows alone keeps none.
//!
//! Fixture (`nonmem_anchor/endpoint_lead_clock.{ferx,csv,ctl}`): `resp` starts at 20, off its
//! equilibrium `KIN/KOUT = 10`, so every prediction reads the clock's start. NONMEM reads
//! `endpoint_lead_clock_nm.csv`, the same rows with each count row as `EVID=2`.
//!
//! * ID 1: count row at 0, dose at 2 (the issue's case). NONMEM `IPRED(4)` 4.33997.
//! * ID 2: count row at 1: the clock starts at the row, not at 0 (4.49666).
//! * ID 3: control, an `EVID=2` row at 0 in place of the count row (4.33997).
//! * ID 4: control, the count row after the dose: the clock starts at the dose (4.66981).
//! * ID 5: two leading count rows (4.33997).
//!
//! Before the fix IDs 1, 2 and 5 read ID 4's 4.66981 at `TIME 4`, 7.6 % high.
//!
//! Tier 2: one `predict()`.

#![cfg(feature = "survival")]

use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// `(ID, TIME, IPRED)` of every observation (EVID = 0) row of the NONMEM table.
fn nonmem_ipred() -> Vec<(String, f64, f64)> {
    let path = root().join("nonmem_anchor/results/endpoint_lead_clock.tab");
    let text = std::fs::read_to_string(&path).unwrap();
    let mut lines = text.lines().skip_while(|l| !l.trim_start().starts_with("ID"));
    let header: Vec<&str> = lines.next().expect("header").split_whitespace().collect();
    let col = |c: &str| header.iter().position(|h| *h == c).expect(c);
    let (id, time, evid, ipred) = (col("ID"), col("TIME"), col("EVID"), col("IPRED"));
    lines
        .map(|l| l.split_whitespace().map(|v| v.parse::<f64>().unwrap()).collect::<Vec<f64>>())
        .filter(|r| r[evid] == 0.0)
        .map(|r| (format!("{}", r[id] as i64), r[time], r[ipred]))
        .collect()
}

/// Worst |ferx − NONMEM| `IPRED`, measured 9.1e-10 on macOS arm64 (NONMEM's own IDs 1 and 5,
/// the same trajectory, differ by 4e-10 at `TIME 4`), with ~10× headroom; a clock started at 0
/// and one at 1 differ by 0.157 (IDs 1 and 2).
const IPRED_TOL: f64 = 1e-8;

#[test]
fn a_leading_count_row_starts_the_clock_as_in_nonmem() {
    let run = ferx_core::prepare_run(
        root().join("nonmem_anchor/endpoint_lead_clock.ferx").to_str().unwrap(),
        Some(root().join("nonmem_anchor/endpoint_lead_clock.csv").to_str().unwrap()),
    )
    .unwrap_or_else(|e| panic!("fixture loads: {e}"));
    let rows = ferx_core::predict(&run.parsed.model, &run.population, &run.init_params).unwrap();
    let nm = nonmem_ipred();
    assert_eq!(nm.len(), 10, "five subjects, two observations each");
    let mut worst = 0.0_f64;
    for (id, time, want) in &nm {
        let got = rows
            .iter()
            .find(|r| &r.id == id && r.time == *time)
            .unwrap_or_else(|| panic!("no ferx prediction for ID {id} at {time}"))
            .pred;
        assert!(got.is_finite(), "ID {id} at {time}: {got}");
        let err = (got - want).abs();
        assert!(err < IPRED_TOL, "ID {id} at {time}: ferx {got}, NONMEM {want}");
        worst = worst.max(err); // nan-ok: `got` asserted finite above
    }
    eprintln!("worst |ΔIPRED| = {worst:e}");
    // Non-degeneracy: the three clock starts give three distinct predictions at TIME 4.
    let at4 = |id: &str| nm.iter().find(|r| r.0 == id && r.1 == 4.0).unwrap().2;
    assert!((at4("1") - at4("2")).abs() > 0.1 && (at4("2") - at4("4")).abs() > 0.1);
}
