// SPDX-License-Identifier: LGPL-3.0-or-later
//! Tier-2: Pharmpy 2.4.0 `add_time_after_dose` as the oracle for the data `TAD`
//! that `ruvsearch` cuts its time-varying candidates on (`Subject::time_after_dose`,
//! #3422). The fixture and the regeneration command are in
//! `tests/pharmpy/tad_ties/` (see its README).
//!
//! Every subject has one dose and one observation at the same `TIME`. The reader
//! encodes a sample listed before its dose by moving it one ULP earlier (#614), so
//! this is also the check that the nudge reads as record order and nothing else:
//!
//! * non-`SS` dose, either order: the previous dose (subjects 6, 7), or dose
//!   group `0` at the first dose, which with a run-in record at `100` reads `20`
//!   (subjects 3, 5) and alone `0` (subject 4);
//! * `SS` dose listed first: that dose, `0` (subjects 2, 8, and 10, whose run-in
//!   record at `100` makes "that dose" differ from group `0`, which reads `20`);
//! * `SS` dose listed after the sample: the previous dose, `120` (subject 1), or
//!   group `0` (subject 9).
//!
//! Before #3422 subject 1 read `12 − 1.4e-14`, subject 9 about `12`, subjects 3
//! and 5 `−1.4e-14` and `0`.

use std::collections::HashMap;
use std::path::Path;

const DIR: &str = "tests/pharmpy/tad_ties";

#[test]
fn data_tad_matches_pharmpy_at_a_same_time_dose() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(DIR);
    let pop = ferx_core::read_nonmem_csv(&dir.join("data.csv"), None, None).expect("data.csv");

    // (ID, DV) → Pharmpy's TAD.
    let text = std::fs::read_to_string(dir.join("pharmpy_tad.csv")).expect("pharmpy_tad.csv");
    let want: HashMap<(String, u64), f64> = text
        .lines()
        .skip(1)
        .map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            let dv: f64 = f[2].parse().unwrap();
            ((f[0].to_string(), dv.to_bits()), f[3].parse().unwrap())
        })
        .collect();
    assert_eq!(want.len(), 23, "every observation row of the fixture");

    let mut seen = 0;
    let mut worst = 0.0_f64;
    for s in &pop.subjects {
        for (j, &dv) in s.observations.iter().enumerate() {
            let pharmpy = want[&(s.id.clone(), dv.to_bits())];
            let ferx = s.time_after_dose(j);
            assert!(ferx.is_finite(), "subject {} DV {dv}: {ferx}", s.id);
            // Measured worst: 1.4e-14, the one-ULP nudge of a sample listed before its
            // dose (`120⁻ − 100` against `20`).
            let err = (ferx - pharmpy).abs();
            worst = worst.max(err); // nan-ok: `ferx` asserted finite, `pharmpy` parsed
            assert!(err < 1e-12, "subject {} DV {dv}: ferx {ferx}, Pharmpy {pharmpy}", s.id);
            seen += 1;
        }
    }
    assert_eq!(seen, 23, "every Pharmpy row was compared");
    eprintln!("worst |ferx − Pharmpy| = {worst:e}");
}
