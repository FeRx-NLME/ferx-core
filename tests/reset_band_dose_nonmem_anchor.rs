//! NONMEM anchor for #3601 (#3595 follow-up): a read on an `EVID=3` reset whose band also
//! holds a dose 1e-13 later sees the reset, and a read after the dose sees the dose.
//!
//! The static dual walk (`integrate_g`, the objective) matched resets and doses by the
//! `EVENT_MATCH_TOL` band alone, so a dose later in the band fired at the reset's break and
//! the event at the reset read it (#3595's B). Here the geometry is written in the data, with
//! no reader forcing: the reset and the event at `TIME 6`, the dose at `6.0000000000001`.
//! NONMEM keeps the two times apart (its table prints `6.0000000000001004`).
//!
//! `nonmem_anchor/reset_band_dose.ctl` (`ADVAN13 TOL=9`, every parameter `FIX`,
//! `METHOD=1 LAPLACE INTER MAXEVAL=0 POSTHOC`): one-compartment IV bolus, dose 100 at 0,
//! hazard `H0·exp(β·C)`.
//!
//! * ID 1: reset, event at 6, dose at 6 + 1e-13 (the case). ID 2: no dose (the control).
//!   The history is the same and the event reads the reset, `h = H0`, so the pair differs
//!   by 0. With #3599's successor bound reverted (B), ferx read the dose, `h = H0·e`: −2.
//! * ID 3: reset, dose at 6 + 1e-13, event at 7. ID 4: no dose (the control). The dose
//!   raises `h` on `(6, 7]`, so this pair straddles the dose on NONMEM's own numbers.
//!
//! On the merge-base `a7e73f863^1` ferx gave −2 and −9.8e-15: the dose fired at the reset's
//! break (B) and the reset fired again at the dose's own break and wiped it (C), so ID 3 lost
//! the dose. B alone reddens the first pair only; C alone reddens neither (one dose: the reset
//! re-fires before it on its break; C needs two doses, G5 in `reset_band_tests.rs`).
//!
//! ID 3 and 4 get `TENTRY = 6` on the ferx side (#3801, see the test). ID 1 and 2 carry the same
//! `H(6)` on both sides of the pair, which cancels.
//!
//! A likelihood (`F_FLAG=1`) carries other additive constants in NONMEM than in ferx, so
//! the compared object is the difference of the subjects' objective terms within each
//! pair, which cancels them. NONMEM: 0 and −1.6380778651. A third computation outside both
//! engines (`nonmem_anchor/reset_band_dose_exact.py`, mpmath at 40 digits: η̂ by
//! root-finding, the Laplace second derivative by `mpmath.diff`, the hazard integral by
//! quadrature) gives −1.6380787176836889 for ID 3 − ID 4. ferx matches it to 2.9e-13; NONMEM
//! is 8.5e-7 off, which we attribute to its numerical Laplace Hessian (NM-TRAN supplies
//! `NUMERICAL SLOW` with `LAPLACE INTER`, WARNING 66). ID 1 − ID 2 has the same records on
//! both sides, so the error cancels and NONMEM's 0 is exact.
//!
//! Tier 2: one `fit()` at `maxiter = 0`.

#![cfg(feature = "survival")]

mod common;

use ferx_core::api::read_population_for;
use ferx_core::fit;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::ObsRecord;

const NAME: &str = "reset_band_dose";

/// ID 3 − ID 4 in −2LL, computed outside both engines (see the module docs).
const ID3_MINUS_ID4_EXACT: f64 = -1.638_078_717_683_688_9;

#[test]
fn a_read_on_a_reset_ignores_a_dose_later_in_its_band() {
    let src = std::fs::read_to_string(format!("nonmem_anchor/{NAME}_fit.ferx")).unwrap();
    let parsed = parse_full_model(&src).expect("model");
    let data = format!("nonmem_anchor/{NAME}.csv");
    let (mut pop, _) = read_population_for(&parsed.model, &None, &data, None, None, None, &[])
        .expect("population");
    // NONMEM's hazard is a compartment, which the reset at 6 empties; ferx carries `H` through a
    // reset (#3801). A record entering at 6 is the same likelihood on both: `H` from 6 on.
    for s in &mut pop.subjects[2..] {
        for r in &mut s.obs_records {
            if let ObsRecord::Event { entry_time, .. } = r {
                *entry_time = 6.0;
            }
        }
    }
    // The reader leaves the data-written geometry alone: the dose stays 1e-13 after the reset.
    let s1 = &pop.subjects[0];
    assert_eq!(s1.reset_times, vec![6.0], "ID 1 reset");
    let gap = s1.doses.last().unwrap().time - 6.0;
    assert!(gap > 0.0 && gap < 1e-12, "ID 1 dose gap {gap}");
    // And the event stays on the reset: moved to `6⁻` it would be G1, a different defect (A).
    let event: Vec<f64> = s1
        .obs_records
        .iter()
        .filter_map(|r| if let ObsRecord::Event { time, .. } = r { Some(*time) } else { None })
        .collect();
    assert_eq!(event, vec![6.0], "ID 1 event");
    let r =
        fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options).expect("fit");
    let ferx: Vec<f64> = r.subjects.iter().map(|s| s.ofv_contribution).collect();
    let nm: Vec<f64> =
        common::nonmem_rows(&format!("{NAME}.phi")).iter().map(|r| r["OBJ"]).collect();
    assert_eq!(ferx.len(), 4, "subjects");
    assert_eq!(nm.len(), 4, "NONMEM subjects");
    // The dose pair straddles the dose on NONMEM's own numbers, and NONMEM agrees with the
    // exact value: measured 8.53e-7 (its numerical Hessian, see above), bound 2e-6.
    let nm_34 = nm[2] - nm[3];
    assert!(nm_34.abs() > 0.5, "NONMEM ID 3 − ID 4: {nm_34}");
    assert!((nm_34 - ID3_MINUS_ID4_EXACT).abs() < 2e-6, "NONMEM ID 3 − ID 4 {nm_34} vs exact");
    let d = |v: &[f64], a: usize, b: usize| v[a] - v[b];
    let rows = [
        // (pair, ferx Δ, reference Δ, bound). ID 1 − ID 2: NONMEM, exact by cancellation;
        // measured 0.0. ID 3 − ID 4 against the exact value: measured 2.9e-13 (bound 1e-9).
        ("ID 1 − ID 2 vs NONMEM", d(&ferx, 0, 1), d(&nm, 0, 1), 1e-9),
        ("ID 3 − ID 4 vs exact", d(&ferx, 2, 3), ID3_MINUS_ID4_EXACT, 1e-9),
    ];
    let mut bad = Vec::new();
    for (name, got, want, tol) in rows {
        let err = (got - want).abs();
        assert!(err.is_finite(), "{name}: ferx {got}, reference {want}");
        println!("{name}: ferx {got:.13}, reference {want:.13}, |error| {err:.3e}");
        if err > tol {
            bad.push(format!("{name}: ferx {got}, reference {want}, |error| {err:.3e} > {tol:e}"));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
