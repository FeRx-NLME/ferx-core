//! NONMEM anchor for #3593: a time-to-event record listed between a co-timed `EVID=3`
//! reset and a dose reads the reset state.
//!
//! The reader's #614 pass moved an observation listed before every co-timed dose one ULP
//! below the tie, and the reset with it (#2728). A non-Gaussian record was moved one ULP
//! below inside the #2568 pass, without the reset, so the record ran before the reset and
//! its hazard read the drug from before it. At a reset tie the record and the reset now
//! run `RESET_TIE_GAP` below the tie (a #2568 group). One ULP below, with the reset, is
//! not enough: the dense hazard pass and the dual walk read a hazard on the reset's time
//! from the state after the dose one ULP later.
//!
//! `nonmem_anchor/reset_record_tie.ctl` (`ADVAN13 TOL=9`, every parameter `FIX`,
//! `METHOD=1 LAPLACE INTER MAXEVAL=0 POSTHOC`): one-compartment IV bolus, an exact event
//! at `TIME 6`, on drug left from a dose at 0, with hazard `H0·exp(β·C)`. Within each pair
//! the history before the reset is the same and the event follows the reset, so the
//! cumulative hazards are equal and only `h(6)` can differ:
//!
//! * ID 1: `EVID=3`, event, dose 100 (the case). ID 2: `EVID=3`, event (the control).
//! * ID 3: `EVID=4` AMT 50, event, dose 100: `h(6)` reads `50/V`, so ID 3 − ID 1 is
//!   `−2·β·5 = −1` in −2LL. This pair straddles the reset on NONMEM's own numbers.
//! * ID 4: ID 1's tie in a second period that restarts `TIME`. ID 5: its control.
//!
//! A likelihood (`F_FLAG=1`) carries other additive constants in NONMEM than in ferx, so
//! the compared object is the difference of the subjects' objective terms within each
//! pair, which cancels them. NONMEM: 0, −1 and 0. ferx: 0.0 off on all three (macOS
//! arm64). On the merge-base `d66a146d8` ferx gave +0.2154191393, −1.2154191393 and
//! +0.1898393057 (the event read before the reset); with record and reset one ULP below
//! the tie, −2, +1 and −2 (the event read the dose).
//!
//! Tier 2: one `fit()` at `maxiter = 0`.

#![cfg(feature = "survival")]

use ferx_core::api::read_population_for;
use ferx_core::fit;
use ferx_core::parser::model_parser::parse_full_model;

const NAME: &str = "reset_record_tie";

/// `OBJ` per subject from NONMEM's `.phi`, in subject order.
fn nonmem_obj() -> Vec<f64> {
    let path = format!("nonmem_anchor/results/{NAME}.phi");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.lines()
        .skip(2)
        .map(|l| l.split_whitespace().last().unwrap().parse::<f64>().unwrap())
        .collect()
}

#[test]
fn tte_record_between_a_co_timed_reset_and_a_dose_reads_the_reset() {
    let src = std::fs::read_to_string(format!("nonmem_anchor/{NAME}_fit.ferx")).unwrap();
    let parsed = parse_full_model(&src).expect("model");
    let data = format!("nonmem_anchor/{NAME}.csv");
    let (pop, _) = read_population_for(&parsed.model, &None, &data, None, None, None, &[])
        .expect("population");
    let r =
        fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options).expect("fit");
    let ferx: Vec<f64> = r.subjects.iter().map(|s| s.ofv_contribution).collect();
    let nm = nonmem_obj();
    assert_eq!(ferx.len(), 5, "subjects");
    assert_eq!(nm.len(), 5, "NONMEM subjects");
    // The reset-dose pair straddles the reset on NONMEM's own numbers.
    assert!((nm[2] - nm[0]).abs() > 0.5, "NONMEM ID 3 − ID 1: {}", nm[2] - nm[0]);
    let mut worst = 0.0_f64;
    for (case, control) in [(0, 1), (2, 0), (3, 4)] {
        let (got, want) = (ferx[case] - ferx[control], nm[case] - nm[control]);
        let err = (got - want).abs();
        assert!(err.is_finite(), "ID {}: ferx Δ {got}, NONMEM Δ {want}", case + 1);
        worst = worst.max(err);
        println!(
            "ID {} − ID {}: ferx {got:.10}, NONMEM {want:.10}, |error| {err:.3e}",
            case + 1,
            control + 1
        );
    }
    println!("worst |error| {worst:.3e}");
    // Measured 0.0. The bound leaves room for the 1e-10 move's own cost, which
    // `tte_dose_tie` measured at 1.3e-10; the defects above are 0.19 and larger.
    assert!(worst < 1e-9, "worst {worst}");
}
