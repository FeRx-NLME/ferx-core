//! NONMEM anchor for #2568: a time-to-event record listed before a co-timed dose does
//! not see it.
//!
//! The reader's record-order passes covered Gaussian observations only; a non-Gaussian
//! record at a dose's `TIME` sorted after the dose whatever the file said. A record before
//! every co-timed dose now moves one ULP below the tie, and the part of a tie before a
//! dose listed between two records moves down (`order_dose_after_record_ties`).
//!
//! `nonmem_anchor/tte_dose_tie.ctl` (`ADVAN13 TOL=9`, every parameter `FIX`,
//! `METHOD=1 LAPLACE INTER MAXEVAL=0 POSTHOC`): one-compartment IV bolus, an exact event at
//! `TIME 6` with hazard `H0·exp(β·C)`. Only `h(6)` sees the bolus (the cumulative hazard
//! is continuous across it), so each pair differs by `2·β·dose/V` in −2LL (2, then 1):
//!
//! * ID 1: event, then dose 100 (pre-dose hazard). ID 2: dose, then event (the control).
//! * ID 3: dose 100, event, dose 50 (sees the first). ID 4: both doses, then event.
//!
//! A likelihood (`F_FLAG=1`) carries other additive constants in NONMEM than in ferx, so
//! the compared object is the difference of the subjects' objective terms within each
//! pair, which cancels them. NONMEM: 2.0000000000 and 1.0000000000; ferx 8.9e-16 and
//! 1.3e-10 off (the second is the 1e-10 move's own cost; macOS arm64). On the merge-base
//! `e99c6322` ferx gave 0 for both (every event read post-dose).
//!
//! Tier 2: one `fit()` at `maxiter = 0`.

#![cfg(feature = "survival")]

use ferx_core::api::read_population_for;
use ferx_core::fit;
use ferx_core::parser::model_parser::parse_full_model;

const NAME: &str = "tte_dose_tie";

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
fn tte_record_before_a_co_timed_dose_reads_the_pre_dose_hazard() {
    let src = std::fs::read_to_string(format!("nonmem_anchor/{NAME}_fit.ferx")).unwrap();
    let parsed = parse_full_model(&src).expect("model");
    let data = format!("nonmem_anchor/{NAME}.csv");
    let (pop, _) = read_population_for(&parsed.model, &None, &data, None, None, None, &[])
        .expect("population");
    let r =
        fit(&parsed.model, &pop, &parsed.model.default_params, &parsed.fit_options).expect("fit");
    let ferx: Vec<f64> = r.subjects.iter().map(|s| s.ofv_contribution).collect();
    let nm = nonmem_obj();
    assert_eq!(ferx.len(), 4, "subjects");
    assert_eq!(nm.len(), 4, "NONMEM subjects");
    for (case, control) in [(0, 1), (2, 3)] {
        let (got, want) = (ferx[case] - ferx[control], nm[case] - nm[control]);
        assert!(got.is_finite(), "ID {}: ferx Δ {got}", case + 1);
        let err = (got - want).abs();
        println!(
            "ID {} − ID {}: ferx {got:.10}, NONMEM {want:.10}, |error| {err:.3e}",
            case + 1,
            control + 1
        );
        // The pair straddles the dose on NONMEM's own numbers.
        assert!(want > 0.5, "ID {}/{}: NONMEM Δ {want}", case + 1, control + 1);
        assert!(err < 1e-5, "ID {}/{}: ferx Δ {got} vs NONMEM {want}", case + 1, control + 1);
    }
}
