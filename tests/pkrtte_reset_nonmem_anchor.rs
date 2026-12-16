//! NONMEM anchor for clock-reset RTTE with a drug-driven ODE-accumulated hazard on the gap
//! clock `TSLE` (#3507).
//!
//! Reference: `nonmem_anchor/pkrtte_reset.ctl`, NONMEM 7.5.1 `ADVAN13 TOL=9`, `$OMEGA 0 FIX`,
//! `LAPLACE LIKELIHOOD MAXEVAL=0 POSTHOC`, on `nonmem_anchor/pkrtte_fwd.csv` (#3152's data: 8
//! subjects, three oral doses each, 0 to 5 events, censored at 36), `#OBJV = 170.034`. The
//! hazard `H0 · (T − TL) · exp(β·c/V)` reads `TL`, the previous event's time, carried in
//! `$PK`. Outputs in `nonmem_anchor/results/`.
//!
//! The per-subject `OBJ` from the `.phi` is `2 × individual_nll` with no constant, as on
//! `pkrtte_fwd`. Two twins move the subjects far past the bound: the hazard on `TIME` (the
//! gap clock never restarting; every subject with an event) and `BETA = 0` (no PK link).

#![cfg(feature = "survival")]

use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::stats::likelihood::individual_nll;

const PHI: &str = "nonmem_anchor/results/pkrtte_reset.phi";

/// `2 × individual_nll` per subject of the anchor model, with `edit` applied to its source.
fn ferx_obj(edit: impl Fn(String) -> String) -> Vec<f64> {
    let src = edit(std::fs::read_to_string("nonmem_anchor/pkrtte_reset_fit.ferx").unwrap());
    let m = parse_model_string(&src).expect("anchor model parses");
    let (pop, _) =
        read_population_for(&m, &None, "nonmem_anchor/pkrtte_fwd.csv", None, None, None, &[])
            .expect("anchor data loads");
    let p = &m.default_params;
    pop.subjects
        .iter()
        .map(|s| 2.0 * individual_nll(&m, s, &p.theta, &[], &p.omega, &p.sigma.values))
        .collect()
}

#[test]
fn per_subject_objective_matches_nonmem() {
    let nonmem: Vec<f64> = std::fs::read_to_string(PHI)
        .expect("NONMEM .phi")
        .lines()
        .skip(2)
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().last().expect("OBJ column").parse().expect("numeric"))
        .collect();
    let live = ferx_obj(|s| s);
    let on_time = ferx_obj(|s| s.replace("H0 * TSLE", "H0 * TIME"));
    let flat = ferx_obj(|s| s.replace("TVBETA(0.2, FIX)", "TVBETA(0.0, FIX)"));
    assert_eq!(live.len(), nonmem.len(), "one OBJ per subject");
    let (mut worst, mut gap) = (0.0f64, f64::INFINITY);
    for (i, o) in nonmem.iter().enumerate() {
        let (f, t, z) = (live[i], on_time[i], flat[i]);
        // `f64::max` / `min` drop a NaN, so check finiteness first.
        assert!(
            f.is_finite() && t.is_finite() && z.is_finite() && o.is_finite(),
            "not finite: {f}, {t}, {z}, {o}"
        );
        worst = worst.max((f - o).abs());
        gap = gap.min((z - o).abs());
        // Subject 6 has no event, so its clock never restarts: before the first record `TSLE`
        // is `TIME` (anchor 0, the first sojourn on absolute time).
        if i == 5 {
            assert_eq!(t.to_bits(), f.to_bits(), "subject 6: TSLE = TIME");
        } else {
            gap = gap.min((t - o).abs()); // nan-ok: t and o asserted finite at the loop top
        }
    }
    eprintln!("per-subject |2·NLL − OBJ| worst {worst:.3e}; nearest twin {gap:.3e}");
    assert!(worst < BOUND, "worst {worst:.3e}");
    assert!(gap > 1e3 * BOUND, "the gap clock and the PK link are live: {gap:.3e}");
}

// Measured (macOS arm64): worst 1.43e-8, at the model file's ODE tolerances; the nearest twin
// subject is 1.28 away. About 14×.
const BOUND: f64 = 2e-7;
