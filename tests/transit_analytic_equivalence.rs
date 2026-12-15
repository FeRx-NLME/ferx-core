//! Equivalence: the analytic `pk one_cpt_transit` closed form (#386) must match a
//! numerical ODE with the same Savic transit forcing into central, at eta = 0,
//! across the dosing modes transit supports — single + multiple bolus, with an
//! optional absorption lag and bioavailability. Steady-state / IOV / time-varying
//! covariate / infusion doses are rejected at validation, exercised by the
//! `*_rejected` tests below.
//!
//! The ODE twin's `transit()` forcing is itself NONMEM-anchored
//! (`tests/transit_nonmem_anchor.rs`), so matching it transitively anchors the
//! analytic exponential-tilting closed form to NONMEM.
//!
//! `predict()` evaluates at eta = 0, so the equivalence tests check the structural
//! closed form; a `fit()`-level check would conflate it with the estimator.

use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::{DoseEvent, EstimationMethod, FitOptions, Population};
use ferx_core::{fit, predict};

mod common;

/// The RK45 solver defaults to `abstol = 1e-6`, `reltol = 1e-4`, so the ODE path
/// reproduces the closed form to about that level; combine an absolute floor so
/// near-zero early-absorption predictions don't blow up a pure relative check.
const ATOL: f64 = 1e-5;
const RTOL: f64 = 1e-4;
/// Multi-dose trajectories accumulate per-step solver error across dose restarts,
/// so they need the looser combined bound (as the sibling ODE-equivalence suite).
const ACCUM_RTOL: f64 = 1e-3;

/// Build the (analytical, ODE) `.ferx` pair for a transit model. A lagtime and/or
/// bioavailability mapping lives in the shared `[individual_parameters]`, so the
/// ODE twin applies them automatically (only the analytic `pk(...)` needs the
/// explicit `lagtime=`/`f=` mapping).
fn build_pair(lag: bool, fbio: bool) -> (String, String) {
    let mut thetas = String::from(
        "  theta TVCL(0.13, 0.001, 10.0)\n  \
         theta TVV(8.0, 0.1, 500.0)\n  \
         theta TVNTR(3.0, 0.0, 20.0)\n  \
         theta TVMTT(1.5, 0.05, 50.0)\n",
    );
    let mut indiv =
        String::from("  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  NTR = TVNTR\n  MTT = TVMTT\n");
    let mut pk_extra = String::new();
    if lag {
        thetas.push_str("  theta TVLAG(0.3, 0.0, 5.0)\n");
        indiv.push_str("  LAGTIME = TVLAG\n");
        pk_extra.push_str(", lagtime=LAGTIME");
    }
    if fbio {
        thetas.push_str("  theta TVF(0.7, 0.01, 1.0)\n");
        indiv.push_str("  F = TVF\n");
        pk_extra.push_str(", f=F");
    }
    let header = format!(
        "[parameters]\n{thetas}  omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01 (sd)\n\n\
         [individual_parameters]\n{indiv}\n"
    );
    let analytical = format!(
        "{header}[structural_model]\n  \
         pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT{pk_extra})\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let ode = format!(
        "{header}[structural_model]\n  ode(obs_cmt=central, states=[central])\n\n\
         [odes]\n  d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V) * central\n\n\
         [scaling]\n  obs_scale = V\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    (analytical, ode)
}

/// One subject; the dose enters compartment 1 (the transit input for both forms).
/// `obs_cmts` is inert here — the analytic path always reads central and the ODE
/// twin reads its `obs_cmt=central` directive, so neither consults the column.
fn population(doses: Vec<DoseEvent>, obs_times: Vec<f64>) -> Population {
    let n = obs_times.len();
    Population {
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
        subjects: vec![common::subject("1", doses, obs_times, vec![0.0; n], vec![2; n])],
    }
}

fn bolus(time: f64, amt: f64) -> DoseEvent {
    DoseEvent::new(time, amt, 1, 0.0, false, 0.0)
}

fn assert_equiv(label: &str, lag: bool, fbio: bool, pop: &Population, rtol: f64) {
    let (an_src, ode_src) = build_pair(lag, fbio);
    let an = parse_full_model(&an_src)
        .unwrap_or_else(|e| panic!("[{label}] analytic transit did not parse: {e}"))
        .model;
    let ode = parse_full_model(&ode_src)
        .unwrap_or_else(|e| panic!("[{label}] ODE transit did not parse: {e}"))
        .model;

    let pa = predict(&an, pop, &an.default_params).unwrap();
    let po = predict(&ode, pop, &ode.default_params).unwrap();
    assert_eq!(pa.len(), po.len(), "[{label}] prediction count mismatch");
    assert!(!pa.is_empty(), "[{label}] produced no predictions");
    for (x, y) in pa.iter().zip(po.iter()) {
        let tol = ATOL + rtol * x.pred.abs();
        assert!(
            (x.pred - y.pred).abs() <= tol,
            "[{label}] t={:.3}: analytic PRED {:.6} vs ODE PRED {:.6} (|diff| {:.2e} > tol {:.2e})",
            x.time,
            x.pred,
            y.pred,
            (x.pred - y.pred).abs(),
            tol
        );
    }
}

#[test]
fn transit_single_dose_matches_ode() {
    let pop = population(vec![bolus(0.0, 100.0)], vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
    assert_equiv("single", false, false, &pop, RTOL);
}

#[test]
fn transit_multidose_matches_ode() {
    let doses = vec![bolus(0.0, 100.0), bolus(12.0, 100.0), bolus(24.0, 100.0)];
    let obs = vec![0.5, 2.0, 6.0, 11.5, 13.0, 18.0, 23.5, 26.0, 36.0, 48.0];
    assert_equiv("multidose", false, false, &population(doses, obs), ACCUM_RTOL);
}

/// A transit model with a mid-profile `TIME` switch on CL. The closed-form shorthand
/// `pk one_cpt_transit(...)` cannot honour it, so it is desugared to the ODE `transit()`
/// twin (#486). Written by hand as that same ODE, the two must predict identically — the
/// desugar produces exactly the twin, and the observation times straddle the switch (t=6)
/// so the `TIME` dependence is actually exercised.
#[test]
fn transit_time_desugar_matches_hand_written_ode() {
    let header = "\
[parameters]
  theta TVCL(0.13, 0.001, 10.0)
  theta TVCL_LATE(0.30, 0.001, 10.0)
  theta TVV(8.0, 0.1, 500.0)
  theta TVNTR(3.0, 0.0, 20.0)
  theta TVMTT(1.5, 0.05, 50.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.01 (sd)

[individual_parameters]
  if (TIME > 6.0) {
    CL = TVCL_LATE * exp(ETA_CL)
  } else {
    CL = TVCL * exp(ETA_CL)
  }
  V = TVV
  NTR = TVNTR
  MTT = TVMTT
";
    let shorthand = format!(
        "{header}\n[structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let hand_ode = format!(
        "{header}\n[structural_model]\n  ode(obs_cmt=central, states=[central])\n\n\
         [odes]\n  d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V) * central\n\n\
         [scaling]\n  obs_scale = V\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let sh = parse_full_model(&shorthand).expect("shorthand transit+TIME parses").model;
    let hd = parse_full_model(&hand_ode).expect("hand ODE parses").model;
    // The shorthand stays a closed-form transit model but carries the ODE equivalent that
    // predict()/the gradient route TIME/TV-cov subjects to.
    assert!(
        sh.ode_spec.is_none() && sh.absorption_ode_equivalent.is_some(),
        "transit + TIME shorthand carries an ODE equivalent (primary stays closed-form)"
    );

    let pop = population(vec![bolus(0.0, 100.0)], vec![0.5, 2.0, 4.0, 5.9, 6.1, 8.0, 12.0, 24.0]);
    let ps = predict(&sh, &pop, &sh.default_params).unwrap();
    let ph = predict(&hd, &pop, &hd.default_params).unwrap();
    assert_eq!(ps.len(), ph.len());
    assert!(!ps.is_empty());
    for (x, y) in ps.iter().zip(ph.iter()) {
        assert!(
            (x.pred - y.pred).abs() <= 1e-9 + 1e-9 * x.pred.abs(),
            "t={:.3}: desugared {:.6} vs hand ODE {:.6}",
            x.time,
            x.pred,
            y.pred
        );
    }
    assert!(
        ps.iter().any(|p| p.time > 6.0) && ps.iter().any(|p| p.time < 6.0),
        "observations must straddle the TIME switch"
    );

    // The twin's states in the closed form's `[depot, central]` layout `[derived]` names them
    // by (#3179; empty before it, #1580): `central` is the concentration the hand ODE predicts,
    // and the depot only empties.
    let eta = vec![0.0; sh.n_eta];
    let (_, sh_states) = ferx_core::pk::compute_predictions_with_states(
        &sh,
        &pop.subjects[0],
        &sh.default_params.theta,
        &eta,
    );
    assert_eq!(sh_states.len(), ph.len(), "one state row per observation");
    for (st, y) in sh_states.iter().zip(&ph) {
        assert_eq!(st.len(), 2, "[depot, central]");
        assert!(st[0].is_finite() && st[0] >= 0.0, "t={}: depot {}", y.time, st[0]);
        assert!(
            (st[1] - y.pred).abs() <= 1e-9 + 1e-9 * y.pred.abs(),
            "t={:.3}: central {} vs hand ODE {}",
            y.time,
            st[1],
            y.pred
        );
    }
    assert!(sh_states.windows(2).all(|w| w[1][0] <= w[0][0]), "the depot only empties");
}

/// Flip-flop transit: individual parameters with `ke = CL/V ≥ KTR` (absorption no faster than
/// elimination). The closed form serves this regime (#3258; it used to clamp to `0` and the
/// model was rerouted to its ODE twin), so `predict()` on the shorthand evaluates the closed
/// form, and it must equal both the hand-written ODE `transit()` model (the twin's leg, G5:
/// reverting the twin's own fixes still reddens it) and NONMEM.
///
/// NONMEM anchor for this exact design (CL=2, V=4, N=3, MTT=20 ⇒ ke=0.5 ≥ KTR=0.2;
/// dose 100). A NONMEM 7.6.0 ADVAN13 transit model (`transit()` `R_in` into central,
/// no KA — `nonmem_anchor/flip_flop_transit.ctl`) `$SIMULATION` gives the typical
/// profile:
///
/// | t | NONMEM IPRED |
/// |---|--------------|
/// |  1 | 0.0012866 |
/// |  4 | 0.15354   |
/// |  8 | 0.91199   |
/// | 16 | 2.1579    |
/// | 24 | 1.7268    |
/// | 48 | 0.13625   |
/// | 72 | 0.0040378 |
///
/// NONMEM's table carries five significant figures and ADVAN13 runs at TOL=9, so the bound
/// against it is set from the realised error below; the hand ODE is at default RK45
/// tolerance (~1e-4).
#[test]
fn transit_flip_flop_closed_form_matches_ode_and_nonmem() {
    // ke = CL/V = 2/4 = 0.5; KTR = (n+1)/mtt = 4/20 = 0.2 ⇒ ke ≥ KTR (flip-flop):
    // slow depot absorption rate-limits a faster disposition.
    let header = "\
[parameters]
  theta TVCL(2.0, 0.001, 50.0)
  theta TVV(4.0, 0.1, 500.0)
  theta TVNTR(3.0, 0.0, 20.0)
  theta TVMTT(20.0, 0.05, 200.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.01 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  NTR = TVNTR
  MTT = TVMTT
";
    let shorthand = format!(
        "{header}\n[structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let hand_ode = format!(
        "{header}\n[structural_model]\n  ode(obs_cmt=central, states=[central])\n\n\
         [odes]\n  d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V) * central\n\n\
         [scaling]\n  obs_scale = V\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let sh = parse_full_model(&shorthand).expect("flip-flop shorthand parses").model;
    let hd = parse_full_model(&hand_ode).expect("hand ODE parses").model;
    assert!(sh.ode_spec.is_none(), "flip-flop transit shorthand is a closed form");

    let pop = population(vec![bolus(0.0, 100.0)], vec![1.0, 4.0, 8.0, 16.0, 24.0, 48.0, 72.0]);
    let ps = predict(&sh, &pop, &sh.default_params).unwrap();
    let ph = predict(&hd, &pop, &hd.default_params).unwrap();
    assert_eq!(ps.len(), ph.len());
    assert!(!ps.is_empty());
    // The closed form against NONMEM …
    const NONMEM_IPRED: [f64; 7] =
        [0.0012866, 0.15354, 0.91199, 2.1579, 1.7268, 0.13625, 0.0040378];
    let mut worst = 0.0_f64;
    for (x, w) in ps.iter().zip(NONMEM_IPRED) {
        let rel = ((x.pred - w) / w).abs();
        assert!(rel.is_finite(), "t={}: {} vs NONMEM {w}", x.time, x.pred);
        worst = worst.max(rel); // nan-ok: asserted finite above
    }
    println!("#3258 1-cpt flip-flop closed form vs NONMEM: worst relative error {worst:.2e}");
    assert!(worst <= FLIP_FLOP_NONMEM_TOL, "closed form vs NONMEM: {worst:.2e}");
    // … and against the hand-written ODE.
    for (x, y) in ps.iter().zip(ph.iter()) {
        assert!(
            (x.pred - y.pred).abs() <= ATOL + RTOL * x.pred.abs(),
            "t={:.3}: flip-flop shorthand {:.6} vs hand ODE {:.6}",
            x.time,
            x.pred,
            y.pred
        );
    }
}

/// [`transit_flip_flop_closed_form_matches_ode_and_nonmem`]'s bound against NONMEM: measured
/// worst 3.6e-5 (macOS arm64), the table's own five-figure rounding (up to 5e-5). 1e-4 leaves
/// ~3× headroom.
const FLIP_FLOP_NONMEM_TOL: f64 = 1e-4;

/// `(analytical, hand ODE)` `.ferx` pair for a static 2-cpt (`two_cpt`) or 1-cpt transit model
/// at the given `MTT`, with the hand ODE at `ode_reltol = 1e-12`: the oracle T6 compares
/// against. `CL 5, V1 50, Q 10, V2 100, n 4` (2-cpt: `α = 0.373`, `β = 0.027`); 1-cpt drops `Q`,
/// `V2`, so `ke = 0.1`.
fn flip_flop_pair(two_cpt: bool, mtt: f64) -> (String, String) {
    let (thetas, indiv, pk, odes, scale) = if two_cpt {
        (
            "  theta TVCL(5.0, 0.01, 100.0)\n  theta TVV1(50.0, 1.0, 1000.0)\n  \
             theta TVQ(10.0, 0.01, 200.0)\n  theta TVV2(100.0, 1.0, 2000.0)\n",
            "  CL = TVCL * exp(ETA_CL)\n  V1 = TVV1\n  Q = TVQ\n  V2 = TVV2\n",
            "pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT)",
            "ode(obs_cmt=central, states=[central, periph])\n\n[odes]\n  \
             d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V1 + Q/V1) * central + (Q/V2) * periph\n  \
             d/dt(periph)  = (Q/V1) * central - (Q/V2) * periph",
            "V1",
        )
    } else {
        (
            "  theta TVCL(5.0, 0.01, 100.0)\n  theta TVV1(50.0, 1.0, 1000.0)\n",
            "  CL = TVCL * exp(ETA_CL)\n  V1 = TVV1\n",
            "pk one_cpt_transit(cl=CL, v=V1, n=NTR, mtt=MTT)",
            "ode(obs_cmt=central, states=[central])\n\n[odes]\n  \
             d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V1) * central",
            "V1",
        )
    };
    let header = format!(
        "[parameters]\n{thetas}  theta TVNTR(4.0, 0.0, 20.0)\n  theta TVMTT({mtt}, 0.05, 50.0)\n  \
         omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01 (sd)\n\n\
         [individual_parameters]\n{indiv}  NTR = TVNTR\n  MTT = TVMTT\n\n"
    );
    let an =
        format!("{header}[structural_model]\n  {pk}\n\n[error_model]\n  DV ~ proportional(PROP)\n");
    let ode = format!(
        "{header}[structural_model]\n  {odes}\n\n[scaling]\n  obs_scale = {scale}\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n\n[fit_options]\n  ode_reltol = 1e-12\n  \
         ode_abstol = 1e-14\n"
    );
    (an, ode)
}

/// 56 doses of 200, 12 h apart (BID for four weeks), observed through accumulation, at steady
/// state and in the washout, with a window of `1e-3` h after the last dose's first sample.
fn bid_four_weeks() -> Population {
    let doses = (0..56).map(|j| bolus(12.0 * j as f64, 200.0)).collect();
    population(
        doses,
        vec![0.5, 2.0, 5.0, 10.0, 30.0, 100.0, 300.0, 672.5, 672.501, 673.5, 675.0, 680.0],
    )
}

/// T6 (#3258): the static transit closed form serves the flip-flop regime, multi-dose, 1-cpt
/// and 2-cpt, on both sides of `KTR`: it matches an ODE `transit()` model at
/// `ode_reltol = 1e-12` (a better oracle there than at default tolerance: 3e-13 vs 6e-5,
/// plan P7). `MTT = 1.5` is far below flip-flop (`KTR = 3.3`), `MTT = 20` (`KTR = 0.25`) puts
/// 1-cpt `ke = 0.1` below and 2-cpt `α = 0.373` above (a mixed subject, `β < KTR ≤ α`), and
/// `MTT = 60` (`KTR = 0.083`) puts every rate above. Each row's straddle is asserted. Dies when
/// the 1-cpt clamp `!(ke < KTR) → 0` or the 2-cpt `α < KTR` domain test is restored (each
/// reddens its own model's flip-flop row) or when the series arm is wrong.
#[test]
fn transit_flip_flop_static_closed_form_matches_tight_ode() {
    let pop = bid_four_weeks();
    let mut worst = 0.0_f64;
    for (two_cpt, mtt, fast_rate) in [
        (false, 1.5, 0.1),
        (false, 60.0, 0.1),
        (true, 1.5, 0.3732),
        (true, 20.0, 0.3732),
        (true, 60.0, 0.3732),
    ] {
        let ktr = 5.0 / mtt;
        let label = format!("{}-cpt MTT {mtt}", if two_cpt { 2 } else { 1 });
        // The straddle: these rows are in flip-flop or not, as named.
        assert_eq!(fast_rate >= ktr, mtt >= 20.0, "{label}: fastest rate {fast_rate} vs KTR {ktr}");
        let (an_src, ode_src) = flip_flop_pair(two_cpt, mtt);
        let an = parse_full_model(&an_src).expect("analytic parses").model;
        let ode = parse_full_model(&ode_src).expect("hand ODE parses").model;
        assert!(an.ode_spec.is_none(), "{label}: the closed form is the primary");
        let pa = predict(&an, &pop, &an.default_params).unwrap();
        let po = predict(&ode, &pop, &ode.default_params).unwrap();
        assert_eq!(pa.len(), po.len());
        for (x, y) in pa.iter().zip(&po) {
            assert!(x.pred.is_finite() && x.pred > 0.0, "{label} t={}: {}", x.time, x.pred);
            let rel = ((x.pred - y.pred) / y.pred).abs();
            assert!(rel.is_finite(), "{label} t={}", x.time);
            worst = worst.max(rel); // nan-ok: asserted finite above
            assert!(
                rel <= STATIC_VS_TIGHT_ODE_TOL,
                "{label} t={}: closed form {} vs ODE {} (rel {rel:.2e})",
                x.time,
                x.pred,
                y.pred
            );
        }
    }
    println!("#3258 static closed form vs tight ODE: worst relative error {worst:.2e}");
}

/// [`transit_flip_flop_static_closed_form_matches_tight_ode`]'s bound: measured worst 1.65e-9
/// (macOS arm64), the ODE's own error at `1e-12` over a 56-dose month (the closed form is
/// 2e-15 from the exact values, T6b). 1e-8 leaves 6× headroom; the twin at default
/// tolerance is 6e-5 off, and a wrong arm or a clamp is off by order one.
const STATIC_VS_TIGHT_ODE_TOL: f64 = 1e-8;

/// PRED of the 56-dose 2-cpt subject of [`bid_four_weeks`] (n = 4, `CL 5, V1 50, Q 10, V2 100`)
/// at `MTT = 1.5` and `MTT = 20` (flip-flop, `α = 0.373 ≥ KTR = 0.25`), exact to 30+ digits
/// outside ferx and outside the ODE twin, which shares dose resolution with the closed form
/// (#1079): `nonmem_anchor/transit_flipflop_closed_form.py`, Python `decimal` at 80 digits,
/// superposing the elementary convolution at both macro-rates. The `672.501` sample is not in
/// the script's grid; it is checked against the tight ODE above instead.
const DECIMAL_PRED_MTT_1_5: [f64; 11] = [
    1.06890758414833463e-1,
    2.56465018839942218e+0,
    1.65255292695207709e+0,
    8.10006198647281734e-1,
    2.30216783711145320e+0,
    4.00132565155703498e+0,
    2.38549674926347089e+0,
    2.34419833751756028e+0,
    2.26670854800362365e+0,
    2.16282480771554634e+0,
    1.87622322127523281e+0,
];
const DECIMAL_PRED_MTT_20: [f64; 11] = [
    8.94102298936871009e-7,
    6.22642177832227404e-4,
    2.83348108642827615e-2,
    2.60682538045351742e-1,
    1.52839286608586311e+0,
    3.06206030930341198e+0,
    3.34619596198456848e+0,
    3.34892705191235576e+0,
    3.34830369591499304e+0,
    3.33624993063942066e+0,
    3.18086274858395531e+0,
];

/// T6b (#3258): the 2-cpt static engine against exact values computed outside ferx, in and out
/// of flip-flop. Dies when the series arm is off (by a term, a weight, or a sign of `y`) or the
/// 2-cpt flip-flop clamp is restored (the `MTT = 20` row goes to zero).
#[test]
fn two_cpt_transit_flip_flop_matches_the_decimal_closed_form() {
    let pop = bid_four_weeks();
    let mut worst = 0.0_f64;
    for (mtt, want) in [(1.5, DECIMAL_PRED_MTT_1_5), (20.0, DECIMAL_PRED_MTT_20)] {
        let (an_src, _) = flip_flop_pair(true, mtt);
        let an = parse_full_model(&an_src).expect("parses").model;
        let got: Vec<_> = predict(&an, &pop, &an.default_params)
            .unwrap()
            .into_iter()
            .filter(|p| p.time != 672.501)
            .collect();
        assert_eq!(got.len(), want.len());
        for (p, w) in got.iter().zip(want) {
            let rel = ((p.pred - w) / w).abs();
            assert!(rel.is_finite(), "MTT {mtt} t={}: {} vs {w}", p.time, p.pred);
            worst = worst.max(rel); // nan-ok: asserted finite above
            assert!(
                rel <= DECIMAL_PRED_TOL,
                "MTT {mtt} t={}: {} vs {w} (rel {rel:.2e})",
                p.time,
                p.pred
            );
        }
    }
    println!("#3258 2-cpt static vs decimal: worst relative error {worst:.2e}");
}

/// [`two_cpt_transit_flip_flop_matches_the_decimal_closed_form`]'s bound: measured worst
/// 2.1e-15 (macOS arm64). 2e-14 leaves 10× headroom.
const DECIMAL_PRED_TOL: f64 = 2e-14;

/// Flip-flop on the **gradient** path, fit to convergence (slow): fitting the closed-form
/// shorthand on flip-flop data must reach the same optimum as fitting the hand-written ODE.
/// Since #3258 the shorthand's inner (η) and outer (θ) loops evaluate the closed form itself
/// (they used to be rerouted to the ODE twin), so the two objectives are one function up to the
/// ODE's integration error: the hand ODE is evaluated at tight tolerance for that comparison.
/// Old behaviour, before the reroute: the shorthand's all-zero flip-flop predictions collapse a
/// proportional objective, so it never tracks the ODE fit.
///
/// #2339: until the log-packing floor escape, **both** L-BFGS fits put TVNTR (declared
/// `≥ 0`) on ferx's internal `1e-10` floor and stopped there at OFV −59.310873, so they
/// agreed on a point that is not a minimum and the test passed on the shared defect. With
/// the escape the shorthand reaches −228.539600 (θ 2.05 / 3.33 / 3.04 / 20.25, the
/// simulated 2 / 4 / 3 / 20), while the hand ODE's L-BFGS, on fixed-EBE outer gradients for
/// all four subjects, does not: started *at* that optimum it reports `converged` at
/// −215.687 (Linux aarch64). That was a defect of its own (#2461: the EBE guard rejected the
/// start, so it was never a candidate) and is pinned here only as its invariant — a
/// converged verdict never sits above its own start. Otherwise the test pins the object
/// directly: the two objectives are one function (equal at the shorthand's optimum), the
/// shorthand's gradient fit converges off the floor, and the hand ODE fitted by BOBYQA
/// (−228.192) lands on the same optimum within the band.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn transit_flip_flop_fit_matches_ode_twin() {
    let header = "\
[parameters]
  theta TVCL(2.0, 0.001, 50.0)
  theta TVV(4.0, 0.1, 500.0)
  theta TVNTR(3.0, 0.0, 20.0)
  theta TVMTT(20.0, 0.05, 200.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.05 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  NTR = TVNTR
  MTT = TVMTT
";
    let shorthand = format!(
        "{header}\n[structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let hand_ode = format!(
        "{header}\n[structural_model]\n  ode(obs_cmt=central, states=[central])\n\n\
         [odes]\n  d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V) * central\n\n\
         [scaling]\n  obs_scale = V\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let sh = parse_full_model(&shorthand).expect("parses").model;
    let hd = parse_full_model(&hand_ode).expect("parses").model;
    // The same hand ODE integrated tightly: the reference the closed form's objective is
    // compared with (at default tolerance the ODE's own error is the 6.9e-3 OFV gap, #3431 r1).
    let hd_tight = parse_full_model(&format!(
        "{hand_ode}\n[fit_options]\n  ode_reltol = 1e-10\n  ode_abstol = 1e-12\n"
    ))
    .expect("parses")
    .model;

    // Simulate flip-flop observations from the ODE twin (truth), a small panel.
    let obs_t = vec![2.0, 6.0, 12.0, 24.0, 48.0, 96.0];
    let n = obs_t.len();
    let subjects: Vec<_> = (1..=4)
        .map(|i| {
            common::subject(
                &format!("{i}"),
                vec![bolus(0.0, 100.0)],
                obs_t.clone(),
                vec![0.0; n],
                vec![2; n],
            )
        })
        .collect();
    let mut pop = Population { subjects, ..population(vec![bolus(0.0, 100.0)], obs_t.clone()) };
    let sims = ferx_core::simulate_with_seed(&hd, &pop, &hd.default_params, 1, 4321).unwrap();
    for s in pop.subjects.iter_mut() {
        s.observations = sims
            .iter()
            .filter(|x| x.id == s.id)
            .map(|x| x.outcome.continuous_value().max(1e-6))
            .collect();
    }

    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceI;
    opts.run_covariance_step = false;

    // The shorthand on the gradient path, to convergence and off the TVNTR floor.
    let ra = fit(&sh, &pop, &sh.default_params, &opts).expect("flip-flop shorthand fit ok");
    assert!(ra.converged, "shorthand fit: {:?}", ra.warnings);
    assert!(ra.theta[2] > 0.1, "TVNTR on the floor: {}", ra.theta[2]);

    // One objective: the tightly integrated hand ODE evaluated at the shorthand's optimum.
    // Realised gap 2.1e-8 (macOS arm64), so the bound 2e-7; at default ODE tolerance it was
    // 6.9e-3 (Linux, slow-tests run 47404264446), the
    // integration error the closed form removed. A closed form that left the flip-flop domain
    // (the old clamp) moves it by the collapse, O(100) OFV.
    let mut at = hd.default_params.clone();
    at.theta = ra.theta.clone();
    at.omega = ferx_core::types::OmegaMatrix::from_matrix(
        ra.omega.clone(),
        at.omega.eta_names.clone(),
        at.omega.diagonal,
    );
    at.sigma.values = ra.sigma.clone();
    let eval = FitOptions { outer_maxiter: 0, ..opts.clone() };
    let tight = fit(&hd_tight, &pop, &at, &eval).expect("tight ODE eval ok");
    eprintln!("tight hand ODE at the shorthand's optimum: {} vs {}", tight.ofv, ra.ofv);
    assert!(
        tight.ofv.is_finite() && (tight.ofv - ra.ofv).abs() < 2e-7,
        "tight hand ODE at the shorthand's optimum {} vs shorthand {}",
        tight.ofv,
        ra.ofv
    );
    // The default-tolerance hand ODE at that point: the start of the #2461 check below.
    let e = fit(&hd, &pop, &at, &eval).expect("ODE eval ok");

    // #2461: the hand ODE's L-BFGS fit *started at* that optimum. Its first evaluation is
    // rejected by the EBE guard (one of four subjects' inner loops falls back to
    // Nelder–Mead there) on macOS arm64, so the start is never a candidate and the run walks
    // off it, to the TVNTR floor at −59.31; at #2460's head on Linux aarch64 it reported
    // `converged` at −215.687. On Linux x86_64 at b68c6731 the start is accepted and the
    // fit stays at −228.7949 (`W_STALLED_AT_INIT`); at dad870c0 it reached the floor too,
    // and the floor escape's restart reported `converged` at −191.927 — above the fit's
    // start but below the restart's own, which is what the per-run check compared it to.
    // Whatever it reaches, a converged verdict may not sit above the fit's start by more
    // than the plateau bound, and a run that does carries `W_ABOVE_START`.
    let from_opt = fit(&hd, &pop, &at, &opts).expect("ODE fit from the optimum ok");
    let bound = e.ofv + 1e-3 * (1.0 + e.ofv.abs());
    let above = from_opt.warnings.iter().any(|w| w.contains("W_ABOVE_START"));
    eprintln!(
        "hand ODE L-BFGS from the optimum: OFV {:.6} (start {:.6}), converged {}, W_ABOVE_START {}",
        from_opt.ofv, e.ofv, from_opt.converged, above
    );
    assert!(
        !from_opt.converged || from_opt.ofv <= bound,
        "converged at {} above its start {}: {:?}",
        from_opt.ofv,
        e.ofv,
        from_opt.warnings
    );

    // The hand ODE fitted on its own, by BOBYQA (see above for why not L-BFGS): the same
    // optimum. Before #3258, at default ODE tolerance on both sides: rel 1.5e-3 (−228.192 vs
    // −228.540). Since #3258 the shorthand is exact, so the ODE is integrated tightly here too:
    // at default tolerance its fit landed 5.5e-3 off (macOS arm64), the ODE's own error. Realised
    // rel 4.3e-9 (macOS arm64); the band 1e-7 leaves room for the optimizers' stopping points.
    let ro = fit(
        &hd_tight,
        &pop,
        &hd.default_params,
        &FitOptions { optimizer: ferx_core::types::Optimizer::Bobyqa, ..opts.clone() },
    )
    .expect("flip-flop ODE fit ok");
    assert!(ro.converged, "hand ODE BOBYQA fit: {:?}", ro.warnings);
    assert!(
        ra.ofv.is_finite() && ro.ofv.is_finite(),
        "OFVs must be finite: shorthand {} / ODE {}",
        ra.ofv,
        ro.ofv
    );
    let rel = (ra.ofv - ro.ofv).abs() / ro.ofv.abs().max(1.0);
    eprintln!("shorthand vs tight hand ODE BOBYQA: rel {rel:.2e}");
    assert!(
        rel < 1e-7,
        "flip-flop shorthand converged OFV {:.4} vs ODE {:.4} (rel {:.2e})",
        ra.ofv,
        ro.ofv,
        rel
    );
}

#[test]
fn transit_with_lagtime_matches_ode() {
    let pop = population(vec![bolus(0.0, 100.0)], vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
    assert_equiv("lagtime", true, false, &pop, RTOL);
}

#[test]
fn transit_with_bioavailability_matches_ode() {
    let pop = population(vec![bolus(0.0, 100.0)], vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
    assert_equiv("fbio", false, true, &pop, RTOL);
}

/// Fixed-parameter population OFV (FOCEI marginal NLL) at several eta values: the
/// analytic transit and its ODE twin must agree. Unlike the eta=0 `predict()` sweep
/// above, this drives the analytic **sensitivity** path (the transit closed form as the
/// adjoint records it, the exact `∂f/∂{cl,v,n,mtt,η}` jets), and adds a likelihood-level anchor. (A
/// fixed-parameter NLL, not a converged fit, so optimizer path / solver noise can't
/// confound it — mirrors `analytical_ode_equivalence::assert_ofv_equiv`.)
#[test]
fn transit_ofv_matches_ode() {
    use ferx_core::stats::likelihood::individual_nll;
    use ferx_core::CompiledModel;
    const OFV_RTOL: f64 = 2e-3;

    let obs_t = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let (an_src, ode_src) = build_pair(false, false);
    let an = parse_full_model(&an_src).unwrap().model;
    let ode = parse_full_model(&ode_src).unwrap().model;

    // DV from the analytic PRED at eta=0, scaled per subject so the NLL has real
    // (non-degenerate) residuals to weigh.
    let dose = || vec![bolus(0.0, 100.0)];
    let base = population(dose(), obs_t.clone());
    let preds = predict(&an, &base, &an.default_params).unwrap();
    let n = obs_t.len();
    let mut subjects = Vec::new();
    for (i, fac) in [0.85_f64, 1.0, 1.15].into_iter().enumerate() {
        let mut s =
            common::subject(&format!("{}", i + 1), dose(), obs_t.clone(), vec![0.0; n], vec![2; n]);
        s.observations = preds.iter().map(|p| (p.pred * fac).max(1e-6)).collect();
        subjects.push(s);
    }
    let pop = Population { subjects, ..base };

    let pop_nll = |m: &CompiledModel, eta: f64| -> f64 {
        let p = &m.default_params;
        pop.subjects
            .iter()
            .map(|s| individual_nll(m, s, &p.theta, &[eta], &p.omega, &p.sigma.values))
            .sum::<f64>()
    };
    for eta in [0.0, 0.3, -0.3] {
        let a = pop_nll(&an, eta);
        let o = pop_nll(&ode, eta);
        let rel = (a - o).abs() / a.abs().max(1.0);
        assert!(
            rel <= OFV_RTOL,
            "transit OFV mismatch at eta={eta}: analytic {a:.6} vs ODE {o:.6} (rel {rel:.2e})"
        );
    }
}

// ── Restrictions: features the v1 closed form does not support are rejected
//    up front by `fit()`, `predict()` and `simulate()` (an `Err`), #386. ──

/// `fit()` the basic analytic transit model on `pop`, expecting an early `Err`.
fn transit_fit_err(pop: &Population) -> String {
    let (an_src, _) = build_pair(false, false);
    let model = parse_full_model(&an_src).expect("transit model parses").model;
    fit(&model, pop, &model.default_params, &FitOptions::default())
        .expect_err("fit should reject the unsupported transit configuration")
        .to_string()
}

/// Steady-state (`SS=1`) dosing on a closed-form transit model now reroutes to its ODE twin
/// (#719, gap 1) instead of being rejected: the twin equilibrates the dose through the
/// absorption kernel (a pulse-train trough + periodic forward `R_in`). The rerouted analytic
/// path must match the hand-written `transit()` ODE at steady state, at eta = 0.
#[test]
fn transit_steady_state_matches_ode() {
    let ss = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0);
    let pop = population(vec![ss], vec![1.0, 4.0, 8.0, 11.5]);
    assert_equiv("ss", false, false, &pop, ACCUM_RTOL);
}

/// An infusion (RATE>0) on a closed-form transit model now reroutes to its ODE twin (#719 gap
/// 2) instead of being rejected: the twin delivers the dose as a zero-order source feeding the
/// kernel (the convolved `R_in_inf`). The rerouted analytic path must match the hand-written
/// `transit()` ODE with the same infusion, at eta = 0.
#[test]
fn transit_infusion_matches_ode() {
    let inf = DoseEvent::new(0.0, 100.0, 1, 25.0, false, 0.0); // rate 25 → 4 h window
    let pop = population(vec![inf], vec![1.0, 2.0, 4.0, 6.0, 10.0]);
    assert_equiv("infusion", false, false, &pop, ACCUM_RTOL);
}

/// Build the (analytic, ODE) `.ferx` pair for a transit model carrying **IOV on CL**
/// (`KAPPA_CL`) — the disposition-IOV case where a dose's drug can persist into a later
/// occasion and must decay with *that* occasion's clearance (cross-occasion carryover, #104),
/// which the closed-form superposition cannot express. Both sides share the same
/// `[parameters]`/`[individual_parameters]`, so the analytic form's auto-built ODE twin is the
/// exact hand-written `transit()` forcing model.
fn build_iov_pair() -> (String, String) {
    let header = "[parameters]\n  \
        theta TVCL(0.13, 0.001, 10.0)\n  \
        theta TVV(8.0, 0.1, 500.0)\n  \
        theta TVNTR(3.0, 0.0, 20.0)\n  \
        theta TVMTT(1.5, 0.05, 50.0)\n  \
        omega ETA_CL ~ 0.09\n  \
        kappa KAPPA_CL ~ 0.04\n  \
        sigma PROP ~ 0.01 (sd)\n\n\
        [individual_parameters]\n  \
        CL = TVCL * exp(ETA_CL + KAPPA_CL)\n  V = TVV\n  NTR = TVNTR\n  MTT = TVMTT\n\n";
    let analytical = format!(
        "{header}[structural_model]\n  \
         pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let ode = format!(
        "{header}[structural_model]\n  ode(obs_cmt=central, states=[central])\n\n\
         [odes]\n  d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V) * central\n\n\
         [scaling]\n  obs_scale = V\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    (analytical, ode)
}

/// A two-occasion, multi-dose transit subject with cross-occasion carryover: dose 1 (occ 0,
/// t=0) still has drug on board when occ 1's observations (t=13, 18) are taken, so occ 1's
/// `KAPPA_CL` governs that tail — exactly the case a per-dose superposition gets wrong (#104).
fn iov_subject() -> Population {
    let mut pop =
        population(vec![bolus(0.0, 100.0), bolus(12.0, 100.0)], vec![1.0, 6.0, 13.0, 18.0]);
    pop.subjects[0].occasions = vec![0, 0, 1, 1];
    pop.subjects[0].dose_occasions = vec![0, 1];
    pop
}

/// Multiple-dose IOV: **four** doses across two occasions (two per occasion), observations
/// interleaved through both. The analytic transit IOV model (auto-routed to its `transit()`
/// ODE twin) must still match the hand-written forcing model — confirming the superposition of
/// several doses under per-occasion kappa (and cross-occasion carryover) composes correctly
/// (#719). Directly exercises multi-dose regimen data.
#[test]
fn transit_iov_multidose_matches_hand_written_ode_forcing() {
    let (an_src, ode_src) = build_iov_pair();
    let an = parse_full_model(&an_src).expect("analytic parses").model;
    let ode = parse_full_model(&ode_src).expect("ODE parses").model;
    // Occasion 0 = [0,24): doses at 0, 12; occasion 1 = [24,48): doses at 24, 36.
    let mut pop = population(
        vec![bolus(0.0, 100.0), bolus(12.0, 100.0), bolus(24.0, 100.0), bolus(36.0, 100.0)],
        vec![1.0, 6.0, 13.0, 20.0, 25.0, 30.0, 37.0, 44.0],
    );
    pop.subjects[0].occasions = vec![0, 0, 0, 0, 1, 1, 1, 1];
    pop.subjects[0].dose_occasions = vec![0, 0, 1, 1];
    let subject = &pop.subjects[0];
    let theta = &an.default_params.theta;
    let eta_bsv = [0.0];
    let kappas = [vec![0.20], vec![-0.30]];
    let pa = ferx_core::pk::predict_iov(&an, subject, theta, &eta_bsv, &kappas);
    let po = ferx_core::pk::predict_iov(&ode, subject, theta, &eta_bsv, &kappas);
    assert_eq!(pa.len(), 8, "one prediction per observation");
    for (i, (x, y)) in pa.iter().zip(po.iter()).enumerate() {
        let tol = ATOL + ACCUM_RTOL * x.abs();
        assert!(
            (x - y).abs() <= tol,
            "obs {i}: analytic-twin {x:.6} vs hand-written ODE {y:.6} (|diff| {:.2e} > tol {:.2e})",
            (x - y).abs(),
            tol
        );
    }
}

/// A plain `one_cpt_transit` model carrying IOV (`n_kappa > 0`) now **works** (#719): the
/// closed-form superposition cannot carry a dose's drug across an occasion boundary (#104), so
/// an IOV subject routes to the model's exact `transit()` ODE twin, which integrates the
/// carryover (#663). No longer rejected — replaces the pre-#719 `transit_iov_rejected`.
#[test]
fn transit_iov_now_served_by_ode_equivalent() {
    let (an_src, _) = build_iov_pair();
    let model = parse_full_model(&an_src).expect("IOV transit parses").model;
    assert_eq!(model.n_kappa, 1, "KAPPA_CL registered as one IOV kappa");
    assert!(
        model.absorption_ode_equivalent.is_some(),
        "plain IOV transit carries an ODE equivalent"
    );
    let pop = iov_subject();
    // The closed form must reroute an IOV subject to its ODE twin.
    assert!(
        model.effective_for(&pop.subjects[0]).ode_spec.is_some(),
        "IOV subject routes the closed-form transit model to its ODE twin"
    );
    // And it fits (via the twin, exercising the analytic IOV gradient reroute) instead of
    // erroring on the old n_kappa>0 reject.
    fit(&model, &pop, &model.default_params, &FitOptions::default())
        .expect("IOV transit now fits via the ODE equivalent");
}

/// Correctness anchor for the reroute: the analytic transit IOV model (auto-routed to its ODE
/// twin) must predict identically to the hand-written `transit()` forcing IOV model at non-zero
/// per-occasion kappas. Pins the cross-occasion carryover to the twin's exact integration
/// (#104/#663) rather than any superposition approximation.
#[test]
fn transit_iov_matches_hand_written_ode_forcing() {
    let (an_src, ode_src) = build_iov_pair();
    let an = parse_full_model(&an_src).expect("analytic IOV transit parses").model;
    let ode = parse_full_model(&ode_src).expect("ODE IOV transit parses").model;
    let pop = iov_subject();
    let subject = &pop.subjects[0];

    // Distinct, non-zero kappa per occasion (group order = first appearance: occ 0, then occ 1).
    let theta = &an.default_params.theta;
    let eta_bsv = [0.0]; // one BSV eta (ETA_CL)
    let kappas = [vec![0.20], vec![-0.30]];

    let pa = ferx_core::pk::predict_iov(&an, subject, theta, &eta_bsv, &kappas);
    let po = ferx_core::pk::predict_iov(&ode, subject, theta, &eta_bsv, &kappas);
    assert_eq!(pa.len(), po.len(), "prediction count mismatch");
    assert_eq!(pa.len(), subject.obs_times.len(), "one prediction per observation");
    // Kappa must actually move the predictions (guards against a silent kappa=0 path).
    let pa0 = ferx_core::pk::predict_iov(&an, subject, theta, &eta_bsv, &[vec![0.0], vec![0.0]]);
    assert!(
        pa.iter().zip(pa0.iter()).any(|(a, b)| (a - b).abs() > 1e-6),
        "non-zero kappa should change the IOV transit predictions"
    );
    for (i, (x, y)) in pa.iter().zip(po.iter()).enumerate() {
        let tol = ATOL + ACCUM_RTOL * x.abs();
        assert!(
            (x - y).abs() <= tol,
            "obs {i}: analytic-twin {x:.6} vs hand-written ODE {y:.6} (|diff| {:.2e} > tol {:.2e})",
            (x - y).abs(),
            tol
        );
    }
}

/// Build the (analytic, ODE) pair for a transit model carrying **IOV on V** (`KAPPA_V`). Unlike
/// IOV-on-CL, this makes the twin's `obs_scale = V` divisor **κ-dependent** (V changes per
/// occasion), and κ on V also moves `ke = CL/V` — so it exercises the per-occasion
/// ExpressionScale-IOV path (the obs_scale divisor varying with κ) that every IOV-on-CL test
/// leaves untouched.
fn build_iov_on_v_pair() -> (String, String) {
    let header = "[parameters]\n  \
        theta TVCL(0.13, 0.001, 10.0)\n  \
        theta TVV(8.0, 0.1, 500.0)\n  \
        theta TVNTR(3.0, 0.0, 20.0)\n  \
        theta TVMTT(1.5, 0.05, 50.0)\n  \
        omega ETA_CL ~ 0.09\n  \
        kappa KAPPA_V ~ 0.04\n  \
        sigma PROP ~ 0.01 (sd)\n\n\
        [individual_parameters]\n  \
        CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(KAPPA_V)\n  NTR = TVNTR\n  MTT = TVMTT\n\n";
    let analytical = format!(
        "{header}[structural_model]\n  \
         pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let ode = format!(
        "{header}[structural_model]\n  ode(obs_cmt=central, states=[central])\n\n\
         [odes]\n  d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V) * central\n\n\
         [scaling]\n  obs_scale = V\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    (analytical, ode)
}

/// IOV on the **volume** (`KAPPA_V`): the twin's `obs_scale = V` divisor becomes κ-dependent, so
/// this covers the per-occasion ExpressionScale-IOV axis that the IOV-on-CL tests (and the NONMEM
/// anchor) do not. The analytic reroute must still match the hand-written `transit()` forcing twin
/// at non-zero per-occasion κ — pinning the κ-varying obs_scale to the twin's exact integration.
#[test]
fn transit_iov_on_v_matches_hand_written_ode_forcing() {
    let (an_src, ode_src) = build_iov_on_v_pair();
    let an = parse_full_model(&an_src).expect("analytic IOV-on-V transit parses").model;
    let ode = parse_full_model(&ode_src).expect("ODE IOV-on-V transit parses").model;
    let pop = iov_subject();
    let subject = &pop.subjects[0];
    let theta = &an.default_params.theta;
    let eta_bsv = [0.0]; // one BSV eta (ETA_CL)
    let kappas = [vec![0.20], vec![-0.30]];

    let pa = ferx_core::pk::predict_iov(&an, subject, theta, &eta_bsv, &kappas);
    let po = ferx_core::pk::predict_iov(&ode, subject, theta, &eta_bsv, &kappas);
    assert_eq!(pa.len(), subject.obs_times.len(), "one prediction per observation");
    // κ on V must move the predictions (the κ-dependent obs_scale=V divisor and ke=CL/V).
    let pa0 = ferx_core::pk::predict_iov(&an, subject, theta, &eta_bsv, &[vec![0.0], vec![0.0]]);
    assert!(
        pa.iter().zip(pa0.iter()).any(|(a, b)| (a - b).abs() > 1e-6),
        "non-zero KAPPA_V should change the predictions (κ-dependent obs_scale = V)"
    );
    for (i, (x, y)) in pa.iter().zip(po.iter()).enumerate() {
        let tol = ATOL + ACCUM_RTOL * x.abs();
        assert!(
            (x - y).abs() <= tol,
            "obs {i}: analytic-twin {x:.6} vs hand-written ODE {y:.6} (|diff| {:.2e} > tol {:.2e})",
            (x - y).abs(),
            tol
        );
    }
}

/// A transit form outside the ODE-equivalent's scope — here a user `[scaling]` block — carries
/// no twin, so IOV cannot be rerouted and is still rejected up front (#719): the closed form
/// alone cannot serve cross-occasion carryover.
#[test]
fn transit_iov_without_twin_rejected() {
    let src = "[parameters]\n  \
        theta TVCL(0.13, 0.001, 10.0)\n  theta TVV(8.0, 0.1, 500.0)\n  \
        theta TVNTR(3.0, 0.0, 20.0)\n  theta TVMTT(1.5, 0.05, 50.0)\n  \
        omega ETA_CL ~ 0.09\n  kappa KAPPA_CL ~ 0.04\n  sigma PROP ~ 0.01 (sd)\n\n\
        [scaling]\n  obs_scale = 2.0\n\n\
        [individual_parameters]\n  \
        CL = TVCL * exp(ETA_CL + KAPPA_CL)\n  V = TVV\n  NTR = TVNTR\n  MTT = TVMTT\n\n\
        [structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)\n\n\
        [error_model]\n  DV ~ proportional(PROP)\n";
    let model = parse_full_model(src).expect("transit + [scaling] parses").model;
    assert!(model.absorption_ode_equivalent.is_none(), "a [scaling] block suppresses the ODE twin");
    let pop = iov_subject();
    let e = fit(&model, &pop, &model.default_params, &FitOptions::default())
        .expect_err("twin-less IOV transit should be rejected")
        .to_string();
    assert!(e.contains("IOV"), "expected an IOV-rejection message, got: {e}");
}

/// A plain `one_cpt_transit` model with time-varying covariates now **works**: the closed
/// form can't serve a subject whose parameters switch mid-absorption, so the runtime dispatch
/// routes it to the model's exact ODE `transit()` equivalent (built at parse time). It is no
/// longer rejected. (A transit form outside the equivalent's scope — a `lagtime=`/`f=`
/// mapping, custom scaling, or an init block — carries no equivalent and is still rejected.)
#[test]
fn transit_tv_covariate_now_served_by_ode_equivalent() {
    let (an_src, _) = build_pair(false, false);
    let model = parse_full_model(&an_src).expect("parses").model;
    assert!(model.absorption_ode_equivalent.is_some(), "plain transit carries an ODE equivalent");
    let mut pop = population(vec![bolus(0.0, 100.0)], vec![1.0, 4.0]);
    // Give the subject time-varying covariates (non-empty per-observation maps).
    pop.subjects[0].obs_covariates = vec![
        std::collections::HashMap::from([("WT".to_string(), 70.0)]),
        std::collections::HashMap::from([("WT".to_string(), 72.0)]),
    ];
    assert!(pop.subjects[0].has_tv_covariates());
    // A routing check (Tier 2): the reroute serves the first evaluation; see the 2-cpt twin.
    let opts = FitOptions { outer_maxiter: 3, ..FitOptions::default() };
    fit(&model, &pop, &model.default_params, &opts)
        .expect("transit + time-varying covariates now fits via the ODE equivalent");
}

#[test]
fn transit_reset_rejected() {
    // A system reset (EVID=3/4) zeros compartment amounts mid-profile, which the
    // superposition closed form cannot express — `fit()` (superposition) would then
    // silently disagree with the sensitivity path (which washes out pre-reset doses),
    // so it must be rejected up front (#634 review finding 1).
    let (an_src, _) = build_pair(false, false);
    let model = parse_full_model(&an_src).expect("parses").model;
    let mut pop = population(vec![bolus(0.0, 100.0)], vec![1.0, 4.0]);
    pop.subjects[0].reset_times = vec![2.0];
    let e = fit(&model, &pop, &model.default_params, &FitOptions::default())
        .expect_err("transit + system reset should be rejected")
        .to_string();
    assert!(
        e.contains("reset") && e.contains("EVID"),
        "expected a reset-rejection message, got: {e}"
    );
}

/// A non-depot (`CMT≠1`) dose is rejected on the transit closed form. The closed form
/// folds every dose through the absorption chain into central ignoring `dose.cmt`, while
/// the single-state ODE twin would *drop* a `CMT=2` dose (no such state) — so the two
/// paths would silently disagree. The shared `check_transit_support` guard rejects it up
/// front (the 2-cpt counterpart is `two_cpt_transit_non_depot_dose_rejected`).
#[test]
fn transit_non_depot_dose_rejected() {
    let central_dose = DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0); // CMT=2, plain bolus
    let e = transit_fit_err(&population(vec![central_dose], vec![1.0, 4.0, 8.0]));
    assert!(
        e.contains("non-depot") && e.contains("CMT=2"),
        "expected a non-depot-dose rejection message, got: {e}"
    );
}

/// `CMT=0` is NONMEM's *default dose compartment* — compartment 1, the depot — so it is
/// **accepted** on the transit closed form and must predict identically to `CMT=1`, not be
/// rejected as a non-depot compartment. The #913 review found `check_absorption_closed_form_support`
/// keyed on the raw `dose.cmt != 1`, which rejects an explicit `CMT=0` (the data reader passes
/// it through unchanged — only a *missing* CMT column defaults to 1). Both the closed form (which
/// folds every dose through absorption regardless of `cmt`) and its ODE twin (`input_rate_consumes_cmt`
/// resolves `CMT=0` and `CMT=1` to the same forcing via `saturating_sub(1)`) treat `CMT=0` exactly
/// like `CMT=1`, so there is no cross-path disagreement to guard against. Contrast
/// `transit_non_depot_dose_rejected` (CMT=2, a genuine non-depot target, still rejected). Reverting
/// the `cmt_1based()` guard makes the `CMT=0` `predict()` panic.
#[test]
fn transit_cmt_zero_is_the_default_depot_not_rejected() {
    let (an_src, _) = build_pair(false, false);
    let model = parse_full_model(&an_src).expect("parses").model;
    let obs = vec![1.0, 4.0, 8.0];
    let depot = predict(
        &model,
        &population(vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)], obs.clone()),
        &model.default_params,
    )
    .unwrap();
    let default_cmt = predict(
        &model,
        &population(vec![DoseEvent::new(0.0, 100.0, 0, 0.0, false, 0.0)], obs.clone()),
        &model.default_params,
    )
    .unwrap();
    assert!(depot.iter().any(|p| p.pred > 0.0), "control must be non-trivial");
    assert_eq!(default_cmt.len(), depot.len());
    for (a, b) in default_cmt.iter().zip(depot.iter()) {
        assert_eq!(a.pred, b.pred, "CMT=0 must predict like the CMT=1 depot dose");
    }
    // CMT=2 is a genuine non-depot target and stays rejected.
    let central = DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0);
    assert!(
        transit_fit_err(&population(vec![central], obs)).contains("non-depot"),
        "CMT=2 must still be rejected as non-depot"
    );
}

/// `ode_template one_cpt_transit(...)` desugars to the `transit()` forcing ODE
/// (#386), so it must `predict()` identically to the analytic `pk` form. Covers the
/// `ode_template` transit arm and pins the lowering to the closed form.
#[test]
fn transit_ode_template_matches_pk() {
    let header = "[parameters]\n  theta TVCL(0.13, 0.001, 10.0)\n  \
                  theta TVV(8.0, 0.1, 500.0)\n  theta TVNTR(3.0, 0.0, 20.0)\n  \
                  theta TVMTT(1.5, 0.05, 50.0)\n  omega ETA_CL ~ 0.09\n  \
                  sigma PROP ~ 0.01 (sd)\n\n[individual_parameters]\n  \
                  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  NTR = TVNTR\n  MTT = TVMTT\n\n";
    let pk_src = format!(
        "{header}[structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let tmpl_src = format!(
        "{header}[structural_model]\n  \
         ode_template one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let pk = parse_full_model(&pk_src).expect("pk parses").model;
    let tmpl = parse_full_model(&tmpl_src).expect("ode_template parses").model;
    let pop = population(vec![bolus(0.0, 100.0)], vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
    let pp = predict(&pk, &pop, &pk.default_params).unwrap();
    let pt = predict(&tmpl, &pop, &tmpl.default_params).unwrap();
    for (x, y) in pp.iter().zip(pt.iter()) {
        let tol = ATOL + RTOL * x.pred.abs();
        assert!(
            (x.pred - y.pred).abs() <= tol,
            "t={:.2}: pk PRED {:.6} vs ode_template PRED {:.6}",
            x.time,
            x.pred,
            y.pred
        );
    }
}

/// A `depot` (cmt 1) `[initial_conditions]` amount on the analytic transit model
/// must be **rejected at parse**, not silently dropped (#386). The transit model
/// is `is_oral()` (absorption layout), which the init-compartment resolver used to
/// read as "has a seedable depot" — but the runtime init dispatch has no transit
/// depot arm, so the amount would vanish with no error. `central` is still
/// accepted (an amount pre-loaded in central just decays as a 1-cpt IV bolus).
#[test]
fn transit_depot_init_rejected_central_ok() {
    let model_src = |ic: &str| {
        format!(
            "[parameters]\n  theta TVCL(0.13, 0.001, 10.0)\n  \
             theta TVV(8.0, 0.1, 500.0)\n  theta TVNTR(3.0, 0.0, 20.0)\n  \
             theta TVMTT(1.5, 0.05, 50.0)\n  omega ETA_CL ~ 0.09\n  \
             sigma PROP ~ 0.01 (sd)\n\n[individual_parameters]\n  \
             CL = TVCL * exp(ETA_CL)\n  V = TVV\n  NTR = TVNTR\n  MTT = TVMTT\n\n\
             [structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)\n\n\
             [error_model]\n  DV ~ proportional(PROP)\n\n[initial_conditions]\n{ic}\n"
        )
    };
    // Named `depot` and numeric `init(1)` both name the lumped transit depot.
    for ic in ["  init(depot) = 50.0", "  init(1) = 50.0"] {
        let e = parse_full_model(&model_src(ic))
            .err()
            .unwrap_or_else(|| panic!("transit `{ic}` init should be rejected at parse"));
        assert!(
            e.contains("transit") && (e.contains("depot") || e.contains("cmt 1")),
            "expected a transit depot-init rejection, got: {e}"
        );
    }
    // Positive control: a central initial amount is supported and parses.
    parse_full_model(&model_src("  init(central) = 2.0"))
        .expect("transit central init should parse");
}

/// Short FOCEI fit (a couple of outer iterations) — this is the test that actually drives the
/// analytic **sensitivity** path for transit: the adjoint's closed-form recording of
/// `one_cpt_transit_conc_g`, and `slot_to_dim` for `n`/`mtt`. (The fixed-eta OFV test above
/// evaluates `individual_nll` and does *not* go through the sens provider, so those exact
/// `∂f/∂{cl,v,n,mtt}` jets the estimator seeds were otherwise only exercised by an uncommitted
/// benchmark.) Tier-2: returns after a handful of iterations with a finite OFV, not convergence.
#[test]
fn transit_short_fit_drives_analytic_sens() {
    let (an_src, _) = build_pair(false, false);
    let model = parse_full_model(&an_src).unwrap().model;
    let obs_t = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let base = population(vec![bolus(0.0, 100.0)], obs_t.clone());
    let preds = predict(&model, &base, &model.default_params).unwrap();
    let n = obs_t.len();
    let subjects: Vec<_> = [0.9_f64, 1.0, 1.1]
        .into_iter()
        .enumerate()
        .map(|(i, fac)| {
            let mut s = common::subject(
                &format!("{}", i + 1),
                vec![bolus(0.0, 100.0)],
                obs_t.clone(),
                vec![0.0; n],
                vec![2; n],
            );
            s.observations = preds.iter().map(|p| (p.pred * fac).max(1e-6)).collect();
            s
        })
        .collect();
    let pop = Population { subjects, ..base };
    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceI;
    opts.outer_maxiter = 2;
    opts.run_covariance_step = false;
    let r = fit(&model, &pop, &model.default_params, &opts)
        .expect("short transit FOCEI fit should return Ok");
    assert!(r.ofv.is_finite(), "transit fit OFV not finite: {}", r.ofv);
}

/// `predict()` on a closed-form transit model with an `SS=1` dose no longer panics — it
/// reroutes to the ODE twin (#719) and returns finite steady-state predictions. (The
/// still-unsupported configurations — infusion, non-depot dose — keep panicking via
/// `assert_transit_support`; see `transit_infusion_dose_rejected`.)
#[test]
fn transit_ss_dose_predicts_via_ode_twin() {
    let (an_src, _) = build_pair(false, false);
    let model = parse_full_model(&an_src).unwrap().model;
    let ss = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0); // SS dose
    let pop = population(vec![ss], vec![1.0, 4.0, 8.0]);
    let preds = predict(&model, &pop, &model.default_params).unwrap();
    assert_eq!(preds.len(), 3);
    assert!(
        preds.iter().all(|p| p.pred.is_finite() && p.pred > 0.0),
        "SS predictions should be finite & positive: {preds:?}"
    );
}

/// Committed benchmark (slow): the analytic `pk one_cpt_transit` and the ODE `transit()`
/// forcing must converge to the **same** estimates on identical simulated data — a
/// fit-level equivalence stronger than the fixed-parameter OFV check, and the permanent
/// record of the speed-up (#386). Runtimes are logged for the nightly record; the analytic
/// path is the fast one (~28× locally at 50×12). Gated out of the per-PR job.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn transit_analytic_vs_ode_fit_benchmark() {
    use ferx_core::simulate_with_seed;
    use std::time::Instant;
    let (an_src, ode_src) = build_pair(false, false);
    let an = parse_full_model(&an_src).unwrap().model;
    let ode = parse_full_model(&ode_src).unwrap().model;
    let obs_t = vec![0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0];
    let n = obs_t.len();
    let subjects: Vec<_> = (1..=30)
        .map(|i| {
            common::subject(
                &format!("{i}"),
                vec![bolus(0.0, 100.0)],
                obs_t.clone(),
                vec![0.0; n],
                vec![2; n],
            )
        })
        .collect();
    let mut pop = Population { subjects, ..population(vec![bolus(0.0, 100.0)], obs_t.clone()) };
    let sims = simulate_with_seed(&ode, &pop, &ode.default_params, 1, 12345).unwrap();
    for s in pop.subjects.iter_mut() {
        s.observations = sims
            .iter()
            .filter(|x| x.id == s.id)
            .map(|x| x.outcome.continuous_value().max(1e-6))
            .collect();
    }
    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceI;
    opts.run_covariance_step = false;
    let t = Instant::now();
    let ra = fit(&an, &pop, &an.default_params, &opts).expect("analytic transit fit ok");
    let ta = t.elapsed();
    let t = Instant::now();
    let ro = fit(&ode, &pop, &ode.default_params, &opts).expect("ode transit fit ok");
    let to = t.elapsed();
    eprintln!(
        "[transit fit benchmark] analytic {:.2?} OFV={:.3} | ODE {:.2?} OFV={:.3} | speedup {:.1}x",
        ta,
        ra.ofv,
        to,
        ro.ofv,
        to.as_secs_f64() / ta.as_secs_f64().max(1e-9)
    );
    assert!(
        (ra.ofv - ro.ofv).abs() < 0.1,
        "fit OFV mismatch: analytic {} vs ODE {}",
        ra.ofv,
        ro.ofv
    );
    for (a, b) in ra.theta.iter().zip(&ro.theta) {
        assert!(
            (a - b).abs() / b.abs().max(1.0) < 5e-3,
            "fit theta mismatch: analytic {a} vs ODE {b}"
        );
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Two-compartment analytic transit — `pk two_cpt_transit` (#386 PR D). Same
// equivalence contract as the 1-cpt block above: the bi-exponential closed form
// (`convolve_2cpt`) must match a numerical ODE with the same Savic transit forcing
// into central on a 2-cpt disposition, transitively NONMEM-anchored via that ODE.
// ════════════════════════════════════════════════════════════════════════════

/// Build the (analytic, ODE) `.ferx` pair for a 2-cpt transit model. Params are
/// chosen absorption-rate-limited (`α < KTR`) so the tilting closed form converges.
fn build_pair_2cpt(lag: bool, fbio: bool) -> (String, String) {
    let mut thetas = String::from(
        "  theta TVCL(0.13, 0.001, 10.0)\n  \
         theta TVV1(8.0, 0.1, 500.0)\n  \
         theta TVQ(0.5, 0.001, 50.0)\n  \
         theta TVV2(4.0, 0.1, 500.0)\n  \
         theta TVNTR(3.0, 0.0, 20.0)\n  \
         theta TVMTT(1.5, 0.05, 50.0)\n",
    );
    let mut indiv = String::from(
        "  CL = TVCL * exp(ETA_CL)\n  V1 = TVV1\n  Q = TVQ\n  V2 = TVV2\n  \
         NTR = TVNTR\n  MTT = TVMTT\n",
    );
    let mut pk_extra = String::new();
    if lag {
        thetas.push_str("  theta TVLAG(0.3, 0.0, 5.0)\n");
        indiv.push_str("  LAGTIME = TVLAG\n");
        pk_extra.push_str(", lagtime=LAGTIME");
    }
    if fbio {
        thetas.push_str("  theta TVF(0.7, 0.01, 1.0)\n");
        indiv.push_str("  F = TVF\n");
        pk_extra.push_str(", f=F");
    }
    let header = format!(
        "[parameters]\n{thetas}  omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01 (sd)\n\n\
         [individual_parameters]\n{indiv}\n"
    );
    let analytical = format!(
        "{header}[structural_model]\n  \
         pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT{pk_extra})\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let ode = format!(
        "{header}[structural_model]\n  ode(obs_cmt=central, states=[central, periph])\n\n\
         [odes]\n  \
         d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V1 + Q/V1) * central + (Q/V2) * periph\n  \
         d/dt(periph)  = (Q/V1) * central - (Q/V2) * periph\n\n\
         [scaling]\n  obs_scale = V1\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    (analytical, ode)
}

fn assert_equiv_2cpt(label: &str, lag: bool, fbio: bool, pop: &Population, rtol: f64) {
    let (an_src, ode_src) = build_pair_2cpt(lag, fbio);
    let an = parse_full_model(&an_src)
        .unwrap_or_else(|e| panic!("[{label}] analytic 2cpt transit did not parse: {e}"))
        .model;
    let ode = parse_full_model(&ode_src)
        .unwrap_or_else(|e| panic!("[{label}] ODE 2cpt transit did not parse: {e}"))
        .model;
    let pa = predict(&an, pop, &an.default_params).unwrap();
    let po = predict(&ode, pop, &ode.default_params).unwrap();
    assert_eq!(pa.len(), po.len(), "[{label}] prediction count mismatch");
    assert!(!pa.is_empty(), "[{label}] produced no predictions");
    for (x, y) in pa.iter().zip(po.iter()) {
        let tol = ATOL + rtol * x.pred.abs();
        assert!(
            (x.pred - y.pred).abs() <= tol,
            "[{label}] t={:.3}: analytic PRED {:.6} vs ODE PRED {:.6} (|diff| {:.2e} > tol {:.2e})",
            x.time,
            x.pred,
            y.pred,
            (x.pred - y.pred).abs(),
            tol
        );
    }
}

#[test]
fn two_cpt_transit_single_dose_matches_ode() {
    let pop = population(vec![bolus(0.0, 100.0)], vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
    assert_equiv_2cpt("2cpt single", false, false, &pop, RTOL);
}

#[test]
fn two_cpt_transit_multidose_matches_ode() {
    let pop = population(
        vec![bolus(0.0, 100.0), bolus(12.0, 100.0), bolus(24.0, 100.0)],
        vec![1.0, 4.0, 8.0, 13.0, 16.0, 25.0, 30.0, 36.0],
    );
    assert_equiv_2cpt("2cpt multidose", false, false, &pop, ACCUM_RTOL);
}

#[test]
fn two_cpt_transit_with_lagtime_matches_ode() {
    let pop = population(vec![bolus(0.0, 100.0)], vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
    assert_equiv_2cpt("2cpt lagtime", true, false, &pop, RTOL);
}

#[test]
fn two_cpt_transit_with_bioavailability_matches_ode() {
    let pop = population(vec![bolus(0.0, 100.0)], vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
    assert_equiv_2cpt("2cpt fbio", false, true, &pop, RTOL);
}

/// Fixed-parameter population OFV at several eta values — drives the analytic
/// **sensitivity** path (the `two_cpt_transit` closed form as the adjoint records it, the
/// exact `∂f/∂{cl,v1,q,v2,n,mtt,η}` jets), the 2-cpt counterpart of `transit_ofv_matches_ode`.
/// Regression (2-cpt asymmetry): a `two_cpt_transit` model with a mid-profile `TIME`
/// switch used to be **rejected** — the ODE-equivalent desugar was 1-cpt only — while
/// the identical 1-cpt model transparently rerouted (cf.
/// `transit_time_desugar_matches_hand_written_ode`). It now carries a 2-cpt ODE twin
/// (`central` + `periph`) that predict() / the gradient route TIME/TV-cov subjects to,
/// matching a hand-written 2-cpt transit ODE.
#[test]
fn two_cpt_transit_time_desugar_matches_hand_written_ode() {
    let header = "\
[parameters]
  theta TVCL(0.13, 0.001, 10.0)
  theta TVCL_LATE(0.30, 0.001, 10.0)
  theta TVV1(8.0, 0.1, 500.0)
  theta TVQ(0.5, 0.001, 50.0)
  theta TVV2(4.0, 0.1, 500.0)
  theta TVNTR(3.0, 0.0, 20.0)
  theta TVMTT(1.5, 0.05, 50.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.01 (sd)

[individual_parameters]
  if (TIME > 6.0) {
    CL = TVCL_LATE * exp(ETA_CL)
  } else {
    CL = TVCL * exp(ETA_CL)
  }
  V1 = TVV1
  Q = TVQ
  V2 = TVV2
  NTR = TVNTR
  MTT = TVMTT
";
    let shorthand = format!(
        "{header}\n[structural_model]\n  pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let hand_ode = format!(
        "{header}\n[structural_model]\n  ode(obs_cmt=central, states=[central, periph])\n\n\
         [odes]\n  \
         d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V1 + Q/V1) * central + (Q/V2) * periph\n  \
         d/dt(periph)  = (Q/V1) * central - (Q/V2) * periph\n\n\
         [scaling]\n  obs_scale = V1\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let sh = parse_full_model(&shorthand)
        .expect("2-cpt transit + TIME parses (was rejected before the twin existed)")
        .model;
    let hd = parse_full_model(&hand_ode).expect("hand 2-cpt ODE parses").model;
    assert!(
        sh.ode_spec.is_none() && sh.absorption_ode_equivalent.is_some(),
        "2-cpt transit + TIME shorthand must carry an ODE equivalent (primary stays closed-form)"
    );
    let pop = population(vec![bolus(0.0, 100.0)], vec![0.5, 2.0, 4.0, 5.9, 6.1, 8.0, 12.0, 24.0]);
    let ps = predict(&sh, &pop, &sh.default_params).unwrap();
    let ph = predict(&hd, &pop, &hd.default_params).unwrap();
    assert_eq!(ps.len(), ph.len());
    assert!(!ps.is_empty());
    for (x, y) in ps.iter().zip(ph.iter()) {
        assert!(
            (x.pred - y.pred).abs() <= 1e-9 + 1e-9 * x.pred.abs(),
            "t={:.3}: desugared {:.6} vs hand ODE {:.6}",
            x.time,
            x.pred,
            y.pred
        );
    }
    assert!(
        ps.iter().any(|p| p.time > 6.0) && ps.iter().any(|p| p.time < 6.0),
        "observations must straddle the TIME switch"
    );
}

#[test]
fn two_cpt_transit_ofv_matches_ode() {
    use ferx_core::stats::likelihood::individual_nll;
    use ferx_core::CompiledModel;
    const OFV_RTOL: f64 = 2e-3;
    let obs_t = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let (an_src, ode_src) = build_pair_2cpt(false, false);
    let an = parse_full_model(&an_src).unwrap().model;
    let ode = parse_full_model(&ode_src).unwrap().model;
    let dose = || vec![bolus(0.0, 100.0)];
    let base = population(dose(), obs_t.clone());
    let preds = predict(&an, &base, &an.default_params).unwrap();
    let n = obs_t.len();
    let mut subjects = Vec::new();
    for (i, fac) in [0.85_f64, 1.0, 1.15].into_iter().enumerate() {
        let mut s =
            common::subject(&format!("{}", i + 1), dose(), obs_t.clone(), vec![0.0; n], vec![2; n]);
        s.observations = preds.iter().map(|p| (p.pred * fac).max(1e-6)).collect();
        subjects.push(s);
    }
    let pop = Population { subjects, ..base };
    let pop_nll = |m: &CompiledModel, eta: f64| -> f64 {
        let p = &m.default_params;
        pop.subjects
            .iter()
            .map(|s| individual_nll(m, s, &p.theta, &[eta], &p.omega, &p.sigma.values))
            .sum::<f64>()
    };
    for eta in [0.0, 0.3, -0.3] {
        let a = pop_nll(&an, eta);
        let o = pop_nll(&ode, eta);
        let rel = (a - o).abs() / a.abs().max(1.0);
        assert!(
            rel <= OFV_RTOL,
            "2cpt transit OFV mismatch at eta={eta}: analytic {a:.6} vs ODE {o:.6} (rel {rel:.2e})"
        );
    }
}

/// Short FOCEI fit (a couple of outer iterations) — drives the 2-cpt analytic
/// gradient end-to-end (the adjoint recording `two_cpt_transit_conc_g`; before
/// #2093 the forward provider's `run_obs_grad` two_cpt_transit branch). Tier-2: returns with a finite OFV, not convergence.
#[test]
fn two_cpt_transit_short_fit_drives_analytic_sens() {
    let (an_src, _) = build_pair_2cpt(false, false);
    let model = parse_full_model(&an_src).unwrap().model;
    let obs_t = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let base = population(vec![bolus(0.0, 100.0)], obs_t.clone());
    let preds = predict(&model, &base, &model.default_params).unwrap();
    let n = obs_t.len();
    let subjects: Vec<_> = [0.9_f64, 1.0, 1.1]
        .into_iter()
        .enumerate()
        .map(|(i, fac)| {
            let mut s = common::subject(
                &format!("{}", i + 1),
                vec![bolus(0.0, 100.0)],
                obs_t.clone(),
                vec![0.0; n],
                vec![2; n],
            );
            s.observations = preds.iter().map(|p| (p.pred * fac).max(1e-6)).collect();
            s
        })
        .collect();
    let pop = Population { subjects, ..base };
    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceI;
    opts.outer_maxiter = 2;
    opts.run_covariance_step = false;
    let r = fit(&model, &pop, &model.default_params, &opts)
        .expect("short 2cpt transit FOCEI fit should return Ok");
    assert!(r.ofv.is_finite(), "2cpt transit fit OFV not finite: {}", r.ofv);
}

/// Two-compartment closed-form transit with an `SS=1` dose reroutes to its 2-cpt ODE twin
/// (#719) and matches it at steady state — the 2-cpt disposition carryover across intervals
/// is handled by the same pulse-train equilibration as the 1-cpt case.
#[test]
fn two_cpt_transit_steady_state_matches_ode() {
    let ss = DoseEvent::new(0.0, 100.0, 1, 0.0, true, 12.0);
    let pop = population(vec![ss], vec![1.0, 4.0, 8.0, 11.5]);
    assert_equiv_2cpt("2cpt ss", false, false, &pop, ACCUM_RTOL);
}

/// T9 (#3258): a 2-cpt transit model in the flip-flop regime (fast macro-rate `α ≥ KTR`) at
/// its typical values raises no flip-flop diagnostic — its closed form serves that regime —
/// while the inverse-Gaussian model with the same disposition past its own abscissa still
/// raises `W_IG_FLIP_FLOP` (the discriminator and its negative). A huge MTT (→ tiny
/// `KTR = (n+1)/mtt`) pushes the typical disposition into the regime. Dies when the transit
/// arm of `absorption_flip_flop_at` or the transit `W_TRANSIT_FLIP_FLOP` branch is restored
/// (first assertion), or when the IG warning is dropped with it (second).
#[test]
fn two_cpt_transit_flip_flop_does_not_warn_but_ig_still_does() {
    use ferx_core::api::check_model_data_warnings;
    let (an_src, _) = build_pair_2cpt(false, false);
    let ig_src = an_src.replace("  MTT = TVMTT\n", "  MTT = TVMTT\n  CV2 = 0.5\n").replace(
        "pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT)",
        "pk two_cpt_ig(cl=CL, v1=V1, q=Q, v2=V2, mat=MTT, cv2=CV2)",
    );
    let pop = population(vec![bolus(0.0, 100.0)], vec![1.0, 4.0, 8.0]);
    for (family, src) in [("transit", &an_src), ("ig", &ig_src)] {
        let mut model = parse_full_model(src).expect("parses").model;
        let mtt_i =
            model.default_params.theta_names.iter().position(|n| n == "TVMTT").expect("TVMTT");
        // KTR = 4/50 = 0.08 and IG's 1/(2·50·0.5) = 0.02, both < α ≈ 0.19.
        model.default_params.theta[mtt_i] = 50.0;
        let diags = check_model_data_warnings(&model, &pop, &model.default_params);
        let flip: Vec<_> = diags.iter().filter(|d| d.message.contains("flip-flop")).collect();
        if family == "transit" {
            assert!(flip.is_empty(), "transit has no flip-flop diagnostic, got: {flip:?}");
        } else {
            assert!(
                flip.len() == 1 && flip[0].code == "W_IG_FLIP_FLOP",
                "the IG model past its abscissa still warns: {diags:?}"
            );
            assert!(!flip[0].message.contains("transit"), "{}", flip[0].message);
        }
    }
}

/// 2-cpt flip-flop (`α ≥ KTR`): like [`transit_flip_flop_closed_form_matches_ode_and_nonmem`]
/// but for the 2-cpt closed form. A huge MTT (→ tiny KTR) puts the typical profile in the
/// flip-flop regime; the closed form serves it (#3258) and predicts the hand-written ODE's
/// non-zero profile, not the clamped 0 it used to.
#[test]
fn two_cpt_transit_flip_flop_closed_form_matches_ode() {
    let (an_src, ode_src) = build_pair_2cpt(false, false);
    let mut an = parse_full_model(&an_src).expect("2-cpt transit parses").model;
    let mut ode = parse_full_model(&ode_src).expect("2-cpt ODE parses").model;
    // MTT = 50 ⇒ KTR = (n+1)/mtt = 0.08 < α ≈ 0.19 (flip-flop), on both models.
    for m in [&mut an, &mut ode] {
        let i = m.default_params.theta_names.iter().position(|n| n == "TVMTT").expect("has TVMTT");
        m.default_params.theta[i] = 50.0;
    }
    assert!(
        an.ode_spec.is_none() && an.absorption_ode_equivalent.is_some(),
        "2-cpt flip-flop shorthand keeps a closed-form primary + an ODE twin"
    );
    assert!(
        ferx_core::pk::compute_predictions_with_tv(
            &an,
            &population(vec![bolus(0.0, 100.0)], vec![2.0]).subjects[0],
            &an.default_params.theta,
            &[0.0],
        )[0] > 0.0,
        "the closed form itself serves the flip-flop regime"
    );

    let pop = population(vec![bolus(0.0, 100.0)], vec![2.0, 8.0, 24.0, 48.0, 96.0, 168.0]);
    let pa = predict(&an, &pop, &an.default_params).unwrap();
    let po = predict(&ode, &pop, &ode.default_params).unwrap();
    assert_eq!(pa.len(), po.len());
    for (x, y) in pa.iter().zip(po.iter()) {
        assert!(
            (x.pred - y.pred).abs() <= ATOL + ACCUM_RTOL * x.pred.abs(),
            "t={:.3}: 2-cpt flip-flop shorthand {:.6} vs hand ODE {:.6}",
            x.time,
            x.pred,
            y.pred
        );
    }
    assert!(
        pa.iter().all(|p| p.pred.is_finite()) && pa.iter().any(|p| p.pred > 0.1),
        "2-cpt flip-flop predictions must be non-zero (the closed form used to clamp to 0)"
    );
}

/// A flip-flop transit model made twin-less by a user `[scaling]` block (or `[odes]` /
/// `[initial_conditions]`) has no ODE twin, and needs none: its closed form serves the
/// flip-flop regime (#3258). It used to be refused at every entry point (`E_TRANSIT_FLIP_FLOP`,
/// #776); now `fit()`, `predict()` and `simulate()` all run, the predictions are the
/// closed form's non-zero profile, and no flip-flop diagnostic fires. Dies when the twin-less
/// refusal or the 1-cpt clamp is restored.
#[test]
fn transit_flip_flop_without_twin_fits_predicts_and_simulates() {
    // ke = CL/V = 0.5 ≥ KTR = 4/20 = 0.2 (flip-flop); the [scaling] block declines the desugar.
    let model = parse_full_model(TWIN_LESS_FLIP_FLOP_SRC).expect("[scaling] transit parses").model;
    assert!(
        model.absorption_ode_equivalent.is_none(),
        "a [scaling] transit model has no ODE twin (the desugar declines it)"
    );
    // The inert `obs_scale = 1` must not double-scale the closed form (no #712 warning).
    assert!(
        !model.parse_warnings.iter().any(|w| w.contains("divides by")),
        "twin-less fixture must not emit the obs_scale double-scale warning: {:?}",
        model.parse_warnings
    );
    let pop = population(vec![bolus(0.0, 100.0)], vec![1.0, 4.0, 12.0]);
    let preds = predict(&model, &pop, &model.default_params).expect("predict() serves it");
    assert!(preds.iter().all(|p| p.pred > 0.0 && p.pred.is_finite()), "{preds:?}");
    ferx_core::simulate_with_seed(&model, &pop, &model.default_params, 1, 42)
        .expect("simulate_with_seed() serves it");
    let opts = FitOptions { outer_maxiter: 2, ..FitOptions::default() };
    fit(&model, &pop, &model.default_params, &opts).expect("fit() serves it");
    let diags = ferx_core::api::check_model_data_warnings(&model, &pop, &model.default_params);
    assert!(
        !diags.iter().any(|d| d.message.contains("flip-flop")),
        "no flip-flop diagnostic for transit: {diags:?}"
    );
}

/// #735: a FLIP-FLOP transit model carrying `lagtime=` and `f=` now auto-routes to its
/// ODE twin (instead of being rejected) and predicts identically to the hand-written ODE
/// `transit()` reference carrying the same lag/F — proving the twin applies both. Params
/// named `LAGTIME`/`F` self-route in the ODE (their lowercased names are the canonical
/// slot names), so this pins the allowlist change + twin build.
#[test]
fn transit_flipflop_lag_f_autoroutes_and_matches_twin() {
    // Flip-flop: ke = CL/V = 2.0/4.0 = 0.5 ≥ KTR = (3+1)/20 = 0.2 (closed form clamps to 0).
    let header = "\
[parameters]
  theta TVCL(2.0, 0.001, 50.0)
  theta TVV(4.0, 0.1, 500.0)
  theta TVNTR(3.0, 0.0, 20.0)
  theta TVMTT(20.0, 0.05, 200.0)
  theta TVLAG(0.5, 0.0, 5.0)
  theta TVF(0.7, 0.01, 1.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.01 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  NTR = TVNTR
  MTT = TVMTT
  LAGTIME = TVLAG
  F = TVF
";
    let an_src = format!(
        "{header}\n[structural_model]\n  \
         pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT, lagtime=LAGTIME, f=F)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let ode_src = format!(
        "{header}\n[structural_model]\n  ode(obs_cmt=central, states=[central])\n\n\
         [odes]\n  d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V) * central\n\n\
         [scaling]\n  obs_scale = V\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let an = parse_full_model(&an_src).expect("analytic parses").model;
    assert!(
        an.absorption_ode_equivalent.is_some(),
        "a flip-flop lag/f transit closed form must now auto-route to an ODE twin (#735)"
    );
    let ode = parse_full_model(&ode_src).expect("ODE parses").model;
    let pop = population(vec![bolus(0.0, 100.0)], vec![1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
    let pa = predict(&an, &pop, &an.default_params).unwrap();
    let po = predict(&ode, &pop, &ode.default_params).unwrap();
    assert_eq!(pa.len(), po.len());
    assert!(
        pa.iter().map(|p| p.pred).fold(0.0_f64, f64::max) > 0.01,
        "the twin must produce a non-zero profile (not the closed form's flip-flop clamp)"
    );
    for (x, y) in pa.iter().zip(po.iter()) {
        assert!(
            (x.pred - y.pred).abs() <= ATOL + ACCUM_RTOL * x.pred.abs(),
            "t={:.3}: analytic(twin) {:.6} vs hand ODE {:.6}",
            x.time,
            x.pred,
            y.pred
        );
    }
}

/// #735: the alias path — a non-canonically-named mapping (`lagtime=LAG`, `f=FBIO`) must
/// route into the twin's reserved slots via the emitted `lagtime = LAG` / `f = FBIO` alias
/// lines, so it predicts identically to the same flip-flop model whose params ARE named
/// canonically (`LAGTIME`/`F`, which self-route). If the alias were missing, LAG/FBIO would
/// not reach the F/lagtime slots and the profiles would diverge.
#[test]
fn transit_flipflop_noncanonical_lag_f_alias_matches_canonical() {
    let mk = |lag_name: &str, f_name: &str| {
        format!(
            "[parameters]\n  \
             theta TVCL(2.0, 0.001, 50.0)\n  theta TVV(4.0, 0.1, 500.0)\n  \
             theta TVNTR(3.0, 0.0, 20.0)\n  theta TVMTT(20.0, 0.05, 200.0)\n  \
             theta TVLAG(0.5, 0.0, 5.0)\n  theta TVF(0.7, 0.01, 1.0)\n  \
             omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01 (sd)\n\n\
             [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  \
             NTR = TVNTR\n  MTT = TVMTT\n  {lag_name} = TVLAG\n  {f_name} = TVF\n\n\
             [structural_model]\n  \
             pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT, lagtime={lag_name}, f={f_name})\n\n\
             [error_model]\n  DV ~ proportional(PROP)\n"
        )
    };
    let canonical = parse_full_model(&mk("LAGTIME", "F")).expect("canonical parses").model;
    let aliased = parse_full_model(&mk("LAG", "FBIO")).expect("aliased parses").model;
    assert!(aliased.absorption_ode_equivalent.is_some());
    let pop = population(vec![bolus(0.0, 100.0)], vec![1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
    let pc = predict(&canonical, &pop, &canonical.default_params).unwrap();
    let pl = predict(&aliased, &pop, &aliased.default_params).unwrap();
    assert_eq!(pc.len(), pl.len());
    assert!(pc.iter().map(|p| p.pred).fold(0.0_f64, f64::max) > 0.01);
    for (x, y) in pc.iter().zip(pl.iter()) {
        assert!(
            (x.pred - y.pred).abs() <= ATOL + ACCUM_RTOL * x.pred.abs(),
            "t={:.3}: canonical-name {:.6} vs aliased-name {:.6} — alias failed to route lag/f",
            x.time,
            x.pred,
            y.pred
        );
    }
}

/// #735 silent-divergence guard: a transit model binding a disposition role to a param whose
/// name shadows a reserved F/lagtime slot (`mtt=ALAG`) declines the ODE twin — the twin would
/// otherwise route `ALAG` to the lagtime slot (`ode_param_slots`) and apply a lag the closed
/// form never did. It stays closed-form (matching the closed form, which reads `ALAG` as MTT).
#[test]
fn transit_reserved_name_shadow_declines_twin() {
    let src = "\
[parameters]\n  theta TVCL(2.0, 0.001, 50.0)\n  theta TVV(4.0, 0.1, 500.0)\n  \
theta TVNTR(3.0, 0.0, 20.0)\n  theta TVMTT(20.0, 0.05, 200.0)\n  \
omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01 (sd)\n\n\
[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  NTR = TVNTR\n  \
ALAG = TVMTT\n\n\
[structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=ALAG)\n\n\
[error_model]\n  DV ~ proportional(PROP)\n";
    let model = parse_full_model(src).expect("parses").model;
    assert!(
        model.absorption_ode_equivalent.is_none(),
        "a param named ALAG bound to a disposition role must decline the twin (shadow guard)"
    );
}

/// #735 shadow guard, **cross-role** case: the `f=` mapping's param is *named* `LAGTIME`, so in
/// the ODE twin it name-routes to the *lagtime* slot (`ode_param_slots`) — applying a lag the
/// closed form never did — in addition to the `f = LAGTIME` alias. The intended-mapping
/// exemption is per-slot, so this declines the twin too (it is not the `lagtime=` mapping).
#[test]
fn transit_cross_role_shadow_declines_twin() {
    let src = "\
[parameters]\n  theta TVCL(2.0, 0.001, 50.0)\n  theta TVV(4.0, 0.1, 500.0)\n  \
theta TVNTR(3.0, 0.0, 20.0)\n  theta TVMTT(20.0, 0.05, 200.0)\n  theta TVF(0.7, 0.01, 1.0)\n  \
omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01 (sd)\n\n\
[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  NTR = TVNTR\n  MTT = TVMTT\n  \
LAGTIME = TVF\n\n\
[structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT, f=LAGTIME)\n\n\
[error_model]\n  DV ~ proportional(PROP)\n";
    let model = parse_full_model(src).expect("parses").model;
    assert!(
        model.absorption_ode_equivalent.is_none(),
        "an `f=` param named LAGTIME shadows the lagtime slot — the twin must be declined"
    );
}

/// #735 collision guard (regression): a `f=` value that is an individual parameter whose *name*
/// routes to an already-taken *disposition* slot (`f=V1`, where `V1` name-routes to the V slot
/// held by `v=V`) is not a reserved-name shadow, so the shadow guard passes it — but the
/// generated twin's `ode_param_slots` rejects the duplicate V slot. Before the collision guard
/// the twin was built (`is_some`) and `predict`/`fit`/`simulate` PANICKED in
/// `get_or_build().expect(...)`. It must decline the twin (`is_none`) — named by this guard,
/// so it never reaches #1008's generic build-failure decline.
#[test]
fn transit_flipflop_f_param_named_disposition_slot_declines_twin() {
    // Flip-flop: ke = CL/V = 2.0/4.0 = 0.5 ≥ KTR = (3+1)/20 = 0.2.
    let src = "\
[parameters]\n  theta TVCL(2.0, 0.001, 50.0)\n  theta TVV(4.0, 0.1, 500.0)\n  \
theta TVNTR(3.0, 0.0, 20.0)\n  theta TVMTT(20.0, 0.05, 200.0)\n  theta TVF(0.7, 0.01, 1.0)\n  \
omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01 (sd)\n\n\
[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  NTR = TVNTR\n  MTT = TVMTT\n  \
V1 = TVF\n\n\
[structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT, f=V1)\n\n\
[error_model]\n  DV ~ proportional(PROP)\n";
    let model = parse_full_model(src).expect("parses").model;
    assert!(
        model.absorption_ode_equivalent.is_none(),
        "an `f=` param named `V1` collides with the twin's V disposition slot — the twin must be \
         declined (not built into a source that panics in ode_param_slots)"
    );
}

/// #735 collision guard: the declined-twin flip-flop `f=V1` model predicts, NOT the internal
/// "same PK slot" build panic it hit before the guard. It used to reach the twin-less flip-flop
/// refusal; since #3258 the closed form serves flip-flop, so `predict()` returns its profile:
/// `F = 0.7` times the same model without `f`.
#[test]
fn transit_flipflop_f_param_named_disposition_slot_predicts_in_closed_form() {
    let src = "\
[parameters]\n  theta TVCL(2.0, 0.001, 50.0)\n  theta TVV(4.0, 0.1, 500.0)\n  \
theta TVNTR(3.0, 0.0, 20.0)\n  theta TVMTT(20.0, 0.05, 200.0)\n  theta TVF(0.7, 0.01, 1.0)\n  \
omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01 (sd)\n\n\
[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  NTR = TVNTR\n  MTT = TVMTT\n  \
V1 = TVF\n\n\
[structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT, f=V1)\n\n\
[error_model]\n  DV ~ proportional(PROP)\n";
    let model = parse_full_model(src).expect("parses").model;
    let pop = population(vec![bolus(0.0, 100.0)], vec![1.0, 4.0, 12.0]);
    let got = predict(&model, &pop, &model.default_params).expect("predict() serves it");
    let no_f = parse_full_model(&src.replace(", f=V1)", ")")).expect("parses").model;
    let want = predict(&no_f, &pop, &no_f.default_params).expect("predict() serves it");
    for (g, w) in got.iter().zip(&want) {
        assert!(w.pred > 0.0 && (g.pred - 0.7 * w.pred).abs() <= 1e-12 * w.pred, "{g:?} vs {w:?}");
    }
}

/// #735 shadow guard, **stray reserved-name** case (exercises the `f` arm's decline branch): an
/// individual parameter literally named `F` bound to a *disposition* role (`n=F`, not the `f=`
/// mapping) would name-route to the F/bioavailability slot in the ODE twin — applying an F the
/// closed form (which reads it as the transit count) never did. The guard declines the twin.
#[test]
fn transit_stray_f_named_param_declines_twin() {
    let src = "\
[parameters]\n  theta TVCL(2.0, 0.001, 50.0)\n  theta TVV(4.0, 0.1, 500.0)\n  \
theta TVNTR(3.0, 0.0, 20.0)\n  theta TVMTT(20.0, 0.05, 200.0)\n  \
omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01 (sd)\n\n\
[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV\n  F = TVNTR\n  MTT = TVMTT\n\n\
[structural_model]\n  pk one_cpt_transit(cl=CL, v=V, n=F, mtt=MTT)\n\n\
[error_model]\n  DV ~ proportional(PROP)\n";
    let model = parse_full_model(src).expect("parses").model;
    assert!(
        model.absorption_ode_equivalent.is_none(),
        "a param literally named `F` bound to the n= role must decline the twin (shadow guard `f` arm)"
    );
}

/// A twin-less `one_cpt_transit` whose typical parameters put `ke = CL/V` at or above the
/// transit rate `KTR = (n+1)/mtt` — the flip-flop regime the closed form cannot serve, made
/// twin-less by a user `[scaling]` block that declines the ODE-twin desugar (#776; the
/// `lagtime=` form now auto-routes instead, #735). `obs_scale = 1` is an inert identity divisor
/// (using `V` would double-scale the closed form's built-in concentration and warn, #712).
const TWIN_LESS_FLIP_FLOP_SRC: &str = "\
[parameters]
  theta TVCL(2.0, 0.001, 50.0)
  theta TVV(4.0, 0.1, 500.0)
  theta TVNTR(3.0, 0.0, 20.0)
  theta TVMTT(20.0, 0.05, 200.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.01 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  NTR = TVNTR
  MTT = TVMTT

[structural_model]
  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)

[scaling]
  obs_scale = 1

[error_model]
  DV ~ proportional(PROP)
";

/// The reset guard also covers the 2-cpt model, naming it (#634 review finding 1).
#[test]
fn two_cpt_transit_reset_rejected() {
    let (an_src, _) = build_pair_2cpt(false, false);
    let model = parse_full_model(&an_src).expect("parses").model;
    let mut pop = population(vec![bolus(0.0, 100.0)], vec![1.0, 4.0]);
    pop.subjects[0].reset_times = vec![2.0];
    let e = fit(&model, &pop, &model.default_params, &FitOptions::default())
        .expect_err("2cpt transit + system reset should be rejected")
        .to_string();
    assert!(
        e.contains("two_cpt_transit") && e.contains("reset"),
        "expected a two_cpt_transit reset-rejection message, got: {e}"
    );
}

/// A non-depot (`CMT≠1`) dose is rejected on the 2-cpt transit closed form. The closed
/// form transits every dose into central ignoring `dose.cmt`, while the ODE twin honours
/// it — a `CMT=2` dose there falls to the direct-bolus branch and lands in `periph`, so the
/// two paths would silently disagree (plausible-but-wrong, unlike the 1-cpt twin which
/// drops it). The shared `check_transit_support` guard rejects it up front, naming the model.
#[test]
fn two_cpt_transit_non_depot_dose_rejected() {
    let (an_src, _) = build_pair_2cpt(false, false);
    let model = parse_full_model(&an_src).expect("parses").model;
    let central_dose = DoseEvent::new(0.0, 100.0, 2, 0.0, false, 0.0); // CMT=2, plain bolus
    let pop = population(vec![central_dose], vec![1.0, 4.0, 8.0]);
    let e = fit(&model, &pop, &model.default_params, &FitOptions::default())
        .expect_err("2cpt transit + non-depot (CMT=2) dose should be rejected")
        .to_string();
    assert!(
        e.contains("two_cpt_transit") && e.contains("non-depot") && e.contains("CMT=2"),
        "expected a two_cpt_transit non-depot-dose rejection message, got: {e}"
    );
}

/// Build the (analytic, ODE) `.ferx` pair for a **2-cpt** transit model carrying IOV on CL
/// (`KAPPA_CL`) — the 2-cpt counterpart of `build_iov_pair`.
fn build_iov_pair_2cpt() -> (String, String) {
    let header = "[parameters]\n  \
        theta TVCL(0.13, 0.001, 10.0)\n  \
        theta TVV1(8.0, 0.1, 500.0)\n  \
        theta TVQ(0.5, 0.01, 50.0)\n  \
        theta TVV2(20.0, 0.1, 1000.0)\n  \
        theta TVNTR(3.0, 0.0, 20.0)\n  \
        theta TVMTT(1.5, 0.05, 50.0)\n  \
        omega ETA_CL ~ 0.09\n  \
        kappa KAPPA_CL ~ 0.04\n  \
        sigma PROP ~ 0.01 (sd)\n\n\
        [individual_parameters]\n  \
        CL = TVCL * exp(ETA_CL + KAPPA_CL)\n  V1 = TVV1\n  Q = TVQ\n  V2 = TVV2\n  \
        NTR = TVNTR\n  MTT = TVMTT\n\n";
    let analytical = format!(
        "{header}[structural_model]\n  \
         pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let ode = format!(
        "{header}[structural_model]\n  ode(obs_cmt=central, states=[central, periph])\n\n\
         [odes]\n  \
         d/dt(central) = transit(n=NTR, mtt=MTT) - (CL/V1 + Q/V1) * central + (Q/V2) * periph\n  \
         d/dt(periph) = (Q/V1) * central - (Q/V2) * periph\n\n\
         [scaling]\n  obs_scale = V1\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    (analytical, ode)
}

/// The 2-cpt analytic transit model carries IOV the same way (#719): an IOV subject routes to
/// its 2-cpt `transit()` ODE twin, which must predict identically to the hand-written 2-cpt
/// forcing model at non-zero per-occasion kappas. Replaces the pre-#719
/// `two_cpt_transit_iov_rejected`.
#[test]
fn two_cpt_transit_iov_matches_hand_written_ode_forcing() {
    let (an_src, ode_src) = build_iov_pair_2cpt();
    let an = parse_full_model(&an_src).expect("analytic 2cpt IOV transit parses").model;
    let ode = parse_full_model(&ode_src).expect("ODE 2cpt IOV transit parses").model;
    assert_eq!(an.n_kappa, 1);
    assert!(an.absorption_ode_equivalent.is_some(), "2cpt IOV transit carries an ODE twin");
    let pop = iov_subject();
    let subject = &pop.subjects[0];
    assert!(
        an.effective_for(subject).ode_spec.is_some(),
        "IOV subject routes the 2cpt closed form to its ODE twin"
    );
    let theta = &an.default_params.theta;
    let eta_bsv = [0.0];
    let kappas = [vec![0.20], vec![-0.30]];
    let pa = ferx_core::pk::predict_iov(&an, subject, theta, &eta_bsv, &kappas);
    let po = ferx_core::pk::predict_iov(&ode, subject, theta, &eta_bsv, &kappas);
    let pa0 = ferx_core::pk::predict_iov(&an, subject, theta, &eta_bsv, &[vec![0.0], vec![0.0]]);
    assert!(
        pa.iter().zip(pa0.iter()).any(|(a, b)| (a - b).abs() > 1e-6),
        "non-zero kappa should change the 2cpt IOV transit predictions"
    );
    for (i, (x, y)) in pa.iter().zip(po.iter()).enumerate() {
        let tol = ATOL + ACCUM_RTOL * x.abs();
        assert!(
            (x - y).abs() <= tol,
            "obs {i}: analytic-twin {x:.6} vs hand-written ODE {y:.6} (|diff| {:.2e} > tol {:.2e})",
            (x - y).abs(),
            tol
        );
    }
}

/// Two-compartment closed-form transit with an infusion reroutes to its 2-cpt ODE twin (#719
/// gap 2) and matches it — the 2-cpt counterpart of `transit_infusion_matches_ode`.
#[test]
fn two_cpt_transit_infusion_matches_ode() {
    let inf = DoseEvent::new(0.0, 100.0, 1, 25.0, false, 0.0); // rate 25 → 4 h window
    let pop = population(vec![inf], vec![1.0, 2.0, 4.0, 6.0, 10.0]);
    assert_equiv_2cpt("2cpt infusion", false, false, &pop, ACCUM_RTOL);
}

/// A plain `two_cpt_transit` model with time-varying covariates now **works**: the runtime
/// dispatch routes the TV-cov subject to the model's exact 2-cpt ODE `transit()` equivalent
/// (the non-`TIME` reroute leg of `effective_for`, the 2-cpt counterpart of
/// `transit_tv_covariate_now_served_by_ode_equivalent`).
#[test]
fn two_cpt_transit_tv_covariate_now_served_by_ode_equivalent() {
    let (an_src, _) = build_pair_2cpt(false, false);
    let model = parse_full_model(&an_src).expect("parses").model;
    assert!(
        model.absorption_ode_equivalent.is_some(),
        "plain 2-cpt transit carries an ODE equivalent"
    );
    let mut pop = population(vec![bolus(0.0, 100.0)], vec![1.0, 4.0]);
    // Give the subject time-varying covariates (non-empty per-observation maps).
    pop.subjects[0].obs_covariates = vec![
        std::collections::HashMap::from([("WT".to_string(), 70.0)]),
        std::collections::HashMap::from([("WT".to_string(), 72.0)]),
    ];
    assert!(pop.subjects[0].has_tv_covariates());
    // A routing check, not a convergence fit (Tier 2): the reroute serves the first
    // evaluation. One subject with two records against eight parameters has no interior
    // optimum to converge to, and a full default fit descended for minutes (#2976).
    let opts = FitOptions { outer_maxiter: 3, ..FitOptions::default() };
    fit(&model, &pop, &model.default_params, &opts)
        .expect("2cpt transit + time-varying covariates now fits via the ODE equivalent");
}

/// Committed slow benchmark: analytic `pk two_cpt_transit` and the ODE `transit()`
/// forcing on a 2-cpt disposition must converge to the **same** estimates on identical
/// simulated data (fit-level equivalence + the speed record, #386 PR D). Gated.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn two_cpt_transit_analytic_vs_ode_fit_benchmark() {
    use ferx_core::simulate_with_seed;
    use std::time::Instant;
    let (an_src, ode_src) = build_pair_2cpt(false, false);
    let an = parse_full_model(&an_src).unwrap().model;
    let ode = parse_full_model(&ode_src).unwrap().model;
    let obs_t = vec![0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0];
    let n = obs_t.len();
    let subjects: Vec<_> = (1..=30)
        .map(|i| {
            common::subject(
                &format!("{i}"),
                vec![bolus(0.0, 100.0)],
                obs_t.clone(),
                vec![0.0; n],
                vec![2; n],
            )
        })
        .collect();
    let mut pop = Population { subjects, ..population(vec![bolus(0.0, 100.0)], obs_t.clone()) };
    let sims = simulate_with_seed(&ode, &pop, &ode.default_params, 1, 12345).unwrap();
    for s in pop.subjects.iter_mut() {
        s.observations = sims
            .iter()
            .filter(|x| x.id == s.id)
            .map(|x| x.outcome.continuous_value().max(1e-6))
            .collect();
    }
    let mut opts = FitOptions::default();
    opts.method = EstimationMethod::FoceI;
    opts.run_covariance_step = false;
    let t = Instant::now();
    let ra = fit(&an, &pop, &an.default_params, &opts).expect("analytic 2cpt transit fit ok");
    let ta = t.elapsed();
    let t = Instant::now();
    let ro = fit(&ode, &pop, &ode.default_params, &opts).expect("ode 2cpt transit fit ok");
    let to = t.elapsed();
    eprintln!(
        "[2cpt transit fit benchmark] analytic {:.2?} OFV={:.3} | ODE {:.2?} OFV={:.3} | speedup {:.1}x",
        ta, ra.ofv, to, ro.ofv, to.as_secs_f64() / ta.as_secs_f64().max(1e-9)
    );
    assert!(
        (ra.ofv - ro.ofv).abs() < 0.1,
        "2cpt fit OFV mismatch: analytic {} vs ODE {}",
        ra.ofv,
        ro.ofv
    );
    for (a, b) in ra.theta.iter().zip(&ro.theta) {
        assert!(
            (a - b).abs() / b.abs().max(1.0) < 5e-3,
            "2cpt fit theta mismatch: analytic {a} vs ODE {b}"
        );
    }
}

/// `ode_template two_cpt_transit(...)` desugars to the `transit()` forcing on a
/// 2-cpt disposition (#386 PR D), so it must `predict()` identically to the analytic
/// `pk two_cpt_transit` form — covers the `ode_template` 2-cpt transit arm.
#[test]
fn two_cpt_transit_ode_template_matches_pk() {
    let header = "[parameters]\n  theta TVCL(0.13, 0.001, 10.0)\n  \
                  theta TVV1(8.0, 0.1, 500.0)\n  theta TVQ(0.5, 0.001, 50.0)\n  \
                  theta TVV2(4.0, 0.1, 500.0)\n  theta TVNTR(3.0, 0.0, 20.0)\n  \
                  theta TVMTT(1.5, 0.05, 50.0)\n  omega ETA_CL ~ 0.09\n  \
                  sigma PROP ~ 0.01 (sd)\n\n[individual_parameters]\n  \
                  CL = TVCL * exp(ETA_CL)\n  V1 = TVV1\n  Q = TVQ\n  V2 = TVV2\n  \
                  NTR = TVNTR\n  MTT = TVMTT\n\n";
    let pk_src = format!(
        "{header}[structural_model]\n  \
         pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let tmpl_src = format!(
        "{header}[structural_model]\n  \
         ode_template two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT)\n\n\
         [error_model]\n  DV ~ proportional(PROP)\n"
    );
    let pk = parse_full_model(&pk_src).expect("pk parses").model;
    let tmpl = parse_full_model(&tmpl_src).expect("ode_template parses").model;
    let pop = population(vec![bolus(0.0, 100.0)], vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
    let pp = predict(&pk, &pop, &pk.default_params).unwrap();
    let pt = predict(&tmpl, &pop, &tmpl.default_params).unwrap();
    for (x, y) in pp.iter().zip(pt.iter()) {
        let tol = ATOL + RTOL * x.pred.abs();
        assert!(
            (x.pred - y.pred).abs() <= tol,
            "t={:.2}: pk PRED {:.6} vs ode_template PRED {:.6}",
            x.time,
            x.pred,
            y.pred
        );
    }
}

/// `analytical_compartment_names` for the 2-cpt transit model — the `[derived]`
/// compartment labels (`[depot, central, peripheral]`); covers the `types.rs`
/// `TwoCptTransit` arm of that map.
#[test]
fn two_cpt_transit_compartment_names() {
    let (an_src, _) = build_pair_2cpt(false, false);
    let m = parse_full_model(&an_src).unwrap().model;
    assert_eq!(
        m.analytical_compartment_names(),
        &["depot".to_string(), "central".to_string(), "peripheral".to_string()]
    );
}
