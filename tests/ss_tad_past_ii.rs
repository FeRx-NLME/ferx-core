//! `TAD` after a lone `SS=1` dose keeps counting from that dose (#3786).
//!
//! `SS=1` puts a pulse train before the record and none after it. ferx folded the time since
//! the dose into `[0, II)` as though the train went on, and the ODE walks read that anchor only
//! at a segment start, so a sample at or after a multiple of `II` changed every later
//! prediction. Three oracles, each past `II`: the same subject with other sample times, a closed
//! form, and the steady state written out as ordinary doses.
//!
//! Tier 2: predictions only, no fit.

use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::pk::{compute_predictions_with_states, compute_predictions_with_tv};
use ferx_core::types::{CompiledModel, DoseEvent, RateMode, Subject};

const CL: f64 = 4.0;
const V: f64 = 40.0;
const C: f64 = 0.05;
/// The `SS=1` record's time, late enough for a train of ordinary doses before it.
const T0: f64 = 480.0;

fn model(method: &str, extra: &str) -> CompiledModel {
    let src = format!(
        "[parameters]\n  theta TVCL({CL}, 0.1, 50.0)\n  theta TVD1(5.0, 0.1, 24.0)\n  \
         sigma ADD ~ 0.01\n[individual_parameters]\n  CL = TVCL\n  V = {V}\n  D1 = TVD1\n{extra}\
         [structural_model]\n  ode(states=[central])\n[odes]\n  \
         d/dt(central) = -CL/V * central * (1 + {C} * TAD)\n[scaling]\n  y = central / V\n\
         [error_model]\n  DV ~ additive(ADD)\n[fit_options]\n  ode_method = {method}\n  \
         ode_reltol = 1e-9\n  ode_abstol = 1e-11\n"
    );
    parse_model_string(&src).expect("the model parses")
}

fn subject(doses: Vec<DoseEvent>, after: &[f64]) -> Subject {
    let n = after.len();
    Subject {
        id: "1".into(),
        doses,
        obs_times: after.iter().map(|t| T0 + t).collect(),
        observations: vec![1.0; n],
        obs_cmts: vec![1; n],
        cens: vec![0; n],
        occasions: vec![1; n],
        ..Default::default()
    }
}

/// Both integrations a prediction can come from: the objective's walk, and the dense solve
/// behind the reported compartment states (an amount, so over `V`).
fn both_engines(m: &CompiledModel, s: &Subject) -> [Vec<f64>; 2] {
    let theta = &m.default_params.theta;
    let (_, states) = compute_predictions_with_states(m, s, theta, &[]);
    [compute_predictions_with_tv(m, s, theta, &[]), states.iter().map(|u| u[0] / V).collect()]
}

/// Relative error, asserted below `tol`.
fn assert_close(got: f64, want: f64, tol: f64, what: &str) -> f64 {
    assert!(got.is_finite() && want > 0.0, "{what}: {got} vs {want}");
    let rel = (got - want).abs() / want;
    assert!(rel < tol, "{what}: {got} vs {want} (relative {rel:.2e})");
    rel
}

/// A lone `SS=1 II=12` bolus on every ODE method and both engines, against
/// `A(t) = (trough + D)·Φ(t)`, `Φ(s) = exp(-k(s + c·s²/2))`, on a sparse and a dense set of
/// sample times. `TAD` restarting at every `II` gives 0.0701 at 30 h, not 0.0166.
///
/// Measured: worst relative error 1.7e-6 (`rosenbrock23`), 1.5e-9 (`rk45`).
///
/// Mutation: fold the elapsed time into `[0, II)` in `dosing::tad_referent_with` and the dense
/// set fails from 13 h on.
#[test]
fn a_lone_ss_bolus_matches_the_closed_form_whatever_the_sample_times() {
    let (k, ii, amt) = (CL / V, 12.0, 100.0);
    let phi = |s: f64| (-k * (s + C * s * s / 2.0)).exp();
    let peak = amt / (1.0 - phi(ii));
    let mut worst = 0.0f64;
    for method in ["rk45", "rosenbrock23", "rodas4", "rodas5p", "vern7", "auto"] {
        let m = model(method, "");
        for times in [&[2.0, 10.0, 30.0][..], &[2.0, 10.0, 12.0, 13.0, 18.0, 24.0, 30.0]] {
            let s = subject(vec![DoseEvent::new(T0, amt, 1, 0.0, true, ii)], times);
            for (engine, got) in both_engines(&m, &s).iter().enumerate() {
                assert_eq!(got.len(), times.len());
                for (&t, &g) in times.iter().zip(got) {
                    let what = format!("{method} engine {engine}, {} samples, {t} h", times.len());
                    let gap = assert_close(g, peak * phi(t) / V, 1e-5, &what);
                    assert!(gap.is_finite(), "{what}");
                    worst = worst.max(gap);
                }
            }
        }
        eprintln!("up to {method}: worst {worst:.2e}");
    }
}

/// The steady state written out as ordinary doses, at the times where the old rule went wrong:
/// past `II` with no dose there. A bolus, one with a lag, a fixed-rate and a modeled-duration
/// infusion shorter and longer than `II`, and each with an ordinary dose 30 h later that takes
/// `TAD` over (off the grid of a 12 h `II`, so the old restart at 36 h outranked it).
///
/// Each is asserted on sparse and dense sample times. Measured: worst relative error 3.0e-10.
/// Mutation: as above; every row fails.
#[test]
fn a_lone_ss_dose_matches_the_doses_written_out() {
    let (none, lag) = ("", "  ALAG1 = 1.5\n");
    let modeled = |t, ss, ii| DoseEvent::modeled(t, 100.0, 1, ss, ii, RateMode::ModeledDuration);
    let fixed = |rate: f64| move |t, ss, ii| DoseEvent::new(t, 100.0, 1, rate, ss, ii);
    type Dose = Box<dyn Fn(f64, bool, f64) -> DoseEvent>;
    let cases: [(&str, &str, f64, Dose); 7] = [
        ("bolus", none, 12.0, Box::new(fixed(0.0))),
        ("bolus, lag", lag, 12.0, Box::new(fixed(0.0))),
        ("infusion", none, 12.0, Box::new(fixed(50.0))),
        ("infusion, lag", lag, 12.0, Box::new(fixed(50.0))),
        ("infusion longer than II", none, 4.0, Box::new(fixed(20.0))),
        ("modeled duration longer than II", none, 4.0, Box::new(modeled)),
        ("modeled duration longer than II, lag", lag, 4.0, Box::new(modeled)),
    ];
    let mut worst = 0.0f64;
    for (label, extra, ii, dose) in cases {
        let m = model("rk45", extra);
        for later in [false, true] {
            let mut ss = vec![dose(T0, true, ii)];
            let n = (T0 / ii) as usize;
            let mut train: Vec<_> = (0..=n).map(|j| dose(j as f64 * ii, false, 0.0)).collect();
            if later {
                ss.push(dose(T0 + 30.0, false, 0.0));
                train.push(dose(T0 + 30.0, false, 0.0));
            }
            for times in [
                &[1.0, 10.0, 28.0, 40.0][..],
                &[1.0, 4.0, 8.0, 10.0, 13.0, 25.0, 28.0, 36.0, 38.0, 40.0],
            ] {
                let got = both_engines(&m, &subject(ss.clone(), times));
                let want = both_engines(&m, &subject(train.clone(), times));
                for (engine, (g, w)) in got.iter().zip(&want).enumerate() {
                    for (j, t) in times.iter().enumerate() {
                        let what = format!("{label}, later dose {later}, engine {engine}, {t} h");
                        let gap = assert_close(g[j], w[j], 1e-8, &what);
                        assert!(gap.is_finite(), "{what}");
                        worst = worst.max(gap);
                    }
                }
            }
        }
    }
    eprintln!("written out: worst {worst:.2e}");
}
