//! #1920 — the state pass of a state-driven endpoint reads `$PK` per record: the dense hazard
//! pass (`ode_cumhaz_hazard`), the threshold walk behind `simulate()`'s event times
//! (`ode_solve_until_chz_threshold`) and the dual walk the objective and its gradients read
//! (`ode_states_at_g`). Each is pinned on its own, against a closed form computed outside the
//! engines, so a mutation on one side of a twin cannot hide behind the other.

use super::*;
use crate::types::{EndpointLikelihood, HazardSpec};
use std::io::Write;

/// `CL = TVCL·(1 + KT·TIME)·exp(ETA_CL)`, `V = 10`, `hazard = H0·exp(BETA·central/V)` —
/// `tests/survival_time_dependent_pk.rs`'s model.
const MODEL: &str = r"
[parameters]
  theta TVCL(1.0, FIX)
  theta TVV(10.0, FIX)
  theta TVKT(0.05, FIX)
  theta TVH0(0.02, FIX)
  theta TVBETA(0.1, FIX)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.01
[individual_parameters]
  CL   = TVCL * (1.0 + TVKT * TIME) * exp(ETA_CL)
  V    = TVV
  H0   = TVH0
  BETA = TVBETA
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  d/dt(central) = -(CL/V) * central
[scaling]
  obs_scale = V
[event_model]
  cmt    = 2
  hazard = H0 * exp(BETA * (central / V))
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_reltol = 1e-11
  ode_abstol = 1e-13
";

/// A 100 mg bolus at 0, records at 1 and 8, an exact event at 20.
const DATA: &str = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n\
                    1,0,.,1,100,1,0,1\n\
                    1,1,9,0,.,1,0,0\n\
                    1,8,4,0,.,1,0,0\n\
                    1,20,1,0,0,2,0,0\n";

fn load(model: &CompiledModel, data: &str) -> Subject {
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(data.as_bytes()).unwrap();
    use crate::io::datareader::{read_nonmem_csv_routed, ObsRouting};
    let tte = model
        .endpoints
        .iter()
        .filter_map(|(&cmt, ep)| matches!(ep, EndpointLikelihood::Tte { .. }).then_some(cmt))
        .collect();
    let routing = ObsRouting::tte_and_discrete(&tte, &Default::default());
    let (pop, _) =
        read_nonmem_csv_routed(f.path(), None, None, &[], None, None, &routing, &[]).unwrap();
    pop.subjects.into_iter().next().unwrap()
}

fn chz_of(model: &CompiledModel) -> (usize, usize) {
    model
        .endpoints
        .iter()
        .find_map(|(c, ep)| match ep {
            EndpointLikelihood::Tte {
                hazard: HazardSpec::OdeAccumulated { chz_state }, ..
            } => Some((*c, *chz_state)),
            _ => None,
        })
        .unwrap()
}

/// `H(15)` under the per-record convention (`CL` = 1.05 on `(0, 1]`, 1.4 on `(1, 8]`, 2.0 on
/// `(8, 20]`): composite Simpson, 20 000 panels per piece, in Python. 15 is no record.
const H15: f64 = 0.47188421640980827;

/// The dense pass at a save time that is no record: 15 lies inside the event row's interval
/// `(8, 20]`, so it reads `CL = 2.0`, the event row's (a pk-only record, #2368). Frozen at
/// `TIME = 0` it read 1.0, and with the event row left out of the records 1.4 (the last
/// observation's, forward filled).
#[test]
fn the_dense_pass_reads_the_event_rows_disposition() {
    let model = crate::parser::model_parser::parse_model_string(MODEL).unwrap();
    let s = load(&model, DATA);
    let (_, chz) = chz_of(&model);
    let theta = model.default_params.theta.clone();
    let (cum, _) = ode_cumhaz_hazard(&model, &s, chz, &theta, &[0.0], &[15.0]);
    assert!(cum[0].is_finite(), "H(15) = {}", cum[0]);
    let rel = (cum[0] - H15).abs() / H15;
    // Measured 1.2e-14 at reltol 1e-11.
    assert!(rel < 1e-12, "H(15): ferx {} vs closed form {H15} (rel {rel:e})", cum[0]);
}

/// The threshold walk (`simulate()`'s event times) at the threshold `H(15)` of the closed form
/// crosses at 15: pinned against the oracle, not against the dense pass, so dropping the
/// record breaks from this walk alone (every segment then on the last record's `CL`) dies
/// here and nowhere else.
#[test]
fn the_threshold_walk_reads_the_disposition_per_record() {
    use crate::ode::ThresholdOutcome;
    let model = crate::parser::model_parser::parse_model_string(MODEL).unwrap();
    let s = load(&model, DATA);
    let (_, chz) = chz_of(&model);
    let theta = model.default_params.theta.clone();
    let pk = EndpointStatePk::new(&model, &s, &theta, &[0.0]);
    assert!(pk.per_record.is_some(), "a TIME-reading $PK reads per record");
    let ode = model.ode_spec.as_ref().unwrap();
    let got = crate::ode::predictions::ode_solve_until_chz_threshold(
        ode,
        pk.disposition(),
        pk.init_reads(),
        pk.dose_reads(),
        &s,
        chz,
        H15,
        30.0,
    );
    let ThresholdOutcome::Crossed(t) = got else { panic!("expected a crossing, got {got:?}") };
    // Measured 3.9e-10 (the root find's own tolerance on top of the solve's).
    assert!((t - 15.0).abs() < 2e-9, "crossing at {t}, closed form 15");
}

/// The dual walk serves a per-record subject: its `(H, h)` equals the dense pass's at save
/// times that are no record (the walk merges the record times in; read off the save times
/// alone, `(0, 5]` would run on the event row's `CL`), and the exact
/// η-gradient and θ-score match Richardson differences of the production objective. A second
/// dose at 10 on residual drug keeps the dose event's incoming side non-degenerate.
#[test]
fn the_dual_walk_reads_the_disposition_per_record() {
    let model = crate::parser::model_parser::parse_model_string(MODEL).unwrap();
    let data = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n\
                1,0,.,1,100,1,0,1\n\
                1,1,9,0,.,1,0,0\n\
                1,8,4,0,.,1,0,0\n\
                1,10,.,1,50,1,0,1\n\
                1,20,1,0,0,2,0,0\n";
    let s = load(&model, data);
    let (cmt, chz) = chz_of(&model);
    assert!(tte_record_served(&model, &s, cmt), "a per-record subject is served exactly");
    let theta = model.default_params.theta.clone();
    let eta = [0.1];
    let times = [5.0, 15.0, 20.0];
    let walk = crate::sens::ode_provider::adjoint::ode_states_at_g::<f64>(
        &model, &s, &theta, &eta, &times,
    )
    .expect("the event walk serves it");
    let (cum, haz) = crate::sens::ode_provider::adjoint::cumhaz_hazard_from_states(
        &model, &s, chz, &times, &walk,
    )
    .unwrap();
    let (cum_d, haz_d) = ode_cumhaz_hazard(&model, &s, chz, &theta, &eta, &times);
    let mut worst_v = 0.0f64;
    for i in 0..times.len() {
        assert!(cum[i].is_finite() && haz[i].is_finite());
        assert!(cum_d[i].is_finite() && haz_d[i].is_finite());
        worst_v = worst_v // nan-ok: all four asserted finite above; the divisors are positive
            .max((cum[i] - cum_d[i]).abs() / cum_d[i].abs())
            .max((haz[i] - haz_d[i]).abs() / haz_d[i].abs());
    }
    let nll = |th: &[f64], e: &[f64]| {
        let mut acc = 0.0;
        crate::stats::likelihood::accumulate_non_gaussian_nll(
            &model, &s, th, e, None, 1.0, &mut acc,
        );
        acc
    };
    let rich = |f: &dyn Fn(f64) -> f64, x: f64| {
        let d = |h: f64| (f(x + h) - f(x - h)) / (2.0 * h);
        let h = 1e-3 * x.abs().max(1e-1);
        (4.0 * d(h / 2.0) - d(h)) / 3.0
    };
    let (v, g) = tte_subject_eta_grad(&model, &s, &theta, &eta).expect("exact");
    let v_ref = nll(&theta, &eta);
    assert!(v.is_finite() && v_ref.is_finite());
    worst_v = worst_v.max((v - v_ref).abs() / (1.0 + v_ref.abs()));
    let mut worst_g = 0.0f64;
    let fd = rich(&|x| nll(&theta, &[x]), eta[0]);
    assert!(fd.is_finite() && g[0].is_finite());
    assert!(fd.abs() > 1e-3, "η is live ({fd:.2e})");
    worst_g = worst_g.max((g[0] - fd).abs() / (1.0 + fd.abs()));
    let (_, gt) =
        crate::sens::ode_provider::adjoint::non_gaussian_theta_score(&model, &s, &theta, &eta)
            .expect("exact");
    // `TVKT` (index 2) is the channel #1920 opens: frozen at `TIME = 0` its score was 0.
    let kt_fd = rich(
        &|x| {
            let mut th = theta.clone();
            th[2] = x;
            nll(&th, &eta)
        },
        theta[2],
    );
    assert!(kt_fd.abs() > 1e-2, "the TIME coefficient is live in the hazard ({kt_fd:.2e})");
    for i in 0..theta.len() {
        let fd = rich(
            &|x| {
                let mut th = theta.clone();
                th[i] = x;
                nll(&th, &eta)
            },
            theta[i],
        );
        assert!(fd.is_finite() && gt[i].is_finite());
        worst_g = worst_g.max((gt[i] - fd).abs() / (1.0 + fd.abs()));
    }
    eprintln!("per-record dual walk: value vs dense {worst_v:.2e}, gradients {worst_g:.2e}");
    // Measured: value 1.3e-15 (the same arithmetic on another walk), gradients 7.8e-11
    // (Richardson's own error at these tolerances).
    assert!(worst_v < 1e-12, "value {worst_v:.2e}");
    assert!(worst_g < 5e-9, "gradient {worst_g:.2e}");
}

/// An EVID=3 reset between two records whose covariates differ re-seeds `init(...)` from the
/// reset row's own snapshot (#1133), in the hazard pass as in the Gaussian walk: `A0 = 10·WT`
/// with `WT` 70 before the reset and 80 at it, so `central(8) = 800·e^{−0.3}` (592.65), where
/// the `TIME = 0` snapshot read 700 (518.57).
#[test]
fn a_reset_re_seeds_from_its_own_row() {
    let src = r"
[parameters]
  theta TVCL(1.0, FIX)
  theta TVV(10.0, FIX)
  theta TVH0(0.02, FIX)
  sigma PROP_ERR ~ 0.01
[individual_parameters]
  CL = TVCL
  V  = TVV
  A0 = 10.0 * WT
  H0 = TVH0
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  init(central) = A0
  d/dt(central) = -(CL/V) * central
[scaling]
  obs_scale = V
[event_model]
  cmt    = 2
  hazard = H0
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_reltol = 1e-11
  ode_abstol = 1e-13
";
    let model = crate::parser::model_parser::parse_model_string(src).unwrap();
    let data = "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,WT\n\
                1,1,60,0,.,1,0,0,70\n\
                1,5,.,3,.,1,0,1,80\n\
                1,8,50,0,.,1,0,0,80\n\
                1,10,1,0,0,2,0,0,80\n";
    let s = load(&model, data);
    assert_eq!(s.reset_times, vec![5.0]);
    let theta = model.default_params.theta.clone();
    let pk = EndpointStatePk::new(&model, &s, &theta, &[]);
    let states = pk.solve_states(model.ode_spec.as_ref().unwrap(), &s, &[1.0, 8.0]);
    let want = [700.0, 800.0 * (-0.3f64).exp()];
    // Measured exact (0.0) on both.
    for (st, w) in states.iter().zip(want) {
        assert!((st[0] - w).abs() / w < 1e-12, "central {} vs {w}", st[0]);
    }
}

/// A built-in family runs on the data's `TIME` across a reset that restarts it (#3803): the exact
/// η-derivatives of a restarted subject against central differences of the production value,
/// for every family and recurrence, and the restart is part of the plan's key.
#[test]
fn a_restarted_subject_has_the_gradient_of_its_written_records() {
    let families = [
        "family = exponential\n  scale = 0.05 * exp(E)",
        "family = weibull\n  scale = 20.0 * exp(E)\n  shape = 1.5",
        "family = gompertz\n  alpha = 0.02 * exp(E)\n  gamma = 0.05",
    ];
    let single = "1,10,0,0,2,0\n1,0,.,3,1,0\n1,20,1,0,2,5\n";
    let interval = "1,10,0,0,2,0\n1,0,.,3,1,0\n1,15,0,0,2,5\n1,20,2,0,2,5\n";
    let stream = "1,4,1,0,2,0\n1,0,.,3,1,0\n1,6,1,0,2,5\n1,13,1,0,2,0\n1,20,0,0,2,0\n";
    let shapes = [
        ("", single),
        ("", interval),
        ("  type = rtte\n  clock = forward\n", stream),
        ("  type = rtte\n  clock = reset\n", stream),
    ];
    let (mut worst_g, mut worst_h) = (0.0f64, 0.0f64);
    for family in families {
        for (recurrence, rows) in shapes {
            let src = format!(
                "[parameters]\n  theta D(1.0, FIX)\n  omega E ~ 0.09\n\
                 [event_model]\n  cmt = 2\n{recurrence}  {family}\n"
            );
            let model = crate::parser::model_parser::parse_model_string(&src).unwrap();
            let s = load(&model, &format!("ID,TIME,DV,EVID,CMT,TENTRY\n{rows}"));
            assert_eq!(s.restart_times.len(), 1);
            let value = |s: &Subject, e: f64| {
                let mut acc = 0.0;
                crate::stats::likelihood::accumulate_non_gaussian_nll(
                    &model,
                    s,
                    &[1.0],
                    &[e],
                    None,
                    1.0,
                    &mut acc,
                );
                acc
            };
            let (q, g, h) = non_gaussian_eta_jets2(&model, &s, &[1.0], &[0.2]).expect("exact");
            assert!((q - value(&s, 0.2)).abs() < 1e-12, "{src}: {q}");
            let d = 1e-3;
            let at = |k: f64| value(&s, 0.2 + k * d);
            let fd = (8.0 * (at(1.0) - at(-1.0)) - (at(2.0) - at(-2.0))) / (12.0 * d);
            let fd2 = (16.0 * (at(1.0) + at(-1.0)) - at(2.0) - at(-2.0) - 30.0 * at(0.0))
                / (12.0 * d * d);
            let (err_g, err_h) = ((g[0] - fd).abs(), (h[(0, 0)] - fd2).abs());
            assert!(err_g.is_finite() && err_h.is_finite());
            worst_g = worst_g.max(err_g);
            worst_h = worst_h.max(err_h);

            let mut engine_clock = s.clone();
            engine_clock.restart_times.clear();
            let (other, ..) =
                non_gaussian_eta_jets2(&model, &engine_clock, &[1.0], &[0.2]).expect("exact");
            assert!((other - value(&engine_clock, 0.2)).abs() < 1e-12, "{src}: plan of {q}");
            // A constant hazard over a delayed entry has no clock.
            assert!(
                family.contains("exponential") || (other - q).abs() > 0.01,
                "{src}: the clock must matter, {other} and {q}"
            );
        }
    }
    println!("restarted analytic: gradient {worst_g:.2e}, curvature {worst_h:.2e}");
    assert!(worst_g < 1e-9 && worst_h < 1e-6, "gradient {worst_g:.2e}, curvature {worst_h:.2e}");
}
