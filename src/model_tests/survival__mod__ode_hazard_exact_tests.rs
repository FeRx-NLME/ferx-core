// --- the imports of the original parent module (relocated test, #3041) ---
use ferx_model::sens::num::PkNum;
use ferx_model::stats::likelihood::SUBJECT_SENTINEL_NLL;
use ferx_model::survival::parametric::cum_hazard;
use ferx_model::survival::parametric::hazard_and_cum_hazard;
use ferx_model::survival::parametric::hazard_and_cum_hazard_g;
use ferx_model::survival::parametric::mean_survival;
use ferx_model::survival::parametric::median_survival;
use ferx_model::survival::parametric::sample_conditional_event_time;
use ferx_model::survival::parametric::sample_event_time;
use ferx_model::types::CompiledModel;
use ferx_model::types::EventType;
use ferx_model::types::HazardFamily;
use ferx_model::types::ObsRecord;
use ferx_model::types::RtteClock;
use ferx_model::types::SimOutcome;
use ferx_model::types::Subject;
use ferx_model::types::TteRecurrence;
use nalgebra::DMatrix;
use rand::RngExt;
use std::collections::HashMap;

use crate::types::{EndpointLikelihood, HazardSpec};
use ferx_model::survival::*;

/// The joint PK-TTE (drug-driven, ODE-accumulated) hazard's η-Hessian is exact: the dual
/// walk's curves through the shared scoring, against the stencil it replaces, to the
/// stencil's accuracy; and its value against the production `tte_endpoint_nll`, to the
/// two engines' solver agreement.
#[test]
fn the_ode_hazard_eta_hessian_is_exact() {
    let root = env!("CARGO_MANIFEST_DIR");
    let prep = crate::api::prepare_run(
        &format!("{root}/examples/pktte_joint.ferx"),
        Some(&format!("{root}/data/pktte_joint.csv")),
    )
    .unwrap();
    let model = &prep.parsed.model;
    let theta = &model.default_params.theta;
    let (cmt, chz) = model
        .endpoints
        .iter()
        .find_map(|(c, ep)| match ep {
            EndpointLikelihood::Tte {
                hazard: HazardSpec::OdeAccumulated { chz_state }, ..
            } => Some((*c, *chz_state)),
            _ => None,
        })
        .expect("an ODE-accumulated endpoint");
    assert!(tte_endpoint_served(model, cmt));
    let (mut worst_h, mut worst_v, mut n) = (0.0f64, 0.0f64, 0);
    for s in prep.population.subjects.iter().take(5) {
        let recs: Vec<ObsRecord> = s
            .obs_records
            .iter()
            .filter(|r| matches!(r, ObsRecord::Event { cmt: c, .. } if *c == cmt))
            .cloned()
            .collect();
        if recs.is_empty() {
            continue;
        }
        let eta = [0.12];
        let term = TteTerm::new(model, s);
        let kind = crate::sens::ode_provider::adjoint::terms::TermKind::Tte;
        let (_, exact) = term_eta_hessian(model, s, kind, &term, theta, &eta).expect("in scope");
        let f = |e: &[f64]| {
            crate::stats::likelihood::tte_endpoint_nll_for_tests(model, s, cmt, &recs, theta, e)
        };
        // Richardson of the exact η-gradient (`O(h⁴)`), not a stencil of the value.
        let g = |e: f64| tte_subject_eta_grad(model, s, theta, &[e]).unwrap().1[0];
        let d = |h: f64| (g(eta[0] + h) - g(eta[0] - h)) / (2.0 * h);
        let fd = (4.0 * d(5e-4) - d(1e-3)) / 3.0;
        worst_h = worst_h.max((exact[(0, 0)] - fd).abs() / fd.abs().max(1e-12));
        let v = ode_tte_nll_g::<f64>(
            model,
            s,
            chz,
            &recs,
            theta,
            &eta,
            crate::types::TteRecurrence::Single,
        )
        .unwrap();
        worst_v = worst_v.max((v - f(&eta)).abs() / (1.0 + f(&eta).abs()));
        n += 1;
    }
    assert!(n > 2, "too few subjects ({n})");
    eprintln!("ODE hazard: Hessian vs Richardson {worst_h:.2e}, value vs production {worst_v:.2e}");
    // Measured: the value bit-identical to production's (0.0), the Hessian 3.65e-6 off
    // Richardson of the exact gradient — the frozen-step derivative against the adaptive
    // solve's slope at default tolerances. 2e-5 is 5× that; a dropped `h` term or CHZ
    // readout misses by O(1).
    assert!(worst_v < 1e-10, "value {worst_v:.2e}");
    assert!(worst_h < 2e-5, "Hessian {worst_h:.2e}");
}

/// A drug-driven hazard that also reads `TIME` (Gompertz-shaped, `H0·e^{GAM·TIME}·e^{BETA·C}`)
/// is exact too: the dual walk integrates the clock, and `h(t)` reads the value path's
/// anchors. The value matches production's non-Gaussian term; the η-gradient and the
/// θ-score (`GAM` among them, the clock's own channel) match Richardson differences of it.
#[test]
fn a_time_dependent_ode_hazard_is_exact() {
    let root = env!("CARGO_MANIFEST_DIR");
    // The anchor's model with a random effect on CL (the anchor itself has none), so the
    // hazard's drug channel carries an η.
    let src = std::fs::read_to_string(format!("{root}/nonmem_anchor/pktte_tdep_fit.ferx"))
        .unwrap()
        .replace("  sigma PROP_ERR", "  omega ETA_CL ~ 0.09\n  sigma PROP_ERR")
        .replace("CL   = TVCL\n", "CL   = TVCL * exp(ETA_CL)\n");
    let mut model = crate::parser::model_parser::parse_model_string(&src).unwrap();
    assert_eq!(model.n_eta, 1);
    if let Some(ode) = model.ode_spec.as_mut() {
        ode.solver_opts.reltol = 1e-12;
        ode.solver_opts.abstol = 1e-14;
    }
    let (population, _) = crate::api::read_population_for(
        &model,
        &None,
        &format!("{root}/nonmem_anchor/pktte_tdep.csv"),
        None,
        None,
        None,
        &[],
    )
    .unwrap();
    let model = &model;
    let theta = model.default_params.theta.clone();
    let cmt = *model
        .endpoints
        .iter()
        .find(|(_, ep)| matches!(ep, EndpointLikelihood::Tte { .. }))
        .unwrap()
        .0;
    assert!(tte_endpoint_served(model, cmt), "a TIME-reading hazard is served");
    let rich = |f: &dyn Fn(f64) -> f64, x: f64| {
        let d = |h: f64| (f(x + h) - f(x - h)) / (2.0 * h);
        // Relative to `x` itself: a small parameter (a baseline hazard of 0.02) under an
        // absolute step is the oracle's own error, not the derivative's.
        let h = 1e-3 * x.abs().max(1e-2);
        (4.0 * d(h / 2.0) - d(h)) / 3.0
    };
    let nll = |s: &Subject, th: &[f64], e: &[f64]| {
        let mut acc = 0.0;
        crate::stats::likelihood::accumulate_non_gaussian_nll(model, s, th, e, None, 1.0, &mut acc);
        acc
    };
    let (mut worst_v, mut worst_g, mut n) = (0.0f64, 0.0f64, 0);
    for s in population.subjects.iter().filter(|s| !s.obs_records.is_empty()).take(4) {
        assert!(tte_record_served(model, s, cmt), "subject {} is served", s.id);
        let eta: Vec<f64> = (0..model.n_eta).map(|k| 0.1 - 0.05 * k as f64).collect();
        let (v, g) = tte_subject_eta_grad(model, s, &theta, &eta).expect("exact");
        let v_ref = nll(s, &theta, &eta);
        worst_v = worst_v.max((v - v_ref).abs() / (1.0 + v_ref.abs()));
        for k in 0..eta.len() {
            let fd = rich(
                &|x| {
                    let mut e = eta.clone();
                    e[k] = x;
                    nll(s, &theta, &e)
                },
                eta[k],
            );
            worst_g = worst_g.max((g[k] - fd).abs() / (1.0 + fd.abs()));
        }
        let (_, gt) =
            crate::sens::ode_provider::adjoint::non_gaussian_theta_score(model, s, &theta, &eta)
                .expect("exact");
        for i in 0..theta.len() {
            let fd = rich(
                &|x| {
                    let mut th = theta.clone();
                    th[i] = x;
                    nll(s, &th, &eta)
                },
                theta[i],
            );
            worst_g = worst_g.max((gt[i] - fd).abs() / (1.0 + fd.abs()));
        }
        n += 1;
    }
    assert!(n >= 3, "too few subjects ({n})");
    eprintln!("TIME-reading ODE hazard: value {worst_v:.2e}, gradients {worst_g:.2e}");
    assert!(worst_v < 1e-8, "value {worst_v:.2e}");
    assert!(worst_g < 1e-6, "gradient {worst_g:.2e}");
}

/// #3152: clock-forward RTTE on a drug-driven hazard is exact too. The η-gradient and the
/// θ-score of the telescoped `H(tₖ) − H(tₖ₋₁)` terms, carried across three records over
/// three doses, match Richardson differences of production's non-Gaussian term.
#[test]
fn a_clock_forward_rtte_ode_hazard_is_exact() {
    let src = crate::test_models::ODE_9.replace("  cmt    = 2\n", "  cmt    = 2\n  type = rtte\n");
    let mut model = crate::parser::model_parser::parse_model_string(&src).unwrap();
    if let Some(ode) = model.ode_spec.as_mut() {
        ode.solver_opts.reltol = 1e-12;
        ode.solver_opts.abstol = 1e-14;
    }
    let model = &model;
    let rec = |time, event_type| ObsRecord::Event { time, event_type, entry_time: 0.0, cmt: 2 };
    let s = Subject {
        id: "1".into(),
        doses: [0.0, 12.0, 24.0]
            .map(|t| crate::types::DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0))
            .to_vec(),
        obs_records: vec![
            rec(8.0, EventType::Exact),
            rec(20.0, EventType::Exact),
            rec(30.0, EventType::RightCensored),
        ],
        ..Default::default()
    };
    assert!(tte_record_served(model, &s, 2), "served");
    let (theta, eta) = (model.default_params.theta.clone(), vec![0.3]);
    let nll = |th: &[f64], e: &[f64]| {
        let mut acc = 0.0;
        crate::stats::likelihood::accumulate_non_gaussian_nll(
            model, &s, th, e, None, 1.0, &mut acc,
        );
        acc
    };
    let rich = |f: &dyn Fn(f64) -> f64, x: f64| {
        let h = 1e-3 * x.abs().max(1e-2);
        let d = |h: f64| (f(x + h) - f(x - h)) / (2.0 * h);
        (4.0 * d(h / 2.0) - d(h)) / 3.0
    };
    let (v, g) = tte_subject_eta_grad(model, &s, &theta, &eta).expect("exact");
    let mut worst_g = (g[0] - rich(&|x| nll(&theta, &[x]), eta[0])).abs();
    let (_, gt) =
        crate::sens::ode_provider::adjoint::non_gaussian_theta_score(model, &s, &theta, &eta)
            .expect("θ-score");
    for i in 0..theta.len() {
        let fd = rich(
            &|x| {
                let mut th = theta.clone();
                th[i] = x;
                nll(&th, &eta)
            },
            theta[i],
        );
        assert!(gt[i].is_finite() && fd.is_finite(), "θ {i}: {} vs {fd}", gt[i]);
        worst_g = worst_g.max((gt[i] - fd).abs() / (1.0 + fd.abs()));
    }
    let worst_v = (v - nll(&theta, &eta)).abs();
    eprintln!("clock-forward RTTE ODE hazard: value {worst_v:.2e}, gradients {worst_g:.2e}");
    assert!(worst_v.is_finite() && worst_g.is_finite());
    // Measured (Linux x86_64): the value bit-identical to production's, the gradients
    // 1.6e-10 off Richardson; 2e-9 is ~12× that.
    assert!(worst_v < 1e-12, "value {worst_v:.2e}");
    assert!(worst_g < 2e-9, "gradient {worst_g:.2e}");
}

/// #1575's fixture (`tests/one_snapshot_dose_reads_survival.rs`) on the exact route: a
/// `TIME`-reading `$PK` whose `TIME = 0` disposition snapshot differs from every dose
/// record (`MTT = −9`, `ALAG1 = 10.5` there, `1` and `0.5` at the records), a transit
/// kernel and a compartment lag read per dose, a `TAD`-reading hazard, doses at 1 and 13
/// (the second on residual drug), η on `CL`, the lag and the kernel, and a `CL` the
/// disposition reads at `TIME = 0` (1.5×) but no dose record does; and a steady-state
/// twin (`SS=1`, the plain drug-driven hazard), and one whose hazard reads `TAD` with the event
/// 29 h after a lone `SS=1` dose of `II = 12` (#3786). All take the event-driven dual walk with
/// every segment on the disposition (`ode_states_at_g`), which the static walk declined.
///
/// Value: the walk's `(H, h)` against production's dense single-pass solve
/// (`ode_cumhaz_hazard`, a different engine) — dies if a dose quantity is read at the
/// disposition (the kernel then delivers nothing, the lag moves every arrival), if a
/// segment is integrated on a dose record's snapshot instead of the disposition (its `CL`),
/// if the `TAD` anchor drops the lag, or if that anchor alone restarts at `II`
/// after a lone `SS=1` dose. Gradients: the exact η-gradient and θ-score against Richardson differences of the production objective.
#[test]
fn a_time_reading_pk_with_an_ode_hazard_is_exact() {
    const MODEL: &str = r"
[parameters]
  theta TVCL(1.0, FIX)
  theta TVV(10.0, FIX)
  theta TVKA(1.0, FIX)
  theta TVMTT(1.0, FIX)
  theta TVN(3.0, FIX)
  theta TVLAG(0.5, FIX)
  theta TVH0(0.02, FIX)
  theta TVBETA(0.1, FIX)
  omega ETA_CL ~ 0.09
  omega ETA_LAG ~ 0.09
  omega ETA_MTT ~ 0.09
  sigma PROP_ERR ~ 0.01
[individual_parameters]
  CL    = TVCL * exp(ETA_CL) * (if (TIME < 0.5) 1.5 else 1.0)
  V     = TVV
  KA    = TVKA
  MTT   = TVMTT * exp(ETA_MTT) - 10.0 * (if (TIME < 0.5) 1.0 else 0.0)
  NTR   = TVN
  ALAG1 = TVLAG * exp(ETA_LAG) + 10.0 * (if (TIME < 0.5) 1.0 else 0.0)
  H0    = TVH0
  BETA  = TVBETA
[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  d/dt(depot)   = transit(n=NTR, mtt=MTT) - KA * depot
  d/dt(central) = KA * depot - (CL/V) * central
[scaling]
  obs_scale = V
[event_model]
  cmt    = 3
  hazard = H0 * exp(BETA * (central / V)) + 0.002 * TAD
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_reltol = 1e-11
  ode_abstol = 1e-13
";
    use std::io::Write;
    // The steady-state twin: #1575's lag and transit kernel are rejected under `SS=1`
    // (`E_ABSORPTION_SS_LAG`), so it is the plain drug-driven hazard.
    let ss_model = MODEL
        .replace("  omega ETA_LAG ~ 0.09\n  omega ETA_MTT ~ 0.09\n", "")
        .replace("transit(n=NTR, mtt=MTT) - KA * depot", "-KA * depot")
        .replace("  MTT   = TVMTT * exp(ETA_MTT) - 10.0 * (if (TIME < 0.5) 1.0 else 0.0)\n", "")
        .replace("  ALAG1 = TVLAG * exp(ETA_LAG) + 10.0 * (if (TIME < 0.5) 1.0 else 0.0)\n", "")
        .replace(" * (if (TIME < 0.5) 1.5 else 1.0)", "");
    let ss_no_tad = ss_model.replace(" + 0.002 * TAD", "");
    let (mut worst_v, mut worst_g) = (0.0f64, 0.0f64);
    // The last case has no dose after the `SS=1` one, so `TAD` in the hazard is 29 at 30 h.
    let later = "1,13,.,1,100,1,0,1,0,0\n";
    for (src, ss, later, t) in [
        (MODEL, "0,0", later, 20.0),
        (ss_no_tad.as_str(), "1,12", later, 20.0),
        (ss_model.as_str(), "1,12", "", 30.0),
    ] {
        let model = crate::parser::model_parser::parse_model_string(src).unwrap();
        let (cmt, chz) = model
            .endpoints
            .iter()
            .find_map(|(c, ep)| match ep {
                EndpointLikelihood::Tte {
                    hazard: HazardSpec::OdeAccumulated { chz_state },
                    ..
                } => Some((*c, *chz_state)),
                _ => None,
            })
            .unwrap();
        let theta = model.default_params.theta.clone();
        let eta = [0.1, -0.2, 0.15][..model.n_eta].to_vec();
        let rich = |f: &dyn Fn(f64) -> f64, x: f64| {
            let d = |h: f64| (f(x + h) - f(x - h)) / (2.0 * h);
            let h = 1e-3 * x.abs().max(1e-1);
            (4.0 * d(h / 2.0) - d(h)) / 3.0
        };
        let nll = |s: &Subject, th: &[f64], e: &[f64]| {
            let mut acc = 0.0;
            crate::stats::likelihood::accumulate_non_gaussian_nll(
                &model, s, th, e, None, 1.0, &mut acc,
            );
            acc
        };
        {
            let data = format!(
                "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,SS,II\n\
             1,1,.,1,100,1,0,1,{ss}\n\
             1,8,5,0,.,2,0,0,0,0\n\
             {later}1,{t},1,0,0,3,0,0,0,0\n"
            );
            let mut f = tempfile::NamedTempFile::new().unwrap();
            f.write_all(data.as_bytes()).unwrap();
            let (pop, _) = crate::api::read_population_for(
                &model,
                &None,
                f.path().to_str().unwrap(),
                None,
                None,
                None,
                &[],
            )
            .unwrap();
            let s = &pop.subjects[0];
            assert!(tte_record_served(&model, s, cmt), "SS={ss}: served exactly");
            let times = [t];
            let walk = crate::sens::ode_provider::adjoint::ode_states_at_g::<f64>(
                &model, s, &theta, &eta, &times,
            )
            .expect("the event walk serves it");
            let (cum, haz) = crate::sens::ode_provider::adjoint::cumhaz_hazard_from_states(
                &model, s, chz, &times, &walk,
            )
            .unwrap();
            let (cum_d, haz_d) = ode_cumhaz_hazard(&model, s, chz, &theta, &eta, &times);
            assert!(
                cum[0].is_finite()
                    && haz[0].is_finite()
                    && cum_d[0].is_finite()
                    && haz_d[0].is_finite()
            );
            worst_v = worst_v // nan-ok: all four values asserted finite above; the divisors are the dense cumulative hazard and hazard
                .max((cum[0] - cum_d[0]).abs() / cum_d[0].abs())
                .max((haz[0] - haz_d[0]).abs() / haz_d[0].abs());
            let (_, g) = tte_subject_eta_grad(&model, s, &theta, &eta).expect("exact");
            for k in 0..eta.len() {
                let fd = rich(
                    &|x| {
                        let mut e = eta.clone();
                        e[k] = x;
                        nll(s, &theta, &e)
                    },
                    eta[k],
                );
                assert!(fd.is_finite() && g[k].is_finite());
                // Every η is live: the lag and the kernel move the hazard at the event.
                assert!(fd.abs() > 1e-4, "SS={ss}: η[{k}] is not live ({fd:.2e})");
                worst_g = worst_g.max((g[k] - fd).abs() / (1.0 + fd.abs()));
            }
            let (_, gt) = crate::sens::ode_provider::adjoint::non_gaussian_theta_score(
                &model, s, &theta, &eta,
            )
            .expect("exact");
            for i in 0..theta.len() {
                let fd = rich(
                    &|x| {
                        let mut th = theta.clone();
                        th[i] = x;
                        nll(s, &th, &eta)
                    },
                    theta[i],
                );
                assert!(fd.is_finite() && gt[i].is_finite());
                worst_g = worst_g.max((gt[i] - fd).abs() / (1.0 + fd.abs()));
            }
        }
    }
    eprintln!("TIME-reading $PK ODE hazard: value vs dense {worst_v:.2e}, gradients {worst_g:.2e}");
    // Measured on Linux: value 2.0e-15 against the dense engine (the same arithmetic on
    // another walk), gradients 2.2e-10 (Richardson's own error at these tolerances).
    assert!(worst_v < 1e-12, "value {worst_v:.2e}");
    assert!(worst_g < 5e-9, "gradient {worst_g:.2e}");
}

/// #3611, #3612: an ODE-accumulated hazard reading `TAD` or `TAFD` in a restarted pre-dose
/// window. Period 2 restarts `TIME` with an `EVID=3` row; the event record at written 2 comes
/// before the period's first dose at 3, so the hazard integrates both clocks negative there
/// (the pre-first-dose convention, counted from the period's dose, not period 1's). The dual
/// walk's hazard ([`cumhaz_hazard_from_states`]) against the dense value path, and its η and θ
/// scores against central differences of the production objective. Mutation: let
/// `cumhaz_hazard_from_states` read every dose for `TAD` (the value cell of `TAD` reddens).
#[test]
fn an_ode_hazard_reading_the_dose_clocks_in_a_restarted_window_is_exact() {
    const MODEL: &str = "
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVH0(0.02, 0.0001, 10.0)
  theta TVBETA(0.15, -5.0, 5.0)
  omega ETA_CL ~ 0.09
  omega ETA_H0 ~ 0.09
  sigma PROP_ERR ~ 0.01
[individual_parameters]
  CL   = TVCL * exp(ETA_CL)
  V    = TVV
  H0   = TVH0 * exp(ETA_H0)
  BETA = TVBETA
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  d/dt(central) = -(CL/V) * central
[scaling]
  obs_scale = V
[event_model]
  cmt    = 3
  hazard = H0 * exp(BETA * (central / V)) * (1.0 + 0.05 * CLOCK)
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_reltol = 1e-11
  ode_abstol = 1e-13
";
    use std::io::Write;
    let data = "ID,TIME,DV,EVID,AMT,CMT,MDV\n\
                1,0,.,1,100,1,1\n\
                1,4,5,0,.,1,0\n\
                1,0,.,3,.,1,1\n\
                1,2,1,0,.,3,0\n\
                1,3,.,1,100,1,1\n\
                1,6,5,0,.,1,0\n";
    let (mut worst_v, mut worst_g) = (0.0f64, 0.0f64);
    for clock in ["TAD", "TAFD"] {
        let model = crate::parser::model_parser::parse_model_string(&MODEL.replace("CLOCK", clock))
            .unwrap();
        let chz = model
            .endpoints
            .iter()
            .find_map(|(_, ep)| match ep {
                EndpointLikelihood::Tte {
                    hazard: HazardSpec::OdeAccumulated { chz_state },
                    ..
                } => Some(*chz_state),
                _ => None,
            })
            .unwrap();
        let theta = model.default_params.theta.clone();
        let eta = vec![0.1, -0.2];
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(data.as_bytes()).unwrap();
        let (pop, _) = crate::api::read_population_for(
            &model,
            &None,
            f.path().to_str().unwrap(),
            None,
            None,
            None,
            &[],
        )
        .unwrap();
        let s = &pop.subjects[0];
        assert_eq!(s.restart_times.len(), 1, "{clock}: premise, one restart");
        let cmt = 3;
        assert!(tte_record_served(&model, s, cmt), "{clock}: served exactly");
        // The event record, before the period's first dose: both clocks read -1 there.
        let times = [s.restart_times[0] + 2.0];
        let walk = crate::sens::ode_provider::adjoint::ode_states_at_g::<f64>(
            &model, s, &theta, &eta, &times,
        )
        .expect("the event walk serves it");
        let (cum, haz) = crate::sens::ode_provider::adjoint::cumhaz_hazard_from_states(
            &model, s, chz, &times, &walk,
        )
        .unwrap();
        let (cum_d, haz_d) = ode_cumhaz_hazard(&model, s, chz, &theta, &eta, &times);
        assert!(
            cum[0].is_finite()
                && haz[0].is_finite()
                && cum_d[0].is_finite()
                && haz_d[0].is_finite()
        );
        // Non-degenerate: the clock moves the hazard (factor 1 - 0.05 at the record).
        let h0 = theta[2] * eta[1].exp();
        assert!((haz_d[0] / h0 - 0.95).abs() < 1e-9, "{clock}: hazard {} vs H0 {h0}", haz_d[0]);
        worst_v = worst_v // nan-ok: all four values asserted finite above
            .max((cum[0] - cum_d[0]).abs() / cum_d[0].abs())
            .max((haz[0] - haz_d[0]).abs() / haz_d[0].abs());
        let nll = |th: &[f64], e: &[f64]| {
            let mut acc = 0.0;
            crate::stats::likelihood::accumulate_non_gaussian_nll(
                &model, s, th, e, None, 1.0, &mut acc,
            );
            acc
        };
        let rich = |f: &dyn Fn(f64) -> f64, x: f64| {
            let d = |h: f64| (f(x + h) - f(x - h)) / (2.0 * h);
            let h = 1e-3 * x.abs().max(1e-1);
            (4.0 * d(h / 2.0) - d(h)) / 3.0
        };
        let (_, g) = tte_subject_eta_grad(&model, s, &theta, &eta).expect("exact");
        for k in 0..eta.len() {
            let fd = rich(
                &|x| {
                    let mut e = eta.clone();
                    e[k] = x;
                    nll(&theta, &e)
                },
                eta[k],
            );
            assert!(fd.is_finite() && g[k].is_finite());
            worst_g = worst_g.max((g[k] - fd).abs() / (1.0 + fd.abs()));
        }
        let (_, gt) =
            crate::sens::ode_provider::adjoint::non_gaussian_theta_score(&model, s, &theta, &eta)
                .expect("exact");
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
    }
    eprintln!(
        "restarted-window clock hazard: value vs dense {worst_v:.2e}, gradients {worst_g:.2e}"
    );
    // Measured on macOS arm64: value 0 against the dense engine, gradients 3.2e-11. The
    // file's bounds for the same comparison.
    assert!(worst_v < 1e-12, "value {worst_v:.2e}");
    assert!(worst_g < 5e-9, "gradient {worst_g:.2e}");
}
