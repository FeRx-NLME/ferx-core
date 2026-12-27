//! #2104: the closed-form *recording* path (`analytic_static_predictions`, which every
//! adjoint recording of a static subject goes through) applies the same degenerate-`CL`/`V`
//! rule as the value path it differentiates.
use super::*;
use crate::sens::dual2::Dual2;
use crate::types::{
    DoseEvent, PK_IDX_CL, PK_IDX_KA, PK_IDX_Q, PK_IDX_Q3, PK_IDX_V, PK_IDX_V2, PK_IDX_V3,
};

fn model_for(pk_model: PkModel) -> CompiledModel {
    let pk_line = match pk_model {
        PkModel::OneCptIv => "pk one_cpt_iv(cl=CL, v=V)",
        PkModel::OneCptOral => "pk one_cpt_oral(cl=CL, v=V, ka=KA)",
        PkModel::TwoCptIv => "pk two_cpt_iv(cl=CL, v1=V, q=Q, v2=V2)",
        PkModel::TwoCptOral => "pk two_cpt_oral(cl=CL, v1=V, q=Q, v2=V2, ka=KA)",
        PkModel::ThreeCptIv => "pk three_cpt_iv(cl=CL, v1=V, q2=Q, v2=V2, q3=Q3, v3=V3)",
        PkModel::ThreeCptOral => "pk three_cpt_oral(cl=CL, v1=V, q2=Q, v2=V2, q3=Q3, v3=V3, ka=KA)",
        other => unreachable!("{other:?} is not in this fixture"),
    };
    let src = format!(
        "
[parameters]
  theta TVCL(5.0, 0.01, 100.0)
  theta TVV(80.0, 1.0, 1000.0)
  theta TVQ(3.0, 0.01, 100.0)
  theta TVV2(40.0, 1.0, 1000.0)
  theta TVQ3(2.0, 0.01, 100.0)
  theta TVV3(60.0, 1.0, 1000.0)
  theta TVKA(1.2, 0.01, 10.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.01

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  Q = TVQ
  V2 = TVV2
  Q3 = TVQ3
  V3 = TVV3
  KA = TVKA

[structural_model]
  {pk_line}

[error_model]
  DV ~ proportional(PROP)
"
    );
    let model = crate::parser::model_parser::parse_model_string(&src).expect("fixture parses");
    assert_eq!(model.pk_model, pk_model);
    model
}

fn subject(first_rate: f64) -> Subject {
    let obs_times = vec![0.0, 1.0, 10.0, 12.0, 13.0, 24.0];
    let n = obs_times.len();
    Subject {
        id: "1".into(),
        // First (IV models) a 5 h infusion observed at its start, `t = 0`, with nothing
        // else arrived — the 2-cpt closed form's own arithmetic returns 0 there under a
        // `NaN` CL while the value path's explicit rule says `NaN` — then a bolus on the
        // residual. An oral model takes a bolus first instead: a central infusion on it is
        // outside this recording's scope.
        doses: vec![
            DoseEvent::new(0.0, 500.0, 1, first_rate, false, 0.0),
            DoseEvent::new(12.0, 500.0, 1, 0.0, false, 0.0),
        ],
        obs_times,
        observations: vec![1.0; n],
        obs_cmts: vec![1; n],
        cens: vec![0; n],
        occasions: vec![1; n],
        dose_occasions: vec![1, 1],
        ..Default::default()
    }
}

/// Every closed-form model × every degenerate `CL` / `V`: the recording's value equals the
/// prediction it differentiates (`pk::predict_concentration`) — the same number, or both
/// `NaN` — and on a degenerate case its jet is a constant 0, with no `NaN` derivative, while
/// a `NaN` one carries a `NaN` jet.
///
/// Mutation (run): drop the `d.cl_or_v_degenerate()` arm of `superpose_doses`' ladder → the
/// `CL = +inf` rows die (first at `OneCptIv`, `t = 0`: the kernels' `≤ 0` guards let it
/// through and the recording is `NaN` where the prediction is 0). The matching skip in
/// `with_disposition` is not observable — with the arm in place the disposition is never
/// read — and only keeps `NaN` macro rates from being built. Drop the `NaN` arm after it →
/// the `TwoCptIv` `CL = NaN` row at the infusion's start (`t = 0`) dies.
#[test]
fn static_recording_matches_the_prediction_on_a_degenerate_clearance_or_volume() {
    let cases: [(&str, usize, f64); 8] = [
        ("control", PK_IDX_CL, 5.0),
        ("CL=0", PK_IDX_CL, 0.0),
        ("CL=-1", PK_IDX_CL, -1.0),
        ("CL=+inf", PK_IDX_CL, f64::INFINITY),
        ("CL=NaN", PK_IDX_CL, f64::NAN),
        ("V=-80", PK_IDX_V, -80.0),
        ("V=+inf", PK_IDX_V, f64::INFINITY),
        ("V=NaN", PK_IDX_V, f64::NAN),
    ];
    for pk_model in [
        PkModel::OneCptIv,
        PkModel::OneCptOral,
        PkModel::TwoCptIv,
        PkModel::TwoCptOral,
        PkModel::ThreeCptIv,
        PkModel::ThreeCptOral,
    ] {
        let model = model_for(pk_model);
        let oral =
            matches!(pk_model, PkModel::OneCptOral | PkModel::TwoCptOral | PkModel::ThreeCptOral);
        let subj = subject(if oral { 0.0 } else { 100.0 });
        for (label, idx, val) in cases {
            let mut pk = crate::types::PkParams::default();
            pk.values[PK_IDX_CL] = 5.0;
            pk.values[PK_IDX_V] = 80.0;
            pk.values[PK_IDX_Q] = 3.0;
            pk.values[PK_IDX_V2] = 40.0;
            pk.values[PK_IDX_Q3] = 2.0;
            pk.values[PK_IDX_V3] = 60.0;
            pk.values[PK_IDX_KA] = 1.2;
            pk.values[crate::types::PK_IDX_F] = 1.0;
            pk.values[idx] = val;
            let at = format!("{pk_model:?} {label}");

            let want: Vec<f64> = subj
                .obs_times
                .iter()
                .map(|&t| crate::pk::predict_concentration(pk_model, &subj.doses, t, &pk))
                .collect();
            let got = analytic_static_predictions::<f64>(&model, &subj, &pk, |_| None, &[], &[])
                .unwrap_or_else(|| panic!("{at}: the static recording must serve this subject"));
            // CL and V seeded on two η-tangent axes.
            let jets = analytic_static_predictions::<Dual2<2>>(
                &model,
                &subj,
                &pk,
                |slot| match slot {
                    PK_IDX_CL => Some(Dual2::var(pk.values[PK_IDX_CL], 0)),
                    PK_IDX_V => Some(Dual2::var(pk.values[PK_IDX_V], 1)),
                    _ => None,
                },
                &[],
                &[],
            )
            .unwrap();
            for (j, ((&w, &g), jet)) in want.iter().zip(&got).zip(&jets).enumerate() {
                let t = subj.obs_times[j];
                if w.is_nan() || g.is_nan() {
                    assert!(
                        w.is_nan() && g.is_nan() && jet.value.is_nan(),
                        "{at} t={t}: prediction {w}, recording {g}, jet {}",
                        jet.value
                    );
                    // A `NaN` value with a finite jet lets FOCEI's `H̃` factor and the
                    // subject's `NaN` objective escape the `1e20` repel (#2134): measured
                    // on a 1-cpt oral fit with one subject's covariate `NaN`, OFV `NaN`
                    // with a bare `NaN`, 2e20 with `nan_jet`.
                    assert!(
                        jet.grad.iter().all(|x| x.is_nan()),
                        "{at} t={t}: a NaN recording needs a NaN jet ({:?})",
                        jet.grad
                    );
                    continue;
                }
                let tol = 1e-12 * w.abs().max(1.0);
                assert!(
                    (w - g).abs() <= tol && (w - jet.value).abs() <= tol,
                    "{at} t={t}: prediction {w}, recording {g}, jet {}",
                    jet.value
                );
                if label != "control" {
                    assert_eq!(
                        (jet.value, jet.grad),
                        (0.0, [0.0, 0.0]),
                        "{at} t={t}: a dropped dose records a constant 0"
                    );
                }
            }
            // Non-degeneracy: the control is live and its jet moves with CL.
            if label == "control" {
                assert!(got[2] > 0.1, "{at}: control is inert ({got:?})");
                assert!(
                    jets[2].grad[0].is_finite() && jets[2].grad[0] < 0.0,
                    "{at}: ∂C/∂CL at t = 10 must be finite and negative ({:?})",
                    jets[2].grad
                );
            }
        }
    }
}

/// The degenerate rule lives in the closed forms themselves too, not only in the private
/// dispatchers, so a caller of the exported kernels sees the same convention as
/// `predict_concentration` (#2104 review). Every 1-/2-/3-cpt dispatcher × every dose kind ×
/// every degenerate case returns exactly 0, and on `Dual2` a constant 0 — before, `CL = +inf`
/// passed the kernels' `≤ 0` guards and came back `NaN` (`exp(−inf · 0)`). The f64 public
/// entry points and the superposition state helpers (the peripheral forms) are checked too.
///
/// Mutations (run): restore any one kernel's `cl.val() <= 0.0` term in place of
/// `cl_or_v_degenerate` → the `CL=+inf` rows reaching that kernel die; delete the
/// override ahead of the `F` post-multiply in one dispatcher (`one_cpt_conc_g`,
/// `two_cpt_conc_d`, `three_cpt_conc_d`) → its `F=NaN` / `F=inf` IV and infusion rows die.
#[test]
fn the_exported_kernels_drop_a_degenerate_dose_themselves() {
    use crate::sens::{
        one_cpt::one_cpt_conc_g, three_cpt::three_cpt_conc_g, two_cpt::two_cpt_conc_g,
    };
    let mk = |rate: f64, ss: bool, ii: f64| DoseEvent::new(0.0, 500.0, 1, rate, ss, ii);
    // (dose, oral) — bolus, infusion, oral bolus, and the SS form of each.
    let doses: [(DoseEvent, bool); 6] = [
        (mk(0.0, false, 0.0), false),
        (mk(100.0, false, 0.0), false),
        (mk(0.0, false, 0.0), true),
        (mk(0.0, true, 12.0), false),
        (mk(100.0, true, 12.0), false),
        (mk(0.0, true, 12.0), true),
    ];
    let cases: [(&str, f64, f64); 5] = [
        ("CL=+inf", f64::INFINITY, 80.0),
        ("V=+inf", 5.0, f64::INFINITY),
        ("CL=0", 0.0, 80.0),
        ("CL=-1", -1.0, 80.0),
        ("V=-80", 5.0, -80.0),
    ];
    let (q, v2, q3, v3, ka, f) = (3.0, 40.0, 2.0, 60.0, 1.2, 1.0);
    // `F` too: a dropped dose stays 0 under a `NaN` or infinite `F`, which the dispatchers'
    // post-multiply of the IV and infusion forms would otherwise turn `NaN` — as
    // `predict_concentration` serves 0 there.
    for f_bio in [f, f64::NAN, f64::INFINITY] {
        for (dose, oral) in &doses {
            for (label, cl, v) in cases {
                for t in [0.0, 1.0, 10.0] {
                    let at = format!(
                        "{label} F={f_bio} rate={} ss={} oral={oral} t={t}",
                        dose.rate, dose.ss
                    );
                    let c1 = one_cpt_conc_g::<f64>(dose, t, cl, v, ka, f_bio, *oral);
                    let c2 = two_cpt_conc_g::<f64>(dose, t, cl, v, q, v2, ka, f_bio, *oral);
                    let c3 =
                        three_cpt_conc_g::<f64>(dose, t, cl, v, q, v2, q3, v3, ka, f_bio, *oral);
                    assert_eq!((c1, c2, c3), (0.0, 0.0, 0.0), "{at}: 1/2/3-cpt kernels");
                    // The production predictor is the reference the dispatchers follow.
                    let mut p = crate::types::PkParams::default();
                    p.values[crate::types::PK_IDX_CL] = cl;
                    p.values[crate::types::PK_IDX_V] = v;
                    p.values[crate::types::PK_IDX_KA] = ka;
                    p.values[crate::types::PK_IDX_F] = f_bio;
                    let model = if *oral {
                        crate::types::PkModel::OneCptOral
                    } else {
                        crate::types::PkModel::OneCptIv
                    };
                    let want =
                        crate::pk::predict_concentration(model, std::slice::from_ref(dose), t, &p);
                    assert_eq!(want, 0.0, "{at}: predict_concentration");
                    let d = |x: f64, i: usize| Dual2::<2>::var(x, i);
                    let j2 = two_cpt_conc_g::<Dual2<2>>(
                        dose,
                        Dual2::constant(t),
                        d(cl, 0),
                        d(v, 1),
                        Dual2::constant(q),
                        Dual2::constant(v2),
                        Dual2::constant(ka),
                        Dual2::constant(f_bio),
                        *oral,
                    );
                    assert_eq!((j2.value, j2.grad), (0.0, [0.0; 2]), "{at}: 2-cpt jet");
                }
            }
        }
    }
    // The f64 public wrappers and the state helpers.
    let bolus = mk(0.0, false, 0.0);
    let inf = f64::INFINITY;
    assert_eq!(crate::pk::one_cpt_iv_bolus(&bolus, 0.0, inf, 80.0), 0.0);
    assert_eq!(crate::pk::one_cpt_predict(&bolus, 0.0, inf, 80.0, None, None), 0.0);
    assert_eq!(
        crate::pk::two_compartment::two_cpt_iv_peripheral(&bolus, 1.0, inf, 80.0, q, v2),
        0.0
    );
    assert_eq!(
        crate::pk::two_compartment::two_cpt_oral_peripheral(&bolus, 1.0, inf, 80.0, q, v2, ka, f),
        0.0
    );
    assert_eq!(
        crate::pk::three_compartment::three_cpt_iv_peripherals(
            &bolus, 1.0, inf, 80.0, q, v2, q3, v3
        ),
        [0.0; 2]
    );
    assert_eq!(
        crate::pk::three_compartment::three_cpt_oral_peripherals(
            &bolus, 1.0, inf, 80.0, q, v2, q3, v3, ka, f
        ),
        [0.0; 2]
    );
}

/// The `NaN` half of the rule in the exported kernels: a `NaN` `CL` or `V` on an arrived
/// dose is `NaN` on every 1-/2-/3-cpt dispatcher × dose kind, as `predict_concentration`
/// and the event walk serve it — and 0 before the dose arrives. Before, the 2-cpt infusion
/// forms read the `NaN` disposition (`TwoCpt::new` maps it to `β = 0`) through their
/// numerical-degeneracy guard and returned 0, so `two_cpt_infusion`, `two_cpt_infusion_ss`
/// and `two_cpt_predict` disagreed with the bolus forms and the engines (#2104 review).
///
/// Mutation (run): delete the `superposed_dose_override` check in `two_cpt_infusion_d` →
/// the 2-cpt infusion `NaN` rows die (0 returned).
#[test]
fn the_exported_kernels_serve_a_nan_clearance_or_volume_as_nan() {
    use crate::sens::{
        one_cpt::one_cpt_conc_g, three_cpt::three_cpt_conc_g, two_cpt::two_cpt_conc_g,
    };
    let mk = |rate: f64, ss: bool, ii: f64| DoseEvent::new(0.0, 500.0, 1, rate, ss, ii);
    let doses: [(DoseEvent, bool); 6] = [
        (mk(0.0, false, 0.0), false),
        (mk(100.0, false, 0.0), false),
        (mk(0.0, false, 0.0), true),
        (mk(0.0, true, 12.0), false),
        (mk(100.0, true, 12.0), false),
        (mk(0.0, true, 12.0), true),
    ];
    let (q, v2, q3, v3, ka, f) = (3.0, 40.0, 2.0, 60.0, 1.2, 1.0);
    let nan = f64::NAN;
    for (dose, oral) in &doses {
        for (label, cl, v) in [("CL=NaN", nan, 80.0), ("V=NaN", 5.0, nan)] {
            for t in [0.0, 1.0, 10.0] {
                let at = format!("{label} rate={} ss={} oral={oral} t={t}", dose.rate, dose.ss);
                let c1 = one_cpt_conc_g::<f64>(dose, t, cl, v, ka, f, *oral);
                let c2 = two_cpt_conc_g::<f64>(dose, t, cl, v, q, v2, ka, f, *oral);
                let c3 = three_cpt_conc_g::<f64>(dose, t, cl, v, q, v2, q3, v3, ka, f, *oral);
                assert!(
                    c1.is_nan() && c2.is_nan() && c3.is_nan(),
                    "{at}: 1/2/3-cpt kernels gave {c1}, {c2}, {c3}"
                );
                // And a `NaN` jet, not a zero one (see the static-recording test).
                let d = |x: f64, i: usize| Dual2::<2>::var(x, i);
                let k = Dual2::<2>::constant;
                let jets = [
                    one_cpt_conc_g(dose, k(t), d(cl, 0), d(v, 1), k(ka), k(f), *oral),
                    two_cpt_conc_g(dose, k(t), d(cl, 0), d(v, 1), k(q), k(v2), k(ka), k(f), *oral),
                    three_cpt_conc_g(
                        dose,
                        k(t),
                        d(cl, 0),
                        d(v, 1),
                        k(q),
                        k(v2),
                        k(q3),
                        k(v3),
                        k(ka),
                        k(f),
                        *oral,
                    ),
                ];
                for (n, j) in jets.iter().enumerate() {
                    assert!(
                        j.grad.iter().all(|x| x.is_nan()),
                        "{at}: {}-cpt jet {:?}",
                        n + 1,
                        j.grad
                    );
                }
            }
            // Before the arrival nothing has been given: 0, not `NaN`.
            let before = one_cpt_conc_g::<f64>(dose, -1.0, cl, v, ka, f, *oral)
                + two_cpt_conc_g::<f64>(dose, -1.0, cl, v, q, v2, ka, f, *oral)
                + three_cpt_conc_g::<f64>(dose, -1.0, cl, v, q, v2, q3, v3, ka, f, *oral);
            assert_eq!(before, 0.0, "{label}: before the arrival");
        }
    }
    // The public f64 entry points the review named, and the state helpers.
    let infusion = mk(100.0, false, 0.0);
    let infusion_ss = mk(100.0, true, 12.0);
    let bolus = mk(0.0, false, 0.0);
    for (cl, v) in [(nan, 80.0), (5.0, nan)] {
        for t in [0.0, 1.0, 10.0] {
            assert!(crate::pk::two_cpt_infusion(&infusion, t, cl, v, q, v2).is_nan());
            assert!(crate::pk::two_cpt_infusion_ss(&infusion_ss, t, cl, v, q, v2).is_nan());
            assert!(crate::pk::two_cpt_predict(&infusion, t, cl, v, q, v2, None, None).is_nan());
            assert!(crate::pk::one_cpt_predict(&bolus, t, cl, v, None, None).is_nan());
        }
        assert!(
            crate::pk::two_compartment::two_cpt_iv_peripheral(&bolus, 1.0, cl, v, q, v2).is_nan()
        );
        assert!(crate::pk::three_compartment::three_cpt_iv_peripherals(
            &bolus, 1.0, cl, v, q, v2, q3, v3
        )
        .iter()
        .all(|x| x.is_nan()));
    }
}

/// The transit / inverse-Gaussian closed forms reach the same values as the six IV / oral
/// models through their own kernels: since #2221 (#2134) a `NaN` `CL` or `V` serves `NaN`
/// there, and a non-positive or infinite one the non-physical penalty, 0. #2104's override
/// stays gated to the six IV / oral models (`cl_v_rule_governs`), since #2134 owns these
/// kernels' handling (their walk, `nan_onset`, and their `NaN` jets) — so no value here can
/// tell the gate apart; this pins that the two conventions agree.
#[test]
fn transit_and_ig_agree_with_the_rule_through_their_own_kernels() {
    let doses = [DoseEvent::new(0.0, 500.0, 1, 0.0, false, 0.0)];
    for model in
        [PkModel::OneCptTransit, PkModel::TwoCptTransit, PkModel::OneCptIg, PkModel::TwoCptIg]
    {
        for (label, idx) in [("CL", PK_IDX_CL), ("V", PK_IDX_V)] {
            let mut pk = crate::types::PkParams::default();
            pk.values[PK_IDX_CL] = 5.0;
            pk.values[PK_IDX_V] = 80.0;
            pk.values[PK_IDX_Q] = 3.0;
            pk.values[PK_IDX_V2] = 40.0;
            pk.values[crate::types::PK_IDX_F] = 1.0;
            pk.values[crate::types::PK_IDX_N] = 3.0;
            pk.values[crate::types::PK_IDX_MTT] = 2.0;
            pk.values[crate::types::PK_IDX_MAT] = 2.0;
            pk.values[crate::types::PK_IDX_CV2] = 0.3;
            let live = crate::pk::predict_concentration(model, &doses, 4.0, &pk);
            assert!(live > 0.0, "{model:?}: fixture is live ({live})");
            for x in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
                pk.values[idx] = x;
                let c = crate::pk::predict_concentration(model, &doses, 4.0, &pk);
                if x.is_nan() {
                    assert!(c.is_nan(), "{model:?} {label}={x}: {c}, not NaN");
                } else {
                    assert_eq!(c, 0.0, "{model:?} {label}={x}");
                }
            }
        }
    }
}

/// Elapsed time since a dose's *lagged* arrival, as a dual carrying the lagtime
/// sensitivity (`∂elapsed/∂lagtime = −1`). Mirrors `crate::pk::predict_concentration`:
/// the dose contributes from `dose.time + lagtime` onward, and a steady-state
/// dose additionally shows its pre-arrival tail, the previous interval's pulse at
/// `t_eff − II`. Returns `None` when the dose does not contribute at `t_obs`. `lag_d` is the
/// seeded lagtime dual; `lag_val` its value (kept separate to branch on `.val()` without a
/// borrow).
///
/// An `SS=1` dose whose lag is past `II` is not served here: its callers take
/// [`ss_lag_past_ii`] there, so a pre-arrival tail is at most one interval old and its
/// elapsed time `t_obs − dose.time + II − lag` is in `[0, II)`.
#[inline]
fn lagged_elapsed<T: PkNum>(dose: &DoseEvent, t_obs: f64, lag_val: f64, lag_d: T) -> Option<T> {
    if arrived(dose, t_obs, lag_val, lag_d) {
        // `elapsed = (t_obs − dose.time) − lagtime`.
        Some(T::from_f64(t_obs - dose.time) - lag_d)
    } else if dose.ss && dose.ii > 0.0 && t_obs >= dose.time {
        Some(T::from_f64(t_obs - dose.time + dose.ii) - lag_d)
    } else {
        None
    }
}

/// An `SS=1` dose whose lag is past `II`, as `crate::pk::predict_concentration` and
/// `crate::pk::analytical_state_at_times` read it (#1121, #3028): the train from its pulse on
/// the record (`crate::dosing::ss_seed_phase` is `0`), plus the one real dose arriving at
/// `t_eff` once it has — `(ss_elapsed, arrival_elapsed)`. `None` for every other dose, which
/// [`lagged_elapsed`] serves (#1353: its wrap and collapsed arrival put the jets ~19 % from
/// these predictions, the outer gradient 100 % off).
#[inline]
fn ss_lag_past_ii<T: PkNum>(
    dose: &DoseEvent, t_obs: f64, lag_val: f64, lag_d: T,
) -> Option<(T, Option<T>)> {
    if !(dose.ss
        && dose.ii > 0.0
        && t_obs >= dose.time
        && !crate::dosing::ss_arrival_is_trough_g(dose, lag_d))
    {
        return None;
    }
    let since = T::from_f64(t_obs - dose.time);
    Some((since, arrived(dose, t_obs, lag_val, lag_d).then(|| since - lag_d)))
}

/// The elapsed times `dose` is superposed at by `t_obs`: [`ss_lag_past_ii`]'s pair past
/// `lag = II`, else [`lagged_elapsed`]'s one term (the only route to it). `None`: no term.
#[inline]
fn lagged_terms<T: PkNum>(
    dose: &DoseEvent, t_obs: f64, lag_val: f64, lag_d: T,
) -> Option<(T, Option<T>)> {
    ss_lag_past_ii(dose, t_obs, lag_val, lag_d)
        .or_else(|| lagged_elapsed(dose, t_obs, lag_val, lag_d).map(|e| (e, None)))
}

/// The sum over every live dose of its own closed form, each at its own elapsed time: what the
/// recurrence replaced, kept as its reference.
fn superposed<T: PkNum>(
    d: &SeededPkDuals<T>, flags: PkClassFlags, doses: &[DoseEvent], t_obs: f64, reset_floor: f64,
) -> T {
    let mut fd = T::from_f64(0.0);
    let cutoff = crate::dosing::ss_reset_cutoff(doses, t_obs);
    for (k, dose) in doses.iter().enumerate() {
        if !crate::dosing::evid_reset_live(dose.time, reset_floor)
            || !crate::dosing::ss_reset_live(doses, cutoff, k)
        {
            continue;
        }
        let Some((elapsed, arrival)) = lagged_terms(dose, t_obs, d.lag_val, d.lag_d) else {
            continue;
        };
        let conc = |dose: &DoseEvent, t: T| {
            if let Some(disp) = &d.three {
                crate::sens::three_cpt::three_cpt_conc_d(dose, t, disp, d.ka_d, d.f_d, flags.oral)
            } else if let Some(disp) = &d.two {
                crate::sens::two_cpt::two_cpt_conc_d(dose, t, disp, d.ka_d, d.f_d, flags.oral)
            } else {
                crate::sens::one_cpt::one_cpt_conc_g(
                    dose, t, d.cl_d, d.v1_d, d.ka_d, d.f_d, flags.oral,
                )
            }
        };
        fd = fd + conc(dose, elapsed);
        if let Some(a) = arrival {
            let mut single = dose.clone();
            single.ss = false;
            fd = fd + conc(&single, a);
        }
    }
    fd
}

/// The recurrence over the doses ([`DoseHistory`]) is their superposition ([`superposed`]):
/// value, gradient and Hessian in every PK slot, the lag included. Each regimen has residual
/// drug at its later doses. Between them: boluses, two at one time; overlapping infusions read
/// before, at and after their ends; a reset with a lagged dose pending; an `SS=1` record (bolus,
/// infusion, infusions overlapping their interval) between other doses, read before its arrival,
/// with a lag inside its interval and past it; observations out of time order.
///
/// Worst relative error measured: printed; the bound is stated at the assertion.
#[test]
fn a_dose_recurrence_is_the_superposition_of_its_doses() {
    const SLOTS: [usize; 9] = [
        PK_IDX_CL,
        PK_IDX_V,
        PK_IDX_Q,
        PK_IDX_V2,
        PK_IDX_Q3,
        PK_IDX_V3,
        PK_IDX_KA,
        crate::types::PK_IDX_F,
        crate::types::PK_IDX_LAGTIME,
    ];
    let bolus = |t: f64, amt: f64| DoseEvent::new(t, amt, 1, 0.0, false, 0.0);
    let inf = |t: f64, amt: f64, rate: f64| DoseEvent::new(t, amt, 1, rate, false, 0.0);
    let ss = |t: f64, amt: f64, rate: f64| DoseEvent::new(t, amt, 1, rate, true, 12.0);
    let none = f64::NEG_INFINITY;
    let (mut worst, mut at) = (0.0_f64, String::new());
    for (pk_model, oral) in [
        (PkModel::OneCptIv, false),
        (PkModel::OneCptOral, true),
        (PkModel::TwoCptIv, false),
        (PkModel::TwoCptOral, true),
        (PkModel::ThreeCptIv, false),
        (PkModel::ThreeCptOral, true),
    ] {
        let mut regimens = vec![
            (
                vec![bolus(0.0, 500.0), bolus(12.0, 300.0), bolus(12.0, 50.0), bolus(31.0, 400.0)],
                none,
            ),
            (
                vec![bolus(0.0, 500.0), bolus(12.0, 300.0), bolus(23.8, 90.0), bolus(31.0, 400.0)],
                24.0,
            ),
            (
                vec![
                    bolus(0.0, 500.0),
                    ss(12.0, 200.0, 0.0),
                    bolus(24.0, 200.0),
                    bolus(31.0, 100.0),
                ],
                none,
            ),
        ];
        if !oral {
            // The first infusion ends (t = 10) after the second (t = 7) and the bolus.
            let first = vec![inf(0.0, 500.0, 50.0), inf(2.0, 100.0, 20.0), bolus(5.0, 80.0)];
            regimens.push(([first.clone(), vec![inf(20.0, 90.0, 9.0)]].concat(), none));
            // Steady-state infusions of 4 h, and of 30 h: three pulses at once at `II = 12`.
            for rate in [50.0, 20.0 / 3.0] {
                regimens.push((
                    [first.clone(), vec![ss(12.0, 200.0, rate), bolus(24.0, 200.0)]].concat(),
                    none,
                ));
            }
        }
        // A negative lag brings a steady-state train in ahead of its record.
        for lag in [0.0, 0.5, 15.0, -5.0] {
            let mut pk = crate::types::PkParams::default();
            for (s, v) in SLOTS.into_iter().zip([5.0, 80.0, 3.0, 40.0, 2.0, 60.0, 1.2, 0.7, lag]) {
                pk.values[s] = v;
            }
            let flags = PkClassFlags::of(pk_model);
            let d = SeededPkDuals::seed_with(&pk, |slot, v| {
                match SLOTS.iter().position(|&s| s == slot) {
                    Some(k) => Dual2::<9>::var(v, k),
                    None => Dual2::constant(v),
                }
            })
            .with_disposition(flags);
            for (r, (doses, reset)) in regimens.iter().enumerate() {
                for t in [
                    0.0,
                    40.0,
                    1.0,
                    3.0,
                    6.0,
                    7.0 + lag,
                    10.0 + lag,
                    11.0,
                    12.0,
                    12.2,
                    12.0 + lag,
                    13.0,
                    16.0 + lag,
                    18.0 + lag,
                    24.2,
                    25.0,
                    30.0 + lag,
                    31.0 + lag,
                    42.0 + lag,
                    60.0,
                ] {
                    let floor = if t >= *reset { *reset } else { none };
                    let flat = |x: Dual2<9>| {
                        let mut v = vec![x.value];
                        v.extend(x.grad);
                        v.extend(x.hess.iter().flatten());
                        v
                    };
                    let history = d.history(doses, d.disposition(flags));
                    let got = flat(history.concentrations(std::iter::once((t, floor)))[0]);
                    let want = flat(superposed(&d, flags, doses, t, floor));
                    for (c, (g, w)) in got.iter().zip(&want).enumerate() {
                        let err = (g - w).abs() / w.abs().max(1e-3);
                        assert!(
                            err.is_finite(),
                            "{pk_model:?} lag {lag} regimen {r} t={t} {c}: {g} vs {w}"
                        );
                        if err > worst {
                            worst = err;
                            at =
                                format!("{pk_model:?} lag {lag} regimen {r} t={t} {c}: {g} vs {w}");
                        }
                    }
                }
            }
        }
    }
    eprintln!("worst relative error {worst:e} at {at}");
    assert!(worst < 1e-11, "{worst:e} at {at}");
}

/// Every compartment of the recurrence ([`static_states`], [`static_concentrations`]) is the sum
/// over the doses of `pk::single_dose_states`, the same doses at the same elapsed times: each
/// closed form with residual drug at a later dose, two boluses at one time, overlapping
/// infusions, bioavailability 0.7, and a lag inside and past the interval of an `SS=1` record.
///
/// Worst error relative to the compartment's largest value measured: printed; the bound is
/// stated at the assertion.
#[test]
fn every_compartment_of_a_dose_recurrence_is_the_sum_of_its_doses() {
    use crate::pk::single_dose_states;
    use crate::types::{DoseAttrMap, PK_IDX_F, PK_IDX_LAGTIME};
    let dose = |t: f64, amt: f64, rate: f64, ss: bool| {
        DoseEvent::new(t, amt, 1, rate, ss, if ss { 12.0 } else { 0.0 })
    };
    let bolus = vec![
        dose(0.0, 500.0, 0.0, false),
        dose(12.0, 300.0, 0.0, false),
        dose(12.0, 50.0, 0.0, false),
    ];
    let steady = [bolus.clone(), vec![dose(24.0, 200.0, 0.0, true)]].concat();
    let infused = vec![
        dose(0.0, 500.0, 50.0, false),
        dose(2.0, 100.0, 20.0, false),
        dose(5.0, 80.0, 0.0, false),
        dose(24.0, 200.0, 20.0 / 3.0, true),
    ];
    let times = [0.0, 1.0, 5.5, 9.0, 12.0, 14.0, 20.0, 24.0, 25.0, 40.0, 60.0];
    let map = DoseAttrMap::default();
    let mut worst = 0.0_f64;
    for (pk_model, oral) in [
        (PkModel::OneCptIv, false),
        (PkModel::OneCptOral, true),
        (PkModel::TwoCptIv, false),
        (PkModel::TwoCptOral, true),
        (PkModel::ThreeCptIv, false),
        (PkModel::ThreeCptOral, true),
    ] {
        for lag in [0.0, 0.5, 15.0, -5.0] {
            let mut pk = crate::types::PkParams::default();
            for (s, v) in [
                (PK_IDX_CL, 5.0),
                (PK_IDX_V, 80.0),
                (PK_IDX_Q, 3.0),
                (PK_IDX_V2, 40.0),
                (PK_IDX_Q3, 2.0),
                (PK_IDX_V3, 60.0),
                (PK_IDX_KA, 1.2),
                (PK_IDX_F, 0.7),
                (PK_IDX_LAGTIME, lag),
            ] {
                pk.values[s] = v;
            }
            for doses in [&bolus, &steady, &infused] {
                if oral && doses.iter().any(|d| d.is_infusion()) {
                    continue;
                }
                let got = static_states(pk_model, &map, doses, &pk, &times).expect("closed form");
                let mut central = Vec::new();
                static_concentrations(
                    pk_model,
                    &map,
                    doses,
                    &pk,
                    &times,
                    |_| f64::NEG_INFINITY,
                    &mut central,
                );
                let n = pk_model.topology().n_states;
                let want: Vec<Vec<f64>> = times
                    .iter()
                    .map(|&t| {
                        let mut sum = vec![0.0; n];
                        let mut add = |d: &DoseEvent, tau: f64| {
                            for (s, x) in
                                sum.iter_mut().zip(single_dose_states(pk_model, d, tau, &pk, 0.7))
                            {
                                *s += x;
                            }
                        };
                        let cutoff = crate::dosing::ss_reset_cutoff(doses, t);
                        for (k, d) in doses.iter().enumerate() {
                            if !crate::dosing::ss_reset_live(doses, cutoff, k) {
                                continue;
                            }
                            let arrived = d.time + lag <= t;
                            let past = d.ss && lag > d.ii;
                            if d.ss && t >= d.time && (past || !arrived) {
                                add(d, t - d.time + crate::dosing::ss_seed_phase(d, lag));
                            }
                            if arrived {
                                let mut own = d.clone();
                                own.ss = d.ss && !past;
                                add(&own, t - d.time - lag);
                            }
                        }
                        sum
                    })
                    .collect();
                for c in 0..n {
                    let scale = want.iter().map(|s| s[c]).fold(0.0, f64::max); // nan-ok: `got` and `want` are checked finite below
                    assert!(scale > 0.0, "{pk_model:?} lag {lag}: compartment {c} is empty");
                    for (j, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!(g[c].is_finite() && w[c].is_finite());
                        let err = (g[c] - w[c]).abs() / scale;
                        worst = worst.max(err); // nan-ok: both finite, scale > 0
                        assert!(
                            err < 1e-13,
                            "{pk_model:?} lag {lag} compartment {c} at t={}: {} vs {}",
                            times[j],
                            g[c],
                            w[c]
                        );
                    }
                }
                let slot = usize::from(oral);
                for (g, c) in got.iter().zip(&central) {
                    assert_eq!(g[slot].to_bits(), c.to_bits(), "{pk_model:?}: the prediction");
                }
            }
        }
    }
    eprintln!("worst relative error {worst:e}");
}

/// Out-of-domain bioavailabilities and infusion windows a line search can reach read what the
/// dose's own closed form reads: `F` undefined, infinite, zero, negative and so large that a
/// steady-state infusion's pulses overlap a million times, on every dose kind and route.
#[test]
fn a_dose_recurrence_reads_out_of_domain_inputs_as_the_closed_form_does() {
    let mut pk = crate::types::PkParams::default();
    for (s, v) in [(PK_IDX_CL, 5.0), (PK_IDX_V, 80.0), (PK_IDX_KA, 1.2)] {
        pk.values[s] = v;
    }
    let mut undefined = 0;
    for f in [f64::NAN, f64::INFINITY, 0.0, -1.0, 2.4e6] {
        pk.values[crate::types::PK_IDX_F] = f;
        for (pk_model, rate, ss) in [
            (PkModel::OneCptIv, 0.0, false),
            (PkModel::OneCptIv, 0.0, true),
            (PkModel::OneCptIv, 100.0, false),
            (PkModel::OneCptIv, 100.0, true),
            (PkModel::OneCptOral, 0.0, false),
            (PkModel::OneCptOral, 0.0, true),
        ] {
            let dose = DoseEvent::new(0.0, 500.0, 1, rate, ss, if ss { 12.0 } else { 0.0 });
            for t in [0.5, 4.0, 11.0] {
                let doses = std::slice::from_ref(&dose);
                let got = crate::pk::predict_concentration(pk_model, doses, t, &pk);
                let own = crate::pk::single_dose_concentration(pk_model, &dose, t, &pk, f);
                // `F ≤ 0` closes an infusion's window, which the kernel reads as a bolus.
                let closed = rate > 0.0 && f <= 0.0;
                let want = if own < 0.0 || closed { 0.0 } else { own };
                let same = got == want
                    || got.is_nan() && want.is_nan()
                    || (got - want).abs() <= 1e-12 * want.abs();
                assert!(same, "{pk_model:?} rate {rate} ss {ss} F {f} t {t}: {got} vs {want}");
                undefined += usize::from(got.is_nan());
            }
        }
    }
    assert!(undefined > 0, "an undefined F reached no prediction");
}

/// Peripheral parameters outside the domain read 0 wherever their closed form does: every
/// three-compartment dose under `V2 ≤ 0` or `V3 ≤ 0`, and a two-compartment steady state under
/// `V2 ≤ 0` or `Q < 0`. Without the guard the modes read up to 1.1e4 there, or `NaN`.
/// A clearance or central volume without an answer still gives one row per time and one state per
/// compartment, as a readout (`y = central / V`) and a `[derived]` column index them. Mutation: the
/// peripherals not filled up (a fit whose search passed such a point aborted, #3735).
#[test]
fn a_degenerate_clearance_or_volume_keeps_every_row_of_states() {
    let times = [0.5, 1.0, 3.0, 8.0, 24.0];
    let doses = [
        DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
        DoseEvent::new(6.0, 100.0, 1, 0.0, false, 0.0),
    ];
    for (pk_model, n) in [
        (PkModel::OneCptIv, 1),
        (PkModel::OneCptOral, 2),
        (PkModel::TwoCptIv, 2),
        (PkModel::TwoCptOral, 3),
        (PkModel::ThreeCptIv, 3),
        (PkModel::ThreeCptOral, 4),
    ] {
        let states = |moved: Option<(usize, f64)>| {
            let mut pk = crate::types::PkParams::default();
            let slots = [PK_IDX_CL, PK_IDX_V, PK_IDX_Q, PK_IDX_V2, PK_IDX_Q3, PK_IDX_V3, PK_IDX_KA];
            let base = [1.2, 12.0, 3.0, 30.0, 2.0, 60.0, 1.0];
            for (s, v) in slots.into_iter().zip(base).chain(moved) {
                pk.values[s] = v;
            }
            let map = crate::types::DoseAttrMap::default();
            static_states(pk_model, &map, &doses, &pk, &times).expect("closed form")
        };
        let whole = states(None);
        assert!(whole.iter().all(|r| r.len() == n && r[n - 1] > 0.0), "{pk_model:?}: {whole:?}");
        for moved in [
            (PK_IDX_CL, 0.0),
            (PK_IDX_CL, -1.0),
            (PK_IDX_CL, f64::INFINITY),
            (PK_IDX_V, 0.0),
            (PK_IDX_V, -1.0),
            (PK_IDX_V, f64::INFINITY),
        ] {
            let got = states(Some(moved));
            assert_eq!(got.len(), times.len(), "{pk_model:?} {moved:?}");
            let central = usize::from(pk_model.is_oral());
            for r in &got {
                assert_eq!(r.len(), n, "{pk_model:?} {moved:?}");
                assert!(r[central..].iter().all(|&x| x == 0.0), "{pk_model:?} {moved:?}: {r:?}");
            }
        }
    }
}

#[test]
fn out_of_domain_peripherals_read_zero() {
    let slots = [PK_IDX_CL, PK_IDX_V, PK_IDX_Q, PK_IDX_V2, PK_IDX_Q3, PK_IDX_V3, PK_IDX_KA];
    let base = [1.2, 12.0, 3.0, 30.0, 2.0, 60.0, 1.0];
    let read = |model: PkModel, ss: bool, rate: f64, moved: Option<(usize, f64)>| {
        let mut pk = crate::types::PkParams::default();
        for (s, v) in slots.into_iter().zip(base).chain(moved) {
            pk.values[s] = v;
        }
        let dose = DoseEvent::new(0.0, 100.0, 1, rate, ss, if ss { 12.0 } else { 0.0 });
        crate::pk::predict_concentration(model, &[dose], 2.0, &pk)
    };
    use PkModel::{ThreeCptIv, ThreeCptOral, TwoCptIv, TwoCptOral};
    let two = [(PK_IDX_Q, -0.5), (PK_IDX_Q, -40.0), (PK_IDX_V2, -40.0), (PK_IDX_V2, 0.0)];
    let three = [(PK_IDX_V2, -40.0), (PK_IDX_V2, 0.0), (PK_IDX_V3, -40.0), (PK_IDX_V3, 0.0)];
    for (model, ss, rate, moves) in [
        (TwoCptIv, true, 0.0, two),
        (TwoCptIv, true, 25.0, two),
        (TwoCptOral, true, 0.0, two),
        (ThreeCptIv, false, 0.0, three),
        (ThreeCptIv, false, 25.0, three),
        (ThreeCptIv, true, 0.0, three),
        (ThreeCptOral, false, 0.0, three),
        (ThreeCptOral, true, 0.0, three),
    ] {
        assert!(read(model, ss, rate, None) > 0.1, "{model:?} ss {ss} rate {rate}: no drug");
        for moved in moves {
            let c = read(model, ss, rate, Some(moved));
            assert_eq!(c, 0.0, "{model:?} ss {ss} rate {rate} slot {} = {}", moved.0, moved.1);
        }
    }
}

/// An infusion never reaches the depot, whether its window is resolved, still modeled
/// (`RATE=-2`, whose duration reads 0 until then) or closed by `F2 ≤ 0`; and a closed one
/// delivers nothing anywhere.
#[test]
fn an_infusion_into_the_central_compartment_never_enters_the_depot() {
    let oral = || DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
    let central = |rate: f64| DoseEvent::new(12.0, 100.0, 2, rate, false, 0.0);
    let modeled = DoseEvent { rate_mode: crate::types::RateMode::ModeledDuration, ..central(0.0) };
    assert!(modeled.is_infusion() && modeled.duration == 0.0, "an unresolved window");
    let mut pk = crate::types::PkParams::default();
    for (s, v) in [(PK_IDX_CL, 1.0), (PK_IDX_V, 10.0), (PK_IDX_KA, 0.3)] {
        pk.values[s] = v;
    }
    let depot = |doses: Vec<DoseEvent>| {
        let s = Subject { doses, obs_times: vec![6.0, 13.0, 20.0], ..Default::default() };
        closed_form_depot_amounts_g::<f64>(&s, &pk, &|_, v| v)
    };
    let alone = depot(vec![oral()]);
    assert!(alone[2] > 0.1, "the oral dose is still absorbing");
    for (label, d) in [("fixed", central(25.0)), ("modeled", modeled)] {
        for (got, want) in depot(vec![oral(), d]).iter().zip(&alone) {
            // The infusion's own events split the decay's exponential: 3e-15 measured.
            assert!((got - want).abs() < 1e-13 * want, "{label}: {got} vs {want}");
        }
    }

    // `F` of the infusion's own compartment closes its window.
    let mut closed = pk;
    closed.values[crate::types::PK_IDX_F] = 0.0;
    let d = DoseEvent::new(0.0, 100.0, 1, 25.0, false, 0.0);
    let read = |f: f64, d: &DoseEvent| {
        closed.values[crate::types::PK_IDX_F] = f;
        crate::pk::predict_concentration(PkModel::OneCptIv, std::slice::from_ref(d), 3.0, &closed)
    };
    let mut read = read;
    assert!(read(1.0, &d) > 1.0);
    let steady = DoseEvent::new(0.0, 100.0, 1, 25.0, true, 12.0);
    for f in [0.0, -0.5] {
        assert_eq!((read(f, &d), read(f, &steady)), (0.0, 0.0), "F = {f}");
    }
}
