//! #3595 — a read on an EVID=3 reset whose `EVENT_MATCH_TOL` band also holds a later dose. Each
//! event fires at the last break at or before it, so the read at the reset sees the reset and
//! not the dose, and every later read sees the dose. Three defects broke that, each pinned on
//! its own engine against a closed form computed outside the engines:
//!
//! - **A** — the 1e-15 dedup merged a record at `t⁻` (the reader's placement, #614) into the
//!   dose's break at `t` when `t − t⁻ < 1e-15` (`t ≤ 8`); the dose then fired at the record's
//!   break. Local to `build_segment_break_times` (dense and threshold walks) and `integrate_g`.
//! - **B** — `integrate_g` (the static dual walk, the objective) matched resets and doses by the
//!   band alone, with no successor bound, so a dose later in the band fired at the reset's break.
//! - **C** — a reset fired at every break within the band, later ones included (no apply-once
//!   mask), so it re-fired at a later dose's own break and wiped that dose for every later read.
//!
//! Model: `hazard = H0·exp(BETA·central/V)`, `H0 = 0.05`, `BETA = 0.1`, `V = 10`, `CL = 1` at
//! `η = 0`, dose 100 at 0. After the reset `central = 0`, so `h = H0`; one dose of 100 after it
//! gives `h(t + 1) = 0.05·exp(e^{−0.1})`, two give `0.05·exp(2·e^{−0.1})`.

use super::*;
use crate::types::{EndpointLikelihood, HazardSpec, ObsRecord};
use std::io::Write;

const MODEL: &str = r"
[parameters]
  theta TVCL(1.0, FIX)
  theta TVV(10.0, FIX)
  theta TVH0(0.05, FIX)
  theta TVBETA(0.1, FIX)
  omega ETA_CL ~ 0.04 FIX
  sigma ADD ~ 0.04 FIX
[individual_parameters]
  CL   = TVCL * exp(ETA_CL)
  V    = TVV
  H0   = TVH0
  BETA = TVBETA
[structural_model]
  ode(obs_cmt=central, states=[central])
[odes]
  d/dt(central) = -(CL / V) * central
[scaling]
  obs_scale = V
[event_model]
  cmt    = 2
  hazard = H0 * exp(BETA * (central / V))
[error_model]
  DV ~ additive(ADD)
[fit_options]
  ode_reltol = 1e-10
  ode_abstol = 1e-12
";

/// The same model reading `TIME` (`CL·(1 + 0·TIME)`), which takes the event-driven dual walk
/// (`integrate_tvcov_g`, exact sort): the control that pins the untouched engine.
fn twin_model() -> String {
    MODEL.replace("CL   = TVCL * exp(ETA_CL)", "CL   = TVCL * exp(ETA_CL) * (1.0 + 0.0 * TIME)")
}

/// `h` after the reset with `n` doses of 100 at the reset time, read `s` later, at `η`.
fn h_closed(n: f64, s: f64, eta: f64) -> f64 {
    0.05 * (0.1 * n * 100.0 * (-(eta.exp() / 10.0) * s).exp() / 10.0).exp()
}

fn load(model: &CompiledModel, data: &str) -> Subject {
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(data.as_bytes()).unwrap();
    use crate::io::datareader::{read_nonmem_csv_routed, ObsRouting};
    let tte = model
        .endpoints
        .iter()
        .filter_map(|(&c, ep)| matches!(ep, EndpointLikelihood::Tte { .. }).then_some(c))
        .collect();
    let routing = ObsRouting::tte_and_discrete(&tte, &Default::default());
    let (pop, _) =
        read_nonmem_csv_routed(f.path(), None, None, &[], None, None, &routing, &[]).unwrap();
    pop.subjects.into_iter().next().unwrap()
}

fn chz_of(model: &CompiledModel) -> usize {
    model
        .endpoints
        .iter()
        .find_map(|(_, ep)| match ep {
            EndpointLikelihood::Tte {
                hazard: HazardSpec::OdeAccumulated { chz_state }, ..
            } => Some(*chz_state),
            _ => None,
        })
        .unwrap()
}

/// The plain CSV: dose 100 at 0, then `EVID=3`, a Gaussian observation, an exact TTE event and
/// a dose of 100, all at `TIME = t`.
fn tie_csv(t: f64) -> String {
    format!(
        "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n1,0,.,1,100,1,0,1\n1,{t},.,3,.,1,0,1\n\
         1,{t},5,0,.,1,0,0\n1,{t},1,0,0,2,0,0\n1,{t},.,1,100,1,0,1\n"
    )
}

/// A geometry built on the reader's subject: the reset at `r` (none when `None`), both records
/// at `e`, and the doses after the first at `doses`.
fn geometry(base: &Subject, r: Option<f64>, e: f64, doses: &[f64]) -> Subject {
    let mut s = base.clone();
    match r {
        Some(r) => s.reset_times = vec![r],
        None => {
            s.reset_times.clear();
            s.reset_covariates.clear();
            s.reset_occasions.clear();
        }
    }
    s.obs_times.iter_mut().for_each(|o| *o = e);
    for rec in s.obs_records.iter_mut() {
        if let ObsRecord::Event { time, .. } = rec {
            *time = e;
        }
    }
    let template = base.doses[1].clone();
    s.doses.truncate(1);
    s.dose_covariates.truncate(1);
    s.dose_occasions.truncate(1);
    for &d in doses {
        let mut dose = template.clone();
        dose.time = d;
        s.doses.push(dose);
        if base.dose_covariates.len() > 1 {
            s.dose_covariates.push(base.dose_covariates[1].clone());
        }
        if base.dose_occasions.len() > 1 {
            s.dose_occasions.push(base.dose_occasions[1]);
        }
    }
    s
}

fn event_time(s: &Subject) -> f64 {
    s.obs_records
        .iter()
        .find_map(|r| if let ObsRecord::Event { time, .. } = r { Some(*time) } else { None })
        .unwrap()
}

/// `h` at `times` on the dense pass and on the dual walk.
fn reads(model: &CompiledModel, s: &Subject, times: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let chz = chz_of(model);
    let theta = model.default_params.theta.clone();
    let (_, dense) = ode_cumhaz_hazard(model, s, chz, &theta, &[0.0], times);
    let (_, dual) =
        crate::sens::ode_provider::adjoint::ode_states_at_g::<f64>(model, s, &theta, &[0.0], times)
            .and_then(|w| {
                crate::sens::ode_provider::adjoint::cumhaz_hazard_from_states(
                    model, s, chz, times, &w,
                )
            })
            .expect("the dual walk serves the subject");
    (dense, dual)
}

/// One row of the T1 table: a geometry and its closed-form `h(te)`, `h(te + 1)`.
struct Cell {
    name: &'static str,
    subject: Subject,
    want: [f64; 2],
}

fn cells(base: &Subject, t: f64) -> Vec<Cell> {
    let (one, two) = (h_closed(1.0, 1.0, 0.0), h_closed(2.0, 1.0, 0.0));
    let tm = t.next_down();
    // G3/G6 dose 1e-9 or 5e-13 later: `h` moves by `|dh/dt|·δ`, far below the tolerance.
    let no_reset_te = 0.05 * (-0.1 * t).exp().exp();
    let no_reset_next = 0.05 * ((-0.1 * (t + 1.0)).exp() + 2.0 * (-0.1f64).exp()).exp();
    vec![
        Cell { name: "G0 reader as-is", subject: base.clone(), want: [0.05, one] },
        // G1 is G0 hand-built: today the reader already places the reset, the observation and
        // the event at `t⁻` and the dose at `t`, so the two are the same subject. G1 keeps that
        // geometry under test if the reader's placement changes (#3593).
        Cell {
            name: "G1 r=e=t⁻ d=t",
            subject: geometry(base, Some(tm), tm, &[t]),
            want: [0.05, one],
        },
        Cell {
            name: "G2 r=e=t d=t+1e-13",
            subject: geometry(base, Some(t), t, &[t + 1e-13]),
            want: [0.05, one],
        },
        Cell {
            name: "G5 r=e=t d=t+1e-13,t+5e-13",
            subject: geometry(base, Some(t), t, &[t + 1e-13, t + 5e-13]),
            want: [0.05, two],
        },
        Cell {
            name: "G3 ctl d=t+1e-9",
            subject: geometry(base, Some(t), t, &[t + 1e-9]),
            want: [0.05, one],
        },
        Cell {
            name: "G4 ctl no dose",
            subject: geometry(base, Some(t), t, &[]),
            want: [0.05, 0.05],
        },
        Cell {
            name: "G6 ctl G5 no reset",
            subject: geometry(base, None, t, &[t + 1e-13, t + 5e-13]),
            want: [no_reset_te, no_reset_next],
        },
    ]
}

/// T1: every geometry at `t ∈ {6, 20, 1000}`, read at the event and one unit later, on the dense
/// pass and the static dual walk; then the event-driven twin as a control. All failing cells are
/// listed in one message, so a reverted fix shows exactly which cells it reddens: reverting A
/// reds G0/G1 at `t = 6`; B, the dual's G0/G1/G2/G5; C, G5 on the side reverted.
#[test]
fn a_read_on_a_reset_sees_the_reset_and_every_later_read_sees_the_dose() {
    // Measured worst: 9.1e-11 relative (the solve's own error over one unit at reltol 1e-10).
    const TOL: f64 = 1e-9;
    let mut bad = Vec::new();
    let mut worst = 0.0f64;
    for (twin, src) in [(false, MODEL.to_string()), (true, twin_model())] {
        let model = crate::parser::model_parser::parse_model_string(&src).unwrap();
        for t in [6.0f64, 20.0, 1000.0] {
            let base = load(&model, &tie_csv(t));
            for cell in cells(&base, t) {
                let s = &cell.subject;
                let walk = crate::sens::ode_provider::adjoint::static_hazard_walk(&model, s);
                assert_eq!(
                    walk, !twin,
                    "{}: the static model takes the static dual walk",
                    cell.name
                );
                let te = event_time(s);
                let (dense, dual) = reads(&model, s, &[te, te + 1.0]);
                for (engine, got) in [("dense", &dense), ("dual", &dual)] {
                    // The twin's dense pass is the same engine as the static one: only its dual
                    // walk is a different engine.
                    if twin && engine == "dense" {
                        continue;
                    }
                    for k in 0..2 {
                        assert!(got[k].is_finite(), "{} {engine} t={t}: {got:?}", cell.name);
                        let rel = (got[k] - cell.want[k]).abs() / cell.want[k];
                        assert!(
                            rel.is_finite(),
                            "{} {engine} t={t}: want {}",
                            cell.name,
                            cell.want[k]
                        );
                        worst = worst.max(rel);
                        if rel > TOL {
                            let side = ["te", "te+1"][k];
                            let walk = if twin { "event-driven" } else { engine };
                            bad.push(format!(
                                "{} {walk} t={t} {side}: {} want {}",
                                cell.name, got[k], cell.want[k]
                            ));
                        }
                    }
                }
            }
        }
    }
    eprintln!("T1 worst relative error {worst:.2e}");
    assert!(bad.is_empty(), "{} cells off the closed form:\n{}", bad.len(), bad.join("\n"));
}

/// The single-instant subject (dose and event both at 5, nothing else): the walk duplicates its
/// one break, so the successor of the first is the break itself, and the dose fires at the last
/// one (no successor). Every engine reads post-dose, `0.05·e`. A guard, not a regression test:
/// it also passes on `main` (#3595 audit 1, row 10); it pins B's `None` successor, which a
/// guard on `t_next == t_start` would break.
#[test]
fn a_dose_at_the_only_instant_still_fires() {
    let mut worst = 0.0f64;
    for src in [MODEL.to_string(), twin_model()] {
        let model = crate::parser::model_parser::parse_model_string(&src).unwrap();
        let s =
            load(&model, "ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n1,5,.,1,100,1,0,1\n1,5,1,0,0,2,0,0\n");
        let te = event_time(&s);
        let (dense, dual) = reads(&model, &s, &[te]);
        let want = 0.05 * 1f64.exp();
        for got in [dense[0], dual[0]] {
            let rel = (got - want).abs() / want;
            assert!(rel.is_finite(), "h(5) = {got}");
            worst = worst.max(rel);
            // Measured 0.0: the read is at the dose instant, nothing is integrated.
            assert!(rel < 1e-15, "h(5) = {got}, want {want}");
        }
    }
    eprintln!("single instant: worst relative error {worst:.2e}");
}

/// `∫_a^b f` by composite Simpson, `n` (even) panels.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut acc = f(a) + f(b);
    for i in 1..n {
        acc += f(a + i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    acc * h / 3.0
}

/// T3: the static dual walk's exact η-gradient and θ-score match Richardson differences of the
/// production objective, `η = 0.1`, and its value matches the closed form, so a walk that loses
/// or misplaces a dose dies on the value, not only on parity:
///
/// - G2 and G5 at `t = 20`, the event moved to `t + 1` so the objective reads the post-dose
///   state: `−ln h(t+1) + ∫_t^{t+1} h`, plus the `H(t)` before the reset, which carries through
///   it (#3801). When the reset restarts `TIME` it does not (the `restart` arm).
/// - G1 at `t = 6` (record and reset at `t⁻`, dose at `t`): A's record lookup in `integrate_g`'s
///   dedup, on the dual type. The event reads the reset, `h = H0` for every η, so the objective
///   is `−ln H0` plus the carried `H(t)`; in the restart arm its η-gradient is 0 (asserted, not
///   live), the θ-score is live in `H0` (`−1/H0`), and its `BETA` component is 0 only if the
///   dose is not seen.
///
/// Both dual walks: the static one, and the event-driven one on the `TIME`-reading twin.
#[test]
fn the_dual_walk_is_exact_across_a_reset_band() {
    for (src, static_walk) in [(MODEL.to_string(), true), (twin_model(), false)] {
        for restart in [false, true] {
            dual_walk_across_a_reset_band(&src, static_walk, restart);
        }
    }
}

fn dual_walk_across_a_reset_band(src: &str, static_walk: bool, restart: bool) {
    let model = crate::parser::model_parser::parse_model_string(src).unwrap();
    let theta = model.default_params.theta.clone();
    let eta = [0.1];
    let mut rows = Vec::new();
    let carried = |t: f64| match restart {
        true => 0.0,
        false => simpson(|x| h_closed(1.0, x, eta[0]), 0.0, t, 20_000),
    };
    let t = 20.0;
    let base = load(&model, &tie_csv(t));
    for (name, doses, n) in [("G2", vec![t + 1e-13], 1.0), ("G5", vec![t + 1e-13, t + 5e-13], 2.0)]
    {
        let mut s = geometry(&base, Some(t), t, &doses);
        for rec in s.obs_records.iter_mut() {
            if let ObsRecord::Event { time, .. } = rec {
                *time = t + 1.0;
            }
        }
        let h = |x: f64| h_closed(n, x, eta[0]);
        rows.push((name, s, -h(1.0).ln() + simpson(h, 0.0, 1.0, 2000) + carried(t), true));
    }
    let t6 = 6.0f64;
    let tm = t6.next_down();
    let g1 = geometry(&load(&model, &tie_csv(t6)), Some(tm), tm, &[t6]);
    rows.push(("G1 t=6", g1, -(0.05f64.ln()) + carried(t6), !restart));
    let mut worst_v = 0.0f64;
    let mut worst_g = 0.0f64;
    for (name, mut s, want, eta_live) in rows {
        if restart {
            s.restart_times = s.reset_times.clone();
        }
        let walk = crate::sens::ode_provider::adjoint::static_hazard_walk(&model, &s);
        assert_eq!(walk, static_walk, "{name}");
        let nll = |th: &[f64], e: &[f64]| {
            let mut acc = 0.0;
            crate::stats::likelihood::accumulate_non_gaussian_nll(
                &model, &s, th, e, None, 1.0, &mut acc,
            );
            acc
        };
        let v_ref = nll(&theta, &eta);
        let off = (v_ref - want).abs() / want.abs();
        assert!(off.is_finite(), "{name}: objective {v_ref}, closed form {want}");
        worst_v = worst_v.max(off);
        let rich = |f: &dyn Fn(f64) -> f64, x: f64| {
            let d = |h: f64| (f(x + h) - f(x - h)) / (2.0 * h);
            let h = 1e-3 * x.abs().max(1e-1);
            (4.0 * d(h / 2.0) - d(h)) / 3.0
        };
        let (v, g) = tte_subject_eta_grad(&model, &s, &theta, &eta).expect("exact");
        assert!(v.is_finite() && g[0].is_finite() && v_ref.is_finite());
        worst_v = worst_v.max((v - v_ref).abs() / (1.0 + v_ref.abs()));
        let fd = rich(&|x| nll(&theta, &[x]), eta[0]);
        assert!(fd.is_finite());
        if eta_live {
            assert!(fd.abs() > 1e-3, "{name}: η is live ({fd:.2e})");
        } else {
            assert!(
                fd.abs() < 1e-9 && g[0].abs() < 1e-12,
                "{name}: η is dead ({fd:.2e}, {})",
                g[0]
            );
        }
        worst_g = worst_g.max((g[0] - fd).abs() / (1.0 + fd.abs()));
        let (_, gt) =
            crate::sens::ode_provider::adjoint::non_gaussian_theta_score(&model, &s, &theta, &eta)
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
    eprintln!("reset-band dual walk: value {worst_v:.2e}, gradients {worst_g:.2e}");
    // Measured: value 7.6e-13 (the solve against the closed form), gradients 1.4e-11
    // (Richardson's own error at these tolerances).
    assert!(worst_v < 1e-11, "value {worst_v:.2e}");
    assert!(worst_g < 1e-10, "gradient {worst_g:.2e}");
}

/// T4: the threshold walk behind `simulate()`'s event times, on G5 at `t = 6`: a reset, then two
/// doses. `H` carries through the reset (#3801), so with the threshold at the closed-form
/// `H(t) + ∫_t^{t+3} h` it crosses at `t + 3`. When the reset restarts `TIME`, `H` starts at 0
/// there, and `∫_t^{t+3} h` alone (above `H(t)`, so the walk cannot cross earlier) is the
/// threshold; `simulate()` refuses that subject (`validate_tte_simulatable`).
/// Reverting C in `apply_segment_boundary` re-fires the reset at the doses' breaks and loses
/// both, so `H` grows at `H0` and crosses far later.
#[test]
fn the_threshold_walk_keeps_the_doses_after_a_reset() {
    use crate::ode::ThresholdOutcome;
    let model = crate::parser::model_parser::parse_model_string(MODEL).unwrap();
    let chz = chz_of(&model);
    let theta = model.default_params.theta.clone();
    let t = 6.0;
    let base = load(&model, &tie_csv(t));
    let mut s = geometry(&base, Some(t), t, &[t + 1e-13, t + 5e-13]);
    let after = simpson(|x| h_closed(2.0, x, 0.0), 0.0, 3.0, 6000);
    let pre_reset = simpson(|x| 0.05 * (-0.1 * x).exp().exp(), 0.0, t, 12000);
    assert!(after > pre_reset, "{after} must exceed H(t⁻) = {pre_reset}");
    for restart in [false, true] {
        let threshold = if restart { after } else { pre_reset + after };
        if restart {
            s.restart_times = s.reset_times.clone();
        }
        let pk = EndpointStatePk::new(&model, &s, &theta, &[0.0]);
        let ode = model.ode_spec.as_ref().unwrap();
        let got = crate::ode::predictions::ode_solve_until_chz_threshold(
            ode,
            pk.disposition(),
            pk.init_reads(),
            pk.dose_reads(),
            &s,
            chz,
            threshold,
            t + 30.0,
        );
        let ThresholdOutcome::Crossed(tc) = got else { panic!("no crossing: {got:?}") };
        eprintln!("T4: crossing off by {:.2e}", tc - (t + 3.0));
        // Measured 1.6e-7 (the root find's tolerance on top of the solve's, over 3 units).
        assert!((tc - (t + 3.0)).abs() < 5e-7, "crossing at {tc}, closed form {}", t + 3.0);
    }
}

/// T2: A's local dedup keeps a record's break beside a bit-distinct sub-1e-15 event, whichever
/// side the record is on, and still merges two events and bit-equal duplicates. The shared
/// `dedup_breaks_keeping_records` (#2123) still merges a record into a non-record neighbour:
/// the adaptive driver's refusal of a record merged into a derived break depends on that.
#[test]
fn a_record_keeps_its_break_beside_a_sub_tolerance_event() {
    use crate::ode::predictions::{
        dedup_breaks_keeping_record_neighbours, dedup_breaks_keeping_records,
    };
    let t = 6.0f64;
    let tm = t.next_down();
    assert!(t - tm < 1e-15, "the fixture needs a sub-1e-15 ULP");
    let local = |breaks: &[f64], records: &[f64]| {
        let mut v = breaks.to_vec();
        dedup_breaks_keeping_record_neighbours(&mut v, |x: f64| {
            records.iter().any(|r| r.to_bits() == x.to_bits())
        });
        v
    };
    // The record first (the reader's placement), then the record last.
    assert_eq!(local(&[tm, t], &[tm]), vec![tm, t]);
    assert_eq!(local(&[tm, t], &[t]), vec![tm, t]);
    // A record between two events, all within 1e-15: each keeps its break.
    let tp = t.next_up();
    assert_eq!(local(&[tm, t, tp], &[t]), vec![tm, t, tp]);
    // Two events merge into the earlier; a bit-equal record pair merges too.
    assert_eq!(local(&[tm, t], &[]), vec![tm]);
    assert_eq!(local(&[t, t], &[t]), vec![t]);
    // Beyond 1e-15 nothing merges.
    assert_eq!(local(&[t, t + 1e-13], &[]), vec![t, t + 1e-13]);

    let records: std::collections::HashSet<u64> = [tm.to_bits()].into_iter().collect();
    let mut shared = vec![tm, t];
    dedup_breaks_keeping_records(&mut shared, &records);
    assert_eq!(shared, vec![tm], "the shared helper still merges a record into an event");
}
