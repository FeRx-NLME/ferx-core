//! Tier-1 tests for the transit/IG absorption walk (#1560).
//!
//! Two independent references per fixture: the committed pure-stdlib quadratures
//! (`tests/data/absorption_walk_1cpt_quadrature.{py,csv}` for 1-cpt, and #1569's
//! `absorption_fixed_at_dose_quadrature.{py,csv}` for 2-cpt), and the ODE twin at
//! `ode_reltol = 1e-12`. The walk shares no code with either: the quadrature integrates the
//! kernel density numerically, and the twin integrates the `transit()`/`igd()` forcing.
#[allow(unused_imports)]
use ferx_model::internal::*;
// --- the imports of the original parent module (relocated test, #3041) ---
use ferx_model::pk::analytical_absorption::windowed_tilted_term;
use ferx_model::pk::analytical_absorption::IgAbsorption;
use ferx_model::pk::analytical_absorption::TiltedAbsorption;
use ferx_model::pk::analytical_absorption::TransitAbsorption;
use ferx_model::pk::event_driven::is_record;
use ferx_model::pk::event_driven::EventKind;
use ferx_model::pk::event_driven::EventSchedule;
use ferx_model::sens::num::BranchCmp::Gt;
use ferx_model::sens::num::BranchCmp::Le;
use ferx_model::sens::num::BranchCmp::Lt;
use ferx_model::sens::num::PkNum;
use ferx_model::sens::propagate::propagate_two_cpt_core_g;
use ferx_model::sens::propagate::PkDual;
use ferx_model::sens::propagate::TwoCptEigen;
use ferx_model::types::CompiledModel;
use ferx_model::types::PkModel;
use ferx_model::types::PkParams;
use ferx_model::types::Subject;

use crate::parser::model_parser::parse_model_string;
use crate::types::DoseEvent;
use ferx_model::pk::absorption_walk::*;
use std::collections::HashMap;

/// `(dose, obs, pk_only)` per-event parameters for an IOV subject, built as `predict_iov`
/// builds them: each record under its own occasion's κ and covariate snapshot.
pub(super) fn iov_event_params(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], kappas: &[Vec<f64>],
) -> (Vec<PkParams>, Vec<PkParams>, Vec<PkParams>) {
    let groups = crate::stats::likelihood::iov_occasion_groups(subject);
    let combined = |occ: u32| -> Vec<f64> {
        let mut c = eta.to_vec();
        match groups.iter().position(|(o, _)| *o == occ) {
            Some(g) => c.extend_from_slice(&kappas[g]),
            None => c.extend(std::iter::repeat_n(0.0, model.n_kappa)),
        }
        c
    };
    let dose = (0..subject.doses.len())
        .map(|k| {
            (model.pk_param_fn)(
                theta,
                &combined(subject.dose_occasions[k]),
                subject.dose_cov(k),
                subject.doses[k].time,
            )
        })
        .collect();
    let obs = (0..subject.obs_times.len())
        .map(|j| {
            (model.pk_param_fn)(
                theta,
                &combined(subject.occasions[j]),
                subject.obs_cov(j),
                subject.obs_times[j],
            )
        })
        .collect();
    (dose, obs, Vec::new())
}

/// The ODE twin of a closed-form absorption model — the reference engine.
pub(super) fn twin(model: &CompiledModel) -> &CompiledModel {
    model.absorption_ode_equivalent.as_ref().expect("the fixture model has an ODE twin").built()
}

/// `scenario → [(time, fixed_at_dose, current_interval)]` from a committed quadrature table.
fn table(path: &str) -> HashMap<String, Vec<(f64, f64, f64)>> {
    let text = std::fs::read_to_string(path).expect("the frozen quadrature table loads");
    let mut out: HashMap<String, Vec<(f64, f64, f64)>> = HashMap::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        assert_eq!(f.len(), 5, "malformed row: {line}");
        let parse = |s: &str| -> f64 { s.parse().expect("a float") };
        out.entry(f[0].to_string()).or_default().push((parse(f[2]), parse(f[3]), parse(f[4])));
    }
    out
}

fn wt(w: f64) -> HashMap<String, f64> {
    HashMap::from([("WT".to_string(), w)])
}

/// A subject from `(time, occasion, WT)` doses (100 each, into the depot) and observations.
fn subject_from(doses: &[(f64, u32, f64)], obs: &[(f64, u32, f64)]) -> Subject {
    let n = obs.len();
    Subject {
        id: "1".into(),
        doses: doses
            .iter()
            .map(|&(t, _, _)| DoseEvent::new(t, 100.0, 1, 0.0, false, 0.0))
            .collect(),
        obs_times: obs.iter().map(|&(t, _, _)| t).collect(),
        observations: vec![1.0; n],
        obs_cmts: vec![1; n],
        covariates: wt(70.0),
        dose_covariates: doses.iter().map(|&(_, _, w)| wt(w)).collect(),
        obs_covariates: obs.iter().map(|&(_, _, w)| wt(w)).collect(),
        cens: vec![0; n],
        occasions: obs.iter().map(|&(_, o, _)| o).collect(),
        dose_occasions: doses.iter().map(|&(_, o, _)| o).collect(),
        ..Default::default()
    }
}

// ── 1-cpt fixture: tests/data/absorption_walk_1cpt_quadrature.py ─────────────────────────

const DOSES_1: [(f64, u32, f64); 3] = [(0.0, 1, 70.0), (6.0, 2, 72.0), (12.0, 3, 74.0)];
const OBS_1: [(f64, u32, f64); 14] = [
    (1.0, 1, 70.0),
    (2.5, 1, 70.0),
    (4.0, 1, 71.0),
    (5.0, 2, 72.0),
    (5.5, 2, 72.0),
    (7.0, 2, 73.0),
    (9.0, 2, 73.0),
    (11.0, 2, 74.0),
    (13.0, 3, 74.0),
    (15.0, 3, 76.0),
    (18.0, 3, 78.0),
    (24.0, 3, 80.0),
    (36.0, 3, 82.0),
    (48.0, 3, 84.0),
];
/// Index of the observation at `t = 5`, the record opening occasion 2.
const OCC2_OBS: usize = 3;

fn model_1cpt(kernel: &str) -> CompiledModel {
    let (thetas, params, pk) = match kernel {
        "transit" => (
            "  theta TVA(2.0, 0.0, 30.0)\n  theta TVB(4.0, 0.05, 24.0)",
            "  NTR = TVA * exp(KAPPA_A)\n  MTT = TVB * exp(KAPPA_B)",
            "pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT, f=FB, lagtime=LAG)",
        ),
        "ig" => (
            "  theta TVA(4.0, 0.05, 24.0)\n  theta TVB(0.3, 0.01, 5.0)",
            "  MAT = TVA * exp(KAPPA_A)\n  CV2 = TVB * exp(KAPPA_B)",
            "pk one_cpt_ig(cl=CL, v=V, mat=MAT, cv2=CV2, f=FB, lagtime=LAG)",
        ),
        other => panic!("unknown kernel {other}"),
    };
    let src = format!(
        r#"
[parameters]
  theta TVCL(3.0, 0.1, 100.0)
  theta TVV(25.0, 1.0, 500.0)
{thetas}
  theta TVF(0.8, 0.01, 1.0)
  theta TVLAG(0.5, 0.0, 5.0)
  omega ETA_V ~ 0.09
  kappa KAPPA_CL ~ 0.04
  kappa KAPPA_A ~ 0.04
  kappa KAPPA_B ~ 0.04
  kappa KAPPA_F ~ 0.04
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL  = TVCL * (WT/70)^0.75 * exp(KAPPA_CL)
  V   = TVV * exp(ETA_V)
{params}
  FB  = TVF * exp(KAPPA_F)
  LAG = TVLAG
[structural_model]
  {pk}
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  iov_column = OCC
  ode_reltol = 1e-12
  ode_abstol = 1e-14
"#
    );
    parse_model_string(&src).expect("the 1-cpt fixture model parses")
}

/// κ per occasion, `[KAPPA_CL, KAPPA_A, KAPPA_B, KAPPA_F]` — the generator's `FULL` / `F_ONLY`.
fn kappas_1cpt(scenario: &str) -> Vec<Vec<f64>> {
    let (kcl, ka, kb, kf) = match scenario {
        "full" => {
            ([0.10, -0.15, 0.20], [0.00, 0.25, -0.20], [0.20, -0.30, 0.35], [0.00, -0.10, 0.10])
        }
        "f_only" => ([0.0; 3], [0.0; 3], [0.0; 3], [0.25, -0.30, 0.20]),
        other => panic!("unknown scenario {other}"),
    };
    (0..3).map(|o| vec![kcl[o], ka[o], kb[o], kf[o]]).collect()
}

const ETA_V: f64 = 0.1;

/// The walk's predictions and states for one fixture, plus the twin's predictions.
struct Run {
    walk: Vec<f64>,
    states: Vec<Vec<f64>>,
    twin: Vec<f64>,
    dose: Vec<PkParams>,
    obs: Vec<PkParams>,
}

fn run(model: &CompiledModel, subject: &Subject, kappas: &[Vec<f64>]) -> Run {
    let theta = model.default_params.theta.clone();
    let (dose, obs, only) = iov_event_params(model, subject, &theta, &[ETA_V], kappas);
    let mut states = Vec::new();
    let walk =
        absorption_walk_predictions(model.pk_model, subject, &dose, &obs, &only, Some(&mut states))
            .expect("the fixture sits inside the tilting domain");
    let twin = crate::pk::predict_iov(twin(model), subject, &theta, &[ETA_V], kappas);
    Run { walk, states, twin, dose, obs }
}

/// Worst relative error of `got` against `want`, after asserting every value finite (a
/// `NaN` folded through `f64::max` would be discarded).
fn worst_rel(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(&g, &w)| {
            assert!(g.is_finite() && w.is_finite(), "non-finite value: {g} vs {w}");
            (g - w).abs() / w.abs()
        })
        .fold(0.0, f64::max)
}

/// T3 + T10 (#1560): the 1-cpt walk under IOV and a time-varying covariate reproduces the
/// fixed-at-dose quadrature and the ODE twin — on a fixture whose later occasion opens
/// while dose 1 is **still absorbing and still in central**, so both the carried amount and
/// the windowed tail are live across a boundary where `ke` genuinely changes. Occasion 2
/// opens on an observation record (`t = 5`), occasion 3 on a dose record (`t = 12`), so a
/// walk that took an interval's parameters from the wrong side of either record is off.
///
/// The straddle is asserted, not assumed: the rules `fixed_at_dose` and `current_interval`
/// differ by > 10 % on `full` (so the table can tell a dose-time kernel from a current one),
/// and at `t = 5` dose 1 still holds > 10 % of its mass in the kernel while central holds
/// > 20 % of its eventual peak. `transit_f_only` (T10) carries IOV on `F` alone, so the two
/// kernel rules coincide there and only the per-dose `F` separates right from wrong.
#[test]
fn walk_1cpt_matches_quadrature_and_twin_across_a_live_boundary() {
    let reference = table("tests/data/absorption_walk_1cpt_quadrature.csv");
    let subject = subject_from(&DOSES_1, &OBS_1);
    for (kernel, scenario) in [("transit", "full"), ("transit", "f_only"), ("ig", "full")] {
        let name = format!("{kernel}_{scenario}");
        let model = model_1cpt(kernel);
        assert!(walk_eligible(&model, &subject), "{name}: the fixture must be walk-eligible");
        let rows = &reference[&name];
        assert_eq!(rows.len(), OBS_1.len());
        for (j, row) in rows.iter().enumerate() {
            assert_eq!(row.0, OBS_1[j].0, "{name}: table time {j}");
        }
        let r = run(&model, &subject, &kappas_1cpt(scenario));
        let fixed: Vec<f64> = rows.iter().map(|r| r.1).collect();
        let current: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let vs_table = worst_rel(&r.walk, &fixed);
        let vs_twin = worst_rel(&r.walk, &r.twin);
        let split = worst_rel(&current, &fixed);
        println!(
            "#1560 1-cpt {name}: walk vs quadrature {vs_table:.3e}, walk vs twin {vs_twin:.3e}, \
             rules split {split:.3e}"
        );
        // The rule straddle on the committed file itself.
        if scenario == "full" {
            assert!(split > 0.1, "{name}: the table no longer separates the rules");
        } else {
            assert!(split == 0.0, "{name}: kernel rules must coincide with IOV on F only");
        }
        // The carry-over straddle at the record opening occasion 2.
        let dose1_mass = r.dose[0].f_bio() * 100.0;
        let peak = r.states.iter().map(|s| s[1]).fold(0.0, f64::max);
        let s5 = &r.states[OCC2_OBS];
        assert!(
            s5[0] > 0.10 * dose1_mass && s5[1] > 0.2 * peak,
            "{name}: at t = 5 dose 1 must still be absorbing (kernel {:.3} of {dose1_mass:.3}) \
             and in central ({:.3} of peak {peak:.3})",
            s5[0],
            s5[1]
        );
        let ke = |p: &PkParams| p.cl() / p.v();
        if scenario == "full" {
            assert!(
                (ke(&r.obs[OCC2_OBS]) / ke(&r.obs[OCC2_OBS - 1]) - 1.0).abs() > 0.1,
                "{name}: ke must genuinely change at the occasion boundary"
            );
        } else {
            // T10: dose 1's F differs from the F in force while it is still absorbing.
            assert!(
                (r.dose[0].f_bio() / r.obs[OCC2_OBS].f_bio() - 1.0).abs() > 0.2,
                "{name}: F must differ across the boundary dose 1 absorbs through"
            );
        }
        // Realised at 31f6abaa: ≤ 7.2e-15 vs the quadrature (IG), ≤ 8.2e-12 vs the twin
        // (transit, the twin's own `ode_reltol = 1e-12` error). Bounds carry ~12x headroom
        // and sit eleven orders inside the smallest rules split (19 %).
        assert!(vs_table < 1e-13, "{name}: walk vs quadrature {vs_table:.3e}");
        assert!(vs_twin < 1e-10, "{name}: walk vs twin {vs_twin:.3e}");
    }
}

/// T6 (#3258): the 1-cpt transit walk serves (interval, open dose) pairs in the flip-flop
/// regime and matches the ODE twin at `ode_reltol = 1e-12`. κ per occasion: `CL` × `[1, e^1.5,
/// 1]` (`ke ≈ 0.11, 0.49, 0.11`) and `MTT` × `[e^2, 1, e^2.5]` (dose `KTR ≈ 0.10, 0.75, 0.06`),
/// so dose 1 is past its `KTR` under all three occasions (barely — inside the seam band — under
/// occasions 1 and 3, deeply under occasion 2), dose 2 is below its own under occasion 2 and past
/// it under occasion 3, and dose 3 is past its own. A sample `1e-3` h after the one opening
/// occasion 2 makes the shortest window (amendment row 3). Each kind of pair is asserted present.
/// Dies when the per-pair abscissa test is restored for transit (the walk declines) or the
/// windowed series arm is wrong.
#[test]
fn walk_1cpt_serves_flip_flop_pairs_and_matches_the_twin() {
    let mut obs = OBS_1.to_vec();
    obs.insert(OCC2_OBS + 1, (5.001, 2, 72.0));
    let subject = subject_from(&DOSES_1, &obs);
    let model = model_1cpt("transit");
    assert!(walk_eligible(&model, &subject));
    let kappas: Vec<Vec<f64>> =
        [(0.0, 2.0), (1.5, 0.0), (0.0, 2.5)].iter().map(|&(c, b)| vec![c, 0.0, b, 0.0]).collect();
    let r = run(&model, &subject, &kappas);
    // The pairs: `ke` of the interval opened by each occasion's first observation against
    // the `KTR` of each dose given by then.
    let ke = |p: &PkParams| p.cl() / p.v();
    let ktr = |p: &PkParams| (p.n_transit() + 1.0) / p.mtt();
    let occ_ke = [ke(&r.obs[0]), ke(&r.obs[OCC2_OBS]), ke(&r.obs[OCC2_OBS + 6])];
    let dose_ktr: Vec<f64> = r.dose.iter().map(ktr).collect();
    let band = 1.0 - crate::pk::analytical_absorption::TRANSIT_SEAM_DELTA;
    assert!(occ_ke[0] >= dose_ktr[0] && occ_ke[0] < dose_ktr[0] * 1.2, "dose 1, occ 1: mild");
    assert!(occ_ke[1] > 4.0 * dose_ktr[0], "dose 1, occ 2: deep flip-flop");
    assert!(occ_ke[1] < dose_ktr[1] * band, "dose 2, occ 2: below the band");
    assert!(occ_ke[2] > dose_ktr[2], "dose 3, occ 3: flip-flop");
    let vs_twin = worst_rel(&r.walk, &r.twin);
    println!("#3258 1-cpt walk in flip-flop vs twin (1e-12): {vs_twin:.3e}");
    assert!(vs_twin < WALK_FLIP_FLOP_VS_TWIN_TOL, "walk vs twin {vs_twin:.3e}");
}

/// [`walk_1cpt_serves_flip_flop_pairs_and_matches_the_twin`]'s bound: measured worst 2.9e-13
/// (macOS arm64), the twin's own error at `1e-12`. 3e-12 leaves 10× headroom.
const WALK_FLIP_FLOP_VS_TWIN_TOL: f64 = 3e-12;

// ── 2-cpt fixture: #1569's tests/data/absorption_fixed_at_dose_quadrature.py ─────────────

const DOSES_2: [(f64, u32, f64); 4] =
    [(0.0, 1, 70.0), (6.0, 1, 72.0), (12.0, 2, 74.0), (18.0, 3, 80.0)];
const OBS_2: [(f64, u32, f64); 15] = [
    (1.0, 1, 70.0),
    (2.5, 1, 70.0),
    (4.0, 1, 71.0),
    (5.5, 1, 72.0),
    (7.5, 1, 72.0),
    (9.0, 1, 73.0),
    (11.0, 1, 73.0),
    (13.5, 2, 74.0),
    (15.0, 2, 76.0),
    (16.5, 3, 77.0),
    (19.5, 3, 80.0),
    (22.0, 3, 82.0),
    (26.0, 3, 84.0),
    (36.0, 3, 86.0),
    (48.0, 3, 88.0),
];

fn model_2cpt(kernel: &str) -> CompiledModel {
    let (thetas, params, pk) = match kernel {
        "transit" => (
            "  theta TVA(3.0, 0.0, 30.0)\n  theta TVB(2.5, 0.05, 24.0)",
            "  NTR = TVA * exp(KAPPA_A)\n  MTT = TVB * exp(KAPPA_B)",
            "pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT, f=FB, lagtime=LAG)",
        ),
        "ig" => (
            "  theta TVA(2.5, 0.05, 24.0)\n  theta TVB(0.5, 0.01, 5.0)",
            "  MAT = TVA * exp(KAPPA_A)\n  CV2 = TVB * exp(KAPPA_B)",
            "pk two_cpt_ig(cl=CL, v1=V1, q=Q, v2=V2, mat=MAT, cv2=CV2, f=FB, lagtime=LAG)",
        ),
        other => panic!("unknown kernel {other}"),
    };
    let src = format!(
        r#"
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV1(30.0, 1.0, 500.0)
  theta TVQ(3.0, 0.1, 100.0)
  theta TVV2(60.0, 1.0, 1000.0)
{thetas}
  theta TVF(0.8, 0.01, 1.0)
  theta TVLAG(0.7, 0.0, 5.0)
  omega ETA_V ~ 0.09
  kappa KAPPA_CL ~ 0.04
  kappa KAPPA_A ~ 0.04
  kappa KAPPA_B ~ 0.04
  kappa KAPPA_F ~ 0.04
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL  = TVCL * (WT/70)^0.75 * exp(KAPPA_CL)
  V1  = TVV1 * exp(ETA_V)
  Q   = TVQ
  V2  = TVV2
{params}
  FB  = TVF * exp(KAPPA_F)
  LAG = TVLAG
[structural_model]
  {pk}
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  iov_column = OCC
  ode_reltol = 1e-12
  ode_abstol = 1e-14
"#
    );
    parse_model_string(&src).expect("the 2-cpt fixture model parses")
}

/// κ per occasion — #1569's generator's `FULL` / `CL_ONLY`.
fn kappas_2cpt(scenario: &str) -> Vec<Vec<f64>> {
    let (kcl, ka, kb, kf) = match scenario {
        "full" => {
            ([0.10, -0.15, 0.20], [0.00, 0.25, -0.20], [0.20, -0.30, 0.35], [0.00, -0.10, 0.10])
        }
        "cl_only" => ([0.10, -0.15, 0.20], [0.0; 3], [0.0; 3], [0.0; 3]),
        other => panic!("unknown scenario {other}"),
    };
    (0..3).map(|o| vec![kcl[o], ka[o], kb[o], kf[o]]).collect()
}

/// T4 (#1560): the 2-cpt walk against #1569's independent fixed-at-dose quadrature and
/// the ODE twin — four overlapping doses, IOV on `CL`, both kernel parameters and `F`, a
/// lag, `WT` on `CL` changing mid-occasion; occasion 2 opens on a dose record and
/// occasion 3 on an observation record while dose 3 is still absorbing. The peripheral half
/// of each window (`k12/(α−β)·(W(β) − W(α))`) reaches this `IPRED` through `k21` over the
/// 48 h profile; its state is pinned directly by
/// [`walk_reduces_to_the_static_superposition_including_states`].
#[test]
fn walk_2cpt_matches_quadrature_and_twin() {
    let reference = table("tests/data/absorption_fixed_at_dose_quadrature.csv");
    let subject = subject_from(&DOSES_2, &OBS_2);
    for kernel in ["transit", "ig"] {
        let model = model_2cpt(kernel);
        let theta = model.default_params.theta.clone();
        for scenario in ["full", "cl_only"] {
            let name = format!("{kernel}_{scenario}");
            let kappas = kappas_2cpt(scenario);
            let fixed: Vec<f64> = reference[&name].iter().map(|r| r.1).collect();
            let (dose, obs, only) = iov_event_params(&model, &subject, &theta, &[ETA_V], &kappas);
            let walk =
                absorption_walk_predictions(model.pk_model, &subject, &dose, &obs, &only, None)
                    .unwrap_or_else(|| {
                        panic!("{name}: the fixture sits inside the tilting domain")
                    });
            let twin = crate::pk::predict_iov(twin(&model), &subject, &theta, &[ETA_V], &kappas);
            let vs_table = worst_rel(&walk, &fixed);
            let vs_twin = worst_rel(&walk, &twin);
            println!(
                "#1560 2-cpt {name}: walk vs quadrature {vs_table:.3e}, vs twin {vs_twin:.3e}"
            );
            // Realised at 31f6abaa: ≤ 7.6e-16 vs the quadrature, ≤ 3.6e-12 vs the twin.
            assert!(vs_table < 1e-13, "{name}: walk vs quadrature {vs_table:.3e}");
            assert!(vs_twin < 1e-10, "{name}: walk vs twin {vs_twin:.3e}");
        }
    }
}

/// With nothing varying — one parameter set, no IOV, no covariate change — the walk must
/// reduce to the static closed-form superposition (`compute_predictions`,
/// `predict_all_states`), which is a separate implementation: per-dose `one_cpt_transit_g`
/// / `convolve_2cpt` / `convolve_2cpt_peripheral` and the `*_depot` amounts, evaluated once
/// from each arrival with no windows and no carried state. This pins the walk's **states**
/// — the kernel `depot`, and the 2-cpt peripheral that the IPRED references only see
/// through `k21` — which no other reference here can: the twin's states are an independent
/// integration (#3179) but only to its solver tolerance, so the static closed form is the
/// tighter oracle for them.
#[test]
fn walk_reduces_to_the_static_superposition_including_states() {
    let static_subject = |doses: &[(f64, u32, f64)], obs: &[(f64, u32, f64)]| {
        let mut s = subject_from(doses, obs);
        s.dose_covariates.clear();
        s.obs_covariates.clear();
        s
    };
    let cases = [
        (model_1cpt("transit"), static_subject(&DOSES_1, &OBS_1)),
        (model_1cpt("ig"), static_subject(&DOSES_1, &OBS_1)),
        (model_2cpt("transit"), static_subject(&DOSES_2, &OBS_2)),
        (model_2cpt("ig"), static_subject(&DOSES_2, &OBS_2)),
    ];
    for (model, subject) in &cases {
        let name = format!("{:?}", model.pk_model);
        let theta = model.default_params.theta.clone();
        let eta = [ETA_V, 0.0, 0.0, 0.0, 0.0];
        let pk = (model.pk_param_fn)(&theta, &eta, &subject.covariates, 0.0);
        let dose = vec![pk; subject.doses.len()];
        let obs = vec![pk; subject.obs_times.len()];
        let mut states = Vec::new();
        let walk = absorption_walk_predictions(
            model.pk_model,
            subject,
            &dose,
            &obs,
            &[],
            Some(&mut states),
        )
        .unwrap_or_else(|| panic!("{name}: inside the domain"));
        let want =
            crate::pk::compute_predictions(model.pk_model, &Default::default(), subject, &pk);
        let want_states =
            crate::pk::predict_all_states(model.pk_model, &Default::default(), subject, &pk);
        let ipred_err = worst_rel(&walk, &want);
        let mut state_err = 0.0_f64;
        for (j, (got, exp)) in states.iter().zip(&want_states).enumerate() {
            assert_eq!(got.len(), exp.len(), "{name} obs {j}: state layout");
            for (c, (&g, &e)) in got.iter().zip(exp).enumerate() {
                assert!(g.is_finite() && e.is_finite(), "{name} obs {j} state {c}");
                // Relative to the observation's total amount: the depot decays to ~0.
                let scale = exp.iter().map(|x| x.abs()).sum::<f64>();
                state_err = state_err.max((g - e).abs() / scale);
            }
        }
        println!("#1560 static reduction {name}: ipred {ipred_err:.3e}, states {state_err:.3e}");
        // Every compartment is live somewhere on the profile, so each is actually compared.
        for c in 0..want_states[0].len() {
            assert!(
                want_states.iter().any(|s| s[c] > 1.0),
                "{name}: compartment {c} never carries drug"
            );
        }
        // Realised ≤ 1.2e-15 (ipred) and ≤ 3.2e-16 (states); ~10x headroom.
        assert!(ipred_err < 1e-14, "{name}: ipred {ipred_err:.3e}");
        assert!(state_err < 1e-14, "{name}: states {state_err:.3e}");
    }
}

/// The domain is decided per **(interval, open dose) pair** (#1560 plan amendment 1): under
/// fixed-at-dose absorption, an interval's `ke` must sit below the MGF abscissa of every
/// dose that has arrived by its start, each at that dose's own abscissa. This is IG's rule
/// since #3258 (transit serves every pair; the fixture as transit walks, asserted last), so
/// the fixture is IG, abscissa `1/(2·MAT·CV²)`. One subject, three configurations that differ
/// in a single number each:
///
/// * a slow dose 1 (abscissa `0.3`) is still open when occasion 2 raises `ke` to `0.4` →
///   **twin**, although occasion 2's own dose (abscissa `3`) alone would pass — the pair, not
///   the interval, decides;
/// * the same with occasion 2's `ke` lowered to `0.2` → **walk** (the straddle);
/// * the same fast `ke = 0.4`, but occasion 2 now ends before dose 1 arrives → **walk**:
///   a dose that has not arrived is not in any pair yet.
#[test]
fn walk_domain_is_decided_per_interval_and_open_dose_pair() {
    let model = model_1cpt("ig");
    let disp = |ke: f64| PkDual {
        cl: ke * 10.0,
        v: 10.0,
        q: 0.0,
        v2: 0.0,
        ka: 0.0,
        q3: 0.0,
        v3: 0.0,
        f: 1.0,
    };
    // An IG dose of abscissa `1/(2·MAT·CV²) = absc`, with `MAT = 2`.
    let dose = |arrival: f64, absc: f64| AbsDose { arrival, mass: 100.0, a: 2.0, b: 0.25 / absc };
    // Dose 1 at t = 0 (slow), dose 2 at t = 6 (fast). Obs at 3 (occasion 1) and 8, 12
    // (occasion 2, the fast-`ke` records).
    let subject = subject_from(
        &[(0.0, 1, 70.0), (6.0, 2, 70.0)],
        &[(3.0, 1, 70.0), (8.0, 2, 70.0), (12.0, 2, 70.0)],
    );
    let domain = |ke2: f64, arrival1: f64| {
        let doses = [dose(arrival1, 0.3), dose(6.0, 3.0)];
        let lags = [arrival1, 0.0];
        let schedule = EventSchedule::for_subject(&subject, model.pk_model, &subject.doses, &lags);
        let at_dose = [disp(0.1), disp(ke2)];
        let at_obs = [disp(0.1), disp(ke2), disp(ke2)];
        walk_domain(model.pk_model, &schedule, &doses, &at_dose, &at_obs, &[])
    };
    assert!(0.4 < 3.0, "occasion 2's own dose admits the fast ke on its own");
    assert_eq!(domain(0.4, 0.0), WalkDomain::Twin, "slow open dose × fast ke");
    assert_eq!(domain(0.2, 0.0), WalkDomain::Walk, "the straddle: ke below KTR₁");
    assert_eq!(
        domain(0.4, 20.0),
        WalkDomain::Walk,
        "dose 1 arriving after the fast interval forms no pair with it"
    );
    // A dose arriving exactly at the start of the subject's **final** interval pairs with it:
    // no later interval re-checks the pair, so this is the only case that decides whether
    // the filter is `arrival ≤ start` (as it must be — the dose delivers over `[8, 12]`) or
    // `<`. Dose 2 (slow, `KTR = 0.3`) lags to `t = 8`, the last observation is at `12`.
    let final_interval = |ke2: f64| {
        let doses = [dose(0.0, 3.0), dose(8.0, 0.3)];
        let schedule =
            EventSchedule::for_subject(&subject, model.pk_model, &subject.doses, &[0.0, 2.0]);
        let at_dose = [disp(0.1), disp(ke2)];
        let at_obs = [disp(0.1), disp(ke2), disp(ke2)];
        walk_domain(model.pk_model, &schedule, &doses, &at_dose, &at_obs, &[])
    };
    assert_eq!(
        final_interval(0.4),
        WalkDomain::Twin,
        "a dose arriving at the final interval's start × fast ke"
    );
    assert_eq!(final_interval(0.2), WalkDomain::Walk, "the straddle: ke below the late dose's");
    // And the walk itself honours the verdict: `None` sends the subject to the twin.
    let schedule =
        EventSchedule::for_subject(&subject, model.pk_model, &subject.doses, &[0.0, 0.0]);
    let doses = [dose(0.0, 0.3), dose(6.0, 3.0)];
    let at_obs = [disp(0.1), disp(0.4), disp(0.4)];
    assert!(absorption_walk_g(
        model.pk_model,
        &schedule,
        &doses,
        &[disp(0.1), disp(0.4)],
        &at_obs,
        &[],
        3,
        None
    )
    .is_none());
    // The negative (#3258): the same slow transit dose (`KTR₁ = 0.3`) under the fast `ke = 0.4`
    // walks, and the walk serves it.
    let transit = model_1cpt("transit");
    let tdoses = [
        AbsDose { arrival: 0.0, mass: 100.0, a: 2.0, b: 3.0 / 0.3 },
        AbsDose { arrival: 6.0, mass: 100.0, a: 2.0, b: 3.0 / 3.0 },
    ];
    let schedule =
        EventSchedule::for_subject(&subject, transit.pk_model, &subject.doses, &[0.0, 0.0]);
    let at_dose = [disp(0.1), disp(0.4)];
    assert_eq!(
        walk_domain(transit.pk_model, &schedule, &tdoses, &at_dose, &at_obs, &[]),
        WalkDomain::Walk,
        "transit: slow open dose × fast ke walks"
    );
    let served =
        absorption_walk_g(transit.pk_model, &schedule, &tdoses, &at_dose, &at_obs, &[], 3, None)
            .expect("the walk serves the transit flip-flop pair");
    assert!(served.iter().all(|c| c.is_finite() && *c > 0.0), "{served:?}");
}

/// #3234 fix B: a recording of the walk at a point whose own values send it to the twin (the
/// per-pair flip-flop check — IG's since #3258 — and `fastest_rate`'s `Q = 0` and confluent
/// arms) fails as that
/// **point's** (`FailScope::Point`: FD for this call only), never as the subject's. Each arm is
/// named by the failure text, so deleting any one call reddens its own case. Controls: the same
/// pair inside the domain is `Walk`; a bare finite `end(None)` and the structural reset arm stay
/// `Subject`, which condemns. Mutation: `note_point_decline` a no-op for `Tr` → `Subject`.
#[test]
fn a_walk_recording_at_a_point_routed_to_the_twin_fails_as_that_point() {
    use crate::parser::model_parser::rhs_regcode::kernel_jit::{begin, end, FailScope, Tr};
    let disp = |cl: Tr, q: f64, v2: f64| PkDual {
        cl,
        v: Tr::from_f64(10.0),
        q: Tr::from_f64(q),
        v2: Tr::from_f64(v2),
        ka: Tr::from_f64(0.0),
        q3: Tr::from_f64(0.0),
        v3: Tr::from_f64(0.0),
        f: Tr::from_f64(1.0),
    };
    // A dose of abscissa `absc` under either kernel: transit `KTR = 3/MTT`, IG
    // `1/(2·MAT·CV²)` with `MAT = 2`.
    let dose = |kernel_ig: bool, arrival: f64, absc: f64| AbsDose {
        arrival: Tr::from_f64(arrival),
        mass: Tr::from_f64(100.0),
        a: Tr::from_f64(2.0),
        b: Tr::from_f64(if kernel_ig { 0.25 / absc } else { 3.0 / absc }),
    };
    let mut subject = subject_from(
        &[(0.0, 1, 70.0), (6.0, 2, 70.0)],
        &[(3.0, 1, 70.0), (8.0, 2, 70.0), (12.0, 2, 70.0)],
    );
    // Records the domain of `model` with `ke` per occasion (occasion 2's an η, so its check is
    // recorded) and
    // the 2-cpt `(q, v2)`; the verdict and how `end(None)` (the walk's `None`) fails.
    let record = |model: &CompiledModel, subject: &Subject, ke: [f64; 2], q: f64, v2: f64| {
        let _rec = begin();
        let lo = disp(Tr::from_f64(ke[0] * 10.0), q, v2);
        let hi = disp(Tr::eta(0, ke[1]) * Tr::from_f64(10.0), q, v2);
        let ig = matches!(model.pk_model, PkModel::OneCptIg | PkModel::TwoCptIg);
        let doses = [dose(ig, 0.0, 0.3), dose(ig, 6.0, 3.0)];
        let schedule =
            EventSchedule::for_subject(subject, model.pk_model, &subject.doses, &[0.0; 2]);
        let d = walk_domain(model.pk_model, &schedule, &doses, &[lo, hi], &[lo, hi, hi], &[]);
        let (why, scope) = end(None).err().expect("a bare end(None) fails");
        (d, why, scope)
    };
    let one = model_1cpt("ig");
    let (d, why, scope) = record(&one, &subject, [0.1, 0.4], 0.0, 0.0);
    assert_eq!(d, WalkDomain::Twin, "slow open dose × fast ke");
    assert!(why.contains("flip-flop pair"), "{why}");
    assert_eq!(scope, FailScope::Point, "a value-dependent twin verdict is the point's");
    // The same pair as transit is served: no decline, `Walk` (#3258).
    let (d, why, _) = record(&model_1cpt("transit"), &subject, [0.1, 0.4], 0.0, 0.0);
    assert_eq!(d, WalkDomain::Walk, "transit walks the flip-flop pair");
    assert!(!why.contains("flip-flop"), "{why}");
    // The straddle's other side: inside the domain nothing is noted, and a bare `end(None)`
    // (any other failure of the walk) still condemns the subject.
    let (d, why, scope) = record(&one, &subject, [0.1, 0.2], 0.0, 0.0);
    assert_eq!(d, WalkDomain::Walk);
    assert_eq!((why.as_str(), scope), ("the recorder returned None", FailScope::Subject));

    let two = model_2cpt("transit");
    let (d, why, scope) = record(&two, &subject, [0.1, 0.02], 0.0, 60.0);
    assert_eq!(d, WalkDomain::Twin, "a disconnected peripheral");
    assert!(why.contains("Q = 0"), "{why}");
    assert_eq!(scope, FailScope::Point);
    // `k10 = k21 = 1` with `k12 = 1e-17`: `s² − 4d` rounds to 0, so `α = β`, on both
    // occasions (occasion 2's `k10` a recorded value).
    let (d, why, scope) = record(&two, &subject, [1.0, 1.0], 1e-16, 1e-16);
    assert_eq!(d, WalkDomain::Twin, "confluent macro rates");
    assert!(why.contains("confluent"), "{why}");
    assert_eq!(scope, FailScope::Point);

    // The structural reset arm sends the subject to the twin at every point: a walk recording
    // there is a routing defect, and stays the subject's.
    subject.reset_times = vec![7.0];
    let (d, why, scope) = record(&one, &subject, [0.1, 0.2], 0.0, 0.0);
    assert_eq!(d, WalkDomain::Twin, "a reset timeline");
    assert_eq!((why.as_str(), scope), ("the recorder returned None", FailScope::Subject));
}

/// #3234 step 5 on the walk: a long regimen's old windows have incomplete gammas whose prefactor
/// underflows, so the walk reaches `gamma_pq_g`'s underflow arm (counted), and the arm changes
/// no prediction bit and no jet (`==`, ±0 equal) against the body evaluated without it. 2-cpt
/// transit, 40 BID doses over two occasions with κ on `CL`, `n`, `MTT` and `F`, `WT` on `CL`
/// changing at every dose. The jets are over a shared shift of every dose's `MTT` (lane 0) and
/// every record's `CL` (lane 1). Mutation: delete the arm → the count is 0.
#[test]
fn the_walk_reaches_the_gamma_underflow_arm_and_it_changes_no_bit() {
    use crate::sens::dual2::Dual2;
    use crate::stats::special::{GAMMA_UNDERFLOW_ARM_OFF, GAMMA_UNDERFLOW_RETURNS};
    let model = model_2cpt("transit");
    let theta = model.default_params.theta.clone();
    let occ = |k: usize| if k < 20 { 1 } else { 2 };
    let doses: Vec<_> = (0..40).map(|k| (12.0 * k as f64, occ(k), 60.0 + k as f64)).collect();
    let obs: Vec<_> = (0..40).map(|k| (12.0 * k as f64 + 3.0, occ(k), 60.0 + k as f64)).collect();
    let subject = subject_from(&doses, &obs);
    let kappas = vec![vec![0.10, 0.25, -0.30, 0.05], vec![-0.15, -0.20, 0.20, -0.10]];
    let (dose, at_obs, only) = iov_event_params(&model, &subject, &theta, &[ETA_V], &kappas);
    let x = f64_inputs(model.pk_model, &subject, &dose, &at_obs, &only);
    type D = Dual2<2>;
    let k = D::from_f64;
    let lift = |p: &PkDual<f64>| PkDual {
        cl: D::var(p.cl, 1),
        v: k(p.v),
        q: k(p.q),
        v2: k(p.v2),
        ka: k(p.ka),
        q3: k(p.q3),
        v3: k(p.v3),
        f: k(p.f),
    };
    let d_doses: Vec<_> = x
        .doses()
        .iter()
        .map(|d| AbsDose { arrival: k(d.arrival), mass: k(d.mass), a: k(d.a), b: D::var(d.b, 0) })
        .collect();
    let (dd, od, pd): (Vec<_>, Vec<_>, Vec<_>) = (
        x.dose_disp().iter().map(lift).collect(),
        x.obs_disp().iter().map(lift).collect(),
        x.only_disp().iter().map(lift).collect(),
    );
    let eval = || {
        let f = absorption_walk_predictions(model.pk_model, &subject, &dose, &at_obs, &only, None)
            .expect("the fixture sits inside the tilting domain");
        let n = f.len();
        let d = absorption_walk_g(model.pk_model, x.schedule(), &d_doses, &dd, &od, &pd, n, None)
            .expect("the dual walk serves it too");
        (f, d)
    };
    GAMMA_UNDERFLOW_RETURNS.set(0);
    let (f_on, d_on) = eval();
    let hits = GAMMA_UNDERFLOW_RETURNS.get();
    GAMMA_UNDERFLOW_ARM_OFF.set(true);
    let (f_off, d_off) = eval();
    GAMMA_UNDERFLOW_ARM_OFF.set(false);
    println!("#3234 walk: {hits} underflow returns over {} predictions", f_on.len());
    assert!(hits > 0, "the walk never reached the underflow arm");
    assert!(f_on.iter().all(|v| v.is_finite() && *v > 0.0), "{f_on:?}");
    let same = |a: f64, b: f64| a == b || a.to_bits() == b.to_bits();
    for (i, (a, b)) in f_on.iter().zip(&f_off).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "prediction {i}: {a:e} vs {b:e}");
    }
    for (i, (a, b)) in d_on.iter().zip(&d_off).enumerate() {
        assert_eq!(a.value.to_bits(), b.value.to_bits(), "dual value {i}");
        let (ja, jb) = (
            [a.grad.to_vec(), a.hess.concat()].concat(),
            [b.grad.to_vec(), b.hess.concat()].concat(),
        );
        assert!(ja.iter().all(|v| v.is_finite()), "jet {i}: {ja:?}");
        assert!(ja.iter().zip(&jb).all(|(p, q)| same(*p, *q)), "jet {i}: {ja:?} vs {jb:?}");
    }
    assert!(d_on.iter().any(|d| d.grad[0] != 0.0 && d.grad[1] != 0.0), "the jets carry both lanes");
}

// ── Routing (T6) ──────────────────────────────────────────────────────────────────────

/// Whitespace-split rows of a NONMEM output file.
fn nm_rows(path: &str) -> Vec<Vec<String>> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .lines()
        .map(|l| l.split_whitespace().map(str::to_string).collect())
        .collect()
}

/// `THETA1..n` of the final-estimate row of `nonmem_anchor/results/<name>.ext`.
fn nm_thetas(name: &str, n: usize) -> Vec<f64> {
    let rows = nm_rows(&format!("nonmem_anchor/results/{name}.ext"));
    let header = rows.iter().find(|r| r[0] == "ITERATION").expect(".ext header");
    let last = rows.iter().find(|r| r[0] == "-1000000000").expect(".ext final row");
    (1..=n)
        .map(|k| {
            let i = header.iter().position(|h| *h == format!("THETA{k}")).expect("THETA");
            last[i].parse().expect("a float")
        })
        .collect()
}

/// Per subject ID, `ETA(1..n)` of `nonmem_anchor/results/<name>.phi`.
fn nm_etas(name: &str, n: usize) -> HashMap<String, Vec<f64>> {
    let rows = nm_rows(&format!("nonmem_anchor/results/{name}.phi"));
    let header = rows
        .iter()
        .find(|r| r.first().map(String::as_str) == Some("SUBJECT_NO"))
        .expect(".phi header");
    let at = |l: &str| header.iter().position(|h| h == l).expect(l);
    let id_col = at("ID");
    rows.iter()
        .filter(|r| r.len() == header.len() && r[0] != "SUBJECT_NO")
        .map(|r| {
            let id: f64 = r[id_col].parse().expect("ID");
            let eta = (1..=n).map(|k| r[at(&format!("ETA({k})"))].parse().expect("ETA")).collect();
            (format!("{}", id as i64), eta)
        })
        .collect()
}

/// The route on the committed NONMEM anchor populations (#1560 plan, Step 4: measure the
/// fraction the walk hands back to the twin): every subject of `transit_iov` (IOV on `CL`),
/// `transit_iov_mtt` and `ig_iov_mat` (IOV on `CL` **and** the kernel, doses absorbing across
/// the occasion boundary), each at NONMEM's final θ and POSTHOC η/κ — the point the IPRED
/// anchors (`tests/absorption_iov_carryover_nonmem_anchor.rs`) evaluate — is served by the
/// walk unless a pair leaves the tilting domain, and `predict_iov` on a walk subject equals
/// the walk's own output bit for bit. Measured at 0507337a: `transit_iov` 24 / 24 and
/// `transit_iov_mtt` 24 / 24 on the walk, `ig_iov_mat` **13 / 24** — the other 11 have an
/// occasion whose `ke` reaches `1/(2·MAT·CV²)` of a dose still in the walk (its `CV² = 0.5`
/// puts the IG abscissa near `ke`), and go to the twin. Pinned exactly, so a router that
/// admits more subjects (or fewer) than the domain allows changes a count.
#[test]
fn nonmem_anchor_populations_route_to_the_walk_at_nonmem_ebes() {
    // (name, pk line, kernel lines, κ names, ETA count, ETA → ([η], [κ per occasion]))
    type Split = fn(&[f64]) -> (Vec<f64>, Vec<Vec<f64>>);
    let expected = [24usize, 24, 13];
    let cases: [(&str, &str, &str, &str, usize, Split); 3] = [
        (
            "transit_iov",
            "pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)",
            "  CL = TVCL * exp(KAPPA_CL)\n  V = TVV * exp(ETA_V)\n  MTT = TVA\n  NTR = TVB",
            "  omega ETA_V ~ 0.1\n  kappa KAPPA_CL ~ 0.05",
            4,
            |e| (vec![e[0]], (0..3).map(|g| vec![e[1 + g]]).collect()),
        ),
        (
            "transit_iov_mtt",
            "pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)",
            "  CL = TVCL * exp(ETA_CL + KAPPA_CL)\n  V = TVV * exp(ETA_V)\n  \
             MTT = TVA * exp(KAPPA_ABS)\n  NTR = TVB",
            "  omega ETA_CL ~ 0.1\n  omega ETA_V ~ 0.1\n  kappa KAPPA_CL ~ 0.05\n  \
             kappa KAPPA_ABS ~ 0.05",
            8,
            |e| {
                let k = (0..3).map(|g| vec![e[2 + g], e[5 + g]]).collect();
                (e[..2].to_vec(), k)
            },
        ),
        (
            "ig_iov_mat",
            "pk one_cpt_ig(cl=CL, v=V, mat=MAT, cv2=CV2)",
            "  CL = TVCL * exp(ETA_CL + KAPPA_CL)\n  V = TVV * exp(ETA_V)\n  \
             MAT = TVA * exp(KAPPA_ABS)\n  CV2 = TVB",
            "  omega ETA_CL ~ 0.1\n  omega ETA_V ~ 0.1\n  kappa KAPPA_CL ~ 0.05\n  \
             kappa KAPPA_ABS ~ 0.05",
            8,
            |e| {
                let k = (0..3).map(|g| vec![e[2 + g], e[5 + g]]).collect();
                (e[..2].to_vec(), k)
            },
        ),
    ];
    for ((name, pk, kernel, randoms, n_eta, split), want_walked) in cases.into_iter().zip(expected)
    {
        let th = nm_thetas(name, 4);
        let src = format!(
            "[parameters]\n  theta TVCL({}, FIX)\n  theta TVV({}, FIX)\n  theta TVA({}, FIX)\n  \
             theta TVB({}, FIX)\n{randoms}\n  sigma PROP_ERR ~ 0.1 (sd)\n\
             [individual_parameters]\n{kernel}\n[structural_model]\n  {pk}\n\
             [error_model]\n  DV ~ proportional(PROP_ERR)\n[fit_options]\n  iov_column = OCC\n",
            th[0], th[1], th[2], th[3]
        );
        let model = parse_model_string(&src).expect("the anchor model parses");
        let pop = crate::read_nonmem_csv(
            std::path::Path::new(&format!("nonmem_anchor/{name}.csv")),
            None,
            Some("OCC"),
        )
        .expect("the anchor data loads");
        let etas = nm_etas(name, n_eta);
        let theta = model.default_params.theta.clone();
        let mut walked = 0usize;
        for s in &pop.subjects {
            let (bsv, kappas) = split(&etas[&s.id]);
            let stacked: Vec<f64> = bsv.iter().chain(kappas.iter().flatten()).copied().collect();
            let route = crate::pk::effective_model_for_eval_iov(&model, s, &theta, &stacked);
            if std::ptr::eq(route, &model) {
                walked += 1;
                let got = crate::pk::predict_iov(&model, s, &theta, &bsv, &kappas);
                let (d, o, p) = iov_event_params(&model, s, &theta, &bsv, &kappas);
                let want = absorption_walk_predictions(model.pk_model, s, &d, &o, &p, None)
                    .expect("the router admitted it");
                assert!(
                    got.iter().zip(&want).all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                    "{name} subject {}: predict_iov is not the walk",
                    s.id
                );
            }
        }
        println!(
            "#1560 route on {name}: {walked} of {} subjects on the walk at NONMEM's EBEs",
            pop.subjects.len()
        );
        assert_eq!(pop.subjects.len(), 24, "{name}: subject count");
        assert_eq!(walked, want_walked, "{name}: subjects on the walk");
    }
}

/// 1-cpt transit, IOV on `CL` only (`KTR = 3/4 = 0.75`, `ke = 0.12·e^κ`). WT on `CL` too, so
/// the non-IOV route can be pushed across the same boundary by the covariate.
const TRANSIT_IOV_CL: &str = r#"
[parameters]
  theta TVCL(3.0, 0.1, 100.0)
  theta TVV(25.0, 1.0, 500.0)
  theta TVN(2.0, 0.0, 30.0)
  theta TVMTT(4.0, 0.05, 24.0)
  omega ETA_V ~ 0.09
  kappa KAPPA_CL ~ 0.04
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL  = TVCL * (WT/70)^3 * exp(KAPPA_CL)
  V   = TVV * exp(ETA_V)
  NTR = TVN
  MTT = TVMTT
[structural_model]
  pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  iov_column = OCC
"#;

/// The inverse-Gaussian counterpart of [`TRANSIT_IOV_CL`]: the same disposition, `MAT = 4` and
/// `CV² = 2/12`, so its abscissa `1/(2·MAT·CV²) = 0.75` is transit's `KTR`.
fn ig_iov_cl() -> String {
    TRANSIT_IOV_CL.replace("  MTT = TVMTT\n", "  MTT = TVMTT\n  CV2 = NTR / 12\n").replace(
        "pk one_cpt_transit(cl=CL, v=V, n=NTR, mtt=MTT)",
        "pk one_cpt_ig(cl=CL, v=V, mat=MTT, cv2=CV2)",
    )
}

/// T6 (#1560) and T4 (#3258): the route is decided per subject **at its parameters**, on both
/// sides of the flip-flop rate, and every consumer takes the same one.
///
/// Occasion 2 opens at `t = 5` while dose 1 (abscissa `0.75`: transit's `KTR`, IG's
/// `1/(2·MAT·CV²)`) is still absorbing. `κ_CL(occ 2)` sets that occasion's `ke`: at
/// `ln(0.9/0.12)` it is `0.9`, past the abscissa; at `ln(0.5/0.12)` it is `0.5`, below it.
/// Occasion 1's `ke` is `0.12` in both. **Transit** takes the **walk** on both sides: its
/// windowed term serves every rate (#3258). **IG** takes the **twin** past its abscissa and the
/// walk below it — the discriminator and its negative, so restoring the per-pair abscissa test
/// for transit reddens only the transit row, and dropping it for IG only the IG row. For each
/// side, three consumers must agree: the router (`effective_model_for_eval_iov`), the value path
/// (`predict_iov`, bit-identical to the chosen engine) and the adjoint's recording (walk
/// counter). The non-IOV route is then pushed across the same rate by a covariate instead:
/// `WT` on `CL` to the third power. Finally the structural exclusions — SS, infusion — never
/// reach the walk.
#[test]
fn route_is_decided_per_subject_at_its_parameters_on_both_sides_of_flip_flop() {
    for (family, src, has_abscissa) in
        [("transit", TRANSIT_IOV_CL.to_string(), false), ("ig", ig_iov_cl(), true)]
    {
        route_on_both_sides_of_the_abscissa(family, &src, has_abscissa);
    }
}

/// [`route_is_decided_per_subject_at_its_parameters_on_both_sides_of_flip_flop`] for one model:
/// past the abscissa it takes the twin exactly when `has_abscissa`.
fn route_on_both_sides_of_the_abscissa(family: &str, src: &str, has_abscissa: bool) {
    let model = parse_model_string(src).expect("parse");
    let tw = twin(&model);
    let theta = model.default_params.theta.clone();
    let subject = subject_from(
        &[(0.0, 1, 70.0), (6.0, 2, 70.0)],
        &[(1.0, 1, 70.0), (3.0, 1, 70.0), (5.0, 2, 70.0), (7.0, 2, 70.0), (9.0, 2, 70.0)],
    );
    assert!(walk_eligible(&model, &subject), "{family}");
    for (ke2, below) in [(0.9, false), (0.5, true)] {
        let want_walk = below || !has_abscissa;
        let kappas = vec![vec![0.0], vec![(ke2 / 0.12_f64).ln()]];
        let stacked = [ETA_V, kappas[0][0], kappas[1][0]];
        let route = crate::pk::effective_model_for_eval_iov(&model, &subject, &theta, &stacked);
        assert_eq!(
            std::ptr::eq(route, &model),
            want_walk,
            "{family} ke₂ = {ke2}: router says {}",
            if std::ptr::eq(route, &model) { "walk" } else { "twin" }
        );
        let got = crate::pk::predict_iov(&model, &subject, &theta, &[ETA_V], &kappas);
        let engine = if want_walk {
            let (d, o, p) = iov_event_params(&model, &subject, &theta, &[ETA_V], &kappas);
            absorption_walk_predictions(model.pk_model, &subject, &d, &o, &p, None)
                .expect("in domain")
        } else {
            crate::pk::predict_iov(tw, &subject, &theta, &[ETA_V], &kappas)
        };
        for (a, b) in got.iter().zip(&engine) {
            assert!(
                a.is_finite() && a.to_bits() == b.to_bits(),
                "{family} ke₂ = {ke2}: {a} vs {b}"
            );
        }
        use crate::pk::absorption_walk::ABSORPTION_SENS_WALK_RUNS;
        ABSORPTION_SENS_WALK_RUNS.with(|c| c.set(0));
        crate::sens::ode_provider::adjoint::exact_eta_jacobian(
            &model,
            &subject,
            &theta,
            &[],
            &stacked,
        )
        .expect("the adjoint's recording is analytic on either route");
        let runs = ABSORPTION_SENS_WALK_RUNS.with(|c| c.get());
        assert_eq!(runs > 0, want_walk, "{family} ke₂ = {ke2}: sens walk ran {runs} times");
    }

    // Non-IOV: the same rate crossed by WT (CL ∝ WT³), κ = 0.
    for (wt2, below) in [(137.0, false), (112.0, true)] {
        let want_walk = below || !has_abscissa;
        let mut tv = subject_from(
            &[(0.0, 1, 70.0), (6.0, 2, wt2)],
            &[(1.0, 1, 70.0), (3.0, 1, 70.0), (5.0, 2, wt2), (7.0, 2, wt2), (9.0, 2, wt2)],
        );
        tv.occasions.clear();
        tv.dose_occasions.clear();
        let eta = [ETA_V, 0.0];
        // ke = 0.12·(WT/70)³: 0.90 at 137 kg, 0.52 at 112 kg, against KTR = 0.75.
        let route = crate::pk::effective_model_for_eval(&model, &tv, &theta, &eta);
        assert_eq!(std::ptr::eq(route, &model), want_walk, "{family} WT₂ = {wt2}");
        let got = crate::pk::compute_predictions_with_tv(&model, &tv, &theta, &eta);
        let want = if want_walk {
            let mut ev = crate::pk::EventPkParams::default();
            crate::pk::compute_event_pk_params_into(&model, &tv, &theta, &eta, &mut ev);
            absorption_walk_predictions(model.pk_model, &tv, &ev.dose, &ev.obs, &ev.pk_only, None)
                .expect("in domain")
        } else {
            crate::pk::compute_predictions_with_tv(tw, &tv, &theta, &eta)
        };
        for (a, b) in got.iter().zip(&want) {
            assert!(a.is_finite() && a.to_bits() == b.to_bits(), "{family} WT₂ = {wt2}");
        }
    }

    // Structural exclusions: an SS dose or an infusion is never walk-eligible.
    let mut ss = subject.clone();
    ss.doses[1] = DoseEvent::new(6.0, 100.0, 1, 0.0, true, 12.0);
    let mut inf = subject.clone();
    inf.doses[1] = DoseEvent::new(6.0, 100.0, 1, 50.0, false, 0.0);
    for (name, s) in [("SS", &ss), ("infusion", &inf)] {
        assert!(!walk_eligible(&model, s), "{name}");
        assert!(
            std::ptr::eq(
                crate::pk::effective_model_for_eval_iov(&model, s, &theta, &[ETA_V, 0.0, 0.0]),
                tw
            ),
            "{name}: the twin"
        );
    }
}

// ── A time-varying covariate on V1 reaches the twin's `obs_scale` (#3248) ───────────────

/// #3248: the ODE twin of a closed-form transit/IG model divides each observation by V1 at
/// that record's covariates, as the walk reads its concentration. The twin's
/// `obs_scale = V1` was evaluated once at the baseline, so with `V1 ∝ WT` and
/// `WT = 52 + 3j` on observation `j` it read twin/walk = WT_j/52 (1.000 → 1.519).
///
/// Engines: the walk (`absorption_walk_predictions`, called directly) vs
/// `compute_predictions_with_tv` on the twin, an ODE model. η ≠ 0 on both CL and V1; three
/// doses 12 h apart observed to 48 h, so every observation after the first carries residual
/// drug from a dose given at another WT. The covariate is written in
/// `[individual_parameters]` (not a `[covariate_model]`, which #3243 is about).
#[test]
fn the_twin_divides_by_v1_at_each_records_covariates() {
    let obs: Vec<(f64, u32, f64)> = [1.0, 3.0, 6.0, 11.0, 14.0, 23.0, 26.0, 30.0, 36.0, 48.0]
        .iter()
        .enumerate()
        .map(|(j, &t)| (t, 1, 52.0 + 3.0 * j as f64))
        .collect();
    let mut subject = subject_from(&[(0.0, 1, 52.0), (12.0, 1, 55.0), (24.0, 1, 64.0)], &obs);
    subject.covariates = wt(52.0);
    subject.occasions.clear();
    subject.dose_occasions.clear();
    let eta = [0.15, -0.2];
    for kernel in ["transit", "ig"] {
        let (thetas, params, pk) = match kernel {
            "transit" => (
                "  theta TVA(3.0, 0.0, 30.0)\n  theta TVB(2.5, 0.05, 24.0)",
                "  NTR = TVA\n  MTT = TVB",
                "pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT)",
            ),
            _ => (
                "  theta TVA(2.5, 0.05, 24.0)\n  theta TVB(0.5, 0.01, 5.0)",
                "  MAT = TVA\n  CV2 = TVB",
                "pk two_cpt_ig(cl=CL, v1=V1, q=Q, v2=V2, mat=MAT, cv2=CV2)",
            ),
        };
        let model = parse_model_string(&format!(
            "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV1(30.0, 1.0, 500.0)\n  \
             theta TVQ(3.0, 0.1, 100.0)\n  theta TVV2(60.0, 1.0, 1000.0)\n{thetas}\n  \
             omega ETA_CL ~ 0.09\n  omega ETA_V1 ~ 0.09\n  sigma PROP_ERR ~ 0.1 (sd)\n\
             [individual_parameters]\n  CL = TVCL * (WT/70)^0.75 * exp(ETA_CL)\n  \
             V1 = TVV1 * (WT/70) * exp(ETA_V1)\n  Q = TVQ\n  V2 = TVV2\n{params}\n\
             [structural_model]\n  {pk}\n[error_model]\n  DV ~ proportional(PROP_ERR)\n\
             [fit_options]\n  ode_reltol = 1e-12\n  ode_abstol = 1e-14\n"
        ))
        .expect("the #3248 twin fixture parses");
        let theta = model.default_params.theta.clone();
        let mut ev = crate::pk::EventPkParams::default();
        crate::pk::compute_event_pk_params_into(&model, &subject, &theta, &eta, &mut ev);
        let walk = absorption_walk_predictions(
            model.pk_model,
            &subject,
            &ev.dose,
            &ev.obs,
            &ev.pk_only,
            None,
        )
        .unwrap_or_else(|| panic!("{kernel}: the fixture sits in the tilting domain"));
        let tw = crate::pk::compute_predictions_with_tv(twin(&model), &subject, &theta, &eta);
        let rel = worst_rel(&tw, &walk);
        println!("#3248 {kernel}: twin vs walk {rel:.3e}");
        // Realised: 4.6e-13 (transit), 5.2e-13 (ig), the twin's `ode_reltol = 1e-12`
        // error; ~10x headroom.
        assert!(rel < 5e-12, "{kernel}: twin vs walk {rel:.3e}");
    }
}

/// #3248 NONMEM anchor (`nonmem_anchor/obs_scale_tv_wt.ctl`): a 2-cpt model with an n = 3
/// transit chain and `V1 ∝ WT`, WT changing on every record (doubling over 96 h), observed as
/// NONMEM's `S5 = V1` — compartment 5 scaled by V1 on the current record. ADVAN13 TOL=12, all
/// θ FIX, zero Ω/Σ, so IPRED is the typical profile. Two ferx models read it:
///
/// - a plain `[odes]` model, the explicit chain with `[scaling] obs_scale = V1`, on the
///   NONMEM-keyed data: the ODE event walk on all eight subjects;
/// - the closed form `pk two_cpt_transit` on the ferx-keyed data, all of whose subjects the
///   closed-form **walk** serves: the `FORM = 1` subjects (MTT × 20, flip-flop) too, since
///   #3258 (they used to go to the ODE twin). The route is asserted per subject;
/// - the ODE **twin** itself (`obs_scale = V1`) on the `FORM = 1` subjects, the leg that keeps
///   #3248's fix anchored (plan amendment G5).
///
/// Before #3248 both `obs_scale` routes divided by the baseline V1, so they missed NONMEM by up
/// to V1(96 h)/V1(0) − 1 = 1.0 relative, while the walk, which reads its concentration at the
/// record's V1, matched.
#[test]
fn obs_scale_under_a_time_varying_v1_matches_nonmem_on_every_route() {
    let common = "[parameters]\n  theta TVCL(4.0, FIX)\n  theta TVV1(30.0, FIX)\n  \
                  theta TVQ(3.0, FIX)\n  theta TVV2(60.0, FIX)\n  theta TVMTT(2.0, FIX)\n  \
                  omega ETA_CL ~ 0.09\n  sigma PROP_ERR ~ 0.1 (sd)\n[individual_parameters]\n  \
                  CL = TVCL * (WT/70)^0.75 * exp(ETA_CL)\n  V1 = TVV1 * (WT/70)\n  Q = TVQ\n  \
                  V2 = TVV2\n  MTT = TVMTT * (1 + 19 * FORM)\n";
    let tail = "[error_model]\n  DV ~ proportional(PROP_ERR)\n[fit_options]\n  \
                ode_reltol = 1e-12\n  ode_abstol = 1e-14\n";
    let ode = parse_model_string(&format!(
        "{common}  KTR = 4 / MTT\n[structural_model]\n  \
         ode(obs_cmt=central, states=[tr1, tr2, tr3, tr4, central, periph])\n[odes]\n  \
         d/dt(tr1) = -KTR * tr1\n  d/dt(tr2) = KTR * tr1 - KTR * tr2\n  \
         d/dt(tr3) = KTR * tr2 - KTR * tr3\n  d/dt(tr4) = KTR * tr3 - KTR * tr4\n  \
         d/dt(central) = KTR * tr4 - (CL/V1 + Q/V1) * central + Q/V2 * periph\n  \
         d/dt(periph) = Q/V1 * central - Q/V2 * periph\n[scaling]\n  obs_scale = V1\n{tail}"
    ))
    .expect("the ODE anchor model parses");
    let closed = parse_model_string(&format!(
        "{common}  NTR = 3\n[structural_model]\n  \
         pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT)\n{tail}"
    ))
    .expect("the closed-form anchor model parses");
    let tw = twin(&closed);
    let load = |f: &str| {
        crate::read_nonmem_csv(std::path::Path::new(&format!("nonmem_anchor/{f}")), None, None)
            .expect("the anchor data loads")
    };
    let (pop_ode, pop_closed) = (load("obs_scale_tv_wt.csv"), load("obs_scale_tv_wt_ferx.csv"));
    // NONMEM's IPRED per subject, observation rows (MDV = 0) in record order.
    let rows = nm_rows("nonmem_anchor/results/obs_scale_tv_wt.tab");
    let header = rows.iter().find(|r| r.first().map(String::as_str) == Some("ID")).expect("header");
    let at = |l: &str| header.iter().position(|h| h == l).expect(l);
    let (id, ipred, mdv) = (at("ID"), at("IPRED"), at("MDV"));
    let mut nm: HashMap<String, Vec<f64>> = HashMap::new();
    for r in rows.iter().filter(|r| r.len() == header.len() && r[0] != "ID") {
        let num = |i: usize| -> f64 { r[i].parse().expect("a float") };
        if num(mdv) == 0.0 {
            nm.entry(format!("{}", num(id) as i64)).or_default().push(num(ipred));
        }
    }
    let theta = closed.default_params.theta.clone();
    let eta = [0.0];
    let mut worst = [0.0f64; 4]; // [ODE, walk FORM 0, walk FORM 1 (flip-flop), twin FORM 1]
    let mut flip_flop = 0usize;
    for (so, sc) in pop_ode.subjects.iter().zip(&pop_closed.subjects) {
        assert!(so.has_tv_covariates() && sc.has_tv_covariates(), "subject {}", so.id);
        let rel =
            worst_rel(&crate::pk::compute_predictions_with_tv(&ode, so, &theta, &eta), &nm[&so.id]);
        worst[0] = worst[0].max(rel); // nan-ok: worst_rel asserts every value finite
        let slow = sc.covariates["FORM"] == 1.0;
        let route = crate::pk::effective_model_for_eval(&closed, sc, &theta, &eta);
        assert!(std::ptr::eq(route, &closed), "subject {}: the walk serves it", sc.id);
        flip_flop += usize::from(slow);
        let got = crate::pk::compute_predictions_with_tv(&closed, sc, &theta, &eta);
        let rel = worst_rel(&got, &nm[&sc.id]);
        let w = &mut worst[1 + usize::from(slow)];
        *w = w.max(rel); // nan-ok: worst_rel asserts every value finite
        if slow {
            let rel = worst_rel(
                &crate::pk::compute_predictions_with_tv(tw, sc, &theta, &eta),
                &nm[&sc.id],
            );
            worst[3] = worst[3].max(rel); // nan-ok: worst_rel asserts every value finite
        }
    }
    println!(
        "#3248 anchor vs NONMEM: ODE {:.3e}, walk {:.3e}, walk flip-flop {:.3e}, twin {:.3e}",
        worst[0], worst[1], worst[2], worst[3]
    );
    assert_eq!((pop_closed.subjects.len(), flip_flop), (8, 4), "subjects, of which flip-flop");
    // Realised (Linux x86_64 and macOS arm64 alike, before #3258): ODE 4.2e-10, walk 8.6e-12,
    // twin 4.2e-10 — the ODE routes' RK45 at `ode_reltol = 1e-12` against ADVAN13 TOL=12; ~12x
    // headroom. The walk on the flip-flop subjects (#3258): 4.2e-10 (macOS arm64), equal to the
    // twin there: NONMEM's own error on those subjects, not the walk's. With the
    // value path put back on the baseline snapshot: ODE and twin 1.0 relative off, the walk
    // unchanged.
    assert!(worst[0] < 5e-9, "ODE vs NONMEM {:.3e}", worst[0]);
    assert!(worst[1] < 1e-10, "walk vs NONMEM {:.3e}", worst[1]);
    assert!(worst[2] < 5e-9, "walk (flip-flop) vs NONMEM {:.3e}", worst[2]);
    assert!(worst[3] < 5e-9, "twin vs NONMEM {:.3e}", worst[3]);
}

// ── A NaN parameter (#2134) ─────────────────────────────────────────────────────────────

/// The four closed-form absorption models on a static subject, and the observation index
/// of the first record after dose 2 (`t = 6`) has arrived: the record a `NaN` disposition
/// starts on in [`a_nan_parameter_from_one_record_on_is_served_as_nan_by_the_walk`], and the
/// first one a `NaN` kernel on dose 2 reaches.
fn nan_cases() -> Vec<(CompiledModel, Subject, usize)> {
    let static_subject = |doses: &[(f64, u32, f64)], obs: &[(f64, u32, f64)]| {
        let mut s = subject_from(doses, obs);
        s.dose_covariates.clear();
        s.obs_covariates.clear();
        s
    };
    vec![
        (model_1cpt("transit"), static_subject(&DOSES_1, &OBS_1), 5),
        (model_1cpt("ig"), static_subject(&DOSES_1, &OBS_1), 5),
        (model_2cpt("transit"), static_subject(&DOSES_2, &OBS_2), 4),
        (model_2cpt("ig"), static_subject(&DOSES_2, &OBS_2), 4),
    ]
}

/// The dense readouts (#3423) carry the walk's own verdicts. At each observation time an
/// `After` readout is that observation's prediction bit for bit (0, finite or `NaN`). Just
/// before it, with no dose arriving in between, a readout is `NaN` exactly when that
/// observation is. Past the last event a readout is `NaN` exactly when any observation is
/// (no fixture here has an onset acting only after its last observation).
fn assert_readouts_mirror_the_walk(
    label: &str, model: &CompiledModel, subject: &Subject, at_dose: &[PkParams],
    at_obs: &[PkParams], preds: &[f64],
) {
    use crate::pk::readouts::Readout;
    const GAP: f64 = 0.01;
    let end = subject.obs_times.last().unwrap() + 5.0;
    let mut rs = vec![Readout::after(end)];
    for &t in &subject.obs_times {
        rs.push(Readout::after(t - GAP));
        rs.push(Readout::after(t));
    }
    rs.sort_by(|a, b| a.time.total_cmp(&b.time));
    let dense = absorption_walk_readouts(model.pk_model, subject, at_dose, at_obs, &[], &rs)
        .unwrap_or_else(|| panic!("{label}: the walk serves the readouts"));
    let same = |a: f64, b: f64| (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits();
    for (j, &t) in subject.obs_times.iter().enumerate() {
        let arrives_between = subject.doses.iter().zip(at_dose).any(|(d, p)| {
            let a = d.time + p.lagtime();
            a > t - GAP && a <= t
        });
        assert!(!arrives_between, "{label}: premise — no arrival in ({}, {t}]", t - GAP);
        let at = rs.iter().position(|r| r.time == t).unwrap();
        assert!(same(dense[at], preds[j]), "{label}: t = {t}: {} vs {}", dense[at], preds[j]);
        let before = rs.iter().position(|r| r.time == t - GAP).unwrap();
        assert_eq!(
            dense[before].is_nan(),
            preds[j].is_nan(),
            "{label}: t = {}: {} next to {}",
            t - GAP,
            dense[before],
            preds[j]
        );
    }
    let tail = *dense.last().unwrap();
    assert_eq!(tail.is_nan(), preds.iter().any(|p| p.is_nan()), "{label}: tail {tail}");
}

/// #2134: a `NaN` `CL`, `V` or `V2` from one observation record on, or a `NaN` kernel
/// parameter on one dose record, is served `NaN` from the record it reaches on, and every
/// record before it keeps the walk's ordinary value — bit for bit, states included. The
/// walk used to answer any `NaN` with `WalkDomain::Invalid` and an all-zero vector for the
/// whole subject, so the records before the `NaN`, which had valid parameters, read 0 too.
///
/// Mutations (run): restore `return Some(preds)` for a `NaN` (send it to `Invalid` in
/// `walk_domain`) → every row dies on its finite-before half; drop the `poisoned` state
/// fill → the `NaN` rows read finite values from a stale state; drop
/// `|| vol.val().is_nan()` from `per_volume` → the `V` rows read 0.
#[test]
fn a_nan_parameter_from_one_record_on_is_served_as_nan_by_the_walk() {
    use crate::types::PK_IDX_V2;
    use crate::types::{PK_IDX_CL, PK_IDX_CV2, PK_IDX_MAT, PK_IDX_MTT, PK_IDX_N, PK_IDX_V};
    for (model, subject, bad_from) in nan_cases() {
        let name = format!("{:?}", model.pk_model);
        let two_cpt = matches!(model.pk_model, PkModel::TwoCptTransit | PkModel::TwoCptIg);
        let (slot_a, slot_b) = match model.pk_model {
            PkModel::OneCptIg | PkModel::TwoCptIg => (PK_IDX_MAT, PK_IDX_CV2),
            _ => (PK_IDX_N, PK_IDX_MTT),
        };
        let theta = model.default_params.theta.clone();
        let pk =
            (model.pk_param_fn)(&theta, &[ETA_V, 0.0, 0.0, 0.0, 0.0], &subject.covariates, 0.0);
        let dose = vec![pk; subject.doses.len()];
        let obs = vec![pk; subject.obs_times.len()];
        let mut clean_states = Vec::new();
        let clean = absorption_walk_predictions(
            model.pk_model,
            &subject,
            &dose,
            &obs,
            &[],
            Some(&mut clean_states),
        )
        .expect("inside the domain");
        assert_readouts_mirror_the_walk(&name, &model, &subject, &dose, &obs, &clean);
        assert!(
            subject.doses[1].time + pk.lagtime() < subject.obs_times[bad_from]
                && subject.doses[1].time + pk.lagtime() > subject.obs_times[bad_from - 1],
            "{name}: record {bad_from} is not the first after dose 2 arrives"
        );
        let mut rows: Vec<(String, Vec<PkParams>, Vec<PkParams>)> = Vec::new();
        let mut disp = vec![("CL", PK_IDX_CL), ("V", PK_IDX_V)];
        if two_cpt {
            disp.push(("V2", PK_IDX_V2));
        }
        for (label, idx) in disp {
            let mut bad = pk;
            bad.values[idx] = f64::NAN;
            let at_obs = (0..obs.len()).map(|j| if j < bad_from { pk } else { bad }).collect();
            rows.push((format!("{label} on the observations"), dose.clone(), at_obs));
        }
        for (label, idx) in [("kernel a", slot_a), ("kernel b", slot_b)] {
            let mut at_dose = dose.clone();
            at_dose[1].values[idx] = f64::NAN;
            rows.push((format!("{label} on dose 2"), at_dose, obs.clone()));
        }
        for (label, at_dose, at_obs) in rows {
            let mut states = Vec::new();
            let preds = absorption_walk_predictions(
                model.pk_model,
                &subject,
                &at_dose,
                &at_obs,
                &[],
                Some(&mut states),
            )
            .unwrap_or_else(|| panic!("{name} {label}: the walk serves a NaN, not the twin"));
            let l = format!("{name} {label}");
            assert_readouts_mirror_the_walk(&l, &model, &subject, &at_dose, &at_obs, &preds);
            for j in 0..preds.len() {
                if j < bad_from {
                    assert!(
                        clean[j] > 0.0 && preds[j].to_bits() == clean[j].to_bits(),
                        "{name} {label}: record {j} precedes the NaN and must keep its \
                         walked value {}, not {}",
                        clean[j],
                        preds[j]
                    );
                    assert_eq!(states[j], clean_states[j], "{name} {label}: states {j}");
                } else {
                    assert!(
                        preds[j].is_nan() && states[j].iter().all(|s| s.is_nan()),
                        "{name} {label}: record {j} is at or after the NaN and must be NaN, \
                         not {} / {:?}",
                        preds[j],
                        states[j]
                    );
                }
            }
        }
    }
}

/// A `NaN` lagtime on one dose record makes an event time non-finite: the walk serves every
/// observation `NaN` (#1189), and every dense readout (#3423) is `NaN` too, including those
/// before that dose.
#[test]
fn a_nan_lagtime_makes_every_readout_nan() {
    use crate::pk::readouts::Readout;
    for (model, subject, _) in nan_cases() {
        let name = format!("{:?}", model.pk_model);
        let theta = model.default_params.theta.clone();
        let pk =
            (model.pk_param_fn)(&theta, &[ETA_V, 0.0, 0.0, 0.0, 0.0], &subject.covariates, 0.0);
        let mut at_dose = vec![pk; subject.doses.len()];
        at_dose[1].values[crate::types::PK_IDX_LAGTIME] = f64::NAN;
        let at_obs = vec![pk; subject.obs_times.len()];
        let preds =
            absorption_walk_predictions(model.pk_model, &subject, &at_dose, &at_obs, &[], None)
                .unwrap_or_else(|| panic!("{name}: the walk serves this subject"));
        assert!(preds.iter().all(|p| p.is_nan()), "{name}: {preds:?}");
        let rs: Vec<Readout> = (0..=40).map(|k| Readout::after(k as f64 * 0.75)).collect();
        let dense = absorption_walk_readouts(model.pk_model, &subject, &at_dose, &at_obs, &[], &rs)
            .unwrap_or_else(|| panic!("{name}: the walk serves the readouts"));
        assert!(dense.iter().all(|v| v.is_nan()), "{name}: {dense:?}");
    }
}

/// #2134: with `CL` `NaN` on every record, the walk and the static closed form
/// (`compute_predictions`) both serve `NaN` at every observation, so whether a subject's
/// unusable covariate is reported no longer depends on whether it happens to vary over
/// time — the absorption-model row of #2039's event-driven parity. Both used to serve 0.
///
/// Mutation (run): restore `return T::from_f64(0.0)` for a `NaN` `ke` in
/// `one_cpt_transit_amt_g` → the `OneCptTransit` superposition premise dies.
#[test]
fn walk_and_static_closed_form_agree_on_a_constant_nan_clearance() {
    for (model, subject, _) in nan_cases() {
        let name = format!("{:?}", model.pk_model);
        let theta = model.default_params.theta.clone();
        let mut pk =
            (model.pk_param_fn)(&theta, &[ETA_V, 0.0, 0.0, 0.0, 0.0], &subject.covariates, 0.0);
        pk.values[crate::types::PK_IDX_CL] = f64::NAN;
        let superposition =
            crate::pk::compute_predictions(model.pk_model, &Default::default(), &subject, &pk);
        assert!(
            superposition.iter().all(|p| p.is_nan()),
            "{name}: the static closed form must serve NaN: {superposition:?}"
        );
        let walk = absorption_walk_predictions(
            model.pk_model,
            &subject,
            &vec![pk; subject.doses.len()],
            &vec![pk; subject.obs_times.len()],
            &[],
            None,
        )
        .expect("the walk serves a NaN");
        assert!(
            walk.iter().all(|p| p.is_nan()),
            "{name}: the walk must serve the NaN the static closed form does: {walk:?}"
        );
    }
}

/// #2134 review: a `NaN` disposition on a record that governs no elapsed time — here the
/// first dose record, whose interval has zero length — never acts, so it must poison
/// nothing. The event-driven and ODE engines advance to the next record on that record's
/// own (finite) snapshot; the walk once set its poison flag from any record's snapshot
/// and served the whole profile `NaN`. Every prediction and state must equal the clean
/// walk bit for bit.
///
/// Mutation (run): check `disposition_is_nan(pk_now)` before the `ev.time > cur_t` test
/// → every row dies with an all-`NaN` profile.
#[test]
fn a_nan_disposition_on_a_record_governing_no_interval_poisons_nothing() {
    use crate::types::{PK_IDX_CL, PK_IDX_V, PK_IDX_V2};
    for (model, subject, _) in nan_cases() {
        let name = format!("{:?}", model.pk_model);
        let theta = model.default_params.theta.clone();
        let pk =
            (model.pk_param_fn)(&theta, &[ETA_V, 0.0, 0.0, 0.0, 0.0], &subject.covariates, 0.0);
        assert!(
            subject.doses[0].time < subject.obs_times[0],
            "{name}: premise — the first dose record opens the timeline"
        );
        let dose = vec![pk; subject.doses.len()];
        let obs = vec![pk; subject.obs_times.len()];
        let mut clean_states = Vec::new();
        let clean = absorption_walk_predictions(
            model.pk_model,
            &subject,
            &dose,
            &obs,
            &[],
            Some(&mut clean_states),
        )
        .expect("inside the domain");
        let two_cpt = matches!(model.pk_model, PkModel::TwoCptTransit | PkModel::TwoCptIg);
        let mut slots = vec![("CL", PK_IDX_CL), ("V", PK_IDX_V)];
        if two_cpt {
            slots.push(("V2", PK_IDX_V2));
        }
        for (label, idx) in slots {
            let mut at_dose = dose.clone();
            at_dose[0].values[idx] = f64::NAN;
            let mut states = Vec::new();
            let preds = absorption_walk_predictions(
                model.pk_model,
                &subject,
                &at_dose,
                &obs,
                &[],
                Some(&mut states),
            )
            .unwrap_or_else(|| panic!("{name} {label}: the walk serves this subject"));
            for (j, (p, c)) in preds.iter().zip(&clean).enumerate() {
                assert!(
                    *c > 0.0 && p.to_bits() == c.to_bits(),
                    "{name} {label} = NaN on the first dose record only: record {j} must keep \
                     {c}, not {p}"
                );
                assert_eq!(states[j], clean_states[j], "{name} {label}: states {j}");
            }
        }
    }
}

/// #2134 review: a `NaN` still reaches the objective when a finite non-physical parameter
/// elsewhere makes the subject `WalkDomain::Invalid`. The `0` penalty stands before the
/// `NaN` onset and the `NaN` is served from it on, so the subject's objective is
/// non-finite rather than a confident zero. Three ways to be `Invalid`: a finite `CL ≤ 0`
/// on an interval before the onset, a finite non-physical kernel on dose 1 (the pre-scan),
/// and — which must **not** count — one on a dose arriving only after the onset, which is
/// never evaluated, so the records before the onset keep their walked values.
///
/// Mutation (run): answer `Invalid` with the bare all-zero `Some(preds)` → the first two
/// rows die on their `NaN` half; scan every dose regardless of the onset → the third row
/// dies on its finite half.
#[test]
fn a_nan_wins_over_a_finite_non_physical_parameter_in_the_walk() {
    use crate::types::{PK_IDX_CL, PK_IDX_CV2, PK_IDX_MTT};
    for (model, subject, bad_from) in nan_cases() {
        let name = format!("{:?}", model.pk_model);
        let kernel_b = match model.pk_model {
            PkModel::OneCptIg | PkModel::TwoCptIg => PK_IDX_CV2,
            _ => PK_IDX_MTT,
        };
        let theta = model.default_params.theta.clone();
        let pk =
            (model.pk_param_fn)(&theta, &[ETA_V, 0.0, 0.0, 0.0, 0.0], &subject.covariates, 0.0);
        let dose = vec![pk; subject.doses.len()];
        let clean = absorption_walk_predictions(
            model.pk_model,
            &subject,
            &dose,
            &vec![pk; subject.obs_times.len()],
            &[],
            None,
        )
        .expect("inside the domain");
        let mut nan_cl = pk;
        nan_cl.values[PK_IDX_CL] = f64::NAN;
        let mut neg_cl = pk;
        neg_cl.values[PK_IDX_CL] = -1.0;
        // CL < 0 on record 1, NaN from `bad_from` on.
        let at_obs_neg: Vec<PkParams> = (0..subject.obs_times.len())
            .map(|j| match j {
                1 => neg_cl,
                j if j >= bad_from => nan_cl,
                _ => pk,
            })
            .collect();
        let at_obs_nan: Vec<PkParams> =
            (0..subject.obs_times.len()).map(|j| if j >= bad_from { nan_cl } else { pk }).collect();
        let mut bad_kernel_1 = dose.clone();
        bad_kernel_1[0].values[kernel_b] = -1.0;
        let mut bad_kernel_last = dose.clone();
        *bad_kernel_last.last_mut().unwrap() = {
            let mut p = pk;
            p.values[kernel_b] = -1.0;
            p
        };
        assert!(
            subject.doses.last().unwrap().time > subject.obs_times[bad_from],
            "{name}: premise — the last dose arrives after the NaN onset"
        );
        for (label, at_dose, at_obs, zero_before) in [
            ("CL < 0 before the onset", dose.clone(), at_obs_neg, true),
            ("dose 1 kernel non-physical", bad_kernel_1, at_obs_nan.clone(), true),
            ("a post-onset dose's kernel non-physical", bad_kernel_last, at_obs_nan, false),
        ] {
            let preds =
                absorption_walk_predictions(model.pk_model, &subject, &at_dose, &at_obs, &[], None)
                    .unwrap_or_else(|| panic!("{name} {label}: the walk serves this subject"));
            let l = format!("{name} {label}");
            assert_readouts_mirror_the_walk(&l, &model, &subject, &at_dose, &at_obs, &preds);
            for (j, p) in preds.iter().enumerate() {
                if j >= bad_from {
                    assert!(p.is_nan(), "{name} {label}: record {j} must be NaN, not {p}");
                } else if zero_before {
                    assert_eq!(*p, 0.0, "{name} {label}: record {j} keeps the 0 penalty");
                } else {
                    assert_eq!(
                        p.to_bits(),
                        clean[j].to_bits(),
                        "{name} {label}: record {j} precedes everything wrong: {p} vs {}",
                        clean[j]
                    );
                }
            }
        }
    }
}

// ── A `[covariate_model]` reaches the twin once (#3243) ─────────────────────────────────

/// A closed-form 2-cpt absorption model whose covariate effects come from a
/// `[covariate_model]` block holding `relations` (one per line).
fn model_2cpt_covmodel(kernel: &str, relations: &str) -> CompiledModel {
    let (thetas, params, pk) = match kernel {
        "transit" => (
            "  theta TVA(3.0, 0.0, 30.0)\n  theta TVB(2.5, 0.05, 24.0)",
            "  NTR = TVA\n  MTT = TVB",
            "pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT)",
        ),
        "ig" => (
            "  theta TVA(2.5, 0.05, 24.0)\n  theta TVB(0.5, 0.01, 5.0)",
            "  MAT = TVA\n  CV2 = TVB",
            "pk two_cpt_ig(cl=CL, v1=V1, q=Q, v2=V2, mat=MAT, cv2=CV2)",
        ),
        other => panic!("unknown kernel {other}"),
    };
    let src = format!(
        r#"
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV1(30.0, 1.0, 500.0)
  theta TVQ(3.0, 0.1, 100.0)
  theta TVV2(60.0, 1.0, 1000.0)
{thetas}
  omega ETA_CL ~ 0.09
  omega ETA_V1 ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V1  = TVV1 * exp(ETA_V1)
  Q   = TVQ
  V2  = TVV2
{params}
[structural_model]
  {pk}
[covariates]
  WT  continuous
  SEX categorical(levels = [0, 1])
[covariate_model]
{relations}
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_reltol = 1e-12
  ode_abstol = 1e-14
"#
    );
    parse_model_string(&src).expect("the covariate-model fixture parses")
}

/// #3243: the ODE twin of a closed-form transit/IG model applies a `[covariate_model]`
/// relation exactly once, as the closed form does. The twin's source is rebuilt from the
/// blocks *after* the covariate desugar has written each relation into
/// `[individual_parameters]`; re-emitting the `[covariate_model]` block as well made the
/// twin's own parse desugar it a second time (twin/walk = 1/f_CL on the #3234 data).
///
/// Engines: the closed side is the walk (`absorption_walk_predictions`, called directly);
/// the other is `compute_predictions_with_tv` on the twin, an ODE model. η = 0, static
/// covariates away from every centre (`WT = 52` vs 70, `SEX = 1` vs ref 0) — static, so this
/// case is about the covariate model alone (a time-varying V1 is
/// `the_twin_divides_by_v1_at_each_records_covariates`, #3248) — and three doses
/// 12 h apart observed to 48 h, so every observation after the first dose carries residual
/// drug. Each relation set is its own case — CL alone (seen in trough and AUC), V1 alone
/// (seen only in the shape and the peak), and both plus a categorical on CL — so a double
/// application on either parameter reddens its own case.
///
/// The re-emitted block failed two ways, and the cases cover both: with auto-generated θ
/// names (`cl`, `v1`) the second desugar defers to the θ the first one declared and
/// multiplies the factor in again; with explicit `=> NAME(...)` names (`cl_v1_sex`) it
/// declares that θ twice, so the twin's parse fails and the model silently has no twin.
/// Every case is evaluated before the one assertion, so a red run lists all six.
#[test]
fn the_twin_applies_a_covariate_model_relation_once() {
    let mut subject = subject_from(
        &[(0.0, 1, 52.0), (12.0, 1, 52.0), (24.0, 1, 52.0)],
        &[
            (1.0, 1, 52.0),
            (3.0, 1, 52.0),
            (6.0, 1, 52.0),
            (11.0, 1, 52.0),
            (14.0, 1, 52.0),
            (23.0, 1, 52.0),
            (26.0, 1, 52.0),
            (30.0, 1, 52.0),
            (36.0, 1, 52.0),
            (48.0, 1, 52.0),
        ],
    );
    subject.occasions.clear();
    subject.dose_occasions.clear();
    let with_sex = |m: &mut HashMap<String, f64>| {
        m.insert("WT".to_string(), 52.0);
        m.insert("SEX".to_string(), 1.0);
    };
    with_sex(&mut subject.covariates);
    subject.dose_covariates.iter_mut().for_each(with_sex);
    subject.obs_covariates.iter_mut().for_each(with_sex);
    let cases = [
        ("cl", "  CL ~ WT power(center = 70)"),
        ("v1", "  V1 ~ WT power(center = 70)"),
        (
            "cl_v1_sex",
            "  CL ~ WT power(center = 70) => THETA_CL_WT(0.75, 0.01, 5.0)\n  \
             CL ~ SEX categorical(ref = 0) => THETA_CL_SEX_1(-0.3, -1.0, 5.0)\n  \
             V1 ~ WT power(center = 70) => THETA_V1_WT(1.0, 0.01, 5.0)",
        ),
    ];
    let eta = [0.0, 0.0];
    // Every case is checked before anything is asserted, so one run names each red case.
    let mut red: Vec<String> = Vec::new();
    for kernel in ["transit", "ig"] {
        for (case, relations) in cases {
            let model = model_2cpt_covmodel(kernel, relations);
            let Some(tw) = model.absorption_ode_equivalent.as_ref().map(|e| e.built()) else {
                red.push(format!("{kernel}/{case}: no ODE twin was built"));
                continue;
            };
            // Auto-generated θ start at PsN's scm defaults (~0.001), where every factor is
            // ≈ 1; set each covariate θ so its factor is far from 1 (0.80, 0.74, 0.70).
            let mut theta = model.default_params.theta.clone();
            for (name, value) in
                [("THETA_CL_WT", 0.75), ("THETA_V1_WT", 1.0), ("THETA_CL_SEX_1", -0.3)]
            {
                if let Some(i) = model.theta_names.iter().position(|n| n == name) {
                    theta[i] = value;
                }
            }
            let mut ev = crate::pk::EventPkParams::default();
            crate::pk::compute_event_pk_params_into(&model, &subject, &theta, &eta, &mut ev);
            let walk = absorption_walk_predictions(
                model.pk_model,
                &subject,
                &ev.dose,
                &ev.obs,
                &ev.pk_only,
                None,
            )
            .unwrap_or_else(|| panic!("{kernel}/{case}: the fixture sits in the tilting domain"));
            let tw = crate::pk::compute_predictions_with_tv(tw, &subject, &theta, &eta);
            let rel = worst_rel(&tw, &walk);
            println!("#3243 {kernel}/{case}: twin vs walk {rel:.3e}");
            // Realised at c92fa891d + fix: ≤ 4.6e-13 (ig/v1), the twin's own
            // `ode_reltol = 1e-12` error; ~11x headroom. Unfixed: 0.32 (transit/cl).
            if !(rel < 5e-12) {
                red.push(format!("{kernel}/{case}: twin vs walk {rel:.3e}"));
            }
        }
    }
    assert!(red.is_empty(), "twin and walk disagree:\n{}", red.join("\n"));
}

/// #3243 NONMEM anchor (`nonmem_anchor/transit_covmodel_twin.ctl`): a 2-cpt transit model whose
/// covariate effects on CL (WT, SEX), V1 (WT) and MTT (FORM) all come from a
/// `[covariate_model]`, against NONMEM's typical profile (ADVAN13 TOL=12, explicit n = 3
/// Erlang chain, all θ FIX, zero Ω/Σ). `FORM = 1` (MTT × 20, KTR = 0.1) puts four of the eight
/// subjects in flip-flop. Since #3258 the production route serves all eight on the closed-form
/// **walk** (the route is asserted per subject); the ODE **twin** is evaluated on the four
/// flip-flop subjects directly, the leg that keeps #3243's fix anchored (plan amendment G5).
///
/// The covariate θ are declared in `[parameters]` under the names the relations auto-generate,
/// so the desugar defers to them — the path on which the pre-#3243 twin multiplied every factor
/// in a second time (measured with the fix reverted: twin subjects 1.0 relative off NONMEM,
/// walk subjects unchanged at 6.7e-12).
#[test]
fn covariate_model_on_both_routes_matches_nonmem() {
    let model = parse_model_string(
        r#"
[parameters]
  theta TVCL(4.0, FIX)
  theta TVV1(30.0, FIX)
  theta TVQ(3.0, FIX)
  theta TVV2(60.0, FIX)
  theta TVMTT(2.0, FIX)
  theta THETA_CL_WT(0.75, FIX)
  theta THETA_CL_SEX_1(-0.3, FIX)
  theta THETA_V1_WT(1.0, FIX)
  theta THETA_MTT_FORM_1(19.0, FIX)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V1  = TVV1
  Q   = TVQ
  V2  = TVV2
  MTT = TVMTT
  NTR = 3
[covariates]
  WT   continuous
  SEX  categorical(levels = [0, 1])
  FORM categorical(levels = [0, 1])
[covariate_model]
  CL  ~ WT   power(center = 70)
  CL  ~ SEX  categorical(ref = 0)
  V1  ~ WT   power(center = 70)
  MTT ~ FORM categorical(ref = 0)
[structural_model]
  pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT)
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_reltol = 1e-12
  ode_abstol = 1e-14
"#,
    )
    .expect("the anchor model parses");
    let tw = twin(&model);
    let pop = crate::read_nonmem_csv(
        std::path::Path::new("nonmem_anchor/transit_covmodel_twin_ferx.csv"),
        None,
        None,
    )
    .expect("the anchor data loads");
    // NONMEM's IPRED per subject, observation rows (MDV = 0) in record order.
    let rows = nm_rows("nonmem_anchor/results/transit_covmodel_twin.tab");
    let header = rows.iter().find(|r| r.first().map(String::as_str) == Some("ID")).expect("header");
    let at = |l: &str| header.iter().position(|h| h == l).expect(l);
    let (id, ipred, mdv) = (at("ID"), at("IPRED"), at("MDV"));
    let mut nm: HashMap<String, Vec<f64>> = HashMap::new();
    for r in rows.iter().filter(|r| r.len() == header.len() && r[0] != "ID") {
        let num = |i: usize| -> f64 { r[i].parse().expect("a float") };
        if num(mdv) == 0.0 {
            nm.entry(format!("{}", num(id) as i64)).or_default().push(num(ipred));
        }
    }
    let theta = model.default_params.theta.clone();
    let eta = [0.0];
    let mut worst = [0.0f64; 3]; // [walk FORM 0, walk FORM 1 (flip-flop), twin FORM 1]
    let mut flip_flop = 0usize;
    for s in &pop.subjects {
        let slow = s.covariates["FORM"] == 1.0;
        let route = crate::pk::effective_model_for_eval(&model, s, &theta, &eta);
        assert!(std::ptr::eq(route, &model), "subject {}: the walk serves it", s.id);
        flip_flop += usize::from(slow);
        let got = crate::pk::compute_predictions_with_tv(&model, s, &theta, &eta);
        let rel = worst_rel(&got, &nm[&s.id]);
        let w = &mut worst[usize::from(slow)];
        *w = w.max(rel); // nan-ok: worst_rel asserts every value finite
        if slow {
            let rel =
                worst_rel(&crate::pk::compute_predictions_with_tv(tw, s, &theta, &eta), &nm[&s.id]);
            worst[2] = worst[2].max(rel); // nan-ok: worst_rel asserts every value finite
        }
    }
    println!(
        "#3243 anchor vs NONMEM: walk {:.3e}, walk flip-flop {:.3e}, twin {:.3e}",
        worst[0], worst[1], worst[2]
    );
    assert_eq!((pop.subjects.len(), flip_flop), (8, 4), "subjects, of which flip-flop");
    // Realised at c92fa891d + fix (macOS arm64): walk 6.7e-12, twin 4.3e-10 — the twin's
    // RK45 at `ode_reltol = 1e-12` against ADVAN13 TOL=12. ~15x / ~12x headroom. The walk on
    // the flip-flop subjects (#3258): 4.3e-10 (macOS arm64), equal to the twin there — NONMEM's
    // own error on those subjects, so it takes the twin's bound.
    assert!(worst[0] < 1e-10, "walk vs NONMEM {:.3e}", worst[0]);
    assert!(worst[1] < 5e-9, "walk (flip-flop) vs NONMEM {:.3e}", worst[1]);
    assert!(worst[2] < 5e-9, "twin vs NONMEM {:.3e}", worst[2]);
}

/// A non-IOV 2-cpt closed-form model with `WT` on `CL`, `V1`, `V2` and the kernel's time
/// scale (`MTT` / `MAT`), plus `F` and a lag: every record carries its own volumes and every
/// dose its own kernel, so a twin-state mapping that read either from one snapshot is off.
fn model_2cpt_tv(kernel: &str) -> CompiledModel {
    let (thetas, params, pk) = match kernel {
        "transit" => (
            "  theta TVA(3.0, 0.0, 30.0)\n  theta TVB(2.5, 0.05, 24.0)",
            "  NTR = TVA\n  MTT = TVB * (WT/70)^4",
            "pk two_cpt_transit(cl=CL, v1=V1, q=Q, v2=V2, n=NTR, mtt=MTT, f=FB, lagtime=LAG)",
        ),
        "ig" => (
            "  theta TVA(2.5, 0.05, 24.0)\n  theta TVB(0.5, 0.01, 5.0)",
            "  MAT = TVA * (WT/70)^4\n  CV2 = TVB",
            "pk two_cpt_ig(cl=CL, v1=V1, q=Q, v2=V2, mat=MAT, cv2=CV2, f=FB, lagtime=LAG)",
        ),
        other => panic!("unknown kernel {other}"),
    };
    parse_model_string(&format!(
        r#"
[parameters]
  theta TVCL(4.0, 0.1, 100.0)
  theta TVV1(30.0, 1.0, 500.0)
  theta TVQ(3.0, 0.1, 100.0)
  theta TVV2(60.0, 1.0, 1000.0)
{thetas}
  theta TVF(0.8, 0.01, 1.0)
  theta TVLAG(0.7, 0.0, 5.0)
  omega ETA_V ~ 0.09
  sigma PROP_ERR ~ 0.1 (sd)
[individual_parameters]
  CL  = TVCL * (WT/70)^0.75
  V1  = TVV1 * (WT/70)^3 * exp(ETA_V)
  Q   = TVQ
  V2  = TVV2 * (WT/70)^3
{params}
  FB  = TVF
  LAG = TVLAG
[structural_model]
  {pk}
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  ode_reltol = 1e-12
  ode_abstol = 1e-14
"#
    ))
    .expect("the 2-cpt TV fixture model parses")
}

/// #3179: the ODE twin's states of a subject whose parameters change along its timeline,
/// mapped into the closed form's `[depot, central, peripheral]` layout, equal the absorption
/// walk's own states — an independent engine (the windowed tilting terms, `undelivered`) on a
/// subject both serve — per observation (`twin_walk_obs_states`) and on the `[derived]` grid
/// (`twin_states_on_grid`, readouts at the observation times). `WT` moves `V1`, `V2` and the
/// kernel's time scale at every record, and doses 2–4 are given while earlier ones still
/// absorb, so reading the volumes or a dose's kernel from any one snapshot is off by > 1 %
/// (the straddle is asserted). Realised worst relative gap 1.1e-9 (transit) / 2.4e-12 (IG) on
/// macOS arm64, the twin's `ode_reltol = 1e-12` integration; bound 2e-8.
#[test]
fn twin_states_along_a_changing_timeline_match_the_walk() {
    use crate::pk::readouts::Readout;
    use crate::pk::{
        compute_event_pk_params_into, twin_states_on_grid, twin_walk_obs_states, EventPkParams,
    };
    let subject = subject_from(&DOSES_2, &OBS_2);
    let eta = [0.1];
    for kernel in ["transit", "ig"] {
        let model = model_2cpt_tv(kernel);
        let theta = model.default_params.theta.clone();
        let mut ev = EventPkParams::default();
        compute_event_pk_params_into(&model, &subject, &theta, &eta, &mut ev);
        let mut want = Vec::new();
        absorption_walk_predictions(
            model.pk_model,
            &subject,
            &ev.dose,
            &ev.obs,
            &ev.pk_only,
            Some(&mut want),
        )
        .expect("the fixture sits inside the tilting domain");
        let (_, per_obs) = twin_walk_obs_states(&model, twin(&model), &subject, &theta, &eta);
        let readouts: Vec<_> = subject.obs_times.iter().map(|&t| Readout::after(t)).collect();
        let grid = twin_states_on_grid(&model, twin(&model), &subject, &theta, &eta, &readouts);
        let mut worst = 0.0_f64;
        for (name, got) in [("per-obs", &per_obs), ("grid", &grid)] {
            assert_eq!(got.len(), want.len(), "{kernel} {name}");
            for (j, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.len(), 3, "{kernel} {name}: the closed form's layout");
                for i in 0..3 {
                    assert!(g[i].is_finite() && w[i] > 0.0, "{kernel} {name} {j}/{i}: {g:?}");
                    let rel = (g[i] - w[i]).abs() / w[i];
                    assert!(rel.is_finite(), "non-finite gap {rel}");
                    worst = worst.max(rel);
                    assert!(
                        rel < 2e-8,
                        "{kernel} {name} obs {j} state {i}: twin {} vs walk {} (rel {rel:e})",
                        g[i],
                        w[i]
                    );
                }
            }
        }
        // The straddle: one snapshot's volumes, or dose 1's kernel for every dose, is off.
        let v0 = (ev.obs[0].v(), ev.obs[0].v2());
        let last = OBS_2.len() - 1;
        assert!((ev.obs[last].v() / v0.0 - 1.0).abs() > 0.01);
        assert!((ev.obs[last].v2() / v0.1 - 1.0).abs() > 0.01);
        let one_kernel = crate::ode::predictions::input_rate_undelivered(
            twin(&model).ode_spec.as_ref().unwrap(),
            &subject,
            |_| ev.dose[0].values.as_slice(),
            &readouts,
        );
        let off: Vec<f64> =
            one_kernel.iter().zip(&want).map(|(a, w)| (a - w[0]).abs() / w[0]).collect();
        assert!(off.iter().all(|e| e.is_finite()));
        assert!(off.iter().fold(0.0, |m: f64, &e| m.max(e)) > 0.01, "{kernel}: dose 1's kernel");
        eprintln!("#3179 {kernel}: twin vs walk worst {worst:e}");
    }
}

/// #3179 review: an infusion that delivers nothing — `AMT = 0`, `F = 0` on a rate-defined
/// infusion (window `F·duration = 0`), or a duration-defined one whose window resolved to `0`
/// — leaves nothing in the kernel, as the twin's forcing delivers nothing for it
/// (`rate_infused_from`), rather than the `0/0 = NaN` of its window average. Each is
/// added to a bolus subject and must leave that subject's depot unchanged.
#[test]
fn an_infusion_that_delivers_nothing_leaves_no_depot() {
    let model = model_2cpt_tv("transit");
    let ode = twin(&model).ode_spec.as_ref().unwrap();
    let theta = model.default_params.theta.clone();
    let pk = (twin(&model).pk_param_fn)(&theta, &[0.0], &wt(70.0), 0.0);
    let mut no_f = pk.values.clone();
    no_f[crate::types::PK_IDX_F] = 0.0;
    let times = [1.0, 2.0, 5.0].map(crate::pk::readouts::Readout::after);
    let bolus = DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
    let depot = |extra: DoseEvent, params: &[f64]| {
        let mut s = subject_from(&[(0.0, 1, 70.0)], &[(5.0, 1, 70.0)]);
        s.dose_covariates.clear();
        s.obs_covariates.clear();
        s.doses = vec![bolus.clone(), extra];
        crate::ode::predictions::input_rate_undelivered(ode, &s, |_| params, &times)
    };
    let alone = {
        let mut s = subject_from(&[(0.0, 1, 70.0)], &[(5.0, 1, 70.0)]);
        s.dose_covariates.clear();
        s.obs_covariates.clear();
        crate::ode::predictions::input_rate_undelivered(ode, &s, |_| &pk.values, &times)
    };
    assert!(alone.iter().all(|&x| x.is_finite() && x > 0.0), "{alone:?}");
    let zero_amt = DoseEvent::new(0.5, 0.0, 1, 10.0, false, 0.0);
    let infusion = DoseEvent::new(0.5, 100.0, 1, 10.0, false, 0.0);
    let mut zero_window = infusion.clone();
    zero_window.infusion_def = crate::types::InfusionDef::DurationDefined;
    zero_window.duration = 0.0;
    assert!(zero_amt.is_infusion() && zero_window.is_infusion());
    // `F = 0` scales the bolus too, so its baseline is the empty depot.
    for (name, extra, params, want) in [
        ("AMT = 0", zero_amt, &pk.values, alone.clone()),
        ("zero window", zero_window, &pk.values, alone.clone()),
        ("F = 0", infusion, &no_f, vec![0.0; 3]),
    ] {
        assert_eq!(depot(extra, params), want, "{name}");
    }
}

/// #3179 review 2: a readout at a dose record, a dose's arrival or a reset reads the depot on
/// its own side — the `[derived]` grid's right end is the left limit (`Before`), an observation
/// the right (`After`). Against the same subject's depot one step away from each boundary:
///
/// * a bolus recorded at `t = 4` (no lag): `After` adds its full bioavailable mass, `Before`
///   does not;
/// * the same dose under a 0.7 h lag: its record at 4 changes nothing on either side, its
///   arrival at 4.7 adds the mass on the `After` side only;
/// * an EVID=3/4 reset at `t = 6`: `Before` keeps the depot, `After` empties it.
///
/// Reading every point `After` (the bug) gives the dose to the `Before` reads and empties the
/// depot before the reset.
#[test]
fn the_depot_at_a_boundary_is_read_on_the_readouts_side() {
    use crate::pk::readouts::Readout;
    let model = model_2cpt_tv("transit");
    let ode = twin(&model).ode_spec.as_ref().unwrap();
    let theta = model.default_params.theta.clone();
    let pk = (twin(&model).pk_param_fn)(&theta, &[0.0], &wt(70.0), 0.0);
    let f = pk.values[crate::types::PK_IDX_F];
    let mass = f * 100.0;
    let depot = |lag: f64, resets: &[f64], at: Readout| {
        let mut params = pk.values.clone();
        params[crate::types::PK_IDX_LAGTIME] = lag;
        let mut s = subject_from(&[(0.0, 1, 70.0), (4.0, 1, 70.0)], &[(9.0, 1, 70.0)]);
        s.dose_covariates.clear();
        s.obs_covariates.clear();
        s.reset_times = resets.to_vec();
        crate::ode::predictions::input_rate_undelivered(ode, &s, |_| &params, &[at])[0]
    };
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1.0);
    // The dose record at 4, unlagged: the arrival is the record.
    let (before, after) =
        (depot(0.0, &[], Readout::before(4.0)), depot(0.0, &[], Readout::after(4.0)));
    assert!(before.is_finite() && before > 1.0, "dose 1 is still absorbing: {before}");
    assert!(close(after - before, mass), "after {after} - before {before} vs {mass}");
    // Lagged: nothing at the record, the mass at the arrival.
    let (rb, ra) = (depot(0.7, &[], Readout::before(4.0)), depot(0.7, &[], Readout::after(4.0)));
    assert!(close(rb, ra), "a lagged dose's record moves nothing: {rb} vs {ra}");
    let (ab, aa) = (depot(0.7, &[], Readout::before(4.7)), depot(0.7, &[], Readout::after(4.7)));
    assert!(close(aa - ab, mass), "arrival: after {aa} - before {ab} vs {mass}");
    // The reset at 6.
    let kept = depot(0.0, &[6.0], Readout::before(6.0));
    assert!(close(kept, depot(0.0, &[], Readout::after(6.0))) && kept > 1.0, "{kept}");
    assert_eq!(depot(0.0, &[6.0], Readout::after(6.0)), 0.0);
}

/// #3179 review 3: an `SS=1` record at the `[derived]` grid's right end. The grid reads its
/// right end as the left limit, so up to and including that point the subject must read
/// exactly as it does without the record — central, peripheral and depot — while the `After`
/// read there is past the equilibration (asserted different, so the pair straddles it). The
/// subject has one parameter set, so its per-observation states take the dense pass; the
/// grid must not, since that pass samples every time after the events there.
#[test]
fn an_ss_record_at_the_grids_right_end_is_read_before_it() {
    use crate::pk::readouts::Readout;
    use crate::pk::twin_states_on_grid;
    let model = model_2cpt_tv("transit");
    let mut theta = model.default_params.theta.clone();
    theta[7] = 0.0; // TVLAG: an SS record, not its lagged arrival, is the boundary here.
    let eta = [0.0];
    let one = |doses: &[DoseEvent]| {
        let mut s = subject_from(&[(0.0, 1, 70.0)], &[(9.0, 1, 70.0)]);
        s.dose_covariates.clear();
        s.obs_covariates.clear();
        s.doses = doses.to_vec();
        s
    };
    let bolus = DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0);
    let ss = DoseEvent::new(8.0, 100.0, 1, 0.0, true, 12.0);
    let (plain, with_ss) = (one(&[bolus.clone()]), one(&[bolus, ss]));
    assert!(crate::pk::ode_single_pass(twin(&model), &with_ss));
    let mut readouts: Vec<Readout> = (0..80).map(|k| Readout::after(k as f64 * 0.1)).collect();
    readouts.push(Readout::before(8.0));
    let grid = |s: &Subject, rs: &[Readout]| {
        twin_states_on_grid(&model, twin(&model), s, &theta, &eta, rs)
    };
    let (want, got) = (grid(&plain, &readouts), grid(&with_ss, &readouts));
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        for i in 0..3 {
            assert!(g[i].is_finite() && w[i].is_finite(), "{k}/{i}: {g:?} vs {w:?}");
            assert!(
                (g[i] - w[i]).abs() <= 1e-12 * w[i].abs(),
                "readout {k} state {i}: with the SS record {} vs without {}",
                g[i],
                w[i]
            );
        }
    }
    let past = &grid(&with_ss, &[Readout::after(8.0)])[0];
    let left = &got[readouts.len() - 1];
    for i in 0..3 {
        assert!((past[i] / left[i] - 1.0).abs() > 0.05, "state {i}: {past:?} vs {left:?}");
    }
}
