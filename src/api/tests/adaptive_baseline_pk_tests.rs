//! #947 C3 (S6, epic #391): the baseline `pk` — the t = 0 PK snapshot the reactive
//! driver and its frozen replay are both handed — re-derived independently, per
//! `(draw, sim, rep, subject)`, and bit-asserted against what they received.
//!
//! Test-only, by decision (#947, Q1 + Q8): no runtime check. `verify_adaptive_snapshots`
//! leaves this snapshot out of scope, and the replay cannot see a wrong one, since it
//! consumes the same binding as the driver.
//!
//! The re-derivation goes through the leaves only: `pk_param_fn` at a literal
//! `TIME = 0.0`, θ from the draw the run reports, η drawn from the substream helper
//! times `sqrt(ω)` (one η, so the Cholesky factor is the square root) or taken from the
//! supplied table, the covariate from the fixture's literal, and on a `[mixture]` model
//! the class's `MIXNUM` set with `MixtureClassGuard` from the `mixnum` the trajectory
//! logs, never through `SimClasses::enter`. `pk_param_fn` is pure, so a correct build
//! agrees to the bit.
//!
//! The adaptive exception (AGENTS.md, #391) applies: there is no NONMEM spelling of an
//! adaptive run's internal snapshot.

use super::adaptive_sim_tests::{fixed_bolus, population, subj};
use super::*;
use crate::parser::model_parser::{parse_model_string, MixtureClassGuard};
use crate::sim::adaptive::{replicate_key, subject_eta_standard_normals, BASELINE_PK_SEEN};
use crate::types::MAX_PK_PARAMS;
use std::collections::HashMap;

const DECISIONS: [f64; 3] = [0.0, 24.0, 48.0];
const OBS: [f64; 4] = [6.0, 24.0, 30.0, 54.0];
const SEED: u64 = 947;
const OMEGA_CL: f64 = 0.09;

/// A 1-cpt IV ODE with η on CL; `extra` is spliced after the parameters (a `[mixture]`
/// block), `cl` is the CL expression.
fn model(thetas: &str, extra: &str, cl: &str) -> CompiledModel {
    parse_model_string(&format!(
        r#"
[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 1.0, 500.0)
{thetas}
  omega ETA_CL ~ {OMEGA_CL}
  sigma PROP ~ 0.04
{extra}
[individual_parameters]
  CL = {cl}
  V  = TVV
[structural_model]
  ode(states=[central])
[odes]
  d/dt(central) = -(CL / V) * central
[scaling]
  y = central
[error_model]
  DV ~ proportional(PROP)
"#
    ))
    .expect("parse")
}

fn opts() -> AdaptiveSimulateOptions {
    AdaptiveSimulateOptions {
        seed: Some(SEED),
        decision_times: DECISIONS.to_vec(),
        ..Default::default()
    }
}

/// One captured baseline: `(draw, sim, rep)`, subject id, `pk.values`.
type Seen = ((usize, usize, usize), String, [f64; MAX_PK_PARAMS]);

/// Run `f` with an empty capture and return what the driver and replay were handed.
fn seen(f: impl FnOnce() -> AdaptiveSimulationResult) -> (AdaptiveSimulationResult, Vec<Seen>) {
    BASELINE_PK_SEEN.with(|s| s.borrow_mut().clear());
    let r = f();
    (r, BASELINE_PK_SEEN.with(|s| std::mem::take(&mut *s.borrow_mut())))
}

/// The drawn η of `id` in cell `(sim, draw)` under variance `omega`: the PR4 substream,
/// keyed by id and never by the assay rep.
fn drawn_eta(id: &str, sim: usize, draw: usize, omega: f64) -> f64 {
    omega.sqrt() * subject_eta_standard_normals(SEED, id, replicate_key(sim, draw, 1), 1)[0]
}

/// The baseline `pk` from the leaves: `pk_param_fn` at `TIME = 0.0`, with `MIXNUM` held
/// at `mixnum` when given.
fn rederive(
    model: &CompiledModel, theta: &[f64], eta: f64, covs: &HashMap<String, f64>,
    mixnum: Option<usize>,
) -> [f64; MAX_PK_PARAMS] {
    let _class = mixnum.map(MixtureClassGuard::enter);
    let mut e = vec![eta];
    e.resize(model.n_eta + model.n_kappa, 0.0);
    (model.pk_param_fn)(theta, &e, covs, 0.0).values
}

fn bits(v: &[f64; MAX_PK_PARAMS]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Assert every capture equals `want` for its cell, to the bit, and that the capture is
/// the full grid of `n_cells` cells (a run that captured nothing would pass vacuously).
fn assert_all_match(seen: &[Seen], n_cells: usize, want: impl Fn(&Seen) -> [f64; MAX_PK_PARAMS]) {
    assert_eq!(seen.len(), n_cells, "one baseline per (draw, sim, rep, subject)");
    for s in seen {
        assert!(s.2.iter().all(|v| v.is_finite()), "non-finite baseline pk {s:?}");
        assert_eq!(bits(&s.2), bits(&want(s)), "baseline pk of {:?} subject {}", s.0, s.1);
    }
}

/// Under parameter uncertainty each draw's baseline `pk` is built from that draw's θ, its
/// η and the static covariates (here none) at `TIME = 0`. Draw 1 sits at θ̂, draw 2 does
/// not: the straddle for a baseline built from draw 1's θ in every draw (audit 1 row 6),
/// which leaves draw 1 unchanged and moves draw 2.
///
/// Mutation (f): `pk` built from `draw_params[0].theta` in every draw (the draw loop in
/// `run_adaptive_population`) reddens draw 2's cells.
#[test]
fn each_draws_baseline_pk_rederives_from_that_draws_theta() {
    let model = model("", "", "TVCL * exp(ETA_CL)");
    let p0 = model.default_params.clone();
    let mut p1 = p0.clone();
    p1.theta[0] = 7.0;
    let draws = [p0.clone(), p1];
    let pop = population(["1", "2"].iter().map(|id| subj(id, OBS.to_vec(), vec![])).collect());
    let (r, seen) = seen(|| {
        simulate_adaptive_with_inputs(
            &model,
            &pop,
            &AdaptiveInputs::new(&p0).with_injected_draws(&draws),
            2,
            fixed_bolus,
            // Two assay reps: the baseline is the same in each (η is keyed by id, never
            // by rep), and the capture must hold both.
            &AdaptiveSimulateOptions { n_reps: 2, ..opts() },
        )
        .expect("runs")
    });
    // The draws the run reports are the draws the re-derivation reads θ from.
    assert_eq!(r.parameters.len(), 2);
    let theta = |d: usize| &r.parameters[d - 1].parameters.theta;
    // The straddle: draw 1 is θ̂ to the bit, draw 2 is not.
    assert_eq!(theta(1).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), {
        p0.theta.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    });
    assert_ne!(theta(2)[0], p0.theta[0], "draw 2 is off the point estimate");
    let none = HashMap::new();
    let want = |s: &Seen| {
        let ((d, sim, _), id) = (s.0, &s.1);
        rederive(&model, theta(d), drawn_eta(id, sim, d, OMEGA_CL), &none, None)
    };
    // 2 draws × 2 sims × 2 reps × 2 subjects.
    assert_all_match(&seen, 2 * 2 * 2 * 2, want);
    let reps: std::collections::BTreeSet<usize> = seen.iter().map(|s| s.0 .2).collect();
    assert_eq!(reps.len(), 2, "both reps captured");
    // And the defect is visible on draw 2: the same cell under draw 1's θ differs.
    let c2 = seen.iter().find(|s| s.0 .0 == 2).expect("a draw-2 cell");
    let under_draw1 =
        rederive(&model, theta(1), drawn_eta(&c2.1, c2.0 .1, 2, OMEGA_CL), &none, None);
    assert_ne!(bits(&c2.2), bits(&under_draw1), "draw 1's θ would move draw 2's baseline");
}

/// On a `[mixture]` model whose CL reads a class-dependent θ (`TVCL` in class 1, `TVCL2`
/// in class 2), the re-derivation applies the class itself — `MIXNUM` from the logged
/// `mixnum`, η from that class's Ω — and agrees for every subject in both classes: no
/// false positive (audit 1 row 7). At this tree `class_params` swaps Ω and Σ, never θ;
/// the class reaches θ through `MIXNUM` in the expression, which `pk_param_fn` reads
/// from the thread-local `MixtureClassGuard` sets.
///
/// Mutation: the re-derivation passes `None` for `mixnum` (skips the class) — every
/// class-2 subject reddens, which the both-classes assertion proves is reached.
#[test]
fn a_mixture_subjects_baseline_pk_rederives_under_its_logged_class() {
    let model = model(
        "  theta TVCL2(20.0, 0.1, 50.0)\n  theta MIXL(0.0, -5.0, 5.0)",
        // Class 2 carries its own Ω, so a class-1 η factor in class 2 is visible.
        "[mixture]\n  nsub = 2\n  logit(1) = MIXL\n  omega(2) ETA_CL ~ 0.25",
        "if (MIXNUM == 1) TVCL * exp(ETA_CL) else TVCL2 * exp(ETA_CL)",
    );
    let p = model.default_params.clone();
    let mix = p.mixture.as_ref().expect("per-class Ω");
    let pop = population((1..=10).map(|i| subj(&i.to_string(), OBS.to_vec(), vec![])).collect());
    let (r, seen) = seen(|| {
        simulate_adaptive_with_inputs(
            &model,
            &pop,
            &AdaptiveInputs::new(&p),
            1,
            fixed_bolus,
            &opts(),
        )
        .expect("runs")
    });
    let class_of = |id: &str, sim: usize| -> usize {
        r.trajectories
            .iter()
            .find(|t| t.id == id && t.sim == sim && t.draw == 1)
            .and_then(|t| t.mixnum)
            .expect("a logged class")
    };
    let classes: std::collections::BTreeSet<usize> =
        seen.iter().map(|s| class_of(&s.1, s.0 .1)).collect();
    assert_eq!(classes, [1, 2].into(), "both classes reach the comparison");
    let none = HashMap::new();
    let want = |s: &Seen| {
        let ((d, sim, _), id) = (s.0, &s.1);
        let k = class_of(id, sim);
        let omega = mix.omega[k - 1].matrix[(0, 0)];
        rederive(&model, &p.theta, drawn_eta(id, sim, d, omega), &none, Some(k))
    };
    assert_all_match(&seen, 10, want);
}

/// The baseline reads the subject's static covariate (WT = 70), not a later record's
/// (WT = 90 from t = 24): the re-derivation takes 70 from the fixture. Record 0 equals the
/// static value here, so this separates "static" from "a later record" only.
///
/// Mutation: the driver builds `pk` at `subject.obs_cov(last)` instead of
/// `subject.covariates` — reddens.
#[test]
fn the_baseline_pk_reads_the_static_covariate() {
    let model = model("", "", "TVCL * (WT / 70.0) * exp(ETA_CL)");
    let p = model.default_params.clone();
    let wt = |v: f64| HashMap::from([("WT".to_string(), v)]);
    let mut s = subj("1", OBS.to_vec(), vec![]);
    s.covariates = wt(70.0);
    s.obs_covariates = vec![wt(70.0), wt(90.0), wt(90.0), wt(90.0)];
    let mut pop = population(vec![s]);
    pop.covariate_names = vec!["WT".into()];
    let (_, seen) = seen(|| {
        simulate_adaptive_with_inputs(
            &model,
            &pop,
            &AdaptiveInputs::new(&p),
            1,
            fixed_bolus,
            &opts(),
        )
        .expect("runs")
    });
    let want = |s: &Seen| {
        let ((d, sim, _), id) = (s.0, &s.1);
        rederive(&model, &p.theta, drawn_eta(id, sim, d, OMEGA_CL), &wt(70.0), None)
    };
    assert_all_match(&seen, 1, want);
    // The later record really differs, so reading it would move the baseline.
    let c = &seen[0];
    let later = rederive(&model, &p.theta, drawn_eta(&c.1, 1, 1, OMEGA_CL), &wt(90.0), None);
    assert_ne!(bits(&c.2), bits(&later), "WT = 90 would move the baseline");
}

/// A supplied-η subject (#1594) gets a baseline at its supplied η, not a drawn one.
/// Supplied η is refused under uncertainty, so this runs without it.
///
/// Mutation: the re-derivation uses `drawn_eta` for the supplied subject — reddens; the
/// drawn and supplied η are asserted apart so that mutation is visible.
#[test]
fn a_supplied_eta_subjects_baseline_pk_uses_the_supplied_eta() {
    let model = model("", "", "TVCL * exp(ETA_CL)");
    let p = model.default_params.clone();
    let ids = ["1", "2"];
    let pop = population(ids.iter().map(|id| subj(id, OBS.to_vec(), vec![])).collect());
    let supplied = [0.3, -0.2];
    let etas = crate::SuppliedEtas::from_table(
        ids.iter().map(|s| s.to_string()).collect(),
        model.eta_names.clone(),
        supplied.iter().map(|&e| vec![e]).collect(),
    )
    .expect("η table");
    let (_, seen) = seen(|| {
        simulate_adaptive_with_inputs(
            &model,
            &pop,
            &AdaptiveInputs::new(&p).with_etas(&etas),
            1,
            fixed_bolus,
            &opts(),
        )
        .expect("runs")
    });
    let none = HashMap::new();
    let eta_of = |id: &str| supplied[ids.iter().position(|&i| i == id).expect("known id")];
    for (i, id) in ids.iter().enumerate() {
        assert_ne!(supplied[i], drawn_eta(id, 1, 1, OMEGA_CL), "supplied ≠ drawn for {id}");
    }
    assert_all_match(&seen, 2, |s| rederive(&model, &p.theta, eta_of(&s.1), &none, None));
}
