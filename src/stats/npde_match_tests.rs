//! Propensity-score-matched NPDE/NPD reference (#3388).
//!
//! The fixture is the adaptive-dosing case the matching exists for: each subject's dose
//! is set from its own clearance (exposure-targeted TDM), so the design carries η. On
//! this linear, proportional-error model the per-subject score is invariant to the dose
//! (data and reference scale with it alike), so the *pooled* moments of the unmatched
//! NPD/NPDE stay near N(0, 1); the spurious misspecification is the trend against the
//! design: high-dose (high-CL) subjects score low, low-dose ones high, as NPDE-vs-dose
//! plots show. Matching pairs each design with a drawn η close to the subject's posthoc
//! η, and the trend goes.
//!
//! Measured over seeds 1–6 (n = 60, K = 200), the correlation of NPD with log dose:
//! unmatched −0.874 … −0.906; `optimal` −0.375 … +0.260; `nearest` −0.358 … −0.080;
//! `rank`, which pairs on the Mahalanobis norm and so cannot see the sign of a 1-D η,
//! −0.514 … −0.738. Pooled NPDE under `optimal`: mean −0.330 … +0.586, variance
//! 0.811 … 1.130 (unmatched: mean −0.083 … +0.127, variance 0.907 … 1.283). The matched
//! mean moves with how far the 60 fitted η sit from the N(0, Ω) order statistics the
//! pool reproduces, a finite-sample property of matching.

use super::*;
use crate::types::{DoseEvent, Subject};
use rand::SeedableRng;

const MODEL: &str = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  omega ETA_CL ~ 0.25
  sigma PROP ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)
";

const TIMES: [f64; 4] = [2.0, 6.0, 12.0, 24.0];

fn model() -> CompiledModel {
    crate::parser::model_parser::parse_model_string(MODEL).expect("fixture parses")
}

/// `n` subjects simulated from the true model (θ, Ω, σ as declared). With `adaptive`,
/// each dose is set from the subject's own clearance, `100 · CL_i / TVCL` (exposure-
/// targeted TDM), so the design carries η; otherwise every subject gets 100.
fn population(n: usize, adaptive: bool, seed: u64) -> Population {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();
    let subjects = (0..n)
        .map(|i| {
            let cl = f64::exp(0.5 * normal.sample(&mut rng));
            let dose = if adaptive { 100.0 * cl } else { 100.0 };
            let observations = TIMES
                .iter()
                .map(|t| {
                    let c = dose / 10.0 * (-cl * t / 10.0).exp();
                    c * (1.0 + 0.1 * normal.sample(&mut rng))
                })
                .collect();
            Subject {
                id: format!("{}", i + 1),
                doses: vec![DoseEvent::new(0.0, dose, 1, 0.0, false, 0.0)],
                obs_times: TIMES.to_vec(),
                observations,
                obs_cmts: vec![1; TIMES.len()],
                cens: vec![0; TIMES.len()],
                ..Default::default()
            }
        })
        .collect();
    Population {
        subjects,
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

fn run(pop: &Population, method: Option<MatchMethod>, nsim: usize, seed: u64) -> Vec<SubjectNpde> {
    let m = model();
    compute_npde_npd(&m, pop, &m.default_params, nsim, Some(seed), None, method).expect("npde")
}

/// Pooled (mean, variance, correlation with log dose) of one score column.
fn summary(pop: &Population, out: &[SubjectNpde], col: fn(&SubjectNpde) -> &[f64]) -> [f64; 3] {
    let mut xs = Vec::new();
    let mut ds = Vec::new();
    for (s, o) in pop.subjects.iter().zip(out) {
        for &v in col(o) {
            assert!(v.is_finite(), "score {v} on subject {}", s.id);
            xs.push(v);
            ds.push(s.doses[0].amt.ln());
        }
    }
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let md = ds.iter().sum::<f64>() / n;
    let vx = xs.iter().map(|x| (x - mx).powi(2)).sum::<f64>() / (n - 1.0);
    let vd = ds.iter().map(|d| (d - md).powi(2)).sum::<f64>() / (n - 1.0);
    let cxd = xs.iter().zip(&ds).map(|(x, d)| (x - mx) * (d - md)).sum::<f64>() / (n - 1.0);
    let corr = if vd > 0.0 { cxd / (vx * vd).sqrt() } else { 0.0 };
    [mx, vx, corr]
}

/// FNV-1a over every score, in subject and column order, each rounded to 1e-9 first: a
/// changed RNG stream moves every score by far more, while the platform's `exp` (which
/// differs in the last bit between macOS and Linux, #1688) does not.
fn digest(out: &[SubjectNpde]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for o in out {
        for v in o.npd.iter().chain(&o.npde).chain(&o.epred).chain(&o.pwres) {
            for b in ((v * 1e9).round() as i64).to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h
}

/// The unmatched reference is the one before #3388, bit for bit: the digest was printed
/// by this fixture on the parent commit (4f99d4633). The matched path draws its pool
/// from separate streams, so it must leave the subjects' `[i]` streams untouched.
#[test]
fn unmatched_reference_is_bit_identical_to_before_matching() {
    let pop = population(5, true, 11);
    assert_eq!(digest(&run(&pop, None, 30, 3)), BASE_DIGEST);
}

const BASE_DIGEST: u64 = 0x8cb9_f659_cf04_afa7;

/// The issue's adaptive-dosing check, both sides on one seed. Unmatched, the NPD trend
/// against log dose is strong (realised −0.874 … −0.906 over six seeds; bound −0.8);
/// matched by `optimal` or `nearest` it is gone (|r| ≤ 0.375 realised; bound 0.5), and
/// the pooled NPDE stays near N(0, 1) (bands from the six-seed spread in the module
/// docs, with headroom). Matching stuck off fails the matched arm, stuck on the
/// unmatched one.
#[test]
fn matching_removes_the_adaptive_dosing_trend() {
    let pop = population(60, true, 4);
    let [mean, var, corr] = summary(&pop, &run(&pop, None, 200, 4), |o| &o.npd);
    assert!(corr < -0.8, "unmatched NPD must trend against dose, r = {corr:.3}");
    assert!(mean.abs() < 0.3 && (0.7..1.4).contains(&var), "unmatched NPD {mean:.3} {var:.3}");
    for method in [MatchMethod::Optimal, MatchMethod::Nearest] {
        let out = run(&pop, Some(method), 200, 4);
        let [_, _, corr] = summary(&pop, &out, |o| &o.npd);
        assert!(corr.abs() < 0.5, "{method:?}: matched NPD still trends, r = {corr:.3}");
        let [mean, var, _] = summary(&pop, &out, |o| &o.npde);
        assert!(
            mean.abs() < 0.7 && (0.7..1.4).contains(&var),
            "{method:?}: matched NPDE mean {mean:.3}, var {var:.3}"
        );
    }
}

/// Each method reaches the assignment: the three give three different references on
/// this fixture, so a method swapped for another anywhere on the path changes one
/// pair's equality. And the per-replicate draw is `draw_matched_etas` on the
/// replicate's own stream, as documented.
#[test]
fn each_match_method_reaches_the_assignment() {
    let pop = population(20, true, 2);
    let m = model();
    let base = effective_seed(Some(9));
    let methods = [MatchMethod::Optimal, MatchMethod::Nearest, MatchMethod::Rank];
    let digests: Vec<u64> = methods.iter().map(|&mm| digest(&run(&pop, Some(mm), 30, 9))).collect();
    assert_ne!(digests[0], digests[1], "optimal vs nearest");
    assert_ne!(digests[0], digests[2], "optimal vs rank");
    assert_ne!(digests[1], digests[2], "nearest vs rank");
    let fitted = crate::api::propensity_fitted_etas(&m, &pop, &m.default_params, "x").unwrap();
    let crate::api::SimClasses::Single { eta_factor: factor, .. } =
        crate::api::SimClasses::new(&m, &m.default_params, base).unwrap()
    else {
        unreachable!("no [mixture]")
    };
    for mm in methods {
        let etas = matched_etas(&m, &pop, &m.default_params, 3, base, mm).expect("matched");
        assert_eq!(etas.len(), 3);
        for (k, got) in etas.iter().enumerate() {
            let want = crate::propensity_match::draw_matched_etas(
                &mut crate::propensity_match::pool_rng(base, k),
                &factor,
                &fitted,
                &m.default_params.omega.inv,
                mm,
                |eta, rng| {
                    crate::stats::eta_density::redraw_latents(
                        &m.eta_densities,
                        &m.default_params.omega.matrix,
                        &m.default_params.theta,
                        eta,
                        rng,
                    )
                },
            );
            assert_eq!(got, &want, "{mm:?} replicate {k}");
        }
    }
}

/// One public seed, one assignment: the matched `simulate_with_options` and the matched
/// NPDE reference at the same seed pair every subject with the same η in every replicate
/// (codex review of #3388: before, the simulation drew its pools from its serial RNG, so
/// they agreed only when the simulation was handed the NPDE's internal pool seed, and only
/// in replicate 0). Both go through `propensity_fitted_etas`, `pool_rng` and
/// `draw_matched_etas`; drawing either side's pool from another stream fails this.
#[test]
fn matched_reference_draws_the_matched_simulation_eta() {
    let pop = population(12, true, 5);
    let m = model();
    let (seed, nsim) = (21, 4);
    let etas = matched_etas(
        &m,
        &pop,
        &m.default_params,
        nsim,
        effective_seed(Some(seed)),
        MatchMethod::Optimal,
    )
    .unwrap();
    let opts = crate::api::SimulateOptions {
        seed: Some(seed),
        match_method: Some(MatchMethod::Optimal),
        ..Default::default()
    };
    let sim = crate::api::simulate_with_options_diag(&m, &pop, &m.default_params, nsim, &opts)
        .expect("simulate");
    assert_eq!(sim.parameters.rows.len(), nsim * pop.subjects.len());
    for row in &sim.parameters.rows {
        let i = pop.subjects.iter().position(|s| s.id == row.id).expect("subject");
        assert_eq!(
            row.eta,
            etas[row.sim - 1][i].as_slice().to_vec(),
            "sim {} subject {}",
            row.sim,
            row.id
        );
    }
    // The replicates differ, or a stream keyed without the replicate would pass too.
    assert_ne!(etas[0], etas[1]);
}

/// Seed, `nsim` and method each determine the matched reference: a rerun is bit-equal,
/// and changing any one of them changes it.
#[test]
fn matched_reference_is_reproducible() {
    let pop = population(10, true, 3);
    let d = |mm, nsim, seed| digest(&run(&pop, Some(mm), nsim, seed));
    let reference = d(MatchMethod::Nearest, 25, 5);
    assert_eq!(reference, d(MatchMethod::Nearest, 25, 5));
    assert_ne!(reference, d(MatchMethod::Nearest, 25, 6), "seed");
    assert_ne!(reference, d(MatchMethod::Nearest, 26, 5), "nsim");
    assert_ne!(reference, d(MatchMethod::Optimal, 25, 5), "method");
    assert_ne!(reference, digest(&run(&pop, None, 25, 5)), "matching off");
}

/// A subject with no observation has no posthoc η to match on: refused with
/// `E_PROPENSITY_INPUT`, as `simulate_with_options` refuses it; unmatched, it is scored.
#[test]
fn matching_refuses_a_subject_without_observations() {
    let mut pop = population(3, true, 1);
    let s = &mut pop.subjects[1];
    (s.obs_times, s.observations, s.obs_cmts, s.cens) = (vec![], vec![], vec![], vec![]);
    let m = model();
    let err =
        compute_npde_npd(&m, &pop, &m.default_params, 10, None, None, Some(MatchMethod::Rank))
            .expect_err("refused");
    assert_eq!(err.code(), Some("E_PROPENSITY_INPUT"), "{err}");
    assert!(err.to_string().contains("subject '2' has none"), "{err}");
    assert!(compute_npde_npd(&m, &pop, &m.default_params, 10, None, None, None).is_ok());
}
