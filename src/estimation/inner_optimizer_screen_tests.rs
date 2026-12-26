//! The #2013 Sobol screen in the cold multi-start: its helpers, the flip-flop subject it
//! exists for, the unimodal subjects it must leave bit-identical, and its reproducibility
//! across threads and data order. Then the #2095 flip-flop twin seed on the same fixture.
//!
//! Every screen test runs with the twin seed off, so what moves the EBE there is the
//! screen alone: on these subjects the seed reaches the deeper mode first.

use super::*;
use crate::estimation::outer_optimizer::OuterScales;
use crate::parser::model_parser::parse_full_model;
use crate::types::{DoseEvent, FitOptions, Population, Subject};

const TIMES: [f64; 15] =
    [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 36.0, 48.0, 72.0, 96.0];

/// One-compartment oral concentration after a 100-unit dose, noise-free.
fn conc(cl: f64, v: f64, ka: f64, t: f64) -> f64 {
    let k = cl / v;
    100.0 * ka / (v * (ka - k)) * ((-k * t).exp() - (-ka * t).exp())
}

fn subject(id: &str, cl: f64, v: f64, ka: f64) -> Subject {
    let n = TIMES.len();
    Subject {
        id: id.into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times: TIMES.to_vec(),
        observations: TIMES.iter().map(|&t| conc(cl, v, ka, t)).collect(),
        obs_cmts: vec![1; n],
        cens: vec![0; n],
        occasions: vec![1; n],
        ..Subject::default()
    }
}

/// A flip-flop configuration: the subject's `V` and the model's diagonal Ω.
struct Config {
    name: &'static str,
    v: f64,
    omega: [f64; 3],
    /// Individual objective of the mode a cold BFGS from η = 0 and every axis seed reach.
    trapped: f64,
    /// Individual objective of the deeper, off-axis mode.
    deeper: f64,
}

/// Both configurations of the #2013 report. The objectives are the values the solve
/// returns today; the screen has to carry the subject from the first to the second.
const CONFIGS: [Config; 2] = [
    Config {
        name: "V=10, Ω=[0.04, 0.1, 1]",
        v: 10.0,
        omega: [0.04, 0.1, 1.0],
        trapped: -42.336612,
        deeper: -50.155953,
    },
    Config {
        name: "V=5, Ω=[0.04, 0.04, 2]",
        v: 5.0,
        omega: [0.04, 0.04, 2.0],
        trapped: -21.073865,
        deeper: -44.016869,
    },
];

/// The flip-flop subject: `ka = 0.02` absorbs slower than `k = CL/V` eliminates, so the
/// data fit `(ka, k)` and its swap almost equally well.
fn flip_flop_subject(id: &str, cfg: &Config) -> Subject {
    subject(id, 1.0, cfg.v, 0.02)
}

/// Two ordinary subjects whose individual objective has a single mode.
fn controls() -> [Subject; 2] {
    [subject("ctl-a", 1.0, 10.0, 1.0), subject("ctl-b", 1.2, 9.0, 0.8)]
}

fn model(omega: [f64; 3]) -> (CompiledModel, FitOptions) {
    model_with(
        omega,
        "CL = TVCL * exp(ETA_CL)\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)",
        "one_cpt_oral(cl=CL, v=V, ka=KA)",
    )
}

/// The flip-flop model with its `[individual_parameters]` body and `pk` line replaced.
fn model_with(omega: [f64; 3], indiv: &str, pk: &str) -> (CompiledModel, FitOptions) {
    let parsed = parse_full_model(&format!(
        "[parameters]
  theta TVCL(1.0, 0.01, 100)
  theta TVV(10.0, 0.1, 1000)
  theta TVKA(1.0, 0.001, 100)
  omega ETA_CL ~ {}
  omega ETA_V  ~ {}
  omega ETA_KA ~ {}
  sigma PROP_ERR ~ 0.05 (sd)
[individual_parameters]
  {}
[structural_model]
  pk {}
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  method = focei
",
        omega[0], omega[1], omega[2], indiv, pk
    ))
    .expect("flip-flop model parses");
    (parsed.model, parsed.fit_options)
}

/// A solve as the fit's stage runs it, with the screen set to `screen` and no twin seed.
fn solve(
    model: &CompiledModel, opts: &FitOptions, subj: &Subject, screen: usize, restarts: usize,
    eta_init: Option<&[f64]>,
) -> EbeResult {
    solve_with(model, opts, subj, screen, false, restarts, eta_init)
}

/// [`solve`] with the #2095 twin seed set to `twin`.
fn solve_with(
    model: &CompiledModel, opts: &FitOptions, subj: &Subject, screen: usize, twin: bool,
    restarts: usize, eta_init: Option<&[f64]>,
) -> EbeResult {
    let stage = FitOptions { inner_screen: screen, inner_twin_seed: twin, ..opts.clone() };
    find_ebe_for_stage(
        model,
        subj,
        &model.default_params,
        stage.inner_maxiter,
        stage.inner_tol,
        eta_init,
        None,
        restarts,
        &stage,
    )
}

fn bits(v: &DVector<f64>) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn diag_omega(d: &[f64]) -> crate::types::OmegaMatrix {
    crate::types::OmegaMatrix::from_diagonal(d, d.iter().map(|_| "ETA".to_string()).collect())
}

#[test]
fn screen_seed_is_fnv1a_of_the_id_bytes() {
    // The published FNV-1a 64 test vectors: the offset basis for "", and "a".
    assert_eq!(screen_seed(""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(screen_seed("a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(screen_seed("foobar"), 0x8594_4171_f739_67e8);
    assert_ne!(screen_seed("12"), screen_seed("21"));
}

#[test]
fn omega_distance_is_the_prior_metric() {
    let omega = diag_omega(&[4.0, 1.0]);
    // Two prior SDs on the first axis is a distance of 1, not 2.
    assert!((omega_distance(&[2.0, 0.0], &[0.0, 0.0], &omega) - 1.0).abs() < 1e-12);
    // A difference, not a norm of either point.
    assert!((omega_distance(&[3.0, 5.0], &[1.0, 5.0], &omega) - 1.0).abs() < 1e-12);
    assert!((omega_distance(&[0.0, 0.0], &[0.0, 3.0], &omega) - 3.0).abs() < 1e-12);
}

/// The starts [`screen_walk`] descends from over [`screen_pool`] when every descent ends where
/// it starts, so each start is a distinct end point and the walk stops at `SCREEN_TOP_K`.
fn screen_starts(
    obj: &dyn Fn(&[f64]) -> f64, omega: &crate::types::OmegaMatrix, n_eta: usize, n: usize,
    id: &str,
) -> Vec<Vec<f64>> {
    let pool = screen_pool(obj, omega, n_eta, n, id);
    screen_walk(pool, omega, |e| Some((e, InnerExit::Converged, 0.0)))
        .into_iter()
        .map(|d| d.expect("the identity descent is finite").0)
        .collect()
}

/// The starts the screen keeps from `sorted` (a stable sort of the draws by objective): of the
/// pool's lowest, lowest first, each farther than `SCREEN_MIN_OMEGA_DIST` from those before.
fn spread(sorted: &[Vec<f64>], omega: &crate::types::OmegaMatrix) -> Vec<Vec<f64>> {
    let mut kept: Vec<Vec<f64>> = Vec::new();
    for d in sorted.iter().take(SCREEN_POOL) {
        if kept.len() < SCREEN_TOP_K
            && kept.iter().all(|k| omega_distance(k, d, omega) > SCREEN_MIN_OMEGA_DIST)
        {
            kept.push(d.clone());
        }
    }
    kept
}

/// Each start is far from *every* earlier start, not only the last: with Ω = 1 the distance is
/// `|a − b|`, and the four lowest draws are A, B (0.54 from A), C (0.80 from B, 0.26 from A)
/// and D (far from both). C is far from B but too near A, so the starts are `[A, B, D]`.
#[test]
fn a_screen_start_is_far_from_every_earlier_start_not_only_the_last() {
    use crate::estimation::importance_sampling::{inv_normal_cdf, sobol_uniforms};
    let omega = diag_omega(&[1.0]);
    let draws: Vec<f64> = sobol_uniforms(1, 16, screen_seed("S1"))
        .into_iter()
        .map(|u| 2.0 * inv_normal_cdf(u[0]))
        .collect();
    let [a, b, c, d] = [4, 5, 11, 0].map(|i| draws[i]);
    let dist = |x: f64, y: f64| omega_distance(&[x], &[y], &omega);
    assert!(dist(a, b) > 0.5 && dist(b, c) > 0.5 && dist(a, c) <= 0.5);
    assert!(dist(a, d) > 0.5 && dist(b, d) > 0.5);
    // The objective ranks the draws A < B < C < D < every other.
    let rank = |e: &[f64]| [a, b, c, d].iter().position(|&x| x == e[0]).unwrap_or(9) as f64;
    let got: Vec<f64> =
        screen_starts(&rank, &omega, 1, 16, "S1").into_iter().map(|s| s[0]).collect();
    let want = [0.26752090313849447, -0.2708763674468896, 2.0323211300031];
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-9, "{got:?} is not {want:?}");
    }
}

#[test]
fn screen_starts_are_the_lowest_spread_draws_of_the_scaled_prior() {
    use crate::estimation::importance_sampling::{inv_normal_cdf, sobol_uniforms};
    let omega = diag_omega(&[0.04, 0.1, 1.0]);
    let draws: Vec<Vec<f64>> = sobol_uniforms(3, 100, screen_seed("S1"))
        .into_iter()
        .map(|u| {
            let z = DVector::from_iterator(3, u.iter().map(|&ui| 2.0 * inv_normal_cdf(ui)));
            (&omega.chol * z).iter().copied().collect()
        })
        .collect();

    // A flat objective ties every draw, so the stable sort keeps Sobol order: this pins the
    // stream, its seed, the 2·chol(Ω) scale and the top-K count.
    let flat = screen_starts(&|_| 0.0, &omega, 3, 100, "S1");
    assert_eq!(flat, spread(&draws, &omega));
    assert_eq!(flat.len(), SCREEN_TOP_K);

    // A real objective takes the lowest that lie apart, lowest first.
    let sq = |e: &[f64]| e.iter().map(|x| x * x).sum::<f64>();
    let got = screen_starts(&sq, &omega, 3, 100, "S1");
    let mut want = draws.clone();
    want.sort_by(|a, b| sq(a).total_cmp(&sq(b)));
    assert_eq!(got, spread(&want, &omega));

    // Ties among non-minimal values: the pool is a stable sort's prefix, so a later draw
    // never displaces an earlier one it ties. Coarse buckets of `sq`
    // put many draws on each level.
    let coarse = |e: &[f64]| (sq(e) * 4.0).floor();
    let got = screen_starts(&coarse, &omega, 3, 100, "S1");
    let mut want = draws.clone();
    want.sort_by(|a, b| coarse(a).total_cmp(&coarse(b)));
    assert!(
        want[..4].windows(2).any(|w| coarse(&w[0]) == coarse(&w[1])),
        "the fixture must tie inside the kept set or at its edge"
    );
    assert_eq!(got, spread(&want, &omega));

    // A draw whose objective is not finite is dropped, not ranked. `−∞` and a negative
    // NaN both sort ahead of every finite value under `total_cmp`, so a kept one would
    // take a top-K slot.
    let (first, second) = (draws[0].clone(), draws[1].clone());
    let not_finite = |e: &[f64]| {
        if e == first.as_slice() {
            f64::NEG_INFINITY
        } else if e == second.as_slice() {
            -f64::NAN
        } else {
            0.0
        }
    };
    assert_eq!(screen_starts(&not_finite, &omega, 3, 100, "S1"), spread(&draws[2..], &omega));

    // Keyed by the ID: another ID draws another stream, the same ID the same one.
    assert_ne!(screen_starts(&|_| 0.0, &omega, 3, 100, "S2"), flat);
    assert_eq!(screen_starts(&|_| 0.0, &omega, 3, 100, "S1"), flat);

    // Nothing to draw.
    assert!(screen_starts(&|_| 0.0, &omega, 3, 0, "S1").is_empty());
    assert!(screen_starts(&|_| 0.0, &omega, 2, 100, "S1").is_empty());
}

/// The defect and its fix in one test: with the screen off the cold solve stays in the
/// shallower mode, with it on it reaches the deeper one — for both configurations and for
/// every subject ID tried, since the ID chooses the Sobol stream.
#[test]
fn the_screen_carries_a_flip_flop_subject_to_the_deeper_mode() {
    for cfg in &CONFIGS {
        let (m, opts) = model(cfg.omega);
        for i in 1..=8 {
            let id = format!("S{i}");
            let subj = flip_flop_subject(&id, cfg);

            let off = solve(&m, &opts, &subj, 0, 1, None);
            assert!(
                (off.nll - cfg.trapped).abs() < 1e-4,
                "{} {id}, inner_screen = 0: nll {} is not the trapped mode {}",
                cfg.name,
                off.nll,
                cfg.trapped
            );
            assert!(!off.screen_moved, "{} {id}: no screen ran", cfg.name);

            let on = solve(&m, &opts, &subj, 100, 1, None);
            assert!(
                (on.nll - cfg.deeper).abs() < 1e-4,
                "{} {id}, inner_screen = 100: nll {} is not the deeper mode {} (trapped {})",
                cfg.name,
                on.nll,
                cfg.deeper,
                cfg.trapped
            );
            assert!(on.screen_moved, "{} {id}: the screen moved the EBE", cfg.name);
            assert!(on.converged, "{} {id}: the deeper mode converged", cfg.name);
            // The two modes really are apart in the prior metric, so the distance gate
            // is not what admitted the move by accident.
            let d = omega_distance(on.eta.as_slice(), off.eta.as_slice(), &m.default_params.omega);
            assert!(d > 1.0, "{} {id}: modes {d} apart in Ω⁻¹", cfg.name);
        }
    }
}

/// A unimodal subject is bit-identical with the screen on: every descent reconverges to the
/// incumbent's mode and none comes back lower by more than `1e-9`. (A loose `inner_tol`,
/// where one does, is the distance gate's test below.)
#[test]
fn the_screen_leaves_a_unimodal_subject_bit_identical() {
    for cfg in &CONFIGS {
        let (m, opts) = model(cfg.omega);
        for subj in controls() {
            let off = solve(&m, &opts, &subj, 0, 1, None);
            let on = solve(&m, &opts, &subj, 100, 1, None);
            assert_eq!(bits(&on.eta), bits(&off.eta), "{} {}", cfg.name, subj.id);
            assert_eq!(on.nll.to_bits(), off.nll.to_bits(), "{} {}", cfg.name, subj.id);
            assert_eq!(on.converged, off.converged);
            assert!(!on.screen_moved, "{} {}", cfg.name, subj.id);
        }
    }
}

/// The screen belongs to the cold multi-start: a warm start skips it, and
/// `inner_restarts = 0` turns it off with the rest of the multi-start.
#[test]
fn the_screen_runs_only_on_a_cold_multistart() {
    let cfg = &CONFIGS[0];
    let (m, opts) = model(cfg.omega);
    let subj = flip_flop_subject("S1", cfg);
    let trapped = solve(&m, &opts, &subj, 0, 1, None);

    let warm = solve(&m, &opts, &subj, 100, 1, Some(trapped.eta.as_slice()));
    assert!(!warm.screen_moved);
    assert!(
        (warm.nll - cfg.trapped).abs() < 1e-4,
        "a warm start from the trapped mode stays there: {}",
        warm.nll
    );

    let no_restarts = solve(&m, &opts, &subj, 100, 0, None);
    assert!(!no_restarts.screen_moved);
    assert_eq!(bits(&no_restarts.eta), bits(&solve(&m, &opts, &subj, 0, 0, None).eta));
    assert!((no_restarts.nll - cfg.trapped).abs() < 1e-4);

    // Straddle: the same cold solve with restarts on does move, so neither result above is
    // a screen that could not have moved this subject anyway.
    assert!(solve(&m, &opts, &subj, 100, 1, None).screen_moved);
}

/// The population pass gives every subject the same EBE on 1 thread and on 8, and in
/// either data order: the Sobol stream is keyed by the subject's ID, not by the worker or
/// the subject's index.
#[test]
fn the_screen_is_reproducible_across_threads_and_data_order() {
    let cfg = &CONFIGS[0];
    let (m, opts) = model(cfg.omega);
    let mut subjects: Vec<Subject> =
        (1..=6).map(|i| flip_flop_subject(&format!("S{i}"), cfg)).collect();
    subjects.extend(controls());
    let pop = |subjects: Vec<Subject>| Population {
        subjects,
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let policy = InnerSolvePolicy {
        screen: 100,
        twin_seed: false,
        ..InnerSolvePolicy::for_stage(&opts, &m)
    };
    let run = |population: &Population, threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(32 * 1024 * 1024)
            .build()
            .unwrap();
        let (etas, _, _, _, moved) = pool.install(|| {
            run_inner_loop_warm_map(
                &m,
                population,
                &m.default_params,
                opts.inner_maxiter,
                opts.inner_tol,
                None,
                None,
                opts.min_obs_for_convergence_check as usize,
                opts.inner_restarts,
                policy,
                None,
                |s, ebe| (s.id.clone(), ebe.screen_moved),
            )
        });
        let mut by_id: Vec<(String, bool, Vec<u64>)> =
            moved.into_iter().zip(&etas).map(|((id, mv), e)| (id, mv, bits(e))).collect();
        by_id.sort();
        by_id
    };

    let forward = pop(subjects.clone());
    let one = run(&forward, 1);
    assert_eq!(run(&forward, 8), one, "1 thread vs 8");
    subjects.reverse();
    assert_eq!(run(&pop(subjects), 8), one, "data order reversed");
    // Every flip-flop subject moved and neither control did, so the comparison above is
    // over subjects the screen actually changed.
    for (id, mv, _) in &one {
        assert_eq!(*mv, id.starts_with('S'), "{id}");
    }
}

#[test]
fn the_stage_policy_carries_the_screen_size() {
    let (m, opts) = model(CONFIGS[0].omega);
    assert_eq!(opts.inner_screen, 100, "on by default");
    for n in [0, 7] {
        let stage = FitOptions { inner_screen: n, ..opts.clone() };
        assert_eq!(InnerSolvePolicy::for_stage(&stage, &m).screen, n);
    }
    assert_eq!(InnerSolvePolicy::default().screen, 0, "the historical solve");
}

/// End to end through `fit()`: the final re-solve's warning names the flip-flop subject
/// and neither control, and `inner_screen = 0` silences it on the same data. Both on an
/// estimating fit and on `maxiter = 0`, whose evaluation-only solve is the other place a
/// fit reports its EBEs from.
#[test]
fn a_fit_names_the_subjects_the_screen_moved() {
    // S1 is trapped under a plain search only, so only there does the screen move it.
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    let cfg = &CONFIGS[0];
    let (m, opts) = model(cfg.omega);
    let mut subjects = vec![flip_flop_subject("S1", cfg)];
    subjects.extend(controls());
    let population = Population {
        subjects,
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let warning = |screen: usize, twin: bool, outer_maxiter: usize| {
        let options = FitOptions {
            inner_screen: screen,
            inner_twin_seed: twin,
            outer_maxiter,
            run_covariance_step: false,
            threads: Some(1),
            ..opts.clone()
        };
        crate::api::fit(&m, &population, &m.default_params, &options)
            .expect("fit")
            .warnings
            .into_iter()
            .find(|w| w.contains("Sobol screen"))
    };
    // `outer_maxiter = 2` is an estimating fit stopped short, whose final cold re-solve still
    // needs the screen to put S1 in its deeper mode. It was `3` until #3153 (the opening step's
    // objective scale moved the fit's path: at 3 the cold solve no longer needs the screen; at
    // 1 and 2 it does), `2` until #2093 and `10` until #2441: with the absolute variance floor
    // gone the converged fit reaches −615.516376 (it was −604.046643) with or without the
    // screen, and the cold solve at its final θ finds the deeper mode on its own, so there was
    // nothing left for the warning to name.
    //
    // The #2095 twin seed alone (screen off) moves S1 into the same mode, and the warning
    // names it the same way: the final re-solve reads `twin_moved` as well as
    // `screen_moved`.
    for outer_maxiter in [2, 0] {
        for (screen, twin, what) in [(100, false, "the screen"), (0, true, "the twin seed")] {
            let w = warning(screen, twin, outer_maxiter)
                .unwrap_or_else(|| panic!("maxiter = {outer_maxiter}: {what} moved S1"));
            assert!(w.contains("of 1 subject (S1)"), "maxiter = {outer_maxiter}, {what}: {w}");
        }
        assert!(
            warning(0, false, outer_maxiter).is_none(),
            "maxiter = {outer_maxiter}: neither the screen nor the twin seed ran"
        );
    }
}

/// The Ω⁻¹ distance gate, on its own: under a loose `inner_tol` the incumbent and the
/// screen's descents all stop short inside the one basin, at slightly different points,
/// and some descents stop lower than the incumbent by more than `1e-9`. The objective gate
/// alone would take them and move a unimodal subject's EBE; the distance gate turns them
/// away. At the default `inner_tol` no descent comes back lower on these subjects, which
/// is why `the_screen_leaves_a_unimodal_subject_bit_identical` cannot see this gate.
#[test]
fn the_distance_gate_keeps_a_loosely_converged_unimodal_subject() {
    // The loose stop the screen improves on is a plain search's; the structured one's is closer.
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    for cfg in &CONFIGS {
        let (m, opts) = model(cfg.omega);
        let loose = FitOptions { inner_tol: 1e-2, ..opts.clone() };
        let subj = &controls()[0];
        let off = solve(&m, &loose, subj, 0, 1, None);
        SCREEN_SAME_BASIN_REJECTS.with(|n| n.set(0));
        let on = solve(&m, &loose, subj, 100, 1, None);
        // Straddle: the gate actually turned a lower descent away (3 of 3 on macOS arm64
        // in both configurations), so the bit-identity below is the gate's doing.
        let rejects = SCREEN_SAME_BASIN_REJECTS.with(|n| n.get());
        assert!(rejects > 0, "{}: no screen descent came back lower within the basin", cfg.name);
        assert_eq!(bits(&on.eta), bits(&off.eta), "{}", cfg.name);
        assert_eq!(on.nll.to_bits(), off.nll.to_bits(), "{}", cfg.name);
        assert!(!on.screen_moved, "{}", cfg.name);
    }
}

/// Raw L2 gradient of the individual objective at the returned η̂.
fn grad_norm_at(m: &CompiledModel, subj: &Subject, eta: &DVector<f64>) -> f64 {
    let p = &m.default_params;
    let g = analytic_eta_nll_gradient(m, subj, &p.theta, eta.as_slice(), &p.omega, &p.sigma.values)
        .expect("the flip-flop model has an analytic inner gradient");
    let n = g.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(n.is_finite(), "gradient at {eta:?} is not finite");
    n
}

/// Above this raw gradient norm a returned η̂ is not a mode. The largest norm any
/// *converged* solve in the two sweeps below returns is 5.6e-4 (Linux x86_64, the axis
/// sweep's incumbent at `inner_maxiter = 42`), so the bound has ~18× headroom. The descents
/// the old `ebe_converged || ok` mislabelled stop at up to 3.5e-1 (screen) and 2.3e2 (axis
/// scan); seven screen cells and nine axis cells lie above the bound.
const NOT_A_MODE_GRAD: f64 = 1e-2;

/// Asserts the #2100 contract on one solve, and returns whether this cell straddles it:
/// the incumbent (`off`, the same cold solve without the block under test) converged, a
/// candidate from the block replaced it, and that candidate's own descent did not converge.
/// The old `ebe_converged || ok` reported exactly those cells converged.
fn check_converged_flag(
    what: &str, m: &CompiledModel, subj: &Subject, off: &EbeResult, on: &EbeResult,
) -> bool {
    let g = grad_norm_at(m, subj, &on.eta);
    assert!(
        !on.converged || g < NOT_A_MODE_GRAD,
        "{what}: η̂ reported converged at |∇| = {g:.3e} (nll {:.6}, incumbent {:.6})",
        on.nll,
        off.nll
    );
    off.converged && on.nll + 1e-9 < off.nll && !on.converged
}

/// #2100, the screen's acceptance block: a screen descent that stops at `inner_maxiter`
/// below a converged incumbent replaces it, and the returned EBE must then carry the
/// descent's own flag, not the incumbent's. Config 1 at a low `inner_maxiter` is where the
/// incumbent (the trapped mode) already converges and the screen's winning descent has not
/// yet met the deeper mode's gradient test.
#[test]
fn a_screen_descent_that_stopped_short_is_not_reported_converged() {
    let cfg = &CONFIGS[0];
    let (m, opts) = model(cfg.omega);
    let mut straddles = 0;
    for tol in [1e-5, 1e-3] {
        for max_iter in 5..=15 {
            let o = FitOptions { inner_maxiter: max_iter, inner_tol: tol, ..opts.clone() };
            for id in ["S1", "S2", "S3", "S4"] {
                let subj = flip_flop_subject(id, cfg);
                let off = solve(&m, &o, &subj, 0, 1, None);
                let on = solve(&m, &o, &subj, 100, 1, None);
                let what = format!("{id} inner_tol = {tol}, inner_maxiter = {max_iter}");
                if check_converged_flag(&what, &m, &subj, &off, &on) {
                    assert!(on.screen_moved, "{what}: the screen made the move");
                    straddles += 1;
                }
            }
        }
    }
    // Without a straddling cell the bound above would pass vacuously.
    assert!(straddles > 0, "no cell had a failed screen descent replace a converged incumbent");
    // The other side: at the default `inner_maxiter` the same descent converges.
    let subj = flip_flop_subject("S1", cfg);
    let full = solve(&m, &opts, &subj, 100, 1, None);
    assert!(full.screen_moved && full.converged, "default inner_maxiter converges");
}

/// #2100, the axis scan's acceptance block. A per-row covariate the model never reads makes
/// the subject a scan-all subject (`has_tv_covariates`), so the `±2·sd` seeds run on every
/// coordinate; with the screen off, a seed is the only thing that can move the EBE.
#[test]
fn an_axis_seed_that_stopped_short_is_not_reported_converged() {
    let cfg = &CONFIGS[0];
    let (m, opts) = model(cfg.omega);
    let mut subj = flip_flop_subject("S1", cfg);
    subj.obs_covariates = TIMES
        .iter()
        .map(|_| std::collections::HashMap::from([("UNUSED".to_string(), 1.0)]))
        .collect();
    assert!(subj.has_tv_covariates());
    let mut straddles = 0;
    // From 1: since #2093 a bounded first step converges the axis seeds sooner, so the
    // straddling budgets sit below the 40..=60 this scan started at.
    for max_iter in 1..=60 {
        let o = FitOptions { inner_maxiter: max_iter, inner_tol: 1e-5, ..opts.clone() };
        let off = solve(&m, &o, &subj, 0, 0, None);
        let on = solve(&m, &o, &subj, 0, 1, None);
        assert!(!on.screen_moved);
        let what = format!("inner_maxiter = {max_iter}");
        if check_converged_flag(&what, &m, &subj, &off, &on) {
            straddles += 1;
        }
    }
    assert!(straddles > 0, "no cell had a failed axis seed replace a converged incumbent");
    let full = solve(&m, &opts, &subj, 0, 1, None);
    assert!(
        (full.nll - cfg.deeper).abs() < 1e-4 && full.converged,
        "default inner_maxiter: the seed converges to the deeper mode, nll {}",
        full.nll
    );
}

/// The flip-flop subject of configuration 1 and both controls, as one population.
fn flip_flop_population() -> Population {
    let mut subjects = vec![flip_flop_subject("S1", &CONFIGS[0])];
    subjects.extend(controls());
    Population {
        subjects,
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

/// #2097: `gn` and `optimizer = trust_region` name the screen-moved subject as the NLopt
/// leg does (`a_fit_names_the_subjects_the_screen_moved`), and `inner_screen = 0` silences
/// it on the same data. Both sides of the screen in one test, so a path that always or
/// never warns reddens it. The #2095 twin seed is off: it reaches the same deeper mode on
/// this subject, so with it on the screen-off leg would warn too. `outer_maxiter = 2` keeps each fit under a second; at 1, 2
/// and 10 both paths named S1 alone (macOS arm64), so the warning does not depend on
/// where a short run stops.
///
/// Mutations: deleting pure GN's `gn_ebe_check` call, or the trust region's
/// `final_ebe_check` call, fails the first assertion for that path. `gn_hybrid` is not
/// here: on this fixture its polish is accepted, so the warning comes from the polish's
/// NLopt leg. Its kept-GN arm is pinned on `absorb_polish_warnings` in
/// `gauss_newton::tests::a_rejected_polish_does_not_report_its_warnings`, and the check
/// both arms run by `final_ebe_check_reports_both_directions_and_the_screen` below.
#[test]
fn gn_and_trust_region_name_the_subjects_the_screen_moved() {
    let (m, opts) = model(CONFIGS[0].omega);
    let population = flip_flop_population();
    for (path, method, optimizer) in [
        ("gn", crate::types::EstimationMethod::FoceGn, opts.optimizer),
        ("trust_region", opts.method, crate::types::Optimizer::TrustRegion),
    ] {
        let screen_warning = |screen: usize| {
            let options = FitOptions {
                method,
                optimizer,
                inner_screen: screen,
                inner_twin_seed: false,
                outer_maxiter: 2,
                run_covariance_step: false,
                threads: Some(1),
                ..opts.clone()
            };
            crate::api::fit(&m, &population, &m.default_params, &options)
                .expect("fit")
                .warnings
                .into_iter()
                .find(|w| w.contains("Sobol screen"))
        };
        let w = screen_warning(100).unwrap_or_else(|| panic!("{path}: the screen moved S1"));
        assert!(w.contains("of 1 subject (S1)"), "{path}: {w}");
        assert!(screen_warning(0).is_none(), "{path}: no screen ran");
    }
}

/// #2097: the final EBE check Gauss–Newton (`adopt = false`) and the trust region
/// (`adopt = true`) share, on an incumbent — the optimizer's own EBEs — from either mode of
/// the flip-flop subject. The two solves are the helper's own (`final_inner_solve`) with
/// the screen off — the trapped mode — and on — the deeper one, 15.6 OFV units lower.
/// The #2095 twin seed is off throughout, since it too reaches the deeper mode here.
///
/// - trapped incumbent, screen on: the cold solve beats it, so the #1565 arm fires and
///   demotes `converged`, and the screen-moved warning names S1. The trust region reports
///   the cold (deeper) EBEs; Gauss–Newton keeps the incumbent, and the warning says which;
/// - deeper incumbent, screen off: the cold solve misses it, so the #833 arm fires and
///   `converged` stands. The trust region's candidate comparison recovers the incumbent;
/// - trapped incumbent, screen off: the cold solve reproduces it and nothing fires — the
///   straddle that keeps the first two from passing on a check that always warns.
///
/// Mutations: `adopt` ignored either way, the candidate comparison skipped, or either
/// direction's warning dropped each fail an assertion below.
#[test]
fn final_ebe_check_reports_both_directions_and_the_screen() {
    use crate::estimation::outer_optimizer::{
        final_ebe_check, final_inner_solve, score_final_ebes, EbeCandidate,
    };
    use crate::estimation::parameterization::compute_mu_k;

    let (m, opts) = model(CONFIGS[0].omega);
    let population = flip_flop_population();
    let params = &m.default_params;
    let with_screen = |screen: usize| FitOptions {
        inner_screen: screen,
        inner_twin_seed: false,
        threads: Some(1),
        ..opts.clone()
    };
    let mu_k = compute_mu_k(&m, &params.theta, opts.mu_referencing);
    let solve = |screen: usize| {
        let s = final_inner_solve(&m, &population, params, &mu_k, None, &with_screen(screen));
        (
            s.screen_moved_ids,
            score_final_ebes(&m, &population, params, (s.etas, s.h_mats, s.kappas), &opts),
        )
    };
    let (trapped_moved, trapped) = solve(0);
    let (deeper_moved, deeper) = solve(100);
    assert!(
        trapped_moved.is_empty() && deeper_moved == ["S1"],
        "premise: only the screened solve moves S1"
    );
    assert!(
        trapped.3 - deeper.3 > 10.0,
        "premise: the screen's mode is the deeper one ({} vs {})",
        trapped.3,
        deeper.3
    );

    let check = |incumbent: &EbeCandidate, screen: usize, adopt: bool| {
        let mut converged = true;
        let (reported, warnings) = final_ebe_check(
            &m,
            &population,
            params,
            incumbent.clone(),
            adopt,
            &with_screen(screen),
            &mut converged,
        );
        (reported.3, warnings, converged)
    };
    let is_basin = |w: &str| w.starts_with("W_EBE_START_DEPENDENT: ") && w.contains("*lower*");
    let is_worse = |w: &str| w.starts_with("W_EBE_START_DEPENDENT: ") && w.contains("units worse");
    let is_screen = |w: &str| w.contains("Sobol screen") && w.contains("of 1 subject (S1)");

    for adopt in [false, true] {
        let (ofv, w, converged) = check(&trapped, 100, adopt);
        assert!(!converged, "adopt {adopt}: the cold solve beat the incumbent: {w:?}");
        assert_eq!(w.len(), 2, "adopt {adopt}: {w:?}");
        assert!(is_basin(&w[0]) && w[0].contains("1 subject's EBEs"), "adopt {adopt}: {}", w[0]);
        assert!(is_screen(&w[1]), "adopt {adopt}: {}", w[1]);
        if adopt {
            assert_eq!(ofv, deeper.3, "the trust region reports the cold solve");
            assert!(w[0].contains("not the objective now reported"), "{}", w[0]);
        } else {
            assert_eq!(ofv, trapped.3, "Gauss–Newton keeps reporting its own EBEs");
            assert!(
                w[0].contains("the reported OFV and EBEs are still that surrogate's"),
                "{}",
                w[0]
            );
        }

        let (ofv, w, converged) = check(&deeper, 0, adopt);
        assert!(converged, "adopt {adopt}: a worse cold solve does not demote: {w:?}");
        assert_eq!(w.len(), 1, "adopt {adopt}: {w:?}");
        assert!(is_worse(&w[0]), "adopt {adopt}: {}", w[0]);
        // Gauss–Newton reports the incumbent outright; the trust region gets it back
        // from the candidate comparison, since the cold solve missed it.
        assert!(
            (ofv - deeper.3).abs() < 1e-6,
            "adopt {adopt}: reported {ofv} is not the incumbent's {}",
            deeper.3
        );

        let (ofv, w, converged) = check(&trapped, 0, adopt);
        assert!(converged && w.is_empty(), "adopt {adopt}: nothing to report: {w:?}");
        assert_eq!(ofv, trapped.3, "adopt {adopt}");
    }
}

/// #2646: a subject the optimizer's EBEs win and one the cold solve wins, in one fixture.
///
/// S1 and S2 are the same bimodal subject, and the cold solve's screen puts both in the
/// deeper mode. The incumbent holds S1 in the trapped mode, so the cold solve wins S1 by
/// Δ. It holds S2 at the cold η̂ with `H` scaled down, so it wins S2, by a margin the
/// fixture bisects to Δ: the population totals tie. The scaled `H` is what stands in for
/// #2646's measured case, an EBE that loses on the inner objective and wins on `log|H|`,
/// and it is also what keeps the seeded re-solve from holding S2's best, so no whole
/// candidate holds both subjects'. S2's incumbent η̂ is also moved off the mode by
/// `S2_OFF_MODE` (+0.291 in the individual objective, measured): at the cold η̂ itself the
/// final check would give the cold solve back the held EBE (#3588), S2 would no longer
/// mask S1, and the fixture would test a 15.6 basin shift instead.
///
/// Mutations: the per-subject trigger dropped (the totals tie, so the cold solve is kept),
/// the merged candidate dropped (a whole candidate is reported, Δ too high), and
/// `retain_cold_reported` clearing every subject (S1 loses its screen warning) each fail
/// the first arm. The second arm is the straddle: at `H` unscaled the incumbent wins
/// nobody, and the cold solve stands.
#[test]
fn final_ebe_check_takes_each_subjects_lowest_when_the_totals_tie() {
    const S2_OFF_MODE: f64 = 0.01;
    use crate::estimation::outer_optimizer::{
        final_ebe_check, final_inner_solve, score_final_ebes, EbeCandidate,
    };
    use crate::estimation::parameterization::compute_mu_k;

    let (m, opts) = model(CONFIGS[0].omega);
    let mut population = flip_flop_population();
    population.subjects.insert(1, flip_flop_subject("S2", &CONFIGS[0]));
    let params = &m.default_params;
    let with_screen = |screen: usize| FitOptions {
        inner_screen: screen,
        inner_twin_seed: false,
        threads: Some(1),
        ..opts.clone()
    };
    let mu_k = compute_mu_k(&m, &params.theta, opts.mu_referencing);
    let solve = |screen: usize| {
        let s = final_inner_solve(&m, &population, params, &mu_k, None, &with_screen(screen));
        (
            s.screen_moved_ids,
            score_final_ebes(&m, &population, params, (s.etas, s.h_mats, s.kappas), &opts),
        )
    };
    let (_, trapped) = solve(0);
    let (moved, cold) = solve(100);
    assert_eq!(moved, ["S1", "S2"], "premise: the screen moves both");

    let incumbent_at = |scale: f64| -> EbeCandidate {
        let (mut etas, mut h_mats, kappas, _) = cold.clone();
        etas[0] = trapped.0[0].clone();
        h_mats[0] = trapped.1[0].clone();
        h_mats[1] *= scale;
        etas[1][0] += S2_OFF_MODE;
        score_final_ebes(&m, &population, params, (etas, h_mats, kappas), &opts)
    };
    let s2_objective = |eta: &DVector<f64>| {
        let s2 = &population.subjects[1];
        let (theta, omega, sigma) = (&params.theta, &params.omega, &params.sigma.values);
        2.0 * crate::stats::likelihood::individual_nll(&m, s2, theta, eta.as_slice(), omega, sigma)
    };
    let s2_off = s2_objective(&incumbent_at(1.0).0[1]) - s2_objective(&cold.0[1]);
    assert!(
        s2_off > 0.1,
        "premise: S2's incumbent η̂ is off its mode in the individual objective, past the \
         1e-3 bound under which #3588 gives the cold solve back the held EBE ({s2_off:.3e})"
    );
    let gap = |scale: f64| incumbent_at(scale).3 - cold.3;
    assert!(gap(1.0) > 5.0, "premise: S1's modes differ ({})", gap(1.0));
    let (mut lo, mut hi) = (1e-3, 1.0);
    assert!(gap(lo) < 0.0, "premise: a small `H` wins S2 ({})", gap(lo));
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if gap(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let tied = incumbent_at(hi);
    assert!((tied.3 - cold.3).abs() < 1e-6, "premise: the totals tie ({} vs {})", tied.3, cold.3);

    let check = |incumbent: &EbeCandidate, adopt: bool| {
        let mut converged = true;
        let (reported, warnings) = final_ebe_check(
            &m,
            &population,
            params,
            incumbent.clone(),
            adopt,
            &with_screen(100),
            &mut converged,
        );
        (reported, warnings, converged)
    };

    let (reported, w, converged) = check(&tied, true);
    assert!(converged, "a tie is no basin shift: {w:?}");
    assert!(
        reported.3 < cold.3 - 5.0,
        "the sum of each subject's lowest beats both totals: {} vs {}",
        reported.3,
        cold.3
    );
    assert_eq!(reported.0[0], cold.0[0], "S1 keeps the cold η̂");
    assert_eq!(reported.1[0], cold.1[0], "and the cold `H`");
    assert_eq!(reported.1[1], tied.1[1], "S2 takes the incumbent's `H`");
    assert_eq!(w.len(), 2, "{w:?}");
    assert!(w[0].contains("units worse"), "{}", w[0]);
    assert!(
        w[0].contains("on 1 subject (S2)") && !w[0].contains("S1"),
        "the cold solve missed on S2 alone: {}",
        w[0]
    );
    assert!(
        w[1].contains("Sobol screen") && w[1].contains("of 1 subject (S1)") && !w[1].contains("S2"),
        "the reported EBEs the screen moved are S1's alone: {}",
        w[1]
    );

    // Gauss–Newton keeps its own EBEs, and its totals tie, so nothing is said of them.
    let (reported, w, _) = check(&tied, false);
    assert_eq!(reported.3, tied.3);
    assert!(!w.iter().any(|w| w.contains("units worse")), "{w:?}");

    // The straddle: an incumbent that wins no subject leaves the cold solve reported.
    let (reported, w, _) = check(&incumbent_at(1.0), true);
    assert_eq!(reported.3, cold.3);
    assert!(!w.iter().any(|w| w.contains("units worse")), "{w:?}");
    assert!(
        w.iter().any(|w| w.contains("of 2 subjects (S1, S2)")),
        "both reported EBEs are the ones the screen moved: {w:?}"
    );
}

/// #3588: a final EBE check on the flip-flop pair whose incumbent is its own cold solve with
/// S1's `H` scaled by `scale`: the same η̂, a lower term, the stand-in for a kink of a clipped
/// prediction (as in `focei_pipeline_tests.rs`). Returns the reported and incumbent OFVs, the
/// cold solve's, the warnings and `converged`.
fn final_check_on_a_kink(scale: f64, adopt: bool) -> (f64, f64, f64, Vec<String>, bool) {
    use crate::estimation::outer_optimizer::{
        final_ebe_check, final_inner_solve, score_final_ebes,
    };
    use crate::estimation::parameterization::compute_mu_k;

    let (m, opts) = model(CONFIGS[0].omega);
    let population = flip_flop_population();
    let params = &m.default_params;
    let at = FitOptions { inner_screen: 100, inner_twin_seed: false, threads: Some(1), ..opts };
    let mu_k = compute_mu_k(&m, &params.theta, at.mu_referencing);
    let s = final_inner_solve(&m, &population, params, &mu_k, None, &at);
    assert_eq!(s.screen_moved_ids, ["S1"], "premise: the screen moves S1");
    let cold = score_final_ebes(
        &m,
        &population,
        params,
        (s.etas.clone(), s.h_mats.clone(), s.kappas.clone()),
        &at,
    );
    let mut h_mats = s.h_mats;
    h_mats[0] *= scale;
    let incumbent = score_final_ebes(&m, &population, params, (s.etas, h_mats, s.kappas), &at);
    let mut converged = true;
    let (reported, w) =
        final_ebe_check(&m, &population, params, incumbent.clone(), adopt, &at, &mut converged);
    (reported.3, incumbent.3, cold.3, w, converged)
}

/// #3588: a cold solve on the incumbent's own mode, 7.67 worse only through the FOCE
/// linearisation, is read as the incumbent: no `units worse`, the incumbent reported, under
/// both Gauss–Newton (`adopt = false`) and the trust region. S1 keeps its screen flag: the
/// held EBE is at the mode the screen found, which the descent from η = 0 does not reach.
///
/// Mutations: the `keep_held_in_solve` call in `final_ebe_check` deleted reddens it on the
/// `units worse` warning; the screen ID taken off a kept subject reddens it on the screen
/// assertion. S1 has no stall here, so the stall ID's removal is pinned by
/// `the_verified_stop_keeps_the_held_modes_only_where_certified_and_its_flags_follow`, through
/// the shared `keep_held_in_solve`.
#[test]
fn final_ebe_check_keeps_the_incumbents_mode_the_cold_solve_found() {
    for adopt in [false, true] {
        let (reported, incumbent, cold, w, converged) = final_check_on_a_kink(0.25, adopt);
        assert!(cold - incumbent > 5.0, "premise: a material gap ({cold} vs {incumbent})");
        assert!(!w.iter().any(|w| w.contains("units worse")), "adopt {adopt}: {w:?}");
        assert_eq!(w.len(), 1, "adopt {adopt}: {w:?}");
        assert!(
            w[0].contains("Sobol screen") && w[0].contains("of 1 subject (S1)"),
            "adopt {adopt}: S1 keeps its screen flag: {}",
            w[0]
        );
        assert!(converged, "adopt {adopt}: {w:?}");
        assert_eq!(reported, incumbent, "adopt {adopt}");
    }
}

/// #3588 in the value reported: a same-mode cold solve 0.0295 worse, above
/// `PLATEAU_OFV_THRESHOLD` and below `BASIN_SHIFT_ABS_TOL`, fires neither of the trust
/// region's recovery triggers, so before #3588 it reported the cold term.
///
/// Mutation: the `keep_held_in_solve` call in `final_ebe_check` deleted reddens it on the
/// reported value (the first assertion).
#[test]
fn the_trust_region_reports_the_incumbents_term_on_a_small_kink_gap() {
    let (reported, incumbent, cold, w, converged) = final_check_on_a_kink(0.995, true);
    assert_eq!(reported, incumbent, "the trust region reports the incumbent's term (cold {cold})");
    let gap = cold - incumbent;
    assert!(gap > 1e-3 && gap < 0.05, "premise: a gap no trigger sees ({gap})");
    assert!(converged, "{w:?}");
    assert!(w.len() == 1 && w[0].contains("Sobol screen"), "only S1's screen flag: {w:?}");
}

/// #3588, the mirror of the two tests above: the incumbent's S1 `H` scaled *up*, so the cold
/// solve scores 0.0586 / 1.0772 / 8.2658 lower on the same mode, the other side of the kink.
/// Before the rule was two-sided, each demoted `converged` with the #1565 basin-shift warning
/// ("1 subject's EBEs stayed in a higher individual mode") under both `adopt` arms, and the
/// trust region reported the lower term. Now: converged, no basin shift, the incumbent reported.
///
/// Mutation: the one-sided gate back reddens every scale on `converged`.
#[test]
fn final_ebe_check_reads_a_lower_cold_term_on_the_incumbents_mode_as_the_incumbent() {
    for scale in [1.01, 1.2, 4.0] {
        for adopt in [false, true] {
            let (reported, incumbent, cold, w, converged) = final_check_on_a_kink(scale, adopt);
            assert!(incumbent - cold > 0.05, "premise ×{scale}: {incumbent} vs {cold}");
            assert!(converged, "×{scale} adopt {adopt}: {w:?}");
            assert!(!w.iter().any(|w| w.contains("*lower*")), "×{scale} adopt {adopt}: {w:?}");
            assert_eq!(reported, incumbent, "×{scale} adopt {adopt}");
        }
    }
}

/// #3588: a subject given back its held EBE and one the cold solve still loses, in one check.
/// S1 is T1's kink stand-in (`H` ×0.25 at the cold η̂); S2's incumbent is off its mode
/// (η̂ +0.01, past the 1e-3 bound) with `H` ×0.25, so it wins S2 on `log|H|` and is not given
/// back. The start-dependence warning names S2 alone, and says that its cold objective holds
/// S1's held EBE. Then the other direction, the unmasking of plan §4: S1's incumbent in the
/// trapped mode and S2 the kink stand-in. S2 is given back, so it no longer offsets S1's lower
/// cold mode, and the basin shift is reported, saying the same of S2.
///
/// Mutations: `final_ebe_check` passing 0 for the count to either warning reddens its arm.
#[test]
fn final_ebe_check_says_which_cold_objective_it_prints() {
    use crate::estimation::outer_optimizer::{
        final_ebe_check, final_inner_solve, score_final_ebes,
    };
    use crate::estimation::parameterization::compute_mu_k;

    let (m, opts) = model(CONFIGS[0].omega);
    let mut population = flip_flop_population();
    population.subjects.insert(1, flip_flop_subject("S2", &CONFIGS[0]));
    let params = &m.default_params;
    let at = FitOptions { inner_screen: 100, inner_twin_seed: false, threads: Some(1), ..opts };
    let mu_k = compute_mu_k(&m, &params.theta, at.mu_referencing);
    let s = final_inner_solve(&m, &population, params, &mu_k, None, &at);
    assert_eq!(s.screen_moved_ids, ["S1", "S2"], "premise: the screen moves both");
    let trapped = final_inner_solve(
        &m,
        &population,
        params,
        &mu_k,
        None,
        &FitOptions { inner_screen: 0, ..at.clone() },
    );
    let mut unmasking = (s.etas.clone(), s.h_mats.clone(), s.kappas.clone());
    unmasking.0[0] = trapped.etas[0].clone();
    unmasking.1[0] = trapped.h_mats[0].clone();
    unmasking.1[1] *= 0.25;
    let unmasking = score_final_ebes(&m, &population, params, unmasking, &at);
    let (mut etas, mut h_mats) = (s.etas, s.h_mats);
    h_mats[0] *= 0.25;
    h_mats[1] *= 0.25;
    etas[1][0] += 0.01;
    let incumbent = score_final_ebes(&m, &population, params, (etas, h_mats, s.kappas), &at);
    for adopt in [false, true] {
        let mut converged = true;
        let (_, w) =
            final_ebe_check(&m, &population, params, incumbent.clone(), adopt, &at, &mut converged);
        let worse = w.iter().find(|w| w.contains("units worse"));
        let worse = worse.unwrap_or_else(|| panic!("adopt {adopt}: S2 is lost: {w:?}"));
        assert!(
            worse.contains("on 1 subject (S2)") && !worse.contains("(S1)"),
            "adopt {adopt}: {worse}"
        );
        assert!(
            worse.contains(
                "re-solving them cold (after giving 1 subject back the optimizer's EBE on the \
                 same mode) scores"
            ),
            "adopt {adopt}: {worse}"
        );

        let mut converged = true;
        let (_, w) =
            final_ebe_check(&m, &population, params, unmasking.clone(), adopt, &at, &mut converged);
        assert!(!converged, "adopt {adopt}: S1's lower cold mode is a basin shift: {w:?}");
        let shift = w.iter().find(|w| w.contains("*lower*"));
        let shift = shift.unwrap_or_else(|| panic!("adopt {adopt}: no basin shift: {w:?}"));
        assert!(
            shift.contains(
                "cold at the final parameters (after giving 1 subject back the optimizer's EBE \
                 on the same mode) scores"
            ) && shift.contains("1 subject's EBEs stayed"),
            "adopt {adopt}: {shift}"
        );
    }
}

/// #2646 under AGQ: the objective has no per-subject term to compare, so the whole
/// candidates compete as before #2646 and the warning names nobody. Both `adopt` arms,
/// since the trust region reaches the gate through `best_final_candidate` and Gauss–Newton
/// through `subjects_cold_lost_to`. The straddle is the FOCEI run of the same inputs,
/// which does name the subject.
#[test]
fn the_cold_gap_names_nobody_under_agq() {
    use crate::estimation::outer_optimizer::{
        final_ebe_check, final_inner_solve, score_final_ebes,
    };
    use crate::estimation::parameterization::compute_mu_k;

    let (m, opts) = model(CONFIGS[0].omega);
    let population = flip_flop_population();
    let params = &m.default_params;
    let mu_k = compute_mu_k(&m, &params.theta, opts.mu_referencing);
    for (method, names) in [(EstimationMethod::Laplace, false), (EstimationMethod::FoceI, true)] {
        let at = |screen: usize| FitOptions {
            method,
            inner_screen: screen,
            inner_twin_seed: false,
            threads: Some(1),
            ..opts.clone()
        };
        let s = final_inner_solve(&m, &population, params, &mu_k, None, &at(100));
        let deeper =
            score_final_ebes(&m, &population, params, (s.etas, s.h_mats, s.kappas), &at(100));
        for adopt in [false, true] {
            let mut converged = true;
            let (_, w) = final_ebe_check(
                &m,
                &population,
                params,
                deeper.clone(),
                adopt,
                &at(0),
                &mut converged,
            );
            let worse = w.iter().find(|w| w.contains("units worse")).unwrap_or_else(|| {
                panic!("{method:?} adopt {adopt}: the cold solve missed: {w:?}")
            });
            assert_eq!(
                worse.contains("on 1 subject (S1)"),
                names,
                "{method:?} adopt {adopt}: {worse}"
            );
        }
    }
}

/// `cold_replaced` is AGQ's alone: there the whole candidates compete, so a win by any
/// other one replaces the cold solve for everybody. A tie keeps it, and FOCEI, which can
/// say per subject, never sets it.
#[test]
fn only_agq_replaces_the_cold_solve_wholesale() {
    use crate::estimation::outer_optimizer::{
        best_final_candidate, final_inner_solve, score_final_ebes,
    };
    use crate::estimation::parameterization::compute_mu_k;

    let (m, opts) = model(CONFIGS[0].omega);
    let population = flip_flop_population();
    let params = &m.default_params;
    let mu_k = compute_mu_k(&m, &params.theta, opts.mu_referencing);
    for (method, replaced) in [(EstimationMethod::Laplace, true), (EstimationMethod::FoceI, false)]
    {
        let at = FitOptions { method, threads: Some(1), ..opts.clone() };
        let s = final_inner_solve(&m, &population, params, &mu_k, None, &at);
        let good = score_final_ebes(&m, &population, params, (s.etas, s.h_mats, s.kappas), &at);
        let shifted = good.0.iter().map(|e| e.add_scalar(0.5)).collect();
        let bad = score_final_ebes(
            &m,
            &population,
            params,
            (shifted, good.1.clone(), good.2.clone()),
            &at,
        );
        assert!(bad.3 > good.3 + 1.0, "premise: {} vs {}", bad.3, good.3);
        let pick = |cold, held| {
            best_final_candidate(&m, &population, params, &mu_k, &at, cold, &good.0, held)
        };
        let won = pick(bad.clone(), Some(good.clone()));
        assert!(won.reported.3 < bad.3, "{method:?}: the cold solve lost");
        assert_eq!(won.cold_replaced, replaced, "{method:?}");
        let tied = pick(good.clone(), Some(good.clone()));
        assert!(!tied.cold_replaced, "{method:?}: a tie keeps the cold solve");
    }
}

/// #2646 on the NLopt leg, which `final_ebe_check` does not run: the optimizer's held state
/// beats the cold solve on S1, the subject the cold solve's screen moved, so the #833
/// warning names S1 and the #2013 warning, whose EBEs are no longer the reported ones, goes.
/// `HELD_FIRST_H_SCALE` makes the held state win. Without it the screen warning stands and
/// no subject is named, the straddle that keeps both assertions from being constants.
///
/// Mutations: dropping this leg's `cold_lost_ids` hand-off fails the first assertion, and
/// its `retain_cold_reported` call the second.
#[test]
fn the_nlopt_leg_names_the_subject_it_kept_off_the_cold_solve() {
    // S1 is trapped under a plain search only, so only there does the screen move it.
    let _plain = crate::estimation::inner_optimizer::plain_metric();
    use crate::estimation::outer_optimizer::{
        optimize_nlopt, OuterFdDeclineLog, HELD_FIRST_H_SCALE, HELD_SOLVE_AT_RESTORED,
    };

    let (m, opts) = model(CONFIGS[0].omega);
    let population = flip_flop_population();
    let options = FitOptions {
        inner_screen: 100,
        inner_twin_seed: false,
        // As in `a_fit_names_the_subjects_the_screen_moved`: stopped short, so the final
        // cold solve still needs the screen to reach S1's deeper mode. L-BFGS because
        // `auto` resolves to BOBYQA here, which reaches the optimum in one call, and the
        // screen moves nobody there.
        optimizer: crate::types::Optimizer::NloptLbfgs,
        outer_maxiter: 2,
        run_covariance_step: false,
        threads: Some(1),
        ..opts.clone()
    };
    let run = |scale: Option<f64>| {
        HELD_FIRST_H_SCALE.with(|c| c.set(scale));
        HELD_SOLVE_AT_RESTORED.with(|c| c.set(None));
        let result = optimize_nlopt(
            &m,
            &population,
            &m.default_params,
            &options,
            &OuterFdDeclineLog::new(population.subjects.len()),
            None,
            &OuterScales::default(),
        );
        HELD_FIRST_H_SCALE.with(|c| c.set(None));
        let at_restored = HELD_SOLVE_AT_RESTORED.with(|c| c.get());
        assert_eq!(at_restored, Some(true), "premise: the held state is scored");
        result.warnings
    };
    let worse = |w: &[String]| w.iter().find(|w| w.contains("units worse")).cloned();
    let screen = |w: &[String]| w.iter().find(|w| w.contains("Sobol screen")).cloned();

    let plain = run(None);
    let named = screen(&plain).unwrap_or_else(|| panic!("premise: S1 moved: {plain:?}"));
    assert!(named.contains("of 1 subject (S1)"), "{named}");
    assert_eq!(worse(&plain), None, "{plain:?}");

    let kept = run(Some(0.01));
    let w = worse(&kept).unwrap_or_else(|| panic!("the cold solve missed S1: {kept:?}"));
    assert!(w.contains("on 1 subject (S1)"), "{w}");
    assert_eq!(screen(&kept), None, "S1's reported EBEs are not the screen's");
}

// ── #2095: the flip-flop twin seed ───────────────────────────────────────────────────────

/// The flip-flop model's `[individual_parameters]`, with `KA` spelled `ka`.
fn indiv_with_ka(ka: &str) -> String {
    format!("CL = TVCL * exp(ETA_CL)\n  V  = TVV  * exp(ETA_V)\n  KA = {ka}")
}

const ONE_CPT_ORAL: &str = "one_cpt_oral(cl=CL, v=V, ka=KA)";

/// An η at which `ka` and `k = CL/V` are far apart, off every axis.
const ETA: [f64; 3] = [0.1, -0.2, 0.3];

/// The seed's start is the twin: `CL` kept, `V' = V·k/ka`, `ka' = k`, and only `η_V` and
/// `η_KA` moved, both by `ln(k/ka)`. A third way to the same fact: the closed-form curve at
/// the twin's parameters is the curve at the mode's, so the start describes the same data.
#[test]
fn the_twin_start_is_the_flip_flop_twin() {
    let (m, _) = model(CONFIGS[0].omega);
    let subj = flip_flop_subject("S1", &CONFIGS[0]);
    let theta = &m.default_params.theta;
    let pk = |e: &[f64]| (m.pk_param_fn)(theta, e, &subj.covariates, 0.0);
    let p = pk(&ETA);
    let (cl, v, ka) = (p.cl(), p.v(), p.ka());
    let k = cl / v;
    let start = flip_flop_twin_start(&m, &subj, theta, &ETA).expect("a log-normal 1-cpt oral");
    let delta = (k / ka).ln();
    assert_eq!(start[0], ETA[0], "η_CL is not moved");
    assert!((start[1] - (ETA[1] + delta)).abs() < 1e-15, "{start:?}");
    assert!((start[2] - (ETA[2] + delta)).abs() < 1e-15, "{start:?}");
    let t = pk(&start);
    assert_eq!(t.cl().to_bits(), cl.to_bits());
    assert!((t.v() / (v * k / ka) - 1.0).abs() < 1e-12);
    assert!((t.ka() / k - 1.0).abs() < 1e-12);
    for &time in &TIMES {
        let (a, b) = (conc(cl, v, ka, time), conc(t.cl(), t.v(), t.ka(), time));
        assert!((a / b - 1.0).abs() < 1e-10, "t = {time}: {a} vs {b}");
    }
    // A covariate factor on `V` is still `θ·exp(η)` in `η_V`.
    let (mw, _) = model_with(
        CONFIGS[0].omega,
        "CL = TVCL * exp(ETA_CL)\n  V  = TVV * exp(ETA_V) * WT / 70\n  KA = TVKA * exp(ETA_KA)",
        ONE_CPT_ORAL,
    );
    let mut heavy = subj.clone();
    heavy.covariates.insert("WT".into(), 90.0);
    assert!(flip_flop_twin_start(&mw, &heavy, &mw.default_params.theta, &ETA).is_some());
}

/// Every model on which the twin is not an exact `η` translation takes no seed: one
/// assertion per check the helper makes, each next to a model it accepts.
#[test]
fn the_twin_start_declines_what_it_cannot_invert() {
    let omega = CONFIGS[0].omega;
    let subj = flip_flop_subject("S1", &CONFIGS[0]);
    let start = |indiv: &str, pk: &str, eta: &[f64]| {
        let (m, _) = model_with(omega, indiv, pk);
        flip_flop_twin_start(&m, &subj, &m.default_params.theta, eta)
    };
    let log_normal = indiv_with_ka("TVKA * exp(ETA_KA)");
    assert!(start(&log_normal, ONE_CPT_ORAL, &ETA).is_some(), "premise");
    for (what, ka) in [
        ("additive", "TVKA * (1 + ETA_KA)"),
        ("a coefficient on its η", "TVKA * exp(0.5 * ETA_KA)"),
        ("a shared η", "TVKA * exp(ETA_KA + ETA_CL)"),
        ("no η", "TVKA"),
        ("η_V's own", "TVKA * exp(ETA_V)"),
    ] {
        assert!(start(&indiv_with_ka(ka), ONE_CPT_ORAL, &ETA).is_none(), "KA = {ka}: {what}");
    }
    // `η_V` also moving `CL` is not `V`'s own random effect.
    assert!(start(
        "CL = TVCL * exp(ETA_CL + ETA_V)\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)",
        ONE_CPT_ORAL,
        &ETA
    )
    .is_none());
    // The oral two-compartment twin has no measured mapping (#2095).
    assert!(start(
        &format!("{log_normal}\n  Q = 2 * TVCL\n  V2 = 5 * TVV"),
        "two_cpt_oral(cl=CL, v1=V, q=Q, v2=V2, ka=KA)",
        &ETA
    )
    .is_none());
    // `ka = k`: the twin is the mode itself. At η = 0, ka = 1 and k = TVCL/TVV = 0.1, so
    // `η_KA = ln 0.1` puts them together.
    assert!(start(&log_normal, ONE_CPT_ORAL, &[0.0, 0.0, 0.1f64.ln()]).is_none());
    assert!(start(&log_normal, ONE_CPT_ORAL, &[0.0, 0.0, 0.1f64.ln() + 0.01]).is_some());
    // A subject whose parameters move in time.
    let (m, _) = model(omega);
    let mut tv = subj.clone();
    tv.obs_covariates = TIMES
        .iter()
        .map(|_| std::collections::HashMap::from([("UNUSED".to_string(), 1.0)]))
        .collect();
    assert!(tv.has_tv_covariates());
    assert!(flip_flop_twin_start(&m, &tv, &m.default_params.theta, &ETA).is_none());
}

/// The defect the seed exists for, with the screen off: the cold solve stays trapped
/// without the seed and reaches the deeper mode with it, for both configurations and
/// every ID. One seed descent per cold solve, whatever the ID — it is deterministic.
#[test]
fn the_twin_seed_alone_carries_a_flip_flop_subject_to_the_deeper_mode() {
    for cfg in &CONFIGS {
        let (m, opts) = model(cfg.omega);
        for i in 1..=4 {
            let subj = flip_flop_subject(&format!("S{i}"), cfg);
            let off = solve_with(&m, &opts, &subj, 0, false, 1, None);
            assert!(
                (off.nll - cfg.trapped).abs() < 1e-4,
                "{}: premise, trapped without the seed: {}",
                cfg.name,
                off.nll
            );
            TWIN_SEEDS_RUN.with(|n| n.set(0));
            let on = solve_with(&m, &opts, &subj, 0, true, 1, None);
            assert_eq!(TWIN_SEEDS_RUN.with(|n| n.get()), 1, "{}", cfg.name);
            assert!(
                (on.nll - cfg.deeper).abs() < 1e-4,
                "{} S{i}: nll {} is not the deeper mode {}",
                cfg.name,
                on.nll,
                cfg.deeper
            );
            assert!(on.twin_moved && !on.screen_moved, "{}", cfg.name);
            assert!(on.converged, "{}: the deeper mode converged", cfg.name);
            // `inner_restarts = 0` turns the seed off with the rest of the multi-start,
            // and a warm start skips it.
            TWIN_SEEDS_RUN.with(|n| n.set(0));
            let none = solve_with(&m, &opts, &subj, 0, true, 0, None);
            let warm = solve_with(&m, &opts, &subj, 0, true, 1, Some(off.eta.as_slice()));
            assert_eq!(TWIN_SEEDS_RUN.with(|n| n.get()), 0, "{}", cfg.name);
            assert!(!none.twin_moved && !warm.twin_moved);
        }
    }
}

/// A unimodal subject is bit-identical with the seed on: its twin's descent comes back no
/// lower. The seed did run on each, so the identity is the acceptance gate's doing.
#[test]
fn the_twin_seed_leaves_a_unimodal_subject_bit_identical() {
    for cfg in &CONFIGS {
        let (m, opts) = model(cfg.omega);
        for subj in controls() {
            let off = solve_with(&m, &opts, &subj, 0, false, 1, None);
            TWIN_SEEDS_RUN.with(|n| n.set(0));
            let on = solve_with(&m, &opts, &subj, 0, true, 1, None);
            assert_eq!(TWIN_SEEDS_RUN.with(|n| n.get()), 1, "{} {}", cfg.name, subj.id);
            assert_eq!(bits(&on.eta), bits(&off.eta), "{} {}", cfg.name, subj.id);
            assert_eq!(on.nll.to_bits(), off.nll.to_bits(), "{} {}", cfg.name, subj.id);
            assert_eq!(on.converged, off.converged);
            assert!(!on.twin_moved, "{} {}", cfg.name, subj.id);
        }
    }
}

/// The differential pair: the same flip-flop subject on a model whose `KA` is not
/// log-normal on its own η takes no seed, and its solve is bit-identical to the seed off;
/// on the log-normal model the same subject does take one.
#[test]
fn a_ka_not_log_normal_on_its_own_eta_takes_no_twin_seed() {
    let cfg = &CONFIGS[0];
    let subj = flip_flop_subject("S1", cfg);
    let (proportional, opts) =
        model_with(cfg.omega, &indiv_with_ka("TVKA * (1 + ETA_KA)"), ONE_CPT_ORAL);
    let off = solve_with(&proportional, &opts, &subj, 0, false, 1, None);
    TWIN_SEEDS_RUN.with(|n| n.set(0));
    let on = solve_with(&proportional, &opts, &subj, 0, true, 1, None);
    assert_eq!(TWIN_SEEDS_RUN.with(|n| n.get()), 0, "no seed");
    assert_eq!(bits(&on.eta), bits(&off.eta));
    assert_eq!(on.nll.to_bits(), off.nll.to_bits());
    assert_eq!(on.converged, off.converged);
    assert!(!on.twin_moved);

    let (log_normal, opts) = model(cfg.omega);
    TWIN_SEEDS_RUN.with(|n| n.set(0));
    solve_with(&log_normal, &opts, &subj, 0, true, 1, None);
    assert_eq!(TWIN_SEEDS_RUN.with(|n| n.get()), 1, "straddle: the log-normal KA is seeded");
}

#[test]
fn the_stage_policy_carries_the_twin_seed() {
    let (m, opts) = model(CONFIGS[0].omega);
    assert!(opts.inner_twin_seed, "on by default");
    for on in [false, true] {
        let stage = FitOptions { inner_twin_seed: on, ..opts.clone() };
        assert_eq!(InnerSolvePolicy::for_stage(&stage, &m).twin_seed, on);
    }
    assert!(!InnerSolvePolicy::default().twin_seed, "the historical solve");
}

/// A dose into the central compartment has no flip-flop twin: it decays as `exp(-k·t)`
/// alone, and the twin would put `exp(-ka·t)` over `V·k/ka` in its place. A subject with
/// one takes no seed — through the helper and through the solve, which is then
/// bit-identical to the seed off — while a depot infusion, which is still convolved with
/// the oral kernel, does.
#[test]
fn a_dose_outside_the_depot_takes_no_twin_seed() {
    let cfg = &CONFIGS[0];
    let (m, opts) = model(cfg.omega);
    let theta = &m.default_params.theta;
    let depot = flip_flop_subject("S1", cfg);
    assert!(flip_flop_twin_start(&m, &depot, theta, &ETA).is_some(), "premise");

    let mut depot_infusion = depot.clone();
    depot_infusion.doses.push(DoseEvent::new(24.0, 50.0, 1, 25.0, false, 0.0));
    assert!(flip_flop_twin_start(&m, &depot_infusion, theta, &ETA).is_some());

    for (what, dose) in [
        ("central bolus", DoseEvent::new(24.0, 50.0, 2, 0.0, false, 0.0)),
        ("central infusion", DoseEvent::new(24.0, 50.0, 2, 25.0, false, 0.0)),
    ] {
        let mut mixed = depot.clone();
        mixed.doses.push(dose);
        assert!(flip_flop_twin_start(&m, &mixed, theta, &ETA).is_none(), "{what}");
        let off = solve_with(&m, &opts, &mixed, 0, false, 1, None);
        TWIN_SEEDS_RUN.with(|n| n.set(0));
        let on = solve_with(&m, &opts, &mixed, 0, true, 1, None);
        assert_eq!(TWIN_SEEDS_RUN.with(|n| n.get()), 0, "{what}: no seed");
        assert_eq!(bits(&on.eta), bits(&off.eta), "{what}");
        assert_eq!(on.nll.to_bits(), off.nll.to_bits(), "{what}");
        assert!(!on.twin_moved, "{what}");
    }
    // Straddle: the same subject without the central dose is seeded.
    TWIN_SEEDS_RUN.with(|n| n.set(0));
    solve_with(&m, &opts, &depot, 0, true, 1, None);
    assert_eq!(TWIN_SEEDS_RUN.with(|n| n.get()), 1);
}

/// The seed's start keeps only the concentration curve. A Form C readout of an amount
/// (`y = central`, which is `C·V`) and an `init(...)` amount that reads `V` both change at
/// the twin, so either takes no seed — through the helper and through the solve, which is
/// then bit-identical to the seed off. A depot init that reads nothing the twin moves is a
/// dose like any other and is still seeded.
#[test]
fn a_readout_or_init_that_moves_at_the_twin_takes_no_twin_seed() {
    let cfg = &CONFIGS[0];
    let subj = flip_flop_subject("S1", cfg);
    let indiv = "CL = TVCL * exp(ETA_CL)\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)";
    let with = |extra: &str| model_with(cfg.omega, indiv, &format!("{ONE_CPT_ORAL}\n{extra}"));

    let (kept, _) = with("[initial_conditions]\n  init(depot) = 5.0");
    let theta = &kept.default_params.theta;
    assert!(
        flip_flop_twin_start(&kept, &subj, theta, &ETA).is_some(),
        "straddle: a constant depot init is seeded"
    );
    for (what, extra) in [
        ("amount readout", "[scaling]\n  y = central"),
        ("init reading V", "[initial_conditions]\n  init(depot) = 0.5 * V"),
    ] {
        let (m, opts) = with(extra);
        let theta = &m.default_params.theta;
        assert!(flip_flop_twin_start(&m, &subj, theta, &ETA).is_none(), "{what}");
        let off = solve_with(&m, &opts, &subj, 0, false, 1, None);
        TWIN_SEEDS_RUN.with(|n| n.set(0));
        let on = solve_with(&m, &opts, &subj, 0, true, 1, None);
        assert_eq!(TWIN_SEEDS_RUN.with(|n| n.get()), 0, "{what}: no seed");
        assert_eq!(bits(&on.eta), bits(&off.eta), "{what}");
        assert_eq!(on.nll.to_bits(), off.nll.to_bits(), "{what}");
        assert!(!on.twin_moved, "{what}");
    }
}

/// One δ is read at the baseline covariates, so a subject whose PK moves along the curve
/// has no single twin. A covariate change carried only on an EVID=2 row or only on an
/// EVID=3/4 reset row (neither is seen by `has_tv_covariates`) takes no seed; the same
/// subject with the reset but no snapshot is still seeded.
#[test]
fn a_subject_with_per_event_pk_takes_no_twin_seed() {
    let cfg = &CONFIGS[0];
    let (m, opts) = model_with(
        cfg.omega,
        "CL = TVCL * exp(ETA_CL) * (WT / 70)\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)",
        ONE_CPT_ORAL,
    );
    let theta = &m.default_params.theta;
    let wt = |w: f64| std::collections::HashMap::from([("WT".to_string(), w)]);
    let mut base = flip_flop_subject("S1", cfg);
    base.covariates = wt(70.0);
    assert!(flip_flop_twin_start(&m, &base, theta, &ETA).is_some(), "premise");

    let mut reset = base.clone();
    reset.reset_times = vec![30.0];
    assert!(
        flip_flop_twin_start(&m, &reset, theta, &ETA).is_some(),
        "straddle: a reset with no snapshot is seeded"
    );
    let mut reset_cov = reset.clone();
    reset_cov.reset_covariates = vec![wt(140.0)];
    let mut pk_only = base.clone();
    pk_only.pk_only_times = vec![24.0];
    pk_only.pk_only_covariates = vec![wt(140.0)];
    for (what, subj) in [("EVID=2", &pk_only), ("EVID=3/4", &reset_cov)] {
        assert!(!subj.has_tv_covariates(), "{what}: premise");
        assert!(flip_flop_twin_start(&m, subj, theta, &ETA).is_none(), "{what}");
    }
    let off = solve_with(&m, &opts, &pk_only, 0, false, 1, None);
    TWIN_SEEDS_RUN.with(|n| n.set(0));
    let on = solve_with(&m, &opts, &pk_only, 0, true, 1, None);
    assert_eq!(TWIN_SEEDS_RUN.with(|n| n.get()), 0, "no seed");
    assert_eq!(bits(&on.eta), bits(&off.eta));
    assert_eq!(on.nll.to_bits(), off.nll.to_bits());
    assert!(!on.twin_moved);
}

/// A FREM covariate pseudo-observation predicts `TVV + ETA_V` directly, so the twin's
/// shift of `η_V` moves it while the concentration curve stays put: a FREM model takes no
/// seed, through the helper and through the solve, which is then bit-identical to the
/// seed off. The same model and subject without the FREM mapping are seeded.
#[test]
fn a_frem_model_takes_no_twin_seed() {
    let cfg = &CONFIGS[0];
    let (plain, opts) = model(cfg.omega);
    let theta = &plain.default_params.theta;
    let mut subj = flip_flop_subject("S1", cfg);
    let n = subj.obs_times.len();
    subj.fremtype = vec![0; n];
    subj.obs_times.push(subj.obs_times[n - 1] + 1.0);
    subj.observations.push(cfg.v);
    subj.obs_cmts.push(1);
    subj.cens.push(0);
    subj.occasions.push(1);
    subj.fremtype.push(100);
    assert!(
        flip_flop_twin_start(&plain, &subj, theta, &ETA).is_some(),
        "straddle: without FREM the subject is seeded"
    );

    let (mut frem, _) = model(cfg.omega);
    // FREMTYPE 100 -> TVV + ETA_V.
    frem.frem_config = Some(crate::types::FremConfig {
        fremtype_to_indices: std::collections::HashMap::from([(100u16, (1usize, 1usize))]),
        covariate_sigma_index: 0,
    });
    assert!(flip_flop_twin_start(&frem, &subj, theta, &ETA).is_none());
    let off = solve_with(&frem, &opts, &subj, 0, false, 1, None);
    TWIN_SEEDS_RUN.with(|n| n.set(0));
    let on = solve_with(&frem, &opts, &subj, 0, true, 1, None);
    assert_eq!(TWIN_SEEDS_RUN.with(|n| n.get()), 0, "no seed");
    assert_eq!(bits(&on.eta), bits(&off.eta));
    assert_eq!(on.nll.to_bits(), off.nll.to_bits());
    assert!(!on.twin_moved);
}

/// A non-Gaussian endpoint's expression can read `KA` (here a binary logit), which the
/// twin moves while keeping the concentration curve: such a model takes no seed.
#[cfg(feature = "survival")]
#[test]
fn a_non_gaussian_endpoint_takes_no_twin_seed() {
    let cfg = &CONFIGS[0];
    let subj = flip_flop_subject("S1", cfg);
    let indiv = "CL = TVCL * exp(ETA_CL)\n  V  = TVV  * exp(ETA_V)\n  KA = TVKA * exp(ETA_KA)";
    let (m, _) = model_with(
        cfg.omega,
        indiv,
        &format!("{ONE_CPT_ORAL}\n[binary_model]\n  cmt   = 3\n  logit = log(KA)"),
    );
    assert!(!m.endpoints.is_empty(), "premise");
    let theta = &m.default_params.theta;
    assert!(flip_flop_twin_start(&m, &subj, theta, &ETA).is_none());
    let (plain, _) = model(cfg.omega);
    assert!(
        flip_flop_twin_start(&plain, &subj, theta, &ETA).is_some(),
        "straddle: without the endpoint the subject is seeded"
    );
}

/// The multi-start block a #2589 sweep isolates: each is the only thing that differs
/// between the cell's `off` and `on` solves.
#[derive(Clone, Copy, Debug)]
enum Swap {
    Twin,
    Screen,
    Axis,
}

/// The flip-flop subject `id` of configuration 1 and both controls; for the axis scan each
/// carries a per-row covariate the model never reads, so it scans every coordinate
/// (`has_tv_covariates`), as in [`an_axis_seed_that_stopped_short_is_not_reported_converged`].
fn fallback_sweep_subjects(site: Swap) -> Vec<Subject> {
    let mut subjects: Vec<Subject> =
        ["S1", "S2", "S3", "S4"].iter().map(|id| flip_flop_subject(id, &CONFIGS[0])).collect();
    subjects.extend(controls());
    if matches!(site, Swap::Axis) {
        for s in &mut subjects {
            s.obs_covariates = TIMES
                .iter()
                .map(|_| std::collections::HashMap::from([("UNUSED".to_string(), 1.0)]))
                .collect();
            assert!(s.has_tv_covariates());
        }
    }
    subjects
}

/// #2589: sweeps `inner_maxiter` × `inner_tol` × subject under `inner_optimizer = mode`,
/// solving each cell with `site`'s block off and on, and asserts on every cell whose `off`
/// solve returned a fallback point that `used_fallback` describes the point `on` returns:
///
/// * the block's candidate **replaced** it → `!on.used_fallback`;
/// * the block ran and **kept** it (bit-identical η) → `on.used_fallback` still set.
///
/// On every cell `used_fallback` and `nm_polished` are never both set. Returns the number
/// of (replaced, kept) cells, so a caller can require each side non-empty. A kept cell
/// must show the block ran (its test counters), or it would control nothing.
///
/// Both sides key on `off.used_fallback`. Under a seeded policy the `on` result can come
/// from the other Hessian metric's solve (`find_ebe_impl`), whose own incumbent may not have
/// been a fallback, so the replaced count can include such cells; they still assert the
/// flag describes the returned point (#2594 review r1, row 4).
fn sweep_fallback_flag(site: Swap, mode: crate::types::InnerOptimizer) -> SweepCounts {
    let cfg = &CONFIGS[0];
    let (m, opts) = model(cfg.omega);
    let _armed = arm_inner_settings(InnerSettings { mode, warm: false });
    let (mut replaced, mut kept) = (0, 0);
    let mut nm = (0, 0, 0);
    for subj in fallback_sweep_subjects(site) {
        for tol in [1e-5, 1e-3, 1e-2, 1e-1] {
            for max_iter in 1..=30 {
                let o = FitOptions { inner_maxiter: max_iter, inner_tol: tol, ..opts.clone() };
                let off = match site {
                    Swap::Twin => solve_with(&m, &o, &subj, 0, false, 1, None),
                    Swap::Screen => solve(&m, &o, &subj, 0, 1, None),
                    Swap::Axis => solve(&m, &o, &subj, 0, 0, None),
                };
                // Counted over the `on` solve alone, so a kept cell can show its block ran.
                EBE_MULTISTARTS_STARTED.with(|n| n.set(0));
                TWIN_SEEDS_RUN.with(|n| n.set(0));
                AXIS_SWAPS.with(|n| n.set(0));
                let on = match site {
                    Swap::Twin => solve_with(&m, &o, &subj, 0, true, 1, None),
                    Swap::Screen => solve(&m, &o, &subj, 100, 1, None),
                    Swap::Axis => solve(&m, &o, &subj, 0, 1, None),
                };
                // The screen and a scan-all subject's axis seeds run whenever the multi-start
                // does; the twin seed can decline, so it has its own counter.
                let block_ran = EBE_MULTISTARTS_STARTED.with(|n| n.get()) > 0
                    && (!matches!(site, Swap::Twin) || TWIN_SEEDS_RUN.with(|n| n.get()) > 0);
                let what = format!(
                    "{site:?} {mode:?} {} inner_tol = {tol}, inner_maxiter = {max_iter}",
                    subj.id
                );
                for r in [&off, &on] {
                    assert!(!(r.used_fallback && r.nm_polished), "{what}: both flags set");
                }
                let moved = match site {
                    Swap::Twin => on.twin_moved,
                    Swap::Screen => on.screen_moved,
                    Swap::Axis => bits(&on.eta) != bits(&off.eta),
                };
                // In twin and screen cells the axis scan runs after the block (`restarts = 1`)
                // and may replace its point; the block's stops cannot explain that point, so
                // such a cell is the axis site's, which the Axis sweep checks (#2598 review r1,
                // row 1).
                let axis_last = !matches!(site, Swap::Axis) && AXIS_SWAPS.with(|n| n.get()) > 0;
                if axis_last {
                    nm.2 += 1;
                }
                if moved && !axis_last && matches!(mode, crate::types::InnerOptimizer::NelderMead) {
                    // #2588: the replacing point's `nm_polished` is its own candidate's,
                    // whatever the incumbent's was.
                    let stops = candidate_nm_stops(site, &m, &o, &subj, &off);
                    let as_given = stops.iter().any(|s| *s == bits(&on.eta));
                    assert_eq!(
                        on.nm_polished,
                        on.converged && !as_given,
                        "{what}: converged {} and the returned η {} a candidate's NM stop",
                        on.converged,
                        if as_given { "is" } else { "is not" }
                    );
                    if on.nm_polished {
                        nm.0 += 1;
                    } else if on.converged {
                        nm.1 += 1;
                    }
                }
                if !off.used_fallback {
                    continue;
                }
                // Nothing but the block under test may differ: in the twin and screen cells
                // the axis scan runs on both sides, so an unmoved block must leave η as is.
                assert!(
                    !matches!(site, Swap::Twin | Swap::Screen)
                        || moved
                        || bits(&on.eta) == bits(&off.eta),
                    "{what}: η changed though the block did not move it"
                );
                if moved {
                    assert!(
                        !on.used_fallback,
                        "{what}: a candidate replaced the fallback point (nll {:.6} < {:.6}) \
                         but the flag stayed set",
                        on.nll, off.nll
                    );
                    replaced += 1;
                } else {
                    assert!(
                        block_ran,
                        "{what}: kept, but the block never ran, so the cell is no control"
                    );
                    assert!(
                        on.used_fallback,
                        "{what}: the block kept the fallback point but cleared the flag"
                    );
                    kept += 1;
                }
            }
        }
    }
    eprintln!(
        "{site:?} {mode:?}: {replaced} replaced, {kept} kept; NM swaps {} moved, {} as given; \
         {} cells the axis scan had last",
        nm.0, nm.1, nm.2
    );
    SweepCounts { replaced, kept, nm_moved: nm.0, nm_as_given: nm.1 }
}

/// What [`sweep_fallback_flag`] saw: the fallback cells it replaced and kept, and under
/// `nelder_mead` the swaps whose candidate the certificate moved or left as NM stopped.
struct SweepCounts {
    replaced: usize,
    kept: usize,
    nm_moved: usize,
    nm_as_given: usize,
}

/// The raw Nelder–Mead stops (bits) of every candidate `site`'s block descends from in the
/// cell `o`: under `nelder_mead` each candidate is `nelder_mead_minimize` from its start on
/// the individual objective, then certified, so a converged returned η that is none of
/// these stops is one the certificate moved. `off` is the cell's solve without the block.
fn candidate_nm_stops(
    site: Swap, m: &CompiledModel, o: &FitOptions, subj: &Subject, off: &EbeResult,
) -> Vec<Vec<u64>> {
    use crate::stats::likelihood::individual_nll;
    let p = &m.default_params;
    let obj = |x: &[f64]| individual_nll(m, subj, &p.theta, x, &p.omega, &p.sigma.values);
    let starts: Vec<Vec<f64>> = match site {
        // The twin of the incumbent before the multi-start, i.e. the `inner_restarts = 0`
        // solve's η.
        Swap::Twin => {
            let base = solve(m, o, subj, 0, 0, None);
            flip_flop_twin_start(m, subj, &p.theta, base.eta.as_slice()).into_iter().collect()
        }
        // Every start the walk may descend from: a walk whose descents never end finitely
        // runs `SCREEN_MAX_DESCENTS` spread starts, a superset of any real walk's.
        Swap::Screen => {
            let mut starts = Vec::new();
            let pool = screen_pool(&obj, &p.omega, m.n_eta, 100, &subj.id);
            screen_walk(pool, &p.omega, |e| {
                starts.push(e);
                None
            });
            starts
        }
        // `off` is the `inner_restarts = 0` solve; one restart seeds `±2·sd` on every
        // coordinate of a scan-all subject.
        Swap::Axis => (0..m.n_eta)
            .flat_map(|i| {
                let step = 2.0 * p.omega.matrix[(i, i)].sqrt();
                [-step, step].map(|k| {
                    let mut s = off.eta.as_slice().to_vec();
                    s[i] = k;
                    s
                })
            })
            .collect(),
    };
    assert!(!starts.is_empty(), "{site:?}: no candidate start");
    starts
        .into_iter()
        .map(|mut x| {
            nelder_mead_minimize(&obj, &mut x, m.n_eta, o.inner_maxiter, o.inner_tol);
            x.iter().map(|v| v.to_bits()).collect()
        })
        .collect()
}

/// Both sides of the sweep, under the default optimizer and under `nelder_mead`.
fn check_fallback_sweep(site: Swap) {
    for mode in [crate::types::InnerOptimizer::Auto, crate::types::InnerOptimizer::NelderMead] {
        let c = sweep_fallback_flag(site, mode);
        assert!(
            c.replaced > 0 && c.kept > 0,
            "{site:?} {mode:?}: no straddle ({} replaced, {} kept)",
            c.replaced,
            c.kept
        );
        if matches!(mode, crate::types::InnerOptimizer::NelderMead) {
            // #2588: both sides of the oracle. Without a moved swap it could not see the
            // `NmMoved` exit dropped; without an as-given one, an incumbent's `NmMoved` kept
            // over an as-given candidate (#2598 review r1, row 2). The as-given swaps need a
            // loose `inner_tol`, where NM's own stop is already a mode: measured 132 / 12 / 2
            // (twin / screen / axis, macOS arm64), the axis ones only at `1e-2`.
            assert!(
                c.nm_moved > 0 && c.nm_as_given > 0,
                "{site:?}: no straddle ({} moved, {} as given)",
                c.nm_moved,
                c.nm_as_given
            );
        }
    }
}

/// #2589, the twin-seed swap: a twin descent that replaces a fallback point clears
/// `used_fallback`.
#[test]
fn a_twin_seed_that_replaces_a_fallback_point_clears_the_flag() {
    check_fallback_sweep(Swap::Twin);
}

/// #2589, the Sobol screen's swap.
#[test]
fn a_screen_descent_that_replaces_a_fallback_point_clears_the_flag() {
    check_fallback_sweep(Swap::Screen);
}

/// #2589, the axis scan's swap.
#[test]
fn an_axis_seed_that_replaces_a_fallback_point_clears_the_flag() {
    check_fallback_sweep(Swap::Axis);
}

/// #2601: the multi-start profile counts, on each solve that enters the multi-start, which of
/// its three searches moved the EBE. One fixture per search, each the configuration on which
/// that search alone carries the subject to the deeper mode, plus the unimodal controls, on
/// which the multi-start runs and nothing moves. A search that stops reporting reddens its
/// own row, and one reporting a move it did not make reddens the controls' or another row's.
#[test]
fn the_multistart_profile_counts_which_search_moved_the_ebe() {
    let cfg = &CONFIGS[0];
    let (m, opts) = model(cfg.omega);
    let mut axis_subject = flip_flop_subject("S1", cfg);
    axis_subject.obs_covariates = TIMES
        .iter()
        .map(|_| std::collections::HashMap::from([("UNUSED".to_string(), 1.0)]))
        .collect();
    // (label, subject, screen, twin seed, expected [twin, screen, axis] moved)
    let rows: Vec<(&str, Subject, usize, bool, [bool; 3])> = vec![
        ("twin", flip_flop_subject("S1", cfg), 0, true, [true, false, false]),
        ("screen", flip_flop_subject("S1", cfg), 100, false, [false, true, false]),
        ("axis", axis_subject, 0, false, [false, false, true]),
        ("control a", controls()[0].clone(), 100, true, [false; 3]),
        ("control b", controls()[1].clone(), 100, true, [false; 3]),
    ];
    for (what, subj, screen, twin, moved) in rows {
        let started0 = EBE_MULTISTARTS_STARTED.with(|n| n.get());
        let moves0 = MULTISTART_MOVES.with(|n| n.get());
        let run0 = MULTISTART_PROFILE.run.load(std::sync::atomic::Ordering::Relaxed);
        let r = solve_with(&m, &opts, &subj, screen, twin, 1, None);
        let started = EBE_MULTISTARTS_STARTED.with(|n| n.get()) - started0;
        let moves = MULTISTART_MOVES.with(|n| n.get());
        let delta: Vec<usize> = (0..3).map(|k| moves[k] - moves0[k]).collect();
        assert!(started > 0, "{what}: premise, the solve entered the multi-start");
        // The process-wide counter sees at least this thread's multi-starts.
        assert!(
            MULTISTART_PROFILE.run.load(std::sync::atomic::Ordering::Relaxed) - run0
                >= started as u64,
            "{what}: every multi-start is counted"
        );
        for (k, name) in ["twin seed", "screen", "axis scan"].iter().enumerate() {
            assert_eq!(
                delta[k] > 0,
                moved[k],
                "{what}: {name} moves counted {} over {started} multi-starts",
                delta[k]
            );
            // A move is counted at most once per multi-start.
            assert!(delta[k] <= started, "{what}: {name}");
        }
        if moved.iter().any(|&b| b) {
            assert!(
                (r.nll - cfg.deeper).abs() < 1e-4,
                "{what}: premise, the search reached the deeper mode ({})",
                r.nll
            );
        }
    }
    let line = MULTISTART_PROFILE.report_line().expect("multi-starts ran");
    // `profile_report` prints exactly what `profile_report_lines` returns; the multi-start
    // line is among them once a multi-start has run (the counters are process-wide, so
    // another test's later solves can only append to the counts, not remove the line).
    assert!(
        profile_report_lines().iter().any(|l| l.starts_with("[profile] inner multi-start: ")),
        "the report carries the multi-start line"
    );
    assert!(
        line.starts_with("[profile] inner multi-start: ")
            && line.contains(" run; moved the EBE by twin seed ")
            && line.contains(", screen ")
            && line.contains(", axis scan "),
        "{line}"
    );
}

/// `profile_report` writes nothing unless `FERX_PROFILE=1`, and then exactly the report
/// lines, one per line — the inner-solve attribution included once an inner solve has
/// been counted (#2601).
#[test]
fn the_profile_report_writes_its_lines_only_when_enabled() {
    use std::sync::atomic::Ordering::Relaxed;
    // The inner-solve counters only advance under `FERX_PROFILE=1`; bump them directly so
    // the attribution line is live. Process-wide and only ever added to, so another test
    // can at most raise the counts this one reads.
    PROFILE_INNER_SOLVES.fetch_add(1, Relaxed);
    PROFILE_INNER_ANALYTIC_GRAD.fetch_add(1, Relaxed);

    let mut off = Vec::new();
    write_profile_report(false, &mut off);
    assert!(off.is_empty(), "disabled report wrote {off:?}");

    let mut on = Vec::new();
    write_profile_report(true, &mut on);
    let text = String::from_utf8(on).expect("utf-8 report");
    let inner = text
        .lines()
        .find(|l| l.starts_with("[profile] inner: "))
        .unwrap_or_else(|| panic!("no inner-solve line in {text:?}"));
    assert!(
        inner.contains(" EBE solves; ")
            && inner.contains(" analytic-grad steps, ")
            && inner.contains(" FD-fallback steps (")
            && inner.ends_with("% fallback)"),
        "{inner}"
    );
    assert!(text.ends_with('\n'), "each line is terminated: {text:?}");
}

/// #2863: a screen large enough to put its lowest draws around one mode spreads its starts
/// instead of descending from that mode three times. Dies when the starts are the plain lowest.
#[test]
fn a_large_screen_spreads_its_starts_out_of_one_mode() {
    let omega = diag_omega(&[0.04, 0.1, 1.0]);
    let zero = [0.0; 3];
    let near = |e: &[f64]| omega_distance(e, &zero, &omega);
    let got = screen_starts(&near, &omega, 3, 2000, "S1");
    assert_eq!(got.len(), SCREEN_TOP_K);
    for (i, a) in got.iter().enumerate() {
        for b in &got[i + 1..] {
            assert!(omega_distance(a, b, &omega) > SCREEN_MIN_OMEGA_DIST, "{a:?} {b:?}");
        }
    }
    // The plain three lowest crowd: the fixture must be one the spread changes.
    use crate::estimation::importance_sampling::{inv_normal_cdf, sobol_uniforms};
    let mut all: Vec<Vec<f64>> = sobol_uniforms(3, 2000, screen_seed("S1"))
        .into_iter()
        .map(|u| {
            let z = DVector::from_iterator(3, u.iter().map(|&ui| 2.0 * inv_normal_cdf(ui)));
            (&omega.chol * z).iter().copied().collect()
        })
        .collect();
    all.sort_by(|a, b| near(a).total_cmp(&near(b)));
    assert!(omega_distance(&all[0], &all[1], &omega) <= SCREEN_MIN_OMEGA_DIST);
    assert_eq!(got, spread(&all, &omega));
}

/// Runs [`screen_walk`] over a 1-D pool `0, 0.6, 1.2, …` (32 points, each farther than
/// `SCREEN_MIN_OMEGA_DIST` from every other under Ω = 1, so every point is a start) with
/// `end` as the descent, and returns `(start, end)` of every descent run.
fn walk_1d(end: impl Fn(f64) -> Option<f64>) -> Vec<(f64, Option<f64>)> {
    let omega = diag_omega(&[1.0]);
    let pool: Vec<Vec<f64>> = (0..SCREEN_POOL).map(|i| vec![0.6 * i as f64]).collect();
    let mut starts = Vec::new();
    let ends = screen_walk(pool, &omega, |e| {
        starts.push(e[0]);
        end(e[0]).map(|x| (vec![x], InnerExit::Converged, 0.0))
    });
    assert_eq!(starts.len(), ends.len(), "one descent per start");
    starts.into_iter().zip(ends.into_iter().map(|d| d.map(|(e, _, _)| e[0]))).collect()
}

/// #3178: one mode's basin is wider than the start spacing, so the first three starts all
/// reconverge to it. The walk keeps descending until three end points lie apart, and so
/// reaches the modes at 5 and 10 that the plain top three never would. Dies when the walk
/// stops after `SCREEN_TOP_K` descents (the #3024 rule).
#[test]
fn the_screen_walk_descends_past_starts_that_reconverge_to_one_mode() {
    let got = walk_1d(|x| {
        Some(if x < 1.5 {
            0.0
        } else if x < 2.5 {
            5.0
        } else {
            10.0
        })
    });
    let ends: Vec<f64> = got.iter().map(|(_, e)| e.unwrap()).collect();
    // The straddle: the first `SCREEN_TOP_K` descents find only the one mode.
    assert!(ends[..SCREEN_TOP_K].iter().all(|&e| e == 0.0), "{got:?}");
    assert_eq!(ends, [0.0, 0.0, 0.0, 5.0, 5.0, 10.0], "{got:?}");
}

/// An end point counts as new only when it is far from *every* earlier one: 0.2 is far from
/// 5 but within `SCREEN_MIN_OMEGA_DIST` of 0, so the walk runs a fourth descent.
#[test]
fn a_screen_end_point_is_new_only_when_far_from_every_earlier_one() {
    let modes = [0.0, 5.0, 0.2, 10.0, 20.0];
    let got = walk_1d(|x| Some(modes[(x / 0.6).round() as usize % modes.len()]));
    let ends: Vec<f64> = got.iter().map(|(_, e)| e.unwrap()).collect();
    assert_eq!(ends, [0.0, 5.0, 0.2, 10.0], "{got:?}");
}

/// A unimodal subject, or one whose descents all fail, pays the cap and no more: the first
/// `SCREEN_MAX_DESCENTS` starts of a pool that has more. A descent that is not finite counts
/// toward the cap but is no end point.
#[test]
fn the_screen_walk_stops_at_the_descent_cap() {
    let want: Vec<f64> = (0..SCREEN_MAX_DESCENTS).map(|i| 0.6 * i as f64).collect();
    assert!(SCREEN_MAX_DESCENTS < SCREEN_POOL, "the pool must hold more starts than the cap");
    for (name, got) in [("unimodal", walk_1d(|_| Some(0.0))), ("not finite", walk_1d(|_| None))] {
        let starts: Vec<f64> = got.iter().map(|(s, _)| *s).collect();
        assert_eq!(starts, want, "{name}");
    }
    // A non-finite descent is no end point: two finite modes among failures are not three.
    let got = walk_1d(|x| {
        if x == 0.0 {
            Some(0.0)
        } else if x == 0.6 {
            Some(5.0)
        } else {
            None
        }
    });
    assert_eq!(got.len(), SCREEN_MAX_DESCENTS);
}

/// #3178, on the subject that showed it: ID 5 of `data/two_cpt_oral_cov.csv` under the #2863
/// model, at the parameters where that fit with `inner_screen = 4000` stopped (`RUN8_AT_4000`).
/// The subject has two modes, objective −12.3491 at `η ≈ (−0.18, −0.09, 0.00)`, which a cold
/// solve without the screen reaches, and −12.6475 at `η ≈ (−0.16, −1.46, −1.36)`. Every screen
/// size reaches the lower one. Measured (macOS arm64): with the walk cut at three descents,
/// `inner_screen` 100, 4000 and 8000 stay at −12.3491; at eight, none does. The two modes'
/// objectives at the four sizes that reach them agree to 3e-14.
#[test]
fn every_screen_size_reaches_the_lower_mode_of_the_2863_subject() {
    const UPPER: f64 = -12.349077976731653;
    const LOWER: f64 = -12.647459797255657;
    let parsed = parse_full_model(RUN8_AT_4000).expect("the #2863 model parses");
    let (m, opts) = (parsed.model, parsed.fit_options);
    let pop = crate::io::datareader::read_nonmem_csv(
        std::path::Path::new("data/two_cpt_oral_cov.csv"),
        None,
        None,
    )
    .expect("the #2863 data reads");
    let subj = pop.subjects.iter().find(|s| s.id == "5").expect("subject 5");
    // The straddle: without the screen the cold solve stays in the upper mode.
    let off = solve(&m, &opts, subj, 0, 20, None);
    assert!((off.nll - UPPER).abs() < 1e-9, "inner_screen = 0: nll {}", off.nll);
    for n in [100, 400, 1000, 2000, 4000, 8000, 16000] {
        let on = solve(&m, &opts, subj, n, 20, None);
        assert!(
            (on.nll - LOWER).abs() < 1e-9,
            "inner_screen = {n}: nll {} is not the lower mode {LOWER} (upper {UPPER})",
            on.nll
        );
        assert!(on.screen_moved, "inner_screen = {n}: the screen moved the EBE");
    }
}

/// The #2863 model (`run8.ferx`) at the estimates its fit with `inner_restarts = 20`,
/// `inner_screen = 4000` ended at, the covariate medians resolved and their exponents fixed.
const RUN8_AT_4000: &str = "[parameters]
  theta TVCL(4.519038, 0.1, 100.0)
  theta TVV(48.100578, 1.0, 500.0)
  theta TVKA(1.274929, 0.01, 10.0)
  omega ETA_CL ~ 0.114054
  omega ETA_V  ~ 0.169999
  omega ETA_KA ~ 0.324062
  sigma PROP_ERR ~ 0.059464 (sd)
  theta TVQ(9.137990, 0.0, 1000000.0)
  theta TVV2(91.621721, 0.0, 1000000.0)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)
  Q = TVQ
  V2 = TVV2
[structural_model]
  pk two_cpt_oral(cl=CL, v1=V, q=Q, v2=V2, ka=KA)
[covariates]
  WT   continuous
  CRCL continuous
[error_model]
  DV ~ proportional(PROP_ERR)
[fit_options]
  method     = focei
  inner_restarts = 20
[covariate_model]
  CL ~ WT power(center = 70.85, fix = 0.821439)
  CL ~ CRCL power(center = 82.9, fix = 0.571117)
";
