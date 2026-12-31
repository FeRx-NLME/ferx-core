use super::*;
use crate::estimation::inner_optimizer::{
    run_inner_loop_warm, run_inner_loop_warm_seeded, InnerHessianSeed,
};
use crate::parser::model_parser::parse_model_string;

fn fixture(iov: bool, mixed_fallback: bool) -> (CompiledModel, Population) {
    let kappa = if iov { "kappa KAPPA_CL ~ 0.03" } else { "" };
    let cl = if iov { "TVCL * exp(ETA_CL + KAPPA_CL)" } else { "TVCL * exp(ETA_CL)" };
    let model = parse_model_string(&format!(
        "[parameters]\n theta TVCL(5, 0.1, 50)\n theta TVV(50, 5, 500)\n omega ETA_CL ~ 0.04\n {kappa}\n sigma PROP ~ 0.01\n[individual_parameters]\n CL = {cl}\n V = TVV\n F = 0.7\n ALAG = 0.3\n[structural_model]\n pk one_cpt_iv(cl=CL, v=V, f=F, lagtime=ALAG)\n[error_model]\n DV ~ proportional(PROP)"
    )).unwrap();
    let mut pop = make_population(3);
    for (i, s) in pop.subjects.iter_mut().enumerate() {
        s.id = (i + 1).to_string();
        s.observations = s
            .obs_times
            .iter()
            .enumerate()
            .map(|(j, &t)| 1.4 * (-0.1 * t).exp() * (0.92 + 0.04 * (i + j) as f64))
            .collect();
        if iov {
            s.occasions = vec![1, 1, 2];
            s.doses.push(DoseEvent::new(6.0, 100.0, 1, 0.0, false, 0.0));
            s.dose_occasions.push(2);
        }
    }
    if mixed_fallback {
        // One subject the adjoint declines while the others stay exact: per-record
        // covariate snapshots (constant, so predictions are unchanged) route it to the
        // event walk, and every plan of it fails (`kernel_jit::fail_plans_of`; no
        // regular-path shape declines since #2786).
        let s0 = &mut pop.subjects[0];
        s0.doses[0] = DoseEvent::new(0.0, 100.0, 1, 25.0, true, 24.0);
        let snap: std::collections::HashMap<String, f64> = [("WT".to_string(), 70.0)].into();
        s0.dose_covariates = vec![snap.clone(); s0.doses.len()];
        s0.obs_covariates = vec![snap; s0.obs_times.len()];
        crate::parser::model_parser::rhs_regcode::kernel_jit::fail_plans_of(s0);
    }
    (model, pop)
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn fused_inner_and_marginal_match_separate_passes() {
    for iov in [false, true] {
        let (model, pop) = fixture(iov, false);
        let params = &model.default_params;
        for interaction in [false, true] {
            let opts = FitOptions {
                interaction,
                inner_maxiter: 4,
                min_obs_for_convergence_check: 4,
                ..Default::default()
            };
            let mu = compute_mu_k(&model, &params.theta, true);
            for width in [1, 3] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(width)
                    .stack_size(crate::FIT_RAYON_STACK_SIZE)
                    .build()
                    .unwrap();
                pool.install(|| {
                    // The fused pass runs the stage's BFGS seed (#1389); the separate
                    // reference must run the same one, so what is compared is fusion alone.
                    let seed = InnerHessianSeed::for_options(&opts);
                    let reference = run_inner_loop_warm_seeded(
                        &model,
                        &pop,
                        params,
                        4,
                        opts.inner_tol,
                        None,
                        Some(&mu),
                        4,
                        opts.inner_restarts,
                        seed,
                        &opts,
                        PrevEtas::Placeholder,
                    );
                    for warm in [None, Some(reference.0.as_slice())] {
                        let separate = run_inner_loop_warm_seeded(
                            &model,
                            &pop,
                            params,
                            4,
                            opts.inner_tol,
                            warm,
                            Some(&mu),
                            4,
                            opts.inner_restarts,
                            seed,
                            &opts,
                            PrevEtas::Placeholder,
                        );
                        let expected_nll = if iov {
                            crate::stats::likelihood::foce_population_nll_iov(
                                &model,
                                &pop,
                                &params.theta,
                                &separate.0,
                                &separate.1,
                                &separate.3,
                                &params.omega,
                                params.omega_iov.as_ref().unwrap(),
                                &params.sigma.values,
                                interaction,
                            )
                        } else {
                            crate::stats::likelihood::foce_population_nll(
                                &model,
                                &pop,
                                &params.theta,
                                &separate.0,
                                &separate.1,
                                &params.omega,
                                &params.sigma.values,
                                &params.residual_correlations,
                                interaction,
                            )
                        };
                        let fused = run_inner_loop_and_nll(
                            &model,
                            &pop,
                            params,
                            &opts,
                            warm,
                            PrevEtas::Placeholder,
                            Some(&mu),
                            None,
                            None,
                        );
                        assert_eq!(expected_nll.to_bits(), fused.4.to_bits());
                        for (a, b) in separate.0.iter().zip(&fused.0) {
                            assert_eq!(bits(a.as_slice()), bits(b.as_slice()));
                        }
                        for (a, b) in separate.1.iter().zip(&fused.1) {
                            assert_eq!(bits(a.as_slice()), bits(b.as_slice()));
                        }
                        assert_eq!(separate.3, fused.3);
                        assert_eq!(separate.2.n_unconverged, fused.2.n_unconverged);
                        // The production fused FOCE/FOCEI path may certify an exhausted
                        // analytical BFGS point as stationary and skip the cold fallback.
                        // The strict standalone pass still runs it; the bit-identical EBEs,
                        // Hessians, and NLL above prove that skipping it is transparent.
                        assert!(fused.2.n_fallback <= separate.2.n_fallback);
                        assert_eq!(separate.2.n_start_rejected, fused.2.n_start_rejected);
                    }
                });
            }
        }
    }
}

#[test]
fn fused_dispatch_keeps_laplace_and_agq_objectives() {
    let (model, pop) = fixture(false, false);
    let params = &model.default_params;
    for (method, n_agq) in [(EstimationMethod::Laplace, 1), (EstimationMethod::FoceI, 3)] {
        let opts = FitOptions { method, n_agq, inner_maxiter: 3, ..Default::default() };
        // Same seed as the fused pass (exact for one-node Laplace, Gauss–Newton for AGQ), so
        // the comparison isolates the fused dispatch — including, for Laplace, the reuse of
        // the retained terminal Hessian against `pop_nll_opts`'s from-scratch anchor.
        let separate = run_inner_loop_warm_seeded(
            &model,
            &pop,
            params,
            3,
            opts.inner_tol,
            None,
            None,
            opts.min_obs_for_convergence_check as usize,
            opts.inner_restarts,
            InnerHessianSeed::for_options(&opts),
            &opts,
            PrevEtas::Placeholder,
        );
        let expected =
            pop_nll_opts(&model, &pop, params, &separate.0, &separate.1, &separate.3, &opts);
        let fused = run_inner_loop_and_nll(
            &model,
            &pop,
            params,
            &opts,
            None,
            PrevEtas::Placeholder,
            None,
            None,
            None,
        );
        assert_eq!(expected.to_bits(), fused.4.to_bits());
    }
}

#[test]
fn fused_gradient_preserves_analytic_and_subject_fallback_results() {
    for iov in [false, true] {
        for mixed in [false, true] {
            let (model, pop) = fixture(iov, mixed);
            let params = &model.default_params;
            let x = pack_params(params);
            let bounds = compute_bounds(params);
            for interaction in [false, true] {
                let opts = FitOptions { interaction, inner_maxiter: 4, ..Default::default() };
                let (etas, hms, _, kappas) =
                    run_inner_loop_warm(&model, &pop, params, 4, opts.inner_tol, None, None, 0, 0);
                let per_subject = if iov {
                    crate::estimation::sens_outer_gradient::per_subject_packed_gradients_iov(
                        &model,
                        &pop,
                        params,
                        &x,
                        &etas,
                        &kappas,
                        interaction,
                    )
                } else {
                    crate::estimation::sens_outer_gradient::per_subject_packed_gradients(
                        &model,
                        &pop,
                        params,
                        &x,
                        &etas,
                        interaction,
                        None,
                    )
                };
                if mixed {
                    assert!(per_subject[0].is_none(), "infusion must exercise FD fallback");
                    assert!(per_subject[1].is_some(), "bolus must keep analytic gradient");
                }
                let mut expected = vec![0.0; x.len()];
                for (i, g) in per_subject.clone().into_iter().enumerate() {
                    let g = match g {
                        Some(g) if g.iter().all(|v| v.is_finite()) => g,
                        // Warm at the subject's joint mode, κ̂ included (#2261).
                        _ if iov => subject_reconverged_fd_gradient(
                            &x,
                            params,
                            &model,
                            &pop.subjects[i],
                            &joint_warm_start(&etas[i], &kappas[i]),
                            &bounds,
                            &opts,
                        ),
                        // The production dispatch: reconverged for a structural decline
                        // (#1536), exact at the re-solved EBE otherwise.
                        _ => {
                            non_iov_declined_salvage(
                                is_structural_decline(
                                    &model,
                                    &pop.subjects[i],
                                    params,
                                    etas[i].as_slice(),
                                ),
                                &x,
                                params,
                                &model,
                                &pop,
                                i,
                                &etas[i],
                                &hms[i],
                                &bounds,
                                &opts,
                                &OuterFdDeclineLog::new(pop.subjects.len()),
                                None,
                            )
                            .0
                        }
                    };
                    for (acc, value) in expected.iter_mut().zip(g) {
                        *acc += 2.0 * value;
                    }
                }
                // #1154: the same assembly records which subjects it salvaged onto the
                // per-subject FD gradient. Asserted here, inside the existing
                // `iov` × `mixed` sweep, because it is the only place both the IOV and
                // the non-IOV `declines.record(i)` arms are exercised — a decline log
                // tested on one engine only is an assertion against a constant on the
                // other (mutating the IOV `record` alone left the whole suite green).
                let declines = OuterFdDeclineLog::new(pop.subjects.len());
                let actual = if iov {
                    population_gradient_sens_iov_mixed(
                        &x,
                        params,
                        &model,
                        &pop,
                        &etas,
                        &kappas,
                        &bounds,
                        &opts,
                        OuterTrial::unknown(),
                        &declines,
                    )
                } else {
                    population_gradient_sens_mixed(
                        &x,
                        params,
                        &model,
                        &pop,
                        &etas,
                        &hms,
                        &bounds,
                        &opts,
                        OuterTrial::unknown(),
                        &declines,
                    )
                };
                assert_eq!(bits(&expected), bits(&actual));
                let expected_declines: Vec<usize> = if mixed { vec![0] } else { vec![] };
                assert_eq!(
                    declines.declined_indices(),
                    expected_declines,
                    "iov = {iov}, mixed = {mixed}, interaction = {interaction}: the decline \
                     log must name exactly the subjects the assembly sent to FD"
                );
                assert_eq!(declines.skipped_salvages(), 0, "no incumbent, no skip");
                if mixed {
                    // #1520: at a blown-up rejected trial the declining subject 0
                    // contributes nothing instead of buying the salvage — on **both**
                    // engines, asserted here for the same reason the decline log is: the
                    // IOV arm is exercised nowhere else. The trial context is synthetic
                    // (the guard reads only it): the population and subject 0 are 1e6
                    // units over an incumbent of 0, far beyond `BLOWN_UP_EXCESS_PER_OBS`.
                    let n = pop.subjects.len();
                    let contribs = vec![0.0; n];
                    let mut best = vec![0.0; n];
                    best[0] = -1e6;
                    let blown = OuterTrial {
                        ofv: 1e6,
                        contribs: &contribs,
                        incumbent: Some((0.0, &best)),
                        rejected_step: None,
                    };
                    let declines = OuterFdDeclineLog::new(n);
                    let guarded = if iov {
                        population_gradient_sens_iov_mixed(
                            &x, params, &model, &pop, &etas, &kappas, &bounds, &opts, blown,
                            &declines,
                        )
                    } else {
                        population_gradient_sens_mixed(
                            &x, params, &model, &pop, &etas, &hms, &bounds, &opts, blown, &declines,
                        )
                    };
                    // The assembly's own summation order with subject 0's term zero.
                    let mut expected_guarded = vec![0.0; x.len()];
                    for (i, g) in per_subject.iter().enumerate() {
                        let g = if i == 0 {
                            vec![0.0; x.len()]
                        } else {
                            g.clone().expect("subject 1 is analytic")
                        };
                        for (acc, value) in expected_guarded.iter_mut().zip(g) {
                            *acc += 2.0 * value;
                        }
                    }
                    assert_eq!(
                        declines.skipped_salvages(),
                        1,
                        "iov = {iov}, interaction = {interaction}: one salvage skipped"
                    );
                    assert_eq!(declines.declined_indices(), vec![0], "still recorded");
                    assert_eq!(
                        bits(&expected_guarded),
                        bits(&guarded),
                        "iov = {iov}, interaction = {interaction}: subject 0 contributes \
                         nothing"
                    );
                    assert_ne!(
                        bits(&expected),
                        bits(&guarded),
                        "fixture: the salvaged subject's gradient must be non-zero, or \
                         the arms are indistinguishable here"
                    );
                }
            }
        }
    }
}

#[test]
fn inner_map_completes_each_subject_before_returning_its_buffers() {
    let (model, pop) = fixture(false, false);
    let params = &model.default_params;
    let result = run_inner_loop_warm_map(
        &model,
        &pop,
        params,
        3,
        1e-6,
        None,
        None,
        0,
        0,
        InnerSolvePolicy::default(),
        None,
        |subject, ebe| {
            (subject.id.clone(), ebe.eta.as_ptr() as usize, ebe.h_matrix.as_ptr() as usize)
        },
    );
    for (i, (id, eta_ptr, h_ptr)) in result.4.iter().enumerate() {
        assert_eq!(id, &pop.subjects[i].id);
        assert_eq!(*eta_ptr, result.0[i].as_ptr() as usize, "eta buffer was copied after EBE");
        assert_eq!(*h_ptr, result.1[i].as_ptr() as usize, "Jacobian buffer was copied after EBE");
    }
}

// ── #574: the inner pass polls the cancel flag per subject ───────────────────────────
//
// The outer optimizers poll `FitOptions.cancel` only between objective evaluations, and
// one evaluation of a large ODE population is minutes of EBE solves — so an R Ctrl-C used
// to wait out the whole pass. These pin that a cancel landing *inside* an NLopt
// evaluation stops the subjects not yet started, and that the passes whose output is
// kept (final readouts, Gauss–Newton, trust region, built-in BFGS) are never cut short.

/// `fixture(iov, false)`'s population under a model with `n_eta = 2` and `n_kappa = 1`
/// when `iov`, so a placeholder κ sized by the wrong dimension cannot pass.
fn cancel_fixture(iov: bool) -> (CompiledModel, Population) {
    let (model, pop) = fixture(iov, false);
    if !iov {
        return (model, pop);
    }
    let model = parse_model_string(
        "[parameters]\n theta TVCL(5, 0.1, 50)\n theta TVV(50, 5, 500)\n omega ETA_CL ~ 0.04\n omega ETA_V ~ 0.04\n kappa KAPPA_CL ~ 0.03\n sigma PROP ~ 0.01\n[individual_parameters]\n CL = TVCL * exp(ETA_CL + KAPPA_CL)\n V = TVV * exp(ETA_V)\n F = 0.7\n[structural_model]\n pk one_cpt_iv(cl=CL, v=V, f=F)\n[error_model]\n DV ~ proportional(PROP)",
    )
    .unwrap();
    assert_eq!((model.n_eta, model.n_kappa), (2, 1), "fixture: η and κ widths differ");
    (model, pop)
}

fn single_thread_pool() -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(crate::FIT_RAYON_STACK_SIZE)
        .build()
        .unwrap()
}

/// EBE solves started on the pool's one worker while `f` runs.
fn solves_during<R: Send>(pool: &rayon::ThreadPool, f: impl FnOnce() -> R + Send) -> (R, usize) {
    use crate::estimation::inner_optimizer::EBE_SOLVES_STARTED;
    pool.install(|| {
        let before = EBE_SOLVES_STARTED.with(|n| n.get());
        let out = f();
        (out, EBE_SOLVES_STARTED.with(|n| n.get()) - before)
    })
}

/// #2645 review: the cold solve that opens a verification round polls the cancel flag, unlike
/// the final readouts, and what a cancel left behind seeds no leg. Uncancelled, it solves every
/// subject and returns; cancelled, it starts no solve and returns nothing.
#[test]
fn a_cancelled_cold_round_solve_starts_nothing_and_seeds_no_leg() {
    let pool = single_thread_pool();
    let (model, pop) = cancel_fixture(false);
    let params = &model.default_params;
    let mu_k = compute_mu_k(&model, &params.theta, true);
    let flag = crate::cancel::CancelFlag::new();
    let options = FitOptions { cancel: Some(flag.clone()), ..FitOptions::default() };
    let solve = || {
        let (cold, solves) =
            solves_during(&pool, || cold_modes_solve(&model, &pop, params, &mu_k, &options));
        (cold.is_some(), solves)
    };
    assert_eq!(solve(), (true, pop.subjects.len()), "the uncancelled control");
    flag.cancel();
    assert_eq!(solve(), (false, 0));
}

/// #3578: [`one_basin`] reads a barrier between the two ends, not the gap between them (the
/// caller bounds that gap). Ends far apart with nothing above the higher one have no barrier,
/// and a bump in the middle is one once it clears [`PLATEAU_OFV_THRESHOLD`] above the higher
/// end: the straddle at 0.9 and 1.1 of it. A non-finite sample, at an end or inside, is not
/// read as one mode.
#[test]
fn one_basin_reads_a_barrier_not_the_gap_between_the_ends() {
    let tol = PLATEAU_OFV_THRESHOLD;
    let ob = |f: &dyn Fn(f64) -> f64| one_basin(f(0.0), f(1.0), f);
    assert!(ob(&|t| 8.0 * t), "a monotone segment, ends 8 apart");
    assert!(ob(&|t| -8.0 * t));
    let bump = |c: f64| move |t: f64| c * (std::f64::consts::PI * t).sin();
    assert!(ob(&bump(0.9 * tol)));
    assert!(!ob(&bump(1.1 * tol)));
    // Above the higher end, not the lower one: the same bump on a slope of 2·tol.
    assert!(ob(&move |t| 2.0 * tol * t + bump(0.9 * tol)(t)));
    assert!(!ob(&|t| if t == 0.5 { f64::NAN } else { 0.0 }));
    assert!(!ob(&|t| if t == 1.0 { f64::NAN } else { 0.0 }));
}

/// #3578: a cold solve that scores a subject worse only through the FOCE linearisation, at the
/// held EBE itself, gives the held triple back, so the verified stop is not read as
/// start-dependent. A kink's one-sided Jacobian is not reachable on a smooth objective, so the
/// cold `H` stands for it: the held EBE with `H` scaled ×4, worse in the term and equal in the
/// individual objective. The negatives, one per gate: a cold EBE nudged 0.3 (1.5 prior SDs) off
/// the mode, which is a descent stopped short, higher in the individual objective too, stays
/// cold (the #833 readout re-solves it); and a subject whose held EBE is the one off its mode
/// keeps its cold EBE even where the cold term loses (its `H` ×4 too): the cold EBE is lower in
/// the individual objective, so the held one is not at its mode (review r1, finding 2).
#[test]
fn a_cold_solve_worse_only_in_its_linearisation_gives_the_held_modes_back() {
    for iov in [false, true] {
        let (model, pop) = cancel_fixture(iov);
        let params = &model.default_params;
        let options = FitOptions::default();
        let mu_k = compute_mu_k(&model, &params.theta, true);
        let held = final_inner_solve(&model, &pop, params, &mu_k, None, &options);
        let score = |s: &FinalInnerSolve| {
            2.0 * pop_nll_opts(&model, &pop, params, &s.etas, &s.h_mats, &s.kappas, &options)
        };
        let best = score(&held);
        let mut cold = held.clone();
        cold.h_mats[0] *= 4.0;
        cold.h_mats[1] *= 4.0;
        cold.etas[2][0] += 0.3;
        let worse = score(&cold);
        assert!(verified_stop_owes_a_restart(best, worse), "premise: {best} vs {worse}");
        let mut held_etas = held.etas.clone();
        held_etas[1][0] += 0.05;
        // Subject 1's premise: its cold term loses, and its cold EBE is lower than the held one
        // in the individual objective by more than the threshold.
        let s1 = &pop.subjects[1];
        let k1 = held.kappas.get(1).map_or(&[][..], Vec::as_slice);
        let term = |e: &DVector<f64>, h: &DMatrix<f64>| {
            2.0 * subject_nll(&model, s1, params, e, h, k1, options.interaction)
        };
        let lost = term(&cold.etas[1], &cold.h_mats[1]) - term(&held_etas[1], &held.h_mats[1]);
        assert!(lost > PLATEAU_OFV_THRESHOLD, "iov {iov} premise: {lost}");
        let io = |e: &DVector<f64>| 2.0 * individual_objective(&model, s1, params, e, k1);
        let lower = io(&held_etas[1]) - io(&cold.etas[1]);
        assert!(lower > PLATEAU_OFV_THRESHOLD, "iov {iov} premise: {lower}");
        let before = score(&cold);
        let (kept, delta) = keep_held_modes_cold_found(
            &model,
            &pop,
            params,
            (&mut cold.etas, &mut cold.h_mats, &mut cold.kappas),
            (&held_etas, &held.h_mats, &held.kappas),
            KinkSides::Both,
            &options,
        );
        assert_eq!(kept, [0], "iov {iov}");
        // The delta is what the population objective drops, to round-off.
        let realised = score(&cold) - before;
        assert!(delta < 0.0 && (delta - realised).abs() < 1e-9, "{delta} vs {realised}");
        assert_eq!(cold.h_mats[0], held.h_mats[0]);
        assert_eq!(cold.etas[1], held.etas[1], "iov {iov}: the cold EBE at the mode stays");
        assert_eq!(cold.h_mats[1], &held.h_mats[1] * 4.0, "iov {iov}");
        assert_eq!(cold.etas[2][0], held.etas[2][0] + 0.3, "iov {iov}: a short descent stays");
        // Without the stalled subject and subject 1's `H`, the stop no longer owes a restart.
        cold.etas[2] = held.etas[2].clone();
        cold.h_mats[1] = held.h_mats[1].clone();
        let after = score(&cold);
        assert!(!verified_stop_owes_a_restart(best, after), "iov {iov}: {best} vs {after}");
    }
}

/// #3588: the mirror of the test above. A cold solve that scores a subject *better* only through
/// the FOCE linearisation, at the held EBE itself (its `H` ×0.25), gives the held triple back
/// too, and the population objective rises by exactly that subject's gap: a lower term on the
/// same mode is the other side of a kink, not a lower mode. The other subjects stay cold. Under
/// `KinkSides::WorseOnly` (a baseline for later cold runs) the lower reading stays.
///
/// Mutations: the `Both` arm one-sided reddens it on `kept`; the `WorseOnly` arm two-sided
/// reddens it on the negative.
#[test]
fn a_cold_solve_better_only_in_its_linearisation_gives_the_held_modes_back_too() {
    for iov in [false, true] {
        let (model, pop) = cancel_fixture(iov);
        let params = &model.default_params;
        let options = FitOptions::default();
        let mu_k = compute_mu_k(&model, &params.theta, true);
        let held = final_inner_solve(&model, &pop, params, &mu_k, None, &options);
        let score = |s: &FinalInnerSolve| {
            2.0 * pop_nll_opts(&model, &pop, params, &s.etas, &s.h_mats, &s.kappas, &options)
        };
        let mut cold = held.clone();
        cold.h_mats[0] *= 0.25;
        let before = score(&cold);
        assert!(score(&held) - before > 1.0, "iov {iov} premise: the cold solve scores lower");
        let (kept, delta) = keep_held_modes_cold_found(
            &model,
            &pop,
            params,
            (&mut cold.etas, &mut cold.h_mats, &mut cold.kappas),
            (&held.etas, &held.h_mats, &held.kappas),
            KinkSides::Both,
            &options,
        );
        assert_eq!(kept, [0], "iov {iov}");
        // A baseline for later cold runs keeps the lower reading (review r2 of #3590).
        let mut baseline = held.clone();
        baseline.h_mats[0] *= 0.25;
        let (none, zero) = keep_held_modes_cold_found(
            &model,
            &pop,
            params,
            (&mut baseline.etas, &mut baseline.h_mats, &mut baseline.kappas),
            (&held.etas, &held.h_mats, &held.kappas),
            KinkSides::WorseOnly,
            &options,
        );
        assert_eq!((none.len(), zero), (0, 0.0), "iov {iov}: worse side only");
        let realised = score(&cold) - before;
        assert!(delta > 0.0 && (delta - realised).abs() < 1e-9, "{delta} vs {realised}");
        assert_eq!(cold.h_mats[0], held.h_mats[0], "iov {iov}");
        assert_eq!(score(&cold), score(&held), "iov {iov}: the held objective, exactly");
    }
}

/// #3578 review r1 (finding 5): a cold EBE that is a *second* mode stays cold, however its term
/// compares. `CL = TVCL·exp(ETA_CL²)` is even in `ETA_CL`, and with `TVCL` at half the data's
/// clearance the individual objective has two modes, ±a, with a barrier at 0. The held EBE is
/// +a, the cold one its mirror −a: the same individual objective at both ends, so only the
/// barrier tells them apart. The cold `H` ×4 makes the cold term lose, as in the test above, and
/// ×0.25 makes it win (#3588): either way it stays cold.
#[test]
fn a_cold_solve_on_a_second_mode_stays_cold() {
    let model = parse_model_string(
        "[parameters]\n theta TVCL(2.5, 0.1, 50)\n theta TVV(50, 5, 500)\n omega ETA_CL ~ 1\n sigma PROP ~ 0.01\n[individual_parameters]\n CL = TVCL * exp(ETA_CL * ETA_CL)\n V = TVV\n F = 0.7\n ALAG = 0.3\n[structural_model]\n pk one_cpt_iv(cl=CL, v=V, f=F, lagtime=ALAG)\n[error_model]\n DV ~ proportional(PROP)",
    )
    .unwrap();
    let (_, pop) = fixture(false, false);
    let params = &model.default_params;
    let options = FitOptions::default();
    let mu_k = compute_mu_k(&model, &params.theta, true);
    let seed: Vec<DVector<f64>> =
        pop.subjects.iter().map(|_| DVector::from_element(1, 0.5)).collect();
    let held = final_inner_solve(&model, &pop, params, &mu_k, Some(&seed), &options);
    let subject = &pop.subjects[0];
    let obj = |e: f64| {
        2.0 * individual_objective(&model, subject, params, &DVector::from_element(1, e), &[])
    };
    let a = held.etas[0][0];
    // Premise: an interior mode, its mirror equal, and the barrier at 0 well above the threshold.
    assert!(a > 0.3, "the seeded mode: {a}");
    assert!((obj(a) - obj(-a)).abs() < 1e-9, "{} vs {}", obj(a), obj(-a));
    let barrier = obj(0.0) - obj(a);
    assert!(barrier > 100.0 * PLATEAU_OFV_THRESHOLD, "barrier {barrier}");

    for scale in [4.0, 0.25] {
        let mut cold = held.clone();
        cold.etas[0][0] = -a;
        cold.h_mats[0] *= scale;
        let (kept, delta) = keep_held_modes_cold_found(
            &model,
            &pop,
            params,
            (&mut cold.etas, &mut cold.h_mats, &mut cold.kappas),
            (&held.etas, &held.h_mats, &held.kappas),
            KinkSides::Both,
            &options,
        );
        assert_eq!((kept.len(), delta), (0, 0.0), "H x{scale}");
        assert_eq!(cold.etas[0][0], -a, "H x{scale}: the second mode stays cold");
    }
}

/// #3578 follow-up: the verified stop's gates and flags. Its cold solve gets the held modes back
/// only when the warm legs certified the stop and the held modes were solved at the stop's own
/// point; one negative per gate, each leaving the cold solve as it was. Where a subject is kept,
/// its stall ID comes off it (and only it), its screen ID stays (#3588: the held EBE is at the
/// screen's mode), its κ seed is the held modes' (`false` here, against the cold scan's `true`),
/// and the solve counts it in `held_kept`.
#[test]
fn the_verified_stop_keeps_the_held_modes_only_where_certified_and_its_flags_follow() {
    for iov in [false, true] {
        let (model, pop) = cancel_fixture(iov);
        let params = &model.default_params;
        let options = FitOptions::default();
        let mu_k = compute_mu_k(&model, &params.theta, true);
        let held = final_inner_solve(&model, &pop, params, &mu_k, None, &options);
        let n = pop.subjects.len();
        let ids: Vec<String> = pop.subjects.iter().map(|s| s.id.clone()).collect();
        let x = vec![0.1, 0.2];
        let inc = IncumbentSolve {
            xs: x.clone(),
            etas: held.etas.clone(),
            h_mats: held.h_mats.clone(),
            kappas: held.kappas.clone(),
            class_etas: Vec::new(),
            scores: None,
            kappa_seeded: vec![false; n],
        };
        let cold = || {
            let mut c = held.clone();
            c.h_mats[0] *= 4.0;
            c.screen_moved_ids = ids.clone();
            c.kink_stall_ids = ids.clone();
            c.iov_scan_moved = vec![true; n];
            c
        };
        let ftol: NloptReturn = Ok((nlopt::SuccessState::FtolReached, 1.0));
        let budget: NloptReturn = Ok((nlopt::SuccessState::MaxEvalReached, 1.0));
        let run = |held: Option<&IncumbentSolve>, best_x: &[f64], leg: NloptReturn| {
            let mut c = cold();
            let kept = keep_held_at_verified_stop(
                &model, &pop, params, &mut c, held, best_x, &leg, &options,
            );
            (kept, c)
        };
        for (case, (kept, c)) in [
            ("a leg stopped by its budget", run(Some(&inc), &x, budget)),
            ("held modes at another point", run(Some(&inc), &[0.1, 0.3], ftol)),
            ("no held modes", run(None, &x, ftol)),
        ] {
            assert_eq!(kept, 0, "iov {iov}: {case}");
            assert_eq!(c.h_mats[0], &held.h_mats[0] * 4.0, "iov {iov}: {case}");
            let flags = (c.screen_moved_ids, c.kink_stall_ids);
            assert_eq!(flags, (ids.clone(), ids.clone()), "iov {iov}: {case}");
            assert_eq!(c.iov_scan_moved, vec![true; n], "iov {iov}: {case}");
            assert_eq!(c.held_kept, 0, "iov {iov}: {case}");
        }
        let (kept, c) = run(Some(&inc), &x, ftol);
        assert_eq!(kept, 1, "iov {iov}");
        assert_eq!(c.h_mats[0], held.h_mats[0], "iov {iov}");
        assert_eq!(c.screen_moved_ids, ids, "iov {iov}: the screen ID stays");
        assert_eq!(c.kink_stall_ids, ids[1..], "iov {iov}");
        assert_eq!(c.held_kept, 1, "iov {iov}");
        let mut seeds = vec![true; n];
        seeds[0] = false;
        assert_eq!(c.iov_scan_moved, seeds, "iov {iov}");
    }
}

/// #3578 follow-up: a warm leg certifies its stop only by NLopt's tolerance tests. A budget or a
/// stop value is an NLopt success too, but no test of the stop, and a failure is none.
#[test]
fn a_leg_certifies_its_stop_only_by_a_tolerance_test() {
    use nlopt::{FailState as F, SuccessState as S};
    for s in [S::Success, S::FtolReached, S::XtolReached] {
        assert!(leg_certifies_a_stop(&Ok((s, 1.0))), "{s:?}");
    }
    for s in [S::MaxEvalReached, S::MaxTimeReached, S::StopValReached] {
        assert!(!leg_certifies_a_stop(&Ok((s, 1.0))), "{s:?}");
    }
    assert!(!leg_certifies_a_stop(&Err((F::Failure, 1.0))));
}

/// #3578 review r1 (finding 6): the configurations whose per-subject term or individual
/// objective is not the rule's decline it, keeping the cold solve: AGQ (its term is not
/// `subject_nll`'s), non-interaction FOCE with a prediction-dependent error model (its search
/// holds `V` at `R⁰`), and live `block_sigma` correlations off the declared ones. The control is
/// the first test's case: the default options keep the subject.
#[test]
fn the_rule_declines_where_its_objectives_are_not_the_fits() {
    let (model, pop) = cancel_fixture(false);
    let params = &model.default_params;
    let mu_k = compute_mu_k(&model, &params.theta, true);
    let held = final_inner_solve(&model, &pop, params, &mu_k, None, &FitOptions::default());
    let kept = |p: &ModelParameters, options: &FitOptions| {
        let mut cold = held.clone();
        cold.h_mats[0] *= 4.0;
        keep_held_modes_cold_found(
            &model,
            &pop,
            p,
            (&mut cold.etas, &mut cold.h_mats, &mut cold.kappas),
            (&held.etas, &held.h_mats, &held.kappas),
            KinkSides::Both,
            options,
        )
        .0
        .len()
    };
    assert_eq!(kept(params, &FitOptions::default()), 1, "control");
    let agq = FitOptions { method: EstimationMethod::Laplace, n_agq: 3, ..FitOptions::default() };
    assert!(agq.agq_nodes().is_some(), "premise");
    assert_eq!(kept(params, &agq), 0, "Laplace / AGQ");
    // The fixture's proportional error is prediction-dependent.
    let foce =
        FitOptions { method: EstimationMethod::Foce, interaction: false, ..FitOptions::default() };
    assert_eq!(
        crate::estimation::inner_optimizer::EbeVariance::for_options(&foce, &model),
        crate::estimation::inner_optimizer::EbeVariance::Population,
        "premise"
    );
    assert_eq!(kept(params, &foce), 0, "frozen-variance FOCE");
    let mut rho = params.clone();
    rho.residual_correlations =
        vec![crate::types::ResidualCorrelation { sigma_i: 0, sigma_j: 0, rho: 0.1 }];
    assert_ne!(rho.residual_correlations, model.residual_correlations, "premise");
    assert_eq!(kept(&rho, &FitOptions::default()), 0, "live ρ off the declared ρ");
}

/// The collapse and rail probes' re-score of a stop (#3578): a subject the re-score found on
/// the stop's mode, scored worse only through its `H`, gets the stop's EBE back and the
/// re-score's objective drops by exactly that subject's term, back to the stop's; one scored
/// *lower* that way keeps its reading (review r2 of #3590). A re-score
/// at other θ is not the stop's, and a mixture's term is not `subject_nll`'s: both are
/// returned untouched.
#[test]
fn a_rescore_of_the_stop_is_settled_onto_its_modes() {
    for iov in [false, true] {
        let (model, pop) = cancel_fixture(iov);
        let options = FitOptions::default();
        let at = || evaluate_at_initial_params(&model, &pop, &model.default_params, &options);
        let stop = at();
        assert_eq!(stop.eta_hats.len(), pop.subjects.len(), "premise");
        // The stop re-scored cold on the high side: subject 0's `H` ×4, its term with it.
        let cold = || {
            let mut c = at();
            c.h_matrices[0] *= 4.0;
            let p = &c.params;
            c.ofv = 2.0
                * pop_nll_opts(&model, &pop, p, &c.eta_hats, &c.h_matrices, &c.kappas, &options);
            c
        };
        let gap = cold().ofv - stop.ofv;
        assert!(gap > 1.0, "iov {iov} premise: {gap}");

        let settled = settled_stop_rescore(&model, &pop, &options, &stop, cold());
        assert!(
            (settled.ofv - stop.ofv).abs() < 1e-9,
            "iov {iov}: {} vs {}",
            settled.ofv,
            stop.ofv
        );
        assert_eq!(settled.h_matrices[0], stop.h_matrices[0]);

        // Review r2 of #3590: a re-score on the stop's mode that reads *lower* only through its
        // `H` keeps that reading. The probes compared against it are cold too, and one landing
        // on a kink's lower side must not read as downhill of a re-score lifted to the stop's.
        let mut low = at();
        low.h_matrices[0] *= 0.25;
        let p = &low.params;
        low.ofv = 2.0
            * pop_nll_opts(&model, &pop, p, &low.eta_hats, &low.h_matrices, &low.kappas, &options);
        assert!(stop.ofv - low.ofv > 1.0, "iov {iov} premise: {} vs {}", low.ofv, stop.ofv);
        let (ofv, h) = (low.ofv, low.h_matrices[0].clone());
        let kept_low = settled_stop_rescore(&model, &pop, &options, &stop, low);
        assert_eq!(kept_low.ofv.to_bits(), ofv.to_bits(), "iov {iov}: the lower reading stays");
        assert_eq!(kept_low.h_matrices[0], h, "iov {iov}");

        // A mixture's re-score is returned as it is: its term is not `subject_nll`'s.
        let mut mixed = cold();
        let (om, sg) = (mixed.params.omega.clone(), mixed.params.sigma.clone());
        mixed.params.mixture = Some(crate::types::MixtureParams {
            omega: vec![om.clone(), om],
            sigma: vec![sg.clone(), sg],
            omega_override_addr: Vec::new(),
            omega_override_fixed: Vec::new(),
            sigma_override_addr: Vec::new(),
            sigma_override_fixed: Vec::new(),
        });
        let ofv = mixed.ofv;
        let untouched = settled_stop_rescore(&model, &pop, &options, &stop, mixed);
        assert_eq!(untouched.ofv.to_bits(), ofv.to_bits(), "iov {iov}: mixture");

        let mut moved = cold();
        moved.params.theta[0] *= 1.01;
        let (ofv, h) = (moved.ofv, moved.h_matrices[0].clone());
        let untouched = settled_stop_rescore(&model, &pop, &options, &stop, moved);
        assert_eq!(untouched.ofv.to_bits(), ofv.to_bits(), "iov {iov}");
        assert_eq!(untouched.h_matrices[0], h);
    }
}

/// A cancel flipped by the first subject's finish skips every later subject: their solve
/// never starts (counted at `find_ebe_cached`, not at the finish). One worker thread makes
/// "later" deterministic. The same run with the flag present but never flipped is the
/// other side of the gate: every subject is solved and none is rejected.
#[test]
fn a_cancel_during_the_inner_pass_skips_every_subject_not_yet_started() {
    let pool = single_thread_pool();
    for iov in [false, true] {
        let (model, pop) = cancel_fixture(iov);
        let n = pop.subjects.len();
        let params = &model.default_params;
        // A non-zero warm start, so the placeholder's η is distinguishable from zeros.
        let warm: Vec<DVector<f64>> =
            (0..n).map(|i| DVector::from_element(model.n_eta, 0.01 * (i + 1) as f64)).collect();
        let run = |flip: bool| {
            let flag = crate::cancel::CancelFlag::new();
            solves_during(&pool, || {
                run_inner_loop_warm_map(
                    &model,
                    &pop,
                    params,
                    20,
                    1e-6,
                    Some(&warm),
                    None,
                    0,
                    0,
                    InnerSolvePolicy::default(),
                    Some(&flag),
                    |_, ebe| {
                        if flip {
                            flag.cancel();
                        }
                        ebe.nll
                    },
                )
            })
        };

        let (control, control_solves) = run(false);
        assert_eq!(control_solves, n, "iov={iov}: control must solve every subject");
        assert_eq!(control.2.n_start_rejected, 0, "iov={iov}: control rejected a subject");
        assert!(control.4.iter().all(|v| v.is_finite()), "iov={iov}");
        if iov {
            assert!(!control.3[1].is_empty(), "fixture: IOV subjects must carry κ");
        }

        let (cancelled, cancelled_solves) = run(true);
        assert_eq!(cancelled_solves, 1, "iov={iov}: subjects after the cancel must not be solved");
        assert_eq!(
            cancelled.2.n_start_rejected,
            n - 1,
            "iov={iov}: every skipped subject must hard-reject the trial"
        );
        // The solved subject is untouched; the skipped ones are placeholders with the
        // shapes of a real result, so nothing downstream indexes out of bounds.
        assert_eq!(cancelled.0[0].as_slice(), control.0[0].as_slice(), "iov={iov}");
        for i in 1..n {
            assert_eq!(cancelled.0[i].as_slice(), warm[i].as_slice(), "iov={iov} subj {i}");
            assert_eq!(cancelled.1[i].shape(), control.1[i].shape(), "iov={iov} subj {i}");
            assert!(cancelled.1[i].iter().all(|&v| v == 0.0), "iov={iov} subj {i}");
            assert_eq!(cancelled.3[i].len(), control.3[i].len(), "iov={iov} subj {i}");
            for (k, (got, want)) in cancelled.3[i].iter().zip(&control.3[i]).enumerate() {
                assert_eq!(got.len(), want.len(), "iov={iov} subj {i} κ {k}: width");
                assert!(got.iter().all(|&v| v == 0.0), "iov={iov} subj {i} κ {k}");
            }
            assert_eq!(cancelled.4[i], 0.0, "iov={iov}: skipped subject ran its finish");
        }
    }
}

/// The stage-seeded entry point feeds the passes whose output is kept — final readouts,
/// Gauss–Newton, the trust region — so it must never hand back a placeholder, even with
/// the stage's flag set. Those callers poll at their own iteration boundaries.
#[test]
fn the_stage_seeded_inner_pass_ignores_a_cancel() {
    let pool = single_thread_pool();
    let (model, pop) = fixture(false, false);
    let params = &model.default_params;
    let flag = crate::cancel::CancelFlag::new();
    flag.cancel();
    let stage = FitOptions { inner_maxiter: 20, cancel: Some(flag), ..Default::default() };
    let (stats, solves) = solves_during(&pool, || {
        run_inner_loop_warm_seeded(
            &model,
            &pop,
            params,
            20,
            1e-6,
            None,
            None,
            0,
            0,
            InnerHessianSeed::for_options(&stage),
            &stage,
            PrevEtas::Placeholder,
        )
        .2
    });
    assert_eq!(solves, pop.subjects.len());
    assert_eq!(stats.n_start_rejected, 0);
}

/// The scorer the outer optimizers read never reports a cancelled pass as an objective:
/// the placeholders' zero contributions would otherwise sum to a finite — and spuriously
/// low — OFV, which the derivative-free pre-search does not guard against. Both branches
/// of `run_inner_loop_and_nll_prepared`: the FOCE marginal, and the AGQ quadrature, which
/// must not run on placeholders at all (no fused evaluation comes back). The gate is the
/// `cancel` argument, not `options.cancel`: a caller passing `None` (built-in BFGS) gets a
/// full pass with the stage's flag set.
#[test]
fn a_cancelled_inner_pass_scores_no_objective() {
    let (model, pop) = fixture(false, false);
    let params = &model.default_params;
    let x = crate::estimation::parameterization::pack_params(params);
    let bounds = crate::estimation::parameterization::compute_bounds(params);
    let flag = crate::cancel::CancelFlag::new();
    flag.cancel();
    for method in [EstimationMethod::FoceI, EstimationMethod::Laplace] {
        let agq = method == EstimationMethod::Laplace;
        let opts = FitOptions {
            method,
            inner_maxiter: 20,
            cancel: Some(flag.clone()),
            ..Default::default()
        };
        assert_eq!(opts.agq_nodes().is_some(), agq, "fixture: one arm per branch");
        let gradient_inputs = agq.then_some((params, x.as_slice(), &bounds, false, None));
        let run = |cancel| {
            run_inner_loop_and_nll_prepared(
                &model,
                &pop,
                params,
                &opts,
                None,
                None,
                None,
                gradient_inputs,
                None,
                PrevEtas::Placeholder,
                cancel,
                None,
            )
        };

        let (_, _, stats, _, nll, evaluation, _) = run(None);
        assert!(nll.is_finite(), "{method:?}: an uncancellable pass must score");
        assert_eq!(stats.n_start_rejected, 0, "{method:?}");
        assert_eq!(evaluation.is_some(), agq, "{method:?}: control evaluation");

        let (etas, _, stats, _, nll, evaluation, _) = run(Some(&flag));
        assert_eq!(nll, f64::INFINITY, "{method:?}: a cancelled pass scored {nll}");
        assert_eq!(stats.n_start_rejected, pop.subjects.len(), "{method:?}");
        assert_eq!(etas.len(), pop.subjects.len(), "{method:?}");
        assert!(evaluation.is_none(), "{method:?}: quadrature ran on placeholders");
    }
}

/// End to end through the NLopt objective — the default FOCEI path. A cancel landing on
/// the first subject of the first evaluation (the entry check is poll 1) must start no
/// solve in that evaluation, so the run solves exactly as many subjects as a run cancelled
/// before it began: only the uncancellable final readout. Without the per-subject poll at
/// the objective's call site, the first evaluation solves every subject first.
#[test]
fn a_cancel_inside_the_first_nlopt_evaluation_solves_nothing_more() {
    let pool = single_thread_pool();
    let (model, pop) = fixture(false, false);
    for optimizer in [Optimizer::Bobyqa, Optimizer::NloptLbfgs] {
        let run = |flag: crate::cancel::CancelFlag| {
            let opts = FitOptions {
                optimizer,
                outer_maxiter: 5,
                inner_maxiter: 20,
                run_covariance_step: false,
                global_search: false,
                verbose: false,
                cancel: Some(flag),
                ..Default::default()
            };
            solves_during(&pool, || optimize_population(&model, &pop, &model.default_params, &opts))
        };
        let (_, pre_cancelled) = run(crate::cancel::CancelFlag::trip_after(0));
        let (mid_result, mid_eval) = run(crate::cancel::CancelFlag::trip_after(1));
        // The cancelled evaluation leaves before the EBE-guard accounting: it is not a
        // rejected trial, so it must not show up as one in the result (#574 review r2).
        assert_eq!(
            mid_result.ebe_convergence_warnings, 0,
            "{optimizer:?}: the cancelled evaluation was booked as a guard rejection"
        );
        let (_, control) = run(crate::cancel::CancelFlag::new());
        assert!(
            control > pre_cancelled + pop.subjects.len(),
            "{optimizer:?}: fixture must run real evaluations ({control} vs {pre_cancelled})"
        );
        assert_eq!(
            mid_eval,
            pre_cancelled,
            "{optimizer:?}: the cancelled evaluation solved {} subjects",
            mid_eval as isize - pre_cancelled as isize
        );
    }
}

/// The global pre-search's two passes are cancellable too. Its user-start evaluation
/// (`eval_at_scaled`) has no entry check, so a pre-cancelled flag reaches its inner pass
/// directly and must solve nothing. A flag that trips on the first subject of the first
/// CRS2-LM evaluation must add exactly the start pass's `n` solves. That poll is number
/// `n + 3`: the start pass polls `n + 1` times (each subject, then the `+inf` gate), and the
/// CRS2-LM evaluation's entry check is one more. Measured, not assumed: one poll earlier
/// trips the entry check instead and passes with the pass's own poll deleted.
/// Baseline: the same pre-cancelled run without the pre-search.
#[test]
fn a_cancel_inside_the_global_pre_search_solves_nothing_more() {
    let pool = single_thread_pool();
    let (model, pop) = fixture(false, false);
    let n = pop.subjects.len();
    let run = |global_search: bool, flag: crate::cancel::CancelFlag| {
        let opts = FitOptions {
            optimizer: Optimizer::Bobyqa,
            global_search,
            global_maxeval: 20,
            outer_maxiter: 5,
            inner_maxiter: 20,
            run_covariance_step: false,
            verbose: false,
            cancel: Some(flag),
            ..Default::default()
        };
        solves_during(&pool, || optimize_population(&model, &pop, &model.default_params, &opts)).1
    };
    let baseline = run(false, crate::cancel::CancelFlag::trip_after(0));
    let control = run(true, crate::cancel::CancelFlag::new());
    assert!(control > baseline + 2 * n, "fixture: the pre-search must run ({control})");
    assert_eq!(
        run(true, crate::cancel::CancelFlag::trip_after(0)),
        baseline,
        "the pre-search's start pass solved after a cancel"
    );
    assert_eq!(
        run(true, crate::cancel::CancelFlag::trip_after(n + 2)),
        baseline + n,
        "the first CRS2-LM evaluation solved after a cancel"
    );
}

/// The built-in BFGS loop (`Optimizer::Bfgs` / `Lbfgs` from Rust) polls only between
/// iterations: its passes install their EBEs as the next warm start and its iterate as
/// the checkpoint's best point, so none may be cut short. Whatever poll the cancel lands
/// on, every pass the run starts must run to completion — the solve count is a whole
/// number of population passes.
#[test]
fn the_built_in_bfgs_never_cancels_inside_a_pass() {
    let pool = single_thread_pool();
    let (model, pop) = fixture(false, false);
    let n = pop.subjects.len();
    for optimizer in [Optimizer::Bfgs, Optimizer::Lbfgs] {
        for k in 0..=3 * n {
            let opts = FitOptions {
                optimizer,
                outer_maxiter: 5,
                inner_maxiter: 20,
                run_covariance_step: false,
                global_search: false,
                verbose: false,
                cancel: Some(crate::cancel::CancelFlag::trip_after(k)),
                ..Default::default()
            };
            let (_, solves) = solves_during(&pool, || {
                optimize_population(&model, &pop, &model.default_params, &opts)
            });
            assert_eq!(
                solves % n,
                0,
                "{optimizer:?}, cancel at poll {}: {solves} solves is a cut-short pass",
                k + 1
            );
        }
    }
}

/// #2261: the per-subject reconverged-FD salvage of an IOV subject the adjoint declines
/// starts every central-difference probe at that subject's mode, κ̂ included. Subject 0 of
/// the mixed fixture is the one declined; the others take the analytic gradient and solve
/// nothing, so every recorded start is a salvage probe.
#[test]
fn iov_salvage_probes_start_at_the_subject_mode() {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use crate::estimation::inner_optimizer::test_helpers::{assert_starts_at_modes, on_one_thread};
    let (model, pop) = fixture(true, true);
    let params = &model.default_params;
    let x = pack_params(params);
    let bounds = compute_bounds(params);
    let opts = FitOptions::default();
    let (etas, _, _, kappas) =
        run_inner_loop_warm(&model, &pop, params, 200, 1e-8, None, None, 0, 0);
    let declines = OuterFdDeclineLog::new(pop.subjects.len());
    let rec = on_one_thread(|| {
        record_inner_solves(|| {
            population_gradient_sens_iov_mixed(
                &x,
                params,
                &model,
                &pop,
                &etas,
                &kappas,
                &bounds,
                &opts,
                OuterTrial::unknown(),
                &declines,
            )
        })
        .1
    });
    assert_eq!(declines.declined_indices(), vec![0], "fixture: subject 0 is salvaged");
    // #2713: the IOV assembly records the cause too: a recorder decline.
    assert_eq!(
        (declines.n_cause(DeclineCause::ModeSystem), declines.n_cause(DeclineCause::Recording)),
        (0, 1),
        "the IOV route must record why subject 0 declined"
    );
    let n = assert_starts_at_modes("IOV salvage", &rec, |_| true, &pop, &etas, &kappas);
    crate::estimation::inner_optimizer::test_helpers::assert_solves_at_stencil_tol(
        "IOV salvage",
        &rec,
        |_| true,
        opts.inner_tol,
    );
    assert!(
        rec.starts.iter().all(|s| s.subject == pop.subjects[0].id),
        "only the declined subject is re-solved"
    );
    assert!(n >= 2, "a central difference has two probes per free coordinate, got {n}");
}

/// #2261: the covariance step's per-subject salvage (#1514) reconverges the subject the
/// exact R-matrix declines, from that subject's mode, κ̂ included. The exact subjects solve
/// once each, at the base reconvergence, so the salvaged subject's extra starts are the
/// subset stencil's, which is what the per-subject counts pin.
#[test]
fn covariance_salvage_points_start_at_the_subject_mode() {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use crate::estimation::inner_optimizer::test_helpers::{assert_starts_at_modes, on_one_thread};
    let (model, pop) = fixture(true, true);
    let params = &model.default_params;
    let x = pack_params(params);
    let opts = FitOptions::default();
    assert!(opts.analytic_cov_hessian, "the exact R-matrix routes the salvage");
    let (etas, hms, _, kappas) =
        run_inner_loop_warm(&model, &pop, params, 200, 1e-8, None, None, 0, 0);
    let rec = on_one_thread(|| {
        record_inner_solves(|| {
            crate::estimation::covariance::compute_covariance(
                &x, params, &model, &pop, &etas, &hms, &kappas, &opts,
            )
        })
        .1
    });
    let starts_of = |id: &str| rec.starts.iter().filter(|s| s.subject == id).count();
    for s in &pop.subjects[1..] {
        assert_eq!(starts_of(&s.id), 1, "exact subject {} solves at the base only", s.id);
    }
    assert!(starts_of(&pop.subjects[0].id) > 1, "fixture: subject 0 must take the subset stencil");
    assert_starts_at_modes("covariance salvage", &rec, |_| true, &pop, &etas, &kappas);
}

/// #2261: the non-IOV per-subject reconverged salvage (a structural decline, #1536) re-solves
/// every probe at the stencil tolerance: each starts at the subject's η̂.
#[test]
fn non_iov_salvage_probes_resolve_at_the_stencil_tol() {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use crate::estimation::inner_optimizer::test_helpers::{
        assert_solves_at_stencil_tol, on_one_thread,
    };
    let (model, pop) = fixture(false, true);
    let params = &model.default_params;
    let x = pack_params(params);
    let bounds = compute_bounds(params);
    let opts = FitOptions::default();
    let (etas, hms, _, _) = run_inner_loop_warm(&model, &pop, params, 200, 1e-8, None, None, 0, 0);
    assert!(
        is_structural_decline(&model, &pop.subjects[0], params, etas[0].as_slice()),
        "fixture: subject 0 is a structural decline, so its salvage reconverges"
    );
    let declines = OuterFdDeclineLog::new(pop.subjects.len());
    let rec = on_one_thread(|| {
        record_inner_solves(|| {
            population_gradient_sens_mixed(
                &x,
                params,
                &model,
                &pop,
                &etas,
                &hms,
                &bounds,
                &opts,
                OuterTrial::unknown(),
                &declines,
            )
        })
        .1
    });
    assert_eq!(declines.declined_indices(), vec![0], "fixture: subject 0 is salvaged");
    assert_solves_at_stencil_tol("non-IOV salvage", &rec, |_| true, opts.inner_tol);
}

/// #3812: a subject whose individual objective has two modes, the lower one at `η > 0`.
/// `CL = TVCL·exp(η² + 0.3η)` with `TVCL` at half the data's clearance puts the data's fit at
/// both roots of `η² + 0.3η = ln 2`, `η ≈ 0.70` and `η ≈ −1.0`, and the prior makes the
/// first the lower mode. Returns the model, the population and the two modes' solves.
fn two_mode_fixture() -> (CompiledModel, Population, FinalInnerSolve, FinalInnerSolve) {
    let model = parse_model_string(
        "[parameters]\n theta TVCL(2.5, 0.1, 50)\n theta TVV(50, 5, 500)\n omega ETA_CL ~ 1\n sigma PROP ~ 0.01\n[individual_parameters]\n CL = TVCL * exp(ETA_CL * ETA_CL + 0.3 * ETA_CL)\n V = TVV\n F = 0.7\n ALAG = 0.3\n[structural_model]\n pk one_cpt_iv(cl=CL, v=V, f=F, lagtime=ALAG)\n[error_model]\n DV ~ proportional(PROP)",
    )
    .unwrap();
    let (_, pop) = fixture(false, false);
    let params = &model.default_params;
    let mu_k = compute_mu_k(&model, &params.theta, true);
    let seeded = |v: f64| {
        let seed: Vec<DVector<f64>> =
            pop.subjects.iter().map(|_| DVector::from_element(1, v)).collect();
        final_inner_solve(&model, &pop, params, &mu_k, Some(&seed), &FitOptions::default())
    };
    let (low, high) = (seeded(0.7), seeded(-1.0));
    (model, pop, low, high)
}

fn incumbent_of(s: &FinalInnerSolve) -> IncumbentSolve {
    IncumbentSolve {
        xs: vec![0.1, 0.2],
        etas: s.etas.clone(),
        h_mats: s.h_mats.clone(),
        kappas: s.kappas.clone(),
        class_etas: Vec::new(),
        scores: None,
        kappa_seeded: vec![false; s.etas.len()],
    }
}

/// #3812: the test that a trial moved a subject off the incumbent's mode is the multi-start's
/// `SCREEN_MIN_OMEGA_DIST` (0.5) in the Ω⁻¹ metric: with `ω² = 0.04` (SD 0.2), a move of 0.11
/// counts and one of 0.09 does not. A trial whose subject count differs reports none.
#[test]
fn a_trial_moves_a_subject_off_the_incumbent_mode_past_half_a_prior_sd() {
    let (model, _) = cancel_fixture(false);
    let omega = &model.default_params.omega;
    let held = vec![DVector::from_element(1, 0.2); 3];
    let mut trial = held.clone();
    trial[1][0] += 0.11;
    trial[2][0] -= 0.09;
    let jumps = subjects_off_the_incumbent_mode(&trial, &held, omega);
    assert_eq!(jumps.len(), 1);
    assert_eq!((jumps[0].0, jumps[0].1[0]), (1, trial[1][0]), "the trial's EBE is the start");
    assert!(subjects_off_the_incumbent_mode(&trial[..2], &held, omega).is_empty());
}

/// #3812: from a trial's EBE in the other basin, the incumbent's subject moves to the lower mode
/// of its individual objective at the incumbent's own parameters, and the population objective
/// changes by exactly that subject's term. The negatives, one per gate: a start in the held
/// basin (it descends back to the held mode, no farther than half a prior SD), and an incumbent
/// already at the lower mode (the descent from the other basin ends higher).
#[test]
fn the_incumbent_moves_to_a_lower_mode_of_its_individual_objective_only() {
    let (model, pop, low, high) = two_mode_fixture();
    let params = &model.default_params;
    let options = FitOptions::default();
    let (a, b) = (high.etas[0][0], low.etas[0][0]);
    let obj = |e: f64| {
        2.0 * individual_objective(
            &model,
            &pop.subjects[0],
            params,
            &DVector::from_element(1, e),
            &[],
        )
    };
    // Premise: two interior modes, the one at η > 0 lower by far more than the threshold.
    assert!(a < -0.5 && b > 0.3, "modes {a}, {b}");
    let gain = obj(a) - obj(b);
    assert!(gain > 100.0 * PLATEAU_OFV_THRESHOLD, "gain {gain}");

    let inc = incumbent_of(&high);
    let start = |v: f64| [(0, DVector::from_element(1, v))];
    let (moved, delta) =
        lower_modes_at_incumbent(&model, &pop, params, &inc, &start(0.6), &options).expect("moves");
    assert!((moved.etas[0][0] - b).abs() < 1e-4, "{} vs {b}", moved.etas[0][0]);
    assert_eq!(moved.etas[1..], inc.etas[1..], "the other subjects stay");
    assert_eq!(moved.h_mats[1..], inc.h_mats[1..]);
    let score = |s: &IncumbentSolve| {
        2.0 * pop_nll_opts(&model, &pop, params, &s.etas, &s.h_mats, &s.kappas, &options)
    };
    let realised = score(&moved) - score(&inc);
    assert!(delta != 0.0 && (delta - realised).abs() < 1e-9, "{delta} vs {realised}");

    assert!(lower_modes_at_incumbent(&model, &pop, params, &inc, &start(-0.9), &options).is_none());
    let at_low = incumbent_of(&low);
    assert!(
        lower_modes_at_incumbent(&model, &pop, params, &at_low, &start(-0.9), &options).is_none()
    );
}

/// #3812: a cold solve that put a subject in the **higher** mode of its individual objective
/// gives the held EBE back when its FOCE term is the lower one (its `H` ×0.25), so a cold
/// check cannot pull the fit back onto the mode the incumbent left. The negatives, one per
/// gate: the same cold mode with a higher term (`H` ×4) stays cold, as the start-dependence
/// checks need; a cold EBE in the lower mode stays cold whatever the held term; an IOV model
/// is out of scope.
#[test]
fn a_cold_solve_in_a_higher_mode_keeps_the_held_mode_only_where_its_term_is_lower() {
    let (model, pop, low, high) = two_mode_fixture();
    let params = &model.default_params;
    let options = FitOptions::default();
    let s0 = &pop.subjects[0];
    let term = |e: &DVector<f64>, h: &DMatrix<f64>| {
        2.0 * subject_nll(&model, s0, params, e, h, &[], options.interaction)
    };
    let run = |held: &FinalInnerSolve, cold_of: &FinalInnerSolve, scale: f64| {
        let mut cold = cold_of.clone();
        cold.h_mats[0] *= scale;
        let lower = term(&held.etas[0], &held.h_mats[0]) - term(&cold.etas[0], &cold.h_mats[0]);
        let kept = keep_held_lower_individual_modes(
            &model,
            &pop,
            params,
            (&mut cold.etas, &mut cold.h_mats, &mut cold.kappas),
            (&held.etas, &held.h_mats, &held.kappas),
            &options,
        );
        (kept, cold, lower)
    };
    let (kept, cold, lower) = run(&low, &high, 0.25);
    assert!(lower > PLATEAU_OFV_THRESHOLD, "premise: the cold term is lower by {lower}");
    assert_eq!(kept, [0]);
    assert_eq!((&cold.etas[0], &cold.h_mats[0]), (&low.etas[0], &low.h_mats[0]));
    assert_eq!(cold.etas[1..], high.etas[1..], "the other subjects keep their cold EBEs");

    let (kept, cold, lower) = run(&low, &high, 4.0);
    assert!(lower < -PLATEAU_OFV_THRESHOLD, "premise: the cold term is higher by {}", -lower);
    assert!(kept.is_empty());
    assert_eq!(cold.etas[0], high.etas[0]);

    let (kept, _, lower) = run(&high, &low, 0.25);
    assert!(lower > PLATEAU_OFV_THRESHOLD, "premise: the cold term is lower by {lower}");
    assert!(kept.is_empty(), "the cold EBE is the lower mode");

    let (iov_model, _) = cancel_fixture(true);
    assert!(mode_switch_applies(&model, params, &options));
    assert!(!mode_switch_applies(&iov_model, &iov_model.default_params, &options));
}
