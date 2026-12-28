//! Tier-1 tests for [`PoolPlan`] — the nested-pool surface a many-fit tool
//! (bootstrap, SCM, model search) uses to split a thread budget between the
//! replicate level and `fit()`'s own per-subject level (#1115).
//!
//! The hazard the type exists for is the worker **stack**: `fit()`'s pools are
//! built with 32 MiB workers because wide ODE+IOV analytic gradients overflow a
//! stock 2 MiB Rayon stack, and an outer pool built from a bare
//! `ThreadPoolBuilder::new()` silently inherits the default — faulting on
//! exactly the models that need the bigger stack, and only under a tool, where
//! no existing test looks. Both halves are pinned below: the declared size, and
//! a runtime probe that actually touches more stack than the default provides.
#[allow(unused_imports)]
use ferx_model::internal::*;

use crate::api::fit;

use super::*;

/// A closed-form pass needs eight subjects per worker, an `[odes]` pass one (#3740): 50 ODE
/// subjects on 8 workers used to be scored on one thread. A closed form that only integrates
/// for some subjects (transit) keeps the limit of eight.
#[test]
fn cheap_subject_dispatch_requires_enough_work_per_active_worker() {
    let parse = crate::parser::model_parser::parse_model_string;
    let closed = parse(include_str!("../../../examples/one_cpt_iv.ferx")).unwrap();
    let ode = parse(include_str!("../../../examples/mm_iv.ferx")).unwrap();
    let transit = parse(include_str!("../../../examples/one_cpt_transit.ferx")).unwrap();
    assert!(!closed.is_ode_based() && ode.is_ode_based());
    assert!(transit.honors_ode_solver_opts(), "the transit model has an ODE fallback");
    let on = |workers: usize, model: &crate::types::CompiledModel, n: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
        pool.install(|| parallelize_cheap_subject_pass(model, n))
    };
    assert!(!on(4, &closed, 1));
    for model in [&closed, &transit] {
        assert!(!on(4, model, 31));
        assert!(on(4, model, 32));
    }
    assert!(!on(4, &ode, 3));
    assert!(on(4, &ode, 4));
    assert!(on(8, &ode, 50));
    for model in [&closed, &ode] {
        assert!(!on(1, model, 1000), "one worker never fans out");
    }
}

#[test]
#[ignore = "microbenchmark: run release with --ignored --nocapture cheap_subject_dispatch_bench"]
fn cheap_subject_dispatch_bench() {
    use rayon::prelude::*;
    use std::hint::black_box;
    use std::time::Instant;

    const REPEATS: usize = 100_000;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    pool.install(|| {
        for n in [1usize, 2, 4, 8] {
            let serial_start = Instant::now();
            for _ in 0..REPEATS {
                let values: Vec<f64> =
                    (0..n).map(|i| black_box(i as f64).mul_add(1.000_001, 0.25)).collect();
                black_box(values);
            }
            let serial = serial_start.elapsed();

            let parallel_start = Instant::now();
            for _ in 0..REPEATS {
                let values: Vec<f64> = (0..n)
                    .into_par_iter()
                    .map(|i| black_box(i as f64).mul_add(1.000_001, 0.25))
                    .collect();
                black_box(values);
            }
            let parallel = parallel_start.elapsed();
            eprintln!(
                "n={n}: serial={serial:?}, rayon={parallel:?}, serial speedup={:.2}x",
                parallel.as_secs_f64() / serial.as_secs_f64()
            );
        }
    });
}
use crate::parser::model_parser::parse_model_string;
use rayon::prelude::*;

// ── budget arithmetic ────────────────────────────────────────────────────────

#[test]
fn from_budget_spends_the_budget_on_the_outer_level_first() {
    // (total_threads, n_units) -> (replicates, threads_per_fit)
    let cases = [
        // A bootstrap: far more replicates than threads, so every thread runs a
        // replicate and each fit is single-threaded.
        ((8, 200), (8, 1)),
        ((8, 8), (8, 1)),
        // Fewer units than threads: the leftover budget goes to the inner level.
        ((8, 2), (2, 4)),
        ((8, 1), (1, 8)),
        // The division floors rather than oversubscribing: 8 over 3 is 3 x 2,
        // two threads left idle.
        ((8, 3), (3, 2)),
        ((7, 2), (2, 3)),
        // Degenerate inputs still produce a runnable plan.
        ((1, 200), (1, 1)),
        ((4, 0), (1, 4)),
    ];
    for ((total, units), (reps, tpf)) in cases {
        let plan = PoolPlan::from_budget(total, units);
        assert_eq!(
            (plan.replicates(), plan.threads_per_fit()),
            (reps, tpf),
            "from_budget({total}, {units})"
        );
        assert!(
            plan.total_threads() <= total.max(1),
            "from_budget({total}, {units}) oversubscribed: {} > {total}",
            plan.total_threads()
        );
    }
}

#[test]
fn a_zero_budget_falls_back_to_the_engine_default() {
    // `0` means "the engine default", not "let Rayon decide" — whatever an
    // unpinned `fit()` would run on. That is cores minus one, at least two where
    // two cores exist, capped at 8, unless a CLI explicitly sized the process-wide
    // pool or `RAYON_NUM_THREADS` holds a positive count, so the plan has to
    // resolve it through the same helper `default_fit_pool` sizes itself with.
    let expected = crate::api::effective_default_threads();
    let plan = PoolPlan::from_budget(0, 200);
    assert_eq!(plan.replicates(), expected);
    assert_eq!(plan.threads_per_fit(), 1);
    assert_eq!(PoolPlan::default(), plan);
}

#[test]
fn a_plan_is_never_zero_wide_on_either_level() {
    // `0` workers would mean "Rayon picks", which is the ambiguity the type
    // removes — both levels clamp up to 1 instead.
    let plan = PoolPlan::new(0, 0);
    assert_eq!((plan.replicates(), plan.threads_per_fit()), (1, 1));
    assert_eq!(plan.total_threads(), 1);
}

// ── the stack-size hazard ────────────────────────────────────────────────────

#[test]
fn the_outer_pool_declares_the_ferx_worker_stack() {
    assert_eq!(FIT_RAYON_STACK_SIZE, 32 * 1024 * 1024);
    for plan in [PoolPlan::default(), PoolPlan::new(1, 1), PoolPlan::from_budget(8, 200)] {
        assert_eq!(
            plan.worker_stack_size(),
            FIT_RAYON_STACK_SIZE,
            "a plan must never hand a caller the platform-default worker stack"
        );
    }
}

const PROBE: usize = 4 * 1024 * 1024;

/// Touch a frame larger than the platform-default thread stack, and return a
/// value derived from both of its ends so it cannot be optimised away.
///
/// `#[inline(never)]` is load-bearing, not decoration. Rayon's `install` goes
/// through `Registry::in_worker`, which is `#[inline]` and branches on whether
/// the calling thread is already a pool worker — the "already a worker" arm
/// calls `op()` **directly, on the caller's stack**. At the release-level
/// optimisation the CI profiles use (`ci-fast` inherits `release`), that arm
/// inlines into this test's own frame, and LLVM hoists the resulting 4 MiB
/// `alloca` to the frame's entry block, where it is reserved unconditionally
/// even though the branch is never taken at runtime. The test harness gives each
/// test thread the std default stack, so the *caller* overflowed before `install`
/// ever reached a worker — a green debug build and an aborted optimised one, with
/// nothing wrong with the pool. Behind a call that cannot be inlined, the frame
/// is only ever built by whoever actually runs the probe: the pool worker.
#[inline(never)]
fn touch_a_frame_larger_than_the_default_stack() -> usize {
    let mut frame = [0u8; PROBE];
    // Write both ends so the pages are actually committed.
    frame[0] = 1;
    frame[PROBE - 1] = 2;
    std::hint::black_box(&frame);
    frame[0] as usize + frame[PROBE - 1] as usize
}

#[test]
fn the_outer_pool_really_has_more_than_the_default_stack() {
    // The declared size above is only a promise; this is the observation. A
    // Rayon worker built from `ThreadPoolBuilder::new()` gets the std default
    // (2 MiB on the platforms ferx runs on), so touching a 4 MiB frame inside
    // `install` overflows unless the plan applied `FIT_RAYON_STACK_SIZE`.
    // `install` runs `op` on a pool worker, so this is the worker's stack, not
    // the caller's — provided the probe stays behind the `#[inline(never)]`
    // boundary above, which is what keeps that sentence true under optimisation.
    //
    // A regression here fails loudly but bluntly: a stack overflow aborts the
    // process rather than unwinding, so the whole test binary dies and its other
    // tests read as "not run". That is deliberate — the declared-size assertion
    // in the test above is the graceful half of the pair, and it is what names
    // the cause; this one is the observation that the declaration is real, and
    // there is no way to observe it without risking the overflow.
    let sum = PoolPlan::new(2, 1)
        .install(touch_a_frame_larger_than_the_default_stack)
        .expect("outer pool");
    assert_eq!(sum, 3);
}

// ── installing the outer pool ────────────────────────────────────────────────

#[test]
fn install_runs_the_closure_on_a_pool_of_replicates_width() {
    let plan = PoolPlan::new(3, 2);
    let width = plan.install(rayon::current_num_threads).expect("outer pool");
    assert_eq!(width, 3, "the outer pool is sized by `replicates`, not by the budget");
}

#[test]
fn apply_to_pins_the_inner_fit_thread_count() {
    let mut opts = FitOptions::default();
    PoolPlan::from_budget(8, 200).apply_to(&mut opts);
    assert_eq!(opts.threads, Some(1), "a bootstrap plan asks for single-threaded inner fits");

    let mut opts = FitOptions::default();
    PoolPlan::from_budget(8, 2).apply_to(&mut opts);
    assert_eq!(opts.threads, Some(4));
}

/// Exercise the actual routing, not just the cache: an override must not divert
/// two independently budgeted calls to one busy worker. Timeouts only guard
/// against regression deadlocks; successful runs do not sleep.
#[test]
fn identical_overrides_preserve_concurrent_fit_capacity() {
    use std::{sync::mpsc, thread, time::Duration, time::Instant};
    let options = FitOptions { threads: Some(1), ode_reltol: 1e-11, ..Default::default() };
    let (entered_tx, entered_rx) = mpsc::channel();
    thread::scope(|scope| {
        let mut releases = Vec::new();
        let mut handles = Vec::new();
        for _ in 0..2 {
            let (tx, rx) = mpsc::channel();
            releases.push(tx);
            let entered = entered_tx.clone();
            let opts = &options;
            handles.push(scope.spawn(move || {
                install_on_fit_pool(opts, move || {
                    assert_eq!(rayon::current_num_threads(), 1);
                    assert_eq!(
                        crate::ode::solver::effective_solver_options(Default::default()).reltol,
                        1e-11
                    );
                    entered.send(thread::current().id()).unwrap();
                    rx.recv_timeout(Duration::from_secs(10)).unwrap();
                })
                .unwrap();
            }));
        }
        let deadline = Instant::now() + Duration::from_secs(15);
        let receive_before_deadline =
            || entered_rx.recv_timeout(deadline.saturating_duration_since(Instant::now()));
        let first = receive_before_deadline();
        let second = receive_before_deadline();
        // Unblock both callers before asserting so a failing test joins cleanly.
        for tx in releases {
            let _ = tx.send(());
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_ne!(
            first.unwrap(),
            second.expect("second fit was serialized onto the first fit's pool")
        );
    });
}

#[test]
fn fit_routing_rejects_invalid_programmatic_ode_options() {
    for (options, field) in [
        (FitOptions { ode_reltol: f64::NAN, ..Default::default() }, "ode_reltol"),
        (FitOptions { ode_abstol: -1.0, ..Default::default() }, "ode_abstol"),
        (FitOptions { ode_max_steps: 0, ..Default::default() }, "ode_max_steps"),
    ] {
        let err = install_on_fit_pool(&options, || panic!("invalid options reached the fit"))
            .expect_err("invalid Rust API options");
        assert_eq!(err.code(), Some("E_ODE_SOLVER_OPTIONS"), "{err}");
        assert!(err.to_string().contains(field), "{err}");
    }
}

#[test]
fn nested_ode_scope_stays_on_the_enclosing_fit_pool() {
    use std::thread;
    let options = FitOptions { threads: Some(1), ode_reltol: 1e-11, ..Default::default() };
    let ov = options.ode_solver_override();
    let pool = fit_scope_pool(ov.into(), 1).expect("outer override pool");
    pool.install(|| {
        let outer_worker = thread::current().id();
        let nested_worker =
            with_fit_scope(&options, || thread::current().id()).expect("nested ODE scope");
        assert_eq!(nested_worker, outer_worker, "an internal SIR-style scope leased a second pool");
    });
}

// ── end-to-end: what the inner fit actually does with the plan ───────────────

fn one_cpt_model() -> CompiledModel {
    parse_model_string(crate::test_models::ONE_CPT_IV_3).expect("parse")
}

fn subject(id: &str, scale: f64) -> Subject {
    let obs_times = vec![0.5, 2.0, 8.0, 24.0];
    let observations = obs_times.iter().map(|t| scale * 10.0 / (1.0 + t)).collect();
    Subject {
        id: id.into(),
        doses: vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
        obs_times,
        observations,
        obs_cmts: vec![1, 1, 1, 1],
        cens: vec![0; 4],
        ..Default::default()
    }
}

/// Enough subjects that a 4-worker pool genuinely splits the per-subject loop,
/// so a thread-count-dependent reduction would show up.
fn population() -> Population {
    Population {
        subjects: (0..6).map(|i| subject(&format!("{}", i + 1), 0.8 + 0.1 * i as f64)).collect(),
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    }
}

fn short_fit_opts() -> FitOptions {
    FitOptions { outer_maxiter: 2, run_covariance_step: false, ..Default::default() }.quiet()
}

#[test]
fn a_single_threaded_plan_does_not_spawn_subject_level_workers() {
    let model = one_cpt_model();
    let pop = population();
    let mut opts = short_fit_opts();
    PoolPlan::from_budget(8, 200).apply_to(&mut opts);

    let result = fit(&model, &pop, &model.default_params, &opts).expect("fit");
    assert_eq!(
        result.n_threads_used, 1,
        "the inner fit must stay on one worker so it does not compete with the replicate loop"
    );
}

#[test]
fn a_pinned_plan_also_caps_a_multi_start_fit() {
    // The hazard `PoolPlan` exists for, in its worst form: a tool that pins
    // `threads_per_fit = 1` and also asks for several starts. The start fan-out
    // must run on the pinned pool, not on the full-width shared one underneath
    // every replicate — otherwise an 8-wide outer pool times an 8-wide shared
    // pool is 64-way oversubscription on 8 cores (#1115).
    let model = one_cpt_model();
    let pop = population();
    let mut opts = short_fit_opts();
    opts.n_starts = 3;
    PoolPlan::from_budget(8, 200).apply_to(&mut opts);
    assert_eq!(opts.threads, Some(1));

    let result = fit(&model, &pop, &model.default_params, &opts).expect("fit");
    assert_eq!(
        result.n_threads_used, 1,
        "a multi-start fit must honor the pinned thread count too, or a plan's \
         budget is silently multiplied by `n_starts`"
    );
}

/// #3768, through `fit()`: every start holds a `FIX` theta at the model's value, so the
/// result reports that value whichever start wins. Lives here for the fixture.
#[test]
fn a_multi_start_fit_reports_the_fixed_theta_of_the_model() {
    let mut model = one_cpt_model();
    model.default_params.theta_fixed[1] = true;
    let init = &model.default_params;
    let mut opts = short_fit_opts();
    opts.n_starts = 4;

    let result = fit(&model, &population(), init, &opts).expect("fit");
    // Packing goes through a log: 2.2e-16 measured, so 1e-14 leaves a factor of 45.
    let is_declared = |v: f64| (v / init.theta[1] - 1.0).abs() < 1e-14;
    assert_eq!(result.theta_fixed, init.theta_fixed);
    assert!(is_declared(result.theta[1]), "{:?} against {:?}", result.theta, init.theta);
    assert_eq!(result.starts.len(), 4);
    for s in &result.starts {
        assert!(is_declared(s.theta[1]), "start {}: {:?}", s.start, s.theta);
    }
}

/// The fit-level verdict that sits beside the #2867 summary when no start converged.
fn lines_contain_not_converged(warnings: &[String]) -> bool {
    warnings.iter().any(|w| w.starts_with("No multi-start run converged (3 starts)"))
}

/// #2867, through `fit()` itself: a multi-start fit returns one row per start, the selected
/// row is the returned result, and the summary line is there once — whichever start wins.
/// A single-start fit returns no rows and no line. Lives here for the fixture.
#[test]
fn a_multi_start_fit_reports_every_start_and_a_single_start_fit_none() {
    let model = one_cpt_model();
    let pop = population();
    let summary_lines = |r: &FitResult| -> Vec<String> {
        r.warnings.iter().filter(|w| w.starts_with("Multi-start: 3 starts")).cloned().collect()
    };

    let mut opts = short_fit_opts();
    opts.n_starts = 3;
    let multi = fit(&model, &pop, &model.default_params, &opts).expect("fit");
    assert_eq!(multi.starts.iter().map(|s| s.start).collect::<Vec<_>>(), vec![0, 1, 2]);
    let selected: Vec<_> = multi.starts.iter().filter(|s| s.selected).collect();
    assert_eq!(selected.len(), 1);
    assert!(multi.ofv.is_finite(), "premise: the fixture has an OFV");
    assert_eq!(selected[0].ofv, Some(multi.ofv));
    assert_eq!(selected[0].theta, multi.theta);
    assert_eq!(selected[0].converged, multi.converged);
    // The row's status is the start's own. The returned fit's can list more: the two-iteration
    // budget converges no start, and the fit-level "No multi-start run converged" note is
    // added after the rows are taken.
    assert!(!multi.converged, "premise: outer_maxiter = 2 converges no start");
    assert_eq!(selected[0].status.as_deref(), Some("not_converged"));
    // `convergence` is the start's own "did not converge" warning, a plain string on its
    // result: the row's status has it only because the start's warnings were classified
    // before the status was taken.
    assert_eq!(selected[0].status_reasons, vec!["budget_spent", "convergence"]);
    assert!(lines_contain_not_converged(&multi.warnings));
    assert!(multi.starts.iter().all(|s| s.error.is_none()));
    // Start 0 ran from the model file's values, the others from perturbed ones.
    assert_ne!(multi.starts[0].theta, multi.starts[1].theta);
    let lines = summary_lines(&multi);
    assert_eq!(lines.len(), 1, "{:?}", multi.warnings);
    assert!(lines[0].contains(&format!("(start {}", selected[0].start)), "{}", lines[0]);
    assert!(
        !multi.warnings.iter().any(|w| w.contains("best result from start")),
        "the line this replaces is gone: {:?}",
        multi.warnings
    );
    let entry = multi
        .warnings_structured
        .iter()
        .find(|w| w.message.starts_with("Multi-start: 3 starts"))
        .expect("the summary is in the structured warnings");
    assert_eq!(
        (&entry.severity, &entry.category),
        (&WarningSeverity::Info, &WarningCode::MultiStart)
    );

    // Reporting only: start 0 of the multi-start fit is the single-start fit, bit for bit.
    let single = fit(&model, &pop, &model.default_params, &short_fit_opts()).expect("fit");
    assert!(single.starts.is_empty());
    assert!(!single.warnings.iter().any(|w| w.starts_with("Multi-start")), "{:?}", single.warnings);
    assert_eq!(multi.starts[0].ofv.map(f64::to_bits), Some(single.ofv.to_bits()));
    assert_eq!(multi.starts[0].theta, single.theta);
}

#[test]
fn a_fit_names_a_pinned_thread_count_as_the_source_of_its_width() {
    // The `fit()` end of the #2800 wiring (#2813 review row 1): with one more worker than
    // subjects the subjects note fires, and it must say the width came from `threads`.
    // The environment cannot change this cell — a pin is never overridden by it — so the
    // test needs no `set_var`.
    let model = one_cpt_model();
    let pop = population();
    let mut opts = short_fit_opts();
    opts.threads = Some(pop.subjects.len() + 1);

    let result = fit(&model, &pop, &model.default_params, &opts).expect("fit");
    assert_eq!(result.n_threads_used, pop.subjects.len() + 1);
    let note = result
        .warnings
        .iter()
        .find(|w| w.contains("threads configured"))
        .unwrap_or_else(|| panic!("no subjects note in {:?}", result.warnings));
    assert!(note.contains("(pinned by `threads`)"), "{note}");
}

#[test]
fn a_fit_is_bit_identical_across_thread_counts() {
    // The reduction order guard from #703, re-pinned from the tool's angle: a
    // bootstrap that changes `threads_per_fit` must not change the estimates.
    let model = one_cpt_model();
    let pop = population();

    let run = |threads: usize| {
        let mut opts = short_fit_opts();
        PoolPlan::new(1, threads).apply_to(&mut opts);
        fit(&model, &pop, &model.default_params, &opts).expect("fit")
    };

    let one = run(1);
    let four = run(4);

    assert_eq!(one.n_threads_used, 1);
    assert_eq!(four.n_threads_used, 4);
    assert_eq!(one.ofv.to_bits(), four.ofv.to_bits(), "OFV differs: {} vs {}", one.ofv, four.ofv);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&one.theta), bits(&four.theta), "theta");
    assert_eq!(bits(&one.sigma), bits(&four.sigma), "sigma");
    assert_eq!(bits(one.omega.as_slice()), bits(four.omega.as_slice()), "omega");
    assert_eq!(one.n_iterations, four.n_iterations);
}

#[test]
fn a_fit_whose_every_start_is_refused_says_why() {
    // #1256: a search child seeded with an ω on the optimizer's rail is
    // refused by every start, and the runner's table showed only "All
    // multi-start fits failed" — the repair (regularise the seed) is a
    // different one from a fit that diverged, so the reason must survive.
    let model = one_cpt_model();
    let pop = population();
    let mut params = model.default_params.clone();
    params.omega = crate::types::OmegaMatrix::from_diagonal(
        &[6.144_212_353_328_21e-6],
        params.omega.eta_names.clone(),
    );
    let mut opts = short_fit_opts();
    opts.n_starts = 2;
    let err = fit(&model, &pop, &params, &opts).expect_err("every start is refused").to_string();
    assert!(err.starts_with("All multi-start fits failed: start 0:"), "{err}");
    assert!(err.contains("start 1:"), "{err}");
    assert!(
        err.contains("lower bound") || err.contains("rail"),
        "the engine's own reason is carried: {err}"
    );
}

// ── ambient parallel work runs on a ferx pool, not Rayon's global one (#1460) ─

#[test]
fn work_outside_a_fit_runs_on_a_ferx_pool_of_the_requested_width() {
    // The regression this exists to catch: a population-wide `par_iter` reached from
    // outside `fit()` (GAM screening, standalone SIR/covariance, the NCA pass) runs on
    // whatever pool the calling thread belongs to — off a worker, that is Rayon's global
    // pool, sized by Rayon at one thread per logical CPU. Measured on a 15-core host
    // after `configure_global_thread_pool(2)`: the bare `par_iter` ran 15 wide.
    //
    // A route back to the ambient pool is caught here on every host except one with
    // exactly 3 logical CPUs, where Rayon's global width would coincide with the request.
    // That gap is why the paired `tests/ambient_parallel_work.rs` exists: in a process of
    // its own it pins the same property against a *declared* width and proves the global
    // pool was never built at all, which no core count can fake.
    // Both routes to a pool are exercised, and which one a given width takes is a
    // property of the host: the shared default pool when it is already that wide (no new
    // threads at all), a lease from `fit()`'s own cache otherwise.
    // `effective_default_threads()` is the first by construction and `+ 5` cannot be,
    // on any machine.
    let shared = crate::api::effective_default_threads();
    for n in [shared, shared + 5, 3] {
        let (index, width) = install_on_pool_sized(n, || {
            (rayon::current_thread_index(), rayon::current_num_threads())
        });
        assert!(index.is_some(), "the closure did not run on a Rayon worker at width {n}");
        assert_eq!(width, n, "expected a {n}-worker ferx pool");
    }
}

#[test]
fn work_already_on_a_worker_stays_there_instead_of_nesting_a_pool() {
    // The other half: reached from inside a fit (or a tool's replicate pool), this must
    // not lease a second pool underneath the caller's budget — a `PoolPlan` that pinned
    // one thread per replicate would otherwise get `threads_per_fit` ignored by every
    // post-fit diagnostic.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let width = pool.install(|| install_on_pool_sized(3, rayon::current_num_threads));
    assert_eq!(width, 1, "an enclosing pool must be kept, not widened to the requested count");
}

// ── the fit scope reaches every worker, and only the call it belongs to (#426) ──

/// What each of 64 `par_iter` jobs read, slow enough that the pool's other workers steal.
fn jobs_read<T: Send>(read: impl Fn() -> T + Sync + Send) -> Vec<T> {
    (0..64)
        .into_par_iter()
        .map(|_| {
            std::thread::sleep(std::time::Duration::from_millis(1));
            read()
        })
        .collect()
}

fn lbfgs_warm() -> crate::estimation::inner_settings::InnerSettings {
    crate::estimation::inner_settings::InnerSettings {
        mode: crate::types::InnerOptimizer::Lbfgs,
        warm: true,
    }
}

/// T1: a pool leased for non-default inner settings starts every worker with them installed,
/// so the per-subject solves `par_iter` fans out read the call's solver, not the default.
/// Mutation: `FitScope::install_on_worker` skips the inner half → the jobs read `(Auto, false)`.
#[test]
fn a_scoped_pool_installs_the_inner_settings_on_every_worker() {
    use crate::estimation::inner_optimizer::current_inner_settings;
    let scope = FitScope { inner: lbfgs_warm(), ..Default::default() };
    let pool = fit_scope_pool(scope, 3).expect("scoped pool");
    let seen = pool.install(|| jobs_read(current_inner_settings));
    let wrong = seen.iter().filter(|s| **s != lbfgs_warm()).count();
    assert_eq!(wrong, 0, "{wrong}/64 jobs read other inner settings");
}

/// A verification leg's pool lifts `gradient = fd` for the call and for the jobs it fans out,
/// whether the options or the model asked for it, and for nothing else (#3721): not the caller
/// afterwards, and not a call nested inside it.
#[test]
fn an_exact_gradient_pool_lifts_forced_fd_for_its_own_work_only() {
    use crate::types::GradientMethod::{self, Fd};
    let lifted = FitScope { fd_lifted: true, ..Default::default() };
    assert!(!lifted.same_pool_key(&FitScope::default()), "never serves a fit that keeps fd");
    let mut fd_model = crate::test_helpers::analytical_model(Fd);
    for threads in [None, Some(3)] {
        for model_flag in [true, false] {
            fd_model.gradient_method = if model_flag { Fd } else { GradientMethod::Auto };
            let model = &fd_model;
            let options = FitOptions { threads, gradient_method: Fd, ..Default::default() };
            let forced = || GradientMethod::forced_fd(model);
            crate::pool::with_fit_scope(&options, || {
                assert!(forced(), "the fit's own scope");
                let exact = crate::pool::ExactGradientPool::lease(&options).expect("a pool");
                let (here, jobs, nested) = exact.run(|| {
                    let nested = crate::pool::with_fit_scope(&options, forced).expect("nested");
                    (forced(), jobs_read(forced), nested)
                });
                assert!(!here && jobs.iter().all(|f| !f), "{threads:?} {model_flag}");
                assert!(nested, "a nested call's own gradient = fd");
                assert!(forced() && jobs_read(forced).iter().all(|f| *f), "after");
            })
            .expect("runs");
        }
    }
}

/// T3, both arms of `with_fit_scope`'s run-inline predicate in one test, and the ODE twin.
///
/// (a) A call that asks for the *default* scope, made on a worker of a pool carrying another
/// call's scope, must leave that pool: its `par_iter` jobs run on the worker's siblings, which
/// read what their pool installed. Before #426 `with_fit_ode_scope` ran an empty request
/// inline on any worker — measured on `main` at `1f298774` with the ODE twin below: 43/64 jobs
/// read the enclosing `ode_reltol`. (b) A call asking for the *same* scope stays on the
/// enclosing worker rather than leasing a second full-width pool (in-fit SIR). (c) An empty
/// request on a plain worker carrying nothing keeps that worker's budget.
///
/// Mutations: inline on any worker for an empty request → (a) and its ODE twin die; drop the
/// carried-scope inline branch → (b) dies; always leave the worker on an empty request → (c)
/// dies.
#[test]
fn a_nested_fit_scope_runs_inline_only_on_a_worker_carrying_the_same_scope() {
    use crate::estimation::inner_optimizer::{current_inner_settings, InnerSettings};
    use crate::ode::solver::effective_solver_options;
    use std::thread;
    let width = 3;
    let lbfgs = FitOptions {
        threads: Some(width),
        inner_optimizer: crate::types::InnerOptimizer::Lbfgs,
        ebe_warm_start: true,
        ..Default::default()
    };
    let default_request = FitOptions { threads: Some(width), ..Default::default() };

    // (a) inner settings.
    let pool = fit_scope_pool(FitScope::of(&lbfgs), width).expect("outer pool");
    let (outer, nested) = pool.install(|| {
        let outer = jobs_read(current_inner_settings);
        let nested = with_fit_scope(&default_request, || jobs_read(current_inner_settings))
            .expect("nested scope");
        (outer, nested)
    });
    assert!(
        outer.iter().all(|s| *s == lbfgs_warm()),
        "premise: the enclosing pool's jobs read its scope"
    );
    let leaked = nested.iter().filter(|s| **s != InnerSettings::default()).count();
    assert_eq!(leaked, 0, "{leaked}/64 nested jobs read the enclosing inner settings");

    // (a), ODE twin.
    let tight = FitOptions { threads: Some(width), ode_reltol: 1e-11, ..Default::default() };
    let baked = crate::ode::OdeSolverOptions::default();
    let reltol = || effective_solver_options(baked).reltol;
    let pool = fit_scope_pool(FitScope::of(&tight), width).expect("ODE pool");
    let (outer, nested) = pool.install(|| {
        let outer = jobs_read(reltol);
        let nested = with_fit_scope(&default_request, || jobs_read(reltol)).expect("nested");
        (outer, nested)
    });
    assert!(outer.iter().all(|r| *r == 1e-11), "premise: ODE pool");
    let leaked = nested.iter().filter(|r| **r == 1e-11).count();
    assert_eq!(leaked, 0, "{leaked}/64 nested jobs read the enclosing ode_reltol");

    // (b) the same scope stays on the enclosing worker.
    let pool = fit_scope_pool(FitScope::of(&lbfgs), width).expect("same-scope pool");
    pool.install(|| {
        let here = thread::current().id();
        let nested = with_fit_scope(&lbfgs, || thread::current().id()).expect("nested");
        assert_eq!(nested, here, "a same-scope nested call leased a second pool");
    });

    // (c) an empty request on a plain one-worker pool keeps its width.
    let plain = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let kept = plain
        .install(|| with_fit_scope(&default_request, rayon::current_num_threads).expect("nested"));
    assert_eq!(kept, 1, "an enclosing plain pool must be kept");
}

/// What a job queued on a one-worker `pool` reads while that worker is blocked in `nested`.
///
/// `rayon::join` runs `nested` on the pool's only worker and queues `read`; a worker blocked in
/// a cross-pool `install` keeps executing its own pool's queued jobs while it waits, so on a
/// one-worker pool `read` can only run there, mid-`nested`. Deterministic for that reason.
fn read_while_blocked<T: Send>(
    pool: &rayon::ThreadPool, nested: impl FnOnce() + Send, read: impl FnOnce() -> T + Send,
) -> T {
    pool.install(|| {
        rayon::join(
            || {
                nested();
            },
            read,
        )
        .1
    })
}

fn block_a_while() {
    std::thread::sleep(std::time::Duration::from_millis(200));
}

/// #1801 review finding 1 (and 2): a nested fit-scoped call must not arm its scope on the
/// calling thread across the cross-pool `install` it makes, because the calling worker runs its
/// own pool's queued jobs while it waits, and those jobs belong to *its* pool's scope. Found by
/// the round-1 probe: a job stolen during `install_on_fit_pool(&FitOptions::default(), …)` on
/// an `(Lbfgs, warm)` worker read `(Auto, false)`.
///
/// Rows: `install_on_fit_pool` and `with_fit_scope` × the inner and the ODE half, plus a whole
/// default `fit()` (whose pre-pool ODE guard is the second, `fit_unstamped`-level arm).
/// Mutations: arm before `install` in `install_on_fit_pool` → its two rows die; the same in
/// `with_fit_scope` → its two rows; keep `fit_unstamped`'s ODE guard alive across the pool →
/// the `fit()` row.
#[test]
fn a_job_stolen_during_a_nested_scoped_call_reads_its_own_pools_scope() {
    use crate::estimation::inner_optimizer::current_inner_settings;
    use crate::ode::solver::effective_solver_options;
    let default_request = FitOptions::default();
    let baked = crate::ode::OdeSolverOptions::default();
    let reltol = move || effective_solver_options(baked).reltol;

    let inner_pool = fit_scope_pool(FitScope { inner: lbfgs_warm(), ..Default::default() }, 1)
        .expect("inner pool");
    let tight = FitOptions { ode_reltol: 1e-11, ..Default::default() };
    let ode_pool = fit_scope_pool(FitScope::of(&tight), 1).expect("ODE pool");

    let fit_pool_inner = read_while_blocked(
        &inner_pool,
        || {
            install_on_fit_pool(&default_request, block_a_while).expect("nested");
        },
        current_inner_settings,
    );
    let scope_inner = read_while_blocked(
        &inner_pool,
        || {
            with_fit_scope(&default_request, block_a_while).expect("nested");
        },
        current_inner_settings,
    );
    let fit_pool_ode = read_while_blocked(
        &ode_pool,
        || {
            install_on_fit_pool(&default_request, block_a_while).expect("nested");
        },
        reltol,
    );
    let scope_ode = read_while_blocked(
        &ode_pool,
        || {
            with_fit_scope(&default_request, block_a_while).expect("nested");
        },
        reltol,
    );
    let model = one_cpt_model();
    let pop = population();
    let whole_fit_ode = read_while_blocked(
        &ode_pool,
        || {
            fit(&model, &pop, &model.default_params, &short_fit_opts()).expect("nested fit");
        },
        reltol,
    );
    assert_eq!(
        (fit_pool_inner, scope_inner),
        (lbfgs_warm(), lbfgs_warm()),
        "(install_on_fit_pool, with_fit_scope): a stolen job read the nested call's inner settings"
    );
    assert_eq!(
        (fit_pool_ode, scope_ode, whole_fit_ode),
        (1e-11, 1e-11, 1e-11),
        "(install_on_fit_pool, with_fit_scope, fit): a stolen job read the nested call's ODE settings"
    );
}

/// A phase run on the tighter ODE scope's own pool — the covariance step's stencil, the settle
/// check, the stagnation guard's decrement — leaves that pool's workers holding no buffer
/// (#3077): the pool is cached for the next caller, and a phase boundary on the fit's pool
/// cannot reach it. What the release clears, plan handles included, is pinned in ferx-model
/// (`releasing_on_a_pool_leaves_every_worker_empty`, #3041); this pins that the scope runs it.
/// Mutation: drop the `release_pool_thread_caches` call from `with_fit_scope_ode` -> the second
/// visit finds the first one's buffers on both workers.
#[test]
fn a_tighter_ode_scope_leaves_its_pools_workers_empty() {
    use crate::parser::model_parser::rhs_regcode::kernel_jit::{give, thread_cache_count};
    let options = crate::types::FitOptions { threads: Some(2), ..Default::default() };
    // An override no other test arms, so the cached pool this leases is this test's alone.
    let tight = crate::ode::solver::OdeSolverOverride {
        reltol: Some(3.077e-9),
        abstol: Some(3.077e-11),
        ..Default::default()
    };
    let (filled, before) = crate::pool::with_fit_scope_ode(&options, tight, || {
        assert_eq!(rayon::current_num_threads(), 2, "fixture: the scope's own pool");
        rayon::broadcast(|_| give(vec![0.0; 1 << 12]));
        (rayon::broadcast(|_| thread_cache_count()), std::thread::current().id())
    })
    .expect("the tighter scope");
    assert!(filled.iter().all(|&n| n >= 1), "fixture: each worker holds some: {filled:?}");
    // The next caller of the same scope leases the same idle pool.
    let (after, again) = crate::pool::with_fit_scope_ode(&options, tight, || {
        let ids = rayon::broadcast(|_| std::thread::current().id());
        (rayon::broadcast(|_| thread_cache_count()), ids)
    })
    .expect("the tighter scope");
    assert!(again.contains(&before), "fixture: the cached pool is the one leased again");
    assert_eq!(after, vec![0, 0], "the scope's workers were left empty");
}
