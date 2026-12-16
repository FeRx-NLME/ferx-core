//! #3152: `type = rtte, clock = forward` with an ODE-accumulated `hazard = ...` against its
//! analytic `family` twin, on the first 20 subjects of the bundled RTTE data. The ODE side
//! integrates the hazard as an appended `[odes]` state and scores each gap as `H(tₖ) − H(tₖ₋₁)`;
//! the analytic side scores the closed form. Equal objectives at the start (`maxiter = 0`) pin
//! the value; equal optima pin the gradient, which runs through the same scorer over dual
//! numbers. Exponential is a constant hazard; Weibull (shape 1.5) varies in time through `TIME`.
//! Left truncation is twinned too, and so is `simulate()`'s recurrent stream (#3224).
//! #3507: `clock = reset` with an ODE hazard reading the gap clock `TSLE`, against the analytic
//! `family = weibull, clock = reset`: the fit and `simulate()`'s stream.
//!
//! Tier 2 (the converged pairs: Tier 3).

#[cfg(feature = "survival")]
mod pkrtte_ode {
    use ferx_core::api::read_population_for;
    use ferx_core::parser::model_parser::parse_model_string;
    use ferx_core::types::ObsRecord;
    use ferx_core::{fit, FitOptions, FitResult};

    /// The analytic event model, or its `[odes]` transcription when `ode` is set: one inert
    /// state, and the `[error_model]` an ODE model needs, with no Gaussian row to score.
    fn model(params: &str, indiv: &str, family: &str, hazard: &str, ode: bool) -> String {
        model_on(params, indiv, family, hazard, ode, "forward")
    }

    /// [`model`] under `clock`.
    fn model_on(
        params: &str, indiv: &str, family: &str, hazard: &str, ode: bool, clock: &str,
    ) -> String {
        let head = format!("[event_model]\n  cmt = 2\n  type = rtte\n  clock = {clock}\n");
        if !ode {
            return format!("{params}{head}{family}");
        }
        let params = params.replace("[parameters]\n", "[parameters]\n  sigma SIG ~ 0.1 FIX\n");
        format!(
            "{params}[individual_parameters]\n{indiv}[structural_model]\n  \
             ode(obs_cmt=x, states=[x])\n[odes]\n  d/dt(x) = 0\n[error_model]\n  \
             DV ~ additive(SIG)\n{head}  hazard = {hazard}\n"
        )
    }

    /// `entry`: each subject enters (left truncation) halfway to its first record.
    fn run(src: &str, data: &str, maxiter: usize, entry: bool) -> FitResult {
        run_at(src, data, maxiter, entry, 1e-8)
    }

    /// [`run`] at `ode_reltol` (`ode_abstol` a hundredth of it).
    fn run_at(src: &str, data: &str, maxiter: usize, entry: bool, reltol: f64) -> FitResult {
        let m = parse_model_string(src).unwrap_or_else(|e| panic!("parses: {e}\n{src}"));
        let path = format!("{}/data/{data}", env!("CARGO_MANIFEST_DIR"));
        let (mut pop, _) = read_population_for(&m, &None, &path, None, None, None, &[]).unwrap();
        pop.subjects.truncate(20);
        for s in pop.subjects.iter_mut().filter(|_| entry) {
            if let Some(ObsRecord::Event { time, entry_time, .. }) = s.obs_records.first_mut() {
                *entry_time = *time / 2.0;
            }
        }
        // The Weibull start gap falls 7e-3 → 1.7e-4 → 3.1e-6 → 4.6e-8 at `ode_reltol` 1e-4 → 1e-6
        // → 1e-8 → 1e-10 (200 subjects, Linux x86_64): the ODE twin's integration error, not
        // the scoring. 1e-8 keeps it under the bound at a fifth of 1e-10's cost.
        let o = FitOptions {
            outer_maxiter: maxiter,
            run_covariance_step: false,
            ode_reltol: reltol,
            ode_abstol: reltol * 1e-2,
            ..FitOptions::default()
        };
        fit(&m, &pop, &m.default_params, &o).expect("fit runs")
    }

    /// The start per PR; the converged pair (a fit loop) under `slow-tests`. The exact gradient
    /// is pinned per PR by `survival::ode_hazard_exact_tests`.
    const BUDGETS: &[usize] = if cfg!(feature = "slow-tests") { &[0, 200] } else { &[0] };

    /// `|ΔOFV| < tol` and `|Δθ| < tol·|θ|` at each budget in `budgets`.
    fn assert_twins(p: [&str; 4], data: &str, budgets: &[usize], tol: f64, entry: bool) {
        assert_twins_on(p, data, budgets, tol, entry, "forward", 1e-8);
    }

    /// [`assert_twins`] under `clock`, the ODE twin at `ode_reltol` `reltol`.
    fn assert_twins_on(
        p: [&str; 4], data: &str, budgets: &[usize], tol: f64, entry: bool, clock: &str,
        reltol: f64,
    ) {
        let [params, indiv, family, hazard] = p;
        for &maxiter in budgets {
            let a =
                run(&model_on(params, indiv, family, hazard, false, clock), data, maxiter, entry);
            let ode = model_on(params, indiv, family, hazard, true, clock);
            let o = run_at(&ode, data, maxiter, entry, reltol);
            assert!(a.theta.iter().chain(&o.theta).all(|v| v.is_finite()), "{data}: θ finite");
            let dth =
                a.theta.iter().zip(&o.theta).map(|(x, y)| ((x - y) / x).abs()).fold(0.0, f64::max); // nan-ok: θ asserted finite above; every θ bound is > 0
            eprintln!(
                "{data} maxiter {maxiter}: |ΔOFV| {:.2e}, worst rel θ {dth:.2e}",
                (a.ofv - o.ofv).abs()
            );
            assert_eq!(a.converged, o.converged, "{data} maxiter {maxiter}: converged");
            assert!(
                (a.ofv - o.ofv).abs() < tol,
                "{data} maxiter {maxiter}: {} vs {}",
                a.ofv,
                o.ofv
            );
            assert!(dth < tol, "{data} maxiter {maxiter}: θ {:?} vs {:?}", a.theta, o.theta);
        }
    }

    #[test]
    fn exponential_ode_hazard_matches_its_family() {
        let p = [
            "[parameters]\n  theta TVLAMBDA(0.15, 0.001, 10.0)\n  omega ETA_LAMBDA ~ 0.09\n",
            "  LAMBDA = TVLAMBDA * exp(ETA_LAMBDA)\n",
            "  family = exponential\n  scale = TVLAMBDA * exp(ETA_LAMBDA)\n",
            "LAMBDA",
        ];
        assert_twins(p, "rtte_exponential.csv", BUDGETS, BOUND_EXP, false);
    }

    const WEIBULL: [&str; 4] = [
        "[parameters]\n  theta TVSCALE(5.0, 0.1, 100.0)\n  theta TVSHAPE(1.5, 0.1, 10.0)\n  \
         omega ETA_SCALE ~ 0.09\n",
        "  SCALE = TVSCALE * exp(ETA_SCALE)\n  SHAPE = TVSHAPE\n",
        "  family = weibull\n  scale = TVSCALE * exp(ETA_SCALE)\n  shape = TVSHAPE\n",
        "(SHAPE / SCALE) * (TIME / SCALE)^(SHAPE - 1)",
    ];

    #[test]
    fn weibull_ode_hazard_matches_its_family() {
        assert_twins(WEIBULL, "rtte_weibull_reset.csv", BUDGETS, BOUND_WEIBULL, false);
    }

    /// Left truncation (#3152 asks for it): each subject's first gap is `H(t₁) − H(entry)`, read
    /// off the ODE twin's solve at the entry. The entry moves the objective, so it is live.
    /// Measured |ΔOFV| 4.20e-7 (Linux x86_64), under the Weibull bound.
    #[test]
    fn left_truncation_matches_its_family() {
        assert_twins(WEIBULL, "rtte_weibull_reset.csv", &[0], BOUND_WEIBULL, true);
        let [params, indiv, family, hazard] = WEIBULL;
        let src = model(params, indiv, family, hazard, false);
        let ofv = |entry| run(&src, "rtte_weibull_reset.csv", 0, entry).ofv;
        assert!((ofv(true) - ofv(false)).abs() > 1.0, "the entry is live");
    }

    // Measured (Linux x86_64, `ci-test`), worst of |ΔOFV| and relative |Δθ|: exponential 1.48e-8
    // (θ at the optimum; |ΔOFV| 0 and 1.1e-13), Weibull 8.22e-7 (|ΔOFV| at the optimum; 6.30e-7 at
    // the start). About 13× and 12×.
    const BOUND_EXP: f64 = 2e-7;
    const BOUND_WEIBULL: f64 = 1e-5;

    /// The simulated event rows of `src` on the first 20 subjects, `n_sim` replicates to a horizon
    /// of 20, under one seed.
    fn simulate(src: &str, data: &str, ode_reltol: Option<f64>) -> Vec<(String, f64, bool)> {
        let mut m = parse_model_string(src).unwrap_or_else(|e| panic!("parses: {e}\n{src}"));
        if let (Some(ode), Some(rtol)) = (m.ode_spec.as_mut(), ode_reltol) {
            ode.solver_opts.reltol = rtol;
            ode.solver_opts.abstol = rtol * 1e-2;
        }
        let path = format!("{}/data/{data}", env!("CARGO_MANIFEST_DIR"));
        let (mut pop, _) = read_population_for(&m, &None, &path, None, None, None, &[]).unwrap();
        pop.subjects.truncate(20);
        let o = ferx_core::SimulateOptions {
            horizon: Some(20.0),
            seed: Some(3224),
            ..Default::default()
        };
        let rows = ferx_core::simulate_with_options(&m, &pop, &m.default_params, 3, &o).unwrap();
        rows.into_iter()
            .filter_map(|r| match r.outcome {
                ferx_core::types::SimOutcome::Event { time, observed } => {
                    Some((r.id, time, observed))
                }
                _ => None,
            })
            .collect()
    }

    /// #3224: `simulate()` draws a clock-forward RTTE stream on an ODE hazard by walking the
    /// threshold search through each event. On the Weibull twin (a hazard that varies in `TIME`
    /// and reads no PK) it draws the analytic stream's events, draw for draw: the same rows, the
    /// same flags, the same times to the ODE solve's tolerance. A walk that restarted `H` at an
    /// event, or that skipped an event's uniform, would put the rows out of step.
    #[test]
    fn simulating_it_draws_the_analytic_stream() {
        let [params, indiv, family, hazard] = WEIBULL;
        let data = "rtte_weibull_reset.csv";
        let a = simulate(&model(params, indiv, family, hazard, false), data, None);
        let o = simulate(&model(params, indiv, family, hazard, true), data, Some(1e-10));
        let events = a.iter().filter(|r| r.2).count();
        assert!(events > 100, "{events} events: the streams recur");
        assert_eq!(a.len(), o.len(), "the same number of rows");
        let mut worst = 0.0_f64;
        for (x, y) in a.iter().zip(&o) {
            assert_eq!((&x.0, x.2), (&y.0, y.2), "row {x:?} vs {y:?}");
            assert!(x.1.is_finite() && y.1.is_finite(), "{x:?} vs {y:?}");
            worst = worst.max((x.1 - y.1).abs());
        }
        eprintln!("{events} events over {} rows, worst |Δt| {worst:.2e}", a.len());
        assert!(worst < BOUND_SIM_T, "worst |Δt| {worst:.2e}");
    }

    // Measured (macOS arm64; no fit, so no libm-sensitive optimum): worst |Δt| 9.14e-7 at
    // `ode_reltol` 1e-10, over 540 events. About 11×.
    const BOUND_SIM_T: f64 = 1e-5;

    /// `vpc_rtte()` reaches the ODE stream through `simulate()`: on the Weibull twin, same seed,
    /// its MCF band matches the analytic model's at all but a few grid times.
    #[test]
    fn vpc_rtte_runs_and_matches_the_analytic_band() {
        let [params, indiv, family, hazard] = WEIBULL;
        let band = |src: &str| {
            let m = parse_model_string(src).unwrap();
            let path = format!("{}/data/rtte_weibull_reset.csv", env!("CARGO_MANIFEST_DIR"));
            let (mut pop, _) =
                read_population_for(&m, &None, &path, None, None, None, &[]).unwrap();
            pop.subjects.truncate(20);
            let o = ferx_core::api::VpcRtteOptions {
                n_sim: 40,
                sim: ferx_core::SimulateOptions { seed: Some(3224), ..Default::default() },
                ..Default::default()
            };
            let v =
                ferx_core::api::vpc_rtte(&m, &pop, &m.default_params, &o).expect("vpc_rtte runs");
            let mcf = &v.strata[0].mcf;
            (mcf.grid.clone(), [mcf.lo.clone(), mcf.med.clone(), mcf.hi.clone()])
        };
        let (ga, a) = band(&model(params, indiv, family, hazard, false));
        let (go, o) = band(&model(params, indiv, family, hazard, true));
        assert_eq!(ga, go, "the same grid");
        let (mut worst, mut differ, mut n) = (0.0_f64, 0usize, 0usize);
        for (x, y) in a.iter().flatten().zip(o.iter().flatten()) {
            let (x, y) = (x.expect("band defined"), y.expect("band defined"));
            assert!(x.is_finite() && y.is_finite(), "{x} vs {y}");
            worst = worst.max((x - y).abs());
            differ += usize::from((x - y).abs() > 1e-12);
            n += 1;
        }
        eprintln!(
            "{} grid times, {differ}/{n} band entries differ, worst |Δ| {worst:.2e}",
            ga.len()
        );
        // Measured (macOS arm64): 6/702 entries differ, worst 4.75e-2 = one event on one of the
        // 20 subjects. Event times agree to ~1e-6 (`simulating_it_draws_the_analytic_stream`),
        // so a step of a replicate's MCF can land on the other side of a grid time and move a
        // band quantile. 2% is ~2.3× the measured fraction.
        assert!(n > 0 && differ * 50 < n, "{differ}/{n} band entries differ");
    }

    /// #3507: a gap-clock stream has no pre-flight event count; the walk's event cap bounds it.
    /// Both cases are finite streams a count read off one clock, or off the first gap, skipped:
    /// - a shape-2 gap hazard of scale `s = 0.01`, `H(τ) = (τ/s)²`, expects ~2400 renewals per
    ///   subject by the horizon, though `H(20)` on the recorded events' clock is past the 1e6 cap
    ///   (a `H(horizon)` guard skipped subject 2 at ~2.25e6);
    /// - `K·exp(−K·TIME)/(1 + TSLE)` at `K = 1e8` integrates to at most 1 over the whole
    ///   stream, so it expects at most one event per subject, though its first median gap,
    ///   ~`ln(1/(1 − ln 2))/K`, is under `horizon / 1e6` (a `horizon / median gap` guard skipped
    ///   every subject). The hazard is nonzero at `t = 0`: a `TSLE·…` pulse is 0 there, and the
    ///   solver's error estimate steps over a pulse that narrow.
    #[test]
    fn a_gap_clock_stream_is_not_skipped_by_a_stationary_count() {
        let run = |p: &str, indiv: &str, hazard: &str, n: usize| {
            let src = model_on(p, indiv, "", hazard, true, "reset");
            let m = parse_model_string(&src).unwrap();
            let path = format!("{}/data/rtte_exponential.csv", env!("CARGO_MANIFEST_DIR"));
            let (mut pop, _) =
                read_population_for(&m, &None, &path, None, None, None, &[]).unwrap();
            pop.subjects.truncate(n);
            let o = ferx_core::SimulateOptions {
                horizon: Some(20.0),
                seed: Some(3507),
                ..Default::default()
            };
            ferx_core::api::simulate_with_options_diag(&m, &pop, &m.default_params, 1, &o).unwrap()
        };
        let events = |o: &ferx_core::api::SimulationOutput| {
            o.results
                .iter()
                .filter(|r| {
                    matches!(r.outcome, ferx_core::types::SimOutcome::Event { observed: true, .. })
                })
                .count()
        };
        let weibull =
            run("[parameters]\n  theta TVS(0.01, 1e-9, 1.0)\n", "  S = TVS\n", "2 * TSLE / S^2", 2);
        eprintln!("weibull: {} events, warnings {:?}", events(&weibull), weibull.warnings);
        // Measured (macOS arm64, seed 3507): 4582 events over the two subjects.
        assert!(weibull.warnings.is_empty(), "{:#?}", weibull.warnings);
        assert!(
            (4000..6000).contains(&events(&weibull)),
            "~2400 per subject: {}",
            events(&weibull)
        );
        let k = 1e8_f64;
        assert!(
            (1.0 / (1.0 - std::f64::consts::LN_2)).ln() / k < 20.0 / 1e6,
            "premise: the first median gap is under horizon / 1e6"
        );
        let decaying = run(
            &format!("[parameters]\n  theta TVK({k:e}, 1.0, 1e9)\n"),
            "  K = TVK\n",
            "K * exp(-K * TIME) / (1 + TSLE)",
            100,
        );
        eprintln!("decaying: {} events, warnings {:?}", events(&decaying), decaying.warnings);
        assert!(decaying.warnings.is_empty(), "{:#?}", decaying.warnings);
        // Measured (macOS arm64, seed 3507): 101 events over the 100 subjects.
        assert!((60..140).contains(&events(&decaying)), "~1 per subject: {}", events(&decaying));
        assert_eq!(decaying.results.len(), events(&decaying) + 100, "one censor row each");
    }

    /// #762 on the ODE stream: a hazard expecting ~1e8 events before the horizon is skipped by
    /// the pre-flight read of `H(horizon)`, so each subject keeps one censor row and one warning
    /// instead of walking a million crossings.
    #[test]
    fn a_degenerate_ode_hazard_is_skipped() {
        let p = "[parameters]\n  theta TVH(5.0e6, 0.001, 1.0e8)\n";
        let m = parse_model_string(&model(p, "  H = TVH\n", "", "H", true)).unwrap();
        let path = format!("{}/data/rtte_exponential.csv", env!("CARGO_MANIFEST_DIR"));
        let (mut pop, _) = read_population_for(&m, &None, &path, None, None, None, &[]).unwrap();
        pop.subjects.truncate(2);
        let o = ferx_core::SimulateOptions { horizon: Some(20.0), ..Default::default() };
        let out =
            ferx_core::api::simulate_with_options_diag(&m, &pop, &m.default_params, 1, &o).unwrap();
        let rows: Vec<_> = out.results.iter().map(|r| (r.time, &r.outcome)).collect();
        assert_eq!(out.results.len(), 2, "{rows:?}");
        assert!(out.results.iter().all(|r| matches!(
            r.outcome,
            ferx_core::types::SimOutcome::Event { time: 20.0, observed: false }
        )));
        assert_eq!(out.warnings.len(), 2, "{:#?}", out.warnings);
        assert!(
            out.warnings
                .iter()
                .all(|w| w.starts_with("W_RTTE_DEGENERATE")
                    && w.contains("~1.000e8 events expected")),
            "{:#?}",
            out.warnings
        );
    }

    /// The Weibull twin on the gap clock (#3507): the ODE hazard reads `TSLE`, the time since
    /// the previous record, and the analytic side scores `family = weibull, clock = reset`.
    const WEIBULL_GAP: [&str; 4] =
        [WEIBULL[0], WEIBULL[1], WEIBULL[2], "(SHAPE / SCALE) * (TSLE / SCALE)^(SHAPE - 1)"];

    #[test]
    fn weibull_gap_clock_hazard_matches_its_clock_reset_family() {
        assert_twins_on(WEIBULL_GAP, GAP_DATA, &[0], BOUND_GAP, false, "reset", GAP_RTOL);
        if cfg!(feature = "slow-tests") {
            assert_twins_on(WEIBULL_GAP, GAP_DATA, &[200], BOUND_GAP_OPT, false, "reset", GAP_RTOL);
        }
    }

    /// Convention B on the gap clock: the first sojourn runs on absolute time from 0 and is
    /// conditioned on the entry, as the analytic clock-reset likelihood scores it (#740).
    #[test]
    fn gap_clock_left_truncation_matches_its_family() {
        assert_twins_on(WEIBULL_GAP, GAP_DATA, &[0], BOUND_GAP, true, "reset", GAP_RTOL);
    }

    /// The gap clock is live: the same hazard on `TIME` under `clock = reset` scores what
    /// `clock = forward` scores (one solve, `H(tₖ) − H(tₖ₋₁)`), and reading `TSLE` instead moves
    /// the objective.
    #[test]
    fn the_gap_clock_moves_the_objective() {
        let [params, indiv, family, hazard] = WEIBULL;
        let data = "rtte_weibull_reset.csv";
        let ofv = |hazard: &str, clock: &str| {
            run(&model_on(params, indiv, family, hazard, true, clock), data, 0, false).ofv
        };
        let forward = ofv(hazard, "forward");
        assert_eq!(ofv(hazard, "reset").to_bits(), forward.to_bits(), "TIME: reset = forward");
        let gap = ofv(WEIBULL_GAP[3], "reset");
        eprintln!("forward {forward:.6}, gap clock {gap:.6}");
        assert!(gap.is_finite() && (gap - forward).abs() > 1.0, "{gap} vs {forward}");
    }

    /// #3507: `simulate()` restarts the gap clock at each crossing it draws. On the Weibull twin
    /// it draws the analytic clock-reset stream event for event: the same rows, flags and times
    /// to the solve's tolerance. A walk that kept the recorded events' clock, or never restarted
    /// it, draws the clock-forward stream instead, which the last assertion tells apart.
    #[test]
    fn simulating_the_gap_clock_draws_the_clock_reset_stream() {
        let [params, indiv, family, hazard] = WEIBULL_GAP;
        let sim = |ode: bool, hazard: &str| {
            let src = model_on(params, indiv, family, hazard, ode, "reset");
            simulate(&src, GAP_DATA, ode.then_some(1e-10))
        };
        let a = sim(false, hazard);
        let o = sim(true, hazard);
        let events = a.iter().filter(|r| r.2).count();
        assert!(events > 100, "{events} events: the streams recur");
        assert_eq!(a.len(), o.len(), "the same number of rows");
        let mut worst = 0.0_f64;
        for (x, y) in a.iter().zip(&o) {
            assert_eq!((&x.0, x.2), (&y.0, y.2), "row {x:?} vs {y:?}");
            assert!(x.1.is_finite() && y.1.is_finite(), "{x:?} vs {y:?}");
            worst = worst.max((x.1 - y.1).abs());
        }
        eprintln!("{events} events over {} rows, worst |Δt| {worst:.2e}", a.len());
        // Measured (macOS arm64): worst |Δt| 9.73e-7 over 264 events, under `BOUND_SIM_T`.
        assert!(worst < BOUND_SIM_T, "worst |Δt| {worst:.2e}");
        let forward = sim(true, WEIBULL[3]);
        assert_ne!(forward, o, "the restarting clock draws another stream");
    }

    const GAP_DATA: &str = "rtte_weibull_reset.csv";

    // Each gap restarts `TSLE` at 0, where a shape-1.5 hazard has its `√τ` kink, so the ODE twin's
    // error grows with the gap count: |ΔOFV| at the start 4.65e-4 at `ode_reltol` 1e-8, and per
    // subject it falls with the tolerance (3.3e-5 / 3.5e-7 / 1.3e-8 on subject 1 at 1e-8 / 1e-10
    // / 1e-12): the integration error, not the scoring. At 1e-12 (macOS arm64): |ΔOFV| 9.6e-9 at
    // the start, 7.0e-8 with left truncation (14×); at the optimum |ΔOFV| 1.6e-7 and worst
    // relative θ 2.46e-5 (4×), the ODE side's optimizer stopping on FD gradients (the dual walks
    // decline a gap clock).
    const GAP_RTOL: f64 = 1e-12;
    const BOUND_GAP: f64 = 1e-6;
    const BOUND_GAP_OPT: f64 = 1e-4;
}
