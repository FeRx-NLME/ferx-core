//! Tier-2 smoke tests for the Phase 5 CTMM (continuous-time Markov) endpoint
//! (Track D, #759).
//!
//! These exercise the public parse / `fit()` boundary. They are NOT gated with
//! `slow-tests` — every fit runs `outer_maxiter = 3` and returns immediately. A
//! full-convergence anchor (vs. R `msm`, per the plan §14.9) is a Tier-3
//! follow-up; the numerical CTMM kernel is already anchored to closed form in
//! `src/markov`.
//!
//! The whole module is behind `#[cfg(feature = "markov")]` so the file compiles
//! (contributing no tests) on a PR that does not enable the feature.

mod common;

#[cfg(feature = "markov")]
mod ctmm_smoke {
    use crate::common;
    use ferx_core::api::check_model_options;
    use ferx_core::diagnostics::Diagnostic;
    use ferx_core::parser::model_parser::parse_model_string;
    use ferx_core::types::EstimationMethod;
    use ferx_core::{fit, fit_from_files, EndpointLikelihood, FitOptions};

    /// Fixed-effects (n_eta = 0) two-state CTMM — the R `msm` analogue.
    const FIXED_MODEL: &str = r"
[parameters]
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01)
  transition asleep -> awake  = exp(LQ10)
";

    /// Mixed-effects: a per-subject random effect on the awake→asleep intensity.
    const MIXED_MODEL: &str = r"
[parameters]
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  omega ETA_Q ~ 0.1

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01 + ETA_Q)
  transition asleep -> awake  = exp(LQ10)
";

    fn smoke_opts() -> FitOptions {
        FitOptions { outer_maxiter: 3, ..Default::default() }
    }

    fn has_error(diags: &[Diagnostic], code: &str) -> bool {
        diags.iter().any(|d| d.code == code)
    }

    /// The parser recognises `[markov_model]` and registers a `Ctmm` endpoint carrying the
    /// declared DV-code table, on its CMT.
    #[test]
    fn ctmm_model_parses() {
        let model = parse_model_string(FIXED_MODEL).expect("FIXED_MODEL must parse");
        match model.endpoints.get(&5) {
            Some(EndpointLikelihood::Ctmm { n_states, state_codes, .. }) => {
                assert_eq!(*n_states, 2);
                assert_eq!(state_codes, &vec![0, 1]);
            }
            other => panic!("expected a Ctmm endpoint for CMT=5, got {other:?}"),
        }
        assert_eq!(model.n_theta, 2, "n_theta should be LQ01 + LQ10");
        assert_eq!(model.n_eta, 0, "fixed-effects model has no η");
    }

    /// Fixed-effects CTMM read from CSV through the real datareader (so `DiscreteState`
    /// routing on CMT 5 is exercised) and fit end-to-end to a finite OFV.
    #[test]
    fn ctmm_fixed_effects_reads_and_fits() {
        let res = fit_from_files(
            "examples/ctmm_2state.ferx",
            Some("data/ctmm_2state.csv"),
            None,
            Some(smoke_opts()),
        )
        .expect("fixed-effects CTMM fit_from_files must return Ok");
        assert!(res.ofv.is_finite(), "OFV must be finite, got {}", res.ofv);
    }

    /// A mixed-effects fit runs a few FOCEI FD-Laplace iterations and returns a finite OFV —
    /// exercises the generator's η dependence through the FD-Hessian interaction site.
    #[test]
    fn ctmm_mixed_effects_runs() {
        let model = parse_model_string(MIXED_MODEL).unwrap();
        // 6 subjects × 3 state observations each (the X covariate is unused by the CTMM).
        let subjects: Vec<(f64, Vec<(f64, u8)>)> = vec![
            (0.0, vec![(0.0, 0), (1.0, 0), (2.0, 1)]),
            (0.0, vec![(0.0, 1), (1.0, 0), (2.0, 0)]),
            (0.0, vec![(0.0, 0), (1.0, 1), (2.0, 1)]),
            (0.0, vec![(0.0, 1), (1.0, 1), (2.0, 0)]),
            (0.0, vec![(0.0, 0), (1.0, 0), (2.0, 0)]),
            (0.0, vec![(0.0, 1), (1.0, 0), (2.0, 1)]),
        ];
        let pop = common::binary_pop(&subjects, 5);
        let res = fit(&model, &pop, &model.default_params, &smoke_opts())
            .expect("mixed-effects CTMM fit must return Ok");
        assert!(res.ofv.is_finite(), "OFV must be finite, got {}", res.ofv);
    }

    /// The analytic inner EBE gradient (#759 — exact `∂Q/∂η` chained through the Van Loan
    /// Fréchet derivative of `expm`) must land the *fit* in the same place the finite-
    /// difference inner gradient does. They optimize the same objective, so the OFV and the
    /// estimates must agree to well inside the FD gradient's own noise; a sign error, a
    /// dropped prior, or a factor-of-2 in the wiring would move the EBEs and show up here
    /// even though the term-level gradient tests pass.
    #[test]
    fn ctmm_analytic_inner_gradient_matches_the_fd_route() {
        let subjects: Vec<(f64, Vec<(f64, u8)>)> = vec![
            (0.0, vec![(0.0, 0), (1.0, 0), (2.0, 1), (3.5, 1)]),
            (0.0, vec![(0.0, 1), (1.0, 0), (2.0, 0), (3.5, 1)]),
            (0.0, vec![(0.0, 0), (1.0, 1), (2.0, 1), (3.5, 0)]),
            (0.0, vec![(0.0, 1), (1.0, 1), (2.0, 0), (3.5, 0)]),
            (0.0, vec![(0.0, 0), (1.0, 0), (2.0, 0), (3.5, 1)]),
            (0.0, vec![(0.0, 1), (1.0, 0), (2.0, 1), (3.5, 1)]),
        ];
        let pop = common::binary_pop(&subjects, 5);

        let analytic = parse_model_string(MIXED_MODEL).unwrap();
        // `gradient = fd` trips `analytic_inner_common_bail`, restoring the pre-#759 route:
        // the EBE search finite-differences the whole objective.
        let fd = parse_model_string(&format!("{MIXED_MODEL}\n[fit_options]\n  gradient = fd\n"))
            .unwrap();

        let opts = FitOptions { outer_maxiter: 12, ..Default::default() };
        let ra = fit(&analytic, &pop, &analytic.default_params, &opts).expect("analytic fit");
        let rf = fit(&fd, &pop, &fd.default_params, &opts).expect("fd fit");

        assert!(
            (ra.ofv - rf.ofv).abs() < 1e-4,
            "analytic-inner OFV {} vs FD-inner OFV {}",
            ra.ofv,
            rf.ofv
        );
        for (i, (a, f)) in ra.theta.iter().zip(rf.theta.iter()).enumerate() {
            assert!((a - f).abs() < 1e-3, "theta[{i}]: analytic {a} vs FD {f}");
        }
    }

    /// SAEM runs a short CTMM fit and returns a finite OFV — exercises the SAEM dispatch
    /// site the FOCEI tests do not reach.
    #[test]
    fn ctmm_saem_runs() {
        let model = parse_model_string(MIXED_MODEL).unwrap();
        let subjects: Vec<(f64, Vec<(f64, u8)>)> = vec![
            (0.0, vec![(0.0, 0), (1.0, 0), (2.0, 1)]),
            (0.0, vec![(0.0, 1), (1.0, 0), (2.0, 0)]),
            (0.0, vec![(0.0, 0), (1.0, 1), (2.0, 1)]),
            (0.0, vec![(0.0, 1), (1.0, 1), (2.0, 0)]),
        ];
        let pop = common::binary_pop(&subjects, 5);
        let opts = FitOptions {
            method: EstimationMethod::Saem,
            saem_n_exploration: Some(2),
            saem_n_convergence: 2,
            ..Default::default()
        };
        let res =
            fit(&model, &pop, &model.default_params, &opts).expect("SAEM CTMM fit must return Ok");
        assert!(res.ofv.is_finite(), "OFV must be finite, got {}", res.ofv);
    }

    /// An observed DV code that is not one of the declared `states` is rejected fail-loud at
    /// fit setup, never silently folded into the transition sum.
    #[test]
    fn ctmm_rejects_undeclared_state() {
        let model = parse_model_string(FIXED_MODEL).unwrap();
        // DV = 2 is not a declared state (states are coded 0/1).
        let pop = common::binary_pop(&[(0.0, vec![(0.0, 0), (1.0, 2)])], 5);
        let err = fit(&model, &pop, &model.default_params, &smoke_opts())
            .expect_err("DV = 2 on a CTMM CMT must be rejected")
            .to_string();
        assert!(err.contains("cmt = 5"), "message should name the CMT, got: {err}");
        assert!(err.contains("DV 2"), "message should name the code, got: {err}");
    }

    /// The Gauss-Newton gradient is Gaussian-specific, so `method = gn` on a CTMM model is
    /// rejected fail-loud (GN silently drops the transition likelihood).
    #[test]
    fn ctmm_gauss_newton_rejected() {
        let model = parse_model_string(FIXED_MODEL).unwrap();
        let opts = FitOptions { method: EstimationMethod::FoceGn, ..Default::default() };
        assert!(
            has_error(&check_model_options(&model, &opts), "E_CTMM_GN_UNSUPPORTED"),
            "method = gn + CTMM must be rejected"
        );
    }

    /// CTMM + inter-occasion variability is rejected: the generator is built with BSV-only η.
    #[test]
    fn ctmm_iov_rejected() {
        const IOV_MODEL: &str = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  omega ETA_CL ~ 0.09
  kappa KAPPA_CL ~ 0.04
  sigma PROP ~ 0.05

[individual_parameters]
  CL = TVCL * exp(ETA_CL + KAPPA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01)
  transition asleep -> awake  = exp(LQ10)

[fit_options]
  method     = focei
  iov_column = OCC
";
        let model = parse_model_string(IOV_MODEL).expect("joint PK + CTMM + IOV model parses");
        assert!(model.n_kappa > 0, "fixture must declare a κ");
        assert!(
            has_error(
                &check_model_options(&model, &FitOptions::default()),
                "E_CTMM_IOV_UNSUPPORTED"
            ),
            "CTMM + IOV must be rejected"
        );
    }

    /// The `[markov_model]` parser rejects its error cases fail-loud rather than mis-parsing.
    #[test]
    fn ctmm_parser_rejections() {
        let wrap = |block: &str| {
            format!(
                "[parameters]\n  theta LQ01(-0.7, -6.0, 3.0)\n  theta LQ10(-1.2, -6.0, 3.0)\n{block}\n"
            )
        };
        let full = |body: &str| {
            format!("[markov_model]\n  type = ctmm\n  cmt = 5\n  states = [a=0, b=1]\n{body}")
        };

        // A well-formed baseline parses (guards against a broken `wrap`/`full`).
        assert!(parse_model_string(&wrap(&full(
            "  transition a -> b = exp(LQ01)\n  transition b -> a = exp(LQ10)\n"
        )))
        .is_ok());

        // An mCTMM derives its transitions; listing them is refused (more in `mctmm_smoke`).
        assert!(parse_model_string(&wrap(
            "[markov_model]\n  type = mctmm\n  cmt = 5\n  states = [a=0, b=1]\n  transition a -> b = exp(LQ01)\n"
        ))
        .is_err());
        // `init` not yet supported.
        assert!(parse_model_string(&wrap(&format!(
            "{}  init = [1, 0]\n",
            full("  transition a -> b = exp(LQ01)\n")
        )))
        .is_err());
        // Option-B matrix spelling not yet supported.
        assert!(parse_model_string(&wrap(
            "[markov_model]\n  type = ctmm\n  cmt = 5\n  n_states = 2\n  q12 = exp(LQ01)\n"
        ))
        .is_err());
        // Missing `states`.
        assert!(parse_model_string(&wrap(
            "[markov_model]\n  type = ctmm\n  cmt = 5\n  transition a -> b = exp(LQ01)\n"
        ))
        .is_err());
        // Missing `cmt`.
        assert!(parse_model_string(&wrap(
            "[markov_model]\n  type = ctmm\n  states = [a=0, b=1]\n  transition a -> b = exp(LQ01)\n"
        ))
        .is_err());
        // No transitions.
        assert!(parse_model_string(&wrap(&format!("{}\n", full("")))).is_err());
        // Transition references an unknown state.
        assert!(parse_model_string(&wrap(&full("  transition a -> c = exp(LQ01)\n"))).is_err());
        // Self-transition (a rate is off-diagonal).
        assert!(parse_model_string(&wrap(&full("  transition a -> a = exp(LQ01)\n"))).is_err());
        // Duplicate state code.
        assert!(parse_model_string(&wrap(
            "[markov_model]\n  type = ctmm\n  cmt = 5\n  states = [a=0, b=0]\n  transition a -> b = exp(LQ01)\n"
        ))
        .is_err());
        // Duplicate transition.
        assert!(parse_model_string(&wrap(&full(
            "  transition a -> b = exp(LQ01)\n  transition a -> b = exp(LQ10)\n"
        )))
        .is_err());
        // Unknown key.
        assert!(parse_model_string(&wrap(&format!(
            "{}  bogus = 1\n",
            full("  transition a -> b = exp(LQ01)\n")
        )))
        .is_err());
        // Unknown `type`.
        assert!(parse_model_string(&wrap(
            "[markov_model]\n  type = xyz\n  cmt = 5\n  states = [a=0, b=1]\n  transition a -> b = exp(LQ01)\n"
        ))
        .is_err());
        // Non-integer cmt.
        assert!(parse_model_string(&wrap(
            "[markov_model]\n  type = ctmm\n  cmt = xx\n  states = [a=0, b=1]\n  transition a -> b = exp(LQ01)\n"
        ))
        .is_err());
        // cmt = 0 (compartment indices are 1-based).
        assert!(parse_model_string(&wrap(
            "[markov_model]\n  type = ctmm\n  cmt = 0\n  states = [a=0, b=1]\n  transition a -> b = exp(LQ01)\n"
        ))
        .is_err());
        // Empty state label (`=0`): an unreferenceable state.
        assert!(parse_model_string(&wrap(
            "[markov_model]\n  type = ctmm\n  cmt = 5\n  states = [=0, b=1]\n  transition a -> b = exp(LQ01)\n"
        ))
        .is_err());
        // states not bracketed.
        assert!(parse_model_string(&wrap(
            "[markov_model]\n  type = ctmm\n  cmt = 5\n  states = a=0, b=1\n  transition a -> b = exp(LQ01)\n"
        ))
        .is_err());
        // Non-integer state code.
        assert!(parse_model_string(&wrap(
            "[markov_model]\n  type = ctmm\n  cmt = 5\n  states = [a=x, b=1]\n  transition a -> b = exp(LQ01)\n"
        ))
        .is_err());
        // Malformed transition: no `->`.
        assert!(parse_model_string(&wrap(&full("  transition a b = exp(LQ01)\n"))).is_err());
        // Malformed transition: no `=` intensity.
        assert!(parse_model_string(&wrap(&full("  transition a -> b\n"))).is_err());
        // Empty state name in a transition.
        assert!(parse_model_string(&wrap(&full("  transition  -> b = exp(LQ01)\n"))).is_err());
        // A bare `key = value` line with an unknown key that is not a transition.
        assert!(parse_model_string(&wrap(&format!(
            "{}  transitionX = 1\n",
            full("  transition a -> b = exp(LQ01)\n")
        )))
        .is_err());
    }

    /// A transition intensity that references `TIME` is rejected at parse, for a
    /// time-homogeneous and a drug-driven generator alike, and for an mCTMM: no CTMM path
    /// evaluates an intensity inside a model-time scope, so `TIME` would silently resolve
    /// to 0 and drop the time term (#3275). The message's remedy (a clock ODE state)
    /// parses as a drug-driven generator. Cell 7 of the plan (DTMM + `TIME` is accepted) is
    /// pinned by `time_term_reads_the_current_record` in `src/markov/dtmm_tests.rs`, not
    /// here. Where the clock starts counting is pinned by `ctmm_clock_state_origin`.
    #[test]
    fn ctmm_intensity_references_time_rejected() {
        const EXPECTED: &str = "[markov_model]: a transition intensity references TIME. \
             Intensities are evaluated without the record time, for a time-homogeneous and a \
             drug-driven generator alike, so TIME would silently read 0. For an intensity \
             that changes over time, reference a state of an ODE model in the transition: a \
             drug concentration, or a clock `d/dt(clock) = 1`, which counts time from the \
             subject's first dose, Gaussian observation, EVID 2 row or reset (from TIME 0 if \
             it has none) and restarts at an EVID 3/4 reset. See the drug-driven intensities \
             section of the [markov_model] docs.";
        // Every refused cell, checked in one pass so a mutation reports each cell it reddens.
        let mut refused: Vec<(&str, String)> = Vec::new();
        let generator_states_of = |label: &str, src: &str| {
            let model = parse_model_string(src).unwrap_or_else(|e| panic!("{label}: {e}"));
            match model.endpoints.get(&5) {
                Some(EndpointLikelihood::Ctmm { generator_states, .. }) => generator_states.clone(),
                other => panic!("{label}: expected a Ctmm endpoint, got {other:?}"),
            }
        };

        // `drug(tail)` rewrites the drug-driven fixture's `awake -> asleep` intensity tail;
        // `with_lt` adds an [individual_parameters] value `LT = SLOPE * TIME` (the
        // [individual_parameters] cells need the full scaffold, or they fail on a missing
        // block before the TIME gate).
        assert!(DRUG_DRIVEN_MODEL.contains("SLOPE * (central / V))"));
        assert!(DRUG_DRIVEN_MODEL.contains("  KA = TVKA\n"));
        let drug = |tail: &str| DRUG_DRIVEN_MODEL.replace("SLOPE * (central / V))", tail);
        let with_lt =
            |src: String| src.replace("  KA = TVKA\n", "  KA = TVKA\n  LT = SLOPE * TIME\n");

        // Cells 1–2: time-homogeneous generator (no state in the intensity), TIME directly
        // in a bare CTMM / through an [individual_parameters] value.
        const HOMOG: &str = r"
[parameters]
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  theta BT(0.1, -5.0, 5.0)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [a=0, b=1]
  transition a -> b = exp(LQ01 + BT * TIME)
  transition b -> a = exp(LQ10)
";
        refused.push(("cell 1", HOMOG.to_string()));
        refused.push(("cell 2", with_lt(drug("LT)"))));
        // Cell 2's scaffold is homogeneous: its TIME-free twin reads no state.
        assert!(
            generator_states_of("cell 2 twin", &drug("LQ10)")).is_empty(),
            "cell 2 must be time-homogeneous"
        );

        // Cells 3–5: drug-driven generator (`central / V` in the intensity). Cell 5 is the
        // TIME-free twin of cell 3, one term apart: the TIME term alone causes the refusal.
        refused.push(("cell 3", drug("SLOPE * (central / V) + SLOPE * TIME)")));
        refused.push(("cell 4", with_lt(drug("SLOPE * (central / V) + LT)"))));
        assert_eq!(
            generator_states_of("cell 5", &drug("SLOPE * (central / V))")),
            vec![("central".to_string(), 1)],
            "cell 5: the TIME-free twin of cell 3 must parse as drug-driven"
        );

        // Cell 6: the remedy the message offers — a clock state, with the scaffold it needs
        // ([structural_model] ode(...), [individual_parameters], [error_model], σ FIXed) —
        // parses as a drug-driven generator that reads `clock`.
        const CLOCK: &str = r"
[parameters]
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  theta SLOPE(0.1, -5.0, 5.0)
  sigma ADD ~ 1.0 FIX

[individual_parameters]
  ONE = 1

[structural_model]
  ode(obs_cmt=clock, states=[clock])

[odes]
  d/dt(clock) = ONE

[error_model]
  DV ~ additive(ADD)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01 + SLOPE * clock)
  transition asleep -> awake  = exp(LQ10)
";
        assert_eq!(
            generator_states_of("cell 6", CLOCK),
            vec![("clock".to_string(), 0)],
            "cell 6: the clock remedy must be a drug-driven generator reading `clock`"
        );

        // Cell 8: an mCTMM derives its transitions from `tau`/`lp`/`cutpoints`, which feed
        // the same gate; TIME in each key, and through an [individual_parameters] value
        // feeding `tau`, carries the same text. The fixture is the drug-driven scaffold with
        // its [markov_model] block swapped for an mCTMM one.
        let scaffold = &DRUG_DRIVEN_MODEL[..DRUG_DRIVEN_MODEL
            .find("[markov_model]")
            .expect("fixture has a [markov_model] block")];
        let mctmm = |keys: &str| {
            format!(
                "{scaffold}[markov_model]\n  type = mctmm\n  cmt = 5\n  \
                 states = [none=0, mild=1, severe=2]\n{keys}"
            )
        };
        const CUTS: &str = "  cutpoints = [LQ10, LQ10 + exp(SLOPE)]\n";
        refused.push(("cell 8 tau", mctmm(&format!("  tau = exp(LQ01 + 0.1 * TIME)\n{CUTS}"))));
        refused
            .push(("cell 8 lp", mctmm(&format!("  tau = exp(LQ01)\n  lp = 0.1 * TIME\n{CUTS}"))));
        refused.push((
            "cell 8 cutpoints",
            mctmm("  tau = exp(LQ01)\n  cutpoints = [LQ10 + 0.1 * TIME, LQ10 + exp(SLOPE)]\n"),
        ));
        refused.push(("cell 8 indiv", with_lt(mctmm(&format!("  tau = exp(LQ01 + LT)\n{CUTS}")))));
        // The mCTMM fixture parses without TIME, so the refusals above are the TIME term's.
        generator_states_of("cell 8 twin", &mctmm(&format!("  tau = exp(LQ01)\n{CUTS}")));

        // Each refused cell carries the full text; collect every miss before failing.
        let misses: Vec<String> = refused
            .iter()
            .filter_map(|(label, src)| match parse_model_string(src) {
                Err(e) if e.to_string() == EXPECTED => None,
                Err(e) => Some(format!("{label}: wrong error: {e}")),
                Ok(_) => Some(format!("{label}: parsed, expected the TIME refusal")),
            })
            .collect();
        assert!(misses.is_empty(), "expected:\n{EXPECTED}\nmisses:\n{}", misses.join("\n"));
    }

    /// A CTMM endpoint has no simulation path yet: `simulate()` fails loud (panics at the
    /// single simulate chokepoint) rather than emit meaningless all-zero discrete rows.
    #[test]
    fn ctmm_simulate_errs() {
        use ferx_core::simulate;
        let model = parse_model_string(FIXED_MODEL).unwrap();
        let pop = common::binary_pop(&[(0.0, vec![(0.0, 0), (1.0, 1)])], 5);
        let err = simulate(&model, &pop, &model.default_params, 1)
            .expect_err("simulate() must refuse this input");
        assert!(err.to_string().contains("CTMM"), "unexpected Err: {err}");
    }

    /// `run_model_simulate` (`ferx --simulate`) refuses a CTMM model with the code
    /// `simulate()` gives it, `E_CTMM_UNSUPPORTED` on `markov_model`, and its own text
    /// (#1772, #2062 review N2). Mutation: put that refusal back on
    /// `EngineError::uncoded` → `None`.
    #[test]
    fn ctmm_run_model_simulate_errs_with_the_ctmm_code() {
        let f = tempfile::Builder::new().suffix(".ferx").tempfile().unwrap();
        std::fs::write(
            f.path(),
            format!(
                "{FIXED_MODEL}\n[simulation]\n  n_subjects = 2\n  dose_amt = 0\n  \
                 dose_cmt = 1\n  seed = 7\n  times = [1, 2]\n"
            ),
        )
        .unwrap();
        let err = ferx_core::run_model_simulate(f.path().to_str().unwrap())
            .err()
            .expect("--simulate must refuse a CTMM model");
        assert_eq!(err.code(), Some("E_CTMM_UNSUPPORTED"), "{err}");
        assert_eq!(err.block(), Some("markov_model"));
        assert!(
            err.to_string().starts_with(
                "[simulation]: a [markov_model] (CTMM) endpoint cannot be simulated —"
            ),
            "{err}"
        );
    }

    /// A live CTMM fit must still write an sdtab. CTMM observations are
    /// `ObsRecord::DiscreteState`, the same variant a binary endpoint uses, but only the
    /// binary endpoint populates `SubjectResult::discrete_rows` (occupancy diagnostics are
    /// #820) — so anything that infers "diagnostics were dropped" from the record variant
    /// alone rejects every healthy CTMM fit. No markov test previously called
    /// `write_sdtab_csv`, which is why an earlier revision of #900 did exactly that.
    #[test]
    fn ctmm_fit_still_writes_an_sdtab() {
        let model = parse_model_string(MIXED_MODEL).unwrap();
        let subjects: Vec<(f64, Vec<(f64, u8)>)> = vec![
            (0.0, vec![(0.0, 0), (1.0, 0), (2.0, 1)]),
            (0.0, vec![(0.0, 1), (1.0, 0), (2.0, 0)]),
            (0.0, vec![(0.0, 0), (1.0, 1), (2.0, 1)]),
        ];
        let pop = common::binary_pop(&subjects, 5);
        let res = fit(&model, &pop, &model.default_params, &smoke_opts()).expect("ctmm fit");

        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("ctmm-sdtab.csv");
        ferx_core::io::output::write_sdtab_csv(&res, &pop, path.to_str().unwrap())
            .expect("a live CTMM fit must write an sdtab, not be mistaken for a dropped restore");
        let written = std::fs::read_to_string(&path).expect("sdtab must exist");
        assert!(
            written.lines().next().is_some_and(|h| h.contains("ID")),
            "sdtab must have a header"
        );
    }

    /// …and so does `predict()`. The simulate guard's message already *claimed* to cover
    /// `predict()`, but it sits in the simulate chokepoint only — so a CTMM model reaching
    /// `predict()` silently returned zero rows (its discrete records are not on the Gaussian
    /// observation grid). Occupancy prediction π(t) is #820.
    #[test]
    fn ctmm_predict_errs() {
        use ferx_core::predict;
        let model = parse_model_string(FIXED_MODEL).unwrap();
        let pop = common::binary_pop(&[(0.0, vec![(0.0, 0), (1.0, 1)])], 5);
        let err = predict(&model, &pop, &model.default_params)
            .expect_err("predict() must refuse this input");
        assert!(err.to_string().contains("CTMM"), "unexpected Err: {err}");
    }

    /// #898: on the `_diag` / `_with_options` entry points the same two CTMM refusals are an
    /// `Err`, not a panic — `predict_diag` was new and panicked, `simulate_with_options`
    /// returned `Result` and panicked out of it. The two tests above hold `predict` /
    /// `simulate` to the same `Err`.
    ///
    /// Mutation — drop the CTMM `return Err` from `predict_diag` and it returns `Ok` with zero
    /// rows; drop it from the simulate chokepoint and it returns `Ok` with all-zero rows.
    #[test]
    fn ctmm_result_entry_points_err_instead_of_panicking() {
        use ferx_core::{predict_diag, simulate_with_options, SimulateOptions};
        let model = parse_model_string(FIXED_MODEL).unwrap();
        let pop = common::binary_pop(&[(0.0, vec![(0.0, 0), (1.0, 1)])], 5);
        let params = &model.default_params;

        let err = match predict_diag(&model, &pop, params) {
            Err(e) => e,
            Ok(out) => panic!("predict_diag accepted CTMM: {} rows", out.results.len()),
        };
        assert!(
            err.to_string().contains("predict() does not support a [markov_model] (CTMM)"),
            "{err}"
        );
        assert!(err.to_string().contains("#820"), "{err}");

        let opts = SimulateOptions { seed: Some(1), ..Default::default() };
        let err = simulate_with_options(&model, &pop, params, 1, &opts)
            .expect_err("simulate_with_options must refuse CTMM");
        assert!(err.to_string().contains("does not support a [markov_model] (CTMM)"), "{err}");
        assert!(err.to_string().contains("no simulation path"), "{err}");
        assert!(err.to_string().contains("CTMM simulation is not supported (#820)."), "{err}");
    }

    /// Out-of-order CTMM observation times are rejected at fit setup (the datareader sorts
    /// doses, not observations), rather than silently collapsing the subject to the 1e20
    /// sentinel and biasing the population OFV.
    #[test]
    fn ctmm_out_of_order_times_rejected() {
        let model = parse_model_string(FIXED_MODEL).unwrap();
        // Times 2.0 then 1.0 on CMT 5 — decreasing.
        let pop = common::binary_pop(&[(0.0, vec![(2.0, 0), (1.0, 1)])], 5);
        let err = fit(&model, &pop, &model.default_params, &smoke_opts())
            .expect_err("out-of-order CTMM times must be rejected")
            .to_string();
        assert!(
            err.contains("cmt = 5") && err.contains("non-decreasing"),
            "message should name the CMT and the constraint, got: {err}"
        );
    }

    /// A transition intensity that references an IOV κ directly is rejected at parse (the
    /// generator is built with BSV-only η).
    #[test]
    fn ctmm_intensity_direct_kappa_rejected() {
        const M: &str = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  omega ETA_CL ~ 0.09
  kappa KAPPA_CL ~ 0.04
  sigma PROP ~ 0.05

[individual_parameters]
  CL = TVCL * exp(ETA_CL + KAPPA_CL)
  V  = TVV

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [a=0, b=1]
  transition a -> b = exp(LQ01 + KAPPA_CL)
  transition b -> a = exp(LQ10)

[fit_options]
  iov_column = OCC
";
        assert!(
            parse_model_string(M).is_err(),
            "a direct κ reference in a CTMM intensity must be rejected at parse"
        );
    }

    /// An intensity that references an `[individual_parameters]` value which itself reads a
    /// covariate — exercises the transitive needed-indiv-statements restriction and the
    /// covariate-union-through-`[individual_parameters]` path (the #741 completeness guard).
    #[test]
    fn ctmm_intensity_references_individual_parameter() {
        const M: &str = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta LQ10(-1.2, -6.0, 3.0)
  theta BAGE(0.1, -5.0, 5.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.05

[covariates]
  AGE continuous

[individual_parameters]
  CL  = TVCL * exp(ETA_CL)
  V   = TVV
  LQ  = -0.7 + BAGE * AGE

[structural_model]
  pk one_cpt_iv(cl=CL, v=V)

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [a=0, b=1]
  transition a -> b = exp(LQ)
  transition b -> a = exp(LQ10)
";
        let model = parse_model_string(M).expect("intensity referencing an indiv param parses");
        // AGE is used only by LQ (the value the intensity references), so it can only appear
        // in the model's covariate set via the covariate-union-through-[individual_parameters].
        assert!(
            model.referenced_covariates.iter().any(|c| c == "AGE"),
            "AGE (reached via the indiv-param the intensity references) must be collected: {:?}",
            model.referenced_covariates
        );
    }

    /// A one-compartment-oral PK model with a **drug-driven** CTMM intensity that references
    /// the model state `central` (Phase 6, #817). Concentration is written `central / V`,
    /// matching the joint PK-TTE hazard convention.
    const DRUG_DRIVEN_MODEL: &str = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  theta SLOPE(0.1, -5.0, 5.0)
  sigma PROP ~ 0.05 (sd)

[individual_parameters]
  CL = TVCL
  V  = TVV
  KA = TVKA

[structural_model]
  ode(obs_cmt=central, states=[depot, central])

[odes]
  d/dt(depot)   = -KA * depot
  d/dt(central) =  KA * depot - (CL/V) * central

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01 + SLOPE * (central / V))
  transition asleep -> awake  = exp(LQ10)
";

    /// Slice 2 (#817): an intensity referencing an ODE state parses as a CTMM endpoint that
    /// records the state in `generator_states` (marking it time-inhomogeneous), and the
    /// generator threads the passed state value into the intensity (Q varies with the state).
    #[test]
    fn ctmm_drug_driven_intensity_threads_state() {
        let model = parse_model_string(DRUG_DRIVEN_MODEL).expect("drug-driven CTMM must parse");
        let ep = model.endpoints.get(&5).expect("CTMM endpoint on CMT 5");
        let (generator_fn, generator_states) = match ep {
            EndpointLikelihood::Ctmm { generator_fn, generator_states, .. } => {
                (generator_fn, generator_states)
            }
            other => panic!("expected a Ctmm endpoint, got {other:?}"),
        };
        // `central` is ODE state index 1 (states = [depot, central]); it is the only state
        // referenced, and `V` is an individual parameter (not a state), so it is excluded.
        assert_eq!(
            generator_states,
            &vec![("central".to_string(), 1)],
            "the intensity references the `central` state at ODE index 1"
        );

        // Evaluate the generator at two central amounts: Q[awake→asleep] = exp(LQ01 +
        // SLOPE·central/V) must move with the state (V = TVV = 10, LQ01 = -0.7, SLOPE = 0.1).
        let theta = &model.default_params.theta;
        let q_low = generator_fn(theta, &[], &std::collections::HashMap::new(), &[0.0, 0.0]);
        let q_high = generator_fn(theta, &[], &std::collections::HashMap::new(), &[0.0, 20.0]);
        // central = 0 ⇒ conc 0 ⇒ rate exp(-0.7); central = 20 ⇒ conc 2 ⇒ rate exp(-0.5).
        assert!((q_low[(0, 1)] - (-0.7_f64).exp()).abs() < 1e-9, "q_low {q_low}");
        assert!((q_high[(0, 1)] - (-0.5_f64).exp()).abs() < 1e-9, "q_high {q_high}");
        // The state-independent transition (asleep→awake = exp(LQ10)) is unchanged.
        assert!((q_low[(1, 0)] - q_high[(1, 0)]).abs() < 1e-12);
    }

    /// A transition-intensity identifier that names **both** an ODE state and a declared
    /// `[covariates]` column is ambiguous — the fit would silently use the model state and
    /// ignore the data column. The parser must reject it fail-loud (#825 review, finding #3).
    #[test]
    fn ctmm_rejects_state_covariate_name_collision() {
        // Baseline: identical model but with a differently-named covariate parses fine.
        const OK: &str = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  theta SLOPE(0.1, -5.0, 5.0)
  sigma PROP ~ 0.05 (sd)

[individual_parameters]
  CL = TVCL
  V  = TVV
  KA = TVKA

[covariates]
  continuous: WT

[structural_model]
  ode(obs_cmt=central, states=[depot, central])

[odes]
  d/dt(depot)   = -KA * depot
  d/dt(central) =  KA * depot - (CL/V) * central

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01 + SLOPE * (central / V))
  transition asleep -> awake  = exp(LQ10)
";
        assert!(parse_model_string(OK).is_ok(), "baseline (no name collision) must parse");

        // Declaring a covariate named `central` — the same name as an ODE state the
        // intensity references — must be rejected.
        let collide = OK.replace("continuous: WT", "continuous: central");
        let err = parse_model_string(&collide)
            .expect_err("a state/covariate name collision must be rejected");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("central") && msg.to_lowercase().contains("ambiguous"),
            "error should name the colliding identifier and flag the ambiguity; got: {msg}"
        );
    }

    /// A transition-intensity identifier that names **both** an ODE state and a θ/η parameter
    /// resolves to the *parameter* leaf at parse (`Expression::Theta/Eta`, index-only), so it is
    /// invisible to the state-reference scan and the endpoint would silently score on the
    /// time-**homogeneous** path with the constant parameter instead of the evolving state. The
    /// parser must reject it fail-loud, symmetric to the [covariates] collision guard
    /// (#825 review, finding #5).
    #[test]
    fn ctmm_rejects_state_parameter_name_collision() {
        // Baseline: a distinctly-named driver theta parses fine.
        const OK: &str = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  theta EXTRA(0.1, -5.0, 5.0)
  sigma PROP ~ 0.05 (sd)

[individual_parameters]
  CL = TVCL
  V  = TVV
  KA = TVKA

[structural_model]
  ode(obs_cmt=central, states=[depot, central])

[odes]
  d/dt(depot)   = -KA * depot
  d/dt(central) =  KA * depot - (CL/V) * central

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01 + EXTRA * (central / V))
  transition asleep -> awake  = exp(LQ10)
";
        assert!(parse_model_string(OK).is_ok(), "baseline (no name collision) must parse");

        // Rename the driver theta to `central` — the same name as the referenced ODE state.
        // The transition's `central` then binds to the theta, so the state driver is silently
        // lost; the parser must reject the collision.
        let collide = OK
            .replace("theta EXTRA(0.1, -5.0, 5.0)", "theta central(0.1, -5.0, 5.0)")
            .replace("LQ01 + EXTRA * (central / V)", "LQ01 + central");
        let err = parse_model_string(&collide)
            .expect_err("a state/parameter name collision must be rejected");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("central") && msg.to_lowercase().contains("ambiguous"),
            "error should name the colliding identifier and flag the ambiguity; got: {msg}"
        );
    }

    /// A discrete-state (CTMM) observation recorded **before** the first dose must be scored,
    /// not silently repelled. The occupancy driver is solved by `ode_dense_solve_states`, whose
    /// segment timeline is built from doses/obs_times/resets — never `obs_records` — so a
    /// pre-dose state observation previously produced grid nodes no segment covered, left as
    /// `NaN`, which the finiteness guard turned into the sentinel NLL. With the fix those nodes
    /// are filled with the seeded initial state (nothing has acted on the system pre-dose), so a
    /// same-state pre-dose gap contributes a finite `log 1 = 0` and the subject scores finite
    /// (#825 review, finding #1).
    #[test]
    fn ctmm_drug_driven_scores_pre_dose_observation() {
        use ferx_core::markov::endpoint::ctmm_subject_nll;
        use ferx_core::types::{DoseEvent, ObsRecord};

        const M: &str = r"
[parameters]
  theta CL(1.0, 0.01, 100.0)
  theta V(10.0, 0.1, 500.0)
  theta A(0.5, 1e-4, 100.0)
  theta B(0.3, 1e-4, 100.0)
  sigma PROP ~ 0.05 (sd)

[individual_parameters]
  CLi = CL
  Vi  = V
  Ai  = A
  Bi  = B

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -(CLi/Vi) * central

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [s0=0, s1=1]
  transition s0 -> s1 = exp(-1.0) + Ai * (central / Vi)
  transition s1 -> s0 = Bi * (central / Vi) + exp(-1.5)
";
        let model = parse_model_string(M).expect("drug-driven CTMM must parse");
        let theta = &model.default_params.theta;
        const SENTINEL: f64 = 1e20;

        // First dose at t = 1.0; two state observations at t = 0.2 and 0.6 precede it.
        let mut s = common::subject(
            "1",
            vec![DoseEvent::new(1.0, 100.0, 1, 0.0, false, 0.0)],
            vec![],
            vec![],
            vec![],
        );
        s.obs_records = [(0.2_f64, 0usize), (0.6, 0), (1.5, 0), (2.5, 1)]
            .iter()
            .map(|&(time, state)| ObsRecord::DiscreteState { time, raw_time: time, state, cmt: 5 })
            .collect();

        let nll = ctmm_subject_nll(&model, &s, theta, &[]);
        assert!(
            nll.is_finite() && nll < SENTINEL,
            "a pre-dose state observation must score finite, not repel (got {nll})"
        );
    }

    /// Where the clock state that the TIME refusal recommends starts counting (#3275): at the
    /// subject's first dose, Gaussian observation, EVID 2 row or reset (state rows and every
    /// other non-Gaussian endpoint row live in `obs_records` and do not count), from 0 when
    /// it has none, and again from 0 at an EVID 3/4 reset. Each claim is a pair of
    /// subjects whose clock origin is the same under it, plus a control whose origin differs
    /// (so the pair is not equal for an origin-blind reason). The state rows are identical
    /// and all after every origin.
    #[test]
    fn ctmm_clock_state_origin() {
        use ferx_core::markov::endpoint::ctmm_subject_nll;
        use ferx_core::types::{DoseEvent, ObsRecord, Subject};

        const M: &str = r"
[parameters]
  theta KE(0.3, 0.01, 10.0)
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  theta SLOPE(0.3, -5.0, 5.0)
  sigma ADD ~ 1.0 FIX

[individual_parameters]
  KEi = KE
  ONE = 1

[structural_model]
  ode(obs_cmt=dummy, states=[dummy, clock])

[odes]
  d/dt(dummy) = -KEi * dummy
  d/dt(clock) = ONE

[error_model]
  DV ~ additive(ADD)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01 + SLOPE * clock)
  transition asleep -> awake  = exp(LQ10)
";
        let model = parse_model_string(M).expect("clock model must parse");
        let theta = &model.default_params.theta;
        // `doses` into `dummy` (CMT 1), Gaussian obs on `dummy`, resets; same state rows.
        let nll = |doses: &[f64], obs: &[f64], resets: &[f64]| {
            let mut s: Subject = common::subject(
                "1",
                doses.iter().map(|&t| DoseEvent::new(t, 10.0, 1, 0.0, false, 0.0)).collect(),
                obs.to_vec(),
                vec![1.0; obs.len()],
                vec![1; obs.len()],
            );
            s.reset_times = resets.to_vec();
            s.obs_records = [(5.0_f64, 0usize), (6.0, 1), (8.0, 0), (9.5, 1)]
                .iter()
                .map(|&(time, state)| ObsRecord::DiscreteState {
                    time,
                    raw_time: time,
                    state,
                    cmt: 5,
                })
                .collect();
            let v = ctmm_subject_nll(&model, &s, theta, &[]);
            assert!(v.is_finite() && v < 1e20, "NLL must be finite and not the sentinel: {v}");
            v
        };
        let first_dose_3 = nll(&[3.0], &[], &[]);
        let obs_1_then_dose_3 = nll(&[3.0], &[1.0], &[]);
        let dose_1 = nll(&[1.0], &[], &[]);
        let state_rows_only = nll(&[], &[], &[]);
        let dose_0 = nll(&[0.0], &[], &[]);
        let dose_0_reset_4 = nll(&[0.0], &[], &[4.0]);
        let dose_4 = nll(&[4.0], &[], &[]);

        let gaps = [
            ("obs at 1 then dose at 3 == dose at 1", (obs_1_then_dose_3 - dose_1).abs()),
            ("state rows only == dose at 0", (state_rows_only - dose_0).abs()),
            ("dose at 0, reset at 4 == dose at 4", (dose_0_reset_4 - dose_4).abs()),
        ];
        let controls = [
            ("obs at 1 then dose at 3 != dose at 3", (obs_1_then_dose_3 - first_dose_3).abs()),
            ("state rows only != dose at 1", (state_rows_only - dose_1).abs()),
            ("dose at 0, reset at 4 != dose at 0", (dose_0_reset_4 - dose_0).abs()),
        ];
        // Measured: every pair is bit-identical (the dose into `dummy` never reaches the
        // clock), and the controls differ by 0.227, 0.192 and 0.426.
        for (what, gap) in gaps {
            assert!(gap == 0.0, "{what}: gap {gap}");
        }
        for (what, gap) in controls {
            assert!(gap > 1e-2, "{what}: gap {gap} (the pair would be equal for any origin)");
        }
    }

    /// An unconstrained (non-`exp`) linear intensity driven **negative** by the concentration
    /// must repel: a negative off-diagonal is not a valid generator, and integrating it would
    /// yield a `P` entry outside [0, 1] that `prob.min(1.0)` would silently reward. Covers the
    /// `qjk < -1e-12` sub-node guard (#825 review, finding #8 coverage).
    #[test]
    fn ctmm_drug_driven_repels_negative_off_diagonal() {
        use ferx_core::markov::endpoint::ctmm_subject_nll;
        use ferx_core::types::{DoseEvent, ObsRecord};

        const M: &str = r"
[parameters]
  theta CL(1.0, 0.01, 100.0)
  theta V(10.0, 0.1, 500.0)
  theta BASE(1.0, -5.0, 5.0)
  theta SLOPE(1.0, -5.0, 5.0)
  sigma PROP ~ 0.05 (sd)

[individual_parameters]
  CLi = CL
  Vi  = V

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -(CLi/Vi) * central

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [s0=0, s1=1]
  transition s0 -> s1 = BASE - SLOPE * (central / Vi)
  transition s1 -> s0 = exp(-1.0)
";
        let model = parse_model_string(M).expect("linear drug-driven CTMM must parse");
        let theta = &model.default_params.theta;
        const SENTINEL: f64 = 1e20;

        // A large bolus drives central/V far above BASE/SLOPE = 1, so the s0->s1 intensity
        // `BASE - SLOPE*(central/Vi)` goes negative at the early sub-nodes → repel.
        let mut s = common::subject(
            "1",
            vec![DoseEvent::new(0.0, 5000.0, 1, 0.0, false, 0.0)],
            vec![],
            vec![],
            vec![],
        );
        s.obs_records = [(0.2_f64, 0usize), (0.8, 1), (1.6, 0)]
            .iter()
            .map(|&(time, state)| ObsRecord::DiscreteState { time, raw_time: time, state, cmt: 5 })
            .collect();

        let nll = ctmm_subject_nll(&model, &s, theta, &[]);
        assert!(nll >= SENTINEL, "a negative off-diagonal intensity must repel (got {nll})");
    }

    /// Degenerate anchor for the Slice-3 integration (#817): with `SLOPE = 0` the generator
    /// is state-**independent** (constant `Q`), so the inhomogeneous occupancy-ODE path must
    /// reduce to the time-homogeneous `expm(Q·Δt)` result. The drug-driven model at `SLOPE = 0`
    /// and the plain homogeneous model share `LQ01 = -0.7`, `LQ10 = -1.2`, so their per-subject
    /// CTMM NLLs must agree — this validates the whole occupancy-integration wiring against the
    /// exact closed form, independently of any dataset.
    #[test]
    fn ctmm_drug_driven_reduces_to_homogeneous_when_flat() {
        use ferx_core::markov::endpoint::ctmm_subject_nll;
        use ferx_core::types::ObsRecord;

        let mut subj = common::subject("1", vec![], vec![], vec![], vec![]);
        subj.obs_records = [(0.0, 0), (0.7, 1), (1.9, 0), (3.1, 1)]
            .iter()
            .map(|&(time, state)| ObsRecord::DiscreteState { time, raw_time: time, state, cmt: 5 })
            .collect();

        // Drug-driven model, but with SLOPE forced to 0 (index 5: [TVCL,TVV,TVKA,LQ01,LQ10,SLOPE]).
        let drug = parse_model_string(DRUG_DRIVEN_MODEL).unwrap();
        let mut theta_flat = drug.default_params.theta.clone();
        theta_flat[5] = 0.0;
        let nll_inhom = ctmm_subject_nll(&drug, &subj, &theta_flat, &[]);

        // Homogeneous model with the same intensities exp(LQ01), exp(LQ10).
        let homog = parse_model_string(FIXED_MODEL).unwrap();
        let nll_homog = ctmm_subject_nll(&homog, &subj, &homog.default_params.theta, &[]);

        assert!(nll_inhom.is_finite() && nll_homog.is_finite());
        // The inhomogeneous path integrates the occupancy ODE at the model's ODE tolerance
        // (reltol 1e-4 here) while the homogeneous path uses the exact `expm`, so they agree
        // to that tolerance — far tighter than any wiring bug (wrong state indexing / matrix
        // convention would differ by O(1), not ~1e-4).
        assert!(
            (nll_inhom - nll_homog).abs() < 5e-3,
            "SLOPE=0 inhomogeneous NLL {nll_inhom} must match homogeneous {nll_homog}"
        );
    }

    /// The evolving model state genuinely drives the likelihood: with a dose raising the
    /// central concentration and `SLOPE ≠ 0`, the per-subject CTMM NLL differs from the flat
    /// (`SLOPE = 0`) case — the occupancy integration reads the concentration trajectory.
    #[test]
    fn ctmm_drug_driven_state_changes_likelihood() {
        use ferx_core::markov::endpoint::ctmm_subject_nll;
        use ferx_core::types::{DoseEvent, ObsRecord};

        // Bolus of 100 into the depot (cmt 1) at t=0 → central rises then falls.
        let mut subj = common::subject(
            "1",
            vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
            vec![],
            vec![],
            vec![],
        );
        subj.obs_records = [(0.5, 0), (1.0, 1), (2.0, 1), (4.0, 0)]
            .iter()
            .map(|&(time, state)| ObsRecord::DiscreteState { time, raw_time: time, state, cmt: 5 })
            .collect();

        let drug = parse_model_string(DRUG_DRIVEN_MODEL).unwrap();
        let mut theta_flat = drug.default_params.theta.clone();
        theta_flat[5] = 0.0; // SLOPE = 0
        let mut theta_drug = drug.default_params.theta.clone();
        theta_drug[5] = 0.8; // SLOPE = 0.8 (strong concentration effect)

        let nll_flat = ctmm_subject_nll(&drug, &subj, &theta_flat, &[]);
        let nll_drug = ctmm_subject_nll(&drug, &subj, &theta_drug, &[]);

        assert!(nll_flat.is_finite() && nll_drug.is_finite());
        assert!(
            (nll_flat - nll_drug).abs() > 1e-3,
            "a concentration-driven intensity must change the NLL: flat {nll_flat}, drug {nll_drug}"
        );
    }

    /// **Exact end-to-end anchor** for the drug-driven pipeline (#817). A NONMEM `$DES` anchor
    /// is impractical for a PK-coupled CTMM (continuous PK but the occupancy must reset to the
    /// observed state each observation, which NONMEM's only per-record reset — EVID=3 — cannot
    /// do without zeroing the PK too; see plan §3.4). Instead we anchor the whole path — PK
    /// solve → state sampling → occupancy integration → likelihood — against a *closed form*.
    ///
    /// Both intensities are scaled by the **same** concentration `C(t) = central/V`, so the
    /// generator is `Q(t) = C(t)·Q₀` with `Q₀ = [[-A, A], [B, -B]]` fixed. A scalar-times-fixed
    /// generator commutes across time, so the time-ordered occupancy solution collapses to
    /// `P(Δt) = expm(Q₀ · ∫C)`. For a 1-cpt IV bolus `C(t) = (D/V)e^{-kt}` (`k = CL/V`), the gap
    /// integral is exact: `∫_{t0}^{t1} C = (D/CL)(e^{-k t0} − e^{-k t1})`. So the per-subject NLL
    /// has a closed form independent of ferx's integrator, and the two must agree.
    #[test]
    fn ctmm_drug_driven_matches_closed_form_commuting_generator() {
        use ferx_core::markov::endpoint::ctmm_subject_nll;
        use ferx_core::types::{DoseEvent, ObsRecord};

        // Q(t) = C(t)·[[-A,A],[B,-B]]; both intensities scale with central/V.
        const M: &str = r"
[parameters]
  theta CL(1.0, 0.01, 100.0)
  theta V(10.0, 0.1, 500.0)
  theta A(0.5, 1e-4, 100.0)
  theta B(0.3, 1e-4, 100.0)
  sigma PROP ~ 0.05 (sd)

[individual_parameters]
  CLi = CL
  Vi  = V
  Ai  = A
  Bi  = B

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -(CLi/Vi) * central

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [s0=0, s1=1]
  transition s0 -> s1 = Ai * (central / Vi)
  transition s1 -> s0 = Bi * (central / Vi)
";
        let model = parse_model_string(M).expect("commuting drug-driven CTMM must parse");
        let (cl, v, a, b) = (1.0_f64, 10.0, 0.5, 0.3);
        let k = cl / v;
        let dose = 100.0_f64;

        // IV bolus of `dose` into central (cmt 1) at t=0.
        let mut subj = common::subject(
            "1",
            vec![DoseEvent::new(0.0, dose, 1, 0.0, false, 0.0)],
            vec![],
            vec![],
            vec![],
        );
        let obs = [(0.5_f64, 0usize), (1.3, 1), (2.6, 0), (5.0, 1)];
        subj.obs_records = obs
            .iter()
            .map(|&(time, state)| ObsRecord::DiscreteState { time, raw_time: time, state, cmt: 5 })
            .collect();

        // Closed-form 2-state transition matrix expm(Q₀·G) for Q₀=[[-a,a],[b,-b]].
        let exact_2state = |a: f64, b: f64, g: f64| -> [[f64; 2]; 2] {
            let lam = a + b;
            let e = (-lam * g).exp();
            [[(b + a * e) / lam, (a - a * e) / lam], [(b - b * e) / lam, (a + b * e) / lam]]
        };
        let mut expected = 0.0_f64;
        for w in obs.windows(2) {
            let (t0, t1) = (w[0].0, w[1].0);
            // G = ∫_{t0}^{t1} C(t) dt = (D/CL)(e^{-k t0} − e^{-k t1}).
            let g = (dose / cl) * ((-k * t0).exp() - (-k * t1).exp());
            let p = exact_2state(a, b, g);
            expected -= p[w[0].1][w[1].1].ln();
        }

        let got = ctmm_subject_nll(&model, &subj, &model.default_params.theta, &[]);
        // Measured Δ ≈ 1.4e-5 (16 sub-nodes + reltol 1e-4 linear interp on a smooth C(t)); the
        // 1e-4 bound leaves margin while staying far tighter than any wiring/convention bug.
        assert!(
            (got - expected).abs() < 1e-4,
            "drug-driven CTMM NLL {got} must match the closed form {expected} (Δ = {})",
            (got - expected).abs()
        );
    }

    /// The inhomogeneous (drug-driven) path must reproduce the homogeneous path's hard-repel
    /// guards rather than silently scoring a bogus likelihood (#825 review, findings #6/#7):
    ///   • an out-of-order (decreasing-time) record pair, and
    ///   • a diverged (enormous-but-finite) transition intensity
    /// must both collapse the subject to the sentinel NLL so the optimizer is repelled.
    #[test]
    fn ctmm_drug_driven_repels_bad_time_and_diverged_intensity() {
        use ferx_core::markov::endpoint::ctmm_subject_nll;
        use ferx_core::types::{DoseEvent, ObsRecord};

        const M: &str = r"
[parameters]
  theta CL(1.0, 0.01, 100.0)
  theta V(10.0, 0.1, 500.0)
  theta A(0.5, 1e-4, 100.0)
  theta B(0.3, 1e-4, 100.0)
  sigma PROP ~ 0.05 (sd)

[individual_parameters]
  CLi = CL
  Vi  = V
  Ai  = A
  Bi  = B

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -(CLi/Vi) * central

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [s0=0, s1=1]
  transition s0 -> s1 = Ai * (central / Vi)
  transition s1 -> s0 = Bi * (central / Vi)
";
        let model = parse_model_string(M).expect("commuting drug-driven CTMM must parse");
        let theta = &model.default_params.theta;
        const SENTINEL: f64 = 1e20;

        // Sanity: a well-ordered, moderate-dose subject scores a finite (non-sentinel) NLL.
        let ok_obs = [(0.5_f64, 0usize), (1.3, 1), (2.6, 0)];
        let mk = |dose: f64, obs: &[(f64, usize)]| {
            let mut s = common::subject(
                "1",
                vec![DoseEvent::new(0.0, dose, 1, 0.0, false, 0.0)],
                vec![],
                vec![],
                vec![],
            );
            s.obs_records = obs
                .iter()
                .map(|&(time, state)| ObsRecord::DiscreteState {
                    time,
                    raw_time: time,
                    state,
                    cmt: 5,
                })
                .collect();
            s
        };
        let good = ctmm_subject_nll(&model, &mk(100.0, &ok_obs), theta, &[]);
        assert!(good.is_finite() && good < SENTINEL, "baseline NLL {good} must be finite");

        // #6: decreasing time between two same-state records → repel.
        let dec_obs = [(2.6_f64, 0usize), (1.3, 0)];
        let dec = ctmm_subject_nll(&model, &mk(100.0, &dec_obs), theta, &[]);
        assert!(dec >= SENTINEL, "decreasing-time pair must repel (got {dec})");

        // #7: an enormous bolus drives C(t)=central/V huge, so the intensity Ai·C diverges
        // (|q·dt| ≫ MAX_EXP_ARG_ABS) → repel rather than integrate a hung/overflowed solve.
        let huge = ctmm_subject_nll(&model, &mk(1e20, &ok_obs), theta, &[]);
        assert!(huge >= SENTINEL, "diverged intensity must repel (got {huge})");
    }

    /// End-to-end: a **mixed-effects** drug-driven CTMM (a random effect on `CL` flows through
    /// the concentration into `Q`) fits a few FOCEI iterations and returns a finite OFV —
    /// exercising the full inhomogeneous dispatch, including the FD-Hessian interaction site at
    /// perturbed η (which re-solves the ODE and re-integrates the occupancy per perturbation).
    #[test]
    fn ctmm_drug_driven_mixed_effects_fit_runs() {
        use ferx_core::types::{DoseEvent, ObsRecord, Population};

        const M: &str = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  theta SLOPE(0.3, -5.0, 5.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.05 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA

[structural_model]
  ode(obs_cmt=central, states=[depot, central])

[odes]
  d/dt(depot)   = -KA * depot
  d/dt(central) =  KA * depot - (CL/V) * central

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01 + SLOPE * (central / V))
  transition asleep -> awake  = exp(LQ10)
";
        let model = parse_model_string(M).expect("mixed-effects drug-driven CTMM must parse");

        // Four subjects: a bolus into depot at t=0 and a handful of state observations on CMT 5.
        let obs_sets = [
            [(0.5, 0), (1.5, 1), (3.0, 1), (5.0, 0)],
            [(0.5, 1), (1.5, 0), (3.0, 0), (5.0, 1)],
            [(0.5, 0), (1.5, 0), (3.0, 1), (5.0, 1)],
            [(0.5, 1), (1.5, 1), (3.0, 0), (5.0, 0)],
        ];
        let subjects = obs_sets
            .iter()
            .enumerate()
            .map(|(i, obs)| {
                let mut s = common::subject(
                    &format!("{}", i + 1),
                    vec![DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)],
                    vec![],
                    vec![],
                    vec![],
                );
                s.obs_records = obs
                    .iter()
                    .map(|&(time, state)| ObsRecord::DiscreteState {
                        time,
                        raw_time: time,
                        state,
                        cmt: 5,
                    })
                    .collect();
                s
            })
            .collect();
        let pop = Population {
            covariate_names: vec![],
            dv_column: "DV".to_string(),
            input_columns: vec![],
            exclusions: None,
            warnings: vec![],
            subjects,
        };

        let res = fit(&model, &pop, &model.default_params, &smoke_opts())
            .expect("mixed-effects drug-driven CTMM fit must return Ok");
        assert!(res.ofv.is_finite(), "OFV must be finite, got {}", res.ofv);
    }

    /// A model state reached only *transitively* through an `[individual_parameters]` value is
    /// rejected at parse (that value is evaluated with no state channel, so the state would
    /// silently resolve to 0) — the user must reference the state directly in the transition.
    #[test]
    fn ctmm_state_via_individual_parameter_rejected() {
        const M: &str = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.0, 0.01, 50.0)
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  theta SLOPE(0.1, -5.0, 5.0)
  sigma PROP ~ 0.05 (sd)

[individual_parameters]
  CL = TVCL
  V  = TVV
  KA = TVKA
  LQ = LQ01 + SLOPE * central

[structural_model]
  ode(obs_cmt=central, states=[depot, central])

[odes]
  d/dt(depot)   = -KA * depot
  d/dt(central) =  KA * depot - (CL/V) * central

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [a=0, b=1]
  transition a -> b = exp(LQ)
  transition b -> a = exp(LQ10)
";
        let err = parse_model_string(M).expect_err(
            "a state reached through an [individual_parameters] value must be rejected",
        );
        assert!(
            err.contains("central") && err.contains("directly"),
            "message should name the state and point at the direct-reference form, got: {err}"
        );
    }

    /// `type` is optional and defaults to `ctmm`: a block omitting the `type` line parses
    /// as a CTMM endpoint (the explicit default — locks the behaviour so a future
    /// mCTMM/DTMM addition cannot silently change it).
    #[test]
    fn ctmm_type_defaults_to_ctmm_when_omitted() {
        const M: &str = r"
[parameters]
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)

[markov_model]
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01)
  transition asleep -> awake  = exp(LQ10)
";
        let model =
            parse_model_string(M).expect("a [markov_model] with no `type` defaults to ctmm");
        assert!(
            matches!(model.endpoints.get(&5), Some(EndpointLikelihood::Ctmm { .. })),
            "omitting `type` must yield a Ctmm endpoint"
        );
    }

    /// Bare numeric state codes (no labels) parse and map to generator indices in order.
    #[test]
    fn ctmm_bare_numeric_states_parse() {
        const M: &str = r"
[parameters]
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [0, 1]
  transition 0 -> 1 = exp(LQ01)
  transition 1 -> 0 = exp(LQ10)
";
        let model = parse_model_string(M).expect("bare-numeric-state CTMM parses");
        match model.endpoints.get(&5) {
            Some(EndpointLikelihood::Ctmm { state_codes, .. }) => {
                assert_eq!(state_codes, &vec![0, 1]);
            }
            other => panic!("expected a Ctmm endpoint, got {other:?}"),
        }
    }
}

/// Tier-2 tests for the minimal CTMM (`type = mctmm`, #2474): the parse surface and a short
/// fit. The generator construction, the hand-written-CTMM reduction oracle and the dual-vs-FD
/// parity are Tier-1 (`src/markov/endpoint.rs`); the NONMEM anchor is `tests/markov_nonmem.rs`.
#[cfg(feature = "markov")]
mod mctmm_smoke {
    use ferx_core::parser::model_parser::parse_model_string;
    use ferx_core::{fit_from_files, EndpointLikelihood, FitOptions};

    const PARAMS: &str = "[parameters]\n  theta LTAU(0.5, -5.0, 5.0)\n  theta C1(-0.3, -10.0, 10.0)\n  theta LD2(0.2, -5.0, 5.0)\n";

    fn block(body: &str) -> String {
        format!("{PARAMS}\n[markov_model]\n  type = mctmm\n  cmt = 5\n{body}")
    }

    const GOOD: &str = "  states = [none=0, mild=1, severe=2]\n  tau = exp(LTAU)\n  cutpoints = [C1, C1 + exp(LD2)]\n";

    fn err_of(src: &str) -> String {
        match parse_model_string(src) {
            Ok(_) => panic!("expected a parse error for:\n{src}"),
            Err(e) => e.to_string(),
        }
    }

    /// An mCTMM parses to a `Ctmm` endpoint with the adjacent-only generator: 2·(K−1)
    /// transitions on K states, so the CTMM machinery serves it unchanged.
    #[test]
    fn mctmm_parses_to_a_tridiagonal_ctmm() {
        let model = parse_model_string(&block(GOOD)).expect("mctmm parses");
        match model.endpoints.get(&5) {
            Some(EndpointLikelihood::Ctmm {
                n_states,
                state_codes,
                generator_fn,
                generator_program,
                generator_states,
                ..
            }) => {
                assert_eq!(*n_states, 3);
                assert_eq!(state_codes, &vec![0, 1, 2]);
                assert!(generator_states.is_empty(), "no ODE state ⇒ homogeneous");
                assert!(generator_program.is_some(), "θ-only generator is dual-evaluable");
                let q = generator_fn(&model.default_params.theta, &[], &Default::default(), &[]);
                assert_eq!(q[(0, 2)], 0.0);
                assert_eq!(q[(2, 0)], 0.0);
                for j in 0..3 {
                    assert!(q.row(j).sum().abs() < 1e-14, "row {j} must sum to zero");
                    for k in 0..3 {
                        if j != k && j.abs_diff(k) == 1 {
                            assert!(q[(j, k)] > 0.0, "adjacent rate q[{j},{k}] must be live");
                        }
                    }
                }
            }
            other => panic!("expected a Ctmm endpoint, got {other:?}"),
        }
        // Key order does not matter: `type` may come last.
        let reordered = format!("{PARAMS}\n[markov_model]\n  cmt = 5\n{GOOD}  type = mctmm\n");
        assert!(parse_model_string(&reordered).is_ok());
    }

    /// Every malformed mCTMM block is rejected with a message naming the problem.
    #[test]
    fn mctmm_parser_rejections() {
        let e = err_of(&block(&format!("{GOOD}  transition none -> mild = exp(LTAU)\n")));
        assert!(e.contains("remove the `transition` lines"), "{e}");

        let e = err_of(&block(
            "  states = [none=0, mild=1, severe=2]\n  cutpoints = [C1, C1 + exp(LD2)]\n",
        ));
        assert!(e.contains("requires `tau"), "{e}");

        let e = err_of(&block("  states = [none=0, mild=1, severe=2]\n  tau = exp(LTAU)\n"));
        assert!(e.contains("requires `cutpoints"), "{e}");

        let e = err_of(&block(
            "  states = [none=0, mild=1, severe=2]\n  tau = exp(LTAU)\n  cutpoints = [C1]\n",
        ));
        assert!(e.contains("3 states needs 2 cut-points; got 1"), "{e}");

        // List order defines adjacency; codes that disagree with it are refused.
        let e = err_of(&block(
            "  states = [none=0, severe=2, mild=1]\n  tau = exp(LTAU)\n  cutpoints = [C1, C1 + exp(LD2)]\n",
        ));
        assert!(e.contains("increasing code order") && e.contains("severe=2"), "{e}");

        let e = err_of(&block(
            "  states = [none=0, mild=1, severe=2]\n  tau = exp(LTAU)\n  cutpoints = C1\n",
        ));
        assert!(e.contains("bracketed list"), "{e}");

        // mCTMM keys are refused on a plain CTMM, so they can never be silently ignored.
        for (key, line) in [
            ("tau", "  tau = exp(LTAU)\n"),
            ("cutpoints", "  cutpoints = [C1]\n"),
            ("lp", "  lp = C1\n"),
        ] {
            let src = format!(
                "{PARAMS}\n[markov_model]\n  type = ctmm\n  cmt = 5\n  states = [a=0, b=1]\n  \
                 transition a -> b = exp(LTAU)\n{line}"
            );
            let e = err_of(&src);
            assert!(e.contains(&format!("`{key}` is a minimal-CTMM key")), "{e}");
        }
    }

    /// A linear predictor reading an ODE state routes the mCTMM to the drug-driven `Q(t)`
    /// occupancy-ODE path, exactly as the hand-written CTMM would.
    #[test]
    fn mctmm_drug_driven_lp_routes_to_the_inhomogeneous_path() {
        let src = r"
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 500.0)
  theta LTAU(0.5, -5.0, 5.0)
  theta C1(-0.3, -10.0, 10.0)
  theta EMAX(0.5, -5.0, 5.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.04 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV

[structural_model]
  ode(obs_cmt=central, states=[central])

[odes]
  d/dt(central) = -CL/V * central

[error_model]
  DV ~ proportional(PROP)

[markov_model]
  type      = mctmm
  cmt       = 5
  states    = [s0=0, s1=1]
  tau       = exp(LTAU)
  cutpoints = [C1]
  lp        = EMAX * central / V
";
        let model = parse_model_string(src).expect("drug-driven mctmm parses");
        match model.endpoints.get(&5) {
            Some(EndpointLikelihood::Ctmm { generator_states, generator_program, .. }) => {
                assert_eq!(generator_states.len(), 1, "central drives Q(t)");
                assert_eq!(generator_states[0].0, "central");
                // The occupancy-ODE path differentiates the intensities through the dual
                // state solve, so a drug-driven mCTMM keeps a program too, as a CTMM does.
                assert!(
                    generator_program.is_some(),
                    "Q(t) keeps a dual-evaluable program for the occupancy ODE"
                );
            }
            other => panic!("expected a Ctmm endpoint, got {other:?}"),
        }
    }

    /// The example model reads its dataset and runs a short fit to a finite OFV.
    #[test]
    fn mctmm_example_fits() {
        let res = fit_from_files(
            "examples/mctmm_3state.ferx",
            Some("data/mctmm_3state.csv"),
            None,
            Some(FitOptions { outer_maxiter: 3, ..Default::default() }),
        )
        .expect("mctmm fit must return Ok");
        assert!(res.ofv.is_finite(), "OFV must be finite, got {}", res.ofv);
    }
}
