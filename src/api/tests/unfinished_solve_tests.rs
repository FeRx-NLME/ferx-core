//! A solve that ends before its last requested time counts as failed: every consumer of its
//! predictions rejects the parameter point, and the fit says how often that happened.
//!
//! Each case is run on two step budgets that differ in nothing else. On the short one no
//! subject's solve finishes, and before the rule every one of these fits reported a finite,
//! plausible objective.
use super::*;
use crate::estimation::outer_policy::ofv_is_valid;
use crate::parser::model_parser::parse_model_string;

/// Michaelis-Menten elimination, so the segments are integrated, under `rk45`.
fn model(scaling: &str, error: &str, omega: &str, v: &str, max_steps: usize) -> CompiledModel {
    parse_model_string(&format!(
        "[parameters]\n  theta TVVM(20.0, 0.1, 500.0)\n  theta TVV(50.0, 1.0, 500.0)\n  \
         omega ETA_VM ~ 0.09\n  omega ETA_V ~ 0.04\n  {omega}\n  sigma S ~ 0.04\n\
         [individual_parameters]\n  VM = TVVM * exp(ETA_VM)\n  V = {v}\n\
         [structural_model]\n  ode(states=[central])\n\
         [odes]\n  d/dt(central) = -VM * central / (5 * V + central)\n\
         [scaling]\n  y = {scaling}\n\
         [error_model]\n  {error}\n\
         [fit_options]\n  ode_method = rk45\n  ode_max_steps = {max_steps}\n"
    ))
    .expect("parse")
}

/// Four subjects, a dose at 0 and one that lands on residual drug at 24 h, in two occasions.
/// The observations are the model's, off by a fixed pattern of a tenth.
fn population(bloq: bool) -> Population {
    let truth = model("central / V", "DV ~ proportional(S)", "", "TVV * exp(ETA_V)", 10_000);
    let mut subjects: Vec<Subject> = (0..4)
        .map(|i| Subject {
            id: format!("{i}"),
            doses: [0.0, 24.0].map(|t| DoseEvent::new(t, 1000.0, 1, 0.0, false, 0.0)).to_vec(),
            obs_times: vec![1.0, 8.0, 23.0, 26.0, 47.0],
            observations: vec![1.0; 5],
            obs_cmts: vec![1; 5],
            cens: vec![0; 5],
            occasions: vec![1, 1, 1, 2, 2],
            dose_occasions: vec![1, 2],
            ..Default::default()
        })
        .collect();
    let at = |subjects: Vec<Subject>| Population {
        subjects,
        covariate_names: Vec::new(),
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let preds = predict(&truth, &at(subjects.clone()), &truth.default_params).expect("predicts");
    for (k, p) in preds.iter().enumerate() {
        let (i, j) = (k / 5, k % 5);
        let off = [0.2, -0.1, 0.1, -0.2, 0.05][(i + j) % 5] + [0.15, -0.15, 0.05, -0.05][i];
        subjects[i].observations[j] = p.pred * (1.0 + off);
        if bloq && j == 4 {
            subjects[i].cens[j] = 1;
        }
    }
    at(subjects)
}

/// What `W_ODE_SOLVE_UNFINISHED` counts: during the fit, at the estimates. 0 where it is absent.
fn unfinished(r: &FitResult) -> (u64, u64) {
    let told = |w: &&WarningEntry| w.message.starts_with("W_ODE_SOLVE_UNFINISHED");
    r.warnings_structured.iter().find(told).map_or((0, 0), |w| {
        let d = w.details.as_ref().expect("details");
        let n = |k: &str| d[k].as_u64().expect("a count");
        (n("unfinished_during_fit"), n("unfinished_at_estimates"))
    })
}

/// Whether `W_ODE_SOLVE_UNFINISHED` names FOCEI as the way round the solve at `η = 0`. `None`
/// where the fit has no such line.
fn advises_focei(r: &FitResult) -> Option<bool> {
    let w = r.warnings.iter().find(|w| w.starts_with("W_ODE_SOLVE_UNFINISHED"))?;
    Some(w.contains("method = focei"))
}

const V: &str = "TVV * exp(ETA_V)";
const PROP: &str = "DV ~ proportional(S)";

/// Every likelihood and every estimator, on a budget no solve finishes within and on one every
/// solve does: the first is never scored, is not converged and names the budget, and the second
/// says nothing about it. Mutations, each on its own case: the readout of an unfinished state
/// evaluated (`log`), the LTBS floor taken for a `NaN` prediction (`ltbs`), the bound's gate
/// dropped (`vi`), standard errors taken there (those with a covariance step), the solver's tail padded with the last state (all).
#[test]
fn no_likelihood_and_no_estimator_scores_an_unfinished_solve() {
    let kappa = ("kappa KAPPA_V ~ 0.02", "TVV * exp(ETA_V + KAPPA_V)");
    let conc = "central / V";
    let log = "5 + log(max(central, 0.001) / V)";
    use EstimationMethod as M;
    // name, readout, error model, omega line and V, method, quadrature nodes
    let cases = [
        ("focei", conc, PROP, ("", V), M::FoceI, 1),
        ("foce", conc, PROP, ("", V), M::Foce, 1),
        ("gn", conc, PROP, ("", V), M::FoceGn, 1),
        ("laplace", conc, PROP, ("", V), M::Laplace, 1),
        ("agq", conc, PROP, ("", V), M::Laplace, 3),
        ("saem", conc, PROP, ("", V), M::Saem, 1),
        ("imp", conc, PROP, ("", V), M::Imp, 1),
        ("vi", conc, PROP, ("", V), M::Vi, 1),
        ("log", log, "DV ~ additive(S)", ("", V), M::FoceI, 1),
        ("ltbs", conc, "log(DV) ~ additive(S)", ("", V), M::FoceI, 1),
        ("m3", conc, PROP, ("", V), M::FoceI, 1),
        ("iov", conc, PROP, kappa, M::FoceI, 1),
    ];
    for (name, scaling, error, (omega, v), method, n_agq) in cases {
        let pop = population(name == "m3");
        for (max_steps, finishes) in [(3, false), (10_000, true)] {
            let model = model(scaling, error, omega, v, max_steps);
            let opts = FitOptions {
                method,
                n_agq,
                outer_maxiter: 3,
                run_covariance_step: ["focei", "foce", "gn", "saem", "imp", "vi"].contains(&name),
                ode_method: crate::ode::OdeMethod::Rk45,
                ode_max_steps: max_steps,
                saem_n_exploration: 3,
                saem_n_convergence: 3,
                imp_iterations: 2,
                imp_samples: 50,
                vi_iters: 20,
                bloq_method: (name == "m3").then_some(BloqMethod::M3),
                threads: Some(2),
                ..Default::default()
            };
            let r = fit(&model, &pop, &model.default_params, &opts).expect(name);
            let ofv = r.vi.as_ref().map_or(r.ofv, |v| v.neg_two_elbo);
            assert_eq!(ofv_is_valid(ofv), finishes, "{name}, {max_steps} steps: {ofv}");
            // A draw far out may need more steps than any budget here, so the search's count is
            // not asserted to be 0.
            assert_eq!(unfinished(&r).1 == 0, finishes, "{name}, {max_steps} steps");
            if opts.run_covariance_step {
                let refused = r.warnings.iter().any(|w| {
                    w.starts_with("Covariance step failed: the objective at the estimates is not")
                });
                assert_eq!(refused, !finishes, "{name}: {:?}", r.warnings);
                assert!(finishes || r.covariance_matrix.is_none(), "{name}");
            }
            if finishes {
                assert!(r.subjects.iter().all(|s| s.ipred.iter().all(|p| p.is_finite())), "{name}");
            } else {
                assert!(!r.converged, "{name}");
                assert!(
                    r.warnings.iter().any(|w| w.starts_with("W_NONFINITE_OBJECTIVE")),
                    "{name}"
                );
                for s in &r.subjects {
                    assert!(s.ipred[4].is_nan() && s.pred[4].is_nan(), "{name}: {:?}", s.ipred);
                }
            }
        }
    }
}

/// The endpoints that read the solve through a hazard, a generator or a filter reject it too.
#[test]
fn a_hazard_a_generator_and_a_filter_reject_an_unfinished_solve() {
    let cases = [
        ("warfarin_sde", "warfarin", true),
        ("pktte_joint", "pktte_joint", cfg!(feature = "survival")),
        ("ctmm_pd_2state", "ctmm_pd_2state", cfg!(feature = "markov")),
    ];
    for (name, data, _) in cases.into_iter().filter(|c| c.2) {
        let parsed = crate::parser::model_parser::parse_full_model_file(std::path::Path::new(
            &format!("examples/{name}.ferx"),
        ))
        .expect(name);
        let file = format!("data/{data}.csv");
        let mut pop =
            read_population_for(&parsed.model, &None, &file, None, None, None, &[]).expect(name).0;
        pop.subjects.truncate(3);
        for (max_steps, finishes) in [(2, false), (100_000, true)] {
            let opts = FitOptions {
                outer_maxiter: 1,
                run_covariance_step: false,
                ode_method: crate::ode::OdeMethod::Rk45,
                ode_max_steps: max_steps,
                threads: Some(2),
                ..parsed.fit_options.clone()
            };
            let r = fit(&parsed.model, &pop, &parsed.model.default_params, &opts).expect(name);
            assert_eq!(ofv_is_valid(r.ofv), finishes, "{name}, {max_steps} steps: {}", r.ofv);
            assert_eq!(unfinished(&r).1 == 0, finishes, "{name}, {max_steps} steps");
        }
    }
}

/// The derivative walk's readout fails with the value's: an expression that floors its operand
/// gives no finite prediction, and no zero slope, at a time the solve did not reach. Mutation:
/// `resolve_obs_readout` evaluating it.
#[test]
fn a_readout_that_floors_its_operand_is_nan_in_the_derivative_walk_too() {
    use crate::sens::dual2::Dual2;
    use ferx_model::sens::ode_provider::adjoint::{record_ode, ThetaLeaves};
    let pop = population(false);
    for (max_steps, finishes) in [(3, false), (10_000, true)] {
        let m = model("5 + log(max(central, 0.001) / V)", "DV ~ additive(S)", "", V, max_steps);
        let theta = &m.default_params.theta;
        let th: Vec<Dual2<2>> = theta.iter().map(|&t| Dual2::constant(t)).collect();
        let et = [Dual2::<2>::var(0.1, 0), Dual2::<2>::var(-0.1, 1)];
        let leaves = ThetaLeaves::theta(&th);
        let y = record_ode(&m, &pop.subjects[0], theta, &[0.1, -0.1], &leaves, &et).expect("walks");
        let value = predict(&m, &pop, &m.default_params).expect("predicts")[4].pred;
        assert_eq!(value.is_finite(), finishes, "{value}");
        let last = &y[4];
        for x in [last.value, last.grad[0], last.hess[1][0]] {
            assert_eq!(x.is_finite(), finishes, "{last:?}");
        }
    }
}

/// No hazard beside a cumulative hazard that is `NaN`, though this one's expression floors a
/// `NaN` concentration to a finite rate. Mutation: `ode_cumhaz_hazard` evaluating it.
#[cfg(feature = "survival")]
#[test]
fn a_hazard_that_floors_its_operand_is_nan_where_the_solve_did_not_reach() {
    let src = std::fs::read_to_string("examples/pktte_joint.ferx").expect("example");
    let src =
        src.replace("hazard = H0 * exp(BETA * (central / V))", "hazard = H0 * max(central, 1)");
    for (max_steps, finishes) in [(2, false), (100_000, true)] {
        let opts = format!("[fit_options]\n  ode_method = rk45\n  ode_max_steps = {max_steps}\n");
        let m = parse_model_string(&src.replace("[fit_options]\n", &opts)).expect("parse");
        assert!(src.contains("max(central, 1)"));
        let file = "data/pktte_joint.csv";
        let pop = read_population_for(&m, &None, file, None, None, None, &[]).expect("data").0;
        let chz = m
            .endpoints
            .values()
            .find_map(|e| match e {
                EndpointLikelihood::Tte {
                    hazard: HazardSpec::OdeAccumulated { chz_state },
                    ..
                } => Some(*chz_state),
                _ => None,
            })
            .expect("an accumulated hazard");
        let (theta, eta) = (&m.default_params.theta, vec![0.0; m.n_eta]);
        let (cum, haz) =
            crate::survival::ode_cumhaz_hazard(&m, &pop.subjects[0], chz, theta, &eta, &[20.0]);
        assert_eq!((cum[0].is_finite(), haz[0].is_finite()), (finishes, finishes), "{haz:?}");
    }
}

/// A fit whose search meets points that cannot be integrated goes round them: it ends where the
/// fit with a larger budget ends, to the bit, and reports them as the search's alone.
#[test]
fn a_fit_that_meets_unfinished_solves_recovers_and_counts_them() {
    let pop = population(false);
    let run = |max_steps: usize| {
        let model = model("central / V", PROP, "", V, max_steps);
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            ode_method: crate::ode::OdeMethod::Rk45,
            ode_max_steps: max_steps,
            run_covariance_step: false,
            threads: Some(1),
            ..Default::default()
        };
        fit(&model, &pop, &model.default_params, &opts).expect("fits")
    };
    let (short, long) = (run(RECOVERS_AT), run(100_000));
    assert_eq!(unfinished(&long), (0, 0));
    let (search, estimates) = unfinished(&short);
    assert!(search > 0 && estimates == 0, "{search} {estimates}");
    assert!(short.converged && ofv_is_valid(short.ofv), "{:?}", short.warnings);
    // Two searches that took different steps, to one optimum.
    assert!((short.ofv - long.ofv).abs() < 1e-3, "{} {}", short.ofv, long.ofv);
}

/// Where the start of an inner search has no value there is no gradient to take: the search ends
/// after that evaluation instead of differencing one failed solve against another. Measured, for
/// an evaluation of the population: 537 unfinished solves, 793 with the differences; under IOV
/// 101 and 169. Mutation: the finite-difference gradient taken anyway, in either search.
#[test]
fn a_search_from_an_undefined_start_takes_no_differences() {
    let pop = population(false);
    let kappa = ("kappa KAPPA_V ~ 0.02", "TVV * exp(ETA_V + KAPPA_V)");
    for ((omega, v), most) in [(("", V), 650), (kappa, 130)] {
        let model = model("central / V", PROP, omega, v, 3);
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            ode_method: crate::ode::OdeMethod::Rk45,
            ode_max_steps: 3,
            outer_maxiter: 0,
            run_covariance_step: false,
            ode_ofv_check: false,
            threads: Some(1),
            ..Default::default()
        };
        let r = fit(&model, &pop, &model.default_params, &opts).expect("evaluates");
        let (n, _) = unfinished(&r);
        eprintln!("MEASURE {omega}: {n} unfinished solves");
        assert!(n > 0 && n < most, "{omega}: {n}");
    }
}

/// A trial of the outer search at which a subject has no objective is rejected without a gradient,
/// and the fit goes on to the optimum of the larger budget. Mutation: the gradient formed anyway.
#[test]
fn a_trial_without_an_objective_forms_no_gradient() {
    let pop = population(false);
    let model = model("central / V", PROP, "", V, 10_000);
    let run = |max_steps: usize, vm: f64| {
        let mut start = model.default_params.clone();
        start.theta[0] = vm;
        let opts = FitOptions {
            method: EstimationMethod::FoceI,
            ode_method: crate::ode::OdeMethod::Rk45,
            ode_max_steps: max_steps,
            run_covariance_step: false,
            threads: Some(1),
            ..Default::default()
        };
        let before = crate::estimation::outer_optimizer::UNDEFINED_TRIALS
            .load(std::sync::atomic::Ordering::Relaxed);
        let r = fit(&model, &pop, &start, &opts).expect("fits");
        let n = crate::estimation::outer_optimizer::UNDEFINED_TRIALS
            .load(std::sync::atomic::Ordering::Relaxed)
            - before;
        (r, n)
    };
    let ((short, n), (long, _)) = (run(12, 200.0), run(100_000, 200.0));
    eprintln!("MEASURE {n} undefined trials, {:x} {:?}", short.ofv.to_bits(), unfinished(&short));
    assert!(n > 0, "the search must meet such a trial");
    assert!(short.converged && unfinished(&short).0 > 0, "{:?}", short.warnings);
    // Measured: 1.4e-14.
    assert!((short.ofv - long.ofv).abs() < 1e-6, "{} {}", short.ofv, long.ofv);
}

/// The step budget at which this data's search, and nothing at its estimates, runs short.
const RECOVERS_AT: usize = 20;

/// A simulated data set has no number at a time its solve did not reach, so the fit to it is refused
/// by name. Mutation: the positivity floor on every value (`NaN.max(0.001)` is 0.001, which the fit
/// takes for an observation).
#[test]
fn a_simulation_whose_solve_did_not_finish_is_not_fitted() {
    for (max_steps, finishes) in [(3, false), (10_000, true)] {
        let text = format!(
            "[parameters]\n  theta TVVM(20.0, 0.1, 500.0)\n  theta TVV(50.0, 1.0, 500.0)\n  \
             omega ETA_VM ~ 0.09\n  sigma S ~ 0.04\n[individual_parameters]\n  \
             VM = TVVM * exp(ETA_VM)\n  V = TVV\n[structural_model]\n  \
             ode(obs_cmt=central, states=[central])\n[odes]\n  \
             d/dt(central) = -VM * central / (5 * V + central)\n[scaling]\n  y = central / V\n\
             [error_model]\n  DV ~ proportional(S)\n[fit_options]\n  method = focei\n  \
             maxiter = 1\n  covariance = false\n  ode_method = rk45\n  \
             ode_max_steps = {max_steps}\n[simulation]\n  n_subjects = 3\n  dose_amt = 1000.0\n  \
             dose_cmt = 1\n  times = [1.0, 24.0, 47.0]\n  seed = 1\n"
        );
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("m.ferx");
        std::fs::write(&path, text).expect("write model");
        let run = run_model_simulate(path.to_str().unwrap());
        if finishes {
            let (_, pop) = run.expect("simulates and fits");
            assert!(pop.subjects.iter().all(|s| s.observations.iter().all(|&dv| dv > 0.001)));
        } else {
            let code =
                run.expect_err("no data to fit").diagnostic().expect("a diagnostic").code.clone();
            assert_eq!(code, "E_NONFINITE_DV");
        }
    }
}

/// A model whose solve at `η = 0` runs out of 100 steps where the one at any `|ETA_V|` past a few
/// hundredths does not: a decoupled state is stiff around `η = 0` alone, for a subject with
/// `BAD = 1`. The other states do not read it, so a budget that lets it finish gives the
/// prediction the short budget misses.
fn stiff_at_zero(kappa: bool, error: &str, max_steps: usize) -> CompiledModel {
    parse_model_string(&stiff_at_zero_text(kappa, error, max_steps)).expect("parse")
}

fn stiff_at_zero_text(kappa: bool, error: &str, max_steps: usize) -> String {
    let (line, k) = if kappa { ("kappa KAPPA_V ~ 0.02", " + KAPPA_V") } else { ("", "") };
    format!(
        "[parameters]\n  theta TVVM(20.0, 0.1, 500.0)\n  theta TVV(50.0, 1.0, 500.0)\n  \
         omega ETA_VM ~ 0.09\n  omega ETA_V ~ 0.04\n  {line}\n  sigma S ~ 0.04\n\
         [individual_parameters]\n  VM = TVVM * exp(ETA_VM)\n  V = TVV * exp(ETA_V{k})\n  \
         KF = 1 + 100 * BAD * exp(0 - (50 * ETA_V)^2)\n\
         [structural_model]\n  ode(states=[central, fast])\n\
         [odes]\n  d/dt(central) = -VM * central / (5 * V + central)\n  \
         d/dt(fast) = -KF * (fast - 1)\n\
         [scaling]\n  y = central / V\n[error_model]\n  {error}\n[covariates]\n  BAD continuous\n\
         [fit_options]\n  ode_method = rk45\n  ode_max_steps = {max_steps}\n"
    )
}

/// [`population`] with `BAD = 1` on subject 2 alone, whose first sample after each dose is
/// high enough to put its mode at a low `V`, away from `η = 0`.
fn population_with_a_bad_subject() -> Population {
    let mut pop = population(false);
    pop.covariate_names = vec!["BAD".into()];
    for (i, s) in pop.subjects.iter_mut().enumerate() {
        s.covariates.insert("BAD".into(), f64::from(u8::from(i == BAD)));
        if i == BAD {
            for j in [0, 3] {
                s.observations[j] *= 1.8;
            }
        }
    }
    pop
}

const BAD: usize = 2;
const SHORT: usize = 100;
const LONG: usize = 10_000;

/// The FOCE-family marginal of `s` at `(η, H, κ)`, stacked where the model has IOV.
fn marginal(
    m: &CompiledModel, s: &Subject, p: &ModelParameters,
    at: (&DVector<f64>, &DMatrix<f64>, &[DVector<f64>]), interaction: bool,
) -> f64 {
    use crate::stats::likelihood::{foce_subject_nll, foce_subject_nll_iov};
    let ((eta, h, kappas), sigma) = (at, &p.sigma.values);
    match &p.omega_iov {
        Some(o) => {
            foce_subject_nll_iov(m, s, &p.theta, eta, h, &p.omega, sigma, interaction, kappas, o)
        }
        None => foce_subject_nll(m, s, &p.theta, eta, h, &p.omega, sigma, &[], interaction),
    }
}

/// FOCE holds the residual variance at the prediction for `η = 0`. Where that solve does not
/// finish, a subject whose individual solve does has no objective: not in the marginal, not in
/// its two exact gradients and not in the search for its EBE, with and without IOV. FOCEI, which
/// reads no such prediction, scores it. Before, the missing variance was scored as 1e-12.
/// Mutations, each on its own assertion: the check dropped from either marginal, from
/// `objective_run`, from either search.
#[test]
fn foce_rejects_a_subject_whose_solve_at_eta_zero_does_not_finish() {
    use crate::estimation::inner_optimizer::{find_ebe_with_variance, EbeResult, EbeVariance};
    use crate::stats::likelihood as lik;
    use ferx_model::sens::ode_provider::adjoint::{
        subject_adjoint_gradient, subject_fixed_ebe_score_at, Objective, PackedPoint,
    };
    let pop = population_with_a_bad_subject();
    let s = &pop.subjects[BAD];
    for kappa in [false, true] {
        let long = stiff_at_zero(kappa, PROP, LONG);
        let short = stiff_at_zero(kappa, PROP, SHORT);
        let p = &long.default_params;
        let solve = |m: &CompiledModel, init: Option<&[f64]>| {
            find_ebe_with_variance(m, s, p, 200, 1e-6, init, None, 0, EbeVariance::Population)
        };
        let nll = |m: &CompiledModel, e: &EbeResult, interaction: bool| {
            marginal(m, s, p, (&e.eta, &e.h_matrix, &e.kappas), interaction)
        };
        let mode = solve(&long, Some(&[0.0, -0.3]));
        assert!(mode.converged && mode.eta[1].abs() > 0.1, "{kappa}: {:?}", mode.eta);
        let mut stacked = mode.eta.as_slice().to_vec();
        mode.kappas.iter().for_each(|k| stacked.extend(k.iter()));
        let x = crate::estimation::parameterization::pack_params(p);
        let pt = PackedPoint::new(p, &x).expect("packs");
        let gradient =
            |m: &CompiledModel, o: Objective| subject_adjoint_gradient(m, s, p, &x, &stacked, o);
        let score = |m: &CompiledModel, interaction: bool| {
            subject_fixed_ebe_score_at(m, s, &pt, &stacked, &mode.h_matrix, interaction)
        };

        // The premise: at the mode both budgets finish, and FOCEI scores the subject.
        assert!(lik::is_usable_subject_nll(nll(&short, &mode, true)), "{kappa}");
        assert!(score(&short, true).is_some(), "{kappa}");

        assert!(lik::is_usable_subject_nll(nll(&long, &mode, false)), "{kappa}");
        assert_eq!(nll(&short, &mode, false), lik::SUBJECT_SENTINEL_NLL, "{kappa}");
        // Where the solve finishes nothing changed: the marginal is, to the bit, its own terms
        // with `R` at `f(η = 0)`, which carry no check.
        if !kappa {
            let at = |eta: &[f64]| lik::model_predictions(&long, s, &p.theta, eta);
            let terms = lik::foce_subject_nll_standard(
                s,
                &at(mode.eta.as_slice()),
                &mode.eta,
                &mode.h_matrix,
                &p.omega,
                &p.sigma.values,
                &long.error_spec,
                &[],
                long.bloq_in_force(),
                &[],
                None,
                Some(&at(&[0.0, 0.0])),
                None,
            );
            assert_eq!(nll(&long, &mode, false).to_bits(), terms.to_bits());
        }
        assert!(gradient(&long, Objective::Foce).is_some(), "{kappa}");
        assert!(gradient(&short, Objective::Foce).is_none(), "{kappa}");
        assert!(score(&long, false).is_some(), "{kappa}");
        assert!(score(&short, false).is_none(), "{kappa}");

        // The search, cold and from the mode itself.
        for init in [None, Some(stacked.as_slice())] {
            let e = solve(&short, init);
            assert_eq!((e.nll, e.converged), (lik::SUBJECT_SENTINEL_NLL, false), "{kappa}");
            assert!(!e.h_matrix.is_empty() && e.h_matrix.iter().all(|h| h.is_nan()), "{kappa}");
            assert_eq!(e.kappas.len(), mode.kappas.len(), "{kappa}");
            assert_eq!(e.eta.as_slice(), init.map_or(&[0.0, 0.0][..], |i| &i[..2]), "{kappa}");
        }
    }
}

/// One such subject leaves the fit without an objective. The fit says so, names the subject and
/// the term, and gives that subject no CWRES; the others keep theirs. With the budget its solve
/// needs, the same fit has an objective. The solver's own line names FOCEI. Mutations: the term's
/// note, the FOCEI advice switched off in `fit`.
#[test]
fn a_fit_names_the_subject_foce_cannot_score() {
    let pop = population_with_a_bad_subject();
    for kappa in [false, true] {
        for (max_steps, finishes) in [(SHORT, false), (LONG, true)] {
            let model = stiff_at_zero(kappa, PROP, max_steps);
            let opts = FitOptions {
                method: EstimationMethod::Foce,
                outer_maxiter: 0,
                run_covariance_step: false,
                ode_ofv_check: false,
                ode_method: crate::ode::OdeMethod::Rk45,
                ode_max_steps: max_steps,
                threads: Some(2),
                ..Default::default()
            };
            let r = fit(&model, &pop, &model.default_params, &opts).expect("evaluates");
            assert_eq!(ofv_is_valid(r.ofv), finishes, "{kappa}: {}", r.ofv);
            let told = r.warnings.iter().find(|w| w.starts_with("W_NONFINITE_OBJECTIVE"));
            assert_eq!(told.is_none(), finishes, "{kappa}: {:?}", r.warnings);
            assert_eq!(advises_focei(&r), (!finishes).then_some(true), "{:?}", r.warnings);
            if let Some(w) = told {
                let term = "failed term: residual variance at the population prediction (η = 0)";
                assert!(w.contains("1 of 4 subjects") && w.contains(term), "{w}");
            }
            for (i, s) in r.subjects.iter().enumerate() {
                let scored = finishes || i != BAD;
                assert!(s.cwres.iter().all(|c| c.is_finite() == scored), "{kappa} {i}");
            }
        }
    }
}

/// Only a row scored with a variance that reads the missing prediction rejects its subject.
/// Mutations: any `NaN` taken (the additive endpoint), the magnitude's arm dropped, and that arm
/// asked of the model instead of the row's endpoint.
#[test]
fn a_missing_prediction_counts_only_where_a_variance_reads_it() {
    use crate::stats::likelihood::variance_preds_missing as missing;
    let mut s = population(false).subjects.swap_remove(0);
    s.obs_cmts = vec![1, 1, 2, 1, 2];
    let at = |j: usize| {
        let mut f = vec![1.0; 5];
        f[j] = f64::NAN;
        f
    };
    let endpoints = |first: &str| {
        parse_model_string(&format!(
            "[parameters]\n  theta TVCL(1.0, 0.1, 10.0)\n  omega ETA_CL ~ 0.09\n  \
             sigma P ~ 0.04\n  sigma A ~ 0.04\n[individual_parameters]\n  \
             CL = TVCL * exp(ETA_CL)\n[structural_model]\n  ode(states=[a, b])\n[odes]\n  \
             d/dt(a) = -CL * a\n  d/dt(b) = CL * a\n[scaling]\n  y[CMT=1] = a\n  \
             y[CMT=2] = b\n[error_model]\n  CMT=1: DV ~ {first}\n  CMT=2: DV ~ additive(A)\n"
        ))
        .expect("parse")
    };
    let two = endpoints("proportional(P)");
    for m in [&two, &endpoints("additive(P * exp(0.1 * IPRED))")] {
        assert!(m.has_f_dependent_variance());
        assert!(missing(m, &s, Some(&at(3))) && !missing(m, &s, Some(&at(4))));
    }
    assert!(!missing(&two, &s, Some(&[1.0; 5])) && !missing(&two, &s, None));
    // An additive error whose magnitude reads the prediction.
    let magnitude = |m: &str| model("central / V", &format!("DV ~ additive(S{m})"), "", V, 100);
    let (reads, plain) = (magnitude(" * exp(0.1 * IPRED)"), magnitude(""));
    assert!(missing(&reads, &s, Some(&at(4))) && !missing(&plain, &s, Some(&at(4))));
    s.fremtype = vec![0, 0, 0, 100, 0];
    assert!(!missing(&two, &s, Some(&at(3))) && missing(&two, &s, Some(&at(1))));
}

/// An event row is not scored with the residual variance, so a missing population prediction
/// there rejects nothing, though the model's one error model covers every compartment. Mutation:
/// the endpoint's arm of `variance_preds_missing`.
#[cfg(feature = "survival")]
#[test]
fn a_missing_prediction_on_an_event_row_does_not_count() {
    use crate::stats::likelihood::variance_preds_missing as missing;
    let src = std::fs::read_to_string("examples/pktte_joint.ferx").expect("example");
    let m = parse_model_string(&src).expect("parse");
    let mut s = population(false).subjects.swap_remove(0);
    s.obs_cmts = vec![2, 2, 2, 2, 3];
    let at = |j: usize| (0..5).map(|i| if i == j { f64::NAN } else { 1.0 }).collect::<Vec<_>>();
    assert!(missing(&m, &s, Some(&at(3))) && !missing(&m, &s, Some(&at(4))));
}

/// One-node Laplace scores the conditional variance, so it has an objective where the solve at
/// `η = 0` alone fails, but without interaction its CWRES take `R` at that prediction. They are
/// missing for that subject, not standardised by a variance of 1e-12. Under M3 a censored row has
/// no CWRES and takes no part in the others', so those stay where only its prediction is missing.
/// The solver's own line does not name FOCEI, which would change the method, not repair it.
/// Mutations: the check in `compute_subject_results`, its censored rows left in, the FOCEI advice
/// given to every method.
#[test]
fn a_scored_subject_without_a_population_prediction_has_no_cwres() {
    let pop = population_with_a_bad_subject();
    for (max_steps, finishes) in [(SHORT, false), (LONG, true)] {
        let model = stiff_at_zero(false, PROP, max_steps);
        let opts = FitOptions {
            method: EstimationMethod::Laplace,
            interaction: false,
            outer_maxiter: 0,
            run_covariance_step: false,
            ode_ofv_check: false,
            ode_method: crate::ode::OdeMethod::Rk45,
            ode_max_steps: max_steps,
            threads: Some(2),
            ..Default::default()
        };
        let r = fit(&model, &pop, &model.default_params, &opts).expect("evaluates");
        assert!(ofv_is_valid(r.ofv), "{}", r.ofv);
        assert_eq!(advises_focei(&r), (!finishes).then_some(false), "{:?}", r.warnings);
        for (i, s) in r.subjects.iter().enumerate() {
            assert!(s.ipred.iter().chain(&s.iwres).all(|v| v.is_finite()), "{i}");
            let has = finishes || i != BAD;
            assert!(s.cwres.iter().all(|c| c.is_finite() == has), "{i}: {:?}", s.cwres);
        }

        // The rows the solve at η = 0 misses, censored.
        let mut m3 = stiff_at_zero(false, PROP, max_steps);
        m3.bloq_method = crate::types::BloqMethod::M3;
        let (mut pop, theta) = (pop.clone(), &m3.default_params.theta);
        let short = stiff_at_zero(false, PROP, SHORT);
        let f0 = crate::stats::likelihood::population_variance_preds(
            &short,
            &pop.subjects[BAD],
            theta,
            2,
        );
        let cens: Vec<i8> = f0.expect("read").iter().map(|f| i8::from(f.is_nan())).collect();
        assert!(cens.contains(&0) && cens.contains(&1), "{cens:?}");
        pop.subjects[BAD].cens = cens.clone();
        let opts = FitOptions { bloq_method: Some(crate::types::BloqMethod::M3), ..opts };
        let r = fit(&m3, &pop, &m3.default_params, &opts).expect("evaluates");
        assert!(ofv_is_valid(r.ofv), "{}", r.ofv);
        for (c, z) in cens.iter().zip(&r.subjects[BAD].cwres) {
            assert_eq!(z.is_finite(), *c == 0, "{cens:?} {:?}", r.subjects[BAD].cwres);
        }
    }
}

/// The marginals FOCE takes beside an event or under a density read no population prediction, yet
/// their mode comes from the search that holds the variance there. With every concentration below
/// the limit nothing else in them is undefined, so they scored the start of a search that never
/// ran. They reject the subject too, with and without IOV. Mutation: the check moved back below
/// either branch of either marginal.
#[cfg(feature = "survival")]
#[test]
fn foce_beside_an_event_or_a_density_rejects_the_subject_too() {
    use crate::stats::likelihood as lik;
    use crate::types::{BloqMethod, EventType, ObsRecord};
    let mut s = population_with_a_bad_subject().subjects.swap_remove(BAD);
    s.cens = vec![1; 5];
    let eta = DVector::from_vec(vec![0.0, -0.3]);
    for kappa in [false, true] {
        let kappas = vec![DVector::zeros(1); if kappa { 2 } else { 0 }];
        for event in [true, false] {
            let mut s = s.clone();
            if event {
                let (time, event_type) = (47.0, EventType::Exact);
                s.obs_records =
                    vec![ObsRecord::Event { time, event_type, entry_time: 0.0, cmt: 3 }];
            }
            let at = |max_steps: usize, interaction: bool| {
                let src = stiff_at_zero_text(kappa, PROP, max_steps);
                let src = if event {
                    src + "[event_model]\n  cmt = 3\n  family = exponential\n  scale = 0.01\n"
                } else {
                    src.replace("omega ETA_VM ~ 0.09", "omega ETA_VM ~ 0.09 density logistic")
                };
                let mut m = parse_model_string(&src).expect("parse");
                m.bloq_method = BloqMethod::M3;
                let h = DMatrix::zeros(5, 2);
                marginal(&m, &s, &m.default_params, (&eta, &h, &kappas), interaction)
            };
            let what = format!("kappa {kappa}, event {event}");
            assert!(lik::is_usable_subject_nll(at(LONG, false)), "{what}");
            assert!(lik::is_usable_subject_nll(at(SHORT, true)), "{what}");
            assert_eq!(at(SHORT, false), lik::SUBJECT_SENTINEL_NLL, "{what}");
        }
    }
}

/// The advice goes by the stages that ran, each with its own interaction flag, not by the last
/// one, which FOCEI is here. Mutation: the flag of the last stage read for every stage.
#[test]
fn focei_is_advised_after_a_chain_with_a_stage_that_needs_the_solve_at_eta_zero() {
    use EstimationMethod::{Foce, FoceGn, FoceI};
    let model = stiff_at_zero(false, PROP, SHORT);
    let pop = population_with_a_bad_subject();
    for (first, interaction, advised) in
        [(FoceGn, false, true), (FoceGn, true, false), (Foce, true, true), (FoceI, false, false)]
    {
        let opts = FitOptions {
            method: FoceI,
            methods: vec![first, FoceI],
            interaction,
            outer_maxiter: 0,
            run_covariance_step: false,
            ode_ofv_check: false,
            ode_method: crate::ode::OdeMethod::Rk45,
            ode_max_steps: SHORT,
            threads: Some(2),
            ..Default::default()
        };
        let r = fit(&model, &pop, &model.default_params, &opts).expect("evaluates");
        assert_eq!(advises_focei(&r), Some(advised), "{first:?} {interaction}: {:?}", r.warnings);
    }
}

/// FOCE with an additive error holds no variance at `η = 0`, so its unfinished solves (here those
/// of PRED) are no reason to name FOCEI. Mutation: the advice given to every FOCE fit.
#[test]
fn focei_is_not_advised_where_foce_needs_no_solve_at_eta_zero() {
    let model = stiff_at_zero(false, "DV ~ additive(S)", SHORT);
    let opts = FitOptions {
        method: EstimationMethod::Foce,
        outer_maxiter: 0,
        run_covariance_step: false,
        ode_ofv_check: false,
        ode_method: crate::ode::OdeMethod::Rk45,
        ode_max_steps: SHORT,
        threads: Some(2),
        ..Default::default()
    };
    let pop = population_with_a_bad_subject();
    let r = fit(&model, &pop, &model.default_params, &opts).expect("evaluates");
    assert!(ofv_is_valid(r.ofv), "{}", r.ofv);
    assert_eq!(advises_focei(&r), Some(false), "{:?}", r.warnings);
}
