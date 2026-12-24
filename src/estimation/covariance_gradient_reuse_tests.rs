//! #3638 (gap 6): the covariance step takes its stationarity gradient from the analytic
//! R-matrix pass (`Σᵢ dFᵢ/dx`, plus the penalties) instead of a second forward and reverse
//! sweep over the population. The two routes must agree on the matrix, the Newton decrement
//! and every warning; a fit whose pass does not form the exact sum must take the fresh one.
use super::{compute_covariance, CovarianceOutput, CovarianceStepResult, GRADIENT_REUSE};
use crate::estimation::parameterization::pack_params;
use crate::types::{CompiledModel, CovarianceMethod, FitOptions, Population};
use nalgebra::{DMatrix, DVector};

fn load(example: &str, data: &str, edit: impl Fn(String) -> String) -> (CompiledModel, Population) {
    let src = std::fs::read_to_string(format!("examples/{example}.ferx")).expect("model file");
    let model = crate::parser::model_parser::parse_model_string(&edit(src)).expect("parse");
    let (pop, _) = crate::api::read_population_for(
        &model,
        &None,
        &format!("data/{data}.csv"),
        None,
        None,
        None,
        &[],
    )
    .expect("data");
    (model, pop)
}

/// The example's initial estimates moved to warfarin's FOCEI minimum (where `R` is positive
/// definite and unclipped, so the stationarity test runs): a line starting with `key` has its
/// first occurrence of `old` replaced by `new`. A held (`FIX`) parameter is moved too, and
/// stays held. Every edit must land on exactly one line, so a reformatted example fails here
/// instead of silently running at its initial estimates.
fn at_minimum(src: String) -> String {
    let edits = [
        ("theta TVCL", "0.2,", "0.1327,"),
        ("theta TVV", "10.0,", "7.74,"),
        ("theta TVKA", "1.5,", "0.81,"),
        ("omega ETA_CL", "0.09", "0.0286"),
        ("omega ETA_V ", "0.04", "0.0096"),
        ("omega ETA_KA", "0.30", "0.336"),
        ("sigma PROP_ERR", "0.02", "0.0106"),
    ];
    let mut applied = [0usize; 7];
    let out = src
        .lines()
        .map(|l| {
            let t = l.trim_start();
            match edits.iter().position(|(k, _, _)| t.starts_with(k)) {
                Some(i) if l.contains(edits[i].1) => {
                    applied[i] += 1;
                    l.replacen(edits[i].1, edits[i].2, 1)
                }
                _ => l.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    for (&(key, old, _), &n) in edits.iter().zip(&applied) {
        assert_eq!(n, 1, "`{key}` with `{old}` matched {n} lines, not one");
    }
    out
}

fn opts(interaction: bool) -> FitOptions {
    FitOptions {
        interaction,
        covariance_method: CovarianceMethod::Hessian,
        ..FitOptions::default()
    }
}

/// The covariance step at the model's initial estimates, with the gradient reuse `reuse`
/// allowed or forced off; the output and how many stationarity tests took the reused gradient.
fn run(
    model: &CompiledModel, pop: &Population, o: &FitOptions, reuse: bool,
) -> (CovarianceOutput, usize) {
    let p = model.default_params.clone();
    let x = pack_params(&p);
    let (etas, hs): (Vec<DVector<f64>>, Vec<DMatrix<f64>>) = pop
        .subjects
        .iter()
        .map(|s| {
            let e = crate::estimation::inner_optimizer::find_ebe_for_stage(
                model, s, &p, 200, 1e-8, None, None, 0, o,
            );
            (e.eta, e.h_matrix)
        })
        .unzip();
    let kappas = vec![Vec::new(); pop.subjects.len()];
    GRADIENT_REUSE.with(|c| c.set((0, !reuse)));
    let out = compute_covariance(&x, &p, model, pop, &etas, &hs, &kappas, o);
    let hits = GRADIENT_REUSE.with(|c| c.replace((0, false)).0);
    match out {
        CovarianceStepResult::Success(out) => (out, hits),
        CovarianceStepResult::Unusable(m) => panic!("unusable: {m}"),
        CovarianceStepResult::FailedNonPd { reason, .. } => panic!("non-PD: {reason}"),
    }
}

/// Both routes on one fit: identical warnings, the matrix and the decrement to the precision
/// of the two gradients (both are the same exact derivative, summed in a different order).
/// Returns the decrement and the reuse count of the reusing run.
fn agree(model: &CompiledModel, pop: &Population, o: &FitOptions) -> (Option<f64>, usize) {
    let (fresh, fresh_hits) = run(model, pop, o, false);
    let (reused, hits) = run(model, pop, o, true);
    assert_eq!(fresh_hits, 0, "the forced-fresh run must not reuse");
    assert_eq!(reused.warnings, fresh.warnings);
    assert_eq!(reused.non_stationary_optimum, fresh.non_stationary_optimum);
    assert_eq!(reused.matrix, fresh.matrix, "the matrix is R's, not the gradient's");
    match (reused.newton_decrement, fresh.newton_decrement) {
        (Some(a), Some(b)) => {
            assert!((a - b).abs() <= 1e-6 * (1.0 + b.abs()), "decrement reused {a} vs fresh {b}")
        }
        (a, b) => assert_eq!(a, b),
    }
    (reused.newton_decrement, hits)
}

#[test]
fn focei_and_foce_take_the_pass_gradient_and_agree() {
    let (model, pop) = load("warfarin", "warfarin", at_minimum);
    for interaction in [true, false] {
        let (dec, hits) = agree(&model, &pop, &opts(interaction));
        assert_eq!(hits, 1, "interaction = {interaction}: the pass gradient was not used");
        assert!(dec.is_some(), "interaction = {interaction}: no stationarity reading");
    }
}

#[test]
fn a_displaced_estimate_reads_the_same_decrement() {
    let (model, pop) = load("warfarin", "warfarin", |s| {
        let at = at_minimum(s);
        let displaced = at.replacen("theta TVCL(0.1327,", "theta TVCL(0.14,", 1);
        assert_ne!(displaced, at, "the TVCL estimate was not displaced");
        displaced
    });
    let (dec, hits) = agree(&model, &pop, &opts(true));
    assert_eq!(hits, 1);
    assert!(dec.expect("a reading") > 0.0);
}

#[test]
fn priors_and_held_parameters_are_added_exactly() {
    let (model, pop) = load("warfarin_prior", "warfarin", at_minimum);
    let (dec, hits) = agree(&model, &pop, &opts(true));
    assert_eq!(hits, 1, "the prior's gradient is added to the pass sum");
    assert!(dec.is_some());
    let (model, pop) = load("warfarin_fix", "warfarin", at_minimum);
    let (_, hits) = agree(&model, &pop, &opts(true));
    assert_eq!(hits, 1, "a held coordinate's component is zeroed, as on the fresh route");
}

#[test]
fn an_ode_model_agrees() {
    let (model, pop) = load("warfarin_ode", "warfarin", at_minimum);
    let (_, hits) = agree(&model, &pop, &opts(true));
    assert_eq!(hits, 1);
}

#[test]
fn quadrature_objectives_agree() {
    let (model, pop) = load("warfarin", "warfarin", at_minimum);
    // There is no `EstimationMethod::Agq` (`method = agq` was removed, #251): AGQ is
    // `laplace` with `n_agq > 1` (exact-Hessian anchor) or `focei` with `n_agq > 1`
    // (Gauss-Newton anchor), so both anchors are run.
    use crate::types::EstimationMethod::{FoceI, Laplace};
    for (method, n_agq, label) in [
        (Laplace, 1, "Laplace"),
        (Laplace, 3, "AGQ, exact-Hessian anchor"),
        (FoceI, 3, "AGQ, Gauss-Newton anchor"),
    ] {
        let o = FitOptions { n_agq, method, ..opts(true) };
        assert_eq!(o.agq_nodes(), Some(n_agq), "{label}: not a quadrature objective");
        let (_, hits) = agree(&model, &pop, &o);
        assert_eq!(hits, 1, "{label}");
    }
}

/// Where the pass's sum is not the exact gradient the fresh route serves, the fresh route runs.
#[test]
fn the_fresh_gradient_is_taken_where_the_pass_sum_is_not_exact() {
    let (model, mut pop) = load("warfarin", "warfarin", at_minimum);
    // `reconverge_gradient_interval` forces the reconverged-FD gradient.
    let o = FitOptions { reconverge_gradient_interval: 1, ..opts(true) };
    let (_, hits) = agree(&model, &pop, &o);
    assert_eq!(hits, 0, "the numeric-gradient escape hatch is honoured");
    // One subject declining its analytic term leaves a partial sum.
    // The decline list is process-global: an id no other test's population carries.
    pop.subjects[0].id = "gradient-reuse-3638-declined".to_string();
    super::forced_cov_decline::decline(&pop.subjects[0].id);
    let (_, hits) = agree(&model, &pop, &opts(true));
    assert_eq!(hits, 0, "a salvaged subject leaves no complete sum");
}
