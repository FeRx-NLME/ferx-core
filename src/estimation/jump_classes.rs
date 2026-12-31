//! FOCEI, Laplace and AGQ over the intervals between a likelihood's jumps
//! ([`ferx_model::stats::jump_classes`]): each interval is a class with its own mode and its own
//! ordinary subject term, and the subject's objective is `−2 log Σ exp(−F_k)`.
//!
//! The outer loop sees a `[mixture]` of one class (`MixtureParams` with `K = 1`, which no model
//! file declares); the functions of [`super::mixture`] come here for it.
use crate::estimation::agq::SubjectScoreContext;
use crate::estimation::inner_optimizer::{EbeResult, InnerLoopStats};
use crate::estimation::mixture::{
    class_term, combine_subject, quadrature, MixtureClassModes, MixtureEval, ScheduleCache,
};
use crate::estimation::outer_optimizer::{joint_warm_start, subject_reconverged_fd_gradient};
use crate::estimation::parameterization::{
    compute_bounds, fd_step, fd_step_floors, pack_params, packed_fixed_mask, unpack_params,
};
use crate::estimation::sens_outer_gradient::subject_objective_gradient_at;
use crate::parser::model_parser::MixtureClassGuard;
use crate::sens::ode_provider::adjoint::PackedPoint;
use crate::types::{
    CompiledModel, EstimationMethod, FitOptions, MixtureParams, ModelParameters, Population,
    Subject,
};
#[allow(unused_imports)]
use ferx_model::internal::*;
use ferx_model::stats::jump_classes::{Class, Coordinates, JumpClasses};
use nalgebra::{DMatrix, DVector};

/// Whether `params` ask for the sum over intervals.
pub(crate) fn active(params: &ModelParameters) -> bool {
    params.mixture.as_ref().is_some_and(|m| m.omega.len() == 1)
}

fn classes(model: &CompiledModel) -> Option<&JumpClasses> {
    model.jumps.as_ref()?.classes.as_ref()?.as_ref().ok()
}

/// The parameters a stage of `method` runs at where a random effect moves a jump of some
/// subject's likelihood; `None` for a stage that keeps its own, with the reason where a jump is
/// left in it.
pub(crate) fn of_stage(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
    method: EstimationMethod,
) -> Result<Option<ModelParameters>, String> {
    let serves = matches!(method, EstimationMethod::FoceI | EstimationMethod::Laplace);
    let Some(jumps) = model.jumps.as_ref().filter(|_| serves) else { return Ok(None) };
    let Some(classes) = &jumps.classes else { return Ok(None) };
    if !population.subjects.iter().any(|s| jumps.switches.concern(model, s)) {
        return Ok(None);
    }
    let classes = classes.as_ref().map_err(String::clone)?;
    for s in &population.subjects {
        classes.coordinates(model, s, params)?;
    }
    Ok(Some(parameters(params)))
}

/// `params` asking for the sum over intervals ([`active`]).
pub(crate) fn parameters(params: &ModelParameters) -> ModelParameters {
    let mixture = MixtureParams {
        omega: vec![params.omega.clone()],
        sigma: vec![params.sigma.clone()],
        omega_override_addr: Vec::new(),
        omega_override_fixed: Vec::new(),
        sigma_override_addr: Vec::new(),
        sigma_override_fixed: Vec::new(),
    };
    ModelParameters { mixture: Some(mixture), ..params.clone() }
}

/// The warning for a population θ that moves a jump which no random effect moves.
pub(crate) fn step_warning(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
) -> Option<String> {
    let switches = &model.jumps.as_ref()?.switches;
    let steps = |s: &Subject| switches.steps_in_theta(model, s, params);
    let mut moved: Vec<usize> = population.subjects.iter().flat_map(steps).collect();
    moved.sort_unstable();
    moved.dedup();
    let names: Vec<&str> = moved.iter().map(|&k| &params.theta_names[k][..]).collect();
    (!names.is_empty()).then(|| {
        format!(
            "W_JUMP_IN_THETA: the likelihood is a step function of {} where a lag time or a \
             condition that reads it carries no random effect: it jumps where the arrival of a \
             dose passes a record, or the condition changes, and is flat or smooth between. A \
             gradient does not see the jumps and a standard error does not count them. Compare \
             fits from several starts, or put a random effect on it.",
            names.join(", ")
        )
    })
}

/// The warning of a FOCEI or Laplace stage that leaves a jump in the likelihood.
pub(crate) fn left_warning(why: &str) -> String {
    format!(
        "W_JUMP_NOT_SPLIT: the likelihood jumps in a random effect (a lag time on a dose, or a \
         condition or a step function), and FOCEI and Laplace cannot sum over the intervals \
         between its jumps here: {why}. They take one normal approximation across the jumps, \
         whose objective is not smooth and can be far off: compare with `method = saem` or \
         `method = imp`."
    )
}

/// The classes of a subject whose likelihood jumps; `None` for one with its ordinary term.
fn split(
    jumps: &JumpClasses, model: &CompiledModel, subject: &Subject, params: &ModelParameters,
) -> Option<(Coordinates, Vec<Class>)> {
    let c = jumps.coordinates(model, subject, params).ok()?;
    let classes = jumps.classes(&c);
    (classes.len() > 1).then_some((c, classes))
}

/// [`super::mixture::mixture_ofv`] over the intervals.
pub(crate) fn ofv(
    model: &CompiledModel, population: &Population, params: &ModelParameters, options: &FitOptions,
    warm: Option<&[Vec<DVector<f64>>]>, hoisted: Option<&ScheduleCache>,
) -> (MixtureEval, MixtureClassModes) {
    let jumps = classes(model).expect("a stage over intervals has its twin");
    let lowered = jumps.lower(params);
    let built = (options.agq_nodes().is_some() && hoisted.is_none())
        .then(|| crate::estimation::inner_optimizer::build_schedule_cache(model, population));
    let schedules = hoisted.or(built.as_deref());
    let quad = quadrature(model, options, schedules);
    let n = population.subjects.len();
    let solved: Vec<(Option<Coordinates>, Vec<(Class, f64, EbeResult)>)> =
        crate::par::map(n, |i| {
            let subject = &population.subjects[i];
            let quad = quad.as_ref().map(|q| (q, i));
            let at = split(jumps, model, subject, params);
            let warm = |k: usize| {
                let e = warm?.get(k)?.get(i)?;
                (!e.is_empty()).then(|| e.as_slice())
            };
            let Some((c, at)) = at else {
                let (nll, ebe) = class_term(model, subject, params, warm(0), options, quad);
                return (None, vec![(Class::whole(), nll, ebe)]);
            };
            let term = |(k, at): (usize, Class)| {
                // Each interval keeps the plans of its own order of events.
                let _plans = MixtureClassGuard::enter(k + 1);
                let p = jumps.in_class(&lowered, &c, &at);
                let (nll, ebe) = class_term(&jumps.twin, subject, &p, warm(k), options, quad);
                (at, nll, ebe)
            };
            let terms = at.into_iter().enumerate().map(term).collect();
            (Some(c), terms)
        });
    let k = solved.iter().map(|s| s.1.len()).max().unwrap_or(1);
    let empty = || DVector::zeros(0);
    let mut out = MixtureEval {
        ofv: 0.0,
        mixest_etas: Vec::with_capacity(n),
        mixest_h_mats: Vec::with_capacity(n),
        mixest_kappas: Vec::with_capacity(n),
        pmix: Vec::with_capacity(n),
        mixest: Vec::with_capacity(n),
        etas_by_class: vec![vec![empty(); n]; k],
        ebe_stats: InnerLoopStats::default(),
        n_fd_h_redone: 0,
        class_nll: Vec::with_capacity(n),
    };
    let mut modes = MixtureClassModes {
        kappas: vec![vec![Vec::new(); n]; k],
        scan_moved: vec![vec![false; n]; k],
    };
    for (i, (c, own)) in solved.into_iter().enumerate() {
        let logp: Vec<f64> = own.iter().map(|c| c.0.ln_p).collect();
        let nll: Vec<f64> = own.iter().map(|c| c.1).collect();
        let (contribution, pmix, best) = combine_subject(&logp, &nll);
        out.ofv += contribution;
        let any = |f: fn(&EbeResult) -> bool| {
            usize::from(own.iter().zip(&pmix).any(|(c, &p)| p > 1e-6 && f(&c.2)))
        };
        out.ebe_stats.n_unconverged += any(|e| !e.converged);
        out.ebe_stats.n_fallback += any(|e| e.used_fallback);
        out.ebe_stats.n_nm_polished += any(|e| e.nm_polished);
        out.ebe_stats.n_start_rejected += any(|e| e.hard_reject);
        out.n_fd_h_redone += any(|e| e.fd_h_redone);
        let (at, _, e) = &own[best];
        let (eta, h) = match &c {
            None => (e.eta.clone(), e.h_matrix.clone()),
            Some(c) => {
                let (eta, jac) = jumps.lift_eta(c, at, &e.eta);
                let h = jac.try_inverse().filter(|_| e.h_matrix.ncols() == eta.len());
                (eta, h.map_or_else(|| e.h_matrix.clone(), |j| &e.h_matrix * j))
            }
        };
        out.mixest_etas.push(eta);
        out.mixest_h_mats.push(h);
        out.mixest_kappas.push(e.kappas.clone());
        for (k, c) in own.into_iter().enumerate() {
            out.etas_by_class[k][i] = c.2.eta;
            modes.kappas[k][i] = c.2.kappas;
            modes.scan_moved[k][i] = c.2.iov_scan_moved;
        }
        out.pmix.push(pmix);
        out.mixest.push(best);
        out.class_nll.push(nll);
    }
    (out, modes)
}

/// The gradients of [`subject_gradients`] at `x`, every mode solved there from `warm`.
fn gradients_at(
    model: &CompiledModel, population: &Population, template: &ModelParameters, x: &[f64],
    options: &FitOptions, warm: Option<&[Vec<DVector<f64>>]>,
) -> (MixtureEval, Vec<Vec<f64>>) {
    let params = unpack_params(x, template);
    let (eval, modes) = ofv(model, population, &params, options, warm, None);
    let rows = subject_gradients(model, population, &params, options, &eval, Some(&modes), |_| ());
    (eval, rows)
}

/// The covariance step's score of each subject, `∂(−log L_i)/∂x`.
pub(crate) fn score_rows(
    model: &CompiledModel, population: &Population, template: &ModelParameters, x: &[f64],
    options: &FitOptions,
) -> Vec<Vec<f64>> {
    let options = crate::estimation::mixture::cov_score_options(model, options);
    gradients_at(model, population, template, x, &options, None).1
}

/// The covariance step's `∂²OFV/∂x²`: central differences of the exact gradient, the modes
/// solved again at every step.
pub(crate) fn hessian(
    model: &CompiledModel, population: &Population, template: &ModelParameters, x: &[f64],
    options: &FitOptions,
) -> DMatrix<f64> {
    let options = crate::estimation::mixture::cov_score_options(model, options);
    let modes = gradients_at(model, population, template, x, &options, None).0.etas_by_class;
    let floor = fd_step_floors(template, model);
    let held = packed_fixed_mask(template);
    let mut h = DMatrix::zeros(x.len(), x.len());
    for k in (0..x.len()).filter(|&k| !held[k]) {
        let step = fd_step(1e-4, x[k], floor[k]);
        let side = |s: f64| {
            let mut x = x.to_vec();
            x[k] += s * step;
            gradients_at(model, population, template, &x, &options, Some(&modes)).1
        };
        for (up, down) in side(1.0).iter().zip(&side(-1.0)) {
            // The OFV is twice the subjects' sum.
            (0..x.len()).for_each(|j| h[(j, k)] += (up[j] - down[j]) / step);
        }
    }
    let t = h.transpose();
    (h + t) * 0.5
}

/// What the class of largest weight says of a subject whose likelihood jumps, over the results
/// taken at its mode: the objective is the sum's, and CWRES are linearised in the coordinates of
/// that class, whose prior is normal.
pub(crate) fn rescore(
    model: &CompiledModel, population: &Population, params: &ModelParameters, options: &FitOptions,
    subjects: &mut [crate::types::SubjectResult],
) {
    let jumps = classes(model).expect("a stage over intervals has its twin");
    let eval = ofv(model, population, params, options, None, None).0;
    let lowered = jumps.lower(params);
    // The population but for its subjects.
    let alone = Population {
        subjects: Vec::new(),
        covariate_names: population.covariate_names.clone(),
        dv_column: population.dv_column.clone(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    for (i, own) in subjects.iter_mut().enumerate() {
        let subject = &population.subjects[i];
        let Some((c, classes)) = split(jumps, model, subject, params) else { continue };
        let logp: Vec<f64> = classes.iter().map(|c| c.ln_p).collect();
        own.ofv_contribution = combine_subject(&logp, &eval.class_nll[i]).0;
        let (best, at) = (eval.mixest[i], &classes[eval.mixest[i]]);
        let x = &eval.etas_by_class[best][i];
        let h = &eval.mixest_h_mats[i] * jumps.lift_eta(&c, at, x).1;
        let one = Population { subjects: vec![subject.clone()], ..alone.clone() };
        let p = jumps.in_class(&lowered, &c, at);
        let _plans = MixtureClassGuard::enter(best + 1);
        let kappas = vec![eval.mixest_kappas[i].clone()];
        let twin = crate::api::compute_subject_results(
            &jumps.twin,
            &one,
            &p,
            std::slice::from_ref(x),
            &[h],
            &kappas,
            true,
            None,
            None,
            false,
        );
        own.cwres = twin.0.into_iter().next().map_or_else(Vec::new, |s| s.cwres);
    }
}

/// Each subject's `∂(−log L_i)/∂x = Σ w_k ∂(F_k − ln P_k)/∂x` over the packed layout of `params`
/// ([`super::mixture::mixture_subject_gradients`]). A term the adjoint declines is differenced on
/// the twin, its interval's ends included.
pub(crate) fn subject_gradients(
    model: &CompiledModel, population: &Population, params: &ModelParameters, options: &FitOptions,
    eval: &MixtureEval, modes: Option<&MixtureClassModes>, declines: impl Fn(usize) + Sync,
) -> Vec<Vec<f64>> {
    let jumps = classes(model).expect("a stage over intervals has its twin");
    let lowered = jumps.lower(params);
    let objective = crate::estimation::covariance::cov_objective(options);
    let term = |model: &CompiledModel, i: usize, p: &ModelParameters, k: usize| {
        let subject = &population.subjects[i];
        let kappas = modes.and_then(|m| Some(&m.kappas.get(k)?.get(i)?[..]));
        let mode = &joint_warm_start(&eval.etas_by_class[k][i], kappas.unwrap_or(&[]));
        let x = pack_params(p);
        let exact = PackedPoint::new(p, &x).and_then(|pt| {
            subject_objective_gradient_at(model, subject, &pt, mode.as_slice(), objective)
        });
        exact.unwrap_or_else(|| {
            declines(i);
            let bounds = compute_bounds(p);
            if options.agq_nodes().is_some() {
                let context = SubjectScoreContext::new(model, p, &x, options, &bounds, true);
                return context
                    .reconverged_score(subject, mode.as_slice())
                    .unwrap_or_else(|| vec![0.0; x.len()]);
            }
            subject_reconverged_fd_gradient(&x, p, model, subject, mode, &bounds, options)
        })
    };
    crate::par::map(population.subjects.len(), |i| {
        let subject = &population.subjects[i];
        let Some((c, at)) = split(jumps, model, subject, params) else {
            return term(model, i, params, 0);
        };
        let mut out = vec![0.0; pack_params(params).len()];
        for (k, at) in at.iter().enumerate().filter(|(k, _)| eval.pmix[i][*k] > f64::EPSILON) {
            let _plans = MixtureClassGuard::enter(k + 1);
            let p = jumps.in_class(&lowered, &c, at);
            let g = term(&jumps.twin, i, &p, k);
            let g = jumps.pull_back(model, subject, params, &c, at, &p, &g);
            out.iter_mut().zip(g).for_each(|(o, g)| *o += eval.pmix[i][k] * g);
        }
        out
    })
}

#[cfg(test)]
#[path = "jump_classes_tests.rs"]
mod tests;
