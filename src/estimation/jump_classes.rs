//! FOCEI, Laplace and AGQ over the intervals between a likelihood's jumps
//! ([`ferx_model::stats::jump_classes`]): each interval is a class with its own mode and its own
//! ordinary subject term, and the subject's objective is `−2 log Σ exp(−F_k)`.
//!
//! The outer loop sees a `[mixture]` of one class (`MixtureParams` with `K = 1`, which no model
//! file declares); the functions of [`super::mixture`] come here for it.
use crate::estimation::agq::SubjectScoreContext;
use crate::estimation::inner_optimizer::{EbeResult, InnerLoopStats};
use crate::estimation::mixture::{
    class_term, quadrature, MixtureClassModes, MixtureEval, Quadrature, ScheduleCache,
};
use crate::estimation::outer_optimizer::{joint_warm_start, subject_reconverged_fd_gradient};
use crate::estimation::parameterization::{
    compute_bounds, fd_step, fd_step_floors, pack_params, packed_fixed_mask, unpack_params,
};
use crate::estimation::sens_outer_gradient::subject_objective_gradient_at;
use crate::parser::model_parser::MixtureClassGuard;
use crate::sens::ode_provider::adjoint::PackedPoint;
use crate::stats::stacked_layout::kappa_group_count;
use crate::types::{
    CompiledModel, EstimationMethod, FitOptions, MixtureParams, ModelParameters, Population,
    Subject,
};
#[allow(unused_imports)]
use ferx_model::internal::*;
use ferx_model::math::PortableMath;
use ferx_model::stats::jump_classes::{Class, Coordinates, JumpClasses};
use nalgebra::{DMatrix, DVector};
use std::borrow::Cow;
use std::sync::Arc;

/// Whether `params` ask for the sum over intervals.
pub(crate) fn active(params: &ModelParameters) -> bool {
    params.mixture.as_ref().is_some_and(|m| m.omega.len() == 1)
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
    if !population.subjects.iter().any(|s| jumps.switches.concern(model, s)) {
        return Ok(None);
    }
    let Some(classes) = jumps.classes(model, &population.subjects) else { return Ok(None) };
    let classes = classes?;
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

/// What every subject's sum at one point reads.
struct Stage<'a> {
    model: &'a CompiledModel,
    population: &'a Population,
    params: &'a ModelParameters,
    options: &'a FitOptions,
    jumps: Arc<JumpClasses>,
    /// `params` as the twin's.
    lowered: ModelParameters,
}

/// One subject's sum: its classes with their objectives `F − ln P` and modes, the weight of each
/// in the gradient, and which has the lowest objective. `c` is `None` for the ordinary term.
struct Solved {
    c: Option<Coordinates>,
    classes: Vec<(Class, f64, EbeResult)>,
    nll: f64,
    weights: Vec<f64>,
    best: usize,
}

impl<'a> Stage<'a> {
    fn new(
        model: &'a CompiledModel, population: &'a Population, params: &'a ModelParameters,
        options: &'a FitOptions,
    ) -> Self {
        let jumps = model.jumps.as_ref().and_then(|j| j.classes(model, &population.subjects));
        let jumps = jumps.and_then(Result::ok).expect("a stage over intervals has its twin");
        let lowered = jumps.lower(params);
        Stage { model, population, params, options, jumps, lowered }
    }

    /// The coordinates of a subject whose likelihood jumps.
    fn coordinates(&self, i: usize) -> Option<Coordinates> {
        let c = self.jumps.coordinates(self.model, &self.population.subjects[i], self.params);
        c.ok().filter(|c| c.stretches().iter().any(|&n| n > 1))
    }

    /// Each class keeps the plans of its own order of events.
    fn plans(c: &Coordinates, at: &[usize]) -> MixtureClassGuard {
        let place = at.iter().zip(c.stretches()).fold(0, |p, (&k, n)| p * n + k);
        MixtureClassGuard::enter(place + 1)
    }

    /// Subject `i`'s sum. `warm` holds an earlier one's modes ([`mode_of`]).
    ///
    /// With one compared quantity, or none of an occasion, every class is summed. Else the sum
    /// is taken one quantity at a time from a reference class `r`,
    /// `F = F_r − Σ_o ln Σ_k exp(−(F_{r, o→k} − F_r))`: exact where the quantities'
    /// contributions add. `r` is the lowest class of a coordinate search from cold, and stays
    /// that of `warm`, so that a run minimises one function.
    fn solve(
        &self, i: usize, warm: Option<&[Vec<DVector<f64>>]>, quad: Option<&Quadrature<'_>>,
    ) -> Solved {
        let own = &self.population.subjects[i];
        let warm: Vec<&[f64]> = warm.map_or_else(Vec::new, |w| {
            w.iter().filter_map(|c| Some(c.get(i)?.as_slice())).collect()
        });
        let Some(c) = self.coordinates(i) else {
            let n = self.jumps.twin.n_eta;
            let start = warm.first().copied().filter(|w| !w.is_empty() && w.len() <= n);
            let quad = quad.map(|q| (q, i));
            let (nll, e) = class_term(self.model, own, self.params, start, self.options, quad);
            let classes = vec![(Class { at: Vec::new(), ln_p: 0.0 }, nll, e)];
            return Solved { c: None, classes, nll, weights: vec![1.0], best: 0 };
        };
        let subject = self.jumps.subject(own);
        let n = self.jumps.twin.n_eta;
        let known: Vec<(Vec<usize>, &[f64])> = (warm.iter())
            .filter(|w| w.len() > n)
            .map(|w| (w[n..].iter().map(|&k| k as usize).collect(), &w[..n]))
            .collect();
        // The twin's subject is not the one the schedules were built for under a κ.
        let none = [None];
        let quad = quad.map(|&(nodes, anchor, policy, schedules)| match subject {
            Cow::Borrowed(_) => ((nodes, anchor, policy, schedules), i),
            Cow::Owned(_) => ((nodes, anchor, policy, &none[..]), 0),
        });
        let solve = |at: Vec<usize>| {
            let _plans = Self::plans(&c, &at);
            let start = known.iter().find(|k| k.0 == at).map(|k| k.1);
            let class = self.jumps.class(&c, at);
            let p = self.jumps.in_class(&self.lowered, &c, &class);
            let quad = quad.as_ref().map(|(q, i)| (q, *i));
            let (nll, e) = class_term(&self.jumps.twin, &subject, &p, start, self.options, quad);
            let nll = nll - class.ln_p;
            (class, nll, e)
        };
        let sizes = c.stretches();
        let mut classes: Vec<(Class, f64, EbeResult)> = Vec::new();
        if c.by_axis {
            let mut r = known.first().map_or_else(|| c.middle(), |k| k.0.clone());
            // A condition's places can leave the range they are looked for in.
            r.iter_mut().zip(&sizes).for_each(|(k, n)| *k = (*k).min(n - 1));
            loop {
                let mut lowest = r.clone();
                for o in (0..sizes.len()).filter(|&o| sizes[o] > 1) {
                    for k in 0..sizes[o] {
                        let mut at = lowest.clone();
                        at[o] = k;
                        if classes.iter().all(|c| c.0.at != at) {
                            classes.push(solve(at));
                        }
                    }
                    let along = |c: &&(Class, f64, EbeResult)| {
                        (0..sizes.len()).all(|j| j == o || c.0.at[j] == lowest[j])
                    };
                    let best = classes.iter().filter(along).min_by(|a, b| a.1.total_cmp(&b.1));
                    if known.is_empty() {
                        lowest.clone_from(&best.expect("just solved").0.at);
                    }
                }
                if lowest == r {
                    break;
                }
                r = lowest;
            }
            let steps = |at: &[usize]| at.iter().zip(&r).filter(|(a, b)| a != b).count();
            classes.retain(|c| steps(&c.0.at) <= 1);
            classes.sort_by_key(|c| (steps(&c.0.at), c.0.at.clone()));
        } else {
            let mut at = vec![Vec::new()];
            for &n in &sizes {
                let longer = |a: Vec<usize>| (0..n).map(move |k| [&a[..], &[k]].concat());
                at = at.into_iter().flat_map(longer).collect();
            }
            classes.extend(at.into_iter().map(solve));
        }
        let f: Vec<f64> = classes.iter().map(|c| c.1).collect();
        // Which sum a class belongs to: that of the quantity it changes, or the one there is.
        let sum_of = |k: usize| {
            let changed = |o: &usize| classes[k].0.at[*o] != classes[0].0.at[*o];
            if c.by_axis {
                (0..sizes.len()).find(changed)
            } else {
                Some(0)
            }
        };
        let sums: Vec<Option<usize>> = (0..f.len()).map(|k| sum_of(k).filter(|_| k > 0)).collect();
        let (nll, weights) = combine(&f, &sums);
        let best = (0..f.len()).min_by(|&a, &b| f[a].total_cmp(&f[b])).expect("a class");
        Solved { c: Some(c), classes, nll, weights, best }
    }
}

/// `F_0 − Σ_o ln Σ_k exp(−(F_k − F_0))`, each sum over the classes that `sums` gives to `o` and
/// the first class, and `∂F/∂F_k`. With one sum it is `−ln Σ exp(−F_k)`.
fn combine(f: &[f64], sums: &[Option<usize>]) -> (f64, Vec<f64>) {
    let mut out = (f[0], vec![0.0; f.len()]);
    let mut all: Vec<usize> = sums.iter().flatten().copied().collect();
    all.sort_unstable();
    all.dedup();
    for o in all {
        let of: Vec<usize> = (0..f.len()).filter(|&k| k == 0 || sums[k] == Some(o)).collect();
        let low = of.iter().map(|&k| f[k]).fold(f64::INFINITY, f64::min);
        let total: f64 = of.iter().map(|&k| (low - f[k]).pexp()).sum();
        out.0 += low - total.pln() - f[0];
        of[1..].iter().for_each(|&k| out.1[k] = (low - f[k]).pexp() / total);
    }
    out.1[0] = 1.0 - out.1[1..].iter().sum::<f64>();
    out
}

/// A class's mode as a warm start hands it on: the effects, and then its stretches.
fn mode_of(class: &Class, e: &EbeResult) -> DVector<f64> {
    let x = joint_warm_start(&e.eta, &e.kappas);
    let at = class.at.iter().map(|&k| k as f64);
    DVector::from_iterator(x.len() + class.at.len(), x.iter().copied().chain(at))
}

/// [`super::mixture::mixture_ofv`] over the intervals.
pub(crate) fn ofv(
    model: &CompiledModel, population: &Population, params: &ModelParameters, options: &FitOptions,
    warm: Option<&[Vec<DVector<f64>>]>, hoisted: Option<&ScheduleCache>,
) -> (MixtureEval, MixtureClassModes) {
    let stage = Stage::new(model, population, params, options);
    let built = (options.agq_nodes().is_some() && hoisted.is_none())
        .then(|| crate::estimation::inner_optimizer::build_schedule_cache(model, population));
    let quad = quadrature(model, options, hoisted.or(built.as_deref()));
    let n = population.subjects.len();
    let solved = crate::par::map(n, |i| stage.solve(i, warm, quad.as_ref()));
    let k = solved.iter().map(|s| s.classes.len()).max().unwrap_or(1);
    let mut out = MixtureEval {
        ofv: 0.0,
        mixest_etas: Vec::with_capacity(n),
        mixest_h_mats: Vec::with_capacity(n),
        mixest_kappas: Vec::with_capacity(n),
        pmix: Vec::with_capacity(n),
        mixest: Vec::with_capacity(n),
        etas_by_class: vec![vec![DVector::zeros(0); n]; k],
        ebe_stats: InnerLoopStats::default(),
        n_fd_h_redone: 0,
        class_nll: Vec::with_capacity(n),
    };
    for (i, s) in solved.into_iter().enumerate() {
        out.ofv += 2.0 * s.nll;
        let any = |f: fn(&EbeResult) -> bool| {
            usize::from(s.classes.iter().zip(&s.weights).any(|(c, w)| w.abs() > 1e-6 && f(&c.2)))
        };
        out.ebe_stats.n_unconverged += any(|e| !e.converged);
        out.ebe_stats.n_fallback += any(|e| e.used_fallback);
        out.ebe_stats.n_nm_polished += any(|e| e.nm_polished);
        out.ebe_stats.n_start_rejected += any(|e| e.hard_reject);
        out.n_fd_h_redone += any(|e| e.fd_h_redone);
        let (class, _, e) = &s.classes[s.best];
        let (eta, h, kappas) = match &s.c {
            None => (e.eta.clone(), e.h_matrix.clone(), e.kappas.clone()),
            Some(c) => {
                let (b, jac) = stage.jumps.lift(c, class, &e.eta);
                let h = jac.try_inverse().filter(|_| e.h_matrix.ncols() == b.len());
                let h = h.map_or_else(|| e.h_matrix.clone(), |j| &e.h_matrix * j);
                let groups = kappa_group_count(model, &population.subjects[i]);
                let kappa = |g: usize| b.rows(model.n_eta + g * model.n_kappa, model.n_kappa);
                let kappas = (0..groups).map(|g| kappa(g).into_owned()).collect();
                let between = h.columns(0, model.n_eta.min(h.ncols())).into_owned();
                (b.rows(0, model.n_eta).into_owned(), between, kappas)
            }
        };
        out.mixest_etas.push(eta);
        out.mixest_h_mats.push(h);
        out.mixest_kappas.push(kappas);
        for (k, (class, _, e)) in s.classes.iter().enumerate() {
            out.etas_by_class[k][i] = mode_of(class, e);
        }
        out.class_nll.push(vec![s.nll]);
        out.pmix.push(s.weights);
        out.mixest.push(s.best);
    }
    // The modes carry their κ̂ themselves.
    (out, MixtureClassModes { kappas: Vec::new(), scan_moved: Vec::new() })
}

/// The gradients of [`subject_gradients`] at `x`, every mode solved there from `warm`.
fn gradients_at(
    model: &CompiledModel, population: &Population, template: &ModelParameters, x: &[f64],
    options: &FitOptions, warm: Option<&[Vec<DVector<f64>>]>,
) -> (MixtureEval, Vec<Vec<f64>>) {
    let params = unpack_params(x, template);
    let eval = ofv(model, population, &params, options, warm, None).0;
    let rows = subject_gradients(model, population, &params, options, &eval, |_| ());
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

/// What the class of the lowest objective says of a subject whose likelihood jumps, over the
/// results taken at its mode: the objective is the sum's, and CWRES are linearised in the
/// coordinates of that class, whose prior is normal.
pub(crate) fn rescore(
    model: &CompiledModel, population: &Population, params: &ModelParameters, options: &FitOptions,
    subjects: &mut [crate::types::SubjectResult],
) {
    let stage = Stage::new(model, population, params, options);
    let built = options
        .agq_nodes()
        .map(|_| crate::estimation::inner_optimizer::build_schedule_cache(model, population));
    let quad = quadrature(model, options, built.as_deref());
    // The population but for its subjects.
    let alone = Population {
        subjects: Vec::new(),
        covariate_names: population.covariate_names.clone(),
        dv_column: population.dv_column.clone(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let solved = crate::par::map(subjects.len(), |i| {
        let s = stage.solve(i, None, quad.as_ref());
        let c = s.c.as_ref()?;
        let (class, _, e) = &s.classes[s.best];
        let own = stage.jumps.subject(&population.subjects[i]).into_owned();
        let one = Population { subjects: vec![own], ..alone.clone() };
        let p = stage.jumps.in_class(&stage.lowered, c, class);
        let _plans = Stage::plans(c, &class.at);
        let twin = crate::api::compute_subject_results(
            &stage.jumps.twin,
            &one,
            &p,
            std::slice::from_ref(&e.eta),
            std::slice::from_ref(&e.h_matrix),
            &[],
            true,
            None,
            None,
            false,
        );
        Some((2.0 * s.nll, twin.0.into_iter().next().map_or_else(Vec::new, |s| s.cwres)))
    });
    for (own, solved) in subjects.iter_mut().zip(solved) {
        if let Some((nll, cwres)) = solved {
            (own.ofv_contribution, own.cwres) = (nll, cwres);
        }
    }
}

/// Each subject's `∂(−log L_i)/∂x = Σ w_k ∂(F_k − ln P_k)/∂x` over the packed layout of `params`
/// ([`super::mixture::mixture_subject_gradients`]), at the modes of `eval`. A term the adjoint
/// declines is differenced on the twin, its interval's ends included.
pub(crate) fn subject_gradients(
    model: &CompiledModel, population: &Population, params: &ModelParameters, options: &FitOptions,
    eval: &MixtureEval, declines: impl Fn(usize) + Sync,
) -> Vec<Vec<f64>> {
    let stage = Stage::new(model, population, params, options);
    let objective = crate::estimation::covariance::cov_objective(options);
    let term = |model: &CompiledModel, i: usize, subject: &Subject, p: &ModelParameters, mode| {
        let mode: &[f64] = mode;
        let x = pack_params(p);
        let exact = PackedPoint::new(p, &x)
            .and_then(|pt| subject_objective_gradient_at(model, subject, &pt, mode, objective));
        exact.unwrap_or_else(|| {
            declines(i);
            let bounds = compute_bounds(p);
            if options.agq_nodes().is_some() {
                let context = SubjectScoreContext::new(model, p, &x, options, &bounds, true);
                return context
                    .reconverged_score(subject, mode)
                    .unwrap_or_else(|| vec![0.0; x.len()]);
            }
            let mode = &DVector::from_column_slice(mode);
            subject_reconverged_fd_gradient(&x, p, model, subject, mode, &bounds, options)
        })
    };
    let n = stage.jumps.twin.n_eta;
    let width = pack_params(params).len();
    crate::par::map(population.subjects.len(), |i| {
        let own = &population.subjects[i];
        let Some(c) = stage.coordinates(i) else {
            return term(model, i, own, params, eval.etas_by_class[0][i].as_slice());
        };
        let subject = stage.jumps.subject(own);
        let mut out = vec![0.0; width];
        // A class whose weight the sum does not hold adds nothing to it.
        for (k, w) in eval.pmix[i].iter().enumerate().filter(|(_, w)| w.abs() > f64::EPSILON) {
            let (mode, at) = eval.etas_by_class[k][i].as_slice().split_at(n);
            let at: Vec<usize> = at.iter().map(|&k| k as usize).collect();
            let _plans = Stage::plans(&c, &at);
            let class = stage.jumps.class(&c, at);
            let p = stage.jumps.in_class(&stage.lowered, &c, &class);
            let g = term(&stage.jumps.twin, i, &subject, &p, mode);
            let g = stage.jumps.pull_back(model, own, params, &c, &class, &p, &g);
            out.iter_mut().zip(g).for_each(|(o, g)| *o += w * g);
        }
        out
    })
}

#[cfg(test)]
#[path = "jump_classes_tests.rs"]
mod tests;
