//! FOCEI, Laplace and AGQ over the intervals between a likelihood's jumps
//! ([`ferx_model::stats::jump_classes`]): each interval is a class with its own mode and its own
//! ordinary subject term, and the subject's objective is `−2 log Σ exp(−F_k)`.
//!
//! The functions of [`super::mixture`] take a subject's sum in place of its ordinary term, in
//! each class of a `[mixture]` or in the one class of `MixtureParams` with `K = 1`, which no
//! model file declares and which sends the outer loop there ([`of_stage`]).
use crate::estimation::agq::SubjectScoreContext;
use crate::estimation::inner_optimizer::EbeResult;
use crate::estimation::mixture::{class_params, class_term, quadrature, DeclinedTerm, Quadrature};
use crate::estimation::outer_optimizer::{joint_warm_start, subject_reconverged_fd_gradient};
use crate::estimation::parameterization::{
    compute_bounds, fd_step, fd_step_floors, pack_params, packed_fixed_mask, unpack_params,
};
use crate::estimation::sens_outer_gradient::subject_objective_gradient_at;
use crate::parser::model_parser::rhs_regcode::kernel_jit::{register, Prints};
use crate::parser::model_parser::{JumpClassGuard, MixtureClassGuard};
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
use std::sync::Arc;

/// Whether `params` carry the one class of [`parameters`].
pub(crate) fn active(params: &ModelParameters) -> bool {
    params.mixture.as_ref().is_some_and(|m| m.omega.len() == 1)
}

/// What [`of_stage`] decides.
#[derive(Default)]
pub(crate) struct Split {
    /// The parameters the stage runs at where they are not its own.
    pub(crate) params: Option<ModelParameters>,
    /// Whether some subject's likelihood is summed over intervals.
    pub(crate) splits: bool,
    pub(crate) warnings: Vec<String>,
}

/// The classes a stage of these options sums over for `population`, or why it has none.
fn classes(
    model: &CompiledModel, population: &Population, options: &FitOptions,
) -> Option<Result<Arc<JumpClasses>, String>> {
    matches!(options.method, EstimationMethod::FoceI | EstimationMethod::Laplace).then_some(())?;
    if let Some(why) = model.unread_jumps() {
        return Some(Err(why.to_string()));
    }
    model.jumps.as_ref()?.classes(model, &population.subjects)
}

/// The twin of a stage that sums over intervals, and its subjects.
pub(crate) struct Twin<'a> {
    model: &'a CompiledModel,
    population: &'a Population,
    options: &'a FitOptions,
    jumps: Arc<JumpClasses>,
    /// The population as the twin reads it, where that is not as the model does.
    subjects: Option<Vec<Subject>>,
}

impl<'a> Twin<'a> {
    /// `None` where nothing is split.
    pub(crate) fn of(
        model: &'a CompiledModel, population: &'a Population, options: &'a FitOptions,
    ) -> Option<Self> {
        let jumps = classes(model, population, options)?.ok()?;
        let subjects = population.subjects.iter().map(|s| jumps.subject(s)).collect();
        Some(Twin { model, population, options, jumps, subjects })
    }

    /// The fit's plans know the twin's subjects while this is held.
    pub(crate) fn register(&self) -> Option<Prints<'_>> {
        self.subjects.as_ref().map(|s| register(&self.jumps.twin, s))
    }
}

/// Whether a stage of these options sums over intervals.
pub(crate) fn splits(model: &CompiledModel, population: &Population, options: &FitOptions) -> bool {
    classes(model, population, options).is_some_and(|c| c.is_ok())
}

/// Whether, and at which parameters, a stage sums over the intervals between the jumps of its
/// subjects' likelihoods, with what it leaves in them.
pub(crate) fn of_stage(
    model: &CompiledModel, population: &Population, params: &ModelParameters, options: &FitOptions,
) -> Split {
    let mut out = Split::default();
    if matches!(options.method, EstimationMethod::FoceI | EstimationMethod::Laplace) {
        out.warnings.extend(step_warning(model, population, params));
    }
    let twin = match classes(model, population, options) {
        None => return out,
        Some(Ok(twin)) => twin,
        Some(Err(why)) => {
            out.warnings.push(left_warning(&why));
            return out;
        }
    };
    out.warnings.extend(unsettled(&twin, model, population, params));
    out.params = parameters(params);
    out.splits = true;
    out
}

/// The warning where the intervals at `params` are not all there are: every subject's switches
/// are compared with their classes at draws of the prior, 4,096 in all and at least 64 each.
fn unsettled(
    twin: &JumpClasses, model: &CompiledModel, population: &Population, params: &ModelParameters,
) -> Option<String> {
    let n = population.subjects.len();
    let draws = 64.max(4096 / n.max(1));
    let of = |i: usize| {
        let subject = &population.subjects[i];
        match twin.coordinates(model, subject, params) {
            Err(why) => Some(why),
            Ok(c) => {
                (!twin.settled(model, subject, params, &c, i * draws..(i + 1) * draws)).then(|| {
                    "a condition changes where a search along the random effects did not \
                          find it"
                        .to_string()
                })
            }
        }
    };
    let why = crate::par::map(n, of).into_iter().flatten().next();
    why.map(|why| left_warning(&why))
}

/// `params` with the one class that stands for no `[mixture]`, `None` where they have their own.
pub(crate) fn parameters(params: &ModelParameters) -> Option<ModelParameters> {
    params.mixture.is_none().then_some(())?;
    let mixture = MixtureParams {
        omega: vec![params.omega.clone()],
        sigma: vec![params.sigma.clone()],
        omega_override_addr: Vec::new(),
        omega_override_fixed: Vec::new(),
        sigma_override_addr: Vec::new(),
        sigma_override_fixed: Vec::new(),
    };
    Some(ModelParameters { mixture: Some(mixture), ..params.clone() })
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

/// What every subject's sum at one point of one mixture class reads.
pub(crate) struct Stage<'a> {
    twin: &'a Twin<'a>,
    params: &'a ModelParameters,
    /// `params` as the twin's.
    lowered: ModelParameters,
}

/// One class of a subject: its objective `f = F − ln P`, its mode `x`, and the search that found
/// them, `None` for one held from an earlier point ([`NOTHING`]).
struct Own {
    class: Class,
    f: f64,
    x: DVector<f64>,
    e: Option<EbeResult>,
}

/// One subject's sum: its classes, the weight of each in the gradient, and which has the lowest
/// objective. `c` is `None` for the ordinary term.
struct Solved {
    c: Option<Coordinates>,
    classes: Vec<Own>,
    nll: f64,
    weights: Vec<f64>,
    best: usize,
}

impl<'a> Stage<'a> {
    /// The stage at the parameters `params` of one class.
    pub(crate) fn new(twin: &'a Twin<'a>, params: &'a ModelParameters) -> Self {
        Stage { twin, params, lowered: twin.jumps.lower(params) }
    }

    /// Subject `i` as the twin reads it.
    fn subject(&self, i: usize) -> &'a Subject {
        let own = self.twin.subjects.as_ref();
        &own.unwrap_or(&self.twin.population.subjects)[i]
    }

    /// The coordinates of a subject whose likelihood jumps.
    fn coordinates(&self, i: usize) -> Option<Coordinates> {
        let twin = self.twin;
        let subject = &twin.population.subjects[i];
        let c = twin.jumps.coordinates(twin.model, subject, self.params);
        c.ok().filter(|c| c.stretches().iter().any(|&n| n > 1))
    }

    /// Each class keeps the plans of its own order of events.
    fn plans(c: &Coordinates, at: &[usize]) -> JumpClassGuard {
        let place = at.iter().zip(c.stretches()).fold(0, |p, (&k, n)| p * n + k);
        JumpClassGuard::enter(place + 1)
    }

    /// Subject `i`'s sum. `warm` is an earlier one's modes ([`Solved::modes`]).
    ///
    /// With one compared quantity, or none of an occasion, every class is summed. Else the sum
    /// is taken one quantity at a time from a reference class `r`,
    /// `F = F_r − Σ_o ln Σ_k exp(−(F_{r, o→k} − F_r))`: exact where the quantities'
    /// contributions add. `r` is the lowest class of a coordinate search from cold, and stays
    /// that of `warm`, so that a run minimises one function.
    ///
    /// The first class is searched from cold, with its several starts; one without a mode of
    /// its own starts at that of the lowest class so far, which has the same data to fit.
    fn solve(&self, i: usize, warm: Option<&[f64]>, quad: Option<&Quadrature<'_>>) -> Solved {
        let Twin { model, population, options, jumps, subjects } = self.twin;
        let own = &population.subjects[i];
        let Some(c) = self.coordinates(i) else {
            // The modes of classes are longer: each carries its objective and its stretches.
            let start = warm.filter(|w| w.len() <= self.width(i));
            let quad = quad.map(|q| (q, i));
            let (nll, e) = class_term(model, own, self.params, start, options, quad);
            let class = Class { at: Vec::new(), ln_p: 0.0 };
            let x = joint_warm_start(&e.eta, &e.kappas);
            let classes = vec![Own { class, f: nll, x, e: Some(e) }];
            return Solved { c: None, classes, nll, weights: vec![1.0], best: 0 };
        };
        let subject = self.subject(i);
        let known = warm.map_or_else(Vec::new, |w| self.classes_of(i, &c, w));
        let sizes = c.stretches();
        let lowest = known.iter().map(|k| k.f).fold(f64::INFINITY, f64::min);
        // The twin's subject is not the one the schedules were built for under a κ.
        let none = [None];
        let quad = quad.map(|&(nodes, anchor, policy, schedules)| match subjects {
            None => ((nodes, anchor, policy, schedules), i),
            Some(_) => ((nodes, anchor, policy, &none[..]), 0),
        });
        let search = |at: Vec<usize>, hold: bool, near: Option<DVector<f64>>| {
            let _plans = Self::plans(&c, &at);
            let held = known.iter().find(|k| k.at == at);
            if let Some(held) = held.filter(|h| hold && h.f - lowest > NOTHING) {
                let x = DVector::from_column_slice(held.x);
                return Own { class: jumps.class(&c, at), f: held.f, x, e: None };
            }
            let start = held.map(|k| k.x).or(near.as_ref().map(|x| x.as_slice()));
            let class = jumps.class(&c, at);
            let p = jumps.in_class(&self.lowered, &c, &class);
            let quad = quad.as_ref().map(|(q, i)| (q, *i));
            let (nll, e) = class_term(&jumps.twin, subject, &p, start, options, quad);
            let x = joint_warm_start(&e.eta, &e.kappas);
            Own { f: nll - class.ln_p, class, x, e: Some(e) }
        };
        let mut r = known.first().map_or_else(|| c.middle(), |k| k.at.clone());
        // A condition's places can leave the range they are looked for in.
        r.iter_mut().zip(&sizes).for_each(|(k, n)| *k = (*k).min(n - 1));
        let mut classes = vec![search(r.clone(), true, None)];
        let solve = |classes: &mut Vec<Own>, at: Vec<usize>| {
            if classes.iter().all(|c| c.class.at != at) {
                let lowest = classes.iter().min_by(|a, b| a.f.total_cmp(&b.f));
                classes.push(search(at, true, lowest.map(|c| c.x.clone())));
            }
        };
        if c.by_axis {
            loop {
                let mut lowest = r.clone();
                for o in (0..sizes.len()).filter(|&o| sizes[o] > 1) {
                    for k in 0..sizes[o] {
                        let mut at = lowest.clone();
                        at[o] = k;
                        solve(&mut classes, at);
                    }
                    let along =
                        |c: &&Own| (0..sizes.len()).all(|j| j == o || c.class.at[j] == lowest[j]);
                    let best = classes.iter().filter(along).min_by(|a, b| a.f.total_cmp(&b.f));
                    if known.is_empty() {
                        lowest.clone_from(&best.expect("just solved").class.at);
                    }
                }
                if lowest == r {
                    break;
                }
                r = lowest;
            }
            let steps = |at: &[usize]| at.iter().zip(&r).filter(|(a, b)| a != b).count();
            classes.retain(|c| steps(&c.class.at) <= 1);
            classes.sort_by_key(|c| (steps(&c.class.at), c.class.at.clone()));
        } else {
            let mut at = vec![Vec::new()];
            for &n in &sizes {
                let longer = |a: Vec<usize>| (0..n).map(move |k| [&a[..], &[k]].concat());
                at = at.into_iter().flat_map(longer).collect();
            }
            at.into_iter().for_each(|at| solve(&mut classes, at));
        }
        let lowest_of =
            |c: &[Own]| (0..c.len()).min_by(|&a, &b| c[a].f.total_cmp(&c[b].f)).expect("a class");
        let mut best = lowest_of(&classes);
        // One held from a point too far away is not what the subject reports.
        while classes[best].e.is_none() {
            classes[best] = search(classes[best].class.at.clone(), false, None);
            best = lowest_of(&classes);
        }
        let f: Vec<f64> = classes.iter().map(|c| c.f).collect();
        let (nll, weights) = combine(&f, &sums(&c, classes.iter().map(|c| &c.class.at[..])));
        Solved { c: Some(c), classes, nll, weights, best }
    }

    /// How many effects the mode of one of subject `i`'s terms has: the twin's, with the κ it
    /// keeps.
    fn width(&self, i: usize) -> usize {
        let twin = &self.twin.jumps.twin;
        twin.n_eta + twin.n_kappa * kappa_group_count(twin, self.subject(i))
    }

    /// The classes in `modes` ([`Solved::modes`]); none for an ordinary term's mode.
    fn classes_of<'m>(&self, i: usize, c: &Coordinates, modes: &'m [f64]) -> Vec<Held<'m>> {
        let n = self.width(i);
        let class = |m: &'m [f64]| Held {
            f: m[0],
            x: &m[1..=n],
            at: m[n + 1..].iter().map(|&k| k as usize).collect(),
        };
        if modes.len() <= n {
            return Vec::new();
        }
        modes.chunks_exact(1 + n + c.stretches().len()).map(class).collect()
    }

    /// Subject `i`'s objective, what it reports as a mode search does (the lowest class's mode
    /// on the model's own effects), and its modes ([`Solved::modes`]).
    pub(crate) fn term(
        &self, i: usize, warm: Option<&[f64]>, quad: Option<&Quadrature<'_>>,
    ) -> (f64, EbeResult, DVector<f64>) {
        let mut s = self.solve(i, warm, quad);
        let modes = s.modes();
        let x = s.classes[s.best].x.clone();
        let counts = |k: usize| s.weights[k].abs() > 1e-6;
        let any = |f: fn(&EbeResult) -> bool| {
            (0..s.classes.len()).any(|k| counts(k) && s.classes[k].e.as_ref().is_some_and(f))
        };
        let (converged, used_fallback) = (!any(|e| !e.converged), any(|e| e.used_fallback));
        let (nm_polished, hard_reject) = (any(|e| e.nm_polished), any(|e| e.hard_reject));
        let fd_h_redone = any(|e| e.fd_h_redone);
        let Own { class, e, .. } = s.classes.swap_remove(s.best);
        let mut e = e.expect("the lowest class was searched");
        if let Some(c) = &s.c {
            let model = self.twin.model;
            let (b, jac) = self.twin.jumps.lift(c, &class, &x);
            let (n, n_kappa) = (model.n_eta, model.n_kappa);
            let own = e.h_matrix.ncols().min(b.len());
            let h = jac.view((0, 0), (own, own)).into_owned().try_inverse();
            e.h_matrix = h.map_or_else(|| e.h_matrix.clone(), |j| &e.h_matrix * j);
            e.h_matrix = e.h_matrix.columns(0, n.min(e.h_matrix.ncols())).into_owned();
            let groups = kappa_group_count(model, self.subject(i));
            let kappa = |g: usize| b.rows(n + g * n_kappa, n_kappa);
            e.kappas = (0..groups).map(|g| kappa(g).into_owned()).collect();
            e.eta = b.rows(0, n).into_owned();
        }
        let e = EbeResult { converged, used_fallback, nm_polished, hard_reject, fd_h_redone, ..e };
        (s.nll, e, modes)
    }

    /// Subject `i`'s `∂F/∂x = Σ w_k ∂(F_k − ln P_k)/∂x` over the packed layout of the stage's
    /// parameters, at its `modes`; and whether every term was exact. One the adjoint declines is
    /// differenced on the twin, its interval's ends included.
    pub(crate) fn gradient(&self, i: usize, modes: &DVector<f64>) -> (Vec<f64>, bool) {
        let Twin { model, population, options, jumps, .. } = self.twin;
        let objective = crate::estimation::covariance::cov_objective(options);
        let term = |model: &CompiledModel, subject: &Subject, p: &ModelParameters, mode: &[f64]| {
            let x = pack_params(p);
            let exact = PackedPoint::new(p, &x)
                .and_then(|pt| subject_objective_gradient_at(model, subject, &pt, mode, objective));
            if let Some(g) = exact {
                return (g, true);
            }
            let bounds = compute_bounds(p);
            let g = if options.agq_nodes().is_some() {
                SubjectScoreContext::new(model, p, &x, options, &bounds, true)
                    .reconverged_score(subject, mode)
                    .unwrap_or_else(|| vec![0.0; x.len()])
            } else {
                let mode = &DVector::from_column_slice(mode);
                subject_reconverged_fd_gradient(&x, p, model, subject, mode, &bounds, options)
            };
            (g, false)
        };
        let own = &population.subjects[i];
        let Some(c) = self.coordinates(i) else {
            return term(model, own, self.params, modes.as_slice());
        };
        let classes = self.classes_of(i, &c, modes.as_slice());
        let f: Vec<f64> = classes.iter().map(|h| h.f).collect();
        let (_, weights) = combine(&f, &sums(&c, classes.iter().map(|h| &h.at[..])));
        let mut out = vec![0.0; pack_params(self.params).len()];
        let mut all_exact = true;
        // A class whose weight the sum does not hold adds nothing to it.
        for (h, w) in classes.into_iter().zip(weights).filter(|(_, w)| w.abs() > f64::EPSILON) {
            let _plans = Self::plans(&c, &h.at);
            let class = jumps.class(&c, h.at);
            let p = jumps.in_class(&self.lowered, &c, &class);
            let (g, exact) = term(&jumps.twin, self.subject(i), &p, h.x);
            all_exact &= exact;
            let g = jumps.pull_back(model, own, self.params, &c, &class, &p, &g);
            out.iter_mut().zip(g).for_each(|(o, g)| *o += w * g);
        }
        (out, all_exact)
    }
}

/// How far above a subject's lowest class one adds nothing to the sum an `f64` holds
/// (`e^{−40}` = 4e-18). A class that was so far off keeps its objective until the modes are next
/// solved from cold: most intervals of a lag hold no dose that the data allow.
const NOTHING: f64 = 40.0;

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

/// Which sum of [`combine`] each class belongs to: that of the quantity it changes from the
/// first class, or the one there is.
fn sums<'c>(c: &Coordinates, at: impl Iterator<Item = &'c [usize]>) -> Vec<Option<usize>> {
    let at: Vec<&[usize]> = at.collect();
    let changed = |a: &&[usize]| a.iter().zip(at[0]).position(|(a, b)| a != b);
    at.iter().map(|a| changed(a).map(|o| if c.by_axis { o } else { 0 })).collect()
}

/// One class as [`Solved::modes`] holds it.
struct Held<'m> {
    f: f64,
    at: Vec<usize>,
    x: &'m [f64],
}

impl Solved {
    /// The modes as a warm start and the gradient take them: the ordinary term's `[η̂, κ̂…]`, or
    /// for each class its objective, its mode and its stretches.
    fn modes(&self) -> DVector<f64> {
        if self.c.is_none() {
            let e = self.classes[0].e.as_ref().expect("the ordinary term was searched");
            return joint_warm_start(&e.eta, &e.kappas);
        }
        let class = |c: &Own| {
            let at = c.class.at.iter().map(|&k| k as f64);
            std::iter::once(c.f).chain(c.x.iter().copied()).chain(at).collect::<Vec<f64>>()
        };
        DVector::from_vec(self.classes.iter().flat_map(class).collect())
    }
}

/// Each subject's `∂(−log L_i)/∂x` at `x`, every mode solved there from `warm`; and the modes.
fn gradients_at(
    model: &CompiledModel, population: &Population, template: &ModelParameters, x: &[f64],
    options: &FitOptions, warm: Option<&[Vec<DVector<f64>>]>,
) -> (Vec<Vec<DVector<f64>>>, Vec<Vec<f64>>) {
    use crate::estimation::mixture::{mixture_ofv_cached, mixture_subject_gradients};
    let params = unpack_params(x, template);
    let (eval, modes) = mixture_ofv_cached(model, population, &params, options, warm, None);
    let salvage = |_: DeclinedTerm<'_>| None;
    let modes = Some(&modes);
    let rows = mixture_subject_gradients(
        model,
        population,
        &params,
        options,
        &eval,
        modes,
        Some(&salvage),
        |f| f(),
    );
    let zero = || vec![vec![0.0; x.len()]; population.subjects.len()];
    (eval.etas_by_class, rows.unwrap_or_else(zero))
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
    let modes = gradients_at(model, population, template, x, &options, None).0;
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
/// coordinates of that class, whose prior is normal. The warning is [`unsettled`]'s.
pub(crate) fn rescore(
    model: &CompiledModel, population: &Population, params: &ModelParameters, options: &FitOptions,
    mixest: Option<&[usize]>, subjects: &mut [crate::types::SubjectResult],
) -> Option<String> {
    let class_of = |i: usize| mixest.map_or(0, |m| m[i]);
    let parameters: Vec<ModelParameters> = match &params.mixture {
        Some(m) => (0..m.omega.len()).map(|k| class_params(params, k)).collect(),
        None => vec![params.clone()],
    };
    let twin = Twin::of(model, population, options)?;
    let _prints = twin.register();
    let stages: Vec<_> = parameters.iter().map(|p| Stage::new(&twin, p)).collect();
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
        let _class = MixtureClassGuard::enter(class_of(i) + 1);
        let stage = &stages[class_of(i)];
        let s = stage.solve(i, None, quad.as_ref());
        let c = s.c.as_ref()?;
        let Own { class, e, .. } = &s.classes[s.best];
        let e = e.as_ref()?;
        let one = Population { subjects: vec![stage.subject(i).clone()], ..alone.clone() };
        let p = twin.jumps.in_class(&stage.lowered, c, class);
        let _plans = Stage::plans(c, &class.at);
        let twin = crate::api::compute_subject_results(
            &twin.jumps.twin,
            &one,
            &p,
            std::slice::from_ref(&e.eta),
            std::slice::from_ref(&e.h_matrix),
            std::slice::from_ref(&e.kappas),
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
    // At the estimates the places are others than at the start.
    unsettled(&twin.jumps, model, population, params)
}

#[cfg(test)]
#[path = "jump_classes_tests.rs"]
mod tests;
