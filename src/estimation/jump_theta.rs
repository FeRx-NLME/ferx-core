//! A θ that moves a jump of the likelihood and has no random effect on it: a lag time or a
//! cut-off that is one value for the population.
//!
//! The likelihood is then a step function of the θ: smooth inside an interval between its
//! places, with a step at each. That is threshold regression (Lerman 1980, *Appl. Statist.*
//! 29:77; Hansen 2000, *Econometrica* 68:575): the fit runs with the θ held inside one
//! interval, every other interval is tried with the other parameters as they are, and those
//! that come near are fitted too. The θ gets a set of intervals and no standard error.
use crate::estimation::jump_classes;
use crate::estimation::mixture::mixture_ofv;
use crate::estimation::outer_optimizer::OuterResult;
use crate::types::{CompiledModel, FitOptions, ModelParameters, Population};
use nalgebra::DVector;

/// The 95 % point of a threshold's likelihood ratio, `−2 ln(1 − √.95)` (Hansen 2000): its law is
/// not the χ² of a regular parameter.
const HANSEN: f64 = 7.352_276_694_155_741;

/// The θ and the intervals between its places, inside its own bounds.
pub(crate) struct Line {
    theta: usize,
    intervals: Vec<(f64, f64)>,
}

impl Line {
    /// `None` unless exactly one free θ moves a jump without a random effect.
    pub(crate) fn of(
        model: &CompiledModel, population: &Population, params: &ModelParameters,
    ) -> Option<Self> {
        let switches = &model.jumps.as_ref()?.switches;
        let steps = |s| switches.steps_in_theta(model, s, params);
        let mut moved: Vec<usize> = population.subjects.iter().flat_map(steps).collect();
        moved.sort_unstable();
        moved.dedup();
        let &[theta] = &moved[..] else { return None };
        let of = |s| switches.theta_places(model, s, params, theta);
        let mut places: Vec<(f64, f64)> = population.subjects.iter().flat_map(of).collect();
        places.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut intervals = vec![(params.theta_lower[theta], params.theta_upper[theta])];
        for (a, b) in places {
            // Inside by more than what packing the θ and back can round.
            let gap = 1e-10 * a.abs().max(b.abs()).max(f64::MIN_POSITIVE);
            let last = intervals.last_mut().expect("the whole line");
            if a - gap > last.0 {
                let upper = std::mem::replace(&mut last.1, a - gap);
                intervals.push((b + gap, upper));
            } else {
                last.0 = last.0.max(b + gap);
            }
        }
        let most = ferx_model::stats::jump_classes::MAX_PLACES;
        (1 < intervals.len() && intervals.len() <= most).then_some(Line { theta, intervals })
    }

    pub(crate) fn theta(&self) -> usize {
        self.theta
    }

    /// `from` with the θ inside interval `k`, at the value nearest to `x`.
    fn inside(&self, k: usize, from: &ModelParameters, x: f64) -> ModelParameters {
        let (a, b) = self.intervals[k];
        let mut p = from.clone();
        p.theta_lower[self.theta] = a;
        p.theta_upper[self.theta] = b;
        p.theta[self.theta] = x.clamp(a, b);
        p
    }

    /// The fit by `run` over all intervals, and what to say of the θ. Each interval is fitted at
    /// most once; one is fitted when its value at an end, with everything else as in the best
    /// fit so far, comes within [`HANSEN`] of that fit.
    pub(crate) fn fit(
        &self, model: &CompiledModel, population: &Population, params: &ModelParameters,
        options: &FitOptions, run: impl Fn(&ModelParameters, &FitOptions) -> OuterResult,
    ) -> (OuterResult, String) {
        let t = self.theta;
        let quiet = FitOptions { run_covariance_step: false, sir: false, ..options.clone() };
        let one = |p: &ModelParameters| jump_classes::parameters(p).unwrap_or_else(|| p.clone());
        let value = |p: &ModelParameters, warm: Option<&[Vec<DVector<f64>>]>| {
            mixture_ofv(model, population, &one(p), &quiet, warm)
        };
        // The interval that holds the start, or the nearest one.
        let away = |&(a, b): &(f64, f64)| (a - params.theta[t]).max(params.theta[t] - b).max(0.0);
        let start = (0..self.intervals.len())
            .min_by(|&i, &j| away(&self.intervals[i]).total_cmp(&away(&self.intervals[j])));
        let mut best = start.expect("an interval");
        let mut fits: Vec<Option<OuterResult>> = self.intervals.iter().map(|_| None).collect();
        fits[best] = Some(run(&self.inside(best, params, params.theta[t]), &quiet));
        let ofv = |f: &Option<OuterResult>| f.as_ref().map_or(f64::INFINITY, |f| f.ofv);
        let mut scanned: Option<(usize, Vec<(f64, f64)>)> = None;
        loop {
            let at = fits[best].as_ref().expect("the best interval is fitted").params.clone();
            if scanned.as_ref().is_none_or(|s| s.0 != best) {
                let modes = value(&at, None).etas_by_class;
                let ends = |k: usize| {
                    let (a, b) = self.intervals[k];
                    let of = |x: f64| (value(&self.inside(k, &at, x), Some(&modes)).ofv, x);
                    let (low, high) = (of(a), of(b));
                    if low.0 <= high.0 {
                        low
                    } else {
                        high
                    }
                };
                scanned = Some((best, (0..self.intervals.len()).map(ends).collect()));
            }
            let scan = &scanned.as_ref().expect("just scanned").1;
            let near = |k: &usize| fits[*k].is_none() && scan[*k].0 <= ofv(&fits[best]) + HANSEN;
            let next =
                (0..scan.len()).filter(near).min_by(|&i, &j| scan[i].0.total_cmp(&scan[j].0));
            let Some(next) = next else { break };
            fits[next] = Some(run(&self.inside(next, &at, scan[next].1), &quiet));
            if ofv(&fits[next]) < ofv(&fits[best]) {
                best = next;
            }
        }
        let lowest = ofv(&fits[best]);
        let counted: Vec<usize> =
            (0..fits.len()).filter(|&k| ofv(&fits[k]) <= lowest + HANSEN).collect();
        let iterations = fits.iter().flatten().map(|f| f.n_iterations).sum();
        let found = fits[best].take().expect("the best interval is fitted");
        let said = self.said(&params.theta_names[t], found.params.theta[t], best, &counted);
        // The covariance step and what the fit reports, at the estimates with the θ held.
        let mut at = found.params.clone();
        at.theta_lower[t] = params.theta_lower[t];
        at.theta_upper[t] = params.theta_upper[t];
        at.theta_fixed[t] = true;
        let mut out = run(&at, &FitOptions { outer_maxiter: 0, ..options.clone() });
        out.params.theta_fixed[t] = false;
        out.converged = found.converged && out.ofv.is_finite();
        out.n_iterations = iterations;
        out.optimizer_stop = found.optimizer_stop;
        out.final_gradient = found.final_gradient;
        out.final_gradient_source = found.final_gradient_source;
        (out, said)
    }

    /// The report: where the θ is, and the intervals that the data do not rule out.
    fn said(&self, name: &str, x: f64, best: usize, counted: &[usize]) -> String {
        let show = |(a, b): (f64, f64)| format!("[{a:.6}, {b:.6}]");
        // Neighbours are one interval.
        let mut set: Vec<(usize, usize)> = Vec::new();
        for &k in counted {
            match set.last_mut() {
                Some(last) if last.1 + 1 == k => last.1 = k,
                _ => set.push((k, k)),
            }
        }
        let set: Vec<String> = set
            .into_iter()
            .map(|(i, j)| show((self.intervals[i].0, self.intervals[j].1)))
            .collect();
        let (a, b) = self.intervals[best];
        let at_end = (x - a).min(b - x) <= 1e-6 * (b - a);
        let side = if at_end { ", at its end: the objective is the limit from inside" } else { "" };
        format!(
            "W_JUMP_IN_THETA: the likelihood is a step function of {name}, which moves a lag time \
             or a condition and has no random effect. It was fitted inside each of the {} \
             intervals between its jumps that came near the best: {name} = {x:.6} in {}{side}. The data \
             do not rule out (95 %, Hansen's threshold ratio of 7.35) {}. {name} has no standard \
             error, and those of the other parameters hold it at its estimate.",
            self.intervals.len(),
            show(self.intervals[best]),
            set.join(" and ")
        )
    }
}

#[cfg(test)]
#[path = "jump_theta_tests.rs"]
mod tests;
