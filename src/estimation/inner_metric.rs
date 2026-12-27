//! The inner search's structured quasi-Newton metric.
//!
//! The Hessian of the individual objective splits as `∇²_η l = M(η) + S(η)`. `M` is its
//! Gauss–Newton (expected) part, `Σ_j g_j·g_jᵀ/R_j + ½·∇R_j·∇R_jᵀ/R_j² + Ω⁻¹`: it needs only the
//! prediction gradients `g_j` the search's gradient pass has just formed, so it is exact at every
//! iterate for no evaluation. `S` is what `M` leaves out, the terms in `∂²f/∂η²` and those with no
//! row (an endpoint's). A plain BFGS search learns all of `M + S` from the steps; this one learns
//! only `S` (Dennis, Gay & Welsch 1981, NL2SOL): `B = M + S` with `S` carried from step to step
//! and `B` BFGS-updated on the last one, so the secant condition `B·s = y` holds and `B` is
//! positive definite whenever `sᵀy > 0`.

use super::inner_optimizer::RUNAWAY_EBE_MAHA_PER_ETA;
use crate::sens::focei_kernel::OmegaT;
use crate::sens::provider::ObsGrad;
use crate::stats::eta_density::EtaDensity;
use crate::stats::residual_error::RowVariances;
use crate::types::{CompiledModel, ModelParameters, Subject};
use ferx_model::internal::CompiledModelInternal;
use nalgebra::DMatrix;

/// `M(x)` into the lower triangle of a column-major `n×n` buffer, returning `Ω⁻¹` in full;
/// `None` where the gradient pass at `x` left no rows for it.
pub(super) type MetricFn<'a> = dyn Fn(&[f64], &mut [f64]) -> Option<&'a [f64]> + 'a;

/// The slack of a multi-start's comparisons: a candidate replaces the incumbent when it is lower
/// by more than this.
pub(super) const MODE_SLACK: f64 = 1e-9;

/// A mode an earlier descent found: where it is, and the objective there.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Mode {
    pub(super) at: Vec<f64>,
    pub(super) nll: f64,
}

/// The metric a search takes, and the modes of its objective already found.
#[derive(Clone, Copy)]
pub(super) struct Metric<'m, 'k> {
    pub(super) at: &'m MetricFn<'m>,
    /// A search on its way to one of these returns it ([`StructuredMetric::leads_to`]).
    pub(super) known: &'k [Mode],
}

impl<'m> Metric<'m, '_> {
    pub(super) fn of(at: &'m MetricFn<'m>) -> Self {
        Self { at, known: &[] }
    }

    /// The same metric for a descent after `known` were found.
    pub(super) fn after<'k>(self, known: &'k [Mode]) -> Metric<'m, 'k> {
        #[cfg(test)]
        let known = if FORGET.get() { &[] } else { known };
        Metric { at: self.at, known }
    }
}

/// `B = M + S` of one search, in buffers held for it.
pub(super) struct StructuredMetric {
    n: usize,
    m: Vec<f64>,
    /// `S`, full storage.
    s: Vec<f64>,
    b: Vec<f64>,
    chol: Vec<f64>,
    bs: Vec<f64>,
    /// The next direction's length in Newton steps ([`Self::direction`]).
    stretch: f64,
    /// `λ² = gᵀB⁻¹g`, the squared Newton decrement at the last direction's point.
    decrement: f64,
}

impl StructuredMetric {
    pub(super) fn new(n: usize) -> Self {
        let z = || vec![0.0; n * n];
        Self {
            n,
            m: z(),
            s: z(),
            b: z(),
            chol: z(),
            bs: vec![0.0; n],
            stretch: 1.0,
            decrement: f64::INFINITY,
        }
    }

    /// `d = −B⁻¹·g` at `x`, which the step `step` reached with the gradient change `y`; `pair`:
    /// whether that step updates the metric; `full`:
    /// whether it was the whole of the last direction. `false`, `d` unusable, where `M` is not available
    /// or not positive definite.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn direction(
        &mut self, metric: &MetricFn<'_>, x: &[f64], step: &[f64], y: &[f64], pair: bool,
        full: bool, g: &[f64], d: &mut [f64],
    ) -> bool {
        let n = self.n;
        let Some(prior_inv) = metric(x, &mut self.m) else { return false };
        for j in 0..n {
            for i in 0..j {
                self.m[j * n + i] = self.m[i * n + j];
            }
        }
        #[cfg(test)]
        RECORDED.with(|r| {
            if let Some(r) = r.borrow_mut().as_mut() {
                r.push((x.to_vec(), self.m.clone()));
            }
        });
        // Self-scaling: `S` shrinks by how far `B` misses the curvature the step measured, so what
        // it learned far away does not outlive the residuals that made it. The ratio is of the
        // whole curvature, not of `S`'s share of it (NL2SOL's sizing): along a step that `S` has
        // next to no part in, that share is a ratio of two roundings, and one such step near the
        // mode threw away an `S` that was right. This one tends to 1 there. A step that does not
        // update the metric has a `y` of noise, which must not size it either.
        if pair {
            let (want, have) = (dot(step, y), quad(&self.m, step) + quad(&self.s, step));
            let c = if have > 0.0 && want > 0.0 { (want / have).min(have / want) } else { 0.0 };
            self.s.iter_mut().for_each(|v| *v *= c);
        }
        if !self.factor(step, y, pair) {
            // `M + S` is indefinite: `M` alone, on the same step.
            self.s.fill(0.0);
            if !self.factor(step, y, pair) {
                return false;
            }
        }
        for (s, (b, m)) in self.s.iter_mut().zip(self.b.iter().zip(&self.m)) {
            *s = b - m;
        }
        // `L·Lᵀ·d = −g`.
        let l = &self.chol;
        for i in 0..n {
            let r = (0..i).fold(-g[i], |r, k| r - l[k * n + i] * d[k]);
            d[i] = r / l[i * n + i];
        }
        for i in (0..n).rev() {
            let r = (i + 1..n).fold(d[i], |r, k| r - l[i * n + k] * d[k]);
            d[i] = r / l[i * n + i];
        }
        self.decrement = -dot(g, d);
        // `B` is positive definite whatever the objective does. A full step that measured no
        // positive curvature went down ever faster: it was too short, and `B` overstates the
        // curvature there without bound (where a prediction nears zero, `M`'s variance term does:
        // a route-lag solve crawled to `max_iter` in steps of 5e-8). The steps double while
        // that lasts, as a trust region's radius does.
        self.stretch = if full && dot(step, y) <= 0.0 { 2.0 * self.stretch } else { 1.0 };
        d.iter_mut().for_each(|v| *v *= self.stretch);
        // The bound every curvature-free step has (`cap_curvature_free_step`), in the full prior.
        let (far, limit) = (quad(prior_inv, d), RUNAWAY_EBE_MAHA_PER_ETA * n as f64);
        if far > limit {
            let c = (limit / far).sqrt();
            d.iter_mut().for_each(|v| *v *= c);
        }
        far.is_finite()
    }

    /// Whether the search, at `x` with gradient `g`, is on its way to `mode`. With
    /// `r = ‖mode − x‖` in the metric there, Newton's step from `x` ends within `r²/(1 − r)` of a
    /// minimiser (for a self-concordant function; Nesterov & Nemirovskii 1994), so `r < ½` is where
    /// it is bound to come nearer, and it must: `‖mode − x − d‖ < r`, which is
    /// `2·gᵀ(x − mode) > λ²`. A mode beyond a barrier fails that: the gradient points away from it.
    /// A search only goes down, so from below the mode's objective `f` cannot end there: the mode
    /// was a stop short of the bottom, or another one is near.
    pub(super) fn leads_to(&mut self, x: &[f64], f: f64, g: &[f64], mode: &Mode) -> bool {
        if f + MODE_SLACK < mode.nll {
            return false;
        }
        self.bs.iter_mut().zip(mode.at.iter().zip(x)).for_each(|(b, (m, x))| *b = m - x);
        quad(&self.b, &self.bs) < 0.25 && -2.0 * dot(g, &self.bs) > self.decrement
    }

    /// `B = M + S`, BFGS-updated on `(step, y)`, and its Cholesky factor.
    fn factor(&mut self, step: &[f64], y: &[f64], pair: bool) -> bool {
        let n = self.n;
        for (b, (m, s)) in self.b.iter_mut().zip(self.m.iter().zip(&self.s)) {
            *b = m + s;
        }
        if pair {
            self.bs.fill(0.0);
            for j in 0..n {
                for i in 0..n {
                    self.bs[i] += self.b[j * n + i] * step[j];
                }
            }
            let (c, sy) = (dot(step, &self.bs), dot(step, y));
            if !(c > 0.0 && sy > 0.0) {
                return false;
            }
            for j in 0..n {
                let (u, w) = (self.bs[j] / c, y[j] / sy);
                for i in 0..n {
                    self.b[j * n + i] += y[i] * w - self.bs[i] * u;
                }
            }
        }
        for j in 0..n {
            for i in j..n {
                let r = (0..j).fold(self.b[j * n + i], |r, k| {
                    r - self.chol[k * n + i] * self.chol[k * n + j]
                });
                if i == j {
                    if !(r > 0.0 && r.is_finite()) {
                        return false;
                    }
                    self.chol[j * n + j] = r.sqrt();
                } else {
                    self.chol[j * n + i] = r / self.chol[j * n + j];
                }
            }
        }
        true
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `vᵀ·A·v` of a full column-major `A`.
fn quad(a: &[f64], v: &[f64]) -> f64 {
    a.chunks_exact(v.len()).zip(v).map(|(c, &x)| x * dot(c, v)).sum()
}

/// What `M` reads of one subject's solve besides the iterate and its rows.
pub(super) struct GaussNewton<'a> {
    pub(super) model: &'a CompiledModel,
    pub(super) subject: &'a Subject,
    pub(super) params: &'a ModelParameters,
    pub(super) mult: Option<&'a [Vec<f64>]>,
    pub(super) err_keys: &'a [usize],
    /// Non-interaction FOCE's `f(η = 0)`: the variance held there.
    pub(super) frozen: Option<&'a [f64]>,
    /// `Ω⁻¹` over the search's coordinates (`[η, κ…]` under IOV), column-major.
    pub(super) prior_inv: &'a [f64],
    /// The non-normal densities over the same coordinates.
    pub(super) densities: &'a [EtaDensity],
}

impl GaussNewton<'_> {
    /// `M(eta)` into the lower triangle of `h`, from the gradient pass's rows there (an SDE
    /// filter's variance rows after the predictions'). `false` where a row is not usable.
    /// `dense_m`: the pass's data part under a cross-row residual covariance.
    pub(super) fn metric(
        &self, eta: &[f64], rows: &[ObsGrad], dense_m: &[f64], h: &mut [f64],
    ) -> bool {
        let (n, n_obs) = (eta.len(), self.subject.observations.len());
        if h.len() != n * n || self.prior_inv.len() != n * n || rows.len() < n_obs {
            return false;
        }
        if rows.iter().any(|r| r.df_deta.len() != n) {
            return false;
        }
        if !dense_m.is_empty() {
            h.copy_from_slice(self.prior_inv);
            h.iter_mut().zip(dense_m).for_each(|(h, m)| *h += m);
            return dense_m.len() == h.len() && self.densities(eta, h);
        }
        let sigma = &self.params.sigma.values;
        let (preds, p_rows) = rows.split_at(n_obs);
        let m3 = matches!(self.model.bloq_in_force(), crate::types::BloqMethod::M3);
        let ruv = self.model.residual_error_eta.filter(|_| self.frozen.is_none());
        let scale = if ruv.is_some() { self.model.residual_var_scale(eta) } else { 1.0 };
        let frem = crate::stats::likelihood::build_frem_r_override(
            self.model.frem_config.as_ref(),
            &self.subject.fremtype,
            sigma,
        );
        h.copy_from_slice(self.prior_inv);
        let mut dv = crate::scratch::take::<f64>();
        dv.resize(n, 0.0);
        let mut ok = true;
        let plain = self.mult.is_none();
        let mut variances = RowVariances::new(&self.model.error_spec, sigma, plain);
        let mut sum = RankOnes::default();
        for (j, o) in preds.iter().enumerate() {
            let g = &o.df_deta;
            let fixed = frem.as_ref().and_then(|f| f[j]);
            let (mut v, d, d2) = match fixed {
                Some(v) => (v, 0.0, 0.0),
                None => {
                    let f = self.frozen.map_or(o.f, |f| f[j]);
                    let (v, d, d2) = match variances.at(self.err_keys[j]) {
                        Some(r) => r.rd2(f),
                        None => crate::stats::residual_error::residual_rd2(
                            &self.model.error_spec,
                            self.err_keys[j],
                            f,
                            sigma,
                            self.mult.and_then(|m| m.get(j)).map(Vec::as_slice),
                        ),
                    };
                    let live = if self.frozen.is_some() { 0.0 } else { scale };
                    (v * scale, d * live, d2 * live)
                }
            };
            let by_ruv = ruv.filter(|_| fixed.is_none()).map(|r| (r, 2.0 * v));
            let p = p_rows.get(j);
            v += p.map_or(0.0, |p| p.f);
            let cens = if m3 { self.subject.cens.get(j).copied().unwrap_or(0) } else { 0 };
            let (a, b) = if cens != 0 {
                let y = self.subject.observations[j];
                let (_, a, ..) = crate::stats::special::m3_censored_outer(y, o.f, v, d, d2, cens);
                // A censored row's curvature in `f`: not an expected one, so it may be negative.
                (a.max(0.0), 0.0)
            } else {
                (1.0 / v, 0.5 / (v * v))
            };
            if !(v > 0.0 && a.is_finite() && b.is_finite()) {
                ok = false;
                break;
            }
            // `∇R ∝ g` unless the variance has an η of its own.
            let p = p.filter(|_| self.frozen.is_none());
            if by_ruv.is_none() && p.is_none() {
                sum.add(h, a + b * d * d, g);
                continue;
            }
            for k in 0..n {
                dv[k] = d * g[k] + p.map_or(0.0, |p| p.df_deta[k]);
            }
            if let Some((r, two_v)) = by_ruv {
                dv[r] += two_v;
            }
            sum.end(h);
            rank_one(h, a, g);
            rank_one(h, b, &dv);
        }
        sum.end(h);
        crate::scratch::give(dv);
        ok && self.densities(eta, h)
    }

    /// The curvature of the random effects' densities, where they are not normal. It is no
    /// expectation, and far out in a heavy tail it is negative: where `M` would not be positive
    /// definite with it, it is left to `S`, which learns it.
    fn densities(&self, eta: &[f64], h: &mut [f64]) -> bool {
        let (n, d) = (eta.len(), self.densities);
        if d.is_empty() {
            return true;
        }
        let prior = DMatrix::from_column_slice(n, n, self.prior_inv);
        let mut q = DMatrix::from_column_slice(n, n, h);
        let mut g = vec![0.0; n];
        let theta = &self.params.theta;
        crate::stats::eta_density::add_half_grad_hess(d, eta, &prior, theta, &mut g, &mut q);
        // Read off its lower triangle, the one `h` fills.
        if q.clone().cholesky().is_some() {
            h.copy_from_slice(q.as_slice());
        }
        true
    }
}

/// `Ω⁻¹` over the stacked `[η, κ…]` of `n` coordinates, column-major; empty where the prior is
/// not positive definite.
pub(super) fn stacked_prior_inverse(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, n: usize,
) -> Vec<f64> {
    let chol = crate::sens::ode_provider::adjoint::stacked_chol(model, subject, params, n);
    OmegaT::from_chol_cached(chol).map_or(Vec::new(), |o| o.inv.concat())
}

/// `h += w·g·gᵀ`, the lower triangle.
fn rank_one(h: &mut [f64], w: f64, g: &[f64]) {
    for (j, col) in h.chunks_exact_mut(g.len()).enumerate() {
        let c = w * g[j];
        for (h, g) in col[j..].iter_mut().zip(&g[j..]) {
            *h += c * g;
        }
    }
}

/// A run of [`rank_one`] updates, four at a time: each entry adds the same terms in the same order.
#[derive(Default)]
struct RankOnes<'g> {
    held: [(f64, &'g [f64]); 4],
    k: usize,
}

impl<'g> RankOnes<'g> {
    fn add(&mut self, h: &mut [f64], w: f64, g: &'g [f64]) {
        self.held[self.k] = (w, g);
        self.k += 1;
        if self.k < 4 {
            return;
        }
        self.k = 0;
        let n = g.len();
        let [a, b, c, d] = self.held.map(|(_, g)| &g[..n]);
        let w = self.held.map(|(w, _)| w);
        for (j, col) in h.chunks_exact_mut(n).enumerate() {
            let [x, y, z, t] = [w[0] * a[j], w[1] * b[j], w[2] * c[j], w[3] * d[j]];
            let col = &mut col[..n];
            for i in j..n {
                col[i] = col[i] + x * a[i] + y * b[i] + z * c[i] + t * d[i];
            }
        }
    }
    /// The updates not yet made.
    fn end(&mut self, h: &mut [f64]) {
        self.held[..self.k].iter().for_each(|&(w, g)| rank_one(h, w, g));
        self.k = 0;
    }
}

#[cfg(test)]
thread_local! {
    /// `(x, M(x))` of every direction taken while `Some`.
    static RECORDED: std::cell::RefCell<Option<Vec<(Vec<f64>, Vec<f64>)>>> =
        const { std::cell::RefCell::new(None) };
    /// On: every descent runs to its own end ([`Metric::known`] stays empty).
    static FORGET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Steps of the dense inner search on this thread, whichever metric they took.
    pub(super) static STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "inner_metric_tests.rs"]
mod tests;
