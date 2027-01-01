//! Per-subject gradients of the **observation-only** NLL with random effects held
//! fixed — `∂/∂(θ, σ)` of `−log p(yᵢ | ηᵢ, θ, σ)` in the packed
//! `[log_theta | log_sigma]` space.
//!
//! This is the "fixed-η partial", **not** a marginal-likelihood gradient: it
//! deliberately omits the `∂η̂/∂θ` implicit-function terms and the `½log|H̃|`
//! curvature terms that FOCE/FOCEI carry (see
//! [`crate::estimation::sens_outer_gradient::subject_packed_gradient`] for those).
//! That makes it the right primitive for any estimator whose η is *given* rather
//! than *profiled*:
//!
//! - SAEM's M-step, where η is a draw from the E-step ([`crate::estimation::saem`]);
//! - variational inference, where η is a reparameterized draw from `q_φ`
//!   ([`crate::estimation::vi`]).
//!
//! The θ/σ score is the adjoint's exact one (`exact_theta_score`); the per-θ forward
//! finite difference below runs only where it declines (a model no recorder serves, a
//! non-finite result).
//!
//! Both entry points return `(nll, grad)` so the caller gets the objective for
//! free alongside its gradient. `lower[i] == upper[i]` marks a pinned coordinate:
//! it contributes 0 and skips its evaluation.
#[allow(unused_imports)]
use ferx_model::internal::*;
use ferx_model::math::PortableMath;

use crate::estimation::mstep_newton::ValueGradInfo;
use crate::estimation::nn_theta_gradient::NnGradPlan;
use crate::estimation::pred_memo::{memoized, MemoSlot};
use crate::pk::EventPkParams;
use crate::stats::likelihood::{
    obs_nll_subject_from_preds, obs_nll_subject_into, SUBJECT_SENTINEL_NLL,
};
use crate::types::*;

#[cfg(test)]
#[path = "fixed_eta_gradient_tests.rs"]
mod tests;

/// `∂V_j/∂(log σ_k)` for one observation of the fixed-η M-step objective, before
/// the caller's per-observation `ruv_scale` (which is `1.0` on a FREM row).
///
/// A FREM covariate pseudo-observation (`frem_vj = Some(v)`, `v` its variance
/// from [`crate::stats::likelihood::build_frem_r_override`]) does not score
/// against the PK residual error at all: `v` is the covariate σ squared, floored
/// at `FREM_VARIANCE_FLOOR`, so it depends on that one σ and on nothing else.
/// Reading the floor off `v` itself, rather than re-deriving it from σ, keeps the
/// override the one owner of what this is the derivative of. Asking the error
/// model instead — which knows nothing about FREMTYPE — returned the PK σ's
/// `2σ²` loading for those rows, and against a variance of `σ_cov² = 1e-6` that
/// is a term of order `1e6·σ²` per covariate row in a score whose objective does
/// not contain it (#1421).
fn obs_dvar_dlogsigma(
    model: &CompiledModel, err_key: usize, k: usize, f: f64, sigma_values: &[f64],
    mult_j: Option<&[f64]>, frem_vj: Option<f64>,
) -> f64 {
    if let Some(v) = frem_vj {
        let cov_k = model.frem_config.as_ref().map(|fc| fc.covariate_sigma_index);
        // `d(σ²)/d(log σ) = 2σ²`, and zero on the floor, which does not move.
        return if Some(k) == cov_k && v > crate::stats::likelihood::FREM_VARIANCE_FLOOR {
            2.0 * v
        } else {
            0.0
        };
    }
    match mult_j {
        Some(m) => model.error_spec.dvar_dlogsigma_scaled(err_key, k, f, sigma_values, m),
        None => model.error_spec.dvar_dlogsigma(err_key, k, f, sigma_values),
    }
}

/// The residual error of a subject's rows at one θ and η: which row takes which variance.
struct RowErrors<'a> {
    model: &'a CompiledModel,
    fremtype: &'a [u16],
    /// The residual endpoint of each row, a covariate selector or its CMT (#658).
    keys: std::borrow::Cow<'a, [usize]>,
    /// The residual-magnitude multipliers (#484/#1029), functions of θ, covariates and TIME, never
    /// of η.
    mult: Option<Vec<Vec<f64>>>,
    /// The `iiv_on_ruv` factor `exp(2·η_ruv)` (#409).
    ruv_scale: f64,
}

/// One row's variance `v`, what `iiv_on_ruv` scales it by, and its σ where it is a FREM covariate
/// row, which scores against that σ and not the PK residual error.
#[derive(Clone, Copy)]
struct RowVariance {
    v: f64,
    scale: f64,
    frem: Option<f64>,
}

impl<'a> RowErrors<'a> {
    fn new(model: &'a CompiledModel, subject: &'a Subject, theta: &[f64], eta: &[f64]) -> Self {
        Self {
            model,
            fremtype: &subject.fremtype,
            keys: model.error_spec.obs_keys(subject),
            mult: model.ruv_obs_mult(subject, theta),
            ruv_scale: model.residual_var_scale(eta),
        }
    }

    /// The variances of the FREM covariate rows at σ (`build_frem_r_override`).
    fn frem(&self, sigma: &[f64]) -> Option<Vec<Option<f64>>> {
        let config = self.model.frem_config.as_ref();
        crate::stats::likelihood::build_frem_r_override(config, self.fremtype, sigma)
    }

    fn mult(&self, j: usize) -> Option<&[f64]> {
        self.mult.as_ref().map(|m| m[j].as_slice())
    }

    /// Row `j`'s variance at the prediction `f`, `frem` from [`Self::frem`]. The guard protects
    /// `ln 0` only: a valid small variance stays as it is (#2441).
    fn at(&self, j: usize, f: f64, sigma: &[f64], frem: &Option<Vec<Option<f64>>>) -> RowVariance {
        let frem = frem.as_ref().and_then(|o| o.get(j)).and_then(|x| *x);
        let scale = if frem.is_some() { 1.0 } else { self.ruv_scale };
        let v = match frem {
            Some(v) => v.max(1e-12),
            None => crate::stats::residual_error::guard_variance(
                self.model.residual_variance_at_scaled(self.keys[j], f, sigma, self.mult(j))
                    * scale,
            ),
        };
        RowVariance { v, scale, frem }
    }

    /// `∂V_j/∂f_j`; zero for a FREM covariate row.
    fn d_f(&self, j: usize, f: f64, sigma: &[f64], row: RowVariance) -> f64 {
        let spec = &self.model.error_spec;
        match (row.frem, self.mult(j)) {
            (Some(_), _) => 0.0,
            (None, Some(m)) => spec.dvar_df_scaled(self.keys[j], f, sigma, m) * row.scale,
            (None, None) => spec.dvar_df(self.keys[j], f, sigma) * row.scale,
        }
    }

    /// `∂V_j/∂(ln σ_k)`; zero unless `σ_k` enters row `j`'s endpoint.
    fn d_log_sigma(&self, j: usize, k: usize, f: f64, sigma: &[f64], row: RowVariance) -> f64 {
        let (key, mult) = (self.keys[j], self.mult(j));
        obs_dvar_dlogsigma(self.model, key, k, f, sigma, mult, row.frem) * row.scale
    }
}

/// The score in `ln σ_k` over rows with `errors`, and each row's `∂V_j/∂(ln σ_k)`.
fn sigma_score(
    errors: &RowErrors<'_>, k: usize, preds: &[f64], sigma: &[f64], rows: &[RowVariance],
    residuals: &[f64],
) -> (f64, Vec<f64>) {
    let dv = |j: usize| errors.d_log_sigma(j, k, preds[j], sigma, rows[j]);
    let dv: Vec<f64> = (0..rows.len()).map(dv).collect();
    let grad = (0..rows.len()).map(|j| dv[j] * d_nll_d_v(residuals[j], rows[j].v)).sum();
    (grad, dv)
}

/// The score of the Gaussian rows in every `ln σ_k`, at predictions `preds`.
pub(crate) fn sigma_scores(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], preds: &[f64],
    sigma: &[f64],
) -> Vec<f64> {
    let errors = RowErrors::new(model, subject, theta, eta);
    let frem = errors.frem(sigma);
    let rows: Vec<_> =
        preds.iter().enumerate().map(|(j, &f)| errors.at(j, f, sigma, &frem)).collect();
    let residuals: Vec<f64> = subject.observations.iter().zip(preds).map(|(y, f)| y - f).collect();
    (0..sigma.len()).map(|k| sigma_score(&errors, k, preds, sigma, &rows, &residuals).0).collect()
}

/// Row by row, the score's factor in `V`: `∂(½ ln V + ½ r²/V)/∂V`.
fn d_nll_d_v(resid: f64, v: f64) -> f64 {
    0.5 * (1.0 / v - resid * resid / (v * v))
}

/// A numerical M-step that moves σ alone: every draw's rows at the predictions, which no σ moves.
/// The value, the score and the expected information are those of [`obs_nll_subject_score`] with
/// every θ pinned, without its per-θ parts and its set-up per evaluation.
pub(crate) struct SigmaRows<'a> {
    /// Per draw the observations, the predictions and the rows' errors.
    draws: Vec<(&'a [f64], Vec<f64>, RowErrors<'a>)>,
}

impl<'a> SigmaRows<'a> {
    /// `draws` rows in all, `of(i)` the subject, the η and the predictions of the `i`-th.
    pub(crate) fn new<'e>(
        model: &'a CompiledModel, theta: &[f64], draws: usize,
        of: impl Fn(usize) -> (&'a Subject, &'e [f64], Vec<f64>) + Sync,
    ) -> Self {
        let draws = crate::par::map(draws, |i| {
            let (subject, eta, preds) = of(i);
            (subject.observations.as_slice(), preds, RowErrors::new(model, subject, theta, eta))
        });
        Self { draws }
    }

    /// The sum over the draws at σ, in `ln σ` of the `free` ones. Without `info` the value alone.
    pub(crate) fn score(&self, sigma: &[f64], free: &[usize], info: bool) -> ValueGradInfo {
        let m = free.len();
        let per = crate::par::map(self.draws.len(), |i| {
            let mut out = ValueGradInfo { val: 0.0, grad: vec![], info: vec![] };
            if info {
                (out.grad, out.info) = (vec![0.0; m], vec![0.0; m * m]);
            }
            let (observations, preds, errors) = &self.draws[i];
            let frem = errors.frem(sigma);
            let mut dv = vec![0.0; out.grad.len()];
            for (j, (y, &f)) in observations.iter().zip(preds).enumerate() {
                let row = errors.at(j, f, sigma, &frem);
                let (v, resid) = (row.v, y - f);
                out.val += 0.5 * (v.pln() + resid * resid / v);
                for (dv, &k) in dv.iter_mut().zip(free) {
                    *dv = errors.d_log_sigma(j, k, f, sigma, row);
                }
                for a in 0..dv.len() {
                    out.grad[a] += dv[a] * d_nll_d_v(resid, v);
                    for b in 0..m {
                        out.info[a * m + b] += 0.5 * dv[a] * dv[b] / (v * v);
                    }
                }
            }
            out
        });
        let mut sum = ValueGradInfo { val: 0.0, grad: vec![0.0; m], info: vec![0.0; m * m] };
        for one in per {
            sum.val += one.val;
            sum.grad.iter_mut().zip(&one.grad).for_each(|(a, b)| *a += b);
            sum.info.iter_mut().zip(&one.info).for_each(|(a, b)| *a += b);
        }
        sum
    }
}

/// Whether a subject's rows are scored one by one, each observed.
fn by_row(model: &CompiledModel) -> bool {
    !matches!(model.bloq_in_force(), BloqMethod::M3) && !model.residual_is_dense()
}

/// The part of a subject's `−log p(y | η)` that σ is in, at the predictions, for every residual
/// error.
pub(crate) fn sigma_nll(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], preds: &[f64],
    sigma: &[f64],
) -> f64 {
    if by_row(model) {
        let errors = RowErrors::new(model, subject, theta, eta);
        let draws = vec![(subject.observations.as_slice(), preds.to_vec(), errors)];
        return SigmaRows { draws }.score(sigma, &[], false).val;
    }
    let cov = model.residual_cov_theta(theta);
    obs_nll_subject_from_preds(model, subject, preds, theta, sigma, cov, eta)
}

/// A subject's score in `ln σ` of the `free` ones at `z = [η, κ…]`, for every residual error, and
/// the scale of a step on it: the expected information of its rows as if each were observed and
/// independent. A step's fixed point is where the score is zero, whatever the scale, and
/// `sigma_scoring_step` shortens one that is too long.
pub(crate) fn sigma_score_info(
    model: &CompiledModel, subject: &Subject, theta: &[f64], z: &[f64], preds: &[f64],
    sigma: &[f64], free: &[usize],
) -> ValueGradInfo {
    let eta = &z[..model.n_eta];
    let exact = (!by_row(model)).then(|| match exact_data_score(model, subject, theta, sigma, z) {
        Some((_, _, d)) => free.iter().map(|&k| sigma[k] * d[k]).collect(),
        None => {
            let nll = |k: usize, by: f64| {
                let mut sigma = sigma.to_vec();
                sigma[k] *= by;
                sigma_nll(model, subject, theta, eta, preds, &sigma)
            };
            let h = 1e-5;
            free.iter().map(|&k| (nll(k, 1.0 + h) - nll(k, 1.0 - h)) / (2.0 * h)).collect()
        }
    });
    let errors = RowErrors::new(model, subject, theta, eta);
    let rows = SigmaRows { draws: vec![(subject.observations.as_slice(), preds.to_vec(), errors)] };
    let mut out = rows.score(sigma, free, true);
    out.grad = exact.unwrap_or(out.grad);
    out
}

// ---------------------------------------------------------------------------
// IOV-aware observation NLL for M-step (no priors, per-occasion predictions)
// ---------------------------------------------------------------------------

/// Compute the observation-only NLL for an IOV subject in the SAEM M-step.
///
/// ETAs and kappas are held fixed (sampled values from the E-step).  For each
/// occasion k the combined `[eta, kappa_k]` vector is used to compute predictions;
/// only the observations belonging to that occasion are scored.  No eta or kappa
/// prior terms are included — those are handled by the SA sufficient-statistic
/// update for Ω_bsv and Ω_iov separately.
pub(crate) fn obs_nll_subject_into_iov(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma_values: &[f64], eta: &[f64],
    kappas: &[Vec<f64>], pk_scratch: &mut crate::pk::EventPkParams,
) -> f64 {
    obs_nll_subject_into_iov_with_schedule(
        model,
        subject,
        theta,
        sigma_values,
        eta,
        kappas,
        pk_scratch,
        None,
    )
}

/// [`obs_nll_subject_into_iov`] with the subject's cached
/// [`EventSchedule`](crate::pk::event_driven::EventSchedule).
///
/// The IOV θ/σ M-step objective is evaluated `mstep_maxiter·(n+1)` times per
/// SAEM iteration, each a full per-occasion prediction per subject, and it had
/// no way to reuse a schedule — the same gap the E-step's IOV arm had (#1452
/// review). `None` reproduces the previous behaviour exactly.
///
/// This also starts *using* the caller's `EventPkParams`. It was previously
/// accepted and ignored (`_pk_scratch`, "retained for signature stability"),
/// with `predict_iov` allocating a fresh one per call;
/// `predict_iov_with_scratch_and_schedule` clears all four event vectors at
/// entry, so a reused scratch scores bit-identically to a fresh one — the
/// property `pk::iov_scratch_tests` already pins for that entry point.
#[allow(clippy::too_many_arguments)]
pub(crate) fn obs_nll_subject_into_iov_with_schedule(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma_values: &[f64], eta: &[f64],
    kappas: &[Vec<f64>], pk_scratch: &mut crate::pk::EventPkParams,
    schedule: Option<&crate::pk::event_driven::EventSchedule>,
) -> f64 {
    obs_nll_subject_into_iov_memo(
        model,
        subject,
        theta,
        sigma_values,
        eta,
        kappas,
        pk_scratch,
        schedule,
        None,
    )
}

/// [`obs_nll_subject_into_iov_with_schedule`] with the predictions served from a
/// [`MemoSlot`] when it holds them for this `θ` (a σ-only M-step solve evaluates at one θ
/// throughout); the scoring is the same code on the same values either way.
#[allow(clippy::too_many_arguments)]
pub(crate) fn obs_nll_subject_into_iov_memo(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma_values: &[f64], eta: &[f64],
    kappas: &[Vec<f64>], pk_scratch: &mut crate::pk::EventPkParams,
    schedule: Option<&crate::pk::event_driven::EventSchedule>, memo: Option<MemoSlot<'_>>,
) -> f64 {
    // Continuous per-occasion-aware prediction (issue #104) — same model the
    // E-step (`individual_nll_iov`) and FOCEI use, so E and M steps stay
    // consistent.
    let preds = memoized(memo, || {
        crate::pk::predict_iov_with_scratch_and_schedule(
            model, subject, theta, eta, kappas, pk_scratch, schedule,
        )
    });
    obs_nll_subject_iov_from_preds(model, subject, &preds, theta, sigma_values, eta)
}

/// The scoring half of [`obs_nll_subject_into_iov_with_schedule`], from the predictions.
fn obs_nll_subject_iov_from_preds(
    model: &CompiledModel, subject: &Subject, preds: &[f64], theta: &[f64], sigma_values: &[f64],
    eta: &[f64],
) -> f64 {
    use crate::stats::likelihood::m3_logcdf;
    if model.residual_is_dense() {
        // A `block_sigma` pairs rows: the one-level data term, on these predictions.
        let cov = model.residual_cov_theta(theta);
        return crate::stats::likelihood::obs_nll_subject_from_preds(
            model,
            subject,
            preds,
            theta,
            sigma_values,
            cov,
            eta,
        );
    }
    let m3 = matches!(model.bloq_in_force(), BloqMethod::M3);
    let errors = RowErrors::new(model, subject, theta, eta);
    let frem = errors.frem(sigma_values);
    let mut total_nll = 0.0_f64;
    for j in 0..subject.observations.len() {
        // The *variance* guard protects log(0) in the M-step objective (#2441: only
        // an invalid variance is replaced, never a valid small one). The
        // prediction is scored as-is: a negative `f` is legitimate (log(c) under
        // LTBS, an additive baseline-minus-effect model, a signed biomarker), and
        // the 1e-12 prediction floor this once applied fabricated a residual — the
        // M-step and the E-step evaluator (individual_nll_iov, which never floored)
        // then disagreed on the same model (#2440). A non-finite prediction maps to
        // the 1e20 sentinel below instead.
        let f = preds[j];
        let v = errors.at(j, f, sigma_values, &frem).v;
        let cens = subject.cens.get(j).copied().unwrap_or(0);
        if m3 && cens != 0 {
            total_nll += -m3_logcdf(subject.observations[j], f, v.sqrt(), cens);
        } else {
            total_nll += 0.5 * (v.pln() + (subject.observations[j] - f).powi(2) / v);
        }
    }

    // Non-Gaussian data term at raw-NLL weight (1×) to match the true NLL (Gaussian obs
    // already contribute at 0.5·(log v + r²/v)): TTE endpoints plus the discrete
    // (binary/categorical) term. No joint-share on the IOV M-step path, and its analytic TTE
    // term matches the `tte_data_term` this site inlined.
    #[cfg(feature = "survival")]
    if !subject.obs_records.is_empty() {
        crate::stats::likelihood::accumulate_non_gaussian_nll(
            model,
            subject,
            theta,
            eta,
            None,
            1.0,
            &mut total_nll,
        );
    }

    // #2440: the prediction is no longer floored, so a NaN prediction would reach
    // here as a NaN NLL. Map it to the FOCE family's sentinel (`individual_nll_into`).
    if total_nll.is_finite() {
        total_nll
    } else {
        SUBJECT_SENTINEL_NLL
    }
}

/// The forward-difference step of θ `i` at `theta`, in θ's own units:
/// `h·(floor + |θᵢ|)` with `floor` the declared-magnitude floor of
/// [`fd_theta_step_floor`](crate::estimation::parameterization::fd_theta_step_floor). With
/// `floor = 1` it is the pre-#2187 `h·(1 + |θᵢ|)` bit for bit; on a θ declared below 1 in
/// magnitude it is relative to that magnitude, where `h·(1 + |θᵢ|)` is an absolute `h` —
/// 1.2 % of a θ of 8e-4 at `h = 1e-5`, a first-order error in a forward difference (#2187).
/// A `[covariate_nn]` weight keeps floor 1 whatever its θ₀ (#2406). Every θ difference of
/// the SAEM M-step and the VI ELBO goes through it.
#[inline]
fn theta_fd_step(model: &CompiledModel, h: f64, theta: &[f64], i: usize) -> f64 {
    crate::estimation::parameterization::fd_step(
        h,
        theta[i],
        crate::estimation::parameterization::fd_theta_step_floor(model, i),
    )
}

/// The forward-difference step of σ `s` in the M3 / dense-`R` fixed-η score: `h·|s|`, and `h`
/// at `s = 0`. σ is log-packed, so the step is relative to σ like every other log-packed
/// coordinate's; the earlier `h·(1 + |s|)` was an absolute `h` on a σ below 1, and its
/// first-order error in the log-σ score grows as `1/σ` — 5.0e-3 relative at an sd of 0.003
/// against the exact score, 1.5e-5 at 1 (#2406).
#[inline]
fn sigma_fd_step(h: f64, s: f64) -> f64 {
    if s != 0.0 {
        h * s.abs()
    } else {
        h
    }
}

/// The exact fixed-η θ score by the adjoint
/// ([`fixed_eta_theta_adjoint_cols`](crate::sens::ode_provider::adjoint::fixed_eta_theta_adjoint_cols)),
/// shared by the IOV and non-IOV scores: one recording of the predictions with θ as tape
/// leaves and one sweep seeded with `∂(obs_nll)/∂f_j`, whatever the number of θ. Writes the
/// packed `grad` (one entry per θ) and, with `df_packed`, the packed `∂f_j/∂θ` rows the
/// information is built from. Under a residual magnitude (`magnitude_sigma`, which moves `V`
/// directly) the kernel's data score supplies the whole θ-derivative instead, without the
/// rows. `false` on a decline or a non-finite result: the caller's per-θ path runs instead.
#[allow(clippy::too_many_arguments)]
fn exact_theta_score(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], d_nll_d_f: &[f64],
    magnitude_sigma: Option<&[f64]>, theta_packs_log_mask: &[bool], lower: &[f64], upper: &[f64],
    grad: &mut [f64], df_packed: Option<&mut [Vec<f64>]>,
) -> bool {
    let n_theta = grad.len();
    // Under a residual magnitude θ also moves `V` directly: the kernel's data score carries
    // that channel on its tape, so its θ-derivative is the whole one (no per-observation
    // `∂f/∂θ`, so no information rows).
    if let Some(sigma) = magnitude_sigma {
        let Some((_, d_theta, _)) = exact_data_score(model, subject, theta, sigma, eta) else {
            return false;
        };
        for i in 0..n_theta {
            if lower[i] != upper[i] {
                let pack = if theta_packs_log_mask[i] { theta[i] } else { 1.0 };
                grad[i] = pack * d_theta[i];
            }
        }
        return true;
    }
    // The information's rows are wanted over the free coordinates only: a pinned one is
    // skipped below, so its derivative is never read.
    let free: Vec<usize> = (0..n_theta).filter(|&i| lower[i] != upper[i]).collect();
    let Some(x) = crate::sens::ode_provider::adjoint::fixed_eta_theta_adjoint_cols(
        model,
        subject,
        theta,
        eta,
        df_packed.is_some().then_some(&free),
        d_nll_d_f,
    )
    .filter(|x| {
        x.grad.len() == n_theta
            && x.grad.iter().all(|g| g.is_finite())
            && x.jac.as_ref().is_none_or(|j| j.iter().all(|v| v.is_finite()))
    }) else {
        return false;
    };
    let n_obs = d_nll_d_f.len();
    let mut df_packed = df_packed;
    for i in 0..n_theta {
        if lower[i] == upper[i] {
            continue;
        }
        let pack = if theta_packs_log_mask[i] { theta[i] } else { 1.0 };
        grad[i] = pack * x.grad[i];
        if let (Some(rows), Some(jac)) = (df_packed.as_deref_mut(), x.jac.as_ref()) {
            rows[i] = (0..n_obs).map(|j| pack * jac[j * n_theta + i]).collect();
        }
    }
    #[cfg(test)]
    EXACT_THETA_SCORES.with(|c| c.set(c.get() + 1));
    true
}

#[cfg(test)]
thread_local! {
    /// Test counter: the scores [`exact_theta_score`] served, so a parity test can assert the
    /// exact path ran rather than the per-θ fallback it would otherwise compare against.
    pub(crate) static EXACT_THETA_SCORES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Gradient of the IOV observation NLL w.r.t. the SAEM packed vector
/// `[log_theta | log_sigma]` for one subject with ETAs and kappas fixed.
///
/// Sigma gradient is analytical (same formula as the non-IOV path but summed
/// across all occasions' observations).  Theta gradient uses forward-FD of
/// per-occasion predictions, chain-rule'd through the per-observation obs_nll.
#[allow(clippy::too_many_arguments)]
pub(crate) fn obs_nll_subject_grad_iov(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma_values: &[f64], eta: &[f64],
    kappas: &[Vec<f64>], theta_packs_log_mask: &[bool], lower: &[f64], upper: &[f64],
    n_theta: usize, n_sigma: usize, pk_scratch: &mut crate::pk::EventPkParams,
) -> (f64, Vec<f64>) {
    let (nll, grad, _) = obs_nll_subject_score_iov(
        model,
        subject,
        theta,
        sigma_values,
        eta,
        kappas,
        theta_packs_log_mask,
        lower,
        upper,
        n_theta,
        n_sigma,
        pk_scratch,
        false,
        None,
        None,
    );
    (nll, grad)
}

/// The IOV score for the M-step solves, and the one body behind [`obs_nll_subject_grad_iov`]:
/// `(nll, grad, info)` of the observation NLL over `[log θ | log σ]` at fixed `η` and `κ`.
/// With `want_fisher` the expected information of the same objective comes with it, as
/// [`obs_nll_subject_grad_fisher`] has it for the non-IOV score: `None` for the information (the
/// gradient still exact) outside the Gaussian scope its closed form needs, or when the adjoint
/// declined and the θ score is a forward difference with no per-observation rows. The
/// predictions are served from a [`MemoSlot`] where it holds them for this `θ`, and computed
/// with the subject's cached [`EventSchedule`](crate::pk::event_driven::EventSchedule) — the
/// predictor the value objective ([`obs_nll_subject_into_iov_memo`]) uses, so one memo slot
/// holds the same numbers whichever of the two filled it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn obs_nll_subject_score_iov(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma_values: &[f64], eta: &[f64],
    kappas: &[Vec<f64>], theta_packs_log_mask: &[bool], lower: &[f64], upper: &[f64],
    n_theta: usize, n_sigma: usize, pk_scratch: &mut crate::pk::EventPkParams, want_fisher: bool,
    memo: Option<MemoSlot<'_>>, schedule: Option<&crate::pk::event_driven::EventSchedule>,
) -> (f64, Vec<f64>, Option<Vec<f64>>) {
    let n = n_theta + n_sigma;
    // M3, a dense `R` (`block_sigma`, fitted here by SAEM) and, under the `survival`
    // feature, TTE are not the per-row chain below: they take the whole-NLL branch.
    let fd_all = matches!(model.bloq_in_force(), BloqMethod::M3) || model.residual_is_dense();
    // Non-Gaussian endpoints take this whole-NLL branch too: the per-prediction chain below
    // is Gaussian-only and would zero the hazard parameters' gradients, while the exact
    // score adds the records' own term.
    #[cfg(feature = "survival")]
    let fd_all = fd_all || !model.endpoints.is_empty();

    if fd_all {
        // M3 / TTE path: forward-FD of obs_nll_subject_into_iov.
        let nll_base =
            obs_nll_subject_into_iov(model, subject, theta, sigma_values, eta, kappas, pk_scratch);
        let mut grad = vec![0.0f64; n];
        // The exact score of the analytic kernel's data term (M3 censoring and a dense or
        // serial residual by construction): one scalar-tape sweep and one θ contraction.
        // The forward difference below remains for a decline.
        let stacked: Vec<f64> = eta.iter().chain(kappas.iter().flatten()).copied().collect();
        if let Some((_, d_theta, d_sigma)) =
            exact_data_score(model, subject, theta, sigma_values, &stacked)
        {
            for i in 0..n {
                if lower[i] == upper[i] {
                    continue;
                }
                grad[i] = if i < n_theta {
                    if theta_packs_log_mask[i] {
                        theta[i] * d_theta[i]
                    } else {
                        d_theta[i]
                    }
                } else {
                    let k = i - n_theta;
                    sigma_values[k] * d_sigma[k]
                };
            }
            return (nll_base, grad, None);
        }
        let h = 1e-5;
        let nn_plan = NnGradPlan::build(model, subject, theta, n_theta);
        let signed_theta_deriv = |i: usize, sign: f64, pk_scratch: &mut EventPkParams| -> f64 {
            let mut theta_p = theta.to_vec();
            let delta = sign * theta_fd_step(model, h, theta, i);
            theta_p[i] += delta;
            let nll_p = obs_nll_subject_into_iov(
                model,
                subject,
                &theta_p,
                sigma_values,
                eta,
                kappas,
                pk_scratch,
            );
            (nll_p - nll_base) / delta
        };
        for i in 0..n {
            if lower[i] == upper[i] {
                continue;
            }
            if i < n_theta {
                if nn_plan.as_ref().is_some_and(|p| p.covers(i)) {
                    continue;
                }
                let raw = signed_theta_deriv(i, 1.0, pk_scratch);
                grad[i] = if theta_packs_log_mask[i] { theta[i] * raw } else { raw };
            } else {
                let k = i - n_theta;
                let mut sigma_p = sigma_values.to_vec();
                let delta = sigma_fd_step(h, sigma_values[k]);
                sigma_p[k] += delta;
                let nll_p = obs_nll_subject_into_iov(
                    model, subject, theta, &sigma_p, eta, kappas, pk_scratch,
                );
                grad[i] = sigma_values[k] * (nll_p - nll_base) / delta;
            }
        }
        if let Some(plan) = nn_plan.as_ref() {
            plan.accumulate(
                |i, sign| signed_theta_deriv(i, sign, pk_scratch),
                theta,
                theta_packs_log_mask,
                lower,
                upper,
                &mut grad,
            );
        }
        return (nll_base, grad, None);
    }

    // Non-M3 path: continuous per-occasion-aware base predictions (issue #104).
    let n_obs = subject.observations.len();
    let preds = memoized(memo, || {
        crate::pk::predict_iov_with_scratch_and_schedule(
            model, subject, theta, eta, kappas, pk_scratch, schedule,
        )
    });
    let errors = RowErrors::new(model, subject, theta, eta);
    let frem_ov = errors.frem(sigma_values);

    let mut nll_base = 0.0_f64;
    let mut all_preds_base = vec![0.0f64; n_obs];
    let mut residuals = vec![0.0f64; n_obs];
    let mut rows = Vec::with_capacity(n_obs);
    let mut d_nll_d_f = vec![0.0f64; n_obs];
    let mut dv_df_obs = vec![0.0f64; if want_fisher { n_obs } else { 0 }];

    for j in 0..n_obs {
        let f = preds[j];
        let row = errors.at(j, f, sigma_values, &frem_ov);
        let v = row.v;
        let resid = subject.observations[j] - f;
        nll_base += 0.5 * (v.pln() + resid * resid / v);
        all_preds_base[j] = f;
        residuals[j] = resid;
        rows.push(row);
        let dv_df = errors.d_f(j, f, sigma_values, row);
        d_nll_d_f[j] = -resid / v + dv_df * d_nll_d_v(resid, v);
        if want_fisher {
            dv_df_obs[j] = dv_df;
        }
    }

    // #2440: predictions are no longer floored, so a non-finite prediction makes a
    // non-finite NLL here. Score it as the `1e20` sentinel `obs_nll_subject_from_preds`
    // returns, with the zero gradient its full-FD twin gives (`1e20 − 1e20`): a flat,
    // maximally bad subject, never a NaN that poisons the estimator.
    if !nll_base.is_finite() {
        return (SUBJECT_SENTINEL_NLL, vec![0.0; n], None);
    }

    let mut grad = vec![0.0f64; n];

    // Theta gradient: forward-FD of the continuous prediction (one perturbed
    // prediction per theta; κ affects later occasions via carryover so the
    // sensitivity is captured across all rows). `[covariate_nn]` weight thetas
    // are lifted out of this loop — see `nn_theta_gradient`.
    let h_fd = 1e-5;
    let nn_plan = NnGradPlan::build(model, subject, theta, n_theta);
    let mut signed_theta_deriv = |i: usize, sign: f64| -> f64 {
        let delta = sign * theta_fd_step(model, h_fd, theta, i);
        let mut theta_p = theta.to_vec();
        theta_p[i] += delta;
        let preds_p = crate::pk::predict_iov(model, subject, &theta_p, eta, kappas);
        // With a custom magnitude active, θ moves the residual variance through
        // *two* channels — the prediction (`∂nll/∂f · ∂f/∂θ`) and, when the
        // magnitude expression names a θ, the variance directly. The analytic
        // chain below carries only the first, so difference the whole Gaussian
        // NLL instead: the prediction solve this loop already pays for is the
        // dominant cost, and re-evaluating the magnitude bytecode is negligible
        // beside it. A magnitude-free model keeps the exact legacy chain, so no
        // existing fit changes numerically (#484/#1029).
        let mut d_obs_nll = 0.0_f64;
        if errors.mult.is_some() {
            let mult_p = model.ruv_obs_mult(subject, &theta_p);
            let nll_p = crate::stats::residual_error::gaussian_obs_nll_scaled(
                &model.error_spec,
                &errors.keys,
                &subject.observations,
                &preds_p,
                sigma_values,
                &model.residual_correlations,
                errors.ruv_scale,
                frem_ov.as_deref(),
                mult_p.as_deref(),
            );
            d_obs_nll = (nll_p - nll_base) / delta;
        } else {
            for j in 0..n_obs {
                d_obs_nll += d_nll_d_f[j] * (preds_p[j] - all_preds_base[j]) / delta;
            }
        }
        d_obs_nll
    };
    // Exact θ-derivatives by the adjoint, as in the non-IOV score, at the stacked
    // `[η | κ_0 | κ_1 …]` (under a residual magnitude, the kernel's data score); a decline
    // keeps the per-θ path below.
    let stacked: Vec<f64> = eta.iter().chain(kappas.iter().flatten()).copied().collect();
    // Every θ pinned (SAEM's σ-only M-step once the closed-form steps own all θ): no θ score
    // is wanted, so no recording and sweep either. A pinned coordinate's gradient is zero
    // either way, so this changes no value.
    let any_theta_free = (0..n_theta).any(|i| lower[i] != upper[i]);
    // The information needs a per-observation `∂f_j/∂θ` (the adjoint's, below) and no second
    // `∂V/∂θ` channel (a residual magnitude that reads θ) nor an `NnGradPlan` θ. Under a
    // θ-free magnitude (`weight = SE`, the MBMA form, or one reading `IPRED`; #3064) θ reaches
    // `V` only through `f`, and the magnitude rides `V`, `dV/df` and `dV/dlog σ` (above and in
    // the information's σ rows below), so the information stays exact.
    let magnitude_reads_theta = model.has_theta_dependent_ruv_magnitude();
    let fisher_ok = want_fisher && nn_plan.is_none() && !magnitude_reads_theta;
    let mut df_packed: Vec<Vec<f64>> = vec![Vec::new(); if fisher_ok { n } else { 0 }];
    let exact = !any_theta_free
        || exact_theta_score(
            model,
            subject,
            theta,
            &stacked,
            &d_nll_d_f,
            magnitude_reads_theta.then_some(sigma_values),
            theta_packs_log_mask,
            lower,
            upper,
            &mut grad[..n_theta],
            fisher_ok.then(|| &mut df_packed[..n_theta]),
        );
    for i in 0..n_theta {
        if exact || lower[i] == upper[i] || nn_plan.as_ref().is_some_and(|p| p.covers(i)) {
            continue;
        }
        let d_obs_nll = signed_theta_deriv(i, 1.0);
        grad[i] = if theta_packs_log_mask[i] { theta[i] * d_obs_nll } else { d_obs_nll };
    }
    if let (false, Some(plan)) = (exact, nn_plan.as_ref()) {
        plan.accumulate(
            &mut signed_theta_deriv,
            theta,
            theta_packs_log_mask,
            lower,
            upper,
            &mut grad,
        );
    }

    // Sigma gradient: analytical — same formula as non-IOV, summed over all obs.
    let mut dv_dlogsigma: Vec<Vec<f64>> = vec![Vec::new(); n];
    for k in 0..n_sigma {
        let i = n_theta + k;
        if lower[i] != upper[i] {
            (grad[i], dv_dlogsigma[i]) =
                sigma_score(&errors, k, &all_preds_base, sigma_values, &rows, &residuals);
        }
    }

    if !(fisher_ok && exact) {
        return (nll_base, grad, None);
    }
    let fisher = assemble_fisher(n, n_theta, &rows, &dv_df_obs, &df_packed, &dv_dlogsigma);
    (nll_base, grad, Some(fisher))
}

/// Gradient of `obs_nll` w.r.t. the SAEM packed parameter vector
/// `[log_theta_0 … log_theta_{P-1} | log_sigma_0 … log_sigma_{Q-1}]`
/// for a single subject with ETAs held fixed.
///
/// Every class is exact: the θ and σ score of an M3, dense-residual or non-Gaussian
/// subject is the kernel's data score ([`exact_data_score`]); a Gaussian subject's σ is
/// analytical and its θ the adjoint ([`exact_theta_score`]). Forward differences of the
/// whole NLL / the predictions remain only as the fallback when the plans decline.
///
/// `lower`/`upper` are the packed-space bounds used to detect pinned dimensions
/// (`lower[i] == upper[i]`); pinned dimensions contribute 0 to the gradient and
/// skip their FD call.
#[allow(clippy::too_many_arguments)]
pub(crate) fn obs_nll_subject_grad(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma_values: &[f64], eta: &[f64],
    theta_packs_log_mask: &[bool], lower: &[f64], upper: &[f64], n_theta: usize, n_sigma: usize,
    pk_scratch: &mut EventPkParams,
) -> (f64, Vec<f64>) {
    let (nll, grad, _) = obs_nll_subject_grad_impl(
        model,
        subject,
        theta,
        sigma_values,
        eta,
        theta_packs_log_mask,
        lower,
        upper,
        n_theta,
        n_sigma,
        pk_scratch,
        false,
        false,
        None,
        None,
    );
    (nll, grad)
}

/// The score for the M-step solves: [`obs_nll_subject_grad`] /
/// [`obs_nll_subject_grad_fisher`] by `want_fisher`, with the predictions served from a
/// [`MemoSlot`] where it holds them for this `θ`, and computed with the subject's cached
/// [`EventSchedule`](crate::pk::event_driven::EventSchedule) — the predictor the value
/// objective uses, so one memo slot holds the same numbers whichever of the two filled it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn obs_nll_subject_score(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma_values: &[f64], eta: &[f64],
    theta_packs_log_mask: &[bool], lower: &[f64], upper: &[f64], n_theta: usize, n_sigma: usize,
    pk_scratch: &mut EventPkParams, want_fisher: bool, memo: Option<MemoSlot<'_>>,
    schedule: Option<&crate::pk::event_driven::EventSchedule>,
) -> (f64, Vec<f64>, Option<Vec<f64>>) {
    obs_nll_subject_grad_impl(
        model,
        subject,
        theta,
        sigma_values,
        eta,
        theta_packs_log_mask,
        lower,
        upper,
        n_theta,
        n_sigma,
        pk_scratch,
        want_fisher,
        true,
        memo,
        schedule,
    )
}

/// [`obs_nll_subject_grad`] plus the **expected (Fisher) information** of the
/// same frozen-η objective in the same packed coordinates, row-major `n × n`
/// (#1458).
///
/// For the Gaussian observation model with `y_j ~ N(f_j(x), V_j(x))` at fixed η,
///
/// ```text
/// I_ab = Σ_j [ (∂f_j/∂x_a)(∂f_j/∂x_b) / V_j
///              + ½ (∂V_j/∂x_a)(∂V_j/∂x_b) / V_j² ]
/// ```
///
/// which is `E[∂²(−log L)/∂x_a∂x_b]` for that subject — positive semi-definite
/// by construction, unlike the observed Hessian, which is what makes it usable
/// as the curvature of a Newton step taken on a *stochastically averaged* score
/// (`mstep_solver = score_sa`; see `estimation::saem`).
///
/// `∂f_j/∂x_a` reuses the same forward-FD prediction difference the θ gradient
/// already pays for, and `∂V_j/∂x_a` is `dV/df · ∂f_j/∂x_a` on the θ block and
/// the analytic `dvar_dlogsigma` on the σ block, so the information costs no
/// extra prediction calls over the gradient.
///
/// **Returns `None` for the information** — the gradient is still exact —
/// whenever this subject is outside that closed form:
///
/// * an M3, TTE, or dense-residual-covariance model (its gradient is exact, but the
///   information block is not derived for it: no per-observation prediction rows);
/// * a `[covariate_nn]` θ assembled by [`NnGradPlan`] (its θ derivatives come
///   from output-space differences, not per-observation ones);
/// * a residual **magnitude** (`#484`/`#1029`) or FREM covariate rows, where θ
///   reaches `V` through a second channel this formula does not carry.
///
/// A `None` here is what the caller's scope gate turns into a documented
/// fallback to the derivative-free M-step rather than a silently wrong step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn obs_nll_subject_grad_fisher(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma_values: &[f64], eta: &[f64],
    theta_packs_log_mask: &[bool], lower: &[f64], upper: &[f64], n_theta: usize, n_sigma: usize,
    pk_scratch: &mut EventPkParams,
) -> (f64, Vec<f64>, Option<Vec<f64>>) {
    obs_nll_subject_grad_impl(
        model,
        subject,
        theta,
        sigma_values,
        eta,
        theta_packs_log_mask,
        lower,
        upper,
        n_theta,
        n_sigma,
        pk_scratch,
        true,
        false,
        None,
        None,
    )
}

#[cfg(test)]
thread_local! {
    /// Test switch: take the whole-NLL difference quotient even where the exact data score
    /// serves, for the test pinning the two against each other.
    pub(crate) static DATA_SCORE_FD_FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`fixed_eta_data_score`](crate::sens::ode_provider::adjoint::fixed_eta_data_score) where
/// it serves — Gaussian and M3 rows by the kernel, TTE, binary and CTMM records by their own
/// exact term: `None` on a decline, a θ/σ count it does not return, or under the test switch.
fn exact_data_score(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma_values: &[f64], eta: &[f64],
) -> Option<(f64, Vec<f64>, Vec<f64>)> {
    #[cfg(test)]
    if DATA_SCORE_FD_FORCE.with(|c| c.get()) {
        return None;
    }
    crate::sens::ode_provider::adjoint::fixed_eta_data_score(
        model,
        subject,
        theta,
        sigma_values,
        eta,
    )
    .filter(|(_, t, s)| t.len() == theta.len() && s.len() == sigma_values.len())
}

/// The derivative of a subject's data `−log L` and its information along directions that move `θ`
/// and `η` together: `moved[a]` is the point a length `h` along direction `a`. With `expected`,
/// for a subject whose [`obs_nll_subject_score`] has an expected information; else the likelihood
/// itself is differenced, whatever it is, and the information is the derivative's outer product.
/// The differences are forward ones, as the θ derivative's of both score steps are.
#[allow(clippy::too_many_arguments)]
pub(crate) fn obs_nll_subject_along(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma_values: &[f64], eta: &[f64],
    kappas: &[Vec<f64>], moved: &[(Vec<f64>, Vec<f64>)], h: f64, pk_scratch: &mut EventPkParams,
    schedule: Option<&crate::pk::event_driven::EventSchedule>, memo: Option<MemoSlot<'_>>,
    expected: bool,
) -> (Vec<f64>, Vec<f64>) {
    let m = moved.len();
    let outer = |grad: &[f64]| (0..m * m).map(|k| grad[k / m] * grad[k % m]).collect();
    if !expected {
        let mut nll = |theta: &[f64], eta: &[f64]| {
            if model.n_kappa > 0 {
                obs_nll_subject_into_iov(
                    model,
                    subject,
                    theta,
                    sigma_values,
                    eta,
                    kappas,
                    pk_scratch,
                )
            } else {
                crate::stats::likelihood::obs_nll_subject_into_with_schedule(
                    model,
                    subject,
                    theta,
                    sigma_values,
                    model.residual_cov_theta(theta),
                    eta,
                    pk_scratch,
                    schedule,
                )
            }
        };
        let base = nll(theta, eta);
        let grad: Vec<f64> = moved.iter().map(|(t, e)| (nll(t, e) - base) / h).collect();
        let info = outer(&grad);
        return (grad, info);
    }
    let mut predict = |theta: &[f64], eta: &[f64]| {
        if model.n_kappa > 0 {
            crate::pk::predict_iov_with_scratch_and_schedule(
                model, subject, theta, eta, kappas, pk_scratch, schedule,
            )
        } else {
            crate::pk::compute_predictions_with_tv_into_with_schedule(
                model, subject, theta, eta, pk_scratch, schedule,
            )
        }
    };
    // The score at this θ and η has already made these.
    let base = memoized(memo, || predict(theta, eta));
    let rows: Vec<Vec<f64>> = moved
        .iter()
        .map(|(t, e)| predict(t, e).iter().zip(&base[..]).map(|(p, b)| (p - b) / h).collect())
        .collect();
    let errors = RowErrors::new(model, subject, theta, eta);
    let frem_ov = errors.frem(sigma_values);
    let (mut grad, mut info) = (vec![0.0; m], vec![0.0; m * m]);
    for (j, &f) in base.iter().enumerate() {
        let row = errors.at(j, f, sigma_values, &frem_ov);
        let (v, resid) = (row.v, subject.observations[j] - f);
        let dv_df = errors.d_f(j, f, sigma_values, row);
        let d_f = -resid / v + dv_df * d_nll_d_v(resid, v);
        let weight = (1.0 + 0.5 * dv_df * dv_df / v) / v;
        for a in 0..m {
            grad[a] += d_f * rows[a][j];
            for b in 0..m {
                info[a * m + b] += weight * rows[a][j] * rows[b][j];
            }
        }
    }
    (grad, info)
}

/// The expected (Fisher) information of one subject's frozen-η Gaussian objective, row-major
/// `n × n` in the packed coordinates, from the per-observation pieces both score functions
/// hold: the rows' variances `V_j`, `dV_j/df_j` (`dv_df_obs`), the packed `∂f_j/∂x_a` rows (`df_packed`,
/// empty for a pinned coordinate) and `∂V_j/∂(log σ_k)` (`dv_dlogsigma`, indexed by packed
/// coordinate). Shared by the non-IOV and IOV scores so the two cannot drift.
fn assemble_fisher(
    n: usize, n_theta: usize, rows: &[RowVariance], dv_df_obs: &[f64], df_packed: &[Vec<f64>],
    dv_dlogsigma: &[Vec<f64>],
) -> Vec<f64> {
    let n_obs = rows.len();
    // I_ab = Σ_j [ (∂f_j/∂a)(∂f_j/∂b)/V_j + ½ (∂V_j/∂a)(∂V_j/∂b)/V_j² ], with
    // ∂V_j/∂θ_a = (dV_j/df_j)·(∂f_j/∂θ_a) and ∂V_j/∂(log σ_k) the analytic
    // `dvar_dlogsigma` above. Symmetric and PSD by construction; a pinned
    // coordinate keeps an all-zero row and column, which is what the caller's
    // linear solve drops.
    let mut fisher = vec![0.0f64; n * n];
    // ∂V_j/∂x_a for every coordinate, so the σ and θ blocks assemble alike.
    let dv: Vec<Vec<f64>> = (0..n)
        .map(|a| {
            if a < n_theta {
                if df_packed[a].is_empty() {
                    Vec::new()
                } else {
                    (0..n_obs).map(|j| dv_df_obs[j] * df_packed[a][j]).collect()
                }
            } else {
                dv_dlogsigma[a].clone()
            }
        })
        .collect();
    // A coordinate with neither a prediction row nor a variance row (pinned) contributes only
    // zeros to its row and column: loop over the others.
    let active: Vec<usize> = (0..n)
        .filter(|&a| !df_packed.get(a).is_none_or(|v| v.is_empty()) || !dv[a].is_empty())
        .collect();
    for &a in &active {
        let fa = df_packed.get(a).map(|v| v.as_slice()).unwrap_or(&[]);
        for &b in active.iter().filter(|&&b| b >= a) {
            let fb = df_packed.get(b).map(|v| v.as_slice()).unwrap_or(&[]);
            let mut acc = 0.0f64;
            for j in 0..n_obs {
                let v = rows[j].v;
                let mean_term = match (fa.get(j), fb.get(j)) {
                    (Some(&x), Some(&y)) => x * y / v,
                    _ => 0.0,
                };
                let var_term = match (dv[a].get(j), dv[b].get(j)) {
                    (Some(&x), Some(&y)) => 0.5 * x * y / (v * v),
                    _ => 0.0,
                };
                acc += mean_term + var_term;
            }
            fisher[a * n + b] = acc;
            fisher[b * n + a] = acc;
        }
    }

    fisher
}

/// The one body behind [`obs_nll_subject_grad`] and
/// [`obs_nll_subject_grad_fisher`]. `want_fisher` only *adds* the information
/// block; with it `false` the returned `(nll, grad)` is bit-identical to what
/// this function has always returned. `exact_info_only` withholds the information (the
/// gradient is unchanged) from a subject the adjoint declined, whose per-observation
/// `∂f/∂θ` rows would be forward differences: the M-step Newton solve is an exact-curvature
/// method and takes none, while `score_sa`'s averaged information accepts them.
#[allow(clippy::too_many_arguments)]
fn obs_nll_subject_grad_impl(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma_values: &[f64], eta: &[f64],
    theta_packs_log_mask: &[bool], lower: &[f64], upper: &[f64], n_theta: usize, n_sigma: usize,
    pk_scratch: &mut EventPkParams, want_fisher: bool, exact_info_only: bool,
    memo: Option<MemoSlot<'_>>, schedule: Option<&crate::pk::event_driven::EventSchedule>,
) -> (f64, Vec<f64>, Option<Vec<f64>>) {
    let n = n_theta + n_sigma;
    let fd_all = matches!(model.bloq_in_force(), BloqMethod::M3) || model.residual_is_dense();
    // Non-Gaussian endpoints take this whole-NLL branch too: the per-prediction chain below
    // is Gaussian-only and would zero the hazard parameters' gradients, while the exact
    // score adds the records' own term.
    #[cfg(feature = "survival")]
    let fd_all = fd_all || !model.endpoints.is_empty();

    if fd_all {
        // M3 / TTE / dense residual-covariance path: forward-FD of
        // obs_nll_subject_into for all parameters. Predictions are σ-independent,
        // so solve the model once and reuse the base predictions across every σ
        // perturbation — only θ perturbations need a fresh solve (#557).
        let preds_base = memoized(memo, || {
            crate::pk::compute_predictions_with_tv_into_with_schedule(
                model, subject, theta, eta, pk_scratch, schedule,
            )
        });
        let nll_base = obs_nll_subject_from_preds(
            model,
            subject,
            &preds_base,
            theta,
            sigma_values,
            model.residual_cov_theta(theta),
            eta,
        );
        let mut grad = vec![0.0f64; n];
        // The exact score of the analytic kernel's data term (M3 censoring and a dense or
        // serial residual by construction): one scalar-tape sweep and one θ contraction.
        // The forward difference below remains for a decline.
        if let Some((_, d_theta, d_sigma)) =
            exact_data_score(model, subject, theta, sigma_values, eta)
        {
            for i in 0..n {
                if lower[i] == upper[i] {
                    continue;
                }
                grad[i] = if i < n_theta {
                    if theta_packs_log_mask[i] {
                        theta[i] * d_theta[i]
                    } else {
                        d_theta[i]
                    }
                } else {
                    let k = i - n_theta;
                    sigma_values[k] * d_sigma[k]
                };
            }
            return (nll_base, grad, None);
        }
        let h = 1e-5;
        let nn_plan = NnGradPlan::build(model, subject, theta, n_theta);
        let signed_theta_deriv = |i: usize, sign: f64, pk_scratch: &mut EventPkParams| -> f64 {
            let mut theta_p = theta.to_vec();
            let delta = sign * theta_fd_step(model, h, theta, i);
            theta_p[i] += delta;
            let nll_p = obs_nll_subject_into(
                model,
                subject,
                &theta_p,
                sigma_values,
                // At the perturbed θ: a `correlation` line's ρ is a θ (#1081).
                model.residual_cov_theta(&theta_p),
                eta,
                pk_scratch,
            );
            (nll_p - nll_base) / delta
        };

        for i in 0..n {
            if lower[i] == upper[i] {
                continue;
            }
            if i < n_theta {
                if nn_plan.as_ref().is_some_and(|p| p.covers(i)) {
                    continue;
                }
                let raw = signed_theta_deriv(i, 1.0, pk_scratch);
                grad[i] = if theta_packs_log_mask[i] { theta[i] * raw } else { raw };
            } else {
                let k = i - n_theta;
                let mut sigma_p = sigma_values.to_vec();
                let delta = sigma_fd_step(h, sigma_values[k]);
                sigma_p[k] += delta;
                let nll_p = obs_nll_subject_from_preds(
                    model,
                    subject,
                    &preds_base,
                    theta,
                    &sigma_p,
                    model.residual_cov_theta(theta),
                    eta,
                );
                // log-packing for sigma: d/d(log_sigma_k) = sigma_k * d/d(sigma_k)
                grad[i] = sigma_values[k] * (nll_p - nll_base) / delta;
            }
        }
        if let Some(plan) = nn_plan.as_ref() {
            plan.accumulate(
                |i, sign| signed_theta_deriv(i, sign, pk_scratch),
                theta,
                theta_packs_log_mask,
                lower,
                upper,
                &mut grad,
            );
        }
        // The whole-NLL FD path never forms a per-observation prediction
        // derivative, so there is nothing to build the information from.
        return (nll_base, grad, None);
    }

    // Non-M3 path.
    let preds_base = memoized(memo, || {
        crate::pk::compute_predictions_with_tv_into_with_schedule(
            model, subject, theta, eta, pk_scratch, schedule,
        )
    });

    let mut nll_base = 0.0f64;
    let n_obs = subject.observations.len();

    let errors = RowErrors::new(model, subject, theta, eta);
    let frem_ov = errors.frem(sigma_values);

    // per-obs residual, variance, d(obs_nll)/d(f_j), and the variance scale used.
    let mut residuals = vec![0.0f64; n_obs];
    let mut rows = Vec::with_capacity(n_obs);
    let mut d_nll_d_f = vec![0.0f64; n_obs];
    // `dV_j/df_j`, kept per observation only for the expected information
    // (#1458): the gradient itself folds it into `d_nll_d_f` on the spot.
    let mut dv_df_obs = vec![0.0f64; if want_fisher { n_obs } else { 0 }];

    for j in 0..n_obs {
        let f = preds_base[j];
        let row = errors.at(j, f, sigma_values, &frem_ov);
        let v = row.v;
        let resid = subject.observations[j] - f;
        nll_base += 0.5 * (v.pln() + resid * resid / v);
        residuals[j] = resid;
        rows.push(row);
        // d(obs_nll_j)/d(f_j) = -resid/V + 0.5 * (dV/df) * (1/V - resid²/V²)
        let dv_df = errors.d_f(j, f, sigma_values, row);
        d_nll_d_f[j] = -resid / v + dv_df * d_nll_d_v(resid, v);
        if want_fisher {
            dv_df_obs[j] = dv_df;
        }
    }

    // #2440: predictions are no longer floored, so a non-finite prediction makes a
    // non-finite NLL here. Score it as the `1e20` sentinel `obs_nll_subject_from_preds`
    // returns, with the zero gradient its full-FD twin gives (`1e20 − 1e20`): a flat,
    // maximally bad subject, never a NaN that poisons the estimator.
    if !nll_base.is_finite() {
        return (SUBJECT_SENTINEL_NLL, vec![0.0; n], None);
    }

    let mut grad = vec![0.0f64; n];

    // `[covariate_nn]` weight thetas, when the network sees one input vector
    // for this subject, are assembled from `n_outputs` finite differences
    // instead of one per weight — see `nn_theta_gradient`. `None` (no NN block,
    // or a time-varying NN input) leaves every theta to the loop below.
    let nn_plan = NnGradPlan::build(model, subject, theta, n_theta);

    // Theta gradient: forward-FD of predictions, chain rule through obs_nll.
    let h_fd = 1e-5;
    // Is the expected information (#1458) in scope for this subject? The closed
    // form needs a per-observation `∂f_j/∂x_a`, and the two cases below either
    // never form one (`NnGradPlan` differences in output space) or would need a
    // second `∂V/∂θ` channel this formula does not carry (a residual magnitude
    // that reads θ). Under a θ-free magnitude (`weight = SE`, the MBMA form; #3064) θ
    // reaches `V` only through `f`, and the magnitude rides `V`, `dV/df` and `dV/dlog σ`
    // above, so it stays in scope. The *gradient* is exact in both — only the information is
    // withheld, and the caller's gate turns that into a documented fallback rather than a
    // wrong Newton step.
    //
    // FREM covariate rows are in scope (#1421): their prediction is
    // `θ_cov + η_cov` (`apply_frem_prediction_override`), so `∂f_j/∂θ` is the
    // same forward difference as any row, their variance `σ_cov²` has no `f` or
    // θ dependence (`dv_df = 0` above), and `obs_dvar_dlogsigma` gives the one
    // σ derivative it does have. Every term of `I_ab` below is then exact on
    // those rows too.
    let magnitude_reads_theta = model.has_theta_dependent_ruv_magnitude();
    let fisher_ok = want_fisher && nn_plan.is_none() && !magnitude_reads_theta;
    // `∂f_j/∂x_a` in PACKED coordinates, per free θ coordinate. Empty for a
    // pinned coordinate, for every σ coordinate (predictions do not depend on
    // σ), and for the whole subject when the information is out of scope.
    let mut df_packed: Vec<Vec<f64>> = vec![Vec::new(); if fisher_ok { n } else { 0 }];
    let signed_theta_deriv = |i: usize, sign: f64, pk_scratch: &mut EventPkParams| -> f64 {
        let delta = sign * theta_fd_step(model, h_fd, theta, i);
        let mut theta_p = theta.to_vec();
        theta_p[i] += delta;
        let preds_p =
            crate::pk::compute_predictions_with_tv_into(model, subject, &theta_p, eta, pk_scratch);
        // Difference on raw predictions — do NOT clip before differencing.
        // Clipping both pp and pb at 1e-12 before subtracting would produce a
        // zero difference whenever pb < 1e-12, silently zeroing the gradient.
        //
        // With a magnitude active, θ reaches the variance directly as well as
        // through the prediction, and this chain carries only the second
        // channel — so difference the whole Gaussian NLL instead (the IOV twin
        // of this fork carries the same reasoning). Magnitude-free models keep
        // the exact legacy chain and are numerically unchanged.
        if errors.mult.is_some() {
            let mult_p = model.ruv_obs_mult(subject, &theta_p);
            let nll_p = crate::stats::residual_error::gaussian_obs_nll_scaled(
                &model.error_spec,
                &errors.keys,
                &subject.observations,
                &preds_p,
                sigma_values,
                &model.residual_correlations,
                errors.ruv_scale,
                frem_ov.as_deref(),
                mult_p.as_deref(),
            );
            (nll_p - nll_base) / delta
        } else {
            d_nll_d_f
                .iter()
                .zip(preds_p.iter().zip(preds_base.iter()))
                .map(|(&dl, (&pp, &pb))| dl * (pp - pb) / delta)
                .sum()
        }
    };

    // Exact θ-derivatives by the adjoint (with the information's per-observation
    // `∂f_j/∂θ` from the same recording; under a residual magnitude, the kernel's data
    // score); a decline keeps the per-θ path below.
    // Every θ pinned (SAEM's σ-only M-step once the closed-form steps own all θ): no θ score
    // is wanted, so no recording and sweep either. A pinned coordinate's gradient is zero
    // either way, so this changes no value.
    let any_theta_free = (0..n_theta).any(|i| lower[i] != upper[i]);
    let exact = !any_theta_free
        || exact_theta_score(
            model,
            subject,
            theta,
            eta,
            &d_nll_d_f,
            magnitude_reads_theta.then_some(sigma_values),
            theta_packs_log_mask,
            lower,
            upper,
            &mut grad[..n_theta],
            fisher_ok.then(|| &mut df_packed[..n_theta]),
        );
    // A declined subject's rows would be differences: no information for an exact-only caller
    // (the per-θ loop below then takes the plain gradient path, as without `want_fisher`).
    let fisher_ok = fisher_ok && (exact || !exact_info_only);

    for i in 0..n_theta {
        if exact || lower[i] == upper[i] || nn_plan.as_ref().is_some_and(|p| p.covers(i)) {
            continue;
        }
        if fisher_ok {
            // Same forward difference, kept per observation instead of
            // contracted on the spot: the packed `∂f_j/∂x_i` is what both the
            // gradient and the information are built from, so there is one FD
            // and one prediction call here as before.
            let delta = theta_fd_step(model, h_fd, theta, i);
            let mut theta_p = theta.to_vec();
            theta_p[i] += delta;
            let preds_p = crate::pk::compute_predictions_with_tv_into(
                model, subject, &theta_p, eta, pk_scratch,
            );
            let pack = if theta_packs_log_mask[i] { theta[i] } else { 1.0 };
            let mut dfi = vec![0.0f64; n_obs];
            let mut g = 0.0f64;
            for j in 0..n_obs {
                let d = pack * (preds_p[j] - preds_base[j]) / delta;
                dfi[j] = d;
                g += d_nll_d_f[j] * d;
            }
            grad[i] = g;
            df_packed[i] = dfi;
            continue;
        }
        let d_obs_nll = signed_theta_deriv(i, 1.0, pk_scratch);
        grad[i] = if theta_packs_log_mask[i] { theta[i] * d_obs_nll } else { d_obs_nll };
    }

    if let (false, Some(plan)) = (exact, nn_plan.as_ref()) {
        plan.accumulate(
            |i, sign| signed_theta_deriv(i, sign, pk_scratch),
            theta,
            theta_packs_log_mask,
            lower,
            upper,
            &mut grad,
        );
    }

    // `∂V_j/∂(log σ_k)` per free σ coordinate, for the information.
    let mut dv_dlogsigma: Vec<Vec<f64>> = vec![Vec::new(); n];

    // Sigma gradient: analytical.
    // d(obs_nll)/d(log_sigma_k) = Σ_j 0.5 * ratio_jk * (1/V_j - resid_j²/V_j²)
    // where ratio_jk = sigma_k * dV_j/d_sigma_k.
    for k in 0..n_sigma {
        let i = n_theta + k;
        if lower[i] != upper[i] {
            (grad[i], dv_dlogsigma[i]) =
                sigma_score(&errors, k, &preds_base, sigma_values, &rows, &residuals);
        }
    }

    if !fisher_ok {
        return (nll_base, grad, None);
    }

    let fisher = assemble_fisher(n, n_theta, &rows, &dv_df_obs, &df_packed, &dv_dlogsigma);
    (nll_base, grad, Some(fisher))
}
