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
    let m3 = matches!(model.bloq_in_force(), BloqMethod::M3);
    // FREM covariate pseudo-observations (FREMTYPE > 0) use the covariate sigma
    // (EPSCOV), not the PK residual error — otherwise their near-zero residuals
    // drag PROP/ADD toward zero. See build_frem_r_override.
    let frem_ov = crate::stats::likelihood::build_frem_r_override(
        model.frem_config.as_ref(),
        &subject.fremtype,
        sigma_values,
    );
    // IIV on residual error (#409): scale the PK residual variance by
    // exp(2·η_ruv); FREM rows keep their own variance.
    let ruv_scale = model.residual_var_scale(eta);
    // #484/#1029: per-observation residual-magnitude multiplier (θ/covariate/TIME
    // only, never η), so the M-step scores the same variance the E-step and every
    // other estimator does.
    let ruv_mult = model.ruv_obs_mult(subject, theta);
    // #658: per-observation residual endpoint keys (covariate selector or CMT).
    let err_keys = model.error_spec.obs_keys(subject);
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
        let v = match frem_ov.as_ref().and_then(|o| o.get(j)).and_then(|x| *x) {
            Some(vv) => vv.max(1e-12),
            None => crate::stats::residual_error::guard_variance(
                model.residual_variance_at_scaled(
                    err_keys[j],
                    f,
                    sigma_values,
                    ruv_mult.as_ref().map(|m| m[j].as_slice()),
                ) * ruv_scale,
            ),
        };
        let cens = subject.cens.get(j).copied().unwrap_or(0);
        if m3 && cens != 0 {
            total_nll += -m3_logcdf(subject.observations[j], f, v.sqrt(), cens);
        } else {
            total_nll += 0.5 * (v.ln() + (subject.observations[j] - f).powi(2) / v);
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
    // IOV + block_sigma is fitted by FOCE/FOCEI only (#979); the estimators that reach
    // this path are refused it up front (E_BLOCK_SIGMA_IOV_UNSUPPORTED), so
    // `residual_correlations` is never set here — only M3 (and TTE, under the
    // `survival` feature) need the full-FD fallback.
    let fd_all = matches!(model.bloq_in_force(), BloqMethod::M3);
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
    // FREM covariate rows use EPSCOV, not the PK residual error (see
    // build_frem_r_override); their variance is η-independent so dvar_df = 0.
    let frem_ov = crate::stats::likelihood::build_frem_r_override(
        model.frem_config.as_ref(),
        &subject.fremtype,
        sigma_values,
    );
    // IIV on residual error (#409): per-subject `exp(2·η_ruv)` scale on the PK
    // residual variance (FREM rows excluded). η_ruv is a BSV eta, indexed into
    // `eta`.  See the non-IOV `obs_nll_subject_grad` for the score-consistency
    // argument behind scaling V, dV/df, and dV/dlogσ together.
    let ruv_scale = model.residual_var_scale(eta);
    // #484/#1029: per-observation residual-magnitude multiplier. It rides the
    // sigma loadings, so V, ∂V/∂f, and ∂V/∂log σ all take their `_scaled` forms
    // together — the same score-consistency argument as `ruv_scale` below.
    let ruv_mult = model.ruv_obs_mult(subject, theta);
    // #658: per-observation residual endpoint keys (covariate selector or CMT).
    let err_keys = model.error_spec.obs_keys(subject);

    let mut nll_base = 0.0_f64;
    let mut all_preds_base = vec![0.0f64; n_obs];
    let mut residuals = vec![0.0f64; n_obs];
    let mut variances = vec![0.0f64; n_obs];
    let mut d_nll_d_f = vec![0.0f64; n_obs];
    let mut obs_var_scale = vec![1.0f64; n_obs];
    let mut dv_df_obs = vec![0.0f64; if want_fisher { n_obs } else { 0 }];

    for j in 0..n_obs {
        let cmt = err_keys[j];
        let f = preds[j];
        let mult_j = ruv_mult.as_ref().map(|m| m[j].as_slice());
        let frem_vj = frem_ov.as_ref().and_then(|o| o.get(j)).and_then(|x| *x);
        let s = if frem_vj.is_some() { 1.0 } else { ruv_scale };
        obs_var_scale[j] = s;
        let v = match frem_vj {
            Some(vv) => vv.max(1e-12),
            None => crate::stats::residual_error::guard_variance(
                model.residual_variance_at_scaled(cmt, f, sigma_values, mult_j) * s,
            ),
        };
        let resid = subject.observations[j] - f;
        nll_base += 0.5 * (v.ln() + resid * resid / v);
        all_preds_base[j] = f;
        residuals[j] = resid;
        variances[j] = v;
        let dv_df = match (frem_vj, mult_j) {
            (Some(_), _) => 0.0,
            (None, Some(m)) => model.error_spec.dvar_df_scaled(cmt, f, sigma_values, m) * s,
            (None, None) => model.error_spec.dvar_df(cmt, f, sigma_values) * s,
        };
        d_nll_d_f[j] = -resid / v + 0.5 * dv_df * (1.0 / v - resid * resid / (v * v));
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
        if ruv_mult.is_some() {
            let mult_p = model.ruv_obs_mult(subject, &theta_p);
            let nll_p = crate::stats::residual_error::gaussian_obs_nll_scaled(
                &model.error_spec,
                &err_keys,
                &subject.observations,
                &preds_p,
                sigma_values,
                &model.residual_correlations,
                ruv_scale,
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
    for k in 0..n_sigma {
        let i = n_theta + k;
        if lower[i] == upper[i] {
            continue;
        }
        let g: f64 = (0..n_obs)
            .map(|j| {
                let f = all_preds_base[j];
                let v = variances[j];
                let resid = residuals[j];
                // d(v_j)/d(log sigma_k); zero unless sigma_k enters obs j's
                // endpoint, so per-CMT each sigma picks up only its own
                // endpoint's observations. The #484/#1029 magnitude rides slot
                // k's loading, so it scales this derivative by m_k² — the same
                // `_scaled` pairing V/∂V∂f already take above.
                let frem_vj = frem_ov.as_ref().and_then(|o| o.get(j)).and_then(|x| *x);
                let ratio = obs_dvar_dlogsigma(
                    model,
                    err_keys[j],
                    k,
                    f,
                    sigma_values,
                    ruv_mult.as_ref().map(|m| m[j].as_slice()),
                    frem_vj,
                ) * obs_var_scale[j];
                0.5 * ratio * (1.0 / v - resid * resid / (v * v))
            })
            .sum();
        grad[i] = g;
    }

    if !(fisher_ok && exact) {
        return (nll_base, grad, None);
    }
    // `∂V_j/∂(log σ_k)` per free σ coordinate: the same factor the σ score above sums, the
    // magnitude included (#3064 review r1).
    let mut dv_dlogsigma: Vec<Vec<f64>> = vec![Vec::new(); n];
    for k in 0..n_sigma {
        let i = n_theta + k;
        if lower[i] == upper[i] {
            continue;
        }
        dv_dlogsigma[i] = (0..n_obs)
            .map(|j| {
                let frem_vj = frem_ov.as_ref().and_then(|o| o.get(j)).and_then(|x| *x);
                obs_dvar_dlogsigma(
                    model,
                    err_keys[j],
                    k,
                    all_preds_base[j],
                    sigma_values,
                    ruv_mult.as_ref().map(|m| m[j].as_slice()),
                    frem_vj,
                ) * obs_var_scale[j]
            })
            .collect();
    }
    let fisher = assemble_fisher(n, n_theta, &variances, &dv_df_obs, &df_packed, &dv_dlogsigma);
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

/// The expected (Fisher) information of one subject's frozen-η Gaussian objective, row-major
/// `n × n` in the packed coordinates, from the per-observation pieces both score functions
/// hold: variances `V_j`, `dV_j/df_j` (`dv_df_obs`), the packed `∂f_j/∂x_a` rows (`df_packed`,
/// empty for a pinned coordinate) and `∂V_j/∂(log σ_k)` (`dv_dlogsigma`, indexed by packed
/// coordinate). Shared by the non-IOV and IOV scores so the two cannot drift.
fn assemble_fisher(
    n: usize, n_theta: usize, variances: &[f64], dv_df_obs: &[f64], df_packed: &[Vec<f64>],
    dv_dlogsigma: &[Vec<f64>],
) -> Vec<f64> {
    let n_obs = variances.len();
    // I_ab = Σ_j [ (∂f_j/∂a)(∂f_j/∂b)/V_j + ½ (∂V_j/∂a)(∂V_j/∂b)/V_j² ], with
    // ∂V_j/∂θ_a = (dV_j/df_j)·(∂f_j/∂θ_a) and ∂V_j/∂(log σ_k) the analytic
    // `dvar_dlogsigma` above. Symmetric and PSD by construction; a pinned
    // coordinate keeps an all-zero row and column, which is what the caller's
    // linear solve drops.
    let mut fisher = vec![0.0f64; n * n];
    // ∂V_j/∂x_a for every coordinate, so the σ and θ blocks assemble alike. The σ rows are
    // the caller's, borrowed rather than copied per call.
    let dv: Vec<std::borrow::Cow<'_, [f64]>> = (0..n)
        .map(|a| {
            if a < n_theta {
                if df_packed[a].is_empty() {
                    std::borrow::Cow::Borrowed(&[][..])
                } else {
                    std::borrow::Cow::Owned(
                        (0..n_obs).map(|j| dv_df_obs[j] * df_packed[a][j]).collect(),
                    )
                }
            } else {
                std::borrow::Cow::Borrowed(dv_dlogsigma[a].as_slice())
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
                let v = variances[j];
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

#[cfg(test)]
thread_local! {
    /// Test switch: take the general path where [`sigma_only_score`] would serve, for the test
    /// pinning the two bit for bit.
    pub(crate) static SIGMA_ONLY_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The most free σ the lean σ-only score ([`sigma_only_score`]) carries on the stack.
const SIGMA_ONLY_MAX: usize = 8;

/// The σ-only score of [`obs_nll_subject_grad_impl`] (#2986): with every θ pinned, the value,
/// the σ gradient and the σ×σ information are residual arithmetic on the predictions. The
/// same operations in the same order as the general path — each σ's gradient and each
/// information entry summed over the observations in turn — so the same bits, without its
/// per-θ rows, its per-call vectors or the `n×n` assembly. A σ-only SAEM M-step evaluates it
/// at every Newton step on the memoized predictions. `None` (the general path runs) under a
/// residual magnitude that reads θ (the general path withholds the information there), a
/// `[covariate_nn]` θ plan, or more than [`SIGMA_ONLY_MAX`] free σ.
#[allow(clippy::too_many_arguments)]
fn sigma_only_score(
    model: &CompiledModel, subject: &Subject, preds: &[f64], theta: &[f64], sigma_values: &[f64],
    eta: &[f64], lower: &[f64], upper: &[f64], n_theta: usize, n_sigma: usize, want_fisher: bool,
) -> Option<(f64, Vec<f64>, Option<Vec<f64>>)> {
    let n = n_theta + n_sigma;
    let free: Vec<usize> =
        (0..n_sigma).filter(|&k| lower[n_theta + k] != upper[n_theta + k]).collect();
    let m = free.len();
    if m > SIGMA_ONLY_MAX || model.has_theta_dependent_ruv_magnitude() {
        return None;
    }
    let ruv_mult = model.ruv_obs_mult(subject, theta);
    if NnGradPlan::build(model, subject, theta, n_theta).is_some() {
        return None;
    }
    let frem_ov = crate::stats::likelihood::build_frem_r_override(
        model.frem_config.as_ref(),
        &subject.fremtype,
        sigma_values,
    );
    let ruv_scale = model.residual_var_scale(eta);
    let err_keys = model.error_spec.obs_keys(subject);
    let mut nll = 0.0f64;
    let mut g = [0.0f64; SIGMA_ONLY_MAX];
    let mut info = [[0.0f64; SIGMA_ONLY_MAX]; SIGMA_ONLY_MAX];
    let mut dv = [0.0f64; SIGMA_ONLY_MAX];
    for (j, &f) in preds.iter().enumerate().take(subject.observations.len()) {
        let cmt = err_keys[j];
        let mult_j = ruv_mult.as_ref().map(|m| m[j].as_slice());
        let frem_vj = frem_ov.as_ref().and_then(|o| o.get(j)).and_then(|x| *x);
        let s = if frem_vj.is_some() { 1.0 } else { ruv_scale };
        let v = match frem_vj {
            Some(vv) => vv.max(1e-12),
            None => crate::stats::residual_error::guard_variance(
                model.residual_variance_at_scaled(cmt, f, sigma_values, mult_j) * s,
            ),
        };
        let resid = subject.observations[j] - f;
        nll += 0.5 * (v.ln() + resid * resid / v);
        for (a, &k) in free.iter().enumerate() {
            let ratio = obs_dvar_dlogsigma(model, cmt, k, f, sigma_values, mult_j, frem_vj) * s;
            dv[a] = ratio;
            g[a] += 0.5 * ratio * (1.0 / v - resid * resid / (v * v));
        }
        if want_fisher {
            for a in 0..m {
                for b in a..m {
                    info[a][b] += 0.0 + 0.5 * dv[a] * dv[b] / (v * v);
                }
            }
        }
    }
    if !nll.is_finite() {
        return Some((SUBJECT_SENTINEL_NLL, vec![0.0; n], None));
    }
    let mut grad = vec![0.0f64; n];
    for (a, &k) in free.iter().enumerate() {
        grad[n_theta + k] = g[a];
    }
    let fisher = want_fisher.then(|| {
        let mut fi = vec![0.0f64; n * n];
        for (a, &ka) in free.iter().enumerate() {
            for (b, &kb) in free.iter().enumerate().skip(a) {
                let (ia, ib) = (n_theta + ka, n_theta + kb);
                fi[ia * n + ib] = info[a][b];
                fi[ib * n + ia] = info[a][b];
            }
        }
        fi
    });
    Some((nll, grad, fisher))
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
    // σ only (every θ pinned): the score and information are residual arithmetic on these
    // predictions — the lean twin of the general path below (#2986).
    #[cfg(test)]
    let lean = !SIGMA_ONLY_OFF.with(|c| c.get());
    #[cfg(not(test))]
    let lean = true;
    if lean && (0..n_theta).all(|i| lower[i] == upper[i]) {
        if let Some(out) = sigma_only_score(
            model,
            subject,
            &preds_base,
            theta,
            sigma_values,
            eta,
            lower,
            upper,
            n_theta,
            n_sigma,
            want_fisher,
        ) {
            return out;
        }
    }

    let mut nll_base = 0.0f64;
    let n_obs = subject.observations.len();

    // FREM covariate rows use EPSCOV, not the PK residual error (see
    // build_frem_r_override); their variance is η-independent so dvar_df = 0.
    let frem_ov = crate::stats::likelihood::build_frem_r_override(
        model.frem_config.as_ref(),
        &subject.fremtype,
        sigma_values,
    );

    // IIV on residual error (#409): per-subject scale on the PK residual
    // variance (`exp(2·η_ruv)`). FREM covariate rows are not scaled, so we hold
    // a per-obs scale and apply it consistently to V, dV/df, and dV/dlogσ so the
    // analytical score stays exact.
    let ruv_scale = model.residual_var_scale(eta);
    // #484/#1029: per-observation residual-magnitude multiplier, applied to V,
    // dV/df, and dV/dlogσ together for the same score-consistency reason as
    // `ruv_scale`.
    let ruv_mult = model.ruv_obs_mult(subject, theta);
    // #658: per-observation residual endpoint keys (covariate selector or CMT).
    let err_keys = model.error_spec.obs_keys(subject);

    // per-obs residual, variance, d(obs_nll)/d(f_j), and the variance scale used.
    let mut residuals = vec![0.0f64; n_obs];
    let mut variances = vec![0.0f64; n_obs];
    let mut d_nll_d_f = vec![0.0f64; n_obs];
    let mut obs_var_scale = vec![1.0f64; n_obs];
    // `dV_j/df_j`, kept per observation only for the expected information
    // (#1458): the gradient itself folds it into `d_nll_d_f` on the spot.
    let mut dv_df_obs = vec![0.0f64; if want_fisher { n_obs } else { 0 }];

    for j in 0..n_obs {
        let cmt = err_keys[j];
        let f = preds_base[j];
        let mult_j = ruv_mult.as_ref().map(|m| m[j].as_slice());
        let frem_vj = frem_ov.as_ref().and_then(|o| o.get(j)).and_then(|x| *x);
        let s = if frem_vj.is_some() { 1.0 } else { ruv_scale };
        obs_var_scale[j] = s;
        let v = match frem_vj {
            Some(vv) => vv.max(1e-12),
            None => crate::stats::residual_error::guard_variance(
                model.residual_variance_at_scaled(cmt, f, sigma_values, mult_j) * s,
            ),
        };
        let resid = subject.observations[j] - f;
        nll_base += 0.5 * (v.ln() + resid * resid / v);
        residuals[j] = resid;
        variances[j] = v;
        // d(obs_nll_j)/d(f_j) = -resid/V + 0.5 * (dV/df) * (1/V - resid²/V²)
        let dv_df = match (frem_vj, mult_j) {
            (Some(_), _) => 0.0,
            (None, Some(m)) => model.error_spec.dvar_df_scaled(cmt, f, sigma_values, m) * s,
            (None, None) => model.error_spec.dvar_df(cmt, f, sigma_values) * s,
        };
        d_nll_d_f[j] = -resid / v + 0.5 * dv_df * (1.0 / v - resid * resid / (v * v));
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
        if ruv_mult.is_some() {
            let mult_p = model.ruv_obs_mult(subject, &theta_p);
            let nll_p = crate::stats::residual_error::gaussian_obs_nll_scaled(
                &model.error_spec,
                &err_keys,
                &subject.observations,
                &preds_p,
                sigma_values,
                &model.residual_correlations,
                ruv_scale,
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

    // `∂V_j/∂(log σ_k)` per free σ coordinate, kept for the information only.
    let mut dv_dlogsigma: Vec<Vec<f64>> = vec![Vec::new(); if fisher_ok { n } else { 0 }];

    // Sigma gradient: analytical.
    // d(obs_nll)/d(log_sigma_k) = Σ_j 0.5 * ratio_jk * (1/V_j - resid_j²/V_j²)
    // where ratio_jk = sigma_k * dV_j/d_sigma_k.
    for k in 0..n_sigma {
        let i = n_theta + k;
        if lower[i] == upper[i] {
            continue;
        }
        // ratio = d(V_j)/d(log sigma_k); zero unless sigma_k enters obs j's
        // endpoint (so per-CMT each sigma sums only over its own endpoint's
        // observations). The #484/#1029 magnitude rides slot k's loading,
        // scaling this derivative by m_k².
        let ratio_at = |j: usize| -> f64 {
            let frem_vj = frem_ov.as_ref().and_then(|o| o.get(j)).and_then(|x| *x);
            obs_dvar_dlogsigma(
                model,
                err_keys[j],
                k,
                preds_base[j],
                sigma_values,
                ruv_mult.as_ref().map(|m| m[j].as_slice()),
                frem_vj,
            )
        };
        if fisher_ok {
            let mut dvi = vec![0.0f64; n_obs];
            let mut g = 0.0f64;
            for j in 0..n_obs {
                let v = variances[j];
                let resid = residuals[j];
                let ratio = ratio_at(j) * obs_var_scale[j];
                dvi[j] = ratio;
                g += 0.5 * ratio * (1.0 / v - resid * resid / (v * v));
            }
            grad[i] = g;
            dv_dlogsigma[i] = dvi;
            continue;
        }
        let g: f64 = (0..n_obs)
            .map(|j| {
                let v = variances[j];
                let resid = residuals[j];
                let ratio = ratio_at(j) * obs_var_scale[j];
                0.5 * ratio * (1.0 / v - resid * resid / (v * v))
            })
            .sum();
        grad[i] = g;
    }

    if !fisher_ok {
        return (nll_base, grad, None);
    }

    let fisher = assemble_fisher(n, n_theta, &variances, &dv_df_obs, &df_packed, &dv_dlogsigma);
    (nll_base, grad, Some(fisher))
}
